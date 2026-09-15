"""retag: rewrite a .pnf's tables without touching its weights.

Everything in front of the tensor payload — the header, the params, the tensor
table, the tokenizer blob, the metadata — is a few hundred KB; the payload is
the other 99.9%. So when the converter learns to write something new, a file
that already exists does not have to be quantized again to get it:

    pinfer-tools retag models/qwen3.5-0.8b.pnf out.pnf --from ~/dl/Qwen3.5-0.8B

writes the tables the way `convert` writes them today and copies the payload
through byte for byte, at whatever the disk will do.

Byte for byte is not a nicety. The payload's sha-256 lives in the header and a
`.pna` records it as the base it was trained against, so a retag that moved one
weight would silently orphan every adapter built against the file. pnf.py
recomputes the digest from the copy and refuses if it does not match.

Without `--from` the file's own metadata is kept and only the family table has
anything to add; with it, the checkpoint's generation_config.json and its card
are read as a conversion would read them.
"""
from __future__ import annotations

import json
import os
import sys
import time

from . import cardmeta, gendefaults, pnf


def _from_source(src):
    """-> (what the source says about itself, its directory or None). The
    directory is what carries a generation_config.json; a GGUF has none."""
    if os.path.isdir(src):
        fn = os.path.join(src, "config.json")
        cfg = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
        return cardmeta.from_checkpoint(src, cfg), src
    from .gguf_reader import Gguf
    g = Gguf(src)
    card = cardmeta.from_gguf(g)
    g.close()
    return card, None


def run(in_path, out_path, src=None, meta=None, source=None):
    if os.path.abspath(in_path) == os.path.abspath(out_path):
        raise SystemExit("retag: write somewhere else; the payload is copied from the input")
    p = pnf.Pnf(in_path)
    card, src_dir = dict(p.meta), None
    if src:
        found, src_dir = _from_source(src)
        card.update(found)

    chat = p.params.get("tok.chat", -1)
    gen = gendefaults.resolve(p.arch, chat, p.name, src_dir)
    # The gen.* block is rebuilt rather than patched: a key the table no longer
    # names has to leave the file, or the engine keeps honouring a number that
    # is no longer anybody's recommendation.
    params = [pnf.Param(k, p.param_kind[k], p.params[k])
              for k in p.param_order if not k.startswith("gen.")]
    params += [pnf.Param(k, pnf.PARAM_I32 if isinstance(v, int) else pnf.PARAM_F32, v)
               for k, v in gen]

    print("%s: %s, %s" % (in_path, p.name, p.arch), file=sys.stderr)
    print("  gen defaults: %s" % (gendefaults.describe(gen) or "none for this family"),
          file=sys.stderr)

    def progress(done, total):
        sys.stderr.write("\r  copying %.0f%%  " % (100.0 * done / max(total, 1)))
        sys.stderr.flush()

    t0 = time.time()
    size, digest = pnf.rewrite_tables(p, out_path, params, cardmeta.merge(card, meta, source),
                                      progress)
    dt = time.time() - t0
    sys.stderr.write("\r" + " " * 24 + "\r")
    print("  wrote %s: %.2f GB in %.1f s (%.0f MB/s), payload sha %s unchanged"
          % (out_path, size / 1e9, dt, size / 1e6 / max(dt, 1e-9), digest[:16]),
          file=sys.stderr)
    p.close()
    return 0
