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
are read as a conversion would read them — including the sha-256 of its
weights, which is the one thing here that costs a full read of the source.

What a retag recomputes: the gen.* block of a file that draws tokens (from
gendefaults' table), the family, the parameter count and the card's metadata
keys, a recipe for a file written before the key existed, and, with --from,
the keys a file converted before they existed lacks (Qwen3.5's image params,
tok.ignore_merges), and the family's image.prompt and out.tables. Every other
param is copied as the file has it. That
includes v.max_tokens, the image budget: a retag cannot tell a family's
default from a budget the conversion was given on purpose, so it keeps the
file's own unless --vision-tokens names one, as convert's --vision-tokens
would write it.
"""
from __future__ import annotations

import json
import os
import sys
import time

from . import cardmeta, gendefaults, pnf, safet


def _log(msg):
    print(msg, file=sys.stderr)


class _Params:
    """Just enough of convert's Build for a helper that writes one param."""

    def __init__(self):
        self.params = []

    def u32(self, key, v):
        self.params.append(pnf.Param(key, pnf.PARAM_U32, int(v)))


def _from_source(src):
    """-> (what the source says about itself, its directory or None). The
    directory is what carries a generation_config.json; a GGUF has none."""
    if os.path.isdir(src):
        fn = os.path.join(src, "config.json")
        cfg = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
        card = cardmeta.from_checkpoint(src, cfg)
        # required=False: a directory stripped to its card has no weights to
        # hash, and then the file keeps the digest it already carries.
        card.update(cardmeta.from_input(src, safet.shards(src, required=False), _log))
        return card, src
    from .gguf_reader import Gguf
    g = Gguf(src)
    card = cardmeta.from_gguf(g)
    g.close()
    card.update(cardmeta.from_input(src, [src], _log))
    return card, None


def run(in_path, out_path, src=None, meta=None, source=None, name=None, vision_tokens=None):
    if os.path.abspath(in_path) == os.path.abspath(out_path):
        raise SystemExit("retag: write somewhere else; the payload is copied from the input")
    p = pnf.Pnf(in_path)
    if name:
        p.name = name
    # The image budget is a param the tower's tensors do not depend on, so a
    # measured change to it is a retag, as convert --vision-tokens writes it.
    if vision_tokens is not None:
        if "v.max_tokens" not in p.params:
            raise SystemExit("retag: %s has no vision tower, so no image budget" % in_path)
        if not 0 < vision_tokens < 2**32:
            raise SystemExit("retag: an image budget of %d tokens" % vision_tokens)
        p.params["v.max_tokens"] = vision_tokens
    card, src_dir = dict(p.meta), None
    if src:
        found, src_dir = _from_source(src)
        card.update(found)

    chat = p.params.get("tok.chat", -1)
    shape = dict(p.params)          # the geometry the families' sizes are told by
    fam = cardmeta.family_name(p.arch, chat, p.name, shape)
    if fam:
        card["family"] = fam
    card["params"] = cardmeta.human_params(cardmeta.param_count(p.tensors))
    # The recipe describes a conversion this run did not do, so it is kept as
    # the file has it; only a file written before the key existed gets one
    # reconstructed from its header and its types.
    card.setdefault("recipe", cardmeta.recipe(p.weight_type, p.quant_source,
                                              {d.name: d.type for d in p.tensors},
                                              encoder=bool(p.params.get("bidirectional", 0)),
                                              headless=p.params.get("decide.recipe", 0) == 2))
    # The gen.* block is rebuilt rather than patched: a key the table no longer
    # names has to leave the file, or the engine keeps honouring a number that
    # is no longer anybody's recommendation. A file that draws no tokens - a
    # decision model, an embedder, a reranker - keeps the block it has, which
    # for the first two is none, as convert writes them none: the table's
    # numbers are a chat model's.
    draws = not any(k.startswith(("decide.", "embed.", "rerank."))
                    for k in list(p.params) + list(p.meta))
    # With no checkpoint there is no generation_config.json to read, and the
    # file's own values are what its conversion read from one (Llama 3.2's
    # 0.6 / 0.9 are nowhere else), so they stand in for it; the table still
    # wins key by key.
    own = None if src_dir else {k[len("gen."):]: p.params[k] for k in p.param_order
                                if k.startswith("gen.") and not k.startswith("gen.think.")}
    gen = gendefaults.resolve(p.arch, chat, p.name, src_dir, base=own, shape=shape) \
        if draws else None
    params = [pnf.Param(k, p.param_kind[k], p.params[k])
              for k in p.param_order if not (draws and k.startswith("gen."))]
    params += [pnf.Param(k, pnf.PARAM_I32 if isinstance(v, int) else pnf.PARAM_F32, v)
               for k, v in gen or []]
    # The text half of image input is params only, so a Qwen3.5 file converted
    # before it existed gains it here; the vision tower's tensors still need a
    # conversion.
    if src_dir and p.arch == "qwen35":
        from . import arch_qwen35
        cfg = json.load(open(os.path.join(src_dir, "config.json"), encoding="utf-8"))
        have = {q.key for q in params}
        params += [pnf.Param(k, pnf.PARAM_U32, v)
                   for k, v in arch_qwen35.image_params(cfg).items() if k not in have]
    # So is tok.ignore_merges: a file converted before the key existed gains
    # it from its checkpoint's tokenizer.json, where convert puts it.
    tj = os.path.join(src_dir, "tokenizer.json") if src_dir else None
    if tj and os.path.exists(tj) and "tok.ignore_merges" not in p.params:
        from .convert import ignore_merges
        b = _Params()
        ignore_merges(b, tj, p.params.get("tok.pretok", 0))
        at = next((i + 1 for i, q in enumerate(params) if q.key == "tok.pretok"), len(params))
        params[at:at] = b.params

    # The metadata table is rewritten too, and cardmeta.merge writes only the
    # card's keys. The rest are what convert learned from the checkpoint (a
    # decision model's decide.prompt_sha256, an embedder's embed.* prompts, a
    # reranker's rerank.* frame) or a --meta given at conversion; a retag
    # recomputes none of them, so they stay as the file has them.
    table = cardmeta.merge(card, meta, source)
    for k, v in p.meta.items():
        if k not in cardmeta.ORDER and k not in gendefaults.META_KEYS:
            table.setdefault(k, v)
    # Except a family's prompt and output keys, which are gendefaults' table
    # and so rebuilt, as the gen.* block is: one it no longer names leaves.
    table.update(gendefaults.family_meta(p.arch, chat, p.name, shape))

    print("%s: %s, %s" % (in_path, p.name, p.arch), file=sys.stderr)
    print("  gen defaults: %s" % ("as the file has them: it draws no tokens" if gen is None
                                  else gendefaults.describe(gen) or "none for this family"),
          file=sys.stderr)

    def progress(done, total):
        sys.stderr.write("\r  copying %.0f%%  " % (100.0 * done / max(total, 1)))
        sys.stderr.flush()

    t0 = time.time()
    size, digest = pnf.rewrite_tables(p, out_path, params, table, progress)
    dt = time.time() - t0
    sys.stderr.write("\r" + " " * 24 + "\r")
    print("  wrote %s: %.2f GB in %.1f s (%.0f MB/s), payload sha %s unchanged"
          % (out_path, size / 1e9, dt, size / 1e6 / max(dt, 1e-9), digest[:16]),
          file=sys.stderr)
    p.close()
    return 0
