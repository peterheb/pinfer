"""info: everything a .pnf says about itself.

The first thing to run on a file that will not load, and — with --digests —
the way two builds of the same model are compared tensor by tensor:

    pinfer-tools info a.pnf --digests > a.txt
    pinfer-tools info b.pnf --digests > b.txt
    diff a.txt b.txt

The digests are taken over the scales and the quants separately, so a
difference in a scale (a rounding question) is distinguishable from a
difference in the integers (a layout question).
"""
from __future__ import annotations

import hashlib

from . import pnf, tokblob


def tensor_digests(p: pnf.Pnf, d):
    raw = bytes(p.raw(d))
    rows, cols = d.rows, d.cols
    rb = pnf.row_bytes(d.type, cols)
    nb = cols // pnf.QK
    nsc = {pnf.Q8_0: 2 * nb, pnf.Q4_1: 4 * nb}.get(d.type, 0)
    qoff = (nsc + 15) & ~15
    q, s, whole = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    whole.update(raw)
    for r in range(rows):
        row = raw[r * rb:(r + 1) * rb]
        s.update(row[:nsc])
        q.update(row[qoff:])
    return whole.hexdigest(), q.hexdigest(), s.hexdigest()


def run(path, digests=False):
    p = pnf.Pnf(path)
    print("%s" % path)
    print("  arch          %s" % p.arch)
    print("  name          %s" % p.name)
    print("  version       %d" % p.version)
    print("  weight type   %s   (%s)" % (pnf.TYPE_NAMES.get(p.weight_type, "?"),
                                         pnf.SRC_NAMES.get(p.quant_source, "?")))
    print("  payload sha   %s" % p.digest.hex())
    print("  data offset   %d" % p.data_off)
    print()
    print("  params (%d)" % len(p.params))
    for k in p.param_order:
        v = p.params[k]
        print("    %-20s %s" % (k, ("%g" % v) if isinstance(v, float) else v))
    print()
    tok = tokblob.parse(p.tok_blob())
    print("  tokenizer     %d tokens, %d merges, %d added, %.1f KB strings"
          % (tok["n_vocab"], tok["n_merges"], tok["n_added"], tok["strings_size"] / 1024.0))
    print("  pre-tokenizer %s (%d)" % (tokblob.PRETOK_NAMES.get(p.params.get("tok.pretok"), "?"),
                                       p.params.get("tok.pretok", -1)))
    print("  chat template %s (%d)" % (tokblob.CHAT_NAMES.get(p.params.get("tok.chat"), "?"),
                                       p.params.get("tok.chat", -1)))
    bos = p.params.get("tok.bos", -1)
    print("  bos           %d %s" % (bos, _piece(tok, bos)))
    for i in range(p.params.get("tok.n_eos", 0)):
        e = p.params.get("tok.eos%d" % i, -1)
        print("  eos%d          %d %s" % (i, e, _piece(tok, e)))
    print()
    total = 0
    print("  %-20s %-5s %14s %10s%s" % ("tensor", "type", "shape", "MB",
                                        "   sha256 / quants / scales" if digests else ""))
    for d in p.tensors:
        total += d.nbytes
        shape = "x".join(str(x) for x in d.dims)
        line = "  %-20s %-5s %14s %10.2f" % (d.name, pnf.TYPE_NAMES.get(d.type, "?"),
                                             shape, d.nbytes / 1e6)
        if digests:
            w, q, s = tensor_digests(p, d)
            line += "   %s %s %s" % (w[:16], q[:16], s[:16])
        print(line)
    print()
    print("  %d tensors, %.1f MB of weights" % (len(p.tensors), total / 1e6))
    p.close()


def _piece(tok, i):
    if i is None or i < 0 or i >= tok["n_vocab"]:
        return ""
    return repr(tokblob.piece(tok, i).decode("utf-8", "replace"))
