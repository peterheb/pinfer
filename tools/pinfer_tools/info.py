"""info: everything a .pnf says about itself.

The first thing to run on a file that will not load, and — with --digests —
the way two builds of the same model are compared tensor by tensor:

    pinfer-tools info a.pnf --digests > a.txt
    pinfer-tools info b.pnf --digests > b.txt
    diff a.txt b.txt

The digests are taken over the scales and the quants separately, so a
difference in a scale (a rounding question) is distinguishable from a
difference in the integers (a layout question).

The same command reads the two adapter formats, which is where the digest an
adapter was built against is printed beside the one its base carries:

    pinfer-tools info tuned.pna
    pinfer-tools info model.pnf | grep 'payload sha'
"""
from __future__ import annotations

import hashlib
import math
import struct

from . import pnf, tokblob


def tensor_digests(p: pnf.Pnf, d):
    raw = bytes(p.raw(d))
    rows, cols = d.rows, d.cols
    rb = pnf.row_bytes(d.type, cols)
    nb = cols // pnf.QK
    # q4_k keeps its scales inside each 144-byte block rather than in a run
    # up front, so it has no scale/quant split to digest separately: nsc 0
    # makes the quants digest the whole row, which is the honest answer.
    # q4_0's run is one fp16 a block, like q8_0's.
    nsc = {pnf.Q8_0: 2 * nb, pnf.Q4_1: 4 * nb, pnf.Q4_0: 2 * nb}.get(d.type, 0)
    qoff = (nsc + 15) & ~15
    q, s, whole = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    whole.update(raw)
    for r in range(rows):
        row = raw[r * rb:(r + 1) * rb]
        s.update(row[:nsc])
        q.update(row[qoff:])
    return whole.hexdigest(), q.hexdigest(), s.hexdigest()


def adapter_info(path, magic):
    """A .pnv or .pna prints what the engine checks it against: the hook
    layers and vector norms for a steering vector, the base digest and the
    bound targets for an adapter."""
    blob = open(path, "rb").read()
    print("%s" % path)
    if magic == pnf.PNV_MAGIC:
        hdr, ents = pnf.read_pnv(path)
        print("  kind          steering vector (.pnv)")
        print("  model         %s" % hdr["model"])
        print("  geometry      hidden %d, %d layers" % (hdr["hidden"], hdr["n_layers"]))
        print("  entries       %d" % hdr["n_entries"])
        for layer, scale, v in ents:
            n = math.sqrt(sum(float(x) * float(x) for x in v))
            print("    layer %-3d scale %-8g |v| %.4f" % (layer, scale, n))
        return 0

    _m, version, name, digest, rank, rp, alpha, n, _off, _ = \
        struct.unpack(pnf.PNA_HDR_FMT, blob[:pnf.PNA_HDR_SIZE])
    print("  kind          LoRA adapter (.pna)")
    print("  version       %d" % version)
    print("  base model    %s" % pnf._cstr(name))
    print("  base digest   %s" % digest.hex())
    print("  rank          %d (padded to %d), alpha %g, so B(Ax) scales by %g"
          % (rank, rp, alpha, alpha / rank))
    print("  targets       %d" % n)
    for i in range(n):
        o = pnf.PNA_HDR_SIZE + i * pnf.PNA_TGT_SIZE
        nm, ty, _p, off_a, off_b = struct.unpack(pnf.PNA_TGT_FMT,
                                                 blob[o:o + pnf.PNA_TGT_SIZE])
        print("    %-20s %-5s  A at %-10d B at %-10d"
              % (pnf._cstr(nm), pnf.TYPE_NAMES.get(ty, "?"), off_a, off_b))
    return 0


def run(path, digests=False):
    magic = struct.unpack("<I", open(path, "rb").read(4))[0]
    if magic in (pnf.PNV_MAGIC, pnf.PNA_MAGIC):
        return adapter_info(path, magic)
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
    if p.meta:
        print("  metadata (%d)" % len(p.meta))
        for k, v in p.meta.items():
            print("    %-20s %s" % (k, v))
        print()
    gen = [k for k in p.param_order if k.startswith("gen.")]
    print("  params (%d)" % (len(p.params) - len(gen)))
    for k in p.param_order:
        if k.startswith("gen."):
            continue                 # printed as their own block below
        v = p.params[k]
        print("    %-20s %s" % (k, ("%g" % v) if isinstance(v, float) else v))
    print()
    for prefix, title in (("gen.", "sampling defaults"),
                          ("gen.think.", "sampling defaults, thinking")):
        keys = [k for k in gen if k.startswith(prefix)
                and "." not in k[len(prefix):]]
        if not keys:
            continue
        print("  %s (%d)" % (title, len(keys)))
        for k in keys:
            v = p.params[k]
            print("    %-20s %s" % (k[len(prefix):], ("%g" % v) if isinstance(v, float) else v))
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
