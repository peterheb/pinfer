"""pinfer-tools: convert models into .pnf, and check that the result is right.

Conversion is offline and in Python on purpose (SPEC section 9): numpy has
correct fp16, the quantization decisions are easier to see here than in C, and
the same package does the validation tooling the engine is checked against.
"""
from __future__ import annotations

import argparse
import sys

from . import pnf


def _type(s):
    from .convert import parse_type
    return parse_type(s)


def _arch_of(model):
    """The architecture of a .pnf, or of an HF directory's config.json."""
    import json
    import os
    if os.path.isdir(model):
        cfg = json.load(open(os.path.join(model, "config.json")))
        from .convert import detect_arch
        return detect_arch(cfg)
    p = pnf.Pnf(model)
    arch = p.arch
    p.close()
    return arch


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pinfer-tools", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="checkpoint or GGUF -> .pnf")
    c.add_argument("input", help="an HF checkpoint directory or a .gguf file")
    c.add_argument("output")
    c.add_argument("--type", default="q4_1", help="q4_1 (default) or q8_0: the type for the "
                   "big matrices that have to be quantized here")
    c.add_argument("--lmhead", default=None, help="type for the output projection "
                   "(default q8_0 in a q4_1 build; from a GGUF, whatever the source chose)")
    c.add_argument("--embed", default=None, help="type for the token embedding")
    c.add_argument("--name", default=None)
    c.add_argument("--max-seq", type=int, default=0, help="override max_seq_len")

    i = sub.add_parser("info", help="header, params, tensor table, tokenizer")
    i.add_argument("model")
    i.add_argument("--digests", action="store_true", help="add per-tensor sha256")

    cm = sub.add_parser("compare", help="two .pnf files tensor by tensor, in float")
    cm.add_argument("a")
    cm.add_argument("b")
    cm.add_argument("--rows", type=int, default=64, help="rows per tensor to compare")

    r = sub.add_parser("ref", help="the float64 numpy reference forward")
    r.add_argument("model", help="a .pnf, or an HF directory with --arch")
    r.add_argument("--ids", required=True, help="comma-separated token ids")
    r.add_argument("--top", type=int, default=5)
    r.add_argument("--arch", default=None, help="llama (default: the .pnf's arch)")
    r.add_argument("--hf-dir", default=None, help="run from the bf16 checkpoint instead "
                   "of the .pnf's quantized weights")
    r.add_argument("--save-logits", default=None, help="write the final logits as .npy")

    n = sub.add_parser("nllcmp", help="paired comparison of two ppl --dump-nll files")
    n.add_argument("a")
    n.add_argument("b")

    bb = sub.add_parser("bytebudget", help="where a .pnf's bytes go, and what decode reads")
    bb.add_argument("model")

    df = sub.add_parser("decodefit", help="fit decode time against bytes read")
    df.add_argument("--1b", dest="one_b", action="store_true")
    df.add_argument("--2b", dest="two_b", action="store_true")
    df.add_argument("--model", default=None, help="price a .pnf against the fit")

    a = ap.parse_args(argv)

    if a.cmd == "convert":
        from .convert import convert, Options
        opt = Options(wtype=_type(a.type),
                      lmhead=_type(a.lmhead) if a.lmhead else None,
                      embed=_type(a.embed) if a.embed else None,
                      name=a.name, max_seq=a.max_seq)
        convert(a.input, a.output, opt)
        return 0
    if a.cmd == "info":
        from . import info
        info.run(a.model, a.digests)
        return 0
    if a.cmd == "compare":
        from . import compare
        return compare.run(a.a, a.b, a.rows)
    if a.cmd == "ref":
        # one reference per architecture; the .pnf says which, or --arch does
        # when the weights are being read from an HF checkpoint.
        from . import ref_llama
        arch = a.arch or _arch_of(a.model)
        if arch == "lfm2":
            from . import ref_lfm2
            return ref_lfm2.run(a.model, a.ids, a.top, a.arch, a.hf_dir, a.save_logits)
        if arch not in (None, "llama"):
            raise SystemExit("ref: no reference forward for arch %r yet" % arch)
        return ref_llama.run(a.model, a.ids, a.top, a.arch, a.hf_dir, a.save_logits)
    if a.cmd == "nllcmp":
        from . import nllcmp
        return nllcmp.run(a.a, a.b)
    if a.cmd == "bytebudget":
        from . import bytebudget
        return bytebudget.run(a.model)
    if a.cmd == "decodefit":
        from . import decodefit
        return decodefit.run(a.one_b, a.two_b, a.model)
    return 1


if __name__ == "__main__":
    sys.exit(main())
