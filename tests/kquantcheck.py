#!/usr/bin/env python3
"""kquant_torch against kquant: the CUDA K-quant encoder must write the numpy
encoder's bytes, not bytes that are merely close.

    python3 tests/kquantcheck.py [checkpoint dir ...]

A file must not depend on the machine that built it, so this is an equality
test. The cases are where the two could part: rows of zeros and of -0,
constant rows, one huge outlier, rows of denormals and of values whose scale
underflows, exact ties for the rounding and the argmax, all-positive and
all-negative sub-blocks, and an importance vector with zeros in it; each at
q4_k and q6_k, with and without importance. A checkpoint directory adds a
slice of its embedding and of each of its first layer's matrices.

Skipped with one line, exit 0, without numpy, PyTorch or a CUDA device -
but deciding "no CUDA" costs the ~3 s of importing torch, which is why this
is `make check-kquant` and not part of `make check`.
"""
import glob
import importlib.util
import os
import sys

try:
    import numpy as np
except ImportError:
    print("kquantcheck: no numpy - skipped")
    sys.exit(0)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))

F = np.float32


def synthetic(rng, cols=512):
    yield "normal", rng.standard_normal((64, cols)).astype(F) * F(0.02)
    yield "zeros", np.zeros((4, cols), F)
    yield "-0", np.full((4, cols), -0.0, F)
    m = np.zeros((8, cols), F)
    m[:, ::3] = -0.0
    m[1] = 1.0
    m[3, 5] = 1e-3
    yield "mixed zeros", m
    yield "constant+", np.full((4, cols), 0.5, F)
    yield "constant-", np.full((4, cols), -0.25, F)
    o = rng.standard_normal((16, cols)).astype(F) * F(0.01)
    o[np.arange(16), rng.integers(0, cols, 16)] = F(300.0)
    yield "outlier", o
    o = o.copy()
    o[:, 7] = F(-1e10)
    yield "huge outlier", o
    for e in (-126, -140, -149):
        yield "denormal 2^%d" % e, (rng.standard_normal((16, cols)) * 2.0 ** e).astype(F)
    yield "tiny normal", (rng.standard_normal((8, cols)) * 1e-36).astype(F)
    yield "ties", rng.integers(-8, 8, (32, cols)).astype(F) * F(0.125)
    yield "nonnegative", np.abs(rng.standard_normal((16, cols))).astype(F)
    yield "nonpositive", -np.abs(rng.standard_normal((16, cols))).astype(F)
    s = rng.standard_normal((32, cols)).astype(F)
    s[rng.random((32, cols)) < 0.9] = 0
    yield "sparse", s


def checkpoint(path, rows=128):
    """A slice of the embedding and of every layer-0 matrix, as float32."""
    from pinfer_tools import convert
    src = convert.Safetensors(path)
    for name in sorted(src.index):
        sh = src.shape(name)
        if len(sh) != 2 or sh[1] % 256:
            continue
        if "embed_tokens" in name or ".layers.0." in name:
            r = min(rows, sh[0])
            yield "%s %s" % (os.path.basename(path.rstrip("/")), name), \
                np.ascontiguousarray(src.rows(name, 0, r), dtype=F)


def main(dirs):
    if importlib.util.find_spec("torch") is None:
        print("kquantcheck: no torch - skipped")
        return 0
    import torch
    if not torch.cuda.is_available():
        print("kquantcheck: torch sees no CUDA device - skipped")
        return 0
    from pinfer_tools import kquant, kquant_torch, pnf
    dev = torch.device("cuda")
    rng = np.random.default_rng(1)
    cases = list(synthetic(rng))
    for d in dirs:
        if glob.glob(os.path.join(d, "*.safetensors")):
            cases += list(checkpoint(d))
    bad = blocks = 0
    enc = {pnf.Q4_K: ("q4_k", kquant.quantize_q4_k), pnf.Q6_K: ("q6_k", kquant.quantize_q6_k)}
    for label, x in cases:
        cols = x.shape[1]
        qw = np.exp(rng.standard_normal(cols) * 1.5).astype(F)
        qz = qw.copy()
        qz[:cols // 3] = 0
        for t, (tn, fn) in enc.items():
            for qn, q in (("", None), (" qw", qw), (" qw with zeros", qz)):
                with np.errstate(all="ignore"):
                    want = fn(x, q)
                got = kquant_torch.quantize_rows(x, t, q, dev)
                blocks += x.size // 256
                if not np.array_equal(want, got):
                    bad += 1
                    n = int((want != got).sum())
                    print("  FAIL %s %s%s: %d of %d bytes differ" % (label, tn, qn, n, want.size))
    print("kquantcheck: %d cases, %d blocks, %s" % (
        len(cases) * 6, blocks, "%d differ" % bad if bad else "byte-identical"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
