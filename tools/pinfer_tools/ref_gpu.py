"""The reference forward's float64 work on a CUDA card, for when
accel.device() has one: linear(), attend() and spark's gelu(), each called
from its numpy twin in ref_llama/ref_spark and returning a numpy array, so
nothing above them knows which ran.

Everything stays float64 on the card, so what changes is the summation order
and nothing else: an importance matrix agrees with numpy's to ~1e-12 before
its float32 cast, and the four full 32-chunk matrices checked (granite-4.0-1b,
4.2-3b, 4.2-8b, spark-x2.5-4b) came out bit for bit after it. That is not a
guarantee: a 1e-15 difference can land on a float32 rounding boundary, and
granite-4.0-350m's 100352 saved logits differ in one element, by one ulp.
Close to rounding, not bit-exact - unlike kquant_torch, whose bytes are.
TF32 and the reduced-precision
reduction flags only reach float32/half matmuls; checked: flipping them all
changes no bit of a float64 product.

The numpy path reads and converts every weight for every one of the 32
chunks. Here each matrix is uploaded once and kept in the narrowest form that
holds it exactly - bf16 for a checkpoint, float32 for a .pnf whose dequantized
rows are not all bf16 - and upcast to float64 a row chunk at a time for the
product. A matrix that does not fit under HEADROOM is streamed from the host
every call.

Measured on granite-4.2-3b, a 512-token chunk: 49 s in numpy (load average
~15 on 32 cores), 13 s here, ~4 s of it the card's matmuls and the rest the
numpy between them (norms, RoPE, SiLU, the imatrix sums).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import accel

# bytes left free on the card after a matrix is cached: the float64 working
# set (one row chunk of the widest matrix is ~1 GB) plus room for whatever
# else shares the card
HEADROOM = 8 << 30

_cache = {}           # Mat.key -> the matrix on the card


def _available(dev):
    free, _ = torch.cuda.mem_get_info(dev)
    return free + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)


def _f64(a):
    return torch.from_numpy(np.require(a, np.float64, "CW")).to(accel.device())


def _rows(W, r0, r1, dev):
    return torch.from_numpy(np.require(W.get32(r0, r1), np.float32, "CW")).to(dev)


def _upload(W, dev, chunk):
    """W on the card as bf16, or as float32 from the first row bf16 would
    round."""
    w = torch.empty((W.rows, W.cols), dtype=torch.bfloat16, device=dev)
    for r0 in range(0, W.rows, chunk):
        r1 = min(W.rows, r0 + chunk)
        t = _rows(W, r0, r1, dev)
        if w.dtype == torch.bfloat16:
            b = t.to(torch.bfloat16)
            if torch.equal(b.float(), t):
                w[r0:r1] = b
                continue
            w = w.float()             # the rows before this one were exact
        w[r0:r1] = t
    return w


def linear(W, x, chunk):
    dev = accel.device()
    accel.say("reference matmuls")
    w = _cache.get(W.key)
    if w is None and _available(dev) - 4 * W.rows * W.cols > HEADROOM:
        w = _cache[W.key] = _upload(W, dev, chunk)
    xt = _f64(x)
    out = torch.empty((x.shape[0], W.rows), dtype=torch.float64, device=dev)
    for r0 in range(0, W.rows, chunk):
        r1 = min(W.rows, r0 + chunk)
        wc = w[r0:r1] if w is not None else _rows(W, r0, r1, dev)
        out[:, r0:r1] = xt @ wc.double().T
    return out.cpu().numpy()


def attend(q, k, v, mask, scaled):
    """ref_llama.attend, float64 on the card. Measured on granite-4.0-1b under
    a load average of 40-100: numpy's batched float64 matmuls here took ~0.9 s
    a layer (OpenBLAS's 32 threads fighting everything else for the cores),
    which left the forward at 52 s a chunk once linear() had moved; with
    this it is 5.5 s. The norms, RoPE and the imatrix sums stay in numpy,
    ~1.5 s of that."""
    T, H, D = q.shape
    rep = H // k.shape[1]
    qh = _f64(q).transpose(0, 1)
    kh = _f64(k).repeat_interleave(rep, dim=1).transpose(0, 1)
    vh = _f64(v).repeat_interleave(rep, dim=1).transpose(0, 1)
    s = scaled(qh @ kh.transpose(1, 2)) + _f64(mask)
    s = s - s.amax(-1, keepdim=True)
    e = torch.exp(s)
    p = e / e.sum(-1, keepdim=True)
    return (p @ vh).transpose(0, 1).reshape(T, H * D).cpu().numpy()


def gelu(x):
    """ref_spark.gelu with the card's erf. The numpy one calls math.erf per
    element: 24 s of a 30 s chunk on Spark-X2.5-1.7B."""
    t = _f64(x)
    return (0.5 * t * (1.0 + torch.erf(t / math.sqrt(2.0)))).cpu().numpy()
