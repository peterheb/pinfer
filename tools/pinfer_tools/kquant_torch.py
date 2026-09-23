"""kquant.py's Q4_K and Q6_K encoders again, in PyTorch, for a CUDA device.

Same search, same float32 operations in the same order, so the same bytes:
kquant.py is the reference and this file is only allowed to be faster. What
makes that hold, each point checked on numpy 2.5.3 / torch 2.11+cu128:

  * numpy sums a contiguous float32 axis pairwise - eight interleaved
    accumulators, combined ((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7)), halves above
    128 - and adds the result to the identity 0. torch's reductions use
    another order, so _sum spells numpy's out one add at a time (0 of 600k
    random heavy-tailed rows differ at n = 16, 32 and 256).
  * No op here fuses: every eager op is its own kernel, so a*b+c rounds twice
    as numpy does. div, mul, add, sub, sqrt, round (half to even) and the
    float16 conversion agree with numpy on 20M random bit patterns,
    denormals included, but only tensor-by-tensor: torch divides by a Python
    scalar as a multiply by its reciprocal (14M of 20M differ for x / 63),
    so every constant divisor or dividend is a device tensor (_k).
  * Which zero or NaN comes out of a min, max or clip reaches the file
    through the float16 d and dmin, so they follow numpy's rules, measured:
    a max over a super-block's 8 scales keeps the later of two equal values
    and propagates NaN; clip keeps -0 at a bound of 0; argmax takes the first.

One known difference: a q6_k block whose w*x*L overflows float32 (|x| above
about 1e11) gets a NaN d, and a NaN's bits are the processor's - 0xFE00 from
x86 numpy, 0x7FFF from the GPU. No weight is within ten orders of that.

Checked: 217 real bf16 tensors (Llama-3.2-1B and granite-4.0-1b with their
importance matrices, Qwen3.5-2B with a synthetic one; embeddings, 16-row
projections, vision and MTP matrices), 12.45M super-blocks, 0 bytes differ;
Llama-3.2-1B converted whole at q4_k, q4_k + imatrix and q6_k has the same
payload sha on both devices. tests/kquantcheck.py keeps the edge cases.

Speed, RTX 5090 against numpy on a desktop CPU under load: 17-140x per
tensor (the search is launch-bound on a busy host: 33-190 Mw/s here, about
3x that with the CPU idle); the Llama-3.2-1B convert goes 610 s -> 36 s at
q4_k, 982 s -> 24 s with the imatrix, 453 s -> 18 s at q6_k.
"""
from __future__ import annotations

import numpy as np
import torch

from . import pnf

QK_K = 256

# Rows per chunk: about this many weights, which peaks at 2.4 GB on the
# card (the numpy path uses 8M because its temporaries live in host memory).
CHUNK_WEIGHTS = 64 << 20


def _k(v, dev):
    """A float32 constant as a device tensor, rounded to float32 by numpy."""
    return torch.tensor(float(np.float32(v)), dtype=torch.float32, device=dev)


def _pairwise(t):
    """numpy's pairwise_sum over the last axis, n a multiple of 8, n <= 128."""
    v = t.unflatten(-1, (t.shape[-1] // 8, 8))
    r = v[..., 0, :]
    for i in range(1, v.shape[-2]):
        r = r + v[..., i, :]
    r = r[..., 0::2] + r[..., 1::2]              # r0+r1, r2+r3, r4+r5, r6+r7
    r = r[..., 0::2] + r[..., 1::2]
    return r[..., 0] + r[..., 1]


def _sum(t):
    """np.sum(t, axis=-1) for float32 t, bit for bit (n = 16, 32 or 256)."""
    n = t.shape[-1]
    if n > 128:
        h = n // 2 - (n // 2) % 8
        s = _pairwise(t[..., :h]) + _pairwise(t[..., h:])
    else:
        s = _pairwise(t)
    return torch.where(s == 0, torch.zeros_like(s), s)   # 0 + s: -0 -> +0


def _max(t):
    """np.max(t, axis=-1): left to right, a tie takes the later value, NaN wins."""
    r = t[..., 0]
    for i in range(1, t.shape[-1]):
        c = t[..., i]
        r = torch.where(((c >= r) | torch.isnan(c)) & ~torch.isnan(r), c, r)
    return r


def _argmax(t):
    """np.argmax(t, axis=-1): the first maximum, or the first NaN."""
    n = t.shape[-1]
    ar = torch.arange(n, device=t.device).expand_as(t)
    big = torch.full_like(ar, n)
    nan = torch.isnan(t)
    first_max = torch.where(t == t.amax(-1, keepdim=True), ar, big).amin(-1)
    first_nan = torch.where(nan, ar, big).amin(-1)
    return torch.where(nan.any(-1), first_nan, first_max)


def _clip(t, lo, hi):
    """np.clip with scalar bounds: keeps x (and its zero sign) unless beyond one."""
    t = torch.where(t < lo, float(lo), t)
    return torch.where(t > hi, float(hi), t)


def _minimum(a, b):
    """np.minimum(a, b): b unless a < b, except a NaN a."""
    return torch.where((a < b) | torch.isnan(a), a, b)


# ----------------------------------------------------------------- Q4_K ---

def _qkx2(x, w, nmax, rmin, rdelta, nstep):
    """kquant._qkx2 without L (the encoder recomputes it): (scale, the_min)."""
    dev = x.device
    one, zero = _k(1.0, dev), _k(0.0, dev)
    mn = _minimum(x.amin(1), zero)
    mx = x.amax(1)
    sum_w = _sum(w)
    sum_x = _sum(w * x)
    flat = mx <= mn
    rng = torch.where(flat, one, mx - mn)
    iscale = _k(nmax, dev) / rng
    scale = one / iscale
    L = _clip(torch.round(iscale[:, None] * (x - mn[:, None])), 0, nmax)
    d = scale[:, None] * L + mn[:, None] - x
    best = _sum(w * (d * d))
    for step in range(nstep + 1):
        isc = _k(rmin + rdelta * step + nmax, dev) / rng
        l = _clip(torch.round(isc[:, None] * (x - mn[:, None])), 0, nmax)   # mn as updated
        wl = w * l
        sum_l = _sum(wl)
        sum_l2 = _sum(wl * l)
        sum_xl = _sum(wl * x)
        D = sum_w * sum_l2 - sum_l * sum_l
        ok = D > 0
        Dz = torch.where(ok, D, one)
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / Dz
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / Dz
        pos = this_min > 0
        l2z = torch.where(sum_l2 > 0, sum_l2, one)
        this_scale = torch.where(pos, sum_xl / l2z, this_scale)
        this_min = torch.where(pos, zero, this_min)
        d = this_scale[:, None] * l + this_min[:, None] - x
        mad = _sum(w * (d * d))
        better = ok & (mad < best)
        best = torch.where(better, mad, best)
        scale = torch.where(better, this_scale, scale)
        mn = torch.where(better, this_min, mn)
    scale = torch.where(flat, zero, scale)
    return scale, -mn


def _importance(xs, xx, qw, rows, nsb):
    """kquant's qw[col] * sqrt(sigma2 + x^2), sigma2 = 2 * mean(x^2) per super-block."""
    N, a, b = xs.shape
    sigma2 = (_sum(xx.reshape(N, QK_K)) / _k(QK_K, xs.device)) * 2.0
    q = qw.reshape(1, nsb, a, b).expand(rows, nsb, a, b).reshape(N, a, b)
    return q * torch.sqrt(sigma2[:, None, None] + xx)


def _q4_k(x, qw):
    rows, cols = x.shape
    nsb = cols // QK_K
    dev = x.device
    one, zero, c63 = _k(1.0, dev), _k(0.0, dev), _k(63.0, dev)
    xs = x.reshape(rows * nsb, 8, 32)
    N = xs.shape[0]
    xx = xs * xs
    if qw is None:
        av = torch.sqrt(_sum(xx) / _k(32, dev))
        w = av[:, :, None] + xs.abs()
        rmin, rdelta, nstep = -1.0, 0.1, 20
    else:
        w = _importance(xs, xx, qw, rows, nsb)
        rmin, rdelta, nstep = -0.9, 0.05, 36
    del xx
    scales, mins = _qkx2(xs.reshape(N * 8, 32), w.reshape(N * 8, 32), 15, rmin, rdelta, nstep)
    del w
    scales = scales.reshape(N, 8)
    mins = mins.reshape(N, 8)
    max_scale = _max(scales)
    max_min = _max(mins)
    ps, pm = max_scale > 0, max_min > 0
    inv_scale = torch.where(ps, c63 / torch.where(ps, max_scale, one), zero)
    inv_min = torch.where(pm, c63 / torch.where(pm, max_min, one), zero)
    ls = _minimum(c63, torch.round(inv_scale[:, None] * scales)).to(torch.uint8)
    lm = _minimum(c63, torch.round(inv_min[:, None] * mins)).to(torch.uint8)
    d16 = (max_scale / c63).half()
    dmin16 = (max_min / c63).half()
    d = d16.float()[:, None] * ls.float()
    dm = dmin16.float()[:, None] * lm.float()
    nz = d != 0
    dz = torch.where(nz, d, one)
    Lq = _clip(torch.round((xs + dm[:, :, None]) / dz[:, :, None]), 0, 15).to(torch.uint8)
    Lq = torch.where(nz[:, :, None], Lq, torch.zeros_like(Lq))
    lo, hi = ls[:, 4:], lm[:, 4:]
    sc = torch.cat([ls[:, :4] | ((lo >> 4) << 6),
                    lm[:, :4] | ((hi >> 4) << 6),
                    (lo & 0xF) | ((hi & 0xF) << 4)], dim=1)
    qs = (Lq[:, 0::2] | (Lq[:, 1::2] << 4)).reshape(N, 128)
    out = torch.cat([d16.view(torch.uint8).reshape(N, 2),
                     dmin16.view(torch.uint8).reshape(N, 2), sc, qs], dim=1)
    return out.reshape(rows, nsb * 144)


# ----------------------------------------------------------------- Q6_K ---

def _qx(x, w, nmax):
    """kquant._qx without L: the scale of each [16] sub-block."""
    dev = x.device
    one, zero = _k(1.0, dev), _k(0.0, dev)
    amax = x.abs().amax(1)
    mx = x.gather(1, _argmax(x.abs())[:, None]).squeeze(1)
    dead = amax < _k(1e-15, dev)
    mxz = torch.where(dead, one, mx)
    iscale = _k(-nmax, dev) / mxz
    L = _clip(torch.round(iscale[:, None] * x), -nmax, nmax - 1)
    wx = w * x
    sumlx = _sum(wx * L)
    suml2 = _sum((w * L) * L)
    p = suml2 > 0
    scale = torch.where(p, sumlx / torch.where(p, suml2, one), zero)
    best = scale * sumlx
    for step in range(-9, 10):
        if step == 0:
            continue
        isc = -_k(nmax + 0.1 * step, dev) / mxz
        l = _clip(torch.round(isc[:, None] * x), -nmax, nmax - 1)
        slx = _sum(wx * l)
        sl2 = _sum((w * l) * l)
        p = sl2 > 0
        better = p & (slx * slx > best * sl2)
        ns = slx / torch.where(p, sl2, one)
        scale = torch.where(better, ns, scale)
        best = torch.where(better, ns * slx, best)
    return torch.where(dead, zero, scale)


def _q6_k(x, qw):
    rows, cols = x.shape
    nsb = cols // QK_K
    dev = x.device
    one = _k(1.0, dev)
    xs = x.reshape(rows * nsb, 16, 16)
    N = xs.shape[0]
    xx = xs * xs
    w = xx if qw is None else _importance(xs, xx, qw, rows, nsb)
    scales = _qx(xs.reshape(N * 16, 16), w.reshape(N * 16, 16), 32).reshape(N, 16)
    del w, xx
    max_scale = scales.gather(1, _argmax(scales.abs())[:, None]).squeeze(1)
    dead = max_scale.abs() < _k(1e-15, dev)
    msz = torch.where(dead, one, max_scale)
    iscale = _k(-128.0, dev) / msz
    d16 = (one / iscale).half()
    d16 = torch.where(dead, torch.zeros_like(d16), d16)
    sc8 = _minimum(_k(127.0, dev), torch.round(iscale[:, None] * scales)).to(torch.int8)
    d = d16.float()[:, None] * sc8.float()
    nz = d != 0
    dz = torch.where(nz, d, one)
    Lq = _clip(torch.round(xs / dz[:, :, None]), -32, 31).to(torch.int32) + 32
    Lq = torch.where(nz[:, :, None], Lq, torch.full_like(Lq, 32)).to(torch.uint8)
    Lf = Lq.reshape(N, 2, 128)
    q1, q2, q3, q4 = Lf[:, :, 0:32], Lf[:, :, 32:64], Lf[:, :, 64:96], Lf[:, :, 96:128]
    ql = torch.cat([(q1 & 0xF) | ((q3 & 0xF) << 4),
                    (q2 & 0xF) | ((q4 & 0xF) << 4)], dim=2).reshape(N, 128)
    qh = ((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6)).reshape(N, 64)
    out = torch.cat([ql, qh, sc8.view(torch.uint8), d16.view(torch.uint8).reshape(N, 2)], dim=1)
    return out.reshape(rows, nsb * 210)


def quantize_rows(x: np.ndarray, type_: int, qw, dev) -> np.ndarray:
    """kquant.quantize_rows for Q4_K / Q6_K on `dev`: the same bytes, as numpy."""
    fn, bpb = {pnf.Q4_K: (_q4_k, 144), pnf.Q6_K: (_q6_k, 210)}[type_]
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, cols = x.shape
    if cols % QK_K:
        raise ValueError("%s needs cols a multiple of 256, got %d"
                         % ("q4_k" if type_ == pnf.Q4_K else "q6_k", cols))
    q = None if qw is None else torch.from_numpy(
        np.ascontiguousarray(qw, dtype=np.float32)).to(dev)
    out = np.empty((rows, cols // QK_K * bpb), np.uint8)
    step = max(1, CHUNK_WEIGHTS // cols)
    with torch.no_grad():
        for r in range(0, rows, step):
            xt = torch.from_numpy(x[r:r + step]).to(dev)
            out[r:r + step] = fn(xt, q).cpu().numpy()
    return out
