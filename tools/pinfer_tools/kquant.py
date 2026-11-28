"""K-quant encoders: bf16 -> ggml's block_q4_K and block_q6_K, in numpy.

`quant.py` reads these blocks (dequantize_ggml is the transcription of
ggml-quants.c that every GGUF consumer agrees with); this module writes them.
The search is llama.cpp's own - make_qkx2_quants for Q4_K's per-32 scale and
min, make_qx_quants for Q6_K's per-16 scale - vectorised over every sub-block
of a tensor at once, in float32 like the original. What makes a K-quant worth
having is this search and the importance weights it takes, not the layout:
the README's quantization section has the measurement.

Importance: `qw` is a per-input-column vector (an imatrix row, the mean square
of the activation that multiplies that column, over a calibration text); the
per-weight weight is qw[col] * sqrt(sigma2 + x^2) with sigma2 = 2 * mean(x^2)
over the 256-weight super-block, exactly as quantize_row_q4_K_impl does it.
Without `qw`, Q4_K weights each value by av_x + |x| within its sub-block and
Q6_K by x^2, which is what the no-imatrix reference paths do.

This file is the reference. When accel.device() names a CUDA device,
quantize_rows hands Q4_K and Q6_K to kquant_torch.py instead, which writes
the same bytes (tests/kquantcheck.py) 20-40x faster over a whole convert.
"""
from __future__ import annotations

import numpy as np

from . import accel, pnf, quant

F32 = np.float32
QK_K = 256


def _rint(a):
    return np.rint(a)


# ----------------------------------------------------------------- Q4_K ---

def _qkx2(x, w, nmax, rmin, rdelta, nstep):
    """make_qkx2_quants over [N, n]: returns (scale [N], the_min [N], L [N, n]).
    value ~= scale * L - the_min, L in 0..nmax, the_min >= 0."""
    N, n = x.shape
    mn = np.minimum(x.min(axis=1), F32(0.0))
    mx = x.max(axis=1)
    sum_w = w.sum(axis=1)
    sum_x = (w * x).sum(axis=1)
    flat = mx <= mn                                   # all zero (or degenerate)
    rng = np.where(flat, F32(1.0), mx - mn)
    iscale = F32(nmax) / rng
    scale = F32(1.0) / iscale
    L = np.clip(_rint(iscale[:, None] * (x - mn[:, None])), 0, nmax)
    best = (w * (scale[:, None] * L + mn[:, None] - x) ** 2).sum(axis=1)
    for step in range(nstep + 1):
        isc = (F32(rmin + rdelta * step + nmax)) / rng
        l = np.clip(_rint(isc[:, None] * (x - mn[:, None])), 0, nmax)
        sum_l = (w * l).sum(axis=1)
        sum_l2 = (w * l * l).sum(axis=1)
        sum_xl = (w * l * x).sum(axis=1)
        D = sum_w * sum_l2 - sum_l * sum_l
        ok = D > 0
        Dz = np.where(ok, D, F32(1.0))
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / Dz
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / Dz
        pos = this_min > 0
        l2z = np.where(sum_l2 > 0, sum_l2, F32(1.0))
        this_scale = np.where(pos, sum_xl / l2z, this_scale)
        this_min = np.where(pos, F32(0.0), this_min)
        mad = (w * (this_scale[:, None] * l + this_min[:, None] - x) ** 2).sum(axis=1)
        better = ok & (mad < best)
        L = np.where(better[:, None], l, L)
        best = np.where(better, mad, best)
        scale = np.where(better, this_scale, scale)
        mn = np.where(better, this_min, mn)
    scale = np.where(flat, F32(0.0), scale)
    L = np.where(flat[:, None], 0, L)
    return scale.astype(F32), (-mn).astype(F32), L.astype(np.int32)


def _pack_q4k_scales(ls, lm):
    """[N, 8] 6-bit scales and mins -> [N, 12] bytes, ggml's packing."""
    N = ls.shape[0]
    sc = np.zeros((N, 12), np.uint8)
    for j in range(4):
        sc[:, j] = ls[:, j] | ((ls[:, j + 4] >> 4) << 6)
        sc[:, j + 4] = lm[:, j] | ((lm[:, j + 4] >> 4) << 6)
        sc[:, j + 8] = (ls[:, j + 4] & 0xF) | ((lm[:, j + 4] & 0xF) << 4)
    return sc


def quantize_q4_k(x: np.ndarray, qw: np.ndarray | None = None) -> np.ndarray:
    """[rows, cols] float32 -> [rows, cols/256 * 144] of block_q4_K.
    `qw`: [cols] importance, or None."""
    x = np.ascontiguousarray(x, dtype=F32)
    rows, cols = x.shape
    if cols % QK_K:
        raise ValueError("q4_k needs cols a multiple of 256, got %d" % cols)
    nsb = cols // QK_K
    xs = x.reshape(rows * nsb, 8, 32)                  # every super-block, its 8 sub-blocks
    N = xs.shape[0]
    if qw is None:
        av = np.sqrt((xs * xs).mean(axis=2, keepdims=True))
        w = av + np.abs(xs)
        rmin, rdelta, nstep = -1.0, 0.1, 20
    else:
        sigma2 = (xs * xs).reshape(N, -1).mean(axis=1) * F32(2.0)
        q = np.ascontiguousarray(qw, dtype=F32).reshape(1, nsb, 8, 32)
        q = np.broadcast_to(q, (rows, nsb, 8, 32)).reshape(N, 8, 32)
        w = q * np.sqrt(sigma2[:, None, None] + xs * xs)
        rmin, rdelta, nstep = -0.9, 0.05, 36
    scales, mins, L = _qkx2(xs.reshape(N * 8, 32), w.reshape(N * 8, 32), 15, rmin, rdelta, nstep)
    scales = scales.reshape(N, 8)
    mins = mins.reshape(N, 8)
    max_scale = scales.max(axis=1)
    max_min = mins.max(axis=1)
    inv_scale = np.where(max_scale > 0, F32(63.0) / np.where(max_scale > 0, max_scale, F32(1.0)), F32(0.0))
    inv_min = np.where(max_min > 0, F32(63.0) / np.where(max_min > 0, max_min, F32(1.0)), F32(0.0))
    ls = np.minimum(63, _rint(inv_scale[:, None] * scales)).astype(np.uint8)
    lm = np.minimum(63, _rint(inv_min[:, None] * mins)).astype(np.uint8)
    d16 = (max_scale / F32(63.0)).astype(np.float16)
    dmin16 = (max_min / F32(63.0)).astype(np.float16)
    d = d16.astype(F32)[:, None] * ls.astype(F32)                 # [N, 8] per-sub-block scale
    dm = dmin16.astype(F32)[:, None] * lm.astype(F32)             # [N, 8] per-sub-block min
    dz = np.where(d != 0, d, F32(1.0))
    Lq = np.clip(_rint((xs + dm[:, :, None]) / dz[:, :, None]), 0, 15).astype(np.uint8)
    Lq = np.where((d != 0)[:, :, None], Lq, 0)
    out = np.empty((N, 144), np.uint8)
    out[:, 0:2] = d16.view(np.uint8).reshape(N, 2)
    out[:, 2:4] = dmin16.view(np.uint8).reshape(N, 2)
    out[:, 4:16] = _pack_q4k_scales(ls, lm)
    qs = out[:, 16:144].reshape(N, 4, 32)
    for k in range(4):
        qs[:, k, :] = Lq[:, 2 * k, :] | (Lq[:, 2 * k + 1, :] << 4)
    return out.reshape(rows, nsb * 144)


# ----------------------------------------------------------------- Q6_K ---

def _qx(x, w, nmax):
    """make_qx_quants, rmse_type 1, over [N, n]: returns (scale [N], L [N, n] in 0..2*nmax-1)."""
    N, n = x.shape
    amax = np.abs(x).max(axis=1)
    idx = np.abs(x).argmax(axis=1)
    mx = x[np.arange(N), idx]                          # signed value at the abs max
    dead = amax < F32(1e-15)
    mxz = np.where(dead, F32(1.0), mx)
    iscale = -F32(nmax) / mxz
    L = np.clip(_rint(iscale[:, None] * x), -nmax, nmax - 1)
    sumlx = (w * x * L).sum(axis=1)
    suml2 = (w * L * L).sum(axis=1)
    scale = np.where(suml2 > 0, sumlx / np.where(suml2 > 0, suml2, F32(1.0)), F32(0.0))
    best = scale * sumlx
    for step in range(-9, 10):
        if step == 0:
            continue
        isc = -(F32(nmax + 0.1 * step)) / mxz
        l = np.clip(_rint(isc[:, None] * x), -nmax, nmax - 1)
        slx = (w * x * l).sum(axis=1)
        sl2 = (w * l * l).sum(axis=1)
        better = (sl2 > 0) & (slx * slx > best * sl2)
        L = np.where(better[:, None], l, L)
        ns = slx / np.where(sl2 > 0, sl2, F32(1.0))
        scale = np.where(better, ns, scale)
        best = np.where(better, ns * slx, best)
    scale = np.where(dead, F32(0.0), scale)
    L = np.where(dead[:, None], 0, L)
    return scale.astype(F32), (L + nmax).astype(np.int32)


def quantize_q6_k(x: np.ndarray, qw: np.ndarray | None = None) -> np.ndarray:
    """[rows, cols] float32 -> [rows, cols/256 * 210] of block_q6_K."""
    x = np.ascontiguousarray(x, dtype=F32)
    rows, cols = x.shape
    if cols % QK_K:
        raise ValueError("q6_k needs cols a multiple of 256, got %d" % cols)
    nsb = cols // QK_K
    xs = x.reshape(rows * nsb, 16, 16)
    N = xs.shape[0]
    if qw is None:
        w = xs * xs
    else:
        sigma2 = (xs * xs).reshape(N, -1).mean(axis=1) * F32(2.0)
        q = np.ascontiguousarray(qw, dtype=F32).reshape(1, nsb, 16, 16)
        q = np.broadcast_to(q, (rows, nsb, 16, 16)).reshape(N, 16, 16)
        w = q * np.sqrt(sigma2[:, None, None] + xs * xs)
    scales, _L = _qx(xs.reshape(N * 16, 16), w.reshape(N * 16, 16), 32)
    scales = scales.reshape(N, 16)
    aidx = np.abs(scales).argmax(axis=1)
    max_scale = scales[np.arange(N), aidx]
    max_abs = np.abs(max_scale)
    dead = max_abs < F32(1e-15)
    msz = np.where(dead, F32(1.0), max_scale)
    iscale = -F32(128.0) / msz
    d16 = (F32(1.0) / iscale).astype(np.float16)
    d16 = np.where(dead, np.float16(0.0), d16)
    sc8 = np.minimum(127, _rint(iscale[:, None] * scales)).astype(np.int8)
    d = d16.astype(F32)[:, None] * sc8.astype(F32)               # [N, 16]
    dz = np.where(d != 0, d, F32(1.0))
    Lq = np.clip(_rint(xs / dz[:, :, None]), -32, 31).astype(np.int32) + 32
    Lq = np.where((d != 0)[:, :, None], Lq, 32).astype(np.uint8)    # [N, 16, 16]
    Lf = Lq.reshape(N, 2, 128)                                        # two halves of 128
    out = np.empty((N, 210), np.uint8)
    ql = out[:, 0:128].reshape(N, 2, 64)
    qh = out[:, 128:192].reshape(N, 2, 32)
    q1, q2, q3, q4 = Lf[:, :, 0:32], Lf[:, :, 32:64], Lf[:, :, 64:96], Lf[:, :, 96:128]
    ql[:, :, 0:32] = (q1 & 0xF) | ((q3 & 0xF) << 4)
    ql[:, :, 32:64] = (q2 & 0xF) | ((q4 & 0xF) << 4)
    qh[:, :, :] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6)
    out[:, 192:208] = sc8.view(np.uint8)
    out[:, 208:210] = d16.view(np.uint8).reshape(N, 2)
    return out.reshape(rows, nsb * 210)


# The search is vectorized over every sub-block of what it is handed, and it
# keeps six to eight [N, 32] float32 temporaries alive: on a 128k x 3072
# embedding that is 1.6 GB each and a 13 GB peak, which is what a desktop's
# memory watchdog kills a converter for. Rows are independent - a super-block
# never crosses one - so the encoders take the tensor in row chunks of about
# this many weights and the output is byte-identical to the whole-tensor call.
CHUNK_WEIGHTS = 8 << 20


def _by_rows(fn, x, qw):
    rows, cols = x.shape
    step = max(1, CHUNK_WEIGHTS // cols)
    if rows <= step:
        return fn(x, qw)
    return np.concatenate([fn(x[r:r + step], qw) for r in range(0, rows, step)], axis=0)


def quantize_rows(x: np.ndarray, type_: int, qw: np.ndarray | None = None) -> np.ndarray:
    if type_ in (pnf.Q4_K, pnf.Q6_K) and accel.device() is not None:
        from . import kquant_torch                     # the same bytes, on the card
        accel.say("K-quant search")
        return kquant_torch.quantize_rows(x, type_, qw, accel.device())
    if type_ == pnf.Q4_K:
        return _by_rows(quantize_q4_k, x, qw)
    if type_ == pnf.Q6_K:
        return _by_rows(quantize_q6_k, x, qw)
    return quant.quantize_rows(x, type_)


def dequantize_rows(buf, type_: int, rows: int, cols: int) -> np.ndarray:
    return quant.dequantize_rows(buf, type_, rows, cols)
