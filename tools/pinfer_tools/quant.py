"""Quantization: pinfer's two runtime weight types, and ggml's block formats.

Two jobs, and the difference between them is the whole reason this converter
exists:

  * quantize   a bf16 checkpoint into q8_0 / q4_1
  * repack     an official GGUF's own integers into q8_0 / q4_1 / q4_0 without
               re-rounding them. Q4_K_M's mixed allocation (attn_v, ffn_down
               and the output projection promoted to Q6_K on about half the
               layers) was chosen with information we do not have; carrying it
               across is worth ~5% perplexity over a uniform q4_1 from bf16.

Everything is computed in float32, in the same order the engine's scalar
reference would, so the rounding is reproducible rather than approximately
right. numpy's float16 conversion is round-to-nearest-even *including
subnormals*, which is the one piece of arithmetic a hand-written converter
tends to get wrong: ggml stores a Q6_K super-scale as a subnormal, and halving
it silently halves a whole tensor.
"""
from __future__ import annotations

import numpy as np

from . import pnf

# ggml block types, from ggml.h. Only the ones a supported checkpoint uses.
GGML_F32, GGML_F16 = 0, 1
GGML_Q4_0, GGML_Q4_1 = 2, 3
GGML_Q8_0 = 8
GGML_Q4_K, GGML_Q6_K = 12, 14
GGML_BF16 = 30

GGML_NAMES = {GGML_F32: "f32", GGML_F16: "f16", GGML_Q4_0: "q4_0", GGML_Q4_1: "q4_1",
              GGML_Q8_0: "q8_0", GGML_Q4_K: "q4_k", GGML_Q6_K: "q6_k", GGML_BF16: "bf16"}

# elements per block, bytes per block
GGML_GEOM = {GGML_Q4_0: (32, 18), GGML_Q4_1: (32, 20), GGML_Q8_0: (32, 34),
             GGML_Q4_K: (256, 144), GGML_Q6_K: (256, 210)}

F32 = np.float32


def ggml_row_bytes(ggml_type: int, cols: int) -> int:
    if ggml_type == GGML_F32:
        return cols * 4
    if ggml_type in (GGML_F16, GGML_BF16):
        return cols * 2
    if ggml_type not in GGML_GEOM:
        raise SystemExit("ggml type %d is not one this converter reads (it knows %s)"
                         % (ggml_type, ", ".join(sorted(GGML_NAMES.values()))))
    qk, bs = GGML_GEOM[ggml_type]
    if cols % qk:
        raise SystemExit("row of %d is not a multiple of the block size %d" % (cols, qk))
    return cols // qk * bs


def _u16_view(a: np.ndarray) -> np.ndarray:
    """Reinterpret the last axis (pairs of bytes) as little-endian u16."""
    return np.ascontiguousarray(a).view(np.uint16)


def f16_to_f32(u16: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(u16).view(np.float16).astype(F32)


def f32_to_f16_bits(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.astype(np.float16)).view(np.uint16)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    """bf16 -> f32 is a 16-bit shift, exactly."""
    return (np.ascontiguousarray(u16).astype(np.uint32) << 16).view(np.float32)


# ------------------------------------------------------------- quantize ----

def quantize_q8_0(x: np.ndarray) -> np.ndarray:
    """[rows, cols] float32 -> the q8_0 row layout, one row per output row.

    d = max|x| / 127 rounded to fp16, then the *stored* scale is read back
    before dividing, so the engine's dequantization is exact rather than off by
    the fp16 rounding of the scale.
    """
    x = np.ascontiguousarray(x, dtype=F32)
    rows, cols = x.shape
    nb = cols // pnf.QK
    v = x.reshape(rows, nb, pnf.QK)
    amax = np.abs(v).max(axis=2)
    d16 = (amax / F32(127.0)).astype(np.float16)
    dd = d16.astype(F32)
    inv = np.where(dd != 0, F32(1.0) / np.where(dd != 0, dd, F32(1.0)), F32(0.0))
    t = v * inv[:, :, None]
    q = np.trunc(t + np.where(t < 0, F32(-0.5), F32(0.5))).astype(np.int32)
    np.clip(q, -127, 127, out=q)

    qoff = pnf.q8_qoff(cols)
    out = np.zeros((rows, pnf.row_bytes(pnf.Q8_0, cols)), np.uint8)
    out[:, :2 * nb] = np.ascontiguousarray(d16).view(np.uint8).reshape(rows, 2 * nb)
    out[:, qoff:] = q.astype(np.int8).reshape(rows, nb * pnf.QK).view(np.uint8)
    return out


def quantize_q4_1(x: np.ndarray) -> np.ndarray:
    """[rows, cols] float32 -> the q4_1 row layout. value = q * d + m, d and m
    fp16 per block of 32, q a nibble; byte k holds weights 2k (low) and 2k+1."""
    x = np.ascontiguousarray(x, dtype=F32)
    rows, cols = x.shape
    nb = cols // pnf.QK
    v = x.reshape(rows, nb, pnf.QK)
    mn = v.min(axis=2)
    mx = v.max(axis=2)
    d16 = ((mx - mn) / F32(15.0)).astype(np.float16)
    m16 = mn.astype(np.float16)
    dd = d16.astype(F32)
    mm = m16.astype(F32)
    inv = np.where(dd != 0, F32(1.0) / np.where(dd != 0, dd, F32(1.0)), F32(0.0))
    t = (v - mm[:, :, None]) * inv[:, :, None]
    q = np.trunc(t + F32(0.5)).astype(np.int32)
    np.clip(q, 0, 15, out=q)
    packed = (q[:, :, 0::2] | (q[:, :, 1::2] << 4)).astype(np.uint8)

    qoff = pnf.q4_qoff(cols)
    out = np.zeros((rows, pnf.row_bytes(pnf.Q4_1, cols)), np.uint8)
    out[:, 0:2 * nb] = np.ascontiguousarray(d16).view(np.uint8).reshape(rows, 2 * nb)
    out[:, 2 * nb:4 * nb] = np.ascontiguousarray(m16).view(np.uint8).reshape(rows, 2 * nb)
    out[:, qoff:] = packed.reshape(rows, nb * 16)
    return out


def quantize_rows(x: np.ndarray, type_: int) -> np.ndarray:
    if type_ == pnf.F32:
        return np.ascontiguousarray(x, dtype=F32).view(np.uint8).reshape(x.shape[0], -1)
    if type_ == pnf.Q8_0:
        return quantize_q8_0(x)
    if type_ == pnf.Q4_1:
        return quantize_q4_1(x)
    if type_ == pnf.Q4_0:
        raise SystemExit(
            "q4_0 is a passthrough for a Q4_0 GGUF, not a quantiser: the type "
            "exists to stop spending an fp16 per block on a min that is always "
            "-8d, and a bf16 -> 4-bit encoder is what --type q4_k is for. Use "
            "--type q4_1 or q4_k for a tensor that has to be quantized here.")
    if type_ in (pnf.Q4_K, pnf.Q6_K):
        raise SystemExit(
            "%s: quant.quantize_rows does not produce K-quant blocks; "
            "kquant.quantize_rows does (llama.cpp's scale search, optional "
            "importance), and the converter routes through it. Use "
            "--type q4_1 or q8_0 for a tensor that has to be quantized here."
            % pnf.TYPE_NAMES[type_])
    raise SystemExit("cannot quantize to %s" % pnf.TYPE_NAMES.get(type_, type_))


# ------------------------------------------------------------- dequantize --

def dequantize_rows(buf, type_: int, rows: int, cols: int) -> np.ndarray:
    """A .pnf tensor's raw bytes back to float32, for the reference forward and
    for compare. This is the definition of what the engine must compute."""
    a = np.frombuffer(buf, dtype=np.uint8)
    rb = pnf.row_bytes(type_, cols)
    a = a[:rows * rb].reshape(rows, rb)
    if type_ == pnf.F32:
        return np.ascontiguousarray(a).view(np.float32).reshape(rows, cols)
    nb = cols // pnf.QK
    if type_ == pnf.Q8_0:
        d = f16_to_f32(a[:, :2 * nb].copy().view(np.uint16))
        q = np.ascontiguousarray(a[:, pnf.q8_qoff(cols):]).view(np.int8).astype(F32)
        return (q.reshape(rows, nb, pnf.QK) * d[:, :, None]).reshape(rows, cols)
    if type_ == pnf.Q4_1:
        d = f16_to_f32(a[:, 0:2 * nb].copy().view(np.uint16))
        m = f16_to_f32(a[:, 2 * nb:4 * nb].copy().view(np.uint16))
        p = a[:, pnf.q4_qoff(cols):].reshape(rows, nb, 16)
        q = np.empty((rows, nb, pnf.QK), F32)
        q[:, :, 0::2] = p & 0x0F
        q[:, :, 1::2] = p >> 4
        return (q * d[:, :, None] + m[:, :, None]).reshape(rows, cols)
    if type_ == pnf.Q4_0:
        d = f16_to_f32(a[:, :2 * nb].copy().view(np.uint16))
        p = a[:, pnf.q40_qoff(cols):].reshape(rows, nb, 16)
        q = np.empty((rows, nb, pnf.QK), F32)
        q[:, :, :16] = p & 0x0F          # ggml's order: byte j is j and j+16
        q[:, :, 16:] = p >> 4
        return ((q - F32(8.0)) * d[:, :, None]).reshape(rows, cols)
    if type_ in (pnf.Q4_K, pnf.Q6_K):
        # ggml's own block, so ggml's own reader: the .pnf row and the GGUF
        # tensor are byte-identical and dequantize_ggml is the definition.
        return dequantize_ggml(a.reshape(-1),
                               GGML_Q4_K if type_ == pnf.Q4_K else GGML_Q6_K,
                               rows, cols)
    raise SystemExit("cannot dequantize type %r" % (type_,))


# ------------------------------------------------------- ggml dequantize ---
# Transcribed from llama.cpp's ggml-quants.c so the values this converter
# computes are the values every other GGUF consumer computes.

def _q4k_scale_min(sc: np.ndarray, j: int):
    """ggml packs eight 6-bit scales and eight 6-bit mins into twelve bytes."""
    if j < 4:
        return sc[..., j] & 63, sc[..., j + 4] & 63
    d = (sc[..., j + 4] & 0x0F) | ((sc[..., j - 4] >> 6) << 4)
    m = (sc[..., j + 4] >> 4) | ((sc[..., j] >> 6) << 4)
    return d, m


def _q6k_values(blk: np.ndarray, rows: int, nsb: int) -> np.ndarray:
    """Q6_K super-blocks -> float32 [rows, nsb*256], exactly as ggml reads them.

    Six bits of value, one int8 scale per sixteen values, one fp16 scale per
    256: value = d * sc * (q6 - 32)."""
    ql = blk[:, :, 0:128].reshape(rows, nsb, 2, 64)
    qh = blk[:, :, 128:192].reshape(rows, nsb, 2, 32)
    sc = np.ascontiguousarray(blk[:, :, 192:208]).view(np.int8).reshape(rows, nsb, 2, 8).astype(F32)
    d = f16_to_f32(blk[:, :, 208:210].copy().view(np.uint16)).reshape(rows, nsb, 1)
    l16 = np.arange(32) // 16                     # which of the eight scales
    out = np.empty((rows, nsb, 2, 128), F32)
    lo, hi = ql[:, :, :, :32], ql[:, :, :, 32:]
    for k, (nib, shift, sco, dst) in enumerate((
            (lo, 0, 0, 0), (hi, 2, 2, 32), (lo, 4, 4, 64), (hi, 6, 6, 96))):
        n = (nib & 0x0F) if k < 2 else (nib >> 4)
        q = (n | (((qh >> shift) & 3) << 4)).astype(np.int32) - 32
        s = sc[:, :, :, sco + l16]
        out[:, :, :, dst:dst + 32] = (d[:, :, :, None] * s) * q.astype(F32)
    return out.reshape(rows, nsb * 256)


def dequantize_ggml(src: np.ndarray, ggml_type: int, rows: int, cols: int) -> np.ndarray:
    """[rows, row_bytes] of ggml block data -> float32 [rows, cols]."""
    src = np.ascontiguousarray(src)
    if ggml_type == GGML_F32:
        return src.view(np.float32).reshape(rows, cols)
    if ggml_type == GGML_F16:
        return f16_to_f32(src.view(np.uint16)).reshape(rows, cols)
    if ggml_type == GGML_BF16:
        return bf16_to_f32(src.view(np.uint16)).reshape(rows, cols)
    nb = cols // 32
    if ggml_type == GGML_Q8_0:
        blk = src.reshape(rows, nb, 34)
        d = f16_to_f32(blk[:, :, 0:2].copy().view(np.uint16)).reshape(rows, nb)
        q = np.ascontiguousarray(blk[:, :, 2:34]).view(np.int8).astype(F32)
        return (q * d[:, :, None]).reshape(rows, cols)
    if ggml_type == GGML_Q4_0:
        blk = src.reshape(rows, nb, 18)
        d = f16_to_f32(blk[:, :, 0:2].copy().view(np.uint16)).reshape(rows, nb)
        q = blk[:, :, 2:18]
        out = np.empty((rows, nb, 32), F32)
        out[:, :, :16] = (q & 0x0F).astype(F32) - F32(8.0)
        out[:, :, 16:] = (q >> 4).astype(F32) - F32(8.0)
        return (out * d[:, :, None]).reshape(rows, cols)
    if ggml_type == GGML_Q4_1:
        blk = src.reshape(rows, nb, 20)
        d = f16_to_f32(blk[:, :, 0:2].copy().view(np.uint16)).reshape(rows, nb)
        m = f16_to_f32(blk[:, :, 2:4].copy().view(np.uint16)).reshape(rows, nb)
        q = blk[:, :, 4:20]
        out = np.empty((rows, nb, 32), F32)
        out[:, :, :16] = (q & 0x0F).astype(F32)
        out[:, :, 16:] = (q >> 4).astype(F32)
        return (out * d[:, :, None] + m[:, :, None]).reshape(rows, cols)
    if ggml_type == GGML_Q4_K:
        nsb = cols // 256
        blk = src.reshape(rows, nsb, 144)
        d = f16_to_f32(blk[:, :, 0:2].copy().view(np.uint16)).reshape(rows, nsb)
        dmin = f16_to_f32(blk[:, :, 2:4].copy().view(np.uint16)).reshape(rows, nsb)
        sc = blk[:, :, 4:16]
        q = blk[:, :, 16:144].reshape(rows, nsb, 4, 32)
        out = np.empty((rows, nsb, 8, 32), F32)
        for s in range(8):
            ss, mm = _q4k_scale_min(sc, s)
            n = q[:, :, s // 2, :]
            n = (n & 0x0F) if (s % 2 == 0) else (n >> 4)
            out[:, :, s, :] = (n.astype(F32) * (d * ss.astype(F32))[:, :, None]
                               - (dmin * mm.astype(F32))[:, :, None])
        return out.reshape(rows, cols)
    if ggml_type == GGML_Q6_K:
        nsb = cols // 256
        return _q6k_values(src.reshape(rows, nsb, 210), rows, nsb)
    raise SystemExit("ggml type %d: cannot dequantize" % ggml_type)


# ----------------------------------------------------------------- repack --
# The fast path: the source's own quantized integers, re-laid out. Only the
# scale is rewritten, and only because pinfer's row layout puts all the scales
# up front so the quant run starts 16-byte aligned.

def repack(src: np.ndarray, ggml_type: int, dst_type: int, rows: int, cols: int):
    """Returns the destination rows, or None when the pair needs a round trip
    through float."""
    src = np.ascontiguousarray(src)
    nb = cols // 32

    if ggml_type == GGML_Q8_0 and dst_type == pnf.Q8_0:
        # same integers, same block size: only the scale run moves
        blk = src.reshape(rows, nb, 34)
        out = np.zeros((rows, pnf.row_bytes(pnf.Q8_0, cols)), np.uint8)
        out[:, :2 * nb] = blk[:, :, 0:2].reshape(rows, 2 * nb)
        out[:, pnf.q8_qoff(cols):] = blk[:, :, 2:34].reshape(rows, nb * 32)
        return out

    if ggml_type == GGML_Q4_0 and dst_type == pnf.Q4_0:
        # The whole point of the type: same d, same nibbles, same order. All
        # that moves is the stream split this format wants - the scales to the
        # front so the quant run starts 16-byte aligned - which is why the
        # nibbles keep ggml's j / j+16 order rather than q4_1's 2k / 2k+1.
        # 18 bytes a block against the q4_1 repack's 20, for identical values.
        blk = src.reshape(rows, nb, 18)
        out = np.zeros((rows, pnf.row_bytes(pnf.Q4_0, cols)), np.uint8)
        out[:, :2 * nb] = blk[:, :, 0:2].reshape(rows, 2 * nb)
        out[:, pnf.q40_qoff(cols):] = blk[:, :, 2:18].reshape(rows, nb * 16)
        return out

    if ggml_type == GGML_Q4_K and dst_type == pnf.Q4_K:
        # Nothing to do, and that is the point. ggml's block_q4_K is 144 bytes
        # per 256 weights and 144 = 16*9, so an array of them is already
        # 16-byte aligned block by block and every quant run starts on a
        # 16-byte boundary. pinfer's usual "scales up front" repack exists to
        # buy that alignment; here it is free, so the tensor is copied. The
        # point is the 4.5 bits a weight, not the precision: rounding the
        # effective scales into fp16 on the way to q4_1 is measurably free
        # (paired nll, t 0.95), spending 5.0 bits to do it is not.
        nsb = cols // 256
        return src.reshape(rows, nsb * 144)

    if ggml_type == GGML_Q6_K and dst_type == pnf.Q6_K:
        # Same deal as Q4_K above, with one difference worth writing down:
        # 210 is NOT a multiple of 16, so this layout's blocks are only
        # 2-byte aligned where q4_k's are 16. It was measured rather than
        # waved past - a loads-only walk of it holds the two-reader membw
        # plateau at every width the fleet uses - so the tensor is copied.
        nsb = cols // 256
        return src.reshape(rows, nsb * 210)

    if ggml_type == GGML_Q4_K and dst_type == pnf.Q4_1:
        # A Q4_K super-block is eight sub-blocks of 32 with a 6-bit scale and a
        # 6-bit min each: value = d*sc*q - dmin*m. q4_1 is value = q*D + M, so
        # D = d*sc, M = -(dmin*m), and the nibbles carry across untouched. The
        # only new rounding is the fp16 of the effective scale: 2^-11 relative,
        # against a quantization step of 1/15 of the block range.
        #
        # The nibble *order* differs: ggml packs one byte as the same index of
        # two adjacent sub-blocks, pinfer packs one byte as two adjacent
        # indices of the same sub-block. Hence the de-interleave.
        nsb = cols // 256
        blk = src.reshape(rows, nsb, 144)
        d = f16_to_f32(blk[:, :, 0:2].copy().view(np.uint16)).reshape(rows, nsb)
        dmin = f16_to_f32(blk[:, :, 2:4].copy().view(np.uint16)).reshape(rows, nsb)
        sc = blk[:, :, 4:16]
        q = blk[:, :, 16:144].reshape(rows, nsb, 4, 32)
        D = np.empty((rows, nsb, 8), np.uint16)
        M = np.empty((rows, nsb, 8), np.uint16)
        nib = np.empty((rows, nsb, 8, 16), np.uint8)
        for s in range(8):
            ss, mm = _q4k_scale_min(sc, s)
            D[:, :, s] = f32_to_f16_bits(d * ss.astype(F32))
            M[:, :, s] = f32_to_f16_bits(-(dmin * mm.astype(F32)))
            n = q[:, :, s // 2, :]
            n = (n & 0x0F) if (s % 2 == 0) else (n >> 4)
            nib[:, :, s, :] = n[:, :, 0::2] | (n[:, :, 1::2] << 4)
        out = np.zeros((rows, pnf.row_bytes(pnf.Q4_1, cols)), np.uint8)
        out[:, 0:2 * nb] = D.reshape(rows, -1).view(np.uint8)
        out[:, 2 * nb:4 * nb] = M.reshape(rows, -1).view(np.uint8)
        out[:, pnf.q4_qoff(cols):] = nib.reshape(rows, nb * 16)
        return out

    if ggml_type == GGML_Q4_0 and dst_type == pnf.Q4_1:
        # q4_0 is value = d*(q-8); q4_1 is q*D + M, so D = d, M = -8d and the
        # nibbles are unchanged. Exact. ggml packs byte j as indices j and
        # j+16 of the block, pinfer's q4_1 packs byte j as 2j and 2j+1, hence
        # the de-interleave. Exact in value and lossy in bytes: 20 a block
        # where the source wrote 18, all of it the fp16 M that is always -8
        # times the D beside it. `--type q4_0` above is the way not to.
        blk = src.reshape(rows, nb, 18)
        d = f16_to_f32(blk[:, :, 0:2].copy().view(np.uint16)).reshape(rows, nb)
        q = blk[:, :, 2:18]
        out = np.zeros((rows, pnf.row_bytes(pnf.Q4_1, cols)), np.uint8)
        out[:, 0:2 * nb] = f32_to_f16_bits(d).reshape(rows, -1).view(np.uint8)
        out[:, 2 * nb:4 * nb] = f32_to_f16_bits(F32(-8.0) * d).reshape(rows, -1).view(np.uint8)
        lo = q & 0x0F
        hi = q >> 4
        packed = np.empty((rows, nb, 16), np.uint8)
        packed[:, :, 0:8] = lo[:, :, 0::2] | (lo[:, :, 1::2] << 4)
        packed[:, :, 8:16] = hi[:, :, 0::2] | (hi[:, :, 1::2] << 4)
        out[:, pnf.q4_qoff(cols):] = packed.reshape(rows, nb * 16)
        return out

    if ggml_type == GGML_Q6_K and dst_type == pnf.Q8_0:
        # Q6_K is symmetric with a 6-bit integer and a 16-value scale, exactly.
        # q8_0 has one fp16 scale per 32 values, so the two 16-value scales
        # collapse into one and the integers are re-rounded into int8. The
        # result is finer than what it came from (255 levels against 63), which
        # is the point: the official recipe promoted these tensors, and this
        # keeps that resolution instead of discarding it.
        nsb = cols // 256
        v = _q6k_values(src.reshape(rows, nsb, 210), rows, nsb)
        return quantize_q8_0(v)

    if ggml_type == GGML_F32 and dst_type == pnf.F32:
        return src.reshape(rows, cols * 4)

    return None
