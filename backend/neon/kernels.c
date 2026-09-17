/* backend/neon — ARMv8.0 NEON: Cortex-A72 (Pi 4) and Cortex-A53 (Pi 3,
 * Pi Zero 2 W).
 *
 * These cores have NEON and nothing newer: no SDOT, no fp16 arithmetic. They
 * do have the fp16 *storage* format and the FCVT conversions, which is all the
 * KV cache needs, so the file format and every layout in core/ are unchanged
 * from the neon-dp backend. Only the int8 dot product differs:
 *
 *   neon-dp   SDOT      16 int8 MACs per instruction, straight into int32
 *   neon      SMULL/SMLAL + SADALP   8 MACs per multiply, via int16
 *
 * The int16 intermediate is the whole story. A product of two int8 values is
 * at most 128*127 = 16256, so an int16 lane holds two of them (32512) and no
 * more; the multiply chain must therefore be broken by a SADALP (vpadalq_s16)
 * every two accumulations. A 32-weight block costs six arithmetic ops instead
 * of two. q4_1's nibbles are 0..15, so its products are at most 1905 and four
 * fit in a lane — a q4_1 block is five ops, and the format that was already
 * the right one on the A76 stays the right one here, on instruction count as
 * well as on bytes read.
 *
 * Everything else is shared with neon-dp deliberately: the same activation
 * quantisation (int8, one scale per 32, ties away from zero), the same
 * four-block accumulator group so that a horizontal reduction happens once
 * per four blocks rather than once per block, the same [even lanes][odd
 * lanes] activation order for fused q4_1 decode.
 *
 * All timings quoted in the comments below are from a Pi 5 running this
 * ARMv8.0 code, which is not the target board; see backend/neon/CLIMB.md.
 */
#ifndef __aarch64__
#error "backend/neon is aarch64-only (ARMv8.0 NEON). Build with BACKEND=ref."
#endif

#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "pnf.h"
#include "kernels.h"

#define PN_PR 4   /* weight rows per prefill panel: one per int32 lane */

/* How many query heads the generic attention path holds accumulators for at
 * once. core/ caps a group at 16 today; the path loops over chunks of this
 * size, so a larger group stays correct and only loses the sharing across the
 * chunk boundary. Not core's PN_MAX_GROUP: a backend sees kernels.h only. */
#define PN_ATTN_CHUNK 16

/* ------------------------------------------------------------- fp16 ----- */

/* f16 -> f32 is exact for every input including NaN payloads, so the hardware
 * instruction is bit-identical to the portable version by construction. */
float pn_k_f16_to_f32(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float)v;
}

/* f32 -> f16 rounds to nearest-even and produces subnormals with the default
 * FPCR (FZ16 = 0), which is what pn_f32_to_f16_portable does — except for
 * NaN, where the hardware keeps the top nine payload bits and the portable
 * version drops them. Real data never arrives here as NaN; the test does, so
 * the one case that differs is handled by asking the portable version. */
uint16_t pn_k_f32_to_f16(float f) {
    if (f != f) return pn_f32_to_f16_portable(f);
    __fp16 v = (__fp16)f;
    uint16_t u;
    memcpy(&u, &v, 2);
    return u;
}

static inline float32x4_t pn_ld4h(const uint16_t *p) {
    return vcvt_f32_f16(vld1_f16((const __fp16 *)p));
}

/* A run of fp32 to fp16. The NaN fix-up is two ops per eight values: FCMEQ
 * against itself marks the non-NaN lanes, and the NaN lanes get their low
 * nine mantissa bits cleared, which is exactly the difference between FCVT
 * and pn_f32_to_f16_portable. */
void pn_k_store_f16(uint16_t *dst, const float *src, uint32_t n) {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t v0 = vld1q_f32(src + i), v1 = vld1q_f32(src + i + 4);
        uint16x8_t h = vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(v0)),
                                    vreinterpret_u16_f16(vcvt_f16_f32(v1)));
        uint16x8_t ok = vcombine_u16(vmovn_u32(vceqq_f32(v0, v0)),
                                     vmovn_u32(vceqq_f32(v1, v1)));
        vst1q_u16(dst + i, vandq_u16(h, vorrq_u16(ok, vdupq_n_u16(0xFE00))));
    }
    for (; i < n; i++) dst[i] = pn_k_f32_to_f16(src[i]);
}

/* ------------------------------------------------- activation quantise -- */

/* A packed q4_1 byte holds weights 2k and 2k+1, so masking a 16-byte load
 * yields the even weights in one register and the odd ones in another. Laying
 * the activation block out the same way costs nothing here (one pass per
 * matmul) and saves the weight side two zips per block on every row. Only the
 * fused decode kernel reads nibbles straight into the multiply; prefill
 * unpacks a row once and wants true k order. */
int pn_k_act_deinterleave(uint32_t type, uint32_t T) {
    return type == PN_Q4_1 && T == 1;
}

void pn_k_quantize_row_i8(const float *x, int8_t *q, float *d, float *sum,
                          uint32_t n, int deinterleave) {
    uint32_t nb = n / PN_QK;
    for (uint32_t b = 0; b < nb; b++) {
        const float *v = x + (size_t)b * PN_QK;
        float32x4_t v0 = vld1q_f32(v),      v1 = vld1q_f32(v + 4),
                    v2 = vld1q_f32(v + 8),  v3 = vld1q_f32(v + 12),
                    v4 = vld1q_f32(v + 16), v5 = vld1q_f32(v + 20),
                    v6 = vld1q_f32(v + 24), v7 = vld1q_f32(v + 28);
        /* FMAX propagates a NaN, where backend/ref's scalar `if (a > amax)`
         * silently skips one and quantises the rest of the block as if it
         * were not there. That is the one input on which the two backends
         * disagree, and it is disagreed with on purpose: an activation that
         * has gone NaN is a bug upstream, and a kernel that turns it into a
         * block of zeros hides it for the whole rest of the model. */
        float32x4_t mx = vmaxq_f32(
            vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                      vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3))),
            vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                      vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7))));
        float dd = vmaxvq_f32(mx) / 127.0f;
        float id = dd ? 1.0f / dd : 0.0f;
        /* FCVTAS: round to nearest, ties away from zero — what the scalar
         * "add half and truncate" in backend/ref works out to. */
        int32x4_t i0 = vcvtaq_s32_f32(vmulq_n_f32(v0, id));
        int32x4_t i1 = vcvtaq_s32_f32(vmulq_n_f32(v1, id));
        int32x4_t i2 = vcvtaq_s32_f32(vmulq_n_f32(v2, id));
        int32x4_t i3 = vcvtaq_s32_f32(vmulq_n_f32(v3, id));
        int32x4_t i4 = vcvtaq_s32_f32(vmulq_n_f32(v4, id));
        int32x4_t i5 = vcvtaq_s32_f32(vmulq_n_f32(v5, id));
        int32x4_t i6 = vcvtaq_s32_f32(vmulq_n_f32(v6, id));
        int32x4_t i7 = vcvtaq_s32_f32(vmulq_n_f32(v7, id));
        int32_t isum = vaddvq_s32(
            vaddq_s32(vaddq_s32(vaddq_s32(i0, i1), vaddq_s32(i2, i3)),
                      vaddq_s32(vaddq_s32(i4, i5), vaddq_s32(i6, i7))));
        int8x16_t lo = vcombine_s8(
            vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
            vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
        int8x16_t hi = vcombine_s8(
            vqmovn_s16(vcombine_s16(vqmovn_s32(i4), vqmovn_s32(i5))),
            vqmovn_s16(vcombine_s16(vqmovn_s32(i6), vqmovn_s32(i7))));
        /* the scalar path clamps to -127, not the -128 saturation gives */
        const int8x16_t floor127 = vdupq_n_s8(-127);
        lo = vmaxq_s8(lo, floor127);
        hi = vmaxq_s8(hi, floor127);
        int8_t *qb = q + (size_t)b * PN_QK;
        if (deinterleave) {
            vst1q_s8(qb,      vuzp1q_s8(lo, hi));
            vst1q_s8(qb + 16, vuzp2q_s8(lo, hi));
        } else {
            vst1q_s8(qb,      lo);
            vst1q_s8(qb + 16, hi);
        }
        d[b] = dd;
        sum[b] = dd * (float)isum;
    }
}

/* --------------------------------------------------------- dequantise -- */

void pn_k_dequant_row(float *out, const void *row, uint32_t type, uint32_t n) {
    if (type == PN_Q4_0) {
        /* ggml's order: byte j of a block holds weights j and j+16, and the
         * value is d*(q-8). Scalar, like the K-quant loops below. */
        uint32_t nb = pn_nblocks(n);
        const uint16_t *d = row;
        const uint8_t *q = (const uint8_t *)row + pn_q40_qoff(n);
        for (uint32_t b = 0; b < nb; b++) {
            float dd = pn_k_f16_to_f32(d[b]);
            const uint8_t *qb = q + (size_t)b * (PN_QK / 2);
            float *o = out + (size_t)b * PN_QK;
            for (int j = 0; j < PN_QK / 2; j++) {
                o[j]      = ((float)(qb[j] & 15) - 8.0f) * dd;
                o[j + 16] = ((float)(qb[j] >> 4)  - 8.0f) * dd;
            }
        }
        return;
    }
    if (type == PN_Q6_K) {
        const unsigned char *b = row;
        for (uint32_t sb = 0; sb < pn_nsuper(n); sb++, b += PN_Q6K_BB) {
            float d = pn_k_f16_to_f32((uint16_t)(b[208] | (b[209] << 8)));
            const signed char *sc = (const signed char *)(b + 192);
            for (int i = 0; i < PN_QK_K; i++)
                out[(size_t)sb * PN_QK_K + i] =
                    d * (float)sc[i / 16] * (float)pn_q6k_quant(b, i);
        }
        return;
    }
    if (type == PN_Q4_K) {
        const unsigned char *b = row;
        for (uint32_t sb = 0; sb < pn_nsuper(n); sb++, b += PN_Q4K_BB) {
            float d  = pn_k_f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
            float dm = pn_k_f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
            for (int s = 0; s < 8; s++) {
                int sc, mn;
                pn_q4k_scale_min(b + 4, s, &sc, &mn);
                const unsigned char *q = b + 16 + 32 * (s / 2);
                float ds = d * (float)sc, ms = dm * (float)mn;
                float *o = out + (size_t)sb * PN_QK_K + 32 * s;
                for (int k = 0; k < PN_QK; k++) {
                    unsigned nib = (s & 1) ? (q[k] >> 4) : (q[k] & 15);
                    o[k] = ds * (float)nib - ms;
                }
            }
        }
        return;
    }
    switch (type) {
    case PN_F32:
        memcpy(out, row, (size_t)n * 4);
        return;
    case PN_Q8_0: {
        uint32_t nb = pn_nblocks(n);
        const uint16_t *wd = row;
        const int8_t *wq = (const int8_t *)row + pn_q8_qoff(n);
        for (uint32_t b = 0; b < nb; b++) {
            float32x4_t d = vdupq_n_f32(pn_k_f16_to_f32(wd[b]));
            const int8_t *s = wq + (size_t)b * PN_QK;
            float *o = out + (size_t)b * PN_QK;
            for (uint32_t j = 0; j < PN_QK; j += 8) {
                int16x8_t w = vmovl_s8(vld1_s8(s + j));
                vst1q_f32(o + j,     vmulq_f32(d, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w)))));
                vst1q_f32(o + j + 4, vmulq_f32(d, vcvtq_f32_s32(vmovl_high_s16(w))));
            }
        }
        return;
    }
    case PN_Q4_1: {
        uint32_t nb = pn_nblocks(n);
        const uint16_t *wd = row, *wm = wd + nb;
        const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(n);
        for (uint32_t b = 0; b < nb; b++) {
            float d = pn_k_f16_to_f32(wd[b]), m = pn_k_f16_to_f32(wm[b]);
            const uint8_t *s = wq + (size_t)b * (PN_QK / 2);
            float *o = out + (size_t)b * PN_QK;
            for (uint32_t j = 0; j < PN_QK / 2; j++) {
                o[2 * j]     = (float)(s[j] & 0x0F) * d + m;
                o[2 * j + 1] = (float)(s[j] >> 4)   * d + m;
            }
        }
        return;
    }
    default:
        memset(out, 0, (size_t)n * 4);
    }
}

/* ------------------------------------------------------- the int8 dot --- */
/*
 * Every 32 weights carry their own scale, so a block's int32 lanes have to be
 * collapsed to one number before the float multiply. vaddvq_s32 is a ~6-cycle
 * hop that nothing overlaps with, and doing it once per block is most of what
 * a naive kernel spends its time on. Four blocks against four independent
 * accumulators, folded with two pairwise adds, replaces four horizontal
 * reductions and eight scalar FMAs with three vector ops — and, on a core with
 * no out-of-order tricks to spare (the A53 is in-order), gives the SMULL/
 * SADALP chains four independent streams to interleave. Everything below is
 * built on that four-block group; it is the same shape as the neon-dp
 * kernels, with vdotq_s32 replaced by the three-instruction sequence.
 */

/* the four lane-sums of s0..s3, packed into one vector */
static inline int32x4_t pn_fold4(int32x4_t s0, int32x4_t s1,
                                 int32x4_t s2, int32x4_t s3) {
    return vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
}

/* 32 int8 MACs into s. Two products per int16 lane is the limit (128*127*2 =
 * 32512 < 32768), so the pair of SADALPs is not optional. */
static inline int32x4_t pn_mac32(int32x4_t s, int8x16_t w0, int8x16_t w1,
                                 int8x16_t a0, int8x16_t a1) {
    int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(a0));
    p0 = vmlal_high_s8(p0, w0, a0);
    int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(a1));
    p1 = vmlal_high_s8(p1, w1, a1);
    return vpadalq_s16(vpadalq_s16(s, p0), p1);
}

/* 32 q4_1 MACs into s, nibbles masked straight into the multiply operands.
 * `ae`/`ao` are the block's even and odd activation lanes. A nibble is 0..15,
 * so a product is at most 1905 and four fit in an int16 lane: one SADALP does
 * the whole block and the four-bit format costs five ops where q8_0 costs six.
 *
 * The five are one dependency chain, which is a real trade and not obviously
 * the right one. Splitting them into two chains of three (two SMULL/SMLAL
 * pairs summed before the SADALP) measured 10.5 GMAC/s against this shape's
 * 11.9 on a Pi 5 — the extra instruction costs more than the shorter chain
 * saves on an out-of-order core with four block groups already in flight. An
 * in-order A53 may well answer the other way; backend/neon/CLIMB.md says so
 * and says how to check. */
static inline int32x4_t pn_mac32_q4(int32x4_t s, uint8x16_t p, uint8x16_t mask,
                                    int8x16_t ae, int8x16_t ao) {
    int8x16_t e = vreinterpretq_s8_u8(vandq_u8(p, mask));
    int8x16_t o = vreinterpretq_s8_u8(vshrq_n_u8(p, 4));
    int16x8_t t = vmull_s8(vget_low_s8(e), vget_low_s8(ae));
    t = vmlal_high_s8(t, e, ae);
    t = vmlal_s8(t, vget_low_s8(o), vget_low_s8(ao));
    t = vmlal_high_s8(t, o, ao);
    return vpadalq_s16(s, t);
}

/* Dot of a plain int8 row (q8_0 quants, or an unpacked q4_1 row) against a
 * pre-quantised int8 activation column. `wm` is the q4_1 per-block min, NULL
 * for q8_0; has_min is a literal at every call site so the two variants
 * specialise and q8_0 never pays for an FMA against a zero min. */
static inline float pn_dot_i8(const int8_t *w, const uint16_t *wd,
                              const uint16_t *wm, int has_min, uint32_t nb,
                              const int8_t *a, const float *xd, const float *xs) {
    float32x4_t accv = vdupq_n_f32(0);
    const int32x4_t z = vdupq_n_s32(0);
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const int8_t *w4 = w + (size_t)b * PN_QK;
        const int8_t *a4 = a + (size_t)b * PN_QK;
        int32x4_t s0 = pn_mac32(z, vld1q_s8(w4),       vld1q_s8(w4 + 16),
                                   vld1q_s8(a4),       vld1q_s8(a4 + 16));
        int32x4_t s1 = pn_mac32(z, vld1q_s8(w4 + 32),  vld1q_s8(w4 + 48),
                                   vld1q_s8(a4 + 32),  vld1q_s8(a4 + 48));
        int32x4_t s2 = pn_mac32(z, vld1q_s8(w4 + 64),  vld1q_s8(w4 + 80),
                                   vld1q_s8(a4 + 64),  vld1q_s8(a4 + 80));
        int32x4_t s3 = pn_mac32(z, vld1q_s8(w4 + 96),  vld1q_s8(w4 + 112),
                                   vld1q_s8(a4 + 96),  vld1q_s8(a4 + 112));
        accv = vfmaq_f32(accv, vmulq_f32(pn_ld4h(wd + b), vld1q_f32(xd + b)),
                         vcvtq_f32_s32(pn_fold4(s0, s1, s2, s3)));
        if (has_min) accv = vfmaq_f32(accv, pn_ld4h(wm + b), vld1q_f32(xs + b));
    }
    float acc = vaddvq_f32(accv);
    for (; b < nb; b++) {          /* nb is a multiple of 4 for every real
                                    * matrix; this is here for safety only */
        const int8_t *w1 = w + (size_t)b * PN_QK;
        const int8_t *a1 = a + (size_t)b * PN_QK;
        int32x4_t s = pn_mac32(z, vld1q_s8(w1), vld1q_s8(w1 + 16),
                                  vld1q_s8(a1), vld1q_s8(a1 + 16));
        acc += pn_k_f16_to_f32(wd[b]) * xd[b] * (float)vaddvq_s32(s);
        if (has_min) acc += pn_k_f16_to_f32(wm[b]) * xs[b];
    }
    return acc;
}

/* q8_0 decode: the quants are already int8 lanes in row order. */
static float pn_dot_q8(const void *row, uint32_t cols,
                       const int8_t *xq, const float *xd) {
    return pn_dot_i8((const int8_t *)row + pn_q8_qoff(cols), row, NULL, 0,
                     cols / PN_QK, xq, xd, NULL);
}

/* q4_1 decode, fused: mask each block's nibbles straight into the multiply.
 * With one activation column there is nothing to amortise an unpack over, and
 * the activations are already in [even][odd] order (pn_k_act_deinterleave). */
static float pn_dot_q4(const void *row, uint32_t cols,
                       const int8_t *xq, const float *xd, const float *xs) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row, *wm = wd + nb;
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t accv = vdupq_n_f32(0);
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const uint8_t *w4 = wq + (size_t)b * (PN_QK / 2);
        const int8_t  *a4 = xq + (size_t)b * PN_QK;
        int32x4_t s0 = pn_mac32_q4(z, vld1q_u8(w4),      mask,
                                   vld1q_s8(a4),      vld1q_s8(a4 + 16));
        int32x4_t s1 = pn_mac32_q4(z, vld1q_u8(w4 + 16), mask,
                                   vld1q_s8(a4 + 32), vld1q_s8(a4 + 48));
        int32x4_t s2 = pn_mac32_q4(z, vld1q_u8(w4 + 32), mask,
                                   vld1q_s8(a4 + 64), vld1q_s8(a4 + 80));
        int32x4_t s3 = pn_mac32_q4(z, vld1q_u8(w4 + 48), mask,
                                   vld1q_s8(a4 + 96), vld1q_s8(a4 + 112));
        accv = vfmaq_f32(accv, vmulq_f32(pn_ld4h(wd + b), vld1q_f32(xd + b)),
                         vcvtq_f32_s32(pn_fold4(s0, s1, s2, s3)));
        accv = vfmaq_f32(accv, pn_ld4h(wm + b), vld1q_f32(xs + b));
    }
    float acc = vaddvq_f32(accv);
    for (; b < nb; b++) {
        int32x4_t s = pn_mac32_q4(z, vld1q_u8(wq + (size_t)b * (PN_QK / 2)), mask,
                                  vld1q_s8(xq + (size_t)b * PN_QK),
                                  vld1q_s8(xq + (size_t)b * PN_QK + 16));
        acc += pn_k_f16_to_f32(wd[b]) * xd[b] * (float)vaddvq_s32(s)
             + pn_k_f16_to_f32(wm[b]) * xs[b];
    }
    return acc;
}

/* No software prefetch. Weight rows are walked strictly ascending and a
 * thread's rows are contiguous, which is the case a hardware prefetcher
 * handles best; on the A76 PRFM at every distance from 128 B to 2 KB measured
 * 1-5% slower than leaving it alone. The A72's prefetcher is weaker and the
 * A53's weaker still, so this is the first thing to re-measure on the board. */

/* ----------------------------------------------------- prefill panels --- */
/*
 * Decode reads each weight once and is bandwidth bound. A prompt chunk reuses
 * the same row for PN_CHUNK columns out of L1 and is bound by instructions per
 * MAC, so the two want different kernels.
 *
 * On the A76 the answer is the by-element form of SDOT, which puts four rows'
 * sums in four lanes and needs no horizontal reduction at all. ARMv8.0 has no
 * by-element int8 multiply, so that trick is simply not available. What is
 * available is sharing the activation load: four weight rows are unpacked into
 * one panel, and each column is then run against all four, so a block's two
 * activation loads feed 128 MACs instead of 32. Four rows' block sums still
 * have to be folded, but the fold is the same three ops as before and now
 * covers four times the work.
 *
 * Per block per column: 24 multiply/accumulate ops + 2 activation loads + 4
 * fold/convert/FMA, for 128 MACs. One row at a time costs 6 + 4 for 32.
 */

/* pq gets [block][PN_PR rows][32 int8]; pd/pm get the four rows' scales side
 * by side so one fp16 load fills the accumulator. */
static void pn_pack_panel(int8_t *pq, uint16_t *pd, uint16_t *pm,
                          const char *base, size_t row_bytes, uint32_t cols,
                          int q4) {
    const uint32_t nb = cols / PN_QK;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (uint32_t r = 0; r < PN_PR; r++) {
        const char *row = base + (size_t)r * row_bytes;
        const uint16_t *wd = (const uint16_t *)row;
        const uint8_t *wq = (const uint8_t *)row
                          + (q4 ? pn_q4_qoff(cols) : pn_q8_qoff(cols));
        for (uint32_t b = 0; b < nb; b++) {
            int8_t *o = pq + (size_t)b * (PN_PR * PN_QK) + (size_t)r * PN_QK;
            pd[b * PN_PR + r] = wd[b];
            if (q4) {
                /* a packed byte holds weights 2j and 2j+1, so zip restores
                 * true k order — which is what the activations are in for
                 * every T > 1 (pn_k_act_deinterleave) */
                pm[b * PN_PR + r] = wd[nb + b];
                uint8x16_t p  = vld1q_u8(wq + (size_t)b * (PN_QK / 2));
                uint8x16_t lo = vandq_u8(p, mask), hi = vshrq_n_u8(p, 4);
                vst1q_s8(o,      vreinterpretq_s8_u8(vzip1q_u8(lo, hi)));
                vst1q_s8(o + 16, vreinterpretq_s8_u8(vzip2q_u8(lo, hi)));
            } else {
                const int8_t *s = (const int8_t *)wq + (size_t)b * PN_QK;
                vst1q_s8(o,      vld1q_s8(s));
                vst1q_s8(o + 16, vld1q_s8(s + 16));
            }
        }
    }
}

/* q4_1 nibbles to int8 lanes in true k order: the leftover rows after the
 * panels, where four columns of reuse do not exist. */
static void pn_unpack_q4_row(int8_t *dst, const void *row, uint32_t cols) {
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (uint32_t b = 0; b < cols / PN_QK; b++) {
        uint8x16_t p  = vld1q_u8(wq + (size_t)b * (PN_QK / 2));
        uint8x16_t lo = vandq_u8(p, mask), hi = vshrq_n_u8(p, 4);
        vst1q_s8(dst + (size_t)b * PN_QK,      vreinterpretq_s8_u8(vzip1q_u8(lo, hi)));
        vst1q_s8(dst + (size_t)b * PN_QK + 16, vreinterpretq_s8_u8(vzip2q_u8(lo, hi)));
    }
}

/* the panel's eight weight vectors for block b, plus the four rows' scales */
#define PN_PANEL_LOADW()                                                       \
    const int8_t *W = pq + (size_t)b * (PN_PR * PN_QK);                        \
    int8x16_t w0 = vld1q_s8(W),      w1 = vld1q_s8(W + 16),                    \
              w2 = vld1q_s8(W + 32), w3 = vld1q_s8(W + 48),                    \
              w4 = vld1q_s8(W + 64), w5 = vld1q_s8(W + 80),                    \
              w6 = vld1q_s8(W + 96), w7 = vld1q_s8(W + 112);                   \
    float32x4_t d4 = pn_ld4h(pd + b * PN_PR);                                  \
    float32x4_t m4 = has_min ? pn_ld4h(pm + b * PN_PR) : vdupq_n_f32(0)

/* one column against the four panel rows: lane r of acc is output row r */
#define PN_PANEL_COL(acc, qp, dp, sp)                                          \
    do {                                                                       \
        const int8_t *A = (qp) + (size_t)b * PN_QK;                            \
        int8x16_t va0 = vld1q_s8(A), va1 = vld1q_s8(A + 16);                   \
        int32x4_t ps0 = pn_mac32(z, w0, w1, va0, va1);                         \
        int32x4_t ps1 = pn_mac32(z, w2, w3, va0, va1);                         \
        int32x4_t ps2 = pn_mac32(z, w4, w5, va0, va1);                         \
        int32x4_t ps3 = pn_mac32(z, w6, w7, va0, va1);                         \
        (acc) = vfmaq_f32((acc), vmulq_n_f32(d4, (dp)[b]),                     \
                          vcvtq_f32_s32(pn_fold4(ps0, ps1, ps2, ps3)));        \
        if (has_min) (acc) = vfmaq_n_f32((acc), m4, (sp)[b]);                  \
    } while (0)

/* out[t][r0 .. r0+3] for every column in the chunk. Four columns per pass so
 * the eight panel loads are amortised; that is 20 live vectors, which fits. */
static inline void pn_panel_gemm(float *out, uint32_t out_stride, uint32_t r0,
                                 const int8_t *pq, const uint16_t *pd,
                                 const uint16_t *pm, int has_min, uint32_t nb,
                                 const pn_act8 *a) {
    const int32x4_t z = vdupq_n_s32(0);
    const uint32_t T = a->T;
    uint32_t t = 0;
    for (; t + 4 <= T; t += 4) {
        const int8_t *q0 = a->q + (size_t)t * a->q_stride;
        const int8_t *q1 = q0 + a->q_stride, *q2 = q1 + a->q_stride,
                     *q3 = q2 + a->q_stride;
        const float *d0 = a->d + (size_t)t * a->b_stride;
        const float *d1 = d0 + a->b_stride, *d2 = d1 + a->b_stride,
                    *d3 = d2 + a->b_stride;
        const float *y0 = a->s + (size_t)t * a->b_stride;
        const float *y1 = y0 + a->b_stride, *y2 = y1 + a->b_stride,
                    *y3 = y2 + a->b_stride;
        float32x4_t c0 = vdupq_n_f32(0), c1 = c0, c2 = c0, c3 = c0;
        for (uint32_t b = 0; b < nb; b++) {
            PN_PANEL_LOADW();
            PN_PANEL_COL(c0, q0, d0, y0);
            PN_PANEL_COL(c1, q1, d1, y1);
            PN_PANEL_COL(c2, q2, d2, y2);
            PN_PANEL_COL(c3, q3, d3, y3);
        }
        vst1q_f32(out + (size_t)(t + 0) * out_stride + r0, c0);
        vst1q_f32(out + (size_t)(t + 1) * out_stride + r0, c1);
        vst1q_f32(out + (size_t)(t + 2) * out_stride + r0, c2);
        vst1q_f32(out + (size_t)(t + 3) * out_stride + r0, c3);
    }
    for (; t < T; t++) {
        const int8_t *q0 = a->q + (size_t)t * a->q_stride;
        const float  *d0 = a->d + (size_t)t * a->b_stride;
        const float  *y0 = a->s + (size_t)t * a->b_stride;
        float32x4_t c0 = vdupq_n_f32(0);
        for (uint32_t b = 0; b < nb; b++) {
            PN_PANEL_LOADW();
            PN_PANEL_COL(c0, q0, d0, y0);
        }
        vst1q_f32(out + (size_t)t * out_stride + r0, c0);
    }
}

/* ------------------------------------------------------------- gemms ---- */

/* One panel of PN_PR unpacked rows, plus their scales and mins. The leftover
 * single-row unpack reuses the front of the same buffer. */
size_t pn_k_scratch_bytes(uint32_t widest_cols) {
    size_t nb = widest_cols / PN_QK;
    return (size_t)PN_PR * widest_cols + nb * PN_PR * 2 * sizeof(uint16_t) + 32;
}

void pn_k_gemm_i8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                  const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                  const pn_act8 *a, void *scratch) {
    const char *wb = w;
    const uint32_t nb = cols / PN_QK;
    const int q4 = (type == PN_Q4_1);

    /* q4_k: correct, not fast. A 144-byte super-block is eight sub-blocks of
     * 32 with a 6-bit scale and a 6-bit min, so the per-block identity above
     * holds with wd = d*sc[s] and wm = -dmin*m[s], and ggml's nibbles are
     * already in true k order - which is why pn_k_act_deinterleave says no
     * for this type. The format was measured on neon-dp and the vector
     * kernel lives there; this is a plain loop so that a q4_k file loads and
     * computes the right answer on every backend. */
    /* q6_k: correct, not fast, same reasoning as the q4_k loop above. The
     * scale is per sixteen weights where the activation's is per thirty-two,
     * so the integer sum is taken a half-block at a time, and the -32 bias
     * comes off the weights. */
    /* q4_0: correct, not fast, same reasoning. Two runs rather than q4_1's
     * three - the min is -8d and is computed - and ggml's nibbles, so byte j
     * of a block is weights j and j+16 against a plain-order activation. */
    if (type == PN_Q4_0) {
        const uint32_t nb0 = cols / PN_QK;
        for (uint32_t r = r0; r < r1; r++) {
            const char *row = wb + (size_t)r * row_bytes;
            const uint16_t *wd = (const uint16_t *)row;
            const uint8_t *wq = (const uint8_t *)row + pn_q40_qoff(cols);
            for (uint32_t t = 0; t < a->T; t++) {
                const int8_t *xq = a->q + (size_t)t * a->q_stride;
                const float  *xd = a->d + (size_t)t * a->b_stride;
                const float  *xs = a->s + (size_t)t * a->b_stride;
                float acc = 0;
                for (uint32_t b = 0; b < nb0; b++) {
                    const uint8_t *qb = wq + (size_t)b * (PN_QK / 2);
                    const int8_t *xb = xq + (size_t)b * PN_QK;
                    int32_t isum = 0;
                    for (int k = 0; k < PN_QK / 2; k++) {
                        isum += (int32_t)(qb[k] & 15) * (int32_t)xb[k];
                        isum += (int32_t)(qb[k] >> 4) * (int32_t)xb[k + 16];
                    }
                    float d = pn_k_f16_to_f32(wd[b]);
                    acc += (float)(d * xd[b]) * (float)isum;
                    acc += (-8.0f * d) * xs[b];
                }
                out[(size_t)t * out_stride + r] = acc;
            }
        }
        return;
    }

    if (type == PN_Q6_K) {
        for (uint32_t r = r0; r < r1; r++) {
            const unsigned char *base =
                (const unsigned char *)wb + (size_t)r * row_bytes;
            for (uint32_t t = 0; t < a->T; t++) {
                const int8_t *xq = a->q + (size_t)t * a->q_stride;
                const float  *xd = a->d + (size_t)t * a->b_stride;
                float acc = 0;
                const unsigned char *bp = base;
                for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++, bp += PN_Q6K_BB) {
                    float d = pn_k_f16_to_f32((uint16_t)(bp[208] | (bp[209] << 8)));
                    const signed char *sc = (const signed char *)(bp + 192);
                    const int8_t *xbk = xq + (size_t)sb * PN_QK_K;
                    for (int run = 0; run < 16; run++) {
                        int32_t isum = 0;
                        for (int k = 0; k < 16; k++)
                            isum += pn_q6k_quant(bp, 16 * run + k)
                                  * (int32_t)xbk[16 * run + k];
                        acc += d * (float)sc[run] * xd[sb * 8 + run / 2]
                             * (float)isum;
                    }
                }
                out[(size_t)t * out_stride + r] = acc;
            }
        }
        return;
    }
    if (type == PN_Q4_K) {
        for (uint32_t r = r0; r < r1; r++) {
            const unsigned char *base =
                (const unsigned char *)wb + (size_t)r * row_bytes;
            for (uint32_t t = 0; t < a->T; t++) {
                const int8_t *xq = a->q + (size_t)t * a->q_stride;
                const float  *xd = a->d + (size_t)t * a->b_stride;
                const float  *xs = a->s + (size_t)t * a->b_stride;
                float acc = 0;
                const unsigned char *bp = base;
                for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++, bp += PN_Q4K_BB) {
                    float d  = pn_k_f16_to_f32((uint16_t)(bp[0] | (bp[1] << 8)));
                    float dm = pn_k_f16_to_f32((uint16_t)(bp[2] | (bp[3] << 8)));
                    for (int s = 0; s < 8; s++) {
                        int sc, mn;
                        pn_q4k_scale_min(bp + 4, s, &sc, &mn);
                        const unsigned char *q = bp + 16 + 32 * (s / 2);
                        uint32_t blk = sb * 8 + (uint32_t)s;
                        const int8_t *xb = xq + (size_t)blk * PN_QK;
                        int32_t isum = 0;
                        for (int k = 0; k < PN_QK; k++) {
                            unsigned nib = (s & 1) ? (q[k] >> 4) : (q[k] & 15);
                            isum += (int32_t)nib * (int32_t)xb[k];
                        }
                        acc += d * (float)sc * xd[blk] * (float)isum
                             - dm * (float)mn * xs[blk];
                    }
                }
                out[(size_t)t * out_stride + r] = acc;
            }
        }
        return;
    }

    /* Decode: one column, nothing to amortise an unpack over. */
    if (a->T == 1) {
        for (uint32_t r = r0; r < r1; r++) {
            const void *row = wb + (size_t)r * row_bytes;
            out[r] = q4 ? pn_dot_q4(row, cols, a->q, a->d, a->s)
                        : pn_dot_q8(row, cols, a->q, a->d);
        }
        return;
    }

    int8_t *pq = (int8_t *)(((uintptr_t)scratch + 15) & ~(uintptr_t)15);
    uint16_t *pd = (uint16_t *)(pq + (size_t)PN_PR * cols);
    uint16_t *pm = pd + (size_t)nb * PN_PR;

    uint32_t r = r0;
    for (; r + PN_PR <= r1; r += PN_PR) {
        pn_pack_panel(pq, pd, pm, wb + (size_t)r * row_bytes, row_bytes, cols, q4);
        if (q4) pn_panel_gemm(out, out_stride, r, pq, pd, pm, 1, nb, a);
        else    pn_panel_gemm(out, out_stride, r, pq, pd, pm, 0, nb, a);
    }

    /* whatever is left over after the panels */
    for (; r < r1; r++) {
        const void *row = wb + (size_t)r * row_bytes;
        const uint16_t *wd = row;
        const int8_t *w8;
        if (q4) { pn_unpack_q4_row(pq, row, cols); w8 = pq; }
        else      w8 = (const int8_t *)row + pn_q8_qoff(cols);
        for (uint32_t t = 0; t < a->T; t++) {
            const int8_t *xq = a->q + (size_t)t * a->q_stride;
            const float  *xd = a->d + (size_t)t * a->b_stride;
            const float  *xs = a->s + (size_t)t * a->b_stride;
            out[(size_t)t * out_stride + r] =
                q4 ? pn_dot_i8(w8, wd, wd + nb, 1, nb, xq, xd, xs)
                   : pn_dot_i8(w8, wd, NULL,    0, nb, xq, xd, NULL);
        }
    }
}

static inline float pn_dotf(const float *x, const float *y, uint32_t n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32(x + i),      vld1q_f32(y + i));
        a1 = vfmaq_f32(a1, vld1q_f32(x + i + 4),  vld1q_f32(y + i + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(x + i + 8),  vld1q_f32(y + i + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(x + i + 12), vld1q_f32(y + i + 12));
    }
    for (; i + 4 <= n; i += 4)
        a0 = vfmaq_f32(a0, vld1q_f32(x + i), vld1q_f32(y + i));
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < n; i++) s += x[i] * y[i];
    return s;
}

/* The f32 path: the few f32 matrices, and PN_NO_I8=1. Dequantising a row
 * costs more than the dot that follows it, so this is never the fast path;
 * it is here to be obviously right. */
void pn_k_gemm_f32(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                   const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                   const float *x, uint32_t x_stride, uint32_t T, float *wrow) {
    const char *wb = w;
    for (uint32_t r = r0; r < r1; r++) {
        const void *row = wb + (size_t)r * row_bytes;
        const float *wf;
        if (type == PN_F32) wf = (const float *)row;
        else { pn_k_dequant_row(wrow, row, type, cols); wf = wrow; }
        for (uint32_t t = 0; t < T; t++)
            out[(size_t)t * out_stride + r] =
                pn_dotf(wf, x + (size_t)t * x_stride, cols);
    }
}

/* ------------------------------------------------------- short conv --- */

/* Four channels at a time. The taps are stored per channel - w[ch][K] - so a
 * vector over channels wants tap j of four consecutive channels in one
 * register, which for the four-tap case vld4q_f32 does in a single load;
 * anything else is gathered through the stack, once per four channels and
 * amortised over the whole chunk. The rolling history then lives in registers
 * for the length of the chunk and the sequence loop touches memory only for
 * the input and the output.
 *
 * The SiLU stays scalar and goes through the platform's expf, because the
 * point of this kernel is the loop and not the transcendental: it is the same
 * float core's portable loop computes, so the logits do not move. Dropping
 * the SiLU entirely measured 500 -> 404 ms of a 512-token prefill, i.e. the
 * exp and its divide are a fifth of this op and the scalar walk was the rest.
 */
/* The scalar SwiGLU: the platform's expf, one element at a time. Only
 * neon-dp has a measurement that says a vector exp is worth its ulp. */
void pn_k_swiglu(float *a, const float *b, uint32_t n) {
    for (uint32_t i = 0; i < n; i++)
        a[i] = a[i] * (1.0f / (1.0f + expf(-a[i]))) * b[i];
}

void pn_k_conv_silu(float *out, const float *x, uint32_t stride, uint32_t T,
                    const float *w, float *state, uint32_t C, uint32_t K,
                    uint32_t c0, uint32_t c1) {
    uint32_t ch = c0;
    for (; ch + 4 <= c1; ch += 4) {
        float32x4_t tap[PN_K_CONV_MAX], h[PN_K_CONV_MAX];
        if (K == 4) {
            float32x4x4_t t4 = vld4q_f32(w + (size_t)ch * 4);
            tap[0] = t4.val[0]; tap[1] = t4.val[1];
            tap[2] = t4.val[2]; tap[3] = t4.val[3];
        } else {
            for (uint32_t j = 0; j < K; j++) {
                float tv[4];
                for (uint32_t l = 0; l < 4; l++) tv[l] = w[(size_t)(ch + l) * K + j];
                tap[j] = vld1q_f32(tv);
            }
        }
        for (uint32_t r = 0; r + 1 < K; r++) h[r] = vld1q_f32(state + (size_t)r * C + ch);
        for (uint32_t t = 0; t < T; t++) {
            float32x4_t cur = vld1q_f32(x + (size_t)t * stride + ch);
            float32x4_t y = vmulq_f32(tap[K - 1], cur);
            for (uint32_t r = 0; r + 1 < K; r++) y = vfmaq_f32(y, tap[r], h[r]);
            float yy[4];
            vst1q_f32(yy, y);
            float *o = out + (size_t)t * C + ch;
            for (int l = 0; l < 4; l++) o[l] = yy[l] * (1.0f / (1.0f + expf(-yy[l])));
            for (uint32_t r = 0; r + 2 < K; r++) h[r] = h[r + 1];
            if (K > 1) h[K - 2] = cur;
        }
        for (uint32_t r = 0; r + 1 < K; r++) vst1q_f32(state + (size_t)r * C + ch, h[r]);
    }
    for (; ch < c1; ch++) {          /* the channels past the last group of four */
        const float *wc = w + (size_t)ch * K;
        float hist[PN_K_CONV_MAX];
        for (uint32_t r = 0; r + 1 < K; r++) hist[r] = state[(size_t)r * C + ch];
        for (uint32_t t = 0; t < T; t++) {
            float cur = x[(size_t)t * stride + ch];
            float y = wc[K - 1] * cur;
            for (uint32_t r = 0; r + 1 < K; r++) y += wc[r] * hist[r];
            out[(size_t)t * C + ch] = y * (1.0f / (1.0f + expf(-y)));
            for (uint32_t r = 0; r + 2 < K; r++) hist[r] = hist[r + 1];
            if (K > 1) hist[K - 2] = cur;
        }
        for (uint32_t r = 0; r + 1 < K; r++) state[(size_t)r * C + ch] = hist[r];
    }
}

/* ------------------------------------------------------ gated delta --- */

/* Three quarters of a Qwen3.5 stack carries a [16][128][128] fp32 state
 * instead of a KV cache, and a decode token reads all of it and writes all of
 * it back: 18.9 MB each way for the 0.8B. Measured on a Pi 5 that stream is
 * DRAM bound, not compute bound - dropping the second pass entirely moved
 * decode by 0.6%, while dropping only the *stores* moved it by 10% - so what
 * this code has to do is keep one long ascending walk per pass and let the
 * accumulators live in L1. Two vectors per step cover the FMA latency at that
 * rate; wider unrolls measured no better. Storing to S once instead of twice
 * - a read-only first pass that recomputes the same `row * decay` in the
 * second - is bit for bit the same answer and measured *slower*, decode 17.0
 * against 17.4 tok/s: the second multiply costs more than the store saves.
 *
 * Lane by lane the arithmetic is the scalar loop in backend/ref, fused
 * multiply-add for fused multiply-add, so the two agree bit for bit. */
void pn_k_delta_step(float *S, uint32_t dk, uint32_t dv,
                     const float *q, const float *k, const float *v,
                     float decay, float beta, float qscale,
                     float *out, float *kv) {
    const float32x4_t vdec = vdupq_n_f32(decay);
    const uint32_t n4 = dv & ~3u;

    memset(kv, 0, (size_t)dv * sizeof(float));
    for (uint32_t i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv;
        const float ki = k[i];
        const float32x4_t vk = vdupq_n_f32(ki);
        uint32_t d = 0;
        for (; d + 8 <= n4; d += 8) {
            float32x4_t r0 = vmulq_f32(vld1q_f32(row + d),     vdec);
            float32x4_t r1 = vmulq_f32(vld1q_f32(row + d + 4), vdec);
            vst1q_f32(row + d,     r0);
            vst1q_f32(row + d + 4, r1);
            vst1q_f32(kv + d,     vfmaq_f32(vld1q_f32(kv + d),     vk, r0));
            vst1q_f32(kv + d + 4, vfmaq_f32(vld1q_f32(kv + d + 4), vk, r1));
        }
        for (; d < n4; d += 4) {
            float32x4_t r = vmulq_f32(vld1q_f32(row + d), vdec);
            vst1q_f32(row + d, r);
            vst1q_f32(kv + d, vfmaq_f32(vld1q_f32(kv + d), vk, r));
        }
        for (; d < dv; d++) { row[d] *= decay; kv[d] += ki * row[d]; }
    }

    for (uint32_t d = 0; d < dv; d++) kv[d] = (v[d] - kv[d]) * beta;
    memset(out, 0, (size_t)dv * sizeof(float));

    for (uint32_t i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv;
        const float ki = k[i], qi = q[i] * qscale;
        const float32x4_t vk = vdupq_n_f32(ki), vq = vdupq_n_f32(qi);
        uint32_t d = 0;
        for (; d + 8 <= n4; d += 8) {
            float32x4_t r0 = vfmaq_f32(vld1q_f32(row + d),     vk, vld1q_f32(kv + d));
            float32x4_t r1 = vfmaq_f32(vld1q_f32(row + d + 4), vk, vld1q_f32(kv + d + 4));
            vst1q_f32(row + d,     r0);
            vst1q_f32(row + d + 4, r1);
            vst1q_f32(out + d,     vfmaq_f32(vld1q_f32(out + d),     vq, r0));
            vst1q_f32(out + d + 4, vfmaq_f32(vld1q_f32(out + d + 4), vq, r1));
        }
        for (; d < n4; d += 4) {
            float32x4_t r = vfmaq_f32(vld1q_f32(row + d), vk, vld1q_f32(kv + d));
            vst1q_f32(row + d, r);
            vst1q_f32(out + d, vfmaq_f32(vld1q_f32(out + d), vq, r));
        }
        for (; d < dv; d++) { row[d] += ki * kv[d]; out[d] += qi * row[d]; }
    }
}

/* --------------------------------------------------------- attention --- */
/*
 * G query heads share one kv head, so the cache row is loaded and converted
 * once for all of them: the fp16 -> fp32 conversion costs more than the FMA it
 * feeds, and on ARMv8.0 there is no alternative to converting, because there
 * is no fp16 arithmetic to stay in. G is a literal at the call site so these
 * specialise and the query pointers become constant offsets.
 */
#define PN_SCORES_BODY(G)                                                      \
    do {                                                                       \
        float32x4_t s0[G], s1[G];                                              \
        for (int g = 0; g < (G); g++) { s0[g] = vdupq_n_f32(0); s1[g] = s0[g]; } \
        for (uint32_t i = 0; i + 8 <= n; i += 8) {                             \
            float32x4_t lo = pn_ld4h(k + i), hi = pn_ld4h(k + i + 4);          \
            for (int g = 0; g < (G); g++) {                                    \
                const float *qg = q + (size_t)g * qs + i;                      \
                s0[g] = vfmaq_f32(s0[g], vld1q_f32(qg),     lo);               \
                s1[g] = vfmaq_f32(s1[g], vld1q_f32(qg + 4), hi);               \
            }                                                                  \
        }                                                                      \
        for (int g = 0; g < (G); g++)                                          \
            out[g] = vaddvq_f32(vaddq_f32(s0[g], s1[g]));                      \
        for (uint32_t i = n & ~7u; i < n; i++) {                               \
            float kv = pn_k_f16_to_f32(k[i]);                                  \
            for (int g = 0; g < (G); g++) out[g] += q[(size_t)g * qs + i] * kv; \
        }                                                                      \
    } while (0)

#define PN_ACCUM_BODY(G)                                                       \
    do {                                                                       \
        for (uint32_t i = 0; i + 8 <= n; i += 8) {                             \
            float32x4_t lo = pn_ld4h(v + i), hi = pn_ld4h(v + i + 4);          \
            for (int g = 0; g < (G); g++) {                                    \
                float *og = o + (size_t)g * os + i;                            \
                vst1q_f32(og,     vfmaq_n_f32(vld1q_f32(og),     lo, w[g]));   \
                vst1q_f32(og + 4, vfmaq_n_f32(vld1q_f32(og + 4), hi, w[g]));   \
            }                                                                  \
        }                                                                      \
        for (uint32_t i = n & ~7u; i < n; i++) {                               \
            float vv = pn_k_f16_to_f32(v[i]);                                  \
            for (int g = 0; g < (G); g++) o[(size_t)g * os + i] += w[g] * vv;  \
        }                                                                      \
    } while (0)

/* Any other G. The accumulators are indexed at run time so they live on the
 * stack rather than in registers, but the cache row is still converted once
 * for the whole group, which is the part that costs memory. Walking the row
 * once per head instead — the obvious fallback — multiplies the KV traffic by
 * G. SmolLM2-360M is 15 heads over 5 kv heads, so G is 3 and it fell straight
 * through the switch below; adding case 3 and this path was worth 4% of decode
 * and 6% of prefill on a Pi 400. */
static void pn_scores_any(float *out, const float *q, uint32_t qs, uint32_t G,
                          const uint16_t *k, uint32_t n) {
    float32x4_t a0[PN_ATTN_CHUNK], a1[PN_ATTN_CHUNK];
    for (uint32_t g0 = 0; g0 < G; g0 += PN_ATTN_CHUNK) {
        uint32_t ng = G - g0 < PN_ATTN_CHUNK ? G - g0 : PN_ATTN_CHUNK;
        for (uint32_t g = 0; g < ng; g++) { a0[g] = vdupq_n_f32(0); a1[g] = a0[g]; }
        for (uint32_t i = 0; i + 8 <= n; i += 8) {
            float32x4_t lo = pn_ld4h(k + i), hi = pn_ld4h(k + i + 4);
            for (uint32_t g = 0; g < ng; g++) {
                const float *qg = q + (size_t)(g0 + g) * qs + i;
                a0[g] = vfmaq_f32(a0[g], vld1q_f32(qg),     lo);
                a1[g] = vfmaq_f32(a1[g], vld1q_f32(qg + 4), hi);
            }
        }
        for (uint32_t g = 0; g < ng; g++)
            out[g0 + g] = vaddvq_f32(vaddq_f32(a0[g], a1[g]));
        for (uint32_t i = n & ~7u; i < n; i++) {
            float kv = pn_k_f16_to_f32(k[i]);
            for (uint32_t g = 0; g < ng; g++)
                out[g0 + g] += q[(size_t)(g0 + g) * qs + i] * kv;
        }
    }
}

void pn_k_attn_scores(float *out, const float *q, uint32_t qs, uint32_t G,
                      const uint16_t *k, uint32_t n) {
    switch (G) {
    case 16: PN_SCORES_BODY(16); return;
    case 8:  PN_SCORES_BODY(8);  return;
    case 4:  PN_SCORES_BODY(4);  return;
    case 3:  PN_SCORES_BODY(3);  return;
    case 2:  PN_SCORES_BODY(2);  return;
    case 1:  PN_SCORES_BODY(1);  return;
    default: pn_scores_any(out, q, qs, G, k, n);
    }
}

/* the same, for the value accumulation */
static void pn_accum_any(float *o, uint32_t os, uint32_t G, const float *w,
                         const uint16_t *v, uint32_t n) {
    for (uint32_t i = 0; i + 8 <= n; i += 8) {
        float32x4_t lo = pn_ld4h(v + i), hi = pn_ld4h(v + i + 4);
        for (uint32_t g = 0; g < G; g++) {
            float *og = o + (size_t)g * os + i;
            vst1q_f32(og,     vfmaq_n_f32(vld1q_f32(og),     lo, w[g]));
            vst1q_f32(og + 4, vfmaq_n_f32(vld1q_f32(og + 4), hi, w[g]));
        }
    }
    for (uint32_t i = n & ~7u; i < n; i++) {
        float vv = pn_k_f16_to_f32(v[i]);
        for (uint32_t g = 0; g < G; g++) o[(size_t)g * os + i] += w[g] * vv;
    }
}

void pn_k_attn_accum(float *o, uint32_t os, uint32_t G, const float *w,
                     const uint16_t *v, uint32_t n) {
    switch (G) {
    case 16: PN_ACCUM_BODY(16); return;
    case 8:  PN_ACCUM_BODY(8);  return;
    case 4:  PN_ACCUM_BODY(4);  return;
    case 3:  PN_ACCUM_BODY(3);  return;
    case 2:  PN_ACCUM_BODY(2);  return;
    case 1:  PN_ACCUM_BODY(1);  return;
    default: pn_accum_any(o, os, G, w, v, n);
    }
}

/* ------------------------------------------------------ thread policy --- */

/* A decode matmul reads every weight once and uses it once, so it runs at
 * whatever rate the DRAM will feed it and the answer is a property of the
 * memory system, not of this code. On a Pi 5 two readers already saturate the
 * controller and four lose 8%, so neon-dp halves the pool. A Pi 4 is a
 * different machine entirely — LPDDR4 on a narrower bus behind a slower
 * fabric, with four A72s that each sustain fewer outstanding misses — and a
 * Pi 3 more different still, so the starting point here is all cores, which
 * is the right answer whenever one core cannot saturate the bus on its own.
 *
 * THIS MUST BE MEASURED on the board: run tests/membw, then bench with
 * PN_GEMV_THREADS=1..n, and record the numbers in backend/neon/CLIMB.md
 * before changing the default.
 */
int pn_k_gemv_threads(int n_pool, int q6k_file) {
    (void)q6k_file;               /* measured on neon-dp only; here the plain policy */
    static int v = 0;
    if (!v) {
        const char *e = getenv("PN_GEMV_THREADS");
        v = e ? atoi(e) : n_pool;
        if (v < 1) v = 1;
        if (v > n_pool) v = n_pool;
    }
    return v;
}

/* The same two operations over a run of cached positions. This backend has no
 * reason to traverse the run differently from the caller, so each is the loop
 * the caller used to run. */
void pn_k_attn_scores_n(float *out, uint32_t os, const float *q, uint32_t qs,
                        uint32_t G, const uint16_t *k, uint32_t ks,
                        uint32_t n, uint32_t hd, float scale, float *rowmax) {
    for (uint32_t j = 0; j < n; j++) {
        float tmp[16];   /* core caps the group at PN_MAX_GROUP = 16 */
        pn_k_attn_scores(tmp, q, qs, G, k + (size_t)j * ks, hd);
        for (uint32_t g = 0; g < G; g++) {
            float v = tmp[g] * scale;
            out[(size_t)g * os + j] = v;
            if (v > rowmax[g]) rowmax[g] = v;
        }
    }
}

void pn_k_attn_accum_n(float *o, uint32_t os, uint32_t G,
                       const float *w, uint32_t ws,
                       const uint16_t *v, uint32_t vs,
                       uint32_t n, uint32_t hd) {
    for (uint32_t j = 0; j < n; j++) {
        float wr[16];    /* core caps the group at PN_MAX_GROUP = 16 */
        for (uint32_t g = 0; g < G; g++) wr[g] = w[(size_t)g * ws + j];
        pn_k_attn_accum(o, os, G, wr, v + (size_t)j * vs, hd);
    }
}

/* No vector exponential here: the scalar loop the core used to run, sum in
 * double so that this backend and the reference agree exactly. */
void pn_k_softmax_row(float *x, uint32_t n, float mx) {
    double sum = 0;
    for (uint32_t i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float inv = (float)(1.0 / sum);
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
}
