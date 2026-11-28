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
 * Timings quoted below are marked with the board they came from. The A53 ones
 * are the Pi 3B+; the ones that say Pi 5 are that board running this ARMv8.0
 * code, which is the right ISA on the wrong core. backend/neon/CLIMB.md has
 * every number and what the A53 issues per cycle (tests/isabench on it: one
 * 128-bit vector op a cycle, SADALP at two, a 128-bit load two cycles of L1D,
 * and a load that does not pair with arithmetic).
 */
#ifndef __aarch64__
#error "backend/neon is aarch64-only (ARMv8.0 NEON). Build with BACKEND=ref."
#endif

#include <arm_neon.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>

#include "pnf.h"
#include "kernels.h"

#define PN_PR 4   /* weight rows per prefill panel: one per int32 lane */

/* A prefill row wider than PN_KSLICE_OVER is walked in equal slices of at
 * most PN_KSLICE weights, each slice over all of a thread's panels before
 * the next. The panel streams the chunk's whole activation block (1.25 x T
 * x cols bytes) past four packed rows (5 x cols bytes) once per four rows,
 * and on the A72 past ~4096 the two stop fitting the 32 KB two-way L1
 * together and past ~6144 the block stops staying in the shared 1 MB L2
 * between panels: at 8192, T = 64, 30% more cycles per MAC than at 2048,
 * with L1 read refills 6.3 -> 9.2 and DRAM reads 0.14 -> 0.83 per 1024 MACs
 * (tests/pmu; backend/neon/CLIMB.md, "the A72's long-row gap under the
 * PMU"). Sliced, a 512-token prefill on a Pi 4B (gcc 12.2) is 7-10% faster
 * on Llama-3.2-1B, 5.0-5.4% on MiniCPM5-2B, 5.5-6.5% on LFM2.5-1.2B and 4.5%
 * on Spark-X2.5-1.7B, bit-exact ("PN_KSLICE on the A53" there, E and H); on
 * a Pi 400 (gcc 14.2) 7.4%, 4.5%, 6.1% and 4.2% ("gcc 14's q6_k prefill
 * under PN_KSLICE", once the q6_k pack below is always inlined). A
 * multiple of PN_QK_K, so a q4_k or q6_k slice is whole super-blocks.
 *
 * Only past 4096: rows of 2560-3584, cut in two, fit the L1 whole and pay
 * the slice's reload of `out` and a second pack loop for nothing (level to
 * +5% of the panel on the A72). And not on the A53, where the Makefile
 * defines PN_NO_KSLICE: its panel priced a gain at 4608, but in the engine
 * MiniCPM5-1B and LFM2.5-350M (4608-wide w_down) gained nothing past the
 * relinked control, and the sliced path's presence alone cost MiniCPM5-1B
 * 2.4% of prefill through gcc 14's inlining of the unsliced one, so an A53
 * build compiles without it (backend/neon/CLIMB.md, "PN_KSLICE on the A53"). */
#define PN_KSLICE      2048
#ifndef PN_KSLICE_OVER
#define PN_KSLICE_OVER 4096
#endif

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

/* A run of fp16 to fp32, exact. */
void pn_k_load_f16(float *dst, const uint16_t *src, uint32_t n) {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vld1q_f16((const __fp16 *)(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_high_f32_f16(h));
    }
    for (; i < n; i++) dst[i] = pn_k_f16_to_f32(src[i]);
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
        /* FMAX propagates a NaN, as backend/ref's maximum does, so a block
         * holding one comes out with d and sum NaN (kernels.h): an activation
         * gone NaN is a bug upstream, and a block of plain zeros would hide
         * it for the rest of the model. */
        float32x4_t mx = vmaxq_f32(
            vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                      vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3))),
            vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                      vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7))));
        float dd = vmaxvq_f32(mx) / 127.0f;
        int8_t *qb = q + (size_t)b * PN_QK;
        if (!(dd >= FLT_MIN && dd <= FLT_MAX)) {   /* zeros, as backend/ref */
            memset(qb, 0, PN_QK);
            d[b] = sum[b] = dd <= FLT_MAX ? 0.0f : NAN;
            continue;
        }
        float id = 1.0f / dd;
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

/* 32 nibble MACs into s: `w0` and `w1` are sixteen unpacked nibbles each,
 * `a0`/`a1` their activations. A nibble is 0..15 (or -8..7, the q4_0 panel's
 * centred form, which the lanes read as signed), so a product is at most 1905
 * and four fit in an int16 lane: one SADALP does the whole block and a
 * four-bit block costs five ops where q8_0 costs six. Every four-bit type in
 * the file — q4_1's even/odd halves, q4_0's j and j+16 halves, q4_k's two
 * sub-blocks — is one call to this.
 *
 * The five are one dependency chain, which is a real trade and not obviously
 * the right one. Splitting them into two chains of three (two SMULL/SMLAL
 * pairs summed before the SADALP) measured 10.5 GMAC/s against this shape's
 * 11.9 on a Pi 5 — the extra instruction costs more than the shorter chain
 * saves on an out-of-order core with four block groups already in flight. An
 * in-order A53 may well answer the other way; backend/neon/CLIMB.md says so
 * and says how to check. */
static inline int16x8_t pn_mul32_nib(uint8x16_t w0, uint8x16_t w1,
                                     int8x16_t a0, int8x16_t a1) {
    int8x16_t e = vreinterpretq_s8_u8(w0), o = vreinterpretq_s8_u8(w1);
    int16x8_t t = vmull_s8(vget_low_s8(e), vget_low_s8(a0));
    t = vmlal_high_s8(t, e, a0);
    t = vmlal_s8(t, vget_low_s8(o), vget_low_s8(a1));
    return vmlal_high_s8(t, o, a1);
}

static inline int32x4_t pn_mac32_nib(int32x4_t s, uint8x16_t w0, uint8x16_t w1,
                                     int8x16_t a0, int8x16_t a1) {
    return vpadalq_s16(s, pn_mul32_nib(w0, w1, a0, a1));
}

/* Four rows' int16 products, t0..t3, to the four row sums in one int32x4:
 * lane r is row r, as pn_fold4 gives. The first two pairwise adds stay in
 * int16, so a lane of the result sums four lanes of each t, and every t lane
 * has to be within +-8191 for that to fit. A nibble block (pn_mul32_nib) is
 * four products of at most 1905 a lane, 7620; a q6_k run (pn_mul16) is two
 * of at most 32 x 127 = 4064, 8128. One SADDLP then widens: four ops where
 * four SADDLPs and pn_fold4's three ADDPs were seven, and the same integers. */
static inline int32x4_t pn_fold4_s16(int16x8_t t0, int16x8_t t1,
                                     int16x8_t t2, int16x8_t t3) {
    return vpaddlq_s16(vpaddq_s16(vpaddq_s16(t0, t1), vpaddq_s16(t2, t3)));
}

/* the same with the two halves masked out of one packed register, which is
 * what q4_1 and q4_0 hand it */
static inline int32x4_t pn_mac32_q4(int32x4_t s, uint8x16_t p, uint8x16_t mask,
                                    int8x16_t ae, int8x16_t ao) {
    return pn_mac32_nib(s, vandq_u8(p, mask), vshrq_n_u8(p, 4), ae, ao);
}

/* 16 int8 MACs into s: one q6_k run, which carries its own scale and so needs
 * its own accumulator. The quants are biased to -32..31 and the activation is
 * clamped to +-127, so two products (8128) fit in an int16 lane and the SADALP
 * comes once per run — three ops per sixteen weights, the same rate per weight
 * as q8_0's six per thirty-two. */
static inline int16x8_t pn_mul16(int8x16_t w, int8x16_t a) {
    return vmlal_high_s8(vmull_s8(vget_low_s8(w), vget_low_s8(a)), w, a);
}

static inline int32x4_t pn_mac16(int32x4_t s, int8x16_t w, int8x16_t a) {
    return vpadalq_s16(s, pn_mul16(w, a));
}

/* ------------------------------------------------------ the row chain --- */
/*
 * backend/kernels.h fixes the float side of every int8 dot to backend/ref's:
 * one accumulator a row, starting at +0, blocks ascending, each block's fused
 * multiply-adds in the order ref spells them. The prefill panels further down
 * have that shape by construction - a lane is a row and the block loop is the
 * chain. The decode dots below keep the shape they had, four blocks of one
 * row to a group with the blocks in the lanes, because that is the one this
 * memory system wants: what changed is only the end of a group, where the
 * four blocks' terms now go into one scalar chain a block at a time (FMLA by
 * element) instead of four lane accumulators added up at the end of the row.
 * The chain of a group is issued in the next group's iteration, so that its
 * four dependent FMAs have that group's integer work to hide under.
 *
 * What it replaced added the lanes up at the end, which is a different sum
 * from the panel's: a decode step and a prefill chunk computed one position
 * to different last bits, and a greedy request could answer differently cold
 * and warm. Rows in the lanes, the panel's own layout, was tried first and is
 * the faster kernel out of L2 (5.6 against 8.3 ns a q4_0 block on the A72,
 * 11.3 against 15.1 on the A53), and the slower one from DRAM by 13% on both
 * cores: four rows are four streams, and these cores' decode is bound by how
 * many misses one core keeps in flight, not by its arithmetic. CLIMB.md,
 * "one order", has the measurements and the variants between the two. */

/* acc + p[i]*s[i] for i = 0..3, in order, one rounding each. The chain is
 * lane 0 of a 64-bit vector and each step one FMLA by element: s[i] is the
 * element, and p[i] comes to lane 0 as a free half or one EXT. Lane 1 carries
 * nothing anyone reads. Written as a scalar fmaf, gcc 12 and 14 both emit a
 * DUP for each operand's lane and an FMADD: three more ops a group, and on
 * the A72 7% of a q4_k block out of L2 (CLIMB.md e7). Where one
 * side is a run of floats in memory (xs, xd), it is loaded as one vector and
 * is the element, and the other side is the one rotated. */
#define PN_LANE4(acc, P, Q)                                                    \
    do {                                                                       \
        float32x2_t l_ = vget_low_f32(P), h_ = vget_high_f32(P);               \
        (acc) = vfma_laneq_f32((acc), l_, (Q), 0);                             \
        (acc) = vfma_laneq_f32((acc), vext_f32(l_, l_, 1), (Q), 1);            \
        (acc) = vfma_laneq_f32((acc), h_, (Q), 2);                             \
        (acc) = vfma_laneq_f32((acc), vext_f32(h_, h_, 1), (Q), 3);            \
    } while (0)
#define PN_CHAIN4(acc, P, S) PN_LANE4(acc, P, S)

/* The scalar form: acc + p[i]*q[i] as fmaf on two lanes. For q8_0, q4_0 and
 * q6_k this measured the cheaper of the two in the engine (CLIMB.md e7, e8),
 * DUPs and all: on the A53 the vector form cost SmolLM2-360M (q8_0) 18% of
 * its decode. */
#define PN_CHAIN4S(acc, P, Q)                                                  \
    do {                                                                       \
        (acc) = vfmas_laneq_f32((acc), vgetq_lane_f32((P), 0), (Q), 0);        \
        (acc) = vfmas_laneq_f32((acc), vgetq_lane_f32((P), 1), (Q), 1);        \
        (acc) = vfmas_laneq_f32((acc), vgetq_lane_f32((P), 2), (Q), 2);        \
        (acc) = vfmas_laneq_f32((acc), vgetq_lane_f32((P), 3), (Q), 3);        \
    } while (0)

/* the same with q4_1's min after each block: + m[i]*xs[i] */
#define PN_CHAIN4M(acc, P, S, M, xs4)                                          \
    do {                                                                       \
        float32x2_t l_ = vget_low_f32(P), h_ = vget_high_f32(P);               \
        float32x2_t ml_ = vget_low_f32(M), mh_ = vget_high_f32(M);             \
        float32x4_t x_ = vld1q_f32(xs4);                                       \
        (acc) = vfma_laneq_f32((acc), l_, (S), 0);                             \
        (acc) = vfma_laneq_f32((acc), ml_, x_, 0);                             \
        (acc) = vfma_laneq_f32((acc), vext_f32(l_, l_, 1), (S), 1);            \
        (acc) = vfma_laneq_f32((acc), vext_f32(ml_, ml_, 1), x_, 1);           \
        (acc) = vfma_laneq_f32((acc), h_, (S), 2);                             \
        (acc) = vfma_laneq_f32((acc), mh_, x_, 2);                             \
        (acc) = vfma_laneq_f32((acc), vext_f32(h_, h_, 1), (S), 3);            \
        (acc) = vfma_laneq_f32((acc), vext_f32(mh_, mh_, 1), x_, 3);           \
    } while (0)

/* Dot of a plain int8 row (q8_0 quants) against a pre-quantised int8
 * activation column: six ops a block into its own int32 vector. */
static float pn_dot_q8(const void *row, uint32_t cols,
                       const int8_t *xq, const float *xd) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row;
    const int8_t *w = (const int8_t *)row + pn_q8_qoff(cols);
    const int32x4_t z = vdupq_n_s32(0);
    float acc = 0;
    float32x4_t Pp = vdupq_n_f32(0), Sp = Pp;
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const int8_t *w4 = w + (size_t)b * PN_QK;
        const int8_t *a4 = xq + (size_t)b * PN_QK;
        int32x4_t s0 = pn_mac32(z, vld1q_s8(w4),       vld1q_s8(w4 + 16),
                                   vld1q_s8(a4),       vld1q_s8(a4 + 16));
        int32x4_t s1 = pn_mac32(z, vld1q_s8(w4 + 32),  vld1q_s8(w4 + 48),
                                   vld1q_s8(a4 + 32),  vld1q_s8(a4 + 48));
        int32x4_t s2 = pn_mac32(z, vld1q_s8(w4 + 64),  vld1q_s8(w4 + 80),
                                   vld1q_s8(a4 + 64),  vld1q_s8(a4 + 80));
        int32x4_t s3 = pn_mac32(z, vld1q_s8(w4 + 96),  vld1q_s8(w4 + 112),
                                   vld1q_s8(a4 + 96),  vld1q_s8(a4 + 112));
        PN_CHAIN4S(acc, Pp, Sp);
        Sp = vcvtq_f32_s32(pn_fold4(s0, s1, s2, s3));
        Pp = vmulq_f32(pn_ld4h(wd + b), vld1q_f32(xd + b));
    }
    PN_CHAIN4S(acc, Pp, Sp);
    float r = acc;
    for (; b < nb; b++) {          /* the widths whose block count is not a
                                    * multiple of four: 576 is 18 */
        const int8_t *w1 = w + (size_t)b * PN_QK;
        const int8_t *a1 = xq + (size_t)b * PN_QK;
        int32x4_t s = pn_mac32(z, vld1q_s8(w1), vld1q_s8(w1 + 16),
                                  vld1q_s8(a1), vld1q_s8(a1 + 16));
        r = fmaf(pn_k_f16_to_f32(wd[b]) * xd[b], (float)vaddvq_s32(s), r);
    }
    return r;
}

/* q4_1, fused: mask each block's nibbles straight into the multiply. With
 * one activation column there is nothing to amortise an unpack over. `deint`
 * is a literal: 1 at T = 1, where the activations are [even][odd] per block
 * (pn_k_act_deinterleave) and the two masked halves meet them as they are; 0
 * for the rows a prefill split leaves over, whose activations are in order,
 * so the halves are zipped back first. */
static inline float pn_dot_q4(const void *row, uint32_t cols, const int8_t *xq,
                              const float *xd, const float *xs, const int deint) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row, *wm = wd + nb;
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int32x4_t z = vdupq_n_s32(0);
    float32x2_t acc = vdup_n_f32(0);
    float32x4_t Pp = vdupq_n_f32(0), Sp = Pp, Mp = Pp;
    const float zs[4] = { 0, 0, 0, 0 };
    const float *xsp = zs;
    #define PN_Q41(s, p, ae, ao)                                               \
        do {                                                                   \
            uint8x16_t p_ = (p);                                               \
            if (deint) s = pn_mac32_q4(z, p_, mask, (ae), (ao));               \
            else {                                                             \
                uint8x16_t lo_ = vandq_u8(p_, mask), hi_ = vshrq_n_u8(p_, 4);  \
                s = pn_mac32_nib(z, vzip1q_u8(lo_, hi_), vzip2q_u8(lo_, hi_),  \
                                 (ae), (ao));                                  \
            }                                                                  \
        } while (0)
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const uint8_t *w4 = wq + (size_t)b * (PN_QK / 2);
        const int8_t  *a4 = xq + (size_t)b * PN_QK;
        int32x4_t s0, s1, s2, s3;
        PN_Q41(s0, vld1q_u8(w4),      vld1q_s8(a4),      vld1q_s8(a4 + 16));
        PN_Q41(s1, vld1q_u8(w4 + 16), vld1q_s8(a4 + 32), vld1q_s8(a4 + 48));
        PN_Q41(s2, vld1q_u8(w4 + 32), vld1q_s8(a4 + 64), vld1q_s8(a4 + 80));
        PN_Q41(s3, vld1q_u8(w4 + 48), vld1q_s8(a4 + 96), vld1q_s8(a4 + 112));
        PN_CHAIN4M(acc, Pp, Sp, Mp, xsp);
        Sp = vcvtq_f32_s32(pn_fold4(s0, s1, s2, s3));
        Pp = vmulq_f32(pn_ld4h(wd + b), vld1q_f32(xd + b));
        Mp = pn_ld4h(wm + b);
        xsp = xs + b;
    }
    PN_CHAIN4M(acc, Pp, Sp, Mp, xsp);
    float r = vget_lane_f32(acc, 0);
    for (; b < nb; b++) {
        int32x4_t s;
        PN_Q41(s, vld1q_u8(wq + (size_t)b * (PN_QK / 2)),
               vld1q_s8(xq + (size_t)b * PN_QK), vld1q_s8(xq + (size_t)b * PN_QK + 16));
        r = fmaf(pn_k_f16_to_f32(wd[b]) * xd[b], (float)vaddvq_s32(s), r);
        r = fmaf(pn_k_f16_to_f32(wm[b]), xs[b], r);
    }
    #undef PN_Q41
    return r;
}

/* q4_0, fused, with the -8 taken inside the integer: ref's block is
 * d*xd*sum((q-8)*a), and sum((q-8)*a) = sum(q*a) - 8*sum(a), so the nibbles
 * stay unsigned and each block of the column carries its -8*sum(a) as one
 * int32 (pn_q40_act_bias, once per call), added after the fold. Taking
 * sum(a) back out of the block's own xs/xd instead (exact: one rounding of an
 * integer under 4064) saves that pass per 32 KB claim and costs one FDIV per
 * four blocks, which on the A72 cost 6.5% of a decode token (CLIMB.md e6). ggml's nibble
 * order puts weights j and j+16 of a block in byte j, so the two masked
 * registers index the activation block at +0 and +16, the plain order the
 * quantiser produces. lfm2.5-230m on a Pi 3B+, the fused dot against the
 * scalar loop before it: prefill 9.9 -> 51.1 tok/s, decode 7.1 -> 11.5. */
static void pn_q40_act_bias(int32_t *b, const int8_t *xq, uint32_t cols) {
    for (uint32_t u = 0; u < cols / PN_QK; u++)
        b[u] = -8 * ((int32_t)vaddlvq_s8(vld1q_s8(xq + (size_t)u * PN_QK))
                   + (int32_t)vaddlvq_s8(vld1q_s8(xq + (size_t)u * PN_QK + 16)));
}

static float pn_dot_q40(const void *row, uint32_t cols, const int8_t *xq,
                        const float *xd, const int32_t *ab) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row;
    const uint8_t *wq = (const uint8_t *)row + pn_q40_qoff(cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int32x4_t z = vdupq_n_s32(0);
    float acc = 0;
    float32x4_t Pp = vdupq_n_f32(0), Sp = Pp;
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
        PN_CHAIN4S(acc, Pp, Sp);
        Sp = vcvtq_f32_s32(vaddq_s32(pn_fold4(s0, s1, s2, s3), vld1q_s32(ab + b)));
        Pp = vmulq_f32(pn_ld4h(wd + b), vld1q_f32(xd + b));
    }
    PN_CHAIN4S(acc, Pp, Sp);
    float r = acc;
    for (; b < nb; b++) {          /* the widths under four blocks */
        const int8_t *a1 = xq + (size_t)b * PN_QK;
        int32x4_t s = pn_mac32_q4(z, vld1q_u8(wq + (size_t)b * (PN_QK / 2)), mask,
                                  vld1q_s8(a1), vld1q_s8(a1 + 16));
        r = fmaf(pn_k_f16_to_f32(wd[b]) * xd[b], (float)(vaddvq_s32(s) + ab[b]), r);
    }
    return r;
}

/* --------------------------------------------------------------- q4_k --- */
/*
 * A 144-byte super-block is fp16 d, fp16 dmin, twelve bytes of eight 6-bit
 * scales and eight 6-bit mins, then 128 packed nibbles: eight sub-blocks of
 * 32 with value = d*sc[s]*q - dmin*m[s], and ggml's nibbles are already in
 * true k order, so the activation is untouched (pn_k_act_deinterleave says no
 * for this type). The low nibbles of 32 packed bytes are sub-block 2s and the
 * high nibbles sub-block 2s+1, which is two calls to the five-op nibble MAC
 * per 64 weights. minicpm5-1b on a Pi 3B+ at pp=64 tg=8, against the scalar
 * loop: prefill 1.4 -> 12.7 tok/s, decode 0.6 -> 3.6, and 277 ms/token against
 * the 282 the B/F line predicts.
 *
 * The header is unpacked with one shuffle sequence rather than eight scalar
 * extractions: on an in-order core every scalar-to-vector move is a full
 * pipeline round trip, and there would be sixteen of them per super-block.
 *
 *   ta = TBL(hdr, [4 5 6 7 | 12 13 14 15 | 8 9 10 11 | 12 13 14 15])
 *   ta = USHL(ta, [0 x12 | -4 x4])              high nibble of scales[8..11]
 *   ta = AND (ta, [3F x4 | 0F x4 | 3F x4 | 0F x4])
 *   tb = TBL(hdr, [-- x4 | 4 5 6 7 | -- x4 | 8 9 10 11])   out of range -> 0
 *   tb = SHL(USHR(tb, 6), 4)                    the two high bits, moved up
 *   t  = ta | tb            lanes 0..7 scales, lanes 8..15 mins
 *
 * It is pn_q4k_scale_min for all sixteen at once; core/pnf.h is the contract
 * and tests/kcheck checks this against it on real rows.
 */
static const uint8_t pn_q4k_ia[16] = { 4,5,6,7, 12,13,14,15, 8,9,10,11, 12,13,14,15 };
static const uint8_t pn_q4k_ib[16] = { 64,64,64,64, 4,5,6,7, 64,64,64,64, 8,9,10,11 };
static const uint8_t pn_q4k_mk[16] = { 0x3F,0x3F,0x3F,0x3F, 0x0F,0x0F,0x0F,0x0F,
                                       0x3F,0x3F,0x3F,0x3F, 0x0F,0x0F,0x0F,0x0F };
static const int8_t  pn_q4k_sh[16] = { 0,0,0,0, 0,0,0,0, 0,0,0,0, -4,-4,-4,-4 };

/* lanes 0..7 of the result are the eight scales, lanes 8..15 the eight mins */
static inline uint8x16_t pn_q4k_scales(uint8x16_t hdr) {
    const uint8x16_t ia = vld1q_u8(pn_q4k_ia), ib = vld1q_u8(pn_q4k_ib);
    const uint8x16_t mk = vld1q_u8(pn_q4k_mk);
    const int8x16_t  sh = vld1q_s8(pn_q4k_sh);
    uint8x16_t t = vandq_u8(vshlq_u8(vqtbl1q_u8(hdr, ia), sh), mk);
    uint8x16_t h = vqtbl1q_u8(hdr, ib);
    return vorrq_u8(t, vshlq_n_u8(vshrq_n_u8(h, 6), 4));
}

#define PN_Q4K_GRP(j, lo, hi)                                                  \
    { uint8x16_t p0 = vld1q_u8(q + 32 * (j));                                  \
      uint8x16_t p1 = vld1q_u8(q + 32 * (j) + 16);                             \
      const int8_t *ap = xq + 64 * (j);                                        \
      lo = pn_mac32_nib(lo, vandq_u8(p0, m4), vandq_u8(p1, m4),                \
                        vld1q_s8(ap),      vld1q_s8(ap + 16));                 \
      hi = pn_mac32_nib(hi, vshrq_n_u8(p0, 4), vshrq_n_u8(p1, 4),              \
                        vld1q_s8(ap + 32), vld1q_s8(ap + 48)); }

/* one super-block's eight sub-blocks into the chain: per ref, (d*sc)*xd
 * times the sum, then -(dmin*m) times xs */
/* four sub-blocks: (d*sc)*xd times the sum, then -(dmin*m) times xs */
#define PN_Q4K_CHAIN4(acc, P, S, M, xs4)                                       \
    do {                                                                       \
        float32x2_t l_ = vget_low_f32(P), h_ = vget_high_f32(P);               \
        float32x2_t ml_ = vget_low_f32(M), mh_ = vget_high_f32(M);             \
        float32x4_t x_ = vld1q_f32(xs4);                                       \
        (acc) = vfma_laneq_f32((acc), l_, (S), 0);                             \
        (acc) = vfms_laneq_f32((acc), ml_, x_, 0);                             \
        (acc) = vfma_laneq_f32((acc), vext_f32(l_, l_, 1), (S), 1);            \
        (acc) = vfms_laneq_f32((acc), vext_f32(ml_, ml_, 1), x_, 1);           \
        (acc) = vfma_laneq_f32((acc), h_, (S), 2);                             \
        (acc) = vfms_laneq_f32((acc), mh_, x_, 2);                             \
        (acc) = vfma_laneq_f32((acc), vext_f32(h_, h_, 1), (S), 3);            \
        (acc) = vfms_laneq_f32((acc), vext_f32(mh_, mh_, 1), x_, 3);           \
    } while (0)
#define PN_Q4K_CHAIN(acc, P0, P1, S0, S1, M0, M1, xs8)                         \
    do {                                                                       \
        PN_Q4K_CHAIN4(acc, P0, S0, M0, (xs8));                                 \
        PN_Q4K_CHAIN4(acc, P1, S1, M1, (xs8) + 4);                             \
    } while (0)

static float pn_dot_q4k(const void *row, uint32_t cols,
                        const int8_t *xq, const float *xd, const float *xs) {
    const uint8_t *blk = (const uint8_t *)row;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int32x4_t z = vdupq_n_s32(0);
    float32x2_t acc = vdup_n_f32(0);
    float32x4_t P0 = vdupq_n_f32(0), P1 = P0, S0 = P0, S1 = P0, M0 = P0, M1 = P0;
    const float zs[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    const float *xsp = zs;
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        const uint8_t *q = blk + 16;
        uint8x16_t hdr = vld1q_u8(blk);
        int32x4_t a0 = z, a1 = z, a2 = z, a3 = z, a4 = z, a5 = z, a6 = z, a7 = z;
        PN_Q4K_GRP(0, a0, a1);
        PN_Q4K_GRP(1, a2, a3);
        PN_Q4K_GRP(2, a4, a5);
        PN_Q4K_GRP(3, a6, a7);
        PN_Q4K_CHAIN(acc, P0, P1, S0, S1, M0, M1, xsp);
        S0 = vcvtq_f32_s32(pn_fold4(a0, a1, a2, a3));
        S1 = vcvtq_f32_s32(pn_fold4(a4, a5, a6, a7));
        float32x4_t dd = vcvt_f32_f16(vreinterpret_f16_u8(vget_low_u8(hdr)));
        uint8x16_t t = pn_q4k_scales(hdr);
        uint16x8_t s16 = vmovl_u8(vget_low_u8(t));
        uint16x8_t m16 = vmovl_u8(vget_high_u8(t));
        float32x4_t sc0 = vmulq_laneq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s16))), dd, 0);
        float32x4_t sc1 = vmulq_laneq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s16))), dd, 0);
        M0 = vmulq_laneq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m16))), dd, 1);
        M1 = vmulq_laneq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m16))), dd, 1);
        P0 = vmulq_f32(sc0, vld1q_f32(xd));
        P1 = vmulq_f32(sc1, vld1q_f32(xd + 4));
        xsp = xs;
        blk += PN_Q4K_BB; xq += PN_QK_K; xd += 8; xs += 8;
    }
    PN_Q4K_CHAIN(acc, P0, P1, S0, S1, M0, M1, xsp);
    return vget_lane_f32(acc, 0);
}
#undef PN_Q4K_GRP
#undef PN_Q4K_CHAIN
#undef PN_Q4K_CHAIN4

/* --------------------------------------------------------------- q6_k --- */
/*
 * ggml's block_q6_K: ql[128], qh[64], int8 scales[16], fp16 d = 210 bytes per
 * 256 weights, value(i) = d * scales[i/16] * (q6(i) - 32). The scale is per
 * SIXTEEN weights where the activation's is per thirty-two, so a run is one
 * accumulator of its own and two runs share an activation scale — a zip
 * instead of a broadcast.
 *
 * Per 128-weight half, l in 0..31 — llama.cpp's own loop:
 *   y[l+ 0] = (ql[l   ]&0xF) | ((qh[l]<<4)&0x30) - 32    scale is+0
 *   y[l+32] = (ql[l+32]&0xF) | ((qh[l]<<2)&0x30) - 32    scale is+2
 *   y[l+64] = (ql[l   ]>>4 ) | ((qh[l]   )&0x30) - 32    scale is+4
 *   y[l+96] = (ql[l+32]>>4 ) | ((qh[l]>>2)&0x30) - 32    scale is+6
 *
 * The -32 is carried in the WEIGHTS here, which is the opposite of what
 * backend/neon-dp does and is a property of this core rather than of the
 * format: moving it to the activation side saves sixteen SUBs per super-block
 * and costs four int32 loads and four adds. tests/isabench prices the two
 * against each other on this core at 0.73 and 0.76 MAC/cycle, and prices this
 * half super-block at 175 cycles against a 262-cycle byte budget - 1.5x, the
 * tightest of the four decode dots, so the 4% is worth a row (h7 in CLIMB.md).
 * granite-4.0-350m on a Pi 3B+ at pp=64 tg=8, against the scalar loop: prefill
 * 0.8 -> 22.2 tok/s, decode 0.6 -> 6.2.
 */
#define PN_Q6K_LOAD(h)                                                         \
    const uint8_t *ql = blk + 64 * (h), *qh = blk + 128 + 32 * (h);            \
    uint8x16_t a0 = vld1q_u8(ql),      a1 = vld1q_u8(ql + 16);                 \
    uint8x16_t a2 = vld1q_u8(ql + 32), a3 = vld1q_u8(ql + 48);                 \
    uint8x16_t g0 = vld1q_u8(qh),      g1 = vld1q_u8(qh + 16)

/* One instruction does the AND that masked the shifted qh to its two bits and
 * the OR that joined it to the nibble: a bit select against the 0x30 mask.
 * gcc emits BIF, which writes into the nibble register — dead after — so the
 * constant mask survives the loop and nothing is copied. Two ops a run, not
 * three, and the SUB that biases the run is the third. */
#define PN_Q6K_V(hx, ql_)                                                      \
    vsubq_s8(vreinterpretq_s8_u8(vbslq_u8(m30, (hx), (ql_))), bias)

/* the eight 16-weight runs of one half, in k order */
#define PN_Q6K_RUNS(V)                                                         \
    V[0] = PN_Q6K_V(vshlq_n_u8(g0, 4), vandq_u8(a0, m4));                      \
    V[1] = PN_Q6K_V(vshlq_n_u8(g1, 4), vandq_u8(a1, m4));                      \
    V[2] = PN_Q6K_V(vshlq_n_u8(g0, 2), vandq_u8(a2, m4));                      \
    V[3] = PN_Q6K_V(vshlq_n_u8(g1, 2), vandq_u8(a3, m4));                      \
    V[4] = PN_Q6K_V(g0,                vshrq_n_u8(a0, 4));                     \
    V[5] = PN_Q6K_V(g1,                vshrq_n_u8(a1, 4));                     \
    V[6] = PN_Q6K_V(vshrq_n_u8(g0, 2), vshrq_n_u8(a2, 4));                     \
    V[7] = PN_Q6K_V(vshrq_n_u8(g1, 2), vshrq_n_u8(a3, 4))

static inline float pn_q6k_d(const unsigned char *blk) {
    return pn_k_f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8)));
}

/* the sixteen int8 scales of a super-block, times d, as four float vectors */
static inline void pn_q6k_scales(const unsigned char *blk, float d,
                                 float32x4_t *sc) {
    int8x16_t s8 = vld1q_s8((const int8_t *)blk + 192);
    int16x8_t lo = vmovl_s8(vget_low_s8(s8)), hi = vmovl_s8(vget_high_s8(s8));
    sc[0] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  d);
    sc[1] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), d);
    sc[2] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  d);
    sc[3] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), d);
}

/* q6_k decode, fused: unpack each run straight into its own accumulator. A
 * half super-block's eight run sums become ref's four block pairs -
 * (d*sc_a)*S_a, then (d*sc_b)*S_b fused onto it - and each pair meets its
 * block's xd in the chain. The even runs and the odd ones are folded apart,
 * so the sums need no shuffle; the scales take one UZP a half. Splitting the
 * scales with LD2 instead read 11.8 against 11.1 ns a block on the A72, and
 * xd as one vector instead of four scalars 11.3 (CLIMB.md e7). */
#define PN_Q6K_CHAIN(acc, P, xd4)                                              \
    do {                                                                       \
        (acc) = vfmas_laneq_f32((acc), (xd4)[0], (P), 0);                      \
        (acc) = vfmas_laneq_f32((acc), (xd4)[1], (P), 1);                      \
        (acc) = vfmas_laneq_f32((acc), (xd4)[2], (P), 2);                      \
        (acc) = vfmas_laneq_f32((acc), (xd4)[3], (P), 3);                      \
    } while (0)

static float pn_dot_q6k(const void *row, uint32_t cols,
                        const int8_t *xq, const float *xd) {
    const unsigned char *blk = (const unsigned char *)row;
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m30 = vdupq_n_u8(0x30);
    const int8x16_t bias = vdupq_n_s8(32);
    const int32x4_t z = vdupq_n_s32(0);
    float acc = 0;
    float32x4_t Pp = vdupq_n_f32(0);
    const float zs[4] = { 0, 0, 0, 0 };
    const float *xdp = zs;
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        float32x4_t E[2], O[2];
        float32x4_t sc[4];
        pn_q6k_scales(blk, pn_q6k_d(blk), sc);
        E[0] = vuzp1q_f32(sc[0], sc[1]); O[0] = vuzp2q_f32(sc[0], sc[1]);
        E[1] = vuzp1q_f32(sc[2], sc[3]); O[1] = vuzp2q_f32(sc[2], sc[3]);
        for (int h = 0; h < 2; h++) {
            const int8_t *ap = xq + 128 * h;
            int8x16_t V[8];
            { PN_Q6K_LOAD(h); PN_Q6K_RUNS(V); }
            int32x4_t r0 = pn_mac16(z, V[0], vld1q_s8(ap));
            int32x4_t r1 = pn_mac16(z, V[1], vld1q_s8(ap + 16));
            int32x4_t r2 = pn_mac16(z, V[2], vld1q_s8(ap + 32));
            int32x4_t r3 = pn_mac16(z, V[3], vld1q_s8(ap + 48));
            int32x4_t r4 = pn_mac16(z, V[4], vld1q_s8(ap + 64));
            int32x4_t r5 = pn_mac16(z, V[5], vld1q_s8(ap + 80));
            int32x4_t r6 = pn_mac16(z, V[6], vld1q_s8(ap + 96));
            int32x4_t r7 = pn_mac16(z, V[7], vld1q_s8(ap + 112));
            PN_Q6K_CHAIN(acc, Pp, xdp);
            float32x4_t Se = vcvtq_f32_s32(pn_fold4(r0, r2, r4, r6));
            float32x4_t So = vcvtq_f32_s32(pn_fold4(r1, r3, r5, r7));
            Pp = vfmaq_f32(vmulq_f32(E[h], Se), O[h], So);
            xdp = xd + 4 * h;
        }
        blk += PN_Q6K_BB; xq += PN_QK_K; xd += 8;
    }
    PN_Q6K_CHAIN(acc, Pp, xdp);
    return acc;
}
#undef PN_Q6K_CHAIN

/* One row against one activation column, in whichever dot the type has.
 * `ab` is the column's q4_0 bias and `deint` whether its blocks are
 * [even][odd] (q4_1 at T = 1 only). */
static inline float pn_dot_row(const void *row, uint32_t type, uint32_t cols,
                               const int8_t *xq, const float *xd, const float *xs,
                               const int32_t *ab, int deint) {
    switch (type) {
    case PN_Q4_1: return deint ? pn_dot_q4(row, cols, xq, xd, xs, 1)
                               : pn_dot_q4(row, cols, xq, xd, xs, 0);
    case PN_Q4_0: return pn_dot_q40(row, cols, xq, xd, ab);
    case PN_Q4_K: return pn_dot_q4k(row, cols, xq, xd, xs);
    case PN_Q6_K: return pn_dot_q6k(row, cols, xq, xd);
    default:      return pn_dot_q8(row, cols, xq, xd);
    }
}

/* q6_k prefill, four rows at a time. The rows are unpacked once per chunk to
 * int8 in k order, laid out [run][row][16] so that one 16-weight run of all
 * four rows is four consecutive vectors, and their d*scale as [run][row]
 * floats, one load a run. A column then runs the four rows of a run against
 * one activation vector and folds them in int16 (pn_fold4_s16): eight
 * multiplies, three ADDPs and a SADDLP per 64 MACs where the one-row loop
 * above spends twelve multiplies and drains, plus its fold, per the same 64.
 * The two runs of a 32-block share the activation scale, so the float side is
 * two converts, an FMUL, an FMLA and one FMLA by that scale per 128 MACs.
 * Spark-X2.5-1.7B (all q6_k) on a Pi 4B: CLIMB.md, H9.
 *
 * The pack is always inlined. With a second call in pn_gemm_sliced, gcc 14.2
 * kept it out of line, and with that call in the loop over panels it built
 * the panel's inner loop in the 24 caller-saved vector registers only: 143
 * instructions without a spill, one column after another, against 156 with
 * twelve stack accesses that interleave the four columns over all 32. On the
 * A72 the first ran at 0.98 instructions a cycle and the second at 1.17
 * (tests/pmu, 302.7 against 275.7 cycles per 1024 MACs), and a Pi 400 lost
 * 7% of Granite 4.0-350m's and Qwen3.5-0.8B's prefill, files with no row
 * ever sliced. Inlined, they get it back (+7.2%, +6.4%), and Spark-X2.5-1.7B,
 * whose 6656-wide rows take the sliced copy, gains 10%. gcc 12.2 builds the
 * same unsliced loop either way and its prefill is level on all eight files
 * measured (CLIMB.md, "gcc 14's q6_k prefill under PN_KSLICE"). */
static inline __attribute__((always_inline))
void pn_pack_panel_q6k(int8_t *pq, float *ps, const char *base,
                       size_t row_bytes, uint32_t cols) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m30 = vdupq_n_u8(0x30);
    const int8x16_t bias = vdupq_n_s8(32);
    for (uint32_t r = 0; r < PN_PR; r++) {
        const unsigned char *blk = (const unsigned char *)(base + (size_t)r * row_bytes);
        for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++, blk += PN_Q6K_BB) {
            float32x4_t sv[4];
            float s16[16];
            pn_q6k_scales(blk, pn_q6k_d(blk), sv);
            for (int i = 0; i < 4; i++) vst1q_f32(s16 + 4 * i, sv[i]);
            for (int j = 0; j < 16; j++) ps[((size_t)sb * 16 + j) * PN_PR + r] = s16[j];
            for (int h = 0; h < 2; h++) {
                int8x16_t V[8];
                { PN_Q6K_LOAD(h); PN_Q6K_RUNS(V); }
                for (int i = 0; i < 8; i++)
                    vst1q_s8(pq + (((size_t)sb * 16 + 8 * h + i) * PN_PR + r) * 16, V[i]);
            }
        }
    }
}

/* one column against the panel's two runs u and u+1: lane r of acc is row r */
#define PN_Q6P_COL(acc, qp, dp)                                                \
    do {                                                                       \
        const int8_t *A = (qp) + (size_t)u * 16;                               \
        int8x16_t va0 = vld1q_s8(A), va1 = vld1q_s8(A + 16);                   \
        int32x4_t sa = pn_fold4_s16(pn_mul16(w0, va0), pn_mul16(w1, va0),      \
                                    pn_mul16(w2, va0), pn_mul16(w3, va0));     \
        int32x4_t sb = pn_fold4_s16(pn_mul16(w4, va1), pn_mul16(w5, va1),      \
                                    pn_mul16(w6, va1), pn_mul16(w7, va1));     \
        float32x4_t f = vmulq_f32(vcvtq_f32_s32(sa), s4a);                     \
        f = vfmaq_f32(f, vcvtq_f32_s32(sb), s4b);                              \
        (acc) = vfmaq_n_f32((acc), f, (dp)[u / 2]);                            \
    } while (0)

#define PN_Q6P_LOADW()                                                         \
    const int8_t *W = pq + (size_t)u * (PN_PR * 16);                           \
    int8x16_t w0 = vld1q_s8(W),       w1 = vld1q_s8(W + 16),                   \
              w2 = vld1q_s8(W + 32),  w3 = vld1q_s8(W + 48),                   \
              w4 = vld1q_s8(W + 64),  w5 = vld1q_s8(W + 80),                   \
              w6 = vld1q_s8(W + 96),  w7 = vld1q_s8(W + 112);                  \
    float32x4_t s4a = vld1q_f32(ps + (size_t)u * PN_PR),                       \
                s4b = vld1q_f32(ps + (size_t)u * PN_PR + PN_PR)

static void pn_panel_q6k(float *out, uint32_t out_stride, uint32_t r0,
                         const int8_t *pq, const float *ps, uint32_t cols,
                         const pn_act8 *a, int acc) {
    const uint32_t nrun = cols / 16, T = a->T;
    uint32_t t = 0;
    for (; t + 4 <= T; t += 4) {
        const int8_t *q0 = a->q + (size_t)t * a->q_stride;
        const int8_t *q1 = q0 + a->q_stride, *q2 = q1 + a->q_stride,
                     *q3 = q2 + a->q_stride;
        const float *d0 = a->d + (size_t)t * a->b_stride;
        const float *d1 = d0 + a->b_stride, *d2 = d1 + a->b_stride,
                    *d3 = d2 + a->b_stride;
        float32x4_t c0 = vdupq_n_f32(0), c1 = c0, c2 = c0, c3 = c0;
        if (acc) {
            c0 = vld1q_f32(out + (size_t)(t + 0) * out_stride + r0);
            c1 = vld1q_f32(out + (size_t)(t + 1) * out_stride + r0);
            c2 = vld1q_f32(out + (size_t)(t + 2) * out_stride + r0);
            c3 = vld1q_f32(out + (size_t)(t + 3) * out_stride + r0);
        }
        for (uint32_t u = 0; u < nrun; u += 2) {
            PN_Q6P_LOADW();
            PN_Q6P_COL(c0, q0, d0);
            PN_Q6P_COL(c1, q1, d1);
            PN_Q6P_COL(c2, q2, d2);
            PN_Q6P_COL(c3, q3, d3);
        }
        vst1q_f32(out + (size_t)(t + 0) * out_stride + r0, c0);
        vst1q_f32(out + (size_t)(t + 1) * out_stride + r0, c1);
        vst1q_f32(out + (size_t)(t + 2) * out_stride + r0, c2);
        vst1q_f32(out + (size_t)(t + 3) * out_stride + r0, c3);
    }
    for (; t < T; t++) {
        const int8_t *q0 = a->q + (size_t)t * a->q_stride;
        const float  *d0 = a->d + (size_t)t * a->b_stride;
        float32x4_t c0 = acc ? vld1q_f32(out + (size_t)t * out_stride + r0)
                             : vdupq_n_f32(0);
        for (uint32_t u = 0; u < nrun; u += 2) {
            PN_Q6P_LOADW();
            PN_Q6P_COL(c0, q0, d0);
        }
        vst1q_f32(out + (size_t)t * out_stride + r0, c0);
    }
}
#undef PN_Q6P_COL
#undef PN_Q6P_LOADW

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
 * by side, in **fp32**. One 128-bit load then fills the accumulator where
 * fp16 cost a 64-bit load and an FCVTL — an even trade on issue slots on this
 * core and a better one on the single L1D port — and it is what lets q4_k use
 * the same panel at all, because d*sc[s] and -dmin*m[s] are not fp16
 * quantities. For q8_0 and q4_1 the values are the same f16_to_f32 the
 * epilogue used to compute, hoisted to pack time, so those two types' prefill
 * is bit for bit what it was. */
#define PN_PANEL_SLOT(b)                                                       \
    int8_t *o = pq + (size_t)(b) * (PN_PR * PN_QK) + (size_t)r * PN_QK

static void pn_pack_row_q8(int8_t *pq, float *pd, const char *row,
                           uint32_t cols, uint32_t k0, uint32_t kc, uint32_t r) {
    const uint16_t *wd = (const uint16_t *)row + k0 / PN_QK;
    const int8_t *wq = (const int8_t *)row + pn_q8_qoff(cols) + k0;
    for (uint32_t b = 0; b < kc / PN_QK; b++) {
        PN_PANEL_SLOT(b);
        pd[b * PN_PR + r] = pn_k_f16_to_f32(wd[b]);
        const int8_t *s = wq + (size_t)b * PN_QK;
        vst1q_s8(o,      vld1q_s8(s));
        vst1q_s8(o + 16, vld1q_s8(s + 16));
    }
}

/* a packed q4_1 byte holds weights 2j and 2j+1, so zip restores true k order
 * — which is what the activations are in for every T > 1 */
static void pn_pack_row_q41(int8_t *pq, float *pd, float *pm, const char *row,
                            uint32_t cols, uint32_t k0, uint32_t kc, uint32_t r) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = (const uint16_t *)row + k0 / PN_QK;
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols) + k0 / 2;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (uint32_t b = 0; b < kc / PN_QK; b++) {
        PN_PANEL_SLOT(b);
        pd[b * PN_PR + r] = pn_k_f16_to_f32(wd[b]);
        pm[b * PN_PR + r] = pn_k_f16_to_f32(wd[nb + b]);
        uint8x16_t p  = vld1q_u8(wq + (size_t)b * (PN_QK / 2));
        uint8x16_t lo = vandq_u8(p, mask), hi = vshrq_n_u8(p, 4);
        vst1q_s8(o,      vreinterpretq_s8_u8(vzip1q_u8(lo, hi)));
        vst1q_s8(o + 16, vreinterpretq_s8_u8(vzip2q_u8(lo, hi)));
    }
}

/* q4_0: ggml's order is already k order, so there is no zip, and the -8 is
 * taken off here, once per chunk, rather than paid as a min FMA by every
 * column of every block: the panel then holds -8..7 and runs without a min.
 * That is still a nibble for the int16 fold (four products of at most
 * 8 x 127 a lane). LFM2.5 on a Pi 4B: CLIMB.md, H10. */
static void pn_pack_row_q40(int8_t *pq, float *pd, const char *row,
                            uint32_t cols, uint32_t k0, uint32_t kc, uint32_t r) {
    const uint16_t *wd = (const uint16_t *)row + k0 / PN_QK;
    const uint8_t *wq = (const uint8_t *)row + pn_q40_qoff(cols) + k0 / 2;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t eight = vdupq_n_s8(8);
    for (uint32_t b = 0; b < kc / PN_QK; b++) {
        PN_PANEL_SLOT(b);
        pd[b * PN_PR + r] = pn_k_f16_to_f32(wd[b]);
        uint8x16_t p = vld1q_u8(wq + (size_t)b * (PN_QK / 2));
        vst1q_s8(o,      vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p, mask)), eight));
        vst1q_s8(o + 16, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), eight));
    }
}

/* q4_k: eight 32-blocks a super-block, the low nibbles of the 32 packed bytes
 * being the even sub-block and the high nibbles the odd one, both in true k
 * order. The header goes through pn_q4k_scale_min rather than the shuffle the
 * decode dot uses: this runs once per row per chunk of 64 columns, where the
 * dot runs once per row per column. */
static void pn_pack_row_q4k(int8_t *pq, float *pd, float *pm, const char *row,
                            uint32_t k0, uint32_t kc, uint32_t r) {
    const unsigned char *bp = (const unsigned char *)row + (size_t)pn_nsuper(k0) * PN_Q4K_BB;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (uint32_t sb = 0; sb < pn_nsuper(kc); sb++, bp += PN_Q4K_BB) {
        float d  = pn_k_f16_to_f32((uint16_t)(bp[0] | (bp[1] << 8)));
        float dm = pn_k_f16_to_f32((uint16_t)(bp[2] | (bp[3] << 8)));
        for (int s = 0; s < 8; s++) {
            int sv, mv;
            pn_q4k_scale_min(bp + 4, s, &sv, &mv);
            uint32_t b = sb * 8 + (uint32_t)s;
            PN_PANEL_SLOT(b);
            pd[b * PN_PR + r] = d * (float)sv;
            pm[b * PN_PR + r] = -dm * (float)mv;
            const uint8_t *q = bp + 16 + 32 * (s / 2);
            uint8x16_t p0 = vld1q_u8(q), p1 = vld1q_u8(q + 16);
            if (s & 1) {
                vst1q_s8(o,      vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)));
                vst1q_s8(o + 16, vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)));
            } else {
                vst1q_s8(o,      vreinterpretq_s8_u8(vandq_u8(p0, mask)));
                vst1q_s8(o + 16, vreinterpretq_s8_u8(vandq_u8(p1, mask)));
            }
        }
    }
}
#undef PN_PANEL_SLOT

/* four rows' weights k0 .. k0 + kc - 1, of rows `cols` wide */
static void pn_pack_panel(int8_t *pq, float *pd, float *pm, const char *base,
                          size_t row_bytes, uint32_t type, uint32_t cols,
                          uint32_t k0, uint32_t kc) {
    for (uint32_t r = 0; r < PN_PR; r++) {
        const char *row = base + (size_t)r * row_bytes;
        switch (type) {
        case PN_Q4_1: pn_pack_row_q41(pq, pd, pm, row, cols, k0, kc, r); break;
        case PN_Q4_0: pn_pack_row_q40(pq, pd, row, cols, k0, kc, r);     break;
        case PN_Q4_K: pn_pack_row_q4k(pq, pd, pm, row, k0, kc, r);       break;
        default:      pn_pack_row_q8(pq, pd, row, cols, k0, kc, r);      break;
        }
    }
}

/* the panel's eight weight vectors for block b, plus the four rows' scales */
#define PN_PANEL_LOADW()                                                       \
    const int8_t *W = pq + (size_t)b * (PN_PR * PN_QK);                        \
    int8x16_t w0 = vld1q_s8(W),      w1 = vld1q_s8(W + 16),                    \
              w2 = vld1q_s8(W + 32), w3 = vld1q_s8(W + 48),                    \
              w4 = vld1q_s8(W + 64), w5 = vld1q_s8(W + 80),                    \
              w6 = vld1q_s8(W + 96), w7 = vld1q_s8(W + 112);                   \
    float32x4_t d4 = vld1q_f32(pd + b * PN_PR);                                \
    float32x4_t m4 = has_min ? vld1q_f32(pm + b * PN_PR) : vdupq_n_f32(0)

/* One block of the four panel rows against the column, as the four row sums,
 * in whichever of the two MAC forms the panel's contents allow. `nib` is a
 * literal at the call site. The nibble form folds in int16 (pn_fold4_s16):
 * on an A72 every 128-bit op here costs a cycle, so the three it saves are
 * three of the ~28 a column spends on a block. CLIMB.md, H8. */
#define PN_NIB(wa, wb_)                                                        \
    pn_mul32_nib(vreinterpretq_u8_s8(wa), vreinterpretq_u8_s8(wb_), va0, va1)
#define PN_PANEL_SUMS()                                                        \
    (nib ? pn_fold4_s16(PN_NIB(w0, w1), PN_NIB(w2, w3),                        \
                        PN_NIB(w4, w5), PN_NIB(w6, w7))                        \
         : pn_fold4(pn_mac32(z, w0, w1, va0, va1), pn_mac32(z, w2, w3, va0, va1), \
                    pn_mac32(z, w4, w5, va0, va1), pn_mac32(z, w6, w7, va0, va1)))

/* one column against the four panel rows: lane r of acc is output row r */
#define PN_PANEL_COL(acc, qp, dp, sp)                                          \
    do {                                                                       \
        const int8_t *A = (qp) + (size_t)b * PN_QK;                            \
        int8x16_t va0 = vld1q_s8(A), va1 = vld1q_s8(A + 16);                   \
        (acc) = vfmaq_f32((acc), vmulq_n_f32(d4, (dp)[b]),                     \
                          vcvtq_f32_s32(PN_PANEL_SUMS()));                     \
        if (has_min) (acc) = vfmaq_n_f32((acc), m4, (sp)[b]);                  \
    } while (0)

/* out[t][r0 .. r0+3] for every column in the chunk. Four columns per pass so
 * the eight panel loads are amortised; that is 20 live vectors, which fits.
 * With `acc` the sums start from what `out` holds (the sliced path below).
 * Always inlined: with call sites in two functions, gcc 12 made an
 * out-of-line clone of the q8_0 instance, and SmolLM2-360M's prefill (all
 * q8_0) ran 5.8% slower on the A72 (CLIMB.md, "PN_KSLICE on the A53"). */
static inline __attribute__((always_inline))
void pn_panel_gemm(float *out, uint32_t out_stride, uint32_t r0,
                   const int8_t *pq, const float *pd, const float *pm,
                   int has_min, int nib, uint32_t nb, const pn_act8 *a, int acc) {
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
        if (acc) {
            c0 = vld1q_f32(out + (size_t)(t + 0) * out_stride + r0);
            c1 = vld1q_f32(out + (size_t)(t + 1) * out_stride + r0);
            c2 = vld1q_f32(out + (size_t)(t + 2) * out_stride + r0);
            c3 = vld1q_f32(out + (size_t)(t + 3) * out_stride + r0);
        }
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
        float32x4_t c0 = acc ? vld1q_f32(out + (size_t)t * out_stride + r0)
                             : vdupq_n_f32(0);
        for (uint32_t b = 0; b < nb; b++) {
            PN_PANEL_LOADW();
            PN_PANEL_COL(c0, q0, d0, y0);
        }
        vst1q_f32(out + (size_t)t * out_stride + r0, c0);
    }
}

/* ------------------------------------------------------------- gemms ---- */

/* One panel of PN_PR unpacked rows, plus their scales and mins. q4_0's
 * column bias (cols/32 int32) reuses the front of the same buffer whenever
 * no panel is live in it: in decode, in pn_k_gemv_rows, and for the rows a
 * chunk leaves over after its last panel. */
size_t pn_k_scratch_bytes(uint32_t widest_cols) {
    size_t nb = widest_cols / PN_QK;
    return (size_t)PN_PR * widest_cols + nb * PN_PR * 2 * sizeof(float) + 64;
}

/* the activations from weight k0 on: the same columns, strides and T */
static inline pn_act8 pn_act_slice(const pn_act8 *a, uint32_t k0) {
    pn_act8 s = *a;
    s.q += k0;
    s.d += k0 / PN_QK;
    s.s += k0 / PN_QK;
    return s;
}

#ifndef PN_NO_KSLICE
/* The panels of rows r0 .. rp - 1 of a row wider than PN_KSLICE_OVER, in
 * equal slices of at most PN_KSLICE weights, whole super-blocks each, every
 * slice over all the panels before the next. `out` is zeroed first and
 * every slice's panel starts its sums from it: a +0.0f loaded is the +0.0f
 * the unsliced panel starts from, and a float stored and reloaded is the
 * same float, so each lane sees the same FMA chain in the same order and
 * the result is bit-exact. Kept out of line, apart from pn_k_gemm_i8's own
 * panels, which every row of PN_KSLICE_OVER or fewer takes: with first-slice
 * and later-slice instances of all three panel types in one function, gcc 12
 * cloned them out of line and the q8_0 panel ran 5-8% slower on the A72 at
 * every width (CLIMB.md, "PN_KSLICE on the A53"). */
static __attribute__((noinline)) void pn_gemm_sliced(
        float *out, uint32_t out_stride, uint32_t r0, uint32_t rp,
        const char *wb, size_t row_bytes, uint32_t type, uint32_t cols,
        const pn_act8 *a, int8_t *pq, float *pd, float *pm) {
    const uint32_t nsl = (cols + PN_KSLICE - 1) / PN_KSLICE;
    const uint32_t ks = ((cols + nsl - 1) / nsl + PN_QK_K - 1) / PN_QK_K * PN_QK_K;
    for (uint32_t t = 0; t < a->T; t++)
        memset(out + (size_t)t * out_stride + r0, 0, (size_t)(rp - r0) * sizeof(float));
    for (uint32_t k0 = 0; k0 < cols; k0 += ks) {
        const uint32_t kc = cols - k0 < ks ? cols - k0 : ks, kb = kc / PN_QK;
        const pn_act8 as = pn_act_slice(a, k0);
        for (uint32_t p = r0; p < rp; p += PN_PR) {
            if (type == PN_Q6_K) {
                pn_pack_panel_q6k(pq, pd, wb + (size_t)pn_nsuper(k0) * PN_Q6K_BB
                                              + (size_t)p * row_bytes, row_bytes, kc);
                pn_panel_q6k(out, out_stride, p, pq, pd, kc, &as, 1);
                continue;
            }
            pn_pack_panel(pq, pd, pm, wb + (size_t)p * row_bytes, row_bytes, type,
                          cols, k0, kc);
            if (type == PN_Q8_0)      pn_panel_gemm(out, out_stride, p, pq, pd, pm, 0, 0, kb, &as, 1);
            else if (type == PN_Q4_0) pn_panel_gemm(out, out_stride, p, pq, pd, pm, 0, 1, kb, &as, 1);
            else                      pn_panel_gemm(out, out_stride, p, pq, pd, pm, 1, 1, kb, &as, 1);
        }
    }
}
#endif

void pn_k_gemm_i8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                  const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                  const pn_act8 *a, void *scratch) {
    if (r0 >= r1) return;
    const char *wb = w;
    const uint32_t nb = cols / PN_QK;
    const uint32_t T = a->T;

    int8_t *pq = (int8_t *)(((uintptr_t)scratch + 15) & ~(uintptr_t)15);
    float *pd = (float *)(pq + (size_t)PN_PR * cols);
    float *pm = pd + (size_t)nb * PN_PR;
    /* q4_0's column bias, cols/32 words, in the front of the panel's space:
     * decode has no panel, and a chunk's leftover rows come after its last */
    int32_t *ab = (int32_t *)pq;

    /* Decode: one column, nothing to amortise an unpack over. */
    if (T == 1) {
        switch (type) {
        case PN_Q4_1:
            for (uint32_t r = r0; r < r1; r++)
                out[r] = pn_dot_q4(wb + (size_t)r * row_bytes, cols, a->q, a->d, a->s, 1);
            return;
        case PN_Q4_0:
            pn_q40_act_bias(ab, a->q, cols);
            for (uint32_t r = r0; r < r1; r++)
                out[r] = pn_dot_q40(wb + (size_t)r * row_bytes, cols, a->q, a->d, ab);
            return;
        case PN_Q4_K:
            for (uint32_t r = r0; r < r1; r++)
                out[r] = pn_dot_q4k(wb + (size_t)r * row_bytes, cols, a->q, a->d, a->s);
            return;
        case PN_Q6_K:
            for (uint32_t r = r0; r < r1; r++)
                out[r] = pn_dot_q6k(wb + (size_t)r * row_bytes, cols, a->q, a->d);
            return;
        default:
            for (uint32_t r = r0; r < r1; r++)
                out[r] = pn_dot_q8(wb + (size_t)r * row_bytes, cols, a->q, a->d);
            return;
        }
    }

    /* Rows r0 .. rp - 1 are the panels'; the rest take the decode dot a
     * column at a time. A row wider than PN_KSLICE_OVER takes its panels in
     * slices (pn_gemm_sliced), except in an A53 build. */
    const uint32_t rp = r0 + (r1 - r0) / PN_PR * PN_PR;
#ifdef PN_NO_KSLICE
    (void)rp;
#endif
    uint32_t r = r0;

    /* q6_k has a scale per sixteen weights where the q4 panel carries one
     * per thirty-two, so it has a panel of its own: four rows unpacked per
     * chunk. */
    if (type == PN_Q6_K) {
#ifndef PN_NO_KSLICE
        if (cols > PN_KSLICE_OVER) {
            pn_gemm_sliced(out, out_stride, r0, rp, wb, row_bytes, type, cols, a, pq, pd, pm);
            r = rp;
        }
#endif
        for (; r + PN_PR <= r1; r += PN_PR) {
            pn_pack_panel_q6k(pq, pd, wb + (size_t)r * row_bytes, row_bytes, cols);
            pn_panel_q6k(out, out_stride, r, pq, pd, cols, a, 0);
        }
    } else {
#ifndef PN_NO_KSLICE
        if (cols > PN_KSLICE_OVER) {
            pn_gemm_sliced(out, out_stride, r0, rp, wb, row_bytes, type, cols, a, pq, pd, pm);
            r = rp;
        }
#endif
        for (; r + PN_PR <= r1; r += PN_PR) {
            pn_pack_panel(pq, pd, pm, wb + (size_t)r * row_bytes, row_bytes, type, cols, 0, cols);
            /* q8_0 is the only type whose panel holds a full int8; the three
             * four-bit types hand it nibbles and get the five-op MAC, and
             * q4_0's are already centred, so it has no min. The flags are
             * literals here, so each call specialises. */
            if (type == PN_Q8_0)      pn_panel_gemm(out, out_stride, r, pq, pd, pm, 0, 0, nb, a, 0);
            else if (type == PN_Q4_0) pn_panel_gemm(out, out_stride, r, pq, pd, pm, 0, 1, nb, a, 0);
            else                      pn_panel_gemm(out, out_stride, r, pq, pd, pm, 1, 1, nb, a, 0);
        }
    }

    /* Whatever is left over after the panels, at most three rows: the decode
     * dot, one column at a time, with the activations in order (every T
     * but 1 has them so). */
    for (uint32_t t = 0; r < r1 && t < T; t++) {
        const int8_t *xq = a->q + (size_t)t * a->q_stride;
        if (type == PN_Q4_0) pn_q40_act_bias(ab, xq, cols);
        for (uint32_t rr = r; rr < r1; rr++)
            out[(size_t)t * out_stride + rr] =
                pn_dot_row(wb + (size_t)rr * row_bytes, type, cols, xq,
                           a->d + (size_t)t * a->b_stride, a->s + (size_t)t * a->b_stride,
                           ab, 0);
    }
}

/* Every path above is in ref's order already, so the panel order is it. */
void pn_k_gemm_i8_panel(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                        const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                        const pn_act8 *a, void *scratch) {
    pn_k_gemm_i8(out, out_stride, r0, r1, w, row_bytes, type, cols, a, scratch);
}

/* The head's scattered rows: the decode dot, a row at a time. */
void pn_k_gemv_rows(float *out, const int32_t *rows, uint32_t n,
                    const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                    const pn_act8 *a, void *scratch) {
    if (!n) return;
    int32_t *ab = (int32_t *)(((uintptr_t)scratch + 15) & ~(uintptr_t)15);
    if (type == PN_Q4_0) pn_q40_act_bias(ab, a->q, cols);
    const int deint = pn_k_act_deinterleave(type, 1);
    for (uint32_t i = 0; i < n; i++)
        out[rows[i]] = pn_dot_row((const char *)w + (size_t)rows[i] * row_bytes, type,
                                  cols, a->q, a->d, a->s, ab, deint);
}

/* One int8 dot on ARMv8.0: SMULL/SMLAL into int16, drained by SADALP. */
const char *pn_k_dot(int i) { return i <= 0 ? "smlal" : NULL; }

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
 * The SiLU stays scalar and goes through the platform's expf. Dropping it
 * entirely measured 500 -> 404 ms of a 512-token prefill, i.e. the exp and
 * its divide are a fifth of this op and the scalar walk was the rest; and
 * silu4 below in its place moved Qwen3.5-0.8B's nll by +0.26% (paired,
 * t = 3.99), where the same silu4 in the SwiGLU alone did not (t = -0.14).
 * The conv's output is the delta rule's q, k and v, so its error feeds a
 * recurrence (backend/neon/CLIMB.md, 2026-10-05, P5).
 */
/* exp(x) for x <= 0, four lanes: neon-dp's pn_k_exp4, line for line (its
 * comment there has the derivation). Cody-Waite reduction with ln2 split in
 * two, a degree-6 Taylor on [-ln2/2, ln2/2], the exponent pasted on, flushed
 * to the smallest normal below -87. Max relative error 1.2e-7 against expf
 * over [-87, 0]. Only non-positive arguments: the softmax subtracts the row
 * maximum first and silu4 reflects the negative half. */
static inline float32x4_t pn_k_exp4(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
    float32x4_t y  = vmulq_f32(x, vdupq_n_f32(1.44269504088896341f));
    float32x4_t nf = vrndnq_f32(y);
    float32x4_t r  = vfmsq_f32(x, nf, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, nf, vdupq_n_f32(1.42860676533018694e-06f));
    float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(nf), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

/* x * sigmoid(x), four lanes, on pn_k_exp4 above; neon-dp's, line for line.
 *
 * The naive x / (1 + exp(-x)) would hand exp a positive argument for every
 * negative x, which is exactly what pn_k_exp4 does not do. The reflected form
 * avoids it without a second exponential: with e = exp(-|x|),
 *
 *     x >= 0   sigmoid(x) = 1 / (1 + e)          because e = exp(-x)
 *     x <  0   sigmoid(x) = e / (1 + e)          because e = exp(x)
 *
 * so the only thing that differs between the halves is the numerator, and a
 * select over vcltzq_f32 covers it. The two halves meet at x = 0, where
 * e = 1 and both read 1/2, so the branch boundary is not a discontinuity and
 * -0.0f - which is not less than zero - takes the upper half and returns
 * -0.0f.
 *
 * The factor carries the same one-sided clamp the exponential has, and it is
 * not cosmetic. Below -87 the exponential is pinned at exp(-87) = 1.6e-38
 * rather than continuing down, so the product x*e stops shrinking with x and
 * starts *growing* with it: at x = -3.4e38 it reads -5.6 where silu has long
 * since underflowed to zero. tests/kcheck's silu-specials case is what found
 * that, and the naive x/(1+exp(-x)) form has the same hole from the other
 * side - its denominator saturates at exp(88). Clamping the factor to -88
 * costs one FMAX and makes the whole negative tail read 1.4e-36, which is
 * zero to anything downstream. The positive half is untouched: the clamp
 * cannot bind above zero, so silu(1e10) is still exactly 1e10.
 *
 * Measured against a double reference over [-60, 60]: worst 3.5e-7 relative,
 * 1.3e-6 absolute, i.e. three to four ulp of the result - the same as the
 * two-sided form it replaces, for one exponential instead of two. */
static inline float32x4_t silu4(float32x4_t x) {
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t xc  = vmaxq_f32(x, vdupq_n_f32(-88.0f));
    float32x4_t e   = pn_k_exp4(vnegq_f32(vabsq_f32(xc)));
    float32x4_t num = vbslq_f32(vcltzq_f32(xc), e, one);
    return vdivq_f32(vmulq_f32(xc, num), vaddq_f32(one, e));
}

/* a = silu(a) * b, on silu4. The tail goes through a zero-padded vector so
 * the answer does not depend on where pn_parallel_for cut the run. The
 * scalar expf and divide this replaces were 2.9% of a SmolLM2-135M prefill,
 * and silu4 is worth +1.3% of it on a Pi 4B (gcc 12); on the Pi 400 (gcc 14)
 * it bought nothing on two files where the SwiGLU is 1% (backend/neon/
 * CLIMB.md, a5 and 2026-10-05 P5). */
void pn_k_swiglu(float *a, const float *b, uint32_t n) {
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1q_f32(a + i, vmulq_f32(silu4(vld1q_f32(a + i)), vld1q_f32(b + i)));
    if (i < n) {
        float t[4] = { 0, 0, 0, 0 }, u[4] = { 0, 0, 0, 0 };
        for (uint32_t j = 0; i + j < n; j++) { t[j] = a[i + j]; u[j] = b[i + j]; }
        vst1q_f32(t, vmulq_f32(silu4(vld1q_f32(t)), vld1q_f32(u)));
        for (uint32_t j = 0; i + j < n; j++) a[i + j] = t[j];
    }
}

/* The scalar GeGLU, ref's loop on the platform's erff; see backend/kernels.h
 * for why only neon-dp answers it with a polynomial. */
void pn_k_geglu(float *a, const float *b, uint32_t n) {
    for (uint32_t i = 0; i < n; i++)
        a[i] = 0.5f * a[i] * (1.0f + erff(a[i] * 0.70710678118654752f)) * b[i];
}

/* gelu_tanh(x) * b, four lanes: neon-dp's geglu_tanh4, line for line (its
 * comment has the derivation): x*sigmoid(z), z = 2u, on silu4's reflected
 * sigmoid and pn_k_exp4, with x clamped at -11 so the negative tail reads
 * zero. The scalar tanhf it replaces was 13% of an EmbeddingGemma 2
 * embedding on a Pi 4B (CLIMB.md, 2026-10-08, t1). */
static inline float32x4_t geglu_tanh4(float32x4_t x, float32x4_t b) {
    float32x4_t one = vdupq_n_f32(1.0f);
    x = vmaxq_f32(x, vdupq_n_f32(-11.0f));
    float32x4_t x2  = vmulq_f32(x, x);
    float32x4_t z   = vmulq_f32(x, vfmaq_f32(vdupq_n_f32(1.5957691216057308f), x2,
                                             vdupq_n_f32(0.0713548162726009f)));
    float32x4_t e   = pn_k_exp4(vnegq_f32(vabsq_f32(z)));
    float32x4_t num = vbslq_f32(vcltzq_f32(z), e, one);
    return vmulq_f32(vdivq_f32(vmulq_f32(x, num), vaddq_f32(one, e)), b);
}

/* a = gelu_tanh(a) * b, the tail through a zero-padded vector so the answer
 * does not depend on where pn_parallel_for cut the run. */
/* cap * tanh(x / cap), four lanes. With u = x / cap and e = exp(-2|u|),
 * tanh|u| = (1 - e) / (1 + e): one exponential and one divide, the sign put
 * back after. Below |u| = 1/8 the 1 - e cancels, so there it is the odd
 * series to u^7 instead, whose next term is 2e-9 of u. A few ulp from ref's
 * tanhf everywhere (tests/kcheck). Large |x| pins e at 1.6e-38 and reads
 * +-cap; a NaN comes through. */
static inline float32x4_t softcap4(float32x4_t x, float32x4_t cap, float32x4_t inv) {
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t u = vmulq_f32(x, inv), a = vabsq_f32(u);
    float32x4_t e = pn_k_exp4(vmulq_f32(a, vdupq_n_f32(-2.0f)));
    float32x4_t big = vdivq_f32(vsubq_f32(one, e), vaddq_f32(one, e));
    float32x4_t a2 = vmulq_f32(a, a);
    float32x4_t p = vdupq_n_f32(-17.0f / 315.0f);
    p = vfmaq_f32(vdupq_n_f32(2.0f / 15.0f), p, a2);
    p = vfmaq_f32(vdupq_n_f32(-1.0f / 3.0f), p, a2);
    float32x4_t small = vfmaq_f32(a, vmulq_f32(a, a2), p);
    float32x4_t t = vbslq_f32(vcltq_f32(a, vdupq_n_f32(0.125f)), small, big);
    t = vbslq_f32(vdupq_n_u32(0x80000000u), u, t);          /* tanh's sign is u's */
    return vmulq_f32(cap, t);
}

/* the tail through a zero-padded vector, so where the pool cuts the run
 * does not change a bit */
void pn_k_softcap(float *x, uint32_t n, float cap) {
    float32x4_t c = vdupq_n_f32(cap), inv = vdupq_n_f32(1.0f / cap);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, softcap4(vld1q_f32(x + i), c, inv));
    if (i < n) {
        float t[4] = { 0, 0, 0, 0 };
        for (uint32_t j = 0; i + j < n; j++) t[j] = x[i + j];
        vst1q_f32(t, softcap4(vld1q_f32(t), c, inv));
        for (uint32_t j = 0; i + j < n; j++) x[i + j] = t[j];
    }
}

void pn_k_geglu_tanh(float *a, const float *b, uint32_t n) {
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1q_f32(a + i, geglu_tanh4(vld1q_f32(a + i), vld1q_f32(b + i)));
    if (i < n) {
        float t[4] = { 0, 0, 0, 0 }, u[4] = { 0, 0, 0, 0 };
        for (uint32_t j = 0; i + j < n; j++) { t[j] = a[i + j]; u[j] = b[i + j]; }
        vst1q_f32(t, geglu_tanh4(vld1q_f32(t), vld1q_f32(u)));
        for (uint32_t j = 0; i + j < n; j++) a[i + j] = t[j];
    }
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
            /* fmaf, as the group's vfmaq does: whether a channel is summed
             * here or in a group depends on where its thread's share ends,
             * and -ffp-contract=fast leaves which product fuses to the
             * compiler (tests/kcheck.c, the conv's split). */
            for (uint32_t r = 0; r + 1 < K; r++) y = fmaf(wc[r], hist[r], y);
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
static void delta_step(float *S, uint32_t dk, uint32_t dv,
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

/* A chunk is its tokens in order; this backend has no reason to do more. */
void pn_k_delta_chunk(float *S, uint32_t dk, uint32_t dv, uint32_t T,
                      const float *q, const float *k, uint32_t qk_stride,
                      const float *v, uint32_t v_stride,
                      const float *decay, const float *beta, float qscale,
                      float *out, uint32_t out_stride, float *scratch) {
    for (uint32_t t = 0; t < T; t++)
        delta_step(S, dk, dv, q + (size_t)t * qk_stride,
                   k + (size_t)t * qk_stride, v + (size_t)t * v_stride,
                   decay[t], beta[t], qscale, out + (size_t)t * out_stride,
                   scratch);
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
 * memory system, not of this code. Every board this backend serves is
 * saturated by two readers and slower with four (tests/membw: Pi 4B 4.27
 * against 3.97 GB/s, Pi 400 3.65 against 3.40, Pi 3 2.60 against 2.12), so,
 * as on neon-dp, half the pool reads. On a Pi 4B, with core/pool.c's workers
 * spinning long enough not to park while they sit a matmul out, two readers
 * against four take -2.8% (LFM2.5-230M), -4.1% (350M), -6.5% (1.2B) and
 * -4.4% (2.6B) off a decode token, and leave the all-q6_k Spark-X2.5-1.7B
 * where it was (backend/neon/CLIMB.md, C2). The Pi 400 agrees on four llama
 * and qwen3.5 files, the all-q6_k Qwen3.5-0.8B included (-2.3%).
 *
 * Which two cores is not this function's to say, and it matters: the A72
 * cluster does not serve two streaming neighbours (cpu n and n+1, 3 and 0
 * included) equally, 144 ms of a MiniCPM5-1B token for the later core's half
 * against 162 for the other's, where cpus 0 and 2 or 1 and 3 take 150 each.
 * core/forward.c deals decode rows out (pn_deal) so that the matmul does
 * not wait for the slower half. Two readers are still the count: on a Pi 400 the decode matmuls of MiniCPM5-1B run at
 * 3.66 GB/s at two, 3.59 at three and 3.53 at four, Llama-3.2-1B's at
 * 3.76-3.84, 3.65-3.68 and 3.55 (CLIMB.md, 2026-10-01, G1b and G7).
 *
 * One core answers differently. The A53 (Pi 3, Zero 2 W) is in order, and
 * its decode dots sit only 1.5x (q6_k) and 1.9x (q4_0) inside their byte
 * budget at four readers (CLIMB.md, "What the A53 actually issues"), so at
 * two a core cannot keep up with its half of the bytes. Three of four is the
 * answer there for every type with an unpack, and q8_0, 3.7x inside, still
 * wants two. On a Pi 3, against two readers: Granite 4.0-350m (q6_k) -12.8%
 * of a decode token, Qwen3.5-0.8B (q6_k) -12.0%, MiniCPM5-1B (q4_k) -11.5%,
 * LFM2.5-350M (q4_0) -2.8%, LFM2.5-230M (q4_0) +0.6%; SmolLM2-135M (q8_0)
 * would lose 4.7% at three (CLIMB.md, the A53 verification). The core is
 * read from MIDR_EL1, which Linux exposes; where it cannot be read the answer
 * is the A72's. PN_GEMV_THREADS overrides; all of this is read once, because
 * this is on the path of every matmul of every token. */
static int pn_cpu_is_a53(void) {
#ifdef __linux__
    FILE *f = fopen("/sys/devices/system/cpu/cpu0/regs/identification/midr_el1", "r");
    if (!f) return 0;
    unsigned long long midr = 0;
    int ok = fscanf(f, "%llx", &midr) == 1;
    fclose(f);
    /* implementer 0x41 (Arm), part number 0xd03 (Cortex-A53) */
    return ok && ((midr >> 24) & 0xff) == 0x41 && ((midr >> 4) & 0xfff) == 0xd03;
#else
    return 0;
#endif
}

int pn_k_gemv_threads(int n_pool, uint32_t main_type) {
    static int env = -1, a53 = 0;
    if (env < 0) {
        const char *e = getenv("PN_GEMV_THREADS");
        env = e ? atoi(e) : 0;
        a53 = pn_cpu_is_a53();
    }
    int half = n_pool > 2 ? n_pool / 2 : n_pool;
    int dflt = a53 && main_type != PN_Q8_0 ? n_pool - n_pool / 4 : half;
    int v = env > 0 ? env : dflt;
    if (v < 1) v = 1;
    return v > n_pool ? n_pool : v;
}

/* The prefill panel is four rows (PN_PR). The A72 cluster does not serve
 * two streaming neighbours (cpu n and n+1, 3 and 0 included) equally: on a
 * Pi 400 the later core's half of a MiniCPM5-1B token's matrices takes 144
 * ms and the other's 162, where cpus 0 and 2 or 1 and 3 take 150 each, with
 * the same instructions and cache refills in every case (tests/pmu.h
 * counters). With static halves the matmul waited for the slower one, and
 * fixed 32 KB claims (16-128 KB all the same, 4 KB and 256 KB a little
 * worse) made both finish together: a decode token 2-6% shorter on
 * neighbours, level on an opposite pair, and the median -1.9 to -5.4% on
 * seven files of nine unpinned (CLIMB.md, 2026-10-01 and 2026-10-02, G7,
 * G7b, A1-A3). core/forward.c's deal does the same evening without a size
 * to pick, and this file's T = 1 path does nothing per call, so the pieces
 * it halves down to cost nothing here. */
uint32_t pn_k_panel_rows(void) { return 4; }

/* 64 columns, whatever the width. On a Pi 400 (A72, one 1 MB L2 and no L3)
 * 128 against 64 on a 512-token prompt reads +1.1 to +4.6% of prefill on
 * four files of six, from Qwen3.5-0.8B (widest 3584) to LFM2.5-1.2B (8192),
 * and ties on the other two inside a 2% layout effect; at 100 tokens it is
 * level or -1.7 to -3.4% with passes of both signs, and 96 is no better. The
 * wide matmuls and the fp32 activations between ops both outgrow that L2 at
 * 128, where the Pi 5 had a 2 MB L3 behind it (backend/neon/CLIMB.md, "the
 * chunk and the stride"; backend/neon-dp/CLIMB.md, "The prefill chunk and
 * the parallel floor"). The A53's L2 is half the A72's, so it gets 64 too;
 * there it was measured only for what 128 would cost, 4-15 MiB of a chat's
 * peak RSS. */
uint32_t pn_k_chunk(uint32_t widest) { (void)widest; return 64; }

/* 4 ms, the time both of this backend's cores measured best: 1000000 polls,
 * 3.9 ms on a Pi 4B's A72 and 3.6 ms on a Pi 3's A53, against 20000 polls
 * (78 and 72 us). LFM2.5-350M decode -4 to -6% at two readers on the Pi 4B,
 * and -0.4 to -6.2% on the Pi 3 at every reader count; the price there was
 * 1 C of peak over a 17-minute decode at its three readers (backend/neon/
 * CLIMB.md, R2, C1 and "The spin's heat"). The idle waits in a decode step
 * are bytes over bandwidth, and these boards have a third of a Pi 5's or
 * less, so the Pi 5's 1 ms would end inside waits of 0.2-3 ms here. Nothing
 * between 78 us and 3.6 ms has been measured on either core
 * (backend/neon-dp/CLIMB.md, "The pool's spin as a time budget"). */
double pn_k_spin_ms(void) { return 4.0; }
int pn_k_batch_experts(void) { return 0; }   /* as neon-dp, unmeasured here */

/* The same two operations over a run of cached positions.
 *
 * scores_n: a register tile of R query rows x two positions. Each (row,
 * position) keeps the two lane accumulators the per-position body above
 * keeps and folds them the same way: vpaddq twice is vaddvq's
 * ((l0+l1)+(l2+l3)), so every score is bit-identical to that body's, and
 * kcheck compares them. What the tile changes is the loads: per eight lanes
 * the per-position body loads every row's queries for one converted K chunk,
 * one load per FMA on a core with one load pipe; here a query chunk feeds
 * two positions and a K chunk four rows. Positions go in runs of PN_ATT_KB
 * of cache rows (128 positions at head_dim 64) so that the rows the row
 * tiles share stay in L1.
 *
 * Two details carry a third of it. The tile's query rows are packed into a
 * stack copy once per run, so every query address is a constant offset from
 * one register: with the run-time stride gcc 12 kept a pointer per row and
 * offset and spilled them. And the lane loop is unrolled by four, not fully:
 * at head_dim 64 a full unroll hoists all 32 conversions and spills the
 * accumulators. One A72, a 256-position run at head_dim 64, G = 4: 1.78
 * GMAC/s through the per-position body, 2.75 tiled, 2.95 packed, 3.54
 * unrolled by four (by 2 / none / by 8: 3.57 / 3.49 / 2.88). Eight rows a
 * position and an fp32 copy of the run's K shared by the row tiles were
 * both slower here (3.31 and 3.26 against 3.56 at G = 8): this core's tile
 * is not bound by its FCVTLs.
 * backend/neon/CLIMB.md, 2026-10-05, P1-P1d. */
#define PN_ATT_KB 16

#define PN_SC_TILE(R, HD)                                                      \
    do {                                                                       \
        float32x4_t a0[R][2], a1[R][2];                                        \
        for (int r = 0; r < (R); r++)                                          \
            for (int p = 0; p < 2; p++) { a0[r][p] = vdupq_n_f32(0); a1[r][p] = a0[r][p]; } \
        const uint16_t *k0 = k + (size_t)j * ks, *k1 = k0 + ks;                \
        _Pragma("GCC unroll 4")                                                \
        for (uint32_t i = 0; i + 8 <= (HD); i += 8) {                          \
            float32x4_t l0 = pn_ld4h(k0 + i), h0 = pn_ld4h(k0 + i + 4);        \
            float32x4_t l1 = pn_ld4h(k1 + i), h1 = pn_ld4h(k1 + i + 4);        \
            for (int r = 0; r < (R); r++) {                                    \
                float32x4_t ql = vld1q_f32(qp + r * (HD) + i);                 \
                float32x4_t qh = vld1q_f32(qp + r * (HD) + i + 4);             \
                a0[r][0] = vfmaq_f32(a0[r][0], ql, l0);                        \
                a1[r][0] = vfmaq_f32(a1[r][0], qh, h0);                        \
                a0[r][1] = vfmaq_f32(a0[r][1], ql, l1);                        \
                a1[r][1] = vfmaq_f32(a1[r][1], qh, h1);                        \
            }                                                                  \
        }                                                                      \
        for (int r = 0; r < (R); r++) {                                        \
            float32x4_t z = vpaddq_f32(vaddq_f32(a0[r][0], a1[r][0]),          \
                                       vaddq_f32(a0[r][1], a1[r][1]));         \
            float32x2_t s = vmul_n_f32(vpadd_f32(vget_low_f32(z), vget_high_f32(z)), scale); \
            vst1_f32(og + (size_t)r * os + j, s);                              \
            mxv[r] = vmax_f32(mxv[r], s);                                      \
        }                                                                      \
    } while (0)

/* one position, R rows: the per-position body's arithmetic, for the odd
 * position at the end of a run */
#define PN_SC_ONE(R, HD)                                                       \
    do {                                                                       \
        float32x4_t a0[R], a1[R];                                              \
        for (int r = 0; r < (R); r++) { a0[r] = vdupq_n_f32(0); a1[r] = a0[r]; } \
        const uint16_t *k0 = k + (size_t)j * ks;                               \
        _Pragma("GCC unroll 4")                                                \
        for (uint32_t i = 0; i + 8 <= (HD); i += 8) {                          \
            float32x4_t l0 = pn_ld4h(k0 + i), h0 = pn_ld4h(k0 + i + 4);        \
            for (int r = 0; r < (R); r++) {                                    \
                a0[r] = vfmaq_f32(a0[r], vld1q_f32(qp + r * (HD) + i), l0);    \
                a1[r] = vfmaq_f32(a1[r], vld1q_f32(qp + r * (HD) + i + 4), h0); \
            }                                                                  \
        }                                                                      \
        for (int r = 0; r < (R); r++) {                                        \
            float s = vaddvq_f32(vaddq_f32(a0[r], a1[r])) * scale;             \
            og[(size_t)r * os + j] = s;                                        \
            mxv[r] = vmax_f32(mxv[r], vdup_n_f32(s));                          \
        }                                                                      \
    } while (0)

#define PN_SC_ROWS(R, HD)                                                      \
    do {                                                                       \
        float32x2_t mxv[R];                                                    \
        float qp[(R) * (HD)];                                                  \
        for (int r = 0; r < (R); r++)                                          \
            memcpy(qp + r * (HD), qg + (size_t)r * qs, (HD) * sizeof(float));  \
        for (int r = 0; r < (R); r++) mxv[r] = vdup_n_f32(mx[g0 + r]);         \
        uint32_t j = j0;                                                       \
        for (; j + 2 <= j1; j += 2) PN_SC_TILE(R, HD);                         \
        if (j < j1) PN_SC_ONE(R, HD);                                          \
        for (int r = 0; r < (R); r++) mx[g0 + r] = vmaxv_f32(mxv[r]);          \
    } while (0)

#define PN_SC_RUN(HD)                                                          \
    do {                                                                       \
        uint32_t pc = PN_ATT_KB * 512u / (HD) < 4 ? 4 : PN_ATT_KB * 512u / (HD); \
        for (uint32_t j0 = 0; j0 < n; j0 += pc) {                              \
            uint32_t j1 = j0 + pc < n ? j0 + pc : n;                           \
            for (uint32_t g0 = 0; g0 < G; g0 += 4) {                           \
                const float *qg = q + (size_t)g0 * qs;                         \
                float *og = out + (size_t)g0 * os;                             \
                switch (G - g0 < 4 ? G - g0 : 4) {                             \
                case 4: PN_SC_ROWS(4, HD); break;                              \
                case 3: PN_SC_ROWS(3, HD); break;                              \
                case 2: PN_SC_ROWS(2, HD); break;                              \
                default: PN_SC_ROWS(1, HD); break;                             \
                }                                                              \
            }                                                                  \
        }                                                                      \
    } while (0)

void pn_k_attn_scores_n(float *out, uint32_t os, const float *q, uint32_t qs,
                        uint32_t G, const uint16_t *k, uint32_t ks,
                        uint32_t n, uint32_t hd, float scale, float *rowmax) {
    if (hd % 8 == 0 && G <= 16) {
        float mx[16];
        for (uint32_t g = 0; g < G; g++) mx[g] = rowmax[g];
        if (hd == 64) PN_SC_RUN(64);
        else          PN_SC_RUN(hd);
        for (uint32_t g = 0; g < G; g++) rowmax[g] = mx[g];
        return;
    }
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

/* accum_n: neon-dp's h3 order. A 16-lane slice of up to four rows' output
 * lives in registers for a run of positions, so it is loaded and stored
 * once per run instead of once per position (the per-position body re-loads
 * and re-stores the whole G x head_dim block for every position, against the
 * A72's one store pipe). Four positions' weights for a row come in one load
 * and go to the FMAs by lane. Every output element takes the same FMAs in the
 * same ascending position order as the per-position body, so it is
 * bit-identical; kcheck compares them. Runs of PN_ATT_KB of V rows keep the
 * rows the slices share in L1. One A72, the run above: 2.01 -> 3.95 GMAC/s
 * at G = 4, 2.26 -> 3.98 at G = 8 (CLIMB.md, P2). */

#define PN_AC_STEP(R, VJ, WL)                                                  \
    do {                                                                       \
        const uint16_t *vr = v + (size_t)(VJ) * vs + d;                        \
        float32x4_t t0 = pn_ld4h(vr), t1 = pn_ld4h(vr + 4);                    \
        float32x4_t t2 = pn_ld4h(vr + 8), t3 = pn_ld4h(vr + 12);               \
        for (int r = 0; r < (R); r++) {                                        \
            acc[r][0] = vfmaq_laneq_f32(acc[r][0], t0, wv[r], WL);             \
            acc[r][1] = vfmaq_laneq_f32(acc[r][1], t1, wv[r], WL);             \
            acc[r][2] = vfmaq_laneq_f32(acc[r][2], t2, wv[r], WL);             \
            acc[r][3] = vfmaq_laneq_f32(acc[r][3], t3, wv[r], WL);             \
        }                                                                      \
    } while (0)

#define PN_AC_ROWS(R)                                                          \
    do {                                                                       \
        uint32_t d = 0;                                                        \
        for (; d + 16 <= hd; d += 16) {                                        \
            float32x4_t acc[R][4];                                             \
            for (int r = 0; r < (R); r++)                                      \
                for (int c = 0; c < 4; c++)                                    \
                    acc[r][c] = vld1q_f32(og + (size_t)r * os + d + 4 * c);    \
            uint32_t j = j0;                                                   \
            for (; j + 4 <= j1; j += 4) {                                      \
                float32x4_t wv[R];                                             \
                for (int r = 0; r < (R); r++) wv[r] = vld1q_f32(wg + (size_t)r * ws + j); \
                PN_AC_STEP(R, j, 0);     PN_AC_STEP(R, j + 1, 1);              \
                PN_AC_STEP(R, j + 2, 2); PN_AC_STEP(R, j + 3, 3);              \
            }                                                                  \
            for (; j < j1; j++) {                                              \
                float32x4_t wv[R];                                             \
                for (int r = 0; r < (R); r++) wv[r] = vld1q_dup_f32(wg + (size_t)r * ws + j); \
                PN_AC_STEP(R, j, 0);                                           \
            }                                                                  \
            for (int r = 0; r < (R); r++)                                      \
                for (int c = 0; c < 4; c++)                                    \
                    vst1q_f32(og + (size_t)r * os + d + 4 * c, acc[r][c]);     \
        }                                                                      \
        if (d < hd) {            /* head_dim 72: the last eight lanes */       \
            float32x4_t acc[R][2];                                             \
            for (int r = 0; r < (R); r++)                                      \
                for (int c = 0; c < 2; c++)                                    \
                    acc[r][c] = vld1q_f32(og + (size_t)r * os + d + 4 * c);    \
            for (uint32_t j = j0; j < j1; j++) {                               \
                const uint16_t *vr = v + (size_t)j * vs + d;                   \
                float32x4_t t0 = pn_ld4h(vr), t1 = pn_ld4h(vr + 4);            \
                for (int r = 0; r < (R); r++) {                                \
                    float wj = wg[(size_t)r * ws + j];                         \
                    acc[r][0] = vfmaq_n_f32(acc[r][0], t0, wj);                \
                    acc[r][1] = vfmaq_n_f32(acc[r][1], t1, wj);                \
                }                                                              \
            }                                                                  \
            for (int r = 0; r < (R); r++)                                      \
                for (int c = 0; c < 2; c++)                                    \
                    vst1q_f32(og + (size_t)r * os + d + 4 * c, acc[r][c]);     \
        }                                                                      \
    } while (0)

void pn_k_attn_accum_n(float *o, uint32_t os, uint32_t G,
                       const float *w, uint32_t ws,
                       const uint16_t *v, uint32_t vs,
                       uint32_t n, uint32_t hd) {
    if (hd % 8 == 0) {
        uint32_t pc = PN_ATT_KB * 512u / hd < 4 ? 4 : PN_ATT_KB * 512u / hd;
        for (uint32_t j0 = 0; j0 < n; j0 += pc) {
            uint32_t j1 = j0 + pc < n ? j0 + pc : n;
            for (uint32_t g0 = 0; g0 < G; g0 += 4) {
                const float *wg = w + (size_t)g0 * ws;
                float *og = o + (size_t)g0 * os;
                switch (G - g0 < 4 ? G - g0 : 4) {
                case 4: PN_AC_ROWS(4); break;
                case 3: PN_AC_ROWS(3); break;
                case 2: PN_AC_ROWS(2); break;
                default: PN_AC_ROWS(1); break;
                }
            }
        }
        return;
    }
    for (uint32_t j = 0; j < n; j++) {
        float wr[16];    /* core caps the group at PN_MAX_GROUP = 16 */
        for (uint32_t g = 0; g < G; g++) wr[g] = w[(size_t)g * ws + j];
        pn_k_attn_accum(o, os, G, wr, v + (size_t)j * vs, hd);
    }
}


/* The image towers' attention block: this backend takes none whole, so core
 * composes it from the three kernels above and never calls the second
 * (backend/kernels.h). */
int pn_k_attn_bidir_hd(uint32_t hd) { (void)hd; return 0; }
void pn_k_attn_bidir(float *o, uint32_t os, const float *q, uint32_t qs, uint32_t R,
                     const float *k, const float *v, uint32_t kvs,
                     uint32_t n, uint32_t hd, float scale, float *sc) {
    (void)o; (void)os; (void)q; (void)qs; (void)R; (void)k; (void)v; (void)kvs;
    (void)n; (void)hd; (void)scale; (void)sc;
}

/* The softmax on pn_k_exp4, summed in float, as neon-dp has it. The scalar
 * expf with a double sum this replaces was a quarter of a SmolLM2-135M
 * prefill's attention once the scores and accumulate were tiled. */
void pn_k_softmax_row(float *x, uint32_t n, float mx) {
    float32x4_t vmx = vdupq_n_f32(mx), acc = vdupq_n_f32(0);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a = pn_k_exp4(vsubq_f32(vld1q_f32(x + i),     vmx));
        float32x4_t b = pn_k_exp4(vsubq_f32(vld1q_f32(x + i + 4), vmx));
        vst1q_f32(x + i,     a);
        vst1q_f32(x + i + 4, b);
        acc = vaddq_f32(acc, vaddq_f32(a, b));
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float32x4_t vinv = vdupq_n_f32(1.0f / sum);
    for (i = 0; i + 4 <= n; i += 4)
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    for (; i < n; i++) x[i] *= vgetq_lane_f32(vinv, 0);
}

/* -------------------------------------------------- the head's sketch --- */

/* Three of four on an A72, one more than the decode gemv takes, and all four
 * on an A53. This file's sketch dot has no SDOT and does about twice the
 * vector work per byte of neon-dp's. On a Pi 4B two A72 readers move
 * Qwen3.5-0.8B's 73.4 MB sketch at 3.2 GB/s, 76% of tests/membw, where three
 * reach 3.7 (88%); decode, A B B A, eight runs an arm: Qwen3.5-0.8B +2.5%,
 * Llama-3.2-1B +3.7%. The in-order A53 is further from its bus: on a Pi 3
 * its sketch pass reads at 1.3 / 1.9 / 2.1-2.2 GB/s with two, three and four
 * readers (membw: 2.60 / 2.39 / 2.24), so even a fourth core, past the bus's
 * best, still buys 1.3-4 ms a token. Decode through the head, four readers
 * against three, four runs an arm: LFM2.5-230M +2.3%, LFM2.5-350M +2.0%,
 * MiniCPM5-1B +1.3%, Granite 4.0-350m +1.2% (each arm's range clear of the
 * other's), Qwen3.5-0.8B +0.6% (overlapping). Both in backend/neon/CLIMB.md,
 * 2026-10-02. */
int pn_k_sketch_threads(int readers, int n_pool) {
    static int a53 = -1;
    if (a53 < 0) a53 = pn_cpu_is_a53();
    int v = a53 ? n_pool : readers + readers / 2;   /* two readers of four: three */
    if (v < 1) v = 1;
    return v > n_pool ? n_pool : v;
}

/* Not measured on this backend: every verify keeps the batched exact head.
 * The sketch pass is dearer per row here than on neon-dp (no SDOT, three
 * readers for 88% of the bus), so the line neon-dp draws does not carry;
 * tests/chunkbench's head line and tests/draftsim.py on a Pi 4 decide it. */
uint32_t pn_k_verify_by_row(void) { return 0; }


/* The first pass of the two-stage head (kernels.h has the layout, core/head.c
 * the reason). No SDOT on this ISA: a code is 0..3 and an activation is an
 * int8, so the four products of a group's four runs sum inside an int16
 * (4 * 3 * 127 = 1524) and one widening add per half folds them into the
 * int32 accumulator. Checked against ref by kcheck; not climbed on an A72 or
 * an A53. */
void pn_k_sketch(float *out, uint32_t r0, uint32_t r1, const void *sk,
                 uint32_t cols, const int8_t *a, const int8_t *a8,
                 float k2, float k8) {
    const size_t rb = pn_sk_row_bytes(cols);
    const uint32_t ng = cols / PN_SK_GROUP;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t a80 = vld1q_s8(a8), a81 = vld1q_s8(a8 + 16);
    int32x4_t sv = vdupq_n_s32(0);
    for (uint32_t k = 0; k < cols; k += 16)
        sv = vpadalq_s16(sv, vpaddlq_s8(vld1q_s8(a + k)));
    const int32_t asum3 = 3 * vaddvq_s32(sv);
    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t *q  = (const uint8_t *)sk + (size_t)r * rb;
        const int8_t  *w8 = (const int8_t *)q + cols / 4;
        float sc[2];
        memcpy(sc, w8 + PN_SK_WIDE, sizeof sc);
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0;
        for (uint32_t g = 0; g < ng; g++) {
            const uint8x16_t v = vld1q_u8(q + 16 * g);
            const int8_t *ag = a + PN_SK_GROUP * g;
            const int8x16_t c0 = vreinterpretq_s8_u8(vandq_u8(v, m3)),
                            c1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v, 2), m3)),
                            c2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v, 4), m3)),
                            c3 = vreinterpretq_s8_u8(vshrq_n_u8(v, 6));
            const int8x16_t x0 = vld1q_s8(ag),      x1 = vld1q_s8(ag + 16),
                            x2 = vld1q_s8(ag + 32), x3 = vld1q_s8(ag + 48);
            int16x8_t lo = vmull_s8(vget_low_s8(c0), vget_low_s8(x0));
            int16x8_t hi = vmull_high_s8(c0, x0);
            lo = vmlal_s8(lo, vget_low_s8(c1), vget_low_s8(x1));
            hi = vmlal_high_s8(hi, c1, x1);
            lo = vmlal_s8(lo, vget_low_s8(c2), vget_low_s8(x2));
            hi = vmlal_high_s8(hi, c2, x2);
            lo = vmlal_s8(lo, vget_low_s8(c3), vget_low_s8(x3));
            hi = vmlal_high_s8(hi, c3, x3);
            s0 = vpadalq_s16(s0, lo);
            s1 = vpadalq_s16(s1, hi);
        }
        const int8x16_t w0 = vld1q_s8(w8), w1 = vld1q_s8(w8 + 16);
        int32x4_t w = vpaddlq_s16(vmull_s8(vget_low_s8(w0), vget_low_s8(a80)));
        w = vpadalq_s16(w, vmull_high_s8(w0, a80));
        w = vpadalq_s16(w, vmull_s8(vget_low_s8(w1), vget_low_s8(a81)));
        w = vpadalq_s16(w, vmull_high_s8(w1, a81));
        int32_t i2 = vaddvq_s32(vaddq_s32(s0, s1));
        out[r] = k2 * sc[0] * (float)(2 * i2 - asum3)
               + k8 * sc[1] * (float)vaddvq_s32(w);
    }
}

/* ---------------------------------------------------------------- KDA --- */

#include "../kda.h"

void pn_k_kda_chunk(float *S, uint32_t dk, uint32_t dv, uint32_t T,
                    const float *q, const float *k, uint32_t qk_stride,
                    const float *v, uint32_t v_stride,
                    const float *decay, uint32_t decay_stride,
                    const float *beta, float qscale,
                    float *out, uint32_t out_stride, float *scratch) {
    pn_kda_chunk_c(S, dk, dv, T, q, k, qk_stride, v, v_stride, decay, decay_stride,
                   beta, qscale, out, out_stride, scratch);
}
