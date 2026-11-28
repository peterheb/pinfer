/* The reference backend: every kernel in plain scalar C.
 *
 * This is the definition of correct. It builds with any C11 compiler on any
 * POSIX host - x86-64, aarch64, riscv64, macOS, WSL - reads the same files and
 * answers the same questions as a tuned backend, about fifty times slower.
 * That is fine, because it is not the thing being measured: conversion bugs,
 * template bugs, RoPE conventions, tensor layouts and the sampler are all
 * machine independent, and the kernels are the part that has a numeric
 * reference to be checked against.
 *
 * The int8 path is written with integer arithmetic on purpose. Every other
 * backend has to produce the same per-block integer sums, and "the same" is
 * only a meaningful claim if there is one place that says what the integers
 * are. The float side that adds them up is fixed here too, fused multiply-adds
 * and all (pn_k_gemm_i8 below), and tests/kcheck holds every backend to it bit
 * for bit on every path, because a token's logits must not depend on whether
 * it came through a prefill chunk or a decode step.
 */
#include "pnf.h"
#include "kernels.h"

#include <string.h>
#include <float.h>
#include <math.h>

/* -------------------------------------------------------------- fp16 --- */

float    pn_k_f16_to_f32(uint16_t h) { return pn_f16_to_f32_portable(h); }
uint16_t pn_k_f32_to_f16(float f)    { return pn_f32_to_f16_portable(f); }

void pn_k_store_f16(uint16_t *dst, const float *src, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) dst[i] = pn_f32_to_f16_portable(src[i]);
}

void pn_k_load_f16(float *dst, const uint16_t *src, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) dst[i] = pn_f16_to_f32_portable(src[i]);
}

/* Nothing here masks nibbles inside the dot product, so the activations are
 * wanted in their natural order. */
int pn_k_act_deinterleave(uint32_t type, uint32_t T) { (void)type; (void)T; return 0; }

/* This backend keeps no panels, so it wants no scratch. */
size_t pn_k_scratch_bytes(uint32_t widest_cols) { (void)widest_cols; return 0; }

/* Memory policy is a property of a machine, and this backend has none: it is
 * the one that runs everywhere, so it makes no claim about how many readers
 * the DRAM wants. */
int pn_k_gemv_threads(int n_pool, uint32_t main_type) { (void)main_type; return n_pool; }

/* A static split, for the same reason: nothing measured here says the
 * readers are fed unequally. */
uint32_t pn_k_panel_rows(void) { return 1; }   /* one order on every path */

/* The chunk every backend had before any measured another. */
uint32_t pn_k_chunk(uint32_t widest) { (void)widest; return 64; }

/* The spin measured best on a Pi 5 (backend/neon-dp/kernels.c); this
 * backend makes no claim of its own. */
double pn_k_spin_ms(void) { return 1.0; }
int pn_k_batch_experts(void) { return 0; }

/* -------------------------------------------------- the head's sketch --- */

/* The definition of the sketch score (kernels.h has the layout): two integer
 * dots a row, one over 2-bit codes and one over the 32 wide columns. */
void pn_k_sketch(float *out, uint32_t r0, uint32_t r1, const void *sk,
                 uint32_t cols, const int8_t *a, const int8_t *a8,
                 float k2, float k8) {
    size_t rb = pn_sk_row_bytes(cols);
    int32_t asum = 0;
    for (uint32_t k = 0; k < cols; k++) asum += a[k];
    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t *q  = (const uint8_t *)sk + (size_t)r * rb;
        const int8_t  *w8 = (const int8_t *)q + cols / 4;
        float sc[2];
        memcpy(sc, w8 + PN_SK_WIDE, sizeof sc);
        int32_t s2 = 0, s8 = 0;
        for (uint32_t g = 0; g < cols / PN_SK_GROUP; g++)
            for (int m = 0; m < 4; m++)
                for (int i = 0; i < 16; i++)
                    s2 += ((q[16 * g + i] >> (2 * m)) & 3)
                          * a[PN_SK_GROUP * g + 16 * m + i];
        for (int j = 0; j < PN_SK_WIDE; j++) s8 += w8[j] * a8[j];
        out[r] = k2 * sc[0] * (float)(2 * s2 - 3 * asum)
               + k8 * sc[1] * (float)s8;
    }
}

/* No claim about any machine's memory system, as pn_k_gemv_threads makes none. */
int pn_k_sketch_threads(int readers, int n_pool) { (void)readers; return n_pool; }

/* No claim: every verify keeps the batched exact head. */
uint32_t pn_k_verify_by_row(void) { return 0; }

/* -------------------------------------------------- activation quant --- */

/* Symmetric int8, one scale per 32 values. The rounding is nearest with ties
 * away from zero, which is what the ARM vcvta instruction does, so a tuned
 * backend and this one agree on the integers rather than merely on the floats
 * they come out as.
 *
 * A scale that is not a normal float makes the block zeros (kernels.h).
 * Below FLT_MIN its reciprocal can overflow: with max|x| under about 2^-121,
 * 1/d was infinity, and x * (1/d) a NaN or an infinity cast to int32_t,
 * which C leaves undefined and which avx2 made -127 and NEON +127. A NaN or
 * an infinity in the block makes d and sum NaN, so that the products show
 * it: an activation gone NaN is a bug upstream, and a block of plain zeros
 * would hide it for the rest of the model. The maximum here carries a NaN
 * through as NEON's FMAX does. */
void pn_k_quantize_row_i8(const float *x, int8_t *q, float *d, float *sum,
                          uint32_t n, int deinterleave) {
    uint32_t nb = n / PN_QK;
    for (uint32_t b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * PN_QK;
        float amax = 0;
        for (int k = 0; k < PN_QK; k++) {
            float a = xb[k] < 0 ? -xb[k] : xb[k];
            if (a > amax || a != a) amax = a;
        }
        float dd = amax / 127.0f;
        int8_t *qb = q + (size_t)b * PN_QK;
        if (!(dd >= FLT_MIN && dd <= FLT_MAX)) {
            memset(qb, 0, PN_QK);
            d[b] = sum[b] = dd <= FLT_MAX ? 0.0f : NAN;
            continue;
        }
        float id = 1.0f / dd;
        int32_t qsum = 0;
        for (int k = 0; k < PN_QK; k++) {
            float v = xb[k] * id;
            int32_t r = (int32_t)(v + (v >= 0 ? 0.5f : -0.5f));
            if (r >  127) r =  127;
            if (r < -127) r = -127;
            /* [even lanes][odd lanes] is what a kernel that masks a packed
             * nibble byte straight into the dot product wants; this backend
             * never asks for it, but the layout is defined here. */
            qb[deinterleave ? ((k & 1) * 16 + (k >> 1)) : k] = (int8_t)r;
            qsum += r;
        }
        d[b] = dd;
        sum[b] = dd * (float)qsum;
    }
}

/* ---------------------------------------------------------- dequant --- */

void pn_k_dequant_row(float *out, const void *row, uint32_t type, uint32_t n) {
    switch (type) {
    case PN_F32:
        memcpy(out, row, (size_t)n * 4);
        return;
    case PN_Q8_0: {
        uint32_t nb = pn_nblocks(n);
        const uint16_t *d = row;
        const int8_t *q = (const int8_t *)row + pn_q8_qoff(n);
        for (uint32_t b = 0; b < nb; b++) {
            float dd = pn_f16_to_f32_portable(d[b]);
            for (uint32_t k = 0; k < PN_QK; k++)
                out[b * PN_QK + k] = (float)q[b * PN_QK + k] * dd;
        }
        return;
    }
    case PN_Q4_1: {
        uint32_t nb = pn_nblocks(n);
        const uint16_t *d = row, *m = d + nb;
        const uint8_t *q = (const uint8_t *)row + pn_q4_qoff(n);
        for (uint32_t b = 0; b < nb; b++) {
            float dd = pn_f16_to_f32_portable(d[b]), mm = pn_f16_to_f32_portable(m[b]);
            for (uint32_t k = 0; k < PN_QK; k++) {
                /* a byte holds weights 2i and 2i+1, low nibble first */
                uint8_t byte = q[b * (PN_QK / 2) + (k >> 1)];
                uint32_t nib = (k & 1) ? (byte >> 4) : (byte & 15);
                out[b * PN_QK + k] = (float)nib * dd + mm;
            }
        }
        return;
    }
    case PN_Q4_0: {
        uint32_t nb = pn_nblocks(n);
        const uint16_t *d = row;
        const uint8_t *q = (const uint8_t *)row + pn_q40_qoff(n);
        for (uint32_t b = 0; b < nb; b++) {
            float dd = pn_f16_to_f32_portable(d[b]);
            for (uint32_t k = 0; k < PN_QK; k++) {
                /* ggml's order: byte j holds weight j low and j+16 high */
                uint8_t byte = q[b * (PN_QK / 2) + (k & 15)];
                uint32_t nib = (k < 16) ? (byte & 15) : (byte >> 4);
                out[b * PN_QK + k] = ((float)nib - 8.0f) * dd;
            }
        }
        return;
    }
    case PN_Q4_K: {
        const unsigned char *b = row;
        for (uint32_t sb = 0; sb < pn_nsuper(n); sb++, b += PN_Q4K_BB) {
            float d  = pn_f16_to_f32_portable((uint16_t)(b[0] | (b[1] << 8)));
            float dm = pn_f16_to_f32_portable((uint16_t)(b[2] | (b[3] << 8)));
            for (int s = 0; s < 8; s++) {
                int sc, mn;
                pn_q4k_scale_min(b + 4, s, &sc, &mn);
                const unsigned char *q = b + 16 + 32 * (s / 2);
                for (int k = 0; k < PN_QK; k++) {
                    unsigned nib = (s & 1) ? (q[k] >> 4) : (q[k] & 15);
                    out[(size_t)sb * PN_QK_K + 32 * s + k] =
                        d * (float)sc * (float)nib - dm * (float)mn;
                }
            }
        }
        return;
    }
    case PN_Q6_K: {
        const unsigned char *b = row;
        for (uint32_t sb = 0; sb < pn_nsuper(n); sb++, b += PN_Q6K_BB) {
            float d = pn_f16_to_f32_portable((uint16_t)(b[208] | (b[209] << 8)));
            const signed char *sc = (const signed char *)(b + 192);
            for (int i = 0; i < PN_QK_K; i++)
                out[(size_t)sb * PN_QK_K + i] =
                    d * (float)sc[i / 16] * (float)pn_q6k_quant(b, i);
        }
        return;
    }
    default:
        memset(out, 0, (size_t)n * 4);
        return;
    }
}

/* ------------------------------------------------------------- gemm --- */

/*
 * Both operands are block-quantized with a per-32 scale, so one block of a
 * dot product is
 *      w[i] = wq[i]*wd + wm        x[i] = xq[i]*xd
 *      dot  = wd*xd*SUM(wq*xq) + wm*SUM(x)
 * where the first sum is integer and the second is the quantizer's stored
 * per-block sum of dequantized activations. q8_0 has no wm and drops the
 * second term.
 *
 * The integer sums are exact on every backend. What this function also fixes
 * is the float side, to the bit, because every backend has to reproduce it
 * (backend/kernels.h): a row is ONE accumulator, starting at +0, that takes
 * its blocks in ascending order, each block's terms in the order written
 * below, and every `acc = fmaf(a, b, acc)` is one rounding. The fusing is
 * spelt out rather than left to -ffp-contract, because left to the compiler
 * it was not one function: gcc 15's generic x86 tuning declines to fuse a
 * multiply into a loop-carried sum at some of these sites and not at others,
 * and a ref built without -mfma fuses none, so the same source rounded three
 * ways. fmaf is exact by definition, so this is the same float on every
 * machine; where the hardware has no FMA it is a libm call, which costs this
 * backend time and nothing else.
 *
 * Each type's block is the form the tuned prefill panels already had, so the
 * backend paths that had to change to match it were the decode and
 * short-chunk ones, which have arithmetic to spare, and not the panels, which
 * are bound by it:
 *
 *   q8_0   acc = fma(d*xd, S, acc)
 *   q4_1   acc = fma(d*xd, S, acc); acc = fma(m, xs, acc)
 *   q4_0   acc = fma(d*xd, S, acc), S = sum((q-8)*a): the -8 is integer
 *   q4_k   acc = fma((d*sc)*xd, S, acc); acc = fma(-(dmin*m), xs, acc)
 *   q6_k   per 32-block, its two 16-weight units a and b:
 *          p = (d*sc_a)*S_a; p = fma(d*sc_b, S_b, p); acc = fma(p, xd, acc)
 *
 * d*sc and dmin*m are exact in fp32 (an fp16 times a six- or eight-bit
 * integer), so it does not matter where a backend forms them.
 */
void pn_k_gemm_i8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                  const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                  const pn_act8 *a, void *scratch) {
    (void)scratch;
    const uint32_t nb = cols / PN_QK;

    /* q4_k: one super-block of 256 is eight sub-blocks of 32 with a 6-bit
     * scale and a 6-bit min each, so the per-block identity above holds with
     * wd = d*sc[s] and wm = -dmin*m[s]. The activation is in plain k order
     * (pn_k_act_deinterleave says so), which is also the order ggml stores
     * the nibbles in. */
    if (type == PN_Q4_K) {
        for (uint32_t r = r0; r < r1; r++) {
            const unsigned char *base =
                (const unsigned char *)w + (size_t)r * row_bytes;
            for (uint32_t t = 0; t < a->T; t++) {
                const int8_t *xq = a->q + (size_t)t * a->q_stride;
                const float  *xd = a->d + (size_t)t * a->b_stride;
                const float  *xs = a->s + (size_t)t * a->b_stride;
                float acc = 0;
                const unsigned char *b = base;
                for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++, b += PN_Q4K_BB) {
                    float d  = pn_f16_to_f32_portable((uint16_t)(b[0] | (b[1] << 8)));
                    float dm = pn_f16_to_f32_portable((uint16_t)(b[2] | (b[3] << 8)));
                    for (int s = 0; s < 8; s++) {
                        int sc, mn;
                        pn_q4k_scale_min(b + 4, s, &sc, &mn);
                        const unsigned char *q = b + 16 + 32 * (s / 2);
                        uint32_t blk = sb * 8 + (uint32_t)s;
                        const int8_t *xb = xq + (size_t)blk * PN_QK;
                        int32_t isum = 0;
                        for (int k = 0; k < PN_QK; k++) {
                            unsigned nib = (s & 1) ? (q[k] >> 4) : (q[k] & 15);
                            isum += (int32_t)nib * (int32_t)xb[k];
                        }
                        acc = fmaf((d * (float)sc) * xd[blk], (float)isum, acc);
                        acc = fmaf(-(dm * (float)mn), xs[blk], acc);
                    }
                }
                out[(size_t)t * out_stride + r] = acc;
            }
        }
        return;
    }

    /* q6_k: symmetric, so no per-block min term at all - but the scale is
     * per SIXTEEN weights where the activation's is per thirty-two, so the
     * integer sum is taken a half-block at a time, and the two halves of a
     * block meet the one activation scale they share together. */
    if (type == PN_Q6_K) {
        for (uint32_t r = r0; r < r1; r++) {
            const unsigned char *base =
                (const unsigned char *)w + (size_t)r * row_bytes;
            for (uint32_t t = 0; t < a->T; t++) {
                const int8_t *xq = a->q + (size_t)t * a->q_stride;
                const float  *xd = a->d + (size_t)t * a->b_stride;
                float acc = 0;
                const unsigned char *b = base;
                for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++, b += PN_Q6K_BB) {
                    float d = pn_f16_to_f32_portable((uint16_t)(b[208] | (b[209] << 8)));
                    const signed char *sc = (const signed char *)(b + 192);
                    const int8_t *xb = xq + (size_t)sb * PN_QK_K;
                    for (int blk = 0; blk < 8; blk++) {
                        int32_t s2[2] = { 0, 0 };
                        for (int h = 0; h < 2; h++)
                            for (int k = 0; k < 16; k++) {
                                int i = 32 * blk + 16 * h + k;
                                s2[h] += pn_q6k_quant(b, i) * (int32_t)xb[i];
                            }
                        float p = (d * (float)sc[2 * blk]) * (float)s2[0];
                        p = fmaf(d * (float)sc[2 * blk + 1], (float)s2[1], p);
                        acc = fmaf(p, xd[sb * 8 + (uint32_t)blk], acc);
                    }
                }
                out[(size_t)t * out_stride + r] = acc;
            }
        }
        return;
    }

    /* q4_0: the same per-block identity with wd = d, and the min of -8d
     * taken inside the integer: the block is d*xd*sum((q-8)*a), one product
     * where q4_1 has two. Its nibbles are ggml's - byte j is weights j and
     * j+16 of the block - and the activation is in plain k order, so the two
     * halves of a block index it directly. */
    if (type == PN_Q4_0) {
        for (uint32_t r = r0; r < r1; r++) {
            const char *row = (const char *)w + (size_t)r * row_bytes;
            const uint16_t *wd = (const uint16_t *)row;
            const uint8_t *wq = (const uint8_t *)row + pn_q40_qoff(cols);
            for (uint32_t t = 0; t < a->T; t++) {
                const int8_t *xq = a->q + (size_t)t * a->q_stride;
                const float  *xd = a->d + (size_t)t * a->b_stride;
                float acc = 0;
                for (uint32_t b = 0; b < nb; b++) {
                    const uint8_t *qb = wq + (size_t)b * (PN_QK / 2);
                    const int8_t *xb = xq + (size_t)b * PN_QK;
                    int32_t isum = 0;
                    for (int k = 0; k < PN_QK / 2; k++) {
                        isum += ((int32_t)(qb[k] & 15) - 8) * (int32_t)xb[k];
                        isum += ((int32_t)(qb[k] >> 4) - 8) * (int32_t)xb[k + 16];
                    }
                    acc = fmaf(pn_f16_to_f32_portable(wd[b]) * xd[b], (float)isum, acc);
                }
                out[(size_t)t * out_stride + r] = acc;
            }
        }
        return;
    }

    const int q4 = (type == PN_Q4_1);
    for (uint32_t r = r0; r < r1; r++) {
        const char *row = (const char *)w + (size_t)r * row_bytes;
        const uint16_t *wd = (const uint16_t *)row;
        const uint16_t *wm = q4 ? wd + nb : NULL;
        const uint8_t *wq = (const uint8_t *)row + (q4 ? pn_q4_qoff(cols)
                                                       : pn_q8_qoff(cols));
        for (uint32_t t = 0; t < a->T; t++) {
            const int8_t *xq = a->q + (size_t)t * a->q_stride;
            const float  *xd = a->d + (size_t)t * a->b_stride;
            const float  *xs = a->s + (size_t)t * a->b_stride;
            float acc = 0;
            for (uint32_t b = 0; b < nb; b++) {
                int32_t isum = 0;
                if (q4) {
                    const uint8_t *qb = wq + (size_t)b * (PN_QK / 2);
                    const int8_t *xb = xq + (size_t)b * PN_QK;
                    for (int k = 0; k < PN_QK / 2; k++) {
                        isum += (int32_t)(qb[k] & 15)  * (int32_t)xb[2 * k];
                        isum += (int32_t)(qb[k] >> 4)  * (int32_t)xb[2 * k + 1];
                    }
                } else {
                    const int8_t *qb = (const int8_t *)wq + (size_t)b * PN_QK;
                    const int8_t *xb = xq + (size_t)b * PN_QK;
                    for (int k = 0; k < PN_QK; k++)
                        isum += (int32_t)qb[k] * (int32_t)xb[k];
                }
                acc = fmaf(pn_f16_to_f32_portable(wd[b]) * xd[b], (float)isum, acc);
                if (q4) acc = fmaf(pn_f16_to_f32_portable(wm[b]), xs[b], acc);
            }
            out[(size_t)t * out_stride + r] = acc;
        }
    }
}

/* Every path above is in ref's order already, so the panel order is it. */
void pn_k_gemm_i8_panel(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                        const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                        const pn_act8 *a, void *scratch) {
    pn_k_gemm_i8(out, out_stride, r0, r1, w, row_bytes, type, cols, a, scratch);
}

/* The head's rows: nothing here is in flight to begin with, so one at a
 * time through the gemm above. */
void pn_k_gemv_rows(float *out, const int32_t *rows, uint32_t n,
                    const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                    const pn_act8 *a, void *scratch) {
    for (uint32_t i = 0; i < n; i++)
        pn_k_gemm_i8(out, 0, (uint32_t)rows[i], (uint32_t)rows[i] + 1, w, row_bytes,
                     type, cols, a, scratch);
}

/* One int8 dot here: the integers, multiplied and added in C. */
const char *pn_k_dot(int i) { return i <= 0 ? "scalar" : NULL; }

/* The f32 path: the few full-width matrices, and the PN_NO_I8 fallback that
 * the int8 path is measured against. The accumulator is double so that this
 * is the more accurate of the two and a disagreement can be read in one
 * direction. */
void pn_k_gemm_f32(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                   const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                   const float *x, uint32_t x_stride, uint32_t T, float *wrow) {
    for (uint32_t r = r0; r < r1; r++) {
        const void *row = (const char *)w + (size_t)r * row_bytes;
        const float *wf;
        if (type == PN_F32) wf = (const float *)row;
        else { pn_k_dequant_row(wrow, row, type, cols); wf = wrow; }
        for (uint32_t t = 0; t < T; t++) {
            const float *xt = x + (size_t)t * x_stride;
            double acc = 0;
            for (uint32_t k = 0; k < cols; k++) acc += (double)wf[k] * (double)xt[k];
            out[(size_t)t * out_stride + r] = (float)acc;
        }
    }
}

/* ------------------------------------------------------- short conv --- */

/* Tap order and carry exactly as backend/kernels.h describes them. */
/* The scalar SwiGLU: the platform's expf, one element at a time. Only
 * neon-dp has a measurement that says a vector exp is worth its ulp. */
void pn_k_swiglu(float *a, const float *b, uint32_t n) {
    for (uint32_t i = 0; i < n; i++)
        a[i] = a[i] * (1.0f / (1.0f + expf(-a[i]))) * b[i];
}

/* The scalar GeGLU, the definition: the platform's erff, one element at a
 * time, in the order backend/kernels.h gives. */
void pn_k_geglu(float *a, const float *b, uint32_t n) {
    for (uint32_t i = 0; i < n; i++)
        a[i] = 0.5f * a[i] * (1.0f + erff(a[i] * 0.70710678118654752f)) * b[i];
}

/* The scalar tanh GeGLU, the definition: the platform's tanhf, in the order
 * backend/kernels.h gives. */
void pn_k_geglu_tanh(float *a, const float *b, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        float x = a[i];
        a[i] = 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))) * b[i];
    }
}

void pn_k_softcap(float *x, uint32_t n, float cap) {
    for (uint32_t i = 0; i < n; i++) x[i] = cap * tanhf(x[i] / cap);
}

void pn_k_conv_silu(float *out, const float *x, uint32_t stride, uint32_t T,
                    const float *w, float *state, uint32_t C, uint32_t K,
                    uint32_t c0, uint32_t c1) {
    for (uint32_t ch = c0; ch < c1; ch++) {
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

/* The delta rule, written the way the definition reads. Two passes over S:
 * the first folds the decay into the k^T S read, the second folds the rank-1
 * update into the q^T S read. */
static void delta_step(float *S, uint32_t dk, uint32_t dv,
                       const float *q, const float *k, const float *v,
                       float decay, float beta, float qscale,
                       float *out, float *kv) {
    for (uint32_t d = 0; d < dv; d++) kv[d] = 0.0f;
    for (uint32_t i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv, ki = k[i];
        for (uint32_t d = 0; d < dv; d++) {
            row[d] *= decay;
            kv[d] += ki * row[d];
        }
    }
    for (uint32_t d = 0; d < dv; d++) kv[d] = (v[d] - kv[d]) * beta;
    for (uint32_t d = 0; d < dv; d++) out[d] = 0.0f;
    for (uint32_t i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv;
        float ki = k[i], qi = q[i] * qscale;
        for (uint32_t d = 0; d < dv; d++) {
            row[d] += ki * kv[d];
            out[d] += qi * row[d];
        }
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

void pn_k_attn_scores(float *out, const float *q, uint32_t qs, uint32_t G,
                      const uint16_t *k, uint32_t n) {
    for (uint32_t g = 0; g < G; g++) {
        const float *qg = q + (size_t)g * qs;
        float acc = 0;
        for (uint32_t i = 0; i < n; i++) acc += qg[i] * pn_f16_to_f32_portable(k[i]);
        out[g] = acc;
    }
}

void pn_k_attn_accum(float *o, uint32_t os, uint32_t G, const float *w,
                     const uint16_t *v, uint32_t n) {
    for (uint32_t g = 0; g < G; g++) {
        float *og = o + (size_t)g * os;
        float wg = w[g];
        for (uint32_t i = 0; i < n; i++) og[i] += wg * pn_f16_to_f32_portable(v[i]);
    }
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

/* No vector exponential here: the scalar loop the core used to run, sum in
 * double so that this backend and the reference agree exactly. */
void pn_k_softmax_row(float *x, uint32_t n, float mx) {
    double sum = 0;
    for (uint32_t i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float inv = (float)(1.0 / sum);
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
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
