/* The backend seam: every function that touches weight bytes or the fp16
 * KV cache. Exactly one backend/<name>/ is linked in.
 *
 * backend/ref/ implements all of these in plain C and is the definition of
 * correct. The int8 paths are integer arithmetic: every backend must produce
 * the same per-block integer sums, and tests/kcheck.c holds them to fp32
 * rounding of the final float (the summation order across blocks may differ).
 *
 * The heavy op is pn_k_gemm_i8: the caller has already quantised the
 * activations to int8 (one block scale per 32 values), split the weight rows
 * across threads, and handed each thread its own scratch. What the backend
 * does inside, panels, interleaves, prefetch, is its own business, which is
 * what lets a backend be one optimised file without leaking into core/.
 */
#ifndef PN_KERNELS_H
#define PN_KERNELS_H

#include <stdint.h>
#include <stddef.h>

/* int8 activations for T columns of a matmul, one row per column */
typedef struct {
    const int8_t *q;        /* [T][q_stride]  int8 values                    */
    const float  *d;        /* [T][b_stride]  per-block scale                */
    const float  *s;        /* [T][b_stride]  per-block sum of dequantised x */
    uint32_t q_stride, b_stride;
    uint32_t T;
} pn_act8;

/* Whether the gemm wants each activation block stored as [even lanes][odd
 * lanes] rather than in order. A packed q4_1 byte holds weights 2k and 2k+1,
 * so a decode kernel that masks nibbles straight into the dot product wants
 * the activations in that order too. The caller quantises once per matmul
 * and asks. */
int  pn_k_act_deinterleave(uint32_t type, uint32_t T);

/* Symmetric int8 quantisation of one row, per 32-value block:
 * q = round(x / d), d = max|x| / 127, sum = d * sum(q). n is a multiple of 32. */
void pn_k_quantize_row_i8(const float *x, int8_t *q, float *d, float *sum,
                          uint32_t n, int deinterleave);

/* Per-thread scratch the gemm may use, sized for the widest row. */
size_t pn_k_scratch_bytes(uint32_t widest_cols);

/* out[t][r] for r in [r0, r1) and every column t: quantised weight rows
 * against int8 activations. w points at row 0; type is PN_Q8_0 or PN_Q4_1. */
void pn_k_gemm_i8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                  const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                  const pn_act8 *a, void *scratch);

/* Same, in fp32: f32 rows, or any row dequantised through wrow. This is the
 * path for the few f32 matrices and for PN_NO_I8=1. */
void pn_k_gemm_f32(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                   const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                   const float *x, uint32_t x_stride, uint32_t T, float *wrow);

/* One stored row to fp32 (embedding lookups, norms). */
void pn_k_dequant_row(float *out, const void *row, uint32_t type, uint32_t n);

/* Attention against the fp16 cache. G query heads share one kv head, so the
 * cache row is converted once for all of them.
 *   scores: out[g] = dot(q + g*qs, k[0..n))          for g < G
 *   accum:  o[g*os ..] += w[g] * v[0..n)             for g < G */
void pn_k_attn_scores(float *out, const float *q, uint32_t qs, uint32_t G,
                      const uint16_t *k, uint32_t n);
void pn_k_attn_accum(float *o, uint32_t os, uint32_t G, const float *w,
                     const uint16_t *v, uint32_t n);

/* fp32 <-> fp16, bit-identical to the portable versions in pnf.h */
void     pn_k_store_f16(uint16_t *dst, const float *src, uint32_t n);
float    pn_k_f16_to_f32(uint16_t h);
uint16_t pn_k_f32_to_f16(float f);

/* How many of n_pool threads a memory-bound decode gemv should use. A Pi 5
 * saturates its DRAM with two readers and loses 8% with four. */
int pn_k_gemv_threads(int n_pool);

#endif /* PN_KERNELS_H */
