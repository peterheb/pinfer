/* What backend/avx2's two files share: the int8 gemm's entry points, one per
 * dot product (gemm_i8.c is compiled once for each), and two horizontal
 * sums whose order the bit-exact checks depend on. */
#ifndef PN_AVX2_H
#define PN_AVX2_H

#include <immintrin.h>
#include "kernels.h"

/* pn_k_gemm_i8 (panel 0) and pn_k_gemm_i8_panel (panel 1), as one function */
typedef void pn_avx2_gemm_fn(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                             const void *w, size_t row_bytes, uint32_t type,
                             uint32_t cols, const pn_act8 *a, void *scratch, int panel);

pn_avx2_gemm_fn pn_avx2_gemm_i8_maddubs;     /* VPMADDUBSW + VPMADDWD: any AVX2 */
pn_avx2_gemm_fn pn_avx2_gemm_i8_avxvnni;     /* VPDPBUSD, VEX */
pn_avx2_gemm_fn pn_avx2_gemm_i8_avx512vnni;  /* VPDPBUSD, EVEX at ymm width */
pn_avx2_gemm_fn pn_avx2_gemm_i8_amx;         /* the EVEX one, q8_0's prompt on TDPBSSD */

static inline float pn_hsum128(__m128 v) {
    __m128 s = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}
static inline float pn_hsum256(__m256 v) {
    return pn_hsum128(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
}

/* q6_k's unpack, which gemm_i8.c's dots and panel and kernels.c's
 * pn_k_dequant_row share; gemm_i8.c's q6_k section has the layout. One half
 * of a super-block, h = 0 or 1, with m4 = 0x0F and m30 = 0x30 in scope: */
#define PN_Q6K_LOAD(h)                                                         \
    const uint8_t *ql = blk + 64 * (h), *qh = blk + 128 + 32 * (h);            \
    __m256i a0 = _mm256_loadu_si256((const __m256i *)ql);                      \
    __m256i a1 = _mm256_loadu_si256((const __m256i *)(ql + 32));               \
    __m256i g0 = _mm256_loadu_si256((const __m256i *)qh)

/* one run: the nibble, already masked, with two bits of qh dropped in at
 * 4..5. AVX2 has no bit-select, so it is the AND and the OR. */
#define PN_Q6K_J(lo, hx) _mm256_or_si256((lo), _mm256_and_si256((hx), m30))

/* the four 32-weight blocks of one half, in k order, quants at 0..63 */
#define PN_Q6K_RUNS(V)                                                         \
    V[0] = PN_Q6K_J(_mm256_and_si256(a0, m4), _mm256_slli_epi16(g0, 4));       \
    V[1] = PN_Q6K_J(_mm256_and_si256(a1, m4), _mm256_slli_epi16(g0, 2));       \
    V[2] = PN_Q6K_J(_mm256_and_si256(_mm256_srli_epi16(a0, 4), m4), g0);       \
    V[3] = PN_Q6K_J(_mm256_and_si256(_mm256_srli_epi16(a1, 4), m4),            \
                    _mm256_srli_epi16(g0, 2))

#endif
