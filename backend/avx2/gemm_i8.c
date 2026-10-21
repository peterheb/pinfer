/* backend/avx2/gemm_i8.c — the int8 matmuls: decode's dots and the prefill
 * panel.
 *
 * This file is compiled up to three times. The plain object is built with
 * the backend's -mavx2 -mfma -mf16c and multiplies with VPMADDUBSW, drained
 * by VPMADDWD. The Makefile builds it again with -mavxvnni, and again with
 * -mavx512vnni -mavx512vl, and in those two VPDPBUSD does the pair's work in
 * one instruction: the VEX encoding (Alder Lake and later, the N95's
 * Gracemont, Zen 5) and the EVEX one at ymm width (Zen 4, Xeons since
 * Cascade Lake); that last object's prompt panel is also sixteen rows wide
 * at zmm (panel_gemm_z). Each object exports its gemm under its own name, and
 * kernels.c calls the one this CPU can run (pn_k_dot there). Nothing in a
 * VNNI object is reached except through that call, so its compiler is free
 * to use the extra instructions anywhere in it.
 *
 * The integer sums are exact on every path, so the objects give the same
 * float out to the bit, and tests/kcheck holds each to the plain one.
 */
#if !defined(__AVX2__) || !defined(__FMA__)
#error "backend avx2 needs x86-64 with AVX2 and FMA: build with -mavx2 -mfma -mf16c, or make BACKEND=ref"
#endif

#include <immintrin.h>
#include <string.h>

#include "pnf.h"
#include "kernels.h"
#include "avx2.h"

/* VPDPBUSD(acc, u8, s8): acc + four u8 x s8 products per int32 lane, with no
 * int16 stage and no saturation. Which encoding is the compiler's flag's. */
#if defined(__AVXVNNI__)
#define PN_DPBUSD(acc, u, s) _mm256_dpbusd_avx_epi32((acc), (u), (s))
#define PN_GEMM_I8 pn_avx2_gemm_i8_avxvnni
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define PN_DPBUSD(acc, u, s) _mm256_dpbusd_epi32((acc), (u), (s))
#define PN_GEMM_I8 pn_avx2_gemm_i8_avx512vnni
#else
#define PN_GEMM_I8 pn_avx2_gemm_i8_maddubs
#endif

/* The EVEX object also has zmm: its prompt panel is sixteen rows wide
 * (panel_gemm_z below). -mavx512vnni brings AVX512F with it. */
#if defined(PN_DPBUSD) && defined(__AVX512F__)
#define PN_ZMM 1
#endif

#define PN_PR 8   /* weight rows per prefill panel: one per accumulator lane */
#define PN_PRZ 16 /* the same at zmm, and the most rows the scratch holds */
#define PN_PC 4   /* columns run against a loaded panel block at once */
#define PN_PF 1024 /* bytes ahead of the decode weight stream to prefetch NTA */

/* ----------------------------------------------------- the four-block --- */
/*
 * One PREFETCHNTA a kilobyte ahead of the weight stream, and only that one.
 * Both ARM backends measured software prefetch *slower* at every distance, so
 * this is the one place where an x86 desktop disagrees with a Pi, and the
 * reason is visible in which hint wins: sixteen cores streaming 677 MB of
 * weights per token have no use for any of it a second time, so the line is
 * worth fetching early and not worth keeping. Decode on minicpm5-1b.pnf,
 * medians of five at -t 16:
 *
 *      none                 88.0    (85.8-89.6)
 *      1 KB ahead, T0       87.9    (86.7-88.8)   into all levels: nothing
 *      1 KB ahead, NTA      91.8    (91.4-92.9)   +4.3%
 *
 * 256 B, 512 B and 1.5 KB ahead with NTA all read 91-92 too, so the distance
 * is not delicate and the temporal hint is the whole effect. Prefill is
 * unmoved (869.8 against 867.7): its weights come out of L1 through the panel
 * and never touch this loop.
 *
 * Every 32 weights carry their own scale, so a kernel has to turn an int32
 * accumulator into one number once per block. On AVX2 that is a three-deep
 * VPHADDD tree, which is far too expensive per block — so four blocks run
 * against four independent accumulators and one tree folds all four at once,
 * landing block b..b+3's sums in the four lanes of an xmm where the four
 * fp16 scales are already waiting. One horizontal reduction per four blocks,
 * and the VPMADDUBSW chains have enough independent work to hide their
 * latency. Everything below is built on that group.
 */

/* the four vector sums of s0..s3, one per lane */
static inline __m128i pn_fold4(__m256i s0, __m256i s1, __m256i s2, __m256i s3) {
    __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
    return _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
}
/* four consecutive fp16 scales as one float vector */
static inline __m128 pn_ld4h(const uint16_t *p) {
    return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)p));
}
/* 32 u8 x 32 s8 -> eight int32 partials. With VNNI this is one
 * instruction and no int16 intermediate, which is what removes the
 * saturation constraint kernels.c's header describes; the plain object
 * never sees it. */
static inline __m256i pn_dot32(__m256i wu, __m256i as) {
#ifdef PN_DPBUSD
    return PN_DPBUSD(_mm256_setzero_si256(), wu, as);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(wu, as), _mm256_set1_epi16(1));
#endif
}

/* one q4_1 block: 16 packed bytes to 32 unsigned nibbles, evens in the low
 * half and odds in the high half — the order pn_k_act_deinterleave asks the
 * quantiser for, so no shuffle is needed on either operand */
static inline __m256i pn_nib32(const uint8_t *p) {
    const __m128i m = _mm_set1_epi8(0x0F);
    __m128i v = _mm_loadu_si128((const __m128i *)p);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m), _mm_and_si128(v, m));
}

/* q4_1 decode: unpack each block's nibbles straight into the multiply. With
 * one activation column there is nothing to amortise an unpack over, so the
 * row never leaves registers. */
static float dot_q4_i8(const void *row, uint32_t cols,
                       const int8_t *xq, const float *xd, const float *xs) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row, *wm = wd + nb;
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    __m128 acc = _mm_setzero_ps();
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const uint8_t *w4 = wq + (size_t)b * (PN_QK / 2);
        const int8_t *a4 = xq + (size_t)b * PN_QK;
        __builtin_prefetch(w4 + PN_PF, 0, 0);
        #define PN_NB(j) pn_dot32(pn_nib32(w4 + (j) * 16),                     \
                                  _mm256_loadu_si256((const __m256i *)(a4 + (j) * 32)))
        __m128i f = pn_fold4(PN_NB(0), PN_NB(1), PN_NB(2), PN_NB(3));
        #undef PN_NB
        acc = _mm_fmadd_ps(_mm_mul_ps(pn_ld4h(wd + b), _mm_loadu_ps(xd + b)),
                           _mm_cvtepi32_ps(f), acc);
        acc = _mm_fmadd_ps(pn_ld4h(wm + b), _mm_loadu_ps(xs + b), acc);
    }
    float r = pn_hsum128(acc);
    for (; b < nb; b++) {           /* nb is a multiple of 4 for every real
                                     * matrix; this is here for safety only */
        const uint8_t *w1 = wq + (size_t)b * (PN_QK / 2);
        const int8_t *a1 = xq + (size_t)b * PN_QK;
        int32_t isum = 0;
        for (int j = 0; j < PN_QK / 2; j++)
            isum += (int32_t)(w1[j] & 15) * a1[j] + (int32_t)(w1[j] >> 4) * a1[j + 16];
        /* two statements, as pn_dot_row has them: a prompt's leftover q4_1
         * row comes here at T = 1 and through pn_dot_row in a chunk */
        r += pn_k_f16_to_f32(wd[b]) * xd[b] * (float)isum;
        r += pn_k_f16_to_f32(wm[b]) * xs[b];
    }
    return r;
}

/* q8_0 decode: |w| is the unsigned operand and w's sign moves onto the
 * activation. Two VPSIGNB per block is the whole price of a signed weight. */
static float dot_q8_i8(const void *row, uint32_t cols,
                       const int8_t *xq, const float *xd) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row;
    const int8_t *wq = (const int8_t *)row + pn_q8_qoff(cols);
    __m128 acc = _mm_setzero_ps();
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const int8_t *w4 = wq + (size_t)b * PN_QK, *a4 = xq + (size_t)b * PN_QK;
        __builtin_prefetch(w4 + PN_PF, 0, 0);
        #define PN_SB(j)                                                       \
            pn_dot32(_mm256_sign_epi8(W##j, W##j), _mm256_sign_epi8(           \
                _mm256_loadu_si256((const __m256i *)(a4 + (j) * 32)), W##j))
        __m256i W0 = _mm256_loadu_si256((const __m256i *)(w4));
        __m256i W1 = _mm256_loadu_si256((const __m256i *)(w4 + 32));
        __m256i W2 = _mm256_loadu_si256((const __m256i *)(w4 + 64));
        __m256i W3 = _mm256_loadu_si256((const __m256i *)(w4 + 96));
        __m128i f = pn_fold4(PN_SB(0), PN_SB(1), PN_SB(2), PN_SB(3));
        #undef PN_SB
        acc = _mm_fmadd_ps(_mm_mul_ps(pn_ld4h(wd + b), _mm_loadu_ps(xd + b)),
                           _mm_cvtepi32_ps(f), acc);
    }
    float r = pn_hsum128(acc);
    for (; b < nb; b++) {           /* safety tail, as above */
        const int8_t *w1 = wq + (size_t)b * PN_QK, *a1 = xq + (size_t)b * PN_QK;
        int32_t isum = 0;
        for (int j = 0; j < PN_QK; j++) isum += (int32_t)w1[j] * a1[j];
        r += pn_k_f16_to_f32(wd[b]) * xd[b] * (float)isum;
    }
    return r;
}

/* ------------------------------------------------------------- q4_0 ----- */

/* q4_0 decode: q4_1's kernel with the min computed instead of loaded.
 *
 * ggml's nibble order is the one pn_nib32 already produces — byte j of a
 * block holds weight j in its low nibble and j+16 in its high, so the mask
 * gives k = 0..15 in the low half of the ymm and k = 16..31 in the high, and
 * that IS true k order. pn_k_act_deinterleave says no for this type, so the
 * activation is loaded straight.
 *
 * A q4_0 row is two ascending runs where q4_1 is three: the min is -8d and is
 * computed here rather than read, which drops one 64-bit load and one
 * VCVTPH2PS per four blocks and adds one VFNMADD. */
static float dot_q40_i8(const void *row, uint32_t cols,
                        const int8_t *xq, const float *xd, const float *xs) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row;
    const uint8_t *wq = (const uint8_t *)row + pn_q40_qoff(cols);
    const __m128 eight = _mm_set1_ps(8.0f);
    __m128 acc = _mm_setzero_ps();
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const uint8_t *w4 = wq + (size_t)b * (PN_QK / 2);
        const int8_t *a4 = xq + (size_t)b * PN_QK;
        __builtin_prefetch(w4 + PN_PF, 0, 0);
        #define PN_NB0(j) pn_dot32(pn_nib32(w4 + (j) * 16),                    \
                                   _mm256_loadu_si256((const __m256i *)(a4 + (j) * 32)))
        __m128i f = pn_fold4(PN_NB0(0), PN_NB0(1), PN_NB0(2), PN_NB0(3));
        #undef PN_NB0
        __m128 t = _mm_mul_ps(_mm_loadu_ps(xd + b), _mm_cvtepi32_ps(f));
        t = _mm_fnmadd_ps(eight, _mm_loadu_ps(xs + b), t);
        acc = _mm_fmadd_ps(pn_ld4h(wd + b), t, acc);
    }
    float r = pn_hsum128(acc);
    for (; b < nb; b++) {           /* nb is a multiple of 4 for every real
                                     * matrix; this is here for safety only */
        const uint8_t *w1 = wq + (size_t)b * (PN_QK / 2);
        const int8_t *a1 = xq + (size_t)b * PN_QK;
        int32_t isum = 0;
        for (int j = 0; j < PN_QK / 2; j++)
            isum += (int32_t)(w1[j] & 15) * a1[j] + (int32_t)(w1[j] >> 4) * a1[j + 16];
        float d = pn_k_f16_to_f32(wd[b]);
        r += d * (xd[b] * (float)isum - 8.0f * xs[b]);
    }
    return r;
}

/* ------------------------------------------------------------- q4_k ----- */
/*
 * ggml's block_q4_K copied whole: fp16 d, fp16 dmin, twelve bytes holding
 * eight 6-bit scales and eight 6-bit mins, then 128 packed nibbles. Group g
 * of 32 bytes is sub-block 2g in its low nibbles and 2g+1 in its high, both
 * in true k order — so the body is four 32-byte loads and eight pn_dot32s
 * into eight accumulators, one per sub-block, and the q4_1 identity holds per
 * sub-block with wd = d*sc[s] and wm = -dmin*m[s]. 15*127*2 = 3810, nowhere
 * near VPMADDUBSW's 32767.
 *
 * Two pn_fold4s put the eight sub-block sums in the eight lanes of one ymm,
 * which is where the eight scales are waiting, so the whole super-block has
 * ONE 8-wide float epilogue: four VMULPS, one VFMADD and one VFNMADD against
 * 256 weights.
 */

/* The sixteen 6-bit fields out of the 16-byte header, lanes 0..7 the scales
 * and 8..15 the mins. It is core/pnf.h's pn_q4k_scale_min for all sixteen at
 * once, and tests/kcheck holds it to that function on real rows:
 *
 *   ta = PSHUFB(hdr, [4 5 6 7 | 12 13 14 15 | 8 9 10 11 | 12 13 14 15])
 *   ta = PBLENDVB(ta & [3F x4 | 0F x4 | 3F x4 | 0F x4], ta >> 4, lanes 12..15)
 *   tb = PSHUFB(hdr, [-- x4 | 4 5 6 7 | -- x4 | 8 9 10 11]) & C0  (-- -> 0)
 *   t  = ta | (tb >> 2)                     the two high bits, landed at 4..5
 *
 * The blend stands in for NEON's variable USHL: AVX2 has no per-byte shift
 * amount, and one VPBLENDVB is cheaper than building one. */
static inline __m128i pn_q4k_scales(__m128i hdr) {
    const __m128i ia = _mm_setr_epi8(4, 5, 6, 7, 12, 13, 14, 15,
                                     8, 9, 10, 11, 12, 13, 14, 15);
    const __m128i ib = _mm_setr_epi8(-1, -1, -1, -1, 4, 5, 6, 7,
                                     -1, -1, -1, -1, 8, 9, 10, 11);
    const __m128i mk = _mm_setr_epi8(0x3F, 0x3F, 0x3F, 0x3F, 0x0F, 0x0F, 0x0F, 0x0F,
                                     0x3F, 0x3F, 0x3F, 0x3F, 0x0F, 0x0F, 0x0F, 0x0F);
    const __m128i up = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0,
                                     0, 0, 0, 0, -128, -128, -128, -128);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m128i ta = _mm_shuffle_epi8(hdr, ia);
    ta = _mm_blendv_epi8(_mm_and_si128(ta, mk),
                         _mm_and_si128(_mm_srli_epi16(ta, 4), m4), up);
    __m128i tb = _mm_and_si128(_mm_shuffle_epi8(hdr, ib), _mm_set1_epi8((char)0xC0));
    return _mm_or_si128(ta, _mm_srli_epi16(tb, 2));
}

static float dot_q4k_i8(const void *row, uint32_t cols,
                        const int8_t *xq, const float *xd, const float *xs) {
    const unsigned char *blk = (const unsigned char *)row;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        __builtin_prefetch(blk + PN_PF, 0, 0);
        __m128i hdr = _mm_loadu_si128((const __m128i *)blk);
        const unsigned char *q = blk + 16;
        __m256i s[8];
        for (int g = 0; g < 4; g++) {
            __m256i p = _mm256_loadu_si256((const __m256i *)(q + 32 * g));
            const int8_t *ap = xq + 64 * g;
            s[2 * g]     = pn_dot32(_mm256_and_si256(p, m4),
                                    _mm256_loadu_si256((const __m256i *)ap));
            s[2 * g + 1] = pn_dot32(_mm256_and_si256(_mm256_srli_epi16(p, 4), m4),
                                    _mm256_loadu_si256((const __m256i *)(ap + 32)));
        }
        __m256i S = _mm256_set_m128i(pn_fold4(s[4], s[5], s[6], s[7]),
                                     pn_fold4(s[0], s[1], s[2], s[3]));
        __m128i t = pn_q4k_scales(hdr);
        __m256 sc = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(t));
        __m256 mn = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(t, 8)));
        __m256 d  = _mm256_set1_ps(pn_k_f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8))));
        __m256 dm = _mm256_set1_ps(pn_k_f16_to_f32((uint16_t)(blk[2] | (blk[3] << 8))));
        acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(d, sc), _mm256_loadu_ps(xd)),
                              _mm256_cvtepi32_ps(S), acc);
        acc = _mm256_fnmadd_ps(_mm256_mul_ps(dm, mn), _mm256_loadu_ps(xs), acc);
        blk += PN_Q4K_BB; xq += PN_QK_K; xd += 8; xs += 8;
    }
    return pn_hsum256(acc);
}

/* ------------------------------------------------------------- q6_k ----- */
/*
 * ggml's block_q6_K: ql[128], qh[64], int8 scales[16], fp16 d = 210 bytes per
 * 256 weights, value(i) = d * scales[i/16] * (q6(i) - 32). Per 128-weight
 * half, l in 0..31 — llama.cpp's own loop:
 *
 *   y[l+ 0] = (ql[l   ]&0xF) | ((qh[l]<<4)&0x30) - 32    scale is+0
 *   y[l+32] = (ql[l+32]&0xF) | ((qh[l]<<2)&0x30) - 32    scale is+2
 *   y[l+64] = (ql[l   ]>>4 ) | ((qh[l]   )&0x30) - 32    scale is+4
 *   y[l+96] = (ql[l+32]>>4 ) | ((qh[l]>>2)&0x30) - 32    scale is+6
 *
 * so a 256-bit vector is one whole 32-weight block and the four of a half are
 * the four lines above. **The -32 stays off the weights on this ISA and that
 * is not a close call**: VPMADDUBSW needs one unsigned operand, the raw six
 * bits are 0..63 and 63*127*2 = 16002 fits, but q-32 is signed and would
 * force q8_0's VPSIGNB pair — two more ops per 32 weights, and in the panel
 * only one of the two hoists out of the column loop. The identity
 * sum((q-32)a) = sum(q*a) - 32*sum(a) costs one int32 per sixteen
 * activations, computed once per matmul, and is exact.
 *
 * The scale is per SIXTEEN weights where the activation's is per thirty-two,
 * so a 32-byte dot has to keep its two halves apart. VPMADDWD leaves bytes
 * 0..15 in int32 lanes 0..3 and 16..31 in lanes 4..7 — the two 128-bit halves
 * — so three VPHADDDs over four blocks land the eight 16-weight sums of a
 * half in one ymm, low lanes the even runs and high lanes the odd ones. The
 * scales and the activation scales are built in that same de-interleaved
 * order, so nothing is shuffled back.
 */
/* PN_Q6K_LOAD and PN_Q6K_RUNS, the unpack of one half, are in avx2.h:
 * kernels.c's pn_k_dequant_row unpacks the same way. */

/* the sixteen int8 scales times d, de-interleaved into the order the VPHADDD
 * tree produces: [0 2 4 6 1 3 5 7] of each half. */
static inline void q6k_scales(const unsigned char *blk, __m256 *sc) {
    const __m128i iz = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7,
                                     8, 10, 12, 14, 9, 11, 13, 15);
    __m256 d = _mm256_set1_ps(pn_k_f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8))));
    __m128i s8 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(blk + 192)), iz);
    sc[0] = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)));
    sc[1] = _mm256_mul_ps(d, _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_srli_si128(s8, 8))));
}

/* -32 times the sum of every sixteen activations, once per matmul. PSADBW
 * against a zeroed vector sums eight unsigned bytes at a time, so flipping
 * the sign bit turns an int8 run into a uint8 one and 8*128 comes back off
 * each half. Exact: both sides are integers and the largest magnitude a run
 * can reach is 32*16*127 = 65024. */
static void q6k_act_bias(int32_t *b, const int8_t *xq, uint32_t cols) {
    const __m128i sgn = _mm_set1_epi8((char)0x80), z = _mm_setzero_si128();
    for (uint32_t u = 0; u < cols / 16; u++) {
        __m128i s = _mm_sad_epu8(_mm_xor_si128(
            _mm_loadu_si128((const __m128i *)(xq + (size_t)u * 16)), sgn), z);
        b[u] = -32 * (_mm_cvtsi128_si32(s) + _mm_extract_epi32(s, 2) - 2048);
    }
}

#ifdef PN_DPBUSD
/* -128 times the sum of every 32 activations, for q8_0's offset weights on
 * VNNI (panel_gemm). The same PSADBW, on a whole block; the largest
 * magnitude is 128*32*128 = 524288. */
static void q8_act_bias(int32_t *b, const int8_t *xq, uint32_t cols) {
    const __m256i sgn = _mm256_set1_epi8((char)0x80), z = _mm256_setzero_si256();
    for (uint32_t k = 0; k < cols / PN_QK; k++) {
        __m256i s = _mm256_sad_epu8(_mm256_xor_si256(
            _mm256_loadu_si256((const __m256i *)(xq + (size_t)k * PN_QK)), sgn), z);
        __m128i h = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        b[k] = -128 * (_mm_cvtsi128_si32(h) + _mm_extract_epi32(h, 2) - 4096);
    }
}
#endif

/* the eight 16-weight sums of one half, low lanes the even runs */
#define PN_Q6K_TREE(r0, r1, r2, r3)                                            \
    _mm256_hadd_epi32(_mm256_hadd_epi32((r0), (r1)),                           \
                      _mm256_hadd_epi32((r2), (r3)))

/* q6_k decode: unpack each block straight into its multiply. */
static float dot_q6k_i8(const void *row, uint32_t cols, const int32_t *ab,
                        const int8_t *xq, const float *xd) {
    const unsigned char *blk = (const unsigned char *)row;
    const __m256i m4 = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30);
    const __m256i iz = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        __builtin_prefetch(blk + PN_PF, 0, 0);
        __m256 sc[2];
        q6k_scales(blk, sc);
        for (int h = 0; h < 2; h++) {
            const int8_t *ap = xq + 128 * h;
            __m256i V[4];
            { PN_Q6K_LOAD(h); PN_Q6K_RUNS(V); }
            #define PN_Q6B(j) pn_dot32(V[j],                                   \
                _mm256_loadu_si256((const __m256i *)(ap + (j) * 32)))
            __m256i S = PN_Q6K_TREE(PN_Q6B(0), PN_Q6B(1), PN_Q6B(2), PN_Q6B(3));
            #undef PN_Q6B
            S = _mm256_add_epi32(S, _mm256_permutevar8x32_epi32(
                    _mm256_loadu_si256((const __m256i *)(ab + 8 * h)), iz));
            acc = _mm256_fmadd_ps(
                _mm256_mul_ps(sc[h], _mm256_broadcast_ps((const __m128 *)(xd + 4 * h))),
                _mm256_cvtepi32_ps(S), acc);
        }
        blk += PN_Q6K_BB; xq += PN_QK_K; xd += 8; ab += 16;
    }
    return pn_hsum256(acc);
}

/* q4_1 to unsigned bytes in true k order, once per row, so a chunk's worth of
 * columns reuses the unpack instead of re-masking per column. Used for the
 * rows left over after the panels below. */
static void unpack_q4_row(uint8_t *dst, const void *row, uint32_t cols) {
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    const __m128i m = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < cols / PN_QK; b++) {
        __m128i p = _mm_loadu_si128((const __m128i *)(wq + (size_t)b * (PN_QK / 2)));
        __m128i lo = _mm_and_si128(p, m), hi = _mm_and_si128(_mm_srli_epi16(p, 4), m);
        _mm_storeu_si128((__m128i *)(dst + (size_t)b * PN_QK), _mm_unpacklo_epi8(lo, hi));
        _mm_storeu_si128((__m128i *)(dst + (size_t)b * PN_QK + 16), _mm_unpackhi_epi8(lo, hi));
    }
}

/* One row against one activation column, both already in true k order. q4
 * selects the unsigned-nibble form from the signed q8_0 one at compile time
 * at every call site, so the sign ops and the min term fold away. */
static inline float pn_dot_row(const uint8_t *w8, const uint16_t *wd, const uint16_t *wm,
                               int q4, uint32_t nb, const int8_t *a,
                               const float *xd, const float *xs) {
    __m128 acc = _mm_setzero_ps();
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const uint8_t *w4 = w8 + (size_t)b * PN_QK;
        const int8_t *a4 = a + (size_t)b * PN_QK;
        __m256i s[4];
        for (int j = 0; j < 4; j++) {
            __m256i W = _mm256_loadu_si256((const __m256i *)(w4 + j * 32));
            __m256i A = _mm256_loadu_si256((const __m256i *)(a4 + j * 32));
            s[j] = q4 ? pn_dot32(W, A)
                      : pn_dot32(_mm256_sign_epi8(W, W), _mm256_sign_epi8(A, W));
        }
        acc = _mm_fmadd_ps(_mm_mul_ps(pn_ld4h(wd + b), _mm_loadu_ps(xd + b)),
                           _mm_cvtepi32_ps(pn_fold4(s[0], s[1], s[2], s[3])), acc);
        if (q4) acc = _mm_fmadd_ps(pn_ld4h(wm + b), _mm_loadu_ps(xs + b), acc);
    }
    float r = pn_hsum128(acc);
    for (; b < nb; b++) {           /* safety tail, as above */
        const uint8_t *w1 = w8 + (size_t)b * PN_QK;
        const int8_t *a1 = a + (size_t)b * PN_QK;
        int32_t isum = 0;
        for (int j = 0; j < PN_QK; j++)
            isum += (q4 ? (int32_t)w1[j] : (int32_t)(int8_t)w1[j]) * a1[j];
        r += pn_k_f16_to_f32(wd[b]) * xd[b] * (float)isum;
        if (q4) r += pn_k_f16_to_f32(wm[b]) * xs[b];
    }
    return r;
}

/* ------------------------------------------------- prefill panel GEMM --- */
/*
 * Decode reads each weight once, so it lives or dies by memory bandwidth. A
 * prompt chunk is the opposite: the same row feeds every column of the chunk,
 * every byte comes out of L1, and the cost is how many instructions each
 * multiply-accumulate takes.
 *
 * VPMADDWD reduces four adjacent bytes into one int32 lane. So if eight
 * weight *rows* are interleaved four bytes at a time, one 32-byte load holds
 * k..k+3 of all eight rows, the activation operand is one VPBROADCASTD of the
 * same four activation bytes, and lane r of the result is row r's partial sum
 * — no horizontal reduction anywhere, and the eight rows share one broadcast.
 * That is the same shape as neon-dp's by-element SDOT panel, reached through
 * the pairwise reduction instead of a lane index.
 *
 * It matters more than it looks. The first version of this file kept four
 * rows in the four lanes of a VPHADDD tree, one tree per block per column;
 * replacing that tree with three plain adds (wrong answers, timing only) was
 * worth 24% of prefill, which is what the tree cost. The layout below removes
 * it outright: prefill 863.3 -> 1058.7 tok/s on minicpm5-1b and 2035.6 ->
 * 2486.0 on lfm2.5-350m, paired runs, medians of four (CLIMB.md H6).
 */

/* pq gets [group of 4 k][8 rows][4 bytes], so a 32-weight block is eight
 * consecutive groups and q6_k's 16-weight unit is four — one layout, two
 * units. pd/pm get the eight rows' scales side by side so one load fills the
 * accumulator. Nibbles are unpacked to unsigned bytes here, once per chunk
 * instead of once per column. The scatter of the four-byte groups is left to
 * the compiler: a hand-written 8x8 dword transpose out of 24 AVX2 shuffles
 * measured identical (1141.0 against 1136.0 tok/s of prefill, CLIMB.md H8),
 * so packing is not where the time is.
 *
 * **The scales are fp32 here, not fp16.** q4_k's effective scale is d*sc[s]
 * and its min -dmin*m[s]; q4_0's min is -8d and is not stored at all. Neither
 * is an fp16 quantity, so widening at pack time is what lets all five types
 * share one panel. It also moves the conversion off the inner loop: two
 * VCVTPH2PS per block per four-column group become one per block per row, and
 * for a 64-column chunk that is 32 converts a block down to 8. fp16 to fp32
 * is exact, so q8_0's and q4_1's prefill logits do not move. */
#define PN_PACK_SLOT(g0) (pq + (size_t)(g0) * (pr * 4) + (size_t)r * 4)

/* one 32-weight block's unsigned bytes into the panel's eight groups */
static inline void pack_blk(uint8_t *pq, uint32_t pr, uint32_t r, uint32_t b,
                            const uint8_t *blk) {
    uint8_t *o = PN_PACK_SLOT(b * (PN_QK / 4));
    for (int g = 0; g < PN_QK / 4; g++)
        memcpy(o + (size_t)g * (pr * 4), blk + g * 4, 4);
}

static void pack_row_q8(uint8_t *pq, float *pd, const char *row,
                        uint32_t cols, uint32_t r, uint32_t pr) {
    const uint16_t *wd = (const uint16_t *)row;
    const uint8_t *wq = (const uint8_t *)row + pn_q8_qoff(cols);
    for (uint32_t b = 0; b < cols / PN_QK; b++) {
        pd[b * pr + r] = pn_k_f16_to_f32(wd[b]);
#ifdef PN_DPBUSD
        uint8_t u[PN_QK];                     /* w + 128, panel_gemm's offset */
        for (int k = 0; k < PN_QK; k++) u[k] = wq[(size_t)b * PN_QK + k] ^ 0x80;
        pack_blk(pq, pr, r, b, u);
#else
        pack_blk(pq, pr, r, b, wq + (size_t)b * PN_QK);
#endif
    }
}

/* a packed q4_1 byte holds weights 2k and 2k+1, so the unpack interleaves */
static void pack_row_q41(uint8_t *pq, float *pd, float *pm, const char *row,
                         uint32_t cols, uint32_t r, uint32_t pr, int deint) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = (const uint16_t *)row;
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    const __m128i lom = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < nb; b++) {
        uint8_t blk[PN_QK];
        pd[b * pr + r] = pn_k_f16_to_f32(wd[b]);
        pm[b * pr + r] = pn_k_f16_to_f32(wd[nb + b]);
        __m128i p = _mm_loadu_si128((const __m128i *)(wq + (size_t)b * (PN_QK / 2)));
        __m128i lo = _mm_and_si128(p, lom);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), lom);
        if (deint) {   /* activations [evens][odds]: the halves as they come */
            _mm_storeu_si128((__m128i *)blk, lo);
            _mm_storeu_si128((__m128i *)(blk + 16), hi);
        } else {
            _mm_storeu_si128((__m128i *)blk, _mm_unpacklo_epi8(lo, hi));
            _mm_storeu_si128((__m128i *)(blk + 16), _mm_unpackhi_epi8(lo, hi));
        }
        pack_blk(pq, pr, r, b, blk);
    }
}

/* q4_0: ggml's nibbles are already k order, so the two masked halves ARE
 * k = 0..15 and 16..31 and there is no interleave; the min is -8d, computed
 * once per block per panel rather than read per block. */
static void pack_row_q40(uint8_t *pq, float *pd, float *pm, const char *row,
                         uint32_t cols, uint32_t r, uint32_t pr) {
    const uint16_t *wd = (const uint16_t *)row;
    const uint8_t *wq = (const uint8_t *)row + pn_q40_qoff(cols);
    const __m128i lom = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < cols / PN_QK; b++) {
        uint8_t blk[PN_QK];
        float d = pn_k_f16_to_f32(wd[b]);
        pd[b * pr + r] = d;
        pm[b * pr + r] = -8.0f * d;
        __m128i p = _mm_loadu_si128((const __m128i *)(wq + (size_t)b * (PN_QK / 2)));
        _mm_storeu_si128((__m128i *)blk, _mm_and_si128(p, lom));
        _mm_storeu_si128((__m128i *)(blk + 16),
                         _mm_and_si128(_mm_srli_epi16(p, 4), lom));
        pack_blk(pq, pr, r, b, blk);
    }
}

/* q4_k: the low nibbles of a 32-byte group are sub-block 2j and the high ones
 * 2j+1, both already in k order. The header goes through core/pnf.h's scalar
 * pn_q4k_scale_min rather than the decode dot's shuffle: this runs once per
 * row per chunk where the dot runs once per row per column, and the eight
 * results are wanted as eight separate floats rather than one vector. */
static void pack_row_q4k(uint8_t *pq, float *pd, float *pm, const char *row,
                         uint32_t cols, uint32_t r, uint32_t pr) {
    const unsigned char *bp = (const unsigned char *)row;
    const __m128i lom = _mm_set1_epi8(0x0F);
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++, bp += PN_Q4K_BB) {
        float d  = pn_k_f16_to_f32((uint16_t)(bp[0] | (bp[1] << 8)));
        float dm = pn_k_f16_to_f32((uint16_t)(bp[2] | (bp[3] << 8)));
        for (int s = 0; s < 8; s++) {
            uint8_t blk[PN_QK];
            int sv, mv;
            pn_q4k_scale_min(bp + 4, s, &sv, &mv);
            uint32_t b = sb * 8 + (uint32_t)s;
            pd[b * pr + r] = d * (float)sv;
            pm[b * pr + r] = -dm * (float)mv;   /* the panel adds m*xs */
            const unsigned char *q = bp + 16 + 32 * (s / 2);
            __m128i p0 = _mm_loadu_si128((const __m128i *)q);
            __m128i p1 = _mm_loadu_si128((const __m128i *)(q + 16));
            if (s & 1) {
                p0 = _mm_and_si128(_mm_srli_epi16(p0, 4), lom);
                p1 = _mm_and_si128(_mm_srli_epi16(p1, 4), lom);
            } else {
                p0 = _mm_and_si128(p0, lom);
                p1 = _mm_and_si128(p1, lom);
            }
            _mm_storeu_si128((__m128i *)blk, p0);
            _mm_storeu_si128((__m128i *)(blk + 16), p1);
            pack_blk(pq, pr, r, b, blk);
        }
    }
}

/* q6_k: the quants at 0..63, unsigned, and one scale per SIXTEEN weights, so
 * the unit is four groups rather than eight and pd is twice as long. The -32
 * is not here — it is on the activation side; see dot_q6k_i8. */
static void pack_row_q6k(uint8_t *pq, float *pd, const char *row,
                         uint32_t cols, uint32_t r, uint32_t pr) {
    const unsigned char *blk = (const unsigned char *)row;
    const __m256i m4 = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30);
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++, blk += PN_Q6K_BB) {
        float d = pn_k_f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8)));
        const signed char *s8 = (const signed char *)(blk + 192);
        for (int u = 0; u < 16; u++)
            pd[(size_t)(sb * 16 + (uint32_t)u) * pr + r] = d * (float)s8[u];
        for (int h = 0; h < 2; h++) {
            __m256i V[4];
            { PN_Q6K_LOAD(h); PN_Q6K_RUNS(V); }
            for (int j = 0; j < 4; j++) {
                uint8_t bk[PN_QK];
                _mm256_storeu_si256((__m256i *)bk, V[j]);
                pack_blk(pq, pr, r, sb * 8 + (uint32_t)(4 * h + j), bk);
            }
        }
    }
}

/* `pr` rows, eight for a ymm panel and sixteen for a zmm one; a constant at
 * every call, so each object keeps only the counts it uses. */
static inline void pack_panel(uint8_t *pq, float *pd, float *pm, const char *base,
                              size_t row_bytes, uint32_t type, uint32_t cols, int deint,
                              uint32_t pr) {
    for (uint32_t r = 0; r < pr; r++) {
        const char *row = base + (size_t)r * row_bytes;
        switch (type) {
        case PN_Q4_1: pack_row_q41(pq, pd, pm, row, cols, r, pr, deint); break;
        case PN_Q4_0: pack_row_q40(pq, pd, pm, row, cols, r, pr); break;
        case PN_Q4_K: pack_row_q4k(pq, pd, pm, row, cols, r, pr); break;
        case PN_Q6_K: pack_row_q6k(pq, pd, row, cols, r, pr);     break;
        default:      pack_row_q8(pq, pd, row, cols, r, pr);      break;
        }
    }
}

/* One four-byte activation group, broadcast to all eight rows. */
static inline __m256i pn_bc4(const int8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

/* A whole 32-weight block of a four-bit type against one column, as eight
 * int32 row sums.
 *
 * **The adds belong in the int16 domain.** VPMADDUBSW's output lane is the
 * sum of two products, so for a nibble type it is bounded by 2*15*127 = 3810
 * and all eight groups of a block sum to at most 30480 — inside int16 — and
 * ONE VPMADDWD drains the lot. Eight VPMADDWD and eight VPADDD become seven
 * VPADDW and one VPMADDWD: 38 ops a block per column down to 30, and on the
 * resource that is actually scarce it is nearly half, because VPMADDUBSW and
 * VPMADDWD share the two vector multiply pipes where VPADDW does not — 16
 * multiply-pipe ops a block become 9.
 *
 * VNNI has no int16 stage to exploit, so its objects keep the shape it
 * had: VPDPBUSD accumulates into int32 by itself and is one op per group. */
static inline __m256i pn_blk_nib(const __m256i *wv, const int8_t *A) {
#ifdef PN_DPBUSD
    __m256i s = _mm256_setzero_si256();
    for (int g = 0; g < PN_QK / 4; g++)
        s = PN_DPBUSD(s, wv[g], pn_bc4(A + g * 4));
    return s;
#else
    __m256i p = _mm256_maddubs_epi16(wv[0], pn_bc4(A));
    for (int g = 1; g < PN_QK / 4; g++)
        p = _mm256_add_epi16(p, _mm256_maddubs_epi16(wv[g], pn_bc4(A + g * 4)));
    return _mm256_madd_epi16(p, _mm256_set1_epi16(1));
#endif
}

/* A whole q8_0 block against one column. VPMADDUBSW needs the sign trick
 * (|w| against sign(w)*a); VNNI takes the panel's w+128 straight, seeded
 * with the column's -128*sum(a) for the block (panel_gemm). */
static inline __m256i pn_blk_q8(const __m256i *wv, const int8_t *A,
                                const int32_t *bias, uint32_t b) {
#ifdef PN_DPBUSD
    __m256i s = _mm256_set1_epi32(bias[b]);
    for (int g = 0; g < PN_QK / 4; g++)
        s = PN_DPBUSD(s, wv[g], pn_bc4(A + g * 4));
    return s;
#else
    (void)bias; (void)b;
    __m256i s = _mm256_setzero_si256();
    for (int g = 0; g < PN_QK / 4; g++)
        s = _mm256_add_epi32(s, pn_dot32(_mm256_sign_epi8(wv[g], wv[g]),
                                         _mm256_sign_epi8(pn_bc4(A + g * 4), wv[g])));
    return s;
#endif
}

/* The same for one of q6_k's 16-weight units, seeded with its activation
 * bias. Its quants reach 63, so a VPMADDUBSW lane reaches 2*63*127 = 16002
 * and only TWO of them fit in an int16 (32004 < 32767): two pairs, two
 * VPMADDWD, and the seed folds into one of the two int32 adds. Sixteen ops a
 * 32-weight block become thirteen. */
static inline __m256i pn_unit_q6(const __m256i *wv, const int8_t *A, __m256i seed) {
#ifdef PN_DPBUSD
    for (int g = 0; g < 4; g++)
        seed = PN_DPBUSD(seed, wv[g], pn_bc4(A + g * 4));
    return seed;
#else
    const __m256i one = _mm256_set1_epi16(1);
    __m256i p0 = _mm256_add_epi16(_mm256_maddubs_epi16(wv[0], pn_bc4(A)),
                                  _mm256_maddubs_epi16(wv[1], pn_bc4(A + 4)));
    __m256i p1 = _mm256_add_epi16(_mm256_maddubs_epi16(wv[2], pn_bc4(A + 8)),
                                  _mm256_maddubs_epi16(wv[3], pn_bc4(A + 12)));
    return _mm256_add_epi32(_mm256_add_epi32(seed, _mm256_madd_epi16(p0, one)),
                            _mm256_madd_epi16(p1, one));
#endif
}

/* PN_PC columns against one packed panel. q4 is a compile-time constant at
 * both call sites, so q8_0's sign ops and the min FMA exist only where they
 * are needed — and q8_0 keeps the per-group VPMADDWD, because |w| reaches 128
 * and 2*128*127 = 32512 already fills an int16 lane on its own.
 *
 * On VNNI q8_0 is the offset trick kernels.c's header rules out for
 * VPMADDUBSW: the panel holds w+128, unsigned, VPDPBUSD takes the signed
 * activation as it is, and -128 times the block's activation sum (`ab`, one
 * int32 per block per column, q8_act_bias) seeds the accumulator. A group
 * is one broadcast and one VPDPBUSD where the sign trick was a broadcast, a
 * VPSIGNB, a VPDPBUSD and an add. Every image tower is q8_0, and VNNI with
 * the sign trick left their encode no faster (the 9950X 5-11% slower); with
 * the offset Gemma 4 E2B's encode is 21% under the VPMADDUBSW build's on the
 * N95 and the 9950X and 28% on Zen 4 (backend/avx2/CLIMB.md, V4). */
static inline void panel_gemm(float *out, uint32_t out_stride, uint32_t r0, uint32_t nb,
                              const uint8_t *pq, const float *pd, const float *pm,
                              const pn_act8 *a, const int32_t *ab, uint32_t ab_stride,
                              int q4) {
    (void)ab; (void)ab_stride;
    const uint32_t T = a->T;
    uint32_t t = 0;
    #define PN_PANEL_BODY(NC)                                                  \
        do {                                                                   \
            const int8_t *qc[NC]; const float *dc[NC], *sc[NC];                \
            const int32_t *bc[NC];                                             \
            __m256 acc[NC];                                                    \
            for (int c = 0; c < (NC); c++) {                                   \
                qc[c] = a->q + (size_t)(t + c) * a->q_stride;                  \
                dc[c] = a->d + (size_t)(t + c) * a->b_stride;                  \
                sc[c] = a->s + (size_t)(t + c) * a->b_stride;                  \
                bc[c] = ab ? ab + (size_t)(t + c) * ab_stride : NULL;          \
                acc[c] = _mm256_setzero_ps();                                  \
            }                                                                  \
            for (uint32_t b = 0; b < nb; b++) {                                \
                const uint8_t *W = pq + (size_t)b * (PN_PR * PN_QK);           \
                __m256i wv[PN_QK / 4];                                         \
                for (int g = 0; g < PN_QK / 4; g++)                            \
                    wv[g] = _mm256_loadu_si256((const __m256i *)(W + g * (PN_PR * 4))); \
                __m256 d8 = _mm256_loadu_ps(pd + b * PN_PR);                   \
                __m256 m8 = q4 ? _mm256_loadu_ps(pm + b * PN_PR)               \
                               : _mm256_setzero_ps();                          \
                for (int c = 0; c < (NC); c++) {                               \
                    const int8_t *A = qc[c] + (size_t)b * PN_QK;               \
                    __m256i s;                                                 \
                    if (q4) s = pn_blk_nib(wv, A);                             \
                    else s = pn_blk_q8(wv, A, bc[c], b);                       \
                    acc[c] = _mm256_fmadd_ps(                                  \
                        _mm256_mul_ps(d8, _mm256_set1_ps(dc[c][b])),           \
                        _mm256_cvtepi32_ps(s), acc[c]);                        \
                    if (q4) acc[c] = _mm256_fmadd_ps(m8, _mm256_set1_ps(sc[c][b]), acc[c]); \
                }                                                              \
            }                                                                  \
            for (int c = 0; c < (NC); c++)                                     \
                _mm256_storeu_ps(out + (size_t)(t + c) * out_stride + r0, acc[c]); \
        } while (0)
    for (; t + PN_PC <= T; t += PN_PC) PN_PANEL_BODY(PN_PC);
    for (; t < T; t++) PN_PANEL_BODY(1);
    #undef PN_PANEL_BODY
}

/* The same panel with the unit halved, because q6_k carries a scale per
 * SIXTEEN weights. On this backend that is nearly free, which is the opposite
 * of what it costs on a dot-product ISA: the accumulator lane here is a ROW,
 * so halving the unit does not change a single VPMADDUBSW — it only doubles
 * the float epilogue, and that is six of the thirty ops a 32-weight block
 * spends per column. neon-dp measured +33% for the same change because SDOT
 * does four MACs an op and its epilogue is a third of the block.
 *
 * Two units at a time, because both meet the same activation scale: the
 * 32-weight block the quantiser works in holds exactly two of q6_k's
 * 16-weight scales, so (da*xd)*Sa + (db*xd)*Sb becomes (da*Sa + db*Sb)*xd and
 * one VMULPS and one VBROADCASTSS per 32 weights per column go with it. NOT
 * bit-exact against multiplying each half by xd separately; the paired form
 * is the better-rounded one. */
static inline void panel_gemm_q6k(float *out, uint32_t out_stride, uint32_t r0,
                                  uint32_t nu, const uint8_t *pq, const float *pd,
                                  const int32_t *ab, uint32_t ab_stride,
                                  const pn_act8 *a) {
    const uint32_t T = a->T;
    uint32_t t = 0;
    #define PN_Q6_BODY(NC)                                                     \
        do {                                                                   \
            const int8_t *qc[NC]; const float *dc[NC]; const int32_t *bc[NC];  \
            __m256 acc[NC];                                                    \
            for (int c = 0; c < (NC); c++) {                                   \
                qc[c] = a->q + (size_t)(t + c) * a->q_stride;                  \
                dc[c] = a->d + (size_t)(t + c) * a->b_stride;                  \
                bc[c] = ab + (size_t)(t + c) * ab_stride;                      \
                acc[c] = _mm256_setzero_ps();                                  \
            }                                                                  \
            for (uint32_t u = 0; u < nu; u += 2) {                             \
                const uint8_t *W = pq + (size_t)u * (PN_PR * 16);              \
                __m256i wv[8];                                                 \
                for (int g = 0; g < 8; g++)                                    \
                    wv[g] = _mm256_loadu_si256((const __m256i *)(W + g * (PN_PR * 4))); \
                __m256 da = _mm256_loadu_ps(pd + (size_t)u * PN_PR);           \
                __m256 db = _mm256_loadu_ps(pd + (size_t)(u + 1) * PN_PR);     \
                for (int c = 0; c < (NC); c++) {                               \
                    const int8_t *A = qc[c] + (size_t)u * 16;                  \
                    __m256i sa = pn_unit_q6(wv, A,                             \
                                     _mm256_set1_epi32(bc[c][u]));             \
                    __m256i sb = pn_unit_q6(wv + 4, A + 16,                    \
                                     _mm256_set1_epi32(bc[c][u + 1]));         \
                    __m256 p = _mm256_mul_ps(da, _mm256_cvtepi32_ps(sa));      \
                    p = _mm256_fmadd_ps(db, _mm256_cvtepi32_ps(sb), p);        \
                    acc[c] = _mm256_fmadd_ps(p,                                \
                        _mm256_set1_ps(dc[c][u >> 1]), acc[c]);                \
                }                                                              \
            }                                                                  \
            for (int c = 0; c < (NC); c++)                                     \
                _mm256_storeu_ps(out + (size_t)(t + c) * out_stride + r0, acc[c]); \
        } while (0)
    for (; t + PN_PC <= T; t += PN_PC) PN_Q6_BODY(PN_PC);
    for (; t < T; t++) PN_Q6_BODY(1);
    #undef PN_Q6_BODY
}

#ifdef PN_ZMM
/* ------------------------------------------- the panel at 512 bits --- */
/*
 * The same two panels sixteen rows wide, for the EVEX object: one zmm load
 * holds a four-byte group of sixteen rows, one VPDPBUSD zmm is sixteen rows'
 * four MACs, and the broadcast and the float epilogue are shared by twice the
 * rows. A lane is still a row and gets the same integer sum and the same
 * float operations in the same order, so the answer is the eight-row
 * panel's to the bit, and a piece of eight rows that a dealing leaves over
 * goes to that panel without changing anything. Only VNNI reaches here, so
 * there is no int16 stage: every unit is a VPDPBUSD chain from its seed.
 *
 * Prefill against the eight-row panel, PP 512: +21-38% on the 9950X and on
 * Strix Halo (Zen 5, full-width zmm), +9-20% on a Zen 4 8840HS, where a zmm
 * op is two halves and only the front end and the epilogue halve. Four
 * columns a block, as at ymm: eight spilled 16 zmm slots and lost 6-15%
 * (backend/avx2/CLIMB.md, 2026-10-20, Z1 and Z3).
 */
static inline __m512i pn_bc4z(const int8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return _mm512_set1_epi32(v);
}
static inline __m512i pn_run_z(const __m512i *wv, int ng, const int8_t *A, __m512i s) {
    for (int g = 0; g < ng; g++) s = _mm512_dpbusd_epi32(s, wv[g], pn_bc4z(A + g * 4));
    return s;
}

/* panel_gemm at sixteen rows: q4 the nibble types from zero with the min
 * FMA, else q8_0 from its -128*sum(a) seed */
static inline void panel_gemm_z(float *out, uint32_t out_stride, uint32_t r0, uint32_t nb,
                                const uint8_t *pq, const float *pd, const float *pm,
                                const pn_act8 *a, const int32_t *ab, uint32_t ab_stride,
                                int q4) {
    const uint32_t T = a->T;
    uint32_t t = 0;
    #define PN_PANEL_Z(NC)                                                     \
        do {                                                                   \
            const int8_t *qc[NC]; const float *dc[NC], *sc[NC];                \
            const int32_t *bc[NC];                                             \
            __m512 acc[NC];                                                    \
            for (int c = 0; c < (NC); c++) {                                   \
                qc[c] = a->q + (size_t)(t + c) * a->q_stride;                  \
                dc[c] = a->d + (size_t)(t + c) * a->b_stride;                  \
                sc[c] = a->s + (size_t)(t + c) * a->b_stride;                  \
                bc[c] = ab ? ab + (size_t)(t + c) * ab_stride : NULL;          \
                acc[c] = _mm512_setzero_ps();                                  \
            }                                                                  \
            for (uint32_t b = 0; b < nb; b++) {                                \
                const uint8_t *W = pq + (size_t)b * (PN_PRZ * PN_QK);          \
                __m512i wv[PN_QK / 4];                                         \
                for (int g = 0; g < PN_QK / 4; g++)                            \
                    wv[g] = _mm512_loadu_si512(W + g * (PN_PRZ * 4));          \
                __m512 d16 = _mm512_loadu_ps(pd + b * PN_PRZ);                 \
                __m512 m16 = q4 ? _mm512_loadu_ps(pm + b * PN_PRZ)             \
                                : _mm512_setzero_ps();                         \
                for (int c = 0; c < (NC); c++) {                               \
                    const int8_t *A = qc[c] + (size_t)b * PN_QK;               \
                    __m512i s = pn_run_z(wv, PN_QK / 4, A, q4                  \
                        ? _mm512_setzero_si512() : _mm512_set1_epi32(bc[c][b])); \
                    acc[c] = _mm512_fmadd_ps(                                  \
                        _mm512_mul_ps(d16, _mm512_set1_ps(dc[c][b])),          \
                        _mm512_cvtepi32_ps(s), acc[c]);                        \
                    if (q4) acc[c] = _mm512_fmadd_ps(m16, _mm512_set1_ps(sc[c][b]), acc[c]); \
                }                                                              \
            }                                                                  \
            for (int c = 0; c < (NC); c++)                                     \
                _mm512_storeu_ps(out + (size_t)(t + c) * out_stride + r0, acc[c]); \
        } while (0)
    for (; t + PN_PC <= T; t += PN_PC) PN_PANEL_Z(PN_PC);
    for (; t < T; t++) PN_PANEL_Z(1);
    #undef PN_PANEL_Z
}

/* panel_gemm_q6k at sixteen rows: two 16-weight units a step, paired as
 * that one pairs them */
static inline void panel_gemm_q6k_z(float *out, uint32_t out_stride, uint32_t r0,
                                    uint32_t nu, const uint8_t *pq, const float *pd,
                                    const int32_t *ab, uint32_t ab_stride,
                                    const pn_act8 *a) {
    const uint32_t T = a->T;
    uint32_t t = 0;
    #define PN_Q6_Z(NC)                                                        \
        do {                                                                   \
            const int8_t *qc[NC]; const float *dc[NC]; const int32_t *bc[NC];  \
            __m512 acc[NC];                                                    \
            for (int c = 0; c < (NC); c++) {                                   \
                qc[c] = a->q + (size_t)(t + c) * a->q_stride;                  \
                dc[c] = a->d + (size_t)(t + c) * a->b_stride;                  \
                bc[c] = ab + (size_t)(t + c) * ab_stride;                      \
                acc[c] = _mm512_setzero_ps();                                  \
            }                                                                  \
            for (uint32_t u = 0; u < nu; u += 2) {                             \
                const uint8_t *W = pq + (size_t)u * (PN_PRZ * 16);             \
                __m512i wv[8];                                                 \
                for (int g = 0; g < 8; g++)                                    \
                    wv[g] = _mm512_loadu_si512(W + g * (PN_PRZ * 4));          \
                __m512 da = _mm512_loadu_ps(pd + (size_t)u * PN_PRZ);          \
                __m512 db = _mm512_loadu_ps(pd + (size_t)(u + 1) * PN_PRZ);    \
                for (int c = 0; c < (NC); c++) {                               \
                    const int8_t *A = qc[c] + (size_t)u * 16;                  \
                    __m512i sa = pn_run_z(wv, 4, A, _mm512_set1_epi32(bc[c][u])); \
                    __m512i sb = pn_run_z(wv + 4, 4, A + 16,                   \
                                          _mm512_set1_epi32(bc[c][u + 1]));    \
                    __m512 p = _mm512_mul_ps(da, _mm512_cvtepi32_ps(sa));      \
                    p = _mm512_fmadd_ps(db, _mm512_cvtepi32_ps(sb), p);        \
                    acc[c] = _mm512_fmadd_ps(p,                                \
                        _mm512_set1_ps(dc[c][u >> 1]), acc[c]);                \
                }                                                              \
            }                                                                  \
            for (int c = 0; c < (NC); c++)                                     \
                _mm512_storeu_ps(out + (size_t)(t + c) * out_stride + r0, acc[c]); \
        } while (0)
    for (; t + PN_PC <= T; t += PN_PC) PN_Q6_Z(PN_PC);
    for (; t < T; t++) PN_Q6_Z(1);
    #undef PN_Q6_Z
}
#endif

/* ------------------------------------------------------------ scratch --- */

/* [ 16 rows of quants | their interleaved fp32 scale and min ], then on a
 * fresh cache line one unpacked row for the leftovers after the panels, then
 * q6_k's activation-bias table.
 *
 * The scale run is sized for q6_k's unit of sixteen weights, which is twice
 * as many slots as the other four types' thirty-two need; their `pm` fits in
 * the same allocation. */
static inline size_t pn_panel_bytes(uint32_t widest) {
    size_t numax = (size_t)widest / 16 + 1;
    return ((size_t)PN_PRZ * widest + 2 * PN_PRZ * numax * sizeof(float) + 63)
           & ~(size_t)63;
}

/* Columns of one prefill chunk whose activation bias the scratch holds at
 * once. pn_k_chunk in kernels.c asks for 128 columns, so the gemm below
 * never tiles; it loops anyway so that nothing in core/ can make this file
 * read past its buffer. */
#define PN_BT 128

/* The same scratch for every dot product, so the plain object alone
 * defines it. */
#ifndef PN_DPBUSD
static inline size_t pn_bias_bytes(uint32_t widest) {
    return (((size_t)PN_BT * ((size_t)widest / 16 + 1) * sizeof(int32_t)) + 63)
           & ~(size_t)63;
}

size_t pn_k_scratch_bytes(uint32_t widest_cols) {
    return pn_panel_bytes(widest_cols) + (((size_t)widest_cols + 63) & ~(size_t)63)
         + pn_bias_bytes(widest_cols);
}
#endif

/* ---------------------------------------------------------- int8 gemm --- */

/* `panel`: the prefill panel at every T, T = 1 included (pn_k_gemm_i8_panel);
 * then q4_1's activations are [evens][odds] wherever pn_k_act_deinterleave
 * said so, and the panel and the leftover rows read them that way. */
void PN_GEMM_I8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                const pn_act8 *a, void *scratch, int panel) {
    if (r0 >= r1) return;
    const int deint = pn_k_act_deinterleave(type, a->T);
    const char *wb = (const char *)w;
    const int q4 = (type != PN_Q8_0);      /* unsigned nibbles and a min term */
    const uint32_t nb = cols / PN_QK;

    uint8_t *pq = (uint8_t *)scratch;
    float   *pd = (float *)(pq + (size_t)PN_PRZ * cols);
    int32_t *ab = (int32_t *)((char *)scratch + pn_panel_bytes(cols)
                              + (((size_t)cols + 63) & ~(size_t)63));

    /* q6_k takes the other road at every T, because its scale is per sixteen
     * weights: the -32 comes off the activation side, which needs one int32
     * per sixteen of them and is why this type touches `ab` at all. */
    if (type == PN_Q6_K) {
        const uint32_t nu = cols / 16;
        if (a->T == 1 && !panel) {
            q6k_act_bias(ab, a->q, cols);
            for (uint32_t r = r0; r < r1; r++)
                out[r] = dot_q6k_i8(wb + (size_t)r * row_bytes, cols, ab, a->q, a->d);
            return;
        }
        float *pd6 = pd;
        for (uint32_t t0 = 0; t0 < a->T; t0 += PN_BT) {
            uint32_t tn = a->T - t0 < PN_BT ? a->T - t0 : PN_BT;
            pn_act8 sub = *a;
            sub.q = a->q + (size_t)t0 * a->q_stride;
            sub.d = a->d + (size_t)t0 * a->b_stride;
            sub.s = a->s + (size_t)t0 * a->b_stride;
            sub.T = tn;
            for (uint32_t t = 0; t < tn; t++)
                q6k_act_bias(ab + (size_t)t * nu, sub.q + (size_t)t * sub.q_stride, cols);
            float *o = out + (size_t)t0 * out_stride;
            uint32_t r = r0;
#ifdef PN_ZMM
            for (; r + PN_PRZ <= r1; r += PN_PRZ) {
                pack_panel(pq, pd6, NULL, wb + (size_t)r * row_bytes,
                           row_bytes, PN_Q6_K, cols, 0, PN_PRZ);
                panel_gemm_q6k_z(o, out_stride, r, nu, pq, pd6, ab, nu, &sub);
            }
#endif
            for (; r + PN_PR <= r1; r += PN_PR) {
                pack_panel(pq, pd6, NULL, wb + (size_t)r * row_bytes,
                           row_bytes, PN_Q6_K, cols, 0, PN_PR);
                panel_gemm_q6k(o, out_stride, r, nu, pq, pd6, ab, nu, &sub);
            }
            /* the rows a split leaves over: the decode dot per column, which
             * reads the packed row and wants nothing unpacked */
            for (; r < r1; r++) {
                const void *row = wb + (size_t)r * row_bytes;
                for (uint32_t t = 0; t < tn; t++)
                    o[(size_t)t * out_stride + r] =
                        dot_q6k_i8(row, cols, ab + (size_t)t * nu,
                                   sub.q + (size_t)t * sub.q_stride,
                                   sub.d + (size_t)t * sub.b_stride);
            }
        }
        return;
    }

    /* Decode: one column, so nothing can amortise an unpack — mask the
     * nibbles inside the multiply and keep the row in registers. */
    if (a->T == 1 && !panel) {
        for (uint32_t r = r0; r < r1; r++) {
            const void *row = wb + (size_t)r * row_bytes;
            out[r] = type == PN_Q4_1 ? dot_q4_i8(row, cols, a->q, a->d, a->s)
                   : type == PN_Q4_0 ? dot_q40_i8(row, cols, a->q, a->d, a->s)
                   : type == PN_Q4_K ? dot_q4k_i8(row, cols, a->q, a->d, a->s)
                                     : dot_q8_i8(row, cols, a->q, a->d);
        }
        return;
    }

    /* Prefill: repack eight rows (sixteen on zmm) into the panel, then run
     * every column of the chunk against it. */
    float *pm = pd + (size_t)nb * PN_PR;
#ifdef PN_ZMM
    float *pmz = pd + (size_t)nb * PN_PRZ;
#endif
    uint32_t r = r0;
#ifdef PN_DPBUSD
    /* q8_0's activation sums, PN_BT columns at a time as q6_k's are */
    if (type == PN_Q8_0) {
        for (uint32_t t0 = 0; t0 < a->T; t0 += PN_BT) {
            pn_act8 sub = *a;
            sub.q = a->q + (size_t)t0 * a->q_stride;
            sub.d = a->d + (size_t)t0 * a->b_stride;
            sub.s = a->s + (size_t)t0 * a->b_stride;
            sub.T = a->T - t0 < PN_BT ? a->T - t0 : PN_BT;
            for (uint32_t t = 0; t < sub.T; t++)
                q8_act_bias(ab + (size_t)t * nb, sub.q + (size_t)t * sub.q_stride, cols);
            r = r0;
#ifdef PN_ZMM
            for (; r + PN_PRZ <= r1; r += PN_PRZ) {
                pack_panel(pq, pd, pmz, wb + (size_t)r * row_bytes, row_bytes, type, cols,
                           0, PN_PRZ);
                panel_gemm_z(out + (size_t)t0 * out_stride, out_stride, r, nb, pq, pd, pmz,
                             &sub, ab, nb, 0);
            }
#endif
            for (; r + PN_PR <= r1; r += PN_PR) {
                pack_panel(pq, pd, pm, wb + (size_t)r * row_bytes, row_bytes, type, cols,
                           0, PN_PR);
                panel_gemm(out + (size_t)t0 * out_stride, out_stride, r, nb, pq, pd, pm,
                           &sub, ab, nb, 0);
            }
        }
    } else
#endif
    {
#ifdef PN_ZMM   /* sixteen rows at a time; q8_0 went the way above */
        for (; r + PN_PRZ <= r1; r += PN_PRZ) {
            pack_panel(pq, pd, pmz, wb + (size_t)r * row_bytes, row_bytes, type, cols,
                       deint, PN_PRZ);
            panel_gemm_z(out, out_stride, r, nb, pq, pd, pmz, a, NULL, 0, 1);
        }
#endif
        for (; r + PN_PR <= r1; r += PN_PR) {
            pack_panel(pq, pd, pm, wb + (size_t)r * row_bytes, row_bytes, type, cols,
                       deint, PN_PR);
            if (q4) panel_gemm(out, out_stride, r, nb, pq, pd, pm, a, NULL, 0, 1);
            else    panel_gemm(out, out_stride, r, nb, pq, pd, pm, a, NULL, 0, 0);
        }
    }

    /* Whatever is left over after the panels. A split that is not a multiple
     * of eight leaves at most seven rows here — but a vocab like LFM2.5's
     * 64402 does, on the last thread of the lm_head, so the path is real and
     * kcheck covers it. q4_0 and q4_k read the packed row directly at any T,
     * because their nibbles are in k order, which is the order the
     * activations are in; q4_1's are not, so its row is unpacked once. */
    uint8_t *wbuf = (uint8_t *)scratch + pn_panel_bytes(cols);
    for (; r < r1; r++) {
        const char *row = wb + (size_t)r * row_bytes;
        const uint16_t *wd = (const uint16_t *)row;
        const uint8_t *w8 = NULL;
        if (type == PN_Q4_1 && !deint) { unpack_q4_row(wbuf, row, cols); w8 = wbuf; }
        else if (type == PN_Q8_0) w8 = (const uint8_t *)row + pn_q8_qoff(cols);
        for (uint32_t t = 0; t < a->T; t++) {
            const int8_t *xq = a->q + (size_t)t * a->q_stride;
            const float  *xd = a->d + (size_t)t * a->b_stride;
            const float  *xs = a->s + (size_t)t * a->b_stride;
            out[(size_t)t * out_stride + r] =
                  type == PN_Q4_1 ? (deint ? dot_q4_i8(row, cols, xq, xd, xs)
                                           : pn_dot_row(w8, wd, wd + nb, 1, nb, xq, xd, xs))
                : type == PN_Q4_0 ? dot_q40_i8(row, cols, xq, xd, xs)
                : type == PN_Q4_K ? dot_q4k_i8(row, cols, xq, xd, xs)
                                  : pn_dot_row(w8, wd, NULL, 0, nb, xq, xd, NULL);
        }
    }
}
