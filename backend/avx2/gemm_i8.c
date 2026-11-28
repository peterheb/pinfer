/* backend/avx2/gemm_i8.c — the int8 matmuls: decode's dots and the prefill
 * panel.
 *
 * This file is compiled up to four times. The plain object is built with
 * the backend's -mavx2 -mfma -mf16c and multiplies with VPMADDUBSW, drained
 * by VPMADDWD. The Makefile builds it again with -mavxvnni, and again with
 * -mavx512vnni -mavx512vl, and in those two VPDPBUSD does the pair's work in
 * one instruction: the VEX encoding (Alder Lake and later, the N95's
 * Gracemont, Zen 5) and the EVEX one at ymm width (Zen 4, Xeons since
 * Cascade Lake); that last object's prompt panel is also sixteen rows wide
 * at zmm (panel_gemm_z). The fourth is the EVEX one with -mamx-tile
 * -mamx-int8 as well, whose prompt panels for q8_0, q4_0, q4_k and q6_k run
 * on AMX's tiles (Sapphire and Granite Rapids; "the panel on AMX" below).
 * Each object exports its gemm under its own name, and kernels.c calls the
 * one this CPU can run (pn_k_dot there). Nothing in a VNNI or AMX object is
 * reached except through that call, so its compiler is free to use the
 * extra instructions anywhere in it.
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
#if defined(__AMX_TILE__) && defined(__AMX_INT8__)
#define PN_AMX 1
#define PN_GEMM_I8 pn_avx2_gemm_i8_amx
#else
#define PN_GEMM_I8 pn_avx2_gemm_i8_avx512vnni
#endif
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
 * quantizer for, so no shuffle is needed on either operand */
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

/* q4_k's whole panel at once, its nibbles moved in registers rather than
 * four bytes at a time. A 32-byte group of a row holds two sub-blocks (low
 * nibbles 2j, high 2j+1); eight rows' groups are an 8x8 transpose of dwords
 * (24 shuffles) away from the panel's [group][row][4 bytes], and sixteen
 * rows are two of them side by side in zmm. Every byte and scale lands
 * where pack_row_q4k puts it, so the panel's answer is unchanged. At the
 * eight-odd columns a Ling 3.0 expert gets in a prompt chunk the pack was
 * most of the matmul: one thread, 1024x1536, T = 8, 138 us against 39 us
 * of arithmetic on Zen 5 (backend/avx2/CLIMB.md, 2026-11-27). */
#define PN_TR8_STEP(V, U, unpk, unp64)                                         \
    do {                                                                       \
        __typeof__(V[0]) t0 = unpk##lo_epi32(V[0], V[1]), t1 = unpk##hi_epi32(V[0], V[1]); \
        __typeof__(V[0]) t2 = unpk##lo_epi32(V[2], V[3]), t3 = unpk##hi_epi32(V[2], V[3]); \
        __typeof__(V[0]) t4 = unpk##lo_epi32(V[4], V[5]), t5 = unpk##hi_epi32(V[4], V[5]); \
        __typeof__(V[0]) t6 = unpk##lo_epi32(V[6], V[7]), t7 = unpk##hi_epi32(V[6], V[7]); \
        U[0] = unp64##lo_epi64(t0, t2); U[1] = unp64##hi_epi64(t0, t2);        \
        U[2] = unp64##lo_epi64(t1, t3); U[3] = unp64##hi_epi64(t1, t3);        \
        U[4] = unp64##lo_epi64(t4, t6); U[5] = unp64##hi_epi64(t4, t6);        \
        U[6] = unp64##lo_epi64(t5, t7); U[7] = unp64##hi_epi64(t5, t7);        \
    } while (0)

/* eight rows' dwords g = 0..7 into eight runs of eight, run g at dst + g*gs */
static inline void pn_tr8_store(uint8_t *dst, size_t gs, __m256i *V) {
    __m256i U[8];
    PN_TR8_STEP(V, U, _mm256_unpack, _mm256_unpack);
    for (int g = 0; g < 4; g++) {
        _mm256_storeu_si256((__m256i *)(dst + (size_t)g * gs),
                            _mm256_permute2x128_si256(U[g], U[4 + g], 0x20));
        _mm256_storeu_si256((__m256i *)(dst + (size_t)(g + 4) * gs),
                            _mm256_permute2x128_si256(U[g], U[4 + g], 0x31));
    }
}

#ifdef PN_ZMM
/* V[i] = [row i | row i + 8]: both 8x8 transposes at once */
static inline void pn_tr16_store(uint8_t *dst, __m512i *V) {
    const __m512i ilo = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
    const __m512i ihi = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
    __m512i U[8];
    PN_TR8_STEP(V, U, _mm512_unpack, _mm512_unpack);
    for (int g = 0; g < 4; g++) {
        _mm512_storeu_si512(dst + (size_t)g * 64, _mm512_permutex2var_epi64(U[g], ilo, U[4 + g]));
        _mm512_storeu_si512(dst + (size_t)(g + 4) * 64, _mm512_permutex2var_epi64(U[g], ihi, U[4 + g]));
    }
}
#endif

static void pack_panel_q4k(uint8_t *pq, float *pd, float *pm, const char *base,
                           size_t row_bytes, uint32_t cols, uint32_t pr) {
    /* the scales: pn_q4k_scales (kcheck holds it to pn_q4k_scale_min) and
     * the same d*sc and -dmin*m products pack_row_q4k forms, eight rows'
     * eight sub-blocks transposed into [block][row] */
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++)
        for (uint32_t r0 = 0; r0 < pr; r0 += 8) {
            __m256i SC[8], MN[8];
            for (int i = 0; i < 8; i++) {
                const unsigned char *bp = (const unsigned char *)base
                                        + (size_t)(r0 + i) * row_bytes + (size_t)sb * PN_Q4K_BB;
                float d  = pn_k_f16_to_f32((uint16_t)(bp[0] | (bp[1] << 8)));
                float dm = pn_k_f16_to_f32((uint16_t)(bp[2] | (bp[3] << 8)));
                __m128i t = pn_q4k_scales(_mm_loadu_si128((const __m128i *)bp));
                __m256 sc = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(t));
                __m256 mn = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(t, 8)));
                SC[i] = _mm256_castps_si256(_mm256_mul_ps(_mm256_set1_ps(d), sc));
                MN[i] = _mm256_castps_si256(_mm256_mul_ps(_mm256_set1_ps(-dm), mn));
            }
            pn_tr8_store((uint8_t *)(pd + (size_t)sb * 8 * pr + r0), pr * sizeof(float), SC);
            pn_tr8_store((uint8_t *)(pm + (size_t)sb * 8 * pr + r0), pr * sizeof(float), MN);
        }
    const unsigned char *b0 = (const unsigned char *)base;
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++)
        for (uint32_t j = 0; j < 4; j++) {
            size_t off = (size_t)sb * PN_Q4K_BB + 16 + 32 * j;
            uint32_t b = sb * 8 + 2 * j;              /* the even sub-block */
            uint8_t *lo = pq + (size_t)b * (PN_QK / 4) * (pr * 4);
            uint8_t *hi = lo + (size_t)(PN_QK / 4) * (pr * 4);
#ifdef PN_ZMM
            if (pr == PN_PRZ) {
                const __m512i m4 = _mm512_set1_epi8(0x0F);
                __m512i L[8], H[8];
                for (int i = 0; i < 8; i++) {
                    __m512i z = _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_loadu_si256(
                            (const __m256i *)(b0 + (size_t)i * row_bytes + off))),
                        _mm256_loadu_si256(
                            (const __m256i *)(b0 + (size_t)(i + 8) * row_bytes + off)), 1);
                    L[i] = _mm512_and_si512(z, m4);
                    H[i] = _mm512_and_si512(_mm512_srli_epi32(z, 4), m4);   /* AVX512F; the mask drops what crossed a byte */
                }
                pn_tr16_store(lo, L);
                pn_tr16_store(hi, H);
                continue;
            }
#endif
            const __m256i m4 = _mm256_set1_epi8(0x0F);
            __m256i L[8], H[8];
            for (int i = 0; i < 8; i++) {
                __m256i y = _mm256_loadu_si256((const __m256i *)(b0 + (size_t)i * row_bytes + off));
                L[i] = _mm256_and_si256(y, m4);
                H[i] = _mm256_and_si256(_mm256_srli_epi16(y, 4), m4);
            }
            pn_tr8_store(lo, 32, L);
            pn_tr8_store(hi, 32, H);
        }
}

/* q6_k's panel the same way: run j of half h of a row is one ymm of
 * unsigned quants (PN_Q6K_RUNS, one line at a time), and eight rows' runs
 * are one 8x8 dword transpose from the panel's groups. The scales are
 * d*scales[u] as pack_row_q6k forms them. One thread, 1536x512, T = 8, on
 * Zen 5 (backend/avx2/CLIMB.md, 2026-11-27). */
static inline __m256i pn_q6k_run(const unsigned char *blk, int h, int j) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30);
    PN_Q6K_LOAD(h);
    switch (j) {
    case 0:  return PN_Q6K_J(_mm256_and_si256(a0, m4), _mm256_slli_epi16(g0, 4));
    case 1:  return PN_Q6K_J(_mm256_and_si256(a1, m4), _mm256_slli_epi16(g0, 2));
    case 2:  return PN_Q6K_J(_mm256_and_si256(_mm256_srli_epi16(a0, 4), m4), g0);
    default: return PN_Q6K_J(_mm256_and_si256(_mm256_srli_epi16(a1, 4), m4),
                             _mm256_srli_epi16(g0, 2));
    }
}

static void pack_panel_q6k(uint8_t *pq, float *pd, const char *base,
                           size_t row_bytes, uint32_t cols, uint32_t pr) {
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        size_t off = (size_t)sb * PN_Q6K_BB;
        for (uint32_t r0 = 0; r0 < pr; r0 += 8) {
            __m256i LO[8], HI[8];
            for (int i = 0; i < 8; i++) {
                const unsigned char *blk = (const unsigned char *)base
                                         + (size_t)(r0 + i) * row_bytes + off;
                __m256 d = _mm256_set1_ps(pn_k_f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8))));
                __m128i s8 = _mm_loadu_si128((const __m128i *)(blk + 192));
                LO[i] = _mm256_castps_si256(_mm256_mul_ps(d,
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8))));
                HI[i] = _mm256_castps_si256(_mm256_mul_ps(d,
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s8, 8)))));
            }
            pn_tr8_store((uint8_t *)(pd + (size_t)sb * 16 * pr + r0), pr * sizeof(float), LO);
            pn_tr8_store((uint8_t *)(pd + (size_t)(sb * 16 + 8) * pr + r0), pr * sizeof(float), HI);
        }
        for (int h = 0; h < 2; h++)
            for (int j = 0; j < 4; j++) {
                uint32_t b = sb * 8 + (uint32_t)(4 * h + j);
                uint8_t *dst = pq + (size_t)b * (PN_QK / 4) * (pr * 4);
                const unsigned char *b0 = (const unsigned char *)base + off;
#ifdef PN_ZMM
                if (pr == PN_PRZ) {
                    __m512i Z[8];
                    for (int i = 0; i < 8; i++)
                        Z[i] = _mm512_inserti64x4(
                            _mm512_castsi256_si512(pn_q6k_run(b0 + (size_t)i * row_bytes, h, j)),
                            pn_q6k_run(b0 + (size_t)(i + 8) * row_bytes, h, j), 1);
                    pn_tr16_store(dst, Z);
                    continue;
                }
#endif
                __m256i V[8];
                for (int i = 0; i < 8; i++) V[i] = pn_q6k_run(b0 + (size_t)i * row_bytes, h, j);
                pn_tr8_store(dst, 32, V);
            }
    }
}

/* `pr` rows, eight for a ymm panel and sixteen for a zmm one; a constant at
 * every call, so each object keeps only the counts it uses. */
static inline void pack_panel(uint8_t *pq, float *pd, float *pm, const char *base,
                              size_t row_bytes, uint32_t type, uint32_t cols, int deint,
                              uint32_t pr) {
    if (type == PN_Q4_K && (pr == PN_PR
#ifdef PN_ZMM
                            || pr == PN_PRZ
#endif
                            )) {
        pack_panel_q4k(pq, pd, pm, base, row_bytes, cols, pr);
        return;
    }
    if (type == PN_Q6_K && (pr == PN_PR
#ifdef PN_ZMM
                            || pr == PN_PRZ
#endif
                            )) {
        pack_panel_q6k(pq, pd, base, row_bytes, cols, pr);
        return;
    }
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
 * 32-weight block the quantizer works in holds exactly two of q6_k's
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
 * q6_k's activation-bias table (or the AMX panel's column scales and padded
 * group, pn_amx_xd_bytes).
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

/* The AMX panel's use of the same place: the PN_BT columns' block scales,
 * sixteen columns side by side, and the same of their block sums (q4_0's and
 * q4_k's min term), then a short last group of columns copied to sixteen
 * rows of cols + 64 bytes ("the panel on AMX" below). Only the plain object,
 * which sizes the scratch, and the AMX one read it. */
#if !defined(PN_DPBUSD) || defined(PN_AMX)
static inline size_t pn_amx_xd_bytes(uint32_t cols) {
    return 2 * (size_t)PN_BT * (cols / PN_QK) * sizeof(float);
}
#endif

/* The same scratch for every dot product, so the plain object alone
 * defines it. */
#ifndef PN_DPBUSD
static inline size_t pn_bias_bytes(uint32_t widest) {
    size_t bias = (size_t)PN_BT * ((size_t)widest / 16 + 1) * sizeof(int32_t);
    size_t amx  = pn_amx_xd_bytes(widest) + (size_t)16 * ((size_t)widest + 64);
    return ((bias > amx ? bias : amx) + 63) & ~(size_t)63;
}

size_t pn_k_scratch_bytes(uint32_t widest_cols) {
    return pn_panel_bytes(widest_cols) + (((size_t)widest_cols + 63) & ~(size_t)63)
         + pn_bias_bytes(widest_cols);
}
#endif

#ifdef PN_AMX
/* ------------------------------------------------- the panel on AMX --- */
/*
 * Sapphire Rapids and Granite Rapids have AMX: eight tile registers of up to
 * 16 rows of 64 bytes, and TDPBSSD, which multiplies tile A (signed bytes, M
 * rows of K) by tile B (signed bytes, K/4 rows each holding four bytes for
 * each of N outputs) into tile C's exact int32 sums:
 *
 *     C[m][n] += sum over k of A[m][k] * B[k/4][4n + k%4]
 *
 * A row of B is one four-byte group of N weight rows, which is the zmm
 * panel's layout: a block of 32 inputs packed for sixteen rows is a B tile
 * of eight rows of 64 bytes. A is sixteen columns' 32 bytes of the block,
 * q_stride apart in the activations as core quantized them, so nothing of
 * theirs is repacked; C is those sixteen columns by the panel's sixteen rows.
 *
 * A tile loads from memory, so a panel's weights are unpacked to signed
 * bytes in scratch first (amx_pack_*), once a panel, and serve every group
 * of sixteen columns in the chunk. TDPBSSD is signed by signed, so each type
 * goes in as the value it means: q8_0's bytes as they are (without the +128
 * the VNNI panel adds for VPDPBUSD's unsigned operand), q4_0's and q4_k's
 * nibbles at 0..15, q6_k's six bits less 32. C is then exactly the integer
 * sum the zmm panel's VPDPBUSDs add up for the block (theirs seeded with
 * q8_0's -128*sum(a) or q6_k's -32*sum(a), which here are never added), and
 * stored to L1 and read back a column at a time, each goes into its column's
 * chain by the zmm panel's own float operations in its order (PN_AMX_CH),
 * blocks ascending: that panel's bits, whichever path a chunk takes. q6_k's
 * scale is per SIXTEEN weights, so its block is two products, one a half,
 * into two C tiles (one K = 32 product a half, into a B whose other half is
 * zero, ran 7-15% slower on a c7i: twice the B bytes to save an A load,
 * CLIMB.md B3).
 *
 * Tiles 0, 1 and 2 are A, B and C for even steps, 4, 5 and 3 for odd ones,
 * and the steps are a pipeline: step i multiplies a block, stores step
 * i-1's C (multiplied a step before, so the store does not wait out its own
 * product) and runs step i-3's chains, out of a ring of four buffers. The
 * shape is libpktito's (its backend/avx2/CLIMB.md, 2026-10-24), where it ran
 * 46 cycles a block on a c7i against 57 storing each C after its product.
 * A panel's steps are every block of every group of sixteen columns in
 * turn, so the pipeline fills and drains once a panel (amx_panel). q6_k
 * takes all eight tiles: 0 and 1 are A and B of every block's first half, 4
 * and 5 of its second, and 2 and 6, 3 and 7 the two halves' C for even and
 * odd steps.
 */

/* The narrowest chunk that takes the tiles, per type: two columns for each,
 * so every chunk but a single column, since the tiles led at every width
 * measured. At T 2 the one group of sixteen columns is fourteen of padding,
 * and the q8_0 panel still ran 40% ahead of the zmm one on a c7i (gcc 13.3,
 * one thread and two) and 2.4-2.7x on a c8i; qwen3-embedding-0.6b's prefill
 * of a 2-token prompt, three rounds of each, +25% and +27% on the c7i (one
 * thread, two), +75% and +79% on the c8i (CLIMB.md, 2026-10-24, A2 and the
 * workloads). That lead is not the next panel's prefetch alone: given it as
 * a burst, the zmm panel lost 2-10% (A5). The 4- and 6-bit types pay their
 * unpack once a panel, as the zmm panel pays its own, and led at T 2 too:
 * q4_0 2.1x, q4_k 3.5-3.9x and q6_k, the thinnest, 1.14-1.30x on a c7i, one
 * thread and two, and 2.1x, 3.8-3.9x and 1.20x on a c8i (CLIMB.md, the
 * 2026-10-24 entry for those types, B2). One
 * column is a warm request's re-forwarded position, and stays on the zmm
 * panel. -DPN_AMX_T=1 (PN_AMX_T4 for q4_0 and q4_k, PN_AMX_T6 for q6_k)
 * sends it to the tiles too, for the measurement. */
#ifndef PN_AMX_T
#define PN_AMX_T 2
#endif
#ifndef PN_AMX_T4
#define PN_AMX_T4 2
#endif
#ifndef PN_AMX_T6
#define PN_AMX_T6 2
#endif

/* The tile shapes, loaded at the top of each amx_gemm and released at its
 * end (CLIMB.md A6): a thread left holding tile data saves and restores 8 KB
 * more at every context switch, and Sapphire Rapids's C6 wants the tiles in
 * their initial state. q6_k's A is half a block, sixteen bytes a column, and
 * its B four rows. */
static void amx_config(int q6) {
    _Alignas(64) struct {
        uint8_t  palette, start, reserved[14];
        uint16_t colsb[16];
        uint8_t  rows[16];
    } cfg;
    memset(&cfg, 0, sizeof cfg);
    const uint16_t ka = q6 ? PN_QK / 2 : PN_QK;   /* A's bytes a column */
    cfg.palette = 1;
    cfg.colsb[0] = ka;          cfg.rows[0] = 16;               /* A */
    cfg.colsb[4] = ka;          cfg.rows[4] = 16;
    cfg.colsb[1] = PN_PRZ * 4;  cfg.rows[1] = (uint8_t)(ka / 4); /* B */
    cfg.colsb[5] = PN_PRZ * 4;  cfg.rows[5] = (uint8_t)(ka / 4);
    cfg.colsb[2] = PN_PRZ * 4;  cfg.rows[2] = 16;               /* C */
    cfg.colsb[3] = PN_PRZ * 4;  cfg.rows[3] = 16;
    if (q6) {
        cfg.colsb[6] = PN_PRZ * 4;  cfg.rows[6] = 16;
        cfg.colsb[7] = PN_PRZ * 4;  cfg.rows[7] = 16;
    }
    _tile_loadconfig(&cfg);
}

/* Sixteen rows of sixteen floats into sixteen columns, in place: v[r] holds
 * row r, then v[c] holds column c. Two rounds of unpacks pair the rows four
 * at a time inside each 128-bit lane, two of lane shuffles put the lanes in
 * order. */
static inline void amx_tr16(__m512 *v) {
    __m512 t[16];
    for (int i = 0; i < 16; i += 2) {
        t[i]     = _mm512_unpacklo_ps(v[i], v[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(v[i], v[i + 1]);
    }
    for (int i = 0; i < 16; i += 4) {   /* v[4k + j], lane L: rows 4k..4k+3 of column 4L + j */
        __m512d a = _mm512_castps_pd(t[i]),     b = _mm512_castps_pd(t[i + 2]);
        __m512d c = _mm512_castps_pd(t[i + 1]), d = _mm512_castps_pd(t[i + 3]);
        v[i]     = _mm512_castpd_ps(_mm512_unpacklo_pd(a, b));
        v[i + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(a, b));
        v[i + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(c, d));
        v[i + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(c, d));
    }
    for (int k = 0; k < 16; k += 8)
        for (int j = 0; j < 4; j++) {
            t[k + j]     = _mm512_shuffle_f32x4(v[k + j], v[k + 4 + j], 0x88);
            t[k + 4 + j] = _mm512_shuffle_f32x4(v[k + j], v[k + 4 + j], 0xDD);
        }
    for (int j = 0; j < 8; j++) {
        v[j]     = _mm512_shuffle_f32x4(t[j], t[8 + j], 0x88);
        v[8 + j] = _mm512_shuffle_f32x4(t[j], t[8 + j], 0xDD);
    }
}

/* Rows i and i + 8 of sixteen, rb apart: 32 bytes of each from p, or (h) the
 * first 16 of each and zeros, for a run that ends there */
static inline __m512i amx_ld2(const char *p, size_t rb, int i, int h) {
    const char *a = p + (size_t)i * rb, *b = p + (size_t)(i + 8) * rb;
    return h ? _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_maskz_loadu_epi32(0x0F, a)),
                                  _mm256_maskz_loadu_epi32(0x0F, b), 1)
             : _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)a)),
                                  _mm256_loadu_si256((const __m256i *)b), 1);
}

/* Sixteen rows' 32-byte runs as eight B rows: z[i] holds row i in its low
 * half and row i + 8 in its high one (amx_ld2), and z[g] comes back holding
 * dword g of all sixteen rows, in row order. Two rounds of unpacks gather
 * four rows a lane, one two-source permute a dword puts the four lanes in
 * row order. A q8_0 block is one of these as it lies; a 4- or 6-bit type's
 * runs go through it packed, and each dword out of it is unmasked into the
 * B rows it holds (amx_pack_*), so the transpose moves fewer bytes than the
 * unpacked rows would have. */
static inline void amx_tr8(__m512i *z) {
    const __m512i lo = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
    const __m512i hi = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
    __m512i t[8], u[8];
    for (int i = 0; i < 8; i += 2) {
        t[i]     = _mm512_unpacklo_epi32(z[i], z[i + 1]);
        t[i + 1] = _mm512_unpackhi_epi32(z[i], z[i + 1]);
    }
    for (int i = 0; i < 8; i += 4) {   /* u[i + j], lane L: four rows' dword 4(L%2) + j */
        u[i]     = _mm512_unpacklo_epi64(t[i], t[i + 2]);
        u[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
        u[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
        u[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
    }
    for (int j = 0; j < 4; j++) {
        z[j]     = _mm512_permutex2var_epi64(u[j], lo, u[4 + j]);
        z[4 + j] = _mm512_permutex2var_epi64(u[j], hi, u[4 + j]);
    }
}

/* B row g of block b in the packed panel */
#define PN_AMX_B(pq, b, g) ((pq) + (size_t)(b) * (PN_PRZ * PN_QK) + (size_t)(g) * (PN_PRZ * 4))

/* q8_0's and q4_0's fp16 scales, a run at the head of each row, as fp32,
 * sixteen rows side by side a block: sixteen blocks at a time, a VCVTPH2PS
 * a row and amx_tr16; the blocks past the last sixteen one by one. */
static void amx_scales(float *pd, const char *base, size_t rb, uint32_t nb) {
    uint32_t b0 = 0;
    for (; b0 + 16 <= nb; b0 += 16) {
        __m512 v[16];
        for (int r = 0; r < 16; r++)
            v[r] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(
                       (const uint16_t *)(base + (size_t)r * rb) + b0)));
        amx_tr16(v);
        for (int c = 0; c < 16; c++) _mm512_storeu_ps(pd + (size_t)(b0 + c) * PN_PRZ, v[c]);
    }
    for (; b0 < nb; b0++)
        for (uint32_t r = 0; r < PN_PRZ; r++)
            pd[b0 * PN_PRZ + r] =
                pn_k_f16_to_f32(((const uint16_t *)(base + (size_t)r * rb))[b0]);
}

/* Sixteen q8_0 rows: a block's 32 bytes of one row are eight dwords, group g
 * being dword g, so a block is one amx_tr8. CLIMB.md A3 has what the scalar
 * form cost. */
static void amx_pack_q8(uint8_t *pq, float *pd, const char *base, size_t rb, uint32_t cols) {
    const uint32_t nb = cols / PN_QK;
    const char *q = base + pn_q8_qoff(cols);
    for (uint32_t b = 0; b < nb; b++, q += PN_QK) {
        __m512i z[8];
        for (int i = 0; i < 8; i++) z[i] = amx_ld2(q, rb, i, 0);
        amx_tr8(z);
        for (int g = 0; g < 8; g++) _mm512_storeu_si512(PN_AMX_B(pq, b, g), z[g]);
    }
    amx_scales(pd, base, rb, nb);
}

/* Sixteen q4_0 rows. ggml's nibbles, byte j of a block weight j low and
 * j + 16 high, so a block's packed dword g is group g in its low nibbles and
 * group 4 + g in its high ones: two blocks' 32 bytes through amx_tr8 as they
 * lie, and each dword of sixteen rows out of it two B rows, an AND and a
 * shift apart (a 32-bit shift: nothing that crosses a byte survives the
 * mask, and this object has no byte shifts, which are AVX512BW). An odd
 * count's last block goes alone. The scales are q8_0's run; the min is -8
 * times each, as pack_row_q40 has it. */
static void amx_pack_q40(uint8_t *pq, float *pd, float *pm, const char *base, size_t rb,
                         uint32_t cols) {
    const uint32_t nb = cols / PN_QK;
    const char *q = base + pn_q40_qoff(cols);
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    for (uint32_t b = 0; b < nb; b += 2, q += PN_QK) {
        const int one = b + 1 == nb;
        __m512i z[8];
        for (int i = 0; i < 8; i++) z[i] = amx_ld2(q, rb, i, one);
        amx_tr8(z);
        for (int g = 0; g < (one ? 4 : 8); g++) {   /* block b + g/4's dword g%4 */
            _mm512_storeu_si512(PN_AMX_B(pq, b + g / 4, g % 4), _mm512_and_si512(z[g], m4));
            _mm512_storeu_si512(PN_AMX_B(pq, b + g / 4, g % 4 + 4),
                                _mm512_and_si512(_mm512_srli_epi32(z[g], 4), m4));
        }
    }
    amx_scales(pd, base, rb, nb);
    const __m512 m8 = _mm512_set1_ps(-8.0f);
    for (uint32_t b = 0; b < nb; b++)
        _mm512_storeu_ps(pm + (size_t)b * PN_PRZ,
                         _mm512_mul_ps(m8, _mm512_loadu_ps(pd + (size_t)b * PN_PRZ)));
}

/* the sixteen rows' dword at byte offset o of their super-block at p: a lane
 * a row, so a header's fields are shifted and masked for all sixteen at once
 * and nothing of them is transposed */
static inline __m512i amx_gather(const char *p, size_t rb, uint32_t o) {
    const __m512i r = _mm512_mullo_epi32(
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        _mm512_set1_epi32((int)rb));
    return _mm512_i32gather_epi32(r, p + o, 1);
}
/* the fp16 in bits sh..sh+15 of each lane, as fp32 */
static inline __m512 amx_h2f(__m512i v, int sh) {
    return _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(v, sh)));
}

/* Sixteen q4_k rows. A super-block's group j of 32 bytes is sub-block 2j in
 * its low nibbles and 2j + 1 in its high ones, both in k order, so one
 * amx_tr8 of the group as it lies is both sub-blocks' B, an AND and a shift
 * apart. The header's 6-bit scales and mins are pn_q4k_scale_min's fields
 * out of the four dwords amx_gather fetches, and d*sc and -dmin*m are the
 * products pack_row_q4k forms (exact either way). */
static void amx_pack_q4k(uint8_t *pq, float *pd, float *pm, const char *base, size_t rb,
                         uint32_t cols) {
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i k63 = _mm512_set1_epi32(63), k15 = _mm512_set1_epi32(15),
                  k3 = _mm512_set1_epi32(3);
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        const char *bp = base + (size_t)sb * PN_Q4K_BB;
        for (uint32_t j = 0; j < 4; j++) {
            __m512i z[8];
            for (int i = 0; i < 8; i++) z[i] = amx_ld2(bp + 16 + 32 * j, rb, i, 0);
            amx_tr8(z);
            const uint32_t b = sb * 8 + 2 * j;
            for (int g = 0; g < 8; g++) {
                _mm512_storeu_si512(PN_AMX_B(pq, b, g), _mm512_and_si512(z[g], m4));
                _mm512_storeu_si512(PN_AMX_B(pq, b + 1, g),
                                    _mm512_and_si512(_mm512_srli_epi32(z[g], 4), m4));
            }
        }
        const __m512i h0 = amx_gather(bp, rb, 0);    /* d, dmin */
        const __m512i h1 = amx_gather(bp, rb, 4);    /* scales[0..3] */
        const __m512i h2 = amx_gather(bp, rb, 8);    /* scales[4..7] */
        const __m512i h3 = amx_gather(bp, rb, 12);   /* scales[8..11] */
        const __m512 d = amx_h2f(h0, 0);
        const __m512 ndm = _mm512_castsi512_ps(_mm512_xor_si512(
            _mm512_castps_si512(amx_h2f(h0, 16)), _mm512_set1_epi32((int)0x80000000)));
        for (int s = 0; s < 8; s++) {
            __m512i sc, mn;
            if (s < 4) {
                sc = _mm512_and_si512(_mm512_srli_epi32(h1, 8 * s), k63);
                mn = _mm512_and_si512(_mm512_srli_epi32(h2, 8 * s), k63);
            } else {
                const int i = 8 * (s - 4);
                sc = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(h3, i), k15),
                         _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(h1, i + 6), k3), 4));
                mn = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(h3, i + 4), k15),
                         _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(h2, i + 6), k3), 4));
            }
            const size_t at = (size_t)(sb * 8 + (uint32_t)s) * PN_PRZ;
            _mm512_storeu_ps(pd + at, _mm512_mul_ps(d, _mm512_cvtepi32_ps(sc)));
            _mm512_storeu_ps(pm + at, _mm512_mul_ps(ndm, _mm512_cvtepi32_ps(mn)));
        }
    }
}

/* Sixteen q6_k rows. A half's ql is two 32-byte runs and its qh one, and
 * llama.cpp's four runs of the half (the q6_k section above) each take dword
 * g of the same three: block j's group g is ql run (j & 1)'s dword g, its
 * nibble j >> 1, with qh's dword g's bits 2j..2j+1 at 4..5. So three
 * amx_tr8s a half, as the bytes lie, then the four runs on dword g of
 * sixteen rows at once, then -32: (q + 0x60) ^ 0x80 a byte, which no byte
 * carries out of at q < 64 (no AVX512BW for a byte subtract). The scales
 * are pack_row_q6k's d * scales[u], gathered a lane a row; d is the top half
 * of the dword at 206, which stays inside the block. */
static void amx_pack_q6k(uint8_t *pq, float *pd, const char *base, size_t rb, uint32_t cols) {
    const __m512i m4 = _mm512_set1_epi8(0x0F), m30 = _mm512_set1_epi8(0x30);
    const __m512i k60 = _mm512_set1_epi8(0x60), k80 = _mm512_set1_epi8((char)0x80);
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        const char *bp = base + (size_t)sb * PN_Q6K_BB;
        for (uint32_t h = 0; h < 2; h++) {
            __m512i l0[8], l1[8], qh[8];
            for (int i = 0; i < 8; i++) {
                l0[i] = amx_ld2(bp + 64 * h, rb, i, 0);
                l1[i] = amx_ld2(bp + 64 * h + 32, rb, i, 0);
                qh[i] = amx_ld2(bp + 128 + 32 * h, rb, i, 0);
            }
            amx_tr8(l0); amx_tr8(l1); amx_tr8(qh);
            const uint32_t b = sb * 8 + 4 * h;
            for (int g = 0; g < 8; g++) {
                __m512i v[4];
                v[0] = _mm512_or_si512(_mm512_and_si512(l0[g], m4),
                                       _mm512_and_si512(_mm512_slli_epi32(qh[g], 4), m30));
                v[1] = _mm512_or_si512(_mm512_and_si512(l1[g], m4),
                                       _mm512_and_si512(_mm512_slli_epi32(qh[g], 2), m30));
                v[2] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(l0[g], 4), m4),
                                       _mm512_and_si512(qh[g], m30));
                v[3] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(l1[g], 4), m4),
                                       _mm512_and_si512(_mm512_srli_epi32(qh[g], 2), m30));
                for (int j = 0; j < 4; j++)
                    _mm512_storeu_si512(PN_AMX_B(pq, b + (uint32_t)j, g), _mm512_xor_si512(
                        _mm512_add_epi32(v[j], k60), k80));
            }
        }
        __m512i s4[4];
        for (int q = 0; q < 4; q++) s4[q] = amx_gather(bp, rb, 192 + 4 * (uint32_t)q);
        const __m512 d = amx_h2f(amx_gather(bp, rb, 206), 16);
        for (int u = 0; u < 16; u++) {
            __m512i s = _mm512_srai_epi32(_mm512_slli_epi32(s4[u / 4], 24 - 8 * (u % 4)), 24);
            _mm512_storeu_ps(pd + (size_t)(sb * 16 + (uint32_t)u) * PN_PRZ,
                             _mm512_mul_ps(d, _mm512_cvtepi32_ps(s)));
        }
    }
}

/* Step i's products, into C tiles TC (and TC2 for q6_k's second half): the
 * block mb of group mg, whose sixteen columns are the A rows at mx, ms
 * apart; then on to the next block, and past a group's last to the next
 * group's first */
#define PN_AMX_MUL(TA, TB, TC, TC2)                                            \
    do {                                                                       \
        const int8_t *xa = mx + (size_t)mb * PN_QK;                            \
        const uint8_t *wa = pq + (size_t)mb * (PN_PRZ * PN_QK);                \
        if (kind == 2) {                                                       \
            _tile_loadd(0, xa, ms);                                            \
            _tile_loadd(1, wa, PN_PRZ * 4);                                    \
            _tile_zero(TC);                                                    \
            _tile_dpbssd(TC, 0, 1);                                            \
            _tile_loadd(4, xa + PN_QK / 2, ms);                                \
            _tile_loadd(5, wa + 4 * (PN_PRZ * 4), PN_PRZ * 4);                 \
            _tile_zero(TC2);                                                   \
            _tile_dpbssd(TC2, 4, 5);                                           \
        } else {                                                               \
            _tile_loadd(TA, xa, ms);                                           \
            _tile_loadd(TB, wa, PN_PRZ * 4);                                   \
            _tile_zero(TC);                                                    \
            _tile_dpbssd(TC, TA, TB);                                          \
        }                                                                      \
        if (++mb == nb) {                                                      \
            mb = 0; mg++;                                                      \
            mx = mg < nf ? xq + (size_t)16 * mg * qs : xpad;                   \
            ms = mg < nf ? qs : ps;                                            \
        }                                                                      \
    } while (0)
#define PN_AMX_MUL_E() PN_AMX_MUL(0, 1, 2, 6)
#define PN_AMX_MUL_O() PN_AMX_MUL(4, 5, 3, 7)
#define PN_AMX_ST(TC, TC2, i)                                                  \
    do {                                                                       \
        _tile_stored(TC, ring[(i) & 3], 64);                                   \
        if (kind == 2) _tile_stored(TC2, ring[(i) & 3] + 256, 64);             \
    } while (0)
#define PN_AMX_ST_E(i) PN_AMX_ST(2, 6, i)
#define PN_AMX_ST_O(i) PN_AMX_ST(3, 7, i)
/* Column m's chain, the zmm panel's float operations in its order:
 *
 *   kind 0, q8_0           f = fma(d*xd, S, f)
 *   kind 1, q4_0 and q4_k  f = fma(d*xd, S, f); f = fma(m, xs, f)
 *   kind 2, q6_k           p = da*Sa; p = fma(db, Sb, p); f = fma(p, xd, f)
 *
 * with d (da) and m (db) the sixteen rows' scale and min (second scale) for
 * the block. Sixteen named accumulators rather than an array: gcc 15 keeps
 * an array of them in memory, a load and a store more a column a block
 * (libpktito's CLIMB.md, AMX's pipelined loop). */
#define PN_AMX_CH(m)                                                           \
    do {                                                                       \
        const __m512 S = _mm512_cvtepi32_ps(_mm512_load_si512(c + 16 * (m)));  \
        if (kind == 2) {                                                       \
            __m512 p = _mm512_mul_ps(d16, S);                                  \
            p = _mm512_fmadd_ps(e16, _mm512_cvtepi32_ps(                       \
                    _mm512_load_si512(c + 256 + 16 * (m))), p);                \
            f##m = _mm512_fmadd_ps(p, _mm512_set1_ps(xv[m]), f##m);            \
        } else {                                                               \
            f##m = _mm512_fmadd_ps(_mm512_mul_ps(d16, _mm512_set1_ps(xv[m])), S, f##m); \
            if (kind == 1) f##m = _mm512_fmadd_ps(e16, _mm512_set1_ps(sv[m]), f##m); \
        }                                                                      \
    } while (0)
#define PN_AMX_OUT(m)                                                          \
    if ((m) < nt) _mm512_storeu_ps(og + (size_t)(m) * os, f##m)
/* Step j's sums, waiting in the ring, into the sixteen chains: block cb of
 * group cg, whose column scales (and sums) are the j-th sixteen of xd (and
 * xsum). END 1: this may be its group's last block, END 2: it is, and then
 * the group's sixteen columns (nt of them real) are written and the chains
 * start again from zero. */
#define PN_AMX_CHAINS(j, END)                                                  \
    do {                                                                       \
        const int32_t *c = ring[(j) & 3];                                      \
        const float *xv = xd + (size_t)(j) * 16, *sv = xsum + (size_t)(j) * 16; \
        const __m512 d16 = _mm512_loadu_ps(pd + (size_t)cb * (kind == 2 ? 2 : 1) * PN_PRZ); \
        const __m512 e16 = kind == 2 ? _mm512_loadu_ps(pd + (size_t)(2 * cb + 1) * PN_PRZ) \
                         : kind == 1 ? _mm512_loadu_ps(pm + (size_t)cb * PN_PRZ)   \
                                     : d16;                                    \
        (void)sv; (void)e16;                                                   \
        PN_AMX_CH(0);  PN_AMX_CH(1);  PN_AMX_CH(2);  PN_AMX_CH(3);             \
        PN_AMX_CH(4);  PN_AMX_CH(5);  PN_AMX_CH(6);  PN_AMX_CH(7);             \
        PN_AMX_CH(8);  PN_AMX_CH(9);  PN_AMX_CH(10); PN_AMX_CH(11);            \
        PN_AMX_CH(12); PN_AMX_CH(13); PN_AMX_CH(14); PN_AMX_CH(15);            \
        if ((END) == 2 || ((END) == 1 && cb == nb - 1)) {                      \
            float *og = o + (size_t)16 * cg * os;                              \
            const uint32_t nt = tn - 16 * cg < 16 ? tn - 16 * cg : 16;         \
            PN_AMX_OUT(0);  PN_AMX_OUT(1);  PN_AMX_OUT(2);  PN_AMX_OUT(3);     \
            PN_AMX_OUT(4);  PN_AMX_OUT(5);  PN_AMX_OUT(6);  PN_AMX_OUT(7);     \
            PN_AMX_OUT(8);  PN_AMX_OUT(9);  PN_AMX_OUT(10); PN_AMX_OUT(11);    \
            PN_AMX_OUT(12); PN_AMX_OUT(13); PN_AMX_OUT(14); PN_AMX_OUT(15);    \
            f0 = f1 = f2 = f3 = f4 = f5 = f6 = f7 = _mm512_setzero_ps();       \
            f8 = f9 = f10 = f11 = f12 = f13 = f14 = f15 = f0;                  \
            cb = 0; cg++;                                                      \
        } else {                                                               \
            cb++;                                                              \
        }                                                                      \
    } while (0)

/* The packed panel against every column of the chunk (tn of them, sixteen
 * to a group), as one pipeline: step i is group i / nb's block i % nb, so
 * the next group's first products go out while this group's last chains
 * run, and the pipeline fills and drains once a panel rather than once a
 * group: +5-7% at T 128 for q4_0, q4_k and q6_k on a c7i, one thread, and
 * +3-5% on their files' 512-token prefill, for q8_0's -1.6% (CLIMB.md B4,
 * where the same bookkeeping by bumped pointers lost to it on every row).
 * A group's columns are the A rows at xq, qs apart, but a short last
 * group's, which are copied to xpad, ps apart, with zero rows after them.
 * xd holds the columns' scales for each step's block side by side, zero for
 * the padding, and xsum (kind 1) their sums the same way. The pfn cache
 * lines from pf, part of the next panel's rows, are fetched into L2 along
 * the way, a few a step (CLIMB.md A4). nb >= 4, which the pipeline's start
 * and end take for granted. kind is a constant at every call (amx_run), so
 * each keeps only its own chain. */
static inline __attribute__((always_inline))
void amx_panel(float *o, uint32_t os, uint32_t tn, const int8_t *xq, size_t qs,
               const int8_t *xpad, size_t ps, const uint8_t *pq, const float *pd,
               const float *pm, const float *xd, const float *xsum, uint32_t nb,
               const char *pf, uint32_t pfn, int kind) {
    _Alignas(64) int32_t ring[4][2 * 16 * 16];
    /* gcc's tile loads are asm that names no memory: the pack's and the
     * padding's stores have to be issued before them */
    __asm__ volatile ("" ::: "memory");
    __m512 f0 = _mm512_setzero_ps(), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0,
           f6 = f0, f7 = f0, f8 = f0, f9 = f0, f10 = f0, f11 = f0, f12 = f0,
           f13 = f0, f14 = f0, f15 = f0;
    const uint32_t nf = tn / 16, n = (tn + 15) / 16 * nb;   /* whole groups, steps */
    const int8_t *mx = nf ? xq : xpad;
    size_t ms = nf ? qs : ps;
    uint32_t mg = 0, mb = 0, cg = 0, cb = 0;
    const uint32_t steps = (n - 4) / 2, per = steps ? (pfn + steps - 1) / steps : pfn;
    PN_AMX_MUL_E();
    PN_AMX_MUL_O(); PN_AMX_ST_E(0);
    PN_AMX_MUL_E(); PN_AMX_ST_O(1);
    PN_AMX_MUL_O(); PN_AMX_ST_E(2); PN_AMX_CHAINS(0, 0);
    uint32_t i = 4;
    for (; i + 2 <= n; i += 2) {
        for (uint32_t k = 0; k < per && pfn; k++, pfn--, pf += 64) _mm_prefetch(pf, _MM_HINT_T1);
        PN_AMX_MUL_E(); PN_AMX_ST_O(i - 1); PN_AMX_CHAINS(i - 3, 1);
        PN_AMX_MUL_O(); PN_AMX_ST_E(i);     PN_AMX_CHAINS(i - 2, 1);
    }
    for (; pfn; pfn--, pf += 64) _mm_prefetch(pf, _MM_HINT_T1);
    if (i < n) {                /* n odd: the last step in the even tiles */
        PN_AMX_MUL_E(); PN_AMX_ST_O(i - 1); PN_AMX_CHAINS(i - 3, 1);
        PN_AMX_ST_E(i);
    } else {
        PN_AMX_ST_O(i - 1);
    }
    PN_AMX_CHAINS(n - 3, 0);
    PN_AMX_CHAINS(n - 2, 0);
    PN_AMX_CHAINS(n - 1, 2);
}
#undef PN_AMX_MUL
#undef PN_AMX_MUL_E
#undef PN_AMX_MUL_O
#undef PN_AMX_ST
#undef PN_AMX_ST_E
#undef PN_AMX_ST_O
#undef PN_AMX_CH
#undef PN_AMX_CHAINS
#undef PN_AMX_OUT

/* The chunk's columns' scales (or sums) for each block, sixteen columns side
 * by side, zero past the last real one: dst[g][b][m] is column 16g + m's */
static void amx_cols(float *dst, const float *src, uint32_t stride, uint32_t tn, uint32_t nb) {
    for (uint32_t c = 0; c < (tn + 15) / 16 * 16; c++) {
        float *o = dst + (size_t)(c / 16) * nb * 16 + c % 16;
        if (c < tn) {
            const float *s = src + (size_t)c * stride;
            for (uint32_t b = 0; b < nb; b++) o[(size_t)b * 16] = s[b];
        } else {
            for (uint32_t b = 0; b < nb; b++) o[(size_t)b * 16] = 0.0f;
        }
    }
}

/* Rows [r0, r1) in sixteen-row panels on the tiles, every column of the
 * chunk, for one kind of chain (amx_panel); returns the first row it left,
 * fewer than sixteen from r1, for the zmm and ymm panels to finish. A last
 * group of fewer than sixteen columns is copied to sixteen rows, the rest
 * zero, and its scales past the real columns are zero, so the padding's
 * chains stay 0 and none of it is written out. */
static inline __attribute__((always_inline))
uint32_t amx_run(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                 const char *wb, size_t row_bytes, uint32_t type, uint32_t cols,
                 const pn_act8 *a, void *scratch, int kind) {
    const uint32_t nb = cols / PN_QK;
    uint8_t *pq = (uint8_t *)scratch;
    float *pd = (float *)(pq + (size_t)PN_PRZ * cols);
    float *pm = pd + (size_t)nb * PN_PRZ;       /* q4_0's and q4_k's mins */
    char *aux = (char *)scratch + pn_panel_bytes(cols) + (((size_t)cols + 63) & ~(size_t)63);
    float *xd = (float *)aux, *xsum = xd + (size_t)PN_BT * nb;
    int8_t *xpad = (int8_t *)(aux + pn_amx_xd_bytes(cols));
    const size_t ps = (size_t)cols + 64;      /* the padded group's row stride */
    uint32_t r = r0;
    for (uint32_t t0 = 0; t0 < a->T; t0 += PN_BT) {
        const uint32_t tn = a->T - t0 < PN_BT ? a->T - t0 : PN_BT, tail = tn % 16;
        amx_cols(xd, a->d + (size_t)t0 * a->b_stride, a->b_stride, tn, nb);
        if (kind == 1) amx_cols(xsum, a->s + (size_t)t0 * a->b_stride, a->b_stride, tn, nb);
        for (uint32_t m = 0; tail && m < 16; m++) {
            if (m < tail) memcpy(xpad + (size_t)m * ps,
                                 a->q + (size_t)(t0 + tn - tail + m) * a->q_stride, cols);
            else memset(xpad + (size_t)m * ps, 0, cols);
        }
        /* the lines of sixteen rows, which a panel fetches for the next
         * panel between its steps; past the piece's end as well, since the
         * next piece a thread takes starts there, and a prefetch past the
         * matrix's end does not fault */
        const uint32_t nl = (uint32_t)((PN_PRZ * row_bytes) / 64) + 1;
        for (r = r0; r + PN_PRZ <= r1; r += PN_PRZ) {
            const char *base = wb + (size_t)r * row_bytes;
            /* by kind, a constant here, so each copy keeps only its own
             * unpack: a switch on type left gcc 13 an out-of-line
             * amx_pack_q6k that nothing called, and tests/isacheck.sh
             * cannot tell an EVEX function nothing calls from one it missed */
            if (kind == 0)             amx_pack_q8(pq, pd, base, row_bytes, cols);
            else if (kind == 2)        amx_pack_q6k(pq, pd, base, row_bytes, cols);
            else if (type == PN_Q4_0)  amx_pack_q40(pq, pd, pm, base, row_bytes, cols);
            else                       amx_pack_q4k(pq, pd, pm, base, row_bytes, cols);
            amx_panel(out + (size_t)t0 * out_stride + r, out_stride, tn,
                      a->q + (size_t)t0 * a->q_stride, a->q_stride, xpad, ps, pq, pd, pm,
                      xd, xsum, nb, base + (size_t)PN_PRZ * row_bytes, nl, kind);
        }
    }
    return r;
}

/* q8_0's, q4_0's, q4_k's or q6_k's rows on the tiles: amx_run with the
 * type's chain, the tile shapes loaded first and released after */
static uint32_t amx_gemm(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                         const char *wb, size_t row_bytes, uint32_t type, uint32_t cols,
                         const pn_act8 *a, void *scratch) {
    if (r1 - r0 < PN_PRZ) return r0;
    amx_config(type == PN_Q6_K);
    uint32_t r;
    switch (type) {
    case PN_Q8_0: r = amx_run(out, out_stride, r0, r1, wb, row_bytes, type, cols, a, scratch, 0);
                  break;
    case PN_Q6_K: r = amx_run(out, out_stride, r0, r1, wb, row_bytes, type, cols, a, scratch, 2);
                  break;
    default:      r = amx_run(out, out_stride, r0, r1, wb, row_bytes, type, cols, a, scratch, 1);
                  break;
    }
    _tile_release();
    return r;
}

/* the narrowest chunk each type takes the tiles at, and whether it may */
static inline int amx_takes(uint32_t type, uint32_t T, uint32_t nb) {
    const uint32_t t = type == PN_Q8_0 ? PN_AMX_T : type == PN_Q6_K ? PN_AMX_T6
                     : (type == PN_Q4_0 || type == PN_Q4_K) ? PN_AMX_T4 : 0;
    return t && T >= t && nb >= 4;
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

#ifdef PN_AMX
    /* A prompt chunk's sixteen-row panels on the tiles (amx_takes: two
     * columns and up), for every type that has them; the last rows of a
     * piece short of sixteen go on to the code below. Taken here once, ahead
     * of the types' branches: a second call inside q6_k's branch left its
     * decode loop the same instructions in another order, and the c8i's
     * q4_k and q6_k files decoded 8-15% slower for it (CLIMB.md B6). */
    if (amx_takes(type, a->T, nb)) {
        r0 = amx_gemm(out, out_stride, r0, r1, wb, row_bytes, type, cols, a, scratch);
        if (r0 >= r1) return;
    }
#endif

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
