/* backend/avx2 — x86-64 with AVX2, FMA and F16C.
 *
 * The desktop and WSL backend. `ref` already runs everywhere and is the
 * definition of correct, so this file exists because a sixteen-core desktop
 * has five times a Pi 5's bandwidth and fifty times its arithmetic, and gcc's
 * auto-vectorisation of `ref` reaches the first but nowhere near the second.
 * Against `ref` on the same machine and the same files, decode is 1.3-1.7x
 * and prefill 8-9x. The two shapes are the same as on every other backend:
 *
 *   decode  reads every weight once and uses it once. A Ryzen 9 9950X under
 *           WSL2 reads 72.8 GB/s with tests/membw at sixteen threads and this
 *           file's gemv sustains 65.7 of it on the same file, 90%.
 *   prefill reuses each row across a whole chunk out of L1 and is bound by
 *           instructions per multiply-accumulate, so it takes every core.
 *
 * The int8 dot is `VPMADDUBSW` (u8 x s8 -> s16 pairs, *saturating*) drained
 * by `VPMADDWD` (s16 -> s32). One operand has to be unsigned, and the
 * saturation decides which:
 *
 *   q4_1  the nibbles are 0..15, so they are the unsigned side as they come
 *         out of the mask: 15*127*2 = 3810, nowhere near 32767. Nothing is
 *         widened and nothing is corrected afterwards.
 *   q8_0  the weights are signed, so |w| is the unsigned side and w's sign is
 *         pushed onto the activation with `VPSIGNB`: 128*127*2 = 32512, which
 *         just fits. The offset trick (w+128 unsigned, correct with
 *         128*sum(x)) is *wrong here* and not merely slower — 255*127*2 =
 *         64770 saturates VPMADDUBSW and silently truncates the block sum.
 *         It becomes correct only with AVX-VNNI, whose VPDPBUSD accumulates
 *         straight into int32; see the guarded path below.
 *
 * Both operands of the heavy matmuls carry a per-32 scale, so no weight is
 * ever widened to float:
 *      w[i] = wq[i]*wd + wm          x[i] = xq[i]*xd
 *      dot  = wd*xd*SUM(wq*xq) + wm*(xd*sum(xq))
 *
 * backend/avx2/CLIMB.md has every measurement quoted here and the hypotheses
 * that were tried and lost.
 */
#if !defined(__AVX2__) || !defined(__FMA__)
#error "backend avx2 needs x86-64 with AVX2 and FMA: build with -mavx2 -mfma -mf16c, or make BACKEND=ref"
#endif

#include <immintrin.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "pnf.h"
#include "kernels.h"

#define PN_PR 8   /* weight rows per prefill panel: one per accumulator lane */
#define PN_PC 4   /* columns run against a loaded panel block at once */
#define PN_PF 1024 /* bytes ahead of the decode weight stream to prefetch NTA */

/* ------------------------------------------------------------- fp16 ----- */

/* VCVTPH2PS is exact for every half including subnormals, and it quietens a
 * NaN by setting bit 22 of the widened mantissa, which is the one bit
 * pn_f16_to_f32_portable adds by hand. So this direction is bit-identical by
 * construction. */
float pn_k_f16_to_f32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

/* VCVTPS2PH with round-to-nearest-even and the default MXCSR (no FTZ) is
 * pn_f32_to_f16_portable for every finite float and for infinities. NaN is
 * the one disagreement: the hardware keeps the top nine payload bits where
 * the portable version canonicalises to 0x7E00. Real activations never arrive
 * here as NaN, so the rare case asks the portable version rather than costing
 * the common one anything. */
uint16_t pn_k_f32_to_f16(float f) {
    if (f != f) return pn_f32_to_f16_portable(f);
    return (uint16_t)_mm_extract_epi16(
        _mm256_cvtps_ph(_mm256_set1_ps(f), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), 0);
}

/* A run of fp32 to fp16. The NaN check is one compare and one movemask per
 * eight values and branches to the scalar path only when a NaN is actually
 * present, which is never on real data and always in the test. */
void pn_k_store_f16(uint16_t *dst, const float *src, uint32_t n) {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        if (_mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q))) {
            for (uint32_t j = i; j < i + 8; j++) dst[j] = pn_k_f32_to_f16(src[j]);
            continue;
        }
        _mm_storeu_si128((__m128i *)(dst + i),
                         _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    for (; i < n; i++) dst[i] = pn_k_f32_to_f16(src[i]);
}

/* --------------------------------------------------------- gemv policy -- */

/* A decode matmul reads every weight once, so it runs at whatever rate the
 * memory system feeds it, and the only question is how many readers that
 * takes. On this box the answer is "all of them, and the lever is not this
 * function". Decode tok/s on minicpm5-1b.pnf, medians of five, PN_GEMV_THREADS
 * against the pool size:
 *
 *      pool -t     1     4     6     8    12    16    24    32
 *         16      --    --  80.4  81.6  85.8  89.6    --    --
 *         24      --    --  78.0  78.4  78.8  79.0  82.3    --
 *         32    31.3  63.7  66.4  66.7  64.3  62.6  52.6  63.2
 *
 * The whole pool wins at 16 and at 24, and taking half of a 16-thread pool
 * costs 9%. The one exception is a 32-thread pool, where 8 readers read 6%
 * above 32 — but that pool's run-to-run spread is 10% against 1% at 16
 * threads, so the rule says reject, and it is rejected.
 *
 * The lever that does work is the pool itself, and it belongs to core/ rather
 * than here: 32 threads on 16 SMT cores decode at 63.2 tok/s and 16 threads
 * at 89.2, because two hardware threads sharing one core's load/store unit
 * fetch no faster than one. `-t 16` on this machine, and prefill pays 22% for
 * it (1119 -> 868) because it is compute bound and SMT does help there.
 * Telling a 32-thread pool to use 16 is not the same as having 16: nothing
 * pins a pool thread, so the OS is free to put both halves of a pair on one
 * core.
 *
 * PN_GEMV_THREADS overrides. The getenv happens once, not per matmul, and
 * n_pool is re-read every call so the first caller's pool size is not frozen
 * for the process. */
int pn_k_gemv_threads(int n_pool, int q6k_file) {
    (void)q6k_file;               /* measured on neon-dp only; here the plain policy */
    static int env = -1;
    if (env < 0) {
        const char *e = getenv("PN_GEMV_THREADS");
        env = e ? atoi(e) : 0;
    }
    int v = env > 0 ? env : n_pool;
    if (v < 1) v = 1;
    return v > n_pool ? n_pool : v;
}

/* ------------------------------------------------ activation quantiser -- */

/* A packed q4_1 byte holds weights 2k and 2k+1, so one mask and one shift of
 * a 16-byte load yield the even weights in one half of a ymm and the odd ones
 * in the other. The fused decode kernel below feeds exactly that to
 * VPMADDUBSW, so it wants the activation block in [even][odd] order too.
 * Paid for once per matmul on the single activation column and saved on every
 * one of the thousands of weight rows. T > 1 runs the panel path, which wants
 * true k order. */
int pn_k_act_deinterleave(uint32_t type, uint32_t T) {
    return type == PN_Q4_1 && T == 1;
}

/* Symmetric int8, one scale per 32 values. The rounding is written as
 * multiply, add a signed half, truncate — the same three operations in the
 * same order as backend/ref, so the two agree on the integers rather than
 * merely on the floats they come out as. */
void pn_k_quantize_row_i8(const float *x, int8_t *q, float *d, float *sum,
                          uint32_t n, int deinterleave) {
    const __m256 sgn = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
    const __m256i lo127 = _mm256_set1_epi32(-127), hi127 = _mm256_set1_epi32(127);
    uint32_t nb = n / PN_QK;
    for (uint32_t b = 0; b < nb; b++) {
        const float *v = x + (size_t)b * PN_QK;
        __m256 v0 = _mm256_loadu_ps(v),      v1 = _mm256_loadu_ps(v + 8),
               v2 = _mm256_loadu_ps(v + 16), v3 = _mm256_loadu_ps(v + 24);
        __m256 mx = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(sgn, v0), _mm256_andnot_ps(sgn, v1)),
            _mm256_max_ps(_mm256_andnot_ps(sgn, v2), _mm256_andnot_ps(sgn, v3)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float dd = _mm_cvtss_f32(m4) / 127.0f;
        float id = dd != 0.0f ? 1.0f / dd : 0.0f;
        __m256 idv = _mm256_set1_ps(id), halfp = _mm256_set1_ps(0.5f);
        #define PN_QBLK(vv)                                                    \
            _mm256_max_epi32(lo127, _mm256_min_epi32(hi127,                    \
                _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps((vv), idv),    \
                    _mm256_or_ps(halfp, _mm256_and_ps((vv), sgn))))))
        __m256i i0 = PN_QBLK(v0), i1 = PN_QBLK(v1),
                i2 = PN_QBLK(v2), i3 = PN_QBLK(v3);
        #undef PN_QBLK
        __m256i isum = _mm256_add_epi32(_mm256_add_epi32(i0, i1),
                                        _mm256_add_epi32(i2, i3));
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(isum),
                                   _mm256_extracti128_si256(isum, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        /* 32 int32 -> 32 int8. The packs are per 128-bit lane, so one
         * permute at the end puts the bytes back in k order. */
        __m256i p16a = _mm256_packs_epi32(i0, i1), p16b = _mm256_packs_epi32(i2, i3);
        __m256i p8 = _mm256_packs_epi16(p16a, p16b);
        p8 = _mm256_permutevar8x32_epi32(p8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        int8_t *qb = q + (size_t)b * PN_QK;
        if (deinterleave) {
            /* [even lanes][odd lanes]: a byte-granularity shuffle inside each
             * 128-bit half, then one permute to bring the two halves' evens
             * together and their odds together. */
            const __m256i uz = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14,
                                                1, 3, 5, 7, 9, 11, 13, 15,
                                                0, 2, 4, 6, 8, 10, 12, 14,
                                                1, 3, 5, 7, 9, 11, 13, 15);
            __m256i z = _mm256_shuffle_epi8(p8, uz);
            z = _mm256_permutevar8x32_epi32(z, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
            _mm256_storeu_si256((__m256i *)qb, z);
        } else {
            _mm256_storeu_si256((__m256i *)qb, p8);
        }
        d[b] = dd;
        sum[b] = dd * (float)_mm_cvtsi128_si32(s4);
    }
    /* n is a multiple of 32 for every matrix this engine runs */
}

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
static inline float pn_hsum128(__m128 v) {
    __m128 s = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}
static inline float pn_hsum256(__m256 v) {
    return pn_hsum128(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
}

/* 32 u8 x 32 s8 -> eight int32 partials. With AVX-VNNI this is one
 * instruction and no int16 intermediate, which is what removes the
 * saturation constraint the header comment describes; the guard is
 * compile-time, so a build without -mavxvnni pays nothing for it. */
static inline __m256i pn_dot32(__m256i wu, __m256i as) {
#ifdef __AVXVNNI__
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wu, as);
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
        r += pn_k_f16_to_f32(wd[b]) * xd[b] * (float)isum
           + pn_k_f16_to_f32(wm[b]) * xs[b];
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

/* pq gets [block][8 groups of 4 k][8 rows][4 bytes]; pd/pm get the eight
 * rows' scales side by side so one load fills the accumulator. q4_1 nibbles
 * are unpacked to unsigned bytes here, once per chunk instead of once per
 * column. The scatter of the sixty-four four-byte groups is left to the
 * compiler: a hand-written 8x8 dword transpose out of 24 AVX2 shuffles
 * measured identical (1141.0 against 1136.0 tok/s of prefill, CLIMB.md H8),
 * so packing is not where the time is. */
static void pack_panel(uint8_t *pq, uint16_t *pd, uint16_t *pm, const char *base,
                       size_t row_bytes, uint32_t cols, int q4) {
    const uint32_t nb = cols / PN_QK;
    const uint32_t qoff = q4 ? pn_q4_qoff(cols) : pn_q8_qoff(cols);
    const __m128i lom = _mm_set1_epi8(0x0F);
    for (uint32_t r = 0; r < PN_PR; r++) {
        const char *row = base + (size_t)r * row_bytes;
        const uint16_t *wd = (const uint16_t *)row;
        const uint8_t *wq = (const uint8_t *)row + qoff;
        for (uint32_t b = 0; b < nb; b++) {
            pd[b * PN_PR + r] = wd[b];
            if (q4) pm[b * PN_PR + r] = wd[nb + b];
            uint8_t blk[PN_QK];
            if (q4) {
                __m128i p = _mm_loadu_si128((const __m128i *)(wq + (size_t)b * (PN_QK / 2)));
                __m128i lo = _mm_and_si128(p, lom);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), lom);
                _mm_storeu_si128((__m128i *)blk, _mm_unpacklo_epi8(lo, hi));
                _mm_storeu_si128((__m128i *)(blk + 16), _mm_unpackhi_epi8(lo, hi));
            } else {
                memcpy(blk, wq + (size_t)b * PN_QK, PN_QK);
            }
            uint8_t *o = pq + (size_t)b * (PN_PR * PN_QK) + (size_t)r * 4;
            for (int g = 0; g < PN_QK / 4; g++)
                memcpy(o + (size_t)g * (PN_PR * 4), blk + g * 4, 4);
        }
    }
}

/* eight consecutive fp16 scales as one float vector */
static inline __m256 pn_ld8h(const uint16_t *p) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
}

/* PN_PC columns against one packed panel. q4 is a compile-time constant at
 * both call sites, so the sign ops and the min FMA exist only where they are
 * needed. */
static inline void panel_gemm(float *out, uint32_t out_stride, uint32_t r0, uint32_t nb,
                              const uint8_t *pq, const uint16_t *pd, const uint16_t *pm,
                              const pn_act8 *a, int q4) {
    const uint32_t T = a->T;
    uint32_t t = 0;
    #define PN_GRP(w, ab) (q4 ? pn_dot32((w), (ab))                            \
                              : pn_dot32(_mm256_sign_epi8((w), (w)),           \
                                         _mm256_sign_epi8((ab), (w))))
    #define PN_PANEL_BODY(NC)                                                  \
        do {                                                                   \
            const int8_t *qc[NC]; const float *dc[NC], *sc[NC];                \
            __m256 acc[NC];                                                    \
            for (int c = 0; c < (NC); c++) {                                   \
                qc[c] = a->q + (size_t)(t + c) * a->q_stride;                  \
                dc[c] = a->d + (size_t)(t + c) * a->b_stride;                  \
                sc[c] = a->s + (size_t)(t + c) * a->b_stride;                  \
                acc[c] = _mm256_setzero_ps();                                  \
            }                                                                  \
            for (uint32_t b = 0; b < nb; b++) {                                \
                const uint8_t *W = pq + (size_t)b * (PN_PR * PN_QK);           \
                __m256i wv[PN_QK / 4];                                         \
                for (int g = 0; g < PN_QK / 4; g++)                            \
                    wv[g] = _mm256_loadu_si256((const __m256i *)(W + g * (PN_PR * 4))); \
                __m256 d8 = pn_ld8h(pd + b * PN_PR);                           \
                __m256 m8 = q4 ? pn_ld8h(pm + b * PN_PR) : _mm256_setzero_ps(); \
                for (int c = 0; c < (NC); c++) {                               \
                    const int8_t *A = qc[c] + (size_t)b * PN_QK;               \
                    __m256i s = _mm256_setzero_si256();                        \
                    for (int g = 0; g < PN_QK / 4; g++) {                      \
                        int32_t av;                                            \
                        memcpy(&av, A + g * 4, 4);                             \
                        s = _mm256_add_epi32(s, PN_GRP(wv[g],                  \
                            _mm256_set1_epi32(av)));                           \
                    }                                                          \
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
    #undef PN_GRP
}

/* ------------------------------------------------------------ scratch --- */

/* [ 4 rows of quants | their interleaved fp16 scale and min ] then, on a
 * fresh cache line, one unpacked row for the leftovers after the panels. */
static inline size_t pn_panel_bytes(uint32_t widest) {
    size_t nbmax = (size_t)widest / PN_QK + 1;
    return ((size_t)PN_PR * widest + 2 * PN_PR * nbmax * sizeof(uint16_t) + 63)
           & ~(size_t)63;
}

size_t pn_k_scratch_bytes(uint32_t widest_cols) {
    return pn_panel_bytes(widest_cols) + (((size_t)widest_cols + 63) & ~(size_t)63);
}

/* ---------------------------------------------------------- int8 gemm --- */

void pn_k_gemm_i8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                  const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                  const pn_act8 *a, void *scratch) {
    if (r0 >= r1) return;
    const char *wb = (const char *)w;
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
    const uint32_t nb = cols / PN_QK;

    /* Decode: one column, so nothing can amortise an unpack — mask the
     * nibbles inside the multiply and keep the row in registers. */
    if (a->T == 1) {
        for (uint32_t r = r0; r < r1; r++) {
            const void *row = wb + (size_t)r * row_bytes;
            out[r] = q4 ? dot_q4_i8(row, cols, a->q, a->d, a->s)
                        : dot_q8_i8(row, cols, a->q, a->d);
        }
        return;
    }

    /* Prefill: repack four rows into the panel, then run every column of the
     * chunk against it. */
    uint8_t  *pq = (uint8_t *)scratch;
    uint16_t *pd = (uint16_t *)(pq + (size_t)PN_PR * cols);
    uint16_t *pm = pd + (size_t)nb * PN_PR;
    uint32_t r = r0;
    for (; r + PN_PR <= r1; r += PN_PR) {
        pack_panel(pq, pd, pm, wb + (size_t)r * row_bytes, row_bytes, cols, q4);
        if (q4) panel_gemm(out, out_stride, r, nb, pq, pd, pm, a, 1);
        else    panel_gemm(out, out_stride, r, nb, pq, pd, pm, a, 0);
    }

    /* Whatever is left over after the panels: unpack the row once and walk
     * the columns. A split that is not a multiple of four leaves at most
     * three rows here — but a vocab like LFM2.5's 64402 does, on the last
     * thread of the lm_head, so the path is real and kcheck covers it. */
    uint8_t *wbuf = (uint8_t *)scratch + pn_panel_bytes(cols);
    for (; r < r1; r++) {
        const char *row = wb + (size_t)r * row_bytes;
        const uint16_t *wd = (const uint16_t *)row;
        const uint8_t *w8;
        if (q4) { unpack_q4_row(wbuf, row, cols); w8 = wbuf; }
        else      w8 = (const uint8_t *)row + pn_q8_qoff(cols);
        for (uint32_t t = 0; t < a->T; t++) {
            const int8_t *xq = a->q + (size_t)t * a->q_stride;
            const float  *xd = a->d + (size_t)t * a->b_stride;
            const float  *xs = a->s + (size_t)t * a->b_stride;
            out[(size_t)t * out_stride + r] =
                q4 ? pn_dot_row(w8, wd, wd + nb, 1, nb, xq, xd, xs)
                   : pn_dot_row(w8, wd, NULL,    0, nb, xq, xd, NULL);
        }
    }
}

/* ------------------------------------------------------------ fp32 ------ */

/* Expand one stored row to fp32. The embedding lookup, the small f32 tensors
 * and the PN_NO_I8 fallback go through this; the big matmuls never leave
 * int8. */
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
        const uint16_t *d = row;
        const int8_t *q = (const int8_t *)row + pn_q8_qoff(n);
        for (uint32_t b = 0; b < nb; b++) {
            __m256 dv = _mm256_set1_ps(pn_k_f16_to_f32(d[b]));
            const int8_t *qb = q + (size_t)b * PN_QK;
            float *o = out + (size_t)b * PN_QK;
            for (int k = 0; k < PN_QK; k += 8)
                _mm256_storeu_ps(o + k, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(
                    _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb + k))))));
        }
        return;
    }
    case PN_Q4_1: {
        uint32_t nb = pn_nblocks(n);
        const uint16_t *d = row, *m = d + nb;
        const uint8_t *q = (const uint8_t *)row + pn_q4_qoff(n);
        uint8_t tmp[PN_QK];
        const __m128i lom = _mm_set1_epi8(0x0F);
        for (uint32_t b = 0; b < nb; b++) {
            __m256 dv = _mm256_set1_ps(pn_k_f16_to_f32(d[b]));
            __m256 mv = _mm256_set1_ps(pn_k_f16_to_f32(m[b]));
            __m128i p = _mm_loadu_si128((const __m128i *)(q + (size_t)b * (PN_QK / 2)));
            __m128i lo = _mm_and_si128(p, lom), hi = _mm_and_si128(_mm_srli_epi16(p, 4), lom);
            _mm_storeu_si128((__m128i *)tmp, _mm_unpacklo_epi8(lo, hi));
            _mm_storeu_si128((__m128i *)(tmp + 16), _mm_unpackhi_epi8(lo, hi));
            float *o = out + (size_t)b * PN_QK;
            for (int k = 0; k < PN_QK; k += 8)
                _mm256_storeu_ps(o + k, _mm256_fmadd_ps(dv, _mm256_cvtepi32_ps(
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(tmp + k)))), mv));
        }
        return;
    }
    default:
        memset(out, 0, (size_t)n * 4);   /* the loader refuses other types */
        return;
    }
}

/* fp32 dot. Four accumulators: the FMA units retire two a cycle with four
 * cycles of latency, so one chain would run at a quarter rate. */
static inline float dotf(const float *a, const float *b, uint32_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), a3);
    }
    for (; i + 8 <= n; i += 8)
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
    float s = pn_hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

/* f32 rows, or any row dequantised one at a time. Compute bound, not memory
 * bound: the dequantise is more work per byte than the dot it feeds. */
void pn_k_gemm_f32(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                   const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                   const float *x, uint32_t x_stride, uint32_t T, float *wrow) {
    const char *wb = (const char *)w;
    for (uint32_t r = r0; r < r1; r++) {
        const void *row = wb + (size_t)r * row_bytes;
        const float *wf;
        if (type == PN_F32) wf = (const float *)row;
        else { pn_k_dequant_row(wrow, row, type, cols); wf = wrow; }
        for (uint32_t t = 0; t < T; t++)
            out[(size_t)t * out_stride + r] = dotf(wf, x + (size_t)t * x_stride, cols);
    }
}

/* ------------------------------------------------------- short conv --- */

/* Eight channels at a time; see backend/neon-dp/kernels.c for the shape. The
 * taps are stored per channel, so tap j of eight consecutive channels is a
 * gather - done once per group and amortised over the chunk - after which the
 * history lives in registers and the sequence loop touches only x and out.
 * The SiLU stays scalar on the platform's expf so the floats match core's. */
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
    for (; ch + 8 <= c1; ch += 8) {
        __m256 tap[PN_K_CONV_MAX], h[PN_K_CONV_MAX];
        for (uint32_t j = 0; j < K; j++) {
            float tv[8];
            for (uint32_t l = 0; l < 8; l++) tv[l] = w[(size_t)(ch + l) * K + j];
            tap[j] = _mm256_loadu_ps(tv);
        }
        for (uint32_t r = 0; r + 1 < K; r++) h[r] = _mm256_loadu_ps(state + (size_t)r * C + ch);
        for (uint32_t t = 0; t < T; t++) {
            __m256 cur = _mm256_loadu_ps(x + (size_t)t * stride + ch);
            __m256 y = _mm256_mul_ps(tap[K - 1], cur);
            for (uint32_t r = 0; r + 1 < K; r++) y = _mm256_fmadd_ps(tap[r], h[r], y);
            float yy[8];
            _mm256_storeu_ps(yy, y);
            float *o = out + (size_t)t * C + ch;
            for (int l = 0; l < 8; l++) o[l] = yy[l] * (1.0f / (1.0f + expf(-yy[l])));
            for (uint32_t r = 0; r + 2 < K; r++) h[r] = h[r + 1];
            if (K > 1) h[K - 2] = cur;
        }
        for (uint32_t r = 0; r + 1 < K; r++) _mm256_storeu_ps(state + (size_t)r * C + ch, h[r]);
    }
    for (; ch < c1; ch++) {          /* the channels past the last group of eight */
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

/* ------------------------------------------------------ gated delta ---- */

/* See backend/kernels.h for the recurrence and backend/neon-dp/kernels.c for
 * why the shape is two long ascending passes with the accumulators in L1: on
 * a memory-bound board that walk is the whole cost, and on a desktop it is
 * small either way. Lane by lane it is backend/ref's scalar loop. */
void pn_k_delta_step(float *S, uint32_t dk, uint32_t dv,
                     const float *q, const float *k, const float *v,
                     float decay, float beta, float qscale,
                     float *out, float *kv) {
    const __m256 vdec = _mm256_set1_ps(decay);
    const uint32_t n8 = dv & ~7u;

    memset(kv, 0, (size_t)dv * sizeof(float));
    for (uint32_t i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv;
        const float ki = k[i];
        const __m256 vk = _mm256_set1_ps(ki);
        uint32_t d = 0;
        for (; d + 16 <= n8; d += 16) {
            __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(row + d),     vdec);
            __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(row + d + 8), vdec);
            _mm256_storeu_ps(row + d,     r0);
            _mm256_storeu_ps(row + d + 8, r1);
            _mm256_storeu_ps(kv + d,     _mm256_fmadd_ps(vk, r0, _mm256_loadu_ps(kv + d)));
            _mm256_storeu_ps(kv + d + 8, _mm256_fmadd_ps(vk, r1, _mm256_loadu_ps(kv + d + 8)));
        }
        for (; d < n8; d += 8) {
            __m256 r = _mm256_mul_ps(_mm256_loadu_ps(row + d), vdec);
            _mm256_storeu_ps(row + d, r);
            _mm256_storeu_ps(kv + d, _mm256_fmadd_ps(vk, r, _mm256_loadu_ps(kv + d)));
        }
        for (; d < dv; d++) { row[d] *= decay; kv[d] += ki * row[d]; }
    }

    for (uint32_t d = 0; d < dv; d++) kv[d] = (v[d] - kv[d]) * beta;
    memset(out, 0, (size_t)dv * sizeof(float));

    for (uint32_t i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv;
        const float ki = k[i], qi = q[i] * qscale;
        const __m256 vk = _mm256_set1_ps(ki), vq = _mm256_set1_ps(qi);
        uint32_t d = 0;
        for (; d + 16 <= n8; d += 16) {
            __m256 r0 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(kv + d),     _mm256_loadu_ps(row + d));
            __m256 r1 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(kv + d + 8), _mm256_loadu_ps(row + d + 8));
            _mm256_storeu_ps(row + d,     r0);
            _mm256_storeu_ps(row + d + 8, r1);
            _mm256_storeu_ps(out + d,     _mm256_fmadd_ps(vq, r0, _mm256_loadu_ps(out + d)));
            _mm256_storeu_ps(out + d + 8, _mm256_fmadd_ps(vq, r1, _mm256_loadu_ps(out + d + 8)));
        }
        for (; d < n8; d += 8) {
            __m256 r = _mm256_fmadd_ps(vk, _mm256_loadu_ps(kv + d), _mm256_loadu_ps(row + d));
            _mm256_storeu_ps(row + d, r);
            _mm256_storeu_ps(out + d, _mm256_fmadd_ps(vq, r, _mm256_loadu_ps(out + d)));
        }
        for (; d < dv; d++) { row[d] += ki * kv[d]; out[d] += qi * row[d]; }
    }
}

/* --------------------------------------------------------- attention ---- */
/*
 * The query heads that share a kv head all walk the same cache row. Reading
 * and converting it once for all of them, instead of once each, is most of
 * what makes attention cheap: VCVTPH2PS costs more than the FMA it feeds. The
 * switch makes G a literal so the accumulator array lives in registers —
 * eight of the sixteen ymm at G = 8, which is where the specialisation stops
 * and the chunked path takes over.
 */
#define PN_DOTX_BODY(G)                                                        \
    do {                                                                       \
        __m256 acc[G];                                                         \
        for (int g = 0; g < (G); g++) acc[g] = _mm256_setzero_ps();            \
        uint32_t i = 0;                                                        \
        for (; i + 8 <= n; i += 8) {                                           \
            __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i))); \
            for (int g = 0; g < (G); g++)                                      \
                acc[g] = _mm256_fmadd_ps(_mm256_loadu_ps(q + (size_t)g * qs + i), \
                                         kv, acc[g]);                          \
        }                                                                      \
        for (int g = 0; g < (G); g++) {                                        \
            float s = pn_hsum256(acc[g]);                                      \
            for (uint32_t j = i; j < n; j++)                                   \
                s += q[(size_t)g * qs + j] * pn_k_f16_to_f32(k[j]);            \
            out[g] = s;                                                        \
        }                                                                      \
    } while (0)

#define PN_AXPYX_BODY(G)                                                       \
    do {                                                                       \
        __m256 wg[G];                                                          \
        for (int g = 0; g < (G); g++) wg[g] = _mm256_set1_ps(w[g]);            \
        uint32_t i = 0;                                                        \
        for (; i + 8 <= n; i += 8) {                                           \
            __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + i))); \
            for (int g = 0; g < (G); g++) {                                    \
                float *og = o + (size_t)g * os + i;                            \
                _mm256_storeu_ps(og, _mm256_fmadd_ps(vv, wg[g], _mm256_loadu_ps(og))); \
            }                                                                  \
        }                                                                      \
        for (int g = 0; g < (G); g++)                                          \
            for (uint32_t j = i; j < n; j++)                                   \
                o[(size_t)g * os + j] += w[g] * pn_k_f16_to_f32(v[j]);         \
    } while (0)

/* Group sizes outside the switch: eights, then a four, a two and a one, so
 * the cache row — the operand that comes from DRAM, unlike the queries — is
 * walked ceil(G/8) times rather than G times. A geometry like fifteen query
 * heads over five kv heads used to read it once per head. Out of line because
 * it is cold, and because the two entry points have to stay small enough to
 * be inlined into the attention loop. */
static void dotx8(float *out, const float *q, uint32_t qs,
                  const uint16_t *k, uint32_t n) { PN_DOTX_BODY(8); }
static void dotx4(float *out, const float *q, uint32_t qs,
                  const uint16_t *k, uint32_t n) { PN_DOTX_BODY(4); }
static void dotx2(float *out, const float *q, uint32_t qs,
                  const uint16_t *k, uint32_t n) { PN_DOTX_BODY(2); }
static void dotx1(float *out, const float *q, uint32_t qs,
                  const uint16_t *k, uint32_t n) { PN_DOTX_BODY(1); }

static void scores_wide(float *out, const float *q, uint32_t qs, uint32_t G,
                        const uint16_t *k, uint32_t n) {
    uint32_t g = 0;
    for (; g + 8 <= G; g += 8) dotx8(out + g, q + (size_t)g * qs, qs, k, n);
    if (G - g >= 4) { dotx4(out + g, q + (size_t)g * qs, qs, k, n); g += 4; }
    if (G - g >= 2) { dotx2(out + g, q + (size_t)g * qs, qs, k, n); g += 2; }
    if (g < G)        dotx1(out + g, q + (size_t)g * qs, qs, k, n);
}

static void axpyx8(float *o, uint32_t os, const float *w,
                   const uint16_t *v, uint32_t n) { PN_AXPYX_BODY(8); }
static void axpyx4(float *o, uint32_t os, const float *w,
                   const uint16_t *v, uint32_t n) { PN_AXPYX_BODY(4); }
static void axpyx2(float *o, uint32_t os, const float *w,
                   const uint16_t *v, uint32_t n) { PN_AXPYX_BODY(2); }
static void axpyx1(float *o, uint32_t os, const float *w,
                   const uint16_t *v, uint32_t n) { PN_AXPYX_BODY(1); }

static void accum_wide(float *o, uint32_t os, uint32_t G, const float *w,
                       const uint16_t *v, uint32_t n) {
    uint32_t g = 0;
    for (; g + 8 <= G; g += 8) axpyx8(o + (size_t)g * os, os, w + g, v, n);
    if (G - g >= 4) { axpyx4(o + (size_t)g * os, os, w + g, v, n); g += 4; }
    if (G - g >= 2) { axpyx2(o + (size_t)g * os, os, w + g, v, n); g += 2; }
    if (g < G)        axpyx1(o + (size_t)g * os, os, w + g, v, n);
}

/* one score per query head, against one cache row */
void pn_k_attn_scores(float *out, const float *q, uint32_t qs, uint32_t G,
                      const uint16_t *k, uint32_t n) {
    switch (G) {
    case 8:  PN_DOTX_BODY(8);  return;
    case 4:  PN_DOTX_BODY(4);  return;
    case 3:  PN_DOTX_BODY(3);  return;
    case 2:  PN_DOTX_BODY(2);  return;
    case 1:  PN_DOTX_BODY(1);  return;
    default: scores_wide(out, q, qs, G, k, n);
    }
}

void pn_k_attn_accum(float *o, uint32_t os, uint32_t G, const float *w,
                     const uint16_t *v, uint32_t n) {
    switch (G) {
    case 8:  PN_AXPYX_BODY(8);  return;
    case 4:  PN_AXPYX_BODY(4);  return;
    case 3:  PN_AXPYX_BODY(3);  return;
    case 2:  PN_AXPYX_BODY(2);  return;
    case 1:  PN_AXPYX_BODY(1);  return;
    default: accum_wide(o, os, G, w, v, n);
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

/* No vector exponential here: the scalar loop the core used to run, sum in
 * double so that this backend and the reference agree exactly. */
void pn_k_softmax_row(float *x, uint32_t n, float mx) {
    double sum = 0;
    for (uint32_t i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float inv = (float)(1.0 / sum);
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
}
