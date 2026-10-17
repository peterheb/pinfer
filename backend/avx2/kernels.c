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
int pn_k_gemv_threads(int n_pool, uint32_t main_type) {
    (void)main_type;              /* measured on neon-dp only; here the plain policy */
    static int env = -1;
    if (env < 0) {
        const char *e = getenv("PN_GEMV_THREADS");
        env = e ? atoi(e) : 0;
    }
    int v = env > 0 ? env : n_pool;
    if (v < 1) v = 1;
    return v > n_pool ? n_pool : v;
}

/* A static split: whether a desktop's cores are fed unequally at decode has
 * not been measured, and a claim costs a call per claim. */
size_t pn_k_claim_bytes(void) { return 0; }

/* 128 columns, the most core/ allows (PN_CHUNK), at every width. The panel's
 * repack is spread over twice the columns and Zen 5's 1 MB L2 still holds a
 * 128-column chunk of the widest activations this tree ships. On the 9950X,
 * 128 against 64, a 512-token prompt, same binary A B A B: prefill -4.7 to
 * -9.2% of ms on six files at widths 3584-8192, and -1.0 to -8.7% on four
 * wider ones up to 12800 (backend/avx2/CLIMB.md, 2026-09-24, K1). Unlike
 * neon-dp's there is no width past which it turns over. */
uint32_t pn_k_chunk(uint32_t widest) { (void)widest; return 128; }

/* 1 ms, the Pi 5's. On the 9950X under WSL2 at sixteen threads, 0.2-0.3 ms
 * made a 512-token prompt 7-20% faster, and 0.15 ms made decode 22-26%
 * slower on the small files: both are the idle tails of the prefill and
 * decode matmuls, whose static row split leaves the early finishers waiting
 * 0.1-1 ms (at sixteen threads, not at eight or four, where neither effect
 * appears). A 0.25 ms budget sat 1.7x above that cliff on one box, and the
 * cliff is set by how long those tails are and what a park costs, neither
 * of which this file can know on a slower x86, so the budget that is known
 * not to cost decode anywhere stays (backend/avx2/CLIMB.md, 2026-09-24,
 * "The spin, re-measured"). */
double pn_k_spin_ms(void) { return 1.0; }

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
#define PN_PACK_SLOT(g0) (pq + (size_t)(g0) * (PN_PR * 4) + (size_t)r * 4)

/* one 32-weight block's unsigned bytes into the panel's eight groups */
static inline void pack_blk(uint8_t *pq, uint32_t r, uint32_t b, const uint8_t *blk) {
    uint8_t *o = PN_PACK_SLOT(b * (PN_QK / 4));
    for (int g = 0; g < PN_QK / 4; g++)
        memcpy(o + (size_t)g * (PN_PR * 4), blk + g * 4, 4);
}

static void pack_row_q8(uint8_t *pq, float *pd, const char *row,
                        uint32_t cols, uint32_t r) {
    const uint16_t *wd = (const uint16_t *)row;
    const uint8_t *wq = (const uint8_t *)row + pn_q8_qoff(cols);
    for (uint32_t b = 0; b < cols / PN_QK; b++) {
        pd[b * PN_PR + r] = pn_k_f16_to_f32(wd[b]);
        pack_blk(pq, r, b, wq + (size_t)b * PN_QK);
    }
}

/* a packed q4_1 byte holds weights 2k and 2k+1, so the unpack interleaves */
static void pack_row_q41(uint8_t *pq, float *pd, float *pm, const char *row,
                         uint32_t cols, uint32_t r, int deint) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = (const uint16_t *)row;
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    const __m128i lom = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < nb; b++) {
        uint8_t blk[PN_QK];
        pd[b * PN_PR + r] = pn_k_f16_to_f32(wd[b]);
        pm[b * PN_PR + r] = pn_k_f16_to_f32(wd[nb + b]);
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
        pack_blk(pq, r, b, blk);
    }
}

/* q4_0: ggml's nibbles are already k order, so the two masked halves ARE
 * k = 0..15 and 16..31 and there is no interleave; the min is -8d, computed
 * once per block per panel rather than read per block. */
static void pack_row_q40(uint8_t *pq, float *pd, float *pm, const char *row,
                         uint32_t cols, uint32_t r) {
    const uint16_t *wd = (const uint16_t *)row;
    const uint8_t *wq = (const uint8_t *)row + pn_q40_qoff(cols);
    const __m128i lom = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < cols / PN_QK; b++) {
        uint8_t blk[PN_QK];
        float d = pn_k_f16_to_f32(wd[b]);
        pd[b * PN_PR + r] = d;
        pm[b * PN_PR + r] = -8.0f * d;
        __m128i p = _mm_loadu_si128((const __m128i *)(wq + (size_t)b * (PN_QK / 2)));
        _mm_storeu_si128((__m128i *)blk, _mm_and_si128(p, lom));
        _mm_storeu_si128((__m128i *)(blk + 16),
                         _mm_and_si128(_mm_srli_epi16(p, 4), lom));
        pack_blk(pq, r, b, blk);
    }
}

/* q4_k: the low nibbles of a 32-byte group are sub-block 2j and the high ones
 * 2j+1, both already in k order. The header goes through core/pnf.h's scalar
 * pn_q4k_scale_min rather than the decode dot's shuffle: this runs once per
 * row per chunk where the dot runs once per row per column, and the eight
 * results are wanted as eight separate floats rather than one vector. */
static void pack_row_q4k(uint8_t *pq, float *pd, float *pm, const char *row,
                         uint32_t cols, uint32_t r) {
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
            pd[b * PN_PR + r] = d * (float)sv;
            pm[b * PN_PR + r] = -dm * (float)mv;   /* the panel adds m*xs */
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
            pack_blk(pq, r, b, blk);
        }
    }
}

/* q6_k: the quants at 0..63, unsigned, and one scale per SIXTEEN weights, so
 * the unit is four groups rather than eight and pd is twice as long. The -32
 * is not here — it is on the activation side; see dot_q6k_i8. */
static void pack_row_q6k(uint8_t *pq, float *pd, const char *row,
                         uint32_t cols, uint32_t r) {
    const unsigned char *blk = (const unsigned char *)row;
    const __m256i m4 = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30);
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++, blk += PN_Q6K_BB) {
        float d = pn_k_f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8)));
        const signed char *s8 = (const signed char *)(blk + 192);
        for (int u = 0; u < 16; u++)
            pd[(size_t)(sb * 16 + (uint32_t)u) * PN_PR + r] = d * (float)s8[u];
        for (int h = 0; h < 2; h++) {
            __m256i V[4];
            { PN_Q6K_LOAD(h); PN_Q6K_RUNS(V); }
            for (int j = 0; j < 4; j++) {
                uint8_t bk[PN_QK];
                _mm256_storeu_si256((__m256i *)bk, V[j]);
                pack_blk(pq, r, sb * 8 + (uint32_t)(4 * h + j), bk);
            }
        }
    }
}

static void pack_panel(uint8_t *pq, float *pd, float *pm, const char *base,
                       size_t row_bytes, uint32_t type, uint32_t cols, int deint) {
    for (uint32_t r = 0; r < PN_PR; r++) {
        const char *row = base + (size_t)r * row_bytes;
        switch (type) {
        case PN_Q4_1: pack_row_q41(pq, pd, pm, row, cols, r, deint); break;
        case PN_Q4_0: pack_row_q40(pq, pd, pm, row, cols, r); break;
        case PN_Q4_K: pack_row_q4k(pq, pd, pm, row, cols, r); break;
        case PN_Q6_K: pack_row_q6k(pq, pd, row, cols, r);     break;
        default:      pack_row_q8(pq, pd, row, cols, r);      break;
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
 * VNNI has no int16 stage to exploit, so the guarded path keeps the shape it
 * had: VPDPBUSD accumulates into int32 by itself and is one op per group. */
static inline __m256i pn_blk_nib(const __m256i *wv, const int8_t *A) {
#ifdef __AVXVNNI__
    __m256i s = _mm256_setzero_si256();
    for (int g = 0; g < PN_QK / 4; g++)
        s = _mm256_dpbusd_avx_epi32(s, wv[g], pn_bc4(A + g * 4));
    return s;
#else
    __m256i p = _mm256_maddubs_epi16(wv[0], pn_bc4(A));
    for (int g = 1; g < PN_QK / 4; g++)
        p = _mm256_add_epi16(p, _mm256_maddubs_epi16(wv[g], pn_bc4(A + g * 4)));
    return _mm256_madd_epi16(p, _mm256_set1_epi16(1));
#endif
}

/* The same for one of q6_k's 16-weight units, seeded with its activation
 * bias. Its quants reach 63, so a VPMADDUBSW lane reaches 2*63*127 = 16002
 * and only TWO of them fit in an int16 (32004 < 32767): two pairs, two
 * VPMADDWD, and the seed folds into one of the two int32 adds. Sixteen ops a
 * 32-weight block become thirteen. */
static inline __m256i pn_unit_q6(const __m256i *wv, const int8_t *A, __m256i seed) {
#ifdef __AVXVNNI__
    for (int g = 0; g < 4; g++)
        seed = _mm256_dpbusd_avx_epi32(seed, wv[g], pn_bc4(A + g * 4));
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
 * and 2*128*127 = 32512 already fills an int16 lane on its own. */
static inline void panel_gemm(float *out, uint32_t out_stride, uint32_t r0, uint32_t nb,
                              const uint8_t *pq, const float *pd, const float *pm,
                              const pn_act8 *a, int q4) {
    const uint32_t T = a->T;
    uint32_t t = 0;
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
                __m256 d8 = _mm256_loadu_ps(pd + b * PN_PR);                   \
                __m256 m8 = q4 ? _mm256_loadu_ps(pm + b * PN_PR)               \
                               : _mm256_setzero_ps();                          \
                for (int c = 0; c < (NC); c++) {                               \
                    const int8_t *A = qc[c] + (size_t)b * PN_QK;               \
                    __m256i s;                                                 \
                    if (q4) s = pn_blk_nib(wv, A);                             \
                    else {                                                     \
                        s = _mm256_setzero_si256();                            \
                        for (int g = 0; g < PN_QK / 4; g++) {                  \
                            __m256i av = pn_bc4(A + g * 4);                    \
                            s = _mm256_add_epi32(s, pn_dot32(                  \
                                _mm256_sign_epi8(wv[g], wv[g]),                \
                                _mm256_sign_epi8(av, wv[g])));                 \
                        }                                                      \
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

/* ------------------------------------------------------------ scratch --- */

/* [ 8 rows of quants | their interleaved fp32 scale and min ], then on a
 * fresh cache line one unpacked row for the leftovers after the panels, then
 * q6_k's activation-bias table.
 *
 * The scale run is sized for q6_k's unit of sixteen weights, which is twice
 * as many slots as the other four types' thirty-two need; their `pm` fits in
 * the same allocation. */
static inline size_t pn_panel_bytes(uint32_t widest) {
    size_t numax = (size_t)widest / 16 + 1;
    return ((size_t)PN_PR * widest + 2 * PN_PR * numax * sizeof(float) + 63)
           & ~(size_t)63;
}

/* Columns of one prefill chunk whose activation bias the scratch holds at
 * once. pn_k_chunk above asks for 128 columns, so the gemm below never tiles;
 * it loops anyway so that nothing in core/ can make this file read past its
 * buffer. */
#define PN_BT 128

static inline size_t pn_bias_bytes(uint32_t widest) {
    return (((size_t)PN_BT * ((size_t)widest / 16 + 1) * sizeof(int32_t)) + 63)
           & ~(size_t)63;
}

size_t pn_k_scratch_bytes(uint32_t widest_cols) {
    return pn_panel_bytes(widest_cols) + (((size_t)widest_cols + 63) & ~(size_t)63)
         + pn_bias_bytes(widest_cols);
}

/* ---------------------------------------------------------- int8 gemm --- */

/* `panel`: the prefill panel at every T, T = 1 included (pn_k_gemm_i8_panel);
 * then q4_1's activations are [evens][odds] wherever pn_k_act_deinterleave
 * said so, and the panel and the leftover rows read them that way. */
static void gemm_i8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                    const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                    const pn_act8 *a, void *scratch, int panel) {
    if (r0 >= r1) return;
    const int deint = pn_k_act_deinterleave(type, a->T);
    const char *wb = (const char *)w;
    const int q4 = (type != PN_Q8_0);      /* unsigned nibbles and a min term */
    const uint32_t nb = cols / PN_QK;

    uint8_t *pq = (uint8_t *)scratch;
    float   *pd = (float *)(pq + (size_t)PN_PR * cols);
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
            for (; r + PN_PR <= r1; r += PN_PR) {
                pack_panel(pq, pd6, NULL, wb + (size_t)r * row_bytes,
                           row_bytes, PN_Q6_K, cols, 0);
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

    /* Prefill: repack eight rows into the panel, then run every column of the
     * chunk against it. */
    float *pm = pd + (size_t)nb * PN_PR;
    uint32_t r = r0;
    for (; r + PN_PR <= r1; r += PN_PR) {
        pack_panel(pq, pd, pm, wb + (size_t)r * row_bytes, row_bytes, type, cols, deint);
        if (q4) panel_gemm(out, out_stride, r, nb, pq, pd, pm, a, 1);
        else    panel_gemm(out, out_stride, r, nb, pq, pd, pm, a, 0);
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

void pn_k_gemm_i8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                  const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                  const pn_act8 *a, void *scratch) {
    gemm_i8(out, out_stride, r0, r1, w, row_bytes, type, cols, a, scratch, 0);
}

/* A prompt position: the panel, whose answer for a column does not depend on
 * how many came with it, where the decode dots above add a row's blocks four
 * to a vector and fold them at the end (backend/kernels.h, pn_ctx's
 * panel_order). The decode dots stay as they were: avx2 is exempt from ref's
 * order there while backend/avx2/CLIMB.md "One order" is open. */
void pn_k_gemm_i8_panel(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                        const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                        const pn_act8 *a, void *scratch) {
    gemm_i8(out, out_stride, r0, r1, w, row_bytes, type, cols, a, scratch, 1);
}

/* The head's scattered rows, one at a time through the gemm. */
void pn_k_gemv_rows(float *out, const int32_t *rows, uint32_t n,
                    const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                    const pn_act8 *a, void *scratch) {
    for (uint32_t i = 0; i < n; i++)
        pn_k_gemm_i8(out, 0, (uint32_t)rows[i], (uint32_t)rows[i] + 1, w, row_bytes,
                     type, cols, a, scratch);
}

/* ------------------------------------------------------------ fp32 ------ */

/* Expand one stored row to fp32. The embedding lookup, the small f32 tensors
 * and the PN_NO_I8 fallback go through this; the big matmuls never leave
 * int8. */
void pn_k_dequant_row(float *out, const void *row, uint32_t type, uint32_t n) {
    /* Bit-identical to the scalar loops these replace, which is not free: with
     * -ffp-contract=fast gcc fuses q4_k's `ds*nib - ms` into one VFMSUB (four
     * of them in the object file of the version before this one) and leaves
     * q4_0's `(nib - 8) * d` as a separate VSUBSS and VMULSS, because that one
     * is not an FMA shape. So q4_k gets _mm256_fmsub_ps and q4_0 gets a
     * subtract and a multiply, and the PN_NO_I8 logits do not move. */
    if (type == PN_Q4_0) {
        /* ggml's order: byte j of a block holds weights j and j+16, so the two
         * masked halves store straight, biased by -8. */
        uint32_t nb = pn_nblocks(n);
        const uint16_t *d = row;
        const uint8_t *q = (const uint8_t *)row + pn_q40_qoff(n);
        const __m128i lom = _mm_set1_epi8(0x0F);
        const __m256 eight = _mm256_set1_ps(8.0f);
        uint8_t tmp[PN_QK];
        for (uint32_t b = 0; b < nb; b++) {
            __m256 dv = _mm256_set1_ps(pn_k_f16_to_f32(d[b]));
            __m128i p = _mm_loadu_si128((const __m128i *)(q + (size_t)b * (PN_QK / 2)));
            _mm_storeu_si128((__m128i *)tmp, _mm_and_si128(p, lom));
            _mm_storeu_si128((__m128i *)(tmp + 16),
                             _mm_and_si128(_mm_srli_epi16(p, 4), lom));
            float *o = out + (size_t)b * PN_QK;
            for (int k = 0; k < PN_QK; k += 8)
                _mm256_storeu_ps(o + k, _mm256_mul_ps(_mm256_sub_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                        _mm_loadl_epi64((const __m128i *)(tmp + k)))), eight), dv));
        }
        return;
    }
    if (type == PN_Q6_K) {
        /* the same unpack the dot uses, with the -32 back in the weights
         * where a dequantised row wants it, and the scale of output i is
         * scales[i/16] — two per 32-weight vector. */
        const unsigned char *blk = row;
        const __m256i m4 = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30);
        const __m256i b32 = _mm256_set1_epi8(32);
        int8_t tmp[PN_QK];
        for (uint32_t sb = 0; sb < pn_nsuper(n); sb++, blk += PN_Q6K_BB) {
            float d = pn_k_f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8)));
            const signed char *s8 = (const signed char *)(blk + 192);
            for (int h = 0; h < 2; h++) {
                __m256i V[4];
                { PN_Q6K_LOAD(h); PN_Q6K_RUNS(V); }
                for (int j = 0; j < 4; j++) {
                    _mm256_storeu_si256((__m256i *)tmp,
                                        _mm256_sub_epi8(V[j], b32));
                    float *o = out + (size_t)sb * PN_QK_K + 128 * h + 32 * j;
                    __m256 da = _mm256_set1_ps(d * (float)s8[8 * h + 2 * j]);
                    __m256 db = _mm256_set1_ps(d * (float)s8[8 * h + 2 * j + 1]);
                    for (int k = 0; k < PN_QK; k += 8)
                        _mm256_storeu_ps(o + k, _mm256_mul_ps(k < 16 ? da : db,
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                _mm_loadl_epi64((const __m128i *)(tmp + k))))));
                }
            }
        }
        return;
    }
    if (type == PN_Q4_K) {
        const unsigned char *b = row;
        const __m128i lom = _mm_set1_epi8(0x0F);
        uint8_t tmp[PN_QK];
        for (uint32_t sb = 0; sb < pn_nsuper(n); sb++, b += PN_Q4K_BB) {
            float d  = pn_k_f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
            float dm = pn_k_f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
            for (int s = 0; s < 8; s++) {
                int sc, mn;
                pn_q4k_scale_min(b + 4, s, &sc, &mn);
                const unsigned char *q = b + 16 + 32 * (s / 2);
                __m256 ds = _mm256_set1_ps(d * (float)sc);
                __m256 ms = _mm256_set1_ps(dm * (float)mn);
                __m128i p0 = _mm_loadu_si128((const __m128i *)q);
                __m128i p1 = _mm_loadu_si128((const __m128i *)(q + 16));
                if (s & 1) {
                    p0 = _mm_and_si128(_mm_srli_epi16(p0, 4), lom);
                    p1 = _mm_and_si128(_mm_srli_epi16(p1, 4), lom);
                } else {
                    p0 = _mm_and_si128(p0, lom);
                    p1 = _mm_and_si128(p1, lom);
                }
                _mm_storeu_si128((__m128i *)tmp, p0);
                _mm_storeu_si128((__m128i *)(tmp + 16), p1);
                float *o = out + (size_t)sb * PN_QK_K + 32 * s;
                for (int k = 0; k < PN_QK; k += 8)
                    _mm256_storeu_ps(o + k, _mm256_fmsub_ps(ds,
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                            _mm_loadl_epi64((const __m128i *)(tmp + k)))), ms));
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

/*
 * exp(x) for x <= 0, eight lanes: backend/neon-dp's pn_k_exp4 with the same
 * constants in the same order. Cody-Waite reduction x = n*ln2 + r with ln2
 * split in two, a degree-6 Taylor on r in [-ln2/2, ln2/2] (the next term is
 * one ulp at the end of the range), the exponent pasted on; 1.2e-7 relative
 * from expf over [-87, 0]. The clamp is written max(-87, x) because VMAXPS
 * returns its SECOND operand when either is NaN, so this way round a NaN
 * comes through, as VMAXQ lets it on ARM. Only non-positive arguments: the
 * SiLU below reflects the negative half, and the softmax subtracts the row's
 * maximum first.
 */
static inline __m256 pn_exp8(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-87.0f), x);
    __m256 nf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(nf, _mm256_set1_ps(0.693145751953125f), x);
    r = _mm256_fnmadd_ps(nf, _mm256_set1_ps(1.42860676533018694e-06f), r);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(nf),
                                                   _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

/* x * sigmoid(x), eight lanes: neon-dp's silu4. With e = exp(-|x|) the
 * sigmoid is 1/(1+e) for x >= 0 and e/(1+e) below, so one exponential and a
 * select cover both halves and exp never sees a positive argument; the
 * factor is clamped at -88 so the negative tail reads ~1e-36 rather than
 * growing again where exp stops shrinking. -0.0f is not less than zero and
 * comes back -0.0f. tests/kcheck: 2.3e-7 relative at worst, silu specials
 * 6.8e-8. */
static inline __m256 pn_silu8(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 xc  = _mm256_max_ps(_mm256_set1_ps(-88.0f), x);
    __m256 e   = pn_exp8(_mm256_or_ps(xc, _mm256_set1_ps(-0.0f)));   /* -|xc| */
    __m256 num = _mm256_blendv_ps(one, e, _mm256_cmp_ps(xc, _mm256_setzero_ps(), _CMP_LT_OQ));
    return _mm256_div_ps(_mm256_mul_ps(xc, num), _mm256_add_ps(one, e));
}

/* the same silu for a lane on its own, so a channel past the last group of
 * eight gets the answer it would have had inside one */
static inline float pn_silu1(float x) {
    float t[8] = { x, 0, 0, 0, 0, 0, 0, 0 };
    _mm256_storeu_ps(t, pn_silu8(_mm256_loadu_ps(t)));
    return t[0];
}

/* a = silu(a) * b, the tail through a zero-padded vector so that where
 * pn_parallel_for cuts the run does not change a bit. Scalar expf and its
 * divide are 1.42 ns an element on this core. On the 9950X, a 512-token
 * prompt: prefill -5.2% of ms on Qwen3.5-0.8B (whose conv SiLU below is the
 * same function) and -3.1% on MiniCPM5-1B (backend/avx2/CLIMB.md,
 * 2026-09-24, S1). */
void pn_k_swiglu(float *a, const float *b, uint32_t n) {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(a + i, _mm256_mul_ps(pn_silu8(_mm256_loadu_ps(a + i)),
                                              _mm256_loadu_ps(b + i)));
    if (i < n) {
        float t[8] = { 0 }, u[8] = { 0 };
        for (uint32_t j = 0; i + j < n; j++) { t[j] = a[i + j]; u[j] = b[i + j]; }
        _mm256_storeu_ps(t, _mm256_mul_ps(pn_silu8(_mm256_loadu_ps(t)), _mm256_loadu_ps(u)));
        for (uint32_t j = 0; i + j < n; j++) a[i + j] = t[j];
    }
}

/*
 * erf(z), eight lanes: backend/neon-dp's erf4, the same (5,5) rational
 * z*P(z^2)/Q(z^2) fitted minimax on [0, 3.9192059] with the same constants,
 * FMA Horner and one VDIVPS. Past 3.9192059 erff itself rounds to 1, so the
 * answer there is +-1 by a select rather than the rational's 0.99999994;
 * NaN fails the compare and comes through. The fp32 evaluation is 3.84e-7
 * from erf at worst (neon-dp's exhaustive sweep of the same arithmetic),
 * and through gelu that is scaled by x/2: tests/kcheck reads 2.43e-7 of
 * x*b/2 against a bound of 6e-7. Scalar erff is 3.95 ns an element on this
 * core (22 cycles); this is the whole of pn_k_geglu's cost on Spark.
 */
static inline __m256 pn_erf8(__m256 z) {
    const __m256 sgn = _mm256_set1_ps(-0.0f);
    __m256 t = _mm256_mul_ps(z, z);
    __m256 p = _mm256_set1_ps(2.050024970e-06f);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(2.845951194e-04f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(3.758504464e-03f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(5.272922157e-02f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.902540957e-01f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.128379226e+00f));
    __m256 q = _mm256_set1_ps(3.807507288e-05f);
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(1.160507130e-03f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(1.495621507e-02f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(1.140461536e-01f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(5.019414441e-01f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(1.0f));
    __m256 r = _mm256_div_ps(_mm256_mul_ps(z, p), q);
    __m256 one = _mm256_or_ps(_mm256_and_ps(z, sgn), _mm256_set1_ps(1.0f));
    __m256 big = _mm256_cmp_ps(_mm256_andnot_ps(sgn, z),
                               _mm256_set1_ps(3.9192059040069580078125f), _CMP_GE_OQ);
    return _mm256_blendv_ps(r, one, big);
}

/* gelu(x) * b, eight lanes: ref's expression with pn_erf8 in place of erff */
static inline __m256 pn_geglu8(__m256 x, __m256 b) {
    __m256 s = _mm256_add_ps(_mm256_set1_ps(1.0f),
                             pn_erf8(_mm256_mul_ps(x, _mm256_set1_ps(0.70710678118654752f))));
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), s), b);
}

/* a = gelu(a) * b, with the tail through a zero-padded vector so that where
 * pn_parallel_for cuts the run does not change a bit. On the 9950X a
 * 512-token Spark-X2.5-1.7B prefill is -2.5 to -2.9% of ms with it, and the
 * paired nll is indistinguishable (backend/avx2/CLIMB.md, 2026-09-24, G1). */
void pn_k_geglu(float *a, const float *b, uint32_t n) {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(a + i, pn_geglu8(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    if (i < n) {
        float t[8] = { 0 }, u[8] = { 0 };
        for (uint32_t j = 0; i + j < n; j++) { t[j] = a[i + j]; u[j] = b[i + j]; }
        _mm256_storeu_ps(t, pn_geglu8(_mm256_loadu_ps(t), _mm256_loadu_ps(u)));
        for (uint32_t j = 0; i + j < n; j++) a[i + j] = t[j];
    }
}

/* gelu_tanh(x) * b, eight lanes: neon-dp's geglu_tanh4 (its comment has the
 * derivation). x*sigmoid(z), z = 2u = x*(2k + 2k*0.044715*x^2), on
 * pn_silu8's reflected sigmoid, x clamped at -11 so the negative tail reads
 * zero. The max is written (-11, x) so that a NaN comes through. */
static inline __m256 pn_geglu_tanh8(__m256 x, __m256 b) {
    const __m256 one = _mm256_set1_ps(1.0f);
    x = _mm256_max_ps(_mm256_set1_ps(-11.0f), x);
    __m256 z   = _mm256_mul_ps(x, _mm256_fmadd_ps(_mm256_mul_ps(x, x),
                                                  _mm256_set1_ps(0.0713548162726009f),
                                                  _mm256_set1_ps(1.5957691216057308f)));
    __m256 e   = pn_exp8(_mm256_or_ps(z, _mm256_set1_ps(-0.0f)));    /* -|z| */
    __m256 num = _mm256_blendv_ps(one, e, _mm256_cmp_ps(z, _mm256_setzero_ps(), _CMP_LT_OQ));
    return _mm256_mul_ps(_mm256_div_ps(_mm256_mul_ps(x, num), _mm256_add_ps(one, e)), b);
}

/* a = gelu_tanh(a) * b, the tail through a zero-padded vector as above.
 * EmbeddingGemma 2 on the 9950X, `pinfer embed` over 517 tokens: see
 * backend/avx2/CLIMB.md, 2026-10-08. */
/* cap * tanh(x / cap), eight lanes: neon-dp's softcap4, line for line. */
static inline __m256 pn_softcap8(__m256 x, __m256 cap, __m256 inv) {
    const __m256 one = _mm256_set1_ps(1.0f), sign = _mm256_set1_ps(-0.0f);
    __m256 u = _mm256_mul_ps(x, inv), a = _mm256_andnot_ps(sign, u);
    __m256 e = pn_exp8(_mm256_mul_ps(a, _mm256_set1_ps(-2.0f)));
    __m256 big = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    __m256 a2 = _mm256_mul_ps(a, a);
    __m256 p = _mm256_set1_ps(-17.0f / 315.0f);
    p = _mm256_fmadd_ps(p, a2, _mm256_set1_ps(2.0f / 15.0f));
    p = _mm256_fmadd_ps(p, a2, _mm256_set1_ps(-1.0f / 3.0f));
    __m256 small = _mm256_fmadd_ps(_mm256_mul_ps(a, a2), p, a);
    __m256 t = _mm256_blendv_ps(big, small, _mm256_cmp_ps(a, _mm256_set1_ps(0.125f), _CMP_LT_OQ));
    t = _mm256_or_ps(t, _mm256_and_ps(sign, u));
    return _mm256_mul_ps(cap, t);
}

void pn_k_softcap(float *x, uint32_t n, float cap) {
    __m256 c = _mm256_set1_ps(cap), inv = _mm256_set1_ps(1.0f / cap);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, pn_softcap8(_mm256_loadu_ps(x + i), c, inv));
    if (i < n) {
        float t[8] = { 0 };
        for (uint32_t j = 0; i + j < n; j++) t[j] = x[i + j];
        _mm256_storeu_ps(t, pn_softcap8(_mm256_loadu_ps(t), c, inv));
        for (uint32_t j = 0; i + j < n; j++) x[i + j] = t[j];
    }
}

void pn_k_geglu_tanh(float *a, const float *b, uint32_t n) {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(a + i, pn_geglu_tanh8(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    if (i < n) {
        float t[8] = { 0 }, u[8] = { 0 };
        for (uint32_t j = 0; i + j < n; j++) { t[j] = a[i + j]; u[j] = b[i + j]; }
        _mm256_storeu_ps(t, pn_geglu_tanh8(_mm256_loadu_ps(t), _mm256_loadu_ps(u)));
        for (uint32_t j = 0; i + j < n; j++) a[i + j] = t[j];
    }
}

/* Eight channels at a time; see backend/neon-dp/kernels.c for the shape. The
 * taps are stored per channel, so tap j of eight consecutive channels is a
 * gather - done once per group and amortised over the chunk - after which the
 * history lives in registers and the sequence loop touches only x and out.
 * The SiLU is pn_k_swiglu's, as backend/kernels.h asks. */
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
            _mm256_storeu_ps(out + (size_t)t * C + ch, pn_silu8(y));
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
            out[(size_t)t * C + ch] = pn_silu1(y);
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
static void delta_step(float *S, uint32_t dk, uint32_t dv,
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

/* ------------------------------------------- attention over a run of positions */
/*
 * The two entry points above are called once per cached position. Over a
 * whole run the kernel can choose its own traversal, which matters most for
 * the image towers' encoder block (core/forward.c): sixteen columns of one
 * head against every patch of the picture, 2,394 of them for Gemma 4 at its
 * default budget. There the per-position pair does two things badly on top
 * of the conversion it repeats per call:
 *
 *   - the accumulate loads and stores the whole sixteen-row output block once
 *     per position, so it runs against the store port, and on a tower whose
 *     rows sit 4 KB apart (Qwen3.5-2B and 4B, 16 heads of 64) the sixteen rows
 *     share one L1 set and it falls to 1.8 GMAC/s a core on an N95;
 *   - the scores fold every (row, position) on its own with a horizontal add.
 *
 * So, as backend/neon-dp does: a run of K or V rows is converted to fp32 once
 * into a stack buffer, the queries are packed beside it, and register tiles
 * work from both. Every output element takes the same FMAs on the same
 * operands in the same order as the per-position pair, and every score is
 * folded as pn_hsum256 folds it, so the bits are the same (tests/kcheck
 * compares them). Eight rows and up, as on neon-dp: a decode token reads its
 * cache from DRAM once, and a conversion pass breaks that stream.
 */
#define PN_ATT_KB 16      /* KB of K or V rows converted at a time: L1 is 32 KB */

#ifndef PN_SC_R
#define PN_SC_R 3         /* rows of a scores tile, against four positions */
#endif
#ifndef PN_AC_R
#define PN_AC_R 4         /* rows of an accumulate tile, against 16 lanes */
#endif

static void scores_n_pos(float *out, uint32_t os, const float *q, uint32_t qs,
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

static void accum_n_pos(float *o, uint32_t os, uint32_t G,
                        const float *w, uint32_t ws,
                        const uint16_t *v, uint32_t vs,
                        uint32_t n, uint32_t hd) {
    for (uint32_t j = 0; j < n; j++) {
        float wr[16];    /* core caps the group at PN_MAX_GROUP = 16 */
        for (uint32_t g = 0; g < G; g++) wr[g] = w[(size_t)g * ws + j];
        pn_k_attn_accum(o, os, G, wr, v + (size_t)j * vs, hd);
    }
}

/* Four 8-lane accumulators to four sums, each folded exactly as pn_hsum256
 * folds one: z = lo + hi, then (z0 + z2) + (z1 + z3). */
static inline __m128 pn_hsum256x4(__m256 a, __m256 b, __m256 c, __m256 d) {
    __m128 za = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    __m128 zb = _mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1));
    __m128 zc = _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps(c, 1));
    __m128 zd = _mm_add_ps(_mm256_castps256_ps128(d), _mm256_extractf128_ps(d, 1));
    __m128 u = _mm_add_ps(_mm_unpacklo_ps(za, zb), _mm_unpackhi_ps(za, zb));
    __m128 v = _mm_add_ps(_mm_unpacklo_ps(zc, zd), _mm_unpackhi_ps(zc, zd));
    return _mm_add_ps(_mm_movelh_ps(u, v), _mm_movehl_ps(v, u));
}

/* fp16 rows [0, m) of a run to fp32, packed hd apart */
static inline void pn_conv_run(float *dst, const uint16_t *src, uint32_t ss,
                               uint32_t m, uint32_t hd) {
    for (uint32_t j = 0; j < m; j++)
        for (uint32_t i = 0; i < hd; i += 8)
            _mm256_storeu_ps(dst + (size_t)j * hd + i,
                             _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + (size_t)j * ss + i))));
}

/* R rows x four positions; acc[r][p] is the per-position body's acc[g] */
#define PN_SC_TILE(R, HD)                                                      \
    do {                                                                       \
        __m256 acc[R][4];                                                      \
        for (int r = 0; r < (R); r++)                                          \
            for (int p = 0; p < 4; p++) acc[r][p] = _mm256_setzero_ps();       \
        const float *kp = kbuf + (size_t)(j - j0) * (HD);                      \
        for (uint32_t i = 0; i < (HD); i += 8) {                               \
            __m256 k0 = _mm256_loadu_ps(kp + i);                               \
            __m256 k1 = _mm256_loadu_ps(kp + (HD) + i);                        \
            __m256 k2 = _mm256_loadu_ps(kp + 2 * (HD) + i);                    \
            __m256 k3 = _mm256_loadu_ps(kp + 3 * (HD) + i);                    \
            for (int r = 0; r < (R); r++) {                                    \
                __m256 qv = _mm256_loadu_ps(qp + r * (HD) + i);                \
                acc[r][0] = _mm256_fmadd_ps(qv, k0, acc[r][0]);                \
                acc[r][1] = _mm256_fmadd_ps(qv, k1, acc[r][1]);                \
                acc[r][2] = _mm256_fmadd_ps(qv, k2, acc[r][2]);                \
                acc[r][3] = _mm256_fmadd_ps(qv, k3, acc[r][3]);                \
            }                                                                  \
        }                                                                      \
        for (int r = 0; r < (R); r++) {                                        \
            __m128 s = _mm_mul_ps(pn_hsum256x4(acc[r][0], acc[r][1],           \
                                               acc[r][2], acc[r][3]), vsc);    \
            _mm_storeu_ps(og + (size_t)r * os + j, s);                         \
            mxv[r] = _mm_max_ps(mxv[r], s);                                    \
        }                                                                      \
    } while (0)

/* R rows x one position, for the last n % 4 */
#define PN_SC_ONE(R, HD)                                                       \
    do {                                                                       \
        __m256 acc[R];                                                         \
        for (int r = 0; r < (R); r++) acc[r] = _mm256_setzero_ps();            \
        const float *kp = kbuf + (size_t)(j - j0) * (HD);                      \
        for (uint32_t i = 0; i < (HD); i += 8) {                               \
            __m256 k0 = _mm256_loadu_ps(kp + i);                               \
            for (int r = 0; r < (R); r++)                                      \
                acc[r] = _mm256_fmadd_ps(_mm256_loadu_ps(qp + r * (HD) + i), k0, acc[r]); \
        }                                                                      \
        for (int r = 0; r < (R); r++) {                                        \
            float s = pn_hsum256(acc[r]) * scale;                              \
            og[(size_t)r * os + j] = s;                                        \
            mxv[r] = _mm_max_ps(mxv[r], _mm_set1_ps(s));                       \
        }                                                                      \
    } while (0)

#define PN_SC_ROWS(R, HD)                                                      \
    do {                                                                       \
        const float *qp = qpk + (size_t)g0 * (HD);                             \
        float *og = out + (size_t)g0 * os;                                     \
        __m128 mxv[R];                                                         \
        for (int r = 0; r < (R); r++) mxv[r] = _mm_set1_ps(mx[g0 + r]);        \
        uint32_t j = j0;                                                       \
        for (; j + 4 <= j1; j += 4) PN_SC_TILE(R, HD);                         \
        for (; j < j1; j++) PN_SC_ONE(R, HD);                                  \
        for (int r = 0; r < (R); r++) {                                        \
            __m128 m = _mm_max_ps(mxv[r], _mm_movehl_ps(mxv[r], mxv[r]));      \
            m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));                        \
            mx[g0 + r] = _mm_cvtss_f32(m);                                     \
        }                                                                      \
    } while (0)

#define PN_SC_RUN(HD)                                                          \
    do {                                                                       \
        float kbuf[PN_ATT_KB * 256], qpk[16 * 256];                            \
        const uint32_t pc = PN_ATT_KB * 256u / (HD) < 4 ? 4 : PN_ATT_KB * 256u / (HD); \
        const __m128 vsc = _mm_set1_ps(scale);                                 \
        float mx[16];                                                          \
        for (uint32_t g = 0; g < G; g++) {                                     \
            mx[g] = rowmax[g];                                                 \
            memcpy(qpk + (size_t)g * (HD), q + (size_t)g * qs, (HD) * sizeof(float)); \
        }                                                                      \
        for (uint32_t j0 = 0; j0 < n; j0 += pc) {                              \
            uint32_t j1 = j0 + pc < n ? j0 + pc : n;                           \
            pn_conv_run(kbuf, k + (size_t)j0 * ks, ks, j1 - j0, (HD));         \
            uint32_t g0 = 0;                                                   \
            for (; g0 + PN_SC_R <= G; g0 += PN_SC_R) PN_SC_ROWS(PN_SC_R, HD);  \
            for (; g0 < G; g0++) PN_SC_ROWS(1, HD);                            \
        }                                                                      \
        for (uint32_t g = 0; g < G; g++) rowmax[g] = mx[g];                    \
    } while (0)

static void scores_n_tiled(float *out, uint32_t os, const float *q, uint32_t qs,
                           uint32_t G, const uint16_t *k, uint32_t ks,
                           uint32_t n, uint32_t hd, float scale, float *rowmax) {
    if (hd == 64) PN_SC_RUN(64);
    else          PN_SC_RUN(hd);
}

void pn_k_attn_scores_n(float *out, uint32_t os, const float *q, uint32_t qs,
                        uint32_t G, const uint16_t *k, uint32_t ks,
                        uint32_t n, uint32_t hd, float scale, float *rowmax) {
    if (G >= 8 && G <= 16 && hd % 8 == 0 && hd <= 256)
        scores_n_tiled(out, os, q, qs, G, k, ks, n, hd, scale, rowmax);
    else
        scores_n_pos(out, os, q, qs, G, k, ks, n, hd, scale, rowmax);
}

/* R rows x sixteen lanes of output held across the run, the weights
 * broadcast one position at a time: each element's chain is the per-position
 * body's, positions ascending */
#define PN_AC_ROWS(R, HD)                                                      \
    do {                                                                       \
        for (uint32_t d = 0; d < (HD); d += 16) {                              \
            __m256 acc[R][2];                                                  \
            for (int r = 0; r < (R); r++) {                                    \
                acc[r][0] = _mm256_loadu_ps(o + (size_t)(g0 + r) * os + d);    \
                acc[r][1] = _mm256_loadu_ps(o + (size_t)(g0 + r) * os + d + 8); \
            }                                                                  \
            const float *wg = w + (size_t)g0 * ws;                             \
            for (uint32_t j = j0; j < j1; j++) {                               \
                const float *vb = vbuf + (size_t)(j - j0) * (HD) + d;          \
                __m256 v0 = _mm256_loadu_ps(vb), v1 = _mm256_loadu_ps(vb + 8); \
                for (int r = 0; r < (R); r++) {                                \
                    __m256 wb = _mm256_broadcast_ss(wg + (size_t)r * ws + j);  \
                    acc[r][0] = _mm256_fmadd_ps(v0, wb, acc[r][0]);            \
                    acc[r][1] = _mm256_fmadd_ps(v1, wb, acc[r][1]);            \
                }                                                              \
            }                                                                  \
            for (int r = 0; r < (R); r++) {                                    \
                _mm256_storeu_ps(o + (size_t)(g0 + r) * os + d, acc[r][0]);    \
                _mm256_storeu_ps(o + (size_t)(g0 + r) * os + d + 8, acc[r][1]); \
            }                                                                  \
        }                                                                      \
    } while (0)

#define PN_AC_RUN(HD)                                                          \
    do {                                                                       \
        float vbuf[PN_ATT_KB * 256];                                           \
        const uint32_t pc = PN_ATT_KB * 256u / (HD) < 1 ? 1 : PN_ATT_KB * 256u / (HD); \
        for (uint32_t j0 = 0; j0 < n; j0 += pc) {                              \
            uint32_t j1 = j0 + pc < n ? j0 + pc : n;                           \
            pn_conv_run(vbuf, v + (size_t)j0 * vs, vs, j1 - j0, (HD));         \
            uint32_t g0 = 0;                                                   \
            for (; g0 + PN_AC_R <= G; g0 += PN_AC_R) PN_AC_ROWS(PN_AC_R, HD);  \
            for (; g0 + 2 <= G; g0 += 2) PN_AC_ROWS(2, HD);                    \
            for (; g0 < G; g0++) PN_AC_ROWS(1, HD);                            \
        }                                                                      \
    } while (0)

static void accum_n_tiled(float *o, uint32_t os, uint32_t G,
                          const float *w, uint32_t ws,
                          const uint16_t *v, uint32_t vs,
                          uint32_t n, uint32_t hd) {
    if (hd == 64) PN_AC_RUN(64);
    else          PN_AC_RUN(hd);
}

void pn_k_attn_accum_n(float *o, uint32_t os, uint32_t G,
                       const float *w, uint32_t ws,
                       const uint16_t *v, uint32_t vs,
                       uint32_t n, uint32_t hd) {
    if (G >= 8 && G <= 16 && hd % 16 == 0 && hd <= 256)
        accum_n_tiled(o, os, G, w, ws, v, vs, n, hd);
    else
        accum_n_pos(o, os, G, w, ws, v, vs, n, hd);
}

/* One attention row's softmax on pn_exp8, the sum folded in float, as
 * backend/neon-dp's is. The row arrives as scores minus nothing: the
 * subtraction of the row maximum happens here, so every argument exp sees is
 * <= 0, which is the one range pn_exp8 is built for. Four vectors a step so
 * that four exponentials, each a chain of a dozen dependent operations, are
 * in flight at once; the sum takes them in a fixed order, so a row is the
 * same bits at any length's split. The last n % 8 go through a vector padded
 * with the maximum, whose lanes are dropped before the sum. On an N95 the
 * softmax of a Gemma 4 tower layer goes from 5.34 ns an element on UCRT's
 * expf with a double sum to 1.38 (tests/encattn), and the nll is unchanged
 * (t +0.53, -0.02, -1.03 on three files): CLIMB.md, 2026-10-17, A3. */
void pn_k_softmax_row(float *x, uint32_t n, float mx) {
    const __m256 vmx = _mm256_set1_ps(mx);
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256 a = pn_exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i),      vmx));
        __m256 b = pn_exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i + 8),  vmx));
        __m256 c = pn_exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i + 16), vmx));
        __m256 d = pn_exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i + 24), vmx));
        _mm256_storeu_ps(x + i, a);
        _mm256_storeu_ps(x + i + 8, b);
        _mm256_storeu_ps(x + i + 16, c);
        _mm256_storeu_ps(x + i + 24, d);
        acc = _mm256_add_ps(acc, _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)));
    }
    for (; i + 8 <= n; i += 8) {
        __m256 a = pn_exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmx));
        _mm256_storeu_ps(x + i, a);
        acc = _mm256_add_ps(acc, a);
    }
    if (i < n) {
        float t[8];
        for (uint32_t j = 0; j < 8; j++) t[j] = i + j < n ? x[i + j] : mx;
        __m256 keep = _mm256_cmp_ps(_mm256_set_ps(7, 6, 5, 4, 3, 2, 1, 0),
                                    _mm256_set1_ps((float)(n - i)), _CMP_LT_OQ);
        __m256 a = _mm256_and_ps(pn_exp8(_mm256_sub_ps(_mm256_loadu_ps(t), vmx)), keep);
        _mm256_storeu_ps(t, a);
        for (uint32_t j = 0; i + j < n; j++) x[i + j] = t[j];
        acc = _mm256_add_ps(acc, a);
    }
    const __m256 inv = _mm256_set1_ps(1.0f / pn_hsum256(acc));
    for (i = 0; i + 8 <= n; i += 8)
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
    for (; i < n; i++) x[i] *= _mm256_cvtss_f32(inv);
}

/* -------------------------------------------------- the head's sketch --- */

/* The decode gemv's readers; not measured apart from it on x86. */
int pn_k_sketch_threads(int n_pool) { return pn_k_gemv_threads(n_pool, PN_Q8_0); }

/* Not measured on x86: every verify keeps the batched exact head. */
uint32_t pn_k_verify_by_row(void) { return 0; }


/* The first pass of the two-stage head (kernels.h has the layout, core/head.c
 * the reason). A group is 16 bytes, so this is the 128-bit form: maddubs
 * multiplies the unsigned codes by the signed activations into int16 pairs
 * (at most 2 * 3 * 127), the four runs of a group add inside an int16, and
 * one madd widens them. Checked against ref by kcheck; not climbed. */
void pn_k_sketch(float *out, uint32_t r0, uint32_t r1, const void *sk,
                 uint32_t cols, const int8_t *a, const int8_t *a8,
                 float k2, float k8) {
    const size_t rb = pn_sk_row_bytes(cols);
    const uint32_t ng = cols / PN_SK_GROUP;
    const __m128i m3 = _mm_set1_epi8(3), one = _mm_set1_epi16(1);
    const __m256i a8v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a8)),
                  a8w = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a8 + 16)));
    int32_t asum = 0;
    for (uint32_t k = 0; k < cols; k++) asum += a[k];
    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t *q  = (const uint8_t *)sk + (size_t)r * rb;
        const int8_t  *w8 = (const int8_t *)q + cols / 4;
        float sc[2];
        memcpy(sc, w8 + PN_SK_WIDE, sizeof sc);
        __m128i s = _mm_setzero_si128();
        for (uint32_t g = 0; g < ng; g++) {
            const __m128i v = _mm_loadu_si128((const __m128i *)(q + 16 * g));
            const __m128i *ag = (const __m128i *)(a + PN_SK_GROUP * g);
            __m128i p = _mm_maddubs_epi16(_mm_and_si128(v, m3), _mm_loadu_si128(ag));
            p = _mm_add_epi16(p, _mm_maddubs_epi16(
                    _mm_and_si128(_mm_srli_epi16(v, 2), m3), _mm_loadu_si128(ag + 1)));
            p = _mm_add_epi16(p, _mm_maddubs_epi16(
                    _mm_and_si128(_mm_srli_epi16(v, 4), m3), _mm_loadu_si128(ag + 2)));
            p = _mm_add_epi16(p, _mm_maddubs_epi16(
                    _mm_and_si128(_mm_srli_epi16(v, 6), m3), _mm_loadu_si128(ag + 3)));
            s = _mm_add_epi32(s, _mm_madd_epi16(p, one));
        }
        __m256i w = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)w8)), a8v),
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w8 + 16))), a8w));
        __m128i w4 = _mm_add_epi32(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
        s  = _mm_add_epi32(s,  _mm_shuffle_epi32(s,  0x4E));
        s  = _mm_add_epi32(s,  _mm_shuffle_epi32(s,  0xB1));
        w4 = _mm_add_epi32(w4, _mm_shuffle_epi32(w4, 0x4E));
        w4 = _mm_add_epi32(w4, _mm_shuffle_epi32(w4, 0xB1));
        out[r] = k2 * sc[0] * (float)(2 * _mm_cvtsi128_si32(s) - 3 * asum)
               + k8 * sc[1] * (float)_mm_cvtsi128_si32(w4);
    }
}
