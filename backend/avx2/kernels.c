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
 *         It becomes correct only with VNNI, whose VPDPBUSD accumulates
 *         straight into int32, and the VNNI prefill panel uses it
 *         (gemm_i8.c, panel_gemm).
 *
 * Where the CPU has VNNI, VPDPBUSD does the pair's work in one instruction
 * and the integer sums are the same. The int8 matmuls live in gemm_i8.c,
 * which is compiled once per dot product, and this file picks one at run
 * time from CPUID ("the int8 gemm, by CPU" below), so the one binary that
 * runs on every AVX2 machine still uses VNNI on the ones that have it:
 * prefill +15-23% on the 9950X, +8-24% on an N95, +6-44% on a Zen 4
 * laptop, on four- and six-bit files (backend/avx2/CLIMB.md, V1-V4). On
 * the avx512vnni path the prompt panel is sixteen rows at zmm: prefill
 * +21-38% on Zen 5 (the 9950X, Strix Halo) and +9-20% on Zen 4, which
 * splits a zmm op in two (CLIMB.md, 2026-10-20, Z1).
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
#include <float.h>
#include <math.h>

#include "pnf.h"
#include "kernels.h"
#include "avx2.h"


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
/* A run of fp16 to fp32, exact. */
void pn_k_load_f16(float *dst, const uint16_t *src, uint32_t n) {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i))));
    for (; i < n; i++) dst[i] = pn_k_f16_to_f32(src[i]);
}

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

/* The prefill panel is eight rows (gemm_i8.c, PN_PR), sixteen on the
 * avx512vnni path's zmm panel (pn_dots below), and the rows a split leaves
 * over take the decode dot, so a boundary that is not a multiple of eight
 * moves rows between the two. Defined with the paths. */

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

/* Batched: Ling 3.0's 512-token prefill on Strix Halo, sixteen threads,
 * 895.7 -> 972.5 tok/s, seven alternating rounds, median; the wave's size
 * (128 to 373 gathered rows) made no difference (backend/avx2/CLIMB.md,
 * "Ling 3.0's experts on Strix Halo", P2). */
int pn_k_batch_experts(void) { return 1; }

/* ------------------------------------------------ activation quantiser -- */

/* A packed q4_1 byte holds weights 2k and 2k+1, so one mask and one shift of
 * a 16-byte load yield the even weights in one half of a ymm and the odd ones
 * in the other. The fused decode kernel in gemm_i8.c feeds exactly that to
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
        /* max|x| on the bits: with the sign cleared, a float's bits order as
         * its value does and a NaN's lie above an infinity's, so a NaN or an
         * infinity is the block's maximum wherever it sits (kernels.h).
         * VMAXPS returns its second operand when either is NaN, and would
         * keep or drop one by the lane it is in. */
        __m256i a0 = _mm256_castps_si256(_mm256_andnot_ps(sgn, v0)),
                a1 = _mm256_castps_si256(_mm256_andnot_ps(sgn, v1)),
                a2 = _mm256_castps_si256(_mm256_andnot_ps(sgn, v2)),
                a3 = _mm256_castps_si256(_mm256_andnot_ps(sgn, v3));
        __m256i mx = _mm256_max_epu32(_mm256_max_epu32(a0, a1), _mm256_max_epu32(a2, a3));
        __m128i m4 = _mm_max_epu32(_mm256_castsi256_si128(mx), _mm256_extracti128_si256(mx, 1));
        m4 = _mm_max_epu32(m4, _mm_shuffle_epi32(m4, 0x4E));
        m4 = _mm_max_epu32(m4, _mm_shuffle_epi32(m4, 0xB1));
        float dd = _mm_cvtss_f32(_mm_castsi128_ps(m4)) / 127.0f;
        int8_t *qb = q + (size_t)b * PN_QK;
        if (!(dd >= FLT_MIN && dd <= FLT_MAX)) {   /* zeros, as backend/ref */
            memset(qb, 0, PN_QK);
            d[b] = sum[b] = dd <= FLT_MAX ? 0.0f : NAN;
            continue;
        }
        float id = 1.0f / dd;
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

/* ------------------------------------------- the int8 gemm, by CPU ----- */
/*
 * gemm_i8.c is built once per int8 dot product (its header says how), and
 * this is where one of them is chosen: once, before main, from what the CPU
 * says it has. It is chosen here rather than by `make` because the binary
 * that ships is one file for every AVX2 machine, and most x86 CPUs sold
 * since 2021 have a VPDPBUSD that a build pinned to AVX2 cannot use.
 *
 * Wrong in the "no" direction costs speed; wrong in the "yes" direction is
 * an illegal instruction. So a path needs every one of its questions to
 * answer yes, and anything the CPU does not say counts as no:
 *
 *   avxvnni     CPUID.(7,1):EAX bit 4, which is only asked if CPUID.(7,0):EAX
 *               says subleaf 1 exists. Alder Lake on, Gracemont (the N95),
 *               Zen 5.
 *   avx512vnni  CPUID.(7,0): EBX bit 16 (AVX512F), EBX bit 31 (AVX512VL),
 *               ECX bit 11 (AVX512_VNNI). Zen 4, Xeons since Cascade Lake.
 *   amx         avx512vnni's, and CPUID.(7,0):EDX bit 24 (AMX-TILE) and bit
 *               25 (AMX-INT8). Sapphire Rapids and Granite Rapids.
 *
 * and all of them need the OS to save the registers they write: CPUID.1:ECX
 * bit 27 (OSXSAVE) before XGETBV may be executed at all, then XCR0 bits 1
 * and 2 (the xmm and ymm state). The EVEX form also needs XCR0 bits 5-7
 * (opmask and zmm), because an EVEX instruction faults without them even at
 * ymm width, and an OS or a hypervisor may leave AVX-512 off on a CPU that
 * has it. The tiles need XCR0 bits 17 and 18 (their configuration and their
 * 8 KB of data) and one thing more on Linux, which saves the tile data only
 * for a process that has asked for it (pn_tiles_granted).
 *
 * PN_I8_DOT=<name> asks for one path by name, for tests and for A/B benches
 * on one binary; a path this CPU cannot run is not taken. tests/kcheck
 * switches between them with pn_k_dot.
 */
#include <cpuid.h>
#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

enum { PN_CPU_AVXVNNI = 1, PN_CPU_AVX512VNNI = 2, PN_CPU_AMX = 4 };

static uint64_t pn_xcr0(void) {
    uint32_t lo, hi;
    __asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (uint64_t)hi << 32 | lo;
}

/* Whether this process may use the tile data, asked once and before any
 * pool thread exists (pn_dot_pick runs before main). The question belongs
 * here, beside CPUID and XCR0, rather than behind core/os.h: it is part of
 * whether one path of one backend may run, the same question XCR0 answers,
 * and its words (an x86 XSAVE feature number) mean nothing to the rest of
 * the tree; backend/neon asks Linux about its core the same way. Linux
 * enables the state in XCR0 but faults a thread's first tile instruction
 * unless the process has asked, with arch_prctl(ARCH_REQ_XCOMP_PERM,
 * XFEATURE_XTILEDATA), once for all its threads; a refusal (a seccomp
 * filter, a kernel that will not) means no AMX, and the EVEX path runs.
 * Windows grants the state on a thread's first use without being asked
 * (libpktito's backend/avx2/CLIMB.md, "amx-int8 on Windows", Server 2022
 * and 2025), so there XCR0 is the whole answer. Elsewhere, no. */
static int pn_tiles_granted(void) {
#if defined(__linux__)
    return syscall(SYS_arch_prctl, 0x1023 /* ARCH_REQ_XCOMP_PERM */,
                   18 /* XFEATURE_XTILEDATA */) == 0;
#elif defined(_WIN32)
    return 1;
#else
    return 0;
#endif
}

static int pn_cpu_vnni(void) {
    unsigned a, b, c, d;
    if (__get_cpuid_max(0, NULL) < 7) return 0;
    __cpuid(1, a, b, c, d);
    if (!(c >> 27 & 1)) return 0;                 /* OSXSAVE */
    uint64_t xcr0 = pn_xcr0();
    if ((xcr0 & 0x06) != 0x06) return 0;          /* xmm and ymm state */
    int has = 0;
    __cpuid_count(7, 0, a, b, c, d);
    if ((b >> 16 & 1) && (b >> 31 & 1) && (c >> 11 & 1) && (xcr0 & 0xE0) == 0xE0)
        has |= PN_CPU_AVX512VNNI;
    if ((has & PN_CPU_AVX512VNNI) && (d >> 24 & 1) && (d >> 25 & 1)
        && (xcr0 & 0x60000) == 0x60000 && pn_tiles_granted())
        has |= PN_CPU_AMX;
    if (a >= 1) {
        __cpuid_count(7, 1, a, b, c, d);
        if (a >> 4 & 1) has |= PN_CPU_AVXVNNI;
    }
    return has;
}

/* Every path this binary has, the plain one first and the rest in order of
 * preference. A compiler too old for a path's flag leaves it out (Makefile).
 *
 * Where a CPU has both, the EVEX form goes first: on the 9950X (Zen 5) it
 * reads 0-6% more prefill than the VEX form, the most on the q6_k files
 * (Qwen3.5-2B and Gemma 4 E2B +5.5-6.0%, two runs of six rounds), because
 * that object may use all 32 ymm registers and the VEX one spills twenty
 * slots in the panel. backend/avx2/CLIMB.md, V3 and V5. AMX goes ahead of
 * both where the CPU has it: it is the EVEX object but for the prompt
 * panels of q8_0, q4_0, q4_k and q6_k, which it takes only where they
 * measured faster on the tiles (CLIMB.md, 2026-10-24, A1 and A2, B1 and
 * B2). */
static const struct pn_dot {
    const char *name;           /* PN_I8_DOT's spelling, and the bench line's */
    pn_avx2_gemm_fn *gemm;
    int needs;                  /* the PN_CPU_* bits it runs on */
    uint32_t rows;              /* its widest prompt panel, pn_k_panel_rows */
} pn_dots[] = {
    { "maddubs",    pn_avx2_gemm_i8_maddubs,    0,                 8 },
#ifdef PN_DOT_AMX
    { "amx",        pn_avx2_gemm_i8_amx,        PN_CPU_AVX512VNNI | PN_CPU_AMX, 16 },
#endif
#ifdef PN_DOT_AVX512VNNI
    { "avx512vnni", pn_avx2_gemm_i8_avx512vnni, PN_CPU_AVX512VNNI, 16 },
#endif
#ifdef PN_DOT_AVXVNNI
    { "avxvnni",    pn_avx2_gemm_i8_avxvnni,    PN_CPU_AVXVNNI,    8 },
#endif
};

static int g_cpu;                               /* PN_CPU_* bits */
static const struct pn_dot *g_dot = pn_dots;

/* the i-th path this CPU can run, or NULL */
static const struct pn_dot *pn_dot_nth(int i) {
    for (unsigned k = 0; k < sizeof pn_dots / sizeof pn_dots[0]; k++)
        if ((pn_dots[k].needs & g_cpu) == pn_dots[k].needs && i-- == 0)
            return &pn_dots[k];
    return NULL;
}

/* Before main, so that no matmul thread can see the choice half made. */
__attribute__((constructor)) static void pn_dot_pick(void) {
    g_cpu = pn_cpu_vnni();
    const struct pn_dot *d = pn_dot_nth(1);
    g_dot = d ? d : pn_dots;
    const char *e = getenv("PN_I8_DOT");
    for (int i = 0; e && (d = pn_dot_nth(i)); i++)
        if (!strcmp(d->name, e)) g_dot = d;
}

/* The pool deals a matmul's rows in pieces of this many (core/forward.c),
 * so that every piece fills the chosen path's widest panel. A row's bits do
 * not depend on which panel it meets, so this is speed only (CLIMB.md, Z4). */
uint32_t pn_k_panel_rows(void) { return g_dot->rows; }

const char *pn_k_dot(int i) {
    if (i < 0) return g_dot->name;
    const struct pn_dot *d = pn_dot_nth(i);
    if (d) g_dot = d;
    return d ? d->name : NULL;
}

void pn_k_gemm_i8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                  const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                  const pn_act8 *a, void *scratch) {
    g_dot->gemm(out, out_stride, r0, r1, w, row_bytes, type, cols, a, scratch, 0);
}

/* A prompt position: the panel, whose answer for a column does not depend on
 * how many came with it, where the decode dots add a row's blocks four to a
 * vector and fold them at the end (backend/kernels.h, pn_ctx's panel_order).
 * The decode dots stay as they were: avx2 is exempt from ref's order there
 * while backend/avx2/CLIMB.md "One order" is open. */
void pn_k_gemm_i8_panel(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                        const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                        const pn_act8 *a, void *scratch) {
    g_dot->gemm(out, out_stride, r0, r1, w, row_bytes, type, cols, a, scratch, 1);
}

/* The head's scattered rows, one at a time through the gemm. */
void pn_k_gemv_rows(float *out, const int32_t *rows, uint32_t n,
                    const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                    const pn_act8 *a, void *scratch) {
    for (uint32_t i = 0; i < n; i++)
        g_dot->gemm(out, 0, (uint32_t)rows[i], (uint32_t)rows[i] + 1, w, row_bytes,
                    type, cols, a, scratch, 0);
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
            /* fmaf, as the group's _mm256_fmadd_ps does: whether a channel is
             * summed here or in a group depends on where its thread's share
             * ends. Left to -ffp-contract=fast, gcc 15 fused w[K-1] * cur
             * into the first add in kcheck's link of this file and w[0] *
             * hist[0] in pinfer's, so the same source was split-proof in one
             * and not the other (tests/kcheck.c, the conv's split). */
            for (uint32_t r = 0; r + 1 < K; r++) y = fmaf(wc[r], hist[r], y);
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
        uint32_t d = 0;                                                        \
        for (; d + 16 <= (HD); d += 16) {                                      \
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
        if (d < (HD)) {          /* head_dim 72: the last eight lanes */       \
            __m256 acc[R];                                                     \
            for (int r = 0; r < (R); r++)                                      \
                acc[r] = _mm256_loadu_ps(o + (size_t)(g0 + r) * os + d);       \
            const float *wg = w + (size_t)g0 * ws;                             \
            for (uint32_t j = j0; j < j1; j++) {                               \
                __m256 v0 = _mm256_loadu_ps(vbuf + (size_t)(j - j0) * (HD) + d); \
                for (int r = 0; r < (R); r++)                                  \
                    acc[r] = _mm256_fmadd_ps(v0, _mm256_broadcast_ss(wg + (size_t)r * ws + j), acc[r]); \
            }                                                                  \
            for (int r = 0; r < (R); r++)                                      \
                _mm256_storeu_ps(o + (size_t)(g0 + r) * os + d, acc[r]);       \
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
    if (hd == 64)      PN_AC_RUN(64);
    else if (hd == 72) PN_AC_RUN(72);   /* SigLIP2 so400m: four slices of 16 and one of 8 */
    else               PN_AC_RUN(hd);
}

void pn_k_attn_accum_n(float *o, uint32_t os, uint32_t G,
                       const float *w, uint32_t ws,
                       const uint16_t *v, uint32_t vs,
                       uint32_t n, uint32_t hd) {
    if (G >= 8 && G <= 16 && hd % 8 == 0 && hd <= 256)
        accum_n_tiled(o, os, G, w, ws, v, vs, n, hd);
    else
        accum_n_pos(o, os, G, w, ws, v, vs, n, hd);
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
int pn_k_sketch_threads(int readers, int n_pool) { return readers < n_pool ? readers : n_pool; }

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


/* ---------------------------------------------------------------- KDA --- */

#include "../kda.h"

/* The KDA recurrence over a chunk in column slices, neon-dp's kda_slice at
 * ymm: a column of the state meets only the same column of u, kv and out,
 * so a slice of 8*nvec columns walks the whole chunk with its rows in L1,
 * one pass a token (token t's update with t+1's decay). Every element gets
 * kda.h's operations in kda.h's order; tests/kcheck "kda chunk" holds it to
 * ref and to one token at a time. T == 1 keeps kda.h's two passes.
 * Ling 3.0 prefill on Strix Halo, PP 512, seven rounds, median: 983.7 ->
 * 1007.4 tok/s at four vectors a slice, 1003.1 at two (CLIMB.md, P3). */
#ifndef PN_KSL
#define PN_KSL 4                    /* vectors in a slice: 32 columns */
#endif
static inline __attribute__((always_inline))
void kda_slice(float *S, uint32_t dk, uint32_t dv, uint32_t T, int nvec,
               const float *q, const float *k, uint32_t qks,
               const float *v, uint32_t vs, const float *decay, uint32_t ds,
               const float *beta, float qscale, float *out, uint32_t os) {
    __m256 kv[PN_KSL], o[PN_KSL];
    for (int j = 0; j < nvec; j++) kv[j] = _mm256_setzero_ps();
    for (uint32_t i = 0; i < dk; i++) {             /* token 0, first pass */
        float *row = S + (size_t)i * dv;
        const __m256 vk = _mm256_set1_ps(k[i]), vd = _mm256_set1_ps(decay[i]);
        for (int j = 0; j < nvec; j++) {
            __m256 r = _mm256_mul_ps(_mm256_loadu_ps(row + 8 * j), vd);
            _mm256_storeu_ps(row + 8 * j, r);
            kv[j] = _mm256_fmadd_ps(vk, r, kv[j]);
        }
    }
    for (uint32_t t = 0; t < T; t++) {
        const float *qt = q + (size_t)t * qks, *kt = k + (size_t)t * qks;
        const __m256 vb = _mm256_set1_ps(beta[t]);
        for (int j = 0; j < nvec; j++) {
            kv[j] = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + (size_t)t * vs + 8 * j), kv[j]), vb);
            o[j] = _mm256_setzero_ps();
        }
        if (t + 1 < T) {
            const float *kn = kt + qks, *dn = decay + (size_t)(t + 1) * ds;
            __m256 ka[PN_KSL];
            for (int j = 0; j < nvec; j++) ka[j] = _mm256_setzero_ps();
            for (uint32_t i = 0; i < dk; i++) {
                float *row = S + (size_t)i * dv;
                const __m256 vk = _mm256_set1_ps(kt[i]), vq = _mm256_set1_ps(qt[i] * qscale);
                const __m256 vkn = _mm256_set1_ps(kn[i]), vdn = _mm256_set1_ps(dn[i]);
                for (int j = 0; j < nvec; j++) {
                    __m256 r = _mm256_fmadd_ps(vk, kv[j], _mm256_loadu_ps(row + 8 * j));
                    o[j] = _mm256_fmadd_ps(vq, r, o[j]);
                    r = _mm256_mul_ps(r, vdn);
                    _mm256_storeu_ps(row + 8 * j, r);
                    ka[j] = _mm256_fmadd_ps(vkn, r, ka[j]);
                }
            }
            for (int j = 0; j < nvec; j++) kv[j] = ka[j];
        } else {
            for (uint32_t i = 0; i < dk; i++) {
                float *row = S + (size_t)i * dv;
                const __m256 vk = _mm256_set1_ps(kt[i]), vq = _mm256_set1_ps(qt[i] * qscale);
                for (int j = 0; j < nvec; j++) {
                    __m256 r = _mm256_fmadd_ps(vk, kv[j], _mm256_loadu_ps(row + 8 * j));
                    _mm256_storeu_ps(row + 8 * j, r);
                    o[j] = _mm256_fmadd_ps(vq, r, o[j]);
                }
            }
        }
        for (int j = 0; j < nvec; j++) _mm256_storeu_ps(out + (size_t)t * os + 8 * j, o[j]);
    }
}

void pn_k_kda_chunk(float *S, uint32_t dk, uint32_t dv, uint32_t T,
                    const float *q, const float *k, uint32_t qk_stride,
                    const float *v, uint32_t v_stride,
                    const float *decay, uint32_t decay_stride,
                    const float *beta, float qscale,
                    float *out, uint32_t out_stride, float *scratch) {
    if (T == 1 || dv % 8) {
        pn_kda_chunk_c(S, dk, dv, T, q, k, qk_stride, v, v_stride, decay, decay_stride,
                       beta, qscale, out, out_stride, scratch);
        return;
    }
    uint32_t d = 0;
    for (; d + 8 * PN_KSL <= dv; d += 8 * PN_KSL)
        kda_slice(S + d, dk, dv, T, PN_KSL, q, k, qk_stride, v + d, v_stride,
                  decay, decay_stride, beta, qscale, out + d, out_stride);
    for (; d < dv; d += 8)
        kda_slice(S + d, dk, dv, T, 1, q, k, qk_stride, v + d, v_stride,
                  decay, decay_stride, beta, qscale, out + d, out_stride);
}
