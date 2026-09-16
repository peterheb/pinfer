/* What a q4_k decode dot costs, against q4_1, on the same weights.
 *
 * README's "Could narrower weights be faster?" rejected a q4_k weight type on
 * a table whose q4_k row carries q6_k's byte count (26.25 bytes per 32, which
 * is 210/256; Q4_K is 144/256 = 18.00). This prices the question again with
 * the right number, and it does it without touching the file format: the
 * blocks are synthesised here, in ggml's own block_q4_K layout, so the only
 * thing being measured is the kernel and the bytes it reads.
 *
 *     ./tests/q4kbench <mode> [MB] [threads] [reps]
 *
 *     verify     - the two kernels against a float reference
 *     l1         - one core, an L1-resident row: instruction issue, no DRAM
 *     dram       - MB of weights, `threads` readers, mm_worker's row split
 *
 * `dram` is the decisive one and it is a bandwidth measurement, so it
 * inherits every hazard in backend/neon-dp/CLIMB.md. It allocates anonymous
 * memory rather than reading a .pnf, so there is no page cache in it - but
 * check that the board has no swap before running it (hazard 9).
 */
#define _GNU_SOURCE
#if !defined(__aarch64__)
#error "tests/q4kbench is NEON: build it on the board"
#endif

#include "pinfer.h"
#include "kernels.h"

#include <arm_neon.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <time.h>

/* ggml's block_q4_K, verbatim: 144 bytes per 256 weights.
 *   [0..1]   d      fp16 super-scale
 *   [2..3]   dmin   fp16 super-min
 *   [4..15]  scales eight 6-bit scales and eight 6-bit mins
 *   [16..143] qs    128 bytes; group j (32 B) is sub-block 2j in the low
 *                   nibbles and sub-block 2j+1 in the high nibbles, in k order
 * value(s,k) = d*sc[s]*q - dmin*m[s]
 *
 * 144 = 16*9, so an array of these is 16-byte aligned block by block and the
 * quant run of every block starts on a 16-byte boundary. Nothing has to be
 * repacked; the converter can copy the tensor.
 */
#define Q4K_SB 256u
#define Q4K_BB 144u

/* ggml's get_scale_min_k4, for the reference and the generator */
static void q4k_scale_min(const uint8_t *sc, int j, int *d, int *m) {
    if (j < 4) { *d = sc[j] & 63; *m = sc[j + 4] & 63; }
    else {
        *d = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
        *m = (sc[j + 4] >> 4)   | ((sc[j    ] >> 6) << 4);
    }
}

/* ------------------------------------------------------------- kernels -- */

static inline int32x4_t fold4(int32x4_t s0, int32x4_t s1,
                              int32x4_t s2, int32x4_t s3) {
    return vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
}
static inline float32x4_t ld4h(const uint16_t *p) {
    return vcvt_f32_f16(vld1_f16((const __fp16 *)p));
}

/* the shipping q4_1 decode dot, copied out of backend/neon-dp/kernels.c so
 * that both kernels are compiled here under the same flags */
static float dot_q4_i8(const void *row, uint32_t cols,
                       const int8_t *xq, const float *xd, const float *xs) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row, *wm = wd + nb;
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t accv = vdupq_n_f32(0);
    for (uint32_t b = 0; b + 4 <= nb; b += 4) {
        const uint8_t *w4 = wq + (size_t)b * (PN_QK / 2);
        const int8_t *a4 = xq + (size_t)b * PN_QK;
        uint8x16_t p0 = vld1q_u8(w4),      p1 = vld1q_u8(w4 + 16);
        uint8x16_t p2 = vld1q_u8(w4 + 32), p3 = vld1q_u8(w4 + 48);
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
        #define PN_DOT_NIB(s, p, off)                                          \
            s = vdotq_s32(s, vreinterpretq_s8_u8(vandq_u8(p, mask)),           \
                          vld1q_s8(a4 + (off)));                               \
            s = vdotq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p, 4)),            \
                          vld1q_s8(a4 + (off) + 16))
        PN_DOT_NIB(s0, p0, 0);
        PN_DOT_NIB(s1, p1, 32);
        PN_DOT_NIB(s2, p2, 64);
        PN_DOT_NIB(s3, p3, 96);
        #undef PN_DOT_NIB
        accv = vfmaq_f32(accv, vmulq_f32(ld4h(wd + b), vld1q_f32(xd + b)),
                         vcvtq_f32_s32(fold4(s0, s1, s2, s3)));
        accv = vfmaq_f32(accv, ld4h(wm + b), vld1q_f32(xs + b));
    }
    return vaddvq_f32(accv);
}

/* The q4_k decode dot. One super-block is eight 32-weight sub-blocks, so the
 * body is the same shape as the q4_1 one with twice the group: eight quant
 * loads, eight masks, eight shifts, sixteen SDOTs into eight accumulators.
 * Every byte of the 128-byte quant run feeds two SDOTs of two *different*
 * sub-blocks, which is why there are eight accumulators and not four.
 *
 * The epilogue is the whole difference between the two formats. q4_1 pays a
 * 4-byte fp16 scale/min pair per 32 weights and converts them with an FCVTL;
 * q4_k pays two fp16 super-scales and sixteen 6-bit integers per 256, which
 * is 16 bytes less - and buys them back with a TBL pair that lands all eight
 * scales and all eight mins in one register:
 *
 *   ta = TBL(hdr, [4 5 6 7 | 12 13 14 15 | 8 9 10 11 | 12 13 14 15])
 *   ta = USHL(ta, [0 x8 | 0 x4 | -4 x4])      high nibble of scales[8..11]
 *   ta = AND (ta, [3F x4 | 0F x4 | 3F x4 | 0F x4])
 *   tb = TBL(hdr, [-- x4 | 4 5 6 7 | -- x4 | 8 9 10 11])   out of range -> 0
 *   tb = SHL(USHR(tb, 6), 4)                  the two high bits, moved up
 *   t  = ta | tb        lanes 0..7 scales, lanes 8..15 mins
 *
 * Seven instructions for sixteen 6-bit fields, against the eight FCVTLs and
 * eight 64-bit loads the same 256 weights cost in q4_1.
 */
static const uint8_t k_idx_a[16] = { 4,5,6,7, 12,13,14,15, 8,9,10,11, 12,13,14,15 };
static const uint8_t k_idx_b[16] = { 64,64,64,64, 4,5,6,7, 64,64,64,64, 8,9,10,11 };
static const uint8_t k_mask6[16] = { 0x3F,0x3F,0x3F,0x3F, 0x0F,0x0F,0x0F,0x0F,
                                     0x3F,0x3F,0x3F,0x3F, 0x0F,0x0F,0x0F,0x0F };
static const int8_t  k_shift[16] = { 0,0,0,0, 0,0,0,0, 0,0,0,0, -4,-4,-4,-4 };

/* `noscale` is a compile-time constant at both call sites, so the branch folds
 * away and the two variants specialise cleanly - the same idiom pn_dot_i8
 * uses for has_min. */
#define Q4K_GRP(j, lo, hi)                                                     \
    { uint8x16_t p0 = vld1q_u8(q + 32 * (j));                                  \
      uint8x16_t p1 = vld1q_u8(q + 32 * (j) + 16);                             \
      const int8_t *ap = xq + 64 * (j);                                        \
      lo = vdotq_s32(lo, vreinterpretq_s8_u8(vandq_u8(p0, m4)), vld1q_s8(ap)); \
      lo = vdotq_s32(lo, vreinterpretq_s8_u8(vandq_u8(p1, m4)),                \
                     vld1q_s8(ap + 16));                                       \
      hi = vdotq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)),               \
                     vld1q_s8(ap + 32));                                       \
      hi = vdotq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)),               \
                     vld1q_s8(ap + 48)); }

static inline float q4k_dot(const void *row, uint32_t cols, const int8_t *xq,
                            const float *xd, const float *xs, int noscale) {
    const uint8_t *blk = (const uint8_t *)row;
    const uint32_t nsb = cols / Q4K_SB;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t ia = vld1q_u8(k_idx_a), ib = vld1q_u8(k_idx_b);
    const uint8x16_t mk = vld1q_u8(k_mask6);
    const int8x16_t  sh = vld1q_s8(k_shift);
    float32x4_t accv = vdupq_n_f32(0);
    for (uint32_t sb = 0; sb < nsb; sb++) {
        const uint8_t *q = blk + 16;
        int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
        int32x4_t a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        uint8x16_t hdr = vld1q_u8(blk);
        Q4K_GRP(0, a0, a1);
        Q4K_GRP(1, a2, a3);
        Q4K_GRP(2, a4, a5);
        Q4K_GRP(3, a6, a7);
        float32x4_t S0 = vcvtq_f32_s32(fold4(a0, a1, a2, a3));
        float32x4_t S1 = vcvtq_f32_s32(fold4(a4, a5, a6, a7));
        float32x4_t dd = vcvt_f32_f16(vreinterpret_f16_u8(vget_low_u8(hdr)));
        float32x4_t sc0, sc1, mn0, mn1;
        if (noscale) {
            sc0 = sc1 = mn0 = mn1 = dd;
        } else {
            uint8x16_t t = vandq_u8(vshlq_u8(vqtbl1q_u8(hdr, ia), sh), mk);
            uint8x16_t h = vqtbl1q_u8(hdr, ib);
            t = vorrq_u8(t, vshlq_n_u8(vshrq_n_u8(h, 6), 4));
            uint16x8_t s16 = vmovl_u8(vget_low_u8(t));
            uint16x8_t m16 = vmovl_u8(vget_high_u8(t));
            sc0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(s16)));
            sc1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(s16)));
            mn0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(m16)));
            mn1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(m16)));
            sc0 = vmulq_laneq_f32(sc0, dd, 0);
            sc1 = vmulq_laneq_f32(sc1, dd, 0);
            mn0 = vmulq_laneq_f32(mn0, dd, 1);
            mn1 = vmulq_laneq_f32(mn1, dd, 1);
        }
        accv = vfmaq_f32(accv, vmulq_f32(sc0, vld1q_f32(xd)), S0);
        accv = vfmaq_f32(accv, vmulq_f32(sc1, vld1q_f32(xd + 4)), S1);
        accv = vfmsq_f32(accv, mn0, vld1q_f32(xs));
        accv = vfmsq_f32(accv, mn1, vld1q_f32(xs + 4));
        blk += Q4K_BB; xq += Q4K_SB; xd += 8; xs += 8;
    }
    return vaddvq_f32(accv);
}
#undef Q4K_GRP

static float dot_q4k_i8(const void *row, uint32_t cols, const int8_t *xq,
                        const float *xd, const float *xs) {
    return q4k_dot(row, cols, xq, xd, xs, 0);
}
/* the same bytes and the same SDOTs with the six-bit unpack deleted: what the
 * unpack costs, and nothing else */
static float dot_q4k_noscale(const void *row, uint32_t cols, const int8_t *xq,
                             const float *xd, const float *xs) {
    return q4k_dot(row, cols, xq, xd, xs, 1);
}


/* ---- loads only: the same bytes in the same order, no arithmetic -------- */
/* Every load is folded into one accumulator with ORR, which is one slot and
 * cannot be elided, so what is left is the memory system. */
static float dot_q4_loads(const void *row, uint32_t cols, const int8_t *xq,
                          const float *xd, const float *xs) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row, *wm = wd + nb;
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    uint8x16_t acc = vdupq_n_u8(0);
    for (uint32_t b = 0; b + 4 <= nb; b += 4) {
        const uint8_t *w4 = wq + (size_t)b * (PN_QK / 2);
        const int8_t *a4 = xq + (size_t)b * PN_QK;
        acc = vorrq_u8(acc, vld1q_u8(w4));
        acc = vorrq_u8(acc, vld1q_u8(w4 + 16));
        acc = vorrq_u8(acc, vld1q_u8(w4 + 32));
        acc = vorrq_u8(acc, vld1q_u8(w4 + 48));
        for (int i = 0; i < 8; i++)
            acc = vorrq_u8(acc, vreinterpretq_u8_s8(vld1q_s8(a4 + 16 * i)));
        acc = vorrq_u8(acc, vcombine_u8(vld1_u8((const uint8_t *)(wd + b)),
                                        vld1_u8((const uint8_t *)(wm + b))));
        acc = vorrq_u8(acc, vreinterpretq_u8_f32(vld1q_f32(xd + b)));
        acc = vorrq_u8(acc, vreinterpretq_u8_f32(vld1q_f32(xs + b)));
    }
    return (float)vaddvq_u8(acc);
}

static float dot_q4k_loads(const void *row, uint32_t cols, const int8_t *xq,
                           const float *xd, const float *xs) {
    const uint8_t *blk = (const uint8_t *)row;
    uint8x16_t acc = vdupq_n_u8(0);
    for (uint32_t sb = 0; sb < cols / Q4K_SB; sb++) {
        acc = vorrq_u8(acc, vld1q_u8(blk));
        for (int i = 0; i < 8; i++) acc = vorrq_u8(acc, vld1q_u8(blk + 16 + 16 * i));
        for (int i = 0; i < 16; i++)
            acc = vorrq_u8(acc, vreinterpretq_u8_s8(vld1q_s8(xq + 16 * i)));
        acc = vorrq_u8(acc, vreinterpretq_u8_f32(vld1q_f32(xd)));
        acc = vorrq_u8(acc, vreinterpretq_u8_f32(vld1q_f32(xd + 4)));
        acc = vorrq_u8(acc, vreinterpretq_u8_f32(vld1q_f32(xs)));
        acc = vorrq_u8(acc, vreinterpretq_u8_f32(vld1q_f32(xs + 4)));
        blk += Q4K_BB; xq += Q4K_SB; xd += 8; xs += 8;
    }
    return (float)vaddvq_u8(acc);
}

/* ----------------------------------------------------- synthetic rows -- */
/*
 * One q4_k row is generated first; the q4_1 row is its exact repack, the same
 * integers with D = d*sc and M = -dmin*m rounded to fp16 and the nibbles
 * re-laid into pinfer's [2k,2k+1] packing. So the two buffers hold the *same
 * weights* and the only difference between the two timings is the bytes.
 */
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

static uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u;
}
static float f16_to_f32(uint16_t u) {
    __fp16 h; memcpy(&h, &u, 2); return (float)h;
}

static void gen_q4k_row(uint8_t *dst, uint32_t cols) {
    for (uint32_t sb = 0; sb < cols / Q4K_SB; sb++) {
        uint8_t *b = dst + (size_t)sb * Q4K_BB;
        uint16_t d = f32_to_f16(0.01f + (float)(rnd() % 100) * 1e-4f);
        uint16_t dm = f32_to_f16(0.005f + (float)(rnd() % 100) * 5e-5f);
        memcpy(b, &d, 2); memcpy(b + 2, &dm, 2);
        for (int i = 0; i < 12; i++) b[4 + i] = (uint8_t)rnd();
        for (int i = 0; i < 128; i++) b[16 + i] = (uint8_t)rnd();
    }
}

/* the q4_k row's weights as floats, in k order */
static void q4k_ref_row(const uint8_t *src, uint32_t cols, float *out) {
    for (uint32_t sb = 0; sb < cols / Q4K_SB; sb++) {
        const uint8_t *b = src + (size_t)sb * Q4K_BB;
        float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        float dm = f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
        for (int s = 0; s < 8; s++) {
            int sc, mn; q4k_scale_min(b + 4, s, &sc, &mn);
            const uint8_t *q = b + 16 + 32 * (s / 2);
            for (int k = 0; k < 32; k++) {
                int v = (s & 1) ? (q[k] >> 4) : (q[k] & 0x0F);
                out[(size_t)sb * Q4K_SB + 32 * s + k] = d * (float)sc * (float)v
                                                      - dm * (float)mn;
            }
        }
    }
}

/* the exact repack tools/pinfer_tools/quant.py does: D = d*sc, M = -dmin*m,
 * the nibbles carried across and re-interleaved into pinfer's packing */
static void q4k_to_q4_1_row(const uint8_t *src, uint8_t *dst, uint32_t cols) {
    uint32_t nb = cols / PN_QK;
    uint16_t *wd = (uint16_t *)dst, *wm = wd + nb;
    uint8_t *wq = dst + pn_q4_qoff(cols);
    for (uint32_t sb = 0; sb < cols / Q4K_SB; sb++) {
        const uint8_t *b = src + (size_t)sb * Q4K_BB;
        float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
        float dm = f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
        for (int s = 0; s < 8; s++) {
            int sc, mn; q4k_scale_min(b + 4, s, &sc, &mn);
            uint32_t blk = sb * 8 + (uint32_t)s;
            wd[blk] = f32_to_f16(d * (float)sc);
            wm[blk] = f32_to_f16(-dm * (float)mn);
            const uint8_t *q = b + 16 + 32 * (s / 2);
            uint8_t *o = wq + (size_t)blk * (PN_QK / 2);
            for (int k = 0; k < 16; k++) {
                int lo = (s & 1) ? (q[2 * k] >> 4)     : (q[2 * k] & 0x0F);
                int hi = (s & 1) ? (q[2 * k + 1] >> 4) : (q[2 * k + 1] & 0x0F);
                o[k] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
}

/* ------------------------------------------------------------- harness -- */

typedef float (*dotfn)(const void *, uint32_t, const int8_t *, const float *,
                       const float *);

typedef struct { const char *name; dotfn fn; const uint8_t *w; size_t rb;
                 int plain; int gemm; } variant;

static uint32_t g_cols, g_rows;
static int g_nth;
static const variant *g_v;
static float *g_out;
static const int8_t *g_xq_i, *g_xq_p;   /* deinterleaved / plain activations */
static const float *g_xd, *g_xs;
static int g_plain, g_gemm;
static pn_act8 g_act;
static void *g_scr;
static size_t g_scr_stride;

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void *worker(void *arg) {
    long id = (long)arg;
    uint32_t per = (g_rows + (uint32_t)g_nth - 1) / (uint32_t)g_nth;
    per = (per + 3u) & ~3u;
    uint32_t r0 = per * (uint32_t)id, r1 = r0 + per;
    if (r1 > g_rows) r1 = g_rows;
    if (g_gemm) {
        pn_k_gemm_i8(g_out, g_rows, r0, r1, g_v->w, g_v->rb, PN_Q4_1, g_cols,
                     &g_act, (char *)g_scr + (size_t)id * g_scr_stride);
        return NULL;
    }
    const int8_t *xq = g_plain ? g_xq_p : g_xq_i;
    for (uint32_t r = r0; r < r1; r++)
        g_out[r] = g_v->fn(g_v->w + (size_t)r * g_v->rb, g_cols, xq, g_xd, g_xs);
    return NULL;
}

static double run_pass(const variant *v) {
    g_v = v; g_plain = v->plain; g_gemm = v->gemm;
    double t0 = now_ms();
    if (g_nth == 1) { worker((void *)0); }
    else {
        pthread_t th[16];
        for (long i = 0; i < g_nth; i++) pthread_create(&th[i], NULL, worker, (void *)i);
        for (long i = 0; i < g_nth; i++) pthread_join(th[i], NULL);
    }
    return now_ms() - t0;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "verify";
    double mb = argc > 2 ? atof(argv[2]) : 512.0;
    g_nth = argc > 3 ? atoi(argv[3]) : 2;
    int reps = argc > 4 ? atoi(argv[4]) : 5;
    uint32_t cols = argc > 5 ? (uint32_t)atoi(argv[5]) : 4096u;

    int l1 = !strcmp(mode, "l1");
    if (l1) g_nth = 1;
    g_cols = cols;
    size_t rb1 = pn_row_bytes(PN_Q4_1, g_cols);
    size_t rbk = (size_t)(g_cols / Q4K_SB) * Q4K_BB;
    g_rows = l1 ? 4u : (uint32_t)(mb * 1e6 / (double)rb1);
    g_rows &= ~3u; if (g_rows < 4) g_rows = 4;

    uint8_t *w1 = pn_alloc((size_t)g_rows * rb1);
    uint8_t *wk = pn_alloc((size_t)g_rows * rbk);
    for (uint32_t r = 0; r < g_rows; r++) {
        gen_q4k_row(wk + (size_t)r * rbk, g_cols);
        q4k_to_q4_1_row(wk + (size_t)r * rbk, w1 + (size_t)r * rb1, g_cols);
    }

    uint32_t nb = g_cols / PN_QK;
    float *x = pn_alloc((size_t)g_cols * sizeof(float));
    for (uint32_t k = 0; k < g_cols; k++)
        x[k] = (float)((k * 37 % 211) - 105) / 128.0f;
    int8_t *xqi = pn_alloc(g_cols), *xqp = pn_alloc(g_cols);
    float *xd = pn_alloc((size_t)(nb + 1) * sizeof(float));
    float *xs = pn_alloc((size_t)(nb + 1) * sizeof(float));
    pn_k_quantize_row_i8(x, xqi, xd, xs, g_cols, 1);
    pn_k_quantize_row_i8(x, xqp, xd, xs, g_cols, 0);
    g_xq_i = xqi; g_xq_p = xqp; g_xd = xd; g_xs = xs;
    g_out = pn_alloc((size_t)g_rows * sizeof(float));
    g_act = (pn_act8){ xqi, xd, xs, g_cols, nb + 1, 1 };
    g_scr_stride = (pn_k_scratch_bytes(g_cols) + 63) & ~(size_t)63;
    g_scr = pn_alloc(g_scr_stride * 16);

    const variant vs[] = {
        { "q4_1 (engine)", NULL,           w1, rb1, 0, 1 },
        { "q4_1 (here)  ", dot_q4_i8,      w1, rb1, 0, 0 },
        { "q4_k         ", dot_q4k_i8,     wk, rbk, 1, 0 },
        { "q4_k noscale ", dot_q4k_noscale, wk, rbk, 1, 0 },
        { "q4_1 loads   ", dot_q4_loads,   w1, rb1, 0, 0 },
        { "q4_k loads   ", dot_q4k_loads,  wk, rbk, 1, 0 },
    };
    int nv = (int)(sizeof vs / sizeof vs[0]);

    if (!strcmp(mode, "verify")) {
        float *wf = pn_alloc((size_t)g_cols * sizeof(float));
        float *af = pn_alloc((size_t)g_cols * sizeof(float));
        for (uint32_t k = 0; k < g_cols; k++)
            af[k] = xd[k / PN_QK] * (float)xqp[k];
        double worst1 = 0, worstk = 0, scale = 0;
        for (uint32_t r = 0; r < (g_rows < 64 ? g_rows : 64); r++) {
            q4k_ref_row(wk + (size_t)r * rbk, g_cols, wf);
            double ref = 0;
            for (uint32_t k = 0; k < g_cols; k++) ref += (double)wf[k] * af[k];
            double e1 = fabs(dot_q4_i8(w1 + (size_t)r * rb1, g_cols, xqi, xd, xs) - ref);
            double ek = fabs(dot_q4k_i8(wk + (size_t)r * rbk, g_cols, xqp, xd, xs) - ref);
            if (e1 > worst1) worst1 = e1;
            if (ek > worstk) worstk = ek;
            if (fabs(ref) > scale) scale = fabs(ref);
        }
        printf("verify: cols %u, |dot| up to %.3f\n", g_cols, scale);
        printf("  q4_1 repack vs float ref   max abs err %.6f  (%.3g relative)\n",
               worst1, worst1 / scale);
        printf("  q4_k kernel vs float ref   max abs err %.6f  (%.3g relative)\n",
               worstk, worstk / scale);
        return worstk / scale > 1e-5 ? 1 : 0;
    }

    double weights = (double)g_rows * (double)g_cols;
    printf("q4kbench %s: %u rows x %u cols = %.1f Mweights, %d readers, "
           "q4_1 %.1f MB / q4_k %.1f MB\n", mode, g_rows, g_cols, weights / 1e6,
           g_nth, (double)g_rows * rb1 / 1e6, (double)g_rows * rbk / 1e6);

    uint64_t iters = l1 ? (uint64_t)(4e9 / (weights * 2)) : 1;
    if (iters < 1) iters = 1;
    if (l1) printf("  L1-resident, one core, %llu passes per rep\n",
                   (unsigned long long)iters);
    printf("  %-13s %10s %10s %10s %9s\n",
           "variant", "ms", "GB/s", "ns/kw", "vs q4_1");
    double base = 0;
    for (int i = 0; i < nv; i++) {
        double best = 1e30;
        for (int r = 0; r < reps; r++) {
            double t0 = now_ms();
            for (uint64_t it = 0; it < iters; it++) run_pass(&vs[i]);
            double ms = (now_ms() - t0) / (double)iters;
            if (ms < best) best = ms;
        }
        double bytes = (double)g_rows * (double)vs[i].rb;
        double nskw = best * 1e6 / weights * 1000.0;
        if (!i) base = best;
        printf("  %-13s %10.3f %10.2f %10.4f %8.2f%%\n", vs[i].name, best,
               bytes / best / 1e6, nskw, (best / base - 1.0) * 100.0);
    }
    return 0;
}
