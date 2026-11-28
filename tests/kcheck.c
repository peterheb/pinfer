/* Every backend kernel against a reference written here, in double.
 *
 * The point of this test is not "does the matmul work". It is that a tuned
 * backend and backend/ref must agree, and the only way to make that a claim
 * rather than a hope is to compute the same arithmetic a third time, from the
 * definition, in a place neither of them can influence. The int8 path is
 * integer, so the reference dequantises *both* operands exactly and dots them
 * in float64: any disagreement past fp32 rounding is a real one.
 *
 * The int8 gemm is then held to more than that: to backend/ref itself, bit
 * for bit, on every path the backend has - decode, a verify chunk, a prefill
 * panel, a row a split leaves over, the head's scattered rows (check_exact).
 * The float order is part of ref's definition (backend/kernels.h), so a
 * position does not answer differently for having come through a different
 * kernel.
 *
 *     ./tests/kcheck [model.pnf]
 *     ./tests/kcheck --exact [model.pnf]          only that check
 *     ./tests/kcheck --exact-report [model.pnf]   list differences, do not fail
 *
 * With a file it also runs real weight rows, which is how a layout mistake
 * that random data cannot produce - a row whose scales are all one sign, a
 * column count that is not a multiple of 256 - gets caught.
 */
#include "pinfer.h"
#include "kernels.h"
#include "os.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>

static int g_bad = 0;
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;

static float frand(void) {
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    uint32_t x = (uint32_t)((g_rng * 0x2545F4914F6CDD1Dull) >> 40);
    return (float)x / 4194304.0f - 1.0f;         /* [-1, 3): 24 bits over 2^22 */
}

/* ------------------------------------------------- reference dequant --- */

/* Written from the layout comment in pnf.h, not from backend/ref. */
static void ref_dequant(double *out, const void *row, uint32_t type, uint32_t n) {
    uint32_t nb = n / PN_QK;
    if (type == PN_F32) {
        const float *f = row;
        for (uint32_t i = 0; i < n; i++) out[i] = f[i];
    } else if (type == PN_Q8_0) {
        const uint16_t *d = row;
        const int8_t *q = (const int8_t *)row + pn_q8_qoff(n);
        for (uint32_t b = 0; b < nb; b++)
            for (uint32_t k = 0; k < PN_QK; k++)
                out[b * PN_QK + k] = (double)q[b * PN_QK + k]
                                   * (double)pn_f16_to_f32_portable(d[b]);
    } else if (type == PN_Q4_0) {
        const uint16_t *d = row;
        const uint8_t *q = (const uint8_t *)row + pn_q40_qoff(n);
        for (uint32_t b = 0; b < nb; b++)
            for (uint32_t k = 0; k < PN_QK; k++) {
                /* ggml's nibble order: byte j is weights j and j+16 */
                uint8_t byte = q[b * (PN_QK / 2) + (k & 15)];
                uint32_t nib = (k < 16) ? (byte & 15) : (byte >> 4);
                out[b * PN_QK + k] = ((double)nib - 8.0)
                                   * (double)pn_f16_to_f32_portable(d[b]);
            }
    } else if (type == PN_Q6_K) {
        const unsigned char *b = row;
        for (uint32_t sb = 0; sb < pn_nsuper(n); sb++, b += PN_Q6K_BB) {
            double d = pn_f16_to_f32_portable((uint16_t)(b[208] | (b[209] << 8)));
            const signed char *sc = (const signed char *)(b + 192);
            for (int i = 0; i < PN_QK_K; i++)
                out[(size_t)sb * PN_QK_K + i] = d * sc[i / 16]
                                              * (double)pn_q6k_quant(b, i);
        }
    } else if (type == PN_Q4_K) {
        const unsigned char *b = row;
        for (uint32_t sb = 0; sb < pn_nsuper(n); sb++, b += PN_Q4K_BB) {
            double d  = pn_f16_to_f32_portable((uint16_t)(b[0] | (b[1] << 8)));
            double dm = pn_f16_to_f32_portable((uint16_t)(b[2] | (b[3] << 8)));
            for (int s = 0; s < 8; s++) {
                int sc, mn;
                pn_q4k_scale_min(b + 4, s, &sc, &mn);
                const unsigned char *q = b + 16 + 32 * (s / 2);
                for (int k = 0; k < PN_QK; k++) {
                    unsigned nib = (s & 1) ? (q[k] >> 4) : (q[k] & 15);
                    out[(size_t)sb * PN_QK_K + 32 * s + k] =
                        d * sc * (double)nib - dm * mn;
                }
            }
        }
    } else {
        const uint16_t *d = row, *m = d + nb;
        const uint8_t *q = (const uint8_t *)row + pn_q4_qoff(n);
        for (uint32_t b = 0; b < nb; b++)
            for (uint32_t k = 0; k < PN_QK; k++) {
                uint8_t byte = q[b * (PN_QK / 2) + (k >> 1)];
                uint32_t nib = (k & 1) ? (byte >> 4) : (byte & 15);
                out[b * PN_QK + k] = (double)nib * (double)pn_f16_to_f32_portable(d[b])
                                   + (double)pn_f16_to_f32_portable(m[b]);
            }
    }
}

static void make_row(void *row, uint32_t type, uint32_t cols) {
    uint32_t nb = cols / PN_QK;
    memset(row, 0, pn_row_bytes(type, cols));
    if (type == PN_Q6_K) {
        /* the int8 scale runs to +/-127 and the six-bit value to +/-32, so d
         * is ~1/64 of q4_1's to keep |out| in the same range as the rest. Both
         * scale signs are generated: a sign-extension bug in a backend's
         * widen cannot hide behind all-positive scales. */
        unsigned char *b = row;
        for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++, b += PN_Q6K_BB) {
            for (int i = 0; i < 192; i++)
                b[i] = (unsigned char)(int)((frand() + 1.0f) * 127.9f);
            for (int i = 0; i < 16; i++)
                b[192 + i] = (unsigned char)(signed char)(int)(frand() * 60.0f);
            uint16_t d = pn_f32_to_f16_portable(0.0004f * (frand() + 1.2f));
            b[208] = (unsigned char)(d & 0xFF);
            b[209] = (unsigned char)(d >> 8);
        }
        return;
    }
    if (type == PN_Q4_K) {
        /* d*sc and dmin*m are the effective scale and min, and sc/m run to
         * 63, so the super-scales are ~1/32 of q4_1's to keep |out| in the
         * same range as every other case here. */
        unsigned char *b = row;
        for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++, b += PN_Q4K_BB) {
            uint16_t d  = pn_f32_to_f16_portable(0.0007f * (frand() + 1.2f));
            uint16_t dm = pn_f32_to_f16_portable(0.01f * frand());
            b[0] = (unsigned char)(d & 0xFF);  b[1] = (unsigned char)(d >> 8);
            b[2] = (unsigned char)(dm & 0xFF); b[3] = (unsigned char)(dm >> 8);
            for (int i = 0; i < 12; i++)
                b[4 + i] = (unsigned char)(int)((frand() + 1.0f) * 127.9f);
            for (int i = 0; i < 128; i++)
                b[16 + i] = (unsigned char)(int)((frand() + 1.0f) * 127.9f);
        }
        return;
    }
    if (type == PN_Q4_0) {
        /* the nibble is 0..15 biased by -8, so |value| is at most 8d: d is
         * twice q4_1's to keep |out| in the range the rest of these use */
        uint16_t *d = row;
        uint8_t *q = (uint8_t *)row + pn_q40_qoff(cols);
        for (uint32_t b = 0; b < nb; b++)
            d[b] = pn_f32_to_f16_portable(0.04f * (frand() + 1.2f));
        for (uint32_t i = 0; i < nb * PN_QK / 2; i++)
            q[i] = (uint8_t)((int)((frand() + 1.0f) * 7.9f) & 15)
                 | (uint8_t)(((int)((frand() + 1.0f) * 7.9f) & 15) << 4);
        return;
    }
    if (type == PN_Q8_0) {
        uint16_t *d = row;
        int8_t *q = (int8_t *)row + pn_q8_qoff(cols);
        for (uint32_t b = 0; b < nb; b++) d[b] = pn_f32_to_f16_portable(0.01f * (frand() + 1.2f));
        for (uint32_t i = 0; i < nb * PN_QK; i++) q[i] = (int8_t)(int)(frand() * 127.0f);
    } else {
        uint16_t *d = row, *m = d + nb;
        uint8_t *q = (uint8_t *)row + pn_q4_qoff(cols);
        for (uint32_t b = 0; b < nb; b++) {
            d[b] = pn_f32_to_f16_portable(0.02f * (frand() + 1.2f));
            m[b] = pn_f32_to_f16_portable(0.3f * frand());
        }
        for (uint32_t i = 0; i < nb * PN_QK / 2; i++)
            q[i] = (uint8_t)((int)((frand() + 1.0f) * 7.9f) & 15)
                 | (uint8_t)(((int)((frand() + 1.0f) * 7.9f) & 15) << 4);
    }
}

/* ------------------------------------------------------------- gemm --- */

static void check(const char *what, double got, double want, double amax) {
    double tol = 1e-4 * amax + 1e-6;
    if (fabs(got - want) > tol) {
        printf("  FAIL %s: %.8g vs %.8g (tol %.3g)\n", what, got, want, tol);
        g_bad++;
    }
}

static void gemm_case(uint32_t type, uint32_t cols, uint32_t rows, uint32_t T) {
    size_t rb = pn_row_bytes(type, cols);
    char  *w  = pn_alloc(rb * rows);
    float *x  = pn_alloc((size_t)T * cols * sizeof(float));
    for (uint32_t r = 0; r < rows; r++) make_row(w + r * rb, type, cols);
    for (size_t i = 0; i < (size_t)T * cols; i++) x[i] = frand() * 2.0f;

    uint32_t bstride = cols / PN_QK + 1;
    int8_t *xq = pn_alloc((size_t)T * cols);
    float  *xd = pn_alloc((size_t)T * bstride * sizeof(float));
    float  *xs = pn_alloc((size_t)T * bstride * sizeof(float));
    int deint = pn_k_act_deinterleave(type, T);
    for (uint32_t t = 0; t < T; t++)
        pn_k_quantize_row_i8(x + (size_t)t * cols, xq + (size_t)t * cols,
                             xd + (size_t)t * bstride, xs + (size_t)t * bstride,
                             cols, deint);

    /* The reference: both operands dequantised exactly, dotted in double.
     * The activation is read back from its int8 form, because that is the
     * number the kernel actually multiplies. */
    double *wd = pn_alloc((size_t)cols * sizeof(double));
    double *want = pn_alloc((size_t)T * rows * sizeof(double));
    double amax = 0;
    for (uint32_t r = 0; r < rows; r++) {
        ref_dequant(wd, w + r * rb, type, cols);
        for (uint32_t t = 0; t < T; t++) {
            const int8_t *q = xq + (size_t)t * cols;
            const float  *d = xd + (size_t)t * bstride;
            double acc = 0;
            for (uint32_t k = 0; k < cols; k++) {
                uint32_t lane = deint ? (k / PN_QK) * PN_QK + (k & 1) * 16 + ((k % PN_QK) >> 1) : k;
                acc += wd[k] * ((double)q[lane] * (double)d[k / PN_QK]);
            }
            want[(size_t)t * rows + r] = acc;
            if (fabs(acc) > amax) amax = fabs(acc);
        }
    }

    float *out = pn_alloc((size_t)T * rows * sizeof(float));
    void  *scratch = pn_alloc(pn_k_scratch_bytes(cols) + 64);
    pn_act8 a = { xq, xd, xs, cols, bstride, T };

    /* Every split the matmul can hand a backend, including ones that do not
     * land on a four-row panel boundary. */
    const uint32_t cuts[] = { 0, 1, 3, 4, 7, rows / 2, rows };
    uint32_t prev = 0;
    for (unsigned i = 0; i < sizeof cuts / sizeof cuts[0]; i++) {
        uint32_t r1 = cuts[i] > rows ? rows : cuts[i];
        if (r1 <= prev) continue;
        pn_k_gemm_i8(out, rows, prev, r1, w, rb, type, cols, &a, scratch);
        prev = r1;
    }
    if (prev < rows) pn_k_gemm_i8(out, rows, prev, rows, w, rb, type, cols, &a, scratch);

    int bad0 = g_bad;
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t r = 0; r < rows; r++) {
            char nm[64];
            snprintf(nm, sizeof nm, "%s cols=%u T=%u r=%u t=%u",
                     pn_type_name(type), cols, T, r, t);
            check(nm, out[(size_t)t * rows + r], want[(size_t)t * rows + r], amax);
            if (g_bad > bad0 + 4) { t = T; break; }
        }
    printf("%-5s cols %5u rows %3u T %3u  |out|max %8.2f  %s\n",
           pn_type_name(type), cols, rows, T, amax, g_bad == bad0 ? "ok" : "FAIL");

    free(w); free(x); free(xq); free(xd); free(xs);
    free(wd); free(want); free(out); free(scratch);
}

/* --------------------------------------------- the int8 paths, exactly --- */
/*
 * gemm_case above holds every split to a tolerance, which is all a backend
 * against the definition in double can be held to. This holds the backend to
 * itself and to backend/ref bit for bit, because the integer sums are exact
 * and the order the float side adds them in is fixed (backend/kernels.h): a
 * row's value must not depend on how many columns came with it, how its rows
 * were cut, or which kernel the backend chose for that shape. A position a
 * warm request decodes at T=1 is the one a cold prefill computes in a chunk,
 * and the two answers have to be the same float.
 *
 * Every row is computed these ways and compared as bits:
 *   ref    backend/ref's gemm (tests/kref.c), the whole chunk
 *   chunk  the backend, all T columns, rows in one call
 *   cuts   the same in odd cuts, so that rows fall outside every panel
 *   col    the backend, one column at a time (T = 1), every row in one call
 *   row    the backend, T = 1, the rows as a scattered list (pn_k_gemv_rows,
 *          the two-stage head's exact rows) and one gemm call per row
 */
void kref_gemm_i8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                  const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                  const pn_act8 *a, void *scratch);

static int g_exact_strict = 1;   /* --exact-report: count, print, do not fail */
static int g_exact_quiet = 0;    /* an exempt backend: the totals line only */

/* The backends whose decode and short-chunk kernels do not yet add a row up
 * in ref's order, and so are exempt from failing on it: the check still runs
 * on them and prints every difference. Their order is the panel's - one
 * chain a row - and on these two it has so far cost decode: avx2 -3% on
 * q8_0, q4_k and q6_k files, neon-dp -10% on q4_k and -13% on q6_k at two
 * readers. The climb that is to take them off this list is
 * backend/avx2/CLIMB.md and backend/neon-dp/CLIMB.md, "One order". */
static int exact_exempt(void) {
    return !strcmp(pn_backend_name, "avx2") || !strcmp(pn_backend_name, "neon-dp");
}
static long g_prompt_diff;       /* pn_k_gemm_i8_panel, a column against T */
static long g_exact_diff[5];     /* chunk/ref, chunk/col, col/row, cuts/chunk, col/one */

/* T columns quantised the way the backend wants them at width Tq */
static void exact_quant(const float *x, uint32_t cols, uint32_t T, uint32_t type,
                        uint32_t Tq, int8_t *q, float *d, float *s,
                        uint32_t bstride) {
    int deint = pn_k_act_deinterleave(type, Tq);
    for (uint32_t t = 0; t < T; t++)
        pn_k_quantize_row_i8(x + (size_t)t * cols, q + (size_t)t * cols,
                             d + (size_t)t * bstride, s + (size_t)t * bstride,
                             cols, deint);
}

static long bits_differ(const float *a, const float *b, size_t n, size_t *first) {
    long n_bad = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, a + i, 4); memcpy(&ub, b + i, 4);
        if (ua != ub) { if (!n_bad) *first = i; n_bad++; }
    }
    return n_bad;
}

static void exact_case(const char *name, uint32_t type, uint32_t cols,
                       uint32_t rows, uint32_t T, const char *w) {
    size_t rb = pn_row_bytes(type, cols);
    char *own = NULL;
    if (!w) {
        own = pn_alloc(rb * rows);
        for (uint32_t r = 0; r < rows; r++) make_row(own + r * rb, type, cols);
        w = own;
    }
    uint32_t bstride = cols / PN_QK + 1;
    float  *x  = pn_alloc((size_t)T * cols * sizeof(float));
    for (size_t i = 0; i < (size_t)T * cols; i++) x[i] = frand() * 2.0f;
    int8_t *qn = pn_alloc((size_t)T * cols), *qT = pn_alloc((size_t)T * cols),
           *q1 = pn_alloc((size_t)T * cols);
    float *dn = pn_alloc((size_t)T * bstride * 4), *sn = pn_alloc((size_t)T * bstride * 4);
    float *dT = pn_alloc((size_t)T * bstride * 4), *sT = pn_alloc((size_t)T * bstride * 4);
    float *d1 = pn_alloc((size_t)T * bstride * 4), *s1 = pn_alloc((size_t)T * bstride * 4);
    /* ref's gemm gets the backend's own integers in their natural order: the
     * quantiser is held to ref elsewhere, and what is compared here is only
     * the order the float side adds the block sums in */
    for (uint32_t t = 0; t < T; t++)
        pn_k_quantize_row_i8(x + (size_t)t * cols, qn + (size_t)t * cols,
                             dn + (size_t)t * bstride, sn + (size_t)t * bstride,
                             cols, 0);
    exact_quant(x, cols, T, type, T, qT, dT, sT, bstride);
    exact_quant(x, cols, T, type, 1, q1, d1, s1, bstride);

    size_t n = (size_t)T * rows;
    float *o_ref = pn_alloc(n * 4), *o_chunk = pn_alloc(n * 4), *o_cuts = pn_alloc(n * 4);
    float *o_col = pn_alloc(n * 4), *o_row = pn_alloc(n * 4), *o_one = pn_alloc(n * 4);
    /* the list the head would hand over: scattered, not ascending */
    int32_t *list = pn_alloc((size_t)rows * sizeof(int32_t));
    for (uint32_t i = 0; i < rows; i++) list[i] = (int32_t)((i * 7 + 3) % rows);
    void *scratch = pn_alloc(pn_k_scratch_bytes(cols) + 64);

    pn_act8 an = { qn, dn, sn, cols, bstride, T };
    kref_gemm_i8(o_ref, rows, 0, rows, w, rb, type, cols, &an, NULL);

    pn_act8 aT = { qT, dT, sT, cols, bstride, T };
    pn_k_gemm_i8(o_chunk, rows, 0, rows, w, rb, type, cols, &aT, scratch);
    const uint32_t cuts[] = { 1, 3, 4, 7, 8, 9, rows / 2 + 1, rows };
    uint32_t prev = 0;
    for (unsigned i = 0; i < sizeof cuts / sizeof cuts[0]; i++) {
        uint32_t r1 = cuts[i] > rows ? rows : cuts[i];
        if (r1 <= prev) continue;
        pn_k_gemm_i8(o_cuts, rows, prev, r1, w, rb, type, cols, &aT, scratch);
        prev = r1;
    }

    for (uint32_t t = 0; t < T; t++) {
        pn_act8 a1 = { q1 + (size_t)t * cols, d1 + (size_t)t * bstride,
                       s1 + (size_t)t * bstride, cols, bstride, 1 };
        float *oc = pn_alloc((size_t)rows * 4), *or1 = pn_alloc((size_t)rows * 4),
              *oo = pn_alloc((size_t)rows * 4);
        pn_k_gemm_i8(oc, rows, 0, rows, w, rb, type, cols, &a1, scratch);
        pn_k_gemv_rows(or1, list, rows, w, rb, type, cols, &a1, scratch);
        for (uint32_t r = 0; r < rows; r++)
            pn_k_gemm_i8(oo, rows, r, r + 1, w, rb, type, cols, &a1, scratch);
        for (uint32_t r = 0; r < rows; r++) {
            o_col[(size_t)t * rows + r] = oc[r];
            o_row[(size_t)t * rows + r] = or1[r];
            o_one[(size_t)t * rows + r] = oo[r];
        }
        free(oc); free(or1); free(oo);
    }

    /* The prompt's order (pn_k_gemm_i8_panel), which every backend is held
     * to whatever its exemption above: a column's answer must not depend on
     * T, in whole and in the same odd cuts, because a cold prefill chunk and
     * a warm request's re-forwarded last token are the same position. */
    long pdiff = 0;
    {
        float *pc = pn_alloc(n * 4), *pk = pn_alloc(n * 4), *p1 = pn_alloc(n * 4);
        pn_k_gemm_i8_panel(pc, rows, 0, rows, w, rb, type, cols, &aT, scratch);
        uint32_t pv = 0;
        for (unsigned i = 0; i < sizeof cuts / sizeof cuts[0]; i++) {
            uint32_t c1 = cuts[i] > rows ? rows : cuts[i];
            if (c1 <= pv) continue;
            pn_k_gemm_i8_panel(pk, rows, pv, c1, w, rb, type, cols, &aT, scratch);
            pv = c1;
        }
        for (uint32_t t = 0; t < T; t++) {
            pn_act8 a1 = { q1 + (size_t)t * cols, d1 + (size_t)t * bstride,
                           s1 + (size_t)t * bstride, cols, bstride, 1 };
            float *oc = pn_alloc((size_t)rows * 4), *ok = pn_alloc((size_t)rows * 4);
            pn_k_gemm_i8_panel(oc, rows, 0, rows, w, rb, type, cols, &a1, scratch);
            pv = 0;
            for (unsigned i = 0; i < sizeof cuts / sizeof cuts[0]; i++) {
                uint32_t c1 = cuts[i] > rows ? rows : cuts[i];
                if (c1 <= pv) continue;
                pn_k_gemm_i8_panel(ok, rows, pv, c1, w, rb, type, cols, &a1, scratch);
                pv = c1;
            }
            for (uint32_t r = 0; r < rows; r++) {
                uint32_t u0, u1, u2, u3;
                memcpy(&u0, oc + r, 4); memcpy(&u1, pc + (size_t)t * rows + r, 4);
                memcpy(&u2, ok + r, 4); memcpy(&u3, pk + (size_t)t * rows + r, 4);
                pdiff += (u0 != u1) + (u2 != u3);
            }
            free(oc); free(ok);
        }
        free(pc); free(pk); free(p1);
    }
    if (pdiff) {
        printf("  FAIL prompt order %-22s %-5s cols %5u T %3u: %ld values depend on T\n",
               name, pn_type_name(type), cols, T, pdiff);
        g_bad++;
    }
    g_prompt_diff += pdiff;

    size_t f[5] = { 0, 0, 0, 0, 0 };
    const float *A[5] = { o_chunk, o_chunk, o_col, o_cuts, o_col };
    const float *B[5] = { o_ref,   o_col,   o_row, o_chunk, o_one };
    static const char *what[5] = { "chunk/ref", "chunk/col", "col/row", "cuts/chunk", "col/one" };
    long d[5];
    int any = 0;
    for (int i = 0; i < 5; i++) {
        d[i] = bits_differ(A[i], B[i], n, &f[i]);
        g_exact_diff[i] += d[i];
        any |= d[i] != 0;
    }
    if (any && g_exact_quiet != 1) {
        printf("  exact %-22s %-5s cols %5u T %3u:", name, pn_type_name(type), cols, T);
        for (int i = 0; i < 5; i++)
            if (d[i]) {
                printf("  %s %ld/%zu (t=%zu r=%zu %.9g vs %.9g)", what[i], d[i], n,
                       f[i] / rows, f[i] % rows, A[i][f[i]], B[i][f[i]]);
            }
        printf("\n");
    }
    if (any && g_exact_strict) g_bad++;

    free(own); free(x); free(qn); free(qT); free(q1);
    free(dn); free(sn); free(dT); free(sT); free(d1); free(s1);
    free(o_ref); free(o_chunk); free(o_cuts); free(o_col); free(o_row); free(o_one);
    free(list); free(scratch);
}

/* Every type at the widths and chunk lengths that pick a different kernel on
 * some backend: T = 1 is decode, 2-3 neon-dp's PN_KDOT_T, up to 5 its
 * PN_SMALL_T and up to 8 the verify chunks core/generate.c makes, 9 and 64 a
 * prefill panel with a column tail, 129 past avx2's q6_k bias tile. Widths
 * whose block count is not a multiple of four reach every backend's tail
 * loop; 576 is SmolLM2-135M's hidden width, and 4608 and 8192 pass neon's
 * PN_KSLICE_OVER. Thirteen rows is a panel of eight plus five, three of four
 * plus one. */
static void check_exact(void) {
    const uint32_t Ts[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 64, 129 };
    const uint32_t w32[] = { 32, 96, 160, 576, 2048, 4608 };
    const uint32_t wK[]  = { 256, 768, 2048, 4608, 8192 };
    const uint32_t ty32[] = { PN_Q8_0, PN_Q4_1, PN_Q4_0 };
    const uint32_t tyK[]  = { PN_Q4_K, PN_Q6_K };
    for (unsigned y = 0; y < 3; y++)
        for (unsigned w = 0; w < sizeof w32 / sizeof w32[0]; w++)
            for (unsigned t = 0; t < sizeof Ts / sizeof Ts[0]; t++)
                exact_case("random", ty32[y], w32[w], 13, Ts[t], NULL);
    for (unsigned y = 0; y < 2; y++)
        for (unsigned w = 0; w < sizeof wK / sizeof wK[0]; w++)
            for (unsigned t = 0; t < sizeof Ts / sizeof Ts[0]; t++)
                exact_case("random", tyK[y], wK[w], 13, Ts[t], NULL);
    printf("exact: chunk/ref %ld  chunk/col %ld  col/row %ld  cuts/chunk %ld  col/one %ld"
           "  values differ\n", g_exact_diff[0], g_exact_diff[1], g_exact_diff[2],
           g_exact_diff[3], g_exact_diff[4]);
    printf("prompt order: %ld values depend on T\n", g_prompt_diff);
}

/* ------------------------------------------- every int8 dot product --- */
/*
 * A backend that picks its int8 instruction at run time (pn_k_dot:
 * backend/avx2's VPMADDUBSW, or VPDPBUSD where the CPU has VNNI) has one
 * path per instruction, and everything above ran on the one this CPU was
 * given. The integer sums are exact on all of them, so every other path has
 * to give path 0's floats to the bit, on every shape the gemm takes: a
 * chunk, odd cuts, the prompt's panel order, a column alone and the head's
 * scattered rows. "extreme" puts every quant and every activation at the end
 * of its range, where an int16 stage would be the first to overflow.
 */
static void extreme_row(void *row, uint32_t type, uint32_t cols) {
    unsigned char *b = row;
    uint32_t nb = cols / PN_QK;
    if (type == PN_Q8_0) {
        int8_t *q = (int8_t *)row + pn_q8_qoff(cols);
        for (uint32_t i = 0; i < nb * PN_QK; i++) q[i] = frand() < 0 ? -128 : 127;
    } else if (type == PN_Q4_1) {
        memset(b + pn_q4_qoff(cols), 0xFF, (size_t)nb * PN_QK / 2);
    } else if (type == PN_Q4_0) {
        memset(b + pn_q40_qoff(cols), 0xFF, (size_t)nb * PN_QK / 2);
    } else if (type == PN_Q4_K) {
        for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++)
            memset(b + (size_t)sb * PN_Q4K_BB + 16, 0xFF, 128);
    } else {                                    /* q6_k: ql and qh, 63 everywhere */
        for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++)
            memset(b + (size_t)sb * PN_Q6K_BB, 0xFF, 192);
    }
}

/* Every shape, on the path in use, into o[5 * T * rows]. */
static void dot_shapes(float *o, uint32_t type, uint32_t cols, uint32_t rows, uint32_t T,
                       const char *w, const pn_act8 *aT, const pn_act8 *a1, void *scratch) {
    size_t rb = pn_row_bytes(type, cols), n = (size_t)T * rows;
    const uint32_t cuts[] = { 1, 3, 4, 7, 8, 9, rows / 2 + 1, rows };
    pn_k_gemm_i8(o, rows, 0, rows, w, rb, type, cols, aT, scratch);
    uint32_t prev = 0;
    for (unsigned i = 0; i < sizeof cuts / sizeof cuts[0]; i++) {
        uint32_t r1 = cuts[i] > rows ? rows : cuts[i];
        if (r1 <= prev) continue;
        pn_k_gemm_i8(o + n, rows, prev, r1, w, rb, type, cols, aT, scratch);
        prev = r1;
    }
    pn_k_gemm_i8_panel(o + 2 * n, rows, 0, rows, w, rb, type, cols, aT, scratch);
    int32_t list[64];
    for (uint32_t r = 0; r < rows; r++) list[r] = (int32_t)((r * 7 + 3) % rows);
    for (uint32_t t = 0; t < T; t++) {
        pn_k_gemm_i8(o + 3 * n + (size_t)t * rows, 0, 0, rows, w, rb, type, cols,
                     &a1[t], scratch);
        pn_k_gemv_rows(o + 4 * n + (size_t)t * rows, list, rows, w, rb, type, cols,
                       &a1[t], scratch);
    }
}

static long g_dot_diff;

static void dot_case(uint32_t type, uint32_t cols, uint32_t T, int extreme) {
    /* 45 = two sixteen-row panels (avx2's zmm one, or AMX's tiles), an
     * eight-row one and five rows left over, so every panel a backend has
     * meets every other, and a panel follows a panel */
    const uint32_t rows = 45;
    size_t rb = pn_row_bytes(type, cols), n = (size_t)T * rows;
    char *w = pn_alloc(rb * rows);
    for (uint32_t r = 0; r < rows; r++) {
        make_row(w + r * rb, type, cols);
        if (extreme) extreme_row(w + r * rb, type, cols);
    }
    uint32_t bstride = cols / PN_QK + 1;
    float *x = pn_alloc((size_t)T * cols * sizeof(float));
    for (size_t i = 0; i < (size_t)T * cols; i++)
        x[i] = extreme ? (frand() < 0 ? -1.0f : 1.0f) : frand() * 2.0f;
    int8_t *qT = pn_alloc((size_t)T * cols), *q1 = pn_alloc((size_t)T * cols);
    float *dT = pn_alloc((size_t)T * bstride * 4), *sT = pn_alloc((size_t)T * bstride * 4);
    float *d1 = pn_alloc((size_t)T * bstride * 4), *s1 = pn_alloc((size_t)T * bstride * 4);
    exact_quant(x, cols, T, type, T, qT, dT, sT, bstride);
    exact_quant(x, cols, T, type, 1, q1, d1, s1, bstride);
    pn_act8 aT = { qT, dT, sT, cols, bstride, T };
    pn_act8 *a1 = pn_alloc((size_t)T * sizeof(pn_act8));
    for (uint32_t t = 0; t < T; t++)
        a1[t] = (pn_act8){ q1 + (size_t)t * cols, d1 + (size_t)t * bstride,
                           s1 + (size_t)t * bstride, cols, bstride, 1 };
    void *scratch = pn_alloc(pn_k_scratch_bytes(cols) + 64);
    float *o0 = pn_alloc(5 * n * 4), *oi = pn_alloc(5 * n * 4);

    const char *base = pn_k_dot(0), *name;
    dot_shapes(o0, type, cols, rows, T, w, &aT, a1, scratch);
    for (int i = 1; (name = pn_k_dot(i)); i++) {
        dot_shapes(oi, type, cols, rows, T, w, &aT, a1, scratch);
        size_t f = 0;
        long d = bits_differ(oi, o0, 5 * n, &f);
        if (d) {
            static const char *shape[5] = { "chunk", "cuts", "panel", "col", "rows" };
            printf("  FAIL dot %s against %s: %-5s cols %5u T %3u%s: %ld/%zu differ"
                   " (%s t=%zu r=%zu %.9g vs %.9g)\n", name, base, pn_type_name(type),
                   cols, T, extreme ? " extreme" : "", d, 5 * n,
                   shape[f / n], f % n / rows, f % rows, oi[f], o0[f]);
            g_bad++;
        }
        g_dot_diff += d;
    }
    pn_k_dot(0);

    free(w); free(x); free(qT); free(q1); free(dT); free(sT); free(d1); free(s1);
    free(a1); free(scratch); free(o0); free(oi);
}

static void check_dots(void) {
    const char *chosen = pn_k_dot(-1), *name;
    int n = 0;
    printf("int8 dot: %s chosen; this CPU runs", chosen);
    for (int i = 0; (name = pn_k_dot(i)); i++, n++) printf(" %s", name);
    printf("\n");
    if (n > 1) {
        /* 16, 17 and 33 for AMX's columns, sixteen a group: one whole
         * group, and a short last group after one and after two (3, 8 and
         * 9 are a short group alone, 129 one after eight and a second
         * PN_BT block); 1 stays off the tiles */
        const uint32_t Ts[] = { 1, 3, 8, 9, 16, 17, 33, 64, 129 };
        const uint32_t w32[] = { 32, 160, 576, 2048 };
        const uint32_t wK[]  = { 256, 768, 2048 };
        const uint32_t ty32[] = { PN_Q8_0, PN_Q4_1, PN_Q4_0 };
        const uint32_t tyK[]  = { PN_Q4_K, PN_Q6_K };
        int cases = 0;
        for (int e = 0; e < 2; e++)
            for (unsigned t = 0; t < sizeof Ts / sizeof Ts[0]; t++) {
                for (unsigned y = 0; y < 3; y++)
                    for (unsigned w = 0; w < sizeof w32 / sizeof w32[0]; w++, cases++)
                        dot_case(ty32[y], w32[w], Ts[t], e);
                for (unsigned y = 0; y < 2; y++)
                    for (unsigned w = 0; w < sizeof wK / sizeof wK[0]; w++, cases++)
                        dot_case(tyK[y], wK[w], Ts[t], e);
            }
        printf("int8 dot: %d other path%s against %s, %d cases x 5 shapes: %ld values differ\n",
               n - 1, n > 2 ? "s" : "", pn_k_dot(0), cases, g_dot_diff);
    }
    /* back to the one this CPU was given, for whatever runs after this */
    for (int i = 0; (name = pn_k_dot(i)); i++)
        if (!strcmp(name, chosen)) break;
}

/* --------------------------------------------------------- other ops --- */

static void check_dequant(uint32_t type, uint32_t cols) {
    size_t rb = pn_row_bytes(type, cols);
    char *w = pn_alloc(rb);
    make_row(w, type, cols);
    double *want = pn_alloc(cols * sizeof(double));
    float  *got  = pn_alloc(cols * sizeof(float));
    ref_dequant(want, w, type, cols);
    pn_k_dequant_row(got, w, type, cols);
    int bad0 = g_bad;
    for (uint32_t i = 0; i < cols && g_bad < bad0 + 4; i++)
        check("dequant", got[i], want[i], 1.0);
    printf("dequant %-5s cols %5u  %s\n", pn_type_name(type), cols,
           g_bad == bad0 ? "ok" : "FAIL");
    free(w); free(want); free(got);
}

/* n is head_dim in every caller: one cache row is one head's worth of values,
 * converted once and shared by the G query heads that point at it. */
static void check_attn(uint32_t hd, uint32_t G) {
    uint32_t n = hd;
    float *q = pn_alloc((size_t)G * hd * sizeof(float));
    float *o = pn_alloc((size_t)G * hd * sizeof(float));
    float *wt = pn_alloc((size_t)G * sizeof(float));
    uint16_t *kv = pn_alloc((size_t)n * sizeof(uint16_t));
    for (uint32_t i = 0; i < G * hd; i++) q[i] = frand();
    for (uint32_t g = 0; g < G; g++) wt[g] = frand();
    for (uint32_t i = 0; i < n; i++) kv[i] = pn_f32_to_f16_portable(frand());

    float *got = pn_alloc(G * sizeof(float));
    pn_k_attn_scores(got, q, hd, G, kv, n);
    int bad0 = g_bad;
    for (uint32_t g = 0; g < G; g++) {
        double acc = 0;
        for (uint32_t i = 0; i < n; i++)
            acc += (double)q[g * hd + i] * (double)pn_f16_to_f32_portable(kv[i]);
        check("attn_scores", got[g], acc, 1.0);
    }
    memset(o, 0, (size_t)G * hd * sizeof(float));
    pn_k_attn_accum(o, hd, G, wt, kv, n);
    for (uint32_t g = 0; g < G; g++)
        for (uint32_t i = 0; i < n; i++)
            check("attn_accum", o[g * hd + i],
                  (double)wt[g] * (double)pn_f16_to_f32_portable(kv[i]), 1.0);
    printf("attn head_dim %u G %u  %s\n", hd, G, g_bad == bad0 ? "ok" : "FAIL");
    free(q); free(o); free(wt); free(kv); free(got);
}

/* The run-at-a-time entry points replace a loop of the per-position pair, and
 * the claim made for them is bit-for-bit identity, not a tolerance: a kernel
 * that chooses its own traversal must still accumulate each output element
 * from the same operands in the same order. Zero weights are included because
 * the loop that was replaced skipped a position whose weights were all zero
 * and the kernel multiplies by it instead. */
static void check_attn_n(uint32_t hd, uint32_t G, uint32_t n) {
    uint32_t os = n + 7;   /* core's stride is not n either */
    float scale = 1.0f / sqrtf((float)hd);
    float *q  = pn_alloc((size_t)G * hd * sizeof(float));
    uint16_t *kv = pn_alloc((size_t)n * hd * sizeof(uint16_t));
    float *sA = pn_alloc((size_t)G * os * sizeof(float));
    float *sB = pn_alloc((size_t)G * os * sizeof(float));
    float *oA = pn_alloc((size_t)G * hd * sizeof(float));
    float *oB = pn_alloc((size_t)G * hd * sizeof(float));
    for (uint32_t i = 0; i < G * hd; i++) q[i] = frand();
    for (size_t i = 0; i < (size_t)n * hd; i++) kv[i] = pn_f32_to_f16_portable(frand());
    int bad0 = g_bad;

    for (uint32_t j = 0; j < n; j++) {
        float tmp[PN_MAX_GROUP];
        pn_k_attn_scores(tmp, q, hd, G, kv + (size_t)j * hd, hd);
        for (uint32_t g = 0; g < G; g++) sA[(size_t)g * os + j] = tmp[g] * scale;
    }
    float mxA[PN_MAX_GROUP], mxB[PN_MAX_GROUP];
    for (uint32_t g = 0; g < G; g++) {
        mxA[g] = sA[(size_t)g * os];
        for (uint32_t j = 1; j < n; j++)
            if (sA[(size_t)g * os + j] > mxA[g]) mxA[g] = sA[(size_t)g * os + j];
        mxB[g] = -INFINITY;
    }
    pn_k_attn_scores_n(sB, os, q, hd, G, kv, hd, n, hd, scale, mxB);
    for (uint32_t g = 0; g < G; g++)
        if (mxA[g] != mxB[g]) {
            printf("  FAIL attn_scores_n rowmax[%u]: %.9g vs %.9g\n",
                   g, (double)mxB[g], (double)mxA[g]);
            g_bad++;
        }
    for (uint32_t g = 0; g < G && g_bad < bad0 + 5; g++)
        for (uint32_t j = 0; j < n; j++)
            if (sA[(size_t)g * os + j] != sB[(size_t)g * os + j]) {
                printf("  FAIL attn_scores_n[%u][%u]: %.9g vs %.9g\n",
                       g, j, (double)sB[(size_t)g * os + j],
                       (double)sA[(size_t)g * os + j]);
                if (++g_bad >= bad0 + 5) break;
            }

    for (uint32_t g = 0; g < G; g++)
        for (uint32_t j = 0; j < n; j++)
            sA[(size_t)g * os + j] = (j % 7 == 3) ? 0.0f : fabsf(frand());
    memset(oA, 0, (size_t)G * hd * sizeof(float));
    memset(oB, 0, (size_t)G * hd * sizeof(float));
    for (uint32_t j = 0; j < n; j++) {
        float w[PN_MAX_GROUP];
        int any = 0;
        for (uint32_t g = 0; g < G; g++) {
            w[g] = sA[(size_t)g * os + j];
            any |= w[g] != 0.0f;
        }
        if (any) pn_k_attn_accum(oA, hd, G, w, kv + (size_t)j * hd, hd);
    }
    pn_k_attn_accum_n(oB, hd, G, sA, os, kv, hd, n, hd);
    for (uint32_t g = 0; g < G && g_bad < bad0 + 10; g++)
        for (uint32_t d = 0; d < hd; d++)
            if (oA[g * hd + d] != oB[g * hd + d]) {
                printf("  FAIL attn_accum_n[%u][%u]: %.9g vs %.9g\n",
                       g, d, (double)oB[g * hd + d], (double)oA[g * hd + d]);
                if (++g_bad >= bad0 + 10) break;
            }
    printf("attn_n head_dim %u G %u n %u  %s\n",
           hd, G, n, g_bad == bad0 ? "ok" : "FAIL");
    free(q); free(kv); free(sA); free(sB); free(oA); free(oB);
}

/* An image tower's attention block taken whole (pn_k_attn_bidir), where a
 * backend has a form of its own for it: against the block in double, from
 * the same fp16 K and V. Its order is its own (the scores, the softmax's
 * sums, the 1/sum folded into the output), so this is a tolerance, not
 * bits; the gate for the order is a paired nll. The bar is the definition's
 * own error: no more than twice as far from the double block as the larger
 * of the composition on ref's kernels and on this backend's. A wrong lane is
 * O(1). A backend that composes the block from the three kernels above says
 * so (pn_k_attn_bidir_hd) and is reported as such. Rows kvs apart and outputs
 * os apart, as core's cache and output rows are, and R under sixteen for the
 * last block of a head. */
void kref_attn_scores_n(float *out, uint32_t os, const float *q, uint32_t qs,
                        uint32_t G, const uint16_t *k, uint32_t ks,
                        uint32_t n, uint32_t hd, float scale, float *rowmax);
void kref_attn_accum_n(float *o, uint32_t os, uint32_t G, const float *w, uint32_t ws,
                       const uint16_t *v, uint32_t vs, uint32_t n, uint32_t hd);
void kref_softmax_row(float *x, uint32_t n, float mx);

static void check_attn_bidir(uint32_t hd, uint32_t R, uint32_t n) {
    uint32_t qs = hd * 3 + 4, os = hd * 2 + 8, kvs = hd;
    float scale = 1.0f / sqrtf((float)hd);
    float *q = pn_alloc((size_t)R * qs * sizeof(float));
    float *o = pn_alloc((size_t)R * os * sizeof(float));
    uint16_t *k = pn_alloc((size_t)n * kvs * sizeof(uint16_t));
    uint16_t *v = pn_alloc((size_t)n * kvs * sizeof(uint16_t));
    float *sc = pn_alloc((size_t)16 * (n + 64) * sizeof(float));
    double *s = pn_alloc((size_t)n * sizeof(double));
    for (size_t i = 0; i < (size_t)R * qs; i++) q[i] = frand() * 2.0f;
    for (size_t i = 0; i < (size_t)n * kvs; i++) k[i] = pn_f32_to_f16_portable(frand() * 2.0f);
    for (size_t i = 0; i < (size_t)n * kvs; i++) v[i] = pn_f32_to_f16_portable(frand());
    for (size_t i = 0; i < (size_t)R * os; i++) o[i] = 12345.0f;   /* must be overwritten */
    if (!pn_k_attn_bidir_hd(hd)) {
        printf("attn_bidir head_dim %u R %u n %u  composed by core\n", hd, R, n);
        free(q); free(o); free(k); free(v); free(sc); free(s);
        return;
    }
    /* core's fp32 twin of the cache, made as attn_store makes it */
    float *k32 = pn_alloc((size_t)n * kvs * sizeof(float));
    float *v32 = pn_alloc((size_t)n * kvs * sizeof(float));
    pn_k_load_f16(k32, k, n * kvs);
    pn_k_load_f16(v32, v, n * kvs);
    for (size_t i = 0; i < (size_t)n * kvs; i++)
        if (k32[i] != pn_f16_to_f32_portable(k[i]) || v32[i] != pn_f16_to_f32_portable(v[i])) {
            printf("  FAIL load_f16 [%zu]\n", i);
            g_bad++;
            break;
        }
    pn_k_attn_bidir(o, os, q, qs, R, k32, v32, kvs, n, hd, scale, sc);
    free(k32); free(v32);
    /* the same block as core composes it, on this backend's kernels (oc) and
     * on ref's (orf) */
    float *oc = pn_alloc((size_t)R * os * sizeof(float));
    float *orf = pn_alloc((size_t)R * os * sizeof(float));
    float rowmax[16];
    uint32_t srow = n + 64;
    for (uint32_t r = 0; r < R; r++) rowmax[r] = -INFINITY;
    pn_k_attn_scores_n(sc, srow, q, qs, R, k, kvs, n, hd, scale, rowmax);
    for (uint32_t r = 0; r < R; r++) pn_k_softmax_row(sc + (size_t)r * srow, n, rowmax[r]);
    memset(oc, 0, (size_t)R * os * sizeof(float));
    pn_k_attn_accum_n(oc, os, R, sc, srow, v, kvs, n, hd);
    for (uint32_t r = 0; r < R; r++) rowmax[r] = -INFINITY;
    kref_attn_scores_n(sc, srow, q, qs, R, k, kvs, n, hd, scale, rowmax);
    for (uint32_t r = 0; r < R; r++) kref_softmax_row(sc + (size_t)r * srow, n, rowmax[r]);
    memset(orf, 0, (size_t)R * os * sizeof(float));
    kref_attn_accum_n(orf, os, R, sc, srow, v, kvs, n, hd);
    int bad0 = g_bad;
    double worst = 0, wcomp = 0, wref = 0, big = 0;
    for (uint32_t r = 0; r < R; r++) {
        double mx = -1e300, sum = 0;
        for (uint32_t j = 0; j < n; j++) {
            double a = 0;
            for (uint32_t i = 0; i < hd; i++)
                a += (double)q[(size_t)r * qs + i] * pn_f16_to_f32_portable(k[(size_t)j * kvs + i]);
            s[j] = a * scale;
            if (s[j] > mx) mx = s[j];
        }
        for (uint32_t j = 0; j < n; j++) { s[j] = exp(s[j] - mx); sum += s[j]; }
        for (uint32_t d = 0; d < hd; d++) {
            double a = 0;
            for (uint32_t j = 0; j < n; j++) a += s[j] * pn_f16_to_f32_portable(v[(size_t)j * kvs + d]);
            a /= sum;
            double e = fabs(a - (double)o[(size_t)r * os + d]);
            double ec = fabs(a - (double)oc[(size_t)r * os + d]);
            double er = fabs(a - (double)orf[(size_t)r * os + d]);
            if (e > worst) worst = e;
            if (ec > wcomp) wcomp = ec;
            if (er > wref) wref = er;
            if (fabs(a) > big) big = fabs(a);
        }
    }
    double bar = 2 * (wcomp > wref ? wcomp : wref);
    if (!(worst <= bar)) {
        printf("  FAIL attn_bidir max abs %.3g, the compositions %.3g (this backend) %.3g (ref)\n",
               worst, wcomp, wref);
        g_bad++;
    }
    printf("attn_bidir head_dim %u R %u n %u  max abs %.3g (composed %.3g, ref %.3g) of %.3g  %s\n",
           hd, R, n, worst, wcomp, wref, big, g_bad == bad0 ? "ok" : "FAIL");
    free(orf);
    free(oc);
    free(q); free(o); free(k); free(v); free(sc); free(s);
}

/* The softmax row kernel is the one place a backend is allowed to disagree
 * with the reference: a vector exponential is a few ulp where libm's is
 * correctly rounded. Report the error rather than assert bit-equality - the
 * gate for it is a perplexity run, not this test - but fail if it is worse
 * than a few times fp32 epsilon, which would mean a bug and not a polynomial. */
/* The activation quantiser against backend/ref's, every bit of q, d and sum,
 * on blocks a model should never hand it as well as ones it does: a scale
 * just under FLT_MIN and one just over, the 2^-122 where 1/d overflowed,
 * denormals, values near FLT_MAX, and a NaN or an infinity in a lane of each
 * of a block's vectors. kernels.h says what each comes to, and ref is held
 * to that too. */
void kref_quantize_row_i8(const float *x, int8_t *q, float *d, float *sum,
                          uint32_t n, int deinterleave);

static void check_quantize(void) {
    enum { NB = 20, NORMAL = 0, ZERO = 1, NAN_BLOCK = 2 };
    const uint32_t n = NB * PN_QK;
    float x[NB * PN_QK];
    int want[NB] = { 0 };
    for (uint32_t i = 0; i < n; i++) x[i] = frand() * 2.0f;
    /* u in [-1/3, 1), so that a block's largest value is the one set */
    #define BLK(i, v) for (int k = 0; k < PN_QK; k++) { float u = frand() / 3.0f; (void)u; x[(i) * PN_QK + k] = (v); }
    BLK(1, 0.0f);                                 want[1] = ZERO;
    BLK(2, u * 0x1p-122f);                        want[2] = ZERO;
    BLK(3, u * 1e-40f);                           want[3] = ZERO;
    BLK(4, u * 126.0f * FLT_MIN);                 want[4] = ZERO;
    x[4 * PN_QK + 9] = 127.0f * FLT_MIN * (1.0f - 0x1p-20f);
    BLK(5, u * 100.0f * FLT_MIN);                 /* d just over FLT_MIN */
    x[5 * PN_QK + 22] = 128.0f * FLT_MIN;
    BLK(6, u * 3e38f);                            /* near FLT_MAX */
    x[7 * PN_QK + 7] = FLT_MAX;
    BLK(8, u * 1e-30f);
    #undef BLK
    const int nan_at[] = { 0, 9, 18, 31 };
    for (int i = 0; i < 4; i++) { x[(9 + i) * PN_QK + nan_at[i]] = NAN; want[9 + i] = NAN_BLOCK; }
    x[13 * PN_QK + 16] = -NAN;                    want[13] = NAN_BLOCK;
    x[14 * PN_QK + 5] = INFINITY;                 want[14] = NAN_BLOCK;
    x[15 * PN_QK + 30] = -INFINITY;               want[15] = NAN_BLOCK;
    x[16 * PN_QK + 2] = NAN;
    x[16 * PN_QK + 20] = INFINITY;                want[16] = NAN_BLOCK;

    int8_t qa[NB * PN_QK], qb[NB * PN_QK];
    float da[NB], db[NB], sa[NB], sb[NB];
    int bad0 = g_bad;
    for (int deint = 0; deint < 2; deint++) {
        memset(qa, 0x55, sizeof qa); memset(qb, 0x55, sizeof qb);
        kref_quantize_row_i8(x, qa, da, sa, n, deint);
        pn_k_quantize_row_i8(x, qb, db, sb, n, deint);
        for (int i = 0; i < NB; i++) {
            const int8_t *ra = qa + i * PN_QK, *rb = qb + i * PN_QK;
            int ok = !memcmp(ra, rb, PN_QK) && !memcmp(&da[i], &db[i], 4)
                  && !memcmp(&sa[i], &sb[i], 4);
            int zeros = 1;
            for (int k = 0; k < PN_QK; k++) zeros &= ra[k] == 0;
            if (want[i] == NORMAL)    ok &= da[i] >= FLT_MIN && da[i] <= FLT_MAX;
            if (want[i] == ZERO)      ok &= zeros && !memcmp(&da[i], &(float){0}, 4)
                                                  && !memcmp(&sa[i], &(float){0}, 4);
            if (want[i] == NAN_BLOCK) ok &= zeros && isnan(da[i]) && isnan(sa[i]);
            if (!ok) {
                printf("  FAIL quantize block %d (want %d, deinterleave %d): ref d %a sum %a,"
                       " %s d %a sum %a\n", i, want[i], deint, (double)da[i], (double)sa[i],
                       pn_backend_name, (double)db[i], (double)sb[i]);
                g_bad++;
            }
        }
    }
    printf("quantize: %d blocks, a scale under FLT_MIN zeros, a NaN or an infinity NaN,"
           " every bit ref's  %s\n", NB, g_bad == bad0 ? "ok" : "FAIL");
}

static void check_softmax_row(uint32_t n, float spread) {
    float *x = pn_alloc((size_t)n * sizeof(float));
    double *ref = pn_alloc((size_t)n * sizeof(double));
    for (uint32_t i = 0; i < n; i++) x[i] = frand() * spread;
    float mx = x[0];
    for (uint32_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    double sum = 0;
    for (uint32_t i = 0; i < n; i++) { ref[i] = exp((double)x[i] - mx); sum += ref[i]; }
    for (uint32_t i = 0; i < n; i++) ref[i] /= sum;
    int bad0 = g_bad;
    pn_k_softmax_row(x, n, mx);
    /* relative error only where the weight is representable at all: below
     * 1e-30 the kernel's -87 clamp leaves a denormal-sized weight where the
     * reference has an underflow, and the two differ by 1e-38 of a sum of 1. */
    double worst = 0, wabs = 0, got = 0;
    for (uint32_t i = 0; i < n; i++) {
        double d = fabs((double)x[i] - ref[i]);
        if (d > wabs) wabs = d;
        if (ref[i] > 1e-30 && d / ref[i] > worst) worst = d / ref[i];
        got += x[i];
    }
    if (worst > 1e-5) { printf("  FAIL softmax_row rel %.3g\n", worst); g_bad++; }
    if (wabs > 1e-6)  { printf("  FAIL softmax_row abs %.3g\n", wabs); g_bad++; }
    if (fabs(got - 1.0) > 1e-4) { printf("  FAIL softmax_row sum %.9g\n", got); g_bad++; }
    printf("softmax_row n %-5u spread %-5.1f max rel %.3g  max abs %.3g  sum %.7f  %s\n",
           n, (double)spread, worst, wabs, got, g_bad == bad0 ? "ok" : "FAIL");
    free(x); free(ref);
}

static void check_store_f16(void) {
    enum { N = 1000 };
    float *src = pn_alloc(N * sizeof(float));
    uint16_t *dst = pn_alloc(N * sizeof(uint16_t));
    for (int i = 0; i < N; i++) src[i] = frand() * powf(10.0f, (float)(i % 9) - 4.0f);
    pn_k_store_f16(dst, src, N);
    int bad0 = g_bad;
    for (int i = 0; i < N; i++)
        if (dst[i] != pn_f32_to_f16_portable(src[i])) {
            printf("  FAIL store_f16[%d]: 0x%04x vs 0x%04x\n",
                   i, dst[i], pn_f32_to_f16_portable(src[i]));
            g_bad++;
            if (g_bad > bad0 + 4) break;
        }
    printf("store_f16 %d values  %s\n", N, g_bad == bad0 ? "ok" : "FAIL");
    free(src); free(dst);
}

/* ------------------------------------------------- the head's sketch -- */

/* pn_k_sketch against the layout comment in kernels.h, in double: weight k
 * of a row is 2 bits of byte 16*(k/64) + k%16, shifted by 2*((k%64)/16);
 * the wide values and the two scales follow the codes.
 * `fill` 0 is random codes and activations; 1 and 2 are every code at 3
 * against +127 and -127, the largest sums a backend's narrow intermediate
 * (an int16 of four products on the SDOT-less ISAs) has to hold. */
static void check_sketch(uint32_t cols, uint32_t rows, int fill) {
    size_t rb = pn_sk_row_bytes(cols);
    uint8_t *sk = pn_alloc(rb * rows);
    int8_t *a = pn_alloc(cols), a8[PN_SK_WIDE];
    float *out = pn_alloc((size_t)rows * sizeof(float));
    for (size_t i = 0; i < rb * rows; i++)
        sk[i] = fill ? 0xFF : (uint8_t)(int)(frand() * 127.0f);
    for (uint32_t r = 0; r < rows; r++) {
        int8_t *w8 = (int8_t *)sk + r * rb + cols / 4;
        for (int i = 0; i < PN_SK_WIDE; i++)
            w8[i] = fill ? (fill == 1 ? 127 : -127) : (int8_t)(frand() * 127.0f);
        float sc[2] = { 0.01f + 0.01f * frand(), 0.01f + 0.01f * frand() };
        memcpy(w8 + PN_SK_WIDE, sc, sizeof sc);
    }
    for (uint32_t k = 0; k < cols; k++)
        a[k] = fill ? (fill == 1 ? 127 : -127) : (int8_t)(frand() * 127.0f);
    for (int i = 0; i < PN_SK_WIDE; i++)
        a8[i] = fill ? 127 : (int8_t)(frand() * 127.0f);
    float k2 = 0.031f, k8 = 0.57f;

    /* in two calls, so a backend that carries state across rows shows */
    pn_k_sketch(out, 0, rows / 2, sk, cols, a, a8, k2, k8);
    pn_k_sketch(out, rows / 2, rows, sk, cols, a, a8, k2, k8);

    int bad0 = g_bad;
    double worst = 0;
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *q = sk + r * rb;
        const int8_t *w8 = (const int8_t *)q + cols / 4;
        float scale[2];
        memcpy(scale, w8 + PN_SK_WIDE, sizeof scale);
        double s2 = 0, s8 = 0, amax = 0;
        for (uint32_t k = 0; k < cols; k++) {
            int c = (q[16 * (k / 64) + k % 16] >> (2 * ((k % 64) / 16))) & 3;
            s2 += (double)(2 * c - 3) * a[k];
        }
        for (int i = 0; i < PN_SK_WIDE; i++) s8 += (double)w8[i] * a8[i];
        double want = (double)k2 * scale[0] * s2 + (double)k8 * scale[1] * s8;
        amax = fabs((double)k2 * scale[0] * s2) + fabs((double)k8 * scale[1] * s8);
        if (fabs(out[r] - want) > worst) worst = fabs(out[r] - want);
        /* The sums are integers, so the only slack is the fp32 rounding of
         * two products and an add. One count out in the 2-bit sum is
         * 2 * k2 * scale, about 6e-4 here, and has to fail. */
        if (fabs(out[r] - want) > 5e-7 * amax + 1e-6) {
            printf("  FAIL sketch row %u: %.8g vs %.8g\n", r, (double)out[r], want);
            g_bad++;
        }
    }
    printf("sketch cols %-5u rows %-3u fill %d  max abs err %.3g  %s\n",
           cols, rows, fill, worst, g_bad == bad0 ? "ok" : "FAIL");
    free(sk); free(a); free(out);
}

/* ---------------------------------------------------------- shortconv -- */

/* Two claims: the tap order is the one transformers' LFM2 uses (checked
 * against numpy, values below), and a chunk boundary is invisible - the same
 * sequence run in two calls must give the same answer as one. */
static void check_shortconv(void) {
    enum { C = 2, K = 3, T = 5 };
    static const float W[C * K] = { 0.001f, 0.299f, -0.274f, -0.891f, -0.455f, -0.992f };
    static const float B[T * C] = { 0.060f, 1.340f, -0.492f, -0.620f, 0.490f,
                                    0.357f, 0.105f, -0.930f, -0.029f, 0.695f };
    static const float X[T * C] = { -1.344f, -0.458f, -1.901f, -1.290f, -1.842f,
                                    -0.235f, -1.267f, 0.271f, 0.157f, -0.187f };
    static const float CC[T * C] = { -2.517f, -0.539f, -0.049f, 0.113f, -1.530f,
                                     -0.478f, -0.979f, -0.809f, 1.061f, -0.808f };
    static const float WANT[T * C] = { -0.055614f, -0.328149f, 0.013739f, -0.058100f,
                                       -0.806124f, -0.127215f, 0.227602f, 0.343369f,
                                       -0.041838f, -0.257226f };
    static pn_ctx c;
    static pn_model m;
    float state[(K - 1) * C];
    c.m = &m;
    m.n_layers = 1;
    c.kv[0].state = state;
    pn_tensor w = { W, PN_F32, C, K, "l0.conv_w" };

    float out[T * C];
    int bad0 = g_bad;
    memset(state, 0, sizeof state);
    pn_shortconv(&c, 0, &w, B, CC, X, C, T, out);
    for (int i = 0; i < T * C; i++) check("shortconv", out[i], WANT[i], 1.0);

    /* the same five positions as 2 + 3, through the carry */
    float split[T * C];
    memset(state, 0, sizeof state);
    pn_shortconv(&c, 0, &w, B, CC, X, C, 2, split);
    pn_shortconv(&c, 0, &w, B + 2 * C, CC + 2 * C, X + 2 * C, C, 3, split + 2 * C);
    for (int i = 0; i < T * C; i++) check("shortconv split", split[i], WANT[i], 1.0);
    printf("shortconv C=%d K=%d T=%d, and split 2+3  %s\n", C, K, T,
           g_bad == bad0 ? "ok" : "FAIL");
}

/* ------------------------------------------------------- conv + silu --- */

/* The Qwen3.5 convolution from its definition, in double, including the
 * carry: the same positions once as one chunk and once as two tell you the
 * state handover is right, which is the half a single-chunk test misses.
 * Channel counts either side of the vector group so the tail runs too. */
static void check_conv_silu(uint32_t C, uint32_t K, uint32_t T) {
    uint32_t st = C + 3;                       /* a stride wider than C */
    float *w = pn_alloc((size_t)C * K * sizeof(float));
    float *x = pn_alloc((size_t)T * st * sizeof(float));
    float *out = pn_alloc((size_t)T * C * sizeof(float));
    float *split = pn_alloc((size_t)T * C * sizeof(float));
    float *state = pn_alloc((size_t)(K - 1) * C * sizeof(float));
    double *want = pn_alloc((size_t)T * C * sizeof(double));
    double *hist = pn_alloc(K * sizeof(double));

    for (size_t i = 0; i < (size_t)C * K; i++) w[i] = frand();
    for (size_t i = 0; i < (size_t)T * st; i++) x[i] = frand() * 2.0f;

    double amax = 0;
    for (uint32_t ch = 0; ch < C; ch++) {
        for (uint32_t r = 0; r + 1 < K; r++) hist[r] = 0;
        for (uint32_t t = 0; t < T; t++) {
            double cur = x[(size_t)t * st + ch];
            double y = (double)w[(size_t)ch * K + K - 1] * cur;
            for (uint32_t r = 0; r + 1 < K; r++) y += (double)w[(size_t)ch * K + r] * hist[r];
            want[(size_t)t * C + ch] = y / (1.0 + exp(-y));
            if (fabs(want[(size_t)t * C + ch]) > amax) amax = fabs(want[(size_t)t * C + ch]);
            for (uint32_t r = 0; r + 2 < K; r++) hist[r] = hist[r + 1];
            if (K > 1) hist[K - 2] = cur;
        }
    }

    int bad0 = g_bad;
    memset(state, 0, (size_t)(K - 1) * C * sizeof(float));
    pn_k_conv_silu(out, x, st, T, w, state, C, K, 0, C);
    for (size_t i = 0; i < (size_t)T * C; i++) check("conv_silu", out[i], want[i], amax);

    /* the same positions as a 1 + (T-1) split, through the carry, and with
     * the channels handed out in two uneven pieces the way threads do */
    memset(state, 0, (size_t)(K - 1) * C * sizeof(float));
    uint32_t cut = C > 4 ? 3 : 1;
    pn_k_conv_silu(split, x, st, 1, w, state, C, K, 0, cut);
    pn_k_conv_silu(split, x, st, 1, w, state, C, K, cut, C);
    pn_k_conv_silu(split + C, x + st, st, T - 1, w, state, C, K, 0, C);
    for (size_t i = 0; i < (size_t)T * C; i++) check("conv_silu split", split[i], want[i], amax);
    /* and to the bit against the whole run, with the channels in those two
     * pieces at every position, as threads take them: a thread's share must
     * not move a channel's bits. The first three channels take the tail past
     * the last group of four, where the whole run puts them in a group. A
     * tail that summed its taps as two roundings, where a group's vfmaq makes
     * one, passed the tolerance above and still moved Qwen3.5-0.8B's logits
     * with the thread count (backend/neon-dp/CLIMB.md, 2026-10-27). It has to
     * be every position: at the first the carry is zero, every tap adds an
     * exact zero, and one rounding and two give the same bits. */
    memset(state, 0, (size_t)(K - 1) * C * sizeof(float));
    pn_k_conv_silu(split, x, st, T, w, state, C, K, 0, cut);
    pn_k_conv_silu(split, x, st, T, w, state, C, K, cut, C);
    for (size_t i = 0, n = 0; i < (size_t)T * C && n < 5; i++)
        if (memcmp(&split[i], &out[i], sizeof(float))) {
            printf("  FAIL conv_silu split bits [t %zu ch %zu]: %.9g vs %.9g\n",
                   i / C, i % C, (double)split[i], (double)out[i]);
            g_bad++; n++;
        }
    printf("conv+silu C=%-4u K=%u T=%-3u and a 1+%u split  %s\n", C, K, T, T - 1,
           g_bad == bad0 ? "ok" : "FAIL");

    free(w); free(x); free(out); free(split); free(state); free(want); free(hist);
}

/* --------------------------------------------------------- swiglu ----- */

/* Same contract as check_softmax_row: report the error against a double
 * reference rather than assert bit-equality, because a backend is allowed to
 * answer this one with a vector exponential and the gate for that is a
 * perplexity run. Fail only on something that is a bug rather than a
 * polynomial - a few times fp32 epsilon relative, and an absolute floor for
 * the region where silu itself underflows.
 *
 * Two things here are not tolerances and are checked exactly. Cutting the run
 * where pn_parallel_for would cut it must give the same bits, or the answer
 * depends on the thread count; and silu(-0.0f) must stay -0.0f, which is what
 * says the sign of the branch select is the right way round. */
static void check_swiglu(uint32_t n, float spread) {
    float *a = pn_alloc((size_t)n * sizeof(float));
    float *c = pn_alloc((size_t)n * sizeof(float));
    float *b = pn_alloc((size_t)n * sizeof(float));
    double *want = pn_alloc((size_t)n * sizeof(double));
    for (uint32_t i = 0; i < n; i++) {
        a[i] = frand() * spread; b[i] = frand() * 2.0f; c[i] = a[i];
        double x = a[i];
        want[i] = x / (1.0 + exp(-x)) * (double)b[i];
    }
    int bad0 = g_bad;
    pn_k_swiglu(a, b, n);
    double worst = 0, wabs = 0;
    for (uint32_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - want[i]);
        if (d > wabs) wabs = d;
        if (fabs(want[i]) > 1e-30 && d / fabs(want[i]) > worst) worst = d / fabs(want[i]);
    }
    if (worst > 1e-5) { printf("  FAIL swiglu rel %.3g\n", worst); g_bad++; }
    if (wabs > 1e-4 * spread) { printf("  FAIL swiglu abs %.3g\n", wabs); g_bad++; }

    /* a cut that is not a multiple of any backend's vector width */
    uint32_t cut = n > 5 ? 5 : 1;
    pn_k_swiglu(c, b, cut);
    pn_k_swiglu(c + cut, b + cut, n - cut);
    for (uint32_t i = 0; i < n; i++)
        if (memcmp(&c[i], &a[i], sizeof(float)) != 0) {
            printf("  FAIL swiglu split at %u: %.9g vs %.9g\n", i, c[i], a[i]);
            g_bad++; break;
        }
    printf("swiglu n=%-5u spread %-5.1f max rel %.3g  max abs %.3g  (%u+%u split) %s\n",
           n, (double)spread, worst, wabs, cut, n - cut, g_bad == bad0 ? "ok" : "FAIL");
    free(a); free(b); free(c); free(want);
}

/* The points a random sweep will not land on: the branch boundary of a
 * reflected sigmoid, the sign of zero, and both ends of the range where the
 * exponential saturates. `b` is 1 throughout so this reads silu directly. */
static void check_silu_points(void) {
    static const float x[] = {
        0.0f, -0.0f, 1e-8f, -1e-8f, 1e-6f, -1e-6f, 0.5f, -0.5f,
        1.0f, -1.0f, -1.2784645f,                 /* the minimum of silu */
        8.0f, -8.0f, 20.0f, -20.0f, 60.0f, -60.0f,
        86.9f, -86.9f, 87.0f, -87.0f, 88.0f, -88.0f,
        100.0f, -100.0f, 1e10f, -1e10f, 3.4e38f, -3.4e38f,
    };
    enum { N = (int)(sizeof x / sizeof *x) };
    float a[N], b[N];
    int bad0 = g_bad;
    for (int i = 0; i < N; i++) { a[i] = x[i]; b[i] = 1.0f; }
    pn_k_swiglu(a, b, N);
    double worst = 0;
    for (int i = 0; i < N; i++) {
        double w = (double)x[i] / (1.0 + exp(-(double)x[i]));
        double d = fabs((double)a[i] - w);
        /* below -87 the exponential is clamped, so silu is a number near
         * 1e-36 where the true function has underflowed; both are zero to
         * anything downstream, and the absolute floor is what says so. */
        if (fabs(w) > 1e-30 && d / fabs(w) > worst) worst = d / fabs(w);
        if (d > 1e-30 && fabs(w) <= 1e-30) {
            printf("  FAIL silu(%g) = %.9g, want ~0\n", x[i], a[i]); g_bad++;
        }
    }
    if (worst > 1e-5) { printf("  FAIL silu points rel %.3g\n", worst); g_bad++; }
    if (a[0] != 0.0f || signbit(a[0])) { printf("  FAIL silu(+0) = %.9g\n", a[0]); g_bad++; }
    if (a[1] != 0.0f || !signbit(a[1])) { printf("  FAIL silu(-0) = %.9g\n", a[1]); g_bad++; }
    /* continuity across the branch: 2001 points either side of zero, no step
     * bigger than the spacing itself */
    float g[2001], gb[2001];
    for (int i = 0; i < 2001; i++) { g[i] = (float)(i - 1000) * 1e-6f; gb[i] = 1.0f; }
    pn_k_swiglu(g, gb, 2001);
    double jump = 0;
    for (int i = 1; i < 2001; i++) if (fabs((double)g[i] - g[i-1]) > jump)
        jump = fabs((double)g[i] - g[i-1]);
    if (jump > 1e-6) { printf("  FAIL silu step across zero %.3g\n", jump); g_bad++; }
    printf("silu specials  max rel %.3g  max step across 0 %.3g  %s\n",
           worst, jump, g_bad == bad0 ? "ok" : "FAIL");
}

/* ----------------------------------------------------------- geglu ----- */

/* GeGLU against gelu in double, with a tolerance in two parts, because the
 * error has two sources that scale differently.
 *
 * erf's error reaches the output multiplied by x/2 (a = 0.5*x*(1 + erf)*b),
 * so it is measured and bounded in units of 0.5*|x|*|b|. In those units a
 * backend's error is its erf's error plus ref's own roundings around it: the
 * product x/sqrt2 moves erf by at most 3e-8 and 1 + erf rounds by half an
 * ulp of [1, 2), 6e-8. neon-dp's rational is 3.8e-7 from erf at worst (an
 * exhaustive sweep, backend/neon-dp/CLIMB.md), glibc's erff under one ulp of
 * 1 (6e-8), so the sum is under 4.7e-7 and the bound is 6e-7: ten ulp of 1,
 * which a wrong coefficient or a lost select would blow through by orders.
 * The two products after it each round by half an ulp of the result, which
 * is the relative part, 2.4e-7 of |want| (twice what they can reach).
 *
 * Checked exactly, as swiglu is: the cut that pn_parallel_for would make
 * gives the same bits. */
static void check_geglu(uint32_t n, float spread) {
    float *a = pn_alloc((size_t)n * sizeof(float));
    float *c = pn_alloc((size_t)n * sizeof(float));
    float *b = pn_alloc((size_t)n * sizeof(float));
    double *want = pn_alloc((size_t)n * sizeof(double));
    double *unit = pn_alloc((size_t)n * sizeof(double));
    for (uint32_t i = 0; i < n; i++) {
        a[i] = frand() * spread; b[i] = frand() * 2.0f; c[i] = a[i];
        double x = a[i];
        want[i] = 0.5 * x * (1.0 + erf(x * 0.70710678118654752)) * (double)b[i];
        unit[i] = 0.5 * fabs(x) * fabs((double)b[i]);
    }
    int bad0 = g_bad;
    pn_k_geglu(a, b, n);
    double worst = 0;
    for (uint32_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - want[i]);
        double over = d - 2.4e-7 * fabs(want[i]);
        if (unit[i] > 0 && over / unit[i] > worst) worst = over / unit[i];
    }
    if (worst > 6e-7) { printf("  FAIL geglu err %.3g of x/2\n", worst); g_bad++; }

    uint32_t cut = n > 5 ? 5 : 1;
    pn_k_geglu(c, b, cut);
    pn_k_geglu(c + cut, b + cut, n - cut);
    for (uint32_t i = 0; i < n; i++)
        if (memcmp(&c[i], &a[i], sizeof(float)) != 0) {
            printf("  FAIL geglu split at %u: %.9g vs %.9g\n", i, c[i], a[i]);
            g_bad++; break;
        }
    printf("geglu n=%-5u spread %-5.1f max err %.3g of x*b/2  (%u+%u split) %s\n",
           n, (double)spread, worst, cut, n - cut, g_bad == bad0 ? "ok" : "FAIL");
    free(a); free(b); free(c); free(want); free(unit);
}

/* The points a random sweep will not land on, `b` = 1 so this reads gelu.
 * Past |x/sqrt2| = 3.9192 erf is 1 to the float, so there the answer is
 * exact, not a tolerance: gelu(x) = x above, and a signed zero below - the
 * product 0.5*x*(1 - 1) - which is what says a backend's erf saturates to
 * exactly +-1 rather than to the last value its polynomial reached. */
static void check_gelu_points(void) {
    static const float x[] = {
        0.0f, -0.0f, 1e-20f, -1e-20f, 1e-6f, -1e-6f, 0.5f, -0.5f, 1.0f, -1.0f,
        -0.7517916f,                                  /* the minimum of gelu */
        2.0f, -2.0f, 3.0f, -3.0f, 4.0f, -4.0f, 5.0f, -5.0f,
        5.54f, -5.54f, 5.55f, -5.55f,                 /* either side of the edge */
        6.0f, -6.0f, 100.0f, -100.0f, 1e10f, -1e10f, 3.4e38f, -3.4e38f,
    };
    enum { N = (int)(sizeof x / sizeof *x) };
    float a[N], b[N];
    int bad0 = g_bad;
    for (int i = 0; i < N; i++) { a[i] = x[i]; b[i] = 1.0f; }
    pn_k_geglu(a, b, N);
    double worst = 0;
    for (int i = 0; i < N; i++) {
        double xd = x[i], w = 0.5 * xd * (1.0 + erf(xd * 0.70710678118654752));
        double d = fabs((double)a[i] - w) - 2.4e-7 * fabs(w);
        if (xd != 0 && d / (0.5 * fabs(xd)) > worst) worst = d / (0.5 * fabs(xd));
        if (fabsf(x[i]) >= 6.0f) {
            float e = x[i] > 0 ? x[i] : -0.0f;
            if (memcmp(&a[i], &e, sizeof(float)) != 0) {
                printf("  FAIL gelu(%g) = %.9g, want %g exactly\n", x[i], a[i], e); g_bad++;
            }
        }
    }
    if (worst > 6e-7) { printf("  FAIL gelu points err %.3g of x/2\n", worst); g_bad++; }
    if (a[0] != 0.0f || signbit(a[0])) { printf("  FAIL gelu(+0) = %.9g\n", a[0]); g_bad++; }
    if (a[1] != 0.0f || !signbit(a[1])) { printf("  FAIL gelu(-0) = %.9g\n", a[1]); g_bad++; }
    printf("gelu specials  max err %.3g of x/2  %s\n", worst, g_bad == bad0 ? "ok" : "FAIL");
}

/* ------------------------------------------------------ geglu, tanh --- */

/* The tanh GeGLU against its expression in double, in the units the erf one
 * uses and for the same reason: whatever the backend does to the factor
 * 0.5*(1 + tanh u) reaches the output multiplied by x*b. ref's own error in
 * those units is the 1 + tanhf, an ulp of [0, 2) at worst (1.2e-7, where u
 * is negative and the sum cancels); a backend on the sigmoid identity adds
 * pn_k_exp4's 1.2e-7 of e and the divide's half ulp. The bound is ref's:
 * 6e-7, with the two trailing products as the relative part, 2.4e-7 of
 * |want|. Then the cut pn_parallel_for would make, exactly. */
static void check_geglu_tanh(uint32_t n, float spread) {
    float *a = pn_alloc((size_t)n * sizeof(float));
    float *c = pn_alloc((size_t)n * sizeof(float));
    float *b = pn_alloc((size_t)n * sizeof(float));
    double *want = pn_alloc((size_t)n * sizeof(double));
    double *unit = pn_alloc((size_t)n * sizeof(double));
    for (uint32_t i = 0; i < n; i++) {
        a[i] = frand() * spread; b[i] = frand() * 2.0f; c[i] = a[i];
        double x = a[i];
        want[i] = 0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
                * (double)b[i];
        unit[i] = 0.5 * fabs(x) * fabs((double)b[i]);
    }
    int bad0 = g_bad;
    pn_k_geglu_tanh(a, b, n);
    double worst = 0;
    for (uint32_t i = 0; i < n; i++) {
        double over = fabs((double)a[i] - want[i]) - 2.4e-7 * fabs(want[i]);
        if (unit[i] > 0 && over / unit[i] > worst) worst = over / unit[i];
    }
    if (worst > 6e-7) { printf("  FAIL geglu_tanh err %.3g of x/2\n", worst); g_bad++; }

    uint32_t cut = n > 5 ? 5 : 1;
    pn_k_geglu_tanh(c, b, cut);
    pn_k_geglu_tanh(c + cut, b + cut, n - cut);
    for (uint32_t i = 0; i < n; i++)
        if (memcmp(&c[i], &a[i], sizeof(float)) != 0) {
            printf("  FAIL geglu_tanh split at %u: %.9g vs %.9g\n", i, c[i], a[i]);
            g_bad++; break;
        }
    printf("geglu_tanh n=%-5u spread %-5.1f max err %.3g of x*b/2  (%u+%u split) %s\n",
           n, (double)spread, worst, cut, n - cut, g_bad == bad0 ? "ok" : "FAIL");
    free(a); free(b); free(c); free(want); free(unit);
}

/* pn_k_softcap against cap * tanh(x / cap) in double: logits over +-4 cap,
 * a run of small ones where the 1 - e form would cancel, the specials, and
 * a split run against the whole one. Bound: 1e-6 of the answer. */
static void check_softcap(void) {
    enum { N = 4096 };
    static const float sp[] = { 0.0f, -0.0f, 1e-20f, -1e-20f, 1e-3f, -1e-3f, 3.74f, -3.76f,
                                3.75f, -3.75f, 30.0f, -30.0f, 300.0f, -300.0f, 3.4e38f, -3.4e38f };
    enum { S = (int)(sizeof sp / sizeof *sp) };
    float *a = pn_alloc((N + S) * sizeof(float)), *c = pn_alloc((N + S) * sizeof(float));
    const float cap = 30.0f;
    for (int i = 0; i < N; i++)
        a[i] = i < N / 4 ? frand() * 5.0f : frand() * 4.0f * cap;   /* frand: [-1, 1) */
    for (int i = 0; i < S; i++) a[N + i] = sp[i];
    memcpy(c, a, (N + S) * sizeof(float));
    int bad0 = g_bad;
    double *want = pn_alloc((N + S) * sizeof(double));
    for (int i = 0; i < N + S; i++) want[i] = cap * tanh((double)a[i] / cap);
    pn_k_softcap(a, N + S, cap);
    double worst = 0;
    for (int i = 0; i < N + S; i++) {
        double d = fabs((double)a[i] - want[i]) - 1e-30;
        double r = want[i] != 0 ? d / fabs(want[i]) : (d > 0 ? 1.0 : 0.0);
        if (r > worst) worst = r;
        if (!isfinite(a[i])) { printf("  FAIL softcap(%g) = %g\n", c[i], a[i]); g_bad++; break; }
    }
    if (worst > 1e-6) { printf("  FAIL softcap err %.3g of the answer\n", worst); g_bad++; }
    float *d = pn_alloc((N + S) * sizeof(float));
    memcpy(d, c, (N + S) * sizeof(float));
    pn_k_softcap(d, 7, cap);
    pn_k_softcap(d + 7, N + S - 7, cap);
    if (memcmp(d, a, (N + S) * sizeof(float))) { printf("  FAIL softcap split\n"); g_bad++; }
    printf("softcap n=%d cap 30 max err %.3g of the answer (7+%d split) %s\n",
           N + S, worst, N + S - 7, g_bad == bad0 ? "ok" : "FAIL");
    free(a); free(c); free(d); free(want);
}

/* The tails, b = 1: far below zero gelu is zero - a backend that pins its
 * exponential must not let x*e grow back with |x| - and far above it is x;
 * signed zeros keep their sign. Tolerances as above, plus an absolute 1e-30
 * for the negative tail, where ref reads -0 and a pinned exponential may
 * leave a denormal-sized remainder. */
static void check_gelu_tanh_points(void) {
    static const float x[] = {
        0.0f, -0.0f, 1e-20f, -1e-20f, 1e-6f, -1e-6f, 0.5f, -0.5f, 1.0f, -1.0f,
        -0.75f, 2.0f, -2.0f, 3.0f, -3.0f, 5.0f, -5.0f, 10.0f, -10.0f, 10.9f, -10.9f,
        11.0f, -11.0f, 11.1f, -11.1f, 100.0f, -100.0f, 1e10f, -1e10f, 3.4e38f, -3.4e38f,
    };
    enum { N = (int)(sizeof x / sizeof *x) };
    float a[N], b[N];
    int bad0 = g_bad;
    for (int i = 0; i < N; i++) { a[i] = x[i]; b[i] = 1.0f; }
    pn_k_geglu_tanh(a, b, N);
    double worst = 0;
    for (int i = 0; i < N; i++) {
        double xd = x[i], w;
        if (xd > 20) w = xd;
        else if (xd < -20) w = 0.0;
        else w = 0.5 * xd * (1.0 + tanh(0.7978845608028654 * (xd + 0.044715 * xd * xd * xd)));
        double d = fabs((double)a[i] - w) - 2.4e-7 * fabs(w) - 1e-30;
        if (xd != 0 && d / (0.5 * fabs(xd)) > worst) worst = d / (0.5 * fabs(xd));
        if (!isfinite(a[i])) { printf("  FAIL gelu_tanh(%g) = %g\n", x[i], a[i]); g_bad++; }
    }
    if (worst > 6e-7) { printf("  FAIL gelu_tanh points err %.3g of x/2\n", worst); g_bad++; }
    if (a[0] != 0.0f || signbit(a[0])) { printf("  FAIL gelu_tanh(+0) = %.9g\n", a[0]); g_bad++; }
    if (a[1] != 0.0f || !signbit(a[1])) { printf("  FAIL gelu_tanh(-0) = %.9g\n", a[1]); g_bad++; }
    printf("gelu_tanh specials  max err %.3g of x/2  %s\n", worst, g_bad == bad0 ? "ok" : "FAIL");
}

/* ------------------------------------------------------ gated delta --- */

/* The delta rule from its definition, in double, with the state kept apart
 * from the kernel's so that both halves of the step - the value it returns
 * and the state it leaves behind - are checked. */
static void check_delta(uint32_t dk, uint32_t dv) {
    float *S = pn_alloc((size_t)dk * dv * sizeof(float));
    float *q = pn_alloc(dk * sizeof(float)), *k = pn_alloc(dk * sizeof(float));
    float *v = pn_alloc(dv * sizeof(float)), *out = pn_alloc(dv * sizeof(float));
    float *scratch = pn_alloc(dv * sizeof(float));
    double *R = pn_alloc((size_t)dk * dv * sizeof(double));
    double *kv = pn_alloc(dv * sizeof(double)), *want = pn_alloc(dv * sizeof(double));

    for (size_t i = 0; i < (size_t)dk * dv; i++) { S[i] = frand(); R[i] = S[i]; }
    for (uint32_t i = 0; i < dk; i++) { q[i] = frand(); k[i] = frand(); }
    for (uint32_t d = 0; d < dv; d++) v[d] = frand();
    float decay = 0.93f, beta = 0.41f, qscale = 1.0f / sqrtf((float)dk);

    for (uint32_t d = 0; d < dv; d++) kv[d] = 0;
    for (uint32_t i = 0; i < dk; i++)
        for (uint32_t d = 0; d < dv; d++) {
            R[(size_t)i * dv + d] *= (double)decay;
            kv[d] += (double)k[i] * R[(size_t)i * dv + d];
        }
    for (uint32_t d = 0; d < dv; d++) kv[d] = ((double)v[d] - kv[d]) * (double)beta;
    for (uint32_t d = 0; d < dv; d++) want[d] = 0;
    for (uint32_t i = 0; i < dk; i++)
        for (uint32_t d = 0; d < dv; d++) {
            R[(size_t)i * dv + d] += (double)k[i] * kv[d];
            want[d] += (double)q[i] * (double)qscale * R[(size_t)i * dv + d];
        }

    pn_k_delta_chunk(S, dk, dv, 1, q, k, 0, v, 0, &decay, &beta, qscale,
                     out, 0, scratch);

    int bad0 = g_bad;
    double amax = 0;
    for (uint32_t d = 0; d < dv; d++) if (fabs(want[d]) > amax) amax = fabs(want[d]);
    for (uint32_t d = 0; d < dv; d++) check("delta out", out[d], want[d], amax);
    double smax = 0;
    for (size_t i = 0; i < (size_t)dk * dv; i++) if (fabs(R[i]) > smax) smax = fabs(R[i]);
    for (size_t i = 0; i < (size_t)dk * dv; i++) check("delta state", S[i], R[i], smax);
    printf("gated delta dk=%-3u dv=%-3u  %s\n", dk, dv, g_bad == bad0 ? "ok" : "FAIL");

    free(S); free(q); free(k); free(v); free(out); free(scratch);
    free(R); free(kv); free(want);
}

/* A chunk of T tokens against the same T tokens one call at a time, with
 * strided inputs and outputs the way core lays them out. The contract says
 * the two are the same answer, and the backends that walk a chunk
 * differently (neon-dp slices the state by columns across the chunk) are
 * held to it bit for bit: state and every output. */
static void check_delta_chunk(uint32_t dk, uint32_t dv, uint32_t T) {
    uint32_t qs = 2 * dk + 3, vs = dv + 5, os = dv + 7;   /* not packed */
    size_t ns = (size_t)dk * dv;
    float *S1 = pn_alloc(ns * sizeof(float)), *S2 = pn_alloc(ns * sizeof(float));
    float *qk = pn_alloc((size_t)T * qs * sizeof(float));
    float *v = pn_alloc((size_t)T * vs * sizeof(float));
    float *o1 = pn_alloc((size_t)T * os * sizeof(float));
    float *o2 = pn_alloc((size_t)T * os * sizeof(float));
    float *decay = pn_alloc(T * sizeof(float)), *beta = pn_alloc(T * sizeof(float));
    float *scratch = pn_alloc(dv * sizeof(float));
    for (size_t i = 0; i < ns; i++) S1[i] = S2[i] = frand();
    for (size_t i = 0; i < (size_t)T * qs; i++) qk[i] = frand();
    for (size_t i = 0; i < (size_t)T * vs; i++) v[i] = frand();
    for (uint32_t t = 0; t < T; t++) {
        decay[t] = 0.9f + 0.01f * (float)t;
        beta[t] = 0.3f + 0.05f * (float)t;
    }
    memset(o1, 0, (size_t)T * os * sizeof(float));
    memset(o2, 0, (size_t)T * os * sizeof(float));
    float qscale = 1.0f / sqrtf((float)dk);
    const float *q = qk, *k = qk + dk + 1;

    pn_k_delta_chunk(S1, dk, dv, T, q, k, qs, v, vs, decay, beta, qscale,
                     o1, os, scratch);
    for (uint32_t t = 0; t < T; t++)
        pn_k_delta_chunk(S2, dk, dv, 1, q + (size_t)t * qs, k + (size_t)t * qs, 0,
                         v + (size_t)t * vs, 0, decay + t, beta + t, qscale,
                         o2 + (size_t)t * os, 0, scratch);
    int same = !memcmp(S1, S2, ns * sizeof(float))
            && !memcmp(o1, o2, (size_t)T * os * sizeof(float));
    if (!same) g_bad++;
    printf("gated delta chunk dk=%-3u dv=%-3u T=%-2u  %s\n", dk, dv, T,
           same ? "ok (bit-identical to one token at a time)" : "FAIL");
    free(S1); free(S2); free(qk); free(v); free(o1); free(o2);
    free(decay); free(beta); free(scratch);
}

/* KDA (a decay per key lane): a chunk against ref's kernel and against the
 * same tokens one call at a time, bit for bit, state and outputs. */
void kref_kda_chunk(float *S, uint32_t dk, uint32_t dv, uint32_t T,
                    const float *q, const float *k, uint32_t qk_stride,
                    const float *v, uint32_t v_stride,
                    const float *decay, uint32_t decay_stride,
                    const float *beta, float qscale,
                    float *out, uint32_t out_stride, float *scratch);

static void check_kda_chunk(uint32_t dk, uint32_t dv, uint32_t T) {
    uint32_t qs = 2 * dk + 3, vs = dv + 5, os = dv + 7, ds = dk + 1;
    size_t ns = (size_t)dk * dv;
    float *S1 = pn_alloc(ns * sizeof(float)), *S2 = pn_alloc(ns * sizeof(float)),
          *S3 = pn_alloc(ns * sizeof(float));
    float *qk = pn_alloc((size_t)T * qs * sizeof(float));
    float *v = pn_alloc((size_t)T * vs * sizeof(float));
    float *o1 = pn_alloc((size_t)T * os * sizeof(float));
    float *o2 = pn_alloc((size_t)T * os * sizeof(float));
    float *o3 = pn_alloc((size_t)T * os * sizeof(float));
    float *decay = pn_alloc((size_t)T * ds * sizeof(float)), *beta = pn_alloc(T * sizeof(float));
    float *scratch = pn_alloc(dv * sizeof(float));
    for (size_t i = 0; i < ns; i++) S1[i] = S2[i] = S3[i] = frand();
    for (size_t i = 0; i < (size_t)T * qs; i++) qk[i] = frand();
    for (size_t i = 0; i < (size_t)T * vs; i++) v[i] = frand();
    for (size_t i = 0; i < (size_t)T * ds; i++) decay[i] = 0.75f + 0.25f * fabsf(frand());
    for (uint32_t t = 0; t < T; t++) beta[t] = 0.3f + 0.05f * (float)t;
    memset(o1, 0, (size_t)T * os * sizeof(float));
    memset(o2, 0, (size_t)T * os * sizeof(float));
    memset(o3, 0, (size_t)T * os * sizeof(float));
    float qscale = 1.0f / sqrtf((float)dk);
    const float *q = qk, *k = qk + dk + 1;

    pn_k_kda_chunk(S1, dk, dv, T, q, k, qs, v, vs, decay, ds, beta, qscale, o1, os, scratch);
    kref_kda_chunk(S3, dk, dv, T, q, k, qs, v, vs, decay, ds, beta, qscale, o3, os, scratch);
    for (uint32_t t = 0; t < T; t++)
        pn_k_kda_chunk(S2, dk, dv, 1, q + (size_t)t * qs, k + (size_t)t * qs, 0,
                       v + (size_t)t * vs, 0, decay + (size_t)t * ds, 0, beta + t, qscale,
                       o2 + (size_t)t * os, 0, scratch);
    size_t ob = (size_t)T * os * sizeof(float);
    int same = !memcmp(S1, S2, ns * sizeof(float)) && !memcmp(o1, o2, ob)
            && !memcmp(S1, S3, ns * sizeof(float)) && !memcmp(o1, o3, ob);
    if (!same) g_bad++;
    printf("kda chunk dk=%-3u dv=%-3u T=%-2u  %s\n", dk, dv, T,
           same ? "ok (bit-identical to ref and to one token at a time)" : "FAIL");
    free(S1); free(S2); free(S3); free(qk); free(v); free(o1); free(o2); free(o3);
    free(decay); free(beta); free(scratch);
}

/* ------------------------------------------------------- a real file --- */

/* Reads the descriptors straight out of the mapping rather than going through
 * pn_model_load, so the kernel test needs no tokenizer and no architecture. */
static void check_file(const char *path) {
    size_t size = 0;
    const char *why = "";
    const char *map = pn_map_file(path, &size, &why);
    if (!map) { printf("%s: %s\n", path, why); g_bad++; return; }
    const pn_header *h = (const pn_header *)map;
    if (h->magic != PN_MAGIC) { printf("%s: not a .pnf\n", path); g_bad++; return; }
    const pn_tensor_desc *d = (const pn_tensor_desc *)(map + h->tensors_off);

    int tested = 0;
    for (uint32_t i = 0; i < h->n_tensors && tested < 6; i++) {
        if (d[i].n_dims != 2) continue;
        if (d[i].type != PN_Q8_0 && d[i].type != PN_Q4_1
                                 && d[i].type != PN_Q4_0
                                 && d[i].type != PN_Q4_K
                                 && d[i].type != PN_Q6_K) continue;
        uint32_t cols = (uint32_t)d[i].dims[1];
        int sup = (d[i].type == PN_Q4_K || d[i].type == PN_Q6_K);
        if (cols % (sup ? PN_QK_K : PN_QK)) continue;
        const char *w = map + h->data_off + d[i].offset;
        size_t rb = pn_row_bytes(d[i].type, cols);
        uint32_t rows = (uint32_t)d[i].dims[0] < 16 ? (uint32_t)d[i].dims[0] : 16;

        uint32_t T = 3, bstride = cols / PN_QK + 1;
        float *x = pn_alloc((size_t)T * cols * sizeof(float));
        for (size_t k = 0; k < (size_t)T * cols; k++) x[k] = frand();
        int8_t *xq = pn_alloc((size_t)T * cols);
        float *xd = pn_alloc((size_t)T * bstride * sizeof(float));
        float *xs = pn_alloc((size_t)T * bstride * sizeof(float));
        int deint = pn_k_act_deinterleave(d[i].type, T);
        for (uint32_t t = 0; t < T; t++)
            pn_k_quantize_row_i8(x + (size_t)t * cols, xq + (size_t)t * cols,
                                 xd + (size_t)t * bstride, xs + (size_t)t * bstride,
                                 cols, deint);
        float *out = pn_alloc((size_t)T * rows * sizeof(float));
        void *scratch = pn_alloc(pn_k_scratch_bytes(cols) + 64);
        pn_act8 a = { xq, xd, xs, cols, bstride, T };
        pn_k_gemm_i8(out, rows, 0, rows, w, rb, d[i].type, cols, &a, scratch);

        double *wd = pn_alloc((size_t)cols * sizeof(double)), amax = 0;
        int bad0 = g_bad;
        for (uint32_t r = 0; r < rows; r++) {
            ref_dequant(wd, w + r * rb, d[i].type, cols);
            for (uint32_t t = 0; t < T; t++) {
                const int8_t *q = xq + (size_t)t * cols;
                const float *dd = xd + (size_t)t * bstride;
                double acc = 0;
                for (uint32_t k = 0; k < cols; k++) {
                    uint32_t lane = deint ? (k / PN_QK) * PN_QK + (k & 1) * 16
                                            + ((k % PN_QK) >> 1) : k;
                    acc += wd[k] * ((double)q[lane] * (double)dd[k / PN_QK]);
                }
                if (fabs(acc) > amax) amax = fabs(acc);
                check(d[i].name, out[(size_t)t * rows + r], acc, fabs(acc) + 1.0);
            }
        }
        printf("%-22s %-5s cols %5u rows %3u  |out|max %7.2f  %s\n",
               d[i].name, pn_type_name(d[i].type), cols, rows, amax,
               g_bad == bad0 ? "ok" : "FAIL");
        /* and the same rows through every path, bit for bit */
        const uint32_t eTs[] = { 1, 3, 5, 9, 64 };
        for (unsigned e = 0; e < sizeof eTs / sizeof eTs[0]; e++)
            exact_case(d[i].name, d[i].type, cols, rows, eTs[e], w);
        free(x); free(xq); free(xd); free(xs); free(out); free(scratch); free(wd);
        tested++;
    }
    pn_unmap((void *)map, size);
}

/* ---------------------------------------------------------- rmsnorm --- */
/*
 * The grouped RMSNorm, against the definition in double. `groups` cuts the
 * row into that many equal chunks, each chunk gets its own scale from its own
 * mean square, and the weight stays full width across the whole row - which is
 * the part that is easy to get wrong, because it is the one place the two
 * reshapes in K2-Horizon's forward() do not bracket.
 *
 * Two things here are checked exactly rather than to a tolerance.
 *
 *   - groups == 1 must be bit-identical to the ungrouped norm. That is the
 *     claim every existing .pnf rests on, since none of them records a group
 *     count and all of them read as 1.
 *   - a group must not see outside itself: normalising one chunk on its own,
 *     as a row of its own with one group, must give the same bits as
 *     normalising it as part of the whole row. If it does not, the scale is
 *     leaking across the chunk boundary.
 */
static void check_rmsnorm(uint32_t n, uint32_t groups, float spread) {
    const float eps = 1e-6f;
    uint32_t g = n / groups;
    float *x = pn_alloc((size_t)n * sizeof(float));
    float *w = pn_alloc((size_t)n * sizeof(float));
    float *out = pn_alloc((size_t)n * sizeof(float));
    float *one = pn_alloc((size_t)n * sizeof(float));
    double *want = pn_alloc((size_t)n * sizeof(double));
    int bad0 = g_bad;

    for (uint32_t i = 0; i < n; i++) {
        x[i] = frand() * spread;
        w[i] = 0.5f + frand() * 0.5f;
    }
    /* the reference, all in double: sum of squares over the chunk, its mean,
     * the reciprocal square root, then the full-width weight */
    for (uint32_t k = 0; k < n; k += g) {
        double ss = 0;
        for (uint32_t i = k; i < k + g; i++) ss += (double)x[i] * (double)x[i];
        double sc = 1.0 / sqrt(ss / (double)g + (double)eps);
        for (uint32_t i = k; i < k + g; i++) want[i] = (double)x[i] * sc * (double)w[i];
    }

    pn_rmsnorm_row(out, x, w, n, groups, eps);

    double worst = 0, wabs = 0;
    for (uint32_t i = 0; i < n; i++) {
        double d = fabs((double)out[i] - want[i]);
        if (d > wabs) wabs = d;
        if (fabs(want[i]) > 1e-30 && d / fabs(want[i]) > worst) worst = d / fabs(want[i]);
    }
    if (worst > 1e-5) { printf("  FAIL rmsnorm rel %.3g\n", worst); g_bad++; }

    /* each chunk alone, as its own single-group row, must give the same bits */
    for (uint32_t k = 0; k < n; k += g)
        pn_rmsnorm_row(one + k, x + k, w + k, g, 1, eps);
    for (uint32_t i = 0; i < n; i++)
        if (memcmp(&one[i], &out[i], sizeof(float)) != 0) {
            printf("  FAIL rmsnorm group %u leaks at lane %u: %.9g vs %.9g\n",
                   i / g, i, (double)one[i], (double)out[i]);
            g_bad++; break;
        }

    printf("rmsnorm n=%-5u groups=%-3u max rel %.3g  max abs %.3g  %s\n",
           n, groups, worst, wabs, g_bad == bad0 ? "ok" : "FAIL");
    free(x); free(w); free(out); free(one); free(want);
}

/* groups == 1 against the whole-row norm written out here separately, on the
 * geometries every existing file actually runs. This is the regression test
 * for "the grouped path cost nothing": if these ever differ, a .pnf with no
 * norm_groups is being computed differently than it was. */
static void check_rmsnorm_ungrouped(uint32_t n) {
    const float eps = 1e-6f;
    float *x = pn_alloc((size_t)n * sizeof(float));
    float *w = pn_alloc((size_t)n * sizeof(float));
    float *out = pn_alloc((size_t)n * sizeof(float));
    float *ref = pn_alloc((size_t)n * sizeof(float));
    for (uint32_t i = 0; i < n; i++) { x[i] = frand() * 8.0f; w[i] = 0.5f + frand() * 0.5f; }

    double ss = 0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float scale = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (uint32_t i = 0; i < n; i++) ref[i] = x[i] * scale * w[i];

    pn_rmsnorm_row(out, x, w, n, 1, eps);
    int ok = memcmp(ref, out, (size_t)n * sizeof(float)) == 0;
    if (!ok) { g_bad++; }
    printf("rmsnorm n=%-5u groups=1   bit-identical to the ungrouped row  %s\n",
           n, ok ? "ok" : "FAIL");
    free(x); free(w); free(out); free(ref);
}

/* --------------------------------------------------------------- rope --- */

/* The frequency band, from the definition, in double, written a second time
 * and deliberately not the same way core/forward.c writes it.
 *
 * llama3 is expressed here in *turns across the pretraining window* rather
 * than in wavelengths - turns = orig / wavelen = orig * freq / 2pi - which is
 * the same three regions reached by different algebra, so a sign or a swapped
 * bound in either copy shows up as a disagreement rather than as two files
 * agreeing on the same mistake. yarn's correction range is written as a
 * logarithm in base theta for the same reason.
 *
 * `default` is the one case held to the last bit: it is what every model in
 * the tree but Llama-3.2 and K2-Horizon-0.9B uses, and the claim being made
 * is that adding the scalings moved nothing for them. */
static double ref_rope_freq(const pn_rope_spec *s, uint32_t i) {
    const double two_pi = 6.283185307179586476925286766559;
    double dim = (double)s->dim, half = dim / 2.0;
    double f = 1.0 / pow((double)s->theta, (double)(2 * i) / dim);
    double factor = (double)s->factor, orig = (double)s->orig_ctx;

    switch (s->kind) {
    case PN_ROPE_NONE:
        return f;
    case PN_ROPE_LINEAR:
        return f / factor;
    case PN_ROPE_LLAMA3: {
        double lo = (double)s->low_freq, hi = (double)s->high_freq;
        double turns = orig * f / two_pi;     /* rotations across the window */
        if (turns < lo) return f / factor;    /* too slow to complete one */
        if (turns > hi) return f;             /* many turns: already trained */
        double t = (turns - lo) / (hi - lo);
        return f * ((1.0 - t) / factor + t);
    }
    default: {
        /* the index at which a frequency makes `rot` turns across the window */
        double lt = log((double)s->theta);
        double low  = half * log(orig / ((double)s->beta_fast * two_pi)) / lt;
        double high = half * log(orig / ((double)s->beta_slow * two_pi)) / lt;
        if (s->truncate) { low = floor(low); high = ceil(high); }
        if (low < 0.0) low = 0.0;
        if (high > dim - 1.0) high = dim - 1.0;
        if (low == high) high += 0.001;
        double t = ((double)i - low) / (high - low);
        if (t < 0.0) t = 0.0;
        if (t > 1.0) t = 1.0;
        return f * (t / factor + (1.0 - t));
    }
    }
}

static const char *rope_kind_name(uint32_t k) {
    switch (k) {
    case PN_ROPE_NONE:   return "default";
    case PN_ROPE_LINEAR: return "linear";
    case PN_ROPE_LLAMA3: return "llama3";
    default:             return "yarn";
    }
}

/* One spec's table against that reference, plus the three things about it
 * that are structural rather than numeric: how many frequencies each region
 * holds, that cos and sin carry the attention factor and nothing else, and -
 * for an unscaled band - that every float is the one the plain formula gives. */
static void check_rope(const char *what, const pn_rope_spec *s, uint32_t n) {
    uint32_t half = s->dim / 2;
    float *tbl = pn_alloc((size_t)n * s->dim * sizeof(float));
    int bad0 = g_bad;
    double worst = 0, a = (double)s->attn_factor;
    uint32_t kept = 0, scaled = 0, ramp = 0;

    /* in two pieces, as a context builds it (core/forward.c, rope_reach) */
    pn_build_rope(tbl, 0, n / 3, s);
    pn_build_rope(tbl, n / 3, n, s);

    for (uint32_t i = 0; i < half; i++) {
        double want = ref_rope_freq(s, i);
        double plain = 1.0 / pow((double)s->theta, (double)(2 * i) / (double)s->dim);
        double rel = fabs(want - plain) / plain;
        if (rel < 1e-12) kept++;
        else if (fabs(want - plain / (double)s->factor) < 1e-12 * plain) scaled++;
        else ramp++;

        for (uint32_t p = 0; p < n; p++) {
            const float *row = tbl + (size_t)p * s->dim;
            double ang = (double)p * want;
            double wc = cos(ang) * a, ws = sin(ang) * a;
            if (s->kind == PN_ROPE_NONE) {
                /* the unscaled band has to be the same bits it always was */
                float ec = (float)cos((double)p * plain);
                float es = (float)sin((double)p * plain);
                if (memcmp(&row[i], &ec, sizeof ec) ||
                    memcmp(&row[i + half], &es, sizeof es)) {
                    if (++g_bad < bad0 + 5)
                        printf("  FAIL %s: p=%u i=%u cos %.9g/%.9g sin %.9g/%.9g\n",
                               what, p, i, (double)row[i], (double)ec,
                               (double)row[i + half], (double)es);
                }
            }
            double dc = fabs((double)row[i] - wc), ds = fabs((double)row[i + half] - ws);
            if (dc > worst) worst = dc;
            if (ds > worst) worst = ds;
        }
        /* cos^2 + sin^2 is the attention factor squared and nothing else:
         * that multiplier is on the table, so it reaches the rotated q and
         * the rotated k alike and an attention logit carries its square. */
        for (uint32_t p = 0; p < n; p += 7) {
            const float *row = tbl + (size_t)p * s->dim;
            double r = (double)row[i] * row[i] + (double)row[i + half] * row[i + half];
            if (fabs(r - a * a) > 1e-6 * a * a) {
                printf("  FAIL %s: cos^2+sin^2 = %.9g, want %.9g at p=%u i=%u\n",
                       what, r, a * a, p, i);
                g_bad++;
                break;
            }
        }
    }
    if (worst > 2e-6) {
        printf("  FAIL %s: worst cos/sin error %.3g\n", what, worst);
        g_bad++;
    }
    printf("rope %-30s %-7s dim %3u  %2u kept / %2u ramp / %2u scaled  "
           "worst %.2g  %s\n", what, rope_kind_name(s->kind), s->dim,
           kept, ramp, scaled, worst, g_bad == bad0 ? "ok" : "FAIL");
    free(tbl);
}

static pn_rope_spec rope_spec(float theta, uint32_t dim) {
    pn_rope_spec s;
    memset(&s, 0, sizeof s);
    s.theta = theta; s.dim = dim;
    s.factor = 1.0f; s.attn_factor = 1.0f; s.truncate = 1;
    return s;
}

/* The band boundaries, walked in fine steps.
 *
 * The cases above name geometries; this one exists because the mistakes that
 * survive review in this kind of code are at the joins - a `<` that should be
 * `<=`, a bound compared in the wrong units, a ramp that runs the other way -
 * and those only show at the one setting that puts a boundary on a dimension
 * index. So both scalings are swept across their boundary parameter finely
 * enough that every index is crossed many times, and every frequency of every
 * spec is held against the same reference. One line out, because 20,000 ok
 * lines say nothing. */
static void check_rope_sweep(void) {
    int bad0 = g_bad;
    uint32_t specs = 0, freqs = 0;
    double worst = 0;

    for (int d = 0; d < 2; d++) {
        uint32_t dim = d ? 128 : 64;
        for (int hi = 101; hi <= 6400; hi++) {
            pn_rope_spec s = rope_spec(500000.0f, dim);
            s.kind = PN_ROPE_LLAMA3; s.factor = 32.0f; s.orig_ctx = 8192;
            s.low_freq = 1.0f; s.high_freq = (float)hi / 100.0f;
            specs++;
            for (uint32_t i = 0; i < dim / 2; i++, freqs++) {
                double want = ref_rope_freq(&s, i);
                double got = pn_rope_freq(&s, i);
                double rel = fabs(got - want) / want;
                if (rel > worst) worst = rel;
                if (rel > 1e-9 && ++g_bad < bad0 + 6)
                    printf("  FAIL llama3 sweep dim %u high %g i %u: "
                           "%.17g vs %.17g\n", dim, (double)s.high_freq, i, got, want);
            }
        }
        for (int t = 0; t < 2; t++)
            for (int bs = 10; bs <= 6400; bs++) {
                pn_rope_spec s = rope_spec(1000000.0f, dim);
                s.kind = PN_ROPE_YARN; s.factor = 16.0f; s.orig_ctx = 8192;
                s.beta_fast = 128.0f; s.beta_slow = (float)bs / 100.0f;
                s.truncate = (uint32_t)t;
                specs++;
                for (uint32_t i = 0; i < dim / 2; i++, freqs++) {
                    double want = ref_rope_freq(&s, i);
                    double got = pn_rope_freq(&s, i);
                    double rel = fabs(got - want) / want;
                    if (rel > worst) worst = rel;
                    if (rel > 1e-9 && ++g_bad < bad0 + 6)
                        printf("  FAIL yarn sweep dim %u beta_slow %g t %d i %u: "
                               "%.17g vs %.17g\n", dim, (double)s.beta_slow, t, i,
                               got, want);
                }
            }
    }
    printf("rope boundary sweep               %u specs, %u frequencies, "
           "worst rel %.2g  %s\n", specs, freqs, worst,
           g_bad == bad0 ? "ok" : "FAIL");
}

static void check_rope_all(void) {
    /* default: every model in the tree but two, and the case that has to
     * build the bits it built before any of this existed */
    pn_rope_spec s = rope_spec(10000.0f, 64);
    check_rope("SmolLM2 / MiniCPM5", &s, 64);
    s = rope_spec(500000.0f, 128);
    check_rope("SmolLM3", &s, 64);
    s = rope_spec(10000000.0f, 128);
    check_rope("K2-Horizon-3.7B", &s, 64);

    /* linear: one divide, no boundary to get wrong */
    s = rope_spec(10000.0f, 64); s.kind = PN_ROPE_LINEAR; s.factor = 8.0f;
    check_rope("linear factor 8", &s, 64);

    /* llama3 as Llama-3.2 ships it, at both head widths in the family */
    pn_rope_spec l3 = rope_spec(500000.0f, 64);
    l3.kind = PN_ROPE_LLAMA3; l3.factor = 32.0f;
    l3.low_freq = 1.0f; l3.high_freq = 4.0f; l3.orig_ctx = 8192;
    check_rope("Llama-3.2-1B", &l3, 64);
    l3.dim = 128;
    check_rope("Llama-3.2-3B", &l3, 64);

    /* the ramp, widened and narrowed. 1/32 puts most of the band inside it;
     * 3.999/4 is narrow enough that one index either side of the boundary is
     * a different region, which is where an off-by-one lives. */
    l3.dim = 128; l3.low_freq = 1.0f; l3.high_freq = 32.0f;
    check_rope("llama3 wide ramp 1/32", &l3, 64);
    l3.low_freq = 3.999f; l3.high_freq = 4.0f;
    check_rope("llama3 ramp one index wide", &l3, 64);
    /* a band whose ends fall outside it altogether: every frequency kept,
     * and every frequency scaled */
    l3.low_freq = 1e-4f; l3.high_freq = 2e-4f;
    check_rope("llama3 band above the top", &l3, 64);
    l3.low_freq = 1e6f; l3.high_freq = 2e6f;
    check_rope("llama3 band below the bottom", &l3, 64);
    /* a factor of 1, which is the identity through the whole ramp */
    l3.low_freq = 1.0f; l3.high_freq = 4.0f; l3.factor = 1.0f;
    check_rope("llama3 factor 1", &l3, 64);

    /* yarn as K2-Horizon-0.9B ships it, then the same band untruncated -
     * the rounding of the two ends is the difference, and it moves the ramp */
    pn_rope_spec y = rope_spec(1000000.0f, 64);
    y.kind = PN_ROPE_YARN; y.factor = 16.0f;
    y.beta_fast = 128.0f; y.beta_slow = 4.0f; y.orig_ctx = 8192;
    y.attn_factor = 1.2772588722239782f; y.truncate = 1;
    check_rope("K2-Horizon-0.9B", &y, 64);
    y.truncate = 0;
    check_rope("yarn untruncated", &y, 64);
    y.truncate = 1;
    /* the low end of the correction range pushed below zero, so the ramp
     * starts at the very first frequency and none is left unscaled */
    y.beta_fast = 2000.0f; y.beta_slow = 17.4f;
    check_rope("yarn range clamped at 0", &y, 64);
    /* and the high end pushed past the top. It clamps to dim - 1 and not to
     * dim/2 - 1, although there are only dim/2 frequencies, so the ramp runs
     * out over an index the band never reaches and *nothing* is fully
     * interpolated. That asymmetry is in the reference implementation and
     * not in the paper, and it is worth a case of its own because it is the
     * kind of thing a careful reading would "fix". */
    y.beta_fast = 1.0f; y.beta_slow = 2e-9f;
    check_rope("yarn range clamped at dim-1", &y, 64);
    /* the paper's defaults, at the wider head */
    y.dim = 128; y.beta_fast = 32.0f; y.beta_slow = 1.0f; y.attn_factor = 1.0f;
    check_rope("yarn beta 32/1", &y, 64);
    /* and a range that collapses to a single index, which is the divide by
     * zero the 0.001 nudge exists to stop */
    y.dim = 64; y.beta_fast = 100.0f; y.beta_slow = 99.0f; y.truncate = 0;
    check_rope("yarn zero-width range", &y, 64);

    check_rope_sweep();
}

int main(int argc, char **argv) {
    /* --exact-report prints where the int8 paths disagree without failing;
     * --exact runs only that check (and the file's rows, given one) */
    int exact_only = 0;
    while (argc > 1 && argv[1][0] == '-' && argv[1][1] == '-') {
        if (!strcmp(argv[1], "--exact-report")) g_exact_strict = 0, g_exact_quiet = -1;
        else if (!strcmp(argv[1], "--exact")) exact_only = 1;
        else { fprintf(stderr, "kcheck: unknown option %s\n", argv[1]); return 2; }
        argv++; argc--;
    }
    if (exact_exempt()) {
        g_exact_strict = 0;
        if (!g_exact_quiet) g_exact_quiet = 1;
        printf("note: %s is exempt from failing the exact check (see exact_exempt);"
               " --exact-report lists its differences\n", pn_backend_name);
    }
    if (exact_only) {
        printf("backend: %s\n", pn_backend_name);
        check_exact();
        check_dots();
        if (argc > 1) check_file(argv[1]);
        printf("%s: %d failures\n", g_bad ? "FAIL" : "ok", g_bad);
        return g_bad != 0;
    }
    const uint32_t widths[] = { 32, 64, 96, 128, 1536, 2048, 4096, 6144, 8192 };
    const uint32_t kwidths[] = { 256, 512, 768, 1536, 2048, 4096, 6144, 8192 };
    /* 2 and 8 bracket the small-T gemm a backend may switch to for a verify
     * chunk; 7 straddles its column grouping and 64 is the prefill panel. */
    const uint32_t Ts[] = { 1, 2, 3, 4, 7, 8, 64 };

    printf("backend: %s\n", pn_backend_name);
    for (unsigned w = 0; w < sizeof widths / sizeof widths[0]; w++)
        for (unsigned t = 0; t < sizeof Ts / sizeof Ts[0]; t++) {
            gemm_case(PN_Q8_0, widths[w], 13, Ts[t]);
            gemm_case(PN_Q4_1, widths[w], 13, Ts[t]);
            gemm_case(PN_Q4_0, widths[w], 13, Ts[t]);
        }
    /* q4_k's row is whole 256-weight super-blocks, so its widths are the
     * multiples of 256 only - llama.cpp cannot emit a Q4_K tensor that is
     * not one, and pn_matmul falls back to the f32 path if it ever sees one. */
    for (unsigned w = 0; w < sizeof kwidths / sizeof kwidths[0]; w++)
        for (unsigned t = 0; t < sizeof Ts / sizeof Ts[0]; t++) {
            gemm_case(PN_Q4_K, kwidths[w], 13, Ts[t]);
            gemm_case(PN_Q6_K, kwidths[w], 13, Ts[t]);
        }
    check_dequant(PN_Q8_0, 1536);
    check_dequant(PN_Q4_1, 1536);
    check_dequant(PN_Q4_0, 1536);
    check_dequant(PN_Q4_0, 32);
    check_dequant(PN_Q4_K, 1536);
    check_dequant(PN_Q4_K, 256);
    check_dequant(PN_Q6_K, 1536);
    check_dequant(PN_Q6_K, 256);
    check_attn(64, 1);
    check_attn(128, 4);
    check_attn(96, 8);
    /* group counts that are not one of the specialised sizes: 3 and 5 are
     * their own cases, 7 goes through the fours-plus-remainder path */
    check_attn(128, 3);
    check_attn(64, 5);    /* 40 q heads over 8 kv heads */
    check_attn(68, 5);    /* and the same group with a head_dim past the 8-lane unroll */
    check_attn(5, 5);     /* G=5 with no vector iteration at all */
    check_attn(96, 7);
    /* and the same geometries through the run-at-a-time pair. The position
     * counts straddle the accumulate's position chunk (32 KB of V rows: 256
     * positions at head_dim 64, 64 at 256) and the head_dim tail. */
    check_attn_n(64, 5, 544);   /* Granite 4.2-3B at the bench's position */
    check_attn_n(64, 5, 255);
    check_attn_n(64, 5, 256);
    check_attn_n(64, 5, 257);
    check_attn_n(64, 8, 1);
    /* the A72's tiles (backend/neon): every row-tile remainder, both
     * position parities, and either side of its 128-position run */
    check_attn_n(64, 3, 1);
    check_attn_n(64, 3, 129);
    check_attn_n(64, 8, 258);
    check_attn_n(64, 4, 127);
    check_attn_n(64, 2, 131);
    check_attn_n(64, 1, 64);
    check_attn_n(64, 16, 33);
    check_attn_n(64, 16, 1001); /* an encoder block (core/forward.c): sixteen columns of
                                 * one head, across several accumulate chunks */
    check_attn_n(72, 16, 1001); /* the same at SigLIP2 so400m's head width (LFM2.5-VL
                                 * 1.6B and 3B, Qwen3.5-9B's tower) */
    check_attn_n(72, 16, 33);
    check_attn_n(72, 9, 130);
    check_attn_n(72, 8, 57);
    check_attn_n(72, 4, 65);
    check_attn_n(72, 1, 7);
    check_attn_bidir(64, 16, 936);   /* Qwen3.5 and SigLIP2 base towers, airliner.jpg */
    check_attn_bidir(72, 16, 936);   /* SigLIP2 so400m */
    check_attn_bidir(64, 16, 2394);  /* Gemma 4 */
    check_attn_bidir(72, 9, 37);     /* a head's last block, and odd tails */
    check_attn_bidir(64, 1, 5);
    check_attn_bidir(128, 16, 64);   /* a width no backend takes whole */
    check_attn_n(128, 6, 77);
    /* head_dim 128 and 256 now have a literal case of their own for every
     * group size (CLIMB.md h4b2), so every one of those bodies is checked
     * against the per-position pair, either side of the accumulate's chunk. */
    check_attn_n(256, 4, 130);  /* head_dim 256: chunk 64, so three of them */
    check_attn_n(256, 4, 512);  /* Spark-X2.5 4B, a sliding layer at the cap */
    check_attn_n(256, 8, 65);
    check_attn_n(256, 16, 64);
    check_attn_n(256, 5, 63);
    check_attn_n(256, 3, 1);
    check_attn_n(256, 2, 129);
    check_attn_n(256, 1, 128);
    check_attn_n(128, 3, 70);
    check_attn_n(128, 4, 128);
    check_attn_n(128, 8, 129);
    check_attn_n(128, 16, 1);
    check_attn_n(128, 5, 127);
    check_attn_n(128, 2, 63);
    check_attn_n(128, 1, 64);
    check_attn_n(68, 5, 33);    /* head_dim past the 16-wide accumulate slice */
    check_attn_n(5, 5, 9);      /* and one with no vector iteration at all */
    check_attn_n(96, 7, 40);    /* a group with no case of its own */
    /* the avx2 run tiles: rows in threes, positions in fours, so every row
     * and position remainder, and either side of a 64-position K run */
    check_attn_n(64, 11, 37);
    check_attn_n(64, 13, 130);
    check_attn_n(64, 15, 5);
    check_attn_n(128, 9, 66);
    check_attn_n(256, 12, 70);
    check_softmax_row(544, 8.0f);     /* the attention row Granite 4.2-3B runs */
    check_softmax_row(544, 60.0f);    /* a spread that pushes the tail to zero */
    check_softmax_row(7, 1.0f);       /* shorter than one vector step */
    check_softmax_row(13, 200.0f);    /* and one that underflows most of the row */
    check_softmax_row(2394, 8.0f);    /* an image tower's row: Gemma 4 at 266 tokens */
    check_softmax_row(37, 4.0f);      /* past a 32-wide step and an 8-wide one */
    check_store_f16();
    check_quantize();
    /* The head widths the fleet has: 576 is nine groups (SmolLM2-135M), 960
     * fifteen, and 128 the narrowest a sketch is built for. */
    check_sketch(576, 9, 0);
    check_sketch(960, 5, 0);
    check_sketch(1024, 8, 0);
    check_sketch(4096, 3, 0);
    check_sketch(128, 4, 0);
    check_sketch(2048, 2, 1);
    check_sketch(2048, 2, 2);
    check_shortconv();
    check_conv_silu(6144, 4, 5);   /* the Qwen3.5 geometry */
    check_conv_silu(13, 4, 7);     /* a channel tail past the group */
    check_conv_silu(9, 3, 4);      /* and a three-tap width */
    check_swiglu(9216, 12.0f);  /* the Qwen3.5-4B MLP width */
    check_swiglu(4096, 40.0f);  /* the gated norm, and a spread that saturates */
    check_swiglu(23, 12.0f);    /* a run with a remainder at both ends */
    check_silu_points();
    check_geglu(10240, 6.0f);   /* the Spark-X2.5-4B MLP width */
    check_geglu(6656, 16.0f);   /* the 1.7B's, and a spread past the edge */
    check_geglu(23, 6.0f);      /* a run with a remainder at both ends */
    check_gelu_points();
    check_geglu_tanh(2048, 6.0f);  /* the EmbeddingGemma 2 MLP width */
    check_geglu_tanh(512, 16.0f);  /* its PLE gate, and a spread past the clamp */
    check_softcap();
    check_geglu_tanh(23, 6.0f);    /* a run with a remainder at both ends */
    check_gelu_tanh_points();
    /* The grouped norm. 2560/2 is K2-Horizon-3.7B's own geometry; the rest
     * are group counts and chunk sizes that are not a vector width, so a
     * hand-unrolled version of this would have to get its tail right. */
    check_rmsnorm(2560, 2, 8.0f);      /* K2-Horizon-3.7B */
    check_rmsnorm(2560, 1, 8.0f);      /* the same row, ungrouped */
    check_rmsnorm(4096, 4, 8.0f);      /* K2-Horizon-7B */
    check_rmsnorm(2560, 5, 40.0f);     /* a chunk of 512, and a wide spread */
    check_rmsnorm(2048, 16, 8.0f);     /* a non-trivial group count */
    check_rmsnorm(105, 7, 8.0f);       /* chunks of 15: no vector width divides it */
    check_rmsnorm(12, 3, 1e-3f);       /* small values, where eps decides the scale */
    check_rmsnorm(7, 7, 8.0f);         /* one lane per group */
    check_rmsnorm_ungrouped(2048);     /* SmolLM2-135M / Llama-3.2 hidden */
    check_rmsnorm_ungrouped(2560);
    check_rmsnorm_ungrouped(576);
    check_delta(128, 128);   /* the Qwen3.5 geometry */
    check_delta(5, 12);      /* a tail past the 8-lane unroll */
    check_delta(3, 10);      /* and one past the 4-lane one */
    check_delta_chunk(128, 128, 64);   /* a whole prefill chunk */
    check_delta_chunk(128, 128, 2);
    check_delta_chunk(7, 20, 5);       /* a slice and a one-vector tail */
    check_delta_chunk(5, 12, 3);
    check_delta_chunk(3, 10, 4);       /* lanes past the last vector */
    check_kda_chunk(128, 128, 64);     /* Ling 3.0's heads, a prefill chunk */
    check_kda_chunk(128, 128, 1);
    check_kda_chunk(128, 128, 3);
    check_kda_chunk(7, 20, 5);         /* a slice and a one-vector tail */
    check_kda_chunk(3, 10, 4);         /* lanes past the last vector */
    check_rope_all();
    check_exact();
    check_dots();
    if (argc > 1) check_file(argv[1]);

    printf("%s: %d failures\n", g_bad ? "FAIL" : "ok", g_bad);
    return g_bad != 0;
}
