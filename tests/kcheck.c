/* Every backend kernel against a reference written here, in double.
 *
 * The point of this test is not "does the matmul work". It is that a tuned
 * backend and backend/ref must agree, and the only way to make that a claim
 * rather than a hope is to compute the same arithmetic a third time, from the
 * definition, in a place neither of them can influence. The int8 path is
 * integer, so the reference dequantises *both* operands exactly and dots them
 * in float64: any disagreement past fp32 rounding is a real one.
 *
 *     ./tests/kcheck [model.pnf]
 *
 * With a file it also runs real weight rows, which is how a layout mistake
 * that random data cannot produce - a row whose scales are all one sign, a
 * column count that is not a multiple of 256 - gets caught.
 */
#include "pinfer.h"
#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

static int g_bad = 0;
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;

static float frand(void) {
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    uint32_t x = (uint32_t)((g_rng * 0x2545F4914F6CDD1Dull) >> 40);
    return (float)x / 4194304.0f - 1.0f;         /* [-1, 1) */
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
    pn_tensor w = { W, PN_F32, C, K, "l0.conv_w", NULL };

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

/* ------------------------------------------------------- a real file --- */

/* Reads the descriptors straight out of the mapping rather than going through
 * pn_model_load, so the kernel test needs no tokenizer and no architecture. */
static void check_file(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { printf("cannot open %s\n", path); g_bad++; return; }
    struct stat st;
    if (fstat(fd, &st) < 0) { close(fd); g_bad++; return; }
    const char *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); printf("mmap failed\n"); g_bad++; return; }
    const pn_header *h = (const pn_header *)map;
    if (h->magic != PN_MAGIC) { printf("%s: not a .pnf\n", path); g_bad++; return; }
    const pn_tensor_desc *d = (const pn_tensor_desc *)(map + h->tensors_off);

    int tested = 0;
    for (uint32_t i = 0; i < h->n_tensors && tested < 6; i++) {
        if (d[i].n_dims != 2) continue;
        if (d[i].type != PN_Q8_0 && d[i].type != PN_Q4_1) continue;
        uint32_t cols = (uint32_t)d[i].dims[1];
        if (cols % PN_QK) continue;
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
        free(x); free(xq); free(xd); free(xs); free(out); free(scratch); free(wd);
        tested++;
    }
    munmap((void *)map, (size_t)st.st_size);
    close(fd);
}

int main(int argc, char **argv) {
    const uint32_t widths[] = { 32, 64, 96, 128, 1536, 2048, 4096, 6144, 8192 };
    const uint32_t Ts[] = { 1, 3, 4, 7, 64 };

    printf("backend: %s\n", pn_backend_name);
    for (unsigned w = 0; w < sizeof widths / sizeof widths[0]; w++)
        for (unsigned t = 0; t < sizeof Ts / sizeof Ts[0]; t++) {
            gemm_case(PN_Q8_0, widths[w], 13, Ts[t]);
            gemm_case(PN_Q4_1, widths[w], 13, Ts[t]);
        }
    check_dequant(PN_Q8_0, 1536);
    check_dequant(PN_Q4_1, 1536);
    check_attn(64, 1);
    check_attn(128, 4);
    check_attn(96, 8);
    /* group counts that are not one of the specialised sizes: 3 is its own
     * case, 5 and 7 go through the fours-plus-remainder path */
    check_attn(128, 3);
    check_attn(64, 5);
    check_attn(96, 7);
    check_store_f16();
    check_shortconv();
    if (argc > 1) check_file(argv[1]);

    printf("%s: %d failures\n", g_bad ? "FAIL" : "ok", g_bad);
    return g_bad != 0;
}
