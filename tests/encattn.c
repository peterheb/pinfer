/* tests/encattn - one encoder layer's attention, in isolation.
 *
 * The image towers' attention (core/forward.c, attn_block_worker with
 * c->bidir_n set) lifted out with its schedule: items of sixteen columns of
 * one head, dealt head-major over the pool, each the scores over every
 * position, a softmax per row and the accumulate. It runs on random fp16
 * K and V and fp32 queries, so a change to a kernel can be priced and its
 * bits compared without a tower around it, on any backend.
 *
 *   tests/encattn [n] [heads] [reps] [threads] [head_dim]
 *
 * Defaults are Gemma 4's tower at its default budget: 2520 patches, 12 heads
 * of 64 (Qwen3.5's 2B and 4B towers are 16 heads; SigLIP2 so400m, the
 * LFM2.5-VL 1.6B and 3B and Qwen3.5-9B towers, 16 heads of 72). Prints,
 * medians of reps: the layer's attention in ms and GMAC/s (2 n^2 heads
 * head_dim MACs), thread 0's
 * scores / softmax / accumulate split, and a digest of the output, which is
 * what two builds compare to show the same bits.
 *
 * PN_EA_RB     rows per item (default 16, PN_ATTN_CB_ENC)
 * PN_EA_SPLIT  the three kernels even where the backend takes the block whole
 *              (pn_k_attn_bidir), for its phase split
 */
#include "pinfer.h"
#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t HD = 64, N = 2520, NH = 12, RB = 16;
static uint16_t *kc, *vc;        /* [NH][N][HD] */
static float *kc32, *vc32;       /* their fp32 twins, as core keeps them */
static float *qb, *ob;           /* [N][NH*HD]  */
static float *slab;              /* [threads][RB][N + 64] */
static double tph[4];
static int g_split;   /* PN_EA_SPLIT: the three kernels even where the block is one */

static uint64_t frng = 88172645463325252ull;
static float frand(void) {
    frng ^= frng << 13; frng ^= frng >> 7; frng ^= frng << 17;
    return (float)((frng >> 40) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}

static void worker(void *ud, int idx, int nth) {
    (void)ud;
    uint32_t nblk = (N + RB - 1) / RB, total = nblk * NH, srow = N + 64;
    uint32_t qs = NH * HD;
    float scale = 1.0f / sqrtf((float)HD);
    float *sc = slab + (size_t)idx * RB * srow;
    for (uint32_t it = (uint32_t)idx; it < total; it += (uint32_t)nth) {
        uint32_t h = it / nblk, t0 = it % nblk * RB;
        uint32_t R = N - t0 < RB ? N - t0 : RB;
        const float *q = qb + (size_t)t0 * qs + (size_t)h * HD;
        float *o = ob + (size_t)t0 * qs + (size_t)h * HD;
        const uint16_t *kb = kc + (size_t)h * N * HD, *vb = vc + (size_t)h * N * HD;
        float rowmax[PN_MAX_GROUP];
        double a = idx ? 0 : pn_time_ms(), b;
        /* the backend's whole block where it has one, as core asks for it */
        if (kc32) {
            size_t kvo = (size_t)h * N * HD;
            pn_k_attn_bidir(o, qs, q, qs, R, kc32 + kvo, vc32 + kvo, HD, N, HD, scale, sc);
            if (!idx) tph[3] += pn_time_ms() - a;
            continue;
        }
        for (uint32_t r = 0; r < R; r++) rowmax[r] = -INFINITY;
        pn_k_attn_scores_n(sc, srow, q, qs, R, kb, HD, N, HD, scale, rowmax);
        if (!idx) { b = pn_time_ms(); tph[0] += b - a; a = b; }
        for (uint32_t r = 0; r < R; r++) pn_k_softmax_row(sc + (size_t)r * srow, N, rowmax[r]);
        if (!idx) { b = pn_time_ms(); tph[1] += b - a; a = b; }
        for (uint32_t r = 0; r < R; r++) memset(o + (size_t)r * qs, 0, HD * sizeof(float));
        pn_k_attn_accum_n(o, qs, R, sc, srow, vb, HD, N, HD);
        if (!idx) { b = pn_time_ms(); tph[2] += b - a; }
    }
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
    int reps = 5, threads = 4;
    if (argc > 1) N = (uint32_t)atoi(argv[1]);
    if (argc > 2) NH = (uint32_t)atoi(argv[2]);
    if (argc > 3) reps = atoi(argv[3]);
    if (argc > 4) threads = atoi(argv[4]);
    if (argc > 5) HD = (uint32_t)atoi(argv[5]);
    if (HD < 8 || HD > PN_MAX_HEAD_DIM) { fprintf(stderr, "encattn: head_dim 8..%d\n", PN_MAX_HEAD_DIM); return 2; }
    g_split = getenv("PN_EA_SPLIT") != NULL;
    if (getenv("PN_EA_RB")) RB = (uint32_t)atoi(getenv("PN_EA_RB"));
    if (RB < 1 || RB > PN_MAX_GROUP) { fprintf(stderr, "encattn: rows 1..%d\n", PN_MAX_GROUP); return 2; }
    pn_set_nthreads(threads);
    pn_pool_start(threads);

    size_t kvn = (size_t)NH * N * HD;
    kc = pn_alloc(kvn * sizeof(uint16_t));
    vc = pn_alloc(kvn * sizeof(uint16_t));
    qb = pn_alloc((size_t)N * NH * HD * sizeof(float));
    ob = pn_alloc((size_t)N * NH * HD * sizeof(float));
    slab = pn_alloc((size_t)threads * RB * (N + 64) * sizeof(float));
    /* scaled as a tower's are after its norms: scores of a few units */
    for (size_t i = 0; i < kvn; i++) kc[i] = pn_f32_to_f16_portable(frand() * 2.0f);
    for (size_t i = 0; i < kvn; i++) vc[i] = pn_f32_to_f16_portable(frand());
    for (size_t i = 0; i < (size_t)N * NH * HD; i++) qb[i] = frand() * 2.0f;
    if (!g_split && pn_k_attn_bidir_hd(HD)) {
        kc32 = pn_alloc(kvn * sizeof(float));
        vc32 = pn_alloc(kvn * sizeof(float));
        pn_k_load_f16(kc32, kc, (uint32_t)kvn);
        pn_k_load_f16(vc32, vc, (uint32_t)kvn);
    }

    double *ms = pn_alloc((size_t)reps * sizeof(double)), *ph[4];
    for (int p = 0; p < 4; p++) ph[p] = pn_alloc((size_t)reps * sizeof(double));
    pn_pool_run(worker, NULL);                        /* warm */
    for (int r = 0; r < reps; r++) {
        tph[0] = tph[1] = tph[2] = tph[3] = 0;
        double t0 = pn_time_ms();
        pn_pool_run(worker, NULL);
        ms[r] = pn_time_ms() - t0;
        for (int p = 0; p < 4; p++) ph[p][r] = tph[p];
    }
    qsort(ms, (size_t)reps, sizeof(double), cmpd);
    for (int p = 0; p < 4; p++) qsort(ph[p], (size_t)reps, sizeof(double), cmpd);
    uint64_t dg = 1469598103934665603ull;
    const unsigned char *bytes = (const unsigned char *)ob;
    for (size_t i = 0; i < (size_t)N * NH * HD * sizeof(float); i++) dg = (dg ^ bytes[i]) * 1099511628211ull;

    double mac = 2.0 * N * N * NH * HD;
    printf("encattn %s: n %u heads %u x %u rows %u threads %d: %.2f ms (min %.2f max %.2f), %.1f GMAC/s\n",
           pn_backend_name, N, NH, HD, RB, threads, ms[reps / 2], ms[0], ms[reps - 1],
           mac / ms[reps / 2] / 1e6);
    double per = mac / 2 / threads;
    if (ph[3][reps / 2] > 0)
        printf("  thread 0: the backend's block %.2f ms (%.1f GMAC/s)\n",
               ph[3][reps / 2], 2 * per / ph[3][reps / 2] / 1e6);
    else
    printf("  thread 0: scores %.2f ms (%.1f GMAC/s)  softmax %.2f ms (%.2f ns/elt)  accum %.2f ms (%.1f GMAC/s)\n",
           ph[0][reps / 2], per / ph[0][reps / 2] / 1e6,
           ph[1][reps / 2], ph[1][reps / 2] * 1e6 / ((double)N * N * NH / threads),
           ph[2][reps / 2], per / ph[2][reps / 2] / 1e6);
    printf("  digest %016llx\n", (unsigned long long)dg);
    pn_pool_stop();
    return 0;
}
