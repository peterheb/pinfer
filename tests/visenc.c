/* One image through a file's vision tower, for the checks and the timing
 * table: the grid, the digest, the time, and on request every intermediate.
 *
 *     ./tests/visenc model.pnf image [--budget N] [--dump DIR]
 *                    [--runs R] [--threads N] [--text-ctx N]
 *
 * --dump writes each stage the encoder taps (core/vision.h: patches, embed,
 * block0.., deep0.. where the tower has DeepStack, merged) as
 * DIR/<stage>.bin, a u32 row count, a u32 column count
 * and the floats; tests/visionenc.py reads them against the reference.
 * --runs R encodes R times and prints each, then the best, with the time per
 * stage of the best run, and the process's peak RSS. --text-ctx N first
 * builds the text model's context as the chat would (N positions), so the
 * pool and the memory are what they are in use: the encoder's context is a
 * second one beside it (pn_ctx_release). --prefill then also feeds the
 * image's rows to that context, the start and end markers around its run
 * of pads, best of R, which is the text half's cost of the same image.
 */
#include "pinfer.h"
#include "vision.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <sys/resource.h>
#endif

static const char *g_dump;
static double g_t[64];
static char   g_name[64][16];
static int    g_n;

/* POSIX's to report; on Windows the line reads 0 */
static double peak_rss_mb(void) {
#ifndef _WIN32
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss / 1024.0;
#else
    return 0;
#endif
}

static void tap(const char *stage, const float *x, size_t rows, size_t cols) {
    if (g_n < 64) {
        g_t[g_n] = pn_time_ms();
        snprintf(g_name[g_n], sizeof g_name[g_n], "%s", stage);
        g_n++;
    }
    if (!g_dump) return;
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.bin", g_dump, stage);
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "visenc: cannot write %s\n", path); exit(1); }
    uint32_t hdr[2] = { (uint32_t)rows, (uint32_t)cols };
    fwrite(hdr, sizeof hdr, 1, f);
    fwrite(x, sizeof(float), rows * cols, f);
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.pnf image [--budget N] [--dump DIR] "
                "[--runs R] [--threads N] [--text-ctx N [--prefill]]\n", argv[0]);
        return 2;
    }
    uint32_t budget = 0, text_ctx = 0;
    int runs = 1, prefill = 0;
    for (int i = 3; i < argc; i += 2) {
        if (!strcmp(argv[i], "--prefill")) { prefill = 1; i--; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "visenc: %s wants a value\n", argv[i]); return 2; }
        if (!strcmp(argv[i], "--budget")) budget = (uint32_t)atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--dump")) g_dump = argv[i + 1];
        else if (!strcmp(argv[i], "--runs")) runs = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--threads")) pn_set_nthreads(atoi(argv[i + 1]));
        else if (!strcmp(argv[i], "--text-ctx")) text_ctx = (uint32_t)atoi(argv[i + 1]);
        else { fprintf(stderr, "visenc: unknown option %s\n", argv[i]); return 2; }
    }
    pn_model m;
    pn_model_load(&m, argv[1]);
    if (!pn_model_has_vision(&m)) {
        printf("%s: no vision tower\n", argv[1]);
        return 3;
    }
    pn_ctx *text = text_ctx ? pn_ctx_new(&m, text_ctx) : NULL;
    pn_vision_set_budget(&m, budget);
    uint8_t *rgb;
    uint32_t w, h, gh, gw;
    char why[320];
    if (pn_image_read(argv[2], pn_image_max_pixels(&m), &rgb, &w, &h, why, sizeof why)) {
        fprintf(stderr, "visenc: %s\n", why);
        return 1;
    }
    if (pn_vision_grid(&m, w, h, &gh, &gw)) return 1;
    pn_image img = { w, h, rgb, 0, 0 };
    pn_vision_tap = tap;

    double best = 1e30, best_t[64];
    char best_name[64][16];
    int best_n = 0;
    pn_image_embeds e = { 0 };
    for (int r = 0; r < runs; r++) {
        pn_image_embeds_free(&e);
        g_n = 0;
        double t0 = pn_time_ms();
        if (pn_vision_encode(&m, &img, &e)) return 1;
        double ms = pn_time_ms() - t0;
        if (runs > 1) printf("  run %d: %.1f ms\n", r + 1, ms);
        if (ms < best) {
            best = ms;
            best_t[0] = t0;
            memcpy(best_t + 1, g_t, sizeof(double) * (size_t)g_n);
            memcpy(best_name, g_name, sizeof g_name);
            best_n = g_n;
        }
        g_dump = NULL;              /* the first run's dump is the dump */
    }
    if (e.gh != gh || e.gw != gw || e.n != gh * gw) {
        printf("FAIL: pn_vision_grid said %ux%u, the encode made %ux%u (%u rows)\n",
               gw, gh, e.gw, e.gh, e.n);
        return 1;
    }
    printf("%s: %ux%u -> %ux%u tokens (%u), budget %u, digest %016llx\n",
           argv[2], w, h, gw, gh, e.n, pn_vision_budget(&m), (unsigned long long)e.digest);
    /* the rows' own bits, which is what two builds compare to show the same
     * output (the digest above is of the pixels, for the prefix cache); a
     * tower with DeepStack's sets hashes them on after the rows */
    uint64_t rd = 1469598103934665603ull;
    const unsigned char *rb = (const unsigned char *)e.rows;
    for (size_t i = 0; i < (size_t)e.n * m.hidden * sizeof(float); i++) rd = (rd ^ rb[i]) * 1099511628211ull;
    rb = (const unsigned char *)e.deep;
    for (size_t i = 0; i < (size_t)e.n_deep * e.n * m.hidden * sizeof(float); i++)
        rd = (rd ^ rb[i]) * 1099511628211ull;
    printf("  encode %.1f ms (best of %d), %d threads, peak RSS %.1f MB, rows %016llx\n",
           best, runs, pn_nthreads(), peak_rss_mb(), (unsigned long long)rd);
    printf("  stages:");
    for (int i = 0; i < best_n; i++) {
        double d = best_t[i + 1] - best_t[i];
        const char *nm = best_name[i];
        /* blocks one line: their sum and the mean */
        if (!strncmp(nm, "block", 5)) {
            double s = 0; int k = 0;
            while (i < best_n && !strncmp(best_name[i], "block", 5)) {
                s += best_t[i + 1] - best_t[i]; i++; k++;
            }
            i--;
            printf(" blocks %.1f (%d x %.1f)", s, k, s / k);
        } else {
            printf(" %s %.1f", nm, d);
        }
    }
    printf(" ms\n");
    if (prefill && text) {
        int cap = (int)e.n + 3, n = 0;
        int32_t *toks = pn_alloc((size_t)cap * sizeof(int32_t));
        if (m.img_start >= 0) toks[n++] = m.img_start;
        toks[n++] = m.img_pad;
        if (m.img_end >= 0) toks[n++] = m.img_end;
        uint32_t at;
        const char *why = "";
        if ((n = pn_image_expand(&m, toks, n, cap, &e, 1, &at, &why)) < 0) {
            fprintf(stderr, "visenc: %s\n", why);
            return 1;
        }
        double pbest = 1e30;
        for (int r = 0; r < runs; r++) {
            pn_ctx_reset(text);
            pn_ctx_add_image(text, at, &e);
            double t0 = pn_time_ms();
            pn_prefill(text, toks, (uint32_t)n);
            double ms = pn_time_ms() - t0;
            if (ms < pbest) pbest = ms;
        }
        printf("  prefill %d tokens %.1f ms (best of %d), peak RSS %.1f MB\n",
               n, pbest, runs, peak_rss_mb());
        free(toks);
    }
    pn_image_embeds_free(&e);
    free(rgb);
    if (text) pn_ctx_free(text);
    pn_pool_stop();    /* PN_POOL_STATS prints each job's total here */
    pn_model_free(&m);
    return 0;
}
