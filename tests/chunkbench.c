/* The cost of a forward of T tokens at a decode position, T = 1..8, per call
 * and per token. Prompt-lookup decoding verifies k drafted tokens as one
 * chunk of 1+k, and is worth building only if that chunk costs about what one
 * decode step costs: the weights are read once either way, so the question
 * is whether the small-T gemm keeps up with the memory system. */
#include "pinfer.h"
#include <stdio.h>
#include <stdlib.h>

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: chunkbench <model.pnf> [reps]\n"); return 1; }
    int reps = argc > 2 ? atoi(argv[2]) : 16;
    pn_pool_start(pn_nthreads());
    pn_model m;
    pn_model_load(&m, argv[1]);
    pn_model_prefault(&m);
    pn_ctx *c = pn_ctx_new(&m, 2048);

    int32_t toks[512];
    for (int i = 0; i < 512; i++) toks[i] = (int32_t)((i * 7919 + 13) % (int)m.vocab);
    const int Ts[] = { 1, 2, 3, 4, 5, 6, 8 };
    double *ms = malloc((size_t)reps * sizeof *ms);
    printf("%-6s %10s %10s %8s\n", "T", "ms/call", "ms/token", "x T=1");
    double base = 0;
    for (size_t ti = 0; ti < sizeof Ts / sizeof *Ts; ti++) {
        int T = Ts[ti];
        pn_ctx_reset(c);
        pn_forward(c, toks, 256, NULL);            /* a decode position, not an empty cache */
        pn_forward(c, toks, (uint32_t)T, NULL);     /* one warm call */
        for (int r = 0; r < reps; r++) {
            double t0 = pn_time_ms();
            pn_forward(c, toks + 256 + r * T, (uint32_t)T, NULL);
            ms[r] = pn_time_ms() - t0;
        }
        /* the median, not the mean: one scheduler hiccup in twelve reps moves
         * a mean by more than most of the changes in CLIMB.md did */
        qsort(ms, (size_t)reps, sizeof *ms, cmp_dbl);
        double med = (reps & 1) ? ms[reps / 2]
                                : 0.5 * (ms[reps / 2 - 1] + ms[reps / 2]);
        if (T == 1) base = med;
        printf("%-6d %10.2f %10.2f %8.2f   (best %.2f)\n", T, med, med / T, med / base, ms[0]);
    }
    free(ms);
    return 0;
}
