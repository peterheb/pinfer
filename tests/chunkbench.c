/* The cost of a forward of T tokens at a decode position, T = 1..16, per call
 * and per token. Prompt-lookup decoding verifies k drafted tokens as one
 * chunk of 1+k, and is worth building only if that chunk costs about what one
 * decode step costs: the weights are read once either way, so the question
 * is whether the small-T gemm keeps up with the memory system.
 *
 * Two columns, because a verifier needs both halves of the answer. `plain` is
 * pn_forward with all == NULL, one lm_head column, which is what a prompt
 * chunk and the T=1 baseline do. `verify` is pn_forward with `all`, every
 * position's logits, which is what the verify step actually calls: the
 * lm_head is the biggest matrix in a small model and running T columns of it
 * instead of one is the price of being able to check a draft at all. Both are
 * given against the same T=1 decode step, because that is what a drafted step
 * is competing with. */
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
    if (reps > 48) reps = 48;              /* 256 + 48 * 16 ids is what toks holds */
    pn_pool_start(pn_nthreads());
    pn_model m;
    pn_model_load(&m, argv[1]);
    pn_model_prefault(&m);
    pn_ctx *c = pn_ctx_new(&m, 2048);

    int32_t toks[1024];
    for (int i = 0; i < 1024; i++) toks[i] = (int32_t)((i * 7919 + 13) % (int)m.vocab);
    const int Ts[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16 };
    const int nT = (int)(sizeof Ts / sizeof *Ts);
    double *ms = malloc((size_t)reps * sizeof *ms);
    float *all = malloc((size_t)PN_CHUNK * m.vocab * sizeof(float));
    double med[2][16];

    for (int pass = 0; pass < 2; pass++) {
        float *av = pass ? all : NULL;
        for (int ti = 0; ti < nT; ti++) {
            int T = Ts[ti];
            pn_ctx_reset(c);
            pn_forward(c, toks, 256, NULL);        /* a decode position, not an empty cache */
            pn_forward(c, toks, (uint32_t)T, av);   /* one warm call */
            for (int r = 0; r < reps; r++) {
                double t0 = pn_time_ms();
                pn_forward(c, toks + 256 + r * T, (uint32_t)T, av);
                ms[r] = pn_time_ms() - t0;
            }
            /* the median, not the mean: one scheduler hiccup in twelve reps
             * moves a mean by more than most of the changes in CLIMB.md did */
            qsort(ms, (size_t)reps, sizeof *ms, cmp_dbl);
            med[pass][ti] = (reps & 1) ? ms[reps / 2]
                                       : 0.5 * (ms[reps / 2 - 1] + ms[reps / 2]);
        }
    }

    double base = med[0][0];
    printf("%-4s %10s %8s %10s %8s %10s\n",
           "T", "plain ms", "x T=1", "verify ms", "x T=1", "ms/token");
    for (int ti = 0; ti < nT; ti++)
        printf("%-4d %10.2f %8.2f %10.2f %8.2f %10.2f\n", Ts[ti],
               med[0][ti], med[0][ti] / base,
               med[1][ti], med[1][ti] / base, med[1][ti] / Ts[ti]);
    free(all);
    free(ms);
    return 0;
}
