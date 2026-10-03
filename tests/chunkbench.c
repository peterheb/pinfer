/* The cost of a forward of T tokens at a decode position, T = 1..16, per call
 * and per token. Prompt-lookup decoding verifies k drafted tokens as one
 * chunk of 1+k, and pays only if that chunk costs little more than the decode
 * step it replaces: the weights are read once either way, so the question is
 * whether the small-T gemm keeps up with the memory system.
 *
 * Everything is given in multiples of one decode step as a generation pays
 * it: one token, the head in two stages (core/head.c) with the guards a
 * greedy draw gets. That needs a stream a model predicts, because how often
 * the guard sends a token back to the full head is a property of the
 * distribution (on arbitrary ids LFM2.5-350M sent back 64 of 64), so the ids
 * are prose. The line under the table says how many heads went back.
 *
 * Columns:
 *   plain   T tokens, one head at the last position, in two stages: a held
 *           run fed with nothing drafted (look_commit), and the body of any
 *           chunk of T plus one drawn row.
 *   exact   T tokens, every position's logits exact, one batched lm_head:
 *           what a verify chunk cost before its rows went through the head
 *           one at a time (pn_forward with `all`).
 * and under the table what the head costs on its own: one row in two stages,
 * and the exact batched head over T rows (pn_matmul), which is what a verify
 * chunk pays per row drawn and for the rows it hands to the batched head. */
#include "pinfer.h"
#include <stdio.h>
#include <stdlib.h>

static const char text[] =
"The board on the desk has four small cores and one memory system, and every "
"number that matters about running a model on it comes from that memory. A "
"token is produced by reading every weight once, so the rate of generation is "
"the rate at which the weights can be streamed, divided by their size. The "
"cores are rarely the limit. What the engine can do is read fewer bytes, read "
"them in an order the prefetcher likes, and keep the cores from fighting over "
"the bus. When a reply quotes the question, the engine can guess the next few "
"words and check the guess in one pass over the weights, which costs a little "
"more than a single step and returns several tokens when the guess is right. ";

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static double median(double *ms, int n) {
    qsort(ms, (size_t)n, sizeof *ms, cmp_dbl);
    return (n & 1) ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: chunkbench <model.pnf> [reps]\n"); return 1; }
    int reps = argc > 2 ? atoi(argv[2]) : 16;
    if (reps < 1) reps = 1;
    if (reps > 48) reps = 48;              /* 256 + 48 * 16 ids is what toks holds */
    pn_pool_start(pn_nthreads());
    pn_model m;
    pn_model_load(&m, argv[1]);
    pn_model_prefault(&m);
    pn_ctx *c = pn_ctx_new(&m, 2048);
    pn_head_prepare(c, NULL);

    int32_t toks[1024];
    for (int n = 0; n < 1024; ) {
        int got = pn_tok_encode(m.tok, text, n ? -1 : m.bos_id, toks + n, 1024 - n);
        if (got <= 0) { fprintf(stderr, "chunkbench: the text did not tokenize\n"); return 1; }
        n += got < 1024 - n ? got : 1024 - n;
    }
    const int Ts[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16 };
    const int nT = (int)(sizeof Ts / sizeof *Ts);
    double *ms = malloc((size_t)reps * sizeof *ms);
    float *all = malloc((size_t)PN_CHUNK * m.vocab * sizeof(float));
    double med[2][16], head_ex[16], head_two = 0;
    long two0, back0, two1, back1;

    /* greedy, as tests/draftbench and `pinfer bench` draw */
    c->shortlist_temp = 0; c->shortlist_repeat = 1; c->shortlist_presence = 0;
    pn_head_stats(c, &two0, &back0);
    for (int pass = 0; pass < 2; pass++) {
        float *av = pass ? all : NULL;
        for (int ti = 0; ti < nT; ti++) {
            int T = Ts[ti];
            pn_ctx_reset(c);
            pn_forward(c, toks, 256, NULL);        /* a decode position, not an empty cache */
            c->shortlist = !pass;
            pn_forward(c, toks + 256, (uint32_t)T, av);   /* one warm call */
            for (int r = 0; r < reps; r++) {
                double t0 = pn_time_ms();
                pn_forward(c, toks + 256 + r * T, (uint32_t)T, av);
                ms[r] = pn_time_ms() - t0;
            }
            c->shortlist = 0;
            /* the median, not the mean: one scheduler hiccup in twelve reps
             * moves a mean by more than most of the changes in CLIMB.md did */
            med[pass][ti] = median(ms, reps);

            if (pass) {
                /* the head alone, on the T normed rows the chunk left in
                 * c->xn: the batched exact head, and one row in two stages */
                pn_matmul(c, all, c->xn, &m.lm_head, (uint32_t)T);
                for (int r = 0; r < reps; r++) {
                    pn_act_drop(c);
                    double t0 = pn_time_ms();
                    pn_matmul(c, all, c->xn, &m.lm_head, (uint32_t)T);
                    ms[r] = pn_time_ms() - t0;
                }
                head_ex[ti] = median(ms, reps);
                if (T == 16) {
                    c->shortlist = 1;
                    for (int r = 0; r < reps; r++) {
                        double t0 = pn_time_ms();
                        pn_head(c, c->xn + (size_t)(r % 16) * m.hidden, all);
                        ms[r] = pn_time_ms() - t0;
                    }
                    c->shortlist = 0;
                    head_two = median(ms, reps);
                }
            }
        }
        if (!pass) pn_head_stats(c, &two1, &back1);
    }

    double base = med[0][0];
    printf("%-4s %10s %8s %10s %8s %12s %8s\n",
           "T", "plain ms", "x T=1", "exact ms", "x T=1", "exact head", "x T=1");
    for (int ti = 0; ti < nT; ti++)
        printf("%-4d %10.2f %8.2f %10.2f %8.2f %12.2f %8.2f\n", Ts[ti],
               med[0][ti], med[0][ti] / base, med[1][ti], med[1][ti] / base,
               head_ex[ti], head_ex[ti] / base);
    printf("one row in two stages: %.2f ms = %.3f of a step; "
           "plain heads %ld in two stages, %ld sent back\n",
           head_two, head_two / base, two1 - two0, back1 - back0);
    free(all);
    free(ms);
    return 0;
}
