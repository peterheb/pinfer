/* What a pool barrier costs on this board, at this thread count.
 *
 * A decode step is a few hundred pn_pool_run calls, so the time one takes
 * with nothing in it is a floor under every token. This times three of them:
 * an empty job (the dispatch and the barrier alone), the same on two
 * workers of the pool (a decode matmul's readers, or the decode width, on a
 * wide pool: the barrier counts only the workers in the job), a
 * pn_parallel_for of 16384 float adds (the smallest work core/pool.c lets
 * onto the pool), and a job with one pn_pool_sync inside it. The last
 * column is how long each worker took to do an equal share of a fixed count
 * of adds, which on a board with fast and slow cores shows the ratio between
 * them.
 *
 *     ./tests/poolbench [threads]
 */
#include "pinfer.h"
#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REPS 2000
#define ADDS (1u << 22)

static void empty_job(void *ud, int idx, int nth) { (void)ud; (void)idx; (void)nth; }

static void sync_job(void *ud, int idx, int nth) { (void)ud; (void)idx; pn_pool_sync(nth); }

static float g_buf[16384];
static void add_range(void *ud, uint32_t i0, uint32_t i1) {
    (void)ud;
    for (uint32_t i = i0; i < i1; i++) g_buf[i] += 1.0f;
}

/* an equal share of adds for every worker, each timing its own */
static double g_ms[256];
static void share_job(void *ud, int idx, int nth) {
    (void)ud;
    double t0 = pn_time_ms();
    volatile float a = 0, b = 0, c = 0, d = 0;
    uint32_t n = ADDS / (uint32_t)nth;
    for (uint32_t i = 0; i < n; i += 4) { a += 1.0f; b += 1.0f; c += 1.0f; d += 1.0f; }
    g_ms[idx] = pn_time_ms() - t0;
}

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : pn_nthreads();
    pn_pool_start(n);
    printf("threads %d, spin %.2f ms, %d reps each\n", n, pn_k_spin_ms(), REPS);

    for (int pass = 0; pass < 3; pass++) {
        double t0 = pn_time_ms();
        for (int r = 0; r < REPS; r++) pn_pool_run(empty_job, NULL);
        double e = (pn_time_ms() - t0) * 1e3 / REPS;
        t0 = pn_time_ms();
        for (int r = 0; r < REPS; r++) pn_pool_run_n(empty_job, NULL, 2);
        double e2 = (pn_time_ms() - t0) * 1e3 / REPS;
        t0 = pn_time_ms();
        for (int r = 0; r < REPS; r++) pn_parallel_for(16384, 16384, add_range, NULL);
        double p = (pn_time_ms() - t0) * 1e3 / REPS;
        t0 = pn_time_ms();
        for (int r = 0; r < REPS; r++) pn_pool_run(sync_job, NULL);
        double s = (pn_time_ms() - t0) * 1e3 / REPS;
        printf("empty run %7.2f us   on 2 of %d %7.2f us   parallel_for(16384 adds) %7.2f us   run+sync %7.2f us\n",
               e, n, e2, p, s);
    }
    pn_pool_run(share_job, NULL);
    pn_pool_run(share_job, NULL);
    printf("equal shares of %u adds, ms per worker:", ADDS);
    for (int i = 0; i < n; i++) printf(" %.2f", g_ms[i]);
    printf("\n");
    pn_pool_stop();
    return 0;
}
