/* Does a decode matmul's per-core stream reach the streaming ceiling at the
 * sizes a given model actually uses?
 *
 * A decode step runs pn_k_gemv_threads (2 of 4 on a Pi 5) readers over one
 * matrix at a time, splitting it by rows. So for a 16.38 MB w_gate each core
 * walks 8.19 MB, the pool barriers, and the next matmul starts both cores on
 * a fresh pair of runs. CLIMB.md q12 measured 1.31 MB and 3.93 MB streams
 * topping out at 10.2 GB/s against 13.4 for a 270 MB one, so 8.19 MB may or
 * may not be on the flat part of that curve - nobody has taken a point there.
 *
 *     ./tests/streambw <file> [threads]
 *
 * prints GB/s against per-core run length. If the curve is still climbing at
 * a model's real size, fusing adjacent matrices that share an activation into
 * one longer dispatch is worth writing; if it is flat, it is not.
 *
 * On a Pi 5 at two readers it is flat, 12.7-13.3 GB/s from 0.41 MB to 262 MB
 * — which is what rejected that fusion for spark-4b (CLIMB.md s1) without
 * spending a bench batch on it. **Run it twice.** The first pass there showed
 * a 4% knee at 8.19 MB that the second pass did not reproduce, and believing
 * one pass would have sent the climb down a dead end.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <stdatomic.h>

static const char *g_map;
static size_t g_size, g_run;      /* bytes one core reads before the barrier */
static int g_nth;
static _Atomic uint64_t g_acc;

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* Thread i reads run i of each group of g_nth runs, i.e. exactly the row
 * split mm_worker makes, group after group, in file order. */
static void *worker(void *arg) {
    long id = (long)arg;
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    size_t group = g_run * (size_t)g_nth;
    for (size_t base = 0; base + group <= g_size; base += group) {
        const uint64_t *p = (const uint64_t *)(const void *)
                            (g_map + base + g_run * (size_t)id);
        size_t n = g_run / 8, i = 0;
        for (; i + 8 <= n; i += 8) {
            a0 += p[i];     a1 += p[i + 1]; a2 += p[i + 2]; a3 += p[i + 3];
            a0 += p[i + 4]; a1 += p[i + 5]; a2 += p[i + 6]; a3 += p[i + 7];
        }
        for (; i < n; i++) a0 += p[i];
    }
    atomic_fetch_add(&g_acc, a0 + a1 + a2 + a3);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <file> [threads]\n", argv[0]); return 1; }
    g_nth = argc > 2 ? atoi(argv[2]) : 2;
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(argv[1]); return 1; }
    g_size = (size_t)st.st_size;
    g_map = mmap(NULL, g_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (g_map == MAP_FAILED) { perror("mmap"); return 1; }
    madvise((void *)g_map, g_size, MADV_WILLNEED);

    /* per-core run lengths around the sizes spark-4b uses: wk/wv 1.64 MB,
     * wq/wo 6.55 MB, w_gate/w_up/w_down 16.38 MB, lm_head 356.5 MB, each
     * divided by the reader count */
    static const double mb[] = { 0.41, 0.82, 1.64, 3.28, 4.10, 6.55, 8.19,
                                 13.1, 16.38, 32.77, 65.5, 131.0, 262.1 };
    printf("file %.1f MB, %d readers, run = per-core bytes between barriers\n",
           g_size / 1e6, g_nth);
    printf("%10s %10s %9s\n", "run MB", "group MB", "GB/s");
    for (size_t k = 0; k < sizeof mb / sizeof *mb; k++) {
        g_run = (size_t)(mb[k] * 1e6) & ~(size_t)63;
        if (g_run * (size_t)g_nth > g_size) break;
        double best = 0;
        for (int rep = 0; rep < 3; rep++) {
            pthread_t th[16];
            atomic_store(&g_acc, 0);
            double t0 = now_ms();
            for (long i = 0; i < g_nth; i++) pthread_create(&th[i], NULL, worker, (void *)i);
            for (long i = 0; i < g_nth; i++) pthread_join(th[i], NULL);
            double ms = now_ms() - t0;
            size_t group = g_run * (size_t)g_nth;
            double read = (double)(g_size / group) * (double)group;
            double gbs = read / ms / 1e6;
            if (gbs > best) best = gbs;
        }
        printf("%10.2f %10.2f %9.2f\n", g_run / 1e6, g_run * (double)g_nth / 1e6, best);
    }
    return 0;
}
