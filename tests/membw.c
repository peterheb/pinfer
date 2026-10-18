/* What does this board's memory actually sustain?
 *
 * Every claim about whether a narrower weight format will make generation
 * faster rests on decode being bandwidth bound and on what the ceiling is. A
 * thread sweep of the model says the shape of the answer but not the number,
 * because the model also does arithmetic. This streams the same file with no
 * arithmetic at all:
 *
 *     ./tests/membw <model.pnf> [threads]
 *
 * It is the denominator for every "tokens per second at N bytes per token"
 * calculation in the README.
 */
#include "pnf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <errno.h>
#include <time.h>
#include <stdatomic.h>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#endif

static const char *g_map;
static size_t g_size, g_chunk;
static _Atomic uint64_t g_acc;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void *worker(void *arg) {
    long id = (long)arg;
    size_t lo = (size_t)id * g_chunk, hi = lo + g_chunk;
    if (hi > g_size) hi = g_size;
    if (lo >= hi) return NULL;
    /* 64 bytes an iteration over four independent accumulators. A single
     * chain of dependent adds is issue-limited long before it is
     * bandwidth-limited, which makes the wall look lower than it is. */
    const uint64_t *p = (const uint64_t *)(const void *)(g_map + lo);
    size_t n = (hi - lo) / 8;
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        a0 += p[i];     a1 += p[i + 1]; a2 += p[i + 2]; a3 += p[i + 3];
        a0 += p[i + 4]; a1 += p[i + 5]; a2 += p[i + 6]; a3 += p[i + 7];
    }
    for (; i < n; i++) a0 += p[i];
    atomic_fetch_add(&g_acc, a0 + a1 + a2 + a3);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <file> [threads]\n", argv[0]); return 1; }
#ifdef _WIN32
    /* No mmap: the file is read into memory, which measures the same DRAM. */
    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "open: %s\n", strerror(errno)); return 1; }
    fseek(f, 0, SEEK_END);
    g_size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc(g_size);
    if (!buf || fread(buf, 1, g_size, f) != g_size) { fprintf(stderr, "read failed\n"); return 1; }
    fclose(f);
    g_map = buf;
#else
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { fprintf(stderr, "open: %s\n", strerror(errno)); return 1; }
    struct stat st;
    if (fstat(fd, &st) < 0) return 1;
    g_size = (size_t)st.st_size;
    g_map = mmap(NULL, g_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (g_map == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); return 1; }
    /* warm it, so this measures DRAM and not the card */
    { volatile uint64_t a = 0;
      for (size_t i = 0; i < g_size; i += 4096) a += (unsigned char)g_map[i];
      (void)a; }
#endif

    int maxthreads = argc > 2 ? atoi(argv[2]) : 4;
    if (maxthreads > 64) maxthreads = 64;
    printf("%-8s %10s %12s\n", "threads", "GB/s", "16B reads/s");
    pthread_t th[64];
    for (int n = 1; n <= maxthreads; n++) {
        g_chunk = (g_size + (size_t)n - 1) / (size_t)n;
        /* three passes, take the best: the first can still be paying for
         * page-cache misses and the governor ramping up */
        double best = 0;
        for (int rep = 0; rep < 3; rep++) {
            atomic_store(&g_acc, 0);
            double t0 = now_ms();
            for (long i = 1; i < n; i++) pthread_create(&th[i], NULL, worker, (void *)i);
            worker((void *)0);
            for (long i = 1; i < n; i++) pthread_join(th[i], NULL);
            double ms = now_ms() - t0;
            double gbs = (g_size / 1e9) / (ms / 1e3);
            if (gbs > best) best = gbs;
        }
        printf("%-8d %10.2f %12.1f\n", n, best, best * 1e9 / 16.0);
    }
    return 0;
}
