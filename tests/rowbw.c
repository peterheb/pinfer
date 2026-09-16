/* Does a q4_1 row's three-stream layout cost bandwidth?
 *
 * A q4_1 row is [nb fp16 scales][nb fp16 mins][cols/2 packed quants], and
 * dot_q4_i8 walks all three at once: per group of four blocks it reads 64
 * bytes of quants, 8 bytes of wd and 8 bytes of wm. So a decode gemv's read
 * is not one ascending stream per core, it is three interleaved ones inside a
 * row_bytes window. tests/streambw showed one linear stream per core reaches
 * the membw plateau at every length; this asks whether the interleave does.
 *
 *     ./tests/rowbw <file> [threads] [cols]
 *
 * Reads the same bytes both ways, with mm_worker's row split, and prints
 * GB/s. "linear" walks each row front to back; "grouped" walks it in the
 * kernel's order. A gap between them is layout cost and is worth a repack;
 * no gap says the layout is free and the deficit is elsewhere.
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
static size_t g_size, g_rowb;
static uint32_t g_nb;
static int g_nth, g_mode;
static _Atomic uint64_t g_acc;

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* thread i takes a contiguous run of rows, as mm_worker does */
static void *worker(void *arg) {
    long id = (long)arg;
    size_t rows = g_size / g_rowb;
    size_t per = (rows + (size_t)g_nth - 1) / (size_t)g_nth;
    size_t r0 = per * (size_t)id, r1 = r0 + per;
    if (r1 > rows) r1 = rows;
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (size_t r = r0; r < r1; r++) {
        const char *row = g_map + r * g_rowb;
        if (g_mode == 0) {                       /* linear: front to back */
            const uint64_t *p = (const uint64_t *)(const void *)row;
            for (size_t i = 0; i + 4 <= g_rowb / 8; i += 4) {
                a0 += p[i]; a1 += p[i + 1]; a2 += p[i + 2]; a3 += p[i + 3];
            }
        } else {                                 /* grouped: dot_q4_i8's order */
            const uint64_t *wd = (const uint64_t *)(const void *)row;
            const uint64_t *wm = wd + g_nb / 4;
            const uint64_t *wq = wd + g_nb / 2;  /* nb*2 + nb*2 bytes of scales */
            for (uint32_t b = 0; b + 4 <= g_nb; b += 4) {
                const uint64_t *q = wq + (size_t)b * 2;   /* 4 blocks = 64 B */
                a0 += q[0]; a1 += q[1]; a2 += q[2]; a3 += q[3];
                a0 += q[4]; a1 += q[5]; a2 += q[6]; a3 += q[7];
                a2 += wd[b / 4];
                a3 += wm[b / 4];
            }
        }
    }
    atomic_fetch_add(&g_acc, a0 + a1 + a2 + a3);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <file> [threads] [cols]\n", argv[0]); return 1; }
    g_nth = argc > 2 ? atoi(argv[2]) : 2;
    uint32_t cols = argc > 3 ? (uint32_t)atoi(argv[3]) : 2560;
    g_nb = cols / 32;
    g_rowb = (size_t)g_nb * 4 + cols / 2;        /* q4_1: 2 fp16 scales + nibbles */
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(argv[1]); return 1; }
    g_size = (size_t)st.st_size;
    g_map = mmap(NULL, g_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (g_map == MAP_FAILED) { perror("mmap"); return 1; }
    madvise((void *)g_map, g_size, MADV_WILLNEED);
    size_t rows = g_size / g_rowb;
    printf("file %.1f MB, %d readers, cols %u, row %zu B, %zu rows\n",
           g_size / 1e6, g_nth, cols, g_rowb, rows);
    printf("%10s %9s\n", "mode", "GB/s");
    for (int rep = 0; rep < 3; rep++)
        for (g_mode = 0; g_mode < 2; g_mode++) {
            pthread_t th[16];
            atomic_store(&g_acc, 0);
            double t0 = now_ms();
            for (long i = 0; i < g_nth; i++) pthread_create(&th[i], NULL, worker, (void *)i);
            for (long i = 0; i < g_nth; i++) pthread_join(th[i], NULL);
            double ms = now_ms() - t0;
            printf("%10s %9.2f\n", g_mode ? "grouped" : "linear",
                   (double)(rows * g_rowb) / ms / 1e6);
        }
    return 0;
}
