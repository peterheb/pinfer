/* Where the q4_1 grouped traversal loses bandwidth, and what it tracks.
 *
 * tests/rowbw showed that `dot_q4_i8`'s grouped order reads a real .pnf at the
 * membw plateau at cols 2560 and 10240, and 4-12% under it at cols 4096 and
 * 5120. This probe is the anatomy of that hole. It reads the same file the
 * same way rowbw does, but every quantity the hole could track is a separate
 * knob, so one can be moved without the others:
 *
 *   - the row stride            `pitch=`   (default: the natural row bytes)
 *   - the three stream offsets  `perm=`    (which of d / m / q sits where)
 *   - how many streams are in flight at once  `mode=`
 *   - the reader count          `th=`
 *
 *     ./tests/rowhole <file> [key=value ...]
 *
 *     th=2 cols=4096 pitch=0 perm=dmq mode=grp reps=5 warm=1
 *     sweep=cols:1024:12288:128        cols sweep, grouped and linear
 *     sweep=pitch:2560:3072:16         pitch sweep at the fixed cols
 *     sweep=perm                       all six stream orders
 *     sweep=mode                       one, two and three streams in flight
 *     sweep=th                         one to four readers
 *     set=mem                          and the core's event counters in the
 *                                      cols sweep (tests/pmu.h), per 64 B read
 *
 * Modes (bytes counted are the bytes actually read):
 *   lin  whole row front to back            - the repacked/interleaved layout
 *   grp  the kernel's order, 3 streams      - what dot_q4_i8 does
 *   q    the quant stream alone             - 1 stream
 *   qd   quants + d                         - 2 streams
 *   qm   quants + m                         - 2 streams
 *   dm   d + m alone                        - 2 short streams
 *   seq  d, then m, then q, per row         - 3 streams, never simultaneous
 *   pre  touch d and m one load per line, then grp  - what the kernel does now
 *   prf  the same with __builtin_prefetch
 *   chk  pre in chunks of `chunk=` groups   - the control that says it is not
 *                                             the working set
 *
 * Every figure is a median of `reps` timed passes over the whole file.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <stdatomic.h>

#include "pmu.h"

enum { M_LIN, M_GRP, M_Q, M_QD, M_QM, M_DM, M_SEQ, M_PRE, M_CHK, M_PRF, M_N };
static const char *m_name[M_N] = { "lin", "grp", "q", "qd", "qm", "dm", "seq", "pre", "chk", "prf" };

static const char *g_map;
static size_t g_size;
static size_t g_pitch;                 /* row stride in bytes */
static size_t g_rowb;                  /* bytes of content in a row */
static size_t g_od, g_om, g_oq;        /* stream offsets within the row */
static uint32_t g_nb, g_ngrp;
static int g_nth, g_mode;
static uint32_t g_chunk = 16;
static size_t g_rows, g_bytes;         /* bytes actually read in one pass */
static _Atomic uint64_t g_acc;
static pmu_ev g_ev[PMU_MAX];
static int g_nev;
static _Atomic uint64_t g_cnt[PMU_MAX];   /* summed over readers and reps */

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* thread i takes a contiguous run of rows, as mm_worker does */
static void *worker(void *arg) {
    long id = (long)arg;
    size_t per = (g_rows + (size_t)g_nth - 1) / (size_t)g_nth;
    size_t r0 = per * (size_t)id, r1 = r0 + per;
    if (r1 > g_rows) r1 = g_rows;
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    pmu_group pg = { .n = 0 };
    if (g_nev && pmu_open(&pg, g_ev, g_nev) == 0) pmu_start(&pg);
    for (size_t r = r0; r < r1; r++) {
        const char *row = g_map + r * g_pitch;
        const uint64_t *wd = (const uint64_t *)(const void *)(row + g_od);
        const uint64_t *wm = (const uint64_t *)(const void *)(row + g_om);
        const uint64_t *wq = (const uint64_t *)(const void *)(row + g_oq);
        switch (g_mode) {
        case M_LIN: {
            const uint64_t *p = (const uint64_t *)(const void *)row;
            for (size_t i = 0; i + 4 <= g_rowb / 8; i += 4) {
                a0 += p[i]; a1 += p[i + 1]; a2 += p[i + 2]; a3 += p[i + 3];
            }
            break;
        }
        case M_GRP:
            for (uint32_t g = 0; g < g_ngrp; g++) {
                const uint64_t *q = wq + (size_t)g * 8;    /* 4 blocks = 64 B */
                a0 += q[0]; a1 += q[1]; a2 += q[2]; a3 += q[3];
                a0 += q[4]; a1 += q[5]; a2 += q[6]; a3 += q[7];
                a2 += wd[g];
                a3 += wm[g];
            }
            break;
        case M_Q:
            for (uint32_t g = 0; g < g_ngrp; g++) {
                const uint64_t *q = wq + (size_t)g * 8;
                a0 += q[0]; a1 += q[1]; a2 += q[2]; a3 += q[3];
                a0 += q[4]; a1 += q[5]; a2 += q[6]; a3 += q[7];
            }
            break;
        case M_QD:
            for (uint32_t g = 0; g < g_ngrp; g++) {
                const uint64_t *q = wq + (size_t)g * 8;
                a0 += q[0]; a1 += q[1]; a2 += q[2]; a3 += q[3];
                a0 += q[4]; a1 += q[5]; a2 += q[6]; a3 += q[7];
                a2 += wd[g];
            }
            break;
        case M_QM:
            for (uint32_t g = 0; g < g_ngrp; g++) {
                const uint64_t *q = wq + (size_t)g * 8;
                a0 += q[0]; a1 += q[1]; a2 += q[2]; a3 += q[3];
                a0 += q[4]; a1 += q[5]; a2 += q[6]; a3 += q[7];
                a3 += wm[g];
            }
            break;
        case M_DM:
            for (uint32_t g = 0; g < g_ngrp; g++) { a2 += wd[g]; a3 += wm[g]; }
            break;
        case M_SEQ:
            for (uint32_t g = 0; g < g_ngrp; g++) a2 += wd[g];
            for (uint32_t g = 0; g < g_ngrp; g++) a3 += wm[g];
            for (uint32_t g = 0; g < g_ngrp; g++) {
                const uint64_t *q = wq + (size_t)g * 8;
                a0 += q[0]; a1 += q[1]; a2 += q[2]; a3 += q[3];
                a0 += q[4]; a1 += q[5]; a2 += q[6]; a3 += q[7];
            }
            break;
        case M_PRE:
            /* the candidate: pull the row's two scale runs into L1 first, one
             * load per 64-byte line, then run the kernel's group loop with
             * them warm. Same order, same bytes, one stream at a time. */
            for (size_t o = 0; o < (size_t)g_ngrp * 8; o += 64) a2 += wd[o / 8];
            for (size_t o = 0; o < (size_t)g_ngrp * 8; o += 64) a3 += wm[o / 8];
            for (uint32_t g = 0; g < g_ngrp; g++) {
                const uint64_t *q = wq + (size_t)g * 8;
                a0 += q[0]; a1 += q[1]; a2 += q[2]; a3 += q[3];
                a0 += q[4]; a1 += q[5]; a2 += q[6]; a3 += q[7];
                a2 += wd[g];
                a3 += wm[g];
            }
            break;
        case M_CHK:
            /* the same in chunks of g_chunk groups, so the warm run is always
             * L1-sized however wide the row is */
            for (uint32_t c = 0; c < g_ngrp; c += g_chunk) {
                uint32_t ce = c + g_chunk < g_ngrp ? c + g_chunk : g_ngrp;
                for (uint32_t g = c; g < ce; g += 8) a2 += wd[g];
                for (uint32_t g = c; g < ce; g += 8) a3 += wm[g];
                for (uint32_t g = c; g < ce; g++) {
                    const uint64_t *q = wq + (size_t)g * 8;
                    a0 += q[0]; a1 += q[1]; a2 += q[2]; a3 += q[3];
                    a0 += q[4]; a1 += q[5]; a2 += q[6]; a3 += q[7];
                    a2 += wd[g];
                    a3 += wm[g];
                }
            }
            break;
        case M_PRF:
            /* the same as pre, but with PRFM instead of a demand load - the
             * hint the A76 has ignored everywhere else in this file */
            for (size_t o = 0; o < (size_t)g_ngrp * 8; o += 64) __builtin_prefetch((const char *)wd + o);
            for (size_t o = 0; o < (size_t)g_ngrp * 8; o += 64) __builtin_prefetch((const char *)wm + o);
            for (uint32_t g = 0; g < g_ngrp; g++) {
                const uint64_t *q = wq + (size_t)g * 8;
                a0 += q[0]; a1 += q[1]; a2 += q[2]; a3 += q[3];
                a0 += q[4]; a1 += q[5]; a2 += q[6]; a3 += q[7];
                a2 += wd[g];
                a3 += wm[g];
            }
            break;
        default: break;
        }
    }
    atomic_fetch_add(&g_acc, a0 + a1 + a2 + a3);
    if (pg.n) {
        uint64_t c[PMU_MAX] = {0};
        pmu_stop(&pg, c);
        for (int e = 0; e < g_nev; e++) atomic_fetch_add(&g_cnt[e], c[e]);
        pmu_close(&pg);
    }
    return NULL;
}

/* bytes one pass reads, for the mode */
static size_t mode_bytes(int mode) {
    size_t qb = (size_t)g_ngrp * 64, db = (size_t)g_ngrp * 8;
    switch (mode) {
    case M_LIN: return g_rowb / 32 * 32;
    case M_GRP: case M_SEQ: case M_PRE: case M_CHK: case M_PRF: return qb + 2 * db;
    case M_Q:   return qb;
    case M_QD:  case M_QM: return qb + db;
    case M_DM:  return 2 * db;
    default:    return 0;
    }
}

static double run(int mode, int reps) {
    double v[64];
    if (reps > 64) reps = 64;
    g_mode = mode;
    g_bytes = mode_bytes(mode) * g_rows;
    for (int e = 0; e < g_nev; e++) atomic_store(&g_cnt[e], 0);
    for (int i = 0; i < reps; i++) {
        pthread_t th[16];
        atomic_store(&g_acc, 0);
        double t0 = now_ms();
        for (long t = 0; t < g_nth; t++) pthread_create(&th[t], NULL, worker, (void *)t);
        for (long t = 0; t < g_nth; t++) pthread_join(th[t], NULL);
        v[i] = (double)g_bytes / (now_ms() - t0) / 1e6;
    }
    qsort(v, (size_t)reps, sizeof v[0], cmpd);
    return v[reps / 2];
}

/* the last run()'s counters, per 64 bytes read */
static void print_counts(const char *mode, int reps) {
    printf("    %-4s", mode);
    for (int e = 0; e < g_nev; e++)
        printf(" %s %.3f", g_ev[e].name,
               (double)atomic_load(&g_cnt[e]) / reps / ((double)g_bytes / 64));
    printf("\n");
}

/* geometry for a q4_1 row of `cols` columns, with an optional stride and a
 * permutation of the three streams. perm is a 3-character word over {d,m,q}
 * giving the order the streams sit in the row. */
static void geometry(uint32_t cols, size_t pitch, const char *perm) {
    g_nb = cols / 32;
    g_ngrp = g_nb / 4;
    g_rowb = (size_t)g_nb * 4 + cols / 2;
    g_pitch = pitch ? pitch : g_rowb;
    size_t off = 0;
    for (int i = 0; i < 3; i++) {
        size_t sz = perm[i] == 'q' ? (size_t)cols / 2 : (size_t)g_nb * 2;
        if (perm[i] == 'd') g_od = off;
        else if (perm[i] == 'm') g_om = off;
        else g_oq = off;
        off += sz;
    }
    g_rows = g_size / g_pitch;
}

static long kv(int argc, char **argv, const char *key, long dflt) {
    size_t n = strlen(key);
    for (int i = 2; i < argc; i++)
        if (!strncmp(argv[i], key, n) && argv[i][n] == '=') return atol(argv[i] + n + 1);
    return dflt;
}
static const char *kvs(int argc, char **argv, const char *key, const char *dflt) {
    size_t n = strlen(key);
    for (int i = 2; i < argc; i++)
        if (!strncmp(argv[i], key, n) && argv[i][n] == '=') return argv[i] + n + 1;
    return dflt;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <file> [key=value ...]\n", argv[0]); return 1; }
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(argv[1]); return 1; }
    g_size = (size_t)st.st_size;
    g_map = mmap(NULL, g_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (g_map == MAP_FAILED) { perror("mmap"); return 1; }
    madvise((void *)g_map, g_size, MADV_WILLNEED);

    g_nth       = (int)kv(argc, argv, "th", 2);
    uint32_t cols = (uint32_t)kv(argc, argv, "cols", 4096);
    size_t pitch  = (size_t)kv(argc, argv, "pitch", 0);
    int reps      = (int)kv(argc, argv, "reps", 5);
    int warm      = (int)kv(argc, argv, "warm", 1);
    g_chunk       = (uint32_t)kv(argc, argv, "chunk", 16);
    const char *perm  = kvs(argc, argv, "perm", "dmq");
    const char *mname = kvs(argc, argv, "mode", "grp");
    const char *sweep = kvs(argc, argv, "sweep", NULL);
    const char *set   = kvs(argc, argv, "set", NULL);
    if (set && !(g_nev = pmu_pick(set, g_ev))) { fprintf(stderr, "no event set %s\n", set); return 1; }

    int mode = M_GRP;
    for (int i = 0; i < M_N; i++) if (!strcmp(mname, m_name[i])) mode = i;

    geometry(cols, pitch, perm);
    if (warm) { geometry(cols, pitch, perm); run(M_LIN, 1); run(M_LIN, 1); }

    printf("file %.1f MB, %d readers, %d reps, median GB/s\n",
           g_size / 1e6, g_nth, reps);

    if (!sweep) {
        geometry(cols, pitch, perm);
        printf("cols %u  row %zu B  pitch %zu B  perm %s  off d=%zu m=%zu q=%zu\n",
               cols, g_rowb, g_pitch, perm, g_od, g_om, g_oq);
        printf("%6s %9.2f\n", m_name[mode], run(mode, reps));
    } else if (!strncmp(sweep, "cols", 4)) {
        long lo = 1024, hi = 12288, step = 128;
        if (sscanf(sweep, "cols:%ld:%ld:%ld", &lo, &hi, &step) < 3)
            sscanf(sweep, "cols:%ld:%ld", &lo, &hi);
        printf("%6s %8s %9s %9s %9s %9s %9s\n",
               "cols", "rowB", "linear", "grouped", "g/l", "pre", "p/l");
        for (long c = lo; c <= hi; c += step) {
            geometry((uint32_t)c, pitch, perm);
            double l = run(M_LIN, reps);
            if (g_nev) print_counts("lin", reps);
            double g = run(M_GRP, reps);
            if (g_nev) print_counts("grp", reps);
            double p = run(M_PRE, reps);
            if (g_nev) print_counts("pre", reps);
            printf("%6ld %8zu %9.2f %9.2f %9.3f %9.2f %9.3f%s\n",
                   c, g_rowb, l, g, g / l, p, p / l, g / l < 0.97 ? "  <<" : "");
            fflush(stdout);
        }
    } else if (!strncmp(sweep, "pitch", 5)) {
        long lo = (long)g_rowb, hi = (long)g_rowb + 512, step = 16;
        if (sscanf(sweep, "pitch:%ld:%ld:%ld", &lo, &hi, &step) < 3)
            sscanf(sweep, "pitch:%ld:%ld", &lo, &hi);
        printf("cols %u  row %zu B\n", cols, g_rowb);
        printf("%8s %8s %9s %9s %9s\n", "pitch", "pad", "linear", "grouped", "g/l");
        for (long p = lo; p <= hi; p += step) {
            geometry(cols, (size_t)p, perm);
            double l = run(M_LIN, reps), g = run(M_GRP, reps);
            printf("%8ld %8ld %9.2f %9.2f %9.3f%s\n",
                   p, p - (long)g_rowb, l, g, g / l, g / l < 0.97 ? "  <<" : "");
            fflush(stdout);
        }
    } else if (!strcmp(sweep, "perm")) {
        static const char *ps[6] = { "dmq", "dqm", "mdq", "mqd", "qdm", "qmd" };
        printf("cols %u  row %zu B  pitch %zu B\n", cols, g_rowb, g_pitch);
        printf("%6s %6s %6s %6s %9s %9s %9s\n",
               "perm", "off d", "off m", "off q", "linear", "grouped", "g/l");
        for (int i = 0; i < 6; i++) {
            geometry(cols, pitch, ps[i]);
            double l = run(M_LIN, reps), g = run(M_GRP, reps);
            printf("%6s %6zu %6zu %6zu %9.2f %9.2f %9.3f%s\n",
                   ps[i], g_od, g_om, g_oq, l, g, g / l, g / l < 0.97 ? "  <<" : "");
            fflush(stdout);
        }
    } else if (!strcmp(sweep, "mode")) {
        geometry(cols, pitch, perm);
        printf("cols %u  row %zu B  pitch %zu B  perm %s\n", cols, g_rowb, g_pitch, perm);
        printf("%6s %9s %12s\n", "mode", "GB/s", "MB/pass");
        for (int i = 0; i < M_N; i++)
            printf("%6s %9.2f %12.1f\n", m_name[i], run(i, reps),
                   mode_bytes(i) * g_rows / 1e6);
    } else if (!strcmp(sweep, "th")) {
        printf("cols %u  row %zu B  pitch %zu B  perm %s\n", cols, g_rowb, g_pitch, perm);
        printf("%6s %9s %9s %9s\n", "th", "linear", "grouped", "g/l");
        for (int t = 1; t <= 4; t++) {
            g_nth = t;
            geometry(cols, pitch, perm);
            double l = run(M_LIN, reps), g = run(M_GRP, reps);
            printf("%6d %9.2f %9.2f %9.3f%s\n", t, l, g, g / l, g / l < 0.97 ? "  <<" : "");
            fflush(stdout);
        }
    } else {
        fprintf(stderr, "unknown sweep %s\n", sweep);
        return 1;
    }
    return 0;
}
