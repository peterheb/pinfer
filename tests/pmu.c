/* The kernel under the core's own counters.
 *
 * gemvbench says how long pn_k_gemm_i8 takes; this says what the core did
 * meanwhile: cycles, instructions, and the refills of each level of cache and
 * TLB (tests/pmu.h has the events and where their numbers come from). It runs
 * the same call gemvbench does, with mm_worker's row split, each reader
 * pinned to its own core and counting only itself, and prints each event per
 * 64 bytes of weights read (decode, T = 1) or per 1024 MACs (prefill).
 *
 *     ./tests/pmu <model.pnf> [key=value ...]
 *
 *     th=1 T=1 reps=5 set=mem cpu=0 pad=64
 *     type=q4_k cols=8192 rows=0   only the file's matrices of that shape
 *     syn=q4_k cols=8192           one synthetic matrix of that type and width
 *     sweep=cols:1024:12288:256    ... at every width in the range
 *     mb=64                        a synthetic decode matrix's size
 *     gmac=1                       a synthetic prefill matrix's MACs per pass
 *     kslice=2048 tsub=32          the same work in another loop order: equal
 *                                  slices of at most kslice weights, or
 *                                  groups of tsub columns (kslice: q4_k, q6_k)
 *
 * `set` names an event group of this core (mem, wr on the A72; mem, more, rd
 * on the A76) or lists raw event numbers, `set=0x11,0x03,0x17`. A synthetic
 * matrix is the file's own bytes read at the given row width, which is the
 * access pattern of that shape but not real weights: tests/rowhole's method,
 * and like it good for time and counts and nothing else. Board-only; on a
 * CPU without a table it counts cycles and instructions.
 */
#define _GNU_SOURCE
#include "pinfer.h"
#include "kernels.h"
#include "pmu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sched.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>

typedef struct {
    const char *w;
    size_t   rb;
    uint32_t type, rows, cols;
    pn_act8  a;
} mat;

static mat g_m[512];
static int g_n, g_nth, g_reps, g_cpu0, g_nev;
static uint32_t g_T = 1, g_pad = 64, g_kslice, g_tsub;
static pmu_ev g_ev[PMU_MAX];
static uint64_t g_cnt[16][PMU_MAX];
static int g_ok[16];
static size_t g_scr_stride;
static void *g_scr;
static float *g_out;
static pthread_barrier_t g_bar;

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static uint32_t blk(uint32_t type) {
    return type == PN_Q4_K || type == PN_Q6_K ? PN_QK_K : PN_QK;
}

/* one reader: pinned, its own counters, one warm pass then g_reps counted */
static void *worker(void *arg) {
    long id = (long)arg;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET((int)(g_cpu0 + id), &cs);
    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    pmu_group pg;
    int have = pmu_open(&pg, g_ev, g_nev) == 0;
    void *scratch = (char *)g_scr + (size_t)id * g_scr_stride;
    memset(g_cnt[id], 0, sizeof g_cnt[id]);
    g_ok[id] = have;
    for (int r = 0; r <= g_reps; r++) {
        pthread_barrier_wait(&g_bar);
        if (have) pmu_start(&pg);
        for (int i = 0; i < g_n; i++) {
            const mat *m = &g_m[i];
            uint32_t per = (m->rows + (uint32_t)g_nth - 1) / (uint32_t)g_nth;
            per = (per + 3u) & ~3u;
            uint32_t r0 = per * (uint32_t)id, r1 = r0 + per;
            if (r1 > m->rows) r1 = m->rows;
            if (r0 >= r1) goto next;
            /* kslice: the row in equal slices of at most kslice weights, whole
             * super-blocks, as backend/neon's PN_KSLICE cuts them, each slice
             * over all of this reader's rows before the next (a slice of a
             * q4_k/q6_k row is a row of that width at the full row's stride);
             * tsub: the chunk's columns in groups of tsub, each group over
             * all the rows. Both only reorder the work, and each call writes
             * `out` afresh, to price a loop order without writing it. */
            uint32_t ks = m->cols;
            if (g_kslice && g_kslice < m->cols && blk(m->type) == PN_QK_K) {
                uint32_t nsl = (m->cols + g_kslice - 1) / g_kslice;
                ks = ((m->cols + nsl - 1) / nsl + PN_QK_K - 1) / PN_QK_K * PN_QK_K;
            }
            uint32_t ts = g_tsub && g_tsub < g_T ? g_tsub : g_T;
            for (uint32_t k0 = 0; k0 < m->cols; k0 += ks)
                for (uint32_t t0 = 0; t0 < g_T; t0 += ts) {
                    uint32_t kc = m->cols - k0 < ks ? m->cols - k0 : ks;
                    pn_act8 a = m->a;
                    a.q += (size_t)t0 * a.q_stride + k0;
                    a.d += (size_t)t0 * a.b_stride + k0 / PN_QK;
                    a.s += (size_t)t0 * a.b_stride + k0 / PN_QK;
                    a.T = t0 + ts <= g_T ? ts : g_T - t0;
                    pn_k_gemm_i8(g_out + (size_t)t0 * m->rows, m->rows, r0, r1,
                                 m->w + pn_row_bytes(m->type, k0), m->rb, m->type,
                                 kc, &a, scratch);
                }
        next:
            if (g_n > 1) pthread_barrier_wait(&g_bar);
        }
        if (have) {
            uint64_t c[PMU_MAX] = {0};
            if (!pmu_stop(&pg, c)) g_ok[id] = 0;
            if (r > 0) for (int e = 0; e < g_nev; e++) g_cnt[id][e] += c[e];
        }
        pthread_barrier_wait(&g_bar);
    }
    pmu_close(&pg);
    return NULL;
}

/* int8 activations for T columns, packed as pn_matmul packs them; one set
 * per width and layout, shared by every matrix that reads it, as the
 * engine's are. Never freed: the process is short. */
static pn_act8 acts(uint32_t cols, uint32_t type) {
    static struct { uint32_t cols; int deint; pn_act8 a; } have[64];
    static int nhave;
    int deint = pn_k_act_deinterleave(type, g_T);
    for (int i = 0; i < nhave; i++)
        if (have[i].cols == cols && have[i].deint == deint) return have[i].a;
    uint32_t bs = cols / PN_QK + 1, qs = cols + g_pad;
    float *x = pn_alloc((size_t)cols * sizeof(float));
    int8_t *xq = pn_alloc((size_t)g_T * qs);
    float *xd = pn_alloc((size_t)g_T * bs * sizeof(float));
    float *xs = pn_alloc((size_t)g_T * bs * sizeof(float));
    for (uint32_t t = 0; t < g_T; t++) {
        for (uint32_t k = 0; k < cols; k++)
            x[k] = (float)(((k + 7 * t) * 37 % 211) - 105) / 128.0f;
        pn_k_quantize_row_i8(x, xq + (size_t)t * qs, xd + (size_t)t * bs,
                             xs + (size_t)t * bs, cols, deint);
    }
    free(x);
    pn_act8 a = { xq, xd, xs, qs, bs, g_T };
    if (nhave < 64) have[nhave++] = (typeof(have[0])){ cols, deint, a };
    return a;
}

/* g_reps timed passes over g_m[]; prints one line */
static void run(const char *label) {
    uint32_t maxrows = 0, maxcols = 0;
    double bytes = 0, macs = 0;
    for (int i = 0; i < g_n; i++) {
        if (g_m[i].rows > maxrows) maxrows = g_m[i].rows;
        if (g_m[i].cols > maxcols) maxcols = g_m[i].cols;
        bytes += (double)g_m[i].rows * g_m[i].rb;
        macs  += (double)g_m[i].rows * g_m[i].cols * g_T;
    }
    g_out = pn_alloc((size_t)g_T * maxrows * sizeof(float));
    g_scr_stride = (pn_k_scratch_bytes(maxcols) + 63) & ~(size_t)63;
    g_scr = pn_alloc(g_scr_stride * (size_t)g_nth);
    pthread_barrier_init(&g_bar, NULL, (unsigned)g_nth + 1);

    pthread_t th[16];
    for (long i = 0; i < g_nth; i++) pthread_create(&th[i], NULL, worker, (void *)i);
    double v[64];
    for (int r = 0; r <= g_reps; r++) {
        pthread_barrier_wait(&g_bar);
        double t0 = now_ms();
        for (int i = 0; i < g_n; i++) if (g_n > 1) pthread_barrier_wait(&g_bar);
        pthread_barrier_wait(&g_bar);
        if (r > 0) v[r - 1] = now_ms() - t0;
    }
    for (long i = 0; i < g_nth; i++) pthread_join(th[i], NULL);
    pthread_barrier_destroy(&g_bar);
    qsort(v, (size_t)g_reps, sizeof v[0], cmpd);
    double ms = v[g_reps / 2];

    /* counts summed over readers, per rep, per unit of work */
    double unit = g_T == 1 ? bytes / 64 : macs / 1024;
    int ok = 1;
    for (int i = 0; i < g_nth; i++) ok &= g_ok[i];
    printf("%-14s %8.2f ms %6.2f GB/s %6.2f GMAC/s", label, ms, bytes / ms / 1e6,
           macs / ms / 1e6);
    for (int e = 0; e < g_nev; e++) {
        double c = 0;
        for (int i = 0; i < g_nth; i++) c += (double)g_cnt[i][e];
        printf("  %s %.3f", g_ev[e].name, c / g_reps / unit);
    }
    printf("%s\n", ok ? "" : "  (counters not scheduled: numbers invalid)");
    fflush(stdout);
    free(g_out); free(g_scr);
}

static long kv(int argc, char **argv, const char *key, long dflt) {
    size_t n = strlen(key);
    for (int i = 2; i < argc; i++)
        if (!strncmp(argv[i], key, n) && argv[i][n] == '=') return strtol(argv[i] + n + 1, NULL, 0);
    return dflt;
}
static const char *kvs(int argc, char **argv, const char *key, const char *dflt) {
    size_t n = strlen(key);
    for (int i = 2; i < argc; i++)
        if (!strncmp(argv[i], key, n) && argv[i][n] == '=') return argv[i] + n + 1;
    return dflt;
}

static uint32_t type_of(const char *s) {
    static const struct { const char *n; uint32_t t; } ts[] = {
        {"q8_0", PN_Q8_0}, {"q4_1", PN_Q4_1}, {"q4_0", PN_Q4_0},
        {"q4_k", PN_Q4_K}, {"q6_k", PN_Q6_K} };
    for (size_t i = 0; s && i < sizeof ts / sizeof ts[0]; i++)
        if (!strcmp(s, ts[i].n)) return ts[i].t;
    return 0xffffffffu;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.pnf> [key=value ...]\n", argv[0]); return 1; }
    g_nth  = (int)kv(argc, argv, "th", 1);
    g_T    = (uint32_t)kv(argc, argv, "T", 1);
    g_reps = (int)kv(argc, argv, "reps", 5);
    g_cpu0 = (int)kv(argc, argv, "cpu", 0);
    g_pad  = (uint32_t)kv(argc, argv, "pad", 64);
    g_kslice = (uint32_t)kv(argc, argv, "kslice", 0);
    g_tsub   = (uint32_t)kv(argc, argv, "tsub", 0);
    uint32_t want_cols = (uint32_t)kv(argc, argv, "cols", 0);
    uint32_t want_rows = (uint32_t)kv(argc, argv, "rows", 0);
    double mb   = (double)kv(argc, argv, "mb", 64);
    double gmac = (double)kv(argc, argv, "gmac", 1);
    const char *set = kvs(argc, argv, "set", "mem");
    uint32_t want_type = type_of(kvs(argc, argv, "type", NULL));
    uint32_t syn = type_of(kvs(argc, argv, "syn", NULL));
    const char *sweep = kvs(argc, argv, "sweep", NULL);
    if (g_nth < 1 || g_nth > 16 || g_reps < 1 || g_reps > 64) { fprintf(stderr, "th 1-16, reps 1-64\n"); return 1; }

    g_nev = pmu_pick(set, g_ev);
    if (!g_nev) { fprintf(stderr, "no event set '%s' for core %s\n", set, pmu_core()); return 1; }

    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(argv[1]); return 1; }
    const char *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }
    madvise((void *)map, (size_t)st.st_size, MADV_WILLNEED);
    const pn_header *h = (const pn_header *)map;
    if (h->magic != PN_MAGIC) { fprintf(stderr, "not a .pnf\n"); return 1; }
    const pn_tensor_desc *d = (const pn_tensor_desc *)(map + h->tensors_off);

    if (g_kslice % PN_QK_K) { fprintf(stderr, "kslice is whole super-blocks\n"); return 1; }
    printf("%s: core %s, set %s, %d readers from cpu %d, T %u, kslice %u, tsub %u, "
           "%d reps; events per %s\n", argv[1], pmu_core(), set, g_nth, g_cpu0, g_T,
           g_kslice, g_tsub, g_reps,
           g_T == 1 ? "64 B of weights" : "1024 MACs");

    if (syn != 0xffffffffu) {
        /* one matrix of the file's bytes at each width */
        size_t avail = (size_t)st.st_size - h->data_off;
        long lo = want_cols ? want_cols : 4096, hi = lo, step = 1;
        if (sweep && sscanf(sweep, "cols:%ld:%ld:%ld", &lo, &hi, &step) < 2) {
            fprintf(stderr, "sweep=cols:lo:hi[:step]\n"); return 1;
        }
        for (long c = lo; c <= hi; c += step) {
            uint32_t cols = (uint32_t)c / blk(syn) * blk(syn);
            size_t rb = pn_row_bytes(syn, cols);
            double rows = g_T == 1 ? mb * 1e6 / (double)rb : gmac * 1e9 / ((double)g_T * cols);
            if (want_rows) rows = want_rows;
            if (rows * (double)rb > (double)avail) rows = (double)(avail / rb);
            mat *m = &g_m[g_n++];
            m->w = map + h->data_off;
            m->rb = rb; m->type = syn; m->cols = cols;
            m->rows = (uint32_t)rows & ~3u;
            m->a = acts(cols, syn);
            char label[32];
            snprintf(label, sizeof label, "%u/%zuB", cols, rb);
            run(label);
            g_n = 0;
        }
        return 0;
    }

    /* the file's own matrices, filtered by shape */
    for (uint32_t i = 0; i < h->n_tensors && g_n < 512; i++) {
        if (d[i].n_dims != 2) continue;
        uint32_t type = d[i].type;
        if (type_of(pn_type_name(type)) == 0xffffffffu) continue;
        uint32_t cols = (uint32_t)d[i].dims[1], rows = (uint32_t)d[i].dims[0];
        if (cols % blk(type) || rows < 4) continue;
        if ((want_type != 0xffffffffu && type != want_type) || (want_cols && cols != want_cols)
            || (want_rows && rows != want_rows)) continue;
        const char *w = map + h->data_off + d[i].offset;
        int dup = 0;
        for (int j = 0; j < g_n; j++) if (g_m[j].w == w) dup = 1;
        if (dup) continue;
        mat *m = &g_m[g_n++];
        m->w = w; m->rb = pn_row_bytes(type, cols);
        m->type = type; m->rows = rows; m->cols = cols;
        m->a = acts(cols, type);
    }
    if (!g_n) { fprintf(stderr, "no matrix matches\n"); return 1; }
    char label[32];
    snprintf(label, sizeof label, "%d mats", g_n);
    run(label);
    return 0;
}
