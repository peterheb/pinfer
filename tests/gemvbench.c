/* One decode step's matmuls, and nothing else.
 *
 * `pinfer bench` measures a whole token: 91% of it is the matmul, and the
 * other 9% (attention, GeGLU, the norms) moves with the *values* the matmul
 * produces, which makes it useless as a control when the experiment is an
 * ablation that deliberately returns the wrong answer. This runs only
 * pn_k_gemm_i8 at T = 1, over every q4_1/q8_0 matrix of a real .pnf, with
 * mm_worker's row split and a barrier per matrix - the same dispatch, the
 * same bytes, the same order - and prints GB/s.
 *
 *     ./tests/gemvbench <model.pnf> [threads] [reps] [barrier] [T] [rowdiv] [type]
 *
 * A pass is one decode step's worth of weights, so it takes about as long as
 * a decode token and a five-rep sweep costs a second instead of a bench
 * batch. Run it twice: it is a bandwidth measurement like tests/membw and
 * inherits every hazard in backend/neon-dp/CLIMB.md.
 *
 * With T > 1 it runs the prefill panel instead, over every matrix of the same
 * file, and prints GMAC/s as well; that path is compute bound rather than
 * memory bound, so `rowdiv` takes a fraction of each matrix's rows to keep a
 * pass near a second while covering every shape the model has. `type` (q8_0,
 * q4_0, q4_k, q6_k) keeps only that type's matrices, so one kernel of a file
 * that mixes them can be timed alone.
 */
#include "pinfer.h"
#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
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

static mat *g_m;
static int g_n, g_nth, g_bar_on = 1;
static uint32_t g_T = 1, g_rowdiv = 1;
static void *g_scr;
static size_t g_scr_stride;
static float *g_out;
static pthread_barrier_t g_bar;

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* the row split mm_worker makes, and a barrier per matrix as the pool does */
static void *worker(void *arg) {
    long id = (long)arg;
    void *scratch = (char *)g_scr + (size_t)id * g_scr_stride;
    for (int i = 0; i < g_n; i++) {
        const mat *m = &g_m[i];
        uint32_t per = (m->rows + (uint32_t)g_nth - 1) / (uint32_t)g_nth;
        per = (per + 3u) & ~3u;
        uint32_t r0 = per * (uint32_t)id, r1 = r0 + per;
        if (r1 > m->rows) r1 = m->rows;
        if (r0 < r1)
            pn_k_gemm_i8(g_out, m->rows, r0, r1, m->w, m->rb, m->type, m->cols,
                         &m->a, scratch);
        if (g_bar_on) pthread_barrier_wait(&g_bar);
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.pnf> [threads] [reps] [barrier]\n", argv[0]); return 1; }
    g_nth = argc > 2 ? atoi(argv[2]) : 2;
    int reps = argc > 3 ? atoi(argv[3]) : 5;
    g_bar_on = argc > 4 ? atoi(argv[4]) : 1;   /* 0: no barrier between matrices */
    g_T      = argc > 5 ? (uint32_t)atoi(argv[5]) : 1;
    g_rowdiv = argc > 6 ? (uint32_t)atoi(argv[6]) : 1;
    const char *only = argc > 7 ? argv[7] : NULL;

    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(argv[1]); return 1; }
    const char *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }
    madvise((void *)map, (size_t)st.st_size, MADV_WILLNEED);
    const pn_header *h = (const pn_header *)map;
    if (h->magic != PN_MAGIC) { fprintf(stderr, "not a .pnf\n"); return 1; }
    const pn_tensor_desc *d = (const pn_tensor_desc *)(map + h->tensors_off);

    g_m = calloc(h->n_tensors, sizeof *g_m);
    double bytes = 0, macs = 0;
    uint32_t maxrows = 0, maxcols = 0;
    for (uint32_t i = 0; i < h->n_tensors; i++) {
        if (d[i].n_dims != 2) continue;
        if (d[i].type != PN_Q8_0 && d[i].type != PN_Q4_1
                                 && d[i].type != PN_Q4_0
                                 && d[i].type != PN_Q4_K
                                 && d[i].type != PN_Q6_K) continue;
        uint32_t cols = (uint32_t)d[i].dims[1], rows = (uint32_t)d[i].dims[0];
        int sup = (d[i].type == PN_Q4_K || d[i].type == PN_Q6_K);
        if (cols % (sup ? PN_QK_K : PN_QK) || rows < 4) continue;
        if (only && strcmp(pn_type_name(d[i].type), only)) continue;
        /* a tied lm_head is the embedding matrix under a second name; count
         * and read it once, as a decode step does */
        int dup = 0;
        for (int j = 0; j < g_n; j++) if (g_m[j].w == map + h->data_off + d[i].offset) dup = 1;
        if (dup) continue;
        mat *m = &g_m[g_n++];
        m->w = map + h->data_off + d[i].offset;
        m->rb = pn_row_bytes(d[i].type, cols);
        m->type = d[i].type; m->rows = rows; m->cols = cols;
        uint32_t bs = cols / PN_QK + 1;
        float *x = pn_alloc((size_t)g_T * cols * sizeof(float));
        for (size_t k = 0; k < (size_t)g_T * cols; k++)
            x[k] = (float)((k * 37 % 211) - 105) / 128.0f;
        int8_t *xq = pn_alloc((size_t)g_T * cols);
        float *xd = pn_alloc((size_t)g_T * bs * sizeof(float));
        float *xs = pn_alloc((size_t)g_T * bs * sizeof(float));
        int deint = pn_k_act_deinterleave(d[i].type, g_T);
        for (uint32_t t = 0; t < g_T; t++)
            pn_k_quantize_row_i8(x + (size_t)t * cols, xq + (size_t)t * cols,
                                 xd + (size_t)t * bs, xs + (size_t)t * bs, cols, deint);
        free(x);
        m->a = (pn_act8){ xq, xd, xs, cols, bs, g_T };
        if (g_rowdiv > 1) { rows /= g_rowdiv; rows &= ~3u; if (rows < 4) rows = 4; }
        m->rows = rows;
        bytes += (double)rows * (double)m->rb;
        macs  += (double)rows * (double)cols * (double)g_T;
        if (rows > maxrows) maxrows = rows;
        if (cols > maxcols) maxcols = cols;
    }
    g_out = pn_alloc((size_t)g_T * maxrows * sizeof(float));
    g_scr_stride = (pn_k_scratch_bytes(maxcols) + 63) & ~(size_t)63;
    g_scr = pn_alloc(g_scr_stride * 16);
    pthread_barrier_init(&g_bar, NULL, (unsigned)g_nth);

    printf("%s: %d matrices%s%s, %.1f MB, T %u, rowdiv %u, %d readers, barrier %d\n",
           argv[1], g_n, only ? " of " : "", only ? only : "", bytes / 1e6, g_T, g_rowdiv,
           g_nth, g_bar_on);
    for (int r = 0; r < reps; r++) {
        pthread_t th[16];
        double t0 = now_ms();
        for (long i = 0; i < g_nth; i++) pthread_create(&th[i], NULL, worker, (void *)i);
        for (long i = 0; i < g_nth; i++) pthread_join(th[i], NULL);
        double ms = now_ms() - t0;
        printf("  %8.2f ms  %6.2f GB/s  %7.2f GMAC/s\n",
               ms, bytes / ms / 1e6, macs / ms / 1e6);
    }
    return 0;
}
