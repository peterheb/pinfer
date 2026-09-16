/* tests/attnbench - one decode token's attention, in isolation.
 *
 * The attention loop in core/forward.c, lifted out and run over a realistic
 * KV cache, so that a change to it can be measured without a 28-second
 * end-to-end bench around it. Two paths alternate in one process and the
 * outputs are memcmp'd, which settles bit-exactness for free.
 *
 *   tests/attnbench [reps] [layers] [n_kv] [group] [head_dim] [positions]
 *
 * Defaults are Granite 4.2-3B at the bench's decode position: 40 layers,
 * 8 kv heads, G = 5, head_dim 64, 544 cached positions - 49.8 MB of cache
 * per token, which is what makes the DRAM behaviour representative.
 *
 * PN_AB_THREADS  pool threads; 4 is what a decode step uses, but 1 is the
 *                usable instrument - at 4 the medians spread 20-30% because
 *                four pool threads on four cores contend with ssh and the
 *                daemons, and the effect being measured is smaller than that
 * PN_AB_SROW     score row stride in floats (default 8256 = max_ctx + 64,
 *                what the engine passes, so the G rows are 33 KB apart)
 * PN_AB_KSOFT    take the softmax from the backend (pn_k_softmax_row) rather
 *                than the scalar copy below, on the new path only
 * PN_AB_SMODE    a deliberately wrong softmax, run only to price a ceiling:
 *                1 sum in float, 2 no max pass, 3 no normalise pass,
 *                4 no exponential, 5 vector max pass, 6 the kernel's rowmax
 * PN_AB_PREPS    profiled passes per path; the scores/softmax/accum line is
 *                then medians rather than one pass (default 1)
 */
#include "pinfer.h"
#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if !defined(__aarch64__)
#error "tests/attnbench times the NEON attention kernels: build it on the board"
#endif
#include <arm_neon.h>

static uint32_t L = 40, NKV = 8, GRP = 5, HD = 64, NPOS = 544, CAP = 608;

static uint16_t *kc, *vc;      /* [L][NKV][CAP][HD] */
static float    *qb;           /* [L][NKV*GRP][HD]  */
static float    *ob;           /* [L][NKV*GRP][HD]  */
static float    *scbuf;        /* [threads][GRP][SROW] */
static uint32_t  SROW = 8256;

/* the softmax from core/forward.c, copied so a variant of it can be timed
 * here without rebuilding the engine */
static void softmax_d(float *x, uint32_t n, float mx) {
    if (isnan(mx)) { mx = x[0]; for (uint32_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i]; }
    double sum = 0;
    for (uint32_t i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float inv = (float)(1.0 / sum);
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
}

/* ablations: deliberately wrong answers, run only to price a ceiling.
 * 1 float sum, 2 no max pass, 3 no scale pass, 4 no expf, 5 vector max,
 * 6 take the max the scores kernel found */
static int SMODE, KSOFT;
static void softmax_v(float *x, uint32_t n, float mxin) {
    float mx = mxin;
    if (SMODE != 6) mx = x[0];
    if (SMODE == 5) {
        uint32_t i = 0;
        float32x4_t m = vdupq_n_f32(x[0]);
        for (; i + 4 <= n; i += 4) m = vmaxq_f32(m, vld1q_f32(x + i));
        mx = vmaxvq_f32(m);
        for (; i < n; i++) if (x[i] > mx) mx = x[i];
    } else if (SMODE != 2) {
        for (uint32_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    }
    float sum = 0;
    if (SMODE == 4) for (uint32_t i = 0; i < n; i++) { x[i] = x[i] - mx; sum += x[i]; }
    else            for (uint32_t i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    if (SMODE == 3) return;
    float inv = 1.0f / sum;
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
}

static double t_sc[8], t_sm[8], t_ac[8];

typedef struct { int path, prof; } job;

/* attn_worker's body at T = 1, splits = 1, no ring wrap; a work item is one
 * (layer, kv head) pair, which is how the engine hands them out. */
static void worker(void *ud, int idx, int nth) {
    const job *j = ud;
    float scale = 1.0f / sqrtf((float)HD);
    float *sc = scbuf + (size_t)idx * GRP * SROW;
    float rowmax[PN_MAX_GROUP];
    uint32_t total = L * NKV;
    for (uint32_t it = (uint32_t)idx; it < total; it += (uint32_t)nth) {
        uint32_t l = it / NKV, kvh = it % NKV;
        const float *q = qb + ((size_t)l * NKV * GRP + (size_t)kvh * GRP) * HD;
        const uint16_t *kbase = kc + ((size_t)l * NKV + kvh) * CAP * HD;
        const uint16_t *vbase = vc + ((size_t)l * NKV + kvh) * CAP * HD;
        float *o = ob + ((size_t)l * NKV * GRP + (size_t)kvh * GRP) * HD;
        double t0 = j->prof ? pn_time_ms() : 0;
        if (j->path) {
            for (uint32_t gi = 0; gi < GRP; gi++) rowmax[gi] = -INFINITY;
            pn_k_attn_scores_n(sc, SROW, q, HD, GRP, kbase, HD, NPOS, HD, scale, rowmax);
        } else {
            float tmp[PN_MAX_GROUP];
            for (uint32_t jj = 0; jj < NPOS; jj++) {
                pn_k_attn_scores(tmp, q, HD, GRP, kbase + (size_t)jj * HD, HD);
                for (uint32_t gi = 0; gi < GRP; gi++)
                    sc[(size_t)gi * SROW + jj] = tmp[gi] * scale;
            }
        }
        double t1 = j->prof ? pn_time_ms() : 0;
        for (uint32_t gi = 0; gi < GRP; gi++)
            if (j->path && KSOFT) pn_k_softmax_row(sc + (size_t)gi * SROW, NPOS, rowmax[gi]);
            else (SMODE ? softmax_v : softmax_d)(sc + (size_t)gi * SROW, NPOS,
                                                 j->path ? rowmax[gi] : 0.0f/0.0f);
        double t2 = j->prof ? pn_time_ms() : 0;
        memset(o, 0, (size_t)GRP * HD * sizeof(float));
        if (j->path) {
            pn_k_attn_accum_n(o, HD, GRP, sc, SROW, vbase, HD, NPOS, HD);
        } else {
            for (uint32_t jj = 0; jj < NPOS; jj++) {
                float w[PN_MAX_GROUP];
                int any = 0;
                for (uint32_t gi = 0; gi < GRP; gi++) {
                    w[gi] = sc[(size_t)gi * SROW + jj];
                    any |= w[gi] != 0.0f;
                }
                if (any) pn_k_attn_accum(o, HD, GRP, w, vbase + (size_t)jj * HD, HD);
            }
        }
        if (j->prof) {
            double t3 = pn_time_ms();
            t_sc[idx] += t1 - t0; t_sm[idx] += t2 - t1; t_ac[idx] += t3 - t2;
        }
    }
}

static double run(int path, int prof) {
    job j = { path, prof };
    double t = pn_time_ms();
    pn_pool_run(worker, &j);
    return pn_time_ms() - t;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* Medians of PREPS profiled passes rather than one: a single pass separates
 * scores from accum but spreads 2-4%, which is the size of some of the
 * effects being weighed against each other. */
static int PREPS = 1;

static void prof_line(const char *tag, int path, int nth) {
    double sc[64], sm[64], ac[64];
    int r = PREPS > 64 ? 64 : PREPS;
    for (int k = 0; k < r; k++) {
        memset(t_sc, 0, sizeof t_sc); memset(t_sm, 0, sizeof t_sm);
        memset(t_ac, 0, sizeof t_ac);
        run(path, 1);
        double a = 0, b = 0, c = 0;
        for (int i = 0; i < nth; i++) { a += t_sc[i]; b += t_sm[i]; c += t_ac[i]; }
        sc[k] = a; sm[k] = b; ac[k] = c;
    }
    qsort(sc, (size_t)r, sizeof(double), cmpd);
    qsort(sm, (size_t)r, sizeof(double), cmpd);
    qsort(ac, (size_t)r, sizeof(double), cmpd);
    printf("%-5s scores %7.2f  softmax %7.2f  accum %7.2f ms  (core-ms, %d threads,"
           " medians of %d)\n", tag, sc[r / 2], sm[r / 2], ac[r / 2], nth, r);
}

int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 5;
    if (argc > 2) L = (uint32_t)atoi(argv[2]);
    if (argc > 3) NKV = (uint32_t)atoi(argv[3]);
    if (argc > 4) GRP = (uint32_t)atoi(argv[4]);
    if (argc > 5) HD = (uint32_t)atoi(argv[5]);
    if (argc > 6) { NPOS = (uint32_t)atoi(argv[6]); CAP = NPOS + 64; }
    const char *e;
    int nth = (e = getenv("PN_AB_THREADS")) ? atoi(e) : 4;
    if ((e = getenv("PN_AB_SROW"))) SROW = (uint32_t)atoi(e);
    if (SROW < NPOS + 64) SROW = NPOS + 64;
    SMODE = (e = getenv("PN_AB_SMODE")) ? atoi(e) : 0;
    KSOFT = getenv("PN_AB_KSOFT") != NULL;
    PREPS = (e = getenv("PN_AB_PREPS")) ? atoi(e) : 1;
    if (PREPS < 1) PREPS = 1;
    pn_pool_start(nth);
    nth = pn_pool_size();
    if (nth > 8) nth = 8;

    size_t kn = (size_t)L * NKV * CAP * HD;
    kc = pn_alloc(kn * 2); vc = pn_alloc(kn * 2);
    size_t qn = (size_t)L * NKV * GRP * HD;
    qb = pn_alloc(qn * sizeof(float));
    ob = pn_alloc(qn * sizeof(float));
    float *ref = pn_alloc(qn * sizeof(float));
    scbuf = pn_alloc((size_t)nth * GRP * SROW * sizeof(float));

    /* plausible magnitudes: fp16 cache values around +-1, queries around +-1,
     * so the scores land in the range a real softmax sees */
    unsigned s = 12345;
    float *tmpf = pn_alloc(HD * sizeof(float));
    for (size_t i = 0; i < kn; i += HD) {
        for (uint32_t d = 0; d < HD; d++) {
            s = s * 1103515245u + 12345u;
            tmpf[d] = (float)((int)((s >> 16) & 0xffff) - 32768) / 32768.0f;
        }
        pn_k_store_f16(kc + i, tmpf, HD);
        for (uint32_t d = 0; d < HD; d++) {
            s = s * 1103515245u + 12345u;
            tmpf[d] = (float)((int)((s >> 16) & 0xffff) - 32768) / 32768.0f;
        }
        pn_k_store_f16(vc + i, tmpf, HD);
    }
    for (size_t i = 0; i < qn; i++) {
        s = s * 1103515245u + 12345u;
        qb[i] = (float)((int)((s >> 16) & 0xffff) - 32768) / 32768.0f;
    }

    printf("geometry: %u layers x %u kv x G=%u x hd=%u, %u positions, "
           "cache %.1f MB, srow %u, %d threads, softmax sum in %s\n",
           L, NKV, GRP, HD, NPOS, (double)kn * 4 / 1e6, SROW, nth,
           SMODE ? "the ablated variant" : "double");

    /* one untimed pass of each to warm the page cache and the predictors */
    run(0, 0); memcpy(ref, ob, qn * sizeof(float));
    run(1, 0);
    int diff = 0; double worst = 0;
    for (size_t i = 0; i < qn; i++)
        if (ob[i] != ref[i]) {
            diff++;
            double d = fabs((double)ob[i] - ref[i]);
            if (d > worst) worst = d;
        }
    printf("%d of %zu output floats differ (max abs %.3g)\n", diff, qn, worst);

    double *bt = malloc((size_t)reps * sizeof(double));
    double *nt = malloc((size_t)reps * sizeof(double));
    for (int r = 0; r < reps; r++) { bt[r] = run(0, 0); nt[r] = run(1, 0); }
    qsort(bt, (size_t)reps, sizeof(double), cmpd);
    qsort(nt, (size_t)reps, sizeof(double), cmpd);
    printf("base  %8.2f / %8.2f / %8.2f ms   (min/median/max, n=%d)\n",
           bt[0], bt[reps / 2], bt[reps - 1], reps);
    printf("new   %8.2f / %8.2f / %8.2f ms   %+.2f%%\n",
           nt[0], nt[reps / 2], nt[reps - 1],
           100.0 * (nt[reps / 2] - bt[reps / 2]) / bt[reps / 2]);
    prof_line("base", 0, nth);
    prof_line("new", 1, nth);
    return 0;
}
