/* The thread pool.
 *
 * A decode step fires a few hundred jobs - four or five matmuls and an
 * attention pass for each layer - and every one of them ends in a barrier.
 * Parking the workers on a condition variable costs a futex round trip each
 * time, which at this granularity is a real fraction of the step. So workers
 * spin on a generation counter first and only fall back to the condvar once
 * the wait has outlasted the short ones inside a step. Spinning through the
 * long ones is not free either: on a Pi 5 it slowed the readers it waited
 * on, and between turns it would burn every core for one wakeup saved.
 *
 * Nothing here is Linux-specific: pthreads, C11 atomics, and one pause
 * instruction that is optional.
 */
#include "pinfer.h"
#include "kernels.h"   /* pn_k_spin_ms */
#include "os.h"        /* pn_os_yield */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>

/* How long a worker spins before it parks is a time, and the backend says
 * how long (pn_k_spin_ms): a spin counted in polls is a different wait on
 * every core, 0.83 ns a poll on a Pi 5's A76, 3.9 ns on a Pi 4's A72 and 3.6
 * on a Pi 3's A53. The clock is read once every PN_POOL_POLLS polls, because
 * a read through the vDSO costs 39 ns on a Pi 5, about fifty polls. */
#define PN_POOL_POLLS 64

/* A hint to the core that this is a spin loop, so it can let the other SMT
 * thread run and drop out of the loop more cheaply. Absent on targets that
 * have no such instruction, where the spin is merely a spin. */
static inline void cpu_relax(void) {
#if defined(__aarch64__) || (defined(__arm__) && __ARM_ARCH >= 7)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

/* The pool starts on a cache line and fills whole ones, so which of its
 * fields share a line, and whether the statics the linker puts beside it
 * share one with it, does not move when an unrelated field or file does.
 * Unaligned, two edits that touched no hot field cost smollm2-135m's decode
 * 2.3-3% on the 9950X, medians of 20 runs against an A/A spread of 1.3%;
 * aligned, the same tree is within 1% of the base (core/SCHED.md,
 * 2026-10-22). */
typedef struct {
    _Alignas(64) pthread_t *th;
    int             n;
    pthread_mutex_t mu;
    pthread_cond_t  cv_work, cv_done;
    pthread_cond_t  cv_park;    /* workers at or past `active` wait here (pn_pool_set_active) */
    _Atomic int     active;     /* workers decode is using; 0 is all of them */
    pn_job_fn       fn;
    void           *ud;
    /* The generation word a worker waits on carries the job's worker count
     * in its low byte, (count << 8) | nact, so one load tells a worker both
     * that there is a new job and whether it is in it. A worker the job
     * leaves out never touches `done`, so a two-worker job's barrier is a
     * two-worker barrier whatever the pool's size: tests/poolbench, an empty
     * job on two workers against one on all, 0.85 against 2.2 us on an
     * i9-12900HK's fourteen, 0.98 against 2.4 on a GB10's twenty, 0.38
     * against 0.60 on a Pi 5's four (pool_worker says why the count has to
     * travel in the word). */
    _Atomic uint64_t gen;
    _Atomic int     done;
    _Atomic int     sync_gen, sync_n;   /* pn_pool_sync */
    int             quit;
    double          spin_ms;    /* pn_k_spin_ms(), read once at start */
    int             fast;       /* workers on a core within PN_CAL_UNEQUAL of the fastest */
    int             pinned;     /* the workers sit on cores, fastest first */
    int             width;      /* workers a job for "everyone" gets; 0 is all (pn_pool_set_width) */
    uint8_t         frac[PN_MAX_THREADS];   /* worker k takes 1/frac[k] of what is left (pn_deal_take) */
    /* The cores and the verdict on them: set by calibrate at start, then
     * revised from the jobs (rank_job, "the running verdict" below). */
    int             ncpu;                   /* cores a worker may be pinned to; 0 is none */
    int             cpus[PN_MAX_THREADS];   /* each core's first cpu */
    double          speed[PN_MAX_THREADS];  /* each core's, the fastest's being 1 */
    uint8_t         read[PN_MAX_THREADS];   /* a job has measured the core */
    uint8_t         slow[PN_MAX_THREADS];   /* the verdict: 1 for a slow core */
    int             at[PN_MAX_THREADS];     /* the core worker k is pinned to, or -1 */
    int             ranking;    /* the verdict follows the jobs */
    int             timed;      /* the job running is a measurement (pn_pool_run_measured) */
    int             verdict;    /* moves whenever the verdict does (pn_pool_verdict) */
    uint8_t         pend[PN_MAX_THREADS];   /* the verdict the speeds point to, if not this one, */
    double          pend_t0;                /* and since when (the end of the first such job, less its time), */
    int             pend_jobs;              /* and how many jobs */
    double          ranked_ms;  /* measured jobs, in all */
    int             ranked_jobs;            /* and how many */
    int             revised;    /* times the verdict changed after start */
    int             start_fast, start_pinned;   /* calibrate's verdict (pn_pool_record_get) */
    int             shuffle;    /* PN_RANK_SHUFFLE (rank_job) */
    /* PN_POOL_STATS: every job's count and wall time by function and thread
     * count, printed when the pool stops (see pn_pool_stop). PN_POOL_PIN=0
     * or 1 overrules the calibration's verdict (calibrate) and the running
     * one; PN_POOL_QOS=0 leaves the process at the scheduling level it was
     * started with (pn_pool_start, core/os_win.c), to measure what asking
     * is worth on a new Windows build; PN_RANK_EQUAL_START starts the
     * running verdict from "every core equal", PN_RANK_FAST_START=k from
     * "the first k cores fast" and keeps it, and PN_RANK_SHUFFLE gives it a
     * new verdict after every measured job (rank_job). All are read once
     * and are for finding out what a board does, like PN_GEMV_THREADS (the
     * decode readers) and PN_DECODE_THREADS (decode's other jobs, both
     * core/forward.c); none is a setting a user should need. */
    int             stats;
    long            runs;
    struct { pn_job_fn fn; const char *name; int nact; long n; double ms; } stat[32];
    int             nstat;
    double          t_start;
} pn_pool;

static pn_pool g_pool;

/* What each worker did in the job just run: the items it took (pn_deal_take
 * counts them), the core it ran on, and how long it took. A line each, since
 * every worker writes its own while the others write theirs. */
typedef struct { _Alignas(64) uint32_t items; int core; double ms; } pn_tally;
static pn_tally g_tally[PN_MAX_THREADS];

static void tally_begin(int id);   /* "the running verdict", below */
static void tally_end(int id);
static void rank_job(int nact, double span);
static void where_mark(int id);    /* PN_POOL_STATS: pn_pool_where, below */

/* One spin: true until the pool's spin_ms have passed. The clock starts at the
 * first read rather than before the first poll, so a wait that ends within
 * PN_POOL_POLLS polls, as most barriers do, never reads it at all. */
typedef struct { unsigned polls; double start; } pn_spin;

static inline int spin_on(pn_spin *s) {
    cpu_relax();
    if (++s->polls % PN_POOL_POLLS) return 1;
    double t = pn_time_ms();
    if (s->polls == PN_POOL_POLLS) s->start = t;
    return t - s->start < g_pool.spin_ms;
}

static void *pool_worker(void *arg) {
    int id = (int)(intptr_t)arg;
    uint64_t seen = 0;
    for (;;) {
        uint64_t g;
        pn_spin sp = {0};
        while ((g = atomic_load_explicit(&g_pool.gen, memory_order_acquire)) == seen
               && spin_on(&sp)) {}
        if (g != seen) goto have_work;
        pthread_mutex_lock(&g_pool.mu);
        while ((g = atomic_load_explicit(&g_pool.gen, memory_order_acquire)) == seen
               && !g_pool.quit)
            pthread_cond_wait(&g_pool.cv_work, &g_pool.mu);
        pthread_mutex_unlock(&g_pool.mu);
        if (g_pool.quit) return NULL;
have_work:
        seen = g;
        if (g_pool.quit) return NULL;   /* pn_pool_stop bumps gen too */
        /* A worker decode is not using parks here rather than spinning on
         * the generation word: a spinning core is a busy core, and eight
         * E-cores spinning took 10% off six P-cores' decode
         * (pn_pool_set_active). It wakes when `active` grows, or when a job
         * asks for it. */
        int act = atomic_load_explicit(&g_pool.active, memory_order_acquire);
        if (act && id >= act) {
            pthread_mutex_lock(&g_pool.mu);
            while ((act = atomic_load_explicit(&g_pool.active, memory_order_acquire)) && id >= act
                   && atomic_load_explicit(&g_pool.gen, memory_order_acquire) == seen
                   && !g_pool.quit)
                pthread_cond_wait(&g_pool.cv_park, &g_pool.mu);
            pthread_mutex_unlock(&g_pool.mu);
        }
        /* A worker the job leaves out is not waited for, so by the time it
         * gets here the job may be over and the next one's fn, ud and count
         * in place. The count it reads is the one in the word it woke on,
         * which is why the count travels in the word and not in a field. */
        int nact = (int)(g & 0xff);
        if (id >= nact) continue;
        if (g_pool.stats) where_mark(id);
        int timed = g_pool.timed;
        if (timed) tally_begin(id);
        g_pool.fn(g_pool.ud, id, nact);
        if (timed) tally_end(id);
        if (atomic_fetch_add_explicit(&g_pool.done, 1, memory_order_acq_rel) == nact - 2) {
            pthread_mutex_lock(&g_pool.mu);
            pthread_cond_signal(&g_pool.cv_done);
            pthread_mutex_unlock(&g_pool.mu);
        }
    }
}

static void calibrate(int n);   /* below: times the cores, pins the workers when they differ */

void pn_pool_start(int n) {
    if (g_pool.n) return;
    if (n < 1) n = 1;
    if (n > PN_MAX_THREADS) n = PN_MAX_THREADS;   /* pn_deal's cursors */
    g_pool.n = n;
    /* what a program in the foreground gets, whatever started this one: on
     * Windows that decides whether the OS lets the workers spread over the
     * cores at all (core/os_win.c). PN_POOL_QOS=0 does not ask. */
    const char *qos = getenv("PN_POOL_QOS");
    if (!qos || atoi(qos) != 0) pn_os_user_initiated();
    g_pool.fast = n;   /* calibrate's to change: one worker is the pool's fast core */
    memset(g_pool.frac, 2, sizeof g_pool.frac);
    g_pool.t_start = pn_time_ms();
    g_pool.spin_ms = pn_k_spin_ms();
    g_pool.stats = getenv("PN_POOL_STATS") != NULL;
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_work, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    pthread_cond_init(&g_pool.cv_park, NULL);
    g_pool.th = pn_alloc((size_t)n * sizeof(pthread_t));
    for (int i = 1; i < n; i++)
        pthread_create(&g_pool.th[i], NULL, pool_worker, (void *)(intptr_t)i);
    calibrate(n);
    g_pool.start_fast = g_pool.fast;
    g_pool.start_pinned = g_pool.pinned;
}

int pn_pool_size(void) { return g_pool.n ? g_pool.n : 1; }
int pn_pool_fast(void) { return g_pool.n ? g_pool.fast : 1; }
int pn_pool_pinned(void) { return g_pool.pinned; }
int pn_pool_verdict(void) { return g_pool.verdict; }

/* How many workers a job for "everyone" gets. The forward sets it for a
 * decode step (core/forward.c, the decode width): a token's attention and
 * elementwise jobs are a few hundred microseconds between them, and on a
 * pool wider than its fast cores the slow cores' pieces and the wider
 * barrier cost those jobs more than the cores add. A job that names its
 * own count (a decode matmul, its readers) is not capped by it. */
int  pn_pool_width(void) { return g_pool.width ? g_pool.width : pn_pool_size(); }
void pn_pool_set_width(int w) { g_pool.width = w >= g_pool.n || w < 1 ? 0 : w; }

/* Workers from `n` up are not in any of decode's jobs - neither readers nor
 * the width - and sleep until a job wants them (pn_pool_run_named raises
 * the count when one does, so this is a hint and can never hang a job). A
 * worker left out of every job would otherwise spin on the generation word
 * until the step is over: on an i9-12900HK (6 P + 8 E, backend/avx2) with
 * six readers and a width of six on fourteen threads, smollm2-135m decoded
 * at 199.6 tok/s with the eight E-core workers spinning and 220 on `-t 6`,
 * where they do not exist; parked, 212-218 (core/SCHED.md, 2026-10-18). 0
 * means everyone is in use. */
static void set_active(int n) {
    pthread_mutex_lock(&g_pool.mu);
    int was = atomic_load_explicit(&g_pool.active, memory_order_relaxed);
    atomic_store_explicit(&g_pool.active, n, memory_order_release);
    if (was && (!n || n > was)) pthread_cond_broadcast(&g_pool.cv_park);
    pthread_mutex_unlock(&g_pool.mu);
}
void pn_pool_set_active(int n) {
    if (n >= g_pool.n || n < 1) n = 0;
    if (n != atomic_load_explicit(&g_pool.active, memory_order_relaxed)) set_active(n);
}

/* -------------------------------------------------------- the cores -- */

/* Which core a worker runs on is the operating system's choice, and on a
 * board with fast and slow cores it is the wrong one for a pool: a job that
 * wants fewer threads than the pool has - a decode matmul takes two readers
 * of eight on backend/neon-dp - runs on whichever cores those workers were
 * last put, while the workers it left out spin on theirs, fast ones
 * included. On a Snapdragon 7c (two Cortex-A76, six A55; Windows 11) the
 * eight threads of a busy pool were moved across all eight cores every few
 * milliseconds (tests/poolbench), and lfm2.5-230m decoded at 57-62 tok/s
 * with every row dealt against 68 on `-t 2`, where Windows itself keeps two
 * busy threads on the A76s. Pinned worker k to the k-th fastest core, the
 * same eight threads decode at 63-66 and prefill at 340-390 against `-t 2`'s
 * 68 and 290-365, and the unpinned default before any of this at 37 and 261
 * (core/SCHED.md).
 *
 * So at start every core is timed: the workers pin themselves to one core
 * after another and run the same short loop, the least of five timings
 * each. If the slowest core is within PN_CAL_UNEQUAL of the fastest the
 * cores are equal, the workers unpin, and the board runs as it always did,
 * the OS free to move threads off a core something else wants. Otherwise
 * worker k is pinned to the k-th fastest core, so that a job for k threads
 * runs on the k fastest and the dealing (pn_deal) shares what is left with
 * the rest. The timing is a few milliseconds once, run before the model is
 * read, and it is only the first verdict: the prompt's matmuls revise it
 * ("the running verdict", below). Where the OS cannot pin (macOS) nothing is
 * measured and nothing is pinned. */
#define PN_CAL_UNEQUAL 1.3
#define PN_CAL_ALONE   1.15   /* -t 1's line: the running verdict's PN_RANK_EQUAL */
#define PN_CAL_REPS    5

/* Eight multiply-add chains. clang packs the eight into one ymm register
 * (avx2) or two q registers (neon), one or two dependent chains; gcc 15
 * keeps eight scalar chains, which fill the pipes but not their width.
 * Either way what the loop times is the clock, not the vector width, and
 * that is what keeps it steady under a hypervisor. Sixty-four lanes
 * (eight ymm chains, the FMA pipes full) read a Core 3 304's low-power
 * E-cores 1.52x the P-core where this reads 1.29-1.30 and the matmuls 2.2;
 * but under WSL2 on a 9950X, sixteen equal cores, they read pairs of cores
 * 1.8x slow in both passes, two vCPUs on one host core's pipes, and pinned
 * 15 starts of 75 where this pinned 2 (core/SCHED.md, 2026-10-20). The
 * running verdict corrects a start in a quarter of a second either way. */
volatile float pn_cal_sink;      /* keeps the loop's result alive */

static double cal_loop(void) {
    float a[8], m = 1.0000001f;
    for (int k = 0; k < 8; k++) a[k] = 1.0f + 0.1f * (float)k;
    double t0 = pn_time_ms();
    for (int i = 0; i < 400000; i++)
        for (int k = 0; k < 8; k++) a[k] = a[k] * m + 0.5f;
    double t = pn_time_ms() - t0;
    float s = 0;
    for (int k = 0; k < 8; k++) s += a[k];
    pn_cal_sink = s;
    return t;
}

typedef struct {
    int    phase;               /* 0, 1: the two passes */
    double ms[2][PN_MAX_THREADS];
} cal_job;

static void cal_worker(void *ud, int idx, int nth) {
    cal_job *j = ud;
    int ncpu = g_pool.ncpu;
    /* the second pass walks the cores from the other end, so a core is
     * timed by two different workers at two different moments */
    for (int k = idx; k < ncpu; k += nth) {
        int c = j->phase ? ncpu - 1 - k : k;
        pn_os_pin_self(g_pool.cpus[c]);
        double best = 1e30;
        for (int r = 0; r < PN_CAL_REPS; r++) {
            double t = cal_loop();
            if (t < best) best = t;
        }
        j->ms[j->phase][c] = best;
    }
}

/* Slow for real, or slow this time? A cluster of slow cores is slow in
 * every pass; a core that another process, or a hypervisor, was borrowing
 * is slow in one. Under WSL2 on a 9950X, whose sixteen cores are equal, one
 * pass named four or five of them 1.5-2x slower, a different set each run,
 * and the pins that followed cost SmolLM2-135M 5-10% of decode. Two passes
 * have to name the same set. */
static double cal_line = PN_CAL_UNEQUAL;   /* how much slower is slow: calibrate's */

static int cal_slow(const cal_job *j, int pass, int c) {
    double fastest = 1e30;
    for (int k = 0; k < g_pool.ncpu; k++) if (j->ms[pass][k] < fastest) fastest = j->ms[pass][k];
    return j->ms[pass][c] >= fastest * cal_line;
}

/* Both passes over every core: each core's speed against the fastest (the
 * least of its two timings) into speed[], and the verdict into slow[], a
 * core slow only where both passes call it so. */
static void time_cores(double *speed, uint8_t *slow) {
    static cal_job j;
    int ncpu = g_pool.ncpu;
    for (j.phase = 0; j.phase < 2; j.phase++) pn_pool_run_named(cal_worker, &j, g_pool.n, "calibrate");
    int nslow = 0, nslow1 = 0, agree = 1;
    for (int c = 0; c < ncpu; c++) {
        int s0 = cal_slow(&j, 0, c), s1 = cal_slow(&j, 1, c);
        if (s0 != s1) agree = 0;
        nslow += s0; nslow1 += s1;
    }
    if (g_pool.stats) {   /* each pass's own timings, so the counts can be read off them */
        for (int pass = 0; pass < 2; pass++) {
            fprintf(stderr, "pool: pass %d", pass + 1);
            for (int c = 0; c < ncpu; c++) fprintf(stderr, " cpu%d %.3f", g_pool.cpus[c], j.ms[pass][c]);
            fprintf(stderr, " ms; %d slow\n", pass ? nslow1 : nslow);
        }
        fprintf(stderr, "pool: passes %s\n", agree ? "agree" : "disagree");
    }
    double fastest = 1e30;
    for (int c = 0; c < ncpu; c++) {
        if (j.ms[1][c] < j.ms[0][c]) j.ms[0][c] = j.ms[1][c];
        if (j.ms[0][c] < fastest) fastest = j.ms[0][c];
    }
    for (int c = 0; c < ncpu; c++) {
        speed[c] = fastest / j.ms[0][c];
        slow[c] = nslow && agree && j.ms[0][c] >= fastest * cal_line;
    }
}

static void settle(int pin);   /* below: puts the workers where the verdict says */

static void calibrate(int n) {
    const char *e = getenv("PN_POOL_PIN");
    int force = e ? atoi(e) : -1;           /* 0: never pin; 1: pin whatever the timings say */
    int ncpu = pn_os_core_cpus(g_pool.cpus, PN_MAX_THREADS);
    if (ncpu > PN_MAX_THREADS) ncpu = PN_MAX_THREADS;   /* it counts past what it stores */
    g_pool.fast = n;
    for (int k = 0; k < PN_MAX_THREADS; k++) g_pool.at[k] = -1;
    if (ncpu < n || force == 0) return;     /* nothing to pin to, or more workers than cores */
    g_pool.ncpu = ncpu;
    /* One worker has no running verdict to correct its start (no job reads
     * two cores against each other), so it takes the line under which the
     * running verdict calls a core equal again: a Core 3 304 times its
     * E-cores 1.29-1.30x its P-core, under 1.3 in 6 starts of 30 and in
     * every start after 35 s idle,
     * and `-t 1` left unpinned decoded llama-3.2-1b at 12.2 tok/s against
     * 20.6 on the P-core (core/SCHED.md, 2026-10-20). Equal cores timed one
     * after another by one worker read within a few percent. */
    cal_line = n == 1 ? PN_CAL_ALONE : PN_CAL_UNEQUAL;
    time_cores(g_pool.speed, g_pool.slow);
    if (getenv("PN_RANK_EQUAL_START"))   /* for tests: the start that timed every core equal */
        for (int c = 0; c < ncpu; c++) { g_pool.speed[c] = 1; g_pool.slow[c] = 0; }
    /* For tests: the start that timed the first k cores fast and the rest at
     * half their speed, kept for the process, so that decode's probe has
     * pairs to choose between on a board of equal cores (tests/probecheck.py) */
    const char *ef = getenv("PN_RANK_FAST_START");
    int kf = ef ? atoi(ef) : 0;
    for (int c = 0; kf > 0 && c < ncpu; c++) { g_pool.speed[c] = c < kf ? 1 : 0.5; g_pool.slow[c] = c >= kf; }
    /* PN_POOL_PIN=1: the verdict is this one and stays it; and one worker
     * has nothing to rank against */
    g_pool.ranking = force < 0 && n > 1 && kf <= 0;
    g_pool.shuffle = g_pool.ranking && getenv("PN_RANK_SHUFFLE");
    settle(force == 1);
    if (g_pool.stats)
        fprintf(stderr, "pool: at start, %d fast of %d, %s\n", g_pool.fast, g_pool.n,
                g_pool.pinned ? "pinned fastest first" : "not pinned");
}

/* ------------------------------------------------ the running verdict -- */

/* The calibration is a few milliseconds at start, and what it times is the
 * chip in that moment. Three ways that moment was not the chip's
 * (core/SCHED.md): a Ryzen AI Max+ 395, sixteen equal cores, timed eight of
 * them slow twice while its power limit held one CCX down after ten minutes
 * of all-core load (186 starts of 280 back to back); a Snapdragon 7c and an
 * RK3399 timed their big cores level with the little ones and ran the old
 * unpinned pool, the 7c in 4 starts of 15 while its own services ran, the
 * RK3399 in 1 of 20; and a verdict, right or wrong, was never looked at
 * again.
 *
 * So the jobs keep measuring. A prompt chunk's matmul is the measurement
 * (pn_pool_run_measured): every row costs the same, it is compute bound as
 * the calibration's loop is, and it runs on every worker for milliseconds.
 * Each worker counts the rows it took and its time, and as the rows are
 * dealt, a worker on a core twice as fast takes twice the rows in the same
 * time: rows / ms is each core's rate in that job, and that rate against the
 * job's own, weighted by the speeds already known, is a reading of the
 * core's speed. A core's first reading replaces the loop's number, and the
 * later ones move it with a time constant of PN_RANK_TAU ms of the core's
 * measured work, so one job is one reading among many; the slow cores'
 * pieces follow it (set_pieces). Pinned, a worker's core is the one it is
 * pinned to; not pinned, it is the core the OS says the worker is on, asked
 * before and after (pn_os_cpu_now), and a worker that moved in between is no
 * reading, nor are two that shared a core: unpinned on a cool Ryzen AI Max+
 * 395, the OS put two workers on one core's SMT siblings for long enough
 * that the core read 0.60-0.66 for 64 jobs, and the verdict went to "14 fast
 * of 16" and back within a second, in 3 starts of 6 (core/SCHED.md,
 * 2026-10-19).
 *
 * The verdict follows the speeds with hysteresis: a core turns slow at
 * PN_CAL_UNEQUAL, as at start, and back within PN_RANK_EQUAL, and the
 * speeds have to point to the same new verdict in PN_RANK_HOLD_JOBS
 * measured jobs in a row spanning PN_RANK_HOLD ms before it is taken. That
 * hold is what the loop's second pass is at start: a vCPU a
 * hypervisor borrows for a moment, or another process's burst, moves one
 * core's speed for a job or two and a different core's the next, so the
 * verdict the speeds point to changes from job to job and is never held. A
 * big core is ahead in every job. Both counts, because a slow board's job is
 * long: on the RK3399 one A72 read 0.73 for 200 ms of qwen3.5-0.8b's
 * prompt, eleven jobs, and with the time alone the pool went to one fast
 * core and back 300 ms later (core/SCHED.md, 2026-10-19). The span is
 * wall time, not measured time, so a short prompt's jobs count with the
 * next prompt's: smollm2-135m's 512-token prompt on an i9-12900HK is 65 ms
 * of measured matmuls, and with 200 ms of those asked for, a start that
 * called its E-cores fast (reading 0.27-0.29) was never revised.
 *
 * The jobs are the judge and the loop is not asked again, because the loop
 * measures less of a core than a matmul does: eight scalar FMA chains put
 * the 7c's A76 2x ahead of its A55 where the matmuls have it 4-7x ahead.
 * In a version that timed the cores again to confirm the jobs, the 7c with
 * its own services busy had the loop call the cores equal five times
 * running while the jobs read the A76s far ahead, and the pool ran unpinned
 * at 85-110 ms a token, where once pinned it ran at 15 (core/SCHED.md,
 * 2026-10-19). A chip that slows down evenly keeps its speeds level; one
 * CCX held down for a minute is slow for that minute and let go when it
 * comes back. What a new verdict moves is the pins, the pieces and the fast
 * count, and with them decode's pair is probed again (core/forward.c,
 * dec_begin). Every piece of every job still ends on the same rows, so the
 * output is the same bits before and after. */
#define PN_RANK_EQUAL  1.15
#define PN_RANK_TAU    50.0     /* ms */
#define PN_RANK_HOLD   200.0    /* ms */
#define PN_RANK_HOLD_JOBS 64
#define PN_RANK_MIN_MS 0.1      /* a worker's time shorter than this is no reading */

static int core_of(int cpu) {
    for (int c = 0; c < g_pool.ncpu; c++) if (g_pool.cpus[c] == cpu) return c;
    return -1;   /* not a core's first cpu: an SMT sibling, or outside the mask */
}

static void tally_begin(int id) {
    pn_tally *t = &g_tally[id];
    t->items = 0;
    t->core = g_pool.at[id] >= 0 ? g_pool.at[id] : core_of(pn_os_cpu_now());
    t->ms = pn_time_ms();
}

static void tally_end(int id) {
    pn_tally *t = &g_tally[id];
    t->ms = pn_time_ms() - t->ms;
    if (g_pool.at[id] < 0 && core_of(pn_os_cpu_now()) != t->core) t->core = -1;
}

static void pin_worker(void *ud, int idx, int nth) {
    (void)ud; (void)nth;
    pn_os_pin_self(g_pool.at[idx] >= 0 ? g_pool.cpus[g_pool.at[idx]] : -1);
}

/* A slow core's first piece must not outlast a fast core's whole run: half
 * of a run on a core 4.4x slower (the 7c's A55) is 2.2 runs. So a worker on
 * a core r times slower than the fastest takes 1/(2r) of what is left, up to
 * a sixteenth, and the fastest keep halving: when every worker took fifths
 * on the 7c the two A76s stole an A55's tail in fifths too, and a decode
 * matmul took 148 us a call against 97 on the A76s alone (core/SCHED.md).
 * The same halves-to-sixteenths on an M4 Pro, where nothing can be pinned
 * so every worker took the one fraction: nine threads, one on an efficiency
 * core, prefill 209 -> 241 tok/s and level with eight threads, while
 * sixteenths on the eight alone cost decode 16%. A core the verdict calls
 * fast takes halves whatever its speed reads, so that the noise in a running
 * speed does not move its pieces. */
static void set_pieces(void) {
    for (int k = 0; k < g_pool.n; k++) {
        int c = g_pool.at[k];
        double r = c >= 0 && g_pool.slow[c] ? 2.0 / g_pool.speed[c] + 0.999 : 2;
        g_pool.frac[k] = (uint8_t)(r < 2 ? 2 : r > 16 ? 16 : r);
    }
}

/* From the verdict in g_pool.slow: with a slow core anywhere (or `pin`),
 * worker k goes on the k-th fastest core - the cores the verdict calls fast
 * first, so that the first `fast` workers are on them, each group fastest
 * first - and the fast count is the workers on cores that are not slow; with
 * none, every worker is unpinned and fast. One job on every worker, each
 * pinning itself. */
static int ahead(int a, int b) {   /* core a goes before core b */
    if (g_pool.slow[a] != g_pool.slow[b]) return g_pool.slow[b];
    return g_pool.speed[a] > g_pool.speed[b];
}

static void settle(int pin) {
    int n = g_pool.n, ncpu = g_pool.ncpu, order[PN_MAX_THREADS], any = pin;
    for (int c = 0; c < ncpu; c++) { order[c] = c; any |= g_pool.slow[c]; }
    for (int a = 1; a < ncpu; a++)
        for (int b = a; b > 0 && ahead(order[b], order[b - 1]); b--) {
            int t = order[b]; order[b] = order[b - 1]; order[b - 1] = t;
        }
    g_pool.pinned = any;
    g_pool.fast = 0;
    for (int k = 0; k < n; k++) {
        g_pool.at[k] = any ? order[k] : -1;
        if (!any || !g_pool.slow[order[k]]) g_pool.fast++;
    }
    set_pieces();
    pn_pool_run_named(pin_worker, NULL, n, "pin");
}

static void revise(double span) {
    int ncpu = g_pool.ncpu, same = 1, held = 1;
    uint8_t want[PN_MAX_THREADS];
    for (int c = 0; c < ncpu; c++) {
        double r = 1.0 / g_pool.speed[c];
        want[c] = g_pool.slow[c] ? r > PN_RANK_EQUAL : r >= PN_CAL_UNEQUAL;
        same &= want[c] == g_pool.slow[c];
        held &= want[c] == g_pool.pend[c];
    }
    double now = pn_time_ms();
    if (same) { g_pool.pend_jobs = 0; memcpy(g_pool.pend, g_pool.slow, (size_t)ncpu); return; }
    if (!held || !g_pool.pend_jobs) { g_pool.pend_t0 = now - span; g_pool.pend_jobs = 0; memcpy(g_pool.pend, want, (size_t)ncpu); }
    if (++g_pool.pend_jobs < PN_RANK_HOLD_JOBS || now - g_pool.pend_t0 < PN_RANK_HOLD) return;
    memcpy(g_pool.slow, want, (size_t)ncpu);
    g_pool.pend_jobs = 0;
    g_pool.verdict++;
    g_pool.revised++;
    settle(0);
    if (g_pool.stats) {
        fprintf(stderr, "pool: revised at %.0f ms, %.0f ms measured: %d fast of %d, %s;",
                pn_time_ms() - g_pool.t_start, g_pool.ranked_ms, g_pool.fast, g_pool.n,
                g_pool.pinned ? "pinned fastest first" : "not pinned");
        for (int c = 0; c < ncpu; c++) fprintf(stderr, " cpu%d %.2f", g_pool.cpus[c], g_pool.speed[c]);
        fprintf(stderr, "\n");
    }
}

/* After a measured job, on the calling thread, every worker done. */
static void rank_job(int nact, double span) {
    double rate[PN_MAX_THREADS], sr = 0, ss = 0;
    uint8_t on[PN_MAX_THREADS] = {0};   /* workers a core had */
    int m = 0;
    for (int w = 0; w < nact; w++) if (g_tally[w].core >= 0) on[g_tally[w].core]++;
    for (int w = 0; w < nact; w++) {
        const pn_tally *t = &g_tally[w];
        rate[w] = 0;
        if (t->core < 0 || on[t->core] > 1 || !t->items || t->ms < PN_RANK_MIN_MS || t->ms < span / 2) continue;
        rate[w] = t->items / t->ms;
        sr += rate[w];
        ss += g_pool.speed[t->core];
        m++;
    }
    if (m < 2) return;
    double per = sr / ss, top = 0;   /* the job's rate on a core of speed 1 */
    for (int w = 0; w < nact; w++) {
        if (rate[w] == 0) continue;
        const pn_tally *t = &g_tally[w];
        /* a core's first reading replaces the loop's number outright */
        double a = g_pool.read[t->core] ? t->ms / (t->ms + PN_RANK_TAU) : 1;
        g_pool.speed[t->core] += a * (rate[w] / per - g_pool.speed[t->core]);
        g_pool.read[t->core] = 1;
    }
    for (int c = 0; c < g_pool.ncpu; c++) if (g_pool.speed[c] > top) top = g_pool.speed[c];
    for (int c = 0; c < g_pool.ncpu; c++) g_pool.speed[c] /= top;
    g_pool.ranked_ms += span;
    g_pool.ranked_jobs++;
    if (g_pool.shuffle) {
        /* PN_RANK_SHUFFLE, for tests/detcheck.py: a different verdict after
         * every measured job, so a run moves its pins, pieces and fast count
         * hundreds of times and has to write the bits a still pool does */
        for (int c = 0; c < g_pool.ncpu; c++) g_pool.slow[c] = (c + g_pool.revised) % 3 == 0;
        g_pool.verdict++;
        g_pool.revised++;
        settle(0);
        return;
    }
    if (g_pool.pinned) set_pieces();
    revise(span);
}

/* Whether the running verdict has had a hold's worth of measured jobs to
 * look at and is not holding a new one, so that what the pool does next is
 * what it will keep doing. `pinfer bench` runs untimed chunks until it is:
 * on a Core 3 304 (1 P + 4 E, Windows 11) whose start called the cores
 * equal, the verdict changed at 215 ms, inside the timed prefill, and the
 * race it set off put a 1050 ms lap on the P-core alone into the timing
 * (core/SCHED.md, 2026-10-19, "the bench's prefill, settled"). Without a
 * running verdict there is nothing to wait for. */
int pn_pool_settled(void) {
    if (!g_pool.ranking || g_pool.shuffle) return 1;
    return g_pool.ranked_jobs >= PN_RANK_HOLD_JOBS && !g_pool.pend_jobs;
}

/* The fast workers' share of the pool's speed, by the speeds as they stand:
 * the most of a compute-bound job's rows the fast cores alone could hope to
 * be doing. 1 when nothing is pinned, every worker being fast. */
double pn_pool_fast_share(void) {
    double fast = 0, all = 0;
    for (int k = 0; k < g_pool.n; k++) {
        double s = g_pool.at[k] >= 0 ? g_pool.speed[g_pool.at[k]] : 1;
        all += s;
        if (k < g_pool.fast) fast += s;
    }
    return all > 0 ? fast / all : 1;
}

/* Run `fn` on the first `nact` workers. The rest see the generation move
 * and read from the word that they are not in it; the barrier counts only
 * the ones that are. A `timed` job is also a reading of the cores' speeds
 * (rank_job). */
static void run_job(pn_job_fn fn, void *ud, int nact, const char *name, int timed) {
    int n = g_pool.n;
    if (nact > n) nact = n;
    if (nact <= 1) { fn(ud, 0, 1); return; }

    int act = atomic_load_explicit(&g_pool.active, memory_order_relaxed);
    if (act && nact > act) set_active(nact < n ? nact : 0);   /* wake the ones this job wants */
    g_pool.fn = fn; g_pool.ud = ud;
    g_pool.timed = timed;
    g_pool.runs++;
    double t_run = g_pool.stats || timed ? pn_time_ms() : 0;
    atomic_store_explicit(&g_pool.done, 0, memory_order_relaxed);
    /* published under the mutex so a worker that has already committed to
     * cond_wait cannot miss the wakeup */
    pthread_mutex_lock(&g_pool.mu);
    uint64_t g = atomic_load_explicit(&g_pool.gen, memory_order_relaxed);
    atomic_store_explicit(&g_pool.gen, ((g >> 8) + 1) << 8 | (uint64_t)nact,
                          memory_order_release);
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    if (g_pool.stats) where_mark(0);
    if (timed) tally_begin(0);
    fn(ud, 0, nact);   /* the calling thread is worker 0 */
    if (timed) tally_end(0);

    pn_spin sp = {0};
    while (atomic_load_explicit(&g_pool.done, memory_order_acquire) < nact - 1
           && spin_on(&sp)) {}
    if (atomic_load_explicit(&g_pool.done, memory_order_acquire) < nact - 1) {
        pthread_mutex_lock(&g_pool.mu);
        while (atomic_load_explicit(&g_pool.done, memory_order_acquire) < nact - 1)
            pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
        pthread_mutex_unlock(&g_pool.mu);
    }
    double dt = t_run ? pn_time_ms() - t_run : 0;
    g_pool.timed = 0;
    if (timed) rank_job(nact, dt);
    if (g_pool.stats) {
        int i;
        for (i = 0; i < g_pool.nstat; i++)
            if (g_pool.stat[i].fn == fn && g_pool.stat[i].nact == nact && g_pool.stat[i].name == name) break;
        if (i == g_pool.nstat && i < 32) {
            g_pool.stat[i].fn = fn; g_pool.stat[i].name = name; g_pool.stat[i].nact = nact;
            g_pool.nstat++;
        }
        if (i < 32) { g_pool.stat[i].n++; g_pool.stat[i].ms += dt; }
    }
}

void pn_pool_run_named(pn_job_fn fn, void *ud, int nact, const char *name) {
    run_job(fn, ud, nact, name, 0);
}

/* A job that measures the cores as it runs: its items all cost the same,
 * nothing inside it waits on another worker, and it takes milliseconds
 * (core/forward.c's prompt-chunk matmul). */
void pn_pool_run_measured(pn_job_fn fn, void *ud, int nact, const char *name) {
    run_job(fn, ud, nact, name, g_pool.ranking);
}

void pn_pool_run_n(pn_job_fn fn, void *ud, int nact) { pn_pool_run_named(fn, ud, nact, ""); }

/* A job for everyone: the width's workers. */
void pn_pool_run_width(pn_job_fn fn, void *ud, const char *name) {
    pn_pool_run_named(fn, ud, pn_pool_width(), name);
}
void pn_pool_run(pn_job_fn fn, void *ud) { pn_pool_run_width(fn, ud, ""); }

/* A barrier inside one job, for a job in phases. Every worker is already
 * running it, so this is a counter and a spin with no dispatch around it,
 * which is what makes it cheaper than ending the job and starting another:
 * the condvar broadcast and the wakeups are pn_pool_run's, not this. The
 * last to arrive resets the count before it moves the generation on, so a
 * worker that leaves and reaches the next barrier first cannot be counted
 * twice. A worker that waits past the spin budget yields rather than parks:
 * a job's phases are microseconds, and parking is for the gaps between
 * jobs. */
void pn_pool_sync(int nth) {
    if (nth <= 1) return;
    int g = atomic_load_explicit(&g_pool.sync_gen, memory_order_acquire);
    if (atomic_fetch_add_explicit(&g_pool.sync_n, 1, memory_order_acq_rel) == nth - 1) {
        atomic_store_explicit(&g_pool.sync_n, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_pool.sync_gen, 1, memory_order_release);
        return;
    }
    pn_spin sp = {0};
    while (atomic_load_explicit(&g_pool.sync_gen, memory_order_acquire) == g)
        if (!spin_on(&sp)) pn_os_yield();
}

/* ----------------------------------------------------------- dealing -- */

/* A job's items are dealt, not divided. An even split finishes when the
 * slowest thread does, and on a board with fast and slow cores that is most
 * of the time: a Snapdragon 7c (two Cortex-A76, six A55) decoded every file
 * 1.7-2.4x faster on `-t 2` than on its eight cores, and an M4 Pro (eight
 * performance cores, four efficiency) 2.2x faster on `-t 8` than on twelve
 * (core/SCHED.md). Nothing here knows which core is which, or needs to: the
 * operating system moves the threads anyway (the 7c's Windows migrated eight
 * busy threads across all eight cores every few milliseconds), so a weight
 * measured per thread would be stale by the next matmul.
 *
 * Instead the items are cut into one contiguous run per thread, and a thread
 * takes from its own run half of what is left of it each time, down to
 * `grain` items (the backend's panel height on a matmul, so a row never
 * changes panel, which is what keeps the result bit-exact; see
 * pn_k_panel_rows). When its run is empty it takes from the others' runs the
 * same way. A fast thread so walks its own run in order, big pieces first,
 * which keeps the streaming pattern a decode reader wants, then eats the
 * slow threads' tails in pieces that halve, so the job ends within one small
 * piece of everyone finishing together. On a board whose cores are equal
 * each thread finds the others' runs empty and the cost is the few
 * compare-and-swaps of the halving: a Pi 5, four alternating pairs on the
 * all-q6_k qwen3.5-0.8b, decode 17.8-18.1 tok/s before and 17.9-18.1 after,
 * prefill 192-194 and 196-198; and the pieces end on the same rows whoever
 * takes them, so a run's result is one hash at every thread count where the
 * even split's was one per count (core/SCHED.md).
 *
 * The idea has names, for a reader who wants to look further. Taking a
 * fraction of what remains, so that pieces shrink geometrically and the job
 * ends within one small piece of everyone finishing, is guided
 * self-scheduling - OpenMP's schedule(guided) is the form most readers have
 * met: C. D. Polychronopoulos and D. J. Kuck, "Guided Self-Scheduling: A
 * Practical Scheduling Scheme for Parallel Supercomputers", IEEE
 * Transactions on Computers C-36(12), 1987, doi:10.1109/TC.1987.5009495.
 * Finishing one's own run first and then taking from the others' remainders
 * is work stealing: R. D. Blumofe and C. E. Leiserson, "Scheduling
 * Multithreaded Computations by Work Stealing", Journal of the ACM 46(5),
 * 1999, doi:10.1145/324133.324234 (openly readable at the DOI). What is
 * pinfer's own and in neither paper: the grain is the backend's panel
 * height, so a row never changes the panel that computes it, which is what
 * keeps the result one hash at every thread count; and the per-core
 * fraction 1/(2r) (calibrate, below) is the weighted form. */

void pn_deal_init(pn_deal *d, uint32_t n, uint32_t grain, int nth) {
    if (grain < 1) grain = 1;
    if (nth < 1) nth = 1;
    if (nth > PN_MAX_THREADS) nth = PN_MAX_THREADS;
    d->n = n; d->grain = grain; d->nth = nth;
    uint32_t per = (n + (uint32_t)nth - 1) / (uint32_t)nth;
    d->per = (per + grain - 1) / grain * grain;
    for (int i = 0; i < nth; i++)
        atomic_store_explicit(&d->next[i], d->per * (uint32_t)i, memory_order_relaxed);
}

static uint32_t deal_frac(int idx) { return g_pool.frac[idx] ? g_pool.frac[idx] : 2; }

int pn_deal_take(pn_deal *d, int idx, uint32_t *i0, uint32_t *i1) {
    uint32_t frac = deal_frac(idx);
    for (int k = 0; k < d->nth; k++) {
        int v = (idx + k) % d->nth;
        uint32_t end = d->per * (uint32_t)(v + 1);
        if (end > d->n) end = d->n;
        uint32_t cur = atomic_load_explicit(&d->next[v], memory_order_relaxed);
        while (cur < end) {
            uint32_t left = end - cur;
            uint32_t take = ((left + frac - 1) / frac + d->grain - 1) / d->grain * d->grain;
            if (take > left) take = left;
            if (atomic_compare_exchange_weak_explicit(&d->next[v], &cur, cur + take,
                                                      memory_order_acq_rel,
                                                      memory_order_relaxed)) {
                *i0 = cur; *i1 = cur + take;
                g_tally[idx].items += take;   /* the running verdict's count */
                return 1;
            }
        }
    }
    return 0;
}

/* The elementwise steps between matmuls - the activation function, the
 * residual adds, rmsnorm, rope, the cache write - are a couple of percent of
 * samples each, but a serial couple of percent costs as many times that in
 * wall clock as there are cores, and together they were the second biggest
 * thing in prefill until they moved onto the pool. */
typedef struct {
    void   (*fn)(void *ud, uint32_t i0, uint32_t i1);
    void    *ud;
    pn_deal  d;
} par_job;

static void par_worker(void *ud, int idx, int nth) {
    par_job *p = ud;
    (void)nth;
    uint32_t i0, i1;
    while (pn_deal_take(&p->d, idx, &i0, &i1)) p->fn(p->ud, i0, i1);
}

/* Below this much work the barrier costs more than it saves. `n` is the
 * number of splittable items and `work` what they cost, counted in float adds:
 * one add is about 0.55 ns on a Pi 5 core, and a parallel call costs about
 * 10 us whatever it holds (the cheapest measured at decode, a 3072-float add,
 * 12.9 us on four threads against 1.6 on one). So the floor is about 9 us of
 * adds. Most ops cost within 3x of an add per element and say so by their
 * size; the activations, whose element is a transcendental, count what they
 * cost (pn_swiglu, pn_geglu, pn_head_gate in core/forward.c).
 *
 * Counted as scalar ops instead, one floor could not be right for both kinds:
 * at 3072 a hidden-size add went to four threads for 13 us where one takes
 * 1.6, and raising it to 8192 or 16384 sent a 6656-wide GELU (72 us on one
 * core, 27 on four) back to one thread, +1.6% of decode on Spark-X2.5-1.7B.
 * In adds, 16384 against 3072: decode -1.0% on Llama-3.2-3B (three windows),
 * -0.1 to -0.9% on MiMo-9B, whose adds are 4096 wide, and flat on the files
 * whose decode splits only activations (backend/neon-dp/CLIMB.md, "The
 * prefill chunk and the parallel floor"). Measured on a Pi 5 only; a slower
 * core stretches both the dispatch and the adds, so the floor should move
 * less than either. */
#ifndef PN_PAR_MIN
#define PN_PAR_MIN 16384
#endif

static void par_run(uint32_t n, uint32_t grain, uint32_t work,
                    void (*fn)(void *, uint32_t, uint32_t), void *ud) {
    int nth = pn_pool_width();
    if (n < 2 || work < PN_PAR_MIN || nth <= 1) { fn(ud, 0, n); return; }
    par_job j = { .fn = fn, .ud = ud };
    pn_deal_init(&j.d, n, grain, nth);
    pn_pool_run_width(par_worker, &j, grain > 1 ? "parallel ew" : "parallel for");
}

void pn_parallel_for(uint32_t n, uint32_t work,
                     void (*fn)(void *, uint32_t, uint32_t), void *ud) {
    par_run(n, 1, work, fn, ud);
}

/* Elements are cut on PN_EW_GRAIN, wider than any backend's vector loop
 * steps (16 floats on avx512, 4 on neon), because a kernel's scalar tail
 * does not round like its vector lanes: a GELU's tanh is one polynomial in
 * the vector and libm's in the tail. Cut on an odd element, a cold prefill
 * and the same position re-forwarded alone on a warm request disagreed in
 * the last bit on every file (tests/detcheck.py, before this grain). */
void pn_parallel_ew(uint32_t n, uint32_t work,
                    void (*fn)(void *, uint32_t, uint32_t), void *ud) {
    par_run(n, PN_EW_GRAIN, work, fn, ud);
}

void pn_pool_stop(void) {
    if (!g_pool.n) return;
    /* What the pool measured and did, and what every job cost: the table a
     * new board is read from (core/SCHED.md). */
    if (g_pool.stats) {
        fprintf(stderr, "pool: %d fast of %d, %s, pieces 1/%u..1/%u\n", g_pool.fast, g_pool.n,
                g_pool.pinned ? "pinned fastest first" : "not pinned",
                g_pool.frac[0], g_pool.frac[g_pool.n - 1]);
        if (g_pool.ranking) {
            fprintf(stderr, "pool: ranked on %.0f ms of measured jobs, revised %d time%s;",
                    g_pool.ranked_ms, g_pool.revised, g_pool.revised == 1 ? "" : "s");
            for (int c = 0; c < g_pool.ncpu; c++)
                fprintf(stderr, " cpu%d %.2f", g_pool.cpus[c], g_pool.speed[c]);
            fprintf(stderr, "\n");
        }
        fprintf(stderr, "pool: %ld runs, %.1f ms since start\n", g_pool.runs,
                pn_time_ms() - g_pool.t_start);
        for (int i = 0; i < g_pool.nstat; i++)
            fprintf(stderr, "  %-22s nact %2d  n %7ld  %9.2f ms  %7.2f us/run\n",
                    g_pool.stat[i].name && *g_pool.stat[i].name ? g_pool.stat[i].name : "(unnamed)",
                    g_pool.stat[i].nact, g_pool.stat[i].n,
                    g_pool.stat[i].ms, g_pool.stat[i].ms * 1e3 / g_pool.stat[i].n);
    }
    pthread_mutex_lock(&g_pool.mu);
    g_pool.quit = 1;
    atomic_fetch_add_explicit(&g_pool.gen, (uint64_t)1 << 8, memory_order_release);
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_cond_broadcast(&g_pool.cv_park);
    pthread_mutex_unlock(&g_pool.mu);
    for (int i = 1; i < g_pool.n; i++) pthread_join(g_pool.th[i], NULL);
    free(g_pool.th);
    memset(&g_pool, 0, sizeof g_pool);
}

/* What the pool decided about its cores, at start and since, for `pinfer
 * bench --json`: so that a record shows whether a slower run was a different
 * decision or the same decision on a slower moment. */
void pn_pool_record_get(pn_pool_record *r) {
    r->start_fast = g_pool.n ? g_pool.start_fast : 1;
    r->start_pinned = g_pool.start_pinned;
    r->revised = g_pool.revised;
    r->ranking = g_pool.ranking;
    r->ranked_ms = g_pool.ranked_ms;
}
int pn_pool_core(int c, int *cpu, double *speed, int *slow) {
    if (c < 0 || c >= g_pool.ncpu) return 0;
    *cpu = g_pool.cpus[c]; *speed = g_pool.speed[c]; *slow = g_pool.slow[c];
    return 1;
}

/* Where the workers ran, which is what shows an operating system packing a
 * pool onto fewer cores than it has: on a Snapdragon X Elite twelve unpinned
 * workers each started jobs on the same four cores, and on those only, from
 * about 3 s into a run (core/SCHED.md, 2026-10-26). Under PN_POOL_STATS each
 * worker marks the core it starts a job on, the core numbered as the pool
 * numbers them (cpu numbers where nothing was timed), and decode's
 * sixteen-token line prints the counts. A mark is one bit of 64, so cores
 * past the 64th are not counted. */
static _Atomic uint64_t g_where[PN_MAX_THREADS];

static void where_mark(int id) {
    int cpu = pn_os_cpu_now(), c = g_pool.ncpu ? core_of(cpu) : cpu;
    if (c >= 0 && c < 64)
        atomic_fetch_or_explicit(&g_where[id], (uint64_t)1 << c, memory_order_relaxed);
}

void pn_pool_where(char *out, size_t n) {
    int cnt[64] = {0}, hi = g_pool.ncpu < 64 ? g_pool.ncpu : 64;
    for (int w = 0; w < g_pool.n; w++) {
        uint64_t m = atomic_exchange_explicit(&g_where[w], 0, memory_order_relaxed);
        for (int c = 0; c < 64; c++)
            if (m >> c & 1) { cnt[c]++; if (c >= hi) hi = c + 1; }
    }
    size_t at = 0;
    if (n) out[0] = 0;
    for (int c = 0; c < hi && at + 5 < n; c++) at += (size_t)snprintf(out + at, n - at, " %d", cnt[c]);
}
