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

typedef struct {
    pthread_t      *th;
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
    /* PN_POOL_STATS: every job's count and wall time by function and thread
     * count, printed when the pool stops (see pn_pool_stop). PN_POOL_PIN=0
     * or 1 overrules the calibration's verdict (calibrate). Both are read
     * once and are for finding out what a board does, like PN_GEMV_THREADS
     * (the decode readers) and PN_DECODE_THREADS (decode's other jobs, both
     * core/forward.c); none is a setting a user should need. */
    int             stats;
    long            runs;
    struct { pn_job_fn fn; const char *name; int nact; long n; double ms; } stat[32];
    int             nstat;
    double          t_start;
} pn_pool;

static pn_pool g_pool;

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
        g_pool.fn(g_pool.ud, id, nact);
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
    if (n > 1) calibrate(n);
}

int pn_pool_size(void) { return g_pool.n ? g_pool.n : 1; }
int pn_pool_fast(void) { return g_pool.n ? g_pool.fast : 1; }
int pn_pool_pinned(void) { return g_pool.pinned; }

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
 * after another and run the same short loop, the least of three timings
 * each. If the slowest core is within PN_CAL_UNEQUAL of the fastest the
 * cores are equal, the workers unpin, and the board runs as it always did,
 * the OS free to move threads off a core something else wants. Otherwise
 * worker k is pinned to the k-th fastest core, so that a job for k threads
 * runs on the k fastest and the dealing (pn_deal) shares what is left with
 * the rest. The timing is a few milliseconds once, run before the model is
 * read. Where the OS cannot pin (macOS) nothing is measured and nothing is
 * pinned. */
#define PN_CAL_UNEQUAL 1.3
#define PN_CAL_REPS    5

/* Eight independent fused multiply-add chains, enough to fill an
 * out-of-order core's FMA pipes, which is what the kernels do; an in-order
 * core shows its lower clock and issue width here as it does there. */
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
    int    ncpu, phase;         /* 0, 1: time every core; 2: pin in order; 3: unpin */
    int    cpus[PN_MAX_THREADS], order[PN_MAX_THREADS];
    double ms[2][PN_MAX_THREADS];
} cal_job;

static void cal_worker(void *ud, int idx, int nth) {
    cal_job *j = ud;
    if (j->phase < 2) {
        /* the second pass walks the cores from the other end, so a core is
         * timed by two different workers at two different moments */
        for (int k = idx; k < j->ncpu; k += nth) {
            int c = j->phase ? j->ncpu - 1 - k : k;
            pn_os_pin_self(j->cpus[c]);
            double best = 1e30;
            for (int r = 0; r < PN_CAL_REPS; r++) {
                double t = cal_loop();
                if (t < best) best = t;
            }
            j->ms[j->phase][c] = best;
        }
    } else if (j->phase == 2) {
        pn_os_pin_self(j->cpus[j->order[idx]]);
    } else {
        pn_os_pin_self(-1);
    }
}

/* Slow for real, or slow this time? A cluster of slow cores is slow in
 * every pass; a core that another process, or a hypervisor, was borrowing
 * is slow in one. Under WSL2 on a 9950X, whose sixteen cores are equal, one
 * pass named four or five of them 1.5-2x slower, a different set each run,
 * and the pins that followed cost SmolLM2-135M 5-10% of decode. Two passes
 * have to name the same set. */
static int cal_slow(const cal_job *j, int pass, int c) {
    double fastest = 1e30;
    for (int k = 0; k < j->ncpu; k++) if (j->ms[pass][k] < fastest) fastest = j->ms[pass][k];
    return j->ms[pass][c] >= fastest * PN_CAL_UNEQUAL;
}

static void calibrate(int n) {
    static cal_job j;
    const char *e = getenv("PN_POOL_PIN");
    int force = e ? atoi(e) : -1;           /* 0: never pin; 1: pin whatever the timings say */
    j.ncpu = pn_os_core_cpus(j.cpus, PN_MAX_THREADS);
    g_pool.fast = n;
    if (j.ncpu < n || force == 0) return;   /* nothing to pin to, or more workers than cores */
    for (j.phase = 0; j.phase < 2; j.phase++) pn_pool_run_named(cal_worker, &j, n, "calibrate");
    int nslow = 0, nslow1 = 0, agree = 1;
    for (int c = 0; c < j.ncpu; c++) {
        int s0 = cal_slow(&j, 0, c), s1 = cal_slow(&j, 1, c);
        if (s0 != s1) agree = 0;
        nslow += s0; nslow1 += s1;
    }
    if (g_pool.stats) {   /* each pass's own timings, so the counts can be read off them */
        for (int pass = 0; pass < 2; pass++) {
            fprintf(stderr, "pool: pass %d", pass + 1);
            for (int c = 0; c < j.ncpu; c++) fprintf(stderr, " cpu%d %.3f", j.cpus[c], j.ms[pass][c]);
            fprintf(stderr, " ms; %d slow\n", pass ? nslow1 : nslow);
        }
        fprintf(stderr, "pool: passes %s\n", agree ? "agree" : "disagree");
    }
    for (int c = 0; c < j.ncpu; c++)
        if (j.ms[1][c] < j.ms[0][c]) j.ms[0][c] = j.ms[1][c];   /* the least of both passes */
    /* the cores, fastest first */
    for (int c = 0; c < j.ncpu; c++) j.order[c] = c;
    for (int a = 1; a < j.ncpu; a++)
        for (int b = a; b > 0 && j.ms[0][j.order[b]] < j.ms[0][j.order[b - 1]]; b--) {
            int t = j.order[b]; j.order[b] = j.order[b - 1]; j.order[b - 1] = t;
        }
    double fastest = j.ms[0][j.order[0]], slowest = j.ms[0][j.order[j.ncpu - 1]];
    if ((!nslow || !agree) && force != 1) { j.phase = 3; pn_pool_run_named(cal_worker, &j, n, "calibrate"); return; }
    int fast = 0;
    while (fast < n && j.ms[0][j.order[fast]] < fastest * PN_CAL_UNEQUAL) fast++;
    g_pool.fast = fast;
    g_pool.pinned = 1;
    /* A slow core's first piece must not outlast a fast core's whole run:
     * half of a run on a core 4.4x slower (the 7c's A55) is 2.2 runs. So a
     * worker on a core r times slower than the fastest takes 1/(2r) of what
     * is left, up to a sixteenth, and the fastest keep halving: when every
     * worker took fifths on the 7c the two A76s stole an A55's tail in
     * fifths too, and a decode matmul took 148 us a call against 97 on the
     * A76s alone (core/SCHED.md). The same halves-to-sixteenths on an M4
     * Pro, where nothing can be pinned so every worker took the one
     * fraction: nine threads, one on an efficiency core, prefill 209 -> 241
     * tok/s and level with eight threads, while sixteenths on the eight
     * alone cost decode 16%. */
    (void)slowest;
    for (int k = 0; k < n; k++) {
        double r = 2.0 * j.ms[0][j.order[k]] / fastest + 0.999;
        g_pool.frac[k] = (uint8_t)(r < 2 ? 2 : r > 16 ? 16 : r);
    }
    j.phase = 2;
    pn_pool_run_named(cal_worker, &j, n, "calibrate");
}

/* Run `fn` on the first `nact` workers. The rest see the generation move
 * and read from the word that they are not in it; the barrier counts only
 * the ones that are. */
void pn_pool_run_named(pn_job_fn fn, void *ud, int nact, const char *name) {
    int n = g_pool.n;
    if (nact > n) nact = n;
    if (nact <= 1) { fn(ud, 0, 1); return; }

    int act = atomic_load_explicit(&g_pool.active, memory_order_relaxed);
    if (act && nact > act) set_active(nact < n ? nact : 0);   /* wake the ones this job wants */
    g_pool.fn = fn; g_pool.ud = ud;
    g_pool.runs++;
    double t_run = g_pool.stats ? pn_time_ms() : 0;
    atomic_store_explicit(&g_pool.done, 0, memory_order_relaxed);
    /* published under the mutex so a worker that has already committed to
     * cond_wait cannot miss the wakeup */
    pthread_mutex_lock(&g_pool.mu);
    uint64_t g = atomic_load_explicit(&g_pool.gen, memory_order_relaxed);
    atomic_store_explicit(&g_pool.gen, ((g >> 8) + 1) << 8 | (uint64_t)nact,
                          memory_order_release);
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    fn(ud, 0, nact);   /* the calling thread is worker 0 */

    pn_spin sp = {0};
    while (atomic_load_explicit(&g_pool.done, memory_order_acquire) < nact - 1
           && spin_on(&sp)) {}
    if (atomic_load_explicit(&g_pool.done, memory_order_acquire) < nact - 1) {
        pthread_mutex_lock(&g_pool.mu);
        while (atomic_load_explicit(&g_pool.done, memory_order_acquire) < nact - 1)
            pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
        pthread_mutex_unlock(&g_pool.mu);
    }
    if (g_pool.stats) {
        double dt = pn_time_ms() - t_run;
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
