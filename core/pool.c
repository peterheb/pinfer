/* The thread pool.
 *
 * A decode step fires a few hundred jobs - four or five matmuls and an
 * attention pass for each layer - and every one of them ends in a barrier.
 * Parking the workers on a condition variable costs a futex round trip each
 * time, which at this granularity is a real fraction of the step. So workers
 * spin on a generation counter first and only fall back to the condvar once
 * they have waited long enough that the model is probably idle between turns,
 * where burning every core would be worse than one wakeup.
 *
 * Nothing here is Linux-specific: pthreads, C11 atomics, and one pause
 * instruction that is optional.
 */
#include "pinfer.h"

#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>

/* How many polls "long enough" is. The longest wait inside a step is a decode
 * matmul that runs on fewer readers than the pool has workers: the rest are
 * idle for all of it, 0.2 to 3 ms on a Pi 4, and one that has parked costs
 * the next op a futex wake. A poll is 3.9 ns on a Pi 4's A72 and 3.6 on a
 * Pi 3's A53, so this is about 4 ms on either. At 20000 polls (78 us)
 * LFM2.5-350M at two readers of four lost 4-6% of its decode token to the
 * wakes on the Pi 4B, and on the Pi 3 the long spin is 0.4-6% faster at every
 * reader count. The price is heat, since an idle core spins instead of
 * parking: over 17 minutes of decode a heatsinked Pi 3 ran 6 C warmer at two
 * readers of four, and 1 C warmer than the short spin at four, at the three
 * it reads with (backend/neon/CLIMB.md, R2 and the A53 verification). */
#ifndef PN_POOL_SPIN
#define PN_POOL_SPIN 1000000
#endif

/* A hint to the core that this is a spin loop, so it can let the other SMT
 * thread run and drop out of the loop more cheaply. Absent on targets that
 * have no such instruction, where the spin is merely a spin. */
static inline void cpu_relax(void) {
#if defined(__aarch64__) || defined(__arm__)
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
    pn_job_fn       fn;
    void           *ud;
    int             nact;       /* workers this job actually wants */
    _Atomic int     gen, done;
    int             quit;
} pn_pool;

static pn_pool g_pool;

static void *pool_worker(void *arg) {
    long id = (long)arg;
    int seen = 0;
    for (;;) {
        int g;
        for (int i = 0; i < PN_POOL_SPIN; i++) {
            g = atomic_load_explicit(&g_pool.gen, memory_order_acquire);
            if (g != seen) goto have_work;
            cpu_relax();
        }
        pthread_mutex_lock(&g_pool.mu);
        while ((g = atomic_load_explicit(&g_pool.gen, memory_order_acquire)) == seen
               && !g_pool.quit)
            pthread_cond_wait(&g_pool.cv_work, &g_pool.mu);
        pthread_mutex_unlock(&g_pool.mu);
        if (g_pool.quit) return NULL;
have_work:
        seen = g;
        if (g_pool.quit) return NULL;   /* pn_pool_stop bumps gen too */
        if (id < g_pool.nact) g_pool.fn(g_pool.ud, (int)id, g_pool.nact);
        if (atomic_fetch_add_explicit(&g_pool.done, 1, memory_order_acq_rel)
                == g_pool.n - 2) {
            pthread_mutex_lock(&g_pool.mu);
            pthread_cond_signal(&g_pool.cv_done);
            pthread_mutex_unlock(&g_pool.mu);
        }
    }
}

void pn_pool_start(int n) {
    if (g_pool.n) return;
    if (n < 1) n = 1;
    g_pool.n = n;
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_work, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    g_pool.th = pn_alloc((size_t)n * sizeof(pthread_t));
    for (long i = 1; i < n; i++)
        pthread_create(&g_pool.th[i], NULL, pool_worker, (void *)i);
}

int pn_pool_size(void) { return g_pool.n ? g_pool.n : 1; }

/* Run `fn` on the first `nact` workers. The rest still pass through the
 * generation bump so the barrier stays a single atomic counter rather than
 * something that has to know which workers were invited. */
void pn_pool_run_n(pn_job_fn fn, void *ud, int nact) {
    int n = g_pool.n;
    if (nact > n) nact = n;
    if (nact < 1) nact = 1;
    if (n <= 1) { fn(ud, 0, 1); return; }

    g_pool.fn = fn; g_pool.ud = ud; g_pool.nact = nact;
    atomic_store_explicit(&g_pool.done, 0, memory_order_relaxed);
    /* published under the mutex so a worker that has already committed to
     * cond_wait cannot miss the wakeup */
    pthread_mutex_lock(&g_pool.mu);
    atomic_fetch_add_explicit(&g_pool.gen, 1, memory_order_release);
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    fn(ud, 0, nact);   /* the calling thread is worker 0 */

    for (int i = 0; i < PN_POOL_SPIN; i++) {
        if (atomic_load_explicit(&g_pool.done, memory_order_acquire) >= n - 1) return;
        cpu_relax();
    }
    pthread_mutex_lock(&g_pool.mu);
    while (atomic_load_explicit(&g_pool.done, memory_order_acquire) < n - 1)
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    pthread_mutex_unlock(&g_pool.mu);
}

void pn_pool_run(pn_job_fn fn, void *ud) { pn_pool_run_n(fn, ud, g_pool.n); }

/* The elementwise steps between matmuls - the activation function, the
 * residual adds, rmsnorm, rope, the cache write - are a couple of percent of
 * samples each, but a serial couple of percent costs as many times that in
 * wall clock as there are cores, and together they were the second biggest
 * thing in prefill until they moved onto the pool. */
typedef struct {
    void   (*fn)(void *ud, uint32_t i0, uint32_t i1);
    void    *ud;
    uint32_t n;
} par_job;

static void par_worker(void *ud, int idx, int nth) {
    par_job *p = ud;
    uint32_t per = (p->n + (uint32_t)nth - 1) / (uint32_t)nth;
    uint32_t i0 = per * (uint32_t)idx, i1 = i0 + per;
    if (i1 > p->n) i1 = p->n;
    if (i0 < i1) p->fn(p->ud, i0, i1);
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

void pn_parallel_for(uint32_t n, uint32_t work,
                     void (*fn)(void *, uint32_t, uint32_t), void *ud) {
    if (n < 2 || work < PN_PAR_MIN || g_pool.n <= 1) { fn(ud, 0, n); return; }
    par_job j = { fn, ud, n };
    pn_pool_run(par_worker, &j);
}

void pn_pool_stop(void) {
    if (!g_pool.n) return;
    pthread_mutex_lock(&g_pool.mu);
    g_pool.quit = 1;
    atomic_fetch_add_explicit(&g_pool.gen, 1, memory_order_release);
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);
    for (int i = 1; i < g_pool.n; i++) pthread_join(g_pool.th[i], NULL);
    free(g_pool.th);
    memset(&g_pool, 0, sizeof g_pool);
}
