/* The handful of things every other file needs: dying, allocating, the clock,
 * how many threads, and finding the model file when the user did not say. */
#include "pinfer.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <dirent.h>

const char *pn_backend_name = PN_BACKEND;

void pn_die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fputs("pinfer: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

/* 64-byte aligned because every scratch buffer is read by vector loads and a
 * misaligned first row costs one split access per pass over it; zeroed because
 * the attention accumulator and the conv carry are both read before they are
 * first written. */
void *pn_alloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, (n + 63) & ~(size_t)63)) pn_die("out of memory (%zu)", n);
    memset(p, 0, n);
    return p;
}

double pn_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int g_nthreads = 0;

/* The boards this runs on have no SMT, so every online CPU is one real core.
 * PN_THREADS overrides, which is how the thread sweeps in the README are
 * produced without rebuilding. */
int pn_nthreads(void) {
    if (g_nthreads > 0) return g_nthreads;
    const char *e = getenv("PN_THREADS");
    if (e) { g_nthreads = atoi(e); if (g_nthreads > 0) return g_nthreads; }
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    g_nthreads = n > 0 ? (int)n : 1;
    return g_nthreads;
}

void pn_set_nthreads(int n) { if (n > 0) g_nthreads = n; }

/* Exactly one .pnf in ./models or ./ means the user can leave it out.
 * Ambiguity is an error rather than a guess: picking one of two model files
 * for someone is the kind of help that wastes an afternoon. */
const char *pn_find_model(void) {
    static char found[1024];
    const char *dirs[] = { "models", "." };
    int n = 0;
    for (int d = 0; d < 2 && n == 0; d++) {
        DIR *dp = opendir(dirs[d]);
        if (!dp) continue;
        struct dirent *e;
        while ((e = readdir(dp))) {
            const char *dot = strrchr(e->d_name, '.');
            if (!dot || strcmp(dot, ".pnf")) continue;
            if (++n == 1) snprintf(found, sizeof found, "%s/%s", dirs[d], e->d_name);
        }
        closedir(dp);
    }
    if (n == 1) return found;
    if (n > 1) pn_die("several .pnf files here - say which one");
    return NULL;
}
