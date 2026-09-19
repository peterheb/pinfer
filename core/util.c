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

/* What built this binary, so that one in the wild can say. The backend seam
 * is a build-time choice and so is the compiler, and the compiler moves the
 * kernels as much as the flags do: backend/neon-dp's inline-asm SDOT panel is
 * gated on gcc >= 14 and everything older gets the intrinsics instead, which
 * tests/isabench prices at 15.62 against 17.65 MAC/cycle. "Prefill is slow on
 * my Pi 5" and "which compiler built it" are therefore one question, and the
 * bench banner should not have to be asked twice. PN_BFLAGS is the backend's
 * code-generation flags exactly as the Makefile chose them; it is empty on
 * the ref backend, which asks for none. */
#define PN_STR_(x) #x
#define PN_STR(x)  PN_STR_(x)
#if defined(__clang__)
const char *pn_build_cc = "clang " PN_STR(__clang_major__) "."
                                   PN_STR(__clang_minor__) "."
                                   PN_STR(__clang_patchlevel__);
#elif defined(__GNUC__)
const char *pn_build_cc = "gcc " __VERSION__;
#else
const char *pn_build_cc = "unknown compiler";
#endif
const char *pn_build_flags = PN_BFLAGS;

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

/* One thread per physical core. The boards have no SMT, so there every
 * online CPU is a core; on a desktop with SMT, decode on every logical CPU
 * measured 41% slower than one thread per core (two readers of the same
 * weight stream fighting over one core's load ports), so the sibling threads
 * are left out. Linux exposes the topology; elsewhere the online count is
 * the answer. PN_THREADS overrides, which is how the thread sweeps in the
 * README are produced without rebuilding. */
static int physical_cores(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
#ifdef __linux__
    int seen[4096], nseen = 0;
    for (long c = 0; c < n && c < 4096; c++) {
        char path[96];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%ld/topology/core_id", c);
        FILE *f = fopen(path, "r");
        if (!f) return (int)n;
        int id = -1;
        if (fscanf(f, "%d", &id) != 1) { fclose(f); return (int)n; }
        fclose(f);
        int dup = 0;
        for (int i = 0; i < nseen; i++) if (seen[i] == id) { dup = 1; break; }
        if (!dup) seen[nseen++] = id;
    }
    if (nseen > 0) return nseen;
#endif
    return (int)n;
}

int pn_nthreads(void) {
    if (g_nthreads > 0) return g_nthreads;
    const char *e = getenv("PN_THREADS");
    if (e) { g_nthreads = atoi(e); if (g_nthreads > 0) return g_nthreads; }
    g_nthreads = physical_cores();
    return g_nthreads;
}

void pn_set_nthreads(int n) { if (n > 0) g_nthreads = n; }

/* Exactly one .pnf in ./models or ./ means the user can leave it out.
 * Ambiguity is an error rather than a guess: picking one of two model files
 * for someone is the kind of help that wastes an afternoon. */
const char *pn_find_model(void) {
    static char found[1024];
    char list[2048] = "";
    size_t at = 0;
    const char *dirs[] = { "models", "." };
    int n = 0, in = 0;
    for (int d = 0; d < 2 && n == 0; d++) {
        in = d;
        DIR *dp = opendir(dirs[d]);
        if (!dp) continue;
        struct dirent *e;
        while ((e = readdir(dp))) {
            const char *dot = strrchr(e->d_name, '.');
            if (!dot || strcmp(dot, ".pnf")) continue;
            if (++n == 1) snprintf(found, sizeof found, "%s/%s", dirs[d], e->d_name);
            /* the names too, because "say which one" without saying what the
             * choices are is a directory listing away from being useful */
            if (at < sizeof list - 1)
                at += (size_t)snprintf(list + at, sizeof list - at, "%s%s",
                                       n > 1 ? " " : "", e->d_name);
            if (at >= sizeof list) at = sizeof list - 1;
        }
        closedir(dp);
    }
    if (n == 1) return found;
    if (n > 1) pn_die("several .pnf files in %s - say which one: %s", dirs[in], list);
    return NULL;
}
