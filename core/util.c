/* The handful of things every other file needs: dying, the build banner, how
 * many threads, and finding the model file when the user did not say.
 * Allocating and the clock are the operating system's (core/os_*.c). */
#include "pinfer.h"
#include "os.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <dirent.h>
#include <stdint.h>
#include <errno.h>
#include <limits.h>
#include <math.h>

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

size_t pn_size_add(size_t a, size_t b, const char *what) {
    if (b > SIZE_MAX - a) pn_die("%s size overflows", what);
    return a + b;
}

size_t pn_size_mul(size_t a, size_t b, const char *what) {
    if (a && b > SIZE_MAX / a) pn_die("%s size overflows", what);
    return a * b;
}

static int g_nthreads = 0;

/* One thread per physical core. The boards have no SMT, so there every
 * online CPU is a core; on a desktop with SMT, decode on every logical CPU
 * measured 41% slower than one thread per core (two readers of the same
 * weight stream fighting over one core's load ports), so the sibling threads
 * are left out (pn_os_cores). PN_THREADS overrides, which is how the thread sweeps in the
 * README are produced without rebuilding. */
int pn_nthreads(void) {
    if (g_nthreads > 0) return g_nthreads;
    const char *e = getenv("PN_THREADS");
    if (e && *e) return g_nthreads = pn_arg_threads("PN_THREADS", e);
    g_nthreads = pn_os_cores();
    return g_nthreads;
}

void pn_set_nthreads(int n) { if (n > 0) g_nthreads = n; }

long pn_arg_int(const char *flag, const char *s, long lo, long hi) {
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (end == s || *end || errno == ERANGE)
        pn_die("%s takes a whole number, not '%s'", flag, s);
    if (v < lo || v > hi) {
        if (hi >= INT_MAX) pn_die("%s %ld: it is at least %ld", flag, v, lo);
        pn_die("%s %ld is outside %ld..%ld", flag, v, lo, hi);
    }
    return v;
}

double pn_arg_float(const char *flag, const char *s, double lo, double hi) {
    char *end;
    errno = 0;
    double v = strtod(s, &end);
    if (end == s || *end || errno == ERANGE || !isfinite(v))
        pn_die("%s takes a number, not '%s'", flag, s);
    if (v < lo || v > hi) {
        if (hi == HUGE_VAL) pn_die("%s %g: it is at least %g", flag, v, lo);
        pn_die("%s %g is outside %g..%g", flag, v, lo, hi);
    }
    return v;
}

/* More threads than cpus only queue behind each other, and the pool's
 * workers spin at every barrier, so each extra one costs the others time. */
int pn_arg_threads(const char *flag, const char *s) {
    long n = pn_arg_int(flag, s, 1, LONG_MAX);
    int cpus = pn_os_cpus();
    if (n > cpus) pn_die("%s %ld: this machine gives pinfer %d cpus", flag, n, cpus);
    return (int)n;
}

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
