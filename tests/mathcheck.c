/* core/libm.h computes the same bits on every machine.
 *
 * That is the whole reason it exists (its own comment has the C libraries'
 * disagreements), so this checks it directly. Each function goes over a
 * fixed set of inputs, every result is folded into one digest, and the
 * digest is held to the one a Linux build computed. A platform, compiler or
 * flag that rounds one result differently fails here, before it moves a
 * logit. A NaN is folded as one value: no caller looks at a NaN's payload.
 *
 *   tests/mathcheck              the digests and the special values
 *   tests/mathcheck --all [N]    every float through the float functions on
 *                                N threads (default 8), counted against long
 *                                double where it is wider than double (x86's
 *                                is; a minute on 16 threads of a 9950X), and
 *                                against this C library's own expf, logf and
 *                                tanhf: the counts core/libm.h quotes
 */
#include "libm.h"

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint64_t dbits(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static float bits_f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static double bits_d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }

/* FNV-1a over the result's bytes */
static uint64_t fold(uint64_t h, uint64_t v, int bytes) {
    for (int i = 0; i < bytes; i++) { h ^= (v >> (8 * i)) & 0xff; h *= 0x100000001b3u; }
    return h;
}
#define FNV0 0xcbf29ce484222325u
static uint64_t fold_f(uint64_t h, float f) { return fold(h, f != f ? 0x7fc00000u : fbits(f), 4); }
static uint64_t fold_d(uint64_t h, double d) { return fold(h, d != d ? 0x7ff8000000000000u : dbits(d), 8); }

/* xorshift64*, so every machine draws the same doubles */
static uint64_t rng = 0x9e3779b97f4a7c15u;
static uint64_t next(void) {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return rng * 0x2545f4914f6cdd1du;
}

typedef struct { const char *name; uint64_t got, want; } digest;

static int bad;

static void expect_f(const char *what, float got, float want) {
    if (fbits(got) == fbits(want) || (got != got && want != want)) return;
    printf("  FAIL %s = %a, want %a\n", what, (double)got, (double)want);
    bad++;
}
static void expect_d(const char *what, double got, double want) {
    if (dbits(got) == dbits(want) || (got != got && want != want)) return;
    printf("  FAIL %s = %a, want %a\n", what, got, want);
    bad++;
}

static void specials(void) {
    expect_d("exp(0)", pn_exp(0.0), 1.0);
    expect_d("exp(-0)", pn_exp(-0.0), 1.0);
    expect_d("exp(1)", pn_exp(1.0), 0x1.5bf0a8b145769p+1);
    expect_d("exp(inf)", pn_exp(INFINITY), INFINITY);
    expect_d("exp(-inf)", pn_exp(-INFINITY), 0.0);
    expect_d("exp(nan)", pn_exp(NAN), NAN);
    expect_d("exp(710)", pn_exp(710.0), INFINITY);
    expect_d("exp(-745.13)", pn_exp(-745.13), 0x1p-1074);      /* the smallest subnormal */
    expect_d("exp(-745.14)", pn_exp(-745.14), 0.0);
    expect_d("log(1)", pn_log(1.0), 0.0);
    expect_d("log(2)", pn_log(2.0), 0x1.62e42fefa39efp-1);
    expect_d("log(0)", pn_log(0.0), -INFINITY);
    expect_d("log(-0)", pn_log(-0.0), -INFINITY);
    expect_d("log(-1)", pn_log(-1.0), NAN);
    expect_d("log(inf)", pn_log(INFINITY), INFINITY);
    expect_d("log(nan)", pn_log(NAN), NAN);
    expect_d("log(2^-1074)", pn_log(0x1p-1074), -0x1.74385446d71c3p+9);
    expect_f("expf(0)", pn_expf(0.0f), 1.0f);
    expect_f("expf(89)", pn_expf(89.0f), INFINITY);
    expect_f("expf(-104)", pn_expf(-104.0f), 0.0f);
    expect_f("logf(1)", pn_logf(1.0f), 0.0f);
    expect_f("logf(0)", pn_logf(0.0f), -INFINITY);
    expect_f("tanhf(-0)", pn_tanhf(-0.0f), -0.0f);
    expect_f("tanhf(1e-30)", pn_tanhf(1e-30f), 1e-30f);
    expect_f("tanhf(10)", pn_tanhf(10.0f), 1.0f);
    expect_f("tanhf(inf)", pn_tanhf(INFINITY), 1.0f);
    expect_f("tanhf(-inf)", pn_tanhf(-INFINITY), -1.0f);
    expect_f("tanhf(nan)", pn_tanhf(NAN), NAN);
}

/* ------------------------------------------------------------ --all --- */

typedef float (*fn_f)(float);
static float lib_expf(float x) { return expf(x); }
static float lib_logf(float x) { return logf(x); }
static float lib_tanhf(float x) { return tanhf(x); }
static float ld_expf(float x) { return (float)expl((long double)x); }
static float ld_logf(float x) { return (float)logl((long double)x); }
static float ld_tanhf(float x) { return (float)tanhl((long double)x); }

typedef struct {
    fn_f ours, lib, ref;
    uint64_t lo, hi;                        /* bit patterns [lo, hi) */
    uint64_t n, off_ref, off_lib, lib_off_ref, worst;
} sweep;

/* ulps between two floats of one sign or across zero, by their order */
static int64_t ord(float f) { int32_t i = (int32_t)fbits(f); return i < 0 ? (int64_t)INT32_MIN - i : i; }

static void *sweep_run(void *arg) {
    sweep *s = arg;
    for (uint64_t u = s->lo; u < s->hi; u++) {
        float x = bits_f((uint32_t)u);
        if (x != x) continue;
        float a = s->ours(x), b = s->lib(x);
        s->n++;
        if (fbits(a) != fbits(b) && !(a != a && b != b)) s->off_lib++;
        if (s->ref) {
            float c = s->ref(x);
            if (fbits(a) != fbits(c) && !(a != a && c != c)) {
                s->off_ref++;
                int64_t d = ord(a) - ord(c);
                if (d < 0) d = -d;
                if ((uint64_t)d > s->worst) s->worst = (uint64_t)d;
            }
            if (fbits(b) != fbits(c) && !(b != b && c != c)) s->lib_off_ref++;
        }
    }
    return NULL;
}

static void all(const char *name, fn_f ours, fn_f lib, fn_f ref, int nt) {
    sweep s[64];
    pthread_t th[64];
    uint64_t step = (1ull << 32) / (uint64_t)nt;
    for (int i = 0; i < nt; i++) {
        s[i] = (sweep){ ours, lib, ref, step * (uint64_t)i, i == nt - 1 ? 1ull << 32 : step * (uint64_t)(i + 1), 0, 0, 0, 0, 0 };
        pthread_create(&th[i], NULL, sweep_run, &s[i]);
    }
    uint64_t n = 0, off_ref = 0, off_lib = 0, lib_off_ref = 0, worst = 0;
    for (int i = 0; i < nt; i++) {
        pthread_join(th[i], NULL);
        n += s[i].n; off_ref += s[i].off_ref; off_lib += s[i].off_lib;
        lib_off_ref += s[i].lib_off_ref;
        if (s[i].worst > worst) worst = s[i].worst;
    }
    if (ref)
        printf("%-6s %llu floats: %llu not the correctly rounded value (at most %llu ulp off); "
               "this C library's %llu; the two differ on %llu\n", name, (unsigned long long)n,
               (unsigned long long)off_ref, (unsigned long long)worst,
               (unsigned long long)lib_off_ref, (unsigned long long)off_lib);
    else
        printf("%-6s %llu floats: differs from this C library's on %llu\n", name,
               (unsigned long long)n, (unsigned long long)off_lib);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--all")) {
        int nt = argc > 2 ? atoi(argv[2]) : 8;
        if (nt < 1) nt = 1;
        if (nt > 64) nt = 64;
        int wide = LDBL_MANT_DIG > DBL_MANT_DIG;
        if (!wide) printf("long double is no wider than double here: against this C library only\n");
        all("expf", pn_expf, lib_expf, wide ? ld_expf : NULL, nt);
        all("logf", pn_logf, lib_logf, wide ? ld_logf : NULL, nt);
        all("tanhf", pn_tanhf, lib_tanhf, wide ? ld_tanhf : NULL, nt);
        return 0;
    }

    specials();

    /* every 257th float, NaNs, infinities and subnormals among them; and
     * doubles from rng: exp's across where it overflows and where it goes
     * subnormal, log's from every exponent */
    digest d[5] = {
        { "expf",  FNV0, 0xfd4e8db8a6e62eb9u },
        { "logf",  FNV0, 0xae72caa84d2702eau },
        { "tanhf", FNV0, 0x0bf782ac1cba9abbu },
        { "exp",   FNV0, 0x0c9a4d5ac9f3ec1au },
        { "log",   FNV0, 0xed73eb10c863be8cu },
    };
    uint32_t nf = 0;
    for (uint64_t u = 0; u < (1ull << 32); u += 257, nf++) {
        float x = bits_f((uint32_t)u);
        d[0].got = fold_f(d[0].got, pn_expf(x));
        d[1].got = fold_f(d[1].got, pn_logf(x));
        d[2].got = fold_f(d[2].got, pn_tanhf(x));
    }
    const uint32_t nd = 1u << 22;
    for (uint32_t i = 0; i < nd; i++) {
        double x = -760.0 + 1480.0 * (double)(next() >> 11) * 0x1p-53;
        d[3].got = fold_d(d[3].got, pn_exp(x));
        d[4].got = fold_d(d[4].got, pn_log(bits_d(next() >> 1)));
    }
    for (int i = 0; i < 5; i++) {
        int ok = d[i].got == d[i].want;
        if (!ok) bad++;
        printf("%-6s %u %s: digest %016llx %s\n", d[i].name, i < 3 ? nf : nd,
               i < 3 ? "floats" : "doubles", (unsigned long long)d[i].got,
               ok ? "ok" : "FAIL, not the Linux build's");
    }
    printf("%s: %d failures\n", bad ? "FAIL" : "ok", bad);
    return bad != 0;
}
