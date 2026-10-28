/* exp, log and tanh: the engine's own, so that every platform computes the
 * same bits.
 *
 * The C libraries round these differently in the last bit. On the inputs
 * the engine gives them, the x64 .exe's C runtime (UCRT) and glibc disagree
 * on 0.07% of expf, 0.50% of exp, 0.016% of logf and 1.6% of tanhf, and
 * one sigmoid gate on a layer's attention is enough to move every logit
 * after it (README, the Windows build).
 *
 * Each is computed in double, and every product that meets a sum is written
 * as an fma. Under -ffp-contract=fast, which every backend's build but
 * neon-dp's uses, a compiler may fuse any a * b + c it is not told about, and
 * gcc and clang do not fuse the same ones. fma is one instruction wherever a
 * tuned backend builds (AArch64, and x86-64 with -mfma); elsewhere it is
 * libm's, which C requires to round once.
 *
 * The float versions round the double once. That is the correctly rounded
 * float except where the exact value lies within a few double ulps of the
 * midpoint between two floats: tests/mathcheck --all counts those.
 */
#ifndef PN_LIBM_H
#define PN_LIBM_H

#include <math.h>
#include <stdint.h>
#include <string.h>

/* ln2 in two parts, fdlibm's: HI has its low 21 bits zero, so that e times
 * it is exact for any exponent e a double has, and LO is the rest. */
#define PN_LN2_HI 0x1.62e42feep-1
#define PN_LN2_LO 0x1.a39ef35793c76p-33

/* (e^r - 1) / r on |r| <= ln2/2, for pn_tanhf's small arguments: the Taylor
 * series 1 + r/2! + ... + r^12/13!, whose first term left out is under 2^-56
 * of e^r there. The 1/n! are the coefficients, so there is no fit to trust. */
static inline double pn_expm1_r(double r) {
    double p = 0x1.6124613a86d09p-33;       /* 1/13! */
    p = fma(p, r, 0x1.1eed8eff8d898p-29);   /* 1/12! */
    p = fma(p, r, 0x1.ae64567f544e4p-26);   /* 1/11! */
    p = fma(p, r, 0x1.27e4fb7789f5cp-22);   /* 1/10! */
    p = fma(p, r, 0x1.71de3a556c734p-19);   /* 1/9!  */
    p = fma(p, r, 0x1.a01a01a01a01ap-16);   /* 1/8!  */
    p = fma(p, r, 0x1.a01a01a01a01ap-13);   /* 1/7!  */
    p = fma(p, r, 0x1.6c16c16c16c17p-10);   /* 1/6!  */
    p = fma(p, r, 0x1.1111111111111p-7);    /* 1/5!  */
    p = fma(p, r, 0x1.5555555555555p-5);    /* 1/4!  */
    p = fma(p, r, 0x1.5555555555555p-3);    /* 1/3!  */
    p = fma(p, r, 0.5);
    return fma(p, r, 1.0);
}

/* 2^n as a double, for n in [-1022, 1023] */
static inline double pn_pow2i(int n) {
    uint64_t u = (uint64_t)(n + 1023) << 52;
    double d;
    memcpy(&d, &u, sizeof d);
    return d;
}

/* x = (64 n + j) ln2/64 + r, |r| <= ln2/128, and e^x = 2^n 2^(j/64) e^r: the
 * 2^(j/64) from the table, e^r from its Taylor series to r^5/5!, whose first
 * term left out is under 2^-54 of it (Tang's method). Within 1.3 ulp. The
 * series alone, to r^13 on |r| <= ln2/2 with no table, rounds to float as
 * well, and took 13.2 ns an element of a vocabulary-long loop on a Pi 5 core
 * where this takes 8.2 and glibc's expf 6.8 (README, the Windows build): the
 * log-probabilities and ppl run one over every token of the vocabulary. */
static const double pn_exp2_64[64] = {
    0x1.0000000000000p+0, 0x1.02c9a3e778061p+0, 0x1.059b0d3158574p+0, 0x1.0874518759bc8p+0,
    0x1.0b5586cf9890fp+0, 0x1.0e3ec32d3d1a2p+0, 0x1.11301d0125b51p+0, 0x1.1429aaea92de0p+0,
    0x1.172b83c7d517bp+0, 0x1.1a35beb6fcb75p+0, 0x1.1d4873168b9aap+0, 0x1.2063b88628cd6p+0,
    0x1.2387a6e756238p+0, 0x1.26b4565e27cddp+0, 0x1.29e9df51fdee1p+0, 0x1.2d285a6e4030bp+0,
    0x1.306fe0a31b715p+0, 0x1.33c08b26416ffp+0, 0x1.371a7373aa9cbp+0, 0x1.3a7db34e59ff7p+0,
    0x1.3dea64c123422p+0, 0x1.4160a21f72e2ap+0, 0x1.44e086061892dp+0, 0x1.486a2b5c13cd0p+0,
    0x1.4bfdad5362a27p+0, 0x1.4f9b2769d2ca7p+0, 0x1.5342b569d4f82p+0, 0x1.56f4736b527dap+0,
    0x1.5ab07dd485429p+0, 0x1.5e76f15ad2148p+0, 0x1.6247eb03a5585p+0, 0x1.6623882552225p+0,
    0x1.6a09e667f3bcdp+0, 0x1.6dfb23c651a2fp+0, 0x1.71f75e8ec5f74p+0, 0x1.75feb564267c9p+0,
    0x1.7a11473eb0187p+0, 0x1.7e2f336cf4e62p+0, 0x1.82589994cce13p+0, 0x1.868d99b4492edp+0,
    0x1.8ace5422aa0dbp+0, 0x1.8f1ae99157736p+0, 0x1.93737b0cdc5e5p+0, 0x1.97d829fde4e50p+0,
    0x1.9c49182a3f090p+0, 0x1.a0c667b5de565p+0, 0x1.a5503b23e255dp+0, 0x1.a9e6b5579fdbfp+0,
    0x1.ae89f995ad3adp+0, 0x1.b33a2b84f15fbp+0, 0x1.b7f76f2fb5e47p+0, 0x1.bcc1e904bc1d2p+0,
    0x1.c199bdd85529cp+0, 0x1.c67f12e57d14bp+0, 0x1.cb720dcef9069p+0, 0x1.d072d4a07897cp+0,
    0x1.d5818dcfba487p+0, 0x1.da9e603db3285p+0, 0x1.dfc97337b9b5fp+0, 0x1.e502ee78b3ff6p+0,
    0x1.ea4afa2a490dap+0, 0x1.efa1bee615a27p+0, 0x1.f50765b6e4540p+0, 0x1.fa7c1819e90d8p+0,
};

static inline double pn_exp(double x) {
    if (!(fabs(x) < 708.0)) {                       /* where 2^n leaves the normals */
        if (x != x) return x;
        if (x > 709.782712893384) return INFINITY;  /* past log(DBL_MAX) */
        if (x < -745.1332191019412) return 0.0;     /* under half 2^-1074 */
    }
    double k = rint(x * 0x1.71547652b82fep+6);      /* x 64/ln2 */
    double r = fma(k, -0x1.62e42fec00000p-7, x);    /* ln2/64 in two parts, */
    r = fma(k, -0x1.d1cf79abc9e3bp-38, r);          /* HI's low 22 bits zero */
    double p = 0x1.1111111111111p-7;                /* 1/5! */
    p = fma(p, r, 0x1.5555555555555p-5);            /* 1/4! */
    p = fma(p, r, 0x1.5555555555555p-3);            /* 1/3! */
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);                             /* (e^r - 1) / r */
    int64_t ki = (int64_t)k;
    double t = pn_exp2_64[ki & 63];
    double e = fma(t, r * p, t);                    /* 2^(j/64) e^r */
    int n = (int)(ki >> 6);
    if (fabs(x) < 708.0) {                          /* 2^n e is normal: add n to e's exponent */
        uint64_t u;
        memcpy(&u, &e, sizeof u);
        u += (uint64_t)(int64_t)n << 52;
        memcpy(&e, &u, sizeof e);
        return e;
    }
    if (n > 1023) return e * 2.0 * pn_pow2i(n - 1);
    if (n < -1022) return e * pn_pow2i(n + 54) * 0x1p-54;  /* one rounding, to subnormal */
    return e * pn_pow2i(n);
}

/* x = 2^e (1 + f) with 1 + f in [sqrt(1/2), sqrt(2)), and log(1 + f) is
 * 2 atanh(s) for s = f / (2 + f), |s| <= 0.1716: 2s + 2s^3/3 + ... +
 * 2s^21/21, whose first term left out is under 2^-60 of the sum. fdlibm
 * writes it f - (f^2/2 - s (f^2/2 + R)), R = 2s^2/3 + ... + 2s^20/21, so
 * that f, which is exact, carries the result and what rounds is a correction
 * a fraction of its size. Then log x = e ln2 + log(1 + f), ln2 in the two
 * parts above. */
static inline double pn_log(double x) {
    if (!(x > 0)) return x == 0 ? -INFINITY : NAN;  /* a NaN, or below zero */
    if (x == INFINITY) return x;
    uint64_t u;
    memcpy(&u, &x, sizeof u);
    int e = 0;
    if (u < 0x0010000000000000u) {                  /* subnormal: make it normal */
        x *= 0x1p54;
        memcpy(&u, &x, sizeof u);
        e = -54;
    }
    e += (int)(u >> 52) - 1023;
    u = (u & 0x000fffffffffffffu) | 0x3ff0000000000000u;   /* m in [1, 2) */
    double m;
    memcpy(&m, &u, sizeof m);
    if (m > 0x1.6a09e667f3bcdp+0) { m *= 0.5; e += 1; }    /* past sqrt(2) */
    double f = m - 1.0;                     /* exact */
    double s = f / (2.0 + f), z = s * s;
    double R = 0x1.8618618618618p-4;        /* 2/21 */
    R = fma(R, z, 0x1.af286bca1af28p-4);    /* 2/19 */
    R = fma(R, z, 0x1.e1e1e1e1e1e1ep-4);    /* 2/17 */
    R = fma(R, z, 0x1.1111111111111p-3);    /* 2/15 */
    R = fma(R, z, 0x1.3b13b13b13b14p-3);    /* 2/13 */
    R = fma(R, z, 0x1.745d1745d1746p-3);    /* 2/11 */
    R = fma(R, z, 0x1.c71c71c71c71cp-3);    /* 2/9  */
    R = fma(R, z, 0x1.2492492492492p-2);    /* 2/7  */
    R = fma(R, z, 0x1.999999999999ap-2);    /* 2/5  */
    R = fma(R, z, 0x1.5555555555555p-1);    /* 2/3  */
    R *= z;
    double h = 0.5 * f;                     /* exact */
    double w = fma(h, f, -(s * fma(h, f, R)));
    return fma((double)e, PN_LN2_HI, f + fma((double)e, PN_LN2_LO, -w));
}

static inline float pn_expf(float x) { return (float)pn_exp((double)x); }
static inline float pn_logf(float x) { return (float)pn_log((double)x); }

/* tanh |x| = 1 - 2 / (e^2|x| + 1), which cancels as |x| goes to 0; there,
 * below 2|x| = ln2/2, it is u / (u + 2) for u = e^2|x| - 1 from
 * pn_expm1_r's series, which does not. */
static inline float pn_tanhf(float x) {
    double a = fabs((double)x), t;
    if (2.0 * a <= 0x1.62e42fefa39efp-2) {
        double u2 = 2.0 * a, q = pn_expm1_r(u2);
        t = (u2 * q) / fma(u2, q, 2.0);
    } else {
        t = 1.0 - 2.0 / (pn_exp(2.0 * a) + 1.0);
    }
    return (float)copysign(t, (double)x);
}

#endif
