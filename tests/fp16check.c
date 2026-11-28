/* Every one of the 65536 halves, through the portable fp16 conversion.
 *
 * The KV cache is fp16 and the quantized row layout stores its scales as fp16,
 * so this pair of functions is read millions of times per token. An exponent
 * that is off by one is wrong only for subnormals - and a converter that
 * writes a super-block scale as a subnormal then produces a model that runs,
 * answers, and is quietly at half amplitude. There is no test cheaper than
 * this one and none that has caught more.
 */
#include "pnf.h"

#include <stdio.h>
#include <string.h>
#include <math.h>

/* An independent decode of the bits, written from the format rather than from
 * the implementation: value = m * 2^-24 when the exponent field is zero, and
 * (1024+m) * 2^(e-25) otherwise. Every fp16 is exactly representable as a
 * float, so the cast is not a rounding. */
static float ref_h2f(uint16_t h, int *is_nan, int *is_inf) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    *is_nan = *is_inf = 0;
    double v;
    if (e == 31) { if (m) *is_nan = 1; else *is_inf = 1; v = INFINITY; }
    else if (e == 0) v = ldexp((double)m, -24);
    else v = ldexp((double)(1024 + m), (int)e - 25);
    return (float)(s ? -v : v);
}

static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    int bad = 0, n_sub = 0;

    for (uint32_t h = 0; h < 65536; h++) {
        int is_nan, is_inf;
        float want = ref_h2f((uint16_t)h, &is_nan, &is_inf);
        float got  = pn_f16_to_f32_portable((uint16_t)h);

        if (is_nan) {
            if (!isnan(got)) { printf("0x%04x: want NaN, got %.9g\n", h, (double)got); bad++; }
        } else if (is_inf) {
            if (!isinf(got) || (got < 0) != ((h >> 15) & 1)) {
                printf("0x%04x: want %sinf, got %.9g\n", h, (h >> 15) ? "-" : "", (double)got);
                bad++;
            }
        } else if (bits(got) != bits(want)) {
            printf("0x%04x: 0x%08x != 0x%08x  (%.9g vs %.9g)\n",
                   h, bits(got), bits(want), (double)got, (double)want);
            bad++;
        }

        /* Round trip. Every finite half is exactly a float, so converting back
         * must return the same bits - including the sign of zero and every
         * subnormal. */
        if (!is_nan && !is_inf) {
            uint16_t back = pn_f32_to_f16_portable(got);
            if (back != (uint16_t)h) {
                printf("0x%04x: round trip -> 0x%04x\n", h, back);
                bad++;
            }
            if (((h >> 10) & 0x1F) == 0 && (h & 0x3FF)) n_sub++;
        }
    }

    /* Infinities and NaNs on the way down, which is where a naive shift
     * silently produces a finite number. */
    struct { float f; uint16_t h; } edge[] = {
        {  INFINITY, 0x7C00 }, { -INFINITY, 0xFC00 },
        {  65504.0f, 0x7BFF }, { -65504.0f, 0xFBFF },
        {  65520.0f, 0x7C00 },            /* rounds up past the largest half */
        {  1e-8f,    0x0000 }, { -1e-8f,    0x8000 },
        {  5.96046448e-8f, 0x0001 },      /* the smallest subnormal */
        {  0.0f,     0x0000 }, { -0.0f,     0x8000 },
    };
    for (unsigned i = 0; i < sizeof edge / sizeof edge[0]; i++) {
        uint16_t got = pn_f32_to_f16_portable(edge[i].f);
        if (got != edge[i].h) {
            printf("f32 %.9g -> 0x%04x, want 0x%04x\n", (double)edge[i].f, got, edge[i].h);
            bad++;
        }
    }
    if (!isnan(pn_f16_to_f32_portable(0x7E00))) { printf("quiet NaN lost\n"); bad++; }

#if defined(__aarch64__)
    /* Where the hardware instruction exists it is the arbiter, because it is
     * what a tuned backend will actually run. */
    for (uint32_t h = 0; h < 65536; h++) {
        __fp16 x; memcpy(&x, &h, 2);
        float hw = (float)x, sw = pn_f16_to_f32_portable((uint16_t)h);
        if (isnan(hw) != isnan(sw) || (!isnan(hw) && bits(hw) != bits(sw))) {
            printf("0x%04x: hardware %.9g, portable %.9g\n", h, (double)hw, (double)sw);
            bad++;
        }
        if (isnan(hw) || isinf(hw)) continue;
        __fp16 y = (__fp16)hw; uint16_t back;
        memcpy(&back, &y, 2);
        if (back != pn_f32_to_f16_portable(hw)) {
            printf("0x%04x: hardware down 0x%04x, portable 0x%04x\n",
                   h, back, pn_f32_to_f16_portable(hw));
            bad++;
        }
    }
    printf("fp16check: hardware __fp16 compared as well\n");
#endif

    printf("%s: 65536 halves, %d subnormals round tripped, %d bad\n",
           bad ? "FAIL" : "ok", n_sub, bad);
    return bad != 0;
}
