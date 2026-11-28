/* backend/neon-dp — ARMv8.2 NEON with SDOT and fp16 arithmetic.
 *
 * Targets the Cortex-A76 (Raspberry Pi 5), the A76 half of an RK3588 board,
 * and Apple M-series under clang. Everything here is one of two shapes:
 *
 *   decode  reads every weight once and uses it once, so it runs at exactly
 *           the speed DRAM feeds it. A Pi 5 measures 13.22 GB/s with
 *           tests/membw and the q4_1 gemv here measures 13.04, so 98.6% of
 *           the board. Nothing but bytes-per-weight is left to win.
 *   prefill reuses each row across a whole chunk of columns out of L1, so it
 *           is bound by instructions per multiply-accumulate instead. The
 *           by-element SDOT panel below scales linearly to four cores,
 *           30.6 / 61.0 / 91.2 / 120.6 GMAC/s.
 *   a chunk of two to eight columns - what prompt-lookup decoding pays to
 *           verify a draft - is neither, and had been taking the prefill
 *           panel's repack for columns too few to amortise it. It has its own
 *           kernel now (PN_SMALL_T): one row walked once, its nibbles
 *           unpacked into registers, every column of the chunk run against
 *           them. MiniCPM5-1B as a q4_1 file, position 256, ms per forward:
 *           T=2 69.9 -> 61.8, T=4 79.2 -> 68.0, T=5 87.6 -> 76.1. The
 *           K-quants have no such kernel: two or three columns of them run
 *           the decode dot per column (PN_KDOT_T) and more take the panel.
 *   a prompt's short chunk - a warm request's one re-forwarded token - has to
 *           be the panel's float order (pn_k_gemm_i8_panel), which the two
 *           kernels above are not, without the panel's repack. It runs the
 *           row chain: four rows at a time, the decode kernel's integer work
 *           and then one chain of fused multiply-adds a row, a row to a lane.
 *
 * Those shapes are why the thread counts differ: two readers saturate this
 * memory system and four lose 8%, so decode takes half the pool
 * (pn_k_gemv_threads) and prefill - and any chunk, which does T times the
 * arithmetic for the same bytes - takes all of it. backend/neon-dp/CLIMB.md
 * has the tables and the hazards that invalidate a measurement on this board.
 *
 * Both operands of the heavy matmuls are block-quantised with a per-32 scale:
 *      w[i] = wq[i]*wd + wm          x[i] = xq[i]*xd
 *      dot  = wd*xd*SDOT(wq,xq) + wm*(xd*sum(xq))
 * so the caller hands over the activation scale and the dequantised block sum
 * alongside the int8 quants, and no weight is ever widened to float.
 *
 * The Makefile builds this backend with -ffp-contract=off, so a multiply and
 * an add round once only where the source asks for it, with vfmaq or fmaf.
 * Left to choose, gcc 13 and 14, clang 18 and 23 and Apple clang 21 fused
 * different ones and wrote three sets of logits from one source; with the
 * flag off they compute the same operations, and their logits differ only
 * where their C libraries do, at every thread count tried (CLIMB.md,
 * 2026-10-27). That puts one rule on this file. A scalar tail beside a
 * vfmaq body writes its product and sum as fmaf. Otherwise the elements in
 * the tail round differently from their neighbours, and where a thread's
 * share ends moves which elements those are.
 *
 * On inline asm in here. This backend targets a handful of known cores, so the
 * usual reason to leave codegen alone - portability across machines nobody can
 * enumerate - mostly does not apply, and an asm block is a reasonable tool when
 * it pulls its weight. What it has to clear is `tests/isabench`: price the
 * block against what the compiler actually emits, same instruction count, no
 * loop and no memory system, and keep it only if the asm wins there. That is
 * how PN_PANEL_SDOT4 below got in - 17.65 against 15.62 MAC/cycle for the same
 * instructions in a different order, which no source spelling and no
 * optimisation flag could reach. And price it against the block the kernel
 * really has: that pair was first quoted as 17.17/15.43, measured on a block
 * two FCVTLs out of date, which understated it.
 *
 * The bill, all of it paid to get that one block right: every target compiler
 * has to be benched, because they disagree - gcc 12.4 and 13.3 are 1.8-2.2% of
 * prefill SLOWER with that asm and clang 19.1 is 3.3% slower, which is why it
 * is gated. Reading the disassembly is not a substitute for running it; clang's
 * listing predicted the opposite sign. A block also freezes a schedule against
 * future cores and future compilers, and register allocation around it stays
 * the compiler's, so a block can win inside and lose at its boundary. Check
 * that the output is bit-identical rather than assuming it.
 *
 * The other asm here is two instructions, MOVI and SDOT (pn_sdot_z and its
 * by-element twin), because every compiler turns vdotq(vdupq_n_s32(0), ...)
 * into a MOV from one zero register, and on the A76 that MOV costs a
 * vector-pipe slot a MOVI does not. It is gated per compiler like the panel,
 * and for the same reason: gcc 12 and 13 took the prefill half and not the
 * decode half.
 */
#if !defined(__aarch64__) || !defined(__ARM_FEATURE_DOTPROD)
#error "backend neon-dp needs aarch64 with the dot-product extension: build with -mcpu=cortex-a76 or -march=armv8.2-a+fp16+dotprod"
#endif

#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>

#include "pnf.h"
#include "kernels.h"
#include "libm.h"      /* pn_expf, for the softmax's tail */

/* ------------------------------------------------------------- fp16 ----- */

/* FCVT with the default FPCR is round-to-nearest-even with fp16 subnormals
 * enabled, which is bit for bit what pnf.h's portable pair computes. */
float pn_k_f16_to_f32(uint16_t h) {
    __fp16 x; memcpy(&x, &h, 2); return (float)x;
}
uint16_t pn_k_f32_to_f16(float f) {
    __fp16 x = (__fp16)f; uint16_t h; memcpy(&h, &x, 2); return h;
}

/* A run of fp16 to fp32, exact. */
void pn_k_load_f16(float *dst, const uint16_t *src, uint32_t n) {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vld1q_f16((const __fp16 *)(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_high_f32_f16(h));
    }
    for (; i < n; i++) dst[i] = pn_k_f16_to_f32(src[i]);
}

/* fp32 -> fp16 run, element for element the same as the scalar above */
void pn_k_store_f16(uint16_t *dst, const float *src, uint32_t n) {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8)
        vst1q_f16((__fp16 *)(dst + i),
                  vcombine_f16(vcvt_f16_f32(vld1q_f32(src + i)),
                               vcvt_f16_f32(vld1q_f32(src + i + 4))));
    for (; i < n; i++) dst[i] = pn_k_f32_to_f16(src[i]);
}

/* -------------------------------------------------------- exp and silu -- */

/*
 * exp(x) for x <= 0, four lanes, and the only exponential in this file:
 * pn_k_softmax_row and the SiLU below both go through it. Cody-Waite
 * reduction x = n*ln2 + r with ln2 split in two so the reduction stays
 * exact, then a degree-6 Taylor on r in [-ln2/2, ln2/2] - the next term is
 * r^7/5040, which is 1.2e-7 of the result at the end of the range, i.e. one
 * ulp - and the exponent pasted on. Below -87 the result is flushed to the
 * smallest normal, which is why the exponent field never leaves [1, 254].
 *
 * Only non-positive arguments: the clamp is one-sided and the Taylor is not
 * asked to reach past 2^127. Both callers arrange for that - softmax subtracts
 * the row maximum, silu4 below reflects the negative half - so a positive
 * argument is a bug in the caller, not a case this handles.
 *
 * This is the one answer in this file that differs from the scalar path: max
 * relative error against expf over [-87, 0] is 1.2e-7 (tests/kcheck prints
 * it). Gated on perplexity rather than on bit-exactness, once per caller:
 * softmax over 8192 positions gives a paired t of 0.04 (the attention
 * section), and the SiLU below over 4096 positions of Qwen3.5-4B gives 1.57
 * (the Qwen3.5-4B section). Both are indistinguishable. The short conv does
 * not use it: see pn_k_conv_silu.
 *
 * The rounding of y = x*log2(e) to an integer is an add and a subtract of
 * 1.5 * 2^23, not FRINTN, and n comes from the sum's low mantissa bits, not
 * FCVTZS: on the A76 both converts are 2 cycles on one pipe where FADD is
 * 0.5 (tests/isabench). For |y| <= 126 the sum lands where its last bit is
 * worth 1, so it rounds to nearest-even exactly as FRINTN does, and the
 * result is the same bits. The empty asm keeps gcc from fusing the multiply
 * into the add, which would round y*log2(e) once instead of twice and change
 * nf at the halfway cases. Softmax -2.6% alone, and the SiLU, the tanh-GELU
 * and the softcap ride on it; CLIMB.md, 2026-10-17, e1.
 */
static inline float32x4_t pn_k_exp4(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
    float32x4_t y  = vmulq_f32(x, vdupq_n_f32(1.44269504088896341f));
    __asm__("" : "+w"(y));          /* y is rounded on its own, never fused */
    float32x4_t t  = vaddq_f32(y, vdupq_n_f32(12582912.0f));
    float32x4_t nf = vsubq_f32(t, vdupq_n_f32(12582912.0f));
    float32x4_t r  = vfmsq_f32(x, nf, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, nf, vdupq_n_f32(1.42860676533018694e-06f));
    float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vreinterpretq_s32_f32(t),
                                        vdupq_n_s32(127 - 0x4B400000)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

/* x * sigmoid(x), four lanes, on the one exponential above.
 *
 * The naive x / (1 + exp(-x)) would hand exp a positive argument for every
 * negative x, which is exactly what pn_k_exp4 does not do. The reflected form
 * avoids it without a second exponential: with e = exp(-|x|),
 *
 *     x >= 0   sigmoid(x) = 1 / (1 + e)          because e = exp(-x)
 *     x <  0   sigmoid(x) = e / (1 + e)          because e = exp(x)
 *
 * so the only thing that differs between the halves is the numerator, and a
 * select over vcltzq_f32 covers it. The two halves meet at x = 0, where
 * e = 1 and both read 1/2, so the branch boundary is not a discontinuity and
 * -0.0f - which is not less than zero - takes the upper half and returns
 * -0.0f.
 *
 * The factor carries the same one-sided clamp the exponential has, and it is
 * not cosmetic. Below -87 the exponential is pinned at exp(-87) = 1.6e-38
 * rather than continuing down, so the product x*e stops shrinking with x and
 * starts *growing* with it: at x = -3.4e38 it reads -5.6 where silu has long
 * since underflowed to zero. tests/kcheck's silu-specials case is what found
 * that, and the naive x/(1+exp(-x)) form has the same hole from the other
 * side - its denominator saturates at exp(88). Clamping the factor to -88
 * costs one FMAX and makes the whole negative tail read 1.4e-36, which is
 * zero to anything downstream. The positive half is untouched: the clamp
 * cannot bind above zero, so silu(1e10) is still exactly 1e10.
 *
 * Measured against a double reference over [-60, 60]: worst 3.5e-7 relative,
 * 1.3e-6 absolute, i.e. three to four ulp of the result - the same as the
 * two-sided form it replaces, for one exponential instead of two. */
static inline float32x4_t silu4(float32x4_t x) {
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t xc  = vmaxq_f32(x, vdupq_n_f32(-88.0f));
    float32x4_t e   = pn_k_exp4(vnegq_f32(vabsq_f32(xc)));
    float32x4_t num = vbslq_f32(vcltzq_f32(xc), e, one);
    return vdivq_f32(vmulq_f32(xc, num), vaddq_f32(one, e));
}

/* a = silu(a) * b over a run of activations. Qwen3.5-4B does 393216 of these
 * a decode token - 32 MLPs of 9216 and 24 gated norms of 4096 - and the
 * scalar form spends about twenty cycles an element in expf and its divide.
 * The tail goes through a zero-padded vector rather than scalar expf so that
 * the answer does not depend on where pn_parallel_for cut the run. */
void pn_k_swiglu(float *a, const float *b, uint32_t n) {
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1q_f32(a + i, vmulq_f32(silu4(vld1q_f32(a + i)), vld1q_f32(b + i)));
    if (i < n) {
        float t[4] = { 0, 0, 0, 0 }, u[4] = { 0, 0, 0, 0 };
        for (uint32_t j = 0; i + j < n; j++) { t[j] = a[i + j]; u[j] = b[i + j]; }
        vst1q_f32(t, vmulq_f32(silu4(vld1q_f32(t)), vld1q_f32(u)));
        for (uint32_t j = 0; i + j < n; j++) a[i + j] = t[j];
    }
}

/*
 * erf(z), four lanes, as z*P(z^2)/Q(z^2): a (5,5) rational fitted minimax on
 * [0, 3.9192059] with P's constant pinned to 2/sqrt(pi), so that erf(z) goes
 * to z*2/sqrt(pi) at zero as it should. Past 3.9192059 = 0x407ad444, erf is
 * within half an ulp of 1 and erff itself returns 1, so this returns +-1
 * there by a select, not by the rational's own value (which reads 0.99999994
 * at the edge, and 1 - s left at that would make gelu(-1e6) = -0.03 instead
 * of -0). NaN is not selected and comes through.
 *
 * Error, by exhaustive sweeps of every float (the GeGLU section of CLIMB.md):
 * at most 3.8e-7 from erf, 6 ulp of 1, near z = 3.6. That is the fp32
 * evaluation, not the fit: the same coefficients in double are 3.3e-8 from
 * erf, and a quotient of two sums near 110 cannot come out closer than a
 * few of their ulp. Getting under it means erfc through an exponential
 * above z = 1, about twice the work. Through gelu the error is scaled by
 * x/2: pn_k_geglu is at most 2.7e-7 of |x| from ref's answer on the Pi's
 * glibc, for every float x - four orders under the int8 step the w_down
 * quantiser rounds it to next - and the paired nll on both Spark files is
 * the gate (t in CLIMB.md).
 */
static inline float32x4_t erf4(float32x4_t z) {
    float32x4_t t = vmulq_f32(z, z);
    float32x4_t p = vdupq_n_f32(2.050024970e-06f);
    p = vfmaq_f32(vdupq_n_f32(2.845951194e-04f), p, t);
    p = vfmaq_f32(vdupq_n_f32(3.758504464e-03f), p, t);
    p = vfmaq_f32(vdupq_n_f32(5.272922157e-02f), p, t);
    p = vfmaq_f32(vdupq_n_f32(1.902540957e-01f), p, t);
    p = vfmaq_f32(vdupq_n_f32(1.128379226e+00f), p, t);
    float32x4_t q = vdupq_n_f32(3.807507288e-05f);
    q = vfmaq_f32(vdupq_n_f32(1.160507130e-03f), q, t);
    q = vfmaq_f32(vdupq_n_f32(1.495621507e-02f), q, t);
    q = vfmaq_f32(vdupq_n_f32(1.140461536e-01f), q, t);
    q = vfmaq_f32(vdupq_n_f32(5.019414441e-01f), q, t);
    q = vfmaq_f32(vdupq_n_f32(1.0f), q, t);
    float32x4_t r = vdivq_f32(vmulq_f32(z, p), q);
    float32x4_t one = vbslq_f32(vdupq_n_u32(0x80000000u), z, vdupq_n_f32(1.0f));
    return vbslq_f32(vcageq_f32(z, vdupq_n_f32(3.9192059040069580078125f)), one, r);
}

/* gelu(x) * b, four lanes: ref's expression with erf4 in place of erff */
static inline float32x4_t geglu4(float32x4_t x, float32x4_t b) {
    float32x4_t s = vaddq_f32(vdupq_n_f32(1.0f),
                              erf4(vmulq_f32(x, vdupq_n_f32(0.70710678118654752f))));
    return vmulq_f32(vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), x), s), b);
}

/* a = gelu(a) * b over a run of activations, with the tail through a
 * zero-padded vector as pn_k_swiglu has it, so that where pn_parallel_for
 * cuts the run does not change a bit. */
void pn_k_geglu(float *a, const float *b, uint32_t n) {
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1q_f32(a + i, geglu4(vld1q_f32(a + i), vld1q_f32(b + i)));
    if (i < n) {
        float t[4] = { 0, 0, 0, 0 }, u[4] = { 0, 0, 0, 0 };
        for (uint32_t j = 0; i + j < n; j++) { t[j] = a[i + j]; u[j] = b[i + j]; }
        vst1q_f32(t, geglu4(vld1q_f32(t), vld1q_f32(u)));
        for (uint32_t j = 0; i + j < n; j++) a[i + j] = t[j];
    }
}

/* gelu_tanh(x) * b, four lanes. 0.5*(1 + tanh(u)) is sigmoid(2u), so with
 * z = 2u = x*(2k + 2k*0.044715*x^2) the GELU is x*sigmoid(z): silu4's
 * reflected sigmoid with x, not z, in the numerator - e = exp(-|z|), the
 * numerator e below zero and 1 above, one divide. x is clamped at -11
 * first, for silu4's reason: z(-11) = -112 is already past where
 * pn_k_exp4 pins e at 1.6e-38, so below that the product x*e would grow
 * with |x| (to -5.4 at -3.4e38) where gelu is zero; clamped, the whole
 * negative tail reads -1.8e-37. Large positive x overflows the cube to
 * +inf, e is then pinned and x comes through. 25% of an EmbeddingGemma 2
 * embedding went to the scalar tanhf this replaces (CLIMB.md, 2026-10-08,
 * t1). */
static inline float32x4_t geglu_tanh4(float32x4_t x, float32x4_t b) {
    float32x4_t one = vdupq_n_f32(1.0f);
    x = vmaxq_f32(x, vdupq_n_f32(-11.0f));
    float32x4_t x2  = vmulq_f32(x, x);
    float32x4_t z   = vmulq_f32(x, vfmaq_f32(vdupq_n_f32(1.5957691216057308f), x2,
                                             vdupq_n_f32(0.0713548162726009f)));
    float32x4_t e   = pn_k_exp4(vnegq_f32(vabsq_f32(z)));
    float32x4_t num = vbslq_f32(vcltzq_f32(z), e, one);
    return vmulq_f32(vdivq_f32(vmulq_f32(x, num), vaddq_f32(one, e)), b);
}

/* a = gelu_tanh(a) * b, the tail through a zero-padded vector as above. */
/* cap * tanh(x / cap), four lanes. With u = x / cap and e = exp(-2|u|),
 * tanh|u| = (1 - e) / (1 + e): one exponential and one divide, the sign put
 * back after. Below |u| = 1/8 the 1 - e cancels, so there it is the odd
 * series to u^7 instead, whose next term is 2e-9 of u. A few ulp from ref's
 * tanhf everywhere (tests/kcheck). Large |x| pins e at 1.6e-38 and reads
 * +-cap; a NaN comes through. */
static inline float32x4_t softcap4(float32x4_t x, float32x4_t cap, float32x4_t inv) {
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t u = vmulq_f32(x, inv), a = vabsq_f32(u);
    float32x4_t e = pn_k_exp4(vmulq_f32(a, vdupq_n_f32(-2.0f)));
    float32x4_t big = vdivq_f32(vsubq_f32(one, e), vaddq_f32(one, e));
    float32x4_t a2 = vmulq_f32(a, a);
    float32x4_t p = vdupq_n_f32(-17.0f / 315.0f);
    p = vfmaq_f32(vdupq_n_f32(2.0f / 15.0f), p, a2);
    p = vfmaq_f32(vdupq_n_f32(-1.0f / 3.0f), p, a2);
    float32x4_t small = vfmaq_f32(a, vmulq_f32(a, a2), p);
    float32x4_t t = vbslq_f32(vcltq_f32(a, vdupq_n_f32(0.125f)), small, big);
    t = vbslq_f32(vdupq_n_u32(0x80000000u), u, t);          /* tanh's sign is u's */
    return vmulq_f32(cap, t);
}

/* the tail through a zero-padded vector, so where the pool cuts the run
 * does not change a bit */
void pn_k_softcap(float *x, uint32_t n, float cap) {
    float32x4_t c = vdupq_n_f32(cap), inv = vdupq_n_f32(1.0f / cap);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, softcap4(vld1q_f32(x + i), c, inv));
    if (i < n) {
        float t[4] = { 0, 0, 0, 0 };
        for (uint32_t j = 0; i + j < n; j++) t[j] = x[i + j];
        vst1q_f32(t, softcap4(vld1q_f32(t), c, inv));
        for (uint32_t j = 0; i + j < n; j++) x[i + j] = t[j];
    }
}

void pn_k_geglu_tanh(float *a, const float *b, uint32_t n) {
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1q_f32(a + i, geglu_tanh4(vld1q_f32(a + i), vld1q_f32(b + i)));
    if (i < n) {
        float t[4] = { 0, 0, 0, 0 }, u[4] = { 0, 0, 0, 0 };
        for (uint32_t j = 0; i + j < n; j++) { t[j] = a[i + j]; u[j] = b[i + j]; }
        vst1q_f32(t, geglu_tanh4(vld1q_f32(t), vld1q_f32(u)));
        for (uint32_t j = 0; i + j < n; j++) a[i + j] = t[j];
    }
}

/* --------------------------------------------------------- gemv policy -- */

/* A decode-step matmul reads every weight once and uses it once, so it goes
 * exactly as fast as the DRAM will feed it and nothing else matters. How many
 * readers that takes is a property of the memory system, not of the code: on
 * a Pi 5 one or two readers get the full 13.4 GB/s, three manage 12.9 and
 * four 12.5. So decode is faster on half the cores than on all four. Prefill
 * reuses each row across the whole chunk and is compute bound, so it still
 * gets everything. PN_GEMV_THREADS overrides; read once and cached, because
 * this is on the path of every matmul of every token. An all-q6_k file
 * wanted three readers for one day (2026-09-17: -5.3% / -7.0% on two such
 * files, because q6_k's unpack was issue bound at two); the BIF unpack the
 * same day's climb landed took sixteen ops out of it and two readers won
 * again on all three shipping all-q6_k files, -5.8% to -6.9%, 4/4 pairs each
 * (CLIMB.md, the reader count per file). Llama-3.2-1B, whose q6_k lm_head is
 * a quarter of its bytes, re-asked it on 2026-09-23: three readers +7.7% of
 * decode ms, 2/2 quads (CLIMB.md, Llama 3.2 on pi5-8gb). The file's main
 * type still arrives, so the question can be re-asked with one line when the
 * kernel changes again. */
int pn_k_gemv_threads(int n_pool, uint32_t main_type) {
    static int env = -1;              /* the getenv happens once, not per matmul */
    if (env < 0) {
        const char *e = getenv("PN_GEMV_THREADS");
        env = e ? atoi(e) : 0;
    }
    (void)main_type;              /* measured: two readers for every file, see above */
    int dflt = n_pool > 2 ? n_pool / 2 : n_pool;
    int v = env > 0 ? env : dflt;
    if (v < 1) v = 1;
    return v > n_pool ? n_pool : v;
}

/* The prefill panel is four rows (gemm_chain, pn_unit), one per SDOT lane.
 * Every piece core/forward.c deals is a multiple of four rows, so a row's
 * panel does not depend on the dealing. Each piece is a call into
 * pn_k_gemm_i8, and the q6_k decode path opens every call with a pass over
 * the activation column (q6k_act_bias): fixed 32 KB claims, four rows of an
 * 8192-wide w_down, cost Llama-3.2-1B 3.9% of decode on a Pi 5, 128 KB
 * 0.7%, 512 KB nothing (CLIMB.md, 2026-10-02, "claimed decode rows on the
 * A76"); the halving deal makes about log2 as many calls as the 512 KB claim
 * did on that file, which is why it can be dynamic where a fixed claim could
 * not. */
uint32_t pn_k_panel_rows(void) { return 4; }

/* 128 columns a prompt chunk where 64 used to be, until the file is wide.
 * The panel repacks four weight rows and then runs every column of the chunk
 * against them, so the repack is spread over 128 columns instead of 64; but
 * every column also carries a row of int8 activations the panel re-reads for
 * each four rows, 128 x widest bytes of them, and by 1.25-1.6 MB that stops
 * paying. On a Pi 5, 128 against 64, a 512-token prompt: -0.8 to -3.2% on
 * eleven files at widest 2560-10240 and flat on LFM2.5-1.2B (8192); past
 * 10240, +1.2 to +2.2% on LFM2.5-2.6B (10752), +1.4% on MiMo-9B (12288),
 * +1.9 to +2.3% on Granite 4.2-8b (12800). SmolLM3-3B (11008) would have
 * gained 1.2%, the one file the line leaves something on
 * (backend/neon-dp/CLIMB.md, "The prefill chunk and the parallel floor"). */
#define PN_CHUNK_WIDE_MAX 10240

uint32_t pn_k_chunk(uint32_t widest) {
    return widest <= PN_CHUNK_WIDE_MAX ? 128 : 64;
}

/* 1 ms. On a Pi 5 the idle waits inside a decode step are 0.06-1 ms on the
 * small files and up to 4 ms on MiMo-9B. Against 1000000 polls (0.83 ms),
 * 0.08 and 0.25 ms cost Qwen3.5-0.8B and Spark-X2.5-1.7B +1.1% of decode;
 * 2 and 4 ms are flat on four files and cost the 9B +0.5 and +0.9%, and
 * 11-26% more CPU time on Llama-3.2-3B and the 9B for nothing
 * (backend/neon-dp/CLIMB.md, "The pool's spin as a time budget"). */
double pn_k_spin_ms(void) { return 1.0; }

/* One expert at a time: batching them took the M4 Pro's Ling 3.0 prefill
 * 670 -> 627 tok/s (CLIMB.md, 2026-11-27: three pairs, a busy Mac). */
int pn_k_batch_experts(void) { return 0; }

/* ------------------------------------------------ activation quantiser -- */

/* Chunks up to this wide skip the prefill panel for the verify-chunk kernel
 * further down, which is also what decides the activation order. It was 8
 * when gemm_small was written on a q4_1 file. On the q4_0 files that ship,
 * tests/chunkbench's verify column on a Pi 5, ms, gemm_small against the
 * panel (CLIMB.md, 2026-10-01):
 *
 *   T                  5              6              7              8
 *   LFM2.5-1.2B    91.6 /  98.1  103.3 / 105.3  118.3 / 113.0  132.1 / 115.5
 *   LFM2.5-350M    30.6 /  30.0   35.3 /  32.9   38.9 /  36.3   42.0 /  36.8
 *
 * so the panel has it from 7 on both and from 6 on the narrow one. */
#define PN_SMALL_T 5

/* q6_k and q4_k have no gemm_small: their decode dots unpack as they go and
 * keep nothing in registers a second column could use. Up to this many
 * columns a chunk runs the decode dot once per column instead of the panel:
 * the row comes out of DRAM for the first column and out of L1 for the rest,
 * and nothing is unpacked to scratch. Verify chunk on a Pi 5, ms, the panel
 * against this (tests/chunkbench, CLIMB.md 2026-10-01):
 *
 *   T                       2               3               4
 *   MiniCPM5-1B  (q6_k)   68.8 ->  51.8   76.5 ->  71.1   77.3 ->  92.1
 *   Llama-3.2-1B (q4_k)  110.0 ->  77.0  118.9 -> 102.4  120.2 -> 132.3
 *   Qwen3.5-2B   (q6_k)  190.9 -> 147.9  202.1 -> 191.9
 *   Qwen3.5-0.8B (q6_k)   76.1 ->  65.8   81.0 ->  81.4
 *
 * A column of the fused dot costs half a decode step of arithmetic, so it
 * pays for one extra column, about breaks even at two and loses at three.
 * It also makes a chunk of two or three the decode kernel's own arithmetic,
 * bit for bit, which the panel's is not. */
#define PN_KDOT_T 3

/* A prompt's chunk up to this wide runs the row chain instead of the panel
 * (pn_k_gemm_i8_panel; "the row chain" below says why it has the panel's
 * order): the rows come out of DRAM once and nothing is repacked, against
 * the chain's own ALU, T times. One prompt forward at position 256 in the
 * panel's order, pi5c, ms, panel / chain (CLIMB.md, "the prompt's short
 * chunks", s3):
 *
 *   T                         1             3             4             8
 *   llama-3.2-1b (q4_k)   95.3 / 66.3  105.4 / 89.9  107.6 / 111.2  128.9 / 200.3
 *   minicpm5-1b (q6_k)    58.9 / 45.2   69.3 / 62.9   71.5 / 77.1    92.9 / 137.5
 *   lfm2.5-1.2b (q4_0)    84.6 / 69.0   88.7 / 77.7   90.7 / 93.6   106.1 / 164.8
 *   smollm2-360m (q8_0)   56.4 / 50.3   58.3 / 50.7   61.0 / 51.3    69.6 / 63.3
 *
 * so three columns where the chain unpacks nibbles or sixes, and q8_0, whose
 * row pass is the SDOTs and nothing else, all the way to the bias table's
 * eight (PN_BIAS_T). */
#ifndef PN_PROMPT_T
#define PN_PROMPT_T 3
#endif
#define PN_PROMPT_T_Q8 8

/* A packed q4_1 byte holds weights 2k and 2k+1 in its two nibbles, so masking
 * and shifting one 16-byte load already yields the even weights in one
 * register and the odd ones in another. Both the fused decode kernel and the
 * verify-chunk kernel below feed those straight to SDOT, which means they
 * want the activation block in the same [even][odd] order. Matching it here
 * saves two ops per block on every one of the thousands of weight rows, paid
 * for once per matmul on the chunk's T activation columns. A longer chunk
 * runs the panel path instead and wants true k order.
 *
 * q4_0 keeps ggml's nibble order instead - byte k holds weights k and k+16 -
 * so its two masked registers are already k = 0..15 and 16..31 of the block
 * and it wants the activation untouched. It is the same fused shape for no
 * de-interleave at all. */
int pn_k_act_deinterleave(uint32_t type, uint32_t T) {
    return type == PN_Q4_1 && T <= PN_SMALL_T;
}

/* symmetric int8 quantisation of one activation row, per 32-value block */
void pn_k_quantize_row_i8(const float *x, int8_t *q, float *d, float *sum,
                          uint32_t n, int deinterleave) {
    uint32_t nb = n / PN_QK;
    for (uint32_t b = 0; b < nb; b++) {
        const float *v = x + (size_t)b * PN_QK;
        float32x4_t v0 = vld1q_f32(v),      v1 = vld1q_f32(v + 4),
                    v2 = vld1q_f32(v + 8),  v3 = vld1q_f32(v + 12),
                    v4 = vld1q_f32(v + 16), v5 = vld1q_f32(v + 20),
                    v6 = vld1q_f32(v + 24), v7 = vld1q_f32(v + 28);
        float32x4_t mx = vmaxq_f32(
            vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                      vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3))),
            vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                      vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7))));
        float dd = vmaxvq_f32(mx) / 127.0f;
        int8_t *qb = q + (size_t)b * PN_QK;
        /* FMAX carries a NaN to dd, as backend/ref's maximum does */
        if (!(dd >= FLT_MIN && dd <= FLT_MAX)) {   /* zeros, as backend/ref */
            memset(qb, 0, PN_QK);
            d[b] = sum[b] = dd <= FLT_MAX ? 0.0f : NAN;
            continue;
        }
        float id = 1.0f / dd;
        /* vcvta rounds to nearest with ties away from zero, which is what the
         * reference backend's "add half and truncate" works out to */
        int32x4_t i0 = vcvtaq_s32_f32(vmulq_n_f32(v0, id));
        int32x4_t i1 = vcvtaq_s32_f32(vmulq_n_f32(v1, id));
        int32x4_t i2 = vcvtaq_s32_f32(vmulq_n_f32(v2, id));
        int32x4_t i3 = vcvtaq_s32_f32(vmulq_n_f32(v3, id));
        int32x4_t i4 = vcvtaq_s32_f32(vmulq_n_f32(v4, id));
        int32x4_t i5 = vcvtaq_s32_f32(vmulq_n_f32(v5, id));
        int32x4_t i6 = vcvtaq_s32_f32(vmulq_n_f32(v6, id));
        int32x4_t i7 = vcvtaq_s32_f32(vmulq_n_f32(v7, id));
        int32_t isum = vaddvq_s32(
            vaddq_s32(vaddq_s32(vaddq_s32(i0, i1), vaddq_s32(i2, i3)),
                      vaddq_s32(vaddq_s32(i4, i5), vaddq_s32(i6, i7))));
        int8x16_t lo = vcombine_s8(
            vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
            vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
        int8x16_t hi = vcombine_s8(
            vqmovn_s16(vcombine_s16(vqmovn_s32(i4), vqmovn_s32(i5))),
            vqmovn_s16(vcombine_s16(vqmovn_s32(i6), vqmovn_s32(i7))));
        /* the scalar definition clamps to -127, not the -128 saturation gives */
        const int8x16_t floor127 = vdupq_n_s8(-127);
        lo = vmaxq_s8(lo, floor127);
        hi = vmaxq_s8(hi, floor127);
        if (deinterleave) {
            vst1q_s8(qb,      vuzp1q_s8(lo, hi));
            vst1q_s8(qb + 16, vuzp2q_s8(lo, hi));
        } else {
            vst1q_s8(qb, lo);
            vst1q_s8(qb + 16, hi);
        }
        d[b] = dd;
        sum[b] = dd * (float)isum;
    }
    /* n is a multiple of 32 for every matrix this engine runs */
}

/* ----------------------------------------------------- the four-block --- */
/*
 * No software prefetch anywhere in this file, on purpose. Weight rows are
 * walked strictly ascending and a thread's rows are contiguous, which is the
 * case the A76's hardware prefetcher handles best; adding PRFM at any
 * distance from 128 B to 2 KB, to any cache level, measured 1-5% slower than
 * leaving it alone.
 *
 * Every 32 weights carry their own scale, so a straightforward kernel must
 * collapse its int32 accumulator to a scalar once per block — and vaddvq_s32
 * is a ~6-cycle hop that nothing else can overlap with. Running four blocks
 * against four independent accumulators and folding them with two pairwise
 * adds replaces four horizontal reductions and eight scalar FMAs with three
 * vector ops, and leaves the SDOTs enough independent work to hide their
 * latency. Everything in the decode path is built on that four-block group.
 */

/* A q4_1 row is three ascending runs — wd, wm and the quants — and the decode
 * group loop walks all three at once. Past about 2 KB of row that costs a core
 * most of its bandwidth: one reader reads a real .pnf's rows at 7.9 GB/s of a
 * 13.8 plateau at cols 4096 and 9.5 at cols 5120, and at the two readers
 * decode uses it is 11% and 5% down (CLIMB.md, "the row hole"). Pulling the
 * short scale runs in first, one load per 64-byte line, leaves the group loop
 * with a single demand stream and puts every width back on the plateau. It
 * reads bytes and throws them away, so it cannot move a result.
 *
 * The two runs are touched a line of each at a time rather than one run and
 * then the other: same loads, and it measured 0.5-1.2% of decode better on
 * both models it was paired on.
 *
 *   PN_Q4_HDR  0 off   1 demand loads   2 __builtin_prefetch
 *              3 demand loads, one whole run and then the other
 *   PN_Q8_HDR  the same for the q8_0 row's one scale run
 */
#ifndef PN_Q4_HDR
#define PN_Q4_HDR 1
#endif
#ifndef PN_Q8_HDR
#define PN_Q8_HDR 1
#endif
static inline void pn_pull1(const void *a, size_t n) {
#if PN_Q4_HDR == 1 || PN_Q4_HDR == 3
    const volatile char *p = a;
    if (!n) return;                 /* nb >= 1 for every real row; be safe */
    for (size_t o = 0; o < n; o += 64) (void)p[o];
    (void)p[n - 1];
#elif PN_Q4_HDR == 2
    const char *p = a;
    for (size_t o = 0; o < n; o += 64) __builtin_prefetch(p + o);
    __builtin_prefetch(p + n - 1);
#else
    (void)a; (void)n;
#endif
}
static inline void pn_pull_hdr(const void *a, const void *b, size_t n) {
#if PN_Q4_HDR == 1
    const volatile char *p = a, *q = b;
    if (!n) return;
    for (size_t o = 0; o < n; o += 64) { (void)p[o]; (void)q[o]; }
    (void)p[n - 1]; (void)q[n - 1];
#else
    pn_pull1(a, n); pn_pull1(b, n);
#endif
}

/* the four lane-sums of s0..s3, packed into one vector */
static inline int32x4_t pn_fold4(int32x4_t s0, int32x4_t s1,
                                 int32x4_t s2, int32x4_t s3) {
    return vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
}
/* four consecutive fp16 scales as one float vector */
static inline float32x4_t pn_ld4h(const uint16_t *p) {
    return vcvt_f32_f16(vld1_f16((const __fp16 *)p));
}

/* An integer whose magnitude is known small becomes a float without a
 * convert: OR it into the mantissa of 2^23 and subtract the bias back off.
 * tests/isabench on this core: SCVTF and UCVTF are 2.001 cycles where ORR and
 * FSUB are 0.500 each. It is EXACT for any x with 0 <= x + bias < 2^23 -
 * every such integer is representable - so nothing downstream moves a bit.
 *
 * It pays only where the convert port is the thing that is full, which on
 * this board is one place in four. `pack_q4k_panel` runs four of these per
 * row per super-block against a short block: 108.0 -> 106.8 ms of the panel
 * path, 6/6 pairs. The same substitution in q6_k's decode dot (82.0 against
 * 81.9) and in q4_k's (82.1 against 82.0, 2/6 pairs) measured nothing and was
 * reverted in both - a decode row has 44 to 60 ALU ops of unpack standing
 * between its converts, and they hide there.
 *
 * `k` is 2^23 plus whatever the caller folded into the lane: 2^23 for a plain
 * 0..255, 2^23 + 2^22 for a sum the caller pre-offset by 2^22. Callers hoist
 * it; gcc keeps both constants in registers across the loop. */
#define PN_MANT_U 0x4B000000u            /* fp32 bits of 2^23 */
static inline float32x4_t pn_cvt_bias(uint32x4_t v, float32x4_t k) {
    return vsubq_f32(vreinterpretq_f32_u32(vorrq_u32(v, vdupq_n_u32(PN_MANT_U))),
                     k);
}

/* dot of a plain int8 row (q8_0 weights, or an unpacked q4_1 row) against a
 * pre-quantised int8 activation. `wm` is the q4_1 per-block min, NULL for
 * q8_0; has_min is a compile-time constant at every call site so the branch
 * folds away and the two variants specialise cleanly. */
static inline float pn_dot_i8(const int8_t *w, const uint16_t *wd,
                              const uint16_t *wm, int has_min, uint32_t nb,
                              const int8_t *a, const float *xd, const float *xs) {
    float32x4_t accv = vdupq_n_f32(0);
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const int8_t *w4 = w + (size_t)b * PN_QK;
        const int8_t *a4 = a + (size_t)b * PN_QK;
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
        s0 = vdotq_s32(s0, vld1q_s8(w4),       vld1q_s8(a4));
        s0 = vdotq_s32(s0, vld1q_s8(w4 + 16),  vld1q_s8(a4 + 16));
        s1 = vdotq_s32(s1, vld1q_s8(w4 + 32),  vld1q_s8(a4 + 32));
        s1 = vdotq_s32(s1, vld1q_s8(w4 + 48),  vld1q_s8(a4 + 48));
        s2 = vdotq_s32(s2, vld1q_s8(w4 + 64),  vld1q_s8(a4 + 64));
        s2 = vdotq_s32(s2, vld1q_s8(w4 + 80),  vld1q_s8(a4 + 80));
        s3 = vdotq_s32(s3, vld1q_s8(w4 + 96),  vld1q_s8(a4 + 96));
        s3 = vdotq_s32(s3, vld1q_s8(w4 + 112), vld1q_s8(a4 + 112));
        accv = vfmaq_f32(accv, vmulq_f32(pn_ld4h(wd + b), vld1q_f32(xd + b)),
                         vcvtq_f32_s32(pn_fold4(s0, s1, s2, s3)));
        if (has_min) accv = vfmaq_f32(accv, pn_ld4h(wm + b), vld1q_f32(xs + b));
    }
    float acc = vaddvq_f32(accv);
    for (; b < nb; b++) {           /* nb is a multiple of 4 for every real
                                     * matrix; this is here for safety only */
        const int8_t *w1 = w + (size_t)b * PN_QK;
        const int8_t *a1 = a + (size_t)b * PN_QK;
        int32x4_t s = vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                        vld1q_s8(w1), vld1q_s8(a1)),
                        vld1q_s8(w1 + 16), vld1q_s8(a1 + 16));
        acc += pn_k_f16_to_f32(wd[b]) * xd[b] * (float)vaddvq_s32(s);
        if (has_min) acc += pn_k_f16_to_f32(wm[b]) * xs[b];
    }
    return acc;
}

/* q8_0: the quants are already int8 lanes in row order */
static float dot_q8_i8(const void *row, uint32_t cols,
                       const int8_t *xq, const float *xd) {
#if PN_Q8_HDR
    pn_pull1(row, (size_t)(cols / PN_QK) * 2);   /* same idea, one scale run */
#endif
    return pn_dot_i8((const int8_t *)row + pn_q8_qoff(cols), row, NULL, 0,
                     cols / PN_QK, xq, xd, NULL);
}

/* q4_1, fused: unpack each block's nibbles straight into the SDOT operands.
 * Used when there is only one activation column (decode), where writing an
 * unpacked row to scratch and reading it back would cost more than the
 * masking does. Wants the activation in [even][odd] order — see
 * pn_k_act_deinterleave. */
static float dot_q4_i8(const void *row, uint32_t cols,
                       const int8_t *xq, const float *xd, const float *xs) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row, *wm = wd + nb;
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    pn_pull_hdr(wd, wm, (size_t)nb * 2);
    float32x4_t accv = vdupq_n_f32(0);
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const uint8_t *w4 = wq + (size_t)b * (PN_QK / 2);
        const int8_t *a4 = xq + (size_t)b * PN_QK;
        uint8x16_t p0 = vld1q_u8(w4),      p1 = vld1q_u8(w4 + 16);
        uint8x16_t p2 = vld1q_u8(w4 + 32), p3 = vld1q_u8(w4 + 48);
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
        #define PN_DOT_NIB(s, p, off)                                          \
            s = vdotq_s32(s, vreinterpretq_s8_u8(vandq_u8(p, mask)),           \
                          vld1q_s8(a4 + (off)));                               \
            s = vdotq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p, 4)),            \
                          vld1q_s8(a4 + (off) + 16))
        PN_DOT_NIB(s0, p0, 0);
        PN_DOT_NIB(s1, p1, 32);
        PN_DOT_NIB(s2, p2, 64);
        PN_DOT_NIB(s3, p3, 96);
        #undef PN_DOT_NIB
        accv = vfmaq_f32(accv, vmulq_f32(pn_ld4h(wd + b), vld1q_f32(xd + b)),
                         vcvtq_f32_s32(pn_fold4(s0, s1, s2, s3)));
        accv = vfmaq_f32(accv, pn_ld4h(wm + b), vld1q_f32(xs + b));
    }
    float acc = vaddvq_f32(accv);
    for (; b < nb; b++) {           /* safety tail, as above */
        const uint8_t *w1 = wq + (size_t)b * (PN_QK / 2);
        const int8_t *a1 = xq + (size_t)b * PN_QK;
        uint8x16_t p = vld1q_u8(w1);
        int32x4_t s = vdotq_s32(vdupq_n_s32(0),
                                vreinterpretq_s8_u8(vandq_u8(p, mask)),
                                vld1q_s8(a1));
        s = vdotq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p, 4)),
                      vld1q_s8(a1 + 16));
        /* two statements, as pn_dot_i8 has them: a prompt's leftover q4_1
         * row comes here in a short chunk and through pn_dot_i8 in a long one */
        acc += pn_k_f16_to_f32(wd[b]) * xd[b] * (float)vaddvq_s32(s);
        acc += pn_k_f16_to_f32(wm[b]) * xs[b];
    }
    return acc;
}

/* q4_1, unpacked: nibbles to int8 lanes once per row, in true k order, so a
 * prompt chunk's worth of columns can reuse the result instead of re-masking
 * per column. A packed byte holds values 2j and 2j+1, so zip restores the
 * order. Used for the rows left over after the panels below. */
static void unpack_q4_row(int8_t *dst, const void *row, uint32_t cols) {
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (uint32_t b = 0; b < cols / PN_QK; b++) {
        uint8x16_t p = vld1q_u8(wq + (size_t)b * (PN_QK / 2));
        uint8x16_t lo = vandq_u8(p, mask), hi = vshrq_n_u8(p, 4);
        vst1q_s8(dst + (size_t)b * PN_QK,      vreinterpretq_s8_u8(vzip1q_u8(lo, hi)));
        vst1q_s8(dst + (size_t)b * PN_QK + 16, vreinterpretq_s8_u8(vzip2q_u8(lo, hi)));
    }
}

/* q4_0, fused: the same loop with the min computed instead of loaded. A q4_0
 * row is TWO ascending runs where q4_1 is three, so the group loop has one
 * fewer short stream to pull in and the epilogue drops a 64-bit load and an
 * FCVTL per four blocks - on the A76 an FCVTL issues one every two cycles
 * where a load, an FMLA and an SDOT all sustain two per cycle. What is left
 * is d*(xd*S - 8*xs) per block: three vector ops against q4_1's three plus
 * that load. The nibbles are ggml's, so the activation is in plain k order
 * and the two masked registers index it directly. */
static float dot_q40_i8(const void *row, uint32_t cols,
                        const int8_t *xq, const float *xd, const float *xs) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row;
    const uint8_t *wq = (const uint8_t *)row + pn_q40_qoff(cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const float32x4_t eight = vdupq_n_f32(8.0f);
    pn_pull1(wd, (size_t)nb * 2);        /* one scale run, as q8_0 has */
    float32x4_t accv = vdupq_n_f32(0);
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const uint8_t *w4 = wq + (size_t)b * (PN_QK / 2);
        const int8_t *a4 = xq + (size_t)b * PN_QK;
        uint8x16_t p0 = vld1q_u8(w4),      p1 = vld1q_u8(w4 + 16);
        uint8x16_t p2 = vld1q_u8(w4 + 32), p3 = vld1q_u8(w4 + 48);
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
        #define PN_DOT_NIB0(s, p, off)                                         \
            s = vdotq_s32(s, vreinterpretq_s8_u8(vandq_u8(p, mask)),           \
                          vld1q_s8(a4 + (off)));                               \
            s = vdotq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p, 4)),            \
                          vld1q_s8(a4 + (off) + 16))
        PN_DOT_NIB0(s0, p0, 0);
        PN_DOT_NIB0(s1, p1, 32);
        PN_DOT_NIB0(s2, p2, 64);
        PN_DOT_NIB0(s3, p3, 96);
        #undef PN_DOT_NIB0
        float32x4_t t = vmulq_f32(vld1q_f32(xd + b),
                                  vcvtq_f32_s32(pn_fold4(s0, s1, s2, s3)));
        t = vfmsq_f32(t, eight, vld1q_f32(xs + b));
        accv = vfmaq_f32(accv, pn_ld4h(wd + b), t);
    }
    float acc = vaddvq_f32(accv);
    for (; b < nb; b++) {           /* safety tail, as above */
        const uint8_t *w1 = wq + (size_t)b * (PN_QK / 2);
        const int8_t *a1 = xq + (size_t)b * PN_QK;
        uint8x16_t p = vld1q_u8(w1);
        int32x4_t s = vdotq_s32(vdupq_n_s32(0),
                                vreinterpretq_s8_u8(vandq_u8(p, mask)),
                                vld1q_s8(a1));
        s = vdotq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p, 4)),
                      vld1q_s8(a1 + 16));
        float d = pn_k_f16_to_f32(wd[b]);
        acc += d * (xd[b] * (float)vaddvq_s32(s) - 8.0f * xs[b]);
    }
    return acc;
}

/* ------------------------------------------------------ the row chain --- */
/*
 * The panel adds a row up as one chain of fused multiply-adds, blocks
 * ascending (a lane is a row, and its block loop is the chain); the decode
 * kernels above keep four blocks in the four lanes and fold them at the end of
 * the row, which is a different float. A prompt has to be the panel's order
 * at every T (pn_k_gemm_i8_panel), and its short chunks - a warm request's one
 * re-forwarded token, the tail of a cold one - are too narrow for the panel's
 * repack to pay. So the kernels below are the panel's order at a decode
 * kernel's shape: four rows at a time, in two passes.
 *
 * The row pass is the integer work a decode kernel does, one row at a time
 * and so one stream at a time (the row hole above is the reason: four rows
 * walked side by side would be four streams). Instead of accumulating, it
 * writes each block's float terms - d*xd, the block sum, the min - to a small
 * buffer in scratch, four blocks to a vector. The chain pass reads the four
 * rows' terms back, transposes each 4x4 tile so that a register holds one
 * block of all four rows, and runs the four chains a row to a lane. As
 * decode this cost q4_k and q6_k 9-13% and q8_0 and q4_0 nothing past the
 * spread, which is why decode does not use it (CLIMB.md, "one order", o1-o5,
 * every form that was tried).
 *
 * Buffer layout, per term: group g of four blocks is sixteen floats, row r's
 * four at 16g + 4r; the blocks past the last whole group (576 wide is 18
 * blocks) sit as one more group, block k of it at 16*ng + 4k + r, which is
 * already the rows-in-lanes order. */
#define PN_CH_PS   0    /* acc = fma(P, S, acc)              (q8_0, q4_0) */
#define PN_CH_PSM  1    /* and then acc = fma(M, xs, acc)    (q4_1)       */
#define PN_CH_PX   2    /* acc = fma(P, xd, acc)             (q6_k)       */

/* lane j of v[r] to lane r of v[j]: one block of the four rows a register */
static inline void pn_tr4(float32x4_t v[4]) {
    float32x4_t t0 = vtrn1q_f32(v[0], v[1]), t1 = vtrn2q_f32(v[0], v[1]);
    float32x4_t t2 = vtrn1q_f32(v[2], v[3]), t3 = vtrn2q_f32(v[2], v[3]);
    v[0] = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    v[1] = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    v[2] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    v[3] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

/* sixteen floats, four rows of four blocks, as four blocks of four rows.
 * Four plain loads and eight TRNs measured a little ahead of one LD4 here
 * (CLIMB.md, "one order", o3). */
static inline float32x4x4_t pn_ld_tr(const float *p) {
    float32x4x4_t v = vld1q_f32_x4(p);
    pn_tr4(v.val);
    return v;
}

/* The chain over groups [g0, g1) and, when `tail`, over the blocks past the
 * last whole group, continuing `acc`. */
static inline float32x4_t pn_chain(float32x4_t acc, const float *P, const float *S,
                                   const float *M, const float *x, uint32_t g0,
                                   uint32_t g1, uint32_t nb, int tail, const int kind) {
    for (uint32_t g = g0; g < g1; g++) {
        float32x4x4_t p = pn_ld_tr(P + 16 * g), s = p, m = p;
        float32x4_t xv = vdupq_n_f32(0);
        if (kind != PN_CH_PX) s = pn_ld_tr(S + 16 * g);
        if (kind == PN_CH_PSM) m = pn_ld_tr(M + 16 * g);
        if (kind != PN_CH_PS) xv = vld1q_f32(x + 4 * g);
        #define PN_CH_STEP(j)                                                  \
            if (kind == PN_CH_PX) acc = vfmaq_laneq_f32(acc, p.val[j], xv, j); \
            else {                                                             \
                acc = vfmaq_f32(acc, p.val[j], s.val[j]);                      \
                if (kind == PN_CH_PSM) acc = vfmaq_laneq_f32(acc, m.val[j], xv, j); \
            }
        PN_CH_STEP(0) PN_CH_STEP(1) PN_CH_STEP(2) PN_CH_STEP(3)
        #undef PN_CH_STEP
    }
    if (tail) {
        const uint32_t ng = nb / 4;
        for (uint32_t k = 0; k < nb % 4; k++) {
            const uint32_t o = 16 * ng + 4 * k;
            const float xk = x ? x[4 * ng + k] : 0.0f;
            if (kind == PN_CH_PX) { acc = vfmaq_n_f32(acc, vld1q_f32(P + o), xk); continue; }
            acc = vfmaq_f32(acc, vld1q_f32(P + o), vld1q_f32(S + o));
            if (kind == PN_CH_PSM) acc = vfmaq_n_f32(acc, vld1q_f32(M + o), xk);
        }
    }
    return acc;
}

/* q8_0's row pass: the quants are already int8 lanes in row order. */
static void row_q8(float *P, float *S, uint32_t r, const void *row,
                   uint32_t cols, const int8_t *xq, const float *xd) {
    const uint32_t nb = cols / PN_QK, ng = nb / 4;
    const uint16_t *wd = row;
    const int8_t *w = (const int8_t *)row + pn_q8_qoff(cols);
#if PN_Q8_HDR
    pn_pull1(row, (size_t)nb * 2);       /* same idea, one scale run */
#endif
    for (uint32_t g = 0; g < ng; g++) {
        const uint32_t b = 4 * g;
        const int8_t *w4 = w + (size_t)b * PN_QK;
        const int8_t *a4 = xq + (size_t)b * PN_QK;
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
        s0 = vdotq_s32(s0, vld1q_s8(w4),       vld1q_s8(a4));
        s0 = vdotq_s32(s0, vld1q_s8(w4 + 16),  vld1q_s8(a4 + 16));
        s1 = vdotq_s32(s1, vld1q_s8(w4 + 32),  vld1q_s8(a4 + 32));
        s1 = vdotq_s32(s1, vld1q_s8(w4 + 48),  vld1q_s8(a4 + 48));
        s2 = vdotq_s32(s2, vld1q_s8(w4 + 64),  vld1q_s8(a4 + 64));
        s2 = vdotq_s32(s2, vld1q_s8(w4 + 80),  vld1q_s8(a4 + 80));
        s3 = vdotq_s32(s3, vld1q_s8(w4 + 96),  vld1q_s8(a4 + 96));
        s3 = vdotq_s32(s3, vld1q_s8(w4 + 112), vld1q_s8(a4 + 112));
        vst1q_f32(S + 16 * g + 4 * r, vcvtq_f32_s32(pn_fold4(s0, s1, s2, s3)));
        vst1q_f32(P + 16 * g + 4 * r, vmulq_f32(pn_ld4h(wd + b), vld1q_f32(xd + b)));
    }
    for (uint32_t b = 4 * ng; b < nb; b++) {
        const int8_t *w1 = w + (size_t)b * PN_QK;
        const int8_t *a1 = xq + (size_t)b * PN_QK;
        int32x4_t s = vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                        vld1q_s8(w1), vld1q_s8(a1)),
                        vld1q_s8(w1 + 16), vld1q_s8(a1 + 16));
        const uint32_t o = 16 * ng + 4 * (b - 4 * ng) + r;
        S[o] = (float)vaddvq_s32(s);
        P[o] = pn_k_f16_to_f32(wd[b]) * xd[b];
    }
}

/* q4_1's row pass, fused: each block's nibbles straight into the SDOT
 * operands. `deint` is a literal. With it the activation block is [even][odd]
 * (pn_k_act_deinterleave, every chunk up to pn_short_t), so the masked and
 * the shifted register are the operands as they stand; without it, a row the
 * prefill panels left over, the activation is in order and the two are
 * zipped back into k order first. */
static inline void row_q41(float *P, float *S, float *M, uint32_t r,
                           const void *row, uint32_t cols, const int8_t *xq,
                           const float *xd, const int deint) {
    const uint32_t nb = cols / PN_QK, ng = nb / 4;
    const uint16_t *wd = row, *wm = wd + nb;
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    pn_pull_hdr(wd, wm, (size_t)nb * 2);
    #define PN_DOT_NIB(s, p, off)                                              \
        do {                                                                   \
            uint8x16_t lo_ = vandq_u8(p, mask), hi_ = vshrq_n_u8(p, 4);        \
            uint8x16_t e_ = deint ? lo_ : vzip1q_u8(lo_, hi_);                 \
            uint8x16_t o_ = deint ? hi_ : vzip2q_u8(lo_, hi_);                 \
            s = vdotq_s32(s, vreinterpretq_s8_u8(e_), vld1q_s8(a4 + (off)));   \
            s = vdotq_s32(s, vreinterpretq_s8_u8(o_), vld1q_s8(a4 + (off) + 16)); \
        } while (0)
    for (uint32_t g = 0; g < ng; g++) {
        const uint32_t b = 4 * g;
        const uint8_t *w4 = wq + (size_t)b * (PN_QK / 2);
        const int8_t *a4 = xq + (size_t)b * PN_QK;
        uint8x16_t p0 = vld1q_u8(w4),      p1 = vld1q_u8(w4 + 16);
        uint8x16_t p2 = vld1q_u8(w4 + 32), p3 = vld1q_u8(w4 + 48);
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
        PN_DOT_NIB(s0, p0, 0);
        PN_DOT_NIB(s1, p1, 32);
        PN_DOT_NIB(s2, p2, 64);
        PN_DOT_NIB(s3, p3, 96);
        vst1q_f32(S + 16 * g + 4 * r, vcvtq_f32_s32(pn_fold4(s0, s1, s2, s3)));
        vst1q_f32(P + 16 * g + 4 * r, vmulq_f32(pn_ld4h(wd + b), vld1q_f32(xd + b)));
        vst1q_f32(M + 16 * g + 4 * r, pn_ld4h(wm + b));
    }
    for (uint32_t b = 4 * ng; b < nb; b++) {
        const int8_t *a4 = xq + (size_t)b * PN_QK;
        uint8x16_t p = vld1q_u8(wq + (size_t)b * (PN_QK / 2));
        int32x4_t s = vdupq_n_s32(0);
        PN_DOT_NIB(s, p, 0);
        const uint32_t o = 16 * ng + 4 * (b - 4 * ng) + r;
        S[o] = (float)vaddvq_s32(s);
        P[o] = pn_k_f16_to_f32(wd[b]) * xd[b];
        M[o] = pn_k_f16_to_f32(wm[b]);
    }
    #undef PN_DOT_NIB
}

/* q4_0's row pass: the same loop with the min taken inside the integer. The
 * block is d*xd*sum((q-8)*a) (backend/ref), and sum((q-8)*a) is
 * sum(q*a) - 8*sum(a): the nibbles stay unsigned in the SDOT and the -8*sum(a)
 * of each block is one int32 the column carries (q40_act_bias), added after
 * the fold. A q4_0 row is TWO ascending runs where q4_1 is three, so there is
 * one fewer short stream to pull in. The nibbles are ggml's, so the
 * activation is in plain k order and the two masked registers index it
 * directly. */
static void q40_act_bias(int32_t *b, const int8_t *xq, uint32_t cols) {
    for (uint32_t u = 0; u < cols / PN_QK; u++)
        b[u] = -8 * ((int32_t)vaddlvq_s8(vld1q_s8(xq + 32 * u))
                   + (int32_t)vaddlvq_s8(vld1q_s8(xq + 32 * u + 16)));
}

static void row_q40(float *P, float *S, uint32_t r, const void *row,
                    uint32_t cols, const int8_t *xq, const float *xd,
                    const int32_t *ab) {
    const uint32_t nb = cols / PN_QK, ng = nb / 4;
    const uint16_t *wd = row;
    const uint8_t *wq = (const uint8_t *)row + pn_q40_qoff(cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    pn_pull1(wd, (size_t)nb * 2);        /* one scale run, as q8_0 has */
    #define PN_DOT_NIB0(s, p, off)                                             \
        s = vdotq_s32(s, vreinterpretq_s8_u8(vandq_u8(p, mask)),               \
                      vld1q_s8(a4 + (off)));                                   \
        s = vdotq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(p, 4)),                \
                      vld1q_s8(a4 + (off) + 16))
    for (uint32_t g = 0; g < ng; g++) {
        const uint32_t b = 4 * g;
        const uint8_t *w4 = wq + (size_t)b * (PN_QK / 2);
        const int8_t *a4 = xq + (size_t)b * PN_QK;
        uint8x16_t p0 = vld1q_u8(w4),      p1 = vld1q_u8(w4 + 16);
        uint8x16_t p2 = vld1q_u8(w4 + 32), p3 = vld1q_u8(w4 + 48);
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
        PN_DOT_NIB0(s0, p0, 0);
        PN_DOT_NIB0(s1, p1, 32);
        PN_DOT_NIB0(s2, p2, 64);
        PN_DOT_NIB0(s3, p3, 96);
        vst1q_f32(S + 16 * g + 4 * r, vcvtq_f32_s32(vaddq_s32(
                      pn_fold4(s0, s1, s2, s3), vld1q_s32(ab + b))));
        vst1q_f32(P + 16 * g + 4 * r, vmulq_f32(pn_ld4h(wd + b), vld1q_f32(xd + b)));
    }
    for (uint32_t b = 4 * ng; b < nb; b++) {
        const int8_t *a4 = xq + (size_t)b * PN_QK;
        uint8x16_t p = vld1q_u8(wq + (size_t)b * (PN_QK / 2));
        int32x4_t s = vdupq_n_s32(0);
        PN_DOT_NIB0(s, p, 0);
        const uint32_t o = 16 * ng + 4 * (b - 4 * ng) + r;
        S[o] = (float)(vaddvq_s32(s) + ab[b]);
        P[o] = pn_k_f16_to_f32(wd[b]) * xd[b];
    }
    #undef PN_DOT_NIB0
}

/* ------------------------------------------------------------- q4_k ----- */
/*
 * One 144-byte super-block is eight sub-blocks of 32, and ggml packs byte k
 * of group j as index k of sub-blocks 2j (low nibble) and 2j+1 (high) - both
 * in true k order, so unlike q4_1 this kernel wants the activation in the
 * plain order and pn_k_act_deinterleave gives it one. The body is therefore
 * the q4_1 body with twice the group: eight quant loads, eight AND, eight
 * USHR, sixteen SDOT into eight accumulators, one per sub-block.
 *
 * The epilogue is the whole difference between the two formats, and it is
 * where q4_k pays for its 16 bytes. All sixteen 6-bit fields come out of the
 * 16-byte header in seven instructions:
 *
 *   ta = TBL(hdr, [4 5 6 7 | 12 13 14 15 | 8 9 10 11 | 12 13 14 15])
 *   ta = USHL(ta, [0 x12 | -4 x4])              high nibble of scales[8..11]
 *   ta = AND (ta, [3F x4 | 0F x4 | 3F x4 | 0F x4])
 *   tb = TBL(hdr, [-- x4 | 4 5 6 7 | -- x4 | 8 9 10 11])   out of range -> 0
 *   tb = SHL(USHR(tb, 6), 4)                    the two high bits, moved up
 *   t  = ta | tb            lanes 0..7 scales, lanes 8..15 mins
 *
 * against the eight fp16 scale/min pairs - eight 64-bit loads and eight
 * FCVTLs - that q4_1 pays over the same 256 weights. tests/q4kbench prices
 * the whole thing: the unpack is 15.3 cycles a super-block and 29% of this
 * kernel's issue time, and the rest of it is 6% cheaper to issue than q4_1.
 * At the two readers decode uses it is all hidden under the read anyway -
 * deleting the unpack outright moves nothing - and the 10% of bytes q4_k does
 * not read is worth 11-12%. backend/neon-dp/CLIMB.md has the measurement.
 */
static const uint8_t pn_q4k_ia[16] = { 4,5,6,7, 12,13,14,15, 8,9,10,11, 12,13,14,15 };
static const uint8_t pn_q4k_ib[16] = { 64,64,64,64, 4,5,6,7, 64,64,64,64, 8,9,10,11 };
static const uint8_t pn_q4k_mk[16] = { 0x3F,0x3F,0x3F,0x3F, 0x0F,0x0F,0x0F,0x0F,
                                       0x3F,0x3F,0x3F,0x3F, 0x0F,0x0F,0x0F,0x0F };
static const int8_t  pn_q4k_sh[16] = { 0,0,0,0, 0,0,0,0, 0,0,0,0, -4,-4,-4,-4 };

/* lanes 0..7 of the result are the eight scales, lanes 8..15 the eight mins */
static inline uint8x16_t q4k_scales(uint8x16_t hdr) {
    const uint8x16_t ia = vld1q_u8(pn_q4k_ia), ib = vld1q_u8(pn_q4k_ib);
    const uint8x16_t mk = vld1q_u8(pn_q4k_mk);
    const int8x16_t  sh = vld1q_s8(pn_q4k_sh);
    uint8x16_t t = vandq_u8(vshlq_u8(vqtbl1q_u8(hdr, ia), sh), mk);
    uint8x16_t h = vqtbl1q_u8(hdr, ib);
    return vorrq_u8(t, vshlq_n_u8(vshrq_n_u8(h, 6), 4));
}

#define PN_Q4K_GRP(j, lo, hi)                                                  \
    { uint8x16_t p0 = vld1q_u8(q + 32 * (j));                                  \
      uint8x16_t p1 = vld1q_u8(q + 32 * (j) + 16);                             \
      const int8_t *ap = xq + 64 * (j);                                        \
      lo = vdotq_s32(lo, vreinterpretq_s8_u8(vandq_u8(p0, m4)), vld1q_s8(ap)); \
      lo = vdotq_s32(lo, vreinterpretq_s8_u8(vandq_u8(p1, m4)),                \
                     vld1q_s8(ap + 16));                                       \
      hi = vdotq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)),               \
                     vld1q_s8(ap + 32));                                       \
      hi = vdotq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)),               \
                     vld1q_s8(ap + 48)); }

static float dot_q4k_i8(const void *row, uint32_t cols,
                        const int8_t *xq, const float *xd, const float *xs) {
    const uint8_t *blk = (const uint8_t *)row;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float32x4_t accv = vdupq_n_f32(0);
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        const uint8_t *q = blk + 16;
        int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
        int32x4_t a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        uint8x16_t hdr = vld1q_u8(blk);
        PN_Q4K_GRP(0, a0, a1);
        PN_Q4K_GRP(1, a2, a3);
        PN_Q4K_GRP(2, a4, a5);
        PN_Q4K_GRP(3, a6, a7);
        float32x4_t S0 = vcvtq_f32_s32(pn_fold4(a0, a1, a2, a3));
        float32x4_t S1 = vcvtq_f32_s32(pn_fold4(a4, a5, a6, a7));
        float32x4_t dd = vcvt_f32_f16(vreinterpret_f16_u8(vget_low_u8(hdr)));
        uint8x16_t t = q4k_scales(hdr);
        uint16x8_t s16 = vmovl_u8(vget_low_u8(t));
        uint16x8_t m16 = vmovl_u8(vget_high_u8(t));
        float32x4_t sc0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(s16)));
        float32x4_t sc1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(s16)));
        float32x4_t mn0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(m16)));
        float32x4_t mn1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(m16)));
        sc0 = vmulq_laneq_f32(sc0, dd, 0);
        sc1 = vmulq_laneq_f32(sc1, dd, 0);
        mn0 = vmulq_laneq_f32(mn0, dd, 1);
        mn1 = vmulq_laneq_f32(mn1, dd, 1);
        accv = vfmaq_f32(accv, vmulq_f32(sc0, vld1q_f32(xd)), S0);
        accv = vfmaq_f32(accv, vmulq_f32(sc1, vld1q_f32(xd + 4)), S1);
        accv = vfmsq_f32(accv, mn0, vld1q_f32(xs));
        accv = vfmsq_f32(accv, mn1, vld1q_f32(xs + 4));
        blk += PN_Q4K_BB; xq += PN_QK_K; xd += 8; xs += 8;
    }
    return vaddvq_f32(accv);
}

/* q4_k's row pass: the integer half only. A super-block is two groups of
 * four sub-blocks, and the row writes the eight sub-block sums; its scales
 * and mins the chain pass takes from the four rows' headers at once, with
 * the rows already in the lanes (chain_q4k). */
static void row_q4k(float *S, uint8_t *H, uint32_t r, const void *row, uint32_t cols,
                    const int8_t *xq) {
    const uint8_t *blk = (const uint8_t *)row;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        const uint8_t *q = blk + 16;
        int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
        int32x4_t a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        PN_Q4K_GRP(0, a0, a1);
        PN_Q4K_GRP(1, a2, a3);
        PN_Q4K_GRP(2, a4, a5);
        PN_Q4K_GRP(3, a6, a7);
        vst1q_u8(H + 64 * sb + 16 * r, vld1q_u8(blk));
        float *Sg = S + 32 * sb + 4 * r;
        vst1q_f32(Sg,      vcvtq_f32_s32(pn_fold4(a0, a1, a2, a3)));
        vst1q_f32(Sg + 16, vcvtq_f32_s32(pn_fold4(a4, a5, a6, a7)));
        blk += PN_Q4K_BB; xq += PN_QK_K;
    }
}
#undef PN_Q4K_GRP

/* ------------------------------------------------------------- q6_k ----- */
/*
 * ggml's block_q6_K: ql[128], qh[64], int8 scales[16], fp16 d = 210 bytes per
 * 256 weights. value(i) = d * scales[i/16] * (q6(i) - 32).
 *
 * Two things make it a different shape from q4_k, and both cost. The scale is
 * per SIXTEEN weights where the activation's is per thirty-two, so a run is
 * exactly one SDOT into its own accumulator and two runs share an activation
 * scale - a zip instead of a broadcast. And the value carries a -32 bias that
 * has to come off the weights, because sum((q-32)a) needs a per-16 activation
 * sum this engine does not store; that is one SUB per run q4_k never pays.
 *
 * Per 128-weight half, l in 0..31, is = l/16 - llama.cpp's own loop:
 *   y[l+ 0] = (ql[l   ]&0xF) | ((qh[l]<<4)&0x30) - 32    scale is+0
 *   y[l+32] = (ql[l+32]&0xF) | ((qh[l]<<2)&0x30) - 32    scale is+2
 *   y[l+64] = (ql[l   ]>>4 ) | ((qh[l]   )&0x30) - 32    scale is+4
 *   y[l+96] = (ql[l+32]>>4 ) | ((qh[l]>>2)&0x30) - 32    scale is+6
 * so the scale of output k is scales[k/16] and each 16-lane vector is one run
 * with one scale.
 *
 * tests/q4kbench prices it: 146.1 ns per thousand weights of pure issue
 * against q8_0's 52.1, which is 4.68 ns per 32 weights against a two-reader
 * budget of 3.94 - so unlike q4_k this one is ARITHMETIC bound at two
 * readers and collects only a third of its byte saving there (-7.9% against
 * q8_0), all of it at three (-22.5%). CLIMB.md has the sweep and the ledger.
 */
#define PN_Q6K_LOAD(h)                                                         \
    const uint8_t *ql = blk + 64 * (h), *qh = blk + 128 + 32 * (h);            \
    uint8x16_t a0 = vld1q_u8(ql),      a1 = vld1q_u8(ql + 16);                 \
    uint8x16_t a2 = vld1q_u8(ql + 32), a3 = vld1q_u8(ql + 48);                 \
    uint8x16_t g0 = vld1q_u8(qh),      g1 = vld1q_u8(qh + 16)

/* the eight 16-weight runs of one half, in k order. F is how a run's six bits
 * become lanes: PN_Q6K_V carries the -32 into the weights, which is what the
 * panel's unpack wants; PN_Q6K_RAW leaves the quants at 0..63 for the decode
 * dot, which takes the bias off the activation side instead. */
#define PN_Q6K_RUNS(V, F)                                                      \
    V[0] = F(vshlq_n_u8(g0, 4), vandq_u8(a0, m4));                             \
    V[1] = F(vshlq_n_u8(g1, 4), vandq_u8(a1, m4));                             \
    V[2] = F(vshlq_n_u8(g0, 2), vandq_u8(a2, m4));                             \
    V[3] = F(vshlq_n_u8(g1, 2), vandq_u8(a3, m4));                             \
    V[4] = F(g0,                vshrq_n_u8(a0, 4));                            \
    V[5] = F(g1,                vshrq_n_u8(a1, 4));                            \
    V[6] = F(vshrq_n_u8(g0, 2), vshrq_n_u8(a2, 4));                            \
    V[7] = F(vshrq_n_u8(g1, 2), vshrq_n_u8(a3, 4))
/* One instruction does the AND that masked the shifted qh to its two bits and
 * the OR that joined it to the nibble: a bit select against the 0x30 mask.
 * gcc emits BIF, which writes into the nibble register - dead after - so the
 * constant mask survives the loop and nothing is copied. In the object file
 * `unpack_q6k_row`'s super-block goes from 24 AND + 16 ORR to 16 BIF + 8 AND,
 * sixteen instructions of seventy-six out. One decode step's matmuls on
 * granite-4.0-1b: 87.4 -> 83.9 ms, and -4.0% again on top of the bias move. */
#define PN_Q6K_RAW(hx, ql) vreinterpretq_s8_u8(vbslq_u8(m30, (hx), (ql)))
#define PN_Q6K_V(hx, ql)   vsubq_s8(PN_Q6K_RAW(hx, ql), bias)

/* the sixteen int8 scales of a super-block, times d, as four float vectors.
 * Its four SCVTFs look expensive at 2.0 cycles each and are not: they sit on
 * their own port and hide under the unpack's ALU. Widening them with
 * pn_cvt_bias instead measured 82.0 against 81.9 ms of one decode step's
 * matmuls, which is nothing, so this stayed as it was. */
static inline void q6k_scales(const unsigned char *blk, float d,
                              float32x4_t *sc) {
    int8x16_t s8 = vld1q_s8((const int8_t *)blk + 192);
    int16x8_t lo = vmovl_s8(vget_low_s8(s8)), hi = vmovl_s8(vget_high_s8(s8));
    sc[0] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  d);
    sc[1] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), d);
    sc[2] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  d);
    sc[3] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), d);
}

static inline float q6k_d(const unsigned char *blk) {
    return pn_k_f16_to_f32((uint16_t)(blk[208] | (blk[209] << 8)));
}

/* The -32, moved to the side of the product that is O(cols) instead of
 * O(rows*cols): sum((q-32)*a) = sum(q*a) - 32*sum(a), so one int32 per
 * sixteen activations replaces sixteen int8 SUBs per super-block per row.
 * Four int32 ADDs after pn_fold4 pay for all sixteen. Exact - both sides are
 * integers and |sum| stays under 16*63*128 + 32*16*128 - so the logits do not
 * move. One decode step's matmuls on granite-4.0-1b: 87.4 -> 84.7 ms. */
static void q6k_act_bias(int32_t *b, const int8_t *xq, uint32_t cols) {
    for (uint32_t u = 0; u < cols / 16; u++)
        b[u] = -32 * (int32_t)vaddlvq_s8(vld1q_s8(xq + 16 * u));
}

/* One SDOT into a fresh zero, for the q6_k decode dot below.
 *
 * Spelt vdotq_s32(vdupq_n_s32(0), ...), every seed is CSE'd into one zeroed
 * register that each SDOT's accumulator is then MOVed from, and on the A76
 * that MOV takes a slot on one of the two vector pipes where a MOVI #0 does
 * not. That loop is bound by those two pipes, has sixteen seeds a super-block,
 * and on gcc 14.2 six more register copies besides: 131 vector ops against
 * gcc 12.4's 125. Its instructions as each engine binary has them, lifted into
 * a probe with no memory system, cycles a super-block: gcc 14.2 72.55, and
 * 62.4 with this; gcc 12.4 68.95 -> 62.57; gcc 13.3 68.91 -> 62.45.
 *
 * Only gcc 14 keeps it, because only gcc 14's loop was past the memory edge:
 * decode on a Pi 5 at two readers moves -1.6% on spark-x2.5-1.7b (all q6_k),
 * -1.2% on qwen3.5-0.8b and llama-3.2-1b, -0.6% on minicpm5-1b, nothing on a
 * file with no q6_k, prefill flat. gcc 12.4 and 13.3 already decode at the
 * edge and it buys them nothing (-0.4 to +0.9%, the plus on llama-3.2-1b
 * six passes of six), so they keep the intrinsic and the object file they
 * had; clang was not measured and keeps it too. CLIMB.md, "The asm panel on
 * the build a new Pi 5 user gets", has the windows.
 *
 * The asm is the two instructions and nothing else: the loads, the unpack and
 * the order stay the compiler's. The sum is the same int32, and the logits
 * and greedy text hash the same on five files. */
static inline int32x4_t pn_sdot_z(int8x16_t w, int8x16_t a) {
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 14
    int32x4_t r;
    __asm__("movi %0.4s, #0\n\tsdot %0.4s, %1.16b, %2.16b"
            : "=&w"(r) : "w"(w), "w"(a));
    return r;
#else
    return vdotq_s32(vdupq_n_s32(0), w, a);
#endif
}

/* The same, by element, lane 0: the head of each of the two chains a column
 * in the q6_k prefill panel (PN_PANEL_COL_Q6), eight a loop iteration. There
 * the seeds are what separates the loop from its issue bound on every
 * compiler, not only on gcc 14: gcc 14.2's loop lifted into the same probe
 * goes 36.37 -> 32.90 cycles an iteration, and prefill on a Pi 5, pooled over
 * three layouts (CLIMB.md, "The asm panel on the build a new Pi 5 user gets"):
 *
 *                 spark-x2.5-1.7b  qwen3.5-0.8b  llama-3.2-1b  minicpm5-1b
 *     gcc 14.2        -5.8%           -4.5%         -1.1%         -0.7%
 *     gcc 13.3        -6.6%           -5.0%         -1.9%
 *     gcc 12.4        -2.8%           -2.3%         -0.5%
 *
 * every pass on the all-q6_k files, decode untouched. So every gcc that was
 * measured takes it; clang was not measured and keeps the intrinsic. */
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
#define PN_Q6K_PANEL_MOVI 1
#endif
static inline int32x4_t pn_sdot_z_lane0(int8x16_t w, int8x16_t a) {
#ifdef PN_Q6K_PANEL_MOVI
    int32x4_t r;
    __asm__("movi %0.4s, #0\n\tsdot %0.4s, %1.16b, %2.4b[0]"
            : "=&w"(r) : "w"(w), "w"(a));
    return r;
#else
    return vdotq_laneq_s32(vdupq_n_s32(0), w, a, 0);
#endif
}

/* q6_k, fused: unpack each run straight into its SDOT. Decode, one column. */
static float dot_q6k_i8(const void *row, uint32_t cols, const int32_t *ab,
                        const int8_t *xq, const float *xd) {
    const unsigned char *blk = (const unsigned char *)row;
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m30 = vdupq_n_u8(0x30);
    float32x4_t accv = vdupq_n_f32(0);
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        float32x4_t sc[4];
        q6k_scales(blk, q6k_d(blk), sc);
        for (int h = 0; h < 2; h++) {
            const int8_t *ap = xq + 128 * h;
            int8x16_t V[8];
            { PN_Q6K_LOAD(h); PN_Q6K_RUNS(V, PN_Q6K_RAW); }
            int32x4_t r0 = pn_sdot_z(V[0], vld1q_s8(ap));
            int32x4_t r1 = pn_sdot_z(V[1], vld1q_s8(ap + 16));
            int32x4_t r2 = pn_sdot_z(V[2], vld1q_s8(ap + 32));
            int32x4_t r3 = pn_sdot_z(V[3], vld1q_s8(ap + 48));
            int32x4_t r4 = pn_sdot_z(V[4], vld1q_s8(ap + 64));
            int32x4_t r5 = pn_sdot_z(V[5], vld1q_s8(ap + 80));
            int32x4_t r6 = pn_sdot_z(V[6], vld1q_s8(ap + 96));
            int32x4_t r7 = pn_sdot_z(V[7], vld1q_s8(ap + 112));
            int32x4_t t0 = vaddq_s32(pn_fold4(r0, r1, r2, r3),
                                     vld1q_s32(ab + 8 * h));
            int32x4_t t1 = vaddq_s32(pn_fold4(r4, r5, r6, r7),
                                     vld1q_s32(ab + 8 * h + 4));
            float32x4_t xv = vld1q_f32(xd + 4 * h);
            accv = vfmaq_f32(accv, vmulq_f32(sc[2 * h], vzip1q_f32(xv, xv)),
                             vcvtq_f32_s32(t0));
            accv = vfmaq_f32(accv, vmulq_f32(sc[2 * h + 1], vzip2q_f32(xv, xv)),
                             vcvtq_f32_s32(t1));
        }
        blk += PN_Q6K_BB; xq += PN_QK_K; xd += 8; ab += 16;
    }
    return vaddvq_f32(accv);
}

/* q6_k, unpacked: the row's int8 lanes in true k order and its per-16 scales,
 * written once so a chunk of T columns can reuse them.
 *
 * This is why q6_k does not go through the prefill panel. The panel carries
 * ONE scale per 32 weights per row and q6_k has two, so it would need a
 * second accumulator and a second epilogue inside PN_PANEL_COL - which is
 * hand-scheduled asm, gated per compiler, and priced at 17.17 against 15.43
 * MAC/cycle for that exact instruction order. Changing it for one weight type
 * would mean re-pricing it on four compilers. Unpacking once per row instead
 * keeps the expensive part off the per-column loop and leaves the panel
 * alone; what it gives up is the panel's four-row by-element amortisation. */
static void unpack_q6k_row(int8_t *dst, float *sc, const void *row,
                           uint32_t cols) {
    const unsigned char *blk = (const unsigned char *)row;
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m30 = vdupq_n_u8(0x30);
    const int8x16_t bias = vdupq_n_s8(32);
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        float32x4_t sv[4];
        q6k_scales(blk, q6k_d(blk), sv);
        for (int i = 0; i < 4; i++) vst1q_f32(sc + sb * 16 + 4 * i, sv[i]);
        for (int h = 0; h < 2; h++) {
            int8x16_t V[8];
            { PN_Q6K_LOAD(h); PN_Q6K_RUNS(V, PN_Q6K_V); }
            int8_t *o = dst + (size_t)sb * PN_QK_K + 128 * h;
            for (int i = 0; i < 8; i++) vst1q_s8(o + 16 * i, V[i]);
        }
        blk += PN_Q6K_BB;
    }
}

/* one column against an unpacked q6_k row */
static float dot_q6k_unpacked(const int8_t *w, const float *sc, uint32_t cols,
                              const int8_t *xq, const float *xd) {
    float32x4_t accv = vdupq_n_f32(0);
    for (uint32_t u = 0; u + 8 <= cols / 16; u += 8) {       /* one super-block */
        const int8_t *w8 = w + (size_t)u * 16;
        const int8_t *a8 = xq + (size_t)u * 16;
        int32x4_t r0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w8),       vld1q_s8(a8));
        int32x4_t r1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w8 + 16),  vld1q_s8(a8 + 16));
        int32x4_t r2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w8 + 32),  vld1q_s8(a8 + 32));
        int32x4_t r3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w8 + 48),  vld1q_s8(a8 + 48));
        int32x4_t r4 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w8 + 64),  vld1q_s8(a8 + 64));
        int32x4_t r5 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w8 + 80),  vld1q_s8(a8 + 80));
        int32x4_t r6 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w8 + 96),  vld1q_s8(a8 + 96));
        int32x4_t r7 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w8 + 112), vld1q_s8(a8 + 112));
        float32x4_t xv = vld1q_f32(xd + u / 2);
        accv = vfmaq_f32(accv, vmulq_f32(vld1q_f32(sc + u), vzip1q_f32(xv, xv)),
                         vcvtq_f32_s32(pn_fold4(r0, r1, r2, r3)));
        accv = vfmaq_f32(accv, vmulq_f32(vld1q_f32(sc + u + 4), vzip2q_f32(xv, xv)),
                         vcvtq_f32_s32(pn_fold4(r4, r5, r6, r7)));
    }
    return vaddvq_f32(accv);
}

static void q6k_act_bias_eo(int32_t *b, const int8_t *xq, uint32_t cols) {
    /* in each eight runs, the even ones first: [0 2 4 6 1 3 5 7], the order
     * row_q6k folds them in (q6k_act_bias is the decode kernel's) */
    for (uint32_t u = 0; u < cols / 16; u++)
        b[(u & ~7u) + (u & 1) * 4 + ((u & 7) >> 1)] =
            -32 * (int32_t)vaddlvq_s8(vld1q_s8(xq + 16 * u));
}

/* the sixteen scales times d, each half's even runs and then its odd ones:
 * sc[2h] is runs 0 2 4 6 of half h, sc[2h+1] runs 1 3 5 7 */
static const uint8_t pn_q6k_eo[16] = { 0,2,4,6, 1,3,5,7, 8,10,12,14, 9,11,13,15 };
static inline void q6k_scales_eo(const unsigned char *blk, float d,
                                 float32x4_t *sc) {
    int8x16_t s8 = vreinterpretq_s8_u8(vqtbl1q_u8(vld1q_u8(blk + 192),
                                                  vld1q_u8(pn_q6k_eo)));
    int16x8_t lo = vmovl_s8(vget_low_s8(s8)), hi = vmovl_s8(vget_high_s8(s8));
    sc[0] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  d);
    sc[1] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), d);
    sc[2] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  d);
    sc[3] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), d);
}

/* q6_k's row pass, fused: unpack each run straight into its SDOT. Each half
 * of a super-block is one group of four 32-weight blocks, and a block's term
 * is its pair of runs as backend/ref takes them: (d*sc_a)*S_a, then the
 * second run fused onto it. The chain multiplies the pair by xd. */
static void row_q6k(float *P, uint32_t r, const void *row, uint32_t cols,
                    const int32_t *ab, const int8_t *xq) {
    const unsigned char *blk = (const unsigned char *)row;
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m30 = vdupq_n_u8(0x30);
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        float32x4_t sc[4];
        q6k_scales_eo(blk, q6k_d(blk), sc);
        for (int h = 0; h < 2; h++) {
            const int8_t *ap = xq + 128 * h;
            int8x16_t V[8];
            { PN_Q6K_LOAD(h); PN_Q6K_RUNS(V, PN_Q6K_RAW); }
            int32x4_t r0 = pn_sdot_z(V[0], vld1q_s8(ap));
            int32x4_t r1 = pn_sdot_z(V[1], vld1q_s8(ap + 16));
            int32x4_t r2 = pn_sdot_z(V[2], vld1q_s8(ap + 32));
            int32x4_t r3 = pn_sdot_z(V[3], vld1q_s8(ap + 48));
            int32x4_t r4 = pn_sdot_z(V[4], vld1q_s8(ap + 64));
            int32x4_t r5 = pn_sdot_z(V[5], vld1q_s8(ap + 80));
            int32x4_t r6 = pn_sdot_z(V[6], vld1q_s8(ap + 96));
            int32x4_t r7 = pn_sdot_z(V[7], vld1q_s8(ap + 112));
            /* a block is a pair of runs, 2j and 2j+1: the four blocks'
             * first runs folded into one vector and their second into
             * another, so lane j is block j of the half */
            int32x4_t te = vaddq_s32(pn_fold4(r0, r2, r4, r6), vld1q_s32(ab + 8 * h));
            int32x4_t to = vaddq_s32(pn_fold4(r1, r3, r5, r7), vld1q_s32(ab + 8 * h + 4));
            float32x4_t p = vmulq_f32(sc[2 * h], vcvtq_f32_s32(te));
            p = vfmaq_f32(p, sc[2 * h + 1], vcvtq_f32_s32(to));
            vst1q_f32(P + 32 * sb + 16 * h + 4 * r, p);
        }
        blk += PN_Q6K_BB; xq += PN_QK_K; ab += 16;
    }
}


/* The four rows' sixteen header bytes each, transposed so that every 32-bit
 * lane group is one field of the four rows: out[i] holds fields 4i..4i+3,
 * field f's four bytes at lanes 4(f%4)..4(f%4)+3, row r at +r. Two levels
 * of zips, eight instructions for sixteen fields of four rows. */
static inline void pn_tr4x16(uint8x16_t t0, uint8x16_t t1, uint8x16_t t2,
                             uint8x16_t t3, uint8x16_t out[4]) {
    uint16x8_t a = vreinterpretq_u16_u8(vzip1q_u8(t0, t1));
    uint16x8_t b = vreinterpretq_u16_u8(vzip2q_u8(t0, t1));
    uint16x8_t c = vreinterpretq_u16_u8(vzip1q_u8(t2, t3));
    uint16x8_t d = vreinterpretq_u16_u8(vzip2q_u8(t2, t3));
    out[0] = vreinterpretq_u8_u16(vzip1q_u16(a, c));
    out[1] = vreinterpretq_u8_u16(vzip2q_u16(a, c));
    out[2] = vreinterpretq_u8_u16(vzip1q_u16(b, d));
    out[3] = vreinterpretq_u8_u16(vzip2q_u16(b, d));
}

/* q4_k's chain pass, over four rows whose sums row_q4k has written. The
 * four headers are read again - out of L1, the rows were just walked - and
 * their sixteen 6-bit fields transposed as bytes (pn_tr4x16), so the
 * widening that turns them into scales and mins is the one-row kernel's,
 * field for field, with the rows already in the lanes. */
static float32x4_t chain_q4k(float32x4_t acc, const uint8_t *H, const float *S,
                             uint32_t sb0, uint32_t sb1,
                             const float *xd, const float *xs) {
    for (uint32_t sb = sb0; sb < sb1; sb++) {
        const uint8_t *b0 = H + 64 * sb, *b1 = b0 + 16, *b2 = b0 + 32, *b3 = b0 + 48;
        /* d and dmin of the four rows, as [d0 m0 d1 m1 | d2 m2 d3 m3] */
        uint32x4_t hd = vdupq_n_u32(0);
        hd = vld1q_lane_u32((const uint32_t *)(const void *)b0, hd, 0);
        hd = vld1q_lane_u32((const uint32_t *)(const void *)b1, hd, 1);
        hd = vld1q_lane_u32((const uint32_t *)(const void *)b2, hd, 2);
        hd = vld1q_lane_u32((const uint32_t *)(const void *)b3, hd, 3);
        float32x4_t dlo = vcvt_f32_f16(vreinterpret_f16_u32(vget_low_u32(hd)));
        float32x4_t dhi = vcvt_high_f32_f16(vreinterpretq_f16_u32(hd));
        float32x4_t D = vuzp1q_f32(dlo, dhi), DM = vuzp2q_f32(dlo, dhi);
        uint8x16_t f[4];
        pn_tr4x16(q4k_scales(vld1q_u8(b0)), q4k_scales(vld1q_u8(b1)),
                  q4k_scales(vld1q_u8(b2)), q4k_scales(vld1q_u8(b3)), f);
        float32x4x4_t s0 = pn_ld_tr(S + 32 * sb), s1 = pn_ld_tr(S + 32 * sb + 16);
        const float32x4_t xd0 = vld1q_f32(xd + (size_t)sb * 8), xd1 = vld1q_f32(xd + (size_t)sb * 8 + 4);
        const float32x4_t xs0 = vld1q_f32(xs + (size_t)sb * 8), xs1 = vld1q_f32(xs + (size_t)sb * 8 + 4);
        /* field k of the four rows: 0..7 the scales, 8..15 the mins */
        #define PN_FLD(k) vcvtq_f32_u32(((k) % 4) < 2                           \
            ? vmovl_u16(((k) % 2) ? vget_high_u16(vmovl_u8(vget_low_u8(f[(k) / 4])))   \
                                  : vget_low_u16(vmovl_u8(vget_low_u8(f[(k) / 4]))))   \
            : vmovl_u16(((k) % 2) ? vget_high_u16(vmovl_high_u8(f[(k) / 4]))           \
                                  : vget_low_u16(vmovl_high_u8(f[(k) / 4]))))
        /* sub-block s: fma((d*sc)*xd, S, acc), then fma(-(dmin*m), xs, acc) */
        #define PN_SUB(s, SV, XD, XS)                                          \
            acc = vfmaq_f32(acc, vmulq_laneq_f32(vmulq_f32(PN_FLD(s), D), XD, (s) % 4), SV); \
            acc = vfmsq_laneq_f32(acc, vmulq_f32(PN_FLD((s) + 8), DM), XS, (s) % 4)
        PN_SUB(0, s0.val[0], xd0, xs0); PN_SUB(1, s0.val[1], xd0, xs0);
        PN_SUB(2, s0.val[2], xd0, xs0); PN_SUB(3, s0.val[3], xd0, xs0);
        PN_SUB(4, s1.val[0], xd1, xs1); PN_SUB(5, s1.val[1], xd1, xs1);
        PN_SUB(6, s1.val[2], xd1, xs1); PN_SUB(7, s1.val[3], xd1, xs1);
        #undef PN_SUB
        #undef PN_FLD
    }
    return acc;
}

/* ------------------------------------- four rows against one column --- */

/* The row passes' buffers, in the caller's scratch: three terms of
 * (groups + 1) * 16 floats, then the integer biases of up to PN_BIAS_T
 * activation columns at cols/16 words each (q6_k's run, which holds q4_0's
 * cols/32). About 3.5*cols bytes, inside the panel's share of the scratch,
 * which is never in use at the same time. */
#define PN_BIAS_T 8
_Static_assert(PN_PROMPT_T <= PN_BIAS_T && PN_PROMPT_T_Q8 <= PN_BIAS_T,
               "a prompt's short chunk is one bias table a column");
typedef struct { float *P, *S, *M; } pn_tbuf;
typedef struct { pn_tbuf t[1]; int32_t *ab; } pn_cbuf;

static inline size_t pn_tbuf_floats(uint32_t cols) {
    return ((size_t)cols / PN_QK / 4 + 1) * 16;
}

static inline pn_cbuf pn_cbuf_at(void *scratch, uint32_t cols) {
    const size_t n = pn_tbuf_floats(cols);
    float *f = (float *)(((uintptr_t)scratch + 15) & ~(uintptr_t)15);
    pn_cbuf c = { { { f, f + n, f + 2 * n } }, (int32_t *)(f + 3 * n) };
    return c;
}

static inline size_t pn_cbuf_bytes(uint32_t widest) {
    return (3 * pn_tbuf_floats(widest) + 4) * sizeof(float)
         + (size_t)PN_BIAS_T * (widest / 16) * sizeof(int32_t);
}

/* the integer bias of one activation column, for the two types that have
 * one: -32*sum per sixteen for q6_k, -8*sum per thirty-two for q4_0 */
static inline void pn_act_bias(int32_t *ab, uint32_t type, const int8_t *xq,
                               uint32_t cols) {
    if (type == PN_Q6_K) q6k_act_bias_eo(ab, xq, cols);
    else if (type == PN_Q4_0) q40_act_bias(ab, xq, cols);
}

/* one activation column as the row passes read it */
typedef struct { const int8_t *q; const float *d, *s; const int32_t *ab; } pn_col;

/* Four rows against one column: the four row passes, then the chain. The
 * row passes are spelt out with a literal row index rather than looped,
 * which is worth 10-15% of q4_k's bandwidth at two readers on gcc 12.2: the
 * looped form compiled to an inner loop two readers could no longer feed
 * the memory system from (CLIMB.md, "one order", o5). */
static float32x4_t pn_unit(const char *const R[4], uint32_t type, uint32_t cols,
                           const pn_col *c, const pn_tbuf *b, int deint) {
    const uint32_t nb = cols / PN_QK, ng = nb / 4;
    const float32x4_t z = vdupq_n_f32(0);
    #define PN_ROWS4(call) { call(0); call(1); call(2); call(3); }
    switch (type) {
    case PN_Q4_1:
        if (deint) {
            #define PN_R(r) row_q41(b->P, b->S, b->M, r, R[r], cols, c->q, c->d, 1)
            PN_ROWS4(PN_R)
            #undef PN_R
        } else {
            #define PN_R(r) row_q41(b->P, b->S, b->M, r, R[r], cols, c->q, c->d, 0)
            PN_ROWS4(PN_R)
            #undef PN_R
        }
        return pn_chain(z, b->P, b->S, b->M, c->s, 0, ng, nb, 1, PN_CH_PSM);
    case PN_Q4_0:
        #define PN_R(r) row_q40(b->P, b->S, r, R[r], cols, c->q, c->d, c->ab)
        PN_ROWS4(PN_R)
        #undef PN_R
        return pn_chain(z, b->P, b->S, NULL, NULL, 0, ng, nb, 1, PN_CH_PS);
    case PN_Q4_K:
        #define PN_R(r) row_q4k(b->S, (uint8_t *)b->P, r, R[r], cols, c->q)
        PN_ROWS4(PN_R)
        #undef PN_R
        return chain_q4k(z, (const uint8_t *)b->P, b->S, 0, pn_nsuper(cols), c->d, c->s);
    case PN_Q6_K:
        #define PN_R(r) row_q6k(b->P, r, R[r], cols, c->ab, c->q)
        PN_ROWS4(PN_R)
        #undef PN_R
        return pn_chain(z, b->P, NULL, NULL, c->d, 0, ng, nb, 1, PN_CH_PX);
    default:
        #define PN_R(r) row_q8(b->P, b->S, r, R[r], cols, c->q, c->d)
        PN_ROWS4(PN_R)
        #undef PN_R
        return pn_chain(z, b->P, b->S, NULL, NULL, 0, ng, nb, 1, PN_CH_PS);
    }
    #undef PN_ROWS4
}

/* Rows [r0, r1), whole groups of four, against the T <= PN_BIAS_T columns
 * of a chunk: the group outer, so that its rows come out of DRAM for the first
 * column and out of L1 for the rest. */
static void gemm_chain(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                       const char *wb, size_t row_bytes, uint32_t type,
                       uint32_t cols, const pn_act8 *a, const pn_cbuf *cb, int deint) {
    pn_col col[PN_BIAS_T];
    for (uint32_t t = 0; t < a->T; t++) {
        const int8_t *q = a->q + (size_t)t * a->q_stride;
        int32_t *ab = cb->ab + (size_t)t * (cols / 16);
        pn_act_bias(ab, type, q, cols);
        col[t] = (pn_col){ q, a->d + (size_t)t * a->b_stride,
                           a->s + (size_t)t * a->b_stride, ab };
    }
    for (uint32_t r = r0; r + 4 <= r1; r += 4) {
        const char *R[4];
        for (uint32_t k = 0; k < 4; k++) R[k] = wb + (size_t)(r + k) * row_bytes;
        for (uint32_t t = 0; t < a->T; t++)
            vst1q_f32(out + (size_t)t * out_stride + r,
                      pn_unit(R, type, cols, &col[t], &cb->t[0], deint));
    }
}

/* --------------------------------------------- the verify chunk (T<=8) -- */
/*
 * Prompt-lookup decoding verifies k drafted tokens as one forward of 1+k, so
 * there is a third shape between the two above: a handful of columns, which
 * reads the weights once like decode and does T times the dot products.
 *
 * The panel below is the wrong kernel for it, and not because it is slow per
 * column - measured per column it is the faster of the two. It is wrong
 * because it does its DRAM read and its arithmetic in separate phases:
 * pack_q4_panel walks four rows out of memory with nothing to do while it
 * waits, and panel_gemm then runs entirely out of L1 with no memory traffic
 * left to hide under. Over T its cost is a straight line - 37.1 + 4.41*T ms
 * for the 168 layer matmuls of one MiniCPM5-1B forward - which is an
 * intercept at the memory floor with a full column price stacked on top of
 * it, rather than under it.
 *
 * So a short chunk does the opposite of a panel: walk one row, unpack four
 * blocks of nibbles into registers, and run every column of the chunk against
 * them before they are dropped. Nothing is written and no weight is read
 * twice, so each column's arithmetic sits on top of the same row's cache miss
 * and a chunk of four or fewer stays at the memory floor. Pi 5, MiniCPM5-1B
 * at position 256, the 168 layer matmuls of one forward:
 *
 *   T                 2      3      4      5      6      8
 *   panel          49.2   54.0   54.8   59.6   65.1   72.4  ms
 *   here           41.8   42.1   43.8   49.7   56.2   67.3  ms
 *   memory floor   39.3 at every T (the same calls with a T=1 dot in them,
 *                  463 MB on four threads)
 *
 * Six columns at a time is the width that fits: eight unpacked weight
 * vectors, four block sums, two scale vectors and the mask leave room for six
 * accumulators, and gcc opens a 512-byte stack frame at seven. A wider chunk
 * walks the row again for the rest of its columns, out of L1.
 */
#define PN_SMALL_C 6      /* columns held against one register-load of weights */

/* NC columns of the chunk against one q4_1 row. NC is a compile-time
 * constant at every call site, so the column loops unroll and the
 * accumulators stay in registers. */
static inline void dot_q4_multi(float *out, uint32_t out_stride, uint32_t r,
                                const void *row, uint32_t cols,
                                const pn_act8 *a, uint32_t t0, size_t ahead,
                                const uint32_t NC) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row, *wm = wd + nb;
    const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8_t *aq[PN_SMALL_C];
    const float  *ad[PN_SMALL_C], *as[PN_SMALL_C];
    float32x4_t acc[PN_SMALL_C];
    for (uint32_t t = 0; t < NC; t++) {
        aq[t] = a->q + (size_t)(t0 + t) * a->q_stride;
        ad[t] = a->d + (size_t)(t0 + t) * a->b_stride;
        as[t] = a->s + (size_t)(t0 + t) * a->b_stride;
        acc[t] = vdupq_n_f32(0);
    }
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const uint8_t *w4 = wq + (size_t)b * (PN_QK / 2);
        /* one line of a later row per group, which is exactly the rate the
         * group consumes them at */
        __builtin_prefetch(w4 + ahead);
        uint8x16_t p0 = vld1q_u8(w4),      p1 = vld1q_u8(w4 + 16);
        uint8x16_t p2 = vld1q_u8(w4 + 32), p3 = vld1q_u8(w4 + 48);
        /* [even weights][odd weights] per block, which is the order
         * pn_k_act_deinterleave puts the activation in */
        int8x16_t e0 = vreinterpretq_s8_u8(vandq_u8(p0, mask));
        int8x16_t o0 = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
        int8x16_t e1 = vreinterpretq_s8_u8(vandq_u8(p1, mask));
        int8x16_t o1 = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
        int8x16_t e2 = vreinterpretq_s8_u8(vandq_u8(p2, mask));
        int8x16_t o2 = vreinterpretq_s8_u8(vshrq_n_u8(p2, 4));
        int8x16_t e3 = vreinterpretq_s8_u8(vandq_u8(p3, mask));
        int8x16_t o3 = vreinterpretq_s8_u8(vshrq_n_u8(p3, 4));
        float32x4_t dv = pn_ld4h(wd + b), mv = pn_ld4h(wm + b);
        for (uint32_t t = 0; t < NC; t++) {
            const int8_t *a4 = aq[t] + (size_t)b * PN_QK;
            int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
            s0 = vdotq_s32(s0, e0, vld1q_s8(a4));
            s0 = vdotq_s32(s0, o0, vld1q_s8(a4 + 16));
            s1 = vdotq_s32(s1, e1, vld1q_s8(a4 + 32));
            s1 = vdotq_s32(s1, o1, vld1q_s8(a4 + 48));
            s2 = vdotq_s32(s2, e2, vld1q_s8(a4 + 64));
            s2 = vdotq_s32(s2, o2, vld1q_s8(a4 + 80));
            s3 = vdotq_s32(s3, e3, vld1q_s8(a4 + 96));
            s3 = vdotq_s32(s3, o3, vld1q_s8(a4 + 112));
            acc[t] = vfmaq_f32(acc[t], vmulq_f32(dv, vld1q_f32(ad[t] + b)),
                               vcvtq_f32_s32(pn_fold4(s0, s1, s2, s3)));
            acc[t] = vfmaq_f32(acc[t], mv, vld1q_f32(as[t] + b));
        }
    }
    for (uint32_t t = 0; t < NC; t++) {
        float s = vaddvq_f32(acc[t]);
        for (uint32_t bb = b; bb < nb; bb++) {     /* nb under four: the 32-,
                                                    * 64- and 96-wide kcheck
                                                    * cases and nothing real */
            const uint8_t *w1 = wq + (size_t)bb * (PN_QK / 2);
            const int8_t *a1 = aq[t] + (size_t)bb * PN_QK;
            uint8x16_t p = vld1q_u8(w1);
            int32x4_t v = vdotq_s32(vdupq_n_s32(0),
                                    vreinterpretq_s8_u8(vandq_u8(p, mask)),
                                    vld1q_s8(a1));
            v = vdotq_s32(v, vreinterpretq_s8_u8(vshrq_n_u8(p, 4)),
                          vld1q_s8(a1 + 16));
            s += pn_k_f16_to_f32(wd[bb]) * ad[t][bb] * (float)vaddvq_s32(v)
               + pn_k_f16_to_f32(wm[bb]) * as[t][bb];
        }
        out[(size_t)(t0 + t) * out_stride + r] = s;
    }
}

/* The same for q4_0: the same eight masked registers, the same SDOTs, and the
 * same three vector ops per column - the min is -8d, so what leaves is the
 * `wm` load and its FCVTL in the row loop, not work in the column body. The
 * activation is in plain k order. */
static inline void dot_q40_multi(float *out, uint32_t out_stride, uint32_t r,
                                 const void *row, uint32_t cols,
                                 const pn_act8 *a, uint32_t t0, size_t ahead,
                                 const uint32_t NC) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row;
    const uint8_t *wq = (const uint8_t *)row + pn_q40_qoff(cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const float32x4_t eight = vdupq_n_f32(8.0f);
    const int8_t *aq[PN_SMALL_C];
    const float  *ad[PN_SMALL_C], *as[PN_SMALL_C];
    float32x4_t acc[PN_SMALL_C];
    for (uint32_t t = 0; t < NC; t++) {
        aq[t] = a->q + (size_t)(t0 + t) * a->q_stride;
        ad[t] = a->d + (size_t)(t0 + t) * a->b_stride;
        as[t] = a->s + (size_t)(t0 + t) * a->b_stride;
        acc[t] = vdupq_n_f32(0);
    }
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const uint8_t *w4 = wq + (size_t)b * (PN_QK / 2);
        __builtin_prefetch(w4 + ahead);
        uint8x16_t p0 = vld1q_u8(w4),      p1 = vld1q_u8(w4 + 16);
        uint8x16_t p2 = vld1q_u8(w4 + 32), p3 = vld1q_u8(w4 + 48);
        /* [k 0..15][k 16..31] per block, which is plain order */
        int8x16_t e0 = vreinterpretq_s8_u8(vandq_u8(p0, mask));
        int8x16_t o0 = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
        int8x16_t e1 = vreinterpretq_s8_u8(vandq_u8(p1, mask));
        int8x16_t o1 = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
        int8x16_t e2 = vreinterpretq_s8_u8(vandq_u8(p2, mask));
        int8x16_t o2 = vreinterpretq_s8_u8(vshrq_n_u8(p2, 4));
        int8x16_t e3 = vreinterpretq_s8_u8(vandq_u8(p3, mask));
        int8x16_t o3 = vreinterpretq_s8_u8(vshrq_n_u8(p3, 4));
        float32x4_t dv = pn_ld4h(wd + b);
        for (uint32_t t = 0; t < NC; t++) {
            const int8_t *a4 = aq[t] + (size_t)b * PN_QK;
            int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
            s0 = vdotq_s32(s0, e0, vld1q_s8(a4));
            s0 = vdotq_s32(s0, o0, vld1q_s8(a4 + 16));
            s1 = vdotq_s32(s1, e1, vld1q_s8(a4 + 32));
            s1 = vdotq_s32(s1, o1, vld1q_s8(a4 + 48));
            s2 = vdotq_s32(s2, e2, vld1q_s8(a4 + 64));
            s2 = vdotq_s32(s2, o2, vld1q_s8(a4 + 80));
            s3 = vdotq_s32(s3, e3, vld1q_s8(a4 + 96));
            s3 = vdotq_s32(s3, o3, vld1q_s8(a4 + 112));
            float32x4_t tv = vmulq_f32(vld1q_f32(ad[t] + b),
                                       vcvtq_f32_s32(pn_fold4(s0, s1, s2, s3)));
            tv = vfmsq_f32(tv, eight, vld1q_f32(as[t] + b));
            acc[t] = vfmaq_f32(acc[t], dv, tv);
        }
    }
    for (uint32_t t = 0; t < NC; t++) {
        float s = vaddvq_f32(acc[t]);
        for (uint32_t bb = b; bb < nb; bb++) {     /* safety tail, as above */
            const uint8_t *w1 = wq + (size_t)bb * (PN_QK / 2);
            const int8_t *a1 = aq[t] + (size_t)bb * PN_QK;
            uint8x16_t p = vld1q_u8(w1);
            int32x4_t v = vdotq_s32(vdupq_n_s32(0),
                                    vreinterpretq_s8_u8(vandq_u8(p, mask)),
                                    vld1q_s8(a1));
            v = vdotq_s32(v, vreinterpretq_s8_u8(vshrq_n_u8(p, 4)),
                          vld1q_s8(a1 + 16));
            s += pn_k_f16_to_f32(wd[bb])
               * (ad[t][bb] * (float)vaddvq_s32(v) - 8.0f * as[t][bb]);
        }
        out[(size_t)(t0 + t) * out_stride + r] = s;
    }
}

/* The same for q8_0, whose quants are already int8 lanes in row order: the
 * unpack disappears and so does the per-block min. */
static inline void dot_q8_multi(float *out, uint32_t out_stride, uint32_t r,
                                const void *row, uint32_t cols,
                                const pn_act8 *a, uint32_t t0, size_t ahead,
                                const uint32_t NC) {
    const uint32_t nb = cols / PN_QK;
    const uint16_t *wd = row;
    const int8_t *wq = (const int8_t *)row + pn_q8_qoff(cols);
    const int8_t *aq[PN_SMALL_C];
    const float  *ad[PN_SMALL_C];
    float32x4_t acc[PN_SMALL_C];
    for (uint32_t t = 0; t < NC; t++) {
        aq[t] = a->q + (size_t)(t0 + t) * a->q_stride;
        ad[t] = a->d + (size_t)(t0 + t) * a->b_stride;
        acc[t] = vdupq_n_f32(0);
    }
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const int8_t *w4 = wq + (size_t)b * PN_QK;
        __builtin_prefetch(w4 + ahead);
        __builtin_prefetch(w4 + ahead + 64);
        int8x16_t w0 = vld1q_s8(w4),      w1 = vld1q_s8(w4 + 16);
        int8x16_t w2 = vld1q_s8(w4 + 32), w3 = vld1q_s8(w4 + 48);
        int8x16_t w4v = vld1q_s8(w4 + 64), w5 = vld1q_s8(w4 + 80);
        int8x16_t w6 = vld1q_s8(w4 + 96), w7 = vld1q_s8(w4 + 112);
        float32x4_t dv = pn_ld4h(wd + b);
        for (uint32_t t = 0; t < NC; t++) {
            const int8_t *a4 = aq[t] + (size_t)b * PN_QK;
            int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
            s0 = vdotq_s32(s0, w0,  vld1q_s8(a4));
            s0 = vdotq_s32(s0, w1,  vld1q_s8(a4 + 16));
            s1 = vdotq_s32(s1, w2,  vld1q_s8(a4 + 32));
            s1 = vdotq_s32(s1, w3,  vld1q_s8(a4 + 48));
            s2 = vdotq_s32(s2, w4v, vld1q_s8(a4 + 64));
            s2 = vdotq_s32(s2, w5,  vld1q_s8(a4 + 80));
            s3 = vdotq_s32(s3, w6,  vld1q_s8(a4 + 96));
            s3 = vdotq_s32(s3, w7,  vld1q_s8(a4 + 112));
            acc[t] = vfmaq_f32(acc[t], vmulq_f32(dv, vld1q_f32(ad[t] + b)),
                               vcvtq_f32_s32(pn_fold4(s0, s1, s2, s3)));
        }
    }
    for (uint32_t t = 0; t < NC; t++) {
        float s = vaddvq_f32(acc[t]);
        for (uint32_t bb = b; bb < nb; bb++) {     /* safety tail, as above */
            const int8_t *w1 = wq + (size_t)bb * PN_QK;
            const int8_t *a1 = aq[t] + (size_t)bb * PN_QK;
            int32x4_t v = vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                            vld1q_s8(w1), vld1q_s8(a1)),
                            vld1q_s8(w1 + 16), vld1q_s8(a1 + 16));
            s += pn_k_f16_to_f32(wd[bb]) * ad[t][bb] * (float)vaddvq_s32(v);
        }
        out[(size_t)(t0 + t) * out_stride + r] = s;
    }
}

/* One row, every column of the chunk, in groups of at most PN_SMALL_C. The
 * switch is what makes NC a constant inside the kernels above; a chunk wider
 * than that runs the row twice out of L1, which costs one re-load of the
 * weights and is cheaper than the spill a wider register block takes. */
static void gemm_small(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                       const char *w, size_t row_bytes, uint32_t type,
                       uint32_t cols, const pn_act8 *a) {
    /* Column groups of equal width rather than full ones and a remainder: a
     * group is a whole re-load of the weights whatever it is one column or
     * six wide, so 4+4 beats 6+2 and 3+2 beats 4+1. */
    uint32_t ngrp = (a->T + PN_SMALL_C - 1) / PN_SMALL_C;
    uint32_t wide = (a->T + ngrp - 1) / ngrp;
    /* How far ahead the prefetch below reaches, in rows. A narrow chunk is
     * still memory bound and reaching further only adds pressure; a wide one
     * spends long enough on each row to need the depth. Layer matmuls of one
     * MiniCPM5-1B forward, rows ahead 1 / 3: T=2 41.4 / 42.8 ms, T=5 52.2 /
     * 49.6, T=8 68.3 / 66.7. Six rows ahead is worse than three everywhere. */
    size_t ahead = (a->T < 4 ? 1u : 3u) * row_bytes;
    for (uint32_t r = r0; r < r1; r++) {
        const void *row = w + (size_t)r * row_bytes;
        for (uint32_t t0 = 0; t0 < a->T; t0 += wide) {
            uint32_t nc = a->T - t0;
            if (nc > wide) nc = wide;
            #define PN_SMALL_CASE(fn, N) \
                case N: fn(out, out_stride, r, row, cols, a, t0, ahead, N); break
            if (type == PN_Q4_1) switch (nc) {
                PN_SMALL_CASE(dot_q4_multi, 1); PN_SMALL_CASE(dot_q4_multi, 2);
                PN_SMALL_CASE(dot_q4_multi, 3); PN_SMALL_CASE(dot_q4_multi, 4);
                PN_SMALL_CASE(dot_q4_multi, 5);
                default: dot_q4_multi(out, out_stride, r, row, cols, a, t0, ahead, 6); break;
            } else if (type == PN_Q4_0) switch (nc) {
                PN_SMALL_CASE(dot_q40_multi, 1); PN_SMALL_CASE(dot_q40_multi, 2);
                PN_SMALL_CASE(dot_q40_multi, 3); PN_SMALL_CASE(dot_q40_multi, 4);
                PN_SMALL_CASE(dot_q40_multi, 5);
                default: dot_q40_multi(out, out_stride, r, row, cols, a, t0, ahead, 6); break;
            } else switch (nc) {
                PN_SMALL_CASE(dot_q8_multi, 1); PN_SMALL_CASE(dot_q8_multi, 2);
                PN_SMALL_CASE(dot_q8_multi, 3); PN_SMALL_CASE(dot_q8_multi, 4);
                PN_SMALL_CASE(dot_q8_multi, 5);
                default: dot_q8_multi(out, out_stride, r, row, cols, a, t0, ahead, 6); break;
            }
            #undef PN_SMALL_CASE
        }
    }
}

/* ------------------------------------------------- prefill panel GEMM --- */
/*
 * Decode reads each weight once, so it lives or dies by memory bandwidth. A
 * prompt chunk is the opposite: the same row feeds every column of the chunk,
 * every byte comes out of L1, and the cost is purely how many instructions
 * each multiply-accumulate takes. The one-row-at-a-time kernel above needs
 * two loads per SDOT and a horizontal fold per block, and measured 0.31
 * instructions per MAC.
 *
 * The by-element form of SDOT fixes both. vdotq_laneq_s32 accumulates one
 * lane per *row*, so if four rows are interleaved four bytes at a time, a
 * block's four row-sums land in four lanes of one vector — no horizontal
 * reduction at all — and the eight weight vectors that cover a block are
 * shared across four columns at once. Repacking costs one pass over the row
 * and is amortised over the whole chunk.
 */
#define PN_PR 4   /* rows per panel: one per lane of the int32 accumulator */

/* 4x4 transpose of 32-bit lanes: group g of the output takes lane g of each
 * of the four input rows. */
static inline void pn_transpose4(int8_t *dst, const uint32x4_t v[PN_PR]) {
    uint32x4x2_t t0 = vtrnq_u32(v[0], v[1]);
    uint32x4x2_t t1 = vtrnq_u32(v[2], v[3]);
    vst1q_u32((uint32_t *)dst,
              vcombine_u32(vget_low_u32(t0.val[0]),  vget_low_u32(t1.val[0])));
    vst1q_u32((uint32_t *)dst + 4,
              vcombine_u32(vget_low_u32(t0.val[1]),  vget_low_u32(t1.val[1])));
    vst1q_u32((uint32_t *)dst + 8,
              vcombine_u32(vget_high_u32(t0.val[0]), vget_high_u32(t1.val[0])));
    vst1q_u32((uint32_t *)dst + 12,
              vcombine_u32(vget_high_u32(t0.val[1]), vget_high_u32(t1.val[1])));
}

/* pq gets [block][8 groups][4 rows][4 k]; pd/pm get the four rows' scales
 * side by side so one load feeds the whole accumulator.
 *
 * The scales are widened to fp32 here rather than in the inner loop. Stored as
 * fp16 they cost two FCVTLs per block per column group, and on the A76 an
 * FCVTL is not an ordinary vector op: tests/isabench measures it at one every
 * two cycles, where SDOT, FMLA, ADD and a 128-bit load all sustain two per
 * cycle. Two of them sit against thirty-two SDOTs. Converting in the pack
 * instead costs one FCVTL per block per *panel* rather than one per block per
 * column group - for a 64-column chunk, sixteen times fewer - and the inner
 * loop gets a plain 128-bit load. It is one net instruction out of the block's
 * eighty-one and it is worth 4.8% of the panel. fp16 to fp32 is exact either
 * way, so the logits do not move. */
/* `deint`: the activations are [evens][odds] (a prompt's short chunk through
 * pn_k_gemm_i8_panel), so the two nibble halves go in as they come */
static void pack_q4_panel(int8_t *pq, float *pd, float *pm,
                          const char *base, size_t row_bytes, uint32_t cols,
                          int deint) {
    const uint32_t nb = cols / PN_QK;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (uint32_t b = 0; b < nb; b++) {
        uint32x4_t k0[PN_PR], k1[PN_PR];
        uint16_t hd[PN_PR], hm[PN_PR];
        for (uint32_t r = 0; r < PN_PR; r++) {
            const char *row = base + (size_t)r * row_bytes;
            const uint16_t *wd = (const uint16_t *)row;
            const uint8_t *wq = (const uint8_t *)row + pn_q4_qoff(cols);
            hd[r] = wd[b];
            hm[r] = wd[nb + b];
            uint8x16_t p  = vld1q_u8(wq + (size_t)b * (PN_QK / 2));
            uint8x16_t lo = vandq_u8(p, mask), hi = vshrq_n_u8(p, 4);
            k0[r] = vreinterpretq_u32_u8(deint ? lo : vzip1q_u8(lo, hi));  /* k =  0..15 */
            k1[r] = vreinterpretq_u32_u8(deint ? hi : vzip2q_u8(lo, hi));  /* k = 16..31 */
        }
        vst1q_f32(pd + b * PN_PR, vcvt_f32_f16(vld1_f16((const __fp16 *)hd)));
        vst1q_f32(pm + b * PN_PR, vcvt_f32_f16(vld1_f16((const __fp16 *)hm)));
        int8_t *o = pq + (size_t)b * (PN_PR * PN_QK);
        pn_transpose4(o,      k0);
        pn_transpose4(o + 64, k1);
    }
}

/* q8_0 wants the same treatment. Its quants are already int8 lanes in true k
 * order, so the packer is the same four-row interleave with the nibble
 * unpacking removed — but it needs no per-block min, and paying for a zero
 * min in the inner loop would cost an FMA per 32 weights per column. So the
 * min term is compiled out rather than zeroed. */
static void pack_q8_panel(int8_t *pq, float *pd,
                          const char *base, size_t row_bytes, uint32_t cols) {
    const uint32_t nb = cols / PN_QK;
    for (uint32_t b = 0; b < nb; b++) {
        uint32x4_t k0[PN_PR], k1[PN_PR];
        uint16_t hd[PN_PR];
        for (uint32_t r = 0; r < PN_PR; r++) {
            const char *row = base + (size_t)r * row_bytes;
            const uint16_t *wd = (const uint16_t *)row;
            const int8_t *wq = (const int8_t *)row + pn_q8_qoff(cols);
            hd[r] = wd[b];
            k0[r] = vreinterpretq_u32_s8(vld1q_s8(wq + (size_t)b * PN_QK));
            k1[r] = vreinterpretq_u32_s8(vld1q_s8(wq + (size_t)b * PN_QK + 16));
        }
        vst1q_f32(pd + b * PN_PR, vcvt_f32_f16(vld1_f16((const __fp16 *)hd)));
        int8_t *o = pq + (size_t)b * (PN_PR * PN_QK);
        pn_transpose4(o,      k0);
        pn_transpose4(o + 64, k1);
    }
}

/* q4_0 into the q8_0 panel. ggml's nibbles are already in true k order, so
 * the two masked halves ARE k = 0..15 and 16..31 and there is no zip. And
 * the -8 goes into the integer here, as ggml's own repack does it: the panel
 * holds q-8 as an int8 in [-8, 7], so the block is `d * xd * sum((q-8) a)`
 * and the q8_0 panel runs it with no min term at all - one FMLA and one
 * scalar load fewer per block per column than the q4_1 panel, which is what
 * q4_0 ran through before. tests/isabench prices that block 16.05 -> 17.62
 * MAC/cycle; CLIMB.md, "Q4_0 prefill against llama.cpp", has what the engine
 * made of it. Not bit-exact with the q4_1 form: one product per block where
 * it had `d*xd*S + (-8d)*xs`. */
static void pack_q40_panel(int8_t *pq, float *pd,
                           const char *base, size_t row_bytes, uint32_t cols) {
    const uint32_t nb = cols / PN_QK;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t eight = vdupq_n_s8(8);
    for (uint32_t b = 0; b < nb; b++) {
        uint32x4_t k0[PN_PR], k1[PN_PR];
        uint16_t hd[PN_PR];
        for (uint32_t r = 0; r < PN_PR; r++) {
            const char *row = base + (size_t)r * row_bytes;
            const uint16_t *wd = (const uint16_t *)row;
            const uint8_t *wq = (const uint8_t *)row + pn_q40_qoff(cols);
            hd[r] = wd[b];
            uint8x16_t p = vld1q_u8(wq + (size_t)b * (PN_QK / 2));
            k0[r] = vreinterpretq_u32_s8(vsubq_s8(                /* k =  0..15 */
                        vreinterpretq_s8_u8(vandq_u8(p, mask)), eight));
            k1[r] = vreinterpretq_u32_s8(vsubq_s8(                /* k = 16..31 */
                        vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), eight));
        }
        vst1q_f32(pd + b * PN_PR, vcvt_f32_f16(vld1_f16((const __fp16 *)hd)));
        int8_t *o = pq + (size_t)b * (PN_PR * PN_QK);
        pn_transpose4(o,      k0);
        pn_transpose4(o + 64, k1);
    }
}

/* q4_k into the same panel. Its nibbles are already in true k order, so there
 * is no zip - the low nibbles of a group's two 16-byte halves are k = 0..15
 * and 16..31 of the even sub-block and the high nibbles the same of the odd
 * one. The effective scale and min are computed here, once per panel, which
 * is exactly where the fp32-scale change put q4_1's: d*sc and -dmin*m go
 * straight into pd/pm as fp32 and the inner loop is unchanged. */
static void pack_q4k_panel(int8_t *pq, float *pd, float *pm,
                           const char *base, size_t row_bytes, uint32_t cols) {
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float sc[PN_PR][8], mn[PN_PR][8];
    for (uint32_t sb = 0; sb < pn_nsuper(cols); sb++) {
        /* the four rows' sixteen 6-bit fields, once per super-block rather
         * than once per sub-block: d*sc and dmin*m straight to fp32, the same
         * trade pack_q4_panel makes for its FCVTLs. The four widenings go
         * through pn_cvt_bias rather than UCVTF, which is the one place in
         * either K-quant where that trade paid: one decode step's q4_k
         * matmuls through the panel at T=64, 108.0 -> 106.8 ms, 6/6 pairs. */
        for (uint32_t r = 0; r < PN_PR; r++) {
            const unsigned char *blk = (const unsigned char *)base
                                     + (size_t)r * row_bytes
                                     + (size_t)sb * PN_Q4K_BB;
            uint8x16_t hdr = vld1q_u8(blk);
            float32x4_t dd = vcvt_f32_f16(vreinterpret_f16_u8(vget_low_u8(hdr)));
            uint8x16_t t = q4k_scales(hdr);
            uint16x8_t s16 = vmovl_u8(vget_low_u8(t));
            uint16x8_t m16 = vmovl_u8(vget_high_u8(t));
            const float32x4_t ku = vdupq_n_f32(8388608.0f);   /* 2^23 */
            vst1q_f32(sc[r], vmulq_laneq_f32(
                pn_cvt_bias(vmovl_u16(vget_low_u16(s16)), ku), dd, 0));
            vst1q_f32(sc[r] + 4, vmulq_laneq_f32(
                pn_cvt_bias(vmovl_u16(vget_high_u16(s16)), ku), dd, 0));
            vst1q_f32(mn[r], vmulq_laneq_f32(
                pn_cvt_bias(vmovl_u16(vget_low_u16(m16)), ku), dd, 1));
            vst1q_f32(mn[r] + 4, vmulq_laneq_f32(
                pn_cvt_bias(vmovl_u16(vget_high_u16(m16)), ku), dd, 1));
        }
        for (int sblk = 0; sblk < 8; sblk++) {
            uint32_t b = sb * 8 + (uint32_t)sblk;
            uint32x4_t k0[PN_PR], k1[PN_PR];
            float fd[PN_PR], fm[PN_PR];
            for (uint32_t r = 0; r < PN_PR; r++) {
                const unsigned char *q = (const unsigned char *)base
                                       + (size_t)r * row_bytes
                                       + (size_t)sb * PN_Q4K_BB
                                       + 16 + 32 * (sblk / 2);
                fd[r] = sc[r][sblk];
                fm[r] = -mn[r][sblk];      /* the panel adds m*xs, as q4_1 does */
                uint8x16_t p0 = vld1q_u8(q), p1 = vld1q_u8(q + 16);
                if (sblk & 1) {
                    k0[r] = vreinterpretq_u32_u8(vshrq_n_u8(p0, 4));
                    k1[r] = vreinterpretq_u32_u8(vshrq_n_u8(p1, 4));
                } else {
                    k0[r] = vreinterpretq_u32_u8(vandq_u8(p0, mask));
                    k1[r] = vreinterpretq_u32_u8(vandq_u8(p1, mask));
                }
            }
            vst1q_f32(pd + b * PN_PR, vld1q_f32(fd));
            vst1q_f32(pm + b * PN_PR, vld1q_f32(fm));
            int8_t *o = pq + (size_t)b * (PN_PR * PN_QK);
            pn_transpose4(o,      k0);
            pn_transpose4(o + 64, k1);
        }
    }
}

/* one column against a packed panel: eight by-element SDOTs per block, into
 * ONE accumulator. Two accumulators, which is what this was, keep the SDOT
 * chain from stalling on its own latency - but the four columns of a group
 * already supply four independent chains, and the second accumulator costs a
 * zeroing MOV and a vector ADD per column, two of the fifteen vector ops that
 * are not the SDOTs. One accumulator: the panel over the whole of spark-4b
 * goes 117.0 -> 124.4 GMAC/s (+6.3%) and prefill 19075 -> 18211 ms (-4.5%,
 * six alternating pairs, all six of them). int32 addition is exact, so the
 * block sum is the same integer either way and the logits do not move. */
#define PN_PANEL_COL(acc, xqp, xdp, xsp)                                       \
    do {                                                                       \
        const int8_t *A = (xqp) + (size_t)b * PN_QK;                           \
        int8x16_t av0 = vld1q_s8(A), av1 = vld1q_s8(A + 16);                   \
        int32x4_t sa = vdotq_laneq_s32(vdupq_n_s32(0), w0, av0, 0);            \
        sa = vdotq_laneq_s32(sa, w1, av0, 1);                                  \
        sa = vdotq_laneq_s32(sa, w2, av0, 2);                                  \
        sa = vdotq_laneq_s32(sa, w3, av0, 3);                                  \
        sa = vdotq_laneq_s32(sa, w4, av1, 0);                                  \
        sa = vdotq_laneq_s32(sa, w5, av1, 1);                                  \
        sa = vdotq_laneq_s32(sa, w6, av1, 2);                                  \
        sa = vdotq_laneq_s32(sa, w7, av1, 3);                                  \
        (acc) = vfmaq_f32((acc), vmulq_n_f32(d4, (xdp)[b]),                    \
                          vcvtq_f32_s32(sa));                                  \
        (acc) = vfmaq_n_f32((acc), m4, (xsp)[b]);                              \
    } while (0)

/* The thirty-two SDOTs of a block as one asm statement, the four columns
 * round robin, with the loads, the addressing, the float epilogue and the
 * loop all left to the compiler.
 *
 * The order is the whole of it. `tests/isabench` prices these instructions
 * round robin against the same instructions column at a time - L1-resident
 * panel, no memory system, no loop - at **17.65 against 15.62 MAC/cycle** on
 * the block this kernel actually has. (First quoted as 17.17 against 15.43,
 * which was the pre-h2 block with two FCVTLs still in it; that pair
 * understated the order. See CLIMB.md, "The panel table re-based".)
 * Source order cannot ask for it: column at a time,
 * dot-then-epilogue and round robin all compile to a byte-identical inner
 * loop, and none of sixty optimisation flags moves it either.
 *
 * Which compilers want it is measured, not guessed:
 *
 *   gcc 14.2    runs each column's chain in fours. This is the one it is for:
 *               +4.15% of prefill on minicpm5-1b and on spark-4b, 11/11
 *               rounds, and a gcc 14 build then scores what a gcc 12 one does
 *   gcc 12.4    already emit this order. Forcing the asm on them costs
 *   gcc 13.3    1.8-2.2% of prefill, because it materialises all eight
 *               activation vectors before the block where they schedule four
 *               of them inside it. They keep PN_PANEL_COL, and get exactly
 *               the object file this tree built before - checked byte for
 *               byte, not assumed
 *   clang 19.1  runs the chains in fours like gcc 14 and is 3.3% of prefill
 *               SLOWER with the asm (t = +8.6, 0/6 rounds). The disassembly
 *               predicted the opposite sign; the clock decided. It keeps
 *               PN_PANEL_COL. The asm does assemble under clang, which was
 *               checked, and is not used
 *
 * See CLIMB.md, "gcc 12.4 against gcc 14.2", for all four.
 *
 * `w0`..`w7` come from PN_PANEL_LOADW, as they do for PN_PANEL_COL. */
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 14
#define PN_PANEL_ASM 1
#endif

#define PN_PANEL_SDOT4(S0, S1, S2, S3, A0, A1, A2, A3, B0, B1, B2, B3)         \
    __asm__(                                                                   \
        "movi %[o0].4s, #0\n\t" "movi %[o1].4s, #0\n\t"                        \
        "movi %[o2].4s, #0\n\t" "movi %[o3].4s, #0\n\t"                        \
        "sdot %[o0].4s, %[k0].16b, %[a0].4b[0]\n\t"                            \
        "sdot %[o1].4s, %[k0].16b, %[a1].4b[0]\n\t"                            \
        "sdot %[o2].4s, %[k0].16b, %[a2].4b[0]\n\t"                            \
        "sdot %[o3].4s, %[k0].16b, %[a3].4b[0]\n\t"                            \
        "sdot %[o0].4s, %[k1].16b, %[a0].4b[1]\n\t"                            \
        "sdot %[o1].4s, %[k1].16b, %[a1].4b[1]\n\t"                            \
        "sdot %[o2].4s, %[k1].16b, %[a2].4b[1]\n\t"                            \
        "sdot %[o3].4s, %[k1].16b, %[a3].4b[1]\n\t"                            \
        "sdot %[o0].4s, %[k2].16b, %[a0].4b[2]\n\t"                            \
        "sdot %[o1].4s, %[k2].16b, %[a1].4b[2]\n\t"                            \
        "sdot %[o2].4s, %[k2].16b, %[a2].4b[2]\n\t"                            \
        "sdot %[o3].4s, %[k2].16b, %[a3].4b[2]\n\t"                            \
        "sdot %[o0].4s, %[k3].16b, %[a0].4b[3]\n\t"                            \
        "sdot %[o1].4s, %[k3].16b, %[a1].4b[3]\n\t"                            \
        "sdot %[o2].4s, %[k3].16b, %[a2].4b[3]\n\t"                            \
        "sdot %[o3].4s, %[k3].16b, %[a3].4b[3]\n\t"                            \
        "sdot %[o0].4s, %[k4].16b, %[b0].4b[0]\n\t"                            \
        "sdot %[o1].4s, %[k4].16b, %[b1].4b[0]\n\t"                            \
        "sdot %[o2].4s, %[k4].16b, %[b2].4b[0]\n\t"                            \
        "sdot %[o3].4s, %[k4].16b, %[b3].4b[0]\n\t"                            \
        "sdot %[o0].4s, %[k5].16b, %[b0].4b[1]\n\t"                            \
        "sdot %[o1].4s, %[k5].16b, %[b1].4b[1]\n\t"                            \
        "sdot %[o2].4s, %[k5].16b, %[b2].4b[1]\n\t"                            \
        "sdot %[o3].4s, %[k5].16b, %[b3].4b[1]\n\t"                            \
        "sdot %[o0].4s, %[k6].16b, %[b0].4b[2]\n\t"                            \
        "sdot %[o1].4s, %[k6].16b, %[b1].4b[2]\n\t"                            \
        "sdot %[o2].4s, %[k6].16b, %[b2].4b[2]\n\t"                            \
        "sdot %[o3].4s, %[k6].16b, %[b3].4b[2]\n\t"                            \
        "sdot %[o0].4s, %[k7].16b, %[b0].4b[3]\n\t"                            \
        "sdot %[o1].4s, %[k7].16b, %[b1].4b[3]\n\t"                            \
        "sdot %[o2].4s, %[k7].16b, %[b2].4b[3]\n\t"                            \
        "sdot %[o3].4s, %[k7].16b, %[b3].4b[3]\n\t"                            \
        : [o0] "=&w"(S0), [o1] "=&w"(S1), [o2] "=&w"(S2), [o3] "=&w"(S3)       \
        : [k0] "w"(w0), [k1] "w"(w1), [k2] "w"(w2), [k3] "w"(w3),              \
          [k4] "w"(w4), [k5] "w"(w5), [k6] "w"(w6), [k7] "w"(w7),              \
          [a0] "w"(A0), [a1] "w"(A1), [a2] "w"(A2), [a3] "w"(A3),              \
          [b0] "w"(B0), [b1] "w"(B1), [b2] "w"(B2), [b3] "w"(B3))

/* the float epilogue of PN_PANEL_COL, on a sum the block above has produced */
#define PN_PANEL_EPI(acc, sa, xdp, xsp)                                        \
    do {                                                                       \
        (acc) = vfmaq_f32((acc), vmulq_n_f32(d4, (xdp)[b]),                    \
                          vcvtq_f32_s32(sa));                                  \
        (acc) = vfmaq_n_f32((acc), m4, (xsp)[b]);                              \
    } while (0)

#define PN_PANEL_LOADW()                                                       \
    const int8_t *W = pq + (size_t)b * (PN_PR * PN_QK);                        \
    int8x16_t w0 = vld1q_s8(W),      w1 = vld1q_s8(W + 16),                    \
              w2 = vld1q_s8(W + 32), w3 = vld1q_s8(W + 48),                    \
              w4 = vld1q_s8(W + 64), w5 = vld1q_s8(W + 80),                    \
              w6 = vld1q_s8(W + 96), w7 = vld1q_s8(W + 112);                   \
    float32x4_t d4 = vld1q_f32(pd + b * PN_PR);                                \
    float32x4_t m4 = vld1q_f32(pm + b * PN_PR)

/* The q8_0 block, which q4_0 also runs (see pack_q40_panel). Its chain head
 * is a MOVI seed, the q6_k panel's P1: gcc 12.2 seeded each column with a
 * `mov vN.16b, v3.16b` from a zero register, and the MOVI took prefill +1.35%
 * on lfm2.5-1.2b and +1.6% on smollm2-360m (CLIMB.md, Q2). Bit-exact. */
#define PN_PANEL_COL_Q8(acc, xqp, xdp)                                         \
    do {                                                                       \
        const int8_t *A = (xqp) + (size_t)b * PN_QK;                           \
        int8x16_t av0 = vld1q_s8(A), av1 = vld1q_s8(A + 16);                   \
        int32x4_t sa = pn_sdot_z_lane0(w0, av0);                               \
        sa = vdotq_laneq_s32(sa, w1, av0, 1);                                  \
        sa = vdotq_laneq_s32(sa, w2, av0, 2);                                  \
        sa = vdotq_laneq_s32(sa, w3, av0, 3);                                  \
        sa = vdotq_laneq_s32(sa, w4, av1, 0);                                  \
        sa = vdotq_laneq_s32(sa, w5, av1, 1);                                  \
        sa = vdotq_laneq_s32(sa, w6, av1, 2);                                  \
        sa = vdotq_laneq_s32(sa, w7, av1, 3);                                  \
        (acc) = vfmaq_f32((acc), vmulq_n_f32(d4, (xdp)[b]),                    \
                          vcvtq_f32_s32(sa));                                  \
    } while (0)

/* The q8_0 panel's eight weight vectors as eight single LDRs. gcc 12.2 pairs
 * them into LDPs, and the round-robin block it emits runs faster with them
 * apart: tests/isabench prices separate LDRs at +2.7% of that block ("The
 * panel table re-based", h3's load half), and the engine took +2.8% of
 * prefill on lfm2.5-1.2b (CLIMB.md, Q4). One non-volatile asm per load with
 * a memory operand, so gcc still spreads them through the SDOTs. Measured on
 * gcc 12.2 only; gcc 14 takes PN_PANEL_SDOT4 in this panel instead and keeps
 * the intrinsic, and clang was not measured. */
#if defined(PN_Q6K_PANEL_MOVI) && !defined(PN_PANEL_ASM)
#define PN_Q8_PANEL_LDR 1
#endif
static inline int8x16_t pn_ldr_q(const int8_t *p) {
#ifdef PN_Q8_PANEL_LDR
    int8x16_t v;
    __asm__("ldr %q0, %1" : "=w"(v) : "m"(*(const int8_t (*)[16])p));
    return v;
#else
    return vld1q_s8(p);
#endif
}

#define PN_PANEL_LOADW_Q8()                                                    \
    const int8_t *W = pq + (size_t)b * (PN_PR * PN_QK);                        \
    int8x16_t w0 = pn_ldr_q(W),      w1 = pn_ldr_q(W + 16),                    \
              w2 = pn_ldr_q(W + 32), w3 = pn_ldr_q(W + 48),                    \
              w4 = pn_ldr_q(W + 64), w5 = pn_ldr_q(W + 80),                    \
              w6 = pn_ldr_q(W + 96), w7 = pn_ldr_q(W + 112);                   \
    float32x4_t d4 = vld1q_f32(pd + b * PN_PR)

/* four rows x every column of the chunk. Four columns at a time: the panel
 * load is the expensive part of the block and four independent accumulators
 * amortise it while keeping the FMA chains apart. */
static void panel_gemm(float *out, uint32_t out_stride, uint32_t r0, uint32_t nb,
                       const int8_t *pq, const float *pd, const float *pm,
                       const pn_act8 *a) {
    const uint32_t T = a->T;
    uint32_t t = 0;
    for (; t + 4 <= T; t += 4) {
        const int8_t *q0 = a->q + (size_t)t * a->q_stride;
        const int8_t *q1 = q0 + a->q_stride, *q2 = q1 + a->q_stride,
                     *q3 = q2 + a->q_stride;
        const float *d0 = a->d + (size_t)t * a->b_stride;
        const float *d1 = d0 + a->b_stride, *d2 = d1 + a->b_stride,
                    *d3 = d2 + a->b_stride;
        const float *s0 = a->s + (size_t)t * a->b_stride;
        const float *s1 = s0 + a->b_stride, *s2 = s1 + a->b_stride,
                    *s3 = s2 + a->b_stride;
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        for (uint32_t b = 0; b < nb; b++) {
            PN_PANEL_LOADW();
#ifdef PN_PANEL_ASM
            const size_t o = (size_t)b * PN_QK;
            int8x16_t x0 = vld1q_s8(q0 + o), x1 = vld1q_s8(q1 + o),
                      x2 = vld1q_s8(q2 + o), x3 = vld1q_s8(q3 + o);
            int8x16_t y0 = vld1q_s8(q0 + o + 16), y1 = vld1q_s8(q1 + o + 16),
                      y2 = vld1q_s8(q2 + o + 16), y3 = vld1q_s8(q3 + o + 16);
            int32x4_t sa0, sa1, sa2, sa3;
            PN_PANEL_SDOT4(sa0, sa1, sa2, sa3, x0, x1, x2, x3, y0, y1, y2, y3);
            PN_PANEL_EPI(a0, sa0, d0, s0);
            PN_PANEL_EPI(a1, sa1, d1, s1);
            PN_PANEL_EPI(a2, sa2, d2, s2);
            PN_PANEL_EPI(a3, sa3, d3, s3);
#else
            PN_PANEL_COL(a0, q0, d0, s0);
            PN_PANEL_COL(a1, q1, d1, s1);
            PN_PANEL_COL(a2, q2, d2, s2);
            PN_PANEL_COL(a3, q3, d3, s3);
#endif
        }
        vst1q_f32(out + (size_t)(t + 0) * out_stride + r0, a0);
        vst1q_f32(out + (size_t)(t + 1) * out_stride + r0, a1);
        vst1q_f32(out + (size_t)(t + 2) * out_stride + r0, a2);
        vst1q_f32(out + (size_t)(t + 3) * out_stride + r0, a3);
    }
    if (T - t == 3) {
        const int8_t *q0 = a->q + (size_t)(t + 0) * a->q_stride;
        const int8_t *q1 = a->q + (size_t)(t + 1) * a->q_stride;
        const int8_t *q2 = a->q + (size_t)(t + 2) * a->q_stride;
        const float  *d0 = a->d + (size_t)(t + 0) * a->b_stride;
        const float  *d1 = a->d + (size_t)(t + 1) * a->b_stride;
        const float  *d2 = a->d + (size_t)(t + 2) * a->b_stride;
        const float  *s0 = a->s + (size_t)(t + 0) * a->b_stride;
        const float  *s1 = a->s + (size_t)(t + 1) * a->b_stride;
        const float  *s2 = a->s + (size_t)(t + 2) * a->b_stride;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0);
        for (uint32_t b = 0; b < nb; b += 1) {
            PN_PANEL_LOADW();
            PN_PANEL_COL(a0, q0, d0, s0);
            PN_PANEL_COL(a1, q1, d1, s1);
            PN_PANEL_COL(a2, q2, d2, s2);
        }
        vst1q_f32(out + (size_t)(t + 0) * out_stride + r0, a0);
        vst1q_f32(out + (size_t)(t + 1) * out_stride + r0, a1);
        vst1q_f32(out + (size_t)(t + 2) * out_stride + r0, a2);
        t += 3;
    }
    if (T - t == 2) {
        const int8_t *q0 = a->q + (size_t)(t + 0) * a->q_stride;
        const int8_t *q1 = a->q + (size_t)(t + 1) * a->q_stride;
        const float  *d0 = a->d + (size_t)(t + 0) * a->b_stride;
        const float  *d1 = a->d + (size_t)(t + 1) * a->b_stride;
        const float  *s0 = a->s + (size_t)(t + 0) * a->b_stride;
        const float  *s1 = a->s + (size_t)(t + 1) * a->b_stride;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        for (uint32_t b = 0; b < nb; b += 1) {
            PN_PANEL_LOADW();
            PN_PANEL_COL(a0, q0, d0, s0);
            PN_PANEL_COL(a1, q1, d1, s1);
        }
        vst1q_f32(out + (size_t)(t + 0) * out_stride + r0, a0);
        vst1q_f32(out + (size_t)(t + 1) * out_stride + r0, a1);
        t += 2;
    }
    for (; t < T; t++) {
        const int8_t *q0 = a->q + (size_t)t * a->q_stride;
        const float  *d0 = a->d + (size_t)t * a->b_stride;
        const float  *s0 = a->s + (size_t)t * a->b_stride;
        float32x4_t a0 = vdupq_n_f32(0);
        for (uint32_t b = 0; b < nb; b++) {
            PN_PANEL_LOADW();
            PN_PANEL_COL(a0, q0, d0, s0);
        }
        vst1q_f32(out + (size_t)t * out_stride + r0, a0);
    }
}

static void panel_gemm_q8(float *out, uint32_t out_stride, uint32_t r0, uint32_t nb,
                          const int8_t *pq, const float *pd,
                          const pn_act8 *a) {
    const uint32_t T = a->T;
    uint32_t t = 0;
    for (; t + 4 <= T; t += 4) {
        const int8_t *q0 = a->q + (size_t)t * a->q_stride;
        const int8_t *q1 = q0 + a->q_stride, *q2 = q1 + a->q_stride,
                     *q3 = q2 + a->q_stride;
        const float *d0 = a->d + (size_t)t * a->b_stride;
        const float *d1 = d0 + a->b_stride, *d2 = d1 + a->b_stride,
                    *d3 = d2 + a->b_stride;
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        for (uint32_t b = 0; b < nb; b++) {
            PN_PANEL_LOADW_Q8();
#ifdef PN_PANEL_ASM
            /* gcc 14 runs each column's chain in fours here as it does in
             * panel_gemm, so it gets the same round-robin asm. Now that q4_0
             * comes through this panel, without it a gcc 14 build would trade
             * the order panel_gemm measured (+4.15% of prefill) for the min
             * that Q1 drops. Not benched: the board Q1 was measured on has
             * only gcc 12, where this path passes kcheck with PN_PANEL_ASM
             * forced. */
            const size_t o = (size_t)b * PN_QK;
            int8x16_t x0 = vld1q_s8(q0 + o), x1 = vld1q_s8(q1 + o),
                      x2 = vld1q_s8(q2 + o), x3 = vld1q_s8(q3 + o);
            int8x16_t y0 = vld1q_s8(q0 + o + 16), y1 = vld1q_s8(q1 + o + 16),
                      y2 = vld1q_s8(q2 + o + 16), y3 = vld1q_s8(q3 + o + 16);
            int32x4_t sa0, sa1, sa2, sa3;
            PN_PANEL_SDOT4(sa0, sa1, sa2, sa3, x0, x1, x2, x3, y0, y1, y2, y3);
            a0 = vfmaq_f32(a0, vmulq_n_f32(d4, d0[b]), vcvtq_f32_s32(sa0));
            a1 = vfmaq_f32(a1, vmulq_n_f32(d4, d1[b]), vcvtq_f32_s32(sa1));
            a2 = vfmaq_f32(a2, vmulq_n_f32(d4, d2[b]), vcvtq_f32_s32(sa2));
            a3 = vfmaq_f32(a3, vmulq_n_f32(d4, d3[b]), vcvtq_f32_s32(sa3));
#else
            PN_PANEL_COL_Q8(a0, q0, d0);
            PN_PANEL_COL_Q8(a1, q1, d1);
            PN_PANEL_COL_Q8(a2, q2, d2);
            PN_PANEL_COL_Q8(a3, q3, d3);
#endif
        }
        vst1q_f32(out + (size_t)(t + 0) * out_stride + r0, a0);
        vst1q_f32(out + (size_t)(t + 1) * out_stride + r0, a1);
        vst1q_f32(out + (size_t)(t + 2) * out_stride + r0, a2);
        vst1q_f32(out + (size_t)(t + 3) * out_stride + r0, a3);
    }
    if (T - t == 3) {
        const int8_t *q0 = a->q + (size_t)(t + 0) * a->q_stride;
        const int8_t *q1 = a->q + (size_t)(t + 1) * a->q_stride;
        const int8_t *q2 = a->q + (size_t)(t + 2) * a->q_stride;
        const float  *d0 = a->d + (size_t)(t + 0) * a->b_stride;
        const float  *d1 = a->d + (size_t)(t + 1) * a->b_stride;
        const float  *d2 = a->d + (size_t)(t + 2) * a->b_stride;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0);
        for (uint32_t b = 0; b < nb; b += 1) {
            PN_PANEL_LOADW_Q8();
            PN_PANEL_COL_Q8(a0, q0, d0);
            PN_PANEL_COL_Q8(a1, q1, d1);
            PN_PANEL_COL_Q8(a2, q2, d2);
        }
        vst1q_f32(out + (size_t)(t + 0) * out_stride + r0, a0);
        vst1q_f32(out + (size_t)(t + 1) * out_stride + r0, a1);
        vst1q_f32(out + (size_t)(t + 2) * out_stride + r0, a2);
        t += 3;
    }
    if (T - t == 2) {
        const int8_t *q0 = a->q + (size_t)(t + 0) * a->q_stride;
        const int8_t *q1 = a->q + (size_t)(t + 1) * a->q_stride;
        const float  *d0 = a->d + (size_t)(t + 0) * a->b_stride;
        const float  *d1 = a->d + (size_t)(t + 1) * a->b_stride;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        for (uint32_t b = 0; b < nb; b += 1) {
            PN_PANEL_LOADW_Q8();
            PN_PANEL_COL_Q8(a0, q0, d0);
            PN_PANEL_COL_Q8(a1, q1, d1);
        }
        vst1q_f32(out + (size_t)(t + 0) * out_stride + r0, a0);
        vst1q_f32(out + (size_t)(t + 1) * out_stride + r0, a1);
        t += 2;
    }
    for (; t < T; t++) {
        const int8_t *q0 = a->q + (size_t)t * a->q_stride;
        const float  *d0 = a->d + (size_t)t * a->b_stride;
        float32x4_t a0 = vdupq_n_f32(0);
        for (uint32_t b = 0; b < nb; b++) {
            PN_PANEL_LOADW_Q8();
            PN_PANEL_COL_Q8(a0, q0, d0);
        }
        vst1q_f32(out + (size_t)t * out_stride + r0, a0);
    }
}

/* ---------------------------------------------------- the q6_k panel --- */
/*
 * The same idea as the panel above with the unit halved, because q6_k carries
 * a scale per SIXTEEN weights and the panel above carries one per thirty-two.
 * Rather than put a second accumulator and a second epilogue inside
 * PN_PANEL_COL - which is hand-scheduled asm, gated per compiler, and priced
 * at 17.17 against 15.43 MAC/cycle for that exact order - this is a separate
 * block over 16-weight units that leaves all of that alone.
 *
 * Per unit: four by-element SDOTs against one 16-byte activation vector,
 * where the 32-weight block does eight against two. So the SDOTs per weight
 * are the same and the epilogue is paid twice as often - five float ops per
 * sixteen weights per column instead of per thirty-two. That is the whole
 * price of q6_k's finer scale, and it is why this is the shape rather than
 * the one-unpack-per-row loop it replaces: that one paid the epilogue at the
 * same rate AND gave up the four-row by-element amortisation entirely.
 */
/* Two units at a time, because both of them meet the same activation scale:
 * the 32-weight block the quantiser works in holds exactly two of q6_k's
 * 16-weight scales, so
 *     (da*xd)*Sa + (db*xd)*Sb   becomes   (da*Sa + db*Sb)*xd
 * and one FMUL and one scalar load per 32 weights per column go with it -
 * sixteen vector ops per block become fifteen, against q8_0's twelve. NOT
 * bit-exact: xd multiplies the pair once instead of each half. */
#define PN_PANEL_LOADW_Q6()                                                    \
    const int8_t *W = pq + (size_t)u * (PN_PR * 16);                           \
    int8x16_t w0 = vld1q_s8(W),      w1 = vld1q_s8(W + 16);                    \
    int8x16_t w2 = vld1q_s8(W + 32), w3 = vld1q_s8(W + 48);                    \
    int8x16_t w4 = vld1q_s8(W + 64), w5 = vld1q_s8(W + 80);                    \
    int8x16_t w6 = vld1q_s8(W + 96), w7 = vld1q_s8(W + 112);                   \
    float32x4_t da = vld1q_f32(pd + (size_t)u * PN_PR);                        \
    float32x4_t db = vld1q_f32(pd + (size_t)u * PN_PR + PN_PR)

#define PN_PANEL_COL_Q6(acc, xqp, xdp)                                         \
    do {                                                                       \
        const int8_t *A = (xqp) + (size_t)u * 16;                              \
        int8x16_t av0 = vld1q_s8(A), av1 = vld1q_s8(A + 16);                   \
        int32x4_t sa = pn_sdot_z_lane0(w0, av0);                               \
        sa = vdotq_laneq_s32(sa, w1, av0, 1);                                  \
        sa = vdotq_laneq_s32(sa, w2, av0, 2);                                  \
        sa = vdotq_laneq_s32(sa, w3, av0, 3);                                  \
        int32x4_t sb = pn_sdot_z_lane0(w4, av1);                               \
        sb = vdotq_laneq_s32(sb, w5, av1, 1);                                  \
        sb = vdotq_laneq_s32(sb, w6, av1, 2);                                  \
        sb = vdotq_laneq_s32(sb, w7, av1, 3);                                  \
        float32x4_t p = vmulq_f32(da, vcvtq_f32_s32(sa));                      \
        p = vfmaq_f32(p, db, vcvtq_f32_s32(sb));                               \
        (acc) = vfmaq_n_f32((acc), p, (xdp)[u >> 1]);                          \
    } while (0)

/* four q6_k rows into the 16-weight panel. The rows are unpacked into the
 * caller's scratch first and transposed out of it: one unit's four rows are
 * four 16-byte reads a long way apart, and doing that straight out of the
 * packed blocks would re-load every ql and qh vector four times. */
static void pack_q6k_panel(int8_t *pq, float *pd, int8_t *w8, float *sc,
                           const char *base, size_t row_bytes, uint32_t cols) {
    uint32_t nu = cols / 16;
    for (uint32_t r = 0; r < PN_PR; r++)
        unpack_q6k_row(w8 + (size_t)r * cols, sc + (size_t)r * nu,
                       base + (size_t)r * row_bytes, cols);
    for (uint32_t u = 0; u < nu; u++) {
        uint32x4_t v[PN_PR];
        float f[PN_PR];
        for (uint32_t r = 0; r < PN_PR; r++) {
            v[r] = vreinterpretq_u32_s8(vld1q_s8(w8 + (size_t)r * cols + (size_t)u * 16));
            f[r] = sc[(size_t)r * nu + u];
        }
        vst1q_f32(pd + (size_t)u * PN_PR, vld1q_f32(f));
        pn_transpose4(pq + (size_t)u * (PN_PR * 16), v);
    }
}

static void panel_gemm_q6k(float *out, uint32_t out_stride, uint32_t r0,
                           uint32_t nu, const int8_t *pq, const float *pd,
                           const pn_act8 *a) {
    const uint32_t T = a->T;
    uint32_t t = 0;
    for (; t + 4 <= T; t += 4) {
        const int8_t *q0 = a->q + (size_t)t * a->q_stride;
        const int8_t *q1 = q0 + a->q_stride, *q2 = q1 + a->q_stride,
                     *q3 = q2 + a->q_stride;
        const float *d0 = a->d + (size_t)t * a->b_stride;
        const float *d1 = d0 + a->b_stride, *d2 = d1 + a->b_stride,
                    *d3 = d2 + a->b_stride;
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        for (uint32_t u = 0; u < nu; u += 2) {
            PN_PANEL_LOADW_Q6();
            PN_PANEL_COL_Q6(a0, q0, d0);
            PN_PANEL_COL_Q6(a1, q1, d1);
            PN_PANEL_COL_Q6(a2, q2, d2);
            PN_PANEL_COL_Q6(a3, q3, d3);
        }
        vst1q_f32(out + (size_t)(t + 0) * out_stride + r0, a0);
        vst1q_f32(out + (size_t)(t + 1) * out_stride + r0, a1);
        vst1q_f32(out + (size_t)(t + 2) * out_stride + r0, a2);
        vst1q_f32(out + (size_t)(t + 3) * out_stride + r0, a3);
    }
    if (T - t == 3) {
        const int8_t *q0 = a->q + (size_t)(t + 0) * a->q_stride;
        const int8_t *q1 = a->q + (size_t)(t + 1) * a->q_stride;
        const int8_t *q2 = a->q + (size_t)(t + 2) * a->q_stride;
        const float  *d0 = a->d + (size_t)(t + 0) * a->b_stride;
        const float  *d1 = a->d + (size_t)(t + 1) * a->b_stride;
        const float  *d2 = a->d + (size_t)(t + 2) * a->b_stride;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0);
        for (uint32_t u = 0; u < nu; u += 2) {
            PN_PANEL_LOADW_Q6();
            PN_PANEL_COL_Q6(a0, q0, d0);
            PN_PANEL_COL_Q6(a1, q1, d1);
            PN_PANEL_COL_Q6(a2, q2, d2);
        }
        vst1q_f32(out + (size_t)(t + 0) * out_stride + r0, a0);
        vst1q_f32(out + (size_t)(t + 1) * out_stride + r0, a1);
        vst1q_f32(out + (size_t)(t + 2) * out_stride + r0, a2);
        t += 3;
    }
    if (T - t == 2) {
        const int8_t *q0 = a->q + (size_t)(t + 0) * a->q_stride;
        const int8_t *q1 = a->q + (size_t)(t + 1) * a->q_stride;
        const float  *d0 = a->d + (size_t)(t + 0) * a->b_stride;
        const float  *d1 = a->d + (size_t)(t + 1) * a->b_stride;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        for (uint32_t u = 0; u < nu; u += 2) {
            PN_PANEL_LOADW_Q6();
            PN_PANEL_COL_Q6(a0, q0, d0);
            PN_PANEL_COL_Q6(a1, q1, d1);
        }
        vst1q_f32(out + (size_t)(t + 0) * out_stride + r0, a0);
        vst1q_f32(out + (size_t)(t + 1) * out_stride + r0, a1);
        t += 2;
    }
    for (; t < T; t++) {
        const int8_t *q0 = a->q + (size_t)t * a->q_stride;
        const float  *d0 = a->d + (size_t)t * a->b_stride;
        float32x4_t a0 = vdupq_n_f32(0);
        for (uint32_t u = 0; u < nu; u += 2) {
            PN_PANEL_LOADW_Q6();
            PN_PANEL_COL_Q6(a0, q0, d0);
        }
        vst1q_f32(out + (size_t)t * out_stride + r0, a0);
    }
}

/* ------------------------------------------------------------ scratch --- */

/* [ 4 rows of quants | their interleaved fp32 scale and min ] then, on a
 * fresh cache line, one unpacked row for the leftovers after the panels.
 * Both live in the one per-thread block the caller hands over. */
static inline size_t pn_panel_bytes(uint32_t widest) {
    size_t nbmax = (size_t)widest / PN_QK + 1;
    return ((size_t)PN_PR * widest + 2 * PN_PR * nbmax * sizeof(float) + 63)
           & ~(size_t)63;
}

size_t pn_k_scratch_bytes(uint32_t widest_cols) {
    /* the panel, then the unpacked rows. q4_1's leftover path wants one row;
     * q6_k's packer wants PN_PR of them plus a scale per sixteen weights,
     * which is the larger of the two and sizes the block. The row chain's
     * buffers (pn_cbuf) reuse the front of the same block: they and the
     * panel are never in use at once. */
    size_t unpacked = (size_t)PN_PR * widest_cols
                    + (size_t)PN_PR * (widest_cols / 16) * sizeof(float);
    size_t panel = pn_panel_bytes(widest_cols) + ((unpacked + 63) & ~(size_t)63);
    size_t chain = pn_cbuf_bytes(widest_cols) + 16;
    return panel > chain ? panel : chain;
}

/* ---------------------------------------------------------- int8 gemm --- */

/* `panel`: the prefill panel at every T, T = 1 included (pn_k_gemm_i8_panel),
 * reading q4_1's activations [evens][odds] wherever pn_k_act_deinterleave
 * said so. */
static void gemm_i8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                    const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                    const pn_act8 *a, void *scratch, int panel) {
    if (r0 >= r1) return;
    const int deint = pn_k_act_deinterleave(type, a->T);
    const char *wd = (const char *)w;
    const int q4 = (type == PN_Q4_1);
    const int q0 = (type == PN_Q4_0);
    const int qk = (type == PN_Q4_K);
    const int q6 = (type == PN_Q6_K);
    const uint32_t nb = cols / PN_QK;

    /* A prompt's short chunk: the whole groups of four rows from r0 - the
     * rows the panels below would pack - through the row chain, which is the
     * panel's order without its repack, and the at most three rows after them
     * to the panels' own leftover code below. So every row is what the panel
     * makes of it at any T. */
    uint32_t rp = r0;
    if (panel && a->T <= (type == PN_Q8_0 ? PN_PROMPT_T_Q8 : PN_PROMPT_T)) {
        rp = r0 + ((r1 - r0) & ~3u);
        const pn_cbuf cb = pn_cbuf_at(scratch, cols);
        if (rp > r0)
            gemm_chain(out, out_stride, r0, rp, wd, row_bytes, type, cols, a, &cb, deint);
    }

    /* q6_k: one column straight out of the packed row, more than one through
     * a single unpack per row. It never reaches the panel - see
     * unpack_q6k_row for why the panel is left alone. */
    if (q6) {
        if (a->T == 1 && !panel) {
            int32_t *ab = (int32_t *)scratch;    /* cols/16 words of the block */
            q6k_act_bias(ab, a->q, cols);
            for (uint32_t r = r0; r < r1; r++)
                out[r] = dot_q6k_i8(wd + (size_t)r * row_bytes, cols, ab,
                                    a->q, a->d);
            return;
        }
        if (a->T <= PN_KDOT_T && !panel) {   /* a narrow chunk: see PN_KDOT_T */
            int32_t *ab = (int32_t *)scratch;    /* T * cols/16 words */
            for (uint32_t t = 0; t < a->T; t++)
                q6k_act_bias(ab + (size_t)t * (cols / 16),
                             a->q + (size_t)t * a->q_stride, cols);
            for (uint32_t r = r0; r < r1; r++) {
                const void *row = wd + (size_t)r * row_bytes;
                for (uint32_t t = 0; t < a->T; t++)
                    out[(size_t)t * out_stride + r] =
                        dot_q6k_i8(row, cols, ab + (size_t)t * (cols / 16),
                                   a->q + (size_t)t * a->q_stride,
                                   a->d + (size_t)t * a->b_stride);
            }
            return;
        }
        int8_t *pq = (int8_t *)scratch;
        float  *pd = (float *)(pq + (size_t)PN_PR * cols);
        int8_t *w8 = (int8_t *)scratch + pn_panel_bytes(cols);
        float  *sc = (float *)(w8 + (size_t)PN_PR * cols);
        uint32_t nu = cols / 16, r = rp;
        for (; r + PN_PR <= r1; r += PN_PR) {
            pack_q6k_panel(pq, pd, w8, sc, wd + (size_t)r * row_bytes,
                           row_bytes, cols);
            panel_gemm_q6k(out, out_stride, r, nu, pq, pd, a);
        }
        for (; r < r1; r++) {          /* at most three rows, as above */
            unpack_q6k_row(w8, sc, wd + (size_t)r * row_bytes, cols);
            for (uint32_t t = 0; t < a->T; t++)
                out[(size_t)t * out_stride + r] =
                    dot_q6k_unpacked(w8, sc, cols,
                                     a->q + (size_t)t * a->q_stride,
                                     a->d + (size_t)t * a->b_stride);
        }
        return;
    }

    /* Decode: one column, so nothing can amortise an unpack — mask the
     * nibbles inside the dot and keep the row in registers. */
    if (a->T == 1 && !panel) {
        for (uint32_t r = r0; r < r1; r++) {
            const void *row = wd + (size_t)r * row_bytes;
            out[r] = qk ? dot_q4k_i8(row, cols, a->q, a->d, a->s)
                   : q4 ? dot_q4_i8(row, cols, a->q, a->d, a->s)
                   : q0 ? dot_q40_i8(row, cols, a->q, a->d, a->s)
                        : dot_q8_i8(row, cols, a->q, a->d);
        }
        return;
    }

    if (qk && a->T <= PN_KDOT_T && !panel) { /* a narrow chunk: see PN_KDOT_T */
        for (uint32_t r = r0; r < r1; r++) {
            const void *row = wd + (size_t)r * row_bytes;
            for (uint32_t t = 0; t < a->T; t++)
                out[(size_t)t * out_stride + r] =
                    dot_q4k_i8(row, cols, a->q + (size_t)t * a->q_stride,
                               a->d + (size_t)t * a->b_stride,
                               a->s + (size_t)t * a->b_stride);
        }
        return;
    }

    /* A verify chunk: too few columns for a panel to earn its repack. q4_k
     * has no six-column kernel of its own: past PN_KDOT_T it takes the panel. */
    if (!qk && a->T <= PN_SMALL_T && !panel) {
        gemm_small(out, out_stride, r0, r1, wd, row_bytes, type, cols, a);
        return;
    }

    /* Prefill: repack four rows at a time into the by-element SDOT panel,
     * then run every column of the chunk against it. */
    int8_t *pq = (int8_t *)scratch;
    float  *pd = (float *)(pq + (size_t)PN_PR * cols);   /* 4*cols is 128-aligned */
    float  *pm = pd + (size_t)nb * PN_PR;
    uint32_t r = rp;
    if (qk) {
        for (; r + PN_PR <= r1; r += PN_PR) {
            pack_q4k_panel(pq, pd, pm, wd + (size_t)r * row_bytes, row_bytes, cols);
            panel_gemm(out, out_stride, r, nb, pq, pd, pm, a);
        }
    } else if (q4) {
        for (; r + PN_PR <= r1; r += PN_PR) {
            pack_q4_panel(pq, pd, pm, wd + (size_t)r * row_bytes, row_bytes, cols, deint);
            panel_gemm(out, out_stride, r, nb, pq, pd, pm, a);
        }
    } else if (q0) {
        for (; r + PN_PR <= r1; r += PN_PR) {
            pack_q40_panel(pq, pd, wd + (size_t)r * row_bytes, row_bytes, cols);
            panel_gemm_q8(out, out_stride, r, nb, pq, pd, a);
        }
    } else {
        for (; r + PN_PR <= r1; r += PN_PR) {
            pack_q8_panel(pq, pd, wd + (size_t)r * row_bytes, row_bytes, cols);
            panel_gemm_q8(out, out_stride, r, nb, pq, pd, a);
        }
    }

    /* Whatever is left over after the panels: unpack the row once and walk
     * the columns with the decode kernel. A split that is not a multiple of
     * four leaves at most three rows here, so it never shows up in a profile;
     * a matrix with fewer than four rows per thread would. */
    int8_t *wbuf = (int8_t *)scratch + pn_panel_bytes(cols);
    for (; r < r1; r++) {
        const void *row = wd + (size_t)r * row_bytes;
        const uint16_t *wds = row;
        if (qk || q0) {     /* the decode dot takes one column at a time */
            for (uint32_t t = 0; t < a->T; t++) {
                const int8_t *xq = a->q + (size_t)t * a->q_stride;
                const float  *xd = a->d + (size_t)t * a->b_stride;
                const float  *xs = a->s + (size_t)t * a->b_stride;
                out[(size_t)t * out_stride + r] =
                    qk ? dot_q4k_i8(row, cols, xq, xd, xs)
                       : dot_q40_i8(row, cols, xq, xd, xs);
            }
            continue;
        }
        const int8_t *w8;
        if (q4 && deint) {   /* activations [evens][odds]: the fused dot */
            for (uint32_t t = 0; t < a->T; t++)
                out[(size_t)t * out_stride + r] =
                    dot_q4_i8(row, cols, a->q + (size_t)t * a->q_stride,
                              a->d + (size_t)t * a->b_stride,
                              a->s + (size_t)t * a->b_stride);
            continue;
        }
        if (q4) { unpack_q4_row(wbuf, row, cols); w8 = wbuf; }
        else      w8 = (const int8_t *)row + pn_q8_qoff(cols);
        for (uint32_t t = 0; t < a->T; t++) {
            const int8_t *xq = a->q + (size_t)t * a->q_stride;
            const float  *xd = a->d + (size_t)t * a->b_stride;
            const float  *xs = a->s + (size_t)t * a->b_stride;
            out[(size_t)t * out_stride + r] =
                q4 ? pn_dot_i8(w8, wds, wds + nb, 1, nb, xq, xd, xs)
                   : pn_dot_i8(w8, wds, NULL,     0, nb, xq, xd, NULL);
        }
    }
}

void pn_k_gemm_i8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                  const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                  const pn_act8 *a, void *scratch) {
    gemm_i8(out, out_stride, r0, r1, w, row_bytes, type, cols, a, scratch, 0);
}

/* A prompt position: the panel, whose answer for a column does not depend on
 * how many came with it, where the decode, gemm_small and PN_KDOT_T dots add
 * a row's blocks four to a vector and fold them at the end (backend/kernels.h,
 * pn_ctx's panel_order). Those stay as they are: on the A76 ref's order costs
 * the K-quants' decode 10-13% (CLIMB.md, "one order", both rounds), so this
 * backend is exempt from it outside a prompt. A chunk too short for the
 * panel's repack (PN_PROMPT_T) takes the row chain, the panel's order at a
 * decode kernel's shape. */
void pn_k_gemm_i8_panel(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                        const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                        const pn_act8 *a, void *scratch) {
    gemm_i8(out, out_stride, r0, r1, w, row_bytes, type, cols, a, scratch, 1);
}

/* The head's scattered rows, one at a time through the gemm. */
void pn_k_gemv_rows(float *out, const int32_t *rows, uint32_t n,
                    const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                    const pn_act8 *a, void *scratch) {
    for (uint32_t i = 0; i < n; i++)
        pn_k_gemm_i8(out, 0, (uint32_t)rows[i], (uint32_t)rows[i] + 1, w, row_bytes,
                     type, cols, a, scratch);
}

/* One int8 dot: SDOT, which every core this backend builds for has. */
const char *pn_k_dot(int i) { return i <= 0 ? "sdot" : NULL; }

/* ------------------------------------------------------------ fp32 ------ */

/* fp32 dot. Four accumulators to cover the A76's FMLA latency: it retires two
 * 128-bit FMAs per cycle but each has ~4 cycles of latency, so one chain
 * would run at a quarter rate. */
static inline float dotf(const float *a, const float *b, uint32_t n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + i),      vld1q_f32(b + i));
        a1 = vfmaq_f32(a1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4)
        a0 = vfmaq_f32(a0, vld1q_f32(a + i), vld1q_f32(b + i));
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

/* Expand one stored row to fp32. The embedding lookup, the small f32 tensors
 * and the PN_NO_I8 fallback go through this; the big matmuls never leave
 * int8. */
void pn_k_dequant_row(float *out, const void *row, uint32_t type, uint32_t n) {
    if (type == PN_Q6_K) {
        /* The panel's unpack, widened to fp32: the sixteen runs of a
         * super-block as int8, each times its own d * scale. The same two
         * multiplies in the same order as the scalar definition in
         * backend/ref, so the same floats. It was a scalar loop while one
         * embedding row a token was all that came through here; the head's
         * sketch (core/head.c) reads every row of the head through it once
         * at load. */
        const unsigned char *blk = row;
        const uint8x16_t m4 = vdupq_n_u8(0x0F), m30 = vdupq_n_u8(0x30);
        const int8x16_t bias = vdupq_n_s8(32);
        for (uint32_t sb = 0; sb < pn_nsuper(n); sb++, blk += PN_Q6K_BB) {
            float32x4_t sv[4];
            float sc[16];
            q6k_scales(blk, q6k_d(blk), sv);
            for (int i = 0; i < 4; i++) vst1q_f32(sc + 4 * i, sv[i]);
            for (int h = 0; h < 2; h++) {
                int8x16_t V[8];
                { PN_Q6K_LOAD(h); PN_Q6K_RUNS(V, PN_Q6K_V); }
                float *o = out + (size_t)sb * PN_QK_K + 128 * h;
                for (int i = 0; i < 8; i++, o += 16) {
                    float dd = sc[8 * h + i];
                    int16x8_t lo = vmovl_s8(vget_low_s8(V[i])),
                              hi = vmovl_s8(vget_high_s8(V[i]));
                    vst1q_f32(o,      vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  dd));
                    vst1q_f32(o + 4,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), dd));
                    vst1q_f32(o + 8,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  dd));
                    vst1q_f32(o + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), dd));
                }
            }
        }
        return;
    }
    if (type == PN_Q4_K) {
        const unsigned char *b = row;
        for (uint32_t sb = 0; sb < pn_nsuper(n); sb++, b += PN_Q4K_BB) {
            float d  = pn_k_f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
            float dm = pn_k_f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
            for (int s = 0; s < 8; s++) {
                int sc, mn;
                pn_q4k_scale_min(b + 4, s, &sc, &mn);
                const unsigned char *q = b + 16 + 32 * (s / 2);
                float ds = d * (float)sc, ms = dm * (float)mn;
                float *o = out + (size_t)sb * PN_QK_K + 32 * s;
                for (int k = 0; k < PN_QK; k++) {
                    unsigned nib = (s & 1) ? (q[k] >> 4) : (q[k] & 15);
                    o[k] = ds * (float)nib - ms;
                }
            }
        }
        return;
    }
    switch (type) {
    case PN_F32:
        memcpy(out, row, (size_t)n * 4);
        return;
    case PN_Q8_0: {
        uint32_t nb = pn_nblocks(n);
        const uint16_t *d = row;
        const int8_t *q = (const int8_t *)row + pn_q8_qoff(n);
        for (uint32_t b = 0; b < nb; b++) {
            float dd = pn_k_f16_to_f32(d[b]);
            const int8_t *qb = q + (size_t)b * PN_QK;
            float *o = out + (size_t)b * PN_QK;
            for (int k = 0; k < PN_QK; k += 16) {
                int8x16_t v = vld1q_s8(qb + k);
                int16x8_t lo = vmovl_s8(vget_low_s8(v)), hi = vmovl_s8(vget_high_s8(v));
                vst1q_f32(o + k,      vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  dd));
                vst1q_f32(o + k + 4,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), dd));
                vst1q_f32(o + k + 8,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  dd));
                vst1q_f32(o + k + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), dd));
            }
        }
        return;
    }
    case PN_Q4_0: {
        uint32_t nb = pn_nblocks(n);
        const uint16_t *d = row;
        const uint8_t *q = (const uint8_t *)row + pn_q40_qoff(n);
        for (uint32_t b = 0; b < nb; b++) {
            float dd = pn_k_f16_to_f32(d[b]);
            const uint8_t *qb = q + (size_t)b * (PN_QK / 2);
            float *o = out + (size_t)b * PN_QK;
            /* ggml's order puts the low nibbles at k = 0..15 and the high
             * ones at 16..31, so unlike q4_1 there is no zip: the two halves
             * store straight, biased by -8. */
            uint8x16_t p8 = vld1q_u8(qb);
            const int8x16_t bias = vdupq_n_s8(8);
            int8x16_t v0 = vsubq_s8(vreinterpretq_s8_u8(
                               vandq_u8(p8, vdupq_n_u8(0x0F))), bias);
            int8x16_t v1 = vsubq_s8(vreinterpretq_s8_u8(
                               vshrq_n_u8(p8, 4)), bias);
            #define PN_Q40_STORE(dst, vec)                                      \
                do {                                                            \
                    int16x8_t l16 = vmovl_s8(vget_low_s8(vec));                 \
                    int16x8_t h16 = vmovl_s8(vget_high_s8(vec));                \
                    vst1q_f32((dst),      vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l16))),  dd)); \
                    vst1q_f32((dst) + 4,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l16))), dd)); \
                    vst1q_f32((dst) + 8,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h16))),  dd)); \
                    vst1q_f32((dst) + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h16))), dd)); \
                } while (0)
            PN_Q40_STORE(o, v0);
            PN_Q40_STORE(o + 16, v1);
            #undef PN_Q40_STORE
        }
        return;
    }
    case PN_Q4_1: {
        uint32_t nb = pn_nblocks(n);
        const uint16_t *d = row, *m = d + nb;
        const uint8_t *q = (const uint8_t *)row + pn_q4_qoff(n);
        for (uint32_t b = 0; b < nb; b++) {
            float dd = pn_k_f16_to_f32(d[b]), mm = pn_k_f16_to_f32(m[b]);
            const uint8_t *qb = q + (size_t)b * (PN_QK / 2);
            float *o = out + (size_t)b * PN_QK;
            /* 16 packed bytes hold 32 values as low/high nibbles; zip puts
             * them back in the order the format defines without touching
             * memory */
            uint8x16_t p8 = vld1q_u8(qb);
            uint8x16_t lo = vandq_u8(p8, vdupq_n_u8(0x0F));
            uint8x16_t hi = vshrq_n_u8(p8, 4);
            uint8x16_t v0 = vzip1q_u8(lo, hi), v1 = vzip2q_u8(lo, hi);
            const float32x4_t vm = vdupq_n_f32(mm);
            #define PN_Q4_STORE(dst, vec)                                       \
                do {                                                            \
                    uint16x8_t l16 = vmovl_u8(vget_low_u8(vec));                \
                    uint16x8_t h16 = vmovl_u8(vget_high_u8(vec));               \
                    vst1q_f32((dst),      vfmaq_n_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_low_u16(l16))),  dd)); \
                    vst1q_f32((dst) + 4,  vfmaq_n_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_high_u16(l16))), dd)); \
                    vst1q_f32((dst) + 8,  vfmaq_n_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_low_u16(h16))),  dd)); \
                    vst1q_f32((dst) + 12, vfmaq_n_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_high_u16(h16))), dd)); \
                } while (0)
            PN_Q4_STORE(o, v0);
            PN_Q4_STORE(o + 16, v1);
            #undef PN_Q4_STORE
        }
        return;
    }
    default:
        memset(out, 0, (size_t)n * 4);   /* the loader refuses other types */
        return;
    }
}

/* f32 rows, or any row dequantised one at a time. Compute bound, not memory
 * bound: the dequantise is more work per byte than the dot it feeds. */
void pn_k_gemm_f32(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                   const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                   const float *x, uint32_t x_stride, uint32_t T, float *wrow) {
    const char *wd = (const char *)w;
    for (uint32_t r = r0; r < r1; r++) {
        const void *row = wd + (size_t)r * row_bytes;
        const float *wf;
        if (type == PN_F32) wf = (const float *)row;
        else { pn_k_dequant_row(wrow, row, type, cols); wf = wrow; }
        for (uint32_t t = 0; t < T; t++)
            out[(size_t)t * out_stride + r] = dotf(wf, x + (size_t)t * x_stride, cols);
    }
}

/* ------------------------------------------------------- short conv --- */

/* Four channels at a time. The taps are stored per channel - w[ch][K] - so a
 * vector over channels wants tap j of four consecutive channels in one
 * register, which for the four-tap case vld4q_f32 does in a single load;
 * anything else is gathered through the stack, once per four channels and
 * amortised over the whole chunk. The rolling history then lives in registers
 * for the length of the chunk and the sequence loop touches memory only for
 * the input and the output.
 *
 * The SiLU is the platform's expf, one lane at a time, and not silu4: the
 * conv's output is the delta rule's q, k and v, so its error rides a
 * recurrence over the whole text rather than one FFN row. With silu4 here,
 * Qwen3.5-0.8B and 2B read 0.07-0.09% higher nll than either scalar form,
 * averaged over eight 2048-token slices (t 1.7-2.3 across slices), and a
 * more accurate silu4 (a seventh Taylor term, which removes pn_k_exp4's
 * small positive bias) did not close it. The divide stays a vector fdiv,
 * which gives the same bits as the scalar one, so the SiLU is ref's
 * y * (1 / (1 + expf(-y))) exactly; only the expf goes lane by lane. That
 * keeps the price to +0.5% of a Qwen3.5-0.8B prefill (inside its 0.8%
 * spread) and nothing on the 2B or at decode, where doing the divide lane by
 * lane as well cost 1.8% (CLIMB.md, "the conv's SiLU on Qwen3.5-0.8B and
 * 2B").
 *
 * That expf is the C library's and not core/libm.h's pn_expf, which cost
 * Qwen3.5-0.8B's prefill another 1.3% on a Pi 5. glibc's expf and the arm64
 * .exe's are one function on all 4,278,190,082 floats that are not NaN, so
 * a Linux board and a Windows one write the same bits here. macOS's is
 * another function: 2,041,856 floats come out off pn_expf there, against
 * glibc's 170,646, so a Mac's Qwen3.5 logits need not match
 * (CLIMB.md, 2026-10-27).
 *
 * The walk is down T rows `stride` floats apart, and for the four-tap case it
 * takes a whole 64-byte line of channels (four groups of four) per row rather
 * than a quarter of one. At Qwen3.5-9B's 8192 channels a row is 32 KB, so
 * every row is a new 16 KB page: the hardware prefetcher does not follow
 * across pages, the L1 TLB does not hold a chunk's rows, and a quarter-line
 * walk fetched each line four times at full latency. A line per row, and a
 * software prefetch four rows ahead - the one shape in this file where PRFM
 * pays, because the hardware is not following - took the op from 650 to 309
 * to 212 ms of a 512-token prefill on a Pi 5; ahead by 8 read 216, by 16 244
 * (CLIMB.md, "MiMo-V2.6-Distill-Qwen-9B", C1 and C2). Same arithmetic per
 * channel, so the same bits.
 */
static inline float32x4_t silu4_libm(float32x4_t y) {
    float e[4];
    vst1q_f32(e, vnegq_f32(y));
    for (int l = 0; l < 4; l++) e[l] = expf(e[l]);
    float32x4_t one = vdupq_n_f32(1.0f);
    return vmulq_f32(y, vdivq_f32(one, vaddq_f32(one, vld1q_f32(e))));
}
#define PN_CONV_LINE  4     /* groups of four channels: one line */
#define PN_CONV_AHEAD 4     /* rows prefetched ahead */
void pn_k_conv_silu(float *out, const float *x, uint32_t stride, uint32_t T,
                    const float *w, float *state, uint32_t C, uint32_t K,
                    uint32_t c0, uint32_t c1) {
    uint32_t ch = c0;
    if (K == 4) {
        for (; ch + 4 * PN_CONV_LINE <= c1; ch += 4 * PN_CONV_LINE) {
            float32x4_t tap[PN_CONV_LINE][4], h[PN_CONV_LINE][3];
            for (int g = 0; g < PN_CONV_LINE; g++) {
                float32x4x4_t t4 = vld4q_f32(w + (size_t)(ch + 4 * g) * 4);
                tap[g][0] = t4.val[0]; tap[g][1] = t4.val[1];
                tap[g][2] = t4.val[2]; tap[g][3] = t4.val[3];
                for (uint32_t r = 0; r < 3; r++)
                    h[g][r] = vld1q_f32(state + (size_t)r * C + ch + 4 * g);
            }
            for (uint32_t t = 0; t < T; t++) {
                const float *xt = x + (size_t)t * stride + ch;
                float *ot = out + (size_t)t * C + ch;
                if (t + PN_CONV_AHEAD < T) {
                    __builtin_prefetch(xt + (size_t)PN_CONV_AHEAD * stride, 0, 3);
                    __builtin_prefetch(ot + (size_t)PN_CONV_AHEAD * C, 1, 3);
                }
                for (int g = 0; g < PN_CONV_LINE; g++) {
                    float32x4_t cur = vld1q_f32(xt + 4 * g);
                    float32x4_t y = vmulq_f32(tap[g][3], cur);
                    y = vfmaq_f32(y, tap[g][0], h[g][0]);
                    y = vfmaq_f32(y, tap[g][1], h[g][1]);
                    y = vfmaq_f32(y, tap[g][2], h[g][2]);
                    vst1q_f32(ot + 4 * g, silu4_libm(y));
                    h[g][0] = h[g][1]; h[g][1] = h[g][2]; h[g][2] = cur;
                }
            }
            for (int g = 0; g < PN_CONV_LINE; g++)
                for (uint32_t r = 0; r < 3; r++)
                    vst1q_f32(state + (size_t)r * C + ch + 4 * g, h[g][r]);
        }
    }
    for (; ch + 4 <= c1; ch += 4) {
        float32x4_t tap[PN_K_CONV_MAX], h[PN_K_CONV_MAX];
        if (K == 4) {
            float32x4x4_t t4 = vld4q_f32(w + (size_t)ch * 4);
            tap[0] = t4.val[0]; tap[1] = t4.val[1];
            tap[2] = t4.val[2]; tap[3] = t4.val[3];
        } else {
            for (uint32_t j = 0; j < K; j++) {
                float tv[4];
                for (uint32_t l = 0; l < 4; l++) tv[l] = w[(size_t)(ch + l) * K + j];
                tap[j] = vld1q_f32(tv);
            }
        }
        for (uint32_t r = 0; r + 1 < K; r++) h[r] = vld1q_f32(state + (size_t)r * C + ch);
        for (uint32_t t = 0; t < T; t++) {
            float32x4_t cur = vld1q_f32(x + (size_t)t * stride + ch);
            float32x4_t y = vmulq_f32(tap[K - 1], cur);
            for (uint32_t r = 0; r + 1 < K; r++) y = vfmaq_f32(y, tap[r], h[r]);
            vst1q_f32(out + (size_t)t * C + ch, silu4_libm(y));
            for (uint32_t r = 0; r + 2 < K; r++) h[r] = h[r + 1];
            if (K > 1) h[K - 2] = cur;
        }
        for (uint32_t r = 0; r + 1 < K; r++) vst1q_f32(state + (size_t)r * C + ch, h[r]);
    }
    for (; ch < c1; ch++) {          /* the channels past the last group of four */
        const float *wc = w + (size_t)ch * K;
        float hist[PN_K_CONV_MAX];
        for (uint32_t r = 0; r + 1 < K; r++) hist[r] = state[(size_t)r * C + ch];
        for (uint32_t t = 0; t < T; t++) {
            float cur = x[(size_t)t * stride + ch];
            float y = wc[K - 1] * cur;
            for (uint32_t r = 0; r + 1 < K; r++) y = fmaf(wc[r], hist[r], y);
            out[(size_t)t * C + ch] = y * (1.0f / (1.0f + expf(-y)));
            for (uint32_t r = 0; r + 2 < K; r++) hist[r] = hist[r + 1];
            if (K > 1) hist[K - 2] = cur;
        }
        for (uint32_t r = 0; r + 1 < K; r++) state[(size_t)r * C + ch] = hist[r];
    }
}

/* ------------------------------------------------------ gated delta ---- */

/* Three quarters of a Qwen3.5 stack carries a [16][128][128] fp32 state
 * instead of a KV cache, and a decode token reads all of it and writes all of
 * it back: 18.9 MB each way for the 0.8B. Measured on a Pi 5 that stream is
 * DRAM bound, not compute bound - dropping the second pass entirely moved
 * decode by 0.6%, while dropping only the *stores* moved it by 10% - so what
 * this code has to do is keep one long ascending walk per pass and let the
 * accumulators live in L1. Two vectors per step cover the FMA latency at that
 * rate; wider unrolls measured no better. Storing to S once instead of twice
 * - a read-only first pass that recomputes the same `row * decay` in the
 * second - is bit for bit the same answer and measured *slower*, decode 17.0
 * against 17.4 tok/s: the second multiply costs more than the store saves.
 *
 * Lane by lane the arithmetic is the scalar loop in backend/ref, fused
 * multiply-add for fused multiply-add, so the two agree bit for bit. */
static void delta_step(float *S, uint32_t dk, uint32_t dv,
                       const float *q, const float *k, const float *v,
                       float decay, float beta, float qscale,
                       float *out, float *kv) {
    const float32x4_t vdec = vdupq_n_f32(decay);
    const uint32_t n4 = dv & ~3u;

    memset(kv, 0, (size_t)dv * sizeof(float));
    for (uint32_t i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv;
        const float ki = k[i];
        const float32x4_t vk = vdupq_n_f32(ki);
        uint32_t d = 0;
        for (; d + 8 <= n4; d += 8) {
            float32x4_t r0 = vmulq_f32(vld1q_f32(row + d),     vdec);
            float32x4_t r1 = vmulq_f32(vld1q_f32(row + d + 4), vdec);
            vst1q_f32(row + d,     r0);
            vst1q_f32(row + d + 4, r1);
            vst1q_f32(kv + d,     vfmaq_f32(vld1q_f32(kv + d),     vk, r0));
            vst1q_f32(kv + d + 4, vfmaq_f32(vld1q_f32(kv + d + 4), vk, r1));
        }
        for (; d < n4; d += 4) {
            float32x4_t r = vmulq_f32(vld1q_f32(row + d), vdec);
            vst1q_f32(row + d, r);
            vst1q_f32(kv + d, vfmaq_f32(vld1q_f32(kv + d), vk, r));
        }
        for (; d < dv; d++) { row[d] *= decay; kv[d] = fmaf(ki, row[d], kv[d]); }
    }

    for (uint32_t d = 0; d < dv; d++) kv[d] = (v[d] - kv[d]) * beta;
    memset(out, 0, (size_t)dv * sizeof(float));

    for (uint32_t i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv;
        const float ki = k[i], qi = q[i] * qscale;
        const float32x4_t vk = vdupq_n_f32(ki), vq = vdupq_n_f32(qi);
        uint32_t d = 0;
        for (; d + 8 <= n4; d += 8) {
            float32x4_t r0 = vfmaq_f32(vld1q_f32(row + d),     vk, vld1q_f32(kv + d));
            float32x4_t r1 = vfmaq_f32(vld1q_f32(row + d + 4), vk, vld1q_f32(kv + d + 4));
            vst1q_f32(row + d,     r0);
            vst1q_f32(row + d + 4, r1);
            vst1q_f32(out + d,     vfmaq_f32(vld1q_f32(out + d),     vq, r0));
            vst1q_f32(out + d + 4, vfmaq_f32(vld1q_f32(out + d + 4), vq, r1));
        }
        for (; d < n4; d += 4) {
            float32x4_t r = vfmaq_f32(vld1q_f32(row + d), vk, vld1q_f32(kv + d));
            vst1q_f32(row + d, r);
            vst1q_f32(out + d, vfmaq_f32(vld1q_f32(out + d), vq, r));
        }
        for (; d < dv; d++) {
            row[d] = fmaf(ki, kv[d], row[d]);
            out[d] = fmaf(qi, row[d], out[d]);
        }
    }
}

/* A prompt chunk is a different machine. The state is in cache, not DRAM, and
 * the two-pass step above is bound by its loads and stores: per four lanes of
 * a row it writes the row twice and its kv and out accumulators once each.
 * But lane d of the delta rule reads only column d of S, so a 16-lane column
 * slice can be taken through every token of the chunk on its own, with kv
 * and out in registers from the first token to the last. And the second pass
 * of token t and the first pass of token t+1 touch each element back to back,
 * so they fuse:
 *
 *     r = S + k_t * u_t;  out_t += q_t * r;  S = r * decay_{t+1};  kv += k_{t+1} * S
 *
 * one load and one store an element a token, where the step pays three of
 * each. Every lane still sees the same operations in the same order, so this
 * is bit-identical to T calls of delta_step. Qwen3.5-9B, one 512-token
 * prefill: the recurrence 1067 -> 683 ms on a Pi 5. The loop is 13.5 cycles a
 * row-slice-token with the slice in L1, against ~10.5 of vector-pipe work
 * (17 FP ops and the stores' data), and copying the slice to a contiguous
 * tile bought nothing (D3). The same slicing
 * one token at a time (the step's contract) lost 2-4 ms a decode token to
 * the strided walk - which is why T == 1 keeps the ascending passes (CLIMB.md,
 * "MiMo-V2.6-Distill-Qwen-9B", D1 and D2). */
#define PN_DSL 4                    /* vectors in a column slice: one line */
static inline __attribute__((always_inline))
void delta_slice(float *S, uint32_t dk, uint32_t dv, uint32_t T, int nvec,
                 const float *q, const float *k, uint32_t qks,
                 const float *v, uint32_t vs, const float *decay,
                 const float *beta, float qscale, float *out, uint32_t os) {
    float32x4_t kv[PN_DSL], o[PN_DSL];
    const float32x4_t vd0 = vdupq_n_f32(decay[0]);
    for (int j = 0; j < nvec; j++) kv[j] = vdupq_n_f32(0);
    for (uint32_t i = 0; i < dk; i++) {             /* token 0, first pass */
        float *row = S + (size_t)i * dv;
        const float32x4_t vk = vdupq_n_f32(k[i]);
        for (int j = 0; j < nvec; j++) {
            float32x4_t r = vmulq_f32(vld1q_f32(row + 4 * j), vd0);
            vst1q_f32(row + 4 * j, r);
            kv[j] = vfmaq_f32(kv[j], vk, r);
        }
    }
    for (uint32_t t = 0; t < T; t++) {
        const float *qt = q + (size_t)t * qks, *kt = k + (size_t)t * qks;
        const float32x4_t vb = vdupq_n_f32(beta[t]);
        for (int j = 0; j < nvec; j++) {
            kv[j] = vmulq_f32(vsubq_f32(vld1q_f32(v + (size_t)t * vs + 4 * j), kv[j]), vb);
            o[j] = vdupq_n_f32(0);
        }
        if (t + 1 < T) {
            const float *kn = kt + qks;
            const float32x4_t vdn = vdupq_n_f32(decay[t + 1]);
            float32x4_t kn_acc[PN_DSL];
            for (int j = 0; j < nvec; j++) kn_acc[j] = vdupq_n_f32(0);
            for (uint32_t i = 0; i < dk; i++) {
                float *row = S + (size_t)i * dv;
                const float32x4_t vk = vdupq_n_f32(kt[i]);
                const float32x4_t vq = vdupq_n_f32(qt[i] * qscale);
                const float32x4_t vkn = vdupq_n_f32(kn[i]);
                for (int j = 0; j < nvec; j++) {
                    float32x4_t r = vfmaq_f32(vld1q_f32(row + 4 * j), vk, kv[j]);
                    o[j] = vfmaq_f32(o[j], vq, r);
                    r = vmulq_f32(r, vdn);
                    vst1q_f32(row + 4 * j, r);
                    kn_acc[j] = vfmaq_f32(kn_acc[j], vkn, r);
                }
            }
            for (int j = 0; j < nvec; j++) kv[j] = kn_acc[j];
        } else {
            for (uint32_t i = 0; i < dk; i++) {
                float *row = S + (size_t)i * dv;
                const float32x4_t vk = vdupq_n_f32(kt[i]);
                const float32x4_t vq = vdupq_n_f32(qt[i] * qscale);
                for (int j = 0; j < nvec; j++) {
                    float32x4_t r = vfmaq_f32(vld1q_f32(row + 4 * j), vk, kv[j]);
                    vst1q_f32(row + 4 * j, r);
                    o[j] = vfmaq_f32(o[j], vq, r);
                }
            }
        }
        for (int j = 0; j < nvec; j++) vst1q_f32(out + (size_t)t * os + 4 * j, o[j]);
    }
}

void pn_k_delta_chunk(float *S, uint32_t dk, uint32_t dv, uint32_t T,
                      const float *q, const float *k, uint32_t qk_stride,
                      const float *v, uint32_t v_stride,
                      const float *decay, const float *beta, float qscale,
                      float *out, uint32_t out_stride, float *scratch) {
    if (T == 1 || dv % 4) {
        for (uint32_t t = 0; t < T; t++)
            delta_step(S, dk, dv, q + (size_t)t * qk_stride,
                       k + (size_t)t * qk_stride, v + (size_t)t * v_stride,
                       decay[t], beta[t], qscale, out + (size_t)t * out_stride,
                       scratch);
        return;
    }
    uint32_t d = 0;
    for (; d + 4 * PN_DSL <= dv; d += 4 * PN_DSL)
        delta_slice(S + d, dk, dv, T, PN_DSL, q, k, qk_stride, v + d, v_stride,
                    decay, beta, qscale, out + d, out_stride);
    for (; d < dv; d += 4)
        delta_slice(S + d, dk, dv, T, 1, q, k, qk_stride, v + d, v_stride,
                    decay, beta, qscale, out + d, out_stride);
}

/* --------------------------------------------------------- attention ---- */
/*
 * The query heads that share a kv head all walk the same cache row. Reading
 * and converting it once for all of them, instead of once each, is most of
 * what makes attention cheap: the fp16->fp32 conversion costs more than the
 * multiply-add it feeds. A 16-head / 2-kv-head model gives G = 8; the switch
 * makes G a literal so the accumulator array lives in registers.
 *
 * G = 5 (40 q heads over 8 kv, Granite 4.2-3B) is a case here rather than in
 * the fours-plus-remainder path below, which served it as a dotx4 plus a
 * dotx1 and so walked the row twice: one token's attention over a 44.6 MB
 * cache 18.3 -> 16.0 ms, prefill 31.80 -> 32.25 tok/s. Bit-identical to the
 * two calls it replaces - same lanes, same fold - and it does not cost either
 * entry point its inlining (nm -S finds no pn_k_attn_scores). Decode did not
 * move: this loop is issue bound, so what it saves is the op count and not
 * the halved cache read.
 */
#define PN_DOTX_BODY(G)                                                        \
    do {                                                                       \
        float32x4_t a0[G], a1[G];                                              \
        for (int g = 0; g < (G); g++) { a0[g] = vdupq_n_f32(0); a1[g] = a0[g]; } \
        uint32_t i = 0;                                                        \
        for (; i + 8 <= n; i += 8) {                                           \
            float16x8_t hv = vld1q_f16((const __fp16 *)(k + i));               \
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(hv));                   \
            float32x4_t hi = vcvt_f32_f16(vget_high_f16(hv));                  \
            for (int g = 0; g < (G); g++) {                                    \
                const float *qg = q + (size_t)g * qs + i;                      \
                a0[g] = vfmaq_f32(a0[g], vld1q_f32(qg),     lo);               \
                a1[g] = vfmaq_f32(a1[g], vld1q_f32(qg + 4), hi);               \
            }                                                                  \
        }                                                                      \
        for (int g = 0; g < (G); g++) {                                        \
            float s = vaddvq_f32(vaddq_f32(a0[g], a1[g]));                     \
            for (uint32_t j = i; j < n; j++)                                   \
                s += q[(size_t)g * qs + j] * pn_k_f16_to_f32(k[j]);            \
            out[g] = s;                                                        \
        }                                                                      \
    } while (0)

#define PN_AXPYX_BODY(G)                                                       \
    do {                                                                       \
        uint32_t i = 0;                                                        \
        for (; i + 8 <= n; i += 8) {                                           \
            float16x8_t hv = vld1q_f16((const __fp16 *)(v + i));               \
            float32x4_t lo = vcvt_f32_f16(vget_low_f16(hv));                   \
            float32x4_t hi = vcvt_f32_f16(vget_high_f16(hv));                  \
            for (int g = 0; g < (G); g++) {                                    \
                float *og = o + (size_t)g * os + i;                            \
                vst1q_f32(og,     vfmaq_n_f32(vld1q_f32(og),     lo, w[g]));   \
                vst1q_f32(og + 4, vfmaq_n_f32(vld1q_f32(og + 4), hi, w[g]));   \
            }                                                                  \
        }                                                                      \
        for (int g = 0; g < (G); g++)                                          \
            for (uint32_t j = i; j < n; j++)                                   \
                o[(size_t)g * os + j] = fmaf(w[g], pn_k_f16_to_f32(v[j]),      \
                                             o[(size_t)g * os + j]);           \
    } while (0)

/* Group sizes other than the specialised ones below: fours until fewer than
 * four are left, so the cache row - the operand that comes from DRAM, unlike
 * the queries - is walked ceil(G/4) times rather than G times. A geometry
 * like fifteen query heads over five kv heads used to read it once per head.
 * Out of line because it is cold, and because the two entry points have to
 * stay small enough to be inlined into the attention loop (see the Makefile's
 * inline budget: it is worth 4% of prefill). */
static void dotx4(float *out, const float *q, uint32_t qs,
                  const uint16_t *k, uint32_t n) { PN_DOTX_BODY(4); }
static void dotx2(float *out, const float *q, uint32_t qs,
                  const uint16_t *k, uint32_t n) { PN_DOTX_BODY(2); }
static void dotx1(float *out, const float *q, uint32_t qs,
                  const uint16_t *k, uint32_t n) { PN_DOTX_BODY(1); }

static void scores_wide(float *out, const float *q, uint32_t qs, uint32_t G,
                        const uint16_t *k, uint32_t n) {
    uint32_t g = 0;
    for (; g + 4 <= G; g += 4) dotx4(out + g, q + (size_t)g * qs, qs, k, n);
    if (G - g >= 2) { dotx2(out + g, q + (size_t)g * qs, qs, k, n); g += 2; }
    if (g < G)        dotx1(out + g, q + (size_t)g * qs, qs, k, n);
}

static void axpyx4(float *o, uint32_t os, const float *w,
                   const uint16_t *v, uint32_t n) { PN_AXPYX_BODY(4); }
static void axpyx2(float *o, uint32_t os, const float *w,
                   const uint16_t *v, uint32_t n) { PN_AXPYX_BODY(2); }
static void axpyx1(float *o, uint32_t os, const float *w,
                   const uint16_t *v, uint32_t n) { PN_AXPYX_BODY(1); }

static void accum_wide(float *o, uint32_t os, uint32_t G, const float *w,
                       const uint16_t *v, uint32_t n) {
    uint32_t g = 0;
    for (; g + 4 <= G; g += 4) axpyx4(o + (size_t)g * os, os, w + g, v, n);
    if (G - g >= 2) { axpyx2(o + (size_t)g * os, os, w + g, v, n); g += 2; }
    if (g < G)        axpyx1(o + (size_t)g * os, os, w + g, v, n);
}

/* one score per query head, against one cache row */
void pn_k_attn_scores(float *out, const float *q, uint32_t qs, uint32_t G,
                      const uint16_t *k, uint32_t n) {
    switch (G) {
    case 16: PN_DOTX_BODY(16); return;
    case 8:  PN_DOTX_BODY(8);  return;
    case 5:  PN_DOTX_BODY(5);  return;
    case 4:  PN_DOTX_BODY(4);  return;
    case 3:  PN_DOTX_BODY(3);  return;
    case 2:  PN_DOTX_BODY(2);  return;
    case 1:  PN_DOTX_BODY(1);  return;
    default: scores_wide(out, q, qs, G, k, n);
    }
}

void pn_k_attn_accum(float *o, uint32_t os, uint32_t G, const float *w,
                     const uint16_t *v, uint32_t n) {
    switch (G) {
    case 16: PN_AXPYX_BODY(16); return;
    case 8:  PN_AXPYX_BODY(8);  return;
    case 5:  PN_AXPYX_BODY(5);  return;
    case 4:  PN_AXPYX_BODY(4);  return;
    case 3:  PN_AXPYX_BODY(3);  return;
    case 2:  PN_AXPYX_BODY(2);  return;
    case 1:  PN_AXPYX_BODY(1);  return;
    default: accum_wide(o, os, G, w, v, n);
    }
}

/* ------------------------------------------- attention over a run of positions */
/*
 * The two entry points above are called once per cached position, which fixes
 * the traversal order from outside: positions outermost, head_dim innermost.
 * Taking the whole run in one call lets each kernel choose its own, and the
 * accumulate wants the opposite one. They are called once per (layer, kv head)
 * rather than once per cached position, so unlike the pair above they do not
 * have to fit the inline budget, and that is what pays for the specialised
 * bodies here.
 *
 * Both are bit-identical to the per-position pair they replace (tests/attnbench
 * compares 102400 output floats and reports 0 differing; tests/kcheck compares
 * them directly). Granite 4.2-3B geometry - 40 layers x 8 kv heads, G = 5,
 * head_dim 64, 544 cached positions, one decode token's attention single
 * threaded, medians of five:
 *
 *   scores  12.08 -> 6.87 ms      accum  9.56 -> 5.85 ms
 *
 * accum: head_dim outside, positions inside. Per position the old order
 * re-loaded and re-stored the whole G x head_dim output block - at G = 5,
 * head_dim 64 that is 80 loads and 80 stores against 96 vector ops of
 * arithmetic, so it ran against the single store port rather than the two
 * ASIMD pipes. Holding a PN_ACC_DB-wide slice of the output in registers for
 * the length of the run stores it once. PN_ACC_DB at 4 / 8 / 16 / 32: accum
 * 10.15 / 6.81 / 5.59 / 6.16 ms - 32 spills 40 accumulators, 4 walks V sixteen
 * times. The V rows are then walked head_dim/PN_ACC_DB times rather than once,
 * which is free at head_dim 64 and was +7.4% at 256 until the position loop
 * was chunked to hold PN_ACC_KB of them; see PN_ACC_KB.
 *
 * scores: order unchanged - its reused operand is the query row, which is
 * already in L1 - but the head_dim loop is specialised on head_dim 64 so that
 * it is fully unrolled with constant offsets, which is 37% of it. It is the
 * literal that does that and not the unrolling: `#pragma GCC unroll` 2/4/8 on
 * the runtime loop reads 9.65 / 9.75 / 10.31 ms against 6.53 for the literal,
 * and so does a literal 64-lane block inside a runtime outer loop (11.17).
 * head_dim 128 and 256 have cases of their own too, added a climb later and
 * without the pragma; the comment on pn_k_attn_scores_n below is where the
 * difference between the literal and the pragma is priced.
 * `vld1q_f32_x2` for the two halves of the query row is worse (attention 20.16
 * against 19.32 ms).
 *
 * What is NOT in scores, by ablation before the unroll: pinning the query
 * index so every query load hits one line is worth 3%, pinning the K index so
 * the cache row never streams is worth 5%, both together 17%. The loop is
 * bound by its own issue and not by either operand - c5 and g1b a third time,
 * on a third measurement.
 */
#define PN_ACC_DB 16    /* head_dim slice held in registers: G*DB/4 accumulators */

#define PN_UNROLL8 _Pragma("GCC unroll 8")

/* PN_HD_LIT=0 builds the head_dim 128 and 256 cases out, which is what the
 * before column of h4b2's table is. */
#ifndef PN_HD_LIT
#define PN_HD_LIT 1
#endif

#define PN_SCORES_N_BODY(G, HD, UNR)                                           \
    do {                                                                       \
        float mx[G];                                                           \
        for (int g = 0; g < (G); g++) mx[g] = rowmax[g];                       \
        for (uint32_t j = 0; j < n; j++) {                                     \
            const uint16_t *kr = k + (size_t)j * ks;                           \
            float32x4_t a0[G], a1[G];                                          \
            for (int g = 0; g < (G); g++) { a0[g] = vdupq_n_f32(0); a1[g] = a0[g]; } \
            uint32_t i = 0;                                                    \
            UNR                                                                \
            for (; i + 8 <= (HD); i += 8) {                                    \
                float16x8_t hv = vld1q_f16((const __fp16 *)(kr + i));          \
                float32x4_t lo = vcvt_f32_f16(vget_low_f16(hv));               \
                float32x4_t hi = vcvt_f32_f16(vget_high_f16(hv));              \
                for (int g = 0; g < (G); g++) {                                \
                    const float *qg = q + (size_t)g * qs + i;                  \
                    a0[g] = vfmaq_f32(a0[g], vld1q_f32(qg),     lo);           \
                    a1[g] = vfmaq_f32(a1[g], vld1q_f32(qg + 4), hi);           \
                }                                                              \
            }                                                                  \
            for (int g = 0; g < (G); g++) {                                    \
                float s = vaddvq_f32(vaddq_f32(a0[g], a1[g]));                 \
                for (uint32_t d = i; d < hd; d++)                              \
                    s += q[(size_t)g * qs + d] * pn_k_f16_to_f32(kr[d]);       \
                s *= scale;                                                    \
                out[(size_t)g * os + j] = s;                                   \
                if (s > mx[g]) mx[g] = s;                                      \
            }                                                                  \
        }                                                                      \
        for (int g = 0; g < (G); g++) rowmax[g] = mx[g];                       \
    } while (0)

/* V footprint held in L1 across the head_dim passes. At 8 / 16 / 32 / 64 /
 * 1024 KB, attention against the per-position path: granite (G=5, hd 64)
 * -28.8 / -28.8 / -30.0 / -30.3 / -30.4%, spark (G=4, hd 256) -11.4 / -10.6 /
 * -9.7 / -6.5 / +5.4%, qwen (G=8, hd 256) -9.9 / -11.2 / -10.7 / -0.1 / +1.8%.
 * 32 KB is the compromise; without the chunking at all (the 1024 column) the
 * head_dim-256 geometries are slower than what they replace. */
#ifndef PN_ACC_KB
#define PN_ACC_KB 32
#endif

#define PN_ACCUM_N_BODY(G, DB)                                        \
    do {                                                                       \
        uint32_t pc = (uint32_t)PN_ACC_KB * 1024u / (2u * hd);                 \
        if (pc < 1) pc = 1;                                                    \
        for (uint32_t j0 = 0; j0 < n; j0 += pc) {                              \
            uint32_t j1 = j0 + pc < n ? j0 + pc : n;                           \
            uint32_t d = 0;                                                    \
            for (; d + (DB) <= hd; d += (DB)) {                                \
                float32x4_t a[(G)][(DB) / 4];                                  \
                for (int g = 0; g < (G); g++)                                  \
                    for (int c = 0; c < (DB) / 4; c++)                         \
                        a[g][c] = vld1q_f32(o + (size_t)g * os + d + 4 * c);   \
                for (uint32_t j = j0; j < j1; j++) {                           \
                    const uint16_t *vr = v + (size_t)j * vs + d;               \
                    float32x4_t t[(DB) / 4];                                   \
                    for (int c = 0; c < (DB) / 8; c++) {                       \
                        float16x8_t hv = vld1q_f16((const __fp16 *)(vr + 8 * c)); \
                        t[2 * c]     = vcvt_f32_f16(vget_low_f16(hv));         \
                        t[2 * c + 1] = vcvt_f32_f16(vget_high_f16(hv));        \
                    }                                                          \
                    for (int g = 0; g < (G); g++) {                            \
                        float wg = w[(size_t)g * ws + j];                      \
                        for (int c = 0; c < (DB) / 4; c++)                     \
                            a[g][c] = vfmaq_n_f32(a[g][c], t[c], wg);          \
                    }                                                          \
                }                                                              \
                for (int g = 0; g < (G); g++)                                  \
                    for (int c = 0; c < (DB) / 4; c++)                         \
                        vst1q_f32(o + (size_t)g * os + d + 4 * c, a[g][c]);    \
            }                                                                  \
            for (; d < hd; d++) {                                              \
                float acc[(G)];                                                \
                for (int g = 0; g < (G); g++) acc[g] = o[(size_t)g * os + d];  \
                for (uint32_t j = j0; j < j1; j++) {                           \
                    float vv = pn_k_f16_to_f32(v[(size_t)j * vs + d]);         \
                    for (int g = 0; g < (G); g++)                              \
                        acc[g] = fmaf(w[(size_t)g * ws + j], vv, acc[g]);      \
                }                                                              \
                for (int g = 0; g < (G); g++) o[(size_t)g * os + d] = acc[g];  \
            }                                                                  \
        }                                                                      \
    } while (0)

/* core rejects a model with more query heads per kv head than this; the
 * backend does not include core's header, so it is repeated rather than
 * shared. It is the size of one stack row, not a policy. */
#define PN_K_MAXG 16

/* Group sizes with no case below, and head dims with no case below: one call
 * of the per-position kernel per position, which is what the whole file did
 * before. Out of line and cold. */
static void scores_n_wide(float *out, uint32_t os, const float *q, uint32_t qs,
                          uint32_t G, const uint16_t *k, uint32_t ks,
                          uint32_t n, uint32_t hd, float scale, float *rowmax) {
    for (uint32_t j = 0; j < n; j++) {
        float tmp[PN_K_MAXG];
        pn_k_attn_scores(tmp, q, qs, G, k + (size_t)j * ks, hd);
        for (uint32_t g = 0; g < G; g++) {
            float v = tmp[g] * scale;
            out[(size_t)g * os + j] = v;
            if (v > rowmax[g]) rowmax[g] = v;
        }
    }
}

static void accum_n_wide(float *o, uint32_t os, uint32_t G, const float *w,
                         uint32_t ws, const uint16_t *v, uint32_t vs,
                         uint32_t n, uint32_t hd) {
    for (uint32_t j = 0; j < n; j++) {
        float wr[PN_K_MAXG];
        for (uint32_t g = 0; g < G; g++) wr[g] = w[(size_t)g * ws + j];
        pn_k_attn_accum(o, os, G, wr, v + (size_t)j * vs, hd);
    }
}

/* Eight rows and more at head_dim 64: the block path of core/forward.c,
 * which hands this eight columns of one query head of a file under four
 * query heads per kv head (SmolLM2, LFM2.5). On this core the K conversion,
 * not the FMA, is what the scores pay for: FCVTL issues one every two cycles and
 * owns a pipe (the isabench table above), and the per-position body converts
 * every K chunk once per call while its rows fold one at a time. Here a run of
 * PN_ATT_KB of K rows is converted to fp32 once into a stack buffer, and a
 * register tile of four rows x two positions works from it: one query load
 * feeds two positions, one K load four rows. Each (row, position) keeps the
 * two lane accumulators the per-position body keeps and folds them the same
 * way (vpaddq twice is vaddvq's ((l0+l1)+(l2+l3))), so every score is
 * bit-identical; kcheck compares them. The tile's rows are packed into a
 * stack copy first so that every query address is a constant offset from one
 * register (gcc 12 spilled a pointer per row and offset otherwise), and the
 * lane loop is unrolled by four, not fully: a full unroll hoists every load
 * and spills the accumulators. One A76, a 256-position run at head_dim 64,
 * G = 8: 7.73 GMAC/s through the body above, 8.11 tiled from fp16, 9.44
 * from the converted run; G = 16 4.52 -> 10.92. Only at head_dim 64: the
 * body's literal cases at 128 and 256 already run at 10.2 and 11.1 for
 * G = 8, and the tile reads 10.4 and 10.6 there.
 *
 * Seven rows and fewer keep the body above. Read from DRAM, as a decode
 * token's cache is, the conversion pass breaks the one stream the body
 * walks: Granite 4.2-3B's G = 5 decode attention took 8.0 ms of scores
 * through this path against 6.8 through the body (tests/attnbench), and at
 * four rows and under the tile does not beat the body even from L1. So no
 * shipping file's decode comes here: the one with eight query heads per kv
 * head (MiniCPM5) is head_dim 128, and core splits its decode group into
 * fours anyway.
 * backend/neon-dp/CLIMB.md, 2026-10-05, T1b.
 *
 * Each tile's first eight dimensions are a multiply, not a fused add into
 * zeroed accumulators: the same value (0 + a*b is a*b but for the sign of
 * an exact zero, which no softmax sees), without the MOVIs, which the PMU
 * counted at a tenth of the tile's vector ops. Scores 103.3 -> 99.0 ms a
 * Gemma 4 tower layer at 2394 patches (tests/encattn); a three-row by
 * four-position tile spilled under gcc 12 and lost, 103 -> 110.
 * CLIMB.md, 2026-10-17, s1 and s2. */
#define PN_ATT_KB 16

#define PN_SC_TILE(R, HD)                                                      \
    do {                                                                       \
        float32x4_t a0[R][2], a1[R][2];                                        \
        const float *k0 = kbuf + (size_t)(j - j0) * (HD), *k1 = k0 + (HD);     \
        {                                                                      \
            float32x4_t l0 = vld1q_f32(k0), h0 = vld1q_f32(k0 + 4);            \
            float32x4_t l1 = vld1q_f32(k1), h1 = vld1q_f32(k1 + 4);            \
            for (int r = 0; r < (R); r++) {                                    \
                float32x4_t ql = vld1q_f32(qp + r * (HD));                     \
                float32x4_t qh = vld1q_f32(qp + r * (HD) + 4);                 \
                a0[r][0] = vmulq_f32(ql, l0); a1[r][0] = vmulq_f32(qh, h0);    \
                a0[r][1] = vmulq_f32(ql, l1); a1[r][1] = vmulq_f32(qh, h1);    \
            }                                                                  \
        }                                                                      \
        _Pragma("GCC unroll 4")                                                     \
        for (uint32_t i = 8; i + 8 <= (HD); i += 8) {                          \
            float32x4_t l0 = vld1q_f32(k0 + i), h0 = vld1q_f32(k0 + i + 4);    \
            float32x4_t l1 = vld1q_f32(k1 + i), h1 = vld1q_f32(k1 + i + 4);    \
            for (int r = 0; r < (R); r++) {                                    \
                float32x4_t ql = vld1q_f32(qp + r * (HD) + i);                 \
                float32x4_t qh = vld1q_f32(qp + r * (HD) + i + 4);             \
                a0[r][0] = vfmaq_f32(a0[r][0], ql, l0);                        \
                a1[r][0] = vfmaq_f32(a1[r][0], qh, h0);                        \
                a0[r][1] = vfmaq_f32(a0[r][1], ql, l1);                        \
                a1[r][1] = vfmaq_f32(a1[r][1], qh, h1);                        \
            }                                                                  \
        }                                                                      \
        for (int r = 0; r < (R); r++) {                                        \
            float32x4_t z = vpaddq_f32(vaddq_f32(a0[r][0], a1[r][0]),          \
                                       vaddq_f32(a0[r][1], a1[r][1]));         \
            float32x2_t s = vmul_n_f32(vpadd_f32(vget_low_f32(z), vget_high_f32(z)), scale); \
            vst1_f32(og + (size_t)r * os + j, s);                              \
            mxv[r] = vmax_f32(mxv[r], s);                                      \
        }                                                                      \
    } while (0)

/* one position, R rows, for the odd position at the end of a run */
#define PN_SC_ONE(R, HD)                                                       \
    do {                                                                       \
        float32x4_t a0[R], a1[R];                                              \
        const float *k0 = kbuf + (size_t)(j - j0) * (HD);                      \
        {                                                                      \
            float32x4_t l0 = vld1q_f32(k0), h0 = vld1q_f32(k0 + 4);            \
            for (int r = 0; r < (R); r++) {                                    \
                a0[r] = vmulq_f32(vld1q_f32(qp + r * (HD)), l0);               \
                a1[r] = vmulq_f32(vld1q_f32(qp + r * (HD) + 4), h0);           \
            }                                                                  \
        }                                                                      \
        _Pragma("GCC unroll 4")                                                     \
        for (uint32_t i = 8; i + 8 <= (HD); i += 8) {                          \
            float32x4_t l0 = vld1q_f32(k0 + i), h0 = vld1q_f32(k0 + i + 4);    \
            for (int r = 0; r < (R); r++) {                                    \
                a0[r] = vfmaq_f32(a0[r], vld1q_f32(qp + r * (HD) + i), l0);    \
                a1[r] = vfmaq_f32(a1[r], vld1q_f32(qp + r * (HD) + i + 4), h0); \
            }                                                                  \
        }                                                                      \
        for (int r = 0; r < (R); r++) {                                        \
            float s = vaddvq_f32(vaddq_f32(a0[r], a1[r])) * scale;             \
            og[(size_t)r * os + j] = s;                                        \
            mxv[r] = vmax_f32(mxv[r], vdup_n_f32(s));                          \
        }                                                                      \
    } while (0)

#define PN_SC_ROWS(R, HD)                                                      \
    do {                                                                       \
        float32x2_t mxv[R];                                                    \
        float qp[(R) * (HD)];                                                  \
        for (int r = 0; r < (R); r++)                                          \
            memcpy(qp + r * (HD), qg + (size_t)r * qs, (HD) * sizeof(float));  \
        for (int r = 0; r < (R); r++) mxv[r] = vdup_n_f32(mx[g0 + r]);         \
        uint32_t j = j0;                                                       \
        for (; j + 2 <= j1; j += 2) PN_SC_TILE(R, HD);                         \
        if (j < j1) PN_SC_ONE(R, HD);                                          \
        for (int r = 0; r < (R); r++) mx[g0 + r] = vmaxv_f32(mxv[r]);          \
    } while (0)

#define PN_SC_RUN(HD)                                                          \
    do {                                                                       \
        uint32_t pc = PN_ATT_KB * 256u / (HD) < 2 ? 2 : PN_ATT_KB * 256u / (HD); \
        float kbuf[PN_ATT_KB * 256u];                                          \
        for (uint32_t j0 = 0; j0 < n; j0 += pc) {                              \
            uint32_t j1 = j0 + pc < n ? j0 + pc : n;                           \
            for (uint32_t jj = j0; jj < j1; jj++)                              \
                for (uint32_t i = 0; i < (HD); i += 8) {                       \
                    float16x8_t hv = vld1q_f16((const __fp16 *)(k + (size_t)jj * ks + i)); \
                    float *kd = kbuf + (size_t)(jj - j0) * (HD) + i;           \
                    vst1q_f32(kd, vcvt_f32_f16(vget_low_f16(hv)));             \
                    vst1q_f32(kd + 4, vcvt_high_f32_f16(hv));                  \
                }                                                              \
            for (uint32_t g0 = 0; g0 < G; g0 += 4) {                           \
                const float *qg = q + (size_t)g0 * qs;                         \
                float *og = out + (size_t)g0 * os;                             \
                switch (G - g0 < 4 ? G - g0 : 4) {                             \
                case 4: PN_SC_ROWS(4, HD); break;                              \
                case 3: PN_SC_ROWS(3, HD); break;                              \
                case 2: PN_SC_ROWS(2, HD); break;                              \
                default: PN_SC_ROWS(1, HD); break;                             \
                }                                                              \
            }                                                                  \
        }                                                                      \
    } while (0)

static void scores_n_tiled(float *out, uint32_t os, const float *q, uint32_t qs,
                           uint32_t G, const uint16_t *k, uint32_t ks,
                           uint32_t n, uint32_t hd, float scale, float *rowmax) {
    (void)hd;   /* 64: the one head_dim it is taken at */
    float mx[PN_K_MAXG];
    for (uint32_t g = 0; g < G; g++) mx[g] = rowmax[g];
    PN_SC_RUN(64);
    for (uint32_t g = 0; g < G; g++) rowmax[g] = mx[g];
}

#define PN_SCORES_N_SW(HD, UNR)                                                \
    switch (G) {                                                               \
    case 16: PN_SCORES_N_BODY(16, HD, UNR); return;                            \
    case 8:  PN_SCORES_N_BODY(8,  HD, UNR); return;                            \
    case 5:  PN_SCORES_N_BODY(5,  HD, UNR); return;                            \
    case 4:  PN_SCORES_N_BODY(4,  HD, UNR); return;                            \
    case 3:  PN_SCORES_N_BODY(3,  HD, UNR); return;                            \
    case 2:  PN_SCORES_N_BODY(2,  HD, UNR); return;                            \
    case 1:  PN_SCORES_N_BODY(1,  HD, UNR); return;                            \
    default: break;                                                            \
    }

/* h4 again for the other two head dims in the fleet. The literal trip count
 * is the whole effect at 128 and 256 and no pragma goes with it, which is the
 * opposite of the head_dim-64 case above, where `GCC unroll 8` is
 * load-bearing: dropping it there costs scores 6.66 -> 7.67 ms. At 64 the
 * pragma asks for a full unroll of an eight-iteration loop and gcc will not
 * choose one on its own; at 256 the loop is 32 iterations, gcc already picks
 * what the pragma would ask for, and adding it changes neither the text size
 * nor the time by anything measurable.
 *
 *   scores, one decode token, single threaded, medians of nine x 3 runs
 *   G=4 hd 256 (Spark, Qwen3.5)   12.64 -> 8.96 ms   -29.1%
 *   G=8 hd 256                     2.27 -> 1.21       -46.7%
 *   G=4 hd 128 (SmolLM3, Llama)    7.45 -> 5.07       -32.0%
 *   G=8 hd 128 (MiniCPM5)          4.81 -> 2.66       -44.7%
 *
 * Every group size gets a case because the widest one is the biggest winner,
 * so there is nothing to key on but head_dim. Cost: `pn_k_attn_scores_n`
 * 25,820 -> 35,264 bytes of text and the whole binary 341,097 -> 353,189
 * (+3.5%), which does not cost any other kernel its inlining - `nm -S` still
 * finds no `pn_k_attn_scores`, `pn_k_attn_accum` or `pn_k_gemm_i8`. The
 * +20%-at-G=8 and 123 KB this was recorded as costing did not reproduce; see
 * CLIMB.md h4b2. */
void pn_k_attn_scores_n(float *out, uint32_t os, const float *q, uint32_t qs,
                        uint32_t G, const uint16_t *k, uint32_t ks,
                        uint32_t n, uint32_t hd, float scale, float *rowmax) {
    if (hd == 64 && G >= 8 && G <= PN_K_MAXG) {
        scores_n_tiled(out, os, q, qs, G, k, ks, n, hd, scale, rowmax);
        return;
    }
    if (hd == 64)  { PN_SCORES_N_SW(64, PN_UNROLL8) }
#if PN_HD_LIT
    if (hd == 128) { PN_SCORES_N_SW(128, ) }
    if (hd == 256) { PN_SCORES_N_SW(256, ) }
#endif
    PN_SCORES_N_SW(hd, )
    scores_n_wide(out, os, q, qs, G, k, ks, n, hd, scale, rowmax);
}

/* Sixteen rows at head_dim 64: core/forward.c's encoder block as it was
 * composed before pn_k_attn_bidir below took it whole, and still is in a
 * PN_BIDIR=0 build, sixteen columns of one head over every patch of an
 * image. What T1b did for the
 * scores: a run of V rows is converted to fp32 once into a stack buffer and
 * both halves of the sixteen rows work from it, 8 rows x 8 lanes of output
 * in registers (16 accumulators, the 8 weight vectors, 2 of V), the weights
 * loaded four positions at a time and taken by lane in position order. Each
 * output element gets the same FMAs on the same operands in the same order
 * as the body above, so the bits are the same; kcheck compares them. One
 * A76, 3920 positions: 10.6 GMAC/s as two passes of the body, 11.7 from the
 * converted run (CLIMB.md v4). */
#define PN_ACC_CV 128   /* positions converted at a time: 32 KB of fp32 */

/* PN_ACC_CONV16=0 builds it out, which is the before column of v4. */
#ifndef PN_ACC_CONV16
#define PN_ACC_CONV16 1
#endif

static void accum_n_conv16(float *o, uint32_t os, const float *w, uint32_t ws,
                           const uint16_t *v, uint32_t vs, uint32_t n) {
    enum { HD = 64 };
    float vbuf[PN_ACC_CV * HD];
    for (uint32_t j0 = 0; j0 < n; j0 += PN_ACC_CV) {
        uint32_t j1 = j0 + PN_ACC_CV < n ? j0 + PN_ACC_CV : n;
        for (uint32_t j = j0; j < j1; j++)
            for (uint32_t i = 0; i < HD; i += 8) {
                float16x8_t hv = vld1q_f16((const __fp16 *)(v + (size_t)j * vs + i));
                vst1q_f32(vbuf + (j - j0) * HD + i, vcvt_f32_f16(vget_low_f16(hv)));
                vst1q_f32(vbuf + (j - j0) * HD + i + 4, vcvt_high_f32_f16(hv));
            }
        for (uint32_t g0 = 0; g0 < 16; g0 += 8) {
            const float *wg = w + (size_t)g0 * ws;
            float *og = o + (size_t)g0 * os;
            for (uint32_t d = 0; d < HD; d += 8) {
                float32x4_t a[8][2];
                for (int g = 0; g < 8; g++) {
                    a[g][0] = vld1q_f32(og + (size_t)g * os + d);
                    a[g][1] = vld1q_f32(og + (size_t)g * os + d + 4);
                }
                uint32_t j = j0;
                for (; j + 4 <= j1; j += 4) {
                    float32x4_t wv[8];
                    for (int g = 0; g < 8; g++) wv[g] = vld1q_f32(wg + (size_t)g * ws + j);
                    const float *vb = vbuf + (j - j0) * HD + d;
#define PN_AC_LANE(P)                                                          \
    do {                                                                       \
        float32x4_t lo = vld1q_f32(vb + (P) * HD), hi = vld1q_f32(vb + (P) * HD + 4); \
        for (int g = 0; g < 8; g++) {                                          \
            a[g][0] = vfmaq_laneq_f32(a[g][0], lo, wv[g], P);                  \
            a[g][1] = vfmaq_laneq_f32(a[g][1], hi, wv[g], P);                  \
        }                                                                      \
    } while (0)
                    PN_AC_LANE(0); PN_AC_LANE(1); PN_AC_LANE(2); PN_AC_LANE(3);
#undef PN_AC_LANE
                }
                for (; j < j1; j++) {
                    const float *vb = vbuf + (j - j0) * HD + d;
                    float32x4_t lo = vld1q_f32(vb), hi = vld1q_f32(vb + 4);
                    for (int g = 0; g < 8; g++) {
                        float wj = wg[(size_t)g * ws + j];
                        a[g][0] = vfmaq_n_f32(a[g][0], lo, wj);
                        a[g][1] = vfmaq_n_f32(a[g][1], hi, wj);
                    }
                }
                for (int g = 0; g < 8; g++) {
                    vst1q_f32(og + (size_t)g * os + d, a[g][0]);
                    vst1q_f32(og + (size_t)g * os + d + 4, a[g][1]);
                }
            }
        }
    }
}

void pn_k_attn_accum_n(float *o, uint32_t os, uint32_t G,
                       const float *w, uint32_t ws,
                       const uint16_t *v, uint32_t vs,
                       uint32_t n, uint32_t hd) {
    if (PN_ACC_CONV16 && G == 16 && hd == 64) {
        accum_n_conv16(o, os, w, ws, v, vs, n);
        return;
    }
    switch (G) {
    /* Sixteen rows of PN_ACC_DB lanes are 64 accumulators, which spill:
     * 4.98 GMAC/s on one A76 at head_dim 64 against 10.6 as two passes of
     * eight over the same run (core/forward.c's encoder block, CLIMB.md v3). */
    case 16:
        pn_k_attn_accum_n(o, os, 8, w, ws, v, vs, n, hd);
        pn_k_attn_accum_n(o + (size_t)8 * os, os, 8, w + (size_t)8 * ws, ws, v, vs, n, hd);
        return;
    case 8:  PN_ACCUM_N_BODY(8,  PN_ACC_DB); return;
    case 5:  PN_ACCUM_N_BODY(5,  PN_ACC_DB); return;
    case 4:  PN_ACCUM_N_BODY(4,  PN_ACC_DB); return;
    case 3:  PN_ACCUM_N_BODY(3,  PN_ACC_DB); return;
    case 2:  PN_ACCUM_N_BODY(2,  PN_ACC_DB); return;
    case 1:  PN_ACCUM_N_BODY(1,  PN_ACC_DB); return;
    default: accum_n_wide(o, os, G, w, ws, v, vs, n, hd);
    }
}

/* ------------------------------------- an image tower's attention block -- */

/*
 * pn_k_attn_bidir: sixteen query rows of one head against every patch of an
 * image, the whole softmax(scale q.k) v, at the two head widths the shipped
 * towers have: 64 (Qwen3.5, Gemma 4, SigLIP2 base) and 72 (SigLIP2 so400m,
 * in LFM2.5-VL-1.6B and 3B and in Qwen3.5-9B's tower). Composed from the
 * kernels above it ran 11-14 GMAC/s a core at 64 and 4-8 at 72, where no
 * fast case existed; here 17.8 GMAC/s a core for the scores and 16.2 for the
 * accumulate, against the A76's 19.2 FMA peak (tests/encattn, 936 x 16 x 72).
 *
 * Every phase keeps the sixteen rows in the four lanes of four vectors, so
 * nothing is folded, transposed or zeroed until the output:
 *
 *   1. S^T [n][16]: Q^T [hd][16] is packed once, and a tile of four
 *      positions x sixteen rows is sixteen accumulators, each lane one
 *      score's single fused chain over the dims in order (ref's order), K
 *      the by-element operand. Each row's max goes lane-wise.
 *   2. exp(s - max) down the columns in place, four vectors a position, the
 *      sums lane-wise in position order.
 *   3. O^T [hd][16] = sum_j P^T[j] x V[j]: four dims of sixteen rows are the
 *      sixteen accumulators, V the by-element operand, a block of positions
 *      at a time.
 *   4. O / sum, transposed back to rows: the 1/sum folds into the output
 *      rather than a pass over P.
 *
 * K and V arrive in fp32, core's twin of the encoder's fp16 cache: a block
 * is sixteen rows and a head is read by n/16 of them, and widening K and V
 * in the block cost a fifth of each loop (one FCVTL per sixteen FMLA, more
 * than isabench's 2 cycles for it predict) where widening them once per
 * layer is free. The loops are asm because gcc 12.2, given the scores tile
 * as intrinsics, hoists all sixteen Q^T loads of a step and spills the
 * accumulators (12.2 GMAC/s a core against the asm's 14.2 from fp16).
 * Measured on gcc 12.2 only.
 *
 * Its order is not the composition's (the scores' chain, the sums, the
 * fold), so a tower's output differs from the composed one in the last
 * bits; kcheck holds it to the block in double, and the image-conditioned
 * paired nll to the composition. backend/neon-dp/CLIMB.md, 2026-10-19,
 * a3-a8.
 */

/* S^T for four positions: per step of four dims, four 128-bit K loads, eight
 * LDP of Q^T and 64 FMLA by element, the first dim a FMUL; then the scale,
 * each row's running max (m0-m3) and the sixteen rows of each position
 * stored as they lie, position p at st + 16p. */
#define PN_BD_SCORES                                                           \
    __asm__ volatile(                                                          \
        "add %[k1], %[k0], %[ksb]\n\t"                                      \
        "add %[k2], %[k1], %[ksb]\n\t"                                      \
        "add %[k3], %[k2], %[ksb]\n\t"                                      \
        "ldr q16, [%[k0]], #16\n\t"                                          \
        "ldr q17, [%[k1]], #16\n\t"                                          \
        "ldr q18, [%[k2]], #16\n\t"                                          \
        "ldr q19, [%[k3]], #16\n\t"                                          \
        "ldp q20, q21, [%[qq]]\n\t"                                         \
        "ldp q22, q23, [%[qq], #32]\n\t"                                    \
        "ldp q24, q25, [%[qq], #64]\n\t"                                    \
        "ldp q26, q27, [%[qq], #96]\n\t"                                    \
        "fmul v0.4s, v20.4s, v16.s[0]\n\t"                                  \
        "fmul v1.4s, v21.4s, v16.s[0]\n\t"                                  \
        "fmul v2.4s, v22.4s, v16.s[0]\n\t"                                  \
        "fmul v3.4s, v23.4s, v16.s[0]\n\t"                                  \
        "fmul v4.4s, v20.4s, v17.s[0]\n\t"                                  \
        "fmul v5.4s, v21.4s, v17.s[0]\n\t"                                  \
        "fmul v6.4s, v22.4s, v17.s[0]\n\t"                                  \
        "fmul v7.4s, v23.4s, v17.s[0]\n\t"                                  \
        "fmul v8.4s, v20.4s, v18.s[0]\n\t"                                  \
        "fmul v9.4s, v21.4s, v18.s[0]\n\t"                                  \
        "fmul v10.4s, v22.4s, v18.s[0]\n\t"                                 \
        "fmul v11.4s, v23.4s, v18.s[0]\n\t"                                 \
        "fmul v12.4s, v20.4s, v19.s[0]\n\t"                                 \
        "fmul v13.4s, v21.4s, v19.s[0]\n\t"                                 \
        "fmul v14.4s, v22.4s, v19.s[0]\n\t"                                 \
        "fmul v15.4s, v23.4s, v19.s[0]\n\t"                                 \
        "ldp q20, q21, [%[qq], #128]\n\t"                                   \
        "ldp q22, q23, [%[qq], #160]\n\t"                                   \
        "fmla v0.4s, v24.4s, v16.s[1]\n\t"                                  \
        "fmla v1.4s, v25.4s, v16.s[1]\n\t"                                  \
        "fmla v2.4s, v26.4s, v16.s[1]\n\t"                                  \
        "fmla v3.4s, v27.4s, v16.s[1]\n\t"                                  \
        "fmla v4.4s, v24.4s, v17.s[1]\n\t"                                  \
        "fmla v5.4s, v25.4s, v17.s[1]\n\t"                                  \
        "fmla v6.4s, v26.4s, v17.s[1]\n\t"                                  \
        "fmla v7.4s, v27.4s, v17.s[1]\n\t"                                  \
        "fmla v8.4s, v24.4s, v18.s[1]\n\t"                                  \
        "fmla v9.4s, v25.4s, v18.s[1]\n\t"                                  \
        "fmla v10.4s, v26.4s, v18.s[1]\n\t"                                 \
        "fmla v11.4s, v27.4s, v18.s[1]\n\t"                                 \
        "fmla v12.4s, v24.4s, v19.s[1]\n\t"                                 \
        "fmla v13.4s, v25.4s, v19.s[1]\n\t"                                 \
        "fmla v14.4s, v26.4s, v19.s[1]\n\t"                                 \
        "fmla v15.4s, v27.4s, v19.s[1]\n\t"                                 \
        "ldp q24, q25, [%[qq], #192]\n\t"                                   \
        "ldp q26, q27, [%[qq], #224]\n\t"                                   \
        "fmla v0.4s, v20.4s, v16.s[2]\n\t"                                  \
        "fmla v1.4s, v21.4s, v16.s[2]\n\t"                                  \
        "fmla v2.4s, v22.4s, v16.s[2]\n\t"                                  \
        "fmla v3.4s, v23.4s, v16.s[2]\n\t"                                  \
        "fmla v4.4s, v20.4s, v17.s[2]\n\t"                                  \
        "fmla v5.4s, v21.4s, v17.s[2]\n\t"                                  \
        "fmla v6.4s, v22.4s, v17.s[2]\n\t"                                  \
        "fmla v7.4s, v23.4s, v17.s[2]\n\t"                                  \
        "fmla v8.4s, v20.4s, v18.s[2]\n\t"                                  \
        "fmla v9.4s, v21.4s, v18.s[2]\n\t"                                  \
        "fmla v10.4s, v22.4s, v18.s[2]\n\t"                                 \
        "fmla v11.4s, v23.4s, v18.s[2]\n\t"                                 \
        "fmla v12.4s, v20.4s, v19.s[2]\n\t"                                 \
        "fmla v13.4s, v21.4s, v19.s[2]\n\t"                                 \
        "fmla v14.4s, v22.4s, v19.s[2]\n\t"                                 \
        "fmla v15.4s, v23.4s, v19.s[2]\n\t"                                 \
        "fmla v0.4s, v24.4s, v16.s[3]\n\t"                                  \
        "fmla v1.4s, v25.4s, v16.s[3]\n\t"                                  \
        "fmla v2.4s, v26.4s, v16.s[3]\n\t"                                  \
        "fmla v3.4s, v27.4s, v16.s[3]\n\t"                                  \
        "fmla v4.4s, v24.4s, v17.s[3]\n\t"                                  \
        "fmla v5.4s, v25.4s, v17.s[3]\n\t"                                  \
        "fmla v6.4s, v26.4s, v17.s[3]\n\t"                                  \
        "fmla v7.4s, v27.4s, v17.s[3]\n\t"                                  \
        "fmla v8.4s, v24.4s, v18.s[3]\n\t"                                  \
        "fmla v9.4s, v25.4s, v18.s[3]\n\t"                                  \
        "fmla v10.4s, v26.4s, v18.s[3]\n\t"                                 \
        "fmla v11.4s, v27.4s, v18.s[3]\n\t"                                 \
        "fmla v12.4s, v24.4s, v19.s[3]\n\t"                                 \
        "fmla v13.4s, v25.4s, v19.s[3]\n\t"                                 \
        "fmla v14.4s, v26.4s, v19.s[3]\n\t"                                 \
        "fmla v15.4s, v27.4s, v19.s[3]\n\t"                                 \
        "add %[qq], %[qq], #256\n\t"                                        \
        "cbz %w[cnt], 2f\n\t"                                               \
        "1:\n\t"                                                            \
        "ldr q16, [%[k0]], #16\n\t"                                          \
        "ldr q17, [%[k1]], #16\n\t"                                          \
        "ldr q18, [%[k2]], #16\n\t"                                          \
        "ldr q19, [%[k3]], #16\n\t"                                          \
        "ldp q20, q21, [%[qq]]\n\t"                                         \
        "ldp q22, q23, [%[qq], #32]\n\t"                                    \
        "ldp q24, q25, [%[qq], #64]\n\t"                                    \
        "ldp q26, q27, [%[qq], #96]\n\t"                                    \
        "fmla v0.4s, v20.4s, v16.s[0]\n\t"                                  \
        "fmla v1.4s, v21.4s, v16.s[0]\n\t"                                  \
        "fmla v2.4s, v22.4s, v16.s[0]\n\t"                                  \
        "fmla v3.4s, v23.4s, v16.s[0]\n\t"                                  \
        "fmla v4.4s, v20.4s, v17.s[0]\n\t"                                  \
        "fmla v5.4s, v21.4s, v17.s[0]\n\t"                                  \
        "fmla v6.4s, v22.4s, v17.s[0]\n\t"                                  \
        "fmla v7.4s, v23.4s, v17.s[0]\n\t"                                  \
        "fmla v8.4s, v20.4s, v18.s[0]\n\t"                                  \
        "fmla v9.4s, v21.4s, v18.s[0]\n\t"                                  \
        "fmla v10.4s, v22.4s, v18.s[0]\n\t"                                 \
        "fmla v11.4s, v23.4s, v18.s[0]\n\t"                                 \
        "fmla v12.4s, v20.4s, v19.s[0]\n\t"                                 \
        "fmla v13.4s, v21.4s, v19.s[0]\n\t"                                 \
        "fmla v14.4s, v22.4s, v19.s[0]\n\t"                                 \
        "fmla v15.4s, v23.4s, v19.s[0]\n\t"                                 \
        "ldp q20, q21, [%[qq], #128]\n\t"                                   \
        "ldp q22, q23, [%[qq], #160]\n\t"                                   \
        "fmla v0.4s, v24.4s, v16.s[1]\n\t"                                  \
        "fmla v1.4s, v25.4s, v16.s[1]\n\t"                                  \
        "fmla v2.4s, v26.4s, v16.s[1]\n\t"                                  \
        "fmla v3.4s, v27.4s, v16.s[1]\n\t"                                  \
        "fmla v4.4s, v24.4s, v17.s[1]\n\t"                                  \
        "fmla v5.4s, v25.4s, v17.s[1]\n\t"                                  \
        "fmla v6.4s, v26.4s, v17.s[1]\n\t"                                  \
        "fmla v7.4s, v27.4s, v17.s[1]\n\t"                                  \
        "fmla v8.4s, v24.4s, v18.s[1]\n\t"                                  \
        "fmla v9.4s, v25.4s, v18.s[1]\n\t"                                  \
        "fmla v10.4s, v26.4s, v18.s[1]\n\t"                                 \
        "fmla v11.4s, v27.4s, v18.s[1]\n\t"                                 \
        "fmla v12.4s, v24.4s, v19.s[1]\n\t"                                 \
        "fmla v13.4s, v25.4s, v19.s[1]\n\t"                                 \
        "fmla v14.4s, v26.4s, v19.s[1]\n\t"                                 \
        "fmla v15.4s, v27.4s, v19.s[1]\n\t"                                 \
        "ldp q24, q25, [%[qq], #192]\n\t"                                   \
        "ldp q26, q27, [%[qq], #224]\n\t"                                   \
        "fmla v0.4s, v20.4s, v16.s[2]\n\t"                                  \
        "fmla v1.4s, v21.4s, v16.s[2]\n\t"                                  \
        "fmla v2.4s, v22.4s, v16.s[2]\n\t"                                  \
        "fmla v3.4s, v23.4s, v16.s[2]\n\t"                                  \
        "fmla v4.4s, v20.4s, v17.s[2]\n\t"                                  \
        "fmla v5.4s, v21.4s, v17.s[2]\n\t"                                  \
        "fmla v6.4s, v22.4s, v17.s[2]\n\t"                                  \
        "fmla v7.4s, v23.4s, v17.s[2]\n\t"                                  \
        "fmla v8.4s, v20.4s, v18.s[2]\n\t"                                  \
        "fmla v9.4s, v21.4s, v18.s[2]\n\t"                                  \
        "fmla v10.4s, v22.4s, v18.s[2]\n\t"                                 \
        "fmla v11.4s, v23.4s, v18.s[2]\n\t"                                 \
        "fmla v12.4s, v20.4s, v19.s[2]\n\t"                                 \
        "fmla v13.4s, v21.4s, v19.s[2]\n\t"                                 \
        "fmla v14.4s, v22.4s, v19.s[2]\n\t"                                 \
        "fmla v15.4s, v23.4s, v19.s[2]\n\t"                                 \
        "fmla v0.4s, v24.4s, v16.s[3]\n\t"                                  \
        "fmla v1.4s, v25.4s, v16.s[3]\n\t"                                  \
        "fmla v2.4s, v26.4s, v16.s[3]\n\t"                                  \
        "fmla v3.4s, v27.4s, v16.s[3]\n\t"                                  \
        "fmla v4.4s, v24.4s, v17.s[3]\n\t"                                  \
        "fmla v5.4s, v25.4s, v17.s[3]\n\t"                                  \
        "fmla v6.4s, v26.4s, v17.s[3]\n\t"                                  \
        "fmla v7.4s, v27.4s, v17.s[3]\n\t"                                  \
        "fmla v8.4s, v24.4s, v18.s[3]\n\t"                                  \
        "fmla v9.4s, v25.4s, v18.s[3]\n\t"                                  \
        "fmla v10.4s, v26.4s, v18.s[3]\n\t"                                 \
        "fmla v11.4s, v27.4s, v18.s[3]\n\t"                                 \
        "fmla v12.4s, v24.4s, v19.s[3]\n\t"                                 \
        "fmla v13.4s, v25.4s, v19.s[3]\n\t"                                 \
        "fmla v14.4s, v26.4s, v19.s[3]\n\t"                                 \
        "fmla v15.4s, v27.4s, v19.s[3]\n\t"                                 \
        "add %[qq], %[qq], #256\n\t"                                        \
        "subs %w[cnt], %w[cnt], #1\n\t"                                     \
        "b.ne 1b\n\t"                                                       \
        "2:\n\t"                                                            \
        "ld1r {v16.4s}, [%[sc]]\n\t"                                        \
        "fmul v0.4s, v0.4s, v16.4s\n\t"                                     \
        "fmax %[m0].4s, %[m0].4s, v0.4s\n\t"                                \
        "fmul v1.4s, v1.4s, v16.4s\n\t"                                     \
        "fmax %[m1].4s, %[m1].4s, v1.4s\n\t"                                \
        "fmul v2.4s, v2.4s, v16.4s\n\t"                                     \
        "fmax %[m2].4s, %[m2].4s, v2.4s\n\t"                                \
        "fmul v3.4s, v3.4s, v16.4s\n\t"                                     \
        "fmax %[m3].4s, %[m3].4s, v3.4s\n\t"                                \
        "stp q0, q1, [%[st], #0]\n\t"                                       \
        "stp q2, q3, [%[st], #32]\n\t"                                      \
        "fmul v4.4s, v4.4s, v16.4s\n\t"                                     \
        "fmax %[m0].4s, %[m0].4s, v4.4s\n\t"                                \
        "fmul v5.4s, v5.4s, v16.4s\n\t"                                     \
        "fmax %[m1].4s, %[m1].4s, v5.4s\n\t"                                \
        "fmul v6.4s, v6.4s, v16.4s\n\t"                                     \
        "fmax %[m2].4s, %[m2].4s, v6.4s\n\t"                                \
        "fmul v7.4s, v7.4s, v16.4s\n\t"                                     \
        "fmax %[m3].4s, %[m3].4s, v7.4s\n\t"                                \
        "stp q4, q5, [%[st], #64]\n\t"                                      \
        "stp q6, q7, [%[st], #96]\n\t"                                      \
        "fmul v8.4s, v8.4s, v16.4s\n\t"                                     \
        "fmax %[m0].4s, %[m0].4s, v8.4s\n\t"                                \
        "fmul v9.4s, v9.4s, v16.4s\n\t"                                     \
        "fmax %[m1].4s, %[m1].4s, v9.4s\n\t"                                \
        "fmul v10.4s, v10.4s, v16.4s\n\t"                                   \
        "fmax %[m2].4s, %[m2].4s, v10.4s\n\t"                               \
        "fmul v11.4s, v11.4s, v16.4s\n\t"                                   \
        "fmax %[m3].4s, %[m3].4s, v11.4s\n\t"                               \
        "stp q8, q9, [%[st], #128]\n\t"                                     \
        "stp q10, q11, [%[st], #160]\n\t"                                   \
        "fmul v12.4s, v12.4s, v16.4s\n\t"                                   \
        "fmax %[m0].4s, %[m0].4s, v12.4s\n\t"                               \
        "fmul v13.4s, v13.4s, v16.4s\n\t"                                   \
        "fmax %[m1].4s, %[m1].4s, v13.4s\n\t"                               \
        "fmul v14.4s, v14.4s, v16.4s\n\t"                                   \
        "fmax %[m2].4s, %[m2].4s, v14.4s\n\t"                               \
        "fmul v15.4s, v15.4s, v16.4s\n\t"                                   \
        "fmax %[m3].4s, %[m3].4s, v15.4s\n\t"                               \
        "stp q12, q13, [%[st], #192]\n\t"                                   \
        "stp q14, q15, [%[st], #224]\n\t"                                   \
        : [k0] "+r"(kp), [k1] "=&r"(t1), [k2] "=&r"(t2), [k3] "=&r"(t3),       \
          [qq] "+r"(qq), [cnt] "+r"(cnt),                                      \
          [m0] "+w"(mx[0]), [m1] "+w"(mx[1]), [m2] "+w"(mx[2]), [m3] "+w"(mx[3]) \
        : [ksb] "r"(ksb), [st] "r"(st + (size_t)j * 16), [sc] "r"(&scale)     \
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",   \
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",       \
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "memory", "cc")

/* O^T += P^T x V for four dims of sixteen rows over a run of positions:
 * the accumulators v0-v15 are dims d..d+3 (v4e..v4e+3 is dim d+e, rows in
 * the lanes) held across the run, each position's P^T row is four vectors
 * and its V one; two positions a step, one more for an odd run. Each output
 * element's FMAs go in position order. */
#define PN_BD_ACCUM                                                            \
    __asm__ volatile(                                                          \
        "ldp q0, q1, [%[ot], #0]\n\t"                                       \
        "ldp q2, q3, [%[ot], #32]\n\t"                                      \
        "ldp q4, q5, [%[ot], #64]\n\t"                                      \
        "ldp q6, q7, [%[ot], #96]\n\t"                                      \
        "ldp q8, q9, [%[ot], #128]\n\t"                                     \
        "ldp q10, q11, [%[ot], #160]\n\t"                                   \
        "ldp q12, q13, [%[ot], #192]\n\t"                                   \
        "ldp q14, q15, [%[ot], #224]\n\t"                                   \
        "cbz %w[c2], 2f\n\t"                                                \
        "1:\n\t"                                                            \
        "ldp q16, q17, [%[pt]]\n\t"                                         \
        "ldp q18, q19, [%[pt], #32]\n\t"                                    \
        "ldr q20, [%[vp]]\n\t"                                              \
        "add %[vp], %[vp], %[vsb]\n\t"                                      \
        "ldp q21, q22, [%[pt], #64]\n\t"                                    \
        "ldp q23, q24, [%[pt], #96]\n\t"                                    \
        "ldr q25, [%[vp]]\n\t"                                              \
        "add %[vp], %[vp], %[vsb]\n\t"                                      \
        "add %[pt], %[pt], #128\n\t"                                        \
        "fmla v0.4s, v16.4s, v20.s[0]\n\t"                                  \
        "fmla v1.4s, v17.4s, v20.s[0]\n\t"                                  \
        "fmla v2.4s, v18.4s, v20.s[0]\n\t"                                  \
        "fmla v3.4s, v19.4s, v20.s[0]\n\t"                                  \
        "fmla v4.4s, v16.4s, v20.s[1]\n\t"                                  \
        "fmla v5.4s, v17.4s, v20.s[1]\n\t"                                  \
        "fmla v6.4s, v18.4s, v20.s[1]\n\t"                                  \
        "fmla v7.4s, v19.4s, v20.s[1]\n\t"                                  \
        "fmla v8.4s, v16.4s, v20.s[2]\n\t"                                  \
        "fmla v9.4s, v17.4s, v20.s[2]\n\t"                                  \
        "fmla v10.4s, v18.4s, v20.s[2]\n\t"                                 \
        "fmla v11.4s, v19.4s, v20.s[2]\n\t"                                 \
        "fmla v12.4s, v16.4s, v20.s[3]\n\t"                                 \
        "fmla v13.4s, v17.4s, v20.s[3]\n\t"                                 \
        "fmla v14.4s, v18.4s, v20.s[3]\n\t"                                 \
        "fmla v15.4s, v19.4s, v20.s[3]\n\t"                                 \
        "fmla v0.4s, v21.4s, v25.s[0]\n\t"                                  \
        "fmla v1.4s, v22.4s, v25.s[0]\n\t"                                  \
        "fmla v2.4s, v23.4s, v25.s[0]\n\t"                                  \
        "fmla v3.4s, v24.4s, v25.s[0]\n\t"                                  \
        "fmla v4.4s, v21.4s, v25.s[1]\n\t"                                  \
        "fmla v5.4s, v22.4s, v25.s[1]\n\t"                                  \
        "fmla v6.4s, v23.4s, v25.s[1]\n\t"                                  \
        "fmla v7.4s, v24.4s, v25.s[1]\n\t"                                  \
        "fmla v8.4s, v21.4s, v25.s[2]\n\t"                                  \
        "fmla v9.4s, v22.4s, v25.s[2]\n\t"                                  \
        "fmla v10.4s, v23.4s, v25.s[2]\n\t"                                 \
        "fmla v11.4s, v24.4s, v25.s[2]\n\t"                                 \
        "fmla v12.4s, v21.4s, v25.s[3]\n\t"                                 \
        "fmla v13.4s, v22.4s, v25.s[3]\n\t"                                 \
        "fmla v14.4s, v23.4s, v25.s[3]\n\t"                                 \
        "fmla v15.4s, v24.4s, v25.s[3]\n\t"                                 \
        "subs %w[c2], %w[c2], #1\n\t"                                       \
        "b.ne 1b\n\t"                                                       \
        "2:\n\t"                                                            \
        "cbz %w[c1], 3f\n\t"                                                \
        "ldp q16, q17, [%[pt]]\n\t"                                         \
        "ldp q18, q19, [%[pt], #32]\n\t"                                    \
        "ldr q20, [%[vp]]\n\t"                                              \
        "fmla v0.4s, v16.4s, v20.s[0]\n\t"                                  \
        "fmla v1.4s, v17.4s, v20.s[0]\n\t"                                  \
        "fmla v2.4s, v18.4s, v20.s[0]\n\t"                                  \
        "fmla v3.4s, v19.4s, v20.s[0]\n\t"                                  \
        "fmla v4.4s, v16.4s, v20.s[1]\n\t"                                  \
        "fmla v5.4s, v17.4s, v20.s[1]\n\t"                                  \
        "fmla v6.4s, v18.4s, v20.s[1]\n\t"                                  \
        "fmla v7.4s, v19.4s, v20.s[1]\n\t"                                  \
        "fmla v8.4s, v16.4s, v20.s[2]\n\t"                                  \
        "fmla v9.4s, v17.4s, v20.s[2]\n\t"                                  \
        "fmla v10.4s, v18.4s, v20.s[2]\n\t"                                 \
        "fmla v11.4s, v19.4s, v20.s[2]\n\t"                                 \
        "fmla v12.4s, v16.4s, v20.s[3]\n\t"                                 \
        "fmla v13.4s, v17.4s, v20.s[3]\n\t"                                 \
        "fmla v14.4s, v18.4s, v20.s[3]\n\t"                                 \
        "fmla v15.4s, v19.4s, v20.s[3]\n\t"                                 \
        "3:\n\t"                                                            \
        "stp q0, q1, [%[ot], #0]\n\t"                                       \
        "stp q2, q3, [%[ot], #32]\n\t"                                      \
        "stp q4, q5, [%[ot], #64]\n\t"                                      \
        "stp q6, q7, [%[ot], #96]\n\t"                                      \
        "stp q8, q9, [%[ot], #128]\n\t"                                     \
        "stp q10, q11, [%[ot], #160]\n\t"                                   \
        "stp q12, q13, [%[ot], #192]\n\t"                                   \
        "stp q14, q15, [%[ot], #224]\n\t"                                   \
        : [pt] "+r"(pt), [vp] "+r"(vp), [c2] "+r"(c2)                          \
        : [ot] "r"(ot), [vsb] "r"(vsb), [c1] "r"(c1)                           \
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",   \
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",       \
          "v20", "v21", "v22", "v23", "v24", "v25", "memory", "cc")

#ifndef PN_BIDIR
#define PN_BIDIR 1
#endif

/* positions of P^T and V an accumulate pass holds in L1: 8 KB and 36 KB */
#define PN_BD_PB 128

static inline __attribute__((always_inline))
void attn_bidir16(float *o, uint32_t os, const float *q, uint32_t qs, uint32_t R,
                  const float *k, const float *v, uint32_t kvs,
                  uint32_t n, const uint32_t HD, float scale, float *st) {
    float qt[72 * 16], ot[72 * 16];
    for (uint32_t i = 0; i < HD; i++)
        for (uint32_t r = 0; r < 16; r++) qt[i * 16 + r] = r < R ? q[(size_t)r * qs + i] : 0.0f;

    /* 1. S^T [n][16], and each row's maximum lane-wise */
    float32x4_t mx[4];
    for (int c = 0; c < 4; c++) mx[c] = vdupq_n_f32(-INFINITY);
    const size_t ksb = (size_t)kvs * 4;
    uint32_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const float *kp = k + (size_t)j * kvs, *t1, *t2, *t3;
        const float *qq = qt;
        uint32_t cnt = HD / 4 - 1;
        PN_BD_SCORES;
    }
    for (; j < n; j++) {     /* the last n % 4 positions, the same chain */
        const float *k0 = k + (size_t)j * kvs;
        float32x4_t a[4];
        for (int c = 0; c < 4; c++) a[c] = vmulq_n_f32(vld1q_f32(qt + 4 * c), k0[0]);
        for (uint32_t i = 1; i < HD; i++) {
            float kk = k0[i];
            for (int c = 0; c < 4; c++) a[c] = vfmaq_n_f32(a[c], vld1q_f32(qt + i * 16 + 4 * c), kk);
        }
        for (int c = 0; c < 4; c++) {
            a[c] = vmulq_n_f32(a[c], scale);
            mx[c] = vmaxq_f32(mx[c], a[c]);
            vst1q_f32(st + (size_t)j * 16 + 4 * c, a[c]);
        }
    }

    /* 2. exp(s - max) down every column, in place, the sums lane-wise in
     * position order; the 1/sum waits for the output */
    float32x4_t sum[4];
    for (int c = 0; c < 4; c++) sum[c] = vdupq_n_f32(0);
    for (j = 0; j < n; j++) {
        float *sj = st + (size_t)j * 16;
        float32x4_t e0 = pn_k_exp4(vsubq_f32(vld1q_f32(sj),      mx[0]));
        float32x4_t e1 = pn_k_exp4(vsubq_f32(vld1q_f32(sj + 4),  mx[1]));
        float32x4_t e2 = pn_k_exp4(vsubq_f32(vld1q_f32(sj + 8),  mx[2]));
        float32x4_t e3 = pn_k_exp4(vsubq_f32(vld1q_f32(sj + 12), mx[3]));
        vst1q_f32(sj, e0); vst1q_f32(sj + 4, e1); vst1q_f32(sj + 8, e2); vst1q_f32(sj + 12, e3);
        sum[0] = vaddq_f32(sum[0], e0); sum[1] = vaddq_f32(sum[1], e1);
        sum[2] = vaddq_f32(sum[2], e2); sum[3] = vaddq_f32(sum[3], e3);
    }

    /* 3. O^T [HD][16] = sum_j P^T[j] V[j], a block of positions at a time */
    memset(ot, 0, (size_t)HD * 16 * sizeof(float));
    const size_t vsb = (size_t)kvs * 4;
    for (uint32_t j0 = 0; j0 < n; j0 += PN_BD_PB) {
        uint32_t m = n - j0 < PN_BD_PB ? n - j0 : PN_BD_PB;
        for (uint32_t d = 0; d < HD; d += 4) {
            const float *pt = st + (size_t)j0 * 16;
            const float *vp = v + (size_t)j0 * kvs + d;
            float *ot_d = ot + (size_t)d * 16;
            uint32_t c2 = m / 2, c1 = m % 2;
            { float *ot = ot_d; PN_BD_ACCUM; }
        }
    }

    /* 4. o = O / sum, transposed back to rows */
    float32x4_t inv[4];
    for (int c = 0; c < 4; c++) inv[c] = vdivq_f32(vdupq_n_f32(1.0f), sum[c]);
    for (uint32_t d = 0; d < HD; d += 4)
        for (uint32_t c = 0; c < 4; c++) {
            const float *t = ot + (size_t)d * 16 + 4 * c;
            float32x4_t a0 = vmulq_f32(vld1q_f32(t), inv[c]), a1 = vmulq_f32(vld1q_f32(t + 16), inv[c]);
            float32x4_t a2 = vmulq_f32(vld1q_f32(t + 32), inv[c]), a3 = vmulq_f32(vld1q_f32(t + 48), inv[c]);
            float32x4x2_t t01 = vtrnq_f32(a0, a1), t23 = vtrnq_f32(a2, a3);
            float32x4_t r[4] = {
                vcombine_f32(vget_low_f32(t01.val[0]),  vget_low_f32(t23.val[0])),
                vcombine_f32(vget_low_f32(t01.val[1]),  vget_low_f32(t23.val[1])),
                vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])),
                vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])) };
            for (uint32_t l = 0; l < 4; l++)
                if (4 * c + l < R) vst1q_f32(o + (size_t)(4 * c + l) * os + d, r[l]);
        }
}

int pn_k_attn_bidir_hd(uint32_t hd) { return PN_BIDIR && (hd == 64 || hd == 72); }

void pn_k_attn_bidir(float *o, uint32_t os, const float *q, uint32_t qs, uint32_t R,
                     const float *k, const float *v, uint32_t kvs,
                     uint32_t n, uint32_t hd, float scale, float *sc) {
    if (hd == 64) attn_bidir16(o, os, q, qs, R, k, v, kvs, n, 64, scale, sc);
    else          attn_bidir16(o, os, q, qs, R, k, v, kvs, n, 72, scale, sc);
}

/* ------------------------------------------------------------- softmax ---- */

/* exp() comes from pn_k_exp4 at the top of the file; the row it is handed
 * is x - rowmax, so every argument is already <= 0 and the reduction is
 * the one that function is built for. The sum is folded in float rather
 * than double. Four exponentials a step, because each is a chain of a dozen
 * dependent operations and two in flight left the A76 waiting on it: 2.07
 * -> 1.77 ns an element on a Gemma 4 tower's rows (tests/encattn). The sum
 * takes the four as two steps of two would, so the bits are the same.
 * CLIMB.md, 2026-10-17, e2. The last n % 8 take core/libm.h's pn_expf, not
 * the C library's expf, which macOS computes differently from glibc; there
 * are too few of them to cost anything measurable (CLIMB.md, 2026-10-27). */
void pn_k_softmax_row(float *x, uint32_t n, float mx) {
    float32x4_t vmx = vdupq_n_f32(mx), acc = vdupq_n_f32(0);
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t a = pn_k_exp4(vsubq_f32(vld1q_f32(x + i),      vmx));
        float32x4_t b = pn_k_exp4(vsubq_f32(vld1q_f32(x + i + 4),  vmx));
        float32x4_t c = pn_k_exp4(vsubq_f32(vld1q_f32(x + i + 8),  vmx));
        float32x4_t d = pn_k_exp4(vsubq_f32(vld1q_f32(x + i + 12), vmx));
        vst1q_f32(x + i,      a);
        vst1q_f32(x + i + 4,  b);
        vst1q_f32(x + i + 8,  c);
        vst1q_f32(x + i + 12, d);
        acc = vaddq_f32(acc, vaddq_f32(a, b));
        acc = vaddq_f32(acc, vaddq_f32(c, d));
    }
    for (; i + 8 <= n; i += 8) {
        float32x4_t a = pn_k_exp4(vsubq_f32(vld1q_f32(x + i),     vmx));
        float32x4_t b = pn_k_exp4(vsubq_f32(vld1q_f32(x + i + 4), vmx));
        vst1q_f32(x + i,     a);
        vst1q_f32(x + i + 4, b);
        acc = vaddq_f32(acc, vaddq_f32(a, b));
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; i++) { x[i] = pn_expf(x[i] - mx); sum += x[i]; }
    float32x4_t vinv = vdupq_n_f32(1.0f / sum);
    for (i = 0; i + 4 <= n; i += 4)
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    for (; i < n; i++) x[i] *= vgetq_lane_f32(vinv, 0);
}

/* -------------------------------------------------- the head's sketch --- */

/* The decode gemv's two readers. On a Pi 5 the pass moves Qwen3.5-0.8B's
 * 73.4 MB sketch in 6.5 ms at two readers, 7.3 at three and 8.2 at four
 * (CLIMB.md, 2026-10-01): the A76 keeps up with its half of the bus. */
int pn_k_sketch_threads(int readers, int n_pool) { return readers < n_pool ? readers : n_pool; }

/* Two: the one-token probe. On a Pi 5 one row in two stages costs 0.09-0.19
 * of a decode step and the batched exact head over two rows 0.24-0.36, so a
 * probe pays at most what the batched head would, and a missed one (half of
 * them) pays half. At four rows draftsim prices the line within 0.01x of two
 * on all four files measured, and there the batched head is the q6_k panel
 * where a row is the decode dot: Llama-3.2-1B's greedy answers changed on 4
 * of 8 draftwork prompts against the batched head's, a rounding difference
 * the `PN_HEAD=exact` identity test refuses. At two both are the decode dot
 * (backend/neon-dp/CLIMB.md, 2026-10-02, drafting against the two-stage
 * head). */
uint32_t pn_k_verify_by_row(void) { return 2; }


/* The first pass of the two-stage head (kernels.h has the layout, core/head.c
 * the reason): a 2-bit dot over every column and an int8 one over 32. One
 * 16-byte load is 64 weights in four runs of sixteen; a shift and a mask
 * bring each run's codes down to 0..3, and each run is one SDOT against the
 * activation in its natural order, into an accumulator of its own so that no
 * SDOT waits on the one before it.
 *
 * On a Pi 5 this pass is bound by the memory system and not by these ten
 * vector ops per 64 weights: two readers move Qwen3.5-0.8B's 73.4 MB sketch
 * in 6.5 ms, 11.3 GB/s where tests/membw reads 13.1, one reader takes 9.4-10.7
 * and three and four take 7.3 and 8.2. Masking the two middle runs in place
 * and shifting their accumulators once per row instead (eight ops) took a
 * lone reader from 10.7 to 9.4 ms and two readers nowhere, 6.61 against 6.47,
 * so the plain form stayed (CLIMB.md, 2026-10-01). */
void pn_k_sketch(float *out, uint32_t r0, uint32_t r1, const void *sk,
                 uint32_t cols, const int8_t *a, const int8_t *a8,
                 float k2, float k8) {
    const size_t rb = pn_sk_row_bytes(cols);
    const uint32_t ng = cols / PN_SK_GROUP;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t a80 = vld1q_s8(a8), a81 = vld1q_s8(a8 + 16);
    int32x4_t sv = vdupq_n_s32(0);
    for (uint32_t k = 0; k < cols; k += 16)
        sv = vpadalq_s16(sv, vpaddlq_s8(vld1q_s8(a + k)));
    const int32_t asum3 = 3 * vaddvq_s32(sv);
    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t *q  = (const uint8_t *)sk + (size_t)r * rb;
        const int8_t  *w8 = (const int8_t *)q + cols / 4;
        float sc[2];
        memcpy(sc, w8 + PN_SK_WIDE, sizeof sc);
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
        for (uint32_t g = 0; g < ng; g++) {
            const uint8x16_t v = vld1q_u8(q + 16 * g);
            const int8_t *ag = a + PN_SK_GROUP * g;
            s0 = vdotq_s32(s0, vreinterpretq_s8_u8(vandq_u8(v, m3)), vld1q_s8(ag));
            s1 = vdotq_s32(s1, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v, 2), m3)),
                           vld1q_s8(ag + 16));
            s2 = vdotq_s32(s2, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v, 4), m3)),
                           vld1q_s8(ag + 32));
            s3 = vdotq_s32(s3, vreinterpretq_s8_u8(vshrq_n_u8(v, 6)), vld1q_s8(ag + 48));
        }
        int32x4_t w = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w8), a80),
                                vld1q_s8(w8 + 16), a81);
        int32_t i2 = vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
        out[r] = k2 * sc[0] * (float)(2 * i2 - asum3)
               + k8 * sc[1] * (float)vaddvq_s32(w);
    }
}

/* ---------------------------------------------------------------- KDA --- */

#include "../kda.h"

/* The KDA recurrence over a chunk, sliced by columns as delta_slice is: a
 * column of the state meets only the same column of u, kv and out, so each
 * slice of 4*nvec columns can walk the whole chunk with its 128 rows in L1
 * and one pass a token, token t's update and token t+1's decay together.
 * The one change from delta_slice is the decay, one per row (key lane)
 * rather than one per head. Every element sees ref's operations in ref's
 * order (backend/kda.h), so the bits are kda.h's: tests/kcheck holds the
 * chunk to ref and to one token at a time. T == 1 keeps kda.h's ascending
 * passes, for delta's reason (D1, D2). */
static inline __attribute__((always_inline))
void kda_slice(float *S, uint32_t dk, uint32_t dv, uint32_t T, int nvec,
               const float *q, const float *k, uint32_t qks,
               const float *v, uint32_t vs, const float *decay, uint32_t ds,
               const float *beta, float qscale, float *out, uint32_t os) {
    float32x4_t kv[PN_DSL], o[PN_DSL];
    for (int j = 0; j < nvec; j++) kv[j] = vdupq_n_f32(0);
    for (uint32_t i = 0; i < dk; i++) {             /* token 0, first pass */
        float *row = S + (size_t)i * dv;
        const float32x4_t vk = vdupq_n_f32(k[i]), vd = vdupq_n_f32(decay[i]);
        for (int j = 0; j < nvec; j++) {
            float32x4_t r = vmulq_f32(vld1q_f32(row + 4 * j), vd);
            vst1q_f32(row + 4 * j, r);
            kv[j] = vfmaq_f32(kv[j], vk, r);
        }
    }
    for (uint32_t t = 0; t < T; t++) {
        const float *qt = q + (size_t)t * qks, *kt = k + (size_t)t * qks;
        const float32x4_t vb = vdupq_n_f32(beta[t]);
        for (int j = 0; j < nvec; j++) {
            kv[j] = vmulq_f32(vsubq_f32(vld1q_f32(v + (size_t)t * vs + 4 * j), kv[j]), vb);
            o[j] = vdupq_n_f32(0);
        }
        if (t + 1 < T) {
            const float *kn = kt + qks, *dn = decay + (size_t)(t + 1) * ds;
            float32x4_t kn_acc[PN_DSL];
            for (int j = 0; j < nvec; j++) kn_acc[j] = vdupq_n_f32(0);
            for (uint32_t i = 0; i < dk; i++) {
                float *row = S + (size_t)i * dv;
                const float32x4_t vk = vdupq_n_f32(kt[i]);
                const float32x4_t vq = vdupq_n_f32(qt[i] * qscale);
                const float32x4_t vkn = vdupq_n_f32(kn[i]), vdn = vdupq_n_f32(dn[i]);
                for (int j = 0; j < nvec; j++) {
                    float32x4_t r = vfmaq_f32(vld1q_f32(row + 4 * j), vk, kv[j]);
                    o[j] = vfmaq_f32(o[j], vq, r);
                    r = vmulq_f32(r, vdn);
                    vst1q_f32(row + 4 * j, r);
                    kn_acc[j] = vfmaq_f32(kn_acc[j], vkn, r);
                }
            }
            for (int j = 0; j < nvec; j++) kv[j] = kn_acc[j];
        } else {
            for (uint32_t i = 0; i < dk; i++) {
                float *row = S + (size_t)i * dv;
                const float32x4_t vk = vdupq_n_f32(kt[i]);
                const float32x4_t vq = vdupq_n_f32(qt[i] * qscale);
                for (int j = 0; j < nvec; j++) {
                    float32x4_t r = vfmaq_f32(vld1q_f32(row + 4 * j), vk, kv[j]);
                    vst1q_f32(row + 4 * j, r);
                    o[j] = vfmaq_f32(o[j], vq, r);
                }
            }
        }
        for (int j = 0; j < nvec; j++) vst1q_f32(out + (size_t)t * os + 4 * j, o[j]);
    }
}

void pn_k_kda_chunk(float *S, uint32_t dk, uint32_t dv, uint32_t T,
                    const float *q, const float *k, uint32_t qk_stride,
                    const float *v, uint32_t v_stride,
                    const float *decay, uint32_t decay_stride,
                    const float *beta, float qscale,
                    float *out, uint32_t out_stride, float *scratch) {
    if (T == 1 || dv % 4) {
        pn_kda_chunk_c(S, dk, dv, T, q, k, qk_stride, v, v_stride, decay, decay_stride,
                       beta, qscale, out, out_stride, scratch);
        return;
    }
    uint32_t d = 0;
    for (; d + 4 * PN_DSL <= dv; d += 4 * PN_DSL)
        kda_slice(S + d, dk, dv, T, PN_DSL, q, k, qk_stride, v + d, v_stride,
                  decay, decay_stride, beta, qscale, out + d, out_stride);
    for (; d < dv; d += 4)
        kda_slice(S + d, dk, dv, T, 1, q, k, qk_stride, v + d, v_stride,
                  decay, decay_stride, beta, qscale, out + d, out_stride);
}
