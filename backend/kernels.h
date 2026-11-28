/* The backend seam: every function that touches weight bytes or the fp16
 * KV cache. Exactly one backend/<name>/ is linked in.
 *
 * backend/ref/ implements all of these in plain C and is the definition of
 * correct. The int8 paths are integer arithmetic: every backend must produce
 * the same per-block integer sums, and add them up the way ref's pn_k_gemm_i8
 * does - one accumulator a row, blocks ascending, the block's fused
 * multiply-adds as ref spells them - so that the float out is ref's to the
 * bit, on every path: decode, a verify chunk, a prefill panel, a row the
 * split left over, a row the head asked for alone. tests/kcheck.c holds them
 * to that (two backends are still exempt while their decode is reworked:
 * exact_exempt there). Without it a position computed in a prefill chunk and the same
 * position re-run as a decode step differ in the last bits, and a greedy
 * request can answer differently cold and warm.
 *
 * The heavy op is pn_k_gemm_i8: the caller has already quantised the
 * activations to int8 (one block scale per 32 values), split the weight rows
 * across threads, and handed each thread its own scratch. What the backend
 * does inside, panels, interleaves, prefetch, is its own business, which is
 * what lets a backend be one optimised file without leaking into core/.
 */
#ifndef PN_KERNELS_H
#define PN_KERNELS_H

#include <stdint.h>
#include <stddef.h>

/* int8 activations for T columns of a matmul, one row per column */
typedef struct {
    const int8_t *q;        /* [T][q_stride]  int8 values                    */
    const float  *d;        /* [T][b_stride]  per-block scale                */
    const float  *s;        /* [T][b_stride]  per-block sum of dequantised x */
    uint32_t q_stride, b_stride;
    uint32_t T;
} pn_act8;

/* Whether the gemm wants each activation block stored as [even lanes][odd
 * lanes] rather than in order. A packed q4_1 byte holds weights 2k and 2k+1,
 * so a decode kernel that masks nibbles straight into the dot product wants
 * the activations in that order too. The caller quantises once per matmul
 * and asks. */
int  pn_k_act_deinterleave(uint32_t type, uint32_t T);

/* Symmetric int8 quantisation of one row, per 32-value block:
 * q = round(x / d), d = max|x| / 127, sum = d * sum(q). n is a multiple of 32.
 * Where max|x| / 127 is not a normal float the block is zeros: every q 0,
 * and d and sum 0 below FLT_MIN, NaN where the block holds a NaN or an
 * infinity, so that every product with it is NaN and shows. Every backend
 * writes these bits; kcheck holds them to backend/ref's. */
void pn_k_quantize_row_i8(const float *x, int8_t *q, float *d, float *sum,
                          uint32_t n, int deinterleave);

/* Per-thread scratch the gemm may use, sized for the widest row. */
size_t pn_k_scratch_bytes(uint32_t widest_cols);

/* out[t][r] for r in [r0, r1) and every column t: quantised weight rows
 * against int8 activations. w points at row 0; type is PN_Q8_0 or PN_Q4_1. */
void pn_k_gemm_i8(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                  const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                  const pn_act8 *a, void *scratch);

/* The same product in the backend's prefill-panel order at every T, T = 1
 * included, from the same activations pn_k_gemm_i8 takes (quantised as
 * pn_k_act_deinterleave says for this T). A column's answer must not depend
 * on T or on the rows around it in the call, so a prompt position computes
 * to the same bits in a cold prefill chunk and re-forwarded alone on a warm
 * request (core/forward.c, pn_ctx.panel_order). A backend whose
 * pn_k_gemm_i8 is in ref's order on every path already is that, and defines
 * this as a call to it; tests/kcheck holds every backend to T-independence
 * here, exemptions or not. */
void pn_k_gemm_i8_panel(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                        const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                        const pn_act8 *a, void *scratch);

/* out[rows[i]] for i < n, against one activation column (a->T == 1): the
 * value pn_k_gemm_i8 writes for that row, bit for bit, for rows that are not
 * a run. The two-stage head (core/head.c) is the caller, with the few
 * thousand rows of the vocabulary it scored best. A row's dot is one serial
 * chain of fused multiply-adds, so a backend wants several rows in flight to
 * hide its latency, and as single-row gemm calls these would have none. */
void pn_k_gemv_rows(float *out, const int32_t *rows, uint32_t n,
                    const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                    const pn_act8 *a, void *scratch);

/* The instruction the int8 gemm multiplies with, for the bench banner and
 * tests/kcheck. A backend whose CPUs differ in it (avx2: VPMADDUBSW, or
 * VPDPBUSD where the CPU has VNNI) chooses at startup from what the CPU
 * says; every other backend has one and names it. i < 0 names the one in
 * use. i >= 0 switches to the i-th this CPU can run, 0 being the one every
 * CPU the backend builds for has, and names it, or returns NULL and changes
 * nothing past the last. Switching is for tests: not while a matmul runs. */
const char *pn_k_dot(int i);

/* Same, in fp32: f32 rows, or any row dequantised through wrow. This is the
 * path for the few f32 matrices and for PN_NO_I8=1. */
void pn_k_gemm_f32(float *out, uint32_t out_stride, uint32_t r0, uint32_t r1,
                   const void *w, size_t row_bytes, uint32_t type, uint32_t cols,
                   const float *x, uint32_t x_stride, uint32_t T, float *wrow);

/* ------------------------------------------------ the head's sketch ---
 *
 * A decode token reads the whole output head to produce a vocabulary of
 * logits of which the sampler uses a few dozen. core/head.c therefore keeps a
 * coarse copy of the head in RAM, built at load from the file's own rows,
 * scores every row from that, and runs the exact dot only on the rows that
 * scored best. This is the scoring pass, and the layout it reads.
 *
 * A sketch row is cols/4 bytes of 2-bit codes, then PN_SK_WIDE int8 values,
 * then two fp32 scales, in the order the kernel reads them so that a row is
 * one ascending stream:
 *
 *   [uint8 q[cols/4]]    every column at 2 bits; 16 bytes hold 64 weights,
 *                        byte i carrying weights i, i+16, i+32 and i+48 of
 *                        its group in bits 0-1, 2-3, 4-5 and 6-7
 *   [int8 w8[32]]        the PN_SK_WIDE columns the sketch keeps at 8 bits
 *   [fp32 scale[2]]      of the codes, and of the wide values
 *
 * A code c stands for the weight (2c - 3) * scale[0], four levels a step
 * apart; a wide value v for v * scale[1]. The grouping is ggml's nibble order
 * one step further: a shift and a mask of one 16-byte load give the codes of
 * sixteen consecutive weights, which is what a dot against activations in
 * their natural order wants. cols is a multiple of 64, so a row is a multiple
 * of 8 bytes and its scales are aligned.
 *
 * `a` is the activation as int8 with ONE scale for the row, zero in the wide
 * columns, and `a8` the wide columns' own 32 values at theirs. For rows
 * [r0, r1):
 *
 *   out[r] = k2 * scale(r)[0] * (2 * sum_k code(r,k) * a[k]  -  3 * sum_k a[k])
 *          + k8 * scale(r)[1] *      sum_j w8(r,j)  * a8[j]
 *
 * The three sums are integers and every backend computes the same ones; the
 * float expression is held to fp32 rounding (tests/kcheck.c).
 * backend/neon-dp/CLIMB.md, 2026-10-01, has what the sketch is worth and why
 * it is two bits, 32 columns and one scale. */
#define PN_SK_WIDE  32
#define PN_SK_GROUP 64
static inline size_t pn_sk_row_bytes(uint32_t cols) {
    return cols / 4 + PN_SK_WIDE + 2 * sizeof(float);
}

void pn_k_sketch(float *out, uint32_t r0, uint32_t r1, const void *sk,
                 uint32_t cols, const int8_t *a, const int8_t *a8,
                 float k2, float k8);

/* How many threads the sketch pass should use, given the decode gemv's
 * `readers` (the measured count, core/forward.c) and the `n_pool` threads
 * decode is using. It is a stream like a decode gemv, but its dot does twice
 * the work per byte of a q4 row, and a core that cannot keep up with its
 * share at the gemv's reader count wants more: the A72 wants one more, the
 * in-order A53 every core, the A76 none (each backend's comment has its
 * number). Never more than n_pool: the rest of the pool is asleep. */
int  pn_k_sketch_threads(int readers, int n_pool);

/* The most rows a verify chunk may put through the head one at a time, in
 * two stages, as its walk reaches them (core/generate.c); a longer draft
 * gets one batched exact head over all its rows. Which is cheaper is a
 * sketch pass per row read against what the batched head pays per extra
 * column, both this board's; 0 keeps every verify on the batched head. */
uint32_t pn_k_verify_by_row(void);

/* One stored row to fp32 (embedding lookups, norms). */
void pn_k_dequant_row(float *out, const void *row, uint32_t type, uint32_t n);

/* Attention against the fp16 cache. G query heads share one kv head, so the
 * cache row is converted once for all of them.
 *   scores: out[g] = dot(q + g*qs, k[0..n))          for g < G
 *   accum:  o[g*os ..] += w[g] * v[0..n)             for g < G */
void pn_k_attn_scores(float *out, const float *q, uint32_t qs, uint32_t G,
                      const uint16_t *k, uint32_t n);
void pn_k_attn_accum(float *o, uint32_t os, uint32_t G, const float *w,
                     const uint16_t *v, uint32_t n);

/* The same two operations over a whole run of cached positions, which is the
 * form that lets the kernel choose its own traversal order.
 *   scores_n: out[g*os + j] = scale * dot(q + g*qs, k + j*ks)
 *   accum_n:  o[g*os + d]  += sum_j w[g*ws + j] * v[j*vs + d]
 * scores_n also raises rowmax[g] to the largest value it wrote in row g: it
 * has every score in a register already, so the softmax below it does not
 * need a pass of its own to find them. The caller seeds rowmax, which is what
 * lets a wrapped ring be two calls.
 * `n` is the number of positions and `hd` the head dimension; a caller with a
 * ring buffer calls each once per contiguous run. */
void pn_k_attn_scores_n(float *out, uint32_t os, const float *q, uint32_t qs,
                        uint32_t G, const uint16_t *k, uint32_t ks,
                        uint32_t n, uint32_t hd, float scale, float *rowmax);
void pn_k_attn_accum_n(float *o, uint32_t os, uint32_t G,
                       const float *w, uint32_t ws,
                       const uint16_t *v, uint32_t vs,
                       uint32_t n, uint32_t hd);

/* An image tower's attention block (core/forward.c, c->bidir_n): R <= 16
 * query rows of one head, q + r*qs, against all n positions of its K and V
 * (rows kvs apart), the softmax over the whole run:
 *   o[r*os + d] = sum_j softmax_j(scale * dot(q_r, k_j)) * v_j[d]
 * written, not accumulated. The definition is the composition core uses
 * where a backend does not take the block whole: pn_k_attn_scores_n,
 * pn_k_softmax_row per row and pn_k_attn_accum_n, over the fp16 cache.
 *
 * A backend that does, at head_dim hd, says so from pn_k_attn_bidir_hd;
 * core then keeps an fp32 copy of the encoder's cache beside the fp16 one
 * (pn_k_load_f16 of each stored row, so the values are the fp16 ones) and
 * hands this kernel that, because a block is sixteen rows and a head is
 * read by n/16 blocks, and widening it once per layer instead of once per
 * block is worth 13-15% of the attention on a Pi 5 (backend/neon-dp/CLIMB.md,
 * 2026-10-19). The order inside is the backend's own. `sc` is scratch of
 * 16 n floats. */
int  pn_k_attn_bidir_hd(uint32_t hd);
void pn_k_attn_bidir(float *o, uint32_t os, const float *q, uint32_t qs, uint32_t R,
                     const float *k, const float *v, uint32_t kvs,
                     uint32_t n, uint32_t hd, float scale, float *sc);

/* One attention row's softmax, given the row maximum the scores kernel found:
 *   x[i] = exp(x[i] - mx) / sum_j exp(x[j] - mx)
 * A backend that has no vector exponential leaves this the scalar loop the
 * core used to run; the whole reason it is here is that on a machine which
 * does, the exponential is three quarters of it. */
void pn_k_softmax_row(float *x, uint32_t n, float mx);

/* The widest depthwise convolution along the sequence any backend holds taps
 * for. Three for LFM2, four for Qwen3.5; core checks a model against it. */
#define PN_K_CONV_MAX 8

/* Qwen3.5's depthwise causal convolution with a SiLU on its output, for the
 * channels [c0, c1) of a chunk. Tap j multiplies the input at position
 * t - (K-1) + j, so tap K-1 lands on the current position and the K-1
 * positions before the chunk come from `state`, which is the last K-1 rows of
 * the *input* and is updated in place - that is what makes a chunk boundary
 * invisible. `x` is [T][stride], `out` and `state` are [.][C]. K is at most
 * PN_K_CONV_MAX. Its SiLU is the same one pn_k_swiglu below computes, on the
 * same backend, so a gate does not depend on which kernel reached it.
 *
 * It is a kernel because the loop nest core would write for it - taps per
 * channel, a rolling history, a sequence inside a channel - is one gcc will
 * not vectorise ("two or more consecutive inner loops"), and 6144 channels a
 * layer over eighteen layers makes that 12% of a Qwen3.5 prefill. */
void pn_k_conv_silu(float *out, const float *x, uint32_t stride, uint32_t T,
                    const float *w, float *state, uint32_t C, uint32_t K,
                    uint32_t c0, uint32_t c1);

/* SwiGLU over a run of activations: a[i] = silu(a[i]) * b[i], where silu is
 * x/(1+exp(-x)). A kernel and not a loop in core/ because the exponential is
 * the whole of its cost - about twenty cycles an element scalar - and a
 * vector exp is a per-backend answer, not a portable one. Qwen3.5-4B does
 * 393216 of these a decode token and about 25 million a 512-token prefill.
 * A backend may answer to a few ulp rather than to the platform's expf; the
 * one that does says so in its own CLIMB.md with the ppl t that clears it. */
void pn_k_swiglu(float *a, const float *b, uint32_t n);

/* GeGLU over a run of activations: a[i] = gelu(a[i]) * b[i], with gelu in its
 * erf form, 0.5*x*(1 + erf(x/sqrt2)), and not the tanh approximation - the
 * two differ by up to 1e-3 of the activation, which is larger than the
 * quantisation error the rest of the tree keeps track of. A kernel for the
 * reason pn_k_swiglu is one: erff is the whole cost, about forty cycles an
 * element scalar (the Spark section of backend/neon-dp/CLIMB.md), and
 * Spark-X2.5-4B runs 368640 of them a decode token and 189 million a
 * 512-token prefill.
 *
 * ref is the platform's erff, which is not one function everywhere: the
 * desktop's glibc 2.43 answers within half an ulp of erf over the whole float
 * range and the Pi's 2.36 within one (the exhaustive sweep in the GeGLU
 * section of backend/neon-dp/CLIMB.md). So no vector erf can be bit-exact
 * against ref on every board, and a backend may answer with an approximation
 * a few ulp of 1 from erf; the one that does says so in its own CLIMB.md with
 * the error bound and the ppl t that clears it. The operations around erf -
 * the 1/sqrt2, the 1 + erf, the half and the two products - stay ref's, in
 * ref's order, so that erf is the only thing that differs. */
void pn_k_geglu(float *a, const float *b, uint32_t n);

/* GeGLU with GELU's tanh form, which is what Gemma trained with
 * (gelu_pytorch_tanh): a[i] = 0.5*x*(1 + tanh(k*(x + 0.044715*x^3)))*b[i],
 * k = sqrt(2/pi), x = a[i]. ref is that expression on the platform's tanhf.
 * A kernel because tanhf is the whole cost and EmbeddingGemma 2 runs 12.6
 * million of them a 517-token embedding: with ref's loop it was 25% of the
 * embedding on a Pi 5 (backend/neon-dp/CLIMB.md, 2026-10-08).
 *
 * 0.5*(1 + tanh(u)) is sigmoid(2u), so a backend may answer x*sigmoid(2u)*b
 * on the exponential its SiLU already has, a few ulp of x*b from ref - and
 * no closer, since ref's own 1 + tanh(u) cancels for negative u. Bounded in
 * tests/kcheck; the backend that does it says so in its CLIMB.md with the
 * paired vector check that clears it. */
void pn_k_geglu_tanh(float *a, const float *b, uint32_t n);

/* Gemma's final logit softcap in place: x[i] = cap * tanh(x[i] / cap). ref
 * is that expression on the platform's tanhf. A kernel because it runs on
 * every logit of every token - 262144 of them on Gemma 4 E2B - and the
 * scalar tanhf was 1.8% of that file's decode on a Pi 5
 * (backend/neon-dp/CLIMB.md, 2026-10-08). A backend may answer from its own
 * exponential, within a few ulp of the result; bounded in tests/kcheck. */
void pn_k_softcap(float *x, uint32_t n, float cap);

/* T tokens of the gated delta rule for one value head, in order: token t
 * reads q and k at t*qk_stride, v at t*v_stride, decay[t] and beta[t], and
 * writes its dv outputs at t*out_stride. The answer is exactly T one-token
 * steps; a chunk is one call so that a backend can keep a slice of the state
 * in registers and cache across the whole chunk (neon-dp does).
 *
 * A Gated DeltaNet layer's whole memory is a [dk][dv] fp32 state, updated in
 * place, one token at a time:
 *
 *     S   <- decay * S
 *     u    = (v - k^T S) * beta
 *     S   <- S + k (x) u
 *     out  = (qscale * q)^T S
 *
 * Two passes over S and no more: the decay folds into the k^T S read and the
 * rank-1 update folds into the q^T S read, so the state is read once and
 * written once per token rather than five times. `scratch` is dv floats of
 * caller-owned workspace. Every lane accumulates over i in ascending order,
 * which is what lets the backends agree bit for bit and not merely to a
 * tolerance. It is here rather than in core/ because at decode this is a
 * DRAM-bound stream over 1 MB of state per layer - see the Qwen3.5 section of
 * backend/neon-dp/CLIMB.md - and the loop that walks it wants to be the
 * machine's own.
 */
void pn_k_delta_chunk(float *S, uint32_t dk, uint32_t dv, uint32_t T,
                      const float *q, const float *k, uint32_t qk_stride,
                      const float *v, uint32_t v_stride,
                      const float *decay, const float *beta, float qscale,
                      float *out, uint32_t out_stride, float *scratch);

/* The same rule with a decay per key channel (KDA, Ling 3.0): token t's
 * decay is dk floats at decay + t*decay_stride, and row i of the state is
 * multiplied by its lane i. backend/kda.h's plain loop is the definition, in
 * delta_step's orders; neon-dp walks a chunk in column slices to its bits
 * (tests/kcheck, "kda chunk"). */
void pn_k_kda_chunk(float *S, uint32_t dk, uint32_t dv, uint32_t T,
                    const float *q, const float *k, uint32_t qk_stride,
                    const float *v, uint32_t v_stride,
                    const float *decay, uint32_t decay_stride,
                    const float *beta, float qscale,
                    float *out, uint32_t out_stride, float *scratch);

/* fp32 <-> fp16, bit-identical to the portable versions in pnf.h; widening
 * is exact */
void     pn_k_store_f16(uint16_t *dst, const float *src, uint32_t n);
void     pn_k_load_f16(float *dst, const uint16_t *src, uint32_t n);
float    pn_k_f16_to_f32(uint16_t h);
uint16_t pn_k_f32_to_f16(float f);

/* How many of n_pool threads a memory-bound decode gemv should use. A Pi 5
 * saturates its DRAM with two readers and loses 8% with four. `main_type` is
 * the type holding most of the file's matrix bytes (pn_model.main_type), for
 * a core whose dot cannot keep up with the bytes on every type. */
int pn_k_gemv_threads(int n_pool, uint32_t main_type);

/* How many rows this backend's prefill panel groups, so that core/forward.c
 * cuts a matmul's rows only on multiples of it: a row then lands in the same
 * panel, or the same leftover, whichever thread computes it and however the
 * rows are dealt (pn_deal), and the result stays bit-exact. 1 where the
 * order does not depend on the rows around it. */
uint32_t pn_k_panel_rows(void);

/* How many prompt columns one chunk carries for a file whose widest matmul
 * input is `widest`: 1..PN_CHUNK. A longer chunk spreads each panel's repack
 * over more columns, until the chunk's activations stop fitting the caches
 * the panel reads them from; where that is depends on this backend's panel
 * and the core under it, so the backend says. */
uint32_t pn_k_chunk(uint32_t widest);

/* How many milliseconds an idle pool worker spins before it parks. Long
 * enough to outlast the short waits inside a decode step, whose length is
 * bytes over this machine's bandwidth; short enough not to spin through the
 * long ones, which on a Pi 5 costs the readers time and every core power. */
double pn_k_spin_ms(void);

/* Whether a prompt chunk's mixture of experts runs many experts to a pool
 * round (pn_matmul_experts) or one expert to two rounds (core/moe.c). It is
 * which costs more on this backend's machines, a pool round or the cache an
 * expert at a time keeps warm: Ling 3.0's 512-token prefill, batched, on
 * the M4 Pro (neon-dp, 8 threads) 670 -> 627 tok/s and on Strix Halo (avx2,
 * 16 threads) 896 -> 972 (backend/neon-dp/CLIMB.md and backend/avx2/CLIMB.md,
 * Ling 3.0). Bits are the same either way. */
int pn_k_batch_experts(void);

#endif /* PN_KERNELS_H */
