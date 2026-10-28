/* What an image encoder is made of, for core/vision.c and the arch files
 * that add one (arch/qwen35_vision.c, arch/gemma4_vision.c,
 * arch/lfm2_vision.c, arch/lfm2_lfm3_vision.c).
 *
 * Every encoder this tree knows is a stack of transformer blocks over the
 * patches of one image, every patch attending to every other, between two
 * ends that are the arch's: how pixels become patch rows, and how patch rows
 * become the text model's rows.
 *
 * What the towers share is the driver, not the block. The driver
 * (pn_vit_forward) is the part that is easy to get wrong and expensive to
 * get slow: the bidirectional attention the embedding models use, run in
 * two passes per layer split at the attention, so that every patch's K and
 * V are stored before any patch attends and nothing is computed twice
 * (core/vision.c says why that schedule). The block is the half on either
 * side of the attention, and there are three:
 *
 *   - pn_vit_prenorm, here: x += o(attn(ln1(x))); x += fc2(act(fc1(ln2(x)))),
 *     LayerNorms and a bias on every linear. Qwen3.5's tower, and SigLIP2's in
 *     LFM2.5-VL, which has no rotary (MiniCPM-V's tower is this block too);
 *   - Gemma 4's (arch/gemma4_vision.c): the Gemma text block's RMSNorm
 *     sandwich, q and k normed per head, a gated GELU, no biases, and in the
 *     chat models a learned clamp on both sides of every linear;
 *   - LFM3-VL's (arch/lfm2_lfm3_vision.c): the LFM3 text block's shape,
 *     RMSNorms, grouped-query attention with q and k normed per head, a
 *     SwiGLU MLP, no biases. Half its layers convolve over the patch grid
 *     instead of attending; those the arch runs itself, in the same two
 *     passes, and the driver runs the others.
 *
 * They differ in nearly every line - the norm, its place, the biases, the
 * MLP's shape, the clamps - so one block with a flag per difference would
 * make every line of it a question about which model is running, and a
 * reader of either would have to read both. Nor does Gemma's vision block
 * reuse arch/gemma4.c's text layer: that one is a decoder's (chunked causal
 * attention, the per-layer embedding, layers that read another's cache, a
 * layer scalar) and has none of the clamps; what the two have in common is
 * a dozen calls of the op set, which is the shared part already. So a block
 * is two functions an arch hands the driver (pn_vit_block), and the shared
 * code is the driver and the ops.
 *
 * The tower is a model of its own as far as a context is concerned: `enc`
 * is a pn_model holding its geometry - layers, heads, widths - over the
 * file's mapping, so pn_ctx_new sizes scratch for it and pn_attn finds its
 * layers' shapes in enc.geom exactly as it finds a text layer's.
 */
#ifndef PN_VISION_H
#define PN_VISION_H

#include "pinfer.h"

typedef struct pn_vision pn_vision;

/* One block shape, split at its attention. pn_vit_forward calls `qkv` for
 * every chunk of patches, rotates what it gave, stores k and v, and once all
 * of them are stored calls `rest` with each chunk's attention output.
 *
 *   bind  every layer's v.l<N>.* tensors into v->layers, checked against the
 *         v.* geometry, and v->enc.main_type;
 *   qkv   from T patch rows x: q [T][hidden], k and v [T][n_kv_heads *
 *         head_dim], ready for the rotation (the driver applies it);
 *   rest  x += the block's remainder, given the attention's output att
 *         [T][hidden] (which it may overwrite). */
typedef struct pn_vit_block {
    void (*bind)(pn_model *m, pn_vision *v);
    void (*qkv)(const pn_vision *v, pn_ctx *c, uint32_t l, const float *x, uint32_t T,
                float *q, float *k, float *val);
    void (*rest)(const pn_vision *v, pn_ctx *c, uint32_t l, float *x, float *att, uint32_t T);
} pn_vit_block;

/* The pre-norm block: x += o(attn(ln1(x))); x += fc2(act(fc1(ln2(x)))).
 * Every linear has a bias; v.act says which GELU. */
extern const pn_vit_block pn_vit_prenorm;

typedef struct {
    pn_tensor ln1, ln1_b, q, q_b, k, k_b, v, v_b, o, o_b;
    pn_tensor ln2, ln2_b, fc1, fc1_b, fc2, fc2_b;
} pn_vit_layer;

/* the v.act param: the MLP's activation, a plain GELU of either form, or
 * SiLU gating a second projection (SwiGLU) */
enum { PN_ACT_GELU = 0, PN_ACT_GELU_TANH = 1, PN_ACT_SILU = 2 };

struct pn_vision {
    const pn_vision_arch *arch;
    pn_model enc;            /* the tower's geometry, for its context */
    void    *layers;         /* [enc.n_layers], the block's (pn_vit_layer for the pre-norm one) */
    uint32_t hidden, n_heads, head_dim, intermediate, act;
    uint32_t n_kv_heads;     /* v.n_kv_heads, n_heads when the file names none */
    float    eps;            /* every norm's */
    /* The image-token budget: the most tokens one image is resized to, and
     * the fewest. `budget` is what pn_vision_set_budget last said, 0 for the
     * file's. */
    uint32_t file_budget, min_tokens, budget;
    uint32_t multiple;       /* pixels a token covers along each side */
    const char *resize;      /* the arch's resize rule (pn_vision_resize) */
    void    *own;            /* the arch's: its ends of the tower */
    int      awake;          /* the first image has read the tower in */
};

/* At load and free (core/model.c): m->vision when the file has a tower and
 * its arch can run one, NULL otherwise. */
void pn_vision_load(pn_model *m);
void pn_vision_free(pn_model *m);

/* A block's binding of layer l's tensor `leaf`: v.l<l>.<leaf>. */
pn_tensor pn_vision_bind_layer(pn_model *m, uint32_t l, const char *leaf);
pn_tensor pn_vision_bind_layer_vector(pn_model *m, uint32_t l, const char *leaf, uint32_t n);
pn_tensor pn_vision_bind_layer_matrix(pn_model *m, uint32_t l, const char *leaf,
                                      uint32_t rows, uint32_t cols);
pn_tensor pn_vision_bind_layer_f32_matrix(pn_model *m, uint32_t l, const char *leaf,
                                          uint32_t rows, uint32_t cols);

/* A context for the tower over n patches; pn_ctx_release frees it and leaves
 * the pool to the text model's context. */
pn_ctx *pn_vision_ctx(pn_vision *v, uint32_t n);

/* The block stack over n patch rows, X[n][hidden], in place. `rope` is a
 * [n][head_dim] rotation table in pn_rope's layout - row t is patch t's
 * cosines in the first half and sines in the second - or NULL for none.
 * pn_vit_blocks runs blocks l0..l1-1 of it, for a tower that reads the
 * patches part way up (DeepStack, arch/qwen35_vision.c). */
void pn_vit_forward(pn_vision *v, pn_ctx *c, float *X, uint32_t n, const float *rope);
void pn_vit_blocks(pn_vision *v, pn_ctx *c, float *X, uint32_t n, const float *rope,
                   uint32_t l0, uint32_t l1);

/* The merge-block ends Qwen3.5's tower, LFM2.5-VL's and LFM3-VL's share
 * (core/vision.c says what they are):
 *
 *   pn_vit_patch_rc     patch i's row and column in a patch grid pw wide,
 *                       merge-block order: M x M groups, each group's
 *                       patches in raster order, the groups in raster order;
 *                       pn_vit_patch_at the other way, the patch at (r, c);
 *   pn_vit_smart_grid   a pn_vision_arch.grid: transformers' smart_resize at
 *                       v->multiple under the budget, Qwen2-VL's processor,
 *                       which Qwen3.5's and LFM3-VL's both are;
 *   pn_vit_norm_table   the per-channel normalisation from v.mean<c>, v.std<c>;
 *   pn_vit_patches      an rw x rh RGB image cut into P x P patches in that
 *                       order, each (channel, frame, row, column) through the
 *                       table with the one picture in each of `frames` frames:
 *                       [n][3 * frames * P * P], the caller frees;
 *   pn_vit_embed        X[n][hidden] = patches through the patch linear and
 *                       its bias (b NULL: none);
 *   pn_vit_rope_2d      the 2D rotation Qwen3.5's tower and LFM3-VL's turn
 *                       q and k by, as pn_vit_forward's table [n][head_dim];
 *   pn_vit_bind_merger  v.merge_ln, v.merge_fc1, v.merge_fc2 and their biases,
 *                       checked against an M x M merge into the text width,
 *                       and the norm's v.merge_eps (v.eps when absent);
 *                       pn_vit_bind_deep the same for DeepStack's merger k,
 *                       v.deep<k>.ln and so on, whose norm is over the
 *                       merged row rather than each patch;
 *   pn_vit_merge        every row of X normed (in place), each group's M * M
 *                       rows read as one through fc1, GELU (erf) and fc2:
 *                       out[n / M^2][text hidden]. A DeepStack merger norms
 *                       each group's row instead, in scratch, and leaves X
 *                       as it was for the blocks above. */
typedef struct {
    pn_tensor ln, ln_b, fc1, fc1_b, fc2, fc2_b;
    float eps;               /* the norm's */
    int post;                /* the norm is over the merged row (DeepStack's) */
} pn_vit_merger;

void   pn_vit_patch_rc(uint32_t i, uint32_t pw, uint32_t M, uint32_t *r, uint32_t *c);
uint32_t pn_vit_patch_at(uint32_t r, uint32_t c, uint32_t pw, uint32_t M);
int    pn_vit_smart_grid(const pn_model *m, uint32_t w, uint32_t h, uint32_t *rw, uint32_t *rh,
                         uint32_t *gh, uint32_t *gw);
void   pn_vit_norm_table(pn_model *m, float norm[3][256]);
float *pn_vit_patches(const uint8_t *px, uint32_t rw, uint32_t rh, uint32_t P, uint32_t M,
                      uint32_t frames, const float norm[3][256]);
void   pn_vit_embed(pn_ctx *c, float *X, const float *patches, uint32_t n,
                    const pn_tensor *w, const pn_tensor *b);
float *pn_vit_rope_2d(uint32_t n, uint32_t pw, uint32_t M, uint32_t head_dim, float theta);
void   pn_vit_bind_merger(pn_model *m, pn_vision *v, pn_vit_merger *g, uint32_t M);
void   pn_vit_bind_deep(pn_model *m, pn_vision *v, pn_vit_merger *g, uint32_t M, uint32_t k);
void   pn_vit_merge(pn_ctx *c, const pn_vision *v, const pn_vit_merger *g, float *X,
                    uint32_t n, uint32_t M, float *out);

/* LFM3-VL's convolution, the 2D one beside pn_shortconv: for each channel,
 * y = a depthwise k x k convolution of (b * x) over the patch grid, zero
 * past its edges, then out = cc * y. b, cc and x are [n][stride] views of
 * the whole image's rows, in merge-block order over a ph x pw grid; w is
 * [k * k][channels] f32, the taps in raster order (row of the kernel, then
 * column). Rows i0..i0+T-1 are written, out [T][channels]. */
void   pn_vit_conv2d(pn_ctx *c, const pn_tensor *w, const float *b, const float *cc,
                     const float *x, uint32_t stride, uint32_t ph, uint32_t pw, uint32_t M,
                     uint32_t i0, uint32_t T, float *out);

/* The image half of preprocessing (core/resize.c): Pillow's bicubic or
 * bilinear resize, byte for byte, and the digest of what came out - of one
 * picture, or of several in turn (pn_image_digest_from, seeded with the one
 * before; pn_image_digest is it seeded with FNV-1a's offset). */
enum { PN_RESIZE_BICUBIC = 0, PN_RESIZE_BILINEAR = 1 };     /* the v.filter param */
void     pn_image_resize(const uint8_t *src, uint32_t w, uint32_t h,
                         uint8_t *dst, uint32_t ow, uint32_t oh);
void     pn_image_resize_filter(const uint8_t *src, uint32_t w, uint32_t h,
                                uint8_t *dst, uint32_t ow, uint32_t oh, int filter);
uint64_t pn_image_digest(const uint8_t *rgb, uint32_t w, uint32_t h);
uint64_t pn_image_digest_from(uint64_t x, const uint8_t *rgb, uint32_t w, uint32_t h);
/* Python's round(n / d), half to even, for positive integers */
uint64_t pn_round_half_even(uint64_t n, uint64_t d);
/* transformers' smart_resize: both sides to a multiple of `factor`, then
 * shrunk to at most max_pixels or grown to at least min_pixels, keeping the
 * aspect. 0, or -1 for an aspect past 200:1 (said on stderr). */
int pn_smart_resize(uint32_t h, uint32_t w, uint32_t factor, uint64_t min_pixels,
                    uint64_t max_pixels, uint32_t *oh, uint32_t *ow);

/* A test's window into an encode: when set, each encoder calls it with its
 * named intermediates (tests/visenc.c dumps them for tests/visionenc.py). */
extern void (*pn_vision_tap)(const char *stage, const float *x, size_t rows, size_t cols);

#endif /* PN_VISION_H */
