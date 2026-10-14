/* What an image encoder is made of, for core/vision.c and the arch files
 * that add one (arch/qwen35_vision.c).
 *
 * Every encoder this tree knows or is about to - Qwen3.5's, and the SigLIP
 * towers of Gemma 4 and MiniCPM-V - is the same machine in the middle: a
 * stack of pre-norm transformer blocks over the patches of one image, every
 * patch attending to every other. What differs is the two ends, how pixels
 * become patch rows and how patch rows become the text model's rows, and
 * those are the arch's. So the stack is here once (pn_vit_forward), driven
 * through the same op set and the same bidirectional attention the
 * embedding models use, and an arch writes the ends.
 *
 * The tower is a model of its own as far as a context is concerned: `enc`
 * is a pn_model holding its geometry - layers, heads, widths - over the
 * file's mapping, so pn_ctx_new sizes scratch for it and pn_attn finds its
 * layers' shapes in enc.geom exactly as it finds a text layer's.
 */
#ifndef PN_VISION_H
#define PN_VISION_H

#include "pinfer.h"

/* One pre-norm block: x += o(attn(ln1(x))); x += fc2(act(fc1(ln2(x)))).
 * Every linear has a bias. */
typedef struct {
    pn_tensor ln1, ln1_b, q, q_b, k, k_b, v, v_b, o, o_b;
    pn_tensor ln2, ln2_b, fc1, fc1_b, fc2, fc2_b;
} pn_vit_layer;

enum { PN_ACT_GELU = 0, PN_ACT_GELU_TANH = 1 };   /* the v.act param */

typedef struct pn_vision {
    const pn_vision_arch *arch;
    pn_model enc;            /* the tower's geometry, for its context */
    pn_vit_layer *layers;    /* [enc.n_layers] */
    uint32_t hidden, n_heads, head_dim, intermediate, act;
    float    eps;            /* every LayerNorm's */
    /* The image-token budget: the most tokens one image is resized to, and
     * the fewest. `budget` is what pn_vision_set_budget last said, 0 for the
     * file's. */
    uint32_t file_budget, min_tokens, budget;
    uint32_t multiple;       /* pixels a token covers along each side */
    void    *own;            /* the arch's: its ends of the tower */
    int      awake;          /* the first image has read the tower in */
} pn_vision;

/* At load and free (core/model.c): m->vision when the file has a tower and
 * its arch can run one, NULL otherwise. */
void pn_vision_load(pn_model *m);
void pn_vision_free(pn_model *m);

/* The common v.* params and the block tensors v.l<N>.*, into a fresh
 * pn_vision whose enc can host a context; the arch's bind does the rest. */
void pn_vision_bind_blocks(pn_model *m, pn_vision *v);

/* A context for the tower over n patches; pn_ctx_release frees it and leaves
 * the pool to the text model's context. */
pn_ctx *pn_vision_ctx(pn_vision *v, uint32_t n);

/* The block stack over n patch rows, X[n][hidden], in place. `rope` is a
 * [n][head_dim] rotation table in pn_rope's layout - row t is patch t's
 * cosines in the first half and sines in the second - or NULL for none. */
void pn_vit_forward(pn_vision *v, pn_ctx *c, float *X, uint32_t n, const float *rope);

/* The image half of preprocessing (core/resize.c): Pillow's bicubic resize,
 * byte for byte, and the digest of what came out. */
void     pn_image_resize(const uint8_t *src, uint32_t w, uint32_t h,
                         uint8_t *dst, uint32_t ow, uint32_t oh);
uint64_t pn_image_digest(const uint8_t *rgb, uint32_t w, uint32_t h);
/* transformers' smart_resize: both sides to a multiple of `factor`, then
 * shrunk to at most max_pixels or grown to at least min_pixels, keeping the
 * aspect. 0, or -1 for an aspect past 200:1 (said on stderr). */
int pn_smart_resize(uint32_t h, uint32_t w, uint32_t factor, uint64_t min_pixels,
                    uint64_t max_pixels, uint32_t *oh, uint32_t *ow);

/* A test's window into an encode: when set, each encoder calls it with its
 * named intermediates (tests/visenc.c dumps them for tests/visionenc.py). */
extern void (*pn_vision_tap)(const char *stage, const float *x, size_t rows, size_t cols);

#endif /* PN_VISION_H */
