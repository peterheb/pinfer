/* LFM3-VL's vision tower: its block, and the two ends around core/vision.c's
 * driver. LFM3-VL-2B carries it, a 164M tower and a 25M projector over an
 * LFM3 text model (arch/lfm2.c); the file says which of lfm2's towers it has
 * with v.tower 1 (LFM2.5-VL's SigLIP2 is 0, arch/lfm2_vision.c).
 *
 *   pixels  -> Qwen2-VL's: resized to a grid of 32-pixel cells under the
 *              image-token budget (smart_resize, Pillow's bicubic), each
 *              value (q - 127.5) / 127.5, cut into 16 x 16 patches;
 *   patches -> a linear embedding with no bias, then an RMSNorm;
 *   blocks  -> the LFM3 text block's shape on a picture (below), with a 2D
 *              rotation inside its attention;
 *   merger  -> each 2 x 2 group of patches, LayerNormed, read as one row
 *              through a GELU MLP to the text width: Qwen3.5's merger, the
 *              shared one (pn_vit_merge). One row per group is one token.
 *
 * Every step is the definition in tools/pinfer_tools/ref_lfm3_vision.py,
 * which is held to the checkpoint's Lfm3VlVisionModel and
 * Lfm3VlMultiModalProjector (tests/visionenc.py has the numbers).
 *
 * The block is LFM3's: x += op(op_norm(x)); x += w_down(silu(w_gate h) *
 * w_up h) with h = ffn_norm(x), RMSNorms and no biases. Op is one of two,
 * by the layer's v.l<N>.kind, the text model's kinds:
 *
 *   attention (0)  bidirectional grouped-query attention, 16 heads over 8,
 *                  q and k RMS-normed per head, then rotated as Qwen3.5's
 *                  tower rotates them (pn_vit_rope_2d): core's driver runs
 *                  it, one layer at a time, through lv3_qkv and lv3_rest;
 *   conv (2)       B, C and x from one matmul, then C * conv(B * x) through
 *                  an output projection, where conv is a depthwise 3 x 3 over
 *                  the patch grid (pn_vit_conv2d). This file runs it.
 *
 * The two kinds split at the same place. A conv layer's patch reads its
 * neighbours' B * x, so every patch's B, C and x are made before any patch
 * convolves, as every patch's K and V are stored before any attends; then
 * each chunk convolves and runs the rest of its block, which is the same
 * rest an attention layer runs (lv3_rest). So a conv layer is the driver's
 * two passes with the conv where the attention was.
 *
 * The patch kernel keeps both of the checkpoint's temporal slices: a still
 * is the same frame in each, transformers' layout, and a video's two
 * frames would take them (lv3_bind says why a still does not fold them).
 */
#include "pinfer.h"
#include "vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { LV3_ATTN = 0, LV3_CONV = 2 };    /* v.l<N>.kind, arch/lfm2.c's kinds */

typedef struct {
    uint32_t  kind;
    pn_tensor op_norm, ffn_norm;
    pn_tensor q, k, v, q_norm, k_norm;    /* attention */
    pn_tensor conv_in, conv_w;            /* conv: B, C, x stacked; the taps [k*k][hidden] */
    pn_tensor o;                          /* either kind's output projection */
    pn_tensor w_gate, w_up, w_down;
} lv3_layer;

typedef struct {
    pn_tensor patch, embed_norm;
    pn_vit_merger mg;
    uint32_t px, merge, frames, conv_k;   /* patch pixels, merge factor, frames, conv side */
    float    theta;                       /* the rotation's base */
    float    norm[3][256];                /* (q - 255 mean) / (255 std), per channel */
} lv3_own;

/* ---------------------------------------------------------- the block -- */

static void lv3_block_bind(pn_model *m, pn_vision *v) {
    const uint32_t L = v->enc.n_layers, H = v->hidden, I = v->intermediate, hd = v->head_dim;
    if (v->act != PN_ACT_SILU)
        pn_die("%s: LFM3-VL's vision MLP is SwiGLU (v.act 2); v.act says %u", m->hdr.name, v->act);
    uint32_t kv_dim = pn_u32_mul(m, v->n_kv_heads, hd, "vision key/value width");
    uint32_t bcx = pn_u32_mul(m, 3, H, "vision convolution projection width");
    lv3_own *o = pn_alloc(sizeof *o);
    o->conv_k = pn_param_u32(m, "v.conv_kernel");
    if (!(o->conv_k & 1) || o->conv_k > 15)
        pn_die("%s: a %u x %u vision convolution; this build holds odd sides to 15",
               m->hdr.name, o->conv_k, o->conv_k);
    v->own = o;
    lv3_layer *Ls = pn_alloc(pn_size_mul(L, sizeof(lv3_layer), "LFM3-VL vision layers"));
    for (uint32_t l = 0; l < L; l++) {
        lv3_layer *y = &Ls[l];
        char key[32];
        snprintf(key, sizeof key, "v.l%u.kind", l);
        y->kind = pn_param_u32(m, key);
        y->op_norm = pn_vision_bind_layer_vector(m, l, "op_norm", H);
        if (y->kind == LV3_ATTN) {
            y->q      = pn_vision_bind_layer_matrix(m, l, "q", H, H);
            y->k      = pn_vision_bind_layer_matrix(m, l, "k", kv_dim, H);
            y->v      = pn_vision_bind_layer_matrix(m, l, "v", kv_dim, H);
            y->o      = pn_vision_bind_layer_matrix(m, l, "o", H, H);
            y->q_norm = pn_vision_bind_layer_vector(m, l, "q_norm", hd);
            y->k_norm = pn_vision_bind_layer_vector(m, l, "k_norm", hd);
        } else if (y->kind == LV3_CONV) {
            y->conv_in = pn_vision_bind_layer_matrix(m, l, "conv_in", bcx, H);
            y->conv_w  = pn_vision_bind_layer_f32_matrix(m, l, "conv_w", o->conv_k * o->conv_k, H);
            y->o       = pn_vision_bind_layer_matrix(m, l, "conv_out", H, H);
        } else {
            pn_die("%s: vision layer %u has kind %u; LFM3-VL's are 0 (attention) and 2 (conv)",
                   m->hdr.name, l, y->kind);
        }
        y->ffn_norm = pn_vision_bind_layer_vector(m, l, "ffn_norm", H);
        y->w_gate   = pn_vision_bind_layer_matrix(m, l, "w_gate", I, H);
        y->w_up     = pn_vision_bind_layer_matrix(m, l, "w_up", I, H);
        y->w_down   = pn_vision_bind_layer_matrix(m, l, "w_down", H, I);
    }
    v->layers = Ls;
    v->enc.main_type = Ls[0].w_gate.type;
    /* a conv layer's B, C and x are one matmul's output, 3 x hidden wide */
    v->enc.max_act = pn_max_u32(v->enc.max_act, bcx);
}

static void lv3_qkv(const pn_vision *v, pn_ctx *c, uint32_t l, const float *x, uint32_t T,
                    float *q, float *k, float *val) {
    const lv3_layer *L = (const lv3_layer *)v->layers + l;
    pn_rmsnorm(c, c->xn, x, &L->op_norm, T, v->hidden);
    /* the three matmuls first: they share one quantised activation */
    pn_matmul(c, q, c->xn, &L->q, T);
    pn_matmul(c, k, c->xn, &L->k, T);
    pn_matmul(c, val, c->xn, &L->v, T);
    /* one weight of head_dim a norm, before the rotation, as LFM3's text
     * attention norms its q and k (arch/lfm2.c) */
    pn_rmsnorm(c, q, q, &L->q_norm, T * v->n_heads, v->head_dim);
    pn_rmsnorm(c, k, k, &L->k_norm, T * v->n_kv_heads, v->head_dim);
}

/* x += o(op), then the SwiGLU MLP: the rest of either kind of block, given
 * the operator's output op [T][hidden] */
static void lv3_rest(const pn_vision *v, pn_ctx *c, uint32_t l, float *x, float *op,
                     uint32_t T) {
    const lv3_layer *L = (const lv3_layer *)v->layers + l;
    const size_t TH = (size_t)T * v->hidden;
    float *gate = c->s[4], *up = c->s[5];
    pn_matmul(c, c->xn, op, &L->o, T);
    pn_add(c, x, c->xn, TH);
    pn_rmsnorm(c, c->xn, x, &L->ffn_norm, T, v->hidden);
    pn_matmul(c, gate, c->xn, &L->w_gate, T);
    pn_matmul(c, up, c->xn, &L->w_up, T);
    pn_swiglu(c, gate, up, (size_t)T * v->intermediate);
    pn_matmul(c, c->xn, gate, &L->w_down, T);
    pn_add(c, x, c->xn, TH);
}

static const pn_vit_block lv3_block = { lv3_block_bind, lv3_qkv, lv3_rest };

/* One conv layer over the n patch rows X[n][hidden] of a ph x pw grid, in
 * the driver's two passes: first every patch's B, C and x into bcx
 * [n][3 * hidden], then each chunk's convolution and the rest of its block. */
static void lv3_conv_layer(const pn_vision *v, pn_ctx *c, uint32_t l, float *X, uint32_t n,
                           uint32_t ph, uint32_t pw, float *bcx) {
    const lv3_layer *L = (const lv3_layer *)v->layers + l;
    const lv3_own *o = v->own;
    const uint32_t H = v->hidden, C = c->chunk, S = 3 * H;
    float *y = c->s[3];
    for (uint32_t p0 = 0; p0 < n; p0 += C) {
        uint32_t T = n - p0 < C ? n - p0 : C;
        pn_rmsnorm(c, c->xn, X + (size_t)p0 * H, &L->op_norm, T, H);
        pn_matmul(c, bcx + (size_t)p0 * S, c->xn, &L->conv_in, T);
    }
    for (uint32_t p0 = 0; p0 < n; p0 += C) {
        uint32_t T = n - p0 < C ? n - p0 : C;
        pn_vit_conv2d(c, &L->conv_w, bcx, bcx + H, bcx + 2 * H, S, ph, pw, o->merge, p0, T, y);
        lv3_rest(v, c, l, X + (size_t)p0 * H, y, T);
    }
    if (pn_vision_tap) {
        char nm[16];
        snprintf(nm, sizeof nm, "block%u", l);
        pn_vision_tap(nm, X, n, H);
    }
}

/* ----------------------------------------------------------- the ends -- */

static void lv3_bind(pn_model *m, pn_vision *v) {
    lv3_own *o = v->own;
    const uint32_t H = v->hidden;
    o->px     = pn_param_u32(m, "v.patch");
    o->merge  = pn_param_u32(m, "v.merge");
    o->frames = pn_param_u32(m, "v.frames");
    o->theta  = pn_param_f32(m, "v.rope_theta");
    if (!o->px || !o->merge || !o->frames || !(o->theta > 0.0f) || !isfinite(o->theta))
        pn_die("%s: invalid vision patch, merge, frame or rope geometry", m->hdr.name);
    if (v->head_dim % 4)
        pn_die("%s: a %u-lane vision head does not split into two rotary axes",
               m->hdr.name, v->head_dim);
    uint32_t area = pn_u32_mul(m, o->px, o->px, "vision patch area");
    uint32_t patch_cols = pn_u32_mul(m, pn_u32_mul(m, 3, o->frames, "vision patch width"), area,
                                     "vision patch width");
    /* A still is the same frame in both of the kernel's temporal slices, so
     * the slices could be summed at load into one 768-wide kernel and the
     * picture cut once, as Qwen3.5's converter sums them. Summed exactly,
     * that kernel is f32, and the f32 matmul is the slower one: on pi5a a
     * 1024 x 768 photograph (234 tokens, a q8_0 kernel) is cut and embedded
     * in 21 ms as two frames against 39 summed at load (12.6 ms of int8
     * matmul against 31.8 of f32; tests/visenc, best of five, three rounds,
     * 2026-10-28), and the desktop is even. Requantising the sum would round
     * the weights a second time to save at most 6 ms of a 1.5 s encode. So
     * the picture goes in as the processor lays it out, the frame twice. */
    o->patch = pn_bind_matrix(m, "v.patch", H, patch_cols);
    o->embed_norm = pn_bind_vector(m, "v.embed_norm", H);
    pn_vit_bind_merger(m, v, &o->mg, o->merge);
    pn_vit_norm_table(m, o->norm);
    v->enc.widest = pn_max_u32(v->enc.widest, patch_cols);
    v->multiple = pn_u32_mul(m, o->px, o->merge, "vision input multiple");
    v->resize = "smart_resize";
}

static int lv3_encode(pn_model *m, const pn_image *img, pn_image_embeds *out) {
    pn_vision *v = m->vision;
    const lv3_own *o = v->own;
    const lv3_layer *Ls = v->layers;
    /* the grid of the size it is read at, a small page's enlarged */
    uint32_t w, h, rw, rh, gh, gw;
    pn_image_read_size(img, &w, &h);
    if (pn_vit_smart_grid(m, w, h, &rw, &rh, &gh, &gw)) return -1;
    const uint32_t P = o->px, M = o->merge, H = v->hidden, PP = o->patch.cols;
    const uint32_t ph = rh / P, pw = rw / P, n = ph * pw;

    /* 1. the pixels the tower sees, resampled once from the ones sent, and
     * their digest */
    size_t pixels = pn_size_mul(rw, rh, "resized image");
    uint8_t *px = pn_alloc(pn_size_mul(pixels, 3, "resized image"));
    pn_image_resize(img->rgb, img->w, img->h, px, rw, rh);
    out->digest = pn_image_digest(px, rw, rh);

    /* 2. normalised patches, merge-block order, (channel, frame, row,
     * column), the picture in every frame */
    float *patches = pn_vit_patches(px, rw, rh, P, M, o->frames, o->norm);
    free(px);
    if (pn_vision_tap) pn_vision_tap("patches", patches, n, PP);

    /* 3. the embedding: the patch linear, no bias, then the norm */
    pn_ctx *c = pn_vision_ctx(v, n);
    size_t x_values = pn_size_mul(n, H, "vision activations");
    float *X = pn_alloc(pn_size_mul(x_values, sizeof(float), "vision activations"));
    pn_vit_embed(c, X, patches, n, &o->patch, NULL);
    free(patches);
    pn_rmsnorm(c, X, X, &o->embed_norm, n, H);
    if (pn_vision_tap) pn_vision_tap("embed", X, n, H);

    /* 4. the blocks, each by its kind: the attention layers under core's
     * driver, one at a time, the conv layers here */
    float *rope = pn_vit_rope_2d(n, pw, M, v->head_dim, o->theta);
    size_t bcx_values = pn_size_mul(x_values, 3, "vision convolution inputs");
    float *bcx = pn_alloc(pn_size_mul(bcx_values, sizeof(float), "vision convolution inputs"));
    for (uint32_t l = 0; l < v->enc.n_layers; l++) {
        if (Ls[l].kind == LV3_CONV) lv3_conv_layer(v, c, l, X, n, ph, pw, bcx);
        else                        pn_vit_blocks(v, c, X, n, rope, l, l + 1);
    }
    free(bcx);
    free(rope);

    /* 5. the merger: norm every patch, read each 2 x 2 group's four rows as
     * one, fc1, GELU (the erf form, ACT2FN["gelu"]), fc2 */
    const uint32_t nt = n / (M * M);
    size_t out_values = pn_size_mul(nt, m->hidden, "vision output");
    out->rows = pn_alloc(pn_size_mul(out_values, sizeof(float), "vision output"));
    pn_vit_merge(c, v, &o->mg, X, n, M, out->rows);
    if (pn_vision_tap) pn_vision_tap("merged", out->rows, nt, m->hidden);
    out->n = nt;
    out->gh = gh;
    out->gw = gw;
    free(X);
    pn_ctx_release(c);
    return 0;
}

const pn_vision_arch pn_vision_lfm3 = { &lv3_block, lv3_bind, pn_vit_smart_grid, lv3_encode };
