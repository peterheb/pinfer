/* Gemma 4's vision tower: its block, and the two ends around core/vision.c's
 * driver. Gemma 4 E2B and E4B carry the same tower (the checkpoints' 658
 * tower tensors are the same bytes); EmbeddingGemma 2 carries one of the
 * same shape without the clamps.
 *
 *   pixels  -> resized, aspect kept, to the budget's pixel count with both
 *              sides floored to a multiple of 48 (Pillow's bicubic), each
 *              value 2 * (q / 255 - 0.5), cut into 16 x 16 patches;
 *   patches -> a linear embedding, plus a learned row for the patch's
 *              column and another for its row;
 *   blocks  -> Gemma's block (below), with a 2D rotation inside attention;
 *   pooler  -> each 3 x 3 cell of patches averaged into one row, times
 *              sqrt(hidden), RMS-normed with no weight and projected to the
 *              text model's width. One row per cell is one image token.
 *
 * Every step is the definition in tools/pinfer_tools/ref_gemma4_vision.py,
 * which is held to transformers' Gemma4VisionModel and
 * Gemma4MultimodalEmbedder (tests/visionenc.py has the numbers).
 *
 * The block is the Gemma text block's shape without what makes that one a
 * decoder (arch/gemma4.c: the per-layer embedding, the shared caches, the
 * layer scalar), and with one thing it does not have:
 *
 *   x += post_attn_norm(o(attn(q_norm q, k_norm k, v_norm v))),  q, k, v of attn_norm(x)
 *   x += post_ffn_norm(down(gelu_tanh(gate h) * up h)),          h = ffn_norm(x)
 *
 * and in E2B and E4B every one of the seven linears is "clipped": its input
 * clamped to a learned [lo, hi] before the matmul and its output to another
 * after it, four numbers per linear (v.l<N>.<linear>_clip). They are tight
 * - block 0's q, k and v read an input clamped to +-6.4, its MLP's to
 * +-2.4 - so they change what the tower computes and are part of it. q, k
 * and v read the same input under the same clamp, as gate and up do, so the
 * input is clamped once for each group (bind checks the numbers agree).
 *
 * What the converter did so this file never sees it: q_norm carries
 * sqrt(head_dim), because Gemma's attention logit has no 1 / sqrt(head_dim)
 * and core's has; and the lanes of q and k are permuted (gemma_rope_lanes in
 * the reference) so that transformers' two half-head rotations, by the
 * column and then by the row, are core's one split-half rotation with the
 * first quarter of the frequencies turning by the column and the second by
 * the row. v's norm has no weight; it is a norm against ones, made here.
 *
 * The position table holds the first v.pos_size rows of each axis, which is
 * every row an image under 1120 tokens - transformers' largest budget - can
 * reach: a side is at most three patches per token of the budget. So the
 * budget is capped at v.pos_size / 3 (gv_grid).
 */
#include "pinfer.h"
#include "vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CQ, CK, CV, CO, CGATE, CUP, CDOWN, N_LINEAR };
static const char *const linear_name[N_LINEAR] = { "q", "k", "v", "o", "gate", "up", "down" };

typedef struct {
    pn_tensor attn_norm, q_norm, k_norm, post_attn_norm, ffn_norm, post_ffn_norm;
    pn_tensor w[N_LINEAR];
    float     clip[N_LINEAR][4];       /* input lo, hi; output lo, hi */
} gv_layer;

typedef struct {
    pn_tensor patch, pos, proj;
    uint32_t  px, pool, pos_size;      /* patch pixels, pool side, table rows per axis */
    float     theta;
    int       clipped;                 /* the tower has v.l<N>.*_clip */
    float     norm[256];               /* 2 * (q / 255 - 0.5), as the processor and model round it */
    float    *ones;                    /* [max(hidden, head_dim)] the weight of a weightless norm */
    pn_tensor ones_head, ones_hidden;
} gv_own;

/* ---------------------------------------------------------- the block -- */

static gv_own *own_of(const pn_vision *v) { return v->own; }

static void gv_block_bind(pn_model *m, pn_vision *v) {
    uint32_t L = v->enc.n_layers, H = v->hidden, I = v->intermediate;
    gv_layer *Ls = pn_alloc(pn_size_mul(L, sizeof(gv_layer), "Gemma vision layers"));
    char nm[32];
    snprintf(nm, sizeof nm, "v.l0.q_clip");
    int clipped = pn_has_tensor(m, nm);
    if (v->act != PN_ACT_GELU_TANH)
        pn_die("%s: Gemma's vision MLP is GELU-tanh; v.act says %u", m->hdr.name, v->act);
    if (v->n_kv_heads != v->n_heads)
        pn_die("%s: Gemma's vision attention has a key/value head a query head, not %u over %u",
               m->hdr.name, v->n_heads, v->n_kv_heads);
    for (uint32_t l = 0; l < L; l++) {
        gv_layer *y = &Ls[l];
        y->attn_norm      = pn_vision_bind_layer_vector(m, l, "attn_norm", H);
        y->q_norm         = pn_vision_bind_layer_vector(m, l, "q_norm", v->head_dim);
        y->k_norm         = pn_vision_bind_layer_vector(m, l, "k_norm", v->head_dim);
        y->post_attn_norm = pn_vision_bind_layer_vector(m, l, "post_attn_norm", H);
        y->ffn_norm       = pn_vision_bind_layer_vector(m, l, "ffn_norm", H);
        y->post_ffn_norm  = pn_vision_bind_layer_vector(m, l, "post_ffn_norm", H);
        for (int i = 0; i < N_LINEAR; i++) {
            uint32_t rows = i == CGATE || i == CUP ? I : H;
            uint32_t cols = i == CDOWN ? I : H;
            y->w[i] = pn_vision_bind_layer_matrix(m, l, linear_name[i], rows, cols);
            if (!clipped) continue;
            snprintf(nm, sizeof nm, "%s_clip", linear_name[i]);
            pn_tensor t = pn_vision_bind_layer_vector(m, l, nm, 4);
            memcpy(y->clip[i], t.data, sizeof y->clip[i]);
        }
        if (clipped && (memcmp(y->clip[CK], y->clip[CQ], 2 * sizeof(float))
                        || memcmp(y->clip[CV], y->clip[CQ], 2 * sizeof(float))
                        || memcmp(y->clip[CUP], y->clip[CGATE], 2 * sizeof(float))))
            pn_die("%s: vision block %u clamps one input two ways", m->hdr.name, l);
    }
    v->layers = Ls;
    v->enc.main_type = Ls[0].w[CGATE].type;
    /* bound here rather than in gv_bind, which runs after: the block needs
     * the weightless norms and the clip flag */
    uint32_t wide = pn_max_u32(H, v->head_dim);
    size_t ones = pn_size_mul(wide, sizeof(float), "Gemma vision norm weights");
    gv_own *g = pn_alloc(pn_size_add(sizeof *g, ones, "Gemma vision state"));
    g->clipped = clipped;
    g->ones = (float *)(g + 1);
    for (uint32_t i = 0; i < wide; i++) g->ones[i] = 1.0f;
    g->ones_head   = (pn_tensor){ .data = g->ones, .type = PN_F32, .rows = 1, .cols = v->head_dim };
    g->ones_hidden = (pn_tensor){ .data = g->ones, .type = PN_F32, .rows = 1, .cols = H };
    v->own = g;
}

/* x's n values clamped to linear i's input range, or to its output range */
static void clip_in(pn_ctx *c, const gv_own *g, const gv_layer *L, int i, float *x, size_t n) {
    if (g->clipped) pn_clamp(c, x, L->clip[i][0], L->clip[i][1], n);
}
static void clip_out(pn_ctx *c, const gv_own *g, const gv_layer *L, int i, float *x, size_t n) {
    if (g->clipped) pn_clamp(c, x, L->clip[i][2], L->clip[i][3], n);
}

static void gv_qkv(const pn_vision *v, pn_ctx *c, uint32_t l, const float *x, uint32_t T,
                   float *q, float *k, float *val) {
    const gv_layer *L = (const gv_layer *)v->layers + l;
    const gv_own *g = own_of(v);
    const uint32_t H = v->hidden, nh = v->n_heads, hd = v->head_dim;
    pn_rmsnorm(c, c->xn, x, &L->attn_norm, T, H);
    clip_in(c, g, L, CQ, c->xn, (size_t)T * H);          /* k's and v's too */
    pn_matmul(c, q, c->xn, &L->w[CQ], T);
    pn_matmul(c, k, c->xn, &L->w[CK], T);
    pn_matmul(c, val, c->xn, &L->w[CV], T);
    clip_out(c, g, L, CQ, q, (size_t)T * H);
    clip_out(c, g, L, CK, k, (size_t)T * H);
    clip_out(c, g, L, CV, val, (size_t)T * H);
    pn_rmsnorm(c, q, q, &L->q_norm, T * nh, hd);
    pn_rmsnorm(c, k, k, &L->k_norm, T * nh, hd);
    pn_rmsnorm(c, val, val, &g->ones_head, T * nh, hd);
}

static void gv_rest(const pn_vision *v, pn_ctx *c, uint32_t l, float *x, float *att,
                    uint32_t T) {
    const gv_layer *L = (const gv_layer *)v->layers + l;
    const gv_own *g = own_of(v);
    const uint32_t H = v->hidden;
    const size_t TH = (size_t)T * H, TI = (size_t)T * v->intermediate;
    float *gate = c->s[4], *up = c->s[5];
    clip_in(c, g, L, CO, att, TH);
    pn_matmul(c, c->xn, att, &L->w[CO], T);
    clip_out(c, g, L, CO, c->xn, TH);
    pn_rmsnorm(c, c->xn, c->xn, &L->post_attn_norm, T, H);
    pn_add(c, x, c->xn, TH);

    pn_rmsnorm(c, c->xn, x, &L->ffn_norm, T, H);
    clip_in(c, g, L, CGATE, c->xn, TH);                  /* up's too */
    pn_matmul(c, gate, c->xn, &L->w[CGATE], T);
    pn_matmul(c, up, c->xn, &L->w[CUP], T);
    clip_out(c, g, L, CGATE, gate, TI);
    clip_out(c, g, L, CUP, up, TI);
    pn_geglu_tanh(c, gate, up, TI);
    clip_in(c, g, L, CDOWN, gate, TI);
    pn_matmul(c, c->xn, gate, &L->w[CDOWN], T);
    clip_out(c, g, L, CDOWN, c->xn, TH);
    pn_rmsnorm(c, c->xn, c->xn, &L->post_ffn_norm, T, H);
    pn_add(c, x, c->xn, TH);
}

static const pn_vit_block gv_block = { gv_block_bind, gv_qkv, gv_rest };

/* ----------------------------------------------------------- the ends -- */

static void gv_bind(pn_model *m, pn_vision *v) {
    gv_own *g = v->own;
    uint32_t H = v->hidden;
    g->px       = pn_param_u32(m, "v.patch");
    g->pool     = pn_param_u32(m, "v.pool");
    g->pos_size = pn_param_u32(m, "v.pos_size");
    g->theta    = pn_param_f32(m, "v.rope_theta");
    if (!g->px || !g->pool || !g->pos_size || !(g->theta > 0.0f))
        pn_die("%s: invalid vision patch, pool, position or rope geometry", m->hdr.name);
    uint32_t px2 = pn_u32_mul(m, g->px, g->px, "vision patch area");
    uint32_t patch_cols = pn_u32_mul(m, 3, px2, "vision patch width");
    uint32_t pos_rows = pn_u32_mul(m, 2, g->pos_size, "vision position rows");
    g->patch = pn_bind_matrix(m, "v.patch", H, patch_cols);
    g->pos   = pn_bind_f32_matrix(m, "v.pos", pos_rows, H);
    g->proj  = pn_bind_matrix(m, "v.proj", m->hidden, H);
    if (pn_param_u32(m, "v.out_hidden") != m->hidden)
        pn_die("%s: the vision projection writes %u-wide rows into a %u-wide text model",
               m->hdr.name, g->proj.rows, m->hidden);
    if (v->head_dim % 4)
        pn_die("%s: a %u-lane vision head does not split into two rotary axes",
               m->hdr.name, v->head_dim);
    /* the processor's rescale is q * (1/255) in double, kept as float32;
     * the model's patch embedder then takes 2 * (x - 0.5) in float32 */
    for (int i = 0; i < 256; i++) {
        float x = (float)((double)i * (1.0 / 255.0));
        g->norm[i] = 2.0f * (x - 0.5f);
    }
    v->enc.widest = pn_max_u32(v->enc.widest, g->patch.cols);
    v->multiple = pn_u32_mul(m, g->px, g->pool, "vision input multiple");
    v->resize = "aspect_ratio_preserving";
}

/* transformers' get_aspect_ratio_preserving_size, in the order it computes
 * it: the factor that brings the area to the budget's, each side scaled by
 * it and floored to a multiple of `side`; a side that floors to nothing
 * gets one cell, and the other its own aspect in cells, capped. */
static int gv_grid(const pn_model *m, uint32_t w, uint32_t h, uint32_t *rw, uint32_t *rh,
                   uint32_t *gh, uint32_t *gw) {
    const pn_vision *v = m->vision;
    const gv_own *g = v->own;
    uint32_t budget = pn_vision_budget(m), side = g->px * g->pool;
    if (budget > g->pos_size / 3) {
        fprintf(stderr, "pinfer: %u image tokens is past this tower's %u (its position "
                "table covers %u patches a side)\n", budget, g->pos_size / 3, g->pos_size);
        return -1;
    }
    uint64_t max_patches = (uint64_t)budget * g->pool * g->pool;
    double target_px = (double)(max_patches * g->px * g->px);
    double factor = sqrt(target_px / ((double)h * (double)w));
    uint64_t th = (uint64_t)floor(factor * h / side) * side;
    uint64_t tw = (uint64_t)floor(factor * w / side) * side;
    uint64_t max_side = (max_patches / (g->pool * g->pool)) * side;
    if (!th && !tw) {
        fprintf(stderr, "pinfer: a %ux%u image resizes to nothing\n", w, h);
        return -1;
    }
    if (!th) { th = side; tw = (uint64_t)(w / h) * side; if (tw > max_side) tw = max_side; }
    else if (!tw) { tw = side; th = (uint64_t)(h / w) * side; if (th > max_side) th = max_side; }
    if ((double)(th * tw) > target_px) {
        fprintf(stderr, "pinfer: a %ux%u image resizes past its budget\n", w, h);
        return -1;
    }
    *rh = (uint32_t)th;
    *rw = (uint32_t)tw;
    *gh = *rh / side;
    *gw = *rw / side;
    return 0;
}

/* The 2D rotation as a pn_rope table, [n][hd], raster order: of a head's
 * hd/2 rotation pairs, the first half turn by the patch's column and the
 * second by its row, both through the same hd/4 frequencies at `theta` over
 * a dimension of hd/2. The angle in float32, its cosine and sine in double,
 * as arch/qwen35_vision.c's table, and for the same reason. */
static float *gv_rope(const gv_own *g, uint32_t n, uint32_t pw, uint32_t hd) {
    uint32_t half = hd / 2, quarter = hd / 4;
    size_t values = pn_size_mul(n, hd, "vision rope table");
    float *tab = pn_alloc(pn_size_mul(values, sizeof(float), "vision rope table"));
    float inv[PN_MAX_HEAD_DIM / 4];
    for (uint32_t k = 0; k < quarter; k++)
        inv[k] = (float)(1.0 / pow((double)g->theta, (double)(2 * k) / (double)half));
    for (uint32_t i = 0; i < n; i++) {
        uint32_t r = i / pw, col = i % pw;
        float *row = tab + (size_t)i * hd;
        for (uint32_t k = 0; k < half; k++) {
            float ang = (float)(k < quarter ? col : r) * inv[k % quarter];
            row[k] = (float)cos((double)ang);
            row[half + k] = (float)sin((double)ang);
        }
    }
    return tab;
}

static int gv_encode(pn_model *m, const pn_image *img, pn_image_embeds *out) {
    pn_vision *v = m->vision;
    const gv_own *g = v->own;
    /* the grid of the size it is read at, a small page's enlarged */
    uint32_t w, h, rw, rh, gh, gw;
    pn_image_read_size(img, &w, &h);
    if (gv_grid(m, w, h, &rw, &rh, &gh, &gw)) return -1;
    if (v->head_dim > PN_MAX_HEAD_DIM) pn_die("vision head %u", v->head_dim);
    const uint32_t P = g->px, K = g->pool, H = v->hidden, PP = g->patch.cols;
    const uint32_t ph = rh / P, pw = rw / P, n = ph * pw;

    /* 1. the pixels the tower sees, resampled once from the ones sent, and
     * their digest */
    size_t pixels = pn_size_mul(rw, rh, "resized image");
    uint8_t *px = pn_alloc(pn_size_mul(pixels, 3, "resized image"));
    pn_image_resize(img->rgb, img->w, img->h, px, rw, rh);
    out->digest = pn_image_digest(px, rw, rh);

    /* 2. the patches, raster order, each its pixels in raster order with
     * their three channels together: a row of a patch is a run of bytes */
    size_t patch_values = pn_size_mul(n, PP, "vision patches");
    float *patches = pn_alloc(pn_size_mul(patch_values, sizeof(float), "vision patches"));
    for (uint32_t i = 0; i < n; i++) {
        uint32_t r = i / pw, c = i % pw;
        float *p = patches + (size_t)i * PP;
        for (uint32_t y = 0; y < P; y++) {
            const uint8_t *s = px + ((size_t)(r * P + y) * rw + c * P) * 3;
            for (uint32_t k = 0; k < 3 * P; k++) p[y * 3 * P + k] = g->norm[s[k]];
        }
    }
    free(px);
    if (pn_vision_tap) pn_vision_tap("patches", patches, n, PP);

    /* 3. the embedding: patches through the linear, plus the column's row
     * of the table and the row's */
    pn_ctx *c = pn_vision_ctx(v, n);
    size_t x_values = pn_size_mul(n, H, "vision activations");
    float *X = pn_alloc(pn_size_mul(x_values, sizeof(float), "vision activations"));
    for (uint32_t p0 = 0; p0 < n; p0 += c->chunk) {
        uint32_t T = n - p0 < c->chunk ? n - p0 : c->chunk;
        pn_matmul(c, X + (size_t)p0 * H, patches + (size_t)p0 * PP, &g->patch, T);
    }
    free(patches);
    pn_act_drop(c);
    const float *tab = g->pos.data;
    for (uint32_t i = 0; i < n; i++) {
        const float *ex = tab + (size_t)(i % pw) * H, *ey = tab + (size_t)(g->pos_size + i / pw) * H;
        float *x = X + (size_t)i * H;
        for (uint32_t d = 0; d < H; d++) x[d] += ex[d] + ey[d];
    }
    if (pn_vision_tap) pn_vision_tap("embed", X, n, H);

    /* 4. the blocks */
    float *rope = gv_rope(g, n, pw, v->head_dim);
    pn_vit_forward(v, c, X, n, rope);
    free(rope);

    /* 5. the pooler: each K x K cell's mean, cells in raster order, times
     * sqrt(hidden) */
    const uint32_t nt = gh * gw;
    const float inv = 1.0f / (float)(K * K), root = (float)sqrt((double)H);
    size_t pooled_values = pn_size_mul(nt, H, "pooled vision activations");
    float *pooled = pn_alloc(pn_size_mul(pooled_values, sizeof(float),
                                         "pooled vision activations"));
    for (uint32_t t = 0; t < nt; t++) {
        uint32_t cy = t / gw, cx = t % gw;
        float *o = pooled + (size_t)t * H;
        for (uint32_t dy = 0; dy < K; dy++)
            for (uint32_t dx = 0; dx < K; dx++) {
                const float *x = X + ((size_t)(cy * K + dy) * pw + cx * K + dx) * H;
                for (uint32_t d = 0; d < H; d++) o[d] += x[d] * inv;
            }
        for (uint32_t d = 0; d < H; d++) o[d] *= root;
    }
    free(X);
    if (pn_vision_tap) pn_vision_tap("pooled", pooled, nt, H);

    /* 6. to the text model: a norm with no weight, then the projection */
    pn_rmsnorm(c, pooled, pooled, &g->ones_hidden, nt, H);
    size_t out_values = pn_size_mul(nt, m->hidden, "vision output");
    out->rows = pn_alloc(pn_size_mul(out_values, sizeof(float), "vision output"));
    for (uint32_t r0 = 0; r0 < nt; r0 += c->chunk) {
        uint32_t T = nt - r0 < c->chunk ? nt - r0 : c->chunk;
        pn_matmul(c, out->rows + (size_t)r0 * m->hidden, pooled + (size_t)r0 * H, &g->proj, T);
    }
    free(pooled);
    if (pn_vision_tap) pn_vision_tap("merged", out->rows, nt, m->hidden);
    out->n = nt;
    out->gh = gh;
    out->gw = gw;
    pn_ctx_release(c);
    return 0;
}

const pn_vision_arch pn_vision_gemma4 = { &gv_block, gv_bind, gv_grid, gv_encode };
