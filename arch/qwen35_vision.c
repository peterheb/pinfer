/* Qwen3.5's vision tower: the two ends around core/vision.c's block stack.
 *
 *   pixels  -> resized to a grid of 32-pixel cells under the image-token
 *              budget (transformers' smart_resize, Pillow's bicubic), each
 *              channel normalised, cut into 16 x 16 patches;
 *   patches -> a linear embedding, plus a learned 48 x 48 position table
 *              resampled to the patch grid;
 *   blocks  -> the shared pre-norm stack, with a 2D rotation inside
 *              attention;
 *   merger  -> each 2 x 2 group of patches, normed, concatenated into one
 *              row four times as wide, and through a GELU MLP to the text
 *              model's width. One row per group is one image token.
 *
 * North-Micro-Vision carries this tower with one thing more, Qwen3-VL's
 * DeepStack: three more mergers, each over the patches as they stand after
 * one block part way up - 8, 16 and 24 of 27 - with its norm over the merged
 * row rather than each patch. What they make is three more sets of rows per
 * image, which the text model adds after its first three layers
 * (core/forward.c, image_deep). Their count is image.deep, the text half's,
 * and where each reads is v.deep<k>.after; a file without them (Qwen3.5) is
 * the tower it was.
 *
 * Every step is the definition in tools/pinfer_tools/ref_qwen35_vision.py,
 * which is held to transformers' Qwen3_5VisionModel (tests/visionenc.py has
 * the numbers); what is easy to get wrong is said there once, and the places
 * it lands are pointed at here.
 *
 * The patch order is merge-block major: patches come in 2 x 2 groups, each
 * group's four in raster order and the groups in raster order. The merger
 * reads four consecutive rows as one, which is only right in this order, so
 * the position embedding and the rotary angles are both laid out in it too
 * (pn_vit_patch_rc, core/vision.c, is the one place the order is decoded). The patch
 * embedding was a Conv3d over two frames of one image; the converter summed
 * its two temporal slices into one 2D kernel, which is exact, so a patch is
 * 3 * 16 * 16 values in (channel, row, column) order.
 *
 * Nothing here knows the 0.8B's widths: every one is a v.* param, which is
 * how the 2B, 4B and 9B (24-27 blocks, 1024-1152 wide) load the same file.
 */
#include "pinfer.h"
#include "vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* DeepStack mergers a tower may carry; North has 3 */
#define QV_MAX_DEEP 8

typedef struct {
    pn_tensor patch, patch_b, pos;
    pn_vit_merger mg;
    pn_vit_merger deep[QV_MAX_DEEP];
    uint32_t after[QV_MAX_DEEP];  /* DeepStack merger k reads the patches after this block */
    uint32_t px, merge, side;     /* patch pixels, merge factor, position table side */
    float    theta;               /* the rotation's base */
    float    norm[3][256];        /* (q - 255 mean) / (255 std), per channel */
} qv_own;

static void qv_bind(pn_model *m, pn_vision *v) {
    qv_own *q = pn_alloc(sizeof *q);
    q->px    = pn_param_u32(m, "v.patch");
    q->merge = pn_param_u32(m, "v.merge");
    q->side  = pn_param_u32(m, "v.pos_side");
    q->theta = pn_param_f32(m, "v.rope_theta");
    if (!q->px || !q->merge || !q->side || !(q->theta > 0.0f))
        pn_die("%s: invalid vision patch, merge, position or rope geometry", m->hdr.name);
    uint32_t px2 = pn_u32_mul(m, q->px, q->px, "vision patch area");
    uint32_t patch_cols = pn_u32_mul(m, 3, px2, "vision patch width");
    uint32_t pos_rows = pn_u32_mul(m, q->side, q->side, "vision position rows");
    q->patch = pn_bind_matrix(m, "v.patch", v->hidden, patch_cols);
    q->patch_b = pn_bind_vector(m, "v.patch_b", v->hidden);
    q->pos = pn_bind_f32_matrix(m, "v.pos", pos_rows, v->hidden);
    pn_vit_bind_merger(m, v, &q->mg, q->merge);
    if (m->img_deep > QV_MAX_DEEP)
        pn_die("%s: %u DeepStack mergers, this build holds %u", m->hdr.name,
               m->img_deep, QV_MAX_DEEP);
    for (uint32_t k = 0; k < m->img_deep; k++) {
        char key[32];
        snprintf(key, sizeof key, "v.deep%u.after", k);
        q->after[k] = pn_param_u32(m, key);
        if (q->after[k] >= v->enc.n_layers || (k && q->after[k] <= q->after[k - 1]))
            pn_die("%s: DeepStack merger %u reads after block %u of %u, out of order",
                   m->hdr.name, k, q->after[k], v->enc.n_layers);
        pn_vit_bind_deep(m, v, &q->deep[k], q->merge, k);
    }
    if (v->head_dim % 4)
        pn_die("%s: a %u-lane vision head does not split into two rotary axes",
               m->hdr.name, v->head_dim);
    pn_vit_norm_table(m, q->norm);
    v->enc.widest = pn_max_u32(v->enc.widest, q->patch.cols);
    v->multiple = pn_u32_mul(m, q->px, q->merge, "vision input multiple");
    v->resize = "smart_resize";
    v->own = q;
}

static int qv_grid(const pn_model *m, uint32_t w, uint32_t h, uint32_t *rw, uint32_t *rh,
                   uint32_t *gh, uint32_t *gw) {
    const pn_vision *v = m->vision;
    const qv_own *q = v->own;
    uint32_t f = q->px * q->merge;
    uint64_t cell = (uint64_t)f * f;
    if (pn_smart_resize(h, w, f, v->min_tokens * cell, pn_vision_budget(m) * cell, rh, rw))
        return -1;
    *gh = *rh / f;
    *gw = *rw / f;
    return 0;
}

/* The learned side x side table resampled to a ph x pw patch grid, bilinear
 * with align_corners, in float32 as transformers computes it: the source
 * coordinate i * (side - 1) / (n - 1), the two taps either side of it and a
 * hat weight each, the four products of a row's and a column's. */
typedef struct {
    const qv_own *q; float *X; uint32_t ph, pw, H;
} pos_job;

static void pos_axis(uint32_t i, uint32_t n, uint32_t side, uint32_t *t, float *w) {
    float src = ((float)i * (float)(side - 1)) / (float)(n > 1 ? n - 1 : 1);
    float fl = floorf(src);
    for (int k = 0; k < 2; k++) {
        float d = fabsf(src - fl - (float)k), wt = 1.0f - d;
        int64_t tap = (int64_t)fl + k;
        t[k] = (uint32_t)(tap < 0 ? 0 : tap > side - 1 ? side - 1 : tap);
        w[k] = wt > 0 ? wt : 0;
    }
}

static void pos_rows(void *ud, uint32_t i0, uint32_t i1) {
    pos_job *j = ud;
    const qv_own *q = j->q;
    const float *tab = q->pos.data;
    for (uint32_t i = i0; i < i1; i++) {
        uint32_t r, c, th[2], tw[2];
        float wh[2], ww[2];
        pn_vit_patch_rc(i, j->pw, q->merge, &r, &c);
        pos_axis(r, j->ph, q->side, th, wh);
        pos_axis(c, j->pw, q->side, tw, ww);
        float *x = j->X + (size_t)i * j->H;
        for (uint32_t d = 0; d < j->H; d++) {
            float s = 0;
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 2; b++)
                    s += tab[(size_t)(th[a] * q->side + tw[b]) * j->H + d] * (wh[a] * ww[b]);
            x[d] += s;
        }
    }
}

/* The 2D rotation as a pn_rope table, [n][hd]: of a head's hd/2 rotation
 * pairs, the first half turn by the patch's row and the second by its
 * column, both through the same hd/4 frequencies at `theta` over a
 * dimension of hd/2. The angle in float32, its cosine and sine in double:
 * numpy gets the same bits that way, and both are within an ulp of
 * transformers' float32 ones. */
static float *qv_rope(const qv_own *q, uint32_t n, uint32_t pw, uint32_t hd) {
    uint32_t half = hd / 2, quarter = hd / 4;
    size_t values = pn_size_mul(n, hd, "vision rope table");
    float *tab = pn_alloc(pn_size_mul(values, sizeof(float), "vision rope table"));
    float inv[PN_MAX_HEAD_DIM / 4];
    for (uint32_t k = 0; k < quarter; k++)
        inv[k] = (float)(1.0 / pow((double)q->theta, (double)(2 * k) / (double)half));
    for (uint32_t i = 0; i < n; i++) {
        uint32_t r, c;
        pn_vit_patch_rc(i, pw, q->merge, &r, &c);
        float *row = tab + (size_t)i * hd;
        for (uint32_t k = 0; k < half; k++) {
            float ang = (float)(k < quarter ? r : c) * inv[k % quarter];
            row[k] = (float)cos((double)ang);
            row[half + k] = (float)sin((double)ang);
        }
    }
    return tab;
}

static int qv_encode(pn_model *m, const pn_image *img, pn_image_embeds *out) {
    pn_vision *v = m->vision;
    const qv_own *q = v->own;
    uint32_t rw, rh, gh, gw;
    if (qv_grid(m, img->w, img->h, &rw, &rh, &gh, &gw)) return -1;
    if (v->head_dim > PN_MAX_HEAD_DIM) pn_die("vision head %u", v->head_dim);
    const uint32_t P = q->px, M = q->merge, H = v->hidden, PP = q->patch.cols;
    const uint32_t ph = rh / P, pw = rw / P, n = ph * pw;

    /* 1. the pixels the tower sees, and their digest */
    size_t pixels = pn_size_mul(rw, rh, "resized image");
    uint8_t *px = pn_alloc(pn_size_mul(pixels, 3, "resized image"));
    pn_image_resize(img->rgb, img->w, img->h, px, rw, rh);
    out->digest = pn_image_digest(px, rw, rh);

    /* 2. normalised patches, merge-block order, (channel, row, column) */
    float *patches = pn_vit_patches(px, rw, rh, P, M, q->norm);
    free(px);
    if (pn_vision_tap) pn_vision_tap("patches", patches, n, PP);

    /* 3. the embedding: patches through the linear, plus the position */
    pn_ctx *c = pn_vision_ctx(v, n);
    size_t x_values = pn_size_mul(n, H, "vision activations");
    float *X = pn_alloc(pn_size_mul(x_values, sizeof(float), "vision activations"));
    pn_vit_embed(c, X, patches, n, &q->patch, &q->patch_b);
    free(patches);
    pos_job pj = { q, X, ph, pw, H };
    pn_parallel_for(n, n * H * 8, pos_rows, &pj);
    pn_act_drop(c);
    if (pn_vision_tap) pn_vision_tap("embed", X, n, H);

    /* 4. the blocks, stopping after block after[k] for DeepStack's merger
     * k, which reads the patches there and leaves them for the blocks above */
    const uint32_t nt = n / (M * M);
    size_t out_values = pn_size_mul(nt, m->hidden, "vision output");
    size_t out_bytes = pn_size_mul(out_values, sizeof(float), "vision output");
    float *rope = qv_rope(q, n, pw, v->head_dim);
    if (m->img_deep)
        out->deep = pn_alloc(pn_size_mul(out_bytes, m->img_deep, "DeepStack rows"));
    out->n_deep = m->img_deep;
    uint32_t l = 0;
    for (uint32_t k = 0; k < m->img_deep; k++) {
        pn_vit_blocks(v, c, X, n, rope, l, q->after[k] + 1);
        l = q->after[k] + 1;
        float *d = out->deep + (size_t)k * out_values;
        pn_vit_merge(c, v, &q->deep[k], X, n, M, d);
        if (pn_vision_tap) {
            char nm[16];
            snprintf(nm, sizeof nm, "deep%u", k);
            pn_vision_tap(nm, d, nt, m->hidden);
        }
    }
    pn_vit_blocks(v, c, X, n, rope, l, v->enc.n_layers);
    free(rope);

    /* 5. the merger: norm every patch, read each 2 x 2 group's four rows as
     * one, fc1, GELU (the erf form: nn.GELU() in the checkpoint), fc2 */
    out->rows = pn_alloc(out_bytes);
    pn_vit_merge(c, v, &q->mg, X, n, M, out->rows);
    if (pn_vision_tap) pn_vision_tap("merged", out->rows, nt, m->hidden);
    out->n = nt;
    out->gh = gh;
    out->gw = gw;
    free(X);
    pn_ctx_release(c);
    return 0;
}

const pn_vision_arch pn_vision_qwen35 = { &pn_vit_prenorm, qv_bind, qv_grid, qv_encode };
