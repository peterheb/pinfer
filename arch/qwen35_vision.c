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
 * Every step is the definition in tools/pinfer_tools/ref_qwen35_vision.py,
 * which is held to transformers' Qwen3_5VisionModel (tests/visionenc.py has
 * the numbers); what is easy to get wrong is said there once, and the places
 * it lands are pointed at here.
 *
 * The patch order is merge-block major: patches come in 2 x 2 groups, each
 * group's four in raster order and the groups in raster order. The merger
 * reads four consecutive rows as one, which is only right in this order, so
 * the position embedding and the rotary angles are both laid out in it too
 * (patch_rc below is the one place the order is decoded). The patch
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

typedef struct {
    pn_tensor patch, patch_b, pos;
    pn_tensor ln, ln_b, fc1, fc1_b, fc2, fc2_b;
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
    q->patch = pn_bind(m, "v.patch");   q->patch_b = pn_bind(m, "v.patch_b");
    q->pos   = pn_bind(m, "v.pos");
    q->ln    = pn_bind(m, "v.merge_ln");  q->ln_b  = pn_bind(m, "v.merge_ln_b");
    q->fc1   = pn_bind(m, "v.merge_fc1"); q->fc1_b = pn_bind(m, "v.merge_fc1_b");
    q->fc2   = pn_bind(m, "v.merge_fc2"); q->fc2_b = pn_bind(m, "v.merge_fc2_b");
    uint32_t H = v->hidden, wide = q->merge * q->merge * H;
    if (pn_param_u32(m, "v.out_hidden") != m->hidden || q->fc2.rows != m->hidden)
        pn_die("%s: the vision merger writes %u-wide rows into a %u-wide text model",
               m->hdr.name, q->fc2.rows, m->hidden);
    if (q->patch.rows != H || q->patch.cols != 3 * q->px * q->px
        || q->pos.rows != q->side * q->side || q->pos.cols != H || q->pos.type != PN_F32
        || q->fc1.cols != wide || q->fc2.cols != wide)
        pn_die("%s: the vision tower's patch, position or merger tensors are not "
               "the shapes its v.* params say", m->hdr.name);
    if (v->head_dim % 4)
        pn_die("%s: a %u-lane vision head does not split into two rotary axes",
               m->hdr.name, v->head_dim);
    /* float32 throughout, as the fast processor's fused rescale-normalise
     * computes it: for Qwen's 0.5 and 0.5 that is (q - 127.5) / 127.5, the
     * same bits in numpy */
    for (int c = 0; c < 3; c++) {
        char km[16], ks[16];
        snprintf(km, sizeof km, "v.mean%d", c);
        snprintf(ks, sizeof ks, "v.std%d", c);
        float mean = 255.0f * pn_param_f32(m, km), sd = 255.0f * pn_param_f32(m, ks);
        for (int i = 0; i < 256; i++) q->norm[c][i] = ((float)i - mean) / sd;
    }
    /* the merger's rows are the widest activation the tower has */
    v->enc.max_act = pn_max_u32(v->enc.max_act, pn_max_u32(wide, m->hidden));
    v->enc.widest  = pn_max_u32(v->enc.widest, pn_max_u32(wide, q->patch.cols));
    v->multiple = q->px * q->merge;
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

/* Patch i's row and column in a patch grid `pw` wide, merge-block order. */
static void patch_rc(uint32_t i, uint32_t pw, uint32_t M, uint32_t *r, uint32_t *c) {
    uint32_t bw = pw / M, blk = i / (M * M), in = i % (M * M);
    *r = (blk / bw) * M + in / M;
    *c = (blk % bw) * M + in % M;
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
        patch_rc(i, j->pw, q->merge, &r, &c);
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
    float *tab = pn_alloc((size_t)n * hd * sizeof(float));
    float inv[PN_MAX_HEAD_DIM / 4];
    for (uint32_t k = 0; k < quarter; k++)
        inv[k] = (float)(1.0 / pow((double)q->theta, (double)(2 * k) / (double)half));
    for (uint32_t i = 0; i < n; i++) {
        uint32_t r, c;
        patch_rc(i, pw, q->merge, &r, &c);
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
    const uint32_t P = q->px, M = q->merge, H = v->hidden, PP = 3 * P * P;
    const uint32_t ph = rh / P, pw = rw / P, n = ph * pw;

    /* 1. the pixels the tower sees, and their digest */
    uint8_t *px = pn_alloc((size_t)rw * rh * 3);
    pn_image_resize(img->rgb, img->w, img->h, px, rw, rh);
    out->digest = pn_image_digest(px, rw, rh);

    /* 2. normalised patches, merge-block order, (channel, row, column) */
    float *patches = pn_alloc((size_t)n * PP * sizeof(float));
    for (uint32_t i = 0; i < n; i++) {
        uint32_t r, c;
        patch_rc(i, pw, M, &r, &c);
        float *p = patches + (size_t)i * PP;
        for (uint32_t y = 0; y < P; y++) {
            const uint8_t *s = px + ((size_t)(r * P + y) * rw + c * P) * 3;
            for (uint32_t x = 0; x < P; x++)
                for (uint32_t ch = 0; ch < 3; ch++)
                    p[(ch * P + y) * P + x] = q->norm[ch][s[3 * x + ch]];
        }
    }
    free(px);
    if (pn_vision_tap) pn_vision_tap("patches", patches, n, PP);

    /* 3. the embedding: patches through the linear, plus the position */
    pn_ctx *c = pn_vision_ctx(v, n);
    float *X = pn_alloc((size_t)n * H * sizeof(float));
    for (uint32_t p0 = 0; p0 < n; p0 += c->chunk) {
        uint32_t T = n - p0 < c->chunk ? n - p0 : c->chunk;
        pn_matmul(c, X + (size_t)p0 * H, patches + (size_t)p0 * PP, &q->patch, T);
        pn_add_bias(c, X + (size_t)p0 * H, &q->patch_b, T);
    }
    free(patches);
    pos_job pj = { q, X, ph, pw, H };
    pn_parallel_for(n, n * H * 8, pos_rows, &pj);
    pn_act_drop(c);
    if (pn_vision_tap) pn_vision_tap("embed", X, n, H);

    /* 4. the blocks */
    float *rope = qv_rope(q, n, pw, v->head_dim);
    pn_vit_forward(v, c, X, n, rope);
    free(rope);

    /* 5. the merger: norm every patch, read each 2 x 2 group's four rows as
     * one, fc1, GELU (the erf form: nn.GELU() in the checkpoint), fc2 */
    pn_layernorm(c, X, X, &q->ln, &q->ln_b, n, H, v->eps);
    const uint32_t wide = M * M * H, nt = n / (M * M);
    out->rows = malloc((size_t)nt * m->hidden * sizeof(float));
    if (!out->rows) pn_die("vision: out of memory for %u image tokens", nt);
    for (uint32_t r0 = 0; r0 < nt; r0 += c->chunk) {
        uint32_t T = nt - r0 < c->chunk ? nt - r0 : c->chunk;
        float *o = out->rows + (size_t)r0 * m->hidden;
        pn_matmul(c, c->s[0], X + (size_t)r0 * wide, &q->fc1, T);
        pn_add_bias(c, c->s[0], &q->fc1_b, T);
        pn_gelu(c, c->s[0], (size_t)T * wide);
        pn_matmul(c, o, c->s[0], &q->fc2, T);
        pn_add_bias(c, o, &q->fc2_b, T);
    }
    if (pn_vision_tap) pn_vision_tap("merged", out->rows, nt, m->hidden);
    out->n = nt;
    out->gh = gh;
    out->gw = gw;
    free(X);
    pn_ctx_release(c);
    return 0;
}

const pn_vision_arch pn_vision_qwen35 = { &pn_vit_prenorm, qv_bind, qv_grid, qv_encode };
