/* LFM2.5-VL's vision tower: a SigLIP2 NaFlex encoder and LFM2-VL's
 * projector, around core/vision.c's block stack. The 450M carries SigLIP2's
 * 86M base (12 blocks of 768), the 1.6B and 3B the 400M so400m (27 of 1152),
 * each its own weights.
 *
 *   pixels  -> one picture resized to a grid of 32-pixel cells under the
 *              image-token budget, or a large one cut into 512 x 512 tiles
 *              beside the whole of it as a thumbnail (below); each value
 *              (q - 127.5) / 127.5, cut into 16 x 16 patches;
 *   patches -> a linear embedding, plus a learned 16 x 16 position table
 *              resampled to the patch grid;
 *   blocks  -> the shared pre-norm stack, with no rotation: SigLIP's
 *              attention has no positions in it;
 *   merger  -> SigLIP's post-layernorm on every patch, then each 2 x 2 group
 *              read as one row through LFM2-VL's two-layer GELU projector to
 *              the text model's width. One row per group is one image token.
 *
 * That is Qwen3.5's tower without the rotation, and the two share their ends
 * (core/vision.h: pn_vit_patches, pn_vit_embed, pn_vit_merge). Two things
 * the converter did so the shared ends fit: transformers cuts a patch as
 * (row, column, channel) and the patch embedding's columns were permuted to
 * Qwen's (channel, row, column); and the post-layernorm and the projector
 * are filed under the merger's names. The patches go through in Qwen's
 * merge-block order rather than transformers' raster order, which changes
 * nothing the model computes - the only thing in a SigLIP block that knows
 * where a patch is, is the position row added to it - and makes
 * pixel_unshuffle's 2 x 2 groups four consecutive rows.
 *
 * Every step is the definition in tools/pinfer_tools/ref_lfm2_vision.py,
 * which is held to transformers' Siglip2VisionModel and
 * Lfm2VlMultiModalProjector (tests/visionenc.py has the numbers).
 *
 * Tiles. transformers' processor tiles a picture whose rounded area is over
 * twice the 256-token crop's: a grid of 2 to 10 tiles of 512 x 512 nearest
 * its aspect, each tile 256 tokens after its own <|img_row_R_col_C|> token,
 * and then <|img_thumbnail|> and the whole picture resized as one crop. The
 * engine reaches that through the budget (v.max_tokens, --image-tokens): a
 * budget under three crops' worth never tiles, and (n + 1) crops' worth
 * allows n tiles; the checkpoint's own processor is 2816. The text half
 * places one run of rows per image (core/image.c, core/forward.c), so the
 * run here is everything between <|image_start|> and <|image_end|>: each
 * marker's row of the token table - what the text model reads at that
 * token, looked up as the forward pass looks it up - then its crop's rows.
 * The prompt holds pads at those slots and the model reads the same rows,
 * at the same positions, as it would at the markers.
 */
#include "pinfer.h"
#include "vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    pn_tensor patch, patch_b, pos;
    pn_vit_merger mg;
    uint32_t px, merge, side;          /* patch pixels, merge factor, position table side */
    uint32_t tile, min_tiles, max_tiles, crop_tokens, filter;
    float    large;                    /* tile past this many crops' area */
    int32_t  thumb_id, tile0, tile_side;
    float    norm[3][256];
} lv_own;

/* What one picture becomes: `cols` x `rows` tiles cut from a canvas of
 * that many 512s (none when cols is 0), and the one crop of tw x th - the
 * thumbnail beside the tiles, or the picture itself. n is the run's length. */
typedef struct { uint32_t cols, rows, tw, th, n; } lv_layout;

static void lv_bind(pn_model *m, pn_vision *v) {
    lv_own *o = pn_alloc(sizeof *o);
    o->px          = pn_param_u32(m, "v.patch");
    o->merge       = pn_param_u32(m, "v.merge");
    o->side        = pn_param_u32(m, "v.pos_side");
    o->tile        = pn_param_u32(m, "v.tile");
    o->min_tiles   = pn_param_u32(m, "v.min_tiles");
    o->max_tiles   = pn_param_u32(m, "v.max_tiles");
    o->crop_tokens = pn_param_u32(m, "v.thumb_tokens");
    o->filter      = pn_param_u32(m, "v.filter");
    o->large       = pn_param_f32(m, "v.large");
    uint32_t thumb = pn_param_u32(m, "image.thumb");
    uint32_t tile0 = pn_param_u32(m, "image.tile");
    uint32_t tile_side = pn_param_u32(m, "image.tile_side");
    if (thumb >= m->vocab || tile0 >= m->vocab || tile_side > INT32_MAX)
        pn_die("%s: vision layout token is outside the vocabulary", m->hdr.name);
    o->thumb_id = (int32_t)thumb;
    o->tile0 = (int32_t)tile0;
    o->tile_side = (int32_t)tile_side;
    if (!o->px || !o->merge || !o->side || !o->tile || !o->max_tiles)
        pn_die("%s: invalid vision patch, merge, position or tile geometry", m->hdr.name);
    uint32_t px2 = pn_u32_mul(m, o->px, o->px, "vision patch area");
    uint32_t patch_cols = pn_u32_mul(m, 3, px2, "vision patch width");
    uint32_t pos_rows = pn_u32_mul(m, o->side, o->side, "vision position rows");
    o->patch = pn_bind_matrix(m, "v.patch", v->hidden, patch_cols);
    o->patch_b = pn_bind_vector(m, "v.patch_b", v->hidden);
    o->pos = pn_bind_f32_matrix(m, "v.pos", pos_rows, v->hidden);
    pn_vit_bind_merger(m, v, &o->mg, o->merge);
    uint32_t f = pn_u32_mul(m, o->px, o->merge, "vision input multiple");
    if (o->min_tiles > o->max_tiles || o->max_tiles > (uint32_t)o->tile_side
        || o->tile % f || o->filter > PN_RESIZE_BILINEAR)
        pn_die("%s: a %u-pixel tile, %u tiles a side or resize %u", m->hdr.name, o->tile,
               o->max_tiles, o->filter);
    pn_vit_norm_table(m, o->norm);
    v->enc.widest = pn_max_u32(v->enc.widest, o->patch.cols);
    v->multiple = f;
    v->resize = "smart_resize";
    v->own = o;
}

/* ------------------------------------------------------------- layout -- */

/* Lfm2VlImageProcessor.smart_resize: Qwen's (core/resize.c), with each side
 * at least one cell before it is scaled and no limit on the aspect. The
 * same double expressions as Python's, in the same order. */
static void lv_smart_resize(uint32_t h, uint32_t w, uint32_t f, uint64_t min_px,
                            uint64_t max_px, uint32_t *oh, uint32_t *ow) {
    double fd = (double)f, hw = (double)h * (double)w;
    double hb = (double)(pn_round_half_even(h, f) * f), wb = (double)(pn_round_half_even(w, f) * f);
    if (hb < fd) hb = fd;
    if (wb < fd) wb = fd;
    if (hb * wb > (double)max_px) {
        double beta = sqrt(hw / (double)max_px);
        hb = floor((double)h / beta / fd) * fd;
        wb = floor((double)w / beta / fd) * fd;
        if (hb < fd) hb = fd;
        if (wb < fd) wb = fd;
    } else if (hb * wb < (double)min_px) {
        double beta = sqrt((double)min_px / hw);
        hb = ceil((double)h * beta / fd) * fd;
        wb = ceil((double)w * beta / fd) * fd;
    }
    *oh = (uint32_t)hb;
    *ow = (uint32_t)wb;
}

/* transformers' candidate grids, (cols, rows), in the order its
 * sorted(set(...), key=cols*rows) iterates them for 2 to 10 tiles: a tie
 * between grids equally near the picture's aspect goes to the later one
 * when the picture is large enough, so the order is part of the rule. A
 * smaller budget reads this list filtered to its tile count. */
static const uint8_t lv_grids[][2] = {
    {1, 2}, {2, 1}, {3, 1}, {1, 3}, {2, 2}, {4, 1}, {1, 4}, {5, 1}, {1, 5}, {1, 6},
    {6, 1}, {3, 2}, {2, 3}, {7, 1}, {1, 7}, {4, 2}, {2, 4}, {1, 8}, {8, 1}, {1, 9},
    {3, 3}, {9, 1}, {2, 5}, {5, 2}, {10, 1}, {1, 10},
};

static int lv_layout_of(const pn_model *m, uint32_t w, uint32_t h, lv_layout *L) {
    const pn_vision *v = m->vision;
    const lv_own *o = v->own;
    if (!w || !h) {
        fprintf(stderr, "pinfer: a %ux%u image has no pixels to encode\n", w, h);
        return -1;
    }
    const uint32_t B = pn_vision_budget(m), P = o->px, f = P * o->merge;
    const uint64_t cell = (uint64_t)f * f, tile_tokens = (o->tile / f) * (o->tile / f);
    /* no crop takes more than the checkpoint's max_image_tokens, the most it
     * was trained on; a larger budget buys tiles */
    uint32_t one = B < o->crop_tokens ? B : o->crop_tokens;
    lv_smart_resize(h, w, f, v->min_tokens * cell, one * cell, &L->th, &L->tw);
    uint32_t crop = (L->th / f) * (L->tw / f);
    int64_t max_tiles = (int64_t)(B / tile_tokens) - 1;
    if (max_tiles > o->max_tiles) max_tiles = o->max_tiles;
    uint64_t hb = pn_round_half_even(h, f) * f, wb = pn_round_half_even(w, f) * f;
    if (hb < P) hb = P;
    if (wb < P) wb = P;
    L->cols = L->rows = 0;
    L->n = crop;
    if (max_tiles < (int64_t)o->min_tiles
        || !((double)(hb * wb) > (double)(o->crop_tokens * cell) * o->large))
        return 0;
    /* find_closest_aspect_ratio */
    double aspect = (double)w / (double)h, best = INFINITY, area = (double)w * (double)h;
    for (size_t i = 0; i < sizeof lv_grids / sizeof lv_grids[0]; i++) {
        uint32_t gc = lv_grids[i][0], gr = lv_grids[i][1];
        if (gc * gr < o->min_tiles || gc * gr > max_tiles) continue;
        double d = fabs(aspect - (double)gc / (double)gr);
        if (d < best || (d == best && area > 0.5 * o->tile * o->tile * gc * gr)) {
            best = d;
            L->cols = gc;
            L->rows = gr;
        }
    }
    L->n = L->cols * L->rows * (uint32_t)(tile_tokens + 1) + 1 + crop;
    return 0;
}

/* One picture's run as a grid for the text half, which wants n = gh * gw:
 * the crop's merged grid, or the run as one line when it is tiled (its
 * positions are in line either way). */
static int lv_grid(const pn_model *m, uint32_t w, uint32_t h, uint32_t *rw, uint32_t *rh,
                   uint32_t *gh, uint32_t *gw) {
    const lv_own *o = m->vision->own;
    lv_layout L;
    if (lv_layout_of(m, w, h, &L)) return -1;
    uint32_t f = o->px * o->merge;
    *rw = L.cols ? L.cols * o->tile : L.tw;
    *rh = L.cols ? L.rows * o->tile : L.th;
    *gh = L.cols ? 1 : L.th / f;
    *gw = L.cols ? L.n : L.tw / f;
    return 0;
}

/* ------------------------------------------------------ the positions -- */

/* torch's antialiased bilinear interpolate (align_corners off) along one
 * axis, as a [n_out][n_in] matrix computed the way
 * _compute_indices_min_size_weights_aa computes it in float32: the scale
 * in / out, a triangle as wide as the scale when it shrinks and one cell
 * when it grows, each output's taps normalised to sum to one. */
static float *aa_weights(uint32_t n_in, uint32_t n_out) {
    size_t values = pn_size_mul(n_out, n_in, "vision interpolation weights");
    float *W = pn_alloc(pn_size_mul(values, sizeof(float),
                                    "vision interpolation weights"));
    float scale = (float)n_in / (float)n_out;
    float support = scale >= 1.0f ? scale : 1.0f, inv = scale >= 1.0f ? 1.0f / scale : 1.0f;
    for (uint32_t i = 0; i < n_out; i++) {
        float center = scale * ((float)i + 0.5f), tot = 0;
        int lo = (int)(center - support + 0.5f), hi = (int)(center + support + 0.5f);
        if (lo < 0) lo = 0;
        if (hi > (int)n_in) hi = (int)n_in;
        float *w = W + (size_t)i * n_in;
        for (int j = lo; j < hi; j++) {
            float x = fabsf(((float)j - center + 0.5f) * inv);
            w[j] = x < 1.0f ? 1.0f - x : 0.0f;
            tot += w[j];
        }
        if (tot != 0)
            for (int j = lo; j < hi; j++) w[j] /= tot;
    }
    return W;
}

/* One pass: out[i][..] = sum over taps j of in[j][..] * W[i][j], in tap
 * order, `stride` floats per index, `inner` runs of them (a row of the
 * table along the width, the whole row along the height). */
static void aa_pass(const float *in, float *out, const float *W, uint32_t n_in, uint32_t n_out,
                    uint32_t outer, uint32_t inner) {
    for (uint32_t a = 0; a < outer; a++)
        for (uint32_t i = 0; i < n_out; i++) {
            const float *w = W + (size_t)i * n_in;
            float *o = out + ((size_t)a * n_out + i) * inner;
            int first = 1;
            for (uint32_t j = 0; j < n_in; j++) {
                if (w[j] == 0) continue;
                const float *x = in + ((size_t)a * n_in + j) * inner;
                if (first) for (uint32_t d = 0; d < inner; d++) o[d] = x[d] * w[j];
                else       for (uint32_t d = 0; d < inner; d++) o[d] += x[d] * w[j];
                first = 0;
            }
        }
}

/* The side x side table at a ph x pw patch grid, [ph][pw][H]: along the
 * width, then the height, a pass skipped when its size is the table's. */
static float *lv_positions(const lv_own *o, uint32_t ph, uint32_t pw, uint32_t H) {
    const uint32_t S = o->side;
    const float *tab = o->pos.data;
    size_t row_values = pn_size_mul(S, pw, "vision position row");
    row_values = pn_size_mul(row_values, H, "vision position row");
    float *row = pn_alloc(pn_size_mul(row_values, sizeof(float), "vision position row"));
    if (pw != S) {
        float *W = aa_weights(S, pw);
        aa_pass(tab, row, W, S, pw, S, H);
        free(W);
    } else {
        memcpy(row, tab, (size_t)S * S * H * sizeof(float));
    }
    size_t out_values = pn_size_mul(ph, pw, "vision positions");
    out_values = pn_size_mul(out_values, H, "vision positions");
    float *out = pn_alloc(pn_size_mul(out_values, sizeof(float), "vision positions"));
    if (ph != S) {
        float *W = aa_weights(S, ph);
        aa_pass(row, out, W, S, ph, 1, pw * H);
        free(W);
    } else {
        memcpy(out, row, (size_t)S * pw * H * sizeof(float));
    }
    free(row);
    return out;
}

/* ------------------------------------------------------------ a crop -- */

/* One rw x rh crop through the tower and the projector into out[n / 4][hidden]. */
static void lv_crop(pn_model *m, pn_ctx *c, const uint8_t *px, uint32_t rw, uint32_t rh,
                    float *out) {
    pn_vision *v = m->vision;
    const lv_own *o = v->own;
    const uint32_t P = o->px, M = o->merge, H = v->hidden;
    const uint32_t ph = rh / P, pw = rw / P, n = ph * pw;

    float *patches = pn_vit_patches(px, rw, rh, P, M, 1, o->norm);
    if (pn_vision_tap) pn_vision_tap("patches", patches, n, 3 * P * P);
    size_t x_values = pn_size_mul(n, H, "vision activations");
    float *X = pn_alloc(pn_size_mul(x_values, sizeof(float), "vision activations"));
    pn_vit_embed(c, X, patches, n, &o->patch, &o->patch_b);
    free(patches);
    float *pos = lv_positions(o, ph, pw, H);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t r, col;
        pn_vit_patch_rc(i, pw, M, &r, &col);
        const float *p = pos + ((size_t)r * pw + col) * H;
        float *x = X + (size_t)i * H;
        for (uint32_t d = 0; d < H; d++) x[d] += p[d];
    }
    free(pos);
    pn_act_drop(c);
    if (pn_vision_tap) pn_vision_tap("embed", X, n, H);

    pn_vit_forward(v, c, X, n, NULL);
    pn_vit_merge(c, v, &o->mg, X, n, M, out);
    if (pn_vision_tap) pn_vision_tap("merged", out, n / (M * M), m->hidden);
    free(X);
}

static int lv_encode(pn_model *m, const pn_image *img, pn_image_embeds *out) {
    pn_vision *v = m->vision;
    const lv_own *o = v->own;
    /* the layout of the size it is read at, a small page's enlarged; each
     * resize below goes from the pixels sent */
    lv_layout L;
    uint32_t w, h;
    pn_image_read_size(img, &w, &h);
    if (lv_layout_of(m, w, h, &L)) return -1;
    const uint32_t T = o->tile, D = m->hidden, f = o->px * o->merge;
    const uint32_t tile_tokens = (T / f) * (T / f);
    size_t out_values = pn_size_mul(L.n, D, "vision output");
    out->rows = pn_alloc(pn_size_mul(out_values, sizeof(float), "vision output"));
    /* the most patches one crop has: a tile's, or the single crop's */
    uint32_t most = L.cols ? (T / o->px) * (T / o->px) : 0, one = (L.tw / o->px) * (L.th / o->px);
    pn_ctx *c = pn_vision_ctx(v, most > one ? most : one);
    uint64_t dig = 0xcbf29ce484222325ull;
    float *at = out->rows;
    /* the taps are the first crop's: a test reads one crop's stages */
    void (*tap)(const char *, const float *, size_t, size_t) = pn_vision_tap;

    if (L.cols) {
        uint32_t cw = L.cols * T, ch = L.rows * T;
        size_t canvas_pixels = pn_size_mul(cw, ch, "vision tile canvas");
        size_t tile_pixels = pn_size_mul(T, T, "vision tile");
        uint8_t *canvas = pn_alloc(pn_size_mul(canvas_pixels, 3, "vision tile canvas"));
        uint8_t *tile = pn_alloc(pn_size_mul(tile_pixels, 3, "vision tile"));
        pn_image_resize_filter(img->rgb, img->w, img->h, canvas, cw, ch, (int)o->filter);
        for (uint32_t r = 0; r < L.rows; r++)
            for (uint32_t col = 0; col < L.cols; col++) {
                for (uint32_t y = 0; y < T; y++)
                    memcpy(tile + (size_t)y * T * 3,
                           canvas + ((size_t)(r * T + y) * cw + col * T) * 3, (size_t)T * 3);
                dig = pn_image_digest_from(dig, tile, T, T);
                int32_t id = o->tile0 + (int32_t)r * o->tile_side + (int32_t)col;
                pn_lookup(c, at, &m->embedding, &id, 1);
                lv_crop(m, c, tile, T, T, at + D);
                at += (size_t)(tile_tokens + 1) * D;
                pn_vision_tap = NULL;
            }
        free(tile);
        free(canvas);
        pn_lookup(c, at, &m->embedding, &o->thumb_id, 1);
        at += D;
    }
    size_t pixels = pn_size_mul(L.tw, L.th, "resized image");
    uint8_t *px = pn_alloc(pn_size_mul(pixels, 3, "resized image"));
    pn_image_resize_filter(img->rgb, img->w, img->h, px, L.tw, L.th, (int)o->filter);
    dig = pn_image_digest_from(dig, px, L.tw, L.th);
    lv_crop(m, c, px, L.tw, L.th, at);
    free(px);
    pn_vision_tap = tap;
    if (pn_vision_tap) pn_vision_tap("run", out->rows, L.n, D);

    out->digest = dig;
    out->n = L.n;
    out->gh = L.cols ? 1 : L.th / f;
    out->gw = L.cols ? L.n : L.tw / f;
    pn_ctx_release(c);
    return 0;
}

const pn_vision_arch pn_vision_lfm2 = { &pn_vit_prenorm, lv_bind, lv_grid, lv_encode };
