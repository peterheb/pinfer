/* The image encoder's shared half: the ops a vision transformer adds to the
 * set, the driver every encoder's blocks run under (pn_vit_forward), the
 * pre-norm block (pn_vit_prenorm), and the public entry points, which hand
 * the two ends to the file's arch (core/vision.h says which half is whose).
 *
 * The driver is the same bidirectional attention the embedding models use
 * (c->bidir_n, core/forward.c) and differs from their driver, encode(), in
 * one thing. An encoder layer cannot finish a column until every column has
 * stored its K and V, and encode() pays for that by sweeping a layer twice,
 * recomputing K and V on the second sweep: a tenth of an EmbeddingGemma 2
 * layer's matmul work. A ViT block is four linears of hidden x hidden and an
 * MLP four times as wide, so K and V are two twelfths of it (two sixteenths
 * of Gemma's, whose MLP is gated), and an image is thousands of patches -
 * always many chunks. So each layer here runs in two passes that split the
 * block at the attention instead: the first takes every chunk's q, k and v
 * and stores k and v, keeping q aside in a buffer as long as the image; the
 * second attends and runs the rest. Nothing is computed twice, for one
 * [n][hidden] buffer. Where a block splits is the block's (pn_vit_block).
 */
#include "pinfer.h"
#include "kernels.h"
#include "vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void (*pn_vision_tap)(const char *stage, const float *x, size_t rows, size_t cols);

static void tap(const char *stage, const float *x, size_t rows, size_t cols) {
    if (pn_vision_tap) pn_vision_tap(stage, x, rows, cols);
}

/* ---------------------------------------------------------------- ops -- */

/* A plain GELU is the GeGLU kernel against a gate of ones: x * 1.0f is
 * exact, so this is the backend's own GELU - its vector tanh or erf, at
 * that kernel's speed - and nothing else, without a seventh kernel for
 * every backend to carry. The ones live on the stack, one run at a time;
 * writing them is one store beside the twenty-odd operations of the GELU. */
#define PN_GELU_RUN 256

typedef struct { float *a; int tanh_form; } gelu_job;

static void gelu_runs(void *ud, uint32_t i0, uint32_t i1) {
    gelu_job *j = ud;
    float ones[PN_GELU_RUN];
    for (int k = 0; k < PN_GELU_RUN; k++) ones[k] = 1.0f;
    for (uint32_t i = i0; i < i1; i += PN_GELU_RUN) {
        uint32_t n = i1 - i < PN_GELU_RUN ? i1 - i : PN_GELU_RUN;
        if (j->tanh_form) pn_k_geglu_tanh(j->a + i, ones, n);
        else              pn_k_geglu(j->a + i, ones, n);
    }
}

/* the work figures are pn_geglu_tanh's and pn_geglu's (core/forward.c) */
void pn_gelu_tanh(pn_ctx *c, float *a, size_t n) {
    pn_act_drop(c); gelu_job j = { a, 1 };
    pn_parallel_ew((uint32_t)n, (uint32_t)n * 6, gelu_runs, &j);
}
void pn_gelu(pn_ctx *c, float *a, size_t n) {
    pn_act_drop(c); gelu_job j = { a, 0 };
    pn_parallel_ew((uint32_t)n, (uint32_t)n * 20, gelu_runs, &j);
}

/* Clamp n values in place to [lo, hi]: Gemma 4's clipped linears, which
 * bound what goes into a matmul and what comes out of it. */
typedef struct { float *x; float lo, hi; } clamp_job;

static void clamp_runs(void *ud, uint32_t i0, uint32_t i1) {
    clamp_job *j = ud;
    for (uint32_t i = i0; i < i1; i++) {
        float v = j->x[i];
        j->x[i] = v < j->lo ? j->lo : v > j->hi ? j->hi : v;
    }
}

void pn_clamp(pn_ctx *c, float *x, float lo, float hi, size_t n) {
    pn_act_drop(c);
    clamp_job j = { x, lo, hi };
    pn_parallel_ew((uint32_t)n, (uint32_t)n, clamp_runs, &j);
}

/* LFM3-VL's convolution over the patch grid (core/vision.h). Each output
 * row reads its neighbours' b * x where they sit in merge-block order: the
 * vendor's code turns the rows into a raster grid to convolve and back,
 * which is the same sum and two copies more. A tap past the grid's edge
 * reads the zero padding, so it is left out. b * x is taken again at every
 * tap that reads it, one rounding of the same two floats, as pn_shortconv
 * takes it; each inner loop is one pass over contiguous channels, which the
 * compiler vectorises; and the taps go in raster order, the reference's. */
typedef struct {
    const float *w, *b, *cc, *x;
    float *out;
    uint32_t stride, ph, pw, M, k, C, i0;
} conv2d_job;

static void conv2d_rows(void *ud, uint32_t t0, uint32_t t1) {
    const conv2d_job *j = ud;
    const uint32_t C = j->C, k = j->k, half = k / 2;
    for (uint32_t t = t0; t < t1; t++) {
        uint32_t r, col;
        pn_vit_patch_rc(j->i0 + t, j->pw, j->M, &r, &col);
        float *restrict y = j->out + (size_t)t * C;
        for (uint32_t i = 0; i < C; i++) y[i] = 0.0f;
        for (uint32_t dy = 0; dy < k; dy++) {
            /* the tap's row and column, r + dy - k/2 and c + dx - k/2: off
             * the grid when either is below zero or past its last */
            if (r + dy < half || r + dy - half >= j->ph) continue;
            for (uint32_t dx = 0; dx < k; dx++) {
                if (col + dx < half || col + dx - half >= j->pw) continue;
                size_t at = (size_t)pn_vit_patch_at(r + dy - half, col + dx - half, j->pw, j->M)
                            * j->stride;
                const float *restrict w = j->w + (size_t)(dy * k + dx) * C;
                const float *restrict b = j->b + at, *restrict x = j->x + at;
                for (uint32_t i = 0; i < C; i++) y[i] += w[i] * (b[i] * x[i]);
            }
        }
        const float *restrict cc = j->cc + (size_t)(j->i0 + t) * j->stride;
        for (uint32_t i = 0; i < C; i++) y[i] = cc[i] * y[i];
    }
}

void pn_vit_conv2d(pn_ctx *c, const pn_tensor *w, const float *b, const float *cc,
                   const float *x, uint32_t stride, uint32_t ph, uint32_t pw, uint32_t M,
                   uint32_t i0, uint32_t T, float *out) {
    uint32_t taps = w->rows, k = 1;
    while (k * k < taps) k++;
    if (k * k != taps || !(k & 1) || w->type != PN_F32 || w->cols > stride)
        pn_die("vision conv: %u taps of %u channels is no odd square kernel of f32", taps,
               w->cols);
    pn_act_drop(c);
    conv2d_job j = { (const float *)w->data, b, cc, x, out, stride, ph, pw, M, k, w->cols, i0 };
    uint64_t work = (uint64_t)T * w->cols * taps * 2;
    pn_parallel_for(T, work > UINT32_MAX ? UINT32_MAX : (uint32_t)work, conv2d_rows, &j);
}

/* ---------------------------------------------------------- the stack -- */

pn_tensor pn_vision_bind_layer(pn_model *m, uint32_t l, const char *leaf) {
    char nm[64];
    snprintf(nm, sizeof nm, "v.l%u.%s", l, leaf);
    return pn_bind(m, nm);
}

static void vision_layer_name(char nm[64], uint32_t l, const char *leaf) {
    int n = snprintf(nm, 64, "v.l%u.%s", l, leaf);
    if (n < 0 || n >= 64) pn_die("vision layer tensor name is too long");
}

pn_tensor pn_vision_bind_layer_vector(pn_model *m, uint32_t l, const char *leaf, uint32_t n) {
    char nm[64]; vision_layer_name(nm, l, leaf);
    return pn_bind_vector(m, nm, n);
}

pn_tensor pn_vision_bind_layer_matrix(pn_model *m, uint32_t l, const char *leaf,
                                      uint32_t rows, uint32_t cols) {
    char nm[64]; vision_layer_name(nm, l, leaf);
    return pn_bind_matrix(m, nm, rows, cols);
}

pn_tensor pn_vision_bind_layer_f32_matrix(pn_model *m, uint32_t l, const char *leaf,
                                          uint32_t rows, uint32_t cols) {
    char nm[64]; vision_layer_name(nm, l, leaf);
    return pn_bind_f32_matrix(m, nm, rows, cols);
}

/* The v.* params every tower has, and the tower as a model a context can be
 * built over: its own layer count, widths and per-layer attention shapes;
 * the file's mapping. The block's bind adds the tensors. */
static void bind_tower(pn_model *m, pn_vision *v) {
    pn_model *e = &v->enc;
    uint32_t L = pn_param_u32(m, "v.n_layers");
    if (!L || L > PN_MAX_LAYERS) pn_die("%s: a %u-block vision tower, this build holds 1..%u",
                                        m->hdr.name, L, PN_MAX_LAYERS);
    v->hidden       = pn_param_u32(m, "v.hidden");
    v->n_heads      = pn_param_u32(m, "v.n_heads");
    v->n_kv_heads   = pn_param_u32_or(m, "v.n_kv_heads", v->n_heads);
    v->intermediate = pn_param_u32(m, "v.intermediate");
    v->act          = pn_param_u32(m, "v.act");
    v->eps          = pn_param_f32(m, "v.eps");
    v->file_budget  = pn_param_u32(m, "v.max_tokens");
    v->min_tokens   = pn_param_u32(m, "v.min_tokens");
    if (!v->hidden || !v->intermediate || !v->n_heads || v->hidden % v->n_heads)
        pn_die("%s: vision hidden %u over %u heads", m->hdr.name, v->hidden, v->n_heads);
    if (!v->n_kv_heads || v->n_heads % v->n_kv_heads
        || v->n_heads / v->n_kv_heads > PN_MAX_GROUP)
        pn_die("%s: %u vision heads over %u key/value heads", m->hdr.name, v->n_heads,
               v->n_kv_heads);
    v->head_dim = v->hidden / v->n_heads;
    if (v->head_dim > PN_MAX_HEAD_DIM || !(v->eps > 0.0f) || !isfinite(v->eps)
        || v->act > PN_ACT_SILU || !v->file_budget || v->min_tokens > v->file_budget)
        pn_die("%s: invalid vision geometry, epsilon, activation or token budget", m->hdr.name);

    e->hdr = m->hdr;
    e->map = m->map;
    e->map_size = m->map_size;
    e->params = m->params;
    e->descs = m->descs;
    e->n_layers = L;
    e->hidden = v->hidden;
    e->vocab = 1;                     /* no head: one float of logits */
    e->max_seq_len = 1u << 30;        /* pn_vision_ctx sizes each context */
    e->norm_groups = 1;
    e->rms_eps = v->eps;              /* the eps pn_rmsnorm reads */
    e->bidir = 1;
    e->embed_scale = 1.0f;
    e->max_act = pn_max_u32(v->intermediate, v->hidden);
    e->widest  = pn_max_u32(v->intermediate, v->hidden);
    /* the rotary table is the arch's, written per image (pn_vit_forward), so
     * the spec only has to say how wide a row of it is and nothing is built */
    e->rope[0].dim = v->head_dim;
    e->n_rope = 0;
    for (uint32_t l = 0; l < L; l++) {
        pn_layer_geom *g = &e->geom[l];
        /* every layer attention-shaped, a tower's conv layers too: layer 0
         * owns the one cache every layer of an encoder shares (pn_ctx_new),
         * and a conv layer never reads it */
        g->kind = PN_LAYER_ATTN;
        g->n_heads = v->n_heads;
        g->n_kv_heads = v->n_kv_heads;
        g->head_dim = v->head_dim;
        g->window = 0;
        g->rope = 0;
        g->kv_from = l;
    }
}

pn_ctx *pn_vision_ctx(pn_vision *v, uint32_t n) {
    v->enc.max_seq_len = n;
    return pn_ctx_new(&v->enc, n);
}

void pn_vit_forward(pn_vision *v, pn_ctx *c, float *X, uint32_t n, const float *rope) {
    pn_vit_blocks(v, c, X, n, rope, 0, v->enc.n_layers);
}

void pn_vit_blocks(pn_vision *v, pn_ctx *c, float *X, uint32_t n, const float *rope,
                   uint32_t l0, uint32_t l1) {
    const uint32_t H = v->hidden, C = c->chunk, nh = v->n_heads, hd = v->head_dim;
    const uint32_t nkv = v->n_kv_heads, kv_dim = nkv * hd;
    if (l0 > l1 || l1 > v->enc.n_layers)
        pn_die("vision blocks %u..%u of %u", l0, l1, v->enc.n_layers);
    const pn_vit_block *B = v->arch->block;
    size_t qn = pn_size_mul(n, H, "vision query buffer");
    float *Q = pn_alloc(pn_size_mul(qn, sizeof(float), "vision query buffer"));
    float *k = c->s[1], *val = c->s[2];
    c->bidir_n = n;
    /* pn_rope reads row p0 + t of the table, so a table whose row t is
     * patch t's angles makes the ordinary rotation the arch's 2D one */
    c->rope_cs[0] = (float *)rope;
    for (uint32_t l = l0; l < l1; l++) {
        /* 1. q, k and v for every patch; k and v into the cache */
        for (uint32_t p0 = 0; p0 < n; p0 += C) {
            uint32_t T = n - p0 < C ? n - p0 : C;
            float *q = Q + (size_t)p0 * H;
            B->qkv(v, c, l, X + (size_t)p0 * H, T, q, k, val);
            if (rope) {
                pn_rope(c, q, T, p0, 0, nh, hd, H);
                pn_rope(c, k, T, p0, 0, nkv, hd, kv_dim);
            }
            pn_attn_from(c, l, NULL, k, val, T, p0, T, NULL);
        }
        /* 2. every patch attends over all of them, in one job and in place
         * over Q, then the rest a chunk at a time. One job, because a head's
         * K and V are then read by all its blocks while they are in cache:
         * attended a chunk at a time, every chunk swept every head's again
         * (8.6 MB a sweep of a so400m tower's fp32 K and V, eight sweeps a
         * layer at 936 patches), and on a Pi 5 a layer of Gemma 4's tower
         * attended in 347 ms that way against 165 in one job, Qwen3.5-9B's
         * in 55.6 against 36.5 (backend/neon-dp/CLIMB.md, 2026-10-19, a7
         * and a8). In place, because an item reads its own sixteen rows of
         * one head before it writes them and no other item reads them. */
        pn_attn_from(c, l, Q, NULL, NULL, n, 0, 0, Q);
        for (uint32_t p0 = 0; p0 < n; p0 += C) {
            uint32_t T = n - p0 < C ? n - p0 : C;
            B->rest(v, c, l, X + (size_t)p0 * H, Q + (size_t)p0 * H, T);
        }
        if (pn_vision_tap) {
            char nm[16];
            snprintf(nm, sizeof nm, "block%u", l);
            tap(nm, X, n, H);
        }
    }
    c->bidir_n = 0;
    c->rope_cs[0] = NULL;
    free(Q);
}

/* ------------------------------------------------- the pre-norm block -- */

static void prenorm_bind(pn_model *m, pn_vision *v) {
    if (v->act > PN_ACT_GELU_TANH || v->n_kv_heads != v->n_heads)
        pn_die("%s: the pre-norm vision block has a GELU MLP and a key/value head a query "
               "head; v.act is %u, %u heads over %u", m->hdr.name, v->act, v->n_heads,
               v->n_kv_heads);
    pn_vit_layer *Ls = pn_alloc(pn_size_mul(v->enc.n_layers, sizeof(pn_vit_layer),
                                            "vision layers"));
    for (uint32_t l = 0; l < v->enc.n_layers; l++) {
        pn_vit_layer *y = &Ls[l];
        uint32_t H = v->hidden, I = v->intermediate;
        y->ln1 = pn_vision_bind_layer_vector(m, l, "ln1", H);
        y->ln1_b = pn_vision_bind_layer_vector(m, l, "ln1_b", H);
        y->q = pn_vision_bind_layer_matrix(m, l, "q", H, H);
        y->q_b = pn_vision_bind_layer_vector(m, l, "q_b", H);
        y->k = pn_vision_bind_layer_matrix(m, l, "k", H, H);
        y->k_b = pn_vision_bind_layer_vector(m, l, "k_b", H);
        y->v = pn_vision_bind_layer_matrix(m, l, "v", H, H);
        y->v_b = pn_vision_bind_layer_vector(m, l, "v_b", H);
        y->o = pn_vision_bind_layer_matrix(m, l, "o", H, H);
        y->o_b = pn_vision_bind_layer_vector(m, l, "o_b", H);
        y->ln2 = pn_vision_bind_layer_vector(m, l, "ln2", H);
        y->ln2_b = pn_vision_bind_layer_vector(m, l, "ln2_b", H);
        y->fc1 = pn_vision_bind_layer_matrix(m, l, "fc1", I, H);
        y->fc1_b = pn_vision_bind_layer_vector(m, l, "fc1_b", I);
        y->fc2 = pn_vision_bind_layer_matrix(m, l, "fc2", H, I);
        y->fc2_b = pn_vision_bind_layer_vector(m, l, "fc2_b", H);
    }
    v->layers = Ls;
    v->enc.main_type = Ls[0].fc1.type;
}

static void prenorm_qkv(const pn_vision *v, pn_ctx *c, uint32_t l, const float *x,
                        uint32_t T, float *q, float *k, float *val) {
    const pn_vit_layer *L = (const pn_vit_layer *)v->layers + l;
    pn_layernorm(c, c->xn, x, &L->ln1, &L->ln1_b, T, v->hidden, v->eps);
    /* the three matmuls first: they share one quantised activation, which
     * the first bias add would drop */
    pn_matmul(c, q, c->xn, &L->q, T);
    pn_matmul(c, k, c->xn, &L->k, T);
    pn_matmul(c, val, c->xn, &L->v, T);
    pn_add_bias(c, q, &L->q_b, T);
    pn_add_bias(c, k, &L->k_b, T);
    pn_add_bias(c, val, &L->v_b, T);
}

static void prenorm_rest(const pn_vision *v, pn_ctx *c, uint32_t l, float *x, float *att,
                         uint32_t T) {
    const pn_vit_layer *L = (const pn_vit_layer *)v->layers + l;
    const uint32_t H = v->hidden;
    float *mlp = c->s[4];
    pn_matmul(c, c->xn, att, &L->o, T);
    pn_add_bias(c, c->xn, &L->o_b, T);
    pn_add(c, x, c->xn, (size_t)T * H);
    pn_layernorm(c, c->xn, x, &L->ln2, &L->ln2_b, T, H, v->eps);
    pn_matmul(c, mlp, c->xn, &L->fc1, T);
    pn_add_bias(c, mlp, &L->fc1_b, T);
    if (v->act == PN_ACT_GELU_TANH) pn_gelu_tanh(c, mlp, (size_t)T * v->intermediate);
    else                            pn_gelu(c, mlp, (size_t)T * v->intermediate);
    pn_matmul(c, c->xn, mlp, &L->fc2, T);
    pn_add_bias(c, c->xn, &L->fc2_b, T);
    pn_add(c, x, c->xn, (size_t)T * H);
}

const pn_vit_block pn_vit_prenorm = { prenorm_bind, prenorm_qkv, prenorm_rest };

/* --------------------------------------------- the merge-block ends -- */

/* Qwen3.5's tower, LFM2.5-VL's (SigLIP2) and LFM3-VL's cut a picture the
 * same way and finish it the same way: patches in merge-block order, each
 * 3 * P * P values a frame in (channel, frame, row, column) order, through
 * one linear; and at the other end each M x M group of patches, normed,
 * read as one row through a two-layer GELU MLP. What differs between them
 * is in the middle - where a patch's position comes from, and the blocks -
 * and is each arch's. */

void pn_vit_patch_rc(uint32_t i, uint32_t pw, uint32_t M, uint32_t *r, uint32_t *c) {
    uint32_t bw = pw / M, blk = i / (M * M), in = i % (M * M);
    *r = (blk / bw) * M + in / M;
    *c = (blk % bw) * M + in % M;
}

uint32_t pn_vit_patch_at(uint32_t r, uint32_t c, uint32_t pw, uint32_t M) {
    return ((r / M) * (pw / M) + c / M) * (M * M) + (r % M) * M + c % M;
}

int pn_vit_smart_grid(const pn_model *m, uint32_t w, uint32_t h, uint32_t *rw, uint32_t *rh,
                      uint32_t *gh, uint32_t *gw) {
    const pn_vision *v = m->vision;
    uint32_t f = v->multiple;
    uint64_t cell = (uint64_t)f * f;
    if (pn_smart_resize(h, w, f, v->min_tokens * cell, pn_vision_budget(m) * cell, rh, rw))
        return -1;
    *gh = *rh / f;
    *gw = *rw / f;
    return 0;
}

/* float32 throughout, as transformers' fast processors' fused
 * rescale-normalise computes it: for a mean and std of 0.5 that is
 * (q - 127.5) / 127.5, the same bits in numpy */
void pn_vit_norm_table(pn_model *m, float norm[3][256]) {
    for (int c = 0; c < 3; c++) {
        char km[16], ks[16];
        snprintf(km, sizeof km, "v.mean%d", c);
        snprintf(ks, sizeof ks, "v.std%d", c);
        float mean = 255.0f * pn_param_f32(m, km), sd = 255.0f * pn_param_f32(m, ks);
        for (int i = 0; i < 256; i++) norm[c][i] = ((float)i - mean) / sd;
    }
}

/* A still picture is the same frame in each of the patch kernel's temporal
 * slices, as transformers' processors lay it out: each channel's P x P
 * block, then the same block again for the next frame. */
float *pn_vit_patches(const uint8_t *px, uint32_t rw, uint32_t rh, uint32_t P, uint32_t M,
                      uint32_t frames, const float norm[3][256]) {
    const uint32_t pw = rw / P, n = (rh / P) * pw;
    size_t area = pn_size_mul(P, P, "vision patch width");
    size_t PP = pn_size_mul(pn_size_mul(3, frames, "vision patch width"), area,
                            "vision patch width");
    size_t values = pn_size_mul(n, PP, "vision patches");
    float *patches = pn_alloc(pn_size_mul(values, sizeof(float), "vision patches"));
    for (uint32_t i = 0; i < n; i++) {
        uint32_t r, c;
        pn_vit_patch_rc(i, pw, M, &r, &c);
        float *p = patches + (size_t)i * PP;
        for (uint32_t y = 0; y < P; y++) {
            const uint8_t *s = px + ((size_t)(r * P + y) * rw + c * P) * 3;
            for (uint32_t x = 0; x < P; x++)
                for (uint32_t ch = 0; ch < 3; ch++)
                    p[(ch * frames * P + y) * P + x] = norm[ch][s[3 * x + ch]];
        }
        for (uint32_t ch = 0; ch < 3; ch++)
            for (uint32_t t = 1; t < frames; t++)
                memcpy(p + (ch * frames + t) * area, p + ch * frames * area,
                       area * sizeof(float));
    }
    return patches;
}

void pn_vit_embed(pn_ctx *c, float *X, const float *patches, uint32_t n,
                  const pn_tensor *w, const pn_tensor *b) {
    const uint32_t H = w->rows, PP = w->cols;
    for (uint32_t p0 = 0; p0 < n; p0 += c->chunk) {
        uint32_t T = n - p0 < c->chunk ? n - p0 : c->chunk;
        pn_matmul(c, X + (size_t)p0 * H, patches + (size_t)p0 * PP, w, T);
        if (b) pn_add_bias(c, X + (size_t)p0 * H, b, T);
    }
}

/* Of a head's hd/2 rotation pairs, the first half turn by the patch's row
 * and the second by its column, both through the same hd/4 frequencies at
 * `theta` over a dimension of hd/2: Qwen3.5's tower's rotation, and LFM3-VL's,
 * whose Lfm3VlVisionRotaryEmbedding builds the same lanes (the row's
 * frequencies, then the column's, twice over, with rotate_half). The angle
 * in float32, its cosine and sine in double: numpy gets the same bits that
 * way, and both are within an ulp of transformers' float32 ones. */
float *pn_vit_rope_2d(uint32_t n, uint32_t pw, uint32_t M, uint32_t hd, float theta) {
    uint32_t half = hd / 2, quarter = hd / 4;
    if (hd > PN_MAX_HEAD_DIM || hd % 4) pn_die("vision rotation over a %u-lane head", hd);
    size_t values = pn_size_mul(n, hd, "vision rope table");
    float *tab = pn_alloc(pn_size_mul(values, sizeof(float), "vision rope table"));
    float inv[PN_MAX_HEAD_DIM / 4];
    for (uint32_t k = 0; k < quarter; k++)
        inv[k] = (float)(1.0 / pow((double)theta, (double)(2 * k) / (double)half));
    for (uint32_t i = 0; i < n; i++) {
        uint32_t r, c;
        pn_vit_patch_rc(i, pw, M, &r, &c);
        float *row = tab + (size_t)i * hd;
        for (uint32_t k = 0; k < half; k++) {
            float ang = (float)(k < quarter ? r : c) * inv[k % quarter];
            row[k] = (float)cos((double)ang);
            row[half + k] = (float)sin((double)ang);
        }
    }
    return tab;
}

/* A merger's tensor: prefix + leaf, "v.merge_" + "fc1" or "v.deep0." + "fc1" */
static const char *merger_name(char nm[64], const char *prefix, const char *leaf) {
    int k = snprintf(nm, 64, "%s%s", prefix, leaf);
    if (k < 0 || k >= 64) pn_die("vision merger tensor name is too long");
    return nm;
}

static void bind_merger(pn_model *m, pn_vision *v, pn_vit_merger *g, uint32_t M,
                        const char *prefix, int post) {
    if (!M) pn_die("%s: vision merge factor is zero", m->hdr.name);
    uint32_t cells = pn_u32_mul(m, M, M, "vision merge area");
    uint32_t wide = pn_u32_mul(m, cells, v->hidden, "vision merger input width");
    uint32_t normed = post ? wide : v->hidden;
    char nm[64];
    g->post = post;
    /* LFM3-VL's projector norm is its own, 1e-6 against its blocks' 1e-5 */
    g->eps = pn_param_f32_or(m, "v.merge_eps", v->eps);
    if (!(g->eps > 0.0f) || !isfinite(g->eps))
        pn_die("%s: the vision merger's epsilon is %g", m->hdr.name, (double)g->eps);
    g->ln = pn_bind_vector(m, merger_name(nm, prefix, "ln"), normed);
    g->ln_b = pn_bind_vector(m, merger_name(nm, prefix, "ln_b"), normed);
    g->fc1 = pn_bind(m, merger_name(nm, prefix, "fc1"));
    if (g->fc1.cols != wide)
        pn_die("%s: vision merger takes %u-wide rows, not %u x %u patches of %u",
               m->hdr.name, g->fc1.cols, M, M, v->hidden);
    uint32_t mid = g->fc1.rows;
    g->fc1_b = pn_bind_vector(m, merger_name(nm, prefix, "fc1_b"), mid);
    g->fc2 = pn_bind_matrix(m, merger_name(nm, prefix, "fc2"), m->hidden, mid);
    g->fc2_b = pn_bind_vector(m, merger_name(nm, prefix, "fc2_b"), m->hidden);
    if (pn_param_u32(m, "v.out_hidden") != m->hidden)
        pn_die("%s: the vision merger writes %u-wide rows into a %u-wide text model",
               m->hdr.name, g->fc2.rows, m->hidden);
    /* the merger's rows are the widest activation the tower has */
    v->enc.max_act = pn_max_u32(v->enc.max_act,
                                pn_max_u32(wide, pn_max_u32(g->fc1.rows, m->hidden)));
    v->enc.widest  = pn_max_u32(v->enc.widest, pn_max_u32(wide, g->fc1.rows));
}

void pn_vit_bind_merger(pn_model *m, pn_vision *v, pn_vit_merger *g, uint32_t M) {
    bind_merger(m, v, g, M, "v.merge_", 0);
}

void pn_vit_bind_deep(pn_model *m, pn_vision *v, pn_vit_merger *g, uint32_t M, uint32_t k) {
    char prefix[32];
    snprintf(prefix, sizeof prefix, "v.deep%u.", k);
    bind_merger(m, v, g, M, prefix, 1);
}

void pn_vit_merge(pn_ctx *c, const pn_vision *v, const pn_vit_merger *g, float *X,
                  uint32_t n, uint32_t M, float *out) {
    if (!g->post) pn_layernorm(c, X, X, &g->ln, &g->ln_b, n, v->hidden, g->eps);
    const uint32_t wide = g->fc1.cols, cells = M * M;
    const uint32_t nt = n / cells, D = g->fc2.rows;
    for (uint32_t r0 = 0; r0 < nt; r0 += c->chunk) {
        uint32_t T = nt - r0 < c->chunk ? nt - r0 : c->chunk;
        float *o = out + (size_t)r0 * D;
        const float *in = X + (size_t)r0 * wide;
        if (g->post) {
            /* the merged row normed whole, beside X: a DeepStack merger
             * reads the patches part way up, and the blocks above go on
             * from what it read */
            pn_layernorm(c, c->s[1], in, &g->ln, &g->ln_b, T, wide, g->eps);
            in = c->s[1];
        }
        pn_matmul(c, c->s[0], in, &g->fc1, T);
        pn_add_bias(c, c->s[0], &g->fc1_b, T);
        pn_gelu(c, c->s[0], (size_t)T * g->fc1.rows);
        pn_matmul(c, o, c->s[0], &g->fc2, T);
        pn_add_bias(c, o, &g->fc2_b, T);
    }
}

/* -------------------------------------------------------- entry points -- */

void pn_vision_load(pn_model *m) {
    m->vision = NULL;
    if (!m->arch->vision || !pn_has_param(m, "v.n_layers")) return;
    /* which of the arch's towers: v.tower, the first when the file names none */
    uint32_t k = pn_param_u32_or(m, "v.tower", 0), n = 0;
    while (m->arch->vision[n]) n++;
    if (k >= n)
        pn_die("%s: vision tower %u, and the %s arch has %u", m->hdr.name, k, m->arch->name, n);
    pn_vision *v = pn_alloc(sizeof *v);
    v->arch = m->arch->vision[k];
    bind_tower(m, v);
    v->arch->block->bind(m, v);
    v->arch->bind(m, v);
    m->vision = v;
}

void pn_vision_free(pn_model *m) {
    pn_vision *v = m->vision;
    if (!v) return;
    free(v->layers);
    free(v->own);
    free(v);
    m->vision = NULL;
}

/* With the text half (core/image.c) this also asks pn_model_image_tokens:
 * an encoder is no use to a file with no pad tokens to put its rows at. */
int pn_model_has_vision(const pn_model *m) {
    return m && m->vision && pn_model_image_tokens(m);
}

uint32_t pn_vision_budget(const pn_model *m) {
    const pn_vision *v = m->vision;
    if (!v) return 0;
    return v->budget ? v->budget : v->file_budget;
}

void pn_vision_set_budget(pn_model *m, uint32_t max_tokens) {
    if (m->vision) m->vision->budget = max_tokens;
}

int pn_vision_geometry(const pn_model *m, uint32_t *min_pixels,
                       uint32_t *max_pixels, uint32_t *multiple) {
    const pn_vision *v = m->vision;
    if (!v) return 0;
    uint64_t cell = (uint64_t)v->multiple * v->multiple;
    uint64_t lo = v->min_tokens * cell, hi = pn_vision_budget(m) * cell;
    *min_pixels = (uint32_t)(lo > 0xFFFFFFFFu ? 0xFFFFFFFFu : lo);
    *max_pixels = (uint32_t)(hi > 0xFFFFFFFFu ? 0xFFFFFFFFu : hi);
    *multiple = v->multiple;
    return 1;
}

const char *pn_vision_resize(const pn_model *m) {
    return m->vision && m->vision->resize ? m->vision->resize : "";
}

int pn_vision_grid(const pn_model *m, uint32_t w, uint32_t h, uint32_t *gh, uint32_t *gw) {
    if (!m->vision) {
        fprintf(stderr, "pinfer: %s has no image encoder\n", m->hdr.name);
        return -1;
    }
    uint32_t rw, rh;
    return m->vision->arch->grid(m, w, h, &rw, &rh, gh, gw);
}

int pn_vision_encode(pn_model *m, const pn_image *img, pn_image_embeds *out) {
    memset(out, 0, sizeof *out);
    if (!m->vision) {
        fprintf(stderr, "pinfer: %s has no image encoder\n", m->hdr.name);
        return -1;
    }
    if (!img || !img->rgb || !img->w || !img->h) {
        fprintf(stderr, "pinfer: an empty image\n");
        return -1;
    }
    /* Held back at load (m->tower), so a text-only run never reads it:
     * this image is the first to need it. */
    if (!m->vision->awake) {
        pn_model_wake_tower(m);
        m->vision->awake = 1;
    }
    return m->vision->arch->encode(m, img, out);
}

void pn_image_embeds_free(pn_image_embeds *e) {
    if (!e) return;
    free(e->rows);
    free(e->deep);
    memset(e, 0, sizeof *e);
}
