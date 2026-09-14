/* The LFM2 / LFM2.5 block: a hybrid stack where most layers replace attention
 * with a short depthwise convolution.
 *
 * Every layer is `h = x + Op(operator_norm(x))` then `y = h + MLP(ffn_norm(h))`
 * with the same SwiGLU MLP; only Op differs. Six of the sixteen layers run
 * grouped-query attention with a per-head RMSNorm on q and k; the other ten
 * run a double-gated convolution three taps wide, whose whole state between
 * positions is two rows of floats. That is the point of the architecture on a
 * small board: a 32k context costs the KV cache of a six-layer model.
 *
 * The layer kinds come from the file (`l<N>.kind`), not from a table here, so
 * the 230M, 350M and 1.2B all load the same module with different mixes.
 */
#include "pinfer.h"

#include <stdio.h>

typedef struct {
    pn_tensor op_norm;                          /* both kinds */
    pn_tensor wq, wk, wv, wo, q_norm, k_norm;   /* attention layers */
    pn_tensor conv_in, conv_w, conv_out;        /* conv layers */
    pn_tensor ffn_norm, w_gate, w_up, w_down;
} lfm2_layer;

typedef struct {
    uint32_t n_heads, n_kv_heads, head_dim, intermediate;
    uint32_t conv_width, q_dim, kv_dim, rope;
} lfm2_cfg;

static lfm2_cfg g_cfg;

/* The kinds the file speaks, which are not the kinds core caches by: the
 * format numbers attention 0 and short conv 2 so that a sliding-window
 * attention can keep 1 across every architecture. */
enum { LFM2_KIND_ATTN = 0, LFM2_KIND_CONV = 2 };

static uint32_t max3(uint32_t a, uint32_t b, uint32_t c) {
    if (b > a) a = b;
    if (c > a) a = c;
    return a;
}

static void lfm2_bind(pn_model *m) {
    lfm2_cfg *g = &g_cfg;
    g->n_heads      = pn_param_u32(m, "n_heads");
    g->n_kv_heads   = pn_param_u32(m, "n_kv_heads");
    g->head_dim     = pn_param_u32(m, "head_dim");
    g->intermediate = pn_param_u32(m, "intermediate");
    g->conv_width   = pn_param_u32(m, "conv_width");
    g->q_dim        = g->n_heads * g->head_dim;
    g->kv_dim       = g->n_kv_heads * g->head_dim;
    g->rope = pn_add_rope(m, pn_param_f32(m, "rope_theta"), g->head_dim);

    lfm2_layer *L = pn_alloc((size_t)m->n_layers * sizeof(lfm2_layer));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        char key[32];
        snprintf(key, sizeof key, "l%u.kind", l);
        uint32_t kind = pn_param_u32(m, key);

        /* The operator norm carries the attention layers' name on every layer:
         * one canonical name for the thing in that position of the block. */
        L[l].op_norm = pn_bind_layer(m, l, "attn_norm");
        if (kind == LFM2_KIND_ATTN) {
            L[l].wq     = pn_bind_layer(m, l, "wq");
            L[l].wk     = pn_bind_layer(m, l, "wk");
            L[l].wv     = pn_bind_layer(m, l, "wv");
            L[l].wo     = pn_bind_layer(m, l, "wo");
            L[l].q_norm = pn_bind_layer(m, l, "q_norm");
            L[l].k_norm = pn_bind_layer(m, l, "k_norm");

            m->geom[l].kind       = PN_LAYER_ATTN;
            m->geom[l].n_heads    = g->n_heads;
            m->geom[l].n_kv_heads = g->n_kv_heads;
            m->geom[l].head_dim   = g->head_dim;
            m->geom[l].window     = 0;    /* the attention layers see everything */
            m->geom[l].rope       = g->rope;
        } else if (kind == LFM2_KIND_CONV) {
            L[l].conv_in  = pn_bind_layer(m, l, "conv_in");
            L[l].conv_w   = pn_bind_layer(m, l, "conv_w");
            L[l].conv_out = pn_bind_layer(m, l, "conv_out");

            m->geom[l].kind          = PN_LAYER_CONV;
            m->geom[l].conv_width    = g->conv_width;
            m->geom[l].conv_channels = m->hidden;
        } else {
            pn_die("%s: layer %u has kind %u, lfm2 knows 0 (attention) and 2 (conv)",
                   m->hdr.name, l, kind);
        }

        L[l].ffn_norm = pn_bind_layer(m, l, "ffn_norm");
        L[l].w_gate   = pn_bind_layer(m, l, "w_gate");
        L[l].w_up     = pn_bind_layer(m, l, "w_up");
        L[l].w_down   = pn_bind_layer(m, l, "w_down");
    }

    m->embedding  = pn_bind(m, "embedding");
    m->final_norm = pn_bind(m, "final_norm");
    m->lm_head    = pn_param_u32_or(m, "tie_embeddings", 0)
                        ? m->embedding : pn_bind(m, "lm_head");
    /* The embedding is padded out to a power of two and the rows past the
     * tokenizer's last token were never trained. Trimming the lm_head here is
     * what keeps them out of the softmax. */
    m->lm_head.rows = m->vocab;

    /* The conv's in_proj is the widest output in the model: three gates at
     * hidden width, produced in one matmul. */
    m->max_act = max3(3 * m->hidden, g->intermediate, g->q_dim);
    m->widest  = max3(m->hidden, g->intermediate, g->q_dim);
}

/* Both operators leave their result in c->xn, which the residual add then
 * folds back into the stream. */

static void lfm2_attn(pn_ctx *c, const lfm2_layer *L, uint32_t l,
                      uint32_t T, uint32_t p0) {
    const lfm2_cfg *g = &g_cfg;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];

    pn_matmul(c, q, c->xn, &L->wq, T);
    pn_matmul(c, k, c->xn, &L->wk, T);
    pn_matmul(c, v, c->xn, &L->wv, T);
    /* One weight of head_dim floats, shared by every head and applied before
     * the rotation: T*n_heads rows of head_dim is the same memory as T rows
     * of n_heads*head_dim, so no gather is needed. */
    pn_rmsnorm(c, q, q, &L->q_norm, T * g->n_heads, g->head_dim);
    pn_rmsnorm(c, k, k, &L->k_norm, T * g->n_kv_heads, g->head_dim);
    pn_rope(c, q, T, p0, g->rope, g->n_heads, g->head_dim, g->q_dim);
    pn_rope(c, k, T, p0, g->rope, g->n_kv_heads, g->head_dim, g->kv_dim);
    pn_attn(c, l, q, g->q_dim, k, v, g->kv_dim, T, p0, att);
    pn_matmul(c, c->xn, att, &L->wo, T);
}

static void lfm2_conv(pn_ctx *c, const lfm2_layer *L, uint32_t l, uint32_t T) {
    uint32_t D = c->m->hidden;
    float *bcx = c->s[0];

    /* in_proj produces B, C and the signal stacked in that order, so the three
     * views share one row of 3*hidden floats and the signal comes last. */
    pn_matmul(c, bcx, c->xn, &L->conv_in, T);
    pn_shortconv(c, l, &L->conv_w, bcx, bcx + D, bcx + 2 * D, 3 * D, T, c->s[1]);
    pn_matmul(c, c->xn, c->s[1], &L->conv_out, T);
}

static void lfm2_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    lfm2_layer *L = (lfm2_layer *)m->layers + l;
    const lfm2_cfg *g = &g_cfg;

    pn_rmsnorm(c, c->xn, c->x, &L->op_norm, T, m->hidden);
    if (m->geom[l].kind == PN_LAYER_ATTN) lfm2_attn(c, L, l, T, p0);
    else                                  lfm2_conv(c, L, l, T);
    pn_add(c, c->x, c->xn, (size_t)T * m->hidden);

    pn_rmsnorm(c, c->xn, c->x, &L->ffn_norm, T, m->hidden);
    pn_matmul(c, c->s[4], c->xn, &L->w_gate, T);
    pn_matmul(c, c->s[5], c->xn, &L->w_up, T);
    pn_swiglu(c, c->s[4], c->s[5], (size_t)T * g->intermediate);
    pn_matmul(c, c->xn, c->s[4], &L->w_down, T);
    pn_add(c, c->x, c->xn, (size_t)T * m->hidden);
}

const pn_arch pn_arch_lfm2 = { "lfm2", lfm2_bind, lfm2_layer_fwd };
