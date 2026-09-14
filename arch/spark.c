/* The Spark-X2.5 block: RMSNorm, grouped-query attention with a per-head
 * sigmoid output gate, GeGLU, tied embeddings.
 *
 * Two things make it more than a llama block with a different activation, and
 * both are per layer rather than per model:
 *
 *   - layer_types repeats [sliding, sliding, sliding, full]. Three layers in
 *     four never look back further than `sliding_window` positions, so core
 *     gives them a ring of that size and only the fourth layer's cache grows
 *     with the context. A million-token context costs a quarter of what a
 *     uniform-attention model of the same shape would.
 *
 *   - RoPE differs with the layer type. A sliding layer rotates the whole
 *     head with a small theta; a full layer rotates only the first
 *     `rotary_full` of the head with a very large one and passes the rest
 *     through. Two (theta, dim) pairs, so two tables, chosen per layer.
 *
 * The rest is parameters: head_dim is its own quantity and not hidden /
 * n_heads, so q is n_heads * head_dim wide and wo maps that back down to
 * hidden; the gate projection produces one scalar per head, which is a
 * sigmoid away from a multiplier on that head's attention output.
 */
#include "pinfer.h"

#include <stdio.h>

typedef struct {
    pn_tensor attn_norm, wq, wk, wv, gate, wo;
    pn_tensor ffn_norm, w_gate, w_up, w_down;
    uint32_t  rope;          /* index of this layer's table in m->rope */
} spark_layer;

typedef struct {
    uint32_t n_heads, n_kv_heads, head_dim, intermediate, q_dim, kv_dim;
} spark_cfg;

static spark_cfg g_cfg;

static uint32_t max4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    if (b > a) a = b;
    if (c > a) a = c;
    if (d > a) a = d;
    return a;
}

/* A partial rotary factor names a fraction of the head. The rotation pairs
 * lane i with lane i + dim/2, so the count has to be even. */
static uint32_t rotary_dim(uint32_t head_dim, float factor) {
    uint32_t dim = (uint32_t)(head_dim * factor);
    if (dim > head_dim) dim = head_dim;
    return dim & ~1u;
}

static void spark_bind(pn_model *m) {
    spark_cfg *g = &g_cfg;
    g->n_heads      = pn_param_u32(m, "n_heads");
    g->n_kv_heads   = pn_param_u32(m, "n_kv_heads");
    g->head_dim     = pn_param_u32(m, "head_dim");
    g->intermediate = pn_param_u32(m, "intermediate");
    g->q_dim        = g->n_heads * g->head_dim;
    g->kv_dim       = g->n_kv_heads * g->head_dim;

    uint32_t window = pn_param_u32(m, "sliding_window");
    uint32_t rope_full =
        pn_add_rope(m, pn_param_f32(m, "rope_theta_full"),
                    rotary_dim(g->head_dim, pn_param_f32(m, "rotary_full")));
    uint32_t rope_slide =
        pn_add_rope(m, pn_param_f32(m, "rope_theta_sliding"),
                    rotary_dim(g->head_dim, pn_param_f32(m, "rotary_sliding")));

    spark_layer *L = pn_alloc((size_t)m->n_layers * sizeof(spark_layer));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        L[l].attn_norm = pn_bind_layer(m, l, "attn_norm");
        L[l].wq        = pn_bind_layer(m, l, "wq");
        L[l].wk        = pn_bind_layer(m, l, "wk");
        L[l].wv        = pn_bind_layer(m, l, "wv");
        L[l].gate      = pn_bind_layer(m, l, "gate");
        L[l].wo        = pn_bind_layer(m, l, "wo");
        L[l].ffn_norm  = pn_bind_layer(m, l, "ffn_norm");
        L[l].w_gate    = pn_bind_layer(m, l, "w_gate");
        L[l].w_up      = pn_bind_layer(m, l, "w_up");
        L[l].w_down    = pn_bind_layer(m, l, "w_down");

        char key[32];
        snprintf(key, sizeof key, "l%u.kind", l);
        int sliding = pn_param_u32(m, key) != 0;
        L[l].rope = sliding ? rope_slide : rope_full;

        m->geom[l].kind       = PN_LAYER_ATTN;
        m->geom[l].n_heads    = g->n_heads;
        m->geom[l].n_kv_heads = g->n_kv_heads;
        m->geom[l].head_dim   = g->head_dim;
        m->geom[l].window     = sliding ? window : 0;
        m->geom[l].rope       = L[l].rope;
    }

    m->embedding  = pn_bind(m, "embedding");
    m->final_norm = pn_bind(m, "final_norm");
    m->lm_head    = pn_param_u32_or(m, "tie_embeddings", 0)
                        ? m->embedding : pn_bind(m, "lm_head");

    m->max_act = max4(g->intermediate, g->q_dim, m->hidden, g->kv_dim);
    m->widest  = max4(m->hidden, g->q_dim, g->intermediate, g->kv_dim);
}

static void spark_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    spark_layer *L = (spark_layer *)m->layers + l;
    const spark_cfg *g = &g_cfg;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];
    /* the gate scalars are n_heads wide and consumed before the MLP needs
     * this buffer back */
    float *gate = c->s[4];

    pn_rmsnorm(c, c->xn, c->x, &L->attn_norm, T, m->hidden);
    pn_matmul(c, q, c->xn, &L->wq, T);
    pn_matmul(c, k, c->xn, &L->wk, T);
    pn_matmul(c, v, c->xn, &L->wv, T);
    pn_matmul(c, gate, c->xn, &L->gate, T);
    pn_rope(c, q, T, p0, L->rope, g->n_heads, g->head_dim, g->q_dim);
    pn_rope(c, k, T, p0, L->rope, g->n_kv_heads, g->head_dim, g->kv_dim);
    pn_attn(c, l, q, g->q_dim, k, v, g->kv_dim, T, p0, att);
    pn_head_gate(c, att, gate, T, g->n_heads, g->head_dim);
    pn_matmul(c, c->xn, att, &L->wo, T);
    pn_add(c, c->x, c->xn, (size_t)T * m->hidden);

    pn_rmsnorm(c, c->xn, c->x, &L->ffn_norm, T, m->hidden);
    pn_matmul(c, c->s[4], c->xn, &L->w_gate, T);
    pn_matmul(c, c->s[5], c->xn, &L->w_up, T);
    pn_geglu(c, c->s[4], c->s[5], (size_t)T * g->intermediate);
    pn_matmul(c, c->xn, c->s[4], &L->w_down, T);
    pn_add(c, c->x, c->xn, (size_t)T * m->hidden);
}

const pn_arch pn_arch_spark = { "spark", spark_bind, spark_layer_fwd };
