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

typedef struct {
    pn_tensor attn_norm, wq, wk, wv, gate, wo;
    pn_tensor ffn_norm, w_gate, w_up, w_down;
} spark_layer;

typedef struct {
    uint32_t n_heads, n_kv_heads, head_dim, intermediate, q_dim, kv_dim;
} spark_cfg;

static spark_cfg g_cfg;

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
    if (!g->n_heads || !g->n_kv_heads || !g->head_dim || !g->intermediate
        || g->n_heads % g->n_kv_heads || g->head_dim > PN_MAX_HEAD_DIM)
        pn_die("%s: invalid attention or MLP geometry", m->hdr.name);
    g->q_dim        = pn_u32_mul(m, g->n_heads, g->head_dim, "query width");
    g->kv_dim       = pn_u32_mul(m, g->n_kv_heads, g->head_dim, "key/value width");

    uint32_t window = pn_param_u32(m, "sliding_window");
    uint32_t rope_full =
        pn_add_rope(m, pn_param_f32(m, "rope_theta_full"),
                    rotary_dim(g->head_dim, pn_param_f32(m, "rotary_full")));
    uint32_t rope_slide =
        pn_add_rope(m, pn_param_f32(m, "rope_theta_sliding"),
                    rotary_dim(g->head_dim, pn_param_f32(m, "rotary_sliding")));

    spark_layer *L = pn_alloc(pn_size_mul(m->n_layers, sizeof(spark_layer), "spark layers"));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        L[l].attn_norm = pn_bind_layer_vector(m, l, "attn_norm", m->hidden);
        L[l].wq        = pn_bind_layer_matrix(m, l, "wq", g->q_dim, m->hidden);
        L[l].wk        = pn_bind_layer_matrix(m, l, "wk", g->kv_dim, m->hidden);
        L[l].wv        = pn_bind_layer_matrix(m, l, "wv", g->kv_dim, m->hidden);
        L[l].gate      = pn_bind_layer_f32_matrix(m, l, "gate", g->n_heads, m->hidden);
        L[l].wo        = pn_bind_layer_matrix(m, l, "wo", m->hidden, g->q_dim);
        L[l].ffn_norm  = pn_bind_layer_vector(m, l, "ffn_norm", m->hidden);
        L[l].w_gate    = pn_bind_layer_matrix(m, l, "w_gate", g->intermediate, m->hidden);
        L[l].w_up      = pn_bind_layer_matrix(m, l, "w_up", g->intermediate, m->hidden);
        L[l].w_down    = pn_bind_layer_matrix(m, l, "w_down", m->hidden, g->intermediate);

        uint32_t kind = pn_param_layer_u32(m, l, "kind");
        if (kind != PN_KIND_ATTN && kind != PN_KIND_SLIDING)
            pn_die("%s: layer %u has kind %u, spark knows 0 (full) and 1 (sliding)",
                   m->hdr.name, l, kind);
        int sliding = kind == PN_KIND_SLIDING;

        m->geom[l].kind       = PN_LAYER_ATTN;
        m->geom[l].n_heads    = g->n_heads;
        m->geom[l].n_kv_heads = g->n_kv_heads;
        m->geom[l].head_dim   = g->head_dim;
        m->geom[l].window     = sliding ? window : 0;
        m->geom[l].rope       = sliding ? rope_slide : rope_full;
    }

    /* the same three widths bound both: each is some matmul's output and
     * another's input (kv_dim is never wider than q_dim) */
    m->max_act = pn_max_u32(pn_max_u32(m->hidden, g->q_dim), g->intermediate);
    m->widest  = m->max_act;
}

static void spark_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    spark_layer *L = (spark_layer *)m->layers + l;
    const spark_cfg *g = &g_cfg;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];
    /* the gate scalars are n_heads wide and consumed before the MLP needs
     * this buffer back */
    float *gate = c->s[4];
    /* Every column's K and V, but only columns t0.. onward past that: t0 is 0
     * except on the last layer of a prompt, where nothing reads the others. */
    uint32_t t0 = pn_first_out(c, l, T), n = T - t0;
    float *x = c->x + (size_t)t0 * m->hidden, *xn = c->xn + (size_t)t0 * m->hidden;

    pn_rmsnorm(c, c->xn, c->x, &L->attn_norm, T, m->hidden);
    if (n) pn_matmul(c, q, xn, &L->wq, n);
    pn_matmul(c, k, c->xn, &L->wk, T);
    pn_matmul(c, v, c->xn, &L->wv, T);
    if (n) pn_matmul(c, gate, xn, &L->gate, n);
    pn_rope(c, q, n, p0 + t0, m->geom[l].rope, g->n_heads, g->head_dim, g->q_dim);
    pn_rope(c, k, T, p0, m->geom[l].rope, g->n_kv_heads, g->head_dim, g->kv_dim);
    pn_attn_from(c, l, q, k, v, T, p0, t0, att);
    if (!n) return;
    pn_head_gate(c, att, gate, n, g->n_heads, g->head_dim);
    pn_matmul(c, xn, att, &L->wo, n);
    pn_add(c, x, xn, (size_t)n * m->hidden);

    pn_rmsnorm(c, xn, x, &L->ffn_norm, n, m->hidden);
    pn_matmul(c, c->s[4], xn, &L->w_gate, n);
    pn_matmul(c, c->s[5], xn, &L->w_up, n);
    pn_geglu(c, c->s[4], c->s[5], (size_t)n * g->intermediate);
    pn_matmul(c, xn, c->s[4], &L->w_down, n);
    pn_add(c, x, xn, (size_t)n * m->hidden);
}

const pn_arch pn_arch_spark = { "spark", spark_bind, spark_layer_fwd, NULL };
