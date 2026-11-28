/* The Llama block: RMSNorm, grouped-query attention with full RoPE, SwiGLU.
 *
 * This is the shape most small open models still have - MiniCPM5, Llama-3.2,
 * SmolLM2, Qwen3 - and the differences between them are parameters rather than
 * code: head_dim is its own quantity and not hidden/n_heads, the embedding may
 * or may not be tied to the lm_head, and q and k may carry their own RMSNorm.
 * All three are read from the file, and so are two more.
 *
 * How many groups a hidden-width RMSNorm splits into. K2-Horizon-3.7B norms
 * each half of its 2560-wide row separately (layernorm_num_groups 2), the 7B
 * each quarter of its 4096; `norm_groups` is that count and 1 for everything
 * else. It goes in m->norm_groups because
 * the final norm, which is core's, is grouped too. The per-head q/k norms are
 * never grouped by it: a per-head norm is already one group per head.
 *
 * And which layers rotate at all. SmolLM3 trains every fourth layer
 * with no positional encoding on q and k (NoPE): the layer still attends
 * causally, so its only sense of order is what the rotated layers below it
 * put in the residual stream, and the long context is that pattern rather
 * than a rule that stretches theta. `nope_interval` is the period - layers
 * with (l+1) % interval == 0 skip the rotation - and 0, which is what a file
 * that does not record it reads as, rotates every layer.
 *
 * And how far each layer looks back. Aion keeps the whole context in 7 of
 * its 28 layers and the last 2048 positions in the other 21 (layer_types),
 * so a file with a `sliding_window` names each layer's kind, 0 full and 1
 * sliding as everywhere else in core, and a sliding layer is core's ring of
 * that many positions. The two kinds turn different bands: Aion's full
 * layers stretch theta 32000 with yarn and its sliding ones do not
 * (pn_add_rope_sliding, rope_theta_sliding). A file without the key - every
 * other llama file - has every layer full and one table, as before.
 *
 * q, k and v stay three matrices rather than one fused qkv. A mixed-precision
 * quantization gives them different types - q and k at four bits, v at eight
 * is a common choice - and fusing would force one type on all three, which is
 * exactly the decision the model's authors already made on our behalf. Three
 * matmuls instead of one costs two extra pool barriers per layer, about 1% of
 * a decode step.
 */
#include "pinfer.h"

typedef struct {
    pn_tensor attn_norm, wq, wk, wv, wo, q_norm, k_norm;
    pn_tensor ffn_norm, w_gate, w_up, w_down;
} llama_layer;

typedef struct {
    uint32_t n_heads, n_kv_heads, head_dim, intermediate, q_dim, kv_dim;
    uint32_t rope, rope_sliding, qk_norm, nope_interval;
} llama_cfg;

static llama_cfg g_cfg;

/* Whether layer `l` skips RoPE. Cheap enough per layer that no table is worth
 * keeping: two integer ops against a 36-layer forward pass. */
static int nope(const llama_cfg *g, uint32_t l) {
    return g->nope_interval && (l + 1) % g->nope_interval == 0;
}

static void llama_bind(pn_model *m) {
    llama_cfg *g = &g_cfg;
    g->n_heads       = pn_param_u32(m, "n_heads");
    g->n_kv_heads    = pn_param_u32(m, "n_kv_heads");
    g->head_dim      = pn_param_u32(m, "head_dim");
    g->intermediate  = pn_param_u32(m, "intermediate");
    if (!g->n_heads || !g->n_kv_heads || !g->head_dim || !g->intermediate
        || g->n_heads % g->n_kv_heads || g->head_dim > PN_MAX_HEAD_DIM)
        pn_die("%s: invalid attention or MLP geometry", m->hdr.name);
    g->qk_norm       = pn_param_u32_or(m, "qk_norm", 0);
    g->nope_interval = pn_param_u32_or(m, "nope_interval", 0);
    g->q_dim         = pn_u32_mul(m, g->n_heads, g->head_dim, "query width");
    g->kv_dim        = pn_u32_mul(m, g->n_kv_heads, g->head_dim, "key/value width");
    g->rope = pn_add_rope(m, pn_param_f32(m, "rope_theta"), g->head_dim);
    uint32_t window = 0;
    if (pn_has_param(m, "sliding_window")) {
        window = pn_param_u32(m, "sliding_window");
        if (!window) pn_die("%s: sliding_window is zero", m->hdr.name);
        g->rope_sliding = pn_add_rope_sliding(m, pn_param_f32(m, "rope_theta_sliding"),
                                              g->head_dim);
    }
    m->norm_groups = pn_param_u32_or(m, "norm_groups", 1);
    if (m->norm_groups == 0 || m->hidden % m->norm_groups)
        pn_die("%s: norm_groups=%u does not divide hidden=%u",
               m->hdr.name, m->norm_groups, m->hidden);

    llama_layer *L = pn_alloc(pn_size_mul(m->n_layers, sizeof(llama_layer), "llama layers"));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        L[l].attn_norm = pn_bind_layer_vector(m, l, "attn_norm", m->hidden);
        L[l].wq        = pn_bind_layer_matrix(m, l, "wq", g->q_dim, m->hidden);
        L[l].wk        = pn_bind_layer_matrix(m, l, "wk", g->kv_dim, m->hidden);
        L[l].wv        = pn_bind_layer_matrix(m, l, "wv", g->kv_dim, m->hidden);
        L[l].wo        = pn_bind_layer_matrix(m, l, "wo", m->hidden, g->q_dim);
        if (g->qk_norm) {
            L[l].q_norm = pn_bind_layer_vector(m, l, "q_norm", g->head_dim);
            L[l].k_norm = pn_bind_layer_vector(m, l, "k_norm", g->head_dim);
        }
        L[l].ffn_norm  = pn_bind_layer_vector(m, l, "ffn_norm", m->hidden);
        L[l].w_gate    = pn_bind_layer_matrix(m, l, "w_gate", g->intermediate, m->hidden);
        L[l].w_up      = pn_bind_layer_matrix(m, l, "w_up", g->intermediate, m->hidden);
        L[l].w_down    = pn_bind_layer_matrix(m, l, "w_down", m->hidden, g->intermediate);

        m->geom[l].kind       = PN_LAYER_ATTN;
        m->geom[l].n_heads    = g->n_heads;
        m->geom[l].n_kv_heads = g->n_kv_heads;
        m->geom[l].head_dim   = g->head_dim;
        uint32_t kind = window ? pn_param_layer_u32(m, l, "kind") : PN_KIND_ATTN;
        if (kind != PN_KIND_ATTN && kind != PN_KIND_SLIDING)
            pn_die("%s: layer %u has kind %u, llama knows 0 (full) and 1 (sliding)",
                   m->hdr.name, l, kind);
        int sliding = kind == PN_KIND_SLIDING;
        m->geom[l].window     = sliding ? window : 0;   /* else: everything */
        m->geom[l].rope       = sliding ? g->rope_sliding : g->rope;
    }

    /* the same three widths bound both: each is some matmul's output and
     * another's input (kv_dim is never wider than q_dim) */
    m->max_act = pn_max_u32(pn_max_u32(m->hidden, g->q_dim), g->intermediate);
    m->widest  = m->max_act;
}

static void llama_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    llama_layer *L = (llama_layer *)m->layers + l;
    const llama_cfg *g = &g_cfg;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];
    /* Every column's K and V, but only columns t0.. onward past that: t0 is 0
     * except on the last layer of a prompt, where nothing reads the others. */
    uint32_t t0 = pn_first_out(c, l, T), n = T - t0;
    float *x = c->x + (size_t)t0 * m->hidden, *xn = c->xn + (size_t)t0 * m->hidden;

    pn_rmsnorm_g(c, c->xn, c->x, &L->attn_norm, T, m->hidden, m->norm_groups);
    if (n) pn_matmul(c, q, xn, &L->wq, n);
    pn_matmul(c, k, c->xn, &L->wk, T);
    pn_matmul(c, v, c->xn, &L->wv, T);
    if (g->qk_norm) {
        /* per head, over head_dim: the heads are contiguous inside a row, so
         * T*n_heads rows of head_dim is exactly the same memory */
        pn_rmsnorm(c, q, q, &L->q_norm, n * g->n_heads, g->head_dim);
        pn_rmsnorm(c, k, k, &L->k_norm, T * g->n_kv_heads, g->head_dim);
    }
    if (!nope(g, l)) {
        uint32_t r = m->geom[l].rope;
        pn_rope(c, q, n, p0 + t0, r, g->n_heads, g->head_dim, g->q_dim);
        pn_rope(c, k, T, p0, r, g->n_kv_heads, g->head_dim, g->kv_dim);
    }
    pn_attn_from(c, l, q, k, v, T, p0, t0, att);
    if (!n) return;
    pn_matmul(c, xn, att, &L->wo, n);
    pn_add(c, x, xn, (size_t)n * m->hidden);

    pn_rmsnorm_g(c, xn, x, &L->ffn_norm, n, m->hidden, m->norm_groups);
    pn_matmul(c, c->s[4], xn, &L->w_gate, n);
    pn_matmul(c, c->s[5], xn, &L->w_up, n);
    pn_swiglu(c, c->s[4], c->s[5], (size_t)n * g->intermediate);
    pn_matmul(c, xn, c->s[4], &L->w_down, n);
    pn_add(c, x, xn, (size_t)n * m->hidden);
}

const pn_arch pn_arch_llama = { "llama", llama_bind, llama_layer_fwd, NULL };
