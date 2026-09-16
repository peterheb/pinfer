/* The Llama block: RMSNorm, grouped-query attention with full RoPE, SwiGLU.
 *
 * This is the shape most small open models still have - MiniCPM5, Llama-3.2,
 * SmolLM2, Qwen3 - and the differences between them are parameters rather than
 * code: head_dim is its own quantity and not hidden/n_heads, the embedding may
 * or may not be tied to the lm_head, and q and k may carry their own RMSNorm.
 * All three are read from the file.
 *
 * A fifth is how many groups a hidden-width RMSNorm splits into. K2-Horizon
 * norms each half of its 2560-wide row separately (layernorm_num_groups 2);
 * `norm_groups` is that count, 1 for everything else, and it is read by core
 * because the final norm is core's. The per-head q/k norms above are never
 * grouped by it.
 *
 * A fourth is which layers rotate at all. SmolLM3 trains every fourth layer
 * with no positional encoding on q and k (NoPE): the layer still attends
 * causally, so its only sense of order is what the rotated layers below it
 * put in the residual stream, and the long context is that pattern rather
 * than a rule that stretches theta. `nope_interval` is the period - layers
 * with (l+1) % interval == 0 skip the rotation - and 0, which is what a file
 * that does not record it reads as, rotates every layer.
 *
 * q, k and v stay three matrices rather than one fused qkv. A mixed-precision
 * quantisation gives them different types - q and k at four bits, v at eight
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
    uint32_t rope, qk_norm, nope_interval;
} llama_cfg;

static llama_cfg g_cfg;

/* Whether layer `l` skips RoPE. Cheap enough per layer that no table is worth
 * keeping: two integer ops against a 36-layer forward pass. */
static int nope(const llama_cfg *g, uint32_t l) {
    return g->nope_interval && (l + 1) % g->nope_interval == 0;
}

static uint32_t max4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    if (b > a) a = b;
    if (c > a) a = c;
    if (d > a) a = d;
    return a;
}

static void llama_bind(pn_model *m) {
    llama_cfg *g = &g_cfg;
    g->n_heads       = pn_param_u32(m, "n_heads");
    g->n_kv_heads    = pn_param_u32(m, "n_kv_heads");
    g->head_dim      = pn_param_u32(m, "head_dim");
    g->intermediate  = pn_param_u32(m, "intermediate");
    g->qk_norm       = pn_param_u32_or(m, "qk_norm", 0);
    g->nope_interval = pn_param_u32_or(m, "nope_interval", 0);
    g->q_dim         = g->n_heads * g->head_dim;
    g->kv_dim        = g->n_kv_heads * g->head_dim;
    g->rope = pn_add_rope(m, pn_param_f32(m, "rope_theta"), g->head_dim);

    llama_layer *L = pn_alloc((size_t)m->n_layers * sizeof(llama_layer));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        L[l].attn_norm = pn_bind_layer(m, l, "attn_norm");
        L[l].wq        = pn_bind_layer(m, l, "wq");
        L[l].wk        = pn_bind_layer(m, l, "wk");
        L[l].wv        = pn_bind_layer(m, l, "wv");
        L[l].wo        = pn_bind_layer(m, l, "wo");
        if (g->qk_norm) {
            L[l].q_norm = pn_bind_layer(m, l, "q_norm");
            L[l].k_norm = pn_bind_layer(m, l, "k_norm");
        }
        L[l].ffn_norm  = pn_bind_layer(m, l, "ffn_norm");
        L[l].w_gate    = pn_bind_layer(m, l, "w_gate");
        L[l].w_up      = pn_bind_layer(m, l, "w_up");
        L[l].w_down    = pn_bind_layer(m, l, "w_down");

        m->geom[l].kind       = PN_LAYER_ATTN;
        m->geom[l].n_heads    = g->n_heads;
        m->geom[l].n_kv_heads = g->n_kv_heads;
        m->geom[l].head_dim   = g->head_dim;
        m->geom[l].window     = 0;      /* every layer sees the whole context */
        m->geom[l].rope       = g->rope;
    }

    m->embedding  = pn_bind(m, "embedding");
    m->final_norm = pn_bind(m, "final_norm");
    m->lm_head    = pn_param_u32_or(m, "tie_embeddings", 0)
                        ? m->embedding : pn_bind(m, "lm_head");

    m->max_act = max4(g->intermediate, g->q_dim, m->hidden, g->kv_dim);
    m->widest  = max4(m->hidden, g->q_dim, g->intermediate, g->kv_dim);
}

static void llama_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    llama_layer *L = (llama_layer *)m->layers + l;
    const llama_cfg *g = &g_cfg;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];

    pn_rmsnorm_g(c, c->xn, c->x, &L->attn_norm, T, m->hidden, m->norm_groups);
    pn_matmul(c, q, c->xn, &L->wq, T);
    pn_matmul(c, k, c->xn, &L->wk, T);
    pn_matmul(c, v, c->xn, &L->wv, T);
    if (g->qk_norm) {
        /* per head, over head_dim: the heads are contiguous inside a row, so
         * T*n_heads rows of head_dim is exactly the same memory */
        pn_rmsnorm(c, q, q, &L->q_norm, T * g->n_heads, g->head_dim);
        pn_rmsnorm(c, k, k, &L->k_norm, T * g->n_kv_heads, g->head_dim);
        /* never m->norm_groups: that count divides the *hidden* row, and a
         * per-head norm is already one group per head. */
    }
    if (!nope(g, l)) {
        pn_rope(c, q, T, p0, g->rope, g->n_heads, g->head_dim, g->q_dim);
        pn_rope(c, k, T, p0, g->rope, g->n_kv_heads, g->head_dim, g->kv_dim);
    }
    pn_attn(c, l, q, g->q_dim, k, v, g->kv_dim, T, p0, att);
    pn_matmul(c, c->xn, att, &L->wo, T);
    pn_add(c, c->x, c->xn, (size_t)T * m->hidden);

    pn_rmsnorm_g(c, c->xn, c->x, &L->ffn_norm, T, m->hidden, m->norm_groups);
    pn_matmul(c, c->s[4], c->xn, &L->w_gate, T);
    pn_matmul(c, c->s[5], c->xn, &L->w_up, T);
    pn_swiglu(c, c->s[4], c->s[5], (size_t)T * g->intermediate);
    pn_matmul(c, c->xn, c->s[4], &L->w_down, T);
    pn_add(c, c->x, c->xn, (size_t)T * m->hidden);
}

const pn_arch pn_arch_llama = { "llama", llama_bind, llama_layer_fwd };
