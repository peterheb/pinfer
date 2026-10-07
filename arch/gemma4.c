/* The Gemma 4 block, as EmbeddingGemma 2's text tower has it.
 *
 * SPIKE: this is the encoder (bidirectional, every layer) and nothing of the
 * chat models yet. What Gemma 4 E2B/E4B add on top - a per-layer token
 * embedding table beside the projection below, KV shared across the last
 * layers, a double-wide MLP on those, a proportional rope on the full layers
 * and a final logit softcap - is not here.
 *
 * Every layer is three residual sub-blocks, and each one is "sandwiched": its
 * output is RMS-normed again before it is added back.
 *
 *   x += post_attn_norm(Attn(attn_norm(x)))
 *   x += post_ffn_norm(W_down(gelu_tanh(W_gate h) * W_up h)),  h = ffn_norm(x)
 *   x += post_ple_norm(W_ple_up(gelu_tanh(W_ple_gate x) * ple_l))
 *   x *= scalar_l
 *
 * The third is the per-layer embedding (PLE). ple_l is a 512-wide signal for
 * layer l made from the *input* embedding of the same token - a projection of
 * it, RMS-normed - so the layer is told again what token it is working on,
 * however far the residual stream has drifted. EmbeddingGemma 2 derives it
 * from the input embedding alone; the chat models add a lookup table indexed
 * by the token id. scalar_l is a learned number per layer (0.11 to 0.97 in
 * this checkpoint), not foldable into a norm because the PLE gate reads x
 * unnormalised.
 *
 * Attention alternates five sliding layers with one full one. The two kinds
 * have different shapes: a sliding layer has 2 kv heads of 256 and rope theta
 * 1e4, a full layer 1 kv head of 512 and theta 1e6, so head_dim and the kv
 * count are per kind and the rope tables are two. q and k carry a weighted
 * RMSNorm per head, v an unweighted one (the converter writes its weight as
 * ones). Gemma does not divide the attention logit by sqrt(head_dim); the
 * converter multiplies q_norm by sqrt(head_dim) so that core's attention,
 * which does, ends up dividing by nothing.
 *
 * What the converter folds: the sqrt(hidden) embedding scale into the
 * embedding (this file has no tied head that would need it unscaled), and the
 * 1/sqrt(hidden) PLE projection scale into the projection.
 */
#include "pinfer.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    pn_tensor attn_norm, wq, wk, wv, q_norm, k_norm, v_norm, wo, post_attn_norm;
    pn_tensor ffn_norm, w_gate, w_up, w_down, post_ffn_norm;
    pn_tensor ple_proj, ple_gate, ple_up, post_ple_norm;
    float     scalar;
} gemma4_layer;

typedef struct {
    uint32_t n_heads, intermediate, ple_dim;
    pn_tensor ple_norm;
    /* The input embedding of every position the forward has seen, which is
     * what each layer's PLE is projected from. Indexed by position because an
     * encoder pass visits a chunk once per layer (core/forward.c, encode). */
    float   *x0;
    size_t   x0_rows;
} gemma4_cfg;

static gemma4_cfg g_cfg;

static void gemma4_bind(pn_model *m) {
    gemma4_cfg *g = &g_cfg;
    g->n_heads      = pn_param_u32(m, "n_heads");
    g->intermediate = pn_param_u32(m, "intermediate");
    g->ple_dim      = pn_param_u32(m, "ple_dim");
    g->ple_norm     = pn_bind(m, "ple_norm");
    uint32_t window = pn_param_u32(m, "sliding_window");
    uint32_t hd_s = pn_param_u32(m, "head_dim"), kv_s = pn_param_u32(m, "n_kv_heads");
    uint32_t hd_f = pn_param_u32(m, "head_dim_full"), kv_f = pn_param_u32(m, "n_kv_heads_full");
    uint32_t rope_s = pn_add_rope(m, pn_param_f32(m, "rope_theta_sliding"), hd_s);
    uint32_t rope_f = pn_add_rope(m, pn_param_f32(m, "rope_theta_full"), hd_f);

    gemma4_layer *L = pn_alloc((size_t)m->n_layers * sizeof(gemma4_layer));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        L[l].attn_norm      = pn_bind_layer(m, l, "attn_norm");
        L[l].wq             = pn_bind_layer(m, l, "wq");
        L[l].wk             = pn_bind_layer(m, l, "wk");
        L[l].wv             = pn_bind_layer(m, l, "wv");
        L[l].q_norm         = pn_bind_layer(m, l, "q_norm");
        L[l].k_norm         = pn_bind_layer(m, l, "k_norm");
        L[l].v_norm         = pn_bind_layer(m, l, "v_norm");
        L[l].wo             = pn_bind_layer(m, l, "wo");
        L[l].post_attn_norm = pn_bind_layer(m, l, "post_attn_norm");
        L[l].ffn_norm       = pn_bind_layer(m, l, "ffn_norm");
        L[l].w_gate         = pn_bind_layer(m, l, "w_gate");
        L[l].w_up           = pn_bind_layer(m, l, "w_up");
        L[l].w_down         = pn_bind_layer(m, l, "w_down");
        L[l].post_ffn_norm  = pn_bind_layer(m, l, "post_ffn_norm");
        L[l].ple_proj       = pn_bind_layer(m, l, "ple_proj");
        L[l].ple_gate       = pn_bind_layer(m, l, "ple_gate");
        L[l].ple_up         = pn_bind_layer(m, l, "ple_up");
        L[l].post_ple_norm  = pn_bind_layer(m, l, "post_ple_norm");
        L[l].scalar = *(const float *)pn_bind_layer(m, l, "scalar").data;

        uint32_t kind = pn_param_layer_u32(m, l, "kind");
        if (kind != PN_KIND_ATTN && kind != PN_KIND_SLIDING)
            pn_die("%s: layer %u has kind %u, gemma4 knows 0 (full) and 1 (sliding)",
                   m->hdr.name, l, kind);
        int sliding = kind == PN_KIND_SLIDING;
        m->geom[l].kind       = PN_LAYER_ATTN;
        m->geom[l].n_heads    = g->n_heads;
        m->geom[l].n_kv_heads = sliding ? kv_s : kv_f;
        m->geom[l].head_dim   = sliding ? hd_s : hd_f;
        m->geom[l].window     = sliding ? window : 0;
        m->geom[l].rope       = sliding ? rope_s : rope_f;
    }

    uint32_t q_dim = g->n_heads * (hd_s > hd_f ? hd_s : hd_f);
    m->max_act = pn_max_u32(pn_max_u32(m->hidden, q_dim), g->intermediate);
    m->widest  = m->max_act;
}

static void gemma4_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    gemma4_layer *L = (gemma4_layer *)m->layers + l;
    gemma4_cfg *g = &g_cfg;
    const pn_layer_geom *geo = &m->geom[l];
    uint32_t hd = geo->head_dim, nkv = geo->n_kv_heads, H = m->hidden;
    uint32_t q_dim = g->n_heads * hd, kv_dim = nkv * hd;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];
    uint32_t t0 = pn_first_out(c, l, T), n = T - t0;
    float *x = c->x + (size_t)t0 * H, *xn = c->xn + (size_t)t0 * H;

    if (l == 0) {
        if (p0 + T > g->x0_rows) {
            g->x0_rows = p0 + T;
            g->x0 = realloc(g->x0, g->x0_rows * H * sizeof(float));
            if (!g->x0) pn_die("gemma4: out of memory for the PLE inputs");
        }
        memcpy(g->x0 + (size_t)p0 * H, c->x, (size_t)T * H * sizeof(float));
    }

    pn_rmsnorm(c, c->xn, c->x, &L->attn_norm, T, H);
    if (n) pn_matmul(c, q, xn, &L->wq, n);
    pn_matmul(c, k, c->xn, &L->wk, T);
    pn_matmul(c, v, c->xn, &L->wv, T);
    if (n) pn_rmsnorm(c, q, q, &L->q_norm, n * g->n_heads, hd);
    pn_rmsnorm(c, k, k, &L->k_norm, T * nkv, hd);
    pn_rmsnorm(c, v, v, &L->v_norm, T * nkv, hd);
    pn_rope(c, q, n, p0 + t0, geo->rope, g->n_heads, hd, q_dim);
    pn_rope(c, k, T, p0, geo->rope, nkv, hd, kv_dim);
    pn_attn_from(c, l, q, k, v, T, p0, t0, att);
    if (!n) return;
    pn_matmul(c, xn, att, &L->wo, n);
    pn_rmsnorm(c, xn, xn, &L->post_attn_norm, n, H);
    pn_add(c, x, xn, (size_t)n * H);

    pn_rmsnorm(c, xn, x, &L->ffn_norm, n, H);
    pn_matmul(c, c->s[4], xn, &L->w_gate, n);
    pn_matmul(c, c->s[5], xn, &L->w_up, n);
    pn_geglu_tanh(c, c->s[4], c->s[5], (size_t)n * g->intermediate);
    pn_matmul(c, xn, c->s[4], &L->w_down, n);
    pn_rmsnorm(c, xn, xn, &L->post_ffn_norm, n, H);
    pn_add(c, x, xn, (size_t)n * H);

    /* the PLE sub-block: this layer's slice of the input embedding's
     * projection, normed, gates a bottleneck of the residual stream */
    float *ple = c->s[0], *gate = c->s[1];
    pn_matmul(c, ple, g->x0 + (size_t)(p0 + t0) * H, &L->ple_proj, n);
    pn_rmsnorm(c, ple, ple, &g->ple_norm, n, g->ple_dim);
    pn_matmul(c, gate, x, &L->ple_gate, n);
    pn_geglu_tanh(c, gate, ple, (size_t)n * g->ple_dim);
    pn_matmul(c, xn, gate, &L->ple_up, n);
    pn_rmsnorm(c, xn, xn, &L->post_ple_norm, n, H);
    pn_add(c, x, xn, (size_t)n * H);

    pn_scale(c, x, L->scalar, (size_t)n * H);
}

const pn_arch pn_arch_gemma4 = { "gemma4", gemma4_bind, gemma4_layer_fwd };
