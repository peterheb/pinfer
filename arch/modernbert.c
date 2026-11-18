/* The ModernBERT block (mmBERT): a pre-norm encoder layer with LayerNorms.
 *
 *   x  = LN_embed(embedding[token])                    once, before layer 0
 *   x += W_o Attn(LN_attn(x))                          LN_attn absent in layer 0
 *   x += W_down(gelu(W_gate h) * W_up h),  h = LN_mlp(x)
 *
 * and core's final norm, also a LayerNorm (m->final_ln). Every LayerNorm here
 * has a weight and no bias, eps from the file (1e-5). The embedding's own
 * LayerNorm is the one thing core's encoder driver does not do for it; it
 * runs here at layer 0 on each chunk's rows, and the rows the driver keeps
 * between layers are the normed ones. The table itself stays raw, which is
 * what a tied MLM decoder reads.
 *
 * GELU is the exact erf form (pn_geglu). transformers computes one Wi of
 * twice the MLP width and halves it, input then gate, act(input) * gate; the
 * converter cuts it into w_gate (the half that is activated) and w_up.
 *
 * Attention is bidirectional and comes in two kinds, every third layer from
 * layer 0 global and the others a window of 64 positions on either side,
 * inclusive (transformers' local_attention 128, `abs(q - k) <= 64`), which
 * is core's encoder window. Both kinds rotate the whole 64-wide head
 * rotate-half at their own theta from the file; mmBERT has 160000 for both.
 * There are no biases anywhere and no q/k norms, and the scale is core's
 * 1/sqrt(head_dim).
 *
 * The file can ask for its K and V to stay fp32 (kv_f32, core/pinfer.h);
 * whether it does is the converter's measurement, not this file's.
 *
 * It is a file of its own rather than a mode of arch/gemma4.c, the other
 * encoder, because the two share only what core already shares between
 * them - the layer-by-layer driver (core/forward.c, encode) and the
 * attention - and every sub-block differs: LayerNorm against RMSNorm, no
 * sandwich norms, no per-layer embedding, no layer scalar.
 */
#include "pinfer.h"

#include <stdlib.h>

typedef struct {
    pn_tensor attn_norm, wq, wk, wv, wo, mlp_norm, w_gate, w_up, w_down;
} modernbert_layer;

typedef struct {
    uint32_t  n_heads, head_dim;
    pn_tensor embed_norm;
} modernbert_cfg;

static modernbert_cfg g_cfg;

static void modernbert_bind(pn_model *m) {
    modernbert_cfg *g = &g_cfg;
    if (!pn_param_u32_or(m, "bidirectional", 0))
        pn_die("%s: a ModernBERT file is an encoder (bidirectional)", m->hdr.name);
    g->n_heads  = pn_param_u32(m, "n_heads");
    g->head_dim = pn_param_u32(m, "head_dim");
    uint32_t inter = pn_param_u32(m, "intermediate");
    uint32_t window = pn_param_u32(m, "sliding_window");
    if (!g->n_heads || !g->head_dim || g->head_dim > PN_MAX_HEAD_DIM || !inter || !window)
        pn_die("%s: invalid attention or MLP geometry", m->hdr.name);
    uint32_t q_dim = pn_u32_mul(m, g->n_heads, g->head_dim, "query width");
    uint32_t rope_f = pn_add_rope(m, pn_param_f32(m, "rope_theta_full"), g->head_dim);
    uint32_t rope_s = pn_add_rope(m, pn_param_f32(m, "rope_theta_sliding"), g->head_dim);
    m->final_ln = 1;
    g->embed_norm = pn_bind_vector(m, "embed_norm", m->hidden);

    modernbert_layer *L = pn_alloc(pn_size_mul(m->n_layers, sizeof(modernbert_layer),
                                               "ModernBERT layers"));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        uint32_t kind = pn_param_layer_u32(m, l, "kind");
        if (kind != PN_KIND_ATTN && kind != PN_KIND_SLIDING)
            pn_die("%s: layer %u has kind %u, modernbert knows 0 (global) and 1 (window)",
                   m->hdr.name, l, kind);
        if (l > 0)
            L[l].attn_norm = pn_bind_layer_vector(m, l, "attn_norm", m->hidden);
        L[l].wq       = pn_bind_layer_matrix(m, l, "wq", q_dim, m->hidden);
        L[l].wk       = pn_bind_layer_matrix(m, l, "wk", q_dim, m->hidden);
        L[l].wv       = pn_bind_layer_matrix(m, l, "wv", q_dim, m->hidden);
        L[l].wo       = pn_bind_layer_matrix(m, l, "wo", m->hidden, q_dim);
        L[l].mlp_norm = pn_bind_layer_vector(m, l, "mlp_norm", m->hidden);
        L[l].w_gate   = pn_bind_layer_matrix(m, l, "w_gate", inter, m->hidden);
        L[l].w_up     = pn_bind_layer_matrix(m, l, "w_up", inter, m->hidden);
        L[l].w_down   = pn_bind_layer_matrix(m, l, "w_down", m->hidden, inter);
        int sliding = kind == PN_KIND_SLIDING;
        m->geom[l].kind       = PN_LAYER_ATTN;
        m->geom[l].n_heads    = g->n_heads;
        m->geom[l].n_kv_heads = g->n_heads;
        m->geom[l].head_dim   = g->head_dim;
        m->geom[l].window     = sliding ? window : 0;
        m->geom[l].rope       = sliding ? rope_s : rope_f;
        m->geom[l].kv_from    = l;
    }
    m->max_act = pn_max_u32(pn_max_u32(m->hidden, q_dim), inter);
    m->widest  = m->max_act;
}

static void modernbert_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    modernbert_layer *L = (modernbert_layer *)m->layers + l;
    modernbert_cfg *g = &g_cfg;
    const pn_layer_geom *geo = &m->geom[l];
    uint32_t H = m->hidden, hd = g->head_dim, q_dim = g->n_heads * hd, ffn = L->w_gate.rows;
    float eps = m->rms_eps;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];
    uint32_t t0 = pn_first_out(c, l, T), n = T - t0;
    float *x = c->x + (size_t)t0 * H, *xn = c->xn + (size_t)t0 * H;

    if (l == 0) pn_layernorm(c, c->x, c->x, &g->embed_norm, NULL, T, H, eps);
    const float *in = c->x;                /* layer 0 attends its input as it is */
    if (l > 0) {
        pn_layernorm(c, c->xn, c->x, &L->attn_norm, NULL, T, H, eps);
        in = c->xn;
    }
    if (n) pn_matmul(c, q, in + (size_t)t0 * H, &L->wq, n);
    pn_matmul(c, k, in, &L->wk, T);
    pn_matmul(c, v, in, &L->wv, T);
    pn_rope(c, q, n, p0 + t0, geo->rope, g->n_heads, hd, q_dim);
    pn_rope(c, k, T, p0, geo->rope, g->n_heads, hd, q_dim);
    pn_attn_from(c, l, q, k, v, T, p0, t0, att);
    if (!n) return;
    pn_matmul(c, xn, att, &L->wo, n);
    pn_add(c, x, xn, (size_t)n * H);

    pn_layernorm(c, xn, x, &L->mlp_norm, NULL, n, H, eps);
    pn_matmul(c, c->s[4], xn, &L->w_gate, n);
    pn_matmul(c, c->s[5], xn, &L->w_up, n);
    pn_geglu(c, c->s[4], c->s[5], (size_t)n * ffn);
    pn_matmul(c, xn, c->s[4], &L->w_down, n);
    pn_add(c, x, xn, (size_t)n * H);
}

const pn_arch pn_arch_modernbert = { "modernbert", modernbert_bind, modernbert_layer_fwd, NULL };
