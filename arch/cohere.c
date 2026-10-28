/* The Cohere block (North-Micro-Vision): one LayerNorm, and an attention and
 * a SwiGLU MLP side by side on what it gives, both added back at once:
 *
 *     y = x + attn(ln(x)) + mlp(ln(x))
 *
 * The parallel form is the whole of what is new in the layer, and it is
 * cheaper than it looks: the five matmuls that read ln(x) - q, k, v, gate,
 * up - share one int8 activation (pn_matmul keys its quantised copy on the
 * input), where a llama block quantises twice, once per norm.
 *
 * The norm is a LayerNorm with no bias - the mean is taken out - and so is
 * the final one, which core runs (m->final_ln). rms_eps is its epsilon.
 *
 * layer_types repeats [sliding, sliding, sliding, full], as Spark's does
 * (arch/spark.c): three layers in four look back 4096 positions at most and
 * keep a ring of that size. What differs is the fourth: a full layer here
 * has no positional encoding at all (rope_parameters["full_attention"] is
 * null), so its q and k are attended as they come out of the projections and
 * the only sense of order it has is what the sliding layers below wrote into
 * the residual. A sliding layer rotates its whole head at theta 50000.
 *
 * Which of an image token's three positions a sliding layer's frequencies
 * turn with is the file's (rope_mrope_*, interleaved as Qwen3.5's are:
 * core/model.c). The logit_scale of 0.25 is folded into the final norm's
 * weight, which is exact: a power of two, and the norm's output feeds the
 * head and nothing else. The head is the embedding, 255033 x 2048 - more
 * than a quarter of the weights a decode step reads.
 */
#include "pinfer.h"

typedef struct {
    pn_tensor attn_norm, wq, wk, wv, wo, w_gate, w_up, w_down;
} cohere_layer;

typedef struct {
    uint32_t n_heads, n_kv_heads, head_dim, intermediate, q_dim, kv_dim, rope;
} cohere_cfg;

static cohere_cfg g_cfg;

static void cohere_bind(pn_model *m) {
    cohere_cfg *g = &g_cfg;
    g->n_heads      = pn_param_u32(m, "n_heads");
    g->n_kv_heads   = pn_param_u32(m, "n_kv_heads");
    g->head_dim     = pn_param_u32(m, "head_dim");
    g->intermediate = pn_param_u32(m, "intermediate");
    if (!g->n_heads || !g->n_kv_heads || !g->head_dim || !g->intermediate
        || g->n_heads % g->n_kv_heads || g->head_dim > PN_MAX_HEAD_DIM)
        pn_die("%s: invalid attention or MLP geometry", m->hdr.name);
    g->q_dim  = pn_u32_mul(m, g->n_heads, g->head_dim, "query width");
    g->kv_dim = pn_u32_mul(m, g->n_kv_heads, g->head_dim, "key/value width");
    g->rope   = pn_add_rope(m, pn_param_f32(m, "rope_theta_sliding"), g->head_dim);
    uint32_t window = pn_param_u32(m, "sliding_window");
    if (!window) pn_die("%s: sliding_window is zero", m->hdr.name);
    m->final_ln = 1;

    cohere_layer *L = pn_alloc(pn_size_mul(m->n_layers, sizeof(cohere_layer), "Cohere layers"));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        L[l].attn_norm = pn_bind_layer_vector(m, l, "attn_norm", m->hidden);
        L[l].wq        = pn_bind_layer_matrix(m, l, "wq", g->q_dim, m->hidden);
        L[l].wk        = pn_bind_layer_matrix(m, l, "wk", g->kv_dim, m->hidden);
        L[l].wv        = pn_bind_layer_matrix(m, l, "wv", g->kv_dim, m->hidden);
        L[l].wo        = pn_bind_layer_matrix(m, l, "wo", m->hidden, g->q_dim);
        L[l].w_gate    = pn_bind_layer_matrix(m, l, "w_gate", g->intermediate, m->hidden);
        L[l].w_up      = pn_bind_layer_matrix(m, l, "w_up", g->intermediate, m->hidden);
        L[l].w_down    = pn_bind_layer_matrix(m, l, "w_down", m->hidden, g->intermediate);

        uint32_t kind = pn_param_layer_u32(m, l, "kind");
        if (kind != PN_KIND_ATTN && kind != PN_KIND_SLIDING)
            pn_die("%s: layer %u has kind %u, cohere knows 0 (full) and 1 (sliding)",
                   m->hdr.name, l, kind);
        int sliding = kind == PN_KIND_SLIDING;
        m->geom[l].kind       = PN_LAYER_ATTN;
        m->geom[l].n_heads    = g->n_heads;
        m->geom[l].n_kv_heads = g->n_kv_heads;
        m->geom[l].head_dim   = g->head_dim;
        m->geom[l].window     = sliding ? window : 0;
        /* a full layer's table is never read: it does not rotate */
        m->geom[l].rope       = g->rope;
    }

    /* the same three widths bound both: each is some matmul's output and
     * another's input (kv_dim is never wider than q_dim) */
    m->max_act = pn_max_u32(pn_max_u32(m->hidden, g->q_dim), g->intermediate);
    m->widest  = m->max_act;
}

static void cohere_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    cohere_layer *L = (cohere_layer *)m->layers + l;
    const cohere_cfg *g = &g_cfg;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];
    float *gate = c->s[4], *up = c->s[5];
    /* Every column's K and V, but only columns t0.. onward past that: t0 is 0
     * except on the last layer of a prompt, where nothing reads the others. */
    uint32_t t0 = pn_first_out(c, l, T), n = T - t0;
    float *x = c->x + (size_t)t0 * m->hidden, *xn = c->xn + (size_t)t0 * m->hidden;

    pn_layernorm(c, c->xn, c->x, &L->attn_norm, NULL, T, m->hidden, m->rms_eps);
    /* k and v first, then the three that start at t0: one activation for
     * all five unless t0 > 0, and two then */
    pn_matmul(c, k, c->xn, &L->wk, T);
    pn_matmul(c, v, c->xn, &L->wv, T);
    if (n) {
        pn_matmul(c, q, xn, &L->wq, n);
        pn_matmul(c, gate, xn, &L->w_gate, n);
        pn_matmul(c, up, xn, &L->w_up, n);
    }
    if (m->geom[l].window) {
        pn_rope(c, q, n, p0 + t0, g->rope, g->n_heads, g->head_dim, g->q_dim);
        pn_rope(c, k, T, p0, g->rope, g->n_kv_heads, g->head_dim, g->kv_dim);
    }
    pn_attn_from(c, l, q, k, v, T, p0, t0, att);
    if (!n) return;
    /* x + attn, then + mlp: transformers adds them in that order */
    pn_matmul(c, xn, att, &L->wo, n);
    pn_add(c, x, xn, (size_t)n * m->hidden);
    pn_swiglu(c, gate, up, (size_t)n * g->intermediate);
    pn_matmul(c, xn, gate, &L->w_down, n);
    pn_add(c, x, xn, (size_t)n * m->hidden);
}

/* the vision tower its files carry: Qwen3.5's, with DeepStack
 * (arch/qwen35_vision.c) */
extern const pn_vision_arch pn_vision_qwen35;
static const pn_vision_arch *const cohere_towers[] = { &pn_vision_qwen35, NULL };

const pn_arch pn_arch_cohere = { "cohere", cohere_bind, cohere_layer_fwd, cohere_towers };
