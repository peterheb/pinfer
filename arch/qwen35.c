/* The Qwen3.5 block: a hybrid stack where three layers in four replace
 * attention with a Gated DeltaNet recurrence.
 *
 * Every layer is `h = x + Op(attn_norm(x))` then `y = h + MLP(ffn_norm(h))`
 * with the same SwiGLU MLP; only Op differs, and `l<N>.kind` in the file says
 * which. The layer kinds come from the file rather than from a table here, so
 * the 0.8B, 2B and 4B all load this module with different mixes.
 *
 * The attention layers are grouped-query attention with `head_dim` its own
 * quantity (256, not hidden / n_heads), an RMSNorm per head on q and k before
 * the rotation, a rotation over only the first 64 of the head's 256 lanes with
 * theta 1e7, and a sigmoid gate on *every output channel* rather than one per
 * head. That gate ships interleaved with q inside one projection; the
 * converter splits the two apart, so here it is an ordinary matmul and a
 * pn_head_gate with head_dim 1.
 *
 * The linear layers are the interesting half. One projection produces q, k and
 * v stacked; a depthwise causal convolution four taps wide and a SiLU run over
 * all three of them together; q and k are l2-normalized; and then a per-head
 * [128][128] fp32 state is carried forward by the delta rule. That state is
 * the whole of what such a layer remembers, so eighteen of the twenty-four
 * layers cost 1.05 MB each whatever the context length is and only six of them
 * have a KV cache at all. Their output is normalized by a *gated* RMSNorm,
 * which is an ordinary RMSNorm followed by pn_swiglu against a fourth
 * projection - `silu(z) * normed` is exactly what pn_swiglu(z, normed) is.
 *
 * The zero-centered norms (the model multiplies by 1 + w, not w) are folded by
 * the converter, so every norm below is a plain pn_rmsnorm.
 */
#include "pinfer.h"

typedef struct {
    pn_tensor attn_norm;                                  /* both kinds */
    pn_tensor wq, wk, wv, wo, q_norm, k_norm, attn_gate;  /* attention layers */
    pn_tensor lin_qkv, lin_z, lin_b, lin_a, conv_w;       /* linear layers */
    pn_tensor lin_A, lin_dt, lin_norm, lin_out;
    pn_tensor ffn_norm, w_gate, w_up, w_down;
} qwen35_layer;

typedef struct {
    uint32_t n_heads, n_kv_heads, head_dim, intermediate, q_dim, kv_dim;
    uint32_t lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim;
    uint32_t key_dim, val_dim, conv_dim, rope;
} qwen35_cfg;

static qwen35_cfg g_cfg;

/* l2norm's epsilon, which is the kernel's and not the model's rms_norm_eps;
 * they happen to be the same number here and are not the same quantity. */
#define QWEN35_L2_EPS 1e-6f

static void qwen35_bind(pn_model *m) {
    qwen35_cfg *g = &g_cfg;
    g->n_heads      = pn_param_u32(m, "n_heads");
    g->n_kv_heads   = pn_param_u32(m, "n_kv_heads");
    g->head_dim     = pn_param_u32(m, "head_dim");
    g->intermediate = pn_param_u32(m, "intermediate");
    g->lin_k_heads  = pn_param_u32(m, "lin_k_heads");
    g->lin_v_heads  = pn_param_u32(m, "lin_v_heads");
    g->lin_k_dim    = pn_param_u32(m, "lin_k_dim");
    g->lin_v_dim    = pn_param_u32(m, "lin_v_dim");
    if (!g->n_heads || !g->n_kv_heads || !g->head_dim || !g->intermediate
        || !g->lin_k_heads || !g->lin_v_heads || !g->lin_k_dim || !g->lin_v_dim
        || g->n_heads % g->n_kv_heads || g->head_dim > PN_MAX_HEAD_DIM)
        pn_die("%s: invalid attention, linear-attention or MLP geometry", m->hdr.name);
    g->q_dim   = pn_u32_mul(m, g->n_heads, g->head_dim, "query width");
    g->kv_dim  = pn_u32_mul(m, g->n_kv_heads, g->head_dim, "key/value width");
    g->key_dim = pn_u32_mul(m, g->lin_k_heads, g->lin_k_dim, "linear key width");
    g->val_dim = pn_u32_mul(m, g->lin_v_heads, g->lin_v_dim, "linear value width");
    uint64_t conv_dim = (uint64_t)2 * g->key_dim + g->val_dim;
    if (conv_dim > UINT32_MAX) pn_die("%s: linear convolution width overflows", m->hdr.name);
    g->conv_dim = (uint32_t)conv_dim;
    if (g->lin_v_heads % g->lin_k_heads)
        pn_die("%s: %u value heads do not divide into %u key heads",
               m->hdr.name, g->lin_v_heads, g->lin_k_heads);
    g->rope = pn_add_rope(m, pn_param_f32(m, "rope_theta"),
                          pn_param_u32(m, "rope_dim"));
    uint32_t conv_width = pn_param_u32(m, "conv_width");
    if (!conv_width) pn_die("%s: conv_width is zero", m->hdr.name);

    qwen35_layer *L = pn_alloc(pn_size_mul(m->n_layers, sizeof(qwen35_layer),
                                           "Qwen3.5 layers"));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        uint32_t kind = pn_param_layer_u32(m, l, "kind");

        L[l].attn_norm = pn_bind_layer_vector(m, l, "attn_norm", m->hidden);
        if (kind == PN_KIND_ATTN) {
            L[l].wq        = pn_bind_layer_matrix(m, l, "wq", g->q_dim, m->hidden);
            L[l].wk        = pn_bind_layer_matrix(m, l, "wk", g->kv_dim, m->hidden);
            L[l].wv        = pn_bind_layer_matrix(m, l, "wv", g->kv_dim, m->hidden);
            L[l].wo        = pn_bind_layer_matrix(m, l, "wo", m->hidden, g->q_dim);
            L[l].q_norm    = pn_bind_layer_vector(m, l, "q_norm", g->head_dim);
            L[l].k_norm    = pn_bind_layer_vector(m, l, "k_norm", g->head_dim);
            L[l].attn_gate = pn_bind_layer_matrix(m, l, "attn_gate", g->q_dim, m->hidden);

            m->geom[l].kind       = PN_LAYER_ATTN;
            m->geom[l].n_heads    = g->n_heads;
            m->geom[l].n_kv_heads = g->n_kv_heads;
            m->geom[l].head_dim   = g->head_dim;
            m->geom[l].window     = 0;   /* the attention layers are global */
            m->geom[l].rope       = g->rope;
        } else if (kind == PN_KIND_LINEAR) {
            L[l].lin_qkv  = pn_bind_layer_matrix(m, l, "lin_qkv", g->conv_dim, m->hidden);
            L[l].lin_z    = pn_bind_layer_matrix(m, l, "lin_z", g->val_dim, m->hidden);
            L[l].lin_b    = pn_bind_layer_f32_matrix(m, l, "lin_b", g->lin_v_heads, m->hidden);
            L[l].lin_a    = pn_bind_layer_f32_matrix(m, l, "lin_a", g->lin_v_heads, m->hidden);
            L[l].conv_w   = pn_bind_layer_f32_matrix(m, l, "conv_w", g->conv_dim, conv_width);
            L[l].lin_A    = pn_bind_layer_vector(m, l, "lin_A", g->lin_v_heads);
            L[l].lin_dt   = pn_bind_layer_vector(m, l, "lin_dt", g->lin_v_heads);
            L[l].lin_norm = pn_bind_layer_vector(m, l, "lin_norm", g->lin_v_dim);
            L[l].lin_out  = pn_bind_layer_matrix(m, l, "lin_out", m->hidden, g->val_dim);

            m->geom[l].kind          = PN_LAYER_LINEAR;
            m->geom[l].conv_width    = conv_width;
            m->geom[l].conv_channels = g->conv_dim;
            m->geom[l].lin_k_heads   = g->lin_k_heads;
            m->geom[l].lin_v_heads   = g->lin_v_heads;
            m->geom[l].lin_k_dim     = g->lin_k_dim;
            m->geom[l].lin_v_dim     = g->lin_v_dim;
        } else {
            pn_die("%s: layer %u has kind %u, qwen35 knows 0 (attention) and "
                   "3 (linear attention)", m->hdr.name, l, kind);
        }

        L[l].ffn_norm = pn_bind_layer_vector(m, l, "ffn_norm", m->hidden);
        L[l].w_gate   = pn_bind_layer_matrix(m, l, "w_gate", g->intermediate, m->hidden);
        L[l].w_up     = pn_bind_layer_matrix(m, l, "w_up", g->intermediate, m->hidden);
        L[l].w_down   = pn_bind_layer_matrix(m, l, "w_down", m->hidden, g->intermediate);
    }

    /* The linear layers' qkv projection is the widest output in the model:
     * q, k and v stacked, produced in one matmul. */
    m->max_act = pn_max_u32(g->conv_dim, pn_max_u32(g->intermediate, g->q_dim));
    m->widest  = pn_max_u32(pn_max_u32(m->hidden, g->intermediate),
                            pn_max_u32(g->q_dim, g->val_dim));
}

/* Both operators leave their result in c->xn, which the residual add then
 * folds back into the stream. */

/* Both take t0 from pn_first_out: every column feeds the K/V cache or the
 * recurrent state, but only columns t0.. onward need an output, and t0 is 0
 * except on a prompt's last layer. The output lands at c->xn + t0 rows. */

static void qwen35_attn(pn_ctx *c, const qwen35_layer *L, uint32_t l,
                        uint32_t T, uint32_t p0, uint32_t t0) {
    const qwen35_cfg *g = &g_cfg;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];
    /* the gate is as wide as the attention output and is consumed before the
     * MLP needs this buffer back */
    float *gate = c->s[4];
    uint32_t n = T - t0;
    float *xn = c->xn + (size_t)t0 * c->m->hidden;

    if (n) pn_matmul(c, q, xn, &L->wq, n);
    pn_matmul(c, k, c->xn, &L->wk, T);
    pn_matmul(c, v, c->xn, &L->wv, T);
    if (n) pn_matmul(c, gate, xn, &L->attn_gate, n);
    /* One weight of head_dim floats, shared by every head and applied before
     * the rotation: T*n_heads rows of head_dim is the same memory as T rows of
     * n_heads*head_dim, so no gather is needed. */
    pn_rmsnorm(c, q, q, &L->q_norm, n * g->n_heads, g->head_dim);
    pn_rmsnorm(c, k, k, &L->k_norm, T * g->n_kv_heads, g->head_dim);
    pn_rope(c, q, n, p0 + t0, g->rope, g->n_heads, g->head_dim, g->q_dim);
    pn_rope(c, k, T, p0, g->rope, g->n_kv_heads, g->head_dim, g->kv_dim);
    pn_attn_from(c, l, q, k, v, T, p0, t0, att);
    if (!n) return;
    /* per channel, not per head: head_dim 1 is what makes it so */
    pn_head_gate(c, att, gate, n, g->q_dim, 1);
    pn_matmul(c, xn, att, &L->wo, n);
}

static void qwen35_linear(pn_ctx *c, const qwen35_layer *L, uint32_t l,
                          uint32_t T, uint32_t t0) {
    const qwen35_cfg *g = &g_cfg;
    float *qkv = c->s[0], *y = c->s[1], *z = c->s[2];
    float *a = c->s[3], *b = c->s[4], *o = c->s[5];
    uint32_t n = T - t0;
    float *xn = c->xn + (size_t)t0 * c->m->hidden;

    pn_matmul(c, qkv, c->xn, &L->lin_qkv, T);
    if (n) pn_matmul(c, z, xn, &L->lin_z, n);
    pn_matmul(c, a, c->xn, &L->lin_a, T);
    pn_matmul(c, b, c->xn, &L->lin_b, T);
    /* One convolution over all of q, k and v before they are split, so the
     * three views below are into one [T][conv_dim] buffer. */
    pn_conv_silu(c, l, &L->conv_w, qkv, g->conv_dim, T, y);
    /* q and k are adjacent in each row, so their heads normalize as one run */
    pn_l2norm_heads(c, y, T, 2 * g->lin_k_heads, g->lin_k_dim, g->conv_dim,
                    QWEN35_L2_EPS);
    /* the state has to see every column; its output is only read from t0 */
    pn_gated_delta(c, l, y, y + g->key_dim, y + 2 * g->key_dim, g->conv_dim,
                   a, b, &L->lin_A, &L->lin_dt, T, o);
    if (!n) return;
    o += (size_t)t0 * g->val_dim;
    /* The gated RMSNorm, in two ops: normalize per value head with a weight
     * that is *not* zero-centered, then z = silu(z) * normed. */
    pn_rmsnorm(c, o, o, &L->lin_norm, n * g->lin_v_heads, g->lin_v_dim);
    pn_swiglu(c, z, o, (size_t)n * g->val_dim);
    pn_matmul(c, xn, z, &L->lin_out, n);
}

static void qwen35_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    qwen35_layer *L = (qwen35_layer *)m->layers + l;
    const qwen35_cfg *g = &g_cfg;
    uint32_t t0 = pn_first_out(c, l, T), n = T - t0;
    float *x = c->x + (size_t)t0 * m->hidden, *xn = c->xn + (size_t)t0 * m->hidden;

    pn_rmsnorm(c, c->xn, c->x, &L->attn_norm, T, m->hidden);
    if (m->geom[l].kind == PN_LAYER_ATTN) qwen35_attn(c, L, l, T, p0, t0);
    else                                  qwen35_linear(c, L, l, T, t0);
    if (!n) return;
    pn_add(c, x, xn, (size_t)n * m->hidden);

    pn_rmsnorm(c, xn, x, &L->ffn_norm, n, m->hidden);
    pn_matmul(c, c->s[4], xn, &L->w_gate, n);
    pn_matmul(c, c->s[5], xn, &L->w_up, n);
    pn_swiglu(c, c->s[4], c->s[5], (size_t)n * g->intermediate);
    pn_matmul(c, xn, c->s[4], &L->w_down, n);
    pn_add(c, x, xn, (size_t)n * m->hidden);
}

/* the vision tower its files may carry: arch/qwen35_vision.c */
extern const pn_vision_arch pn_vision_qwen35;
static const pn_vision_arch *const qwen35_towers[] = { &pn_vision_qwen35, NULL };

const pn_arch pn_arch_qwen35 = { "qwen35", qwen35_bind, qwen35_layer_fwd, qwen35_towers };
