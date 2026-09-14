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
 * all three of them together; q and k are l2-normalised; and then a per-head
 * [128][128] fp32 state is carried forward by the delta rule. That state is
 * the whole of what such a layer remembers, so eighteen of the twenty-four
 * layers cost 1.05 MB each whatever the context length is and only six of them
 * have a KV cache at all. Their output is normalised by a *gated* RMSNorm,
 * which is an ordinary RMSNorm followed by pn_swiglu against a fourth
 * projection - `silu(z) * normed` is exactly what pn_swiglu(z, normed) is.
 *
 * The zero-centred norms (the model multiplies by 1 + w, not w) are folded by
 * the converter, so every norm below is a plain pn_rmsnorm.
 */
#include "pinfer.h"

#include <stdio.h>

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
    uint32_t key_dim, val_dim, conv_dim, conv_width, rope;
} qwen35_cfg;

static qwen35_cfg g_cfg;

/* The kinds the file speaks, which are not the kinds core caches by: the
 * format numbers attention 0 and gated-delta linear attention 3, because 1 and
 * 2 are already spoken for by sliding attention and the LFM2 short conv. */
enum { QWEN35_KIND_ATTN = 0, QWEN35_KIND_LINEAR = 3 };

/* l2norm's epsilon, which is the kernel's and not the model's rms_norm_eps;
 * they happen to be the same number here and are not the same quantity. */
#define QWEN35_L2_EPS 1e-6f

static uint32_t max_u32(uint32_t a, uint32_t b) { return a > b ? a : b; }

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
    g->conv_width   = pn_param_u32(m, "conv_width");
    g->q_dim   = g->n_heads * g->head_dim;
    g->kv_dim  = g->n_kv_heads * g->head_dim;
    g->key_dim = g->lin_k_heads * g->lin_k_dim;
    g->val_dim = g->lin_v_heads * g->lin_v_dim;
    g->conv_dim = 2 * g->key_dim + g->val_dim;
    if (g->lin_v_heads % g->lin_k_heads)
        pn_die("%s: %u value heads do not divide into %u key heads",
               m->hdr.name, g->lin_v_heads, g->lin_k_heads);
    /* Partial rotary: the first `rope_dim` lanes of a 256-lane head are
     * rotated and the rest pass through, which is what pn_rope does with a
     * table narrower than the head. */
    g->rope = pn_add_rope(m, pn_param_f32(m, "rope_theta"),
                          pn_param_u32(m, "rope_dim"));

    qwen35_layer *L = pn_alloc((size_t)m->n_layers * sizeof(qwen35_layer));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        char key[32];
        snprintf(key, sizeof key, "l%u.kind", l);
        uint32_t kind = pn_param_u32(m, key);

        L[l].attn_norm = pn_bind_layer(m, l, "attn_norm");
        if (kind == QWEN35_KIND_ATTN) {
            L[l].wq        = pn_bind_layer(m, l, "wq");
            L[l].wk        = pn_bind_layer(m, l, "wk");
            L[l].wv        = pn_bind_layer(m, l, "wv");
            L[l].wo        = pn_bind_layer(m, l, "wo");
            L[l].q_norm    = pn_bind_layer(m, l, "q_norm");
            L[l].k_norm    = pn_bind_layer(m, l, "k_norm");
            L[l].attn_gate = pn_bind_layer(m, l, "attn_gate");

            m->geom[l].kind       = PN_LAYER_ATTN;
            m->geom[l].n_heads    = g->n_heads;
            m->geom[l].n_kv_heads = g->n_kv_heads;
            m->geom[l].head_dim   = g->head_dim;
            m->geom[l].window     = 0;   /* the attention layers are global */
            m->geom[l].rope       = g->rope;
        } else if (kind == QWEN35_KIND_LINEAR) {
            L[l].lin_qkv  = pn_bind_layer(m, l, "lin_qkv");
            L[l].lin_z    = pn_bind_layer(m, l, "lin_z");
            L[l].lin_b    = pn_bind_layer(m, l, "lin_b");
            L[l].lin_a    = pn_bind_layer(m, l, "lin_a");
            L[l].conv_w   = pn_bind_layer(m, l, "conv_w");
            L[l].lin_A    = pn_bind_layer(m, l, "lin_A");
            L[l].lin_dt   = pn_bind_layer(m, l, "lin_dt");
            L[l].lin_norm = pn_bind_layer(m, l, "lin_norm");
            L[l].lin_out  = pn_bind_layer(m, l, "lin_out");

            m->geom[l].kind          = PN_LAYER_LINEAR;
            m->geom[l].conv_width    = g->conv_width;
            m->geom[l].conv_channels = g->conv_dim;
            m->geom[l].lin_k_heads   = g->lin_k_heads;
            m->geom[l].lin_v_heads   = g->lin_v_heads;
            m->geom[l].lin_k_dim     = g->lin_k_dim;
            m->geom[l].lin_v_dim     = g->lin_v_dim;
        } else {
            pn_die("%s: layer %u has kind %u, qwen35 knows 0 (attention) and "
                   "3 (linear attention)", m->hdr.name, l, kind);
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
    /* The embedding has 248320 rows and the tokenizer reaches far fewer; the
     * rows past its last token were never trained. Trimming the lm_head here
     * is what keeps them out of the softmax. */
    m->lm_head.rows = m->vocab;

    /* The linear layers' qkv projection is the widest output in the model:
     * q, k and v stacked, produced in one matmul. */
    m->max_act = max_u32(g->conv_dim, max_u32(g->intermediate, g->q_dim));
    m->widest  = max_u32(max_u32(m->hidden, g->intermediate),
                         max_u32(g->q_dim, g->val_dim));
}

/* Both operators leave their result in c->xn, which the residual add then
 * folds back into the stream. */

static void qwen35_attn(pn_ctx *c, const qwen35_layer *L, uint32_t l,
                        uint32_t T, uint32_t p0) {
    const qwen35_cfg *g = &g_cfg;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];
    /* the gate is as wide as the attention output and is consumed before the
     * MLP needs this buffer back */
    float *gate = c->s[4];

    pn_matmul(c, q, c->xn, &L->wq, T);
    pn_matmul(c, k, c->xn, &L->wk, T);
    pn_matmul(c, v, c->xn, &L->wv, T);
    pn_matmul(c, gate, c->xn, &L->attn_gate, T);
    /* One weight of head_dim floats, shared by every head and applied before
     * the rotation: T*n_heads rows of head_dim is the same memory as T rows of
     * n_heads*head_dim, so no gather is needed. */
    pn_rmsnorm(c, q, q, &L->q_norm, T * g->n_heads, g->head_dim);
    pn_rmsnorm(c, k, k, &L->k_norm, T * g->n_kv_heads, g->head_dim);
    pn_rope(c, q, T, p0, g->rope, g->n_heads, g->head_dim, g->q_dim);
    pn_rope(c, k, T, p0, g->rope, g->n_kv_heads, g->head_dim, g->kv_dim);
    pn_attn(c, l, q, g->q_dim, k, v, g->kv_dim, T, p0, att);
    /* per channel, not per head: head_dim 1 is what makes it so */
    pn_head_gate(c, att, gate, T, g->q_dim, 1);
    pn_matmul(c, c->xn, att, &L->wo, T);
}

static void qwen35_linear(pn_ctx *c, const qwen35_layer *L, uint32_t l, uint32_t T) {
    const qwen35_cfg *g = &g_cfg;
    float *qkv = c->s[0], *y = c->s[1], *z = c->s[2];
    float *a = c->s[3], *b = c->s[4], *o = c->s[5];

    pn_matmul(c, qkv, c->xn, &L->lin_qkv, T);
    pn_matmul(c, z, c->xn, &L->lin_z, T);
    pn_matmul(c, a, c->xn, &L->lin_a, T);
    pn_matmul(c, b, c->xn, &L->lin_b, T);
    /* One convolution over all of q, k and v before they are split, so the
     * three views below are into one [T][conv_dim] buffer. */
    pn_conv_silu(c, l, &L->conv_w, qkv, g->conv_dim, T, y);
    pn_l2norm_heads(c, y, T, g->lin_k_heads, g->lin_k_dim, g->conv_dim, QWEN35_L2_EPS);
    pn_l2norm_heads(c, y + g->key_dim, T, g->lin_k_heads, g->lin_k_dim,
                    g->conv_dim, QWEN35_L2_EPS);
    pn_gated_delta(c, l, y, y + g->key_dim, y + 2 * g->key_dim, g->conv_dim,
                   a, b, &L->lin_A, &L->lin_dt, T, o);
    /* The gated RMSNorm, in two ops: normalise per value head with a weight
     * that is *not* zero-centred, then z = silu(z) * normed. */
    pn_rmsnorm(c, o, o, &L->lin_norm, T * g->lin_v_heads, g->lin_v_dim);
    pn_swiglu(c, z, o, (size_t)T * g->val_dim);
    pn_matmul(c, c->xn, z, &L->lin_out, T);
}

static void qwen35_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    qwen35_layer *L = (qwen35_layer *)m->layers + l;
    const qwen35_cfg *g = &g_cfg;

    pn_rmsnorm(c, c->xn, c->x, &L->attn_norm, T, m->hidden);
    if (m->geom[l].kind == PN_LAYER_ATTN) qwen35_attn(c, L, l, T, p0);
    else                                  qwen35_linear(c, L, l, T);
    pn_add(c, c->x, c->xn, (size_t)T * m->hidden);

    pn_rmsnorm(c, c->xn, c->x, &L->ffn_norm, T, m->hidden);
    pn_matmul(c, c->s[4], c->xn, &L->w_gate, T);
    pn_matmul(c, c->s[5], c->xn, &L->w_up, T);
    pn_swiglu(c, c->s[4], c->s[5], (size_t)T * g->intermediate);
    pn_matmul(c, c->xn, c->s[4], &L->w_down, T);
    pn_add(c, c->x, c->xn, (size_t)T * m->hidden);
}

const pn_arch pn_arch_qwen35 = { "qwen35", qwen35_bind, qwen35_layer_fwd };
