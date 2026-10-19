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
 * the 230M, 350M, 1.2B and 2.6B, and the text halves of LFM2.5-VL, all load the
 * same module with different mixes.
 */
#include "pinfer.h"

typedef struct {
    pn_tensor op_norm;                          /* both kinds */
    pn_tensor wq, wk, wv, wo, q_norm, k_norm;   /* attention layers */
    pn_tensor conv_in, conv_w, conv_out;        /* conv layers */
    pn_tensor ffn_norm, w_gate, w_up, w_down;
} lfm2_layer;

typedef struct {
    uint32_t n_heads, n_kv_heads, head_dim, intermediate, q_dim, kv_dim, rope;
} lfm2_cfg;

static lfm2_cfg g_cfg;

static void lfm2_bind(pn_model *m) {
    lfm2_cfg *g = &g_cfg;
    g->n_heads      = pn_param_u32(m, "n_heads");
    g->n_kv_heads   = pn_param_u32(m, "n_kv_heads");
    g->head_dim     = pn_param_u32(m, "head_dim");
    g->intermediate = pn_param_u32(m, "intermediate");
    if (!g->n_heads || !g->n_kv_heads || !g->head_dim || !g->intermediate
        || g->n_heads % g->n_kv_heads || g->head_dim > PN_MAX_HEAD_DIM)
        pn_die("%s: invalid attention or MLP geometry", m->hdr.name);
    g->q_dim        = pn_u32_mul(m, g->n_heads, g->head_dim, "query width");
    g->kv_dim       = pn_u32_mul(m, g->n_kv_heads, g->head_dim, "key/value width");
    g->rope = pn_add_rope(m, pn_param_f32(m, "rope_theta"), g->head_dim);
    uint32_t conv_width = pn_param_u32(m, "conv_width");
    if (!conv_width) pn_die("%s: conv_width is zero", m->hdr.name);
    uint32_t conv_dim = pn_u32_mul(m, 3, m->hidden, "convolution projection width");

    lfm2_layer *L = pn_alloc(pn_size_mul(m->n_layers, sizeof(lfm2_layer), "LFM2 layers"));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        uint32_t kind = pn_param_layer_u32(m, l, "kind");

        /* The operator norm carries the attention layers' name on every layer:
         * one canonical name for the thing in that position of the block. */
        L[l].op_norm = pn_bind_layer_vector(m, l, "attn_norm", m->hidden);
        if (kind == PN_KIND_ATTN) {
            L[l].wq     = pn_bind_layer_matrix(m, l, "wq", g->q_dim, m->hidden);
            L[l].wk     = pn_bind_layer_matrix(m, l, "wk", g->kv_dim, m->hidden);
            L[l].wv     = pn_bind_layer_matrix(m, l, "wv", g->kv_dim, m->hidden);
            L[l].wo     = pn_bind_layer_matrix(m, l, "wo", m->hidden, g->q_dim);
            L[l].q_norm = pn_bind_layer_vector(m, l, "q_norm", g->head_dim);
            L[l].k_norm = pn_bind_layer_vector(m, l, "k_norm", g->head_dim);

            m->geom[l].kind       = PN_LAYER_ATTN;
            m->geom[l].n_heads    = g->n_heads;
            m->geom[l].n_kv_heads = g->n_kv_heads;
            m->geom[l].head_dim   = g->head_dim;
            m->geom[l].window     = 0;    /* the attention layers see everything */
            m->geom[l].rope       = g->rope;
        } else if (kind == PN_KIND_CONV) {
            L[l].conv_in  = pn_bind_layer_matrix(m, l, "conv_in", conv_dim, m->hidden);
            L[l].conv_w   = pn_bind_layer_f32_matrix(m, l, "conv_w", m->hidden, conv_width);
            L[l].conv_out = pn_bind_layer_matrix(m, l, "conv_out", m->hidden, m->hidden);

            m->geom[l].kind          = PN_LAYER_CONV;
            m->geom[l].conv_width    = conv_width;
            m->geom[l].conv_channels = m->hidden;
        } else {
            pn_die("%s: layer %u has kind %u, lfm2 knows 0 (attention) and 2 (conv)",
                   m->hdr.name, l, kind);
        }

        L[l].ffn_norm = pn_bind_layer_vector(m, l, "ffn_norm", m->hidden);
        L[l].w_gate   = pn_bind_layer_matrix(m, l, "w_gate", g->intermediate, m->hidden);
        L[l].w_up     = pn_bind_layer_matrix(m, l, "w_up", g->intermediate, m->hidden);
        L[l].w_down   = pn_bind_layer_matrix(m, l, "w_down", m->hidden, g->intermediate);
    }

    /* The conv's in_proj is the widest output in the model: three gates at
     * hidden width, produced in one matmul. */
    m->max_act = pn_max_u32(pn_max_u32(conv_dim, g->intermediate), g->q_dim);
    m->widest  = pn_max_u32(pn_max_u32(m->hidden, g->intermediate), g->q_dim);
}

/* Both operators leave their result in c->xn, which the residual add then
 * folds back into the stream. `t0` is the first column anything reads after
 * this layer: 0, except on the last layer of a prompt (pn_first_out), where
 * an operator still has to leave behind what the next token will need. */

static void lfm2_attn(pn_ctx *c, const lfm2_layer *L, uint32_t l,
                      uint32_t T, uint32_t p0, uint32_t t0) {
    const lfm2_cfg *g = &g_cfg;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];
    float *xn = c->xn + (size_t)t0 * c->m->hidden;
    uint32_t n = T - t0;

    /* every column's K and V go into the cache; q only where it is read */
    if (n) pn_matmul(c, q, xn, &L->wq, n);
    pn_matmul(c, k, c->xn, &L->wk, T);
    pn_matmul(c, v, c->xn, &L->wv, T);
    /* One weight of head_dim floats, shared by every head and applied before
     * the rotation: T*n_heads rows of head_dim is the same memory as T rows
     * of n_heads*head_dim, so no gather is needed. */
    pn_rmsnorm(c, q, q, &L->q_norm, n * g->n_heads, g->head_dim);
    pn_rmsnorm(c, k, k, &L->k_norm, T * g->n_kv_heads, g->head_dim);
    pn_rope(c, q, n, p0 + t0, g->rope, g->n_heads, g->head_dim, g->q_dim);
    pn_rope(c, k, T, p0, g->rope, g->n_kv_heads, g->head_dim, g->kv_dim);
    pn_attn_from(c, l, q, k, v, T, p0, t0, att);
    if (n) pn_matmul(c, xn, att, &L->wo, n);
}

/* The first column a conv layer needs the input of, when columns t0.. are
 * read. Output t reads the gated input at t-(K-1)..t, and the carry the next
 * chunk starts from is the input at the last K-1 columns, so nothing before
 * t0-(K-1) is needed: on the last layer of a prompt, three columns of a
 * chunk rather than all of them, and two for a chunk nobody reads. */
static uint32_t conv_first_in(const pn_model *m, uint32_t l, uint32_t t0) {
    uint32_t h = m->geom[l].conv_width - 1;
    return t0 > h ? t0 - h : 0;
}

static void lfm2_conv(pn_ctx *c, const lfm2_layer *L, uint32_t l,
                      uint32_t T, uint32_t t0) {
    uint32_t D = c->m->hidden, s = conv_first_in(c->m, l, t0);
    float *bcx = c->s[0], *y = c->s[1];

    /* in_proj produces B, C and the signal stacked in that order, so the three
     * views share one row of 3*hidden floats and the signal comes last. */
    pn_matmul(c, bcx, c->xn + (size_t)s * D, &L->conv_in, T - s);
    /* Started at column s > 0, the conv takes the carry from before the chunk
     * as the history of its first K-1 columns, so their outputs are wrong.
     * They are columns before t0, which nothing reads; the outputs from t0
     * on and the carry left behind are the floats a full pass computes. */
    pn_shortconv(c, l, &L->conv_w, bcx, bcx + D, bcx + 2 * D, 3 * D, T - s, y);
    if (t0 < T)
        pn_matmul(c, c->xn + (size_t)t0 * D, y + (size_t)(t0 - s) * D,
                  &L->conv_out, T - t0);
}

static void lfm2_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    lfm2_layer *L = (lfm2_layer *)m->layers + l;
    const lfm2_cfg *g = &g_cfg;
    int attn = m->geom[l].kind == PN_LAYER_ATTN;
    uint32_t t0 = pn_first_out(c, l, T), n = T - t0;
    uint32_t s = attn ? 0 : conv_first_in(m, l, t0);   /* first column normed */
    float *x = c->x + (size_t)t0 * m->hidden, *xn = c->xn + (size_t)t0 * m->hidden;

    pn_rmsnorm(c, c->xn + (size_t)s * m->hidden, c->x + (size_t)s * m->hidden,
               &L->op_norm, T - s, m->hidden);
    if (attn) lfm2_attn(c, L, l, T, p0, t0);
    else      lfm2_conv(c, L, l, T, t0);
    if (!n) return;
    pn_add(c, x, xn, (size_t)n * m->hidden);

    pn_rmsnorm(c, xn, x, &L->ffn_norm, n, m->hidden);
    pn_matmul(c, c->s[4], xn, &L->w_gate, n);
    pn_matmul(c, c->s[5], xn, &L->w_up, n);
    pn_swiglu(c, c->s[4], c->s[5], (size_t)n * g->intermediate);
    pn_matmul(c, xn, c->s[4], &L->w_down, n);
    pn_add(c, x, xn, (size_t)n * m->hidden);
}

/* the vision tower an LFM2.5-VL file carries: arch/lfm2_vision.c */
extern const pn_vision_arch pn_vision_lfm2;

const pn_arch pn_arch_lfm2 = { "lfm2", lfm2_bind, lfm2_layer_fwd, &pn_vision_lfm2 };
