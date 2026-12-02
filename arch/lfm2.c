/* The LFM2 / LFM2.5 / LFM3 block: a hybrid stack where most layers replace
 * attention with a short depthwise convolution.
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
 *
 * LFM3 (LFM3-1.7B, and LFM3-VL-2B's text half) is the same block with three
 * things added, each one a param or a tensor the file carries rather than a
 * module of its own:
 *
 *   - a third kind of layer, sliding-window attention (kind 1), with its own
 *     rope. LFM3-1.7B's 24 layers are 13 conv, 6 full attention and 5 that
 *     look back 256 positions at most, so core gives those a ring of that
 *     size and only six layers' caches grow with the context;
 *   - a sigmoid gate on each head's attention output, one scalar a head
 *     from the operator norm's output (attn_gate: Spark's gate, arch/spark.c);
 *   - sandwich norms: the operator's output and the MLP's are RMS-normed
 *     again before they join the residual stream (sandwich_norm: Gemma 4's
 *     post norms, arch/gemma4.c).
 *
 * Its conv is seven taps wide rather than three, which is a param already
 * (core's pn_shortconv takes up to PN_K_CONV_MAX). The two ropes are one per
 * attention kind: the sliding layers rotate the whole head at theta 1e4; the
 * full layers rotate half of it at 1e6 in transformers' "proportional"
 * layout, lane pairs (i, i + 64) for i < 32 at 1/theta^(2i/128). That is
 * core's partial rotary (pairs (i, i + 32) of the first 64 lanes) once the
 * converter has moved lanes 64..95 of q and k down to 32..63 and written
 * theta as theta^(1/2) - the move Gemma 4 E2B's full layers make - so the
 * file's `rope_theta` and `rope_dim` are what core rotates with, not the
 * checkpoint's numbers.
 *
 * LFM2.5-8B-A1B (and LFM2.5-24B-A2B, the same block deeper and with twice
 * the experts) keeps the block and swaps the MLP: the first `dense_layers`
 * layers have the SwiGLU above, and every later one a mixture of experts,
 * each expert the same SwiGLU at width `expert_dim` (core/moe.c). The
 * router picks `top_k` of `n_experts` by sigmoid score plus a bias that
 * only chooses, then weighs the picks by their unbiased scores normalized
 * to sum to one: Ling 3.0's rule with a single group and no shared expert.
 * The 8B reads 1.5B of its 8.3B parameters a token.
 */
#include "pinfer.h"

typedef struct {
    pn_tensor op_norm;                          /* every kind */
    pn_tensor wq, wk, wv, wo, q_norm, k_norm;   /* attention layers, both kinds */
    pn_tensor gate;                             /* ...and their head gate (LFM3) */
    pn_tensor conv_in, conv_w, conv_out;        /* conv layers */
    pn_tensor ffn_norm, w_gate, w_up, w_down;
    pn_tensor post_attn_norm, post_ffn_norm;    /* sandwich norms (LFM3) */
    pn_tensor router, router_bias, exp_gu, exp_down;   /* the experts (LFM2-MoE) */
    pn_moe_spec moe;
    int dense;                                  /* the SwiGLU, not the experts */
} lfm2_layer;

typedef struct {
    uint32_t n_heads, n_kv_heads, head_dim, intermediate, q_dim, kv_dim;
    uint32_t gated, sandwich;                   /* LFM3's head gate and post norms */
    uint32_t dense_layers;                      /* n_layers, but for an LFM2-MoE */
} lfm2_cfg;

static lfm2_cfg g_cfg;

/* A 0/1 switch from the file; any other value is a file this module does not
 * know how to run, and is refused rather than read as on. */
static uint32_t flag(const pn_model *m, const char *key) {
    uint32_t v = pn_param_u32_or(m, key, 0);
    if (v > 1) pn_die("%s: %s is %u, not 0 or 1", m->hdr.name, key, v);
    return v;
}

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
    g->gated        = flag(m, "attn_gate");
    g->sandwich     = flag(m, "sandwich_norm");
    /* The full layers' rotary width, after the converter's lane move: the
     * whole head on LFM2, which records none */
    uint32_t rope_dim = pn_param_u32_or(m, "rope_dim", g->head_dim);
    if (rope_dim > g->head_dim)
        pn_die("%s: rope_dim %u is wider than a head of %u", m->hdr.name, rope_dim, g->head_dim);
    uint32_t rope_full = pn_add_rope(m, pn_param_f32(m, "rope_theta"), rope_dim);
    uint32_t conv_width = pn_param_u32(m, "conv_width");
    if (!conv_width) pn_die("%s: conv_width is zero", m->hdr.name);
    uint32_t conv_dim = pn_u32_mul(m, 3, m->hidden, "convolution projection width");

    /* An LFM2-MoE file names its experts; any other has none and every layer
     * is dense. The widths are products of the file's numbers, checked here
     * so the bindings below cannot wrap. */
    uint32_t E = pn_param_u32_or(m, "n_experts", 0), F = 0, F2 = 0, gu_rows = 0, dn_rows = 0;
    g->dense_layers = m->n_layers;
    if (E) {
        g->dense_layers = pn_param_u32(m, "dense_layers");
        F = pn_param_u32(m, "expert_dim");
        if (E > PN_MAX_EXPERTS || !F || g->dense_layers > m->n_layers)
            pn_die("%s: %u experts of width %u after %u dense layers: not a mixture "
                   "this build runs", m->hdr.name, E, F, g->dense_layers);
        F2      = pn_u32_mul(m, 2, F, "expert gate+up");
        gu_rows = pn_u32_mul(m, E, F2, "expert gate+up rows");
        dn_rows = pn_u32_mul(m, E, m->hidden, "expert down rows");
    }

    /* Read only where a layer is sliding: an LFM2 file records neither. */
    uint32_t window = 0, rope_slide = 0;
    for (uint32_t l = 0; l < m->n_layers; l++)
        if (pn_param_layer_u32(m, l, "kind") == PN_KIND_SLIDING && !window) {
            window = pn_param_u32(m, "sliding_window");
            if (!window) pn_die("%s: sliding_window is zero", m->hdr.name);
            rope_slide = pn_add_rope(m, pn_param_f32(m, "rope_theta_sliding"), g->head_dim);
        }

    lfm2_layer *L = pn_alloc(pn_size_mul(m->n_layers, sizeof(lfm2_layer), "LFM2 layers"));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        uint32_t kind = pn_param_layer_u32(m, l, "kind");

        /* The operator norm carries the attention layers' name on every layer:
         * one canonical name for the thing in that position of the block. */
        L[l].op_norm = pn_bind_layer_vector(m, l, "attn_norm", m->hidden);
        if (kind == PN_KIND_ATTN || kind == PN_KIND_SLIDING) {
            int sliding = kind == PN_KIND_SLIDING;
            L[l].wq     = pn_bind_layer_matrix(m, l, "wq", g->q_dim, m->hidden);
            L[l].wk     = pn_bind_layer_matrix(m, l, "wk", g->kv_dim, m->hidden);
            L[l].wv     = pn_bind_layer_matrix(m, l, "wv", g->kv_dim, m->hidden);
            L[l].wo     = pn_bind_layer_matrix(m, l, "wo", m->hidden, g->q_dim);
            L[l].q_norm = pn_bind_layer_vector(m, l, "q_norm", g->head_dim);
            L[l].k_norm = pn_bind_layer_vector(m, l, "k_norm", g->head_dim);
            /* one row per head into a sigmoid: f32, as Spark's is, and the
             * QAD file's Q4_0 gate dequantizes to it exactly */
            if (g->gated)
                L[l].gate = pn_bind_layer_f32_matrix(m, l, "gate", g->n_heads, m->hidden);

            m->geom[l].kind       = PN_LAYER_ATTN;
            m->geom[l].n_heads    = g->n_heads;
            m->geom[l].n_kv_heads = g->n_kv_heads;
            m->geom[l].head_dim   = g->head_dim;
            m->geom[l].window     = sliding ? window : 0;   /* else: everything */
            m->geom[l].rope       = sliding ? rope_slide : rope_full;
        } else if (kind == PN_KIND_CONV) {
            L[l].conv_in  = pn_bind_layer_matrix(m, l, "conv_in", conv_dim, m->hidden);
            L[l].conv_w   = pn_bind_layer_f32_matrix(m, l, "conv_w", m->hidden, conv_width);
            L[l].conv_out = pn_bind_layer_matrix(m, l, "conv_out", m->hidden, m->hidden);

            m->geom[l].kind          = PN_LAYER_CONV;
            m->geom[l].conv_width    = conv_width;
            m->geom[l].conv_channels = m->hidden;
        } else {
            pn_die("%s: layer %u has kind %u, lfm2 knows 0 (attention), 1 (sliding) "
                   "and 2 (conv)", m->hdr.name, l, kind);
        }

        L[l].ffn_norm = pn_bind_layer_vector(m, l, "ffn_norm", m->hidden);
        L[l].dense    = l < g->dense_layers;
        if (L[l].dense) {
            L[l].w_gate = pn_bind_layer_matrix(m, l, "w_gate", g->intermediate, m->hidden);
            L[l].w_up   = pn_bind_layer_matrix(m, l, "w_up", g->intermediate, m->hidden);
            L[l].w_down = pn_bind_layer_matrix(m, l, "w_down", m->hidden, g->intermediate);
        } else {
            /* the router in f32, as Ling's is: 32 rows of 2048 a layer on the
             * 8B, and its picks are where a near-tie turns into a different
             * expert (README, "LFM2.5-8B-A1B") */
            L[l].router      = pn_bind_layer_f32_matrix(m, l, "router", E, m->hidden);
            L[l].router_bias = pn_bind_layer_vector(m, l, "router_bias", E);
            L[l].exp_gu      = pn_bind_layer_matrix(m, l, "exp_gu", gu_rows, m->hidden);
            L[l].exp_down    = pn_bind_layer_matrix(m, l, "exp_down", dn_rows, F);
            L[l].moe = (pn_moe_spec){
                .router = &L[l].router, .bias = &L[l].router_bias,
                .gu = &L[l].exp_gu, .down = &L[l].exp_down,
                .n_experts = E, .top_k = pn_param_u32(m, "top_k"),
                .n_group = 1, .topk_group = 1, .dim = F, .shared = 0,
                .scale = pn_param_f32(m, "routed_scale"),
                .norm_eps = 1e-6f };    /* modeling_lfm2_moe.py's */
            pn_moe_validate(m, &L[l].moe);
            pn_moe_mark(m, &L[l].moe);
        }
        if (g->sandwich) {
            L[l].post_attn_norm = pn_bind_layer_vector(m, l, "post_attn_norm", m->hidden);
            L[l].post_ffn_norm  = pn_bind_layer_vector(m, l, "post_ffn_norm", m->hidden);
        }
    }

    /* The conv's in_proj is the widest output in the model: three gates at
     * hidden width, produced in one matmul. An expert's gate+up rows and the
     * router's logits are outputs too, and an expert's width an input. */
    m->max_act = pn_max_u32(pn_max_u32(pn_max_u32(conv_dim, g->intermediate), g->q_dim),
                            pn_max_u32(F2, E));
    m->widest  = pn_max_u32(pn_max_u32(pn_max_u32(m->hidden, g->intermediate), g->q_dim), F);
}

/* Both operators leave their result in c->xn, which the residual add then
 * folds back into the stream. `t0` is the first column anything reads after
 * this layer: 0, except on the last layer of a prompt (pn_first_out), where
 * an operator still has to leave behind what the next token will need. */

static void lfm2_attn(pn_ctx *c, const lfm2_layer *L, uint32_t l,
                      uint32_t T, uint32_t p0, uint32_t t0) {
    const lfm2_cfg *g = &g_cfg;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];
    /* the gate's n_heads scalars a column, used up before the MLP wants s[4] */
    float *gate = c->s[4];
    float *xn = c->xn + (size_t)t0 * c->m->hidden;
    uint32_t n = T - t0;
    uint32_t rope = c->m->geom[l].rope;

    /* every column's K and V go into the cache; q only where it is read, and
     * the gate beside it, from the same int8 copy of xn */
    if (n) pn_matmul(c, q, xn, &L->wq, n);
    if (n && g->gated) pn_matmul(c, gate, xn, &L->gate, n);
    pn_matmul(c, k, c->xn, &L->wk, T);
    pn_matmul(c, v, c->xn, &L->wv, T);
    /* One weight of head_dim floats, shared by every head and applied before
     * the rotation: T*n_heads rows of head_dim is the same memory as T rows
     * of n_heads*head_dim, so no gather is needed. */
    pn_rmsnorm(c, q, q, &L->q_norm, n * g->n_heads, g->head_dim);
    pn_rmsnorm(c, k, k, &L->k_norm, T * g->n_kv_heads, g->head_dim);
    pn_rope(c, q, n, p0 + t0, rope, g->n_heads, g->head_dim, g->q_dim);
    pn_rope(c, k, T, p0, rope, g->n_kv_heads, g->head_dim, g->kv_dim);
    pn_attn_from(c, l, q, k, v, T, p0, t0, att);
    if (!n) return;
    if (g->gated) pn_head_gate(c, att, gate, n, g->n_heads, g->head_dim);
    pn_matmul(c, xn, att, &L->wo, n);
}

/* The first column a conv layer needs the input of, when columns t0.. are
 * read. Output t reads the gated input at t-(K-1)..t, and the carry the next
 * chunk starts from is the input at the last K-1 columns, so nothing before
 * t0-(K-1) is needed: on the last layer of a prompt, three columns of a
 * chunk rather than all of them, and two for a chunk nobody reads (seven and
 * six on LFM3, whose conv is seven taps wide). */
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
    if (g->sandwich) pn_rmsnorm(c, xn, xn, &L->post_attn_norm, n, m->hidden);
    pn_add(c, x, xn, (size_t)n * m->hidden);

    pn_rmsnorm(c, xn, x, &L->ffn_norm, n, m->hidden);
    float *f = xn;
    if (L->dense) {
        pn_matmul(c, c->s[4], xn, &L->w_gate, n);
        pn_matmul(c, c->s[5], xn, &L->w_up, n);
        pn_swiglu(c, c->s[4], c->s[5], (size_t)n * g->intermediate);
        pn_matmul(c, xn, c->s[4], &L->w_down, n);
    } else {
        f = c->s[4];
        pn_moe(c, &L->moe, xn, n, f);
    }
    if (g->sandwich) pn_rmsnorm(c, f, f, &L->post_ffn_norm, n, m->hidden);
    pn_add(c, x, f, (size_t)n * m->hidden);
}

/* The vision towers its files carry, by v.tower: LFM2.5-VL's SigLIP2
 * (arch/lfm2_vision.c) and LFM3-VL's own (arch/lfm2_lfm3_vision.c). */
extern const pn_vision_arch pn_vision_lfm2, pn_vision_lfm3;
static const pn_vision_arch *const lfm2_towers[] = { &pn_vision_lfm2, &pn_vision_lfm3, NULL };

const pn_arch pn_arch_lfm2 = { "lfm2", lfm2_bind, lfm2_layer_fwd, lfm2_towers };
