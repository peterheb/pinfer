/* The Gemma 4 block: EmbeddingGemma 2's text tower, and the E2B chat model.
 *
 * Every layer is three residual sub-blocks, and each one is "sandwiched": its
 * output is RMS-normed again before it is added back.
 *
 *   x += post_attn_norm(Attn(attn_norm(x)))
 *   x += post_ffn_norm(W_down(gelu_tanh(W_gate h) * W_up h)),  h = ffn_norm(x)
 *   x += post_ple_norm(W_ple_up(gelu_tanh(W_ple_gate x) * ple_l))
 *   x *= scalar_l
 *
 * The third is the per-layer embedding (PLE). ple_l is a 256- or 512-wide
 * signal for layer l made from the *input* embedding of the same token - a
 * projection of it, RMS-normed - so the layer is told again what token it is
 * working on, however far the residual stream has drifted. EmbeddingGemma 2
 * derives it from the input embedding alone. The chat model adds a second
 * term looked up by the token id in a table of its own, one 256-wide slice
 * per layer:
 *
 *   ple_l = ple_norm(W_ple_proj,l x0) + ple_table[token][l]
 *
 * (the 1/sqrt(2) that averages the two is in the converter, on ple_norm and
 * the table). That table is 262144 x 35 x 256 on E2B, 2.35B weights - more
 * than the rest of the model - and a token reads one row of it, 5 KB at
 * q4_k. So it is the file's cold tensor (pn_bind_cold): never streamed,
 * never warmed, and only the rows a prompt uses come off the card.
 *
 * scalar_l is a learned number per layer (0.11 to 0.97 in EmbeddingGemma 2),
 * not foldable into a norm because the PLE gate reads x unnormalised.
 *
 * Attention alternates sliding layers with full ones. The two kinds have
 * different shapes - EmbeddingGemma 2: 2 kv heads of 256 at rope theta 1e4
 * sliding, 1 of 512 at 1e6 full; E2B: 1 of 256 and 1 of 512 - so head_dim and
 * the kv count are per kind and the rope tables are two. q and k carry a
 * weighted RMSNorm per head, v an unweighted one (the converter writes its
 * weight as ones). Gemma does not divide the attention logit by
 * sqrt(head_dim); the converter multiplies q_norm by sqrt(head_dim) so that
 * core's attention, which does, ends up dividing by nothing.
 *
 * E2B's full layers rotate 128 of their 512 lanes, as lane pairs (i, i+256)
 * for i < 64 at 1/theta^(2i/512) - transformers' "proportional" rope. That is
 * core's partial rotary (pairs (i, i+64) of the first 128 lanes) once the
 * converter has moved lanes 256..319 of q and k to 64..127 and written theta
 * as theta^(1/4): a dot product does not care what order its lanes are in.
 *
 * Two things only the chat model has. Its last 20 layers have no k and v
 * projections: each attends over the cache of the last earlier layer of its
 * own kind (geom.kv_from, which the converter worked out), so they store
 * nothing and core gives them no cache. And those 20 have an MLP twice as
 * wide, which is only a matter of reading each layer's width off its tensor.
 *
 * The encoder (EmbeddingGemma 2, `bidirectional`) is driven layer by layer
 * over the whole input (core/forward.c, encode), the chat model chunk by
 * chunk like every other decoder; the layer below is the same for both.
 *
 * What the converter folds: the sqrt(hidden) embedding scale into the
 * embedding when there is no tied head that would need it unscaled (E2B has
 * one, so it is core's embed_scale there), the 1/sqrt(hidden) PLE projection
 * scale into the projection, and the table's own sqrt(256) into the table.
 * The final logit softcap of 30 is core's too (pn_softcap).
 */
#include "pinfer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    pn_tensor attn_norm, wq, wk, wv, q_norm, k_norm, v_norm, wo, post_attn_norm;
    pn_tensor ffn_norm, w_gate, w_up, w_down, post_ffn_norm;
    pn_tensor ple_proj, ple_gate, ple_up, post_ple_norm;
    float     scalar;
} gemma4_layer;

typedef struct {
    uint32_t n_heads, ple_dim;
    pn_tensor ple_norm;
    pn_tensor ple_table;      /* [vocab][n_layers * ple_dim]; .data NULL when absent */
    /* The input embedding of the positions the PLE projection reads. An
     * encoder visits a chunk once per layer (core/forward.c, encode), so it
     * keeps every position; a decoder runs all layers over one chunk before
     * the next and keeps that chunk's columns. */
    float   *x0;
    size_t   x0_rows;
    /* The chunk's token-table rows, turned layer-major - [layer][column]
     * [ple_dim] - so that each layer's slice of them is one run. */
    float   *tok_ple;
    size_t   tok_ple_cols;
} gemma4_cfg;

static gemma4_cfg g_cfg;

static void gemma4_bind(pn_model *m) {
    gemma4_cfg *g = &g_cfg;
    g->n_heads  = pn_param_u32(m, "n_heads");
    g->ple_dim  = pn_param_u32(m, "ple_dim");
    if (!g->n_heads || !g->ple_dim)
        pn_die("%s: invalid head count or PLE width", m->hdr.name);
    g->ple_norm = pn_bind_vector(m, "ple_norm", g->ple_dim);
    uint32_t window = pn_param_u32(m, "sliding_window");
    uint32_t hd_s = pn_param_u32(m, "head_dim"), kv_s = pn_param_u32(m, "n_kv_heads");
    uint32_t hd_f = pn_param_u32(m, "head_dim_full"), kv_f = pn_param_u32(m, "n_kv_heads_full");
    if (!hd_s || !hd_f || !kv_s || !kv_f || g->n_heads % kv_s || g->n_heads % kv_f
        || hd_s > PN_MAX_HEAD_DIM || hd_f > PN_MAX_HEAD_DIM)
        pn_die("%s: invalid attention geometry", m->hdr.name);
    uint32_t rope_s = pn_add_rope(m, pn_param_f32(m, "rope_theta_sliding"), hd_s);
    uint32_t rope_f = pn_add_rope(m, pn_param_f32(m, "rope_theta_full"),
                                  pn_param_u32_or(m, "rope_dim_full", hd_f));

    memset(&g->ple_table, 0, sizeof g->ple_table);
    uint32_t ple_width = pn_u32_mul(m, m->n_layers, g->ple_dim, "PLE table width");
    if (pn_has_tensor(m, "ple_table")) {
        g->ple_table = pn_bind_cold(m, "ple_table");
        if (g->ple_table.rows < m->vocab || g->ple_table.cols != ple_width)
            pn_die("%s: ple_table is %u wide, not %u layers of %u",
                   m->hdr.name, g->ple_table.cols, m->n_layers, g->ple_dim);
    }

    gemma4_layer *L = pn_alloc(pn_size_mul(m->n_layers, sizeof(gemma4_layer),
                                           "Gemma 4 layers"));
    m->layers = L;
    uint32_t widest_ffn = 0;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        char key[32];
        snprintf(key, sizeof key, "l%u.kv_from", l);
        uint32_t from = pn_param_u32_or(m, key, l);
        uint32_t kind = pn_param_layer_u32(m, l, "kind");
        if (kind != PN_KIND_ATTN && kind != PN_KIND_SLIDING)
            pn_die("%s: layer %u has kind %u, gemma4 knows 0 (full) and 1 (sliding)",
                   m->hdr.name, l, kind);
        int sliding = kind == PN_KIND_SLIDING;
        uint32_t hd = sliding ? hd_s : hd_f, kv = sliding ? kv_s : kv_f;
        uint32_t q_dim = pn_u32_mul(m, g->n_heads, hd, "query width");
        uint32_t kv_dim = pn_u32_mul(m, kv, hd, "key/value width");

        L[l].attn_norm      = pn_bind_layer_vector(m, l, "attn_norm", m->hidden);
        L[l].wq             = pn_bind_layer_matrix(m, l, "wq", q_dim, m->hidden);
        L[l].q_norm         = pn_bind_layer_vector(m, l, "q_norm", hd);
        if (from == l) {                 /* a layer that writes its own K and V */
            L[l].wk         = pn_bind_layer_matrix(m, l, "wk", kv_dim, m->hidden);
            L[l].wv         = pn_bind_layer_matrix(m, l, "wv", kv_dim, m->hidden);
            L[l].k_norm     = pn_bind_layer_vector(m, l, "k_norm", hd);
            L[l].v_norm     = pn_bind_layer_vector(m, l, "v_norm", hd);
        }
        L[l].wo             = pn_bind_layer_matrix(m, l, "wo", m->hidden, q_dim);
        L[l].post_attn_norm = pn_bind_layer_vector(m, l, "post_attn_norm", m->hidden);
        L[l].ffn_norm       = pn_bind_layer_vector(m, l, "ffn_norm", m->hidden);
        L[l].w_gate         = pn_bind_layer(m, l, "w_gate");
        if (L[l].w_gate.cols != m->hidden)
            pn_die("%s: layer %u MLP gate has %u columns, expected %u",
                   m->hdr.name, l, L[l].w_gate.cols, m->hidden);
        uint32_t inter = L[l].w_gate.rows;
        L[l].w_up           = pn_bind_layer_matrix(m, l, "w_up", inter, m->hidden);
        L[l].w_down         = pn_bind_layer_matrix(m, l, "w_down", m->hidden, inter);
        L[l].post_ffn_norm  = pn_bind_layer_vector(m, l, "post_ffn_norm", m->hidden);
        L[l].ple_proj       = pn_bind_layer_matrix(m, l, "ple_proj", g->ple_dim, m->hidden);
        L[l].ple_gate       = pn_bind_layer_matrix(m, l, "ple_gate", g->ple_dim, m->hidden);
        L[l].ple_up         = pn_bind_layer_matrix(m, l, "ple_up", m->hidden, g->ple_dim);
        L[l].post_ple_norm  = pn_bind_layer_vector(m, l, "post_ple_norm", m->hidden);
        L[l].scalar = *(const float *)pn_bind_layer_vector(m, l, "scalar", 1).data;
        widest_ffn = pn_max_u32(widest_ffn, L[l].w_gate.rows);
        m->geom[l].kind       = PN_LAYER_ATTN;
        m->geom[l].n_heads    = g->n_heads;
        m->geom[l].n_kv_heads = sliding ? kv_s : kv_f;
        m->geom[l].head_dim   = sliding ? hd_s : hd_f;
        m->geom[l].window     = sliding ? window : 0;
        m->geom[l].rope       = sliding ? rope_s : rope_f;
        m->geom[l].kv_from    = from;
    }

    uint32_t q_dim = pn_u32_mul(m, g->n_heads, hd_s > hd_f ? hd_s : hd_f,
                                "maximum query width");
    m->max_act = pn_max_u32(pn_max_u32(m->hidden, q_dim), widest_ffn);
    m->widest  = m->max_act;
    /* token_ple looks the table's rows up into s[0], n_layers * ple_dim wide.
     * E2B's double-width MLP (12288) covered its 8960; E4B's 10240 does not
     * cover its 10752. It is a lookup, not a matmul input, so widest stays. */
    if (g->ple_table.data)
        m->max_act = pn_max_u32(m->max_act, ple_width);
}

/* The token-table rows of the chunk's T columns, looked up once at layer 0
 * through scratch the first sub-block has not started on yet. */
static void token_ple(pn_ctx *c, uint32_t T) {
    gemma4_cfg *g = &g_cfg;
    uint32_t L = c->m->n_layers, D = g->ple_dim;
    if (T > g->tok_ple_cols) {
        free(g->tok_ple);
        size_t n = pn_size_mul(L, T, "token PLE buffer");
        n = pn_size_mul(n, D, "token PLE buffer");
        g->tok_ple = pn_alloc(pn_size_mul(n, sizeof(float), "token PLE buffer"));
        g->tok_ple_cols = T;
    }
    float *rows = c->s[0];                     /* [T][L * D] */
    pn_lookup(c, rows, &g->ple_table, c->tok, T);
    for (uint32_t l = 0; l < L; l++)
        for (uint32_t t = 0; t < T; t++)
            memcpy(g->tok_ple + ((size_t)l * T + t) * D,
                   rows + (size_t)t * L * D + (size_t)l * D, D * sizeof(float));
}

static void gemma4_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    gemma4_layer *L = (gemma4_layer *)m->layers + l;
    gemma4_cfg *g = &g_cfg;
    const pn_layer_geom *geo = &m->geom[l];
    uint32_t hd = geo->head_dim, nkv = geo->n_kv_heads, H = m->hidden;
    uint32_t q_dim = g->n_heads * hd, kv_dim = nkv * hd, ffn = L->w_gate.rows;
    int own_kv = geo->kv_from == l;
    float *q = c->s[0], *k = c->s[1], *v = c->s[2], *att = c->s[3];
    uint32_t t0 = pn_first_out(c, l, T), n = T - t0;
    float *x = c->x + (size_t)t0 * H, *xn = c->xn + (size_t)t0 * H;
    size_t base = m->bidir ? p0 : 0;       /* the chunk's first row of x0 */

    if (l == 0) {
        if (base + T > g->x0_rows) {
            g->x0_rows = base + T;
            size_t n = pn_size_mul(g->x0_rows, H, "PLE input buffer");
            size_t bytes = pn_size_mul(n, sizeof(float), "PLE input buffer");
            g->x0 = realloc(g->x0, bytes);
            if (!g->x0) pn_die("gemma4: out of memory for the PLE inputs");
        }
        memcpy(g->x0 + base * H, c->x, (size_t)T * H * sizeof(float));
        if (g->ple_table.data) token_ple(c, T);
    }
    if (!n && !own_kv) return;             /* nothing to store, nothing to produce */

    pn_rmsnorm(c, c->xn, c->x, &L->attn_norm, T, H);
    if (n) pn_matmul(c, q, xn, &L->wq, n);
    if (own_kv) {
        pn_matmul(c, k, c->xn, &L->wk, T);
        pn_matmul(c, v, c->xn, &L->wv, T);
    }
    if (n) pn_rmsnorm(c, q, q, &L->q_norm, n * g->n_heads, hd);
    if (own_kv) {
        pn_rmsnorm(c, k, k, &L->k_norm, T * nkv, hd);
        pn_rmsnorm(c, v, v, &L->v_norm, T * nkv, hd);
    }
    pn_rope(c, q, n, p0 + t0, geo->rope, g->n_heads, hd, q_dim);
    if (own_kv) pn_rope(c, k, T, p0, geo->rope, nkv, hd, kv_dim);
    pn_attn_from(c, l, q, own_kv ? k : NULL, own_kv ? v : NULL, T, p0, t0, att);
    if (!n) return;
    pn_matmul(c, xn, att, &L->wo, n);
    pn_rmsnorm(c, xn, xn, &L->post_attn_norm, n, H);
    pn_add(c, x, xn, (size_t)n * H);

    pn_rmsnorm(c, xn, x, &L->ffn_norm, n, H);
    pn_matmul(c, c->s[4], xn, &L->w_gate, n);
    pn_matmul(c, c->s[5], xn, &L->w_up, n);
    pn_geglu_tanh(c, c->s[4], c->s[5], (size_t)n * ffn);
    pn_matmul(c, xn, c->s[4], &L->w_down, n);
    pn_rmsnorm(c, xn, xn, &L->post_ffn_norm, n, H);
    pn_add(c, x, xn, (size_t)n * H);

    /* the PLE sub-block: this layer's slice of the input embedding's
     * projection, normed, plus its slice of the token's table row if the
     * file has one, gates a bottleneck of the residual stream */
    float *ple = c->s[0], *gate = c->s[1];
    pn_matmul(c, ple, g->x0 + (base + t0) * H, &L->ple_proj, n);
    pn_rmsnorm(c, ple, ple, &g->ple_norm, n, g->ple_dim);
    if (g->ple_table.data)
        pn_add(c, ple, g->tok_ple + ((size_t)l * T + t0) * g->ple_dim, (size_t)n * g->ple_dim);
    pn_matmul(c, gate, x, &L->ple_gate, n);
    pn_geglu_tanh(c, gate, ple, (size_t)n * g->ple_dim);
    pn_matmul(c, xn, gate, &L->ple_up, n);
    pn_rmsnorm(c, xn, xn, &L->post_ple_norm, n, H);
    pn_add(c, x, xn, (size_t)n * H);

    pn_scale(c, x, L->scalar, (size_t)n * H);
}

extern const pn_vision_arch pn_vision_gemma4;    /* arch/gemma4_vision.c */
static const pn_vision_arch *const gemma4_towers[] = { &pn_vision_gemma4, NULL };

const pn_arch pn_arch_gemma4 = { "gemma4", gemma4_bind, gemma4_layer_fwd, gemma4_towers };
