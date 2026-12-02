/* Ling 3.0 (BailingMoeV3): a hybrid of Kimi Delta Attention and multi-head
 * latent attention, three to one, with a mixture of experts for an MLP.
 *
 * Every layer is `h = x + Op(attn_norm(x))` then `y = h + FFN(ffn_norm(h))`.
 * Op is KDA in three layers of four and MLA in the fourth; FFN is a dense
 * SwiGLU in the first `dense_layers` and a mixture of experts after
 * (core/moe.c). The converter (tools/pinfer_tools/arch_ling3.py) has already
 * put every tensor in the shape these ops want.
 *
 * KDA is Qwen3.5's linear layer with three differences. q, k and v are three
 * projections stacked into one, each with its own convolution, which over
 * stacked channels is the same depthwise convolution Qwen3.5 runs. The decay
 * is per key channel rather than per head (pn_kda). And the output gate is a
 * sigmoid, not a SiLU: o = rmsnorm(o) * sigmoid(z), which is pn_head_gate with
 * a head of one lane.
 *
 * MLA compresses k and v: x goes to a 512-wide latent and an RMSNorm, and
 * per-head k and v come out of that by two matmuls. A 64-lane rotated part of
 * k comes from x directly and is shared by every head. q is low-rank too
 * (1536 -> 256 -> norm -> 16 heads of 192). The engine runs it as ordinary
 * attention over the expanded k and v, 16 heads of 192 lanes: the shared
 * rotated lanes are copied into each head, and v's 128 lanes are padded to
 * 192 with zeros that wo's zero columns ignore. Only six of the 24 layers
 * have a cache at all, so expanding it costs 74 KB a token rather than the
 * latent's 7. Each head's output then takes a sigmoid gate of its own.
 */
#include "pinfer.h"

#include <string.h>

typedef struct {
    pn_tensor attn_norm, ffn_norm;
    /* KDA */
    pn_tensor lin_qkv, conv_w, lin_f, lin_b, lin_A, lin_dt, lin_z, lin_norm, lin_out;
    /* MLA */
    pn_tensor q_a, q_a_norm, q_b, kv_a, k_pe, kv_a_norm, k_b, v_b, attn_gate, wo;
    /* the MLP: dense, or the experts */
    pn_tensor w_gate, w_up, w_down;
    pn_tensor router, router_bias, exp_gu, exp_down;
    pn_moe_spec moe;
    int kda, dense;
} ling3_layer;

typedef struct {
    uint32_t n_heads, d;                 /* KDA: heads of d lanes for q, k and v */
    uint32_t qk, rope_dim, v_dim, q_rank, kv_rank, rope;
    uint32_t intermediate, dense_layers;
    float    lower;
} ling3_cfg;

static ling3_cfg g_cfg;

#define LING3_L2_EPS 1e-6f   /* fla's l2norm, inside the KDA kernel */

static void ling3_bind(pn_model *m) {
    ling3_cfg *g = &g_cfg;
    uint32_t H = m->hidden;
    g->n_heads      = pn_param_u32(m, "n_heads");
    g->d            = pn_param_u32(m, "lin_k_dim");
    g->qk           = pn_param_u32(m, "head_dim");
    g->rope_dim     = pn_param_u32(m, "rope_dim");
    g->v_dim        = pn_param_u32(m, "v_dim");
    g->q_rank       = pn_param_u32(m, "q_rank");
    g->kv_rank      = pn_param_u32(m, "kv_rank");
    g->intermediate = pn_param_u32(m, "intermediate");
    g->dense_layers = pn_param_u32(m, "dense_layers");
    g->lower        = pn_param_f32(m, "kda_lower");
    uint32_t conv_width = pn_param_u32(m, "conv_width");
    uint32_t E = pn_param_u32(m, "n_experts"), F = pn_param_u32(m, "expert_dim");
    uint32_t D = g->n_heads;
    if (!D || !g->d || !g->qk || g->rope_dim > g->qk || g->v_dim > g->qk
        || g->qk > PN_MAX_HEAD_DIM || !conv_width || !g->q_rank || !g->kv_rank
        || g->d > PN_MAX_LIN_DIM || !E || E > PN_MAX_EXPERTS || !F)
        pn_die("%s: invalid KDA, MLA or expert geometry", m->hdr.name);
    /* every width below is a product of the file's numbers: checked once here,
     * so the bindings and the scratch sizes after it cannot wrap */
    uint32_t wd = pn_u32_mul(m, D, g->d, "KDA width"), qd = pn_u32_mul(m, D, g->qk, "MLA width");
    uint32_t wd3 = pn_u32_mul(m, 3, wd, "KDA qkv width"), F2 = pn_u32_mul(m, 2, F, "expert gate+up");
    uint32_t gu_rows = pn_u32_mul(m, E + 1, F2, "expert gate+up rows");
    uint32_t dn_rows = pn_u32_mul(m, E + 1, H, "expert down rows");
    g->rope = pn_add_rope(m, pn_param_f32(m, "rope_theta"), g->rope_dim);

    ling3_layer *L = pn_alloc(pn_size_mul(m->n_layers, sizeof(ling3_layer), "Ling 3 layers"));
    m->layers = L;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        uint32_t kind = pn_param_layer_u32(m, l, "kind");
        L[l].attn_norm = pn_bind_layer_vector(m, l, "attn_norm", H);
        L[l].ffn_norm  = pn_bind_layer_vector(m, l, "ffn_norm", H);
        if (kind == PN_KIND_LINEAR) {
            L[l].kda      = 1;
            L[l].lin_qkv  = pn_bind_layer_matrix(m, l, "lin_qkv", wd3, H);
            L[l].conv_w   = pn_bind_layer_f32_matrix(m, l, "conv_w", wd3, conv_width);
            L[l].lin_f    = pn_bind_layer_matrix(m, l, "lin_f", wd, H);
            L[l].lin_b    = pn_bind_layer_f32_matrix(m, l, "lin_b", D, H);
            L[l].lin_A    = pn_bind_layer_vector(m, l, "lin_A", D);
            L[l].lin_dt   = pn_bind_layer_vector(m, l, "lin_dt", wd);
            L[l].lin_z    = pn_bind_layer_matrix(m, l, "lin_z", wd, H);
            L[l].lin_norm = pn_bind_layer_vector(m, l, "lin_norm", g->d);
            L[l].lin_out  = pn_bind_layer_matrix(m, l, "lin_out", H, wd);
            m->geom[l].kind          = PN_LAYER_LINEAR;
            m->geom[l].conv_width    = conv_width;
            m->geom[l].conv_channels = wd3;
            m->geom[l].lin_k_heads   = D;
            m->geom[l].lin_v_heads   = D;
            m->geom[l].lin_k_dim     = g->d;
            m->geom[l].lin_v_dim     = g->d;
        } else if (kind == PN_KIND_ATTN) {
            L[l].kda       = 0;
            L[l].q_a       = pn_bind_layer_matrix(m, l, "q_a", g->q_rank, H);
            L[l].q_a_norm  = pn_bind_layer_vector(m, l, "q_a_norm", g->q_rank);
            L[l].q_b       = pn_bind_layer_matrix(m, l, "q_b", qd, g->q_rank);
            L[l].kv_a      = pn_bind_layer_matrix(m, l, "kv_a", g->kv_rank, H);
            L[l].k_pe      = pn_bind_layer_matrix(m, l, "k_pe", g->rope_dim, H);
            L[l].kv_a_norm = pn_bind_layer_vector(m, l, "kv_a_norm", g->kv_rank);
            L[l].k_b       = pn_bind_layer_matrix(m, l, "k_b", D * (g->qk - g->rope_dim), g->kv_rank);
            L[l].v_b       = pn_bind_layer_matrix(m, l, "v_b", D * g->v_dim, g->kv_rank);
            L[l].attn_gate = pn_bind_layer_f32_matrix(m, l, "attn_gate", D, H);
            L[l].wo        = pn_bind_layer_matrix(m, l, "wo", H, qd);
            m->geom[l].kind       = PN_LAYER_ATTN;
            m->geom[l].n_heads    = D;
            m->geom[l].n_kv_heads = D;
            m->geom[l].head_dim   = g->qk;
            m->geom[l].window     = 0;
            m->geom[l].rope       = g->rope;
        } else {
            pn_die("%s: layer %u has kind %u; ling3 knows 0 (MLA) and 3 (KDA)",
                   m->hdr.name, l, kind);
        }
        L[l].dense = l < g->dense_layers;
        if (L[l].dense) {
            L[l].w_gate = pn_bind_layer_matrix(m, l, "w_gate", g->intermediate, H);
            L[l].w_up   = pn_bind_layer_matrix(m, l, "w_up", g->intermediate, H);
            L[l].w_down = pn_bind_layer_matrix(m, l, "w_down", H, g->intermediate);
        } else {
            L[l].router      = pn_bind_layer_f32_matrix(m, l, "router", E, H);
            L[l].router_bias = pn_bind_layer_vector(m, l, "router_bias", E);
            L[l].exp_gu      = pn_bind_layer_matrix(m, l, "exp_gu", gu_rows, H);
            L[l].exp_down    = pn_bind_layer_matrix(m, l, "exp_down", dn_rows, F);
            L[l].moe = (pn_moe_spec){
                .router = &L[l].router, .bias = &L[l].router_bias,
                .gu = &L[l].exp_gu, .down = &L[l].exp_down,
                .n_experts = E, .top_k = pn_param_u32(m, "top_k"),
                .n_group = pn_param_u32(m, "n_group"),
                .topk_group = pn_param_u32(m, "topk_group"),
                .dim = F, .shared = 1, .scale = pn_param_f32(m, "routed_scale"),
                .norm_eps = 1e-20f };   /* modeling_bailing_moe_v3.py's */
            pn_moe_validate(m, &L[l].moe);
            pn_moe_mark(m, &L[l].moe);
        }
    }
    /* Every width a chunk's scratch row holds: the KDA qkv projection is the
     * widest output for Ling-3.0-tiny (3 * 2048), but a file sets the MLA
     * ranks, the expert's gate+up (2F, the shared expert's rows in h on the
     * per-expert path) and the router's E too, and each must fit c->s[] and
     * c->xq or the chunk overruns them. */
    m->max_act = pn_max_u32(pn_max_u32(pn_max_u32(wd3, qd), pn_max_u32(g->intermediate, E)),
                            pn_max_u32(pn_max_u32(g->q_rank, g->kv_rank), pn_max_u32(F2, H)));
    m->widest  = pn_max_u32(pn_max_u32(pn_max_u32(H, g->intermediate), pn_max_u32(qd, wd)),
                            pn_max_u32(pn_max_u32(g->q_rank, g->kv_rank), F));
}

static void ling3_kda(pn_ctx *c, const ling3_layer *L, uint32_t l, uint32_t T, uint32_t t0) {
    const ling3_cfg *g = &g_cfg;
    uint32_t D = g->n_heads, wd = D * g->d, n = T - t0;
    float *qkv = c->s[0], *y = c->s[1], *f = c->s[2], *b = c->s[3], *z = c->s[4], *o = c->s[5];
    float *xn = c->xn + (size_t)t0 * c->m->hidden;

    pn_matmul(c, qkv, c->xn, &L->lin_qkv, T);
    pn_matmul(c, f, c->xn, &L->lin_f, T);
    pn_matmul(c, b, c->xn, &L->lin_b, T);
    if (n) pn_matmul(c, z, xn, &L->lin_z, n);
    pn_conv_silu(c, l, &L->conv_w, qkv, 3 * wd, T, y);
    /* q and k are adjacent in each row and normalize as one run of heads */
    pn_l2norm_heads(c, y, T, 2 * D, g->d, 3 * wd, LING3_L2_EPS);
    pn_kda(c, l, y, y + wd, y + 2 * wd, 3 * wd, f, b, &L->lin_A, &L->lin_dt,
           g->lower, T, o);
    if (!n) return;
    o += (size_t)t0 * wd;
    pn_rmsnorm(c, o, o, &L->lin_norm, n * D, g->d);
    pn_head_gate(c, o, z, n, wd, 1);          /* a sigmoid per channel */
    pn_matmul(c, xn, o, &L->lin_out, n);
}

static void ling3_mla(pn_ctx *c, const ling3_layer *L, uint32_t l,
                      uint32_t T, uint32_t p0, uint32_t t0) {
    const ling3_cfg *g = &g_cfg;
    uint32_t D = g->n_heads, qk = g->qk, rd = g->rope_dim, nope = qk - rd, vd = g->v_dim;
    uint32_t qd = D * qk, n = T - t0;
    float *xn = c->xn + (size_t)t0 * c->m->hidden;
    float *qa = c->s[0], *q = c->s[1], *ck = c->s[2], *kpe = c->s[4], *kn = c->s[5];

    if (n) {
        pn_matmul(c, qa, xn, &L->q_a, n);
        pn_rmsnorm(c, qa, qa, &L->q_a_norm, n, g->q_rank);
        pn_matmul(c, q, qa, &L->q_b, n);
        pn_rope(c, q, n, p0 + t0, g->rope, D, qk, qd);
    }
    pn_matmul(c, ck, c->xn, &L->kv_a, T);
    pn_matmul(c, kpe, c->xn, &L->k_pe, T);
    pn_rope(c, kpe, T, p0, g->rope, 1, rd, rd);
    pn_rmsnorm(c, ck, ck, &L->kv_a_norm, T, g->kv_rank);
    float *v = c->s[0];                       /* qa is spent */
    pn_matmul(c, kn, ck, &L->k_b, T);
    pn_matmul(c, v, ck, &L->v_b, T);

    /* per head [rotated, shared | nope] for k, and v padded to qk */
    float *K = c->s[2], *V = c->s[3];
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t h = 0; h < D; h++) {
            float *kr = K + (size_t)t * qd + (size_t)h * qk;
            memcpy(kr, kpe + (size_t)t * rd, rd * sizeof *kr);
            memcpy(kr + rd, kn + ((size_t)t * D + h) * nope, nope * sizeof *kr);
            float *vr = V + (size_t)t * qd + (size_t)h * qk;
            memcpy(vr, v + ((size_t)t * D + h) * vd, vd * sizeof *vr);
            memset(vr + vd, 0, (qk - vd) * sizeof *vr);
        }
    float *att = c->s[4];                     /* kpe is spent */
    pn_attn_from(c, l, q, K, V, T, p0, t0, att);
    if (!n) return;
    float *gate = c->s[5];                    /* kn is spent */
    pn_matmul(c, gate, xn, &L->attn_gate, n);
    pn_head_gate(c, att, gate, n, D, qk);
    pn_matmul(c, xn, att, &L->wo, n);
}

static void ling3_layer_fwd(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    ling3_layer *L = (ling3_layer *)m->layers + l;
    const ling3_cfg *g = &g_cfg;
    uint32_t t0 = pn_first_out(c, l, T), n = T - t0, H = m->hidden;
    float *x = c->x + (size_t)t0 * H, *xn = c->xn + (size_t)t0 * H;

    pn_rmsnorm(c, c->xn, c->x, &L->attn_norm, T, H);
    if (L->kda) ling3_kda(c, L, l, T, t0);
    else        ling3_mla(c, L, l, T, p0, t0);
    if (!n) return;
    pn_add(c, x, xn, (size_t)n * H);

    pn_rmsnorm(c, xn, x, &L->ffn_norm, n, H);
    if (L->dense) {
        pn_matmul(c, c->s[4], xn, &L->w_gate, n);
        pn_matmul(c, c->s[5], xn, &L->w_up, n);
        pn_swiglu(c, c->s[4], c->s[5], (size_t)n * g->intermediate);
        pn_matmul(c, xn, c->s[4], &L->w_down, n);
        pn_add(c, x, xn, (size_t)n * H);
    } else {
        pn_moe(c, &L->moe, xn, n, c->s[4]);
        pn_add(c, x, c->s[4], (size_t)n * H);
    }
}

const pn_arch pn_arch_ling3 = { "ling3", ling3_bind, ling3_layer_fwd, NULL };
