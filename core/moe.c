/* A mixture of experts (the MLP of Ling 3.0 and of LFM2.5-8B-A1B): which
 * experts each token goes to, and running them.
 *
 * The routing is DeepSeek-V3's, as Ling 3.0 writes it. A router matrix gives
 * each of n_experts a logit and a sigmoid makes it a score. A learned bias is
 * added for *choosing* only: the experts are cut into n_group groups, a group
 * is ranked by the sum of its two best biased scores, the best topk_group
 * groups stay, and the top_k best biased scores among their experts are the
 * picks. Each pick is then weighed by its unbiased score, normalized over the
 * picks (their sum plus norm_eps: 1e-20 in DeepSeek-V3's code, 1e-6 in
 * LFM2-MoE's) and multiplied by `scale`. A shared expert, stored after the
 * routed ones in the same tensors, is applied to every token at weight 1.
 * LFM2-MoE's routing is this rule with one group and no shared expert.
 *
 * Each expert is the same SwiGLU block as a dense MLP, at width F, with its
 * gate and up rows stacked: expert e is rows [e*2F, (e+1)*2F) of `gu` and
 * rows [e*hidden, (e+1)*hidden) of `down`. A pn_tensor that points into the
 * middle of the stack is an ordinary matrix to pn_matmul, so an expert is two
 * matmuls and nothing new in the backend.
 *
 * One token (decode) runs its top_k + shared experts as two pool rounds
 * (pn_matmul_experts): every expert's gate and up rows against the one x,
 * then every expert's down rows against its own SwiGLU output. Ling 3.0's
 * experts are 1024 and 1536 rows, and eighteen rounds a layer cost more than
 * the rows: decode 150 -> 198 tok/s on the M4 Pro, 13.9 -> 14.2 on a Pi 5,
 * where the memory system is already the limit (backend/neon-dp/CLIMB.md,
 * 2026-11-27). A chunk of T tokens is
 * grouped by expert instead: an expert's tokens are gathered into
 * consecutive rows, so each expert is one matmul over all the columns that
 * chose it, and the result is scattered back weighted. Both paths add an
 * expert's contribution to a token in the same order - routed experts by
 * index, then the shared one - so the two agree to the bit.
 *
 * Scratch: c->s[0..3]. x and out must be neither. */
#include "pinfer.h"
#include "pnf.h"
#include "kernels.h"

#include "libm.h"      /* pn_expf: the same router bits on every libc */

#include <math.h>
#include <string.h>

static pn_tensor expert_view(const pn_tensor *w, uint32_t e, uint32_t rows) {
    pn_tensor v = *w;
    v.data = (const uint8_t *)w->data + (size_t)e * rows * pn_row_bytes(w->type, w->cols);
    v.rows = rows;
    v.name = NULL;
    return v;
}

/* One token's picks from its logits [n_experts]: the expert indices in
 * ascending order and their weights, top_k of them. */
static void route(const pn_moe_spec *s, const float *logit, const float *bias,
                  uint32_t *pick, float *w) {
    uint32_t E = s->n_experts, G = s->n_group, per = E / G, K = s->top_k;
    float sc[PN_MAX_EXPERTS], sb[PN_MAX_EXPERTS], gs[PN_MAX_EXPGROUP];
    for (uint32_t e = 0; e < E; e++) {
        sc[e] = 1.0f / (1.0f + pn_expf(-logit[e]));
        sb[e] = sc[e] + bias[e];
    }
    for (uint32_t g = 0; g < G; g++) {
        float a = -INFINITY, b = -INFINITY;     /* the group's two best */
        for (uint32_t i = 0; i < per; i++) {
            float v = sb[g * per + i];
            if (v > a) b = a, a = v;
            else if (v > b) b = v;
        }
        gs[g] = a + b;
    }
    /* Each pass takes the first candidate still free and then anything
     * strictly better, so a NaN score (which compares false with everything)
     * still yields a pick and every pass takes a new one: topk_group groups
     * and then top_k experts, always (pn_moe_validate guarantees the kept
     * groups hold top_k). Ties go to the lower index, as torch.topk's do. */
    uint8_t keep[PN_MAX_EXPGROUP] = {0};
    for (uint32_t n = 0; n < s->topk_group; n++) {
        uint32_t best = G;
        for (uint32_t g = 0; g < G; g++)
            if (!keep[g] && (best == G || gs[g] > gs[best])) best = g;
        keep[best] = 1;
    }
    uint8_t took[PN_MAX_EXPERTS] = {0};
    for (uint32_t n = 0; n < K; n++) {
        uint32_t best = E;
        for (uint32_t e = 0; e < E; e++)
            if (keep[e / per] && !took[e] && (best == E || sb[e] > sb[best])) best = e;
        took[best] = 1;
    }
    float sum = 0;
    uint32_t n = 0;
    for (uint32_t e = 0; e < E; e++)
        if (took[e]) pick[n] = e, sum += sc[e], n++;
    for (uint32_t i = 0; i < K; i++)
        w[i] = sc[pick[i]] / (sum + s->norm_eps) * s->scale;
}

/* silu(gate) * up per gathered row, into consecutive rows of F for the
 * down projection: h is [n][2F] in, dst [n][F] out. */
typedef struct { float *h, *dst; uint32_t F; } glu_job;

static void glu_rows(void *ud, uint32_t r0, uint32_t r1) {
    glu_job *j = ud;
    for (uint32_t r = r0; r < r1; r++) {
        float *row = j->h + (size_t)r * 2 * j->F;
        pn_k_swiglu(row, row + j->F, j->F);
        memcpy(j->dst + (size_t)r * j->F, row, j->F * sizeof *row);
    }
}

/* out[rows] += w * y for the n gathered rows of y */
static void scatter(float *out, const float *y, const uint32_t *tok, const float *w,
                    uint32_t n, uint32_t H) {
    for (uint32_t r = 0; r < n; r++) {
        float *o = out + (size_t)tok[r] * H;
        const float *src = y + (size_t)r * H;
        float wr = w[r];
        for (uint32_t i = 0; i < H; i++) o[i] += wr * src[i];
    }
}

void pn_moe_validate(const pn_model *m, const pn_moe_spec *s) {
    uint32_t E = s->n_experts, G = s->n_group, K = s->top_k, KG = s->topk_group;
    if (!E || E > PN_MAX_EXPERTS || !G || G > PN_MAX_EXPGROUP || E % G
        || !KG || KG > G || !K || K > PN_MAX_TOPK || K > KG * (E / G)
        || !s->dim || s->shared > 1 || !isfinite(s->scale))
        pn_die("%s: %u experts in %u groups, top %u of the best %u groups, width %u: "
               "not a routing this build runs (at most %u experts, %u groups, top %u)",
               m->hdr.name, E, G, K, KG, s->dim, PN_MAX_EXPERTS, PN_MAX_EXPGROUP, PN_MAX_TOPK);
}

void pn_moe(pn_ctx *c, const pn_moe_spec *s, const float *x, uint32_t T, float *out) {
    pn_model *m = c->m;
    uint32_t H = m->hidden, E = s->n_experts, K = s->top_k, F = s->dim;
    float *logits = c->s[0], *gx = c->s[1], *h = c->s[2], *y = c->s[3];

    pn_matmul(c, logits, x, s->router, T);
    const float *bias = (const float *)s->bias->data;

    /* the picks, per token, kept at the end of the logits row they came from */
    uint32_t pick[PN_MAX_TOPK];
    float    w[PN_MAX_TOPK + 1];
    memset(out, 0, (size_t)T * H * sizeof *out);

    if (T == 1) {
        /* the picks and the shared expert, nine matmuls of x as one, then
         * nine of their own SwiGLU outputs as one */
        route(s, logits, bias, pick, w);
        uint32_t ex[PN_MAX_TOPK + 1], zero[PN_MAX_TOPK + 1], col[PN_MAX_TOPK + 1],
                 one[PN_MAX_TOPK + 1], n = 0;
        for (uint32_t i = 0; i < K; i++) ex[n++] = pick[i];
        if (s->shared) w[n] = 1.0f, ex[n++] = E;
        for (uint32_t i = 0; i < n; i++) zero[i] = 0, col[i] = i, one[i] = 1;
        pn_matmul_experts(c, h, x, 1, s->gu, 2 * F, ex, zero, col, one, n);
        for (uint32_t i = 0; i < n; i++) {
            float *r = h + (size_t)i * 2 * F;
            pn_k_swiglu(r, r + F, F);
            memmove(gx + (size_t)i * F, r, F * sizeof *r);
        }
        pn_act_drop(c);
        pn_matmul_experts(c, y, gx, n, s->down, H, ex, col, col, one, n);
        pn_act_drop(c);
        for (uint32_t i = 0; i < n; i++) {
            uint32_t t0 = 0;
            scatter(out, y + (size_t)i * H, &t0, &w[i], 1, H);
        }
        return;
    }

    /* a chunk: every token's picks, then each expert's list of tokens,
     * experts ascending and the shared one last */
    if (T > PN_CHUNK) pn_die("moe: %u columns, more than a chunk", T);
    uint32_t tpick[PN_CHUNK][PN_MAX_TOPK];
    float    twt[PN_CHUNK][PN_MAX_TOPK];
    for (uint32_t t = 0; t < T; t++)
        route(s, logits + (size_t)t * E, bias, tpick[t], twt[t]);

    static _Thread_local uint32_t first[PN_MAX_EXPERTS + 1], tok[PN_CHUNK * (PN_MAX_TOPK + 1)];
    static _Thread_local float    wt[PN_CHUNK * (PN_MAX_TOPK + 1)];
    uint32_t NE = E + (s->shared ? 1 : 0), cnt[PN_MAX_EXPERTS + 1] = {0};
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t i = 0; i < K; i++) cnt[tpick[t][i]]++;
    if (s->shared) cnt[E] = T;
    first[0] = 0;
    for (uint32_t e = 0; e < NE; e++) first[e + 1] = first[e] + cnt[e];
    memset(cnt, 0, sizeof cnt);
    for (uint32_t t = 0; t < T; t++) {            /* tokens ascending within an expert */
        for (uint32_t i = 0; i < K; i++) {
            uint32_t e = tpick[t][i], r = first[e] + cnt[e]++;
            tok[r] = t, wt[r] = twt[t][i];
        }
        if (s->shared) { uint32_t r = first[E] + cnt[E]++; tok[r] = t, wt[r] = 1.0f; }
    }

    /* Experts in waves where the backend says a pool round is the dearer
     * thing (pn_k_batch_experts): each wave two rounds of pn_matmul_experts
     * over as many gathered rows as the scratch and the quantized
     * activations hold. Otherwise each expert is two matmuls over the
     * columns that chose it, which keeps every thread on one small block of
     * activations. Both add a token's experts in the same order. */
    if (pn_k_batch_experts()) {
        size_t s_cap = (size_t)c->chunk * m->max_act, budget = s_cap / H;
        if (s_cap / (2 * F) < budget) budget = s_cap / (2 * F);
        if (pn_act_room(c, H) < budget) budget = pn_act_room(c, H);
        if (budget < T) pn_die("moe: scratch holds %zu gathered rows, a chunk is %u", budget, T);
        uint32_t ex[PN_MAX_EXPERTS + 1], xc[PN_MAX_EXPERTS + 1], nc[PN_MAX_EXPERTS + 1];
        for (uint32_t e0 = 0; e0 < NE;) {
            uint32_t n = 0, e1 = e0, base = first[e0];
            while (e1 < NE && first[e1 + 1] - base <= budget) {
                if (cnt[e1]) ex[n] = e1, xc[n] = first[e1] - base, nc[n] = cnt[e1], n++;
                e1++;
            }
            uint32_t rows = first[e1] - base;
            for (uint32_t r = 0; r < rows; r++)
                memcpy(gx + (size_t)r * H, x + (size_t)tok[base + r] * H, H * sizeof *gx);
            pn_act_drop(c);
            pn_matmul_experts(c, h, gx, rows, s->gu, 2 * F, ex, xc, xc, nc, n);
            glu_job g = { h, gx, F };
            pn_parallel_for(rows, rows * F * 6, glu_rows, &g);
            pn_act_drop(c);
            pn_matmul_experts(c, y, gx, rows, s->down, H, ex, xc, xc, nc, n);
            pn_act_drop(c);
            scatter(out, y, tok + base, wt + base, rows, H);
            e0 = e1;
        }
        return;
    }
    for (uint32_t e = 0; e < NE; e++) {
        if (!cnt[e]) continue;
        uint32_t n = cnt[e], base = first[e];
        for (uint32_t r = 0; r < n; r++)
            memcpy(gx + (size_t)r * H, x + (size_t)tok[base + r] * H, H * sizeof *gx);
        pn_act_drop(c);
        pn_tensor gu = expert_view(s->gu, e, 2 * F), dn = expert_view(s->down, e, H);
        pn_matmul(c, h, gx, &gu, n);
        glu_job g = { h, gx, F };
        pn_parallel_for(n, n * F * 6, glu_rows, &g);
        pn_act_drop(c);
        pn_matmul(c, y, gx, &dn, n);
        scatter(out, y, tok + base, wt + base, n, H);
    }
}

void pn_moe_mark(pn_model *m, const pn_moe_spec *s) {
    const void *bank[2] = { s->gu->data, s->down->data };
    for (int i = 0; i < 2; i++) {
        if (m->n_sparse == sizeof m->sparse / sizeof m->sparse[0])
            pn_die("moe: more expert banks than %u layers hold", PN_MAX_LAYERS);
        m->sparse[m->n_sparse].data = bank[i];
        m->sparse[m->n_sparse].read = s->top_k + s->shared;
        m->sparse[m->n_sparse++].of = s->n_experts + s->shared;
    }
}
