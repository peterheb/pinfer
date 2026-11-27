/* The generic transformer loop: the KV cache, the scratch, the chunk loop,
 * and the op set the architecture modules are written in terms of.
 *
 * Two regimes, and nearly every decision below follows from the split:
 *
 *   decode  - one token at a time, so every weight is read once and used
 *             once. Pure DRAM streaming; the memory system is the whole speed
 *             limit and the kernels only have to keep up with it.
 *   prefill - a prompt runs in chunks of c->chunk columns, so each weight row
 *             is read once and reused across the chunk. Everything comes out
 *             of cache and the cost is instructions, not bytes.
 *
 * Nothing in this file is specific to a model family or to a machine: the
 * arch supplies the layer body, the backend supplies the functions that touch
 * bytes, and what is left is the same for all of them.
 */
#include "pinfer.h"
#include "kernels.h"
#include "libm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>

/* ----------------------------------------------------------- numerics -- */

/* the float sigmoid, on core/libm.h's exp */
static inline float sigmoidf(float x) { return 1.0f / (1.0f + pn_expf(-x)); }

/* The sum of squares is accumulated in double. It costs nothing - one norm is
 * `hidden` adds against a matmul's millions - and it makes the norm the one
 * step in the layer that is identical on every backend and in the numpy
 * reference, which is worth having when a logit is off by 1e-2 and the
 * question is where.
 *
 * `groups` cuts the row into that many equal chunks and gives each chunk its
 * own scale, which is what K2-Horizon's layernorm_num_groups asks for. The
 * weight stays full width and is applied after, exactly as the reference
 * does it. groups == 1 is the ordinary whole-row norm and runs the same three
 * lines over the same range in the same order, so a file that records no
 * group count computes the identical bits it did before this existed. */
void pn_rmsnorm_row(float *out, const float *x, const float *w,
                    uint32_t n, uint32_t groups, float eps) {
    uint32_t g = n / groups;
    for (uint32_t k = 0; k < n; k += g) {
        double ss = 0;
        for (uint32_t i = k; i < k + g; i++) ss += (double)x[i] * (double)x[i];
        float scale = 1.0f / sqrtf((float)(ss / (double)g) + eps);
        for (uint32_t i = k; i < k + g; i++) out[i] = x[i] * scale * w[i];
    }
}

/* --------------------------------------------------------------- RoPE -- */

/* One inverse frequency, after whatever the checkpoint does to the band.
 *
 * The unscaled form, 1/theta^(2i/dim), gives dimension i a wavelength of
 * 2*pi/freq positions. The low-i dimensions turn fast and are seen many
 * times over during training; the high-i ones turn so slowly that across the
 * whole pretraining window they never complete a turn, so a position past
 * that window puts them somewhere the model has never seen. All three
 * scalings below are the same idea - divide the slow end by `factor` so it
 * stretches instead of extrapolating, leave the fast end alone, and join the
 * two smoothly. They differ only in where the join is and how it is
 * measured.
 *
 * `factor` divides the *low* frequencies, so this is not a long-context-only
 * correction. On Llama-3.2, llama3 scaling moves 17 of 32 frequencies, one
 * of them by 96.9%, and cos(p*freq) differs from the unscaled table by 0.023
 * at position 128 and 1.607 at position 2048. A file converted as though the
 * band were plain is wrong from the first sentence and still fluent, which
 * is why the converter refuses a type it cannot build rather than assuming
 * `default`. */
double pn_rope_freq(const pn_rope_spec *s, uint32_t i) {
    const double two_pi = 6.283185307179586476925286766559;
    double dim = (double)s->dim;
    double f = 1.0 / pow((double)s->theta, (double)(2 * i) / dim);
    if (s->kind == PN_ROPE_NONE) return f;
    if (s->kind == PN_ROPE_LINEAR) return f / (double)s->factor;

    double factor = (double)s->factor, orig = (double)s->orig_ctx;
    if (s->kind == PN_ROPE_LLAMA3) {
        /* Llama 3.1/3.2. The join is measured in wavelengths: shorter than
         * orig/high_freq is left alone, longer than orig/low_freq is divided
         * outright, and between them the two are mixed linearly in the
         * number of turns the frequency makes across the window. Written
         * with the comparisons this way round - `> low` first, then "not
         * shorter than high" - so that a wavelength landing exactly on
         * either end takes the same branch transformers takes. */
        double lo = (double)s->low_freq, hi = (double)s->high_freq;
        double wavelen = two_pi / f;
        if (wavelen > orig / lo) return f / factor;
        if (wavelen < orig / hi) return f;
        double smooth = (orig / wavelen - lo) / (hi - lo);
        return (1.0 - smooth) * (f / factor) + smooth * f;
    }

    /* YaRN (arXiv:2309.00071). Same split, but the join is measured in
     * *rotations*: beta_fast turns across the pretraining window is where
     * extrapolating is still safe and beta_slow turns is where interpolating
     * must have taken over, and the dimension indices those counts fall at
     * come from inverting the wavelength formula. The ramp then runs over
     * the index rather than over the wavelength.
     *
     * Two details come from the reference implementation rather than the
     * paper and both change the answer: the range is clamped to [0, dim - 1]
     * although there are only dim/2 frequencies, and `truncate` rounds the
     * two ends outwards to whole indices before that clamp. */
    double lg = 2.0 * log((double)s->theta);
    double low  = dim * log(orig / ((double)s->beta_fast * two_pi)) / lg;
    double high = dim * log(orig / ((double)s->beta_slow * two_pi)) / lg;
    if (s->truncate) { low = floor(low); high = ceil(high); }
    if (low < 0.0) low = 0.0;
    if (high > dim - 1.0) high = dim - 1.0;
    if (low == high) high += 0.001;                 /* no zero-width ramp */
    double ramp = ((double)i - low) / (high - low);
    if (ramp < 0.0) ramp = 0.0;
    if (ramp > 1.0) ramp = 1.0;
    /* ramp 0 at the fast end is pure extrapolation - the unscaled
     * frequency; ramp 1 at the slow end is pure interpolation. */
    return f / factor * ramp + f * (1.0 - ramp);
}

/* cos in the first half of a row, sin in the second, so one position is one
 * contiguous run of `dim` floats. Built in double: at position 8000 with
 * theta 5e6 the float rounding of p*freq is already visible in the logits.
 *
 * YaRN's attention_factor is folded into cos and sin here, which is where
 * transformers puts it (`cos = emb.cos() * attention_scaling`). That scales
 * the rotated q and the rotated k alike, so an attention logit carries its
 * *square* - folding it into wq at convert time, the obvious alternative,
 * would apply the square root of the intended correction. */
void pn_build_rope(float *dst, uint32_t from, uint32_t n, const pn_rope_spec *s) {
    uint32_t half = s->dim / 2;
    double freq[PN_MAX_HEAD_DIM / 2], a_scale = (double)s->attn_factor;
    if (half > PN_MAX_HEAD_DIM / 2) pn_die("rope dim %u too wide", s->dim);
    /* The band once, then the positions: yarn's ramp costs a log and two
     * roundings per frequency, and the rows below want to be written in
     * order because the table is tens of megabytes at a long context. */
    for (uint32_t i = 0; i < half; i++) freq[i] = pn_rope_freq(s, i);
    for (uint32_t p = from; p < n; p++) {
        float *row = dst + (size_t)p * s->dim;
        for (uint32_t i = 0; i < half; i++) {
            double a = (double)p * freq[i];
            row[i]        = (float)(cos(a) * a_scale);
            row[i + half] = (float)(sin(a) * a_scale);
        }
    }
}

/* ------------------------------------------------------------ context -- */

/* Bytes between one packed int8 activation column and the next, past the
 * matmul's width: one cache line (the reason is at the pack, in pn_matmul). */
#define PN_XQ_PAD 64

static size_t float_bytes(size_t n, const char *what) {
    return pn_size_mul(n, sizeof(float), what);
}

uint32_t pn_chunk_for(const pn_model *m) {
    uint32_t c = pn_k_chunk(m->widest);
    if (c > PN_CHUNK) c = PN_CHUNK;   /* what the fixed buffers hold */
    return c < 1 ? 1 : c;
}

pn_ctx *pn_ctx_new(pn_model *m, uint32_t max_ctx) {
    pn_ctx *c = pn_alloc(sizeof *c);
    c->m = m;
    if (max_ctx == 0) max_ctx = 4096;
    if (max_ctx > m->max_seq_len) max_ctx = m->max_seq_len;
    c->max_ctx = max_ctx;
    c->chunk = pn_chunk_for(m);

    /* Room for every position, and rows built only as positions are reached
     * (rope_reach, at each chunk): Gemma 4 E2B's two tables are 24 MB at
     * -c 8192, and building them whole took 19 ms of its start on the
     * desktop. */
    for (uint32_t i = 0; i < m->n_rope; i++) {
        size_t n = pn_size_mul(max_ctx, m->rope[i].dim, "rope table");
        c->rope_cs[i] = pn_alloc_lazy(float_bytes(n, "rope table"));
    }

    for (uint32_t l = 0; l < m->n_layers; l++) {
        const pn_layer_geom *g = &m->geom[l];
        pn_kv *kv = &c->kv[l];
        if (g->kind == PN_LAYER_CONV || g->kind == PN_LAYER_LINEAR) {
            size_t state = pn_size_mul(g->conv_width - 1, g->conv_channels,
                                    "convolution state");
            kv->state = pn_alloc(float_bytes(state, "convolution state"));
            /* The recurrent state of a linear-attention layer, beside the same
             * conv carry a conv layer has. It is the whole of what that layer
             * remembers, and its size does not depend on the context. */
            if (g->kind == PN_LAYER_LINEAR) {
                size_t lin = pn_size_mul(g->lin_v_heads, g->lin_k_dim,
                                         "linear-attention state");
                lin = pn_size_mul(lin, g->lin_v_dim, "linear-attention state");
                kv->lin = pn_alloc(float_bytes(lin, "linear-attention state"));
            }
            continue;
        }
        /* A chunk's worth of headroom: a whole chunk's K/V is written before
         * any token in it attends, so without the slack the first tokens of a
         * chunk near the end of a window would have been overwritten by the
         * last ones. */
        kv->cap = (g->window && !m->bidir ? g->window : max_ctx) + c->chunk;
        size_t n = pn_size_mul(g->n_kv_heads, kv->cap, "KV cache");
        n = pn_size_mul(n, g->head_dim, "KV cache");
        /* An encoder is driven one layer at a time (encode(), below) and
         * nothing reads a layer's K and V once the next layer starts, so
         * every layer borrows the first one's cache, sized for the widest:
         * EmbeddingGemma 2 at 4096 positions holds 8.6 MB instead of 207. */
        if (m->bidir && l > 0) {
            kv->k = c->kv[0].k;
            kv->v = c->kv[0].v;
            continue;
        }
        /* A layer that reads another's cache (geom.kv_from) has none of its
         * own: Gemma 4 E2B's last 20 layers, 20 of the 35 a token would
         * otherwise store. */
        if (g->kv_from != l) {
            *kv = c->kv[g->kv_from];
            continue;
        }
        if (m->bidir)
            for (uint32_t j = 1; j < m->n_layers; j++) {
                size_t nj = pn_size_mul(m->geom[j].n_kv_heads, kv->cap, "KV cache");
                nj = pn_size_mul(nj, m->geom[j].head_dim, "KV cache");
                if (nj > n) n = nj;
            }
        /* Lazily committed (pn_alloc_lazy): a slot is written before it is
         * read, so a page of the cache costs RAM only once a position on it
         * has been stored, and a short chat at -c 8192 pays for its own
         * length rather than the window's. */
        kv->k = pn_alloc_lazy(pn_size_mul(n, sizeof(uint16_t), "KV cache"));
        kv->v = pn_alloc_lazy(pn_size_mul(n, sizeof(uint16_t), "KV cache"));
        /* the shared cache's fp32 twin, for a backend that reads an encoder
         * block's K and V that way (backend/kernels.h, pn_k_attn_bidir) */
        int whole = 0;
        for (uint32_t j = 0; m->bidir && j < m->n_layers; j++)
            whole |= m->geom[j].kind == PN_LAYER_ATTN && pn_k_attn_bidir_hd(m->geom[j].head_dim);
        if (whole || m->kv_f32) {
            c->kv32_k = pn_alloc_lazy(pn_size_mul(n, sizeof(float), "encoder KV cache"));
            c->kv32_v = pn_alloc_lazy(pn_size_mul(n, sizeof(float), "encoder KV cache"));
        }
    }

    int nt = pn_nthreads();
    uint32_t act = m->max_act, wide = m->widest;
    size_t C = c->chunk;
    /* The activations start on a cache line, which pn_alloc_lazy promises
     * on Windows too where pn_alloc does not: the attention workers write
     * them in sixteen-float slices, one thread a slice, and from a 16-byte
     * base each slice shares a line with its neighbours' (the scores below
     * say what that cost). Lazy as well, because they are [chunk][...] and
     * a decode step only ever touches the first column: 34 MB of SmolLM3-3B's
     * scratch is a 128-column prompt chunk. */
    size_t hidden_bytes = float_bytes(pn_size_mul(C, m->hidden, "hidden activation"),
                                      "hidden activation");
    c->x  = pn_alloc_lazy(hidden_bytes);
    c->xn = pn_alloc_lazy(hidden_bytes);
    for (int i = 0; i < 6; i++)
        c->s[i] = pn_alloc_lazy(float_bytes(pn_size_mul(C, act, "scratch activation"),
                                            "scratch activation"));

    /* The decode attention cuts a score row on sixteen positions, a cache
     * line of floats, so that no two threads write one line; that holds only
     * if the rows start on a line, which pn_alloc_lazy promises everywhere
     * and pn_alloc only off Windows (core/os_win.c). From a 16-byte base
     * every piece straddled two lines shared with its neighbours, and
     * sixteen threads false-sharing on every score made the Windows build's
     * decode attention 170 us a call against 18 natively on the same 9950X:
     * SmolLM2-135M at 512 positions decoded at 136-141 tok/s against
     * 312-345 (core/SCHED.md). The per-thread
     * maxima get a line each for the same reason. A thread's row is as long
     * as the context and is written only as far as the position, so it is
     * lazy for the same reason as the cache. */
    c->scores_stride = pn_size_mul(PN_MAX_GROUP,
                                   pn_size_add(max_ctx, 64, "attention scores"),
                                   "attention scores");
    size_t score_bytes = float_bytes(pn_size_mul((size_t)nt, c->scores_stride,
                                              "attention scores"), "attention scores");
    c->scores = pn_alloc_lazy(score_bytes);
    uint32_t max_heads = 1;
    for (uint32_t l = 0; l < m->n_layers; l++)
        if (m->geom[l].n_heads > max_heads) max_heads = m->geom[l].n_heads;
    if (max_heads > UINT32_MAX - 15) pn_die("attention head count overflows scratch stride");
    c->amax_stride = (max_heads + 15u) & ~15u;
    size_t amax_bytes = float_bytes(pn_size_mul((size_t)nt, c->amax_stride,
                                             "attention maxima"), "attention maxima");
    c->amax = pn_alloc_lazy(amax_bytes);
    c->wrow_stride = wide + 64;
    c->wrow = pn_alloc(float_bytes(pn_size_mul((size_t)nt, c->wrow_stride,
                                            "dequantized rows"), "dequantized rows"));
    size_t kbytes = pn_k_scratch_bytes(wide);
    c->kscratch_stride = pn_size_add(kbytes, 63, "kernel scratch") & ~(size_t)63;
    if (c->kscratch_stride == 0) c->kscratch_stride = 64;
    c->kscratch = pn_alloc(pn_size_mul((size_t)nt, c->kscratch_stride, "kernel scratch"));

    c->xq_stride  = wide + PN_XQ_PAD; /* the capacity; pn_matmul packs at cols + pad */
    c->xqb_stride = wide / PN_QK + 1;
    c->xq  = pn_alloc(pn_size_mul(C, c->xq_stride, "quantized activations"));
    size_t scale_n = pn_size_mul(C, c->xqb_stride, "quantized activation scales");
    c->xqd = pn_alloc(float_bytes(scale_n, "quantized activation scales"));
    c->xqs = pn_alloc(float_bytes(scale_n, "quantized activation sums"));

    c->logits = pn_alloc(float_bytes(m->vocab, "logits"));
    c->logits_all = NULL;      /* only `ppl` and `logits --all` pay for this */
    c->steer_scale = 1.0f;
    c->xq_src = NULL;
    pn_head_plan(c);           /* whether the head can have its sketch: core/head.c */

    pn_pool_start(nt);
    return c;
}

static void images_forget(pn_ctx *c, uint32_t pos);   /* "images", below */

/* A conv layer's carry and a delta layer's state are the only state that
 * outlives a position, so they are the only thing going back to the start
 * has to clear; the ring slots are overwritten before they are read. */
static void carries_clear(pn_ctx *c) {
    for (uint32_t l = 0; l < c->m->n_layers; l++) {
        const pn_layer_geom *g = &c->m->geom[l];
        if (c->kv[l].state)
            memset(c->kv[l].state, 0,
                   (size_t)(g->conv_width - 1) * g->conv_channels * sizeof(float));
        if (c->kv[l].lin)
            memset(c->kv[l].lin, 0, (size_t)g->lin_v_heads * g->lin_k_dim
                                    * g->lin_v_dim * sizeof(float));
    }
}

void pn_ctx_reset(pn_ctx *c) {
    c->pos = c->hi = 0;
    images_forget(c, 0);
    carries_clear(c);
}

/* Is `pos` the whole of what going back to `pos` has to restore?
 *
 * Every layer full attention: yes, always. Slot p of a full-size ring belongs
 * to token p until the context is reset, and there is no conv carry and no
 * delta state.
 *
 * Some layers windowed: yes, while the context has been no further than
 * c->chunk positions past `pos`. A ring holds window + chunk slots, so the
 * writes up to c->hi have clobbered the slots of positions below
 * hi - window - chunk, and the first token fed at `pos` attends back to
 * pos - window + 1. It is measured from c->hi and not from c->pos because a
 * rewind does not give a clobbered slot back: two rewinds of 40 are a rewind
 * of 80.
 *
 * A conv or a linear layer: no. Its state is overwritten in place and only a
 * snapshot has the old one. */
static int pos_is_state(const pn_ctx *c, uint32_t pos) {
    int ring = 0;
    for (uint32_t l = 0; l < c->m->n_layers; l++) {
        if (c->m->geom[l].kind != PN_LAYER_ATTN) return 0;
        if (c->m->geom[l].window) ring = 1;
    }
    return !ring || c->hi - pos <= c->chunk;
}

/* The one place pos moves forward, so the one place hi is kept. */
static void advance(pn_ctx *c, uint32_t n) {
    c->pos += n;
    if (c->pos > c->hi) c->hi = c->pos;
}

int pn_ctx_rewind(pn_ctx *c, uint32_t pos) {
    if (pos > c->pos || !pos_is_state(c, pos)) return 0;
    /* To where it already is, nothing moves - pn_gen asks this to learn
     * whether the model rewinds at all - and an image recorded for the
     * prompt about to go in, at or past c->pos, is not one to forget. */
    if (pos == c->pos) return 1;
    c->pos = pos;
    images_forget(c, pos);
    pn_act_drop(c);   /* the int8 copy describes an activation from the future */
    return 1;
}

void pn_ctx_free(pn_ctx *c) {
    if (!c) return;
    pn_pool_stop();
    pn_ctx_release(c);
}

void pn_ctx_release(pn_ctx *c) {
    if (!c) return;
    for (uint32_t l = 0; l < c->m->n_layers; l++) {
        int owned = c->m->geom[l].kv_from == l && (l == 0 || c->kv[l].k != c->kv[0].k);
        if (owned) { pn_free_lazy(c->kv[l].k); pn_free_lazy(c->kv[l].v); }
        free(c->kv[l].state); free(c->kv[l].lin);
    }
    images_forget(c, 0);
    free(c->img); free(c->mpos);
    for (uint32_t i = 0; i < c->m->n_rope; i++) pn_free_lazy(c->rope_cs[i]);
    pn_free_lazy(c->x); pn_free_lazy(c->xn);
    for (int i = 0; i < 6; i++) pn_free_lazy(c->s[i]);
    pn_free_lazy(c->kv32_k); pn_free_lazy(c->kv32_v);
    pn_free_lazy(c->scores); pn_free_lazy(c->amax);
    free(c->wrow); free(c->kscratch);
    free(c->xq); free(c->xqd); free(c->xqs);
    free(c->logits); free(c->logits_all);
    pn_head_free(c->head);
    free(c);
}

/* ----------------------------------------------------------- snapshot -- */

/* What a snapshot has to hold is decided by which state a later position
 * overwrites. A full-attention layer's KV is not overwritten - slot p belongs
 * to token p forever - so moving `pos` back is the whole of rewinding it, in
 * either flavour of snapshot. The three that are overwritten are copied:
 *
 *   conv carry    [width-1][channels] per conv and linear layer
 *   delta state   [lin_v_heads][lin_k_dim][lin_v_dim] per linear layer
 *   window ring   [n_kv_heads][window + chunk][head_dim] fp16 k and v,
 *                 `full` only
 *
 * A light snapshot leaves the rings alone and is good while the context has
 * been at most c->chunk positions past it, because a ring holds that many
 * slots more than the window (the comment in pn_ctx_new says why they are
 * there): after D positions the oldest slot still wanted is D - chunk - 1
 * slots from being clobbered.
 *
 * On this tree, and this is the whole reason for having two sizes:
 *
 *   lfm2.5-350m   light  10 conv x 2 x 1024 x 4                    =  0.08 MB
 *   qwen3.5-0.8b  light  18 linear x 16x128x128 x 4 of delta state = 18.9 MB
 *                        plus 18 x 3 x 6144 x 4 of carry           =  1.3 MB
 *   spark-1.7b    light  nothing but pos: every layer is attention =  0
 *                 full   21 window x 2 heads x 576 x 256 x 2 x 2   = 24.8 MB
 *
 * pn_snap_take on qwen3.5-0.8b - 20.2 MB, the largest of the three - measures
 * 0.5 ms on this desktop (tests/snapcheck, avx2), which is a fraction of a
 * decode step: one snapshot per prompt costs nothing, and even one per token
 * would be affordable if it ever had to be. */
struct pn_snap {
    const pn_model *m;
    uint32_t pos, hi;
    int      full;
    float    *state[PN_MAX_LAYERS];   /* conv carry */
    float    *lin[PN_MAX_LAYERS];     /* delta-rule state */
    uint16_t *k[PN_MAX_LAYERS], *v[PN_MAX_LAYERS];   /* window rings, full only */
    size_t    n_state[PN_MAX_LAYERS], n_lin[PN_MAX_LAYERS], n_ring[PN_MAX_LAYERS];
};

pn_snap *pn_snap_new(const pn_ctx *c, int full) {
    pn_snap *s = pn_alloc(sizeof *s);
    s->m = c->m;
    s->full = full;
    for (uint32_t l = 0; l < c->m->n_layers; l++) {
        const pn_layer_geom *g = &c->m->geom[l];
        const pn_kv *kv = &c->kv[l];
        if (kv->state) {
            s->n_state[l] = pn_size_mul(g->conv_width - 1, g->conv_channels,
                                        "snapshot convolution state");
            s->state[l] = pn_alloc(float_bytes(s->n_state[l], "snapshot convolution state"));
        }
        if (kv->lin) {
            s->n_lin[l] = pn_size_mul(g->lin_v_heads, g->lin_k_dim,
                                      "snapshot linear-attention state");
            s->n_lin[l] = pn_size_mul(s->n_lin[l], g->lin_v_dim,
                                      "snapshot linear-attention state");
            s->lin[l] = pn_alloc(float_bytes(s->n_lin[l],
                                              "snapshot linear-attention state"));
        }
        if (full && kv->k && g->window && g->kv_from == l) {
            s->n_ring[l] = pn_size_mul(g->n_kv_heads, kv->cap, "snapshot KV ring");
            s->n_ring[l] = pn_size_mul(s->n_ring[l], g->head_dim, "snapshot KV ring");
            size_t bytes = pn_size_mul(s->n_ring[l], sizeof(uint16_t), "snapshot KV ring");
            s->k[l] = pn_alloc(bytes);
            s->v[l] = pn_alloc(bytes);
        }
    }
    return s;
}

size_t pn_snap_bytes(const pn_snap *s) {
    size_t b = 0;
    for (uint32_t l = 0; l < s->m->n_layers; l++)
        b += (s->n_state[l] + s->n_lin[l]) * sizeof(float) + 2 * s->n_ring[l] * sizeof(uint16_t);
    return b;
}

void pn_snap_take(pn_snap *s, const pn_ctx *c) {
    if (c->m != s->m) pn_die("snapshot taken from a different model");
    s->pos = c->pos;
    s->hi = c->hi;
    for (uint32_t l = 0; l < c->m->n_layers; l++) {
        const pn_kv *kv = &c->kv[l];
        if (s->state[l]) memcpy(s->state[l], kv->state, s->n_state[l] * sizeof(float));
        if (s->lin[l])   memcpy(s->lin[l], kv->lin, s->n_lin[l] * sizeof(float));
        if (s->k[l]) {
            memcpy(s->k[l], kv->k, s->n_ring[l] * sizeof(uint16_t));
            memcpy(s->v[l], kv->v, s->n_ring[l] * sizeof(uint16_t));
        }
    }
}

void pn_snap_restore(pn_ctx *c, const pn_snap *s) {
    if (c->m != s->m) pn_die("snapshot restored into a different model");
    if (c->pos < s->pos)
        pn_die("snapshot is from position %u, ahead of the context's %u", s->pos, c->pos);
    if (!s->full && c->hi - s->pos > c->chunk)
        pn_die("light snapshot cannot rewind %u positions (at most %u); "
               "take it with full = 1", c->hi - s->pos, c->chunk);
    for (uint32_t l = 0; l < c->m->n_layers; l++) {
        pn_kv *kv = &c->kv[l];
        if (s->state[l]) memcpy(kv->state, s->state[l], s->n_state[l] * sizeof(float));
        if (s->lin[l])   memcpy(kv->lin, s->lin[l], s->n_lin[l] * sizeof(float));
        if (s->k[l]) {
            memcpy(kv->k, s->k[l], s->n_ring[l] * sizeof(uint16_t));
            memcpy(kv->v, s->v[l], s->n_ring[l] * sizeof(uint16_t));
        }
    }
    c->pos = s->pos;
    if (s->full) c->hi = s->hi;       /* the rings are the snapshot's again */
    /* the images below s->pos are the ones it was taken with: a context only
     * ever records them in slot order, and forgets them from the top */
    images_forget(c, s->pos);
    pn_act_drop(c);   /* the int8 copy describes an activation from the future */
}

void pn_snap_free(pn_snap *s) {
    if (!s) return;
    for (uint32_t l = 0; l < s->m->n_layers; l++) {
        free(s->state[l]); free(s->lin[l]); free(s->k[l]); free(s->v[l]);
    }
    free(s);
}

/* ------------------------------------------------------------- images -- */

/* An image is a run of pad tokens whose input rows come from the encoder
 * instead of the token table. On Gemma 4 that is all it is: its tokens take
 * the next positions in line, as transformers' Gemma4Model gives them
 * (position_ids is an arange), and its rope has no other kind. On Qwen3.5
 * the positions are a grid rather than a line (m->img_grid), and the rule
 * for them is transformers' get_rope_index (Qwen3_5Model.get_rope_index),
 * which is the spec:
 *
 *   - text gets (p, p, p), one on from the token before it;
 *   - an image whose pad run starts where text position s would have gone
 *     gets (s, s + r, s + c) at row r, column c of its merged grid: t is
 *     the same for the whole image (one frame), h and w walk the grid;
 *   - the text after it resumes at s + max(gh, gw), the grid's longer side,
 *     not at s + gh*gw.
 *
 * So each image puts every later position gh*gw - max(gh, gw) behind its
 * slot, and a position is never ahead of its slot: every row the rope reads
 * is one the table already has. That is the whole of the state, and it is a
 * function of the images recorded below a slot - which is why a rewind, a
 * snapshot restore and a reset only have to forget the images they move
 * back past, and why nothing about positions needs saving in a pn_snap. The
 * delta-rule layers see none of it: they have no positions. */
static void images_forget(pn_ctx *c, uint32_t pos) {
    while (c->n_img && c->img[c->n_img - 1].at >= pos) {
        pn_ctx_image *im = &c->img[--c->n_img];
        free(im->rows);
        free(im->deep);
    }
}

void pn_ctx_add_image(pn_ctx *c, uint32_t at, const pn_image_embeds *e) {
    pn_model *m = c->m;
    if (m->img_pad < 0) pn_die("%s takes no images: the file has no image.* params",
                               m->hdr.name);
    if (!e->n || (uint64_t)e->gh * e->gw != e->n)
        pn_die("image: %u rows for a %u x %u grid", e->n, e->gh, e->gw);
    if (e->n_deep != m->img_deep || (m->img_deep && !e->deep))
        pn_die("image: %u sets of DeepStack rows for a file that adds %u",
               e->n_deep, m->img_deep);
    if (at > c->max_ctx || e->n > c->max_ctx - at)
        pn_die("image: %u rows at slot %u past the context's %u", e->n, at, c->max_ctx);
    images_forget(c, at);
    const pn_ctx_image *prev = c->n_img ? &c->img[c->n_img - 1] : NULL;
    if (prev && (uint64_t)prev->at + prev->n > at)
        pn_die("image at slot %u overlaps the one at %u", at, prev->at);
    if (c->n_img == c->cap_img) {
        if (c->cap_img > UINT32_MAX / 2) pn_die("too many images in one context");
        c->cap_img = c->cap_img ? 2 * c->cap_img : 4;
        size_t bytes = pn_size_mul(c->cap_img, sizeof *c->img, "image list");
        if (!(c->img = realloc(c->img, bytes))) pn_die("out of memory");
    }
    size_t rows = pn_size_mul(e->n, m->hidden, "image embeddings");
    size_t bytes = float_bytes(rows, "image embeddings");
    pn_ctx_image *im = &c->img[c->n_img++];
    *im = (pn_ctx_image){ at, e->n, e->gh, e->gw, e->digest, pn_alloc(bytes), NULL };
    memcpy(im->rows, e->rows, bytes);
    if (m->img_deep) {
        size_t deep = pn_size_mul(bytes, m->img_deep, "DeepStack rows");
        im->deep = pn_alloc(deep);
        memcpy(im->deep, e->deep, deep);
    }
}

/* DeepStack: after text layer l < m->img_deep, every image column of the
 * chunk gets its image's deep row set l added to its residual - which is
 * transformers' _deepstack_process (Qwen3VLTextModel, and North's
 * CohereCompassTextModel), done by slot. Each set is a merger over an
 * earlier block of the tower (8, 16 and 24 of North's 27), so the text
 * model is handed the picture at three depths as well as the last.
 *
 * By slot is what keeps it right however a prompt is cut: a chunk that
 * starts or ends inside an image finds the rows for exactly its own columns,
 * and a prefix the context already holds was forwarded with the same rows,
 * which are a function of the image's pixels and nothing else - so the
 * prefix match keys on the digest (core/serve.c, image_prefix) and needs
 * nothing more. Every column of a deep layer is computed, since only the
 * last layer drops any (pn_first_out), and model.c keeps img_deep below
 * that. */
static void image_deep(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    pn_act_drop(c);
    for (uint32_t t = 0, i = 0; t < T; t++) {
        uint32_t slot = p0 + t;
        while (i < c->n_img && c->img[i].at + c->img[i].n <= slot) i++;
        if (i == c->n_img || slot < c->img[i].at) continue;
        const pn_ctx_image *im = &c->img[i];
        const float *d = im->deep + ((size_t)l * im->n + (slot - im->at)) * m->hidden;
        float *x = c->x + (size_t)t * m->hidden;
        for (uint32_t j = 0; j < m->hidden; j++) x[j] += d[j];
    }
}

/* The chunk at slots p0.. : every image column's input row, and every
 * column's (t, h, w) into c->mpos. Returns whether any column's position is
 * not its slot, which is all pn_rope needs to know to take the table row it
 * always took - never, on a model whose images are in line. */
static int image_columns(pn_ctx *c, const int32_t *tokens, uint32_t T, uint32_t p0) {
    pn_model *m = c->m;
    if (!m->img_grid) {
        for (uint32_t t = 0, i = 0; t < T; t++) {
            uint32_t slot = p0 + t;
            while (i < c->n_img && c->img[i].at + c->img[i].n <= slot) i++;
            if (i == c->n_img || slot < c->img[i].at) continue;
            if (tokens[t] != m->img_pad)
                pn_die("slot %u is image row %u but holds token %d, not the pad %d",
                       slot, slot - c->img[i].at, tokens[t], m->img_pad);
            memcpy(c->x + (size_t)t * m->hidden,
                   c->img[i].rows + (size_t)(slot - c->img[i].at) * m->hidden,
                   m->hidden * sizeof(float));
        }
        return 0;
    }
    if (!c->mpos)
        c->mpos = pn_alloc(pn_size_mul(c->chunk, sizeof *c->mpos, "image positions"));
    int64_t delta = 0;            /* position - slot, from the images wholly before */
    uint32_t i = 0;
    int moved = 0;
    for (uint32_t t = 0; t < T; t++) {
        uint32_t slot = p0 + t, *p = c->mpos[t];
        for (; i < c->n_img && c->img[i].at + c->img[i].n <= slot; i++) {
            const pn_ctx_image *im = &c->img[i];
            delta -= (int64_t)im->n - (int64_t)(im->gh > im->gw ? im->gh : im->gw);
        }
        if (i < c->n_img && slot >= c->img[i].at) {
            const pn_ctx_image *im = &c->img[i];
            uint32_t k = slot - im->at, s = (uint32_t)((int64_t)im->at + delta);
            if (tokens[t] != m->img_pad)
                pn_die("slot %u is image row %u but holds token %d, not the pad %d",
                       slot, k, tokens[t], m->img_pad);
            memcpy(c->x + (size_t)t * m->hidden, im->rows + (size_t)k * m->hidden,
                   m->hidden * sizeof(float));
            p[0] = s; p[1] = s + k / im->gw; p[2] = s + k % im->gw;
        } else {
            p[0] = p[1] = p[2] = (uint32_t)((int64_t)slot + delta);
        }
        moved |= p[0] != slot || p[1] != slot || p[2] != slot;
    }
    c->mpos_p0 = p0;
    return moved;
}

/* ------------------------------------------------------------ rmsnorm -- */

typedef struct {
    float *out; const float *in, *w; uint32_t n, groups; float eps;
} norm_job;

static void norm_rows(void *ud, uint32_t r0, uint32_t r1) {
    norm_job *j = ud;
    for (uint32_t r = r0; r < r1; r++)
        pn_rmsnorm_row(j->out + (size_t)r * j->n, j->in + (size_t)r * j->n,
                       j->w, j->n, j->groups, j->eps);
}

void pn_rmsnorm_g(pn_ctx *c, float *out, const float *x, const pn_tensor *w,
                  uint32_t rows, uint32_t n, uint32_t groups) {
    if (groups == 0 || n % groups)
        pn_die("rmsnorm: %u lanes do not divide into %u groups", n, groups);
    pn_act_drop(c);
    norm_job j = { out, x, (const float *)w->data, n, groups, c->m->rms_eps };
    pn_parallel_for(rows, rows * n, norm_rows, &j);
}

void pn_rmsnorm(pn_ctx *c, float *out, const float *x, const pn_tensor *w,
                uint32_t rows, uint32_t n) {
    pn_rmsnorm_g(c, out, x, w, rows, n, 1);
}

/* A LayerNorm and a bias, which a ViT (core/vision.c) and a recipe-2
 * decision head (pn_decide_scores) both use. The mean and the variance in
 * double, for the reason pn_rmsnorm_row gives: it costs nothing beside a
 * matmul and it makes the norm the same bits on every backend and within
 * rounding of the reference. */
void pn_layernorm_row(float *out, const float *x, const float *w, const float *b,
                      uint32_t n, float eps) {
    double s = 0, ss = 0;
    for (uint32_t i = 0; i < n; i++) s += x[i];
    double mu = s / n;
    for (uint32_t i = 0; i < n; i++) {
        double d = x[i] - mu;
        ss += d * d;
    }
    float m = (float)mu, scale = 1.0f / sqrtf((float)(ss / n) + eps);
    if (!b) {
        for (uint32_t i = 0; i < n; i++) out[i] = (x[i] - m) * scale * w[i];
        return;
    }
    for (uint32_t i = 0; i < n; i++) out[i] = (x[i] - m) * scale * w[i] + b[i];
}

typedef struct {
    float *out; const float *in, *w, *b; uint32_t n; float eps;
} ln_job;

static void ln_rows(void *ud, uint32_t r0, uint32_t r1) {
    ln_job *j = ud;
    for (uint32_t r = r0; r < r1; r++)
        pn_layernorm_row(j->out + (size_t)r * j->n, j->in + (size_t)r * j->n,
                         j->w, j->b, j->n, j->eps);
}

void pn_layernorm(pn_ctx *c, float *out, const float *x, const pn_tensor *w,
                  const pn_tensor *b, uint32_t rows, uint32_t n, float eps) {
    pn_act_drop(c);
    ln_job j = { out, x, (const float *)w->data, b ? (const float *)b->data : NULL, n, eps };
    pn_parallel_for(rows, rows * n * 2, ln_rows, &j);
}

typedef struct { float *x; const float *b; uint32_t n; } bias_job;

static void bias_rows(void *ud, uint32_t t0, uint32_t t1) {
    bias_job *j = ud;
    for (uint32_t t = t0; t < t1; t++) {
        float *x = j->x + (size_t)t * j->n;
        for (uint32_t i = 0; i < j->n; i++) x[i] += j->b[i];
    }
}

void pn_add_bias(pn_ctx *c, float *x, const pn_tensor *b, uint32_t T) {
    pn_act_drop(c);
    bias_job j = { x, (const float *)b->data, b->rows * b->cols };
    pn_parallel_for(T, T * j.n, bias_rows, &j);
}

/* ------------------------------------------------------------- matmul -- */

/* Decode's two thread counts, chosen per file by measurement.
 *
 * A decode matmul streams its rows once, so how many threads read it is a
 * question about the memory system: the backend's answer (pn_k_gemv_threads)
 * is two of four on a Pi 5, where one A76 streams 13.1 of 13.4 GB/s, and the
 * whole pool on avx2. Decode's other jobs - the attention, the elementwise
 * steps, the head's shortlist - are a few hundred microseconds a token
 * between them and want the fast cores: on a pool wider than those, a slow
 * core's piece and the wider barrier cost them more than the cores add. The
 * two counts are not one count: a Snapdragon 7c's A55s add bandwidth to a
 * matmul and slow everything else. Nor is either a fact about one job: on
 * an i9-12900HK (6 P + 8 E) fourteen readers finish a cache-resident matmul
 * sooner than six and decode smollm2-135m at 195-200 tok/s against 213-218
 * on six, because the eight E-core workers then spin through every other
 * job of the token (core/SCHED.md). So the measurement is the token.
 *
 * The candidates are three pairs of (readers, width): the backend's count on
 * the whole pool (what the tree did before), the whole pool for both, and
 * the fast cores alone for both, without repeats; the pool's fast cores are
 * what the pool's own timing found (pn_pool_fast), so on a board of equal
 * cores the list is one or two pairs long. The mixed pairs - the pool's
 * readers with the fast cores' width and the reverse - were probed on five
 * boards and never won (core/SCHED.md, 2026-10-18), and on a slow board every
 * pair costs a token: an RK3399 spent four of its 64-token bench on four
 * losing pairs, 8% of its decode.
 *
 * The probe runs in rounds: each round every pair still in the running gets
 * one decode token, the order forward on one round and reversed on the next
 * so that drift favours none. A pair is judged by its fastest token, since
 * whatever else the machine does can only add to a token's time: one token
 * that ran late says nothing about the pair, and a sum lets it outweigh the
 * clean ones. From the second round on, a pair whose fastest token is more
 * than PN_DEC_DROP behind the fastest of any is out. Not after the first:
 * on a Core 3 304 (1 P + 4 E), whose list is all five cores and the P-core
 * alone, one late token on all five put that pair out in round one, which
 * with two pairs ended the probe, and the P-core alone decoded minicpm5-1b
 * at 29 tok/s against 59-63 (1 run of 207 in a shelf, core/SCHED.md,
 * 2026-10-22). A pair that loses by a lot still goes early, in two tokens
 * where it went in one: four readers of eight on an M4 Pro take 1.65x the
 * time of eight on qwen3.5-0.8b, so the second token costs 0.65 of a token,
 * 1% of a 64-token answer.
 *
 * After PN_DEC_ROUNDS rounds, or when one pair is left, the pair with the
 * fastest token is kept, and a tie within PN_DEC_GAIN goes to the pair that
 * keeps fewer workers busy, then to the earlier pair (the backend's count).
 * Fewer busy workers for the same time is less power, and the chip pays
 * that back in clock over longer than a probe token: on the i9-12900HK the
 * probe reads six readers and six on the rest 2% ahead of fourteen readers
 * and six (18.1 against 18.5 ms over four tokens), and the same pair decodes
 * smollm2-135m 8% ahead over sixty-four (216-220 against 199-203 tok/s,
 * core/SCHED.md). Every job's rows are dealt (pn_deal), so every pair
 * writes the same bits, and nothing runs twice: the cost is the probe's
 * tokens on the pairs that lose. Workers in neither count sleep through the
 * token (pn_pool_set_active).
 *
 * The decided pair's tokens stay timed, a clock read each, in windows of
 * PN_DEC_CHECK; a window's fastest token is its steady time. Where the pick
 * keeps fewer readers than the backend's count, and a window's steady time
 * is more than PN_DEC_DROP behind that pair's fastest probe token, the
 * pick is not what the probe saw, and the probe runs again, once a process:
 * a mis-pick then costs a chat a few tokens, not the rest of the process.
 * The probe also runs again when the pool revises its cores
 * (pn_decode_probing). PN_GEMV_THREADS names the readers outright and
 * PN_DECODE_THREADS the width; either shortens the list. PN_PROBE_DELAY is
 * for tests/probecheck.py (dec_delay). */
#define PN_DEC_GAIN  0.95
#define PN_DEC_DROP  1.25
#define PN_DEC_CHECK 4              /* decided tokens to a window */

static pn_dec_pair  g_dec;          /* decided; zero while the probe runs */
static pn_dec_pair  g_dec_cur;      /* this token's */
static pn_dec_probe g_pr;           /* the pairs, their tokens and the pick */
static int          g_dec_pos;      /* the next token's place in its round */
static double       g_dec_t0;       /* when this token began */
static int          g_chk;          /* the decided pair's windows are a check */
static int          g_chk_n;        /* tokens in this window */
static double       g_chk_min;      /* and the fastest of them */

int pn_readers(uint32_t main_type) {
    return g_dec_cur.readers ? g_dec_cur.readers : pn_k_gemv_threads(pn_pool_size(), main_type);
}
int pn_decode_width(void) { return g_dec_cur.width ? g_dec_cur.width : pn_pool_width(); }
const pn_dec_probe *pn_decode_probe(void) { return &g_pr; }

static void dec_add(int r, int w) {
    for (int i = 0; i < g_pr.n; i++)
        if (g_pr.pair[i].readers == r && g_pr.pair[i].width == w) return;
    g_pr.pair[g_pr.n].readers = r; g_pr.pair[g_pr.n].width = w; g_pr.n++;
}

static void dec_apply(pn_dec_pair d) {
    g_dec_cur = d;
    pn_pool_set_width(d.width);
    pn_pool_set_active(d.readers > d.width ? d.readers : d.width);
}

static int dec_in(int *idx) {
    int m = 0;
    for (int i = 0; i < g_pr.n; i++) if (!g_pr.out[i]) idx[m++] = i;
    return m;
}

static int dec_busy(int i) {
    return g_pr.pair[i].readers > g_pr.pair[i].width ? g_pr.pair[i].readers : g_pr.pair[i].width;
}

static int g_dec_verdict;           /* the pool's verdict the pairs were drawn from */
/* PN_POOL_STATS: the decided pair's tokens, sixteen at a time, so a run that
 * drifts - a chip warming, a power limit, an OS packing the workers onto a
 * few cores (pn_pool_where) - shows it */
static double g_dec_win;
static int    g_dec_nwin;
static int dec_stats(void) {
    static int v = -1;
    if (v < 0) v = getenv("PN_POOL_STATS") != NULL;
    return v;
}

/* PN_PROBE_DELAY=pair:ms[:first[:count]], up to four of them by commas, for
 * tests/probecheck.py: the given pair's tokens first.. (0 and 1 by default;
 * the pair's tokens are counted over the process, probe and decided alike)
 * each spend ms more, a busy wait inside the token's timing, as a token the
 * machine held up does. */
static void dec_delay(int pair) {
    static struct { int pair, first, count; double ms; } d[4];
    static int nd = -1, seen[PN_DEC_PAIRS];
    if (nd < 0) {
        const char *e = getenv("PN_PROBE_DELAY");
        nd = 0;
        while (e && *e && nd < 4) {
            d[nd].ms = 50; d[nd].first = 0; d[nd].count = 1;
            if (sscanf(e, "%d:%lf:%d:%d", &d[nd].pair, &d[nd].ms, &d[nd].first, &d[nd].count) >= 1) nd++;
            e = strchr(e, ',');
            if (e) e++;
        }
    }
    if (pair < 0 || pair >= PN_DEC_PAIRS || !nd) return;
    int k = seen[pair]++;
    for (int i = 0; i < nd; i++)
        if (d[i].pair == pair && k >= d[i].first && k < d[i].first + d[i].count)
            for (double t = pn_time_ms(); pn_time_ms() - t < d[i].ms; ) ;
}

/* Whether the next decode token is one of the probe's: the probe has not
 * run, or the pool has revised its cores since (core/pool.c, "the running
 * verdict"), so the fast pair is other cores now and the race is run again,
 * or the pick's first window is still to check. `pinfer bench` runs these
 * tokens before its timing. */
int pn_decode_probing(void) {
    return !g_dec.readers || pn_pool_verdict() != g_dec_verdict || (g_chk && !g_pr.steady_ms);
}

/* The probe from its start: every pair back in, no tokens read. What the
 * process has done before (probes run, the recheck spent) stays. */
static void dec_reset(void) {
    int probes = g_pr.probes, rechecked = g_pr.rechecked;
    memset(&g_pr, 0, sizeof g_pr);
    g_pr.probes = probes; g_pr.rechecked = rechecked;
    memset(&g_dec, 0, sizeof g_dec);
    g_dec_pos = 0; g_chk = 0;
}

static void dec_decide(int b) {
    g_dec = g_pr.pair[b];
    g_pr.pick = b;
    g_chk = !g_pr.rechecked && g_dec.readers < g_pr.pair[0].readers;
    g_chk_n = 0; g_chk_min = 1e30;
    if (dec_stats() && g_pr.n > 1) {
        fprintf(stderr, "probe: readers/width, %d rounds:", g_pr.rounds);
        for (int i = 0; i < g_pr.n; i++) {
            fprintf(stderr, " %d/%d", g_pr.pair[i].readers, g_pr.pair[i].width);
            for (int t = 0; t < g_pr.tokens[i]; t++) fprintf(stderr, " %.2f", g_pr.ms[i][t]);
            fprintf(stderr, " ms%s", g_pr.out[i] ? " (out)" : "");
        }
        fprintf(stderr, " -> %d/%d\n", g_dec.readers, g_dec.width);
    }
}

/* Around a decode token: begin applies this token's pair and says which (-1
 * when decided), end books its time and gives the verdict when the rounds
 * are in. */
static int dec_begin(pn_ctx *c) {
    if (pn_pool_verdict() != g_dec_verdict) {
        g_dec_verdict = pn_pool_verdict();
        dec_reset();
    }
    if (!g_dec.readers && !g_pr.n) {
        int pool = pn_pool_size(), fast = pn_pool_fast();
        int pol = pn_k_gemv_threads(pool, c->m->main_type);   /* PN_GEMV_THREADS, if set */
        const char *ew = getenv("PN_DECODE_THREADS");
        int wn = ew && atoi(ew) > 0 ? (atoi(ew) < pool ? atoi(ew) : pool) : 0;
        int rs[3] = { pol, pool, fast }, ws[3] = { pool, pool, fast };
        for (int i = 0; i < 3; i++) {
            if (getenv("PN_GEMV_THREADS") && rs[i] != pol) continue;
            dec_add(rs[i], wn ? wn : ws[i]);
        }
        if (g_pr.n == 1) dec_decide(0);
        else g_pr.probes++;
    }
    int which = -1;
    if (g_dec.readers) {
        dec_apply(g_dec);
    } else {
        int idx[PN_DEC_PAIRS], m = dec_in(idx);
        which = idx[(g_pr.rounds & 1) ? m - 1 - g_dec_pos : g_dec_pos];
        dec_apply(g_pr.pair[which]);
    }
    g_dec_t0 = pn_time_ms();
    dec_delay(which >= 0 ? which : g_pr.pick);
    return which;
}

static void dec_end(int which) {
    double ms = pn_time_ms() - g_dec_t0;
    if (which >= 0) {
        g_pr.ms[which][g_pr.tokens[which]++] = ms;
        if (!g_pr.best[which] || ms < g_pr.best[which]) g_pr.best[which] = ms;
        int idx[PN_DEC_PAIRS], m = dec_in(idx);
        if (++g_dec_pos == m) {             /* a round is in */
            g_dec_pos = 0; g_pr.rounds++;
            double lead = 1e30;
            for (int i = 0; i < m; i++) if (g_pr.best[idx[i]] < lead) lead = g_pr.best[idx[i]];
            for (int i = 0; i < m && g_pr.rounds >= 2; i++)
                if (g_pr.best[idx[i]] > lead * PN_DEC_DROP) g_pr.out[idx[i]] = 1;
            m = dec_in(idx);
            if (m == 1 || g_pr.rounds == PN_DEC_ROUNDS) {
                /* fewest busy workers first, the list's order within that;
                 * each next pair has to beat the pick by PN_DEC_GAIN */
                for (int a = 1; a < m; a++)
                    for (int k = a; k > 0 && dec_busy(idx[k]) < dec_busy(idx[k - 1]); k--) {
                        int t = idx[k]; idx[k] = idx[k - 1]; idx[k - 1] = t;
                    }
                int b = idx[0];
                for (int i = 1; i < m; i++) if (g_pr.best[idx[i]] < g_pr.best[b] * PN_DEC_GAIN) b = idx[i];
                dec_decide(b);
            }
        }
    } else {
        if (ms < g_chk_min) g_chk_min = ms;
        if (++g_chk_n == PN_DEC_CHECK) {    /* a window is in */
            if (!g_pr.steady_ms) g_pr.steady_ms = g_chk_min;
            if (g_chk && g_chk_min > g_pr.best[0] * PN_DEC_DROP) {
                if (dec_stats())
                    fprintf(stderr, "probe: %d/%d steady at %.2f ms, %d/%d's best %.2f: probing again\n",
                            g_dec.readers, g_dec.width, g_chk_min,
                            g_pr.pair[0].readers, g_pr.pair[0].width, g_pr.best[0]);
                g_pr.rechecked = 1;
                dec_reset();
            }
            g_chk_n = 0; g_chk_min = 1e30;
        }
        if (dec_stats() && g_dec.readers) {
            g_dec_win += ms;
            if (++g_dec_nwin == 16) {
                char where[256];
                pn_pool_where(where, sizeof where);
                fprintf(stderr, "decode: 16 tokens on %d/%d, %.2f ms each; workers per core%s\n",
                        g_dec.readers, g_dec.width, g_dec_win / 16, where);
                g_dec_win = 0; g_dec_nwin = 0;
            }
        }
    }
    pn_pool_set_width(0);   /* a prompt's chunk is everyone's, unless prompt_begin says */
}

/* ---------------------------------------------------- the prompt's width -- */

/* How many workers a chunk of more than one column runs on, its matmuls and
 * every other job of it. Mostly the whole pool: a prompt chunk is compute
 * bound and the dealing gives a slow core only what it can finish, so a
 * chunk of smollm2-135m takes an RK3399's six cores 455 ms and its two A72s
 * 791, and one of qwen3.5-0.8b a 7c's eight cores 1105 ms and its two A76s
 * 1535 (core/SCHED.md, 2026-10-19). Not everywhere: an
 * i9-12900HK's six P-cores alone, against all fourteen cores, prefill
 * smollm2-135m and qwen3.5-0.8b faster and llama-3.2-1b slower (core/SCHED.md,
 * 2026-10-19), which is a property of the chip and the file together. So
 * the width is raced as decode's pair is, on the prompt's own chunks: where
 * the pool has fast cores and slow ones, four full chunks run on the pool,
 * the fast cores, the fast cores and the pool (A B B A, so that the
 * attention's growth along the prompt favours neither), either out after
 * the first two if PN_DEC_DROP behind, the fast cores kept only if
 * PN_DEC_GAIN ahead over the four, the pool being what the tree did before.
 * The process's first full chunk is not one of them: smollm2-135m's ran
 * at 41-44 ms on the i9-12900HK where the next, further along, ran at 35.
 * Every job's rows are dealt (pn_deal), so either width writes the same
 * bits; the cost is the chunks run on the width that loses. Once a process,
 * and again when the pool revises its verdict. PN_PROMPT_THREADS names the
 * width outright.
 *
 * What the race does not see is the prompt past its laps: the attention's
 * share grows with the position, and the fast cores lose it. smollm2-135m
 * on the i9-12900HK, chunk by chunk, fast cores against the pool: 31.0
 * against 34.8 ms at position 128, 34.5 against 37.9 at 256, 41.0 against
 * 41.3 at 384; a 2048-token prompt is 934-936 ms on the fast cores against
 * 890-899 on the pool, where the race picks the fast cores (core/SCHED.md,
 * 2026-10-19). qwen3.5-0.8b, whose attention is mostly linear, keeps its
 * lead: 3247-3273 against 3631.
 *
 * No race where the fast cores hold less than PN_PW_SHARE of the pool's
 * speed, by the speeds the jobs have read when the first lap would start
 * (pn_pool_fast_share): to win they would need the pool to run its chunk at
 * under half of what its cores add up to, and of the laps read on four
 * boards the least it ran at was 0.68 (the i9-12900HK on qwen3.5-0.8b,
 * where the six P-cores hold 0.75 and win).
 * A Core 3 304's one P-core holds 0.33-0.35 of the pool and its lap took
 * 956-1051 ms against 351-391 on all five, once a process. The 7c's two
 * A76s hold 0.57-0.64 and the i9-12900HK's six P-cores 0.71-0.75, and both
 * still race; the RK3399's two A72s hold 0.47-0.55, so it races in some
 * runs and not in others, and keeps the pool either way, as its race did
 * in every run (core/SCHED.md, 2026-10-19, "a race the fast cores cannot
 * win"). */
#define PN_PW_SHARE 0.5
static int    g_pw;            /* the width: 0 is the whole pool */
static int    g_pw_state;      /* 0: to decide; 1: racing; 2: decided */
static int    g_pw_verdict;    /* the pool's verdict it is for */
static int    g_pw_k, g_pw_which, g_pw_warm;
static double g_pw_ms[2], g_pw_t0;
static pn_prompt_race g_pw_rec;  /* what the race did, its laps among it */

int pn_prompt_threads(void) { return g_pw ? g_pw : pn_pool_size(); }
const pn_prompt_race *pn_prompt_race_get(void) { return &g_pw_rec; }

static int prompt_env(void) {
    static int env = -1;
    if (env < 0) {
        const char *e = getenv("PN_PROMPT_THREADS");
        env = e && atoi(e) > 0 ? atoi(e) : 0;
    }
    return env;
}

/* Whether the next full chunk is one of the race's. */
int pn_prompt_probing(void) {
    if (g_pw_state == 2 && pn_pool_verdict() == g_pw_verdict) return 0;
    return !prompt_env() && pn_pool_fast() < pn_pool_size();
}

static void prompt_begin(const pn_ctx *c, uint32_t T) {
    int env = prompt_env(), pool = pn_pool_size(), fast = pn_pool_fast();
    if (pn_pool_verdict() != g_pw_verdict) { g_pw_verdict = pn_pool_verdict(); g_pw_state = 0; }
    if (g_pw_state == 0) {
        g_pw = env && env < pool ? env : 0;
        g_pw_k = 0; g_pw_ms[0] = g_pw_ms[1] = 0;
        g_pw_state = env || fast >= pool ? 2 : 1;
        memset(&g_pw_rec, 0, sizeof g_pw_rec);
    }
    g_pw_which = -1;
    if (g_pw_state == 1) {   /* a short chunk runs on the pool, outside the race */
        g_pw_which = T == c->chunk && g_pw_warm ? g_pw_k == 1 || g_pw_k == 2 : -1;
        if (T == c->chunk) g_pw_warm = 1;
        if (g_pw_which == 0 && g_pw_k == 0) {   /* the first lap: is there a race at all? */
            double share = pn_pool_fast_share();
            if (dec_stats())
                fprintf(stderr, "probe: prompt width, the fast %d hold %.2f of the pool%s\n", fast,
                        share, share < PN_PW_SHARE ? ": no race" : "");
            g_pw_rec.share = share;
            g_pw_rec.how = share < PN_PW_SHARE ? 1 : 2;
            if (share < PN_PW_SHARE) { g_pw_state = 2; g_pw_which = -1; }
        }
        g_pw = g_pw_which == 1 ? fast : 0;
        if (g_pw_which >= 0) g_pw_t0 = pn_time_ms();
    }
    pn_pool_set_width(g_pw);
    pn_pool_set_active(g_pw);
}

static void prompt_end(void) {
    /* a chunk the pool revised its cores in is no lap: the next one starts over */
    if (g_pw_which < 0 || pn_pool_verdict() != g_pw_verdict) return;
    g_pw_rec.lap[g_pw_k] = pn_time_ms() - g_pw_t0;
    g_pw_rec.laps = g_pw_k + 1;
    g_pw_ms[g_pw_which] += g_pw_rec.lap[g_pw_k];
    double a = g_pw_ms[0], b = g_pw_ms[1];   /* the pool's, the fast cores' */
    if (++g_pw_k < 4 && !(g_pw_k == 2 && (b > a * PN_DEC_DROP || a > b * PN_DEC_DROP))) return;
    g_pw = b < a * PN_DEC_GAIN ? pn_pool_fast() : 0;
    g_pw_state = 2;
    if (dec_stats()) {
        fprintf(stderr, "probe: prompt width over %d chunks: %d workers %.1f ms, %d workers %.1f ms (laps",
                g_pw_k, pn_pool_size(), a, pn_pool_fast(), b);
        for (int i = 0; i < g_pw_k; i++) fprintf(stderr, " %.1f", g_pw_rec.lap[i]);
        fprintf(stderr, ") -> %d\n", pn_prompt_threads());
    }
}


/* PN_NO_I8=1 falls back to dequantise-and-multiply in fp32, which is what the
 * int8 path is measured against and how a suspected kernel bug is bisected. */
static int i8_enabled(void) {
    static int v = -1;
    if (v < 0) v = getenv("PN_NO_I8") ? 0 : 1;
    return v;
}

/* A matmul's rows are dealt (pn_deal, core/pool.c): each thread walks its
 * own run of rows ascending in pieces that halve, then the others' tails.
 * Every piece is a multiple of the backend's panel height, so which rows
 * share a panel and which are left over is the same whoever computes them
 * and however the dealing went, and the result is bit-exact at every thread
 * count and on a warm request's re-forwarded position (pn_ctx.panel_order,
 * tests/detcheck.py). A decode reader the memory system serves worse, or a
 * slower core, simply takes fewer rows. */

typedef struct {
    pn_ctx *c;
    float  *out;
    const float *x;
    const pn_tensor *w;
    uint32_t T;
    int use_i8;
    int panel;                /* pn_k_gemm_i8_panel: c->panel_order */
    pn_deal d;
} mm_job;

/* Quantising the chunk's activations is O(T*cols) against the row loop's
 * O(rows*cols), so it looked small enough to leave on the calling thread when
 * it was written. It is not: it is the last serial block left in prefill, and
 * a serial block costs as many times its own share of wall clock as there are
 * cores. Every other per-token step here - rmsnorm, rope, the cache write,
 * swiglu - already went onto the pool for exactly this reason; the quantiser
 * was missed because its cost is charged to the matmul it precedes rather
 * than to a step of its own. Rows are independent and write disjoint memory,
 * so this is bit-exact: the same q, d and sum bytes, computed on four cores
 * instead of one. T=1 falls through pn_parallel_for's n<2 guard, so decode,
 * where the barrier would cost more than the one row saves, is untouched. */
typedef struct {
    pn_ctx *c;
    const float *x;
    uint32_t cols;
    int deint;
} quant_job;

static void quant_rows(void *ud, uint32_t t0, uint32_t t1) {
    quant_job *j = ud;
    pn_ctx *c = j->c;
    for (uint32_t t = t0; t < t1; t++)
        pn_k_quantize_row_i8(j->x   + (size_t)t * j->cols,
                             c->xq  + (size_t)t * c->xq_stride,
                             c->xqd + (size_t)t * c->xqb_stride,
                             c->xqs + (size_t)t * c->xqb_stride,
                             j->cols, j->deint);
}

static void mm_worker(void *ud, int idx, int nth) {
    mm_job *j = ud;
    pn_ctx *c = j->c;
    uint32_t rows = j->w->rows, cols = j->w->cols;
    size_t rb = pn_row_bytes(j->w->type, cols);
    pn_act8 a = { c->xq, c->xqd, c->xqs, c->xq_stride, c->xqb_stride, j->T };
    (void)nth;
    uint32_t r0, r1;
    while (pn_deal_take(&j->d, idx, &r0, &r1)) {
        if (j->use_i8 && j->panel)
            pn_k_gemm_i8_panel(j->out, rows, r0, r1, j->w->data, rb, j->w->type,
                               cols, &a,
                               (char *)c->kscratch + (size_t)idx * c->kscratch_stride);
        else if (j->use_i8)
            pn_k_gemm_i8(j->out, rows, r0, r1, j->w->data, rb, j->w->type,
                         cols, &a,
                         (char *)c->kscratch + (size_t)idx * c->kscratch_stride);
        else
            pn_k_gemm_f32(j->out, rows, r0, r1, j->w->data, rb, j->w->type,
                          cols, j->x, cols, j->T,
                          c->wrow + (size_t)idx * c->wrow_stride);
    }
}

/* Whether this matmul takes the int8 path, and the chunk's activations
 * quantised for it if it does. */
static int act_prepare(pn_ctx *c, const float *x, const pn_tensor *w, uint32_t T) {
    uint32_t cols = w->cols;
    /* q4_k's row is whole 256-weight super-blocks; the other two are 32s. A
     * width that does not divide falls through to the f32 path, which
     * dequantises the row - correct, and nothing real takes it. */
    uint32_t blk = (w->type == PN_Q4_K || w->type == PN_Q6_K) ? PN_QK_K : PN_QK;
    int use_i8 = i8_enabled() && (cols % blk) == 0
                 && (w->type == PN_Q8_0 || w->type == PN_Q4_1
                     || w->type == PN_Q4_0
                     || w->type == PN_Q4_K || w->type == PN_Q6_K);
    if (use_i8) {
        /* Quantise the activations once for the whole matmul - O(T*cols)
         * against the row loop's O(rows*cols) - and once for the whole *run*
         * of matmuls that share one activation, which is what the key below
         * is for: q, k and v read one normed row and gate and up read
         * another, so a llama layer quantises four times rather than seven
         * and a spark layer three. `deint` is part of the key because the
         * q4_1 decode kernel wants a block in a different order from the
         * q8_0 one. Worth 30% of the quantiser (49.5 of 163.5 ms per
         * 512-token prefill) and not a bit of difference to the output. */
        int deint = pn_k_act_deinterleave(w->type, T);
        if (c->xq_src != x || c->xq_cols != cols || c->xq_T != T
                           || c->xq_deint != deint) {
            /* Columns are packed at this matmul's own width, not the widest
             * one the buffer was sized for. The prefill panel re-reads all T
             * columns for every four weight rows, and at the widest stride a
             * 2048-wide matmul's 64 columns sat 8 KB apart: on the A76's L2
             * (8-way, 64 KB set period) that folds 128 KB of activation onto
             * a quarter of the sets. Llama-3.2-1B, one 64-token chunk:
             * gate+up 262 -> 250 ms, and prefill +4.4% (3B +5.0%), bit-exact
             * (backend/neon-dp/CLIMB.md, Llama 3.2 on pi5-8gb, P1).
             *
             * And one cache line apart rather than touching. The panel reads
             * four columns at once, and where cols is a multiple of 2048 two
             * of the four start at the same offset in their 4 KB pages. The
             * A72's L1D is 32 KB, two-way and physically indexed: its set is
             * address bits 6-13, and 12-13 belong to the page frame. Whenever
             * the kernel handed out frames that agree there, both share a set
             * with the panel's weights passing through, a two-way set cannot
             * hold all three, and a run's speed depends on its page
             * placement. One line of pad puts the four at four offsets in any
             * placement. On a Pi 400, 512-token prompt: Llama-3.2-1B -1.9 to
             * -2.9% (two windows) and MiniCPM5-2B -1.3 to -3.7% (three),
             * Spark-X2.5 and LFM2.5 the same sign inside the noise, flat on
             * Qwen3.5-0.8B and K2-Horizon (widths 1024-5120, where no two of
             * four columns share a page offset), bit-exact. The mechanism is
             * the likely one, not a measured one (backend/neon/CLIMB.md, "the
             * chunk and the stride"). The chunk stays contiguous but for the
             * line, so P1's fold on the A76 does not come back, and a
             * four-way L1D holds a pair and the weights: prefill -0.02 to
             * -0.86% on five files of a Pi 5, +0.18 to +0.39% on four of a
             * Pi 3, inside a relinked control each time, bit-exact
             * (backend/neon-dp/CLIMB.md, "The activation pad (cols + 64) on
             * pi5c"). */
            c->xq_stride  = cols + PN_XQ_PAD;
            c->xqb_stride = cols / PN_QK + 1;
            quant_job q = { c, x, cols, deint };
            pn_parallel_for(T, T * cols, quant_rows, &q);
            c->xq_src = x; c->xq_cols = cols; c->xq_T = T; c->xq_deint = deint;
        }
    } else {
        pn_act_drop(c);
    }
    return use_i8;
}

#define PN_RANK_T 16   /* the narrowest chunk that measures the cores */

void pn_matmul(pn_ctx *c, float *out, const float *x, const pn_tensor *w, uint32_t T) {
    int use_i8 = act_prepare(c, x, w, T);
    mm_job j = { .c = c, .out = out, .x = x, .w = w, .T = T, .use_i8 = use_i8,
                 .panel = c->panel_order };
    /* One column is pure streaming, and the memory system saturates before
     * every core is busy (pn_readers). Prefill reuses each row across the
     * chunk and is compute bound, so it still gets everything.
     *
     * A prompt position (panel_order) computes what the panel computes, and
     * which rows land in a panel and which are left over is part of that, so
     * the dealing must not change it: every piece is a whole number of the
     * backend's panels (pn_k_panel_rows), so a row's panel is fixed by its
     * index alone. So a warm request's one re-forwarded token takes decode's
     * readers too: on pi5c, warm, Llama-3.2-1B 66 -> 63 ms and Gemma 4 E2B
     * 153 -> 133 ms against prefill's four (backend/neon-dp/CLIMB.md, "the
     * prompt's short chunks", s2). If a change here breaks that,
     * tests/detcheck.py's cold/warm request is what says so. */
    int nact = T == 1 ? pn_readers(c->m->main_type) : pn_prompt_threads();
    pn_deal_init(&j.d, w->rows, pn_k_panel_rows(), nact);
    /* A prompt's chunk is also what the pool ranks its cores on (core/pool.c,
     * "the running verdict"): every row costs the same and the panel reuses
     * it T times, which makes the job compute bound. A drafted chunk of four
     * (prompt lookup) streams its rows as decode does and is no reading. */
    if (T >= PN_RANK_T)
        pn_pool_run_measured(mm_worker, &j, nact, "matmul, a chunk");
    else
        pn_pool_run_named(mm_worker, &j, nact, T == 1 ? "matmul, one column" : "matmul, a chunk");

    /* Unconditional: adapters.c returns on the first word when no adapter is
     * bound, and keying off the tensor here would mean writing a per-model
     * back-pointer that a per-request adapter must not own. */
    pn_lora_apply(c, out, x, w, T);
}

/* Several experts of one stacked tensor in one pool round (core/moe.c).
 * Expert i is rows [ex[i]*rows, (ex[i]+1)*rows) of `stack`; it reads the nc[i]
 * consecutive columns of x from xc[i] and writes the same count of columns of
 * out from oc[i], each [rows] wide. x is quantised once for all of them, and
 * every row is computed by the kernel pn_matmul would have called on the
 * expert alone, with the same activations, so the bits are pn_matmul's.
 * Worth it because the experts are small: Ling 3.0 runs nine of 1024 and nine
 * of 1536 rows a layer per token, and a pool round apiece cost more than the
 * rows did. */
typedef struct {
    pn_ctx *c; float *out; const pn_tensor *w;
    const uint32_t *ex, *xc, *oc, *nc;
    uint32_t rows; int panel; pn_deal d;
} mme_job;

static void mme_worker(void *ud, int idx, int nth) {
    mme_job *j = ud;
    pn_ctx *c = j->c;
    uint32_t rows = j->rows, cols = j->w->cols;
    size_t rb = pn_row_bytes(j->w->type, cols);
    void *scratch = (char *)c->kscratch + (size_t)idx * c->kscratch_stride;
    (void)nth;
    uint32_t v0, v1;
    while (pn_deal_take(&j->d, idx, &v0, &v1)) while (v0 < v1) {
        uint32_t i = v0 / rows, r0 = v0 % rows, r1 = r0 + (v1 - v0);
        if (r1 > rows) r1 = rows;
        size_t x0 = j->xc[i];
        pn_act8 a = { c->xq + x0 * c->xq_stride, c->xqd + x0 * c->xqb_stride,
                      c->xqs + x0 * c->xqb_stride, c->xq_stride, c->xqb_stride, j->nc[i] };
        const uint8_t *wd = (const uint8_t *)j->w->data + (size_t)j->ex[i] * rows * rb;
        float *o = j->out + (size_t)j->oc[i] * rows;
        if (j->panel)
            pn_k_gemm_i8_panel(o, rows, r0, r1, wd, rb, j->w->type, cols, &a, scratch);
        else
            pn_k_gemm_i8(o, rows, r0, r1, wd, rb, j->w->type, cols, &a, scratch);
        v0 += r1 - r0;
    }
}

/* How many columns of width `cols` the quantised activations hold. */
size_t pn_act_room(const pn_ctx *c, uint32_t cols) {
    size_t C = c->chunk, w = c->m->widest;
    size_t q = C * (w + PN_XQ_PAD) / (cols + PN_XQ_PAD);
    size_t b = C * (w / PN_QK + 1) / (cols / PN_QK + 1);
    return q < b ? q : b;
}

void pn_matmul_experts(pn_ctx *c, float *out, const float *x, uint32_t xT,
                       const pn_tensor *stack, uint32_t rows,
                       const uint32_t *ex, const uint32_t *xc, const uint32_t *oc,
                       const uint32_t *nc, uint32_t n) {
    /* every expert's activations quantised alike, as each would alone */
    int same = 1;
    for (uint32_t i = 0; i < n; i++)
        same &= pn_k_act_deinterleave(stack->type, nc[i]) == pn_k_act_deinterleave(stack->type, xT);
    if (!same || !act_prepare(c, x, stack, xT)) {
        for (uint32_t i = 0; i < n; i++) {
            pn_tensor v = *stack;
            v.data = (const uint8_t *)stack->data
                     + (size_t)ex[i] * rows * pn_row_bytes(stack->type, stack->cols);
            v.rows = rows; v.name = NULL;
            pn_act_drop(c);
            pn_matmul(c, out + (size_t)oc[i] * rows, x + (size_t)xc[i] * stack->cols, &v, nc[i]);
        }
        pn_act_drop(c);
        return;
    }
    mme_job j = { .c = c, .out = out, .w = stack, .ex = ex, .xc = xc, .oc = oc, .nc = nc,
                  .rows = rows, .panel = c->panel_order };
    uint32_t widest = 0;
    for (uint32_t i = 0; i < n; i++) widest = pn_max_u32(widest, nc[i]);
    int nact = widest == 1 ? pn_readers(c->m->main_type) : pn_prompt_threads();
    pn_deal_init(&j.d, n * rows, pn_k_panel_rows(), nact);
    pn_pool_run_named(mme_worker, &j, nact, "experts");
}

/* One column against a list of rows: out[rows[i]] for i < n, each the value
 * pn_matmul would have written there, from the same kernel. The two-stage
 * head (core/head.c) is the caller: it has already decided which few thousand
 * of the vocabulary's rows are worth an exact dot. The rows are scattered, so
 * they go to the backend as a list (pn_k_gemv_rows), split evenly across the
 * decode readers. A LoRA is not applied; the caller keeps to pn_matmul
 * when one is bound. Returns 0, having written nothing, when the matrix does
 * not take the int8 path. */
typedef struct {
    pn_ctx *c; float *out; const pn_tensor *w; const int32_t *rows; pn_deal d;
} mmr_job;

static void mmr_worker(void *ud, int idx, int nth) {
    mmr_job *j = ud;
    pn_ctx *c = j->c;
    (void)nth;
    size_t rb = pn_row_bytes(j->w->type, j->w->cols);
    pn_act8 a = { c->xq, c->xqd, c->xqs, c->xq_stride, c->xqb_stride, 1 };
    void *scratch = (char *)c->kscratch + (size_t)idx * c->kscratch_stride;
    uint32_t i0, i1;
    while (pn_deal_take(&j->d, idx, &i0, &i1))
        pn_k_gemv_rows(j->out, j->rows + i0, i1 - i0, j->w->data, rb, j->w->type,
                       j->w->cols, &a, scratch);
}

int pn_matmul_rows(pn_ctx *c, float *out, const float *x, const pn_tensor *w,
                   const int32_t *rows, uint32_t n) {
    if (!act_prepare(c, x, w, 1)) return 0;
    mmr_job j = { .c = c, .out = out, .w = w, .rows = rows };
    int nact = pn_readers(c->m->main_type);
    pn_deal_init(&j.d, n, 1, nact);
    pn_pool_run_named(mmr_worker, &j, nact, "head rows");
    return 1;
}

/* --------------------------------------------------------------- rope -- */

/* Split-half rotation, the HuggingFace convention: lane i pairs with lane
 * i + dim/2. Lanes at or past `dim` are left alone, which is what a partial
 * rotary asks for. */
static void rope_head(float *v, const float *cs, uint32_t dim) {
    uint32_t half = dim / 2;
    for (uint32_t i = 0; i < half; i++) {
        float co = cs[i], si = cs[i + half];
        float a = v[i], b = v[i + half];
        v[i]        = a * co - b * si;
        v[i + half] = b * co + a * si;
    }
}

typedef struct {
    float *v;
    const float *tab;
    uint32_t p0, dim, n_heads, head_dim, stride;
    const uint32_t (*mpos)[3];      /* the chunk's positions, or NULL */
    const uint8_t *axis;
} rope_job;

/* A column whose three positions differ - an image token - has no row of its
 * own in the table, but every lane of the row it needs is in the table: lane
 * i of position (t, h, w) is lane i of whichever of rows t, h and w its
 * frequency turns with (pn_rope_spec.axis). So the row is put together lane
 * by lane from three rows that already exist, and the rotation is the one a
 * text token gets. A text column's three are equal and it reads its row
 * straight out of the table, so the same bits as before images existed. */
static const float *rope_row(const rope_job *j, uint32_t t, float *buf) {
    if (!j->mpos) return j->tab + (size_t)(j->p0 + t) * j->dim;
    const uint32_t *p = j->mpos[t];
    if (p[0] == p[1] && p[1] == p[2]) return j->tab + (size_t)p[0] * j->dim;
    uint32_t half = j->dim / 2;
    for (uint32_t i = 0; i < half; i++) {
        const float *src = j->tab + (size_t)p[j->axis[i]] * j->dim;
        buf[i] = src[i];
        buf[i + half] = src[i + half];
    }
    return buf;
}

static void rope_rows(void *ud, uint32_t t0, uint32_t t1) {
    rope_job *j = ud;
    float buf[PN_MAX_HEAD_DIM];
    for (uint32_t t = t0; t < t1; t++) {
        const float *cs = rope_row(j, t, buf);
        float *row = j->v + (size_t)t * j->stride;
        for (uint32_t h = 0; h < j->n_heads; h++)
            rope_head(row + (size_t)h * j->head_dim, cs, j->dim);
    }
}

void pn_rope(pn_ctx *c, float *v, uint32_t T, uint32_t p0, uint32_t spec,
             uint32_t n_heads, uint32_t head_dim, uint32_t stride) {
    pn_act_drop(c);
    rope_job j = { v, c->rope_cs[spec], p0, c->m->rope[spec].dim,
                   n_heads, head_dim, stride, NULL, c->m->rope[spec].axis };
    /* the chunk's own positions, from column p0 - its first slot - on: the
     * query rows of a prompt's last layer start partway in (pn_first_out) */
    if (c->mpos_on) {
        if (p0 < c->mpos_p0 || p0 + T > c->mpos_p0 + c->chunk)
            pn_die("rope: slots %u..%u are not the chunk's", p0, p0 + T);
        j.mpos = (const uint32_t (*)[3])c->mpos + (p0 - c->mpos_p0);
    }
    pn_parallel_for(T, T * n_heads * head_dim, rope_rows, &j);
}

/* ---------------------------------------------------------- attention -- */

typedef struct {
    pn_ctx  *c;
    uint32_t l, T, p0;
    const float *q, *k, *v;
    uint32_t q_stride, kv_stride;
    float   *out;
    uint32_t splits;            /* attn_worker: query-head splits per item */
    pn_deal  d, d2;             /* the items; attn_decode_worker's slices */
    _Atomic uint32_t next;      /* an encoder job's items, one at a time in order */
} attn_job;

/* The cache is head-major - [kv head][slot][head_dim] - so a head's positions
 * are one contiguous run and the scores loop walks memory forwards. */
static void attn_store(void *ud, uint32_t t0, uint32_t t1) {
    attn_job *a = ud;
    pn_ctx *c = a->c;
    const pn_layer_geom *g = &c->m->geom[a->l];
    pn_kv *kv = &c->kv[a->l];
    uint32_t hd = g->head_dim, cap = kv->cap;
    for (uint32_t t = t0; t < t1; t++) {
        uint32_t slot = (a->p0 + t) % cap;
        for (uint32_t h = 0; h < g->n_kv_heads; h++) {
            size_t off = ((size_t)h * cap + slot) * hd;
            if (c->m->kv_f32) {      /* K a row, V a column of [head][dim][slot] */
                const float *kt = a->k + (size_t)t * a->kv_stride + (size_t)h * hd;
                const float *vt = a->v + (size_t)t * a->kv_stride + (size_t)h * hd;
                memcpy(c->kv32_k + off, kt, hd * sizeof(float));
                for (uint32_t d = 0; d < hd; d++)
                    c->kv32_v[((size_t)h * hd + d) * cap + slot] = vt[d];
                continue;
            }
            pn_k_store_f16(kv->k + off, a->k + (size_t)t * a->kv_stride + (size_t)h * hd, hd);
            pn_k_store_f16(kv->v + off, a->v + (size_t)t * a->kv_stride + (size_t)h * hd, hd);
            if (c->kv32_k) {
                pn_k_load_f16(c->kv32_k + off, kv->k + off, hd);
                pn_k_load_f16(c->kv32_v + off, kv->v + off, hd);
            }
        }
    }
}

static void attn_worker(void *ud, int idx, int nth) {
    attn_job *a = ud;
    pn_ctx *c = a->c;
    const pn_layer_geom *g = &c->m->geom[a->l];
    uint32_t hd = g->head_dim, nkv = g->n_kv_heads, grp = g->n_heads / nkv;
    pn_kv *kv = &c->kv[a->l];
    uint32_t cap = kv->cap;
    float scale = 1.0f / sqrtf((float)hd);

    uint32_t splits = a->splits, per_split = (grp + splits - 1) / splits;
    (void)nth;

    float *scores = c->scores + (size_t)idx * c->scores_stride;
    uint32_t srow = c->max_ctx + 64;

    uint32_t it0, it_end;
    while (pn_deal_take(&a->d, idx, &it0, &it_end))
    for (uint32_t it = it0; it < it_end; it++) {
        uint32_t t = it / (nkv * splits), rem = it % (nkv * splits);
        uint32_t kvh = rem / splits, sp = rem % splits;
        uint32_t g0 = sp * per_split, g1 = g0 + per_split;
        if (g1 > grp) g1 = grp;
        if (g0 >= g1) continue;
        uint32_t G = g1 - g0;

        /* Causal, and windowed when the layer says so: this token sees every
         * position up to and including itself, but no further back than
         * `window`. A ring slot older than that has been overwritten, which is
         * exactly why a windowed layer's cache does not grow. */
        uint32_t pos = a->p0 + t;
        uint32_t jlo = (g->window && pos + 1 > g->window) ? pos + 1 - g->window : 0;
        uint32_t n = pos + 1 - jlo;
        /* An encoder looks both ways: every position of the input, or
         * `window` of them on either side of this one. Its cache keeps every
         * slot (pn_ctx_new), so the run below never wraps. */
        if (c->bidir_n) {
            uint32_t w = g->window;
            jlo = w && pos > w ? pos - w : 0;
            n = (w && pos + w + 1 < c->bidir_n ? pos + w + 1 : c->bidir_n) - jlo;
        }

        const float *q = a->q + (size_t)t * a->q_stride
                       + (size_t)(kvh * grp + g0) * hd;
        const uint16_t *kbase = kv->k + (size_t)kvh * cap * hd;
        const uint16_t *vbase = kv->v + (size_t)kvh * cap * hd;

        /* The whole run in one call rather than one call per position: the
         * kernel then picks its own traversal, which with the head_dim
         * specialisation and the vector softmax under it is worth 53% of this
         * loop on this geometry (backend/neon-dp/CLIMB.md h3-h6). A ring that
         * wraps is two runs, [slot, slot + run) and then [at2, at2 + n - run)
         * from the ring's start, and the split is exact because for a given
         * output element the two calls accumulate the same positions in the
         * same ascending order. */
        uint32_t slot = jlo % cap;
        uint32_t run = cap - slot < n ? cap - slot : n, at2 = 0;
        /* A set's full-attention layer (pn_set_mask) reads two runs of its
         * own: a state row every position, a question's row the state and
         * then its own question. A full layer's cache keeps every slot, so
         * neither run wraps. */
        if (c->set && !g->window) {
            const pn_set_mask *s = c->set;
            slot = 0;
            if (pos < s->state) run = n = s->n;
            else { run = s->state; at2 = s->lo[pos]; n = run + (s->hi[pos] - at2); }
        }

        float rowmax[PN_MAX_GROUP];
        for (uint32_t gi = 0; gi < G; gi++) rowmax[gi] = -INFINITY;
        pn_k_attn_scores_n(scores, srow, q, hd, G,
                           kbase + (size_t)slot * hd, hd, run, hd, scale, rowmax);
        if (run < n)
            pn_k_attn_scores_n(scores + run, srow, q, hd, G,
                               kbase + (size_t)at2 * hd, hd, n - run, hd, scale, rowmax);
        /* the scores kernel found each row's maximum as it wrote it, so the
         * softmax does not walk the row to look for one: 1.19 ms of a 19.5 ms
         * single-threaded token's attention on this model */
        for (uint32_t gi = 0; gi < G; gi++)
            pn_k_softmax_row(scores + (size_t)gi * srow, n, rowmax[gi]);

        float *o = a->out + (size_t)t * g->n_heads * hd + (size_t)(kvh * grp + g0) * hd;
        memset(o, 0, (size_t)G * hd * sizeof(float));
        pn_k_attn_accum_n(o, hd, G, scores, srow,
                          vbase + (size_t)slot * hd, hd, run, hd);
        if (run < n)
            pn_k_attn_accum_n(o, hd, G, scores + run, srow,
                              vbase + (size_t)at2 * hd, hd, n - run, hd);
    }
}

/* One decode column when the kv heads do not split evenly over the pool.
 * The item above then splits the query heads, which on four threads leaves
 * SmolLM2-135M (3 kv heads, G 3) with three cores doing three G = 1 items
 * and the fourth idle, and SmolLM2-360M (5 kv heads) fifteen G = 1 items
 * dealt 4, 4, 4, 3. Here every thread works on every kv head at the whole
 * G instead, and what it takes is a share of the positions, then of the
 * rows, then of head_dim, with a barrier (pn_pool_sync, not a dispatch)
 * between:
 *
 *   1. scores for positions [j0, j1) of every row, into one shared score
 *      row per query head, and this thread's maximum of each;
 *   2. softmax of whole rows, dealt out, each with the max of the maxima;
 *   3. the accumulate for 16-wide slices of head_dim, all positions.
 *
 * Bit-exact against the item above, and so at every thread count: a score
 * is its own dot whoever computes it, a max is the same in any order, each
 * row's softmax is one call over the whole row, and an output element takes
 * the same FMAs over the same positions in the same ascending order, since
 * the accumulate kernels walk head_dim in slices of 16 (or 8) and never
 * mix lanes. Slices start on a multiple of 16, so an element in a scalar
 * tail is in the tail either way.
 *
 * Decode against the head split, SmolLM2-135M / 360M, at ~540 and ~2060
 * positions: Pi 3 -7.5 / -6.0% and -17.9 / -15.5%, Pi 400 -4.0 / -4.6% and
 * -8.4 / -10.6%, Pi 5 -6.0 / -3.6% and -13.4 / -9.9%; level at 8 positions,
 * where the two barriers are all that changes (backend/neon/CLIMB.md, D2). */
#define PN_ATTN_DB 16

static void attn_decode_worker(void *ud, int idx, int nth) {
    attn_job *a = ud;
    pn_ctx *c = a->c;
    const pn_layer_geom *g = &c->m->geom[a->l];
    uint32_t hd = g->head_dim, nh = g->n_heads, nkv = g->n_kv_heads, grp = nh / nkv;
    pn_kv *kv = &c->kv[a->l];
    uint32_t cap = kv->cap, srow = c->max_ctx + 64;
    float scale = 1.0f / sqrtf((float)hd);
    float *sc = c->scores;                     /* row h at sc + h*srow */

    uint32_t pos = a->p0;
    uint32_t jlo = (g->window && pos + 1 > g->window) ? pos + 1 - g->window : 0;
    uint32_t n = pos + 1 - jlo, slot0 = jlo % cap;

    /* 1. positions, dealt in pieces of 16 so no two threads write one line;
     *    this thread's running max covers whatever pieces it took */
    float *mx = c->amax + (size_t)idx * c->amax_stride;
    for (uint32_t h = 0; h < nh; h++) mx[h] = -INFINITY;
    uint32_t j0, j1;
    while (pn_deal_take(&a->d, idx, &j0, &j1)) {
        for (uint32_t kvh = 0; kvh < nkv; kvh++) {
            const float *q = a->q + (size_t)kvh * grp * hd;
            const uint16_t *kb = kv->k + (size_t)kvh * cap * hd;
            float *row = sc + (size_t)kvh * grp * srow;
            for (uint32_t j = j0; j < j1; ) {      /* a ring that wraps is two runs */
                uint32_t s = (slot0 + j) % cap, run = cap - s < j1 - j ? cap - s : j1 - j;
                pn_k_attn_scores_n(row + j, srow, q, hd, grp, kb + (size_t)s * hd, hd,
                                   run, hd, scale, mx + kvh * grp);
                j += run;
            }
        }
    }
    pn_pool_sync(nth);

    /* 2. whole rows */
    for (uint32_t h = (uint32_t)idx; h < nh; h += (uint32_t)nth) {
        float m = -INFINITY;
        for (int t = 0; t < nth; t++)
            if (c->amax[(size_t)t * c->amax_stride + h] > m) m = c->amax[(size_t)t * c->amax_stride + h];
        pn_k_softmax_row(sc + (size_t)h * srow, n, m);
    }
    pn_pool_sync(nth);

    /* 3. slices [u0, u1) of the nkv * hd/DB head_dim slices, dealt; the last
     * slice of a head takes any remainder */
    uint32_t per = hd / PN_ATTN_DB ? hd / PN_ATTN_DB : 1;
    uint32_t u0, u1;
    while (pn_deal_take(&a->d2, idx, &u0, &u1)) while (u0 < u1) {
        uint32_t kvh = u0 / per, ue = (kvh + 1) * per < u1 ? (kvh + 1) * per : u1;
        uint32_t d0 = (u0 % per) * PN_ATTN_DB;
        uint32_t d1 = ue == (kvh + 1) * per ? hd : (ue % per) * PN_ATTN_DB;
        const uint16_t *vb = kv->v + (size_t)kvh * cap * hd + d0;
        const float *w = sc + (size_t)kvh * grp * srow;
        float *o = a->out + (size_t)kvh * grp * hd + d0;
        for (uint32_t gi = 0; gi < grp; gi++)
            memset(o + (size_t)gi * hd, 0, (d1 - d0) * sizeof(float));
        for (uint32_t j = 0; j < n; ) {
            uint32_t s = (slot0 + j) % cap, run = cap - s < n - j ? cap - s : n - j;
            pn_k_attn_accum_n(o, hd, grp, w + j, srow, vb + (size_t)s * hd, hd,
                              run, d1 - d0);
            j += run;
        }
        u0 = ue;
    }
}

/* A prompt chunk, where the item above is the wrong shape. Its G rows are
 * the query heads of one column, and a model with two of them per kv head
 * (Qwen3) converts every K and V element from fp16 to feed two FMAs, on two
 * dependent chains sixteen deep: 19.6 GMAC/s, a quarter of the fp32 peak and
 * a fifth of an embedding pass. Here an item is one query head over a block
 * of PN_ATTN_CB columns instead. That head's rows in consecutive columns sit
 * q_stride apart in q and out alike, so the same two kernels take the whole
 * block as their G, with nothing gathered: each converted element feeds
 * PN_ATTN_CB rows.
 *
 * Column t of the block sees positions [0, p0+t], so the block's first
 * column sets a run every row shares and each later row has up to CB-1 more.
 * Those go through the same kernels as a triangle: position n+d-1 for rows d
 * and after. Bit-exact against the item above: a score is its own dot, the
 * row max is a max over the same values, and every output element takes the
 * same FMAs in the same ascending position order, split at a different
 * place. Only full-attention layers: a window gives every column a different
 * first position and a ring that wraps, and those keep the item above.
 *
 * Only below four query heads per kv head, too. G rows keep 2G FMA chains in
 * flight and the A76 wants eight (two pipes, four cycles), so from four up
 * the item above is not latency bound and the block only adds its triangle:
 * against the item above, prefill +0.7% slower on MiniCPM5 (G = 8, both
 * files, 3/3 quads) and flat on K2-Horizon-0.9B (G = 4), where Qwen3 (G = 2)
 * is 7-10% faster. backend/neon-dp/CLIMB.md, A1 and A1b. */
#ifndef PN_ATTN_CB
#define PN_ATTN_CB 8
#endif

/* An encoder chunk (c->bidir_n) takes this path too, and more simply: on a
 * full-attention layer every column sees the whole input, [0, bidir_n), so
 * a block's rows share one run and there is no triangle. Two things differ
 * from a prompt chunk, both measured on Qwen3.5's vision tower (12 heads of
 * 64, one kv head each) at 3920 patches (980 image tokens) on a Pi 5, where
 * the item above took 48.9 s over the image's 283 GMAC of attention and
 * eight-column blocks dealt as a prompt's are 13.6 (backend/neon-dp/CLIMB.md,
 * v1-v4):
 *
 *   - the items go head-major (and one at a time, enc_take below, which is
 *     what makes it so), so the four threads share one head's
 *     K and V at a time, 1 MB at that length, where dealing them by column
 *     block streams four heads' 4 MB through a 2 MB L3: 13.6 -> 8.5 s;
 *   - a block is sixteen columns, which halves the K/V read per MAC again
 *     and takes the tiled scores at G = 16: 8.5 -> 8.2 s, and 7.9 with the
 *     backend's sixteen-row accumulate.
 *
 * A backend may also take a block whole (pn_k_attn_bidir, backend/kernels.h),
 * from an fp32 twin of the cache; neon-dp does at head_dim 64 and 72, where
 * it is 55 GMAC/s on four A76 cores against 40 composed at 64 and 21 at 72.
 *
 * Bit-exact against the item above by the same argument as the block's. */
#define PN_ATTN_CB_ENC 16

/* An encoder job's next item. pn_deal hands each thread a contiguous share
 * of the items, which head-major is a different head for each thread, so
 * four heads' K and V stream through the cache at once and each block of
 * one re-reads its head from L3 or DRAM. Taken one at a time in order, the
 * threads are on consecutive blocks of one head and read its K and V from
 * the L3 they share: a layer of Gemma 4's tower (2394 patches, 1.2 MB of
 * fp32 K and V a head) attends in 165 ms on a Pi 5 this way and in 364
 * dealt (backend/neon-dp/CLIMB.md, 2026-10-19, a8). An item is a block of
 * sixteen columns over every patch, 0.1-0.7 ms, against one atomic add. */
static int enc_take(attn_job *a, uint32_t total, uint32_t *i0, uint32_t *i1) {
    uint32_t it = atomic_fetch_add_explicit(&a->next, 1, memory_order_relaxed);
    if (it >= total) return 0;
    *i0 = it; *i1 = it + 1;
    return 1;
}

static void attn_block_worker(void *ud, int idx, int nth) {
    attn_job *a = ud;
    pn_ctx *c = a->c;
    const pn_layer_geom *g = &c->m->geom[a->l];
    uint32_t hd = g->head_dim, nh = g->n_heads, grp = nh / g->n_kv_heads;
    pn_kv *kv = &c->kv[a->l];
    float scale = 1.0f / sqrtf((float)hd);
    uint32_t enc = c->bidir_n, CB = enc ? PN_ATTN_CB_ENC : PN_ATTN_CB;
    uint32_t nblk = (a->T + CB - 1) / CB;
    float *scores = c->scores + (size_t)idx * c->scores_stride;
    uint32_t srow = c->max_ctx + 64;
    (void)nth;

    uint32_t it0, it_end;
    while (enc ? enc_take(a, nblk * nh, &it0, &it_end) : pn_deal_take(&a->d, idx, &it0, &it_end))
    for (uint32_t it = it0; it < it_end; it++) {
        uint32_t h  = enc ? it / nblk : it % nh;
        uint32_t t0 = (enc ? it % nblk : it / nh) * CB;
        uint32_t R = a->T - t0 < CB ? a->T - t0 : CB;
        /* what every row sees, and how many rows see more */
        uint32_t n = enc ? enc : a->p0 + t0 + 1, tri = enc ? 1 : R;
        const float *q = a->q + (size_t)t0 * a->q_stride + (size_t)h * hd;
        float *o = a->out + (size_t)t0 * nh * hd + (size_t)h * hd;
        const uint16_t *kb = kv->k + (size_t)(h / grp) * kv->cap * hd;
        const uint16_t *vb = kv->v + (size_t)(h / grp) * kv->cap * hd;

        /* an encoder block may be the backend's whole, from the cache's fp32
         * twin (backend/kernels.h) */
        if (enc && c->kv32_k && pn_k_attn_bidir_hd(hd)) {
            size_t kvo = (size_t)(h / grp) * kv->cap * hd;
            pn_k_attn_bidir(o, nh * hd, q, a->q_stride, R, c->kv32_k + kvo, c->kv32_v + kvo,
                            hd, n, hd, scale, scores);
            continue;
        }
        float rowmax[PN_MAX_GROUP];      /* the score slab's rows, so CB's cap */
        for (uint32_t r = 0; r < R; r++) rowmax[r] = -INFINITY;
        pn_k_attn_scores_n(scores, srow, q, a->q_stride, R, kb, hd, n, hd, scale, rowmax);
        for (uint32_t d = 1; d < tri; d++)
            pn_k_attn_scores_n(scores + (size_t)d * srow + n + d - 1, srow,
                               q + (size_t)d * a->q_stride, a->q_stride, R - d,
                               kb + (size_t)(n + d - 1) * hd, hd, 1, hd, scale,
                               rowmax + d);
        for (uint32_t r = 0; r < R; r++)
            pn_k_softmax_row(scores + (size_t)r * srow, n + (tri > 1 ? r : 0), rowmax[r]);

        for (uint32_t r = 0; r < R; r++) memset(o + (size_t)r * nh * hd, 0, hd * sizeof(float));
        pn_k_attn_accum_n(o, nh * hd, R, scores, srow, vb, hd, n, hd);
        for (uint32_t d = 1; d < tri; d++)
            pn_k_attn_accum_n(o + (size_t)d * nh * hd, nh * hd, R - d,
                              scores + (size_t)d * srow + n + d - 1, srow,
                              vb + (size_t)(n + d - 1) * hd, hd, 1, hd);
    }
}

/* An encoder block over fp32 K and V (m->kv_f32): R <= 16 columns of one
 * head, as attn_block_worker deals them, as two f32 matmuls through the
 * backend's pn_k_gemm_f32 - the scores with the K rows as the matrix and the
 * queries as its input, then the output with V's transposed rows as the
 * matrix and the softmaxed scores as its input - so every backend's own
 * tested kernel does the work and nothing is narrowed. A windowed layer's
 * block scores the run its columns see between them, `window` past either
 * end of it, and each row's softmax covers its own window and leaves the
 * rest of the run zero, which then adds nothing to its output: 16 columns
 * at window 64 score 144 positions for the 129 each sees. Why fp32 at all is
 * the converter's measurement (convert_modernbert_hf). */
static void attn_f32_worker(void *ud, int idx, int nth) {
    attn_job *a = ud;
    pn_ctx *c = a->c;
    const pn_layer_geom *g = &c->m->geom[a->l];
    uint32_t hd = g->head_dim, nh = g->n_heads, grp = nh / g->n_kv_heads;
    uint32_t cap = c->kv[a->l].cap, w = g->window, N = c->bidir_n;
    uint32_t CB = PN_ATTN_CB_ENC, nblk = (a->T + CB - 1) / CB, srow = c->max_ctx + 64;
    float scale = 1.0f / sqrtf((float)hd);
    float *sc = c->scores + (size_t)idx * c->scores_stride;
    uint32_t it0, it_end;
    (void)nth;
    while (enc_take(a, nblk * nh, &it0, &it_end)) {
        uint32_t h = it0 / nblk, t0 = (it0 % nblk) * CB, kvh = h / grp;
        uint32_t R = a->T - t0 < CB ? a->T - t0 : CB, p = a->p0 + t0;
        uint32_t lo = w && p > w ? p - w : 0;
        uint32_t hi = w && p + R + w < N ? p + R + w : N;
        pn_k_gemm_f32(sc, srow, 0, hi - lo, c->kv32_k + ((size_t)kvh * cap + lo) * hd,
                      hd * sizeof(float), PN_F32, hd,
                      a->q + (size_t)t0 * a->q_stride + (size_t)h * hd, a->q_stride, R, NULL);
        for (uint32_t r = 0; r < R; r++) {
            float *row = sc + (size_t)r * srow;
            uint32_t q = p + r;
            uint32_t rlo = (w && q > w ? q - w : 0) - lo;
            uint32_t rhi = (w && q + w + 1 < N ? q + w + 1 : N) - lo;
            float mx = -INFINITY;
            for (uint32_t j = rlo; j < rhi; j++) {
                row[j] *= scale;
                if (row[j] > mx) mx = row[j];
            }
            pn_k_softmax_row(row + rlo, rhi - rlo, mx);
            for (uint32_t j = 0; j < rlo; j++) row[j] = 0;
            for (uint32_t j = rhi; j < hi - lo; j++) row[j] = 0;
        }
        pn_k_gemm_f32(a->out + (size_t)t0 * nh * hd + (size_t)h * hd, nh * hd, 0, hd,
                      c->kv32_v + (size_t)kvh * hd * cap + lo, cap * sizeof(float), PN_F32,
                      hi - lo, sc, srow, R, NULL);
    }
}

void pn_attn_from(pn_ctx *c, uint32_t l, const float *q, const float *k,
                  const float *v, uint32_t T, uint32_t p0, uint32_t t0, float *out) {
    const pn_layer_geom *g = &c->m->geom[l];
    uint32_t q_stride = g->n_heads * g->head_dim, kv_stride = g->n_kv_heads * g->head_dim;
    if (g->n_heads / g->n_kv_heads > PN_MAX_GROUP)
        pn_die("layer %u: %u query heads per kv head, this build holds %u",
               l, g->n_heads / g->n_kv_heads, PN_MAX_GROUP);
    pn_act_drop(c);
    attn_job a = { .c = c, .l = l, .T = T, .p0 = p0, .q = q, .k = k, .v = v,
                   .q_stride = q_stride, .kv_stride = kv_stride, .out = out };
    if (k) pn_parallel_for(T, T * kv_stride, attn_store, &a);
    if (t0 >= T) return;
    /* the workers attend a->T columns from a->p0, reading q and writing out
     * from their first row, so the attended columns are just a shorter chunk */
    a.T = T - t0;
    a.p0 = p0 + t0;
    if (c->bidir_n && c->m->kv_f32) {
        pn_pool_run_width(attn_f32_worker, &a, "attention, fp32 blocks");
        return;
    }
    /* A decode column goes by position only where the head split leaves the
     * pool uneven: the kv heads neither fill it whole nor split into equal
     * groups. MiniCPM5-1B (2 kv heads, G 8, four threads) splits evenly into
     * four G = 4 items, and by position it read 2-3% slower on a Pi 400 at
     * 2048 positions and level at 540 (backend/neon/CLIMB.md, D1/D2). The
     * shared score rows live in the per-thread slabs, hence the head cap. */
    uint32_t nth = (uint32_t)pn_pool_width(), nkv = g->n_kv_heads, grp = g->n_heads / nkv;
    int even = nkv % nth == 0 || (nth % nkv == 0 && grp % (nth / nkv) == 0);
    /* (a set's columns read the runs only attn_worker takes) */
    if (a.T == 1 && !even && g->n_heads <= nth * PN_MAX_GROUP && !c->bidir_n && !c->set) {
        /* positions in pieces of 16, then head_dim slices of PN_ATTN_DB */
        uint32_t n = a.p0 + 1 - ((g->window && a.p0 + 1 > g->window) ? a.p0 + 1 - g->window : 0);
        uint32_t per = g->head_dim / PN_ATTN_DB ? g->head_dim / PN_ATTN_DB : 1;
        pn_deal_init(&a.d, n, 16, (int)nth);
        pn_deal_init(&a.d2, nkv * per, 1, (int)nth);
        pn_pool_run_width(attn_decode_worker, &a, "attention by position");
        return;
    }
    int block = a.T > 1 && !g->window && g->n_heads / g->n_kv_heads < 4 && !c->set;
    if (block) {
        uint32_t CB = c->bidir_n ? PN_ATTN_CB_ENC : PN_ATTN_CB;
        pn_deal_init(&a.d, ((a.T + CB - 1) / CB) * g->n_heads, 1, (int)nth);
        pn_pool_run_width(attn_block_worker, &a, "attention, blocks");
        return;
    }
    /* attn_worker's item is one (column, kv head) pair, answering all the
     * query heads that share that kv head from a single pass over the cache.
     * When there are fewer such pairs than threads - decode, where T is 1 -
     * the query heads get split so no core sits idle, at the cost of reading
     * the cache once per split rather than once. And again while the items
     * do not divide evenly over the pool: a chunk of five columns over two kv
     * heads is ten items over four threads, which is three rounds of work for
     * two and a half rounds of arithmetic. Splitting the query heads once
     * more makes it twenty items and five rounds of half-size ones. Costs a
     * second pass over the same kv head's cache, which c5 above measured to
     * be free here because this loop is issue bound and not bandwidth bound.
     * Worth 5.42 -> 4.26 ms at T=3 and 8.50 -> 7.39 at T=5 (MiniCPM5-1B,
     * position 256); T=2, 4, 6 and 8 divide evenly already and do not
     * move. */
    a.splits = 1;
    while (a.T * nkv * a.splits < nth && a.splits < grp) a.splits *= 2;
    while ((a.T * nkv * a.splits) % nth && a.splits < grp) a.splits *= 2;
    pn_deal_init(&a.d, a.T * nkv * a.splits, 1, (int)nth);
    pn_pool_run_width(attn_worker, &a, "attention, heads");
}

void pn_attn(pn_ctx *c, uint32_t l, const float *q, const float *k,
             const float *v, uint32_t T, uint32_t p0, float *out) {
    pn_attn_from(c, l, q, k, v, T, p0, 0, out);
}

/* -------------------------------------------------------- elementwise -- */

typedef struct { float *a; const float *b; } pair_job;

static void ew_add(void *ud, uint32_t i0, uint32_t i1) {
    pair_job *j = ud;
    for (uint32_t i = i0; i < i1; i++) j->a[i] += j->b[i];
}
static void ew_swiglu(void *ud, uint32_t i0, uint32_t i1) {
    pair_job *j = ud;
    pn_k_swiglu(j->a + i0, j->b + i0, i1 - i0);
}
static void ew_geglu(void *ud, uint32_t i0, uint32_t i1) {
    pair_job *j = ud;
    pn_k_geglu(j->a + i0, j->b + i0, i1 - i0);
}

void pn_add(pn_ctx *c, float *a, const float *b, size_t n) {
    pn_act_drop(c); pair_job j = { a, b };
    pn_parallel_ew((uint32_t)n, (uint32_t)n, ew_add, &j);
}
/* The work each is worth handing to the pool, in float adds (core/pool.c):
 * on one Pi 5 core a SwiGLU element is 3.1 ns (the backend's vector expf)
 * and a GELU element 10.8 ns (erff), against 0.55 for an add. */
void pn_swiglu(pn_ctx *c, float *a, const float *b, size_t n) {
    pn_act_drop(c); pair_job j = { a, b };
    pn_parallel_ew((uint32_t)n, (uint32_t)n * 6, ew_swiglu, &j);
}
void pn_geglu(pn_ctx *c, float *a, const float *b, size_t n) {
    pn_act_drop(c); pair_job j = { a, b };
    pn_parallel_ew((uint32_t)n, (uint32_t)n * 20, ew_geglu, &j);
}

/* GELU's tanh approximation, which is what Gemma trained with
 * (gelu_pytorch_tanh) and is not the erf form above: the two differ by up to
 * 1e-3 of a unit near x = -2. Its work figure is SwiGLU's, because the
 * vector backends answer it on the same sigmoid (backend/kernels.h). */
static void ew_geglu_tanh(void *ud, uint32_t i0, uint32_t i1) {
    pair_job *j = ud;
    pn_k_geglu_tanh(j->a + i0, j->b + i0, i1 - i0);
}
void pn_geglu_tanh(pn_ctx *c, float *a, const float *b, size_t n) {
    pn_act_drop(c); pair_job j = { a, b };
    pn_parallel_ew((uint32_t)n, (uint32_t)n * 6, ew_geglu_tanh, &j);
}

/* A plain GELU is the GeGLU kernel against a gate of ones: x * 1.0f is
 * exact, so this is the backend's own GELU - its vector tanh or erf, at
 * that kernel's speed - and nothing else, without a seventh kernel for
 * every backend to carry. The ones live on the stack, one run at a time;
 * writing them is one store beside the twenty-odd operations of the GELU. */
#define PN_GELU_RUN 256

typedef struct { float *a; int tanh_form; } gelu_job;

static void gelu_runs(void *ud, uint32_t i0, uint32_t i1) {
    gelu_job *j = ud;
    float ones[PN_GELU_RUN];
    for (int k = 0; k < PN_GELU_RUN; k++) ones[k] = 1.0f;
    for (uint32_t i = i0; i < i1; i += PN_GELU_RUN) {
        uint32_t n = i1 - i < PN_GELU_RUN ? i1 - i : PN_GELU_RUN;
        if (j->tanh_form) pn_k_geglu_tanh(j->a + i, ones, n);
        else              pn_k_geglu(j->a + i, ones, n);
    }
}

/* the work figures are pn_geglu_tanh's and pn_geglu's */
void pn_gelu_tanh(pn_ctx *c, float *a, size_t n) {
    pn_act_drop(c); gelu_job j = { a, 1 };
    pn_parallel_ew((uint32_t)n, (uint32_t)n * 6, gelu_runs, &j);
}
void pn_gelu(pn_ctx *c, float *a, size_t n) {
    pn_act_drop(c); gelu_job j = { a, 0 };
    pn_parallel_ew((uint32_t)n, (uint32_t)n * 20, gelu_runs, &j);
}

typedef struct { float *a; float s; } scale_job;
static void ew_scale(void *ud, uint32_t i0, uint32_t i1) {
    scale_job *j = ud;
    for (uint32_t i = i0; i < i1; i++) j->a[i] *= j->s;
}
void pn_scale(pn_ctx *c, float *a, float s, size_t n) {
    pn_act_drop(c); scale_job j = { a, s };
    pn_parallel_ew((uint32_t)n, (uint32_t)n, ew_scale, &j);
}

/* A per-head sigmoid gate on the attention output. One elementwise op, not a
 * new abstraction: the architecture that needs it says so in its layer body
 * and nothing else in the tree changes. */
typedef struct { float *attn; const float *gate; uint32_t n_heads, head_dim; } gate_job;

static void ew_gate(void *ud, uint32_t i0, uint32_t i1) {
    gate_job *j = ud;
    for (uint32_t i = i0; i < i1; i++) {
        float s = sigmoidf(j->gate[i]);
        float *p = j->attn + (size_t)i * j->head_dim;
        for (uint32_t d = 0; d < j->head_dim; d++) p[d] *= s;
    }
}

void pn_head_gate(pn_ctx *c, float *attn, const float *gate, uint32_t T,
                  uint32_t n_heads, uint32_t head_dim) {
    pn_act_drop(c);
    gate_job j = { attn, gate, n_heads, head_dim };
    /* a sigmoid per head, 8.9 ns on a Pi 5 core: about 17 adds (core/pool.c) */
    pn_parallel_for(T * n_heads, T * n_heads * (head_dim + 17), ew_gate, &j);
}

/* ---------------------------------------------------------- short conv -- */

#define PN_MAX_CONV_W PN_K_CONV_MAX

/* Depthwise causal convolution along the sequence, with the taps written the
 * way transformers' LFM2 writes them: tap j multiplies the input at position
 * t - (K-1) + j, so the last tap lands on the current position. The order
 * lives here and nowhere else; if a reference disagrees, this loop is the one
 * line to flip.
 *
 * Positions before the chunk come from the layer's carry, which is the last
 * K-1 rows of the *input* (b * x), not of the output - that is what makes a
 * chunk boundary invisible. */
typedef struct {
    pn_ctx *c;
    uint32_t l, T, stride, K, C;
    const float *w, *b, *cc, *x;
    float *out;
} conv_job;

/* The LFM2 shape: the input is multiplied by one projection and the output by
 * another. Qwen3.5's - no gates, a SiLU on the output instead - is
 * pn_k_conv_silu in the backend, because it is 12% of that model's prefill.
 *
 * Written the obvious way - channel outer, a rolling history, positions
 * inner - this is a loop nest gcc will not vectorise, and it ran at 0.35
 * GMAC/s, 3-5% of an LFM2.5 prefill. So the walk goes position by position
 * over a tile of channels instead, with the tile's taps turned tap-major on
 * the stack: every inner loop is then one pass over contiguous channels,
 * which gcc does vectorise. A tap that reaches back into the chunk recomputes
 * that row's b * x (one rounding, the same float) rather than keeping it;
 * one that reaches before the chunk reads the carry, which is rewritten only
 * after the walk. Each output takes the same products and fused adds in the
 * same tap order as the obvious loop, so the same bits
 * (backend/neon-dp/CLIMB.md, "LFM2.5 and Spark-X2.5 on pi5c", C1). */
#define PN_CONV_TILE 64

static void conv_chans(void *ud, uint32_t c0, uint32_t c1) {
    conv_job *j = ud;
    float *state = j->c->kv[j->l].state;
    uint32_t K = j->K, C = j->C, T = j->T, st = j->stride;
    for (uint32_t a = c0; a < c1; a += PN_CONV_TILE) {
        uint32_t n = c1 - a < PN_CONV_TILE ? c1 - a : PN_CONV_TILE;
        float w[PN_MAX_CONV_W][PN_CONV_TILE];
        for (uint32_t i = 0; i < n; i++)
            for (uint32_t r = 0; r < K; r++) w[r][i] = j->w[(size_t)(a + i) * K + r];

        for (uint32_t t = 0; t < T; t++) {
            const float *restrict b = j->b + (size_t)t * st + a;
            const float *restrict x = j->x + (size_t)t * st + a;
            const float *restrict cc = j->cc + (size_t)t * st + a;
            float *restrict y = j->out + (size_t)t * C + a;
            for (uint32_t i = 0; i < n; i++) y[i] = w[K - 1][i] * (b[i] * x[i]);
            for (uint32_t r = 0; r + 1 < K; r++) {
                /* tap r reads position t - (K-1) + r, as row p of the carry
                 * when that is before the chunk */
                if (t + r + 1 < K) {
                    const float *restrict h = state + (size_t)(t + r) * C + a;
                    for (uint32_t i = 0; i < n; i++) y[i] += w[r][i] * h[i];
                } else {
                    size_t back = (size_t)(K - 1 - r) * st;
                    const float *restrict pb = b - back, *restrict px = x - back;
                    for (uint32_t i = 0; i < n; i++) y[i] += w[r][i] * (pb[i] * px[i]);
                }
            }
            for (uint32_t i = 0; i < n; i++) y[i] = cc[i] * y[i];
        }

        /* the carry: the input at the chunk's last K-1 positions, or, for a
         * chunk shorter than that, the old carry's later rows moved up */
        for (uint32_t r = 0; r + 1 < K; r++) {
            float *restrict s = state + (size_t)r * C + a;
            if (T + r + 1 < K) {
                const float *restrict h = state + (size_t)(T + r) * C + a;
                for (uint32_t i = 0; i < n; i++) s[i] = h[i];
            } else {
                size_t o = (size_t)(T + r + 1 - K) * st + a;
                for (uint32_t i = 0; i < n; i++) s[i] = j->b[o + i] * j->x[o + i];
            }
        }
    }
}

static void conv_silu_chans(void *ud, uint32_t c0, uint32_t c1) {
    conv_job *j = ud;
    pn_k_conv_silu(j->out, j->x, j->stride, j->T, j->w,
                   j->c->kv[j->l].state, j->C, j->K, c0, c1);
}

void pn_shortconv(pn_ctx *c, uint32_t l, const pn_tensor *w,
                  const float *b, const float *cc, const float *x, uint32_t stride,
                  uint32_t T, float *out) {
    uint32_t K = w->cols, C = w->rows;
    if (K > PN_MAX_CONV_W) pn_die("short conv width %u, this build holds %u",
                                  K, PN_MAX_CONV_W);
    pn_act_drop(c);
    conv_job j = { c, l, T, stride, K, C, (const float *)w->data, b, cc, x, out };
    pn_parallel_for(C, T * C * K, conv_chans, &j);
}

void pn_conv_silu(pn_ctx *c, uint32_t l, const pn_tensor *w,
                  const float *x, uint32_t stride, uint32_t T, float *out) {
    uint32_t K = w->cols, C = w->rows;
    if (K > PN_MAX_CONV_W) pn_die("short conv width %u, this build holds %u",
                                  K, PN_MAX_CONV_W);
    pn_act_drop(c);
    conv_job j = { c, l, T, stride, K, C, (const float *)w->data, NULL, NULL, x, out };
    pn_parallel_for(C, T * C * K, conv_silu_chans, &j);
}

/* ------------------------------------------------------ linear attention -- */

/* L2 norm over a head. The sum of squares goes in double for the same reason
 * pn_rmsnorm's does: it costs nothing here and it makes this the one step the
 * numpy reference and every backend agree on exactly. */
typedef struct {
    float *x; uint32_t n_heads, head_dim, stride; float eps;
} l2_job;

static void l2_rows(void *ud, uint32_t t0, uint32_t t1) {
    l2_job *j = ud;
    for (uint32_t t = t0; t < t1; t++) {
        float *row = j->x + (size_t)t * j->stride;
        for (uint32_t h = 0; h < j->n_heads; h++) {
            float *p = row + (size_t)h * j->head_dim;
            double ss = 0;
            for (uint32_t i = 0; i < j->head_dim; i++) ss += (double)p[i] * (double)p[i];
            float sc = 1.0f / sqrtf((float)ss + j->eps);
            for (uint32_t i = 0; i < j->head_dim; i++) p[i] *= sc;
        }
    }
}

void pn_l2norm_heads(pn_ctx *c, float *x, uint32_t T, uint32_t n_heads,
                     uint32_t head_dim, uint32_t stride, float eps) {
    pn_act_drop(c);
    l2_job j = { x, n_heads, head_dim, stride, eps };
    pn_parallel_for(T, T * n_heads * head_dim, l2_rows, &j);
}

/* The gated delta rule.
 *
 * Per value head the layer carries a [k_dim][v_dim] fp32 state, and per token
 *
 *     S  <- S * exp(g)
 *     S  <- S + k (x) ((v - k^T S) * beta)
 *     o   = q^T S
 *
 * The walk over S is pn_k_delta_chunk in the backend; what is left here is the
 * per-head scalars - the softplus, the decay, the gate - and the split. A
 * head's tokens go to the backend as one chunk rather than one call each:
 * the answer is the same, and a chunk lets the backend keep a slice of S in
 * registers from the first token to the last, which on a Pi 5 took a
 * Qwen3.5-9B prefill's recurrence from 1067 to 683 ms (backend/neon-dp/CLIMB.md,
 * "MiMo-V2.6-Distill-Qwen-9B", D2).
 *
 * Heads are independent, so the parallel split is over heads and not over the
 * sequence - the sequence is the one axis this cannot be split on, because the
 * state at token t is the state after token t-1. That is also why a chunk
 * boundary is invisible: the state simply stays where it is between calls.
 */
#define PN_MAX_LIN_DIM 256

typedef struct {
    pn_ctx *c;
    uint32_t l, T, stride, nv, rep, dk, dv;
    const float *q, *k, *v, *a, *b;
    const float *A, *dt;
    float *out;
} delta_job;

static void delta_heads(void *ud, uint32_t h0, uint32_t h1) {
    delta_job *j = ud;
    uint32_t dk = j->dk, dv = j->dv, nv = j->nv, T = j->T, st = j->stride;
    float *base = j->c->kv[j->l].lin;
    float qscale = 1.0f / sqrtf((float)dk);
    float kv[PN_MAX_LIN_DIM];
    for (uint32_t h = h0; h < h1; h++) {
        float *S = base + (size_t)h * dk * dv;
        uint32_t kh = h / j->rep;          /* the key head this value head reads */
        float decay_a = j->A[h], dt_b = j->dt[h];
        for (uint32_t t0 = 0; t0 < T; t0 += PN_CHUNK) {
            uint32_t n = T - t0 < PN_CHUNK ? T - t0 : PN_CHUNK;
            float decay[PN_CHUNK], beta[PN_CHUNK];
            for (uint32_t t = 0; t < n; t++) {
                /* softplus, by the identity that keeps a large argument finite */
                float x = j->a[(size_t)(t0 + t) * nv + h] + dt_b;
                float sp = x > 20.0f ? x : pn_logf(1.0f + pn_expf(x));
                decay[t] = pn_expf(decay_a * sp);
                beta[t]  = sigmoidf(j->b[(size_t)(t0 + t) * nv + h]);
            }
            pn_k_delta_chunk(S, dk, dv, n,
                             j->q + (size_t)t0 * st + (size_t)kh * dk,
                             j->k + (size_t)t0 * st + (size_t)kh * dk, st,
                             j->v + (size_t)t0 * st + (size_t)h * dv, st,
                             decay, beta, qscale,
                             j->out + ((size_t)t0 * nv + h) * dv, nv * dv, kv);
        }
    }
}

/* Heads are independent, so the split is over heads; how many threads it is
 * worth splitting over is not the same question in the two regimes. At T=1
 * the state is read from DRAM and written back to it - 37.8 MB a token for
 * the 0.8B - and the board saturates on that stream well before four readers:
 * measured 228 / 211 / 203 / 254 ms over the 64-token decode at one to four
 * threads, so the fourth core costs 20%. That is the same fact
 * pn_k_gemv_threads answers for a decode gemv, so it answers it here too. A
 * prompt chunk reuses each state element across all T positions out of cache
 * and scales the other way: 1506 / 768 / 592 / 414 ms, linear, take them all. */
typedef struct { delta_job *j; pn_deal d; } delta_split_job;

static void delta_split(void *ud, int idx, int nth) {
    delta_split_job *d = ud;
    (void)nth;
    uint32_t h0, h1;
    while (pn_deal_take(&d->d, idx, &h0, &h1)) delta_heads(d->j, h0, h1);
}

void pn_gated_delta(pn_ctx *c, uint32_t l, const float *q, const float *k,
                    const float *v, uint32_t stride, const float *a,
                    const float *b, const pn_tensor *A, const pn_tensor *dt,
                    uint32_t T, float *out) {
    const pn_layer_geom *g = &c->m->geom[l];
    if (g->lin_v_dim > PN_MAX_LIN_DIM)
        pn_die("layer %u: value head of %u lanes, this build holds %u",
               l, g->lin_v_dim, PN_MAX_LIN_DIM);
    pn_act_drop(c);
    delta_job j = { c, l, T, stride, g->lin_v_heads,
                    g->lin_v_heads / g->lin_k_heads, g->lin_k_dim, g->lin_v_dim,
                    q, k, v, a, b, (const float *)A->data, (const float *)dt->data,
                    out };
    int nact = T == 1 ? pn_readers(c->m->main_type) : pn_prompt_threads();
    if (nact < 1 || g->lin_v_heads < 2) {
        delta_heads(&j, 0, g->lin_v_heads);
    } else {
        delta_split_job d = { .j = &j };
        pn_deal_init(&d.d, g->lin_v_heads, 1, nact);
        pn_pool_run_named(delta_split, &d, nact, "delta heads");
    }
}

/* KDA, Kimi Delta Attention (Ling 3.0): the delta rule above with a decay
 * per key channel. Per head h and lane i the decay's log is
 *
 *     g = lower * sigmoid(A[h] * (f + dt[h*dk + i]))      with A = exp(A_log)
 *
 * which keeps it in [lower, 0]: fla's "lower-bound" gate, the form Ling 3.0's
 * checkpoint asks for (kda_lower_bound -5). The decay exp(g) is written over
 * f in place - a head writes only its own lanes, so the heads stay
 * independent - and the recurrence is pn_k_kda_chunk. */
typedef struct {
    pn_ctx *c;
    uint32_t l, T, stride, nh, d, f_stride;
    const float *q, *k, *v, *b, *A, *dt;
    float *f, *out, lower;
} kda_job;

static void kda_heads(void *ud, uint32_t h0, uint32_t h1) {
    kda_job *j = ud;
    uint32_t d = j->d, nh = j->nh, st = j->stride;
    float *base = j->c->kv[j->l].lin;
    float qscale = 1.0f / sqrtf((float)d);
    float kv[PN_MAX_LIN_DIM];
    for (uint32_t h = h0; h < h1; h++) {
        float *S = base + (size_t)h * d * d;
        float a = j->A[h];
        const float *dt = j->dt + (size_t)h * d;
        for (uint32_t t = 0; t < j->T; t++) {
            float *f = j->f + (size_t)t * j->f_stride + (size_t)h * d;
            for (uint32_t i = 0; i < d; i++)
                f[i] = expf(j->lower * sigmoidf(a * (f[i] + dt[i])));
        }
        for (uint32_t t0 = 0; t0 < j->T; t0 += PN_CHUNK) {
            uint32_t n = j->T - t0 < PN_CHUNK ? j->T - t0 : PN_CHUNK;
            float beta[PN_CHUNK];
            for (uint32_t t = 0; t < n; t++)
                beta[t] = sigmoidf(j->b[(size_t)(t0 + t) * nh + h]);
            pn_k_kda_chunk(S, d, d, n,
                           j->q + (size_t)t0 * st + (size_t)h * d,
                           j->k + (size_t)t0 * st + (size_t)h * d, st,
                           j->v + (size_t)t0 * st + (size_t)h * d, st,
                           j->f + (size_t)t0 * j->f_stride + (size_t)h * d, j->f_stride,
                           beta, qscale,
                           j->out + ((size_t)t0 * nh + h) * d, nh * d, kv);
        }
    }
}

static void kda_split(void *ud, int idx, int nth) {
    struct { kda_job *j; pn_deal d; } *s = ud;
    (void)nth;
    uint32_t h0, h1;
    while (pn_deal_take(&s->d, idx, &h0, &h1)) kda_heads(s->j, h0, h1);
}

void pn_kda(pn_ctx *c, uint32_t l, const float *q, const float *k,
            const float *v, uint32_t stride, float *f, const float *b,
            const pn_tensor *A, const pn_tensor *dt, float lower,
            uint32_t T, float *out) {
    const pn_layer_geom *g = &c->m->geom[l];
    if (g->lin_v_dim > PN_MAX_LIN_DIM || g->lin_k_dim != g->lin_v_dim
        || g->lin_k_heads != g->lin_v_heads)
        pn_die("layer %u: KDA wants equal key and value heads of at most %u lanes",
               l, PN_MAX_LIN_DIM);
    pn_act_drop(c);
    kda_job j = { c, l, T, stride, g->lin_v_heads, g->lin_k_dim,
                  g->lin_v_heads * g->lin_k_dim, q, k, v, b,
                  (const float *)A->data, (const float *)dt->data, f, out, lower };
    int nact = T == 1 ? pn_readers(c->m->main_type) : pn_prompt_threads();
    if (nact < 1 || g->lin_v_heads < 2) {
        kda_heads(&j, 0, g->lin_v_heads);
    } else {
        struct { kda_job *j; pn_deal d; } s = { .j = &j };
        pn_deal_init(&s.d, g->lin_v_heads, 1, nact);
        pn_pool_run_named(kda_split, &s, nact, "KDA heads");
    }
}

/* -------------------------------------------------------------- forward -- */

/* A prompt's prefill reads one column of the last layer's output, the last
 * position's, and a chunk before the prompt's last reads none; the last layer
 * still has to store every column's K and V for the tokens that follow.
 * On a llama block that leaves wk and wv of the last layer's seven matmuls
 * running over the whole chunk. A Pi 5, 512-token prefill: -3.7 to -4.6% on
 * MiniCPM5-1B (24 layers), -3.8% on K2-Horizon-0.9B (28), -1.8% on
 * MiniCPM5-2B (42); a Qwen3-Embedding batch -2.9% (backend/neon-dp/CLIMB.md,
 * T1). The one column that is kept goes through the decode kernels rather
 * than the panel, which on some shapes rounds differently in the last bit. */
uint32_t pn_first_out(const pn_ctx *c, uint32_t l, uint32_t T) {
    if (c->kv_only) return T;
    return l + 1 == c->m->n_layers && c->keep < T ? T - c->keep : 0;
}

/* The input embedding of n tokens into x[n][hidden]. The scale is skipped,
 * not multiplied by one, when there is none, so the files without it compute
 * the bits they did before it existed. */
static void lookup_rows(float *out, const pn_tensor *w, const int32_t *ids, uint32_t n) {
    size_t rb = pn_row_bytes(w->type, w->cols);
    for (uint32_t t = 0; t < n; t++)
        pn_k_dequant_row(out + (size_t)t * w->cols,
                         (const char *)w->data + (size_t)ids[t] * rb, w->type, w->cols);
}

static void embed_rows(const pn_model *m, float *x, const int32_t *tokens, uint32_t n) {
    lookup_rows(x, &m->embedding, tokens, n);
    if (m->embed_scale != 1.0f)
        for (size_t i = 0; i < (size_t)n * m->hidden; i++) x[i] *= m->embed_scale;
}

void pn_lookup(pn_ctx *c, float *out, const pn_tensor *w, const int32_t *ids, uint32_t n) {
    pn_act_drop(c);
    lookup_rows(out, w, ids, n);
}

/* The rope rows up to position n, built from where the last call stopped.
 * Every row a chunk reads is below its last slot: an image's grid positions
 * never run ahead of their slots ("images", above). A rewind leaves the rows
 * past it in place, since a row depends on nothing but its position. */
static void rope_reach(pn_ctx *c, uint32_t n) {
    if (n <= c->rope_n) return;
    for (uint32_t i = 0; i < c->m->n_rope; i++)
        pn_build_rope(c->rope_cs[i], c->rope_n, n, &c->m->rope[i]);
    c->rope_n = n;
}

/* `keep`: how many trailing columns of the chunk the caller will read the
 * final hidden state of - T, 1 or 0. */
static void forward_chunk(pn_ctx *c, const int32_t *tokens, uint32_t T, uint32_t p0,
                          uint32_t keep) {
    pn_model *m = c->m;
    c->keep = keep;
    c->tok = tokens;
    pn_act_drop(c);
    rope_reach(c, p0 + T);
    pn_head_reach(c, p0 + T);   /* the sketch goes first if these rows leave it no room */
    embed_rows(m, c->x, tokens, T);
    /* an image's rows over its pads', and the positions an image moves */
    c->mpos_on = c->n_img ? image_columns(c, tokens, T, p0) : 0;
    if (T > 1) prompt_begin(c, T);

    for (uint32_t l = 0; l < m->n_layers; l++) {
        m->arch->layer(c, l, T, p0);
        /* The hook: the residual stream after layer l's FFN add, which is
         * HuggingFace's output_hidden_states[l+1]. Everything that steers a
         * model refers to this point and to nothing else. */
        pn_steer_apply(c, l, T);
        /* after the hook, as transformers records a layer's output before
         * _deepstack_process adds to it */
        if (l < m->img_deep && c->n_img) image_deep(c, l, T, p0);
    }
    if (T > 1) prompt_end();
}

/* The final norm of `rows` rows of x into out: an RMSNorm in
 * m->norm_groups groups, or the LayerNorm with no bias a Cohere block ends
 * with (m->final_ln). And one row of it, with no pool. */
static void final_norm(pn_ctx *c, float *out, const float *x, uint32_t rows) {
    pn_model *m = c->m;
    if (m->final_ln) pn_layernorm(c, out, x, &m->final_norm, NULL, rows, m->hidden, m->rms_eps);
    else pn_rmsnorm_g(c, out, x, &m->final_norm, rows, m->hidden, m->norm_groups);
}

static void final_norm_row(const pn_model *m, float *out, const float *x) {
    const float *w = (const float *)m->final_norm.data;
    if (m->final_ln) pn_layernorm_row(out, x, w, NULL, m->hidden, m->rms_eps);
    else pn_rmsnorm_row(out, x, w, m->hidden, m->norm_groups, m->rms_eps);
}

/* Final norm for every column of the chunk, then one batched lm_head. The
 * lm_head is the biggest matrix in a small model, so doing all T columns at
 * once rather than a token at a time is worth about 3x on a perplexity run. */
static void chunk_logits(pn_ctx *c, uint32_t T) {
    pn_model *m = c->m;
    if (!c->logits_all)
        c->logits_all = pn_alloc(float_bytes(pn_size_mul(c->chunk, m->vocab, "batched logits"),
                                             "batched logits"));
    final_norm(c, c->xn, c->x, T);
    pn_matmul(c, c->logits_all, c->xn, &m->lm_head, T);
    pn_softcap(c, c->logits_all, T);
}

void pn_prefill(pn_ctx *c, const int32_t *tokens, uint32_t n) {
    if (c->pos + n > c->max_ctx)
        pn_die("context overflow: %u + %u > %u", c->pos, n, c->max_ctx);
    uint32_t done = 0;
    while (done < n) {
        uint32_t T = n - done;
        if (T > c->chunk) T = c->chunk;
        forward_chunk(c, tokens + done, T, c->pos + done, done + T == n);
        done += T;
    }
    advance(c, n);
}

/* The final norm of the last position a run of n tokens left in c->x, which
 * holds only the last chunk, into dst[hidden]. */
static void last_norm(pn_ctx *c, uint32_t n, float *dst) {
    pn_model *m = c->m;
    pn_act_drop(c);     /* the row norm writes c->xn behind pn_rmsnorm's back */
    final_norm_row(m, dst, c->x + (size_t)((n - 1) % c->chunk) * m->hidden);
}

float *pn_forward(pn_ctx *c, const int32_t *tokens, uint32_t n, float *all) {
    pn_model *m = c->m;
    if (!all) {
        /* one token is a decode step: its jobs for everyone get the decode
         * width and its matmuls their readers (dec_begin) */
        int wp = n == 1 ? dec_begin(c) : -2;
        pn_prefill(c, tokens, n);
        last_norm(c, n, c->xn);
        /* the head is always the one last position, cold or warm: its own
         * decode kernels give the same bits either way */
        int po = c->panel_order;
        c->panel_order = 0;
        pn_head(c, c->xn, c->logits);
        c->panel_order = po;
        if (wp != -2) dec_end(wp);
        return c->logits;
    }
    if (c->pos + n > c->max_ctx)
        pn_die("context overflow: %u + %u > %u", c->pos, n, c->max_ctx);

    uint32_t done = 0;
    while (done < n) {
        uint32_t T = n - done;
        if (T > c->chunk) T = c->chunk;
        forward_chunk(c, tokens + done, T, c->pos + done, T);
        chunk_logits(c, T);
        for (uint32_t t = 0; t < T; t++)
            memcpy(all + (size_t)(done + t) * m->vocab,
                   c->logits_all + (size_t)t * m->vocab,
                   (size_t)m->vocab * sizeof(float));
        done += T;
    }
    advance(c, n);
    memcpy(c->logits, all + (size_t)(n - 1) * m->vocab,
           (size_t)m->vocab * sizeof(float));
    return c->logits;
}

/* A verify chunk: n tokens on from c->pos, and the final normed hidden state
 * of the last `keep` of them, with no head run on any. The caller puts a row
 * through the head when it gets to it (core/generate.c's walk), because most
 * rows of a missed draft are never read. */
const float *pn_forward_hidden(pn_ctx *c, const int32_t *tokens, uint32_t n,
                               uint32_t keep) {
    pn_model *m = c->m;
    uint32_t last = n % c->chunk ? n % c->chunk : c->chunk;   /* the last chunk */
    if (keep < 1 || keep > last) pn_die("forward_hidden: %u of %u rows", keep, n);
    if (c->pos + n > c->max_ctx)
        pn_die("context overflow: %u + %u > %u", c->pos, n, c->max_ctx);
    for (uint32_t done = 0; done < n; ) {
        uint32_t T = n - done < c->chunk ? n - done : c->chunk;
        forward_chunk(c, tokens + done, T, c->pos + done, done + T == n ? keep : 0);
        done += T;
    }
    advance(c, n);
    final_norm(c, c->xn, c->x + (size_t)(last - keep) * m->hidden, keep);
    return c->xn;
}

/* Whether layer l looks ahead in this forward: an encoder's every attention
 * layer (c->bidir_n), or a set's full-attention ones, where the state reads
 * the questions after it (c->set). */
static int looks_ahead(const pn_ctx *c, uint32_t l) {
    const pn_layer_geom *g = &c->m->geom[l];
    return g->kind == PN_LAYER_ATTN && (c->bidir_n || (c->set && !g->window));
}

/* A forward that looks ahead: an encoder's, or a set of questions'. A column
 * attends to the columns after it, so no chunk can finish such a layer before
 * every chunk has stored that layer's K and V: the loop is layer by layer,
 * with the whole input's residual stream held in X between layers, and each
 * layer that looks ahead swept twice when the input is longer than a chunk -
 * once storing K and V only (c->kv_only, which pn_first_out reports as "no
 * column to produce"), then again attending over all of them. The second
 * sweep recomputes K and V, about a tenth of an EmbeddingGemma 2 layer's
 * matmul work, rather than teach every arch a third mode. A layer that looks
 * only back - a set's convolutions and sliding windows - is swept once, in
 * order, which is also what the state it carries from chunk to chunk needs: a
 * second sweep would feed a convolution's last inputs, or a window's ring,
 * the end of the input before its start. An input that fits one chunk stores
 * before it attends anyway and is swept once. Returns X, [n][hidden], which
 * the caller frees. */
static float *layer_major(pn_ctx *c, const int32_t *tokens, uint32_t n) {
    pn_model *m = c->m;
    size_t H = m->hidden;
    float *X = pn_alloc(float_bytes(pn_size_mul(n, H, "encoder activations"),
                                    "encoder activations"));
    embed_rows(m, X, tokens, n);
    /* an image's rows over its pads', and nothing else: an encoder's images
     * are in line (EmbeddingGemma 2), so no position moves */
    if (c->n_img && (m->img_grid || m->img_deep))
        pn_die("%s: an encoder with grid image positions or DeepStack rows", m->hdr.name);
    for (uint32_t i = 0; i < c->n_img; i++) {
        const pn_ctx_image *im = &c->img[i];
        if (im->at + im->n > n) pn_die("embed: image rows past the input");
        for (uint32_t k = 0; k < im->n; k++)
            if (tokens[im->at + k] != m->img_pad)
                pn_die("slot %u is image row %u but holds token %d, not the pad %d",
                       im->at + k, k, tokens[im->at + k], m->img_pad);
        memcpy(X + (size_t)im->at * H, im->rows, (size_t)im->n * H * sizeof(float));
    }
    c->mpos_on = 0;
    rope_reach(c, n);
    for (uint32_t l = 0; l < m->n_layers; l++) {
        for (int sweep = n > c->chunk && looks_ahead(c, l) ? 0 : 1; sweep < 2; sweep++) {
            c->kv_only = sweep == 0;
            for (uint32_t p0 = 0; p0 < n; p0 += c->chunk) {
                uint32_t T = n - p0 < c->chunk ? n - p0 : c->chunk;
                memcpy(c->x, X + p0 * H, T * H * sizeof(float));
                pn_act_drop(c);
                c->keep = T;
                c->tok = tokens + p0;
                m->arch->layer(c, l, T, p0);
                if (sweep) memcpy(X + p0 * H, c->x, T * H * sizeof(float));
            }
        }
    }
    c->kv_only = 0;
    return X;
}

/* An encoder's forward: every column sees the whole input. */
static float *encode(pn_ctx *c, const int32_t *tokens, uint32_t n) {
    c->bidir_n = n;
    float *X = layer_major(c, tokens, n);
    c->bidir_n = 0;
    return X;
}

float *pn_forward_set(pn_ctx *c, const int32_t *tokens, uint32_t n, const pn_set_mask *mask) {
    pn_model *m = c->m;
    if (n == 0 || n > c->max_ctx) pn_die("forward_set: %u tokens, context %u", n, c->max_ctx);
    /* an encoder's layers share one cache (pn_ctx_new), which a set's do not */
    if (m->bidir) pn_die("%s: an encoder reads no question sets", m->hdr.name);
    if (mask->n != n || mask->state < 1 || mask->state > n)
        pn_die("forward_set: a mask of %u positions and a state of %u for %u tokens",
               mask->n, mask->state, n);
    for (uint32_t p = mask->state; p < n; p++)
        if (mask->lo[p] < mask->state || mask->lo[p] > p || mask->hi[p] <= p || mask->hi[p] > n)
            pn_die("forward_set: position %u's question is [%u, %u)", p, mask->lo[p], mask->hi[p]);
    /* from the start, as after pn_ctx_reset, but with the images kept */
    c->pos = c->hi = 0;
    carries_clear(c);
    c->set = mask;
    float *X = layer_major(c, tokens, n);
    c->set = NULL;
    final_norm(c, X, X, n);           /* row by row, so in place */
    pn_act_drop(c);
    return X;
}

void pn_embed(pn_ctx *c, const int32_t *tokens, uint32_t n, float *out) {
    pn_embed_images(c, tokens, n, NULL, NULL, 0, out);
}

void pn_embed_images(pn_ctx *c, const int32_t *tokens, uint32_t n,
                     const pn_image_embeds *e, const uint32_t *at, int n_img, float *out) {
    pn_model *m = c->m;
    if (n == 0) pn_die("embed: no tokens");
    if (n > c->max_ctx) pn_die("embed: %u tokens > context %u", n, c->max_ctx);
    pn_ctx_reset(c);
    for (int i = 0; i < n_img; i++) pn_ctx_add_image(c, at[i], &e[i]);
    if (!m->bidir) {
        pn_prefill(c, tokens, n);
        /* the same norm pn_forward feeds the lm_head, into the caller's row */
        last_norm(c, n, out);
        return;
    }
    /* Mean pooling over every final-normed position, prompt included
     * (sentence-transformers' include_prompt), summed in double; then the
     * projection, which is linear and so commutes with the mean. */
    float *X = encode(c, tokens, n);
    images_forget(c, 0);              /* read; the next input brings its own */
    size_t H = m->hidden;
    double *acc = pn_alloc(pn_size_mul(H, sizeof(double), "embedding accumulator"));
    float *row = pn_alloc(float_bytes(H, "embedding row"));
    for (uint32_t t = 0; t < n; t++) {
        final_norm_row(m, row, X + t * H);
        for (size_t i = 0; i < H; i++) acc[i] += row[i];
    }
    for (size_t i = 0; i < H; i++) c->xn[i] = (float)(acc[i] / n);
    pn_act_drop(c);
    if (m->embed_proj.data) pn_matmul(c, out, c->xn, &m->embed_proj, 1);
    else memcpy(out, c->xn, H * sizeof(float));
    free(row); free(acc); free(X);
}

void pn_encode_states(pn_ctx *c, const int32_t *tokens, uint32_t n, float *out) {
    pn_model *m = c->m;
    if (!m->bidir) pn_die("%s: every position's state is an encoder's", m->hdr.name);
    if (n == 0) pn_die("encode: no tokens");
    if (n > c->max_ctx) pn_die("encode: %u tokens > context %u", n, c->max_ctx);
    for (uint32_t t = 0; t < n; t++)
        if (tokens[t] < 0 || (uint32_t)tokens[t] >= m->vocab)
            pn_die("encode: token %d at %u is not in the vocabulary", tokens[t], t);
    pn_ctx_reset(c);
    float *X = encode(c, tokens, n);
    final_norm(c, out, X, n);
    pn_act_drop(c);
    free(X);
}

/* The heads a chunk of rows at a time, which is what pn_matmul's scratch
 * holds. GELU is pn_gelu (above), the backend's erf kernel the
 * encoder's own MLP runs. */
void pn_token_logits(pn_ctx *c, const int32_t *tokens, uint32_t n, float *out) {
    pn_model *m = c->m;
    uint32_t H = m->hidden, C = c->chunk, wmax = 0;
    if (!m->tc.n) pn_die("%s: no token heads", m->hdr.name);
    for (uint32_t i = 0; i < m->tc.n; i++) wmax = pn_max_u32(wmax, m->tc.labels[i]);
    float *h = pn_alloc(float_bytes(pn_size_mul(n, H, "token heads"), "token heads"));
    float *x = pn_alloc(float_bytes(pn_size_mul(C, H, "token heads"), "token heads"));
    float *y = pn_alloc(float_bytes(pn_size_mul(C, wmax, "token heads"), "token heads"));
    pn_encode_states(c, tokens, n, h);
    for (uint32_t r0 = 0; r0 < n; r0 += C) {
        uint32_t T = n - r0 < C ? n - r0 : C;
        const float *in = h + (size_t)r0 * H;
        if (m->tc.pre) {
            pn_matmul(c, x, in, &m->tc.dense, T);
            if (m->tc.dense_b.data) pn_add_bias(c, x, &m->tc.dense_b, T);
            pn_gelu(c, x, (size_t)T * H);
            pn_layernorm(c, x, x, &m->tc.norm, m->tc.norm_b.data ? &m->tc.norm_b : NULL,
                         T, H, m->tc.eps);
            in = x;
        }
        uint32_t off = 0;
        for (uint32_t i = 0; i < m->tc.n; i++) {
            uint32_t L = m->tc.labels[i];
            pn_matmul(c, y, in, &m->tc.w[i], T);
            if (m->tc.b[i].data) pn_add_bias(c, y, &m->tc.b[i], T);
            for (uint32_t t = 0; t < T; t++)
                memcpy(out + (size_t)(r0 + t) * m->tc.width + off, y + (size_t)t * L,
                       L * sizeof(float));
            off += L;
        }
    }
    pn_act_drop(c);
    free(h); free(x); free(y);
}

/* One dequantised row at a time into a worker's f32 slab, the one the gemm's
 * own f32 path uses, and its dot with every hidden state in double, as the
 * norm's sum is. A worker owns whole rows, so an output is the same bits at
 * any thread count. Dealt out over the pool because of d1-2B's boxes
 * (core/decide_set.c): each of a box's four edges is a hidden state scored
 * against the same 1000 coordinate rows, the numbers 0 to 999, and a set
 * asks for up to 16 boxes, so one call can be 64 states against 1000 rows. */
typedef struct {
    pn_ctx *c; const float *h; uint32_t nh; const int32_t *rows; uint32_t nrows; float *out;
    pn_deal d;
} lmr_job;

static void lmr_worker(void *ud, int idx, int nth) {
    lmr_job *j = ud;
    const pn_model *m = j->c->m;
    float *w = j->c->wrow + (size_t)idx * j->c->wrow_stride;
    size_t rb = pn_row_bytes(m->lm_head.type, m->hidden);
    uint32_t i0, i1;
    (void)nth;
    while (pn_deal_take(&j->d, idx, &i0, &i1))
        for (uint32_t r = i0; r < i1; r++) {
            pn_k_dequant_row(w, (const char *)m->lm_head.data + (size_t)j->rows[r] * rb,
                             m->lm_head.type, m->hidden);
            for (uint32_t i = 0; i < j->nh; i++) {
                const float *x = j->h + (size_t)i * m->hidden;
                double s = 0;
                for (uint32_t k = 0; k < m->hidden; k++) s += (double)w[k] * x[k];
                float v = (float)s;
                if (m->softcap > 0) v = m->softcap * pn_tanhf(v / m->softcap);
                j->out[(size_t)i * j->nrows + r] = v;
            }
        }
}

void pn_lm_rows(pn_ctx *c, const float *h, uint32_t nh, const int32_t *rows, uint32_t nrows,
                float *out) {
    const pn_model *m = c->m;
    for (uint32_t r = 0; r < nrows; r++)
        if (rows[r] < 0 || (uint32_t)rows[r] >= m->lm_head.rows)
            pn_die("lm_rows: row %d of a %u-row head", rows[r], m->lm_head.rows);
    lmr_job j = { .c = c, .h = h, .nh = nh, .rows = rows, .nrows = nrows, .out = out };
    int nth = pn_pool_width();
    pn_deal_init(&j.d, nrows, 1, nth);
    pn_pool_run_named(lmr_worker, &j, nth, "head rows, exact");
}

void pn_forward_rows(pn_ctx *c, const int32_t *tokens, uint32_t n,
                     const int32_t *rows, uint32_t nrows, float *out) {
    if (n == 0) pn_die("forward_rows: no tokens");
    pn_prefill(c, tokens, n);
    last_norm(c, n, c->xn);
    pn_lm_rows(c, c->xn, 1, rows, nrows, out);
}

/* The reference's PointerHead in fp32, as its weights are: the norm and the
 * projections a chunk of rows at a time, which is what pn_matmul's scratch
 * holds; the question's projection q once, and each option's score its key
 * against it, in double like pn_forward_rows. */
void pn_decide_scores(pn_ctx *c, const float *h, uint32_t n, double *out) {
    pn_model *m = c->m;
    uint32_t H = m->hidden, D = m->dec.dim;
    float *ln = pn_alloc(float_bytes(pn_size_mul(c->chunk, H, "decision head"), "decision head"));
    float *kq = pn_alloc(float_bytes(pn_size_mul(c->chunk, D, "decision head"), "decision head"));
    float *q = pn_alloc(float_bytes(D, "decision head"));
    pn_layernorm(c, ln, h + (size_t)n * H, &m->dec.norm, &m->dec.norm_b, 1, H, m->dec.eps);
    pn_matmul(c, q, ln, &m->dec.wq, 1);
    pn_add_bias(c, q, &m->dec.bq, 1);
    double scale = 1.0 / (sqrt((double)D) * m->dec.temperature);
    for (uint32_t r0 = 0; r0 < n; r0 += c->chunk) {
        uint32_t T = n - r0 < c->chunk ? n - r0 : c->chunk;
        pn_layernorm(c, ln, h + (size_t)r0 * H, &m->dec.norm, &m->dec.norm_b, T, H, m->dec.eps);
        pn_matmul(c, kq, ln, &m->dec.wk, T);
        pn_add_bias(c, kq, &m->dec.bk, T);
        for (uint32_t t = 0; t < T; t++) {
            double s = 0;
            for (uint32_t i = 0; i < D; i++) s += (double)kq[(size_t)t * D + i] * q[i];
            out[r0 + t] = s * scale;
        }
    }
    free(ln); free(kq); free(q);
}

/* Perplexity support: the same forward pass, but the lm_head runs for every
 * column of the chunk and only the target token's log-probability survives,
 * so this never holds more than one chunk of logits. */
void pn_forward_logprobs(pn_ctx *c, const int32_t *tokens, const int32_t *target,
                         uint32_t n, float *out) {
    pn_model *m = c->m;
    if (c->pos + n > c->max_ctx)
        pn_die("context overflow: %u + %u > %u", c->pos, n, c->max_ctx);

    uint32_t done = 0;
    while (done < n) {
        uint32_t T = n - done;
        if (T > c->chunk) T = c->chunk;
        forward_chunk(c, tokens + done, T, c->pos + done, T);
        chunk_logits(c, T);
        /* c->shortlist here is `PN_HEAD=sketch pinfer ppl`: every column
         * again through the two-stage head, over the batched exact logits,
         * so that its nll can be paired against theirs. */
        for (uint32_t t = 0; c->shortlist && t < T; t++)
            pn_head(c, c->xn + (size_t)t * m->hidden,
                    c->logits_all + (size_t)t * m->vocab);
        for (uint32_t t = 0; t < T; t++) {
            float *lg = c->logits_all + (size_t)t * m->vocab;
            float mx = lg[0];
            for (uint32_t v = 1; v < m->vocab; v++) if (lg[v] > mx) mx = lg[v];
            double sum = 0;
            for (uint32_t v = 0; v < m->vocab; v++) sum += pn_exp((double)(lg[v] - mx));
            out[done + t] = (lg[target[done + t]] - mx) - (float)pn_log(sum);
        }
        done += T;
    }
    advance(c, n);
}
