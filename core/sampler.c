/* Turning a logit vector into a token, and into something a person can read.
 *
 * The distribution is wide - a hundred thousand entries is normal now - and
 * decode is fast enough that anything O(V log V) per token shows up next to
 * the forward pass. Everything below is arranged around not touching the tail
 * of the vocabulary more often than it has to.
 */
#include "pinfer.h"
#include "kernels.h"   /* pn_k_softmax_row */
#include "libm.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { float p; int32_t i; } cand;

/* Vocabulary ids in the order they arrived, each once: a flag per id to ask
 * whether one is here, and the list, so a penalty is a pass over the ids
 * actually used rather than over the vocabulary. */
typedef struct { uint8_t *in; int32_t *ids; uint32_t n; } idset;

static void idset_add(idset *s, int32_t t) {
    if (!s->in[t]) { s->in[t] = 1; s->ids[s->n++] = t; }
}

static void idset_clear(idset *s) {
    for (uint32_t i = 0; i < s->n; i++) s->in[s->ids[i]] = 0;
    s->n = 0;
}

struct pn_sampler {
    pn_sampler_cfg cfg;
    int      hold_repeat;      /* reasoning block: the sets fill, no penalty */
    uint32_t vocab;
    uint64_t rng;
    cand    *buf;
    float   *row;              /* fill_probs' softmax, the vocabulary long */

    /* What each penalty counts, as vLLM counts it: the repetition penalty
     * every id the context holds - the prompt, a chat's earlier turns, the
     * answer so far - and the presence penalty only the answer's. */
    idset    ctx, ans;
};

static inline uint32_t xs(uint64_t *s) {   /* xorshift64* */
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1Dull) >> 32);
}
static inline float randf(uint64_t *s) { return (float)(xs(s) >> 8) / 16777216.0f; }

pn_sampler *pn_sampler_new(const pn_sampler_cfg *cfg, uint32_t vocab) {
    pn_sampler *s = pn_alloc(sizeof *s);
    s->cfg = *cfg;
    s->vocab = vocab;
    s->rng = cfg->seed ? cfg->seed : 0x243F6A8885A308D3ull;
    s->buf = pn_alloc((size_t)vocab * sizeof *s->buf);
    s->row = pn_alloc((size_t)vocab * sizeof *s->row);
    idset *sets[2] = { &s->ctx, &s->ans };
    for (int i = 0; i < 2; i++) {
        sets[i]->in = pn_alloc(vocab);
        sets[i]->ids = pn_alloc((size_t)vocab * sizeof(int32_t));
    }
    return s;
}

void pn_sampler_free(pn_sampler *s) {
    if (!s) return;
    free(s->buf); free(s->row);
    free(s->ctx.in); free(s->ctx.ids); free(s->ans.in); free(s->ans.ids);
    free(s);
}

void pn_sampler_hold_repeat(pn_sampler *s, int hold) { s->hold_repeat = hold; }

float pn_sampler_tail_temp(const pn_sampler *s, float *repeat, float *presence) {
    const pn_sampler_cfg *c = &s->cfg;
    *repeat = c->repeat_penalty;
    *presence = c->presence_penalty;
    if (c->temperature <= 0.0f) return 0.0f;
    /* a top_k as wide as the vocabulary is no cap: pn_sample draws from all of it */
    if (c->top_k > 0 && (uint32_t)c->top_k < s->vocab && c->top_p >= 1.0f) return 0.0f;
    return c->temperature;
}

void pn_sampler_context(pn_sampler *s, const int32_t *toks, int n) {
    for (int i = 0; i < n; i++)
        if (toks[i] >= 0 && (uint32_t)toks[i] < s->vocab) idset_add(&s->ctx, toks[i]);
}

void pn_sampler_accept(pn_sampler *s, int32_t tok) {
    if (tok < 0 || (uint32_t)tok >= s->vocab) return;
    idset_add(&s->ctx, tok);
    idset_add(&s->ans, tok);
}

void pn_sampler_answer(pn_sampler *s) { idset_clear(&s->ans); }

void pn_sampler_reset(pn_sampler *s) {
    idset_clear(&s->ans);
    idset_clear(&s->ctx);
}

/* Ties go to the lower token id. Left equal, they would come out in whatever
 * order the C library's qsort leaves equals, and the token a draw lands on
 * would depend on it. */
static int cmp_desc(const void *a, const void *b) {
    const cand *x = a, *y = b;
    if (x->p != y->p) return x->p < y->p ? 1 : (x->p > y->p ? -1 : 0);
    return (x->i > y->i) - (x->i < y->i);
}

static void sift(cand *buf, uint32_t k, uint32_t root) {
    for (;;) {
        uint32_t l = 2 * root + 1, r = l + 1, m = root;
        if (l < k && buf[l].p < buf[m].p) m = l;
        if (r < k && buf[r].p < buf[m].p) m = r;
        if (m == root) break;
        cand t = buf[m]; buf[m] = buf[root]; buf[root] = t;
        root = m;
    }
}

/* Keep the K largest of n candidates using a size-K min-heap. Sorting a
 * hundred thousand entries on every token costs more than the forward pass
 * does at these speeds, and nucleus sampling only ever looks at the head of
 * the distribution: O(n log K) instead of O(n log n). */
static void select_topk(cand *buf, uint32_t n, uint32_t k) {
    if (k >= n) return;
    for (int32_t i = (int32_t)k / 2 - 1; i >= 0; i--) sift(buf, k, (uint32_t)i);
    for (uint32_t i = k; i < n; i++) {
        if (buf[i].p <= buf[0].p) continue;
        buf[0] = buf[i];
        sift(buf, k, 0);
    }
}

/* The temperature-scaled softmax over the whole vocabulary, on the backend's
 * row softmax. This is the exponential a token takes for every entry of the
 * vocabulary, so it wants the vector one, and no C library computes that.
 * On avx2 every lane is the backend's own, and on neon-dp every lane but the
 * last few, which are core/libm.h's. So the .exe and Linux draw alike on
 * both, and on neon-dp a Mac does too.
 * core/libm.h's scalar exp would agree too, but is slower than glibc's expf
 * on a Pi's cores, where this is faster than either (README, the Windows
 * build). The kernel's exp pins anything under e^-87 rather than give 0, so
 * a token masked to -inf (JSON mode, a tool call's grammar) is put back to
 * 0: it must never be a candidate. */
static void fill_probs(pn_sampler *s, const float *logits) {
    const uint32_t V = s->vocab;
    const float inv_t = 1.0f / s->cfg.temperature;
    float mx = logits[0];
    for (uint32_t i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    for (uint32_t i = 0; i < V; i++) s->row[i] = (logits[i] - mx) * inv_t;
    pn_k_softmax_row(s->row, V, 0.0f);
    for (uint32_t i = 0; i < V; i++) {
        s->buf[i].p = logits[i] == -INFINITY ? 0.0f : s->row[i];
        s->buf[i].i = (int32_t)i;
    }
}

/* What a draw is taken from, left in s->buf[0..n) with n returned: the
 * penalties, then the temperature and the cuts, in the order transformers'
 * generate() applies them, and tests/samplecheck.c holds it to a table of
 * what transformers does. Greedy leaves the one best token. */
static uint32_t shape(pn_sampler *s, float *logits) {
    const uint32_t V = s->vocab;

    /* The repetition penalty moves a logit once for every distinct id the
     * context holds - the prompt, a chat's earlier turns and the answer so
     * far - however often the id is there. That is how transformers and vLLM
     * apply it, so it is what every card's value was chosen under (llama.cpp
     * does the same over its last 64 tokens, the prompt among them), and it
     * is the one division core/head.c's shortlist bound allows for. Applied
     * once per occurrence instead, an id written six times is divided by
     * 1.1^6 = 1.77, and an answer cannot repeat the numbers its reasoning has
     * just worked out. Four short math prompts x two seeds at a card's 1.1,
     * counting final answers that were right with no stray close, per
     * occurrence against once per id, both over the last 256 generated
     * tokens (the window before 2026-10-28): LFM3-1.7B 1/8 against 7/8 with
     * --think and 4/8 against 8/8 without, LFM2.5-2.6B 2/8 against 7/8;
     * LFM3's four open prompts looped in neither (README, "The penalty counts
     * an id once"). Each logit moves by one division or one multiplication,
     * so the .exe and Linux draw alike. */
    if (s->cfg.repeat_penalty != 1.0f && !s->hold_repeat)
        for (uint32_t i = 0; i < s->ctx.n; i++) {
            int32_t t = s->ctx.ids[i];
            /* push toward zero regardless of the logit's sign, the llama.cpp
             * convention - dividing a negative logit would raise it */
            logits[t] = logits[t] > 0 ? logits[t] / s->cfg.repeat_penalty
                                      : logits[t] * s->cfg.repeat_penalty;
        }

    /* vLLM's semantics, and what the Qwen and Granite cards ask for: a flat
     * subtraction from every token the answer holds, applied to the logit
     * before the temperature. The prompt does not count, as in vLLM. */
    if (s->cfg.presence_penalty != 0.0f)
        for (uint32_t i = 0; i < s->ans.n; i++)
            logits[s->ans.ids[i]] -= s->cfg.presence_penalty;

    if (s->cfg.temperature <= 0.0f) {            /* greedy */
        int32_t best = 0;
        float bv = logits[0];
        for (uint32_t i = 1; i < V; i++)
            if (logits[i] > bv) { bv = logits[i]; best = (int32_t)i; }
        s->buf[0].p = 1.0f;
        s->buf[0].i = best;
        return 1;
    }

    fill_probs(s, logits);

    /* A top_k is a cap: nothing past the k most likely is ever drawn. With
     * none, the 1024 most likely are only where the search starts, enough
     * for nucleus sampling at any sane top_p, and it widens below when they
     * are not. */
    const int capped = s->cfg.top_k > 0 && (uint32_t)s->cfg.top_k < V;
    uint32_t k = capped ? (uint32_t)s->cfg.top_k : 1024;
    if (k > V) k = V;
    select_topk(s->buf, V, k);
    qsort(s->buf, k, sizeof *s->buf, cmp_desc);
    uint32_t n = k;

    if (s->cfg.top_p < 1.0f) {
        /* top_p is a share of what top_k left, the distribution renormalised
         * over those k as transformers, vLLM and llama.cpp all have it before
         * they cut. Taken as a share of the whole vocabulary instead, a
         * nucleus the k could not hold sent the search past them: Qwen3.5-0.8B
         * reasoning at its card's top_k 20 and top_p 0.95 drew from past the
         * 20 about 4.2% of the time (README, "top_p is a share of the top k"). */
        float want = s->cfg.top_p;
        if (capped) {
            float mass = 0;
            for (uint32_t i = 0; i < n; i++) mass += s->buf[i].p;
            want *= mass;
        }
        float acc = 0;
        uint32_t i = 0;
        for (; i < n; i++) { acc += s->buf[i].p; if (acc >= want) { i++; break; } }
        if (!capped && i == n && acc < want && n < V) {
            /* the 1024 did not hold top_p of the mass (a very flat
             * distribution): fall back to an exact full sort */
            fill_probs(s, logits);
            qsort(s->buf, V, sizeof *s->buf, cmp_desc);
            acc = 0;
            for (i = 0; i < V; i++) { acc += s->buf[i].p; if (acc >= want) { i++; break; } }
        }
        n = i;
    } else if (!capped && n < V
               && !(s->cfg.min_p > 0.0f && s->buf[n - 1].p < s->cfg.min_p * s->buf[0].p)) {
        /* No top_k and no top_p, and no min_p that ends inside the 1024:
         * every id down to min_p is a candidate, as transformers draws. They
         * stay in id order, because a draw needs no order and sorting the
         * vocabulary is the O(V log V) this file avoids. */
        float thr = s->cfg.min_p * s->buf[0].p;
        fill_probs(s, logits);
        n = 0;
        for (uint32_t i = 0; i < V; i++)
            if (s->buf[i].p > 0.0f && s->buf[i].p >= thr) s->buf[n++] = s->buf[i];
        return n;
    }

    /* min_p is a floor relative to the best candidate rather than a share of
     * the mass: on a confident distribution it keeps one or two tokens where
     * top_p would still admit a long tail, and on a flat one it keeps many.
     * It comes after top_p, as in transformers; a floor relative to the best
     * is the same before or after a renormalisation, so only top_p's share
     * depends on the order, and vLLM, which applies min_p first, can cut a
     * nucleus shorter when both are set. */
    if (s->cfg.min_p > 0.0f && n > 1) {
        float thr = s->cfg.min_p * s->buf[0].p;
        uint32_t i = 1;
        while (i < n && s->buf[i].p >= thr) i++;
        n = i;
    }
    return n;
}

int32_t pn_sample(pn_sampler *s, float *logits) {
    uint32_t n = shape(s, logits);
    /* greedy takes no number from the generator, so what a seeded run draws
     * later does not depend on how many greedy steps came before */
    if (s->cfg.temperature <= 0.0f) return s->buf[0].i;

    float tot = 0;
    for (uint32_t i = 0; i < n; i++) tot += s->buf[i].p;
    float r = randf(&s->rng) * tot, acc = 0;
    for (uint32_t i = 0; i < n; i++) {
        acc += s->buf[i].p;
        if (r <= acc) return s->buf[i].i;
    }
    return s->buf[n ? n - 1 : 0].i;
}

uint32_t pn_sampler_dist(pn_sampler *s, float *logits, int32_t *id, float *p, uint32_t cap) {
    uint32_t n = shape(s, logits);
    float tot = 0;
    for (uint32_t i = 0; i < n; i++) tot += s->buf[i].p;
    for (uint32_t i = 0; i < n && i < cap; i++) {
        id[i] = s->buf[i].i;
        p[i] = s->buf[i].p / tot;
    }
    return n;
}

/* The top k with their log-probabilities, shared by `logits`, `--show-top` and
 * the server's logprobs field. The normaliser is accumulated in double: a
 * hundred thousand exponentials summed in float loses about three digits, and
 * these numbers exist to be compared against a reference. */
float pn_topk_logprobs(const float *logits, uint32_t vocab, int k, int32_t *idx, float *logp) {
    float mx = logits[0];
    for (uint32_t v = 1; v < vocab; v++) if (logits[v] > mx) mx = logits[v];
    double sum = 0;
    for (uint32_t v = 0; v < vocab; v++) sum += pn_exp((double)(logits[v] - mx));
    float lse = mx + (float)pn_log(sum);

    if (k > (int)vocab) k = (int)vocab;
    for (int i = 0; i < k; i++) idx[i] = -1;
    for (uint32_t v = 0; v < vocab; v++) {
        for (int i = 0; i < k; i++) {
            if (idx[i] < 0 || logits[v] > logits[idx[i]]) {
                for (int j = k - 1; j > i; j--) idx[j] = idx[j - 1];
                idx[i] = (int32_t)v;
                break;
            }
        }
    }
    for (int i = 0; i < k; i++) logp[i] = idx[i] >= 0 ? logits[idx[i]] - lse : 0.0f;
    return lse;
}
