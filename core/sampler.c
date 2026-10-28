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

struct pn_sampler {
    pn_sampler_cfg cfg;
    int      hold_repeat;      /* reasoning block: history fills, no penalty */
    uint32_t vocab;
    uint64_t rng;
    int32_t *hist;
    int      hist_n, hist_cap, hist_pos;
    cand    *buf;
    float   *row;              /* fill_probs' softmax, the vocabulary long */

    /* The presence penalty is over the whole generation, so it is a count per
     * vocabulary id rather than a window. `seen_list` is the ids whose count
     * is non-zero, in the order they first appeared, so applying the penalty
     * costs one pass over the tokens actually used and not over the vocabulary.
     * Saturating, because uint16 runs out after 65535 copies of one token and
     * a penalty does not care which side of that it is on. */
    uint16_t *seen;
    int32_t  *seen_list;
    int       seen_n;

    /* Undoing up to PN_CHUNK accepts. The counts come back by decrementing the
     * tokens accepted since the mark; the list by truncation, because an id
     * whose count was already non-zero at the mark cannot reach zero again
     * before it, so everything that has to go is its tail. The repetition ring
     * needs its clobbered slots kept: an accept overwrites one and the value
     * that was there is not recoverable from anything else. */
    int32_t undo[PN_CHUNK];
    int     undo_n, undo_over, marked;
    int32_t save[PN_CHUNK];
    int     save_n, mark_pos, mark_n, mark_seen_n;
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
    s->hist_cap = cfg->repeat_last_n > 0 ? cfg->repeat_last_n : 1;
    s->hist = pn_alloc((size_t)s->hist_cap * sizeof(int32_t));
    s->buf = pn_alloc((size_t)vocab * sizeof *s->buf);
    s->row = pn_alloc((size_t)vocab * sizeof *s->row);
    s->seen = pn_alloc((size_t)vocab * sizeof(uint16_t));
    s->seen_list = pn_alloc((size_t)vocab * sizeof(int32_t));
    return s;
}

void pn_sampler_free(pn_sampler *s) {
    if (!s) return;
    free(s->hist); free(s->buf); free(s->row); free(s->seen); free(s->seen_list); free(s);
}

void pn_sampler_hold_repeat(pn_sampler *s, int hold) { s->hold_repeat = hold; }

float pn_sampler_tail_temp(const pn_sampler *s, float *repeat, float *presence) {
    const pn_sampler_cfg *c = &s->cfg;
    *repeat = c->repeat_penalty;
    *presence = c->presence_penalty;
    if (c->temperature <= 0.0f) return 0.0f;
    if (c->top_k > 0 && c->top_p >= 1.0f) return 0.0f;
    return c->temperature;
}

void pn_sampler_accept(pn_sampler *s, int32_t tok) {
    if (tok >= 0 && (uint32_t)tok < s->vocab) {
        if (s->seen[tok] == 0) s->seen_list[s->seen_n++] = tok;
        if (s->seen[tok] < 0xFFFF) s->seen[tok]++;
    }
    if (s->undo_n < PN_CHUNK) s->undo[s->undo_n++] = tok;
    else s->undo_over = 1;

    if (s->cfg.repeat_last_n <= 0) return;
    s->hist[s->hist_pos] = tok;
    s->hist_pos = (s->hist_pos + 1) % s->hist_cap;
    if (s->hist_n < s->hist_cap) s->hist_n++;
}

void pn_sampler_mark(pn_sampler *s) {
    s->mark_pos = s->hist_pos;
    s->mark_n = s->hist_n;
    s->mark_seen_n = s->seen_n;
    s->undo_n = s->undo_over = 0;
    s->marked = 1;
    /* the ring slots the next PN_CHUNK accepts would write over */
    s->save_n = s->hist_cap < PN_CHUNK ? s->hist_cap : PN_CHUNK;
    for (int i = 0; i < s->save_n; i++)
        s->save[i] = s->hist[(s->hist_pos + i) % s->hist_cap];
}

void pn_sampler_rewind(pn_sampler *s) {
    if (!s->marked) pn_die("sampler rewind without a mark");
    if (s->undo_over) pn_die("sampler rewind of more than %d accepts", PN_CHUNK);
    for (int i = 0; i < s->undo_n; i++) {
        int32_t t = s->undo[i];
        if (t >= 0 && (uint32_t)t < s->vocab && s->seen[t] && s->seen[t] != 0xFFFF)
            s->seen[t]--;
    }
    s->seen_n = s->mark_seen_n;
    for (int i = 0; i < s->save_n; i++)
        s->hist[(s->mark_pos + i) % s->hist_cap] = s->save[i];
    s->hist_pos = s->mark_pos;
    s->hist_n = s->mark_n;
    s->undo_n = 0;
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

int32_t pn_sample(pn_sampler *s, float *logits) {
    const uint32_t V = s->vocab;

    /* The repetition penalty moves a logit once for each distinct id in the
     * window, however often the id is there: transformers, vLLM and
     * llama.cpp all apply it that way, so every card's value was chosen
     * under it, and it is the one division core/head.c's shortlist bound
     * allows for. Applied once per occurrence instead, an id written six
     * times is divided by 1.1^6 = 1.77, and an answer cannot repeat the
     * numbers its reasoning has just worked out. Four short math prompts x
     * two seeds at a card's 1.1, counting final answers that were right
     * with no stray close, per occurrence against once per id: LFM3-1.7B
     * 1/8 against 7/8 with --think and 4/8 against 8/8 without, LFM2.5-2.6B
     * 2/8 against 7/8; LFM3's four open prompts looped in neither (README,
     * "Reasoning and the repetition penalty"). Each logit is still moved by
     * one division or one multiplication, in the ring's order, so the .exe
     * and Linux draw alike. Finding the first copy is a scan of the window
     * before it, 256 x 255 / 2 comparisons a draw at most, against the
     * vocabulary-long passes below. */
    if (s->cfg.repeat_penalty != 1.0f && !s->hold_repeat && s->hist_n > 0) {
        for (int i = 0; i < s->hist_n; i++) {
            int32_t t = s->hist[i];
            if (t < 0 || (uint32_t)t >= V) continue;
            int again = 0;          /* the window's first copy of an id pays */
            for (int j = 0; j < i && !again; j++) again = s->hist[j] == t;
            if (again) continue;
            /* push toward zero regardless of the logit's sign, the llama.cpp
             * convention - dividing a negative logit would raise it */
            logits[t] = logits[t] > 0 ? logits[t] / s->cfg.repeat_penalty
                                      : logits[t] * s->cfg.repeat_penalty;
        }
    }

    /* vLLM's semantics, and what the Qwen and Granite cards ask for: a flat
     * subtraction from every token that has appeared at all, applied to the
     * logit before the temperature. Independent of the repetition penalty
     * above, which is a ratio over a window. */
    if (s->cfg.presence_penalty != 0.0f)
        for (int i = 0; i < s->seen_n; i++)
            logits[s->seen_list[i]] -= s->cfg.presence_penalty;

    if (s->cfg.temperature <= 0.0f) {            /* greedy */
        int32_t best = 0;
        float bv = logits[0];
        for (uint32_t i = 1; i < V; i++)
            if (logits[i] > bv) { bv = logits[i]; best = (int32_t)i; }
        return best;
    }

    fill_probs(s, logits);

    /* Narrow to a working set before sorting: 1024 entries cover nucleus
     * sampling at any sane top_p. */
    uint32_t k = (s->cfg.top_k > 0 && (uint32_t)s->cfg.top_k < V)
                     ? (uint32_t)s->cfg.top_k : 1024;
    if (k > V) k = V;
    select_topk(s->buf, V, k);
    qsort(s->buf, k, sizeof *s->buf, cmp_desc);
    uint32_t n = k;

    if (s->cfg.top_p < 1.0f) {
        float acc = 0;
        uint32_t i = 0;
        for (; i < n; i++) { acc += s->buf[i].p; if (acc >= s->cfg.top_p) { i++; break; } }
        if (i == n && acc < s->cfg.top_p && n < V) {
            /* the head did not hold top_p of the mass (a very flat
             * distribution): fall back to an exact full sort */
            fill_probs(s, logits);
            qsort(s->buf, V, sizeof *s->buf, cmp_desc);
            acc = 0;
            for (i = 0; i < V; i++) { acc += s->buf[i].p; if (acc >= s->cfg.top_p) { i++; break; } }
        }
        n = i;
    }

    /* min_p is a floor relative to the best candidate rather than a share of
     * the mass: on a confident distribution it keeps one or two tokens where
     * top_p would still admit a long tail, and on a flat one it keeps many.
     * Both cutoffs are prefixes of the same sorted list, so the order the two
     * are applied in does not matter. */
    if (s->cfg.min_p > 0.0f && n > 1) {
        float thr = s->cfg.min_p * s->buf[0].p;
        uint32_t i = 1;
        while (i < n && s->buf[i].p >= thr) i++;
        n = i;
    }

    float tot = 0;
    for (uint32_t i = 0; i < n; i++) tot += s->buf[i].p;
    float r = randf(&s->rng) * tot, acc = 0;
    for (uint32_t i = 0; i < n; i++) {
        acc += s->buf[i].p;
        if (r <= acc) return s->buf[i].i;
    }
    return s->buf[n ? n - 1 : 0].i;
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
