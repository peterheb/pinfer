/* Turning a logit vector into a token, and into something a person can read.
 *
 * The distribution is wide - a hundred thousand entries is normal now - and
 * decode is fast enough that anything O(V log V) per token shows up next to
 * the forward pass. Everything below is arranged around not touching the tail
 * of the vocabulary more often than it has to.
 */
#include "pinfer.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { float p; int32_t i; } cand;

struct pn_sampler {
    pn_sampler_cfg cfg;
    uint32_t vocab;
    uint64_t rng;
    int32_t *hist;
    int      hist_n, hist_cap, hist_pos;
    cand    *buf;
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
    return s;
}

void pn_sampler_free(pn_sampler *s) {
    if (!s) return;
    free(s->hist); free(s->buf); free(s);
}

void pn_sampler_accept(pn_sampler *s, int32_t tok) {
    if (s->cfg.repeat_last_n <= 0) return;
    s->hist[s->hist_pos] = tok;
    s->hist_pos = (s->hist_pos + 1) % s->hist_cap;
    if (s->hist_n < s->hist_cap) s->hist_n++;
}

static int cmp_desc(const void *a, const void *b) {
    float x = ((const cand *)a)->p, y = ((const cand *)b)->p;
    return x < y ? 1 : (x > y ? -1 : 0);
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

/* the temperature-scaled softmax over the whole vocabulary */
static void fill_probs(pn_sampler *s, const float *logits) {
    const uint32_t V = s->vocab;
    const float inv_t = 1.0f / s->cfg.temperature;
    float mx = logits[0];
    for (uint32_t i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    float sum = 0;
    for (uint32_t i = 0; i < V; i++) {
        float p = expf((logits[i] - mx) * inv_t);
        s->buf[i].p = p;
        s->buf[i].i = (int32_t)i;
        sum += p;
    }
    const float inv = 1.0f / sum;
    for (uint32_t i = 0; i < V; i++) s->buf[i].p *= inv;
}

int32_t pn_sample(pn_sampler *s, float *logits) {
    const uint32_t V = s->vocab;

    if (s->cfg.repeat_penalty != 1.0f && s->hist_n > 0) {
        for (int i = 0; i < s->hist_n; i++) {
            int32_t t = s->hist[i];
            if (t < 0 || (uint32_t)t >= V) continue;
            /* push toward zero regardless of the logit's sign, the llama.cpp
             * convention - dividing a negative logit would raise it */
            logits[t] = logits[t] > 0 ? logits[t] / s->cfg.repeat_penalty
                                      : logits[t] * s->cfg.repeat_penalty;
        }
    }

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
    for (uint32_t v = 0; v < vocab; v++) sum += exp((double)(logits[v] - mx));
    float lse = mx + (float)log(sum);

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
