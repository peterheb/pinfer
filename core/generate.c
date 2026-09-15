/* One generation step, so there is one copy of it.
 *
 * The chat loop and the server both want the same thing - sample from the last
 * distribution, feed the token back, decide whether that was the end - and
 * differ only in what they do with the bytes. Everything they differ about
 * stays with them: the terminal's word wrap, the server's stop strings, its
 * logprobs objects and its UTF-8 boundary. What is here is the part that has
 * to be identical, because a chat that ends a turn differently from the way
 * the server ends a completion is a bug nobody finds.
 *
 * A step reports how many tokens it produced rather than returning one, which
 * today is always 0 or 1. Speculative decoding drafts a run of tokens, runs
 * them through one forward pass and keeps the prefix that verifies; it returns
 * that run from this same call, and neither caller has to learn about it.
 */
#include "pinfer.h"

#include <stdlib.h>
#include <string.h>

static int is_eos(const pn_model *m, int32_t tok) {
    for (uint32_t i = 0; i < m->n_eos; i++) if (m->eos[i] == tok) return 1;
    return 0;
}

pn_gen *pn_gen_new(pn_ctx *c, pn_sampler *s, int max_tokens, int keep_logits) {
    pn_gen *g = pn_alloc(sizeof *g);
    g->ctx = c;
    g->samp = s;
    g->max_tokens = max_tokens;
    if (keep_logits) {
        /* one vector per token a step can return; a vocabulary is up to a
         * megabyte, so this is asked for rather than assumed */
        g->keep_cap = 1;
        g->keep = pn_alloc((size_t)g->keep_cap * c->m->vocab * sizeof(float));
    }
    return g;
}

void pn_gen_free(pn_gen *g) {
    if (!g) return;
    free(g->keep);
    free(g);
}

int pn_gen_prompt(pn_gen *g, const int32_t *toks, int n) {
    double t0 = pn_time_ms();
    g->logits = pn_forward(g->ctx, toks, (uint32_t)n, NULL);
    g->ms_prefill += pn_time_ms() - t0;
    g->n_prompt += n;
    return n;
}

void pn_gen_prefilled(pn_gen *g, float *logits, int n_prompt) {
    g->logits = logits;
    g->n_prompt += n_prompt;
}

const float *pn_gen_logits(const pn_gen *g, int i) {
    if (!g->keep || i < 0 || i >= g->n_keep) return NULL;
    return g->keep + (size_t)i * g->ctx->m->vocab;
}

int pn_gen_step(pn_gen *g, int32_t *out, int max_out) {
    pn_ctx *c = g->ctx;
    g->n_keep = 0;
    if (g->finish != PN_FINISH_NONE || max_out < 1) return 0;
    if (!g->logits) pn_die("pn_gen_step before the prompt");
    if (g->max_tokens >= 0 && g->n_tokens >= g->max_tokens) {
        g->finish = PN_FINISH_LENGTH;
        return 0;
    }
    /* one position for the token about to be generated, and one for feeding it
     * back, which is what makes the answer usable as the next turn's prefix */
    if (c->pos + 1 >= c->max_ctx) {
        g->finish = PN_FINISH_CTX;
        return 0;
    }

    double t0 = pn_time_ms();
    if (g->keep) {
        memcpy(g->keep, g->logits, (size_t)c->m->vocab * sizeof(float));
        g->n_keep = 1;          /* set before sampling: pn_sample works in place */
    }
    int32_t tok = pn_sample(g->samp, g->logits);
    pn_sampler_accept(g->samp, tok);
    g->last_tok = tok;
    /* The stop token goes through the forward pass before anyone is told the
     * generation is over, so the cache really does hold the whole transcript
     * and the next turn of a chat prefills only its own text. */
    g->logits = pn_forward(c, &tok, 1, NULL);
    g->ms_decode += pn_time_ms() - t0;

    if (is_eos(c->m, tok)) { g->finish = PN_FINISH_STOP; return 0; }
    g->n_tokens++;
    out[0] = tok;
    return 1;
}
