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

/* ------------------------------------------------------------ reasoning -- */
/*
 * Telling the model's reasoning from its answer, and cutting the reasoning
 * short when it goes on too long.
 *
 * The block is watched on the token stream rather than on the decoded text,
 * because that is where it is unambiguous: in every template here the markers
 * are one token each - qwen3.5 248068/248069, minicpm5 8/9, smollm3
 * 128002/128003, lfm2.5 124901/124902, granite 4.2 100274/100275, spark 3/4
 * (`pinfer tokenize --raw`) - so a match is an id comparison and nothing can
 * split one across two tokens. A marker that needed several tokens would be
 * matched as a run, with only its last token flagged; none does.
 *
 * Closing the block for the model is a forward pass over the closing text, not
 * a note to the caller. The tokens go into the cache, count as generated and
 * come back out of pn_gen_step, so what the next turn prefills is what the
 * model was actually shown.
 */
#define MARK_MAX 8

typedef struct pn_think {
    int32_t open[MARK_MAX], close[MARK_MAX];
    int     n_open, n_close;
    int     budget;
    int     in_block, n_block;
    int32_t recent[MARK_MAX];
    int     n_recent;
    int32_t *force;            /* the closing text, and what each token is */
    int8_t  *force_kind;
    int      n_force;
    int32_t *pend;             /* produced, not yet handed back */
    int8_t  *pend_kind;
    int      n_pend, i_pend;
    int8_t   kind[PN_CHUNK];   /* what the last step returned */
} pn_think;

/* The last `n` ids, compared against a marker. */
static int suffix_is(const pn_think *t, const int32_t *mark, int n) {
    if (n <= 0 || n > t->n_recent) return 0;
    for (int i = 0; i < n; i++)
        if (t->recent[t->n_recent - n + i] != mark[i]) return 0;
    return 1;
}

static int classify(pn_think *t, int32_t tok) {
    if (t->n_recent == MARK_MAX) memmove(t->recent, t->recent + 1,
                                         sizeof t->recent - sizeof t->recent[0]);
    else t->n_recent++;
    t->recent[t->n_recent - 1] = tok;

    if (!t->in_block) {
        if (suffix_is(t, t->open, t->n_open)) {
            t->in_block = 1; t->n_block = 0; t->n_recent = 0;
            return PN_TOK_MARK;
        }
        return PN_TOK_ANSWER;
    }
    if (suffix_is(t, t->close, t->n_close)) {
        t->in_block = 0; t->n_recent = 0;
        return PN_TOK_MARK;
    }
    t->n_block++;
    return PN_TOK_THINK;
}

/* Tokenise one piece of the closing text and append it with its kind. */
static void force_append(pn_think *t, pn_tokenizer *tk, const char *text, int kind) {
    if (!text || !*text) return;
    int32_t buf[256];
    int n = pn_tok_encode(tk, text, -1, buf, (int)(sizeof buf / sizeof buf[0]));
    if (n > (int)(sizeof buf / sizeof buf[0])) n = (int)(sizeof buf / sizeof buf[0]);
    t->force = realloc(t->force, (size_t)(t->n_force + n) * sizeof *t->force);
    t->force_kind = realloc(t->force_kind, (size_t)(t->n_force + n) * sizeof *t->force_kind);
    for (int i = 0; i < n; i++) {
        t->force[t->n_force + i] = buf[i];
        t->force_kind[t->n_force + i] = (int8_t)kind;
    }
    t->n_force += n;
}

static void think_free(pn_think *t) {
    if (!t) return;
    free(t->force); free(t->force_kind);
    free(t->pend); free(t->pend_kind);
    free(t);
}

void pn_gen_set_think(pn_gen *g, const pn_think_spec *sp, int budget) {
    if (!sp || !sp->close) return;
    pn_tokenizer *tk = g->ctx->m->tok;
    pn_think *t = pn_alloc(sizeof *t);
    if (sp->open) t->n_open = pn_tok_encode(tk, sp->open, -1, t->open, MARK_MAX);
    t->n_close = pn_tok_encode(tk, sp->close, -1, t->close, MARK_MAX);
    if (t->n_open > MARK_MAX) t->n_open = MARK_MAX;
    if (t->n_close > MARK_MAX) t->n_close = MARK_MAX;
    t->in_block = sp->prompt_opens;
    t->budget = budget;
    if (budget > 0) {
        force_append(t, tk, sp->force_pre, PN_TOK_THINK);
        force_append(t, tk, sp->close, PN_TOK_MARK);
        force_append(t, tk, sp->force_post, PN_TOK_ANSWER);
        t->pend = pn_alloc((size_t)t->n_force * sizeof *t->pend);
        t->pend_kind = pn_alloc((size_t)t->n_force * sizeof *t->pend_kind);
    }
    think_free(g->th);
    g->th = t;
}

void pn_gen_set_json(pn_gen *g, pn_json_mode *jm) {
    g->jm = jm;
    if (jm) pn_json_mode_reset(jm);
}

int pn_gen_kind(const pn_gen *g, int i) {
    if (!g->th || i < 0 || i >= PN_CHUNK) return PN_TOK_ANSWER;
    return g->th->kind[i];
}

/* Hand back what the forced close produced, a step's worth at a time. */
static int emit_pending(pn_gen *g, int32_t *out, int max_out) {
    pn_think *t = g->th;
    int n = t->n_pend - t->i_pend;
    if (n > max_out) n = max_out;
    for (int i = 0; i < n; i++) {
        out[i] = t->pend[t->i_pend + i];
        t->kind[i] = t->pend_kind[t->i_pend + i];
    }
    t->i_pend += n;
    if (t->i_pend == t->n_pend) t->n_pend = t->i_pend = 0;
    return n;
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
    think_free(g->th);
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
    pn_think *t = g->th;
    g->n_keep = 0;
    if (max_out > PN_CHUNK) max_out = PN_CHUNK;       /* one kind per token */
    if (g->finish != PN_FINISH_NONE || max_out < 1) return 0;
    if (t && t->n_pend) return emit_pending(g, out, max_out);
    if (!g->logits) pn_die("pn_gen_step before the prompt");
    if (g->max_tokens >= 0 && g->n_tokens >= g->max_tokens) {
        g->finish = PN_FINISH_LENGTH;
        return 0;
    }
    /* The budget ran out: close the block for the model and let it answer.
     * The closing text is fed as if it had written it, which is the only way
     * the answer that follows is conditioned on a block that is actually
     * closed. */
    if (t && t->budget > 0 && t->in_block && t->n_block >= t->budget) {
        if (c->pos + (uint32_t)t->n_force + 1 >= c->max_ctx) {
            g->finish = PN_FINISH_CTX;
            return 0;
        }
        double tf = pn_time_ms();
        for (int i = 0; i < t->n_force; i++) pn_sampler_accept(g->samp, t->force[i]);
        g->logits = pn_forward(c, t->force, (uint32_t)t->n_force, NULL);
        g->ms_decode += pn_time_ms() - tf;
        t->in_block = 0; t->n_block = 0; t->n_recent = 0;
        g->n_tokens += t->n_force;
        memcpy(t->pend, t->force, (size_t)t->n_force * sizeof *t->pend);
        memcpy(t->pend_kind, t->force_kind, (size_t)t->n_force * sizeof *t->pend_kind);
        t->n_pend = t->n_force; t->i_pend = 0;
        return emit_pending(g, out, max_out);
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
    /* The JSON constraint, after the copy above: what pn_gen_logits hands back
     * is the model's own distribution, because -INFINITY is not a number any
     * logprobs field can carry, and before pn_sample, because the cutoffs and
     * the greedy branch all have to see the mask. Reasoning is exempt while
     * the block is open - the model thinks in prose and answers in JSON. */
    int masked = g->jm && !(t && t->in_block);
    if (masked) pn_json_mode_mask(g->jm, g->logits);
    int32_t tok = pn_sample(g->samp, g->logits);
    if (masked) pn_json_mode_accept(g->jm, tok);
    pn_sampler_accept(g->samp, tok);
    g->last_tok = tok;
    /* The stop token goes through the forward pass before anyone is told the
     * generation is over, so the cache really does hold the whole transcript
     * and the next turn of a chat prefills only its own text. */
    g->logits = pn_forward(c, &tok, 1, NULL);
    g->ms_decode += pn_time_ms() - t0;

    if (is_eos(c->m, tok)) { g->finish = PN_FINISH_STOP; return 0; }
    g->n_tokens++;
    if (t) t->kind[0] = (int8_t)classify(t, tok);
    out[0] = tok;
    return 1;
}
