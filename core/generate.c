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
 * A step reports how many tokens it produced rather than returning one.
 * Without drafting that is 0 or 1. With it a step drafts a run of tokens from
 * what the context already says, runs them through one forward pass and keeps
 * the prefix that verifies; it returns that run from this same call, and
 * neither caller has to learn about it.
 */
#include "pinfer.h"
#include "kernels.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int is_eos(const pn_model *m, int32_t tok) {
    for (uint32_t i = 0; i < m->n_eos; i++) if (m->eos[i] == tok) return 1;
    return 0;
}

/* Every forward whose logits the generation only draws a token from. That is
 * what lets the head answer in two stages (core/head.c): the token drawn
 * comes from exact logits and the tail of the vocabulary carries estimates.
 * Three callers read more than a draw and keep the exact head: one that
 * asked for the distributions (`keep`: log-probabilities, --show-top), one
 * that reads g->logits itself (`exact`), and JSON mode, whose mask can leave
 * only tokens the shortlist never held - and a tool call's mask once it is
 * armed, for the same reason.
 *
 * Why only here. A perplexity run through the two stages does not pass the
 * paired-nll test this tree holds arithmetic changes to (|t| < 2): over
 * eleven files four fail it. LFM2.5-350M fails by +0.008 nats, all from 90 of
 * 6144 targets the model gave e^-19, which were scored at their estimate.
 * Three more fail at t -22 to -32 on a constant -2e-5 to -4e-5 nats, because
 * the estimated tail weighs a little less than the true one. nll reads the
 * tail, and the two stages do not hand the tail on exactly. So the test is
 * read as satisfied by two things together. First, the token drawn is the
 * exact head's: greedy and seeded answers byte-identical, 260/260 and
 * 220/220 on a Pi 5, 60/60 and 60/60 on a Pi 4B. Second, everything that
 * reports the tail - `ppl`, `logits`, logprobs, `full_logits` - keeps the
 * exact head, and so its numbers do not move. That reading was a decision
 * taken on 2026-10-02, recorded with the measurements in
 * backend/neon-dp/CLIMB.md. A caller added here must only ever draw. */
static int tools_armed(const pn_gen *g) { return g->tm && pn_tool_mode_armed(g->tm); }

static void gen_head_on(pn_gen *g) {
    pn_ctx *c = g->ctx;
    c->shortlist = !g->keep && !g->exact && !g->jm && !tools_armed(g);
    c->shortlist_temp = pn_sampler_tail_temp(g->samp, &c->shortlist_repeat,
                                             &c->shortlist_presence);
}

static float *gen_forward(pn_gen *g, const int32_t *toks, uint32_t n) {
    gen_head_on(g);
    float *logits = pn_forward(g->ctx, toks, n, NULL);
    g->ctx->shortlist = 0;
    return logits;
}

/* ------------------------------------------------------------ reasoning -- */
/*
 * Telling the model's reasoning from its answer, and cutting the reasoning
 * short when it goes on too long.
 *
 * The block is watched on the token stream rather than on the decoded text,
 * because that is where it is unambiguous: in every template here the markers
 * are one token each - qwen3.5 248068/248069, minicpm5 8/9, smollm3
 * 128002/128003, lfm2.5 124901/124902, granite 4.2 100274/100275, spark 3/4,
 * gemma 4 100/101 (`pinfer tokenize --raw`) - so a match is an id comparison
 * and nothing can split one across two tokens. A marker that needed several
 * tokens would be matched as a run, with only its last token flagged; none
 * does. Gemma 4 writes a word after its open marker, "thought\n", before the
 * reasoning starts; those tokens are flagged as scaffolding while they match
 * (the spec's open_tail), and anything else ends the tail.
 *
 * Closing the block for the model is a forward pass over the closing text, not
 * a note to the caller. The tokens go into the cache, count as generated and
 * come back out of pn_gen_step, so what the next turn prefills is what the
 * model was actually shown.
 */
#define MARK_MAX 8

typedef struct pn_think {
    int32_t open[MARK_MAX], close[MARK_MAX], close_alt[MARK_MAX], tail[MARK_MAX];
    int     n_open, n_close, n_close_alt, n_tail;
    int     i_tail;               /* how much of the tail has come since the open */
    int     budget;
    int     in_block, n_block;
    int     seen;                 /* a block has opened, by the prompt or the model */
    long    n_think;              /* reasoning tokens over the whole generation */
    int     cut;                  /* the budget closed a block the model had not */
    int32_t recent[MARK_MAX];
    int     n_recent;
    int32_t *force;            /* the closing text, and what each token is */
    int8_t  *force_kind;
    int      n_force;
    int32_t *pend;             /* produced, not yet handed back */
    int8_t  *pend_kind;
    int      n_pend, i_pend;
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
            t->in_block = 1; t->n_block = 0; t->n_recent = 0; t->i_tail = 0;
            t->seen = 1;
            return PN_TOK_MARK;
        }
        return PN_TOK_ANSWER;
    }
    /* the open marker's tail, for as long as the model writes it */
    if (t->i_tail < t->n_tail) {
        if (tok == t->tail[t->i_tail]) { t->i_tail++; t->n_recent = 0; return PN_TOK_MARK; }
        t->i_tail = t->n_tail;
    }
    if (suffix_is(t, t->close, t->n_close) || suffix_is(t, t->close_alt, t->n_close_alt)) {
        t->in_block = 0; t->n_recent = 0;
        return PN_TOK_MARK;
    }
    t->n_block++; t->n_think++;
    return PN_TOK_THINK;
}

/* Tokenize one piece of the closing text and append it with its kind. */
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
    if (sp->open_tail) t->n_tail = pn_tok_encode(tk, sp->open_tail, -1, t->tail, MARK_MAX);
    if (t->n_tail > MARK_MAX) t->n_tail = MARK_MAX;
    t->i_tail = t->n_tail;                 /* nothing owed until an open */
    t->n_close = pn_tok_encode(tk, sp->close, -1, t->close, MARK_MAX);
    if (t->n_open > MARK_MAX) t->n_open = MARK_MAX;
    if (t->n_close > MARK_MAX) t->n_close = MARK_MAX;
    if (sp->close_alt) t->n_close_alt = pn_tok_encode(tk, sp->close_alt, -1, t->close_alt, MARK_MAX);
    if (t->n_close_alt > MARK_MAX) t->n_close_alt = MARK_MAX;
    t->in_block = t->seen = sp->prompt_opens;
    t->budget = budget;
    /* built whatever the budget, because JSON mode sets one of its own
     * (think_budget below) */
    force_append(t, tk, sp->force_pre, PN_TOK_FORCE);
    force_append(t, tk, sp->close, PN_TOK_MARK);
    force_append(t, tk, sp->force_post, PN_TOK_ANSWER);
    t->pend = pn_alloc((size_t)t->n_force * sizeof *t->pend);
    t->pend_kind = pn_alloc((size_t)t->n_force * sizeof *t->pend_kind);
    think_free(g->th);
    g->th = t;
}

/* The budget in force, 0 for none. Under JSON mode with a token cap the
 * reasoning and its forced close get at most half the cap, whatever was
 * asked for, because the constraint's promise is a value that parses and a
 * block that ran to the cap leaves an empty answer. That is what llmprobe
 * 0.6.16 asks of a reasoning model at its default effort: JSON mode at
 * max_tokens 128 against a medium budget of 384 (gen.think.budget) came
 * back empty, on Qwen3.5-0.8B before Gemma 4 could reason here at all. Half
 * leaves the answer 64 tokens at 128, where the closing text is 25 tokens
 * on Qwen3.5 and 24 on Gemma 4 (`pinfer tokenize --raw`) and the person
 * llmprobe asks for came back in 25 on Gemma 4. */
static int think_budget(const pn_gen *g) {
    const pn_think *t = g->th;
    int b = t->budget;
    /* a forced tool call makes the same promise: a call that parses */
    int forced = g->jm || (g->tm && pn_tool_mode_choice(g->tm) == PN_TOOLS_REQUIRED);
    if (forced && g->max_tokens > 0) {
        int cap = g->max_tokens / 2 - t->n_force;
        if (cap < 1) cap = 1;
        if (b <= 0 || b > cap) b = cap;
    }
    return b;
}

void pn_gen_set_json(pn_gen *g, pn_json_mode *jm) {
    g->jm = jm;
    if (jm) pn_json_mode_reset(jm);
}

void pn_gen_set_tools(pn_gen *g, pn_tool_mode *tm) { g->tm = tm; }

int pn_gen_kind(const pn_gen *g, int i) {
    if (i < 0 || i >= PN_CHUNK) return PN_TOK_ANSWER;
    return g->kind[i];
}

/* Hand back what the forced close produced, a step's worth at a time. */
static int emit_pending(pn_gen *g, int32_t *out, int max_out) {
    pn_think *t = g->th;
    int n = t->n_pend - t->i_pend;
    if (n > max_out) n = max_out;
    for (int i = 0; i < n; i++) {
        out[i] = t->pend[t->i_pend + i];
        g->kind[i] = t->pend_kind[t->i_pend + i];
    }
    t->i_pend += n;
    if (t->i_pend == t->n_pend) t->n_pend = t->i_pend = 0;
    return n;
}

/* -------------------------------------------------------- prompt lookup -- */
/*
 * Drafting from what the context already says, and verifying a run of drafted
 * tokens in one forward pass.
 *
 * The drafter is the cheapest one there is: no second model, no extra weights,
 * nothing to convert. Take the last three ids, find where that same trigram
 * last appeared earlier in the prompt or the answer, and propose the tokens
 * that followed it. None of that is a prediction; it is a bet that the model
 * is about to repeat itself, which is what it does when it quotes the prompt,
 * edits a function, fills in a table or answers in the shape it was asked in.
 * When there is no match the step is the single-token step it always was and
 * the feature costs nothing.
 *
 * The verify step is the M6 primitive. Forward [held..., d0 ... d(k-1)] as
 * one chunk, then walk it sampling from each drafted position's logits in
 * turn: a draft token survives only if the draw at its position is that
 * token. Every token handed back is therefore a draw from the model's own
 * distribution at its own position, so this is exact under sampling, not an
 * approximation of it; under temperature zero it is the same argmax the
 * single-token loop would have taken. It even draws the same random numbers,
 * because there is exactly one pn_sample call per token produced either way.
 *
 * What makes it pay is that a chunk of T costs far less than T decode steps -
 * the weights are read once either way. The head is the part that differs: a
 * plain step's head answers in two stages (core/head.c), and a chunk's rows
 * either go through that same head one at a time as the walk reaches them,
 * or all through one batched exact head. Measured on a Pi 5, in decode steps
 * as a generation pays them (tests/chunkbench, neon-dp; backend/neon-dp/
 * CLIMB.md, 2026-10-02), a chunk with one row through the two stages, then
 * with every row through the batched exact head, and what one more row costs
 * in two stages:
 *
 *   T                       2          4          8          16       a row
 *   MiniCPM5-1B   q6_k   1.15 1.34  1.71 2.03  2.23 2.74  3.30 4.18   0.17
 *   Llama-3.2-1B  q4_k   1.14 1.33  1.78 2.10  2.15 2.63  3.08 3.90   0.15
 *   Qwen3.5-0.8B  q6_k   1.12 1.31  1.38 1.68  1.73 2.22  2.51 3.39   0.19
 *   LFM2.5-1.2B   q4_0   1.15 1.30  1.37 1.58  1.98 2.25  2.99 3.45   0.09
 *
 * A one-token probe therefore goes row by row: when it misses it pays an
 * eighth to a seventh of a step over the step that had to happen anyway, and
 * when it hits, its two rows cost what the batched head over two would
 * (0.17-0.39 of a step against 0.24-0.36). A longer draft is a copy that
 * mostly verifies, where the batched head is cheaper per row than a sketch
 * pass per row; where that line falls is a backend's own measurement
 * (pn_k_verify_by_row).
 *
 * Two things in that table decide how many tokens to propose. One drafted
 * token is nearly free to try. And a long chunk is three steps or more, so
 * it has to be likely to verify. What says how likely is how far
 * back the match goes. Over forty answers to tests/draftwork (five models,
 * eight prompts), the share of matches whose continuation the model then
 * really produced for at least r tokens:
 *
 *   ids that agree     r = 1      2      4      8     16
 *   2 or 3              0.49   0.24   0.11   0.07   0.03
 *   4 to 7              0.65   0.51   0.30   0.16   0.09
 *   8 to 15             0.86   0.76   0.57   0.42   0.30
 *   16 or more          0.95   0.93   0.85   0.73   0.52
 *
 * A bare trigram or bigram match is a coin toss for one token and little
 * after it; sixteen ids of agreement is a copy in progress. So the chunk is
 * as long as the agreement, rounded down to a power of two: 2, 4, 8, 16. A
 * match starts as a one-token probe, and a copy that keeps verifying doubles
 * its way up without any state to carry, because every accepted token is one
 * more id of agreement at the next step. `--draft K` caps the draft at K
 * tokens; K = 0 turns the whole thing off. The measurement that chose the
 * rule is at the bottom of this comment.
 *
 * The one invariant:
 *
 *   The last token a step returns has been sampled, accepted and counted, but
 *   not forwarded. It is `hold`, and it is the head of the next chunk, where
 *   it is fed for free. Every path that leaves the step loop - the token cap,
 *   the context bound, a forced think close, the end of a generation,
 *   pn_gen_finish - feeds the held run first, so a caller that keeps its own
 *   copy of what the context holds (core/serve.c's prefix reuse) still finds
 *   pn_gen's tokens and the context's positions agreeing when it is over.
 *
 * Why the held run can be longer than one token: a rejected draft has to come
 * back out of the context. Where every layer is attention that is a pos
 * rewind and costs nothing, and the run stays one token long (a window
 * layer's ring has a chunk of slack, which covers a draft: pn_ctx_rewind).
 * Where it is not - a conv carry, a delta state - all a snapshot can restore
 * is the position it was taken at, which is the head of the chunk, so the
 * tokens that did verify come out with the ones that did not. Re-forwarding
 * them on the spot would cost a second chunk for nothing; holding them
 * instead puts them at the head of the next chunk, which has to be forwarded
 * anyway. The
 * run cannot grow without bound because a chunk is never longer than k + 1
 * positions: once the held run reaches that, the step drafts nothing, feeds
 * what it holds, and the state is committed again.
 *
 * On a Pi 5, tests/draftbench over tests/draftwork, greedy, decode tokens/s
 * over all eight answers, median of five runs each (CLIMB.md, 2026-10-01):
 *
 *                         --draft 0   three, always   this rule
 *   MiniCPM5-1B   q6_k      22.2          26.4          28.4
 *   Llama-3.2-1B  q4_k      15.1          16.4          17.9
 *   Qwen3.5-0.8B  q6_k      17.1          20.1          21.8
 *   LFM2.5-1.2B   q4_0      17.4          20.4          20.6
 *
 * "Three, always" is a draft of three on any match: the right length for
 * four ids of agreement and the wrong one for two or for twenty. On the two
 * prompts with nothing to copy (a summary, a plain question) it costs Llama
 * 7% and 2% and Qwen 3% on the question, where the rule measures +7%, +2%
 * and 0: a wrong one-token probe is a fifth of a step and a wrong chunk of
 * four is up to nine tenths of one. On `edit`, which is the copy, the rule is 15 to 57%
 * ahead of three. LFM2.5 gains least because its chunk of four is already
 * cheap and because it cannot rewind, which is the held run above.
 *
 * Those columns paid the exact head everywhere. With a plain step's head in
 * two stages and a probe's rows drawn one at a time, the same bench on a
 * Pi 5 (pi5-8gb, CLIMB.md, 2026-10-02) reads --draft 0 / this rule: 24.7 /
 * 30.4, 16.9 / 19.8, 20.1 / 24.8 and 19.3 / 22.7, in the order above, and no
 * prompt under --draft 0 by more than its spread. While a probe's two rows
 * went through the batched exact head, `table` read 4.5-5.7% under it on
 * LFM2.5 and Qwen3.5.
 */

/* Two tables of 16384 slots: 128 KB per generation, which is nothing beside a
 * vocabulary, and enough that a few thousand tokens of context collide rarely.
 * A collision is not a correctness question - see look_push. */
#define LK_BITS 14
#define LK_SIZE (1u << LK_BITS)

typedef struct pn_look {
    int32_t *hist;                    /* every id the context holds */
    int      hist_n, hist_cap;
    int32_t *t3, *t2;                 /* n-gram -> 1 + index of its last token */
    int32_t  m3, m2;                  /* where the n-gram ending at the last id
                                       * was last seen before it, or -1 */
    int32_t  draft[PN_DRAFT_MAX];
    int32_t  hold[PN_DRAFT_MAX + 2];  /* returned, accepted, not yet forwarded */
    int      n_hold;
    float   *all;                     /* [all_rows][vocab], the verify logits */
    int      all_rows;                /* the longest chunk verified so far */
    pn_snap *snap;
    int      need_snap;
    int      stop_row;                /* keep[] row the stop token came from */
} pn_look;

static uint32_t ng_hash(const int32_t *t, int n) {
    uint32_t h = 2166136261u;                      /* FNV-1a over n ids */
    for (int i = 0; i < n; i++) { h ^= (uint32_t)t[i]; h *= 16777619u; }
    return h & (LK_SIZE - 1);
}

/* One id onto the history, and one table write per n-gram length. A table
 * holds 1 + the index of the n-gram's last token, so a zeroed table is an
 * empty one; reading the old value out before overwriting it is what makes
 * the search O(1) per step rather than a scan over the context - by the time
 * the drafter asks, the answer is already in m3 and m2.
 *
 * A collision hands back a position whose n-gram is a different one, which
 * the comparison in look_draft throws out. Nothing downstream can be wrong
 * because of it; at worst a step drafts nothing. */
static void look_push(pn_gen *g, int32_t tok) {
    pn_look *L = g->lk;
    if (!L) return;
    if (L->hist_n == L->hist_cap) {
        L->hist_cap = L->hist_cap ? L->hist_cap * 2 : 1024;
        L->hist = realloc(L->hist, (size_t)L->hist_cap * sizeof *L->hist);
        if (!L->hist) pn_die("out of memory for the lookup history");
    }
    int i = L->hist_n++;
    L->hist[i] = tok;
    L->m3 = L->m2 = -1;
    if (i >= 2) { uint32_t h = ng_hash(L->hist + i - 2, 3);
                  L->m3 = L->t3[h] - 1; L->t3[h] = i + 1; }
    if (i >= 1) { uint32_t h = ng_hash(L->hist + i - 1, 2);
                  L->m2 = L->t2[h] - 1; L->t2[h] = i + 1; }
}

/* Does the n-gram ending at p really equal the one ending at the last id? */
static int ngram_at(const pn_look *L, int p, int n) {
    int i = L->hist_n - 1;
    if (p < n - 1 || p >= i) return 0;
    for (int d = 0; d < n; d++) if (L->hist[p - d] != L->hist[i - d]) return 0;
    return 1;
}

/* How many ids ending at p agree with the ids ending at the last one, up to
 * `cap`. The tables found p by its last three or two; this is how much
 * further back the two places go on agreeing. */
static int match_len(const pn_look *L, int p, int cap) {
    int i = L->hist_n - 1, n = 0;
    while (n < cap && n <= p && L->hist[p - n] == L->hist[i - n]) n++;
    return n;
}

/* The ids that followed the last earlier occurrence of the last n, at most k
 * of them. Three first and two as a fallback: a trigram repeat is usually a
 * real one and a bigram repeat often is not, so the shorter n-gram is only
 * asked when the longer one has nothing at all.
 *
 * How many is decided by how much evidence there is: a chunk no longer than
 * the run of ids that already agree, rounded down to a power of two (the
 * table at the top of this section is why). */
static int look_draft(pn_gen *g, int k) {
    pn_look *L = g->lk;
    int i = L->hist_n - 1;
    int p = ngram_at(L, L->m3, 3) ? L->m3 : (ngram_at(L, L->m2, 2) ? L->m2 : -1);
    if (p < 0) return 0;
    int len = match_len(L, p, PN_DRAFT_MAX + 1), chunk = 2;
    while (chunk * 2 <= len) chunk *= 2;
    if (k > chunk - 1) k = chunk - 1;
    int n = i - p;                     /* ids that exist after the match */
    if (n > k) n = k;
    for (int d = 0; d < n; d++) L->draft[d] = L->hist[p + 1 + d];
    return n;
}

/* Feed what the drafter is holding back. Those tokens have been returned to
 * the caller and accepted by the sampler already; this is what puts them in
 * the context. Nothing is drafted over them, so there is nothing to verify
 * and nothing to take back. */
static void look_commit(pn_gen *g) {
    pn_look *L = g->lk;
    if (!L || !L->n_hold) return;
    double t0 = pn_time_ms();
    g->logits = gen_forward(g, L->hold, (uint32_t)L->n_hold);
    g->ms_decode += pn_time_ms() - t0;
    L->n_hold = 0;
}

void pn_gen_finish(pn_gen *g) { look_commit(g); }

void pn_gen_history(pn_gen *g, const int32_t *toks, int n) {
    /* what the repetition penalty counts is everything the context holds,
     * this as much as the prompt (pn_sampler_context) */
    pn_sampler_context(g->samp, toks, n);
    pn_look *L = g->lk;
    if (!L) return;
    L->hist_n = 0;
    memset(L->t3, 0, LK_SIZE * sizeof *L->t3);
    memset(L->t2, 0, LK_SIZE * sizeof *L->t2);
    for (int i = 0; i < n; i++) look_push(g, toks[i]);
}

const int32_t *pn_gen_ids(const pn_gen *g, int *n) {
    if (!g->lk) { *n = 0; return NULL; }
    *n = g->lk->hist_n;
    return g->lk->hist;
}

void pn_gen_set_draft(pn_gen *g, int k) {
    if (k < 0) k = 0;
    if (k > PN_DRAFT_MAX) k = PN_DRAFT_MAX;
    g->draft_k = k;
    if (k && !g->lk) {
        pn_look *L = pn_alloc(sizeof *L);
        L->t3 = pn_alloc(LK_SIZE * sizeof *L->t3);
        L->t2 = pn_alloc(LK_SIZE * sizeof *L->t2);
        L->m3 = L->m2 = -1;
        L->stop_row = -1;
        /* The question a snapshot answers is "can this model be rewound by
         * moving pos alone", and pn_ctx_rewind to where the context already
         * is answers it without changing anything. */
        L->need_snap = !pn_ctx_rewind(g->ctx, g->ctx->pos);
        g->lk = L;
    }
    if (!k && g->lk) {
        look_commit(g);
        free(g->lk->hist); free(g->lk->t3); free(g->lk->t2); free(g->lk->all);
        pn_snap_free(g->lk->snap);
        free(g->lk);
        g->lk = NULL;
    }
    if (g->keep) {
        /* one vector per token a step can return: the one sampled from the
         * live logits, then one per verified position */
        g->keep_cap = k + 2;
        free(g->keep);
        g->keep = pn_alloc((size_t)g->keep_cap * g->ctx->m->vocab * sizeof(float));
    }
}

pn_gen *pn_gen_new(pn_ctx *c, pn_sampler *s, int max_tokens, int keep_logits) {
    pn_gen *g = pn_alloc(sizeof *g);
    g->ctx = c;
    g->samp = s;
    pn_sampler_answer(s);      /* a generator is one answer */
    g->max_tokens = max_tokens;
    if (keep_logits) {
        /* one vector per token a step can return; a vocabulary is up to a
         * megabyte, so this is asked for rather than assumed */
        g->keep_cap = 1;
        g->keep = pn_alloc((size_t)g->keep_cap * c->m->vocab * sizeof(float));
    }
    pn_gen_set_draft(g, PN_DRAFT_DEFAULT);
    return g;
}

void pn_gen_free(pn_gen *g) {
    if (!g) return;
    think_free(g->th);
    if (g->lk) {
        free(g->lk->hist); free(g->lk->t3); free(g->lk->t2); free(g->lk->all);
        pn_snap_free(g->lk->snap);
        free(g->lk);
    }
    free(g->keep);
    free(g);
}

uint64_t pn_draft_bytes(const pn_model *m, int k, int snap) {
    return (uint64_t)(k + 1) * m->vocab * sizeof(float) + (snap ? pn_state_bytes(m) : 0);
}

/* What this generator holds beside the context at its longest, told to the
 * head before the first token so that its sketch leaves room for it
 * (core/head.c): its drafter's (pn_draft_bytes), and the caller's kept rows.
 * Told here and not where drafting is set, because a caller sets its own
 * draft after pn_gen_new has set the default. */
static void gen_hold(pn_gen *g) {
    const pn_model *m = g->ctx->m;
    uint64_t b = 0;
    if (g->lk) b += pn_draft_bytes(m, g->draft_k, g->lk->need_snap);
    if (g->keep) b += (uint64_t)g->keep_cap * m->vocab * sizeof(float);
    pn_head_hold(g->ctx, PN_HOLD_GEN, b);
}

int pn_gen_prompt(pn_gen *g, const int32_t *toks, int n) {
    gen_hold(g);
    double t0 = pn_time_ms();
    g->ctx->panel_order = 1;           /* cold or warm, the same bits */
    g->logits = gen_forward(g, toks, (uint32_t)n);
    g->ctx->panel_order = 0;
    g->ms_prefill += pn_time_ms() - t0;
    g->n_prompt += n;
    pn_sampler_context(g->samp, toks, n);
    for (int i = 0; i < n; i++) look_push(g, toks[i]);
    return n;
}

void pn_gen_prefilled(pn_gen *g, float *logits, int n_prompt) {
    gen_hold(g);
    g->logits = logits;
    g->n_prompt += n_prompt;
}

const float *pn_gen_logits(const pn_gen *g, int i) {
    if (!g->keep || i < 0 || i >= g->n_keep) return NULL;
    return g->keep + (size_t)i * g->ctx->m->vocab;
}

/* ------------------------------------------------------------- the step -- */

/* The JSON constraint applies to every distribution a token is drawn from -
 * the live logits and each row of a verify chunk alike - after the `keep`
 * copy (pn_gen_logits hands back the model's own distribution; -INFINITY is
 * not a number a logprobs field can carry) and before pn_sample, so the
 * cutoffs and the greedy branch all see the mask. Reasoning is exempt while
 * the block is open: the model thinks in prose and answers in JSON. A draft
 * token is accepted into the automaton only once the draw at its position
 * confirmed it, in order, so a rejected tail is never seen. */
static int json_on(const pn_gen *g) {
    return (g->jm || tools_armed(g)) && !(g->th && g->th->in_block);
}
/* The one token the constraint lets through that is not JSON: the template's
 * open marker, while the answer has not begun. Where the generation prompt
 * opens the block (Qwen3.5, Granite 4.2, ...) the mask is off from the first
 * token and on from the close marker, and this is never asked. Where the
 * model opens it itself (Gemma 4's <|channel>, SmolLM3's and MiMo's <think>)
 * the marker is an added token, which the mask refuses everywhere so that
 * marker text inside a value is written as data; this is the exception
 * that lets such a model reason before it answers. It holds only before the
 * value's first byte and only once a generation: a block that has closed
 * has been the reasoning, and what follows is the answer. The marker comes
 * from the chat table (pn_chat_think_spec), so a family that thinks gets
 * this by the same rule; every open marker there is one token. */
static int32_t open_gate(const pn_gen *g) {
    const pn_think *t = g->th;
    int started = g->jm ? pn_json_mode_started(g->jm) : pn_tool_mode_started(g->tm);
    if (!t || t->seen || t->n_open != 1 || started) return -1;
    return t->open[0];
}
/* What a token is to the reader. One the constraint admitted is the answer's
 * data whatever it spells: a JSON string may hold "<think>" or "</think>" in
 * ordinary tokens, and the marker watch would otherwise open a block on it,
 * lift the rest of the value out as reasoning and turn the mask off. `data`
 * is what draw() said of it. */
enum { DATA_NONE, DATA_JSON, DATA_CALL };

static int8_t kind_of(pn_gen *g, int32_t tok, int data) {
    if (data == DATA_CALL) return PN_TOK_CALL;
    if (data || !g->th) return PN_TOK_ANSWER;
    return (int8_t)classify(g->th, tok);
}
/* Tool calls (core/toolcall.c). Outside a call the model writes freely, and
 * the family's opener - one added token in every family but Llama 3.2, whose
 * call is an answer that opens with its first bytes - is what starts one.
 * Under `auto` drawing it outside a reasoning block arms the constraint;
 * under `required` or a named tool the constraint is armed from the start
 * and the opener is the only token it allows; under `none` the tools are
 * still in the prompt, so the cached prefix is the same, and the opener is
 * never drawn (Llama 3.2's text is then simply not read as a call). Once
 * armed it stays armed: after the last call the only way out is end of
 * turn, which is what stops a model from inventing the tool's result after
 * its call. */
static int tools_none(const pn_gen *g) {
    return g->tm && pn_tool_mode_choice(g->tm) == PN_TOOLS_NONE;
}
static int arms_tools(const pn_gen *g, int32_t s) {
    return g->tm && !(g->th && g->th->in_block) && pn_tool_mode_arms(g->tm, s, g->n_tokens == 0);
}
/* Draw a token, under the mask when it applies. `*data` says the token is
 * the answer's JSON or a tool call's: the mask was on and the token was not
 * the open marker it let through, or it was the opener that armed a call. */
static int32_t draw(pn_gen *g, float *logits, int *data) {
    int masked = json_on(g);
    int32_t gate = masked ? open_gate(g) : -1;
    float gate_logit = gate >= 0 ? logits[gate] : 0.0f;
    if (masked && g->jm) pn_json_mode_mask(g->jm, logits);
    else if (masked) pn_tool_mode_mask(g->tm, logits);
    if (gate >= 0) logits[gate] = gate_logit;
    if (tools_none(g) && pn_tool_mode_opener(g->tm) >= 0) logits[pn_tool_mode_opener(g->tm)] = -INFINITY;
    /* No repetition penalty inside a reasoning block; the context still
     * fills, so the answer is penalised against the reasoning it follows.
     * Reasoning repeats its own words by nature (a plan is restated, a budget
     * re-added), and as the penalty was counted on 2026-10-18 (once per
     * occurrence over the last 256 generated tokens) a penalty there pushed a
     * reasoner off its own thread: 8 open prompts x 2 seeds, cap 3000,
     * LFM2.5-2.6B at its card's 1.1 hit the cap in 9 of 16 runs with 4
     * blocks never closed (avx2), and held inside the block 1 and 0. Counted
     * as it is now, once per distinct id of the whole context (2026-10-28,
     * avx2), the same prompts give LFM2.5-2.6B 1 cap and 0 unclosed either
     * way, its reasoning 9% longer without the hold (paired, t 1.1), and
     * LFM3-1.7B 5 unclosed without it against 4 with it (a 400-word story
     * drafted and recounted inside the block, a trip priced leg by leg), so
     * on them the hold no longer changes an outcome. Where a card asks for no
     * penalty, adding 1.05 the old way derailed Qwen3.5-4B in 9 of 16 runs
     * against 5 (word lists, script mixing; 12 on a Ryzen 8840HS), MiniCPM5-2B
     * in 4 against 1 and K2-Horizon-3.7B in 4 against 2; Gemma 4 E2B/E4B and
     * Granite 4.2 did not move, and only K2-Horizon-0.9B went the other way
     * (one hard loop at 1.0, none at 1.05). The presence penalty is not held:
     * Qwen's card gives its thinking-mode value for the block itself. The
     * state is read per draw, after the previous token was classified, so a
     * drafted step draws exactly what a plain one would (README, "Reasoning
     * and the repetition penalty"). */
    pn_sampler_hold_repeat(g->samp, g->th && g->th->in_block);
    int32_t s = pn_sample(g->samp, logits);
    *data = !masked || s == gate ? DATA_NONE : g->jm ? DATA_JSON : DATA_CALL;
    if (arms_tools(g, s)) {
        pn_tool_mode_arm(g->tm);
        g->ctx->shortlist = 0;     /* any row a verify walk still draws from is masked */
        *data = DATA_CALL;
    }
    if (*data == DATA_JSON) pn_json_mode_accept(g->jm, s);
    if (*data == DATA_CALL) pn_tool_mode_accept(g->tm, s);
    return s;
}

/* Sample the next token from the live logits, hand it to the caller, and hold
 * it back: it heads the next chunk, where feeding it costs nothing. Returns 0
 * when the generation ended on it, which is the stop token's one difference -
 * it is fed, so the cache holds the whole transcript, and never returned. */
static int hold_one(pn_gen *g, int32_t *out, int *n_out) {
    pn_look  *L = g->lk;
    pn_model *m = g->ctx->m;
    if (g->keep) {
        memcpy(g->keep + (size_t)*n_out * m->vocab, g->logits,
               (size_t)m->vocab * sizeof(float));
        g->n_keep = *n_out + 1;        /* set before sampling: pn_sample works in place */
    }
    int data;
    int32_t s = draw(g, g->logits, &data);
    pn_sampler_accept(g->samp, s);
    look_push(g, s);
    g->last_tok = s;
    L->hold[L->n_hold++] = s;
    if (is_eos(m, s)) {
        L->stop_row = *n_out;
        look_commit(g);
        g->finish = PN_FINISH_STOP;
        if (g->keep) g->n_keep = *n_out ? *n_out : 1;
        return 0;
    }
    out[*n_out] = s;
    g->kind[*n_out] = kind_of(g, s, data);
    g->n_tokens++;
    (*n_out)++;
    return 1;
}

/* Positions left before the context is full, counting the held run that still
 * has to be fed. */
static int room(const pn_gen *g, int extra) {
    return g->lk->n_hold + extra <= (int)(g->ctx->max_ctx - g->ctx->pos);
}

/* How many tokens to propose, and what they are. Everything that bounds the
 * step is applied here, so the walk below has nothing left to check: the
 * chunk length, the context, the token cap, the room in the caller's buffer,
 * and the reasoning budget, which a drafted step must not overshoot any more
 * than a single-token step would. */
static int plan_draft(pn_gen *g, int out_left, int P) {
    int k = g->draft_k;
    if (k <= 0) return 0;
    if (P + k > g->draft_k + 1) k = g->draft_k + 1 - P;
    int ctx_left = (int)(g->ctx->max_ctx - g->ctx->pos) - P - 1;
    if (k > ctx_left) k = ctx_left;
    if (k > out_left - 1) k = out_left - 1;
    if (g->max_tokens >= 0 && k > g->max_tokens - g->n_tokens - 1)
        k = g->max_tokens - g->n_tokens - 1;
    int budget = g->th ? think_budget(g) : 0;
    if (budget > 0 && g->th->in_block && k > budget - g->th->n_block - 1)
        k = budget - g->th->n_block - 1;
    if (k <= 0) return 0;
    return look_draft(g, k);
}

/* One drafted step: hold, draft, verify, keep the prefix that survived. */
static int step_look(pn_gen *g, int32_t *out, int max_out) {
    pn_ctx   *c = g->ctx;
    pn_look  *L = g->lk;
    pn_model *m = c->m;
    int n_out = 0;

    L->stop_row = -1;
    g->n_steps++;
    if (!room(g, 2)) { look_commit(g); g->finish = PN_FINISH_CTX; return 0; }
    /* Right after the prompt, and after a forced think close, nothing is held
     * and there is no chunk to head. */
    if (!L->n_hold && !hold_one(g, out, &n_out)) return n_out;

    int P = L->n_hold;
    int nd = plan_draft(g, max_out - n_out, P);
    if (!nd) {
        look_commit(g);                        /* a plain step, today's cost */
        if (g->max_tokens >= 0 && g->n_tokens >= g->max_tokens) {
            g->finish = PN_FINISH_LENGTH;
            return n_out;
        }
        if (!room(g, 2)) { g->finish = PN_FINISH_CTX; return n_out; }
        if (n_out < max_out) hold_one(g, out, &n_out);
        return n_out;
    }

    /* A row per position the walk can draw from - the last held token's and
     * each drafted one's - is up to a megabyte each, so the block is as long
     * as the longest draft so far and no longer: a chat that only ever
     * probes holds two rows of it, not sixteen. */
    int rows = nd + 1;
    if (rows > L->all_rows) {
        free(L->all);
        L->all_rows = rows;
        L->all = pn_alloc((size_t)L->all_rows * m->vocab * sizeof(float));
    }
    if (L->need_snap && !L->snap) L->snap = pn_snap_new(c, 0);

    int32_t chunk[PN_DRAFT_MAX + 2];
    memcpy(chunk, L->hold, (size_t)P * sizeof *chunk);
    memcpy(chunk + P, L->draft, (size_t)nd * sizeof *chunk);

    uint32_t p0 = c->pos;
    /* Light is enough: a model that needs the snapshot has no window ring,
     * and a model that has one rewinds by position below. */
    if (L->need_snap) pn_snap_take(L->snap, c);
    double t0 = pn_time_ms();
    const float *xn = pn_forward_hidden(c, chunk, (uint32_t)(P + nd), (uint32_t)rows);
    /* Which head the rows get. The walk below reads row j+1 only if the draw
     * at row j accepted d[j], so a missed draft leaves most of its rows
     * unread, and a short draft is a bet that misses half the time (the
     * agreement table above). Its rows therefore go through the head one at
     * a time as the walk reaches them, each in two stages with the guards a
     * plain step's head has (core/head.c) - which read nothing of the
     * sampler's history, so a row's draw is what a plain step would draw from
     * that hidden state. A long draft is a copy that mostly verifies, and
     * there one batched exact head over every row is cheaper than a sketch
     * pass per row. Where the line falls is the backend's measurement
     * (pn_k_verify_by_row). g->logits is left as it was: a verify ends
     * holding a token or finished, so the next draw is from a row of the
     * next verify or from what look_commit computes. */
    gen_head_on(g);
    int by_row = rows <= (int)pn_k_verify_by_row() && pn_head_two_stage(c);
    if (!by_row) pn_matmul(c, L->all, xn, &m->lm_head, (uint32_t)rows);
    g->n_drafted += nd;
    g->n_verify++;

    /* The walk. Row j is the distribution for the position d[j] sits at,
     * so a draft token is accepted exactly when the draw there is that token
     * and the next row becomes the one to draw from. The final draw - at the
     * divergence, or off the end of a draft that verified whole - is a token
     * the chunk never fed, and it is the one this step holds. */
    int j = 0, eos = 0, hit = 0;
    int32_t s = 0;
    for (;;) {
        float *lg = L->all + (size_t)j * m->vocab;
        if (by_row) pn_head(c, xn + (size_t)j * m->hidden, lg);
        if (g->keep) {
            memcpy(g->keep + (size_t)n_out * m->vocab, lg,
                   (size_t)m->vocab * sizeof(float));
            g->n_keep = n_out + 1;
        }
        int data;
        s = draw(g, lg, &data);
        pn_sampler_accept(g->samp, s);
        look_push(g, s);
        g->last_tok = s;
        hit = j < nd && s == L->draft[j];
        if (hit) { g->n_accepted++; j++; }
        if (is_eos(m, s)) { eos = 1; L->stop_row = n_out; break; }
        out[n_out] = s;
        g->kind[n_out] = kind_of(g, s, data);
        g->n_tokens++;
        n_out++;
        if (!hit) break;
    }
    c->shortlist = 0;
    g->ms_decode += pn_time_ms() - t0;      /* the forward and every head the walk ran */

    /* Take the rejected tail back out. `want` is the position after the last
     * token that survived - the held run plus j drafted, plus the stop token
     * if the draft happened to contain it. */
    uint32_t want = p0 + (uint32_t)(P + j);
    if (c->pos == want || pn_ctx_rewind(c, want)) {
        L->n_hold = 0;
    } else {
        pn_snap_restore(c, L->snap);           /* all it can reach is p0 */
        for (int i = 0; i < j; i++) L->hold[P + i] = L->draft[i];
        L->n_hold = P + j;
    }
    /* `hit` on the way out means the chunk fed the stop token itself, so it is
     * already in the context or already back in the held run. */
    if (!eos || !hit) L->hold[L->n_hold++] = s;
    if (eos) {
        look_commit(g);
        g->finish = PN_FINISH_STOP;
    }
    if (g->keep) g->n_keep = n_out ? n_out : (eos ? 1 : 0);
    return n_out;
}

/* Today's single-token step, and what `--draft 0` asks for: sample from the
 * current logits, feed the token back, look at what came out. */
static int step_plain(pn_gen *g, int32_t *out) {
    pn_ctx *c = g->ctx;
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
    int data;
    int32_t tok = draw(g, g->logits, &data);
    pn_sampler_accept(g->samp, tok);
    g->last_tok = tok;
    /* The stop token goes through the forward pass before anyone is told the
     * generation is over, so the cache really does hold the whole transcript
     * and the next turn of a chat prefills only its own text. */
    g->logits = gen_forward(g, &tok, 1);
    g->ms_decode += pn_time_ms() - t0;

    g->n_steps++;
    if (is_eos(c->m, tok)) { g->finish = PN_FINISH_STOP; return 0; }
    g->n_tokens++;
    g->kind[0] = kind_of(g, tok, data);
    out[0] = tok;
    return 1;
}

/* A step that returned tokens and then saw the stop token has to hand its
 * distribution to the caller on the next call, which is where the caller
 * looks for it. */
static void stop_logits(pn_gen *g) {
    pn_look *L = g->lk;
    if (!g->keep || !L || L->stop_row < 0) return;
    if (L->stop_row > 0)
        memmove(g->keep, g->keep + (size_t)L->stop_row * g->ctx->m->vocab,
                (size_t)g->ctx->m->vocab * sizeof(float));
    L->stop_row = 0;
    g->n_keep = 1;
}

int pn_gen_step(pn_gen *g, int32_t *out, int max_out) {
    pn_ctx *c = g->ctx;
    pn_think *t = g->th;
    g->n_keep = 0;
    if (max_out > PN_CHUNK) max_out = PN_CHUNK;       /* one kind per token */
    if (g->finish != PN_FINISH_NONE) {
        if (g->finish == PN_FINISH_STOP) stop_logits(g);
        return 0;
    }
    if (max_out < 1) return 0;
    if (t && t->n_pend) return emit_pending(g, out, max_out);
    if (!g->logits) pn_die("pn_gen_step before the prompt");
    if (g->max_tokens >= 0 && g->n_tokens >= g->max_tokens) {
        look_commit(g);
        g->finish = PN_FINISH_LENGTH;
        return 0;
    }
    /* The budget ran out: close the block for the model and let it answer.
     * The closing text is fed as if it had written it, which is the only way
     * the answer that follows is conditioned on a block that is actually
     * closed. It is fed, not sampled, so the drafter has nothing to do with
     * it and hands back whatever it was holding first. */
    int budget = t ? think_budget(g) : 0;
    if (budget > 0 && t->in_block && t->n_block >= budget) {
        look_commit(g);
        if (c->pos + (uint32_t)t->n_force + 1 >= c->max_ctx) {
            g->finish = PN_FINISH_CTX;
            return 0;
        }
        double tf = pn_time_ms();
        for (int i = 0; i < t->n_force; i++) {
            pn_sampler_accept(g->samp, t->force[i]);
            look_push(g, t->force[i]);
        }
        g->logits = gen_forward(g, t->force, (uint32_t)t->n_force);
        g->ms_decode += pn_time_ms() - tf;
        t->in_block = 0; t->n_block = 0; t->n_recent = 0; t->cut = 1;
        g->n_tokens += t->n_force;
        memcpy(t->pend, t->force, (size_t)t->n_force * sizeof *t->pend);
        memcpy(t->pend_kind, t->force_kind, (size_t)t->n_force * sizeof *t->pend_kind);
        t->n_pend = t->n_force; t->i_pend = 0;
        return emit_pending(g, out, max_out);
    }
    if (g->lk) return step_look(g, out, max_out);
    return step_plain(g, out);
}

/* How much of the generation was reasoning, and whether the budget ended it
 * rather than the model. Nothing else says so: the closing text is fed as if
 * the model had written it, which is right for the answer that follows and
 * wrong for anyone reading the transcript. */
long pn_gen_reasoning(const pn_gen *g, int *cut) {
    if (cut) *cut = g->th ? g->th->cut : 0;
    return g->th ? g->th->n_think : 0;
}
