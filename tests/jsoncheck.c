/* JSON mode, against the only definition that means anything: what the model
 * actually writes has to parse.
 *
 *     ./tests/jsoncheck models/smollm2-360m.pnf [...]
 *     ./tests/jsoncheck --cost models/smollm2-135m.pnf
 *
 * Two halves. The unit half feeds documents to the automaton and checks the
 * verdicts, including the ones a depth counter alone would get wrong. The
 * model half generates thirty answers per model at temperature 1.0 - high on
 * purpose, because a constraint that only holds at low temperature is a
 * coincidence - and parses every one with the tree's own core/json.c. Both
 * parsers have to agree: json.c says it is JSON, the automaton says there is
 * nothing else in the text (json.c stops at the end of the first value and
 * would not notice a second one behind it).
 *
 * --cost is the decode overhead: sixty-four steps with the mask and sixty-four
 * without, on the smallest model, where a per-step scan of the vocabulary is
 * the largest share of a step it will ever be.
 */
#include "pinfer.h"
#include "json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CTX      2048
#define N_ANSWER 30
#define MAX_TOK  384

static int g_bad = 0;

static void fail(const char *what, const char *why) {
    printf("FAIL %s: %s\n", what, why);
    g_bad++;
}

/* ------------------------------------------------------------ the unit -- */

static void unit(void) {
    static const struct { const char *text; int ok; } cases[] = {
        /* a whole document through every part of the automaton at once:
         * nesting, a fraction with a negative exponent, the three literals,
         * multi-byte UTF-8 and an escaped backslash inside a string */
        { "{\"a\":[1,2.5e-3,true,null,\"x\xc3\xa9\\\\\"]}", 1 },
        { "-0", 1 },
        { "\"only a string\"", 1 },
        { "[]", 1 },
        { "{}", 1 },
        { "  {\"a\" : [ ] }\n", 1 },
        { "{\"\\u00e9\":1}", 1 },
        { "{a:1}", 0 },            /* an unquoted key */
        { "[1,]", 0 },             /* a trailing comma */
        { "01", 0 },               /* a leading zero */
        { "{\"a\":1}}", 0 },       /* one closer too many */
        { "[1}", 0 },              /* the wrong closer: the part a depth
                                    * counter on its own cannot see */
        { "{\"a\"}", 0 },
        { "tru", 0 },              /* a literal cut short */
        { "1.", 0 },
        { "1e", 0 },
        { "\"unterminated", 0 },
        { "[1] [2]", 0 },          /* a second value after the first */
        { "```json\n[1]\n```", 0 },/* a fence is not JSON */
    };
    int n = (int)(sizeof cases / sizeof cases[0]), bad = 0;
    for (int i = 0; i < n; i++) {
        int got = pn_json_valid(cases[i].text, -1);
        if (got == cases[i].ok) continue;
        char msg[256];
        snprintf(msg, sizeof msg, "\"%s\" is %s, should be %s",
                 cases[i].text, got ? "valid" : "invalid",
                 cases[i].ok ? "valid" : "invalid");
        fail("automaton", msg);
        bad++;
    }
    if (!bad) printf("ok   automaton: %d documents judged correctly\n", n);
}

/* ------------------------------------------------------------ the model -- */

static const char *const PROMPT[] = {
    "List three fruits with their colours as JSON",
    "Describe a person as JSON with name, age and hobbies",
    "Return the number 42 as JSON",
};

/* ----------------------------------------------------------- the table -- */

/* The automaton on its own is checked above; this is the table over a real
 * vocabulary, which is where a closer has to be matched against a stack the
 * table does not hold. Drive the mode through a prefix, then ask the mask
 * itself which single characters it would allow next. */
static int32_t one_token(pn_model *m, const char *s) {
    int32_t t[8];
    int n = pn_tok_encode(m->tok, s, -1, t, 8);
    return n == 1 ? t[0] : -1;
}

static void table_check(pn_model *m, pn_json_mode *jm, const char *prefix,
                        const char *allowed, const char *refused, int eos_ok) {
    int32_t toks[256];
    int n = pn_tok_encode(m->tok, prefix, -1, toks, 256);
    pn_json_mode_reset(jm);
    for (int i = 0; i < n; i++) pn_json_mode_accept(jm, toks[i]);

    float *logits = pn_alloc((size_t)m->vocab * sizeof(float));
    pn_json_mode_mask(jm, logits);
    char what[256];
    for (int pass = 0; pass < 2; pass++) {
        const char *set = pass ? refused : allowed;
        for (const char *p = set; *p; p++) {
            char one[2] = { *p, 0 };
            int32_t t = one_token(m, one);
            if (t < 0) continue;              /* not a token of this vocabulary */
            int ok = logits[t] == 0.0f;       /* the mask writes -INFINITY */
            if (ok == !pass) continue;
            snprintf(what, sizeof what, "after %s the mask %s '%c'",
                     prefix, ok ? "allows" : "refuses", *p);
            fail("table", what);
        }
    }
    int stop_ok = m->n_eos && logits[m->eos[0]] == 0.0f;
    if (stop_ok != !!eos_ok) {
        snprintf(what, sizeof what, "after %s the mask %s the stop token",
                 prefix, stop_ok ? "allows" : "refuses");
        fail("table", what);
    }
    free(logits);
}

static void table_checks(pn_model *m, pn_json_mode *jm) {
    int before = g_bad;
    /* Inside the object inside the array: only its own closer, and the value
     * is a number, so a digit continues it. */
    table_check(m, jm, "{\"a\":[{\"b\":1", "}0,", "]:{", 0);
    table_check(m, jm, "{\"a\":[{\"b\":1}", "],", "}:1", 0);
    table_check(m, jm, "{\"a\":[{\"b\":1}]", "},", "]:1", 0);
    table_check(m, jm, "{\"a\":[{\"b\":1}]}", "", "},]1\" ", 1);
    table_check(m, jm, "[[[", "[]", "},:", 0);
    table_check(m, jm, "{\"a\"", ":", "},\"1", 0);
    table_check(m, jm, "-", "01", "-.e,", 0);
    /* a top-level number is complete - EOS is allowed - and can still grow */
    table_check(m, jm, "42", "0.e", "\"[{:,", 1);
    if (g_bad == before) printf("ok   table: 8 prefixes, the right characters left in each\n");
    pn_json_mode_reset(jm);
}

/* One answer, JSON mode on, at the given seed. Returns the finish reason. */
static int answer(pn_model *m, pn_ctx *c, pn_json_mode *jm, const char *prompt,
                  uint64_t seed, char *out, size_t cap) {
    /* Temperature 1.0 with the usual nucleus: hot enough that the mask is
     * doing the work, not the distribution, and not so hot that a 360M model
     * answers "1.0" to a question about fruit. */
    pn_sampler_cfg sc = { .temperature = 1.0f, .top_p = 0.95f, .repeat_penalty = 1.0f,
                          .repeat_last_n = 0, .seed = seed };
    pn_chat *ch = pn_chat_new(m->chat_id);
    /* The mask decides what is *possible*, and a 350M model asked for fruit
     * without this writes the JSON number 1.1, because "1." was how it meant
     * to start a markdown list. Saying what the answer is for costs nothing
     * and is what an application using json_object would say anyway. */
    pn_chat_add(ch, "system", "You answer with one JSON value and nothing else.");
    pn_chat_add(ch, "user", prompt);
    int32_t *toks = pn_alloc((size_t)c->max_ctx * sizeof(int32_t));
    int n = pn_tok_encode(m->tok, pn_chat_render(ch, 1), m->bos_id, toks, (int)c->max_ctx);

    pn_ctx_reset(c);
    pn_sampler *s = pn_sampler_new(&sc, m->vocab);
    pn_gen *g = pn_gen_new(c, s, MAX_TOK, 0);
    pn_gen_set_json(g, jm);
    pn_gen_prompt(g, toks, n);

    size_t at = 0;
    for (;;) {
        int32_t tok[PN_CHUNK];
        int got = pn_gen_step(g, tok, PN_CHUNK);
        if (!got) break;
        for (int i = 0; i < got; i++) {
            if (pn_tok_is_control(m->tok, tok[i])) continue;
            char piece[512];
            int len = pn_tok_decode_piece(m->tok, tok[i], piece, sizeof piece);
            if (len > 0 && at + (size_t)len + 1 < cap) {
                memcpy(out + at, piece, (size_t)len);
                at += (size_t)len;
            }
        }
    }
    out[at] = 0;
    int finish = g->finish;
    pn_gen_free(g);
    pn_sampler_free(s);
    pn_chat_free(ch);
    free(toks);
    return finish;
}

static void check_file(const char *path) {
    pn_model m;
    pn_model_load(&m, path);
    pn_ctx *c = pn_ctx_new(&m, CTX);
    pn_json_mode *jm = pn_json_mode_new(m.tok, m.vocab, m.eos, m.n_eos);

    printf("%s: %s, vocab %u; table %d states, %.2f MB, %d live tokens, built in %.1f ms\n",
           path, m.arch->name, m.vocab, pn_json_mode_rows(jm),
           pn_json_mode_bytes(jm) / 1e6, pn_json_mode_maybe(jm), pn_json_mode_build_ms(jm));
    table_checks(&m, jm);

    char *text = pn_alloc(65536);
    char *copy = pn_alloc(65536);
    int bad = 0, capped = 0;
    double t0 = pn_time_ms();
    for (int i = 0; i < N_ANSWER; i++) {
        const char *p = PROMPT[i % 3];
        int finish = answer(&m, c, jm, p, (uint64_t)(i + 1), text, 65536);
        char what[128];
        snprintf(what, sizeof what, "%s seed %d", path, i + 1);
        /* A small model at temperature 1.0 sometimes loops until the cap. The
         * constraint's claim about such an answer is that every byte of it is
         * still the start of a value, which is what is checked; that it never
         * closes is the model's doing, not the mask's. */
        if (finish == PN_FINISH_LENGTH) {
            if (!pn_json_prefix(text, -1)) {
                char msg[512];
                snprintf(msg, sizeof msg, "capped, and not a valid prefix: %.200s", text);
                fail(what, msg);
                bad++;
            } else capped++;
            continue;
        }
        strcpy(copy, text);
        pn_json_doc d;
        int rc = pn_json_parse(&d, copy, 0);
        if (rc < 0) {
            char msg[512];
            snprintf(msg, sizeof msg, "json.c will not parse it: %.200s", text);
            fail(what, msg);
            bad++;
        } else if (!pn_json_valid(text, -1)) {
            char msg[512];
            snprintf(msg, sizeof msg, "parses, but there is something outside the value: %.200s", text);
            fail(what, msg);
            bad++;
        }
        pn_json_free(&d);
        if (i == 0) printf("     first answer: %.120s\n", text);
    }
    if (!bad)
        printf("ok   %s: %d answers at temperature 1.0, all valid JSON, %d capped mid-value (%.1f s)\n",
               path, N_ANSWER, capped, (pn_time_ms() - t0) / 1000.0);

    free(text); free(copy);
    pn_json_mode_free(jm);
    pn_ctx_free(c);
    pn_model_free(&m);
}

/* -------------------------------------------------------------- the cost -- */

/* Sixty-four decode steps each way, on the same prompt at temperature 0, so
 * the only difference between the two runs is the mask. `toks` (may be NULL)
 * gets what was generated, which is what the isolated timing replays. */
static double run64(pn_model *m, pn_ctx *c, pn_json_mode *jm, int *steps,
                    int32_t *keep) {
    pn_sampler_cfg sc = { .temperature = 0.0f, .top_p = 1.0f, .repeat_penalty = 1.0f };
    pn_chat *ch = pn_chat_new(m->chat_id);
    pn_chat_add(ch, "user", "List twenty fruits with their colours as JSON");
    int32_t *toks = pn_alloc((size_t)c->max_ctx * sizeof(int32_t));
    int n = pn_tok_encode(m->tok, pn_chat_render(ch, 1), m->bos_id, toks, (int)c->max_ctx);

    pn_ctx_reset(c);
    pn_sampler *s = pn_sampler_new(&sc, m->vocab);
    pn_gen *g = pn_gen_new(c, s, 64, 0);
    if (jm) pn_gen_set_json(g, jm);
    pn_gen_prompt(g, toks, n);
    int32_t tok[PN_CHUNK];
    int at = 0;
    for (;;) {
        int got = pn_gen_step(g, tok, PN_CHUNK);
        if (!got) break;
        for (int i = 0; i < got && keep; i++) keep[at++] = tok[i];
    }
    double ms = g->ms_decode;
    *steps = g->n_tokens;
    pn_gen_free(g);
    pn_sampler_free(s);
    pn_chat_free(ch);
    free(toks);
    return ms;
}

static void cost(const char *path) {
    pn_model m;
    pn_model_load(&m, path);
    pn_model_prefault(&m);
    pn_ctx *c = pn_ctx_new(&m, CTX);
    pn_json_mode *jm = pn_json_mode_new(m.tok, m.vocab, m.eos, m.n_eos);

    int32_t *seq = pn_alloc(64 * sizeof(int32_t));
    double plain = 0, json = 0;
    int np = 0, nj = 0;
    /* The min of several passes, not the mean: a decode step here is under two
     * milliseconds and every source of noise on the machine adds to it, so the
     * cleanest pass is the one closest to what the work actually costs. */
    for (int i = 0; i < 7; i++) {
        double a = run64(&m, c, NULL, &np, NULL);
        double b = run64(&m, c, jm, &nj, seq);
        if (!i) continue;                   /* the first pass warms the caches */
        if (!plain || a < plain) plain = a;
        if (!json || b < json) json = b;
    }
    printf("cost %s: %d steps %.1f ms = %.4f ms/step plain, "
           "%d steps %.1f ms = %.4f ms/step with the mask, %+.2f%%\n",
           path, np, plain, plain / np, nj, json, json / nj,
           100.0 * ((json / nj) / (plain / np) - 1.0));

    /* And the mask on its own, which is the number that does not move: the
     * same states the generation above went through, masked over and over. */
    float *scratch = pn_alloc((size_t)m.vocab * sizeof(float));
    double best = 0;
    for (int trial = 0; trial < 5; trial++) {
        double t0 = pn_time_ms();
        for (int rep = 0; rep < 20; rep++) {
            pn_json_mode_reset(jm);
            for (int i = 0; i < nj; i++) {
                pn_json_mode_mask(jm, scratch);
                pn_json_mode_accept(jm, seq[i]);
            }
        }
        double us = (pn_time_ms() - t0) * 1000.0 / (20.0 * nj);
        if (!best || us < best) best = us;
    }
    printf("     the mask alone: %.1f us per step, %.2f%% of a %.3f ms decode step\n",
           best, 100.0 * best / (plain / np * 1000.0), plain / np);

    free(scratch); free(seq);
    pn_json_mode_free(jm);
    pn_ctx_free(c);
    pn_model_free(&m);
}

int main(int argc, char **argv) {
    printf("backend: %s\n", pn_backend_name);
    unit();
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cost")) {
            if (i + 1 < argc && access(argv[i + 1], R_OK) == 0) cost(argv[++i]);
            else { printf("skip --cost: no model\n"); i++; }
            continue;
        }
        if (access(argv[i], R_OK) != 0) { printf("skip %s: not here\n", argv[i]); continue; }
        check_file(argv[i]);
    }
    printf("%s: %d failures\n", g_bad ? "FAIL" : "ok", g_bad);
    return g_bad != 0;
}
