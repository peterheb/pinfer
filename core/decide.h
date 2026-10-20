/* Decisions: a state and named questions in, a distribution over each
 * question's options out, and no token generated (core/decide.c). The
 * request is TypeSafe's System One body (docs.typesafe.ai/api): {"state",
 * "questions": {name: {"type", "instructions", "criteria"}}, "assets"}.
 * Internal to core/cli.c and core/serve.c. */
#ifndef PN_DECIDE_H
#define PN_DECIDE_H

#include "pinfer.h"
#include "json.h"
#include "chat_tools.h"

typedef struct pn_decide pn_decide;

typedef struct {
    /* Which strings are one token: the id, or -1. pn_decide_one_token is
     * the tokenizer's answer (ud is the pn_tokenizer); tests/decidecheck.c
     * passes its own, so the parser is checked with no model. */
    int32_t (*one_token)(void *ud, const char *s);
    void *ud;
    /* The command line's own: pictures given as files (--image), which go
     * at the head of the user turn before anything the state references, and
     * an asset may name a local file as {"path": ...}. The server sets
     * neither, and never reads a file a request names. */
    const char *const *images;
    int n_images;
    int allow_paths;
    /* The file's decide.recipe (m->dec.recipe): which prompt and answer
     * this request is read for. 0 is recipe 1. */
    int recipe;
} pn_decide_opts;

/* Check and render one request: strict JSON (core/json.c's pn_json_check),
 * the schema, and every case Liquid's Python would answer from a prompt it
 * was never meant to write (an unknown type taken for a choice, a noul's
 * "No: None", a duplicate key, a NUL or a lone surrogate inside a string, a
 * score outside 2 to 10 levels) refused with a sentence. NULL then, with
 * *status set to the HTTP status TypeSafe gives the same fault: 400 for a
 * broken request rule, 413 for a size limit, 422 for a malformed question. */
int32_t pn_decide_one_token(void *tok, const char *s);
pn_decide *pn_decide_new(const char *body, size_t len, const pn_decide_opts *o,
                         int *status, char *why, size_t why_n);
void pn_decide_free(pn_decide *r);

/* The pictures, in prompt order. Each is a file (path) or a data URL the
 * caller frees (url), never both; core/image.c reads either. */
int  pn_decide_images(const pn_decide *r);
void pn_decide_image(const pn_decide *r, int i, const char **path, char **url);

/* The tokens the context must hold before pn_decide_finish: one question's
 * whole prompt, or the state shared by several, with pictures' pads widened
 * to e[0..images). Returns the count n, and *held, how many of them the
 * caller forwards (n - 1 for one question, whose last token pn_decide_finish
 * runs to read the answer; n for several, and always n under recipe 2,
 * whose questions all branch from the state). -1 with why when it does not fit
 * the context (TypeSafe's max_tokens_exceeded, a 400). */
int  pn_decide_trunk(pn_decide *r, pn_model *m, const pn_image_embeds *e, int32_t *toks,
                     int cap, uint32_t *at, int *held, char *why, size_t why_n);
/* With c holding toks[0..held) and `snap` taken there when there are several
 * questions, answer every question: the last token for one, each question
 * from the snapshot for several. The context is left past the last one. */
int  pn_decide_finish(pn_decide *r, pn_ctx *c, const int32_t *toks, int n, const pn_snap *snap,
                      char *why, size_t why_n);

/* What the reference returns. Recipe 1, Liquid's system_one: {"answers",
 * "usage"}, each answer as api.py's answer() builds it, keys in its order.
 * Recipe 2, K2-Type's serve.py: {"answers", "model", "input_tokens",
 * "latency_ms"}, each answer its answer(), every number to four places. */
void pn_decide_answer(const pn_decide *r, pn_str *out);

/* Liquid's runner.py cap_pixels: a picture over 1024*1024 pixels shrunk,
 * bicubic, to int(w * s) x int(h * s), s = sqrt(1048576 / (w*h)), before
 * the processor sees it. 1 and the new size when it applies, else 0. */
int  pn_decide_cap_size(uint32_t w, uint32_t h, uint32_t *ow, uint32_t *oh);
/* The same applied in place, for a file whose decide.recipe asks for it:
 * *rgb is replaced (and the old one freed) when the picture is shrunk. */
void pn_decide_cap_picture(const pn_model *m, uint8_t **rgb, uint32_t *w, uint32_t *h);
/* One answer's value alone (--get): a noul's P(yes), a choice's pick, a
 * score's expected level. 0, or -1 when no question has that name. */
int  pn_decide_get(const pn_decide *r, const char *name, pn_str *out);
/* Question i's whole prompt after the BOS, as Liquid's prompt.py writes it,
 * with each picture as `mark` (the template check); i = -1 is the part the
 * questions share. */
int  pn_decide_questions(const pn_decide *r);
/* Recipe 2's branch for question i, the tokens after the state: <q>, its
 * instructions, each option between <opt> and </opt> (its first
 * m->dec.opt_tokens tokens), <decide>. Writes t[0..cap) and returns the
 * whole count, which is over cap when it does not fit; ends (may be NULL,
 * else q->n + 1 ints) gets the place of each </opt> and of <decide>. */
int  pn_decide_branch(const pn_decide *r, pn_model *m, int i, int32_t *t, int cap, int *ends);
void pn_decide_prompt(const pn_decide *r, int i, const char *mark, pn_str *out);

#endif
