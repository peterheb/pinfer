/* What core/decide.c and core/decide_set.c share: a request as pn_decide_new
 * reads it, and the parts of Liquid's prompt.py that d1-3B (recipe 1) and
 * d1-2B (recipe 3) write alike. Internal to those two files. */
#ifndef PN_DECIDE_INT_H
#define PN_DECIDE_INT_H

#include "decide.h"

#define DQ_MAX_IMAGES   16
#define DQ_MAX_DEPTH    64       /* TypeSafe: per state, instructions, criteria */
#define DQ_MAX_OPTIONS  255      /* TypeSafe: options per choice */

enum { DQ_NOUL, DQ_CHOICE, DQ_SCORE };

/* A question of recipe 1 or 2. Recipe 3's typed questions are its own
 * (core/decide_set.c). */
typedef struct {
    const char *name;
    pn_json_node *q, *crit;
    int kind, n;              /* n options: 2 for a noul */
    int32_t *ids;             /* every option's token forms, back to back */
    int *start;               /* option i's are ids[start[i] .. start[i + 1]) */
    pn_str text;              /* recipe 1: the question, up to the answer slot;
                                 recipe 2: its instructions */
    pn_str *opt;              /* recipe 2: each option's text */
    double *p;
} dq;

typedef struct {
    const char *path;         /* a file: --image, or an asset's "path" */
    pn_json_node *asset;      /* or an asset's format and data_base64 */
} dimg;

typedef struct dset dset;     /* recipe 3's questions and sets */

struct pn_decide {
    pn_json_doc d;
    pn_json_node *state;      /* NULL: the pictures are the whole state */
    pn_str state_text;
    int nq;
    dq *q;                    /* recipes 1 and 2 */
    dset *set;                /* recipe 3 */
    int ni;
    dimg img[DQ_MAX_IMAGES];
    int tokens;               /* usage.input_tokens */
    int recipe;               /* 1, 2 or 3 */
    const char *model;        /* recipe 2's "model": the file's name */
    double t0, ms;            /* recipe 2's latency_ms, parse to answers */
};

/* A request being read, and where a refusal's sentence and status go. */
typedef struct {
    const pn_decide_opts *o;
    pn_decide *r;
    int *status;
    char *why;
    size_t why_n;
} dq_ctx;

/* The sentence, the status, and -1. */
int dq_refuse(dq_ctx *x, int status, const char *fmt, ...);
/* string, object or array, nested no deeper than DQ_MAX_DEPTH: what TypeSafe
 * takes for state, instructions and every description. `name` is the
 * question's (NULL for the state), `what` the field's. */
int dq_entry_ok(dq_ctx *x, pn_json_doc *d, const pn_json_node *v, const char *name, const char *what);
/* One UTF-8 code point at *p, advancing it; 0 at the end. */
uint32_t dq_next_cp(const unsigned char **p);
/* str.isspace: Unicode White_Space and the four separators 0x1c..0x1f */
int dq_py_space(uint32_t cp);
/* str() of a value: a string as it is, an object or an array as its repr */
void dq_put_text(pn_str *s, pn_json_doc *d, pn_json_node *v);
/* a double as json.dumps writes a float */
void dq_put_num(pn_str *s, double v);

/* option_codes, then aliases: n options' codes and the token of each. The
 * labels themselves when every one, stripped, is a single letter; else A..Z
 * up to 26 options, and past 26 `scheme` 1's 00, 01, ... or 2's A..Z, AA,
 * AB, ... Each code is then made one token and distinct: a code the
 * tokenizer splits, or one already taken, gives way to the first free entry
 * of the aliases' pool. `crit` is the choice's criteria, or NULL for the
 * digits a code-read grid's values are, which are never letters. */
int dq_codes(dq_ctx *x, const char *name, pn_json_doc *d, pn_json_node *crit, int n, int scheme,
             char (*codes)[16], int32_t *tid);
/* readout_ids for a noul, a choice or a score: each option's token forms
 * that are one token, each once, option i's at ids[start[i] .. start[i +
 * 1]). A noul's yes, Yes, YES and then no, No, NO; a score's digit; a
 * choice's code and " code", with the codes in `codes`. ids has room for
 * 2n + 6 and start for n + 1; `crit` is the criteria, a choice's object. */
int dq_forms(dq_ctx *x, const char *name, int kind, pn_json_doc *d, pn_json_node *crit, int n,
             int scheme, int32_t *ids, int *start, char (*codes)[16]);
/* question_block for those three: the instructions, then a noul's "Yes:"
 * and "No:" lines when it has criteria, a choice's menu of codes or a
 * score's numbered levels, and the "Reply with ... only." line. */
void dq_block(pn_str *s, pn_json_doc *d, int kind, pn_json_node *in, pn_json_node *crit, int n,
              char (*codes)[16]);

/* Recipe 3 (core/decide_set.c), each the body of its pn_decide_* namesake
 * for a file whose decide.recipe is 3. dset_request reads the questions,
 * after pn_decide_new has read the rest of the request. */
int  dset_request(dq_ctx *x, pn_json_doc *d, pn_json_node *qs);
void dset_free(dset *s);
void dset_prompt(const pn_decide *r, int i, const char *mark, pn_str *out);
int  dset_trunk(pn_decide *r, pn_model *m, const pn_image_embeds *e, int cap, uint32_t *at,
                char *why, size_t why_n);
int  dset_finish(pn_decide *r, pn_ctx *c, char *why, size_t why_n);
void dset_answer(const pn_decide *r, pn_str *out);
int  dset_get(const pn_decide *r, const char *name, pn_str *out);
/* tests/decidecheck.c's way in: question i's slot j, its probabilities as
 * dset_finish leaves them, so the readouts can be fed what Liquid's own were
 * and checked against its answers. The option count, or -1 past the slots. */
int  dset_slot(pn_decide *r, int i, int j, double **p);

#endif
