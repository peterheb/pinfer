/* Minimal, allocation-light JSON DOM parser.
 * Parses in place over a mutable buffer: strings are unescaped into the
 * source buffer itself and NUL-terminated, so no per-string allocation.
 * Nodes live in one growable arena. Sized for request bodies
 * and multi-megabyte model metadata alike. */
#ifndef PN_JSON_H
#define PN_JSON_H

#include <stddef.h>

typedef enum {
    PNJ_NULL, PNJ_BOOL, PNJ_NUM, PNJ_STR, PNJ_ARR, PNJ_OBJ
} pn_json_kind;

typedef struct pn_json_node {
    pn_json_kind kind;
    union {
        double      num;
        int         bool_;
        const char *str;      /* NUL-terminated, points into source buffer */
    } v;
    /* children: for ARR/OBJ, indices into the arena, singly linked */
    int first, next;
    const char *key;          /* object member key, else NULL */
    int count;
    /* A number's spelling, which the double alone loses: Python's json.dumps
     * writes 1 and 1.0 differently, and a chat template that re-serialises a
     * tool's schema has to write what the client sent (core/chat_tools.c).
     * `lit` points into the source buffer and is not NUL-terminated. */
    const char *lit;
    int lit_len, num_int;     /* num_int: spelled with no '.', 'e' or 'E' */
} pn_json_node;

typedef struct pn_json_doc {
    pn_json_node *nodes;
    int n, cap;
    char *src;                /* owned if own_src */
    int own_src;
    const char *err;
} pn_json_doc;

/* RFC 8259, strictly, before a parse of input whose bytes reach a model
 * verbatim (core/decide.c): one value and nothing after it but whitespace,
 * valid UTF-8 with no byte order mark, a \u escape always four hex digits
 * and surrogates only in pairs, no \u0000 (the parser would end the string
 * there), numbers in JSON's grammar that are finite as doubles (1e400 is
 * not), and at most `max_depth` nested containers. Iterative, so a deep
 * document cannot exhaust the stack. 0 ok, else -1 with a sentence in `why`
 * naming the byte offset. pn_json_parse is lenient about all of these. */
int  pn_json_check(const char *src, size_t len, int max_depth, char *why, size_t why_n);

/* Parses `src` (mutated in place). If own_src, the doc takes ownership. */
int  pn_json_parse(pn_json_doc *d, char *src, int own_src);
void pn_json_free(pn_json_doc *d);

static inline pn_json_node *pn_json_root(pn_json_doc *d) { return d->n ? &d->nodes[0] : 0; }

pn_json_node *pn_json_get(pn_json_doc *d, pn_json_node *obj, const char *key);
pn_json_node *pn_json_at(pn_json_doc *d, pn_json_node *arr, int i);

const char *pn_json_str(pn_json_doc *d, pn_json_node *o, const char *key, const char *dflt);
double      pn_json_num(pn_json_doc *d, pn_json_node *o, const char *key, double dflt);

/* iterate children: for (int i = node->first; i >= 0; i = d->nodes[i].next) */

#endif
