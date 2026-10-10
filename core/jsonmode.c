/* JSON mode: the answer is one valid JSON value and nothing else.
 *
 * A grammar constraint is a per-step decision over the whole vocabulary - a
 * quarter of a million tokens here - so the only thing that may happen per
 * step is a table walk. The table is one bit per (state, token), built once
 * when the mode is turned on: set when running that token's bytes through the
 * byte automaton from that state hits nothing impossible.
 *
 * 88 states, so a row is one bit per token and the whole table is a few
 * hundred kilobytes to a few megabytes (`tests/jsoncheck`, this x86 box):
 *
 *   smollm2   49,152 tokens   0.54 MB   6.5 ms
 *   lfm2.5    64,402 tokens   0.71 MB   8.0 ms
 *   qwen3.5  248,070 tokens   2.74 MB  22.9 ms
 *
 * (and a byte and a bit per token beside it for the schema walker: 0.28 MB
 * more at Qwen3.5's vocabulary), and the walk costs 4.9 us per step on smollm2-135m, 0.33% of that model's
 * 1.49 ms decode step - the model where the share is largest, since the
 * vocabulary is fixed and the forward pass is not. Sixty-four decode steps
 * with and without the mask cannot see it: the difference between two such
 * runs on this machine is +-5% either way, which is the machine.
 *
 * The automaton is the usual JSON one: expecting a value, inside a string
 * with its escape and \uXXXX sub-states, inside a number with its six, after
 * a value, expecting a key, after a key. Two things are deliberately not in
 * the phase:
 *
 * - The depth, because a state that carried it would need 64 copies of every
 *   row. A closer is checked against `ctx` - which kind of container we are
 *   in - which *is* part of the row, and against the runtime depth.
 * - Which container each enclosing level is, beyond the innermost. A token
 *   that closes its container and then keeps going ("}," , "]}") needs the
 *   parent's kind to know what may follow, and the table cannot know it. The
 *   run reports JM_UNK there and the token goes on that row's short "maybe"
 *   list, re-run for real against the live stack once per step. There are
 *   tens of these per row, not thousands, because a token that closes and
 *   *stops* ("]", "1}", "\"x\"}") needs nothing: its own bytes decided it.
 *
 * So the mask is exact, brackets included - `[1}` is rejected, which the
 * depth counter on its own would allow.
 *
 * Three sections: the automaton, the schema walker that narrows it to one
 * JSON Schema's values (response_format json_schema), and the table and mask
 * that put both on the logits.
 */
#include "pinfer.h"
#include "json.h"
#include "schema.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ----------------------------------------------------------- automaton -- */


enum { JC_TOP = 0, JC_ARR = 1, JC_OBJ = 2, JC_UNKNOWN = 3 };

#define JM_MAX_DEPTH  64      /* nesting cap; a token that would pass it is invalid */
/* Whitespace between tokens of the structure is legal JSON in any amount, and
 * a model that would rather be writing prose finds it the nearest thing to
 * prose there is: Qwen3.5-0.8B on llmprobe's marker request, its reasoning
 * closed by the budget, wrote newlines and nothing else until the 256-token
 * cap. So an answer may not start with
 * whitespace, and a run between tokens ends at a newline and twenty spaces -
 * ten levels of two-space indent, the bound llama.cpp's json.gbnf puts on it.
 * Whitespace inside a string is the string's and is not counted. */
#define JM_WS_RUN     21
#define JM_TOKEN_OPEN 8       /* containers one token may open, so that a row is
                               * independent of the depth it is used at */


static inline int is_ws(unsigned char b) {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}
static inline int is_digit(unsigned char b) { return b >= '0' && b <= '9'; }
static inline int is_hex(unsigned char b) {
    return is_digit(b) || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

static int jm_ctx(const jm_state *s) {
    if (s->depth == 0) return s->bottom ? JC_UNKNOWN : JC_TOP;
    return ((s->kinds >> (s->depth - 1)) & 1) ? JC_OBJ : JC_ARR;
}

static int jm_push(jm_state *s, int obj) {
    if (s->depth >= s->max_depth) return JM_BAD;
    if (obj) s->kinds |= (uint64_t)1 << s->depth;
    else     s->kinds &= ~((uint64_t)1 << s->depth);
    s->depth++;
    s->phase = JP_FIRST;
    return JM_OK;
}

/* The closer has already been checked against ctx, which is only knowable at
 * a depth the run owns, so this cannot underflow. */
static int jm_pop(jm_state *s) { s->depth--; s->phase = JP_AFTER; return JM_OK; }

static int jm_start_value(jm_state *s, unsigned char b) {
    switch (b) {
    case '"': s->phase = JP_STR;   return JM_OK;
    case '-': s->phase = JP_MINUS; return JM_OK;
    case '0': s->phase = JP_ZERO;  return JM_OK;
    case '[': return jm_push(s, 0);
    case '{': return jm_push(s, 1);
    case 't': s->phase = JP_T1; return JM_OK;
    case 'f': s->phase = JP_F1; return JM_OK;
    case 'n': s->phase = JP_N1; return JM_OK;
    default:
        if (b >= '1' && b <= '9') { s->phase = JP_INT; return JM_OK; }
        return JM_BAD;
    }
}

/* One byte. A literal's letters and a string's bytes are a straight chain; a
 * number is the only construct whose end is known only from the byte after
 * it, which is then read again in JP_AFTER. */
int jm_feed(jm_state *s, unsigned char b) {
    for (;;) {
        switch (s->phase) {
        case JP_VALUE:
            if (is_ws(b)) return JM_OK;
            return jm_start_value(s, b);

        case JP_FIRST: {
            if (is_ws(b)) return JM_OK;
            int ctx = jm_ctx(s);
            if (ctx == JC_UNKNOWN) return JM_UNK;
            if (ctx == JC_OBJ) {
                if (b == '}') return jm_pop(s);
                if (b == '"') { s->phase = JP_KSTR; return JM_OK; }
                return JM_BAD;
            }
            if (ctx == JC_ARR && b == ']') return jm_pop(s);
            return jm_start_value(s, b);
        }
        case JP_KEY:
            if (is_ws(b)) return JM_OK;
            if (b == '"') { s->phase = JP_KSTR; return JM_OK; }
            return JM_BAD;
        case JP_COLON:
            if (is_ws(b)) return JM_OK;
            if (b == ':') { s->phase = JP_VALUE; return JM_OK; }
            return JM_BAD;

        case JP_AFTER: {
            if (is_ws(b)) return JM_OK;
            int ctx = jm_ctx(s);
            if (ctx == JC_UNKNOWN) return JM_UNK;
            if (ctx == JC_ARR) {
                if (b == ',') { s->phase = JP_VALUE; return JM_OK; }
                if (b == ']') return jm_pop(s);
                return JM_BAD;
            }
            if (ctx == JC_OBJ) {
                if (b == ',') { s->phase = JP_KEY; return JM_OK; }
                if (b == '}') return jm_pop(s);
                return JM_BAD;
            }
            return JM_BAD;          /* the document is complete */
        }

        /* Strings. JSON allows any code point above 0x1F unescaped, so every
         * byte of a multi-byte sequence is just a byte here. */
        case JP_STR: case JP_KSTR: {
            int key = s->phase == JP_KSTR;
            if (b == '"')  { s->phase = (uint8_t)(key ? JP_COLON : JP_AFTER); return JM_OK; }
            if (b == '\\') { s->phase = (uint8_t)(key ? JP_KESC : JP_ESC);    return JM_OK; }
            return b < 0x20 ? JM_BAD : JM_OK;
        }
        case JP_ESC: case JP_KESC: {
            int key = s->phase == JP_KESC;
            if (b == 'u') { s->phase = (uint8_t)(key ? JP_KU1 : JP_U1); return JM_OK; }
            if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' ||
                b == 'n' || b == 'r' || b == 't') {
                s->phase = (uint8_t)(key ? JP_KSTR : JP_STR);
                return JM_OK;
            }
            return JM_BAD;
        }
        case JP_U1: case JP_U2: case JP_U3:
        case JP_KU1: case JP_KU2: case JP_KU3:
            if (!is_hex(b)) return JM_BAD;
            s->phase++;
            return JM_OK;
        case JP_U4:  if (!is_hex(b)) return JM_BAD; s->phase = JP_STR;  return JM_OK;
        case JP_KU4: if (!is_hex(b)) return JM_BAD; s->phase = JP_KSTR; return JM_OK;

        /* Numbers. -0 is a number, 01 is not, and an exponent needs a digit. */
        case JP_MINUS:
            if (b == '0') { s->phase = JP_ZERO; return JM_OK; }
            if (b >= '1' && b <= '9') { s->phase = JP_INT; return JM_OK; }
            return JM_BAD;
        case JP_ZERO:
            if (b == '.') { s->phase = JP_DOT; return JM_OK; }
            if (b == 'e' || b == 'E') { s->phase = JP_E; return JM_OK; }
            s->phase = JP_AFTER; continue;
        case JP_INT:
            if (is_digit(b)) return JM_OK;
            if (b == '.') { s->phase = JP_DOT; return JM_OK; }
            if (b == 'e' || b == 'E') { s->phase = JP_E; return JM_OK; }
            s->phase = JP_AFTER; continue;
        case JP_DOT:
            if (!is_digit(b)) return JM_BAD;
            s->phase = JP_FRAC; return JM_OK;
        case JP_FRAC:
            if (is_digit(b)) return JM_OK;
            if (b == 'e' || b == 'E') { s->phase = JP_E; return JM_OK; }
            s->phase = JP_AFTER; continue;
        case JP_E:
            if (b == '+' || b == '-') { s->phase = JP_ESIGN; return JM_OK; }
            if (!is_digit(b)) return JM_BAD;
            s->phase = JP_EXP; return JM_OK;
        case JP_ESIGN:
            if (!is_digit(b)) return JM_BAD;
            s->phase = JP_EXP; return JM_OK;
        case JP_EXP:
            if (is_digit(b)) return JM_OK;
            s->phase = JP_AFTER; continue;

        /* true, false, null: the position within the word is the state */
        case JP_T1: if (b != 'r') return JM_BAD; s->phase = JP_T2; return JM_OK;
        case JP_T2: if (b != 'u') return JM_BAD; s->phase = JP_T3; return JM_OK;
        case JP_T3: if (b != 'e') return JM_BAD; s->phase = JP_AFTER; return JM_OK;
        case JP_F1: if (b != 'a') return JM_BAD; s->phase = JP_F2; return JM_OK;
        case JP_F2: if (b != 'l') return JM_BAD; s->phase = JP_F3; return JM_OK;
        case JP_F3: if (b != 's') return JM_BAD; s->phase = JP_F4; return JM_OK;
        case JP_F4: if (b != 'e') return JM_BAD; s->phase = JP_AFTER; return JM_OK;
        case JP_N1: if (b != 'u') return JM_BAD; s->phase = JP_N2; return JM_OK;
        case JP_N2: if (b != 'l') return JM_BAD; s->phase = JP_N3; return JM_OK;
        case JP_N3: if (b != 'l') return JM_BAD; s->phase = JP_AFTER; return JM_OK;
        default: return JM_BAD;
        }
    }
}

static int jm_run(jm_state *s, const unsigned char *b, int n) {
    for (int i = 0; i < n; i++) {
        int r = jm_feed(s, b[i]);
        if (r != JM_OK) return r;
    }
    return JM_OK;
}

/* A value has been written and cannot be continued: the only thing left is to
 * stop. A top-level number is complete but *can* be continued (42 -> 420), so
 * it is not this. */
static int jm_complete(const jm_state *s) { return s->depth == 0 && s->phase == JP_AFTER; }

/* ...and where EOS is a legal next token, which includes that number. */
static int jm_eos_ok(const jm_state *s) {
    return s->depth == 0 && (s->phase == JP_AFTER || s->phase == JP_ZERO ||
                             s->phase == JP_INT || s->phase == JP_FRAC ||
                             s->phase == JP_EXP);
}

static jm_state jm_start(void) {
    jm_state s;
    memset(&s, 0, sizeof s);
    s.phase = JP_VALUE;
    s.max_depth = JM_MAX_DEPTH;
    return s;
}

int pn_json_valid(const char *text, int len) {
    jm_state s = jm_start();
    if (len < 0) len = (int)strlen(text);
    if (jm_run(&s, (const unsigned char *)text, len) != JM_OK) return 0;
    return jm_eos_ok(&s);
}

/* Whether the text could still become a value: every byte accepted, whether
 * or not the value has closed. What a generation cut off by a token cap can
 * still claim. */
int pn_json_prefix(const char *text, int len) {
    jm_state s = jm_start();
    if (len < 0) len = (int)strlen(text);
    return jm_run(&s, (const unsigned char *)text, len) == JM_OK;
}
/* -------------------------------------------------------------- schema -- */
/*
 * response_format json_schema: the value has to be the schema's, not just
 * JSON. A schema has no fixed number of states - a property name, an enum
 * value, how many items an array has had - so it cannot be a table. It is a
 * second, byte-level walker that runs behind the table: the table throws out
 * everything that is not JSON at all, and the walker is asked only about the
 * tokens left, and of those only the ones whose first byte it would take.
 * Inside a string the schema says nothing about, the tokens that cannot end
 * the string are not asked at all (`plain`, below). Table and walker
 * together cost 40 us a step on SmolLM2's 49k tokens and 204 us on
 * Qwen3.5's 248k, 2.7% of Qwen3.5-0.8B's 7.4 ms step on this x86 box
 * (`tests/jsoncheck --cost`, its "with a schema" line, which counts clearing
 * the logits too); the table alone is 4.5 and 22 us.
 *
 * The walker is a stack of frames, one per container the schema describes,
 * plus one for the value being written. A value the schema does not describe
 * further (a free string, a number, an object with no `properties`) is run
 * through the generic automaton above, and ends where that automaton could
 * stop and the next byte could not continue it - the number rule again.
 *
 * Enforced: type (one or a list), enum, const, properties, required,
 * additionalProperties (false, true or a schema), items, minItems, maxItems,
 * and anyOf/oneOf whose branches start with different bytes - Pydantic's
 * Optional[T], anyOf [T, null], is the usual one - which is chosen at the
 * value's first byte and needs no determinisation.
 * An enum value and a property name are matched against their compact
 * spellings, so each has exactly one: `"a"` and not `"a"`, `1.5` and not
 * `1.50`. Anything else ($ref, pattern, minLength, a union whose branches
 * could start alike...) is reported back
 * to the caller and that part of the value is held to plain JSON only.
 *
 * The one invariant: the walker never takes a byte it cannot finish from. A
 * required property is reachable because `}` is refused until it is written;
 * `,` is refused when no key is left to write; an enum is a set of complete
 * values, so any prefix of one has an end. A dead end would leave the mask
 * nothing to allow.
 */


enum { SF_VALUE, SF_LEAF, SF_ENUM, SF_OBJ, SF_ARR };
enum { OB_FIRST, OB_KEY, OB_INKEY, OB_COLON, OB_AFTER };
enum { AR_FIRST, AR_VALUE, AR_AFTER };


static int sc_new_node(sc_schema *s) {
    if (s->n_nodes == s->cap_nodes) {
        s->cap_nodes = s->cap_nodes ? s->cap_nodes * 2 : 16;
        s->nodes = realloc(s->nodes, (size_t)s->cap_nodes * sizeof *s->nodes);
        if (!s->nodes) pn_die("out of memory compiling a JSON schema");
    }
    sc_node *n = &s->nodes[s->n_nodes];
    memset(n, 0, sizeof *n);
    n->types = JT_ANY; n->n_enum = -1; n->extra = -1; n->items = -1;
    n->max_items = UINT32_MAX;
    return s->n_nodes++;
}

static void sc_put(sc_schema *s, const char *b, size_t n) {
    if (s->n_bytes + n > s->cap_bytes) {
        while (s->n_bytes + n > s->cap_bytes) s->cap_bytes = s->cap_bytes ? s->cap_bytes * 2 : 256;
        s->bytes = realloc(s->bytes, s->cap_bytes);
        if (!s->bytes) pn_die("out of memory compiling a JSON schema");
    }
    memcpy(s->bytes + s->n_bytes, b, n);
    s->n_bytes += n;
}

static void sc_put_str(sc_schema *s, const char *str) {
    sc_put(s, "\"", 1);
    for (const unsigned char *p = (const unsigned char *)str; *p; p++) {
        char e[8];
        switch (*p) {
        case '"':  sc_put(s, "\\\"", 2); break;
        case '\\': sc_put(s, "\\\\", 2); break;
        case '\b': sc_put(s, "\\b", 2);  break;
        case '\f': sc_put(s, "\\f", 2);  break;
        case '\n': sc_put(s, "\\n", 2);  break;
        case '\r': sc_put(s, "\\r", 2);  break;
        case '\t': sc_put(s, "\\t", 2);  break;
        default:
            if (*p < 0x20) { snprintf(e, sizeof e, "\\u%04x", *p); sc_put(s, e, 6); }
            else sc_put(s, (const char *)p, 1);
        }
    }
    sc_put(s, "\"", 1);
}

/* A value's one spelling: compact, members in the order given, and a number
 * in the fewest digits that read back as the same double. */
static void sc_put_value(sc_schema *s, pn_json_doc *d, pn_json_node *n) {
    char num[40];
    switch (n->kind) {
    case PNJ_NULL: sc_put(s, "null", 4); break;
    case PNJ_BOOL: n->v.bool_ ? sc_put(s, "true", 4) : sc_put(s, "false", 5); break;
    case PNJ_NUM:
        for (int prec = 15; prec <= 17; prec++) {
            snprintf(num, sizeof num, "%.*g", prec, n->v.num);
            if (strtod(num, NULL) == n->v.num) break;
        }
        sc_put(s, num, strlen(num));
        break;
    case PNJ_STR: sc_put_str(s, n->v.str); break;
    case PNJ_ARR: case PNJ_OBJ: {
        int obj = n->kind == PNJ_OBJ, k = 0;
        sc_put(s, obj ? "{" : "[", 1);
        for (int i = n->first; i >= 0; i = d->nodes[i].next, k++) {
            if (k) sc_put(s, ",", 1);
            if (obj) { sc_put_str(s, d->nodes[i].key ? d->nodes[i].key : ""); sc_put(s, ":", 1); }
            sc_put_value(s, d, &d->nodes[i]);
        }
        sc_put(s, obj ? "}" : "]", 1);
        break;
    }
    }
}

/* Spell a value (or, with key set, a property name) as the next literal. */
static int sc_lit(sc_schema *s, pn_json_doc *d, pn_json_node *v, const char *key, int32_t node) {
    if (s->n_lits == s->cap_lits) {
        s->cap_lits = s->cap_lits ? s->cap_lits * 2 : 16;
        s->lit_off = realloc(s->lit_off, (size_t)s->cap_lits * sizeof *s->lit_off);
        s->lit_len = realloc(s->lit_len, (size_t)s->cap_lits * sizeof *s->lit_len);
        s->lit_node = realloc(s->lit_node, (size_t)s->cap_lits * sizeof *s->lit_node);
        if (!s->lit_off || !s->lit_len || !s->lit_node) pn_die("out of memory compiling a JSON schema");
    }
    size_t at = s->n_bytes;
    if (key) sc_put_str(s, key); else sc_put_value(s, d, v);
    s->lit_off[s->n_lits] = (uint32_t)at;
    s->lit_len[s->n_lits] = (uint32_t)(s->n_bytes - at);
    s->lit_node[s->n_lits] = node;
    return s->n_lits++;
}

static const sc_schema *g_sort_sc;     /* qsort has no context argument */
static int sc_lit_cmp(const void *a, const void *b) {
    const sc_schema *s = g_sort_sc;
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    uint32_t lx = s->lit_len[x], ly = s->lit_len[y];
    int c = memcmp(s->bytes + s->lit_off[x], s->bytes + s->lit_off[y], lx < ly ? lx : ly);
    return c ? c : (lx > ly) - (lx < ly);
}

/* Sorted, the values that agree with what has been written so far are always
 * one run, so a range is the whole of an enum's state, however long it is. */
static void sc_sort_lits(sc_schema *s, int32_t first, int32_t n) {
    uint32_t *idx = pn_alloc((size_t)n * sizeof *idx), *off = pn_alloc((size_t)n * sizeof *off);
    uint32_t *len = pn_alloc((size_t)n * sizeof *len);
    for (int32_t i = 0; i < n; i++) idx[i] = (uint32_t)(first + i);
    g_sort_sc = s;
    qsort(idx, (size_t)n, sizeof *idx, sc_lit_cmp);
    for (int32_t i = 0; i < n; i++) { off[i] = s->lit_off[idx[i]]; len[i] = s->lit_len[idx[i]]; }
    memcpy(s->lit_off + first, off, (size_t)n * sizeof *off);
    memcpy(s->lit_len + first, len, (size_t)n * sizeof *len);
    free(idx); free(off); free(len);
}

static uint8_t sc_type_bits(const char *t) {
    if (!strcmp(t, "null"))    return JT_NULL;
    if (!strcmp(t, "boolean")) return JT_BOOL;
    if (!strcmp(t, "integer")) return JT_INT;
    if (!strcmp(t, "number"))  return JT_INT | JT_NUM;
    if (!strcmp(t, "string"))  return JT_STR;
    if (!strcmp(t, "array"))   return JT_ARR;
    if (!strcmp(t, "object"))  return JT_OBJ;
    return 0;
}

/* Words a schema may carry that say nothing about which values are valid.
 * `format` is one: draft 2020-12 makes it an annotation unless a validator
 * opts in. Definitions are inert until a $ref uses them, and $ref is not. */
static int sc_annotation(const char *k) {
    static const char *const words[] = {
        "title", "description", "default", "examples", "$schema", "$id",
        "$comment", "deprecated", "readOnly", "writeOnly", "format",
        "$defs", "definitions",
    };
    for (size_t i = 0; i < sizeof words / sizeof words[0]; i++)
        if (!strcmp(k, words[i])) return 1;
    return 0;
}

static uint8_t sc_type_of(unsigned char b);

/* The kinds of value a node's first byte can say it is. A digit or a minus
 * starts an integer and a number alike, so the two are one kind here. */
static uint8_t sc_first(const sc_schema *s, int32_t id) {
    const sc_node *n = &s->nodes[id];
    uint8_t m = 0;
    if (n->n_enum > 0)
        for (int32_t i = 0; i < n->n_enum; i++)
            m |= sc_type_of((unsigned char)s->bytes[s->lit_off[n->enum0 + i]]);
    else if (n->n_alt > 0)
        for (int32_t i = 0; i < n->n_alt; i++) m |= sc_first(s, s->alts[n->alt0 + i]);
    else
        m = n->types;
    if (m & (JT_INT | JT_NUM)) m |= JT_INT | JT_NUM;
    return m;
}

/* anyOf/oneOf: the branches, each compiled, kept only when no two of them
 * can start with the same byte. Returns 0 when they can. */
static int sc_union(sc_schema *s, pn_json_doc *d, pn_json_node *alt, int32_t id, int depth) {
    int32_t br[16];
    int nb = 0;
    uint8_t seen = 0;
    for (int j = alt->first; j >= 0; j = d->nodes[j].next) {
        if (nb == 16) return 0;
        br[nb++] = sc_compile(s, d, &d->nodes[j], depth + 1);
    }
    for (int i = 0; i < nb; i++) {
        uint8_t m = sc_first(s, br[i]);
        if (m & seen) return 0;
        seen |= m;
    }
    if (!nb) return 0;
    if (s->n_alts + nb > s->cap_alts) {
        while (s->n_alts + nb > s->cap_alts) s->cap_alts = s->cap_alts ? s->cap_alts * 2 : 16;
        s->alts = realloc(s->alts, (size_t)s->cap_alts * sizeof *s->alts);
        if (!s->alts) pn_die("out of memory compiling a JSON schema");
    }
    memcpy(s->alts + s->n_alts, br, (size_t)nb * sizeof *br);
    s->nodes[id].alt0 = s->n_alts;
    s->nodes[id].n_alt = nb;
    s->n_alts += nb;
    return 1;
}

int32_t sc_compile(sc_schema *s, pn_json_doc *d, pn_json_node *n, int depth) {
    int32_t id = sc_new_node(s);
    if (!n || n->kind != PNJ_OBJ) return id;           /* true, {}: anything */
    if (depth >= SC_MAX_DEPTH) { if (!s->ignored) s->ignored = "nesting"; return id; }

    pn_json_node *props = NULL, *req = NULL, *addl = NULL, *items = NULL, *alt = NULL;
    uint8_t types = 0;
    int32_t n_enum = -1, enum0 = s->n_lits;
    uint32_t min_items = 0, max_items = UINT32_MAX;
    for (int i = n->first; i >= 0; i = d->nodes[i].next) {
        pn_json_node *v = &d->nodes[i];
        const char *k = v->key ? v->key : "";
        if (!strcmp(k, "type")) {
            if (v->kind == PNJ_STR) types |= sc_type_bits(v->v.str);
            else if (v->kind == PNJ_ARR)
                for (int j = v->first; j >= 0; j = d->nodes[j].next)
                    if (d->nodes[j].kind == PNJ_STR) types |= sc_type_bits(d->nodes[j].v.str);
        } else if (!strcmp(k, "enum") && v->kind == PNJ_ARR) {
            enum0 = s->n_lits;
            n_enum = 0;
            for (int j = v->first; j >= 0; j = d->nodes[j].next, n_enum++)
                sc_lit(s, d, &d->nodes[j], NULL, -1);
        } else if (!strcmp(k, "const")) {
            enum0 = s->n_lits;
            sc_lit(s, d, v, NULL, -1);
            n_enum = 1;
        } else if (!strcmp(k, "properties") && v->kind == PNJ_OBJ) props = v;
        else if (!strcmp(k, "required") && v->kind == PNJ_ARR) req = v;
        else if (!strcmp(k, "additionalProperties")) addl = v;
        else if (!strcmp(k, "items") && v->kind == PNJ_OBJ) items = v;
        else if ((!strcmp(k, "anyOf") || !strcmp(k, "oneOf")) && v->kind == PNJ_ARR) alt = v;
        else if (!strcmp(k, "minItems") && v->kind == PNJ_NUM && v->v.num >= 0) min_items = (uint32_t)v->v.num;
        else if (!strcmp(k, "maxItems") && v->kind == PNJ_NUM && v->v.num >= 0) max_items = (uint32_t)v->v.num;
        else if (!sc_annotation(k) && !s->ignored) s->ignored = k;
    }
    /* an enum outranks the type: its values are what they are, and a type
     * that contradicts one would leave nothing to write */
    if (n_enum > 0) {
        sc_sort_lits(s, enum0, n_enum);
        s->nodes[id].n_enum = n_enum;
        s->nodes[id].enum0 = enum0;
        return id;
    }
    /* a union is its branches; what else the node says is theirs to say */
    if (alt) {
        if (sc_union(s, d, alt, id, depth)) return id;
        if (!s->ignored) s->ignored = "anyOf";
    }
    if (types) s->nodes[id].types = types;

    /* Members are walked when the schema names any, requires any, or says
     * which others may appear; an object it says nothing about is plain JSON.
     * A missing additionalProperties allows anything, which is the standard's
     * default and not strict mode's, where it is always false. */
    int32_t extra = -1;
    if (addl && addl->kind == PNJ_OBJ) extra = sc_compile(s, d, addl, depth + 1);
    else if (!addl || addl->kind != PNJ_BOOL || addl->v.bool_) extra = s->any;
    if (props || req || extra != s->any) {
        const char *name[SC_MAX_PROPS];
        int32_t child[SC_MAX_PROPS];
        int np = 0;
        if (props)
            for (int i = props->first; i >= 0; i = d->nodes[i].next) {
                if (np == SC_MAX_PROPS) { if (!s->ignored) s->ignored = "properties"; break; }
                name[np] = d->nodes[i].key ? d->nodes[i].key : "";
                child[np++] = sc_compile(s, d, &d->nodes[i], depth + 1);
            }
        uint64_t required = 0;
        for (int j = req ? req->first : -1; j >= 0; j = d->nodes[j].next) {
            if (d->nodes[j].kind != PNJ_STR) continue;
            int i = 0;
            while (i < np && strcmp(name[i], d->nodes[j].v.str)) i++;
            /* Required and not described: it takes the schema any other
             * member would. Where no other member may appear it could never
             * be written, and is left out rather than made a dead end. */
            if (i == np) {
                if (extra < 0 || np == SC_MAX_PROPS) { if (!s->ignored) s->ignored = "required"; continue; }
                name[np] = d->nodes[j].v.str;
                child[np++] = extra;
            }
            required |= (uint64_t)1 << i;
        }
        /* the children's own literals are behind them now, so the keys are
         * spelled last, as one run */
        int32_t prop0 = s->n_lits;
        for (int i = 0; i < np; i++) sc_lit(s, d, NULL, name[i], child[i]);
        sc_node *o = &s->nodes[id];
        o->obj = 1; o->n_props = np; o->prop0 = prop0;
        o->required = required; o->extra = extra;
    }
    if (items || min_items || max_items != UINT32_MAX) {
        int32_t it = items ? sc_compile(s, d, items, depth + 1) : s->any;
        sc_node *a = &s->nodes[id];
        a->items = it; a->min_items = min_items; a->max_items = max_items;
    }
    return id;
}

void sc_free(sc_schema *s) {
    if (!s) return;
    free(s->nodes); free(s->bytes); free(s->lit_off); free(s->lit_len); free(s->lit_node);
    free(s->alts);
    free(s);
}

/* The bit a value's first byte says it is, before the rest is written. */
static uint8_t sc_type_of(unsigned char b) {
    switch (b) {
    case '"': return JT_STR;
    case '{': return JT_OBJ;
    case '[': return JT_ARR;
    case 't': case 'f': return JT_BOOL;
    case 'n': return JT_NULL;
    default:  return b == '-' || is_digit(b) ? JT_INT | JT_NUM : 0;
    }
}

static int sc_push(sc_state *st, int32_t node) {
    if (st->sp + 1 >= SC_STACK) return JM_BAD;
    sc_frame *f = &st->f[++st->sp];
    memset(f, 0, sizeof *f);
    f->kind = SF_VALUE;
    f->node = node;
    return JM_OK;
}

static uint64_t sc_all(const sc_node *n) {
    return n->n_props >= 64 ? ~(uint64_t)0 : ((uint64_t)1 << n->n_props) - 1;
}

/* One byte. A frame that finishes on a byte pops and returns; one that can
 * only tell it has finished from the byte after it (a number, an enum value
 * that is a prefix of another) pops and hands that byte to its parent. The
 * state may be left changed by a byte that fails, so callers feed a copy. */
int sc_feed(const sc_schema *sc, sc_state *st, unsigned char b) {
    for (;;) {
        if (st->sp < 0) return is_ws(b) ? JM_OK : JM_BAD;
        sc_frame *f = &st->f[st->sp];
        const sc_node *n = &sc->nodes[f->node];
        switch (f->kind) {
        case SF_VALUE:
            if (is_ws(b)) return JM_OK;
            if (n->n_alt > 0) {
                /* the one branch this first byte can start */
                int32_t pick = -1;
                for (int32_t i = 0; i < n->n_alt && pick < 0; i++)
                    if (sc_first(sc, sc->alts[n->alt0 + i]) & sc_type_of(b))
                        pick = sc->alts[n->alt0 + i];
                if (pick < 0) return JM_BAD;
                f->node = pick;
                continue;
            }
            if (n->n_enum > 0) {
                f->kind = SF_ENUM; f->pos = 0;
                f->lo = (uint32_t)n->enum0; f->hi = (uint32_t)(n->enum0 + n->n_enum);
                continue;
            }
            if (!(n->types & sc_type_of(b))) return JM_BAD;
            if (b == '{' && n->obj) { f->kind = SF_OBJ; f->phase = OB_FIRST; return JM_OK; }
            if (b == '[' && n->items >= 0) { f->kind = SF_ARR; f->phase = AR_FIRST; return JM_OK; }
            f->kind = SF_LEAF;
            f->g = jm_start();
            f->int_only = (n->types & (JT_INT | JT_NUM)) == JT_INT;
            continue;

        case SF_LEAF: {
            if (f->int_only && (b == '.' || b == 'e' || b == 'E')
                && f->g.phase >= JP_MINUS && f->g.phase <= JP_EXP) return JM_BAD;
            jm_state t = f->g;
            if (jm_feed(&t, b) == JM_OK) { f->g = t; return JM_OK; }
            if (!jm_eos_ok(&f->g)) return JM_BAD;
            st->sp--;
            continue;
        }

        case SF_ENUM: {
            uint32_t a = f->hi, z = f->hi;
            for (uint32_t i = f->lo; i < f->hi; i++) {
                if (sc->lit_len[i] > f->pos
                    && (unsigned char)sc->bytes[sc->lit_off[i] + f->pos] == b) {
                    if (a == f->hi) a = i;
                    z = i + 1;
                }
            }
            if (a < z) { f->lo = a; f->hi = z; f->pos++; return JM_OK; }
            /* sorted, a value written whole is the first of its run */
            if (sc->lit_len[f->lo] != f->pos) return JM_BAD;
            st->sp--;
            continue;
        }

        case SF_OBJ:
            switch (f->phase) {
            case OB_FIRST: case OB_KEY:
                if (is_ws(b)) return JM_OK;
                if (b == '}' && f->phase == OB_FIRST) goto close_obj;
                if (b != '"') return JM_BAD;
                f->alive = sc_all(n) & ~f->seen;
                if (!f->alive && n->extra < 0) return JM_BAD;
                f->phase = OB_INKEY;
                f->pos = 1;                         /* every key's '"' */
                f->g = jm_start();
                jm_feed(&f->g, '"');                /* a key no property spells */
                return JM_OK;
            case OB_INKEY: {
                uint64_t alive = 0;
                int done = -1;
                for (int i = 0; i < n->n_props; i++) {
                    if (!((f->alive >> i) & 1)) continue;
                    uint32_t li = (uint32_t)(n->prop0 + i);
                    if (sc->lit_len[li] <= f->pos
                        || (unsigned char)sc->bytes[sc->lit_off[li] + f->pos] != b) continue;
                    alive |= (uint64_t)1 << i;
                    if (sc->lit_len[li] == f->pos + 1) done = i;
                }
                jm_state t = f->g;
                int free_ok = n->extra >= 0 && jm_feed(&t, b) == JM_OK;
                if (done >= 0) { f->prop = done; f->phase = OB_COLON; return JM_OK; }
                if (free_ok && t.phase == JP_AFTER) { f->prop = -1; f->phase = OB_COLON; return JM_OK; }
                if (!alive && !free_ok) return JM_BAD;
                f->alive = alive; f->g = t; f->pos++;
                return JM_OK;
            }
            case OB_COLON: {
                if (is_ws(b)) return JM_OK;
                if (b != ':') return JM_BAD;
                int32_t child = n->extra;
                if (f->prop >= 0) {
                    f->seen |= (uint64_t)1 << f->prop;
                    child = sc->lit_node[n->prop0 + f->prop];
                }
                f->phase = OB_AFTER;                /* where the member's value returns */
                return sc_push(st, child);
            }
            case OB_AFTER:
                if (is_ws(b)) return JM_OK;
                if (b == ',') {
                    if (!(sc_all(n) & ~f->seen) && n->extra < 0) return JM_BAD;
                    f->phase = OB_KEY;
                    return JM_OK;
                }
                if (b == '}') goto close_obj;
                return JM_BAD;
            }
            return JM_BAD;
        close_obj:
            if ((f->seen & n->required) != n->required) return JM_BAD;
            st->sp--;
            return JM_OK;

        case SF_ARR:
            if (is_ws(b)) return JM_OK;
            switch (f->phase) {
            case AR_FIRST:
                if (b == ']') {
                    if (n->min_items > 0) return JM_BAD;
                    st->sp--;
                    return JM_OK;
                }
                if (n->max_items == 0) return JM_BAD;
                /* anything else starts the first item */
                /* fall through */
            case AR_VALUE:
                f->phase = AR_AFTER;                /* where the item returns */
                f->count++;
                if (sc_push(st, n->items) != JM_OK) return JM_BAD;
                continue;
            case AR_AFTER:
                if (b == ',') {
                    if (f->count >= n->max_items) return JM_BAD;
                    f->phase = AR_VALUE;
                    return JM_OK;
                }
                if (b == ']') {
                    if (f->count < n->min_items) return JM_BAD;
                    st->sp--;
                    return JM_OK;
                }
                return JM_BAD;
            }
            return JM_BAD;
        }
        return JM_BAD;
    }
}

/* Whether these bytes could come next. Only the live frames are copied: the
 * check runs for thousands of tokens a step and the stack is mostly empty. */
static int sc_try(const sc_schema *sc, const sc_state *st, const unsigned char *b, int n,
                  sc_state *out) {
    sc_state t;
    t.sp = st->sp;
    if (st->sp >= 0) memcpy(t.f, st->f, (size_t)(st->sp + 1) * sizeof t.f[0]);
    for (int i = 0; i < n; i++)
        if (sc_feed(sc, &t, b[i]) != JM_OK) return 0;
    if (out) {
        out->sp = t.sp;
        if (t.sp >= 0) memcpy(out->f, t.f, (size_t)(t.sp + 1) * sizeof t.f[0]);
    }
    return 1;
}

/* The schema's value is whole: what is open could stop here. */
int sc_eos_ok(const sc_schema *sc, const sc_state *st) {
    if (st->sp < 0) return 1;
    if (st->sp > 0) return 0;
    const sc_frame *f = &st->f[0];
    if (f->kind == SF_LEAF) return jm_eos_ok(&f->g);
    if (f->kind == SF_ENUM) return sc->lit_len[f->lo] == f->pos;
    return 0;
}

void sc_reset(const sc_schema *sc, sc_state *st, int32_t root) {
    (void)sc;
    st->sp = -1;
    sc_push(st, root);
}

int sc_in_string(const sc_schema *sc, const sc_state *st) {
    if (st->sp < 0) return 0;
    const sc_frame *f = &st->f[st->sp];
    switch (f->kind) {
    case SF_LEAF: return f->g.phase >= JP_STR && f->g.phase <= JP_KU4;
    case SF_OBJ:  return f->phase == OB_INKEY;
    /* an enum value is its one spelling, spaces and all, until it is whole */
    case SF_ENUM: return f->pos > 0 && sc->lit_len[f->lo] != f->pos;
    default:      return 0;
    }
}

/* The next byte opens a key: an object has just opened, or a ',' inside one
 * was written. Gemma 4 writes a nested object's keys bare, and its caller
 * supplies the quote this byte would have been. */
int sc_key_next(const sc_state *st) {
    if (st->sp < 0) return 0;
    const sc_frame *f = &st->f[st->sp];
    if (f->kind == SF_OBJ) return f->phase == OB_FIRST || f->phase == OB_KEY;
    if (f->kind == SF_LEAF)
        return f->g.phase == JP_KEY || (f->g.phase == JP_FIRST && jm_ctx(&f->g) == JC_OBJ);
    return 0;
}

/* A key of an object no schema walks, about to start or being written. */
int sc_free_key(const sc_state *st) {
    const sc_frame *f = st->sp >= 0 ? &st->f[st->sp] : NULL;
    if (!f || f->kind != SF_LEAF) return 0;
    return f->g.phase == JP_KEY || f->g.phase == JP_KSTR
        || (f->g.phase == JP_FIRST && jm_ctx(&f->g) == JC_OBJ);
}

int sc_free_string(const sc_state *st) {
    const sc_frame *top = st->sp >= 0 ? &st->f[st->sp] : NULL;
    return top && top->kind == SF_LEAF && (top->g.phase == JP_STR || top->g.phase == JP_KSTR);
}


/* --------------------------------------------------------------- table -- */

struct pn_json_mode {
    pn_tokenizer *tok;
    uint32_t vocab, words;        /* words: uint64s per row */
    uint64_t *bits;               /* [n_rows][words] */
    /* (phase, ctx) -> row, or -1. Four wide, although a live state's ctx is
     * never JC_UNKNOWN - that is what a table run reports, not something the
     * real stack can be - so that the lookup is in bounds by construction and
     * an unknown falls into the same per-token path as an unbuilt row. */
    int16_t   sid[JP_NPHASE][4];
    int       n_rows;
    int32_t **maybe;              /* per row: the tokens only the live stack decides */
    int32_t  *n_maybe;
    int32_t   max_maybe, n_maybe_all;
    int32_t   eos[PN_MAX_EOS];
    uint32_t  n_eos;
    float    *save;               /* logits held back across the mask walk */
    jm_state  st;
    /* What the schema walker needs of each token without decoding it: its
     * first byte, and whether it is `plain` - no quote, backslash or control
     * byte, so that inside a string it is a run of string bytes and nothing
     * else. */
    uint8_t  *first;
    uint64_t *plain;
    int       ws_run;             /* structural whitespace just written */
    sc_schema *sc;                /* NULL: any JSON value */
    int32_t   sc_root;
    sc_state  sst;
    size_t    bytes;
    double    build_ms;
};

/* A key is only ever read inside an object, and only an array or an object
 * has a closer, so those rows are never asked for. Everything else can happen
 * at the top level, in an array and in an object alike. */
static int reachable(int phase, int ctx) {
    if (phase == JP_KEY || phase == JP_COLON || (phase >= JP_KSTR && phase <= JP_KU4))
        return ctx == JC_OBJ;
    if (phase == JP_FIRST) return ctx != JC_TOP;
    return 1;
}

static jm_state row_start(int phase, int ctx) {
    jm_state s;
    memset(&s, 0, sizeof s);
    s.phase = (uint8_t)phase;
    if (ctx != JC_TOP) {
        s.depth = s.bottom = 1;
        if (ctx == JC_OBJ) s.kinds = 1;
    }
    s.max_depth = (uint8_t)(s.bottom + JM_TOKEN_OPEN);
    return s;
}

static inline void bit_set(uint64_t *w, uint32_t i) { w[i >> 6] |= (uint64_t)1 << (i & 63); }

pn_json_mode *pn_json_mode_new(pn_tokenizer *tok, uint32_t vocab,
                               const int32_t *eos, uint32_t n_eos) {
    double t0 = pn_time_ms();
    pn_json_mode *jm = pn_alloc(sizeof *jm);
    jm->tok = tok;
    /* The model's vocabulary, not the tokenizer's, because this is the width
     * of the logit vector the mask writes over. An id past the tokenizer's
     * end has no bytes and so is never valid. */
    jm->vocab = vocab;
    jm->words = (jm->vocab + 63) / 64;
    jm->n_eos = n_eos > PN_MAX_EOS ? PN_MAX_EOS : n_eos;
    for (uint32_t i = 0; i < jm->n_eos; i++) jm->eos[i] = eos[i];

    int n = 0;
    for (int p = 0; p < JP_NPHASE; p++)
        for (int c = 0; c < 4; c++)
            jm->sid[p][c] = (c < 3 && reachable(p, c)) ? (int16_t)n++ : -1;
    jm->n_rows = n;
    jm->bits = pn_alloc((size_t)n * jm->words * sizeof(uint64_t));
    jm->maybe = pn_alloc((size_t)n * sizeof *jm->maybe);
    jm->n_maybe = pn_alloc((size_t)n * sizeof *jm->n_maybe);
    int32_t *cap = pn_alloc((size_t)n * sizeof *cap);

    jm_state *starts = pn_alloc((size_t)n * sizeof *starts);
    for (int p = 0; p < JP_NPHASE; p++)
        for (int c = 0; c < 3; c++)
            if (jm->sid[p][c] >= 0) starts[jm->sid[p][c]] = row_start(p, c);

    /* Which rows a byte can even start in. Most of the vocabulary begins with
     * a letter, which only a string or a literal will take, so this is what
     * makes the build a scan of a few rows per token instead of all of them. */
    int16_t (*byte_rows)[JP_NPHASE * 3] = pn_alloc(256 * sizeof *byte_rows);
    int byte_n[256];
    for (int b = 0; b < 256; b++) {
        byte_n[b] = 0;
        for (int r = 0; r < n; r++) {
            jm_state s = starts[r];
            if (jm_feed(&s, (unsigned char)b) != JM_BAD)
                byte_rows[b][byte_n[b]++] = (int16_t)r;
        }
    }
    /* The four rows a token of plain text stays in, which is most tokens in
     * the state most answers spend their time in: inside a string every byte
     * above 0x1F that is not a quote or a backslash is just a byte. */
    int str_rows[4], n_str = 0;
    for (int c = 0; c < 3; c++) str_rows[n_str++] = jm->sid[JP_STR][c];
    str_rows[n_str++] = jm->sid[JP_KSTR][JC_OBJ];

    jm->first = pn_alloc(jm->vocab);
    jm->plain = pn_alloc((size_t)jm->words * sizeof(uint64_t));
    unsigned char buf[512];
    for (uint32_t v = 0; v < jm->vocab; v++) {
        /* An added token is scaffolding, never JSON, even where the file does
         * not flag it special: on Qwen3.5 <think> and <tool_call> are
         * "ordinary" added tokens, and a string that spells one would carry
         * the marker itself, which a reasoning parser reads as one. The same
         * text in ordinary tokens is data (llmprobe's "marker strings inside
         * constrained JSON are data"). An unused vocabulary slot has no bytes
         * at all, and a token of no bytes would be a step that changes
         * nothing. EOS is the mask's business, not a row's. */
        if (pn_tok_is_added(tok, (int32_t)v)) continue;
        int stop = 0;
        for (uint32_t i = 0; i < jm->n_eos; i++) stop |= jm->eos[i] == (int32_t)v;
        if (stop) continue;      /* even where the file does not flag it special */
        int len = pn_tok_decode_piece(tok, (int32_t)v, (char *)buf, (int)sizeof buf);
        if (len <= 0) continue;

        int plain = 1;
        for (int i = 0; i < len; i++)
            if (buf[i] < 0x20 || buf[i] == '"' || buf[i] == '\\') { plain = 0; break; }
        jm->first[v] = buf[0];
        if (plain) bit_set(jm->plain, v);
        if (plain)
            for (int i = 0; i < n_str; i++)
                bit_set(jm->bits + (size_t)str_rows[i] * jm->words, v);

        int nb = byte_n[buf[0]];
        const int16_t *rows = byte_rows[buf[0]];
        for (int i = 0; i < nb; i++) {
            int r = rows[i];
            if (plain && (r == str_rows[0] || r == str_rows[1] ||
                          r == str_rows[2] || r == str_rows[3])) continue;
            jm_state s = starts[r];
            int rc = jm_run(&s, buf, len);
            if (rc == JM_OK) bit_set(jm->bits + (size_t)r * jm->words, v);
            else if (rc == JM_UNK) {
                if (jm->n_maybe[r] == cap[r]) {
                    cap[r] = cap[r] ? cap[r] * 2 : 32;
                    jm->maybe[r] = realloc(jm->maybe[r], (size_t)cap[r] * sizeof(int32_t));
                    if (!jm->maybe[r]) pn_die("out of memory building the JSON table");
                }
                jm->maybe[r][jm->n_maybe[r]++] = (int32_t)v;
                if (jm->n_maybe[r] > jm->max_maybe) jm->max_maybe = jm->n_maybe[r];
                jm->n_maybe_all++;
            }
        }
    }
    /* No row may be empty: a state the mask leaves nothing valid in is a state
     * generation cannot get out of, and the sampler would pick whatever a
     * vector of -INFINITY sorts first. Every row wants something as ordinary
     * as a digit or a quote, so this is a check on the table, not on the
     * vocabulary, and it has never fired. */
    for (int r = 0; r < n; r++) {
        int live = jm->n_maybe[r];
        const uint64_t *w = jm->bits + (size_t)r * jm->words;
        for (uint32_t k = 0; k < jm->words && !live; k++) live = w[k] != 0;
        if (!live) pn_die("json mode: no token at all is valid in state %d of %d", r, n);
    }
    free(cap); free(starts); free(byte_rows);
    jm->save = pn_alloc(((size_t)jm->max_maybe + PN_MAX_EOS) * sizeof(float));
    jm->bytes = sizeof *jm + (size_t)(n + 1) * jm->words * sizeof(uint64_t)
              + (size_t)jm->n_maybe_all * sizeof(int32_t) + jm->vocab;
    jm->build_ms = pn_time_ms() - t0;
    pn_json_mode_reset(jm);
    return jm;
}

void pn_json_mode_free(pn_json_mode *jm) {
    if (!jm) return;
    for (int r = 0; r < jm->n_rows; r++) free(jm->maybe[r]);
    free(jm->maybe); free(jm->n_maybe); free(jm->bits); free(jm->save);
    free(jm->first); free(jm->plain);
    sc_free(jm->sc);
    free(jm);
}

void pn_json_mode_reset(pn_json_mode *jm) {
    jm->st = jm_start();
    jm->ws_run = 0;
    if (jm->sc) sc_reset(jm->sc, &jm->sst, jm->sc_root);
}

sc_schema *sc_new(void) {
    sc_schema *sc = pn_alloc(sizeof *sc);
    sc->any = sc_new_node(sc);
    return sc;
}

static sc_schema *sc_build(pn_json_doc *d, pn_json_node *schema, int32_t *root) {
    sc_schema *sc = sc_new();
    *root = sc_compile(sc, d, schema, 0);
    return sc;
}

/* The walker on a whole document, as pn_json_valid is the automaton on one. */
int pn_json_schema_valid(pn_json_doc *d, pn_json_node *schema, const char *text, int len) {
    if (len < 0) len = (int)strlen(text);
    if (!pn_json_valid(text, len)) return 0;
    int32_t root;
    sc_schema *sc = sc_build(d, schema, &root);
    sc_state st;
    sc_reset(sc, &st, root);
    int ok = sc_try(sc, &st, (const unsigned char *)text, len, &st) && sc_eos_ok(sc, &st);
    sc_free(sc);
    return ok;
}

const char *pn_json_schema_check(pn_json_doc *d, pn_json_node *schema) {
    int32_t root;
    sc_schema *sc = sc_build(d, schema, &root);
    const char *k = sc->ignored;
    sc_free(sc);
    return k;
}

const char *pn_json_mode_schema(pn_json_mode *jm, pn_json_doc *d, pn_json_node *schema) {
    sc_free(jm->sc);
    jm->sc = schema ? sc_build(d, schema, &jm->sc_root) : NULL;
    pn_json_mode_reset(jm);
    return jm->sc ? jm->sc->ignored : NULL;
}

size_t pn_json_mode_bytes(const pn_json_mode *jm) { return jm->bytes; }
double pn_json_mode_build_ms(const pn_json_mode *jm) { return jm->build_ms; }
int    pn_json_mode_rows(const pn_json_mode *jm) { return jm->n_rows; }
int    pn_json_mode_maybe(const pn_json_mode *jm) { return jm->n_maybe_all; }
int    pn_json_mode_done(const pn_json_mode *jm) { return jm_complete(&jm->st); }
/* The start state is the only one with a value expected at depth 0 - a comma
 * puts the next value inside a container - and the mask refuses whitespace
 * there, so no token can have been accepted while this holds. */
int    pn_json_mode_started(const pn_json_mode *jm) {
    return !(jm->st.phase == JP_VALUE && jm->st.depth == 0);
}

/* Does this token's run finish from where we actually are? For the few tokens
 * whose answer a row could not hold, and for every token in the deep-nesting
 * fallback. */
static int live_ok(pn_json_mode *jm, int32_t v) {
    unsigned char buf[512];
    int len = pn_tok_decode_piece(jm->tok, v, (char *)buf, (int)sizeof buf);
    if (len <= 0 || pn_tok_is_added(jm->tok, v)) return 0;
    jm_state s = jm->st;
    return jm_run(&s, buf, len) == JM_OK;
}

static void json_mask(pn_json_mode *jm, float *logits);
static void schema_mask(pn_json_mode *jm, float *logits);

static int in_string(const jm_state *s) {
    return s->phase >= JP_STR && s->phase <= JP_KU4;
}

void pn_json_mode_mask(pn_json_mode *jm, float *logits) {
    json_mask(jm, logits);
    if (jm->sc) schema_mask(jm, logits);
    int at_start = jm->st.phase == JP_VALUE && jm->st.depth == 0;
    if (!in_string(&jm->st) && jm->ws_run >= (at_start ? 0 : JM_WS_RUN))
        for (uint32_t v = 0; v < jm->vocab; v++)
            if (is_ws(jm->first[v])) logits[v] = -INFINITY;
}

static void json_mask(pn_json_mode *jm, float *logits) {
    const uint32_t V = jm->vocab;
    uint32_t n_save = 0;

    /* The value is written. Nothing but the stop token is allowed now, which
     * is how generation ends rather than trailing off into whitespace. */
    if (jm_complete(&jm->st)) {
        for (uint32_t i = 0; i < jm->n_eos; i++) jm->save[n_save++] = logits[jm->eos[i]];
        for (uint32_t v = 0; v < V; v++) logits[v] = -INFINITY;
        for (uint32_t i = 0; i < jm->n_eos; i++) logits[jm->eos[i]] = jm->save[i];
        return;
    }

    int row = jm->sid[jm->st.phase][jm_ctx(&jm->st)];
    /* Deeper than a row can promise: every row was built with room for
     * JM_TOKEN_OPEN opens below the cap, so past that the answer is per
     * token. That is 56 levels of nesting in, and costs a millisecond. */
    if (row < 0 || jm->st.depth + JM_TOKEN_OPEN > JM_MAX_DEPTH) {
        for (uint32_t v = 0; v < V; v++) if (!live_ok(jm, (int32_t)v)) logits[v] = -INFINITY;
        if (!jm_eos_ok(&jm->st))
            for (uint32_t i = 0; i < jm->n_eos; i++) logits[jm->eos[i]] = -INFINITY;
        return;
    }

    const int32_t *mb = jm->maybe[row];
    const int32_t n_mb = jm->n_maybe[row];
    for (int32_t i = 0; i < n_mb; i++) jm->save[n_save++] = logits[mb[i]];
    uint32_t eos_at = n_save;
    for (uint32_t i = 0; i < jm->n_eos; i++) jm->save[n_save++] = logits[jm->eos[i]];

    /* The walk. A word of the vocabulary is usually all-valid (inside a
     * string) or all-invalid (anywhere structural), and both are cheaper than
     * sixty-four separate decisions. */
    const uint64_t *w = jm->bits + (size_t)row * jm->words;
    for (uint32_t k = 0; k < jm->words; k++) {
        uint64_t m = w[k];
        if (m == ~(uint64_t)0) continue;
        float *p = logits + (size_t)k * 64;
        uint32_t lim = V - k * 64 < 64 ? V - k * 64 : 64;
        if (m == 0) { for (uint32_t i = 0; i < lim; i++) p[i] = -INFINITY; continue; }
        for (uint32_t i = 0; i < lim; i++) if (!((m >> i) & 1)) p[i] = -INFINITY;
    }

    for (int32_t i = 0; i < n_mb; i++) if (live_ok(jm, mb[i])) logits[mb[i]] = jm->save[i];
    if (jm_eos_ok(&jm->st))
        for (uint32_t i = 0; i < jm->n_eos; i++) logits[jm->eos[i]] = jm->save[eos_at + i];
}

/* The table has thrown out everything that is not JSON; of what is left, the
 * schema keeps what its walker takes. A byte the walker refuses as a token's
 * first refuses the token, which is most of them wherever the schema spells
 * out what comes next (a key, an enum value), and a plain token inside a
 * string the schema leaves free cannot change anything it tracks. */
static void schema_mask(pn_json_mode *jm, float *logits) {
    const sc_schema *sc = jm->sc;
    const sc_state *st = &jm->sst;
    uint8_t first_ok[256];
    for (int b = 0; b < 256; b++) {
        unsigned char c = (unsigned char)b;
        first_ok[b] = (uint8_t)sc_try(sc, st, &c, 1, NULL);
    }
    int free_str = sc_free_string(st);
    unsigned char buf[512];
    for (uint32_t v = 0; v < jm->vocab; v++) {
        if (logits[v] == -INFINITY) continue;
        int stop = 0;
        for (uint32_t i = 0; i < jm->n_eos; i++) stop |= jm->eos[i] == (int32_t)v;
        if (stop) continue;                   /* decided below */
        if (free_str && ((jm->plain[v >> 6] >> (v & 63)) & 1)) continue;
        if (!first_ok[jm->first[v]]) { logits[v] = -INFINITY; continue; }
        int len = pn_tok_decode_piece(jm->tok, (int32_t)v, (char *)buf, (int)sizeof buf);
        if (!sc_try(sc, st, buf, len, NULL)) logits[v] = -INFINITY;
    }
    if (!sc_eos_ok(sc, st))
        for (uint32_t i = 0; i < jm->n_eos; i++) logits[jm->eos[i]] = -INFINITY;
}

void pn_json_mode_accept(pn_json_mode *jm, int32_t tok) {
    for (uint32_t i = 0; i < jm->n_eos; i++) if (jm->eos[i] == tok) return;
    unsigned char buf[512];
    int len = pn_tok_decode_piece(jm->tok, tok, (char *)buf, (int)sizeof buf);
    if (len <= 0) return;
    jm_state s = jm->st;
    /* A token the mask did not allow can only come from a caller that sampled
     * without it; the state stays where it was rather than becoming something
     * that never happened. */
    if (jm_run(&s, buf, len) != JM_OK) return;
    if (jm->sc && !sc_try(jm->sc, &jm->sst, buf, len, &jm->sst)) return;
    for (int i = 0; i < len; i++) {            /* the run, byte by byte */
        int str = in_string(&jm->st);
        jm_feed(&jm->st, buf[i]);
        jm->ws_run = !str && is_ws(buf[i]) ? jm->ws_run + 1 : 0;
    }
}
