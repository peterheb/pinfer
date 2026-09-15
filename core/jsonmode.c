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
 * and the walk costs 4.9 us per step on smollm2-135m, 0.33% of that model's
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
 */
#include "pinfer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ----------------------------------------------------------- automaton -- */

enum {
    JP_VALUE,   /* a value must start here (document start, after ':' or ',') */
    JP_FIRST,   /* just after '[' or '{': a value or ']', a key or '}' */
    JP_KEY,     /* after ',' in an object: a key string must start */
    JP_COLON,   /* after a key */
    JP_AFTER,   /* a value just ended */
    JP_STR, JP_ESC, JP_U1, JP_U2, JP_U3, JP_U4,          /* a value string */
    JP_KSTR, JP_KESC, JP_KU1, JP_KU2, JP_KU3, JP_KU4,    /* a key string */
    JP_MINUS, JP_ZERO, JP_INT, JP_DOT, JP_FRAC, JP_E, JP_ESIGN, JP_EXP,
    JP_T1, JP_T2, JP_T3, JP_F1, JP_F2, JP_F3, JP_F4, JP_N1, JP_N2, JP_N3,
    JP_NPHASE
};

enum { JC_TOP = 0, JC_ARR = 1, JC_OBJ = 2, JC_UNKNOWN = 3 };
enum { JM_OK = 0, JM_BAD = 1, JM_UNK = 2 };

#define JM_MAX_DEPTH  64      /* nesting cap; a token that would pass it is invalid */
#define JM_TOKEN_OPEN 8       /* containers one token may open, so that a row is
                               * independent of the depth it is used at */

typedef struct {
    uint8_t  phase;
    uint8_t  depth;      /* containers open */
    uint8_t  bottom;     /* the depth the run started at: below it the stack
                          * belongs to the caller and a table run cannot see it */
    uint8_t  max_depth;
    uint64_t kinds;      /* level i: 1 object, 0 array */
} jm_state;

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
static int jm_feed(jm_state *s, unsigned char b) {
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

    unsigned char buf[512];
    for (uint32_t v = 0; v < jm->vocab; v++) {
        /* A special token is scaffolding, never JSON; an unused vocabulary
         * slot has no bytes at all, and a token of no bytes would be a step
         * that changes nothing. EOS is the mask's business, not a row's. */
        if (pn_tok_is_special(tok, (int32_t)v)) continue;
        int stop = 0;
        for (uint32_t i = 0; i < jm->n_eos; i++) stop |= jm->eos[i] == (int32_t)v;
        if (stop) continue;      /* even where the file does not flag it special */
        int len = pn_tok_decode_piece(tok, (int32_t)v, (char *)buf, (int)sizeof buf);
        if (len <= 0) continue;

        int plain = 1;
        for (int i = 0; i < len; i++)
            if (buf[i] < 0x20 || buf[i] == '"' || buf[i] == '\\') { plain = 0; break; }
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
    jm->bytes = sizeof *jm + (size_t)n * jm->words * sizeof(uint64_t)
              + (size_t)jm->n_maybe_all * sizeof(int32_t);
    jm->build_ms = pn_time_ms() - t0;
    pn_json_mode_reset(jm);
    return jm;
}

void pn_json_mode_free(pn_json_mode *jm) {
    if (!jm) return;
    for (int r = 0; r < jm->n_rows; r++) free(jm->maybe[r]);
    free(jm->maybe); free(jm->n_maybe); free(jm->bits); free(jm->save);
    free(jm);
}

void pn_json_mode_reset(pn_json_mode *jm) { jm->st = jm_start(); }

size_t pn_json_mode_bytes(const pn_json_mode *jm) { return jm->bytes; }
double pn_json_mode_build_ms(const pn_json_mode *jm) { return jm->build_ms; }
int    pn_json_mode_rows(const pn_json_mode *jm) { return jm->n_rows; }
int    pn_json_mode_maybe(const pn_json_mode *jm) { return jm->n_maybe_all; }
int    pn_json_mode_done(const pn_json_mode *jm) { return jm_complete(&jm->st); }

/* Does this token's run finish from where we actually are? For the few tokens
 * whose answer a row could not hold, and for every token in the deep-nesting
 * fallback. */
static int live_ok(pn_json_mode *jm, int32_t v) {
    unsigned char buf[512];
    int len = pn_tok_decode_piece(jm->tok, v, (char *)buf, (int)sizeof buf);
    if (len <= 0 || pn_tok_is_special(jm->tok, v)) return 0;
    jm_state s = jm->st;
    return jm_run(&s, buf, len) == JM_OK;
}

void pn_json_mode_mask(pn_json_mode *jm, float *logits) {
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

void pn_json_mode_accept(pn_json_mode *jm, int32_t tok) {
    for (uint32_t i = 0; i < jm->n_eos; i++) if (jm->eos[i] == tok) return;
    unsigned char buf[512];
    int len = pn_tok_decode_piece(jm->tok, tok, (char *)buf, (int)sizeof buf);
    if (len <= 0) return;
    jm_state s = jm->st;
    /* A token the mask did not allow can only come from a caller that sampled
     * without it; the state stays where it was rather than becoming something
     * that never happened. */
    if (jm_run(&s, buf, len) == JM_OK) jm->st = s;
}
