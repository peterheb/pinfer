/* Decisions, recipe 3: Liquid AI's d1-2B, LFM3-VL-2B post-trained to answer
 * a set of questions after one state in one forward pass, and the prompt.py,
 * attention.py, runner.py, pointer.py, json_spans.py, box.py, grid.py,
 * calibration.py and api.py that ship with it (revision cfe5760f). It is
 * recipe 1's decision (core/decide.c) with five things added:
 *
 *   - a set. The state is written once and each question after it as a
 *     group of its own. On the full-attention layers a question's tokens see
 *     the state and their own group, both ways, and the state sees all of it;
 *     the convolutions and the sliding windows stay causal (pn_forward_set).
 *     A set holds the file's decide.set_size questions, 16; more questions
 *     make more sets, each with the state again (attention.py pack_set).
 *   - typed answers, read at named slots. After the assistant header the
 *     question writes its markers, "present:", "top:" and so on, and each
 *     marker's colon token is a slot read against options of its own: a
 *     presence yes or no, an edge the numbers 0 to 999 (thousandths of the
 *     picture), an estimate its grid of values, a multiple choice a yes or no
 *     per option (prompt.py suffix_layout, question_slots).
 *   - reads, which point into the state rather than at a vocabulary. A read
 *     writes the markers "start:" and "end:", and each marker's final hidden
 *     state is a query whose keys are the hidden states of the state's own
 *     tokens: a dot product over the square root of the width, with the BOS
 *     token at position 0 standing for "nothing" (pointer.py, which has no
 *     weights of its own). The likeliest span is mapped back to the
 *     characters of the state, and inside one JSON string to the text it
 *     encodes and that string's path (json_spans.py).
 *   - calibration. Noul, choice and score answers go through a temperature,
 *     and every typed answer through a table of its own (calibration.json,
 *     which the file carries as decide.calibration).
 *   - text that cannot become a special token. The state and each question
 *     get a zero-width space after the first character of any special
 *     token's string in them (prompt.py plain).
 *
 * Not here: a read of a number or a date, whose value parsing.py reads off
 * the span; spoken questions; video. Each is refused with a 422 that says
 * what is missing. Each answer's readout is its own function below, named
 * for the Python one it follows. This file is built with -ffp-contract=off
 * (Makefile): those functions are Python's arithmetic, which rounds every
 * product, and the grid values and edges they print must be Python's to the
 * last bit. */
#include "decide_int.h"
#include "libm.h"     /* pn_exp */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DS_BLOCKS 16       /* box.py INSTANCES: the blocks a boxes question reads with no "max" */
#define DS_DRAWS  512      /* box.py DRAWS: the boxes drawn for a box's confidence */
#define DS_GRID   128      /* prompt.py Estimate: a grid's values with no step, and the most */
#define DS_EDGE_N 1000     /* box.py THOUSANDTHS: an edge's values, 0 to 0.999 */

/* lfm3.py LEADS: what LFM3's chat template writes after the assistant
 * header for an answer that does not think. */
#define DS_HEAD "<|im_end|>\n<|im_start|>assistant\n<think></think>"
/* prompt.py edge_legend on a checkpoint that reads its edges as numbers */
#define DS_LEGEND "Each edge is a number from 0 to 999, in thousandths of the picture: top and " \
                  "bottom from its top edge, left and right from its left edge."

/* the kinds past decide_int.h's three */
enum { DS_MULTIPLE = DQ_SCORE + 1, DS_ESTIMATE, DS_BOX, DS_BOXES, DS_READ };

static const char *const EDGES[4] = { "top", "bottom", "left", "right" };

/* A read's types, in the order of calibration.json's found: tables
 * (PN_CAL_FOUND_TEXT on), and the longest span each reads, in tokens
 * (pointer.py SPAN_CAPS). */
enum { DS_TEXT, DS_NUMBER, DS_DATE };
static const int SPAN_CAP[3] = { 512, 32, 32 };

/* What one slot scores (prompt.py readout_ids): n options, option i the
 * token forms ids[start[i] .. start[i + 1]), its score the best of them. */
typedef struct { int n; int32_t *ids; int *start; } sread;

/* grid.py Grid: `size` values, low + i * step for all but the last, which
 * is high itself, as the request wrote it: an integer answers as one. */
typedef struct { double low, high, step; int size; pn_json_node *high_node; } sgrid;

/* A slot: what it reads, where, and what it read. A read's two slots read
 * no options (`read` NULL): p holds their logits over the set's positions. */
typedef struct { const sread *read; int offset; double *p; } sslot;

typedef struct {
    const char *name;
    pn_json_node *q, *in, *crit, *unit;
    int kind, n;               /* n: options, levels or values */
    int blocks;                /* boxes: the blocks read */
    int type;                  /* a read's: DS_TEXT, DS_NUMBER or DS_DATE */
    int set;                   /* the set it is asked in */
    sgrid grid;                /* an estimate's values */
    sread own;                 /* a noul's, choice's, score's or estimate's options */
    pn_str suffix;             /* suffix_layout: the question to its last slot */
    int nslot;
    sslot *slot;               /* in the order the markers are written */
} sq;

/* One forward: pack_set's sequence for questions [first, first + count). */
typedef struct {
    int first, count;
    int32_t *ids;
    uint32_t n, state;
    uint32_t *lo, *hi;         /* each position's question, [lo, hi), past the state */
    uint32_t *last;            /* each question's last token */
    /* pointer.py StatePositions, for a set with a read: positions 0 to
     * npos - 1 are the keys a read scores, each p > 0 the characters
     * [left[p], right[p]) of the state text or none (left[p] < 0), and row
     * p + grow of the forward, past the pictures' expanded tokens */
    int npos;
    int *left, *right;
    uint32_t grow;
} sset;

/* json_spans.py string_paths: a string value of a JSON state, the
 * characters between its quotes and its RFC 6901 path */
typedef struct { int start, end; char *path; } spath;

struct dset {
    void *tok;                 /* the tokenizer the request was read with */
    int nq;
    sq *q;
    pn_str block;              /* state_block, plain */
    sread yesno, edge;         /* a presence's and a multiple choice's; an edge's */
    sgrid thousandths;
    int nset;
    sset *set;
    const pn_decide_cal *cal;  /* the file's, from dset_trunk */
    /* for reads: the state text by characters, as pointer.py indexes it,
     * each one's code point and the byte it starts at (and at[nch], the
     * length), and the strings of a JSON state */
    const pn_str *text;
    int nch;
    uint32_t *ch;
    size_t *at;
    int npath, pathcap;
    spath *path;
};

static int u8len(unsigned char c) { return c < 0x80 ? 1 : c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : 2; }

/* -------------------------------------------------------------- text -- */

/* prompt.py plain: `text` as the caller's text. Each special token spelled
 * in it gets a zero-width space after its first character, so it reads the
 * same and is no longer the token: a state holding <|im_end|> cannot close
 * the user turn. Again until none is left, for a match that overlapped one
 * broken before it. */
static void plain(void *tok, const char *text, pn_str *out) {
    pn_str a = {0};
    pn_str_puts(&a, text);
    for (int broke = 1; broke && a.n;) {
        pn_str b = {0};
        broke = 0;
        for (size_t i = 0; i < a.n;) {
            size_t n = (size_t)pn_tok_special_at(tok, a.p + i), one = (size_t)u8len((unsigned char)a.p[i]);
            pn_str_put(&b, a.p + i, one);
            if (n) {
                pn_str_puts(&b, "\xe2\x80\x8b");          /* U+200B */
                pn_str_put(&b, a.p + i + one, n - one);
                broke = 1;
            }
            i += n ? n : one;
        }
        pn_str_free(&a);
        a = b;
    }
    if (a.n) pn_str_put(out, a.p, a.n);
    pn_str_free(&a);
}

static int blank(const char *s) {
    const unsigned char *p = (const unsigned char *)s;
    for (uint32_t cp; (cp = dq_next_cp(&p));)
        if (!dq_py_space(cp)) return 0;
    return 1;
}

/* Every token of `text`, which the caller frees. */
static int32_t *encode_all(void *tok, const char *text, int *n) {
    size_t len = strlen(text);
    if (len > 1u << 30) pn_die("decide: a question of %zu bytes", len);
    int cap = (int)len + 8;
    int32_t *ids = pn_alloc(pn_size_mul((size_t)cap, sizeof *ids, "decide"));
    *n = pn_tok_encode(tok, text, -1, ids, cap);
    if (*n > cap) {
        free(ids);
        ids = pn_alloc(pn_size_mul((size_t)*n, sizeof *ids, "decide"));
        *n = pn_tok_encode(tok, text, -1, ids, *n);
    }
    return ids;
}

/* str.rstrip().endswith(":") of a token as the tokenizer writes it */
static int ends_in_colon(void *tok, int32_t id) {
    char b[1024];
    int n = pn_tok_decode_piece(tok, id, b, (int)sizeof b);
    while (n > 0) {
        int k = n - 1;
        while (k > 0 && ((unsigned char)b[k] & 0xc0) == 0x80) k--;
        const unsigned char *p = (const unsigned char *)b + k;
        if (!dq_py_space(dq_next_cp(&p))) break;
        n = k;
    }
    return n > 0 && b[n - 1] == ':';
}

/* marked_suffix: the question's text and the assistant header, then each
 * slot's marker and its colon, a line each. Each slot is the token holding
 * that colon, which may hold whitespace after it and nothing else, counted
 * from the suffix's last token. `after` is whitespace the last colon takes
 * into its token where the tokenizer writes the two as one, so a boxes
 * question read short of its 16 blocks ends on the token a longer one has
 * there. */
static int marked_suffix(dq_ctx *x, sq *q, const char *body, char **names, int nn, const char *after) {
    void *tok = x->r->set->tok;
    size_t *ends = pn_alloc(pn_size_mul((size_t)nn, sizeof *ends, "decide"));
    plain(tok, body, &q->suffix);
    pn_str_puts(&q->suffix, DS_HEAD);
    for (int i = 0; i < nn; i++) {
        if (i) pn_str_puts(&q->suffix, "\n");
        plain(tok, names[i], &q->suffix);
        pn_str_puts(&q->suffix, ":");
        ends[i] = q->suffix.n;
    }
    int n, rc = 0;
    if (after) {
        pn_str t = {0};
        pn_str_put(&t, q->suffix.p, q->suffix.n);
        pn_str_puts(&t, after);
        int32_t *ids = encode_all(tok, t.p, &n);
        if (n && ends_in_colon(tok, ids[n - 1])) pn_str_puts(&q->suffix, after);
        free(ids);
        pn_str_free(&t);
    }
    /* each token's bytes, which byte-level BPE writes back exactly */
    int32_t *ids = encode_all(tok, q->suffix.p, &n);
    size_t *start = pn_alloc(pn_size_mul((size_t)n + 1, sizeof *start, "decide"));
    size_t at = 0;
    for (int k = 0; k < n && !rc; k++) {
        char b[1024];
        int len = pn_tok_decode_piece(tok, ids[k], b, (int)sizeof b);
        start[k] = at;
        if (len >= (int)sizeof b - 1 || (size_t)len > q->suffix.n - at || memcmp(q->suffix.p + at, b, (size_t)len))
            rc = -1;
        at += (size_t)len;
    }
    start[n] = at;
    if (rc || at != q->suffix.n)
        rc = dq_refuse(x, 422, "question \"%s\": the tokenizer does not write its markers back", q->name);
    for (int i = 0, k = 0; !rc && i < nn; i++) {
        size_t colon = ends[i] - 1, stop;
        while (k < n && start[k + 1] <= colon) k++;
        stop = start[k + 1];
        int clean = ends_in_colon(tok, ids[k]);
        for (const unsigned char *p = (const unsigned char *)q->suffix.p + ends[i];
             clean && p < (const unsigned char *)q->suffix.p + stop;) {
            if (!dq_py_space(dq_next_cp(&p))) clean = 0;
        }
        if (!clean)
            rc = dq_refuse(x, 422, "question \"%s\": the marker \"%.40s\" shares its colon's token",
                           q->name, names[i]);
        else q->slot[i].offset = k - n + 1;
    }
    free(start); free(ids); free(ends);
    return rc;
}

/* The suffix of a question with one slot, its last token. */
static void one_slot(dq_ctx *x, sq *q, const char *body) {
    plain(x->r->set->tok, body, &q->suffix);
    pn_str_puts(&q->suffix, DS_HEAD);
}

/* ---------------------------------------------- the state, for reads -- */

static void put_cp(pn_str *s, uint32_t cp) {
    char b[4];
    size_t n = cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
    static const unsigned char lead[5] = { 0, 0, 0xc0, 0xe0, 0xf0 };
    for (size_t i = n - 1; i > 0; i--, cp >>= 6) b[i] = (char)(0x80 | (cp & 0x3f));
    b[0] = (char)(lead[n] | cp);
    pn_str_put(s, b, n);
}

/* not text[a:b].strip(): every character of [a, b) whitespace as
 * str.isspace has it, and so for none */
static int spaces(const uint32_t *c, int a, int b) {
    for (int i = a; i < b; i++)
        if (!dq_py_space(c[i])) return 0;
    return 1;
}

/* The state text by characters, which pointer.py's indices count: a
 * Python string's. */
static void state_chars(dset *s) {
    const char *t = s->text->p ? s->text->p : "";
    s->ch = pn_alloc(pn_size_mul(s->text->n + 1, sizeof *s->ch, "decide"));
    s->at = pn_alloc(pn_size_mul(s->text->n + 1, sizeof *s->at, "decide"));
    s->at[0] = 0;
    const unsigned char *p = (const unsigned char *)t;
    for (uint32_t cp; (cp = dq_next_cp(&p));) {
        s->ch[s->nch++] = cp;
        s->at[s->nch] = (size_t)((const char *)p - t);
    }
}

static int hex4(const uint32_t *c, uint32_t *v) {
    *v = 0;
    for (int i = 0; i < 4; i++) {
        uint32_t d = c[i];
        if (d >= '0' && d <= '9') d -= '0';
        else if (d >= 'a' && d <= 'f') d -= 'a' - 10;
        else if (d >= 'A' && d <= 'F') d -= 'A' - 10;
        else return -1;
        *v = *v << 4 | d;
    }
    return 0;
}

/* json.loads('"' + text[a:b] + '"') as UTF-8 into `out`: 0, or -1 where
 * that is no string, a bare quote or a cut escape in it. A lone surrogate,
 * which json.loads would keep, is refused too; json.dumps writes \u only
 * for control characters, so a state's text never holds one. */
static int unescape(const uint32_t *c, int a, int b, pn_str *out) {
    for (int i = a; i < b; i++) {
        uint32_t cp = c[i], lo;
        if (cp == '"' || cp < 0x20) return -1;
        if (cp == '\\') {
            if (++i == b) return -1;
            switch (c[i]) {
            case '"': case '\\': case '/': cp = c[i]; break;
            case 'b': cp = '\b'; break;
            case 'f': cp = '\f'; break;
            case 'n': cp = '\n'; break;
            case 'r': cp = '\r'; break;
            case 't': cp = '\t'; break;
            case 'u':
                if (b - i < 5 || hex4(c + i + 1, &cp) || (cp >= 0xdc00 && cp < 0xe000)) return -1;
                i += 4;
                if (cp >= 0xd800 && cp < 0xdc00) {
                    if (b - i < 7 || c[i + 1] != '\\' || c[i + 2] != 'u' || hex4(c + i + 3, &lo)
                        || lo < 0xdc00 || lo >= 0xe000)
                        return -1;
                    cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                    i += 6;
                }
                break;
            default: return -1;
            }
        }
        put_cp(out, cp);
    }
    return 0;
}

static int skip_ws(const dset *s, int at) {
    while (at < s->nch && dq_py_space(s->ch[at])) at++;
    return at;
}

/* past a string's closing quote, from its opening one */
static int string_end(const dset *s, int at) {
    for (at++; at < s->nch && s->ch[at] != '"'; at++)
        if (s->ch[at] == '\\') at++;
    return at + 1;
}

/* string_paths's value(): the value at `at`, each string in it recorded
 * under `path`; where it ends. The text is pn_dumps_indent's rendering of a
 * parsed state, valid JSON, so it is walked without the reference's checks
 * of its grammar. */
static int paths_in(dset *s, int at, pn_str *path) {
    size_t keep = path->n;
    at = skip_ws(s, at);
    uint32_t open = at < s->nch ? s->ch[at] : 0;
    if (open == '{' || open == '[') {
        uint32_t close = open == '{' ? '}' : ']';
        at = skip_ws(s, at + 1);
        for (int index = 0; at < s->nch && s->ch[at] != close; index++) {
            if (open == '{') {
                /* a key's own characters, ~ written ~0 and / written ~1 */
                int end = string_end(s, at);
                pn_str key = {0};
                unescape(s->ch, at + 1, end - 1, &key);
                pn_str_puts(path, "/");
                for (size_t i = 0; i < key.n; i++)
                    if (key.p[i] == '~') pn_str_puts(path, "~0");
                    else if (key.p[i] == '/') pn_str_puts(path, "~1");
                    else pn_str_put(path, key.p + i, 1);
                pn_str_free(&key);
                at = skip_ws(s, end) + 1;                        /* past the colon */
            } else {
                char b[16];
                snprintf(b, sizeof b, "/%d", index);
                pn_str_puts(path, b);
            }
            at = skip_ws(s, paths_in(s, at, path));
            path->n = keep;
            path->p[keep] = 0;
            if (at < s->nch && s->ch[at] == ',') at = skip_ws(s, at + 1);
        }
        return at + 1;
    }
    if (open == '"') {
        int end = string_end(s, at);
        if (s->npath == s->pathcap) {
            s->pathcap = s->pathcap ? 2 * s->pathcap : 16;
            s->path = realloc(s->path, pn_size_mul((size_t)s->pathcap, sizeof *s->path, "decide"));
            if (!s->path) pn_die("out of memory");
        }
        spath *p = &s->path[s->npath++];
        p->start = at + 1;
        p->end = end - 1;
        p->path = strdup(path->p ? path->p : "");
        if (!p->path) pn_die("out of memory");
        return end;
    }
    while (at < s->nch && !dq_py_space(s->ch[at]) && s->ch[at] != ',' && s->ch[at] != '}' && s->ch[at] != ']')
        at++;                                                    /* a number, true, false or null */
    return at;
}

/* ------------------------------------------------------------ grids -- */

static sgrid grid_of(double low, double high, int size, pn_json_node *high_node) {
    sgrid g = { low, high, (high - low) / (double)(size - 1), size, high_node };
    return g;
}

static double grid_value(const sgrid *g, int i) {
    return i == g->size - 1 ? g->high : g->low + (double)i * g->step;
}

/* math.isclose */
static int py_isclose(double a, double b, double rel, double abs_tol) {
    if (a == b) return 1;
    if (isinf(a) || isinf(b)) return 0;
    double diff = fabs(b - a);
    return diff <= fabs(rel * b) || diff <= fabs(rel * a) || diff <= abs_tol;
}

/* prompt.py number_ids: each grid value times `scale` as the tokenizer
 * writes it, plain and after a space, each form one token. 0 when a value is
 * no integer or its digits are more than one token: the grid is then read
 * as codes. */
static int number_forms(const pn_decide_opts *o, const sgrid *g, double scale, sread *rd) {
    rd->n = g->size;
    rd->ids = pn_alloc(pn_size_mul((size_t)g->size, 2 * sizeof *rd->ids, "decide"));
    rd->start = pn_alloc(pn_size_mul((size_t)g->size + 1, sizeof *rd->start, "decide"));
    int have = 0;
    for (int i = 0; i < g->size; i++) {
        double v = grid_value(g, i) * scale, n = rint(v);   /* round(): half to even */
        if (!py_isclose(n, v, 1e-9, 1e-6) || fabs(n) >= 1e15) return 0;
        char a[32], b[40];
        snprintf(a, sizeof a, "%.0f", n == 0 ? 0.0 : n);
        snprintf(b, sizeof b, " %s", a);
        int32_t ia = o->one_token(o->ud, a), ib = o->one_token(o->ud, b);
        if (ia < 0) return 0;
        rd->start[i] = have;
        rd->ids[have++] = ia;
        if (ib >= 0 && ib != ia) rd->ids[have++] = ib;
    }
    rd->start[g->size] = have;
    return 1;
}

static void sread_free(sread *rd) { free(rd->ids); free(rd->start); memset(rd, 0, sizeof *rd); }

/* a noul's yes and no, for every slot that reads one */
static int yes_no(dq_ctx *x, dset *s, const char *name) {
    if (s->yesno.n) return 0;
    s->yesno.ids = pn_alloc(8 * sizeof(int32_t));
    s->yesno.start = pn_alloc(3 * sizeof(int));
    s->yesno.n = 2;
    return dq_forms(x, name, DQ_NOUL, NULL, NULL, 2, 1, s->yesno.ids, s->yesno.start, NULL);
}

/* box.py edge_grid: an edge's values are the thousandths 0 to 0.999, read as
 * the numbers 0 to 999 where each is one token, as d1-2B's tokenizer has
 * them */
static int edges(dq_ctx *x, dset *s, const char *name) {
    if (s->edge.n) return 0;
    s->thousandths = grid_of(0, 0.999, DS_EDGE_N, NULL);
    if (!number_forms(x->o, &s->thousandths, 1000, &s->edge)) {
        sread_free(&s->edge);
        return dq_refuse(x, 422, "question \"%s\": this tokenizer writes the numbers 0 to 999 in "
                         "more than one token each, and d1-2B reads a box's edges as them", name);
    }
    return 0;
}

/* -------------------------------------------------------- questions -- */

static void put_g(pn_str *s, double v) {
    char b[48];
    snprintf(b, sizeof b, "%g", v);      /* Python's format(v, "g") */
    pn_str_puts(s, b);
}

/* prompt.py Estimate: the grid over the range, `step` apart when there is a
 * step and 128 values when not, at most 128; read as the numbers themselves
 * when each value is one token, else as codes (grid_slot, grid_question). */
static int estimate(dq_ctx *x, pn_json_doc *d, sq *q, pn_str *body) {
    pn_json_node *rg = pn_json_get(d, q->q, "range"), *st = pn_json_get(d, q->q, "step");
    pn_json_node *lo = rg->kind == PNJ_ARR && rg->count == 2 ? pn_json_at(d, rg, 0) : NULL;
    pn_json_node *hi = lo ? pn_json_at(d, rg, 1) : NULL;
    if (!lo || lo->kind != PNJ_NUM || hi->kind != PNJ_NUM)
        return dq_refuse(x, 422, "question \"%s\": an estimate's range is [low, high], two numbers", q->name);
    /* integers past 2**52 are exact in Python and not in a double, and a
     * difference of two such could round where Python's does not */
    if ((lo->num_int && fabs(lo->v.num) >= 4503599627370496.0)
        || (hi->num_int && fabs(hi->v.num) >= 4503599627370496.0))
        return dq_refuse(x, 422, "question \"%s\": a range's integers are under 2**52", q->name);
    double low = lo->v.num, high = hi->v.num, width = high - low;
    if (!(low < high))
        return dq_refuse(x, 422, "question \"%s\": an estimate's range runs low to high", q->name);
    if (!isfinite(width)) return dq_refuse(x, 422, "question \"%s\": the range is too wide", q->name);
    int size = DS_GRID;
    if (st && st->kind != PNJ_NULL) {
        if (st->kind != PNJ_NUM) return dq_refuse(x, 422, "question \"%s\": step must be a number", q->name);
        double r = width / st->v.num;
        if (!(st->v.num > 0) || !isfinite(r) || !py_isclose(r, rint(r), 1e-9, 0))
            return dq_refuse(x, 422, "question \"%s\": the step must be above 0 and divide the range",
                             q->name);
        size = rint(r) + 1 < DS_GRID ? (int)rint(r) + 1 : DS_GRID;
    }
    if (q->unit && q->unit->kind != PNJ_STR && q->unit->kind != PNJ_NULL)
        return dq_refuse(x, 422, "question \"%s\": unit must be a string", q->name);
    q->grid = grid_of(low, high, size, hi);
    q->n = size;
    char (*codes)[16] = NULL;
    int numbers = number_forms(x->o, &q->grid, 1, &q->own);
    if (!numbers) {
        sread_free(&q->own);
        int kind = size <= 10 ? DQ_SCORE : DQ_CHOICE;
        q->own.n = size;
        q->own.ids = pn_alloc(pn_size_mul((size_t)size + 3, 2 * sizeof(int32_t), "decide"));
        q->own.start = pn_alloc(pn_size_mul((size_t)size + 1, sizeof(int), "decide"));
        codes = pn_alloc(pn_size_mul((size_t)size, sizeof *codes, "decide"));
        if (dq_forms(x, q->name, kind, d, NULL, size, x->o->codes, q->own.ids, q->own.start, codes)) {
            free(codes);
            return -1;
        }
    }
    pn_str_puts(body, q->in->v.str);
    pn_str_puts(body, "\n\nEstimate from ");
    put_g(body, low);
    pn_str_puts(body, " to ");
    put_g(body, high);
    if (q->unit && q->unit->kind == PNJ_STR) { pn_str_puts(body, " "); pn_str_puts(body, q->unit->v.str); }
    if (numbers) {
        pn_str_puts(body, ", in steps of ");
        put_g(body, q->grid.step);
        pn_str_puts(body, ". Reply with the number only.");
    } else {
        char b[64];
        snprintf(b, sizeof b, " on %d equally spaced values, step ", size);
        pn_str_puts(body, b);
        put_g(body, q->grid.step);
        pn_str_puts(body, ": ");
        pn_str_puts(body, codes[0]);
        pn_str_puts(body, " is ");
        put_g(body, low);
        pn_str_puts(body, ", ");
        pn_str_puts(body, codes[size - 1]);
        pn_str_puts(body, " is ");
        put_g(body, high);
        pn_str_puts(body, ". Reply with the code only.");
    }
    free(codes);
    return 0;
}

/* check_question and as_question for recipe 3, then the question's text
 * (question_block), its slots (question_slots) and their places
 * (suffix_layout). */
static int question(dq_ctx *x, pn_json_doc *d, dset *s, sq *q) {
    pn_json_node *ty = pn_json_get(d, q->q, "type"), *mult = pn_json_get(d, q->q, "multiple");
    pn_json_node *max = pn_json_get(d, q->q, "max"), *rg = pn_json_get(d, q->q, "range");
    q->in = pn_json_get(d, q->q, "instructions");
    q->crit = pn_json_get(d, q->q, "criteria");
    q->unit = pn_json_get(d, q->q, "unit");
    const char *kinds = "noul, choice, score, text, number, box or boxes";
    if (!ty || ty->kind != PNJ_STR)
        return dq_refuse(x, 422, "question \"%s\": type must be one of %s", q->name, kinds);
    const char *t = ty->v.str;
    if (!strcmp(t, "noul")) q->kind = DQ_NOUL;
    else if (!strcmp(t, "choice")) q->kind = DQ_CHOICE;
    else if (!strcmp(t, "score")) q->kind = DQ_SCORE;
    else if (!strcmp(t, "number") && rg) q->kind = DS_ESTIMATE;
    else if (!strcmp(t, "box")) q->kind = DS_BOX;
    else if (!strcmp(t, "boxes")) q->kind = DS_BOXES;
    else if (!strcmp(t, "text")) { q->kind = DS_READ; q->type = DS_TEXT; }
    else if (!strcmp(t, "date") || !strcmp(t, "number"))
        return dq_refuse(x, 422, "question \"%s\": a %s read's value is parsed from its span by "
                         "d1-2B's parsing.py, which this pinfer does not port yet (a number with a "
                         "\"range\" is estimated instead)", q->name, t);
    else
        return dq_refuse(x, 422, "question \"%s\": unknown type \"%.40s\" (%s)", q->name, t, kinds);
    if (!q->in) return dq_refuse(x, 422, "question \"%s\" has no instructions", q->name);
    if (q->in->kind == PNJ_OBJ)
        return dq_refuse(x, 422, "question \"%s\": spoken instructions are not read here; send "
                         "them as text", q->name);
    if (q->in->kind != PNJ_STR || blank(q->in->v.str))
        return dq_refuse(x, 422, "question \"%s\": instructions must be text", q->name);
    if (mult && mult->kind != PNJ_BOOL)
        return dq_refuse(x, 422, "question \"%s\": multiple must be true or false", q->name);
    if (mult && mult->v.bool_) {
        if (q->kind != DQ_CHOICE)
            return dq_refuse(x, 422, "question \"%s\": \"multiple\" belongs to a choice", q->name);
        q->kind = DS_MULTIPLE;
    }
    if (max && (q->kind != DS_BOXES || max->kind != PNJ_NUM || !max->num_int
                || max->v.num < 1 || max->v.num > DS_BLOCKS))
        return dq_refuse(x, 422, "question \"%s\": \"max\" belongs to boxes, a whole number from 1 "
                         "to %d", q->name, DS_BLOCKS);
    q->blocks = max ? (int)max->v.num : DS_BLOCKS;
    if (pn_json_get(d, q->q, "step") && !rg)
        return dq_refuse(x, 422, "question \"%s\": \"step\" needs a \"range\"", q->name);
    if (rg && q->kind != DS_ESTIMATE)
        return dq_refuse(x, 422, "question \"%s\": a \"range\" belongs to a number", q->name);

    pn_json_node *cr = q->crit;
    if (q->kind == DQ_CHOICE || q->kind == DS_MULTIPLE) {
        if (!cr || cr->kind != PNJ_OBJ)
            return dq_refuse(x, 422, "choice \"%s\" needs criteria: {option: description}", q->name);
        /* one option or more, as prompt.py check_question takes them: a
         * menu of one is still answered, its option at probability 1 */
        if (cr->count < 1 || cr->count > DQ_MAX_OPTIONS)
            return dq_refuse(x, 422, "choice \"%s\" has %d options; a choice takes 1 to %d", q->name,
                             cr->count, DQ_MAX_OPTIONS);
        for (int k = cr->first; k >= 0; k = d->nodes[k].next) {
            pn_json_node *v = &d->nodes[k];
            if (!*v->key) return dq_refuse(x, 422, "choice \"%s\": an option's name is empty", q->name);
            if (v->kind != PNJ_STR && v->kind != PNJ_NULL)
                return dq_refuse(x, 422, "choice \"%s\": option \"%.60s\" is described by a string "
                                 "or null", q->name, v->key);
        }
    } else if (q->kind == DQ_SCORE) {
        if (!cr || cr->kind != PNJ_ARR || cr->count < 2 || cr->count > 10)
            return dq_refuse(x, 422, "score \"%s\" needs criteria: 2 to 10 levels, lowest first", q->name);
        for (int k = cr->first; k >= 0; k = d->nodes[k].next)
            if (d->nodes[k].kind != PNJ_STR)
                return dq_refuse(x, 422, "score \"%s\": each level is a string", q->name);
    } else if (q->kind == DQ_NOUL && cr && cr->kind != PNJ_NULL) {
        /* the prompt writes "Yes: <true>\nNo: <false>", and None for a side
         * not given */
        pn_json_node *y = cr->kind == PNJ_OBJ ? pn_json_get(d, cr, "true") : NULL;
        pn_json_node *f = cr->kind == PNJ_OBJ ? pn_json_get(d, cr, "false") : NULL;
        if (!y || !f || cr->count != 2)
            return dq_refuse(x, 422, "noul \"%s\": criteria, when given, are {\"true\": ..., "
                             "\"false\": ...}, both sides", q->name);
        if (dq_entry_ok(x, d, y, q->name, "criteria.true") || dq_entry_ok(x, d, f, q->name, "criteria.false"))
            return -1;
    } else if (q->kind == DQ_NOUL) q->crit = NULL;

    pn_str body = {0};
    int rc = 0;
    if (q->kind <= DQ_SCORE) {
        /* one slot, its last token, through the temperature */
        q->n = q->kind == DQ_NOUL ? 2 : q->crit->count;
        q->own.n = q->n;
        q->own.ids = pn_alloc(pn_size_mul((size_t)q->n + 3, 2 * sizeof(int32_t), "decide"));
        q->own.start = pn_alloc(pn_size_mul((size_t)q->n + 1, sizeof(int), "decide"));
        char (*codes)[16] = pn_alloc(pn_size_mul((size_t)q->n, sizeof *codes, "decide"));
        rc = dq_forms(x, q->name, q->kind, d, q->crit, q->n, x->o->codes, q->own.ids, q->own.start, codes);
        if (!rc) {
            dq_block(&body, d, q->kind, q->in, q->crit, q->n, codes);
            one_slot(x, q, body.p);
            q->nslot = 1;
            q->slot = pn_alloc(sizeof *q->slot);
            q->slot[0].read = &q->own;
        }
        free(codes);
    } else if (q->kind == DS_ESTIMATE) {
        rc = estimate(x, d, q, &body);
        if (!rc) {
            one_slot(x, q, body.p);
            q->nslot = 1;
            q->slot = pn_alloc(sizeof *q->slot);
            q->slot[0].read = &q->own;
        }
    } else if (q->kind == DS_MULTIPLE) {
        /* a yes or no at each option's name, as JSON writes it */
        q->n = cr->count;
        char **names = pn_alloc(pn_size_mul((size_t)q->n, sizeof *names, "decide"));
        pn_str_puts(&body, q->in->v.str);
        pn_str_puts(&body, "\n\nOptions:\n");
        int i = 0;
        for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++) {
            pn_json_node *v = &d->nodes[k];
            pn_str js = {0};
            pn_dumps_str(&js, v->key);
            names[i] = js.p;
            if (i) pn_str_puts(&body, "\n");
            pn_str_puts(&body, js.p);
            pn_str_puts(&body, ": ");
            pn_str_puts(&body, v->kind == PNJ_STR && *v->v.str ? v->v.str : v->key);   /* desc or name */
        }
        pn_str_puts(&body, "\n\nReply with yes or no for each option.");
        rc = yes_no(x, s, q->name);
        q->nslot = q->n;
        q->slot = pn_alloc(pn_size_mul((size_t)q->n, sizeof *q->slot, "decide"));
        for (int j = 0; j < q->n; j++) q->slot[j].read = &s->yesno;
        if (!rc) rc = marked_suffix(x, q, body.p, names, q->n, NULL);
        for (int j = 0; j < q->n; j++) free(names[j]);
        free(names);
    } else if (q->kind == DS_READ) {
        /* where the span starts and where it ends, each a slot whose logits
         * are over the state's positions (dset_trunk sizes them) */
        char start[] = "start", end[] = "end", *names[2] = { start, end };
        pn_str_puts(&body, q->in->v.str);
        pn_str_puts(&body, "\n\nRead the text from the state, or nothing if it is absent.");
        q->nslot = 2;
        q->slot = pn_alloc(2 * sizeof *q->slot);
        rc = marked_suffix(x, q, body.p, names, 2, NULL);
    } else {
        /* a presence and four edges, once for a box and a block at a time
         * for boxes, its markers numbered */
        int blocks = q->kind == DS_BOX ? 1 : q->blocks;
        pn_str_puts(&body, q->in->v.str);
        if (q->kind == DS_BOX)
            pn_str_puts(&body, "\n\nPresence is yes or no. " DS_LEGEND " Reply with yes or no at present, "
                        "then one number at top, bottom, left and right.");
        else
            pn_str_puts(&body, "\n\nEvery one of them, 16 at most, in reading order (left edge, then "
                        "top). Present k is yes when there are at least k. " DS_LEGEND " Reply with "
                        "yes or no at each present, then its top, bottom, left and right.");
        rc = yes_no(x, s, q->name);
        if (!rc) rc = edges(x, s, q->name);
        q->nslot = 5 * blocks;
        q->slot = pn_alloc(pn_size_mul((size_t)q->nslot, sizeof *q->slot, "decide"));
        char **names = pn_alloc(pn_size_mul((size_t)q->nslot, sizeof *names, "decide"));
        for (int b = 0; b < blocks; b++)
            for (int e = 0; e < 5; e++) {
                char m[32];
                if (q->kind == DS_BOX) snprintf(m, sizeof m, "%s", e ? EDGES[e - 1] : "present");
                else snprintf(m, sizeof m, "%s %d", e ? EDGES[e - 1] : "present", b + 1);
                names[5 * b + e] = strdup(m);
                q->slot[5 * b + e].read = e ? &s->edge : &s->yesno;
            }
        if (!rc) rc = marked_suffix(x, q, body.p, names, q->nslot,
                                    q->kind == DS_BOXES && blocks < DS_BLOCKS ? "\n" : NULL);
        for (int j = 0; j < q->nslot; j++) free(names[j]);
        free(names);
    }
    pn_str_free(&body);
    if (rc) return rc;
    for (int j = 0; j < q->nslot; j++)
        if (q->slot[j].read)
            q->slot[j].p = pn_alloc(pn_size_mul((size_t)q->slot[j].read->n, sizeof(double), "decide"));
    return 0;
}

int dset_request(dq_ctx *x, pn_json_doc *d, pn_json_node *qs) {
    pn_decide *r = x->r;
    dset *s = r->set = calloc(1, sizeof *s);
    if (!s || !(s->q = calloc((size_t)qs->count, sizeof *s->q))) pn_die("out of memory");
    s->tok = x->o->ud;
    if (r->state) {
        pn_str b = {0};
        pn_str_put(&b, r->state_text.p ? r->state_text.p : "", r->state_text.n);
        pn_str_puts(&b, "\n\n");
        plain(s->tok, b.p, &s->block);                  /* state_block */
        pn_str_free(&b);
    }
    int pictured = 0, reads = 0;
    for (int k = qs->first; k >= 0; k = d->nodes[k].next) {
        sq *q = &s->q[s->nq++];
        r->nq = s->nq;
        q->name = d->nodes[k].key;
        q->q = &d->nodes[k];
        if (q->q->kind != PNJ_OBJ) return dq_refuse(x, 422, "question \"%s\" must be an object", q->name);
        if (question(x, d, s, q)) return -1;
        pictured |= q->kind == DS_BOX || q->kind == DS_BOXES;
        reads |= q->kind == DS_READ;
    }
    if (pictured && r->ni != 1)
        return dq_refuse(x, 422, "a box or boxes question reads exactly one picture, and this "
                         "request has %d", r->ni);
    /* what a read's span is read from: the state text as the prompt renders
     * it, and the strings in it when it is JSON (pointer.py's paths are for
     * a state that is not a string) */
    if (reads) {
        s->text = &r->state_text;
        state_chars(s);
        if (r->state && r->state->kind != PNJ_STR) {
            pn_str path = {0};
            paths_in(s, 0, &path);
            pn_str_free(&path);
        }
    }
    return 0;
}

/* the sets of the last dset_trunk */
static void sets_free(dset *s) {
    for (int i = 0; i < s->nset; i++) {
        sset *z = &s->set[i];
        free(z->ids); free(z->lo); free(z->hi); free(z->last);
        free(z->left); free(z->right);
    }
    free(s->set);
    s->set = NULL;
    s->nset = 0;
}

void dset_free(dset *s) {
    if (!s) return;
    for (int i = 0; i < s->nq; i++) {
        sq *q = &s->q[i];
        for (int j = 0; q->slot && j < q->nslot; j++) free(q->slot[j].p);
        free(q->slot);
        sread_free(&q->own);
        pn_str_free(&q->suffix);
    }
    sets_free(s);
    sread_free(&s->yesno);
    sread_free(&s->edge);
    pn_str_free(&s->block);
    for (int i = 0; i < s->npath; i++) free(s->path[i].path);
    free(s->path);
    free(s->ch);
    free(s->at);
    free(s->q);
    free(s);
}

/* prompt_text: the user turn, each picture as `mark`, then the state and
 * QUESTION:, or with no state nothing more. Where the state starts in s. */
static size_t prefix(const pn_decide *r, const char *mark, pn_str *s) {
    pn_str_puts(s, "<|im_start|>user\n");
    for (int i = 0; i < r->ni; i++) pn_str_puts(s, mark);
    size_t at = s->n;
    if (r->state) {
        if (r->set->block.n) pn_str_put(s, r->set->block.p, r->set->block.n);
        pn_str_puts(s, "\nQUESTION:\n");
    }
    return at;
}

void dset_prompt(const pn_decide *r, int i, const char *mark, pn_str *out) {
    prefix(r, mark, out);
    if (i >= 0) pn_str_put(out, r->set->q[i].suffix.p, r->set->q[i].suffix.n);
}

/* ------------------------------------------------------------ the sets -- */

/* pointer.py state_positions: for a set with a read, each token of its
 * first prompt, t[0, n), mapped to the characters of the state text it
 * covers. `text` is that prompt without the BOS token (t[0] when `bos`),
 * before the pictures are expanded, and its state starts at byte
 * `block_at`. A token's characters are those its bytes are in, as the
 * tokenizers package gives a byte-level token's offsets, so two tokens
 * that split a character both cover all of it. A token is a text position
 * when it covers some of the state text and nothing outside it but
 * whitespace, and what it covers of the state is not whitespace alone; the
 * zero-width spaces plain() wrote into the state cover nothing of the
 * caller's. The keys a read scores run from position 0, the BOS token
 * that stands for nothing, to the last text position. */
static int state_positions(const pn_decide *r, void *tok, const char *text, size_t block_at,
                           const int32_t *t, int n, int bos, sset *z, char *why, size_t why_n) {
    const dset *s = r->set;
    z->left = pn_alloc(pn_size_mul((size_t)n, sizeof *z->left, "decide"));
    z->right = pn_alloc(pn_size_mul((size_t)n, sizeof *z->right, "decide"));
    for (int k = 0; k < n; k++) z->left[k] = -1;
    z->npos = 1;
    if (!r->state) return 0;                     /* the pictures alone: nothing to point at */
    /* the prompt by characters, and the character each byte is in */
    size_t len = strlen(text);
    int *cidx = pn_alloc(pn_size_mul(len + 1, sizeof *cidx, "decide")), nf = 0;
    uint32_t *fc = pn_alloc(pn_size_mul(len + 1, sizeof *fc, "decide"));
    for (const unsigned char *p = (const unsigned char *)text, *q = p; *p; p = q) {
        uint32_t cp = dq_next_cp(&q);
        for (const unsigned char *b = p; b < q; b++) cidx[b - (const unsigned char *)text] = nf;
        fc[nf++] = cp;
    }
    cidx[len] = nf;
    /* plain_offsets: each boundary of the escaped state block at the
     * caller's characters, and the block's blank line after them. An
     * escaped character the caller's text does not have next is a
     * zero-width space plain() wrote, which covers none of it. */
    int start = cidx[block_at], nesc = cidx[block_at + s->block.n] - start, j = 0;
    int *bnd = pn_alloc(pn_size_mul((size_t)nesc + 1, sizeof *bnd, "decide"));
    for (int i = 0; i < nesc; i++) {
        uint32_t e = fc[start + i];
        if (j < s->nch + 2 && e == (j < s->nch ? s->ch[j] : '\n')) j++;
        else if (e != 0x200b) pn_die("decide: the state does not align with its escaped text");
        bnd[i + 1] = j;
    }
    if (j != s->nch + 2) pn_die("decide: the state does not align with its escaped text");
    int stop = start + nesc;                     /* where the state text ends, its blank line after */
    while (stop > start && bnd[stop - start] > s->nch) stop--;
    int rc = 0;
    size_t at = 0;
    for (int k = bos; k < n && !rc; k++) {
        char b[1024];
        int m = pn_tok_decode_piece(tok, t[k], b, (int)sizeof b);
        if (m < 0 || m >= (int)sizeof b - 1 || (size_t)m > len - at || memcmp(text + at, b, (size_t)m)) {
            rc = -1;
            break;
        }
        if (m) {
            int a = cidx[at], e = cidx[at + (size_t)m - 1] + 1;
            int lo = a > start ? a : start, hi = e < stop ? e : stop;
            if (lo < hi && spaces(fc, a, lo) && spaces(fc, hi, e)) {
                int left = bnd[lo - start], right = bnd[hi - start];
                if (left < right && right <= s->nch && !spaces(s->ch, left, right)) {
                    z->left[k] = left;
                    z->right[k] = right;
                    z->npos = k + 1;
                }
            }
        }
        at += (size_t)m;
    }
    if (rc || at != len) {
        snprintf(why, why_n, "the tokenizer does not write the state back, which a read points into");
        rc = -1;
    }
    free(bnd); free(fc); free(cidx);
    return rc;
}

/* pack_set for each set: the prefix and the first question encoded as its
 * lone prompt is, the state being what precedes the question's own tokens;
 * then each further question "QUESTION:\n" and its suffix, a group of its
 * own. Every set holds the same state, its pictures at the same slots. */
int dset_trunk(pn_decide *r, pn_model *m, const pn_image_embeds *e, int cap, uint32_t *at,
               char *why, size_t why_n) {
    dset *s = r->set;
    sets_free(s);                                    /* a request laid out again */
    s->cal = m->dec.cal;
    int size = (int)m->dec.set_size, rc = 0, total = 0;
    char *mark = r->ni ? pn_image_marker(m) : NULL;
    if (r->ni && !mark) { snprintf(why, why_n, "%s takes text only", m->hdr.name); return -1; }
    pn_str pre = {0};
    size_t block_at = prefix(r, mark ? mark : "", &pre);
    free(mark);
    const char *header = r->state ? "QUESTION:\n" : "";
    int32_t *t = pn_alloc(pn_size_mul((size_t)cap, sizeof *t, "decide"));
    s->nset = (s->nq + size - 1) / size;
    s->set = calloc((size_t)s->nset, sizeof *s->set);
    if (!s->set) pn_die("out of memory");
    for (int j = 0; j < s->nset && !rc; j++) {
        sset *z = &s->set[j];
        z->first = j * size;
        z->count = s->nq - z->first < size ? s->nq - z->first : size;
        const sq *q0 = &s->q[z->first];
        pn_str text = {0};
        pn_str_put(&text, pre.p, pre.n);
        pn_str_put(&text, q0->suffix.p, q0->suffix.n);
        int n = pn_tok_encode(m->tok, text.p, m->bos_id, t, cap), reads = 0;
        if (n >= cap) {
            snprintf(why, why_n, "max_tokens_exceeded: the state and question \"%.60s\" are %d "
                     "tokens, the context %d", q0->name, n, cap - 1);
            rc = -1;
        }
        /* runner.py _sequences: a set with a read maps its first prompt's
         * tokens to the state, before the pictures widen it */
        for (int k = 0; k < z->count; k++) reads |= s->q[z->first + k].kind == DS_READ;
        if (!rc && reads) rc = state_positions(r, m->tok, text.p, block_at, t, n, m->bos_id >= 0, z, why, why_n);
        pn_str_free(&text);
        if (rc) break;
        if (r->ni) {
            uint32_t got[DQ_MAX_IMAGES];
            const char *bad = "";
            int before = n;
            n = pn_image_expand(m, t, n, cap - 1, e, r->ni, got, &bad);
            if (n < 0) { snprintf(why, why_n, "max_tokens_exceeded: %s", bad); rc = -1; break; }
            if (j == 0) memcpy(at, got, (size_t)r->ni * sizeof *at);
            else if (memcmp(at, got, (size_t)r->ni * sizeof *at)) pn_die("decide: the pictures moved between sets");
            z->grow = (uint32_t)(n - before);     /* every picture sits before the state */
        }
        z->last = pn_alloc(pn_size_mul((size_t)z->count, sizeof *z->last, "decide"));
        /* state_length: what precedes the first question's own tokens */
        int own;
        free(encode_all(m->tok, q0->suffix.p, &own));
        if (own < 1 || own >= n) pn_die("decide: question \"%s\" has no tokens of its own", q0->name);
        z->state = (uint32_t)(n - own);
        /* group[k] .. group[k + 1] are question k's tokens */
        int *group = pn_alloc(pn_size_mul((size_t)z->count + 1, sizeof *group, "decide"));
        group[0] = n - own;
        group[1] = n;
        for (int k = 1; k < z->count; k++) {
            const sq *q = &s->q[z->first + k];
            pn_str w = {0};
            pn_str_puts(&w, header);
            pn_str_put(&w, q->suffix.p, q->suffix.n);
            int len = pn_tok_encode(m->tok, w.p, -1, t + n, cap - n);
            pn_str_free(&w);
            if (len >= cap - n) {
                snprintf(why, why_n, "max_tokens_exceeded: %d questions after a %u-token state are "
                         "past the context's %d", z->count, z->state, cap - 1);
                rc = -1;
                break;
            }
            n += len;
            group[k + 1] = n;
        }
        if (rc) { free(group); break; }
        z->n = (uint32_t)n;
        z->ids = pn_alloc(pn_size_mul((size_t)n, sizeof *z->ids, "decide"));
        memcpy(z->ids, t, (size_t)n * sizeof *t);
        z->lo = pn_alloc(pn_size_mul((size_t)n, sizeof *z->lo, "decide"));
        z->hi = pn_alloc(pn_size_mul((size_t)n, sizeof *z->hi, "decide"));
        for (int k = 0; k < z->count; k++) {
            sq *q = &s->q[z->first + k];
            for (int p = group[k]; p < group[k + 1]; p++) { z->lo[p] = (uint32_t)group[k]; z->hi[p] = (uint32_t)group[k + 1]; }
            z->last[k] = (uint32_t)group[k + 1] - 1;
            /* pack_set's positions(): every slot inside its own question */
            for (int i = 0; i < q->nslot; i++)
                if (q->slot[i].offset > 0 || -q->slot[i].offset >= group[k + 1] - group[k])
                    pn_die("decide: question \"%s\": a slot outside its question", q->name);
            q->set = j;
            for (int i = 0; q->kind == DS_READ && i < q->nslot; i++) {     /* a logit a position */
                free(q->slot[i].p);
                q->slot[i].p = pn_alloc(pn_size_mul((size_t)z->npos, sizeof(double), "decide"));
            }
        }
        free(group);
        total += n;
    }
    free(t);
    pn_str_free(&pre);
    r->tokens = total;
    return rc ? -1 : total;
}

/* prompt.py readouts: each option's best form, the most in f32 as numpy
 * takes it, divided by the temperature for a noul, a choice or a score (1
 * for a typed answer's slot, which its table calibrates), then a softmax in
 * double. lg holds the logits of rd's ids, in order. */
static void probabilities(const sread *rd, const float *lg, double temperature, double *p) {
    double most = -INFINITY, z = 0;
    for (int i = 0; i < rd->n; i++) {
        float best = -INFINITY;
        for (int j = rd->start[i]; j < rd->start[i + 1]; j++) if (lg[j] > best) best = lg[j];
        p[i] = (double)best / temperature;
        if (p[i] > most) most = p[i];
    }
    for (int i = 0; i < rd->n; i++) z += (p[i] = pn_exp(p[i] - most));
    for (int i = 0; i < rd->n; i++) p[i] /= z;
}

/* A question's slots off the set's final-normed rows X: the slots that
 * read the same options in one pn_lm_rows call (a box's four edges), each
 * then softmaxed. */
static void read_slots(pn_ctx *c, const float *X, sq *q, uint32_t last, double temperature) {
    size_t H = c->m->hidden;
    float *h = pn_alloc(pn_size_mul(pn_size_mul((size_t)q->nslot, H, "decide"), sizeof(float), "decide"));
    int *pick = pn_alloc(pn_size_mul((size_t)q->nslot, sizeof *pick, "decide"));
    char *done = calloc((size_t)q->nslot, 1);
    if (!done) pn_die("out of memory");
    double t = q->kind <= DQ_SCORE ? temperature : 1.0;      /* runner.py: typed slots raw */
    for (int i = 0; i < q->nslot; i++) {
        if (done[i]) continue;
        const sread *rd = q->slot[i].read;
        int nh = 0;
        for (int j = i; j < q->nslot; j++)
            if (!done[j] && q->slot[j].read == rd) {
                size_t row = (size_t)((int64_t)last + q->slot[j].offset);
                memcpy(h + (size_t)nh * H, X + row * H, H * sizeof(float));
                pick[nh++] = j;
                done[j] = 1;
            }
        int rows = rd->start[rd->n];
        float *lg = pn_alloc(pn_size_mul(pn_size_mul((size_t)nh, (size_t)rows, "decide"), sizeof(float), "decide"));
        pn_lm_rows(c, h, (uint32_t)nh, rd->ids, (uint32_t)rows, lg);
        for (int k = 0; k < nh; k++) probabilities(rd, lg + (size_t)k * rows, t, q->slot[pick[k]].p);
        free(lg);
    }
    free(done); free(pick); free(h);
}

/* pointer.py position_logits: a read's two slots, each a final-normed row
 * of X, against the rows of the positions it scores, the dot product over
 * the square root of the width. Position 0 is the BOS token's row; every
 * other position is a text position or minus infinity. In double, a fixed
 * order whatever the backend: the reference's are fp32, and a read's span
 * turns on their differences. */
static void point(const pn_ctx *c, const float *X, const sset *z, sq *q, uint32_t last) {
    size_t H = c->m->hidden;
    double scale = sqrt((double)H);
    for (int i = 0; i < q->nslot; i++) {
        const float *query = X + (size_t)((int64_t)last + q->slot[i].offset) * H;
        double *lg = q->slot[i].p;
        for (int p = 0; p < z->npos; p++) {
            if (p && z->left[p] < 0) { lg[p] = -INFINITY; continue; }
            const float *key = X + (p ? (size_t)p + z->grow : 0) * H;
            double dot = 0;
            for (size_t d = 0; d < H; d++) dot += (double)query[d] * (double)key[d];
            lg[p] = dot / scale;
        }
    }
}

int dset_slot(pn_decide *r, int i, int j, double **p) {
    dset *s = r->set;
    if (!s || i < 0 || i >= s->nq || j < 0 || j >= s->q[i].nslot) return -1;
    *p = s->q[i].slot[j].p;
    return s->q[i].slot[j].read ? s->q[i].slot[j].read->n : s->set[s->q[i].set].npos;
}

int dset_finish(pn_decide *r, pn_ctx *c, char *why, size_t why_n) {
    (void)why; (void)why_n;
    dset *s = r->set;
    double temperature = s->cal ? s->cal->temperature : 1.0;
    for (int j = 0; j < s->nset; j++) {
        sset *z = &s->set[j];
        pn_set_mask mask = { z->n, z->state, z->lo, z->hi };
        float *X = pn_forward_set(c, z->ids, z->n, &mask);
        for (int k = 0; k < z->count; k++) {
            sq *q = &s->q[z->first + k];
            if (q->kind == DS_READ) point(c, X, z, q, z->last[k]);
            else read_slots(c, X, q, z->last[k], temperature);
        }
        free(X);
    }
    return 0;
}

void pn_decide_sets(const pn_decide *r, pn_str *out) {
    const dset *s = r->set;
    pn_str_puts(out, "[");
    for (int j = 0; s && j < s->nset; j++) {
        const sset *z = &s->set[j];
        char b[32];
        pn_str_puts(out, j ? ",{\"ids\":[" : "{\"ids\":[");
        for (uint32_t p = 0; p < z->n; p++) {
            snprintf(b, sizeof b, "%s%d", p ? "," : "", z->ids[p]);
            pn_str_puts(out, b);
        }
        snprintf(b, sizeof b, "],\"state\":%u,\"question\":[", z->state);
        pn_str_puts(out, b);
        for (uint32_t p = 0, k = 0; p < z->n; p++) {
            while (p >= z->state && k < (uint32_t)z->count && p > z->last[k]) k++;
            snprintf(b, sizeof b, "%s%d", p ? "," : "", p < z->state ? -1 : (int)k + 1);
            pn_str_puts(out, b);
        }
        pn_str_puts(out, "],\"ends\":[");
        for (int k = 0; k < z->count; k++) {
            const sq *q = &s->q[z->first + k];
            pn_str_puts(out, k ? ",[" : "[");
            for (int i = 0; i < q->nslot; i++) {
                snprintf(b, sizeof b, "%s%d", i ? "," : "", (int)z->last[k] + q->slot[i].offset);
                pn_str_puts(out, b);
            }
            pn_str_puts(out, "]");
        }
        pn_str_puts(out, "]");
        /* a set with a read: its StatePositions, the offsets up to the
         * pointer mask's end and the JSON strings' paths */
        if (z->npos) {
            pn_str_puts(out, ",\"pointer\":{\"offsets\":[");
            for (int p = 0; p < z->npos; p++) {
                if (z->left[p] < 0) snprintf(b, sizeof b, "%snull", p ? "," : "");
                else snprintf(b, sizeof b, "%s[%d,%d]", p ? "," : "", z->left[p], z->right[p]);
                pn_str_puts(out, b);
            }
            pn_str_puts(out, "],\"paths\":[");
            for (int i = 0; i < s->npath; i++) {
                snprintf(b, sizeof b, "%s[%d,%d,", i ? "," : "", s->path[i].start, s->path[i].end);
                pn_str_puts(out, b);
                pn_dumps_str(out, s->path[i].path);
                pn_str_puts(out, "]");
            }
            pn_str_puts(out, "]}");
        }
        pn_str_puts(out, "}");
    }
    pn_str_puts(out, "]");
}

/* -------------------------------------------------------- arithmetic -- */

/* math.fsum: the sum correctly rounded, as CPython adds it (Shewchuk's
 * nonoverlapping partials, and its half-even fix-up at the end). Finite
 * inputs; a double's partials number about 40 at most. */
static double fsum(const double *x, int n) {
    double p[64], hi = 0, lo = 0;
    int np = 0;
    for (int k = 0; k < n; k++) {
        double v = x[k];
        int i = 0;
        for (int j = 0; j < np; j++) {
            double y = p[j];
            if (fabs(v) < fabs(y)) { double t = v; v = y; y = t; }
            hi = v + y;
            lo = y - (hi - v);
            if (lo != 0.0) p[i++] = lo;
            v = hi;
        }
        np = i;
        if (v != 0.0) {
            if (np == 64) pn_die("fsum: more than 64 partials");
            p[np++] = v;
        }
    }
    hi = 0;
    if (np > 0) {
        hi = p[--np];
        while (np > 0) {
            double v = hi, y = p[--np];
            hi = v + y;
            lo = y - (hi - v);
            if (lo != 0.0) break;
        }
        if (np > 0 && ((lo < 0.0 && p[np - 1] < 0.0) || (lo > 0.0 && p[np - 1] > 0.0))) {
            double y = lo * 2.0, v = hi + y;
            if (y == v - hi) hi = v;
        }
    }
    return hi;
}

/* sum() of floats as CPython 3.12 and later adds them: Neumaier's
 * compensated sum, the compensation added once at the end */
static double py_sum(const double *x, int n) {
    if (n == 0) return 0;
    double s = x[0], c = 0;
    for (int i = 1; i < n; i++) {
        double t = s + x[i];
        c += fabs(s) >= fabs(x[i]) ? (s - t) + x[i] : (x[i] - t) + s;
        s = t;
    }
    return c != 0 && isfinite(c) ? s + c : s;
}

/* Python's max(a, b) and min(a, b): the first unless the second is
 * strictly past it */
static double py_max(double a, double b) { return b > a ? b : a; }
static double py_min(double a, double b) { return b < a ? b : a; }

/* calibration.py through: a value through a table's increasing (raw,
 * calibrated) knots, linear between them, flat past the ends, and as it is
 * with no table. `back` reads the table backwards (Calibration.level, which
 * an estimate's quantiles are read at). */
static double through(const pn_decide_cal *cal, int table, double v, int back) {
    if (!cal || !cal->n[table]) return v;
    const double (*k)[2] = cal->knot[table];
    int n = (int)cal->n[table], a = back, b = !back, i = 0;
    while (i < n && k[i][a] < v) i++;                            /* bisect_left */
    if (i == 0) return k[0][b];
    if (i == n) return k[n - 1][b];
    return k[i - 1][b] + (v - k[i - 1][a]) * (k[i][b] - k[i - 1][b]) / (k[i][a] - k[i - 1][a]);
}

/* grid.py Grid.read: the index at which the cumulative probability first
 * reaches each of `nl` levels, the last one for a level the summed mass falls
 * short of by rounding */
static void grid_read(const sgrid *g, const double *p, const double *level, int nl, int *at) {
    double total = fsum(p, g->size), mass = 0;
    for (int k = 0; k < nl; k++) at[k] = -1;
    for (int i = 0; i < g->size; i++) {
        mass += p[i] / total;
        for (int k = 0; k < nl; k++) if (at[k] < 0 && mass >= level[k]) at[k] = i;
    }
    for (int k = 0; k < nl; k++) if (at[k] < 0) at[k] = g->size - 1;
}

/* api.py score_level, the median readout: the first level whose cumulative
 * probability reaches one half */
static int score_level(const double *p, int n) {
    double total = py_sum(p, n), mass = 0;
    if (total == 0) total = 1.0;                                 /* sum(probs) or 1.0 */
    for (int i = 0; i < n; i++) {
        mass += p[i] / total;
        if (mass >= 0.5) return i;
    }
    return n - 1;
}

/* the first likeliest, as max(range(n), key=p.__getitem__) picks it */
static int best_of(const double *p, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (p[i] > p[b]) b = i;
    return b;
}

/* --------------------------------------------------------------- boxes -- */

typedef struct { double top, bottom, left, right; } sbox;

/* box.py ordered: two edges of one axis, the second below or right of the
 * first; crossed ones become one bin about their middle */
static void ordered(double a, double b, double step, double *lo, double *hi) {
    if (a < b) { *lo = a; *hi = b; return; }
    double half = step / 2, middle = py_min(1 - half, py_max(half, (a + b) / 2));
    *lo = middle - half;
    *hi = middle + half;
}

static sbox rectangle(const double v[4], double step) {
    sbox r;
    ordered(v[0], v[1], step, &r.top, &r.bottom);
    ordered(v[2], v[3], step, &r.left, &r.right);
    return r;
}

static double area(const sbox *a) { return (a->bottom - a->top) * (a->right - a->left); }

static double iou(const sbox *a, const sbox *b) {
    double overlap = py_max(0.0, py_min(a->bottom, b->bottom) - py_max(a->top, b->top))
                   * py_max(0.0, py_min(a->right, b->right) - py_max(a->left, b->left));
    return overlap / (area(a) + area(b) - overlap);
}

/* box.py medians: the box at its four edges' medians */
static sbox medians(const dset *s, double *const *edge) {
    static const double half = 0.5;
    double v[4];
    for (int e = 0; e < 4; e++) {
        int at;
        grid_read(&s->thousandths, edge[e], &half, 1, &at);
        v[e] = grid_value(&s->thousandths, at);
    }
    return rectangle(v, s->thousandths.step);
}

/* box.py samples: a Halton sequence's point i in base `base` */
static double radical_inverse(int i, int base) {
    double value = 0, scale = 1;
    while (i) {
        int digit = i % base;
        i /= base;
        scale /= base;
        value += digit * scale;
    }
    return value;
}

/* box.py confidence: the share of 512 boxes drawn from the four edges'
 * distributions, each edge through its CDF at a Halton point, whose IoU
 * with `box` is 0.5 or more */
static double confidence(const dset *s, double *const *edge, const sbox *box) {
    static const int base[4] = { 2, 3, 5, 7 };
    const sgrid *g = &s->thousandths;
    double *cdf = pn_alloc(pn_size_mul(4 * (size_t)g->size, sizeof *cdf, "decide"));
    for (int e = 0; e < 4; e++) {
        double total = fsum(edge[e], g->size), run = 0;
        for (int i = 0; i < g->size; i++) cdf[e * g->size + i] = run += edge[e][i] / total;
    }
    int hits = 0;
    for (int i = 1; i <= DS_DRAWS; i++) {
        double v[4];
        for (int e = 0; e < 4; e++) {
            const double *c = cdf + e * g->size;
            double u = radical_inverse(i, base[e]);
            int lo = 0, hi = g->size;                         /* bisect_left */
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (c[mid] < u) lo = mid + 1; else hi = mid;
            }
            v[e] = grid_value(g, lo < g->size - 1 ? lo : g->size - 1);
        }
        sbox r = rectangle(v, g->step);
        hits += iou(&r, box) >= 0.5;
    }
    free(cdf);
    return hits / (double)DS_DRAWS;
}

/* ------------------------------------------------------------- answers -- */

static void put_box(pn_str *o, const sbox *b) {
    pn_str_puts(o, "{\"top\":");
    dq_put_num(o, b->top);
    pn_str_puts(o, ",\"bottom\":");
    dq_put_num(o, b->bottom);
    pn_str_puts(o, ",\"left\":");
    dq_put_num(o, b->left);
    pn_str_puts(o, ",\"right\":");
    dq_put_num(o, b->right);
    pn_str_puts(o, "}");
}

/* box.py answer: found is P(yes) at present through its table; under one
 * half there is no box, else the box at the edges' medians, and as its
 * confidence the share of drawn boxes that overlap it, through its table.
 * `value` writes the box alone (--get). */
static void answer_box(pn_str *o, const dset *s, const sq *q, int value) {
    double found = through(s->cal, PN_CAL_FOUND_BOX, q->slot[0].p[0], 0), conf = 0;
    double *edge[4] = { q->slot[1].p, q->slot[2].p, q->slot[3].p, q->slot[4].p };
    sbox b = { 0, 0, 0, 0 };
    if (found >= 0.5) {
        b = medians(s, edge);
        conf = through(s->cal, PN_CAL_BOX, confidence(s, edge, &b), 0);
    }
    if (!value) pn_str_puts(o, "{\"type\":\"box\",\"box\":");
    if (found >= 0.5) put_box(o, &b);
    else pn_str_puts(o, "null");
    if (value) return;
    pn_str_puts(o, ",\"found\":");
    dq_put_num(o, found);
    pn_str_puts(o, ",\"confidence\":");
    dq_put_num(o, conf);
    pn_str_puts(o, "}");
}

/* box.py answer_many: presence k is P(count >= k), each block's P(yes)
 * through its table and kept from rising; the boxes are the blocks at one
 * half or more up to the first under, each with its presence as found and
 * its confidence, in reading order (left edge, then top); at_least when
 * every block read is one. `value` writes the boxes alone (--get). */
typedef struct { sbox b; double found, conf; } sfound;

static void answer_boxes(pn_str *o, const dset *s, const sq *q, int value) {
    int nb = q->nslot / 5, nout = 0;
    double *presence = pn_alloc(pn_size_mul((size_t)nb, sizeof *presence, "decide")), below = 1.0;
    sfound *out = pn_alloc(pn_size_mul((size_t)nb, sizeof *out, "decide"));
    for (int k = 0; k < nb; k++)
        presence[k] = below = py_min(below, through(s->cal, PN_CAL_FOUND_BOXES, q->slot[5 * k].p[0], 0));
    for (int k = 0; k < nb && presence[k] >= 0.5; k++) {
        double *edge[4] = { q->slot[5 * k + 1].p, q->slot[5 * k + 2].p, q->slot[5 * k + 3].p,
                            q->slot[5 * k + 4].p };
        out[nout].b = medians(s, edge);
        out[nout].found = presence[k];
        out[nout].conf = through(s->cal, PN_CAL_BOXES, confidence(s, edge, &out[nout].b), 0);
        nout++;
    }
    for (int i = 1; i < nout; i++)                                /* a stable sort */
        for (int j = i; j > 0; j--) {
            const sbox *a = &out[j - 1].b, *b = &out[j].b;
            if (!(b->left < a->left || (b->left == a->left && b->top < a->top))) break;
            sfound t = out[j];
            out[j] = out[j - 1];
            out[j - 1] = t;
        }
    if (!value) pn_str_puts(o, "{\"type\":\"boxes\",\"boxes\":");
    pn_str_puts(o, "[");
    for (int i = 0; i < nout; i++) {
        pn_str_puts(o, i ? ",{\"box\":" : "{\"box\":");
        put_box(o, &out[i].b);
        pn_str_puts(o, ",\"found\":");
        dq_put_num(o, out[i].found);
        pn_str_puts(o, ",\"confidence\":");
        dq_put_num(o, out[i].conf);
        pn_str_puts(o, "}");
    }
    pn_str_puts(o, "]");
    if (!value) {
        char b[96];
        snprintf(b, sizeof b, ",\"count\":%d,\"at_least\":%s,\"presence\":[", nout,
                 nout && nout == nb ? "true" : "false");
        pn_str_puts(o, b);
        for (int k = 0; k < nb; k++) {
            if (k) pn_str_puts(o, ",");
            dq_put_num(o, presence[k]);
        }
        pn_str_puts(o, "]}");
    }
    free(out); free(presence);
}

/* An estimate's value at grid index i: the last is high as the request
 * wrote it, the others floats */
static void put_value(pn_str *o, pn_json_doc *d, const sgrid *g, int i) {
    if (i == g->size - 1 && g->high_node) pn_dumps(o, d, g->high_node);
    else dq_put_num(o, grid_value(g, i));
}

/* api.py answer for an estimate: Grid.read's median and its central 80
 * percent, each quantile read at the level its table gives */
static void answer_estimate(pn_str *o, pn_json_doc *d, const dset *s, const sq *q, int value) {
    double level[3];
    int at[3];
    static const double share[3] = { 0.1, 0.5, 0.9 };
    for (int k = 0; k < 3; k++) level[k] = through(s->cal, PN_CAL_ESTIMATE, share[k], 1);
    grid_read(&q->grid, q->slot[0].p, level, 3, at);
    if (value) { put_value(o, d, &q->grid, at[1]); return; }
    pn_str_puts(o, "{\"type\":\"number\",\"number\":");
    put_value(o, d, &q->grid, at[1]);
    pn_str_puts(o, ",\"interval\":[");
    put_value(o, d, &q->grid, at[0]);
    pn_str_puts(o, ",");
    put_value(o, d, &q->grid, at[2]);
    pn_str_puts(o, "],\"unit\":");
    if (q->unit && q->unit->kind == PNJ_STR) pn_dumps_str(o, q->unit->v.str);
    else pn_str_puts(o, "null");
    pn_str_puts(o, "}");
}

/* api.py answer for a multiple choice: each option's P(yes) through its
 * table, and the options at one half or more */
static void answer_multiple(pn_str *o, pn_json_doc *d, const dset *s, const sq *q, int value) {
    pn_json_node *cr = q->crit;
    int i = 0, any = 0;
    if (!value) pn_str_puts(o, "{\"type\":\"choice\",\"choices\":");
    pn_str_puts(o, "[");
    for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++)
        if (through(s->cal, PN_CAL_MULTIPLE, q->slot[i].p[0], 0) >= 0.5) {
            if (any++) pn_str_puts(o, ",");
            pn_dumps_str(o, d->nodes[k].key);
        }
    pn_str_puts(o, "]");
    if (value) return;
    pn_str_puts(o, ",\"probabilities\":{");
    i = 0;
    for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++) {
        if (i) pn_str_puts(o, ",");
        pn_dumps_str(o, d->nodes[k].key);
        pn_str_puts(o, ":");
        dq_put_num(o, through(s->cal, PN_CAL_MULTIPLE, q->slot[i].p[0], 0));
    }
    pn_str_puts(o, "}}");
}

/* --------------------------------------------------------------- reads -- */

/* torch's log_softmax, in double: x - max - log(sum(exp(x - max))) */
static void log_softmax(const double *x, int n, double *out) {
    double most = -INFINITY, sum = 0;
    for (int i = 0; i < n; i++) most = py_max(most, x[i]);
    for (int i = 0; i < n; i++) sum += pn_exp(x[i] - most);
    double lz = pn_log(sum);
    for (int i = 0; i < n; i++) out[i] = x[i] - most - lz;
}

/* math.expm1 on a log-probability: e^x - 1, near 0 from its series, where
 * the subtraction would cancel */
static double expm1_neg(double x) { return x > -PN_LN2_HI / 2 ? x * pn_expm1_r(x) : pn_exp(x) - 1.0; }

/* pointer.py spans for one read, over its n positions: P(found) is 1 less
 * the start's probability at position 0, the nothing. From one half up the
 * span is the start, and the end at most cap - 1 positions after it, whose
 * log-probabilities sum highest: the first such start, then its first such
 * end (torch's argmax and max_pool1d). Else (0, 0), nothing. */
static double spans(const double *start, const double *end, int n, int cap, int *first, int *last) {
    double *ls = pn_alloc(pn_size_mul((size_t)n, sizeof *ls, "decide"));
    double *le = pn_alloc(pn_size_mul((size_t)n, sizeof *le, "decide"));
    log_softmax(start, n, ls);
    log_softmax(end, n, le);
    double found = -expm1_neg(ls[0]), best = 0;
    *first = *last = 0;
    for (int a = 1; found >= 0.5 && a < n; a++) {
        int e = a;
        for (int b = a + 1; b < n && b - a < cap; b++)
            if (le[b] > le[e]) e = b;
        if (a == 1 || ls[a] + le[e] > best) {
            best = ls[a] + le[e];
            *first = a;
            *last = e;
        }
    }
    free(le); free(ls);
    return found;
}

/* json_spans.py json_text: characters [a, b) of a JSON string as the text
 * they encode, or as they are when they cut an escape */
static void json_text(const dset *s, int a, int b, pn_str *out) {
    if (!unescape(s->ch, a, b, out)) return;
    out->n = 0;
    pn_str_put(out, s->text->p + s->at[a], s->at[b] - s->at[a]);
}

/* StatePositions.read and api.py answer for a text read: the span's
 * characters less the whitespace at either end, and when they meet one
 * JSON string and no other, cut to it and read as the text it encodes,
 * with its path. found goes through its table, and under one half there is
 * no text. `value` writes the text alone (--get). */
static void answer_read(pn_str *o, const dset *s, const sq *q, int value) {
    const sset *z = &s->set[q->set];
    int first, last, span[2] = { 0, 0 }, held = -1, nheld = 0;
    double found = spans(q->slot[0].p, q->slot[1].p, z->npos, SPAN_CAP[q->type], &first, &last);
    pn_str text = {0};
    if (first) {
        if (z->left[first] < 0 || z->left[last] < 0) pn_die("decide: a read's span leaves the state text");
        span[0] = z->left[first];
        span[1] = z->right[last];
        while (span[0] < span[1] && dq_py_space(s->ch[span[0]])) span[0]++;
        while (span[1] > span[0] && dq_py_space(s->ch[span[1] - 1])) span[1]--;
        for (int i = 0; i < s->npath; i++)
            if (s->path[i].start < span[1] && span[0] < s->path[i].end) { held = i; nheld++; }
        if (nheld == 1) {
            if (span[0] < s->path[held].start) span[0] = s->path[held].start;
            if (span[1] > s->path[held].end) span[1] = s->path[held].end;
            json_text(s, span[0], span[1], &text);
        } else {
            held = -1;
            pn_str_put(&text, s->text->p + s->at[span[0]], s->at[span[1]] - s->at[span[0]]);
        }
    }
    double f = through(s->cal, PN_CAL_FOUND_TEXT + q->type, found, 0);
    int has = f >= 0.5 && first;                     /* present, and a span read */
    if (!value) pn_str_puts(o, "{\"type\":\"text\",\"text\":");
    if (has) pn_dumps_str(o, text.p ? text.p : "");           /* an empty JSON string, cut to */
    else pn_str_puts(o, "null");
    if (!value) {
        char b[48];
        if (has) snprintf(b, sizeof b, ",\"span\":[%d,%d],\"found\":", span[0], span[1]);
        else snprintf(b, sizeof b, ",\"span\":null,\"found\":");
        pn_str_puts(o, b);
        dq_put_num(o, f);
        if (has && held >= 0) {
            pn_str_puts(o, ",\"path\":");
            pn_dumps_str(o, s->path[held].path);
        }
        pn_str_puts(o, "}");
    }
    pn_str_free(&text);
}

/* api.py answer for the untyped three: a noul's P(yes); a choice's pick, its
 * probability as the confidence, and every option's; a score's median level,
 * the top level's probability as the confidence, every level's, and the
 * levels as the legend */
static void answer_untyped(pn_str *o, pn_json_doc *d, const sq *q) {
    const double *p = q->slot[0].p;
    pn_json_node *cr = q->crit;
    int b = best_of(p, q->n), i = 0;
    if (q->kind == DQ_NOUL) {
        pn_str_puts(o, "{\"type\":\"noul\",\"noul\":");
        dq_put_num(o, p[0]);
        pn_str_puts(o, "}");
    } else if (q->kind == DQ_CHOICE) {
        pn_str_puts(o, "{\"type\":\"choice\",\"choice\":");
        for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++)
            if (i == b) pn_dumps_str(o, d->nodes[k].key);
        pn_str_puts(o, ",\"confidence\":");
        dq_put_num(o, p[b]);
        pn_str_puts(o, ",\"probabilities\":{");
        i = 0;
        for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++) {
            if (i) pn_str_puts(o, ",");
            pn_dumps_str(o, d->nodes[k].key);
            pn_str_puts(o, ":");
            dq_put_num(o, p[i]);
        }
        pn_str_puts(o, "}}");
    } else {
        char key[16];
        pn_str_puts(o, "{\"type\":\"score\",\"score\":");
        dq_put_num(o, (double)score_level(p, q->n));
        pn_str_puts(o, ",\"confidence\":");
        dq_put_num(o, p[b]);
        pn_str_puts(o, ",\"probabilities\":{");
        for (int k = 0; k < q->n; k++) {
            snprintf(key, sizeof key, "%s\"%d\":", k ? "," : "", k);
            pn_str_puts(o, key);
            dq_put_num(o, p[k]);
        }
        pn_str_puts(o, "},\"legend\":{");
        for (int k = cr->first; k >= 0; k = d->nodes[k].next, i++) {
            snprintf(key, sizeof key, "%s\"%d\":", i ? "," : "", i);
            pn_str_puts(o, key);
            pn_dumps_str(o, d->nodes[k].v.str);
        }
        pn_str_puts(o, "}}");
    }
}

static void answer(pn_str *o, pn_json_doc *d, const dset *s, const sq *q) {
    switch (q->kind) {
    case DS_MULTIPLE: answer_multiple(o, d, s, q, 0); break;
    case DS_ESTIMATE: answer_estimate(o, d, s, q, 0); break;
    case DS_BOX:      answer_box(o, s, q, 0); break;
    case DS_BOXES:    answer_boxes(o, s, q, 0); break;
    case DS_READ:     answer_read(o, s, q, 0); break;
    default:          answer_untyped(o, d, q);
    }
}

/* system_one's return value: {"answers", "usage"} */
void dset_answer(const pn_decide *r, pn_str *out) {
    pn_json_doc *d = (pn_json_doc *)&r->d;
    const dset *s = r->set;
    pn_str_puts(out, "{\"answers\":{");
    for (int i = 0; i < s->nq; i++) {
        if (i) pn_str_puts(out, ",");
        pn_dumps_str(out, s->q[i].name);
        pn_str_puts(out, ":");
        answer(out, d, s, &s->q[i]);
    }
    char u[96];
    snprintf(u, sizeof u, "},\"usage\":{\"input_tokens\":%d,\"output_tokens\":0}}", r->tokens);
    pn_str_puts(out, u);
}

int dset_get(const pn_decide *r, const char *name, pn_str *out) {
    pn_json_doc *d = (pn_json_doc *)&r->d;
    const dset *s = r->set;
    for (int i = 0; i < s->nq; i++) {
        const sq *q = &s->q[i];
        if (strcmp(q->name, name)) continue;
        const double *p = q->slot[0].p;
        int j = 0;
        switch (q->kind) {
        case DQ_NOUL:     dq_put_num(out, p[0]); break;
        case DQ_SCORE:    dq_put_num(out, (double)score_level(p, q->n)); break;
        case DQ_CHOICE:
            for (int k = q->crit->first, b = best_of(p, q->n); k >= 0; k = d->nodes[k].next, j++)
                if (j == b) pn_str_puts(out, d->nodes[k].key);
            break;
        case DS_MULTIPLE: answer_multiple(out, d, s, q, 1); break;
        case DS_ESTIMATE: answer_estimate(out, d, s, q, 1); break;
        case DS_BOX:      answer_box(out, s, q, 1); break;
        case DS_READ:     answer_read(out, s, q, 1); break;
        default:          answer_boxes(out, s, q, 1);
        }
        return 0;
    }
    return -1;
}

/* -------------------------------------------------------- calibration -- */

static const char *const CAL_NAMES[PN_CAL_TABLES] = {
    "found:text", "found:number", "found:date", "found:box", "box", "found:boxes", "boxes",
    "multiple", "estimate" };

static int cal_fail(char *why, size_t why_n, const char *fmt, const char *arg) {
    snprintf(why, why_n, fmt, arg);
    return -1;
}

/* One table: 1 to PN_CAL_KNOTS [raw, calibrated] pairs, each in [0, 1], the
 * raw values strictly increasing and the calibrated ones never falling, so
 * that through() can read it either way. */
static int cal_table(pn_json_doc *d, pn_json_node *t, double (*knot)[2], uint32_t *n, char *why,
                     size_t why_n) {
    const char *name = t->key;
    if (t->kind != PNJ_ARR || t->count < 1 || t->count > PN_CAL_KNOTS) {
        snprintf(why, why_n, "table \"%.40s\" is not a list of 1 to %d knots", name, PN_CAL_KNOTS);
        return -1;
    }
    int i = 0;
    for (int k = t->first; k >= 0; k = d->nodes[k].next, i++) {
        pn_json_node *pair = &d->nodes[k];
        pn_json_node *a = pair->kind == PNJ_ARR && pair->count == 2 ? pn_json_at(d, pair, 0) : NULL;
        pn_json_node *b = a ? pn_json_at(d, pair, 1) : NULL;
        if (!a || a->kind != PNJ_NUM || b->kind != PNJ_NUM)
            return cal_fail(why, why_n, "table \"%.40s\": a knot is not [raw, calibrated]", name);
        knot[i][0] = a->v.num;
        knot[i][1] = b->v.num;
        for (int c = 0; c < 2; c++)
            if (!(knot[i][c] >= 0 && knot[i][c] <= 1))
                return cal_fail(why, why_n, "table \"%.40s\": a value outside [0, 1]", name);
        if (i && !(knot[i][0] > knot[i - 1][0] && knot[i][1] >= knot[i - 1][1]))
            return cal_fail(why, why_n, "table \"%.40s\": knots out of order", name);
    }
    *n = (uint32_t)i;
    return 0;
}

int pn_decide_calibration(const char *json, pn_decide_cal *cal, char *why, size_t why_n) {
    memset(cal, 0, sizeof *cal);
    size_t len = strlen(json);
    /* strict JSON, every number finite: an object, its tables, a table, a knot */
    if (pn_json_check(json, len, 4, why, why_n)) return -1;
    char *src = malloc(len + 1);
    if (!src) pn_die("out of memory");
    memcpy(src, json, len + 1);
    pn_json_doc d = {0};
    int rc = 0, have = 0;
    pn_json_node *root = pn_json_parse(&d, src, 1) < 0 ? NULL : pn_json_root(&d);
    if (!root || root->kind != PNJ_OBJ) { rc = cal_fail(why, why_n, "%snot an object", ""); goto out; }
    for (int k = root->first; k >= 0 && !rc; k = d.nodes[k].next) {
        pn_json_node *v = &d.nodes[k];
        int bit = !strcmp(v->key, "default") ? 1 : !strcmp(v->key, "temperatures") ? 2
                : !strcmp(v->key, "tables") ? 4 : 0;
        if (!bit || (have & bit)) { rc = cal_fail(why, why_n, "an unknown or repeated key \"%.40s\"", v->key); break; }
        have |= bit;
        if (bit == 1) {
            if (v->kind != PNJ_NUM || !(v->v.num > 0))
                rc = cal_fail(why, why_n, "%sthe temperature is not a positive number", "");
            else cal->temperature = v->v.num;
        } else if (bit == 2) {
            /* calibration.py's per-bucket temperatures: none in d1-2B's, and
             * none read here */
            if (v->kind != PNJ_OBJ || v->count)
                rc = cal_fail(why, why_n, "%stemperatures must be {}: one temperature is read", "");
        } else if (v->kind != PNJ_OBJ) {
            rc = cal_fail(why, why_n, "%stables is not an object", "");
        } else {
            unsigned seen = 0;
            for (int t = v->first; t >= 0 && !rc; t = d.nodes[t].next) {
                pn_json_node *tb = &d.nodes[t];
                int i = 0;
                while (i < PN_CAL_TABLES && strcmp(tb->key, CAL_NAMES[i])) i++;
                if (i == PN_CAL_TABLES || (seen & 1u << i)) {
                    rc = cal_fail(why, why_n, "an unknown or repeated table \"%.40s\"", tb->key);
                    break;
                }
                seen |= 1u << i;
                rc = cal_table(&d, tb, cal->knot[i], &cal->n[i], why, why_n);
            }
        }
    }
    if (!rc && have != 7) rc = cal_fail(why, why_n, "%sdefault, temperatures and tables are each required", "");
out:
    pn_json_free(&d);
    return rc;
}
