/* Tool calls: what the model writes for one is a well-formed, typed call by
 * construction (docs/tool-calling.md).
 *
 * Every family here writes a call as a discriminated union whose
 * discriminator comes first - the family's opener, the tool's name, then that
 * tool's arguments, then the closer:
 *
 *     opener  name  arguments  closer  ( sep  opener ... )*  end of turn
 *
 * so the constraint is a byte automaton over the family's own scaffolding,
 * with the name matched against the request's tools the way the schema walker
 * matches an enum (a set of spellings narrowed as the prefix grows), and the
 * arguments held to that one tool's schema. No anyOf over tools, no
 * determinisation: once the name is written the schema is known.
 *
 * Two argument syntaxes, which between them carry the stage-1 families:
 *
 *   tagged   Qwen3.5: "<parameter=K>\nV\n</parameter>\n" per argument, in
 *            any order, each key once, "</function>" refused until the
 *            required ones are written. A string is raw text up to the
 *            first "\n</parameter>" - the format has no escape, so a string
 *            holding that line cannot be passed, which is the same rule
 *            vLLM's qwen3_coder parser applies - a boolean is True or False,
 *            which is what the Jinja replays (Python's str()), and any other
 *            value is JSON, written by the schema walker.
 *   json     Granite 4.0's Hermes: {"name": N, "arguments": {...}}, the
 *            arguments one JSON object under the tool's schema.
 *
 * Inside JSON the whitespace is json.dumps's - one space after each ',' and
 * ':' outside a string, none anywhere else - because that is what the Jinja
 * replays a call with, and a call that re-renders byte for byte is one the
 * next request finds in the prefix cache.
 *
 * Added tokens. The JSON mask refuses every added token, so that a marker
 * inside a value can only be spelled in ordinary tokens and is data. Here
 * the opener and the closer are allowed in their one position each, and
 * nowhere else as scaffolding; and inside a string value - a raw one, or a
 * JSON string the schema leaves free - any added token but a stop token is
 * allowed as the text it spells. That is a measured departure from the
 * design (docs/tool-calling.md, "What was built"): asked to write a file
 * whose content is "... </tool_call> and </think> and <|im_end|>.",
 * Qwen3.5-0.8B puts 0.95 on the added </tool_call> at that point, and with
 * it refused wrote "1 and 2 and 3" instead. Inside a call the automaton is
 * the parser, so the token cannot be misread: the value ends where the
 * format says, and the Jinja's replay of the same text tokenizes it to the
 * same added id. A stop token is still refused: let through as text the
 * same way, it was what the model used to end its turn from inside the
 * value, and it went on to write a whole invented next turn into the
 * argument. "<|im_end|>" in a value is spelled in ordinary tokens or not
 * at all.
 *
 * What the model writes is turned into OpenAI's `arguments` as it is
 * accepted: a key as it closes, a raw string JSON-escaped byte by byte, True
 * as true because the schema said boolean. So the server can stream argument
 * deltas without buffering a call, and the streamed bytes are the
 * non-streamed ones.
 *
 * Cost. A step's mask tries each of the 256 first bytes once, then runs only
 * the tokens whose first byte survived; inside a raw string or a free JSON
 * string every token that cannot end it is let through without a run (`plain`
 * bitsets, as in core/jsonmode.c). It is paid only while a call is being
 * written.
 */
#include "pinfer.h"
#include "tokdata.h"
#include "json.h"
#include "schema.h"
#include "chat_tools.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------- syntax -- */

/* One family's call, as its Jinja writes it. Every string is literal
 * scaffolding the model writes, except that `open` and `close` are added
 * tokens and must be those tokens. */
typedef struct {
    const char *lead;            /* before the first opener, when the call is
                                  * forced: Granite 4.2's newline after <think></think> */
    const char *open, *close;
    const char *pre;             /* after the opener, before the name */
    const char *name_end;        /* after the name */
    int         tagged;          /* tagged parameters, or one JSON object */
    const char *key_pre, *key_end;  /* tagged: around a key */
    const char *val_end;         /* tagged: a raw string ends at the first */
    const char *after_val;       /* tagged: after val_end */
    const char *fn_end;          /* tagged: after the last argument */
    int         py;              /* tagged: True/False/None, Python's spelling */
    const char *post;            /* json: after the arguments */
    const char *after_close;     /* after every closer */
    const char *sep;             /* between a closer and the next opener */
} tc_syntax;

/* <tool_call>\n<function=N>\n<parameter=K>\nV\n</parameter>\n</function>\n
 * </tool_call>, a second call after "\n" (render_qwen35's replay) */
static const tc_syntax QWEN35 = {
    "", "<tool_call>", "</tool_call>", "\n<function=", ">\n", 1,
    "<parameter=", ">\n", "\n</parameter>", "\n", "</function>\n", 1,
    NULL, "", "\n",
};
/* <tool_call>\n{"name": "N", "arguments": {...}}\n</tool_call> (render_granite) */
static const tc_syntax HERMES = {
    "", "<tool_call>", "</tool_call>", "\n{\"name\": \"", "\", \"arguments\": ", 0,
    NULL, NULL, NULL, NULL, NULL, 0,
    "}\n", "", "\n",
};

/* Qwen3.5's, with a newline after every </tool_call> and one ahead of the
 * first call, where the Jinja writes the text before it (render_granite42) */
static const tc_syntax GRANITE42 = {
    "\n", "<tool_call>", "</tool_call>", "\n<function=", ">\n", 1,
    "<parameter=", ">\n", "\n</parameter>", "\n", "</function>\n", 1,
    NULL, "\n", "",
};
/* Qwen3.5's with every newline gone, and JSON for a value that is not a
 * string (render_mimo) */
static const tc_syntax MIMO = {
    "", "<tool_call>", "</tool_call>", "<function=", ">", 1,
    "<parameter=", ">", "</parameter>", "", "</function>", 0,
    NULL, "", "",
};

static const tc_syntax *syntax_of(uint32_t chat_id) {
    switch (chat_id) {
    case PN_CHAT_QWEN35:    return &QWEN35;
    case PN_CHAT_GRANITE:   return &HERMES;
    case PN_CHAT_GRANITE42: return &GRANITE42;
    case PN_CHAT_MIMO:      return &MIMO;
    default:              return NULL;
    }
}

/* --------------------------------------------------------------- table -- */

/* What a mask needs of each token without decoding it, built once per model:
 * its bytes, its first byte, and two `plain` bits - no byte that could end a
 * raw string (val_end's first), and no quote, backslash or control byte. A
 * stop token has no bytes here, and an added token is flagged: either is
 * decided by id first. */
struct pn_tool_table {
    pn_tokenizer    *tok;
    const tc_syntax *syn;
    uint32_t  vocab, words;
    int32_t   open_id, close_id;
    int32_t   eos[PN_MAX_EOS];
    uint32_t  n_eos;
    char     *bytes;
    uint32_t *off;
    uint16_t *len;
    uint8_t  *first;
    uint64_t *raw_plain, *json_plain, *added;
    double    build_ms;
};

static inline int bit(const uint64_t *w, uint32_t i) { return (int)((w[i >> 6] >> (i & 63)) & 1); }
static inline void bit_set(uint64_t *w, uint32_t i) { w[i >> 6] |= (uint64_t)1 << (i & 63); }

static int32_t one_added(pn_tokenizer *tok, const char *s) {
    int32_t ids[4];
    int n = pn_tok_encode(tok, s, -1, ids, 4);
    return n == 1 && pn_tok_is_added(tok, ids[0]) ? ids[0] : -1;
}

pn_tool_table *pn_tool_table_new(pn_model *m) {
    const tc_syntax *syn = syntax_of(m->chat_id);
    if (!syn) return NULL;
    int32_t open = one_added(m->tok, syn->open), close = one_added(m->tok, syn->close);
    if (open < 0 || close < 0) return NULL;
    double t0 = pn_time_ms();
    pn_tool_table *t = pn_alloc(sizeof *t);
    t->tok = m->tok; t->syn = syn; t->open_id = open; t->close_id = close;
    t->vocab = m->vocab;
    t->words = (t->vocab + 63) / 64;
    t->n_eos = m->n_eos > PN_MAX_EOS ? PN_MAX_EOS : m->n_eos;
    for (uint32_t i = 0; i < t->n_eos; i++) t->eos[i] = m->eos[i];
    t->off = pn_alloc((size_t)t->vocab * sizeof *t->off);
    t->len = pn_alloc((size_t)t->vocab * sizeof *t->len);
    t->first = pn_alloc(t->vocab);
    t->raw_plain = pn_alloc((size_t)t->words * sizeof(uint64_t));
    t->json_plain = pn_alloc((size_t)t->words * sizeof(uint64_t));
    t->added = pn_alloc((size_t)t->words * sizeof(uint64_t));
    unsigned char end0 = syn->tagged ? (unsigned char)syn->val_end[0] : 0;
    size_t cap = (size_t)t->vocab * 8, n = 0;
    t->bytes = malloc(cap);
    char buf[512];
    for (uint32_t v = 0; v < t->vocab; v++) {
        int stop = 0;
        for (uint32_t i = 0; i < t->n_eos; i++) stop |= t->eos[i] == (int32_t)v;
        if (stop) continue;
        if (pn_tok_is_added(m->tok, (int32_t)v)) bit_set(t->added, v);
        int len = pn_tok_decode_piece(m->tok, (int32_t)v, buf, (int)sizeof buf);
        if (len <= 0) continue;
        if (n + (size_t)len > cap) { cap *= 2; t->bytes = realloc(t->bytes, cap); }
        if (!t->bytes) pn_die("out of memory building the tool table");
        memcpy(t->bytes + n, buf, (size_t)len);
        t->off[v] = (uint32_t)n; t->len[v] = (uint16_t)len; t->first[v] = (uint8_t)buf[0];
        n += (size_t)len;
        int raw = 1, js = 1;
        for (int i = 0; i < len; i++) {
            unsigned char b = (unsigned char)buf[i];
            if (b == end0) raw = 0;
            if (b < 0x20 || b == '"' || b == '\\') js = 0;
        }
        if (raw && syn->tagged) bit_set(t->raw_plain, v);
        if (js) bit_set(t->json_plain, v);
    }
    t->build_ms = pn_time_ms() - t0;
    return t;
}

void pn_tool_table_free(pn_tool_table *t) {
    if (!t) return;
    free(t->bytes); free(t->off); free(t->len); free(t->first);
    free(t->raw_plain); free(t->json_plain); free(t->added); free(t);
}

double pn_tool_table_ms(const pn_tool_table *t) { return t->build_ms; }

/* ----------------------------------------------------- a request's tools -- */

/* A literal the model may write, and what writing it means. A set of them is
 * a run, matched like an enum: the candidates that agree with what has been
 * written are the live ones, and the one written whole is the answer. Every
 * set here is prefix-free - each candidate ends in the same scaffolding,
 * which no name or key may contain - so a whole one is the only one left. */
typedef struct {
    uint32_t off, len;       /* the spelling, in tm->lit */
    uint32_t joff, jlen;     /* L_VAL: the value as OpenAI's JSON */
    int32_t  arg;            /* a tool, a parameter (-1: the end), a value */
} tc_lit;

typedef struct { int32_t c0, n; } tc_set;

enum { PK_RAW, PK_LIT, PK_JSON };    /* how a tagged parameter is written */

typedef struct {
    uint8_t kind;
    int32_t node;            /* PK_JSON: the walker's node */
    tc_set  vals;            /* PK_LIT: each value, val_end and after_val;
                              * PK_JSON: True/False/None where it may be one */
    char   *name;
} tc_param;

typedef struct {
    char     *name;
    int32_t   root;          /* json: the arguments' node */
    tc_param *params;        /* tagged */
    int       n_params;
    uint64_t  required;
    tc_set    keys;          /* tagged: one per parameter, then fn_end */
} tc_tool;

/* What a literal set is, which says where it is and what follows it. */
enum { L_LEAD, L_PRE, L_NAME, L_KEYS, L_VAL, L_AFTERVAL, L_TERM, L_POST, L_AFTER, L_SEP, L_N };

/* Where the automaton is. The opener and the closer are tokens, not bytes,
 * and TS_NEXT is after a call, where only end of turn or another call may
 * come. */
enum { TS_OPEN, TS_LIT, TS_RAW, TS_JSON, TS_CLOSE, TS_NEXT };

typedef struct {
    uint8_t  st, set;
    uint8_t  term;           /* TS_RAW: bytes of val_end matched */
    uint8_t  ws;             /* TS_JSON: a ',' or ':' wants its space */
    uint8_t  fresh;          /* TS_JSON: a tagged value, no byte of it yet */
    uint16_t pos;            /* TS_LIT: bytes matched */
    int16_t  tool, prop;
    uint64_t alive, seen;
    sc_state w;              /* TS_JSON; last, so a copy takes the live frames only */
} tc_state;

typedef struct { char *name; pn_str args; int done; } tc_call;

struct pn_tool_mode {
    pn_tool_table *t;
    int        choice, parallel, armed;
    sc_schema *sc;
    pn_str     lit;
    tc_lit    *cand;
    int        n_cand, cap_cand;
    tc_set     names, fixed[L_N];
    tc_tool   *tools;
    int        n_tools;
    tc_state   st;
    tc_call   *calls;
    int        n_calls, cap_calls;
    float     *save;
};

static int add_lit(pn_tool_mode *tm, const char *a, const char *b, const char *c, int32_t arg) {
    if (tm->n_cand == tm->cap_cand) {
        tm->cap_cand = tm->cap_cand ? tm->cap_cand * 2 : 32;
        tm->cand = realloc(tm->cand, (size_t)tm->cap_cand * sizeof *tm->cand);
        if (!tm->cand) pn_die("out of memory compiling tools");
    }
    tc_lit *l = &tm->cand[tm->n_cand];
    memset(l, 0, sizeof *l);
    l->off = (uint32_t)tm->lit.n;
    pn_str_puts(&tm->lit, a ? a : "");
    pn_str_puts(&tm->lit, b ? b : "");
    pn_str_puts(&tm->lit, c ? c : "");
    l->len = (uint32_t)(tm->lit.n - l->off);
    l->arg = arg;
    return tm->n_cand++;
}

/* a set of one literal; an empty one is a set of none, skipped on entry */
static tc_set fixed_set(pn_tool_mode *tm, const char *a, const char *b) {
    tc_set z = { tm->n_cand, 0 };
    if ((a && *a) || (b && *b)) { add_lit(tm, a, b, NULL, -1); z.n = 1; }
    return z;
}

static uint8_t type_word(const char *t) {
    if (!strcmp(t, "null"))    return JT_NULL;
    if (!strcmp(t, "boolean")) return JT_BOOL;
    if (!strcmp(t, "integer")) return JT_INT;
    if (!strcmp(t, "number"))  return JT_INT | JT_NUM;
    if (!strcmp(t, "string"))  return JT_STR;
    if (!strcmp(t, "array"))   return JT_ARR;
    if (!strcmp(t, "object"))  return JT_OBJ;
    return 0;
}

/* The types a schema allows, its anyOf/oneOf branches' included. */
static uint8_t type_bits(pn_json_doc *d, pn_json_node *n) {
    if (!n || n->kind != PNJ_OBJ) return JT_ANY;
    uint8_t t = 0;
    pn_json_node *ty = pn_json_get(d, n, "type");
    if (ty && ty->kind == PNJ_STR) t |= type_word(ty->v.str);
    for (int j = ty && ty->kind == PNJ_ARR ? ty->first : -1; j >= 0; j = d->nodes[j].next)
        if (d->nodes[j].kind == PNJ_STR) t |= type_word(d->nodes[j].v.str);
    static const char *const alt[2] = { "anyOf", "oneOf" };
    for (int a = 0; a < 2; a++) {
        pn_json_node *br = pn_json_get(d, n, alt[a]);
        for (int j = br && br->kind == PNJ_ARR ? br->first : -1; j >= 0; j = d->nodes[j].next)
            t |= type_bits(d, &d->nodes[j]);
    }
    return t ? t : JT_ANY;
}

/* A name or key goes into the scaffolding as it is, so it may not hold a
 * byte of the scaffolding around it; OpenAI's own rule for a tool name is
 * narrower still, [a-zA-Z0-9_-]. */
static int name_ok(const char *s, int key) {
    if (!*s) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (key) { if (*p < 0x20 || *p == '<' || *p == '>') return 0; }
        else if (!((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') ||
                   (*p >= '0' && *p <= '9') || *p == '_' || *p == '-' || *p == '.')) return 0;
    }
    return 1;
}

/* One tagged parameter's values, when they are a fixed set: an enum, or a
 * boolean or null spelled the way the family replays it. */
static void param_values(pn_tool_mode *tm, tc_param *p, pn_json_doc *d, pn_json_node *en, uint8_t types) {
    const tc_syntax *syn = tm->t->syn;
    p->vals.c0 = tm->n_cand;
    p->vals.n = 0;
    pn_str s = {0}, j = {0};
    if (en) {
        int one = en->kind != PNJ_ARR;                       /* const */
        for (int i = one ? -2 : en->first; i != -1; i = one ? -1 : d->nodes[i].next) {
            pn_json_node *v = one ? en : &d->nodes[i];
            s.n = j.n = 0;
            if (v->kind == PNJ_STR) pn_str_puts(&s, v->v.str);
            else if (syn->py && v->kind != PNJ_OBJ && v->kind != PNJ_ARR) pn_pystr(&s, d, v);
            else pn_dumps(&s, d, v);
            /* a string holding the terminator could not be told from its end */
            if (s.p && strstr(s.p, syn->val_end)) continue;
            pn_dumps(&j, d, v);
            int k = add_lit(tm, s.p, syn->val_end, syn->after_val, 0);
            tm->cand[k].joff = (uint32_t)tm->lit.n;
            pn_str_put(&tm->lit, j.p, j.n);
            tm->cand[k].jlen = (uint32_t)j.n;
            p->vals.n++;
        }
    } else {
        static const char *const py[3] = { "True", "False", "None" };
        static const char *const js[3] = { "true", "false", "null" };
        for (int i = 0; i < 3; i++) {
            if (!(types & (i < 2 ? JT_BOOL : JT_NULL))) continue;
            int k = add_lit(tm, syn->py ? py[i] : js[i], syn->val_end, syn->after_val, 0);
            tm->cand[k].joff = (uint32_t)tm->lit.n;
            pn_str_puts(&tm->lit, js[i]);
            tm->cand[k].jlen = (uint32_t)strlen(js[i]);
            p->vals.n++;
        }
    }
    pn_str_free(&s); pn_str_free(&j);
}

static int bad(char *err, size_t errn, const char *fmt, const char *a) {
    snprintf(err, errn, fmt, a);
    /* the message goes into a JSON string unescaped (core/serve.c) */
    for (char *p = err; *p; p++) if (*p == '"' || *p == '\\' || (unsigned char)*p < 0x20) *p = '?';
    return -1;
}

static int compile_tool(pn_tool_mode *tm, tc_tool *tt, pn_json_doc *d, pn_json_node *fn,
                        char *err, size_t errn) {
    const tc_syntax *syn = tm->t->syn;
    const char *ign0 = tm->sc->ignored;
    pn_json_node *params = pn_json_get(d, fn, "parameters");
    pn_json_node *st = pn_json_get(d, fn, "strict");
    int strict = st && st->kind == PNJ_BOOL && st->v.bool_;
    if (!syn->tagged) {
        tt->root = sc_compile(tm->sc, d, params, 0);
        tm->sc->nodes[tt->root].types = JT_OBJ;     /* the arguments are an object */
    } else {
        pn_json_node *props = pn_json_get(d, params, "properties");
        pn_json_node *req = pn_json_get(d, params, "required");
        int np = props && props->kind == PNJ_OBJ ? props->count : 0;
        if (np > 63) return bad(err, errn, "tool %.60s has more than 63 parameters", tt->name);
        tt->params = pn_alloc((size_t)(np ? np : 1) * sizeof *tt->params);
        for (int i = np ? props->first : -1; i >= 0; i = d->nodes[i].next) {
            pn_json_node *ps = &d->nodes[i];
            tc_param *p = &tt->params[tt->n_params++];
            p->name = strdup(ps->key ? ps->key : "");
            if (!name_ok(p->name, 1))
                return bad(err, errn, "parameter '%.60s' cannot be written in this "
                                      "model's call format", p->name);
            pn_json_node *en = pn_json_get(d, ps, "enum");
            if (!en || en->kind != PNJ_ARR) en = pn_json_get(d, ps, "const");
            uint8_t types = type_bits(d, ps);
            /* compiled whatever its kind, so an unenforced keyword is seen */
            p->node = sc_compile(tm->sc, d, ps, 1);
            if (en) { p->kind = PK_LIT; param_values(tm, p, d, en, types); }
            else if (types & JT_STR) p->kind = PK_RAW;
            else if (!(types & ~(JT_BOOL | JT_NULL))) { p->kind = PK_LIT; param_values(tm, p, d, NULL, types); }
            else {
                /* a JSON value - but where it may also be a boolean or null
                 * the Jinja's |string replays True, False or None, which no
                 * JSON value starts with, so the two are told apart at the
                 * first byte (Optional[int] is anyOf [integer, null]) */
                p->kind = PK_JSON;
                if (syn->py && (types & (JT_BOOL | JT_NULL))) param_values(tm, p, d, NULL, types);
            }
            if (p->kind == PK_LIT && !p->vals.n)
                return bad(err, errn, "parameter '%.60s' has no value this model can write", p->name);
        }
        for (int j = req && req->kind == PNJ_ARR ? req->first : -1; j >= 0; j = d->nodes[j].next) {
            if (d->nodes[j].kind != PNJ_STR) continue;
            int i = 0;
            while (i < tt->n_params && strcmp(tt->params[i].name, d->nodes[j].v.str)) i++;
            if (i < tt->n_params) tt->required |= (uint64_t)1 << i;
            else if (!tm->sc->ignored) tm->sc->ignored = "required";
        }
        tt->keys.c0 = tm->n_cand;
        for (int i = 0; i < tt->n_params; i++)
            add_lit(tm, syn->key_pre, tt->params[i].name, syn->key_end, i);
        add_lit(tm, syn->fn_end, NULL, NULL, -1);
        tt->keys.n = tt->n_params + 1;
    }
    if (strict && tm->sc->ignored != ign0)
        return bad(err, errn, "a tool with strict: true uses '%.60s', which this "
                              "server does not enforce", tm->sc->ignored);
    return 0;
}

static int enter(pn_tool_mode *tm, tc_state *s, int set, int emit);

pn_tool_mode *pn_tool_mode_new(pn_tool_table *t, pn_json_doc *d, pn_json_node *tools,
                               int choice, const char *only, int parallel,
                               char *err, size_t errn) {
    const tc_syntax *syn = t->syn;
    pn_tool_mode *tm = pn_alloc(sizeof *tm);
    tm->t = t; tm->choice = choice; tm->parallel = parallel;
    tm->armed = choice == PN_TOOLS_REQUIRED;
    tm->sc = sc_new();
    int n = tools && tools->kind == PNJ_ARR ? tools->count : 0;
    if (n > 64) { bad(err, errn, "more than %s tools", "64"); goto fail; }
    tm->tools = pn_alloc((size_t)(n ? n : 1) * sizeof *tm->tools);
    for (int i = n ? tools->first : -1; i >= 0; i = d->nodes[i].next) {
        pn_json_node *fn = pn_json_get(d, &d->nodes[i], "function");
        const char *name = pn_json_str(d, fn, "name", "");
        if (!name_ok(name, 0)) { bad(err, errn, "tool name '%.60s' is not [a-zA-Z0-9_-]", name); goto fail; }
        for (int k = 0; k < tm->n_tools; k++)
            if (!strcmp(tm->tools[k].name, name)) { bad(err, errn, "two tools are named %.60s", name); goto fail; }
        tc_tool *tt = &tm->tools[tm->n_tools++];
        tt->name = strdup(name);
        if (compile_tool(tm, tt, d, fn, err, errn) < 0) goto fail;
    }
    /* the names a call may start with: every tool, or the one tool_choice names */
    tm->names.c0 = tm->n_cand;
    for (int i = 0; i < tm->n_tools; i++)
        if (!only || !strcmp(only, tm->tools[i].name)) {
            add_lit(tm, tm->tools[i].name, syn->name_end, NULL, i);
            tm->names.n++;
        }
    if (only && !tm->names.n) { bad(err, errn, "tool_choice names %.60s, which is not in tools", only); goto fail; }
    tm->fixed[L_LEAD] = fixed_set(tm, syn->lead, NULL);
    tm->fixed[L_PRE] = fixed_set(tm, syn->pre, NULL);
    if (syn->tagged) {
        tm->fixed[L_AFTERVAL] = fixed_set(tm, syn->after_val, NULL);
        tm->fixed[L_TERM] = fixed_set(tm, syn->val_end, syn->after_val);
    } else {
        tm->fixed[L_POST] = fixed_set(tm, syn->post, NULL);
    }
    tm->fixed[L_AFTER] = fixed_set(tm, syn->after_close, NULL);
    tm->fixed[L_SEP] = fixed_set(tm, syn->sep, NULL);
    tm->save = pn_alloc((PN_MAX_EOS + 2) * sizeof(float));
    tm->st.st = TS_OPEN;
    tm->st.w.sp = -1;
    /* a forced call starts where the template's own replay would */
    if (tm->armed) enter(tm, &tm->st, L_LEAD, 0);
    return tm;
fail:
    pn_tool_mode_free(tm);
    return NULL;
}

void pn_tool_mode_free(pn_tool_mode *tm) {
    if (!tm) return;
    for (int i = 0; i < tm->n_tools; i++) {
        for (int k = 0; k < tm->tools[i].n_params; k++) free(tm->tools[i].params[k].name);
        free(tm->tools[i].params); free(tm->tools[i].name);
    }
    for (int i = 0; i < tm->n_calls; i++) { free(tm->calls[i].name); pn_str_free(&tm->calls[i].args); }
    free(tm->tools); free(tm->calls); free(tm->cand); free(tm->save);
    pn_str_free(&tm->lit);
    sc_free(tm->sc);
    free(tm);
}

/* ------------------------------------------------------------ automaton -- */

/* The call being written, and what the automaton writes into it: OpenAI's
 * `arguments`. Only the accepted path writes; a mask's trial runs pass
 * emit = 0. */
static void put(pn_tool_mode *tm, int emit, const char *b, size_t n) {
    if (emit && tm->n_calls) pn_str_put(&tm->calls[tm->n_calls - 1].args, b, n);
}
static void puts_(pn_tool_mode *tm, int emit, const char *z) { put(tm, emit, z, strlen(z)); }

/* one raw byte inside a JSON string */
static void put_esc(pn_tool_mode *tm, int emit, unsigned char b) {
    if (!emit) return;
    char e[8];
    switch (b) {
    case '"':  puts_(tm, emit, "\\\""); return;
    case '\\': puts_(tm, emit, "\\\\"); return;
    case '\n': puts_(tm, emit, "\\n");  return;
    case '\r': puts_(tm, emit, "\\r");  return;
    case '\t': puts_(tm, emit, "\\t");  return;
    default:
        if (b < 0x20) { snprintf(e, sizeof e, "\\u%04x", b); puts_(tm, emit, e); }
        else put(tm, emit, (const char *)&b, 1);
    }
}

static tc_set set_of(const pn_tool_mode *tm, const tc_state *s, int set) {
    switch (set) {
    case L_NAME: return tm->names;
    case L_KEYS: return tm->tools[s->tool].keys;
    case L_VAL:  return tm->tools[s->tool].params[s->prop].vals;
    default:     return tm->fixed[set];
    }
}

static int enter(pn_tool_mode *tm, tc_state *s, int set, int emit);

static void start_json(pn_tool_mode *tm, tc_state *s, int32_t node) {
    s->st = TS_JSON;
    s->ws = 0;
    s->fresh = (uint8_t)tm->t->syn->tagged;
    sc_reset(tm->sc, &s->w, node);
}

/* A literal set has been written whole, its candidate `k` (-1 for a set of
 * none): what it means, and what comes next. */
static int done(pn_tool_mode *tm, tc_state *s, int set, int k, int emit) {
    const tc_syntax *syn = tm->t->syn;
    int32_t arg = k >= 0 ? tm->cand[k].arg : -1;
    switch (set) {
    case L_LEAD:
        s->st = TS_OPEN;
        return JM_OK;
    case L_PRE:
        return enter(tm, s, L_NAME, emit);
    case L_NAME: {
        s->tool = (int16_t)arg;
        s->seen = 0;
        if (emit) tm->calls[tm->n_calls - 1].name = strdup(tm->tools[arg].name);
        if (!syn->tagged) { start_json(tm, s, tm->tools[arg].root); return JM_OK; }
        puts_(tm, emit, "{");
        return enter(tm, s, L_KEYS, emit);
    }
    case L_KEYS: {
        if (arg < 0) { puts_(tm, emit, "}"); s->st = TS_CLOSE; return JM_OK; }
        const tc_param *p = &tm->tools[s->tool].params[arg];
        if (emit) {
            if (s->seen) puts_(tm, emit, ", ");
            pn_str *a = &tm->calls[tm->n_calls - 1].args;
            pn_dumps_str(a, p->name);
            pn_str_puts(a, ": ");
        }
        s->seen |= (uint64_t)1 << arg;
        s->prop = (int16_t)arg;
        if (p->kind == PK_RAW) { s->st = TS_RAW; s->term = 0; puts_(tm, emit, "\""); return JM_OK; }
        if (p->kind == PK_LIT) return enter(tm, s, L_VAL, emit);
        start_json(tm, s, p->node);
        return JM_OK;
    }
    case L_VAL:
        put(tm, emit, tm->lit.p + tm->cand[k].joff, tm->cand[k].jlen);
        return enter(tm, s, L_KEYS, emit);
    case L_AFTERVAL: case L_TERM:
        return enter(tm, s, L_KEYS, emit);
    case L_POST:
        s->st = TS_CLOSE;
        return JM_OK;
    case L_AFTER:
        s->st = TS_NEXT;
        return JM_OK;
    case L_SEP:
        s->st = TS_OPEN;
        return JM_OK;
    }
    return JM_BAD;
}

static int enter(pn_tool_mode *tm, tc_state *s, int set, int emit) {
    tc_set z = set_of(tm, s, set);
    if (!z.n) return done(tm, s, set, -1, emit);
    s->st = TS_LIT; s->set = (uint8_t)set; s->pos = 0;
    s->alive = z.n >= 64 ? ~(uint64_t)0 : ((uint64_t)1 << z.n) - 1;
    if (set == L_KEYS) {
        /* each key once, and the end only once the required ones are in */
        const tc_tool *tt = &tm->tools[s->tool];
        s->alive &= ~s->seen;
        if ((s->seen & tt->required) != tt->required) s->alive &= ~((uint64_t)1 << tt->n_params);
    }
    return JM_OK;
}

/* One byte. A state left changed by a byte that fails is never used: the
 * caller works on a copy. */
static int tc_byte(pn_tool_mode *tm, tc_state *s, unsigned char b, int emit) {
    const tc_syntax *syn = tm->t->syn;
    for (;;) {
        switch (s->st) {
        case TS_OPEN: case TS_CLOSE:
            return JM_BAD;                          /* a token, not bytes */
        case TS_NEXT:
            if (!tm->parallel || !tm->fixed[L_SEP].n) return JM_BAD;
            enter(tm, s, L_SEP, emit);
            continue;
        case TS_LIT: {
            tc_set z = set_of(tm, s, s->set);
            uint64_t alive = 0;
            int whole = -1;
            for (int i = 0; i < z.n; i++) {
                if (!((s->alive >> i) & 1)) continue;
                const tc_lit *l = &tm->cand[z.c0 + i];
                if (l->len <= s->pos || (unsigned char)tm->lit.p[l->off + s->pos] != b) continue;
                alive |= (uint64_t)1 << i;
                if (l->len == (uint32_t)s->pos + 1) whole = z.c0 + i;
            }
            if (!alive) return JM_BAD;
            s->alive = alive;
            s->pos++;
            return whole >= 0 ? done(tm, s, s->set, whole, emit) : JM_OK;
        }
        case TS_RAW: {
            /* a raw string, up to the first val_end; bytes that began to
             * match it and then did not were the string's after all */
            const char *t = syn->val_end;
            if (b == (unsigned char)t[s->term]) {
                if (!t[++s->term]) { puts_(tm, emit, "\""); return enter(tm, s, L_AFTERVAL, emit); }
                return JM_OK;
            }
            for (int i = 0; i < s->term; i++) put_esc(tm, emit, (unsigned char)t[i]);
            s->term = b == (unsigned char)t[0];
            if (!s->term) put_esc(tm, emit, b);
            return JM_OK;
        }
        case TS_JSON: {
            if (s->fresh) {
                s->fresh = 0;
                if ((b == 'T' || b == 'F' || b == 'N') && tm->tools[s->tool].params[s->prop].vals.n) {
                    s->w.sp = -1;
                    enter(tm, s, L_VAL, emit);
                    continue;
                }
            }
            unsigned char follow = (unsigned char)(syn->tagged ? syn->val_end[0] : syn->post[0]);
            if (b == follow && sc_eos_ok(tm->sc, &s->w)) {
                s->w.sp = -1;
                enter(tm, s, syn->tagged ? L_TERM : L_POST, emit);
                continue;
            }
            int str = sc_in_string(tm->sc, &s->w);
            if (!str) {
                if (s->ws) { if (b != ' ') return JM_BAD; s->ws = 0; }
                else if (b == ' ' || b == '\t' || b == '\n' || b == '\r') return JM_BAD;
            }
            if (sc_feed(tm->sc, &s->w, b) != JM_OK) return JM_BAD;
            if (!str && (b == ',' || b == ':')) s->ws = 1;
            put(tm, emit, (const char *)&b, 1);
            return JM_OK;
        }
        }
        return JM_BAD;
    }
}

static void tc_copy(tc_state *dst, const tc_state *src) {
    memcpy(dst, src, offsetof(tc_state, w.f));
    if (src->w.sp >= 0)
        memcpy(dst->w.f, src->w.f, (size_t)(src->w.sp + 1) * sizeof src->w.f[0]);
}

/* Whether these bytes could come next. */
static int tc_try(pn_tool_mode *tm, const tc_state *s, const unsigned char *b, int n) {
    tc_state t;
    tc_copy(&t, s);
    for (int i = 0; i < n; i++)
        if (tc_byte(tm, &t, b[i], 0) != JM_OK) return 0;
    return 1;
}

/* Inside a string value, where an added token is the text it spells. */
static int in_text(const tc_state *s) {
    return s->st == TS_RAW || (s->st == TS_JSON && sc_free_string(&s->w));
}

static int opener_here(const pn_tool_mode *tm, const tc_state *s) {
    return s->st == TS_OPEN || (s->st == TS_NEXT && tm->parallel && !tm->fixed[L_SEP].n);
}

/* One token: the opener and the closer by id where they are scaffolding,
 * anything else by its bytes. */
static int tc_token(pn_tool_mode *tm, tc_state *s, int32_t tok, int emit) {
    const pn_tool_table *t = tm->t;
    if (tok == t->open_id && opener_here(tm, s)) {
        if (emit) {
            if (tm->n_calls == tm->cap_calls) {
                tm->cap_calls = tm->cap_calls ? tm->cap_calls * 2 : 4;
                tm->calls = realloc(tm->calls, (size_t)tm->cap_calls * sizeof *tm->calls);
                if (!tm->calls) pn_die("out of memory for tool calls");
            }
            memset(&tm->calls[tm->n_calls++], 0, sizeof *tm->calls);
        }
        return enter(tm, s, L_PRE, emit);
    }
    if (tok == t->close_id && s->st == TS_CLOSE) {
        if (emit) tm->calls[tm->n_calls - 1].done = 1;
        return enter(tm, s, L_AFTER, emit);
    }
    if (tok < 0 || (uint32_t)tok >= t->vocab || !t->len[tok]) return JM_BAD;
    if (bit(t->added, (uint32_t)tok) && !in_text(s)) return JM_BAD;
    const unsigned char *b = (const unsigned char *)t->bytes + t->off[tok];
    for (int i = 0; i < t->len[tok]; i++)
        if (tc_byte(tm, s, b[i], emit) != JM_OK) return JM_BAD;
    return JM_OK;
}

/* ----------------------------------------------------------------- mask -- */

void pn_tool_mode_mask(pn_tool_mode *tm, float *logits) {
    const pn_tool_table *t = tm->t;
    const tc_state *s = &tm->st;
    const uint32_t V = t->vocab;
    for (uint32_t i = 0; i < t->n_eos; i++) tm->save[i] = logits[t->eos[i]];

    /* a token and nothing else */
    if (s->st == TS_OPEN || s->st == TS_CLOSE) {
        int32_t id = s->st == TS_OPEN ? t->open_id : t->close_id;
        float keep = logits[id];
        for (uint32_t v = 0; v < V; v++) logits[v] = -INFINITY;
        logits[id] = keep;
        return;
    }

    uint8_t first_ok[256];
    for (int b = 0; b < 256; b++) {
        unsigned char c = (unsigned char)b;
        first_ok[b] = (uint8_t)tc_try(tm, s, &c, 1);
    }
    int open_ok = opener_here(tm, s), text = in_text(s);
    /* a raw string: a token with no byte that could start val_end is the
     * string's whole, unless val_end has begun and the token continues it */
    int raw = s->st == TS_RAW;
    unsigned char next_end = raw ? (unsigned char)t->syn->val_end[s->term] : 0;
    int free_str = s->st == TS_JSON && sc_free_string(&s->w);
    for (uint32_t v = 0; v < V; v++) {
        if (logits[v] == -INFINITY) continue;
        uint32_t len = t->len[v];
        if (open_ok && (int32_t)v == t->open_id) continue;
        if (!len || (!text && bit(t->added, v))) { logits[v] = -INFINITY; continue; }
        if (raw && bit(t->raw_plain, v) && (!s->term || t->first[v] != next_end)) continue;
        if (free_str && bit(t->json_plain, v)) continue;
        if (!first_ok[t->first[v]]) { logits[v] = -INFINITY; continue; }
        if (len > 1 && !tc_try(tm, s, (const unsigned char *)t->bytes + t->off[v], (int)len))
            logits[v] = -INFINITY;
    }
    /* end of turn only after a whole call */
    for (uint32_t i = 0; i < t->n_eos; i++)
        logits[t->eos[i]] = s->st == TS_NEXT ? tm->save[i] : -INFINITY;
}

void pn_tool_mode_accept(pn_tool_mode *tm, int32_t tok) {
    for (uint32_t i = 0; i < tm->t->n_eos; i++) if (tm->t->eos[i] == tok) return;
    /* a token the mask did not allow leaves the state where it was */
    tc_state probe;
    tc_copy(&probe, &tm->st);
    if (tc_token(tm, &probe, tok, 0) != JM_OK) return;
    tc_token(tm, &tm->st, tok, 1);
}

/* ------------------------------------------------------------- the rest -- */

void    pn_tool_mode_arm(pn_tool_mode *tm) { tm->armed = 1; }
int     pn_tool_mode_armed(const pn_tool_mode *tm) { return tm->armed; }
int     pn_tool_mode_choice(const pn_tool_mode *tm) { return tm->choice; }
int     pn_tool_mode_started(const pn_tool_mode *tm) { return tm->n_calls > 0; }
int32_t pn_tool_mode_opener(const pn_tool_mode *tm) { return tm->t->open_id; }
const char *pn_tool_mode_ignored(const pn_tool_mode *tm) { return tm->sc->ignored; }
int     pn_tool_mode_calls(const pn_tool_mode *tm) { return tm->n_calls; }

const char *pn_tool_mode_call(const pn_tool_mode *tm, int i, const char **args,
                              size_t *len, int *done) {
    const tc_call *c = &tm->calls[i];
    if (args) *args = c->args.p ? c->args.p : "";
    if (len) *len = c->args.n;
    if (done) *done = c->done;
    return c->name;
}
