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
 * The arguments come in two shapes:
 *
 *   json     one JSON object under the tool's schema: Hermes' {"name": N,
 *            "arguments": {...}} (Granite 4.0, SmolLM3, Aion), Llama 3.2's bare
 *            {"name": N, "parameters": {...}}, K2-Horizon's json mode.
 *   tagged   one key at a time in the family's own frame, in any order, each
 *            key once, the end refused until the required ones are written:
 *            Qwen3.5's "<parameter=K>\nV\n</parameter>\n" (LFM3's the same in
 *            added tokens), MiniCPM5's
 *            <param name="K">V</param>, Spark's (and Ling 3.0's) <arg_key>K</arg_key>
 *            <arg_value>V</arg_value>, LFM2.5's Python call f(k=V, ...),
 *            Gemma 4's call:f{k:V,...}.
 *
 * A tagged value is either raw text up to a terminator - a string in the XML
 * shapes, where the format has no escape: Qwen3.5's ends at the first
 * "\n</parameter>", the same rule vLLM's qwen3_coder parser applies, and
 * MiniCPM5's and Spark's at an added token - or a literal, which the schema
 * walker holds to its type. The walker reads JSON, and three families spell
 * literals otherwise, so their bytes reach it through a small translation
 * (`vd`): Python's (True, None, 'single quotes' with backslash escapes,
 * Python's repr of a list) for LFM2.5 and MiniCPM5, and Gemma 4's, whose
 * strings are quoted by a token of their own, <|"|>, and whose keys inside a
 * nested object are bare. What the walker is fed is OpenAI's JSON for the
 * value, so it is also what `arguments` gets.
 *
 * Inside JSON the whitespace is json.dumps's - one space after each ',' and
 * ':' outside a string, none anywhere else - because that is what the Jinja
 * replays a call with, and a call that re-renders byte for byte is one the
 * next request finds in the prefix cache. Python's repr spaces the same way;
 * Gemma 4 writes none.
 *
 * Added tokens. The JSON mask refuses every added token, so that a marker
 * inside a value can only be spelled in ordinary tokens and is data. Here
 * the family's scaffolding tokens - the opener, the closer, and the ones its
 * frame writes inside a call (Spark's <arg_key>, Gemma's <|"|>) - are allowed
 * in their positions and nowhere else as scaffolding; and inside a string
 * value - a raw one, or a JSON string the schema leaves free - any added token
 * but a stop token is allowed as the text it spells. That is a measured
 * departure from the design (docs/tool-calling.md, "What was built"): asked
 * to write a file whose content is "... </tool_call> and </think> and
 * <|im_end|>.", Qwen3.5-0.8B puts 0.95 on the added </tool_call> at that
 * point, and with it refused wrote "1 and 2 and 3" instead. Inside a call the
 * automaton is the parser, so the token cannot be misread: the value ends
 * where the format says, and the Jinja's replay of the same text tokenizes it
 * to the same added id. A stop token is still refused: let through as text the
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

/* How a literal value is spelled, which the walker reads as JSON. */
enum { VD_JSON, VD_PY, VD_GEMMA };

/* One family's call, as its Jinja writes it. Every string is literal
 * scaffolding the model writes. `open` and `close` are added tokens and
 * must be those tokens; so must `toks`, which the strings below write as the
 * bytes \001 to \007 - the scaffolding a frame spells with added tokens of its
 * own, matched by id where they stand and never by the text they spell. */
typedef struct {
    const char *lead;            /* before the first opener, when the call is
                                  * forced: Granite 4.2's newline after <think></think> */
    uint8_t     lead_opt;        /* ...which may be left out (K2-Horizon) */
    const char *open, *close;    /* NULL: no tokens around a call (Llama 3.2,
                                  * whose call is an answer starting with its pre) */
    const char *toks[7];
    const char *pre;             /* after the opener, before the name */
    const char *name_end;        /* after the name */
    int         tagged;          /* tagged arguments, or one JSON object */
    const char *key_pre, *key_end;  /* tagged: around a key */
    const char *key_bad;         /* tagged: bytes a key may not hold here */
    const char *arg_sep;         /* tagged: between two arguments */
    const char *val_end;         /* tagged: a raw string ends at the first; NULL:
                                  * every value is a literal, strings quoted */
    uint8_t     cdata;           /* tagged: a raw string may be <![CDATA[...]]> */
    const char *after_val;       /* tagged: after val_end */
    const char *fn_end;          /* tagged: after the last argument */
    int         py;              /* tagged: True/False/None, Python's spelling */
    uint8_t     vd;              /* how a literal is spelled (VD_*) */
    const char *post;            /* json: after the arguments */
    const char *list_sep;        /* the calls are a list inside one opener and
                                  * closer: between two calls (NULL: one call a block) */
    const char *list_end;        /* ...and after the last */
    const char *after_close;     /* after every closer */
    const char *sep;             /* between a closer and the next opener; NULL:
                                  * no second block */
} tc_syntax;

/* <tool_call>\n<function=N>\n<parameter=K>\nV\n</parameter>\n</function>\n
 * </tool_call>, a second call after "\n" (render_qwen35's replay) */
static const tc_syntax QWEN35 = {
    .open = "<tool_call>", .close = "</tool_call>",
    .pre = "\n<function=", .name_end = ">\n", .tagged = 1,
    .key_pre = "<parameter=", .key_end = ">\n", .val_end = "\n</parameter>",
    .after_val = "\n", .fn_end = "</function>\n", .py = 1,
    .after_close = "", .sep = "\n",
};
/* <tool_call>\n{"name": "N", "arguments": {...}}\n</tool_call> (render_granite,
 * render_smollm3) */
static const tc_syntax HERMES = {
    .open = "<tool_call>", .close = "</tool_call>",
    .pre = "\n{\"name\": \"", .name_end = "\", \"arguments\": ",
    .post = "}\n", .after_close = "", .sep = "\n",
};
/* Qwen3.5's, with a newline after every </tool_call> and one ahead of the
 * first call, where the Jinja writes the text before it (render_granite42) */
static const tc_syntax GRANITE42 = {
    .lead = "\n", .open = "<tool_call>", .close = "</tool_call>",
    .pre = "\n<function=", .name_end = ">\n", .tagged = 1,
    .key_pre = "<parameter=", .key_end = ">\n", .val_end = "\n</parameter>",
    .after_val = "\n", .fn_end = "</function>\n", .py = 1,
    .after_close = "\n", .sep = "",
};
/* Qwen3.5's with every newline gone, and JSON for a value that is not a
 * string (render_mimo) */
static const tc_syntax MIMO = {
    .open = "<tool_call>", .close = "</tool_call>",
    .pre = "<function=", .name_end = ">", .tagged = 1,
    .key_pre = "<parameter=", .key_end = ">", .val_end = "</parameter>",
    .after_val = "", .fn_end = "</function>",
    .after_close = "", .sep = "",
};

/* Qwen3.5's frame with every tag an added token - <function=, </function>,
 * <parameter= and </parameter> as well as the opener and closer - so a raw
 * string ends at a newline and the </parameter> token; a value that is not a
 * string is JSON, and two calls have a blank line between them (render_lfm3) */
static const tc_syntax LFM3 = {
    .open = "<tool_call>", .close = "</tool_call>",
    .toks = { "<function=", "</function>", "<parameter=", "</parameter>" },
    .pre = "\n\001", .name_end = ">\n", .tagged = 1,
    .key_pre = "\003", .key_end = ">\n", .val_end = "\n\004",
    .after_val = "\n", .fn_end = "\002\n", .vd = VD_JSON,
    .after_close = "", .sep = "\n\n",
};

/* Hermes' JSON between Aion's added tokens, with no newline inside them and
 * none between two calls (render_aion) */
static const tc_syntax AION = {
    .open = "<|tool_call|>", .close = "<|/tool_call|>",
    .pre = "{\"name\": \"", .name_end = "\", \"arguments\": ",
    .post = "}", .after_close = "", .sep = "",
};

/* <|tool_call_start|>[f(k='v', n=4), g()]<|tool_call_end|>: Python calls in
 * one list, each value a Python literal - a string in either quote, which the
 * model card writes double and the Jinja replays single (render_lfm2) */
static const tc_syntax LFM2 = {
    .open = "<|tool_call_start|>", .close = "<|tool_call_end|>",
    .pre = "[", .name_end = "(", .tagged = 1,
    .key_pre = "", .key_end = "=", .key_bad = "=,()[]{}'\" \\", .arg_sep = ", ",
    .after_val = "", .fn_end = ")", .vd = VD_PY,
    .list_sep = ", ", .list_end = "]", .after_close = "",
};

/* <|tool_call>call:f{k:<|"|>v<|"|>,n:4}<tool_call|>: keys bare, strings
 * between <|"|> tokens, calls back to back; the model then ends its turn by
 * asking for the results, <|tool_response> being one of its stop tokens
 * (render_gemma4) */
static const tc_syntax GEMMA4 = {
    .open = "<|tool_call>", .close = "<tool_call|>", .toks = { "<|\"|>" },
    .pre = "call:", .name_end = "{", .tagged = 1,
    .key_pre = "", .key_end = ":", .key_bad = ":,{}[] \"", .arg_sep = ",",
    .after_val = "", .fn_end = "}", .vd = VD_GEMMA,
    .after_close = "", .sep = "",
};

/* <function name="N"><param name="K">V</param></function>, a newline between
 * calls: <function, <param, </param> and </function> are added tokens, so a
 * value ends at a token, unless it opened a CDATA section, which then ends
 * at ]]> first; a value that is not a string is Python's str() of it
 * (render_chatml_think_x) */
static const tc_syntax MINICPM = {
    .open = "<function", .close = "</function>", .toks = { "<param", "</param>" },
    .pre = " name=\"", .name_end = "\">", .tagged = 1,
    .key_pre = "\001 name=\"", .key_end = "\">", .key_bad = "\"", .val_end = "\002",
    .cdata = 1, .after_val = "", .fn_end = "", .py = 1, .vd = VD_PY,
    .after_close = "", .sep = "\n",
};

/* <tool_call>N<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>, GLM's
 * shape, calls back to back: every tag an added token, so a name ends where
 * the next tag begins and a string value at </arg_value>; any other value is
 * JSON (render_spark) */
static const tc_syntax SPARK = {
    .open = "<tool_call>", .close = "</tool_call>",
    .toks = { "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>" },
    .pre = "", .name_end = "", .tagged = 1,
    .key_pre = "\001", .key_end = "\002\003", .val_end = "\004",
    .after_val = "", .fn_end = "", .vd = VD_JSON,
    .after_close = "", .sep = "",
};

/* <ifm|tool_calls>\n<ifm|tool_call>N\n<ifm|arg_key>K</ifm|arg_key>\n
 * <ifm|arg_value>V</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>, every
 * tag an added token and all of a turn's calls in the one block; a string
 * value raw, anything else JSON. A forced call may follow the reasoning
 * block's newline or not, which the 0.9B writes and the 3.7B does not
 * (render_k2) */
static const tc_syntax K2 = {
    .lead = "\n", .lead_opt = 1,
    .open = "<ifm|tool_calls>", .close = "</ifm|tool_calls>",
    .toks = { "<ifm|tool_call>", "</ifm|tool_call>", "<ifm|arg_key>", "</ifm|arg_key>",
              "<ifm|arg_value>", "</ifm|arg_value>" },
    .pre = "\n\001", .name_end = "\n", .tagged = 1,
    .key_pre = "\003", .key_end = "\004\n\005", .val_end = "\006",
    .after_val = "\n", .fn_end = "\002", .vd = VD_JSON,
    .list_sep = "\n\001", .list_end = "\n", .after_close = "",
};

/* <tool_call>N\n<arg_key>K</arg_key>\n<arg_value>V</arg_value>\n</tool_call>:
 * Spark's tokens, a newline after the name, inside each argument and ahead
 * of the closer, none between two arguments, and calls a newline apart; a
 * string value raw, anything else JSON (render_ling3). The system prompt's
 * own example puts a newline between two arguments as well; the Jinja's
 * replay of a call does not, and this is the replay. */
static const tc_syntax LING3 = {
    .open = "<tool_call>", .close = "</tool_call>",
    .toks = { "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>" },
    .pre = "", .name_end = "\n", .tagged = 1,
    .key_pre = "\001", .key_end = "\002\n\003", .val_end = "\004",
    .after_val = "", .fn_end = "\n", .vd = VD_JSON,
    .after_close = "", .sep = "\n",
};

static const tc_syntax *syntax_of(uint32_t chat_id) {
    switch (chat_id) {
    case PN_CHAT_QWEN35:    return &QWEN35;
    case PN_CHAT_GRANITE: case PN_CHAT_SMOLLM3: return &HERMES;
    case PN_CHAT_GRANITE42: return &GRANITE42;
    case PN_CHAT_MIMO:      return &MIMO;
    case PN_CHAT_LFM2: case PN_CHAT_LFM2_THINK: case PN_CHAT_LFM2_REASON: return &LFM2;
    case PN_CHAT_GEMMA4: case PN_CHAT_GEMMA4_BOLT: return &GEMMA4;
    case PN_CHAT_CHATML_THINK: case PN_CHAT_CHATML_THINK_ALL: return &MINICPM;
    case PN_CHAT_SPARK: case PN_CHAT_SPARK26: return &SPARK;
    case PN_CHAT_K2: case PN_CHAT_K2_NOBOS: return &K2;
    case PN_CHAT_LFM3:      return &LFM3;
    case PN_CHAT_AION:      return &AION;
    case PN_CHAT_LING3:     return &LING3;
    default:              return NULL;
    }
}

/* A byte of a literal against what was written: an added token of the
 * frame's arrives as 256 + its number, which no byte can match. */
#define TOK_BYTE 256
static inline int is_tok(unsigned char c) { return c >= 1 && c <= 7; }
static inline int lit_is(unsigned char c, int b) {
    return is_tok(c) ? b == TOK_BYTE + c : b == c;
}

/* --------------------------------------------------------------- table -- */

/* What a mask needs of each token without decoding it, built once per model:
 * its bytes, its first byte, and two `plain` bits - no byte that could end a
 * raw string (val_end's first), and no quote, backslash or control byte. A
 * stop token has no bytes here, and an added token is flagged: either is
 * decided by id first, and so is a scaffolding token. */
struct pn_tool_table {
    pn_tokenizer    *tok;
    const tc_syntax *syn;
    uint32_t  vocab, words;
    int32_t   open_id, close_id;
    int32_t   tok_id[7];
    int32_t   eos[PN_MAX_EOS];
    uint32_t  n_eos;
    int       follow[2];         /* the bytes a literal tagged value ends at */
    char      cdata_end[24];     /* "]]>" and val_end */
    char     *bytes;
    uint32_t *off;
    uint16_t *len;
    uint8_t  *first;
    uint64_t *raw_plain, *json_plain, *key_plain, *added, *scaf;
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
    int32_t open = syn->open ? one_added(m->tok, syn->open) : -1;
    int32_t close = syn->close ? one_added(m->tok, syn->close) : -1;
    if ((syn->open && open < 0) || (syn->close && close < 0)) return NULL;
    int32_t tid[7] = { -1, -1, -1, -1, -1, -1, -1 };
    for (int i = 0; i < 7 && syn->toks[i]; i++)
        if ((tid[i] = one_added(m->tok, syn->toks[i])) < 0) return NULL;
    double t0 = pn_time_ms();
    pn_tool_table *t = pn_alloc(sizeof *t);
    t->tok = m->tok; t->syn = syn; t->open_id = open; t->close_id = close;
    memcpy(t->tok_id, tid, sizeof tid);
    t->vocab = m->vocab;
    t->words = (t->vocab + 63) / 64;
    t->n_eos = m->n_eos > PN_MAX_EOS ? PN_MAX_EOS : m->n_eos;
    for (uint32_t i = 0; i < t->n_eos; i++) t->eos[i] = m->eos[i];
    /* a literal tagged value ends where the terminator begins, or where the
     * next argument or the call's end does; a json one where post does */
    const char *f0 = syn->tagged ? (syn->val_end ? syn->val_end : syn->arg_sep) : syn->post;
    const char *f1 = syn->tagged && !syn->val_end ? syn->fn_end : NULL;
    t->follow[0] = f0 && *f0 ? (is_tok((unsigned char)*f0) ? TOK_BYTE + *f0 : (unsigned char)*f0) : -1;
    t->follow[1] = f1 && *f1 ? (is_tok((unsigned char)*f1) ? TOK_BYTE + *f1 : (unsigned char)*f1) : -1;
    if (syn->cdata) snprintf(t->cdata_end, sizeof t->cdata_end, "]]>%s", syn->val_end);
    t->off = pn_alloc((size_t)t->vocab * sizeof *t->off);
    t->len = pn_alloc((size_t)t->vocab * sizeof *t->len);
    t->first = pn_alloc(t->vocab);
    t->raw_plain = pn_alloc((size_t)t->words * sizeof(uint64_t));
    t->json_plain = pn_alloc((size_t)t->words * sizeof(uint64_t));
    t->key_plain = pn_alloc((size_t)t->words * sizeof(uint64_t));
    t->added = pn_alloc((size_t)t->words * sizeof(uint64_t));
    t->scaf = pn_alloc((size_t)t->words * sizeof(uint64_t));
    if (open >= 0) bit_set(t->scaf, (uint32_t)open);
    if (close >= 0) bit_set(t->scaf, (uint32_t)close);
    for (int i = 0; i < 7; i++) if (tid[i] >= 0) bit_set(t->scaf, (uint32_t)tid[i]);
    unsigned char end0 = syn->tagged && syn->val_end ? (unsigned char)syn->val_end[0] : 0;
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
            if (b == end0 || (syn->cdata && b == ']')) raw = 0;
            if (b < 0x20 || b == '"' || b == '\\' || (syn->vd == VD_PY && b == '\'')) js = 0;
        }
        if (raw && syn->tagged && syn->val_end) bit_set(t->raw_plain, v);
        if (js) bit_set(t->json_plain, v);
        if (js && !memchr(buf, ':', (size_t)len)) bit_set(t->key_plain, v);
    }
    t->build_ms = pn_time_ms() - t0;
    return t;
}

void pn_tool_table_free(pn_tool_table *t) {
    if (!t) return;
    free(t->bytes); free(t->off); free(t->len); free(t->first);
    free(t->raw_plain); free(t->json_plain); free(t->key_plain); free(t->added); free(t->scaf); free(t);
}

double pn_tool_table_ms(const pn_tool_table *t) { return t->build_ms; }

/* ----------------------------------------------------- a request's tools -- */

/* A literal the model may write, and what writing it means. A set of them is
 * a run, matched like an enum: the candidates that agree with what has been
 * written are the live ones, and the one written whole is the answer. Most
 * sets are prefix-free - each candidate ends in scaffolding no name or key may
 * contain - so a whole one is the only one left. Where one is not (Spark's
 * names end where its next token begins; K2's list ends at a newline that a
 * second call also starts with) the whole one waits for the next byte or
 * token: if no longer candidate takes it, the whole one was meant. */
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
    tc_set    keys2;         /* the same after the first argument, arg_sep first */
} tc_tool;

/* What a literal set is, which says where it is and what follows it. */
enum { L_LEAD, L_PRE, L_NAME, L_KEYS, L_VAL, L_AFTERVAL, L_TERM, L_POST, L_LIST,
       L_AFTER, L_SEP, L_N };

/* Where the automaton is. The opener and the closer are tokens, not bytes,
 * and TS_NEXT is after a call, where only end of turn or another call may
 * come. */
enum { TS_OPEN, TS_LIT, TS_RAW, TS_JSON, TS_CLOSE, TS_NEXT };

typedef struct {
    uint8_t  st, set;
    uint8_t  term;           /* TS_RAW: bytes of val_end matched */
    uint8_t  cd;             /* TS_RAW, cdata: 1 the opening may be next, 2 inside */
    uint8_t  ws;             /* TS_JSON: a ',' or ':' wants its space */
    uint8_t  fresh;          /* TS_JSON: a tagged value, no byte of it yet */
    uint8_t  vq;             /* TS_JSON: inside a Python string (its quote) or
                              * a Gemma one (1) */
    uint8_t  esc;            /* ...just after a Python backslash */
    uint8_t  pl, plpos;      /* ...True, False or None being written */
    uint8_t  key;            /* ...a bare Gemma key being written */
    uint16_t pos;            /* TS_LIT: bytes matched */
    int16_t  whole;          /* TS_LIT: 1 + a candidate written whole that a
                              * longer one still shadows, or 0 */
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
static int name_ok(const char *s, int key, const char *bad) {
    if (!*s) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (key) { if (*p < 0x20 || *p == '<' || *p == '>' || (bad && strchr(bad, *p))) return 0; }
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
            if (v->kind == PNJ_STR && syn->cdata && strpbrk(v->v.str, "<&\n")) {
                pn_str_puts(&s, "<![CDATA[");
                pn_str_puts(&s, v->v.str);
                pn_str_puts(&s, "]]>");
            } else if (v->kind == PNJ_STR) pn_str_puts(&s, v->v.str);
            else if (syn->py && v->kind != PNJ_OBJ && v->kind != PNJ_ARR) pn_pystr(&s, d, v);
            else if (syn->vd == VD_PY) pn_pyrepr(&s, d, v);
            else pn_dumps(&s, d, v);
            /* a string holding the terminator could not be told from its
             * end, nor one holding a byte that stands for a token */
            if (s.p && strstr(s.p, syn->val_end)) continue;
            int odd = 0;
            for (size_t k = 0; k < s.n; k++) odd |= is_tok((unsigned char)s.p[k]);
            if (odd) continue;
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
            if (!name_ok(p->name, 1, syn->key_bad))
                return bad(err, errn, "parameter '%.60s' cannot be written in this "
                                      "model's call format", p->name);
            pn_json_node *en = pn_json_get(d, ps, "enum");
            if (!en || en->kind != PNJ_ARR) en = pn_json_get(d, ps, "const");
            uint8_t types = type_bits(d, ps);
            /* compiled whatever its kind, so an unenforced keyword is seen */
            p->node = sc_compile(tm->sc, d, ps, 1);
            /* where every value is a literal, the walker takes all of them */
            if (!syn->val_end) p->kind = PK_JSON;
            else if (en) { p->kind = PK_LIT; param_values(tm, p, d, en, types); }
            else if (types & JT_STR) p->kind = PK_RAW;
            else if (!(types & ~(JT_BOOL | JT_NULL))) { p->kind = PK_LIT; param_values(tm, p, d, NULL, types); }
            else {
                /* a JSON value - but where it may also be a boolean or null
                 * the Jinja's |string replays True, False or None, which no
                 * JSON value starts with, so the two are told apart at the
                 * first byte (Optional[int] is anyOf [integer, null]) */
                p->kind = PK_JSON;
                if (syn->py && syn->vd == VD_JSON && (types & (JT_BOOL | JT_NULL)))
                    param_values(tm, p, d, NULL, types);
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
        tt->keys2 = tt->keys;
        if (syn->arg_sep) {
            tt->keys2.c0 = tm->n_cand;
            for (int i = 0; i < tt->n_params; i++) {
                pn_str k = {0};
                pn_str_puts(&k, syn->arg_sep);
                pn_str_puts(&k, syn->key_pre ? syn->key_pre : "");
                add_lit(tm, k.p, tt->params[i].name, syn->key_end, i);
                pn_str_free(&k);
            }
            add_lit(tm, syn->fn_end, NULL, NULL, -1);
        }
    }
    if (strict && tm->sc->ignored != ign0)
        return bad(err, errn, "a tool with strict: true uses '%.60s', which this "
                              "server does not enforce", tm->sc->ignored);
    return 0;
}

static int enter(pn_tool_mode *tm, tc_state *s, int set, int emit);
static int open_call(pn_tool_mode *tm, tc_state *s, int emit);

pn_tool_mode *pn_tool_mode_new(pn_tool_table *t, pn_json_doc *d, pn_json_node *tools,
                               int choice, const char *only, int parallel,
                               char *err, size_t errn) {
    const tc_syntax *syn = t->syn;
    pn_tool_mode *tm = pn_alloc(sizeof *tm);
    tm->t = t; tm->choice = choice;
    /* a family whose replay cannot write two calls (Llama 3.2) makes one */
    tm->parallel = parallel && (syn->list_sep || syn->sep);
    tm->armed = choice == PN_TOOLS_REQUIRED;
    tm->sc = sc_new();
    int n = tools && tools->kind == PNJ_ARR ? tools->count : 0;
    if (n > 64) { bad(err, errn, "more than %s tools", "64"); goto fail; }
    tm->tools = pn_alloc((size_t)(n ? n : 1) * sizeof *tm->tools);
    for (int i = n ? tools->first : -1; i >= 0; i = d->nodes[i].next) {
        pn_json_node *fn = pn_json_get(d, &d->nodes[i], "function");
        const char *name = pn_json_str(d, fn, "name", "");
        if (!name_ok(name, 0, NULL)) { bad(err, errn, "tool name '%.60s' is not [a-zA-Z0-9_-]", name); goto fail; }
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
    if (syn->lead_opt && tm->fixed[L_LEAD].n) { add_lit(tm, "", NULL, NULL, -1); tm->fixed[L_LEAD].n++; }
    tm->fixed[L_PRE] = fixed_set(tm, syn->pre, NULL);
    if (syn->tagged) {
        tm->fixed[L_AFTERVAL] = fixed_set(tm, syn->after_val, NULL);
        if (syn->val_end) tm->fixed[L_TERM] = fixed_set(tm, syn->val_end, syn->after_val);
    } else {
        tm->fixed[L_POST] = fixed_set(tm, syn->post, NULL);
    }
    if (syn->list_sep) {
        /* the next call (candidate 0) or the list's end (1) */
        tm->fixed[L_LIST].c0 = tm->n_cand;
        add_lit(tm, syn->list_sep, NULL, NULL, 1);
        add_lit(tm, syn->list_end, NULL, NULL, 0);
        tm->fixed[L_LIST].n = 2;
    }
    tm->fixed[L_AFTER] = fixed_set(tm, syn->after_close, NULL);
    tm->fixed[L_SEP] = fixed_set(tm, syn->sep, NULL);
    tm->save = pn_alloc((PN_MAX_EOS + 2) * sizeof(float));
    tm->st.st = TS_OPEN;
    tm->st.w.sp = -1;
    /* a forced call starts where the template's own replay would */
    if (tm->armed) enter(tm, &tm->st, L_LEAD, 1);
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
    case L_KEYS: return s->seen ? tm->tools[s->tool].keys2 : tm->tools[s->tool].keys;
    case L_VAL:  return tm->tools[s->tool].params[s->prop].vals;
    default:     return tm->fixed[set];
    }
}

static void start_json(pn_tool_mode *tm, tc_state *s, int32_t node) {
    s->st = TS_JSON;
    s->ws = 0;
    s->vq = s->esc = s->pl = s->key = 0;
    s->fresh = (uint8_t)tm->t->syn->tagged;
    sc_reset(tm->sc, &s->w, node);
}

/* A call begins: an opener was written, or a list's separator. */
static void begin_call(pn_tool_mode *tm, int emit) {
    if (!emit) return;
    if (tm->n_calls == tm->cap_calls) {
        tm->cap_calls = tm->cap_calls ? tm->cap_calls * 2 : 4;
        tm->calls = realloc(tm->calls, (size_t)tm->cap_calls * sizeof *tm->calls);
        if (!tm->calls) pn_die("out of memory for tool calls");
    }
    memset(&tm->calls[tm->n_calls++], 0, sizeof *tm->calls);
}

static int open_call(pn_tool_mode *tm, tc_state *s, int emit) {
    begin_call(tm, emit);
    return enter(tm, s, L_PRE, emit);
}

/* The closer was written, or a call with none ended: every call it closes
 * is whole. */
static int close_block(pn_tool_mode *tm, tc_state *s, int emit) {
    if (emit) for (int i = 0; i < tm->n_calls; i++) tm->calls[i].done = 1;
    return enter(tm, s, L_AFTER, emit);
}

/* A call's arguments are written: a list goes on, or the block is closed. */
static int end_call(pn_tool_mode *tm, tc_state *s, int emit) {
    if (tm->t->syn->list_sep) return enter(tm, s, L_LIST, emit);
    if (tm->t->close_id >= 0) { s->st = TS_CLOSE; return JM_OK; }
    return close_block(tm, s, emit);
}

/* A literal set has been written whole, its candidate `k` (-1 for a set of
 * none): what it means, and what comes next. */
static int done(pn_tool_mode *tm, tc_state *s, int set, int k, int emit) {
    const tc_syntax *syn = tm->t->syn;
    int32_t arg = k >= 0 ? tm->cand[k].arg : -1;
    switch (set) {
    case L_LEAD:
        if (tm->t->open_id < 0) return open_call(tm, s, emit);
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
        if (arg < 0) { puts_(tm, emit, "}"); return end_call(tm, s, emit); }
        const tc_param *p = &tm->tools[s->tool].params[arg];
        if (emit) {
            if (s->seen) puts_(tm, emit, ", ");
            pn_str *a = &tm->calls[tm->n_calls - 1].args;
            pn_dumps_str(a, p->name);
            pn_str_puts(a, ": ");
        }
        s->seen |= (uint64_t)1 << arg;
        s->prop = (int16_t)arg;
        if (p->kind == PK_RAW) {
            s->st = TS_RAW; s->term = 0; s->cd = syn->cdata;
            puts_(tm, emit, "\"");
            return JM_OK;
        }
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
        return end_call(tm, s, emit);
    case L_LIST:
        if (arg == 1) { begin_call(tm, emit); return enter(tm, s, L_NAME, emit); }
        if (tm->t->close_id >= 0) { s->st = TS_CLOSE; return JM_OK; }
        return close_block(tm, s, emit);
    case L_AFTER:
        s->st = TS_NEXT;
        return JM_OK;
    case L_SEP:
        s->st = TS_OPEN;
        return JM_OK;
    }
    return JM_BAD;
}

/* A set whose live candidates include one already whole: done with it when
 * nothing longer is left, otherwise it waits (see tc_lit). */
static int settle(pn_tool_mode *tm, tc_state *s, int emit) {
    tc_set z = set_of(tm, s, s->set);
    int whole = -1, longer = 0;
    for (int i = 0; i < z.n; i++) {
        if (!((s->alive >> i) & 1)) continue;
        if (tm->cand[z.c0 + i].len == s->pos) whole = z.c0 + i;
        else longer = 1;
    }
    s->whole = 0;
    if (whole < 0) return JM_OK;
    if (!longer) return done(tm, s, s->set, whole, emit);
    s->whole = (int16_t)(whole + 1);
    return JM_OK;
}

/* A whole candidate a longer one shadowed, taken: what came next was neither. */
static int resolve(pn_tool_mode *tm, tc_state *s, int emit) {
    while (s->st == TS_LIT && s->whole) {
        int k = s->whole - 1;
        s->whole = 0;
        if (done(tm, s, s->set, k, emit) != JM_OK) return JM_BAD;
    }
    return JM_OK;
}

static int enter(pn_tool_mode *tm, tc_state *s, int set, int emit) {
    tc_set z = set_of(tm, s, set);
    if (!z.n) return done(tm, s, set, -1, emit);
    s->st = TS_LIT; s->set = (uint8_t)set; s->pos = 0; s->whole = 0;
    s->alive = z.n >= 64 ? ~(uint64_t)0 : ((uint64_t)1 << z.n) - 1;
    if (set == L_KEYS) {
        /* each key once, and the end only once the required ones are in */
        const tc_tool *tt = &tm->tools[s->tool];
        s->alive &= ~s->seen;
        if ((s->seen & tt->required) != tt->required) s->alive &= ~((uint64_t)1 << tt->n_params);
    }
    if (set == L_LIST && !tm->parallel) s->alive &= ~(uint64_t)1;
    return settle(tm, s, emit);
}

/* One walker byte of a literal value, and the json.dumps layout around it:
 * outside a string a ',' or ':' takes exactly one space and no other
 * whitespace is allowed - or, for Gemma 4, none at all. */
static int feed_js(pn_tool_mode *tm, tc_state *s, unsigned char b, int emit) {
    int str = sc_in_string(tm->sc, &s->w), compact = tm->t->syn->vd == VD_GEMMA;
    if (!str) {
        if (s->ws) { if (b != ' ') return JM_BAD; s->ws = 0; }
        else if (b == ' ' || b == '\t' || b == '\n' || b == '\r') return JM_BAD;
    }
    if (sc_feed(tm->sc, &s->w, b) != JM_OK) return JM_BAD;
    if (!str && !compact && (b == ',' || b == ':')) s->ws = 1;
    put(tm, emit, (const char *)&b, 1);
    /* `arguments` is spaced as json.dumps would, whatever the model wrote */
    if (!str && compact && (b == ',' || b == ':')) put(tm, emit, " ", 1);
    return JM_OK;
}

static int feed_jsz(pn_tool_mode *tm, tc_state *s, const char *z, int emit) {
    for (; *z; z++) if (feed_js(tm, s, (unsigned char)*z, emit) != JM_OK) return JM_BAD;
    return JM_OK;
}

/* a raw byte inside a string, escaped for the walker */
static int feed_str_byte(pn_tool_mode *tm, tc_state *s, unsigned char b, int emit) {
    char e[8];
    switch (b) {
    case '"':  return feed_jsz(tm, s, "\\\"", emit);
    case '\\': return feed_jsz(tm, s, "\\\\", emit);
    case '\n': return feed_jsz(tm, s, "\\n", emit);
    case '\r': return feed_jsz(tm, s, "\\r", emit);
    case '\t': return feed_jsz(tm, s, "\\t", emit);
    default:
        if (b < 0x20) { snprintf(e, sizeof e, "\\u%04x", b); return feed_jsz(tm, s, e, emit); }
        return feed_js(tm, s, b, emit);
    }
}

/* One byte of a literal value as the family spells it, fed to the walker as
 * JSON. Python's: True/False/None for true/false/null, a string in either
 * quote with backslash escapes, and JSON's own spellings too, which is what
 * the templates write inside a list. Gemma 4's: a string between two <|"|>
 * tokens, its bytes as they are, and a nested object's keys bare. */
static int feed_value(pn_tool_mode *tm, tc_state *s, int b, int emit) {
    static const char *const PY[3] = { "True", "False", "None" };
    static const char *const JS[3] = { "true", "false", "null" };
    switch (tm->t->syn->vd) {
    case VD_PY:
        if (b >= TOK_BYTE) return JM_BAD;
        if (s->vq) {
            if (s->esc) {
                s->esc = 0;
                switch (b) {
                case '\\': return feed_jsz(tm, s, "\\\\", emit);
                case '\'': return feed_js(tm, s, '\'', emit);
                case '"':  return feed_jsz(tm, s, "\\\"", emit);
                case 'n':  return feed_jsz(tm, s, "\\n", emit);
                case 'r':  return feed_jsz(tm, s, "\\r", emit);
                case 't':  return feed_jsz(tm, s, "\\t", emit);
                default:   return JM_BAD;
                }
            }
            if (b == '\\') { s->esc = 1; return JM_OK; }
            if (b == s->vq) { s->vq = 0; return feed_js(tm, s, '"', emit); }
            if (b < 0x20) return JM_BAD;          /* a Python literal is one line */
            return b == '"' ? feed_jsz(tm, s, "\\\"", emit) : feed_js(tm, s, (unsigned char)b, emit);
        }
        if (s->pl) {
            const char *py = PY[s->pl - 1];
            if (b != (unsigned char)py[s->plpos]) return JM_BAD;
            unsigned char c = (unsigned char)JS[s->pl - 1][s->plpos];
            if (!py[++s->plpos]) s->pl = 0;
            return feed_js(tm, s, c, emit);
        }
        if (b == '\'' || b == '"') { s->vq = (uint8_t)b; return feed_js(tm, s, '"', emit); }
        for (int i = 0; i < 3; i++)
            if (b == PY[i][0]) { s->pl = (uint8_t)(i + 1); s->plpos = 1; return feed_js(tm, s, (unsigned char)JS[i][0], emit); }
        return feed_js(tm, s, (unsigned char)b, emit);
    case VD_GEMMA:
        if (b == TOK_BYTE + 1) {                  /* <|"|> */
            if (s->key) return JM_BAD;
            s->vq = !s->vq;
            return feed_js(tm, s, '"', emit);
        }
        if (b >= TOK_BYTE) return JM_BAD;
        if (s->vq) return feed_str_byte(tm, s, (unsigned char)b, emit);
        if (s->key) {
            if (b == ':') { s->key = 0; return feed_jsz(tm, s, "\":", emit); }
            if (b == '"' || b == '\\' || b < 0x20) return JM_BAD;
            return feed_js(tm, s, (unsigned char)b, emit);
        }
        if (b != '}' && sc_key_next(&s->w)) {
            s->key = 1;
            if (feed_js(tm, s, '"', emit) != JM_OK) return JM_BAD;
        }
        return feed_js(tm, s, (unsigned char)b, emit);
    default:
        if (b >= TOK_BYTE) return JM_BAD;
        return feed_js(tm, s, (unsigned char)b, emit);
    }
}

/* One byte, or 256 + a frame token's number. A state left changed by one
 * that fails is never used: the caller works on a copy. */
static int tc_byte(pn_tool_mode *tm, tc_state *s, int b, int emit) {
    const pn_tool_table *t = tm->t;
    const tc_syntax *syn = t->syn;
    for (;;) {
        switch (s->st) {
        case TS_OPEN: case TS_CLOSE:
            return JM_BAD;                          /* a token, not bytes */
        case TS_NEXT:
            if (!tm->parallel || !syn->sep || !tm->fixed[L_SEP].n) return JM_BAD;
            enter(tm, s, L_SEP, emit);
            continue;
        case TS_LIT: {
            tc_set z = set_of(tm, s, s->set);
            uint64_t alive = 0;
            for (int i = 0; i < z.n; i++) {
                if (!((s->alive >> i) & 1)) continue;
                const tc_lit *l = &tm->cand[z.c0 + i];
                if (l->len <= s->pos || !lit_is((unsigned char)tm->lit.p[l->off + s->pos], b)) continue;
                alive |= (uint64_t)1 << i;
            }
            if (!alive) {
                if (!s->whole) return JM_BAD;
                if (resolve(tm, s, emit) != JM_OK) return JM_BAD;
                continue;                           /* the byte is what follows */
            }
            s->alive = alive;
            s->pos++;
            return settle(tm, s, emit);
        }
        case TS_RAW: {
            if (s->cd == 1) {
                /* the value's first bytes may open a CDATA section, held back
                 * until they have or have not */
                static const char OPEN[] = "<![CDATA[";
                if (b == (unsigned char)OPEN[s->term]) {
                    if (!OPEN[++s->term]) { s->cd = 2; s->term = 0; }
                    return JM_OK;
                }
                for (int i = 0; i < s->term; i++) put_esc(tm, emit, (unsigned char)OPEN[i]);
                s->cd = 0; s->term = 0;
                continue;
            }
            /* a raw string, up to the first val_end; bytes that began to
             * match it and then did not were the string's after all */
            const char *e = s->cd == 2 ? t->cdata_end : syn->val_end;
            if (lit_is((unsigned char)e[s->term], b)) {
                if (!e[++s->term]) { puts_(tm, emit, "\""); return enter(tm, s, L_AFTERVAL, emit); }
                return JM_OK;
            }
            if (b >= TOK_BYTE) return JM_BAD;       /* a token here is text, by bytes */
            for (int i = 0; i < s->term; i++) put_esc(tm, emit, (unsigned char)e[i]);
            s->term = lit_is((unsigned char)e[0], b);
            if (!s->term) put_esc(tm, emit, (unsigned char)b);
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
            if ((b == t->follow[0] || b == t->follow[1]) && !s->vq && !s->key && !s->pl
                && sc_eos_ok(tm->sc, &s->w)) {
                s->w.sp = -1;
                enter(tm, s, !syn->tagged ? L_POST : syn->val_end ? L_TERM : L_KEYS, emit);
                continue;
            }
            return feed_value(tm, s, b, emit);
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
    return s->st == TS_OPEN
        || (s->st == TS_NEXT && tm->parallel && tm->t->syn->sep && !tm->fixed[L_SEP].n);
}

/* One token: the opener, the closer and the frame's tokens by id where they
 * are scaffolding, anything else by its bytes. */
static int tc_token(pn_tool_mode *tm, tc_state *s, int32_t tok, int emit) {
    const pn_tool_table *t = tm->t;
    if (tok < 0 || (uint32_t)tok >= t->vocab) return JM_BAD;
    if (bit(t->scaf, (uint32_t)tok)) {
        tc_state p;
        tc_copy(&p, s);
        int ok = resolve(tm, &p, 0) == JM_OK;
        if (ok && tok == t->open_id && opener_here(tm, &p)) {
            if (resolve(tm, s, emit) != JM_OK) return JM_BAD;
            return open_call(tm, s, emit);
        }
        if (ok && tok == t->close_id && p.st == TS_CLOSE) {
            if (resolve(tm, s, emit) != JM_OK) return JM_BAD;
            return close_block(tm, s, emit);
        }
        for (int k = 0; k < 7; k++) {
            if (tok != t->tok_id[k]) continue;
            tc_copy(&p, s);
            if (tc_byte(tm, &p, TOK_BYTE + k + 1, 0) == JM_OK)
                return tc_byte(tm, s, TOK_BYTE + k + 1, emit);
        }
    }
    if (!t->len[tok]) return JM_BAD;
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
    int text = in_text(s);
    /* a raw string: a token with no byte that could start val_end is the
     * string's whole, unless val_end has begun and the token continues it */
    int raw = s->st == TS_RAW && s->cd != 1;
    const char *e = raw && s->cd == 2 ? t->cdata_end : t->syn->val_end;
    unsigned char next_end = raw ? (unsigned char)e[s->term] : 0;
    int free_str = s->st == TS_JSON && sc_free_string(&s->w) && !s->esc && !s->key;
    /* a bare Gemma key in an object the schema leaves free: any token with no
     * quote, backslash, control byte or ':' starts or continues it - 13 ms a
     * step on Gemma 4's 262k vocabulary run token by token (toolcheck --cost) */
    int free_key = s->st == TS_JSON && t->syn->vd == VD_GEMMA && !s->vq && sc_free_key(&s->w);
    for (uint32_t v = 0; v < V; v++) {
        if (logits[v] == -INFINITY) continue;
        uint32_t len = t->len[v];
        if (bit(t->scaf, v)) {
            tc_state p;
            tc_copy(&p, s);
            if (tc_token(tm, &p, (int32_t)v, 0) != JM_OK) logits[v] = -INFINITY;
            continue;
        }
        if (!len || (!text && bit(t->added, v))) { logits[v] = -INFINITY; continue; }
        if (raw && bit(t->raw_plain, v) && (!s->term || t->first[v] != next_end)) continue;
        if (free_str && bit(t->json_plain, v)) continue;
        if (free_key && bit(t->key_plain, v) && t->first[v] != '}') continue;
        if (!first_ok[t->first[v]]) { logits[v] = -INFINITY; continue; }
        if (len > 1 && !tc_try(tm, s, (const unsigned char *)t->bytes + t->off[v], (int)len))
            logits[v] = -INFINITY;
    }
    /* end of turn only after a whole call */
    tc_state p;
    tc_copy(&p, s);
    int end = resolve(tm, &p, 0) == JM_OK && p.st == TS_NEXT;
    for (uint32_t i = 0; i < t->n_eos; i++)
        logits[t->eos[i]] = end ? tm->save[i] : -INFINITY;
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

/* auto: whether this token starts a call. Where a family has an opener it is
 * that token; Llama 3.2 has none, and a call is an answer whose first token
 * the call's own first bytes could begin. */
int pn_tool_mode_arms(const pn_tool_mode *tm, int32_t tok, int first) {
    if (tm->armed || tm->choice != PN_TOOLS_AUTO) return 0;
    if (tm->t->open_id >= 0) return tok == tm->t->open_id;
    if (!first) return 0;
    tc_state p;
    tc_copy(&p, &tm->st);
    pn_tool_mode *m = (pn_tool_mode *)tm;          /* trial runs write nothing */
    return enter(m, &p, L_PRE, 0) == JM_OK && tc_token(m, &p, tok, 0) == JM_OK;
}

void pn_tool_mode_arm(pn_tool_mode *tm) {
    tm->armed = 1;
    if (tm->t->open_id < 0) open_call(tm, &tm->st, 1);
}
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
