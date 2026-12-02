/* Tool calling, against what the template writes and what the model writes.
 *
 *     ./tests/toolcheck models/qwen3.5-0.8b.pnf models/granite-4.0-1b.pnf
 *     ./tests/toolcheck --cost models/qwen3.5-0.8b.pnf
 *
 * The unit half needs no model: Python's json.dumps spelling of numbers and
 * strings (core/chat_tools.c), against outputs taken from CPython 3.12, and
 * the schema walker's first-byte anyOf.
 *
 * Per model, for a family whose calls the build constrains:
 *
 *   - the template's own replay is accepted. A call is rendered by pn_chat
 *     the way a client sending it back would have it rendered, tokenized as
 *     the model would see it, and fed token by token through the constraint
 *     under tool_choice "required": every token must be allowed where it
 *     stands, end of turn must be allowed after it, and the arguments the
 *     constraint writes must be json.dumps of the ones that were rendered.
 *     The calls carry every kind of value - a boolean, an integer, a float,
 *     null, a list, a nested object - and a string with a newline, quotes, a
 *     backslash, non-ASCII and the family's own markers in it.
 *   - a stop token is refused inside a value, and an added token outside one.
 *   - generations at temperature 1.0 under "required", a named tool and
 *     parallel_tool_calls false: every call is whole, names a tool, and its
 *     arguments parse and are valid under that tool's schema (the walker in
 *     core/jsonmode.c, run on the whole document); false yields one call.
 *   - "none" on a prompt that asks for the tool: no call token, no opener.
 *
 * --cost is the price of the mask per step, over the states a replayed call
 * goes through, against the same model's plain decode step.
 */
#include "pinfer.h"
#include "json.h"
#include "chat_tools.h"
#include "tokdata.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CTX     4096
#define MAX_TOK 256

static int g_bad = 0;

static void fail(const char *what, const char *why) {
    printf("FAIL %s: %s\n", what, why);
    g_bad++;
}

/* ------------------------------------------------------------ the unit -- */

static void unit_dumps(void) {
    /* json.loads(v), then json.dumps and str() of it, from CPython 3.12 */
    static const struct { const char *in, *dumps, *str; } num[] = {
        { "0.5", "0.5", "0.5" }, { "1.0", "1.0", "1.0" }, { "1e-05", "1e-05", "1e-05" },
        { "0.0001", "0.0001", "0.0001" }, { "1e16", "1e+16", "1e+16" },
        { "1e15", "1000000000000000.0", "1000000000000000.0" },
        { "123456789012345678", "123456789012345678", "123456789012345678" },
        { "-0", "0", "0" }, { "0.1", "0.1", "0.1" }, { "2.5e-3", "0.0025", "0.0025" },
        { "1E2", "100.0", "100.0" }, { "-1.5e300", "-1.5e+300", "-1.5e+300" },
        { "3.141592653589793", "3.141592653589793", "3.141592653589793" },
        { "100", "100", "100" }, { "-0.0", "-0.0", "-0.0" },
        { "12345678901234567890", "12345678901234567890", "12345678901234567890" },
        { "1.7976931348623157e308", "1.7976931348623157e+308", "1.7976931348623157e+308" },
        { "5e-324", "5e-324", "5e-324" },
        { "0.30000000000000004", "0.30000000000000004", "0.30000000000000004" },
        { "1e22", "1e+22", "1e+22" }, { "123.456", "123.456", "123.456" },
    };
    /* and a document: separators, key order, escapes, ensure_ascii off */
    static const struct { const char *in, *dumps; } doc[] = {
        { "{\"b\":[1,2.0,true,null],\"a\":{}, \"c\":[]}",
          "{\"b\": [1, 2.0, true, null], \"a\": {}, \"c\": []}" },
        { "\"q\\\" b\\\\ n\\n t\\t \\u0001 \\u007f caf\\u00e9 \\ud83d\\udc4d /\"",
          "\"q\\\" b\\\\ n\\n t\\t \\u0001 \x7f caf\xc3\xa9 \xf0\x9f\x91\x8d /\"" },
    };
    int bad = 0, n = 0;
    char buf[256];
    for (size_t i = 0; i < sizeof num / sizeof num[0]; i++, n++) {
        pn_json_doc d;
        snprintf(buf, sizeof buf, "[%s]", num[i].in);
        pn_json_parse(&d, buf, 0);
        pn_json_node *v = pn_json_at(&d, pn_json_root(&d), 0);
        pn_str a = {0}, b = {0};
        pn_dumps(&a, &d, v);
        pn_pystr(&b, &d, v);
        if (strcmp(a.p, num[i].dumps) || strcmp(b.p, num[i].str)) {
            char msg[256];
            snprintf(msg, sizeof msg, "%s: dumps %s str %s, Python %s %s",
                     num[i].in, a.p, b.p, num[i].dumps, num[i].str);
            fail("json.dumps", msg);
            bad++;
        }
        pn_str_free(&a); pn_str_free(&b);
        pn_json_free(&d);
    }
    for (size_t i = 0; i < sizeof doc / sizeof doc[0]; i++, n++) {
        pn_json_doc d;
        snprintf(buf, sizeof buf, "%s", doc[i].in);
        pn_json_parse(&d, buf, 0);
        pn_str a = {0};
        pn_dumps(&a, &d, pn_json_root(&d));
        if (strcmp(a.p, doc[i].dumps)) {
            char msg[512];
            snprintf(msg, sizeof msg, "%s -> %s", doc[i].in, a.p);
            fail("json.dumps", msg);
            bad++;
        }
        pn_str_free(&a);
        pn_json_free(&d);
    }
    if (!bad) printf("ok   json.dumps: %d values spelled as CPython spells them\n", n);
}

static int schema_ok(const char *schema, const char *text) {
    pn_json_doc d;
    char *s = strdup(schema);
    pn_json_parse(&d, s, 1);
    int ok = pn_json_schema_valid(&d, pn_json_root(&d), text, -1);
    pn_json_free(&d);
    return ok;
}

static const char *schema_check(const char *schema, char *keep, size_t n) {
    pn_json_doc d;
    char *s = strdup(schema);
    pn_json_parse(&d, s, 1);
    const char *k = pn_json_schema_check(&d, pn_json_root(&d));
    snprintf(keep, n, "%s", k ? k : "");
    pn_json_free(&d);
    return *keep ? keep : NULL;
}

static void unit_anyof(void) {
    static const char *OPT =
        "{\"type\":\"object\",\"properties\":{\"n\":{\"anyOf\":[{\"type\":\"integer\"},"
        "{\"type\":\"null\"}]},\"s\":{\"anyOf\":[{\"type\":\"string\",\"enum\":[\"a\",\"b\"]},"
        "{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}}]}},\"required\":[\"n\"],"
        "\"additionalProperties\":false}";
    static const struct { const char *text; int ok; } cases[] = {
        { "{\"n\":3}", 1 }, { "{\"n\":null}", 1 }, { "{\"n\":\"3\"}", 0 }, { "{\"n\":3.5}", 0 },
        { "{\"n\":1,\"s\":\"a\"}", 1 }, { "{\"n\":1,\"s\":\"c\"}", 0 },
        { "{\"n\":1,\"s\":[true,false]}", 1 }, { "{\"n\":1,\"s\":[1]}", 0 },
    };
    int bad = 0, n = (int)(sizeof cases / sizeof cases[0]);
    for (int i = 0; i < n; i++)
        if (schema_ok(OPT, cases[i].text) != cases[i].ok) {
            fail("anyOf", cases[i].text);
            bad++;
        }
    char k[64];
    /* branches that can start alike are not a union the walker can choose */
    if (!schema_check("{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"number\"}]}", k, sizeof k)
        || strcmp(k, "anyOf")) { fail("anyOf", "overlapping branches were not reported"); bad++; }
    if (schema_check(OPT, k, sizeof k)) { fail("anyOf", "a first-byte union was reported unenforced"); bad++; }
    if (!bad) printf("ok   anyOf: %d documents judged, overlapping branches reported\n", n);
}

/* ----------------------------------------------------------- the model -- */

static const char *TOOLS =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
    "\"description\":\"Get the current weather for a city.\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"city\":{\"type\":\"string\",\"description\":\"City name, e.g. Paris\"},"
    "\"unit\":{\"type\":\"string\",\"enum\":[\"celsius\",\"fahrenheit\"]}},"
    "\"required\":[\"city\"],\"additionalProperties\":false}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"get_time\","
    "\"description\":\"Get the current local time in a city.\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],"
    "\"additionalProperties\":false}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"book_table\","
    "\"description\":\"Book a restaurant table.\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"restaurant\":{\"type\":\"string\"},\"party_size\":{\"type\":\"integer\"},"
    "\"outdoor\":{\"type\":\"boolean\"}},\"required\":[\"restaurant\",\"party_size\",\"outdoor\"],"
    "\"additionalProperties\":false}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"write_file\","
    "\"description\":\"Write a text file.\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},"
    "\"required\":[\"path\",\"content\"],\"additionalProperties\":false}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"set_volume\","
    "\"description\":\"Set the speaker volume.\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"level\":{\"type\":\"number\"},\"steps\":{\"type\":\"integer\"},"
    "\"quiet\":{\"type\":\"boolean\"},\"curve\":{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"null\"}]},"
    "\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}},"
    "\"opts\":{\"type\":\"object\"},\"note\":{\"type\":\"string\"}},"
    "\"required\":[\"level\"],\"additionalProperties\":false}}}]";

/* Calls a client sends back, arguments as compact JSON. The last string
 * holds the families' markers, an apostrophe and a quote; a stop token is
 * the one thing that cannot be in any value, so <|im_end|> is not among
 * them, and nor are the two value terminators that are added tokens and so
 * cannot be data in their own family - Spark's </arg_value> and Gemma 4's
 * <|"|> (MiniCPM5's </param> can, inside the CDATA its template wraps it
 * in). */
static const struct { const char *name, *args; } REPLAY[] = {
    { "get_weather", "{\"city\":\"Paris\"}" },
    { "get_weather", "{\"unit\":\"fahrenheit\",\"city\":\"New York\"}" },
    { "book_table", "{\"restaurant\":\"Chez Nous\",\"party_size\":4,\"outdoor\":true}" },
    { "set_volume", "{\"level\":0.5,\"steps\":-3,\"quiet\":false,\"curve\":null,"
                    "\"tags\":[\"night\",\"caf\\u00e9\"],\"opts\":{\"fade\":true,\"ms\":250,"
                    "\"gain\":1.0,\"sub\":{\"k\":[]}}}" },
    { "write_file", "{\"path\":\"a.md\",\"content\":\"two\\nlines, \\\"quoted\\\" it's \\\\ caf\\u00e9 "
                    "<b> & </tool_call> </think> <tool_call> <|tool_call_end|> <tool_call|> "
                    "</param> </function> </ifm|tool_call> end\"}" },
};

/* Arguments as the constraint should write them: json.dumps of the parsed
 * value. */
static char *dumps_of(const char *json) {
    pn_json_doc d;
    pn_json_parse(&d, strdup(json), 1);
    pn_str s = {0};
    pn_dumps(&s, &d, pn_json_root(&d));
    pn_json_free(&d);
    return s.p;
}

/* json.dumps(x, sort_keys=True): the same value with every object's keys in
 * order, for a family whose template sorts them */
static void sort_into(pn_str *s, pn_json_doc *d, pn_json_node *n) {
    if (n->kind == PNJ_ARR) {
        pn_str_puts(s, "[");
        for (int i = n->first, k = 0; i >= 0; i = d->nodes[i].next, k++) {
            if (k) pn_str_puts(s, ", ");
            sort_into(s, d, &d->nodes[i]);
        }
        pn_str_puts(s, "]");
        return;
    }
    if (n->kind != PNJ_OBJ) { pn_dumps(s, d, n); return; }
    int idx[64], m = 0;
    for (int i = n->first; i >= 0 && m < 64; i = d->nodes[i].next) {
        int j = m++;
        while (j > 0 && strcmp(d->nodes[idx[j - 1]].key, d->nodes[i].key) > 0) { idx[j] = idx[j - 1]; j--; }
        idx[j] = i;
    }
    pn_str_puts(s, "{");
    for (int k = 0; k < m; k++) {
        if (k) pn_str_puts(s, ", ");
        pn_dumps_str(s, d->nodes[idx[k]].key);
        pn_str_puts(s, ": ");
        sort_into(s, d, &d->nodes[idx[k]]);
    }
    pn_str_puts(s, "}");
}

static char *sorted_of(const char *json) {
    pn_json_doc d;
    pn_json_parse(&d, strdup(json), 1);
    pn_str s = {0};
    sort_into(&s, &d, pn_json_root(&d));
    pn_json_free(&d);
    return s.p;
}

/* The assistant turn the template renders for `calls`, from its first byte
 * to the stop token: what the client's history says the model wrote. */
static char *turn_of(pn_model *m, const char *const *name, char *const *args, int n) {
    pn_chat *ch = pn_chat_new(m->chat_id);
    pn_chat_set_tools(ch, TOOLS);
    pn_chat_add(ch, "user", "Do it.");
    char *head = strdup(pn_chat_render(ch, 1));
    /* a family whose generation prompt opens a reasoning block (LFM2.5-2.6B,
     * K2-Horizon) replays a turn with an empty one, and the call - which the
     * constraint sees once the block is closed - starts after it */
    pn_think_spec sp;
    int opens = pn_chat_think_spec(m->chat_id, 0, NULL, &sp) && sp.prompt_opens;
    char think[96] = "";
    if (opens) snprintf(think, sizeof think, "%s%s", sp.open ? sp.open : "<think>", sp.close);
    pn_chat_add(ch, "assistant", think);
    for (int k = 0; k < n; k++) pn_chat_add_call(ch, name[k], args[k], NULL);
    const char *full = pn_chat_render(ch, 0);
    /* where the turn's own text starts: after the generation prompt, or, in
     * a template whose replay of a past turn leaves out the empty think
     * block that prompt ends in (MiniCPM5-1B), where the two part */
    size_t at = 0;
    while (head[at] && head[at] == full[at]) at++;
    if (head[at]) while (at > 0 && head[at - 1] != '\n') at--;
    char *turn = NULL;
    if (!head[at] || !strncmp(head + at, "<think>", 7)) {
        const char *t = full + at, *c = opens ? strstr(t, sp.close) : NULL;
        turn = strdup(c ? c + strlen(sp.close) : t);
    }
    free(head);
    pn_chat_free(ch);
    return turn;
}

static char *rendered_turn(pn_model *m, int k0, int nk) {
    const char *name[8];
    char *args[8];
    /* sent back as the server returned them, which is json.dumps's spelling */
    for (int k = 0; k < nk; k++) { name[k] = REPLAY[k0 + k].name; args[k] = dumps_of(REPLAY[k0 + k].args); }
    char *turn = turn_of(m, name, args, nk);
    for (int k = 0; k < nk; k++) free(args[k]);
    return turn;
}

static int is_stop(const pn_model *m, int32_t t) {
    for (uint32_t i = 0; i < m->n_eos; i++) if (m->eos[i] == t) return 1;
    return 0;
}

static pn_tool_mode *mode(pn_tool_table *tt, pn_json_doc *d, int choice, const char *only, int par) {
    char err[200];
    pn_tool_mode *tm = pn_tool_mode_new(tt, d, pn_json_root(d), choice, only, par, err, sizeof err);
    if (!tm) fail("compile", err);
    return tm;
}

static void replay_one(pn_model *m, pn_tool_table *tt, pn_json_doc *d, float *lg,
                       int k0, int nk, const char *path) {
    char what[160];
    snprintf(what, sizeof what, "%s replay of %s%s", path, REPLAY[k0].name, nk > 1 ? " and more" : "");
    char *turn = rendered_turn(m, k0, nk);
    if (!turn) { fail(what, "the rendered turn does not extend the generation prompt"); return; }
    if (!strstr(turn, REPLAY[k0].name)) {
        /* SmolLM3's Jinja drops a past turn's calls */
        printf("skip %s: the template does not replay calls\n", what);
        free(turn);
        return;
    }
    /* LFM2.5-8B-A1B's Jinja writes a string argument between quotes as it
     * is, so a newline or an apostrophe in one replays as no Python literal
     * at all, which the constraint is right to refuse; the model itself
     * writes them escaped (21 of 21 forced calls valid, 2026-12-01) */
    const char *call = strstr(turn, "<|tool_call_start|>");
    const char *end = call ? strstr(call, "<|tool_call_end|>") : NULL;
    if (m->chat_id == PN_CHAT_LFM2_REASON && end
        && (memchr(call, '\n', (size_t)(end - call)) || memchr(call, '\\', (size_t)(end - call)))) {
        printf("skip %s: the template writes a string argument unescaped, "
               "which is no Python literal\n", what);
        free(turn);
        return;
    }
    int32_t toks[2048];
    int n = pn_tok_encode(m->tok, turn, -1, toks, 2048);
    pn_tool_mode *tm = mode(tt, d, PN_TOOLS_REQUIRED, NULL, 1);
    if (!tm) { free(turn); return; }
    int i = 0, ok = 1;
    for (; i < n && !is_stop(m, toks[i]); i++) {
        for (uint32_t v = 0; v < m->vocab; v++) lg[v] = 0.0f;
        pn_tool_mode_mask(tm, lg);
        int live = 0;
        for (uint32_t v = 0; v < m->vocab && !live; v++) live = lg[v] != -INFINITY;
        if (!live || lg[toks[i]] == -INFINITY) {
            char msg[300], piece[64];
            int len = pn_tok_decode_piece(m->tok, toks[i], piece, sizeof piece - 1);
            piece[len > 0 ? len : 0] = 0;
            snprintf(msg, sizeof msg, "%s at token %d (%d \"%s\") of: %.160s",
                     live ? "refused" : "nothing allowed", i, toks[i], piece, turn);
            fail(what, msg);
            ok = 0;
            break;
        }
        pn_tool_mode_accept(tm, toks[i]);
    }
    if (ok) {
        for (uint32_t v = 0; v < m->vocab; v++) lg[v] = 0.0f;
        pn_tool_mode_mask(tm, lg);
        if (i == n || lg[toks[i]] == -INFINITY) { fail(what, "end of turn is not allowed after the calls"); ok = 0; }
    }
    if (ok && pn_tool_mode_calls(tm) != nk) { fail(what, "a different number of calls"); ok = 0; }
    for (int c = 0; ok && c < nk; c++) {
        const char *args;
        size_t len;
        int done;
        const char *name = pn_tool_mode_call(tm, c, &args, &len, &done);
        char *want = dumps_of(REPLAY[k0 + c].args);
        /* Gemma 4's template sorts the keys, so its model writes them sorted */
        int same = !strcmp(args, want);
        if (!same && (m->chat_id == PN_CHAT_GEMMA4 || m->chat_id == PN_CHAT_GEMMA4_BOLT)) {
            char *a = sorted_of(args), *b = sorted_of(want);
            same = !strcmp(a, b);
            free(a); free(b);
        }
        if (!done || !name || strcmp(name, REPLAY[k0 + c].name) || !same) {
            char msg[700];
            snprintf(msg, sizeof msg, "wrote %s(%.300s), not %s(%.300s)", name ? name : "?",
                     args, REPLAY[k0 + c].name, want);
            fail(what, msg);
            ok = 0;
        }
        free(want);
    }
    pn_tool_mode_free(tm);
    free(turn);
    if (ok) printf("ok   %s: %d tokens\n", what, i);
}

/* One step of the mask, in the state reached by feeding `prefix`. */
static float *masked_after(pn_model *m, pn_tool_mode *tm, const char *prefix, float *lg) {
    int32_t toks[512];
    int n = pn_tok_encode(m->tok, prefix, -1, toks, 512);
    for (int i = 0; i < n; i++) pn_tool_mode_accept(tm, toks[i]);
    for (uint32_t v = 0; v < m->vocab; v++) lg[v] = 0.0f;
    pn_tool_mode_mask(tm, lg);
    return lg;
}

static void rule_checks(pn_model *m, pn_tool_table *tt, pn_json_doc *d, float *lg, const char *path) {
    /* inside write_file's content: get there through the family's own spelling */
    const char *name = "write_file";
    char args[] = "{\"path\": \"a\", \"content\": \"zzz\"}";
    char *argv1[1] = { args };
    char *turn = turn_of(m, &name, argv1, 1);
    char *z = turn ? strstr(turn, "zzz") : NULL;
    if (turn && !z && !strstr(turn, name)) {
        printf("skip %s: the template does not replay calls, so no value to stand in\n", path);
        free(turn);
        return;
    }
    if (!z) { fail(path, "no zzz in the rendered call"); free(turn); return; }
    z[2] = 0;
    pn_tool_mode *tm = mode(tt, d, PN_TOOLS_REQUIRED, "write_file", 1);
    masked_after(m, tm, turn, lg);
    int bad = 0;
    for (uint32_t i = 0; i < m->n_eos; i++)
        if (lg[m->eos[i]] != -INFINITY) { fail(path, "a stop token is allowed inside a value"); bad++; }
    /* a family's own closer, wherever it is one added token, is text here */
    static const char *const CLOSERS[] = { "</tool_call>", "<|tool_call_end|>", "<tool_call|>",
                                           "</function>", "</ifm|tool_calls>" };
    for (size_t k = 0; k < sizeof CLOSERS / sizeof CLOSERS[0]; k++) {
        int32_t close[4];
        if (pn_tok_encode(m->tok, CLOSERS[k], -1, close, 4) == 1 && pn_tok_is_added(m->tok, close[0])
            && lg[close[0]] == -INFINITY) {
            char msg[96];
            snprintf(msg, sizeof msg, "%s is refused as text inside a value", CLOSERS[k]);
            fail(path, msg);
            bad++;
        }
    }
    pn_tool_mode_free(tm);
    /* right after the opener, no added token is anything but scaffolding */
    tm = mode(tt, d, PN_TOOLS_REQUIRED, NULL, 1);
    int32_t open = pn_tool_mode_opener(tm);
    pn_tool_mode_accept(tm, open);
    for (uint32_t v = 0; v < m->vocab; v++) lg[v] = 0.0f;
    pn_tool_mode_mask(tm, lg);
    int added = 0;
    for (uint32_t v = 0; v < m->vocab; v++) added += lg[v] != -INFINITY && pn_tok_is_added(m->tok, (int32_t)v);
    if (added) { fail(path, "an added token is allowed as scaffolding after the opener"); bad++; }
    pn_tool_mode_free(tm);
    if (!bad) printf("ok   %s: stop tokens refused in a value, added tokens text only inside one\n", path);
    free(turn);
}

/* A whole generation under one tool_choice; the calls are left in `tm`. */
static int generate(pn_model *m, pn_ctx *c, pn_tool_mode *tm, const char *prompt,
                    uint64_t seed, float temp, int *n_calltok, int *opener_seen) {
    pn_sampler_cfg sc = { .temperature = temp, .top_p = 0.95f, .repeat_penalty = 1.0f,
                          .seed = seed };
    pn_chat *ch = pn_chat_new(m->chat_id);
    pn_chat_set_tools(ch, TOOLS);
    pn_chat_add(ch, "user", prompt);
    int32_t *toks = pn_alloc((size_t)c->max_ctx * sizeof(int32_t));
    int n = pn_tok_encode(m->tok, pn_chat_render(ch, 1), m->bos_id, toks, (int)c->max_ctx);
    pn_ctx_reset(c);
    pn_sampler *s = pn_sampler_new(&sc, m->vocab);
    pn_gen *g = pn_gen_new(c, s, MAX_TOK, 0);
    /* thinking off, as the server's default; a family that always reasons
     * reasons first, and the call is constrained once its block closes */
    pn_think_spec th;
    if (pn_chat_think_spec(m->chat_id, 0, NULL, &th)) pn_gen_set_think(g, &th, 0);
    pn_gen_set_tools(g, tm);
    pn_gen_prompt(g, toks, n);
    *n_calltok = *opener_seen = 0;
    for (;;) {
        int32_t tok[PN_CHUNK];
        int got = pn_gen_step(g, tok, PN_CHUNK);
        if (!got) break;
        for (int i = 0; i < got; i++) {
            *n_calltok += pn_gen_kind(g, i) == PN_TOK_CALL;
            *opener_seen += tok[i] == pn_tool_mode_opener(tm);
        }
    }
    int finish = g->finish;
    pn_gen_free(g);
    pn_sampler_free(s);
    pn_chat_free(ch);
    free(toks);
    return finish;
}

/* Each finished call names a tool and its arguments are valid under it. */
static int calls_valid(pn_tool_mode *tm, pn_json_doc *d, const char *what, int *n_out) {
    int bad = 0, n = pn_tool_mode_calls(tm);
    *n_out = 0;
    for (int i = 0; i < n; i++) {
        const char *args;
        size_t len;
        int done;
        const char *name = pn_tool_mode_call(tm, i, &args, &len, &done);
        if (!done) continue;
        (*n_out)++;
        pn_json_node *params = NULL;
        for (int t = pn_json_root(d)->first; t >= 0; t = d->nodes[t].next) {
            pn_json_node *fn = pn_json_get(d, &d->nodes[t], "function");
            if (name && !strcmp(pn_json_str(d, fn, "name", ""), name)) params = pn_json_get(d, fn, "parameters");
        }
        char msg[600];
        if (!params) { snprintf(msg, sizeof msg, "called %s, not a tool", name ? name : "?"); fail(what, msg); bad++; continue; }
        if (!pn_json_valid(args, (int)len) || !pn_json_schema_valid(d, params, args, (int)len)) {
            snprintf(msg, sizeof msg, "%s(%.400s) is not valid under its schema", name, args);
            fail(what, msg);
            bad++;
        }
    }
    return bad;
}

static const char *const ASK[] = {
    "What's the weather in Paris?",
    "What time is it in Tokyo right now?",
    "Book a table at Chez Nous for 4 people, outdoors.",
    "Save a file todo.txt listing three chores, one per line.",
    "Turn the volume down to a third, quietly, tagged night.",
};

static void check_file(const char *path) {
    pn_model m;
    pn_model_load(&m, path);
    pn_tool_table *tt = pn_tool_table_new(&m);
    if (!tt) {
        printf("skip %s: %s calls are not constrained by this build\n", path, pn_chat_name(m.chat_id));
        pn_model_free(&m);
        return;
    }
    printf("%s: %s, table built in %.1f ms\n", path, pn_chat_name(m.chat_id), pn_tool_table_ms(tt));
    pn_json_doc d;
    pn_json_parse(&d, strdup(TOOLS), 1);
    float *lg = pn_alloc((size_t)m.vocab * sizeof(float));
    int nr = (int)(sizeof REPLAY / sizeof REPLAY[0]);
    for (int k = 0; k < nr; k++) replay_one(&m, tt, &d, lg, k, 1, path);
    replay_one(&m, tt, &d, lg, 0, 3, path);           /* three calls in one turn */
    rule_checks(&m, tt, &d, lg, path);

    pn_ctx *c = pn_ctx_new(&m, CTX);
    int runs = 0, calls = 0, bad = 0, capped = 0;
    double t0 = pn_time_ms();
    for (int i = 0; i < 10; i++) {
        /* required, a named tool, and required with one call only */
        int kind = i % 3;
        const char *only = kind == 1 ? (i % 2 ? "get_weather" : "book_table") : NULL;
        pn_tool_mode *tm = mode(tt, &d, PN_TOOLS_REQUIRED, only, kind != 2);
        if (!tm) continue;
        int nct, nop, n;
        int finish = generate(&m, c, tm, ASK[i % 5], (uint64_t)(i + 1), 1.0f, &nct, &nop);
        char what[160];
        snprintf(what, sizeof what, "%s seed %d (%s)", path, i + 1,
                 kind == 0 ? "required" : kind == 1 ? only : "parallel off");
        bad += calls_valid(tm, &d, what, &n);
        if (finish == PN_FINISH_LENGTH) capped++;
        else if (!n) { fail(what, "no whole call under a forced tool_choice"); bad++; }
        if (kind == 2 && n > 1) { fail(what, "more than one call with parallel_tool_calls false"); bad++; }
        if (only && n) {
            const char *nm = pn_tool_mode_call(tm, 0, NULL, NULL, NULL);
            if (strcmp(nm, only)) { fail(what, "called another tool than the named one"); bad++; }
        }
        if (i == 0 && n) {
            const char *args;
            const char *nm = pn_tool_mode_call(tm, 0, &args, NULL, NULL);
            printf("     first call: %s(%.100s)\n", nm, args);
        }
        runs++; calls += n;
        pn_tool_mode_free(tm);
    }
    if (!bad)
        printf("ok   %s: %d forced generations at temperature 1.0, %d calls, all valid, "
               "%d capped (%.1f s)\n", path, runs, calls, capped, (pn_time_ms() - t0) / 1000.0);

    /* none: the tools are in the prompt and the model is asked for one */
    pn_tool_mode *tm = mode(tt, &d, PN_TOOLS_NONE, NULL, 1);
    if (tm) {
        int nct, nop;
        generate(&m, c, tm, "What's the weather in Paris? Use the weather tool.", 7, 0.0f, &nct, &nop);
        if (nct || nop || pn_tool_mode_calls(tm)) fail(path, "tool_choice none still made a call");
        else printf("ok   %s: tool_choice none on a request for the tool: no call\n", path);
        pn_tool_mode_free(tm);
    }

    free(lg);
    pn_ctx_free(c);
    pn_json_free(&d);
    pn_tool_table_free(tt);
    pn_model_free(&m);
}

/* --cost: the mask on its own, over the states the template's replays go
 * through, against a plain decode step of the same model. The min of five
 * passes, as tests/jsoncheck does it; the logits are cleared before every
 * mask so no step inherits the last one's refusals. */
static void cost(const char *path) {
    pn_model m;
    pn_model_load(&m, path);
    pn_model_prefault(&m);
    pn_tool_table *tt = pn_tool_table_new(&m);
    if (!tt) { printf("skip --cost %s: no tool calls here\n", path); pn_model_free(&m); return; }
    pn_ctx *c = pn_ctx_new(&m, CTX);
    pn_json_doc d;
    pn_json_parse(&d, strdup(TOOLS), 1);

    /* a decode step: 64 tokens of prose, greedy, no drafting */
    double step = 0;
    for (int trial = 0; trial < 4; trial++) {
        pn_sampler_cfg sc = { .temperature = 0.0f, .top_p = 1.0f, .repeat_penalty = 1.0f };
        pn_chat *ch = pn_chat_new(m.chat_id);
        pn_chat_add(ch, "user", "Describe a river in a paragraph.");
        int32_t toks[512];
        int n = pn_tok_encode(m.tok, pn_chat_render(ch, 1), m.bos_id, toks, 512);
        pn_ctx_reset(c);
        pn_sampler *s = pn_sampler_new(&sc, m.vocab);
        pn_gen *g = pn_gen_new(c, s, 64, 0);
        pn_gen_set_draft(g, 0);
        pn_gen_prompt(g, toks, n);
        int32_t out[PN_CHUNK];
        while (pn_gen_step(g, out, PN_CHUNK)) {}
        double ms = g->ms_decode / g->n_tokens;
        if (trial && (!step || ms < step)) step = ms;
        pn_gen_free(g); pn_sampler_free(s); pn_chat_free(ch);
    }

    float *lg = pn_alloc((size_t)m.vocab * sizeof(float));
    int nr = (int)(sizeof REPLAY / sizeof REPLAY[0]);
    double best = 0, worst = 0;
    int steps = 0;
    for (int trial = 0; trial < 5; trial++) {
        double t0 = pn_time_ms(), slow = 0;
        steps = 0;
        for (int k = 0; k < nr; k++) {
            char *turn = rendered_turn(&m, k, 1);
            if (!turn || !strstr(turn, REPLAY[k].name)) { free(turn); continue; }  /* SmolLM3 */
            int32_t toks[2048];
            int n = pn_tok_encode(m.tok, turn, -1, toks, 2048);
            pn_tool_mode *tm = mode(tt, &d, PN_TOOLS_REQUIRED, NULL, 1);
            for (int i = 0; i < n && !is_stop(&m, toks[i]); i++) {
                memset(lg, 0, (size_t)m.vocab * sizeof(float));
                double a = pn_time_ms();
                pn_tool_mode_mask(tm, lg);
                double one = pn_time_ms() - a;
                if (one > slow) slow = one;
                pn_tool_mode_accept(tm, toks[i]);
                steps++;
            }
            pn_tool_mode_free(tm);
            free(turn);
        }
        double us = (pn_time_ms() - t0) * 1000.0 / steps;
        if (!best || us < best) { best = us; worst = slow * 1000.0; }
    }
    if (!steps) printf("skip --cost %s: the template replays no call to time\n", path);
    else printf("cost %s: the mask %.0f us per step on average over %d steps of replayed calls, "
           "%.0f us at worst; %.1f%% of a %.2f ms decode step\n",
           path, best, steps, worst, 100.0 * best / (step * 1000.0), step);
    free(lg);
    pn_json_free(&d);
    pn_ctx_free(c);
    pn_tool_table_free(tt);
    pn_model_free(&m);
}

int main(int argc, char **argv) {
    printf("backend: %s\n", pn_backend_name);
    unit_dumps();
    unit_anyof();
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
