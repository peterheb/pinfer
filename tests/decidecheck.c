/* core/decide.c with no model: the request parser against a malformed
 * corpus, every truncation and random mutations of a valid request, the
 * rendered prompts against Liquid's prompt.py, and the answers' arithmetic.
 *
 *     ./tests/decidecheck [tests/decide/golden.jsonl]
 *
 * The engine calls decide.c makes are stubbed here, and the tokenizer is a
 * fake one whose single tokens are what LFM2's are for every code the
 * golden set uses: a letter, " " and a letter, a digit, two digits, and
 * yes / Yes / no / No. So the binary links decide.c, json.c and
 * chat_tools.c alone, and `make check-decide-sanitize` builds the same
 * under AddressSanitizer and UndefinedBehaviorSanitizer.
 *
 * The golden files are tests/decideprompt.py's: each request with the
 * prompts Liquid's own prompt.py renders for it (d1-3B at 051bcc46), and
 * with --recipe 2 what K2-Type's encode.py lays out (K2-Type-0.9B at
 * 0648c43), each named on the command line. Recipe 2 also runs through the
 * stubs to its answer (run2): the head must be handed each </opt> row and
 * then the <decide> row, and the answers are serve.py's for the stub's
 * scores. */
#include "decide.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_bad = 0, g_n = 0;

/* ------------------------------------------------------------- stubs -- */

void pn_die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "decidecheck: pn_die: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(2);
}
void *pn_alloc(size_t n) {
    void *p = calloc(1, n ? n : 1);
    if (!p) pn_die("out of memory");
    return p;
}
size_t pn_size_add(size_t a, size_t b, const char *what) {
    if (a > (size_t)-1 - b) pn_die("%s: size overflow", what);
    return a + b;
}
size_t pn_size_mul(size_t a, size_t b, const char *what) {
    if (b && a > (size_t)-1 / b) pn_die("%s: size overflow", what);
    return a * b;
}
uint32_t pn_param_u32_or(const pn_model *m, const char *key, uint32_t dflt) {
    (void)m; (void)key; (void)dflt;
    return 1;
}
/* every prompt is one token per byte here; only the count matters */
int pn_tok_encode(pn_tokenizer *t, const char *text, int32_t bos, int32_t *out, int max_out) {
    (void)t;
    int n = 0;
    if (bos >= 0) { if (n < max_out) out[n] = bos; n++; }
    for (const char *p = text; *p; p++, n++) if (n < max_out) out[n] = (unsigned char)*p;
    return n;
}
char *pn_image_marker(const pn_model *m) { (void)m; return strdup("<image>"); }
int pn_image_expand(const pn_model *m, int32_t *toks, int n, int cap, const pn_image_embeds *e,
                    int n_img, uint32_t *at, const char **why) {
    (void)m; (void)toks; (void)cap; (void)e; (void)n_img; (void)at; (void)why;
    return n;
}
/* a "snapshot" here is the position it was taken at */
void pn_snap_restore(pn_ctx *c, const pn_snap *s) { if (s) c->pos = *(const uint32_t *)s; }
double pn_time_ms(void) { return 0; }
int pn_model_kind(const pn_model *m) { (void)m; return PN_KIND_DECIDE; }
void pn_image_resize(const uint8_t *src, uint32_t w, uint32_t h, uint8_t *dst, uint32_t ow, uint32_t oh) {
    (void)src; (void)w; (void)h;
    memset(dst, 0, (size_t)ow * oh * 3);
}

/* the logits the stub forward reads: by token id */
static float g_logit[4096];
void pn_forward_rows(pn_ctx *c, const int32_t *tokens, uint32_t n, const int32_t *rows,
                     uint32_t nrows, float *out) {
    (void)c; (void)tokens; (void)n;
    for (uint32_t i = 0; i < nrows; i++) out[i] = g_logit[rows[i] & 4095];
}

/* Recipe 2's forward: a "hidden state" of two numbers, the token and its
 * position, for each row of the chunk, so the head's stub can see which
 * rows it was handed. */
static float g_xn[2 * 64];
const float *pn_forward_hidden(pn_ctx *c, const int32_t *tokens, uint32_t n, uint32_t keep) {
    if (n > c->chunk || keep != n) pn_die("forward_hidden: %u rows of %u, chunk %u", keep, n, c->chunk);
    for (uint32_t t = 0; t < n; t++) { g_xn[2 * t] = (float)tokens[t]; g_xn[2 * t + 1] = (float)(c->pos + t); }
    c->pos += n;
    return g_xn;
}
/* the scores the stub head gives, by option; and a check that it was given
 * each </opt> row and then the <decide> row, in order */
static double g_score[300];
static int g_rows_bad;
void pn_decide_scores(pn_ctx *c, const float *h, uint32_t n, double *out) {
    const pn_model *m = c->m;
    float last = -1;
    for (uint32_t i = 0; i <= n; i++) {
        int32_t want = m->dec.mark[i < n ? DECIDE_MARK_END_OPT : DECIDE_MARK_DECIDE];
        if (h[2 * i] != (float)want || h[2 * i + 1] <= last) g_rows_bad++;
        last = h[2 * i + 1];
    }
    for (uint32_t i = 0; i < n; i++) out[i] = g_score[i];
}

/* ---------------------------------------------------------- tokenizer -- */

/* ids: a single byte is its own code, " X" is 256 + X, two digits 600 + n,
 * the six yes/no forms 900 up (YES and NO are two tokens, as in LFM2), and a
 * two-byte code point such as Ж or λ 1000 + its value, one token as LFM2
 * makes them */
static int32_t fake_one(void *ud, const char *s) {
    (void)ud;
    size_t n = strlen(s);
    if (n == 1 && (unsigned char)s[0] < 0x80) return (unsigned char)s[0];
    if (n == 2 && ((unsigned char)s[0] & 0xe0) == 0xc0 && ((unsigned char)s[1] & 0xc0) == 0x80)
        return 1000 + ((((unsigned char)s[0] & 0x1f) << 6) | ((unsigned char)s[1] & 0x3f));
    if (n == 2 && s[0] == ' ' && ((s[1] >= 'A' && s[1] <= 'Z') || (s[1] >= 'a' && s[1] <= 'z')))
        return 256 + (unsigned char)s[1];
    if (n == 2 && s[0] >= '0' && s[0] <= '9' && s[1] >= '0' && s[1] <= '9')
        return 600 + (s[0] - '0') * 10 + (s[1] - '0');
    static const char *const forms[] = { "yes", "Yes", "no", "No" };
    for (int i = 0; i < 4; i++) if (!strcmp(s, forms[i])) return 900 + i;
    return -1;
}

static const pn_decide_opts g_opts = { fake_one, NULL, NULL, 0, 0, 1 };
static const pn_decide_opts g_opts2 = { fake_one, NULL, NULL, 0, 0, 2 };
static const pn_decide_opts *g_cur = &g_opts;

/* -------------------------------------------------------------- tests -- */

static void fail(const char *what, const char *detail) {
    printf("FAIL %s: %s\n", what, detail);
    g_bad++;
}

/* A request that must be refused with `status` and a message holding `has`. */
static void refused(const char *body, int status, const char *has) {
    char why[512] = "";
    int st = 0;
    g_n++;
    pn_decide *r = pn_decide_new(body, strlen(body), g_cur, &st, why, sizeof why);
    if (r) { pn_decide_free(r); fail(body, "accepted"); return; }
    if (st != status || !strstr(why, has)) {
        char m[700];
        snprintf(m, sizeof m, "status %d \"%s\", wanted %d with \"%s\"", st, why, status, has);
        fail(body, m);
    }
}

static void malformed(void) {
    static const char Q[] = "\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"Is it?\"}}";
    char b[4096];
    #define WITH(...) (snprintf(b, sizeof b, __VA_ARGS__), b)
    /* the request rules: 400 */
    refused("{", 400, "invalid JSON");
    refused("", 400, "ends early");
    refused(WITH("{\"state\":\"x\",%s} x", Q), 400, "more after");
    refused(WITH("\xef\xbb\xbf{\"state\":\"x\",%s}", Q), 400, "byte order mark");
    refused(WITH("{\"state\":\"a\\u0000b\",%s}", Q), 400, "NUL");
    refused(WITH("{\"state\":\"\\ud800\",%s}", Q), 400, "lone high surrogate");
    refused(WITH("{\"state\":\"\\udc00x\",%s}", Q), 400, "lone low surrogate");
    refused(WITH("{\"state\":\"\\ud800\\u0041\",%s}", Q), 400, "lone high surrogate");
    refused(WITH("{\"state\":\"\xc3\",%s}", Q), 400, "invalid UTF-8");
    refused(WITH("{\"state\":\"\xc0\xaf\",%s}", Q), 400, "invalid UTF-8");
    refused(WITH("{\"state\":\"\xed\xa0\x80\",%s}", Q), 400, "invalid UTF-8");
    refused(WITH("{\"state\":\"\xf4\x90\x80\x80\",%s}", Q), 400, "invalid UTF-8");
    refused(WITH("{\"state\":\"tab\there\",%s}", Q), 400, "control character");
    refused(WITH("{\"state\":\"\\x41\",%s}", Q), 400, "unknown escape");
    refused(WITH("{\"state\":\"\\u12\",%s}", Q), 400, "four hex");
    refused(WITH("{\"state\":{\"n\":NaN},%s}", Q), 400, "not a value");
    refused(WITH("{\"state\":{\"n\":Infinity},%s}", Q), 400, "not a value");
    refused(WITH("{\"state\":{\"n\":1e400},%s}", Q), 400, "finite");
    refused(WITH("{\"state\":{\"n\":-1E+999},%s}", Q), 400, "finite");
    refused(WITH("{\"state\":{\"n\":01},%s}", Q), 400, "expected");
    refused(WITH("{\"state\":{\"n\":1.},%s}", Q), 400, "after '.'");
    refused(WITH("{\"state\":{\"n\":+1},%s}", Q), 400, "not a value");
    refused(WITH("{\"state\":{\"n\":0x10},%s}", Q), 400, "expected");
    refused(WITH("{\"state\":[1,],%s}", Q), 400, "not a value");
    refused(WITH("{\"state\":{\"a\":1,},%s}", Q), 400, "expected a key");
    refused(WITH("{'state':'x',%s}", Q), 400, "expected a key");
    {   /* 65 levels of state: one past TypeSafe's 64 */
        char deep[512] = "";
        for (int i = 0; i < 65; i++) strcat(deep, "[");
        strcat(deep, "1");
        for (int i = 0; i < 65; i++) strcat(deep, "]");
        refused(WITH("{\"state\":%s,%s}", deep, Q), 400, "state nests deeper than 64");
        /* 64 is allowed */
        char ok[512] = "";
        for (int i = 0; i < 64; i++) strcat(ok, "[");
        strcat(ok, "1");
        for (int i = 0; i < 64; i++) strcat(ok, "]");
        char why[256];
        int st;
        snprintf(b, sizeof b, "{\"state\":%s,%s}", ok, Q);
        pn_decide *r = pn_decide_new(b, strlen(b), &g_opts, &st, why, sizeof why);
        g_n++;
        if (!r) fail("64 levels of state", why);
        pn_decide_free(r);
        /* far past the parser's own depth: refused, not a stack overflow */
        static char huge[200100];
        memset(huge, '[', 100000);
        memset(huge + 100000, ']', 100000);
        refused(huge, 400, "deeper than");
    }

    /* the schema: 422 */
    refused("[]", 422, "must be an object");
    refused("\"x\"", 422, "must be an object");
    refused(WITH("{%s}", Q), 422, "state is required");
    refused(WITH("{\"state\":null,%s}", Q), 422, "must be a string, an object or an array");
    refused(WITH("{\"state\":42,%s}", Q), 422, "must be a string, an object or an array");
    refused(WITH("{\"state\":true,%s}", Q), 422, "must be a string, an object or an array");
    refused("{\"state\":\"x\"}", 422, "questions must be");
    refused("{\"state\":\"x\",\"questions\":{}}", 422, "questions must be");
    refused("{\"state\":\"x\",\"questions\":[]}", 422, "questions must be");
    refused(WITH("{\"state\":\"x\",\"model\":7,%s}", Q), 422, "model must be a string");
    refused("{\"state\":\"x\",\"questions\":{\"a\":\"Is it?\"}}", 422, "must be an object");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"instructions\":\"?\"}}}", 422, "type must be");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"maybe\",\"instructions\":\"?\"}}}",
            422, "unknown type \"maybe\"");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"box\",\"instructions\":\"?\"}}}",
            422, "a box asks where");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\"}}}", 422, "no instructions");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":null}}}",
            422, "\"a\": instructions must be a string, an object or an array");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":5}}}",
            422, "instructions must be");
    /* a noul with one side: the reference would write "No: None" */
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\","
            "\"criteria\":{\"true\":\"yes it is\"}}}}", 422, "both sides");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\","
            "\"criteria\":{\"true\":\"y\",\"false\":null}}}}", 422, "criteria.false must be");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\","
            "\"criteria\":{\"true\":\"y\",\"false\":\"n\",\"maybe\":\"m\"}}}}", 422, "both sides");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\","
            "\"criteria\":\"yes\"}}}", 422, "both sides");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\",\"instructions\":\"?\"}}}",
            422, "needs criteria");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\",\"instructions\":\"?\","
            "\"criteria\":{\"one\":null}}}}", 422, "2 to 255");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\",\"instructions\":\"?\","
            "\"criteria\":{\"\":\"empty\",\"b\":\"bee\"}}}}", 422, "name is empty");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\",\"instructions\":\"?\","
            "\"criteria\":{\"a\":1,\"b\":2}}}}", 422, "option \"a\" (or null) must be");
    {
        char *p = b + sprintf(b, "{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\","
                                  "\"instructions\":\"?\",\"criteria\":{");
        for (int i = 0; i < 256; i++) p += sprintf(p, "%s\"o%d\":null", i ? "," : "", i);
        sprintf(p, "}}}}");
        refused(b, 422, "256 options");
    }
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"score\",\"instructions\":\"?\","
            "\"criteria\":[\"only\"]}}}", 422, "a score takes 2 to 10");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"score\",\"instructions\":\"?\","
            "\"criteria\":[\"0\",\"1\",\"2\",\"3\",\"4\",\"5\",\"6\",\"7\",\"8\",\"9\",\"10\"]}}}",
            422, "11 levels");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"score\",\"instructions\":\"?\","
            "\"criteria\":{\"low\":1}}}}", 422, "a list of levels");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"score\",\"instructions\":\"?\","
            "\"criteria\":[\"low\",null]}}}", 422, "level 1 must be");
    /* duplicate keys, at the top, in the state, among the questions, the options */
    refused(WITH("{\"state\":\"x\",\"state\":\"y\",%s}", Q), 422, "\"state\" appears twice");
    refused(WITH("{\"state\":{\"k\":1,\"j\":{\"k\":2,\"k\":3}},%s}", Q), 422, "\"k\" appears twice");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\"},"
            "\"a\":{\"type\":\"noul\",\"instructions\":\"!\"}}}", 422, "\"a\" appears twice");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\",\"instructions\":\"?\","
            "\"criteria\":{\"b\":null,\"b\":\"bee\"}}}}", 422, "\"b\" appears twice");

    /* assets */
    #define IMG "{\"format\":\"png\",\"data_base64\":\"iVBORw0KGgo=\"}"
    refused(WITH("{\"state\":\"x\",\"assets\":{\"pic-1\":" IMG "},%s}", Q), 400, "referenced nowhere");
    refused(WITH("{\"state\":\"pic-1\",\"assets\":{\"pic-1\":{\"part\":\"p\"}},%s}", Q), 422, "multipart");
    refused(WITH("{\"state\":\"pic-1\",\"assets\":{\"pic-1\":{\"path\":\"/etc/passwd\"}},%s}", Q),
            422, "reads no local files");
    refused(WITH("{\"state\":\"pic-1\",\"assets\":{\"pic-1\":{\"format\":\"gif\",\"data_base64\":\"R0lG\"}},%s}", Q),
            400, "format must be");
    refused(WITH("{\"state\":\"pic-1\",\"assets\":{\"pic-1\":{\"format\":\"png\"}},%s}", Q),
            400, "needs data_base64");
    refused(WITH("{\"state\":\"pic-1\",\"assets\":{\"pic-1\":{\"format\":\"png\",\"data_base64\":"
                 "\"data:image/png;base64,iVBO\"}},%s}", Q), 400, "no data: prefix");
    refused(WITH("{\"state\":\"pic-1\",\"assets\":{\"pic-1\":{\"type\":\"audio\",\"format\":\"png\","
                 "\"data_base64\":\"iVBO\"}},%s}", Q), 422, "type must be \"image\"");
    refused(WITH("{\"state\":\" \",\"assets\":{\" \":" IMG "},%s}", Q), 400, "empty or only whitespace");
    refused(WITH("{\"state\":\"x\",\"assets\":[],%s}", Q), 422, "assets must be an object");
    refused("{\"state\":\"see pic-1\",\"assets\":{\"pic-1\":" IMG "},\"questions\":{\"a\":"
            "{\"type\":\"noul\",\"instructions\":\"Same as pic-1?\"}}}", 422, "in the state only");
    refused("{\"state\":\"x\",\"assets\":{\"pic-1\":" IMG "},\"questions\":{\"a\":"
            "{\"type\":\"choice\",\"instructions\":\"?\",\"criteria\":{\"u\":\"pic-1\",\"v\":null}}}}",
            422, "in the state only");
    {
        char *p = b + sprintf(b, "{\"state\":\"");
        for (int i = 0; i < 17; i++) p += sprintf(p, "pic-1 ");
        sprintf(p, "\",\"assets\":{\"pic-1\":" IMG "},%s}", Q);
        refused(b, 413, "more than 16 pictures");
        char ref[1100];
        memset(ref, 'r', 1025);
        ref[1025] = 0;
        snprintf(b, sizeof b, "{\"state\":\"%s\",\"assets\":{\"%s\":" IMG "},%s}", ref, ref, Q);
        refused(b, 413, "over 1024 bytes");
    }
    #undef WITH
}

/* Every truncation of a valid request is refused, and random single-byte
 * changes never crash the parser: whatever comes out is refused or renders. */
static const char g_body1[] =
    "{\"model\":\"d1\",\"state\":{\"ticket\":\"I was charged twice \\u00e9 \\ud83d\\ude00\","
    "\"photo\":\"pic-1\",\"n\":[1,2.5e-3,-0.0,true,null]},"
    "\"assets\":{\"pic-1\":{\"type\":\"image\",\"format\":\"png\",\"data_base64\":\"iVBORw0KGgo=\"}},"
    "\"questions\":{\"refund\":{\"type\":\"noul\",\"instructions\":\"Refund?\","
    "\"criteria\":{\"true\":\"asks for money back\",\"false\":{\"else\":[1,2]}}},"
    "\"team\":{\"type\":\"choice\",\"instructions\":{\"q\":\"Which team?\",\"note\":\"see `ticket`\"},"
    "\"criteria\":{\"billing\":\"Charges\",\"tech_support\":null,\"fraud\":[\"stolen\",\"card\"]}},"
    "\"urgency\":{\"type\":\"score\",\"instructions\":\"How urgent?\","
    "\"criteria\":[\"Can wait\",{\"level\":\"today\"},\"Now\"]}}}";
/* recipe 2's: no pictures, a noul with one side, a choice of one, nesting
 * render() lists and strips */
static const char g_body2[] =
    "{\"model\":\"k2\",\"state\":{\"ticket\":\"I was charged twice \\u00e9 \\ud83d\\ude00\","
    "\"n\":[1,2.5e-3,-0.0,true,null,{\"a\":[{}],\"b\":{}}]},"
    "\"questions\":{\"refund\":{\"type\":\"noul\",\"instructions\":\"Refund?\","
    "\"criteria\":{\"true\":\"  asks for money back \"}},"
    "\"team\":{\"type\":\"choice\",\"instructions\":{\"q\":\"Which team?\",\"note\":[\"see\",[\"ticket\"]]},"
    "\"criteria\":{\"billing\":\"Charges\",\"tech_support\":null,\"fraud\":[\"stolen\",\"card\"]}},"
    "\"only\":{\"type\":\"choice\",\"instructions\":\"?\",\"criteria\":{\"x\":\"\"}},"
    "\"urgency\":{\"type\":\"score\",\"instructions\":\"How urgent?\","
    "\"criteria\":[\"Can wait\",{\"level\":\"today\"},\"Now\"]}}}";

/* A recipe-2 decision through the stubs: a model whose marks are ids past
 * the fake tokenizer's, a chunk of 8 so a question takes several, and the
 * snapshot the position the state ends at. 0 and the answer in *out, or -1
 * when trunk or finish refuse it. */
static int run2(pn_decide *r, pn_str *out) {
    static pn_model m;
    static pn_ctx c;
    static int32_t toks[4097];
    m.bos_id = 2;
    m.hidden = 2;
    for (int i = 0; i < 5; i++) m.dec.mark[i] = 3000 + i;
    m.dec.opt_tokens = 128;
    m.dec.max_state = 2000;
    m.hdr.name[0] = 'k'; m.hdr.name[1] = '2'; m.hdr.name[2] = 0;
    c.m = &m;
    c.max_ctx = 4096;
    c.chunk = 8;
    c.pos = 0;
    char why[512];
    int held;
    int n = pn_decide_trunk(r, &m, NULL, toks, 4097, NULL, &held, why, sizeof why);
    if (n < 0) return -1;
    if (held != n || toks[0] != 2 || toks[1] != 3000) { fail("recipe 2's trunk", "not BOS, <state>, the state"); return -1; }
    c.pos = (uint32_t)n;
    uint32_t snap = (uint32_t)n;
    g_rows_bad = 0;
    if (pn_decide_finish(r, &c, toks, n, (const pn_snap *)&snap, why, sizeof why)) return -1;
    if (g_rows_bad) fail("recipe 2's readout", "the head was not given each </opt> and then <decide>");
    pn_decide_answer(r, out);
    return 0;
}

static void truncations(const pn_decide_opts *o, const char *body) {
    char why[512];
    int st;
    size_t n = strlen(body);
    pn_decide *r = pn_decide_new(body, n, o, &st, why, sizeof why);
    g_n++;
    if (!r) { fail("the full request", why); return; }
    pn_decide_free(r);
    for (size_t k = 0; k < n; k++) {
        g_n++;
        r = pn_decide_new(body, k, o, &st, why, sizeof why);
        if (r) { pn_decide_free(r); fail("a truncation", "accepted"); }
        else if (st != 400) { fail("a truncation", why); }
    }
    char *m = malloc(n + 1);
    uint32_t seed = 12345;
    int took = 0;
    for (int it = 0; it < 20000; it++) {
        memcpy(m, body, n + 1);
        for (int j = 0; j < 1 + (int)(seed % 3); j++) {
            seed = seed * 1664525u + 1013904223u;
            size_t at = (seed >> 8) % n;
            seed = seed * 1664525u + 1013904223u;
            m[at] = (char)(seed >> 24);
        }
        g_n++;
        r = pn_decide_new(m, n, o, &st, why, sizeof why);
        if (r) {
            took++;
            for (int q = 0; q < pn_decide_questions(r); q++) {
                pn_str s = {0};
                pn_decide_prompt(r, q, "<image>", &s);
                pn_str_free(&s);
            }
            if (o->recipe == 2) {
                pn_str s = {0};
                if (run2(r, &s) == 0 && !s.n) fail("a mutation", "no answer");
                pn_str_free(&s);
            }
            pn_decide_free(r);
        } else if (st != 400 && st != 413 && st != 422) fail("a mutation", "no status");
    }
    free(m);
    printf("decidecheck: recipe %d: %zu truncations refused; 20000 mutations, %d still valid and "
           "rendered\n", o->recipe, n, took);
}

/* One line, without getline, which the Windows C library does not have. */
static char *read_line(FILE *f) {
    size_t n = 0, cap = 256;
    char *s = malloc(cap);
    int ch;
    if (!s) return NULL;
    while ((ch = fgetc(f)) != EOF && ch != '\n') {
        if (n + 1 >= cap) {
            char *t = realloc(s, cap *= 2);
            if (!t) { free(s); return NULL; }
            s = t;
        }
        s[n++] = (char)ch;
    }
    if (ch == EOF && n == 0) { free(s); return NULL; }
    s[n] = 0;
    return s;
}

/* The prompts against Liquid's: tests/decideprompt.py's golden file. */
static void golden(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fail(path, "cannot open"); return; }
    char *line;
    int lines = 0, prompts = 0;
    for (; (line = read_line(f)) != NULL; free(line)) {
        pn_json_doc d;
        if (pn_json_parse(&d, line, 0) < 0) { fail(path, "not JSON"); continue; }
        pn_json_node *root = pn_json_root(&d);
        pn_json_node *req = pn_json_get(&d, root, "request");
        pn_json_node *want = pn_json_get(&d, root, "prompts");
        const char *body = pn_json_str(&d, root, "body", NULL);
        lines++;
        if (!req || !want || !body) { fail(path, "a line without request, body and prompts"); pn_json_free(&d); continue; }
        char why[512];
        int st;
        g_n++;
        int recipe = (int)pn_json_num(&d, root, "recipe", 1);
        const char *bos = pn_json_str(&d, root, "bos", "<|startoftext|>");
        pn_decide *r = pn_decide_new(body, strlen(body), recipe == 2 ? &g_opts2 : &g_opts, &st, why,
                                     sizeof why);
        if (!r) { fail(body, why); pn_json_free(&d); continue; }
        if (pn_decide_questions(r) != want->count) fail(body, "a different number of questions");
        int i = 0;
        for (int k = want->first; k >= 0 && i < pn_decide_questions(r); k = d.nodes[k].next, i++) {
            pn_str s = {0};
            pn_str_puts(&s, bos);
            pn_decide_prompt(r, i, "<image>", &s);
            prompts++;
            if (strcmp(s.p, d.nodes[k].v.str)) {
                size_t at = 0;
                while (s.p[at] && s.p[at] == d.nodes[k].v.str[at]) at++;
                char m[400];
                snprintf(m, sizeof m, "question %d differs at byte %zu: ours \"%.60s\", Liquid's \"%.60s\"",
                         i, at, s.p + at, d.nodes[k].v.str + at);
                fail(body, m);
            }
            pn_str_free(&s);
        }
        pn_decide_free(r);
        pn_json_free(&d);
    }
    fclose(f);
    printf("decidecheck: %s: %d golden requests, %d prompts against the reference\n", path, lines, prompts);
}

/* The answers against Liquid's api.py: each `want` is what its answer()
 * returns for those probabilities, json.dumps with compact separators (run
 * from the d1 venv on api.py at d1-3B 051bcc46), inside system_one's
 * {"answers", "usage"}. And the readout: each option its best form, a
 * softmax over options. */
static void answers(void) {
    pn_model m;
    memset(&m, 0, sizeof m);
    m.bos_id = 1;
    pn_ctx c;
    memset(&c, 0, sizeof c);
    c.m = &m;
    c.max_ctx = 4096;
    int32_t toks[4097];
    uint32_t at[16];
    char why[512];
    int st, held;
    struct { const char *body, *want; float logit[6]; } cases[] = {
        /* (0.6, 0.3, 0.1): the confidence is the top probability */
        { "{\"state\":\"x\",\"questions\":{\"c\":{\"type\":\"choice\",\"instructions\":\"?\","
          "\"criteria\":{\"a\":null,\"b\":null,\"c\":null}}}}",
          "{\"answers\":{\"c\":{\"type\":\"choice\",\"choice\":\"a\",\"confidence\":0.6,"
          "\"probabilities\":{\"a\":0.6,\"b\":0.3,\"c\":0.1}}},\"usage\":", { 0 } },
        /* (0, 0.57, 0.43): score 1.43, confidence 0.57, the levels given back */
        { "{\"state\":\"x\",\"questions\":{\"s\":{\"type\":\"score\",\"instructions\":\"?\","
          "\"criteria\":[\"Calm\",\"Frustrated\",{\"v\":\"Very angry\"}]}}}",
          "{\"answers\":{\"s\":{\"type\":\"score\",\"score\":1.43,\"confidence\":0.57,"
          "\"probabilities\":{\"0\":0.0,\"1\":0.57,\"2\":0.43},"
          "\"legend\":{\"0\":\"Calm\",\"1\":\"Frustrated\",\"2\":{\"v\":\"Very angry\"}}}},\"usage\":", { 0 } },
        /* a noul: Yes beats yes as yes's best form, and No is no's */
        { "{\"state\":\"x\",\"questions\":{\"n\":{\"type\":\"noul\",\"instructions\":\"?\"}}}",
          "{\"answers\":{\"n\":{\"type\":\"noul\",\"noul\":0.8}},\"usage\":", { 0 } },
        /* a tie: the first option, as max() picks it */
        { "{\"state\":\"x\",\"questions\":{\"t\":{\"type\":\"choice\",\"instructions\":\"?\","
          "\"criteria\":{\"x\":null,\"y\":null}}}}",
          "{\"answers\":{\"t\":{\"type\":\"choice\",\"choice\":\"x\",\"confidence\":0.5,"
          "\"probabilities\":{\"x\":0.5,\"y\":0.5}}},\"usage\":", { 0 } },
    };
    for (size_t k = 0; k < sizeof cases / sizeof *cases; k++) {
        memset(g_logit, 0, sizeof g_logit);
        for (int i = 0; i < 4096; i++) g_logit[i] = -1e30f;
        /* single-letter labels are their own codes */
        if (k == 0) { g_logit['a'] = logf(0.6f); g_logit['b'] = logf(0.3f); g_logit['c'] = logf(0.1f); }
        if (k == 1) { g_logit['0'] = -1e30f; g_logit['1'] = logf(0.57f); g_logit['2'] = logf(0.43f); }
        if (k == 2) { g_logit[900] = logf(0.5f); g_logit[901] = logf(0.8f); g_logit[902] = logf(0.05f);
                      g_logit[903] = logf(0.2f); }
        if (k == 3) { g_logit['x'] = 0; g_logit['y'] = 0; }
        g_n++;
        pn_decide *r = pn_decide_new(cases[k].body, strlen(cases[k].body), &g_opts, &st, why, sizeof why);
        if (!r) { fail(cases[k].body, why); continue; }
        int n = pn_decide_trunk(r, &m, NULL, toks, 4097, at, &held, why, sizeof why);
        if (n < 0 || held != n - 1) { fail(cases[k].body, "trunk"); pn_decide_free(r); continue; }
        if (pn_decide_finish(r, &c, toks, n, NULL, why, sizeof why)) fail(cases[k].body, why);
        pn_str out = {0};
        pn_decide_answer(r, &out);
        /* compare to 3 decimals: the logits went through float */
        char got[600], want[600];
        size_t gi = 0, wi = 0;
        for (const char *p = out.p; *p && gi < sizeof got - 1;) {
            if ((*p >= '0' && *p <= '9') || *p == '-') {
                char *e;
                double v = strtod(p, &e);
                gi += (size_t)snprintf(got + gi, sizeof got - gi, "%.3f", v);
                p = e;
            } else got[gi++] = *p++;
        }
        got[gi] = 0;
        for (const char *p = cases[k].want; *p && wi < sizeof want - 1;) {
            if ((*p >= '0' && *p <= '9') || *p == '-') {
                char *e;
                double v = strtod(p, &e);
                wi += (size_t)snprintf(want + wi, sizeof want - wi, "%.3f", v);
                p = e;
            } else want[wi++] = *p++;
        }
        want[wi] = 0;
        if (strncmp(got, want, strlen(want))) {
            char msg[1400];
            snprintf(msg, sizeof msg, "\n  got  %s\n  want %s", got, want);
            fail("an answer", msg);
        }
        pn_str_free(&out);
        pn_decide_free(r);
    }
}

/* runner.py's cap_pixels sizes, from Python's own arithmetic on the same
 * expression: max(1, int(w * s)), s = math.sqrt(1048576 / (w * h)). */
/* Recipe 2's own rules: a choice of one, a score of up to 255 levels, a
 * noul's sides each optional and nothing else beside them, no pictures. */
static void malformed2(void) {
    g_cur = &g_opts2;
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\",\"instructions\":\"?\","
            "\"criteria\":{}}}}", 422, "1 to 255");
    {
        char b[8192];
        char *p = b + sprintf(b, "{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"score\","
                                  "\"instructions\":\"?\",\"criteria\":[");
        for (int i = 0; i < 256; i++) p += sprintf(p, "%s\"l%d\"", i ? "," : "", i);
        sprintf(p, "]}}}");
        refused(b, 422, "256 levels; a score takes 2 to 255");
        p = b + sprintf(b, "{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\","
                           "\"instructions\":\"?\",\"criteria\":{");
        for (int i = 0; i < 256; i++) p += sprintf(p, "%s\"o%d\":null", i ? "," : "", i);
        sprintf(p, "}}}}");
        refused(b, 422, "256 options");
    }
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"score\",\"instructions\":\"?\","
            "\"criteria\":[\"only\"]}}}", 422, "a score takes 2 to 255");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\","
            "\"criteria\":{\"true\":\"y\",\"maybe\":\"m\"}}}}", 422, "takes \"true\" and \"false\" only");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\","
            "\"criteria\":\"yes\"}}}", 422, "criteria, when given");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\","
            "\"criteria\":{\"true\":5}}}}", 422, "criteria.true must be");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\","
            "\"criteria\":{\"false\":null}}}}", 422, "criteria.false must be");
    refused("{\"state\":\"pic-1\",\"assets\":{\"pic-1\":{\"format\":\"png\",\"data_base64\":\"iVBO\"}},"
            "\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\"}}}", 422, "reads text only");
    refused("{\"state\":\"x\",\"assets\":[],\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\"}}}",
            422, "reads text only");
    refused("{\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\"}}}", 422, "state is required");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\"}}}", 422, "no instructions");
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\",\"instructions\":\"?\","
            "\"criteria\":{\"b\":null,\"b\":\"bee\"}}}}", 422, "\"b\" appears twice");
    /* what recipe 1 refuses and recipe 2 takes */
    static const char *const ok[] = {
        "{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\","
        "\"criteria\":{\"true\":\"y\"}}}}",
        "{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\",\"criteria\":{}}}}",
        "{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\",\"instructions\":\"?\","
        "\"criteria\":{\"one\":null}}}}",
        "{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"score\",\"instructions\":\"?\","
        "\"criteria\":[\"0\",\"1\",\"2\",\"3\",\"4\",\"5\",\"6\",\"7\",\"8\",\"9\",\"10\"]}}}",
        "{\"state\":\"x\",\"assets\":{},\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\"}}}",
    };
    for (size_t i = 0; i < sizeof ok / sizeof *ok; i++) {
        char why[512];
        int st;
        g_n++;
        pn_decide *r = pn_decide_new(ok[i], strlen(ok[i]), &g_opts2, &st, why, sizeof why);
        if (!r) { fail(ok[i], why); continue; }
        pn_str s = {0};
        if (run2(r, &s)) fail(ok[i], "trunk or finish refused it");
        pn_str_free(&s);
        pn_decide_free(r);
    }
    /* a state past max_state, a question past the context: refused at trunk
     * and at finish, with TypeSafe's max_tokens_exceeded */
    {
        size_t n = 5000;
        char *b = malloc(n + 200), why[512];
        int st;
        memcpy(b, "{\"state\":\"", 10);
        memset(b + 10, 'a', 2001);
        strcpy(b + 2011, "\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"?\"}}}");
        g_n++;
        pn_decide *r = pn_decide_new(b, strlen(b), &g_opts2, &st, why, sizeof why);
        pn_str s = {0};
        if (!r || run2(r, &s) == 0) fail("a 2001-token state", "answered");
        pn_str_free(&s);
        pn_decide_free(r);
        memset(b + 10, 'a', 1999);
        size_t at = 10 + 1999;
        at += (size_t)sprintf(b + at, "\",\"questions\":{\"a\":{\"type\":\"noul\",\"instructions\":\"");
        memset(b + at, 'q', 2200);
        strcpy(b + at + 2200, "\"}}}");
        g_n++;
        r = pn_decide_new(b, strlen(b), &g_opts2, &st, why, sizeof why);
        if (!r || run2(r, &s) == 0) fail("a question past the context", "answered");
        pn_str_free(&s);
        pn_decide_free(r);
        free(b);
    }
    g_cur = &g_opts;
}

/* Every number of an answer to three places, so a stub's logs and
 * exponentials compare to Python's own */
static void norm3(const char *s, char *out, size_t cap) {
    size_t o = 0;
    for (const char *p = s; *p && o < cap - 1;) {
        if ((*p >= '0' && *p <= '9') || *p == '-') {
            char *e;
            double v = strtod(p, &e);
            o += (size_t)snprintf(out + o, cap - o, "%.3f", v);
            p = e;
        } else out[o++] = *p++;
    }
    out[o < cap ? o : cap - 1] = 0;
}

/* serve.py's answer() for the same probabilities, json.dumps with compact
 * separators from the K2-Type venv (serve.py at K2-Type-0.9B 2026-10-20),
 * inside its {"answers", "model", "input_tokens", ...}. */
static void answers2(void) {
    struct { const char *body, *want; double p[3]; } cases[] = {
        { "{\"state\":\"x\",\"questions\":{\"c\":{\"type\":\"choice\",\"instructions\":\"?\","
          "\"criteria\":{\"a\":null,\"b\":null,\"c\":null}}}}",
          "{\"answers\":{\"c\":{\"type\":\"choice\",\"choice\":\"a\",\"confidence\":0.4,"
          "\"probabilities\":{\"a\":0.6,\"b\":0.3,\"c\":0.1}}},\"model\":\"k2\",\"input_tokens\":15,",
          { 0.6, 0.3, 0.1 } },
        { "{\"state\":\"x\",\"questions\":{\"s\":{\"type\":\"score\",\"instructions\":\"?\","
          "\"criteria\":[\"Calm\",\"Frustrated\",{\"v\":\"Very angry\"}]}}}",
          "{\"answers\":{\"s\":{\"type\":\"score\",\"score\":1.43,\"legend\":{\"0\":\"Calm\","
          "\"1\":\"Frustrated\",\"2\":\"v: Very angry\"},\"probabilities\":{\"0\":0.0,\"1\":0.57,"
          "\"2\":0.43},\"confidence\":0.785}},\"model\":\"k2\",\"input_tokens\":39,",
          { 0, 0.57, 0.43 } },
        { "{\"state\":\"x\",\"questions\":{\"n\":{\"type\":\"noul\",\"instructions\":\"?\"}}}",
          "{\"answers\":{\"n\":{\"type\":\"noul\",\"noul\":0.8}},\"model\":\"k2\",\"input_tokens\":19,",
          { 0.2, 0.8, 0 } },
        { "{\"state\":\"x\",\"questions\":{\"o\":{\"type\":\"choice\",\"instructions\":\"?\","
          "\"criteria\":{\"only\":\"\"}}}}",
          "{\"answers\":{\"o\":{\"type\":\"choice\",\"choice\":\"only\",\"confidence\":1.0,"
          "\"probabilities\":{\"only\":1.0}}},\"model\":\"k2\",\"input_tokens\":12,", { 1, 0, 0 } },
        { "{\"state\":\"x\",\"questions\":{\"t\":{\"type\":\"choice\",\"instructions\":\"?\","
          "\"criteria\":{\"x\":null,\"y\":null}}}}",
          "{\"answers\":{\"t\":{\"type\":\"choice\",\"choice\":\"x\",\"confidence\":0.0,"
          "\"probabilities\":{\"x\":0.5,\"y\":0.5}}},\"model\":\"k2\",\"input_tokens\":12,", { 0.5, 0.5, 0 } },
    };
    for (size_t k = 0; k < sizeof cases / sizeof *cases; k++) {
        char why[512];
        int st;
        for (int i = 0; i < 3; i++) g_score[i] = cases[k].p[i] > 0 ? log(cases[k].p[i]) : -1e30;
        g_n++;
        pn_decide *r = pn_decide_new(cases[k].body, strlen(cases[k].body), &g_opts2, &st, why, sizeof why);
        if (!r) { fail(cases[k].body, why); continue; }
        pn_str out = {0};
        if (run2(r, &out)) { fail(cases[k].body, "refused"); pn_decide_free(r); continue; }
        char got[800], want[800];
        norm3(out.p, got, sizeof got);
        norm3(cases[k].want, want, sizeof want);
        if (strncmp(got, want, strlen(want))) {
            char msg[1700];
            snprintf(msg, sizeof msg, "\n  got  %s\n  want %s", got, want);
            fail("a recipe-2 answer", msg);
        }
        pn_str_free(&out);
        pn_decide_free(r);
    }
}

static void caps(void) {
    static const struct { uint32_t w, h, ow, oh; } c[] = {
        { 4032, 3024, 1182, 886 }, { 1025, 1024, 1024, 1023 }, { 1024, 1024, 0, 0 },
        { 1280, 1024, 1144, 915 }, { 3000, 1000, 1773, 591 }, { 100000, 11, 97634, 10 },
        { 1920, 1080, 1365, 768 }, { 1, 2000000, 1, 1448154 },
    };
    for (size_t i = 0; i < sizeof c / sizeof *c; i++) {
        uint32_t ow = 0, oh = 0;
        int r = pn_decide_cap_size(c[i].w, c[i].h, &ow, &oh);
        g_n++;
        if (r != (c[i].ow != 0) || (r && (ow != c[i].ow || oh != c[i].oh))) {
            char m[96];
            snprintf(m, sizeof m, "%ux%u capped to %ux%u, Python %ux%u", c[i].w, c[i].h, ow, oh, c[i].ow, c[i].oh);
            fail("cap_pixels", m);
        }
    }
}

int main(int argc, char **argv) {
    caps();
    malformed();
    malformed2();
    truncations(&g_opts, g_body1);
    truncations(&g_opts2, g_body2);
    answers();
    answers2();
    /* every golden file named, recipe 1's by default */
    if (argc < 2) golden("tests/decide/golden.jsonl");
    for (int i = 1; i < argc; i++) golden(argv[i]);
    printf("decidecheck: %d requests, %d failures\n", g_n, g_bad);
    if (!g_bad) printf("ok: 0 failures\n");
    return g_bad != 0;
}
