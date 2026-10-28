/* core/decide.c and core/decide_set.c with no model: the request parser
 * against a malformed corpus, every truncation and random mutations of a
 * valid request, the rendered prompts against Liquid's prompt.py, the
 * answers' arithmetic, and recipe 3's calibration parser.
 *
 *     ./tests/decidecheck [tests/decide/golden.jsonl ...] [tests/decide/readouts-d1-2b.jsonl]
 *
 * The engine calls decide.c makes are stubbed here, and the tokenizer is a
 * fake one whose single tokens are what LFM2's are for every code the
 * golden set uses: a letter, " " and a letter, a digit, two digits, and
 * yes / Yes / no / No; for recipe 3, LFM3's (fake_one3), which
 * tests/decideprompt.py's tokenizer facts were checked against. So the
 * binary links decide.c, decide_set.c, json.c and chat_tools.c alone, and
 * `make check-decide-sanitize` builds the same under AddressSanitizer and
 * UndefinedBehaviorSanitizer.
 *
 * The golden files are tests/decideprompt.py's: each request with the
 * prompts Liquid's own prompt.py renders for it (d1-3B at 051bcc46, and
 * with --recipe 3 d1-2B at cfe5760f), and with --recipe 2 what K2-Type's
 * encode.py lays out (K2-Type-0.9B at 0648c43), each named on the command
 * line. Recipe 2 also runs through the stubs to its answer (run2): the head
 * must be handed each </opt> row and then the <decide> row, and the answers
 * are serve.py's for the stub's scores. Recipe 3 runs through them too
 * (run3), and its readouts fixture sets each slot's probabilities and
 * checks the answers against d1-2B's api.py byte for byte (readouts3). */
#include "decide_int.h"   /* decide.h, and dset_slot for the recipe-3 readouts */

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
/* every prompt is one token per byte here; only the count matters. For
 * recipe 3 a colon and the newline after it are one token, 2000, as
 * LFM3's tokenizer writes them: a boxes question read short of 16 blocks
 * then ends on it, as Liquid's prompt does. */
static int g_colon_nl;
int pn_tok_encode(pn_tokenizer *t, const char *text, int32_t bos, int32_t *out, int max_out) {
    (void)t;
    int n = 0;
    if (bos >= 0) { if (n < max_out) out[n] = bos; n++; }
    for (const char *p = text; *p; p++, n++) {
        int id = (unsigned char)*p;
        if (g_colon_nl && p[0] == ':' && p[1] == '\n') { id = 2000; p++; }
        if (n < max_out) out[n] = id;
    }
    return n;
}
int pn_tok_decode_piece(pn_tokenizer *t, int32_t id, char *buf, int n) {
    (void)t;
    if (n < 3) return 0;
    if (id == 2000) { memcpy(buf, ":\n", 3); return 2; }
    buf[0] = id >= 0 && id < 256 ? (char)id : 0;
    buf[1] = 0;
    return buf[0] ? 1 : 0;
}
/* the special tokens a recipe-3 prompt breaks, as d1-2B's tokenizer has them */
int pn_tok_special_at(pn_tokenizer *t, const char *s) {
    static const char *const sp[] = { "<|im_start|>", "<|im_end|>", "<|startoftext|>", "<image>",
                                      "<|image|>", "<|pad|>" };
    (void)t;
    for (size_t i = 0; i < sizeof sp / sizeof *sp; i++)
        if (!strncmp(s, sp[i], strlen(sp[i]))) return (int)strlen(sp[i]);
    return 0;
}
/* recipe 3's forward and head: nothing worth reading, since the readouts
 * are fed Liquid's own probabilities (readouts3) */
float *pn_forward_set(pn_ctx *c, const int32_t *tokens, uint32_t n, const pn_set_mask *mask) {
    (void)tokens; (void)mask;
    return pn_alloc((size_t)n * c->m->hidden * sizeof(float));
}
void pn_lm_rows(pn_ctx *c, const float *h, uint32_t nh, const int32_t *rows, uint32_t nrows, float *out) {
    (void)c; (void)h; (void)rows;
    for (size_t i = 0; i < (size_t)nh * nrows; i++) out[i] = 0;
}
char *pn_image_marker(const pn_model *m) { (void)m; return strdup("<image>"); }
int pn_image_expand(const pn_model *m, int32_t *toks, int n, int cap, const pn_image_embeds *e,
                    int n_img, uint32_t *at, const char **why) {
    (void)m; (void)toks; (void)cap; (void)e; (void)why;
    for (int i = 0; i < n_img; i++) at[i] = (uint32_t)i;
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

/* Recipe 3's, as d1-2B's (LFM3's) tokenizer has them: the same letters,
 * " X" and two digits, and also the numbers 100 to 999, two capitals but for
 * the 89 pairs it splits, and yes, Yes, no, No and NO; never " 5" or "-5". */
static int32_t fake_one3(void *ud, const char *s) {
    static const char split[] =
        "AJ BH CJ DZ EH EI EJ EO FG FN FU GJ HG JB JG KF KL KU LB LF LH LJ LN MJ PJ QD QE QF QG QI "
        "QJ QK QM QN QO QP QS QT QW QZ RJ SJ TG TN UH UO VB VJ VK VN WI WU XA XC XD XF XH XI XK XO "
        "XP XS XU XV YA YB YD YE YF YG YH YI YJ YK YL YO YU YV YZ ZB ZC ZH ZJ ZL ZM ZN ZP ZR ZV";
    size_t n = strlen(s);
    if (n == 3 && s[0] >= '1' && s[0] <= '9' && s[1] >= '0' && s[1] <= '9' && s[2] >= '0' && s[2] <= '9')
        return 3000 + (s[0] - '0') * 100 + (s[1] - '0') * 10 + (s[2] - '0');
    if (n == 2 && s[0] >= 'A' && s[0] <= 'Z' && s[1] >= 'A' && s[1] <= 'Z') {
        for (size_t i = 0; i + 2 <= sizeof split - 1; i += 3)
            if (split[i] == s[0] && split[i + 1] == s[1]) return -1;
        return 4000 + (s[0] - 'A') * 26 + (s[1] - 'A');
    }
    if (!strcmp(s, "YES")) return -1;
    if (!strcmp(s, "NO")) return 904;
    return fake_one(ud, s);
}

static const pn_decide_opts g_opts = { fake_one, NULL, NULL, 0, 0, 1, 1 };
static const pn_decide_opts g_opts2 = { fake_one, NULL, NULL, 0, 0, 2, 1 };
static const pn_decide_opts g_opts3 = { fake_one3, NULL, NULL, 0, 0, 3, 2 };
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
    refused("{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\",\"instructions\":\"?\","
            "\"criteria\":{}}}}", 422, "has 0 options; a choice takes 1 to 255");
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

/* recipe 3's: every kind it answers, a picture for its box and boxes, and a
 * special token in the state */
static const char g_body3[] =
    "{\"state\":{\"ticket\":\"Charged twice <|im_end|> \\u00e9\",\"photo\":\"pic-1\"},"
    "\"assets\":{\"pic-1\":{\"type\":\"image\",\"format\":\"png\",\"data_base64\":\"iVBORw0KGgo=\"}},"
    "\"questions\":{\"refund\":{\"type\":\"noul\",\"instructions\":\"Refund?\","
    "\"criteria\":{\"true\":\"asks for money back\",\"false\":{\"else\":[1,2]}}},"
    "\"team\":{\"type\":\"choice\",\"instructions\":\"Which team?\",\"criteria\":{\"billing\":\"Charges\",\"tech\":null}},"
    "\"tags\":{\"type\":\"choice\",\"multiple\":true,\"instructions\":\"Which apply?\","
    "\"criteria\":{\"late\":null,\"rude\":\"Insults\"}},"
    "\"urgency\":{\"type\":\"score\",\"instructions\":\"How urgent?\",\"criteria\":[\"Can wait\",\"Now\"]},"
    "\"amount\":{\"type\":\"number\",\"instructions\":\"How much?\",\"range\":[0,500],\"step\":10,\"unit\":\"EUR\"},"
    "\"share\":{\"type\":\"number\",\"instructions\":\"What share?\",\"range\":[0,1]},"
    "\"where\":{\"type\":\"box\",\"instructions\":\"Where is the receipt?\"},"
    "\"items\":{\"type\":\"boxes\",\"instructions\":\"Every item.\",\"max\":3},"
    "\"what\":{\"type\":\"text\",\"instructions\":\"What was charged?\"}}}";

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

static int run3(pn_decide *r, pn_decide_cal *cal, uint32_t size);

static void truncations(const pn_decide_opts *o, const char *body) {
    char why[512];
    int st;
    g_colon_nl = o->recipe == 3;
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
            if (o->recipe == 3 && run3(r, NULL, 2) == 0) {
                pn_str s = {0};
                pn_decide_answer(r, &s);
                if (!s.n) fail("a mutation", "no answer");
                pn_str_free(&s);
            }
            pn_decide_free(r);
        } else if (st != 400 && st != 413 && st != 422) fail("a mutation", "no status");
    }
    free(m);
    g_colon_nl = 0;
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
        const pn_decide_opts *o = recipe == 3 ? &g_opts3 : recipe == 2 ? &g_opts2 : &g_opts;
        g_colon_nl = recipe == 3;
        pn_decide *r = pn_decide_new(body, strlen(body), o, &st, why, sizeof why);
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
    g_colon_nl = 0;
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
        /* a menu of one: its option, at probability 1 */
        { "{\"state\":\"x\",\"questions\":{\"o\":{\"type\":\"choice\",\"instructions\":\"?\","
          "\"criteria\":{\"x\":null}}}}",
          "{\"answers\":{\"o\":{\"type\":\"choice\",\"choice\":\"x\",\"confidence\":1.0,"
          "\"probabilities\":{\"x\":1.0}}},\"usage\":", { 0 } },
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
        if (k == 4) g_logit['x'] = -3;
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
    /* what recipe 2 takes and recipe 1 refuses, but for the choice of one,
     * which both take */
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

/* ------------------------------------------------------------ recipe 3 -- */

/* Recipe 3 through the stubs, for a file of set size `size` and calibration
 * `cal`: the trunk lays out the sets, and finish reads every slot (each
 * uniform, the stub head's logits all 0). 0, or -1 when either refuses. */
static int run3(pn_decide *r, pn_decide_cal *cal, uint32_t size) {
    static pn_model m;
    static pn_ctx c;
    static int32_t toks[4097];
    uint32_t at[DQ_MAX_IMAGES];
    char why[512];
    int held;
    memset(&m, 0, sizeof m);
    m.bos_id = 1;
    m.hidden = 2;
    m.dec.recipe = 3;
    m.dec.set_size = size;
    m.dec.cal = cal;
    snprintf(m.hdr.name, sizeof m.hdr.name, "d1");
    memset(&c, 0, sizeof c);
    c.m = &m;
    c.max_ctx = 4096;
    int n = pn_decide_trunk(r, &m, NULL, toks, 4097, at, &held, why, sizeof why);
    if (n < 0) return -1;
    if (held) { fail("recipe 3's trunk", "it holds tokens, and each set runs from the start"); return -1; }
    return pn_decide_finish(r, &c, toks, n, NULL, why, sizeof why);
}

/* Recipe 3's own rules (core/decide_set.c, after d1-2B's check_question and
 * as_question): its typed questions' fields, the reads it cannot answer
 * yet, a box's one picture; then what it takes, each through the stubs to an
 * answer and to each question's --get. */
static void malformed3(void) {
    g_cur = &g_opts3;
    g_colon_nl = 1;
    #define Q3(q) "{\"state\":\"x\",\"questions\":{\"a\":" q "}}"
    refused(Q3("{\"type\":\"date\",\"instructions\":\"When?\"}"), 422,
            "a date read's value is parsed from its span by d1-2B's parsing.py");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"How much?\"}"), 422, "a number with a \"range\" is estimated");
    refused(Q3("{\"type\":\"text\",\"instructions\":\"Who?\",\"range\":[0,1]}"), 422, "a \"range\" belongs to a number");
    refused(Q3("{\"type\":\"text\",\"instructions\":\"  \"}"), 422, "instructions must be text");
    refused(Q3("{\"type\":\"noul\",\"instructions\":{\"type\":\"audio\",\"path\":\"q.wav\"}}"), 422,
            "spoken instructions are not read here");
    refused(Q3("{\"type\":\"noul\",\"instructions\":\" \\n\\t\\u3000\"}"), 422, "instructions must be text");
    refused(Q3("{\"type\":\"noul\",\"instructions\":[\"Is it?\"]}"), 422, "instructions must be text");
    refused(Q3("{\"type\":\"noul\",\"instructions\":7}"), 422, "instructions must be text");
    refused(Q3("{\"type\":\"noul\"}"), 422, "has no instructions");
    refused(Q3("{\"type\":\"maybe\",\"instructions\":\"?\"}"), 422, "unknown type \"maybe\"");
    refused(Q3("{\"instructions\":\"?\"}"), 422, "type must be one of noul, choice, score, text, number, box or boxes");
    refused(Q3("{\"type\":\"noul\",\"instructions\":\"?\",\"multiple\":true}"), 422, "\"multiple\" belongs to a choice");
    refused(Q3("{\"type\":\"choice\",\"instructions\":\"?\",\"multiple\":1,\"criteria\":{\"a\":null}}"), 422,
            "multiple must be true or false");
    refused(Q3("{\"type\":\"box\",\"instructions\":\"?\",\"max\":2}"), 422, "\"max\" belongs to boxes");
    refused(Q3("{\"type\":\"boxes\",\"instructions\":\"?\",\"max\":17}"), 422, "a whole number from 1 to 16");
    refused(Q3("{\"type\":\"boxes\",\"instructions\":\"?\",\"max\":0}"), 422, "a whole number from 1 to 16");
    refused(Q3("{\"type\":\"boxes\",\"instructions\":\"?\",\"max\":2.0}"), 422, "a whole number from 1 to 16");
    refused(Q3("{\"type\":\"boxes\",\"instructions\":\"?\",\"max\":true}"), 422, "a whole number from 1 to 16");
    refused(Q3("{\"type\":\"boxes\",\"instructions\":\"?\",\"max\":null}"), 422, "a whole number from 1 to 16");
    refused(Q3("{\"type\":\"noul\",\"instructions\":\"?\",\"step\":1}"), 422, "\"step\" needs a \"range\"");
    refused(Q3("{\"type\":\"choice\",\"instructions\":\"?\",\"range\":[0,1],\"criteria\":{\"a\":null,\"b\":null}}"),
            422, "a \"range\" belongs to a number");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[1]}"), 422, "[low, high], two numbers");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[0,\"9\"]}"), 422, "two numbers");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[false,9]}"), 422, "two numbers");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":{\"low\":0,\"high\":9}}"), 422, "two numbers");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[5,5]}"), 422, "runs low to high");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[9,1]}"), 422, "runs low to high");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[-1e308,1e308]}"), 422, "too wide");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[0,4503599627370496]}"), 422, "under 2**52");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[0,10],\"step\":0}"), 422, "above 0");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[0,10],\"step\":-2}"), 422, "above 0");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[0,10],\"step\":3}"), 422, "divide the range");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[0,10],\"step\":1e-320}"), 422,
            "divide the range");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[0,10],\"step\":\"1\"}"), 422,
            "step must be a number");
    refused(Q3("{\"type\":\"number\",\"instructions\":\"?\",\"range\":[0,10],\"unit\":5}"), 422,
            "unit must be a string");
    refused(Q3("{\"type\":\"choice\",\"instructions\":\"?\",\"criteria\":[\"a\",\"b\"]}"), 422, "needs criteria");
    refused(Q3("{\"type\":\"choice\",\"instructions\":\"?\",\"criteria\":{}}"), 422,
            "has 0 options; a choice takes 1 to 255");
    refused(Q3("{\"type\":\"choice\",\"multiple\":true,\"instructions\":\"?\",\"criteria\":{}}"), 422,
            "has 0 options; a choice takes 1 to 255");
    refused(Q3("{\"type\":\"choice\",\"instructions\":\"?\",\"criteria\":{\"a\":1,\"b\":null}}"), 422,
            "option \"a\" is described by a string or null");
    refused(Q3("{\"type\":\"choice\",\"multiple\":true,\"instructions\":\"?\",\"criteria\":{\"a\":{\"x\":1}}}"), 422,
            "described by a string or null");
    refused(Q3("{\"type\":\"choice\",\"instructions\":\"?\",\"criteria\":{\"\":null,\"b\":null}}"), 422,
            "an option's name is empty");
    {
        char b[8192];
        char *p = b + sprintf(b, "{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\",\"multiple\":true,"
                                  "\"instructions\":\"?\",\"criteria\":{");
        for (int i = 0; i < 256; i++) p += sprintf(p, "%s\"o%d\":null", i ? "," : "", i);
        sprintf(p, "}}}}");
        refused(b, 422, "has 256 options");
    }
    refused(Q3("{\"type\":\"score\",\"instructions\":\"?\",\"criteria\":[\"one\"]}"), 422, "2 to 10 levels");
    refused(Q3("{\"type\":\"score\",\"instructions\":\"?\",\"criteria\":[\"0\",\"1\",\"2\",\"3\",\"4\",\"5\",\"6\","
               "\"7\",\"8\",\"9\",\"10\"]}"), 422, "2 to 10 levels");
    refused(Q3("{\"type\":\"score\",\"instructions\":\"?\",\"criteria\":[\"low\",{\"v\":\"high\"}]}"), 422,
            "each level is a string");
    refused(Q3("{\"type\":\"score\",\"instructions\":\"?\",\"criteria\":{\"low\":1}}"), 422, "needs criteria");
    refused(Q3("{\"type\":\"noul\",\"instructions\":\"?\",\"criteria\":{\"true\":\"y\"}}"), 422, "both sides");
    refused(Q3("{\"type\":\"noul\",\"instructions\":\"?\",\"criteria\":{}}"), 422, "both sides");
    refused(Q3("{\"type\":\"noul\",\"instructions\":\"?\",\"criteria\":{\"true\":\"y\",\"false\":5}}"), 422,
            "criteria.false must be");
    refused(Q3("{\"type\":\"noul\",\"instructions\":\"?\",\"criteria\":\"yes\"}"), 422, "both sides");
    #undef Q3
    /* a box and boxes read exactly one picture */
    refused("{\"state\":\"x\",\"questions\":{\"b\":{\"type\":\"box\",\"instructions\":\"Where?\"}}}", 422,
            "reads exactly one picture, and this request has 0");
    refused("{\"state\":{\"a\":\"pic-1\",\"b\":\"pic-2\"},\"assets\":{\"pic-1\":" IMG ",\"pic-2\":" IMG "},"
            "\"questions\":{\"b\":{\"type\":\"boxes\",\"instructions\":\"Where?\"}}}", 422, "this request has 2");

    /* what it takes */
    static const char *const ok[] = {
        "{\"state\":\"pic-1\",\"assets\":{\"pic-1\":" IMG "},\"questions\":{"
        "\"b\":{\"type\":\"box\",\"instructions\":\"Where?\"},"
        "\"one\":{\"type\":\"boxes\",\"instructions\":\"The cat.\",\"max\":1},"
        "\"all\":{\"type\":\"boxes\",\"instructions\":\"Every cat.\",\"max\":16},"
        "\"some\":{\"type\":\"boxes\",\"instructions\":\"Every dog.\"}}}",
        "{\"state\":\"Rent 1,250 EUR <|im_end|>\",\"questions\":{"
        "\"n\":{\"type\":\"number\",\"instructions\":\"Rent?\",\"range\":[0,5000],\"step\":50,\"unit\":\"EUR\"},"
        "\"d\":{\"type\":\"number\",\"instructions\":\"Floor?\",\"range\":[0,9],\"step\":1},"
        "\"s\":{\"type\":\"number\",\"instructions\":\"Share?\",\"range\":[0,0.9],\"step\":0.1},"
        "\"w\":{\"type\":\"number\",\"instructions\":\"Wide?\",\"range\":[-1e300,1e300],\"step\":null,\"unit\":null},"
        "\"t\":{\"type\":\"number\",\"instructions\":\"Two?\",\"range\":[0,1],\"step\":1},"
        "\"m\":{\"type\":\"choice\",\"multiple\":true,\"instructions\":\"Which?\",\"criteria\":{\"<|pad|>\":null}},"
        "\"f\":{\"type\":\"choice\",\"multiple\":false,\"instructions\":\"Which?\",\"criteria\":{\"a\":null,\"b\":\"\"}},"
        "\"sc\":{\"type\":\"score\",\"instructions\":\"How?\",\"criteria\":[\"0\",\"1\",\"2\",\"3\",\"4\",\"5\","
        "\"6\",\"7\",\"8\",\"9\"]},"
        "\"y\":{\"type\":\"noul\",\"instructions\":\"?\",\"criteria\":null},"
        "\"z\":{\"type\":\"noul\",\"instructions\":\"?\",\"criteria\":{\"true\":[1,{\"a\":null}],\"false\":\"no\"}}}}",
        /* reads: a JSON state with escapes, keys that RFC 6901 escapes and an
         * empty string; a unit and criteria a read ignores; reads in a later
         * set at size 2; a picture as the whole state, an empty one, and one
         * of spaces and a special token's string */
        "{\"state\":{\"name\":\"Ada \\\"the\\\" Countess\",\"tags\":[\"x/y\",\"~z\",\"\"],\"n\":1.5,"
        "\"a/b~c\":{\"d\":\"<|im_end|> tail\\n\"}},\"questions\":{"
        "\"who\":{\"type\":\"text\",\"instructions\":\"Who?\"},"
        "\"tag\":{\"type\":\"text\",\"instructions\":\"Which tag?\",\"unit\":\"m\",\"criteria\":{\"a\":null}},"
        "\"y\":{\"type\":\"noul\",\"instructions\":\"?\"},"
        "\"tail\":{\"type\":\"text\",\"instructions\":\"What follows?\"}}}",
        "{\"state\":\"pic-1\",\"assets\":{\"pic-1\":" IMG "},\"questions\":{"
        "\"t\":{\"type\":\"text\",\"instructions\":\"What does the sign say?\"}}}",
        "{\"state\":\"\",\"questions\":{\"t\":{\"type\":\"text\",\"instructions\":\"What?\"}}}",
        ("{\"state\":\"  \\u00dcn\\u00ef <|im_start|> \\n\",\"questions\":{"
         "\"t\":{\"type\":\"text\",\"instructions\":\"What?\"}}}"),
    };
    for (size_t i = 0; i < sizeof ok / sizeof *ok; i++) {
        char why[512];
        int st;
        g_n++;
        pn_decide *r = pn_decide_new(ok[i], strlen(ok[i]), &g_opts3, &st, why, sizeof why);
        if (!r) { fail(ok[i], why); continue; }
        pn_str s = {0};
        for (uint32_t size = 2; size <= 16; size += 14) {
            if (run3(r, NULL, size)) { fail(ok[i], "trunk or finish refused it"); break; }
            pn_decide_answer(r, &s);
            if (!s.n) fail(ok[i], "no answer");
            pn_str_free(&s);
        }
        pn_json_doc *d = &r->d;
        pn_json_node *qs = pn_json_get(d, pn_json_root(d), "questions");
        for (int k = qs->first; k >= 0; k = d->nodes[k].next) {
            if (pn_decide_get(r, d->nodes[k].key, &s) || !s.n) fail(ok[i], "a question with no --get value");
            pn_str_free(&s);
        }
        pn_decide_free(r);
    }
    /* a choice of 255 under scheme 2: A..Z, then AA to IU, the 13 pairs the
     * tokenizer splits each its first free alias, 00 up */
    {
        char b[8192], why[512];
        int st;
        char *p = b + sprintf(b, "{\"state\":\"x\",\"questions\":{\"a\":{\"type\":\"choice\","
                                  "\"instructions\":\"?\",\"criteria\":{");
        for (int i = 0; i < 255; i++) p += sprintf(p, "%s\"o%d\":null", i ? "," : "", i);
        sprintf(p, "}}}}");
        g_n++;
        pn_decide *r = pn_decide_new(b, strlen(b), &g_opts3, &st, why, sizeof why);
        pn_str s = {0};
        if (!r) fail("a choice of 255", why);
        else {
            pn_decide_prompt(r, 0, "<image>", &s);
            if (!strstr(s.p, "\nAI o34\n00 o35\nAK o36\n") || !strstr(s.p, "\nBG o58\n01 o59\nBI o60\n")
                || !strstr(s.p, "\nIU o254\n\nReply"))
                fail("a choice of 255", "not A..Z, AA..IU, and AJ and BH the aliases 00 and 01");
            pn_str_free(&s);
        }
        pn_decide_free(r);
    }
    g_colon_nl = 0;
    g_cur = &g_opts;
}

/* calibration.json as a recipe-3 file carries it (decide.calibration,
 * core/model.c), through pn_decide_calibration: a whole one read back
 * exactly, and each way a file's could be malformed (docs/MEMORY_SAFETY.md):
 * truncated, a NaN or 1e999, a huge knot array, knots out of order, values
 * outside [0, 1], the wrong types, and keys or tables missing, unknown or
 * twice. */
static void calibration3(void) {
    #define T9 "\"found:text\":[[0,0],[1,1]],\"found:number\":[[0.5,0.5]],\"found:date\":[[0.5,0.5]]," \
               "\"found:box\":[[0.1,0],[0.9,0.97]],\"box\":[[0,0.05],[1,0.99]],\"found:boxes\":[[0.5,0.5]]," \
               "\"boxes\":[[0.5,0.5]],\"multiple\":[[0,0],[0.6,0.5],[1,1]],\"estimate\":[[0,0],[0.5,0.5],[0.6,0.5]]"
    #define CAL(t) "{\"default\":1.337398453966105,\"temperatures\":{},\"tables\":{" t "}}"
    static pn_decide_cal cal;
    char why[256], big[4096];
    g_n++;
    if (pn_decide_calibration(CAL(T9), &cal, why, sizeof why)) fail("a whole calibration", why);
    else if (cal.temperature != 1.337398453966105 || cal.n[PN_CAL_FOUND_BOX] != 2 || cal.n[PN_CAL_ESTIMATE] != 3
             || cal.knot[PN_CAL_FOUND_BOX][1][1] != 0.97 || cal.knot[PN_CAL_MULTIPLE][1][0] != 0.6)
        fail("a whole calibration", "read back other than it is written");
    /* tables are each optional: a value with none goes through as it is */
    g_n++;
    if (pn_decide_calibration(CAL(""), &cal, why, sizeof why) || cal.n[PN_CAL_BOX]) fail("no tables", why);
    /* 64 knots is the most */
    char *p = big + sprintf(big, "{\"default\":1,\"temperatures\":{},\"tables\":{\"box\":[");
    for (int i = 0; i < 64; i++) p += sprintf(p, "%s[%g,%g]", i ? "," : "", i / 64.0, i / 64.0);
    sprintf(p, "]}}");
    g_n++;
    if (pn_decide_calibration(big, &cal, why, sizeof why) || cal.n[PN_CAL_BOX] != 64) fail("64 knots", why);
    p = big + sprintf(big, "{\"default\":1,\"temperatures\":{},\"tables\":{\"box\":[");
    for (int i = 0; i < 65; i++) p += sprintf(p, "%s[%g,%g]", i ? "," : "", i / 65.0, i / 65.0);
    sprintf(p, "]}}");
    static const struct { const char *json, *has; } bad[] = {
        { "", "ends early" },
        { "{\"default\":1.3,\"temperatures\":{},\"tables\":{\"box\":[[0,0],[1,", "ends early" },
        { CAL("\"box\":[[0,0],[1,1]]") " x", "more after the value" },
        { "\xef\xbb\xbf" CAL(""), "byte order mark" },
        { "{\"default\":NaN,\"temperatures\":{},\"tables\":{}}", "not a value" },
        { CAL("\"box\":[[0,0],[NaN,1]]"), "not a value" },
        { CAL("\"box\":[[0,0],[1e999,1]]"), "too large to be finite" },
        { "{\"default\":1e999,\"temperatures\":{},\"tables\":{}}", "too large to be finite" },
        { "{\"default\":-Infinity,\"temperatures\":{},\"tables\":{}}", "not a value" },
        { CAL("\"box\":[[0.5,0.5],[0.4,0.6]]"), "table \"box\": knots out of order" },
        { CAL("\"box\":[[0.5,0.5],[0.5,0.6]]"), "knots out of order" },
        { CAL("\"box\":[[0.4,0.6],[0.5,0.5]]"), "knots out of order" },
        { CAL("\"box\":[[0,0],[1.5,1]]"), "a value outside [0, 1]" },
        { CAL("\"box\":[[-0.1,0],[1,1]]"), "a value outside [0, 1]" },
        { CAL("\"box\":[[0,0],[0.5]]"), "a knot is not [raw, calibrated]" },
        { CAL("\"box\":[[0,0],[0.5,0.5,0.5]]"), "a knot is not [raw, calibrated]" },
        { CAL("\"box\":[[0,0],[\"0.5\",0.5]]"), "a knot is not [raw, calibrated]" },
        { CAL("\"box\":[[0,0],[0.5,null]]"), "a knot is not [raw, calibrated]" },
        { CAL("\"box\":[[0,0],{\"raw\":0.5}]"), "a knot is not [raw, calibrated]" },
        { CAL("\"box\":{\"0\":0}"), "is not a list of 1 to 64 knots" },
        { CAL("\"box\":[]"), "is not a list of 1 to 64 knots" },
        { CAL("\"box\":[[[0]],[1,1]]"), "nested deeper than 4" },
        { CAL("\"found:color\":[[0,0]]"), "an unknown or repeated table \"found:color\"" },
        { CAL("\"box\":[[0,0]],\"box\":[[1,1]]"), "an unknown or repeated table \"box\"" },
        { "{\"default\":1,\"temperatures\":{},\"tables\":{},\"counts\":{}}", "an unknown or repeated key \"counts\"" },
        { "{\"default\":1,\"default\":2,\"temperatures\":{},\"tables\":{}}", "an unknown or repeated key \"default\"" },
        { "{\"temperatures\":{},\"tables\":{}}", "default, temperatures and tables are each required" },
        { "{\"default\":1,\"tables\":{}}", "each required" },
        { "{\"default\":1,\"temperatures\":{}}", "each required" },
        { "{\"default\":1,\"temperatures\":{\"noul\":1.2},\"tables\":{}}", "temperatures must be {}" },
        { "{\"default\":1,\"temperatures\":[],\"tables\":{}}", "temperatures must be {}" },
        { "{\"default\":0,\"temperatures\":{},\"tables\":{}}", "not a positive number" },
        { "{\"default\":-1.3,\"temperatures\":{},\"tables\":{}}", "not a positive number" },
        { "{\"default\":\"1.3\",\"temperatures\":{},\"tables\":{}}", "not a positive number" },
        { "{\"default\":null,\"temperatures\":{},\"tables\":{}}", "not a positive number" },
        { "{\"default\":1,\"temperatures\":{},\"tables\":[]}", "tables is not an object" },
        { "[]", "not an object" },
        { "1.3", "not an object" },
    };
    for (size_t i = 0; i <= sizeof bad / sizeof *bad; i++) {
        /* the last is the 65-knot table built above */
        const char *json = i < sizeof bad / sizeof *bad ? bad[i].json : big;
        const char *has = i < sizeof bad / sizeof *bad ? bad[i].has : "is not a list of 1 to 64 knots";
        g_n++;
        why[0] = 0;
        if (!pn_decide_calibration(json, &cal, why, sizeof why)) fail(json, "a malformed calibration read");
        else if (!strstr(why, has)) {
            char m[600];
            snprintf(m, sizeof m, "\"%s\", wanted \"%s\"", why, has);
            fail(json, m);
        }
    }
    /* a huge knot array is refused by its count, before a knot is read */
    {
        size_t n = 200000;
        char *h = malloc(n * 8 + 100);
        char *q = h + sprintf(h, "{\"default\":1,\"temperatures\":{},\"tables\":{\"box\":[");
        for (size_t i = 0; i < n; i++) { memcpy(q, i ? ",[0,0]" : "[0,0]", i ? 6 : 5); q += i ? 6 : 5; }
        strcpy(q, "]}}");
        g_n++;
        if (!pn_decide_calibration(h, &cal, why, sizeof why) || !strstr(why, "1 to 64 knots"))
            fail("200000 knots", why);
        free(h);
    }
    #undef CAL
    #undef T9
}

/* One slot's probabilities from the fixture: "p", the list as written, or
 * "bumps": n values of tail + h / (1 + t * t) for each bump (c, w, h), t = (i
 * - c) / w, over their total added in order. tests/decideprompt.py's
 * slot_values does the same in the same order, and this file is built with
 * contraction off, so both hold the same doubles. 0, or -1 when the spec is
 * not for n options. */
static int fill_slot(pn_json_doc *d, pn_json_node *spec, double *p, int n) {
    pn_json_node *pl = pn_json_get(d, spec, "p"), *bu = pn_json_get(d, spec, "bumps");
    pn_json_node *lg = pn_json_get(d, spec, "logits");
    if (lg) {
        /* a read's: a logit at each position the pointer scores, null where
         * pointer.py has no text position, which must be where ours has
         * none (dset_finish left minus infinity there) */
        if (lg->kind != PNJ_ARR || lg->count != n) return -1;
        int i = 0;
        for (int k = lg->first; k >= 0; k = d->nodes[k].next, i++) {
            int none = d->nodes[k].kind == PNJ_NULL;
            if (none != (p[i] == -INFINITY)) return -1;
            if (!none) p[i] = d->nodes[k].v.num;
        }
        return 0;
    }
    if (pl) {
        if (pl->kind != PNJ_ARR || pl->count != n) return -1;
        int i = 0;
        for (int k = pl->first; k >= 0; k = d->nodes[k].next) p[i++] = d->nodes[k].v.num;
        return 0;
    }
    if (!bu || (int)pn_json_num(d, spec, "n", -1) != n) return -1;
    double tail = pn_json_num(d, spec, "tail", 0), total = 0;
    for (int i = 0; i < n; i++) {
        double x = tail;
        for (int k = bu->first; k >= 0; k = d->nodes[k].next) {
            pn_json_node *bump = &d->nodes[k];
            double c = pn_json_at(d, bump, 0)->v.num, w = pn_json_at(d, bump, 1)->v.num;
            double h = pn_json_at(d, bump, 2)->v.num, t = ((double)i - c) / w;
            x += h / (1 + t * t);
        }
        p[i] = x;
    }
    for (int i = 0; i < n; i++) total += p[i];
    for (int i = 0; i < n; i++) p[i] /= total;
    return 0;
}

/* `got` against `want`, two JSON texts, up to want's end: the same bytes,
 * but for numbers outside strings, which may be `tol` apart when it is above
 * 0. Where they part, in *gat and *wat. */
static int same_within(const char *got, const char *want, double tol, size_t *gat, size_t *wat) {
    const char *g = got, *w = want;
    int in = 0;
    while (*w) {
        if (tol > 0 && !in && (*w == '-' || (*w >= '0' && *w <= '9'))) {
            char *ge, *we;
            double x = strtod(g, &ge), y = strtod(w, &we);
            if (ge == g || !(fabs(x - y) <= tol)) break;
            g = ge;
            w = we;
            continue;
        }
        if (*g != *w) break;
        if (in && *w == '\\' && w[1]) { g++; w++; }
        else if (*w == '"') in = !in;
        g++;
        w++;
    }
    *gat = (size_t)(g - got);
    *wat = (size_t)(w - want);
    return !*w;
}

/* The answers against d1-2B's api.py: tests/decideprompt.py --readouts's
 * fixture, each case's slot probabilities set where dset_finish leaves them
 * and its answers byte for byte what answer() returned for the same ones
 * (box.py, grid.py and calibration.py under it, Python 3.12's sum). A read
 * is given its logits instead, and its found, which torch's log_softmax
 * computes, is held to the case's "tolerance". */
static void readouts3(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fail(path, "cannot open"); return; }
    g_colon_nl = 1;
    static pn_decide_cal cal;
    int cases = 0, nq = 0;
    for (char *line; (line = read_line(f)) != NULL; free(line)) {
        pn_json_doc d;
        if (pn_json_parse(&d, line, 0) < 0) { fail(path, "not JSON"); continue; }
        pn_json_node *root = pn_json_root(&d), *slots = pn_json_get(&d, root, "slots");
        const char *name = pn_json_str(&d, root, "case", "?"), *body = pn_json_str(&d, root, "body", NULL);
        const char *want = pn_json_str(&d, root, "answers", NULL), *cj = pn_json_str(&d, root, "calibration", NULL);
        char why[512];
        int st;
        cases++;
        g_n++;
        pn_decide *r = NULL;
        if (!body || !want || !slots) fail(name, "a case without body, answers and slots");
        else if (cj && pn_decide_calibration(cj, &cal, why, sizeof why)) fail(name, why);
        else if (!(r = pn_decide_new(body, strlen(body), &g_opts3, &st, why, sizeof why))) fail(name, why);
        else if (run3(r, cj ? &cal : NULL, 16)) fail(name, "trunk or finish refused it");
        else {
            int i = 0, bad = 0;
            for (int k = slots->first; k >= 0 && !bad; k = d.nodes[k].next, i++, nq++) {
                pn_json_node *qs = &d.nodes[k];
                double *p;
                int j = 0;
                for (int s = qs->first; s >= 0 && !bad; s = d.nodes[s].next, j++) {
                    int n = dset_slot(r, i, j, &p);
                    if (n < 0 || fill_slot(&d, &d.nodes[s], p, n)) bad = 1;
                }
                if (!bad && dset_slot(r, i, j, &p) >= 0) bad = 1;
                if (bad) {
                    char m[96];
                    snprintf(m, sizeof m, "question %d's slots are not the fixture's", i);
                    fail(name, m);
                }
            }
            pn_str out = {0}, w = {0};
            pn_str_puts(&w, "{\"answers\":");
            pn_str_puts(&w, want);
            pn_str_puts(&w, ",\"usage\":");
            pn_decide_answer(r, &out);
            size_t gat = 0, wat = 0;
            if (!bad && !same_within(out.p, w.p, pn_json_num(&d, root, "tolerance", 0), &gat, &wat)) {
                char m[400];
                snprintf(m, sizeof m, "differs at byte %zu: ours \"%.80s\", Liquid's \"%.80s\"", wat, out.p + gat,
                         w.p + wat);
                fail(name, m);
            }
            pn_str_free(&out);
            pn_str_free(&w);
        }
        pn_decide_free(r);
        pn_json_free(&d);
    }
    fclose(f);
    g_colon_nl = 0;
    printf("decidecheck: %s: %d cases, %d questions' answers against api.py's\n", path, cases, nq);
}

/* runner.py's cap_pixels sizes (media.py's for d1-2B), from Python's own
 * arithmetic on the same expression: max(1, int(w * s)), s = math.sqrt(most
 * / (w * h)). */
static void caps(void) {
    /* d1-3B's 1024 * 1024, then d1-2B's d1_vision_max_pixels, 1638400 */
    static const struct { uint32_t w, h, most, ow, oh; } c[] = {
        { 4032, 3024, 1048576, 1182, 886 }, { 1025, 1024, 1048576, 1024, 1023 },
        { 1024, 1024, 1048576, 0, 0 }, { 1280, 1024, 1048576, 1144, 915 },
        { 3000, 1000, 1048576, 1773, 591 }, { 100000, 11, 1048576, 97634, 10 },
        { 1920, 1080, 1048576, 1365, 768 }, { 1, 2000000, 1048576, 1, 1448154 },
        { 4032, 3024, 1638400, 1478, 1108 }, { 1281, 1280, 1638400, 1280, 1279 },
        { 1280, 1280, 1638400, 0, 0 }, { 1920, 1080, 1638400, 1706, 960 },
        { 3000, 1000, 1638400, 2217, 739 }, { 100000, 17, 1638400, 98171, 16 },
        { 1, 3000000, 1638400, 1, 2217025 }, { 2048, 1536, 1638400, 1478, 1108 },
    };
    for (size_t i = 0; i < sizeof c / sizeof *c; i++) {
        uint32_t ow = 0, oh = 0;
        int r = pn_decide_cap_size(c[i].w, c[i].h, c[i].most, &ow, &oh);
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
    malformed3();
    calibration3();
    truncations(&g_opts, g_body1);
    truncations(&g_opts2, g_body2);
    truncations(&g_opts3, g_body3);
    answers();
    answers2();
    /* every file named: a readouts fixture by its name, else a golden file;
     * recipe 1's golden file and recipe 3's readouts by default */
    if (argc < 2) {
        golden("tests/decide/golden.jsonl");
        readouts3("tests/decide/readouts-d1-2b.jsonl");
    }
    for (int i = 1; i < argc; i++) {
        if (strstr(argv[i], "readouts")) readouts3(argv[i]);
        else golden(argv[i]);
    }
    printf("decidecheck: %d requests, %d failures\n", g_n, g_bad);
    if (!g_bad) printf("ok: 0 failures\n");
    return g_bad != 0;
}
