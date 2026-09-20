/* pinfer serve — a small OpenAI-compatible HTTP front end.
 *
 * One model, one context, requests serialised: this is a single-user local
 * server, not a serving stack. It speaks /v1/chat/completions (streaming and
 * not), /v1/completions and /v1/models, which is enough for the usual chat
 * front ends and editor plugins to talk to it. Log-probabilities are first
 * class: `logprobs` with `top_logprobs` returns the standard objects on both
 * endpoints and inside every streaming chunk; /v1/completions also takes
 * `echo` for the prompt's own log-probs and `full_logits` for the whole
 * final-position logit vector. `steer` and `lora` name adapter files to apply
 * for the duration of one request. /v1/embeddings answers when the file is an
 * embedding model - it carries the embed.* params - and 400s when it is not;
 * /v1/rerank likewise, for a file that carries rerank.yes.
 *
 * Serialised does not mean one at a time on the wire. There is one thread and
 * a poll() loop over the listen socket and up to MAX_CONN clients; a request
 * is read non-blocking into its own buffer and joins a FIFO when it is whole,
 * and the loop takes the head of that FIFO and answers it. The loop polls
 * once per generated token as well, so a client that is still typing its
 * headers, or one that connects mid-answer, is read while the model works.
 *
 * The context is kept across requests. A chat client resends the whole
 * transcript every time, so the interesting quantity is the longest common
 * prefix with what the context already holds; see `prefix_prefill`. */
#define _GNU_SOURCE
#include "pinfer.h"
#include "json.h"

#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <signal.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <arpa/inet.h>


#define MAX_STOP   8
#define MAX_TOPLP 20

/* Sixteen clients, a megabyte each at the very most, thirty seconds of
 * silence before a connection is dropped. A local server's real numbers are
 * one or two connections and a few kilobytes; these are the point at which
 * something has gone wrong, not a capacity plan. */
#define MAX_CONN   16
#define MAX_REQ    (1u << 20)
#define IDLE_MS    30000.0
#define WRITE_S    30

/* Reasoning tokens a request gets when it asked for an effort level, the file
 * carries no gen.think.budget and the client named no think_budget of its own.
 * Medium; low halves it and high doubles it. */
#define PN_THINK_BUDGET 384

typedef struct { char *p; size_t n, cap; } sbuf;

/* One client socket and the request being read out of it. */
typedef struct {
    int    fd;              /* -1: the slot is free */
    sbuf   in;
    size_t scan;            /* how far the header search has already looked */
    size_t body_off;        /* 0 until the blank line has been seen */
    long   content_len;     /* -1: the request has no body */
    double last;            /* pn_time_ms of the accept or of the last byte */
    int    ready;           /* whole, and on the FIFO */
} conn;

typedef struct {
    pn_model *m;
    pn_ctx   *c;
    int       n_predict;
    int       reuse;              /* --no-cache turns prefix reuse off */
    int       draft;              /* prompt lookup, unless a request says otherwise */

    /* What the context holds, exactly: the last prompt, then what was
     * generated from it, then the stop token pn_gen fed through. prev_n is
     * always c->pos. `snap` is the state at position snap_pos, the last point
     * inside that prompt a later request could still want to come back to. */
    int32_t  *prev;
    int       prev_n, prev_cap;
    pn_snap  *snap;
    int       snap_pos, snap_ok;
    /* An adapter changes the arithmetic of every position, so a request whose
     * adapter set differs from the one the cache was filled under reuses
     * nothing. NULL means the request named none. */
    char     *ad_steer, *ad_lora;
    float     ad_scale;
    /* --lora / --steer on the command line: what a request gets when it
     * names no adapter of its own */
    const char *dflt_lora, *dflt_steer;
    float       dflt_scale;

    /* The JSON table is a property of the vocabulary, so the first request
     * that asks for response_format builds it and every later one reuses it. */
    pn_json_mode *jm;

    int  ls;
    conn cn[MAX_CONN];
    int  fifo[MAX_CONN], fifo_n;
} server;

/* One poll pass over the listen socket and the clients; defined with the rest
 * of the connection layer, declared here because generation calls it once per
 * token. */
static void pump(server *sv, int timeout_ms);

/* ------------------------------------------------------------- buffers -- */

static void sb_grow(sbuf *b, size_t need) {
    if (b->n + need + 1 <= b->cap) return;
    size_t c = b->cap ? b->cap : 4096;
    while (c < b->n + need + 1) c *= 2;
    if (!(b->p = realloc(b->p, c))) pn_die("serve: out of memory");
    b->cap = c;
}
static void sb_write(sbuf *b, const char *s, size_t n) {
    sb_grow(b, n); memcpy(b->p + b->n, s, n); b->n += n; b->p[b->n] = 0;
}
static void sb_puts(sbuf *b, const char *s) { sb_write(b, s, strlen(s)); }
static void sb_cat(sbuf *b, const sbuf *o) { if (o->n) sb_write(b, o->p, o->n); }
static void sb_free(sbuf *b) { free(b->p); b->p = NULL; b->n = b->cap = 0; }

static void sb_printf(sbuf *b, const char *fmt, ...) {
    char t[4096];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(t, sizeof t, fmt, ap);
    va_end(ap);
    if (n > 0) sb_write(b, t, (size_t)n < sizeof t ? (size_t)n : sizeof t - 1);
}
/* The body of a JSON string; the caller writes the quotes. A token can end
 * mid-codepoint, so bytes that do not form a whole UTF-8 sequence become
 * U+FFFD rather than invalid UTF-8 in the response. */
static void sb_esc(sbuf *b, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char ch = (unsigned char)s[i];
        const char *e = ch == '"' ? "\\\"" : ch == '\\' ? "\\\\" : ch == '\n' ? "\\n"
                      : ch == '\r' ? "\\r"  : ch == '\t' ? "\\t"  : NULL;
        if (e) { sb_write(b, e, 2); continue; }
        if (ch < 0x20) { sb_printf(b, "\\u%04x", ch); continue; }
        size_t need = ch < 0x80 ? 1 : (ch & 0xE0) == 0xC0 ? 2 : (ch & 0xF0) == 0xE0 ? 3
                    : (ch & 0xF8) == 0xF0 ? 4 : 0, j = 1;
        while (need && j < need && i + j < n && ((unsigned char)s[i + j] & 0xC0) == 0x80) j++;
        if (!need || j < need) { sb_puts(b, "\xef\xbf\xbd"); continue; }
        sb_write(b, s + i, j);
        i += j - 1;
    }
}

/* Re-emit a parsed node as JSON text. A request's schema arrives parsed and
 * its strings unescaped in place, so there is no source span left to quote;
 * printing the tree back out is how a json_schema reaches the prompt. */
static void sb_json(sbuf *b, pn_json_doc *d, pn_json_node *n) {
    switch (n->kind) {
    case PNJ_OBJ:
    case PNJ_ARR: {
        int obj = n->kind == PNJ_OBJ, k = 0;
        sb_puts(b, obj ? "{" : "[");
        for (int i = n->first; i >= 0; i = d->nodes[i].next, k++) {
            if (k) sb_puts(b, ",");
            if (obj && d->nodes[i].key) {
                sb_puts(b, "\"");
                sb_esc(b, d->nodes[i].key, strlen(d->nodes[i].key));
                sb_puts(b, "\":");
            }
            sb_json(b, d, &d->nodes[i]);
        }
        sb_puts(b, obj ? "}" : "]");
        break;
    }
    case PNJ_STR:
        sb_puts(b, "\"");
        sb_esc(b, n->v.str, strlen(n->v.str));
        sb_puts(b, "\"");
        break;
    case PNJ_NUM:  sb_printf(b, "%.17g", n->v.num);              break;
    case PNJ_BOOL: sb_puts(b, n->v.bool_ ? "true" : "false");    break;
    default:       sb_puts(b, "null");                           break;
    }
}

/* The length at which `s` ends on a whole UTF-8 sequence: a codepoint split
 * across two tokens is held back for the next streaming chunk. */
static size_t utf8_safe(const char *s, size_t n) {
    for (int i = 0, j = (int)n; i < 4 && j > 0; i++) {
        unsigned char ch = (unsigned char)s[--j];
        if ((ch & 0xC0) == 0x80) continue;
        size_t need = ch < 0x80 ? 1 : (ch & 0xE0) == 0xC0 ? 2 : (ch & 0xF0) == 0xE0 ? 3 : 4;
        return n - (size_t)j >= need ? n : (size_t)j;
    }
    return n;
}
/* JSON has no infinity, and -inf here only ever means a zero probability */
static void sb_num(sbuf *b, double v) {
    if (isfinite(v)) sb_printf(b, "%.8g", v); else sb_puts(b, v > 0 ? "1e308" : "-9999");
}

/* ---------------------------------------------------------------- http -- */

/* Exactly one response is being written at any moment, so "the write failed"
 * is one flag rather than a return value threaded through every helper that
 * emits a fragment of JSON. The generation loop looks at it once per token
 * and gives up on a client that has gone away. The active socket is blocking
 * with a 30 s SO_SNDTIMEO, so a client that stops reading sets the flag too
 * rather than stalling the server behind its receive window. */
static int wr_fail;

static void send_all(int fd, const char *buf, size_t n) {
    while (n) {
        ssize_t k = write(fd, buf, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) { wr_fail = 1; return; }
        buf += k; n -= (size_t)k;
    }
}
static void send_str(int fd, const char *s) { send_all(fd, s, strlen(s)); }

/* `extra` is a run of complete header lines, or NULL. */
static void send_body(int fd, const char *status, const char *extra,
                      const char *body, size_t len) {
    char hdr[256];
    int n = snprintf(hdr, sizeof hdr,
        "HTTP/1.1 %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n%sConnection: close\r\n\r\n",
        status, len, extra ? extra : "");
    send_all(fd, hdr, (size_t)n);
    send_all(fd, body, len);
}
static void send_json(int fd, const char *status, const char *body) {
    send_body(fd, status, NULL, body, strlen(body));
}
static void send_error(int fd, const char *status, const char *extra, const char *msg) {
    char b[512];
    int n = snprintf(b, sizeof b,
        "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}", msg);
    send_body(fd, status, extra, b, (size_t)n);
}

/* ------------------------------------------------------------- request -- */

typedef struct {
    int stream, echo, want_lp, top_lp, full_logits, thinking, max_tok, n_stop;
    int think_budget, draft, json_mode;
    pn_json_node *schema;     /* response_format.json_schema.schema, or NULL */
    const char *stop[MAX_STOP];
    const char *steer, *lora, *effort;
    float steer_scale;
    pn_sampler_cfg sc;
} req;

static void req_parse(pn_json_doc *d, pn_json_node *root, const server *sv, req *r) {
    memset(r, 0, sizeof *r);
    r->stream      = (int)pn_json_num(d, root, "stream", 0);
    r->echo        = (int)pn_json_num(d, root, "echo", 0);
    r->thinking    = (int)pn_json_num(d, root, "enable_thinking", 0);
    r->full_logits = (int)pn_json_num(d, root, "full_logits", 0);
    /* absent means the remaining context, which is what -1 asks pn_gen for.
     * OpenAI renamed max_tokens to max_completion_tokens in 2024 and every
     * current SDK sends the new name, so both are read and the new one wins.
     * Ignoring it is not a small bug on a slow board: a client that asks for
     * eight tokens and is given a whole answer waits for all of it. */
    r->max_tok     = (int)pn_json_num(d, root, "max_tokens", sv->n_predict);
    r->max_tok     = (int)pn_json_num(d, root, "max_completion_tokens", r->max_tok);

    /* chat sends logprobs: true with top_logprobs: N; the older completions
     * form is logprobs: N */
    pn_json_node *lp = pn_json_get(d, root, "logprobs");
    if (lp && lp->kind == PNJ_BOOL)     r->want_lp = lp->v.bool_;
    else if (lp && lp->kind == PNJ_NUM) { r->want_lp = 1; r->top_lp = (int)lp->v.num; }
    r->top_lp = (int)pn_json_num(d, root, "top_logprobs", r->top_lp);
    if (r->top_lp > 0) r->want_lp = 1;

    pn_json_node *st = pn_json_get(d, root, "stop");
    if (st && st->kind == PNJ_STR && *st->v.str) r->stop[r->n_stop++] = st->v.str;
    else if (st && st->kind == PNJ_ARR)
        for (int i = st->first; i >= 0 && r->n_stop < MAX_STOP; i = d->nodes[i].next)
            if (d->nodes[i].kind == PNJ_STR && *d->nodes[i].v.str)
                r->stop[r->n_stop++] = d->nodes[i].v.str;

    /* OpenAI's response_format. json_object is exactly what core/jsonmode.c
     * enforces: any valid JSON value, nothing around it.
     *
     * json_schema asks for more than that - the value has to match the
     * schema - and the automaton that would guarantee it is not written. What
     * is written guarantees the half that matters most: the answer parses,
     * and the schema is put in front of the model so that the shape is likely
     * even though it is not forced. Before this a json_schema request was left
     * as text and came back as prose with markdown headings, which no client
     * can use at all.
     *
     * `strict: true` is accepted and not honoured, and that is the one place
     * this file knowingly overclaims. It is not the same as the silent no-ops
     * fixed elsewhere here only in degree: a caller can still validate the
     * answer, but `strict` is precisely the promise that lets them skip
     * validating, so the honest fix is the schema-derived automaton and this
     * is a stop-gap until there is a use case to build it for. */
    pn_json_node *rf = pn_json_get(d, root, "response_format");
    if (rf && rf->kind == PNJ_OBJ) {
        const char *ty = pn_json_str(d, rf, "type", "text");
        r->json_mode = !strcmp(ty, "json_object") || !strcmp(ty, "json_schema");
        pn_json_node *js = pn_json_get(d, rf, "json_schema");
        if (js && js->kind == PNJ_OBJ) r->schema = pn_json_get(d, js, "schema");
    }

    r->steer       = pn_json_str(d, root, "steer", NULL);
    r->lora        = pn_json_str(d, root, "lora", NULL);
    r->steer_scale = (float)pn_json_num(d, root, "steer_scale", 1.0);
    r->effort      = pn_json_str(d, root, "reasoning_effort", NULL);
    /* enable_thinking is ours and predates the spec; reasoning_effort is what
     * an OpenAI client sends. Without this, a standards-compliant client can
     * never turn thinking on at all - the reasoning_content it gets back is
     * always null - so any effort but the two "off" spellings turns it on,
     * and an explicit enable_thinking still wins. */
    if (r->effort && strcmp(r->effort, "none") && strcmp(r->effort, "minimal")
        && !pn_json_get(d, root, "enable_thinking"))
        r->thinking = 1;
    /* past this many reasoning tokens the block is closed for the model */
    r->think_budget = (int)pn_json_num(d, root, "think_budget", 0);
    /* A reasoning_effort that turned thinking on above also has to bound it.
     * Left unbounded, a small model spends the whole cap inside <think> and
     * the client gets an empty content with finish_reason "length" - which is
     * spec-legal and useless. llmprobe measured exactly that: turning thinking
     * on from reasoning_effort alone took engine fidelity 91.78 -> 86.67 and
     * the run from 9.9k output tokens to 94.5k.
     *
     * How long a model wants to think is a property of the model, not of this
     * file, so the number comes from `gen.think.budget` in the .pnf where the
     * converter has written one - the same place and the same fallback rule as
     * the temperature and top_p beside it. PN_THINK_BUDGET is what a file that
     * says nothing gets, and it is the medium level: effort scales it, because
     * the spec gives three words and the file gives one number. An explicit
     * think_budget from the client still wins over both. */
    if (!r->think_budget && r->thinking && r->effort) {
        float base = pn_gen_default(sv->m, 1, "budget", PN_THINK_BUDGET, NULL);
        r->think_budget = (int)(!strcmp(r->effort, "low")  ? base / 2
                              : !strcmp(r->effort, "high") ? base * 2 : base);
    }
    /* prompt lookup, per request: 0 turns it off for this one answer */
    r->draft = (int)pn_json_num(d, root, "draft", sv->draft);

    /* A field the request leaves out falls back to what the file asks for -
     * its gen.think.* set when this request is thinking - and only then to the
     * engine's own default, so a client that sends nothing but messages still
     * samples the way the model card says. */
    #define GDEF(name, dflt) \
        (double)pn_gen_default(sv->m, r->thinking, name, (float)(dflt), NULL)
    r->sc.temperature    = (float)pn_json_num(d, root, "temperature", GDEF("temperature", 0.7));
    r->sc.top_p          = (float)pn_json_num(d, root, "top_p", GDEF("top_p", 0.95));
    r->sc.top_k          = (int)pn_json_num(d, root, "top_k", GDEF("top_k", 0));
    r->sc.min_p          = (float)pn_json_num(d, root, "min_p", GDEF("min_p", 0));
    /* JSON repeats its keys by construction, so the penalty that keeps prose
     * from looping flips near-ties there: 41/60 -> 44/60 exact matches on the
     * intent example's test set at 1.0. The file's own value still wins. */
    r->sc.repeat_penalty = (float)pn_json_num(d, root, "repeat_penalty",
                                  pn_json_num(d, root, "repetition_penalty",
                                              GDEF("repeat", r->json_mode ? 1.0 : 1.05)));
    r->sc.repeat_last_n  = 256;
    r->sc.presence_penalty = (float)pn_json_num(d, root, "presence_penalty",
                                                GDEF("presence", 0));
    r->sc.seed           = (uint64_t)pn_json_num(d, root, "seed", 0);
    #undef GDEF
}

/* Offset of the first complete stop string, or -1. `safe` gets the length
 * that can be streamed now: everything but a tail that may still grow into
 * one. */
static long stop_scan(const char *s, size_t n, const req *r, size_t *safe) {
    long hit = -1;
    *safe = n;
    for (int i = 0; i < r->n_stop; i++) {
        size_t L = strlen(r->stop[i]);
        if (!L) continue;
        for (size_t p = 0; p + L <= n; p++)
            if (!memcmp(s + p, r->stop[i], L)) { if (hit < 0 || (long)p < hit) hit = (long)p; break; }
        for (size_t k = L > n ? n : L - 1; k > 0; k--)
            if (!memcmp(s + n - k, r->stop[i], k)) { if (n - k < *safe) *safe = n - k; break; }
    }
    if (hit >= 0) *safe = (size_t)hit;
    return hit;
}

/* ------------------------------------------------------------ logprobs -- */

static int piece_of(pn_model *m, int32_t tok, char *buf, int n) {
    int len = pn_tok_decode_piece(m->tok, tok, buf, n);
    return len > 0 ? len : 0;
}

/* "token", "logprob", "bytes": the fields of every chat-shaped log-prob. */
static void lp_fields(sbuf *o, pn_model *m, int32_t tok, float logp) {
    char pc[512];
    int len = piece_of(m, tok, pc, sizeof pc);
    sb_puts(o, "\"token\":\"");     sb_esc(o, pc, (size_t)len);
    sb_puts(o, "\",\"logprob\":");  sb_num(o, logp);
    sb_puts(o, ",\"bytes\":[");
    for (int i = 0; i < len; i++) sb_printf(o, "%s%u", i ? "," : "", (unsigned char)pc[i]);
    sb_puts(o, "]");
}

/* One logprobs.content[] element: the chosen token, then its alternatives. */
static void lp_content(sbuf *o, pn_model *m, int32_t tok, const float *logits, int k) {
    int32_t idx[MAX_TOPLP]; float alt[MAX_TOPLP];
    if (k > MAX_TOPLP) k = MAX_TOPLP;
    float lse = pn_topk_logprobs(logits, m->vocab, k > 0 ? k : 1, idx, alt);
    sb_puts(o, "{");
    lp_fields(o, m, tok, logits[tok] - lse);
    sb_puts(o, ",\"top_logprobs\":[");
    for (int i = 0; i < k; i++) {
        sb_puts(o, i ? ",{" : "{");
        lp_fields(o, m, idx[i], alt[i]);
        sb_puts(o, "}");
    }
    sb_puts(o, "]}");
}

/* The /v1/completions shape — parallel arrays — accumulated across tokens.
 * A NULL logits means nothing predicted this token, i.e. the prompt's first. */
typedef struct { sbuf tok, lp, top, off; size_t text_off; } lpacc;

static void lp_add(lpacc *a, pn_model *m, int32_t tok, const float *logits, int k) {
    char pc[512];
    int len = piece_of(m, tok, pc, sizeof pc);
    sb_puts(&a->tok, a->tok.n ? ",\"" : "\"");
    sb_esc(&a->tok, pc, (size_t)len);
    sb_puts(&a->tok, "\"");
    sb_printf(&a->off, "%s%zu", a->off.n ? "," : "", a->text_off);
    /* offsets index the text the caller sent, which the injected BOS and any
     * other special token is not part of */
    if (!pn_tok_is_special(m->tok, tok)) a->text_off += (size_t)len;
    if (a->lp.n) { sb_puts(&a->lp, ","); sb_puts(&a->top, ","); }
    if (!logits) { sb_puts(&a->lp, "null"); sb_puts(&a->top, "null"); return; }

    int32_t idx[MAX_TOPLP]; float alt[MAX_TOPLP];
    if (k > MAX_TOPLP) k = MAX_TOPLP;
    float lse = pn_topk_logprobs(logits, m->vocab, k > 0 ? k : 1, idx, alt);
    sb_num(&a->lp, logits[tok] - lse);
    sb_puts(&a->top, "{");
    for (int i = 0; i < k; i++) {
        len = piece_of(m, idx[i], pc, sizeof pc);
        sb_puts(&a->top, i ? ",\"" : "\"");
        sb_esc(&a->top, pc, (size_t)len);
        sb_puts(&a->top, "\":");
        sb_num(&a->top, alt[i]);
    }
    sb_puts(&a->top, "}");
}

static void lp_json(const lpacc *a, sbuf *o) {
    sb_puts(o, "{\"tokens\":[");          sb_cat(o, &a->tok);
    sb_puts(o, "],\"token_logprobs\":["); sb_cat(o, &a->lp);
    sb_puts(o, "],\"top_logprobs\":[");   sb_cat(o, &a->top);
    sb_puts(o, "],\"text_offset\":[");    sb_cat(o, &a->off);
    sb_puts(o, "]}");
}
static void lp_acc_free(lpacc *a) {
    sb_free(&a->tok); sb_free(&a->lp); sb_free(&a->top); sb_free(&a->off);
}

/* Prefill in chunks, recording each prompt token's log-probability under its
 * prefix: `echo` with `logprobs` is the ppl computation over HTTP. Returns
 * the final position's logits. */
static float *prefill_echo(server *sv, const int32_t *toks, int n, int k, lpacc *a) {
    pn_model *m = sv->m;
    float *all = pn_alloc((size_t)PN_CHUNK * m->vocab * sizeof(float)), *logits = NULL;
    lp_add(a, m, toks[0], NULL, k);
    for (int i = 0; i < n; i += PN_CHUNK) {
        uint32_t T = (uint32_t)(n - i < PN_CHUNK ? n - i : PN_CHUNK);
        logits = pn_forward(sv->c, toks + i, T, all);
        for (uint32_t t = 0; t < T && i + (int)t + 1 < n; t++)
            lp_add(a, m, toks[i + t + 1], all + (size_t)t * m->vocab, k);
    }
    free(all);
    return logits;
}

/* ------------------------------------------------------- prefix reuse -- */

/* A chat client resends the whole transcript on every request, and the only
 * part of it that is new is the last turn. The context already holds the
 * previous transcript - the prompt, the answer, and the stop token pn_gen fed
 * back - so the work is to find how much of that is still right and forward
 * only the rest.
 *
 * Four ways of getting to the common prefix p, cheapest first:
 *
 *   p == prev_n   the new prompt extends what is there: forward the tail.
 *   rewind to p   every layer is full attention, so moving `pos` back is the
 *                 whole of the rewind and nothing has to be copied.
 *   snapshot      p is at or past where the last snapshot was taken: put the
 *                 conv carries, delta states and window rings back as they
 *                 were there and forward from that position.
 *   reset         the divergence is older than the snapshot: start over.
 *
 * The rewind is tried before the snapshot because where it applies it is both
 * free and never further back.
 *
 * `snap_at` is where the caller wants the new snapshot: for a chat prompt,
 * just before the generation prompt, which is the part of this request the
 * next one replaces with the answer (`<|im_start|>assistant`, and on Qwen3.5
 * an empty think block after it). A snapshot taken at the very end of the
 * prompt could never be restored - one token always has to be forwarded to
 * produce logits, so p is capped at n-1 - and on a template that puts
 * anything after the assistant header it would be several tokens too late.
 * The price is re-forwarding those few positions on a hit.
 *
 * Returns how many of the n tokens the context kept; the caller forwarded
 * n - that. */
static int prefix_prefill(server *sv, pn_gen *g, const int32_t *toks, int n, int snap_at) {
    pn_ctx *c = sv->c;
    if (!sv->reuse) {
        pn_ctx_reset(c);
        pn_gen_prompt(g, toks, n);
        return 0;
    }

    int p = 0, cap = n - 1;
    if (sv->prev_n == (int)c->pos)
        while (p < cap && p < sv->prev_n && sv->prev[p] == toks[p]) p++;

    if (p && p == sv->prev_n)                          /* extends the context */
        ;
    else if (p && pn_ctx_rewind(c, (uint32_t)p))                   /* no copy */
        ;
    else if (sv->snap_ok && p >= sv->snap_pos) {
        pn_snap_restore(c, sv->snap);
        p = sv->snap_pos;
    } else {
        pn_ctx_reset(c);
        p = 0;
    }

    int s = p > snap_at ? p : snap_at;     /* never behind where we start */
    if (s > p) pn_gen_prompt(g, toks + p, s - p);
    pn_snap_take(sv->snap, c);
    sv->snap_pos = s;
    sv->snap_ok = 1;
    pn_gen_prompt(g, toks + s, n - s);
    return p;
}

/* The context now holds exactly toks[0..n). */
static void cache_prompt(server *sv, const int32_t *toks, int n) {
    memcpy(sv->prev, toks, (size_t)n * sizeof(int32_t));
    sv->prev_n = n;
}

/* An adapter set that differs from the one the cache was filled under makes
 * every cached position wrong, so it is a miss like any other. */
static void cache_drop(server *sv) { sv->prev_n = 0; sv->snap_ok = 0; }

static int adapters_match(const server *sv, const req *r) {
    if (!sv->ad_steer != !r->steer || !sv->ad_lora != !r->lora) return 0;
    if (r->steer && (strcmp(sv->ad_steer, r->steer) || sv->ad_scale != r->steer_scale)) return 0;
    if (r->lora && strcmp(sv->ad_lora, r->lora)) return 0;
    return 1;
}
static void adapters_record(server *sv, const req *r) {
    free(sv->ad_steer); free(sv->ad_lora);
    sv->ad_steer = r->steer ? strdup(r->steer) : NULL;
    sv->ad_lora  = r->lora  ? strdup(r->lora)  : NULL;
    sv->ad_scale = r->steer_scale;
}

/* --------------------------------------------------------- completions -- */

static unsigned long req_no = 0;

static void handle_completion(server *sv, int fd, char *body, int chat_mode) {
    pn_model *m = sv->m;
    pn_ctx   *c = sv->c;
    pn_json_doc d;
    if (pn_json_parse(&d, body, 0) < 0 || !pn_json_root(&d) || pn_json_root(&d)->kind != PNJ_OBJ) {
        pn_json_free(&d);
        send_error(fd, "400 Bad Request", NULL, "invalid JSON");
        return;
    }
    pn_json_node *root = pn_json_root(&d);
    req r;
    req_parse(&d, root, sv, &r);

    const char *bad = NULL;
    if (r.top_lp > MAX_TOPLP) bad = "top_logprobs must be 20 or less";
    /* n > 1 would cost a whole extra decode per choice, which is the wrong
     * trade on a board that decodes at twenty tokens a second. Say so rather
     * than accept the field and quietly return one choice: a silent no-op
     * leaves the client believing it got what it asked for. */
    if (pn_json_num(&d, root, "n", 1) > 1) bad = "n > 1 is not supported";
    /* messages present but not an array used to fall through to the `prompt`
     * branch and answer an empty turn with HTTP 200. */
    {
        pn_json_node *ms = chat_mode ? pn_json_get(&d, root, "messages") : NULL;
        if (ms && ms->kind != PNJ_ARR) bad = "messages must be an array";
    }
    if (r.full_logits && (chat_mode || r.stream))
        bad = "full_logits is a non-streaming /v1/completions field";
    if (bad) { pn_json_free(&d); send_error(fd, "400 Bad Request", NULL, bad); return; }

    /* An OpenAI client resends the whole transcript every time, which is why
     * the context is kept between requests: see `prefix_prefill`. */
    pn_chat *ch = NULL;
    const char *text;
    if (chat_mode) {
        ch = pn_chat_new(m->chat_id);
        pn_chat_set_thinking(ch, r.thinking);
        pn_chat_set_effort(ch, r.effort);
        pn_json_node *msgs = pn_json_get(&d, root, "messages");
        /* The schema goes on the last user turn rather than in a system turn
         * of its own. A second system message is not portable across these
         * templates - render_qwen35 drops it outright ("a later one the Jinja
         * rejects"), and LFM2 lifts system turns out of the list upstream, so
         * rendering one in place would diverge from the checkpoint - and a
         * mid-conversation system turn is off-distribution for models this
         * size even where it does render. */
        int last_user = -1;
        if (msgs && msgs->kind == PNJ_ARR)
            for (int i = msgs->first; i >= 0; i = d.nodes[i].next)
                if (!strcmp(pn_json_str(&d, &d.nodes[i], "role", "user"), "user"))
                    last_user = i;

        if (msgs && msgs->kind == PNJ_ARR)
            for (int i = msgs->first; i >= 0; i = d.nodes[i].next) {
                const char *role = pn_json_str(&d, &d.nodes[i], "role", "user");
                /* content is a string, or OpenAI's content-parts array - which
                 * is what most SDKs send even for plain text, not only for the
                 * multimodal case. Reading it with pn_json_str gave "" for the
                 * whole message, so the model answered an empty turn and the
                 * client got HTTP 200 and a non-answer. There is no vision
                 * here, so the text parts are joined and any image part is
                 * dropped; losing the picture is honest, losing the question
                 * was not. */
                pn_json_node *ct = pn_json_get(&d, &d.nodes[i], "content");
                sbuf body = {0};
                if (!ct || ct->kind != PNJ_ARR)
                    sb_puts(&body, pn_json_str(&d, &d.nodes[i], "content", ""));
                else
                    for (int j = ct->first; j >= 0; j = d.nodes[j].next) {
                        const char *t = pn_json_str(&d, &d.nodes[j], "text", "");
                        if (!*t) continue;
                        if (body.n) sb_puts(&body, "\n");
                        sb_puts(&body, t);
                    }
                if (i == last_user && r.schema) {
                    if (body.n) sb_puts(&body, "\n\n");
                    sb_puts(&body, "Answer with a single JSON value matching this "
                                   "JSON Schema, and nothing else:\n");
                    sb_json(&body, &d, r.schema);
                }
                pn_chat_add(ch, role, body.p ? body.p : "");
                sb_free(&body);
            }
        else
            pn_chat_add(ch, "user", pn_json_str(&d, root, "prompt", ""));
        text = pn_chat_render(ch, 1);
    } else {
        text = pn_json_str(&d, root, "prompt", "");
    }

    int max_in = (int)c->max_ctx;
    int32_t *toks = pn_alloc((size_t)max_in * sizeof(int32_t));
    int n = pn_tok_encode(m->tok, text, m->bos_id, toks, max_in);
    if (n < 1 || n >= max_in) {
        bad = n < 1 ? "empty prompt" : "prompt exceeds context";
        send_error(fd, "400 Bad Request", NULL, bad);
        free(toks);
        if (ch) pn_chat_free(ch);
        pn_json_free(&d);
        return;
    }

    /* a request that names no adapter gets the server's; an empty string is
     * how it asks for none at all, which is how the intent example scores
     * the base model against the adapter on one server */
    if (!r.lora) r.lora = sv->dflt_lora; else if (!*r.lora) r.lora = NULL;
    if (!r.steer) { r.steer = sv->dflt_steer; r.steer_scale = sv->dflt_scale; }
    else if (!*r.steer) r.steer = NULL;

    /* Adapter paths come from the request body, so a bad one is a 400 and the
     * server keeps running: the loaders print the reason and return NULL. */
    pn_steer *steer = NULL;
    pn_lora *lora = NULL;
    if (r.steer) {
        steer = pn_steer_load(r.steer, m);
        if (steer) pn_ctx_set_steer(c, steer, r.steer_scale);
    }
    if (r.lora) {
        lora = pn_lora_load(r.lora, m);
        c->lora = lora;
    }
    if ((r.steer && !steer) || (r.lora && !lora)) {
        pn_ctx_set_steer(c, NULL, 0.0f);
        c->lora = NULL;
        if (steer) pn_steer_free(steer);
        if (lora) pn_lora_free(lora, m);
        send_error(fd, "400 Bad Request", NULL,
                   r.steer && !steer ? "steer: cannot load that .pnv"
                                     : "lora: cannot load that .pna");
        free(toks);
        if (ch) pn_chat_free(ch);
        pn_json_free(&d);
        return;
    }

    if (!adapters_match(sv, &r)) cache_drop(sv);
    adapters_record(sv, &r);

    /* Where the snapshot for the next request goes: before the generation
     * prompt, which this turn's answer replaces. The chat's buffer is one
     * buffer, so `text` is rendered again after the measurement. */
    int snap_at = n - 1;
    if (ch && sv->reuse) {
        int32_t *head = pn_alloc((size_t)max_in * sizeof(int32_t));
        int hn = pn_tok_encode(m->tok, pn_chat_render(ch, 0), m->bos_id, head, max_in);
        free(head);
        text = pn_chat_render(ch, 1);
        if (hn > 0 && hn < snap_at) snap_at = hn;
    }
    if (snap_at < 0) snap_at = 0;

    pn_sampler *s = pn_sampler_new(&r.sc, m->vocab);
    pn_gen *g = pn_gen_new(c, s, r.max_tok, r.want_lp);
    pn_gen_set_draft(g, r.draft);
    /* Watching the reasoning block is what splits reasoning_content from
     * content, and what a think_budget needs; /v1/completions has no template
     * and so no block. */
    pn_think_spec th;
    if (chat_mode && pn_chat_think_spec(m->chat_id, r.thinking, r.effort, &th))
        pn_gen_set_think(g, &th, r.think_budget);
    if (r.json_mode) {
        if (!sv->jm) {
            sv->jm = pn_json_mode_new(m->tok, m->vocab, m->eos, m->n_eos);
            fprintf(stderr, "pinfer: json mode: %d states over %u tokens, %.1f MB in %.0f ms\n",
                    pn_json_mode_rows(sv->jm), m->vocab,
                    pn_json_mode_bytes(sv->jm) / 1e6, pn_json_mode_build_ms(sv->jm));
        }
        pn_gen_set_json(g, sv->jm);
    }
    lpacc la = {0};                  /* completions: the parallel-array shape */
    sbuf content = {0};              /* chat: logprobs.content[] */
    int kept;
    if (!chat_mode && r.echo && r.want_lp) {
        /* every prompt position's logits are wanted, so there is nothing to
         * reuse: this is the perplexity path, not the chat one */
        pn_ctx_reset(c);
        double t0 = pn_time_ms();
        pn_gen_prefilled(g, prefill_echo(sv, toks, n, r.top_lp, &la), n);
        g->ms_prefill = pn_time_ms() - t0;
        kept = 0;
        sv->snap_ok = 0;         /* nowhere to come back to, but the tokens
                                  * are still a prefix the next request may
                                  * extend or rewind into */
    } else {
        kept = prefix_prefill(sv, g, toks, n, snap_at);
    }
    cache_prompt(sv, toks, n);
    /* The drafter looks for repeats in everything the context holds, which
     * after prefix reuse is more than this request prefilled. */
    pn_gen_history(g, toks, n);

    float *full = NULL;
    if (r.full_logits) {
        full = pn_alloc((size_t)m->vocab * sizeof(float));
        memcpy(full, g->logits, (size_t)m->vocab * sizeof(float));
    }

    char id[64];
    snprintf(id, sizeof id, "%s-%lu", chat_mode ? "chatcmpl" : "cmpl", ++req_no);
    const char *sobj = chat_mode ? "chat.completion.chunk" : "text_completion";
    long created = (long)time(NULL);
    if (r.stream)
        send_str(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                     "Cache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\n"
                     "Connection: close\r\n\r\n");

    sbuf acc = {0}, racc = {0}, chunk = {0}, lpj = {0};
    char piece[512];
    size_t sent = 0, rsent = 0;
    const char *finish = NULL;

    for (;;) {
        int32_t tok[PN_CHUNK];
        int got = pn_gen_step(g, tok, PN_CHUNK);
        /* every token a step returns has been through the forward pass, and
         * so is part of what the context holds even if the client goes away
         * before it is written */
        for (int j = 0; j < got && sv->prev_n < sv->prev_cap; j++)
            sv->prev[sv->prev_n++] = tok[j];
        if (!got) {
            /* stop strings are the caller's, so a step only ever finishes on
             * the model's own token, the cap, or the context */
            finish = g->finish == PN_FINISH_STOP ? "stop" : "length";
            /* the stop token went through the forward pass too */
            if (g->finish == PN_FINISH_STOP && sv->prev_n < sv->prev_cap)
                sv->prev[sv->prev_n++] = g->last_tok;
            break;
        }
        for (int j = 0; j < got && !finish; j++) {
            const float *lgt = pn_gen_logits(g, j);

            /* The block's markers are scaffolding and go nowhere; what the
             * model wrote inside it is reasoning_content, the rest is the
             * answer. With thinking off every token is the answer and this is
             * the line it was before. */
            int kind = pn_gen_kind(g, j);
            int len = piece_of(m, tok[j], piece, sizeof piece);
            if (len && kind != PN_TOK_MARK && !pn_tok_is_control(m->tok, tok[j]))
                sb_write(kind == PN_TOK_THINK || kind == PN_TOK_FORCE ? &racc : &acc,
                         piece, (size_t)len);

            lpj.n = 0;
            if (lgt && chat_mode) {
                if (content.n) sb_puts(&content, ",");
                lp_content(&content, m, tok[j], lgt, r.top_lp);
                if (r.stream) {
                    sb_puts(&lpj, "{\"content\":[");
                    lp_content(&lpj, m, tok[j], lgt, r.top_lp);
                    sb_puts(&lpj, "]}");
                }
            } else if (lgt) {
                lp_add(&la, m, tok[j], lgt, r.top_lp);
                if (r.stream) {
                    lpacc one = {0};
                    lp_add(&one, m, tok[j], lgt, r.top_lp);
                    lp_json(&one, &lpj);
                    lp_acc_free(&one);
                }
            }

            size_t safe, whole;
            long hit = stop_scan(acc.n ? acc.p : "", acc.n, &r, &safe);
            if (hit < 0 && (whole = utf8_safe(acc.p, acc.n)) < safe) safe = whole;
            size_t rsafe = utf8_safe(racc.p, racc.n);
            if (r.stream) {
                chunk.n = 0;
                sb_printf(&chunk, "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,"
                                  "\"model\":\"%s\",\"choices\":[{\"index\":0,", id, sobj, created,
                          m->hdr.name);
                if (chat_mode) {
                    /* reasoning_content beside content in the delta, the shape
                     * DeepSeek's API, vLLM and llama.cpp all send */
                    sb_puts(&chunk, "\"delta\":{");
                    if (rsafe > rsent) {
                        sb_puts(&chunk, "\"reasoning_content\":\"");
                        sb_esc(&chunk, racc.p + rsent, rsafe - rsent);
                        sb_puts(&chunk, "\",");
                    }
                    sb_puts(&chunk, "\"content\":\"");
                    if (safe > sent) sb_esc(&chunk, acc.p + sent, safe - sent);
                    sb_puts(&chunk, "\"},\"logprobs\":");
                } else {
                    sb_puts(&chunk, "\"text\":\"");
                    if (safe > sent) sb_esc(&chunk, acc.p + sent, safe - sent);
                    sb_puts(&chunk, "\",\"logprobs\":");
                }
                if (lpj.n) sb_cat(&chunk, &lpj); else sb_puts(&chunk, "null");
                sb_puts(&chunk, ",\"finish_reason\":null}]}\n\n");
                send_all(fd, chunk.p, chunk.n);
            }
            sent = safe;
            rsent = rsafe;
            if (hit >= 0) { acc.n = (size_t)hit; acc.p[acc.n] = 0; finish = "stop"; }
            /* One zero-timeout poll over at most seventeen descriptors, against
             * a token that costs 10-60 ms: a slow client keeps being read and
             * a new connection keeps being accepted while the model works. */
            pump(sv, 0);
            if (wr_fail) finish = "abort";
        }
        if (finish) break;
    }
    /* whatever the drafter was holding back goes through the forward pass, so
     * that `prev` and the context agree below even on a stop string */
    pn_gen_finish(g);
    int produced = g->n_tokens;

    sbuf out = {0};
    /* OpenAI's shape for it: how many of the completion tokens were
     * reasoning. That the budget cut the block is not a field OpenAI has, so
     * it is in the log line and nowhere else. */
    int think_cut;
    long n_think = pn_gen_reasoning(g, &think_cut);
    char usage_details[80] = "";
    if (n_think)
        snprintf(usage_details, sizeof usage_details,
                 ",\"completion_tokens_details\":{\"reasoning_tokens\":%ld}", n_think);

    if (!strcmp(finish, "abort")) {
        /* the client is gone; there is nobody to send the closing frame to */
    } else if (r.stream) {
        sb_printf(&out,
            "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":\"%s\",\"choices\":"
            "[{\"index\":0,%s,\"logprobs\":null,\"finish_reason\":\"%s\"}],\"usage\":"
            "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d%s}}\n\ndata: [DONE]\n\n",
            id, sobj, created, m->hdr.name, chat_mode ? "\"delta\":{}" : "\"text\":\"\"",
            finish, n, produced, n + produced, usage_details);
        send_all(fd, out.p, out.n);
    } else {
        sb_printf(&out, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":\"%s\","
                        "\"choices\":[{\"index\":0,", id,
                  chat_mode ? "chat.completion" : "text_completion", created, m->hdr.name);
        if (chat_mode) {
            sb_puts(&out, "\"message\":{\"role\":\"assistant\",");
            if (racc.n) {
                sb_puts(&out, "\"reasoning_content\":\"");
                sb_esc(&out, racc.p, racc.n);
                sb_puts(&out, "\",");
            }
            sb_puts(&out, "\"content\":\"");
        } else {
            sb_puts(&out, "\"text\":\"");
        }
        if (!chat_mode && r.echo) sb_esc(&out, text, strlen(text));
        if (acc.n) sb_esc(&out, acc.p, acc.n);
        sb_puts(&out, chat_mode ? "\"},\"logprobs\":" : "\",\"logprobs\":");
        if (!r.want_lp)       sb_puts(&out, "null");
        else if (!chat_mode)  lp_json(&la, &out);
        else { sb_puts(&out, "{\"content\":["); sb_cat(&out, &content); sb_puts(&out, "]}"); }
        sb_printf(&out, ",\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,"
                        "\"completion_tokens\":%d,\"total_tokens\":%d%s}",
                  finish, n, produced, n + produced, usage_details);
        if (full) {
            sb_puts(&out, ",\"full_logits\":[");
            for (uint32_t i = 0; i < m->vocab; i++) { if (i) sb_puts(&out, ","); sb_num(&out, full[i]); }
            sb_puts(&out, "]");
        }
        sb_puts(&out, "}");
        send_body(fd, "200 OK", NULL, out.p, out.n);
    }

    char dr[96] = "";
    int dl = 0;
    if (n_think) dl = snprintf(dr, sizeof dr, ", think %ld%s", n_think, think_cut ? " (cut)" : "");
    if (g->n_drafted) snprintf(dr + dl, sizeof dr - (size_t)dl, ", draft %ld/%ld", g->n_accepted, g->n_drafted);
    fprintf(stderr, "pinfer: %s prefix %d of %d tokens, prefill %d tok in %.0f ms, "
                    "decode %d tok in %.0f ms%s, finish %s\n",
            chat_mode ? "/v1/chat/completions" : "/v1/completions",
            kept, n, n - kept, g->ms_prefill, produced, g->ms_decode, dr, finish);

    /* The one invariant the reuse rests on: what `prev` says the context holds
     * is what it holds. Anything that broke it costs a re-prefill, not a wrong
     * answer. */
    if (sv->prev_n != (int)c->pos) cache_drop(sv);

    if (steer) { pn_ctx_set_steer(c, NULL, 0.0f); pn_steer_free(steer); }
    if (lora) { c->lora = NULL; pn_lora_free(lora, m); }
    sb_free(&out); sb_free(&acc); sb_free(&racc); sb_free(&chunk); sb_free(&lpj);
    sb_free(&content);
    lp_acc_free(&la);
    free(full); free(toks);
    pn_gen_free(g);
    pn_sampler_free(s);
    if (ch) pn_chat_free(ch);
    pn_json_free(&d);
}


/* ---------------------------------------------------------- embeddings -- */

/* The vector as OpenAI's "base64" encoding_format: the float32 bytes,
 * little-endian whatever the host is, base64 in place of the array. */
static void sb_b64_floats(sbuf *b, const float *v, int n) {
    static const char a[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t nb = (size_t)n * 4;
    for (size_t i = 0; i < nb; i += 3) {
        unsigned char t[3] = { 0, 0, 0 };
        for (size_t j = 0; j < 3 && i + j < nb; j++) {
            uint32_t u;
            memcpy(&u, &v[(i + j) / 4], sizeof u);
            t[j] = (unsigned char)(u >> (8 * ((i + j) % 4)));
        }
        char q[4] = { a[t[0] >> 2], a[(t[0] & 3) << 4 | t[1] >> 4],
                      i + 1 < nb ? a[(t[1] & 15) << 2 | t[2] >> 6] : '=',
                      i + 2 < nb ? a[t[2] & 63] : '=' };
        sb_write(b, q, 4);
    }
}

/* One input, from the text to the vector the endpoint returns: encode, append
 * the token whose position is pooled, run, unit norm, Matryoshka truncation.
 * Returns the tokens fed, or -1 with why in `err` - an input that does not fit
 * the context is this request's 400 and not a reason to take the server down,
 * which is what pn_embed does with one. */
static int embed_one(pn_model *m, pn_ctx *c, const char *text, int idx, int dims,
                     float *out, char *err, size_t errn) {
    int32_t bos = pn_has_param(m, "embed.bos") ? pn_param_i32(m, "embed.bos") : -1;
    int32_t eos = pn_has_param(m, "embed.eos") ? pn_param_i32(m, "embed.eos") : -1;
    int cap = (int)c->max_ctx + 1;
    int32_t *toks = pn_alloc((size_t)cap * sizeof(int32_t));
    /* pn_tok_encode counts past max_out without writing there, so the length
     * in the message below is the real one however long the input was */
    int n = pn_tok_encode(m->tok, text, bos, toks, cap);
    if (eos >= 0) { if (n < cap) toks[n] = eos; n++; }
    if (n < 1 || n > (int)c->max_ctx) {
        snprintf(err, errn, "input %d is %d tokens, the context is %u", idx, n, c->max_ctx);
        free(toks);
        return -1;
    }
    pn_embed(c, toks, (uint32_t)n, out);
    free(toks);

    /* Normalising the first `dims` components alone is exactly what
     * normalising the whole vector and then truncating it leaves: the
     * full-length norm is a scalar that the second normalisation divides out
     * again. That pair is what truncate_dim + Normalize hands back. */
    if (pn_param_u32_or(m, "embed.normalize", 0)) {
        int nd = dims ? dims : (int)m->hidden;
        double s = 0;
        for (int i = 0; i < nd; i++) s += (double)out[i] * out[i];
        if (s > 0.0) {
            float inv = (float)(1.0 / sqrt(s));
            for (int i = 0; i < nd; i++) out[i] *= inv;
        }
    }
    return n;
}

static void handle_embeddings(server *sv, int fd, char *body) {
    pn_model *m = sv->m;
    pn_json_doc d;
    if (pn_json_parse(&d, body, 0) < 0 || !pn_json_root(&d) || pn_json_root(&d)->kind != PNJ_OBJ) {
        pn_json_free(&d);
        send_error(fd, "400 Bad Request", NULL, "invalid JSON");
        return;
    }
    pn_json_node *root = pn_json_root(&d);
    char msg[256];

    /* A chat model has no pooling module and no training for one, so the only
     * honest answer is that this is the wrong file - not a vector read off the
     * last position of a model that never learned to put meaning there. */
    uint32_t pool = pn_param_u32_or(m, "embed.pool", 0);
    if (!pn_has_param(m, "embed.pool") || pool != 1) {
        if (!pn_has_param(m, "embed.pool"))
            snprintf(msg, sizeof msg, "not an embedding model: %s carries no embed.pool "
                     "param; convert a sentence-transformers checkpoint", m->hdr.name);
        else
            snprintf(msg, sizeof msg, "embed.pool %u is not last-token pooling; only a "
                     "decoder body runs here", pool);
        pn_json_free(&d);
        send_error(fd, "400 Bad Request", NULL, msg);
        return;
    }

    /* OpenAI takes token ids and arrays of them here as well; this takes text,
     * and says so rather than embedding something else. */
    const char *bad = NULL;
    int n_in = 0;
    pn_json_node *in = pn_json_get(&d, root, "input");
    if (in && in->kind == PNJ_STR) {
        n_in = 1;
        if (!*in->v.str) bad = "input must not be empty";
    } else if (in && in->kind == PNJ_ARR) {
        for (int i = in->first; i >= 0; i = d.nodes[i].next) {
            if (d.nodes[i].kind != PNJ_STR) { bad = "input must be a string or an array of strings"; break; }
            if (!*d.nodes[i].v.str) { bad = "input must not be empty"; break; }
            n_in++;
        }
        if (!bad && !n_in) bad = "input must not be empty";
    } else bad = "input must be a string or an array of strings";

    int dims = 0;
    pn_json_node *dn = bad ? NULL : pn_json_get(&d, root, "dimensions");
    if (dn) {
        double want = dn->kind == PNJ_NUM ? dn->v.num : -1.0;
        if (want < 1.0 || want > (double)m->hidden || want != (double)(int)want) {
            snprintf(msg, sizeof msg, "dimensions must be a whole number in 1..%u", m->hidden);
            bad = msg;
        } else dims = (int)want;
    }
    /* No quote in any of these: send_error writes the message into a JSON
     * string without escaping it. */
    const char *fmt = pn_json_str(&d, root, "encoding_format", "float");
    int b64 = !strcmp(fmt, "base64");
    if (!bad && !b64 && strcmp(fmt, "float")) bad = "encoding_format must be float or base64";
    if (bad) { pn_json_free(&d); send_error(fd, "400 Bad Request", NULL, bad); return; }

    double t0 = pn_time_ms();
    int nd = dims ? dims : (int)m->hidden;
    float *v = pn_alloc((size_t)m->hidden * sizeof(float));
    sbuf out = {0};
    sb_puts(&out, "{\"object\":\"list\",\"data\":[");
    int total = 0, fail = 0, node = in->kind == PNJ_ARR ? in->first : -1;
    for (int idx = 0; idx < n_in; idx++) {
        const char *text = in->kind == PNJ_ARR ? d.nodes[node].v.str : in->v.str;
        if (node >= 0) node = d.nodes[node].next;
        int n = embed_one(m, sv->c, text, idx, dims, v, msg, sizeof msg);
        if (n < 0) { fail = 1; break; }
        total += n;
        sb_printf(&out, "%s{\"object\":\"embedding\",\"index\":%d,\"embedding\":",
                  idx ? "," : "", idx);
        if (b64) {
            sb_puts(&out, "\"");
            sb_b64_floats(&out, v, nd);
            sb_puts(&out, "\"");
        } else {
            sb_puts(&out, "[");
            for (int i = 0; i < nd; i++) { if (i) sb_puts(&out, ","); sb_num(&out, v[i]); }
            sb_puts(&out, "]");
        }
        sb_puts(&out, "}");
    }
    /* pn_embed resets the context, so what the chat cache says it holds is no
     * longer what it holds */
    cache_drop(sv);
    free(v);

    if (fail) {
        sb_free(&out);
        pn_json_free(&d);
        send_error(fd, "400 Bad Request", NULL, msg);
        return;
    }
    sb_printf(&out, "],\"model\":\"%s\",\"usage\":{\"prompt_tokens\":%d,\"total_tokens\":%d}}",
              m->hdr.name, total, total);
    send_body(fd, "200 OK", NULL, out.p, out.n);
    fprintf(stderr, "pinfer: /v1/embeddings %d input%s, %d tokens, %d dims, %.1f ms\n",
            n_in, n_in == 1 ? "" : "s", total, nd, pn_time_ms() - t0);
    sb_free(&out);
    pn_json_free(&d);
}

/* -------------------------------------------------------------- rerank -- */

/* Qwen3's judge layout: the query and one document go through the model as a
 * single chat turn, and the answer is how much more likely `yes` is than `no`
 * as the next token. The file carries the wrapper it was trained with -
 * rerank.prefix is the system turn, rerank.suffix the assistant's opening -
 * and the three fragments between them are written here, once:
 *
 *   prefix + "<Instruct>: " + instruction +
 *            "\n<Query>: " + query + "\n<Document>: " + document + suffix
 *
 * That whole string is what gets encoded. Encoding the parts and joining the
 * ids gives a different sequence, because the merges that span a seam are
 * never made, and the scores then drift from the reference implementation. */

/* One document's answer, before the sort. */
typedef struct { int idx; double score; } rr_hit;

/* Best first, and ties in the order the documents were given: two runs over
 * the same input then produce the same list. */
static int rr_cmp(const void *a, const void *b) {
    const rr_hit *x = a, *y = b;
    if (x->score != y->score) return x->score < y->score ? 1 : -1;
    return x->idx - y->idx;
}

/* One built prompt to P(yes). Every document in a request shares a long head -
 * the system turn, the instruction, the query - so only the part the context
 * does not already hold is forwarded; `prev` is the previous document's ids
 * and holds max_ctx + 1 of them. Returns the prompt's length in tokens and
 * adds what was actually forwarded to *fed, or -1 with why in `err`: a
 * document that does not fit is this request's 400, not a reason to take the
 * server down, which is what pn_prefill does with one. */
static int rerank_one(pn_model *m, pn_ctx *c, const char *text, int idx,
                      const int32_t *rows, int32_t *prev, int *prev_n,
                      int *fed, double *score, char *err, size_t errn) {
    int cap = (int)c->max_ctx + 1;
    int32_t *ids = pn_alloc((size_t)cap * sizeof(int32_t));
    /* pn_tok_encode counts past max_out without writing there, so the length
     * in the message below is the real one however long the document was */
    int n = pn_tok_encode(m->tok, text, -1, ids, cap);
    if (n < 1 || n > (int)c->max_ctx) {
        snprintf(err, errn, "document %d is %d tokens, the context is %u", idx, n, c->max_ctx);
        free(ids);
        return -1;
    }
    /* At least one token has to be forwarded: pn_forward_rows reads the logits
     * at the position it last ran. */
    int k = 0;
    while (k < *prev_n && k < n - 1 && k < (int)c->pos && ids[k] == prev[k]) k++;
    if (!pn_ctx_rewind(c, (uint32_t)k)) { pn_ctx_reset(c); k = 0; }

    float lg[2];
    pn_forward_rows(c, ids + k, (uint32_t)(n - k), rows, 2, lg);
    *fed += n - k;
    /* log-softmax over the two logits, then exp: one logistic on their
     * difference, in double because the gap runs to a dozen nats */
    *score = 1.0 / (1.0 + exp((double)lg[0] - (double)lg[1]));
    memcpy(prev, ids, (size_t)n * sizeof(int32_t));
    *prev_n = n;
    free(ids);
    return n;
}

static void handle_rerank(server *sv, int fd, char *body) {
    pn_model *m = sv->m;
    pn_json_doc d;
    if (pn_json_parse(&d, body, 0) < 0 || !pn_json_root(&d) || pn_json_root(&d)->kind != PNJ_OBJ) {
        pn_json_free(&d);
        send_error(fd, "400 Bad Request", NULL, "invalid JSON");
        return;
    }
    pn_json_node *root = pn_json_root(&d);
    char msg[256];

    /* Which token means yes is the file's, and a model that was never trained
     * to answer the judge prompt has no such token: the only honest answer is
     * that this is the wrong file, not a probability off an arbitrary row. */
    if (!pn_has_param(m, "rerank.yes")) {
        snprintf(msg, sizeof msg, "not a reranker: %s carries no rerank.yes param",
                 m->hdr.name);
        pn_json_free(&d);
        send_error(fd, "400 Bad Request", NULL, msg);
        return;
    }

    const char *bad = NULL;
    pn_json_node *qn = pn_json_get(&d, root, "query");
    if (!qn || qn->kind != PNJ_STR || !*qn->v.str) bad = "query must be a non-empty string";

    /* Jina and Cohere both take a bare string or a {text} object here, and
     * clients send either. */
    pn_json_node *dl = bad ? NULL : pn_json_get(&d, root, "documents");
    int n_doc = 0;
    if (!bad && (!dl || dl->kind != PNJ_ARR))
        bad = "documents must be an array of strings or of objects with a text field";
    for (int i = bad ? -1 : dl->first; i >= 0; i = d.nodes[i].next) {
        pn_json_node *e = &d.nodes[i];
        pn_json_node *t = e->kind == PNJ_OBJ ? pn_json_get(&d, e, "text") : e;
        if (!t || t->kind != PNJ_STR) {
            bad = "each document must be a string or an object with a string text";
            break;
        }
        n_doc++;
    }
    if (!bad && !n_doc) bad = "documents must not be empty";

    int top_n = n_doc;
    pn_json_node *tn = bad ? NULL : pn_json_get(&d, root, "top_n");
    if (tn) {
        double want = tn->kind == PNJ_NUM ? tn->v.num : -1.0;
        if (want < 1.0 || want > (double)n_doc || want != (double)(int)want) {
            snprintf(msg, sizeof msg, "top_n must be a whole number in 1..%d", n_doc);
            bad = msg;
        } else top_n = (int)want;
    }
    pn_json_node *rd = bad ? NULL : pn_json_get(&d, root, "return_documents");
    int want_docs = 0;
    if (rd) {
        if (rd->kind != PNJ_BOOL) bad = "return_documents must be true or false";
        else want_docs = rd->v.bool_;
    }
    pn_json_node *ins = bad ? NULL : pn_json_get(&d, root, "instruction");
    if (ins && ins->kind != PNJ_STR) bad = "instruction must be a string";
    /* No quote in any of these: send_error writes the message into a JSON
     * string without escaping it. */
    if (bad) { pn_json_free(&d); send_error(fd, "400 Bad Request", NULL, bad); return; }

    const char *meta = pn_model_meta(m, "rerank.instruction");
    const char *instr = ins ? ins->v.str : meta ? meta : "";
    const char *prefix = pn_model_meta(m, "rerank.prefix");
    const char *suffix = pn_model_meta(m, "rerank.suffix");
    int32_t rows[2] = { (int32_t)pn_param_u32(m, "rerank.no"),
                        (int32_t)pn_param_u32(m, "rerank.yes") };

    double t0 = pn_time_ms();
    sbuf p = {0};
    sb_puts(&p, prefix ? prefix : "");
    sb_puts(&p, "<Instruct>: ");
    sb_puts(&p, instr);
    sb_puts(&p, "\n<Query>: ");
    sb_puts(&p, qn->v.str);
    sb_puts(&p, "\n<Document>: ");
    size_t head = p.n;                 /* everything the documents share */

    const char **docs = pn_alloc((size_t)n_doc * sizeof *docs);
    rr_hit *hits = pn_alloc((size_t)n_doc * sizeof *hits);
    int32_t *prev = pn_alloc(((size_t)sv->c->max_ctx + 1) * sizeof(int32_t));
    int node = dl->first;
    for (int i = 0; i < n_doc; i++, node = d.nodes[node].next) {
        pn_json_node *e = &d.nodes[node];
        docs[i] = e->kind == PNJ_OBJ ? pn_json_get(&d, e, "text")->v.str : e->v.str;
    }

    pn_ctx_reset(sv->c);
    int prev_n = 0, fed = 0, total = 0, fail = 0;
    for (int i = 0; i < n_doc; i++) {
        p.n = head;
        sb_puts(&p, docs[i]);
        sb_puts(&p, suffix ? suffix : "");
        int n = rerank_one(m, sv->c, p.p, i, rows, prev, &prev_n, &fed,
                           &hits[i].score, msg, sizeof msg);
        if (n < 0) { fail = 1; break; }
        hits[i].idx = i;
        total += n;
    }
    /* what the context holds is now the last pair, not the chat transcript */
    cache_drop(sv);
    sb_free(&p);
    free(prev);

    if (fail) {
        free(hits); free(docs);
        pn_json_free(&d);
        send_error(fd, "400 Bad Request", NULL, msg);
        return;
    }

    qsort(hits, (size_t)n_doc, sizeof *hits, rr_cmp);
    sbuf out = {0};
    sb_puts(&out, "{\"model\":\"");
    sb_esc(&out, m->hdr.name, strlen(m->hdr.name));
    sb_puts(&out, "\",\"results\":[");
    for (int i = 0; i < top_n; i++) {
        sb_printf(&out, "%s{\"index\":%d,\"relevance_score\":", i ? "," : "", hits[i].idx);
        sb_num(&out, hits[i].score);
        if (want_docs) {
            const char *t = docs[hits[i].idx];
            sb_puts(&out, ",\"document\":{\"text\":\"");
            sb_esc(&out, t, strlen(t));
            sb_puts(&out, "\"}");
        }
        sb_puts(&out, "}");
    }
    sb_printf(&out, "],\"usage\":{\"total_tokens\":%d}}", total);
    send_body(fd, "200 OK", NULL, out.p, out.n);
    fprintf(stderr, "pinfer: /v1/rerank %d document%s, %d tokens (%d fed, %d reused), %.1f ms\n",
            n_doc, n_doc == 1 ? "" : "s", total, fed, total - fed, pn_time_ms() - t0);
    sb_free(&out);
    free(hits); free(docs);
    pn_json_free(&d);
}


/* --------------------------------------------------------- connections -- */

/* The request line, rather than a strstr over the whole request: a body that
 * happens to contain the word /health is not a routing decision. */
static int req_line(const char *rq, size_t n, char *meth, size_t nm,
                    char *path, size_t np) {
    size_t i = 0, j = 0;
    while (i < n && rq[i] != ' ' && rq[i] != '\r' && rq[i] != '\n') {
        if (j + 1 < nm) meth[j++] = rq[i];
        i++;
    }
    meth[j] = 0;
    if (i >= n || rq[i] != ' ') return 0;
    i++;
    j = 0;
    /* the query string is not part of any route here */
    while (i < n && rq[i] != ' ' && rq[i] != '?' && rq[i] != '\r' && rq[i] != '\n') {
        if (j + 1 < np) path[j++] = rq[i];
        i++;
    }
    path[j] = 0;
    return j > 0;
}

/* The value of a header, over the header block only. */
static long header_long(const char *rq, size_t end, const char *name, long dflt) {
    size_t L = strlen(name);
    for (size_t p = 0; p + L < end; p++) {
        if (p && !(rq[p - 1] == '\n')) continue;
        if (strncasecmp(rq + p, name, L) || rq[p + L] != ':') continue;
        return strtol(rq + p + L + 1, NULL, 10);
    }
    return dflt;
}

static void conn_drop(server *sv, int i) {
    conn *k = &sv->cn[i];
    if (k->fd < 0) return;
    close(k->fd);
    sb_free(&k->in);
    memset(k, 0, sizeof *k);
    k->fd = -1;
    for (int j = 0; j < sv->fifo_n; j++)
        if (sv->fifo[j] == i) {
            memmove(sv->fifo + j, sv->fifo + j + 1, (size_t)(sv->fifo_n - j - 1) * sizeof(int));
            sv->fifo_n--;
            break;
        }
}

/* Headers, then Content-Length bytes of body; a request without one (a GET)
 * is whole at the blank line. The header search resumes where the last one
 * left off, minus the three bytes a terminator could straddle. */
static int req_whole(conn *k) {
    if (!k->body_off) {
        size_t from = k->scan > 3 ? k->scan - 3 : 0;
        for (size_t p = from; p + 4 <= k->in.n; p++)
            if (!memcmp(k->in.p + p, "\r\n\r\n", 4)) { k->body_off = p + 4; break; }
        k->scan = k->in.n;
        if (!k->body_off) return 0;
        k->content_len = header_long(k->in.p, k->body_off, "Content-Length", -1);
    }
    return k->content_len <= 0 || (long)(k->in.n - k->body_off) >= k->content_len;
}

static void conn_read(server *sv, int i) {
    conn *k = &sv->cn[i];
    for (;;) {
        sb_grow(&k->in, 16384);
        ssize_t got = read(k->fd, k->in.p + k->in.n, k->in.cap - k->in.n - 1);
        if (got > 0) {
            k->in.n += (size_t)got;
            k->in.p[k->in.n] = 0;
            k->last = pn_time_ms();
            if (k->in.n > MAX_REQ) {
                send_error(k->fd, "413 Payload Too Large", NULL, "request over 1 MB");
                conn_drop(sv, i);
                return;
            }
            continue;
        }
        if (got == 0) {                       /* the peer is done sending */
            if (!req_whole(k)) { conn_drop(sv, i); return; }
            break;
        }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        conn_drop(sv, i);
        return;
    }
    if (req_whole(k) && !k->ready) {
        k->ready = 1;
        sv->fifo[sv->fifo_n++] = i;
    }
}

static void conn_accept(server *sv) {
    for (;;) {
        int fd = accept(sv->ls, NULL, NULL), one = 1;
        if (fd < 0) return;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        fcntl(fd, F_SETFL, O_NONBLOCK);       /* before any write: this can run
                                               * in the middle of a generation */
        int i = -1;
        for (int j = 0; j < MAX_CONN; j++) if (sv->cn[j].fd < 0) { i = j; break; }
        if (i < 0) {
            /* Sixteen are already waiting. Saying so is kinder than a
             * connection that sits in the backlog until something times out. */
            send_error(fd, "503 Service Unavailable", "Retry-After: 5\r\n",
                       "too many connections");
            close(fd);
            continue;
        }
        conn *k = &sv->cn[i];
        k->fd = fd;
        k->content_len = -1;
        k->last = pn_time_ms();
    }
}

/* One poll pass: accept what is waiting, read what has arrived, drop what has
 * gone quiet, and put whatever became whole on the FIFO. Called with a
 * blocking timeout when the server is idle and with 0 once per generated
 * token while it is not. */
static void pump(server *sv, int timeout_ms) {
    struct pollfd pf[MAX_CONN + 1];
    int slot[MAX_CONN + 1], nf = 0;
    /* A 413 or a 503 written to some other client here must not be mistaken
     * for the active client hanging up: this runs inside that generation. */
    int saved = wr_fail;

    pf[nf].fd = sv->ls; pf[nf].events = POLLIN; slot[nf] = -1; nf++;
    for (int i = 0; i < MAX_CONN; i++) {
        if (sv->cn[i].fd < 0 || sv->cn[i].ready) continue;   /* queued: not read again */
        pf[nf].fd = sv->cn[i].fd; pf[nf].events = POLLIN; slot[nf] = i; nf++;
    }
    if (poll(pf, (nfds_t)nf, timeout_ms) > 0) {
        for (int j = 1; j < nf; j++)
            if (pf[j].revents) conn_read(sv, slot[j]);
        if (pf[0].revents & POLLIN) conn_accept(sv);
    }

    double now = pn_time_ms();
    for (int i = 0; i < MAX_CONN; i++)
        if (sv->cn[i].fd >= 0 && !sv->cn[i].ready && now - sv->cn[i].last > IDLE_MS)
            conn_drop(sv, i);                 /* silently: it never asked for anything */
    wr_fail = saved;
}

/* ---------------------------------------------------------------- main -- */

static void route(server *sv, int fd, char *rq, size_t body_off) {
    char meth[16], path[128];
    if (!req_line(rq, body_off, meth, sizeof meth, path, sizeof path)) {
        send_error(fd, "400 Bad Request", NULL, "malformed request line");
        return;
    }
    int post = !strcmp(meth, "POST");
    if (!strcmp(meth, "OPTIONS"))
        send_str(fd, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: *\r\n"
                     "Content-Length: 0\r\nConnection: close\r\n\r\n");
    else if (post && !strcmp(path, "/v1/chat/completions"))
        handle_completion(sv, fd, rq + body_off, 1);
    else if (post && !strcmp(path, "/v1/completions"))
        handle_completion(sv, fd, rq + body_off, 0);
    else if (post && !strcmp(path, "/v1/embeddings"))
        handle_embeddings(sv, fd, rq + body_off);
    else if (post && !strcmp(path, "/v1/rerank"))
        handle_rerank(sv, fd, rq + body_off);
    else if (!strcmp(path, "/v1/models")) {
        /* The OpenAI shape, plus a `pinfer` block a client can read the
         * reasoning controls off. `reasoning` is what the template does:
         * "none" (no block), "switch" (enable_thinking turns it on) or
         * "always" (the model reasons whatever the request says, as LFM2.5
         * -think and K2-Horizon do). `effort` says what reasoning_effort
         * reaches: "budget" scales think_budget around the file's default,
         * "prompt" changes the prompt as well (K2's three markers, Granite
         * 4.2's low line). `think_budget` is the medium level. */
        pn_think_spec th;
        uint32_t cid = sv->m->chat_id;
        const char *mode = pn_chat_think_spec(cid, 0, NULL, &th) ? "always"
                         : pn_chat_think_spec(cid, 1, NULL, &th) ? "switch" : "none";
        int prompt_effort = pn_chat_effort_in_prompt(cid);
        char b[768];
        snprintf(b, sizeof b, "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                              "\"created\":%ld,\"owned_by\":\"local\",\"pinfer\":{"
                              "\"arch\":\"%s\",\"chat\":\"%s\",\"reasoning\":\"%s\","
                              "\"effort\":\"%s\",\"think_budget\":%d}}]}",
                 sv->m->hdr.name, (long)time(NULL), sv->m->hdr.arch, pn_chat_name(cid),
                 mode, prompt_effort ? "prompt" : "budget",
                 (int)pn_gen_default(sv->m, 1, "budget", PN_THINK_BUDGET, NULL));
        send_json(fd, "200 OK", b);
    } else if (!strcmp(path, "/health"))
        send_json(fd, "200 OK", "{\"status\":\"ok\"}");
    else
        send_error(fd, "404 Not Found", NULL, "unknown endpoint");
}

/* Take the head of the FIFO out of the connection table and answer it. For
 * the length of one request that socket is the active client: blocking, with
 * a send timeout so a client that stops reading cannot hold the model, and
 * invisible to pump(), which goes on serving everyone else. */
static void serve_head(server *sv) {
    int i = sv->fifo[0];
    memmove(sv->fifo, sv->fifo + 1, (size_t)(--sv->fifo_n) * sizeof(int));

    conn *k = &sv->cn[i];
    int fd = k->fd;
    char *rq = k->in.p;
    size_t body_off = k->body_off;
    if (k->content_len > 0 && body_off + (size_t)k->content_len < k->in.n)
        rq[body_off + (size_t)k->content_len] = 0;   /* ignore anything pipelined behind it */
    memset(k, 0, sizeof *k);
    k->fd = -1;

    struct timeval tv = { WRITE_S, 0 };
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) & ~O_NONBLOCK);

    wr_fail = 0;
    route(sv, fd, rq, body_off);
    close(fd);
    free(rq);
}

int pn_serve_main(int argc, char **argv) {
    const char *model_path = NULL, *host = "127.0.0.1";
    int port = 8000, ctx = 4096, n_predict = -1, warm = 1, reuse = 1;
    int draft = PN_DRAFT_DEFAULT;
    const char *dflt_lora = NULL, *dflt_steer = NULL;
    float dflt_scale = 1.0f;

    for (int i = 1; i < argc; i++) {    /* argv[0] is the subcommand */
        const char *a = argv[i];
        #define NEXT() (i + 1 < argc ? argv[++i] : "")
        if      (!strcmp(a, "-p") || !strcmp(a, "--port")) port = atoi(NEXT());
        else if (!strcmp(a, "--host")) host = NEXT();
        else if (!strcmp(a, "-c")) ctx = atoi(NEXT());
        else if (!strcmp(a, "-n")) n_predict = atoi(NEXT());
        else if (!strcmp(a, "-t")) pn_set_nthreads(atoi(NEXT()));
        else if (!strcmp(a, "--no-warm")) warm = 0;
        else if (!strcmp(a, "--no-cache")) reuse = 0;
        else if (!strcmp(a, "--draft")) draft = atoi(NEXT());
        else if (!strcmp(a, "--lora")) dflt_lora = NEXT();
        else if (!strcmp(a, "--steer")) dflt_steer = NEXT();
        else if (!strcmp(a, "--steer-scale")) dflt_scale = (float)atof(NEXT());
        else if (a[0] != '-' && !model_path) model_path = a;
        #undef NEXT
    }
    if (!model_path) model_path = pn_find_model();
    if (!model_path) {
        fprintf(stderr, "usage: pinfer serve <model.pnf> [-p port] [-c ctx] [-t threads]"
                        " [-n max] [--no-warm] [--no-cache] [--draft K]\n"
                        "       [--lora F.pna] [--steer F.pnv [--steer-scale K]]\n"
                        "\n-n is the default cap on a request without max_tokens; the default\n"
                        "is -1, meaning whatever is left of the context.\n"
                        "--no-cache prefills every request from zero instead of reusing the\n"
                        "prefix the context already holds.\n"
                        "--draft is prompt-lookup decoding, K tokens proposed per step and\n"
                        "verified in one pass (default 3, 0 = off); a request may send its\n"
                        "own `draft` field.\n"
                        "--lora and --steer apply to every request that names no adapter of\n"
                        "its own; a request's `lora` / `steer` field replaces them.\n");
        return 1;
    }

    signal(SIGPIPE, SIG_IGN);
    pn_pool_start(pn_nthreads());

    pn_model m;
    pn_model_load(&m, model_path);
    /* a server should never make its first request pay for the disk read */
    double mbs = warm ? pn_model_prefault(&m) : 0.0;
    pn_ctx *c = pn_ctx_new(&m, (uint32_t)ctx);

    server sv;
    memset(&sv, 0, sizeof sv);
    sv.m = &m; sv.c = c; sv.n_predict = n_predict; sv.reuse = reuse;
    sv.draft = draft;
    sv.dflt_lora = dflt_lora; sv.dflt_steer = dflt_steer; sv.dflt_scale = dflt_scale;
    /* a bad path on the command line ends the run here, with the loader's own
     * line saying why; a bad one in a request is that request's 400 */
    if (dflt_lora) { pn_lora *t = pn_lora_load(dflt_lora, &m); if (!t) return 1; pn_lora_free(t, &m); }
    if (dflt_steer) { pn_steer *t = pn_steer_load(dflt_steer, &m); if (!t) return 1; pn_steer_free(t); }
    sv.prev_cap = (int)c->max_ctx + 8;
    sv.prev = pn_alloc((size_t)sv.prev_cap * sizeof(int32_t));
    /* full, because a divergence inside a long answer is exactly the case a
     * light snapshot cannot rewind; it is taken once per request */
    sv.snap = pn_snap_new(c, 1);
    for (int i = 0; i < MAX_CONN; i++) sv.cn[i].fd = -1;

    int one = 1;
    sv.ls = socket(AF_INET, SOCK_STREAM, 0);
    setsockopt(sv.ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    sa.sin_addr.s_addr = inet_addr(host);
    if (bind(sv.ls, (struct sockaddr *)&sa, sizeof sa) < 0) pn_die("bind: %s", strerror(errno));
    if (listen(sv.ls, MAX_CONN) < 0) pn_die("listen: %s", strerror(errno));
    fcntl(sv.ls, F_SETFL, O_NONBLOCK);

    char w[32] = "cold";
    if (warm) snprintf(w, sizeof w, "warm at %.0f MB/s", mbs);
    fprintf(stderr, "pinfer: %s on http://%s:%d — %s, %d threads, ctx %u tokens, %s, %s\n",
            m.hdr.name, host, port, pn_backend_name, pn_nthreads(), c->max_ctx,
            reuse ? "kept across requests" : "reset every request", w);

    for (;;) {
        if (sv.fifo_n) serve_head(&sv);
        else pump(&sv, 1000);
    }
}
