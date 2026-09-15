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
 * for the duration of one request. */
#define _GNU_SOURCE
#include "pinfer.h"
#include "json.h"

#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <signal.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <arpa/inet.h>


#define MAX_STOP   8
#define MAX_TOPLP 20

typedef struct { pn_model *m; pn_ctx *c; int n_predict; } server;

/* ------------------------------------------------------------- buffers -- */

typedef struct { char *p; size_t n, cap; } sbuf;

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

static void send_all(int fd, const char *buf, size_t n) {
    while (n) {
        ssize_t k = write(fd, buf, n);
        if (k <= 0) return;
        buf += k; n -= (size_t)k;
    }
}
static void send_str(int fd, const char *s) { send_all(fd, s, strlen(s)); }

static void send_body(int fd, const char *status, const char *body, size_t len) {
    char hdr[256];
    int n = snprintf(hdr, sizeof hdr,
        "HTTP/1.1 %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", status, len);
    send_all(fd, hdr, (size_t)n);
    send_all(fd, body, len);
}
static void send_json(int fd, const char *status, const char *body) { send_body(fd, status, body, strlen(body)); }
static void send_error(int fd, const char *status, const char *msg) {
    char b[512];
    int n = snprintf(b, sizeof b,
        "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}", msg);
    send_body(fd, status, b, (size_t)n);
}

/* ------------------------------------------------------------- request -- */

typedef struct {
    int stream, echo, want_lp, top_lp, full_logits, thinking, max_tok, n_stop;
    int think_budget;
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
    /* absent means the remaining context, which is what -1 asks pn_gen for */
    r->max_tok     = (int)pn_json_num(d, root, "max_tokens", sv->n_predict);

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

    r->steer       = pn_json_str(d, root, "steer", NULL);
    r->lora        = pn_json_str(d, root, "lora", NULL);
    r->steer_scale = (float)pn_json_num(d, root, "steer_scale", 1.0);
    r->effort      = pn_json_str(d, root, "reasoning_effort", NULL);
    /* past this many reasoning tokens the block is closed for the model */
    r->think_budget = (int)pn_json_num(d, root, "think_budget", 0);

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
    r->sc.repeat_penalty = (float)pn_json_num(d, root, "repeat_penalty",
                                  pn_json_num(d, root, "repetition_penalty",
                                              GDEF("repeat", 1.05)));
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

/* --------------------------------------------------------- completions -- */

static unsigned long req_no = 0;

static void handle_completion(server *sv, int fd, char *body, int chat_mode) {
    pn_model *m = sv->m;
    pn_ctx   *c = sv->c;
    pn_json_doc d;
    if (pn_json_parse(&d, body, 0) < 0 || !pn_json_root(&d) || pn_json_root(&d)->kind != PNJ_OBJ) {
        pn_json_free(&d);
        send_error(fd, "400 Bad Request", "invalid JSON");
        return;
    }
    pn_json_node *root = pn_json_root(&d);
    req r;
    req_parse(&d, root, sv, &r);

    const char *bad = NULL;
    if (r.top_lp > MAX_TOPLP) bad = "top_logprobs must be 20 or less";
    if (r.full_logits && (chat_mode || r.stream))
        bad = "full_logits is a non-streaming /v1/completions field";
    if (bad) { pn_json_free(&d); send_error(fd, "400 Bad Request", bad); return; }

    /* An OpenAI client resends the whole transcript every time, so every
     * request is a fresh prefill; history is not kept in the KV cache. */
    pn_chat *ch = NULL;
    const char *text;
    if (chat_mode) {
        ch = pn_chat_new(m->chat_id);
        pn_chat_set_thinking(ch, r.thinking);
        pn_chat_set_effort(ch, r.effort);
        pn_json_node *msgs = pn_json_get(&d, root, "messages");
        if (msgs && msgs->kind == PNJ_ARR)
            for (int i = msgs->first; i >= 0; i = d.nodes[i].next)
                pn_chat_add(ch, pn_json_str(&d, &d.nodes[i], "role", "user"),
                                pn_json_str(&d, &d.nodes[i], "content", ""));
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
        send_error(fd, "400 Bad Request", bad);
        free(toks);
        if (ch) pn_chat_free(ch);
        pn_json_free(&d);
        return;
    }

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
        send_error(fd, "400 Bad Request",
                   r.steer && !steer ? "steer: cannot load that .pnv"
                                     : "lora: cannot load that .pna");
        free(toks);
        if (ch) pn_chat_free(ch);
        pn_json_free(&d);
        return;
    }

    pn_ctx_reset(c);
    pn_sampler *s = pn_sampler_new(&r.sc, m->vocab);
    pn_gen *g = pn_gen_new(c, s, r.max_tok, r.want_lp);
    /* Watching the reasoning block is what splits reasoning_content from
     * content, and what a think_budget needs; /v1/completions has no template
     * and so no block. */
    pn_think_spec th;
    if (chat_mode && pn_chat_think_spec(m->chat_id, r.thinking, &th))
        pn_gen_set_think(g, &th, r.think_budget);
    lpacc la = {0};                  /* completions: the parallel-array shape */
    sbuf content = {0};              /* chat: logprobs.content[] */
    if (!chat_mode && r.echo && r.want_lp)
        pn_gen_prefilled(g, prefill_echo(sv, toks, n, r.top_lp, &la), n);
    else
        pn_gen_prompt(g, toks, n);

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
        if (!got) {
            /* stop strings are the caller's, so a step only ever finishes on
             * the model's own token, the cap, or the context */
            finish = g->finish == PN_FINISH_STOP ? "stop" : "length";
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
                sb_write(kind == PN_TOK_THINK ? &racc : &acc, piece, (size_t)len);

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
        }
        if (finish) break;
    }
    int produced = g->n_tokens;

    sbuf out = {0};
    if (r.stream) {
        sb_printf(&out,
            "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":\"%s\",\"choices\":"
            "[{\"index\":0,%s,\"logprobs\":null,\"finish_reason\":\"%s\"}],\"usage\":"
            "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}\n\ndata: [DONE]\n\n",
            id, sobj, created, m->hdr.name, chat_mode ? "\"delta\":{}" : "\"text\":\"\"",
            finish, n, produced, n + produced);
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
                        "\"completion_tokens\":%d,\"total_tokens\":%d}",
                  finish, n, produced, n + produced);
        if (full) {
            sb_puts(&out, ",\"full_logits\":[");
            for (uint32_t i = 0; i < m->vocab; i++) { if (i) sb_puts(&out, ","); sb_num(&out, full[i]); }
            sb_puts(&out, "]");
        }
        sb_puts(&out, "}");
        send_body(fd, "200 OK", out.p, out.n);
    }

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

/* ---------------------------------------------------------------- main -- */

/* Reads one request into a growable buffer and dispatches it. */
static void serve_one(server *sv, int fd) {
    size_t cap = 1 << 16, len = 0;
    char *rq = pn_alloc(cap), *body = NULL;
    long content_len = -1;
    ssize_t k;
    while ((k = read(fd, rq + len, cap - len - 1)) > 0) {
        len += (size_t)k;
        rq[len] = 0;
        if (!body) {
            char *e = strstr(rq, "\r\n\r\n");
            if (e) {
                body = e + 4;
                char *cl = strcasestr(rq, "Content-Length:");
                if (cl) content_len = strtol(cl + 15, NULL, 10);
            }
        }
        /* a GET (or any request without Content-Length) has no body: stop at
         * the header terminator rather than blocking on a read the client
         * will never satisfy */
        if (body && (content_len < 0 || (long)(len - (size_t)(body - rq)) >= content_len)) break;
        if (len + 1 >= cap) {
            size_t off = body ? (size_t)(body - rq) : 0;
            if (!(rq = realloc(rq, cap *= 2))) pn_die("serve: out of memory");
            if (body) body = rq + off;
        }
    }

    if (!body) { free(rq); return; }
    if (!strncmp(rq, "OPTIONS", 7)) {
        send_str(fd, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: *\r\n"
                     "Content-Length: 0\r\nConnection: close\r\n\r\n");
    } else if (strstr(rq, "/v1/models")) {
        char b[512];
        snprintf(b, sizeof b, "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                              "\"created\":%ld,\"owned_by\":\"local\"}]}",
                 sv->m->hdr.name, (long)time(NULL));
        send_json(fd, "200 OK", b);
    } else if (strstr(rq, "/v1/chat/completions")) {
        handle_completion(sv, fd, body, 1);
    } else if (strstr(rq, "/v1/completions")) {
        handle_completion(sv, fd, body, 0);
    } else if (strstr(rq, "/health")) {
        send_json(fd, "200 OK", "{\"status\":\"ok\"}");
    } else {
        send_error(fd, "404 Not Found", "unknown endpoint");
    }
    free(rq);
}

int pn_serve_main(int argc, char **argv) {
    const char *model_path = NULL, *host = "127.0.0.1";
    int port = 8000, ctx = 4096, n_predict = -1, warm = 1;

    for (int i = 1; i < argc; i++) {    /* argv[0] is the subcommand */
        const char *a = argv[i];
        #define NEXT() (i + 1 < argc ? argv[++i] : "")
        if      (!strcmp(a, "-p") || !strcmp(a, "--port")) port = atoi(NEXT());
        else if (!strcmp(a, "--host")) host = NEXT();
        else if (!strcmp(a, "-c")) ctx = atoi(NEXT());
        else if (!strcmp(a, "-n")) n_predict = atoi(NEXT());
        else if (!strcmp(a, "-t")) pn_set_nthreads(atoi(NEXT()));
        else if (!strcmp(a, "--no-warm")) warm = 0;
        else if (a[0] != '-' && !model_path) model_path = a;
        #undef NEXT
    }
    if (!model_path) model_path = pn_find_model();
    if (!model_path) {
        fprintf(stderr, "usage: pinfer serve <model.pnf> [-p port] [-c ctx] [-t threads]"
                        " [-n max] [--no-warm]\n"
                        "\n-n is the default cap on a request without max_tokens; the default\n"
                        "is -1, meaning whatever is left of the context.\n");
        return 1;
    }

    signal(SIGPIPE, SIG_IGN);
    pn_pool_start(pn_nthreads());

    pn_model m;
    pn_model_load(&m, model_path);
    /* a server should never make its first request pay for the disk read */
    double mbs = warm ? pn_model_prefault(&m) : 0.0;
    pn_ctx *c = pn_ctx_new(&m, (uint32_t)ctx);
    server sv = { &m, c, n_predict };

    int ls = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    sa.sin_addr.s_addr = inet_addr(host);
    if (bind(ls, (struct sockaddr *)&sa, sizeof sa) < 0) pn_die("bind: %s", strerror(errno));
    if (listen(ls, 16) < 0) pn_die("listen: %s", strerror(errno));

    char w[32] = "cold";
    if (warm) snprintf(w, sizeof w, "warm at %.0f MB/s", mbs);
    fprintf(stderr, "pinfer: %s on http://%s:%d — %s, %d threads, ctx %u, %s\n",
            m.hdr.name, host, port, pn_backend_name, pn_nthreads(), c->max_ctx, w);

    for (;;) {
        int fd = accept(ls, NULL, NULL);
        if (fd < 0) continue;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        serve_one(&sv, fd);
        close(fd);
    }
}
