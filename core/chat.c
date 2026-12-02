/* Chat templates, one small C function each, selected by an id in the file.
 *
 * No Jinja. A template is thirty lines of string appends and the risk is not
 * complexity, it is being subtly wrong in a way nothing prints: a missing
 * newline or a dropped block costs answer quality and looks like a bad model.
 * So `--dump-prompt` exists, and `pinfer-tools template-check` renders the
 * same conversation through HuggingFace's Jinja and diffs the token ids.
 *
 * Each template also knows the string that opens a user turn, which is what
 * lets a chat loop keep its KV cache and prefill only the new text.
 */
#include "pinfer.h"
#include "tokdata.h"
#include "chat_tools.h"

#include <ctype.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define IM_START "<|im_start|>"
#define IM_END   "<|im_end|>"
/* Spark writes its scaffolding with fullwidth vertical bars, which are three
 * bytes each; spelled out here so the literal is greppable. */
#define SPARK_SOS "<\xef\xbd\x9c" "start\xe2\x96\x81of\xe2\x96\x81sentence" "\xef\xbd\x9c" ">"
#define SPARK_EOS "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence" "\xef\xbd\x9c" ">"

/* A call an assistant turn made: the tool's name and its arguments as the
 * JSON text the client sent back, which Granite replays verbatim and Qwen3.5
 * parses to replay member by member, and the id the client routes its result
 * by. */
typedef struct { char *name, *args, *id; } call;

/* A tool result also says which call it answers - by the call's id, or by
 * the tool's name - which Gemma 4 writes back beside it. */
typedef struct {
    char *role, *content;
    call *calls;
    int   n_calls;
    char *call_id, *tool_name;
} msg;

struct pn_chat {
    uint32_t id;
    msg   *msgs;
    int    n, cap;
    char  *buf;
    size_t buf_len, buf_cap;
    int    thinking;
    char  *effort;             /* reasoning_effort: granite42, k2 and spark26 read it */
    char  *tools;              /* the request's tools, a JSON array, or NULL */
};

pn_chat *pn_chat_new(uint32_t chat_id) {
    pn_chat *c = pn_alloc(sizeof *c);
    c->id = chat_id;
    return c;
}

void pn_chat_free(pn_chat *c) {
    if (!c) return;
    pn_chat_reset(c);
    free(c->msgs); free(c->buf); free(c->effort); free(c->tools); free(c);
}

void pn_chat_reset(pn_chat *c) {
    for (int i = 0; i < c->n; i++) {
        msg *m = &c->msgs[i];
        for (int k = 0; k < m->n_calls; k++) {
            free(m->calls[k].name); free(m->calls[k].args); free(m->calls[k].id);
        }
        free(m->calls); free(m->role); free(m->content); free(m->call_id); free(m->tool_name);
    }
    c->n = 0;
}

void pn_chat_add(pn_chat *c, const char *role, const char *content) {
    if (c->n == c->cap) {
        c->cap = c->cap ? c->cap * 2 : 8;
        c->msgs = realloc(c->msgs, (size_t)c->cap * sizeof(msg));
    }
    msg *m = &c->msgs[c->n++];
    memset(m, 0, sizeof *m);
    m->role = strdup(role);
    m->content = strdup(content);
}

void pn_chat_add_call(pn_chat *c, const char *name, const char *arguments, const char *id) {
    if (!c->n) return;
    msg *m = &c->msgs[c->n - 1];
    m->calls = realloc(m->calls, (size_t)(m->n_calls + 1) * sizeof *m->calls);
    m->calls[m->n_calls].name = strdup(name);
    m->calls[m->n_calls].args = strdup(arguments && *arguments ? arguments : "{}");
    m->calls[m->n_calls].id = id ? strdup(id) : NULL;
    m->n_calls++;
}

void pn_chat_set_result_of(pn_chat *c, const char *call_id, const char *name) {
    if (!c->n) return;
    msg *m = &c->msgs[c->n - 1];
    free(m->call_id); free(m->tool_name);
    m->call_id = call_id ? strdup(call_id) : NULL;
    m->tool_name = name ? strdup(name) : NULL;
}

void pn_chat_add_tool_fields(pn_chat *c, pn_json_doc *d, pn_json_node *m) {
    /* a call's arguments as OpenAI sends them, a JSON string, or as
     * transformers takes them (and some clients send them), an object */
    pn_json_node *tc = pn_json_get(d, m, "tool_calls");
    for (int k = tc && tc->kind == PNJ_ARR ? tc->first : -1; k >= 0; k = d->nodes[k].next) {
        pn_json_node *f = pn_json_get(d, &d->nodes[k], "function");
        pn_json_node *a = pn_json_get(d, f, "arguments");
        pn_str args = {0};
        if (a && a->kind == PNJ_STR) pn_str_puts(&args, a->v.str);
        else if (a) pn_dumps(&args, d, a);
        pn_chat_add_call(c, pn_json_str(d, f, "name", ""), args.p ? args.p : "{}",
                         pn_json_str(d, &d->nodes[k], "id", NULL));
        pn_str_free(&args);
    }
    if (pn_json_get(d, m, "tool_call_id") || pn_json_get(d, m, "name"))
        pn_chat_set_result_of(c, pn_json_str(d, m, "tool_call_id", NULL),
                              pn_json_str(d, m, "name", NULL));
}

/* Parse a copy of JSON text the chat keeps, for a template that iterates over
 * it; 0 when it does not parse. */
static int parse_copy(pn_json_doc *d, const char *text) {
    if (pn_json_parse(d, strdup(text), 1) < 0 || !pn_json_root(d)) { pn_json_free(d); return 0; }
    return 1;
}

/* Kept only when it is a non-empty array: every template here tests `if
 * tools`, and an empty list is false to Jinja. */
void pn_chat_set_tools(pn_chat *c, const char *tools) {
    free(c->tools);
    c->tools = NULL;
    pn_json_doc d;
    if (!tools || !parse_copy(&d, tools)) return;
    if (pn_json_root(&d)->kind == PNJ_ARR && pn_json_root(&d)->count > 0) c->tools = strdup(tools);
    pn_json_free(&d);
}

/* What an image part of a message renders as. Qwen3.5's Jinja and MiMo's
 * both write this one string where the part was, between the text parts and
 * with nothing to separate them; the processor then widens the pad to one
 * per image row, which here is pn_image_expand's. Gemma 4's Jinja writes
 * <|image|> alone and its processor puts the markers around the run it
 * widens it to (Gemma4Processor.replace_image_token), which comes to the
 * same prompt from this one string; LFM2.5-VL's writes <image>, which
 * Lfm2VlProcessor widens the same way between <|image_start|> and
 * <|image_end|> (a tiled picture's markers are inside the run, the
 * encoder's: arch/lfm2_vision.c). Every LFM2 template walks a message's
 * parts the same way, so a text-only LFM2 file renders an image part too,
 * and is then refused with the reason (pn_image_embed). LFM3's Jinja, which
 * LFM3-VL-2B and LFM3-1.7B share byte for byte, writes Qwen3.5's string
 * with <|image|> for the pad, in a message of any role. North's Jinja
 * writes Qwen3.5's string in Cohere's capitals, and only in a user turn: a
 * system or assistant message keeps its text parts alone. No other family
 * here has images. */
#define QWEN_IMAGE "<|vision_start|><|image_pad|><|vision_end|>"
#define GEMMA_IMAGE "<|image><|image|><image|>"
#define LFM2_IMAGE "<|image_start|><image><|image_end|>"
#define LFM3_IMAGE "<|vision_start|><|image|><|vision_end|>"
#define COHERE_IMAGE "<|VISION_START|><|IMAGE_PAD|><|VISION_END|>"

/* Gemma 4's template and NVIDIA's revision of it for Nemotron 3.5 Bolt, which
 * differ only in where a model turn's text goes beside its tool calls
 * (render_gemma4) */
static int is_gemma4(uint32_t id) {
    return id == PN_CHAT_GEMMA4 || id == PN_CHAT_GEMMA4_BOLT;
}

const char *pn_chat_image_marker(uint32_t chat_id) {
    if (chat_id == PN_CHAT_QWEN35 || chat_id == PN_CHAT_MIMO) return QWEN_IMAGE;
    if (is_gemma4(chat_id)) return GEMMA_IMAGE;
    if (chat_id == PN_CHAT_LFM2 || chat_id == PN_CHAT_LFM2_THINK || chat_id == PN_CHAT_LFM2_REASON)
        return LFM2_IMAGE;
    if (chat_id == PN_CHAT_LFM3) return LFM3_IMAGE;
    if (chat_id == PN_CHAT_COHERE) return COHERE_IMAGE;
    return NULL;
}

/* A user message of pictures and no text gets image_prompt as its text, when
 * the file carries one (image.prompt): an OCR model's card prompt, which is
 * the question a bare page is asking. An empty text part is no text, so a
 * client sending an OCR task whose prompt is empty, the picture alone, sends
 * just that: a file with such a task carries no image.prompt (core/model.c). */
char *pn_chat_content(uint32_t chat_id, const char *role, pn_json_doc *d,
                      pn_json_node *content, const char **urls, int max_urls,
                      int *n_urls, const char *image_prompt, char *why, size_t why_n) {
    const char *mark = pn_chat_image_marker(chat_id);
    pn_str s = {0};
    *n_urls = 0;
    why[0] = 0;
    if (!content || content->kind != PNJ_ARR) {
        pn_str_puts(&s, content && content->kind == PNJ_STR ? content->v.str : "");
        return s.p ? s.p : strdup("");
    }
    /* LFM3's Jinja joins a tool result's parts by a newline, every part
     * after the first, an image's or an empty text's too
     * (render_tool_response); its other turns' parts it concatenates */
    int lfm3_tool = chat_id == PN_CHAT_LFM3 && !strcmp(role, "tool");
    int texts = 0;
    for (int j = content->first; j >= 0; j = d->nodes[j].next) {
        pn_json_node *part = &d->nodes[j];
        const char *type = pn_json_str(d, part, "type", "");
        pn_json_node *iu = pn_json_get(d, part, "image_url");
        if (lfm3_tool && j != content->first) pn_str_puts(&s, "\n");
        if (!strcmp(type, "image_url") || iu) {
            /* {"url": "..."} as OpenAI sends it, or the bare string some
             * clients write. Counted before any refusal below, so that the
             * server can tell a text-only file's client so (core/serve.c). */
            const char *url = iu && iu->kind == PNJ_STR ? iu->v.str : pn_json_str(d, iu, "url", "");
            if (*n_urls < max_urls) urls[*n_urls] = url;
            (*n_urls)++;
            if (!mark) { snprintf(why, why_n, "this model's template has no images"); break; }
            /* Qwen3.5's Jinja: raise_exception('System message cannot
             * contain images.'); MiMo's renders it like any other part */
            /* Gemma 4's renders only the text of a system message's parts,
             * so an image there would be dropped without a word; North's
             * walks a system or an assistant message for its text alone,
             * so an image in either would be */
            if ((chat_id == PN_CHAT_QWEN35 || is_gemma4(chat_id) || chat_id == PN_CHAT_COHERE)
                && !strcmp(role, "system")) {
                snprintf(why, why_n, "a system message cannot carry an image in this template");
                break;
            }
            if (chat_id == PN_CHAT_COHERE && strcmp(role, "user")) {
                snprintf(why, why_n, "only a user message can carry an image in this template");
                break;
            }
            pn_str_puts(&s, mark);
            continue;
        }
        /* Anything but text or a picture - input_audio, video_url, file - is
         * refused by name. Dropping it answered a question the client did
         * not ask: Gemma 4 and Nemotron, sent a spoken question, said that
         * no audio was provided, with a 200. A part with no type is read as
         * text, which is what a client that leaves the type off means. */
        if (*type && strcmp(type, "text")) {
            snprintf(why, why_n, "content part type %.40s is not supported", type);
            break;
        }
        const char *t = pn_json_str(d, part, "text", "");
        if (!*t) continue;
        texts++;
        /* A template that walks the parts concatenates them; for the rest,
         * whose Jinja takes a string, the text parts are joined by a newline */
        if (!mark && s.n) pn_str_puts(&s, "\n");
        if (is_gemma4(chat_id)) {
            /* Gemma 4's walk trims each text part ({{ item['text'] | trim }});
             * a system message's it also follows with a space */
            size_t n = strlen(t);
            while (n && isspace((unsigned char)t[n - 1])) n--;
            while (n && isspace((unsigned char)*t)) { t++; n--; }
            pn_str_put(&s, t, n);
            if (!strcmp(role, "system")) pn_str_puts(&s, " ");
            continue;
        }
        pn_str_puts(&s, t);
    }
    if (why[0]) { pn_str_free(&s); return NULL; }
    if (*n_urls && !texts && image_prompt && !strcmp(role, "user")) pn_str_puts(&s, image_prompt);
    return s.p ? s.p : strdup("");
}

/* The families whose tool section is rendered here; any other renders as if
 * no tools were given, and the server turns the request away rather than
 * send a model a prompt without the tools it was asked to use. */
int pn_chat_tools(uint32_t chat_id) {
    switch (chat_id) {
    case PN_CHAT_QWEN35: case PN_CHAT_GRANITE: case PN_CHAT_GRANITE42: case PN_CHAT_MIMO:
    case PN_CHAT_LFM2: case PN_CHAT_LFM2_THINK: case PN_CHAT_LFM2_REASON:
    case PN_CHAT_GEMMA4: case PN_CHAT_GEMMA4_BOLT: case PN_CHAT_CHATML_THINK: case PN_CHAT_CHATML_THINK_ALL: case PN_CHAT_SPARK:
    case PN_CHAT_SPARK26: case PN_CHAT_SMOLLM3: case PN_CHAT_K2: case PN_CHAT_K2_NOBOS:
    case PN_CHAT_LFM3: case PN_CHAT_AION: case PN_CHAT_LING3:
        return 1;
    default:
        return 0;
    }
}

void pn_chat_set_thinking(pn_chat *c, int on) { c->thinking = on; }
int  pn_chat_thinking(const pn_chat *c) { return c->thinking; }

void pn_chat_set_effort(pn_chat *c, const char *effort) {
    free(c->effort);
    c->effort = effort ? strdup(effort) : NULL;
}

/* Granite 4.2's Jinja reads it this way, and only "low" renders anything:
 * its low_effort is exactly reasoning_effort == "low". Spark-X2.6 writes
 * "low" for this and "high" for every other value. */
static int low_effort(const pn_chat *c) {
    return c->effort && !strcmp(c->effort, "low");
}

static void app_n(pn_chat *c, const char *s, size_t n) {
    while (c->buf_len + n + 1 > c->buf_cap) {
        c->buf_cap = c->buf_cap ? c->buf_cap * 2 : 4096;
        c->buf = realloc(c->buf, c->buf_cap);
    }
    memcpy(c->buf + c->buf_len, s, n);
    c->buf_len += n;
    c->buf[c->buf_len] = 0;
}

static void app(pn_chat *c, const char *s) { app_n(c, s, strlen(s)); }

/* one "<|im_start|>{role}\n{content}<|im_end|>\n" turn */
static void app_turn_n(pn_chat *c, const char *role, const char *content, size_t n) {
    app(c, IM_START); app(c, role); app(c, "\n");
    app_n(c, content, n);
    app(c, IM_END); app(c, "\n");
}

static void app_turn(pn_chat *c, const char *role, const char *content) {
    app_turn_n(c, role, content, strlen(content));
}

/* Each of the request's tools as tojson writes it, `sep` in front of each but
 * the first, which gets `sep0`. */
static void app_tools_json2(pn_chat *c, const char *sep0, const char *sep) {
    pn_json_doc d;
    if (!c->tools || !parse_copy(&d, c->tools)) return;
    pn_json_node *t = pn_json_root(&d);
    pn_str s = {0};
    for (int i = t->first; i >= 0; i = d.nodes[i].next) {
        pn_str_puts(&s, i == t->first ? sep0 : sep);
        pn_dumps(&s, &d, &d.nodes[i]);
    }
    if (s.n) app_n(c, s.p, s.n);
    pn_str_free(&s);
    pn_json_free(&d);
}

static void app_tools_json(pn_chat *c, const char *sep) { app_tools_json2(c, sep, sep); }

/* Whether message i is the last one, or the next one is not a tool result:
 * where a run of results, merged into one turn, ends. */
static int tool_run_ends(const pn_chat *c, int i) {
    return i == c->n - 1 || strcmp(c->msgs[i + 1].role, "tool");
}

static const char *lead_system(pn_chat *c) {
    return (c->n > 0 && !strcmp(c->msgs[0].role, "system")) ? c->msgs[0].content : NULL;
}

/* --------------------------------------------------- chatml + thinking -- */
/*
 * ChatML with a reasoning block, as MiniCPM5 writes it. Three details are easy
 * to get wrong and all three change the output:
 *
 *   - <s> comes from the template itself, because HuggingFace tokenizes a
 *     rendered template with add_special_tokens=False. Adding it twice is a
 *     different prompt.
 *   - With thinking off the *generation prompt* still opens an empty, closed
 *     think block rather than omitting it. The model was trained that way and
 *     dropping the block costs answer quality.
 *   - An assistant turn already in the transcript gets no think block at all,
 *     and the reasoning it was generated with is thrown away: only the answer
 *     after </think> is replayed. Reasoning survives only in a turn that comes
 *     after the last user turn, which is a reply being continued rather than
 *     one being recalled.
 *
 * MiniCPM5-2B ships the same template with that last rule removed, and it is
 * the only difference: *every* assistant turn in the transcript opens a
 * think block, the reasoning it was generated with replayed inside it, and a
 * turn that had none renders the empty "<think>\n\n</think>\n\n". The
 * converter reads which of the two a checkpoint carries and records
 * chatml+think or chatml+think-all; the ids differ on any conversation with
 * an assistant turn in it, which is every conversation but the first.
 *
 * Tools go into the system turn after the conversation's own system text and
 * a blank line (or where that text says <tool_def_sep>): the list, one
 * tojson'd tool a line, and the template's usage guidelines. A call is
 * <function name="N"><param name="K">V</param></function>, a newline ahead
 * of each but a first one that opens the turn, a value written as Python's
 * str() would - True, ['a', 'b'] - and a string holding <, & or a newline
 * wrapped in CDATA. Results go back as <tool_response> blocks in a user turn,
 * a run of them merged, and a user turn that is only a <tool_response> is not
 * the last question when the 1B decides which reasoning to keep.
 */
#define MINICPM_TOOLS_HEAD \
    "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>"
#define MINICPM_TOOLS_TAIL \
    "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no " \
    "function calls are needed, just answer normally and do not include any <function ... " \
    "</function>.\n- When calling a function, return an XML object within <function ... " \
    "</function> using:\n<function name=\"function-name\"><param name=\"param-name\">" \
    "param-value</param></function>\n- param-value may be multi-line. If it contains <, & " \
    "or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[" \
    "...multi-line value...]]></param>"

/* the Jinja's own test, untrimmed: content.startswith/endswith */
static int minicpm_result_only(const char *m) {
    size_t n = strlen(m);
    return n >= 31 && !strncmp(m, "<tool_response>", 15) && !strcmp(m + n - 16, "</tool_response>");
}

static void app_calls_minicpm(pn_chat *c, const msg *m, const char *body) {
    for (int k = 0; k < m->n_calls; k++) {
        if (k || *body) app(c, "\n");
        app(c, "<function name=\"");
        app(c, m->calls[k].name);
        app(c, "\">");
        pn_json_doc d;
        if (parse_copy(&d, m->calls[k].args)) {
            pn_json_node *a = pn_json_root(&d);
            pn_str s = {0};
            for (int i = a->kind == PNJ_OBJ ? a->first : -1; i >= 0; i = d.nodes[i].next) {
                pn_json_node *v = &d.nodes[i];
                pn_str_puts(&s, "<param name=\"");
                pn_str_puts(&s, v->key ? v->key : "");
                pn_str_puts(&s, "\">");
                if (v->kind == PNJ_STR && strpbrk(v->v.str, "<&\n")) {
                    pn_str_puts(&s, "<![CDATA[");
                    pn_str_puts(&s, v->v.str);
                    pn_str_puts(&s, "]]>");
                } else if (v->kind == PNJ_OBJ || v->kind == PNJ_ARR) {
                    pn_pyrepr(&s, &d, v);
                } else {
                    pn_pystr(&s, &d, v);
                }
                pn_str_puts(&s, "</param>");
            }
            if (s.n) app_n(c, s.p, s.n);
            pn_str_free(&s);
            pn_json_free(&d);
        }
        app(c, "</function>");
    }
}

/* Split an assistant turn at its reasoning block. Returns the answer, and
 * points *think at the reasoning, which lies between the last <think> and the
 * first </think> with the newlines at either end dropped. The answer starts
 * after the *last* </think>, which is where the Jinja cuts it. */
static const char *split_think(const char *m, const char **think, size_t *think_len) {
    *think = NULL; *think_len = 0;
    const char *first = strstr(m, "</think>");
    if (!first) return m;
    const char *last = first, *p;
    while ((p = strstr(last + 1, "</think>")) != NULL) last = p;

    const char *b = m, *e = first;
    while ((p = strstr(b, "<think>")) != NULL && p < first) b = p + 7;
    while (e > b && e[-1] == '\n') e--;
    while (b < e && *b == '\n') b++;
    *think = b; *think_len = (size_t)(e - b);

    const char *body = last + 8;                 /* strlen("</think>") */
    while (*body == '\n') body++;
    return body;
}

static void render_chatml_think_x(pn_chat *c, int gen, int keep_all) {
    app(c, "<s>");
    const char *sys = lead_system(c);
    if (c->tools) {
        pn_json_doc d;
        pn_str defs = {0};
        pn_str_puts(&defs, MINICPM_TOOLS_HEAD);
        if (parse_copy(&d, c->tools)) {
            for (int i = pn_json_root(&d)->first; i >= 0; i = d.nodes[i].next) {
                pn_str_puts(&defs, "\n");
                pn_dumps(&defs, &d, &d.nodes[i]);
            }
            pn_json_free(&d);
        }
        pn_str_puts(&defs, MINICPM_TOOLS_TAIL);
        app(c, IM_START "system\n");
        const char *at = sys ? strstr(sys, "<tool_def_sep>") : NULL;
        if (at) {
            /* every <tool_def_sep> becomes the definitions */
            for (const char *p = sys; ; ) {
                at = strstr(p, "<tool_def_sep>");
                if (!at) { app(c, p); break; }
                app_n(c, p, (size_t)(at - p));
                app_n(c, defs.p, defs.n);
                p = at + 14;
            }
        } else if (sys) {
            app(c, sys); app(c, "\n\n"); app_n(c, defs.p, defs.n);
        } else {
            app_n(c, defs.p, defs.n);
        }
        app(c, IM_END "\n");
        pn_str_free(&defs);
    } else if (sys) {
        app_turn(c, "system", sys);
    }
    /* the last user turn: assistant turns before it are history, anything
     * after it is a reply in progress */
    int last_q = c->n - 1;
    for (int i = c->n - 1; i >= 0; i--)
        if (!strcmp(c->msgs[i].role, "user") && !minicpm_result_only(c->msgs[i].content)) {
            last_q = i;
            break;
        }
    for (int i = 0; i < c->n; i++) {
        const char *r = c->msgs[i].role, *m = c->msgs[i].content;
        if (!strcmp(r, "system") && i == 0) continue;
        if (!strcmp(r, "tool")) {
            /* results go back inside a user turn, a run of them merged */
            if (i == 0 || strcmp(c->msgs[i - 1].role, "tool")) app(c, IM_START "user");
            app(c, "\n<tool_response>\n");
            app(c, m);
            app(c, "\n</tool_response>");
            if (tool_run_ends(c, i)) app(c, IM_END "\n");
            continue;
        }
        if (!strcmp(r, "assistant")) {
            const char *think; size_t think_len;
            const char *body = split_think(m, &think, &think_len);
            app(c, IM_START "assistant\n");
            if (keep_all && !think_len && !strstr(m, "</think>") && strstr(m, "<think>")) {
                /* an opened, never closed block: the Jinja passes it verbatim */
                app(c, m);
            } else if (keep_all || (i > last_q && think_len)) {
                if (keep_all || think_len) {
                    app(c, "<think>\n");
                    app_n(c, think, think_len);
                    app(c, "\n</think>\n\n");
                }
                app(c, body);
            } else {
                app(c, body);
            }
            app_calls_minicpm(c, &c->msgs[i], body);
            app(c, IM_END); app(c, "\n");
        } else {
            app_turn(c, r, m);
        }
    }
    if (gen) {
        app(c, IM_START "assistant\n");
        app(c, c->thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
    }
}

static void render_chatml_think(pn_chat *c, int gen)     { render_chatml_think_x(c, gen, 0); }
static void render_chatml_think_all(pn_chat *c, int gen) { render_chatml_think_x(c, gen, 1); }

/* ---------------------------------------------------------------- spark -- */
/* Spark-X2.5: no ChatML at all, a default system prompt that is part of the
 * template rather than of the application, and a </think> that closes an
 * empty reasoning block when thinking is off.
 *
 * Tools follow the default prompt with no newline between ("assistant.##
 * Tools"), each tool's `function` tojson'd on a line of its own; the
 * conversation's system text, when it has any, comes after them. A call is
 * GLM's shape, <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>
 * </tool_call>, every tag an added token and calls back to back, a value that
 * is not a string tojson'd. Results go in a <|Tool|> turn, one
 * <tool_response> each, a run of them merged.
 *
 * Spark-X2.6 (`x26`) is the same template with three changes. With thinking
 * on, the default prompt gains two lines naming a thinking_effort, "high" or
 * "low". "\n\n" now separates that prompt from "## Tools". And each tool is
 * tojson'd with separators (',', ':'), so with no space after either; a
 * call's values keep the spaced form. The card names three levels, none, low
 * and high, and the Jinja raises on anything but the last two. Here "none"
 * is thinking off, the Jinja's only way to write no effort line; "low" is
 * low; and every other value, OpenAI's "medium" and an unset effort among
 * them, is high, the Jinja's default. */
static void render_spark(pn_chat *c, int gen, int x26) {
    app(c, SPARK_SOS "<|System|>\nyou are a helpful assistant.");
    if (x26 && c->thinking) {
        app(c, "\n`thinking_effort` guides on how much to think in your thinking channel "
               "(not including the response channel), supported values include `low` and "
               "`high`.\nNow the system is invoked with `thinking_effort=");
        app(c, low_effort(c) ? "low`." : "high`.");
    }
    if (c->tools) {
        pn_json_doc d;
        if (x26) app(c, "\n\n");
        app(c, "## Tools\nYou have access to the following functions:\n<tools>");
        if (parse_copy(&d, c->tools)) {
            pn_str s = {0};
            for (int i = pn_json_root(&d)->first; i >= 0; i = d.nodes[i].next) {
                pn_json_node *fn = pn_json_get(&d, &d.nodes[i], "function");
                pn_str_puts(&s, "\n");
                if (fn && x26) pn_dumps_compact(&s, &d, fn);
                else if (fn) pn_dumps(&s, &d, fn);
                else pn_str_puts(&s, "null");
            }
            app_n(c, s.p, s.n);
            pn_str_free(&s);
            pn_json_free(&d);
        }
        app(c, "\n</tools>");
    }
    const char *sys = lead_system(c);
    if (sys && *sys) { app(c, "\n\n"); app(c, sys); }
    app(c, SPARK_EOS);
    for (int i = 0; i < c->n; i++) {
        const msg *mm = &c->msgs[i];
        const char *r = mm->role, *m = mm->content;
        if (!strcmp(r, "system")) {
            if (i == 0) continue;            /* consumed by the block above */
            app(c, SPARK_SOS "<|System|>\n"); app(c, m); app(c, SPARK_EOS);
        } else if (!strcmp(r, "assistant")) {
            app(c, SPARK_SOS "<|Bot|></think>"); app(c, m);
            for (int k = 0; k < mm->n_calls; k++) {
                app(c, "<tool_call>");
                app(c, mm->calls[k].name);
                pn_json_doc d;
                if (parse_copy(&d, mm->calls[k].args)) {
                    pn_json_node *a = pn_json_root(&d);
                    pn_str s = {0};
                    for (int j = a->kind == PNJ_OBJ ? a->first : -1; j >= 0; j = d.nodes[j].next) {
                        pn_str_puts(&s, "<arg_key>");
                        pn_str_puts(&s, d.nodes[j].key ? d.nodes[j].key : "");
                        pn_str_puts(&s, "</arg_key><arg_value>");
                        if (d.nodes[j].kind == PNJ_STR) pn_str_puts(&s, d.nodes[j].v.str);
                        else pn_dumps(&s, &d, &d.nodes[j]);
                        pn_str_puts(&s, "</arg_value>");
                    }
                    if (s.n) app_n(c, s.p, s.n);
                    pn_str_free(&s);
                    pn_json_free(&d);
                }
                app(c, "</tool_call>");
            }
            app(c, SPARK_EOS);
        } else if (!strcmp(r, "tool")) {
            if (i == 0 || strcmp(c->msgs[i - 1].role, "tool")) app(c, SPARK_SOS "<|Tool|>");
            app(c, "<tool_response>"); app(c, m); app(c, "</tool_response>");
            if (tool_run_ends(c, i)) app(c, SPARK_EOS);
        } else {
            app(c, SPARK_SOS "<|User|>"); app(c, m); app(c, SPARK_EOS);
        }
    }
    if (gen) {
        app(c, SPARK_SOS "<|Bot|>");
        app(c, c->thinking ? "<think>" : "</think>");
    }
}

/* --------------------------------------------------------- plain chatml -- */
/* No bos: the tokenizer adds one if the model wants one. SmolLM2 carries a
 * default system prompt in its template and inserts it when the conversation
 * does not open with a system turn, so a bare question is not the prompt the
 * model was tuned on unless it is reproduced here. */
static void render_chatml(pn_chat *c, int gen) {
    if (!lead_system(c))
        app_turn(c, "system",
                 "You are a helpful AI assistant named SmolLM, trained by Hugging Face");
    for (int i = 0; i < c->n; i++)
        app_turn(c, c->msgs[i].role, c->msgs[i].content);
    if (gen) app(c, IM_START "assistant\n");
}

/* ----------------------------------------------------------------- lfm2 -- */
/* LFM2 is ChatML behind a <|startoftext|>, with two twists: a system turn is
 * emitted only when there is one, and it is lifted out of the message list
 * rather than rendered in place; and only the newest assistant turn keeps the
 * reasoning it was generated with - an older one is replayed as its answer
 * alone.
 *
 * Tools go at the end of the system turn as "List of tools: [...]", each
 * tojson'd, a newline after the conversation's own system text when it has
 * any. A call is a Python list after the turn's text,
 * <|tool_call_start|>[f(k='v', n=4), g()]<|tool_call_end|> (each argument as
 * pn_tool_args_py spells it), and a result is a turn of role "tool".
 * LFM2.5-230M's Jinja is an older revision that neither escapes a string
 * argument nor writes a list as JSON; this is the 350M's, 1.2B's and 2.6B's.
 *
 * LFM2.5-2.6B is the same template with two lines changed, and both change
 * the ids. It "always thinks before it answers" (its model card): the
 * generation prompt is "<|im_start|>assistant\n<think>" and there is no
 * switch in the Jinja that closes the block, so --think is not a mode for
 * this one and the renderer opens the block either way. And the reasoning
 * kept in the transcript is that of an assistant turn *after the last user
 * turn* (a reply being continued), not of the newest assistant turn wherever
 * it sits.
 *
 * LFM2.5-8B-A1B's Jinja (LFM2.5-24B-A2B's too, and LFM2.5-230M's byte for
 * byte) keeps the 2.6B's rule for which turns keep their reasoning, but its
 * generation prompt stops at the role line: the model writes <think> itself,
 * and always does, so --think is not a mode here either. Its arguments are
 * the older spelling, a string between single quotes as it is and a list as
 * Python's str() (pn_tool_args_py's `plain`). The 230M's files still render
 * as lfm2, which differs from that Jinja in a replayed call's arguments and
 * in which past turn keeps its reasoning, and in nothing else. */

/* What follows the last </think>, with the whitespace at both ends removed.
 * Content without a </think> is its own answer and is left alone. */
static const char *after_think(const char *m, size_t *len) {
    const char *p = m, *last = NULL;
    while ((p = strstr(p, "</think>")) != NULL) { last = p; p += 8; }
    const char *b = m, *e = m + strlen(m);
    if (last) {
        b = last + 8;
        while (b < e && isspace((unsigned char)*b)) b++;
        while (e > b && isspace((unsigned char)e[-1])) e--;
    }
    *len = (size_t)(e - b);
    return b;
}

/* An assistant turn's calls, in one Python list. */
static void app_calls_lfm2(pn_chat *c, const msg *m, int plain) {
    if (!m->n_calls) return;
    app(c, "<|tool_call_start|>[");
    for (int k = 0; k < m->n_calls; k++) {
        if (k) app(c, ", ");
        app(c, m->calls[k].name);
        app(c, "(");
        pn_json_doc d;
        if (parse_copy(&d, m->calls[k].args)) {
            if (pn_json_root(&d)->kind == PNJ_OBJ) {
                pn_str s = {0};
                pn_tool_args_py(&s, &d, pn_json_root(&d), plain);
                if (s.n) app_n(c, s.p, s.n);
                pn_str_free(&s);
            }
            pn_json_free(&d);
        }
        app(c, ")");
    }
    app(c, "]<|tool_call_end|>");
}

/* after_user: an assistant turn after the last user turn keeps its reasoning,
 * rather than the newest one alone. opens: the generation prompt opens the
 * block. plain: the older Jinja's arguments. */
static void render_lfm2_x(pn_chat *c, int gen, int after_user, int opens, int plain) {
    app(c, "<|startoftext|>");
    const char *sys = lead_system(c);
    if (c->tools) {
        app(c, IM_START "system\n");
        if (sys && *sys) { app(c, sys); app(c, "\n"); }
        app(c, "List of tools: [");
        app_tools_json2(c, "", ", ");
        app(c, "]" IM_END "\n");
    } else if (sys && *sys) {
        app_turn(c, "system", sys);
    }
    /* which assistant turns keep their reasoning: the newest one (LFM2.5
     * instruct), or those after the last user turn (LFM2.5-2.6B) */
    int keep_from = -1, last_a = -1;
    for (int i = 0; i < c->n; i++) {
        if (!strcmp(c->msgs[i].role, "assistant")) last_a = i;
        if (!strcmp(c->msgs[i].role, "user")) keep_from = i;
    }
    for (int i = 0; i < c->n; i++) {
        if (i == 0 && sys) continue;
        const char *r = c->msgs[i].role, *m = c->msgs[i].content;
        int keep = after_user ? i > keep_from : i == last_a;
        if (!strcmp(r, "assistant") && c->msgs[i].n_calls) {
            size_t n = strlen(m);
            const char *body = keep ? m : after_think(m, &n);
            app(c, IM_START "assistant\n");
            app_n(c, body, n);
            app_calls_lfm2(c, &c->msgs[i], plain);
            app(c, IM_END "\n");
        } else if (!strcmp(r, "assistant") && !keep) {
            size_t n;
            const char *body = after_think(m, &n);
            app_turn_n(c, r, body, n);
        } else {
            app_turn(c, r, m);
        }
    }
    if (gen) {
        app(c, IM_START "assistant\n");
        if (opens) app(c, "<think>");
    }
}

static void render_lfm2(pn_chat *c, int gen)        { render_lfm2_x(c, gen, 0, 0, 0); }
static void render_lfm2_think(pn_chat *c, int gen)  { render_lfm2_x(c, gen, 1, 1, 0); }
static void render_lfm2_reason(pn_chat *c, int gen) { render_lfm2_x(c, gen, 1, 0, 1); }

/* ----------------------------------------------------------------- lfm3 -- */
/*
 * LFM3: <|startoftext|> and ChatML, as LFM2 is, but its Jinja is written
 * anew and five of its details change the ids:
 *
 *   - tools go in the system turn after the conversation's own system text
 *     and a blank line, as <tools>, one JSON object a line, </tools>: the
 *     function itself, not OpenAI's wrapper around it. A tool marked
 *     defer_loading is left out, because its definition only arrives with a
 *     tool-search result, which nothing in pinfer writes.
 *   - an assistant turn after the last user turn keeps its reasoning, and one
 *     that brought none gets an empty block, <think></think>, in front of its
 *     text. A turn at or before the last user turn keeps only what follows its
 *     last </think>, trimmed, behind the same empty block.
 *   - calls follow the turn's text with nothing between them, in Qwen3.5's
 *     tagged form but with a value that is not a string written as JSON
 *     (true, null) where Qwen3.5 writes Python's str() (True, None), and a
 *     blank line between two calls.
 *   - a tool result is a turn of its own, role "tool", inside <tool_response>
 *     unless it brings its own; results in a row that answer the same call id
 *     share one wrapper, a newline apart.
 *   - the generation prompt opens the block, "<think>", with thinking on and
 *     writes it closed and empty with thinking off. The Jinja's default is
 *     on; pinfer's, as for every family here, is off until asked for.
 *
 * A message's parts are concatenated with nothing between them, as the Jinja
 * walks them, and a tool result's are a newline apart; an image part is
 * LFM3_IMAGE, in a turn of any role (pn_chat_content). <|tool_call_start|>
 * and the rest of LFM2's tool tokens are still in the vocabulary, and nothing
 * here writes them.
 */
#define LFM3_NO_THINK "<think></think>"

/* Jinja's truth of a JSON value: false, null, 0, "" and an empty container
 * are false. */
static int json_truthy(const pn_json_node *v) {
    if (!v) return 0;
    switch (v->kind) {
    case PNJ_NULL: return 0;
    case PNJ_BOOL: return v->v.bool_;
    case PNJ_NUM:  return v->v.num != 0;
    case PNJ_STR:  return v->v.str[0] != 0;
    default:       return v->count > 0;
    }
}

/* One tool as the Jinja's tool_to_json writes it: OpenAI's `function`, or the
 * tool itself when it has none, every member but defer_loading in the order
 * given, tojson'd. */
static void app_lfm3_tool(pn_str *s, pn_json_doc *d, pn_json_node *tool) {
    pn_json_node *fn = pn_json_get(d, tool, "function");
    if (!fn || fn->kind != PNJ_OBJ) fn = tool;
    pn_str_puts(s, "{");
    int k = 0;
    for (int i = fn->kind == PNJ_OBJ ? fn->first : -1; i >= 0; i = d->nodes[i].next) {
        pn_json_node *v = &d->nodes[i];
        if (v->key && !strcmp(v->key, "defer_loading")) continue;
        if (k++) pn_str_puts(s, ", ");
        pn_dumps_str(s, v->key ? v->key : "");
        pn_str_puts(s, ": ");
        pn_dumps(s, d, v);
    }
    pn_str_puts(s, "}");
}

/* An assistant turn's calls, each a tagged block, a blank line between two */
static void app_calls_lfm3(pn_chat *c, const msg *m) {
    for (int k = 0; k < m->n_calls; k++) {
        app(c, k ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=");
        app(c, m->calls[k].name);
        app(c, ">\n");
        pn_json_doc d;
        if (parse_copy(&d, m->calls[k].args)) {
            if (pn_json_root(&d)->kind == PNJ_OBJ) {
                pn_str s = {0};
                pn_tool_args_tagged(&s, &d, pn_json_root(&d), 1, 0);
                if (s.n) app_n(c, s.p, s.n);
                pn_str_free(&s);
            }
            pn_json_free(&d);
        }
        app(c, "</function>\n</tool_call>");
    }
}

/* The results from i on that answer one call: i itself, and each one after
 * it that is a tool result with the same, non-empty, call id. Returns the
 * last of them. */
static int lfm3_result_run(const pn_chat *c, int i) {
    const char *id = c->msgs[i].call_id;
    int j = i;
    while (id && *id && j + 1 < c->n && !strcmp(c->msgs[j + 1].role, "tool")
           && c->msgs[j + 1].call_id && !strcmp(c->msgs[j + 1].call_id, id))
        j++;
    return j;
}

static void render_lfm3(pn_chat *c, int gen) {
    app(c, "<|startoftext|>");
    /* a leading system message is lifted out, empty or not */
    int first = c->n > 0 && !strcmp(c->msgs[0].role, "system");
    const char *sys = first ? c->msgs[0].content : "";
    pn_str tools = {0};
    pn_json_doc d;
    if (c->tools && parse_copy(&d, c->tools)) {
        pn_json_node *t = pn_json_root(&d);
        for (int i = t->first; i >= 0; i = d.nodes[i].next) {
            pn_json_node *tool = &d.nodes[i], *fn = pn_json_get(&d, tool, "function");
            if (json_truthy(pn_json_get(&d, tool, "defer_loading"))
                || (fn && json_truthy(pn_json_get(&d, fn, "defer_loading"))))
                continue;
            if (tools.n) pn_str_puts(&tools, "\n");
            app_lfm3_tool(&tools, &d, tool);
        }
        pn_json_free(&d);
    }
    if (*sys || tools.n) {
        app(c, IM_START "system\n");
        app(c, sys);
        if (tools.n) {
            if (*sys) app(c, "\n\n");
            app(c, "<tools>\n");
            app_n(c, tools.p, tools.n);
            app(c, "\n</tools>");
        }
        app(c, IM_END "\n");
    }
    pn_str_free(&tools);

    int last_user = -1;
    for (int i = 0; i < c->n; i++)
        if (!strcmp(c->msgs[i].role, "user")) last_user = i;
    for (int i = first; i < c->n; i++) {
        const msg *m = &c->msgs[i];
        const char *r = m->role, *body = m->content;
        if (!strcmp(r, "tool")) {
            /* The Jinja carries a run's results forward as parts, an empty
             * one as none, and writes the last as it would a lone result when
             * nothing was carried: as it is if it has its own wrapper. */
            int j = lfm3_result_run(c, i), carried = 0;
            for (int k = i; k < j; k++) carried |= *c->msgs[k].content != 0;
            app(c, IM_START "tool\n");
            if (!carried && strstr(c->msgs[j].content, "<tool_response>")) {
                app(c, c->msgs[j].content);
            } else {
                app(c, "<tool_response>\n");
                for (int k = i, parts = 0; k <= j; k++) {
                    if (!*c->msgs[k].content) continue;
                    if (parts++) app(c, "\n");
                    app(c, c->msgs[k].content);
                }
                app(c, "\n</tool_response>");
            }
            app(c, IM_END "\n");
            i = j;
            continue;
        }
        app(c, IM_START); app(c, r); app(c, "\n");
        if (!strcmp(r, "assistant")) {
            if (i > last_user) {
                if (!strstr(body, "</think>")) app(c, LFM3_NO_THINK);
                app(c, body);
            } else {
                size_t n;
                const char *b = after_think(body, &n);
                app(c, LFM3_NO_THINK);
                app_n(c, b, n);
            }
            app_calls_lfm3(c, m);
        } else {
            app(c, body);
        }
        app(c, IM_END "\n");
    }
    if (gen) {
        app(c, IM_START "assistant\n");
        app(c, c->thinking ? "<think>" : LFM3_NO_THINK);
    }
}

/* --------------------------------------------------------------- qwen35 -- */
/*
 * Qwen3.5: ChatML with no default system prompt, every message's content
 * trimmed, and a think block that is a prefix rather than a mode.
 *
 * Four details, all of which change the ids:
 *
 *   - no system turn is emitted unless the conversation opens with one, and
 *     then it is lifted out of the message list rather than rendered in place.
 *     A conversation that carries no system turn has none; there is nothing to
 *     supply on its behalf.
 *   - every content is trimmed at both ends before it is written. The Jinja
 *     does `render_content(...)|trim` on all of them, so a user message ending
 *     in a newline is not the same prompt as the string that was handed in.
 *   - an assistant turn that comes *after* the last user turn always opens a
 *     think block, even when it has no reasoning to put in it, so the empty
 *     case renders "<think>\n\n</think>\n\n". An assistant turn at or before
 *     the last user turn gets no block at all and its reasoning is dropped:
 *     only the answer after </think> is replayed.
 *   - with thinking off the generation prompt still writes a closed, empty
 *     think block. That is the prompt the model was tuned on and omitting it
 *     costs answer quality.
 */

/* `n` bytes at `s`, with leading and trailing whitespace removed — Jinja's
 * |trim, which every Qwen3.5 message content goes through. */
static const char *trim_n(const char *s, size_t n, size_t *len) {
    const char *b = s, *e = s + n;
    while (b < e && isspace((unsigned char)*b)) b++;
    while (e > b && isspace((unsigned char)e[-1])) e--;
    *len = (size_t)(e - b);
    return b;
}

static const char *trimmed(const char *s, size_t *len) {
    return trim_n(s, strlen(s), len);
}

static void app_turn_trimmed(pn_chat *c, const char *role, const char *content) {
    size_t n;
    const char *b = trimmed(content, &n);
    app_turn_n(c, role, b, n);
}

/* With tools the system turn is the tool block, Qwen's fixed instructions for
 * the call format, and only then the conversation's own system message. */
#define QWEN_TOOLS_HEAD "# Tools\n\nYou have access to the following functions:\n\n<tools>"
#define QWEN_TOOLS_FORMAT \
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following " \
    "format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n" \
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n" \
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\n" \
    "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n" \
    "<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an " \
    "inner <function=...></function> block must be nested within " \
    "<tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n" \
    "- You may provide optional reasoning for your function call in natural " \
    "language BEFORE the function call, but NOT after\n- If there is no function " \
    "call available, answer the question like normal with your current knowledge " \
    "and do not tell the user about function calls\n</IMPORTANT>"

/* A user turn that is nothing but a tool result does not count as the
 * question: the Jinja's multi_step_tool looks past it for the last real one. */
static int is_tool_response(const char *m) {
    size_t n;
    const char *b = trimmed(m, &n);
    return n >= 31 && !strncmp(b, "<tool_response>", 15)
        && !strncmp(b + n - 16, "</tool_response>", 16);
}

/* An assistant turn's calls, after its answer: a blank line between the two
 * when there is an answer, one newline between calls, and each argument as
 * a tagged parameter (pn_tool_args_tagged). */
static void app_calls_qwen35(pn_chat *c, const msg *m, const char *body) {
    size_t bn;
    trimmed(body, &bn);
    for (int k = 0; k < m->n_calls; k++) {
        app(c, k ? "\n<tool_call>\n<function=" : bn ? "\n\n<tool_call>\n<function="
                                                   : "<tool_call>\n<function=");
        app(c, m->calls[k].name);
        app(c, ">\n");
        pn_json_doc d;
        if (parse_copy(&d, m->calls[k].args)) {
            if (pn_json_root(&d)->kind == PNJ_OBJ) {
                pn_str s = {0};
                pn_tool_args_tagged(&s, &d, pn_json_root(&d), 1, 1);
                if (s.n) app_n(c, s.p, s.n);
                pn_str_free(&s);
            }
            pn_json_free(&d);
        }
        app(c, "</function>\n</tool_call>");
    }
}

static void render_qwen35(pn_chat *c, int gen) {
    const char *sys = lead_system(c);
    if (c->tools) {
        app(c, IM_START "system\n" QWEN_TOOLS_HEAD);
        app_tools_json(c, "\n");
        app(c, QWEN_TOOLS_FORMAT);
        size_t sn;
        const char *sb = sys ? trimmed(sys, &sn) : NULL;
        if (sb && sn) { app(c, "\n\n"); app_n(c, sb, sn); }
        app(c, IM_END "\n");
    } else if (sys) {
        app_turn_trimmed(c, "system", sys);
    }
    /* the last user turn: an assistant turn after it is a reply being
     * continued, one before it is a reply being recalled */
    int last_q = c->n - 1;
    for (int i = c->n - 1; i >= 0; i--)
        if (!strcmp(c->msgs[i].role, "user") && !is_tool_response(c->msgs[i].content)) {
            last_q = i;
            break;
        }
    for (int i = 0; i < c->n; i++) {
        const char *r = c->msgs[i].role, *m = c->msgs[i].content;
        if (!strcmp(r, "system")) continue;      /* first one is above; a later
                                                  * one the Jinja rejects */
        if (!strcmp(r, "tool")) {
            /* results go back inside a user turn, a run of them merged */
            if (i > 0 && strcmp(c->msgs[i - 1].role, "tool")) app(c, IM_START "user");
            size_t n;
            const char *b = trimmed(m, &n);
            app(c, "\n<tool_response>\n");
            app_n(c, b, n);
            app(c, "\n</tool_response>");
            if (tool_run_ends(c, i)) app(c, IM_END "\n");
            continue;
        }
        if (strcmp(r, "assistant")) { app_turn_trimmed(c, r, m); continue; }

        size_t raw_len;
        const char *raw = trimmed(m, &raw_len);
        char *copy = malloc(raw_len + 1);
        memcpy(copy, raw, raw_len);
        copy[raw_len] = 0;
        const char *think; size_t think_len;
        const char *body = split_think(copy, &think, &think_len);
        app(c, IM_START "assistant\n");
        if (i > last_q) {
            /* unconditional: an empty reasoning still renders its block */
            app(c, "<think>\n");
            if (think_len) {
                size_t tn;
                const char *tb = trim_n(think, think_len, &tn);
                app_n(c, tb, tn);
            }
            app(c, "\n</think>\n\n");
        }
        app(c, body);
        app_calls_qwen35(c, &c->msgs[i], body);
        app(c, IM_END); app(c, "\n");
        free(copy);
    }
    if (gen) {
        app(c, IM_START "assistant\n");
        app(c, c->thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
    }
}

/* -------------------------------------------------------------- granite -- */
/*
 * Granite 4.0 / 4.1: no ChatML at all. Every turn is
 * "<|start_of_role|>{role}<|end_of_role|>{content}<|end_of_text|>\n", the
 * generation prompt is the opening of one, and the system turn is always
 * written - the template supplies a default when the conversation carries
 * none, the way Spark and SmolLM2 do. Content is passed through untouched:
 * nothing is trimmed and a reasoning block already in an assistant turn is
 * replayed whole, which is the opposite of what Qwen3.5 does.
 *
 * Tools build a longer system message, calls are replayed as Hermes JSON and a
 * tool result goes back in a user turn (below). Documents, which the same
 * Jinja also takes, are left out.
 */
#define GRANITE_SOR "<|start_of_role|>"
#define GRANITE_EOR "<|end_of_role|>"
#define GRANITE_EOT "<|end_of_text|>"
#define GRANITE_SYSTEM \
    "You are a helpful assistant. Please ensure responses are professional, " \
    "accurate, and safe."

static void app_granite_turn(pn_chat *c, const char *role, const char *content) {
    app(c, GRANITE_SOR); app(c, role); app(c, GRANITE_EOR);
    app(c, content);
    app(c, GRANITE_EOT "\n");
}

/* With tools the system turn is the conversation's own system message, a
 * blank line, and the tool list in Hermes instructions. */
#define GRANITE_TOOLS_HEAD \
    "You are a helpful assistant with access to the following tools. You may " \
    "call one or more tools to assist with the user query.\n\nYou are provided " \
    "with function signatures within <tools></tools> XML tags:\n<tools>"
#define GRANITE_TOOLS_TAIL \
    "\n</tools>\n\nFor each tool call, return a json object with function name " \
    "and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n" \
    "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>. " \
    "If a tool does not exist in the provided list of tools, notify the user " \
    "that you do not have the ability to fulfill the request."

static void render_granite(pn_chat *c, int gen) {
    const char *sys = lead_system(c);
    if (c->tools) {
        app(c, GRANITE_SOR "system" GRANITE_EOR);
        if (sys) { app(c, sys); app(c, "\n\n"); }
        app(c, GRANITE_TOOLS_HEAD);
        app_tools_json(c, "\n");
        app(c, GRANITE_TOOLS_TAIL GRANITE_EOT "\n");
    } else {
        app_granite_turn(c, "system", (sys && *sys) ? sys : GRANITE_SYSTEM);
    }
    for (int i = 0; i < c->n; i++) {
        const msg *m = &c->msgs[i];
        if (i == 0 && !strcmp(m->role, "system")) continue;  /* lifted out */
        if (!strcmp(m->role, "tool")) {
            /* results go back inside a user turn, a run of them merged */
            if (i == 0 || strcmp(c->msgs[i - 1].role, "tool"))
                app(c, GRANITE_SOR "user" GRANITE_EOR);
            app(c, "\n<tool_response>\n");
            app(c, m->content);
            app(c, "\n</tool_response>");
            if (tool_run_ends(c, i)) app(c, GRANITE_EOT "\n");
        } else if (m->n_calls && !strcmp(m->role, "assistant")) {
            /* a call is Hermes JSON with the arguments as the client sent
             * them: the Jinja writes a string argument verbatim */
            app(c, GRANITE_SOR "assistant" GRANITE_EOR);
            app(c, m->content);
            for (int k = 0; k < m->n_calls; k++) {
                if (k || *m->content) app(c, "\n");
                app(c, "<tool_call>\n{\"name\": \"");
                app(c, m->calls[k].name);
                app(c, "\", \"arguments\": ");
                app(c, m->calls[k].args);
                app(c, "}\n</tool_call>");
            }
            app(c, GRANITE_EOT "\n");
        } else {
            app_granite_turn(c, m->role, m->content);
        }
    }
    if (gen) app(c, GRANITE_SOR "assistant" GRANITE_EOR);
}

/* ------------------------------------------------------------ granite42 -- */
/*
 * Granite 4.2 went to ChatML, and the four places it differs from every other
 * ChatML here all change the ids:
 *
 *   - the system turn is unconditional. The Jinja sets system_message to ""
 *     when the conversation opens with something else and writes the block
 *     anyway, so a bare question still begins "<|im_start|>system\n<|im_end|>".
 *   - nothing is trimmed except an assistant turn. A user or system content
 *     goes in exactly as it was handed over, trailing newline and all.
 *   - the think block is "<think></think>" with no newlines inside it and none
 *     after it, and it is *prepended* to any assistant content that carries no
 *     reasoning tags of its own. So a plain "Two" is replayed as
 *     "<think></think>Two".
 *   - an assistant turn before the last user turn has its reasoning dropped
 *     and replaced by that empty block; one at or after the last user turn
 *     keeps it. (The Jinja spells this truncate_history_thinking, which
 *     defaults on.)
 *
 * With thinking off the generation prompt still writes the closed empty block,
 * which is what the model was tuned on.
 */

/* The last occurrence of `pat` in `s`, or NULL. */
static const char *last_str(const char *s, const char *pat) {
    const char *p = s, *last = NULL;
    while ((p = strstr(p, pat)) != NULL) { last = p; p++; }
    return last;
}

/* `s` with trailing whitespace removed; the leading end is left alone because
 * the caller has already written a non-blank prefix in front of it. */
static size_t rtrim_len(const char *s) {
    size_t n = strlen(s);
    while (n > 0 && isspace((unsigned char)s[n - 1])) n--;
    return n;
}

static void app_granite42_assistant(pn_chat *c, const char *m, int history) {
    const char *open = strstr(m, "<think>"), *close = last_str(m, "</think>");
    const char *pre = "", *body = m;
    if (!open && !close) {
        pre = "<think></think>";           /* content with no block gets one */
    } else if (history && open && close) {
        pre = "<think></think>";           /* the reasoning of an old turn goes */
        body = close + 8;                  /* strlen("</think>") */
    }
    size_t n;
    const char *b;
    if (*pre) { b = body; n = rtrim_len(body); }
    else      { b = trimmed(body, &n); }
    app(c, IM_START "assistant\n");
    app(c, pre);
    app_n(c, b, n);
    app(c, IM_END); app(c, "\n");
}

/* Granite 4.2's tool list is Qwen3.5's block, but each tool is written as its
 * `function` object with `strict` and `defer_loading` left out - by a macro
 * of the Jinja's own that puts each key in quotes as it is - and a tool with
 * defer_loading set is not written at all. */
static void app_tools_granite42(pn_chat *c) {
    pn_json_doc d;
    if (!c->tools || !parse_copy(&d, c->tools)) return;
    pn_str s = {0};
    for (int i = pn_json_root(&d)->first; i >= 0; i = d.nodes[i].next) {
        pn_json_node *t = &d.nodes[i], *fn = pn_json_get(&d, t, "function");
        if (fn) t = fn;
        pn_json_node *dl = pn_json_get(&d, t, "defer_loading");
        if (dl && !(dl->kind == PNJ_NULL || (dl->kind == PNJ_BOOL && !dl->v.bool_))) continue;
        pn_str_puts(&s, "\n{");
        int k = 0;
        for (int j = t->first; j >= 0; j = d.nodes[j].next) {
            const char *key = d.nodes[j].key ? d.nodes[j].key : "";
            if (!strcmp(key, "defer_loading") || !strcmp(key, "strict")) continue;
            if (k++) pn_str_puts(&s, ", ");
            pn_str_puts(&s, "\"");
            pn_str_puts(&s, key);
            pn_str_puts(&s, "\": ");
            pn_dumps(&s, &d, &d.nodes[j]);
        }
        pn_str_puts(&s, "}");
    }
    if (s.n) app_n(c, s.p, s.n);
    pn_str_free(&s);
    pn_json_free(&d);
}

/* A Granite 4.2 turn with calls: its text, trimmed, with the empty think
 * block the template gives text that has none and a newline after it - an
 * old turn's reasoning cut as for any other - then each call in Qwen3.5's
 * syntax with a newline after its </tool_call>. */
static void app_granite42_calls(pn_chat *c, const msg *m, int history) {
    const char *t = m->content;
    char *own = NULL;
    if (!strstr(t, "<think>") && !strstr(t, "</think>")) {
        own = malloc(strlen(t) + 16);
        strcpy(own, "<think></think>");
        strcat(own, t);
        t = own;
    }
    app(c, IM_START "assistant\n");
    if (!history) {
        size_t n;
        const char *b = trimmed(t, &n);
        app_n(c, b, n);
        if (n) app(c, "\n");
    } else {
        const char *close = last_str(t, "</think>"), *open = strstr(t, "<think>");
        const char *b = t, *e = t + strlen(t);
        if (close) b = close + 8;
        else if (open) e = open;
        size_t n;
        const char *tb = trim_n(b, (size_t)(e - b), &n);
        app(c, "<think></think>");
        app_n(c, tb, n);
        app(c, "\n");
    }
    for (int k = 0; k < m->n_calls; k++) {
        app(c, "<tool_call>\n<function=");
        app(c, m->calls[k].name);
        app(c, ">\n");
        pn_json_doc d;
        if (parse_copy(&d, m->calls[k].args)) {
            if (pn_json_root(&d)->kind == PNJ_OBJ) {
                pn_str s = {0};
                pn_tool_args_tagged(&s, &d, pn_json_root(&d), 1, 1);
                if (s.n) app_n(c, s.p, s.n);
                pn_str_free(&s);
            }
            pn_json_free(&d);
        }
        app(c, "</function>\n</tool_call>\n");
    }
    app(c, IM_END "\n");
    free(own);
}

static void render_granite42(pn_chat *c, int gen) {
    const char *sys = lead_system(c);
    app(c, IM_START "system\n");
    app(c, sys ? sys : "");
    if (c->tools) {
        if (sys && *sys) app(c, "\n\n");
        app(c, QWEN_TOOLS_HEAD);
        app_tools_granite42(c);
        app(c, QWEN_TOOLS_FORMAT);
    }
    app(c, IM_END "\n");
    int last_q = -1;
    for (int i = 0; i < c->n; i++)
        if (!strcmp(c->msgs[i].role, "user")) last_q = i;
    for (int i = 0; i < c->n; i++) {
        const char *r = c->msgs[i].role, *m = c->msgs[i].content;
        if (i == 0 && !strcmp(r, "system")) continue;    /* lifted out above */
        if (!strcmp(r, "tool")) {
            /* the result lines go in a user turn, a run of them merged; the
             * lifted system turn is not a previous message to the Jinja */
            int prev = i > 0 && !(i == 1 && sys);
            if (prev && strcmp(c->msgs[i - 1].role, "tool")) app(c, IM_START "user\n");
            app(c, "<tool_response>\n");
            app(c, m);
            app(c, "\n</tool_response>\n");
            if (tool_run_ends(c, i)) app(c, IM_END "\n");
            continue;
        }
        if (!strcmp(r, "assistant") && c->msgs[i].n_calls) {
            app_granite42_calls(c, &c->msgs[i], i < last_q);
            continue;
        }
        if (strcmp(r, "assistant")) {
            /* reasoning_effort: "low" is a line the template appends to the
             * last user turn, not a flag in a header - the model reads it as
             * part of the question */
            if (!strcmp(r, "user") && i == last_q && low_effort(c)) {
                app(c, IM_START "user\n");
                app(c, m);
                app(c, "\n\n{reasoning effort: low}");
                app(c, IM_END "\n");
            } else {
                app_turn(c, r, m);
            }
            continue;
        }
        app_granite42_assistant(c, m, i < last_q);
    }
    if (gen) {
        app(c, IM_START "assistant\n");
        app(c, c->thinking ? "<think>\n" : "<think></think>");
    }
}

/* -------------------------------------------------------------- smollm3 -- */
/*
 * SmolLM3: ChatML, and a system turn the template writes for itself whatever
 * the conversation holds. Four things about it are unusual, and every one of
 * them changes the ids:
 *
 *   - the system turn is a "## Metadata" block - knowledge cutoff, today's
 *     date, the reasoning mode - followed by "## Custom Instructions" holding
 *     either the conversation's system message or one of two built-in
 *     prompts, one per mode.
 *   - it is never closed. The Jinja writes "<|im_end|>" only on its "### Tools"
 *     branch, which nothing here takes, so the header runs straight into the
 *     first "<|im_start|>user". That is the prompt the model was tuned on, so
 *     it is reproduced rather than tidied.
 *   - thinking is a mode a system message can switch: "/no_think" or "/think"
 *     anywhere in it beats --think and is then cut out of the text.
 *     "/system_override" replaces the whole header with the system message
 *     alone, and that branch does close its turn.
 *   - with thinking off an empty closed think block is prepended to *every*
 *     assistant turn in the transcript as well as to the generation prompt,
 *     in front of whatever reasoning that turn already carries. Nothing is
 *     ever taken out of an assistant turn; only leading newlines go.
 *
 * The date is today's in local time, "%d %B %Y" in the C locale, which is the
 * call the Jinja's strftime_now makes - so `pinfer-tools template-check` is
 * diffing two renderings written on the same day. A chat loop open across
 * midnight keeps the date it started with, because the cached prefix is what
 * the model sees and only the new tail is prefilled. Tools are left out, as
 * they are for LFM2 and Granite.
 */
#define SMOLLM3_THINK_PROMPT \
    "You are a helpful AI assistant named SmolLM, trained by Hugging " \
    "Face. Your role as an assistant involves thoroughly exploring " \
    "questions through a systematic thinking process before providing " \
    "the final precise and accurate solutions. This requires engaging " \
    "in a comprehensive cycle of analysis, summarizing, exploration, " \
    "reassessment, reflection, backtracking, and iteration to develop " \
    "well-considered thinking process. Please structure your response " \
    "into two main sections: Thought and Solution using the specified " \
    "format: <think> Thought section </think> Solution section. In " \
    "the Thought section, detail your reasoning process in steps. " \
    "Each step should include detailed considerations such as " \
    "analysing questions, summarizing relevant findings, " \
    "brainstorming new ideas, verifying the accuracy of the current " \
    "steps, refining any errors, and revisiting previous steps. In " \
    "the Solution section, based on various attempts, explorations, " \
    "and reflections from the Thought section, systematically present " \
    "the final solution that you deem correct. The Solution section " \
    "should be logical, accurate, and concise and detail necessary " \
    "steps needed to reach the conclusion.\n\n"
#define SMOLLM3_PLAIN_PROMPT \
    "You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n"

/* `s` with every occurrence of `pat` cut out, freshly allocated: the Jinja's
 * .replace(pat, ""). */
static char *cut_all(const char *s, const char *pat) {
    size_t n = strlen(pat);
    char *out = malloc(strlen(s) + 1), *w = out;
    for (const char *p = s; *p; ) {
        if (!strncmp(p, pat, n)) { p += n; continue; }
        *w++ = *p++;
    }
    *w = 0;
    return out;
}

/* With tools the system turn gains them, each as Python's repr - single
 * quotes, False - and Hermes' instructions, and is closed, which it is not
 * without them. A call is Hermes JSON, as Granite 4.0 writes it; the Jinja
 * never replays one, so a past turn's calls are dropped from the prompt and
 * only its text is kept, and a result is a user turn. */
#define SMOLLM3_TOOLS_HEAD \
    "### Tools\n\nYou may call one or more functions to assist with the user query.\n" \
    "You are provided with function signatures within <tools></tools> XML tags:\n\n<tools>\n"
#define SMOLLM3_TOOLS_TAIL \
    "</tools>\n\nFor each function call, return a json object with function name and " \
    "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": " \
    "<function-name>, \"arguments\": <args-json-object>}\n</tool_call>\n\n" IM_END "\n"

static void render_smollm3(pn_chat *c, int gen) {
    const char *sys = lead_system(c);
    int think = c->thinking;
    char *custom = NULL;
    if (sys) {
        /* the mode the system message asks for beats the flag */
        if (strstr(sys, "/no_think")) think = 0;
        else if (strstr(sys, "/think")) think = 1;
        char *once = cut_all(sys, "/no_think");
        custom = cut_all(once, "/think");
        free(once);
        custom[rtrim_len(custom)] = 0;
    }

    app(c, IM_START "system\n");
    if (sys && strstr(sys, "/system_override")) {
        char *body = cut_all(custom, "/system_override");
        app_n(c, body, rtrim_len(body));
        free(body);
        app(c, IM_END "\n");
    } else {
        char today[64];
        time_t now = time(NULL);
        struct tm tm;
        localtime_r(&now, &tm);
        strftime(today, sizeof today, "%d %B %Y", &tm);
        app(c, "## Metadata\n\nKnowledge Cutoff Date: June 2025\nToday Date: ");
        app(c, today);
        app(c, "\nReasoning Mode: ");
        app(c, think ? "/think" : "/no_think");
        app(c, "\n\n## Custom Instructions\n\n");
        if (custom && *custom) { app(c, custom); app(c, "\n\n"); }
        else app(c, think ? SMOLLM3_THINK_PROMPT : SMOLLM3_PLAIN_PROMPT);
        /* the one place the system turn is closed: after a tool list */
        pn_json_doc d;
        if (c->tools && parse_copy(&d, c->tools)) {
            pn_str t = {0};
            pn_str_puts(&t, SMOLLM3_TOOLS_HEAD);
            for (int i = pn_json_root(&d)->first; i >= 0; i = d.nodes[i].next) {
                pn_pyrepr(&t, &d, &d.nodes[i]);
                pn_str_puts(&t, "\n");
            }
            pn_str_puts(&t, SMOLLM3_TOOLS_TAIL);
            app_n(c, t.p, t.n);
            pn_str_free(&t);
            pn_json_free(&d);
        }
    }
    free(custom);

    for (int i = 0; i < c->n; i++) {
        const char *r = c->msgs[i].role, *m = c->msgs[i].content;
        if (!strcmp(r, "assistant")) {
            while (*m == '\n') m++;                /* content.lstrip("\n") */
            app(c, IM_START "assistant\n");
            if (!think) app(c, "<think>\n\n</think>\n");
            app(c, m);
            app(c, IM_END "\n");
        } else if (!strcmp(r, "user") || !strcmp(r, "tool")) {
            app_turn(c, "user", m);                /* a tool result is a user turn */
        }
        /* every other role, a second system turn included, the Jinja drops */
    }
    if (gen) {
        app(c, IM_START "assistant\n");
        if (!think) app(c, "<think>\n\n</think>\n");
    }
}

/* --------------------------------------------------------------- llama3 -- */
/*
 * Llama 3.2: a system turn is always written, and it opens with two lines
 * the Jinja hard-codes - "Cutting Knowledge Date: December 2023" and
 * "Today Date: " + strftime_now("%d %b %Y") - before whatever system content
 * the conversation supplied, or nothing. The date is the wall clock's, as
 * HuggingFace renders it, so the prompt changes at midnight; "%d" is
 * zero-padded on both sides of the comparison and "%b" is English because
 * nothing here calls setlocale. Every content is |trim'd. Tool turns are
 * left out, as in the other templates. No think block exists for this
 * family, so --think changes nothing.
 */
static void app_llama3_turn(pn_chat *c, const char *role, const char *content, size_t n) {
    app(c, "<|start_header_id|>"); app(c, role); app(c, "<|end_header_id|>\n\n");
    app_n(c, content, n);
    app(c, "<|eot_id|>");
}

static void render_llama3(pn_chat *c, int gen) {
    app(c, "<|begin_of_text|>");
    const char *sys = lead_system(c);
    char head[128];
    time_t now = time(NULL);
    size_t hn = strftime(head, sizeof head,
                         "Cutting Knowledge Date: December 2023\nToday Date: %d %b %Y\n\n",
                         localtime(&now));
    size_t sn = 0;
    const char *sb = sys ? trimmed(sys, &sn) : "";
    char *systurn = malloc(hn + sn + 1);
    memcpy(systurn, head, hn); memcpy(systurn + hn, sb, sn); systurn[hn + sn] = 0;
    app_llama3_turn(c, "system", systurn, hn + sn);
    free(systurn);
    for (int i = 0; i < c->n; i++) {
        if (i == 0 && sys) continue;
        size_t n;
        const char *b = trimmed(c->msgs[i].content, &n);
        app_llama3_turn(c, c->msgs[i].role, b, n);
    }
    if (gen) app(c, "<|start_header_id|>assistant<|end_header_id|>\n\n");
}

/* ------------------------------------------------------------------ k2 -- */
/*
 * K2-Horizon. ChatML's shape with IFM's spellings and one structural
 * difference, and each of the four details below changes the ids.
 *
 *   - the markers are <|ifm|im_start|> and <|ifm|im_end|>, each a single
 *     token in this vocabulary. The ChatML spellings are not in it at all, so
 *     rendering this family with the plain ChatML template would feed the
 *     model text it has never seen, byte by byte, and nothing would say so.
 *   - no newline separates turns. Every other ChatML template here writes
 *     "<|im_end|>\n"; this one's Jinja closes the turn and starts the next
 *     immediately.
 *   - the 3.7B's template opens with bos, which is <|ifm|begin_of_text|>. It
 *     comes from the template rather than from the tokenizer, the same way
 *     MiniCPM5's <s> does. The 0.9B is the same family with a 64k vocabulary
 *     that has no such token - its id 0 is spelled <|begin_of_text|> - and
 *     its Jinja opens with no bos at all, so it renders as
 *     PN_CHAT_K2_NOBOS. Emitting the 3.7B's spelling there would byte-encode
 *     seven tokens of text the model has never seen in front of every
 *     prompt, which is what this variant exists to avoid.
 *   - every assistant turn carries a reasoning block, and there is no switch
 *     in the Jinja that removes it: the generation prompt always ends
 *     "<|ifm|im_start|>assistant\n<ifm|think>\n". So --think is not a mode for
 *     this family, exactly as it is not for LFM2.5-2.6B.
 *
 * The Jinja takes an assistant turn's reasoning as a separate `think` field
 * and writes "<ifm|think>\n{think}</ifm|think>{content}". What the model
 * generated, and what pn_chat holds, is the one string after the opening
 * marker - "{think}</ifm|think>{content}" - so replaying it verbatim behind a
 * "<ifm|think>\n" reproduces the Jinja exactly. A turn with no closing marker
 * in it never reasoned, and gets the empty block the Jinja writes for an
 * empty field rather than having its answer swallowed into the reasoning.
 *
 * reasoning_effort picks the marker the generation prompt opens with:
 * <ifm|think> for high (the Jinja's default), <ifm|think_fast> for medium and
 * <ifm|think_faster> for low. It is the second template here to read the
 * keyword and the first to change the ids for every value of it, so the
 * closing marker the generation loop watches for has to move with it - see
 * k2_markers below, which both this renderer and pn_chat_think_spec call.
 */
#define K2_START "<|ifm|im_start|>"
#define K2_END   "<|ifm|im_end|>"
#define K2_THINK_OPEN  "<ifm|think>"
#define K2_THINK_CLOSE "</ifm|think>"

/* K2-Horizon's three reasoning_effort levels are three different reasoning
 * markers, and the generation loop has to watch for the closing one that
 * matches the marker the prompt opened. So the effort reaches both this
 * renderer and pn_chat_think_spec, and the mapping lives in one place.
 * An unset or unrecognised effort is the Jinja's own default, "high".
 *
 * Only the *generation prompt* varies: the Jinja picks a past assistant
 * turn's marker from which reasoning field that message carries, not from
 * reasoning_effort, so a replayed turn is always <ifm|think>. */
static void k2_markers(const char *effort, const char **open, const char **close) {
    if (effort && !strcmp(effort, "medium")) {
        *open = "<ifm|think_fast>";   *close = "</ifm|think_fast>";
    } else if (effort && !strcmp(effort, "low")) {
        *open = "<ifm|think_faster>"; *close = "</ifm|think_faster>";
    } else {
        *open = K2_THINK_OPEN;        *close = K2_THINK_CLOSE;
    }
}

/* A past assistant turn, for the 0.9B.
 *
 * The 3.7B's Jinja replays the stored string verbatim behind the opening
 * marker. The 0.9B's does not: it splits at the closing marker, strips the
 * newlines either side of both halves, and writes the block back in normal
 * form - "<tag>\n{think}\n</tag>\n{content}", or "<tag>\n</tag>\n{content}"
 * when the reasoning is empty. A turn the model itself produced is already
 * in that form and comes back unchanged; one assembled anywhere else - a
 * saved transcript, an API client - is not, and replaying it verbatim would
 * differ by exactly those newlines and by nothing a reader would notice.
 *
 * Which of the three markers is used comes from the content here rather than
 * from reasoning_effort, again following the Jinja: a turn generated at
 * medium effort carries </ifm|think_fast> and is replayed with that tag. */
static const char *const K2_CLOSE[3] = {
    "</ifm|think>", "</ifm|think_fast>", "</ifm|think_faster>"
};
static const char *const K2_OPEN[3] = {
    "<ifm|think>", "<ifm|think_fast>", "<ifm|think_faster>"
};

static void app_k2_assistant(pn_chat *c, const char *m) {
    int t = -1;
    const char *close = NULL;
    for (int i = 0; i < 3 && t < 0; i++)
        if ((close = strstr(m, K2_CLOSE[i])) != NULL) t = i;
    if (t < 0) { t = 0; close = NULL; }

    app(c, K2_OPEN[t]); app(c, "\n");
    if (close) {
        /* the reasoning: after the last opening marker before `close`, with
         * the newlines on both ends taken off */
        const char *b = m, *p = m;
        while ((p = strstr(p, K2_OPEN[t])) != NULL && p < close) {
            b = p + strlen(K2_OPEN[t]);
            p = b;
        }
        while (*b == '\n') b++;
        size_t n = b < close ? (size_t)(close - b) : 0;
        while (n && b[n - 1] == '\n') n--;
        if (n) { app_n(c, b, n); app(c, "\n"); }
        /* the answer: after the *last* closing marker */
        const char *last = close;
        while ((p = strstr(last + 1, K2_CLOSE[t])) != NULL) last = p;
        m = last + strlen(K2_CLOSE[t]);
    }
    app(c, K2_CLOSE[t]); app(c, "\n");
    while (*m == '\n') m++;
    app(c, m);
}

/* Tools. K2's template takes two keywords, tool_presentation_format
 * (markdown, xml, json) and tool_call_format (xml, json, xml_typed), and its
 * defaults - Markdown and xml - are what is rendered here, chosen by
 * measurement (docs/tool-calling.md, "K2-Horizon"): with json calls the
 * models wrote 0 of 10 selections right. The tools are Markdown inside
 * <ifm|tools> (pn_k2_tools); a call is <ifm|tool_call>NAME then a
 * <ifm|arg_key>K</ifm|arg_key> and <ifm|arg_value>V</ifm|arg_value> line per
 * argument, a string raw and anything else tojson'd, all of a turn's calls
 * in one <ifm|tool_calls> block after its text - on the 0.9B a newline
 * between the two when there is text. A result is a turn of role "tool". */
#define K2_TOOLS_HEAD \
    K2_START "system\n# Tools\nYou may call one or more tools to assist with the user " \
    "query.\n\nAvailable tools are:\n\n"
#define K2_TOOLS_TAIL \
    "\n\nWhen calling tools, you MUST follow the tool-call format below:\n\nWrap all " \
    "tool calls in a single <ifm|tool_calls></ifm|tool_calls> block. For each call, write " \
    "the function name at the start of <ifm|tool_call>, followed by paired <ifm|arg_key> " \
    "and <ifm|arg_value> tags for each argument:\n\n<ifm|tool_calls>\n<ifm|tool_call>" \
    "$FUNCTION_NAME\n<ifm|arg_key>$PARAMETER_NAME</ifm|arg_key>\n<ifm|arg_value>" \
    "$PARAMETER_VALUE</ifm|arg_value>\n...\n</ifm|tool_call>\n</ifm|tool_calls>\n\n" \
    "String and scalar parameters should be written as plain text. Array and object " \
    "parameters should be written as JSON literals."

static void app_calls_k2(pn_chat *c, const msg *m) {
    pn_str s = {0};
    pn_str_puts(&s, "<ifm|tool_calls>");
    for (int k = 0; k < m->n_calls; k++) {
        pn_str_puts(&s, "\n<ifm|tool_call>");
        pn_str_puts(&s, m->calls[k].name);
        pn_str_puts(&s, "\n");
        pn_json_doc d;
        if (parse_copy(&d, m->calls[k].args)) {
            pn_json_node *a = pn_json_root(&d);
            for (int i = a->kind == PNJ_OBJ ? a->first : -1; i >= 0; i = d.nodes[i].next) {
                pn_str_puts(&s, "<ifm|arg_key>");
                pn_str_puts(&s, d.nodes[i].key ? d.nodes[i].key : "");
                pn_str_puts(&s, "</ifm|arg_key>\n<ifm|arg_value>");
                if (d.nodes[i].kind == PNJ_STR) pn_str_puts(&s, d.nodes[i].v.str);
                else pn_dumps(&s, &d, &d.nodes[i]);
                pn_str_puts(&s, "</ifm|arg_value>\n");
            }
            pn_json_free(&d);
        }
        pn_str_puts(&s, "</ifm|tool_call>");
    }
    pn_str_puts(&s, "\n</ifm|tool_calls>");
    app_n(c, s.p, s.n);
    pn_str_free(&s);
}

/* one "<|ifm|im_start|>{role}\n{content}<|ifm|im_end|>" turn, no separator */
static void app_k2_turn(pn_chat *c, const char *role, const char *content) {
    app(c, K2_START); app(c, role); app(c, "\n");
    app(c, content);
    app(c, K2_END);
}

static void render_k2(pn_chat *c, int gen, int bos) {
    /* the two variants differ in the opening bos and in whether a past
     * assistant turn is replayed verbatim or normalized; nothing else */
    int normalise = !bos;
    if (bos) app(c, "<|ifm|begin_of_text|>");
    /* the lead system turn is lifted out of the message list; the Jinja emits
     * it whenever the first message is a system one, empty content included */
    int has_sys = c->n > 0 && !strcmp(c->msgs[0].role, "system");
    pn_json_doc d;
    if (c->tools && parse_copy(&d, c->tools)) {
        pn_str t = {0};
        pn_str_puts(&t, K2_TOOLS_HEAD);
        pn_k2_tools(&t, &d, pn_json_root(&d));
        pn_str_puts(&t, K2_TOOLS_TAIL);
        if (has_sys && *c->msgs[0].content) { pn_str_puts(&t, "\n\n"); pn_str_puts(&t, c->msgs[0].content); }
        pn_str_puts(&t, K2_END);
        app_n(c, t.p, t.n);
        pn_str_free(&t);
        pn_json_free(&d);
    } else if (has_sys) {
        app_k2_turn(c, "system", c->msgs[0].content);
    }
    for (int i = 0; i < c->n; i++) {
        if (i == 0 && has_sys) continue;
        const char *r = c->msgs[i].role, *m = c->msgs[i].content;
        if (!strcmp(r, "assistant")) {
            app(c, K2_START); app(c, "assistant\n");
            size_t at = c->buf_len;
            if (normalise) {
                app_k2_assistant(c, m);
            } else {
                app(c, K2_THINK_OPEN); app(c, "\n");
                if (!strstr(m, K2_THINK_CLOSE)) app(c, K2_THINK_CLOSE);
                app(c, m);
            }
            if (c->msgs[i].n_calls) {
                /* the 0.9B's newline between the turn's text and its calls */
                const char *close = strstr(c->buf + at, "</ifm|think");
                const char *text = close ? strchr(close, '>') + 1 : c->buf + at;
                while (*text == '\n') text++;
                if (normalise && *text) app(c, "\n");
                app_calls_k2(c, &c->msgs[i]);
            }
            app(c, K2_END);
        } else if (!strcmp(r, "user") || !strcmp(r, "system") || !strcmp(r, "tool")) {
            app_k2_turn(c, r, m);
        }
    }
    if (gen) {
        const char *open, *close;
        k2_markers(c->effort, &open, &close);
        app(c, K2_START); app(c, "assistant\n");
        app(c, open); app(c, "\n");
    }
}

/* ----------------------------------------------------------------- mimo -- */
/*
 * MiMo-V2.6-Distill-Qwen-9B: Xiaomi's SFT of Qwen3.5-9B, shipped with a
 * template of Xiaomi's own rather than Qwen's. ChatML's tokens, and then four
 * differences from qwen35, each of which changes the ids:
 *
 *   - no newline follows <|im_end|> and nothing is trimmed: the turns are
 *     "<|im_start|>role\ncontent<|im_end|>" back to back, content as given.
 *   - every assistant turn, wherever it sits in the transcript, is
 *     "<think>" reasoning "</think>" answer, with no newlines of the
 *     template's own around either marker; a turn that never reasoned
 *     renders the empty pair. The Jinja takes the reasoning from a field of
 *     its own and never looks inside content for markers. pinfer keeps what
 *     the model wrote in content, so the markers are found there and the
 *     bytes between them are replayed as they were.
 *   - no default system turn, and a leading one is rendered in place like
 *     any other rather than lifted out.
 *   - the generation prompt is "<|im_start|>assistant\n" and, with thinking
 *     on, stops there: the model writes its own <think>. With thinking off
 *     the prompt closes an empty block, "<think></think>", and the answer
 *     follows it directly.
 */
static void render_mimo(pn_chat *c, int gen) {
    /* tools are a system turn of their own, ahead of everything */
    if (c->tools) {
        app(c, IM_START "system\nYou are provided with the following tools:\n\n<tools>");
        app_tools_json(c, "\n");
        app(c, "\n</tools>" IM_END);
    }
    for (int i = 0; i < c->n; i++) {
        const char *r = c->msgs[i].role, *m = c->msgs[i].content;
        app(c, IM_START); app(c, r); app(c, "\n");
        if (!strcmp(r, "assistant")) {
            const char *open = strstr(m, "<think>"), *close = last_str(m, "</think>");
            app(c, "<think>");
            if (close) {
                const char *b = (open && open < close) ? open + 7 : m;
                app_n(c, b, (size_t)(close - b));
                app(c, "</think>");
                app(c, close + 8);              /* strlen("</think>") */
            } else {
                app(c, "</think>");
                app(c, m);
            }
            /* calls in Qwen3.5's syntax with every newline gone, a value
             * that is not a string written as JSON. The Jinja writes an
             * `arguments` that is a string - which is what OpenAI sends -
             * verbatim, JSON where its own calls have tags; this parses it
             * and writes the tags, the shape the model generates */
            for (int k = 0; k < c->msgs[i].n_calls; k++) {
                app(c, "<tool_call><function=");
                app(c, c->msgs[i].calls[k].name);
                app(c, ">");
                pn_json_doc d;
                if (parse_copy(&d, c->msgs[i].calls[k].args)) {
                    pn_json_node *a = pn_json_root(&d);
                    pn_str s = {0};
                    if (a->kind == PNJ_OBJ) pn_tool_args_tagged(&s, &d, a, 0, 0);
                    if (s.n) app_n(c, s.p, s.n);
                    pn_str_free(&s);
                    pn_json_free(&d);
                }
                app(c, "</function></tool_call>");
            }
        } else {
            app(c, m);
        }
        app(c, IM_END);
    }
    if (gen) {
        app(c, IM_START "assistant\n");
        if (!c->thinking) app(c, "<think></think>");
    }
}

/* ------------------------------------------------------------- gemma 4 -- */
/*
 * Gemma 4 writes its turns as "<|turn>role\n ... <turn|>\n", calls the
 * assistant "model", and opens every prompt with <bos> from the template
 * itself. What is easy to get wrong:
 *
 *   - thinking is a token, <|think|>, at the top of a system turn. With
 *     thinking on there is a system turn even when the conversation has no
 *     system message; with it off and no system message there is none.
 *   - the model reasons in "<|channel>thought\n ... <channel|>" and then
 *     answers. A model turn replayed from the transcript has every such block
 *     cut out of it (the Jinja's strip_thinking: each piece between <channel|>
 *     markers keeps what precedes a <|channel>) and is trimmed; a user or
 *     system turn is only trimmed.
 *   - two model turns in a row are one turn: the first is not closed and the
 *     second not opened.
 *   - the generation prompt is "<|turn>model\n" whatever thinking says; E2B
 *     writes no empty thought block with thinking off, so nothing follows.
 *
 * Tools are declarations in the system turn, <|tool>declaration:...<tool|>,
 * in Gemma's own dialect (pn_gemma_decl). A call is <|tool_call>call:NAME{k:
 * <|"|>v<|"|>,n:4}<tool_call|>, keys sorted and bare, and the model ends its
 * turn there by writing <|tool_response>, one of its stop tokens. The results
 * go back inside the same model turn, which stays open: each one
 * <|tool_response>response:NAME{value:<|"|>...<|"|>}<tool_response|>, NAME the
 * call's that has the result's tool_call_id, and the turn's text comes only
 * after them (Gemma's template; Bolt's revision writes it ahead of the calls). With results last there is no generation prompt at all - the
 * model goes on in its open turn - or, with thinking on, a reopened
 * "<|channel>thought\n" (see pn_chat_prompt_opens).
 */
static size_t rtrim_ws(const char *s, size_t n) {
    while (n && isspace((unsigned char)s[n - 1])) n--;
    return n;
}

static void app_trimmed_ws(pn_chat *c, const char *s, size_t n) {
    while (n && isspace((unsigned char)*s)) { s++; n--; }
    app_n(c, s, rtrim_ws(s, n));
}

/* strip_thinking, into a scratch string that is then trimmed */
static void app_gemma4_model(pn_chat *c, const char *m) {
    size_t cap = strlen(m) + 1, len = 0;
    char *out = pn_alloc(cap);
    const char *part = m;
    for (;;) {
        const char *end = strstr(part, "<channel|>");
        size_t plen = end ? (size_t)(end - part) : strlen(part);
        const char *open = NULL;
        for (const char *p = part; p + 10 <= part + plen; p++)
            if (!memcmp(p, "<|channel>", 10)) { open = p; break; }
        size_t keep = open ? (size_t)(open - part) : plen;
        memcpy(out + len, part, keep);
        len += keep;
        if (!end) break;
        part = end + 10;                      /* strlen("<channel|>") */
    }
    app_trimmed_ws(c, out, len);
    free(out);
}

/* A turn's calls, then the results that follow it in the conversation. Returns
 * 1 for calls with no result yet, 2 for calls and their results, else 0. */
static int app_gemma4_calls(pn_chat *c, int i) {
    const msg *m = &c->msgs[i];
    if (!m->n_calls) return 0;
    pn_str s = {0};
    for (int k = 0; k < m->n_calls; k++) {
        pn_str_puts(&s, "<|tool_call>call:");
        pn_str_puts(&s, m->calls[k].name);
        pn_json_doc d;
        int obj = parse_copy(&d, m->calls[k].args);
        if (obj && pn_json_root(&d)->kind == PNJ_OBJ) pn_gemma_value(&s, &d, pn_json_root(&d), 0);
        else pn_str_puts(&s, "{}");
        if (obj) pn_json_free(&d);
        pn_str_puts(&s, "<tool_call|>");
    }
    int got = 1;
    for (int j = i + 1; j < c->n && !strcmp(c->msgs[j].role, "tool"); j++, got = 2) {
        const msg *t = &c->msgs[j];
        const char *name = t->tool_name && *t->tool_name ? t->tool_name : "unknown";
        for (int k = 0; k < m->n_calls; k++)
            if (m->calls[k].id && t->call_id && !strcmp(m->calls[k].id, t->call_id))
                name = m->calls[k].name;
        pn_str_puts(&s, "<|tool_response>response:");
        pn_str_puts(&s, name);
        pn_str_puts(&s, "{value:<|\"|>");
        pn_str_puts(&s, t->content);
        pn_str_puts(&s, "<|\"|>}<tool_response|>");
    }
    app_n(c, s.p, s.n);
    pn_str_free(&s);
    return got;
}

/* `text_first`: NVIDIA's revision for Nemotron 3.5 Bolt writes a model
 * turn's text ahead of its calls, where Gemma's writes it after the results;
 * a turn with no calls renders the same in both */
static void render_gemma4(pn_chat *c, int gen, int text_first) {
    app(c, "<bos>");
    const char *sys = lead_system(c);
    if (c->thinking || c->tools || sys) {
        app(c, "<|turn>system\n");
        if (c->thinking) app(c, "<|think|>\n");
        if (sys) app_trimmed_ws(c, sys, strlen(sys));
        pn_json_doc d;
        if (c->tools && parse_copy(&d, c->tools)) {
            pn_str s = {0};
            for (int i = pn_json_root(&d)->first; i >= 0; i = d.nodes[i].next) {
                pn_str_puts(&s, "<|tool>");
                pn_gemma_decl(&s, &d, &d.nodes[i]);
                pn_str_puts(&s, "<tool|>");
            }
            app_n(c, s.p, s.n);
            pn_str_free(&s);
            pn_json_free(&d);
        }
        app(c, "<turn|>\n");
    }
    const char *prev = NULL;
    int last = 0;                     /* app_gemma4_calls' answer for the last turn */
    for (int i = sys ? 1 : 0; i < c->n; i++) {
        const char *r = c->msgs[i].role, *m = c->msgs[i].content;
        if (!strcmp(r, "tool")) continue;
        int model = !strcmp(r, "assistant");
        if (!(model && prev && !strcmp(prev, "assistant"))) {
            app(c, "<|turn>"); app(c, model ? "model" : r); app(c, "\n");
        }
        int before = text_first && model && c->msgs[i].n_calls;
        size_t at = c->buf_len;
        if (before) app_gemma4_model(c, m);
        int text = c->buf_len > at;
        last = app_gemma4_calls(c, i);
        if (!before) {
            at = c->buf_len;
            if (model) app_gemma4_model(c, m);
            else app_trimmed_ws(c, m, strlen(m));
            text = c->buf_len > at;
        }
        const char *next = NULL;
        for (int j = i + 1; j < c->n && !next; j++)
            if (strcmp(c->msgs[j].role, "tool")) next = c->msgs[j].role;
        /* calls with no result end the turn as the model did, asking for
         * one; a model turn that the next one continues stays open, and so
         * does one that ends on results, with nothing after them */
        if (last == 1) app(c, "<|tool_response>");
        else if (model && next && !strcmp(next, "assistant") && (!c->msgs[i].n_calls || last == 2)) ;
        else if (!(last == 2 && !text && !next)) app(c, "<turn|>\n");
        prev = r;
    }
    if (gen) {
        if (!last) app(c, "<|turn>model\n");
        else if (last == 2 && c->thinking) app(c, "<|channel>thought\n");
    }
}

/* -------------------------------------------------------------- cohere -- */
/* North, Cohere's: <BOS_TOKEN> from the template, then every turn as
 * <|START_OF_TURN_TOKEN|>, the role's own token, the content and
 * <|END_OF_TURN_TOKEN|>, with nothing at all between turns. The Jinja knows
 * system, user and assistant (or "chatbot", its own name for the role) and
 * writes nothing for any other, so a tool result vanishes from the prompt -
 * which is why this family takes no tools (pn_chat_tools). No default system
 * turn, no reasoning block: the vocabulary has <|START_THINKING|> and its
 * kin, and this checkpoint's template never writes them. */
#define COHERE_SOT "<|START_OF_TURN_TOKEN|>"
#define COHERE_EOT "<|END_OF_TURN_TOKEN|>"

static const char *cohere_role(const char *role) {
    if (!strcmp(role, "system")) return "<|SYSTEM_TOKEN|>";
    if (!strcmp(role, "user")) return "<|USER_TOKEN|>";
    if (!strcmp(role, "assistant") || !strcmp(role, "chatbot")) return "<|CHATBOT_TOKEN|>";
    return NULL;
}

static void render_cohere(pn_chat *c, int gen) {
    app(c, "<BOS_TOKEN>");
    for (int i = 0; i < c->n; i++) {
        const char *tok = cohere_role(c->msgs[i].role);
        if (!tok) continue;
        app(c, COHERE_SOT); app(c, tok);
        app(c, c->msgs[i].content);
        app(c, COHERE_EOT);
    }
    if (gen) app(c, COHERE_SOT "<|CHATBOT_TOKEN|>");
}


/* ----------------------------------------------------------------- aion -- */
/*
 * Aion. Phi's scaffolding, one added token per role and <|end|> after every
 * turn, with nothing between the turns: "<|user|>Hi<|end|><|assistant|>".
 * Five details change the ids:
 *
 *   - the system turn is unconditional and starts with three lines of the
 *     template's own: the model's identity, "Knowledge cutoff: 2025-12" and
 *     "Current date: " in the local time's YYYY-MM-DD (the Jinja's
 *     strftime_now, as Llama 3.2's date is). A conversation that opens with
 *     a system message adds a blank line and its text, even an empty one.
 *   - nothing is trimmed, but a later system message, rendered as a turn of
 *     its own, is dropped when it is blank.
 *   - tools go into that system turn after it, as one JSON list between
 *     <|tool|> and <|/tool|>, ahead of the template's two lines on the call
 *     format.
 *   - a call follows the assistant's text with nothing between them, and a
 *     second follows the first the same way:
 *     <|tool_call|>{"name": "N", "arguments": A}<|/tool_call|>, A the
 *     arguments as the client sent them, which is what the Jinja writes for a
 *     string (Granite's rule, render_granite).
 *   - results go back in a user turn, each behind <|tool_response|>, a run
 *     of them in one turn.
 *
 * The role tokens and <|end|> take the whitespace after them (rstrip), so
 * "<|user|>  hi" tokenizes as "<|user|>hi" on both sides. <|end|> is the
 * eos and closes the assistant's turn as it closes every other.
 */
#define AION_IDENTITY "You are Aion Instruct, a large language model trained by Microsoft."
#define AION_TOOLS_HEAD \
    "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" \
    "The available tools are provided as JSON between <|tool|> and <|/tool|> tokens:\n<|tool|>"
#define AION_TOOLS_TAIL \
    "<|/tool|>\n\nFor each function call, respond with a single <|tool_call|>{\"name\": " \
    "\"<function-name>\", \"arguments\": <json-args>}<|/tool_call|> block.\n"

static void render_aion(pn_chat *c, int gen) {
    char date[64];
    time_t now = time(NULL);
    strftime(date, sizeof date, "\nCurrent date: %Y-%m-%d", localtime(&now));
    app(c, "<|system|>" AION_IDENTITY "\nKnowledge cutoff: 2025-12");
    app(c, date);
    const char *sys = lead_system(c);
    if (sys) { app(c, "\n\n"); app(c, sys); }
    if (c->tools) {
        app(c, AION_TOOLS_HEAD);
        app_tools_json2(c, "[", ", ");
        app(c, "]" AION_TOOLS_TAIL);
    }
    app(c, "<|end|>");
    for (int i = sys ? 1 : 0; i < c->n; i++) {
        const msg *m = &c->msgs[i];
        if (!strcmp(m->role, "user")) {
            app(c, "<|user|>"); app(c, m->content); app(c, "<|end|>");
        } else if (!strcmp(m->role, "assistant")) {
            app(c, "<|assistant|>"); app(c, m->content);
            for (int k = 0; k < m->n_calls; k++) {
                app(c, "<|tool_call|>{\"name\": \"");
                app(c, m->calls[k].name);
                app(c, "\", \"arguments\": ");
                app(c, m->calls[k].args);
                app(c, "}<|/tool_call|>");
            }
            app(c, "<|end|>");
        } else if (!strcmp(m->role, "tool")) {
            if (i == 0 || strcmp(c->msgs[i - 1].role, "tool")) app(c, "<|user|>");
            app(c, "<|tool_response|>"); app(c, m->content);
            if (tool_run_ends(c, i)) app(c, "<|end|>");
        } else if (!strcmp(m->role, "system")) {
            size_t n;
            trimmed(m->content, &n);
            if (n) { app(c, "<|system|>"); app(c, m->content); app(c, "<|end|>"); }
        }
    }
    if (gen) app(c, "<|assistant|>");
}


/* Ling 3.0 (Bailing V3): roles as <role>NAME</role> ahead of the text and
 * <|role_end|> after it, HUMAN for the user, OBSERVATION for a tool's result.
 * Everything here follows the checkpoint's chat_template.jinja.
 *
 * The system turn always opens the prompt and ends with the thinking switch,
 * "detailed thinking on" or "off", unless the system text already says which;
 * the conversation's own system text comes first, a newline after it. With
 * tools, the "# Tools" block goes between the two, each tool tojson'd on a
 * line of its own, and the system text then always takes its newline.
 *
 * Every assistant turn keeps its reasoning: the Jinja's preserved_thinking is
 * set true, which makes its multi_step_tool / last_query_index walk decide
 * nothing. The reasoning is what lies between the last <think> and the first
 * </think>, newlines at either end dropped, and the answer what follows the
 * last </think>, newlines at its start dropped (split_think); a turn without
 * a </think> is all answer, behind an empty block.
 *
 * A call is <tool_call>NAME\n then, per argument,
 * <arg_key>K</arg_key>\n<arg_value>V</arg_value> with nothing between two
 * of them, then \n</tool_call>; a newline goes ahead of each call but a first
 * one that follows no answer. V is a string as it is and any other value
 * tojson'd. Each result is wrapped "\n<tool_response>\n...\n</tool_response>",
 * a run of them in one OBSERVATION turn. The generation prompt opens the
 * block with thinking on and writes it closed with thinking off. */
#define LING3_END "<|role_end|>"
#define LING3_TOOLS_HEAD \
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" \
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
#define LING3_TOOLS_TAIL \
    "\n</tools>\n\nIf none of the functions can be used, point it out. If the given " \
    "question lacks the parameters required by the function, also point it out.\nIf you " \
    "need to use a function, for each function call, output the function name and " \
    "arguments within the following XML format:\n<tool_call>{function-name}\n<arg_key>" \
    "{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}" \
    "</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n"

static void app_calls_ling3(pn_chat *c, const msg *m, const char *body) {
    for (int k = 0; k < m->n_calls; k++) {
        if (k || *body) app(c, "\n");
        app(c, "<tool_call>");
        app(c, m->calls[k].name);
        app(c, "\n");
        pn_json_doc d;
        if (parse_copy(&d, m->calls[k].args)) {
            pn_json_node *a = pn_json_root(&d);
            pn_str s = {0};
            for (int j = a->kind == PNJ_OBJ ? a->first : -1; j >= 0; j = d.nodes[j].next) {
                pn_str_puts(&s, "<arg_key>");
                pn_str_puts(&s, d.nodes[j].key ? d.nodes[j].key : "");
                pn_str_puts(&s, "</arg_key>\n<arg_value>");
                if (d.nodes[j].kind == PNJ_STR) pn_str_puts(&s, d.nodes[j].v.str);
                else pn_dumps(&s, &d, &d.nodes[j]);
                pn_str_puts(&s, "</arg_value>");
            }
            if (s.n) app_n(c, s.p, s.n);
            pn_str_free(&s);
            pn_json_free(&d);
        }
        app(c, "\n</tool_call>");
    }
}

static void render_ling3(pn_chat *c, int gen) {
    const char *on = pn_chat_thinking(c) ? "on" : "off";
    const char *sys = lead_system(c);
    int says = sys && (strstr(sys, "detailed thinking on") || strstr(sys, "detailed thinking off"));
    app(c, "<role>SYSTEM</role>");
    if (c->tools) {
        if (sys) { app(c, sys); app(c, "\n"); }
        app(c, LING3_TOOLS_HEAD);
        app_tools_json(c, "\n");
        app(c, LING3_TOOLS_TAIL);
    } else if (sys) {
        app(c, sys);
        if (!says) app(c, "\n");
    }
    if (!says) { app(c, "detailed thinking "); app(c, on); }
    app(c, LING3_END);
    for (int i = 0; i < c->n; i++) {
        const msg *mm = &c->msgs[i];
        const char *r = mm->role, *m = mm->content;
        if (!strcmp(r, "system")) {
            if (i == 0) continue;            /* consumed by the block above */
            app(c, "<role>SYSTEM</role>"); app(c, m); app(c, LING3_END);
        } else if (!strcmp(r, "user")) {
            app(c, "<role>HUMAN</role>"); app(c, m); app(c, LING3_END);
        } else if (!strcmp(r, "tool")) {
            if (i == 0 || strcmp(c->msgs[i - 1].role, "tool")) app(c, "<role>OBSERVATION</role>");
            app(c, "\n<tool_response>\n"); app(c, m); app(c, "\n</tool_response>");
            if (tool_run_ends(c, i)) app(c, LING3_END);
        } else if (!strcmp(r, "assistant")) {
            const char *think;
            size_t think_len;
            const char *body = split_think(m, &think, &think_len);
            app(c, "<role>ASSISTANT</role>\n<think>");
            if (think) app_n(c, think, think_len);
            app(c, "</think>");
            app(c, body);
            app_calls_ling3(c, mm, body);
            app(c, LING3_END);
        }
    }
    if (gen) {
        app(c, "<role>ASSISTANT</role>");
        app(c, pn_chat_thinking(c) ? "\n<think>" : "\n<think></think>");
    }
}

const char *pn_chat_tools_refused(uint32_t chat_id, const char *tools) {
    if (chat_id != PN_CHAT_K2 && chat_id != PN_CHAT_K2_NOBOS) return NULL;
    pn_json_doc d;
    if (!tools || !parse_copy(&d, tools)) return NULL;
    pn_str s = {0};
    int refs = pn_k2_tools(&s, &d, pn_json_root(&d));
    pn_str_free(&s);
    pn_json_free(&d);
    return refs ? "a tool schema with $ref is not rendered for this model's template; "
                  "inline the definitions" : NULL;
}

int pn_chat_prompt_opens(const pn_chat *c, const pn_think_spec *sp) {
    if (sp->prompt_opens || !sp->open || !c->buf) return sp->prompt_opens;
    size_t no = strlen(sp->open), nt = sp->open_tail ? strlen(sp->open_tail) : 0;
    return c->buf_len >= no + nt
        && !memcmp(c->buf + c->buf_len - no - nt, sp->open, no)
        && (!nt || !memcmp(c->buf + c->buf_len - nt, sp->open_tail, nt));
}

/* ------------------------------------------------------------ dispatch -- */

static const char *user_open(uint32_t id) {
    switch (id) {
    case PN_CHAT_SPARK:
    case PN_CHAT_SPARK26: return SPARK_SOS "<|User|>";
    case PN_CHAT_LLAMA3:  return "<|start_header_id|>user<|end_header_id|>";
    case PN_CHAT_GRANITE: return GRANITE_SOR "user" GRANITE_EOR;
    case PN_CHAT_K2:
    case PN_CHAT_K2_NOBOS: return K2_START "user";
    case PN_CHAT_GEMMA4:
    case PN_CHAT_GEMMA4_BOLT: return "<|turn>user";
    case PN_CHAT_COHERE:  return COHERE_SOT "<|USER_TOKEN|>";
    case PN_CHAT_AION:    return "<|user|>";
    case PN_CHAT_LING3:   return "<role>HUMAN</role>";
    default:              return IM_START "user";
    }
}

const char *pn_chat_name(uint32_t chat_id) {
    switch (chat_id) {
    case PN_CHAT_CHATML_THINK: return "chatml+think";
    case PN_CHAT_SPARK:        return "spark";
    case PN_CHAT_SPARK26:      return "spark26";
    case PN_CHAT_CHATML:       return "chatml";
    case PN_CHAT_LFM2:         return "lfm2";
    case PN_CHAT_LLAMA3:       return "llama3";
    case PN_CHAT_QWEN35:       return "qwen35";
    case PN_CHAT_GRANITE:      return "granite";
    case PN_CHAT_GRANITE42:    return "granite42";
    case PN_CHAT_CHATML_THINK_ALL: return "chatml+think-all";
    case PN_CHAT_LFM2_THINK:   return "lfm2+think";
    case PN_CHAT_LFM2_REASON:  return "lfm2+reason";
    case PN_CHAT_SMOLLM3:      return "smollm3";
    case PN_CHAT_K2:           return "k2";
    case PN_CHAT_K2_NOBOS:     return "k2-nobos";
    case PN_CHAT_MIMO:         return "mimo";
    case PN_CHAT_GEMMA4:       return "gemma4";
    case PN_CHAT_GEMMA4_BOLT:  return "gemma4-bolt";
    case PN_CHAT_COHERE:       return "cohere";
    case PN_CHAT_LFM3:         return "lfm3";
    case PN_CHAT_AION:         return "aion";
    case PN_CHAT_LING3:        return "ling3";
    default:                   return "?";
    }
}

/* The reasoning block each template writes, for the generation loop to watch.
 * Every one but Gemma 4 spells the markers <think> and </think>; what differs is
 * whether the generation prompt has already opened the block (the model then
 * never writes the opening marker) and what follows the closing one.
 *
 * The sentence fed in front of the marker when a budget runs out is Qwen's
 * own phrasing for a thinking budget, used for every family because none of
 * the others documents one and it reads as the model's own last line. */
#define THINK_FORCE \
    "\n\nConsidering the limited time by the user, I have to give the solution " \
    "based on the thinking directly now.\n"

int pn_chat_effort_in_prompt(uint32_t chat_id) {
    switch (chat_id) {
    case PN_CHAT_K2:              /* one of three markers */
    case PN_CHAT_K2_NOBOS:
    case PN_CHAT_GRANITE42:       /* the "{reasoning effort: low}" line */
    case PN_CHAT_SPARK26:         /* "thinking_effort=high" or "=low" */
        return 1;
    default:
        return 0;
    }
}

int pn_chat_think_spec(uint32_t chat_id, int thinking, const char *effort,
                       pn_think_spec *sp) {
    memset(sp, 0, sizeof *sp);
    sp->open = "<think>";
    sp->close = "</think>";
    sp->force_pre = THINK_FORCE;
    sp->force_post = "\n\n";
    switch (chat_id) {
    /* LFM2.5-2.6B always reasons: there is no switch in its Jinja, so the
     * block is open whatever --think says */
    case PN_CHAT_LFM2_THINK:
        sp->prompt_opens = 1;
        return 1;
    /* LFM2.5-8B-A1B always reasons too, and opens the block itself */
    case PN_CHAT_LFM2_REASON:
        return 1;
    /* K2-Horizon always reasons too, and which of its three markers the
     * prompt opened depends on the effort */
    case PN_CHAT_K2:
    case PN_CHAT_K2_NOBOS:
        k2_markers(effort, &sp->open, &sp->close);
        /* Opened at medium or low, the 3.7B closes with the plain marker
         * anyway: 874 of 900 blocks opened with <ifm|think_fast> ended in
         * </ifm|think>, 18 in </ifm|think_fast> (GSM8K, MATH-500 and ARC
         * prompts, bf16 on vLLM; the q4_k file does the same on the CLI).
         * Watching for the first marker alone put the whole reply in the
         * reasoning, so either one ends the block; a forced close still
         * writes the one the Jinja pairs with the open. */
        if (strcmp(sp->close, K2_THINK_CLOSE)) sp->close_alt = K2_THINK_CLOSE;
        sp->prompt_opens = 1;
        return 1;
    case PN_CHAT_CHATML_THINK:
    case PN_CHAT_CHATML_THINK_ALL:
    case PN_CHAT_QWEN35:
    case PN_CHAT_SPARK:
    case PN_CHAT_SPARK26:
        if (!thinking) return 0;
        sp->prompt_opens = 1;
        return 1;
    case PN_CHAT_GRANITE42:
    case PN_CHAT_LFM3:
        if (!thinking) return 0;
        sp->prompt_opens = 1;
        sp->force_post = "";      /* its block is <think></think>, no newlines */
        return 1;
    /* Ling 3.0's generation prompt opens "\n<think>" with thinking on and
     * writes the block closed with it off */
    case PN_CHAT_LING3:
        if (!thinking) return 0;
        sp->prompt_opens = 1;
        return 1;
    /* SmolLM3's generation prompt stops at the role line with thinking on, so
     * the model writes its own opening marker */
    case PN_CHAT_SMOLLM3:
        if (!thinking) return 0;
        return 1;
    /* MiMo's does the same, and its block has no newlines of its own on
     * either side of the markers, so a forced close writes none after */
    case PN_CHAT_MIMO:
        if (!thinking) return 0;
        sp->force_post = "";
        return 1;
    /* Gemma 4 spells its block "<|channel>thought\n ... <channel|>": the
     * model opens it itself, the word after the marker is scaffolding, and
     * the answer follows the close directly */
    case PN_CHAT_GEMMA4:
    case PN_CHAT_GEMMA4_BOLT:
        if (!thinking) return 0;
        sp->open = "<|channel>";
        sp->open_tail = "thought\n";
        sp->close = "<channel|>";
        sp->force_post = "";
        return 1;
    default:
        return 0;                 /* no reasoning block in this family */
    }
}

const char *pn_chat_render(pn_chat *c, int add_generation_prompt) {
    c->buf_len = 0;
    if (c->buf) c->buf[0] = 0;
    switch (c->id) {
    case PN_CHAT_CHATML_THINK: render_chatml_think(c, add_generation_prompt); break;
    case PN_CHAT_SPARK:        render_spark(c, add_generation_prompt, 0); break;
    case PN_CHAT_SPARK26:      render_spark(c, add_generation_prompt, 1); break;
    case PN_CHAT_CHATML:       render_chatml(c, add_generation_prompt); break;
    case PN_CHAT_LFM2:         render_lfm2(c, add_generation_prompt); break;
    case PN_CHAT_LLAMA3:       render_llama3(c, add_generation_prompt); break;
    case PN_CHAT_QWEN35:       render_qwen35(c, add_generation_prompt); break;
    case PN_CHAT_GRANITE:      render_granite(c, add_generation_prompt); break;
    case PN_CHAT_GRANITE42:    render_granite42(c, add_generation_prompt); break;
    case PN_CHAT_CHATML_THINK_ALL: render_chatml_think_all(c, add_generation_prompt); break;
    case PN_CHAT_LFM2_THINK:   render_lfm2_think(c, add_generation_prompt); break;
    case PN_CHAT_LFM2_REASON:  render_lfm2_reason(c, add_generation_prompt); break;
    case PN_CHAT_SMOLLM3:      render_smollm3(c, add_generation_prompt); break;
    case PN_CHAT_K2:           render_k2(c, add_generation_prompt, 1); break;
    case PN_CHAT_K2_NOBOS:     render_k2(c, add_generation_prompt, 0); break;
    case PN_CHAT_MIMO:         render_mimo(c, add_generation_prompt); break;
    case PN_CHAT_GEMMA4:       render_gemma4(c, add_generation_prompt, 0); break;
    case PN_CHAT_GEMMA4_BOLT:  render_gemma4(c, add_generation_prompt, 1); break;
    case PN_CHAT_COHERE:       render_cohere(c, add_generation_prompt); break;
    case PN_CHAT_AION:         render_aion(c, add_generation_prompt); break;
    case PN_CHAT_LFM3:         render_lfm3(c, add_generation_prompt); break;
    case PN_CHAT_LING3:        render_ling3(c, add_generation_prompt); break;
    default: pn_die("chat template %u is not one this build knows", c->id);
    }
    return c->buf;
}

/* Where the latest user turn starts in the last render. After the first turn
 * everything before this is already in the KV cache, so the chat loop feeds
 * only the tail and a long conversation costs one turn of prefill rather than
 * all of them. */
const char *pn_chat_render_tail(pn_chat *c) {
    if (!c->buf) return "";
    const char *open = user_open(c->id), *last = c->buf;
    for (const char *p = c->buf; (p = strstr(p, open)) != NULL; p++) last = p;
    return last;
}
