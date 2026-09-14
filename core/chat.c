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

#include <stdlib.h>
#include <string.h>

#define IM_START "<|im_start|>"
#define IM_END   "<|im_end|>"
/* Spark writes its scaffolding with fullwidth vertical bars, which are three
 * bytes each; spelled out here so the literal is greppable. */
#define SPARK_SOS "<\xef\xbd\x9c" "start\xe2\x96\x81of\xe2\x96\x81sentence" "\xef\xbd\x9c" ">"
#define SPARK_EOS "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence" "\xef\xbd\x9c" ">"

typedef struct { char *role, *content; } msg;

struct pn_chat {
    uint32_t id;
    msg   *msgs;
    int    n, cap;
    char  *buf;
    size_t buf_len, buf_cap;
    int    thinking;
};

pn_chat *pn_chat_new(uint32_t chat_id) {
    pn_chat *c = pn_alloc(sizeof *c);
    c->id = chat_id;
    return c;
}

void pn_chat_free(pn_chat *c) {
    if (!c) return;
    pn_chat_reset(c);
    free(c->msgs); free(c->buf); free(c);
}

void pn_chat_reset(pn_chat *c) {
    for (int i = 0; i < c->n; i++) { free(c->msgs[i].role); free(c->msgs[i].content); }
    c->n = 0;
}

void pn_chat_add(pn_chat *c, const char *role, const char *content) {
    if (c->n == c->cap) {
        c->cap = c->cap ? c->cap * 2 : 8;
        c->msgs = realloc(c->msgs, (size_t)c->cap * sizeof(msg));
    }
    c->msgs[c->n].role = strdup(role);
    c->msgs[c->n].content = strdup(content);
    c->n++;
}

void pn_chat_set_thinking(pn_chat *c, int on) { c->thinking = on; }
int  pn_chat_thinking(const pn_chat *c) { return c->thinking; }

static void app(pn_chat *c, const char *s) {
    size_t n = strlen(s);
    while (c->buf_len + n + 1 > c->buf_cap) {
        c->buf_cap = c->buf_cap ? c->buf_cap * 2 : 4096;
        c->buf = realloc(c->buf, c->buf_cap);
    }
    memcpy(c->buf + c->buf_len, s, n);
    c->buf_len += n;
    c->buf[c->buf_len] = 0;
}

/* one "<|im_start|>{role}\n{content}<|im_end|>\n" turn */
static void app_turn(pn_chat *c, const char *role, const char *content) {
    app(c, IM_START); app(c, role); app(c, "\n");
    app(c, content);
    app(c, IM_END); app(c, "\n");
}

static const char *lead_system(pn_chat *c) {
    return (c->n > 0 && !strcmp(c->msgs[0].role, "system")) ? c->msgs[0].content : NULL;
}

/* --------------------------------------------------- chatml + thinking -- */
/*
 * ChatML with a reasoning block, as MiniCPM5 writes it. Two details are easy
 * to get wrong and both change the output:
 *
 *   - <s> comes from the template itself, because HuggingFace tokenizes a
 *     rendered template with add_special_tokens=False. Adding it twice is a
 *     different prompt.
 *   - With thinking off the template still emits an *empty, closed* think
 *     block before the answer rather than omitting it. The model was trained
 *     that way and dropping the block costs answer quality.
 */
static void render_chatml_think(pn_chat *c, int gen) {
    app(c, "<s>");
    const char *sys = lead_system(c);
    if (sys) app_turn(c, "system", sys);
    for (int i = 0; i < c->n; i++) {
        const char *r = c->msgs[i].role, *m = c->msgs[i].content;
        if (!strcmp(r, "system") && i == 0) continue;
        if (!strcmp(r, "assistant")) {
            app(c, IM_START "assistant\n");
            /* a transcript that already carries a think block is passed
             * through; one that does not gets the empty pair */
            if (strstr(m, "<think>") || strstr(m, "</think>")) app(c, m);
            else { app(c, "<think>\n\n</think>\n\n"); app(c, m); }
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

/* ---------------------------------------------------------------- spark -- */
/* Spark-X2.5: no ChatML at all, a default system prompt that is part of the
 * template rather than of the application, and a </think> that closes an
 * empty reasoning block when thinking is off. */
static void render_spark(pn_chat *c, int gen) {
    app(c, SPARK_SOS "<|System|>\nyou are a helpful assistant.");
    const char *sys = lead_system(c);
    if (sys) { app(c, "\n\n"); app(c, sys); }
    app(c, SPARK_EOS);
    for (int i = 0; i < c->n; i++) {
        const char *r = c->msgs[i].role, *m = c->msgs[i].content;
        if (!strcmp(r, "system")) {
            if (i == 0) continue;            /* consumed by the block above */
            app(c, SPARK_SOS "<|System|>\n"); app(c, m); app(c, SPARK_EOS);
        } else if (!strcmp(r, "assistant")) {
            app(c, SPARK_SOS "<|Bot|></think>"); app(c, m); app(c, SPARK_EOS);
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
/* LFM2 is ChatML behind a <|startoftext|>, with one twist: a system turn is
 * emitted only when there is one, and it is lifted out of the message list
 * rather than rendered in place. Tool calls are part of the same template and
 * are deliberately left out here. */
static void render_lfm2(pn_chat *c, int gen) {
    app(c, "<|startoftext|>");
    const char *sys = lead_system(c);
    if (sys && *sys) app_turn(c, "system", sys);
    for (int i = 0; i < c->n; i++) {
        if (i == 0 && sys) continue;
        app_turn(c, c->msgs[i].role, c->msgs[i].content);
    }
    if (gen) app(c, IM_START "assistant\n");
}

/* --------------------------------------------------------------- llama3 -- */
static void render_llama3(pn_chat *c, int gen) {
    app(c, "<|begin_of_text|>");
    for (int i = 0; i < c->n; i++) {
        app(c, "<|start_header_id|>"); app(c, c->msgs[i].role);
        app(c, "<|end_header_id|>\n\n");
        app(c, c->msgs[i].content);
        app(c, "<|eot_id|>");
    }
    if (gen) app(c, "<|start_header_id|>assistant<|end_header_id|>\n\n");
}

/* ------------------------------------------------------------ dispatch -- */

static const char *user_open(uint32_t id) {
    switch (id) {
    case PN_CHAT_SPARK:  return SPARK_SOS "<|User|>";
    case PN_CHAT_LLAMA3: return "<|start_header_id|>user<|end_header_id|>";
    default:             return IM_START "user";
    }
}

const char *pn_chat_name(uint32_t chat_id) {
    switch (chat_id) {
    case PN_CHAT_CHATML_THINK: return "chatml+think";
    case PN_CHAT_SPARK:        return "spark";
    case PN_CHAT_CHATML:       return "chatml";
    case PN_CHAT_LFM2:         return "lfm2";
    case PN_CHAT_LLAMA3:       return "llama3";
    default:                   return "?";
    }
}

const char *pn_chat_render(pn_chat *c, int add_generation_prompt) {
    c->buf_len = 0;
    if (c->buf) c->buf[0] = 0;
    switch (c->id) {
    case PN_CHAT_CHATML_THINK: render_chatml_think(c, add_generation_prompt); break;
    case PN_CHAT_SPARK:        render_spark(c, add_generation_prompt); break;
    case PN_CHAT_CHATML:       render_chatml(c, add_generation_prompt); break;
    case PN_CHAT_LFM2:         render_lfm2(c, add_generation_prompt); break;
    case PN_CHAT_LLAMA3:       render_llama3(c, add_generation_prompt); break;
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
