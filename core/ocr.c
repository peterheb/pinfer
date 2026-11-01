/* An OCR file's tasks: the ocr.tasks metadata, read at load, the text a task
 * sends once a user's fields or question are filled into it, how long its
 * answer may run (pn_ocr_max_tokens) and how far a small page is enlarged
 * (pn_ocr_page_edge and pn_ocr_page_scale), each beside the measurements
 * behind it.
 *
 * An OCR fine-tune is driven by its card's prompts, one per job: Xiaomi-OCR-0's
 * card and demo give one for a page, for a region of plain text, a table or a
 * formula, for a form's fields and for a question about the page. The
 * converter writes them into the file (tools/pinfer_tools/gendefaults.py), so
 * the command line's --task and a client of /v1/models offer them by name
 * instead of asking a user to retype them. A task also says what it reads, a
 * page or a region of one, and what it writes (core/ocr.h), which is how a
 * client draws the answer. A card can ask for a page with no words at all:
 * LightOnOCR-3's transcription is the picture sent alone, a task whose prompt
 * is empty.
 *
 * The metadata is file-derived input (docs/MEMORY_SAFETY.md): strict JSON,
 * every value a string and every string bounded, a key, an id and an input,
 * out or slot each a name, and anything malformed a load error rather than a
 * task quietly dropped. What is not malformed but new, a key or a name this
 * build has no meaning for, is a newer pinfer's task: that one is left out,
 * with a line at load naming it (core/model.c), and the rest still run.
 */
#include "ocr.h"

#include "chat_tools.h"   /* pn_str, pn_dumps_str */
#include "json.h"
#include "pinfer.h"       /* pn_die, pn_size_mul */

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A prompt or a bare prompt, in bytes. The longest a card gives, OvisOCR3's
 * prompts/document_structured.txt, is 1110 (Xiaomi-OCR-0's page prompt 309). */
#define PROMPT_MAX 8192

/* A task's keys, the 7 this build knows and any a newer one adds. It bounds
 * the search for a repeated key, which compares every pair. */
#define KEYS_MAX 32

static const char *const INPUTS[] = { "page", "region" };
static const char *const OUTS[]   = { "markdown", "text", "table", "latex", "json",
                                      "blocks", "layout" };
static const char *const SLOTS[]  = { NULL, "fields", "question" };
static const char *const MARKS[]  = { NULL, "{fields}", "{question}" };   /* where a slot goes */

static const char *const KEYS[] = { "id", "label", "input", "out", "prompt", "slot", "bare" };
enum { K_ID, K_LABEL, K_INPUT, K_OUT, K_PROMPT, K_SLOT, K_BARE, N_KEYS };

#define COUNT(a) ((int)(sizeof a / sizeof *a))

static int fail(char *why, size_t why_n, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, why_n, fmt, ap);
    va_end(ap);
    return -1;
}

static int lookup(const char *s, const char *const *names, int n) {
    for (int i = 0; i < n; i++)
        if (names[i] && !strcmp(s, names[i])) return i;
    return -1;
}

/* 1 when s holds nothing a terminal acts on: no C0 control (tab and newline
 * allowed where `nl`), no DEL, and no C1 control, U+0080 to U+009F, which is
 * C2 80 to C2 9F in the UTF-8 that pn_json_check has already proven. */
static int plain(const char *s, int nl) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p < 0x20 && !(nl && (*p == '\t' || *p == '\n'))) return 0;
        if (*p == 0x7f || (*p == 0xc2 && p[1] >= 0x80 && p[1] <= 0x9f)) return 0;
    }
    return 1;
}

/* A prompt, at least `least` bytes: 0 for a task's prompt, which a task with
 * no slot may leave empty to send the picture alone (a slot's prompt holds
 * its mark), and 1 for a bare prompt, which stands in for a filled slot. */
static int text_ok(const char *s, size_t least) {
    size_t n = strlen(s);
    return n >= least && n <= PROMPT_MAX && plain(s, 1);
}

static char *dup(const char *s) {
    char *p = strdup(s);
    if (!p) pn_die("out of memory");
    return p;
}

/* A key, an id, or an input, out or slot: 1 to PN_OCR_ID - 1 of a-z, 0-9, _
 * and -. A newer pinfer's names take this form too, so a name this build
 * does not know is a newer task's, and anything else is malformed. Either
 * way a name is safe to print. */
static int is_name(const char *s) {
    size_t n = strlen(s);
    return n && n < PN_OCR_ID && strspn(s, "abcdefghijklmnopqrstuvwxyz0123456789_-") == n;
}

#define NAME_RULE "1 to %d of a-z, 0-9, _ and -"      /* is_name's rule, as a refusal says it */

/* An input, out or slot, `key` saying which: its index in names; or -1 for
 * a name this build does not know, kept in `unknown` when nothing is there
 * yet; or -2 for one that is no name. */
static int value(const char *key, const char *s, const char *const *names, int count,
                 char *unknown, size_t unknown_n) {
    int i = lookup(s, names, count);
    if (i >= 0) return i;
    if (!is_name(s)) return -2;
    if (!*unknown) snprintf(unknown, unknown_n, "%s \"%s\"", key, s);
    return -1;
}

/* an id a task before this one has, kept or left out */
static int taken(const pn_ocr *o, const char *id) {
    for (int i = 0; i < o->n_left; i++)
        if (!strcmp(o->left[i].id, id)) return 1;
    return pn_ocr_find(o, id) != NULL;
}

/* One task, checked whole before it counts: kept in o->t, or left out in
 * o->left when it is well formed and names what this build does not know;
 * -1 with `why` when it is malformed, in whatever part. */
static int task(pn_json_doc *d, pn_json_node *v, pn_ocr *o, char *why, size_t why_n) {
    int n = o->n + o->n_left + 1;
    if (v->kind != PNJ_OBJ) return fail(why, why_n, "task %d is not an object", n);
    if (v->count > KEYS_MAX) return fail(why, why_n, "task %d has more than %d keys", n, KEYS_MAX);
    const char *s[N_KEYS] = { 0 };
    /* the first key, and the first input, out or slot, this build does not
     * know; the line names the value, which says what the task reads, writes
     * or asks, before the key */
    char key[40] = "", val[40] = "";
    for (int k = v->first; k >= 0; k = d->nodes[k].next) {
        pn_json_node *m = &d->nodes[k];
        if (!is_name(m->key))
            return fail(why, why_n, "task %d: a key is " NAME_RULE, n, PN_OCR_ID - 1);
        for (int j = v->first; j != k; j = d->nodes[j].next)
            if (!strcmp(d->nodes[j].key, m->key))
                return fail(why, why_n, "task %d: key \"%s\" is repeated", n, m->key);
        if (m->kind != PNJ_STR) return fail(why, why_n, "task %d: %s is not a string", n, m->key);
        int i = lookup(m->key, KEYS, N_KEYS);
        if (i >= 0) s[i] = m->v.str;
        else if (!*key) snprintf(key, sizeof key, "key \"%s\"", m->key);
    }
    for (int i = K_ID; i <= K_PROMPT; i++)
        if (!s[i]) return fail(why, why_n, "task %d has no %s", n, KEYS[i]);

    pn_ocr_task *t = &o->t[o->n];
    if (!is_name(s[K_ID]))
        return fail(why, why_n, "task %d: an id is " NAME_RULE, n, PN_OCR_ID - 1);
    if (taken(o, s[K_ID])) return fail(why, why_n, "task %d: id \"%s\" is taken", n, s[K_ID]);
    size_t len = strlen(s[K_LABEL]);
    if (!len || len >= sizeof t->label || !plain(s[K_LABEL], 0))
        return fail(why, why_n, "task %d: a label is 1 to %d bytes and no control characters", n,
                    (int)sizeof t->label - 1);
    if ((t->input = value("input", s[K_INPUT], INPUTS, COUNT(INPUTS), val, sizeof val)) == -2)
        return fail(why, why_n, "task %d: input is page, region or a newer name, " NAME_RULE, n,
                    PN_OCR_ID - 1);
    if ((t->out = value("out", s[K_OUT], OUTS, COUNT(OUTS), val, sizeof val)) == -2)
        return fail(why, why_n, "task %d: out is markdown, text, table, latex, json, blocks, "
                    "layout or a newer name, " NAME_RULE, n, PN_OCR_ID - 1);
    t->slot = PN_OCR_NO_SLOT;
    if (s[K_SLOT]
        && (t->slot = value("slot", s[K_SLOT], SLOTS, COUNT(SLOTS), val, sizeof val)) == -2)
        return fail(why, why_n, "task %d: slot is fields, question or a newer name, " NAME_RULE, n,
                    PN_OCR_ID - 1);
    if (!text_ok(s[K_PROMPT], 0))
        return fail(why, why_n, "task %d: a prompt is at most %d bytes and no control "
                    "characters but tab and newline", n, PROMPT_MAX);
    if (s[K_BARE] && !text_ok(s[K_BARE], 1))
        return fail(why, why_n, "task %d: a bare prompt is 1 to %d bytes and no control "
                    "characters but tab and newline", n, PROMPT_MAX);
    /* a slot this build does not know has a mark it cannot look for */
    if (t->slot > 0 && !strstr(s[K_PROMPT], MARKS[t->slot]))
        return fail(why, why_n, "task %d: its prompt has no %s for its slot", n, MARKS[t->slot]);
    if (s[K_BARE] && t->slot == PN_OCR_NO_SLOT)
        return fail(why, why_n, "task %d: a bare prompt is for a task with a slot", n);

    if (*val || *key) {
        pn_ocr_left *l = &o->left[o->n_left++];
        memcpy(l->id, s[K_ID], strlen(s[K_ID]) + 1);
        snprintf(l->why, sizeof l->why, "%s needs a newer pinfer", *val ? val : key);
        return 0;
    }
    memcpy(t->id, s[K_ID], strlen(s[K_ID]) + 1);
    memcpy(t->label, s[K_LABEL], strlen(s[K_LABEL]) + 1);
    t->prompt = dup(s[K_PROMPT]);
    t->bare = s[K_BARE] ? dup(s[K_BARE]) : NULL;
    o->n++;
    return 0;
}

int pn_ocr_parse(const char *json, pn_ocr *o, char *why, size_t why_n) {
    memset(o, 0, sizeof *o);
    size_t len = strlen(json);
    /* strict JSON: the list, a task, and nothing deeper */
    if (pn_json_check(json, len, 2, why, why_n)) return -1;
    char *src = malloc(len + 1);
    if (!src) pn_die("out of memory");
    memcpy(src, json, len + 1);
    pn_json_doc d = {0};
    int rc = 0;
    pn_json_node *root = pn_json_parse(&d, src, 1) < 0 ? NULL : pn_json_root(&d);
    if (!root || root->kind != PNJ_ARR || root->count < 1 || root->count > PN_OCR_MAX)
        rc = fail(why, why_n, "not a list of 1 to %d tasks", PN_OCR_MAX);
    else
        for (int k = root->first; k >= 0 && !rc; k = d.nodes[k].next)
            rc = task(&d, &d.nodes[k], o, why, why_n);
    pn_json_free(&d);
    if (rc) pn_ocr_free(o);
    return rc;
}

void pn_ocr_free(pn_ocr *o) {
    for (int i = 0; i < o->n; i++) {
        free(o->t[i].prompt);
        free(o->t[i].bare);
    }
    memset(o, 0, sizeof *o);
}

const pn_ocr_task *pn_ocr_find(const pn_ocr *o, const char *id) {
    for (int i = 0; o && i < o->n; i++)
        if (!strcmp(o->t[i].id, id)) return &o->t[i];
    return NULL;
}

const char *pn_ocr_input_name(int input) { return input >= 0 && input < COUNT(INPUTS) ? INPUTS[input] : NULL; }
const char *pn_ocr_out_name(int out)     { return out >= 0 && out < COUNT(OUTS) ? OUTS[out] : NULL; }
const char *pn_ocr_slot_name(int slot)   { return slot >= 0 && slot < COUNT(SLOTS) ? SLOTS[slot] : NULL; }

const pn_ocr_task *pn_ocr_alone(const pn_ocr *o) {
    for (int i = 0; o && i < o->n; i++)
        if (!*o->t[i].prompt) return &o->t[i];
    return NULL;
}

const pn_ocr_task *pn_ocr_bare(const pn_ocr *o, const char *ask) {
    if (!ask) return pn_ocr_alone(o);
    for (int i = 0; o && i < o->n; i++)
        if (!strcmp(o->t[i].prompt, ask)) return &o->t[i];
    return NULL;
}

/* ------------------------------------------------------------ the cap -- */

/* A cap is what stops a runaway: a model starting a reference list over, or
 * writing one phrase again and again. Without one it stops at the end of the
 * context, 16384 positions for an OCR file (pn_ctx_default), which leaves
 * some 14,000 tokens after a page: over 15 minutes on a Pi 5 at the 14-15
 * tok/s README measured there.
 *
 * 6144, a Markdown page and every kind but a layout. On the bake-off's 210
 * olmOCR-bench pages (README) through the shipped q6_k files, each at its own
 * image budget (the answers are under ~/pinfer-models/tmp/ocr/set30/raw/,
 * xiaomi6-t2304, lighton6-t4096 and ovis6-t2304), the median document answer
 * is 903 to 936 tokens long, the longest are LightOnOCR-3's at 5,147 and
 * OvisOCR3's at 4,807, and Xiaomi-OCR-0's only answers past 6,000 are three
 * reference lists started over: two reached 6144, and one ended at 6,099 with
 * every reference written twice.
 *
 * 12288, a layout, which writes each block's box as well as its text. At
 * 6144, five layout answers on 40 OmniDocBench pages reached the cap. Read
 * again uncapped through the shipped q6_k files (2026-10-31, the five listed
 * in f4e1dcc's message), four ended on their own at 1,402 to 8,168 tokens:
 * the 8,168 was OvisOCR3 on a dense newspaper, and LightOnOCR-3's longest was
 * 7,313 on a puzzle grid. The fifth ran to the end of the context repeating a
 * phrase. 12288 is twice the Markdown cap, and half again the longest that
 * ended. */
int pn_ocr_max_tokens(const pn_ocr_task *t) {
    if (!t) return -1;
    return t->out == PN_OCR_BLOCKS || t->out == PN_OCR_LAYOUT ? 12288 : 6144;
}

/* ---------------------------------------------------------- the floor -- */

/* A page task enlarges a page under 2048 px on its long edge before its grid
 * is chosen: by 2048 / long, and by 4x at the most, the aspect kept. So a
 * page of 512 px or more gets the grid the same page at 2048 gets, and a
 * 256-px one that of 1024. The engine's resize takes the picture there once,
 * from the pixels sent (pn_image_read_size), and the file's image budget then
 * applies as it always does.
 *
 * Read at its own size a small page loses a lot, and the same pixels
 * enlarged lose almost nothing. On the bake-off's olmOCR-bench pages
 * (README), each shrunk to 1024 px on its long edge (Lanczos), "small", and
 * that copy enlarged back to the page's own size, 1706 to 2048 px with a
 * median of 2048 (bicubic, the processors' resample), "up", both read as
 * --task document through the shipped q6_k files at each one's own budget
 * and scored without the headers-and-footers tests against the original
 * pages, paired by page, the 70 ten from each test file (the pictures are
 * under ~/pinfer-models/tmp/ocr/small/, the answers under
 * ~/pinfer-models/tmp/ocr/set30/raw/, xiaomi6-small-t2304,
 * xiaomi6-up-t2304 and so on):
 *
 *                                   small    up   page   small - up      up - page
 *   Xiaomi-OCR-0, 2304, 210 pages    74.0  84.5  84.9   -10.5 (t 6.77)  -0.4 (t 1.21)
 *   OvisOCR3, 2304, 70 pages         65.6  82.6  83.3   -16.9 (t 4.13)  -0.7 (t 1.13)
 *   LightOnOCR-3, 4096, 70 pages     73.1  87.4  87.6   -14.4 (t 4.26)  -0.1 (t 0.34)
 *
 * The engine's own enlargement, one resample from the small page (this
 * rule), scores as "up" does: on the 70, Xiaomi-OCR-0 87.3 against 87.5 (t
 * 1.00) and LightOnOCR-3 87.2 against 87.4 (t 0.57), and a 2048-px page's
 * answer is the same byte for byte (5 pages, both files).
 *
 * Long tiny text loses most: 53.4 small and 93.7 up on Xiaomi-OCR-0. Small
 * pages run away more as well: 6 and 4 of OvisOCR3's and LightOnOCR-3's 70
 * small answers reach the 6144 cap, where their longest up answers end at
 * 3,931 and 4,720 tokens. The price is prefill: a median page's prompt is
 * 808 tokens small and 2340 up on Xiaomi-OCR-0, 750 and 2958 on
 * LightOnOCR-3.
 *
 * 2048 and not the whole budget: 2048 is what the trial measured, for all
 * three files, and the size olmOCR-bench renders its pages at. A 2048-px
 * page is past Xiaomi-OCR-0's and OvisOCR3's 2304 tokens, so for them the
 * two rules are one. LightOnOCR-3 reads a 2048-px page at its own size (a
 * median of 2958 tokens under its 4096), as its card renders pages, and
 * filling its budget would add some 1,100 tokens to every page, unmeasured.
 *
 * 4x and no more. The same 70 pages shrunk to 512 px (Lanczos), read at that
 * size, enlarged 2x and enlarged 4x (bicubic), each beforehand, as --task
 * document through Xiaomi-OCR-0's q6_k file at 2304 and scored as above (the
 * answers under ~/pinfer-models/tmp/ocr/set30/raw/, xiaomi6-s512as-t2304,
 * xiaomi6-s512x2-t2304 and xiaomi6-s512x4-t2304):
 *
 *     512 px   2x    4x   1024 px   page   4x - 2x        4x - 1024 px
 *      24.1   58.7  70.6    74.6    87.4   +11.9 (t 4.48)  -4.1 (t 1.34)
 *
 * 4x reads a 512-px page about as well as a 1024-px one reads at its own
 * size, and long tiny text gains most: 0.0 at 512 px, 27.1 at 2x, 66.1 at
 * 4x. The 512-px pages through the engine's own enlargement, this rule (at
 * 1c1ddcb, xiaomi6-floor4-t2304), score 70.6 as well, every test passed on
 * the same pages as with them enlarged beforehand and 36 of the 70 answers
 * the same byte for byte. A median page's prompt is 248 tokens at 512 px,
 * 808 at 2x and 2340 at 4x. One 4x answer of the 70 reached the 6144 cap,
 * both ways, on a page whose 512-px and 2x answers ran to 4,832 and 4,943
 * tokens. Past 4x nothing was measured, and the tokens keep growing while
 * the picture holds ever less:
 * under Xiaomi-OCR-0's 2304, a 181 x 256 page, A4 at 256 px, is 70 tokens
 * at its own size and 736 at 4x, and would be 2280 taken to 2048; a 150 x
 * 100 picture is 70 at its own size and 228 at 4x, and would be 2262
 * (core/resize.c's grid, as tests/ocrcheck.c builds it).
 *
 * Words of the client's own gain from it too, which is why one picture sent
 * with them is the file's own task (pn_ocr_turn): with "Convert this page
 * to Markdown." in place of the card's prompt, the 70 pages at 512 px score
 * 20.1 at their own size and 33.8 enlarged 4x (+13.7, t 3.81; at bfc3d29,
 * xiaomi6-own512as-t2304 and xiaomi6-own512x4-t2304), and 7 of the 70
 * answers at their own size reach the 6144 cap where none enlarged do. The
 * card's prompt, which --task sends, reads the same pages far better
 * enlarged, at 70.6.
 *
 * A region is read at its own size: nothing was measured for one. */
uint32_t pn_ocr_page_edge(const pn_ocr_task *t) {
    return t && t->input == PN_OCR_PAGE ? 2048 : 0;
}
uint32_t pn_ocr_page_scale(const pn_ocr_task *t) {
    return t && t->input == PN_OCR_PAGE ? 4 : 0;
}

const pn_ocr_task *pn_ocr_asked(const pn_ocr *o, pn_json_doc *d, pn_json_node *msgs,
                                const char *image_prompt) {
    if (!o || !msgs || msgs->kind != PNJ_ARR) return NULL;
    pn_json_node *turn = NULL;
    for (int i = msgs->first; i >= 0; i = d->nodes[i].next) {
        /* a message with no role is a user's, as serve reads it */
        const char *role = pn_json_str(d, &d->nodes[i], "role", "user");
        if (!strcmp(role, "system")) continue;
        if (strcmp(role, "user") || turn) return NULL;        /* a conversation */
        turn = &d->nodes[i];
    }
    pn_json_node *c = pn_json_get(d, turn, "content");
    if (!c || c->kind != PNJ_ARR) return NULL;              /* text alone */
    int pictures = 0;
    for (int j = c->first; j >= 0; j = d->nodes[j].next) {
        pn_json_node *part = &d->nodes[j];
        /* a picture as pn_chat_content tells one */
        if (!strcmp(pn_json_str(d, part, "type", ""), "image_url") || pn_json_get(d, part, "image_url"))
            pictures++;
    }
    return pn_ocr_turn(o, pictures, image_prompt);
}

const pn_ocr_task *pn_ocr_turn(const pn_ocr *o, int pictures, const char *image_prompt) {
    return pictures == 1 ? pn_ocr_bare(o, image_prompt) : NULL;
}

int pn_ocr_request(const pn_ocr *o, const char *name, pn_json_doc *d, pn_json_node *root,
                   const char *image_prompt, const pn_ocr_task **t, char *why, size_t why_n) {
    pn_json_node *v = pn_json_get(d, root, "task");
    *t = NULL;
    if (!v || v->kind == PNJ_NULL) {             /* null names none, as for tool_choice */
        *t = pn_ocr_asked(o, d, pn_json_get(d, root, "messages"), image_prompt);
        return 0;
    }
    if (v->kind != PNJ_STR) {
        snprintf(why, why_n, "task must be a string, the id of one of %s's OCR tasks", name);
        return -1;
    }
    if ((*t = pn_ocr_find(o, v->v.str))) return 0;
    /* the id is the client's: said back where it is a name (is_name), which
     * is safe to print, and not otherwise */
    const char *id = is_name(v->v.str) ? v->v.str : "by that name";
    if (!o || !o->n) {
        snprintf(why, why_n, "%s has no OCR task this pinfer knows, so no task %s", name, id);
        return -1;
    }
    /* the ids, as --task lists the tasks for an id the file lacks */
    size_t k = (size_t)snprintf(why, why_n, "%s has no task %s; its tasks are", name, id);
    for (int i = 0; i < o->n && k < why_n; i++)
        k += (size_t)snprintf(why + k, why_n - k, "%s %s", i ? "," : "", o->t[i].id);
    return -1;
}

/* ------------------------------------------------------------- a slot -- */

/* JavaScript's /^[ \t\n\v\f\r]+|[ \t\n\v\f\r]+$/, which is how the web page
 * trims: ASCII only, so the two fill a slot byte for byte. */
static int ws(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

/* The length of the separator between two field names at e, or 0. */
static size_t sep_at(const char *e) {
    if (*e == ',' || *e == '\n') return 1;
    return strncmp(e, "\xef\xbc\x8c", 3) ? 0 : 3;     /* U+FF0C, the fullwidth comma */
}

/* The names of a fields slot as the schema Xiaomi-OCR-0's card writes:
 * json.dumps({name: "", ...}, ensure_ascii=False, indent=4). The number of
 * names written, 0 when none is left once the empty and the repeated ones
 * are dropped. */
static size_t schema(pn_str *s, const char *text) {
    size_t len = strlen(text);
    char *buf = dup(text);
    /* a name is a byte and a separator at the least */
    char **name = malloc(pn_size_mul(len / 2 + 1, sizeof *name, "fields"));
    if (!name) pn_die("out of memory");
    size_t n = 0;
    for (char *p = buf;;) {
        char *e = p;
        size_t k = 0;
        while (*e && !(k = sep_at(e))) e++;
        int last = !*e;
        *e = 0;
        while (ws(*p)) p++;
        for (char *q = e; q > p && ws(q[-1]); q--) q[-1] = 0;
        size_t i = 0;
        while (i < n && strcmp(name[i], p)) i++;
        if (*p && i == n) name[n++] = p;
        if (last) break;
        p = e + k;
    }
    for (size_t i = 0; i < n; i++) {
        pn_str_puts(s, i ? ",\n    " : "{\n    ");
        pn_dumps_str(s, name[i]);
        pn_str_puts(s, ": \"\"");
    }
    if (n) pn_str_puts(s, "\n}");
    free(name);
    free(buf);
    return n;
}

/* prompt with every `mark` in it replaced by with[0, with_n) */
static char *fill(const char *prompt, const char *mark, const char *with, size_t with_n) {
    pn_str s = {0};
    size_t m = strlen(mark);
    for (const char *p = prompt;;) {
        const char *q = strstr(p, mark);
        if (!q) { pn_str_puts(&s, p); break; }
        pn_str_put(&s, p, (size_t)(q - p));
        pn_str_put(&s, with, with_n);
        p = q + m;
    }
    return s.p;
}

char *pn_ocr_prompt(const pn_ocr_task *t, const char *text, char *why, size_t why_n) {
    const char *a = text ? text : "", *b = a + strlen(a);
    while (ws(*a)) a++;
    while (b > a && ws(b[-1])) b--;
    if (!t->slot) {
        if (a < b) {
            fail(why, why_n, "the %s task takes no text: it sends %s", t->id,
                 *t->prompt ? "the card's prompt" : "the picture alone");
            return NULL;
        }
        return dup(t->prompt);
    }
    pn_str with = {0};
    if (t->slot == PN_OCR_FIELDS) schema(&with, a);
    else if (a < b) pn_str_put(&with, a, (size_t)(b - a));
    if (!with.n && t->bare) return dup(t->bare);
    if (!with.n) {
        fail(why, why_n, "the %s task needs %s", t->id,
             t->slot == PN_OCR_FIELDS ? "the names of the fields to read" : "a question");
        return NULL;
    }
    char *p = fill(t->prompt, MARKS[t->slot], with.p, with.n);
    pn_str_free(&with);
    return p;
}
