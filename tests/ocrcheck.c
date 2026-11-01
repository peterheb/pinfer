/* core/ocr.c with no model: the ocr.tasks parser against malformed lists,
 * and every truncation and random mutations of each OCR file's own list
 * (Xiaomi-OCR-0's, LightOnOCR-3's, OvisOCR3's); a newer pinfer's tasks, each
 * kind of name this build does not know left out with the rest kept, and
 * malformed beside one still refused; then the text each kind of
 * task sends: nothing for a task that sends the picture alone, a card's
 * prompt as it stands, braces and all, and a slot filled as Xiaomi-OCR-0's
 * demo fills it (demo/server.py's build_task_prompt and the MCP server's
 * _schema_prompt: json.dumps(..., ensure_ascii=False, indent=4), whose output
 * for each case below was taken from Python 3); the task a picture sent with
 * no text runs, whose out decides how a terminal shows it; each kind's cap
 * on an answer, and the task a request to serve asks for, whose cap its
 * answer gets when it names none: the one it names, "task", and else its
 * one turn's, the file's own task for one picture whatever its text, which
 * is what the command line makes of the same prompt and picture; and last
 * the floor, which requests
 * enlarge a small page, toward 2048 px by 4x at the most, and the grid that
 * gives under each file's budget.
 *
 *     ./tests/ocrcheck
 *
 * It links ocr.c, json.c and chat_tools.c, and resize.c for the grid, with
 * the engine calls they make stubbed, so `make check-md-sanitize` builds the
 * same under AddressSanitizer and UndefinedBehaviorSanitizer. */
#include "ocr.h"
#include "chat_tools.h"   /* pn_str, pn_dumps_str: OvisOCR3's list, as json.dumps writes it */
#include "json.h"         /* a request's messages, for pn_ocr_asked */
#include "vision.h"       /* pn_image_read_size and pn_smart_resize, core/resize.c's */

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define COUNT_OF(a) ((int)(sizeof a / sizeof *a))

static int g_bad = 0, g_n = 0;

/* ------------------------------------------------------------- stubs -- */

void pn_die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "ocrcheck: pn_die: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}
size_t pn_size_add(size_t a, size_t b, const char *what) {
    if (a > (size_t)-1 - b) pn_die("%s: size overflow", what);
    return a + b;
}
size_t pn_size_mul(size_t a, size_t b, const char *what) {
    if (b && a > (size_t)-1 / b) pn_die("%s: size overflow", what);
    return a * b;
}
/* what resize.c's resize, which nothing here calls, would ask of the engine */
void *pn_alloc(size_t n) {
    void *p = calloc(1, n ? n : 1);
    if (!p) pn_die("out of memory");
    return p;
}
void pn_parallel_for(uint32_t n, uint32_t work, void (*fn)(void *, uint32_t, uint32_t), void *ud) {
    (void)work;
    if (n) fn(ud, 0, n);
}

/* ------------------------------------------------------- the lists -- */

/* Xiaomi-OCR-0's Document prompt, which its file also carries as image.prompt
 * (gendefaults.py, XIAOMI_DOC); nothing in it is a character JSON escapes, so
 * the list below spells it the same */
#define XIAOMI_DOC "Extract all information from the main body of the document image and represent it " \
    "in markdown format, ignoring headers and footers. Tables should be expressed in OTSL format, " \
    "formulas in the document should be represented using LATEX format, and the parsing should be " \
    "organized according to the reading order."

/* Xiaomi-OCR-0's six, as gendefaults.py writes them */
static const char XIAOMI[] =
    "[{\"id\":\"document\",\"label\":\"Document\",\"input\":\"page\",\"out\":\"markdown\","
    "\"prompt\":\"" XIAOMI_DOC "\"},"
    "{\"id\":\"text\",\"label\":\"Text\",\"input\":\"region\",\"out\":\"text\","
    "\"prompt\":\"Extract the text in the image.\"},"
    "{\"id\":\"table\",\"label\":\"Table\",\"input\":\"region\",\"out\":\"table\","
    "\"prompt\":\"Parse the table in the image into OTSL.\"},"
    "{\"id\":\"formula\",\"label\":\"Formula\",\"input\":\"region\",\"out\":\"latex\","
    "\"prompt\":\"Identify the formula in the image and represent it using LATEX format.\"},"
    "{\"id\":\"kie\",\"label\":\"Key information\",\"input\":\"page\",\"out\":\"json\",\"slot\":\"fields\","
    "\"prompt\":\"Extract key information in the image\\n\\nPlease output the key information in JSON "
    "format according to the following schema:\\n{fields}\","
    "\"bare\":\"Extract the key information from the document image as a JSON object. Use concise "
    "field names. Return JSON only; use an empty string for missing values.\"},"
    "{\"id\":\"ask\",\"label\":\"Ask\",\"input\":\"page\",\"out\":\"text\",\"slot\":\"question\","
    "\"prompt\":\"{question}\\nAnswer the question using a single word or phrase.\"}]";

/* LightOnOCR-3's two, as gendefaults.py writes them: the Document task's
 * prompt is empty, the picture alone, and Layout's is the one word its card
 * gives for boxes */
static const char LIGHTON[] =
    "[{\"id\":\"document\",\"label\":\"Document\",\"input\":\"page\",\"out\":\"markdown\","
    "\"prompt\":\"\"},"
    "{\"id\":\"layout\",\"label\":\"Layout\",\"input\":\"page\",\"out\":\"blocks\","
    "\"prompt\":\"grounding\"}]";

/* OvisOCR3's three prompts, each its card's prompts/document_<mode>.txt
 * byte for byte, as gendefaults.py has them: no newline at the end, and
 * braces that are not a slot */
static const char OVIS_MARKDOWN[] =
    "Extract all readable content from the image in natural human reading order and "
    "output the result as a single Markdown document. For charts or images, represent "
    "them using an HTML image tag: <img src=\"images/bbox_{left}_{top}_{right}_{bottom}.jpg\" />, "
    "where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). "
    "Format formulas as LaTeX. Format tables as HTML: <table>...</table>. Transcribe all "
    "other text as standard Markdown. Preserve the original text without translation or "
    "paraphrasing.";
static const char OVIS_STRUCTURED[] =
    "Analyze the document structure and extract text content. Return a single JSON array "
    "in natural reading order.\n"
    "\n"
    "Each element follows this schema:\n"
    "`{\"bbox\": [x_min, y_min, x_max, y_max], \"category\": \"string\", \"content\": \"string\"}`\n"
    "\n"
    "Rules:\n"
    "1. The bbox coordinates are integers scaled to [0, 1000).\n"
    "2. The category is exactly one of:\n"
    "[\"abstract\", \"algorithm\", \"aside_text\", \"chart\", \"content\", \"display_formula\", "
    "\"doc_title\", \"figure_title\", \"footer\", \"footer_image\", \"footnote\", "
    "\"formula_number\", \"header\", \"header_image\", \"image\", \"inline_formula\", \"number\", "
    "\"paragraph_title\", \"reference_content\", \"seal\", \"table\", \"text\", \"vertical_text\", "
    "\"vision_footnote\"].\n"
    "3. The content formatting depends on category:\n"
    "- For \"footer_image\", \"header_image\", \"image\", or \"chart\": write as an HTML image "
    "tag <img src=\"images/bbox_{x_min}_{y_min}_{x_max}_{y_max}.jpg\" />.\n"
    "- For \"display_formula\" or \"inline_formula\": write in LaTeX.\n"
    "- For \"table\": write as a standard HTML `<table>...</table>`.\n"
    "- Otherwise: write in Markdown.\n"
    "4. Output must be strictly valid JSON. Properly escape quotes and special "
    "characters inside content.";
static const char OVIS_LAYOUT[] =
    "Analyze the document structure and return a single JSON array in natural reading "
    "order.\n"
    "\n"
    "Each element follows this schema:\n"
    "`{\"bbox\": [x_min, y_min, x_max, y_max], \"category\": \"string\"}`\n"
    "\n"
    "Rules:\n"
    "1. The bbox coordinates are integers scaled to [0, 1000).\n"
    "2. The category is exactly one of:\n"
    "[\"abstract\", \"algorithm\", \"aside_text\", \"chart\", \"content\", \"display_formula\", "
    "\"doc_title\", \"figure_title\", \"footer\", \"footer_image\", \"footnote\", "
    "\"formula_number\", \"header\", \"header_image\", \"image\", \"inline_formula\", \"number\", "
    "\"paragraph_title\", \"reference_content\", \"seal\", \"table\", \"text\", \"vertical_text\", "
    "\"vision_footnote\"].";

/* OvisOCR3's three as gendefaults.py writes them, json.dumps(...,
 * ensure_ascii=False, separators=(",", ":")), whose string spelling
 * pn_dumps_str is (core/chat_tools.c). The caller frees it. */
static char *ovis_list(void) {
    static const char *const key[5] = { "id", "label", "input", "out", "prompt" };
    static const char *const row[3][5] = {
        { "document", "Document", "page", "markdown", OVIS_MARKDOWN },
        { "layout", "Layout", "page", "layout", OVIS_STRUCTURED },
        { "boxes", "Boxes only", "page", "layout", OVIS_LAYOUT },
    };
    pn_str s = {0};
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 5; k++) {
            pn_str_puts(&s, k ? "," : i ? "},{" : "[{");
            pn_dumps_str(&s, key[k]);
            pn_str_puts(&s, ":");
            pn_dumps_str(&s, row[i][k]);
        }
    pn_str_puts(&s, "}]");
    return s.p;
}

/* ------------------------------------------------------------ parsing -- */

/* json is refused with `want` in the reason, or with want NULL taken whole,
 * no task left out */
static void parse_case(const char *name, const char *json, const char *want) {
    pn_ocr o;
    char why[256] = "";
    int rc = pn_ocr_parse(json, &o, why, sizeof why);
    g_n++;
    if (want ? rc == 0 || !strstr(why, want) : rc != 0 || o.n_left) {
        g_bad++;
        printf("FAIL parse %s: rc %d, why \"%s\", %d left out\n", name, rc, why, o.n_left);
    }
    if (!rc) pn_ocr_free(&o);
}

static char *run_of(int c, size_t n) {
    char *s = malloc(n + 1);
    memset(s, c, n);
    s[n] = 0;
    return s;
}

/* a list of one task with this id, label and prompt, and `more` after them */
static char *one(const char *id, const char *label, const char *prompt, const char *more) {
    size_t n = strlen(id) + strlen(label) + strlen(prompt) + strlen(more) + 96;
    char *s = malloc(n);
    snprintf(s, n, "[{\"id\":\"%s\",\"label\":\"%s\",\"input\":\"page\",\"out\":\"text\","
                   "\"prompt\":\"%s\"%s}]", id, label, prompt, more);
    return s;
}

/* a list of one page task whose out is `out` */
static char *with_out(const char *out) {
    size_t n = strlen(out) + 96;
    char *s = malloc(n);
    snprintf(s, n, "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"%s\","
                   "\"prompt\":\"p\"}]", out);
    return s;
}

/* a list of n tasks, t0 to t<n-1>, each out `out` */
static char *list_with(int n, const char *out) {
    size_t cap = 8 + (size_t)n * (96 + strlen(out));
    char *s = malloc(cap);
    size_t at = (size_t)snprintf(s, cap, "[");
    for (int i = 0; i < n; i++)
        at += (size_t)snprintf(s + at, cap - at, "%s{\"id\":\"t%d\",\"label\":\"T\",\"input\":\"page\","
                               "\"out\":\"%s\",\"prompt\":\"p\"}", i ? "," : "", i, out);
    snprintf(s + at, cap - at, "]");
    return s;
}

static char *list_of(int n) { return list_with(n, "text"); }

static void case_free(const char *name, char *json, const char *want) {
    parse_case(name, json, want);
    free(json);
}

static int sane(const pn_ocr *o);

/* json is taken with `kept` tasks and one left out, task `id`, its reason
 * `want`: what the load line prints after the id */
static void left_case(const char *name, const char *json, int kept, const char *id, const char *want) {
    pn_ocr o;
    char why[256] = "";
    int rc = pn_ocr_parse(json, &o, why, sizeof why);
    g_n++;
    if (rc || o.n != kept || o.n_left != 1 || strcmp(o.left[0].id, id) || strcmp(o.left[0].why, want)
        || !sane(&o)) {
        g_bad++;
        printf("FAIL left out %s: rc %d \"%s\", %d kept, %d left out: \"%s\" \"%s\"\n", name, rc, why,
               o.n, o.n_left, o.n_left ? o.left[0].id : "", o.n_left ? o.left[0].why : "");
    }
    if (!rc) pn_ocr_free(&o);
}

static void left_free(const char *name, char *json, int kept, const char *id, const char *want) {
    left_case(name, json, kept, id, want);
    free(json);
}

/* s is not NULL and is `want` */
static int is(const char *s, const char *want) { return s && !strcmp(s, want); }

/* an id is 1 to 23 of a-z, 0-9, _ and - */
static int an_id(const char *s) {
    size_t n = strlen(s);
    return n && n < PN_OCR_ID && strspn(s, "abcdefghijklmnopqrstuvwxyz0123456789_-") == n;
}

/* what a parse that succeeded must hold, whatever it was given: among the
 * rest, a prompt that is empty only where there is no slot, a bare prompt
 * that never is, pn_ocr_alone naming the first empty prompt, and for each
 * task left out an id no other task has and a reason a terminal can print */
static int sane(const pn_ocr *o) {
    if (o->n < 0 || o->n_left < 0 || o->n + o->n_left < 1 || o->n + o->n_left > PN_OCR_MAX) return 0;
    const pn_ocr_task *alone = NULL;
    for (int i = 0; i < o->n; i++) {
        const pn_ocr_task *t = &o->t[i];
        if (!an_id(t->id)) return 0;
        if (!*t->label || !t->prompt || strlen(t->prompt) > 8192) return 0;
        if (!pn_ocr_input_name(t->input) || !pn_ocr_out_name(t->out)) return 0;
        if (t->slot < PN_OCR_NO_SLOT || t->slot > PN_OCR_QUESTION) return 0;
        if (t->slot && !strstr(t->prompt, t->slot == PN_OCR_FIELDS ? "{fields}" : "{question}")) return 0;
        if (t->bare && (!t->slot || !*t->bare || strlen(t->bare) > 8192)) return 0;
        if (pn_ocr_find(o, t->id) != t) return 0;
        if (!*t->prompt && !alone) alone = t;
    }
    for (int i = 0; i < o->n_left; i++) {
        const pn_ocr_left *l = &o->left[i];
        if (!an_id(l->id) || pn_ocr_find(o, l->id)) return 0;
        for (int j = 0; j < i; j++)
            if (!strcmp(o->left[j].id, l->id)) return 0;
        size_t n = strlen(l->why);
        if (n >= sizeof l->why || !strstr(l->why, "\" needs a newer pinfer")) return 0;
        for (size_t k = 0; k < n; k++)
            if (l->why[k] < 0x20 || l->why[k] > 0x7e) return 0;
    }
    return pn_ocr_alone(o) == alone;
}

/* Every truncation of a valid list is refused, and stays in bounds. Then
 * random mutations, a byte replaced by one JSON or a terminal cares about:
 * each parse either fails or holds what a parse promises. */
static void torture(const char *name, const char *json) {
    pn_ocr o;
    char why[256];
    size_t n = strlen(json);
    char *cut = malloc(n + 1);
    int taken = 0;
    for (size_t k = 0; k < n; k++) {
        memcpy(cut, json, k);
        cut[k] = 0;
        if (!pn_ocr_parse(cut, &o, why, sizeof why)) { taken++; pn_ocr_free(&o); }
    }
    g_n++;
    if (taken) { g_bad++; printf("FAIL %d truncations of %s were taken\n", taken, name); }

    static const unsigned char pick[] = { '"', ',', ':', '{', '}', '[', ']', '\\', ' ', 'a', 'Z', '0',
                                          0x1b, 0x7f, 0xc2, 0x9b, 0xef, 0x00, '\n', 'u' };
    unsigned seed = 12345;
    int insane = 0;
    for (int i = 0; i < 20000; i++) {
        memcpy(cut, json, n + 1);
        for (int j = 0; j < 1 + i % 3; j++) {
            seed = seed * 1103515245u + 12345u;
            size_t at = (seed >> 8) % n;
            seed = seed * 1103515245u + 12345u;
            cut[at] = (char)pick[(seed >> 8) % sizeof pick];
        }
        if (!pn_ocr_parse(cut, &o, why, sizeof why)) {
            if (!sane(&o)) insane++;
            pn_ocr_free(&o);
        }
    }
    g_n++;
    if (insane) { g_bad++; printf("FAIL %d mutations of %s parsed to tasks that break the promise\n", insane, name); }
    free(cut);
}

static void parsing(void) {
    pn_ocr o;
    char why[256];
    parse_case("Xiaomi's six", XIAOMI, NULL);
    if (pn_ocr_parse(XIAOMI, &o, why, sizeof why) || o.n != 6 || !sane(&o)
        || o.t[4].slot != PN_OCR_FIELDS || !o.t[4].bare || o.t[5].slot != PN_OCR_QUESTION
        || o.t[5].bare || o.t[1].input != PN_OCR_REGION || o.t[2].out != PN_OCR_TABLE
        || strcmp(o.t[4].label, "Key information") || pn_ocr_find(&o, "kie") != &o.t[4]
        || pn_ocr_find(&o, "nope") || pn_ocr_alone(&o)) {
        g_bad++;
        printf("FAIL Xiaomi's six read back wrong\n");
    }
    g_n++;
    pn_ocr_free(&o);

    parse_case("LightOn's two", LIGHTON, NULL);
    if (pn_ocr_parse(LIGHTON, &o, why, sizeof why) || o.n != 2 || !sane(&o)
        || *o.t[0].prompt || o.t[0].out != PN_OCR_MARKDOWN || o.t[0].slot || o.t[0].bare
        || pn_ocr_alone(&o) != &o.t[0] || strcmp(o.t[1].prompt, "grounding")
        || o.t[1].out != PN_OCR_BLOCKS || o.t[1].input != PN_OCR_PAGE
        || pn_ocr_find(&o, "layout") != &o.t[1]) {
        g_bad++;
        printf("FAIL LightOn's two read back wrong\n");
    }
    g_n++;
    pn_ocr_free(&o);

    char *ovis = ovis_list();
    parse_case("Ovis's three", ovis, NULL);
    if (pn_ocr_parse(ovis, &o, why, sizeof why) || o.n != 3 || !sane(&o) || pn_ocr_alone(&o)
        || o.t[0].out != PN_OCR_MARKDOWN || o.t[1].out != PN_OCR_LAYOUT
        || o.t[2].out != PN_OCR_LAYOUT || strcmp(o.t[0].prompt, OVIS_MARKDOWN)
        || strcmp(o.t[1].prompt, OVIS_STRUCTURED) || strcmp(o.t[2].prompt, OVIS_LAYOUT)
        || strcmp(o.t[2].label, "Boxes only") || o.t[1].slot || o.t[2].slot) {
        g_bad++;
        printf("FAIL Ovis's three read back wrong\n");
    }
    g_n++;
    pn_ocr_free(&o);

    /* Two tasks that send the picture alone are taken, and the first is the
     * one a picture with no text is (a page's beside a region's, say). */
    const char *two = "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"markdown\",\"prompt\":\"\"},"
                      "{\"id\":\"b\",\"label\":\"B\",\"input\":\"region\",\"out\":\"text\",\"prompt\":\"\"}]";
    if (pn_ocr_parse(two, &o, why, sizeof why) || o.n != 2 || !sane(&o) || pn_ocr_alone(&o) != &o.t[0]) {
        g_bad++;
        printf("FAIL two pictures alone: %s\n", why);
    }
    g_n++;
    pn_ocr_free(&o);

    parse_case("truncated", "[{\"id\":\"a\",\"label\":\"A\"", "invalid JSON");
    parse_case("not a list", "{}", "not a list of 1 to 16 tasks");
    parse_case("a string", "\"document\"", "not a list of 1 to 16 tasks");
    parse_case("empty", "[]", "not a list of 1 to 16 tasks");
    case_free("16 tasks", list_of(16), NULL);
    case_free("17 tasks", list_of(17), "not a list of 1 to 16 tasks");
    parse_case("a task that is a string", "[\"document\"]", "task 1 is not an object");
    parse_case("nested too deep", "[{\"id\":\"a\",\"label\":{\"en\":\"A\"},\"input\":\"page\","
               "\"out\":\"text\",\"prompt\":\"p\"}]", "nested");
    parse_case("no prompt", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"text\"}]",
               "task 1 has no prompt");
    parse_case("no id", "[{\"label\":\"A\",\"input\":\"page\",\"out\":\"text\",\"prompt\":\"p\"}]",
               "task 1 has no id");
    /* a key this build does not know is a newer pinfer's, which leaves the
     * task out (newer(), below); one repeated, or one that is no name, is
     * malformed */
    left_free("an unknown key", one("a", "A", "p", ",\"prompts\":\"q\""), 0, "a",
              "key \"prompts\" needs a newer pinfer");
    case_free("a repeated key", one("a", "A", "p", ",\"prompt\":\"q\""),
              "task 1: key \"prompt\" is repeated");
    case_free("a repeated empty prompt", one("a", "A", "", ",\"prompt\":\"\""),
              "task 1: key \"prompt\" is repeated");
    case_free("an unknown key with an escape in it", one("a", "A", "p", ",\"\\u001b[2J\":\"q\""),
              "task 1: a key is 1 to 23 of a-z, 0-9, _ and -");
    parse_case("a number for a label", "[{\"id\":\"a\",\"label\":1,\"input\":\"page\",\"out\":\"text\","
               "\"prompt\":\"p\"}]", "task 1: label is not a string");
    parse_case("a null prompt", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"text\","
               "\"prompt\":null}]", "task 1: prompt is not a string");
    left_case("input everywhere", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"everywhere\","
              "\"out\":\"text\",\"prompt\":\"p\"}]", 0, "a", "input \"everywhere\" needs a newer pinfer");

    /* the out kinds by their exact names, LightOnOCR-3's blocks and
     * OvisOCR3's layout among them; a name near one is a newer pinfer's
     * kind, and what is no name is malformed */
    static const char OUT_WHY[] = "task 1: out is markdown, text, table, latex, json, blocks, layout "
                                  "or a newer name, 1 to 23 of a-z, 0-9, _ and -";
    case_free("out blocks", with_out("blocks"), NULL);
    case_free("out layout", with_out("layout"), NULL);
    left_free("out html", with_out("html"), 0, "a", "out \"html\" needs a newer pinfer");
    case_free("out Blocks", with_out("Blocks"), OUT_WHY);
    left_free("out block", with_out("block"), 0, "a", "out \"block\" needs a newer pinfer");
    left_free("out layouts", with_out("layouts"), 0, "a", "out \"layouts\" needs a newer pinfer");
    case_free("out layout and a space", with_out("layout "), OUT_WHY);
    case_free("out empty", with_out(""), OUT_WHY);
    case_free("out blocks and a NUL", with_out("blocks\\u0000x"), "\\u0000");

    left_free("slot schema", one("a", "A", "{fields}", ",\"slot\":\"schema\""), 0, "a",
              "slot \"schema\" needs a newer pinfer");
    case_free("a question slot and no {question}", one("a", "A", "p", ",\"slot\":\"question\""),
              "task 1: its prompt has no {question} for its slot");
    case_free("a fields slot and no {fields}", one("a", "A", "{question}", ",\"slot\":\"fields\""),
              "task 1: its prompt has no {fields} for its slot");
    case_free("a bare prompt and no slot", one("a", "A", "p", ",\"bare\":\"q\""),
              "task 1: a bare prompt is for a task with a slot");
    case_free("an empty bare prompt", one("a", "A", "{question}", ",\"slot\":\"question\",\"bare\":\"\""),
              "task 1: a bare prompt is 1 to 8192 bytes");
    case_free("an escape in a bare prompt",
              one("a", "A", "{question}", ",\"slot\":\"question\",\"bare\":\"q\\u001b[2J\""),
              "task 1: a bare prompt is 1 to 8192 bytes");
    case_free("a capital in an id", one("Table", "A", "p", ""), "task 1: an id is 1 to 23 of a-z");
    case_free("a space in an id", one("a b", "A", "p", ""), "task 1: an id is 1 to 23 of a-z");
    case_free("an empty id", one("", "A", "p", ""), "task 1: an id is 1 to 23 of a-z");
    parse_case("one id twice", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"text\","
               "\"prompt\":\"p\"},{\"id\":\"a\",\"label\":\"B\",\"input\":\"page\",\"out\":\"text\","
               "\"prompt\":\"q\"}]", "task 2: id \"a\" is taken");
    case_free("an empty label", one("a", "", "p", ""), "task 1: a label is 1 to 47 bytes");
    case_free("an escape in a label", one("a", "A\\u001b[2J", "p", ""), "task 1: a label is 1 to 47 bytes");
    case_free("a tab in a label", one("a", "A\\tB", "p", ""), "task 1: a label is 1 to 47 bytes");
    case_free("DEL in a label", one("a", "A\\u007f", "p", ""), "task 1: a label is 1 to 47 bytes");
    case_free("a C1 control in a label", one("a", "A\\u009b2J", "p", ""), "task 1: a label is 1 to 47 bytes");
    case_free("U+00A0 in a label", one("a", "A\\u00a0B", "p", ""), NULL);
    case_free("CJK in a label", one("a", "\xe8\xa1\xa8\xe6\xa0\xbc", "p", ""), NULL);
    case_free("an escape in a prompt", one("a", "A", "p\\u001b[2J", ""),
              "task 1: a prompt is at most 8192 bytes");
    case_free("a carriage return in a prompt", one("a", "A", "p\\r", ""),
              "task 1: a prompt is at most 8192 bytes");
    case_free("a lone escape for a prompt", one("a", "A", "\\u001b", ""),
              "task 1: a prompt is at most 8192 bytes");
    case_free("a tab and a newline in a prompt", one("a", "A", "p\\tq\\nr", ""), NULL);

    /* An empty prompt is the picture alone, for a task with no slot; with
     * one, it has no place for the slot to go. */
    case_free("an empty prompt", one("a", "A", "", ""), NULL);
    case_free("an empty prompt with a fields slot", one("a", "A", "", ",\"slot\":\"fields\""),
              "task 1: its prompt has no {fields} for its slot");
    case_free("an empty prompt with a question slot and a bare prompt",
              one("a", "A", "", ",\"slot\":\"question\",\"bare\":\"q\""),
              "task 1: its prompt has no {question} for its slot");
    case_free("an empty prompt and a bare prompt", one("a", "A", "", ",\"bare\":\"q\""),
              "task 1: a bare prompt is for a task with a slot");
    case_free("a prompt of white space", one("a", "A", " \\n", ""), NULL);
    parse_case("a NUL in a prompt", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"text\","
               "\"prompt\":\"p\\u0000q\"}]", "\\u0000");
    parse_case("a NUL for a prompt", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"text\","
               "\"prompt\":\"\\u0000\"}]", "\\u0000");
    parse_case("a lone surrogate", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"text\","
               "\"prompt\":\"p\\ud800\"}]", "surrogate");
    parse_case("invalid UTF-8", "[{\"id\":\"a\",\"label\":\"A\xff\",\"input\":\"page\",\"out\":\"text\","
               "\"prompt\":\"p\"}]", "UTF-8");

    /* the bounds, at them and one past */
    char *s, *more = malloc(8300);
    case_free("an id of 23", one(s = run_of('a', 23), "A", "p", ""), NULL);
    free(s);
    case_free("an id of 24", one(s = run_of('a', 24), "A", "p", ""), "task 1: an id is 1 to 23");
    free(s);
    case_free("a label of 47", one("a", s = run_of('L', 47), "p", ""), NULL);
    free(s);
    case_free("a label of 48", one("a", s = run_of('L', 48), "p", ""), "task 1: a label is 1 to 47");
    free(s);
    case_free("a prompt of 8192", one("a", "A", s = run_of('p', 8192), ""), NULL);
    free(s);
    case_free("a prompt of 8193", one("a", "A", s = run_of('p', 8193), ""), "task 1: a prompt is at most 8192");
    free(s);
    snprintf(more, 8300, ",\"slot\":\"question\",\"bare\":\"%s\"", s = run_of('b', 8192));
    free(s);
    case_free("a bare prompt of 8192", one("a", "A", "{question}", more), NULL);
    snprintf(more, 8300, ",\"slot\":\"question\",\"bare\":\"%s\"", s = run_of('b', 8193));
    free(s);
    case_free("a bare prompt of 8193", one("a", "A", "{question}", more), "task 1: a bare prompt is 1 to 8192");
    free(more);

    torture("Xiaomi's six", XIAOMI);
    torture("LightOn's two", LIGHTON);
    torture("Ovis's three", ovis);
    free(ovis);
}

/* ------------------------------------------------------------- newer -- */

/* a task with `keys` keys: the five a task needs, then k5, k6, ... */
static char *with_keys(int keys) {
    pn_str s = {0};
    pn_str_puts(&s, "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"text\",\"prompt\":\"p\"");
    for (int i = 5; i < keys; i++) {
        char k[32];
        snprintf(k, sizeof k, ",\"k%d\":\"v\"", i);
        pn_str_puts(&s, k);
    }
    pn_str_puts(&s, "}]");
    return s.p;
}

/* A file a newer pinfer converted: its tasks this build knows, beside one
 * for each kind of name it does not, a key and an input, out and slot. */
static const char MIX[] =
    "[{\"id\":\"document\",\"label\":\"Document\",\"input\":\"page\",\"out\":\"markdown\","
    "\"prompt\":\"Read the page.\"},"
    "{\"id\":\"chart\",\"label\":\"Chart\",\"input\":\"page\",\"out\":\"chart\",\"prompt\":\"Read the chart.\"},"
    "{\"id\":\"kie\",\"label\":\"Key information\",\"input\":\"page\",\"out\":\"json\",\"slot\":\"fields\","
    "\"prompt\":\"Fields: {fields}\",\"bare\":\"Every field.\"},"
    "{\"id\":\"translate\",\"label\":\"Translate\",\"input\":\"page\",\"out\":\"markdown\",\"slot\":\"language\","
    "\"prompt\":\"Translate the page into {language}.\"},"
    "{\"id\":\"pages\",\"label\":\"Pages\",\"input\":\"pages\",\"out\":\"markdown\",\"prompt\":\"Read them.\"},"
    "{\"id\":\"table\",\"label\":\"Table\",\"input\":\"region\",\"out\":\"table\",\"prompt\":\"Parse the table.\","
    "\"max_tokens\":\"4096\"},"
    "{\"id\":\"formula\",\"label\":\"Formula\",\"input\":\"region\",\"out\":\"latex\",\"prompt\":\"\"}]";

/* A task that is well formed but names what this build does not know is a
 * newer pinfer's, and is left out with the first such name, the rest of the
 * file loading; one malformed anywhere, a task left out included, still
 * refuses the list (docs/MEMORY_SAFETY.md). */
static void newer(void) {
    pn_ocr o;
    char why[256];

    /* the mix: each kind left out, in order, and the rest whole */
    static const char *const left[][2] = {
        { "chart", "out \"chart\" needs a newer pinfer" },
        { "translate", "slot \"language\" needs a newer pinfer" },
        { "pages", "input \"pages\" needs a newer pinfer" },
        { "table", "key \"max_tokens\" needs a newer pinfer" },
    };
    int bad = pn_ocr_parse(MIX, &o, why, sizeof why) || o.n != 3 || o.n_left != 4 || !sane(&o);
    for (int i = 0; !bad && i < 4; i++)
        bad = strcmp(o.left[i].id, left[i][0]) || strcmp(o.left[i].why, left[i][1]) || pn_ocr_find(&o, left[i][0]);
    if (!bad) {
        const pn_ocr_task *kie = pn_ocr_find(&o, "kie");
        char *p = kie ? pn_ocr_prompt(kie, "date", why, sizeof why) : NULL;
        bad = strcmp(o.t[0].id, "document") || kie != &o.t[1] || strcmp(o.t[2].id, "formula")
              || kie->slot != PN_OCR_FIELDS || !kie->bare || strcmp(kie->bare, "Every field.")
              || pn_ocr_alone(&o) != &o.t[2] || pn_ocr_bare(&o, "Read the page.") != &o.t[0]
              || pn_ocr_max_tokens(kie) != 6144 || !p || strcmp(p, "Fields: {\n    \"date\": \"\"\n}");
        free(p);
    }
    g_n++;
    if (bad) { g_bad++; printf("FAIL the mix of known and newer tasks: %s, %d kept, %d left out\n", why, o.n, o.n_left); }
    pn_ocr_free(&o);
    torture("the mix", MIX);

    /* every task left out: the list is taken, with nothing in it to run, the
     * picture-alone task among the ones left out */
    const char *none = "[{\"id\":\"chart\",\"label\":\"Chart\",\"input\":\"page\",\"out\":\"chart\",\"prompt\":\"\"},"
                       "{\"id\":\"pages\",\"label\":\"Pages\",\"input\":\"pages\",\"out\":\"markdown\","
                       "\"prompt\":\"p\"}]";
    g_n++;
    if (pn_ocr_parse(none, &o, why, sizeof why) || o.n != 0 || o.n_left != 2 || !sane(&o)
        || pn_ocr_alone(&o) || pn_ocr_bare(&o, NULL) || pn_ocr_find(&o, "chart")
        || strcmp(o.left[0].why, "out \"chart\" needs a newer pinfer")
        || strcmp(o.left[1].why, "input \"pages\" needs a newer pinfer")) {
        g_bad++;
        printf("FAIL every task left out: %s, %d kept, %d left out\n", why, o.n, o.n_left);
    }
    pn_ocr_free(&o);
    char *all = list_with(16, "chart");
    g_n++;
    if (pn_ocr_parse(all, &o, why, sizeof why) || o.n != 0 || o.n_left != 16 || !sane(&o)
        || strcmp(o.left[15].id, "t15")) {
        g_bad++;
        printf("FAIL 16 tasks left out: %s, %d left out\n", why, o.n_left);
    }
    pn_ocr_free(&o);
    free(all);
    case_free("17 tasks left out", list_with(17, "chart"), "not a list of 1 to 16 tasks");

    /* the first thing a task names that this build does not know: a value
     * before a key, input before out before slot, the first key of two */
    left_case("a key, then an out", "[{\"id\":\"a\",\"colour\":\"red\",\"label\":\"A\",\"input\":\"page\","
              "\"out\":\"chart\",\"prompt\":\"p\"}]", 0, "a", "out \"chart\" needs a newer pinfer");
    left_case("an input and an out", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"pages\",\"out\":\"chart\","
              "\"prompt\":\"p\"}]", 0, "a", "input \"pages\" needs a newer pinfer");
    left_free("two keys", one("a", "A", "p", ",\"colour\":\"red\",\"size\":\"big\""), 0, "a",
              "key \"colour\" needs a newer pinfer");
    /* a slot this build does not know has no mark it can look for, nor a
     * rule for its bare prompt */
    left_free("a newer slot and an empty prompt", one("a", "A", "", ",\"slot\":\"language\""), 0, "a",
              "slot \"language\" needs a newer pinfer");
    left_free("a newer slot and a bare prompt", one("a", "A", "p", ",\"slot\":\"language\",\"bare\":\"q\""), 0, "a",
              "slot \"language\" needs a newer pinfer");
    /* the name's own bounds, at them and one past */
    char *s = run_of('k', 23), more[64], want[64];
    snprintf(more, sizeof more, ",\"%s\":\"v\"", s);
    snprintf(want, sizeof want, "key \"%s\" needs a newer pinfer", s);
    free(s);
    left_free("a newer key of 23", one("a", "A", "p", more), 0, "a", want);
    s = run_of('k', 24);
    snprintf(more, sizeof more, ",\"%s\":\"v\"", s);
    free(s);
    case_free("a key of 24", one("a", "A", "p", more), "task 1: a key is 1 to 23 of a-z, 0-9, _ and -");
    s = run_of('o', 23);
    snprintf(want, sizeof want, "out \"%s\" needs a newer pinfer", s);
    left_free("an out of 23", with_out(s), 0, "a", want);
    free(s);
    s = run_of('o', 24);
    case_free("an out of 24", with_out(s), "task 1: out is markdown, text, table, latex, json, "
              "blocks, layout or a newer name, 1 to 23 of a-z, 0-9, _ and -");
    free(s);
    left_free("32 keys", with_keys(32), 0, "a", "key \"k5\" needs a newer pinfer");
    case_free("33 keys", with_keys(33), "task 1 has more than 32 keys");

    /* malformed is refused, beside a name this build does not know too */
    case_free("a newer key and an escape in a label", one("a", "A\\u001b[2J", "p", ",\"colour\":\"red\""),
              "task 1: a label is 1 to 47 bytes");
    parse_case("a newer out and an empty label", "[{\"id\":\"a\",\"label\":\"\",\"input\":\"page\","
               "\"out\":\"chart\",\"prompt\":\"p\"}]", "task 1: a label is 1 to 47 bytes");
    parse_case("a newer out and no prompt", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"chart\"}]",
               "task 1 has no prompt");
    case_free("a newer key that is a number", one("a", "A", "p", ",\"colour\":3"), "task 1: colour is not a string");
    case_free("a newer key that is null", one("a", "A", "p", ",\"colour\":null"), "task 1: colour is not a string");
    case_free("a newer key that is a list", one("a", "A", "p", ",\"colour\":[\"red\"]"), "nested");
    case_free("a newer key twice", one("a", "A", "p", ",\"colour\":\"red\",\"colour\":\"blue\""),
              "task 1: key \"colour\" is repeated");
    case_free("a newer key that is no name", one("a", "A", "p", ",\"Colour\":\"red\""),
              "task 1: a key is 1 to 23 of a-z, 0-9, _ and -");
    case_free("a newer key and an empty key", one("a", "A", "p", ",\"colour\":\"red\",\"\":\"x\""),
              "task 1: a key is 1 to 23 of a-z, 0-9, _ and -");
    case_free("a newer key and a capital in an id", one("Table", "A", "p", ",\"colour\":\"red\""),
              "task 1: an id is 1 to 23 of a-z");
    case_free("a newer key and an escape in a prompt", one("a", "A", "p\\u001b[2J", ",\"colour\":\"red\""),
              "task 1: a prompt is at most 8192 bytes");
    parse_case("a newer input and a bare prompt with no slot", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"pages\","
               "\"out\":\"text\",\"prompt\":\"p\",\"bare\":\"q\"}]", "task 1: a bare prompt is for a task with a slot");
    parse_case("a newer out and a question slot with no {question}", "[{\"id\":\"a\",\"label\":\"A\","
               "\"input\":\"page\",\"out\":\"chart\",\"slot\":\"question\",\"prompt\":\"p\"}]",
               "task 1: its prompt has no {question} for its slot");
    case_free("a slot that is no name", one("a", "A", "{question}", ",\"slot\":\"Question\""),
              "task 1: slot is fields, question or a newer name, 1 to 23 of a-z");
    parse_case("an input that is no name", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"\",\"out\":\"text\","
               "\"prompt\":\"p\"}]", "task 1: input is page, region or a newer name, 1 to 23 of a-z");
    /* a task left out counts: in the numbers a refusal gives, and for ids */
    parse_case("after a task left out", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"chart\","
               "\"prompt\":\"p\"},{\"id\":\"b\",\"label\":\"\",\"input\":\"page\",\"out\":\"text\",\"prompt\":\"p\"}]",
               "task 2: a label is 1 to 47 bytes");
    parse_case("an id a task left out has", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"chart\","
               "\"prompt\":\"p\"},{\"id\":\"a\",\"label\":\"B\",\"input\":\"page\",\"out\":\"text\",\"prompt\":\"q\"}]",
               "task 2: id \"a\" is taken");
    parse_case("a task left out with a kept one's id", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\","
               "\"out\":\"text\",\"prompt\":\"p\"},{\"id\":\"a\",\"label\":\"B\",\"input\":\"page\",\"out\":\"chart\","
               "\"prompt\":\"q\"}]", "task 2: id \"a\" is taken");
}

/* ------------------------------------------------------------- slots -- */

/* the text task `id` sends for `text`: `want`, or refused with want_why */
static void fill_case(const pn_ocr *o, const char *id, const char *name, const char *text,
                      const char *want, const char *want_why) {
    char why[256] = "";
    char *got = pn_ocr_prompt(pn_ocr_find(o, id), text, why, sizeof why);
    g_n++;
    if (want ? !got || strcmp(got, want) : got || !strstr(why, want_why)) {
        g_bad++;
        printf("FAIL %s %s: got %s, why \"%s\"\n", id, name, got ? got : "NULL", why);
    }
    free(got);
}

#define KIE "Extract key information in the image\n\nPlease output the key information in JSON " \
            "format according to the following schema:\n"
#define BARE "Extract the key information from the document image as a JSON object. Use concise " \
             "field names. Return JSON only; use an empty string for missing values."
#define VQA "\nAnswer the question using a single word or phrase."

static void slots(void) {
    pn_ocr o;
    char why[256];
    if (pn_ocr_parse(XIAOMI, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    fill_case(&o, "table", "alone", NULL, "Parse the table in the image into OTSL.", NULL);
    fill_case(&o, "table", "with white space", " \t\n", "Parse the table in the image into OTSL.", NULL);
    fill_case(&o, "table", "with text", "and the caption", NULL,
              "the table task takes no text: it sends the card's prompt");

    /* each schema below is Python's json.dumps of the dict the demo builds */
    fill_case(&o, "kie", "two fields", "date, total",
              KIE "{\n    \"date\": \"\",\n    \"total\": \"\"\n}", NULL);
    fill_case(&o, "kie", "one field", "x", KIE "{\n    \"x\": \"\"\n}", NULL);
    fill_case(&o, "kie", "fullwidth commas, repeats, quotes and tabs",
              " \xe6\x97\xa5\xe6\x9c\x9f\xef\xbc\x8c\xe6\x80\xbb\xe9\xa2\x9d , \xe6\x97\xa5\xe6\x9c\x9f,,\n"
              "\"q\\\"x\" , \ttab\tin\t",
              KIE "{\n    \"\xe6\x97\xa5\xe6\x9c\x9f\": \"\",\n    \"\xe6\x80\xbb\xe9\xa2\x9d\": \"\",\n"
              "    \"\\\"q\\\\\\\"x\\\"\": \"\",\n    \"tab\\tin\": \"\"\n}", NULL);
    fill_case(&o, "kie", "CRLF lines", "a\r\nb", KIE "{\n    \"a\": \"\",\n    \"b\": \"\"\n}", NULL);
    fill_case(&o, "kie", "a control character and a backslash", "a\x01" "b,c\\d",
              KIE "{\n    \"a\\u0001b\": \"\",\n    \"c\\\\d\": \"\"\n}", NULL);
    fill_case(&o, "kie", "no names", "  ,, \n ", BARE, NULL);
    fill_case(&o, "kie", "nothing", NULL, BARE, NULL);
    fill_case(&o, "kie", "a half fullwidth comma", "a\xef\xbc", KIE "{\n    \"a\xef\xbc\": \"\"\n}", NULL);

    fill_case(&o, "ask", "a question", "  What is the total?\n", "What is the total?" VQA, NULL);
    fill_case(&o, "ask", "a question of two lines", "Who?\nWhen?", "Who?\nWhen?" VQA, NULL);
    fill_case(&o, "ask", "a question with the mark in it", "{question}", "{question}" VQA, NULL);
    fill_case(&o, "ask", "no question", " ", NULL, "the ask task needs a question");
    fill_case(&o, "ask", "nothing", NULL, NULL, "the ask task needs a question");
    pn_ocr_free(&o);

    /* LightOnOCR-3's: nothing at all for the page, which the picture then
     * carries alone, and the one word that asks for its boxes */
    if (pn_ocr_parse(LIGHTON, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    fill_case(&o, "document", "alone", NULL, "", NULL);
    fill_case(&o, "document", "with nothing typed", "", "", NULL);
    fill_case(&o, "document", "with white space", " \r\n\t\v\f", "", NULL);
    fill_case(&o, "document", "with text", "Read the page.", NULL,
              "the document task takes no text: it sends the picture alone");
    fill_case(&o, "layout", "alone", NULL, "grounding", NULL);
    fill_case(&o, "layout", "with text", "boxes", NULL,
              "the layout task takes no text: it sends the card's prompt");
    pn_ocr_free(&o);

    /* OvisOCR3's: each card prompt as it stands, its braces not a slot and
     * its last line with no newline after it */
    char *ovis = ovis_list();
    if (pn_ocr_parse(ovis, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); free(ovis); return; }
    fill_case(&o, "document", "alone", NULL, OVIS_MARKDOWN, NULL);
    fill_case(&o, "layout", "alone", NULL, OVIS_STRUCTURED, NULL);
    fill_case(&o, "boxes", "with a newline", "\n", OVIS_LAYOUT, NULL);
    fill_case(&o, "boxes", "with a question", "{question}", NULL, "the boxes task takes no text");
    pn_ocr_free(&o);
    free(ovis);

    /* a slot written twice, and a fields slot with no bare prompt */
    const char *twice = "[{\"id\":\"q\",\"label\":\"Q\",\"input\":\"page\",\"out\":\"text\",\"slot\":\"question\","
                        "\"prompt\":\"{question} / {question}\"},"
                        "{\"id\":\"f\",\"label\":\"F\",\"input\":\"page\",\"out\":\"json\",\"slot\":\"fields\","
                        "\"prompt\":\"{fields}{fields}\"}]";
    if (pn_ocr_parse(twice, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    fill_case(&o, "q", "twice", "Why?", "Why? / Why?", NULL);
    fill_case(&o, "f", "twice", "a", "{\n    \"a\": \"\"\n}{\n    \"a\": \"\"\n}", NULL);
    fill_case(&o, "f", "no names and no bare prompt", ",", NULL,
              "the f task needs the names of the fields to read");
    pn_ocr_free(&o);
}

/* ------------------------------------------------------ bare picture -- */

static void bare_case(const char *name, const pn_ocr_task *got, const pn_ocr_task *want, int out) {
    g_n++;
    if (got != want || (want && want->out != out)) { g_bad++; printf("FAIL bare picture: %s\n", name); }
}

/* The task a picture sent with no text runs, whose out says the form of the
 * answer, and so whether the command line renders it as Markdown or prints
 * it as written (core/cli.c, md_flags): for each OCR file the Document task,
 * by image.prompt for Xiaomi-OCR-0 and OvisOCR3, and as the picture alone
 * for LightOnOCR-3. */
static void bare(void) {
    pn_ocr o;
    char why[256];
    if (pn_ocr_parse(XIAOMI, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    bare_case("Xiaomi's image.prompt", pn_ocr_bare(&o, XIAOMI_DOC), &o.t[0], PN_OCR_MARKDOWN);
    bare_case("Xiaomi's picture alone", pn_ocr_bare(&o, NULL), NULL, 0);
    bare_case("a text task's prompt", pn_ocr_bare(&o, "Extract the text in the image."), &o.t[1], PN_OCR_TEXT);
    bare_case("a question of the file's own", pn_ocr_bare(&o, "Read the page."), NULL, 0);
    bare_case("an empty image.prompt", pn_ocr_bare(&o, ""), NULL, 0);
    pn_ocr_free(&o);

    if (pn_ocr_parse(LIGHTON, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    bare_case("LightOn's picture alone", pn_ocr_bare(&o, NULL), &o.t[0], PN_OCR_MARKDOWN);
    bare_case("LightOn's grounding", pn_ocr_bare(&o, "grounding"), &o.t[1], PN_OCR_BLOCKS);
    pn_ocr_free(&o);

    char *ovis = ovis_list();
    if (pn_ocr_parse(ovis, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); free(ovis); return; }
    bare_case("Ovis's image.prompt", pn_ocr_bare(&o, OVIS_MARKDOWN), &o.t[0], PN_OCR_MARKDOWN);
    bare_case("Ovis's structured prompt", pn_ocr_bare(&o, OVIS_STRUCTURED), &o.t[1], PN_OCR_LAYOUT);
    bare_case("Ovis's picture alone", pn_ocr_bare(&o, NULL), NULL, 0);
    pn_ocr_free(&o);
    free(ovis);

    bare_case("no tasks", pn_ocr_bare(NULL, NULL), NULL, 0);
    bare_case("no tasks, an image.prompt", pn_ocr_bare(NULL, XIAOMI_DOC), NULL, 0);
}

/* ------------------------------------------------------------ the cap -- */

static void cap_case(const char *name, const pn_ocr_task *t, int want) {
    int got = pn_ocr_max_tokens(t);
    g_n++;
    if (got != want) { g_bad++; printf("FAIL cap %s: %d, not %d\n", name, got, want); }
}

/* An answer's cap, which the command line and serve take where nothing else
 * says and /v1/models lists: 12288 for a layout, 6144 for every other kind,
 * on each kind and on every task of the three OCR files; none for an answer
 * that is no task's. */
static void caps(void) {
    static const char *const outs[] = { "markdown", "text", "table", "latex", "json", "blocks", "layout" };
    for (int i = 0; i < 7; i++) {
        pn_ocr o;
        char why[256], name[32], *json = with_out(outs[i]);
        snprintf(name, sizeof name, "out %s", outs[i]);
        if (pn_ocr_parse(json, &o, why, sizeof why)) { g_bad++; printf("FAIL %s: %s\n", name, why); }
        else cap_case(name, &o.t[0], i >= 5 ? 12288 : 6144);
        pn_ocr_free(&o);
        free(json);
    }
    pn_ocr o;
    char why[256];
    if (pn_ocr_parse(XIAOMI, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    for (int i = 0; i < o.n; i++) cap_case(o.t[i].id, &o.t[i], 6144);     /* Xiaomi's six, no layout */
    pn_ocr_free(&o);
    if (pn_ocr_parse(LIGHTON, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    cap_case("LightOn's document", pn_ocr_find(&o, "document"), 6144);
    cap_case("LightOn's layout", pn_ocr_find(&o, "layout"), 12288);
    pn_ocr_free(&o);
    char *ovis = ovis_list();
    if (pn_ocr_parse(ovis, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); free(ovis); return; }
    cap_case("Ovis's document", pn_ocr_find(&o, "document"), 6144);
    cap_case("Ovis's layout", pn_ocr_find(&o, "layout"), 12288);
    cap_case("Ovis's boxes", pn_ocr_find(&o, "boxes"), 12288);
    pn_ocr_free(&o);
    free(ovis);
    cap_case("no task", NULL, -1);
}

/* ---------------------------------------------------------- a request -- */

/* A request's messages: `before`, then a user turn of one picture with
 * `text` after it as a text part (no part at all where NULL), then `after`.
 * The caller frees it. */
static char *page_turn(const char *before, const char *text, const char *after) {
    pn_str s = {0};
    pn_str_puts(&s, "[");
    pn_str_puts(&s, before);
    pn_str_puts(&s, "{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:,\"}}");
    if (text) {
        pn_str_puts(&s, ",{\"type\":\"text\",\"text\":");
        pn_dumps_str(&s, text);
        pn_str_puts(&s, "}");
    }
    pn_str_puts(&s, "]}");
    pn_str_puts(&s, after);
    pn_str_puts(&s, "]");
    return s.p;
}

/* the task the messages `msgs` ask of o is `want`, NULL for none */
static void asked_case(const char *name, const pn_ocr *o, const char *msgs, const char *image_prompt,
                       const pn_ocr_task *want) {
    pn_json_doc d = {0};
    char *src = malloc(strlen(msgs) + 1);
    memcpy(src, msgs, strlen(msgs) + 1);
    g_n++;
    if (pn_json_parse(&d, src, 1) < 0) { g_bad++; printf("FAIL asked %s: not JSON\n", name); pn_json_free(&d); return; }
    const pn_ocr_task *got = pn_ocr_asked(o, &d, pn_json_root(&d), image_prompt);
    if (got != want) {
        g_bad++;
        printf("FAIL asked %s: %s, not %s\n", name, got ? got->id : "none", want ? want->id : "none");
    }
    pn_json_free(&d);
}

static void asked_free(const char *name, const pn_ocr *o, char *msgs, const char *image_prompt,
                       const pn_ocr_task *want) {
    asked_case(name, o, msgs, image_prompt, want);
    free(msgs);
}

#define PIC "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:,\"}}"
#define TABLE "Parse the table in the image into OTSL."

/* The task a request to serve asks for, whose cap its answer gets when it
 * names no max_tokens: one picture is the file's own task for a page,
 * image.prompt's or the one that sends the picture alone, with no text,
 * empty text or any text at all, a task's prompt word for word among it,
 * and wherever the text parts are; and no task for a conversation, two
 * pictures or none. */
static void asked(void) {
    pn_ocr o;
    char why[256];
    if (pn_ocr_parse(XIAOMI, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    const pn_ocr_task *doc = pn_ocr_find(&o, "document");
    asked_free("a picture alone, image.prompt", &o, page_turn("", NULL, ""), XIAOMI_DOC, doc);
    asked_free("a picture and empty text, image.prompt", &o, page_turn("", "", ""), XIAOMI_DOC, doc);
    asked_free("a picture alone, no image.prompt and no task for it", &o, page_turn("", NULL, ""), NULL, NULL);
    asked_free("after a system turn", &o, page_turn("{\"role\":\"system\",\"content\":\"Be exact.\"},", NULL, ""),
               XIAOMI_DOC, doc);
    asked_case("the empty text first", &o, "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"\"},"
               PIC "]}]", XIAOMI_DOC, doc);
    asked_case("two empty text parts", &o, "[{\"role\":\"user\",\"content\":[" PIC ",{\"type\":\"text\","
               "\"text\":\"\"},{\"type\":\"text\",\"text\":\"\"}]}]", XIAOMI_DOC, doc);
    asked_case("no role", &o, "[{\"content\":[" PIC "]}]", XIAOMI_DOC, doc);
    asked_case("a picture as a bare image_url", &o, "[{\"role\":\"user\",\"content\":[{\"image_url\":\"data:,\"}]}]",
               XIAOMI_DOC, doc);
    asked_free("words of the client's own", &o, page_turn("", "Read this page.", ""), XIAOMI_DOC, doc);
    asked_free("Table's prompt word for word, a region task's", &o, page_turn("", TABLE, ""), XIAOMI_DOC, doc);
    asked_free("Document's prompt, image.prompt itself", &o, page_turn("", XIAOMI_DOC, ""), XIAOMI_DOC, doc);
    asked_case("the text first", &o, "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Read it.\"},"
               PIC "]}]", XIAOMI_DOC, doc);
    asked_case("text in two parts", &o, "[{\"role\":\"user\",\"content\":[" PIC ",{\"type\":\"text\","
               "\"text\":\"Read \"},{\"type\":\"text\",\"text\":\"it.\"}]}]", XIAOMI_DOC, doc);
    asked_case("an empty part and a space", &o, "[{\"role\":\"user\",\"content\":[" PIC ",{\"type\":\"text\","
               "\"text\":\"\"},{\"type\":\"text\",\"text\":\" \"}]}]", XIAOMI_DOC, doc);
    asked_free("kie's fields filled", &o, page_turn("", "Extract key information in the image\n\nPlease "
               "output the key information in JSON format according to the following schema:\n{\n    "
               "\"date\": \"\"\n}", ""), XIAOMI_DOC, doc);
    asked_free("words, no image.prompt and no task for a picture alone", &o, page_turn("", "Read it.", ""), NULL,
               NULL);
    asked_case("two pictures", &o, "[{\"role\":\"user\",\"content\":[" PIC "," PIC "]}]", XIAOMI_DOC, NULL);
    asked_case("two pictures and words", &o, "[{\"role\":\"user\",\"content\":[" PIC "," PIC ",{\"type\":\"text\","
               "\"text\":\"Read them.\"}]}]", XIAOMI_DOC, NULL);
    asked_case("no picture, a string", &o, "[{\"role\":\"user\",\"content\":\"" TABLE "\"}]", XIAOMI_DOC, NULL);
    asked_case("no picture, an empty string", &o, "[{\"role\":\"user\",\"content\":\"\"}]", XIAOMI_DOC, NULL);
    asked_case("no picture, an empty part", &o, "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":"
               "\"\"}]}]", XIAOMI_DOC, NULL);
    asked_free("a conversation", &o, page_turn("{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":\"assistant\","
               "\"content\":\"Hello.\"},", "Read it.", ""), XIAOMI_DOC, NULL);
    asked_free("a user turn before it", &o, page_turn("{\"role\":\"user\",\"content\":\"Hi\"},", NULL, ""),
               XIAOMI_DOC, NULL);
    asked_free("an answer after it", &o, page_turn("", NULL, ",{\"role\":\"assistant\",\"content\":\"<fcel>\"}"),
               XIAOMI_DOC, NULL);
    asked_free("a tool's turn", &o, page_turn("", "Read it.", ",{\"role\":\"tool\",\"content\":\"x\"}"), XIAOMI_DOC,
               NULL);
    asked_case("a message that is no object", &o, "[3]", XIAOMI_DOC, NULL);
    asked_case("no messages", &o, "[]", XIAOMI_DOC, NULL);
    asked_case("messages that are no list", &o, "{\"role\":\"user\"}", XIAOMI_DOC, NULL);
    asked_free("no tasks", NULL, page_turn("", NULL, ""), XIAOMI_DOC, NULL);
    pn_ocr_free(&o);

    /* LightOnOCR-3's file has no image.prompt: one picture is its document
     * task, the one that sends the picture alone, whatever the text, its
     * grounding prompt as text among it (--task layout names that one) */
    if (pn_ocr_parse(LIGHTON, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    asked_free("LightOn's picture alone", &o, page_turn("", NULL, ""), NULL, pn_ocr_find(&o, "document"));
    asked_free("LightOn's picture and empty text", &o, page_turn("", "", ""), NULL, pn_ocr_find(&o, "document"));
    asked_free("LightOn's grounding prompt as text", &o, page_turn("", "grounding", ""), NULL,
               pn_ocr_find(&o, "document"));
    pn_ocr_free(&o);

    char *ovis = ovis_list();
    if (pn_ocr_parse(ovis, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); free(ovis); return; }
    const pn_ocr_task *ovis_doc = pn_ocr_find(&o, "document");
    asked_free("Ovis's picture alone", &o, page_turn("", NULL, ""), OVIS_MARKDOWN, ovis_doc);
    asked_free("Ovis's Markdown prompt, image.prompt itself", &o, page_turn("", OVIS_MARKDOWN, ""), OVIS_MARKDOWN,
               ovis_doc);
    asked_free("Ovis's layout prompt as text", &o, page_turn("", OVIS_STRUCTURED, ""), OVIS_MARKDOWN, ovis_doc);
    asked_free("Ovis's boxes prompt as text", &o, page_turn("", OVIS_LAYOUT, ""), OVIS_MARKDOWN, ovis_doc);
    pn_ocr_free(&o);
    free(ovis);
}

/* ------------------------------------------------------ a named task -- */

/* {"task": <task>, <extra> "messages": msgs}, task NULL for none; msgs freed */
static char *request(const char *task, const char *extra, char *msgs) {
    pn_str s = {0};
    pn_str_puts(&s, "{");
    if (task) { pn_str_puts(&s, "\"task\":"); pn_str_puts(&s, task); pn_str_puts(&s, ","); }
    pn_str_puts(&s, extra);
    pn_str_puts(&s, "\"messages\":");
    pn_str_puts(&s, msgs);
    pn_str_puts(&s, "}");
    free(msgs);
    return s.p;
}

/* The task request `body` is to serve, the file `name`'s (pn_ocr_request):
 * `want`, or with `want_why` a 400 whose sentence is that. The parse takes
 * body and frees it. */
static void request_case(const char *what, const pn_ocr *o, const char *name, char *body,
                         const pn_ocr_task *want, const char *want_why) {
    pn_json_doc d = {0};
    g_n++;
    if (pn_json_parse(&d, body, 1) < 0) { g_bad++; printf("FAIL named %s: not JSON\n", what); pn_json_free(&d); return; }
    const pn_ocr_task *got = NULL;
    char why[480] = "";
    int r = pn_ocr_request(o, name, &d, pn_json_root(&d), o ? XIAOMI_DOC : NULL, &got, why, sizeof why);
    if (want_why ? r != -1 || got || strcmp(why, want_why) : r || got != want) {
        g_bad++;
        printf("FAIL named %s: %d, %s, \"%s\"\n", what, r, got ? got->id : "no task", why);
    }
    pn_json_free(&d);
}

/* A request names its task, "task": ID, as --task does and as the web page
 * does for every task it runs: that task, whatever its messages ask, with
 * max_tokens or none, in a conversation or with no picture; a region task
 * named with a whole page is the region task, which reads the page at its
 * own size. null or no name leaves it to pn_ocr_asked. An id the file
 * lacks, or any for a file with none, or a name that is no string, is a
 * 400, which lists the file's tasks and says the id back only where it is
 * a name. */
static void named(void) {
    pn_ocr o;
    char why[256];
    if (pn_ocr_parse(XIAOMI, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    const pn_ocr_task *doc = pn_ocr_find(&o, "document"), *text = pn_ocr_find(&o, "text");
    const pn_ocr_task *kie = pn_ocr_find(&o, "kie"), *ask = pn_ocr_find(&o, "ask");
    const char *X = "Xiaomi-OCR-0";
    const char *KIE_DATE = "Extract key information in the image\n\nPlease output the key information in JSON "
                           "format according to the following schema:\n{\n    \"date\": \"\"\n}";
    request_case("document, as the page sends it", &o, X, request("\"document\"", "", page_turn("", XIAOMI_DOC, "")),
                 doc, NULL);
    request_case("text, a region task, with a whole page and Document's prompt", &o, X,
                 request("\"text\"", "", page_turn("", XIAOMI_DOC, "")), text, NULL);
    request_case("kie, its fields filled", &o, X, request("\"kie\"", "", page_turn("", KIE_DATE, "")), kie, NULL);
    request_case("ask, its question filled", &o, X, request("\"ask\"", "", page_turn("", "What is the total?\nAnswer "
                 "the question using a single word or phrase.", "")), ask, NULL);
    request_case("document with max_tokens", &o, X, request("\"document\"", "\"max_tokens\":100,",
                 page_turn("", XIAOMI_DOC, "")), doc, NULL);
    request_case("document in a conversation", &o, X, request("\"document\"", "", page_turn("{\"role\":\"user\","
                 "\"content\":\"Hi\"},{\"role\":\"assistant\",\"content\":\"Hello.\"},", XIAOMI_DOC, "")), doc, NULL);
    request_case("document with no picture", &o, X, request("\"document\"", "", strdup("[{\"role\":\"user\","
                 "\"content\":\"Read it.\"}]")), doc, NULL);
    request_case("document to /v1/completions, a prompt and no messages", &o, X,
                 strdup("{\"task\":\"document\",\"prompt\":\"Read it.\"}"), doc, NULL);
    request_case("null names none: the picture alone", &o, X, request("null", "", page_turn("", NULL, "")), doc, NULL);
    request_case("null names none: Document's prompt, the client's text", &o, X,
                 request("null", "", page_turn("", XIAOMI_DOC, "")), doc, NULL);
    request_case("null names none: words of the client's own", &o, X, request("null", "", page_turn("", "Read this.",
                 "")), doc, NULL);
    request_case("no name: Document's prompt, the client's text", &o, X, request(NULL, "", page_turn("", XIAOMI_DOC,
                 "")), doc, NULL);
    request_case("no name: kie's fields filled, the file's own task", &o, X, request(NULL, "", page_turn("",
                 KIE_DATE, "")), doc, NULL);
    request_case("no name: the picture alone", &o, X, request(NULL, "", page_turn("", NULL, "")), doc, NULL);
    request_case("no name: words in a conversation", &o, X, request(NULL, "", page_turn("{\"role\":\"user\","
                 "\"content\":\"Hi\"},{\"role\":\"assistant\",\"content\":\"Hello.\"},", "Read this.", "")), NULL,
                 NULL);
    const char *list = "; its tasks are document, text, table, formula, kie, ask";
    char want[256];
    snprintf(want, sizeof want, "Xiaomi-OCR-0 has no task chart%s", list);
    request_case("an id the file lacks", &o, X, request("\"chart\"", "", page_turn("", XIAOMI_DOC, "")), NULL, want);
    snprintf(want, sizeof want, "Xiaomi-OCR-0 has no task by that name%s", list);
    request_case("an id that is no name, not said back", &o, X, request("\"doc\\\"ument\\\\\\n\"", "",
                 page_turn("", XIAOMI_DOC, "")), NULL, want);
    request_case("an id past 23 bytes", &o, X, request("\"document-document-docume\"", "", page_turn("", XIAOMI_DOC,
                 "")), NULL, want);
    request_case("an empty id", &o, X, request("\"\"", "", page_turn("", XIAOMI_DOC, "")), NULL, want);
    request_case("an id in capitals", &o, X, request("\"Document\"", "", page_turn("", XIAOMI_DOC, "")), NULL, want);
    static const char *not_strings[] = { "3", "true", "[\"document\"]", "{\"id\":\"document\"}" };
    for (int i = 0; i < COUNT_OF(not_strings); i++)
        request_case("a name that is no string", &o, X, request(not_strings[i], "", page_turn("", XIAOMI_DOC, "")),
                     NULL, "task must be a string, the id of one of Xiaomi-OCR-0's OCR tasks");
    request_case("a file with no tasks", NULL, "Qwen3.5-0.8B", request("\"document\"", "", page_turn("", XIAOMI_DOC,
                 "")), NULL, "Qwen3.5-0.8B has no OCR task this pinfer knows, so no task document");
    request_case("a file with no tasks, no name", NULL, "Qwen3.5-0.8B", request(NULL, "", page_turn("", XIAOMI_DOC,
                 "")), NULL, NULL);
    /* and the floor a named task gives: the region task named with a
     * whole page reads it at its own size, kie and ask enlarge it */
    g_n++;
    if (pn_ocr_page_edge(text) || pn_ocr_page_edge(kie) != 2048 || pn_ocr_page_edge(ask) != 2048
        || pn_ocr_page_scale(kie) != 4) {
        g_bad++;
        printf("FAIL named: text toward %u, kie %u, ask %u\n", pn_ocr_page_edge(text), pn_ocr_page_edge(kie),
               pn_ocr_page_edge(ask));
    }
    pn_ocr_free(&o);
}

/* The command line's prompt and --image as one user turn to serve: what
 * pn_ocr_turn makes of `pictures` is `want`, whatever `text` is (NULL for
 * none), and so is what pn_ocr_asked makes of the same turn as a request's
 * messages, the pictures first and the text one part. */
static void turn_case(const char *what, const pn_ocr *o, int pictures, const char *text, const char *image_prompt,
                      const pn_ocr_task *want) {
    pn_str s = {0};
    pn_str_puts(&s, "[{\"role\":\"user\",\"content\":[");
    for (int i = 0; i < pictures; i++) pn_str_puts(&s, i ? "," PIC : PIC);
    if (text) {
        pn_str_puts(&s, pictures ? ",{\"type\":\"text\",\"text\":" : "{\"type\":\"text\",\"text\":");
        pn_dumps_str(&s, text);
        pn_str_puts(&s, "}");
    }
    pn_str_puts(&s, "]}]");
    pn_json_doc d = {0};
    g_n++;
    if (pn_json_parse(&d, s.p, 1) < 0) { g_bad++; printf("FAIL turn %s: not JSON\n", what); pn_json_free(&d); return; }
    const pn_ocr_task *cli = pn_ocr_turn(o, pictures, image_prompt);
    const pn_ocr_task *served = pn_ocr_asked(o, &d, pn_json_root(&d), image_prompt);
    if (cli != want || served != want) {
        g_bad++;
        printf("FAIL turn %s: the command line's %s, serve's %s, not %s\n", what, cli ? cli->id : "none",
               served ? served->id : "none", want ? want->id : "none");
    }
    pn_json_free(&d);
}

/* One picture is the file's own task for a page, on the command line as
 * the same request is to serve, with any prompt or none: Document's prompt
 * word for word from --file, as a bake sends it, and it with a newline
 * after it; a region task's; kie's as the file has it, {fields} and all, or
 * filled in; words of the client's own, a space among them; an empty
 * prompt. That task is image.prompt's, or the one that sends the picture
 * alone. Two pictures or none are no task, with a prompt or without. */
static void turns(void) {
    pn_ocr o;
    char why[256];
    if (pn_ocr_parse(XIAOMI, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    const pn_ocr_task *doc = pn_ocr_find(&o, "document");
    turn_case("Document's prompt, image.prompt itself", &o, 1, XIAOMI_DOC, XIAOMI_DOC, doc);
    turn_case("Document's prompt and a newline, as a file may end", &o, 1, XIAOMI_DOC "\n", XIAOMI_DOC, doc);
    turn_case("Table's prompt, a region task's", &o, 1, TABLE, XIAOMI_DOC, doc);
    turn_case("kie's prompt as the file has it, {fields} and all", &o, 1, pn_ocr_find(&o, "kie")->prompt, XIAOMI_DOC,
              doc);
    turn_case("kie's fields filled", &o, 1, "Extract key information in the image\n\nPlease output the key "
              "information in JSON format according to the following schema:\n{\n    \"date\": \"\"\n}", XIAOMI_DOC,
              doc);
    turn_case("words of the client's own", &o, 1, "What is this?", XIAOMI_DOC, doc);
    turn_case("a space", &o, 1, " ", XIAOMI_DOC, doc);
    turn_case("an empty prompt, image.prompt's task", &o, 1, "", XIAOMI_DOC, doc);
    turn_case("no prompt, image.prompt's task", &o, 1, NULL, XIAOMI_DOC, doc);
    turn_case("words, no image.prompt and no task for a picture alone", &o, 1, "What is this?", NULL, NULL);
    turn_case("Document's prompt, two pictures", &o, 2, XIAOMI_DOC, XIAOMI_DOC, NULL);
    turn_case("an empty prompt, two pictures", &o, 2, "", XIAOMI_DOC, NULL);
    turn_case("Document's prompt, no picture", &o, 0, XIAOMI_DOC, XIAOMI_DOC, NULL);
    turn_case("no prompt, no picture", &o, 0, NULL, XIAOMI_DOC, NULL);
    pn_ocr_free(&o);

    if (pn_ocr_parse(LIGHTON, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    const pn_ocr_task *lighton_doc = pn_ocr_find(&o, "document");
    turn_case("LightOn's empty prompt, the picture alone", &o, 1, "", NULL, lighton_doc);
    turn_case("LightOn's no prompt, the picture alone", &o, 1, NULL, NULL, lighton_doc);
    turn_case("LightOn's grounding prompt as text", &o, 1, "grounding", NULL, lighton_doc);
    pn_ocr_free(&o);

    char *ovis = ovis_list();
    if (pn_ocr_parse(ovis, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); free(ovis); return; }
    const pn_ocr_task *ovis_doc = pn_ocr_find(&o, "document");
    turn_case("Ovis's no prompt, image.prompt's task", &o, 1, NULL, OVIS_MARKDOWN, ovis_doc);
    turn_case("Ovis's Markdown prompt, image.prompt itself", &o, 1, OVIS_MARKDOWN, OVIS_MARKDOWN, ovis_doc);
    turn_case("Ovis's layout prompt as text", &o, 1, OVIS_STRUCTURED, OVIS_MARKDOWN, ovis_doc);
    pn_ocr_free(&o);
    free(ovis);
}

/* ---------------------------------------------------------- the floor -- */

/* a request to serve, `msgs`, enlarges a small page (`page`) or reads it at
 * its own size: as its task, pn_ocr_asked's, says (pn_ocr_page_edge and
 * pn_ocr_page_scale), as handle_completion takes it. The parse takes msgs
 * and frees it. */
static void edge_case(const char *name, const pn_ocr *o, char *msgs, const char *image_prompt,
                      int page) {
    pn_json_doc d = {0};
    g_n++;
    if (pn_json_parse(&d, msgs, 1) < 0) { g_bad++; printf("FAIL floor %s: not JSON\n", name); }
    else {
        const pn_ocr_task *t = pn_ocr_asked(o, &d, pn_json_root(&d), image_prompt);
        uint32_t e = pn_ocr_page_edge(t), k = pn_ocr_page_scale(t);
        if (e != (page ? 2048u : 0u) || k != (page ? 4u : 0u)) {
            g_bad++;
            printf("FAIL floor %s: toward %u by %u at the most, not %s\n", name, e, k,
                   page ? "2048 by 4" : "its own size");
        }
    }
    pn_json_free(&d);
}

/* Which requests enlarge a small page: the ones pn_ocr_asked resolves to a
 * task whose input is a page, which is one picture with any text or none,
 * and the command line's --task for such a task. Not a region task named,
 * not a conversation, and not where the file has no task for a page alone;
 * a region task's prompt sent as text is the client's words, and enlarges as
 * any words do. */
static void floor_requests(void) {
    pn_ocr o;
    char why[256];
    if (pn_ocr_parse(XIAOMI, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    static const struct { const char *id; int page; } xiaomi[] = {
        { "document", 1 }, { "text", 0 }, { "table", 0 }, { "formula", 0 }, { "kie", 1 }, { "ask", 1 },
    };
    for (int i = 0; i < COUNT_OF(xiaomi); i++) {
        const pn_ocr_task *t = pn_ocr_find(&o, xiaomi[i].id);
        uint32_t e = pn_ocr_page_edge(t), k = pn_ocr_page_scale(t);
        g_n++;
        if (e != (xiaomi[i].page ? 2048u : 0u) || k != (xiaomi[i].page ? 4u : 0u)) {
            g_bad++;
            printf("FAIL floor: --task %s enlarges toward %u by %u at the most\n", xiaomi[i].id, e, k);
        }
    }
    edge_case("a picture alone, image.prompt", &o, page_turn("", NULL, ""), XIAOMI_DOC, 1);
    edge_case("a picture and empty text", &o, page_turn("", "", ""), XIAOMI_DOC, 1);
    edge_case("after a system turn", &o, page_turn("{\"role\":\"system\",\"content\":\"Be exact.\"},",
              NULL, ""), XIAOMI_DOC, 1);
    edge_case("Document's prompt, the client's text", &o, page_turn("", XIAOMI_DOC, ""), XIAOMI_DOC, 1);
    edge_case("Table's prompt, the client's text", &o, page_turn("", TABLE, ""), XIAOMI_DOC, 1);
    edge_case("kie's fields filled, the client's words", &o, page_turn("", "Extract key information in "
              "the image\n\nPlease output the key information in JSON format according to the following "
              "schema:\n{\n    \"date\": \"\"\n}", ""), XIAOMI_DOC, 1);
    edge_case("a question, the client's words", &o, page_turn("", "What is the total?", ""), XIAOMI_DOC, 1);
    edge_case("a page alone, no image.prompt", &o, page_turn("", NULL, ""), NULL, 0);
    edge_case("words, no image.prompt", &o, page_turn("", "What is the total?", ""), NULL, 0);
    edge_case("a conversation", &o, page_turn("{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":"
              "\"assistant\",\"content\":\"Hello.\"},", XIAOMI_DOC, ""), XIAOMI_DOC, 0);
    edge_case("no tasks", NULL, page_turn("", XIAOMI_DOC, ""), XIAOMI_DOC, 0);
    pn_ocr_free(&o);

    if (pn_ocr_parse(LIGHTON, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    edge_case("LightOn's picture alone", &o, page_turn("", NULL, ""), NULL, 1);
    edge_case("LightOn's picture and empty text", &o, page_turn("", "", ""), NULL, 1);
    edge_case("LightOn's grounding prompt, the client's text", &o, page_turn("", "grounding", ""), NULL, 1);
    pn_ocr_free(&o);

    char *ovis = ovis_list();
    if (pn_ocr_parse(ovis, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); free(ovis); return; }
    edge_case("Ovis's picture alone", &o, page_turn("", NULL, ""), OVIS_MARKDOWN, 1);
    edge_case("Ovis's layout prompt, the client's text", &o, page_turn("", OVIS_STRUCTURED, ""), OVIS_MARKDOWN, 1);
    edge_case("Ovis's boxes prompt, the client's text", &o, page_turn("", OVIS_LAYOUT, ""), OVIS_MARKDOWN, 1);
    pn_ocr_free(&o);
    free(ovis);

    g_n++;
    if (pn_ocr_page_edge(NULL) || pn_ocr_page_scale(NULL)) {
        g_bad++;
        printf("FAIL floor: no task enlarges toward %u by %u\n", pn_ocr_page_edge(NULL), pn_ocr_page_scale(NULL));
    }
}

/* The merged grid a w x h picture gets under `budget` image tokens, read at
 * the size pn_image_read_size gives it for an edge and a scale, as Qwen3.5's
 * tower takes it, which all three OCR files carry (arch/qwen35_vision.c):
 * smart_resize to 32-px cells between the files' 64 tokens and the budget.
 * 0, or -1 refused. */
static int grid_at(uint32_t w, uint32_t h, uint32_t edge, uint32_t scale, uint32_t budget, uint32_t *gw,
                   uint32_t *gh) {
    pn_image img = { w, h, NULL, edge, scale };
    uint32_t rw, rh, ow, oh;
    pn_image_read_size(&img, &rw, &rh);
    if (pn_smart_resize(rh, rw, 32, 64 * 1024, (uint64_t)budget * 1024, &oh, &ow)) return -1;
    *gw = ow / 32;
    *gh = oh / 32;
    return 0;
}

/* the same, w x h read as task t reads it (NULL: as no task does) */
static int grid_of(uint32_t w, uint32_t h, const pn_ocr_task *t, uint32_t budget, uint32_t *gw, uint32_t *gh) {
    return grid_at(w, h, pn_ocr_page_edge(t), pn_ocr_page_scale(t), budget, gw, gh);
}

/* w x h read by task t gets the grid W x H gets at its own size */
static void grid_case(const char *name, uint32_t w, uint32_t h, const pn_ocr_task *t, uint32_t W, uint32_t H,
                      uint32_t budget) {
    uint32_t a, b, c, d;
    int ra = grid_of(w, h, t, budget, &a, &b), rc = grid_of(W, H, NULL, budget, &c, &d);
    g_n++;
    if (ra || rc || a != c || b != d) {
        g_bad++;
        printf("FAIL floor %s: %ux%u read by %s is %ux%u, %ux%u at its own size is %ux%u (%u tokens)\n",
               name, w, h, t ? t->id : "no task", ra ? 0 : a, ra ? 0 : b, W, H, rc ? 0 : c, rc ? 0 : d, budget);
    }
}

/* w x h is past the 200:1 aspect the encoder refuses (pn_smart_resize's
 * rule, which says so on stderr; the floor's checks ask this instead) */
static int past_line(uint32_t w, uint32_t h) {
    uint32_t lo = w < h ? w : h, hi = w < h ? h : w;
    return (uint64_t)hi > 200ull * lo;
}

/* the size w x h is read at by task t */
static void read_at(uint32_t w, uint32_t h, const pn_ocr_task *t, uint32_t *rw, uint32_t *rh) {
    pn_image img = { w, h, NULL, pn_ocr_page_edge(t), pn_ocr_page_scale(t) };
    pn_image_read_size(&img, rw, rh);
}

/* The grid of a page read by a page task (Xiaomi-OCR-0's document; every
 * page task's is the same), under both budgets the files have
 * (Xiaomi-OCR-0's and OvisOCR3's 2304, LightOnOCR-3's 4096): a 1024-px page
 * and a 512-px one get the grid of the same page at 2048, and a 256-px one
 * that of the page at 1024, 4x and no more; a page of 2048 or more, and a
 * picture a region task or no task reads, get their own; the aspect is
 * kept, to the pixel at 2048 and exactly under it; a strip past 200:1 is
 * still past it, and no size reads past the budget. */
static void floor_grids(void) {
    pn_ocr o;
    char why[256];
    if (pn_ocr_parse(XIAOMI, &o, why, sizeof why)) { g_bad++; printf("FAIL %s\n", why); return; }
    const pn_ocr_task *page = pn_ocr_find(&o, "document"), *region = pn_ocr_find(&o, "text");
    static const uint32_t budgets[2] = { 2304, 4096 };
    for (int k = 0; k < 2; k++) {
        uint32_t B = budgets[k];
        /* pages at 2048: A4 and letter both ways, a square, the bake-off's
         * long tiny text 10a (1248 x 2048), a half and a quarter page */
        static const uint32_t pages[][2] = {
            { 1448, 2048 }, { 2048, 1448 }, { 1584, 2048 }, { 2048, 1584 }, { 2048, 2048 },
            { 1248, 2048 }, { 2048, 1024 }, { 512, 2048 },
        };
        for (int i = 0; i < COUNT_OF(pages); i++) {
            uint32_t W = pages[i][0], H = pages[i][1];
            grid_case("a 1024-px page", W / 2, H / 2, page, W, H, B);
            grid_case("a 512-px page", W / 4, H / 4, page, W, H, B);
            grid_case("a 256-px page", W / 8, H / 8, page, W / 2, H / 2, B);
            grid_case("a 2048-px page", W, H, page, W, H, B);
        }
        grid_case("a larger page", 3000, 4000, page, 3000, 4000, B);
        grid_case("a long screenshot", 1170, 20000, page, 1170, 20000, B);
        grid_case("a region", 300, 120, region, 300, 120, B);
        grid_case("a small page read by no task", 724, 1024, NULL, 724, 1024, B);
        /* and it does move a small page's grid: 724 x 1024 is 23 x 32 at its
         * own size under either budget, and as a page 40 x 57 under 2304
         * (the 1448 x 2048 page's, which pages/ above holds to it) and 45 x
         * 64 under 4096 */
        uint32_t a, b, c, d;
        int own = grid_of(724, 1024, NULL, B, &a, &b), as_page = grid_of(724, 1024, page, B, &c, &d);
        g_n++;
        if (own || as_page || a != 23 || b != 32 || c != (B == 2304 ? 40 : 45) || d != (B == 2304 ? 57 : 64)) {
            g_bad++;
            printf("FAIL floor: 724x1024 under %u is %ux%u at its own size and %ux%u as a page\n",
                   B, own ? 0 : a, own ? 0 : b, as_page ? 0 : c, as_page ? 0 : d);
        }
    }

    /* Under 512 px a page goes to 4x, not to 2048, and core/ocr.c's
     * numbers, under 2304: a 181 x 256 page, A4 at 256 px, is 70 tokens at
     * its own size and 736 at 4x (724 x 1024), and taken to 2048 would be
     * 2280; a 150 x 100 picture is 70 at its own size (the 64-token floor
     * scales it up) and 228 at 4x (600 x 400), and would be 2262. From 512
     * px a page goes to 2048: a 495 x 700 one, A4 at 700 px, is 330 tokens
     * at its own size and 2280 at 1448 x 2048. */
    static const struct { uint32_t w, h, rw, rh, own, page, to_edge; } four[] = {
        { 181, 256, 724, 1024, 70, 736, 2280 }, { 150, 100, 600, 400, 70, 228, 2262 },
        { 495, 700, 1448, 2048, 330, 2280, 2280 }, { 511, 300, 2044, 1200, 0, 0, 0 },
        { 512, 362, 2048, 1448, 0, 0, 0 }, { 1023, 700, 2048, 1401, 0, 0, 0 },
        { 1024, 700, 2048, 1400, 0, 0, 0 }, { 1, 1, 4, 4, 0, 0, 0 },
    };
    for (int i = 0; i < COUNT_OF(four); i++) {
        uint32_t rw, rh, ow = 0, oh = 0, pw = 0, ph = 0, ew = 0, eh = 0;
        read_at(four[i].w, four[i].h, page, &rw, &rh);
        int ok = rw == four[i].rw && rh == four[i].rh;
        if (ok && four[i].own)
            ok = !grid_of(four[i].w, four[i].h, NULL, 2304, &ow, &oh)
                 && !grid_of(four[i].w, four[i].h, page, 2304, &pw, &ph)
                 && !grid_at(four[i].w, four[i].h, 2048, 1000, 2304, &ew, &eh)
                 && ow * oh == four[i].own && pw * ph == four[i].page && ew * eh == four[i].to_edge;
        g_n++;
        if (!ok) {
            g_bad++;
            printf("FAIL floor: %ux%u as a page reads at %ux%u, %u tokens (own %u, to 2048 %u)\n",
                   four[i].w, four[i].h, rw, rh, pw * ph, ow * oh, ew * eh);
        }
    }

    /* Every size up to 63 px a side and every 16th past that, under 2048,
     * as a page: with a long side of 512 or more, its long side is 2048 and
     * its short side within half a pixel of the aspect's, on the same side,
     * and under 512 both sides four times its own; past 200:1 where it is past
     * it at its own size, and inside it where it is well inside, at 190:1;
     * and inside the line, its grid within the budget. */
    int bad = 0, n = 0;
    for (uint32_t w = 1; w < 2048; w += w < 64 ? 1 : 16)
        for (uint32_t h = 1; h < 2048; h += h < 64 ? 1 : 16) {
            uint32_t rw, rh, lo = w < h ? w : h, hi = w < h ? h : w;
            read_at(w, h, page, &rw, &rh);
            uint32_t s = w >= h ? rh : rw, l = w >= h ? rw : rh;
            double want = (double)lo * 2048.0 / (double)hi;
            int ok = hi >= 512 ? l == 2048 && (w >= h) == (rw >= rh) && s >= 1 && fabs((double)s - want) <= 0.5
                               : rw == 4 * w && rh == 4 * h;
            ok = ok && (!past_line(w, h) || past_line(rw, rh)) && (hi > 190ull * lo || !past_line(rw, rh));
            for (int k = 0; k < 2 && ok && !past_line(rw, rh); k++) {
                uint32_t gw, gh;
                ok = !grid_of(w, h, page, budgets[k], &gw, &gh) && (uint64_t)gw * gh <= budgets[k];
            }
            n++;
            if (!ok && ++bad <= 5) printf("FAIL floor: %ux%u reads at %ux%u\n", w, h, rw, rh);
        }
    g_n++;
    if (bad || n < 30000) { g_bad++; printf("FAIL floor: %d of %d sizes read wrong\n", bad, n); }

    /* the line itself: a strip past 200:1 is past it read as a page too,
     * and one at 100:1 inside it both ways. Where the long side goes to 2048
     * the short side's pixel moves it: read there a 10-px side is 204.8:1,
     * so 10 x 1960 (196:1) is past it as a page, as the same strip at 2048,
     * 10 x 2048, is at its own size, and so is 5 x 999 (199.8:1), which is
     * read there. Under 512 the aspect is kept exactly: 2 x 399 is inside
     * both ways, 2 x 401 past both ways. */
    static const struct { uint32_t w, h; int own, page; } line[] = {
        { 10, 2001, 1, 1 }, { 2001, 10, 1, 1 }, { 7, 1500, 1, 1 }, { 1, 300, 1, 1 },
        { 20, 2000, 0, 0 }, { 2000, 20, 0, 0 }, { 10, 1960, 0, 1 }, { 10, 2048, 1, 1 },
        { 5, 999, 0, 1 }, { 5, 1001, 1, 1 }, { 2, 399, 0, 0 }, { 2, 401, 1, 1 },
    };
    for (int i = 0; i < COUNT_OF(line); i++) {
        uint32_t rw, rh;
        read_at(line[i].w, line[i].h, page, &rw, &rh);
        int own = past_line(line[i].w, line[i].h), as_page = past_line(rw, rh);
        g_n++;
        if (own != line[i].own || as_page != line[i].page) {
            g_bad++;
            printf("FAIL floor: %ux%u is %s 200:1 at its own size and %s it read as a page, at %ux%u\n",
                   line[i].w, line[i].h, own ? "past" : "inside", as_page ? "past" : "inside", rw, rh);
        }
    }
    pn_ocr_free(&o);
}

int main(void) {
    parsing();
    newer();
    slots();
    bare();
    caps();
    asked();
    named();
    turns();
    floor_requests();
    floor_grids();
    if (pn_ocr_input_name(2) || pn_ocr_out_name(-1) || pn_ocr_out_name(PN_OCR_LAYOUT + 1)
        || !is(pn_ocr_out_name(PN_OCR_MARKDOWN), "markdown") || !is(pn_ocr_out_name(PN_OCR_JSON), "json")
        || !is(pn_ocr_out_name(PN_OCR_BLOCKS), "blocks") || !is(pn_ocr_out_name(PN_OCR_LAYOUT), "layout")
        || pn_ocr_slot_name(PN_OCR_NO_SLOT) || !is(pn_ocr_slot_name(PN_OCR_QUESTION), "question")
        || pn_ocr_alone(NULL)) {
        g_bad++;
        printf("FAIL the names of the enums\n");
    }
    g_n++;
    printf("ocrcheck: %d of %d ok\n", g_n - g_bad, g_n);
    return g_bad ? 1 : 0;
}
