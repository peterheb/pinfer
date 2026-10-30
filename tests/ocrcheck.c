/* core/ocr.c with no model: the ocr.tasks parser against malformed lists,
 * every truncation and random mutations of a valid one, and the text each
 * kind of task sends against what Xiaomi-OCR-0's demo writes for the same
 * input (demo/server.py's build_task_prompt and the MCP server's
 * _schema_prompt: json.dumps(..., ensure_ascii=False, indent=4), whose
 * output for each case below was taken from Python 3).
 *
 *     ./tests/ocrcheck
 *
 * It links ocr.c, json.c and chat_tools.c alone, with the engine calls they
 * make stubbed, so `make check-md-sanitize` builds the same under
 * AddressSanitizer and UndefinedBehaviorSanitizer. */
#include "ocr.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

/* ------------------------------------------------------------ parsing -- */

/* json is refused with `want` in the reason, or with want NULL taken */
static void parse_case(const char *name, const char *json, const char *want) {
    pn_ocr o;
    char why[256] = "";
    int rc = pn_ocr_parse(json, &o, why, sizeof why);
    g_n++;
    if (want ? rc == 0 || !strstr(why, want) : rc != 0) {
        g_bad++;
        printf("FAIL parse %s: rc %d, why \"%s\"\n", name, rc, why);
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

/* a list of n tasks, t0 to t<n-1> */
static char *list_of(int n) {
    size_t cap = 8 + (size_t)n * 96;
    char *s = malloc(cap);
    size_t at = (size_t)snprintf(s, cap, "[");
    for (int i = 0; i < n; i++)
        at += (size_t)snprintf(s + at, cap - at, "%s{\"id\":\"t%d\",\"label\":\"T\",\"input\":\"page\","
                               "\"out\":\"text\",\"prompt\":\"p\"}", i ? "," : "", i);
    snprintf(s + at, cap - at, "]");
    return s;
}

static void case_free(const char *name, char *json, const char *want) {
    parse_case(name, json, want);
    free(json);
}

/* Xiaomi-OCR-0's six, as gendefaults.py writes them */
static const char XIAOMI[] =
    "[{\"id\":\"document\",\"label\":\"Document\",\"input\":\"page\",\"out\":\"markdown\","
    "\"prompt\":\"Extract all information from the main body of the document image and represent it "
    "in markdown format, ignoring headers and footers. Tables should be expressed in OTSL format, "
    "formulas in the document should be represented using LATEX format, and the parsing should be "
    "organized according to the reading order.\"},"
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

/* what a parse that succeeded must hold, whatever it was given */
static int sane(const pn_ocr *o) {
    if (o->n < 1 || o->n > PN_OCR_MAX) return 0;
    for (int i = 0; i < o->n; i++) {
        const pn_ocr_task *t = &o->t[i];
        size_t n = strlen(t->id);
        if (!n || strspn(t->id, "abcdefghijklmnopqrstuvwxyz0123456789_-") != n) return 0;
        if (!*t->label || !t->prompt || !*t->prompt) return 0;
        if (!pn_ocr_input_name(t->input) || !pn_ocr_out_name(t->out)) return 0;
        if (t->slot && !strstr(t->prompt, t->slot == PN_OCR_FIELDS ? "{fields}" : "{question}")) return 0;
        if (t->bare && !t->slot) return 0;
        if (pn_ocr_find(o, t->id) != t) return 0;
    }
    return 1;
}

static void parsing(void) {
    parse_case("Xiaomi's six", XIAOMI, NULL);
    pn_ocr o;
    char why[256];
    if (pn_ocr_parse(XIAOMI, &o, why, sizeof why) || o.n != 6 || !sane(&o)
        || o.t[4].slot != PN_OCR_FIELDS || !o.t[4].bare || o.t[5].slot != PN_OCR_QUESTION
        || o.t[5].bare || o.t[1].input != PN_OCR_REGION || o.t[2].out != PN_OCR_TABLE
        || strcmp(o.t[4].label, "Key information") || pn_ocr_find(&o, "kie") != &o.t[4]
        || pn_ocr_find(&o, "nope")) {
        g_bad++;
        printf("FAIL Xiaomi's six read back wrong\n");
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
    case_free("an unknown key", one("a", "A", "p", ",\"prompts\":\"q\""),
              "task 1: an unknown or repeated key \"prompts\"");
    case_free("a repeated key", one("a", "A", "p", ",\"prompt\":\"q\""),
              "task 1: an unknown or repeated key \"prompt\"");
    case_free("an unknown key with an escape in it", one("a", "A", "p", ",\"\\u001b[2J\":\"q\""),
              "an unknown or repeated key \"?\"");
    parse_case("a number for a label", "[{\"id\":\"a\",\"label\":1,\"input\":\"page\",\"out\":\"text\","
               "\"prompt\":\"p\"}]", "task 1: label is not a string");
    parse_case("input everywhere", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"everywhere\","
               "\"out\":\"text\",\"prompt\":\"p\"}]", "task 1: input is page or region");
    parse_case("out html", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"html\","
               "\"prompt\":\"p\"}]", "task 1: out is markdown, text, table, latex or json");
    case_free("slot schema", one("a", "A", "{fields}", ",\"slot\":\"schema\""),
              "task 1: slot is fields or question");
    case_free("a question slot and no {question}", one("a", "A", "p", ",\"slot\":\"question\""),
              "task 1: its prompt has no {question} for its slot");
    case_free("a fields slot and no {fields}", one("a", "A", "{question}", ",\"slot\":\"fields\""),
              "task 1: its prompt has no {fields} for its slot");
    case_free("a bare prompt and no slot", one("a", "A", "p", ",\"bare\":\"q\""),
              "task 1: a bare prompt is for a task with a slot");
    case_free("an empty bare prompt", one("a", "A", "{question}", ",\"slot\":\"question\",\"bare\":\"\""),
              "task 1: a prompt is 1 to 8192 bytes");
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
              "task 1: a prompt is 1 to 8192 bytes");
    case_free("a carriage return in a prompt", one("a", "A", "p\\r", ""),
              "task 1: a prompt is 1 to 8192 bytes");
    case_free("a tab and a newline in a prompt", one("a", "A", "p\\tq\\nr", ""), NULL);
    case_free("an empty prompt", one("a", "A", "", ""), "task 1: a prompt is 1 to 8192 bytes");
    parse_case("a NUL in a prompt", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"text\","
               "\"prompt\":\"p\\u0000q\"}]", "\\u0000");
    parse_case("a lone surrogate", "[{\"id\":\"a\",\"label\":\"A\",\"input\":\"page\",\"out\":\"text\","
               "\"prompt\":\"p\\ud800\"}]", "surrogate");
    parse_case("invalid UTF-8", "[{\"id\":\"a\",\"label\":\"A\xff\",\"input\":\"page\",\"out\":\"text\","
               "\"prompt\":\"p\"}]", "UTF-8");

    /* the bounds, at them and one past */
    char *s;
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
    case_free("a prompt of 8193", one("a", "A", s = run_of('p', 8193), ""), "task 1: a prompt is 1 to 8192");
    free(s);

    /* every truncation of a valid list is refused, and stays in bounds */
    size_t n = strlen(XIAOMI);
    char *cut = malloc(n + 1);
    int taken = 0;
    for (size_t k = 0; k < n; k++) {
        memcpy(cut, XIAOMI, k);
        cut[k] = 0;
        if (!pn_ocr_parse(cut, &o, why, sizeof why)) { taken++; pn_ocr_free(&o); }
    }
    g_n++;
    if (taken) { g_bad++; printf("FAIL %d truncations of Xiaomi's six were taken\n", taken); }

    /* random mutations: a byte replaced by one JSON or a terminal cares
     * about. Each parse either fails or holds what a parse promises. */
    static const unsigned char pick[] = { '"', ',', ':', '{', '}', '[', ']', '\\', ' ', 'a', 'Z', '0',
                                          0x1b, 0x7f, 0xc2, 0x9b, 0xef, 0x00, '\n', 'u' };
    unsigned seed = 12345;
    int insane = 0;
    for (int i = 0; i < 20000; i++) {
        memcpy(cut, XIAOMI, n + 1);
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
    if (insane) { g_bad++; printf("FAIL %d mutations parsed to tasks that break the promise\n", insane); }
    free(cut);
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
    fill_case(&o, "table", "with text", "and the caption", NULL, "the table task takes no text");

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

int main(void) {
    parsing();
    slots();
    if (pn_ocr_input_name(2) || pn_ocr_out_name(-1) || pn_ocr_slot_name(PN_OCR_NO_SLOT)
        || strcmp(pn_ocr_slot_name(PN_OCR_QUESTION), "question")) {
        g_bad++;
        printf("FAIL the names of the enums\n");
    }
    g_n++;
    printf("ocrcheck: %d of %d ok\n", g_n - g_bad, g_n);
    return g_bad ? 1 : 0;
}
