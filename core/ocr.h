/* An OCR file's tasks (core/ocr.c): the prompts its model card gives, each
 * with what the model reads and what it writes, carried in the file as the
 * ocr.tasks metadata and read once at load, the cap on each one's answer and
 * how far a page task enlarges a small page.
 *
 *   const pn_ocr_task *t = pn_ocr_find(m->ocr, "table");
 *   char *prompt = pn_ocr_prompt(t, user_text, why, sizeof why);
 *   int most = pn_ocr_max_tokens(t);
 *   pn_image img = { w, h, rgb, pn_ocr_page_edge(t), pn_ocr_page_scale(t) };
 */
#ifndef PN_OCR_H
#define PN_OCR_H

#include <stddef.h>
#include <stdint.h>

enum { PN_OCR_MAX = 16 };                        /* tasks in one file, kept and left out */
enum { PN_OCR_ID = 24 };                         /* an id's bytes, its NUL among them */
enum { PN_OCR_PAGE, PN_OCR_REGION };             /* pn_ocr_task.input */
enum { PN_OCR_NO_SLOT, PN_OCR_FIELDS, PN_OCR_QUESTION };

/* pn_ocr_task.out: the form a task's answer comes in, a promise to a client
 * about how to read and draw it. The engine sends every kind as the model
 * writes it, but for a table in OTSL, which out.tables governs (core/otsl.h).
 *
 *   markdown  a page as Markdown, its formulas in LaTeX and its tables in HTML.
 *   text      plain text: a region read, or a short answer.
 *   table     one table (Xiaomi-OCR-0's in OTSL, so HTML once rewritten).
 *   latex     one formula in LaTeX.
 *   json      a JSON object: the fields asked for, or with none asked, the
 *             ones the model finds.
 *   blocks    LightOnOCR-3's grounding answer: Markdown in which each block
 *             opens with ![label](x0,y0,x1,y1), the box in thousandths of the
 *             picture's width and height (the page, or the region cut from
 *             it), and the label one of the card's 16: text, title, list,
 *             table, image, chart, formula, caption, header, footer,
 *             page_number, footnote, code, aside_text, header_image,
 *             footer_image. A + after the label marks a paragraph continued
 *             from an earlier block. The block's text follows: on the same
 *             line in the model's answers, on the next in the card's example,
 *             so a reader takes either. An image block's text is a short
 *             description and a chart's an HTML table of its data.
 *   layout    OvisOCR3's document_structured and document_layout answers: a
 *             JSON array of {"bbox": [x0, y0, x1, y1], "category": label,
 *             "content": text} in reading order, content absent for
 *             document_layout. The boxes are on 0 to 1000 of the picture's
 *             width and height (the card says [0, 1000)); the 24 labels are
 *             the ones the two prompts list (tools/pinfer_tools/
 *             gendefaults.py); content is LaTeX for a formula, an HTML table
 *             for a table, an <img> naming its box for a picture or a chart,
 *             and Markdown for the rest. The model writes the array
 *             pretty-printed, one value to a line.
 */
enum { PN_OCR_MARKDOWN, PN_OCR_TEXT, PN_OCR_TABLE, PN_OCR_LATEX, PN_OCR_JSON,
       PN_OCR_BLOCKS, PN_OCR_LAYOUT };

typedef struct {
    char  id[PN_OCR_ID], label[48];
    int   input, out, slot;
    char *prompt;          /* the card's text, {fields} or {question} where the slot goes;
                            * empty for a task that sends the picture alone */
    char *bare;            /* sent instead when the slot is left empty, or NULL */
} pn_ocr_task;

/* A task left out: a newer pinfer's, well formed but naming something this
 * build does not know. */
typedef struct {
    char id[PN_OCR_ID];
    char why[64];          /* the first such thing: `out "chart" needs a newer pinfer` */
} pn_ocr_left;

typedef struct pn_ocr {
    int n, n_left;
    pn_ocr_task t[PN_OCR_MAX];
    pn_ocr_left left[PN_OCR_MAX];   /* in the list's order, as t is */
} pn_ocr;

/* Parses ocr.tasks (docs/MEMORY_SAFETY.md): a JSON list of 1 to PN_OCR_MAX
 * objects of strings, each with an id, a label, an input, an out and a
 * prompt, and optionally a slot and a bare prompt, every string bounded and
 * free of control characters a terminal would act on. A prompt may be empty,
 * where there is no slot to hold: that task sends the picture alone, which is
 * how LightOnOCR-3's card asks for a page's text.
 *
 * A key, an id and an input, out or slot are names: 1 to PN_OCR_ID - 1 of
 * a-z, 0-9, _ and -. A task that is well formed but carries a key, or an
 * input, out or slot, this build has no meaning for is a newer pinfer's: it
 * goes in o->left, with the first such name, and the rest load. A file can
 * reach a board on a USB stick sooner than a newer pinfer can, and this way
 * it runs the tasks this build knows. Anything malformed still refuses the
 * whole list, a left-out task's too.
 *
 * 0 ok, o->n then 0 when every task was left out; else -1 with a sentence in
 * `why`. */
int  pn_ocr_parse(const char *json, pn_ocr *o, char *why, size_t why_n);
void pn_ocr_free(pn_ocr *o);
const pn_ocr_task *pn_ocr_find(const pn_ocr *o, const char *id);
const char *pn_ocr_input_name(int input);
const char *pn_ocr_out_name(int out);
const char *pn_ocr_slot_name(int slot);

/* The first task that sends the picture alone, its prompt empty, or NULL; o
 * may be NULL. A picture sent with no text is that task, which is why a file
 * that has one carries no image.prompt (core/model.c). */
const pn_ocr_task *pn_ocr_alone(const pn_ocr *o);

/* The file's own task for a page: the one a picture sent with no text runs,
 * and the one one picture with no task named is read as whatever its text
 * (pn_ocr_turn). It is the task whose prompt is `ask`, the file's
 * image.prompt, or with no `ask` the one that sends the picture alone. NULL
 * when there is neither, or when `ask` is no task's prompt but a question of
 * the file's own; o may be NULL. For each of the three OCR files it is the
 * Markdown document task (tests/ocrcheck.c). */
const pn_ocr_task *pn_ocr_bare(const pn_ocr *o, const char *ask);

/* The most tokens an answer to task `t` runs to when nothing else says: 12288
 * for a layout (out blocks or layout), 6144 for every other kind, and -1, no
 * cap, for t NULL, an answer that is no task's. The command line takes it
 * where -n is not given, serve where a request names no max_tokens, and
 * /v1/models lists it with each task for the web page. The measurements
 * behind both numbers are in core/ocr.c. */
int pn_ocr_max_tokens(const pn_ocr_task *t);

/* How task `t` enlarges a small picture (pn_image.edge and .scale): for a
 * task whose input is a page, a long edge under 2048 px is scaled up toward
 * 2048 by 4x at the most, so a page of 512 px or more is read as the same
 * page at 2048 would be and a 256-px one at 1024; for a region and for t
 * NULL, a picture that is no task's, 0 and 0, its own size. The command line
 * and serve take them for the task a request is (--task, pn_ocr_turn,
 * pn_ocr_request), unless it asks for every picture at its own size
 * (--no-enlarge, "enlarge": false), and /v1/models lists them for the web
 * page as page_edge and page_scale. The measurements behind both are in
 * core/ocr.c. */
uint32_t pn_ocr_page_edge(const pn_ocr_task *t);
uint32_t pn_ocr_page_scale(const pn_ocr_task *t);

/* The task an OpenAI-style chat request asks for, `msgs` its messages: one
 * user turn, beside none but system turns, holding one picture (pn_ocr_turn),
 * whatever text parts come with it. NULL for anything else: a conversation,
 * or a turn that is no task's; o may be NULL. serve caps such a request's
 * answer (pn_ocr_max_tokens). */
struct pn_json_doc;
struct pn_json_node;
const pn_ocr_task *pn_ocr_asked(const pn_ocr *o, struct pn_json_doc *d, struct pn_json_node *msgs,
                                const char *image_prompt);

/* The task one user turn is when it names none: with one picture, the file's
 * own task for a page (pn_ocr_bare of image_prompt), whatever text comes with
 * it, and NULL for no picture or two. The text is the client's and goes to
 * the model as written; what it says never decides the task, so a task's
 * prompt word for word is no different from any other words. The picture and
 * the answer get the task's handling: its enlarging, its cap and its form.
 * A request names another task to have another (--task, pn_ocr_request).
 * serve reads a request's turn with it (pn_ocr_asked) and the command line
 * its prompt and --image, so the same request is the same task to both. */
const pn_ocr_task *pn_ocr_turn(const pn_ocr *o, int pictures, const char *image_prompt);

/* The task a request to serve is, `root` its body: the one it names,
 * "task": ID, a pinfer field beside "tables", as --task names one on the
 * command line; else, null or absent, the one its messages ask
 * (pn_ocr_asked), or none. 0 with *t that task or NULL. -1 with a sentence
 * in `why`, a 400's, for a name that is not a string, or that `name`'s file
 * lacks, which lists the tasks it has, or for any name when it has none
 * this pinfer knows. `why` says the client's id back only where it is a
 * name as the tasks' are, 1 to 23 of a-z, 0-9, _ and -, so it is safe to
 * send as it stands. */
int pn_ocr_request(const pn_ocr *o, const char *name, struct pn_json_doc *d, struct pn_json_node *root,
                   const char *image_prompt, const pn_ocr_task **t, char *why, size_t why_n);

/* The text a task sends, `text` filled into its slot by literal replacement,
 * since prompts contain braces. A question is trimmed and replaces every
 * {question}. Fields are split at commas, fullwidth commas and newlines,
 * trimmed of ASCII white space, empty and repeated names dropped, and
 * written as json.dumps({name: ""}, ensure_ascii=False, indent=4) in place
 * of every {fields}: the schema Xiaomi-OCR-0's card and demo send. An empty
 * slot sends the bare prompt where there is one. A malloc'd string, empty
 * for a task that sends the picture alone, which then goes with no text part
 * at all; or NULL with a sentence in `why` (a task with no slot given text,
 * or a slot left empty with no bare prompt). A client that fills a slot
 * itself does the same to send the same text. */
char *pn_ocr_prompt(const pn_ocr_task *t, const char *text, char *why, size_t why_n);

#endif
