/* An OCR file's tasks (core/ocr.c): the prompts its model card gives, each
 * with what the model reads and what it writes, carried in the file as the
 * ocr.tasks metadata and read once at load.
 *
 *   const pn_ocr_task *t = pn_ocr_find(m->ocr, "table");
 *   char *prompt = pn_ocr_prompt(t, user_text, why, sizeof why);
 */
#ifndef PN_OCR_H
#define PN_OCR_H

#include <stddef.h>

enum { PN_OCR_MAX = 16 };                        /* tasks in one file */
enum { PN_OCR_PAGE, PN_OCR_REGION };             /* pn_ocr_task.input */
enum { PN_OCR_MARKDOWN, PN_OCR_TEXT, PN_OCR_TABLE, PN_OCR_LATEX, PN_OCR_JSON };
enum { PN_OCR_NO_SLOT, PN_OCR_FIELDS, PN_OCR_QUESTION };

typedef struct {
    char  id[24], label[48];
    int   input, out, slot;
    char *prompt;          /* the card's text, {fields} or {question} where the slot goes */
    char *bare;            /* sent instead when the slot is left empty, or NULL */
} pn_ocr_task;

typedef struct pn_ocr {
    int n;
    pn_ocr_task t[PN_OCR_MAX];
} pn_ocr;

/* Parses ocr.tasks strictly (docs/MEMORY_SAFETY.md): a JSON list of 1 to
 * PN_OCR_MAX objects, each with an id, a label, an input, an out and a
 * prompt, and optionally a slot and a bare prompt, every string bounded and
 * free of control characters a terminal would act on. 0 ok, else -1 with a
 * sentence in `why`. */
int  pn_ocr_parse(const char *json, pn_ocr *o, char *why, size_t why_n);
void pn_ocr_free(pn_ocr *o);
const pn_ocr_task *pn_ocr_find(const pn_ocr *o, const char *id);
const char *pn_ocr_input_name(int input);
const char *pn_ocr_out_name(int out);
const char *pn_ocr_slot_name(int slot);

/* The text a task sends, `text` filled into its slot by literal replacement,
 * since prompts contain braces. A question is trimmed and replaces every
 * {question}. Fields are split at commas, fullwidth commas and newlines,
 * trimmed of ASCII white space, empty and repeated names dropped, and
 * written as json.dumps({name: ""}, ensure_ascii=False, indent=4) in place
 * of every {fields}: the schema Xiaomi-OCR-0's card and demo send. An empty
 * slot sends the bare prompt where there is one. A malloc'd string, or NULL
 * with a sentence in `why` (a task with no slot given text, or a slot left
 * empty with no bare prompt). A client that fills a slot itself does the
 * same to send the same text. */
char *pn_ocr_prompt(const pn_ocr_task *t, const char *text, char *why, size_t why_n);

#endif
