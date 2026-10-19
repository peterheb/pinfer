/* Decisions: a state and named questions in, a distribution per question out,
 * and no token generated (core/decide.c). Internal to core/cli.c and, later,
 * core/serve.c. */
#ifndef PN_DECIDE_H
#define PN_DECIDE_H

#include "pinfer.h"
#include "json.h"
#include "chat_tools.h"

/* One request in the Decision Index's shape, {"state", "questions": {name:
 * {"type", "instructions", "criteria"}}, "images": [path]}, answered into
 * `out` as {"answers": {...}, "usage": {...}} the way Liquid's d1 code
 * answers it. `ids` also writes each question's prompt as token ids, which is
 * what tests/decidecmp.py diffs against the reference. 0 ok, else -1 and a
 * sentence in `why`. */
int pn_decide(pn_model *m, pn_ctx *c, pn_json_doc *d, pn_json_node *req, int ids,
              pn_str *out, char *why, size_t why_n);

#endif
