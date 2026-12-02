/* What the chat templates need to write tools and tool calls the way the
 * checkpoint's Jinja does (core/chat_tools.c). Internal to core/chat*.c. */
#ifndef PN_CHAT_TOOLS_H
#define PN_CHAT_TOOLS_H

#include "json.h"
#include <stddef.h>

/* a growable string */
typedef struct { char *p; size_t n, cap; } pn_str;

void pn_str_put(pn_str *s, const char *b, size_t n);
void pn_str_puts(pn_str *s, const char *z);
void pn_str_free(pn_str *s);

/* Python's json.dumps(x, ensure_ascii=False), which is what transformers
 * puts behind Jinja's `tojson`: ", " and ": " between members, keys in the
 * order given, non-ASCII written as it is, and a number as Python wrote it -
 * 1 for an integer, the shortest repr for a float (1.0, 0.1, 1e-05). */
void pn_dumps(pn_str *s, pn_json_doc *d, pn_json_node *n);
/* The same with `separators=(',', ':')`: no space after either, which is how
 * Spark-X2.6 writes its tools. */
void pn_dumps_compact(pn_str *s, pn_json_doc *d, pn_json_node *n);
void pn_dumps_str(pn_str *s, const char *str);
/* A double as json.dumps writes a float: the fewest digits that read back. */
void pn_dumps_num(pn_str *s, double v);
/* json.dumps(x, ensure_ascii=False, indent=n), which is how d1 writes a
 * state (core/decide.c): the same spelling of every value, each member on a
 * line of its own `n` spaces deeper than its container, "," ending the line
 * and ": " after a key, and an empty container as {} or []. */
void pn_dumps_indent(pn_str *s, pn_json_doc *d, pn_json_node *n, int indent, int depth);
/* Jinja's `|string` of a value, which is Python's str(): a string as it is,
 * True, False and None capitalised, numbers as json.dumps writes them. A
 * mapping or a list is not asked for here; every template sends those to
 * tojson. */
void pn_pystr(pn_str *s, pn_json_doc *d, pn_json_node *n);

/* One call's arguments in Qwen3.5's tagged form, a "<parameter=K>\nV\n
 * </parameter>\n" per member in the order given: a string value raw, a
 * mapping or a list as tojson, anything else as `py` says - Python's str()
 * (Qwen3.5, Granite 4.2) or tojson (MiMo, whose replay also drops every
 * newline, `nl` 0). `args` must be an object. */
void pn_tool_args_tagged(pn_str *s, pn_json_doc *d, pn_json_node *args, int nl, int py);

/* One call's arguments as LFM2.5's Python call writes them, "k=V" joined by
 * ", ": a string in single quotes with \\, \', \n and \r escaped, a mapping
 * or a list as tojson, anything else as Python's str(). `plain` is the
 * Jinja's other revision (LFM2.5-230M's and LFM2.5-8B-A1B's): a string in
 * single quotes as it is, a mapping as tojson and anything else, a list
 * included, as Python's str(). `args` must be an object. */
void pn_tool_args_py(pn_str *s, pn_json_doc *d, pn_json_node *args, int plain);

/* Python's repr() of a value, which is what Jinja's `|string` writes for a
 * mapping or a list: single quotes unless the string holds one and no double
 * quote, True, False and None, ", " and ": " between members. */
void pn_pyrepr(pn_str *s, pn_json_doc *d, pn_json_node *n);

/* Gemma 4's dialect (render_gemma4). A value as its format_argument writes it:
 * a string between <|"|> tokens, verbatim; a mapping's keys sorted, bare or
 * quoted the same way; no spaces anywhere. And a tool as
 * format_function_declaration writes it: declaration:NAME{description:...,
 * parameters:{properties:{...},required:[...],type:<|"|>OBJECT<|"|>}}, each
 * property reduced to the keys that template keeps. */
void pn_gemma_value(pn_str *s, pn_json_doc *d, pn_json_node *n, int escape_keys);
void pn_gemma_decl(pn_str *s, pn_json_doc *d, pn_json_node *tool);

/* K2-Horizon's tool presentation, its template's default: each tool as
 * Markdown - "## name", its description, "**Parameters**" and a bullet per
 * parameter, nested ones indented - inside <ifm|tools>, or, where a tool uses
 * what the Markdown cannot show, the whole list as JSON, as the template
 * falls back. Returns 1 when the Markdown would need a $ref inlined, which
 * this does not do (the server refuses such tools). */
int pn_k2_tools(pn_str *s, pn_json_doc *d, pn_json_node *tools);

#endif
