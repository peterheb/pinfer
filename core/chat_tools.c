/* The serialisation a chat template does to a tool, in C.
 *
 * A template that puts tools in the prompt writes each one with Jinja's
 * `tojson`, which transformers replaces with Python's json.dumps(x,
 * ensure_ascii=False), and replays a call's arguments with `tojson` or with
 * `|string`, which is Python's str(). The model was tuned on exactly those
 * bytes, and `pinfer-tools template-check` diffs them id for id, so "valid
 * JSON" is not the bar: the bar is Python's spelling of it.
 *
 * Three things about that spelling are easy to get wrong:
 *
 *   - separators: ", " between members and ": " after a key, and nothing else.
 *   - numbers. Python keeps an integer an integer and a float a float, so 1
 *     and 1.0 are written as sent; and it writes a float in the fewest digits
 *     that read back as the same double, switching to an exponent below 1e-4
 *     and from 1e16 up (0.0001, 1e-05, 1e+16). The parser keeps each
 *     number's spelling for this (core/json.h, num_int).
 *   - strings: ensure_ascii off, so only the quote, the backslash and the
 *     control bytes are escaped, the five with a short form and the rest as
 *     \u00XX in lower case.
 */
#include "chat_tools.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void pn_str_put(pn_str *s, const char *b, size_t n) {
    if (s->n + n + 1 > s->cap) {
        size_t c = s->cap ? s->cap : 256;
        while (c < s->n + n + 1) c *= 2;
        s->p = realloc(s->p, c);
        if (!s->p) { fprintf(stderr, "pinfer: out of memory\n"); exit(1); }
        s->cap = c;
    }
    memcpy(s->p + s->n, b, n);
    s->n += n;
    s->p[s->n] = 0;
}
void pn_str_puts(pn_str *s, const char *z) { pn_str_put(s, z, strlen(z)); }
void pn_str_free(pn_str *s) { free(s->p); s->p = NULL; s->n = s->cap = 0; }

void pn_dumps_str(pn_str *s, const char *str) {
    pn_str_puts(s, "\"");
    for (const unsigned char *p = (const unsigned char *)str; *p; p++) {
        char e[8];
        switch (*p) {
        case '"':  pn_str_puts(s, "\\\""); break;
        case '\\': pn_str_puts(s, "\\\\"); break;
        case '\n': pn_str_puts(s, "\\n");  break;
        case '\r': pn_str_puts(s, "\\r");  break;
        case '\t': pn_str_puts(s, "\\t");  break;
        case '\b': pn_str_puts(s, "\\b");  break;
        case '\f': pn_str_puts(s, "\\f");  break;
        default:
            if (*p < 0x20) { snprintf(e, sizeof e, "\\u%04x", *p); pn_str_puts(s, e); }
            else pn_str_put(s, (const char *)p, 1);
        }
    }
    pn_str_puts(s, "\"");
}

/* float.__repr__: the shortest digits that round-trip, then Python's choice
 * between fixed and exponent notation by where the decimal point falls. */
static void py_float(pn_str *s, double v) {
    char buf[40];
    if (v == 0) { pn_str_puts(s, signbit(v) ? "-0.0" : "0.0"); return; }
    if (!isfinite(v)) { pn_str_puts(s, isnan(v) ? "NaN" : v > 0 ? "Infinity" : "-Infinity"); return; }
    int prec = 1;
    for (; prec < 17; prec++) {
        snprintf(buf, sizeof buf, "%.*e", prec - 1, v);
        if (strtod(buf, NULL) == v) break;
    }
    snprintf(buf, sizeof buf, "%.*e", prec - 1, v);
    /* buf is [-]d[.ddd]e[+-]XX: the digits, and decpt = exponent + 1 */
    const char *p = buf;
    if (*p == '-') { pn_str_puts(s, "-"); p++; }
    char dig[20];
    int nd = 0;
    for (; *p && *p != 'e'; p++) if (*p != '.') dig[nd++] = *p;
    while (nd > 1 && dig[nd - 1] == '0') nd--;
    int decpt = atoi(p + 1) + 1;
    if (decpt > -4 && decpt <= 16) {
        if (decpt <= 0) {
            pn_str_puts(s, "0.");
            for (int i = 0; i < -decpt; i++) pn_str_puts(s, "0");
            pn_str_put(s, dig, (size_t)nd);
        } else if (decpt >= nd) {
            pn_str_put(s, dig, (size_t)nd);
            for (int i = nd; i < decpt; i++) pn_str_puts(s, "0");
            pn_str_puts(s, ".0");
        } else {
            pn_str_put(s, dig, (size_t)decpt);
            pn_str_puts(s, ".");
            pn_str_put(s, dig + decpt, (size_t)(nd - decpt));
        }
    } else {
        pn_str_put(s, dig, 1);
        if (nd > 1) { pn_str_puts(s, "."); pn_str_put(s, dig + 1, (size_t)(nd - 1)); }
        char e[16];
        snprintf(e, sizeof e, "e%c%02d", decpt - 1 < 0 ? '-' : '+', abs(decpt - 1));
        pn_str_puts(s, e);
    }
}

static void py_number(pn_str *s, const pn_json_node *n) {
    if (!n->num_int || !n->lit) { py_float(s, n->v.num); return; }
    /* an int is exact at any size in Python, so its digits are the client's;
     * only -0 reads back as 0 */
    if (n->lit_len == 2 && !memcmp(n->lit, "-0", 2)) { pn_str_puts(s, "0"); return; }
    pn_str_put(s, n->lit, (size_t)n->lit_len);
}

void pn_dumps(pn_str *s, pn_json_doc *d, pn_json_node *n) {
    switch (n->kind) {
    case PNJ_NULL: pn_str_puts(s, "null"); break;
    case PNJ_BOOL: pn_str_puts(s, n->v.bool_ ? "true" : "false"); break;
    case PNJ_NUM:  py_number(s, n); break;
    case PNJ_STR:  pn_dumps_str(s, n->v.str); break;
    case PNJ_ARR: case PNJ_OBJ: {
        int obj = n->kind == PNJ_OBJ, k = 0;
        pn_str_puts(s, obj ? "{" : "[");
        for (int i = n->first; i >= 0; i = d->nodes[i].next, k++) {
            if (k) pn_str_puts(s, ", ");
            if (obj) { pn_dumps_str(s, d->nodes[i].key ? d->nodes[i].key : ""); pn_str_puts(s, ": "); }
            pn_dumps(s, d, &d->nodes[i]);
        }
        pn_str_puts(s, obj ? "}" : "]");
        break;
    }
    }
}

void pn_pystr(pn_str *s, pn_json_doc *d, pn_json_node *n) {
    switch (n->kind) {
    case PNJ_NULL: pn_str_puts(s, "None"); break;
    case PNJ_BOOL: pn_str_puts(s, n->v.bool_ ? "True" : "False"); break;
    case PNJ_STR:  pn_str_puts(s, n->v.str); break;
    default:       pn_dumps(s, d, n); break;
    }
}

void pn_tool_args_tagged(pn_str *s, pn_json_doc *d, pn_json_node *args, int nl, int py) {
    for (int i = args->first; i >= 0; i = d->nodes[i].next) {
        pn_json_node *v = &d->nodes[i];
        pn_str_puts(s, "<parameter=");
        pn_str_puts(s, v->key ? v->key : "");
        pn_str_puts(s, nl ? ">\n" : ">");
        if (v->kind == PNJ_STR || (py && v->kind != PNJ_OBJ && v->kind != PNJ_ARR))
            pn_pystr(s, d, v);
        else
            pn_dumps(s, d, v);
        pn_str_puts(s, nl ? "\n</parameter>\n" : "</parameter>");
    }
}

void pn_tool_args_py(pn_str *s, pn_json_doc *d, pn_json_node *args) {
    int k = 0;
    for (int i = args->first; i >= 0; i = d->nodes[i].next, k++) {
        pn_json_node *v = &d->nodes[i];
        if (k) pn_str_puts(s, ", ");
        pn_str_puts(s, v->key ? v->key : "");
        pn_str_puts(s, "=");
        if (v->kind == PNJ_STR) {
            pn_str_puts(s, "'");
            for (const char *p = v->v.str; *p; p++) {
                switch (*p) {
                case '\\': pn_str_puts(s, "\\\\"); break;
                case '\'': pn_str_puts(s, "\\'"); break;
                case '\n': pn_str_puts(s, "\\n"); break;
                case '\r': pn_str_puts(s, "\\r"); break;
                default:   pn_str_put(s, p, 1);
                }
            }
            pn_str_puts(s, "'");
        } else if (v->kind == PNJ_OBJ || v->kind == PNJ_ARR) {
            pn_dumps(s, d, v);
        } else {
            pn_pystr(s, d, v);
        }
    }
}
