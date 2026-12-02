/* The serialization a chat template does to a tool, in C.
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
#include "pinfer.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

/* The pieces are request text (a decision's state, a tool's arguments), so
 * the sum and the doubling are checked: past SIZE_MAX / 2 it grows to what
 * is needed, as docs/MEMORY_SAFETY.md asks of every file- or request-sized
 * buffer. */
void pn_str_put(pn_str *s, const char *b, size_t n) {
    size_t need = pn_size_add(pn_size_add(s->n, n, "string"), 1, "string");
    if (need > s->cap) {
        size_t c = s->cap ? s->cap : 256;
        while (c < need) c = c > SIZE_MAX / 2 ? need : c * 2;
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

void pn_dumps_num(pn_str *s, double v) { py_float(s, v); }

static void py_number(pn_str *s, const pn_json_node *n) {
    if (!n->num_int || !n->lit) { py_float(s, n->v.num); return; }
    /* an int is exact at any size in Python, so its digits are the client's;
     * only -0 reads back as 0 */
    if (n->lit_len == 2 && !memcmp(n->lit, "-0", 2)) { pn_str_puts(s, "0"); return; }
    pn_str_put(s, n->lit, (size_t)n->lit_len);
}

/* json.dumps with `separators=(item, key)` */
static void dumps_sep(pn_str *s, pn_json_doc *d, pn_json_node *n,
                      const char *item, const char *key) {
    switch (n->kind) {
    case PNJ_NULL: pn_str_puts(s, "null"); break;
    case PNJ_BOOL: pn_str_puts(s, n->v.bool_ ? "true" : "false"); break;
    case PNJ_NUM:  py_number(s, n); break;
    case PNJ_STR:  pn_dumps_str(s, n->v.str); break;
    case PNJ_ARR: case PNJ_OBJ: {
        int obj = n->kind == PNJ_OBJ, k = 0;
        pn_str_puts(s, obj ? "{" : "[");
        for (int i = n->first; i >= 0; i = d->nodes[i].next, k++) {
            if (k) pn_str_puts(s, item);
            if (obj) { pn_dumps_str(s, d->nodes[i].key ? d->nodes[i].key : ""); pn_str_puts(s, key); }
            dumps_sep(s, d, &d->nodes[i], item, key);
        }
        pn_str_puts(s, obj ? "}" : "]");
        break;
    }
    }
}

void pn_dumps(pn_str *s, pn_json_doc *d, pn_json_node *n) { dumps_sep(s, d, n, ", ", ": "); }
void pn_dumps_compact(pn_str *s, pn_json_doc *d, pn_json_node *n) { dumps_sep(s, d, n, ",", ":"); }

void pn_dumps_indent(pn_str *s, pn_json_doc *d, pn_json_node *n, int indent, int depth) {
    if ((n->kind != PNJ_ARR && n->kind != PNJ_OBJ) || n->first < 0) { pn_dumps(s, d, n); return; }
    int obj = n->kind == PNJ_OBJ, k = 0;
    pn_str_puts(s, obj ? "{" : "[");
    for (int i = n->first; i >= 0; i = d->nodes[i].next, k++) {
        pn_str_puts(s, k ? ",\n" : "\n");
        for (int j = 0; j < indent * (depth + 1); j++) pn_str_puts(s, " ");
        if (obj) { pn_dumps_str(s, d->nodes[i].key ? d->nodes[i].key : ""); pn_str_puts(s, ": "); }
        pn_dumps_indent(s, d, &d->nodes[i], indent, depth + 1);
    }
    pn_str_puts(s, "\n");
    for (int j = 0; j < indent * depth; j++) pn_str_puts(s, " ");
    pn_str_puts(s, obj ? "}" : "]");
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

void pn_tool_args_py(pn_str *s, pn_json_doc *d, pn_json_node *args, int plain) {
    int k = 0;
    for (int i = args->first; i >= 0; i = d->nodes[i].next, k++) {
        pn_json_node *v = &d->nodes[i];
        if (k) pn_str_puts(s, ", ");
        pn_str_puts(s, v->key ? v->key : "");
        pn_str_puts(s, "=");
        if (plain) {
            if (v->kind == PNJ_STR) { pn_str_puts(s, "'"); pn_str_puts(s, v->v.str); pn_str_puts(s, "'"); }
            else if (v->kind == PNJ_OBJ) pn_dumps(s, d, v);
            else pn_pyrepr(s, d, v);
        } else if (v->kind == PNJ_STR) {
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

/* ------------------------------------------------------- Python's repr -- */

/* What str.isprintable() says no to, for repr: Cc, Cf, Zs but the space, Zl,
 * Zp and the private-use planes. Unassigned code points (Cn) are left out -
 * they would need Unicode's tables - and are written as they are. */
static int py_unprintable(uint32_t c) {
    static const uint32_t R[][2] = {
        { 0x0000, 0x001f }, { 0x007f, 0x00a0 }, { 0x00ad, 0x00ad }, { 0x0600, 0x0605 },
        { 0x061c, 0x061c }, { 0x06dd, 0x06dd }, { 0x070f, 0x070f }, { 0x08e2, 0x08e2 },
        { 0x1680, 0x1680 }, { 0x180e, 0x180e }, { 0x2000, 0x200f }, { 0x2028, 0x202f },
        { 0x205f, 0x2064 }, { 0x2066, 0x206f }, { 0x3000, 0x3000 }, { 0xd800, 0xf8ff },
        { 0xfeff, 0xfeff }, { 0xfff9, 0xfffb }, { 0x110bd, 0x110bd }, { 0x110cd, 0x110cd },
        { 0x13430, 0x1343f }, { 0x1bca0, 0x1bca3 }, { 0x1d173, 0x1d17a }, { 0xe0001, 0xe0001 },
        { 0xe0020, 0xe007f }, { 0xf0000, 0x10ffff },
    };
    for (size_t i = 0; i < sizeof R / sizeof R[0]; i++)
        if (c >= R[i][0] && c <= R[i][1]) return 1;
    return 0;
}

/* repr(str): single quotes unless the string holds one and no double quote,
 * backslash escapes for the quote, the backslash, \t \n \r, and \x, \u or \U
 * for whatever is not printable. */
static void py_repr_str(pn_str *s, const char *str) {
    const unsigned char *p = (const unsigned char *)str;
    char q = strchr(str, '\'') && !strchr(str, '"') ? '"' : '\'';
    pn_str_put(s, &q, 1);
    while (*p) {
        uint32_t c = *p;
        int n = 1;
        if (c >= 0xf0 && p[1] && p[2] && p[3]) { c = (uint32_t)(c & 7) << 18 | (uint32_t)(p[1] & 63) << 12 | (uint32_t)(p[2] & 63) << 6 | (p[3] & 63); n = 4; }
        else if (c >= 0xe0 && p[1] && p[2]) { c = (uint32_t)(c & 15) << 12 | (uint32_t)(p[1] & 63) << 6 | (p[2] & 63); n = 3; }
        else if (c >= 0xc0 && p[1]) { c = (uint32_t)(c & 31) << 6 | (p[1] & 63); n = 2; }
        char e[16];
        if (c == (uint32_t)q || c == '\\') { e[0] = '\\'; e[1] = (char)c; pn_str_put(s, e, 2); }
        else if (c == '\t') pn_str_puts(s, "\\t");
        else if (c == '\n') pn_str_puts(s, "\\n");
        else if (c == '\r') pn_str_puts(s, "\\r");
        else if (py_unprintable(c)) {
            if (c <= 0xff) snprintf(e, sizeof e, "\\x%02x", c);
            else if (c <= 0xffff) snprintf(e, sizeof e, "\\u%04x", c);
            else snprintf(e, sizeof e, "\\U%08x", c);
            pn_str_puts(s, e);
        } else pn_str_put(s, (const char *)p, (size_t)n);
        p += n;
    }
    pn_str_put(s, &q, 1);
}

void pn_pyrepr(pn_str *s, pn_json_doc *d, pn_json_node *n) {
    switch (n->kind) {
    case PNJ_STR: py_repr_str(s, n->v.str); break;
    case PNJ_ARR: case PNJ_OBJ: {
        int obj = n->kind == PNJ_OBJ, k = 0;
        pn_str_puts(s, obj ? "{" : "[");
        for (int i = n->first; i >= 0; i = d->nodes[i].next, k++) {
            if (k) pn_str_puts(s, ", ");
            if (obj) { py_repr_str(s, d->nodes[i].key ? d->nodes[i].key : ""); pn_str_puts(s, ": "); }
            pn_pyrepr(s, d, &d->nodes[i]);
        }
        pn_str_puts(s, obj ? "}" : "]");
        break;
    }
    default: pn_pystr(s, d, n); break;
    }
}

/* ------------------------------------------------------------ Gemma 4 -- */

#define GQ "<|\"|>"             /* Gemma 4's string quote, one added token */

/* An object's members in Jinja's dictsort order: by key, case folded (ASCII),
 * ties in the order given. Fills `idx` with node indices; returns how many. */
static int dictsort(pn_json_doc *d, pn_json_node *o, int *idx, int max) {
    int n = 0;
    for (int i = o->first; i >= 0 && n < max; i = d->nodes[i].next) {
        const char *k = d->nodes[i].key ? d->nodes[i].key : "";
        int j = n++;
        while (j > 0) {
            const char *a = d->nodes[idx[j - 1]].key ? d->nodes[idx[j - 1]].key : "";
            const unsigned char *x = (const unsigned char *)a, *y = (const unsigned char *)k;
            while (*x && tolower(*x) == tolower(*y)) { x++; y++; }
            if (tolower(*x) <= tolower(*y)) break;
            idx[j] = idx[j - 1];
            j--;
        }
        idx[j] = i;
    }
    return n;
}

#define MAX_KEYS 256

void pn_gemma_value(pn_str *s, pn_json_doc *d, pn_json_node *n, int escape_keys) {
    switch (n->kind) {
    case PNJ_NULL: pn_str_puts(s, "null"); break;
    case PNJ_BOOL: pn_str_puts(s, n->v.bool_ ? "true" : "false"); break;
    case PNJ_NUM:  py_number(s, n); break;
    case PNJ_STR:  pn_str_puts(s, GQ); pn_str_puts(s, n->v.str); pn_str_puts(s, GQ); break;
    case PNJ_OBJ: {
        int idx[MAX_KEYS], m = dictsort(d, n, idx, MAX_KEYS);
        pn_str_puts(s, "{");
        for (int i = 0; i < m; i++) {
            if (i) pn_str_puts(s, ",");
            const char *k = d->nodes[idx[i]].key ? d->nodes[idx[i]].key : "";
            if (escape_keys) { pn_str_puts(s, GQ); pn_str_puts(s, k); pn_str_puts(s, GQ); }
            else pn_str_puts(s, k);
            pn_str_puts(s, ":");
            pn_gemma_value(s, d, &d->nodes[idx[i]], escape_keys);
        }
        pn_str_puts(s, "}");
        break;
    }
    case PNJ_ARR: {
        int k = 0;
        pn_str_puts(s, "[");
        for (int i = n->first; i >= 0; i = d->nodes[i].next, k++) {
            if (k) pn_str_puts(s, ",");
            pn_gemma_value(s, d, &d->nodes[i], escape_keys);
        }
        pn_str_puts(s, "]");
        break;
    }
    }
}

/* value['k'] as Jinja reads it: NULL - undefined - unless value is a mapping */
static pn_json_node *jget(pn_json_doc *d, pn_json_node *v, const char *k) {
    return v && v->kind == PNJ_OBJ ? pn_json_get(d, v, k) : NULL;
}
/* and as a test: undefined, none, false, 0, "" and empty containers are false */
static int truthy(const pn_json_node *v) {
    if (!v) return 0;
    switch (v->kind) {
    case PNJ_NULL: return 0;
    case PNJ_BOOL: return v->v.bool_;
    case PNJ_NUM:  return v->v.num != 0;
    case PNJ_STR:  return v->v.str[0] != 0;
    default:       return v->count > 0;
    }
}

/* {{ x }} and {{ x | upper }}: str() of a value, upper-cased (ASCII) */
static void put_str_of(pn_str *s, pn_json_doc *d, pn_json_node *v, int upper) {
    if (!v) return;                                   /* undefined is "" */
    pn_str t = {0};
    if (v->kind == PNJ_ARR || v->kind == PNJ_OBJ) pn_pyrepr(&t, d, v);
    else pn_pystr(&t, d, v);
    if (upper) for (size_t i = 0; i < t.n; i++) t.p[i] = (char)toupper((unsigned char)t.p[i]);
    if (t.n) pn_str_put(s, t.p, t.n);
    pn_str_free(&t);
}

static int type_is(pn_json_doc *d, pn_json_node *v, const char *up) {
    pn_str t = {0};
    put_str_of(&t, d, jget(d, v, "type"), 1);
    int same = t.p ? !strcmp(t.p, up) : !*up;
    pn_str_free(&t);
    return same;
}

/* "<|"|>a<|"|>,<|"|>b<|"|>" for a list of names */
static void put_names(pn_str *s, pn_json_doc *d, pn_json_node *list) {
    int k = 0;
    for (int i = list && list->kind == PNJ_ARR ? list->first : -1; i >= 0; i = d->nodes[i].next, k++) {
        if (k) pn_str_puts(s, ",");
        pn_str_puts(s, GQ);
        put_str_of(s, d, &d->nodes[i], 0);
        pn_str_puts(s, GQ);
    }
}

/* the template's `if add_comma %},{% else %}{% set add_comma = true %}` */
static void comma(pn_str *s, int *add) {
    if (*add) pn_str_puts(s, ","); else *add = 1;
}

/* format_parameters: each property, sorted, as key:{description, enum or
 * items, nullable, properties and required, type} - and only those - with
 * `filter` leaving out the standard keys of an object written as its own
 * properties. */
static void gemma_params(pn_str *s, pn_json_doc *d, pn_json_node *props, int filter) {
    static const char *const STD[] = { "description", "type", "properties", "required", "nullable" };
    int idx[MAX_KEYS], m = dictsort(d, props, idx, MAX_KEYS), first = 1;
    for (int i = 0; i < m; i++) {
        pn_json_node *v = &d->nodes[idx[i]];
        const char *key = v->key ? v->key : "";
        int std = 0;
        for (int k = 0; k < 5; k++) std |= !strcmp(key, STD[k]);
        if (filter && std) continue;
        if (!first) pn_str_puts(s, ",");
        first = 0;
        int add = 0;
        pn_str_puts(s, key);
        pn_str_puts(s, ":{");
        pn_json_node *desc = jget(d, v, "description");
        if (truthy(desc)) {
            pn_str_puts(s, "description:" GQ);
            put_str_of(s, d, desc, 0);
            pn_str_puts(s, GQ);
            add = 1;
        }
        if (type_is(d, v, "STRING")) {
            pn_json_node *en = jget(d, v, "enum");
            if (truthy(en)) { comma(s, &add); pn_str_puts(s, "enum:"); pn_gemma_value(s, d, en, 1); }
        } else if (type_is(d, v, "ARRAY")) {
            pn_json_node *it = jget(d, v, "items");
            if (it && it->kind == PNJ_OBJ && it->count) {
                comma(s, &add);
                pn_str_puts(s, "items:{");
                int iidx[MAX_KEYS], im = dictsort(d, it, iidx, MAX_KEYS), ifirst = 1;
                for (int j = 0; j < im; j++) {
                    pn_json_node *iv = &d->nodes[iidx[j]];
                    const char *ik = iv->key ? iv->key : "";
                    if (iv->kind == PNJ_NULL) continue;
                    if (!ifirst) pn_str_puts(s, ",");
                    ifirst = 0;
                    if (!strcmp(ik, "properties")) {
                        pn_str_puts(s, "properties:{");
                        if (iv->kind == PNJ_OBJ) gemma_params(s, d, iv, 0);
                        pn_str_puts(s, "}");
                    } else if (!strcmp(ik, "required")) {
                        pn_str_puts(s, "required:[");
                        put_names(s, d, iv);
                        pn_str_puts(s, "]");
                    } else if (!strcmp(ik, "type")) {
                        pn_str_puts(s, "type:");
                        if (iv->kind == PNJ_STR) {
                            pn_str_puts(s, GQ); put_str_of(s, d, iv, 1); pn_str_puts(s, GQ);
                        } else {
                            /* a list of types, each upper-cased */
                            pn_str_puts(s, "[");
                            int k = 0;
                            for (int c = iv->kind == PNJ_ARR ? iv->first : -1; c >= 0; c = d->nodes[c].next, k++) {
                                if (k) pn_str_puts(s, ",");
                                pn_str_puts(s, GQ); put_str_of(s, d, &d->nodes[c], 1); pn_str_puts(s, GQ);
                            }
                            pn_str_puts(s, "]");
                        }
                    } else {
                        pn_str_puts(s, ik);
                        pn_str_puts(s, ":");
                        pn_gemma_value(s, d, iv, 1);
                    }
                }
                pn_str_puts(s, "}");
            }
        }
        if (truthy(jget(d, v, "nullable"))) { comma(s, &add); pn_str_puts(s, "nullable:true"); }
        if (type_is(d, v, "OBJECT")) {
            pn_json_node *pp = jget(d, v, "properties");
            if (pp && pp->kind == PNJ_OBJ) {
                comma(s, &add);
                pn_str_puts(s, "properties:{");
                gemma_params(s, d, pp, 0);
                pn_str_puts(s, "}");
            } else if (v->kind == PNJ_OBJ) {
                comma(s, &add);
                pn_str_puts(s, "properties:{");
                gemma_params(s, d, v, 1);
                pn_str_puts(s, "}");
            }
            pn_json_node *rq = jget(d, v, "required");
            if (truthy(rq)) { comma(s, &add); pn_str_puts(s, "required:["); put_names(s, d, rq); pn_str_puts(s, "]"); }
        }
        comma(s, &add);
        pn_str_puts(s, "type:" GQ);
        put_str_of(s, d, jget(d, v, "type"), 1);
        pn_str_puts(s, GQ "}");
    }
}

void pn_gemma_decl(pn_str *s, pn_json_doc *d, pn_json_node *tool) {
    pn_json_node *fn = jget(d, tool, "function");
    pn_str_puts(s, "declaration:");
    put_str_of(s, d, jget(d, fn, "name"), 0);
    pn_str_puts(s, "{description:" GQ);
    put_str_of(s, d, jget(d, fn, "description"), 0);
    pn_str_puts(s, GQ);
    pn_json_node *pa = jget(d, fn, "parameters");
    if (truthy(pa)) {
        pn_str_puts(s, ",parameters:{");
        pn_json_node *pp = jget(d, pa, "properties"), *rq = jget(d, pa, "required");
        if (truthy(pp)) {
            pn_str_puts(s, "properties:{");
            if (pp->kind == PNJ_OBJ) gemma_params(s, d, pp, 0);
            pn_str_puts(s, "},");
        }
        if (truthy(rq)) { pn_str_puts(s, "required:["); put_names(s, d, rq); pn_str_puts(s, "],"); }
        if (truthy(jget(d, pa, "type"))) {
            pn_str_puts(s, "type:" GQ);
            put_str_of(s, d, jget(d, pa, "type"), 1);
            pn_str_puts(s, GQ "}");
        }
    }
    pn_json_node *rs = jget(d, fn, "response");
    if (rs) {
        pn_str_puts(s, ",response:{");
        if (truthy(jget(d, rs, "description"))) {
            pn_str_puts(s, "description:" GQ);
            put_str_of(s, d, jget(d, rs, "description"), 0);
            pn_str_puts(s, GQ ",");
        }
        if (type_is(d, rs, "OBJECT")) pn_str_puts(s, "type:" GQ "OBJECT" GQ "}");
    }
    pn_str_puts(s, "}");
}

/* ------------------------------------------------------ K2-Horizon's -- */

/* K2-Horizon's template presents tools as Markdown by default, and that is
 * the presentation its 0.9B calls best from (docs/tool-calling.md,
 * "K2-Horizon"). This is that renderer, macro for macro: render_tools_markdown
 * and what it calls. A schema it cannot present - a key it does not know whose
 * value holds an object, a $ref that is not local, a type that is an object
 * (validate_tools' verdicts) - sends the whole tool list to the JSON
 * presentation instead, as the template does. */

static const char *const K2_RENDERED[] = {
    "type", "description", "enum", "default", "properties", "required", "items", "oneOf",
    "anyOf", "additionalProperties", "patternProperties", "returns",
};

static int in_list(const char *k, const char *const *l, int n) {
    for (int i = 0; i < n; i++) if (!strcmp(k, l[i])) return 1;
    return 0;
}

static int is_seq(const pn_json_node *v) { return v && v->kind == PNJ_ARR; }

/* render_python_string: whitespace runs collapsed, \ and ' escaped */
static void k2_pystr(pn_str *s, const char *v) {
    pn_str_puts(s, "'");
    int gap = 0, any = 0;
    for (const unsigned char *p = (const unsigned char *)v; *p; p++) {
        if (*p == ' ' || (*p >= '\t' && *p <= '\r') || (*p >= 0x1c && *p <= 0x1f)) { gap = any; continue; }
        if (gap) pn_str_puts(s, " ");
        gap = 0; any = 1;
        if (*p == '\\') pn_str_puts(s, "\\\\");
        else if (*p == '\'') pn_str_puts(s, "\\'");
        else pn_str_put(s, (const char *)p, 1);
    }
    pn_str_puts(s, "'");
}

static void k2_repr(pn_str *s, pn_json_doc *d, pn_json_node *v) {
    switch (v->kind) {
    case PNJ_STR:  k2_pystr(s, v->v.str); break;
    case PNJ_BOOL: pn_str_puts(s, v->v.bool_ ? "True" : "False"); break;
    case PNJ_NULL: pn_str_puts(s, "None"); break;
    case PNJ_NUM:  py_number(s, v); break;
    case PNJ_OBJ: case PNJ_ARR: {
        int obj = v->kind == PNJ_OBJ, k = 0;
        pn_str_puts(s, obj ? "{" : "[");
        for (int i = v->first; i >= 0; i = d->nodes[i].next, k++) {
            if (k) pn_str_puts(s, ", ");
            if (obj) { k2_pystr(s, d->nodes[i].key ? d->nodes[i].key : ""); pn_str_puts(s, ": "); }
            k2_repr(s, d, &d->nodes[i]);
        }
        pn_str_puts(s, obj ? "}" : "]");
        break;
    }
    }
}

/* render_markdown_value and render_markdown_literal */
static void k2_value(pn_str *s, pn_json_doc *d, pn_json_node *v) {
    if (v->kind == PNJ_STR) pn_str_puts(s, *v->v.str ? v->v.str : "\"\"");
    else k2_repr(s, d, v);
}
static void k2_literal(pn_str *s, pn_json_doc *d, pn_json_node *v) {
    if (v->kind == PNJ_STR && !*v->v.str) { pn_str_puts(s, "\"\""); return; }
    pn_str_puts(s, "`");
    if (v->kind == PNJ_STR) {
        for (const char *p = v->v.str; *p; p++)
            if (*p == '\n') pn_str_puts(s, "\\n"); else pn_str_put(s, p, 1);
    } else k2_repr(s, d, v);
    pn_str_puts(s, "`");
}
static void k2_allowed(pn_str *s, pn_json_doc *d, pn_json_node *en) {
    if (!is_seq(en)) { k2_literal(s, d, en); return; }
    for (int i = en->first, k = 0; i >= 0; i = d->nodes[i].next, k++) {
        if (k) pn_str_puts(s, ", ");
        k2_literal(s, d, &d->nodes[i]);
    }
}

/* a string with every newline followed by `indent` */
static void put_indented(pn_str *s, const char *t, const char *indent) {
    for (; *t; t++) {
        pn_str_put(s, t, 1);
        if (*t == '\n') pn_str_puts(s, indent);
    }
}

static void k2_type(pn_str *s, pn_json_doc *d, pn_json_node *spec);

static void k2_type_name(pn_str *s, pn_json_doc *d, pn_json_node *name, pn_json_node *spec) {
    if (name->kind == PNJ_STR && !strcmp(name->v.str, "array")) {
        pn_json_node *it = jget(d, spec, "items");
        pn_str_puts(s, "array of ");
        if (it) k2_type(s, d, it); else pn_str_puts(s, "any");
    } else if (truthy(name)) put_str_of(s, d, name, 0);
    else pn_str_puts(s, "any");
}

/* render_markdown_type */
static void k2_type(pn_str *s, pn_json_doc *d, pn_json_node *spec) {
    if (spec->kind == PNJ_BOOL) { pn_str_puts(s, spec->v.bool_ ? "True" : "False"); return; }
    if (spec->kind != PNJ_OBJ) { pn_str_puts(s, "any"); return; }
    pn_json_node *t = jget(d, spec, "type"), *r = jget(d, spec, "$ref");
    pn_json_node *one = jget(d, spec, "oneOf"), *any = jget(d, spec, "anyOf"), *it = jget(d, spec, "items");
    if (is_seq(t)) {
        if (!t->count) { pn_str_puts(s, "any"); return; }
        for (int i = t->first, k = 0; i >= 0; i = d->nodes[i].next, k++) {
            if (k) pn_str_puts(s, " or ");
            k2_type_name(s, d, &d->nodes[i], spec);
        }
    } else if (truthy(t)) {
        k2_type_name(s, d, t, spec);
    } else if (r && r->kind == PNJ_STR) {
        const char *slash = strrchr(r->v.str, '/');
        pn_str_puts(s, slash ? slash + 1 : r->v.str);
    } else if (truthy(one) || truthy(any)) {
        pn_json_node *alt = truthy(one) ? one : any;
        pn_str_puts(s, alt == one ? "oneOf[" : "anyOf[");
        for (int i = is_seq(alt) ? alt->first : -1, k = 0; i >= 0; i = d->nodes[i].next, k++) {
            if (k) pn_str_puts(s, " or ");
            k2_type(s, d, &d->nodes[i]);
        }
        pn_str_puts(s, "]");
    } else if (truthy(jget(d, spec, "properties"))) {
        pn_str_puts(s, "object");
    } else if (it) {
        pn_str_puts(s, "array of ");
        k2_type(s, d, it);
    } else {
        pn_str_puts(s, "any");
    }
}

static void k2_details(pn_str *s, pn_json_doc *d, pn_json_node *spec, const char *indent, int values);

static void more(char *out, size_t n, const char *indent, const char *add) {
    snprintf(out, n, "%s%s", indent, add);
}

static void k2_param(pn_str *s, pn_json_doc *d, const char *name, pn_json_node *spec,
                     pn_json_node *required, const char *indent) {
    pn_str_puts(s, "\n"); pn_str_puts(s, indent); pn_str_puts(s, "- `"); pn_str_puts(s, name);
    pn_str_puts(s, "` *(");
    k2_type(s, d, spec);
    for (int i = is_seq(required) ? required->first : -1; i >= 0; i = d->nodes[i].next)
        if (d->nodes[i].kind == PNJ_STR && !strcmp(d->nodes[i].v.str, name)) { pn_str_puts(s, ", required"); break; }
    pn_str_puts(s, ")*");
    pn_json_node *desc = jget(d, spec, "description"), *en = jget(d, spec, "enum"), *df = jget(d, spec, "default");
    char ind[256];
    if (truthy(desc)) {
        pn_str_puts(s, " - ");
        more(ind, sizeof ind, indent, "  ");
        pn_str t = {0};
        put_str_of(&t, d, desc, 0);
        if (t.p) put_indented(s, t.p, ind);
        pn_str_free(&t);
    }
    if (truthy(en)) { pn_str_puts(s, "\n"); pn_str_puts(s, indent); pn_str_puts(s, "  - Allowed values: "); k2_allowed(s, d, en); }
    if (df) { pn_str_puts(s, "\n"); pn_str_puts(s, indent); pn_str_puts(s, "  - Default: "); k2_literal(s, d, df); }
    k2_details(s, d, spec, indent, 0);
}

/* render_markdown_schema_structure, `pre` the indent its lines start with
 * ("" at the top of a parameter schema, indent + "  " below one) */
static void k2_structure(pn_str *s, pn_json_doc *d, pn_json_node *spec, const char *indent,
                         const char *pre, int props) {
    char in2[256], in4[256];
    more(in2, sizeof in2, indent, "  ");
    more(in4, sizeof in4, indent, "    ");
    pn_json_node *pp = jget(d, spec, "properties"), *it = jget(d, spec, "items");
    if (props && truthy(pp) && pp->kind == PNJ_OBJ)
        for (int i = pp->first; i >= 0; i = d->nodes[i].next)
            k2_param(s, d, d->nodes[i].key, &d->nodes[i], jget(d, spec, "required"), in2);
    if (it && it->kind == PNJ_OBJ) {
        pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- Items *(");
        k2_type(s, d, it); pn_str_puts(s, ")*");
        k2_details(s, d, it, *pre ? in2 : "", 1);
    } else if (it) {
        pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- Items: "); k2_value(s, d, it);
    }
    static const char *const ALT[2] = { "oneOf", "anyOf" };
    for (int a = 0; a < 2; a++) {
        pn_json_node *v = jget(d, spec, ALT[a]);
        if (!truthy(v)) continue;
        pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- "); pn_str_puts(s, ALT[a]); pn_str_puts(s, ":");
        int k = 1;
        for (int i = is_seq(v) ? v->first : -1; i >= 0; i = d->nodes[i].next, k++) {
            char num[16];
            snprintf(num, sizeof num, "%d", k);
            pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "  - Variant "); pn_str_puts(s, num);
            pn_str_puts(s, " *("); k2_type(s, d, &d->nodes[i]); pn_str_puts(s, ")*");
            k2_details(s, d, &d->nodes[i], *pre ? in4 : "  ", 1);
        }
    }
    pn_json_node *pat = jget(d, spec, "patternProperties");
    if (pat && pat->kind == PNJ_OBJ) {
        pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- Pattern properties:");
        for (int i = pat->first; i >= 0; i = d->nodes[i].next) {
            pn_json_node *ps = &d->nodes[i];
            pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "  - `"); pn_str_puts(s, ps->key); pn_str_puts(s, "`");
            if (ps->kind == PNJ_OBJ) {
                pn_str_puts(s, " *("); k2_type(s, d, ps); pn_str_puts(s, ")*");
                k2_details(s, d, ps, *pre ? in4 : "  ", 1);
            } else { pn_str_puts(s, ": "); k2_value(s, d, ps); }
        }
    } else if (pat) {
        pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- Pattern properties: "); k2_value(s, d, pat);
    }
    pn_json_node *ret = jget(d, spec, "returns");
    if (ret && ret->kind == PNJ_OBJ) {
        pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- Returns *("); k2_type(s, d, ret); pn_str_puts(s, ")*");
        k2_details(s, d, ret, *pre ? in2 : "", 1);
    } else if (ret) {
        pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- Returns: "); k2_value(s, d, ret);
    }
}

/* render_markdown_schema_annotations (pre = indent + "  ") and the
 * metadata variant (pre = "") */
static void k2_annotations(pn_str *s, pn_json_doc *d, pn_json_node *spec, const char *indent,
                           const char *pre, int values) {
    pn_json_node *desc = jget(d, spec, "description"), *en = jget(d, spec, "enum");
    pn_json_node *df = jget(d, spec, "default"), *ap = jget(d, spec, "additionalProperties");
    char in2[256], cont[256];
    more(in2, sizeof in2, indent, "  ");
    more(cont, sizeof cont, pre, *pre ? "  " : "    ");
    if (values && desc) {
        pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- Description: ");
        pn_str t = {0};
        put_str_of(&t, d, desc, 0);
        if (desc->kind == PNJ_STR && !*desc->v.str) pn_str_puts(s, "\"\"");
        else if (t.p) put_indented(s, t.p, cont);
        pn_str_free(&t);
    }
    if (values && en) { pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- Allowed values: "); k2_allowed(s, d, en); }
    if (values && df) { pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- Default: "); k2_literal(s, d, df); }
    if (ap && ap->kind == PNJ_OBJ) {
        pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- Additional properties *(");
        k2_type(s, d, ap); pn_str_puts(s, ")*");
        k2_details(s, d, ap, *pre ? in2 : "", 1);
    } else if (ap) {
        pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- Additional properties: "); k2_value(s, d, ap);
    }
}

static void k2_extras(pn_str *s, pn_json_doc *d, pn_json_node *spec, const char *pre) {
    for (int i = spec->first; i >= 0; i = d->nodes[i].next) {
        if (in_list(d->nodes[i].key, K2_RENDERED, 12)) continue;
        pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- ");
        pn_str_puts(s, d->nodes[i].key); pn_str_puts(s, ": ");
        k2_value(s, d, &d->nodes[i]);
    }
}

/* render_markdown_schema_details */
static void k2_details(pn_str *s, pn_json_doc *d, pn_json_node *spec, const char *indent, int values) {
    char pre[256];
    more(pre, sizeof pre, indent, "  ");
    if (spec->kind == PNJ_OBJ) {
        k2_annotations(s, d, spec, indent, pre, values);
        k2_structure(s, d, spec, indent, pre, 1);
        k2_extras(s, d, spec, pre);
    } else if (spec->kind != PNJ_BOOL) {
        pn_str_puts(s, "\n"); pn_str_puts(s, pre); pn_str_puts(s, "- Value: "); k2_literal(s, d, spec);
    }
}

/* validate_tools' verdict: whether a tool uses what the Markdown cannot show */
static int k2_has_mapping(pn_json_doc *d, pn_json_node *v) {
    if (v->kind == PNJ_OBJ) return 1;
    if (v->kind != PNJ_ARR) return 0;
    for (int i = v->first; i >= 0; i = d->nodes[i].next) if (k2_has_mapping(d, &d->nodes[i])) return 1;
    return 0;
}

static int k2_schema_bad(pn_json_doc *d, pn_json_node *spec) {
    if (!spec || spec->kind != PNJ_OBJ) return 0;
    static const char *const PLAIN[] = { "description", "default", "title", "examples", "properties",
                                         "patternProperties", "additionalProperties", "returns" };
    for (int i = spec->first; i >= 0; i = d->nodes[i].next) {
        pn_json_node *v = &d->nodes[i];
        const char *k = v->key;
        if (!strcmp(k, "$ref")) {
            if (v->kind != PNJ_STR || (strncmp(v->v.str, "#/$defs/", 8) && strncmp(v->v.str, "#/definitions/", 14))) return 1;
        } else if (!strcmp(k, "$defs") || !strcmp(k, "definitions")) {
            if (v->kind != PNJ_OBJ) return 1;
            for (int j = v->first; j >= 0; j = d->nodes[j].next) if (k2_schema_bad(d, &d->nodes[j])) return 1;
        } else if (!strcmp(k, "type")) {
            if (v->kind == PNJ_OBJ) return 1;
        } else if (!strcmp(k, "enum") || !strcmp(k, "oneOf") || !strcmp(k, "anyOf")) {
            if (v->kind != PNJ_ARR) return 1;
        } else if (!strcmp(k, "items")) {
        } else if (!strcmp(k, "required")) {
            if (truthy(v) && !truthy(jget(d, spec, "properties"))) return 1;
        } else if (in_list(k, PLAIN, 8)) {
        } else if (v->kind == PNJ_OBJ) {
            for (int j = v->first; j >= 0; j = d->nodes[j].next) if (k2_has_mapping(d, &d->nodes[j])) return 1;
        } else if (v->kind == PNJ_ARR && k2_has_mapping(d, v)) return 1;
    }
    pn_json_node *pp = jget(d, spec, "properties");
    if (truthy(pp) && pp->kind == PNJ_OBJ)
        for (int i = pp->first; i >= 0; i = d->nodes[i].next) if (k2_schema_bad(d, &d->nodes[i])) return 1;
    if (k2_schema_bad(d, jget(d, spec, "items"))) return 1;
    static const char *const ALT[2] = { "oneOf", "anyOf" };
    for (int a = 0; a < 2; a++) {
        pn_json_node *v = jget(d, spec, ALT[a]);
        if (truthy(v) && v->kind == PNJ_ARR)
            for (int i = v->first; i >= 0; i = d->nodes[i].next) if (k2_schema_bad(d, &d->nodes[i])) return 1;
    }
    pn_json_node *ap = jget(d, spec, "additionalProperties"), *pat = jget(d, spec, "patternProperties");
    if (ap && ap->kind == PNJ_OBJ && k2_schema_bad(d, ap)) return 1;
    if (pat && pat->kind == PNJ_OBJ)
        for (int i = pat->first; i >= 0; i = d->nodes[i].next) if (k2_schema_bad(d, &d->nodes[i])) return 1;
    pn_json_node *ret = jget(d, spec, "returns");
    return ret && ret->kind == PNJ_OBJ && k2_schema_bad(d, ret);
}

static int k2_tool_bad(pn_json_doc *d, pn_json_node *tool) {
    pn_json_node *fn = jget(d, tool, "function");
    if (!fn) fn = tool;
    pn_json_node *pa = jget(d, fn, "parameters");
    if (k2_schema_bad(d, pa)) return 1;
    static const char *const ROOT[] = { "type", "description", "enum", "default", "properties", "required",
        "optional", "title", "items", "oneOf", "anyOf", "additionalProperties", "patternProperties",
        "returns", "examples", "$defs", "definitions", "$ref" };
    if (!pa || pa->kind != PNJ_OBJ) return 1;
    for (int i = pa->first; i >= 0; i = d->nodes[i].next)
        if (!in_list(d->nodes[i].key, ROOT, 18) && (d->nodes[i].kind == PNJ_OBJ || d->nodes[i].kind == PNJ_ARR)) return 1;
    pn_json_node *ret = jget(d, fn, "returns"), *resp = jget(d, fn, "response");
    if (ret && ret->kind == PNJ_OBJ && k2_schema_bad(d, ret)) return 1;
    if (!ret && resp && resp->kind == PNJ_OBJ && k2_schema_bad(d, resp)) return 1;
    static const char *const FN[] = { "name", "description", "parameters", "returns", "response", "type", "function" };
    for (int i = fn->first; i >= 0; i = d->nodes[i].next)
        if (!in_list(d->nodes[i].key, FN, 7) && (d->nodes[i].kind == PNJ_OBJ || d->nodes[i].kind == PNJ_ARR)) return 1;
    return 0;
}

/* Any `$ref` a Markdown rendering would have to inline, which this port does
 * not do: the server refuses such tools for K2 rather than render them
 * otherwise than the template. */
static int k2_has_ref(pn_json_doc *d, pn_json_node *v) {
    if (v->kind == PNJ_OBJ && pn_json_get(d, v, "$ref")) return 1;
    if (v->kind != PNJ_OBJ && v->kind != PNJ_ARR) return 0;
    for (int i = v->first; i >= 0; i = d->nodes[i].next) if (k2_has_ref(d, &d->nodes[i])) return 1;
    return 0;
}

int pn_k2_tools(pn_str *s, pn_json_doc *d, pn_json_node *tools) {
    int bad = 0;
    for (int i = tools->first; i >= 0; i = d->nodes[i].next) bad |= k2_tool_bad(d, &d->nodes[i]);
    pn_str_puts(s, "<ifm|tools>");
    if (bad) {
        /* the JSON presentation, the template's fallback */
        for (int i = tools->first; i >= 0; i = d->nodes[i].next) { pn_str_puts(s, "\n"); pn_dumps(s, d, &d->nodes[i]); }
        pn_str_puts(s, "\n</ifm|tools>");
        return 0;
    }
    int refs = 0;
    for (int i = tools->first; i >= 0; i = d->nodes[i].next) {
        pn_json_node *fn = jget(d, &d->nodes[i], "function");
        if (!fn) fn = &d->nodes[i];
        refs |= k2_has_ref(d, fn);
        pn_json_node *pa = jget(d, fn, "parameters"), *desc = jget(d, fn, "description");
        pn_str_puts(s, "\n## ");
        put_str_of(s, d, jget(d, fn, "name"), 0);
        if (truthy(desc)) { pn_str_puts(s, "\n"); put_str_of(s, d, desc, 0); }
        pn_str_puts(s, "\n\n**Parameters**");
        pn_json_node *pp = jget(d, pa, "properties");
        if (truthy(pa) && truthy(pp) && pp->kind == PNJ_OBJ) {
            for (int j = pp->first; j >= 0; j = d->nodes[j].next)
                k2_param(s, d, d->nodes[j].key, &d->nodes[j], jget(d, pa, "required"), "");
        } else if (pa && pa->kind == PNJ_OBJ && (truthy(jget(d, pa, "oneOf")) || truthy(jget(d, pa, "anyOf"))
                                                  || jget(d, pa, "items"))) {
            /* render_markdown_parameter_schema */
            k2_annotations(s, d, pa, "", "", 1);
            k2_structure(s, d, pa, "", "", 0);
            k2_extras(s, d, pa, "");
        } else {
            pn_str_puts(s, "\n- None");
        }
        pn_json_node *ret = jget(d, fn, "returns");
        if (!ret) ret = jget(d, fn, "response");
        if (ret && ret->kind == PNJ_OBJ) {
            pn_str_puts(s, "\n\n**Returns**\n- Return *(");
            k2_type(s, d, ret);
            pn_str_puts(s, ")*");
            k2_details(s, d, ret, "", 1);
        } else if (ret) {
            pn_str_puts(s, "\n\n**Returns**\n- ");
            k2_value(s, d, ret);
        }
        if (d->nodes[i].next >= 0) pn_str_puts(s, "\n");
    }
    pn_str_puts(s, "\n</ifm|tools>");
    return refs;
}
