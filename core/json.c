#include "json.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

typedef struct { pn_json_doc *d; char *p; } P;

static int node_new(pn_json_doc *d) {
    if (d->n == d->cap) {
        d->cap = d->cap ? d->cap * 2 : 1024;
        d->nodes = realloc(d->nodes, (size_t)d->cap * sizeof(pn_json_node));
        if (!d->nodes) { d->err = "oom"; return -1; }
    }
    int i = d->n++;
    memset(&d->nodes[i], 0, sizeof(pn_json_node));
    d->nodes[i].first = d->nodes[i].next = -1;
    return i;
}

static void skip_ws(P *p) {
    while (*p->p == ' ' || *p->p == '\t' || *p->p == '\n' || *p->p == '\r') p->p++;
}

/* Unescape in place. Returns start of the NUL-terminated string, advances p. */
static char *parse_string(P *p) {
    if (*p->p != '"') { p->d->err = "expected string"; return NULL; }
    p->p++;
    char *out = p->p, *w = p->p, *r = p->p;
    while (*r && *r != '"') {
        if (*r != '\\') { *w++ = *r++; continue; }
        r++;
        switch (*r) {
        case 'n': *w++ = '\n'; r++; break;
        case 't': *w++ = '\t'; r++; break;
        case 'r': *w++ = '\r'; r++; break;
        case 'b': *w++ = '\b'; r++; break;
        case 'f': *w++ = '\f'; r++; break;
        case '/': *w++ = '/';  r++; break;
        case '\\': *w++ = '\\'; r++; break;
        case '"': *w++ = '"';  r++; break;
        case 'u': {
            r++;
            unsigned cp = 0;
            for (int i = 0; i < 4 && r[i]; i++) {
                char c = r[i];
                cp <<= 4;
                if (c >= '0' && c <= '9') cp |= (unsigned)(c - '0');
                else if (c >= 'a' && c <= 'f') cp |= (unsigned)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') cp |= (unsigned)(c - 'A' + 10);
            }
            r += 4;
            if (cp >= 0xD800 && cp < 0xDC00 && r[0] == '\\' && r[1] == 'u') {
                unsigned lo = 0;
                for (int i = 0; i < 4 && r[2 + i]; i++) {
                    char c = r[2 + i];
                    lo <<= 4;
                    if (c >= '0' && c <= '9') lo |= (unsigned)(c - '0');
                    else if (c >= 'a' && c <= 'f') lo |= (unsigned)(c - 'a' + 10);
                    else if (c >= 'A' && c <= 'F') lo |= (unsigned)(c - 'A' + 10);
                }
                if (lo >= 0xDC00 && lo < 0xE000) {
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    r += 6;
                }
            }
            /* encode UTF-8 (always <= the 6 source bytes consumed) */
            if (cp < 0x80) *w++ = (char)cp;
            else if (cp < 0x800) { *w++ = (char)(0xC0 | (cp >> 6)); *w++ = (char)(0x80 | (cp & 0x3F)); }
            else if (cp < 0x10000) {
                *w++ = (char)(0xE0 | (cp >> 12));
                *w++ = (char)(0x80 | ((cp >> 6) & 0x3F));
                *w++ = (char)(0x80 | (cp & 0x3F));
            } else {
                *w++ = (char)(0xF0 | (cp >> 18));
                *w++ = (char)(0x80 | ((cp >> 12) & 0x3F));
                *w++ = (char)(0x80 | ((cp >> 6) & 0x3F));
                *w++ = (char)(0x80 | (cp & 0x3F));
            }
            break;
        }
        default: *w++ = *r++; break;
        }
    }
    if (*r != '"') { p->d->err = "unterminated string"; return NULL; }
    p->p = r + 1;
    *w = 0;
    return out;
}

static int parse_value(P *p);

static int parse_container(P *p, int is_obj) {
    int self = node_new(p->d);
    if (self < 0) return -1;
    p->d->nodes[self].kind = is_obj ? PNJ_OBJ : PNJ_ARR;
    p->p++; /* { or [ */
    skip_ws(p);
    char close = is_obj ? '}' : ']';
    int prev = -1, count = 0;
    if (*p->p == close) { p->p++; p->d->nodes[self].count = 0; return self; }
    for (;;) {
        skip_ws(p);
        const char *key = NULL;
        if (is_obj) {
            key = parse_string(p);
            if (!key) return -1;
            skip_ws(p);
            if (*p->p != ':') { p->d->err = "expected ':'"; return -1; }
            p->p++;
        }
        skip_ws(p);
        int child = parse_value(p);
        if (child < 0) return -1;
        p->d->nodes[child].key = key;
        if (prev < 0) p->d->nodes[self].first = child;
        else          p->d->nodes[prev].next  = child;
        prev = child;
        count++;
        skip_ws(p);
        if (*p->p == ',') { p->p++; continue; }
        if (*p->p == close) { p->p++; break; }
        p->d->err = "expected ',' or close";
        return -1;
    }
    p->d->nodes[self].count = count;
    return self;
}

static int parse_value(P *p) {
    skip_ws(p);
    char c = *p->p;
    if (c == '{') return parse_container(p, 1);
    if (c == '[') return parse_container(p, 0);
    int self = node_new(p->d);
    if (self < 0) return -1;
    pn_json_node *n = &p->d->nodes[self];
    if (c == '"') {
        char *s = parse_string(p);
        if (!s) return -1;
        /* parse_string writes into the source buffer; the arena is unmoved. */
        p->d->nodes[self].kind = PNJ_STR;
        p->d->nodes[self].v.str = s;
        return self;
    }
    if (c == 't' && !strncmp(p->p, "true", 4))  { n->kind = PNJ_BOOL; n->v.bool_ = 1; p->p += 4; return self; }
    if (c == 'f' && !strncmp(p->p, "false", 5)) { n->kind = PNJ_BOOL; n->v.bool_ = 0; p->p += 5; return self; }
    if (c == 'n' && !strncmp(p->p, "null", 4))  { n->kind = PNJ_NULL; p->p += 4; return self; }
    char *end = NULL;
    double d = strtod(p->p, &end);
    if (end == p->p) { p->d->err = "bad value"; return -1; }
    n->kind = PNJ_NUM; n->v.num = d;
    n->lit = p->p; n->lit_len = (int)(end - p->p);
    n->num_int = !memchr(p->p, '.', (size_t)n->lit_len) && !memchr(p->p, 'e', (size_t)n->lit_len)
              && !memchr(p->p, 'E', (size_t)n->lit_len);
    p->p = end;
    return self;
}

int pn_json_parse(pn_json_doc *d, char *src, int own_src) {
    memset(d, 0, sizeof(*d));
    d->src = src; d->own_src = own_src;
    P p = { d, src };
    if (parse_value(&p) < 0) return -1;
    return 0;
}

void pn_json_free(pn_json_doc *d) {
    free(d->nodes);
    if (d->own_src) free(d->src);
    memset(d, 0, sizeof(*d));
}

pn_json_node *pn_json_get(pn_json_doc *d, pn_json_node *obj, const char *key) {
    if (!obj || obj->kind != PNJ_OBJ) return NULL;
    for (int i = obj->first; i >= 0; i = d->nodes[i].next)
        if (d->nodes[i].key && !strcmp(d->nodes[i].key, key)) return &d->nodes[i];
    return NULL;
}

pn_json_node *pn_json_at(pn_json_doc *d, pn_json_node *arr, int idx) {
    if (!arr || (arr->kind != PNJ_ARR && arr->kind != PNJ_OBJ)) return NULL;
    int k = 0;
    for (int i = arr->first; i >= 0; i = d->nodes[i].next, k++)
        if (k == idx) return &d->nodes[i];
    return NULL;
}

const char *pn_json_str(pn_json_doc *d, pn_json_node *o, const char *key, const char *dflt) {
    pn_json_node *n = pn_json_get(d, o, key);
    return (n && n->kind == PNJ_STR) ? n->v.str : dflt;
}

double pn_json_num(pn_json_doc *d, pn_json_node *o, const char *key, double dflt) {
    pn_json_node *n = pn_json_get(d, o, key);
    if (!n) return dflt;
    if (n->kind == PNJ_NUM)  return n->v.num;
    if (n->kind == PNJ_BOOL) return n->v.bool_;
    return dflt;
}
