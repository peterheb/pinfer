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

/* ------------------------------------------------------------- strict -- */

#define CHECK_DEPTH 256

static int check_fail(char *why, size_t n, size_t at, const char *what) {
    snprintf(why, n, "invalid JSON at byte %zu: %s", at, what);
    return -1;
}

static int hex4(const unsigned char *s, size_t i, size_t len, unsigned *cp) {
    if (len - i < 4) return -1;
    unsigned v = 0;
    for (int k = 0; k < 4; k++) {
        unsigned char c = s[i + (size_t)k];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= c - '0';
        else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
        else return -1;
    }
    *cp = v;
    return 0;
}

/* One string from the opening quote at s[*i]; *i ends past the closing one. */
static int check_string(const unsigned char *s, size_t len, size_t *i, char *why, size_t n) {
    size_t p = *i + 1;
    for (;;) {
        if (p >= len) return check_fail(why, n, *i, "unterminated string");
        unsigned char c = s[p];
        if (c == '"') { *i = p + 1; return 0; }
        if (c < 0x20) return check_fail(why, n, p, "a control character inside a string");
        if (c == '\\') {
            if (p + 1 >= len) return check_fail(why, n, p, "unterminated escape");
            unsigned char e = s[p + 1];
            if (strchr("\"\\/bfnrt", e) && e) { p += 2; continue; }
            if (e != 'u') return check_fail(why, n, p, "an unknown escape");
            unsigned cp;
            if (hex4(s, p + 2, len, &cp)) return check_fail(why, n, p, "\\u needs four hex digits");
            if (cp == 0) return check_fail(why, n, p, "\\u0000, a NUL inside a string");
            if (cp >= 0xDC00 && cp < 0xE000) return check_fail(why, n, p, "a lone low surrogate");
            if (cp >= 0xD800 && cp < 0xDC00) {
                unsigned lo;
                if (len - (p + 6) < 2 || s[p + 6] != '\\' || s[p + 7] != 'u'
                    || hex4(s, p + 8, len, &lo) || lo < 0xDC00 || lo >= 0xE000)
                    return check_fail(why, n, p, "a lone high surrogate");
                p += 12;
                continue;
            }
            p += 6;
            continue;
        }
        if (c < 0x80) { p++; continue; }
        /* UTF-8: the shortest form, no surrogates, nothing past U+10FFFF */
        int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC2 ? 1 : -1;
        if (extra < 0 || c > 0xF4 || len - p <= (size_t)extra)
            return check_fail(why, n, p, "invalid UTF-8");
        unsigned char c1 = s[p + 1];
        unsigned char lo = 0x80, hi = 0xBF;
        if (c == 0xE0) lo = 0xA0;
        if (c == 0xED) hi = 0x9F;
        if (c == 0xF0) lo = 0x90;
        if (c == 0xF4) hi = 0x8F;
        if (c1 < lo || c1 > hi) return check_fail(why, n, p, "invalid UTF-8");
        for (int k = 2; k <= extra; k++)
            if ((s[p + (size_t)k] & 0xC0) != 0x80) return check_fail(why, n, p, "invalid UTF-8");
        p += (size_t)extra + 1;
    }
}

static int is_digit(unsigned char c) { return c >= '0' && c <= '9'; }

static int check_number(const unsigned char *s, size_t len, size_t *i, char *why, size_t n) {
    size_t p = *i, start = p;
    if (p < len && s[p] == '-') p++;
    if (p < len && s[p] == '0') p++;
    else if (p < len && s[p] >= '1' && s[p] <= '9') while (p < len && is_digit(s[p])) p++;
    else return check_fail(why, n, start, "not a value");
    if (p < len && s[p] == '.') {
        p++;
        if (p >= len || !is_digit(s[p])) return check_fail(why, n, start, "a number with no digits after '.'");
        while (p < len && is_digit(s[p])) p++;
    }
    if (p < len && (s[p] == 'e' || s[p] == 'E')) {
        p++;
        if (p < len && (s[p] == '+' || s[p] == '-')) p++;
        if (p >= len || !is_digit(s[p])) return check_fail(why, n, start, "a number with no exponent digits");
        while (p < len && is_digit(s[p])) p++;
    }
    /* the grammar is JSON's; whether it is finite is strtod's, on a copy,
     * because the source need not be terminated */
    char buf[64], *t = p - start < sizeof buf ? buf : malloc(p - start + 1);
    if (!t) return check_fail(why, n, start, "out of memory");
    memcpy(t, s + start, p - start);
    t[p - start] = 0;
    double v = strtod(t, NULL);
    if (t != buf) free(t);
    if (!(v - v == 0)) return check_fail(why, n, start, "a number too large to be finite");
    *i = p;
    return 0;
}

int pn_json_check(const char *src, size_t len, int max_depth, char *why, size_t why_n) {
    const unsigned char *s = (const unsigned char *)src;
    char stack[CHECK_DEPTH];
    int depth = 0, open_arr = 0;
    enum { VALUE, KEY_OR_CLOSE, KEY, AFTER } st = VALUE;
    size_t i = 0;
    if (max_depth > CHECK_DEPTH) max_depth = CHECK_DEPTH;
    if (len >= 3 && s[0] == 0xEF && s[1] == 0xBB && s[2] == 0xBF)
        return check_fail(why, why_n, 0, "a byte order mark");
    for (;;) {
        while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
        if (i == len) {
            if (st == AFTER && depth == 0) return 0;
            return check_fail(why, why_n, i, "the document ends early");
        }
        unsigned char c = s[i];
        if (st == AFTER) {
            if (depth == 0) return check_fail(why, why_n, i, "more after the value");
            char close = stack[depth - 1] == '{' ? '}' : ']';
            if (c == ',') { i++; st = stack[depth - 1] == '{' ? KEY : VALUE; open_arr = 0; continue; }
            if (c == close) { i++; depth--; continue; }
            return check_fail(why, why_n, i, "expected ',' or the container's close");
        }
        if (st == KEY || st == KEY_OR_CLOSE) {
            if (st == KEY_OR_CLOSE && c == '}') { i++; depth--; st = AFTER; continue; }
            if (c != '"') return check_fail(why, why_n, i, "expected a key");
            if (check_string(s, len, &i, why, why_n)) return -1;
            while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
            if (i == len || s[i] != ':') return check_fail(why, why_n, i, "expected ':'");
            i++;
            st = VALUE;
            continue;
        }
        if (open_arr && c == ']') { i++; depth--; open_arr = 0; st = AFTER; continue; }
        open_arr = 0;
        if (c == '{' || c == '[') {
            if (depth >= max_depth) {
                char m[64];
                snprintf(m, sizeof m, "nested deeper than %d", max_depth);
                return check_fail(why, why_n, i, m);
            }
            stack[depth++] = (char)c;
            i++;
            st = c == '{' ? KEY_OR_CLOSE : VALUE;
            open_arr = c == '[';
            continue;
        }
        if (c == '"') { if (check_string(s, len, &i, why, why_n)) return -1; }
        else if (len - i >= 4 && !memcmp(s + i, "true", 4)) i += 4;
        else if (len - i >= 5 && !memcmp(s + i, "false", 5)) i += 5;
        else if (len - i >= 4 && !memcmp(s + i, "null", 4)) i += 4;
        else if (check_number(s, len, &i, why, why_n)) return -1;
        st = AFTER;
    }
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
