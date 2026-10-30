/* OTSL tables to HTML, while the answer is still arriving.
 *
 * Xiaomi-OCR-0 writes a table as OTSL, Docling's token form: a row is cells
 * ending in <nl>, <fcel> opens a cell with text, <ecel> an empty one, <lcel>
 * continues the cell to its left, <ucel> the one above, <xcel> both. No
 * Markdown viewer draws that, and a pipe table cannot span cells, so for a
 * file whose out.tables is "otsl" each table is rewritten as an HTML table,
 * which a Markdown viewer renders where it stands. --tables otsl leaves the
 * model's own form.
 *
 * In the README's OCR bake-off, all 269 tables of Xiaomi's 1,050 page runs
 * are one line that opens with a cell tag and ends in <nl>. So the unit here
 * is the line: one that opens with a cell tag is held to its newline and
 * rewritten, and every other byte passes as it comes. The rewrite is the
 * bake-off's otsl2html.py (tests/otsl/), which its table tests were scored
 * through, byte for byte (tests/otslcheck.c): each cell's text stripped and escaped, rows
 * padded to the widest with empty cells, a span counted from the <lcel> run
 * to its right and the <ucel> run below it, and the first row read as the
 * header, since the model marks none.
 *
 * Model output is untrusted. A held line is at most MAX_LINE bytes and a
 * table at most MAX_CELLS cells once padded; past either, and for a line with
 * no <nl>, the line goes out as the model wrote it.
 */
#include "otsl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_LINE  (1u << 20)
#define MAX_CELLS (1u << 18)

enum { FCEL, ECEL, LCEL, UCEL, XCEL, CHED, RHED, SROW, NL };
static const char *const TAGS[] = { "<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>",
                                    "<ched>", "<rhed>", "<srow>", "<nl>" };
#define N_TAGS ((int)(sizeof TAGS / sizeof *TAGS))

/* The tag at s, as its index, or -1. */
static int tag_at(const char *s, size_t n) {
    for (int k = 0; k < N_TAGS; k++) {
        size_t l = strlen(TAGS[k]);
        if (n >= l && !memcmp(s, TAGS[k], l)) return k;
    }
    return -1;
}

/* 1 when the line opens with a cell tag, 0 when it cannot, and -1 while
 * what it holds is still the start of one. */
static int opens_table(const char *s, size_t n) {
    int maybe = 0;
    for (int k = 0; k < NL; k++) {
        size_t l = strlen(TAGS[k]);
        if (n >= l) { if (!memcmp(s, TAGS[k], l)) return 1; }
        else if (!memcmp(s, TAGS[k], n)) maybe = 1;
    }
    return maybe ? -1 : 0;
}

static int put(pn_otsl *t, const char *s, size_t n) {
    if (!t->error && n && t->write(t->user, s, n)) t->error = 1;
    return t->error ? -1 : 0;
}

static int put_z(pn_otsl *t, const char *z) { return put(t, z, strlen(z)); }

/* Python's str.strip() on the ASCII it meets here */
static int space(char c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1c && c <= 0x1f); }

/* html.escape(text, quote=False) */
static void put_escaped(pn_otsl *t, const char *s, size_t n) {
    size_t from = 0;
    for (size_t i = 0; i < n; i++) {
        const char *e = s[i] == '&' ? "&amp;" : s[i] == '<' ? "&lt;" : s[i] == '>' ? "&gt;" : NULL;
        if (!e) continue;
        put(t, s + from, i - from);
        put_z(t, e);
        from = i + 1;
    }
    put(t, s + from, n - from);
}

typedef struct { int kind; const char *text; size_t len; } cell;

/* s[0, n) is a table: cell tags from its first byte to its last <nl>.
 * Returns 0 when it was written, -1 when it is too big or memory ran out,
 * which leaves the caller to write it as it is. */
static int table(pn_otsl *t, const char *s, size_t n) {
    size_t n_tags = 0, n_rows = 0;
    for (size_t i = 0; i < n; i++) {
        int k = s[i] == '<' ? tag_at(s + i, n - i) : -1;
        if (k >= 0) { n_tags++; n_rows += k == NL; }
    }
    cell   *c   = malloc((n_tags + 1) * sizeof *c);
    size_t *row = malloc((n_rows + 1) * sizeof *row);   /* row r is c[row[r], row[r + 1]) */
    if (!c || !row) { free(c); free(row); return -1; }
    size_t nc = 0, nr = 0, width = 0;
    row[0] = 0;
    for (size_t i = 0; i < n;) {
        int k = tag_at(s + i, n - i);          /* s opens with a tag, and each text ends at one */
        i += strlen(TAGS[k]);
        size_t from = i;
        while (i < n && !(s[i] == '<' && tag_at(s + i, n - i) >= 0)) i++;
        if (k == NL) {
            row[++nr] = nc;
            if (nc - row[nr - 1] > width) width = nc - row[nr - 1];
            continue;
        }
        size_t to = i;
        while (from < to && space(s[from])) from++;
        while (to > from && space(s[to - 1])) to--;
        c[nc++] = (cell){ k, s + from, to - from };
    }
    if (width > MAX_CELLS / nr) { free(c); free(row); return -1; }
    /* past a row's own cells, the pad: empty ones */
    #define KIND(r, j) ((j) < row[(r) + 1] - row[r] ? c[row[r] + (j)].kind : ECEL)
    put_z(t, "<table>");
    for (size_t r = 0; r < nr; r++) {
        put_z(t, r ? "\n<tr>" : "\n<thead><tr>");
        for (size_t j = 0; j < width; j++) {
            int k = KIND(r, j);
            if (k == LCEL || k == UCEL || k == XCEL) continue;
            size_t cs = 1, rs = 1;
            while (j + cs < width && KIND(r, j + cs) == LCEL) cs++;
            while (r + rs < nr && KIND(r + rs, j) == UCEL) rs++;
            char open[64];
            int len = snprintf(open, sizeof open, "<%s", r ? "td" : "th");
            if (cs > 1) len += snprintf(open + len, sizeof open - (size_t)len, " colspan=\"%zu\"", cs);
            if (rs > 1) len += snprintf(open + len, sizeof open - (size_t)len, " rowspan=\"%zu\"", rs);
            open[len++] = '>';
            put(t, open, (size_t)len);
            if (j < row[r + 1] - row[r]) put_escaped(t, c[row[r] + j].text, c[row[r] + j].len);
            put_z(t, r ? "</td>" : "</th>");
        }
        put_z(t, r ? "</tr>" : "</tr></thead>");
    }
    put_z(t, "\n</table>");
    #undef KIND
    free(c);
    free(row);
    return 0;
}

/* The held line, with its newline if it has one: a table up to its last
 * <nl>, whatever follows that as it is. */
static void flush_line(pn_otsl *t) {
    const char *s = t->buf;
    size_t n = t->n, end = 0;
    if (opens_table(s, n) == 1)
        for (size_t i = 0; i + 4 <= n; i++)
            if (!memcmp(s + i, "<nl>", 4)) end = i + 4;
    if (!end || table(t, s, end)) end = 0;
    put(t, s + end, n - end);
    t->n = 0;
    t->held = 0;
}

static int hold(pn_otsl *t, const char *s, size_t n) {
    if (t->n + n > t->cap) {
        size_t cap = t->cap ? t->cap : 256;
        while (cap < t->n + n) cap *= 2;
        char *p = realloc(t->buf, cap);
        if (!p) return -1;
        t->buf = p;
        t->cap = cap;
    }
    memcpy(t->buf + t->n, s, n);
    t->n += n;
    return 0;
}

void pn_otsl_init(pn_otsl *t, pn_otsl_write_fn write, void *user) {
    char *buf = t->buf;
    size_t cap = t->cap;
    memset(t, 0, sizeof *t);
    t->write = write;
    t->user = user;
    t->bol = 1;
    t->buf = buf;                 /* a second answer reuses the first one's line */
    t->cap = cap;
}

int pn_otsl_feed(pn_otsl *t, const char *s, size_t n) {
    if (t->done) return t->error ? -1 : 0;
    while (n && !t->error) {
        if (!t->held && !t->bol) {             /* the body of a line that is no table */
            const char *nl = memchr(s, '\n', n);
            size_t k = nl ? (size_t)(nl - s) + 1 : n;
            put(t, s, k);
            s += k; n -= k;
            t->bol = nl != NULL;
            continue;
        }
        /* a line start, or a line held since its start, up to its newline */
        const char *nl = memchr(s, '\n', n);
        size_t k = nl ? (size_t)(nl - s) + 1 : n;
        if (t->n + k > MAX_LINE || hold(t, s, k)) {
            put(t, t->buf, t->n);              /* too long to be ours: as written */
            t->n = 0;
            t->held = 0;
            t->bol = 0;
            continue;                           /* s is sent by the body branch */
        }
        s += k; n -= k;
        t->held = 1;
        t->bol = 0;
        if (nl) { flush_line(t); t->bol = 1; continue; }
        if (!opens_table(t->buf, t->n)) {      /* plain text after all */
            put(t, t->buf, t->n);
            t->n = 0;
            t->held = 0;
        }
    }
    return t->error ? -1 : 0;
}

int pn_otsl_finish(pn_otsl *t) {
    if (!t->done && t->held) flush_line(t);
    t->done = 1;
    return t->error ? -1 : 0;
}

void pn_otsl_free(pn_otsl *t) {
    free(t->buf);
    t->buf = NULL;
    t->n = t->cap = 0;
}

size_t pn_otsl_held(const pn_otsl *t, const char **p) {
    *p = t->buf;
    return t->held ? t->n : 0;
}

int pn_otsl_wanted(const char *file_tables, const char *flag) {
    return file_tables && !strcmp(file_tables, "otsl") && !(flag && !strcmp(flag, "otsl"));
}
