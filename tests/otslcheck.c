/* The OTSL table rewriter (core/otsl.c), with no model.
 *
 *     ./tests/otslcheck [tests/otsl/cases.txt]
 *
 * Every case is fed whole, byte by byte and in random chunks, and all three
 * have to write exactly the case's OUT bytes. Beyond the cases: text that is
 * no table leaves before its newline, a failed write latches, a line past the
 * hold limit goes out as written, and init reuses an instance.
 */
#include "otsl.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char *p; size_t n, cap; int fail_at, calls; } capture;

static unsigned checks, failures;
static uint32_t rng = UINT32_C(0x811c9dc5);

static uint32_t next(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }

static int sink(void *user, const char *s, size_t n) {
    capture *c = user;
    if (c->fail_at && ++c->calls >= c->fail_at) return 1;
    if (c->n + n + 1 > c->cap) {
        c->cap = (c->n + n + 1) * 2;
        c->p = realloc(c->p, c->cap);
        if (!c->p) { perror("otslcheck"); exit(2); }
    }
    memcpy(c->p + c->n, s, n);
    c->n += n;
    return 0;
}

static void check(int ok, const char *what, unsigned at) {
    checks++;
    if (!ok) { failures++; fprintf(stderr, "FAIL case %u: %s\n", at, what); }
}

/* mode 0 whole, 1 a byte at a time, 2 random chunks of 1-40 */
static void run(const char *in, size_t n, int mode, capture *c) {
    pn_otsl t = {0};
    c->n = 0;
    pn_otsl_init(&t, sink, c);
    for (size_t i = 0; i < n;) {
        size_t k = mode == 0 ? n : mode == 1 ? 1 : 1 + next() % 40;
        if (k > n - i) k = n - i;
        pn_otsl_feed(&t, in + i, k);
        i += k;
    }
    pn_otsl_finish(&t);
    pn_otsl_finish(&t);                         /* twice is allowed */
    pn_otsl_free(&t);
}

static char *read_all(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *p = malloc((size_t)len + 1);
    if (!p || fread(p, 1, (size_t)len, f) != (size_t)len) { fprintf(stderr, "%s: cannot read\n", path); exit(2); }
    fclose(f);
    p[len] = 0;
    *n = (size_t)len;
    return p;
}

/* "TAG <n>\n" and n bytes and "\n" at *at; returns the bytes or NULL */
static const char *field(const char *s, size_t len, size_t *at, const char *tag, size_t *n) {
    size_t tl = strlen(tag);
    if (*at + tl + 1 > len || memcmp(s + *at, tag, tl) || s[*at + tl] != ' ') return NULL;
    char *end;
    unsigned long v = strtoul(s + *at + tl + 1, &end, 10);
    if (*end != '\n' || (size_t)(end + 1 - s) + v + 1 > len) return NULL;
    *n = v;
    const char *p = end + 1;
    *at = (size_t)(p - s) + v + 1;
    return p;
}

int main(int argc, char **argv) {
    size_t len;
    char *s = read_all(argc > 1 ? argv[1] : "tests/otsl/cases.txt", &len);
    capture c = {0};
    size_t at = 0;
    unsigned n_cases = 0, tables = 0;
    while (at < len && s[at] == '#') { const char *nl = memchr(s + at, '\n', len - at); at = nl ? (size_t)(nl - s) + 1 : len; }
    while (at < len) {
        size_t ni, no;
        const char *in = field(s, len, &at, "IN", &ni);
        const char *out = in ? field(s, len, &at, "OUT", &no) : NULL;
        if (!out) { fprintf(stderr, "otslcheck: malformed case after %u\n", n_cases); return 2; }
        n_cases++;
        for (size_t i = 0; i + 7 <= no; i++)
            if (!memcmp(out + i, "<table>", 7)) { tables++; break; }
        for (int mode = 0; mode < 3; mode++) {
            run(in, ni, mode, &c);
            static const char *what[] = { "whole", "byte by byte", "random chunks" };
            int ok = c.n == no && !memcmp(c.p, out, no);
            check(ok, what[mode], n_cases);
            if (!ok && mode == 0)
                fprintf(stderr, "  want %.*s\n  got  %.*s\n", (int)(no < 300 ? no : 300), out,
                        (int)(c.n < 300 ? c.n : 300), c.p);
        }
    }

    /* Text that is no table leaves at once: nothing of it is held. */
    {
        pn_otsl t = {0};
        c.n = 0;
        pn_otsl_init(&t, sink, &c);
        const char *h;
        pn_otsl_feed(&t, "Some words", 10);
        check(c.n == 10 && !pn_otsl_held(&t, &h), "plain text is not held", 0);
        pn_otsl_feed(&t, "\n<fc", 4);
        check(c.n == 11 && pn_otsl_held(&t, &h) == 3 && !memcmp(h, "<fc", 3),
              "a line start that may open a table is held", 0);
        pn_otsl_feed(&t, "x", 1);
        check(c.n == 15 && !pn_otsl_held(&t, &h), "and let go once it cannot", 0);
        pn_otsl_finish(&t);
        pn_otsl_feed(&t, "late", 4);
        check(c.n == 15, "a feed after finish is ignored", 0);
        /* init starts the next answer on the same instance */
        c.n = 0;
        pn_otsl_init(&t, sink, &c);
        pn_otsl_feed(&t, "<fcel>a<nl>\n", 12);
        pn_otsl_finish(&t);
        const char *want = "<table>\n<thead><tr><th>a</th></tr></thead>\n</table>\n";
        check(c.n == strlen(want) && !memcmp(c.p, want, c.n), "init reuses an instance", 0);
        pn_otsl_free(&t);
    }
    /* What is held is what came, a table line whole, until it goes out
     * rewritten: what serve sends as "held" while a table is written. */
    {
        pn_otsl t = {0};
        const char *h;
        c.n = 0;
        pn_otsl_init(&t, sink, &c);
        pn_otsl_feed(&t, "<fcel>a<fc", 10);
        check(c.n == 0 && pn_otsl_held(&t, &h) == 10 && !memcmp(h, "<fcel>a<fc", 10), "a table line is held", 0);
        pn_otsl_feed(&t, "el>b<nl>", 8);
        check(c.n == 0 && pn_otsl_held(&t, &h) == 18 && !memcmp(h, "<fcel>a<fcel>b<nl>", 18), "to its end", 0);
        pn_otsl_feed(&t, "\n", 1);
        check(!pn_otsl_held(&t, &h) && c.n > 9 && !memcmp(c.p + c.n - 9, "</table>\n", 9),
              "and goes out rewritten", 0);
        pn_otsl_free(&t);
    }
    /* A failed write latches: no write after it, and -1 from then on. */
    {
        pn_otsl t = {0};
        capture f = {0};
        f.fail_at = 2;
        pn_otsl_init(&t, sink, &f);
        int r1 = pn_otsl_feed(&t, "a\n", 2);
        int r2 = pn_otsl_feed(&t, "b\n", 2);
        int r3 = pn_otsl_feed(&t, "c\n", 2);
        check(r1 == 0 && r2 == -1 && r3 == -1 && f.calls == 2, "a failed write latches", 0);
        check(pn_otsl_finish(&t) == -1, "and finish says so", 0);
        pn_otsl_free(&t);
        free(f.p);
    }
    /* A line past the hold limit goes out as the model wrote it, every byte. */
    {
        size_t n = (1u << 20) + 100;
        char *big = malloc(n + 1);
        memcpy(big, "<fcel>", 6);
        memset(big + 6, 'x', n - 6 - 5);
        memcpy(big + n - 5, "<nl>\n", 5);
        for (int mode = 0; mode < 3; mode += 2) {
            run(big, n, mode, &c);
            check(c.n == n && !memcmp(c.p, big, n), "an overlong line goes out as written", 0);
        }
        free(big);
    }
    /* A table too big to pad goes out as written: a row of 2^17 + 1 cells
     * over a row of one is past 2^18 once padded, in a line inside the
     * hold limit. */
    {
        size_t cells = (1u << 17) + 1, n = cells * 6 + 4 + 6 + 5;
        char *wide = malloc(n + 1), *p = wide;
        for (size_t i = 0; i < cells; i++) { memcpy(p, "<ecel>", 6); p += 6; }
        memcpy(p, "<nl><fcel>", 10); p += 10;
        memcpy(p, "<nl>\n", 5);
        run(wide, n, 0, &c);
        check(c.n == n && !memcmp(c.p, wide, n), "a table past the cell limit goes out as written", 0);
        free(wide);
    }

    printf("otslcheck: %u cases (%u tables), %u checks, %u failures\n", n_cases, tables, checks, failures);
    free(c.p);
    free(s);
    return failures != 0;
}
