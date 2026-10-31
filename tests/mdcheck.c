/* The terminal Markdown renderer (core/mdterm.c), with no model.
 *
 *     ./tests/mdcheck
 *
 * Its contract is about the stream as much as the result: the model's
 * pieces can be cut at any byte, so every input here is rendered whole,
 * byte by byte and in random chunks, and all three have to be identical.
 * Beyond the rendered text: styles compose and reset, ordinary text leaves
 * at once, a failed write latches and stops further writes, controls and
 * malformed UTF-8 never reach the output as anything but '?' (the only
 * escapes out are the renderer's own SGR), and an overlong line start or
 * link falls back to literal text without losing a byte. A formula comes
 * out as written and unstyled, prices around it as cheaply as a stream
 * allows, and PN_MD_VERBATIM's output is its input decoded, with no escape.
 *
 * The whole-character pass in front of it (pn_u8_fix) is held to the same
 * contract: a character cut across pieces comes out whole, and only a byte
 * no character holds becomes U+FFFD.
 */
#include "mdterm.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CAPACITY 65536u

typedef struct {
    char data[CAPACITY];
    size_t len;
    unsigned calls, fail_call;
} capture;

static capture a, b;
static unsigned checks, failures;
static uint32_t rng = UINT32_C(0x811c9dc5);

static uint32_t random_u32(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static int collect(void *user, const char *data, size_t n) {
    capture *c = user;
    ++c->calls;
    if (c->calls == c->fail_call || n > CAPACITY - c->len) return -1;
    memcpy(c->data + c->len, data, n);
    c->len += n;
    return 0;
}

#define CHECK(cond) do { \
    ++checks; \
    if (!(cond)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); ++failures; } \
} while (0)

static void equal(const char *name, const capture *got, const char *want, size_t n) {
    size_t at = 0;
    ++checks;
    if (got->len == n && !memcmp(got->data, want, n)) return;
    while (at < got->len && at < n && got->data[at] == want[at]) ++at;
    fprintf(stderr, "FAIL %s: byte %zu, got %zu bytes, expected %zu", name, at, got->len, n);
    if (at < got->len) fprintf(stderr, ", got 0x%02x", (unsigned char)got->data[at]);
    if (at < n) fprintf(stderr, ", expected 0x%02x", (unsigned char)want[at]);
    fputc('\n', stderr);
    ++failures;
}

/* stride 0: one feed; SIZE_MAX: random chunks of 1-31 bytes; else fixed. */
static int render(capture *out, const char *s, size_t n, unsigned flags, size_t stride) {
    pn_md md;
    size_t at = 0;
    memset(out, 0, sizeof *out);
    pn_md_init(&md, collect, out, flags);
    if (!stride && pn_md_feed(&md, s, n)) return -1;
    while (stride && at < n) {
        size_t k = stride == SIZE_MAX ? 1u + random_u32() % 31u : stride;
        if (k > n - at) k = n - at;
        if (pn_md_feed(&md, s + at, k)) return -1;
        at += k;
    }
    return pn_md_finish(&md);
}

/* The rendering of s whole, then byte by byte and in random chunks, all
 * three against the expected text. */
static void golden_n(const char *name, const char *s, size_t n, unsigned flags,
                     const char *want, size_t wn) {
    static const size_t strides[] = { 0, 1, SIZE_MAX };
    for (size_t i = 0; i < sizeof strides / sizeof *strides; i++) {
        CHECK(render(&a, s, n, flags, strides[i]) == 0);
        equal(name, &a, want, wn);
    }
}
static void golden(const char *name, const char *s, unsigned flags, const char *want) {
    golden_n(name, s, strlen(s), flags, want, strlen(want));
}

static void golden_tests(void) {
    golden("plain", "Hello, world! caf\xc3\xa9 \xe6\x97\xa5\xe6\x9c\xac \xf0\x9f\xa5\xb3", 0,
           "Hello, world! caf\xc3\xa9 \xe6\x97\xa5\xe6\x9c\xac \xf0\x9f\xa5\xb3");
    golden("emphasis", "A **bold** *italic* ***both*** __strong__ _em_ ~~gone~~.\n", 0,
           "A bold italic both strong em gone.\n");
    golden("identifiers", "model_name and foo_bar_baz, 2 * 3 * 4\n", 0,
           "model_name and foo_bar_baz, 2 * 3 * 4\n");
    golden("code spans", "Use `a*b` and ``a`b``.\n", 0, "Use a*b and a`b.\n");
    /* \[ opens a formula now (math_tests); a lone \] is still an escape */
    golden("escapes", "\\*literal\\* x\\] \\\\ \\q C:\\temp \\$5", 0, "*literal* x] \\ \\q C:\\temp $5");
    golden("link label", "[docs](https://example.test/a(b))", 0, "docs");
    golden("link URL", "[docs](https://example.test/a(b))", PN_MD_URLS,
           "docs (https://example.test/a(b))");
    golden("escaped URL", "[docs](https://example.test/a\\(b\\))", PN_MD_URLS,
           "docs (https://example.test/a(b))");
    golden("angle URL", "[docs](<https://example.test/>)", PN_MD_URLS,
           "docs (https://example.test/)");
    golden("not a link", "see [x] and [a](b c) and ![img](i.png)\n", 0,
           "see [x] and [a](b c) and ![img](i.png)\n");
    golden("task list", "- [x] done\n- [ ] not\n", 0, "- [x] done\n- [ ] not\n");
    golden("headings", "# Title\n  ## Subtitle\n####### literal\n#\n", 0,
           "Title\n  Subtitle\n####### literal\n\n");
    golden("lists and quote", "- one\n  + two\n12. three\n7) four\n> quoted\n", 0,
           "- one\n  + two\n12. three\n7) four\n| quoted\n");
    golden("not lists", "-x\n1234567890. ten digits\n3.x\n", 0,
           "-x\n1234567890. ten digits\n3.x\n");
    golden("rules and tables", "---\n***\n___\n| **a** | b |\n| --- | --- |\n", 0,
           "---\n***\n___\n| a | b |\n| --- | --- |\n");
    golden("backtick fence", "before\n```c\n**literal** [x](y)\n```\nafter", 0,
           "before\n**literal** [x](y)\nafter");
    golden("tilde fence", "~~~~\n~~~\n*x*\n~~~~\nend", 0, "~~~\n*x*\nend");
    golden("unclosed fence", "```\n*x*", 0, "*x*");
    golden("newlines", "a\r\nb\rc\n\rd\r", 0, "a\nb\nc\n\nd\n");
    golden("unclosed emphasis", "**open\nnext *x", 0, "open\nnext x");
    golden("empty", "", 0, "");
}

/* Formulas, printed as written (core/mdterm.c, math_char). The first three
 * are the lines that showed the bug: \{ lost its backslash, \\ became one,
 * \[ became [ and the * of x_i^* opened emphasis through to y^*. */
static void math_tests(void) {
    golden("inline math", "Markdown with math: $\\{x\\} \\cup y$, $a\\,b$, 50\\% of $x_i^*$ and $y^*$",
           PN_MD_URLS, "Markdown with math: $\\{x\\} \\cup y$, $a\\,b$, 50% of $x_i^*$ and $y^*$");
    golden("display math", "$$\\begin{array}{c} a \\\\ b \\end{array}$$", PN_MD_URLS,
           "$$\\begin{array}{c} a \\\\ b \\end{array}$$");
    golden("bracket math", "\\[ \\frac{1}{2} \\]", PN_MD_URLS, "\\[ \\frac{1}{2} \\]");
    golden("paren and bracket math beside escapes", "\\(x\\) \\[y\\] \\$z \\] \\(", 0,
           "\\(x\\) \\[y\\] $z ] \\(");

    /* A price: one $ prints the rest of its line as written, a pair ends at
     * the second $, and what follows is Markdown again. */
    golden("two prices", "$5 and $10", 0, "$5 and $10");
    golden("prices and markup", "From $5 to $10, **most** pay $7.", 0, "From $5 to $10, most pay $7.");
    golden("a lone price costs its line", "Only $5 for **you**\n**next**", 0,
           "Only $5 for **you**\nnext");
    golden("three prices", "$5, $10 and $15 for *x*", 0, "$5, $10 and $15 for *x*");
    golden("escaped prices", "\\$5 and \\$10 for **you**", 0, "$5 and $10 for you");
    /* opening at once has this cost too: the price pairs with the formula's
     * opener, and the formula's * is read as emphasis */
    golden("a price before a formula", "$5 and $x^*$", 0, "$5 and $x^$");

    golden("unclosed $ at the end of a line", "an unclosed $x_1 *y* \\{z\\}\nnext *line*", 0,
           "an unclosed $x_1 *y* \\{z\\}\nnext line");
    golden("$ before a newline or the end", "costs $\n*x* costs $", 0, "costs $\nx costs $");
    golden("escaped and doubled $ open nothing", "\\$\\{x\\}$\n\\$$\\{y\\}$\n$$$\\{z\\}\n", 0,
           "${x}$\n$${y}$\n$$${z}\n");
    golden("blanks inside $", "$ \\{ x \\} $ *y*", 0, "$ \\{ x \\} $ y");
    golden("backslash pairs inside", "$a\\$b$ and $c\\\\$ *d* \\(e\\\\)f\\]g\\) *h*", 0,
           "$a\\$b$ and $c\\\\$ d \\(e\\\\)f\\]g\\) h");

    /* $$, \( and \[ span lines, with no block markers in them, to a blank
     * line at the most */
    golden("display math over lines", "$$\n\\{a\\} \\\\\n* b\n# c\n> d\n$$\n*e*", 0,
           "$$\n\\{a\\} \\\\\n* b\n# c\n> d\n$$\ne");
    golden("a blank line ends math", "\\[\nx_1 *y*\n\n# *z*", 0, "\\[\nx_1 *y*\n\nz");
    golden("a line of blanks ends math", "$$ a\n  \t\n*z*", 0, "$$ a\n  \t\nz");
    golden("paren math over a line", "\\(a\nb\\) *c*", 0, "\\(a\nb\\) c");
    golden("display math on one line", "$$\\{a\\}$$ *b* x $$", 0, "$$\\{a\\}$$ b x $$");

    /* code keeps a $ its own, and math sits inside emphasis and headings */
    golden("$ in code", "`$*x*$` and `\\(` *y* $*z*$", 0, "$*x*$ and \\( y $*z*$");
    golden("$ in a fence", "```\n$$\n*x*\n```\n*y*", 0, "$$\n*x*\ny");
    golden("math in a heading and in bold", "# $\\{x\\}$ **$y_1^*$**", 0, "$\\{x\\}$ $y_1^*$");

    /* the model's controls are '?' inside a formula as anywhere */
    golden("controls inside math", "$\x1b[31mx$ $$\x07$$ \\(\x1b]0;t\x07\\) \\[\xc2\x9b\\]", 0,
           "$?[31mx$ $$?$$ \\(?]0;t?\\) \\[?\\]");
}

static void lifecycle_tests(void) {
    pn_md md;
    unsigned calls;
    size_t n;
    memset(&a, 0, sizeof a);
    pn_md_init(&md, collect, &a, 0);
    CHECK(pn_md_feed(&md, "Hello, ", 7) == 0);
    equal("ordinary text streams", &a, "Hello, ", 7);
    CHECK(pn_md_feed(&md, "\xe2", 1) == 0);
    CHECK(pn_md_feed(&md, "\x98\x83!", 3) == 0);
    equal("complete UTF-8 streams", &a, "Hello, \xe2\x98\x83!", 11);
    CHECK(pn_md_feed(&md, "", 0) == 0);
    CHECK(pn_md_feed(&md, NULL, 0) == 0);
    CHECK(pn_md_finish(&md) == 0);
    n = a.len;
    calls = a.calls;
    CHECK(pn_md_finish(&md) == 0);
    CHECK(pn_md_feed(&md, "ignored", 7) == 0);
    CHECK(a.len == n && a.calls == calls);

    memset(&a, 0, sizeof a);
    a.fail_call = 1;
    pn_md_init(&md, collect, &a, PN_MD_ANSI);
    CHECK(pn_md_feed(&md, "ordinary text", 13) == -1);
    calls = a.calls;
    CHECK(pn_md_feed(&md, "more", 4) == -1);
    CHECK(pn_md_finish(&md) == -1);
    CHECK(pn_md_finish(&md) == -1);
    CHECK(a.calls == calls);

    pn_md_init(&md, NULL, NULL, 0);
    CHECK(pn_md_feed(&md, "x", 1) == -1);
    pn_md_init(&md, collect, &a, 0);
    CHECK(pn_md_feed(&md, NULL, 1) == -1);

    /* a formula streams as it comes, from the byte after its opening $ */
    memset(&a, 0, sizeof a);
    pn_md_init(&md, collect, &a, 0);
    CHECK(pn_md_feed(&md, "$", 1) == 0);
    CHECK(a.len == 0);
    CHECK(pn_md_feed(&md, "\\{x^*", 5) == 0);
    equal("a formula streams", &a, "$\\{x^*", 6);
    CHECK(pn_md_finish(&md) == 0);

    /* and so does verbatim text, markup and all, but for a character cut */
    memset(&a, 0, sizeof a);
    pn_md_init(&md, collect, &a, PN_MD_VERBATIM | PN_MD_ANSI);
    CHECK(pn_md_feed(&md, "# *a* [b", 8) == 0);
    equal("verbatim streams", &a, "# *a* [b", 8);
    CHECK(pn_md_feed(&md, "\xe2", 1) == 0);
    CHECK(a.len == 8);
    CHECK(pn_md_feed(&md, "\x98\x83", 2) == 0);
    CHECK(pn_md_finish(&md) == 0);
    equal("verbatim streams whole characters", &a, "# *a* [b\xe2\x98\x83", 11);
}

/* Valid UTF-8 with no terminal controls; with ANSI, also SGR and nothing
 * else that starts with ESC. */
static int safe_output(const capture *c, int ansi) {
    size_t i = 0;
    while (i < c->len) {
        unsigned char lead = (unsigned char)c->data[i++];
        uint32_t cp, min;
        unsigned count;
        if (lead == 27 && ansi) {
            size_t first;
            if (i >= c->len || c->data[i++] != '[') return 0;
            first = i;
            while (i < c->len && ((c->data[i] >= '0' && c->data[i] <= '9') || c->data[i] == ';')) ++i;
            if (i == first || i >= c->len || c->data[i++] != 'm') return 0;
            continue;
        }
        if (lead < 128) {
            if ((lead < 32 && lead != '\t' && lead != '\n') || lead == 127) return 0;
            continue;
        }
        if (lead >= 0xc2 && lead <= 0xdf)      { count = 1; cp = lead & 31u; min = 0x80; }
        else if (lead >= 0xe0 && lead <= 0xef) { count = 2; cp = lead & 15u; min = 0x800; }
        else if (lead >= 0xf0 && lead <= 0xf4) { count = 3; cp = lead & 7u;  min = 0x10000; }
        else return 0;
        if (count > c->len - i) return 0;
        while (count--) {
            unsigned char next = (unsigned char)c->data[i++];
            if ((next & 0xc0u) != 0x80u) return 0;
            cp = (cp << 6) | (next & 63u);
        }
        if (cp < min || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff) || cp <= 0x9f) return 0;
    }
    return 1;
}

static void sanitation_tests(void) {
    static const char controls[] = { 'a', 0, 1, 8, 11, 12, 27, 31, 127, '\t', 'b', '\n' };
    static const char malformed[] = "\x80\xc0\xaf\xed\xa0\x80\xf4\x90\x80\x80\xe2x\xf0\x9f";
    golden_n("C0 and DEL", controls, sizeof controls, 0, "a????????\tb\n", 12);
    golden("C1", "a\xc2\x80\xc2\x9f" "b", 0, "a??b");
    CHECK(render(&a, malformed, sizeof malformed - 1, 0, 1) == 0);
    CHECK(safe_output(&a, 0));
    golden("terminal escape injection", "\x1b[31mred\x1b[0m", 0, "?[31mred?[0m");
    golden("escape inside code", "`\x1b]52;c;x\x07`", 0, "?]52;c;x?");
}

/* PN_MD_VERBATIM: the decoding and nothing else, for a task whose answer is
 * not Markdown. Three of these are lines that showed the bug, a formula
 * task's LaTeX, a JSON answer and LightOnOCR-3's blocks, which lost
 * backslashes, quotes or stars to the Markdown. */
static void verbatim_tests(void) {
    static const unsigned all = PN_MD_VERBATIM | PN_MD_ANSI | PN_MD_URLS;
    static const char controls[] = { 'a', 0, 1, 8, 11, 12, 27, 31, 127, '\t', 'b', '\n' };
    const char *s = "# h\n- *a* `b` [c](d) \\* ~~e~~ $f$ \\(g\\)\n```\n> q\n---\n";
    golden("markup, verbatim", s, PN_MD_VERBATIM, s);
    golden("markup, verbatim with styles and URLs asked", s, all, s);
    s = "latex: \\left\\{ \\frac{a}{b} \\right\\} \\\\ x";
    golden("LaTeX, verbatim", s, all, s);
    s = "json: {\"content\": \"C:\\\\dir \\\"q\\\" $\\\\alpha$\"}";
    golden("JSON, verbatim", s, all, s);
    s = "![text](12,34,560,78) A *star* and a_b_c";
    golden("blocks, verbatim", s, all, s);
    golden("UTF-8, verbatim", "caf\xc3\xa9 \xe6\x97\xa5 \xf0\x9f\xa5\xb3", all,
           "caf\xc3\xa9 \xe6\x97\xa5 \xf0\x9f\xa5\xb3");

    golden_n("C0 and DEL, verbatim", controls, sizeof controls, all, "a????????\tb\n", 12);
    golden("C1, verbatim", "a\xc2\x80\xc2\x9f" "b", all, "a??b");
    golden("newlines, verbatim", "a\r\nb\rc\n\rd\r", all, "a\nb\nc\n\nd\n");
    golden("terminal escape injection, verbatim", "\x1b[31mred\x1b[0m", all, "?[31mred?[0m");
    s = "\x80\xc0\xaf\xed\xa0\x80\xf4\x90\x80\x80\xe2x\xf0\x9f";
    CHECK(render(&a, s, strlen(s), all, 1) == 0);
    CHECK(safe_output(&a, 0));
    CHECK(a.len <= strlen(s));
}

/* Two properties over random input. Inside a formula every byte is the
 * model's and nothing is styled: "$" + body + "$", the body any ASCII but $
 * and the line ends, comes out as written with its controls '?' and no
 * escape, though styles are on. And verbatim is the decoding alone: any
 * ASCII, controls among it, comes out with its controls '?' and its CR and
 * CRLF as LF, and no escape whatever else the flags ask. */
static void random_literal_tests(void) {
    static const char alphabet[] = "ab1 *_~`[]()\\{}^#>-|!\"\t$";
    char input[256], want[256];
    for (unsigned trial = 0; trial < 400; ++trial) {
        size_t n = 1u + random_u32() % 200u, wn = 0;
        int verbatim = trial & 1;
        for (size_t i = 0; i < n; ++i) {
            uint32_t r = random_u32();
            unsigned c = r % 5u == 0 ? (r >> 16) % 33u : (unsigned char)alphabet[r % (sizeof alphabet - 1)];
            if (c == 32) c = 127;                 /* 0 to 31, or DEL */
            if (!verbatim && (c == '$' || c == '\n' || c == '\r')) c = 'x';
            input[i] = (char)c;
        }
        if (!verbatim) input[0] = input[n - 1] = '$';
        for (size_t i = 0; i < n; ++i) {
            unsigned c = (unsigned char)input[i];
            if (c == '\r') {
                want[wn++] = '\n';
                if (i + 1 < n && input[i + 1] == '\n') ++i;
            } else want[wn++] = (char)((c < 32 && c != '\t' && c != '\n') || c == 127 ? '?' : c);
        }
        golden_n(verbatim ? "random input, verbatim" : "random formula", input, n,
                 verbatim ? PN_MD_VERBATIM | ((trial >> 1) & 3u) : PN_MD_ANSI | PN_MD_URLS,
                 want, wn);
        CHECK(!memchr(a.data, 27, a.len));
    }
}

enum { BOLD = 1, DIM = 2, ITALIC = 4, UNDERLINE = 8, STRIKE = 16, YELLOW = 32, CYAN = 64, BLUE = 128 };
static unsigned style_bytes[CAPACITY];

/* Strips the SGR from in into plain, recording each visible byte's style;
 * returns the style left on at the end, which has to be none. */
static unsigned decode_styles(const capture *in, capture *plain) {
    size_t i = 0;
    unsigned style = 0;
    plain->len = 0;
    while (i < in->len) {
        if ((unsigned char)in->data[i] == 27) {
            i += 2;
            while (i < in->len) {
                unsigned code = 0;
                while (i < in->len && in->data[i] >= '0' && in->data[i] <= '9')
                    code = code * 10 + (unsigned)(in->data[i++] - '0');
                if (code == 0) style = 0;
                else if (code == 1) style |= BOLD;
                else if (code == 2) style |= DIM;
                else if (code == 3) style |= ITALIC;
                else if (code == 4) style |= UNDERLINE;
                else if (code == 9) style |= STRIKE;
                else if (code == 33 || code == 34 || code == 36 || code == 39) {
                    style &= ~(unsigned)(YELLOW | CYAN | BLUE);
                    style |= code == 33 ? YELLOW : code == 34 ? BLUE : code == 36 ? CYAN : 0;
                }
                else if (code == 22) style &= ~(unsigned)(BOLD | DIM);
                else if (code == 23) style &= ~(unsigned)ITALIC;
                else if (code == 24) style &= ~(unsigned)UNDERLINE;
                else if (code == 29) style &= ~(unsigned)STRIKE;
                if (i >= in->len || in->data[i++] == 'm') break;
            }
        } else {
            style_bytes[plain->len] = style;
            plain->data[plain->len++] = in->data[i++];
        }
    }
    return style;
}

static void word_style(const capture *plain, const char *w, unsigned required) {
    size_t i, k, n = strlen(w);
    for (i = 0; i + n <= plain->len; ++i) {
        if (memcmp(plain->data + i, w, n)) continue;
        for (k = 0; k < n; ++k) {
            if (required) CHECK((style_bytes[i + k] & required) == required);
            else CHECK(style_bytes[i + k] == 0);
        }
        return;
    }
    CHECK(!"style test word missing");
}

static void ansi_tests(void) {
    const char *s = "# Head\nplain **bold** and *italic* ~~strike~~ `code` [link](u)\nclean";
    CHECK(render(&a, s, strlen(s), PN_MD_ANSI, 1) == 0);
    CHECK(safe_output(&a, 1));
    CHECK(decode_styles(&a, &b) == 0);
    equal("ANSI visible text", &b, "Head\nplain bold and italic strike code link\nclean", 49);
    word_style(&b, "Head", BOLD | CYAN);
    word_style(&b, "plain", 0);
    word_style(&b, "bold", BOLD);
    word_style(&b, " and ", 0);
    word_style(&b, "italic", ITALIC);
    word_style(&b, "strike", STRIKE);
    word_style(&b, "code", YELLOW);
    word_style(&b, "link", UNDERLINE | BLUE);
    word_style(&b, "clean", 0);

    s = "# A **B** `C` D\n> Q *I* Z\nplain";
    CHECK(render(&a, s, strlen(s), PN_MD_ANSI, 1) == 0);
    CHECK(safe_output(&a, 1));
    CHECK(decode_styles(&a, &b) == 0);
    word_style(&b, "D", BOLD | CYAN);
    word_style(&b, "I", DIM | ITALIC);
    word_style(&b, "Z", DIM);
    word_style(&b, "plain", 0);

    s = "```\nfenced\n```\n- item\n---";
    CHECK(render(&a, s, strlen(s), PN_MD_ANSI, 1) == 0);
    CHECK(decode_styles(&a, &b) == 0);
    word_style(&b, "fenced", YELLOW);
    word_style(&b, "- ", BOLD);
    word_style(&b, "---", DIM);

    /* cut off mid-style, as Ctrl-C does: finish still resets */
    s = "# Heading without final newline **bold `code";
    CHECK(render(&a, s, strlen(s), PN_MD_ANSI, 1) == 0);
    CHECK(safe_output(&a, 1));
    CHECK(decode_styles(&a, &b) == 0);

    /* a formula has no style of its own but the one around it, and a list
     * marker inside display math is not one */
    s = "**b $x^*$** $y_1$ `c`\n$$\n* z\n$$";
    CHECK(render(&a, s, strlen(s), PN_MD_ANSI, 1) == 0);
    CHECK(safe_output(&a, 1));
    CHECK(decode_styles(&a, &b) == 0);
    equal("ANSI math visible text", &b, "b $x^*$ $y_1$ c\n$$\n* z\n$$", 25);
    word_style(&b, "$x^*$", BOLD);
    word_style(&b, "$y_1$", 0);
    word_style(&b, "c", YELLOW);
    word_style(&b, "* z", 0);
}

static void chunk_tests(void) {
    static const char *cases[] = {
        "# H\r\n> q\n- **bold** and _em_\n\n~~~c\n[raw](u)\n~~~\nend",
        "***both*** **bold *inner* bold** `x*y` ``a`b`` ~~s~~ \\*x\\*",
        "[label](https://x.test/a(b(c))) [escaped\\]](a\\(b\\)) [unfinished](x",
        "---\n***\n___\n| a | **b** |\n####### ordinary\n```lang\n```x\n```\n",
        "\xc3\xa9 \xf0\x9f\xa5\xb3\r\n\xc2\x80 \xed\xa0\x80 \xe2x\xf0\x9f",
        "*unfinished **bold `code [link](url\nnext\rline\r\n",
        "$\\{x\\} \\cup y$, $a\\,b$, 50\\% of $x_i^*$ and **$y^*$**\n$5 and $10 **x** $",
        "$$\n\\begin{array}{c} a \\\\ b \\end{array}\n\n*c* \\[ \\frac{1}{2} \\]\\(a\nb\\) \\$d$ $$$e",
        "# $x$ `$y$` $ z $\n```\n$$\n```\n\\[\n- a\n  \n$a\\$b\\\\$ $$x$$$",
        "", "*", "**", "***", "`", "``", "[", "\\", "#", "-", ">", "\r", "$", "$$", "\\(", "\\["
    };
    for (unsigned flags = 0; flags <= (PN_MD_ANSI | PN_MD_URLS | PN_MD_VERBATIM); ++flags) {
        int ansi = (flags & PN_MD_ANSI) && !(flags & PN_MD_VERBATIM);
        for (size_t c = 0; c < sizeof cases / sizeof *cases; ++c) {
            size_t n = strlen(cases[c]);
            CHECK(render(&a, cases[c], n, flags, 0) == 0);
            CHECK(safe_output(&a, ansi));
            for (size_t split = 0; split <= n; ++split) {
                pn_md md;
                memset(&b, 0, sizeof b);
                pn_md_init(&md, collect, &b, flags);
                CHECK(pn_md_feed(&md, cases[c], split) == 0);
                CHECK(pn_md_feed(&md, cases[c] + split, n - split) == 0);
                CHECK(pn_md_finish(&md) == 0);
                equal("every two-piece split", &b, a.data, a.len);
            }
            for (size_t stride = 1; stride <= 7; ++stride) {
                CHECK(render(&b, cases[c], n, flags, stride) == 0);
                equal("fixed-size chunks", &b, a.data, a.len);
            }
            CHECK(render(&b, cases[c], n, flags, SIZE_MAX) == 0);
            equal("random chunks", &b, a.data, a.len);
        }
    }
}

static void stress_tests(void) {
    static const char alphabet[] = "abc xyz0123***___~~~``[]()\\#+- >\t\r\n$$";
    char input[4096];
    /* a link candidate and a line start, each longer than its buffer */
    memset(input, 'x', sizeof input);
    input[0] = '[';
    golden_n("long link fallback", input, sizeof input, 0, input, sizeof input);
    memset(input, ' ', 100);
    input[100] = '#';
    CHECK(render(&a, input, 200, 0, 1) == 0);
    equal("long prefix fallback", &a, input, 200);

    for (unsigned trial = 0; trial < 800; ++trial) {
        size_t n = random_u32() % 769u;
        unsigned flags = trial & (PN_MD_ANSI | PN_MD_URLS | PN_MD_VERBATIM);
        int verbatim = (flags & PN_MD_VERBATIM) != 0;
        for (size_t i = 0; i < n; ++i) {
            uint32_t r = random_u32();
            input[i] = (char)(r % 9u == 0 ? r >> 16 : (unsigned char)alphabet[r % (sizeof alphabet - 1)]);
        }
        CHECK(render(&a, input, n, flags, 0) == 0);
        CHECK(a.len <= (verbatim ? n : n * 24u + 128u));
        CHECK(safe_output(&a, (flags & PN_MD_ANSI) && !verbatim));
        CHECK(render(&b, input, n, flags, 1) == 0);
        equal("random input, byte chunks", &b, a.data, a.len);
        CHECK(render(&b, input, n, flags, SIZE_MAX) == 0);
        equal("random input, random chunks", &b, a.data, a.len);
    }
}

/* pn_u8_fix, s whole, byte by byte and in random chunks, then flushed:
 * all three against the expected bytes. A character split over two tokens
 * once came out as one U+FFFD per byte (a dictionary's IPA, "\xcb" then
 * "\x88"), because each piece's unfinished bytes were flushed at its end. */
static void whole(const char *name, const char *s, const char *want) {
    static const size_t strides[] = { 0, 1, SIZE_MAX };
    size_t n = strlen(s);
    CHECK(n <= 64);                       /* out's room, 3 * (n + 4), for a piece of all of it */
    if (n > 64) return;
    for (size_t i = 0; i < sizeof strides / sizeof *strides; i++) {
        pn_u8 u = {0};
        char out[3 * (64 + 4)];
        size_t at = 0;
        memset(&a, 0, sizeof a);
        do {
            size_t k = !strides[i] ? n : strides[i] == SIZE_MAX ? 1u + random_u32() % 31u : strides[i];
            if (k > n - at) k = n - at;
            size_t m = pn_u8_fix(&u, s + at, k, out);
            memcpy(a.data + a.len, out, m);
            a.len += m;
            at += k;
        } while (at < n);
        size_t m = pn_u8_flush(&u, out);
        memcpy(a.data + a.len, out, m);
        a.len += m;
        equal(name, &a, want, strlen(want));
    }
}

static void whole_char_tests(void) {
    whole("ascii", "plain text", "plain text");
    /* hex escapes run on through any hex digit, hence the split literals */
    whole("IPA", "/\xcb\x88" "sn\xc9\x99\xca\x8a" "b\xc9\x94\xcb\x90" "d/",
          "/\xcb\x88" "sn\xc9\x99\xca\x8a" "b\xc9\x94\xcb\x90" "d/");
    whole("three and four bytes", "\xe2\x82\xac \xe6\x97\xa5 \xf0\x9f\xa5\xb3", "\xe2\x82\xac \xe6\x97\xa5 \xf0\x9f\xa5\xb3");
    whole("lone continuation", "a\x88" "b", "a\xef\xbf\xbd" "b");
    whole("lead cut by a letter", "a\xe6\x97" "b", "a\xef\xbf\xbd\xef\xbf\xbd" "b");
    whole("lead at the end", "a\xf0\x9f\xa5", "a\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd");
    whole("never a lead", "\xff\xfe" "c", "\xef\xbf\xbd\xef\xbf\xbd" "c");
}

int main(void) {
    golden_tests();
    math_tests();
    whole_char_tests();
    lifecycle_tests();
    sanitation_tests();
    verbatim_tests();
    random_literal_tests();
    ansi_tests();
    chunk_tests();
    stress_tests();
    printf("mdcheck: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
