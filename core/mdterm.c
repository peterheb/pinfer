/* Markdown to a terminal, as the model writes it.
 *
 * A chat model answers in Markdown, and printed raw its **asterisks** and
 * `backticks` are noise around the answer. This turns the part of Markdown
 * models actually write into terminal styles while the answer is still
 * arriving, and that sets the constraints a document parser does not have:
 *
 *  - Text comes in token pieces cut anywhere, even inside a UTF-8 character,
 *    and should appear as it comes. The only things held back are a line
 *    start that could still be a fence, rule or list marker, and a
 *    [link](...) waiting for its ')'. Each wait is bounded by its buffer.
 *  - Output on the screen cannot be taken back, so emphasis is optimistic:
 *    "**" opens bold as soon as a non-space follows it, and a style still
 *    open at the newline simply ends there. So is math: a formula is printed
 *    as written from its opening "$" on, before its close is in sight.
 *  - Model output is untrusted text on its way to a terminal. Every byte is
 *    decoded before the Markdown parser sees it, and controls (ESC among
 *    them), C1 codes and malformed UTF-8 become '?', so no literal fallback
 *    can carry an escape sequence through. The only escapes out of here are
 *    this file's own SGR. PN_MD_VERBATIM keeps that decoding and nothing
 *    else, for an answer that is not Markdown at all.
 *
 * No allocation and no recursion: the state is one caller-owned struct of
 * fixed buffers, and a buffer that fills turns the rest of its line into
 * plain text rather than growing or dropping anything. Lines are not wrapped
 * here; cli.c's word wrapper does that, counting the SGR as zero width. The
 * dialect, and what it leaves out, is in README.md under "Markdown on a
 * terminal".
 *
 * The pipeline per byte: decode_byte -> accept (line start or body) ->
 * line_start / body_char -> inline_char or math_char -> text -> put -> write.
 */
#include "mdterm.h"

#include <string.h>

enum { BOLD = 1, DIM = 2, ITALIC = 4, STRIKE = 8, CODE = 16, HEAD = 32, LINK = 64 };
enum { LINE_START, LINE_BODY, LINE_INFO };          /* pn_md.line */
enum { NO_LINK, IN_LABEL, AFTER_LABEL, IN_DEST };   /* pn_md.link */
/* pn_md.math, by what opened it: $, $$, \( or \[ */
enum { NO_MATH, DOLLAR_MATH, DISPLAY_MATH, PAREN_MATH, BRACKET_MATH };

static int blank(unsigned c) { return c == ' ' || c == '\t'; }
/* 0 stands for "nothing follows": the end of the answer. */
static int space(unsigned c) { return c == 0 || c == '\n' || blank(c); }
static int word(unsigned c) {
    return c >= 128 || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}
/* ASCII punctuation: what a backslash can escape. */
static int punct(unsigned c) {
    return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) ||
           (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
}

/* ---------------------------------------------------------- output ---- */

static void flush(pn_md *md) {
    if (md->olen && !md->error && md->write(md->user, md->out, md->olen))
        md->error = 1;
    md->olen = 0;
}

static void put(pn_md *md, const char *s, size_t n) {
    while (n && !md->error) {
        size_t k = sizeof md->out - md->olen;
        if (k > n) k = n;
        memcpy(md->out + md->olen, s, k);
        md->olen += k; s += k; n -= k;
        if (md->olen == sizeof md->out) flush(md);
    }
}

/* Every change is a reset followed by the whole new style, so what the
 * terminal shows is always exactly `sgr`, and nothing needs to know how to
 * turn one attribute off on its own (SGR 22 clears bold and dim together).
 * Colours are the basic palette, so the terminal's theme picks the RGB. */
static void set_style(pn_md *md, unsigned s) {
    if (!(md->flags & PN_MD_ANSI) || s == md->sgr) return;
    put(md, "\033[0", 3);
    if (s & BOLD)   put(md, ";1", 2);
    if (s & DIM)    put(md, ";2", 2);
    if (s & ITALIC) put(md, ";3", 2);
    if (s & STRIKE) put(md, ";9", 2);
    if (s & LINK)       put(md, ";4;34", 5);   /* underlined blue */
    else if (s & CODE)  put(md, ";33", 3);     /* yellow */
    else if (s & HEAD)  put(md, ";36", 3);     /* cyan */
    put(md, "m", 1);
    md->sgr = s;
}

/* Inline styles compose with the line's: bold ending inside a heading goes
 * back to the heading's style, not to none. */
static unsigned style_now(const pn_md *md) {
    return md->base | md->em[0] | md->em[1] | md->strike |
           ((md->ticks || md->fence) ? CODE : 0u);
}

static void text(pn_md *md, const char *s, size_t n) {
    if (n) { set_style(md, style_now(md)); put(md, s, n); }
}

static void text_repeat(pn_md *md, unsigned c, unsigned n) {
    char ch = (char)c;
    while (n--) text(md, &ch, 1);
}

/* ------------------------------------------------------------ math ---- */

/* A formula - $x$ or \(x\) in a line, $$x$$ or \[x\] for display - is
 * printed as written, delimiters and all, the way a code span is: \{, \\
 * and \, are LaTeX, not escapes, and the * of x^* is not emphasis. It has
 * no style, so a $ that was a price looks like the text it is. The rules
 * are those of _MATH in tools/pinfer_tools/ocrscore.py, the tree's one
 * definition of a formula, where a stream can keep them. A $ opens when it
 * is not escaped, not doubled and has something after it on its line, and
 * ends at the next unescaped $ or with the line. $$, \( and \[ end at $$,
 * \) and \] and may span lines, but a blank line, which no LaTeX formula
 * holds, ends them too. Two rules differ:
 *
 *  - The regex takes a $ only when its close is on the line. A stream
 *    cannot wait for that, so a $ opens at once, and one that was a price
 *    leaves the rest of its line as written: "only $5 for **you**" keeps
 *    its stars.
 *  - The regex never closes on a $ before a digit, so "$5 and $10" is two
 *    prices, but its second $ is then free to open a formula. Here that $
 *    ends the span whatever follows it and opens nothing: the pair prints
 *    as written either way, and what comes after it is Markdown again,
 *    where a span opened there would run as written to the end of its line.
 */
static void math_open(pn_md *md, int kind, const char *opener, size_t n) {
    text(md, opener, n);
    md->math = kind;
    md->prev = (unsigned char)opener[n - 1];
}

/* A byte of a formula, printed as it came and looked at only for the close:
 * a $, two in a row for $$, \) or \]. A backslash pairs with the byte after
 * it, so \$ and \\ close nothing, and \) and \] close only their own. */
static void math_char(pn_md *md, unsigned c) {
    char ch = (char)c;
    int pair = md->mslash, half = md->mdollar;   /* what the byte before began */
    text(md, &ch, 1);
    md->prev = c;
    md->mslash = !pair && c == '\\';
    md->mdollar = !pair && !half && c == '$' && md->math == DISPLAY_MATH;
    if (pair ? (c == ')' && md->math == PAREN_MATH) || (c == ']' && md->math == BRACKET_MATH)
             : c == '$' && (md->math == DOLLAR_MATH || half))
        md->math = NO_MATH;
}

/* ---------------------------------------------------------- inline ---- */

/* A run of '*', '_', '~', '`' or '$' is only understood when a different
 * character arrives. It can open before a non-space and close after one;
 * that is what keeps "2 * 3" literal. '_' must also not touch a word
 * character, so model_name keeps its underscores. One star is italic, two
 * bold, three both; strikethrough is exactly two tildes. A run that can do
 * nothing is printed as it was written. */
static void close_run(pn_md *md, unsigned next) {
    unsigned c = md->mark, n = md->run, bits, *active;
    int open = !space(next), close = !space(md->left);
    md->mark = md->run = 0;
    if (!n) return;
    if (c == '`') {
        /* a code span closes only on a run as long as its opener, so
         * ``a `b` c`` can hold single backticks */
        if (md->ticks == n) md->ticks = 0;
        else if (!md->ticks && next && next != '\n') md->ticks = n;
        else text_repeat(md, c, n);
        return;
    }
    if (c == '$') {
        /* one $ with something after it on its line opens a formula, unless
         * the character before it was a $ too (an escaped one); two open
         * display math, which a newline after them does not end */
        if (n == 1 && md->left != '$' && next && next != '\n') math_open(md, DOLLAR_MATH, "$", 1);
        else if (n == 2 && next) math_open(md, DISPLAY_MATH, "$$", 2);
        else text_repeat(md, c, n);
        return;
    }
    if (n > 3 || (c == '~' && n != 2)) { text_repeat(md, c, n); return; }
    bits = c == '~' ? STRIKE : n == 1 ? ITALIC : n == 2 ? BOLD : BOLD | ITALIC;
    active = c == '~' ? &md->strike : &md->em[c == '_'];
    if (c == '_') { open &= !word(md->left); close &= !word(next); }
    if ((*active & bits) == bits && close) *active &= ~bits;
    else if (!(*active & bits) && open) *active |= bits;
    else text_repeat(md, c, n);
}

/* A link candidate that turned out not to be one goes out as written. */
static void link_abandon(pn_md *md) {
    text(md, md->lbuf, md->llen);
    md->link = NO_LINK; md->lescape = 0; md->llen = 0;
}

static void put_unescaped(pn_md *md, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '\\' && i + 1 < n && punct((unsigned char)s[i + 1])) i++;
        put(md, s + i, 1);
    }
}

/* The label, underlined, then the destination dimmed in parentheses: a
 * terminal cannot follow a link, so the URL is the useful half. OSC 8
 * hyperlinks would hide it and are one more escape a terminal can misread. */
static void link_emit(pn_md *md) {
    size_t at = md->lend + 2, n = md->llen - at - 1;
    set_style(md, style_now(md) | LINK);
    put_unescaped(md, md->lbuf + 1, md->lend - 1);
    if ((md->flags & PN_MD_URLS) && n) {
        set_style(md, style_now(md) | DIM);
        put(md, " (", 2);
        if (n >= 2 && md->lbuf[at] == '<' && md->lbuf[at + n - 1] == '>') { at++; n -= 2; }
        put_unescaped(md, md->lbuf + at, n);
        put(md, ")", 1);
    }
    md->link = NO_LINK; md->lescape = 0; md->llen = 0;
}

/* Collects [label](destination). Returns 1 when c was taken into the
 * candidate, 0 when the candidate fell through and c is still to be read. */
static int link_char(pn_md *md, unsigned c) {
    if (md->llen == sizeof md->lbuf) {
        link_abandon(md);
        md->literal = 1;
        return 0;
    }
    if (md->link == AFTER_LABEL && c != '(') { link_abandon(md); return 0; }
    md->lbuf[md->llen++] = (char)c;
    if (md->lescape) md->lescape = 0;
    else if (c == '\\') md->lescape = 1;
    else if (md->link == IN_LABEL && c == ']') { md->lend = md->llen - 1; md->link = AFTER_LABEL; }
    else if (md->link == AFTER_LABEL) { md->link = IN_DEST; md->depth = 1; }
    else if (md->link == IN_DEST) {
        /* balanced parentheses, for the Wikipedia URLs models like to cite;
         * a space means it was prose in brackets after all */
        if (c == '(') md->depth++;
        if (c == ')' && !--md->depth) link_emit(md);
        else if (blank(c)) link_abandon(md);
    }
    md->prev = c;
    return 1;
}

static void inline_char(pn_md *md, unsigned c) {
    char ch = (char)c;
    if (md->link && link_char(md, c)) return;
    if (md->literal) { text(md, &ch, 1); return; }     /* the link buffer filled */
    if (md->escape) {
        /* only punctuation is escapable, so C:\temp and a literal \n survive;
         * \( and \[ are not escapes but formulas (math_open) */
        md->escape = 0;
        if (c == '(' || c == '[') {
            char opener[2] = { '\\', ch };
            math_open(md, c == '(' ? PAREN_MATH : BRACKET_MATH, opener, 2);
            return;
        }
        if (!punct(c)) text(md, "\\", 1);
        text(md, &ch, 1); md->prev = c;
        return;
    }
    if (md->mark) {
        if (c == md->mark) {
            if (md->run < 32) { md->run++; md->prev = c; return; }
            /* a run this long is decoration, not syntax */
            text_repeat(md, md->mark, md->run); md->mark = md->run = 0;
            md->literal = 1; text(md, &ch, 1);
            return;
        }
        close_run(md, c);
        if (md->math) { math_char(md, c); return; }    /* c is the formula's first byte */
    }
    if (c == '`' || (!md->ticks && (c == '*' || c == '_' || c == '~' || c == '$'))) {
        md->mark = c; md->run = 1; md->left = md->prev;
    } else if (!md->ticks && c == '\\') md->escape = 1;
    else if (!md->ticks && c == '[' && md->prev != '!') {
        md->lbuf[0] = '['; md->llen = 1; md->link = IN_LABEL;
    } else text(md, &ch, 1);
    md->prev = c;
}

/* ------------------------------------------------------------ lines ---- */

/* The newline ends every inline style, even an unclosed code span or $: a
 * style the model forgot to close costs one line, not the rest of the
 * answer. A formula opened by $$, \( or \[ goes on, to a blank line at the
 * most (accept). */
static void body_char(pn_md *md, unsigned c) {
    char ch = (char)c;
    if (c == '\n') {
        if (md->link) link_abandon(md);
        if (md->escape) text(md, "\\", 1);
        close_run(md, c);
        if (md->math == DOLLAR_MATH) md->math = NO_MATH;
        md->base = md->em[0] = md->em[1] = md->strike = md->ticks = 0;
        md->escape = md->literal = md->mslash = md->mdollar = 0;
        md->prev = c; md->line = LINE_START;
        set_style(md, 0); put(md, "\n", 1);
    } else if (md->fence || md->literal) text(md, &ch, 1);
    else if (md->math) math_char(md, c);
    else inline_char(md, c);
}

/* The held line start was nothing special: read it as ordinary text. */
static void start_as_text(pn_md *md) {
    size_t n = md->plen;
    md->line = LINE_BODY; md->plen = 0;
    for (size_t i = 0; i < n; i++) body_char(md, (unsigned char)md->prefix[i]);
}

/* Decides what the held line start is, called after every byte of it and
 * once more at its end (end = 1: a newline or the end of the answer came).
 * Returning with the prefix still held means it is still ambiguous; any
 * line that cannot be a block marker leaves at its first non-blank byte.
 * Rescanning is bounded by the 64-byte buffer. */
static void line_start(pn_md *md, int end) {
    const char *p = md->prefix;
    size_t i = 0, j, k, n = md->plen;
    unsigned c;
    while (i < n && blank((unsigned char)p[i])) i++;
    if (i == n) { if (end) start_as_text(md); return; }
    c = (unsigned char)p[i];
    for (j = i; j < n && (unsigned char)p[j] == c; j++) {}   /* the run of c */
    for (k = j; k < n && blank((unsigned char)p[k]); k++) {}  /* blanks after */

    if (md->fence) {
        /* inside a block only its closing fence counts: the same character,
         * at least as long, nothing after it but blanks */
        if (c != md->fence) { start_as_text(md); return; }
        if (j == n && !end) return;
        if (j - i >= md->flen && k == n) {
            if (end) { md->fence = 0; md->plen = 0; md->line = LINE_INFO; }
        } else start_as_text(md);
        return;
    }
    if (c == '`' || c == '~') {
        /* an opening fence is taken as soon as its run ends; the info
         * string after it ("python") is not shown */
        if (j == n && !end) return;
        if (j - i >= 3) { md->fence = c; md->flen = j - i; md->plen = 0; md->line = LINE_INFO; return; }
    }
    if (c == '#') {
        if (j == n && j - i <= 6 && !end) return;
        if (j - i <= 6 && (j == n || blank((unsigned char)p[j]))) {
            text(md, p, i);                 /* keep the indent, drop "## " */
            md->base = BOLD | HEAD; md->line = LINE_BODY; md->plen = 0;
            return;
        }
    }
    if (c == '>') {
        text(md, p, i);
        md->base = DIM; text(md, "|", 1);
        md->line = LINE_BODY; md->plen = 0;
        return;
    }
    if (c == '-' || c == '*' || c == '_') {
        /* a rule waits for its newline, since "**bold" starts the same way */
        if (j == n && !end) return;
        if (j - i >= 3 && k == n) {
            if (end) { md->base = DIM; md->literal = 1; start_as_text(md); }
            return;
        }
    }
    /* a list marker: "-", "+" or "*", or up to nine digits and "." or ")",
     * then a blank. Kept as written, bold, and never renumbered. */
    k = i;
    if (c >= '0' && c <= '9') {
        while (k < n && p[k] >= '0' && p[k] <= '9') k++;
        if (k - i <= 9 && k == n && !end) return;
        if (k - i > 9 || k == n || (p[k] != '.' && p[k] != ')')) { start_as_text(md); return; }
    } else if (c != '-' && c != '+' && c != '*') { start_as_text(md); return; }
    if (k + 1 == n && !end) return;
    if (k + 1 < n && blank((unsigned char)p[k + 1])) {
        set_style(md, BOLD); put(md, p, n);
        md->line = LINE_BODY; md->plen = 0; md->prev = ' ';
        return;
    }
    start_as_text(md);
}

static void accept(pn_md *md, unsigned c) {
    if (md->flags & PN_MD_VERBATIM) {       /* no Markdown: the byte as decoded */
        char ch = (char)c;
        put(md, &ch, 1);
        return;
    }
    if (md->line == LINE_INFO) {            /* a fence line: shown as nothing */
        if (c == '\n') { md->line = LINE_START; md->prev = '\n'; }
        return;
    }
    if (md->line == LINE_START) {
        if (md->math) {
            /* a formula's lines hold no block markers, and a blank one ends it */
            if (c == '\n') md->math = NO_MATH;
            else if (!blank(c)) md->line = LINE_BODY;
            body_char(md, c);
            return;
        }
        if (c == '\n') {
            line_start(md, 1);
            if (md->line == LINE_INFO) { md->line = LINE_START; md->prev = '\n'; }
            else body_char(md, c);
            return;
        }
        if (md->plen < sizeof md->prefix) {
            md->prefix[md->plen++] = (char)c;
            line_start(md, 0);
            return;
        }
        md->literal = 1;                    /* too long to be a marker */
        start_as_text(md);
    }
    body_char(md, c);
}

/* ----------------------------------------------------------- decode ---- */

/* Decoding comes before any Markdown, so code spans, formulas, literal
 * fallbacks and PN_MD_VERBATIM get exactly the same filtering. Kept: LF,
 * TAB and valid UTF-8 from U+00A0 up. Replaced with '?': C0 controls, DEL,
 * C1 (raw or encoded), overlong forms, surrogates, past U+10FFFF, and
 * truncated sequences. CR and CRLF become LF. */
static void decode_byte(pn_md *md, unsigned c) {
    if (md->ulen) {
        if (c >= 0x80 && c <= 0xbf) {
            md->utf8[md->ulen++] = (char)c;
            md->cp = (md->cp << 6) | (c & 63u);
            if (md->ulen == md->uneed) {
                uint32_t cp = md->cp;
                if (cp < 0xa0 || (md->uneed == 3 && cp < 0x800) ||
                    (md->uneed == 4 && cp < 0x10000) || cp > 0x10ffff ||
                    (cp >= 0xd800 && cp <= 0xdfff)) accept(md, '?');
                else for (unsigned i = 0; i < md->ulen; i++)
                    accept(md, (unsigned char)md->utf8[i]);
                md->ulen = 0;
            }
            return;
        }
        md->ulen = 0;
        accept(md, '?');                    /* then read c on its own below */
    }
    if (c == '\n' && md->cr) { md->cr = 0; return; }
    md->cr = c == '\r';
    if (c < 0x80) {
        if (c == '\r') c = '\n';
        if ((c < 32 && c != '\n' && c != '\t') || c == 127) c = '?';
        accept(md, c);
    } else if (c >= 0xc2 && c <= 0xf4) {
        md->uneed = c < 0xe0 ? 2u : c < 0xf0 ? 3u : 4u;
        md->cp = c & (0x7fu >> md->uneed);
        md->utf8[0] = (char)c; md->ulen = 1;
    } else accept(md, '?');
}

/* ------------------------------------------------------------- api ---- */

void pn_md_init(pn_md *md, pn_md_write_fn write, void *user, unsigned flags) {
    memset(md, 0, sizeof *md);
    md->write = write; md->user = user; md->flags = flags;
    md->prev = '\n';
    md->error = write == NULL;
}

/* Everything that can be shown is written before this returns; only an
 * undecided line start, a link candidate, a delimiter run or part of a UTF-8
 * character stays behind. */
int pn_md_feed(pn_md *md, const char *data, size_t n) {
    if (md->done || md->error) return md->error ? -1 : 0;
    if (!data && n) { md->error = 1; return -1; }
    for (size_t i = 0; i < n && !md->error; i++) decode_byte(md, (unsigned char)data[i]);
    flush(md);
    return md->error ? -1 : 0;
}

/* Whatever is still held goes out as written, and the style goes back to
 * the terminal's default, so a cut-off answer cannot leave the prompt bold. */
int pn_md_finish(pn_md *md) {
    if (md->done) return md->error ? -1 : 0;
    if (md->ulen) { md->ulen = 0; accept(md, '?'); }
    if (md->line == LINE_START) line_start(md, 1);
    if (md->link) link_abandon(md);
    if (md->escape) text(md, "\\", 1);
    close_run(md, 0);
    set_style(md, 0);
    flush(md);
    md->done = 1;
    return md->error ? -1 : 0;
}

/* ------------------------------------------------- whole characters -- */

#define U8_BAD "\xef\xbf\xbd"

size_t pn_u8_fix(pn_u8 *u, const char *s, size_t n, char *out) {
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (u->n && (c & 0xC0) == 0x80) {
            u->b[u->n++] = c;
            if (u->n == u->need) { memcpy(out + o, u->b, (size_t)u->n); o += (size_t)u->n; u->n = 0; }
            continue;
        }
        for (int k = 0; k < u->n; k++) { memcpy(out + o, U8_BAD, 3); o += 3; }
        u->n = 0;
        int need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3
                 : (c & 0xF8) == 0xF0 ? 4 : 0;
        if (need == 1) out[o++] = (char)c;
        else if (!need) { memcpy(out + o, U8_BAD, 3); o += 3; }
        else { u->b[0] = c; u->n = 1; u->need = need; }
    }
    return o;          /* a character still unfinished at n waits in u */
}

size_t pn_u8_flush(pn_u8 *u, char *out) {
    size_t o = 0;
    for (int k = 0; k < u->n; k++) { memcpy(out + o, U8_BAD, 3); o += 3; }
    u->n = 0;
    return o;
}
