/* Markdown to a terminal, as the model writes it (core/mdterm.c).
 *
 *   pn_md md;
 *   pn_md_init(&md, write, user, PN_MD_ANSI | PN_MD_URLS);
 *   pn_md_feed(&md, piece, len);     any byte boundary, even mid-character
 *   pn_md_finish(&md);               also on a stop and on Ctrl-C
 *
 * `write` gets borrowed bytes and returns nonzero on failure. Its calls are
 * not character or escape-sequence boundaries; the caller concatenates.
 * Feed and finish return 0, or -1 once a write has failed, after which
 * nothing more is written. Finish resets the terminal style and invents no
 * newline; it can be called twice, and a feed after it is ignored. Init
 * starts the next answer. Do not call back into an instance from its write.
 */
#ifndef PN_MDTERM_H
#define PN_MDTERM_H

#include <stddef.h>
#include <stdint.h>

enum {
    PN_MD_ANSI = 1,     /* styles as SGR escapes; without it, plain text */
    PN_MD_URLS = 2,     /* a link prints as "label (url)", not just the label */
    PN_MD_VERBATIM = 4, /* no Markdown at all, only the decoding's filtering: for
                         * an answer that is JSON, LaTeX or HTML rather than prose */
};

typedef int (*pn_md_write_fn)(void *user, const char *data, size_t n);

/* All of a renderer's state, owned by the caller: about 1 KB, no heap. The
 * three buffers bound what can be held back - a line start that is not yet
 * decided, a [link](...) waiting for its ')', and output between writes. */
typedef struct {
    pn_md_write_fn write;
    void    *user;
    unsigned flags;
    int      done, error;

    /* Decoding, ahead of everything else. */
    char     utf8[4];       /* a character whose last bytes have not come */
    unsigned ulen, uneed;
    uint32_t cp;
    int      cr;            /* the last byte was CR, so an LF after it is its pair */

    /* The line. */
    int      line;          /* LINE_START, LINE_BODY or LINE_INFO in mdterm.c */
    char     prefix[64];    /* the start of a line, while it could still be a
                             * fence, rule, heading or list marker */
    size_t   plen;
    unsigned base;          /* the line's own style: heading, quote, rule */
    int      literal;       /* the rest of this line is plain text */
    unsigned fence;         /* inside a fenced block: '`' or '~', else 0 */
    size_t   flen;          /* and how long its opening run was */

    /* Inline syntax. */
    unsigned em[2];         /* emphasis opened by '*', and by '_' */
    unsigned strike;
    unsigned ticks;         /* inside a code span: the length of its opener */
    unsigned mark, run;     /* a run of one delimiter not yet decided */
    unsigned left;          /* the character before that run */
    unsigned prev;          /* the character before this one */
    int      escape;        /* a backslash, waiting for what it escapes */

    /* A formula, $x$, $$x$$, \(x\) or \[x\], printed as written. */
    int      math;          /* *_MATH in mdterm.c: what opened it, or 0 */
    int      mslash;        /* a backslash in it, paired with the next byte */
    int      mdollar;       /* a $ in $$...$$, which another $ makes its close */

    /* A [label](destination) candidate, held whole until its ')'. */
    int      link;          /* LINK_* in mdterm.c */
    int      lescape;
    char     lbuf[512];
    size_t   llen, lend, depth;

    /* Output. */
    unsigned sgr;           /* the style the terminal is in now */
    char     out[256];
    size_t   olen;
} pn_md;

void pn_md_init(pn_md *md, pn_md_write_fn write, void *user, unsigned flags);
int  pn_md_feed(pn_md *md, const char *data, size_t n);
int  pn_md_finish(pn_md *md);

/* Whole UTF-8 characters out of pieces cut anywhere, ahead of the renderer
 * and of a pipe alike, as serve's sb_esc writes them. A token can be one byte
 * of a character, and a model can write such a byte with no character around
 * it (Xiaomi-OCR-0 did, once in the README's 840 budget-ladder runs): a lead
 * byte its continuations do not complete, and a continuation with no lead,
 * each become U+FFFD, while a character cut across pieces waits for its last
 * byte.
 *
 *   pn_u8 u = {0};
 *   n = pn_u8_fix(&u, piece, len, out);    out has room for 3 * (len + 4) bytes
 *   n = pn_u8_flush(&u, out);              at the end: a character never finished
 */
typedef struct { unsigned char b[4]; int n, need; } pn_u8;

size_t pn_u8_fix(pn_u8 *u, const char *s, size_t n, char *out);
size_t pn_u8_flush(pn_u8 *u, char *out);

#endif
