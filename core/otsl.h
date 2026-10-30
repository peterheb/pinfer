/* OTSL tables to HTML, as the model writes them (core/otsl.c).
 *
 *   pn_otsl t;
 *   pn_otsl_init(&t, write, user);
 *   pn_otsl_feed(&t, piece, len);    any byte boundary
 *   pn_otsl_finish(&t);              also on a stop and on Ctrl-C
 *   pn_otsl_free(&t);
 *
 * Every byte that is not part of a table goes to `write` as it comes, except
 * a line start that could still open one. Feed and finish return 0, or -1
 * once a write has failed, after which nothing more is written. Finish can
 * be called twice, and a feed after it is ignored. Init starts the next
 * answer; free releases the one line it may be holding.
 */
#ifndef PN_OTSL_H
#define PN_OTSL_H

#include <stddef.h>

typedef int (*pn_otsl_write_fn)(void *user, const char *data, size_t n);

typedef struct {
    pn_otsl_write_fn write;
    void  *user;
    int    done, error;
    int    bol;             /* the next byte starts a line */
    int    held;            /* the line so far is in buf, undecided or a table */
    char  *buf;
    size_t n, cap;
} pn_otsl;

void pn_otsl_init(pn_otsl *t, pn_otsl_write_fn write, void *user);
int  pn_otsl_feed(pn_otsl *t, const char *s, size_t n);
int  pn_otsl_finish(pn_otsl *t);
void pn_otsl_free(pn_otsl *t);

/* What the filter holds back, a line that may open a table or is one still
 * being written, in *p; its length, or 0 while it holds nothing. It goes out
 * later as the line rewritten, so a stream can show it in the meantime
 * (serve's "held"). */
size_t pn_otsl_held(const pn_otsl *t, const char **p);

/* The engine's reading of a file's out.tables and the --tables a user gave:
 * nonzero when the answer should go through the filter. */
int pn_otsl_wanted(const char *file_tables, const char *flag);

#endif
