/* Well-formed UTF-8 out of the bytes a model writes (core/utf8.c).
 *
 *   pn_utf8 u = {0};
 *   n = pn_utf8_fix(&u, piece, len, out);   any byte boundary; out has room for 3 * (len + 1)
 *   n = pn_utf8_flush(&u, out);             at the end of the answer, at most 3 bytes
 *
 * Byte-level BPE has a token for every byte, so a piece can end inside a
 * character, and a model can write bytes that are part of no character at
 * all (Xiaomi-OCR-0 did once in the README's 840 budget-ladder runs). What
 * pinfer writes as text, the command line's answer and every string serve
 * puts in JSON, is UTF-8 all the same: bytes that are not well-formed
 * (Unicode Table 3-7) become U+FFFD, one for each maximal subpart, which is
 * the standard's recommended practice (chapter 3, "U+FFFD Substitution of
 * Maximal Subparts") and what Python's bytes.decode("utf-8", "replace")
 * writes, and so what transformers' decode prints for the same tokens.
 * Well-formed text comes out as it went in.
 *
 * A character cut across pieces waits in u for its last byte. Only a start
 * that a later piece could still finish waits; the flush makes it one U+FFFD.
 * Text held whole is read a character at a time with pn_utf8_char, and
 * pn_utf8_tail says what a stream cut at the end of it holds back, which is
 * where serve ends a streamed chunk. tests/utf8check.c holds all of it to
 * Python's decode.
 */
#ifndef PN_UTF8_H
#define PN_UTF8_H

#include <stddef.h>

/* The first character of s[0, n), n > 0: k when s starts with a well-formed
 * character of k bytes, or -k when it starts with k bytes that are not one,
 * which one U+FFFD stands for. The end of s ends a character it cuts off. */
int pn_utf8_char(const char *s, size_t n);

/* The bytes at the end of s[0, n), 0 to 3, that are the start of a character
 * more bytes could still finish: what pn_utf8_fix holds after reading s. */
size_t pn_utf8_tail(const char *s, size_t n);

typedef struct { unsigned char b[4]; int n; } pn_utf8;

size_t pn_utf8_fix(pn_utf8 *u, const char *s, size_t n, char *out);
size_t pn_utf8_flush(pn_utf8 *u, char *out);

#endif
