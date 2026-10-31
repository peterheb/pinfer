/* Well-formed UTF-8 out of the bytes a model writes: the rule, Unicode Table
 * 3-7, in the two functions below, and the three ways it is read. See
 * utf8.h for why. */
#include "utf8.h"

#include <string.h>

#define FFFD "\xef\xbf\xbd"

/* What a character's first byte says: how many bytes the character has, or
 * 0 when no character starts with it. 80..BF only ever continue one, C0 and
 * C1 could only start an overlong form of ASCII, F5..FF a code point past
 * U+10FFFF. */
static int length_of(unsigned char c) {
    return c < 0x80 ? 1 : c < 0xC2 ? 0 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : c < 0xF5 ? 4 : 0;
}

/* Whether c can be byte `at` (1 to 3) of a character whose first byte is
 * `first`. Any of 80..BF can, except as the second byte after four first
 * bytes, which is what keeps out the rest of what is not UTF-8: E0 80..9F
 * would be overlong, ED A0..BF a surrogate, F0 80..8F overlong and F4
 * 90..BF past U+10FFFF. */
static int fits(unsigned char first, int at, unsigned char c) {
    unsigned char lo = 0x80, hi = 0xBF;
    if (at == 1 && first == 0xE0) lo = 0xA0;
    if (at == 1 && first == 0xED) hi = 0x9F;
    if (at == 1 && first == 0xF0) lo = 0x90;
    if (at == 1 && first == 0xF4) hi = 0x8F;
    return c >= lo && c <= hi;
}

/* A maximal subpart is a first byte and the bytes after it that fit, up to
 * the first that does not: the longest start of a character there is. */
int pn_utf8_char(const char *s, size_t n) {
    const unsigned char *u = (const unsigned char *)s;
    int need = length_of(u[0]), k = 1;
    if (!need) return -1;
    while (k < need && (size_t)k < n && fits(u[0], k, u[k])) k++;
    return k == need ? k : -k;
}

/* A byte at a time: u holds a character's first bytes for as long as each
 * next one fits. A byte that does not fit makes what u holds one U+FFFD,
 * and is then read again, as the start of whatever follows. */
size_t pn_utf8_fix(pn_utf8 *u, const char *s, size_t n, char *out) {
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (u->n && fits(u->b[0], u->n, c)) {
            u->b[u->n++] = c;
            if (u->n == length_of(u->b[0])) {
                memcpy(out + o, u->b, (size_t)u->n);
                o += (size_t)u->n;
                u->n = 0;
            }
            continue;
        }
        if (u->n) { memcpy(out + o, FFFD, 3); o += 3; u->n = 0; }
        int need = length_of(c);
        if (need == 1) out[o++] = (char)c;
        else if (need) { u->b[0] = c; u->n = 1; }
        else { memcpy(out + o, FFFD, 3); o += 3; }
    }
    return o;
}

size_t pn_utf8_flush(pn_utf8 *u, char *out) {
    if (!u->n) return 0;
    u->n = 0;
    memcpy(out, FFFD, 3);
    return 3;
}

/* Read fresh from the last three bytes alone. What u holds after all of s
 * is at most three bytes and starts with a first byte, which nothing held
 * before it can take as a next byte; so a fresh u reaches the same start
 * there and holds the same bytes, and when the whole of s leaves nothing
 * held, neither do its last three. An empty s may be NULL (serve's empty
 * buffers are). */
size_t pn_utf8_tail(const char *s, size_t n) {
    pn_utf8 u = {0};
    char out[3 * 3];
    size_t k = n < 3 ? n : 3;
    if (k) pn_utf8_fix(&u, s + n - k, k, out);
    return (size_t)u.n;
}
