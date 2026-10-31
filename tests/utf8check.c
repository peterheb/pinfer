/* The UTF-8 pass (core/utf8.c), with no model, against Python.
 *
 *     ./tests/utf8check
 *
 * Every case below is some bytes and what Python's bytes.decode("utf-8",
 * "replace") makes of them, encoded again, with FFFD standing for U+FFFD's
 * three bytes. The third column came from
 *
 *     python3 -c 'import sys; print(bytes.fromhex(sys.argv[1]).decode("utf-8",
 *         "replace").encode().hex(" ").upper().replace("EF BF BD", "FFFD"))' \
 *         "61 F1 80 80 E1 80 C2 62 80 63 80 BF 64"
 *
 * Each is read in every way that matters, and every way must give Python's
 * answer: whole; in two pieces, cut at each byte boundary in turn; and a byte
 * at a time. Each of those through pn_utf8_fix and pn_utf8_flush, as the
 * command line reads an answer, where after every piece pn_utf8_tail must say
 * what the pass is holding; and as serve streams one, all that has come but
 * pn_utf8_tail's tail sent after every piece, each run read whole with
 * pn_utf8_char as sb_esc reads it, and the rest at the end. Then every string
 * of two bytes, and every string of one to four drawn from the edges of each
 * of Table 3-7's ranges, the same ways, with a CRC-32 of the answers held to
 * one Python computed (the commands are at edge_tests).
 */
#include "utf8.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAXN 64

static unsigned checks, failures;

static const struct { const char *name, *in, *want; } cases[] = {
    { "the standard's example (chapter 3)",
      "61 F1 80 80 E1 80 C2 62 80 63 80 BF 64",
      "61 FFFD FFFD FFFD 62 FFFD 63 FFFD FFFD 64" },
    { "ASCII",
      "70 6C 61 69 6E",
      "70 6C 61 69 6E" },
    { "a NUL is a character",
      "61 00 62",
      "61 00 62" },
    { "two, three and four bytes",
      "C3 A9 20 E2 82 AC 20 E6 97 A5 20 F0 9F A5 B3",
      "C3 A9 20 E2 82 AC 20 E6 97 A5 20 F0 9F A5 B3" },
    /* a dictionary's IPA, whose characters a model wrote in two tokens each:
     * \xcb then \x88 once came out as two U+FFFD (0b412f7) */
    { "IPA",
      "2F CB 88 73 6E C9 99 CA 8A 62 C9 94 CB 90 64 2F",
      "2F CB 88 73 6E C9 99 CA 8A 62 C9 94 CB 90 64 2F" },
    { "the first and last of each length",
      "C2 80 DF BF E0 A0 80 EF BF BF F0 90 80 80 F4 8F BF BF",
      "C2 80 DF BF E0 A0 80 EF BF BF F0 90 80 80 F4 8F BF BF" },
    { "either side of the surrogates",
      "ED 9F BF EE 80 80",
      "ED 9F BF EE 80 80" },
    { "overlong, two bytes",
      "C0 AF C1 BF",
      "FFFD FFFD FFFD FFFD" },
    { "overlong, three bytes",
      "E0 80 AF E0 9F BF",
      "FFFD FFFD FFFD FFFD FFFD FFFD" },
    { "overlong, four bytes",
      "F0 80 80 AF F0 8F BF BF",
      "FFFD FFFD FFFD FFFD FFFD FFFD FFFD FFFD" },
    { "a surrogate",
      "ED A0 80 ED BF BF",
      "FFFD FFFD FFFD FFFD FFFD FFFD" },
    { "a surrogate pair, as CESU-8 writes it",
      "ED A0 BD ED B8 80",
      "FFFD FFFD FFFD FFFD FFFD FFFD" },
    { "past U+10FFFF",
      "F4 90 80 80 F4 BF BF BF",
      "FFFD FFFD FFFD FFFD FFFD FFFD FFFD FFFD" },
    { "F5 to FF",
      "F5 80 80 80 F7 BF BF BF FE FF",
      "FFFD FFFD FFFD FFFD FFFD FFFD FFFD FFFD FFFD FFFD" },
    { "five and six byte forms",
      "F8 88 80 80 80 FC 84 80 80 80 80",
      "FFFD FFFD FFFD FFFD FFFD FFFD FFFD FFFD FFFD FFFD FFFD" },
    { "a lone continuation",
      "61 80 62 BF",
      "61 FFFD 62 FFFD" },
    /* OvisOCR3 on a small old scan: a 0x98 token inside a word */
    { "OvisOCR3's word",
      "4C 98 74 6F 67 72 61 70 68 65 64",
      "4C FFFD 74 6F 67 72 61 70 68 65 64" },
    { "continuations in a row",
      "80 80 80",
      "FFFD FFFD FFFD" },
    /* one U+FFFD: the start E2 82 is one maximal subpart, not two bytes */
    { "a start cut short by ASCII",
      "E2 82 41",
      "FFFD 41" },
    { "a start cut short by a start",
      "E6 97 C3 A9 F0 9F E2 82 AC",
      "FFFD C3 A9 FFFD E2 82 AC" },
    { "a start at the end, two bytes",
      "61 C3",
      "61 FFFD" },
    { "a start at the end, three bytes",
      "61 E6 97",
      "61 FFFD" },
    { "a start at the end, four bytes",
      "61 F0 9F A5",
      "61 FFFD" },
    /* neither can be finished, so neither is one start held back */
    { "an overlong start at the end",
      "61 E0 80",
      "61 FFFD FFFD" },
    { "a surrogate's start at the end",
      "61 ED A0",
      "61 FFFD FFFD" },
};

/* "61 FFFD 62" as the bytes it stands for; returns how many */
static size_t unhex(const char *h, char *out) {
    size_t n = 0;
    unsigned v;
    int k;
    while (sscanf(h, " %x%n", &v, &k) == 1) {
        if (v > 0xFF) { memcpy(out + n, "\xef\xbf\xbd", 3); n += 3; }
        else out[n++] = (char)v;
        h += k;
    }
    return n;
}

static void same(const char *name, const char *how, const char *got, size_t gn,
                 const char *want, size_t wn) {
    checks++;
    if (gn == wn && !memcmp(got, want, wn)) return;
    if (++failures > 20) return;
    fprintf(stderr, "FAIL %s, %s:", name, how);
    for (size_t i = 0; i < gn; i++) fprintf(stderr, " %02X", (unsigned char)got[i]);
    fprintf(stderr, ", not");
    for (size_t i = 0; i < wn; i++) fprintf(stderr, " %02X", (unsigned char)want[i]);
    fputc('\n', stderr);
}

/* The command line's way: pieces of the lengths in cut[] through the pass. */
static size_t by_fix(const char *name, const char *s, const size_t *cut, int nc, char *out) {
    pn_utf8 u = {0};
    size_t o = 0, at = 0;
    for (int i = 0; i < nc; i++) {
        o += pn_utf8_fix(&u, s + at, cut[i], out + o);
        at += cut[i];
        checks++;
        if (pn_utf8_tail(s, at) != (size_t)u.n && ++failures <= 20)
            fprintf(stderr, "FAIL %s: after %zu bytes the pass holds %d, pn_utf8_tail says %zu\n",
                    name, at, u.n, pn_utf8_tail(s, at));
    }
    return o + pn_utf8_flush(&u, out + o);
}

/* sb_esc's reading of a run held whole */
static size_t whole(const char *s, size_t n, char *out) {
    size_t o = 0;
    for (size_t i = 0; i < n;) {
        int k = pn_utf8_char(s + i, n - i);
        if (k < 0) { memcpy(out + o, "\xef\xbf\xbd", 3); o += 3; i += (size_t)-k; }
        else { memcpy(out + o, s + i, (size_t)k); o += (size_t)k; i += (size_t)k; }
    }
    return o;
}

/* serve's way: after each piece, everything but the tail that could still
 * become a character goes out; the end sends the rest. */
static size_t by_stream(const char *name, const char *s, const size_t *cut, int nc, char *out) {
    size_t o = 0, at = 0, sent = 0;
    for (int i = 0; i < nc; i++) {
        at += cut[i];
        size_t safe = at - pn_utf8_tail(s, at);
        checks++;
        if (safe < sent) {               /* serve's sent never moves back */
            if (++failures <= 20) fprintf(stderr, "FAIL %s: the stream went back\n", name);
            return 0;
        }
        o += whole(s + sent, safe - sent, out + o);
        sent = safe;
    }
    return o + whole(s + sent, at - sent, out + o);
}

/* s whole (a cut at 0 or at n), in two pieces at every cut between, and a
 * byte at a time, each the command line's way and serve's */
static void every_way(const char *name, const char *s, size_t n, const char *want, size_t wn) {
    size_t cut[MAXN];
    char out[3 * MAXN + 3];
    char how[32];
    for (size_t way = 0; way <= n + 1; way++) {
        int nc = 0;
        if (way <= n) {
            cut[nc++] = way;
            cut[nc++] = n - way;
            snprintf(how, sizeof how, "cut at %zu", way);
        } else {
            for (size_t i = 0; i < n; i++) cut[nc++] = 1;
            snprintf(how, sizeof how, "a byte at a time");
        }
        same(name, how, out, by_fix(name, s, cut, nc, out), want, wn);
        same(name, how, out, by_stream(name, s, cut, nc, out), want, wn);
    }
}

static void case_tests(void) {
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        char in[MAXN], want[3 * MAXN];
        size_t n = unhex(cases[i].in, in), wn = unhex(cases[i].want, want);
        every_way(cases[i].name, in, n, want, wn);
    }
}

/* zlib.crc32's, so that Python can say what it should be */
static uint32_t crc32_add(uint32_t crc, const char *s, size_t n) {
    crc = ~crc;
    for (size_t i = 0; i < n; i++) {
        crc ^= (unsigned char)s[i];
        for (int k = 0; k < 8; k++) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

/* Every string of len bytes over the alphabet a[0, na), in the order
 * Python's itertools.product writes them, read every way; each answer and a
 * newline go into the CRC. */
static uint32_t all_strings(const unsigned char *a, size_t na, size_t len, uint32_t crc) {
    size_t count = 1;
    for (size_t i = 0; i < len; i++) count *= na;
    for (size_t at = 0; at < count; at++) {
        char s[MAXN], out[3 * MAXN + 3];
        size_t rest = at;
        for (size_t i = len; i-- > 0; rest /= na) s[i] = (char)a[rest % na];
        size_t cut[1] = { len };
        size_t on = by_fix("an exhaustive string", s, cut, 1, out);
        every_way("an exhaustive string", s, len, out, on);
        out[on] = '\n';
        crc = crc32_add(crc, out, on + 1);
    }
    return crc;
}

/* Table 3-7's ranges by their edges: ASCII; the continuations, cut where a
 * second byte's ranges are (8F|90, 9F|A0); C0 and C1, which start nothing;
 * the starts of each length, with E0, ED, F0 and F4 on their own; F5 and FF.
 *
 *     python3 -c 'import itertools, zlib
 *     A = bytes.fromhex("00 41 7F 80 8F 90 9F A0 BF C0 C1 C2 DF E0 E1 EC ED EE EF F0 F1 F3 F4 F5 FF")
 *     c = 0
 *     for n in range(1, 5):
 *         for t in itertools.product(A, repeat=n):
 *             c = zlib.crc32(bytes(t).decode("utf-8", "replace").encode() + b"\n", c)
 *     print("%08X" % c)'
 *
 * says 3C6C90E2, and with itertools.product(range(256), repeat=2), every
 * pair of bytes, 1ADF1AB9. */
static void edge_tests(void) {
    static const unsigned char edges[] = {
        0x00, 0x41, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC1, 0xC2, 0xDF,
        0xE0, 0xE1, 0xEC, 0xED, 0xEE, 0xEF, 0xF0, 0xF1, 0xF3, 0xF4, 0xF5, 0xFF,
    };
    unsigned char bytes[256];
    uint32_t crc = 0;
    for (size_t len = 1; len <= 4; len++) crc = all_strings(edges, sizeof edges, len, crc);
    checks++;
    if (crc != 0x3C6C90E2u) {
        failures++;
        fprintf(stderr, "FAIL the edges' strings: CRC-32 %08X, Python's is 3C6C90E2\n", crc);
    }
    for (int i = 0; i < 256; i++) bytes[i] = (unsigned char)i;
    crc = all_strings(bytes, 256, 2, 0);
    checks++;
    if (crc != 0x1ADF1AB9u) {
        failures++;
        fprintf(stderr, "FAIL every pair of bytes: CRC-32 %08X, Python's is 1ADF1AB9\n", crc);
    }
}

int main(void) {
    case_tests();
    edge_tests();
    printf("utf8check: %u checks, %u failures\n", checks, failures);
    return failures ? 1 : 0;
}
