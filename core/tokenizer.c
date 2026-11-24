/* Byte-level BPE.
 *
 * The converter already inverted the GPT-2 byte-level alphabet and resolved
 * every merge rule into a (left_id, right_id) -> merged_id triple, so nothing
 * here touches a unicode round trip or hashes a string in the merge loop.
 * What remains is three things: carve out the added/special tokens, which are
 * matched literally and never take part in BPE; reproduce the checkpoint's
 * pre-tokenizer, a short Sequence of splits whose only interesting member is
 * one large alternation, hand-coded against the generated category table in
 * core/unicode.h because a regex engine is a dependency and this is four
 * predicates; and run BPE inside each pre-token with a heap, so a long CJK run
 * does not degrade into a quadratic merge scan.
 *
 * Twelve pre-tokenizer flavours are recorded in the file (tok.pretok, listed
 * in core/tokdata.h). Five of them are these:
 *
 *   PN_PRETOK_LLAMA3  Split(\p{N}{1,3}) -> the llama-3 alternation
 *   PN_PRETOK_LFM2    the same alternation alone, with \p{N}{1,3} inside it
 *   PN_PRETOK_SPARK   Split(\p{N}{1,3}) -> Split(CJK) -> an alternation over
 *                     P/S rather than "everything else" -> Digits(individual)
 *   PN_PRETOK_GPT2    Digits(individual) -> the original GPT-2 alternation
 *   PN_PRETOK_GRANITE42  that alternation alone, with no digit Split in front
 *
 * The last pair stand in the same relation as LLAMA3 and LFM2 below, and for
 * the same reason. Granite 4.2's tokenizer.json is one bare
 * ByteLevel(use_regex=true), which is the original GPT-2 pattern and nothing
 * else, where SmolLM2 puts Digits(individual_digits) ahead of it. So a digit
 * run reaches BPE whole and merges: "1234567" is ['123','45','67'] here and
 * seven separate pre-tokens there.
 *
 * Qwen2 and Qwen3 - and so Qwen3-Embedding - write Qwen3.5's alternation
 * without the marks: `\p{L}+` for the word and `[^\s\p{L}\p{N}]+` for the
 * symbols, the same bare `\p{N}` that takes one numeral at a time, and the
 * same NFC in front. It is llama-3's alternation with `num_max` 1, and it is
 * a flavour of its own because Qwen3.5's would join a combining mark to its
 * letter where this one ends the word at it.
 *
 * Cohere's (North) is the one cased alternation here, o200k_base's: a word
 * is a run of capitals then small letters, `[X]*[Y]+` or `[X]+[Y]*`, with X
 * = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and Y = [\p{Ll}\p{Lm}\p{Lo}\p{M}], so
 * "camelCase" is "camel" "Case", "iPHONE" is "i" "PHONE" and "HTTPServer"
 * is one piece. The contractions hang off the end of a word rather than
 * being a branch of their own, `[\r\n/]*` after a run of symbols takes
 * slashes as well as newlines, and digits go up to three at a time. In
 * front of that alternation is a Split of its own,
 * `\d{1,3}(?=(?:\d{3})*\b)`, which cuts a number into threes from its *end*
 * - "1234567" is "1" "234" "567" where the alternation's \p{N}{1,3} would
 * make it "123" "456" "7" - but only a number that ends at a word boundary,
 * so "1234abc" is left to the alternation. Its \d is Nd and its \b is onig's
 * \w, which is wider than the letters and digits (pnu_is_word).
 *
 * Aion's (PN_PRETOK_O200K) is the same alternation with nothing in front of
 * it, which is o200k_base itself: its digits group up to three from the
 * left, so "1234567" is "123" "456" "7" where North makes "1" "234" "567".
 * Its tokenizer.json writes the one Split inverted with the gaps removed
 * rather than isolated; the alternation leaves no character unmatched (its
 * last branches take any run of whitespace and any run of whatever is not a
 * letter, digit or space), so there are no gaps to remove and the two read
 * the same.
 *
 * The trailing ByteLevel(use_regex=false) stage every one of these files ends
 * with only performs the byte mapping the converter already undid: a no-op.
 *
 * A tokenizer.json can also set `ignore_merges` on its BPE model, and Llama
 * 3, SmolLM3, LFM2.5-2.6B and LFM3 do (the file says so in tok.ignore_merges).
 * Then a pre-token that is itself a vocabulary entry is that one token, and
 * the merges are never tried on it. They do not always arrive at it: merging
 * the best-ranked pair first can take a path that ends in a different split.
 * LFM3's vocabulary (and LFM2.5-2.6B's) holds 2347 entries that BPE alone
 * cuts, Llama 3.2's and SmolLM3's 584, " việc" among them (tests/tokcheck.py
 * --vocab-anyway, on files converted before the key). So bpe() looks the
 * whole pre-token up first, by its bytes.
 *
 * LFM2's alternation is the llama-3 one with `\p{N}+` replaced by
 * `\p{N}{1,3}` and the leading digit Split dropped, which looks like the same
 * tokenizer written two ways and is not. A Split ends a piece, and the
 * lookahead in `\s+(?!\S)` reads the end of a piece as the end of the input,
 * so cutting the digits out first changes what the whitespace before them
 * does: "  1" is ["  ", "1"] under llama-3 and [" ", " ", "1"] under LFM2.
 * They are separate flavours because they are separate tokenizers.
 *
 * K2-Horizon sits between LFM2 and Qwen3.5 and is neither. It takes LFM2's
 * `\p{N}{1,3}` and LFM2's `[^\s\p{L}\p{N}]+` symbol class, but writes its
 * word branch as `(?:\p{L}|\p{M}|\u200C|\u200D)+`. So a combining mark
 * joins its letter the way Qwen3.5's does, while still being able to start a
 * symbol run the way LFM2's does, and the two zero-width joiners hold a
 * grapheme together. Converted as LFM2 it differs on text carrying marks or a
 * joiner and on nothing else, which reaches a reader as one bad answer in a
 * script nobody on the project writes.
 *
 * Two flavours also normalise. Qwen3.5's tokenizer.json declares an NFC
 * normalizer, and skipping it is not a rounding error: "e" + U+0301 and "é"
 * are different token sequences. So PN_PRETOK_QWEN35 runs the input through
 * nfc_utf8() below before anything else touches it, against the tables in
 * core/nfc.h. K2-Horizon declares the same normalizer and gets the same
 * treatment. Which flavours normalise is decided here rather than recorded in
 * the file, for the same reason the alternations are: the flavour *is* the
 * tokenizer, normalizer included.
 *
 * Gemma 4's tokenizer is not byte-level at all (PN_PRETOK_GEMMA). It is a
 * SentencePiece vocabulary run as `tokenizers` BPE: spaces become U+2581
 * before anything else, there is no pre-tokenizer (its one Split, on " ",
 * runs after the normalizer has removed every space, so it never cuts), and
 * BPE starts from *characters* rather than bytes. A character with no token
 * of its own falls back to one <0xHH> token per byte, and those never merge.
 * The converter writes U+2581 back as a space in the pool, so the input
 * needs no normalizer here, and marks the 256 byte tokens PN_TF_BYTE.
 *
 * mmBERT's (PN_PRETOK_METASPACE) is Gemma's vocabulary and BPE behind a
 * Metaspace pre-tokenizer, which adds two things. Each run of text between
 * added tokens gets a U+2581 in front unless it starts with one (Metaspace's
 * prepend_scheme "always": per run, not once per input, so the "b" of
 * "a<unused0>b" and of "a\nb" is "▁b", "\n" being an added token), and
 * the run is cut before every U+2581, so "a  b" is "▁a" "▁" "▁b"
 * and no merge crosses a space. A U+2581 typed in the text is a space too,
 * since the normalizer only makes more of them. tests/tokcheck.py and the
 * golden strings in tests/mmbert/ hold it to HF id for id.
 *
 * Added tokens can also take the whitespace beside them (lstrip, rstrip:
 * PN_TF_LSTRIP, PN_TF_RSTRIP), which in mmBERT is <mask>: " <mask>" is the
 * one token, not "▁" and <mask>. The flags come from the converter, as
 * transformers resolves them (core/tokdata.h).
 *
 * Every alternation follows leftmost-first (Perl/onig) semantics, matching
 * the `tokenizers` crate, not POSIX leftmost-longest. That is what makes
 * `\s+` give back all but the last space of a run before a word: the negative
 * lookahead forces one character of backtracking.
 */
#include "pinfer.h"
#include "tokdata.h"
#include "unicode.h"
#include "nfc.h"

#include <stdlib.h>
#include <string.h>

struct pn_tokenizer {
    const pn_tok_hdr *h;
    const uint32_t   *offs;
    const uint8_t    *flags;
    const pn_merge   *merges;
    const uint32_t   *added;
    const uint8_t    *pool;
    uint32_t          pretok;

    int32_t byte_id[256];

    /* (a,b) -> rank, open addressing */
    uint64_t *mk;      /* key = (a<<32)|b, 0 = empty (id 0 is a special token
                          that never appears as a merge left operand) */
    uint32_t *mv;      /* rank */
    uint32_t  mcap;

    /* PN_PRETOK_GEMMA: codepoint -> the token that is that one character,
     * open addressing, key cp + 1 (0 = empty) */
    uint32_t *cp_key, *cp_id;
    uint32_t  cp_cap;

    /* ignore_merges: every ordinary token by its bytes, so that a pre-token
     * that is one is found whole. Open addressing, key id + 1 (0 = empty);
     * NULL when the file does not ask for it. */
    uint32_t *whole;
    uint32_t  whole_cap;

    /* first-byte bucket index over added tokens, longest-first within bucket */
    int32_t   added_head[256];
    int32_t  *added_next;

    char piece[512];   /* pn_tok_piece's terminated copy */
};

static inline const uint8_t *tok_bytes(pn_tokenizer *t, uint32_t id, uint32_t *len) {
    *len = t->offs[id + 1] - t->offs[id];
    return t->pool + t->offs[id];
}

/* The merge key. Both ids are shifted up by one so that the key is never
 * zero, which is what marks a free slot: in a llama-3 or LFM2 vocabulary id 0
 * is a special token and can never be a merge operand, but in a GPT-2-style
 * one - Qwen3.5's, SmolLM2's - id 0 is "!", and the merge ("!", "!") would
 * otherwise be written into the table as a hole and never found again. It cost
 * "!!" and every token built on it. */
static inline uint64_t mk_key(uint32_t a, uint32_t b) {
    return ((uint64_t)(a + 1) << 32) | (uint64_t)(b + 1);
}

static void mk_put(pn_tokenizer *t, uint64_t key, uint32_t rank) {
    uint64_t h = key * 0x9E3779B97F4A7C15ull;
    uint32_t i = (uint32_t)((h >> 32) & (t->mcap - 1));
    while (t->mk[i]) {
        if (t->mk[i] == key) return;   /* keep the best (first) rank */
        i = (i + 1) & (t->mcap - 1);
    }
    t->mk[i] = key; t->mv[i] = rank;
}

static int mk_get(pn_tokenizer *t, uint32_t a, uint32_t b, uint32_t *rank) {
    uint64_t key = mk_key(a, b);
    uint64_t h = key * 0x9E3779B97F4A7C15ull;
    uint32_t i = (uint32_t)((h >> 32) & (t->mcap - 1));
    while (t->mk[i]) {
        if (t->mk[i] == key) { *rank = t->mv[i]; return 1; }
        i = (i + 1) & (t->mcap - 1);
    }
    return 0;
}

static inline int u8len(unsigned char c);
static inline uint32_t u8cp(const char *s, int n, int *len);

/* Every ordinary token that is exactly one character, by codepoint. */
static void cp_index(pn_tokenizer *t) {
    uint32_t count = 0;
    for (int pass = 0; pass < 2; pass++) {
        if (pass) {
            t->cp_cap = 1;
            while (t->cp_cap < count * 2) t->cp_cap <<= 1;
            t->cp_key = pn_alloc(pn_size_mul(t->cp_cap, sizeof *t->cp_key,
                                              "tokenizer codepoint index"));
            t->cp_id  = pn_alloc(pn_size_mul(t->cp_cap, sizeof *t->cp_id,
                                              "tokenizer codepoint index"));
        }
        for (uint32_t id = 0; id < t->h->n_vocab; id++) {
            if (t->flags[id] & (PN_TF_ADDED | PN_TF_BYTE)) continue;
            uint32_t n; const uint8_t *b = tok_bytes(t, id, &n);
            int l;
            if (!n || u8len(b[0]) != (int)n) continue;
            uint32_t cp = u8cp((const char *)b, (int)n, &l);
            if (!pass) { count++; continue; }
            uint32_t i = (cp * 0x9E3779B1u) & (t->cp_cap - 1);
            while (t->cp_key[i] && t->cp_key[i] != cp + 1) i = (i + 1) & (t->cp_cap - 1);
            if (!t->cp_key[i]) { t->cp_key[i] = cp + 1; t->cp_id[i] = id; }
        }
    }
}

static int cp_get(const pn_tokenizer *t, uint32_t cp) {
    uint32_t i = (cp * 0x9E3779B1u) & (t->cp_cap - 1);
    while (t->cp_key[i]) {
        if (t->cp_key[i] == cp + 1) return (int)t->cp_id[i];
        i = (i + 1) & (t->cp_cap - 1);
    }
    return -1;
}

/* FNV-1a over a token's bytes, for the whole-token index. */
static uint32_t bytes_hash(const uint8_t *b, uint32_t n) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; i++) h = (h ^ b[i]) * 16777619u;
    return h;
}

/* Every ordinary token by its bytes, the first id of any two that spell the
 * same bytes. Added tokens stay out: the encoder has carved every one of
 * them out of the text before a pre-token is cut. */
static void whole_index(pn_tokenizer *t) {
    uint32_t count = 0;
    for (uint32_t id = 0; id < t->h->n_vocab; id++)
        if (!(t->flags[id] & PN_TF_ADDED) && t->offs[id + 1] > t->offs[id]) count++;
    if (count > UINT32_MAX / 4) pn_die("tokenizer: %u tokens is too many to index", count);
    t->whole_cap = 1;
    while (t->whole_cap < count * 2) t->whole_cap <<= 1;
    t->whole = pn_alloc(pn_size_mul(t->whole_cap, sizeof *t->whole, "tokenizer token index"));
    for (uint32_t id = 0; id < t->h->n_vocab; id++) {
        uint32_t n; const uint8_t *b = tok_bytes(t, id, &n);
        if ((t->flags[id] & PN_TF_ADDED) || !n) continue;
        uint32_t i = bytes_hash(b, n) & (t->whole_cap - 1);
        for (;;) {
            if (!t->whole[i]) { t->whole[i] = id + 1; break; }
            uint32_t m; const uint8_t *c = tok_bytes(t, t->whole[i] - 1, &m);
            if (m == n && !memcmp(b, c, n)) break;
            i = (i + 1) & (t->whole_cap - 1);
        }
    }
}

/* The token that is exactly these bytes, or -1. */
static int32_t whole_get(pn_tokenizer *t, const char *s, int n) {
    uint32_t i = bytes_hash((const uint8_t *)s, (uint32_t)n) & (t->whole_cap - 1);
    while (t->whole[i]) {
        uint32_t m; const uint8_t *b = tok_bytes(t, t->whole[i] - 1, &m);
        if (m == (uint32_t)n && !memcmp(b, s, (size_t)n)) return (int32_t)(t->whole[i] - 1);
        i = (i + 1) & (t->whole_cap - 1);
    }
    return -1;
}

pn_tokenizer *pn_tok_load(const void *blob, size_t size, uint32_t pretok_id,
                          int ignore_merges) {
    const pn_tok_hdr *h = blob;
    if (size < sizeof *h || h->magic != PN_TOK_MAGIC) pn_die("bad tokenizer blob");
    if (pretok_id >= PN_PRETOK_COUNT) pn_die("unknown pre-tokenizer flavour %u", pretok_id);
    /* Gemma's BPE starts from characters and its pool spells U+2581 as a
     * space, so a lookup by bytes would answer for different text. No Gemma
     * tokenizer.json sets the flag, and a file that does is refused. */
    int chars = pretok_id == PN_PRETOK_GEMMA || pretok_id == PN_PRETOK_METASPACE;
    if (ignore_merges && chars)
        pn_die("ignore_merges on a character-level (Gemma) vocabulary");
    pn_tokenizer *t = pn_alloc(sizeof *t);
    t->h      = h;
    t->pretok = pretok_id;
    t->offs   = (const uint32_t *)((const char *)blob + h->off_offsets);
    t->flags  = (const uint8_t  *)((const char *)blob + h->off_flags);
    t->merges = (const pn_merge *)((const char *)blob + h->off_merges);
    t->added  = (const uint32_t *)((const char *)blob + h->off_added);
    t->pool   = (const uint8_t  *)((const char *)blob + h->off_strings);

    for (int i = 0; i < 256; i++) { t->byte_id[i] = -1; t->added_head[i] = -1; }
    for (uint32_t id = 0; id < h->n_vocab; id++) {
        if (t->flags[id] & PN_TF_ADDED) continue;
        uint32_t n; const uint8_t *b = tok_bytes(t, id, &n);
        /* a Gemma vocabulary falls back to its <0xHH> tokens only */
        if (chars && !(t->flags[id] & PN_TF_BYTE)) continue;
        if (n == 1 && t->byte_id[b[0]] < 0) t->byte_id[b[0]] = (int32_t)id;
    }
    if (chars) cp_index(t);
    if (ignore_merges) whole_index(t);
    /* Not every vocabulary covers all 256 bytes: SmolLM2 drops 21 of them
     * (six unused C0 controls and the byte values that cannot begin a
     * well-formed UTF-8 sequence). A vocabulary with an <unk> spends it on
     * those; one without simply has no token for the byte, and the reference
     * implementation drops it, leaving the bytes on either side adjacent and
     * free to merge. byte_id = -1 is that drop. */
    {
        int32_t unk = -1;
        for (uint32_t id = 0; id < h->n_vocab; id++) {
            uint32_t n; const uint8_t *b = tok_bytes(t, id, &n);
            if (n == 5 && !memcmp(b, "<unk>", 5)) { unk = (int32_t)id; break; }
        }
        if (unk >= 0)
            for (int i = 0; i < 256; i++)
                if (t->byte_id[i] < 0) t->byte_id[i] = unk;
    }

    t->mcap = 1;
    while (t->mcap < h->n_merges * 2) t->mcap <<= 1;
    t->mk = pn_alloc(pn_size_mul(t->mcap, sizeof *t->mk, "tokenizer merge index"));
    t->mv = pn_alloc(pn_size_mul(t->mcap, sizeof *t->mv, "tokenizer merge index"));
    for (uint32_t r = 0; r < h->n_merges; r++)
        mk_put(t, mk_key(t->merges[r].a, t->merges[r].b), r);

    /* added tokens arrive sorted longest-first; preserve that per bucket */
    t->added_next = pn_alloc(pn_size_mul(h->n_added ? h->n_added : 1,
                                         sizeof *t->added_next, "added-token index"));
    for (int32_t i = (int32_t)h->n_added - 1; i >= 0; i--) {
        uint32_t n; const uint8_t *b = tok_bytes(t, t->added[i], &n);
        if (!n) { t->added_next[i] = -1; continue; }
        t->added_next[i] = t->added_head[b[0]];
        t->added_head[b[0]] = i;
    }
    return t;
}

void pn_tok_free(pn_tokenizer *t) {
    if (!t) return;
    free(t->mk); free(t->mv); free(t->added_next); free(t->cp_key); free(t->cp_id);
    free(t->whole); free(t);
}

uint32_t pn_tok_vocab_size(pn_tokenizer *t) { return t->h->n_vocab; }

/* ------------------------------------------------------------- utf-8 ---- */

static inline int u8len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

/* Decodes one codepoint. A truncated sequence at the end of the buffer would
 * read past it, so the caller's length is honoured by clamping the form. */
static inline uint32_t u8cp(const char *s, int n, int *len) {
    const unsigned char *u = (const unsigned char *)s;
    int k = u8len(u[0]);
    if (k > n) k = 1;
    *len = k;
    switch (k) {
    case 1: return u[0];
    case 2: return ((uint32_t)(u[0] & 0x1F) << 6) | (u[1] & 0x3F);
    case 3: return ((uint32_t)(u[0] & 0x0F) << 12) | ((uint32_t)(u[1] & 0x3F) << 6) | (u[2] & 0x3F);
    default: return ((uint32_t)(u[0] & 0x07) << 18) | ((uint32_t)(u[1] & 0x3F) << 12) |
                    ((uint32_t)(u[2] & 0x3F) << 6) | (u[3] & 0x3F);
    }
}

/* ------------------------------------------------------ pre-tokenizer --- */

typedef int (*cp_pred)(uint32_t);

static int p_letter(uint32_t c) { return pnu_class(c) == PNU_L; }
static int p_num(uint32_t c)    { return pnu_class(c) == PNU_N; }
static int p_space(uint32_t c)  { return pnu_is_space(c); }
static int p_cjk(uint32_t c)    { return pnu_is_cjk(c); }
/* [^\s\p{L}\p{N}] — one character that is none of those */
static int p_other(uint32_t c)  { return !p_space(c) && !p_letter(c) && !p_num(c); }
static int p_lm(uint32_t c)     { uint8_t k = pnu_class(c); return k == PNU_L || k == PNU_M; }
/* [^\s\p{L}\p{M}\p{N}] — the same, with combining marks excluded too */
static int p_other_m(uint32_t c) { return p_other(c) && pnu_class(c) != PNU_M; }
/* (?:\p{L}|\p{M}|\u200C|\u200D) — K2-Horizon's word class. The two joiners
 * are format characters and not marks, so they are named one at a time:
 * without them an emoji ZWJ sequence or a Persian ZWNJ ends the word and
 * starts a run of punctuation in the middle of a grapheme. */
static int p_lmz(uint32_t c) { return p_lm(c) || c == 0x200C || c == 0x200D; }
static int p_ps(uint32_t c)     { uint8_t k = pnu_class(c); return k == PNU_P || k == PNU_S; }
/* Cohere's cased classes (alt_o200k): X, what a word's capitals are, and Y,
 * what its small letters are. The letters without case and the marks are in
 * both. */
static int p_upper(uint32_t c) {
    uint8_t g = pnu_gc(c);
    return g == PNU_GC_LU || g == PNU_GC_LT || g == PNU_GC_LM || g == PNU_GC_LO
        || pnu_class(c) == PNU_M;
}
static int p_lower(uint32_t c) {
    uint8_t g = pnu_gc(c);
    return g == PNU_GC_LL || g == PNU_GC_LM || g == PNU_GC_LO || pnu_class(c) == PNU_M;
}
/* \d, which onig reads as Nd alone: no superscripts, fractions or numerals
 * that are letters (Cohere's digit Split) */
static int p_digit(uint32_t c)  { return pnu_gc(c) == PNU_GC_ND; }
static int p_alpha(uint32_t c)  { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
/* the leading ASCII punctuation class of the Spark alternation's first branch */
static int p_ascii_punct(uint32_t c) {
    return c && c <= 0x7E && strchr("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", (int)c) != NULL;
}

/* Length in bytes of the run of codepoints satisfying `p`, at most `maxn` of
 * them (0 = unbounded). This is every X+ and X{1,k} in every branch below. */
static int run_n(const char *s, int n, cp_pred p, int maxn) {
    int i = 0, k = 0, l;
    while (i < n && (!maxn || k < maxn)) {
        if (!p(u8cp(s + i, n - i, &l))) break;
        i += l; k++;
    }
    return i;
}

/* apostrophe then one of s t re ve m ll d; `ci` folds case as (?i:) does.
 * Order matters — it is alternation, so 're is tried before 'm and a bare
 * 'r never matches.
 *
 * onig's (?i) is Unicode case folding, and one non-ASCII letter folds onto
 * these: U+017F LATIN SMALL LETTER LONG S, whose fold is "s". So "don'ſx" is
 * "don" "'ſ" "x" in every (?i) flavour (Llama-3.2, Qwen3.5, LFM2.5,
 * K2-Horizon and Qwen3's tokenizer.json all say so under tokenizers 0.23.2),
 * where an ASCII fold would read "'ſx" as one word. Measured over every
 * codepoint through North's tokenizer.json, no other letter folds onto s, t,
 * m, d, r, e, v or l. */
static int contraction_len(const char *s, int n, int ci) {
    if (n < 2 || s[0] != '\'') return 0;
    if (ci && n >= 3 && (unsigned char)s[1] == 0xC5 && (unsigned char)s[2] == 0xBF)
        return 3;                                    /* 'ſ, U+017F in UTF-8 */
    unsigned char c = (unsigned char)s[1], l = c;
    if (ci && c >= 'A' && c <= 'Z') l = (unsigned char)(c + 32);
    if (l == 's' || l == 't' || l == 'm' || l == 'd') return 2;
    if (n >= 3) {
        unsigned char c2 = (unsigned char)s[2], l2 = c2;
        if (ci && c2 >= 'A' && c2 <= 'Z') l2 = (unsigned char)(c2 + 32);
        if ((l == 'r' && l2 == 'e') || (l == 'v' && l2 == 'e') || (l == 'l' && l2 == 'l'))
            return 3;
    }
    return 0;
}

/* `\s+(?!\S)` then `\s+`: the greedy run gives back its last character when a
 * non-space follows, so the word after it keeps the space in front of it. */
static int space_tail(const char *s, int n) {
    int p = 0, l, last = 0;
    while (p < n) {
        if (!p_space(u8cp(s + p, n - p, &l))) break;
        last = p; p += l;
    }
    if (!p) return 0;
    if (p == n) return p;       /* the run reaches the end of the piece */
    return last > 0 ? last : p; /* drop the final whitespace character */
}

/* \s* [\r\n]+ — backtracking gives characters back until a CR/LF can start
 * the second half, so the match ends at the *last* CR/LF in the run:
 * "  \n  " matches "  \n" and leaves the trailing blanks behind. 0 when the
 * whitespace run has no CR/LF in it. */
static int crlf_tail(const char *s, int n) {
    int p = 0, l, last_crlf = -1;
    while (p < n) {
        uint32_t c = u8cp(s + p, n - p, &l);
        if (!p_space(c)) break;
        if (c == '\r' || c == '\n') last_crlf = p;
        p += l;
    }
    if (last_crlf < 0) return 0;
    int q = last_crlf;
    while (q < n && (s[q] == '\r' || s[q] == '\n')) q++;
    return q;
}

enum { ALT_LLAMA3, ALT_LFM2, ALT_SPARK, ALT_GPT2, ALT_QWEN35, ALT_K2, ALT_QWEN2, ALT_O200K };

/* (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+|
 *  ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * `num_max` is 0 for llama-3 (a preceding Split has already cut the digit
 * runs into threes), 3 for LFM2 (which does the cutting here) and 1 for
 * Qwen3.5 and Qwen2, whose `\p{N}` matches exactly one numeral.
 *
 * `p_word` and `p_sym` are the other axis, and the two move independently.
 * llama-3 and LFM2 write `\p{L}+` and `[^\s\p{L}\p{N}]+`. Qwen3.5 moves
 * combining marks into the word and out of the symbols — `[\p{L}\p{M}]+` and
 * `[^\s\p{L}\p{M}\p{N}]+` — so a mark joins the letter it follows instead
 * of ending the word and starting a run of punctuation. K2-Horizon takes the
 * first half of that and not the second: `(?:\p{L}|\p{M}|\u200C|\u200D)+`
 * with the symbol class left as LFM2 has it. That is why this is two
 * predicates and not one flag. The *optional* character in front of the word
 * branch is `[^\r\n\p{L}\p{N}]` in all of them, marks included: unchanged. */
static int alt_llama3(const char *s, int n, int num_max,
                      cp_pred p_word, cp_pred p_sym) {
    int l; uint32_t cp = u8cp(s, n, &l);

    { int m = contraction_len(s, n, 1); if (m) return m; }

    /* [^\r\n\p{L}\p{N}]? \p{L}+ — the optional character is greedy, so
     * " hello" is one piece, but it backtracks when no letter follows. */
    if (cp != '\r' && cp != '\n' && !p_letter(cp) && !p_num(cp)) {
        int p = l + run_n(s + l, n - l, p_word, 0);
        if (p > l) return p;
    }
    { int p = run_n(s, n, p_word, 0); if (p) return p; }

    { int p = run_n(s, n, p_num, num_max); if (p) return p; }

    /* ' '? [^\s\p{L}\p{N}]+ [\r\n]* — the trailing newline run is what keeps
     * "!\n\n" in one piece. */
    for (int opt = (cp == ' '); opt >= 0; opt--) {
        int st = opt ? l : 0;
        int p = st + run_n(s + st, n - st, p_sym, 0);
        if (p > st) {
            while (p < n && (s[p] == '\r' || s[p] == '\n')) p++;
            return p;
        }
    }

    { int p = crlf_tail(s, n); if (p) return p; }
    return space_tail(s, n);
}

/* [[:punct:]][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+|
 * [\r\n]|\s+(?!\S)|\s+ */
static int alt_spark(const char *s, int n) {
    int l; uint32_t cp = u8cp(s, n, &l);

    if (p_ascii_punct(cp)) {
        int p = l + run_n(s + l, n - l, p_alpha, 0);
        if (p > l) return p;
    }

    /* the optional class excludes CR/LF, L, P and S — marks and digits qualify */
    for (int opt = 1; opt >= 0; opt--) {
        int st = 0;
        if (opt) {
            uint8_t k = pnu_class(cp);
            if (cp == '\r' || cp == '\n' || k == PNU_L || k == PNU_P || k == PNU_S) continue;
            st = l;
        }
        int p = st + run_n(s + st, n - st, p_lm, 0);
        if (p > st) return p;
    }

    for (int opt = (cp == ' '); opt >= 0; opt--) {
        int st = opt ? l : 0;
        int p = st + run_n(s + st, n - st, p_ps, 0);
        if (p > st) return p;
    }

    if (cp == '\r' || cp == '\n') return l;
    return space_tail(s, n);
}

/* 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
 * — the original, case-sensitive, with no CR/LF branches at all. */
static int alt_gpt2(const char *s, int n) {
    static const cp_pred cls[3] = { p_letter, p_num, p_other };
    int l; uint32_t cp = u8cp(s, n, &l);

    { int m = contraction_len(s, n, 0); if (m) return m; }

    for (int b = 0; b < 3; b++)
        for (int opt = (cp == ' '); opt >= 0; opt--) {
            int st = opt ? l : 0;
            int p = st + run_n(s + st, n - st, cls[b], 0);
            if (p > st) return p;
        }

    return space_tail(s, n);
}

/* One word of o200k's two cased branches, from byte `st`: X* Y+ when
 * `need_lower`, else X+ Y*; its end, or 0 for none. X* is greedy and gives
 * back characters until Y+ can match, so when no small letter follows the
 * capitals the word ends just after the last of them that is also a Y - an
 * uncased letter or a mark - and "日HELLO" is "日" then "HELLO". */
static int cased_word(const char *s, int n, int st, int need_lower) {
    int l, a = st + run_n(s + st, n - st, p_upper, 0);
    if (!need_lower) return a > st ? a + run_n(s + a, n - a, p_lower, 0) : 0;
    if (a < n && p_lower(u8cp(s + a, n - a, &l)))
        return a + run_n(s + a, n - a, p_lower, 0);
    int end = 0;
    for (int i = st; i < a; i += l)
        if (p_lower(u8cp(s + i, n - i, &l))) end = i + l;
    return end;
}

/* [^\r\n\p{L}\p{N}]?X*Y+C? | [^\r\n\p{L}\p{N}]?X+Y*C? | \p{N}{1,3} |
 *  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
 * with X and Y p_upper and p_lower, and C the (?i) contractions: o200k_base,
 * as Cohere's tokenizer.json writes it. Each word branch tries the optional
 * leading character first and then goes without it, before the next branch
 * is tried. */
static int alt_o200k(const char *s, int n) {
    int l; uint32_t cp = u8cp(s, n, &l);
    int lead = cp != '\r' && cp != '\n' && !p_letter(cp) && !p_num(cp);

    for (int need_lower = 1; need_lower >= 0; need_lower--)
        for (int opt = lead; opt >= 0; opt--) {
            int e = cased_word(s, n, opt ? l : 0, need_lower);
            if (e) return e + contraction_len(s + e, n - e, 1);
        }

    { int p = run_n(s, n, p_num, 3); if (p) return p; }

    for (int opt = (cp == ' '); opt >= 0; opt--) {
        int st = opt ? l : 0;
        int p = st + run_n(s + st, n - st, p_other, 0);
        if (p > st) {
            while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) p++;
            return p;
        }
    }

    { int p = crlf_tail(s, n); if (p) return p; }
    return space_tail(s, n);
}

static int alt_match(const char *s, int n, int mode) {
    switch (mode) {
    case ALT_LLAMA3: return alt_llama3(s, n, 0, p_letter, p_other);
    case ALT_LFM2:   return alt_llama3(s, n, 3, p_letter, p_other);
    case ALT_QWEN35: return alt_llama3(s, n, 1, p_lm,     p_other_m);
    case ALT_K2:     return alt_llama3(s, n, 3, p_lmz,    p_other);
    case ALT_QWEN2:  return alt_llama3(s, n, 1, p_letter, p_other);
    case ALT_SPARK:  return alt_spark(s, n);
    case ALT_O200K:  return alt_o200k(s, n);
    default:         return alt_gpt2(s, n);
    }
}

/* ----------------------------------------------------------- BPE core --- */

typedef struct { int32_t prev, next; uint32_t id; } sym;
typedef struct { uint32_t rank, a, b; int32_t left, right; } cand;

/* Ties on rank are broken by position, leftmost first — the `tokenizers`
 * crate orders its merge heap by (rank, pos) and the result differs on
 * repetitive input if you don't. */
static inline int cand_lt(const cand *x, const cand *y) {
    return x->rank != y->rank ? x->rank < y->rank : x->left < y->left;
}

typedef struct {
    pn_tokenizer *t;
    int32_t *out;
    int      n, max;
    sym     *syms;  int sym_cap;      /* scratch, grown as needed */
    cand    *heap;  int heap_n, heap_cap;
    char    *pre;   int pre_cap;      /* PN_PRETOK_METASPACE: a run with its U+2581 */
} enc_state;

typedef void (*stage_fn)(enc_state *e, const char *s, int n);

static void heap_push(enc_state *e, cand c) {
    if (e->heap_n == e->heap_cap) {
        e->heap_cap = e->heap_cap ? e->heap_cap * 2 : 256;
        e->heap = realloc(e->heap, (size_t)e->heap_cap * sizeof(cand));
    }
    int i = e->heap_n++;
    e->heap[i] = c;
    while (i > 0) {
        int p = (i - 1) / 2;
        if (!cand_lt(&e->heap[i], &e->heap[p])) break;
        cand tmp = e->heap[p]; e->heap[p] = e->heap[i]; e->heap[i] = tmp;
        i = p;
    }
}

static cand heap_pop(enc_state *e) {
    cand top = e->heap[0];
    e->heap[0] = e->heap[--e->heap_n];
    int i = 0;
    for (;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < e->heap_n && cand_lt(&e->heap[l], &e->heap[m])) m = l;
        if (r < e->heap_n && cand_lt(&e->heap[r], &e->heap[m])) m = r;
        if (m == i) break;
        cand tmp = e->heap[m]; e->heap[m] = e->heap[i]; e->heap[i] = tmp;
        i = m;
    }
    return top;
}

static void try_pair(enc_state *e, int32_t l, int32_t r) {
    if (l < 0 || r < 0) return;
    uint32_t rank;
    if (!mk_get(e->t, e->syms[l].id, e->syms[r].id, &rank)) return;
    cand c = { rank, e->syms[l].id, e->syms[r].id, l, r };
    heap_push(e, c);
}

static void bpe_merge(enc_state *e, int n);

/* The last stage of every flavour: BPE over one pre-token's bytes, unless
 * the file has ignore_merges and the pre-token is a token. */
static void bpe(enc_state *e, const char *s, int n) {
    if (n <= 0) return;
    if (e->t->whole) {
        int32_t id = whole_get(e->t, s, n);
        if (id >= 0) {
            if (e->n < e->max) e->out[e->n] = id;
            e->n++;
            return;
        }
    }

    if (n + 1 > e->sym_cap) {
        e->sym_cap = n + 1;
        e->syms = realloc(e->syms, (size_t)e->sym_cap * sizeof(sym));
    }
    int ns = 0;
    for (int i = 0; i < n; i++) {
        int32_t id = e->t->byte_id[(unsigned char)s[i]];
        if (id < 0) continue;                 /* no token for this byte */
        e->syms[ns].id = (uint32_t)id;
        e->syms[ns].prev = ns - 1;
        e->syms[ns].next = ns + 1;
        ns++;
    }
    bpe_merge(e, ns);
}

/* Gemma's start: one symbol per character that has a token, one <0xHH> per
 * byte of one that does not. A U+2581 typed in the text is a space: the
 * reference turns every space into one before BPE, after which the two are
 * the same character, and the pool spells that character as a space. */
static void bpe_chars(enc_state *e, const char *s, int n) {
    if (n <= 0) return;
    if (n + 1 > e->sym_cap) {
        e->sym_cap = n + 1;
        e->syms = realloc(e->syms, (size_t)e->sym_cap * sizeof(sym));
    }
    int ns = 0;
    for (int i = 0; i < n; ) {
        int l;
        uint32_t cp = u8cp(s + i, n - i, &l);
        /* A byte that does not start a whole, well-formed sequence is a byte,
         * not the Latin-1 character u8cp would read it as: one <0xHH>. */
        int ok = (unsigned char)s[i] < 0x80 || (l > 1 && l <= n - i);
        for (int k = 1; ok && k < l; k++) ok = ((unsigned char)s[i + k] & 0xC0) == 0x80;
        if (!ok) l = 1;
        int id = ok ? cp_get(e->t, cp == 0x2581 ? ' ' : cp) : -1;
        if (id >= 0) {
            e->syms[ns].id = (uint32_t)id;
            e->syms[ns].prev = ns - 1; e->syms[ns].next = ns + 1; ns++;
        } else {
            for (int k = 0; k < l; k++) {
                int32_t b = e->t->byte_id[(unsigned char)s[i + k]];
                if (b < 0) continue;
                e->syms[ns].id = (uint32_t)b;
                e->syms[ns].prev = ns - 1; e->syms[ns].next = ns + 1; ns++;
            }
        }
        i += l;
    }
    bpe_merge(e, ns);
}

/* The merge loop both starts share: the best-ranked adjacent pair first,
 * leftmost on a tie, until no pair has a rule. */
static void bpe_merge(enc_state *e, int n) {
    if (!n) return;
    e->syms[n - 1].next = -1;
    e->heap_n = 0;
    for (int i = 0; i + 1 < n; i++) try_pair(e, i, i + 1);

    while (e->heap_n) {
        cand c = heap_pop(e);
        /* stale? */
        if (e->syms[c.left].id != c.a) continue;
        if (e->syms[c.left].next != c.right) continue;
        if (e->syms[c.right].id != c.b) continue;

        uint32_t rank;
        if (!mk_get(e->t, c.a, c.b, &rank)) continue;
        e->syms[c.left].id = e->t->merges[rank].ab;

        int32_t rr = e->syms[c.right].next;
        e->syms[c.left].next = rr;
        if (rr >= 0) e->syms[rr].prev = c.left;
        e->syms[c.right].id = 0xFFFFFFFFu;   /* dead */

        try_pair(e, e->syms[c.left].prev, c.left);
        try_pair(e, c.left, rr);
    }

    for (int32_t i = 0; i >= 0 && i < n; i = e->syms[i].next) {
        if (e->n < e->max) e->out[e->n] = (int32_t)e->syms[i].id;
        e->n++;
    }
}

/* ------------------------------------------------------- stage plumbing -- */

/* A Split with Isolated behaviour: runs of at most `maxn` codepoints matching
 * `p` come out as their own pieces and the text between them is passed on
 * whole. maxn = 1 is Digits(individual_digits), 3 is Split(\p{N}{1,3}),
 * 0 is the unbounded CJK split. */
static void split_runs(enc_state *e, const char *s, int n, cp_pred p, int maxn,
                       stage_fn next) {
    int i = 0, gap = 0;
    while (i < n) {
        int l;
        if (p(u8cp(s + i, n - i, &l))) {
            int st = i;
            i += run_n(s + i, n - i, p, maxn);
            if (st > gap) next(e, s + gap, st - gap);
            next(e, s + st, i - st);
            gap = i;
        } else i += l;
    }
    if (n > gap) next(e, s + gap, n - gap);
}

/* A Split on one of the alternations, also Isolated. Anything the alternation
 * cannot match is accumulated and passed on as one piece. */
static void split_alt(enc_state *e, const char *s, int n, int mode, stage_fn next) {
    int i = 0, gap = 0;
    while (i < n) {
        int m = alt_match(s + i, n - i, mode);
        if (m > 0) {
            if (i > gap) next(e, s + gap, i - gap);
            next(e, s + i, m);
            i += m; gap = i;
        } else { int l; u8cp(s + i, n - i, &l); i += l; }
    }
    if (n > gap) next(e, s + gap, n - gap);
}

/* Split(\d{1,3}(?=(?:\d{3})*\b)), Isolated: Cohere's thousands. The
 * lookahead can only be met at the end of a run of digits, since there is no
 * word boundary between two of them, and there only when what follows is
 * not a word character. So a run that ends at a boundary is cut into threes
 * counted from its end - the first piece takes what is left over - and a run
 * that ends against a letter, a mark, "_" or any other word character is not
 * cut at all and goes on with the text around it. */
static void split_thousands(enc_state *e, const char *s, int n, stage_fn next) {
    int i = 0, gap = 0, l;
    while (i < n) {
        if (!p_digit(u8cp(s + i, n - i, &l))) { i += l; continue; }
        int st = i, k = 0;
        while (i < n && p_digit(u8cp(s + i, n - i, &l))) { i += l; k++; }
        if (i < n && pnu_is_word(u8cp(s + i, n - i, &l))) continue;
        if (st > gap) next(e, s + gap, st - gap);
        for (int g = k % 3 ? k % 3 : 3; st < i; g = 3) {
            int q = st;
            for (int j = 0; j < g; j++) { u8cp(s + q, n - q, &l); q += l; }
            next(e, s + st, q - st);
            st = q;
        }
        gap = i;
    }
    if (n > gap) next(e, s + gap, n - gap);
}

/* The pipelines, written out rather than built from a table: each stage
 * names the one that follows it, and the chain ends at bpe(). */
static void st_l3_alt(enc_state *e, const char *s, int n) { split_alt(e, s, n, ALT_LLAMA3, bpe); }
static void pre_llama3(enc_state *e, const char *s, int n) { split_runs(e, s, n, p_num, 3, st_l3_alt); }

static void pre_lfm2(enc_state *e, const char *s, int n) { split_alt(e, s, n, ALT_LFM2, bpe); }

static void pre_qwen35(enc_state *e, const char *s, int n) { split_alt(e, s, n, ALT_QWEN35, bpe); }
static void pre_k2(enc_state *e, const char *s, int n) { split_alt(e, s, n, ALT_K2, bpe); }
static void pre_qwen2(enc_state *e, const char *s, int n) { split_alt(e, s, n, ALT_QWEN2, bpe); }

static void st_g2_alt(enc_state *e, const char *s, int n) { split_alt(e, s, n, ALT_GPT2, bpe); }
static void pre_gpt2(enc_state *e, const char *s, int n) { split_runs(e, s, n, p_num, 1, st_g2_alt); }

static void pre_granite42(enc_state *e, const char *s, int n) { split_alt(e, s, n, ALT_GPT2, bpe); }

static void st_sp_dig(enc_state *e, const char *s, int n) { split_runs(e, s, n, p_num, 1, bpe); }
static void st_sp_alt(enc_state *e, const char *s, int n) { split_alt(e, s, n, ALT_SPARK, st_sp_dig); }
static void st_sp_cjk(enc_state *e, const char *s, int n) { split_runs(e, s, n, p_cjk, 0, st_sp_alt); }
static void pre_spark(enc_state *e, const char *s, int n) { split_runs(e, s, n, p_num, 3, st_sp_cjk); }

static void st_co_alt(enc_state *e, const char *s, int n) { split_alt(e, s, n, ALT_O200K, bpe); }
static void pre_cohere(enc_state *e, const char *s, int n) { split_thousands(e, s, n, st_co_alt); }
static void pre_o200k(enc_state *e, const char *s, int n) { split_alt(e, s, n, ALT_O200K, bpe); }

/* Whether s[0..n) starts with a space or U+2581, and how long that is. */
static int metaspace_at(const char *s, int n) {
    if (n >= 1 && s[0] == ' ') return 1;
    if (n >= 3 && !memcmp(s, "\xe2\x96\x81", 3)) return 3;
    return 0;
}

/* One run between added tokens: a U+2581 in front unless it has one, then
 * BPE on each piece that starts at a U+2581 (or a space: bpe_chars reads the
 * two as the same character). */
static void pre_metaspace(enc_state *e, const char *s, int n) {
    if (!metaspace_at(s, n)) {
        if (n + 2 > e->pre_cap) {
            e->pre_cap = n + 2;
            e->pre = realloc(e->pre, (size_t)e->pre_cap);
            if (!e->pre) pn_die("out of memory in the tokenizer");
        }
        e->pre[0] = ' ';
        memcpy(e->pre + 1, s, (size_t)n);
        s = e->pre; n++;
    }
    int start = 0;
    for (int i = metaspace_at(s, n); i < n; ) {
        int w = metaspace_at(s + i, n - i);
        if (w) { bpe_chars(e, s + start, i - start); start = i; i += w; }
        else i += u8len((unsigned char)s[i]);
    }
    bpe_chars(e, s + start, n - start);
}

static void encode_text(enc_state *e, const char *s, int n) {
    if (n <= 0) return;
    switch (e->t->pretok) {
    case PN_PRETOK_LLAMA3: pre_llama3(e, s, n); break;
    case PN_PRETOK_SPARK:  pre_spark(e, s, n);  break;
    case PN_PRETOK_LFM2:   pre_lfm2(e, s, n);   break;
    case PN_PRETOK_QWEN35: pre_qwen35(e, s, n); break;
    case PN_PRETOK_K2:     pre_k2(e, s, n);     break;
    case PN_PRETOK_QWEN2:  pre_qwen2(e, s, n);  break;
    case PN_PRETOK_GRANITE42: pre_granite42(e, s, n); break;
    case PN_PRETOK_GEMMA:  bpe_chars(e, s, n);  break;
    case PN_PRETOK_COHERE: pre_cohere(e, s, n); break;
    case PN_PRETOK_METASPACE: pre_metaspace(e, s, n); break;
    case PN_PRETOK_O200K:  pre_o200k(e, s, n);  break;
    default:               pre_gpt2(e, s, n);   break;
    }
}

/* ------------------------------------------------------------ NFC ------- */
/*
 * Unicode canonical composition: decompose, canonically order the combining
 * marks, recompose. The three tables come from core/nfc.h; Hangul is a formula
 * rather than a table and is written out here.
 *
 * This is the whole of `{"type": "NFC"}`, and it is the same three steps
 * UAX #15 specifies, in the same order. It is worth spelling out that the
 * decomposition step is not optional even though the name says "composition":
 * U+2000 EN QUAD decomposes to U+2002 EN SPACE and nothing recomposes it, so a
 * composition-only implementation would agree with the reference on accented
 * letters and disagree on spaces.
 */

static int nfc_decomp(uint32_t cp, uint32_t *out) {
    if (cp >= PNN_SBASE && cp < PNN_SBASE + PNN_SCOUNT) {
        uint32_t si = cp - PNN_SBASE, ti = si % PNN_TCOUNT;
        out[0] = PNN_LBASE + si / (PNN_VCOUNT * PNN_TCOUNT);
        out[1] = PNN_VBASE + (si % (PNN_VCOUNT * PNN_TCOUNT)) / PNN_TCOUNT;
        if (!ti) return 2;
        out[2] = PNN_TBASE + ti;
        return 3;
    }
    int n = 0;
    const uint32_t *d = pnn_decompose(cp, &n);
    if (!d) { out[0] = cp; return 1; }
    for (int i = 0; i < n; i++) out[i] = d[i];
    return n;
}

static uint32_t nfc_comp(uint32_t a, uint32_t b) {
    if (a >= PNN_LBASE && a < PNN_LBASE + PNN_LCOUNT &&
        b >= PNN_VBASE && b < PNN_VBASE + PNN_VCOUNT)
        return PNN_SBASE + ((a - PNN_LBASE) * PNN_VCOUNT + (b - PNN_VBASE))
                           * PNN_TCOUNT;
    if (a >= PNN_SBASE && a < PNN_SBASE + PNN_SCOUNT &&
        (a - PNN_SBASE) % PNN_TCOUNT == 0 &&
        b > PNN_TBASE && b < PNN_TBASE + PNN_TCOUNT)
        return a + (b - PNN_TBASE);
    return pnn_compose_pair(a, b);
}

/* NFC of `s`, or NULL when `s` is already in it. The caller frees. */
static char *nfc_utf8(const char *s, size_t len) {
    /* Nothing below U+00C0 decomposes or combines, and every byte of a
     * codepoint below U+00C0 is under 0xC3. One pass over the bytes therefore
     * settles the ASCII and Latin-1 cases without decoding anything. */
    size_t i, ncp = 0;
    int maybe = 0;
    for (i = 0; i < len; i++) {
        if ((unsigned char)s[i] >= 0xC3) maybe = 1;
        if (((unsigned char)s[i] & 0xC0) != 0x80) ncp++;
    }
    if (!maybe) return NULL;

    uint32_t *d = malloc((ncp * PNN_MAX_DECOMP + 1) * sizeof(uint32_t));
    if (!d) return NULL;
    size_t n = 0;
    for (i = 0; i < len; ) {
        int l;
        uint32_t cp = u8cp(s + i, (int)(len - i), &l);
        i += (size_t)l;
        n += (size_t)nfc_decomp(cp, d + n);
    }

    /* canonical ordering: an insertion sort inside each run of marks, which is
     * stable and so leaves equal classes in their original order */
    for (size_t k = 1; k < n; k++) {
        uint8_t cc = pnn_ccc(d[k]);
        if (!cc) continue;
        size_t j = k;
        while (j > 0) {
            uint8_t pc = pnn_ccc(d[j - 1]);
            if (pc == 0 || pc <= cc) break;
            uint32_t tmp = d[j]; d[j] = d[j - 1]; d[j - 1] = tmp;
            j--;
        }
    }

    /* recomposition: fold each unblocked character into the last starter */
    size_t w = 0;
    size_t st = 0;
    int have_st = 0;
    uint8_t last_cc = 0;
    for (size_t k = 0; k < n; k++) {
        uint32_t ch = d[k];
        uint8_t cc = pnn_ccc(ch);
        if (have_st && (last_cc == 0 || last_cc < cc)) {
            uint32_t c = nfc_comp(d[st], ch);
            if (c) { d[st] = c; continue; }
        }
        if (cc == 0) { st = w; have_st = 1; last_cc = 0; }
        else last_cc = cc;
        d[w++] = ch;
    }

    char *out = malloc(w * 4 + 1);
    if (!out) { free(d); return NULL; }
    size_t o = 0;
    for (size_t k = 0; k < w; k++) {
        uint32_t cp = d[k];
        if (cp < 0x80) out[o++] = (char)cp;
        else if (cp < 0x800) {
            out[o++] = (char)(0xC0 | (cp >> 6));
            out[o++] = (char)(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out[o++] = (char)(0xE0 | (cp >> 12));
            out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            out[o++] = (char)(0x80 | (cp & 0x3F));
        } else {
            out[o++] = (char)(0xF0 | (cp >> 18));
            out[o++] = (char)(0x80 | ((cp >> 12) & 0x3F));
            out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            out[o++] = (char)(0x80 | (cp & 0x3F));
        }
    }
    out[o] = 0;
    free(d);
    if (o == len && !memcmp(out, s, len)) { free(out); return NULL; }
    return out;
}

/* --------------------------------------------------------- public API --- */

/* Returns the number of tokens the text needs, which may exceed max_out; only
 * the first max_out are written. `bos` is prepended when it is not negative:
 * the files' post_processors prepend one, but a chat template writes its own
 * bos and HuggingFace tokenizes a rendered template with
 * add_special_tokens=False, so the caller decides. */
int pn_tok_encode(pn_tokenizer *t, const char *text, int32_t bos,
                  int32_t *out, int max_out) {
    enc_state e;
    memset(&e, 0, sizeof e);
    e.t = t; e.out = out; e.max = max_out;

    if (bos >= 0) { if (e.n < e.max) e.out[e.n] = bos; e.n++; }

    /* The normalizer, where the flavour has one, runs over the whole input
     * before the added tokens are carved out of it - which is what
     * `tokenizers` does too, since none of the added tokens is a sequence NFC
     * would touch. */
    char *norm = NULL;
    if (t->pretok == PN_PRETOK_QWEN35 || t->pretok == PN_PRETOK_K2
                                       || t->pretok == PN_PRETOK_QWEN2) {
        norm = nfc_utf8(text, strlen(text));
        if (norm) text = norm;
    }

    int len = (int)strlen(text), i = 0, gap = 0;
    while (i < len) {
        /* literal added/special token? longest first within the bucket */
        int32_t bi = t->added_head[(unsigned char)text[i]];
        int hit_len = 0; uint32_t hit_id = 0;
        for (; bi >= 0; bi = t->added_next[bi]) {
            uint32_t id = t->added[bi], n;
            const uint8_t *b = tok_bytes(t, id, &n);
            if ((int)n <= len - i && !memcmp(text + i, b, n)) { hit_len = (int)n; hit_id = id; break; }
        }
        if (hit_len) {
            /* lstrip takes the whitespace back to the last token carved
             * out, rstrip the whitespace that follows (tokenizers'
             * char::is_whitespace, which is pnu_is_space) */
            int end = i;
            while ((t->flags[hit_id] & PN_TF_LSTRIP) && end > gap) {
                int b = end - 1, l;
                while (b > gap && ((unsigned char)text[b] & 0xC0) == 0x80) b--;
                if (!pnu_is_space(u8cp(text + b, end - b, &l))) break;
                end = b;
            }
            encode_text(&e, text + gap, end - gap);
            if (e.n < e.max) e.out[e.n] = (int32_t)hit_id;
            e.n++;
            i += hit_len;
            while ((t->flags[hit_id] & PN_TF_RSTRIP) && i < len) {
                int l;
                if (!pnu_is_space(u8cp(text + i, len - i, &l))) break;
                i += l;
            }
            gap = i;
        } else i += u8len((unsigned char)text[i]);
    }
    encode_text(&e, text + gap, len - gap);

    free(e.syms); free(e.heap); free(e.pre); free(norm);
    return e.n;
}

/* The pool holds each token's bytes back to back with no terminator, so this
 * hands back a terminated copy that is valid until the next call. Anything
 * that streams output wants pn_tok_decode_piece and its own buffer. */
const char *pn_tok_piece(pn_tokenizer *t, int32_t id) {
    t->piece[0] = 0;
    pn_tok_decode_piece(t, id, t->piece, (int)sizeof t->piece);
    return t->piece;
}

int pn_tok_decode_piece(pn_tokenizer *t, int32_t id, char *buf, int n) {
    if (n <= 0) return 0;
    buf[0] = 0;
    if (id < 0 || (uint32_t)id >= t->h->n_vocab) return 0;
    uint32_t len; const uint8_t *b = tok_bytes(t, (uint32_t)id, &len);
    if ((int)len >= n) len = (uint32_t)(n - 1);
    memcpy(buf, b, len);
    buf[len] = 0;
    return (int)len;
}

int pn_tok_is_special(pn_tokenizer *t, int32_t id) {
    if (id < 0 || (uint32_t)id >= t->h->n_vocab) return 0;
    return (t->flags[id] & PN_TF_SPECIAL) != 0;
}

/* Control tokens are the <|...|> scaffolding. Some checkpoints also mark
 * <think> and </think> as "special", but those are content — the model writes
 * them into its answer and a template that disables thinking emits an empty
 * pair — so they must survive to stdout. Suppressing on the flag alone would
 * silently eat the model's reasoning. */
int pn_tok_is_control(pn_tokenizer *t, int32_t id) {
    if (!pn_tok_is_special(t, id)) return 0;
    uint32_t n; const uint8_t *b = tok_bytes(t, (uint32_t)id, &n);
    return n >= 2 && b[0] == '<' && b[1] == '|';
}

/* Every token the encoder carves out of text by its spelling before BPE runs:
 * the special ones, and the ones a checkpoint calls ordinary but still
 * matches whole (<think>, <tool_call> on Qwen3.5 and SmolLM3). Text that
 * merely spells one of them can always be written in ordinary tokens. */
int pn_tok_is_added(pn_tokenizer *t, int32_t id) {
    if (id < 0 || (uint32_t)id >= t->h->n_vocab) return 0;
    return (t->flags[id] & (PN_TF_ADDED | PN_TF_SPECIAL)) != 0;
}

int32_t pn_tok_special(pn_tokenizer *t, const char *name) {
    size_t ln = strlen(name);
    for (uint32_t i = 0; i < t->h->n_added; i++) {
        uint32_t id = t->added[i], n;
        const uint8_t *b = tok_bytes(t, id, &n);
        if (n == ln && !memcmp(b, name, n)) return (int32_t)id;
    }
    return -1;
}

/* The added tokens whose first byte is s[0], longest first, as the encoder
 * walks them; the first special one spelled at s, unless it is a single
 * character or holds the zero-width space that breaks one. A token is the
 * file's bytes, which may hold a NUL: s is compared only when it is at least
 * as long (memchr stops at the first NUL it finds). */
int pn_tok_special_at(pn_tokenizer *t, const char *s) {
    for (int32_t bi = t->added_head[(unsigned char)*s]; *s && bi >= 0; bi = t->added_next[bi]) {
        uint32_t id = t->added[bi], n;
        if (!(t->flags[id] & PN_TF_SPECIAL)) continue;
        const uint8_t *b = tok_bytes(t, id, &n);
        if ((int)n <= u8len(b[0]) || memchr(s, 0, n) || memcmp(s, b, n)) continue;
        int zwsp = 0;
        for (uint32_t k = 0; k + 2 < n; k++) zwsp |= b[k] == 0xe2 && b[k + 1] == 0x80 && b[k + 2] == 0x8b;
        if (!zwsp) return (int)n;
    }
    return 0;
}
