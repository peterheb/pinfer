/* vendor/udecode: udecode, a PNG and JPEG decoder, vendored into pinfer
 * unchanged below this comment.
 *
 *   Source:   ~/udecode @ 90011a6 (2026-10-16). TODO: name the public
 *             repository here once it is published.
 *   Licence:  Apache-2.0 OR MIT, at the user's choice; the JPEG IDCT,
 *             upsampling and colour conversion are adapted from the IJG's
 *             code and are under its terms as well (LICENSE and README.ijg
 *             here, carried with the source as upstream asks).
 *   Tested upstream: at bfb94b4, about 1.86 billion libFuzzer runs at
 *             16 and 50 Mpixel caps, CRC and Adler checks compiled in, no
 *             findings, and its suite under ASan + UBSan, MSan and Valgrind;
 *             at 88a69f3 (the fixed Huffman tables built once a stream, and
 *             PNG's IDAT copy inside the pixel cap's budget) the 841-file
 *             differential suite bit-exact, ASan + UBSan with every prefix
 *             truncation of four files and every allocation failed in turn,
 *             and about 34 million fuzz runs more; at e1b121d (inflate reads
 *             its tables from locals again) the same suite and about 26
 *             million more; at 6e7f2e3 (inflate kept out of line, which is
 *             what undid 88a69f3's PNG slowdown on the Pis) the same suite
 *             and about 14 million more; at 5050167 (png_decode's budget
 *             arithmetic moved into a helper, for be05200's slowdown on the
 *             Pi 3) the same suite, its make test, and about 14 million
 *             more; at 025b541 (the budget clamped to SIZE_MAX where
 *             size_t is 32 bits, SPDX lines and the licence files) its
 *             make test, make portable, and its differential suite, 737
 *             files exact and 5 arithmetic-coded JPEGs refused; at 57116fe
 *             (a PNG's eXIf orientation reported; corrupt input refused
 *             only where no pixels can come of it: what libjpeg-turbo
 *             warns on and decodes is decoded as it does, checksums are
 *             not checked, and inflate stops at the last row) its make
 *             test with 42 Pillow-parity JPEGs and 21 quirk files, make
 *             portable, the differential suite unchanged, and about 14.8
 *             million fuzz runs; at 5105b78 (inflate through a 64-bit bit
 *             buffer and 9-bit lookup tables, PNG's row filter and RGBA
 *             expansion out of line, one loop a colour type) make test,
 *             make portable, the differential suite unchanged, and a
 *             5-minute 4-job fuzz round; at 90011a6 (PNG's Paeth filter a
 *             pixel at a time with a vector lane per byte for the 4- and
 *             8-byte strides, and a branchless scalar select) make test,
 *             make portable, a build with -DUDECODE_NO_VECTOR, the
 *             differential suite unchanged, and a 5-minute 4-job fuzz
 *             round of about 18 million runs. Output bit for bit Pillow
 *             12.3 / libjpeg-turbo 3.1.4.1 for JPEG and libpng for PNG.
 *             Here, tests/imagecheck.py holds what pinfer makes of its
 *             output to Pillow and to transformers' processor.
 *   Built:    as its own object, hardened, outside LTO (Makefile, "udecode").
 *
 * To update, copy udecode.c and udecode.h from upstream over these and put
 * this comment back on both, with the new commit and what it was tested
 * with. Anything pinfer needs changed goes upstream, not here. */
/* SPDX-License-Identifier: (Apache-2.0 OR MIT) AND IJG */

#include "udecode.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* Sample and row offsets within a row are 32-bit (a 16-bit RGBA PNG row of
 * 65535 pixels is 4 Mbit), and a JPEG cannot be wider anyway. */
#if UDECODE_MAX_DIMENSION > 65535
#error "UDECODE_MAX_DIMENSION must be at most 65535"
#endif

/* Keep the inflate core out of line. It is static and called once, so the
 * compiler folds it into png_decode; the merged function's register allocation
 * is measurably worse on some targets (ARM gcc -O3), slowing ordinary PNG
 * decoding by 10-20%. Out of line, png_decode and the inflate loop each get
 * their own allocation. A no-op where the attribute is unsupported. */
#if defined(__GNUC__)
#define UDECODE_NOINLINE __attribute__((noinline))
#else
#define UDECODE_NOINLINE
#endif

/* ==========================================================================
 * Common Helpers
 * ========================================================================== */

static uint16_t read_u16be(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static uint16_t read_u16le(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[1] << 8) | (uint16_t)p[0]);
}

static uint32_t read_u32be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

static uint8_t clamp_u8(int32_t x) {
    return (uint8_t)(x < 0 ? 0 : (x > 255 ? 255 : x));
}

/* The EXIF orientation (TIFF tag 0x0112 in IFD0) of a TIFF-headed EXIF
 * block, as a JPEG APP1 carries after "Exif\0\0" and a PNG eXIf chunk
 * carries bare: 1 when it holds no usable orientation. Every offset is
 * checked against the block, which is all the file gives it. */
static uint16_t exif_u16(const uint8_t *p, int le) {
    return le ? read_u16le(p) : read_u16be(p);
}

static uint8_t exif_orientation(const uint8_t *t, size_t tn) {
    size_t ifd, cnt, k;
    int le;
    if (tn < 8) return 1;
    if (t[0] == 'I' && t[1] == 'I') le = 1;
    else if (t[0] == 'M' && t[1] == 'M') le = 0;
    else return 1;
    if (exif_u16(t + 2, le) != 42) return 1;
    ifd = le ? ((size_t)read_u16le(t + 6) << 16 | read_u16le(t + 4)) : (size_t)read_u32be(t + 4);
    if (ifd < 8 || ifd > tn - 2) return 1;
    cnt = exif_u16(t + ifd, le);
    for (k = 0; k < cnt && ifd + 2 + 12 * (k + 1) <= tn; k++) {
        const uint8_t *e = t + ifd + 2 + 12 * k;
        if (exif_u16(e, le) == 0x0112) {
            uint16_t v = exif_u16(e + 8, le);
            return (exif_u16(e + 2, le) == 3 && v >= 1 && v <= 8) ? (uint8_t)v : 1;
        }
    }
    return 1;
}

/* Every buffer is a small multiple of w * h (the PNG scanlines at most 8
 * bytes a pixel, the JPEG planes at most 12), so the SIZE_MAX / 16 bound
 * keeps all of their sizes representable, 32-bit hosts included. */
static udecode_status_t validate_dimensions(uint32_t w, uint32_t h, uint32_t max_pixels) {
    if (w == 0 || h == 0) return UDECODE_ERR_CORRUPT;
    if (w > UDECODE_MAX_DIMENSION || h > UDECODE_MAX_DIMENSION) return UDECODE_ERR_LIMITS;
    if ((uint64_t)w * (uint64_t)h > (uint64_t)max_pixels) return UDECODE_ERR_LIMITS;
    if ((uint64_t)w * (uint64_t)h > (uint64_t)(SIZE_MAX / 16u)) return UDECODE_ERR_LIMITS;
    return UDECODE_OK;
}

const char *udecode_status_str(udecode_status_t status) {
    switch (status) {
        case UDECODE_OK:              return "OK";
        case UDECODE_ERR_INVALID_ARG: return "Invalid argument";
        case UDECODE_ERR_FORMAT:      return "Unrecognized image format";
        case UDECODE_ERR_UNSUPPORTED: return "Unsupported image feature";
        case UDECODE_ERR_CORRUPT:     return "Corrupt or truncated image data";
        case UDECODE_ERR_LIMITS:      return "Image dimensions exceed safety limits";
        case UDECODE_ERR_NOMEM:       return "Out of memory";
        default:                      return "Unknown error";
    }
}

void udecode_free(udecode_image_t *img) {
    if (img) {
        free(img->rgba);
        memset(img, 0, sizeof(*img));
    }
}

udecode_format_t udecode_detect(const uint8_t *data, size_t size) {
    static const uint8_t png_sig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    if (!data || size < 2) return UDECODE_FMT_UNKNOWN;
    if (size >= 8 && memcmp(data, png_sig, 8) == 0) return UDECODE_FMT_PNG;
    if (data[0] == 0xFF && data[1] == 0xD8) return UDECODE_FMT_JPEG;
    return UDECODE_FMT_UNKNOWN;
}

/* ==========================================================================
 * Part 1: PNG + Zlib/Deflate Decoder
 * ========================================================================== */

#define DEFLATE_MAX_BITS 15
#define DEFLATE_MAX_SYMS 288
#define DEFLATE_TBITS    9      /* codes up to this long decode by one table lookup */

/* A canonical Huffman code, decoded two ways: a lookup table indexed by the
 * next `tbits` stream bits gives (length << 9 | symbol) for every code of
 * up to tbits bits in one step, and the count/symbol form (RFC 1951 3.2.2's
 * construction, as in zlib's puff) is walked a bit at a time for the longer
 * codes and the empty entries. tbits is the shorter of DEFLATE_TBITS and
 * the longest code, so a block with a two-symbol alphabet costs a four-entry
 * table, not 512: the table is built per dynamic block. */
typedef struct {
    uint16_t count[DEFLATE_MAX_BITS + 1];
    uint16_t symbol[DEFLATE_MAX_SYMS];
    uint16_t table[1u << DEFLATE_TBITS];
    uint32_t tmask;              /* (1 << tbits) - 1 */
} deflate_huff_t;

static UDECODE_NOINLINE int deflate_build_huff(deflate_huff_t *h, const uint8_t *lengths, int num_syms) {
    uint16_t offs[DEFLATE_MAX_BITS + 1];
    int i, len, tbits = 0, idx = 0;
    int32_t left = 1;
    uint32_t rev = 0;        /* the current code, first bit lowest */

    memset(h->count, 0, sizeof(h->count));
    for (i = 0; i < num_syms; i++) {
        if (lengths[i] > DEFLATE_MAX_BITS) return -1;
        h->count[lengths[i]]++;
    }
    h->count[0] = 0;
    for (len = 1; len <= DEFLATE_MAX_BITS; len++) {
        left = (left << 1) - (int32_t)h->count[len];
        if (left < 0) return -1;
        tbits = h->count[len] ? len : tbits;    /* the longest code */
    }
    offs[1] = 0;
    for (len = 1; len < DEFLATE_MAX_BITS; len++) {
        offs[len + 1] = (uint16_t)(offs[len] + h->count[len]);
    }
    for (i = 0; i < num_syms; i++) {
        if (lengths[i] != 0) {
            h->symbol[offs[lengths[i]]++] = (uint16_t)i;
        }
    }

    /* The table, from the symbols in code order (by length, then value),
     * which is the order the canonical codes count up in. The stream
     * presents a code's first bit lowest, so the table is indexed by the
     * code reversed and by every longer index that starts with it; the
     * reversed code is stepped the way zlib's inflate_table steps it. A
     * block using few symbols costs as few steps, whatever its alphabet. */
    if (tbits > DEFLATE_TBITS) tbits = DEFLATE_TBITS;
    h->tmask = (1u << tbits) - 1u;
    if (tbits <= 4) {
        /* a few entries, cleared in place: a library call for 4 bytes is a
         * noticeable share of a near-empty block, and streams of those exist */
        for (i = 0; i < 16; i++) h->table[i] = 0;
    } else {
        memset(h->table, 0, sizeof(uint16_t) << tbits);
    }
    for (len = 1; len <= tbits; len++) {
        int n = h->count[len];
        while (n-- > 0) {
            uint32_t k, incr, e = (uint32_t)len << 9 | h->symbol[idx++];
            for (k = rev; k <= h->tmask; k += 1u << len) h->table[k] = (uint16_t)e;
            incr = 1u << (len - 1);
            while (rev & incr) incr >>= 1;
            rev = incr ? (rev & (incr - 1u)) + incr : 0u;
        }
        /* on to the next length, the canonical code doubles: a zero bit
         * appended, which reversed is the zero already above rev's bits */
    }
    return 0;
}

/* The bit-at-a-time decode of a code the table does not resolve, from the
 * decoder's bit buffer: -1 for no such code, or for too few bits. */
static int deflate_walk(const deflate_huff_t *h, uint64_t *bitbuf, int *bitcnt) {
    int32_t code = 0, first = 0, index = 0;
    int len;
    for (len = 1; len <= DEFLATE_MAX_BITS; len++) {
        int32_t c;
        if (*bitcnt < 1) return -1;
        code |= (int32_t)(*bitbuf & 1u);
        *bitbuf >>= 1;
        (*bitcnt)--;
        c = (int32_t)h->count[len];
        if (code - c < first) return (int)h->symbol[index + (code - first)];
        index += c;
        first = (first + c) << 1;
        code <<= 1;
    }
    return -1;
}

/* The next eight input bytes as a little-endian word: one unaligned load
 * where the host is little-endian, assembled by bytes otherwise. */
static uint64_t read_u64le_bytes(const uint8_t *p) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    uint64_t w;
    memcpy(&w, p, 8);
    return w;
#else
    return ((uint64_t)p[0]) | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) | ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
#endif
}

/* The bit reader's state as it is handed to the block-header parser; the
 * decode loop itself keeps these in locals. */
typedef struct {
    const uint8_t *src;
    size_t         size;
    size_t         pos;
    uint64_t       bitbuf;      /* the next bits of the stream, first bit lowest */
    int            bitcnt;
} deflate_stream_t;

/* Top up the bit buffer to at least 57 bits while input remains: eight
 * bytes at a time (an unaligned little-endian load the compiler folds)
 * until the last seven, then one by one. The bits past bitcnt are zero. */
#define DEFLATE_REFILL()                                                      \
    do {                                                                      \
        if (bitcnt <= 56) {                                                   \
            if (pos + 8 <= src_size) {                                        \
                uint64_t w;                                                   \
                int nb = (63 - bitcnt) >> 3;                                  \
                w = read_u64le_bytes(src + pos);                              \
                bitbuf |= w << bitcnt;                                        \
                pos += (size_t)nb;                                            \
                bitcnt += nb * 8;                                             \
            } else {                                                          \
                while (bitcnt <= 56 && pos < src_size) {                      \
                    bitbuf |= (uint64_t)src[pos++] << bitcnt;                 \
                    bitcnt += 8;                                              \
                }                                                             \
            }                                                                 \
        }                                                                     \
    } while (0)

/* n bits (n <= 32) from the buffer into v, or fail when it holds fewer */
#define DEFLATE_BITS(v, n)                                                    \
    do {                                                                      \
        if (bitcnt < (int)(n)) return UDECODE_ERR_CORRUPT;                    \
        (v) = (uint32_t)bitbuf & ((1u << (n)) - 1u);                          \
        bitbuf >>= (n);                                                       \
        bitcnt -= (int)(n);                                                   \
    } while (0)

/* a symbol of code h into sym, by table or walk; the walk fails on a code
 * the alphabet lacks and on running out of bits alike */
#define DEFLATE_SYMBOL(sym, h)                                                \
    do {                                                                      \
        uint32_t e_ = (h)->table[(uint32_t)bitbuf & (h)->tmask];              \
        int l_ = (int)(e_ >> 9);                                              \
        if (l_ != 0) {                                                        \
            if (bitcnt < l_) return UDECODE_ERR_CORRUPT;                      \
            bitbuf >>= l_;                                                    \
            bitcnt -= l_;                                                     \
            (sym) = (int)(e_ & 511u);                                         \
        } else {                                                              \
            (sym) = deflate_walk((h), &bitbuf, &bitcnt);                      \
            if ((sym) < 0) return UDECODE_ERR_CORRUPT;                        \
        }                                                                     \
    } while (0)

/* A dynamic block's header (RFC 1951 3.2.7): the code-length code, then
 * the literal/length and distance code lengths it encodes, into lit and
 * dist. Out of line so that the decode loop's function stays the size of
 * its loop; the stream state crosses once per block. */
static UDECODE_NOINLINE udecode_status_t deflate_dynamic_header(deflate_stream_t *st,
                                                                deflate_huff_t *lit,
                                                                deflate_huff_t *dist) {
    static const uint8_t cl_order[19] = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };
    const uint8_t *src = st->src;
    size_t src_size = st->size, pos = st->pos;
    uint64_t bitbuf = st->bitbuf;
    int bitcnt = st->bitcnt;
    uint32_t hlit, hdist, hclen;
    uint8_t lengths[288 + 32];
    uint8_t cl_lengths[19];
    deflate_huff_t cl_huff;
    int total, i;

    DEFLATE_REFILL();
    DEFLATE_BITS(hlit, 5);
    DEFLATE_BITS(hdist, 5);
    DEFLATE_BITS(hclen, 4);
    hlit  += 257;
    hdist += 1;
    hclen += 4;
    if (hlit > 286 || hdist > 30) return UDECODE_ERR_CORRUPT;

    memset(cl_lengths, 0, sizeof(cl_lengths));
    for (i = 0; i < (int)hclen; i++) {
        uint32_t v = 0;
        DEFLATE_REFILL();
        DEFLATE_BITS(v, 3);
        cl_lengths[cl_order[i]] = (uint8_t)v;
    }
    if (deflate_build_huff(&cl_huff, cl_lengths, 19) != 0) return UDECODE_ERR_CORRUPT;

    total = (int)(hlit + hdist);
    i = 0;
    while (i < total) {
        int sym;
        DEFLATE_REFILL();
        DEFLATE_SYMBOL(sym, &cl_huff);
        if (sym < 16) {
            lengths[i++] = (uint8_t)sym;
        } else {
            uint32_t rep = 0;
            uint8_t val = 0;
            if (sym == 16) {
                if (i == 0) return UDECODE_ERR_CORRUPT;
                DEFLATE_BITS(rep, 2);
                rep += 3;
                val = lengths[i - 1];
            } else if (sym == 17) {
                DEFLATE_BITS(rep, 3);
                rep += 3;
            } else {
                DEFLATE_BITS(rep, 7);
                rep += 11;
            }
            if (i + (int)rep > total) return UDECODE_ERR_CORRUPT;
            while (rep--) lengths[i++] = val;
        }
    }
    if (lengths[256] == 0) return UDECODE_ERR_CORRUPT;
    if (deflate_build_huff(lit, lengths, (int)hlit) != 0 ||
        deflate_build_huff(dist, lengths + hlit, (int)hdist) != 0) {
        return UDECODE_ERR_CORRUPT;
    }
    st->pos = pos;
    st->bitbuf = bitbuf;
    st->bitcnt = bitcnt;
    return UDECODE_OK;
}

static UDECODE_NOINLINE udecode_status_t zlib_decompress(const uint8_t *src, size_t src_size,
                                        uint8_t *out, size_t out_size) {
    static const uint16_t lbase[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,
        35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static const uint8_t lextra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,
        3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static const uint16_t dbase[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
        257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static const uint8_t dextra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,
        7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };

    size_t pos = 2, out_pos = 0;
    uint64_t bitbuf = 0;         /* the next bits of the stream, first bit lowest */
    int bitcnt = 0;
    uint32_t bfinal = 0;
    deflate_huff_t fixed_lit, fixed_dist;   /* RFC 1951 3.2.6 fixed codes, built once */
    deflate_huff_t dyn_lit, dyn_dist;       /* the current dynamic block's */
    const deflate_huff_t *lit, *dist;       /* the codes the decode loop reads */
    int fixed_built = 0;

    /* Of the zlib header only the method matters: a window size past 32K
     * (CINFO > 7) means nothing to an inflater holding the whole output, and
     * FCHECK, like the Adler-32 trailer, is advisory here -- a stream that
     * inflates is taken as it is, checksums aside (Pillow and libpng refuse
     * one with a bad checksum; the pixels are those of the stream). */
    if (src_size < 2) return UDECODE_ERR_CORRUPT;
    if ((src[0] & 0x0Fu) != 8u) return UDECODE_ERR_CORRUPT;
    if ((src[1] & 0x20u) != 0u) return UDECODE_ERR_UNSUPPORTED; /* FDICT */

    do {
        uint32_t btype = 0;
        DEFLATE_REFILL();
        DEFLATE_BITS(bfinal, 1);
        DEFLATE_BITS(btype, 2);
        if (btype == 0) {
            uint16_t len;
            /* back to the byte boundary: the buffer holds whole bytes past
             * the partial one, which go back to the input */
            bitbuf >>= bitcnt & 7;
            bitcnt -= bitcnt & 7;
            pos -= (size_t)(bitcnt >> 3);
            bitbuf = 0;
            bitcnt = 0;
            if (pos + 4 > src_size) return UDECODE_ERR_CORRUPT;
            len = read_u16le(src + pos);   /* NLEN, its complement, is advisory */
            pos += 4;
            if (pos + len > src_size) return UDECODE_ERR_CORRUPT;
            if (len > out_size - out_pos) len = (uint16_t)(out_size - out_pos);
            memcpy(out + out_pos, src + pos, len);
            pos += len;
            out_pos += len;
            if (out_pos == out_size) break;
        } else if (btype == 1 || btype == 2) {
            uint8_t lengths[288 + 32];
            int i;

            if (btype == 1) {
                /* The fixed codes are the same constants for every fixed block,
                 * so build them at most once per stream: a flood of tiny fixed
                 * blocks must not cost O(blocks) table builds. */
                if (!fixed_built) {
                    for (i = 0;   i < 144; i++) lengths[i] = 8;
                    for (i = 144; i < 256; i++) lengths[i] = 9;
                    for (i = 256; i < 280; i++) lengths[i] = 7;
                    for (i = 280; i < 288; i++) lengths[i] = 8;
                    for (i = 0;   i < 32;  i++) lengths[288 + i] = 5;
                    if (deflate_build_huff(&fixed_lit, lengths, 288) != 0 ||
                        deflate_build_huff(&fixed_dist, lengths + 288, 32) != 0) {
                        return UDECODE_ERR_CORRUPT;
                    }
                    fixed_built = 1;
                }
                lit  = &fixed_lit;
                dist = &fixed_dist;
            } else {
                deflate_stream_t st;
                udecode_status_t hs;
                st.src = src; st.size = src_size; st.pos = pos;
                st.bitbuf = bitbuf; st.bitcnt = bitcnt;
                hs = deflate_dynamic_header(&st, &dyn_lit, &dyn_dist);
                if (hs != UDECODE_OK) return hs;
                pos = st.pos; bitbuf = st.bitbuf; bitcnt = st.bitcnt;
                lit  = &dyn_lit;
                dist = &dyn_dist;
            }

            /* One refill a symbol covers the longest literal/length code, its
             * extra bits, the distance code and its extra bits (15 + 5 + 15
             * + 13 bits) while input remains; past the end, every take is
             * checked against what is left. */
            for (;;) {
                int sym;
                DEFLATE_REFILL();
                DEFLATE_SYMBOL(sym, lit);
                if (sym < 256) {
                    out[out_pos++] = (uint8_t)sym;
                    if (out_pos == out_size) break;
                } else if (sym == 256) {
                    break;
                } else {
                    uint32_t eb = 0, len, d;
                    int dsym;
                    uint8_t *dst;
                    sym -= 257;
                    if (sym >= 29) return UDECODE_ERR_CORRUPT;
                    DEFLATE_BITS(eb, lextra[sym]);
                    len = (uint32_t)lbase[sym] + eb;

                    DEFLATE_SYMBOL(dsym, dist);
                    if (dsym >= 30) return UDECODE_ERR_CORRUPT;
                    DEFLATE_BITS(eb, dextra[dsym]);
                    d = (uint32_t)dbase[dsym] + eb;

                    if (d > out_pos) return UDECODE_ERR_CORRUPT;
                    if (len > out_size - out_pos) len = (uint32_t)(out_size - out_pos);
                    dst = out + out_pos;
                    out_pos += len;
                    if (d >= len) {
                        memcpy(dst, dst - d, len);        /* no overlap */
                    } else if (d == 1) {
                        memset(dst, dst[-1], len);
                    } else {
                        const uint8_t *from = dst - d;
                        while (len--) *dst++ = *from++;   /* the run repeats */
                    }
                    if (out_pos == out_size) break;
                }
            }
        } else {
            return UDECODE_ERR_CORRUPT;
        }
        /* Inflation stops at the last scanline byte: a stream carrying more
         * is cut there, as Pillow's decoder stops and libpng only warns
         * ("Extra compressed data"). A stream carrying less is refused. */
    } while (!bfinal && out_pos < out_size);

    if (out_pos != out_size) return UDECODE_ERR_CORRUPT;
    return UDECODE_OK;
}

/* The Paeth filter a pixel at a time with a vector lane per byte (the
 * gcc/clang vector extension, so NEON or SSE2 without any intrinsics): the
 * predictor chain is serial from one pixel to the next but the bytes of a
 * pixel are independent, and that chain is what dominates a 16-bit RGBA
 * decode. Used for the 4- and 8-byte strides, whose rows are whole pixels;
 * the scalar loop below serves the others and every other compiler. */
#if defined(__GNUC__) && (__GNUC__ >= 9 || defined(__clang__)) && !defined(UDECODE_NO_VECTOR)
#define PNG_PAETH_VEC(BPP, VS, VU)                                            \
    do {                                                                      \
        VU xu;                                                                \
        VS a, c, b, x, pa, pb, pc, pr, m;                                     \
        memcpy(&xu, cur, BPP); a = __builtin_convertvector(xu, VS);           \
        memcpy(&xu, prev, BPP); c = __builtin_convertvector(xu, VS);          \
        for (i = BPP; i + BPP <= n; i += BPP) {                               \
            memcpy(&xu, prev + i, BPP); b = __builtin_convertvector(xu, VS);  \
            memcpy(&xu, cur + i, BPP); x = __builtin_convertvector(xu, VS);   \
            pa = b - c; pb = a - c; pc = pa + pb;                             \
            m = pa >> 15; pa = (pa ^ m) - m;                                  \
            m = pb >> 15; pb = (pb ^ m) - m;                                  \
            m = pc >> 15; pc = (pc ^ m) - m;                                  \
            m = pb < pa; pr = (m & b) | (~m & a); pa = (m & pb) | (~m & pa);  \
            m = pc < pa; pr = (m & c) | (~m & pr);                            \
            x = x + pr; xu = __builtin_convertvector(x, VU);                  \
            memcpy(cur + i, &xu, BPP);                                        \
            a = __builtin_convertvector(xu, VS); c = b;                       \
        }                                                                     \
    } while (0)
typedef int16_t png_v4s __attribute__((vector_size(8)));
typedef uint8_t png_v4u __attribute__((vector_size(4)));
typedef int16_t png_v8s __attribute__((vector_size(16)));
typedef uint8_t png_v8u __attribute__((vector_size(8)));
#endif

/* Undo one scanline's filter in place (PNG 9.2): `cur` is the row's
 * `n` bytes, `prev` the previous row of the pass, NULL for its first,
 * `bpp` the filter stride. The first bpp bytes, which have no left
 * neighbour, are peeled off each loop so the loops carry no conditionals;
 * a missing previous row is the all-zero one of the spec, which turns Up
 * into nothing and Paeth into Sub. Kept out of line: this and
 * png_expand_row are the per-byte and per-pixel work, and png_decode
 * itself only walks the chunks and passes. */
static UDECODE_NOINLINE int png_unfilter_row(uint8_t ftype, uint8_t *cur, const uint8_t *prev,
                                             size_t n, size_t bpp) {
    size_t i;
    if (n < bpp) bpp = n;
    switch (ftype) {
        case 0:
            break;
        case 1:
            for (i = bpp; i < n; i++) cur[i] = (uint8_t)(cur[i] + cur[i - bpp]);
            break;
        case 2:
            if (prev) for (i = 0; i < n; i++) cur[i] = (uint8_t)(cur[i] + prev[i]);
            break;
        case 3:
            if (prev) {
                for (i = 0; i < bpp; i++) cur[i] = (uint8_t)(cur[i] + (prev[i] >> 1));
                for (i = bpp; i < n; i++) cur[i] = (uint8_t)(cur[i] + ((cur[i - bpp] + prev[i]) >> 1));
            } else {
                for (i = bpp; i < n; i++) cur[i] = (uint8_t)(cur[i] + (cur[i - bpp] >> 1));
            }
            break;
        case 4:
            if (prev) {
                for (i = 0; i < bpp; i++) cur[i] = (uint8_t)(cur[i] + prev[i]);
#ifdef PNG_PAETH_VEC
                if (bpp == 4) { PNG_PAETH_VEC(4, png_v4s, png_v4u); break; }
                if (bpp == 8) { PNG_PAETH_VEC(8, png_v8s, png_v8u); break; }
#endif
                for (i = bpp; i < n; i++) {
                    int av = cur[i - bpp], bv = prev[i], cv = prev[i - bpp];
                    int pa = bv - cv, pb = av - cv, pc = pa + pb, pr = av;
                    if (pa < 0) pa = -pa;
                    if (pb < 0) pb = -pb;
                    if (pc < 0) pc = -pc;
                    if (pb < pa) { pa = pb; pr = bv; }
                    if (pc < pa) pr = cv;
                    cur[i] = (uint8_t)(cur[i] + pr);
                }
            } else {
                for (i = bpp; i < n; i++) cur[i] = (uint8_t)(cur[i] + cur[i - bpp]);
            }
            break;
        default:
            return -1;
    }
    return 0;
}

/* What png_expand_row needs of the image: the palette and transparency,
 * and the scaled sample table for depths below 8. */
typedef struct {
    uint8_t  color_type;
    uint8_t  bit_depth;
    uint8_t  has_trns;
    uint8_t  scale[16];         /* sample -> 8-bit, for bit depths 1, 2, 4 */
    uint16_t trns_c[3];         /* the transparent colour, bit_depth bits */
    const uint8_t *pal;         /* 256 * 3, zero past the palette */
    const uint8_t *trns_pal;    /* 256, 255 past the tRNS */
} png_row_fmt_t;

/* One unfiltered scanline of `pw` pixels to RGBA at dst, dst_step bytes
 * apart (4 for a plain row, 4 * the column step of an Adam7 pass). A
 * 16-bit sample is its high byte, a sub-byte one scaled to 0..255, and a
 * pixel equal to a tRNS colour has alpha 0, as libpng's transforms give.
 * The 8- and 16-bit types each get a loop of their own: the generic
 * sample extraction below is for the sub-byte depths. */
static UDECODE_NOINLINE void png_expand_row(uint8_t *dst, size_t dst_step, const uint8_t *row,
                                            uint32_t pw, const png_row_fmt_t *f) {
    uint32_t x;
    uint8_t ct = f->color_type, bd = f->bit_depth;
    /* a 16-bit row's samples are two bytes apart and the high byte is used;
     * one loop per colour type serves both depths through that stride */
    size_t ss = (bd == 16) ? 2u : 1u;

    if (ct == 2 && bd >= 8) {
        uint16_t t0 = f->trns_c[0], t1 = f->trns_c[1], t2 = f->trns_c[2];
        for (x = 0; x < pw; x++, dst += dst_step, row += 3 * ss) {
            uint8_t a = 255;
            if (f->has_trns) {
                uint16_t r = (bd == 8) ? row[0] : read_u16be(row);
                uint16_t g = (bd == 8) ? row[1] : read_u16be(row + 2);
                uint16_t b = (bd == 8) ? row[2] : read_u16be(row + 4);
                if (r == t0 && g == t1 && b == t2) a = 0;
            }
            dst[0] = row[0]; dst[1] = row[ss]; dst[2] = row[2 * ss]; dst[3] = a;
        }
    } else if (ct == 6 && bd >= 8) {
        if (bd == 8 && dst_step == 4) {
            memcpy(dst, row, (size_t)pw * 4u);
        } else {
            for (x = 0; x < pw; x++, dst += dst_step, row += 4 * ss) {
                dst[0] = row[0]; dst[1] = row[ss]; dst[2] = row[2 * ss]; dst[3] = row[3 * ss];
            }
        }
    } else if (ct == 0 && bd >= 8) {
        for (x = 0; x < pw; x++, dst += dst_step, row += ss) {
            uint8_t a = 255;
            if (f->has_trns) {
                uint16_t v = (bd == 8) ? row[0] : read_u16be(row);
                if (v == f->trns_c[0]) a = 0;
            }
            dst[0] = dst[1] = dst[2] = row[0];
            dst[3] = a;
        }
    } else if (ct == 4) {
        for (x = 0; x < pw; x++, dst += dst_step, row += 2 * ss) {
            dst[0] = dst[1] = dst[2] = row[0];
            dst[3] = row[ss];
        }
    } else if (ct == 3 && bd == 8) {
        for (x = 0; x < pw; x++, dst += dst_step) {
            uint32_t i = row[x];
            dst[0] = f->pal[i * 3u]; dst[1] = f->pal[i * 3u + 1]; dst[2] = f->pal[i * 3u + 2];
            dst[3] = f->trns_pal[i];
        }
    } else {
        /* bit depths 1, 2 and 4: grey or indexed, one sample a pixel */
        uint32_t mask = (1u << bd) - 1u;
        for (x = 0; x < pw; x++, dst += dst_step) {
            uint32_t bit = x * bd;
            uint32_t v = (row[bit >> 3] >> (8u - bd - (bit & 7u))) & mask;
            if (ct == 3) {
                dst[0] = f->pal[v * 3u]; dst[1] = f->pal[v * 3u + 1]; dst[2] = f->pal[v * 3u + 2];
                dst[3] = f->trns_pal[v];
            } else {
                dst[0] = dst[1] = dst[2] = f->scale[v];
                dst[3] = (f->has_trns && v == f->trns_c[0]) ? 0u : 255u;
            }
        }
    }
}

/* Adam7 interlacing: starting column/row and column/row step of each of the
 * seven passes (pass 0 alone is a non-interlaced image). */
static const uint8_t adam7_x0[7] = {0, 4, 0, 2, 0, 1, 0};
static const uint8_t adam7_dx[7] = {8, 8, 4, 4, 2, 2, 1};
static const uint8_t adam7_y0[7] = {0, 0, 4, 0, 2, 0, 1};
static const uint8_t adam7_dy[7] = {8, 8, 8, 4, 4, 2, 2};

/* Inflated scanline bytes of a PNG: a filter byte plus the packed samples per
 * row, summed over the Adam7 passes. Kept out of line and called from both the
 * IHDR budget check and the buffer allocation, so that neither the arithmetic
 * nor a long-lived total adds register pressure to png_decode's per-pixel loops
 * (measured to cost ~9% on an in-order ARM core otherwise). */
static UDECODE_NOINLINE uint64_t png_raw_bytes(uint32_t width, uint32_t height,
                                               uint32_t bpp_bits, int interlace) {
    uint64_t total = 0;
    int np = interlace ? 7 : 1, p;
    for (p = 0; p < np; p++) {
        uint32_t x0 = interlace ? adam7_x0[p] : 0u;
        uint32_t dx = interlace ? adam7_dx[p] : 1u;
        uint32_t y0 = interlace ? adam7_y0[p] : 0u;
        uint32_t dy = interlace ? adam7_dy[p] : 1u;
        uint32_t pw = (width  > x0) ? (width  - x0 + dx - 1u) / dx : 0u;
        uint32_t ph = (height > y0) ? (height - y0 + dy - 1u) / dy : 0u;
        if (pw > 0 && ph > 0) {
            total += (uint64_t)ph * (1u + (((uint64_t)pw * bpp_bits + 7u) / 8u));
        }
    }
    return total;
}

static udecode_status_t png_decode(const uint8_t *data, size_t size, uint32_t max_pixels,
                                   udecode_image_t *out) {
    static const uint8_t png_sig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    static const uint8_t channels_tab[7] = {1, 0, 3, 1, 2, 0, 4};

    size_t pos = 8;
    uint32_t width = 0, height = 0;
    uint8_t bit_depth = 0, color_type = 0, interlace = 0;
    int has_ihdr = 0, has_plte = 0, has_trns = 0;
    uint8_t exif_o = 0;         /* eXIf orientation, 0 until a chunk is read */
    int exif_before_idat = 0;
    uint8_t pal[256 * 3];
    uint8_t trns_pal[256];
    uint16_t pal_len = 0;
    uint16_t trns_c[3] = {0, 0, 0};

    uint8_t *idat_buf = NULL;
    size_t idat_size = 0, idat_cap = 0;
    size_t idat_budget = 0;    /* ceiling on the IDAT copy held beside the scanlines */
    uint8_t *raw_buf = NULL;
    uint8_t *rgba = NULL;
    udecode_status_t status = UDECODE_ERR_CORRUPT;

    if (size < 33 || memcmp(data, png_sig, 8) != 0) return UDECODE_ERR_FORMAT;

    memset(pal, 0, sizeof(pal));
    memset(trns_pal, 255, sizeof(trns_pal));

    /* Chunk policy follows libpng's, checksums aside: an ancillary chunk that
     * is misplaced, repeated or the wrong size is ignored rather than fatal.
     * Chunk CRCs are not checked (libpng fails a critical chunk on one and
     * drops an ancillary one; Pillow refuses the file): a chunk is read as
     * written, since a wrong CRC does not change what its bytes mean. tRNS
     * and eXIf are the only ancillary chunks read. IEND is not required
     * (Pillow does not require it either): a file cut short still has to
     * complete its zlib stream to decode. */
    while (pos + 12 <= size) {
        uint32_t clen  = read_u32be(data + pos);
        uint32_t ctype = read_u32be(data + pos + 4);
        const uint8_t *cdata = data + pos + 8;
        int critical = (ctype & 0x20000000u) == 0u;

        if (clen > size - (pos + 12)) { status = UDECODE_ERR_CORRUPT; goto fail; }
        pos += 12 + (size_t)clen;
        if (!has_ihdr && ctype != 0x49484452u /* IHDR */) { status = UDECODE_ERR_CORRUPT; goto fail; }

        if (ctype == 0x49484452u /* IHDR */) {
            if (has_ihdr || clen != 13) { status = UDECODE_ERR_CORRUPT; goto fail; }
            width      = read_u32be(cdata);
            height     = read_u32be(cdata + 4);
            bit_depth  = cdata[8];
            color_type = cdata[9];
            if (cdata[10] != 0 || cdata[11] != 0 || cdata[12] > 1) {
                status = UDECODE_ERR_UNSUPPORTED;
                goto fail;
            }
            interlace = cdata[12];
            status = validate_dimensions(width, height, max_pixels);
            if (status != UDECODE_OK) goto fail;

            if (color_type > 6 || channels_tab[color_type] == 0) { status = UDECODE_ERR_CORRUPT; goto fail; }
            if (bit_depth != 1 && bit_depth != 2 && bit_depth != 4 &&
                bit_depth != 8 && bit_depth != 16) { status = UDECODE_ERR_CORRUPT; goto fail; }
            if ((color_type == 2 || color_type == 4 || color_type == 6) && bit_depth < 8) {
                status = UDECODE_ERR_CORRUPT; goto fail;
            }
            if (color_type == 3 && bit_depth > 8) { status = UDECODE_ERR_CORRUPT; goto fail; }

            /* Settle the pixel-derived memory before any IDAT byte is copied, so
             * max_pixels bounds PNG the way 2ed83b4 made it bound JPEG. The peak
             * is the larger of the IDAT copy held beside the inflated scanlines,
             * and those scanlines held beside the RGBA output (the IDAT copy is
             * freed first); both must fit max_pixels * UDECODE_MAX_BYTES_PER_PIXEL.
             * A narrow 16-bit frame makes the scanlines large relative to
             * width * height, which is why the pixel count alone is not the
             * bound. The scanline total is recomputed cheaply at allocation time
             * rather than kept live across the chunk loop. */
            {
                uint32_t bpp_bits  = channels_tab[color_type] * (uint32_t)bit_depth;
                uint64_t out_bytes = (uint64_t)width * (uint64_t)height * 4u;
                uint64_t budget    = (uint64_t)max_pixels * UDECODE_MAX_BYTES_PER_PIXEL;
                uint64_t raw       = png_raw_bytes(width, height, bpp_bits, interlace);
                /* A raised compile-time limit can exceed a 32-bit size_t.
                 * Clamp before converting the remainder below; truncation
                 * would make the configured limit unexpectedly stricter. */
                if (budget > (uint64_t)SIZE_MAX) budget = (uint64_t)SIZE_MAX;
                if (raw > SIZE_MAX) { status = UDECODE_ERR_LIMITS; goto fail; }
                if (raw + out_bytes > budget) { status = UDECODE_ERR_LIMITS; goto fail; }
                idat_budget = (size_t)(budget - raw);
            }
            has_ihdr = 1;
        } else if (ctype == 0x504C5445u /* PLTE */) {
            /* only an indexed image reads its palette, and needs it before IDAT;
             * elsewhere PLTE is a suggestion, which libpng ignores too */
            if (color_type != 3 || idat_size > 0) continue;
            if (has_plte || clen == 0 || clen > 768 || (clen % 3) != 0) {
                status = UDECODE_ERR_CORRUPT; goto fail;
            }
            /* entries past 2^bit_depth are unreachable; libpng drops them too,
             * which matters to how long a tRNS may be */
            pal_len = (uint16_t)(clen / 3u);
            if (pal_len > (1u << bit_depth)) pal_len = (uint16_t)(1u << bit_depth);
            memcpy(pal, cdata, clen);
            has_plte = 1;
        } else if (ctype == 0x74524E53u /* tRNS */) {
            if (has_trns || idat_size > 0) continue;
            if (color_type == 0 && clen == 2) {
                trns_c[0] = read_u16be(cdata);
            } else if (color_type == 2 && clen == 6) {
                trns_c[0] = read_u16be(cdata);
                trns_c[1] = read_u16be(cdata + 2);
                trns_c[2] = read_u16be(cdata + 4);
            } else if (color_type == 3 && has_plte && clen > 0 && clen <= pal_len) {
                memcpy(trns_pal, cdata, clen);
            } else {
                continue;
            }
            has_trns = 1;
        } else if (ctype == 0x65584966u /* eXIf */) {
            /* Pillow's getexif reads the last eXIf before IDAT, and only
             * when there is none does it load on and read the ones after,
             * so a chunk after IDAT counts while none came before. A payload
             * that wrongly starts with APP1's "Exif\0\0" is read past it,
             * as Pillow reads it. */
            if (idat_size == 0 || !exif_before_idat) {
                size_t skip = (clen >= 6 && memcmp(cdata, "Exif\0\0", 6) == 0) ? 6u : 0u;
                exif_o = exif_orientation(cdata + skip, clen - skip);
                if (idat_size == 0) exif_before_idat = 1;
            }
        } else if (ctype == 0x49444154u /* IDAT */) {
            if (clen > 0) {
                /* idat_size + clen cannot overflow: both are byte counts within
                 * this input, which fits in size_t. Doubling can, so clamp to
                 * the exact requirement rather than multiply past SIZE_MAX. */
                size_t need = idat_size + (size_t)clen;
                /* The IDAT copy is held beside the inflated scanlines, so it may
                 * not grow past what the budget leaves after total_raw. A stream
                 * padded far past its pixels (the tail never inflates) is refused
                 * here, before the bytes are copied, not after. */
                if (need > idat_budget) { status = UDECODE_ERR_LIMITS; goto fail; }
                if (need > idat_cap) {
                    size_t new_cap = idat_cap ? idat_cap : 4096;
                    uint8_t *new_buf;
                    while (new_cap < need) {
                        if (new_cap > SIZE_MAX / 2) { new_cap = need; break; }
                        new_cap *= 2;
                    }
                    if (new_cap > idat_budget) new_cap = need; /* keep capacity in budget */
                    new_buf = (uint8_t *)realloc(idat_buf, new_cap);
                    if (!new_buf) { status = UDECODE_ERR_NOMEM; goto fail; }
                    idat_buf = new_buf;
                    idat_cap = new_cap;
                }
                memcpy(idat_buf + idat_size, cdata, clen);
                idat_size += clen;
            }
        } else if (ctype == 0x49454E44u /* IEND */) {
            if (clen != 0) { status = UDECODE_ERR_CORRUPT; goto fail; }
            break;
        } else if (critical) {
            status = UDECODE_ERR_UNSUPPORTED;
            goto fail;
        }
    }

    if (!has_ihdr || idat_size == 0 || (color_type == 3 && !has_plte)) {
        status = UDECODE_ERR_CORRUPT;
        goto fail;
    }

    {
        uint32_t nch = channels_tab[color_type];
        uint32_t bpp_bits = nch * (uint32_t)bit_depth;
        uint32_t filter_stride = (bpp_bits + 7u) / 8u;
        int num_passes = interlace ? 7 : 1;
        png_row_fmt_t fmt;
        uint64_t total_raw = png_raw_bytes(width, height, bpp_bits, interlace);
        size_t raw_off = 0;
        int p;

        /* The budget was settled from this same png_raw_bytes value when IHDR
         * was read; the RGBA buffer waits until the compressed data is freed, so
         * the peak is the larger of IDAT + scanlines and scanlines + RGBA, both
         * already weighed against max_pixels * UDECODE_MAX_BYTES_PER_PIXEL. */
        raw_buf = (uint8_t *)malloc((size_t)total_raw);
        if (!raw_buf) { status = UDECODE_ERR_NOMEM; goto fail; }
        status = zlib_decompress(idat_buf, idat_size, raw_buf, (size_t)total_raw);
        free(idat_buf);
        idat_buf = NULL;
        if (status != UDECODE_OK) goto fail;
        rgba = (uint8_t *)malloc((size_t)width * (size_t)height * 4u);
        if (!rgba) { status = UDECODE_ERR_NOMEM; goto fail; }

        fmt.color_type = color_type;
        fmt.bit_depth  = bit_depth;
        fmt.has_trns   = (uint8_t)has_trns;
        fmt.pal        = pal;
        fmt.trns_pal   = trns_pal;
        {
            /* a tRNS value is compared at the image's depth, so its high bits
             * are dropped; a sub-byte sample scales to 0..255 by table */
            uint32_t mask = (bit_depth == 16) ? 0xFFFFu : (1u << bit_depth) - 1u, v;
            fmt.trns_c[0] = (uint16_t)(trns_c[0] & mask);
            fmt.trns_c[1] = (uint16_t)(trns_c[1] & mask);
            fmt.trns_c[2] = (uint16_t)(trns_c[2] & mask);
            for (v = 0; v < 16; v++) fmt.scale[v] = (uint8_t)(bit_depth < 8 ? (v * 255u) / mask : v);
        }

        for (p = 0; p < num_passes; p++) {
            uint32_t x0 = interlace ? adam7_x0[p] : 0u;
            uint32_t dx = interlace ? adam7_dx[p] : 1u;
            uint32_t y0 = interlace ? adam7_y0[p] : 0u;
            uint32_t dy = interlace ? adam7_dy[p] : 1u;
            uint32_t pw = (width > x0)  ? (width - x0 + dx - 1u) / dx : 0u;
            uint32_t ph = (height > y0) ? (height - y0 + dy - 1u) / dy : 0u;
            size_t row_bytes;
            uint32_t y;
            const uint8_t *prev_row = NULL;

            if (pw == 0 || ph == 0) continue;
            row_bytes = ((size_t)pw * bpp_bits + 7u) / 8u;

            for (y = 0; y < ph; y++) {
                uint8_t ftype = raw_buf[raw_off++];
                uint8_t *cur_row = raw_buf + raw_off;
                raw_off += row_bytes;
                if (png_unfilter_row(ftype, cur_row, prev_row, row_bytes, filter_stride) != 0) {
                    status = UDECODE_ERR_CORRUPT; goto fail;
                }
                prev_row = cur_row;
                png_expand_row(rgba + ((size_t)(y0 + y * dy) * width + x0) * 4u, (size_t)dx * 4u,
                               cur_row, pw, &fmt);
            }
        }

        free(raw_buf);
        out->width    = width;
        out->height   = height;
        out->channels = (color_type == 3) ? (has_trns ? 4 : 3) : (uint8_t)(nch + (has_trns ? 1 : 0));
        out->format   = UDECODE_FMT_PNG;
        out->orientation = exif_o ? exif_o : 1;
        out->rgba     = rgba;
        return UDECODE_OK;
    }

fail:
    free(idat_buf);
    free(raw_buf);
    free(rgba);
    return status;
}

/* ==========================================================================
 * Part 2: JPEG Decoder (Baseline SOF0, Extended SOF1, Progressive SOF2)
 * ========================================================================== */

static const uint8_t jpeg_zigzag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

typedef struct {
    uint8_t count[17];
    uint8_t symbol[256];
    int     valid;
} jpeg_huff_t;

typedef struct {
    uint8_t  id;
    uint8_t  h_samp;
    uint8_t  v_samp;
    uint8_t  tq;
    uint8_t  td;
    uint8_t  ta;
    int32_t  dc_pred;
    uint32_t blocks_w;     /* blocks per row and column, padded to whole MCUs */
    uint32_t blocks_h;
    uint32_t vis_blocks_w; /* the blocks that hold samples of the image */
    uint32_t vis_blocks_h;
    uint32_t cw, ch;       /* samples of the image in this component */
    int16_t  *coeffs;      /* progressive only: every block, until the last scan */
    uint8_t  *pixels;      /* blocks_w * 8 by blocks_h * 8 samples */
} jpeg_comp_t;

/* The colour space of a frame, decided as libjpeg's jdapimin.c decides it */
enum { JPEG_GRAY, JPEG_YCC, JPEG_RGB, JPEG_CMYK, JPEG_YCCK };

typedef struct {
    const uint8_t *data;
    size_t         size;
    size_t         pos;
    uint32_t       bitbuf;
    int            bitcnt;
    uint8_t        marker_hit;
    uint8_t        pad_cnt;
    uint32_t       eobrun;

    uint32_t       width;
    uint32_t       height;
    uint8_t        num_comp;
    uint8_t        progressive;
    uint8_t        h_max;
    uint8_t        v_max;
    uint32_t       mcu_w;
    uint32_t       mcu_h;
    uint16_t       restart_interval;
    int            has_sof;
    int            adobe_transform;
    uint8_t        scanned;   /* bit i: component i has been in a scan */
    uint8_t        orientation; /* EXIF orientation 1..8, 0 until an Exif APP1 */
    uint8_t        saw_jfif;
    uint8_t        color;       /* JPEG_GRAY.., latched at the first SOS */
    uint64_t       work;      /* block-coefficients the scans so far span */
    uint64_t       work_max;

    uint16_t       qtable[4][64];
    uint8_t        qtable_valid[4];
    jpeg_huff_t    dc_huff[4];
    jpeg_huff_t    ac_huff[4];
    jpeg_comp_t    comp[4];
} jpeg_ctx_t;

static uint8_t jpeg_next_marker(jpeg_ctx_t *j) {
    if (j->marker_hit != 0) {
        uint8_t m = j->marker_hit;
        j->marker_hit = 0;
        return m;
    }
    for (;;) {
        uint8_t b;
        while (j->pos < j->size && j->data[j->pos] != 0xFFu) j->pos++;
        while (j->pos < j->size && j->data[j->pos] == 0xFFu) j->pos++;
        if (j->pos >= j->size) return 0;
        b = j->data[j->pos++];
        if (b != 0x00u) return b;
    }
}

static int jpeg_fill_bits(jpeg_ctx_t *j) {
    while (j->bitcnt <= 24) {
        uint8_t b;
        if (j->marker_hit != 0) {
            if (j->pad_cnt >= 2) return -1;
            j->pad_cnt++;
            j->bitbuf = (j->bitbuf << 8) | 0xFFu;
            j->bitcnt += 8;
            continue;
        }
        if (j->pos >= j->size) return -1;
        b = j->data[j->pos++];
        if (b == 0xFFu) {
            uint8_t b2;
            do {
                if (j->pos >= j->size) return -1;
                b2 = j->data[j->pos++];
            } while (b2 == 0xFFu);
            if (b2 != 0x00u) {
                j->marker_hit = b2;
                continue;
            }
        }
        j->bitbuf = (j->bitbuf << 8) | (uint32_t)b;
        j->bitcnt += 8;
    }
    return 0;
}

static int jpeg_read_bits(jpeg_ctx_t *j, int n, uint32_t *out) {
    if (n == 0) { *out = 0; return 0; }
    if (j->bitcnt < n) {
        if (jpeg_fill_bits(j) != 0 && j->bitcnt < n) return -1;
    }
    *out = (j->bitbuf >> (j->bitcnt - n)) & ((1u << n) - 1u);
    j->bitcnt -= n;
    return 0;
}

static int jpeg_receive_extend(jpeg_ctx_t *j, int n, int32_t *out) {
    uint32_t v = 0;
    if (n == 0) { *out = 0; return 0; }
    if (n > 15 || jpeg_read_bits(j, n, &v) != 0) return -1;
    *out = (v < (1u << (n - 1))) ? (int32_t)v - (int32_t)((1u << n) - 1u) : (int32_t)v;
    return 0;
}

static int jpeg_decode_huff(jpeg_ctx_t *j, const jpeg_huff_t *h) {
    int32_t code = 0, first = 0, index = 0;
    int len;
    if (!h->valid) return -1;
    for (len = 1; len <= 16; len++) {
        uint32_t bit = 0;
        int32_t c;
        if (jpeg_read_bits(j, 1, &bit) != 0) return -1;
        code |= (int32_t)bit;
        c = (int32_t)h->count[len];
        if (code - c < first) return (int)h->symbol[index + (code - first)];
        index += c;
        first = (first + c) << 1;
        code <<= 1;
    }
    /* No code in 16 bits: libjpeg's jpeg_huff_decode takes a 17th bit, warns
     * (JWRN_HUFF_BAD_CODE) and returns symbol 0, and the stream goes on from
     * there, so this does the same; only running out of bits is a failure. */
    {
        uint32_t bit = 0;
        if (jpeg_read_bits(j, 1, &bit) != 0) return -1;
    }
    return 0;
}

static void jpeg_check_restart(jpeg_ctx_t *j) {
    uint8_t m;
    j->bitbuf  = 0;
    j->bitcnt  = 0;
    j->pad_cnt = 0;
    j->eobrun  = 0;
    j->comp[0].dc_pred = 0;
    j->comp[1].dc_pred = 0;
    j->comp[2].dc_pred = 0;
    j->comp[3].dc_pred = 0;
    m = jpeg_next_marker(j);
    if (m != 0 && (m < 0xD0u || m > 0xD7u)) {
        j->marker_hit = m;
    }
}

static udecode_status_t jpeg_decode_block(jpeg_ctx_t *j, jpeg_comp_t *c, int16_t *block,
                                          uint8_t ss, uint8_t se, uint8_t ah, uint8_t al) {
    if (ss == 0 && ah == 0) {
        int s = jpeg_decode_huff(j, &j->dc_huff[c->td]);
        int32_t diff = 0;
        /* a DC size of 12..15 is past what 8-bit data can need, but libjpeg
         * reads it (it only refuses a DC symbol above 15), and the sum wraps
         * through the 16-bit coefficient the same way here */
        if (s < 0 || jpeg_receive_extend(j, s, &diff) != 0) return UDECODE_ERR_CORRUPT;
        c->dc_pred = (int32_t)((uint32_t)c->dc_pred + (uint32_t)diff);
        block[0] = (int16_t)((uint16_t)c->dc_pred << al);
    } else if (ss == 0 && ah != 0) {
        uint32_t bit = 0;
        if (jpeg_read_bits(j, 1, &bit) != 0) return UDECODE_ERR_CORRUPT;
        block[0] = (int16_t)((uint16_t)block[0] | ((uint16_t)bit << al));
    }

    if (se == 0) return UDECODE_OK;

    if (ah == 0) {
        uint8_t k = (ss == 0) ? 1 : ss;
        if (j->eobrun > 0) {
            j->eobrun--;
            return UDECODE_OK;
        }
        for (; k <= se; k++) {
            int rs = jpeg_decode_huff(j, &j->ac_huff[c->ta]);
            int s, r;
            int32_t v = 0;
            if (rs < 0) return UDECODE_ERR_CORRUPT;
            s = rs & 0x0F;
            r = rs >> 4;
            if (s == 0) {
                if (r == 15) {
                    k = (uint8_t)(k + 15);
                } else if (!j->progressive) {
                    /* In a sequential scan every S=0 symbol but ZRL ends the
                     * block (jdhuff.c's decode_mcu): R is not an EOB-run
                     * length and carries no extra bits, so a file coding its
                     * EOB as 0x10..0xE0 decodes to the pixels libjpeg gives. */
                    break;
                } else {
                    uint32_t eb = 0;
                    if (r > 0 && jpeg_read_bits(j, r, &eb) != 0) return UDECODE_ERR_CORRUPT;
                    j->eobrun = ((1u << r) - 1u) + eb;
                    break;
                }
            } else {
                k = (uint8_t)(k + r);
                if (jpeg_receive_extend(j, s, &v) != 0) return UDECODE_ERR_CORRUPT;
                /* A run past the band is what libjpeg's padded natural-order
                 * table makes of it: an index past 63 lands on coefficient
                 * 63, one past Se on the coefficient outside the band, and
                 * the scan goes on. */
                block[jpeg_zigzag[k > 63 ? 63 : k]] = (int16_t)((uint16_t)v << al);
            }
        }
    } else {
        int16_t p1 = (int16_t)(1u << al);
        int16_t m1 = (int16_t)((uint16_t)(-1) << al);
        uint8_t k = ss;

        if (j->eobrun == 0) {
            for (; k <= se; k++) {
                int rs = jpeg_decode_huff(j, &j->ac_huff[c->ta]);
                int s, r;
                int16_t new_val = 0;
                if (rs < 0) return UDECODE_ERR_CORRUPT;
                s = rs & 0x0F;
                r = rs >> 4;
                if (s == 0) {
                    if (r < 15) {
                        uint32_t eb = 0;
                        if (r > 0 && jpeg_read_bits(j, r, &eb) != 0) return UDECODE_ERR_CORRUPT;
                        j->eobrun = (1u << r) + eb;
                        break;
                    }
                } else {
                    /* only S=1 is meaningful in a refinement; libjpeg warns on
                     * any other S (JWRN_HUFF_BAD_CODE) and reads it as 1 */
                    uint32_t bit = 0;
                    if (jpeg_read_bits(j, 1, &bit) != 0) return UDECODE_ERR_CORRUPT;
                    new_val = bit ? p1 : m1;
                }

                for (; k <= se; k++) {
                    int16_t *coef = &block[jpeg_zigzag[k]];
                    if (*coef != 0) {
                        uint32_t bit = 0;
                        if (jpeg_read_bits(j, 1, &bit) != 0) return UDECODE_ERR_CORRUPT;
                        if (bit && (*coef & p1) == 0) {
                            *coef = (int16_t)(*coef + (*coef > 0 ? p1 : m1));
                        }
                    } else {
                        if (r == 0) { *coef = new_val; break; }
                        r--;
                    }
                }
            }
        }
        if (j->eobrun > 0) {
            for (; k <= se; k++) {
                int16_t *coef = &block[jpeg_zigzag[k]];
                if (*coef != 0) {
                    uint32_t bit = 0;
                    if (jpeg_read_bits(j, 1, &bit) != 0) return UDECODE_ERR_CORRUPT;
                    if (bit && (*coef & p1) == 0) {
                        *coef = (int16_t)(*coef + (*coef > 0 ? p1 : m1));
                    }
                }
            }
            j->eobrun--;
        }
    }
    return UDECODE_OK;
}

/* The 8x8 inverse DCT, ported from libjpeg-turbo's jidctint.c ("ISLOW"),
 * which is what Pillow and so transformers decode with: same constants
 * (13-bit), same 2-bit pass-1 headroom, same roundings, so the pixels match
 * bit for bit. JLONG becomes int64 throughout, so no input can overflow: an
 * output is a sum of the inputs with constants totalling < 2^17, and int16
 * times a 16-bit quantizer is < 2^31. */
#define IDCT_DESCALE(x, n) (((x) + ((int64_t)1 << ((n) - 1))) >> (n))

/* jdmaster.c's post-IDCT range table, indexed by the IDCT output & 1023: a
 * clamp to [-128, 127] + 128 across [-384, 511], wrapping beyond as libjpeg's
 * does. Real files stay inside the clamp. */
static uint8_t idct_range_limit(int64_t v) {
    uint32_t i = (uint32_t)((uint64_t)v & 1023u);
    return (uint8_t)(i < 128u ? i + 128u : i < 512u ? 255u : i < 896u ? 0u : i - 896u);
}

static void jpeg_idct_block(const int16_t *in, const uint16_t *quant,
                            uint8_t *out, size_t out_stride) {
    int64_t ws[64], t0, t1, t2, t3, t10, t11, t12, t13, z1, z2, z3, z4, z5;
    int i;

    /* pass 1: columns, results scaled up by 2^2 */
    for (i = 0; i < 8; i++) {
        const int16_t *c = in + i;
        const uint16_t *q = quant + i;
        int64_t *w = ws + i;
        if (c[8] == 0 && c[16] == 0 && c[24] == 0 && c[32] == 0 &&
            c[40] == 0 && c[48] == 0 && c[56] == 0) {
            int64_t dc = (int64_t)c[0] * q[0] * 4;
            w[0] = w[8] = w[16] = w[24] = w[32] = w[40] = w[48] = w[56] = dc;
            continue;
        }
        z2 = (int64_t)c[16] * q[16];
        z3 = (int64_t)c[48] * q[48];
        z1 = (z2 + z3) * 4433;                   /* FIX(0.541196100) */
        t2 = z1 + z3 * -15137;                   /* FIX(1.847759065) */
        t3 = z1 + z2 * 6270;                     /* FIX(0.765366865) */
        z2 = (int64_t)c[0] * q[0];
        z3 = (int64_t)c[32] * q[32];
        t0 = (z2 + z3) * 8192;
        t1 = (z2 - z3) * 8192;
        t10 = t0 + t3; t13 = t0 - t3;
        t11 = t1 + t2; t12 = t1 - t2;

        t0 = (int64_t)c[56] * q[56];
        t1 = (int64_t)c[40] * q[40];
        t2 = (int64_t)c[24] * q[24];
        t3 = (int64_t)c[8] * q[8];
        z1 = t0 + t3; z2 = t1 + t2; z3 = t0 + t2; z4 = t1 + t3;
        z5 = (z3 + z4) * 9633;                   /* FIX(1.175875602) */
        t0 *= 2446;  t1 *= 16819; t2 *= 25172; t3 *= 12299;
        z1 *= -7373; z2 *= -20995; z3 *= -16069; z4 *= -3196;
        z3 += z5; z4 += z5;
        t0 += z1 + z3; t1 += z2 + z4; t2 += z2 + z3; t3 += z1 + z4;

        w[0]  = IDCT_DESCALE(t10 + t3, 11); w[56] = IDCT_DESCALE(t10 - t3, 11);
        w[8]  = IDCT_DESCALE(t11 + t2, 11); w[48] = IDCT_DESCALE(t11 - t2, 11);
        w[16] = IDCT_DESCALE(t12 + t1, 11); w[40] = IDCT_DESCALE(t12 - t1, 11);
        w[24] = IDCT_DESCALE(t13 + t0, 11); w[32] = IDCT_DESCALE(t13 - t0, 11);
    }

    /* pass 2: rows, descaled by 2^(13 + 2 + 3) */
    for (i = 0; i < 8; i++) {
        const int64_t *w = ws + i * 8;
        uint8_t *o = out + (size_t)i * out_stride;
        if (w[1] == 0 && w[2] == 0 && w[3] == 0 && w[4] == 0 &&
            w[5] == 0 && w[6] == 0 && w[7] == 0) {
            memset(o, idct_range_limit(IDCT_DESCALE(w[0], 5)), 8);
            continue;
        }
        z2 = w[2];
        z3 = w[6];
        z1 = (z2 + z3) * 4433;
        t2 = z1 + z3 * -15137;
        t3 = z1 + z2 * 6270;
        t0 = (w[0] + w[4]) * 8192;
        t1 = (w[0] - w[4]) * 8192;
        t10 = t0 + t3; t13 = t0 - t3;
        t11 = t1 + t2; t12 = t1 - t2;

        t0 = w[7]; t1 = w[5]; t2 = w[3]; t3 = w[1];
        z1 = t0 + t3; z2 = t1 + t2; z3 = t0 + t2; z4 = t1 + t3;
        z5 = (z3 + z4) * 9633;
        t0 *= 2446;  t1 *= 16819; t2 *= 25172; t3 *= 12299;
        z1 *= -7373; z2 *= -20995; z3 *= -16069; z4 *= -3196;
        z3 += z5; z4 += z5;
        t0 += z1 + z3; t1 += z2 + z4; t2 += z2 + z3; t3 += z1 + z4;

        o[0] = idct_range_limit(IDCT_DESCALE(t10 + t3, 18));
        o[7] = idct_range_limit(IDCT_DESCALE(t10 - t3, 18));
        o[1] = idct_range_limit(IDCT_DESCALE(t11 + t2, 18));
        o[6] = idct_range_limit(IDCT_DESCALE(t11 - t2, 18));
        o[2] = idct_range_limit(IDCT_DESCALE(t12 + t1, 18));
        o[5] = idct_range_limit(IDCT_DESCALE(t12 - t1, 18));
        o[3] = idct_range_limit(IDCT_DESCALE(t13 + t0, 18));
        o[4] = idct_range_limit(IDCT_DESCALE(t13 - t0, 18));
    }
}

/* Row y of component c at full resolution, upsampled as libjpeg-turbo's
 * jdsample.c does by default ("fancy"): a 2:1 ratio in either direction
 * weighs the nearer sample 3/4 and the next 1/4, with the alternating
 * rounding bias libjpeg uses, and replicates samples at the edges; a
 * horizontal 2:1 component at most 2 samples wide, and every other integral
 * ratio, is replicated instead. The frame header refused non-integral ratios,
 * which libjpeg cannot decode either. Returns the plane's own row when c is
 * full size, else `out` (at least 2 * cw bytes, cw <= width + 1 here);
 * `colsum` holds cw column sums for the 2x2 case. */
static const uint8_t *jpeg_comp_row(const jpeg_ctx_t *j, const jpeg_comp_t *c, uint32_t y,
                                    uint16_t *colsum, uint8_t *out) {
    size_t stride = (size_t)c->blocks_w * 8u;
    uint32_t hr = j->h_max / c->h_samp, vr = j->v_max / c->v_samp, cw = c->cw, x;
    uint32_t iy = y / vr;
    const uint8_t *in = c->pixels + (size_t)iy * stride;

    if (hr == 1 && vr == 1) return in;
    if (hr == 2 && vr == 1 && cw > 2) {                       /* h2v1 */
        out[0] = in[0];
        out[1] = (uint8_t)((in[0] * 3u + in[1] + 2u) >> 2);
        for (x = 1; x + 1 < cw; x++) {
            out[2 * x]     = (uint8_t)((in[x] * 3u + in[x - 1] + 1u) >> 2);
            out[2 * x + 1] = (uint8_t)((in[x] * 3u + in[x + 1] + 2u) >> 2);
        }
        out[2 * cw - 2] = (uint8_t)((in[cw - 1] * 3u + in[cw - 2] + 1u) >> 2);
        out[2 * cw - 1] = in[cw - 1];
        return out;
    }
    if (vr == 2 && (hr == 1 || (hr == 2 && cw > 2))) {
        /* the upper output row of a pair leans on the row above, the lower
         * on the row below; the image's first and last rows repeat */
        uint32_t ny = (y & 1u) ? (iy + 1 < c->ch ? iy + 1 : iy) : (iy > 0 ? iy - 1 : 0);
        const uint8_t *far = c->pixels + (size_t)ny * stride;
        if (hr == 1) {                                         /* h1v2 */
            uint32_t bias = (y & 1u) ? 2u : 1u;
            for (x = 0; x < cw; x++) out[x] = (uint8_t)((in[x] * 3u + far[x] + bias) >> 2);
            return out;
        }
        for (x = 0; x < cw; x++) colsum[x] = (uint16_t)(in[x] * 3u + far[x]); /* h2v2 */
        out[0] = (uint8_t)((colsum[0] * 4u + 8u) >> 4);
        out[1] = (uint8_t)((colsum[0] * 3u + colsum[1] + 7u) >> 4);
        for (x = 1; x + 1 < cw; x++) {
            out[2 * x]     = (uint8_t)((colsum[x] * 3u + colsum[x - 1] + 8u) >> 4);
            out[2 * x + 1] = (uint8_t)((colsum[x] * 3u + colsum[x + 1] + 7u) >> 4);
        }
        out[2 * cw - 2] = (uint8_t)((colsum[cw - 1] * 3u + colsum[cw - 2] + 8u) >> 4);
        out[2 * cw - 1] = (uint8_t)((colsum[cw - 1] * 4u + 7u) >> 4);
        return out;
    }
    for (x = 0; x < j->width; x++) out[x] = in[x / hr];       /* replicate */
    return out;
}

/* jdapimin.c's default_decompress_parms, from the markers before the first
 * SOS: JFIF means YCbCr; else an Adobe APP14 says (transform 0 is RGB or
 * CMYK); else component IDs 'R','G','B' mean RGB. */
static uint8_t jpeg_color_space(const jpeg_ctx_t *j) {
    if (j->num_comp == 1) return JPEG_GRAY;
    if (j->num_comp == 4) {
        return (j->adobe_transform < 0 || j->adobe_transform == 0) ? JPEG_CMYK : JPEG_YCCK;
    }
    if (j->saw_jfif) return JPEG_YCC;
    if (j->adobe_transform >= 0) return j->adobe_transform == 0 ? JPEG_RGB : JPEG_YCC;
    return (j->comp[0].id == 'R' && j->comp[1].id == 'G' && j->comp[2].id == 'B')
           ? JPEG_RGB : JPEG_YCC;
}

/* One channel of Pillow's cmyk2rgb for a stored (inverted) ink s and K k. */
static int32_t jpeg_cmyk_to_rgb(int32_t s, int32_t k) {
    int32_t t = (255 - s) * k + 128;
    return clamp_u8(k - (((t >> 8) + t) >> 8));
}

/* An APP1 payload's orientation: 0 when the segment is not Exif at all. */
static uint8_t jpeg_exif_orientation(const uint8_t *p, size_t n) {
    if (n < 6 || memcmp(p, "Exif\0\0", 6) != 0) return 0;
    /* only now is p + 6 known to be within the segment: an empty APP1 can
     * reach here with p one past the end, where forming p + 6 is itself UB */
    return exif_orientation(p + 6, n - 6);
}

static void jpeg_init_default_huff(jpeg_ctx_t *j) {
    static const uint8_t dc_cnt[2][16] = {
        {0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0},
        {0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0}
    };
    static const uint8_t dc_sym[12] = {0,1,2,3,4,5,6,7,8,9,10,11};
    static const uint8_t ac_cnt[2][16] = {
        {0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,125},
        {0,2,1,2,4,4,3,4,7,5,4,4,0,1,2,119}
    };
    static const uint8_t ac_sym[2][162] = {
        {
            0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,
            0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,
            0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,
            0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,
            0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,
            0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
            0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,
            0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,
            0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,
            0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
            0xf9,0xfa
        },
        {
            0x00,0x01,0x02,0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,0x41,0x51,0x07,0x61,0x71,
            0x13,0x22,0x32,0x81,0x08,0x14,0x42,0x91,0xa1,0xb1,0xc1,0x09,0x23,0x33,0x52,0xf0,
            0x15,0x62,0x72,0xd1,0x0a,0x16,0x24,0x34,0xe1,0x25,0xf1,0x17,0x18,0x19,0x1a,0x26,
            0x27,0x28,0x29,0x2a,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,
            0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,
            0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x82,0x83,0x84,0x85,0x86,0x87,
            0x88,0x89,0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,
            0xa6,0xa7,0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,
            0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,
            0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
            0xf9,0xfa
        }
    };
    int t;
    for (t = 0; t < 2; t++) {
        memcpy(j->dc_huff[t].count + 1, dc_cnt[t], 16);
        memcpy(j->dc_huff[t].symbol, dc_sym, 12);
        j->dc_huff[t].valid = 1;
        memcpy(j->ac_huff[t].count + 1, ac_cnt[t], 16);
        memcpy(j->ac_huff[t].symbol, ac_sym[t], 162);
        j->ac_huff[t].valid = 1;
    }
}

static udecode_status_t jpeg_decode(const uint8_t *data, size_t size, uint32_t max_pixels,
                                    udecode_image_t *out) {
    jpeg_ctx_t j;
    udecode_status_t status = UDECODE_ERR_CORRUPT;
    int has_sos = 0;
    int i;
    int16_t seq_block[64];
    uint8_t *scratch = NULL, *rgba = NULL;

    if (size < 4 || data[0] != 0xFFu || data[1] != 0xD8u) return UDECODE_ERR_FORMAT;

    memset(&j, 0, sizeof(j));
    j.data = data;
    j.size = size;
    j.pos  = 2;
    j.adobe_transform = -1;
    jpeg_init_default_huff(&j);

    for (;;) {
        uint8_t marker = jpeg_next_marker(&j);
        uint16_t mlen;
        size_t seg_end;

        if (marker == 0) {
            /* Out of data between segments. A progressive file cut off after
             * a scan keeps what its scans gave, as libjpeg decodes it. */
            if (has_sos && j.progressive) break;
            status = UDECODE_ERR_CORRUPT; goto fail;
        }
        if (marker == 0xD9u /* EOI */) break;
        if (marker == 0xD8u || (marker >= 0xD0u && marker <= 0xD7u) || marker == 0x01u) continue;

        if (j.pos + 2 > j.size) { status = UDECODE_ERR_CORRUPT; goto fail; }
        mlen = read_u16be(j.data + j.pos);
        if (mlen < 2 || j.pos + mlen > j.size) { status = UDECODE_ERR_CORRUPT; goto fail; }
        seg_end = j.pos + mlen;
        j.pos += 2;

        if (marker == 0xDBu /* DQT */) {
            while (j.pos < seg_end) {
                uint8_t pq_tq = j.data[j.pos++];
                uint8_t pq = pq_tq >> 4;
                uint8_t tq = pq_tq & 0x0Fu;
                int k;
                if (tq > 3 || pq > 1 || j.pos + (pq ? 128u : 64u) > seg_end) {
                    status = UDECODE_ERR_CORRUPT; goto fail;
                }
                for (k = 0; k < 64; k++) {
                    /* a zero entry zeroes its coefficient, as in libjpeg */
                    uint16_t qv = pq ? read_u16be(j.data + j.pos + (size_t)k * 2u) : j.data[j.pos + (size_t)k];
                    j.qtable[tq][jpeg_zigzag[k]] = qv;
                }
                j.qtable_valid[tq] = 1;
                j.pos += pq ? 128u : 64u;
            }
        } else if (marker == 0xC4u /* DHT */) {
            while (j.pos < seg_end) {
                uint8_t tc_th, tc, th;
                jpeg_huff_t *h;
                int total = 0, k;
                int32_t left = 1;

                if (j.pos + 17 > seg_end) { status = UDECODE_ERR_CORRUPT; goto fail; }
                tc_th = j.data[j.pos++];
                tc = tc_th >> 4;
                th = tc_th & 0x0Fu;
                if (tc > 1 || th > 3) { status = UDECODE_ERR_CORRUPT; goto fail; }
                h = tc ? &j.ac_huff[th] : &j.dc_huff[th];
                h->count[0] = 0;
                for (k = 1; k <= 16; k++) {
                    h->count[k] = j.data[j.pos++];
                    total += h->count[k];
                    left = (left << 1) - (int32_t)h->count[k];
                    if (left < 0) { status = UDECODE_ERR_CORRUPT; goto fail; }
                }
                if (total > 256 || j.pos + (size_t)total > seg_end) {
                    status = UDECODE_ERR_CORRUPT; goto fail;
                }
                memcpy(h->symbol, j.data + j.pos, (size_t)total);
                h->valid = 1;
                j.pos += (size_t)total;
            }
        } else if (marker == 0xDDu /* DRI */) {
            if (mlen != 4) { status = UDECODE_ERR_CORRUPT; goto fail; }
            j.restart_interval = read_u16be(j.data + j.pos);
            j.pos = seg_end;
        } else if (marker == 0xE0u /* APP0 */) {
            /* jdmarker.c's examine_app0: 14 bytes starting "JFIF\0" */
            if (mlen >= 2u + 14u && memcmp(j.data + j.pos, "JFIF", 5) == 0) j.saw_jfif = 1;
            j.pos = seg_end;
        } else if (marker == 0xE1u /* APP1 */) {
            if (j.orientation == 0) j.orientation = jpeg_exif_orientation(j.data + j.pos, mlen - 2u);
            j.pos = seg_end;
        } else if (marker == 0xEEu /* APP14 Adobe */) {
            if (mlen >= 14 && memcmp(j.data + j.pos, "Adobe", 5) == 0) {
                j.adobe_transform = j.data[j.pos + 11];
            }
            j.pos = seg_end;
        } else if (marker >= 0xC0u && marker <= 0xCFu &&
                   marker != 0xC4u && marker != 0xC8u && marker != 0xCCu) {
            uint8_t prec;
            if (marker != 0xC0u && marker != 0xC1u && marker != 0xC2u) {
                status = UDECODE_ERR_UNSUPPORTED; goto fail;
            }
            if (j.has_sof || mlen < 8) { status = UDECODE_ERR_CORRUPT; goto fail; }
            prec          = j.data[j.pos];
            j.height      = read_u16be(j.data + j.pos + 1);
            j.width       = read_u16be(j.data + j.pos + 3);
            j.num_comp    = j.data[j.pos + 5];
            j.progressive = (marker == 0xC2u);
            j.pos += 6;

            if (prec != 8 || (j.num_comp != 1 && j.num_comp != 3 && j.num_comp != 4)) {
                status = UDECODE_ERR_UNSUPPORTED; goto fail;
            }
            if (mlen != 8 + 3 * j.num_comp) { status = UDECODE_ERR_CORRUPT; goto fail; }
            status = validate_dimensions(j.width, j.height, max_pixels);
            if (status != UDECODE_OK) goto fail;

            for (i = 0; i < j.num_comp; i++) {
                uint8_t hv = j.data[j.pos + 1];
                int dup;
                j.comp[i].id     = j.data[j.pos];
                j.comp[i].h_samp = hv >> 4;
                j.comp[i].v_samp = hv & 0x0Fu;
                j.comp[i].tq     = j.data[j.pos + 2];
                j.pos += 3;

                for (dup = 0; dup < i; dup++) {
                    if (j.comp[dup].id == j.comp[i].id) { status = UDECODE_ERR_CORRUPT; goto fail; }
                }
                if (j.comp[i].h_samp == 0 || j.comp[i].h_samp > 4 ||
                    j.comp[i].v_samp == 0 || j.comp[i].v_samp > 4 || j.comp[i].tq > 3) {
                    status = UDECODE_ERR_CORRUPT; goto fail;
                }
                if (j.comp[i].h_samp > j.h_max) j.h_max = j.comp[i].h_samp;
                if (j.comp[i].v_samp > j.v_max) j.v_max = j.comp[i].v_samp;
            }

            /* libjpeg cannot upsample a non-integral ratio either
             * (JERR_FRACT_SAMPLE_NOTIMPL) */
            for (i = 0; i < j.num_comp; i++) {
                if (j.h_max % j.comp[i].h_samp != 0 || j.v_max % j.comp[i].v_samp != 0) {
                    status = UDECODE_ERR_UNSUPPORTED; goto fail;
                }
            }

            j.mcu_w = (j.width  + (uint32_t)j.h_max * 8u - 1u) / ((uint32_t)j.h_max * 8u);
            j.mcu_h = (j.height + (uint32_t)j.v_max * 8u - 1u) / ((uint32_t)j.v_max * 8u);

            {
                /* Geometry first, without allocating: the MCU-padded planes of
                 * a narrow, heavily subsampled frame can be many times
                 * width * height, so the pixel cap bounds memory only once that
                 * padding is accounted for. total_samples is every component's
                 * padded sample count; each of blocks_w, blocks_h is under
                 * ceil(65535/8) + 4 < 2^14, so the sum over <= 4 components
                 * stays under 2^36 and cannot overflow 64 bits. */
                uint64_t total_samples = 0, peak, out_bytes, scratch_bytes, budget;
                for (i = 0; i < j.num_comp; i++) {
                    jpeg_comp_t *c = &j.comp[i];
                    c->cw           = (j.width  * c->h_samp + j.h_max - 1u) / j.h_max;
                    c->ch           = (j.height * c->v_samp + j.v_max - 1u) / j.v_max;
                    c->blocks_w     = j.mcu_w * c->h_samp;
                    c->blocks_h     = j.mcu_h * c->v_samp;
                    c->vis_blocks_w = (c->cw + 7u) / 8u;
                    c->vis_blocks_h = (c->ch + 7u) / 8u;
                    total_samples += (uint64_t)c->blocks_w * c->blocks_h * 64u;
                }
                /* Peak working set, the compressed input aside (that is
                 * caller-held and capped separately): every component's 1-byte
                 * sample plane, plus the larger of the progressive 2-byte
                 * coefficient planes held beside them until the final IDCT, and
                 * the output phase's 4-byte RGBA with the per-component
                 * upsampling scratch of (3*width + 1) bytes. The returned image
                 * is inside this bound. Held to max_pixels * the per-pixel bound
                 * so the memory contract holds for every geometry, including a
                 * wide, short frame whose scratch dwarfs its few pixels. */
                out_bytes     = (uint64_t)j.width * j.height * 4u;
                scratch_bytes = ((uint64_t)j.width * 3u + 1u) * (uint64_t)j.num_comp;
                peak = total_samples + out_bytes + scratch_bytes;
                if (j.progressive && total_samples * 3u > peak) peak = total_samples * 3u;
                budget = (uint64_t)max_pixels * UDECODE_MAX_BYTES_PER_PIXEL;
                if (peak > budget) { status = UDECODE_ERR_LIMITS; goto fail; }

                for (i = 0; i < j.num_comp; i++) {
                    jpeg_comp_t *c = &j.comp[i];
                    size_t num_blocks = (size_t)c->blocks_w * (size_t)c->blocks_h;
                    if (num_blocks > SIZE_MAX / (64u * sizeof(int16_t))) {
                        status = UDECODE_ERR_LIMITS; goto fail;
                    }
                    /* Only a progressive frame needs its coefficients until the
                     * last scan; a sequential block is final once decoded and
                     * goes straight through the IDCT, saving 2 bytes a sample. */
                    if (j.progressive) {
                        c->coeffs = (int16_t *)calloc(num_blocks * 64u, sizeof(int16_t));
                        if (!c->coeffs) { status = UDECODE_ERR_NOMEM; goto fail; }
                    }
                    c->pixels = (uint8_t *)calloc(num_blocks * 64u, sizeof(uint8_t));
                    if (!c->pixels) { status = UDECODE_ERR_NOMEM; goto fail; }
                    j.work_max += (uint64_t)num_blocks * 64u * UDECODE_JPEG_MAX_PASSES;
                }
            }
            j.has_sof = 1;
        } else if (marker == 0xDAu /* SOS */) {
            uint8_t ns, ss, se, ah_al, ah, al;
            jpeg_comp_t *scan_comp[4];
            uint32_t mcu_blocks = 0, scan_w, scan_h, total_units, unit_idx = 0, mx, my, rst_todo;
            uint64_t scan_blocks;

            if (!j.has_sof || mlen < 6) { status = UDECODE_ERR_CORRUPT; goto fail; }
            ns = j.data[j.pos++];
            if (ns == 0 || ns > j.num_comp || mlen != 6 + 2 * ns) {
                status = UDECODE_ERR_CORRUPT; goto fail;
            }
            for (i = 0; i < (int)ns; i++) {
                uint8_t cid = j.data[j.pos++];
                uint8_t td_ta = j.data[j.pos++];
                jpeg_comp_t *c = NULL;
                int k;
                for (k = 0; k < j.num_comp; k++) {
                    if (j.comp[k].id == cid) { c = &j.comp[k]; break; }
                }
                if (!c) { status = UDECODE_ERR_CORRUPT; goto fail; }
                for (k = 0; k < i; k++) {
                    if (scan_comp[k] == c) { status = UDECODE_ERR_CORRUPT; goto fail; }
                }
                c->td = td_ta >> 4;
                c->ta = td_ta & 0x0Fu;
                if (c->td > 3 || c->ta > 3) { status = UDECODE_ERR_CORRUPT; goto fail; }
                /* a sequential block is dequantized as soon as it is decoded */
                if (!j.progressive && !j.qtable_valid[c->tq]) {
                    status = UDECODE_ERR_CORRUPT; goto fail;
                }
                scan_comp[i] = c;
                mcu_blocks += (uint32_t)c->h_samp * (uint32_t)c->v_samp;
            }
            if (ns > 1 && mcu_blocks > 10) { status = UDECODE_ERR_CORRUPT; goto fail; }

            ss    = j.data[j.pos++];
            se    = j.data[j.pos++];
            ah_al = j.data[j.pos++];
            ah    = ah_al >> 4;
            al    = ah_al & 0x0Fu;

            if (!j.progressive) {
                /* a sequential scan is always the whole band at full
                 * precision; libjpeg only warns (JWRN_NOT_SEQUENTIAL) when
                 * the header says otherwise, and decodes it so */
                ss = 0; se = 63; ah = 0; al = 0;
            } else if (ss > se || se > 63 || ah > 13 || al > 13 ||
                       (ss == 0 && se != 0) || (ss > 0 && ns != 1)) {
                status = UDECODE_ERR_CORRUPT; goto fail;
            }
            /* A refinement scan with Ah != Al + 1 is read as written, each
             * bit at weight 1 << Al: libjpeg refuses it (JERR_BAD_PROGRESSION)
             * but the bytes still mean something, and udecode's rule is to
             * decode whatever it can make sense of. */

            if (!has_sos) j.color = jpeg_color_space(&j);
            j.bitbuf   = 0;
            j.bitcnt   = 0;
            j.pad_cnt  = 0;
            j.eobrun   = 0;
            j.comp[0].dc_pred = 0;
            j.comp[1].dc_pred = 0;
            j.comp[2].dc_pred = 0;
            j.comp[3].dc_pred = 0;
            rst_todo   = j.restart_interval;

            scan_w = (ns == 1) ? scan_comp[0]->vis_blocks_w : j.mcu_w;
            scan_h = (ns == 1) ? scan_comp[0]->vis_blocks_h : j.mcu_h;
            total_units = scan_w * scan_h;

            /* A scan passes over each of its blocks once per coefficient in
             * [Ss, Se], and in a progressive file a scan header of a dozen
             * bytes can cover the whole image for almost no entropy data. A
             * conforming progression passes over each coefficient at most 14
             * times (1 + Al, Al <= 13), and encoders stay near 3, so the
             * budget of UDECODE_JPEG_MAX_PASSES passes keeps a stream of such
             * headers from replaying the image thousands of times. */
            scan_blocks = (uint64_t)total_units * (ns == 1 ? 1u : mcu_blocks);
            j.work += scan_blocks * (uint64_t)(se - ss + 1u);
            if (j.work > j.work_max) { status = UDECODE_ERR_LIMITS; goto fail; }

            for (my = 0; my < scan_h; my++) {
                for (mx = 0; mx < scan_w; mx++) {
                    for (i = 0; i < (int)ns; i++) {
                        jpeg_comp_t *c = scan_comp[i];
                        uint8_t vs = (ns == 1) ? 1u : c->v_samp;
                        uint8_t hs = (ns == 1) ? 1u : c->h_samp;
                        uint8_t vy, hx;
                        for (vy = 0; vy < vs; vy++) {
                            for (hx = 0; hx < hs; hx++) {
                                uint32_t bx = mx * hs + hx;
                                uint32_t by = my * vs + vy;
                                size_t stride = (size_t)c->blocks_w * 8u;
                                int16_t *block = seq_block;
                                if (j.progressive) {
                                    block = c->coeffs + ((size_t)by * c->blocks_w + bx) * 64u;
                                } else {
                                    memset(seq_block, 0, sizeof(seq_block));
                                }
                                status = jpeg_decode_block(&j, c, block, ss, se, ah, al);
                                if (status != UDECODE_OK) goto fail;
                                if (!j.progressive && bx < c->vis_blocks_w && by < c->vis_blocks_h) {
                                    jpeg_idct_block(seq_block, j.qtable[c->tq],
                                                    c->pixels + (size_t)by * 8u * stride + (size_t)bx * 8u,
                                                    stride);
                                }
                            }
                        }
                    }
                    unit_idx++;
                    if (j.restart_interval > 0 && unit_idx < total_units && --rst_todo == 0) {
                        jpeg_check_restart(&j);
                        rst_todo = j.restart_interval;
                    }
                }
            }
            for (i = 0; i < (int)ns; i++) {
                j.scanned = (uint8_t)(j.scanned | (1u << (unsigned)(scan_comp[i] - j.comp)));
            }
            has_sos = 1;
            /* sequential: done once every component has had its scan */
            if (!j.progressive && j.scanned == (1u << j.num_comp) - 1u) break;
        } else {
            j.pos = seg_end;
        }
    }

    if (!j.has_sof || !has_sos) { status = UDECODE_ERR_CORRUPT; goto fail; }
    /* EOI before every component of a sequential frame was scanned: libjpeg
     * outputs the frame with the unscanned component's coefficients all zero,
     * which the IDCT makes a flat 128, and Pillow decodes it so. */
    if (!j.progressive) {
        for (i = 0; i < j.num_comp; i++) {
            jpeg_comp_t *c = &j.comp[i];
            if (!(j.scanned & (1u << (unsigned)i))) {
                memset(c->pixels, 128, (size_t)c->blocks_w * (size_t)c->blocks_h * 64u);
            }
        }
    }

    if (j.progressive) {
        for (i = 0; i < j.num_comp; i++) {
            jpeg_comp_t *c = &j.comp[i];
            size_t stride = (size_t)c->blocks_w * 8u;
            uint32_t bx, by;
            if (!j.qtable_valid[c->tq]) { status = UDECODE_ERR_CORRUPT; goto fail; }
            for (by = 0; by < c->vis_blocks_h; by++) {
                for (bx = 0; bx < c->vis_blocks_w; bx++) {
                    const int16_t *block = c->coeffs + ((size_t)by * c->blocks_w + bx) * 64u;
                    uint8_t *dst = c->pixels + (size_t)by * 8u * stride + (size_t)bx * 8u;
                    jpeg_idct_block(block, j.qtable[c->tq], dst, stride);
                }
            }
            /* gone before the RGBA buffer arrives, to lower the peak */
            free(c->coeffs);
            c->coeffs = NULL;
        }
    }

    {
        /* Per component: an output row (2 * cw <= width + 1 for the 2:1
         * upsamplers) and the 2x2 upsampler's cw column sums. */
        size_t w = j.width, per_comp = (w + 1u) + w * sizeof(uint16_t);
        uint16_t *colsum[4];
        uint8_t *orow[4];
        uint32_t x, y;

        scratch = (uint8_t *)malloc(per_comp * j.num_comp);
        rgba    = (uint8_t *)malloc(w * (size_t)j.height * 4u);
        if (!scratch || !rgba) { status = UDECODE_ERR_NOMEM; goto fail; }
        for (i = 0; i < j.num_comp; i++) {
            colsum[i] = (uint16_t *)(void *)(scratch + w * sizeof(uint16_t) * (size_t)i);
            orow[i]   = scratch + w * sizeof(uint16_t) * j.num_comp + (w + 1u) * (size_t)i;
        }

        for (y = 0; y < j.height; y++) {
            const uint8_t *p[4] = {NULL, NULL, NULL, NULL};
            uint8_t *dst = rgba + (size_t)y * w * 4u;
            for (i = 0; i < j.num_comp; i++) {
                p[i] = jpeg_comp_row(&j, &j.comp[i], y, colsum[i], orow[i]);
            }
            for (x = 0; x < j.width; x++, dst += 4) {
                int32_t r = p[0][x], g = r, b = r;
                if (j.color == JPEG_RGB || j.color == JPEG_CMYK) {
                    g = p[1][x];
                    b = p[2][x];
                } else if (j.color != JPEG_GRAY) {
                    /* jdcolor.c's tables: Cr->R and Cb->B rounded to nearest,
                     * G one floor shift of the two scaled terms together */
                    int32_t y0 = r, cb = p[1][x] - 128, cr = p[2][x] - 128;
                    r = clamp_u8(y0 + ((91881 * cr + 32768) >> 16));
                    g = clamp_u8(y0 + ((-22554 * cb - 46802 * cr + 32768) >> 16));
                    b = clamp_u8(y0 + ((116130 * cb + 32768) >> 16));
                    if (j.color == JPEG_YCCK) { r = 255 - r; g = 255 - g; b = 255 - b; }
                }
                if (j.color == JPEG_CMYK || j.color == JPEG_YCCK) {
                    /* Pillow reads every CMYK JPEG as Adobe-inverted ink
                     * ("CMYK;I") and convert("RGB") is its cmyk2rgb:
                     * nk - nk * ink / 255 with its MULDIV255 rounding,
                     * where nk is the stored K and ink is 255 - stored. */
                    int32_t k = p[3][x];
                    r = jpeg_cmyk_to_rgb(r, k);
                    g = jpeg_cmyk_to_rgb(g, k);
                    b = jpeg_cmyk_to_rgb(b, k);
                }
                dst[0] = (uint8_t)r;
                dst[1] = (uint8_t)g;
                dst[2] = (uint8_t)b;
                dst[3] = 255;
            }
        }

        for (i = 0; i < 4; i++) {
            free(j.comp[i].coeffs);
            free(j.comp[i].pixels);
        }
        free(scratch);
        out->width       = j.width;
        out->height      = j.height;
        out->channels    = j.num_comp;
        out->format      = UDECODE_FMT_JPEG;
        out->orientation = j.orientation ? j.orientation : 1;
        out->rgba        = rgba;
        return UDECODE_OK;
    }

fail:
    for (i = 0; i < 4; i++) {
        free(j.comp[i].coeffs);
        free(j.comp[i].pixels);
    }
    free(scratch);
    free(rgba);
    return status;
}

udecode_status_t udecode_decode_ex(const uint8_t *data, size_t size, uint32_t max_pixels,
                                   udecode_image_t *out) {
    if (!out) return UDECODE_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    if (!data) return UDECODE_ERR_INVALID_ARG;
    if (max_pixels == 0 || max_pixels > UDECODE_MAX_PIXELS) max_pixels = UDECODE_MAX_PIXELS;
    switch (udecode_detect(data, size)) {
        case UDECODE_FMT_PNG:  return png_decode(data, size, max_pixels, out);
        case UDECODE_FMT_JPEG: return jpeg_decode(data, size, max_pixels, out);
        default:               return UDECODE_ERR_FORMAT;
    }
}

udecode_status_t udecode_decode(const uint8_t *data, size_t size, udecode_image_t *out) {
    return udecode_decode_ex(data, size, 0, out);
}
