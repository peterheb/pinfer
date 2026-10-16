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
/* SPDX-License-Identifier: Apache-2.0 OR MIT */

#ifndef UDECODE_H
#define UDECODE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Output is the same bits on every platform and compiler: decoding uses only
 * integer arithmetic (no float anywhere), and relies only on two's complement
 * and an arithmetic right shift of negative values, which every supported
 * compiler provides. There is no mutable static state, so threads may decode
 * concurrently.
 *
 * Pixels match Pillow (libjpeg-turbo with its defaults: ISLOW IDCT, fancy
 * upsampling) bit for bit, PNG and JPEG alike, with these exceptions:
 *   - a progressive JPEG whose scans leave coefficients incomplete, which
 *     libjpeg would smooth (block smoothing);
 *   - a 16-bit grayscale PNG, whose high byte udecode keeps (libpng's
 *     png_set_strip_16), where Pillow's I;16 -> RGB clips at 255;
 *   - corrupt or truncated files, which have no single reference.
 */

/*
 * Maximum image dimensions and total pixel count to prevent integer overflows
 * and excessive allocations on untrusted/fuzzed inputs.
 */
#ifndef UDECODE_MAX_DIMENSION
#define UDECODE_MAX_DIMENSION 16384u
#endif

#ifndef UDECODE_MAX_PIXELS
#define UDECODE_MAX_PIXELS (16384u * 4096u) /* 64 Megapixels (~256 MB RGBA) */
#endif

/*
 * JPEG decode work cap, in passes over every coefficient of the frame. A
 * sequential file makes one; a conforming progressive file at most 14, and
 * real encoders about 3. Bounds the CPU a progressive file of many cheap
 * scans can demand to a small multiple of an ordinary decode.
 */
#ifndef UDECODE_JPEG_MAX_PASSES
#define UDECODE_JPEG_MAX_PASSES 16u
#endif

/*
 * Upper bound on live decoder heap payload while decoding, in bytes per pixel
 * of the cap. This counts the sizes requested from malloc/realloc/calloc: the
 * returned 4-byte-per-pixel image, the JPEG upsampling scratch, and the copy
 * PNG holds of the concatenated IDAT payload. The caller's input buffer,
 * allocator metadata, and stack use are outside the arithmetic, so leave
 * suitable process-level headroom. The bound is checked against max_pixels
 * before any plane is allocated, so an image whose working set dwarfs
 * width * height is refused (UDECODE_ERR_LIMITS) rather than let past the
 * caller's budget: a tall narrow or wide short JPEG whose MCU-padded planes or
 * scratch balloon, or a PNG carrying more IDAT than its pixels can justify. The
 * worst real geometry is a 4-component progressive JPEG at about 12 (three
 * sample planes held as coefficients); a PNG's pixel data stays near 13 (16-bit
 * samples plus a filter byte beside the output), the IDAT copy counted on top,
 * and the default 16 leaves headroom for typical compressed data. A dense
 * 16-bit PNG can therefore require a max_pixels cap above width * height even
 * though its actual pixel count fits.
 */
#ifndef UDECODE_MAX_BYTES_PER_PIXEL
#define UDECODE_MAX_BYTES_PER_PIXEL 16u
#endif

typedef enum {
    UDECODE_OK = 0,
    UDECODE_ERR_INVALID_ARG,
    UDECODE_ERR_FORMAT,
    UDECODE_ERR_UNSUPPORTED,
    UDECODE_ERR_CORRUPT,
    UDECODE_ERR_LIMITS,
    UDECODE_ERR_NOMEM
} udecode_status_t;

typedef enum {
    UDECODE_FMT_UNKNOWN = 0,
    UDECODE_FMT_PNG     = 1,
    UDECODE_FMT_JPEG    = 2
} udecode_format_t;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint8_t  channels; /* Source channels: 1 gray, 2 gray+alpha, 3 RGB, 4 RGBA (PNG)
                          or CMYK/YCCK (JPEG, which never has alpha). A PNG's tRNS
                          counts as an alpha channel. */
    uint8_t  format;   /* udecode_format_t */
    uint8_t  orientation; /* EXIF orientation (1..8), from a JPEG's Exif APP1 or
                             a PNG's eXIf chunk, NOT applied: rgba is the image
                             as stored. Rotate as Pillow's exif_transpose does
                             to see it upright. 1 when there is none or it does
                             not parse. */
    uint8_t  *rgba;    /* Newly allocated width * height * 4 buffer (R,G,B,A, 8-bit,
                          alpha not premultiplied) */
} udecode_image_t;

/* Detect image format from header bytes without decoding. To accept only
 * one format, check this before decoding. */
udecode_format_t udecode_detect(const uint8_t *data, size_t size);

/*
 * Decode a PNG or JPEG (detected from its first bytes) into 8-bit RGBA.
 *
 * `max_pixels` caps width * height for this call: 0, or anything above
 * UDECODE_MAX_PIXELS, means UDECODE_MAX_PIXELS. Bigger images fail with
 * UDECODE_ERR_LIMITS before any pixel buffer is allocated. The cap is what
 * bounds memory, because a few hundred bytes of PNG or progressive JPEG can
 * describe an image of any size: while decoding, udecode requests at most
 * UDECODE_MAX_BYTES_PER_PIXEL (16) live heap bytes per pixel of the cap,
 * enforced before any plane is allocated, and returns 4. Most images need 5-8
 * bytes a pixel; the bound is reached by a 4-component progressive JPEG, by
 * the MCU padding of narrow, heavily subsampled frames, and by a PNG whose
 * IDAT copy and scanlines together outweigh its pixels. A caller reserving B
 * bytes for decoder heap payload can pass max_pixels = B / 16. The caller's
 * input, allocator metadata, and stack sit outside this bound, so cap input size
 * and leave process-level headroom (see README.md).
 *
 * On any failure *out is zeroed (when out is not NULL), so udecode_free(out)
 * is always safe to call.
 */
udecode_status_t udecode_decode_ex(const uint8_t *data, size_t size, uint32_t max_pixels,
                                   udecode_image_t *out);

/* udecode_decode_ex with max_pixels = UDECODE_MAX_PIXELS. */
udecode_status_t udecode_decode(const uint8_t *data, size_t size, udecode_image_t *out);

/* Free pixel memory allocated inside a udecode_image_t, and zero it. */
void udecode_free(udecode_image_t *img);

/* Return a human-readable string for a status code. */
const char *udecode_status_str(udecode_status_t status);

#ifdef __cplusplus
}
#endif

#endif /* UDECODE_H */
