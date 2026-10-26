/* The text half of image input: everything between "here are some pixels"
 * and "here are n rows for the pad tokens", except the encoder itself.
 *
 *   - reading pixels: a JPEG, a PNG or a binary PPM (P6), from a file or
 *     from memory, and an OpenAI image_url, which here is a data: URL and
 *     never a fetch. JPEG and PNG are decoded by udecode (vendor/udecode),
 *     and what comes out is turned upright and made opaque the way the
 *     model's own processor would see it;
 *   - turning them into rows: pn_vision_encode, or rows dumped for exactly
 *     these pixels when PN_IMAGE_EMBEDS says where (the test path);
 *   - the placeholder: a template renders one pad token per image, and the
 *     prompt is widened to n of them once the rows are known.
 *
 * What the rows then do - where they go in, and the positions an image
 * moves - is core/forward.c's ("images"), because it is the forward pass.
 */
#include "pinfer.h"
#include "os.h"
#include "../vendor/udecode/udecode.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int pn_model_image_tokens(const pn_model *m) { return m->img_pad >= 0; }

/* ------------------------------------------------------------------ PPM -- */

/* Netpbm's header: whitespace-separated decimal fields, and a '#' comment
 * anywhere whitespace may go, running to the end of its line. */
static int ppm_field(const uint8_t *b, size_t len, size_t *i, uint32_t *out) {
    for (;;) {
        while (*i < len && (b[*i] == ' ' || b[*i] == '\t' || b[*i] == '\n'
                            || b[*i] == '\r' || b[*i] == '\v' || b[*i] == '\f')) (*i)++;
        if (*i < len && b[*i] == '#') {
            while (*i < len && b[*i] != '\n') (*i)++;
            continue;
        }
        break;
    }
    uint64_t v = 0;
    size_t s = *i;
    while (*i < len && b[*i] >= '0' && b[*i] <= '9' && v < 1u << 24) v = v * 10 + (b[(*i)++] - '0');
    if (*i == s) return -1;
    *out = (uint32_t)v;
    return 0;
}

/* PPM is raw, so it is held to the pixel cap like the others (the caps,
 * below) and what it costs is the size of the file itself. */
static int parse_ppm(const uint8_t *buf, size_t len, uint32_t max_pixels, uint8_t **rgb,
                     uint32_t *w, uint32_t *h, const char **why) {
    size_t i = 2;
    uint32_t mx;
    *rgb = NULL;
    if (len < 2 || buf[0] != 'P' || buf[1] != '6') {
        *why = len >= 2 && buf[0] == 'P' && buf[1] == '3'
             ? "ASCII PPM (P3); write binary PPM (P6)" : "not a binary PPM (P6)";
        return -1;
    }
    if (ppm_field(buf, len, &i, w) || ppm_field(buf, len, &i, h) || ppm_field(buf, len, &i, &mx)) {
        *why = "PPM header is cut short";
        return -1;
    }
    if (!*w || !*h || (uint64_t)*w * *h > max_pixels) {
        *why = "PPM is empty or bigger than this machine reads";
        return -1;
    }
    /* two bytes a sample past 255, which nothing that writes PPM for a
     * picture does, so it is refused rather than read wrong */
    if (!mx || mx > 255) { *why = "PPM maxval must be 1..255"; return -1; }
    i++;                                  /* the one whitespace byte before the data */
    size_t n = (size_t)*w * *h * 3;
    if (i > len || len - i < n) { *why = "PPM pixel data is cut short"; return -1; }
    *rgb = malloc(n);
    if (!*rgb) { *why = "out of memory"; return -1; }
    if (mx == 255) memcpy(*rgb, buf + i, n);
    else for (size_t k = 0; k < n; k++) {
        uint32_t v = buf[i + k] > mx ? mx : buf[i + k];
        (*rgb)[k] = (uint8_t)((v * 255u + mx / 2) / mx);
    }
    return 0;
}

/* ------------------------------------------------------- JPEG and PNG -- */

/* udecode (vendor/udecode) hands back RGBA as the file stores it. What the
 * model's processor is shown is transformers' load_image: PIL's
 * ImageOps.exif_transpose, then convert("RGB"). Both happen here, in one
 * pass from RGBA into RGB.
 *
 * Orientation. A phone writes the sensor's rows and an EXIF tag saying how
 * to turn them, and exif_transpose turns them: 2 mirrors, 3 turns half way,
 * 4 flips, 5 transposes, 6 turns a quarter clockwise, 7 transposes across
 * the other diagonal, 8 turns a quarter anticlockwise. Each is a walk over
 * the source: output pixel (x, y) is source pixel base + x*dx + y*dy, and
 * 5-8 swap the sides. tests/imagecheck.py holds all eight to Pillow.
 *
 * Alpha. convert("RGB") drops it and keeps whatever colour sits under a
 * transparent pixel, which in a logo or an exported diagram is usually
 * black: the model would be shown a black square where every viewer and
 * browser shows the picture on a light page. So a pixel is laid on white
 * instead, c*a/255 + 255*(1 - a/255) to the nearest integer, which is
 * (c*a + 255*(255 - a) + 127) / 255 in integers: exact, because 255 is odd
 * and the true quotient never lands on a half. It is also bit for bit what
 * Pillow's paste(im, mask=alpha) and alpha_composite onto white give
 * (tests/imagecheck.py checks all 65536 pairs of c and a), and an opaque
 * pixel comes out as it went in. This is the one place pinfer departs from
 * transformers on purpose, and only for a file with real alpha: a PNG with
 * an alpha channel or a tRNS chunk. JPEG has none. */
static void upright_rgb(const uint8_t *rgba, uint32_t w, uint32_t h, int orientation,
                        uint8_t *rgb, uint32_t *ow, uint32_t *oh) {
    const ptrdiff_t W = w, H = h;
    const struct { ptrdiff_t base, dx, dy; } walk[9] = {
        [1] = { 0,               1,  W }, [2] = { W - 1,            -1,  W },
        [3] = { W * H - 1,      -1, -W }, [4] = { (H - 1) * W,       1, -W },
        [5] = { 0,               W,  1 }, [6] = { (H - 1) * W,      -W,  1 },
        [7] = { H * W - 1,      -W, -1 }, [8] = { W - 1,             W, -1 },
    };
    if (orientation < 1 || orientation > 8) orientation = 1;
    *ow = orientation >= 5 ? h : w;
    *oh = orientation >= 5 ? w : h;
    const ptrdiff_t dx = 4 * walk[orientation].dx;
    for (uint32_t y = 0; y < *oh; y++) {
        const uint8_t *s = rgba + 4 * (walk[orientation].base + (ptrdiff_t)y * walk[orientation].dy);
        uint8_t *d = rgb + (size_t)y * *ow * 3;
        for (uint32_t x = 0; x < *ow; x++, s += dx, d += 3) {
            uint32_t a = s[3];
            for (int c = 0; c < 3; c++)
                d[c] = a == 255 ? s[c] : (uint8_t)((s[c] * a + 255 * (255 - a) + 127) / 255);
        }
    }
}

/* What a refused file is, said so the person holding it knows what to do. */
static void decode_why(udecode_status_t st, int fmt, uint32_t max_pixels, char *why, size_t n) {
    const char *kind = fmt == UDECODE_FMT_PNG ? "PNG" : "JPEG";
    if (st == UDECODE_ERR_UNSUPPORTED)
        snprintf(why, n, fmt == UDECODE_FMT_JPEG
                 ? "a kind of JPEG this decoder does not read (arithmetic-coded, 12-bit, "
                   "lossless, or uneven chroma sampling): save it again as an ordinary JPEG"
                 : "a kind of PNG this decoder does not read: save it again");
    else if (st == UDECODE_ERR_LIMITS)
        snprintf(why, n, "the %s is bigger than this machine decodes: %.1f Mpixel and %u "
                         "pixels a side at most, and no more data than that many pixels need",
                 kind, max_pixels / 1e6, UDECODE_MAX_DIMENSION);
    else if (st == UDECODE_ERR_NOMEM)
        snprintf(why, n, "out of memory decoding the %s", kind);
    else
        snprintf(why, n, "the %s is damaged or cut short", kind);
}

/* The formats a browser shows that this reads none of, named in the
 * refusal, so "convert it" says from what. */
static const char *other_format(const uint8_t *b, size_t n) {
    if (n >= 12 && !memcmp(b, "RIFF", 4) && !memcmp(b + 8, "WEBP", 4)) return "a WebP";
    if (n >= 6 && !memcmp(b, "GIF8", 4)) return "a GIF";
    if (n >= 2 && b[0] == 'B' && b[1] == 'M') return "a BMP";
    if (n >= 12 && !memcmp(b + 4, "ftyp", 4))
        return !memcmp(b + 8, "avif", 4) || !memcmp(b + 8, "avis", 4) ? "an AVIF" : "a HEIC";
    if (n >= 4 && (!memcmp(b, "II*\0", 4) || !memcmp(b, "MM\0*", 4))) return "a TIFF";
    return "not an image file this reads";
}

int pn_image_decode(const uint8_t *buf, size_t len, uint32_t max_pixels, uint8_t **rgb,
                    uint32_t *w, uint32_t *h, char *why, size_t why_n) {
    *rgb = NULL;
    if (len >= 2 && buf[0] == 'P' && (buf[1] == '6' || buf[1] == '3')) {
        const char *bad = "";
        if (!parse_ppm(buf, len, max_pixels, rgb, w, h, &bad)) return 0;
        snprintf(why, why_n, "%s", bad);
        return -1;
    }
    int fmt = udecode_detect(buf, len);
    if (fmt == UDECODE_FMT_UNKNOWN) {
        snprintf(why, why_n, "%s: convert it to a JPEG, a PNG or a binary PPM (P6)",
                 other_format(buf, len));
        return -1;
    }
    udecode_image_t img;
    udecode_status_t st = udecode_decode_ex(buf, len, max_pixels, &img);
    if (st != UDECODE_OK) { decode_why(st, fmt, max_pixels, why, why_n); return -1; }
    *rgb = malloc((size_t)img.width * img.height * 3);
    if (*rgb) upright_rgb(img.rgba, img.width, img.height, img.orientation, *rgb, w, h);
    else snprintf(why, why_n, "out of memory");
    udecode_free(&img);
    return *rgb ? 0 : -1;
}

/* ------------------------------------------------------------- the caps -- */

/* How big a picture this machine decodes, and how big a file it reads one
 * from. Neither is a flag: the board and udecode's measured costs decide
 * (tests/imagebench.py's files on pi5c, a Pi 5, and pi3, a Pi 3: JPEG at
 * udecode 5050167, 2026-10-15, PNG and Deflate at 5105b78, 2026-10-16;
 * README's Images section has the tables).
 *
 * Pixels are the memory. udecode holds at most UDECODE_MAX_BYTES_PER_PIXEL
 * (16) bytes a pixel of the cap it is given, checked before it allocates,
 * and the cap is the only thing that bounds it, because a few hundred bytes
 * of PNG or progressive JPEG can describe a picture of any size. So the cap
 * is a memory budget over 16, and the budget is half of what the system
 * could hand out as the model file was mapped (m->mem_avail) once the file -
 * mapped, and needed resident - is taken off. That figure was read before
 * the file's first page, so the file comes off it once on Linux and on
 * Windows alike, where a figure read after the prefault has lost the file
 * already (pinfer.h); with no model it is the figure now. The other half is
 * for what a decode holds beside its pixels (the file, in base64 and
 * decoded, and a PNG's copy of its IDAT), the encoder after it, and the
 * rest of the board. A 4 GB Pi 5 with the 0.8B loaded has 3.9 GB
 * available: the ceiling. A Pi 3 has 0.77 GB: the floor.
 *
 * The floor, 12 Mi-pixel: a phone's photo (4032 x 3024) reads on any board
 * that runs a vision model at all, because refusing one makes the model
 * useless there. A 3.9 MB one decodes in 0.37 s in 103 MB on the Pi 5 and
 * 1.42 s on the Pi 3. The slowest file at the floor is a progressive JPEG
 * of sixteen passes, 0.93 s on the Pi 5 and 6.1 s on the Pi 3, in 157 MB;
 * a 16-bit RGBA Adam7 PNG, Paeth-filtered throughout, takes 0.38 s and
 * 1.55 s in 161 MB. Where that is more than the board has to spare, the
 * model's pages are read back in afterwards; nothing is refused.
 *
 * The ceiling, 48 Mi-pixel (50.3 Mpixel, so a 50 Mpixel camera mode fits):
 * time. udecode's work grows with the cap whatever the file's size - 300 kB
 * of progressive JPEG make sixteen passes over 48 Mi-pixels - and the server
 * answers nothing else while it decodes. The slowest files there take
 * 3.2-3.7 s (300 kB of sixteen-pass JPEG) and 1.6 s (the 16-bit PNG,
 * 39 MB) on the Pi 5, in 338 and 615 MB: under twice the 2.4 s the
 * picture's encode and prefill take after it. */
#define PN_IMAGE_CAP_MIN (12u << 20)
#define PN_IMAGE_CAP_MAX (48u << 20)

uint32_t pn_image_max_pixels(const pn_model *m) {
    size_t avail = m ? m->mem_avail : pn_os_mem_available(), mapped = m ? m->map_size : 0;
    uint64_t px = avail > mapped ? (uint64_t)(avail - mapped) / 2 / UDECODE_MAX_BYTES_PER_PIXEL : 0;
    return px < PN_IMAGE_CAP_MIN ? PN_IMAGE_CAP_MIN : px > PN_IMAGE_CAP_MAX ? PN_IMAGE_CAP_MAX
                                                                           : (uint32_t)px;
}

/* The file: a byte a pixel of the cap, 12 MiB at the floor and 48 at the
 * ceiling. A phone's JPEG is 2-7 MB and a screenshot's PNG seldom past 5,
 * the PNG of a 12 Mpixel photograph 20 MB. What a file costs by its size
 * alone, past its pixels, is Deflate blocks that inflate to nothing; the
 * dearest are empty dynamic blocks, three tables built for every 92 bits,
 * at 0.090 us a byte on the Pi 5 and 0.34 on the Pi 3. So the worst file at
 * the cap takes 4.5 s on a Pi 5 at the ceiling and 4.3 s on a Pi 3 at the
 * floor - about what the worst pixels at the same cap take (3.2-3.7 s,
 * 6.1 s), and a fifth of what a prompt that fills a 4096-token
 * context takes to prefill (23 s, 231 s). Empty fixed-code blocks cost a
 * twelfth of that (0.007 us a byte on the Pi 5, 0.038 on the Pi 3; they
 * were 1.37 when udecode built their tables every block, which held this
 * cap at 12 MiB), IDAT past the end of the zlib stream 0.006, and a JPEG's
 * Huffman table defined over and over 0.001.
 * Memory: udecode's 16 bytes a pixel include a PNG's copy of its IDAT; the
 * request and its base64 decoded, 2.3 times the file, sit beside them in
 * the half of MemAvailable the pixel cap leaves. */
size_t pn_image_max_bytes(uint32_t max_pixels) { return max_pixels; }

/* None of that is about a PPM, which is its pixels: three bytes each, and
 * header room for a comment. */
static size_t file_limit(const uint8_t *b, size_t n, uint32_t max_pixels) {
    return n >= 2 && b[0] == 'P' && b[1] == '6' ? 3 * (size_t)max_pixels + 4096
                                                : pn_image_max_bytes(max_pixels);
}

int pn_image_read(const char *path, uint32_t max_pixels, uint8_t **rgb,
                  uint32_t *w, uint32_t *h, char *why, size_t why_n) {
    *rgb = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(why, why_n, "cannot open %s", path); return -1; }
    /* one byte past the cap, so a file over it is seen without reading it all */
    size_t limit = pn_image_max_bytes(max_pixels), n = 0, cap = 0;
    uint8_t *buf = NULL;
    int oom = 0;
    for (;;) {
        if (n == cap) {
            if (n > limit) break;
            size_t want = cap ? 2 * cap : 1 << 20;
            uint8_t *nb = realloc(buf, want > limit + 1 ? limit + 1 : want);
            if (!nb) { oom = 1; break; }
            buf = nb;
            cap = want > limit + 1 ? limit + 1 : want;
        }
        size_t got = fread(buf + n, 1, cap - n, f);
        if (!got) break;
        if (!n) limit = file_limit(buf, got, max_pixels);
        n += got;
    }
    fclose(f);
    char bad[240];
    int r = -1;
    if (n > limit) snprintf(bad, sizeof bad, "over the %.1f MB a picture's file may be here",
                            limit / 1e6);
    else if (oom) snprintf(bad, sizeof bad, "out of memory");
    else r = pn_image_decode(buf, n, max_pixels, rgb, w, h, bad, sizeof bad);
    if (r) snprintf(why, why_n, "%s: %s", path, bad);
    free(buf);
    return r;
}

/* ------------------------------------------------------------ data URLs -- */

static int b64_val(int ch) {
    if (ch >= 'A' && ch <= 'Z') return ch - 'A';
    if (ch >= 'a' && ch <= 'z') return ch - 'a' + 26;
    if (ch >= '0' && ch <= '9') return ch - '0' + 52;
    if (ch == '+' || ch == '-') return 62;          /* and the URL-safe spelling */
    if (ch == '/' || ch == '_') return 63;
    return -1;
}

/* Standard or URL-safe, padding optional, whitespace skipped: a data URL that
 * went through a line-wrapping encoder still decodes. */
static uint8_t *b64_decode(const char *s, size_t *out_n) {
    size_t len = strlen(s);
    uint8_t *out = malloc(len / 4 * 3 + 3);
    if (!out) return NULL;
    uint32_t acc = 0;
    int bits = 0;
    size_t n = 0;
    for (const char *p = s; *p && *p != '='; p++) {
        if (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') continue;
        int v = b64_val((unsigned char)*p);
        if (v < 0) { free(out); return NULL; }
        acc = (acc << 6) | (uint32_t)v;
        if ((bits += 6) >= 8) { bits -= 8; out[n++] = (uint8_t)(acc >> bits); }
    }
    *out_n = n;
    return out;
}

/* The media types a data URL may name. The bytes decide the format, as they
 * do for Pillow, so a PNG labelled image/jpeg still reads; the type only
 * turns away what is plainly something else, with a sentence that says so. */
static const char *const url_types[] = {
    "image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/x-portable-pixmap",
};

int pn_image_from_url(const char *url, uint32_t max_pixels, uint8_t **rgb,
                      uint32_t *w, uint32_t *h, char *why, size_t why_n) {
    *rgb = NULL;
    if (strncmp(url, "data:", 5)) {
        snprintf(why, why_n, "image_url must be a data: URL (data:image/jpeg;base64,...); "
                             "this server fetches nothing");
        return -1;
    }
    const char *type = url + 5, *comma = strchr(type, ','), *semi = strchr(type, ';');
    size_t tn = (size_t)((semi && (!comma || semi < comma) ? semi : comma ? comma : type) - type);
    int known = 0;
    for (size_t i = 0; i < sizeof url_types / sizeof *url_types; i++)
        known |= tn == strlen(url_types[i]) && !strncmp(type, url_types[i], tn);
    if (!known) {
        snprintf(why, why_n, "image type %.*s is not read here: send JPEG, PNG or binary PPM "
                             "(P6) as data:image/jpeg;base64,... (the page at / converts any "
                             "picture the browser can show)", (int)(tn > 40 ? 40 : tn), type);
        return -1;
    }
    if (!comma || !semi || semi > comma || strncmp(comma - 7, ";base64", 7)) {
        snprintf(why, why_n, "image_url: a data URL must be base64 (data:%.*s;base64,...)",
                 (int)tn, type);
        return -1;
    }
    size_t n, limit = 3 * (size_t)max_pixels + 4096;      /* the larger of the two */
    if (strlen(comma + 1) / 4 * 3 > limit + 3) {
        snprintf(why, why_n, "image_url: over the %.1f MB a picture's file may be here", limit / 1e6);
        return -1;
    }
    uint8_t *bytes = b64_decode(comma + 1, &n);
    if (!bytes) { snprintf(why, why_n, "image_url: the base64 does not decode"); return -1; }
    limit = file_limit(bytes, n, max_pixels);
    char bad[200];
    int r = n > limit ? (snprintf(bad, sizeof bad, "over the %.1f MB a picture's file may be here",
                                  limit / 1e6), -1)
                      : pn_image_decode(bytes, n, max_pixels, rgb, w, h, bad, sizeof bad);
    if (r) snprintf(why, why_n, "image_url: %s", bad);
    free(bytes);
    return r;
}

/* --------------------------------------------------------------- embed -- */

/* FNV-1a 64 over the width, the height (u32, little-endian) and the bytes:
 * the name tests/visionref.py dumps an image's rows under. */
static uint64_t pixels_fnv(const pn_image *img) {
    uint64_t x = 0xcbf29ce484222325ull;
    uint8_t wh[8];
    for (int i = 0; i < 4; i++) { wh[i] = (uint8_t)(img->w >> 8 * i); wh[4 + i] = (uint8_t)(img->h >> 8 * i); }
    for (int i = 0; i < 8; i++) { x ^= wh[i]; x *= 0x100000001b3ull; }
    size_t n = (size_t)img->w * img->h * 3;
    for (size_t i = 0; i < n; i++) { x ^= img->rgb[i]; x *= 0x100000001b3ull; }
    return x;
}

static int u32_at(const uint8_t *p) { return (int)(p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24); }

/* "PNIE", version, n, gh, gw, hidden, digest, then n * hidden float32,
 * little-endian (tests/visionref.py). Version 2 adds a u32 after the digest,
 * the DeepStack sets that follow the rows, each n * hidden more. */
static int read_dump(const pn_model *m, const char *dir, const pn_image *img,
                     pn_image_embeds *out, char *why, size_t why_n) {
    char path[4096];
    uint64_t d = pixels_fnv(img);
    snprintf(path, sizeof path, "%s/%016llx.emb", dir, (unsigned long long)d);
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(why, why_n, "PN_IMAGE_EMBEDS: no rows dumped for this %ux%u image (%016llx)",
                 img->w, img->h, (unsigned long long)d);
        return -1;
    }
    uint8_t hd[36];
    int ok = fread(hd, 1, 32, f) == 32 && !memcmp(hd, "PNIE", 4);
    uint32_t ver = ok ? (uint32_t)u32_at(hd + 4) : 0;
    ok = ok && (ver == 1 || (ver == 2 && fread(hd + 32, 1, 4, f) == 4));
    uint32_t n = ok ? (uint32_t)u32_at(hd + 8) : 0, gh = ok ? (uint32_t)u32_at(hd + 12) : 0;
    uint32_t gw = ok ? (uint32_t)u32_at(hd + 16) : 0, hid = ok ? (uint32_t)u32_at(hd + 20) : 0;
    uint32_t deep = ok && ver == 2 ? (uint32_t)u32_at(hd + 32) : 0;
    if (!ok || !n || (uint64_t)gh * gw != n || hid != m->hidden || deep != m->img_deep) {
        fclose(f);
        snprintf(why, why_n, "%s: not rows of width %u for a merged grid, with %u DeepStack "
                             "sets", path, m->hidden, m->img_deep);
        return -1;
    }
    /* n is the file's word, so it is held to what the file holds before
     * anything is allocated: a row and its DeepStack rows per token, the
     * division first (docs/MEMORY_SAFETY.md) */
    size_t per = pn_size_mul(pn_size_mul(1 + (size_t)deep, hid, "a dumped image token"),
                             sizeof(float), "a dumped image token");
    long at = ftell(f), end = -1;
    if (at >= 0 && !fseek(f, 0, SEEK_END)) end = ftell(f);
    if (end < at || fseek(f, at, SEEK_SET) || n > (size_t)(end - at) / per) {
        fclose(f);
        snprintf(why, why_n, "%s: cut short", path);
        return -1;
    }
    size_t values = pn_size_mul(n, hid, "dumped image rows");
    out->rows = pn_alloc(pn_size_mul(values, sizeof(float), "dumped image rows"));
    ok = fread(out->rows, sizeof(float), values, f) == values;
    if (ok && deep) {
        size_t dv = pn_size_mul(values, deep, "dumped DeepStack rows");
        out->deep = pn_alloc(pn_size_mul(dv, sizeof(float), "dumped DeepStack rows"));
        ok = fread(out->deep, sizeof(float), dv, f) == dv;
    }
    fclose(f);
    if (!ok) {
        free(out->rows);
        free(out->deep);
        out->rows = out->deep = NULL;
        snprintf(why, why_n, "%s: cut short", path);
        return -1;
    }
    out->n = n; out->gh = gh; out->gw = gw; out->digest = d; out->n_deep = deep;
    return 0;
}

int pn_image_embed(pn_model *m, const pn_image *img, pn_image_embeds *out,
                   char *why, size_t why_n) {
    memset(out, 0, sizeof *out);
    if (!pn_model_image_tokens(m) || !pn_model_has_vision(m)) {
        snprintf(why, why_n, "%s takes text only: images need a file converted with "
                             "its vision tower", m->hdr.name);
        return -1;
    }
    const char *dir = getenv("PN_IMAGE_EMBEDS");
    if (dir && *dir) return read_dump(m, dir, img, out, why, why_n);
    if (pn_vision_encode(m, img, out)) {
        snprintf(why, why_n, "the vision encoder could not take this %ux%u image",
                 img->w, img->h);
        return -1;
    }
    return 0;
}

/* --------------------------------------------------------- placeholder -- */

char *pn_image_marker(const pn_model *m) {
    if (m->img_pad < 0) return NULL;
    /* one piece at a time: pn_tok_piece may hand back the same buffer */
    const int32_t id[3] = { m->img_start, m->img_pad, m->img_end };
    char *s = NULL;
    size_t n = 0;
    for (int i = 0; i < 3; i++) {
        const char *p = pn_tok_piece(m->tok, id[i]);
        size_t k = p ? strlen(p) : 0;
        if (!(s = realloc(s, n + k + 1))) pn_die("out of memory");
        memcpy(s + n, p ? p : "", k);
        n += k;
        s[n] = 0;
    }
    return s;
}

int pn_image_expand(const pn_model *m, int32_t *toks, int n, int cap,
                    const pn_image_embeds *e, int n_img, uint32_t *at,
                    const char **why) {
    int pads = 0;
    long total = n;
    for (int i = 0; i < n; i++) pads += toks[i] == m->img_pad;
    /* A pad the images do not account for came from the text itself - the
     * tokenizer matches <|image_pad|> wherever it is written - and would
     * otherwise take some image's rows or none. */
    if (pads != n_img) {
        *why = pads > n_img ? "the prompt holds an image placeholder with no image for it"
                            : "an image has no placeholder in this template's prompt";
        return -1;
    }
    for (int i = 0; i < n_img; i++) total += (long)e[i].n - 1;
    if (total > cap) { *why = "the prompt and its images do not fit the context"; return -1; }
    /* back to front, so every token moves once and nothing is overwritten
     * before it has moved */
    int dst = (int)total, k = n_img;
    for (int src = n - 1; src >= 0; src--) {
        if (toks[src] != m->img_pad) { toks[--dst] = toks[src]; continue; }
        k--;
        for (uint32_t j = 0; j < e[k].n; j++) toks[--dst] = m->img_pad;
        at[k] = (uint32_t)dst;
    }
    return (int)total;
}
