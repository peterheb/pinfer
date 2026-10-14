/* The text half of image input: everything between "here are some pixels"
 * and "here are n rows for the pad tokens", except the encoder itself.
 *
 *   - reading pixels: binary PPM (P6) from a file or from memory, and an
 *     OpenAI image_url, which here is a data: URL and never a fetch;
 *   - turning them into rows: pn_vision_encode, or rows dumped for exactly
 *     these pixels when PN_IMAGE_EMBEDS says where (the test path);
 *   - the placeholder: a template renders one pad token per image, and the
 *     prompt is widened to n of them once the rows are known.
 *
 * What the rows then do - where they go in, and the positions an image
 * moves - is core/forward.c's ("images"), because it is the forward pass.
 */
#include "pinfer.h"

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

/* The largest image read at all. Far past any encoder's budget, so it only
 * bounds what a malformed header can make this allocate. */
#define PN_IMAGE_MAX_PIXELS (64u << 20)

int pn_image_parse_ppm(const uint8_t *buf, size_t len, uint8_t **rgb,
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
    if (!*w || !*h || (uint64_t)*w * *h > PN_IMAGE_MAX_PIXELS) {
        *why = "PPM is empty or over 64 Mpixel";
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

int pn_image_read_ppm(const char *path, uint8_t **rgb, uint32_t *w, uint32_t *h) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "pinfer: cannot open %s\n", path); return -1; }
    uint8_t *buf = NULL;
    size_t n = 0, cap = 0;
    for (;;) {
        if (n == cap && !(buf = realloc(buf, cap = cap ? 2 * cap : 1 << 20))) {
            fclose(f);
            return -1;
        }
        size_t got = fread(buf + n, 1, cap - n, f);
        if (!got) break;
        n += got;
    }
    fclose(f);
    const char *why = "";
    int r = pn_image_parse_ppm(buf, n, rgb, w, h, &why);
    if (r) fprintf(stderr, "pinfer: %s: %s\n", path, why);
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

int pn_image_from_url(const char *url, uint8_t **rgb, uint32_t *w, uint32_t *h,
                      char *why, size_t why_n) {
    static const char want[] = "image/x-portable-pixmap";
    *rgb = NULL;
    if (strncmp(url, "data:", 5)) {
        snprintf(why, why_n, "image_url must be a data: URL (data:%s;base64,...); "
                             "this server fetches nothing", want);
        return -1;
    }
    const char *type = url + 5, *comma = strchr(type, ','), *semi = strchr(type, ';');
    size_t tn = (size_t)((semi && (!comma || semi < comma) ? semi : comma ? comma : type) - type);
    if (tn != sizeof want - 1 || strncmp(type, want, tn)) {
        snprintf(why, why_n, "image type %.*s is not read here: send binary PPM (P6) "
                             "as data:%s;base64,... (the page at / converts any picture "
                             "the browser can show)", (int)(tn > 40 ? 40 : tn), type, want);
        return -1;
    }
    if (!comma || !semi || semi > comma || strncmp(comma - 7, ";base64", 7)) {
        snprintf(why, why_n, "image_url: a PPM data URL must be base64 (data:%s;base64,...)", want);
        return -1;
    }
    size_t n;
    uint8_t *bytes = b64_decode(comma + 1, &n);
    if (!bytes) { snprintf(why, why_n, "image_url: the base64 does not decode"); return -1; }
    const char *bad = "";
    int r = pn_image_parse_ppm(bytes, n, rgb, w, h, &bad);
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

/* "PNIE", version 1, n, gh, gw, hidden, digest, then n * hidden float32,
 * little-endian (tests/visionref.py). */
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
    uint8_t hd[32];
    int ok = fread(hd, 1, sizeof hd, f) == sizeof hd && !memcmp(hd, "PNIE", 4) && u32_at(hd + 4) == 1;
    uint32_t n = ok ? (uint32_t)u32_at(hd + 8) : 0, gh = ok ? (uint32_t)u32_at(hd + 12) : 0;
    uint32_t gw = ok ? (uint32_t)u32_at(hd + 16) : 0, hid = ok ? (uint32_t)u32_at(hd + 20) : 0;
    if (!ok || !n || n != gh * gw || hid != m->hidden) {
        fclose(f);
        snprintf(why, why_n, "%s: not rows of width %u for a merged grid", path, m->hidden);
        return -1;
    }
    out->rows = pn_alloc((size_t)n * hid * sizeof(float));
    ok = fread(out->rows, sizeof(float), (size_t)n * hid, f) == (size_t)n * hid;
    fclose(f);
    if (!ok) {
        free(out->rows);
        out->rows = NULL;
        snprintf(why, why_n, "%s: cut short", path);
        return -1;
    }
    out->n = n; out->gh = gh; out->gw = gw; out->digest = d;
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
