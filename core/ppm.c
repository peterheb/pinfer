/* STAND-IN for the text half's core/image.c, to be deleted when the two
 * halves meet: binary PPM (P6) at maxval 255, read from a file, which is all
 * the encoder's own test (tests/visenc.c) needs. core/image.c reads PPM from
 * memory as well, for serve, and is the one definition after the merge; this
 * file defines the same pn_image_read_ppm, so the link says so if both are
 * left in. */
#include "pinfer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The next header token of a PPM: whitespace and # comments skipped. */
static int ppm_token(const uint8_t *p, size_t n, size_t *i, char *tok, size_t cap) {
    for (;;) {
        while (*i < n && (p[*i] == ' ' || p[*i] == '\t' || p[*i] == '\n'
                          || p[*i] == '\r' || p[*i] == '\v' || p[*i] == '\f'))
            (*i)++;
        if (*i < n && p[*i] == '#') {
            while (*i < n && p[*i] != '\n' && p[*i] != '\r') (*i)++;
            continue;
        }
        break;
    }
    size_t k = 0;
    while (*i < n && p[*i] > ' ' && p[*i] != '#') {
        if (k + 1 < cap) tok[k++] = (char)p[*i];
        (*i)++;
    }
    tok[k] = 0;
    return k > 0;
}

int pn_image_read_ppm(const char *path, uint8_t **rgb, uint32_t *w, uint32_t *h) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "pinfer: %s: cannot open\n", path); return -1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 2) { fclose(f); fprintf(stderr, "pinfer: %s: empty\n", path); return -1; }
    uint8_t *buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f); free(buf);
        fprintf(stderr, "pinfer: %s: cannot read\n", path);
        return -1;
    }
    fclose(f);
    size_t n = (size_t)sz, i = 0;
    char t[4][24];
    int ok = 1;
    for (int k = 0; k < 4 && ok; k++) ok = ppm_token(buf, n, &i, t[k], sizeof t[k]);
    if (!ok || strcmp(t[0], "P6")) {
        int png = n >= 4 && !memcmp(buf, "\x89PNG", 4);
        int jpg = n >= 3 && buf[0] == 0xFF && buf[1] == 0xD8 && buf[2] == 0xFF;
        fprintf(stderr, "pinfer: %s: %s; this build reads binary PPM (P6) only. "
                "Convert it first, e.g. `convert in.%s out.ppm` (ImageMagick) or "
                "`%s`\n", path,
                png ? "a PNG" : jpg ? "a JPEG" : !strcmp(t[0], "P3") ? "an ASCII PPM (P3)"
                : "not a binary PPM", png ? "png" : "jpg",
                png ? "pngtopnm in.png > out.ppm" : "djpeg -pnm in.jpg > out.ppm");
        free(buf);
        return -1;
    }
    char *e1, *e2, *e3;
    unsigned long W = strtoul(t[1], &e1, 10), H = strtoul(t[2], &e2, 10),
                  M = strtoul(t[3], &e3, 10);
    if (*e1 || *e2 || *e3 || !W || !H) {
        fprintf(stderr, "pinfer: %s: a malformed PPM header\n", path);
        free(buf);
        return -1;
    }
    if (M != 255) {
        fprintf(stderr, "pinfer: %s: maxval %lu; this build reads 8-bit PPM (maxval 255) "
                "only\n", path, M);
        free(buf);
        return -1;
    }
    if (W > 65535 || H > 65535 || (uint64_t)W * H > (1u << 28)) {
        fprintf(stderr, "pinfer: %s: %lux%lu is past the 268 Mpixel this reads\n",
                path, W, H);
        free(buf);
        return -1;
    }
    i++;                                   /* the one whitespace byte */
    size_t need = (size_t)W * H * 3;
    if (i > n || n - i < need) {
        fprintf(stderr, "pinfer: %s: %lux%lu wants %zu bytes of pixels, the file "
                "has %zu\n", path, W, H, need, i > n ? 0 : n - i);
        free(buf);
        return -1;
    }
    uint8_t *px = malloc(need);
    if (!px) { free(buf); fprintf(stderr, "pinfer: %s: out of memory\n", path); return -1; }
    memcpy(px, buf + i, need);
    free(buf);
    *rgb = px;
    *w = (uint32_t)W;
    *h = (uint32_t)H;
    return 0;
}

