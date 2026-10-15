/* One picture through the engine's reader, and optionally its resize, for
 * tests/imagecheck.py to hold against Pillow and transformers.
 *
 *     ./tests/imagecheck in.jpg out.ppm [--smart MIN MAX FACTOR] [--max-pixels N]
 *                        [--runs R]
 *
 * Reads `in` (JPEG, PNG or PPM) the way --image and an image_url are read -
 * upright, laid on white - and writes the RGB to out.ppm. With --smart, it
 * writes instead what the encoder would be handed: transformers'
 * smart_resize to a multiple of FACTOR between MIN and MAX pixels, then the
 * Pillow-exact bicubic of core/resize.c. One line on stdout, "W H" and, with
 * --smart, the digest the prefix cache would key on. --max-pixels stands in
 * for the board's cap (pn_image_max_pixels), to see a refusal; a picture
 * that is refused is its reason on stderr and exit status 1. --runs R reads
 * the file once and decodes it from memory R times (tests/imagebench.py),
 * printing the best decode's time, the file's read left out.
 */
#include "pinfer.h"
#include "vision.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s in out.ppm [--smart MIN MAX FACTOR] [--max-pixels N]\n",
                argv[0]);
        return 2;
    }
    uint64_t lo = 0, hi = 0;
    uint32_t factor = 0, cap = pn_image_max_pixels(NULL);
    int runs = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--smart") && i + 3 < argc) {
            lo = strtoull(argv[i + 1], NULL, 10);
            hi = strtoull(argv[i + 2], NULL, 10);
            factor = (uint32_t)atoi(argv[i + 3]);
            i += 3;
        } else if (!strcmp(argv[i], "--max-pixels") && i + 1 < argc) {
            cap = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (!strcmp(argv[i], "--runs") && i + 1 < argc) {
            runs = atoi(argv[++i]);
        } else {
            fprintf(stderr, "imagecheck: what is %s?\n", argv[i]);
            return 2;
        }
    }
    uint8_t *rgb;
    uint32_t w, h;
    char why[400];
    if (runs > 0) {
        FILE *f = fopen(argv[1], "rb");
        if (!f) { fprintf(stderr, "imagecheck: cannot open %s\n", argv[1]); return 1; }
        fseek(f, 0, SEEK_END);
        long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        uint8_t *buf = malloc(n > 0 ? (size_t)n : 1);
        if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) return 1;
        fclose(f);
        double best = 1e30;
        for (int r = 0; r < runs; r++) {
            double t0 = pn_time_ms();
            if (pn_image_decode(buf, (size_t)n, cap, &rgb, &w, &h, why, sizeof why)) {
                fprintf(stderr, "%s\n", why);
                return 1;
            }
            double t = pn_time_ms() - t0;
            if (t < best) best = t;
            free(rgb);
        }
        free(buf);
        printf("%u %u %.1f ms\n", w, h, best);
        return 0;
    }
    if (pn_image_read(argv[1], cap, &rgb, &w, &h, why, sizeof why)) {
        fprintf(stderr, "%s\n", why);
        return 1;
    }
    uint64_t digest = 0;
    if (factor) {
        uint32_t ow, oh;
        if (pn_smart_resize(h, w, factor, lo, hi, &oh, &ow)) return 1;
        uint8_t *small = malloc((size_t)ow * oh * 3);
        if (!small) return 1;
        pn_image_resize(rgb, w, h, small, ow, oh);
        digest = pn_image_digest(small, ow, oh);
        free(rgb);
        rgb = small; w = ow; h = oh;
    }
    FILE *f = fopen(argv[2], "wb");
    if (!f) { fprintf(stderr, "imagecheck: cannot write %s\n", argv[2]); return 1; }
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    fwrite(rgb, 3, (size_t)w * h, f);
    fclose(f);
    if (factor) printf("%u %u %016llx\n", w, h, (unsigned long long)digest);
    else printf("%u %u\n", w, h);
    free(rgb);
    return 0;
}
