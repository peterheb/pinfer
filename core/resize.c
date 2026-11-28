/* The resize every image encoder starts with, the grid it resizes to - from
 * the size the picture is read at, its own or a small page's enlarged - and
 * the digest a prefix cache keys the result by.
 *
 * The resize is Pillow's bicubic (Image.resize(..., BICUBIC)), written out,
 * because the encoders this tree runs were trained behind processors that
 * resize with it, and the engine cannot carry PIL; and its bilinear, the
 * same convolution with a narrower kernel, for the processors that resize
 * with that (LFM2.5-VL's 450M and 1.6B). It is a separable
 * convolution, columns then rows, whose kernel widens with the downscale so a
 * shrink is antialiased; the weights are computed in double, normalized and
 * rounded to 22-bit integers, and everything after that is integer
 * arithmetic, each pass rounding and clipping to uint8. Against Pillow 12.3
 * the numpy copy of it (tools/pinfer_tools/ref_qwen35_vision.py) is byte for
 * byte on forty random sizes and five real images, and tests/visionenc.py
 * holds this file to that copy byte for byte.
 *
 * Byte for byte needs the weights to be the same doubles, and they are the
 * same expressions in the same order as Pillow's and numpy's - except that a
 * compiler may fuse a multiply and an add into one FMA, which rounds once
 * where they round twice. The Makefile builds this file with
 * -ffp-contract=off for that reason alone; nothing here is hot enough for it
 * to cost anything measurable.
 */
#include "pinfer.h"
#include "vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------- the grid -- */

/* The size a picture is read at (pinfer.h). Enlarged, its long side L is
 * long * scale or the edge, whichever is less, and its short side short * L
 * / long to the nearest pixel, a half going up, as Math.round takes it on
 * the web page (examples/web/common.js, readSize). Below the edge that is
 * short * scale exactly. At the edge, a page task's 2048, no half arises:
 * short * 2048 / long is a half only where long is a multiple of 4096, and
 * here long is under 2048. */
void pn_image_read_size(const pn_image *img, uint32_t *w, uint32_t *h) {
    uint32_t lo = img->w < img->h ? img->w : img->h, hi = img->w < img->h ? img->h : img->w;
    *w = img->w;
    *h = img->h;
    if (!lo || hi >= img->edge || img->scale < 2) return;
    uint64_t L = (uint64_t)hi * img->scale < img->edge ? (uint64_t)hi * img->scale : img->edge;
    uint64_t q = lo * L;
    uint32_t s = (uint32_t)(q / hi + (2 * (q % hi) >= hi));
    if (img->w >= img->h) { *w = (uint32_t)L; *h = s; }
    else                  { *w = s; *h = (uint32_t)L; }
}

/* Python's round(n / d), half to even, for the integers it is called on. */
uint64_t pn_round_half_even(uint64_t n, uint64_t d) {
    uint64_t q = n / d, r = n % d;
    if (2 * r > d || (2 * r == d && (q & 1))) q++;
    return q;
}

int pn_smart_resize(uint32_t h, uint32_t w, uint32_t factor, uint64_t min_pixels,
                    uint64_t max_pixels, uint32_t *oh, uint32_t *ow) {
    if (!h || !w) {
        fprintf(stderr, "pinfer: a %ux%u image has no pixels to encode\n", w, h);
        return -1;
    }
    uint32_t lo = h < w ? h : w, hi = h < w ? w : h;
    if ((uint64_t)hi > 200ull * lo) {
        fprintf(stderr, "pinfer: a %ux%u image is past the 200:1 aspect the encoder "
                "takes\n", w, h);
        return -1;
    }
    /* The same double expressions as transformers' smart_resize, in the same
     * order, so the grid is the one its processor would pick. */
    double f = (double)factor;
    double hb = (double)(pn_round_half_even(h, factor) * factor);
    double wb = (double)(pn_round_half_even(w, factor) * factor);
    double hw = (double)h * (double)w;
    if (hb * wb > (double)max_pixels) {
        double beta = sqrt(hw / (double)max_pixels);
        hb = floor((double)h / beta / f) * f;
        wb = floor((double)w / beta / f) * f;
        if (hb < f) hb = f;
        if (wb < f) wb = f;
    } else if (hb * wb < (double)min_pixels) {
        double beta = sqrt((double)min_pixels / hw);
        hb = ceil((double)h * beta / f) * f;
        wb = ceil((double)w * beta / f) * f;
    }
    *oh = (uint32_t)hb;
    *ow = (uint32_t)wb;
    return 0;
}

/* --------------------------------------------------------- the resize -- */

#define PN_RS_BITS 22      /* Pillow's PRECISION_BITS: 32 - 8 - 2 */

/* Pillow's bicubic_filter, a = -0.5, written the way it writes it. */
static double bicubic(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

/* Pillow's bilinear_filter: a triangle of support 1 (LFM2.5-VL's 450M and
 * 1.6B processors resize with it). */
static double bilinear(double x) {
    if (x < 0.0) x = -x;
    if (x < 1.0) return 1.0 - x;
    return 0.0;
}

/* One axis's taps: for output index i, input indices lo[i] .. lo[i]+n[i]-1
 * with weights k[i*ksize ..], 22-bit integers. Pillow's precompute_coeffs
 * and normalize_coeffs_8bpc. */
typedef struct { int *lo, *n; int32_t *k; int ksize; } rs_axis;

static rs_axis rs_coeffs(uint32_t in, uint32_t out, int filter) {
    rs_axis a;
    double (*fn)(double) = filter == PN_RESIZE_BILINEAR ? bilinear : bicubic;
    double scale = (double)in / out;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    double support = (filter == PN_RESIZE_BILINEAR ? 1.0 : 2.0) * filterscale;
    a.ksize = (int)ceil(support) * 2 + 1;
    a.lo = pn_alloc(out * sizeof(int));
    a.n  = pn_alloc(out * sizeof(int));
    a.k  = pn_alloc((size_t)out * a.ksize * sizeof(int32_t));
    double *k = pn_alloc((size_t)a.ksize * sizeof(double));
    for (uint32_t xx = 0; xx < out; xx++) {
        double center = (xx + 0.5) * scale;
        double ww = 0.0, ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > (int)in) xmax = (int)in;
        xmax -= xmin;
        for (int x = 0; x < xmax; x++) {
            double wt = fn((x + xmin - center + 0.5) * ss);
            k[x] = wt;
            ww += wt;
        }
        int32_t *kk = a.k + (size_t)xx * a.ksize;
        for (int x = 0; x < xmax; x++) {
            if (ww != 0.0) k[x] /= ww;
            kk[x] = k[x] < 0 ? (int32_t)(-0.5 + k[x] * (1 << PN_RS_BITS))
                             : (int32_t)(0.5 + k[x] * (1 << PN_RS_BITS));
        }
        a.lo[xx] = xmin;
        a.n[xx] = xmax;
    }
    free(k);
    return a;
}

static void rs_free(rs_axis *a) { free(a->lo); free(a->n); free(a->k); }

static uint8_t clip8(int64_t acc) {
    acc >>= PN_RS_BITS;
    return (uint8_t)(acc < 0 ? 0 : acc > 255 ? 255 : acc);
}

/* One pass: dst row r, output index i, channel c is
 *   clip8(2^21 + sum_t src[lo[i]+t] * k[i][t])
 * along columns (`step` = 3 bytes, rows `stride` apart) or along rows (`step`
 * = a row's bytes). Split over the pool by output row; the sums are integers
 * and do not depend on the split. */
typedef struct {
    const uint8_t *src; uint8_t *dst; const rs_axis *ax;
    uint32_t src_stride, dst_stride, n_out, cols;
    int vertical;
} rs_job;

static void rs_rows(void *ud, uint32_t r0, uint32_t r1) {
    const rs_job *j = ud;
    const rs_axis *a = j->ax;
    for (uint32_t r = r0; r < r1; r++) {
        uint8_t *d = j->dst + (size_t)r * j->dst_stride;
        if (!j->vertical) {                 /* row r, every output column */
            const uint8_t *s = j->src + (size_t)r * j->src_stride;
            for (uint32_t i = 0; i < j->n_out; i++) {
                const int32_t *k = a->k + (size_t)i * a->ksize;
                const uint8_t *p = s + (size_t)a->lo[i] * 3;
                int64_t c0 = 1 << (PN_RS_BITS - 1), c1 = c0, c2 = c0;
                for (int t = 0; t < a->n[i]; t++) {
                    c0 += (int64_t)p[3 * t + 0] * k[t];
                    c1 += (int64_t)p[3 * t + 1] * k[t];
                    c2 += (int64_t)p[3 * t + 2] * k[t];
                }
                d[3 * i + 0] = clip8(c0);
                d[3 * i + 1] = clip8(c1);
                d[3 * i + 2] = clip8(c2);
            }
        } else {                            /* output row r, every byte of it */
            const int32_t *k = a->k + (size_t)r * a->ksize;
            const uint8_t *s = j->src + (size_t)a->lo[r] * j->src_stride;
            for (uint32_t x = 0; x < j->cols; x++) {
                int64_t acc = 1 << (PN_RS_BITS - 1);
                for (int t = 0; t < a->n[r]; t++)
                    acc += (int64_t)s[(size_t)t * j->src_stride + x] * k[t];
                d[x] = clip8(acc);
            }
        }
    }
}

/* A pass's work for pn_parallel_for, which counts in a u32 */
static uint32_t rs_work(uint32_t rows, uint32_t w, int ksize) {
    uint64_t n = (uint64_t)rows * w * 3 * (uint64_t)ksize;
    return n > 0xFFFFFFFFu ? 0xFFFFFFFFu : (uint32_t)n;
}

void pn_image_resize(const uint8_t *src, uint32_t w, uint32_t h,
                     uint8_t *dst, uint32_t ow, uint32_t oh) {
    pn_image_resize_filter(src, w, h, dst, ow, oh, PN_RESIZE_BICUBIC);
}

void pn_image_resize_filter(const uint8_t *src, uint32_t w, uint32_t h,
                            uint8_t *dst, uint32_t ow, uint32_t oh, int filter) {
    /* Columns first, then rows, as Pillow does; a pass whose size does not
     * change is skipped, as Pillow skips it (the kernel at scale 1 is the
     * identity anyway). */
    const uint8_t *cur = src;
    uint8_t *tmp = NULL;
    if (ow != w) {
        rs_axis ax = rs_coeffs(w, ow, filter);
        uint8_t *out = oh != h ? (tmp = pn_alloc((size_t)h * ow * 3)) : dst;
        rs_job j = { cur, out, &ax, w * 3, ow * 3, ow, 0, 0 };
        pn_parallel_for(h, rs_work(h, ow, ax.ksize), rs_rows, &j);
        rs_free(&ax);
        cur = out;
    }
    if (oh != h) {
        rs_axis ax = rs_coeffs(h, oh, filter);
        rs_job j = { cur, dst, &ax, ow * 3, ow * 3, oh, ow * 3, 1 };
        pn_parallel_for(oh, rs_work(oh, ow, ax.ksize), rs_rows, &j);
        rs_free(&ax);
    }
    if (ow == w && oh == h) memcpy(dst, src, (size_t)w * h * 3);
    free(tmp);
}

/* FNV-1a 64 over the width and height as little-endian u32, then the
 * pixels. Two images the encoder resized to the same bytes are the same
 * image as far as anything downstream can tell, which is what a prefix
 * cache wants to know. An encoder that sees several pictures of one image
 * (LFM2.5-VL's tiles and thumbnail) digests them in turn. */
uint64_t pn_image_digest(const uint8_t *rgb, uint32_t w, uint32_t h) {
    return pn_image_digest_from(0xcbf29ce484222325ull, rgb, w, h);
}

uint64_t pn_image_digest_from(uint64_t x, const uint8_t *rgb, uint32_t w, uint32_t h) {
    uint8_t hdr[8];
    for (int i = 0; i < 4; i++) {
        hdr[i] = (uint8_t)(w >> (8 * i));
        hdr[4 + i] = (uint8_t)(h >> (8 * i));
    }
    for (int i = 0; i < 8; i++) x = (x ^ hdr[i]) * 0x100000001b3ull;
    size_t n = (size_t)w * h * 3;
    for (size_t i = 0; i < n; i++) x = (x ^ rgb[i]) * 0x100000001b3ull;
    return x;
}
