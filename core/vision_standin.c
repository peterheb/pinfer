/* STAND-IN, to be deleted when the vision encoder lands: the encoder half of
 * the contract in core/pinfer.h ("images"), with no encoder behind it.
 *
 * The text half is built and tested against these: a file with the image.*
 * params reads as one that takes images, and the rows come from
 * PN_IMAGE_EMBEDS (core/image.c), which is the vision tower's own output
 * dumped by tests/visionref.py. Without that, an image is refused with a line
 * saying so rather than encoded. The real encoder replaces every function
 * here; pn_model_has_vision there should still require
 * pn_model_image_tokens, the text half's params. */
#include "pinfer.h"

#include <stdlib.h>
#include <string.h>

int pn_model_has_vision(const pn_model *m) { return pn_model_image_tokens(m); }

int pn_vision_encode(pn_model *m, const pn_image *img, pn_image_embeds *out) {
    (void)m; (void)img;
    memset(out, 0, sizeof *out);
    return -1;
}

void pn_image_embeds_free(pn_image_embeds *e) {
    if (!e) return;
    free(e->rows);
    e->rows = NULL;
}

/* Qwen3.5's processor: 16-pixel patches merged two by two, so both sides
 * land on a multiple of 32; at least 65536 pixels, as preprocessor_config
 * says; and at most 262144 - 256 image tokens - which is this stand-in's
 * guess at a Pi's budget, not the checkpoint's (16.7 Mpixel). */
int pn_vision_geometry(const pn_model *m, uint32_t *min_pixels,
                       uint32_t *max_pixels, uint32_t *multiple) {
    if (!pn_model_has_vision(m)) return 0;
    *min_pixels = 65536;
    *max_pixels = 262144;
    *multiple = 32;
    return 1;
}
