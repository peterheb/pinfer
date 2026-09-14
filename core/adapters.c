/* Steering vectors and LoRA adapters.
 *
 * The hook points are already decided and already called: a steering vector is
 * added to the residual stream after a layer's FFN residual add, which is
 * HuggingFace's output_hidden_states[l+1], and a LoRA target adds
 * (alpha/rank) * B(A x) after the base matmul that owns it. forward.c calls
 * both unconditionally, so the file formats can land without touching the
 * forward pass again.
 *
 * The loaders are not written yet; the hooks below are what makes that a
 * later milestone rather than a later refactor.
 */
#include "pinfer.h"

pn_steer *pn_steer_load(const char *path, const pn_model *m) {
    (void)path; (void)m;
    pn_die("adapters: not implemented yet");
    return NULL;
}

void pn_steer_free(pn_steer *s) { (void)s; }

pn_lora *pn_lora_load(const char *path, pn_model *m) {
    (void)path; (void)m;
    pn_die("adapters: not implemented yet");
    return NULL;
}

void pn_lora_free(pn_lora *a, pn_model *m) { (void)a; (void)m; }

void pn_ctx_set_steer(pn_ctx *c, const pn_steer *s, float scale) {
    c->steer = s;
    c->steer_scale = scale;
}

/* x += scale * v_l for every token in the chunk, one parallel axpy per steered
 * layer. Nothing to do until a vector is bound. */
void pn_steer_apply(pn_ctx *c, uint32_t l, uint32_t T) {
    (void)c; (void)l; (void)T;
}

/* y += (alpha/rank) * B(A x), with A and B in the same quantised row layout as
 * the base so the same gemv kernel runs them. */
void pn_lora_apply(pn_ctx *c, float *out, const float *x, const pn_tensor *w, uint32_t T) {
    (void)c; (void)out; (void)x; (void)w; (void)T;
}
