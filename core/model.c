/* The model file: map it, check it, hand the arch its tensors, and get the
 * bytes into page cache before the first token.
 *
 * Nothing here copies a weight. The whole file is mmap'd read-only and every
 * pn_tensor is a pointer into the mapping, which is why a 700 MB model starts
 * in the time it takes to read the header and why two processes sharing a
 * board share one copy of the weights.
 */
#include "pinfer.h"
#include "decide.h"   /* pn_decide_calibration */
#include "ocr.h"      /* pn_ocr_parse, pn_ocr_alone */
#include "os.h"
#include "tokdata.h"
#include "version.h"  /* PINFER_VERSION, against a file's pinfer_min */
#include "vision.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

/* ------------------------------------------------------------- params -- */

static const pn_param *find_param(const pn_model *m, const char *key) {
    for (uint32_t i = 0; i < m->hdr.n_params; i++)
        if (!strcmp(m->params[i].key, key)) return &m->params[i];
    return NULL;
}

int pn_has_param(const pn_model *m, const char *key) { return find_param(m, key) != NULL; }

int pn_model_kind(const pn_model *m) {
    /* an encoder without a pooling is still read through `pinfer embed`,
     * as every position's state (--dump) */
    if (pn_has_param(m, "embed.pool") || pn_param_u32_or(m, "bidirectional", 0))
        return PN_KIND_EMBED;
    if (pn_has_param(m, "rerank.yes")) return PN_KIND_RERANK;
    if (pn_has_param(m, "decide.recipe")) return PN_KIND_DECIDE;
    return PN_KIND_LM;
}

uint32_t pn_param_u32(const pn_model *m, const char *key) {
    const pn_param *p = find_param(m, key);
    if (!p) pn_die("%s: missing param '%s' (rerun pinfer-tools convert)", m->hdr.name, key);
    if (p->kind == PN_PARAM_F32) {
        if (!isfinite(p->v.f) || p->v.f < 0.0f || (double)p->v.f > UINT32_MAX
            || truncf(p->v.f) != p->v.f)
            pn_die("%s: param '%s' is not a u32", m->hdr.name, key);
        return (uint32_t)p->v.f;
    }
    if (p->kind == PN_PARAM_I32 && p->v.i < 0)
        pn_die("%s: param '%s' is negative, not a u32", m->hdr.name, key);
    return p->v.u;
}

int32_t pn_param_i32(const pn_model *m, const char *key) {
    const pn_param *p = find_param(m, key);
    if (!p) pn_die("%s: missing param '%s' (rerun pinfer-tools convert)", m->hdr.name, key);
    if (p->kind == PN_PARAM_F32) {
        if (!isfinite(p->v.f) || (double)p->v.f < INT32_MIN || (double)p->v.f > INT32_MAX
            || truncf(p->v.f) != p->v.f)
            pn_die("%s: param '%s' is not an i32", m->hdr.name, key);
        return (int32_t)p->v.f;
    }
    if (p->kind == PN_PARAM_U32 && p->v.u > INT32_MAX)
        pn_die("%s: param '%s' does not fit an i32", m->hdr.name, key);
    return p->v.i;
}

float pn_param_f32(const pn_model *m, const char *key) {
    const pn_param *p = find_param(m, key);
    if (!p) pn_die("%s: missing param '%s' (rerun pinfer-tools convert)", m->hdr.name, key);
    if (p->kind == PN_PARAM_F32) return p->v.f;
    return p->kind == PN_PARAM_I32 ? (float)p->v.i : (float)p->v.u;
}

uint32_t pn_param_u32_or(const pn_model *m, const char *key, uint32_t dflt) {
    return find_param(m, key) ? pn_param_u32(m, key) : dflt;
}

float pn_param_f32_or(const pn_model *m, const char *key, float dflt) {
    return find_param(m, key) ? pn_param_f32(m, key) : dflt;
}

/* The converter writes what the model card asks for as gen.temperature,
 * gen.top_p and the rest, and a second gen.think.* set where the vendor gives
 * a distinct one for reasoning. A thinking request takes the think value per
 * key, falling back to the plain one: a file that only moves the temperature
 * for reasoning still gets its own top_p. Every value is read as f32, so the
 * converter may write top_k as either an integer or a float. */
float pn_gen_default(const pn_model *m, int thinking, const char *name,
                     float dflt, int *src) {
    char key[64];
    if (thinking) {
        snprintf(key, sizeof key, "gen.think.%s", name);
        if (find_param(m, key)) {
            if (src) *src = PN_GEN_FILE_THINK;
            return pn_param_f32(m, key);
        }
    }
    snprintf(key, sizeof key, "gen.%s", name);
    if (find_param(m, key)) {
        if (src) *src = PN_GEN_FILE;
        return pn_param_f32(m, key);
    }
    if (src) *src = PN_GEN_DEFAULT;
    return dflt;
}

/* ------------------------------------------------------------ tensors -- */

static const pn_tensor_desc *find_desc(const pn_model *m, const char *name) {
    for (uint32_t i = 0; i < m->hdr.n_tensors; i++)
        if (!strcmp(m->descs[i].name, name)) return &m->descs[i];
    return NULL;
}

int pn_has_tensor(const pn_model *m, const char *name) { return find_desc(m, name) != NULL; }

pn_tensor pn_bind(pn_model *m, const char *name) {
    const pn_tensor_desc *d = find_desc(m, name);
    if (!d) pn_die("%s: missing tensor '%s'", m->hdr.name, name);
    pn_tensor t;
    t.data = (const char *)m->map + m->hdr.data_off + d->offset;
    t.type = d->type;
    t.rows = (uint32_t)d->dims[0];
    t.cols = (uint32_t)(d->n_dims > 1 ? d->dims[1] : 1);
    t.name = d->name;          /* points into the mapping, which outlives us */
    return t;
}

static void shape_error(const pn_model *m, const pn_tensor_desc *d,
                        uint32_t rows, uint32_t cols) {
    uint32_t got_rows = d->n_dims == 1 ? 1 : (uint32_t)d->dims[0];
    uint32_t got_cols = d->n_dims == 1 ? (uint32_t)d->dims[0] : (uint32_t)d->dims[1];
    pn_die("%s: tensor '%s' is [%u,%u], expected [%u,%u]", m->hdr.name, d->name,
           got_rows, got_cols, rows, cols);
}

pn_tensor pn_bind_vector(pn_model *m, const char *name, uint32_t n) {
    const pn_tensor_desc *d = find_desc(m, name);
    if (!d) pn_die("%s: missing tensor '%s'", m->hdr.name, name);
    if (d->n_dims != 1 || d->type != PN_F32 || d->dims[0] != n)
        shape_error(m, d, 1, n);
    return pn_bind(m, name);
}

pn_tensor pn_bind_matrix(pn_model *m, const char *name, uint32_t rows, uint32_t cols) {
    const pn_tensor_desc *d = find_desc(m, name);
    if (!d) pn_die("%s: missing tensor '%s'", m->hdr.name, name);
    if (d->n_dims != 2 || d->dims[0] != rows || d->dims[1] != cols)
        shape_error(m, d, rows, cols);
    return pn_bind(m, name);
}

pn_tensor pn_bind_f32_matrix(pn_model *m, const char *name, uint32_t rows, uint32_t cols) {
    pn_tensor t = pn_bind_matrix(m, name, rows, cols);
    if (t.type != PN_F32) pn_die("%s: tensor '%s' must be f32", m->hdr.name, name);
    return t;
}

pn_tensor pn_bind_cold_matrix(pn_model *m, const char *name, uint32_t rows, uint32_t cols) {
    pn_tensor t = pn_bind_matrix(m, name, rows, cols);
    if (m->cold) pn_die("%s: a second cold tensor '%s'; core keeps one", m->hdr.name, name);
    m->cold = t.data;
    m->cold_size = (size_t)find_desc(m, name)->nbytes;
    return t;
}

/* What a load holds back from the read-ahead and the prefault, as offsets
 * into the mapping rounded out to whole pages, in file order: the cold
 * tensor, which is read a row at a time and never streamed, and the image
 * encoder, which is streamed only once an image comes (pn_model_wake_tower).
 * Returns how many spans there are, none, one or both. */
typedef struct { size_t lo, hi; } span;

static span page_span(const pn_model *m, const void *p, size_t n) {
    size_t pg = pn_page_size(), a = (size_t)((const char *)p - (const char *)m->map);
    size_t end = pn_size_add(a, n, "mapped tensor span"), rem = end % pg;
    span s = { a / pg * pg,
               rem ? pn_size_add(end, pg - rem, "mapped tensor page span") : end };
    if (s.hi > m->map_size) s.hi = m->map_size;
    return s;
}

static int held_back(const pn_model *m, span s[2]) {
    int n = 0;
    if (m->cold)  s[n++] = page_span(m, m->cold, m->cold_size);
    if (m->tower) s[n++] = page_span(m, m->tower, m->tower_size);
    if (n == 2 && s[1].lo < s[0].lo) { span t = s[0]; s[0] = s[1]; s[1] = t; }
    if (n == 2 && s[1].lo <= s[0].hi) {
        if (s[1].hi > s[0].hi) s[0].hi = s[1].hi;
        n = 1;
    }
    return n;
}

uint64_t pn_model_hot_bytes(const pn_model *m) {
    uint64_t b = (uint64_t)m->map_size - m->cold_size - m->tower_size;
    const pn_tensor_desc *e = find_desc(m, "embedding");
    if (e && m->embedding.data != m->lm_head.data && m->embedding.data != m->cold)
        b -= e->nbytes;
    return b;
}

/* The v.* run, when it is one: no other tensor starts inside it. */
static void find_tower(pn_model *m) {
    uint64_t lo = UINT64_MAX, hi = 0;
    for (uint32_t i = 0; i < m->hdr.n_tensors; i++) {
        const pn_tensor_desc *d = &m->descs[i];
        if (strncmp(d->name, "v.", 2)) continue;
        if (d->offset < lo) lo = d->offset;
        if (d->offset + d->nbytes > hi) hi = d->offset + d->nbytes;
    }
    if (hi <= lo) return;
    for (uint32_t i = 0; i < m->hdr.n_tensors; i++) {
        const pn_tensor_desc *d = &m->descs[i];
        if (strncmp(d->name, "v.", 2) && d->offset + d->nbytes > lo && d->offset < hi)
            return;
    }
    m->tower = (const char *)m->map + m->hdr.data_off + lo;
    m->tower_size = (size_t)(hi - lo);
}

void pn_model_wake_tower(const pn_model *m) {
    if (!m->tower) return;
    span s = page_span(m, m->tower, m->tower_size);
    pn_map_willneed((char *)m->map + s.lo, s.hi - s.lo);
}

pn_tensor pn_bind_cold(pn_model *m, const char *name) {
    pn_tensor t = pn_bind(m, name);
    if (m->cold) pn_die("%s: a second cold tensor '%s'; core keeps one", m->hdr.name, name);
    m->cold = t.data;
    m->cold_size = (size_t)find_desc(m, name)->nbytes;
    return t;
}

pn_tensor pn_bind_layer(pn_model *m, uint32_t l, const char *suffix) {
    char nm[80];
    snprintf(nm, sizeof nm, "l%u.%s", l, suffix);
    return pn_bind(m, nm);
}

static void layer_name(char nm[80], uint32_t l, const char *suffix) {
    int n = snprintf(nm, 80, "l%u.%s", l, suffix);
    if (n < 0 || n >= 80) pn_die("layer tensor name is too long");
}

pn_tensor pn_bind_layer_vector(pn_model *m, uint32_t l, const char *suffix, uint32_t n) {
    char nm[80]; layer_name(nm, l, suffix);
    return pn_bind_vector(m, nm, n);
}

pn_tensor pn_bind_layer_matrix(pn_model *m, uint32_t l, const char *suffix,
                               uint32_t rows, uint32_t cols) {
    char nm[80]; layer_name(nm, l, suffix);
    return pn_bind_matrix(m, nm, rows, cols);
}

pn_tensor pn_bind_layer_f32_matrix(pn_model *m, uint32_t l, const char *suffix,
                                   uint32_t rows, uint32_t cols) {
    char nm[80]; layer_name(nm, l, suffix);
    return pn_bind_f32_matrix(m, nm, rows, cols);
}

uint32_t pn_u32_mul(const pn_model *m, uint32_t a, uint32_t b, const char *what) {
    if (a && b > UINT32_MAX / a)
        pn_die("%s: %s overflows (%u x %u)", m->hdr.name, what, a, b);
    return a * b;
}

uint32_t pn_param_layer_u32(const pn_model *m, uint32_t l, const char *suffix) {
    char key[32];
    snprintf(key, sizeof key, "l%u.%s", l, suffix);
    return pn_param_u32(m, key);
}

/* RoPE tables are per spec, not per layer: an architecture with a different
 * base for its sliding and full layers wants two tables, and one with a
 * uniform base wants one however many layers it has.
 *
 * The scaling half of the spec is read from the model's params rather than
 * passed in, because a checkpoint states it once for the whole model. An
 * architecture with two thetas gets the same scaling on both, with one
 * exception the file states: `rope_scale_full_only` 1 says the scaling is
 * the full-attention layers' and the sliding ones turn the plain band.
 * Aion's config gives its full layers yarn (factor 16 over an original 2048)
 * and its sliding layers rope_type default, the window being no longer than
 * the length the band was trained at. pn_add_rope_sliding reads the flag;
 * pn_add_rope never does, so a full layer's table is the one it always was.
 * The converter writes the flag only for that shape and still refuses a
 * per-layer-type `rope_parameters` that scales the sliding layers, which no
 * arch here builds.
 *
 * Every param below is optional and absent means "no scaling", which is what
 * every file written before they existed says, and what makes the table it
 * builds identical to the bit. */
static void rope_scaling(const pn_model *m, pn_rope_spec *s) {
    s->kind = pn_param_u32_or(m, "rope_scale", PN_ROPE_NONE);
    if (s->kind == PN_ROPE_NONE) return;
    s->factor      = pn_param_f32_or(m, "rope_factor", 1.0f);
    s->low_freq    = pn_param_f32_or(m, "rope_low_freq", 0.0f);
    s->high_freq   = pn_param_f32_or(m, "rope_high_freq", 0.0f);
    s->beta_fast   = pn_param_f32_or(m, "rope_beta_fast", 0.0f);
    s->beta_slow   = pn_param_f32_or(m, "rope_beta_slow", 0.0f);
    s->attn_factor = pn_param_f32_or(m, "rope_attn_factor", 1.0f);
    s->orig_ctx    = pn_param_u32_or(m, "rope_orig_ctx", 0);
    s->truncate    = pn_param_u32_or(m, "rope_truncate", 1);
    if (s->kind > PN_ROPE_YARN)
        pn_die("rope_scale=%u is not a scaling this build knows", s->kind);
    if (s->factor <= 0.0f)
        pn_die("rope_factor=%g must be positive", (double)s->factor);
    if (s->kind == PN_ROPE_LLAMA3 && !(s->high_freq > s->low_freq))
        pn_die("rope_high_freq=%g must exceed rope_low_freq=%g",
               (double)s->high_freq, (double)s->low_freq);
    if (s->kind != PN_ROPE_LINEAR && s->orig_ctx == 0)
        pn_die("rope_orig_ctx is 0; %s measures its band against it",
               s->kind == PN_ROPE_YARN ? "yarn" : "llama3");
}

static int same_rope(const pn_rope_spec *a, const pn_rope_spec *b) {
    return a->theta == b->theta && a->dim == b->dim && a->kind == b->kind
        && a->factor == b->factor && a->low_freq == b->low_freq
        && a->high_freq == b->high_freq && a->beta_fast == b->beta_fast
        && a->beta_slow == b->beta_slow && a->attn_factor == b->attn_factor
        && a->orig_ctx == b->orig_ctx && a->truncate == b->truncate
        && !memcmp(a->axis, b->axis, sizeof a->axis);
}

/* Which of an image token's three positions each frequency turns with. The
 * sections count frequencies per axis - Qwen3.5: 11 t, 11 h and 10 w of its
 * 32 - and "interleaved" deals them out round-robin from the fast end rather
 * than in three blocks: frequency i is h when i % 3 == 1 and i < 3 * h, w
 * when i % 3 == 2 and i < 3 * w, and t otherwise. That is transformers'
 * Qwen3_5TextRotaryEmbedding.recomposition_frequencies, and it gives h and w
 * each a spread of wavelengths rather than one end of the band. North's
 * sliding layers deal Qwen3-VL's 24 t, 20 h and 20 w of 64 the same way
 * (transformers 5.16.0's CohereCompassRotaryEmbedding; convert.py,
 * convert_cohere_hf, has why not 5.17.0's). Qwen2-VL's contiguous blocks
 * are a layout no file here uses, so a file asking for them is refused
 * rather than read as this one. Absent params leave every axis 0, a plain
 * rope. */
static void rope_mrope(const pn_model *m, pn_rope_spec *s) {
    uint32_t st = pn_param_u32_or(m, "rope_mrope_t", 0);
    uint32_t sh = pn_param_u32_or(m, "rope_mrope_h", 0);
    uint32_t sw = pn_param_u32_or(m, "rope_mrope_w", 0);
    if (!st && !sh && !sw) return;
    if (!pn_param_u32_or(m, "rope_mrope_interleaved", 0))
        pn_die("%s: mrope in contiguous sections is not a layout this build knows",
               m->hdr.name);
    uint32_t half = s->dim / 2;
    if (st > half || sh > half - st || sw != half - st - sh)
        pn_die("%s: mrope sections %u+%u+%u do not cover the %u frequencies of a "
               "%u-lane rotary", m->hdr.name, st, sh, sw, s->dim / 2, s->dim);
    for (uint32_t i = 0; i < s->dim / 2; i++)
        s->axis[i] = (i % 3 == 1 && i < 3 * sh) ? 1 : (i % 3 == 2 && i < 3 * sw) ? 2 : 0;
}

static uint32_t add_rope(pn_model *m, float theta, uint32_t dim, int scaled) {
    if (!(theta > 0.0f) || !isfinite(theta) || !dim || (dim & 1) || dim > PN_MAX_HEAD_DIM)
        pn_die("%s: invalid rope theta %g or width %u", m->hdr.name, (double)theta, dim);
    pn_rope_spec s;
    memset(&s, 0, sizeof s);
    s.theta = theta;
    s.dim   = dim;
    s.factor = 1.0f;
    s.attn_factor = 1.0f;
    s.truncate = 1;
    if (scaled) rope_scaling(m, &s);
    rope_mrope(m, &s);
    for (uint32_t i = 0; i < m->n_rope; i++)
        if (same_rope(&m->rope[i], &s)) return i;
    if (m->n_rope == PN_MAX_ROPE) pn_die("too many rope tables");
    m->rope[m->n_rope] = s;
    return m->n_rope++;
}

uint32_t pn_add_rope(pn_model *m, float theta, uint32_t dim) {
    return add_rope(m, theta, dim, 1);
}

uint32_t pn_add_rope_sliding(pn_model *m, float theta, uint32_t dim) {
    uint32_t full_only = pn_param_u32_or(m, "rope_scale_full_only", 0);
    if (full_only > 1)
        pn_die("%s: rope_scale_full_only is %u, and it is 0 or 1", m->hdr.name, full_only);
    if (full_only && pn_param_u32_or(m, "rope_scale", PN_ROPE_NONE) == PN_ROPE_NONE)
        pn_die("%s: rope_scale_full_only with no rope_scale to keep off the sliding layers",
               m->hdr.name);
    return add_rope(m, theta, dim, !full_only);
}

/* --------------------------------------------------------------- load -- */

/* A recipe-2 decision file's prompt marks and pointer head (core/decide.c,
 * pn_decide_scores), every value checked here so that a request never meets
 * a mark outside the vocabulary or a head of the wrong shape. */
static void bind_decide(pn_model *m, const char *path) {
    static const char *const marks[5] = {
        "decide.mark.state", "decide.mark.q", "decide.mark.opt",
        "decide.mark.end_opt", "decide.mark.decide" };
    if (m->bos_id < 0) pn_die("%s: a recipe-2 decision file needs tok.bos", path);
    for (int i = 0; i < 5; i++) {
        uint32_t id = pn_param_u32(m, marks[i]);
        if (id >= m->vocab)
            pn_die("%s: %s is token %u, outside the vocabulary of %u", path, marks[i], id, m->vocab);
        for (int j = 0; j < i; j++)
            if (m->dec.mark[j] == (int32_t)id)
                pn_die("%s: %s and %s are the same token %u", path, marks[j], marks[i], id);
        m->dec.mark[i] = (int32_t)id;
    }
    m->dec.dim = pn_param_u32(m, "decide.head_dim");
    m->dec.opt_tokens = pn_param_u32(m, "decide.opt_tokens");
    m->dec.max_state = pn_param_u32(m, "decide.max_state");
    m->dec.eps = pn_param_f32(m, "decide.norm_eps");
    m->dec.temperature = pn_param_f32(m, "decide.temperature");
    if (!m->dec.dim || m->dec.dim > m->hidden)
        pn_die("%s: decide.head_dim %u is not in 1..%u", path, m->dec.dim, m->hidden);
    if (!m->dec.opt_tokens || m->dec.opt_tokens >= m->max_seq_len)
        pn_die("%s: decide.opt_tokens %u is not in 1..%u", path, m->dec.opt_tokens, m->max_seq_len - 1);
    if (!m->dec.max_state || m->dec.max_state >= m->max_seq_len)
        pn_die("%s: decide.max_state %u is not in 1..%u", path, m->dec.max_state, m->max_seq_len - 1);
    if (!(m->dec.eps > 0.0f) || !isfinite(m->dec.eps))
        pn_die("%s: decide.norm_eps must be finite and positive", path);
    if (!(m->dec.temperature > 0.0f) || !isfinite(m->dec.temperature))
        pn_die("%s: decide.temperature must be finite and positive", path);
    m->dec.norm   = pn_bind_vector(m, "decide.norm", m->hidden);
    m->dec.norm_b = pn_bind_vector(m, "decide.norm_b", m->hidden);
    m->dec.wq     = pn_bind_f32_matrix(m, "decide.q", m->dec.dim, m->hidden);
    m->dec.bq     = pn_bind_vector(m, "decide.q_b", m->dec.dim);
    m->dec.wk     = pn_bind_f32_matrix(m, "decide.k", m->dec.dim, m->hidden);
    m->dec.bk     = pn_bind_vector(m, "decide.k_b", m->dec.dim);
}

/* An optional bias: bound when the file has it, .data NULL when not. */
static pn_tensor bind_bias(pn_model *m, const char *name, uint32_t n) {
    pn_tensor t;
    memset(&t, 0, sizeof t);
    if (pn_has_tensor(m, name)) t = pn_bind_vector(m, name, n);
    return t;
}

/* A token-classification file's heads (pinfer.h, tc; the tensor names are
 * docs/token-classification.md's). Every shape is checked here, so the
 * forward multiplies what it was told it would. */
static void bind_token_heads(pn_model *m, const char *path) {
    m->tc.n = pn_param_u32(m, "tc.n_heads");
    if (!m->bidir) pn_die("%s: token heads on a file that is not an encoder", path);
    if (!m->tc.n || m->tc.n > PN_MAX_TOKEN_HEADS)
        pn_die("%s: tc.n_heads %u is not in 1..%u", path, m->tc.n, PN_MAX_TOKEN_HEADS);
    m->tc.pre = pn_param_u32_or(m, "tc.pre", 0) != 0;
    if (m->tc.pre) {
        m->tc.eps = pn_param_f32(m, "tc.eps");
        if (!(m->tc.eps > 0.0f) || !isfinite(m->tc.eps))
            pn_die("%s: tc.eps must be finite and positive", path);
        m->tc.dense   = pn_bind_f32_matrix(m, "tc.dense", m->hidden, m->hidden);
        m->tc.dense_b = bind_bias(m, "tc.dense_b", m->hidden);
        m->tc.norm    = pn_bind_vector(m, "tc.norm", m->hidden);
        m->tc.norm_b  = bind_bias(m, "tc.norm_b", m->hidden);
    }
    m->tc.width = 0;
    for (uint32_t i = 0; i < m->tc.n; i++) {
        char w[32], b[32];
        snprintf(w, sizeof w, "tc.h%u.w", i);
        snprintf(b, sizeof b, "tc.h%u.b", i);
        uint32_t rows = pn_bind(m, w).rows;     /* the label count, checked below */
        if (!rows || rows > 65536) pn_die("%s: %s has %u labels, not 1..65536", path, w, rows);
        m->tc.w[i] = pn_bind_f32_matrix(m, w, rows, m->hidden);
        m->tc.labels[i] = m->tc.w[i].rows;
        m->tc.b[i] = bind_bias(m, b, m->tc.labels[i]);
        m->tc.width += m->tc.labels[i];
    }
}

/* A recipe-3 decision file's set size, option codes, picture cap and
 * calibration (core/decide_set.c). The calibration is the one part kept as
 * metadata rather than params: a temperature and nine tables of knots are a
 * structure, and a param is one scalar. Kept as the JSON calibration.py
 * loads, its numbers also stay the float64s the reference reads, where an
 * f32 would round each by up to 6e-8 (well under the forward pass's own
 * noise, so that is the lesser reason). It is file-derived input like any
 * other (docs/MEMORY_SAFETY.md): pn_decide_calibration parses it strictly,
 * bounds every table and refuses what is not calibration.json's shape. */
static void bind_set(pn_model *m, const char *path) {
    if (m->bos_id < 0) pn_die("%s: a recipe-3 decision file needs tok.bos", path);
    m->dec.set_size = pn_param_u32(m, "decide.set_size");
    m->dec.codes = pn_param_u32(m, "decide.codes");
    m->dec.max_pixels = pn_param_u32(m, "decide.max_pixels");
    /* attention.py: a recorded set size is 2 to TRAINED_SET_SIZE, 128 */
    if (m->dec.set_size < 2 || m->dec.set_size > 128)
        pn_die("%s: decide.set_size %u is not in 2..128", path, m->dec.set_size);
    if (m->dec.codes != 1 && m->dec.codes != 2)
        pn_die("%s: decide.codes %u is neither scheme 1 nor 2", path, m->dec.codes);
    if (!m->dec.max_pixels) pn_die("%s: decide.max_pixels is 0", path);
    const char *cal = pn_model_meta(m, "decide.calibration");
    if (!cal) pn_die("%s: a recipe-3 decision file needs decide.calibration", path);
    char why[200];
    m->dec.cal = pn_alloc(sizeof *m->dec.cal);
    if (pn_decide_calibration(cal, m->dec.cal, why, sizeof why))
        pn_die("%s: decide.calibration: %s", path, why);
}

/* An OCR file's tasks (core/ocr.c), parsed strictly at load rather than at
 * the first request that reads them. They say what to do with a picture, so
 * a file that cannot read one carries them by mistake.
 *
 * A task a newer pinfer wrote, naming what this build does not know, is left
 * out with a line saying so, and the rest run. With every task left out the
 * file reads pictures as one with no tasks does (m->ocr NULL): its own
 * image.prompt for a page sent alone, and the chat page from serve.
 *
 * A task whose prompt is empty sends the picture alone, and a picture that
 * comes with no text is asked image.prompt (pn_chat_content). A client of
 * serve sends that task as a picture and no text, so in a file with both it
 * would get image.prompt's answer and not the task's: the file carries one or
 * the other (LightOnOCR-3's has no image.prompt, gendefaults.py). The rule
 * reads the tasks kept: one left out is offered to no client, so a picture
 * alone can only mean image.prompt. */
static void bind_ocr(pn_model *m, const char *path) {
    const char *tasks = pn_model_meta(m, "ocr.tasks");
    if (!tasks) return;
    if (!pn_model_image_tokens(m) || !pn_model_has_vision(m))
        pn_die("%s: ocr.tasks in a file that takes no images", path);
    char why[200];
    m->ocr = pn_alloc(sizeof *m->ocr);
    if (pn_ocr_parse(tasks, m->ocr, why, sizeof why)) pn_die("%s: ocr.tasks: %s", path, why);
    for (int i = 0; i < m->ocr->n_left; i++)
        fprintf(stderr, "pinfer: %s: ocr.tasks: leaving out task \"%s\": %s\n", path,
                m->ocr->left[i].id, m->ocr->left[i].why);
    if (!m->ocr->n) {                   /* every task left out */
        pn_ocr_free(m->ocr);
        free(m->ocr);
        m->ocr = NULL;
        return;
    }
    const pn_ocr_task *alone = pn_ocr_alone(m->ocr);
    if (alone && pn_model_meta(m, "image.prompt"))
        pn_die("%s: ocr.tasks: the %s task sends the picture alone, but this file asks "
               "such a picture its image.prompt", path, alone->id);
}

/* "a.b.c" against "a.b.c", numerically, part by part; a missing part is 0. */
static int version_cmp(const char *a, const char *b) {
    for (int i = 0; i < 3; i++) {
        char *ea, *eb;
        unsigned long x = strtoul(a, &ea, 10), y = strtoul(b, &eb, 10);
        if (x != y) return x < y ? -1 : 1;
        a = *ea == '.' ? ea + 1 : ea;
        b = *eb == '.' ? eb + 1 : eb;
    }
    return 0;
}

void pn_model_load(pn_model *m, const char *path) {
    memset(m, 0, sizeof *m);
    m->mem_avail = pn_os_mem_available();          /* before the file: pinfer.h */
    const char *why = "";
    if (!(m->map = pn_map_file(path, &m->map_size, &why))) pn_die("%s: %s", path, why);
    char invalid[256];
    if (!pn_pnf_validate(m->map, m->map_size, invalid, sizeof invalid))
        pn_die("%s: %s", path, invalid);

    memcpy(&m->hdr, m->map, sizeof(pn_header));
    m->params = (const pn_param *)((const char *)m->map + m->hdr.params_off);
    m->descs  = (const pn_tensor_desc *)((const char *)m->map + m->hdr.tensors_off);
    /* pinfer_min is the oldest engine the converter vouches for. A file from a
     * newer converter may carry an architecture or a parameter this build
     * does not know, and a parameter it does not know is ignored rather than
     * refused, so a model that loads can still answer as a different one. */
    const char *need = pn_model_meta(m, "pinfer_min");
    int newer = need && version_cmp(need, PINFER_VERSION) > 0;
    m->arch = pn_arch_lookup(m->hdr.arch);
    if (!m->arch && newer)
        pn_die("%s: architecture '%s' is not in this build; the file needs pinfer %s "
               "or newer, and this is %s", path, m->hdr.arch, need, PINFER_VERSION);
    if (newer)
        fprintf(stderr, "pinfer: %s asks for pinfer %s or newer; this is %s, which may "
                "read it differently\n", path, need, PINFER_VERSION);
    if (!m->arch)
        pn_die("%s: architecture '%s' is not in this build (have: %s). "
               "Rebuild with make ARCH=\"... %s\"",
               path, m->hdr.arch, pn_arch_list(), m->hdr.arch);

    /* The common parameters: everything core/ itself needs to size a context.
     * Anything else is the arch's business and it reads it in bind(). */
    m->n_layers    = pn_param_u32(m, "n_layers");
    m->hidden      = pn_param_u32(m, "hidden");
    m->vocab       = pn_param_u32(m, "vocab");
    m->max_seq_len = pn_param_u32(m, "max_seq_len");
    m->rms_eps     = pn_param_f32(m, "rms_eps");
    m->norm_groups = 1;
    if (!m->n_layers || !m->hidden || !m->vocab || !m->max_seq_len)
        pn_die("%s: layers, hidden, vocab and max_seq_len must be nonzero", path);
    if (!(m->rms_eps > 0.0f) || !isfinite(m->rms_eps))
        pn_die("%s: rms_eps must be finite and positive", path);
    if (m->n_layers > PN_MAX_LAYERS)
        pn_die("%s: %u layers, this build holds %u", path, m->n_layers, PN_MAX_LAYERS);
    /* A decision model's prompt is one of core/decide.c's recipes: 1, d1's
     * (prefix), 2, K2-Type's (marked), or 3, d1-2B's (a set,
     * core/decide_set.c). Any other value, or one that is no whole number, is
     * refused here, at load, before a request's pictures are decoded and
     * encoded for a file that could not answer them (docs/MEMORY_SAFETY.md:
     * unknown enums are load errors). */
    m->dec.recipe = pn_has_param(m, "decide.recipe") ? pn_param_u32(m, "decide.recipe") : 0;
    if (pn_has_param(m, "decide.recipe") && (m->dec.recipe < 1 || m->dec.recipe > 3))
        pn_die("%s: decision recipe %u, and this pinfer reads recipes 1 to 3", path,
               m->dec.recipe);

    m->pretok_id = pn_param_u32_or(m, "tok.pretok", 0);
    m->chat_id   = pn_param_u32_or(m, "tok.chat", 0);
    m->bos_id    = pn_has_param(m, "tok.bos") ? pn_param_i32(m, "tok.bos") : -1;
    if (m->chat_id >= PN_CHAT_COUNT)
        pn_die("%s: unknown chat template %u", path, m->chat_id);
    if (m->bos_id < -1 || (m->bos_id >= 0 && (uint32_t)m->bos_id >= m->vocab))
        pn_die("%s: bos token %d is outside the vocabulary", path, m->bos_id);
    m->n_eos     = pn_param_u32_or(m, "tok.n_eos", 0);
    if (m->n_eos > PN_MAX_EOS)
        pn_die("%s: %u stop tokens, this build holds %u", path, m->n_eos, PN_MAX_EOS);
    for (uint32_t i = 0; i < m->n_eos; i++) {
        char k[16];
        snprintf(k, sizeof k, "tok.eos%u", i);
        m->eos[i] = pn_param_i32(m, k);
        if (m->eos[i] < 0 || (uint32_t)m->eos[i] >= m->vocab)
            pn_die("%s: stop token %d is outside the vocabulary", path, m->eos[i]);
    }
    /* all three or none: a pad with no markers around it is a converter bug,
     * and a load that dies says so louder than a file read as text-only */
    m->img_pad = m->img_start = m->img_end = -1;
    if (pn_has_param(m, "image.pad")) {
        uint32_t pad = pn_param_u32(m, "image.pad");
        uint32_t start = pn_param_u32(m, "image.start");
        uint32_t end = pn_param_u32(m, "image.end");
        if (pad >= m->vocab || start >= m->vocab || end >= m->vocab
            || pad > INT32_MAX || start > INT32_MAX || end > INT32_MAX)
            pn_die("%s: image marker token is outside the vocabulary", path);
        m->img_pad = (int32_t)pad;
        m->img_start = (int32_t)start;
        m->img_end = (int32_t)end;
    }
    m->img_grid = pn_has_param(m, "rope_mrope_t");
    /* DeepStack's sets, each added after a text layer; the last layer is
     * kept clear, since it may compute only the columns read (pn_first_out) */
    m->img_deep = pn_param_u32_or(m, "image.deep", 0);
    if (m->img_deep && (m->img_pad < 0 || m->img_deep >= m->n_layers))
        pn_die("%s: %u DeepStack sets for a %u-layer model%s", path, m->img_deep,
               m->n_layers, m->img_pad < 0 ? " with no image tokens" : "");

    /* 1 when the checkpoint's tokenizer.json sets model.ignore_merges, and
     * absent before the key existed; a flag, so anything else is refused */
    uint32_t ignore_merges = pn_param_u32_or(m, "tok.ignore_merges", 0);
    if (ignore_merges > 1)
        pn_die("%s: tok.ignore_merges is %u, and it is 0 or 1", path, ignore_merges);
    m->tok = pn_tok_load((const char *)m->map + m->hdr.tok_off, m->hdr.tok_size,
                         m->pretok_id, (int)ignore_merges);
    if (pn_tok_vocab_size(m->tok) != m->vocab)
        pn_die("%s: tokenizer has %u tokens, model says %u", path,
               pn_tok_vocab_size(m->tok), m->vocab);

    for (uint32_t l = 0; l < PN_MAX_LAYERS; l++) m->geom[l].kv_from = l;
    m->arch->bind(m);
    /* The context is counted in int past here (`(int)c->max_ctx + 1` sizes
     * every prompt buffer), so the file's length keeps a chunk's headroom
     * under INT_MAX; the longest shipped is 1,048,576 (models.json). */
    if (m->max_seq_len > (uint32_t)INT_MAX - PN_CHUNK || !m->max_act || !m->widest
        || m->max_act > UINT32_MAX - 64 || m->widest > UINT32_MAX - 64)
        pn_die("%s: invalid context or activation geometry", path);
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const pn_layer_geom *g = &m->geom[l];
        if (g->kv_from >= m->n_layers)
            pn_die("%s: layer %u reads nonexistent layer %u's cache", path, l, g->kv_from);
        const pn_layer_geom *s = &m->geom[g->kv_from];
        if (g->kind == PN_LAYER_ATTN
            && (!g->n_heads || !g->n_kv_heads || !g->head_dim
                || g->n_heads % g->n_kv_heads
                || g->n_heads / g->n_kv_heads > PN_MAX_GROUP
                || g->head_dim > PN_MAX_HEAD_DIM || g->rope >= m->n_rope
                || g->window > m->max_seq_len))
            pn_die("%s: invalid attention geometry in layer %u", path, l);
        if ((g->kind == PN_LAYER_CONV || g->kind == PN_LAYER_LINEAR)
            && (!g->conv_width || !g->conv_channels))
            pn_die("%s: invalid convolution geometry in layer %u", path, l);
        if (g->kind == PN_LAYER_LINEAR
            && (!g->lin_k_heads || !g->lin_v_heads || !g->lin_k_dim || !g->lin_v_dim
                || g->lin_v_heads % g->lin_k_heads))
            pn_die("%s: invalid linear-attention geometry in layer %u", path, l);
        if (g->kind > PN_LAYER_LINEAR)
            pn_die("%s: invalid layer kind %u in layer %u", path, g->kind, l);
        if (g->kv_from != l && (g->kv_from > l || s->kv_from != g->kv_from
                                || s->n_kv_heads != g->n_kv_heads
                                || s->head_dim != g->head_dim || s->window != g->window))
            pn_die("%s: layer %u reads layer %u's cache, which is not an earlier "
                   "layer of its shape with a cache of its own", path, l, g->kv_from);
    }

    {   /* the decode reader count is per file: see pn_model.main_type. The
         * cold tensor is not streamed, so it has no say in it, and nor have
         * the image encoder's (v.*), which no decode step reads. */
        double bytes[PN_TYPE_COUNT] = { 0 };
        for (uint32_t i = 0; i < m->hdr.n_tensors; i++) {
            const pn_tensor_desc *d = &m->descs[i];
            if (d->n_dims < 2 || d->type >= PN_TYPE_COUNT) continue;
            if ((const char *)m->map + m->hdr.data_off + d->offset == m->cold) continue;
            if (!strncmp(d->name, "v.", 2)) continue;
            bytes[d->type] += (double)d->nbytes;
        }
        m->main_type = PN_F32;
        for (uint32_t t = 1; t < PN_TYPE_COUNT; t++)
            if (bytes[t] > bytes[m->main_type]) m->main_type = t;
    }

    const pn_tensor_desc *embedding_desc = find_desc(m, "embedding");
    m->embedding  = pn_bind(m, "embedding");
    if (embedding_desc->n_dims != 2 || m->embedding.cols != m->hidden
        || m->embedding.rows < m->vocab)
        pn_die("%s: embedding is [%u,%u], expected at least [%u,%u]", path,
               m->embedding.rows, m->embedding.cols, m->vocab, m->hidden);
    m->final_norm = pn_bind_vector(m, "final_norm", m->hidden);
    m->headless   = m->dec.recipe == 2 && !pn_param_u32_or(m, "tie_embeddings", 0)
                    && !pn_has_tensor(m, "lm_head");
    m->lm_head    = pn_param_u32_or(m, "tie_embeddings", 0) || m->headless
                        ? m->embedding : pn_bind(m, "lm_head");
    const pn_tensor_desc *head_desc = find_desc(m, m->lm_head.name);
    if (head_desc->n_dims != 2 || m->lm_head.cols != m->hidden || m->lm_head.rows < m->vocab)
        pn_die("%s: lm_head is [%u,%u], expected at least [%u,%u]", path,
               m->lm_head.rows, m->lm_head.cols, m->vocab, m->hidden);
    /* Some embeddings are padded past the tokenizer's last token - to a power
     * of two, or to a round 248320 - and those rows were never trained.
     * Trimming the lm_head to the vocab is what keeps them out of the softmax,
     * and it is also the width c->logits is allocated at. */
    if (m->lm_head.rows > m->vocab) m->lm_head.rows = m->vocab;

    m->embed_scale = pn_param_f32_or(m, "embed_scale", 1.0f);
    m->softcap     = pn_param_f32_or(m, "logit_softcap", 0.0f);
    m->bidir = pn_param_u32_or(m, "bidirectional", 0);
    m->kv_f32 = m->bidir && pn_param_u32_or(m, "kv_f32", 0) && !getenv("PN_KV16");
    m->embed_dim = m->hidden;
    if (pn_has_tensor(m, "embed_proj")) {
        const pn_tensor_desc *proj_desc = find_desc(m, "embed_proj");
        m->embed_proj = pn_bind(m, "embed_proj");
        if (proj_desc->n_dims != 2 || m->embed_proj.cols != m->hidden)
            pn_die("%s: embed_proj has %u columns, expected %u", path,
                   m->embed_proj.cols, m->hidden);
        m->embed_dim = m->embed_proj.rows;
    }
    if (m->dec.recipe == 2) bind_decide(m, path);
    if (pn_has_param(m, "tc.n_heads")) bind_token_heads(m, path);
    if (m->dec.recipe == 3) bind_set(m, path);
    pn_vision_load(m);
    bind_ocr(m, path);

    /* Advise the kernel we will stream the weights; the page cache holds the
     * whole model after the first pass. All but what held_back names: the
     * cold tensor, where read-ahead would bring in the neighbors of every
     * row a token touches, which are rows no token asked for, and the tower,
     * which a text-only run never reads at all. */
    find_tower(m);
    span s[2];
    int ns = held_back(m, s);
    size_t at = 0;
    for (int i = 0; i < ns; i++) {
        if (s[i].lo > at) pn_map_willneed((char *)m->map + at, s[i].lo - at);
        if (s[i].hi > at) at = s[i].hi;
    }
    if (at < m->map_size) pn_map_willneed((char *)m->map + at, m->map_size - at);
    if (m->cold) {
        span c = page_span(m, m->cold, m->cold_size);
        pn_map_random((char *)m->map + c.lo, c.hi - c.lo);
    }
}

/* ------------------------------------------------------------ metadata -- */

int pn_model_meta_at(const pn_model *m, uint32_t i, const char **key, const char **value) {
    const char *p = (const char *)m->map + m->hdr.meta_off, *end = p + m->hdr.meta_size;
    if (!m->hdr.meta_size) return 0;
    for (uint32_t n = 0; p < end; n++) {
        const char *k = p, *kz = memchr(k, 0, (size_t)(end - k));
        if (!kz) return 0;
        const char *v = kz + 1, *vz = v < end ? memchr(v, 0, (size_t)(end - v)) : NULL;
        if (!vz) return 0;
        if (n == i) { *key = k; *value = v; return 1; }
        p = vz + 1;
    }
    return 0;
}

const char *pn_model_meta(const pn_model *m, const char *key) {
    const char *k, *v;
    for (uint32_t i = 0; pn_model_meta_at(m, i, &k, &v); i++)
        if (!strcmp(k, key)) return v;
    return NULL;
}

void pn_model_free(pn_model *m) {
    if (!m) return;
    if (m->tok) pn_tok_free(m->tok);
    pn_vision_free(m);
    free(m->layers);
    free(m->dec.cal);
    if (m->ocr) pn_ocr_free(m->ocr);
    free(m->ocr);
    if (m->map) pn_unmap(m->map, m->map_size);
    memset(m, 0, sizeof *m);
}

/* ----------------------------------------------------------- prefault -- */

/* One line, redrawn in place. Warming is the only part of startup that takes
 * seconds, and fifteen seconds of blinking cursor reads as a hang.
 *
 * Only on a terminal: a pipe or a redirect wants the summary line and not
 * forty carriage returns, and the same test covers `pinfer ... > out.txt`. */
static void warm_progress(size_t done, size_t total, double ms) {
    static const int W = 24;
    if (done > total) done = total;          /* the last page, counted whole */
    double frac = total ? (double)done / (double)total : 1.0;
    int fill = (int)(frac * W + 0.5);
    if (fill > W) fill = W;
    double mbs = ms > 0 ? (done / 1e6) / (ms / 1e3) : 0.0;
    double eta = mbs > 0 ? ((total - done) / 1e6) / mbs : 0.0;
    char bar[32];
    for (int i = 0; i < W; i++) bar[i] = i < fill ? '#' : '.';
    bar[W] = 0;
    fprintf(stderr, "\rpinfer: warming [%s] %3.0f%%  %4zu/%zu MB  %6.0f MB/s  eta %4.1fs ",
            bar, frac * 100.0, done / 1000000, total / 1000000, mbs, eta);
    fflush(stderr);
}

/* Read the weights into page cache before the first token. On a machine whose
 * storage is slower than its RAM - a board booting off an SD card at 90 MB/s -
 * the first token otherwise pays for the whole model coming off the card,
 * which reads as the runtime being slow rather than the storage. */
double pn_model_prefault(pn_model *m) {
    const volatile char *p = (const char *)m->map;
    int tty = pn_is_tty(2);
    /* The read has to actually happen, so the accumulator is volatile-fed and
     * the compiler cannot drop the loop. */
    volatile uint64_t acc = 0;
    double t0 = pn_time_ms(), next = t0;
    /* The cold tensor stays on the storage it came from (pn_bind_cold), the
     * tower waits for an image, and the bar and the rate count only what is
     * read. */
    span s[2];
    int ns = held_back(m, s);
    size_t total = m->map_size - m->hdr.data_off, done = 0;
    for (int k = 0; k < ns; k++) total -= s[k].hi - s[k].lo;
    for (size_t i = m->hdr.data_off; i < m->map_size; i += 4096) {
        int skip = 0;
        for (int k = 0; k < ns; k++) skip |= i >= s[k].lo && i < s[k].hi;
        if (skip) continue;
        acc += (uint64_t)p[i];
        done += 4096;
        /* checking the clock every page costs more than the page does; on a
         * slow card 1 MB is still a visible step */
        if (tty && ((i - m->hdr.data_off) & 0xFFFFF) == 0) {
            double now = pn_time_ms();
            if (now >= next) { warm_progress(done, total, now - t0); next = now + 100.0; }
        }
    }
    (void)acc;
    double ms = pn_time_ms() - t0;
    if (tty) {
        warm_progress(total, total, ms);
        fputc('\r', stderr);
        for (int i = 0; i < 96; i++) fputc(' ', stderr);
        fputc('\r', stderr);
        fflush(stderr);
    }
    return ms > 0 ? (total / 1e6) / (ms / 1e3) : 0.0;
}

/* What one more token of context costs. A full-attention layer grows by one
 * k and one v row of fp16; a windowed layer reuses a ring slot and a short
 * conv carries a fixed number of rows, so neither costs anything per extra
 * token. This is the number that decides which model fits a 4 GB board. */
size_t pn_kv_bytes_per_token(const pn_model *m) {
    size_t b = 0;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const pn_layer_geom *g = &m->geom[l];
        if (g->kind == PN_LAYER_ATTN && g->window == 0 && g->kv_from == l)
            b += (size_t)2 * g->n_kv_heads * g->head_dim * sizeof(uint16_t);
    }
    return b;
}

/* What the KV cache holds at its fullest whatever the context: a windowed
 * layer's ring and the chunk of headroom every cached layer carries past
 * its length (pn_ctx_new sizes both). The full-attention layers' part of the
 * headroom is counted here too, so the cache at a context of n is this plus
 * n * pn_kv_bytes_per_token. */
static uint64_t kv_fixed_bytes(const pn_model *m) {
    uint64_t b = 0, chunk = pn_chunk_for(m);
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const pn_layer_geom *g = &m->geom[l];
        if (g->kind != PN_LAYER_ATTN || g->kv_from != l) continue;
        uint64_t row = (uint64_t)2 * g->n_kv_heads * g->head_dim * sizeof(uint16_t);
        b += row * (g->window ? g->window + chunk : chunk);
    }
    return b;
}

uint64_t pn_state_bytes(const pn_model *m) {
    uint64_t b = 0;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const pn_layer_geom *g = &m->geom[l];
        if (g->kind != PN_LAYER_CONV && g->kind != PN_LAYER_LINEAR) continue;
        b += (uint64_t)(g->conv_width - 1) * g->conv_channels * sizeof(float);
        if (g->kind == PN_LAYER_LINEAR)
            b += (uint64_t)g->lin_v_heads * g->lin_k_dim * g->lin_v_dim * sizeof(float);
    }
    return b;
}

uint64_t pn_cache_bytes(const pn_model *m, uint32_t ctx) {
    return kv_fixed_bytes(m) + (uint64_t)pn_kv_bytes_per_token(m) * ctx + pn_state_bytes(m);
}

/* The context a file gets when -c names none.
 *
 * What the file needs. High reasoning effort is twice the file's medium
 * budget (gen.think.budget, or PN_THINK_BUDGET), and the prompt and the
 * answer after the trace need room of their own: 4096 is serve's old whole
 * context. So a reasoning file wants 2 x budget + 4096, 16384 at a budget of
 * 6144 and 10240 at Gemma 4's 3072; a file that does not reason has never
 * needed more than `base` (serve's 4096, the command line's 8192), and a
 * reasoning file never gets less. All of it held to the file's max_seq_len.
 *
 * What the board holds. The cache is mapped lazily (pn_ctx_new), so a short
 * chat pays for its own length only, but a long trace touches every row of
 * it, and once the cache and the weights outgrow RAM the board swaps. So
 * the cache at the wanted context, plus the whole file as resident (as
 * core/image.c counts it), plus a reserve for the rest, must fit what the OS
 * had available as the file was mapped (m->mem_avail, read before its first
 * page: Windows stops counting a page once it is in the working set, so a
 * figure read after the prefault has lost the file already, and taking the
 * file off that one as well would count it twice; pinfer.h has the
 * numbers). Where it does not fit, the context shrinks to what does, down
 * to PN_CTX_FLOOR, serve's 4096 that every file already ran with. The
 * cost per token is the engine's own per-layer geometry, so a hybrid
 * (Qwen3.5's 12 KB a token, LFM2's 16) keeps its whole context where a
 * dense file of the same size (K2-Horizon-3.7B's 144 KB, 2.4 GB at 16384)
 * is cut. README, "How long a context is", has what each file gets on a
 * 4 GB Pi 5.
 *
 * The reserve, PN_CTX_RESERVE, is the rest of the process and slack for
 * the kernel. Granite 4.2-3b served a 12688-token prompt and 1827 tokens at
 * high effort on pi5c, a 4 GB Pi 5 (2026-10-20): it held 101 MB of anonymous
 * memory past its 14515 cache rows (scratch, logits, the request), and with
 * 285 MB of MemAvailable left over the kernel had begun to trim, 457 pages
 * swapped out in the run. So 100 MB for the process and 300 MB of slack;
 * at 400 the same request, on the 13568 that left, swapped no page out.
 *
 * A small board. That reserve is a 4 GB board's, more than a Zero 2 W has
 * available in all, so the floor and what is under it are weighed on the
 * terms core/head.c weighs the head's sketch on, which were measured on a
 * Pi 3B+ and a Zero 2 W: the part of the file a token reads
 * (pn_model_hot_bytes), the cache, what the drafter chat and serve run with
 * holds at its longest (pn_draft_bytes), and pn_head_slack, 16 MiB for the
 * rest of the process and 32 MiB for the kernel. The floor stays wherever
 * those fit it. Where they do not, the context is the round number of rows
 * they do fit, and never under PN_CTX_MIN, where the line says that a long
 * reply may swap. A token reads 292 MB of Granite 4.0-350m and a row of its
 * cache is 28 KB, so the 347-368 MB a Zero 2 W had available (2026-10-26)
 * leave it room for a few hundred rows at most, and it gets 1024.
 *
 * PN_CTX_MIN holds a chat turn, its template and default system prompt
 * included. tests/draftwork's eight prompts, at each file's own sampling and
 * three seeds, through the seven files README's Pi 3B+ table runs (reasoning
 * off), took 352 rows at the median and 91-791 where the model ended its
 * turn (Granite's 138-440). Three of the 162 went past 1024: MiniCPM5-1B's
 * quote once, at 1056 (that file gets the floor on a Pi 3B+ and does not
 * fit a Zero at all), and two of SmolLM2-135M's that ran on, to 3429 rows
 * and into its 8192 (2026-10-26). */
#define PN_CTX_FLOOR   4096u
#define PN_CTX_MIN     1024u
#define PN_CTX_RESERVE ((uint64_t)400 << 20)

uint32_t pn_ctx_default(const pn_model *m, uint32_t base) {
    pn_think_spec th;
    uint32_t want = base;
    if (pn_model_kind(m) == PN_KIND_LM && (pn_chat_think_spec(m->chat_id, 1, NULL, &th)
                                           || pn_chat_think_spec(m->chat_id, 0, NULL, &th))) {
        float b = pn_gen_default(m, 1, "budget", PN_THINK_BUDGET, NULL);
        uint32_t need = b > 0 && b < 1e6f ? 2u * (uint32_t)b + 4096u : base;
        if (need > want) want = need;
    }
    if (want > m->max_seq_len) want = m->max_seq_len;

    /* An encoder shares one layer's cache among all (pn_ctx_new), which the
     * per-token figure does not describe; they are small and read short
     * inputs, so they keep `base`. */
    uint64_t per = pn_kv_bytes_per_token(m), avail = m->mem_avail;
    if (m->bidir || per == 0 || avail == 0) return want;
    uint64_t fixed = kv_fixed_bytes(m), file = m->map_size;
    uint64_t taken = file + PN_CTX_RESERVE;          /* 64 bits: no wrap on a 32-bit board */
    uint64_t room = avail > taken ? avail - taken : 0;           /* what the cache may use */
    uint64_t fit = room > fixed ? (room - fixed) / per : 0;
    if (fit >= want) return want;

    uint32_t least = want < PN_CTX_FLOOR ? want : PN_CTX_FLOOR;
    if (fit >= least) {
        uint32_t ctx = (uint32_t)fit & ~255u;                    /* a round number */
        if (ctx < least) ctx = least;
        fprintf(stderr, "pinfer: context %u, not %u: that needs a %.2f GB KV cache, and %.2f GB "
                        "available less the %.2f GB file and %.2f GB for the rest leaves %.2f "
                        "(-c sets it)\n",
                ctx, want, (fixed + (double)per * want) / 1e9, avail / 1e9, file / 1e9,
                PN_CTX_RESERVE / 1e9, room / 1e9);
        return ctx;
    }

    /* The floor and under it, on a small board's terms (above). */
    uint64_t hot = pn_model_hot_bytes(m);
    uint64_t rest = pn_draft_bytes(m, PN_DRAFT_DEFAULT, 1) + pn_head_slack();
    uint64_t at_least = hot + pn_cache_bytes(m, least) + rest;
    if (at_least <= avail) {
        if (least < want)
            fprintf(stderr, "pinfer: context %u, not %u: that needs a %.2f GB KV cache, and %.2f GB "
                            "available less the %.2f GB file and %.2f GB for the rest leaves %.2f; "
                            "%u fits beside the %.2f GB of the file a token reads (-c sets it)\n",
                    least, want, (fixed + (double)per * want) / 1e9, avail / 1e9, file / 1e9,
                    PN_CTX_RESERVE / 1e9, room / 1e9, least, hot / 1e9);
        return least;
    }
    uint64_t under = hot + pn_cache_bytes(m, 0) + rest;
    uint64_t rows = avail > under ? (avail - under) / per : 0;
    uint32_t smallest = least < PN_CTX_MIN ? least : PN_CTX_MIN;
    uint32_t ctx = rows > smallest ? (uint32_t)rows & ~255u : smallest;
    if (ctx < smallest) ctx = smallest;
    fprintf(stderr, "pinfer: context %u, not %u: at %u the cache (%.0f MB), the %.0f MB of the file "
                    "a token reads, the drafter and the rest (%.0f) come to %.0f MB, and %.0f MB is "
                    "available, room for %llu rows",
            ctx, want, least, pn_cache_bytes(m, least) / 1e6, hot / 1e6, rest / 1e6,
            at_least / 1e6, avail / 1e6, (unsigned long long)rows);
    if (ctx > rows) fprintf(stderr, "; %u is the least a chat turn needs, so a long reply may swap", ctx);
    fprintf(stderr, " (-c sets it)\n");
    return ctx;
}
