/* The model file: map it, check it, hand the arch its tensors, and get the
 * bytes into page cache before the first token.
 *
 * Nothing here copies a weight. The whole file is mmap'd read-only and every
 * pn_tensor is a pointer into the mapping, which is why a 700 MB model starts
 * in the time it takes to read the header and why two processes sharing a
 * board share one copy of the weights.
 */
#include "pinfer.h"
#include "os.h"
#include "vision.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------- params -- */

static const pn_param *find_param(const pn_model *m, const char *key) {
    for (uint32_t i = 0; i < m->hdr.n_params; i++)
        if (!strcmp(m->params[i].key, key)) return &m->params[i];
    return NULL;
}

int pn_has_param(const pn_model *m, const char *key) { return find_param(m, key) != NULL; }

int pn_model_kind(const pn_model *m) {
    if (pn_has_param(m, "embed.pool")) return PN_KIND_EMBED;
    if (pn_has_param(m, "rerank.yes")) return PN_KIND_RERANK;
    return PN_KIND_LM;
}

uint32_t pn_param_u32(const pn_model *m, const char *key) {
    const pn_param *p = find_param(m, key);
    if (!p) pn_die("%s: missing param '%s' (rerun pinfer-tools convert)", m->hdr.name, key);
    return p->kind == PN_PARAM_F32 ? (uint32_t)p->v.f : p->v.u;
}

int32_t pn_param_i32(const pn_model *m, const char *key) {
    const pn_param *p = find_param(m, key);
    if (!p) pn_die("%s: missing param '%s' (rerun pinfer-tools convert)", m->hdr.name, key);
    return p->kind == PN_PARAM_F32 ? (int32_t)p->v.f : p->v.i;
}

float pn_param_f32(const pn_model *m, const char *key) {
    const pn_param *p = find_param(m, key);
    if (!p) pn_die("%s: missing param '%s' (rerun pinfer-tools convert)", m->hdr.name, key);
    return p->kind == PN_PARAM_F32 ? p->v.f : (float)p->v.i;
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
    /* Which matmuls keep an fp32 input is the converter's decision, made by
     * measurement and written as a param beside the tensor's name; a name
     * too long for a param key has none. */
    char key[sizeof m->params[0].key];
    t.act_f32 = snprintf(key, sizeof key, "%s.act_f32", name) < (int)sizeof key
                && pn_param_u32_or(m, key, 0);
    return t;
}

/* The page-aligned span of the cold tensor, or an empty one. */
static void cold_span(const pn_model *m, size_t *lo, size_t *hi) {
    size_t pg = pn_page_size();
    *lo = *hi = 0;
    if (!m->cold) return;
    size_t a = (size_t)((const char *)m->cold - (const char *)m->map);
    *lo = a / pg * pg;
    *hi = (a + m->cold_size + pg - 1) / pg * pg;
    if (*hi > m->map_size) *hi = m->map_size;
}

pn_tensor pn_bind_cold(pn_model *m, const char *name) {
    pn_tensor t = pn_bind(m, name);
    if (m->cold) pn_die("%s: a second cold tensor '%s'; core keeps one", m->hdr.name, name);
    m->cold = t.data;
    m->cold_size = (size_t)t.rows * pn_row_bytes(t.type, t.cols);
    return t;
}

pn_tensor pn_bind_layer(pn_model *m, uint32_t l, const char *suffix) {
    char nm[80];
    snprintf(nm, sizeof nm, "l%u.%s", l, suffix);
    return pn_bind(m, nm);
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
 * passed in, because a checkpoint states it once for the whole model. That
 * does mean an architecture with two thetas gets the same scaling on both;
 * no checkpoint in the family this engine reads does otherwise, and the
 * converter refuses a per-layer-type `rope_parameters` that carries one, so
 * the case cannot arrive silently.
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
 * each a spread of wavelengths rather than one end of the band. Qwen2-VL's
 * contiguous blocks are a layout no file here uses, so a file asking for
 * them is refused rather than read as this one. Absent params leave every
 * axis 0, a plain rope. */
static void rope_mrope(const pn_model *m, pn_rope_spec *s) {
    uint32_t st = pn_param_u32_or(m, "rope_mrope_t", 0);
    uint32_t sh = pn_param_u32_or(m, "rope_mrope_h", 0);
    uint32_t sw = pn_param_u32_or(m, "rope_mrope_w", 0);
    if (!st && !sh && !sw) return;
    if (!pn_param_u32_or(m, "rope_mrope_interleaved", 0))
        pn_die("%s: mrope in contiguous sections is not a layout this build knows",
               m->hdr.name);
    if (st + sh + sw != s->dim / 2)
        pn_die("%s: mrope sections %u+%u+%u do not cover the %u frequencies of a "
               "%u-lane rotary", m->hdr.name, st, sh, sw, s->dim / 2, s->dim);
    for (uint32_t i = 0; i < s->dim / 2; i++)
        s->axis[i] = (i % 3 == 1 && i < 3 * sh) ? 1 : (i % 3 == 2 && i < 3 * sw) ? 2 : 0;
}

uint32_t pn_add_rope(pn_model *m, float theta, uint32_t dim) {
    pn_rope_spec s;
    memset(&s, 0, sizeof s);
    s.theta = theta;
    s.dim   = dim;
    s.factor = 1.0f;
    s.attn_factor = 1.0f;
    s.truncate = 1;
    rope_scaling(m, &s);
    rope_mrope(m, &s);
    for (uint32_t i = 0; i < m->n_rope; i++)
        if (same_rope(&m->rope[i], &s)) return i;
    if (m->n_rope == PN_MAX_ROPE) pn_die("too many rope tables");
    m->rope[m->n_rope] = s;
    return m->n_rope++;
}

/* --------------------------------------------------------------- load -- */

void pn_model_load(pn_model *m, const char *path) {
    memset(m, 0, sizeof *m);
    const char *why = "";
    if (!(m->map = pn_map_file(path, &m->map_size, &why))) pn_die("%s: %s", path, why);
    if (m->map_size < sizeof(pn_header)) pn_die("%s: too short to be a .pnf file", path);

    memcpy(&m->hdr, m->map, sizeof(pn_header));
    if (m->hdr.magic != PN_MAGIC)
        pn_die("%s: not a .pnf file (build one with `pinfer-tools convert`)", path);
    if (m->hdr.version != PN_VERSION)
        pn_die("%s: format version %u, this build reads %u "
               "(rerun `pinfer-tools convert`)", path, m->hdr.version, PN_VERSION);

    if (m->hdr.meta_size && m->hdr.meta_off + m->hdr.meta_size > m->map_size)
        pn_die("%s: metadata table runs past the end of the file", path);
    m->params = (const pn_param *)((const char *)m->map + m->hdr.params_off);
    m->descs  = (const pn_tensor_desc *)((const char *)m->map + m->hdr.tensors_off);
    m->arch = pn_arch_lookup(m->hdr.arch);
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
    if (m->n_layers > PN_MAX_LAYERS)
        pn_die("%s: %u layers, this build holds %u", path, m->n_layers, PN_MAX_LAYERS);

    m->pretok_id = pn_param_u32_or(m, "tok.pretok", 0);
    m->chat_id   = pn_param_u32_or(m, "tok.chat", 0);
    m->bos_id    = pn_has_param(m, "tok.bos") ? pn_param_i32(m, "tok.bos") : -1;
    m->n_eos     = pn_param_u32_or(m, "tok.n_eos", 0);
    if (m->n_eos > PN_MAX_EOS) m->n_eos = PN_MAX_EOS;
    for (uint32_t i = 0; i < m->n_eos; i++) {
        char k[16];
        snprintf(k, sizeof k, "tok.eos%u", i);
        m->eos[i] = pn_param_i32(m, k);
    }
    /* all three or none: a pad with no markers around it is a converter bug,
     * and a load that dies says so louder than a file read as text-only */
    m->img_pad = m->img_start = m->img_end = -1;
    if (pn_has_param(m, "image.pad")) {
        m->img_pad   = (int32_t)pn_param_u32(m, "image.pad");
        m->img_start = (int32_t)pn_param_u32(m, "image.start");
        m->img_end   = (int32_t)pn_param_u32(m, "image.end");
    }

    m->tok = pn_tok_load((const char *)m->map + m->hdr.tok_off, m->hdr.tok_size,
                         m->pretok_id);

    for (uint32_t l = 0; l < PN_MAX_LAYERS; l++) m->geom[l].kv_from = l;
    m->arch->bind(m);
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const pn_layer_geom *g = &m->geom[l], *s = &m->geom[g->kv_from];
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

    m->embedding  = pn_bind(m, "embedding");
    m->final_norm = pn_bind(m, "final_norm");
    m->lm_head    = pn_param_u32_or(m, "tie_embeddings", 0)
                        ? m->embedding : pn_bind(m, "lm_head");
    /* Some embeddings are padded past the tokenizer's last token - to a power
     * of two, or to a round 248320 - and those rows were never trained.
     * Trimming the lm_head to the vocab is what keeps them out of the softmax,
     * and it is also the width c->logits is allocated at. */
    if (m->lm_head.rows > m->vocab) m->lm_head.rows = m->vocab;

    m->embed_scale = pn_param_f32_or(m, "embed_scale", 1.0f);
    m->softcap     = pn_param_f32_or(m, "logit_softcap", 0.0f);
    m->bidir = pn_param_u32_or(m, "bidirectional", 0);
    m->embed_dim = m->hidden;
    if (pn_has_tensor(m, "embed_proj")) {
        m->embed_proj = pn_bind(m, "embed_proj");
        m->embed_dim = m->embed_proj.rows;
    }
    pn_vision_load(m);

    /* Advise the kernel we will stream the weights; the page cache holds the
     * whole model after the first pass. All but the cold tensor, which is
     * read a row at a time: read-ahead there would bring in the neighbours of
     * every row a token touches, which are rows no token asked for. */
    size_t lo, hi;
    cold_span(m, &lo, &hi);
    if (hi > lo) {
        pn_map_willneed(m->map, lo);
        if (hi < m->map_size)
            pn_map_willneed((char *)m->map + hi, m->map_size - hi);
        pn_map_random((char *)m->map + lo, hi - lo);
    } else {
        pn_map_willneed(m->map, m->map_size);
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
    const volatile char *p = (const char *)m->map + m->hdr.data_off;
    size_t n = m->map_size - m->hdr.data_off;
    int tty = pn_is_tty(2);
    /* The read has to actually happen, so the accumulator is volatile-fed and
     * the compiler cannot drop the loop. */
    volatile uint64_t acc = 0;
    double t0 = pn_time_ms(), next = t0;
    /* The cold tensor stays on the storage it came from (pn_bind_cold), and
     * the bar and the rate count only what is read. */
    size_t lo, hi;
    cold_span(m, &lo, &hi);
    lo = lo > m->hdr.data_off ? lo - m->hdr.data_off : 0;
    hi = hi > m->hdr.data_off ? hi - m->hdr.data_off : 0;
    size_t total = n - (hi - lo), done = 0;
    for (size_t i = 0; i < n; i += 4096) {
        if (i >= lo && i < hi) continue;
        acc += (uint64_t)p[i];
        done += 4096;
        /* checking the clock every page costs more than the page does; on a
         * slow card 1 MB is still a visible step */
        if (tty && (i & 0xFFFFF) == 0) {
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
