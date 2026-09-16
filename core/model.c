/* The model file: map it, check it, hand the arch its tensors, and get the
 * bytes into page cache before the first token.
 *
 * Nothing here copies a weight. The whole file is mmap'd read-only and every
 * pn_tensor is a pointer into the mapping, which is why a 700 MB model starts
 * in the time it takes to read the header and why two processes sharing a
 * board share one copy of the weights.
 */
#include "pinfer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

/* ------------------------------------------------------------- params -- */

static const pn_param *find_param(const pn_model *m, const char *key) {
    for (uint32_t i = 0; i < m->hdr.n_params; i++)
        if (!strcmp(m->params[i].key, key)) return &m->params[i];
    return NULL;
}

int pn_has_param(const pn_model *m, const char *key) { return find_param(m, key) != NULL; }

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
    return t;
}

pn_tensor pn_bind_layer(pn_model *m, uint32_t l, const char *suffix) {
    char nm[80];
    snprintf(nm, sizeof nm, "l%u.%s", l, suffix);
    return pn_bind(m, nm);
}

/* RoPE tables are per (theta, dim) pair, not per layer: an architecture with
 * a different base for its sliding and full layers wants two tables, and one
 * with a uniform base wants one however many layers it has. */
uint32_t pn_add_rope(pn_model *m, float theta, uint32_t dim) {
    for (uint32_t i = 0; i < m->n_rope; i++)
        if (m->rope[i].theta == theta && m->rope[i].dim == dim) return i;
    if (m->n_rope == PN_MAX_ROPE) pn_die("too many rope tables");
    m->rope[m->n_rope].theta = theta;
    m->rope[m->n_rope].dim   = dim;
    return m->n_rope++;
}

/* --------------------------------------------------------------- load -- */

void pn_model_load(pn_model *m, const char *path) {
    memset(m, 0, sizeof *m);
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) pn_die("open %s: %s", path, strerror(errno));
    struct stat st;
    if (fstat(m->fd, &st) < 0) pn_die("fstat %s: %s", path, strerror(errno));
    m->map_size = (size_t)st.st_size;
    if (m->map_size < sizeof(pn_header)) pn_die("%s: too short to be a .pnf file", path);
    m->map = mmap(NULL, m->map_size, PROT_READ, MAP_PRIVATE, m->fd, 0);
    if (m->map == MAP_FAILED) pn_die("mmap %s: %s", path, strerror(errno));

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
    m->norm_groups = pn_param_u32_or(m, "norm_groups", 1);
    if (m->norm_groups == 0 || m->hidden % m->norm_groups)
        pn_die("%s: norm_groups=%u does not divide hidden=%u",
               path, m->norm_groups, m->hidden);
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

    m->tok = pn_tok_load((const char *)m->map + m->hdr.tok_off, m->hdr.tok_size,
                         m->pretok_id);

    m->arch->bind(m);

    /* Advise the kernel we will stream the weights; the page cache holds the
     * whole model after the first pass. */
    madvise(m->map, m->map_size, MADV_WILLNEED);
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
    free(m->layers);
    if (m->map) munmap(m->map, m->map_size);
    if (m->fd >= 0) close(m->fd);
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
    int tty = isatty(STDERR_FILENO);
    /* The read has to actually happen, so the accumulator is volatile-fed and
     * the compiler cannot drop the loop. */
    volatile uint64_t acc = 0;
    double t0 = pn_time_ms(), next = t0;
    for (size_t i = 0; i < n; i += 4096) {
        acc += (uint64_t)p[i];
        /* checking the clock every page costs more than the page does; on a
         * slow card 1 MB is still a visible step */
        if (tty && (i & 0xFFFFF) == 0) {
            double now = pn_time_ms();
            if (now >= next) { warm_progress(i, n, now - t0); next = now + 100.0; }
        }
    }
    (void)acc;
    double ms = pn_time_ms() - t0;
    if (tty) {
        warm_progress(n, n, ms);
        fputc('\r', stderr);
        for (int i = 0; i < 96; i++) fputc(' ', stderr);
        fputc('\r', stderr);
        fflush(stderr);
    }
    return ms > 0 ? (n / 1e6) / (ms / 1e3) : 0.0;
}

/* What one more token of context costs. A full-attention layer grows by one
 * k and one v row of fp16; a windowed layer reuses a ring slot and a short
 * conv carries a fixed number of rows, so neither costs anything per extra
 * token. This is the number that decides which model fits a 4 GB board. */
size_t pn_kv_bytes_per_token(const pn_model *m) {
    size_t b = 0;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const pn_layer_geom *g = &m->geom[l];
        if (g->kind == PN_LAYER_ATTN && g->window == 0)
            b += (size_t)2 * g->n_kv_heads * g->head_dim * sizeof(uint16_t);
    }
    return b;
}
