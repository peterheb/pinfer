/* Steering vectors and LoRA adapters.
 *
 * Two hook points, both decided once and called unconditionally by forward.c:
 * a steering vector is added to the residual stream after a layer's FFN
 * residual add, which is HuggingFace's output_hidden_states[l+1], and a LoRA
 * target adds (alpha/rank) * B(A x) after the base matmul that owns it.
 *
 * Ownership. A `pn_lora` owns everything it needs - the mapping, the bound
 * targets, the descriptor lookup table and its scratch - and nothing is
 * written into the model, so one mapped model can serve requests carrying
 * different adapters. The lookup goes the other way instead: a `pn_tensor`'s
 * name points into the file's descriptor table, so subtracting the table's
 * base recovers the descriptor index in O(1) and the adapter's own array
 * turns that into a target with no string compare in the forward pass. One
 * `pn_lora` is used by one context at a time; its scratch is not shared.
 *
 * A bad adapter is a bad request, not a bad build: the server takes both
 * paths from a JSON field, so every failure here prints one line and returns
 * NULL rather than killing the process.
 */
#include "pinfer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

static void *afail(const char *path, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "pinfer: %s: ", path);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    return NULL;
}

static void *map_file(const char *path, size_t *size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return afail(path, "%s", strerror(errno));
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size <= 0) {
        close(fd);
        return afail(path, "empty file");
    }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return afail(path, "mmap: %s", strerror(errno));
    *size = (size_t)st.st_size;
    return p;
}

static void hex32(const uint8_t *d, char *out) {
    static const char h[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { out[2 * i] = h[d[i] >> 4]; out[2 * i + 1] = h[d[i] & 15]; }
    out[64] = 0;
}

/* ------------------------------------------------------ steering: .pnv -- */

struct pn_steer {
    void       *map;
    size_t      map_size;
    pnv_header  hdr;
    const pnv_entry *ent;
    const float *v;            /* [n_entries][hidden], entry order */
};

pn_steer *pn_steer_load(const char *path, const pn_model *m) {
    size_t size;
    void *map = map_file(path, &size);
    if (!map) return NULL;

    pnv_header h;
    if (size < sizeof h) {
        munmap(map, size);
        return afail(path, "%zu bytes, too short for a .pnv header", size);
    }
    memcpy(&h, map, sizeof h);
    const char *why = NULL;
    char msg[256];
    if (h.magic != PNV_MAGIC) why = "not a .pnv file (magic)";
    else if (h.version != 1) {
        snprintf(msg, sizeof msg, "format version %u, this build reads 1", h.version);
        why = msg;
    } else if (h.hidden != m->hidden || h.n_layers != m->n_layers) {
        snprintf(msg, sizeof msg,
                 "built for hidden %u x %u layers, %s is hidden %u x %u layers",
                 h.hidden, h.n_layers, m->hdr.name, m->hidden, m->n_layers);
        why = msg;
    } else if (h.data_off < sizeof h + (uint64_t)h.n_entries * sizeof(pnv_entry) ||
               h.data_off + (uint64_t)h.n_entries * h.hidden * 4 > size) {
        why = "truncated: the vector data runs past the end of the file";
    }
    if (why) { munmap(map, size); return afail(path, "%s", why); }

    pn_steer *s = pn_alloc(sizeof *s);
    s->map = map;
    s->map_size = size;
    s->hdr = h;
    s->ent = (const pnv_entry *)((const char *)map + sizeof h);
    s->v   = (const float *)((const char *)map + h.data_off);
    for (uint32_t i = 0; i < h.n_entries; i++) {
        uint32_t layer = s->ent[i].layer;
        if (layer >= m->n_layers) {
            pn_steer_free(s);
            return afail(path, "entry %u names layer %u, the model has %u",
                         i, layer, m->n_layers);
        }
    }
    /* The name is informational - a vector trained on one checkpoint is often
     * meant to be tried on another - so a mismatch is a note, not a refusal. */
    if (strncmp(h.model, m->hdr.name, sizeof h.model) != 0)
        fprintf(stderr, "pinfer: %s: computed on '%.*s', applying to '%s'\n",
                path, (int)sizeof h.model, h.model, m->hdr.name);
    return s;
}

void pn_steer_free(pn_steer *s) {
    if (!s) return;
    munmap(s->map, s->map_size);
    free(s);
}

void pn_ctx_set_steer(pn_ctx *c, const pn_steer *s, float scale) {
    c->steer = s;
    c->steer_scale = scale;
}

typedef struct { float *x; const float *v; float k; uint32_t hidden; } steer_job;

/* One flat axpy over the chunk: the same vector against every token, so the
 * index walks the vector and wraps at each token boundary. */
static void steer_axpy(void *ud, uint32_t i0, uint32_t i1) {
    steer_job *j = ud;
    uint32_t h = j->hidden;
    for (uint32_t i = i0; i < i1; ) {
        uint32_t o = i % h, n = h - o;
        if (i + n > i1) n = i1 - i;
        for (uint32_t q = 0; q < n; q++) j->x[i + q] += j->k * j->v[o + q];
        i += n;
    }
}

void pn_steer_apply(pn_ctx *c, uint32_t l, uint32_t T) {
    const pn_steer *s = c->steer;
    if (!s || c->steer_scale == 0.0f) return;
    pn_act_drop(c);
    uint32_t hidden = c->m->hidden, n = T * hidden;
    for (uint32_t i = 0; i < s->hdr.n_entries; i++) {
        if (s->ent[i].layer != l) continue;
        float k = c->steer_scale * s->ent[i].scale;
        if (k == 0.0f) continue;
        steer_job j = { c->x, s->v + (size_t)i * hidden, k, hidden };
        pn_parallel_for(n, n, steer_axpy, &j);
    }
}

/* ---------------------------------------------------------- LoRA: .pna -- */

typedef struct { pn_tensor a, b; } lora_target;   /* A [rank, cols], B [rows, rank_pad] */

struct pn_lora {
    void       *map;
    size_t      map_size;
    pna_header  hdr;
    float       scale;        /* alpha / rank */
    uint32_t    n_desc;       /* entries in by_desc: the base's tensor count */
    int32_t    *by_desc;      /* descriptor index -> target, or -1 */
    lora_target *tg;
    float *t;                 /* [chunk][rank]      A x                 */
    float *tp;                /* [chunk][rank_pad]  the same, zero-padded */
    float *u;                 /* [chunk][rows_max]  B (A x)            */
};

static int32_t desc_index(const pn_model *m, const char *name) {
    for (uint32_t i = 0; i < m->hdr.n_tensors; i++)
        if (!strcmp(m->descs[i].name, name)) return (int32_t)i;
    return -1;
}

pn_lora *pn_lora_load(const char *path, pn_model *m) {
    size_t size;
    void *map = map_file(path, &size);
    if (!map) return NULL;

    pna_header h;
    if (size < sizeof h) {
        munmap(map, size);
        return afail(path, "%zu bytes, too short for a .pna header", size);
    }
    memcpy(&h, map, sizeof h);
    uint64_t table = sizeof h + (uint64_t)h.n_targets * sizeof(pna_target);
    char msg[256];
    const char *why = NULL;
    if (h.magic != PNA_MAGIC) why = "not a .pna file (magic)";
    else if (h.version != 1) {
        snprintf(msg, sizeof msg, "format version %u, this build reads 1", h.version);
        why = msg;
    } else if (h.n_targets == 0) why = "no targets";
    else if (h.rank == 0 || h.rank_pad < h.rank || h.rank_pad % PN_QK) {
        snprintf(msg, sizeof msg, "rank %u / rank_pad %u is not a rank padded to %u",
                 h.rank, h.rank_pad, (unsigned)PN_QK);
        why = msg;
    } else if (h.data_off < table || h.data_off > size) why = "truncated target table";
    if (why) { munmap(map, size); return afail(path, "%s", why); }

    if (memcmp(h.base_digest, m->hdr.digest, 32) != 0) {
        char want[65], got[65];
        hex32(h.base_digest, want);
        hex32(m->hdr.digest, got);
        munmap(map, size);
        return afail(path, "built against base digest %s, but %s has digest %s "
                           "(re-export the adapter, or convert the base again)",
                     want, m->hdr.name, got);
    }

    pn_lora *a = pn_alloc(sizeof *a);
    a->map = map;
    a->map_size = size;
    a->hdr = h;
    a->scale = h.alpha / (float)h.rank;
    a->n_desc = m->hdr.n_tensors;
    a->by_desc = pn_alloc((size_t)a->n_desc * sizeof(int32_t));
    memset(a->by_desc, 0xFF, (size_t)a->n_desc * sizeof(int32_t));   /* -1 */
    a->tg = pn_alloc((size_t)h.n_targets * sizeof(lora_target));

    const pna_target *tt = (const pna_target *)((const char *)map + sizeof h);
    const char *data = (const char *)map + h.data_off;
    uint64_t avail = size - h.data_off;
    uint32_t rows_max = 0;

    for (uint32_t i = 0; i < h.n_targets; i++) {
        char name[65];
        memcpy(name, tt[i].name, 64);
        name[64] = 0;
        int32_t di = desc_index(m, name);
        if (di < 0) {
            pn_lora_free(a, m);
            return afail(path, "target '%s' is not a tensor of %s", name, m->hdr.name);
        }
        if (a->by_desc[di] >= 0) {
            pn_lora_free(a, m);
            return afail(path, "target '%s' appears twice", name);
        }
        const pn_tensor_desc *d = &m->descs[di];
        uint32_t rows = (uint32_t)d->dims[0];
        uint32_t cols = (uint32_t)(d->n_dims > 1 ? d->dims[1] : 1);
        if (tt[i].type != PN_F32 && tt[i].type != PN_Q8_0) {
            pn_lora_free(a, m);
            return afail(path, "target '%s': type %s, expected f32 or q8_0",
                         name, pn_type_name(tt[i].type));
        }
        if (tt[i].type != PN_F32 && (cols % PN_QK)) {
            pn_lora_free(a, m);
            return afail(path, "target '%s': %u columns is not a multiple of %u",
                         name, cols, (unsigned)PN_QK);
        }
        uint64_t na = (uint64_t)h.rank * pn_row_bytes(tt[i].type, cols);
        uint64_t nb = (uint64_t)rows   * pn_row_bytes(tt[i].type, h.rank_pad);
        if (tt[i].off_a + na > avail || tt[i].off_b + nb > avail ||
            tt[i].off_a + na > tt[i].off_b) {
            pn_lora_free(a, m);
            return afail(path, "target '%s': A/B run past the end of the file", name);
        }
        lora_target *g = &a->tg[i];
        /* No name on A and B: pn_lora_apply keys off the base file's
         * descriptor table, so a nameless tensor can never find a target and
         * the matmuls below cannot recurse into this function. */
        g->a = (pn_tensor){ data + tt[i].off_a, tt[i].type, h.rank, cols, NULL };
        g->b = (pn_tensor){ data + tt[i].off_b, tt[i].type, rows, h.rank_pad, NULL };
        a->by_desc[di] = (int32_t)i;
        if (rows > rows_max) rows_max = rows;
    }

    size_t C = pn_chunk_for(m);       /* the most columns a forward hands over */
    a->t  = pn_alloc(C * h.rank * sizeof(float));
    a->tp = pn_alloc(C * h.rank_pad * sizeof(float));  /* pad stays zero */
    a->u  = pn_alloc(C * rows_max * sizeof(float));
    fprintf(stderr, "pinfer: %s: rank %u, alpha %g, %u targets\n",
            path, h.rank, (double)h.alpha, h.n_targets);
    return a;
}

void pn_lora_free(pn_lora *a, pn_model *m) {
    (void)m;
    if (!a) return;
    munmap(a->map, a->map_size);
    free(a->by_desc);
    free(a->tg);
    free(a->t); free(a->tp); free(a->u);
    free(a);
}

typedef struct { float *out; const float *u; float k; } acc_job;

static void lora_acc(void *ud, uint32_t i0, uint32_t i1) {
    acc_job *j = ud;
    for (uint32_t i = i0; i < i1; i++) j->out[i] += j->k * j->u[i];
}

void pn_lora_apply(pn_ctx *c, float *out, const float *x, const pn_tensor *w, uint32_t T) {
    const pn_lora *a = c->lora;
    if (!a || !w->name) return;
    const pn_model *m = c->m;
    /* w->name points into the mapped descriptor table, and `name` is the
     * first field of a descriptor, so the difference is the index times the
     * struct size. The modulo rejects anything that did not come from there. */
    size_t off = (size_t)(w->name - m->descs[0].name);
    if (off % sizeof(pn_tensor_desc)) return;
    size_t di = off / sizeof(pn_tensor_desc);
    if (di >= a->n_desc) return;
    int32_t ti = a->by_desc[di];
    if (ti < 0) return;

    const lora_target *g = &a->tg[ti];
    uint32_t rank = a->hdr.rank, rp = a->hdr.rank_pad, n = T * w->rows;

    pn_matmul(c, a->t, x, &g->a, T);
    for (uint32_t i = 0; i < T; i++)
        memcpy(a->tp + (size_t)i * rp, a->t + (size_t)i * rank, rank * sizeof(float));
    pn_matmul(c, a->u, a->tp, &g->b, T);

    acc_job j = { out, a->u, a->scale };
    pn_act_drop(c);
    pn_parallel_for(n, n, lora_acc, &j);
}
