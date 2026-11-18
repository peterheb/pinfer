/* Structural validation for an mmap'd .pnf file.
 *
 * A mapping only makes the bytes cheap to address; it does not make an offset
 * in those bytes trustworthy.  Keep all arithmetic as checked extents until
 * every table has been proved to lie inside the mapping.  model.c may then
 * use the format structs in place without putting a bounds branch in a hot
 * tensor lookup.
 */
#include "pnf.h"
#include "tokdata.h"
#include "utf8.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

/* These are format sanity limits, not model-shape limits.  The engine holds
 * 64 text layers and 64 vision layers; 4096 descriptors leaves considerably
 * more than twenty tensors per layer.  Current tokenizers are below 300k.
 * Bounds here also keep a hostile file from turning validation and tokenizer
 * index construction into unbounded work or allocation. */
#define PN_FILE_MAX_PARAMS  4096u
#define PN_FILE_MAX_TENSORS 4096u
#define PN_FILE_MAX_VOCAB   1048576u
#define PN_FILE_MAX_MERGES  2097152u

static int bad(char *why, size_t cap, const char *fmt, ...) {
    if (cap) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(why, cap, fmt, ap);
        va_end(ap);
        why[cap - 1] = 0;
    }
    return 0;
}

/* [off, off + count * width) is inside a size-byte object, without ever
 * evaluating either multiplication or addition when it would overflow. */
static int extent(size_t size, uint64_t off, uint64_t count, uint64_t width) {
    return off <= size && (!width || count <= ((uint64_t)size - off) / width);
}

static uint32_t u32_at(const unsigned char *p) {
    uint32_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

static int tokenizer(const unsigned char *blob, size_t size, char *why, size_t cap) {
    pn_tok_hdr h;
    if (size < sizeof h) return bad(why, cap, "tokenizer header is truncated");
    memcpy(&h, blob, sizeof h);
    if (h.magic != PN_TOK_MAGIC) return bad(why, cap, "bad tokenizer magic");
    if (!h.n_vocab || h.n_vocab > PN_FILE_MAX_VOCAB)
        return bad(why, cap, "tokenizer vocabulary count %u is out of range", h.n_vocab);
    if (h.n_merges > PN_FILE_MAX_MERGES)
        return bad(why, cap, "tokenizer merge count %u is out of range", h.n_merges);
    if (h.n_added > h.n_vocab)
        return bad(why, cap, "tokenizer has %u added tokens for a vocabulary of %u",
                   h.n_added, h.n_vocab);

    /* The writer lays these sections consecutively.  Requiring that layout
     * rules out overlaps and also guarantees the alignment of the u32 tables
     * before tokenizer.c views them in place. */
    uint64_t at = sizeof h;
    if (h.off_offsets != at || !extent(size, at, (uint64_t)h.n_vocab + 1, 4))
        return bad(why, cap, "tokenizer offset table is outside the blob");
    at += ((uint64_t)h.n_vocab + 1) * 4;
    if (h.off_flags != at || !extent(size, at, h.n_vocab, 1))
        return bad(why, cap, "tokenizer flag table is outside the blob");
    at += h.n_vocab;
    if (at > UINT64_MAX - 7) return bad(why, cap, "tokenizer table size overflows");
    at = (at + 7) & ~(uint64_t)7;
    if (h.off_merges != at || !extent(size, at, h.n_merges, sizeof(pn_merge)))
        return bad(why, cap, "tokenizer merge table is outside the blob");
    at += (uint64_t)h.n_merges * sizeof(pn_merge);
    if (h.off_added != at || !extent(size, at, h.n_added, 4))
        return bad(why, cap, "tokenizer added-token table is outside the blob");
    at += (uint64_t)h.n_added * 4;
    if (h.off_strings != at || !extent(size, at, h.strings_size, 1)
        || at + h.strings_size != size)
        return bad(why, cap, "tokenizer string pool is outside the blob");

    const unsigned char *offs = blob + h.off_offsets;
    uint32_t prev = u32_at(offs);
    if (prev != 0) return bad(why, cap, "tokenizer string offsets do not start at zero");
    for (uint32_t i = 0; i < h.n_vocab; i++) {
        uint32_t next = u32_at(offs + (size_t)(i + 1) * 4);
        if (next < prev || next > h.strings_size)
            return bad(why, cap, "tokenizer string offset %u is out of range", i + 1);
        prev = next;
    }
    if (prev != h.strings_size)
        return bad(why, cap, "tokenizer string offsets do not cover the string pool");

    const unsigned char *flags = blob + h.off_flags;
    for (uint32_t i = 0; i < h.n_vocab; i++) {
        if (flags[i] & ~(PN_TF_ADDED | PN_TF_SPECIAL | PN_TF_BYTE | PN_TF_LSTRIP | PN_TF_RSTRIP))
            return bad(why, cap, "tokenizer token %u has unknown flags", i);
        /* only a token carved out of the text whole can take its neighbours */
        if ((flags[i] & (PN_TF_LSTRIP | PN_TF_RSTRIP)) && !(flags[i] & PN_TF_ADDED))
            return bad(why, cap, "tokenizer token %u strips whitespace but is not added", i);
    }

    for (uint32_t i = 0; i < h.n_merges; i++) {
        pn_merge m;
        memcpy(&m, blob + h.off_merges + (size_t)i * sizeof m, sizeof m);
        if (m.a >= h.n_vocab || m.b >= h.n_vocab || m.ab >= h.n_vocab)
            return bad(why, cap, "tokenizer merge %u contains an invalid token id", i);
    }
    for (uint32_t i = 0; i < h.n_added; i++) {
        uint32_t id = u32_at(blob + h.off_added + (size_t)i * 4);
        if (id >= h.n_vocab || !(flags[id] & PN_TF_ADDED))
            return bad(why, cap, "tokenizer added-token entry %u is invalid", i);
    }
    return 1;
}

static int row_size(uint32_t type, uint32_t cols, uint64_t *out) {
    uint64_t nb;
    switch (type) {
    case PN_F32:
        *out = (uint64_t)cols * 4;
        return 1;
    case PN_Q8_0:
        if (cols % PN_QK) return 0;
        nb = cols / PN_QK;
        *out = ((2 * nb + 15) & ~(uint64_t)15) + nb * PN_QK;
        return 1;
    case PN_Q4_1:
        if (cols % PN_QK) return 0;
        nb = cols / PN_QK;
        *out = ((4 * nb + 15) & ~(uint64_t)15) + nb * (PN_QK / 2);
        return 1;
    case PN_Q4_0:
        if (cols % PN_QK) return 0;
        nb = cols / PN_QK;
        *out = ((2 * nb + 15) & ~(uint64_t)15) + nb * (PN_QK / 2);
        return 1;
    case PN_Q4_K:
    case PN_Q6_K:
        if (cols % PN_QK_K) return 0;
        *out = (uint64_t)(cols / PN_QK_K)
             * (type == PN_Q4_K ? PN_Q4K_BB : PN_Q6K_BB);
        return 1;
    default:
        return 0;                 /* PN_BF16 is reserved and has no row layout */
    }
}

/* The model's name goes onto the terminal and into serve's JSON as it
 * stands, so it is text that needs no escaping in either: UTF-8 with no
 * control character (C0, DEL or C1), quote or backslash. Every file of the
 * tree's 333 has a plain ASCII name. */
static int name_ok(const char *s) {
    size_t n = strlen(s);
    for (size_t i = 0; i < n;) {
        unsigned char c = (unsigned char)s[i];
        int k = pn_utf8_char(s + i, n - i);
        if (k < 0 || c < 0x20 || c == 0x7F || c == '"' || c == '\\'
            || (c == 0xC2 && (unsigned char)s[i + 1] < 0xA0))
            return 0;
        i += (size_t)k;
    }
    return 1;
}

int pn_pnf_validate(const void *file, size_t size, char *why, size_t why_size) {
    const unsigned char *p = file;
    pn_header h;
    if (!file || size < sizeof h) return bad(why, why_size, "too short to be a .pnf file");
    memcpy(&h, p, sizeof h);
    if (h.magic != PN_MAGIC) return bad(why, why_size, "not a .pnf file");
    if (h.version != PN_VERSION)
        return bad(why, why_size, "format version %u, this build reads %u",
                   h.version, PN_VERSION);
    if (!memchr(h.arch, 0, sizeof h.arch))
        return bad(why, why_size, "architecture name is not terminated");
    if (!memchr(h.name, 0, sizeof h.name))
        return bad(why, why_size, "model name is not terminated");
    if (!name_ok(h.name))
        return bad(why, why_size, "model name is not plain text: it holds a control character, "
                   "a quote, a backslash or a byte that is not UTF-8");
    if (!h.arch[0]) return bad(why, why_size, "architecture name is empty");
    if (h.n_params > PN_FILE_MAX_PARAMS)
        return bad(why, why_size, "parameter count %u is out of range", h.n_params);
    if (!h.n_tensors || h.n_tensors > PN_FILE_MAX_TENSORS)
        return bad(why, why_size, "tensor count %u is out of range", h.n_tensors);
    if (h.weight_type >= PN_TYPE_COUNT || h.weight_type == PN_BF16)
        return bad(why, why_size, "unknown main weight type %u", h.weight_type);
    if (h.quant_source > PN_SRC_MERGED)
        return bad(why, why_size, "unknown quantization source %u", h.quant_source);

    /* The fixed tables have one canonical, consecutive layout. */
    uint64_t at = sizeof h;
    if (h.params_off != at || !extent(size, at, h.n_params, sizeof(pn_param)))
        return bad(why, why_size, "parameter table is outside the file");
    at += (uint64_t)h.n_params * sizeof(pn_param);
    if (h.tensors_off != at || !extent(size, at, h.n_tensors, sizeof(pn_tensor_desc)))
        return bad(why, why_size, "tensor descriptor table is outside the file");
    at += (uint64_t)h.n_tensors * sizeof(pn_tensor_desc);
    if (h.tok_off != at || !extent(size, at, h.tok_size, 1))
        return bad(why, why_size, "tokenizer blob is outside the file");
    if (!tokenizer(p + h.tok_off, (size_t)h.tok_size, why, why_size)) return 0;
    at += h.tok_size;

    if (h.meta_size) {
        if (h.meta_off != at || !extent(size, at, h.meta_size, 1))
            return bad(why, why_size, "metadata table is outside the file");
        const unsigned char *q = p + h.meta_off, *end = q + h.meta_size;
        while (q < end) {
            const unsigned char *z = memchr(q, 0, (size_t)(end - q));
            if (!z) return bad(why, why_size, "metadata key is not terminated");
            q = z + 1;
            z = q < end ? memchr(q, 0, (size_t)(end - q)) : NULL;
            if (!z) return bad(why, why_size, "metadata value is not terminated");
            q = z + 1;
        }
        at += h.meta_size;
    } else if (h.meta_off) {
        return bad(why, why_size, "empty metadata table has a nonzero offset");
    }
    if (h.data_off < at || h.data_off > size || (h.data_off & 63))
        return bad(why, why_size, "tensor data offset is invalid");

    for (uint32_t i = 0; i < h.n_params; i++) {
        pn_param v;
        memcpy(&v, p + h.params_off + (size_t)i * sizeof v, sizeof v);
        if (!memchr(v.key, 0, sizeof v.key) || !v.key[0])
            return bad(why, why_size, "parameter %u has an invalid key", i);
        if (v.kind > PN_PARAM_F32)
            return bad(why, why_size, "parameter '%s' has unknown kind %u", v.key, v.kind);
        if (v.kind == PN_PARAM_F32 && !isfinite(v.v.f))
            return bad(why, why_size, "parameter '%s' is not finite", v.key);
    }

    uint64_t payload = (uint64_t)size - h.data_off, previous_end = 0;
    for (uint32_t i = 0; i < h.n_tensors; i++) {
        pn_tensor_desc d;
        memcpy(&d, p + h.tensors_off + (size_t)i * sizeof d, sizeof d);
        if (!memchr(d.name, 0, sizeof d.name) || !d.name[0])
            return bad(why, why_size, "tensor %u has an invalid name", i);
        if (d.n_dims < 1 || d.n_dims > 2)
            return bad(why, why_size, "tensor '%s' has %u dimensions; expected one or two",
                       d.name, d.n_dims);
        if (!d.dims[0] || d.dims[0] > UINT32_MAX
            || (d.n_dims == 2 && (!d.dims[1] || d.dims[1] > UINT32_MAX))
            || d.dims[2] || d.dims[3])
            return bad(why, why_size, "tensor '%s' has invalid dimensions", d.name);
        if (d.n_dims == 1 && d.type != PN_F32)
            return bad(why, why_size, "one-dimensional tensor '%s' is not f32", d.name);
        uint32_t rows = d.n_dims == 1 ? 1 : (uint32_t)d.dims[0];
        uint32_t cols = d.n_dims == 1 ? (uint32_t)d.dims[0] : (uint32_t)d.dims[1];
        uint64_t rb;
        if (!row_size(d.type, cols, &rb))
            return bad(why, why_size, "tensor '%s' has an invalid type or row width", d.name);
        if (rows && rb > UINT64_MAX / rows)
            return bad(why, why_size, "tensor '%s' byte size overflows", d.name);
        uint64_t expected = rb * rows;
        if (d.nbytes != expected)
            return bad(why, why_size, "tensor '%s' byte size is %llu, expected %llu", d.name,
                       (unsigned long long)d.nbytes, (unsigned long long)expected);
        if ((d.offset & 63) || d.offset < previous_end || d.offset > payload
            || d.nbytes > payload - d.offset)
            return bad(why, why_size, "tensor '%s' lies outside or overlaps the payload", d.name);
        previous_end = d.offset + d.nbytes;
    }
    return 1;
}
