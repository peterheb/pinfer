/* Malformed-file checks for the mmap boundary.  The fixture is the smallest
 * structurally valid .pnf: one u32 parameter, one one-float tensor and a
 * one-token tokenizer.  Each mutation must be rejected without reading past
 * the supplied length; check-pnf-sanitize runs the same cases under ASan and
 * UBSan. */
#include "pnf.h"
#include "tokdata.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { FILE_SIZE = 516, TOK_OFF = 416, TOK_SIZE = 81, DATA_OFF = 512 };

static _Alignas(8) unsigned char valid_file[FILE_SIZE];
static int checks;

static void put(void *dst, const void *src, size_t n) { memcpy(dst, src, n); }

static void build_valid(void) {
    pn_header h;
    memset(&h, 0, sizeof h);
    h.magic = PN_MAGIC;
    h.version = PN_VERSION;
    strcpy(h.arch, "llama");
    strcpy(h.name, "validator fixture");
    h.n_params = 1;
    h.n_tensors = 1;
    h.params_off = sizeof h;
    h.tensors_off = sizeof h + sizeof(pn_param);
    h.tok_off = TOK_OFF;
    h.tok_size = TOK_SIZE;
    h.data_off = DATA_OFF;
    h.weight_type = PN_F32;
    h.quant_source = PN_SRC_BF16;
    put(valid_file, &h, sizeof h);

    pn_param p;
    memset(&p, 0, sizeof p);
    strcpy(p.key, "vocab");
    p.kind = PN_PARAM_U32;
    p.v.u = 1;
    put(valid_file + h.params_off, &p, sizeof p);

    pn_tensor_desc d;
    memset(&d, 0, sizeof d);
    strcpy(d.name, "x");
    d.type = PN_F32;
    d.n_dims = 1;
    d.dims[0] = 1;
    d.nbytes = 4;
    put(valid_file + h.tensors_off, &d, sizeof d);

    pn_tok_hdr t;
    memset(&t, 0, sizeof t);
    t.magic = PN_TOK_MAGIC;
    t.n_vocab = 1;
    t.off_offsets = sizeof t;
    t.off_flags = sizeof t + 8;
    t.off_merges = 80;
    t.off_added = 80;
    t.off_strings = 80;
    t.strings_size = 1;
    put(valid_file + TOK_OFF, &t, sizeof t);
    uint32_t offs[2] = { 0, 1 };
    put(valid_file + TOK_OFF + sizeof t, offs, sizeof offs);
    valid_file[TOK_OFF + 80] = 'x';
}

static void want(int ok, const char *name, const unsigned char *p, size_t n) {
    char why[160];
    int got = pn_pnf_validate(p, n, why, sizeof why);
    checks++;
    if (!!got != !!ok) {
        fprintf(stderr, "pnfcheck: %s: got %s (%s)\n", name,
                got ? "valid" : "invalid", got ? "no error" : why);
        exit(1);
    }
}

#define MUTATE(name, statement) do {                         \
    _Alignas(8) unsigned char b[FILE_SIZE];                  \
    memcpy(b, valid_file, sizeof b);                         \
    statement;                                               \
    want(0, name, b, sizeof b);                              \
} while (0)

int main(void) {
    build_valid();
    want(1, "valid fixture", valid_file, sizeof valid_file);
    for (size_t n = 0; n < sizeof valid_file; n++)
        want(0, "every truncation", valid_file, n);

    MUTATE("unterminated arch", memset(((pn_header *)b)->arch, 'a', 32));
    MUTATE("unterminated name", memset(((pn_header *)b)->name, 'n', 64));
    /* the name is printed and put in JSON as it stands (pnf.c, name_ok) */
    MUTATE("a quote in the name", strcpy(((pn_header *)b)->name, "a\"b"));
    MUTATE("a backslash in the name", strcpy(((pn_header *)b)->name, "a\\b"));
    MUTATE("an escape in the name", strcpy(((pn_header *)b)->name, "a\x1b[2Jb"));
    MUTATE("DEL in the name", strcpy(((pn_header *)b)->name, "a\x7f" "b"));
    MUTATE("a C1 control in the name", strcpy(((pn_header *)b)->name, "a\xc2\x9b" "b"));
    MUTATE("a lone byte in the name", strcpy(((pn_header *)b)->name, "L\x98tographed"));
    MUTATE("a cut character ending the name", strcpy(((pn_header *)b)->name, "a\xe6\xa8"));
    {
        _Alignas(8) unsigned char b[FILE_SIZE];
        memcpy(b, valid_file, sizeof b);
        strcpy(((pn_header *)b)->name, "Qwen3.5-0.8B \xe6\xa8\xa1\xe5\x9e\x8b \xc2\xa0\xf0\x9f\x93\x84");
        want(1, "a UTF-8 name, a no-break space and an emoji in it", b, sizeof b);
    }
    MUTATE("parameter count", ((pn_header *)b)->n_params = UINT32_MAX);
    MUTATE("parameter offset", ((pn_header *)b)->params_off++);
    MUTATE("descriptor offset", ((pn_header *)b)->tensors_off++);
    MUTATE("tokenizer extent", ((pn_header *)b)->tok_size = UINT64_MAX);
    MUTATE("data alignment", ((pn_header *)b)->data_off++);
    MUTATE("main type", ((pn_header *)b)->weight_type = PN_BF16);
    MUTATE("quant source", ((pn_header *)b)->quant_source = UINT32_MAX);

    MUTATE("unterminated param key",
           memset(((pn_param *)(b + sizeof(pn_header)))->key, 'k', 32));
    MUTATE("parameter kind",
           ((pn_param *)(b + sizeof(pn_header)))->kind = UINT32_MAX);
    MUTATE("non-finite parameter", {
        pn_param *p = (pn_param *)(b + sizeof(pn_header));
        p->kind = PN_PARAM_F32;
        p->v.u = 0x7fc00000u;
    });

    MUTATE("unterminated tensor name",
           memset(((pn_tensor_desc *)(b + sizeof(pn_header) + sizeof(pn_param)))->name,
                  't', 64));
    MUTATE("tensor dimensions",
           ((pn_tensor_desc *)(b + sizeof(pn_header) + sizeof(pn_param)))->n_dims = 3);
    MUTATE("reserved dimension",
           ((pn_tensor_desc *)(b + sizeof(pn_header) + sizeof(pn_param)))->dims[3] = 1);
    MUTATE("one-dimensional quant tensor",
           ((pn_tensor_desc *)(b + sizeof(pn_header) + sizeof(pn_param)))->type = PN_Q8_0);
    MUTATE("partial quant block", {
        pn_tensor_desc *d = (pn_tensor_desc *)(b + sizeof(pn_header) + sizeof(pn_param));
        d->type = PN_Q8_0; d->n_dims = 2; d->dims[0] = 1; d->dims[1] = 33;
    });
    MUTATE("tensor byte count",
           ((pn_tensor_desc *)(b + sizeof(pn_header) + sizeof(pn_param)))->nbytes++);
    MUTATE("tensor alignment",
           ((pn_tensor_desc *)(b + sizeof(pn_header) + sizeof(pn_param)))->offset = 1);
    MUTATE("tensor extent",
           ((pn_tensor_desc *)(b + sizeof(pn_header) + sizeof(pn_param)))->offset = 64);

    MUTATE("tokenizer offset table", ((pn_tok_hdr *)(b + TOK_OFF))->off_offsets++);
    MUTATE("tokenizer vocabulary", ((pn_tok_hdr *)(b + TOK_OFF))->n_vocab = UINT32_MAX);
    MUTATE("tokenizer strings", ((pn_tok_hdr *)(b + TOK_OFF))->strings_size++);
    MUTATE("tokenizer string order", *(uint32_t *)(b + TOK_OFF + 64) = 2);
    MUTATE("tokenizer flag past the known ones", b[TOK_OFF + 72] = 32);
    MUTATE("lstrip on a token that is not added", b[TOK_OFF + 72] = PN_TF_LSTRIP);
    MUTATE("rstrip on a token that is not added", b[TOK_OFF + 72] = PN_TF_RSTRIP);
    {
        _Alignas(8) unsigned char b[FILE_SIZE];
        memcpy(b, valid_file, sizeof b);
        b[TOK_OFF + 72] = PN_TF_ADDED | PN_TF_LSTRIP | PN_TF_RSTRIP;
        want(1, "an added token that strips on both sides", b, sizeof b);
    }
    MUTATE("malformed metadata", {
        pn_header *h = (pn_header *)b;
        h->meta_off = TOK_OFF + TOK_SIZE; h->meta_size = 1;
        b[h->meta_off] = 'x';
    });

    /* A second fixture exercises the id-bearing nested tables. */
    {
        _Alignas(8) unsigned char b[FILE_SIZE];
        memcpy(b, valid_file, sizeof b);
        pn_tok_hdr *t = (pn_tok_hdr *)(b + TOK_OFF);
        t->n_merges = 1;
        t->off_added = 92;
        t->off_strings = 92;
        t->strings_size = 1;
        ((pn_header *)b)->tok_size = 93;
        ((pn_header *)b)->data_off = 576; /* still in the mapping, no payload */
        pn_tensor_desc *d = (pn_tensor_desc *)(b + sizeof(pn_header) + sizeof(pn_param));
        d->nbytes = 0;                    /* rejected before the tensor is relevant */
        pn_merge m = { 0, 0, 1 };
        put(b + TOK_OFF + 80, &m, sizeof m);
        want(0, "invalid merge id", b, sizeof b);
    }
    {
        _Alignas(8) unsigned char b[FILE_SIZE];
        memcpy(b, valid_file, sizeof b);
        pn_tok_hdr *t = (pn_tok_hdr *)(b + TOK_OFF);
        t->n_added = 1;
        t->off_strings = 84;
        t->strings_size = 1;
        ((pn_header *)b)->tok_size = 85;
        *(uint32_t *)(b + TOK_OFF + 80) = 1;
        want(0, "invalid added-token id", b, sizeof b);
    }

    /* Mutation smoke: accepted mutations are possible (padding and payload
     * bytes are opaque), but every one must remain a bounded parse. */
    for (size_t i = 0; i < sizeof valid_file; i++) {
        _Alignas(8) unsigned char b[FILE_SIZE];
        memcpy(b, valid_file, sizeof b);
        b[i] ^= (unsigned char)(0x5aU + i);
        char why[32];
        (void)pn_pnf_validate(b, sizeof b, why, sizeof why);
    }

    printf("pnfcheck: %d malformed-file checks passed\n", checks);
    return 0;
}
