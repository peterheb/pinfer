/* Snapshot and restore, against the only definition that means anything: the
 * same context, run forward twice from the same point, has to produce the same
 * tokens and the same bits.
 *
 *     ./tests/snapcheck models/qwen3.5-0.8b.pnf [...]
 *
 * One model per family, because what a snapshot has to hold is exactly what
 * the families differ in - lfm2 carries conv rows, qwen3.5 a delta-rule state,
 * spark a ring per sliding layer - and a snapshot that quietly forgets one of
 * them still produces plausible text.
 *
 * Two sizes are checked separately, and both are checked from a position past
 * the end of the longest ring, where a window layer has begun overwriting
 * itself - before that point every snapshot is trivially right. A light one is
 * restored after exactly c->chunk tokens, the boundary it claims to be good
 * for; a full one after N_DIVERGE, which is past the longest chunk any backend
 * may ask for, so only the copied rings can make that come out right.
 */
#include "pinfer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>

#define N_PROMPT  40
#define N_GEN     20
#define N_DIVERGE (PN_CHUNK + 72)
#define CTX       2048

static int g_bad = 0;

static void fail(const char *what, const char *why) {
    printf("FAIL %s: %s\n", what, why);
    g_bad++;
}

static int32_t argmax(const float *logits, uint32_t vocab) {
    int32_t best = 0;
    for (uint32_t i = 1; i < vocab; i++) if (logits[i] > logits[best]) best = (int32_t)i;
    return best;
}

/* Greedy decode n tokens from wherever the context is, recording each step's
 * argmax and keeping the last distribution. Deliberately not pn_gen: this has
 * to exercise pn_forward and nothing else. */
/* `from` is the distribution the first token comes out of. It is passed in
 * rather than read from the context because c->logits is the last vector the
 * engine computed and a snapshot does not rewind it: a caller holds the logits
 * it was handed, which is exactly what pn_gen does. */
static void run(pn_ctx *c, const float *from, int n, int32_t *toks, float *last) {
    pn_model *m = c->m;
    const float *logits = from;
    for (int i = 0; i < n; i++) {
        toks[i] = argmax(logits, m->vocab);
        logits = pn_forward(c, &toks[i], 1, NULL);
    }
    if (last) memcpy(last, logits, (size_t)m->vocab * sizeof(float));
}

/* A divergence: n tokens that are not the continuation, fed as one forward,
 * which is how a draft arrives (core/generate.c) and how a prompt does. The
 * check is that a restore undoes whatever was written, and one forward writes
 * every row a chunk can; decoding them one at a time instead was 2/3 of this
 * check's 22 s on the desktop, for 456 throwaway steps per file (2026-10-19). */
static void diverge_by(pn_ctx *c, int n, int32_t *toks) {
    for (int i = 0; i < n; i++) toks[i] = (int32_t)((7919u * (unsigned)(i + 3)) % c->m->vocab);
    pn_forward(c, toks, (uint32_t)n, NULL);
}

static void same(const char *what, pn_model *m, int n, const int32_t *a, const int32_t *b,
                 const float *la, const float *lb) {
    for (int i = 0; i < n; i++)
        if (a[i] != b[i]) {
            char msg[128];
            snprintf(msg, sizeof msg, "token %d is %d, was %d", i, b[i], a[i]);
            fail(what, msg);
            return;
        }
    if (memcmp(la, lb, (size_t)m->vocab * sizeof(float)) != 0) {
        fail(what, "the same tokens, but the logits are not bit-identical");
        return;
    }
    printf("ok   %s: %d tokens and %u logits identical\n", what, n, m->vocab);
}

/* The longest window ring, i.e. the position past which a sliding layer has
 * started overwriting slots a snapshot might still want. Zero when every
 * attention layer sees the whole context. */
static uint32_t ring_cap(const pn_ctx *c) {
    uint32_t cap = 0;
    for (uint32_t l = 0; l < c->m->n_layers; l++)
        if (c->m->geom[l].window && c->kv[l].cap > cap) cap = c->kv[l].cap;
    return cap;
}

/* Snapshot at the context's current position, diverge by `diverge` tokens,
 * restore, and require the next N_GEN to be the same tokens and the same bits
 * as they were before the divergence. */
static void round_trip(const char *what, pn_ctx *c, int full, int diverge) {
    pn_model *m = c->m;
    uint32_t at = c->pos;
    int32_t a[N_GEN], b[N_GEN], *waste = pn_alloc((size_t)diverge * sizeof(int32_t));
    size_t vb = (size_t)m->vocab * sizeof(float);
    float *l0 = pn_alloc(vb), *la = pn_alloc(vb), *lb = pn_alloc(vb);
    memcpy(l0, c->logits, vb);

    pn_snap *s = pn_snap_new(c, full);
    pn_snap_take(s, c);
    run(c, l0, N_GEN, a, la);
    pn_snap_restore(c, s);
    if (c->pos != at) fail(what, "pos did not come back");

    diverge_by(c, diverge, waste);
    pn_snap_restore(c, s);
    run(c, l0, N_GEN, b, lb);
    same(what, m, N_GEN, a, b, la, lb);

    pn_snap_restore(c, s);
    memcpy(c->logits, l0, vb);
    pn_snap_free(s);
    free(waste); free(l0); free(la); free(lb);
}

/* Rewind by position alone, into the middle of what was fed: K good tokens,
 * then `diverge` wrong ones, then back to just after the good ones. That is
 * what a rejected draft does (core/generate.c), and on a model with window
 * layers it is sound for exactly c->chunk positions, so that is the distance
 * checked and one more has to be refused. */
static void rewind_trip(const char *what, pn_ctx *c, int diverge) {
    enum { K = 8 };
    pn_model *m = c->m;
    uint32_t at = c->pos;
    if (!pn_ctx_rewind(c, at)) {
        printf("     %s: this model rewinds through a snapshot only\n", what);
        return;
    }
    int32_t a[N_GEN], b[N_GEN], *waste = pn_alloc((size_t)diverge * sizeof(int32_t));
    size_t vb = (size_t)m->vocab * sizeof(float);
    float *l0 = pn_alloc(vb), *la = pn_alloc(vb), *lk = pn_alloc(vb), *lb = pn_alloc(vb);
    memcpy(l0, c->logits, vb);

    run(c, l0, N_GEN, a, la);
    if (!pn_ctx_rewind(c, at)) fail(what, "a rewind of N_GEN positions was refused");

    run(c, l0, K, b, lk);                 /* the same K tokens, and their logits */
    diverge_by(c, diverge, waste);        /* a different continuation */
    if (!pn_ctx_rewind(c, at + K)) fail(what, "a rewind into the fed run was refused");
    run(c, lk, N_GEN - K, b + K, lb);
    same(what, m, N_GEN, a, b, la, lb);

    int windowed = ring_cap(c) != 0;
    if (windowed) {
        /* the context has now been diverge + K past `at`, which is further
         * than a ring's slack whenever diverge is a whole chunk */
        if (c->hi - at > c->chunk && pn_ctx_rewind(c, at))
            fail(what, "a rewind past the ring's slack was allowed");
    }
    free(waste); free(l0); free(la); free(lk); free(lb);
}

/* Images, on a file with the image.* params. A snapshot holds no positions
 * and no image rows: an image below its position is the context's own
 * record, and a restore forgets the ones above it (core/forward.c, "images").
 * So: text up to the vision marker, a snapshot, image X and text after it,
 * a restore, and image Y and the same text, which has to be what a fresh
 * context computes for the whole prompt with Y in it - and not what X gave,
 * or the check tells nothing. The rows are made up: what is checked is
 * where they go and the positions they move, not what a picture says. */
/* An image's rows, made up, and as many DeepStack sets of them as the file
 * adds (North's three), each from its own seed */
static void image_rows(pn_image_embeds *e, const pn_model *m, uint32_t gh, uint32_t gw, float seed) {
    memset(e, 0, sizeof *e);
    e->n = gh * gw; e->gh = gh; e->gw = gw;
    e->digest = (uint64_t)(seed * 1000);
    size_t per = (size_t)e->n * m->hidden;
    e->rows = pn_alloc(per * sizeof(float));
    for (size_t i = 0; i < per; i++)
        e->rows[i] = 0.05f * sinf(seed * (float)(i % 977) + (float)(i / 977));
    e->n_deep = m->img_deep;
    if (!e->n_deep) return;
    e->deep = pn_alloc(e->n_deep * per * sizeof(float));
    for (size_t i = 0; i < e->n_deep * per; i++)
        e->deep[i] = 0.02f * cosf((seed + 0.7f * (float)(i / per)) * (float)(i % 613));
}

static void prompt_run(pn_ctx *c, const int32_t *t, uint32_t n, float *logits) {
    c->panel_order = 1;               /* as pn_gen_prompt runs a prompt */
    memcpy(logits, pn_forward(c, t, n, NULL), (size_t)c->m->vocab * sizeof(float));
    c->panel_order = 0;
}

static void image_trip(pn_ctx *c) {
    pn_model *m = c->m;
    enum { HEAD = 12, GH = 3, GW = 5, TAIL = 9 };
    uint32_t n = HEAD + GH * GW + TAIL;
    int32_t t[HEAD + GH * GW + TAIL], a[N_GEN], b[N_GEN], d[N_GEN];
    for (uint32_t i = 0; i < n; i++) t[i] = (int32_t)(1000 + 37 * i);
    t[HEAD - 1] = m->img_start;
    for (uint32_t i = HEAD; i < HEAD + GH * GW; i++) t[i] = m->img_pad;
    t[HEAD + GH * GW] = m->img_end;
    pn_image_embeds x, y;
    image_rows(&x, m, GH, GW, 1.3f);
    image_rows(&y, m, GH, GW, 2.9f);
    size_t vb = (size_t)m->vocab * sizeof(float);
    float *l0 = pn_alloc(vb), *lx = pn_alloc(vb), *ly = pn_alloc(vb), *lf = pn_alloc(vb);
    float *ga = pn_alloc(vb), *gb = pn_alloc(vb), *gd = pn_alloc(vb);

    pn_ctx_reset(c);
    prompt_run(c, t, HEAD, l0);
    pn_snap *s = pn_snap_new(c, 0);
    pn_snap_take(s, c);
    pn_ctx_add_image(c, HEAD, &x);
    prompt_run(c, t + HEAD, n - HEAD, lx);
    run(c, lx, N_GEN, a, ga);

    pn_snap_restore(c, s);
    if (c->n_img) fail("image, restored", "the restore kept an image past its position");
    pn_ctx_add_image(c, HEAD, &y);
    prompt_run(c, t + HEAD, n - HEAD, ly);
    run(c, ly, N_GEN, b, gb);

    pn_ctx_reset(c);
    pn_ctx_add_image(c, HEAD, &y);
    prompt_run(c, t, n, lf);
    run(c, lf, N_GEN, d, gd);
    if (!memcmp(lx, ly, vb)) fail("image", "two different images gave the same logits");
    same("image Y after a restore from image X, against Y cold", m, N_GEN, d, b, gd, gb);

    pn_ctx_reset(c);
    if (c->n_img) fail("image, reset", "a reset kept an image");
    pn_snap_free(s);
    pn_image_embeds_free(&x); pn_image_embeds_free(&y);
    free(l0); free(lx); free(ly); free(lf); free(ga); free(gb); free(gd);
}

static void check_file(const char *path) {
    pn_model m;
    pn_model_load(&m, path);
    pn_ctx *c = pn_ctx_new(&m, CTX);

    /* Long enough that every window layer has wrapped, so the ring case is
     * actually the ring case, and short enough to leave room to diverge. A
     * ring is its window plus a chunk whatever the context, so a window
     * longer than CTX (North-Micro-Vision's 4096) gets a context that fits. */
    uint32_t cap = ring_cap(c);
    uint32_t n_prompt = cap ? cap + 8 : N_PROMPT;
    uint32_t need = n_prompt + N_DIVERGE + N_GEN + 8;
    if (need > c->max_ctx) {
        pn_ctx_free(c);
        c = pn_ctx_new(&m, need);
    }
    if (need > c->max_ctx)
        pn_die("%s: context %u is too small for this check", path, c->max_ctx);

    printf("%s: %s, %u layers, vocab %u, ring %u, prompt %u\n",
           path, m.arch->name, m.n_layers, m.vocab, cap, n_prompt);

    int32_t *prompt = pn_alloc((size_t)n_prompt * sizeof(int32_t));
    for (uint32_t i = 0; i < n_prompt; i++) prompt[i] = (int32_t)((i + 1) % m.vocab);

    pn_ctx_reset(c);
    pn_forward(c, prompt, n_prompt, NULL);

    /* a chunk is exactly the slack a ring carries, so this is the boundary a
     * light snapshot claims to be good for and not a token inside it */
    round_trip("light, rewound a chunk", c, 0, c->chunk);
    /* after the snapshot checks have put the context back, and before the
     * full one, whose restore makes the rings whole again */
    rewind_trip("by position, rewound a chunk", c, (int)c->chunk);
    round_trip("full, rewound past any chunk", c, 1, N_DIVERGE);

    /* And what each costs, which is the whole reason for having two sizes. */
    pn_snap *light = pn_snap_new(c, 0), *full = pn_snap_new(c, 1);
    double ms[2];
    pn_snap *which[2] = { light, full };
    for (int k = 0; k < 2; k++) {
        pn_snap_take(which[k], c);            /* once to warm the pages */
        double t0 = pn_time_ms();
        for (int i = 0; i < 20; i++) pn_snap_take(which[k], c);
        ms[k] = (pn_time_ms() - t0) / 20.0;
    }
    printf("     pn_snap_take: light %.2f ms, full %.2f ms\n", ms[0], ms[1]);
    if (pn_model_image_tokens(&m)) image_trip(c);

    pn_snap_free(light);
    pn_snap_free(full);
    free(prompt);
    pn_ctx_free(c);
    pn_model_free(&m);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: tests/snapcheck <model.pnf> [...]\n");
        return 1;
    }
    printf("backend: %s\n", pn_backend_name);
    for (int i = 1; i < argc; i++) {
        if (access(argv[i], R_OK) != 0) { printf("skip %s: not here\n", argv[i]); continue; }
        check_file(argv[i]);
    }
    printf("%s: %d failures\n", g_bad ? "FAIL" : "ok", g_bad);
    return g_bad != 0;
}
