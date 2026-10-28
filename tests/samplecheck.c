/* The sampler, against what it is defined to be.
 *
 *     ./tests/samplecheck [tests/sample/golden.txt]
 *
 * First the repetition penalty on its own: every id in the context moves its
 * logit once - divided by the penalty when the logit is positive, multiplied
 * when it is negative - however many times the id is there, and an id that
 * is not there keeps its logit (core/sampler.c, pn_sample, says why once and
 * not once per occurrence). Here the draw is greedy, so the vector pn_sample
 * was handed shows what the penalty did. A penalty of 2 keeps every expected
 * value exact in binary, so each comparison is an equality, and an id
 * penalised three times instead of once reads 8 times smaller, not 2.
 *
 * Then what pn_sampler_answer and pn_sampler_reset stand for: an answer
 * closed by pn_sampler_answer is context to the next one, the same as a
 * prompt that holds it, and a reset sampler is a new one. Compared as whole
 * distributions, bit for bit.
 *
 * Then, with the table named, the whole distribution a draw is taken from,
 * pn_sampler_dist's, against what transformers makes of the same logits,
 * prompt, answer and settings (tests/sampleref.py wrote the table and says how):
 * the same candidates, each probability within 2e-5 of transformers'. Model
 * cards' settings among them, and the cases where pinfer's search goes past
 * the 1024 most likely. And on each, 500 draws of pn_sample itself, none of
 * which may land on an id transformers gives no probability.
 */
#include "pinfer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define V 8

static int g_bad;

/* `three` is in the history three times, `once` once, `never` not at all;
 * every id but the first two must come back as it went in. */
static void penalty_once(const char *what, int32_t three, int32_t once, int32_t never) {
    static const float logit[V] = { 3.0f, -2.0f, 1.5f, -0.5f, 4.0f, -6.0f, 0.75f, -1.25f };
    pn_sampler_cfg cfg = { .temperature = 0.0f, .top_p = 1.0f, .repeat_penalty = 2.0f,
                           .presence_penalty = 0.0f, .seed = 1 };
    pn_sampler *s = pn_sampler_new(&cfg, V);
    const int32_t hist[] = { three, once, three, three };    /* interleaved */
    for (size_t i = 0; i < sizeof hist / sizeof *hist; i++) pn_sampler_accept(s, hist[i]);

    float l[V];
    memcpy(l, logit, sizeof l);
    pn_sample(s, l);
    for (int32_t i = 0; i < V; i++) {
        float want = logit[i];
        if (i == three || i == once) want = logit[i] > 0 ? logit[i] / 2.0f : logit[i] * 2.0f;
        if (l[i] != want) {
            printf("FAIL %s: id %d (%s) has logit %g after the penalty, want %g\n", what,
                   (int)i, i == three ? "seen 3 times" : i == once ? "seen once" :
                   i == never ? "never seen" : "not in the history", (double)l[i], (double)want);
            g_bad++;
        }
    }
    pn_sampler_free(s);
}

/* The distribution of `s` over penalty_once's logits, ids and probabilities. */
static uint32_t dist_of(pn_sampler *s, int32_t *id, float *p) {
    static const float logit[V] = { 3.0f, -2.0f, 1.5f, -0.5f, 4.0f, -6.0f, 0.75f, -1.25f };
    float l[V];
    memcpy(l, logit, sizeof l);
    return pn_sampler_dist(s, l, id, p, V);
}

static void answer_and_reset(void) {
    pn_sampler_cfg cfg = { .temperature = 1.0f, .top_p = 1.0f, .repeat_penalty = 1.3f,
                           .presence_penalty = 0.7f, .seed = 1 };
    const int32_t prompt[] = { 1, 2 }, first[] = { 3, 4 }, second[] = { 4, 6 };
    const int32_t both[] = { 1, 2, 3, 4 };
    pn_sampler *a = pn_sampler_new(&cfg, V), *b = pn_sampler_new(&cfg, V),
               *c = pn_sampler_new(&cfg, V);
    /* a: an answer, then the next; b: the first answer as prompt; c: a reset first */
    pn_sampler_context(a, prompt, 2);
    for (int i = 0; i < 2; i++) pn_sampler_accept(a, first[i]);
    pn_sampler_answer(a);
    pn_sampler_context(b, both, 4);
    pn_sampler_accept(c, 5); pn_sampler_accept(c, 7); pn_sampler_context(c, first, 2);
    pn_sampler_reset(c);
    pn_sampler_context(c, both, 4);
    for (int i = 0; i < 2; i++) {
        pn_sampler_accept(a, second[i]);
        pn_sampler_accept(b, second[i]);
        pn_sampler_accept(c, second[i]);
    }
    int32_t ia[V], ib[V], ic[V];
    float pa[V], pb[V], pc[V];
    uint32_t na = dist_of(a, ia, pa), nb = dist_of(b, ib, pb), nc = dist_of(c, ic, pc);
    if (na != nb || memcmp(ia, ib, na * sizeof *ia) || memcmp(pa, pb, na * sizeof *pa)) {
        printf("FAIL an answer closed by pn_sampler_answer is not the next one's context\n");
        g_bad++;
    }
    if (nc != nb || memcmp(ic, ib, nc * sizeof *ic) || memcmp(pc, pb, nc * sizeof *pc)) {
        printf("FAIL pn_sampler_reset leaves something of what came before\n");
        g_bad++;
    }
    pn_sampler_free(a); pn_sampler_free(b); pn_sampler_free(c);
}

/* ---------------------------------------------------------------- table -- */

typedef struct {
    char           what[256];
    pn_sampler_cfg cfg;
    uint32_t       n;            /* the vocabulary */
    float         *logits;
    int32_t       *prompt, *hist;
    int            n_prompt, n_hist;
    float         *want;         /* transformers' probability per id, 0 = none */
    uint32_t       n_want;
} tcase;

static int g_line;

static void die(const char *why) {
    printf("FAIL golden table, line %d: %s\n", g_line, why);
    exit(1);
}

/* The case's line `key ...` when the next line is one, its fields after it */
static char *field(char **at, const char *key) {
    char *line = *at, *end = strchr(line, '\n');
    if (!end) die("the file ends inside a case");
    *end = 0;
    *at = end + 1;
    g_line++;
    size_t n = strlen(key);
    if (strncmp(line, key, n) || (line[n] != ' ' && line[n] != 0)) die(key);
    return line + n;
}

static void parse_logits(tcase *c, char *p) {
    char *e;
    c->n = (uint32_t)strtoul(p, &e, 10);
    if (e == p || !c->n || c->n > 1u << 20) die("a vocabulary size");
    c->logits = malloc(c->n * sizeof *c->logits);
    uint32_t i = 0;
    for (p = e; i < c->n;) {
        while (*p == ' ') p++;
        float v;
        if (!strncmp(p, "-inf", 4)) { v = -INFINITY; e = p + 4; }   /* msvcrt's strtof reads no inf */
        else v = strtof(p, &e);
        if (e == p) die("fewer logits than the size");
        unsigned long k = 1;
        if (*e == '*') { p = e + 1; k = strtoul(p, &e, 10); if (e == p) die("a count"); }
        if (k > c->n - i) die("more logits than the size");
        while (k--) c->logits[i++] = v;
        p = e;
    }
}

/* A line of ids, the prompt's or the answer's */
static int32_t *parse_ids(char *p, int *n) {
    int32_t *ids = malloc((strlen(p) / 2 + 1) * sizeof *ids);
    *n = 0;
    for (char *e;; p = e) {
        long t = strtol(p, &e, 10);
        if (e == p) break;
        ids[(*n)++] = (int32_t)t;
    }
    return ids;
}

static void parse_want(tcase *c, char *p) {
    char *e;
    c->n_want = (uint32_t)strtoul(p, &e, 10);
    if (e == p) die("a count of candidates");
    c->want = calloc(c->n, sizeof *c->want);
    uint32_t seen = 0;
    for (p = e;; p = e) {
        unsigned long a = strtoul(p, &e, 10), b = a;
        if (e == p) break;
        if (*e == '-') { p = e + 1; b = strtoul(p, &e, 10); }
        if (*e != ':' || b < a || b >= c->n) die("a candidate");
        p = e + 1;
        float v = strtof(p, &e);
        if (e == p || !(v > 0)) die("a probability");
        for (unsigned long i = a; i <= b; i++) c->want[i] = v;
        seen += (uint32_t)(b - a + 1);
    }
    if (seen != c->n_want) die("a candidate count that is not the list's");
}

static void run(const tcase *c) {
    int32_t *id = malloc(c->n * sizeof *id);
    float *p = malloc(c->n * sizeof *p), *l = malloc(c->n * sizeof *l);
    float *got = calloc(c->n, sizeof *got);
    pn_sampler *s = pn_sampler_new(&c->cfg, c->n);
    pn_sampler_context(s, c->prompt, c->n_prompt);
    for (int i = 0; i < c->n_hist; i++) pn_sampler_accept(s, c->hist[i]);

    memcpy(l, c->logits, c->n * sizeof *l);
    uint32_t n = pn_sampler_dist(s, l, id, p, c->n);
    if (n > c->n) n = c->n;
    for (uint32_t i = 0; i < n; i++)
        if (p[i] > 0) got[id[i]] = p[i];
    int bad = 0;
    for (uint32_t i = 0; i < c->n; i++) {
        float w = c->want[i], g = got[i];
        if (fabsf(g - w) <= 2e-5f * w) continue;
        if (bad++ < 4)
            printf("FAIL %s: id %u has probability %g, transformers %g\n", c->what, i,
                   (double)g, (double)w);
    }
    if (bad > 4) printf("FAIL %s: %d ids in all\n", c->what, bad);

    /* the draw: every one from the candidates, and greedy their one */
    int strays = 0, stray = -1;
    for (int d = 0; d < 500; d++) {
        memcpy(l, c->logits, c->n * sizeof *l);
        int32_t t = pn_sample(s, l);
        if (t < 0 || (uint32_t)t >= c->n || !(c->want[t] > 0)) { strays++; stray = t; }
    }
    if (strays) {
        printf("FAIL %s: %d of 500 draws are ids transformers gives no probability, %d "
               "among them\n", c->what, strays, (int)stray);
        bad++;
    }
    g_bad += bad > 0;
    pn_sampler_free(s);
    free(id); free(p); free(l); free(got);
}

static int table(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { printf("FAIL cannot open %s\n", path); return 0; }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)size + 2);
    size_t got = fread(buf, 1, (size_t)size, f);
    fclose(f);
    if (got != (size_t)size) { printf("FAIL cannot read %s\n", path); return 0; }
    buf[size] = '\n';
    buf[size + 1] = 0;

    int cases = 0;
    for (char *at = buf; *at;) {
        if (*at == '#' || *at == '\n') {                  /* a comment or blank */
            char *end = strchr(at, '\n');
            at = end ? end + 1 : at + strlen(at);
            g_line++;
            continue;
        }
        tcase c = {0};
        char *w = field(&at, "case");
        snprintf(c.what, sizeof c.what, "%s", *w ? w + 1 : w);
        char *p = field(&at, "cfg"), *e;
        float v[6];
        for (int i = 0; i < 6; i++, p = e) {
            v[i] = strtof(p, &e);
            if (e == p) die("cfg");
        }
        c.cfg = (pn_sampler_cfg){ .temperature = v[0], .top_p = v[1], .top_k = (int)v[2],
                                  .min_p = v[3], .repeat_penalty = v[4],
                                  .presence_penalty = v[5], .seed = 1 };
        parse_logits(&c, field(&at, "logits"));
        c.prompt = parse_ids(field(&at, "prompt"), &c.n_prompt);
        c.hist = parse_ids(field(&at, "hist"), &c.n_hist);
        parse_want(&c, field(&at, "want"));
        run(&c);
        free(c.logits); free(c.prompt); free(c.hist); free(c.want);
        cases++;
    }
    free(buf);
    return cases;
}

int main(int argc, char **argv) {
    penalty_once("positive logit seen three times", 0, 1, 2);    /* 3 x3, -2 x1, 1.5 never */
    penalty_once("negative logit seen three times", 5, 4, 3);    /* -6 x3, 4 x1, -0.5 never */
    answer_and_reset();
    int cases = argc > 1 ? table(argv[1]) : 0;
    if (g_bad || (argc > 1 && !cases)) {
        printf("samplecheck: %d failed\n", g_bad);
        return 1;
    }
    printf("samplecheck: the repetition penalty moves each id in the context once");
    if (cases) printf(", and %d cases draw from transformers' distribution", cases);
    printf(", ok\n");
    return 0;
}
