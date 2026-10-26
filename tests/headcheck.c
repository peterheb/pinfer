/* The output head's sketch, decided when a context is made (core/head.c,
 * pn_head_plan): built where the board has room for it beside the file and
 * the cache, left out where it is a byte short, and either way greedy decode
 * gives the exact head's tokens.
 *
 *     ./tests/headcheck models/lfm2.5-350m.pnf [...]
 *
 * The room is the figure pn_model_load read as it mapped the file, so a test
 * can set it and does not need a board short of memory. A file without a
 * sketch (a head under 1024 wide) checks nothing but says so.
 */
#include "pinfer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CTX    1024
#define N_GEN  24

static int g_bad = 0;

static void fail(const char *path, const char *what) {
    printf("FAIL %s: %s\n", path, what);
    g_bad++;
}

/* N_GEN greedy tokens after a fixed prompt, the head answering as a
 * generation's does (c->shortlist), into out */
static void greedy(pn_ctx *c, int32_t *out) {
    const pn_model *m = c->m;
    int32_t prompt[32];
    for (int i = 0; i < 32; i++) prompt[i] = (int32_t)((1000 + 37 * i) % m->vocab);
    pn_ctx_reset(c);
    c->shortlist = 1;
    c->shortlist_temp = 0; c->shortlist_repeat = 1; c->shortlist_presence = 0;
    const float *lg = pn_forward(c, prompt, 32, NULL);
    for (int t = 0; t < N_GEN; t++) {
        int32_t g = 0;
        for (uint32_t v = 1; v < m->vocab; v++) if (lg[v] > lg[g]) g = (int32_t)v;
        out[t] = g;
        lg = pn_forward(c, &g, 1, NULL);
    }
    c->shortlist = 0;
}

static void check_file(const char *path) {
    pn_model m;
    pn_model_load(&m, path);
    size_t real = m.mem_avail, sketch;
    uint64_t need, avail;

    pn_ctx *c = pn_ctx_new(&m, CTX);
    int build = pn_head_planned(c, &sketch, &need, &avail);
    printf("%s: sketch %.1f MB, %.0f MB needed at -c %d, %.0f MB available: %s\n", path,
           sketch / 1e6, need / 1e6, CTX, avail / 1e6,
           !sketch ? "no sketch for this head" : build ? "built" : "no room here");
    if (!sketch || !need) {
        pn_ctx_free(c);
        pn_model_free(&m);
        return;
    }
    if (build != (need <= avail)) fail(path, "the plan disagrees with its own figures");
    pn_ctx_free(c);

    /* a byte short: the context goes without, and says so through every call */
    int32_t exact[N_GEN], two[N_GEN];
    m.mem_avail = (size_t)need - 1;
    c = pn_ctx_new(&m, CTX);
    if (pn_head_planned(c, &sketch, &need, &avail)) fail(path, "built a sketch a byte short");
    if (pn_head_prepare(c, NULL)) fail(path, "prepared a sketch the plan left out");
    c->shortlist = 1;
    if (pn_head_two_stage(c)) fail(path, "two stages without a sketch");
    c->shortlist = 0;
    greedy(c, exact);
    long n_two, n_back;
    pn_head_stats(c, &n_two, &n_back);
    if (n_two || n_back) fail(path, "the head answered in two stages without a sketch");
    pn_ctx_free(c);

    /* exactly enough: built, and the two stages draw what the exact head drew */
    m.mem_avail = (size_t)need;
    c = pn_ctx_new(&m, CTX);
    if (!pn_head_planned(c, &sketch, &need, &avail)) fail(path, "no sketch with exactly the room");
    if (pn_head_prepare(c, NULL) != sketch) fail(path, "the sketch built is not the size planned");
    greedy(c, two);
    pn_head_stats(c, &n_two, &n_back);
    if (memcmp(exact, two, sizeof exact)) fail(path, "greedy tokens differ between the heads");
    printf("     %d greedy tokens the same through both heads; %ld in two stages, %ld sent back\n",
           N_GEN, n_two, n_back);
    pn_ctx_free(c);

    m.mem_avail = real;
    pn_model_free(&m);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: tests/headcheck <model.pnf> [...]\n");
        return 1;
    }
    for (int i = 1; i < argc; i++) check_file(argv[i]);
    if (g_bad) { printf("headcheck: %d failure%s\n", g_bad, g_bad == 1 ? "" : "s"); return 1; }
    printf("headcheck: ok\n");
    return 0;
}
