/* The output head's sketch against the room the board has for it (core/head.c):
 * built where there is room beside the file and the cache's rows, left out
 * where there is none, and let go, for good, once the cache grows past that
 * room or something held beside the context takes it. Either way greedy
 * decode gives the exact head's tokens. And the default context of a board
 * too small for the floor, which is weighed on the room's terms.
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
#define PROMPT 32
#define N_GEN  24
#define LIMIT  40      /* rows of room in the third case: the prompt and 8 more */

static int g_bad = 0;

static void fail(const char *path, const char *what) {
    printf("FAIL %s: %s\n", path, what);
    g_bad++;
}

/* N_GEN greedy tokens after a fixed prompt, the head answering as a
 * generation's does (c->shortlist), into out */
static void greedy(pn_ctx *c, int32_t *out) {
    const pn_model *m = c->m;
    int32_t prompt[PROMPT];
    for (int i = 0; i < PROMPT; i++) prompt[i] = (int32_t)((1000 + 37 * i) % m->vocab);
    pn_ctx_reset(c);
    c->shortlist = 1;
    c->shortlist_temp = 0; c->shortlist_repeat = 1; c->shortlist_presence = 0;
    const float *lg = pn_forward(c, prompt, PROMPT, NULL);
    for (int t = 0; t < N_GEN; t++) {
        int32_t g = 0;
        for (uint32_t v = 1; v < m->vocab; v++) if (lg[v] > lg[g]) g = (int32_t)v;
        out[t] = g;
        lg = pn_forward(c, &g, 1, NULL);
    }
    c->shortlist = 0;
}

/* The context serve gets on a board with no room for the floor by a 4 GB
 * board's reserve, weighed on the room's own terms (pn_ctx_default): the
 * floor exactly where they fit it, the round rows they do fit a byte short
 * of that and further down, and the least a chat turn needs below those. */
static void check_ctx(const char *path, pn_model *m) {
    uint64_t per = pn_kv_bytes_per_token(m);
    uint64_t under = pn_model_hot_bytes(m) + pn_cache_bytes(m, 0)
                   + pn_draft_bytes(m, PN_DRAFT_DEFAULT, 1) + pn_head_slack();
    /* past the file and 400 MB (PN_CTX_RESERVE) the 4 GB board's rule decides */
    if (m->bidir || !per || under + 4096 * per >= m->map_size + ((uint64_t)400 << 20)) return;
    size_t real = m->mem_avail;
    struct { uint64_t avail; uint32_t ctx; const char *what; } t[] = {
        { under + 4096 * per,     4096, "the floor where it fits" },
        { under + 4096 * per - 1, 3840, "the round rows a byte short of the floor" },
        { under + 2000 * per,     1792, "the round rows that fit" },
        { under + 100 * per,      1024, "the least a chat turn needs" },
    };
    for (size_t i = 0; i < sizeof t / sizeof *t; i++) {
        m->mem_avail = (size_t)t[i].avail;
        uint32_t got = pn_ctx_default(m, 4096);
        if (got != t[i].ctx) {
            char why[160];
            snprintf(why, sizeof why, "context %u where %s is %u", got, t[i].what, t[i].ctx);
            fail(path, why);
        }
    }
    m->mem_avail = real;
}

static void check_file(const char *path) {
    pn_model m;
    pn_model_load(&m, path);
    check_ctx(path, &m);
    size_t real = m.mem_avail;
    pn_head_room r;

    pn_ctx *c = pn_ctx_new(&m, CTX);
    pn_head_room_of(c, &r);
    uint64_t fixed = r.need, per = pn_kv_bytes_per_token(&m);
    printf("%s: sketch %.1f MB, %.0f MB before the cache's first row, %.1f KB a row, "
           "%.0f MB available: %s\n", path, r.sketch / 1e6, fixed / 1e6, per / 1024.0,
           r.avail / 1e6, !r.sketch ? "no sketch for this head"
                          : !r.avail ? "the system did not say" : r.kept ? "room" : "no room here");
    pn_ctx_free(c);
    if (!r.sketch || !r.avail || !per) {
        pn_model_free(&m);
        return;
    }

    /* a byte short before any row: never built, and every call says so */
    int32_t exact[N_GEN], two[N_GEN];
    long n_two, n_back;
    m.mem_avail = (size_t)fixed - 1;
    c = pn_ctx_new(&m, CTX);
    pn_head_room_of(c, &r);
    if (r.kept) fail(path, "kept a sketch with no room before the first row");
    if (pn_head_prepare(c, NULL)) fail(path, "prepared a sketch with no room");
    c->shortlist = 1;
    if (pn_head_two_stage(c)) fail(path, "two stages without a sketch");
    c->shortlist = 0;
    greedy(c, exact);
    pn_head_stats(c, &n_two, &n_back);
    if (n_two || n_back) fail(path, "the head answered in two stages without a sketch");
    pn_ctx_free(c);

    /* room for LIMIT rows: two stages while the cache holds no more, then let
     * go before row LIMIT + 1 is written, with the exact head's tokens */
    m.mem_avail = (size_t)(fixed + LIMIT * per);
    c = pn_ctx_new(&m, CTX);
    pn_head_room_of(c, &r);
    if (!r.kept || r.until != LIMIT) fail(path, "the room is not the rows it was given");
    greedy(c, two);
    pn_head_stats(c, &n_two, &n_back);
    pn_head_room_of(c, &r);
    if (memcmp(exact, two, sizeof exact)) fail(path, "greedy tokens differ between the heads");
    if (n_two + n_back != LIMIT - PROMPT + 1) fail(path, "the sketch answered past its room");
    if (r.kept || !r.had || r.gone_at != LIMIT + 1) fail(path, "not let go at the row past its room");
    if (pn_head_prepare(c, NULL)) fail(path, "a sketch prepared again after it was let go");
    printf("     room for %d rows: %ld tokens in two stages and %ld sent back, then exact "
           "from row %u; %d greedy tokens the same as the exact head's\n",
           LIMIT, n_two, n_back, r.gone_at, N_GEN);
    /* a new conversation writes rows the cache already had: no rebuild */
    long t0 = n_two, b0 = n_back;
    greedy(c, two);
    pn_head_stats(c, &n_two, &n_back);
    if (n_two != t0 || n_back != b0) fail(path, "the sketch came back after a reset");
    if (memcmp(exact, two, sizeof exact)) fail(path, "greedy tokens differ after a reset");
    pn_ctx_free(c);

    /* a light snapshot holds the state the drafter is counted for, and a
     * full one that and the window rings */
    c = pn_ctx_new(&m, CTX);
    pn_snap *sn = pn_snap_new(c, 0);
    if (pn_snap_bytes(sn) != pn_state_bytes(&m)) fail(path, "a light snapshot is not the state");
    pn_snap_free(sn);
    sn = pn_snap_new(c, 1);
    if (pn_snap_bytes(sn) < pn_state_bytes(&m)) fail(path, "a full snapshot holds less than the state");
    pn_snap_free(sn);
    pn_ctx_free(c);

    /* what a generator holds beside the context takes the room of a built sketch */
    c = pn_ctx_new(&m, CTX);
    if (!pn_head_prepare(c, NULL)) fail(path, "no sketch with room for it");
    pn_head_hold(c, PN_HOLD_GEN, (LIMIT + 1) * per);
    pn_head_room_of(c, &r);
    if (r.kept || r.built || !r.had) fail(path, "the sketch kept what was held beside it");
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
