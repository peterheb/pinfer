/* The output head: every logit exactly, or in two stages.
 *
 * The head is the one matrix whose every row a decode token reads and whose
 * answer is almost entirely thrown away: a vocabulary of logits goes to a
 * sampler that keeps a few dozen. On the small files it is also a fifth to
 * two fifths of everything a token reads (backend/neon-dp/CLIMB.md,
 * 2026-10-01, has the table), and decode is bound by bytes read.
 *
 * So a caller that only draws a token gets the head in two stages:
 *
 *   1. score every row from a sketch, a coarse copy of the head held in RAM:
 *      two bits a weight and one scale a row, plus 32 columns at eight bits;
 *   2. run the exact dot, the same kernel pn_matmul uses, on the rows that
 *      scored best: a sixteenth of the vocabulary.
 *
 * What comes out is a full logit vector. The shortlisted rows are exact. The
 * rest keep the sketch's estimate, which is off by about a logit (sd 0.7-1.4
 * over seven files) and is at least PN_HEAD_GAP below the best exact logit,
 * because when it is not the shortlist is not trusted and the token gets the
 * whole head after all; so it does when a sampler that weighs the whole
 * distribution would find more than a thousandth of the best token's weight
 * in those estimates. Nothing is ever excluded; a token the sketch mis-scored
 * can still be drawn, with the probability its estimate gives it, which is
 * under e^-12 of the best token's.
 *
 * The sketch is built from the file's own rows when a context first asks for
 * it, where the board has room for it beside the file and the cache, and let
 * go if the cache grows past that room ("room", below). Nothing in the .pnf
 * changes, and nothing is written to disk.
 */
#include "pinfer.h"
#include "kernels.h"
#include "libm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* The shortlist is vocab / 16 rows. Over 84000 positions of seven files the
 * exact top-20 was inside it at every one (the worst-placed member of a
 * top-20 ranked 3496th of 248070 by sketch score), and so was the top-1; the
 * tail of a wide nucleus was not, on 0.02-3% of raw-text positions, which is
 * what the gap below is for. vocab / 8 reads 6% of the head more on every
 * token to send 1% fewer back. */
#define PN_HEAD_SHARE 16

/* A token goes back to the full head when the weakest sketch score admitted
 * to the shortlist is less than this far under the best exact logit. A row
 * left out scored lower still, so its true logit is at most that score plus
 * the sketch's error. At 12 no position of the 84000 lost a member of its
 * top-20 or of the default sampler's nucleus (temperature 0.7, top_p 0.95),
 * and 0-2% of chat tokens went back (11% on SmolLM2-135M, 1-47% of raw
 * text); at 10 one position did. */
#define PN_HEAD_GAP 12.0f

/* A row whose sketch misses it by more than this share of its norm is always
 * computed exactly. Four levels a step apart leave 0.34 of a Gaussian row; a
 * row with a few huge weights is clipped and keeps far more (LFM2.5-230M's
 * row 1: 0.69, scored 1.6 where the exact logit was 15.4 and the best in the
 * vocabulary). 0-6 rows a file. */
#define PN_HEAD_RESID 0.45f

/* The 32 columns kept at eight bits are the ones with the largest rms over
 * the head, taken from every 16th row. A handful of hidden dimensions carry
 * most of a small model's final state (8 of MiniCPM5-1B's 1536 hold 39% of
 * its energy) and with it 94% of a 2-bit sketch's error; the file does not
 * say which they are, but a tied head is large where the state is, and these
 * 32 brought MiniCPM5-1B's top-20 from inside 23695 rows to inside 866. */
#define PN_HEAD_SAMPLE 16

/* And it goes back when the rows left out, at their estimates, would hold
 * more than this share of the best token's weight at the temperature the
 * caller samples at. A nucleus cut reads the distribution's total, so a
 * sampler with one is only handed estimates it could not notice: at
 * temperature 1 the gap alone left the two distributions 2e-4 to 4e-4 apart
 * on chat tokens (total variation, worst token 7e-3), and 14 of 20 seeded
 * answers of Spark-X2.5-1.7B came out different from the exact head's. A
 * caller whose draw does not depend on the total (greedy, or a top-k with no
 * nucleus cut) passes no temperature and is not asked (CLIMB.md, 2026-10-02). */
#define PN_HEAD_TAIL 1e-3f

#define PN_HEAD_MIN_COLS 1024
#define PN_HEAD_BINS   1024
#define PN_HEAD_STRIDE 15      /* odd, so the sample is not every 16th id */

struct pn_head {
    /* the room for the sketch ("room", below) */
    size_t   sketch;                 /* this file's sketch, in bytes; 0: it has none */
    int      build;                  /* built, or to be built when first asked for;
                                      * 0 for good once there is no room */
    int      forced;                 /* PN_HEAD=sketch: built whatever the room */
    uint64_t fixed;                  /* all that is counted but the cache's rows
                                      * and what is held beside the context */
    uint64_t held[PN_HOLD_N];        /* that, at its most (pn_head_hold) */
    uint64_t per;                    /* a row of the cache */
    uint64_t avail;                  /* m->mem_avail; 0: the system did not say */
    uint32_t mark;                   /* rows the cache has been written to, ever */
    uint32_t until;                  /* rows it has room beside; UINT32_MAX: any */
    uint32_t gone_at;                /* the mark when the room ran out (build 0) */
    int      had;                    /* ...and whether the sketch was built by then */

    uint32_t rows, cols;
    size_t   rb;                     /* pn_sk_row_bytes(cols) */
    uint8_t *q;                      /* [rows][rb]; NULL: not built, or not to be */
    uint16_t wide[PN_SK_WIDE];       /* the columns kept at eight bits */
    uint8_t *is_wide;                /* [cols] */
    int32_t *always;                 /* rows the sketch cannot represent */
    uint32_t n_always;
    int8_t  *a, a8[PN_SK_WIDE];      /* this token's activation, as pn_k_sketch reads it */
    int32_t *list;                   /* this token's shortlist */
    long     n_two, n_back;          /* tokens answered in two stages; sent back */
    double   build_ms;
};

/* PN_HEAD=exact keeps every caller on the full head, which is how a
 * two-stage number is measured against and how a suspected sketch bug is
 * bisected. PN_HEAD=sketch builds the sketch and keeps it even where the
 * board has no room for it ("room", below), which is how that rule was
 * measured, and additionally sends `pinfer ppl` through the two stages
 * (core/cli.c), which is what its paired nll is taken with. */
static int head_env(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("PN_HEAD");
        v = !e ? 0 : !strcmp(e, "exact") ? 1 : !strcmp(e, "sketch") ? 2 : 0;
    }
    return v;
}
int pn_head_forced(void) { return head_env() == 2; }

/* ----------------------------------------------------------------- room -- */

/* A head that is not quantised or not on the int8 path has no sketch, and
 * neither has a vocabulary so small that a sixteenth of it is no shortlist.
 * Nor has one under 1024 wide: a score is a sum over the columns and its
 * error does not average out over as few as 576. The two such heads in the
 * fleet (SmolLM2-135M and 360M) score with an error sd of 1.15-1.43 logits
 * where the wider ones have 0.66-1.19, sent 5-11% of chat tokens back, and
 * gave 4 of 40 seeded answers that were not the exact head's, for 10% of
 * decode. An encoder never runs its head. */
static size_t sketch_bytes(const pn_model *m) {
    const pn_tensor *w = &m->lm_head;
    if (head_env() == 1 || getenv("PN_NO_I8") || m->bidir || w->type == PN_F32
        || w->cols % PN_SK_GROUP || w->cols < PN_HEAD_MIN_COLS || w->rows < 4096)
        return 0;
    return (size_t)w->rows * pn_sk_row_bytes(w->cols);
}

/* Whether the board has room for the sketch, and for how long.
 *
 * Everything else a decode keeps in memory is what a token needs; the sketch
 * only makes a token cheaper. Where the two come to more than the system has
 * to give, the kernel gives up pages of the file - they are clean, so they
 * are dropped rather than swapped - and the tokens after read them back off
 * the storage. On a Zero 2 W with 329 MiB available, Granite 4.0-350m's
 * 30 MB sketch took its prose stream from 6.3 tok/s to 0.9, at 77,510 major
 * faults a bench run (README, the Zero 2 W table). So the sketch is kept only
 * while all of this fits what the system had available when the file was
 * mapped (m->mem_avail; pinfer.h says why then):
 *
 *   - the part of the file a token streams (pn_model_hot_bytes);
 *   - the cache's fixed part and its recurrent state (pn_cache_bytes at no
 *     rows), and a row for every position it has been written to;
 *   - the sketch;
 *   - what the context's users hold beside it at their most (pn_head_hold):
 *     a generator's rows of logits and its drafter's copy of the state, a
 *     server's snapshot;
 *   - PN_HEAD_RESERVE, the rest of the process, and PN_HEAD_EDGE.
 *
 * The rows are counted as the cache is written, not at the whole context.
 * Counting the whole context would cost a short chat 14% wherever a filled
 * one leaves the sketch no room: at 4096, Qwen3.5-0.8B's prose on a Pi 3B+
 * reads 3.6 tok/s with the sketch and 3.1 without, LFM2.5-350M's on a Zero
 * 2 W as it ships 9.6 and 8.2 (backend/neon/CLIMB.md, 2026-10-26, "the
 * sketch against the rows the cache has written").
 *
 * A row once written stays in memory as long as the context does - a reset,
 * or a new conversation in the server, only moves pos - so the count is a
 * mark that only grows. Once it leaves the sketch no room, the sketch is freed
 * and the head is exact for the rest of the context's life: the mark cannot
 * come back down, so nothing is rebuilt and nothing churns between the two
 * heads. The mark moves as a chunk is about to write its rows (pn_head_reach,
 * from forward_chunk), so the sketch is gone before they land.
 *
 * Drafting is set per generator, after the context is made, so a context
 * cannot know at load whether a drafter will run. It counts one once a
 * generator that drafts says what it holds at its longest, before its first
 * token (core/generate.c). Counted as the drafter's block grew instead, a
 * copy built the sketch for its first token and freed it at its first long
 * draft, and on a Pi 3B+ the build swapped 129 MiB (the same entry). A file
 * with no room even before the cache's first row gets a line at load; the
 * rest is in bench's and serve's reports, and never in a chat. */

/* The rest of the process: scratch, logits, the tokenizer, the binary. It is
 * the most anonymous memory the rest has measured, which grows with the
 * vocabulary: generating with the drafter into a filled 4096 context on a Pi
 * 3B+, Qwen3.5-0.8B (248,070 tokens) held 16 MB past the terms above, and
 * MiniCPM5-1B (130,560) under bench 6 MB (backend/neon/CLIMB.md, 2026-10-26,
 * "the head's sketch against the memory the board has"). The pages of the
 * file they held past its hot part, 2 MB and 10-12 MB, are not counted: they
 * belong to tensors a token reads one row of or none (pn_model_hot_bytes),
 * and the kernel can drop one for the price of reading that row again. */
#define PN_HEAD_RESERVE ((uint64_t)16 << 20)

/* What is left for the kernel past all of that, so that the sketch goes
 * before the kernel starts making room by itself. A bench run holds its
 * prose speed to 4 MiB short of what was available (21 runs of 21 on a Zero
 * 2 W, "the head's sketch against the memory the board has"), but a context
 * that keeps growing is swapped from further out. On a Pi 3B+ the first run
 * to take Qwen3.5-0.8B's sketch toward the line began to swap 5-23 MiB short
 * of it, and building the sketch to 19 MiB short swapped 129 MiB. On a Zero
 * 2 W as it ships, a conversation with serve that kept LFM2.5-350M's sketch
 * to a 20 MiB edge decoded its third and fourth turns at 3.4 and 2.2 tok/s,
 * where the exact head read 6.4 and 7.8 ("the sketch against the rows the
 * cache has written"; both entries in backend/neon/CLIMB.md, 2026-10-26).
 * 32 MiB lets the sketch go there in the second turn, and keeps bench's 584
 * rows inside the line on pi3 and on three loads of four on that Zero. What
 * is available moves by 10 MiB between loads, so a board near the line gets
 * the sketch for more rows or fewer from one load to the next. */
#define PN_HEAD_EDGE ((uint64_t)32 << 20)

uint64_t pn_head_slack(void) { return PN_HEAD_RESERVE + PN_HEAD_EDGE; }

static uint64_t taken(const struct pn_head *h) {
    uint64_t t = h->fixed;
    for (int i = 0; i < PN_HOLD_N; i++) t += h->held[i];
    return t;
}

static void let_go(struct pn_head *h) {
    h->had = h->q != NULL;
    free(h->q); free(h->is_wide); free(h->always); free(h->a); free(h->list);
    h->q = NULL; h->is_wide = NULL; h->always = NULL; h->a = NULL; h->list = NULL;
    h->n_always = 0;
    h->build = 0;
    h->gone_at = h->mark;
}

/* The rows the cache has room for beside everything counted now, and the
 * sketch let go where the mark is already past them. */
static void room(struct pn_head *h) {
    if (h->forced || !h->avail) return;
    uint64_t t = taken(h);
    uint64_t rows = t > h->avail ? 0 : h->per ? (h->avail - t) / h->per : UINT32_MAX;
    h->until = rows < UINT32_MAX ? (uint32_t)rows : UINT32_MAX;
    if (h->build && (t > h->avail || h->mark > h->until)) let_go(h);
}

void pn_head_plan(pn_ctx *c) {
    const pn_model *m = c->m;
    struct pn_head *h = pn_alloc(sizeof *h);
    c->head = h;
    h->sketch = sketch_bytes(m);
    h->build = h->sketch > 0;
    h->forced = head_env() == 2;
    h->until = UINT32_MAX;
    if (!h->build || !m->mem_avail) return;
    /* 64 bits throughout: a 32-bit board's size_t would wrap */
    uint64_t file = pn_model_hot_bytes(m), cache = pn_cache_bytes(m, 0);
    h->fixed = file + cache + h->sketch + PN_HEAD_RESERVE + PN_HEAD_EDGE;
    h->per = pn_kv_bytes_per_token(m);
    h->avail = m->mem_avail;
    room(h);
    if (h->build || pn_model_kind(m) != PN_KIND_LM) return;
    fprintf(stderr, "pinfer: the head runs exact: with its %.1f MB sketch, the file (%.1f MB), "
                    "the cache before its first row (%.1f) and the rest (%.1f) come to %.0f MB, "
                    "and %.0f MB is available\n",
            h->sketch / 1e6, file / 1e6, cache / 1e6,
            (PN_HEAD_RESERVE + PN_HEAD_EDGE) / 1e6, h->fixed / 1e6, h->avail / 1e6);
}

void pn_head_reach(pn_ctx *c, uint32_t rows) {
    struct pn_head *h = c->head;
    if (rows <= h->mark) return;
    h->mark = rows;
    if (h->build && !h->forced && h->avail && rows > h->until) let_go(h);
}

void pn_head_hold(pn_ctx *c, int what, uint64_t bytes) {
    struct pn_head *h = c->head;
    if (bytes <= h->held[what]) return;
    h->held[what] = bytes;
    room(h);
}

void pn_head_room_of(const pn_ctx *c, pn_head_room *r) {
    const struct pn_head *h = c->head;
    r->sketch = h->sketch;
    r->built = h->q != NULL;
    r->kept = h->build;
    r->need = h->avail ? taken(h) + h->per * h->mark : 0;
    r->avail = h->avail;
    r->mark = h->mark;
    r->until = h->until;
    r->gone_at = h->gone_at;
    r->had = h->had;
}

/* ---------------------------------------------------------------- build -- */

typedef struct { const pn_tensor *w; struct pn_head *h; uint8_t *bad; } build_job;

/* The encode is four passes over a row of floats, each one a loop the
 * compiler can run on its vector unit as written. A float sum is the
 * exception - its order is part of its value - so the two sums of squares are
 * kept as sixteen partial sums, a fixed order that leaves it free to. As one
 * loop with one accumulator the encode was 9 ns a weight on a Pi 5 and the
 * sketch of a 248070 x 1024 head took 0.73 s to build; like this it is about
 * 1 ns (CLIMB.md, 2026-10-01). */
static float sum_squares(const float *restrict w, size_t n) {
    float p[16] = {0}, s = 0;
    for (size_t k = 0; k < n; k += 16)
        for (int i = 0; i < 16; i++) p[i] += w[k + i] * w[k + i];
    for (int i = 0; i < 16; i++) s += p[i];
    return s;
}

/* Four levels a step apart: the code counts the thresholds -step, 0 and
 * +step a weight reaches, so 0..3 stand for -1.5, -0.5, +0.5, +1.5 steps. */
static void codes(uint8_t *restrict code, const float *restrict w, size_t n, float step) {
    for (size_t k = 0; k < n; k++)
        code[k] = (uint8_t)((w[k] >= -step) + (w[k] >= 0) + (w[k] >= step));
}

/* what the codes leave of the row, squared */
static float residual(const uint8_t *restrict code, const float *restrict w,
                      size_t n, float half) {
    float p[16] = {0}, s = 0;
    for (size_t k = 0; k < n; k += 16)
        for (int i = 0; i < 16; i++) {
            float e = w[k + i] - (float)(2 * code[k + i] - 3) * half;
            p[i] += e * e;
        }
    for (int i = 0; i < 16; i++) s += p[i];
    return s;
}

/* byte i of a group: weights i, i+16, i+32 and i+48, low bits first */
static void pack(uint8_t *restrict q, const uint8_t *restrict code, size_t n) {
    for (size_t g = 0; g < n / PN_SK_GROUP; g++) {
        const uint8_t *cg = code + g * PN_SK_GROUP;
        for (int i = 0; i < 16; i++)
            q[16 * g + i] = (uint8_t)(cg[i] | cg[16 + i] << 2
                                      | cg[32 + i] << 4 | cg[48 + i] << 6);
    }
}

/* One row of the head into one row of the sketch. */
static void build_rows(void *ud, uint32_t r0, uint32_t r1) {
    build_job *j = ud;
    struct pn_head *h = j->h;
    const uint32_t cols = h->cols;
    size_t wrb = pn_row_bytes(j->w->type, cols);
    float *w = pn_alloc((size_t)cols * sizeof(float));
    uint8_t *code = pn_alloc(cols);
    for (uint32_t r = r0; r < r1; r++) {
        pn_k_dequant_row(w, (const char *)j->w->data + (size_t)r * wrb, j->w->type, cols);
        uint8_t *q  = h->q + (size_t)r * h->rb;
        int8_t  *w8 = (int8_t *)q + cols / 4;

        /* The wide columns: int8 against the largest of them. They are then
         * zeroed in the row, so the 2-bit half sees a plain array. */
        float m8 = 0, wide2 = 0, resid2 = 0;
        for (int i = 0; i < PN_SK_WIDE; i++) {
            float v = fabsf(w[h->wide[i]]);
            if (v > m8) m8 = v;
        }
        float s8 = m8 / 127.0f;
        for (int i = 0; i < PN_SK_WIDE; i++) {
            float v = w[h->wide[i]];
            w8[i] = s8 > 0 ? (int8_t)lrintf(v / s8) : 0;
            float e = v - (float)w8[i] * s8;
            wide2 += v * v; resid2 += e * e;
            w[h->wide[i]] = 0;
        }

        /* every other column: a step of the row's rms */
        float narrow2 = sum_squares(w, cols);
        float step = sqrtf(narrow2 / (float)(cols - PN_SK_WIDE)), half = 0.5f * step;
        codes(code, w, cols, step);
        /* a zeroed wide column took code 2 and left half a step of "error" */
        resid2 += residual(code, w, cols, half) - (float)PN_SK_WIDE * half * half;
        pack(q, code, cols);

        float sc[2] = { half, s8 };
        memcpy(w8 + PN_SK_WIDE, sc, sizeof sc);
        j->bad[r] = resid2 > PN_HEAD_RESID * PN_HEAD_RESID * (narrow2 + wide2);
    }
    free(w); free(code);
}

static void head_build(pn_ctx *c) {
    pn_model *m = c->m;
    const pn_tensor *w = &m->lm_head;
    struct pn_head *h = c->head;
    uint32_t cols = w->cols, rows = w->rows;

    double t0 = pn_time_ms();
    h->rows = rows; h->cols = cols; h->rb = pn_sk_row_bytes(cols);
    h->is_wide = pn_alloc(cols);
    h->a = pn_alloc(cols);
    h->list = pn_alloc(((size_t)rows + 1) * sizeof(int32_t));

    /* the 32 columns of largest rms, from every 16th row */
    {
        size_t wrb = pn_row_bytes(w->type, cols);
        float *row = pn_alloc((size_t)cols * sizeof(float));
        float *ss = pn_alloc((size_t)cols * sizeof(float));
        for (uint32_t r = 0; r < rows; r += PN_HEAD_SAMPLE) {
            pn_k_dequant_row(row, (const char *)w->data + (size_t)r * wrb, w->type, cols);
            for (size_t k = 0; k < cols; k++) ss[k] += row[k] * row[k];
        }
        for (int i = 0; i < PN_SK_WIDE; i++) {
            uint32_t best = 0;
            for (uint32_t k = 1; k < cols; k++) if (ss[k] > ss[best]) best = k;
            h->wide[i] = (uint16_t)best;
            h->is_wide[best] = 1;
            ss[best] = -1;
        }
        free(row); free(ss);
    }

    uint8_t *q = pn_alloc((size_t)rows * h->rb);
    uint8_t *bad = pn_alloc(rows);
    h->q = q;
    build_job j = { w, h, bad };
    pn_parallel_for(rows, rows * (cols / 8), build_rows, &j);
    for (uint32_t r = 0; r < rows; r++) h->n_always += bad[r];
    h->always = pn_alloc((size_t)(h->n_always + 1) * sizeof(int32_t));
    for (uint32_t r = 0, n = 0; r < rows; r++) if (bad[r]) h->always[n++] = (int32_t)r;
    free(bad);
    h->build_ms = pn_time_ms() - t0;
}

void pn_head_free(struct pn_head *h) {
    if (!h) return;
    free(h->q); free(h->is_wide); free(h->always);
    free(h->a); free(h->list);
    free(h);
}

/* Build the sketch now rather than inside the first token that wants it.
 * Returns its size in bytes, 0 when this context has none. */
size_t pn_head_prepare(pn_ctx *c, double *build_ms) {
    struct pn_head *h = c->head;
    if (h->build && !h->q) head_build(c);
    if (build_ms) *build_ms = h->build_ms;
    return h->q ? h->sketch : 0;
}

void pn_head_stats(const pn_ctx *c, long *two, long *back) {
    *two  = c->head ? c->head->n_two : 0;
    *back = c->head ? c->head->n_back : 0;
}

/* ------------------------------------------------------------ one token -- */

typedef struct { pn_ctx *c; float *out; float k2, k8; pn_deal d; } sk_job;

static void sk_worker(void *ud, int idx, int nth) {
    sk_job *j = ud;
    struct pn_head *h = j->c->head;
    (void)nth;
    uint32_t r0, r1;
    while (pn_deal_take(&j->d, idx, &r0, &r1))
        pn_k_sketch(j->out, r0, r1, h->q, h->cols, h->a, h->a8, j->k2, j->k8);
}

/* Returns 0 when the token has to go to the full head: the guard fired, or
 * the head is not on the int8 path after all. */
static int two_stage(pn_ctx *c, const float *x, float *out) {
    struct pn_head *h = c->head;
    const uint32_t rows = h->rows, cols = h->cols;

    /* The activation, as int8 against its own largest value: once over the
     * wide columns and once over the rest, so that a hidden state with a few
     * huge dimensions does not spend the narrow ones' seven bits on them. */
    float m2 = 0, m8 = 0;
    for (uint32_t k = 0; k < cols; k++) {
        float v = fabsf(x[k]);
        if (h->is_wide[k]) { if (v > m8) m8 = v; }
        else               { if (v > m2) m2 = v; }
    }
    float k2 = m2 / 127.0f, k8 = m8 / 127.0f;
    for (uint32_t k = 0; k < cols; k++)
        h->a[k] = (h->is_wide[k] || k2 == 0) ? 0 : (int8_t)lrintf(x[k] / k2);
    for (int i = 0; i < PN_SK_WIDE; i++)
        h->a8[i] = k8 > 0 ? (int8_t)lrintf(x[h->wide[i]] / k8) : 0;

    /* stage one: every row's score, from the sketch */
    sk_job sj = { .c = c, .out = out, .k2 = k2, .k8 = k8 };
    int r = pn_readers(c->m->main_type), w = pn_decode_width();
    int nact = pn_k_sketch_threads(r, r > w ? r : w);
    pn_deal_init(&sj.d, h->rows, 1, nact);
    pn_pool_run_named(sk_worker, &sj, nact, "head sketch");

    /* The shortlist is every row scoring at or above a cutoff, and the cutoff
     * is read off a histogram of every 15th score rather than a sort of all
     * of them: walk down from the top bin until a sixteenth of the sample is
     * in. A sample of vocab/15 puts the shortlist within a few percent of
     * vocab/16 (sd 3% at 16000 samples), and its size is not a quantity
     * anything depends on to that precision. */
    float lo = out[0], hi = out[0];
    uint32_t ns = 0;
    for (uint32_t r = 0; r < rows; r += PN_HEAD_STRIDE, ns++) {
        if (out[r] < lo) lo = out[r];
        if (out[r] > hi) hi = out[r];
    }
    if (!(hi > lo)) return 0;
    float inv = (float)PN_HEAD_BINS / (hi - lo);
    uint32_t hist[PN_HEAD_BINS + 1] = {0};
    for (uint32_t r = 0; r < rows; r += PN_HEAD_STRIDE) {
        float f = (out[r] - lo) * inv;      /* 0..BINS; a NaN lands in bin 0 */
        hist[f < (float)PN_HEAD_BINS ? (f >= 0 ? (uint32_t)f : 0) : PN_HEAD_BINS]++;
    }
    uint32_t want = ns / PN_HEAD_SHARE, got = 0;
    int b = PN_HEAD_BINS + 1;
    while (b > 0 && got < want) got += hist[--b];
    float cut = lo + (float)b / inv;

    /* written every time and kept only when it passes: no branch to mispredict */
    uint32_t n = 0;
    for (uint32_t r = 0; r < rows; r++) {
        h->list[n] = (int32_t)r;
        n += out[r] >= cut;
    }
    for (uint32_t i = 0; i < h->n_always; i++)
        if (out[h->always[i]] < cut) h->list[n++] = h->always[i];
    if (n == 0) return 0;

    /* stage two: the exact dot on those rows, over their sketch scores */
    if (!pn_matmul_rows(c, out, x, &c->m->lm_head, h->list, n)) return 0;

    float best = out[h->list[0]];
    for (uint32_t i = 1; i < n; i++)
        if (out[h->list[i]] > best) best = out[h->list[i]];
    if (best - cut < PN_HEAD_GAP) { h->n_back++; return 0; }

    /* The weight of what was left out, from the histogram that is already
     * here: every bin under the cutoff, at its centre, times the stride. */
    float T = c->shortlist_temp;
    if (T > 0) {
        /* A softcap squeezes every gap, so the weight is taken where the
         * sampler takes it, on capped logits. The gap guard above stays in
         * raw units: it bounds the sketch's error, which is raw, and the cap
         * is monotone, so it moves no row across the cutoff. */
        float cap = c->m->softcap;
        if (cap > 0) best = cap * pn_tanhf(best / cap);
        /* against the best token as the sampler will weigh it: after its
         * penalties, if the context already holds it (the repetition penalty
         * moves a logit toward zero, the presence penalty down) */
        float rep = c->shortlist_repeat > 0 ? c->shortlist_repeat : 1.0f;
        best = (best > 0 ? best / rep : best * rep) - c->shortlist_presence;
        float tail = 0;
        for (int k = b - 1; k >= 0; k--) {
            float e = lo + ((float)k + 0.5f) / inv;
            if (cap > 0) e = cap * pn_tanhf(e / cap);
            float d = (e - best) / T;
            if (d < -40.0f) break;          /* e^-40 of a bin: nothing below counts */
            tail += (float)hist[k] * pn_expf(d);
        }
        if (tail * (float)PN_HEAD_STRIDE > PN_HEAD_TAIL) { h->n_back++; return 0; }
    }
    h->n_two++;
    return 1;
}

int pn_head_two_stage(pn_ctx *c) {
    if (!c->shortlist || c->lora) return 0;
    if (c->head->build && !c->head->q) head_build(c);
    return c->head->q != NULL;
}

void pn_head(pn_ctx *c, const float *x, float *out) {
    if (!(pn_head_two_stage(c) && two_stage(c, x, out)))
        pn_matmul(c, out, x, &c->m->lm_head, 1);
    pn_softcap(c, out, 1);
}

/* -------------------------------------------------------------- softcap -- */

/* Gemma's final logit softcap, cap * tanh(x / cap): it leaves a logit near
 * zero alone and bends the large ones under +-cap. It is applied after the
 * head because that is where the model was trained with it, and every logit
 * leaves through here or chunk_logits (core/forward.c). The tanh is
 * pn_k_softcap, a kernel: on a Pi 5 the scalar tanhf over E2B's 262144
 * logits was 1.8% of a decode token (backend/neon-dp/CLIMB.md, 2026-10-08). */
typedef struct { float *x; float cap; } cap_job;

static void cap_range(void *ud, uint32_t i0, uint32_t i1) {
    cap_job *j = ud;
    pn_k_softcap(j->x + i0, i1 - i0, j->cap);
}

void pn_softcap(pn_ctx *c, float *logits, uint32_t rows) {
    float cap = c->m->softcap;
    if (cap <= 0) return;
    pn_act_drop(c);
    cap_job j = { logits, cap };
    uint32_t n = rows * c->m->vocab;
    /* the backend answers it on its exponential, SwiGLU's work figure */
    pn_parallel_ew(n, n * 6, cap_range, &j);
}
