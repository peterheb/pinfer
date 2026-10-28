/* The repetition penalty, against what it is defined to be: every id in the
 * window moves its logit once - divided by the penalty when the logit is
 * positive, multiplied when it is negative - however many times the id is
 * there, and an id that is not there keeps its logit (core/sampler.c,
 * pn_sample, says why once and not once per occurrence).
 *
 *     ./tests/samplecheck
 *
 * Nothing else calls pn_sample with a logit vector it then reads back. Here
 * the draw is greedy, so pn_sample returns straight after its penalties and
 * the vector it was handed shows what they did. A penalty of 2 keeps every
 * expected value exact in binary, so each comparison is an equality, and an
 * id penalised three times instead of once reads 8 times smaller, not 2.
 */
#include "pinfer.h"

#include <stdio.h>
#include <string.h>

#define V 8

static int g_bad;

/* `three` is in the history three times, `once` once, `never` not at all;
 * every id but the first two must come back as it went in. */
static void penalty_once(const char *what, int32_t three, int32_t once, int32_t never) {
    static const float logit[V] = { 3.0f, -2.0f, 1.5f, -0.5f, 4.0f, -6.0f, 0.75f, -1.25f };
    pn_sampler_cfg cfg = { .temperature = 0.0f, .top_p = 1.0f, .repeat_penalty = 2.0f,
                           .repeat_last_n = 8, .presence_penalty = 0.0f, .seed = 1 };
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

int main(void) {
    penalty_once("positive logit seen three times", 0, 1, 2);    /* 3 x3, -2 x1, 1.5 never */
    penalty_once("negative logit seen three times", 5, 4, 3);    /* -6 x3, 4 x1, -0.5 never */
    if (g_bad) {
        printf("samplecheck: %d logits wrong\n", g_bad);
        return 1;
    }
    printf("samplecheck: the repetition penalty moves each id in the window once, ok\n");
    return 0;
}
