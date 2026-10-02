/* What prompt-lookup drafting is worth on work a person actually does.
 *
 * `pinfer bench`'s lookup line asks the model to copy 500 tokens back, which
 * is the ceiling of the technique. This runs the prompts under
 * tests/draftwork/ - edit a function, answer with quotes, fill a table,
 * extract JSON, summarise, plain Q&A, write code, reason then answer -
 * through the same pn_gen the chat loop and the server use, greedy unless
 * told otherwise, and prints for each one how many tokens came out, in how
 * many forward passes, how many of those were verify chunks, what was drafted
 * and accepted, and the decode rate. Run it twice, `-k 0` and without -k, and
 * the two tables are what the drafter buys and what a miss costs.
 *
 * A prompt file is one user turn. `.json.` in its name runs it in JSON mode
 * and `.think.` with reasoning on, where the template has a block.
 *
 * `--dump DIR` also writes each run's token ids (the prompt's count on the
 * first line, then every id) for tests/draftsim.py, which replays a stream
 * under other drafting policies without the board.
 *
 * The hash column is FNV-1a over the generated ids: equal between -k 0 and
 * any other k is the exactness property the verify walk exists to keep. */
#include "pinfer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) { perror(path); exit(1); }
    s[n] = 0;
    fclose(f);
    return s;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: draftbench <model.pnf> [-k K] [-n N] [-r REPS] "
                        "[--temp F] [--seed S] [--dump DIR] prompt.txt...\n");
        return 1;
    }
    int k = -1, n_max = 192, reps = 1, ai = 2;
    float temp = 0.0f;
    uint64_t seed = 1;
    const char *dump = NULL;
    for (; ai + 1 < argc && argv[ai][0] == '-'; ai += 2) {
        if      (!strcmp(argv[ai], "-k")) k = atoi(argv[ai + 1]);
        else if (!strcmp(argv[ai], "-n")) n_max = atoi(argv[ai + 1]);
        else if (!strcmp(argv[ai], "-r")) reps = atoi(argv[ai + 1]);
        else if (!strcmp(argv[ai], "--temp")) temp = (float)atof(argv[ai + 1]);
        else if (!strcmp(argv[ai], "--seed")) seed = strtoull(argv[ai + 1], NULL, 10);
        else if (!strcmp(argv[ai], "--dump")) dump = argv[ai + 1];
        else { fprintf(stderr, "draftbench: unknown option %s\n", argv[ai]); return 1; }
    }
    if (reps < 1) reps = 1;
    if (reps > 32) reps = 32;

    pn_pool_start(pn_nthreads());
    pn_model m;
    pn_model_load(&m, argv[1]);
    pn_model_prefault(&m);
    pn_ctx *c = pn_ctx_new(&m, 4096);
    const char *mname = strrchr(argv[1], '/');
    mname = mname ? mname + 1 : argv[1];

    int cap = 4096;
    int32_t *toks = malloc((size_t)cap * sizeof *toks);
    int32_t *outs = malloc((size_t)cap * sizeof *outs);
    pn_json_mode *jm = NULL;

    printf("%-18s %6s %5s %6s %6s %7s %8s %9s %7s %7s  %s\n", "prompt", "prefil",
           "out", "passes", "verify", "drafted", "accepted", "decode ms", "tok/s",
           "spread", "hash");
    double sum_ms = 0;
    long sum_out = 0;
    for (; ai < argc; ai++) {
        const char *path = argv[ai];
        const char *name = strrchr(path, '/');
        name = name ? name + 1 : path;
        int json = strstr(name, ".json.") != NULL;
        int thinking = strstr(name, ".think.") != NULL;
        char *text = slurp(path);

        pn_chat *ch = pn_chat_new(m.chat_id);
        pn_chat_set_thinking(ch, thinking);
        pn_chat_add(ch, "user", text);
        int n = pn_tok_encode(m.tok, pn_chat_render(ch, 1), -1, toks, cap);
        if (n > cap - n_max - 16) { fprintf(stderr, "%s: prompt too long\n", path); return 1; }
        pn_think_spec th;
        int has_think = pn_chat_think_spec(m.chat_id, thinking, NULL, &th);
        if (json && !jm) jm = pn_json_mode_new(m.tok, m.vocab, m.eos, m.n_eos);

        /* the command line's defaults: the file's own repeat penalty where it
         * has one, and none in JSON mode, which repeats its keys by design */
        pn_sampler_cfg sc = { .temperature = temp, .top_p = 0.95f,
                              .repeat_last_n = 256, .seed = seed };
        sc.repeat_penalty = json ? 1.0f : 1.05f;
        sc.repeat_penalty = pn_gen_default(&m, thinking, "repeat", sc.repeat_penalty, NULL);

        double ms[32];
        int n_out = 0;
        long steps = 0, verify = 0, drafted = 0, accepted = 0;
        uint32_t hash = 0;
        /* with more than one rep the first is the discarded warm-up */
        for (int r = (reps > 1 ? -1 : 0); r < reps; r++) {
            pn_ctx_reset(c);
            pn_sampler *s = pn_sampler_new(&sc, m.vocab);
            pn_gen *g = pn_gen_new(c, s, n_max, 0);
            if (k >= 0) pn_gen_set_draft(g, k);
            if (has_think) pn_gen_set_think(g, &th, 0);
            if (json) pn_gen_set_json(g, jm);
            pn_gen_prompt(g, toks, n);
            int32_t got[PN_CHUNK];
            int ng;
            n_out = 0;
            while ((ng = pn_gen_step(g, got, PN_CHUNK)) > 0)
                for (int i = 0; i < ng; i++) outs[n_out++] = got[i];
            pn_gen_finish(g);
            if (r >= 0) ms[r] = g->ms_decode;
            steps = g->n_steps; verify = g->n_verify;
            drafted = g->n_drafted; accepted = g->n_accepted;
            pn_gen_free(g);
            pn_sampler_free(s);
        }
        hash = 2166136261u;
        for (int i = 0; i < n_out; i++) { hash ^= (uint32_t)outs[i]; hash *= 16777619u; }
        qsort(ms, (size_t)reps, sizeof *ms, cmp_dbl);
        double med = (reps & 1) ? ms[reps / 2] : 0.5 * (ms[reps / 2 - 1] + ms[reps / 2]);
        printf("%-18s %6d %5d %6ld %6ld %7ld %8ld %9.0f %7.2f %6.1f%%  %08x\n",
               name, n, n_out, steps, verify, drafted, accepted, med,
               n_out * 1000.0 / med, 100.0 * (ms[reps - 1] - ms[0]) / med, hash);
        fflush(stdout);
        sum_ms += med;
        sum_out += n_out;

        if (dump) {
            char fn[1024];
            snprintf(fn, sizeof fn, "%s/%s.%s.ids", dump, mname, name);
            FILE *f = fopen(fn, "w");
            if (!f) { perror(fn); return 1; }
            fprintf(f, "%d\n", n);
            for (int i = 0; i < n; i++) fprintf(f, "%d\n", toks[i]);
            for (int i = 0; i < n_out; i++) fprintf(f, "%d\n", outs[i]);
            fclose(f);
        }
        pn_chat_free(ch);
        free(text);
    }
    printf("%-18s %6s %5ld %6s %6s %7s %8s %9.0f %7.2f\n", "all", "", sum_out,
           "", "", "", "", sum_ms, sum_out * 1000.0 / sum_ms);
    return 0;
}
