/* The command line.
 *
 *   pinfer [model.pnf] ["prompt"]   chat, or one answer
 *   pinfer run | chat | serve
 *   pinfer bench  model.pnf         prefill / decode throughput
 *   pinfer ppl    model.pnf t.txt   perplexity: the quantization sanity check
 *   pinfer logits model.pnf ...     the distribution, for comparing against a
 *                                   reference implementation
 *   pinfer tokenize model.pnf "x"   ids and pieces
 *   pinfer embed  model.pnf "x"     one embedding vector per input, as JSON
 *   pinfer rerank model.pnf "doc"   documents scored against --query
 *   pinfer decide model.pnf -q q.json "state"   typed questions answered in
 *                                   one forward pass (core/decide.c)
 *   pinfer info   model.pnf         what is actually in the file
 *
 * Everything that prints numbers exists because a number was once wrong and
 * nothing printed it.
 */
#include "pinfer.h"
#include "kernels.h"   /* pn_k_gemv_threads, for the readers line in bench */
#include "version.h"   /* PINFER_VERSION */
#include "tokdata.h"
#include "json.h"
#include "mdterm.h"
#include "otsl.h"
#include "ocr.h"
#include "chat_tools.h"   /* pn_str */
#include "decide.h"
#include "libm.h"
#include "utf8.h"
#include "os.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <signal.h>

static volatile sig_atomic_t g_interrupt = 0;
static void on_sigint(int s) { (void)s; g_interrupt = 1; }

/* --------------------------------------------------------- word wrap ---- */
/*
 * Tokens are not words. A piece arriving from the model can be "compu", a
 * leading " the", a lone newline, or half a UTF-8 sequence, so wrapping means
 * holding back the tail of the current word until it ends and only then
 * deciding whether it still fits on this line.
 *
 * Wrapping is off when stdout is not a terminal, so pipes and redirects get
 * the model's text with no break of ours in it: pn_term_cols() says 0.
 */

/* Columns a codepoint occupies. One, except for the CJK and emoji ranges,
 * which are two - these models write Chinese, so it matters. */
static int cp_cols(uint32_t c) {
    if (c < 0x1100) return 1;
    return ((c <= 0x115F) ||
            (c >= 0x2E80 && c <= 0x303E) || (c >= 0x3041 && c <= 0x33FF) ||
            (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) ||
            (c >= 0xA000 && c <= 0xA4CF) || (c >= 0xAC00 && c <= 0xD7A3) ||
            (c >= 0xF900 && c <= 0xFAFF) || (c >= 0xFE30 && c <= 0xFE6F) ||
            (c >= 0xFF00 && c <= 0xFF60) || (c >= 0xFFE0 && c <= 0xFFE6) ||
            (c >= 0x1F300 && c <= 0x1FAFF) || (c >= 0x20000 && c <= 0x3FFFD)) ? 2 : 1;
}

typedef struct {
    int      width;      /* 0 disables wrapping entirely */
    int      col;
    char     w[1024];    /* the word being accumulated */
    int      wn, wcols;
    uint32_t cp;
    int      need;
    int      esc;        /* inside an escape sequence: 1 after ESC, 2 after ESC [ */
    int      soft;       /* this line began at a break of ours, not the model's */
} wrapper;

/* The answer starts as if after a break of ours, so the leading space most
 * tokenizers put on the first word is not printed as an indent. */
static void wrap_init(wrapper *w) {
    memset(w, 0, sizeof *w);
    w->width = pn_term_cols();
    w->soft = 1;
}

static void wrap_break(wrapper *w) { fputc('\n', stdout); w->col = 0; w->soft = 1; }

static void wrap_word(wrapper *w) {
    if (!w->wn) return;
    if (w->col && w->col + w->wcols > w->width) wrap_break(w);
    fwrite(w->w, 1, (size_t)w->wn, stdout);
    w->col += w->wcols;
    w->wn = w->wcols = 0;
}

static void wrap_put(wrapper *w, const char *s, int n) {
    if (!w->width) { fwrite(s, 1, (size_t)n, stdout); fflush(stdout); return; }
    for (int i = 0; i < n; i++) {
        unsigned char b = (unsigned char)s[i];
        if (b == '\n') {
            wrap_word(w);
            fputc('\n', stdout);
            w->col = 0;
            w->soft = 0;
            w->width = pn_term_cols();   /* the window may have been resized */
            continue;
        }
        /* A space at the margin becomes the line break, and spaces that
         * would start a line we broke are dropped. After the model's own
         * newline they are kept: they indent code and nested lists. */
        if (b == ' ' || b == '\t') {
            wrap_word(w);
            if (w->col && w->col + 1 >= w->width) wrap_break(w);
            else if (w->col || !w->soft) { fputc((int)b, stdout); w->col++; }
            continue;
        }
        if (w->wn == (int)sizeof w->w) wrap_word(w);
        w->w[w->wn++] = (char)b;
        /* SGR from the Markdown renderer or the reasoning dimmer takes no
         * columns. Model text cannot start one: core/mdterm.c turns ESC
         * into '?' before it gets here. */
        if (b == 0x1b) { w->esc = 1; continue; }
        if (w->esc) {
            w->esc = (w->esc == 1 && b == '[') || b < 0x40 || b > 0x7e ? 2 : 0;
            continue;
        }
        if ((b & 0xC0) == 0x80) {
            if (w->need && --w->need == 0) { w->cp = (w->cp << 6) | (b & 0x3F);
                                             w->wcols += cp_cols(w->cp); }
            else if (w->need) w->cp = (w->cp << 6) | (b & 0x3F);
        }
        else if (b < 0x80)           { w->wcols++;  w->need = 0; }
        else if ((b & 0xE0) == 0xC0) { w->cp = b & 0x1Fu; w->need = 1; }
        else if ((b & 0xF0) == 0xE0) { w->cp = b & 0x0Fu; w->need = 2; }
        else if ((b & 0xF8) == 0xF0) { w->cp = b & 0x07u; w->need = 3; }
        else                         { w->wcols++;  w->need = 0; }
        /* a single word wider than the line has to break somewhere */
        if (w->wcols >= w->width) wrap_word(w);
    }
    fflush(stdout);
}

static void wrap_done(wrapper *w) { wrap_word(w); fflush(stdout); }

/* -------------------------------------------------------------- files -- */

/* Read until EOF into a growing buffer rather than seeking to find the size:
 * `--file /dev/stdin` is how a prompt arrives from a pipe, and a pipe has no
 * size to ask for. */
static char *read_file(const char *path, size_t *len) {
    /* by name, because Windows has no /dev/stdin to open */
    FILE *f = strcmp(path, "/dev/stdin") ? fopen(path, "rb") : stdin;
    if (!f) pn_die("cannot open %s", path);
    size_t cap = 65536, n = 0;
    char *buf = pn_alloc(cap);
    for (;;) {
        size_t k = fread(buf + n, 1, cap - n - 1, f);
        n += k;
        if (n + 1 < cap) break;                  /* short read: EOF or error */
        if (!(buf = realloc(buf, cap *= 2))) pn_die("out of memory reading %s", path);
    }
    if (ferror(f)) pn_die("short read %s", path);
    buf[n] = 0;
    fclose(f);
    *len = n;
    return buf;
}

/* ------------------------------------------------------------ options -- */

/* The six sampling values a .pnf may carry defaults for, and where the one in
 * use came from. Precedence, weakest first: the built-in defaults below, the
 * file's gen.* (its gen.think.* when thinking is on and it has them),
 * PINFER_OPTS, argv. -v prints the answer, because a model that samples at a
 * temperature nobody chose looks like a bad model.
 *
 * The built-in penalties are none (repeat 1.0, presence 0): what transformers
 * and vLLM apply when nobody asks, so what every card's numbers were measured
 * under. Every file the converter writes carries its own gen.repeat and
 * gen.presence (tools/pinfer_tools/gendefaults.py), so these two only reach a
 * file from before 2026-10-18 that has none. The 1.05 they replaced was not
 * harmless on a reasoning model at temperature 1.0: MiniCPM5-2B --think, seed
 * 1, "how do I make vanilla ice cream?" never closed its think block in 2500
 * tokens at 1.05 and closed it at 961 at 1.0 (README, "Sampling defaults come
 * from the file"). */
enum { GS_TEMP = 0, GS_TOP_P, GS_TOP_K, GS_MIN_P, GS_PRESENCE, GS_REPEAT, GS_N };
static const char *const gs_key[GS_N] =
    { "temperature", "top_p", "top_k", "min_p", "presence", "repeat" };
/* the first three match PN_GEN_* so pn_gen_default's answer drops straight in */
enum { SRC_DEFAULT = PN_GEN_DEFAULT, SRC_FILE = PN_GEN_FILE,
       SRC_FILE_THINK = PN_GEN_FILE_THINK, SRC_ENV, SRC_ARGV };

/* A turn's images before they are encoded, in the order their placeholders
 * come: paths (a JPEG, a PNG or a PPM) from --image or /image, and the
 * image_urls of a --messages file (data: URLs, or on the command line a path
 * as well). /image reads its picture as it is typed, so a file that will not
 * read is said then and the chat goes on; `rgb` keeps what it read. */
#define MAX_IMAGES 16
typedef struct {
    char *src[MAX_IMAGES];
    uint8_t *rgb[MAX_IMAGES];
    uint32_t w[MAX_IMAGES], h[MAX_IMAGES];
    int n;
} image_list;

static void image_add(image_list *il, const char *src) {
    if (il->n == MAX_IMAGES) pn_die("more than %d images in one prompt", MAX_IMAGES);
    il->rgb[il->n] = NULL;
    il->src[il->n++] = strdup(src);
}
static void image_clear(image_list *il) {
    for (int i = 0; i < il->n; i++) { free(il->src[i]); free(il->rgb[i]); }
    il->n = 0;
}

typedef struct {
    const char *model, *steer, *lora;
    const char *ids, *dump, *nll;     /* logits and ppl */
    const char *reply;                /* logits: ids scored after the prompt */
    const char *file, *msgs;          /* prompt bytes, or a whole conversation */
    const char *tools;                /* --dump-prompt: a JSON array of tools */
    const char *system;               /* a system turn ahead of the user's */
    const char *query, *instruction;  /* rerank: what the documents are scored
                                       * against, and what relevance means */
    const char *effort;               /* reasoning_effort, for the templates
                                       * that read it */
    const char *questions, *get;      /* decide: -q's file, and --get's name */
    const char *tables;               /* --tables: otsl or html */
    const char *task;                 /* --task: an OCR file's task, by id */
    int   ctx, n_predict, stats, raw, thinking, warm, dump_prompt, show_top;
    int   n_given;                    /* -n was given: an OCR answer takes it, not its task's cap */
    int   top, all, json, verbose, think_budget, draft;
    int   dims;                       /* embed: keep the first D components */
    int   image_tokens;               /* the most tokens one image becomes; 0 = the file's */
    int   no_enlarge;                 /* --no-enlarge: every picture at its own size */
    /* `embed` takes a list of inputs where every other command takes one
     * prompt, so its bare words are collected instead of being an error. */
    const char **inputs;
    int   n_inputs, cap_inputs, multi;
    float steer_scale;
    pn_sampler_cfg samp;
    uint8_t src[GS_N];                /* SRC_*; 0 until something sets it */
    image_list images;                /* --image, for the prompt or the first turn */
} opts;

static opts default_opts(void) {
    opts o = {
        .ctx = 0, .n_predict = -1, .stats = 1, .warm = 1, .top = 10,
        .steer_scale = 1.0f, .draft = PN_DRAFT_DEFAULT,
        .samp = { .temperature = 0.7f, .top_p = 0.95f, .repeat_penalty = 1.0f },
    };
    return o;
}

static void usage(void) {
    fprintf(stderr,
"pinfer %s - a small inference engine for small models (backend: %s, arch: %s)\n"
"\n"
"  pinfer <model.pnf>                chat\n"
"  pinfer <model.pnf> \"a question\"   one answer, then exit\n"
"  pinfer serve    <model.pnf>       OpenAI-compatible API\n"
"  pinfer bench    <model.pnf>       prefill / decode throughput\n"
"  pinfer ppl      <model.pnf> t.txt perplexity of a text file\n"
"  pinfer logits   <model.pnf> \"x\"   the next-token distribution\n"
"  pinfer tokenize <model.pnf> \"x\"   token ids and their pieces\n"
"  pinfer embed    <model.pnf> \"x\"   an embedding vector per input, as JSON\n"
"  pinfer rerank   <model.pnf> \"doc\" documents scored against --query\n"
"  pinfer decide   <model.pnf> -q q.json \"state\"  a decision model's answers\n"
"  pinfer info     <model.pnf>       header, params, tensors, tokenizer\n"
"\n"
"An embedding model, a reranker or a decision model answers only `embed`,\n"
"`rerank` or `decide` (and its endpoint on `serve`); asked to chat, it says\n"
"which command it is for.\n"
"\n"
"The model may be left out if there is exactly one .pnf in ./models or ./\n"
"\n"
"  -c N        context window (default: room for high-effort reasoning on a\n"
"              file that reasons, else 8192, held to what this machine's\n"
"              memory fits; clamped to the file's)\n"
"  -n N        tokens to generate (default -1: until the model stops, with\n"
"              the context as the bound; an OCR task's answer stops at its\n"
"              cap, 12288 for a layout and 6144 for the rest, which -n\n"
"              replaces and -n -1 lifts)\n"
"  -t N        threads (default: every online core; PN_THREADS overrides)\n"
"  --temp F    temperature (default 0.7, 0 = greedy)\n"
"  --top-p F   nucleus sampling (default 0.95)\n"
"  --top-k N   top-k cutoff (default off)\n"
"  --min-p F   drop anything under F times the best token (default off)\n"
"  --repeat F  repetition penalty on every id the prompt and the answer\n"
"              hold, outside a reasoning block (default 1.0, off)\n"
"  --presence F  penalty on every token of the answer so far (default 0)\n"
"  --seed N    RNG seed\n"
"  --system TEXT  a system turn ahead of the conversation\n"
"  --raw       feed the prompt verbatim, no chat template\n"
"  --json      the answer is one valid JSON value and nothing else; with\n"
"              --think the reasoning stays prose and only the answer is JSON\n"
"              (on `pinfer logits` and `pinfer bench` the same word means\n"
"              JSON output instead: bench writes one record, its lines to stderr)\n"
"  --think     let the model reason first, where the template has a block\n"
"  --think-budget N  close the reasoning block after N tokens and answer\n"
"  --reasoning-effort low|medium|high  read by Granite 4.2 (\"low\" only), by\n"
"              K2-Horizon, which opens a different reasoning block for each,\n"
"              and by Spark-X2.6 (\"low\", or high for the others); the rest\n"
"              read nothing and ignore it\n"
"  --show-top K  print the K best alternatives under each generated token\n"
"  --draft K   prompt-lookup decoding: propose up to K tokens per step from\n"
"              what the context already says and verify them in one pass\n"
"              (default 15, 0 = off). Free when nothing repeats, several times\n"
"              faster when the answer quotes the prompt.\n"
"  --steer F [--steer-scale K]   a .pnv steering vector\n"
"  --lora F    a .pna adapter\n"
"  --file F    the prompt is the bytes of F, not an argument; on `embed` and\n"
"              `rerank` it is one input per line\n"
"  --dims D    embed: keep the first D components of each vector, renormalised\n"
"              when the file's vectors are unit length (Matryoshka)\n"
"  --query Q   rerank: the query every document is scored against\n"
"  --instruction I  rerank: what relevance means here, in place of the\n"
"              instruction the file was converted with\n"
"  --top N     rerank: keep the N best (default: all); on `logits` it is how\n"
"              many tokens of the distribution are printed\n"
"  --messages F  a whole conversation instead of one user turn: an\n"
"              OpenAI-style JSON array of {\"role\", \"content\"} objects,\n"
"              assistant tool_calls included\n"
"  --tools F   with --messages: an OpenAI-style JSON array of tools, rendered\n"
"              into the prompt the way the server renders a request's\n"
"  --image F   a JPEG, PNG or binary PPM (P6) shown to the model ahead of\n"
"              the prompt, or of the first chat turn; repeat it for more\n"
"              than one. In a chat, /image F attaches one to the next turn.\n"
"              Needs a file converted with its vision tower (Qwen3.5,\n"
"              Gemma 4 E2B and E4B, LFM2.5-VL, North-Micro-Vision).\n"
"              An image with no prompt is asked the file's own question\n"
"              when it has one, or sent alone where that is how its card\n"
"              asks (an OCR model's: read the page).\n"
"  --image-tokens N  the most tokens one image becomes (default: the file's,\n"
"              v.max_tokens). More reads finer text and costs encode time\n"
"              that grows faster than N; fewer is quicker\n"
"  --no-enlarge  read every picture at its own size, where a task that\n"
"              reads a page would enlarge a small one (--task)\n"
"  --task ID   an OCR file's prompt for one job, by name: the card's own for\n"
"              a page, a table, a formula... (an ID the file lacks lists\n"
"              its tasks). Where a task takes fields or a question, the\n"
"              prompt argument is that: --task kie \"date, total\". A task\n"
"              that reads a page enlarges one under 2048 px on its long\n"
"              edge toward 2048, by 4x at the most, and --image-tokens\n"
"              holds that as it holds any picture. Without --task, one\n"
"              picture is read as the file's own task for a page reads it,\n"
"              enlarged and capped, with a prompt of yours as written, and\n"
"              a line on stderr names the task (pinfer info lists them)\n"
"  --tables html|otsl  for a model that writes its tables as OTSL\n"
"              (Xiaomi-OCR-0): rewrite each as an HTML table, which a\n"
"              Markdown viewer draws (the default), or leave its own form\n"
"  --dump-prompt  print the rendered template and exit, plus one newline\n"
"  --no-stats  hide the timings printed after each answer\n"
"  -v          say what was loaded: arch, backend, weight type and source\n"
"  --no-warm   skip reading the weights into page cache first\n"
"  --          end of options, so a prompt may start with a dash\n"
"\n"
"pinfer ppl also takes --dump-nll FILE, one negative log-likelihood per\n"
"position, for a paired comparison between two files; so does pinfer\n"
"logits with --reply IDS, for a given answer after the prompt.\n"
"\n"
"Environment: PINFER_OPTS holds extra command-line words, parsed ahead of the\n"
"real ones, so the same option on the command line still wins. PINFER_MODEL\n"
"names the model when the command line does not. A sampling value nobody\n"
"gives comes from the file's own gen.* defaults; -v says which.\n",
            PINFER_VERSION, pn_backend_name, pn_arch_list());
    exit(1);
}

static int ends_with(const char *s, const char *suffix) {
    size_t n = strlen(s), k = strlen(suffix);
    return n >= k && !strcmp(s + n - k, suffix);
}

/* An existing file is the model and anything else is the prompt. */
static int readable(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f) fclose(f);
    return f != NULL;
}

/* PINFER_OPTS in front of the real arguments, so that a word on the command
 * line overrides one in the environment by being parsed later. Splitting on
 * whitespace is all it does: an option whose value has a space in it belongs
 * on the command line. */
static char **argv_with_env(int argc, char **argv, int *n_all, int *n_env) {
    const char *e = getenv("PINFER_OPTS");
    char *copy = (e && *e) ? strdup(e) : NULL;
    int cap = argc + 64, n = 0;
    char **all = pn_alloc((size_t)cap * sizeof *all);
    for (char *p = copy; p && *p && n < cap; ) {
        while (*p == ' ' || *p == '\t' || *p == '\n') p++;
        if (!*p) break;
        all[n++] = p;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n') p++;
        if (*p) *p++ = 0;
    }
    *n_env = n;
    for (int i = 0; i < argc && n < cap; i++) all[n++] = argv[i];
    *n_all = n;
    return all;
}

/* A bare word: the prompt, for every command but `embed`, which embeds each
 * of them in turn and so keeps the list. `prompt` is still set there, because
 * it is what says the first word was already taken and the next one is not a
 * model path. */
static void take_word(opts *o, const char **prompt, const char **extra, const char *a) {
    if (!o->multi) {
        if (!*prompt) *prompt = a; else if (!*extra) *extra = a;
        return;
    }
    if (o->n_inputs == o->cap_inputs) {
        o->cap_inputs = o->cap_inputs ? o->cap_inputs * 2 : 8;
        if (!(o->inputs = realloc(o->inputs, (size_t)o->cap_inputs * sizeof *o->inputs)))
            pn_die("out of memory");
    }
    o->inputs[o->n_inputs++] = a;
    if (!*prompt) *prompt = a;
}

/* --seed: any 64-bit value, written in full. */
static uint64_t arg_seed(const char *s) {
    char *end;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (end == s || *end || errno == ERANGE || s[0] == '-')
        pn_die("--seed takes a whole number from 0 to %llu, not '%s'", ULLONG_MAX, s);
    return (uint64_t)v;
}

/* --repeat divides a seen token's logit by the penalty, so 0 cannot be one. */
static float arg_repeat(const char *s) {
    float v = (float)pn_arg_float("--repeat", s, 0, HUGE_VAL);
    if (v == 0.0f) pn_die("--repeat 0: the penalty divides, so it is above 0 (1 is off)");
    return v;
}

/* Shared by every command that loads a model. Returns the first argument it
 * did not consume, which is the prompt if there is one. */
static const char *parse_opts(int argc, char **argv, opts *o) {
    const char *prompt = NULL, *extra = NULL;
    int bare = 0;                       /* everything after "--" is a word */
    int n_env = 0, n_all = 0;
    char **all = argv_with_env(argc, argv, &n_all, &n_env);
    for (int i = 0; i < n_all; i++) {
        const char *a = all[i];
        #define NEXT() (i + 1 < n_all ? all[++i] : (usage(), ""))
        #define SET(f) (o->src[f] = (uint8_t)(i < n_env ? SRC_ENV : SRC_ARGV))
        /* A prompt may legitimately start with a dash - "-42" is a question
         * about a number, not a flag - so there has to be a way to say so. */
        if (bare) take_word(o, &prompt, &extra, a);
        else if (!strcmp(a, "--")) bare = 1;
        else if (!strcmp(a, "-c") || !strcmp(a, "--ctx")) o->ctx = (int)pn_arg_int(a, NEXT(), 1, INT_MAX);
        else if (!strcmp(a, "-n")) { o->n_predict = (int)pn_arg_int(a, NEXT(), -1, INT_MAX); o->n_given = 1; }
        else if (!strcmp(a, "-t") || !strcmp(a, "--threads")) pn_set_nthreads(pn_arg_threads(a, NEXT()));
        else if (!strcmp(a, "--temp")) { o->samp.temperature = (float)pn_arg_float(a, NEXT(), 0, HUGE_VAL); SET(GS_TEMP); }
        else if (!strcmp(a, "--top-p")) { o->samp.top_p = (float)pn_arg_float(a, NEXT(), 0, 1); SET(GS_TOP_P); }
        else if (!strcmp(a, "--top-k")) { o->samp.top_k = (int)pn_arg_int(a, NEXT(), 0, INT_MAX); SET(GS_TOP_K); }
        else if (!strcmp(a, "--min-p")) { o->samp.min_p = (float)pn_arg_float(a, NEXT(), 0, 1); SET(GS_MIN_P); }
        else if (!strcmp(a, "--repeat")) { o->samp.repeat_penalty = arg_repeat(NEXT()); SET(GS_REPEAT); }
        else if (!strcmp(a, "--presence")) { o->samp.presence_penalty = (float)pn_arg_float(a, NEXT(), -HUGE_VAL, HUGE_VAL); SET(GS_PRESENCE); }
        else if (!strcmp(a, "--seed")) o->samp.seed = arg_seed(NEXT());
        else if (!strcmp(a, "--system")) o->system = NEXT();
        else if (!strcmp(a, "--raw")) o->raw = 1;
        else if (!strcmp(a, "--think")) o->thinking = 1;
        else if (!strcmp(a, "--think-budget")) o->think_budget = (int)pn_arg_int(a, NEXT(), 0, INT_MAX);
        else if (!strcmp(a, "--reasoning-effort")) o->effort = NEXT();
        else if (!strcmp(a, "--show-top")) o->show_top = (int)pn_arg_int(a, NEXT(), 0, INT_MAX);
        else if (!strcmp(a, "--draft")) o->draft = (int)pn_arg_int(a, NEXT(), 0, PN_DRAFT_MAX);
        else if (!strcmp(a, "--steer")) o->steer = NEXT();
        else if (!strcmp(a, "--steer-scale")) o->steer_scale = (float)pn_arg_float(a, NEXT(), -HUGE_VAL, HUGE_VAL);
        else if (!strcmp(a, "--lora")) o->lora = NEXT();
        else if (!strcmp(a, "--ids")) o->ids = NEXT();
        else if (!strcmp(a, "--dump")) o->dump = NEXT();
        else if (!strcmp(a, "--dump-nll")) o->nll = NEXT();
        else if (!strcmp(a, "--reply")) o->reply = NEXT();
        else if (!strcmp(a, "--image-tokens")) o->image_tokens = (int)pn_arg_int(a, NEXT(), 0, INT_MAX);
        else if (!strcmp(a, "--no-enlarge")) o->no_enlarge = 1;
        else if (!strcmp(a, "--top")) o->top = (int)pn_arg_int(a, NEXT(), 0, INT_MAX);
        else if (!strcmp(a, "--dims")) o->dims = (int)pn_arg_int(a, NEXT(), 0, INT_MAX);
        else if (!strcmp(a, "--query")) o->query = NEXT();
        else if (!strcmp(a, "--instruction")) o->instruction = NEXT();
        else if (!strcmp(a, "-q") || !strcmp(a, "--questions")) o->questions = NEXT();
        else if (!strcmp(a, "--get")) o->get = NEXT();
        else if (!strcmp(a, "--all")) o->all = 1;
        else if (!strcmp(a, "--json")) o->json = 1;
        else if (!strcmp(a, "--file")) o->file = NEXT();
        else if (!strcmp(a, "--messages")) o->msgs = NEXT();
        else if (!strcmp(a, "--image")) image_add(&o->images, NEXT());
        else if (!strcmp(a, "--tables")) {
            o->tables = NEXT();
            if (strcmp(o->tables, "html") && strcmp(o->tables, "otsl"))
                pn_die("--tables is html or otsl, not %s", o->tables);
        }
        else if (!strcmp(a, "--task")) o->task = NEXT();
        else if (!strcmp(a, "--tools")) o->tools = NEXT();
        else if (!strcmp(a, "--dump-prompt")) o->dump_prompt = 1;
        else if (!strcmp(a, "--no-stats")) o->stats = 0;
        else if (!strcmp(a, "--stats")) o->stats = 1;
        else if (!strcmp(a, "--no-warm")) o->warm = 0;
        else if (!strcmp(a, "-v") || !strcmp(a, "--verbose")) o->verbose = 1;
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) usage();
        /* a lone "-" is a word: `pinfer decide -q f -` reads stdin */
        else if (a[0] == '-' && a[1]) { fprintf(stderr, "pinfer: unknown option %s\n", a); usage(); }
        /* the first bare word is the model if it names a file, otherwise it is
         * the prompt - so both `pinfer m.pnf "hi"` and `pinfer "hi"` work.
         * A word ending in .pnf was meant as a file whether or not it opens,
         * and saying so beats explaining that the prompt has too many words. */
        else if (!o->model && !prompt && readable(a)) o->model = a;
        else if (!o->model && !prompt && ends_with(a, ".pnf")) pn_die("cannot open %s", a);
        else take_word(o, &prompt, &extra, a);
        #undef NEXT
        #undef SET
    }
    pn_nthreads();      /* PN_THREADS is held to -t's range here, with the flags */
    /* A prompt that contains newlines, control tokens or a leading dash is
     * awkward as an argument, so it can arrive as a file instead. */
    if (o->file && o->multi) {
        /* one input per line, so a text that starts with a dash - or is long
         * enough to be awkward as an argument - is still an input */
        size_t len;
        if (o->n_inputs) pn_die("--file and a text argument are both given");
        char *buf = read_file(o->file, &len);
        for (char *q = buf; q < buf + len; ) {
            char *e = strchr(q, '\n');
            if (e) { *e = 0; if (e > q && e[-1] == '\r') e[-1] = 0; }
            if (*q) take_word(o, &prompt, &extra, q);
            q = e ? e + 1 : buf + len;
        }
    } else if (o->file) {
        size_t len;
        if (prompt) pn_die("--file and a prompt argument are both given");
        prompt = read_file(o->file, &len);
    }
    if (extra) pn_die("too many arguments (%s). Quote the prompt?", extra);
    if (!o->model) o->model = getenv("PINFER_MODEL");
    if (!o->model) o->model = pn_find_model();
    if (!o->model) pn_die("no model given, PINFER_MODEL unset, and no single "
                          ".pnf in ./models or ./");
    return prompt;
}

static const char *src_of(int s) {
    switch (s) {
    case SRC_ARGV:       return "command line";
    case SRC_ENV:        return "PINFER_OPTS";
    case SRC_FILE_THINK: return "file, thinking";
    case SRC_FILE:       return "file";
    default:             return "default";
    }
}

/* Fill the sampling values nobody gave from the file's own gen.* table. Runs
 * after the model is loaded and before the sampler is built. */
static void sampling_defaults(opts *o, const pn_model *m) {
    float v[GS_N] = { o->samp.temperature, o->samp.top_p, (float)o->samp.top_k,
                      o->samp.min_p, o->samp.presence_penalty, o->samp.repeat_penalty };
    /* JSON repeats its keys by construction, so the penalty that keeps prose
     * from looping flips near-ties there (core/serve.c has the number); the
     * built-in default steps aside and the file's own value still wins. */
    if (o->json && !o->src[GS_REPEAT]) v[GS_REPEAT] = 1.0f;
    for (int i = 0; i < GS_N; i++) {
        if (o->src[i]) continue;                 /* argv or PINFER_OPTS said so */
        int src;
        v[i] = pn_gen_default(m, o->thinking, gs_key[i], v[i], &src);
        o->src[i] = (uint8_t)src;
    }
    o->samp.temperature      = v[GS_TEMP];
    o->samp.top_p            = v[GS_TOP_P];
    o->samp.top_k            = (int)v[GS_TOP_K];
    o->samp.min_p            = v[GS_MIN_P];
    o->samp.presence_penalty = v[GS_PRESENCE];
    o->samp.repeat_penalty   = v[GS_REPEAT];
    if (!o->verbose) return;
    fprintf(stderr, "pinfer: sampling: temperature %g (%s), top_p %g (%s), "
                    "top_k %d (%s), min_p %g (%s), presence %g (%s), repeat %g (%s)\n",
            (double)o->samp.temperature, src_of(o->src[GS_TEMP]),
            (double)o->samp.top_p, src_of(o->src[GS_TOP_P]),
            o->samp.top_k, src_of(o->src[GS_TOP_K]),
            (double)o->samp.min_p, src_of(o->src[GS_MIN_P]),
            (double)o->samp.presence_penalty, src_of(o->src[GS_PRESENCE]),
            (double)o->samp.repeat_penalty, src_of(o->src[GS_REPEAT]));
}

static const char *src_name(uint32_t s) {
    switch (s) {
    case PN_SRC_GGUF:   return "official GGUF, values preserved";
    case PN_SRC_MERGED: return "LoRA merged, then quantized";
    default:            return "checkpoint, quantized by the converter";
    }
}

/* What a command needs the file to be. Chat and one-shot answers need a
 * language model. ppl and logits need a next-token head, which a decoder
 * turned embedder or reranker still has (the reranker's score is two of its
 * logits) and an encoder does not. embed and rerank need a file converted
 * for them, and bench takes any file. */
enum { NEED_ANY, NEED_LM, NEED_HEAD, NEED_EMBED, NEED_RERANK, NEED_DECIDE };

/* The one line a file gets when it was converted for something else, naming
 * the command it is for. Before the weights are warmed, because on a card
 * that is seconds spent on a run that is about to stop. */
static void refuse_kind(const pn_model *m, const char *path, int need) {
    int kind = pn_model_kind(m);
    if (need == NEED_ANY || (need == NEED_HEAD && !m->bidir && !m->headless)
        || (need == NEED_HEAD && m->bidir && pn_has_param(m, "tc.n_heads"))
        || (need == NEED_LM && kind == PN_KIND_LM)
        || (need == NEED_EMBED && kind == PN_KIND_EMBED)
        || (need == NEED_RERANK && kind == PN_KIND_RERANK)
        || (need == NEED_DECIDE && kind == PN_KIND_DECIDE))
        return;
    if (kind == PN_KIND_EMBED && !pn_has_param(m, "embed.pool"))
        pn_die("%s is an encoder with no pooling and no token heads: `pinfer embed %s "
               "\"text\" --dump states.npy` gives its states", m->hdr.name, path);
    if (kind == PN_KIND_EMBED)
        pn_die("%s is an embedding model: `pinfer embed %s \"text\"` gives its vectors, "
               "and `pinfer serve` answers /v1/embeddings", m->hdr.name, path);
    if (kind == PN_KIND_RERANK)
        pn_die("%s is a reranker: `pinfer rerank %s --query Q \"doc\"` scores documents, "
               "and `pinfer serve` answers /v1/rerank", m->hdr.name, path);
    if (kind == PN_KIND_DECIDE && need == NEED_HEAD)
        pn_die("%s is a decision model with a head of its own and no next-token head: "
               "`pinfer decide %s -q questions.json \"state\"` asks it", m->hdr.name, path);
    if (kind == PN_KIND_DECIDE)
        pn_die("%s is a decision model, and it writes no text: `pinfer decide %s -q "
               "questions.json \"state\"` asks it, and `pinfer serve` answers /v1/systemone",
               m->hdr.name, path);
    pn_die("%s is a language model, not %s: it carries no %s param. "
           "`pinfer %s \"a question\"` asks it", m->hdr.name,
           need == NEED_EMBED ? "an embedding model" : need == NEED_RERANK ? "a reranker"
                              : "a decision model",
           need == NEED_EMBED ? "embed.pool" : need == NEED_RERANK ? "rerank.yes" : "decide.recipe",
           path);
}

/* The same, for an image given to a file that cannot see one. */
static void refuse_images(const pn_model *m, const image_list *il) {
    if (il->n && !pn_model_has_vision(m))
        pn_die("%s takes text only: images need a file converted with its vision "
               "tower (Qwen3.5, Gemma 4, LFM2.5-VL, LFM3-VL, North-Micro-Vision, "
               "EmbeddingGemma 2)",
               m->hdr.name);
}

/* Reading the weights up front costs a few seconds once. Skipping it makes the
 * first token pay for the whole model coming off the card, which reads as the
 * runtime being slow rather than the storage. */
static void load(pn_model *m, pn_ctx **c, const opts *o, int need) {
    double t0 = pn_time_ms();
    pn_model_load(m, o->model);
    refuse_kind(m, o->model, need);
    refuse_images(m, &o->images);
    if (o->warm) {
        double mbs = pn_model_prefault(m);
        fprintf(stderr, "pinfer: warmed %.2f GB at %.0f MB/s%s%s\n",
                (m->map_size - m->hdr.data_off - m->cold_size - m->tower_size) / 1e9, mbs,
                m->cold ? " (the cold table stays on disk)" : "",
                m->tower ? " (the vision tower waits for an image)" : "");
    }
    /* Before the context: a text-only file ignores it, so PINFER_OPTS can
     * carry one budget for every file on a board. */
    if (o->image_tokens < 0) pn_die("--image-tokens %d is not a count", o->image_tokens);
    pn_vision_set_budget(m, (uint32_t)o->image_tokens);
    /* No -c: a language model gets what its reasoning needs and the board
     * holds (pn_ctx_default), the other commands the 8192 they measure at. */
    uint32_t ctx = o->ctx ? (uint32_t)o->ctx : need == NEED_LM ? pn_ctx_default(m, 8192) : 8192;
    *c = pn_ctx_new(m, ctx);
    /* The loaders print their own one line and return NULL, because the server
     * must survive a bad path; on the command line there is nothing to survive
     * for, so a refusal ends the run without a second message. */
    if (o->steer) {
        pn_steer *s = pn_steer_load(o->steer, m);
        if (!s) exit(1);
        pn_ctx_set_steer(*c, s, o->steer_scale);
    }
    if (o->lora) {
        (*c)->lora = pn_lora_load(o->lora, m);
        if (!(*c)->lora) exit(1);
    }
    /* One file is one model here - the quantization was chosen for the user
     * when the file was built - so the file's own name is the line, and what
     * is inside it is a -v away. */
    const char *base = strrchr(o->model, '/');
    fprintf(stderr, "pinfer: %s ready in %.1f s\n", base ? base + 1 : o->model,
            (pn_time_ms() - t0) / 1000.0);
    if (o->verbose) {
        fprintf(stderr, "pinfer: %s; %s arch on %s, %d threads, ctx %u; %s weights, %s\n",
                m->hdr.name, m->arch->name, pn_backend_name, pn_nthreads(), (*c)->max_ctx,
                pn_type_name(m->hdr.weight_type), src_name(m->hdr.quant_source));
        const char *k, *v;
        for (uint32_t i = 0; pn_model_meta_at(m, i, &k, &v); i++)
            fprintf(stderr, "pinfer: %s: %s\n", k, v);
    }
}

/* -------------------------------------------------------------- images -- */

/* A user turn's content: a placeholder for each picture, ahead of the text,
 * which is where the model cards put them. With no text the pictures are
 * asked `ask` where there is one: the file's own question for a picture
 * (image.prompt) after a user who typed nothing, and nothing after an OCR
 * task, whose prompt is sent as the card gives it, so an empty one sends the
 * pictures alone. The caller frees it. */
static char *with_images(const pn_model *m, const char *text, int n_img, const char *ask) {
    const char *mark = pn_chat_image_marker(m->chat_id);
    if (n_img && !mark) pn_die("%s's template has no images", m->hdr.name);
    if (n_img && !*text && ask) text = ask;
    size_t len = strlen(text) + (size_t)n_img * (mark ? strlen(mark) : 0) + 1;
    char *s = pn_alloc(len);
    for (int i = 0; i < n_img; i++) strcat(s, mark);
    strcat(s, text);
    return s;
}

/* Read and embed every image, widen each one's pad to its rows, and give
 * the context each image at the slot it will land on: c->pos, where this
 * prompt starts, plus where its pads begin. On the command line a reason is
 * the whole of handling a failure, so every one dies with its own. */
/* Image i of the list, read and through the encoder into e, enlarged as
 * `job` enlarges a small page where it is a page task (pn_ocr_page_edge and
 * pn_ocr_page_scale), and at its own size for any other task or none. */
static void embed_image(pn_model *m, image_list *il, int i, const pn_ocr_task *job, pn_image_embeds *e) {
    char why[400];
    uint32_t most = pn_image_max_pixels(m);
    uint8_t *rgb;
    uint32_t w, h;
    const char *s = il->src[i];
    if (il->rgb[i]) {
        rgb = il->rgb[i]; w = il->w[i]; h = il->h[i];
        il->rgb[i] = NULL;
    } else if (!strncmp(s, "data:", 5) ? pn_image_from_url(s, most, &rgb, &w, &h, why, sizeof why)
                                       : pn_image_read(s, most, &rgb, &w, &h, why, sizeof why)) {
        pn_die("image %d: %s", i + 1, why);
    }
    pn_image img = { w, h, rgb, pn_ocr_page_edge(job), pn_ocr_page_scale(job) };
    if (pn_image_embed(m, &img, e, why, sizeof why)) pn_die("image %d: %s", i + 1, why);
    free(rgb);
}

static int attach_images(pn_model *m, pn_ctx *c, int32_t *toks, int n, int cap,
                         image_list *il, const pn_ocr_task *job) {
    if (!il->n) return n;
    refuse_images(m, il);
    pn_image_embeds e[MAX_IMAGES];
    uint32_t at[MAX_IMAGES];
    for (int i = 0; i < il->n; i++) embed_image(m, il, i, job, &e[i]);
    const char *bad = "";
    int nn = pn_image_expand(m, toks, n, cap, e, il->n, at, &bad);
    if (nn < 0) pn_die("%s", bad);
    for (int i = 0; i < il->n; i++) {
        pn_ctx_add_image(c, c->pos + at[i], &e[i]);
        pn_image_embeds_free(&e[i]);
    }
    return nn;
}

/* --messages: a whole conversation as an OpenAI-style array, rendered through
 * the file's template the way the server renders a request's. A single user
 * turn cannot show what a template does with a system turn or with an
 * earlier assistant reply, and those are where the renderings drift;
 * `template-check` is the caller. Image parts' URLs go to `il`. */
static pn_chat *load_messages(const opts *o, const pn_model *m, image_list *il) {
    size_t len;
    pn_json_doc d;
    char *src = read_file(o->msgs, &len);
    if (pn_json_parse(&d, src, 1) < 0 || !pn_json_root(&d)
        || pn_json_root(&d)->kind != PNJ_ARR)
        pn_die("%s: expected a JSON array of {\"role\", \"content\"}", o->msgs);
    pn_chat *ch = pn_chat_new(m->chat_id);
    pn_chat_set_thinking(ch, o->thinking);
    pn_chat_set_effort(ch, o->effort);
    if (o->tools) {
        char *tl = read_file(o->tools, &len);
        pn_chat_set_tools(ch, tl);
        free(tl);
    }
    if (o->system) pn_chat_add(ch, "system", o->system);
    for (int i = pn_json_root(&d)->first; i >= 0; i = d.nodes[i].next) {
        const char *role = pn_json_str(&d, &d.nodes[i], "role", "user");
        const char *urls[MAX_IMAGES];
        char why[160];
        int nu;
        char *text = pn_chat_content(m->chat_id, role, &d,
                                     pn_json_get(&d, &d.nodes[i], "content"),
                                     urls, MAX_IMAGES, &nu,
                                     pn_model_meta(m, "image.prompt"), why, sizeof why);
        if (!text) pn_die("%s: %s", o->msgs, why);
        for (int k = 0; k < nu && k < MAX_IMAGES; k++) image_add(il, urls[k]);
        pn_chat_add(ch, role, text);
        free(text);
        pn_chat_add_tool_fields(ch, &d, &d.nodes[i]);
    }
    pn_json_free(&d);
    return ch;
}

/* ---------------------------------------------------------- generation -- */

typedef struct {
    pn_model *m;
    pn_ctx   *c;
    pn_sampler *s;
    int n_predict, print, stats, show_top;
    const pn_think_spec *think;   /* NULL when this template has no block */
    int think_budget;
    int dim;                      /* a terminal: reasoning dimmed, markers hidden */
    unsigned md;                  /* a terminal: PN_MD_* flags, 0 = the model's bytes */
    int draft;
    /* Every id the context holds, carried from turn to turn: the drafter looks
     * for repeats in the whole conversation, not just in this turn's tail. */
    int32_t *hist;
    int hist_n, hist_cap;
    pn_json_mode *jm;             /* --json: built once, reset per answer */
    int tables;                   /* the answer's OTSL tables go out as HTML */
    const pn_ocr_task *capped;    /* the OCR task whose cap n_predict is, or NULL */
} runner;

/* One answer's cap: -n's where it was given, else the OCR task's own
 * (pn_ocr_max_tokens), which a chat's answer, t NULL, does not have. */
static void cap_answer(runner *r, const opts *o, const pn_ocr_task *t) {
    r->n_predict = o->n_given ? o->n_predict : pn_ocr_max_tokens(t);
    r->capped = o->n_given ? NULL : t;
}

/* A token as the listings show it (--show-top, logits, tokenize): a byte
 * that is not part of a well-formed character as \xNN, so that a token
 * holding part of one says which bytes it has, where U+FFFD would make all
 * of them look alike. With `esc`, also tokenize's escapes for \n, \r, \t
 * and \, which keep it one token to a line. A piece is at most 511 bytes
 * (pn_tok_piece) and a byte at most four here. */
#define SHOWN_MAX (4 * 512)
static const char *tok_shown(pn_tokenizer *t, int32_t id, int esc, char *buf) {
    const char *s = pn_tok_piece(t, id);
    size_t n = strlen(s), o = 0;
    for (size_t i = 0; i < n;) {
        unsigned char c = (unsigned char)s[i];
        int k = pn_utf8_char(s + i, n - i);
        const char *e = !esc ? NULL : c == '\n' ? "\\n" : c == '\r' ? "\\r"
                      : c == '\t' ? "\\t" : c == '\\' ? "\\\\" : NULL;
        if (k < 0) { snprintf(buf + o, 5, "\\x%02x", c); o += 4; i++; }
        else if (e) { memcpy(buf + o, e, 2); o += 2; i++; }
        else { memcpy(buf + o, s + i, (size_t)k); o += (size_t)k; i += (size_t)k; }
    }
    buf[o] = 0;
    return buf;
}

static void show_alternatives(runner *r, const float *logits) {
    int k = r->show_top;
    int32_t *idx = pn_alloc((size_t)k * sizeof(int32_t));
    float *lp = pn_alloc((size_t)k * sizeof(float));
    char sh[SHOWN_MAX];
    pn_topk_logprobs(logits, r->m->vocab, k, idx, lp);
    fprintf(stderr, "\n    ");
    for (int i = 0; i < k && idx[i] >= 0; i++)
        fprintf(stderr, "%s%s %.3f", i ? " | " : "",
                tok_shown(r->m->tok, idx[i], 0, sh), pn_expf(lp[i]));
    fputc('\n', stderr);
    free(idx); free(lp);
}

/* The Markdown renderer writes through the word wrapper, so wrapping sees
 * the styled text and counts its SGR as zero width. */
static int md_write(void *wrp, const char *s, size_t n) {
    wrap_put(wrp, s, (int)n);
    return 0;
}

/* One renderer covers one run of one kind of text - the reasoning, the
 * budget's forced sentence, the answer - and is finished before anything
 * else goes out, so what it still holds (a line start, a link that never
 * closed) is written ahead of the next escape, and its style is reset. */
static void md_close(pn_md *md, int *open) {
    if (*open) pn_md_finish(md);
    *open = 0;
}

/* Where the answer's bytes go: the word wrapper, through the Markdown
 * renderer when a terminal has one. The table rewriter writes here too. */
typedef struct {
    const runner *r;
    wrapper *wrp;
    pn_md *md;
    int *md_open, dimmed;
} sink;

static int sink_write(void *user, const char *s, size_t n) {
    sink *k = user;
    if (!k->r->md) { wrap_put(k->wrp, s, (int)n); return 0; }
    /* The reasoning goes through the renderer as well, as plain text: its
     * markup still disappears and its controls are still made harmless, but
     * no style of the renderer's resets the dim. It is prose, whatever form
     * the answer after it takes, so it is never verbatim. */
    if (!*k->md_open) {
        pn_md_init(k->md, md_write, k->wrp,
                   k->dimmed ? k->r->md & ~(unsigned)(PN_MD_ANSI | PN_MD_VERBATIM) : k->r->md);
        *k->md_open = 1;
    }
    pn_md_feed(k->md, s, n);
    return 0;
}

/* Streams generated tokens to stdout. Returns the number generated. */
static int generate(runner *r, const int32_t *prompt, int n_prompt) {
    long two0, back0;
    pn_head_stats(r->c, &two0, &back0);
    pn_gen *g = pn_gen_new(r->c, r->s, r->n_predict, r->show_top > 0);
    pn_gen_set_draft(g, r->draft);
    if (r->hist) pn_gen_history(g, r->hist, r->hist_n);
    if (r->think) pn_gen_set_think(g, r->think, r->think_budget);
    if (r->jm) pn_gen_set_json(g, r->jm);
    pn_gen_prompt(g, prompt, n_prompt);

    char piece[512];
    wrapper wrp;
    wrap_init(&wrp);
    /* An answer printed as written is not wrapped either: each break of the
     * wrapper's is a newline in what is copied off the screen, and a JSON
     * string with one in it is no longer JSON. The terminal wraps it. */
    if (r->md & PN_MD_VERBATIM) wrp.width = 0;
    int dimmed = 0, forced = 0, skip_ws = 0;
    pn_md md;
    int md_open = 0;
    sink sk = { r, &wrp, &md, &md_open, 0 };
    /* Well-formed UTF-8 only, on a terminal and on a pipe: what is not
     * becomes U+FFFD, as serve and transformers' decode write it, and a
     * character cut across tokens comes out whole (core/utf8.h). */
    pn_utf8 u8 = {0};
    char fixed[3 * (sizeof piece + 1)];
    size_t nf;
    pn_otsl tb = {0};
    pn_otsl_init(&tb, sink_write, &sk);

    for (;;) {
        int32_t tok[PN_CHUNK];
        int got = pn_gen_step(g, tok, PN_CHUNK);
        for (int i = 0; i < got; i++) {
            /* the closing text a think budget feeds in has no distribution of
             * its own, so there are no alternatives to show under it */
            const float *lgt = pn_gen_logits(g, i);
            if (r->show_top > 0 && lgt) show_alternatives(r, lgt);
            if (!r->print || pn_tok_is_control(r->m->tok, tok[i])) continue;
            int kind = pn_gen_kind(g, i);
            /* A terminal gets the reasoning dimmed, a blank line where it ends
             * and no markers at all. A pipe gets the text of every token the
             * model wrote, markers and all, because that is what the tools
             * downstream read. */
            if (r->dim) {
                int think = kind == PN_TOK_THINK || kind == PN_TOK_FORCE;
                /* the budget's own sentence: dim like the block, and italic so
                 * it does not pass for something the model decided to say */
                if (kind != PN_TOK_FORCE && forced) {
                    md_close(&md, &md_open);
                    wrap_put(&wrp, "\033[23m", 5);
                    forced = 0;
                }
                if (think && !dimmed) {
                    md_close(&md, &md_open);
                    wrap_put(&wrp, "\033[2m", 4);
                    dimmed = 1;
                } else if (!think && dimmed) {
                    md_close(&md, &md_open);
                    wrap_put(&wrp, "\033[0m\n\n", 6);
                    dimmed = 0;
                    skip_ws = 1;         /* that blank line is ours, not the model's */
                }
                if (kind == PN_TOK_FORCE && !forced) {
                    md_close(&md, &md_open);
                    wrap_put(&wrp, "\033[3m", 4);
                    forced = 1;
                }
                if (kind == PN_TOK_MARK) continue;
            }
            int len = pn_tok_decode_piece(r->m->tok, tok[i], piece, sizeof piece);
            const char *pp = piece;
            while (skip_ws && len > 0 && isspace((unsigned char)*pp)) { pp++; len--; }
            if (len <= 0) continue;
            skip_ws = 0;
            sk.dimmed = dimmed;
            nf = pn_utf8_fix(&u8, pp, (size_t)len, fixed);
            if (r->tables && kind == PN_TOK_ANSWER) pn_otsl_feed(&tb, fixed, nf);
            else sink_write(&sk, fixed, nf);
        }
        if (!got) {
            /* the stop token has its own distribution, and --show-top exists
             * to be told which token was about to come next */
            if (r->show_top > 0 && g->finish == PN_FINISH_STOP)
                show_alternatives(r, pn_gen_logits(g, 0));
            break;
        }
        if (g_interrupt) break;
    }
    /* Ctrl-C leaves the drafter holding a token or two it has already printed;
     * feeding them is what keeps the cache and the transcript agreeing, which
     * is what the next turn's tail prefill rests on. */
    pn_gen_finish(g);
    if (r->hist) {
        int n;
        const int32_t *ids = pn_gen_ids(g, &n);
        if (n > r->hist_cap) n = r->hist_cap;
        if (ids) memcpy(r->hist, ids, (size_t)n * sizeof *ids);
        r->hist_n = n;
    }
    nf = pn_utf8_flush(&u8, fixed);
    if (r->tables) pn_otsl_feed(&tb, fixed, nf);
    else sink_write(&sk, fixed, nf);
    pn_otsl_finish(&tb);                  /* a table line the stop cut short */
    pn_otsl_free(&tb);
    md_close(&md, &md_open);              /* the stop, a limit, or Ctrl-C */
    if (r->print) wrap_done(&wrp);
    if (dimmed) fputs("\033[0m", stdout);      /* the block never closed */

    /* Why the answer ended, when it was not the model's own decision. A cap
     * the user did not set says whose it is and how to set another. */
    if (g->finish == PN_FINISH_CTX) fprintf(stderr, "\n[context full]\n");
    else if (g->finish == PN_FINISH_LENGTH && r->capped)
        fprintf(stderr, "\n[length: %d tokens, the %s task's cap; -n sets another]\n",
                r->n_predict, r->capped->id);
    else if (g->finish == PN_FINISH_LENGTH) fprintf(stderr, "\n[length]\n");

    char dr[160] = "";
    int cut, len = 0;
    long nth = pn_gen_reasoning(g, &cut);
    if (nth) len = snprintf(dr, sizeof dr, " | think %ld%s", nth, cut ? " (cut)" : "");
    if (g->n_drafted)
        len += snprintf(dr + len, sizeof dr - (size_t)len, " | draft %ld/%ld",
                        g->n_accepted, g->n_drafted);
    /* how many of this answer's heads the shortlist answered; the rest went
     * back to the full head (core/head.c) */
    long two, back;
    pn_head_stats(r->c, &two, &back);
    if (two + back > two0 + back0)
        snprintf(dr + len, sizeof dr - (size_t)len, " | shortlist %ld/%ld",
                 two - two0, two - two0 + back - back0);
    if (r->stats)
        fprintf(stderr,
                "\n[prefill %d tok in %.0f ms = %.1f tok/s | decode %d tok in %.0f ms = %.1f tok/s%s]\n",
                n_prompt, g->ms_prefill,
                n_prompt * 1000.0 / (g->ms_prefill > 0 ? g->ms_prefill : 1),
                g->n_tokens, g->ms_decode,
                g->n_tokens * 1000.0 / (g->ms_decode > 0 ? g->ms_decode : 1), dr);
    int n = g->n_tokens;
    pn_gen_free(g);
    return n;
}

/* ------------------------------------------------------------ commands -- */

/* Markdown is rendered for a person reading a terminal, and only then: a
 * pipe, --raw (no template, so no reason to expect Markdown) and --json (a
 * value for a program) get the model's text, markup and all, as `serve`
 * does. No flag turns it off, because piping through cat already does that.
 * NO_COLOR (no-color.org) and TERM=dumb still get the markup taken out,
 * just without escapes. */
static int no_color(void) {
    const char *nc = getenv("NO_COLOR"), *term = getenv("TERM");
    return (nc && *nc) || (term && !strcmp(term, "dumb"));
}

/* Escapes go to a terminal that has not asked for none: the dimmed
 * reasoning, the /new hints and the rendered Markdown all ask this. */
static int color(int fd) { return pn_term_ansi(fd) && !no_color(); }

/* `t` is the OCR task whose answer this is, or NULL for a chat answer,
 * which is Markdown. A task's answer can take another form (core/ocr.h):
 * plain text, an HTML table, LaTeX, JSON, LightOnOCR-3's blocks or
 * OvisOCR3's layout, which read as Markdown would lose the backslash of \{
 * and \" and find emphasis in its stars. Those print as written, through
 * the renderer's decoding alone, so no control of the model's reaches the
 * terminal either. */
static unsigned md_flags(const opts *o, const pn_ocr_task *t) {
    if (o->raw || o->json || !pn_is_tty(1)) return 0;
    unsigned f = PN_MD_URLS | (color(1) ? (unsigned)PN_MD_ANSI : 0u);
    return t && t->out != PN_OCR_MARKDOWN ? f | PN_MD_VERBATIM : f;
}

/* An OCR file's tasks, one a line: `pinfer info` and an unknown --task */
static void print_tasks(FILE *f, const pn_ocr *o) {
    for (int i = 0; i < o->n; i++) {
        const pn_ocr_task *t = &o->t[i];
        fprintf(f, "  %-10s %-16s %s -> %s%s\n", t->id, t->label, pn_ocr_input_name(t->input),
                pn_ocr_out_name(t->out),
                t->slot == PN_OCR_FIELDS ? "; the prompt names its fields: \"date, total\""
                : t->slot == PN_OCR_QUESTION ? "; the prompt is its question"
                : !*t->prompt ? "; the picture alone, no text" : "");
    }
}

/* A picture sent with no text is a request this file knows: its own question
 * for one (image.prompt, the Document prompt of Xiaomi-OCR-0 and OvisOCR3),
 * or no words at all, where one of its tasks is the picture alone
 * (LightOnOCR-3's transcription). Either way a page and no prompt is one
 * answer, not a chat. */
static int knows_bare(const pn_model *m) {
    return pn_model_meta(m, "image.prompt") || pn_ocr_alone(m->ocr);
}

/* --task ID: an OCR file's prompt for one job (core/ocr.h), with `text`, the
 * prompt argument, in its slot, and in `task` the job itself. It is one
 * picture's one answer, so it needs --image and takes no conversation. An
 * ID the file lacks lists the ones it has, which is how a user finds them; a
 * task a newer pinfer wrote is one it lacks, and the line at load said so. */
static char *ocr_task(const pn_model *m, const opts *o, const char *text, int chat,
                      const pn_ocr_task **task) {
    if (!m->ocr && pn_model_meta(m, "ocr.tasks"))     /* each one left out at load */
        pn_die("%s has no OCR task this pinfer knows: each needs a newer one (above)", m->hdr.name);
    if (!m->ocr) pn_die("%s has no OCR tasks for --task (ocr.tasks)", m->hdr.name);
    const pn_ocr_task *t = pn_ocr_find(m->ocr, o->task);
    if (!t) {
        fprintf(stderr, "pinfer: %s has no task %s. Its tasks:\n", m->hdr.name, o->task);
        print_tasks(stderr, m->ocr);
        exit(1);
    }
    *task = t;
    if (chat || o->msgs) pn_die("--task is one answer about one picture, not a conversation");
    if (!o->images.n) pn_die("--task %s reads a picture: give it one with --image", t->id);
    char why[200];
    char *p = pn_ocr_prompt(t, text, why, sizeof why);
    if (!p) pn_die("%s", why);
    return p;
}

static int cmd_model(int argc, char **argv, int force_chat) {
    opts o = default_opts();
    const char *prompt = parse_opts(argc, argv, &o);
    if (force_chat) prompt = NULL;
    /* --dump-prompt renders and runs nothing, so it gets the smallest context
     * and no workers. The default 8192 positions are a cache zeroed before
     * the first token, 0.25 s and 570 MB on SmolLM3-3B, and starting sixteen
     * workers times every core, 10 ms more; template-check makes one call per
     * case (timed 2026-10-19 on the desktop, 0.30 s a call before, 0.02 after). */
    if (o.dump_prompt) { o.ctx = 1; pn_set_nthreads(1); }

    pn_model m; pn_ctx *c;
    load(&m, &c, &o, NEED_LM);
    signal(SIGINT, on_sigint);

    sampling_defaults(&o, &m);
    pn_sampler *s = pn_sampler_new(&o.samp, m.vocab);
    pn_think_spec th;
    int has_think = !o.raw && pn_chat_think_spec(m.chat_id, o.thinking, o.effort, &th);
    /* One table for the whole session: it is built over the vocabulary, not
     * over the answer, so a chat pays for it once at startup. */
    pn_json_mode *jm = o.json ? pn_json_mode_new(m.tok, m.vocab, m.eos, m.n_eos) : NULL;
    if (jm && o.verbose)
        fprintf(stderr, "pinfer: json mode: %d states over %u tokens, %.1f MB in %.0f ms\n",
                pn_json_mode_rows(jm), m.vocab,
                pn_json_mode_bytes(jm) / 1e6, pn_json_mode_build_ms(jm));
    if (o.raw && o.images.n) pn_die("--image needs the chat template, which --raw leaves out");
    /* the OCR task this answer is, whose out says the form it comes in,
     * whose cap it stops at and, for a page task, how far a small page is
     * enlarged: --task's, or for one picture the file's own (pn_ocr_turn) */
    const pn_ocr_task *job = NULL;
    char *task = o.task ? ocr_task(&m, &o, prompt, force_chat, &job) : NULL;
    if (task) prompt = task;
    /* A page and no question, to a file that knows what a page is asking, is
     * one answer, not a chat. With a prompt of your own or none, one picture
     * is then the file's own task for a page (pn_ocr_turn), as serve reads
     * the same request: your words go as written, from --file or not, and
     * the picture and the answer get the task's enlarging, cap and form.
     * Several pictures are no task. --task names another, and --no-enlarge
     * reads every picture at its own size. */
    int page_alone = !prompt && !force_chat && o.images.n && knows_bare(&m);
    if (page_alone) prompt = "";
    if (page_alone || (!task && prompt && !o.msgs))
        job = pn_ocr_turn(m.ocr, o.images.n, pn_model_meta(&m, "image.prompt"));
    /* A task the engine picked is said, with where the others are, since a
     * user who names none may not know there are any; naming one pays when
     * it fits, the card's prompt reading the 70 olmOCR-bench pages at 512 px
     * at 70.6 and "Convert this page to Markdown." at 33.8 (core/ocr.c, the
     * floor). --dump-prompt says it too: the task is decided before anything
     * runs. */
    if (job && !task)
        fprintf(stderr, "pinfer: the %s task%s; pinfer info lists the file's tasks, "
                        "and --task names one\n",
                job->id, prompt && *prompt ? ", with your prompt in place of its own" : "");
    int max_tok = (int)c->max_ctx + 16;
    runner r = { &m, c, s, o.n_predict, 1, o.stats, o.show_top,
                 has_think ? &th : NULL, o.think_budget,
                 has_think && color(1), md_flags(&o, job), o.draft,
                 o.draft > 0 ? pn_alloc((size_t)max_tok * sizeof(int32_t)) : NULL,
                 0, max_tok, jm,
                 !o.json && pn_otsl_wanted(pn_model_meta(&m, "out.tables"), o.tables), NULL };
    cap_answer(&r, &o, job);
    int32_t *toks = pn_alloc((size_t)max_tok * sizeof(int32_t));

    if (prompt || o.msgs) {
        const char *text = prompt;
        pn_chat *ch = NULL;
        image_list il = o.images;          /* --messages adds its own after these */
        if (o.msgs) {
            ch = load_messages(&o, &m, &il);
            text = pn_chat_render(ch, 1);   /* the chat owns copies of both */
        } else if (!o.raw) {
            ch = pn_chat_new(m.chat_id);
            pn_chat_set_thinking(ch, o.thinking);
            pn_chat_set_effort(ch, o.effort);
            if (o.system) pn_chat_add(ch, "system", o.system);
            char *u = with_images(&m, prompt, o.images.n,
                                  task ? NULL : pn_model_meta(&m, "image.prompt"));
            pn_chat_add(ch, "user", u);
            free(u);
            text = pn_chat_render(ch, 1);
        }
        if (o.dump_prompt) {
            /* the template is the part of a chat model that is easiest to get
             * subtly wrong and hardest to see, so it can be printed; an image
             * is its one placeholder, as the Jinja writes it */
            fwrite(text, 1, strlen(text), stdout);
            fputc('\n', stdout);
        } else {
            int n = pn_tok_encode(m.tok, text, o.raw ? m.bos_id : -1, toks, max_tok);
            if (n > max_tok) pn_die("prompt is %d tokens, context is %u", n, c->max_ctx);
            n = attach_images(&m, c, toks, n, max_tok, &il, o.no_enlarge ? NULL : job);
            generate(&r, toks, n);
            printf("\n");
        }
        o.images = il;                     /* freed below, with the first turn's */
        if (ch) pn_chat_free(ch);
    } else {
        /* the KV cache is kept across turns, so each turn only prefills the
         * new text rather than the whole transcript */
        pn_chat *ch = pn_chat_new(m.chat_id);
        pn_chat_set_thinking(ch, o.thinking);
        pn_chat_set_effort(ch, o.effort);
        char line[65536];
        int first = 1;
        /* What /think will do depends on where it started, and whether this
         * template has a block at all: asking with thinking on says the family
         * has one, asking with it off says the family reasons regardless
         * (LFM2.5-2.6B). Advertising a command that cannot change anything is
         * worse than leaving it out. */
        pn_think_spec probe;
        int can_think = pn_chat_think_spec(m.chat_id, 1, o.effort, &probe);
        int always    = pn_chat_think_spec(m.chat_id, 0, o.effort, &probe);
        int tty = color(2);
        #define CMD(s) (tty ? "\033[36m" s "\033[0m" : s)
        char eof[32];
        snprintf(eof, sizeof eof, tty ? "\033[36m%s\033[0m" : "%s", pn_eof_key);
        char thk[64] = "";
        if (can_think && !always)
            snprintf(thk, sizeof thk, " %s %s reasoning,", CMD("/think"),
                     o.thinking ? "disables" : "enables");
        fprintf(stderr, "\nChat with %s. %s starts a new conversation,%s\n"
                        "%s or %s quits, %s stops generating.%s%s%s%s\n\n",
                m.hdr.name, CMD("/new"), thk, CMD("/quit"), eof,
                CMD("Ctrl-C"), always ? " This model always reasons." : "",
                pn_model_has_vision(&m) ? "\n" : "",
                pn_model_has_vision(&m) ? CMD("/image photo.jpg") : "",
                pn_model_has_vision(&m) ? " shows it a picture with the next turn." : "");
        #undef CMD
        for (;;) {
            fputs("> ", stderr);
            fflush(stderr);
            if (!pn_read_line(line, sizeof line)) break;
            size_t ln = strlen(line);
            while (ln && (line[ln - 1] == '\n' || line[ln - 1] == '\r')) line[--ln] = 0;
            /* an empty line sends the pictures alone, when the file knows
             * what that asks */
            if (!ln && !(o.images.n && knows_bare(&m))) continue;
            /* Slash commands. /new is the name most harnesses settled on;
             * /reset and /clear are accepted because the others use them. A
             * slash the table does not know is an error, not a prompt: a
             * typo should never reach the model as a message. */
            if (line[0] == '/') {
                if (!strcmp(line, "/new") || !strcmp(line, "/reset") || !strcmp(line, "/clear")) {
                    pn_chat_reset(ch); pn_ctx_reset(c); first = 1; r.hist_n = 0;
                    pn_sampler_reset(s);   /* the penalties' context goes with it */
                    fprintf(stderr, "[new conversation]\n");
                    continue;
                }
                if (!strcmp(line, "/think")) {
                    pn_chat_set_thinking(ch, !pn_chat_thinking(ch));
                    fprintf(stderr, "[thinking %s]\n", pn_chat_thinking(ch) ? "on" : "off");
                    continue;
                }
                if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) break;
                /* the next turn's pictures, read when it is sent */
                if (!strncmp(line, "/image ", 7) && line[7]) {
                    if (!pn_model_has_vision(&m)) {
                        fprintf(stderr, "%s takes text only\n", m.hdr.name);
                        continue;
                    }
                    char why[400];
                    uint8_t *px;
                    uint32_t w, h;
                    if (o.images.n == MAX_IMAGES) {
                        fprintf(stderr, "at most %d images in one turn\n", MAX_IMAGES);
                        continue;
                    }
                    if (pn_image_read(line + 7, pn_image_max_pixels(&m), &px, &w, &h,
                                      why, sizeof why)) {
                        fprintf(stderr, "%s\n", why);
                        continue;
                    }
                    image_add(&o.images, line + 7);
                    o.images.rgb[o.images.n - 1] = px;
                    o.images.w[o.images.n - 1] = w;
                    o.images.h[o.images.n - 1] = h;
                    fprintf(stderr, "[%d image%s for the next turn]\n", o.images.n,
                            o.images.n > 1 ? "s" : "");
                    continue;
                }
                fprintf(stderr, "unknown command %s. Commands: /new (/reset, /clear), %s%s/quit (/exit).\n",
                        line, can_think && !always ? "/think, " : "",
                        pn_model_has_vision(&m) ? "/image FILE, " : "");
                continue;
            }

            /* The transcript is rebuilt from the system turn every time: only
             * the rendered tail is fed to the model, so what the buffer holds
             * matters only for where that tail starts. */
            pn_chat_reset(ch);
            if (o.system) pn_chat_add(ch, "system", o.system);
            char *u = with_images(&m, line, o.images.n, pn_model_meta(&m, "image.prompt"));
            pn_chat_add(ch, "user", u);
            free(u);
            const char *rendered = pn_chat_render(ch, 1);
            const char *feed = first ? rendered : pn_chat_render_tail(ch);
            first = 0;

            /* /think toggles mid-conversation, so which block to watch for is
             * asked again each turn rather than once at startup */
            has_think = pn_chat_think_spec(m.chat_id, pn_chat_thinking(ch), o.effort, &th);
            r.think = has_think ? &th : NULL;
            r.dim = has_think && color(1);
            /* a line typed is a turn of a conversation, which is no task, as
             * a conversation is none to serve; one picture alone is the
             * file's own task, as on the command line, its form, its cap and
             * how it enlarges a small page, and several are none */
            const pn_ocr_task *bare = ln ? NULL : pn_ocr_turn(m.ocr, o.images.n,
                                                              pn_model_meta(&m, "image.prompt"));
            r.md = md_flags(&o, bare);
            cap_answer(&r, &o, bare);

            g_interrupt = 0;
            int n = pn_tok_encode(m.tok, feed, -1, toks, max_tok);
            if (n > max_tok) { fprintf(stderr, "input too long\n"); continue; }
            n = attach_images(&m, c, toks, n, max_tok, &o.images, o.no_enlarge ? NULL : bare);
            image_clear(&o.images);
            generate(&r, toks, n);
            printf("\n\n");
            fflush(stdout);
        }
        pn_chat_free(ch);
    }

    image_clear(&o.images);
    free(task);
    free(toks);
    free(r.hist);
    pn_json_mode_free(jm);
    pn_sampler_free(s);
    pn_ctx_free(c);
    pn_model_free(&m);
    return 0;
}

/* The copy-heavy prompt the `lookup` line below measures on. Plain prose
 * rather than the synthetic ids the other two lines use, because a model has
 * to be willing to repeat it: the point of the line is the acceptance rate,
 * and a soup of unrelated subword pieces would not be copied back. About 500
 * tokens on every tokenizer here, and truncated to the prefill length so the
 * two numbers are over the same amount of text. */
static const char bench_text[] =
"A single-board computer has one memory system and four cores, and everything "
"about running a language model on it follows from that. The weights are read "
"once per token generated, so a model that does not fit in the page cache is a "
"model that runs at the speed of the disk, and a model that does fit runs at "
"the speed of main memory. Arithmetic is almost never the limit. A board that "
"streams eight gigabytes a second and a model that holds eight hundred "
"megabytes of weights can generate about ten tokens a second and no more, "
"whatever the kernels do, and the whole of the tuning work is the distance "
"between the number the board actually reaches and that ceiling.\n\n"
"Prompt processing is a different question with a different answer. Every "
"token of a prompt is known in advance, so they can be pushed through the "
"network together, and a weight row that is read once serves all of them. The "
"work per row goes up, the bytes moved stay the same, and the arithmetic units "
"finally have something to do. That is why a board will read a long prompt ten "
"times faster than it writes an answer, and why the two numbers have to be "
"reported separately: one of them describes the memory system and the other "
"describes the processor.\n\n"
"Quantisation is the lever that moves the first number. Storing a weight in "
"eight bits instead of thirty-two divides the bytes read per token by four, "
"and the model answers four times as fast, provided the arithmetic can be done "
"on the small integers directly rather than on floats converted back from "
"them. The error this introduces is small and, more to the point, measurable: "
"run the same text through the original and the quantised copy, compare the "
"log-probabilities position by position, and the difference is either in the "
"noise or it is a bug.\n\n"
"None of this needs a framework. A file format that maps into memory, a thread "
"pool, a cache for the keys and values, a tokenizer, a sampler, and one module "
"per architecture is the whole of it, and it fits in a few thousand lines of C "
"with nothing underneath it but the standard library. The reward for keeping "
"it that small is that every number it prints can be traced to the line that "
"produced it.\n";

/* What one bench run measured, for --json. Counts are tokens and times are
 * milliseconds, as the lines print them; zero means the run did not reach
 * that part (an encoder has no decode, lookup needs --draft). */
typedef struct {
    double weights_mb, head_mb;
    double sketch_mb, need_mb, avail_mb;     /* what the sketch's room was weighed on */
    long   room_rows, lk_gone_at;            /* -1: room beside any; not let go */
    int    n_pp, n_tg, n_lk, lk_prompt;
    double pp_ms, tg_ms, prose_ms, lk_ms;
    long   shortlist, sent_back, accepted, drafted;
    const char *image;                       /* --image, or NULL */
    uint32_t img_w, img_h, img_tokens;
    double enc_ms, enc_first_ms;             /* the steady encode, and the first */
    int    turn_n;                           /* the turn's prefill, or the vector */
    double turn_ms;
    int    settle_chunks, probe_tokens;      /* untimed, before the prefill and the decode */
} bench_rec;

static void json_put_str(const char *s) {
    putchar('"');
    for (; *s; s++) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') printf("\\%c", ch);
        else if (ch < 0x20) printf("\\u%04x", ch);
        else putchar(ch);
    }
    putchar('"');
}

static const char *base_name(const char *path) {
    const char *b = path;
    for (const char *p = path; *p; p++) if (*p == '/' || *p == '\\') b = p + 1;
    return b;
}

static double per_s(int n, double ms) { return ms > 0 ? n * 1000.0 / ms : 0; }

/* What the run decided for itself, which a slower record may owe to a
 * different decision rather than a slower moment: the pool's verdict on its
 * cores at start and as it stands, the prompt's width and its race, and
 * decode's probe with every token it timed. */
static void bench_json_decisions(const pn_model *m, const bench_rec *r) {
    pn_pool_record pr;
    pn_pool_record_get(&pr);
    printf(",\"pool\":{\"start\":{\"fast\":%d,\"pinned\":%s},\"fast\":%d,\"pinned\":%s,"
           "\"ranking\":%s,\"revised\":%d,\"ranked_ms\":%.1f,\"cores\":[",
           pr.start_fast, pr.start_pinned ? "true" : "false", pn_pool_fast(),
           pn_pool_pinned() ? "true" : "false", pr.ranking ? "true" : "false", pr.revised,
           pr.ranked_ms);
    int cpu, slow;
    double sp;
    for (int k = 0; pn_pool_core(k, &cpu, &sp, &slow); k++)
        printf("%s{\"cpu\":%d,\"speed\":%.3f,\"slow\":%s}", k ? "," : "", cpu, sp,
               slow ? "true" : "false");
    const pn_prompt_race *pw = pn_prompt_race_get();
    static const char *how[3] = { "none", "skipped", "raced" };
    printf("]},\"prompt_width\":{\"threads\":%d,\"race\":\"%s\",\"share\":%.3f,\"laps\":[",
           pn_prompt_threads(), how[pw->how], pw->share);
    for (int i = 0; i < pw->laps; i++) printf("%s%.2f", i ? "," : "", pw->lap[i]);
    printf("],\"untimed_chunks\":%d}", r->settle_chunks);
    if (m->bidir) return;
    const pn_dec_probe *p = pn_decode_probe();
    printf(",\"decode_probe\":{\"pairs\":[");
    for (int i = 0; i < p->n; i++) {
        printf("%s{\"readers\":%d,\"width\":%d,\"ms\":[", i ? "," : "",
               p->pair[i].readers, p->pair[i].width);
        for (int t = 0; t < p->tokens[i]; t++) printf("%s%.3f", t ? "," : "", p->ms[i][t]);
        printf("],\"best\":%.3f,\"out\":%s}", p->best[i], p->out[i] ? "true" : "false");
    }
    printf("],\"rounds\":%d,\"pick\":{\"readers\":%d,\"width\":%d},\"probes\":%d,"
           "\"rechecked\":%s,\"steady_ms\":%.3f,\"untimed_tokens\":%d}",
           p->rounds, p->pair[p->pick].readers, p->pair[p->pick].width, p->probes,
           p->rechecked ? "true" : "false", p->steady_ms, r->probe_tokens);
}

/* bench --json: the run as one JSON object on stdout, while the lines go to
 * stderr. A script collects records without parsing prose. The engine
 * reports the file, the build and the speeds; the machine (CPU, RAM, power
 * mode) is for the script that ran it to add. "schema" changes when a field
 * changes meaning. */
static void bench_json(const char *path, const pn_model *m, const pn_ctx *c, const bench_rec *r) {
    printf("{\"schema\":1,\"model\":{\"name\":");
    json_put_str(m->hdr.name);
    printf(",\"file\":");
    json_put_str(base_name(path));
    printf(",\"bytes\":%llu,\"digest\":\"", (unsigned long long)m->map_size);
    for (int i = 0; i < 32; i++) printf("%02x", m->hdr.digest[i]);
    printf("\",\"arch\":");
    json_put_str(m->arch->name);
    printf(",\"type\":");
    json_put_str(pn_type_name(m->main_type));
    printf(",\"source\":");
    json_put_str(src_name(m->hdr.quant_source));
    printf(",\"encoder\":%s,\"vision\":%s,\"layers\":%u,\"weights_mb\":%.1f,"
           "\"kv_kb_per_token\":%.1f},",
           m->bidir ? "true" : "false", pn_model_has_vision(m) ? "true" : "false",
           m->n_layers, r->weights_mb, pn_kv_bytes_per_token(m) / 1024.0);
    printf("\"build\":{\"backend\":");
    json_put_str(pn_backend_name);
    printf(",\"int8_dot\":");
    json_put_str(pn_k_dot(-1));
    printf(",\"cc\":");
    json_put_str(pn_build_cc);
    printf(",\"flags\":");
    json_put_str(pn_build_flags);
    printf("},\"threads\":%d,\"readers\":%d,\"decode_threads\":%d,\"chunk\":%u,",
           pn_pool_size(), m->bidir ? 0 : pn_readers(m->main_type),
           m->bidir ? 0 : pn_decode_width(), c->chunk);
    printf("\"%s\":{\"tokens\":%d,\"ms\":%.1f,\"tok_s\":%.2f}",
           m->bidir ? "encode" : "prefill", r->n_pp, r->pp_ms, per_s(r->n_pp, r->pp_ms));
    bench_json_decisions(m, r);
    if (r->n_tg) {
        printf(",\"decode\":{\"tokens\":%d,\"ms\":%.1f,\"tok_s\":%.2f}",
               r->n_tg, r->tg_ms, per_s(r->n_tg, r->tg_ms));
        printf(",\"decode_prose\":{\"tokens\":%d,\"ms\":%.1f,\"tok_s\":%.2f,"
               "\"head\":\"%s\",\"shortlist\":%ld,\"sent_back\":%ld,"
               "\"sketch_mb\":%.1f,\"need_mb\":%.1f,\"avail_mb\":%.1f,\"room_rows\":%ld}",
               r->n_tg, r->prose_ms, per_s(r->n_tg, r->prose_ms),
               r->head_mb > 0 ? "two-stage" : "exact", r->shortlist, r->sent_back,
               r->sketch_mb, r->need_mb, r->avail_mb, r->room_rows);
    }
    if (r->n_lk)
        printf(",\"lookup\":{\"prompt\":%d,\"tokens\":%d,\"ms\":%.1f,\"tok_s\":%.2f,"
               "\"accepted\":%ld,\"drafted\":%ld,\"head_exact_from\":%ld}",
               r->lk_prompt, r->n_lk, r->lk_ms, per_s(r->n_lk, r->lk_ms), r->accepted, r->drafted,
               r->lk_gone_at);
    if (r->image && r->img_tokens) {
        printf(",\"image\":{\"file\":");
        json_put_str(base_name(r->image));
        printf(",\"width\":%u,\"height\":%u,\"tokens\":%u,\"encode_ms\":%.1f,"
               "\"encode_first_ms\":%.1f,\"%s\":{\"tokens\":%d,\"ms\":%.1f},"
               "\"%s\":%.2f}",
               r->img_w, r->img_h, r->img_tokens, r->enc_ms, r->enc_first_ms,
               m->bidir ? "embed" : "turn", r->turn_n, r->turn_ms,
               m->bidir ? "vector_s" : "first_token_s", (r->enc_ms + r->turn_ms) / 1000.0);
    } else if (r->image) {
        printf(",\"image\":null");
    }
    printf("}\n");
}

/* bench --image F: what a picture costs before the answer's first token.
 * The encoder runs twice, because the warm-up leaves the tower out (it
 * waits for an image) and the first encode reads it in off the disk; the
 * second is the steady cost. Then the prefill of one user turn around the
 * picture's rows, as the CLI and serve build it; on an encoder (EmbeddingGemma
 * 2) the picture's vector instead, the picture alone as `pinfer embed --image`
 * takes it. */
static void bench_image(pn_model *m, pn_ctx *c, const char *path, FILE *tx, bench_rec *r) {
    uint8_t *rgb;
    uint32_t w, h;
    char why[400];
    if (pn_image_read(path, pn_image_max_pixels(m), &rgb, &w, &h, why, sizeof why))
        pn_die("bench: %s", why);
    pn_image img = { w, h, rgb, 0, 0 };
    pn_image_embeds e;
    double ms[2];
    for (int i = 0; i < 2; i++) {
        double t0 = pn_time_ms();
        if (pn_image_embed(m, &img, &e, why, sizeof why)) pn_die("bench: %s", why);
        ms[i] = pn_time_ms() - t0;
        if (i == 0) pn_image_embeds_free(&e);
    }
    free(rgb);

    int cap = (int)c->max_ctx;
    int32_t *toks = pn_alloc((size_t)cap * sizeof(int32_t));
    int n;
    if (m->bidir) {
        char *mark = pn_image_marker(m);
        int32_t bos = pn_has_param(m, "embed.bos") ? pn_param_i32(m, "embed.bos") : -1;
        int32_t eos = pn_has_param(m, "embed.eos") ? pn_param_i32(m, "embed.eos") : -1;
        n = pn_tok_encode(m->tok, mark, bos, toks, cap);
        if (eos >= 0) { if (n < cap) toks[n] = eos; n++; }
        free(mark);
    } else {
        pn_chat *ch = pn_chat_new(m->chat_id);
        char *u = with_images(m, "Describe this picture.", 1, NULL);
        pn_chat_add(ch, "user", u);
        free(u);
        n = pn_tok_encode(m->tok, pn_chat_render(ch, 1), -1, toks, cap);
        pn_chat_free(ch);
    }
    uint32_t at;
    const char *bad = "";
    n = n > cap ? -1 : pn_image_expand(m, toks, n, cap, &e, 1, &at, &bad);
    if (n < 0) pn_die("bench: %s", *bad ? bad : "the picture's turn does not fit the context");
    fprintf(tx, "image      : %u x %u -> %u tokens, encode %7.1f ms (%.1f ms the first, "
            "reading the tower in)\n", w, h, e.n, ms[1], ms[0]);
    r->img_w = w; r->img_h = h; r->img_tokens = e.n;
    r->enc_ms = ms[1]; r->enc_first_ms = ms[0];
    if (m->bidir) {
        float *v = pn_alloc((size_t)m->embed_dim * sizeof(float));
        double t0 = pn_time_ms();
        pn_embed_images(c, toks, (uint32_t)n, &e, &at, 1, v);
        double pp = pn_time_ms() - t0;
        fprintf(tx, "image embed: %d tok in %7.1f ms  = %8.1f tok/s, so %.1f s a picture's vector\n",
                n, pp, n * 1000.0 / pp, (ms[1] + pp) / 1000.0);
        r->turn_n = n; r->turn_ms = pp;
        free(v);
        pn_image_embeds_free(&e);
        free(toks);
        return;
    }
    pn_ctx_reset(c);
    pn_ctx_add_image(c, c->pos + at, &e);
    double t0 = pn_time_ms();
    pn_forward(c, toks, (uint32_t)n, NULL);
    double pp = pn_time_ms() - t0;
    fprintf(tx, "image turn : %d tok in %7.1f ms  = %8.1f tok/s, so %.1f s to the first token\n",
            n, pp, n * 1000.0 / pp, (ms[1] + pp) / 1000.0);
    r->turn_n = n; r->turn_ms = pp;
    pn_image_embeds_free(&e);
    free(toks);
}

static int cmd_bench(int argc, char **argv) {
    opts o = default_opts();
    parse_opts(argc, argv, &o);
    /* one command line serves a whole shelf: a text-only file says so and
     * benches its text, where a chat refuses the picture */
    image_list il = o.images;
    o.images.n = 0;
    pn_model m; pn_ctx *c;
    load(&m, &c, &o, NEED_ANY);
    FILE *tx = o.json ? stderr : stdout;
    bench_rec r = { .image = il.n ? il.src[0] : NULL };

    /* PN_BENCH_PP / PN_BENCH_TG shrink either half when only one of them is
     * interesting; the defaults are the numbers the README quotes. */
    const char *e_pp = getenv("PN_BENCH_PP"), *e_tg = getenv("PN_BENCH_TG");
    int n_pp = e_pp ? atoi(e_pp) : 512, n_tg = e_tg ? atoi(e_tg) : 64;
    if ((uint32_t)(n_pp + n_tg + 8) > c->max_ctx) n_pp = (int)c->max_ctx - n_tg - 8;
    int32_t *toks = pn_alloc((size_t)(n_pp + 1) * sizeof(int32_t));
    for (int i = 0; i < n_pp; i++) toks[i] = (int32_t)(1000 + (i % 5000)) % (int32_t)m.vocab;

    fprintf(tx, "model      : %s (%s)\n", m.hdr.name, src_name(m.hdr.quant_source));
    fprintf(tx, "arch       : %s        backend: %s, int8 dot %s\n", m.arch->name,
           pn_backend_name, pn_k_dot(-1));
    fprintf(tx, "build      : pinfer %s, %s%s%s\n", PINFER_VERSION, pn_build_cc,
           *pn_build_flags ? ", " : "", pn_build_flags);
    /* A decode step streams every matrix except the token embedding, which
     * costs one row per token; when the lm_head is tied it is that matrix
     * read in full, so it counts. Padding rows past the vocab are never read,
     * and nor is the cold table but for one row a token (pn_bind_cold), nor
     * the vision tower (m.tower), which no token reads. An encoder never runs
     * its head, so a tied one does not count there, and what it reads is per
     * sweep of a chunk of columns, not per token. An expert bank counts at
     * the share of it a token routes to (m.sparse). */
    {
        double bytes = 0;
        for (uint32_t i = 0; i < m.hdr.n_tensors; i++) {
            const pn_tensor_desc *d = &m.descs[i];
            const void *data = (const char *)m.map + m.hdr.data_off + d->offset;
            if (data == m.embedding.data && (data != m.lm_head.data || m.bidir)) continue;
            if (data == m.cold) continue;
            if (m.tower && data >= m.tower
                && (const char *)data < (const char *)m.tower + m.tower_size) continue;
            if (data == m.lm_head.data)
                bytes += (double)m.lm_head.rows * pn_row_bytes(d->type, m.lm_head.cols);
            else {
                double share = 1;
                for (uint32_t k = 0; k < m.n_sparse; k++)
                    if (data == m.sparse[k].data) share = (double)m.sparse[k].read / m.sparse[k].of;
                bytes += share * (double)d->nbytes;
            }
        }
        fprintf(tx, "weights    : %.1f MB read per %s\n", bytes / 1e6, m.bidir ? "chunk swept" : "token");
        r.weights_mb = bytes / 1e6;
    }
    fprintf(tx, "kv / token : %.1f KB over %u layers\n",
           pn_kv_bytes_per_token(&m) / 1024.0, m.n_layers);
    fprintf(tx, "chunk      : %u prompt columns at a time\n", c->chunk);

    /* An encoder (EmbeddingGemma 2) is a prefill and nothing else: it reads
     * its input both ways, so there is no next token to decode, and
     * pn_forward's causal pass is not the work it does. Its one line is
     * pn_embed over the same ids, which sweeps each layer twice once the input
     * is longer than a chunk (core/forward.c, encode). A decoder turned
     * embedder or reranker runs the lines below as they are: its prefill is
     * exactly what an embed or a rerank costs. */
    if (m.bidir) {
        /* A file that pools nothing (mmBERT) is timed on what it is run for:
         * its token heads' logits when it has them (pn_token_logits), every
         * position's state when not. */
        int pooled = pn_has_param(&m, "embed.pool");
        size_t width = pooled ? m.embed_dim : m.tc.n ? m.tc.width : m.hidden;
        float *v = pn_alloc(pn_size_mul(pooled ? 1 : (size_t)n_pp, width * sizeof(float), "bench"));
        double t0 = pn_time_ms();
        if (pooled)      pn_embed(c, toks, (uint32_t)n_pp, v);
        else if (m.tc.n) pn_token_logits(c, toks, (uint32_t)n_pp, v);
        else             pn_encode_states(c, toks, (uint32_t)n_pp, v);
        double pp = pn_time_ms() - t0;
        fprintf(tx, "encode     : %d tok in %7.1f ms  = %8.1f tok/s%s\n", n_pp, pp, n_pp * 1000.0 / pp,
                pooled ? "" : m.tc.n ? ", through the token heads" : ", every position's state");
        r.n_pp = n_pp; r.pp_ms = pp;
        fprintf(tx, "decode     : none, an encoder writes no tokens\n");
        if (il.n && !pn_model_has_vision(&m))
            fprintf(tx, "image      : none, this file has no vision tower\n");
        else if (il.n)
            bench_image(&m, c, il.src[0], tx, &r);
        if (o.json) bench_json(o.model, &m, c, &r);
        free(v); free(toks);
        pn_ctx_free(c);
        pn_model_free(&m);
        return 0;
    }

    /* The chunks the pool settles its verdict on (core/pool.c, "the running
     * verdict") and the prompt's width is raced on (core/forward.c,
     * prompt_begin) run first and untimed, as decode's probe tokens do
     * below: they are a one-off of the process, which a long prompt or a
     * chat's later turns do not pay again, and inside a 512-token prefill
     * of four chunks they would be most of it. Both, because a verdict that
     * changes sets the race off again: on a Core 3 304 whose start called
     * its cores equal, there was no race to run here, the verdict changed
     * inside the timed prefill, and the race it set off put its lap on the
     * P-core alone into the timing, 236-246 tok/s against 341-349
     * (core/SCHED.md, 2026-10-19). On the same ids run on, sixteen chunks
     * at most; a verdict that changes starts the ids over, so that the race
     * it sets off runs on the positions a right start's would, and twice
     * sixteen in all (PN_RANK_SHUFFLE changes it after every matmul). */
    int raced = 0, at = 0, most = 16;
    while (most > 0 && most * c->chunk + n_tg + 8 > c->max_ctx) most--;
    if (most && (pn_prompt_probing() || !pn_pool_settled())) {
        int32_t *rt = pn_alloc((size_t)most * c->chunk * sizeof(int32_t));
        for (uint32_t i = 0; i < most * c->chunk; i++) rt[i] = (int32_t)(1000 + (i % 5000)) % (int32_t)m.vocab;
        int v = pn_pool_verdict();
        while ((pn_prompt_probing() || !pn_pool_settled()) && at < most && raced < 2 * most) {
            if (pn_pool_verdict() != v) { pn_ctx_reset(c); at = 0; v = pn_pool_verdict(); }
            pn_forward(c, rt + (size_t)at * c->chunk, c->chunk, NULL);
            at++; raced++;
        }
        free(rt);
        pn_ctx_reset(c);
    }

    double t0 = pn_time_ms();
    pn_forward(c, toks, (uint32_t)n_pp, NULL);
    double pp = pn_time_ms() - t0;

    /* The tokens decode's probe races its pairs on (core/forward.c,
     * dec_begin) run first and untimed: they are a one-off of the process,
     * and inside the 64 they cost an RK3399 2.5-4% of its decode line, which
     * a longer answer does not pay (core/SCHED.md, 2026-10-18). So do the
     * decided pair's first PN_DEC_CHECK tokens where they are a check, and a
     * second probe if the check calls for one (core/SCHED.md, 2026-10-22).
     * They are the stream's first tokens, so the timed ones sit that many
     * positions further on: 2 to 12 for the probe, and where the pick keeps
     * fewer readers than the backend's count, 4 more and at most 16 more
     * again. */
    int32_t t = 42;
    int probe = 0;
    while (pn_decode_probing() && probe < 32) { pn_forward(c, &t, 1, NULL); probe++; }
    r.settle_chunks = raced; r.probe_tokens = probe;
    t0 = pn_time_ms();
    for (int i = 0; i < n_tg; i++) pn_forward(c, &t, 1, NULL);
    double tg = pn_time_ms() - t0;

    fprintf(tx, "prefill    : %d tok in %7.1f ms  = %8.1f tok/s\n", n_pp, pp, n_pp * 1000.0 / pp);
    fprintf(tx, "decode     : %d tok in %7.1f ms  = %8.1f tok/s\n", n_tg, tg, n_tg * 1000.0 / tg);
    fprintf(tx, "readers    : %d of %d threads for decode (%s file), %d on its other jobs; "
            "picked on %d untimed token%s\n",
            pn_readers(m.main_type), pn_pool_size(), pn_type_name(m.main_type),
            pn_decode_width(), probe, probe == 1 ? "" : "s");
    {   /* what the probe timed, so a slow line shows whether it was a different pick */
        const pn_dec_probe *p = pn_decode_probe();
        fprintf(tx, "probe      :");
        if (p->n < 2) fprintf(tx, " one pair, nothing to race");
        for (int i = 0; i < p->n && p->n > 1; i++) {
            fprintf(tx, "%s %d/%d", i ? "," : "", p->pair[i].readers, p->pair[i].width);
            for (int k = 0; k < p->tokens[i]; k++) fprintf(tx, " %.2f", p->ms[i][k]);
            fprintf(tx, " ms%s", p->out[i] ? " (out)" : "");
        }
        if (p->n > 1) fprintf(tx, "; %d rounds", p->rounds);
        fprintf(tx, "; steady %.2f ms%s\n", p->steady_ms,
                p->rechecked ? "; probed again, the first pick trailed" : "");
    }
    {
        const pn_prompt_race *pw = pn_prompt_race_get();
        fprintf(tx, "prompt     : chunks on %d of %d threads; settled on %d untimed chunk%s",
                pn_prompt_threads(), pn_pool_size(), raced, raced == 1 ? "" : "s");
        if (pw->how == 1) fprintf(tx, "; no race, the fast cores hold %.2f", pw->share);
        if (pw->how == 2) {
            fprintf(tx, "; raced, laps");
            for (int i = 0; i < pw->laps; i++) fprintf(tx, " %.1f", pw->lap[i]);
            fprintf(tx, " ms");
        }
        pn_pool_record pr;
        pn_pool_record_get(&pr);
        fprintf(tx, "\ncores      : at start %d fast of %d%s; now %d fast%s, revised %d time%s\n",
                pr.start_fast, pn_pool_size(), pr.start_pinned ? ", pinned" : "",
                pn_pool_fast(), pn_pool_pinned() ? ", pinned" : "", pr.revised,
                pr.revised == 1 ? "" : "s");
    }
    r.n_pp = n_pp; r.pp_ms = pp; r.n_tg = n_tg; r.tg_ms = tg;

    /* The two lines above are the stream every bench number in README and
     * CLIMB.md was taken on: arbitrary ids, then token 42 sixty-four times,
     * every logit exact. They stay that way so that history stays
     * comparable. This line is decode the way a chat decodes: the prose
     * above, repeated to the same length, and its greedy continuation, with
     * the head answering in two stages (core/head.c). It needs a stream a
     * model predicts, because how often the head's guard sends a token back
     * to the full head is a property of the distribution: on the id stream
     * LFM2.5-350M sent back 64 of 64. The sketch is built here, outside every
     * timing. */
    double sk_ms = 0;
    size_t sk_bytes = pn_head_prepare(c, &sk_ms);
    pn_head_room hr;
    pn_head_room_of(c, &hr);
    r.sketch_mb = hr.sketch / 1e6; r.need_mb = hr.need / 1e6; r.avail_mb = hr.avail / 1e6;
    r.room_rows = hr.until == UINT32_MAX ? -1 : (long)hr.until;
    if (sk_bytes) {
        /* what the head costs a token: the whole sketch and a sixteenth of
         * its rows, where the weights line above counts all of them */
        double head = (double)m.lm_head.rows * pn_row_bytes(m.lm_head.type, m.lm_head.cols);
        fprintf(tx, "head       : two-stage, %.1f of its %.1f MB a token "
               "(a %.1f MB sketch, built in %.0f ms)\n",
               (sk_bytes + head / 16) / 1e6, head / 1e6, sk_bytes / 1e6, sk_ms);
        r.head_mb = (sk_bytes + head / 16) / 1e6;
    } else if (hr.sketch) {
        fprintf(tx, "head       : exact, no room for its %.1f MB sketch\n", hr.sketch / 1e6);
    } else {
        fprintf(tx, "head       : exact\n");
    }
    /* what the room was weighed on (core/head.c), where the system said: the
     * cache as far as the two lines above wrote it */
    if (hr.sketch && hr.avail) {
        char upto[64];
        if (hr.until >= c->max_ctx) snprintf(upto, sizeof upto, "any of the cache's %u rows", c->max_ctx);
        else snprintf(upto, sizeof upto, "%u of the cache's %u rows", hr.until, c->max_ctx);
        fprintf(tx, "room       : %s beside %s; %.0f MB counted at the %u written so far, "
                    "of %.0f available\n", sk_bytes ? "the sketch fits" : "the sketch would fit",
                upto, hr.need / 1e6, hr.mark, hr.avail / 1e6);
    }
    for (int n = 0; n < n_pp; ) {
        int got = pn_tok_encode(m.tok, bench_text, n ? -1 : m.bos_id, toks + n, n_pp - n);
        if (got <= 0) pn_die("bench: the prompt did not tokenize");
        n += got < n_pp - n ? got : n_pp - n;
    }
    pn_ctx_reset(c);
    const float *lg = pn_forward(c, toks, (uint32_t)n_pp, NULL);
    long two0, back0;
    pn_head_stats(c, &two0, &back0);
    c->shortlist = 1;                /* greedy: no temperature to pass */
    c->shortlist_temp = 0;
    for (int i = 0; pn_decode_probing() && i < 16; i++) {   /* as above, if the pool revised */
        int32_t g = 0;
        for (uint32_t v = 1; v < m.vocab; v++) if (lg[v] > lg[g]) g = (int32_t)v;
        lg = pn_forward(c, &g, 1, NULL);
    }
    pn_head_stats(c, &two0, &back0);
    t0 = pn_time_ms();
    for (int i = 0; i < n_tg; i++) {
        int32_t g = 0;
        for (uint32_t v = 1; v < m.vocab; v++) if (lg[v] > lg[g]) g = (int32_t)v;
        lg = pn_forward(c, &g, 1, NULL);
    }
    double tp = pn_time_ms() - t0;
    c->shortlist = 0;
    long two, back;
    pn_head_stats(c, &two, &back);
    fprintf(tx, "decode (prose): %d tok in %7.1f ms  = %8.1f tok/s, %ld through the shortlist, "
           "%ld sent back\n", n_tg, tp, n_tg * 1000.0 / tp, two - two0, back - back0);
    r.prose_ms = tp; r.shortlist = two - two0; r.sent_back = back - back0;

    /* What prompt lookup is worth at its best on this board: the text above,
     * with the model asked to repeat it, where the drafter is right almost
     * every time. Greedy, so the line is the same twice, and the decode line
     * above is the same measurement with drafting out of the way. */
    if (o.draft > 0) {
        int n_lk = 128, cap = n_pp + 128;
        int32_t *lt = pn_alloc((size_t)cap * sizeof(int32_t));
        int ln = pn_tok_encode(m.tok, bench_text, m.bos_id, lt, cap);
        if (ln > n_pp) ln = n_pp;
        int body = ln, bos = m.bos_id >= 0;
        int tail = pn_tok_encode(m.tok, "\n\nRepeat the text above exactly:\n",
                                 -1, lt + ln, cap - ln);
        ln += tail < cap - ln ? tail : cap - ln;
        /* and the first lines of it again, so the model is already copying.
         * What this line measures is the ceiling of the technique on this
         * board, not whether a 350M model takes an instruction: without the
         * lead-in some of them answer "Sure!" and stop, and twenty tokens is
         * not a measurement. */
        int lead = 48;
        if (lead > body - bos) lead = body - bos;
        if (lead > cap - ln) lead = cap - ln;
        memcpy(lt + ln, lt + bos, (size_t)lead * sizeof(int32_t));
        ln += lead;

        pn_sampler_cfg sc = { .temperature = 0.0f, .top_p = 1.0f, .repeat_penalty = 1.0f };
        pn_sampler *ls = pn_sampler_new(&sc, m.vocab);
        pn_ctx_reset(c);
        pn_gen *g = pn_gen_new(c, ls, n_lk, 0);
        pn_gen_set_draft(g, o.draft);
        pn_gen_prompt(g, lt, ln);
        int32_t got[PN_CHUNK];
        while (pn_gen_step(g, got, PN_CHUNK) > 0) ;
        pn_gen_finish(g);
        /* the drafter's rows and state, and this line's longer cache, are
         * what can leave the sketch no room here (core/head.c) */
        char gone[48] = "";
        pn_head_room lr;
        pn_head_room_of(c, &lr);
        if (hr.kept && !lr.kept) snprintf(gone, sizeof gone, "; head exact from row %u", lr.gone_at);
        fprintf(tx, "lookup     : %d tokens, %d in %7.1f ms  = %8.1f tok/s, %ld/%ld accepted%s\n",
               ln, g->n_tokens, g->ms_decode,
               g->n_tokens * 1000.0 / (g->ms_decode > 0 ? g->ms_decode : 1),
               g->n_accepted, g->n_drafted, gone);
        r.lk_gone_at = hr.kept && !lr.kept ? (long)lr.gone_at : -1;
        r.lk_prompt = ln; r.n_lk = g->n_tokens; r.lk_ms = g->ms_decode;
        r.accepted = g->n_accepted; r.drafted = g->n_drafted;
        pn_gen_free(g);
        pn_sampler_free(ls);
        free(lt);
    }
    if (il.n && !pn_model_has_vision(&m))
        fprintf(tx, "image      : none, this file has no vision tower\n");
    else if (il.n)
        bench_image(&m, c, il.src[0], tx, &r);
    if (o.json) bench_json(o.model, &m, c, &r);
    free(toks);
    pn_ctx_free(c);
    pn_model_free(&m);
    return 0;
}

/* ---------------------------------------------------------- perplexity -- */

static int cmd_ppl(int argc, char **argv) {
    opts o = default_opts();
    o.ctx = 2048; o.warm = 1;
    const char *textfile = parse_opts(argc, argv, &o);
    const char *nll_out = o.nll;
    if (!textfile) {
        fprintf(stderr,
            "usage: pinfer ppl <model.pnf> <text.txt> [-c ctx] [--dump-nll f]\n"
            "\n"
            "Perplexity over a UTF-8 text file. This is the number that says\n"
            "whether a quantization recipe cost you anything: run it against\n"
            "two .pnf files built from the same checkpoint and compare.\n"
            "128 KB of prose is enough to separate q4_1 from a repacked Q4_K_M.\n");
        return 1;
    }

    pn_model m; pn_ctx *c;
    load(&m, &c, &o, NEED_HEAD);

    size_t len;
    char *text = read_file(textfile, &len);
    int32_t *toks = pn_alloc((size_t)(c->max_ctx + 8) * sizeof(int32_t));
    int n = pn_tok_encode(m.tok, text, m.bos_id, toks, (int)c->max_ctx + 8);
    if (n > (int)c->max_ctx + 1) n = (int)c->max_ctx + 1;
    free(text);

    float *lp = pn_alloc((size_t)n * sizeof(float));
    fprintf(stderr, "pinfer: %d tokens, ctx %u\n", n, c->max_ctx);
    /* PN_HEAD=sketch: score the text through the two-stage head, for a paired
     * nll against the exact one. Never the default: perplexity is the number
     * that says what a recipe cost, and it reads the tail the sketch only
     * estimates. */
    c->shortlist = pn_head_forced();
    c->shortlist_temp = 1.0f;        /* a log-probability reads the whole distribution */
    c->shortlist_repeat = 1.0f; c->shortlist_presence = 0;
    double t0 = pn_time_ms();
    pn_forward_logprobs(c, toks, toks + 1, (uint32_t)(n - 1), lp);
    double ms = pn_time_ms() - t0;

    double sum = 0;
    for (int i = 0; i < n - 1; i++) {
        if (!isfinite(lp[i])) pn_die("non-finite logprob at %d", i);
        sum += lp[i];
    }
    double mean = sum / (double)(n - 1);
    printf("%s\n", m.hdr.name);
    printf("source     : %s\n", src_name(m.hdr.quant_source));
    printf("tokens     : %d\n", n - 1);
    printf("mean nll   : %.4f nats\n", -mean);
    printf("perplexity : %.4f\n", pn_exp(-mean));
    printf("bits/token : %.4f\n", -mean / pn_log(2.0));
    if (nll_out) {
        /* Per-position negative log-likelihood, so two models can be compared
         * pairwise. Independent perplexities on a few thousand tokens have a
         * standard error of a few percent; the *difference* on the same text
         * does not, because both models find the same tokens easy and hard. */
        FILE *g = fopen(nll_out, "w");
        if (!g) pn_die("cannot write %s", nll_out);
        for (int i = 0; i < n - 1; i++) fprintf(g, "%.6f\n", -lp[i]);
        fclose(g);
    }
    fprintf(stderr, "pinfer: %.1f s (%.1f tok/s)\n", ms / 1000.0, (n - 1) * 1000.0 / ms);
    if (c->shortlist) {
        long two, back;
        pn_head_stats(c, &two, &back);
        fprintf(stderr, "pinfer: two-stage head on %ld positions, %ld sent back\n", two, back);
    }

    free(lp); free(toks);
    pn_ctx_free(c);
    pn_model_free(&m);
    return 0;
}

/* -------------------------------------------------------------- logits -- */

/* A piece as the body of a JSON string, a byte that is part of no
 * well-formed character as \xNN: Python's decode("utf-8",
 * "backslashreplace"), as serve writes a logprob's token (core/serve.c,
 * sb_tok) and the listings show one. Nothing else here gives a token's
 * bytes, and U+FFFD would make every part of a character look alike. */
static void json_str(const char *s) {
    for (size_t i = 0, n = strlen(s); i < n;) {
        unsigned char c = (unsigned char)s[i];
        int k = pn_utf8_char(s + i, n - i);
        if (k < 0) { printf("\\\\x%02x", c); i++; continue; }
        if (c == '"' || c == '\\') { putchar('\\'); putchar(c); }
        else if (c < 0x20) printf("\\u%04x", c);
        else fwrite(s + i, 1, (size_t)k, stdout);
        i += (size_t)k;
    }
}

/* A plain .npy v1: six magic bytes, a version, a two-byte header length and a
 * Python dict, padded so the array itself starts 128-byte aligned. numpy reads
 * it and no library was needed to write it. */
static void write_npy(const char *path, const float *data, uint32_t rows, uint32_t cols) {
    FILE *f = fopen(path, "wb");
    if (!f) pn_die("cannot write %s", path);
    char hdr[118];
    int n = snprintf(hdr, sizeof hdr,
                     "{'descr': '<f4', 'fortran_order': False, 'shape': (%u, %u), }",
                     rows, cols);
    if (n < 0 || n >= (int)sizeof hdr) pn_die("npy header overflow");
    memset(hdr + n, ' ', sizeof hdr - (size_t)n);
    hdr[sizeof hdr - 1] = '\n';
    uint16_t hlen = (uint16_t)sizeof hdr;
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hlen, 2, 1, f);          /* little-endian, as the format requires */
    fwrite(hdr, 1, sizeof hdr, f);
    fwrite(data, sizeof(float), (size_t)rows * cols, f);
    fclose(f);
}

static int parse_ids(const char *list, int32_t *out, int max) {
    int n = 0;
    const char *p = list;
    while (*p && n < max) {
        char *end;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = (int32_t)v;
        p = end;
        while (*p == ',' || *p == ' ') p++;
    }
    return n;
}

static void print_top(pn_model *m, const float *logits, int k) {
    int32_t *idx = pn_alloc((size_t)k * sizeof(int32_t));
    float *lp = pn_alloc((size_t)k * sizeof(float));
    char sh[SHOWN_MAX];
    pn_topk_logprobs(logits, m->vocab, k, idx, lp);
    printf("%8s  %-24s %10s %10s %8s\n", "id", "piece", "logit", "logprob", "p");
    for (int i = 0; i < k && idx[i] >= 0; i++)
        printf("%8d  %-24s %10.4f %10.4f %8.5f\n", idx[i],
               tok_shown(m->tok, idx[i], 0, sh), logits[idx[i]], lp[i], pn_expf(lp[i]));
    free(idx); free(lp);
}

static void print_top_json(pn_model *m, const float *logits, int k, uint32_t pos, int32_t tok, int first) {
    int32_t *idx = pn_alloc((size_t)k * sizeof(int32_t));
    float *lp = pn_alloc((size_t)k * sizeof(float));
    pn_topk_logprobs(logits, m->vocab, k, idx, lp);
    printf("%s{\"pos\":%u,\"tok\":%d,\"top\":[", first ? "" : "\n", pos, tok);
    for (int i = 0; i < k && idx[i] >= 0; i++) {
        printf("%s{\"id\":%d,\"piece\":\"", i ? "," : "", idx[i]);
        json_str(pn_tok_piece(m->tok, idx[i]));
        printf("\",\"logit\":%.6f,\"logp\":%.6f,\"p\":%.6g}",
               logits[idx[i]], lp[i], (double)pn_expf(lp[i]));
    }
    printf("]}");
    free(idx); free(lp);
}

/* --reply: a given answer, teacher-forced after the rendered prompt and its
 * images, one nll per answer token - to FILE with --dump-nll, else stdout,
 * in ppl's format. This is how a build is scored on answers another model
 * wrote: tests/visionsample.py hands it transformers' sampled ids, so no
 * re-tokenization stands between the two. The prompt runs as a chat turn
 * would, without its last token, which opens the scored run: that way the
 * head runs once per answer token and never over the prompt. */
static int score_reply(pn_model *m, pn_ctx *c, int32_t *toks, int n, int cap,
                       const char *list, const char *out_path) {
    int32_t *ans = pn_alloc((size_t)cap * sizeof(int32_t));
    int na = parse_ids(list, ans, cap);
    if (na < 1) pn_die("--reply: no ids in \"%s\"", list);
    for (int i = 0; i < na; i++)
        if (ans[i] < 0 || (uint32_t)ans[i] >= m->vocab) pn_die("--reply: id %d is not in the vocabulary", ans[i]);
    if ((uint32_t)(n + na) > c->max_ctx)
        pn_die("--reply: %d prompt and %d answer tokens do not fit -c %u", n, na, c->max_ctx);
    if (n > 1) pn_forward(c, toks, (uint32_t)(n - 1), NULL);
    int32_t *in = pn_alloc((size_t)na * sizeof(int32_t));
    in[0] = toks[n - 1];
    memcpy(in + 1, ans, (size_t)(na - 1) * sizeof(int32_t));
    float *lp = pn_alloc((size_t)na * sizeof(float));
    pn_forward_logprobs(c, in, ans, (uint32_t)na, lp);
    FILE *g = out_path ? fopen(out_path, "w") : stdout;
    if (!g) pn_die("cannot write %s", out_path);
    double sum = 0;
    for (int i = 0; i < na; i++) {
        if (!isfinite(lp[i])) pn_die("non-finite logprob at answer token %d", i);
        fprintf(g, "%.6f\n", -lp[i]);
        sum -= lp[i];
    }
    if (out_path) fclose(g);
    fprintf(stderr, "pinfer: %d prompt tokens, %d answer tokens, mean nll %.4f\n",
            n, na, sum / na);
    free(lp); free(in); free(ans);
    return 0;
}

/* An encoder's token heads (docs/token-classification.md): one JSON object,
 * {"ids", "pieces", "heads": [{"name", "labels", "logits": [[...] per
 * position]}]}, or with --dump the logits alone as .npy, [n][width], the
 * heads side by side in file order. A text is wrapped as its tokenizer wraps
 * it (embed.bos / embed.eos); --ids go in as given. A head's name and label
 * names are the file's metadata, tc.h<i>.name and tc.h<i>.labels (one per
 * line), and a head without them is "head<i>" with no labels. */
static int token_heads(pn_model *m, pn_ctx *c, const opts *o, const char *text) {
    int cap = (int)c->max_ctx + 1, n;
    int32_t *toks = pn_alloc((size_t)cap * sizeof(int32_t));
    if (o->ids) n = parse_ids(o->ids, toks, cap);
    else {
        int32_t bos = pn_has_param(m, "embed.bos") ? pn_param_i32(m, "embed.bos") : -1;
        int32_t eos = pn_has_param(m, "embed.eos") ? pn_param_i32(m, "embed.eos") : -1;
        n = pn_tok_encode(m->tok, text, bos, toks, cap);
        if (eos >= 0) { if (n < cap) toks[n] = eos; n++; }
    }
    if (n < 1 || n > (int)c->max_ctx) pn_die("%d tokens, the context is %u", n, c->max_ctx);
    uint32_t W = m->tc.width;
    float *lg = pn_alloc(pn_size_mul((size_t)n, W * sizeof(float), "token logits"));
    pn_token_logits(c, toks, (uint32_t)n, lg);
    if (o->dump) write_npy(o->dump, lg, (uint32_t)n, W);
    else {
        printf("{\"ids\":[");
        for (int t = 0; t < n; t++) printf("%s%d", t ? "," : "", toks[t]);
        printf("],\"pieces\":[");
        for (int t = 0; t < n; t++) {
            printf("%s\"", t ? "," : "");
            json_str(pn_tok_piece(m->tok, toks[t]));
            printf("\"");
        }
        printf("],\"heads\":[");
        uint32_t off = 0;
        for (uint32_t i = 0; i < m->tc.n; i++) {
            char key[32];
            snprintf(key, sizeof key, "tc.h%u.name", i);
            const char *name = pn_model_meta(m, key);
            printf("%s{\"name\":\"", i ? "," : "");
            if (name) json_str(name);
            else printf("head%u", i);
            printf("\",\"labels\":[");
            snprintf(key, sizeof key, "tc.h%u.labels", i);
            const char *ls = pn_model_meta(m, key);
            for (uint32_t k = 0; ls && *ls; k++) {
                const char *e = strchr(ls, '\n');
                size_t len = e ? (size_t)(e - ls) : strlen(ls);
                char *one = pn_alloc(len + 1);
                memcpy(one, ls, len); one[len] = 0;
                printf("%s\"", k ? "," : "");
                json_str(one);
                printf("\"");
                free(one);
                ls = e ? e + 1 : ls + len;
            }
            printf("],\"logits\":[");
            for (int t = 0; t < n; t++) {
                printf("%s[", t ? "," : "");
                for (uint32_t k = 0; k < m->tc.labels[i]; k++)
                    printf("%s%.7g", k ? "," : "", lg[(size_t)t * W + off + k]);
                printf("]");
            }
            printf("]}");
            off += m->tc.labels[i];
        }
        printf("]}\n");
    }
    free(lg); free(toks);
    pn_ctx_free(c);
    pn_model_free(m);
    return 0;
}

/* Prints the next-token distribution. This exists to be diffed against a
 * numpy reference: a perplexity that looks plausible is not the same thing as
 * a forward pass that is right. */
static int cmd_logits(int argc, char **argv) {
    opts o = default_opts();
    o.ctx = 512; o.warm = 0;
    const char *prompt = parse_opts(argc, argv, &o);
    const char *idlist = o.ids, *dump = o.dump;
    int k = o.top, all = o.all, json = o.json;
    if (!prompt && !idlist && !o.msgs) {
        fprintf(stderr,
            "usage: pinfer logits <model.pnf> \"text\" [--top K] [--all] [--json]\n"
            "       pinfer logits <model.pnf> --ids 1,2,3 [--top K] [--dump f.npy]\n"
            "       pinfer logits <model.pnf> --messages chat.json [--image F]\n"
            "       pinfer logits <model.pnf> \"text\" [--image F] --reply 1,2,3\n"
            "                     [--dump-nll f]\n"
            "       pinfer logits <encoder.pnf> \"text\" | --ids 1,2,3 [--dump f.npy]\n"
            "\n"
            "--ids skips the tokenizer, which is how a numpy reference is fed:\n"
            "the two can then be compared without the tokenizer in the way.\n"
            "--reply scores a given answer after the prompt, teacher-forced: one\n"
            "nll per answer token, ppl's format, so a build can be paired against\n"
            "another on answers neither of them wrote.\n"
            "An encoder with token heads gives every position's head logits as JSON,\n"
            "or with --dump as [positions][labels] .npy (docs/token-classification.md).\n");
        return 1;
    }
    if ((idlist || o.raw) && o.images.n) pn_die("--image needs the chat template");

    pn_model m; pn_ctx *c;
    load(&m, &c, &o, NEED_HEAD);
    if (m.bidir) return token_heads(&m, c, &o, prompt);

    int max_tok = (int)c->max_ctx + 8;
    int32_t *toks = pn_alloc((size_t)max_tok * sizeof(int32_t));
    int n;
    pn_chat *ch = NULL;
    image_list il = o.images;
    if (idlist) {
        n = parse_ids(idlist, toks, max_tok);
    } else if (o.raw) {
        n = pn_tok_encode(m.tok, prompt, m.bos_id, toks, max_tok);
    } else {
        if (o.msgs) {
            ch = load_messages(&o, &m, &il);
        } else {
            ch = pn_chat_new(m.chat_id);
            pn_chat_set_thinking(ch, o.thinking);
            char *u = with_images(&m, prompt, il.n, pn_model_meta(&m, "image.prompt"));
            pn_chat_add(ch, "user", u);
            free(u);
        }
        n = pn_tok_encode(m.tok, pn_chat_render(ch, 1), -1, toks, max_tok);
        n = attach_images(&m, c, toks, n, max_tok, &il, NULL);
    }
    image_clear(&il);
    if (n < 1) pn_die("no tokens to run");
    if (o.reply) {
        int r = score_reply(&m, c, toks, n, max_tok, o.reply, o.nll);
        free(toks);
        if (ch) pn_chat_free(ch);
        pn_ctx_free(c);
        pn_model_free(&m);
        return r;
    }

    float *all_logits = NULL;
    if (all || dump) all_logits = pn_alloc((size_t)n * m.vocab * sizeof(float));
    float *logits = pn_forward(c, toks, (uint32_t)n, all_logits);

    if (k > (int)m.vocab) k = (int)m.vocab;
    if (json) {
        if (all) for (int t = 0; t < n; t++)
            print_top_json(&m, all_logits + (size_t)t * m.vocab, k, (uint32_t)t, toks[t], t == 0);
        else print_top_json(&m, logits, k, (uint32_t)(n - 1), toks[n - 1], 1);
        printf("\n");
    } else if (all) {
        for (int t = 0; t < n; t++) {
            printf("position %d (token %d)\n", t, toks[t]);
            print_top(&m, all_logits + (size_t)t * m.vocab, k);
        }
    } else {
        print_top(&m, logits, k);
    }
    if (dump) write_npy(dump, all_logits, (uint32_t)n, m.vocab);

    free(all_logits); free(toks);
    if (ch) pn_chat_free(ch);
    pn_ctx_free(c);
    pn_model_free(&m);
    return 0;
}

/* ------------------------------------------------------------ tokenize -- */

/* --raw means exactly the bytes given: no template, no bos, and one bare id
 * per line, because that is what a test harness parses. A piece can contain a
 * newline, so the annotated form escapes it rather than printing it. */
static int cmd_tokenize(int argc, char **argv) {
    opts o = default_opts();
    o.warm = 0;
    const char *text = parse_opts(argc, argv, &o);
    if (!text) { fprintf(stderr, "usage: pinfer tokenize <model.pnf> \"text\" [--raw] [--file F]\n"); return 1; }

    pn_model m;
    pn_model_load(&m, o.model);
    int32_t *toks = pn_alloc(65536 * sizeof(int32_t));
    pn_chat *ch = NULL;
    const char *feed = text;
    if (!o.raw) {
        ch = pn_chat_new(m.chat_id);
        pn_chat_set_thinking(ch, o.thinking);
        pn_chat_add(ch, "user", text);
        feed = pn_chat_render(ch, 1);
    }
    int n = pn_tok_encode(m.tok, feed, -1, toks, 65536);
    /* encode counts every token even past the buffer, so print what fits */
    int shown = n < 65536 ? n : 65536;
    char sh[SHOWN_MAX];
    for (int i = 0; i < shown; i++) {
        if (o.raw) { printf("%d\n", toks[i]); continue; }
        printf("%6d  %s\n", toks[i], tok_shown(m.tok, toks[i], 1, sh));
    }
    if (shown < n) fprintf(stderr, "pinfer: %d tokens, the first %d shown\n", n, shown);
    else fprintf(stderr, "pinfer: %d tokens\n", n);
    free(toks);
    if (ch) pn_chat_free(ch);
    pn_model_free(&m);
    return 0;
}

/* --------------------------------------------------------------- embed -- */

/* One JSON array per input, in the order given, which is what a shell
 * pipeline or a notebook can read a line at a time. The eos / normalize /
 * truncate arithmetic below is the same fifteen lines as core/serve.c's
 * /v1/embeddings and is repeated rather than called: reaching across from
 * that file to this one means a declaration in pinfer.h, and this is
 * front-end glue, not engine API.
 *
 * An empty text is embedded here rather than refused the way the endpoint
 * refuses it: what comes back is the pooled token on its own, which is a
 * vector a reference run can be diffed against, and nobody types it by
 * accident on a command line. */
/* --dump: every position's final-normed state of one input, [n][hidden] as
 * .npy - transformers' last_hidden_state, which is what a reference run is
 * diffed against and what a head trained elsewhere reads. --ids takes the
 * ids as given; a text is wrapped in embed.bos / embed.eos as its tokenizer
 * wraps it. */
static int dump_states(pn_model *m, pn_ctx *c, const opts *o) {
    if (!m->bidir) pn_die("--dump: %s is not an encoder", m->hdr.name);
    if (o->n_inputs + (o->ids != NULL) != 1 || o->images.n)
        pn_die("--dump takes one text or one --ids list, and no --image");
    int cap = (int)c->max_ctx + 1, n;
    int32_t *toks = pn_alloc((size_t)cap * sizeof(int32_t));
    if (o->ids) n = parse_ids(o->ids, toks, cap);
    else {
        int32_t bos = pn_has_param(m, "embed.bos") ? pn_param_i32(m, "embed.bos") : -1;
        int32_t eos = pn_has_param(m, "embed.eos") ? pn_param_i32(m, "embed.eos") : -1;
        n = pn_tok_encode(m->tok, o->inputs[0], bos, toks, cap);
        if (eos >= 0) { if (n < cap) toks[n] = eos; n++; }
    }
    if (n < 1 || n > (int)c->max_ctx) pn_die("--dump: %d tokens, the context is %u", n, c->max_ctx);
    float *h = pn_alloc(pn_size_mul((size_t)n, m->hidden * sizeof(float), "states"));
    pn_encode_states(c, toks, (uint32_t)n, h);
    write_npy(o->dump, h, (uint32_t)n, m->hidden);
    free(h); free(toks);
    pn_ctx_free(c);
    pn_model_free(m);
    return 0;
}

static int cmd_embed(int argc, char **argv) {
    opts o = default_opts();
    o.warm = 0;
    o.multi = 1;
    parse_opts(argc, argv, &o);
    if (!o.n_inputs && !o.images.n && !o.ids) {
        fprintf(stderr,
            "usage: pinfer embed <model.pnf> \"text\" [\"text\" ...] [--image F ...] [--dims D]\n"
            "       pinfer embed <model.pnf> --file F [--dims D]\n"
            "       pinfer embed <model.pnf> \"text\" | --ids 1,2,3 --dump states.npy\n"
            "\n--file reads one input per line, so a text that looks like an option is\n"
            "still an input. Each vector is one JSON array on stdout. The texts go in\n"
            "as given: a model trained with a query or document prompt keeps it in\n"
            "its metadata (`pinfer info`, embed.query_prompt / embed.document_prompt)\n"
            "for the caller to prepend.\n"
            "\nA file with a vision tower (EmbeddingGemma 2) embeds pictures too. An\n"
            "--image is one more input, after the texts, unless a text holds the\n"
            "model's image placeholder (<|image|>): then the images fill the\n"
            "placeholders in order and that text and its pictures are one vector,\n"
            "as the model card interleaves them. A picture takes no prompt.\n"
            "\n--dump writes an encoder's every position after its final norm, [n][hidden]\n"
            "as .npy: one text, wrapped as its tokenizer wraps it, or the --ids as given.\n");
        return 1;
    }

    pn_model m; pn_ctx *c;
    /* embed.pool says the file was trained to put meaning in the pooled
     * position; without it the vector of a chat model would mean nothing. */
    load(&m, &c, &o, NEED_EMBED);
    if (o.dump) return dump_states(&m, c, &o);
    uint32_t pool = pn_param_u32_or(&m, "embed.pool", 0);
    if (!pool && m.bidir)
        pn_die("%s pools nothing; --dump F writes every position's state", m.hdr.name);
    if (pool != 1 && !(pool == 3 && m.bidir))
        pn_die("embed.pool %u is not a pooling this build runs: last token, or the "
               "mean on an encoder", pool);
    if (o.dims < 0 || o.dims > (int)m.embed_dim)
        pn_die("--dims %d is outside 1..%u", o.dims, m.embed_dim);

    int32_t bos = pn_has_param(&m, "embed.bos") ? pn_param_i32(&m, "embed.bos") : -1;
    int32_t eos = pn_has_param(&m, "embed.eos") ? pn_param_i32(&m, "embed.eos") : -1;
    int norm = pn_param_u32_or(&m, "embed.normalize", 0) != 0;
    int nd = o.dims ? o.dims : (int)m.embed_dim;
    int cap = (int)c->max_ctx + 1;
    int32_t *toks = pn_alloc((size_t)cap * sizeof(int32_t));
    float *v = pn_alloc((size_t)m.embed_dim * sizeof(float));
    double t0 = pn_time_ms();
    int total = 0;

    /* With pictures, a text's placeholders become the marker that pn_image_expand
     * widens, taking the pictures in order; the ones left over are inputs of
     * their own, each a marker alone. */
    char *mark = o.images.n ? pn_image_marker(&m) : NULL;
    char *ph = mark ? strdup(pn_tok_piece(m.tok, m.img_pad)) : NULL;   /* its buffer is reused */
    int used = 0;
    if (ph)
        for (int k = 0; k < o.n_inputs; k++)
            for (const char *p = strstr(o.inputs[k], ph); p; p = strstr(p + strlen(ph), ph)) used++;
    if (used > o.images.n)
        pn_die("the texts hold %d image placeholders for %d --image", used, o.images.n);
    int n_in = o.n_inputs + (o.images.n - used), img = 0;

    for (int k = 0; k < n_in; k++) {
        pn_str text = {0};
        if (k >= o.n_inputs) pn_str_puts(&text, mark);
        else if (!ph) pn_str_puts(&text, o.inputs[k]);
        else for (const char *s = o.inputs[k];;) {
            const char *p = strstr(s, ph);
            pn_str_put(&text, s, p ? (size_t)(p - s) : strlen(s));
            if (!p) break;
            pn_str_puts(&text, mark);
            s = p + strlen(ph);
        }
        /* pn_tok_encode counts past max_out without writing there, so an input
         * that does not fit still reports its real length */
        int n = pn_tok_encode(m.tok, text.p ? text.p : "", bos, toks, cap);
        if (eos >= 0) { if (n < cap) toks[n] = eos; n++; }
        if (n < 1 || n > (int)c->max_ctx)
            pn_die("input %d is %d tokens, the context is %u", k, n, c->max_ctx);
        pn_image_embeds e[MAX_IMAGES];
        uint32_t at[MAX_IMAGES];
        int ni = 0;
        for (int i = 0; ph && i < n; i++) ni += toks[i] == m.img_pad;
        if (ni) {
            for (int i = 0; i < ni; i++) embed_image(&m, &o.images, img + i, NULL, &e[i]);
            const char *bad = "";
            n = pn_image_expand(&m, toks, n, cap, e, ni, at, &bad);
            if (n < 0) pn_die("input %d: %s", k, bad);
            if (n > (int)c->max_ctx)
                pn_die("input %d is %d tokens with its pictures, the context is %u", k, n, c->max_ctx);
            img += ni;
        }
        pn_embed_images(c, toks, (uint32_t)n, e, at, ni, v);
        for (int i = 0; i < ni; i++) pn_image_embeds_free(&e[i]);
        pn_str_free(&text);
        total += n;
        /* Normalizing the first nd components alone is exactly what
         * normalizing the whole vector and then truncating it leaves: the
         * full-length norm is a scalar the second normalization divides out. */
        if (norm) {
            double s = 0;
            for (int i = 0; i < nd; i++) s += (double)v[i] * v[i];
            if (s > 0.0) {
                float inv = (float)(1.0 / sqrt(s));
                for (int i = 0; i < nd; i++) v[i] *= inv;
            }
        }
        for (int i = 0; i < nd; i++) printf("%s%.8g", i ? "," : "[", (double)v[i]);
        printf("]\n");
    }
    fprintf(stderr, "pinfer: %d input%s, %d tokens, %d dims, %.1f ms\n",
            n_in, n_in == 1 ? "" : "s", total, nd, pn_time_ms() - t0);

    free(mark); free(ph);
    image_clear(&o.images);
    free(v); free(toks); free(o.inputs);
    pn_ctx_free(c);
    pn_model_free(&m);
    return 0;
}

/* -------------------------------------------------------------- rerank -- */

/* Best first, and ties in the order the documents were given, so two runs
 * over the same input print the same list; --json sorts the survivors back
 * into input order, which is what a diff against a reference reads. */
typedef struct { int idx; double score; } rr_hit;
static int rr_by_score(const void *a, const void *b) {
    const rr_hit *x = a, *y = b;
    if (x->score != y->score) return x->score < y->score ? 1 : -1;
    return x->idx - y->idx;
}
static int rr_by_index(const void *a, const void *b) {
    return ((const rr_hit *)a)->idx - ((const rr_hit *)b)->idx;
}

/* Qwen3's judge layout: the query and one document go through the model as a
 * single chat turn, and the score is how much more likely `yes` is than `no`
 * as the next token. The file carries the wrapper it was trained with -
 * rerank.prefix is the system turn, rerank.suffix the assistant's opening:
 *
 *   prefix + "<Instruct>: " + instruction +
 *            "\n<Query>: " + query + "\n<Document>: " + document + suffix
 *
 * The whole string is encoded at once. Encoding the parts and joining the ids
 * gives a different sequence, because the merges that span a seam are never
 * made, and the scores then drift from the reference implementation.
 *
 * The prompt and the prefix-reuse loop below are the same twenty lines as
 * core/serve.c's /v1/rerank and are repeated rather than called: reaching
 * across from that file to this one means a declaration in pinfer.h, and this
 * is front-end glue, not engine API. */
static int cmd_rerank(int argc, char **argv) {
    opts o = default_opts();
    o.warm = 0;
    o.multi = 1;
    o.top = 0;                        /* the whole list, unless --top cuts it */
    parse_opts(argc, argv, &o);
    if (!o.query || !o.n_inputs) {
        fprintf(stderr,
            "usage: pinfer rerank <model.pnf> --query \"q\" \"doc\" [\"doc\" ...] [--top N]\n"
            "       pinfer rerank <model.pnf> --query \"q\" --file F [--top N]\n"
            "\n  --instruction I  what relevance means here (default: the file's own)\n"
            "  --top N          print only the N best\n"
            "  --json           one {\"index\", \"relevance_score\"} object per line, in\n"
            "                   the order the documents were given\n"
            "\n--file reads one document per line, so a document that looks like an\n"
            "option is still a document.\n");
        return 1;
    }

    pn_model m; pn_ctx *c;
    /* A model that was never trained to answer the judge prompt has no token
     * that means yes, and a probability off an arbitrary row means nothing:
     * load() refuses a file without rerank.yes. */
    load(&m, &c, &o, NEED_RERANK);
    if (o.top < 0 || o.top > o.n_inputs)
        pn_die("--top %d is outside 1..%d", o.top, o.n_inputs);
    int top = o.top ? o.top : o.n_inputs;

    const char *meta = pn_model_meta(&m, "rerank.instruction");
    const char *instr = o.instruction ? o.instruction : meta ? meta : "";
    const char *prefix = pn_model_meta(&m, "rerank.prefix");
    const char *suffix = pn_model_meta(&m, "rerank.suffix");
    if (!prefix) prefix = "";
    if (!suffix) suffix = "";
    int32_t rows[2] = { (int32_t)pn_param_u32(&m, "rerank.no"),
                        (int32_t)pn_param_u32(&m, "rerank.yes") };

    size_t longest = 0;
    for (int i = 0; i < o.n_inputs; i++) {
        size_t l = strlen(o.inputs[i]);
        if (l > longest) longest = l;
    }
    /* the head is written once and every document is spliced on after it */
    size_t headcap = strlen(prefix) + strlen(instr) + strlen(o.query) + 64;
    char *buf = pn_alloc(headcap + longest + strlen(suffix) + 1);
    int head = snprintf(buf, headcap, "%s<Instruct>: %s\n<Query>: %s\n<Document>: ",
                        prefix, instr, o.query);

    int cap = (int)c->max_ctx + 1;
    int32_t *ids = pn_alloc((size_t)cap * sizeof(int32_t));
    int32_t *prev = pn_alloc((size_t)cap * sizeof(int32_t));
    rr_hit *hits = pn_alloc((size_t)o.n_inputs * sizeof *hits);
    double t0 = pn_time_ms();
    int prev_n = 0, fed = 0, total = 0;

    pn_ctx_reset(c);
    for (int i = 0; i < o.n_inputs; i++) {
        snprintf(buf + head, longest + strlen(suffix) + 1, "%s%s", o.inputs[i], suffix);
        /* pn_tok_encode counts past max_out without writing there, so the
         * length below is the real one however long the document was */
        int n = pn_tok_encode(m.tok, buf, -1, ids, cap);
        if (n < 1 || n > (int)c->max_ctx)
            pn_die("document %d is %d tokens, the context is %u", i, n, c->max_ctx);
        /* Every document shares the head, so only the tail is forwarded; at
         * least one token must be, because pn_forward_rows reads the logits at
         * the position it last ran. */
        int k = 0;
        while (k < prev_n && k < n - 1 && k < (int)c->pos && ids[k] == prev[k]) k++;
        if (!pn_ctx_rewind(c, (uint32_t)k)) { pn_ctx_reset(c); k = 0; }
        float lg[2];
        pn_forward_rows(c, ids + k, (uint32_t)(n - k), rows, 2, lg);
        /* log-softmax over the two logits, then exp: one logistic on their
         * difference, in double because the gap runs to a dozen nats */
        hits[i].score = 1.0 / (1.0 + pn_exp((double)lg[0] - (double)lg[1]));
        hits[i].idx = i;
        memcpy(prev, ids, (size_t)n * sizeof(int32_t));
        prev_n = n;
        fed += n - k;
        total += n;
    }

    qsort(hits, (size_t)o.n_inputs, sizeof *hits, rr_by_score);
    if (o.json) qsort(hits, (size_t)top, sizeof *hits, rr_by_index);
    for (int i = 0; i < top; i++) {
        if (o.json) {
            printf("{\"index\":%d,\"relevance_score\":%.8g}\n", hits[i].idx, hits[i].score);
            continue;
        }
        printf("%.4f  [%d]  ", hits[i].score, hits[i].idx);
        /* the text is there to recognize the document by: a hundred characters
         * of it, on one line. The count is of whole characters, so a cut never
         * lands inside one, and bytes that are not UTF-8 show as U+FFFD, as
         * any text is shown (core/utf8.h). */
        const char *s = o.inputs[hits[i].idx];
        size_t len = strlen(s), at = 0;
        for (int shown = 0; at < len && shown < 100; shown++) {
            int k = pn_utf8_char(s + at, len - at);
            if (k < 0) fputs("\xef\xbf\xbd", stdout);
            else if (s[at] == '\n') fputs("\\n", stdout);
            else if (s[at] == '\r') fputs("\\r", stdout);
            else if (s[at] == '\t') fputs("\\t", stdout);
            else fwrite(s + at, 1, (size_t)k, stdout);
            at += (size_t)(k < 0 ? -k : k);
        }
        if (at < len) fputs("...", stdout);
        putchar('\n');
    }
    fprintf(stderr, "pinfer: %d document%s, %d tokens (%d fed), %.1f ms\n",
            o.n_inputs, o.n_inputs == 1 ? "" : "s", total, fed, pn_time_ms() - t0);

    free(hits); free(prev); free(ids); free(buf); free(o.inputs);
    pn_ctx_free(c);
    pn_model_free(&m);
    return 0;
}

/* ---------------------------------------------------------------- info -- */

/* Forty lines, and the first thing to run on a file that will not load. */
static int cmd_info(int argc, char **argv) {
    opts o = default_opts();
    o.warm = 0;
    parse_opts(argc, argv, &o);
    pn_model m;
    pn_model_load(&m, o.model);

    printf("file       : %s\n", o.model);
    printf("name       : %s\n", m.hdr.name);
    printf("arch       : %s (this build has: %s)\n", m.hdr.arch, pn_arch_list());
    printf("version    : %u\n", m.hdr.version);
    printf("weights    : %s, %s\n", pn_type_name(m.hdr.weight_type),
           src_name(m.hdr.quant_source));
    printf("size       : %.1f MB total, %.1f MB of tensors\n",
           m.map_size / 1e6, (m.map_size - m.hdr.data_off) / 1e6);
    printf("digest     : ");
    for (int i = 0; i < 32; i++) printf("%02x", m.hdr.digest[i]);
    printf("\n");
    printf("kv / token : %.1f KB at this geometry\n", pn_kv_bytes_per_token(&m) / 1024.0);

    {
        const char *k, *v;
        uint32_t n = 0;
        for (; pn_model_meta_at(&m, n, &k, &v); n++) {
            if (n == 0) printf("\nmetadata\n");
            printf("  %-24s %s\n", k, v);
        }
    }
    if (m.ocr) {
        printf("\ntasks (%d), for --task\n", m.ocr->n);
        print_tasks(stdout, m.ocr);
    }

    printf("\nparams (%u)\n", m.hdr.n_params);
    for (uint32_t i = 0; i < m.hdr.n_params; i++) {
        const pn_param *p = &m.params[i];
        if (p->kind == PN_PARAM_F32)      printf("  %-24s %g\n", p->key, (double)p->v.f);
        else if (p->kind == PN_PARAM_I32) printf("  %-24s %d\n", p->key, p->v.i);
        else                              printf("  %-24s %u\n", p->key, p->v.u);
    }

    printf("\ntensors (%u)\n", m.hdr.n_tensors);
    printf("  %-24s %-6s %-20s %12s\n", "name", "type", "shape", "bytes");
    for (uint32_t i = 0; i < m.hdr.n_tensors; i++) {
        const pn_tensor_desc *d = &m.descs[i];
        char shape[32];
        int at = snprintf(shape, sizeof shape, "%llu", (unsigned long long)d->dims[0]);
        for (uint32_t j = 1; j < d->n_dims && at < (int)sizeof shape; j++)
            at += snprintf(shape + at, sizeof shape - (size_t)at, " x %llu",
                           (unsigned long long)d->dims[j]);
        printf("  %-24s %-6s %-20s %12llu\n", d->name, pn_type_name(d->type), shape,
               (unsigned long long)d->nbytes);
    }

    printf("\ntokenizer  : %u tokens, pretok %u, template %s\n",
           pn_tok_vocab_size(m.tok), m.pretok_id, pn_chat_name(m.chat_id));
    printf("bos        : %d\n", m.bos_id);
    printf("stop       :");
    for (uint32_t i = 0; i < m.n_eos; i++)
        printf(" %d (%s)", m.eos[i], pn_tok_piece(m.tok, m.eos[i]));
    printf("\n");

    pn_model_free(&m);
    return 0;
}

/* -------------------------------------------------------------- decide -- */

/* A state as the command line gives it: JSON when it is an object, an array
 * or a JSON string, and otherwise the text itself, so `pinfer decide m -q
 * q.json "I was charged twice"` needs no quoting. Text that only starts like
 * JSON ("[urgent] card declined") is text, not an error. */
static void state_json(pn_str *s, const char *text) {
    char why[160];
    const char *p = text;
    while (*p == ' ' || *p == '\t') p++;
    if ((*p == '{' || *p == '[' || *p == '"') && !pn_json_check(text, strlen(text), 1 << 30, why, sizeof why))
        pn_str_puts(s, text);
    else
        pn_dumps_str(s, text);
}

/* --dump-prompt: the template check's view (tests/decideprompt.py). Each
 * question's text as Liquid's prompt.py writes it, a picture as <image>,
 * and for a text-only request its ids as the reference encodes them: the
 * whole prompt for one question, the state and each question apart for
 * several. No forward runs. */
static void decide_dump(pn_model *m, pn_ctx *c, const pn_decide *r, int line) {
    pn_str out = {0}, pre = {0};
    char why[512];
    const char *bos = m->bos_id >= 0 ? pn_tok_piece(m->tok, m->bos_id) : "";
    pn_decide_prompt(r, -1, "<image>", &pre);
    int nq = pn_decide_questions(r), cap = (int)c->max_ctx + 1;
    int32_t *t = pn_alloc(pn_size_mul((size_t)cap, sizeof(int32_t), "decide"));
    pn_str_puts(&out, "{\"prompts\":[");
    for (int i = 0; i < nq; i++) {
        pn_str w = {0};
        pn_str_puts(&w, bos);
        pn_decide_prompt(r, i, "<image>", &w);
        if (i) pn_str_puts(&out, ",");
        pn_dumps_str(&out, w.p);
        pn_str_free(&w);
    }
    /* recipe 3: for a text-only request its sets, as pack_set lays them out */
    if (m->dec.recipe == 3) {
        int held;
        pn_str_puts(&out, "],\"sets\":");
        if (pn_decide_images(r)) pn_str_puts(&out, "null");
        else if (pn_decide_trunk((pn_decide *)r, m, NULL, t, cap, NULL, &held, why, sizeof why) < 0)
            pn_die("line %d: %s", line, why);
        else pn_decide_sets(r, &out);
        printf("%s}\n", out.p);
        pn_str_free(&out);
        pn_str_free(&pre);
        free(t);
        return;
    }
    pn_str_puts(&out, "],\"ids\":");
    if (pn_decide_images(r)) pn_str_puts(&out, "null");
    /* recipe 2: the state's tokens and then each question's own, as
     * encode.py lays the question out after the state */
    int held, ns = m->dec.recipe == 2 ? pn_decide_trunk((pn_decide *)r, m, NULL, t, cap, NULL, &held,
                                                        why, sizeof why) : 0;
    if (ns < 0) pn_die("line %d: %s", line, why);
    for (int i = 0; ns && i < nq; i++) {
        int n = ns + pn_decide_branch(r, m, i, t + ns, cap - ns, NULL);
        if (n >= cap) pn_die("line %d: the prompt does not fit the context", line);
        pn_str_puts(&out, i ? ",[" : "[[");
        for (int j = 0; j < n; j++) {
            char x[16];
            snprintf(x, sizeof x, "%s%d", j ? "," : "", t[j]);
            pn_str_puts(&out, x);
        }
        pn_str_puts(&out, i == nq - 1 ? "]]" : "]");
    }
    for (int i = 0; !ns && !pn_decide_images(r) && i < nq; i++) {
        pn_str w = {0};
        pn_decide_prompt(r, i, "", &w);
        int n = pn_tok_encode(m->tok, nq == 1 ? w.p : pre.p, m->bos_id, t, cap);
        if (n < cap && nq > 1) n += pn_tok_encode(m->tok, w.p + pre.n, -1, t + n, cap - n);
        if (n >= cap) pn_die("line %d: the prompt does not fit the context", line);
        pn_str_puts(&out, i ? ",[" : "[[");
        for (int j = 0; j < n; j++) {
            char x[16];
            snprintf(x, sizeof x, "%s%d", j ? "," : "", t[j]);
            pn_str_puts(&out, x);
        }
        pn_str_puts(&out, i == nq - 1 ? "]]" : "]");
        pn_str_free(&w);
    }
    printf("%s}\n", out.p);
    pn_str_free(&out);
    pn_str_free(&pre);
    free(t);
}

/* One request through core/decide.c: the pictures through the encoder, the
 * state prefilled once, each question from the snapshot. */
static void decide_one(pn_model *m, pn_ctx *c, pn_snap **snap, const char *body,
                       const opts *o, int line) {
    char why[512];
    int status;
    pn_decide_opts dopt = { pn_decide_one_token, m->tok, (const char *const *)o->images.src,
                            o->images.n, 1, (int)m->dec.recipe, (int)m->dec.codes };
    pn_decide *r = pn_decide_new(body, strlen(body), &dopt, &status, why, sizeof why);
    if (!r) pn_die("%s%d: %s", line ? "line " : "request ", line ? line : 1, why);
    if (o->dump_prompt) { decide_dump(m, c, r, line); pn_decide_free(r); return; }

    int ni = pn_decide_images(r);
    pn_image_embeds e[MAX_IMAGES];
    for (int i = 0; i < ni; i++) {
        const char *path;
        char *url;
        uint8_t *rgb;
        uint32_t w, h;
        pn_decide_image(r, i, &path, &url);
        int bad = path ? pn_image_read(path, pn_image_max_pixels(m), &rgb, &w, &h, why, sizeof why)
                       : pn_image_from_url(url, pn_image_max_pixels(m), &rgb, &w, &h, why, sizeof why);
        free(url);
        if (bad) pn_die("picture %d: %s", i + 1, why);
        pn_decide_cap_picture(m, &rgb, &w, &h);   /* Liquid's cap: 1 MP for d1-3B, 1.6 for d1-2B */
        pn_image img = { w, h, rgb, 0, 0 };
        bad = pn_image_embed(m, &img, &e[i], why, sizeof why);
        free(rgb);
        if (bad) pn_die("picture %d: %s", i + 1, why);
    }
    int cap = (int)c->max_ctx + 1, held;
    int32_t *toks = pn_alloc((size_t)cap * sizeof(int32_t));
    uint32_t at[MAX_IMAGES];
    int n = pn_decide_trunk(r, m, e, toks, cap, at, &held, why, sizeof why);
    if (n < 0) pn_die("line %d: %s", line, why);
    pn_ctx_reset(c);
    for (int i = 0; i < ni; i++) pn_ctx_add_image(c, at[i], &e[i]);
    if (held) pn_prefill(c, toks, (uint32_t)held);
    if (held && pn_decide_questions(r) > 1) {     /* recipe 3 holds nothing to branch from */
        if (!*snap) *snap = pn_snap_new(c, 1);
        pn_snap_take(*snap, c);
    }
    if (pn_decide_finish(r, c, toks, n, *snap, why, sizeof why)) pn_die("line %d: %s", line, why);
    pn_str out = {0};
    if (o->get) {
        if (pn_decide_get(r, o->get, &out)) pn_die("--get %s: no question has that name", o->get);
    } else pn_decide_answer(r, &out);
    printf("%s\n", out.p);
    fflush(stdout);
    pn_str_free(&out);
    for (int i = 0; i < ni; i++) pn_image_embeds_free(&e[i]);
    free(toks);
    pn_decide_free(r);
}

/* pinfer decide m.pnf -q questions.json [state | -] [--image f]... [--get name]
 *
 * With -q, the questions are the file's (the "questions" object of a System
 * One request) and the state is the argument, each line of stdin for "-", or
 * nothing when --image gives the pictures alone. Without -q, each line of
 * stdin is a whole request body. One answer line per request. */
/* One line of stdin of any length (a request carries its pictures in base64),
 * without getline, which the Windows C library does not have. 0 at EOF. */
static int stdin_line(pn_str *s) {
    char chunk[16384];
    s->n = 0;
    if (s->p) s->p[0] = 0;
    int any = 0;
    while (fgets(chunk, sizeof chunk, stdin)) {
        size_t k = strlen(chunk);
        any = 1;
        pn_str_put(s, chunk, k);
        if (k && chunk[k - 1] == '\n') break;
    }
    while (s->n && (s->p[s->n - 1] == '\n' || s->p[s->n - 1] == '\r')) s->p[--s->n] = 0;
    return any;
}

static int cmd_decide(int argc, char **argv) {
    opts o = default_opts();
    const char *state = parse_opts(argc, argv, &o);
    if (!o.questions && state && strcmp(state, "-")) {
        fprintf(stderr,
            "usage: pinfer decide <model.pnf> -q questions.json [\"state\" | -] [--image f]... [--get name]\n"
            "       pinfer decide <model.pnf> < requests.jsonl\n"
            "\n  -q F        the questions, as the \"questions\" object of a System One\n"
            "              request: {name: {\"type\", \"instructions\", \"criteria\"}}\n"
            "  state       a string, or JSON (an object, an array or a JSON string);\n"
            "              - reads one state per line of stdin\n"
            "  --image F   a picture of the state (or, with no state, the state itself)\n"
            "  --get NAME  print only that question's value: P(yes), the pick, the level\n"
            "  --dump-prompt  each question's prompt as the model reads it, and no answer\n"
            "\nWithout -q each line of stdin is a whole request,\n"
            "{\"state\", \"questions\", \"assets\"} as docs.typesafe.ai/api has it; here an\n"
            "asset may also name a local file, {\"type\": \"image\", \"path\": F}.\n");
        return 1;
    }
    pn_model m; pn_ctx *c;
    load(&m, &c, &o, NEED_DECIDE);
    char *qtext = NULL;
    size_t qlen = 0;
    if (o.questions) qtext = read_file(o.questions, &qlen);
    pn_snap *snap = NULL;
    double t0 = pn_time_ms();
    int n = 0;
    pn_str body = {0};
    if (o.questions && (!state || strcmp(state, "-"))) {
        if (!state && !o.images.n) pn_die("decide: give a state, \"-\" for one per line of stdin, or --image");
        pn_str_puts(&body, "{");
        if (state) { pn_str_puts(&body, "\"state\":"); state_json(&body, state); pn_str_puts(&body, ","); }
        pn_str_puts(&body, "\"questions\":");
        pn_str_puts(&body, qtext);
        pn_str_puts(&body, "}");
        decide_one(&m, c, &snap, body.p, &o, 0);
        n = 1;
    } else {
        pn_str ln = {0};
        int no = 0;
        while (stdin_line(&ln)) {
            no++;
            if (!ln.n) continue;
            const char *line = ln.p;
            body.n = 0;
            if (o.questions) {
                pn_str_puts(&body, "{\"state\":");
                state_json(&body, line);
                pn_str_puts(&body, ",\"questions\":");
                pn_str_puts(&body, qtext);
                pn_str_puts(&body, "}");
            } else pn_str_puts(&body, line);
            decide_one(&m, c, &snap, body.p, &o, no);
            n++;
        }
        pn_str_free(&ln);
    }
    if (o.stats && !o.dump_prompt)
        fprintf(stderr, "pinfer: %d request%s, %.1f ms\n", n, n == 1 ? "" : "s", pn_time_ms() - t0);
    pn_str_free(&body);
    free(qtext);
    if (snap) pn_snap_free(snap);
    image_clear(&o.images);
    pn_ctx_free(c);
    pn_model_free(&m);
    return 0;
}

/* ---------------------------------------------------------------- main -- */

/* Started on the wrong build, the engine still runs, just slowly, and
 * nothing else would say why: on a Snapdragon 7c (armlet, 2026-11-28,
 * qwen3.5-0.8b, `bench --draft 0`, two runs each) the x64 .exe under
 * Windows' emulation read 23.3 tok/s prefill and 8.3 decode, the arm64 .exe
 * 108 and 17.3. */
static void warn_if_emulated(void) {
    const char *native = pn_os_emulated_on();
    if (native)
        fprintf(stderr, "pinfer: warning: detected CPU emulation, use an %s build for higher performance\n", native);
}

int main(int argc, char **argv) {
    pn_console_init();
    warn_if_emulated();
    if (argc < 2) usage();
    if (!strcmp(argv[1], "serve"))    return pn_serve_main(argc - 1, argv + 1);
    if (!strcmp(argv[1], "bench"))    return cmd_bench(argc - 2, argv + 2);
    if (!strcmp(argv[1], "ppl"))      return cmd_ppl(argc - 2, argv + 2);
    if (!strcmp(argv[1], "logits"))   return cmd_logits(argc - 2, argv + 2);
    if (!strcmp(argv[1], "tokenize")) return cmd_tokenize(argc - 2, argv + 2);
    if (!strcmp(argv[1], "embed"))    return cmd_embed(argc - 2, argv + 2);
    if (!strcmp(argv[1], "rerank"))   return cmd_rerank(argc - 2, argv + 2);
    if (!strcmp(argv[1], "decide"))   return cmd_decide(argc - 2, argv + 2);
    if (!strcmp(argv[1], "info"))     return cmd_info(argc - 2, argv + 2);
    if (!strcmp(argv[1], "chat"))     return cmd_model(argc - 2, argv + 2, 1);
    if (!strcmp(argv[1], "run"))      return cmd_model(argc - 2, argv + 2, 0);
    if (!strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) usage();
    /* What a bug report or a file's pinfer_min is checked against. */
    if (!strcmp(argv[1], "--version")) {
        printf("pinfer %s (%s; %s%s%s)\n", PINFER_VERSION, pn_backend_name, pn_build_cc,
               *pn_build_flags ? ", " : "", pn_build_flags);
        return 0;
    }
    return cmd_model(argc - 1, argv + 1, 0);
}
