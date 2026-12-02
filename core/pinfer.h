/* pinfer: a small inference engine for language models of 4B parameters and
 * under, on single-board computers.
 *
 * One binary knows one machine (the backend chosen at build time) and a few
 * model architectures (the arch modules linked in). There are exactly two
 * seams, both resolved at link time:
 *
 *   arch/<name>.c   binds a file's tensors and params, and writes one layer's
 *                   forward pass in terms of the op set at the bottom of this
 *                   header.
 *   backend/<x>/    the handful of functions that touch bytes
 *                   (backend/kernels.h).
 *
 * core/ owns everything else: the file, the thread pool, the KV cache, the
 * chunk loop, the tokenizer, the sampler, the chat templates, the adapters,
 * the server and the command line. Nothing in core/ uses an intrinsic.
 */
#ifndef PINFER_H
#define PINFER_H

#include "pnf.h"
#include <stdint.h>
#include <stddef.h>

#define PN_MAX_LAYERS 64
#define PN_MAX_ROPE   4
#define PN_MAX_GROUP  16     /* query heads per kv head */
#define PN_MAX_TOKEN_HEADS 8 /* linear heads of a token-classification file */
#define PN_MAX_HEAD_DIM 512  /* widest rotary width this build handles; it is
                              * exactly Gemma 4's full-attention layers, which
                              * rotate all 512 lanes of their head (Spark-X2.5-4B
                              * rotates 256). pn_build_rope holds that many
                              * frequencies on the stack and dies rather than
                              * overrun */
#define PN_MAX_EOS    4

/* Prompt tokens are processed in chunks so each weight row is read once and
 * reused across the chunk. Decoding is a chunk of 1. How long a chunk pays is
 * a question about the backend's panel, the core's caches and the file's
 * width, so the backend answers it per file at load (pn_k_chunk, into
 * c->chunk): 128 on neon-dp below a width, 64 elsewhere. PN_CHUNK is the
 * most any backend may ask for, and sizes only what is fixed at compile
 * time: the sampler's undo, a step's token buffers, the delta rule's
 * per-chunk gates. The scratch, a window ring's slack, a light snapshot's
 * reach and `logits_all` ([chunk][vocab], which only `ppl` and
 * `logits --all` allocate) follow c->chunk. */
#ifndef PN_CHUNK
#define PN_CHUNK 128
#endif

/* --------------------------------------------------------------- tensor -- */

typedef struct pn_tensor {
    const void *data;
    uint32_t    type;          /* PN_F32 / PN_Q8_0 / PN_Q4_1 */
    uint32_t    rows, cols;    /* [rows, cols], row-major; a vector is [n, 1] */
    const char *name;          /* canonical name, points into the file's
                                * descriptor table; core/adapters.c turns that
                                * pointer back into a descriptor index to find
                                * a LoRA target, so a tensor that is not from
                                * the file leaves it NULL */
} pn_tensor;

/* ---------------------------------------------------------------- model -- */

static inline uint32_t pn_max_u32(uint32_t a, uint32_t b) { return a > b ? a : b; }

/* What core needs to know about a layer to give it a cache: the arch fills
 * one of these per layer in bind(). */
enum { PN_LAYER_ATTN = 0, PN_LAYER_CONV = 1, PN_LAYER_LINEAR = 2 };

typedef struct {
    uint32_t kind;            /* PN_LAYER_* */
    uint32_t n_heads, n_kv_heads, head_dim;
    uint32_t window;          /* attention: 0 = whole context, else last `window` positions */
    uint32_t rope;            /* index into pn_model.rope */
    /* attention: the layer whose K/V cache this one attends over. Core sets
     * it to the layer itself before bind(); an arch whose later layers have
     * no k and v projections of their own and read an earlier layer's
     * (Gemma 4 E2B: the last 20 of 35) points them at that layer, which must
     * come first and have the same kv shape. Such a layer gets no cache. */
    uint32_t kv_from;
    uint32_t conv_width;      /* conv, linear: taps along the sequence (3 for LFM2, 4 for Qwen3.5) */
    uint32_t conv_channels;   /* conv, linear: channels (hidden for LFM2, 2*key+value for Qwen3.5) */
    /* linear attention: the recurrent state is [lin_v_heads][lin_k_dim][lin_v_dim]
     * floats and does not grow with the context. lin_k_heads <= lin_v_heads;
     * value head j reads key head j / (lin_v_heads / lin_k_heads). */
    uint32_t lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim;
} pn_layer_geom;

/* How a checkpoint reshapes its frequency band. `default` is the original
 * inv_freq = 1/theta^(2i/dim); the other three divide some part of the band
 * by `factor` so that positions past the pretraining window still land
 * somewhere the model has seen. Which part, and how the two ends are joined,
 * is the whole of the difference between them - see pn_build_rope. */
enum { PN_ROPE_NONE = 0, PN_ROPE_LINEAR = 1, PN_ROPE_LLAMA3 = 2, PN_ROPE_YARN = 3 };

typedef struct {
    float    theta;
    uint32_t dim;
    uint32_t kind;          /* PN_ROPE_* ; NONE is what a file without the
                             * params reads as, and builds the table every
                             * file built before they existed */
    float    factor;        /* linear, llama3, yarn: the divisor */
    float    low_freq, high_freq;    /* llama3: the ends of the ramp */
    float    beta_fast, beta_slow;   /* yarn: rotations across orig_ctx */
    float    attn_factor;   /* yarn: multiplies cos and sin, so it lands on
                             * the rotated q *and* k and an attention logit
                             * ends up carrying its square */
    uint32_t orig_ctx;      /* llama3, yarn: the pretraining window */
    uint32_t truncate;      /* yarn: round the correction range outwards */
    /* Multimodal rope (Qwen3.5's interleaved mrope): a token's position is
     * three numbers, (t, h, w), and frequency i of the band turns with one
     * of them. axis[i] says which: 0 t, 1 h, 2 w. All zero - every
     * frequency on t - is a plain rope, and is what every file without the
     * rope_mrope_* params reads as. For text the three are equal, so which
     * one a frequency reads changes nothing. See pn_add_rope. */
    uint8_t  axis[PN_MAX_HEAD_DIM / 2];
} pn_rope_spec;

struct pn_arch;
struct pn_tokenizer;

typedef struct pn_model {
    pn_header  hdr;
    void      *map;
    size_t     map_size;
    /* pn_os_mem_available() as the file was mapped, before a page of it was
     * read: the figure core/head.c weighs the sketch against, the context
     * cap (pn_ctx_default) the cache, and the picture budget
     * (pn_image_max_pixels) a decode. Linux counts the file's pages as
     * available whether or not this process has them mapped, as page cache
     * it could drop; Windows stops counting a page once it is in this
     * process's working set, so a reading taken after the prefault has
     * already lost the file. On the 9950X, touching every page of a mapped
     * 1071 MB file, already cached, took 963-990 MB off Windows 11's
     * ullAvailPhys and 0-11 MB off MemAvailable under WSL2's Linux 6.18
     * (five rounds each; backend/neon/CLIMB.md, 2026-10-26). Read before the
     * first touch, the figure means the same on both: what the system can
     * give this model, its file included. */
    size_t     mem_avail;
    const pn_param       *params;
    const pn_tensor_desc *descs;
    const struct pn_arch *arch;
    struct pn_tokenizer  *tok;

    /* geometry, filled by arch->bind() */
    uint32_t n_layers, hidden, vocab, max_seq_len;
    float    rms_eps;
    /* How many equal chunks a hidden-width RMSNorm splits its row into, each
     * with its own scale (K2-Horizon's layernorm_num_groups). Core sets 1, the
     * ordinary whole-row norm, and an arch whose files carry the param reads it
     * in bind(); core's final norm honors it either way. Only the hidden-width
     * norms are grouped; a per-head q/k norm never is. */
    uint32_t norm_groups;
    /* Whether core's final norm is a LayerNorm with no bias - the mean taken
     * out, then the scale - rather than an RMSNorm. Cohere's every norm is
     * one (arch/cohere.c sets it in bind); rms_eps is its epsilon all the
     * same. 0 for every other family. */
    int      final_ln;
    pn_layer_geom geom[PN_MAX_LAYERS];
    pn_rope_spec  rope[PN_MAX_ROPE];
    uint32_t n_rope;
    uint32_t max_act;         /* widest matmul output per token (scratch rows) */
    /* The weight type that holds most of the file's matrix bytes. A decode
     * dot's work per byte depends on it, and a core too slow to stream its
     * share from half the pool wants more readers: on a Pi 3's A53 every
     * type with an unpack does, and q8_0 does not (backend/neon/kernels.c,
     * pn_k_gemv_threads). The backend takes it as a hint. */
    uint32_t main_type;
    uint32_t widest;          /* widest matmul input (cols) */
    pn_tensor embedding, final_norm, lm_head;
    /* What the embedding row is multiplied by on the way in, 1 for none. A
     * converter folds such a scale into the table when it can; it cannot when
     * the same table is also the tied head, which wants it unscaled (Gemma 4:
     * sqrt(hidden)). From the `embed_scale` param. */
    float     embed_scale;
    /* cap * tanh(logit / cap) on every logit the head hands out, 0 for none
     * (Gemma 4: 30). From the `logit_softcap` param; see pn_softcap. */
    float     softcap;
    /* One tensor that is looked up a row at a time and never streamed, so it
     * stays on the storage it came from: load does not advise the kernel to
     * read it ahead and prefault does not touch it, and only the rows a
     * prompt uses are paged in. Gemma 4 E2B's per-layer token table is 2.35B
     * weights of which a token reads one 5 KB row. An arch names it with
     * pn_bind_cold; NULL when the file has none. */
    const void *cold;
    size_t      cold_size;
    /* The expert banks of a mixture of experts, which a token reads only in
     * part: the rows of the experts it routes to, `read` of every `of`
     * (top_k + shared of n_experts + shared). Every expert stays in memory,
     * since any token may pick any, but pinfer bench counts a bank at that
     * share. An arch adds its banks with pn_moe_mark. */
    struct { const void *data; uint32_t read, of; } sparse[2 * PN_MAX_LAYERS];
    uint32_t    n_sparse;
    /* The image encoder's tensors (v.*), which the converter writes as one
     * run after the text model's. They are held back the same way until the
     * first image (pn_vision_encode), so a text-only chat never has them in
     * memory: 107 MB of RSS on Qwen3.5-0.8B's q8_0 tower (pi5c, 2026-10-14,
     * README's Images). NULL when the file has none, and when another tensor
     * sits inside the run, which is then read with the rest. */
    const void *tower;
    size_t      tower_size;
    void     *layers;         /* the arch's own per-layer tensor slots */
    /* An encoder: every layer attends both ways, so a token sees the ones
     * after it as well as before (EmbeddingGemma 2). A windowed layer then
     * sees `window` positions on either side. Set from the `bidirectional`
     * param; pn_embed drives such a file layer by layer (core/forward.c). */
    uint32_t bidir;
    /* An encoder whose K and V stay fp32 instead of going through the fp16
     * cache: K as rows, V transposed, both multiplied through
     * pn_k_gemm_f32 (core/forward.c, attn_f32_worker). From the `kv_f32`
     * param, which the converter writes where measurement asked for it
     * (mmBERT: tools/pinfer_tools/convert.py, convert_modernbert_hf).
     * PN_KV16=1 runs such a file on the fp16 cache, which is how the two
     * are paired. */
    uint32_t kv_f32;
    /* What follows the pooling in a sentence-transformers file that projects
     * its pooled vector (EmbeddingGemma 2: 512 -> 768): rows = embed_dim.
     * embed_dim is the vector pn_embed returns, hidden when there is none. */
    pn_tensor embed_proj;
    uint32_t embed_dim;
    /* A decision file (decide.recipe, core/decide.c). Recipe 1 reads its
     * answers off the lm_head; recipe 2 reads the hidden states at marker
     * tokens through a pointer head of its own (pn_decide_scores): a
     * LayerNorm with bias, then q and k projections with bias to `dim`, and
     * a temperature. Its marks are the five tokens the prompt is cut by,
     * in the order DECIDE_MARK_*; opt_tokens is how many tokens of an
     * option the model reads, and max_state how many of a state. Recipe 3
     * (core/decide_set.c) reads its answers off the lm_head too, set_size
     * questions to a forward, its option codes past 26 by scheme `codes`,
     * each picture capped at max_pixels, and its answers through `cal`,
     * calibration.json (core/decide.h). All of it from the decide.* params,
     * tensors and metadata, checked at load. */
    struct {
        uint32_t  recipe;          /* 0: not a decision file */
        pn_tensor norm, norm_b, wq, bq, wk, bk;
        uint32_t  dim, opt_tokens, max_state;
        float     eps, temperature;
        int32_t   mark[5];
        uint32_t  set_size, codes, max_pixels;
        struct pn_decide_cal *cal;
    } dec;
    /* An encoder's token-classification output (docs/token-classification.md):
     * every position's final state through an optional trunk - dense, erf
     * GELU, LayerNorm, transformers' ModernBertPredictionHead - shared by n
     * linear heads, each with labels[i] outputs. Biases are optional
     * (.data NULL when absent). From the tc.* params and tensors, checked
     * at load; n is 0 for a file without them. width is the sum of labels. */
    struct {
        uint32_t  n, pre, width;
        float     eps;
        pn_tensor dense, dense_b, norm, norm_b;
        pn_tensor w[PN_MAX_TOKEN_HEADS], b[PN_MAX_TOKEN_HEADS];
        uint32_t  labels[PN_MAX_TOKEN_HEADS];
    } tc;
    /* No lm_head of its own and nothing that may stand in for one: a recipe
     * 2 decision file, whose converter leaves the base model's unused head
     * out. m->lm_head is then the embedding, so arithmetic that walks it
     * (bench's decode) stays defined, and the commands that read logits
     * refuse the file. */
    int headless;

    /* tokens, from the tok.* params */
    int32_t  bos_id;
    int32_t  eos[PN_MAX_EOS];
    uint32_t n_eos;
    uint32_t pretok_id, chat_id;
    /* The text half of image input, from the image.* params: the token an
     * image's rows stand in for, a run of them per image, and the ordinary
     * tokens either side of the run. -1 when the file has no such params,
     * and then it takes no images (pn_model_image_tokens). */
    int32_t  img_pad, img_start, img_end;
    /* Whether an image's tokens take grid positions (Qwen3.5's mrope, which
     * has an axis for each) or the next positions in line like any other
     * token (Gemma 4, whose rope has one). From the rope_mrope_* params. */
    int      img_grid;
    /* DeepStack (North): an image brings this many more sets of rows, and
     * set l is added to the residual stream at its tokens after text layer
     * l. 0 for an image that is only its input rows. From image.deep. */
    uint32_t img_deep;

    /* The image encoder, when the file carries one (its v.* params and
     * tensors) and its arch knows how to run it; NULL otherwise, and then
     * nothing in the text path changes. core/vision.h. */
    struct pn_vision *vision;
    /* An OCR file's tasks, the card's prompt for each, from the ocr.tasks
     * metadata (core/ocr.h); NULL for any other file, and for one whose
     * every task this build left out (core/model.c, bind_ocr). */
    struct pn_ocr *ocr;
} pn_model;

/* The metadata table. `pn_model_meta` returns the value for a key or NULL;
 * `pn_model_meta_at` walks it (returns 0 past the end). Values are NUL-
 * terminated UTF-8 inside the mapping. */
const char *pn_model_meta(const pn_model *m, const char *key);
int pn_model_meta_at(const pn_model *m, uint32_t i, const char **key, const char **value);

/* Load, prefault, free. Load dies with a message naming the make flag when
 * the file's arch is not compiled in. */
void   pn_model_load(pn_model *m, const char *path);
double pn_model_prefault(pn_model *m);           /* returns MB/s */
/* Read the held-back tower ahead (m->tower): the first image's call. */
void   pn_model_wake_tower(const pn_model *m);
void   pn_model_free(pn_model *m);
size_t pn_kv_bytes_per_token(const pn_model *m);
/* What a context of `ctx` positions holds once it is full, as pn_ctx_new
 * sizes it: the KV cache, and the recurrent state below. */
uint64_t pn_cache_bytes(const pn_model *m, uint32_t ctx);
/* The conv and linear-attention state, which does not grow with the context
 * and is what a light snapshot copies (pn_snap_new): 0 for a file of
 * attention layers alone, 20 MB for Qwen3.5-0.8B's eighteen linear ones. */
uint64_t pn_state_bytes(const pn_model *m);
/* The bytes of the file a decode keeps in memory: what a token streams, and
 * the header and tokenizer. Not an embedding table that is not the head,
 * nor the cold tensor or the tower: a token reads a row of those, or none. */
uint64_t pn_model_hot_bytes(const pn_model *m);

/* Reasoning tokens a request gets when it asked for an effort level, the file
 * carries no gen.think.budget and the client named no think_budget of its own.
 * Medium; low halves it and high doubles it.
 *
 * A budget is a cut, not a target: the model is never told it, so a budget of
 * B is the model's own trace truncated at B and closed for it. Measured that
 * way on every file that reasons (README, "How long the medium budget is"),
 * the old 384 cost 3 to 14 points of accuracy against the trace left to run,
 * and on Qwen3.5 a cut that early answered worse than not thinking at all.
 * The files' own budgets run 2048 to 6144, ten of the eighteen at 6144, the
 * top of the grid. There every measured file but one is indistinguishable
 * from its trace run to 8192 (the furthest, Spark-X2.5-4B, 3.3 points short
 * at t -1.8; the median 0.4), and the one, LFM2.5-2.6B, is 1.0 short at
 * t -2.7 and still gaining (docs/think-budget, 2026-10-28). At 4096
 * Spark-X2.5-4B is 5.6 short and Qwen3.5-2B 3.4, so a file nobody has
 * measured gets the larger. */
#define PN_THINK_BUDGET 6144
/* The context `serve` and the command line give a file when -c names none:
 * enough for high effort's reasoning where the file reasons, `base` where it
 * does not, and held to what this machine's memory has room for beside the
 * file (core/model.c says why, and with which numbers). */
uint32_t pn_ctx_default(const pn_model *m, uint32_t base);

/* bind() helpers. The *_or forms take a default; the others die when missing. */
uint32_t pn_param_u32(const pn_model *m, const char *key);
int32_t  pn_param_i32(const pn_model *m, const char *key);
float    pn_param_f32(const pn_model *m, const char *key);
uint32_t pn_param_u32_or(const pn_model *m, const char *key, uint32_t dflt);
float    pn_param_f32_or(const pn_model *m, const char *key, float dflt);
int      pn_has_param(const pn_model *m, const char *key);
/* What the file was converted to do. The converter marks an embedder with
 * embed.pool (a sentence-transformers export), a reranker with rerank.yes
 * (the judge prompt's two tokens) and a decision model with decide.recipe
 * (which of core/decide.c's prompts it was trained on); anything else is a
 * language model. The front ends refuse to generate from the other three:
 * an encoder (m->bidir) has no next-token head at all, and a decoder turned
 * embedder, reranker or decider was trained to put its meaning in one
 * position, so what it writes as an answer is noise to someone who left out
 * the subcommand. */
enum { PN_KIND_LM = 0, PN_KIND_EMBED, PN_KIND_RERANK, PN_KIND_DECIDE };
/* The marker tokens of a recipe-2 decision prompt, m->dec.mark[] */
enum { DECIDE_MARK_STATE, DECIDE_MARK_Q, DECIDE_MARK_OPT, DECIDE_MARK_END_OPT, DECIDE_MARK_DECIDE };
int      pn_model_kind(const pn_model *m);
/* The sampling default the file asks for: `gen.<name>`, or `gen.think.<name>`
 * when thinking is on and the file carries one. `src` (may be NULL) gets
 * PN_GEN_DEFAULT, PN_GEN_FILE or PN_GEN_FILE_THINK. The command line and the
 * server both read the same six names, so the fallback rule lives here once. */
enum { PN_GEN_DEFAULT = 0, PN_GEN_FILE, PN_GEN_FILE_THINK };
float pn_gen_default(const pn_model *m, int thinking, const char *name,
                     float dflt, int *src);
pn_tensor pn_bind(pn_model *m, const char *name);                    /* dies if missing */
pn_tensor pn_bind_cold(pn_model *m, const char *name);  /* the same, and it is m->cold */
pn_tensor pn_bind_layer(pn_model *m, uint32_t l, const char *suffix); /* "l<l>.<suffix>" */
/* Shape-checking forms for file-derived tensors.  A vector is the format's
 * one-dimensional f32 form; a matrix may use any validated weight type. */
pn_tensor pn_bind_vector(pn_model *m, const char *name, uint32_t n);
pn_tensor pn_bind_matrix(pn_model *m, const char *name, uint32_t rows, uint32_t cols);
pn_tensor pn_bind_f32_matrix(pn_model *m, const char *name, uint32_t rows, uint32_t cols);
pn_tensor pn_bind_cold_matrix(pn_model *m, const char *name, uint32_t rows, uint32_t cols);
pn_tensor pn_bind_layer_vector(pn_model *m, uint32_t l, const char *suffix, uint32_t n);
pn_tensor pn_bind_layer_matrix(pn_model *m, uint32_t l, const char *suffix,
                               uint32_t rows, uint32_t cols);
pn_tensor pn_bind_layer_f32_matrix(pn_model *m, uint32_t l, const char *suffix,
                                   uint32_t rows, uint32_t cols);
/* Parameter-derived geometry must not wrap before it becomes a tensor shape
 * or allocation size. */
uint32_t pn_u32_mul(const pn_model *m, uint32_t a, uint32_t b, const char *what);
uint32_t  pn_param_layer_u32(const pn_model *m, uint32_t l, const char *suffix);
int      pn_has_tensor(const pn_model *m, const char *name);
/* `theta` and `dim` come from the arch, which is the only thing that knows
 * them; the scaling comes from the model's own rope_* params, because it is
 * one setting for the whole checkpoint and reading it in four arch files
 * would be four places for it to go missing. Returns the spec's index,
 * reusing an identical one. */
uint32_t pn_add_rope(pn_model *m, float theta, uint32_t dim);
/* The same for a sliding-window layer. It is pn_add_rope's table unless the
 * file says its scaling belongs to the full-attention layers alone
 * (`rope_scale_full_only`), and then it is the plain band at `theta`. */
uint32_t pn_add_rope_sliding(pn_model *m, float theta, uint32_t dim);

/* Inverse frequency `i` of a spec's band, in double, and the cos/sin table it
 * builds: [n][dim], cos in the first half of a row and sin in the second,
 * rows `from` to n - 1 of it, each a function of its position alone.
 * Both are exposed so tests/kcheck can hold them against a reference written
 * from the definition - the band is where the whole of the difference between
 * the scalings lives, and it is worth being able to check it on its own. */
double pn_rope_freq(const pn_rope_spec *s, uint32_t i);
void   pn_build_rope(float *dst, uint32_t from, uint32_t n, const pn_rope_spec *s);

/* -------------------------------------------------------------- context -- */

typedef struct {
    uint16_t *k, *v;     /* attention: fp16, head-major [n_kv_heads][cap][head_dim] */
    uint32_t  cap;       /* slots; a window layer is a ring of window + chunk */
    float    *state;     /* conv, linear: the last (conv_width - 1) input rows,
                          * [width-1][channels] */
    float    *lin;       /* linear: the delta-rule state, fp32
                          * [lin_v_heads][lin_k_dim][lin_v_dim]. Constant in the
                          * context length, which is the point of the layer. */
} pn_kv;

struct pn_steer;
struct pn_lora;
struct pn_head;

/* An image in the context: slots [at, at + n) read their input rows from
 * `rows` ([n][hidden], the context's own copy) instead of the token table,
 * and sit on a gh x gw grid, row-major. `digest` names the pixels, for a
 * caller that has to tell two images apart by more than their pad tokens. */
typedef struct {
    uint32_t at, n, gh, gw;
    uint64_t digest;
    float   *rows;
    float   *deep;           /* [m->img_deep][n][hidden], the context's own copy too */
} pn_ctx_image;

typedef struct pn_ctx {
    pn_model *m;
    uint32_t  max_ctx;
    uint32_t  pos;                 /* tokens consumed so far */
    uint32_t  hi;                  /* the furthest pos has been since the window
                                    * rings were last whole: what a rewind by
                                    * position is measured from */
    uint32_t  chunk;               /* prompt columns a forward carries at once,
                                    * pn_k_chunk's answer for this file */

    pn_kv     kv[PN_MAX_LAYERS];
    float    *rope_cs[PN_MAX_ROPE]; /* [max_ctx][dim]: cos in the first half, sin in the second */
    uint32_t  rope_n;               /* rows of them built so far (rope_reach) */

    /* scratch, all [chunk][...] fp32 */
    float *x;            /* [hidden]   the residual stream */
    float *xn;           /* [hidden]   normalized input to a block */
    float *s[6];         /* [max_act]  the arch's working buffers */
    float *logits;       /* [vocab]    final position */
    float *logits_all;   /* [chunk][vocab], allocated on first use */

    /* per-thread slabs */
    float   *scores;      size_t scores_stride;   /* attention scores */
    float   *kv32_k, *kv32_v;  /* an encoder's cache widened to fp32, beside the fp16
                                * one, where the backend takes its blocks whole
                                * (pn_k_attn_bidir_hd); NULL otherwise */
    float   *amax;                                /* [thread][head] row maxima */
    uint32_t amax_stride;                         /* floats a thread's row, a line's worth */
    float   *wrow;        size_t wrow_stride;     /* one dequantized row (f32 path) */
    void    *kscratch;    size_t kscratch_stride; /* backend gemm scratch */
    /* int8 activations for the whole chunk, and what is currently in them:
     * q, k and v are three matmuls against one normed activation, and gate
     * and up are two more, so the quantizer runs four times per layer rather
     * than seven. The copy is only good until a float is written, which is
     * what pn_act_drop() says. */
    int8_t  *xq;  float *xqd, *xqs;
    uint32_t xq_stride, xqb_stride;
    const float *xq_src;  uint32_t xq_cols, xq_T; int xq_deint;

    /* How many trailing columns of the chunk in flight the caller reads the
     * final hidden state of: the whole chunk, or one (a prompt's last
     * position), or none (a chunk before it). pn_first_out says what the
     * last layer may therefore skip. */
    uint32_t keep;
    /* An encoder pass (m->bidir): how many positions every column of this
     * input attends over, and whether this sweep only stores K and V. */
    uint32_t bidir_n;
    int      kv_only;
    /* A set of questions after their state (pn_forward_set): what each
     * column of a full-attention layer sees. NULL otherwise. */
    const struct pn_set_mask *set;
    /* The token id of the chunk's first column, the rest following it: for
     * an arch whose layers look something up by token as well as reading the
     * residual stream (Gemma 4's per-layer embeddings). Valid inside a layer
     * call. */
    const int32_t *tok;
    /* The images the context holds, in slot order (core/forward.c,
     * "images"). A rewind, a snapshot restore and a reset forget those at or
     * past the position they land on. */
    pn_ctx_image *img;
    uint32_t n_img, cap_img;
    /* The (t, h, w) position of each column of the chunk in flight, set when
     * some column's is not its slot: an image's own tokens, or text after
     * one. mpos_p0 is the chunk's first slot. mpos_on is 0 for every chunk
     * of a context that never held an image, and pn_rope then reads table
     * row p0 + t, as it did before images existed. */
    uint32_t (*mpos)[3];
    uint32_t mpos_p0;
    int      mpos_on;

    /* The caller draws a token from the logits it is handed and reads nothing
     * else of them, so the head may answer in two stages (core/head.c): exact
     * on a shortlist, the sketch's estimate elsewhere. Off unless a caller
     * sets it; the generation loop does, around its own forwards, when
     * nobody asked it for log-probabilities or a JSON mask. */
    int shortlist;
    /* ...and the temperature it samples at when its draw depends on the
     * distribution's total (a nucleus cut, or no cut at all): the head then
     * also checks how much weight its estimates carry. 0 when it does not
     * (greedy, or a top-k with no nucleus cut). Its penalties come along,
     * because they lower the best token and nothing in the tail. */
    float shortlist_temp, shortlist_repeat, shortlist_presence;
    /* the sketch: built on first use where there is room for it, and freed
     * if the cache grows past that room (core/head.c) */
    struct pn_head *head;

    /* A prompt's int8 matmuls in the backend's prefill-panel order at every
     * chunk length, T = 1 included (pn_k_gemm_i8_panel), on a row split that
     * puts the same rows in panels whatever the T (pn_matmul). Where a backend's decode kernels add a row up in another order
     * than its panel (backend/kernels.h), this is what makes a prompt
     * position the same bits cold, inside a prefill chunk, and warm,
     * re-forwarded alone after a prefix reuse. The generation loop sets it
     * around a prompt's forward (pn_gen_prompt); decode never has it, so on
     * such a backend a previous answer the context decoded is not the same
     * bits as that answer prefilled from cold as part of a later prompt. */
    int panel_order;

    /* adapters (core/adapters.c) */
    const struct pn_steer *steer;
    float steer_scale;
    const struct pn_lora  *lora;
} pn_ctx;

/* The int8 copy of an activation lives in the context until something writes
 * a float, so every op that writes one says so here. Only pn_matmul refills
 * it, and only from its own input, so a buffer can never be quantized under
 * one name and then read back under another. */
static inline void pn_act_drop(pn_ctx *c) { c->xq_src = NULL; }

/* The prompt chunk a context over this file uses: the backend's pn_k_chunk
 * for the file's width, clamped to PN_CHUNK. */
uint32_t pn_chunk_for(const pn_model *m);
pn_ctx  *pn_ctx_new(pn_model *m, uint32_t max_ctx);
void     pn_ctx_free(pn_ctx *c);
/* The same, leaving the thread pool running: for a context that lives and
 * dies beside the one that owns the pool, as an image encoder's does beside
 * the text model's (core/vision.c). pn_ctx_free stops the pool, and every
 * op after that would run on one core. */
void     pn_ctx_release(pn_ctx *c);
void     pn_ctx_reset(pn_ctx *c);
/* Rewind to an earlier position without a snapshot, the cheapest form of
 * reuse there is. Sound when every layer is attention, where `pos` is the
 * whole of the state: always if they all see the whole context, and within
 * c->chunk positions of the furthest the context has been if some are
 * windowed, because that is the slack a ring carries. Returns 0 otherwise -
 * further back than that, or a model with a conv or a linear layer - and the
 * caller needs a pn_snap instead. */
int      pn_ctx_rewind(pn_ctx *c, uint32_t pos);

/* ---------------------------------------------------------- snapshot -- */

/* Rewinding the context to an earlier position. Moving `pos` back is enough
 * for a full-attention layer - each slot below pos was written by its own
 * token and by nothing later - but not for the state that is overwritten in
 * place: a conv layer's carry rows, a linear layer's delta state, and a
 * window layer's ring.
 *
 * A snapshot always holds pos, the carries and the delta states. A `full` one
 * also copies every window layer's ring and may be restored from any later
 * position; a light one may only be restored while the context has been no
 * further than c->chunk past s->pos, because that is exactly the slack a ring
 * carries (see pn_ctx_new). */
typedef struct pn_snap pn_snap;

pn_snap *pn_snap_new(const pn_ctx *c, int full);
size_t   pn_snap_bytes(const pn_snap *s);   /* what it holds: its states and rings */
void     pn_snap_take(pn_snap *s, const pn_ctx *c);
void     pn_snap_restore(pn_ctx *c, const pn_snap *s);
void     pn_snap_free(pn_snap *s);

/* Run n tokens from the context's current position. Returns the final
 * position's logits (owned by the context). If `all` is non-NULL it receives
 * every position's logits, [n][vocab]. */
float *pn_forward(pn_ctx *c, const int32_t *tokens, uint32_t n, float *all);
/* Run n tokens and hand back the final-normed hidden state of the last
 * `keep` positions, [keep][hidden] in c->xn until the next forward, with no
 * head run: the caller puts the rows it needs through pn_head (a verify
 * chunk's walk). keep is at most the last chunk's length. */
const float *pn_forward_hidden(pn_ctx *c, const int32_t *tokens, uint32_t n,
                               uint32_t keep);

/* The embedding forward: the whole input from an empty context, and the
 * final-normed hidden state of its last position into out[hidden] - the
 * lm_head never runs. This is last-token pooling, which is what a decoder
 * turned embedder (Qwen3-Embedding) does: the token the tokenizer appends is
 * the one whose state is read, so the caller appends it. An encoder (m->bidir,
 * EmbeddingGemma 2) instead takes the mean of every position's final-normed
 * state and puts it through m->embed_proj when the file has one, so out
 * holds m->embed_dim floats. Everything after -
 * the unit norm, a Matryoshka truncation - is the caller's, because it is a
 * property of how the file was trained and core/serve.c reads that from the
 * file's embed.* params. */
void   pn_embed(pn_ctx *c, const int32_t *tokens, uint32_t n, float *out);
/* Run n tokens on from c->pos, no logits: the prefix of something a later
 * call will finish. Dies on a context overflow. Of the final hidden state it
 * leaves only the last position's in c->x, which is all a caller reads. */
void   pn_prefill(pn_ctx *c, const int32_t *tokens, uint32_t n);
/* Run n tokens on from c->pos and answer with the logits of `nrows` named
 * lm_head rows at the last position, out[i] = logit(rows[i]). A reranker
 * wants two of the 151669 - "yes" and "no" - and the lm_head is 155 MB of
 * the file, so it dequantizes those rows and no others. n must be >= 1. */
void   pn_forward_rows(pn_ctx *c, const int32_t *tokens, uint32_t n,
                       const int32_t *rows, uint32_t nrows, float *out);
/* Questions packed after their state, as Liquid's d1-2B reads them (its
 * attention.py, "set"; core/decide_set.c builds the mask). Positions [0,
 * state) are the state, and every later position p belongs to one question,
 * [lo[p], hi[p]). On a full-attention layer a state row sees all n positions
 * and a question's row sees the state and its own question, both ways, so a
 * question hears another only through the state. Sliding-window and
 * convolution layers stay causal over the packed sequence, as the model was
 * trained. */
typedef struct pn_set_mask { uint32_t n, state; const uint32_t *lo, *hi; } pn_set_mask;
/* (its forward, pn_forward_set, is with the images below, which it takes) */
/* Logits of `nrows` named lm_head rows for each of nh final-normed hidden
 * states h[nh][hidden]: out[i * nrows + j] = logit(rows[j]) at h[i], each row
 * dequantized once and dotted in double. pn_forward_rows is this at nh = 1. */
void   pn_lm_rows(pn_ctx *c, const float *h, uint32_t nh, const int32_t *rows, uint32_t nrows,
                  float *out);
/* A recipe-2 decision file's pointer head (m->dec): h holds n option rows
 * and then the question's row, [n + 1][hidden], final-normed hidden states.
 * out[i] = k(h[i]) . q(h[n]) / sqrt(dim) / temperature, with k and q each
 * the LayerNorm then its biased projection. */
void   pn_decide_scores(pn_ctx *c, const float *h, uint32_t n, double *out);
/* Same forward, reporting log p(target[t] | tokens[..t]) per position. */
void   pn_forward_logprobs(pn_ctx *c, const int32_t *tokens, const int32_t *target,
                           uint32_t n, float *out);

/* --------------------------------------------------------------- images -- */

/* Pixels, and what the vision encoder makes of them. The encoder is its own
 * half (pn_vision_encode); everything from "here are n rows" onwards - the
 * placeholder run, the positions, the injection - is the text half, in
 * core/image.c and core/forward.c.
 *
 * A picture is w x h. `edge` and `scale` enlarge a small one before its grid
 * is chosen: a long edge under `edge` is scaled up toward it, by `scale` at
 * the most (pn_image_read_size). 0 and 0 read it at its own size; a page
 * task's 2048 and 4 (pn_ocr_page_edge, pn_ocr_page_scale) read a page of 512
 * px or more as the same page at 2048 is read, and a 256-px one at 1024. */
typedef struct { uint32_t w, h; const uint8_t *rgb; uint32_t edge, scale; } pn_image;   /* [h][w][3] */
typedef struct {
    uint32_t n, gh, gw;   /* image tokens = gh*gw; the MERGED grid, row-major */
    float   *rows;        /* [n][m->hidden]: what the text model reads at the pad tokens */
    uint64_t digest;      /* of the pixels the encoder actually saw, for the prefix cache */
    /* DeepStack's rows, [n_deep][n][m->hidden]: set l goes into the residual
     * stream at the pad tokens after text layer l (m->img_deep). NULL and 0
     * for an encoder without it. */
    uint32_t n_deep;
    float   *deep;
} pn_image_embeds;
int  pn_model_has_vision(const pn_model *m);
int  pn_vision_encode(pn_model *m, const pn_image *img, pn_image_embeds *out); /* 0 ok */
void pn_image_embeds_free(pn_image_embeds *e);
/* The pixel budget the encoder resizes to, and the multiple both sides end
 * up on, so a client can send pixels the resize leaves alone. 0 when the
 * file has no encoder. */
int  pn_vision_geometry(const pn_model *m, uint32_t *min_pixels,
                        uint32_t *max_pixels, uint32_t *multiple);
/* Which rule takes a picture to that size, by the name of the transformers
 * function it is: "smart_resize" (Qwen3.5: each side to the nearest
 * multiple, then scaled into the budget) or "aspect_ratio_preserving"
 * (Gemma 4: scaled to the budget, each side floored to a multiple). */
const char *pn_vision_resize(const pn_model *m);

/* The file has the image.* params: positions and pad tokens for an image's
 * rows. Necessary for image input, and what pn_model_has_vision adds an
 * encoder to. */
int  pn_model_image_tokens(const pn_model *m);
/* Reading a picture: a JPEG, a PNG or a binary PPM (P6), told apart by its
 * first bytes, comes out as upright, opaque RGB, [h][w][3] in a malloc'd
 * `rgb`: turned by its EXIF orientation and laid on white where it is
 * transparent, which is what the model's processor is shown (core/image.c
 * says where pinfer and transformers part on the second). 0 ok, else -1
 * with a sentence for the user or the client in `why`.
 *
 * The caps come from the board, not from a flag: pn_image_max_pixels is
 * the largest picture this machine decodes, from the memory it has once
 * the model is taken off, and pn_image_max_bytes what a JPEG's or PNG's
 * file may be at that cap; a PPM, which is its pixels, is held to the first alone
 * (core/image.c has the measurements behind both). */
uint32_t pn_image_max_pixels(const pn_model *m);
size_t   pn_image_max_bytes(uint32_t max_pixels);
int  pn_image_decode(const uint8_t *buf, size_t len, uint32_t max_pixels, uint8_t **rgb,
                     uint32_t *w, uint32_t *h, char *why, size_t why_n);
int  pn_image_read(const char *path, uint32_t max_pixels, uint8_t **rgb,
                   uint32_t *w, uint32_t *h, char *why, size_t why_n);
/* An image_url as OpenAI sends one: a base64 data URL of one of the three,
 * read as above. Anything else is -1 and a sentence. Nothing is ever
 * fetched. */
int  pn_image_from_url(const char *url, uint32_t max_pixels, uint8_t **rgb,
                       uint32_t *w, uint32_t *h, char *why, size_t why_n);
/* pn_vision_encode, unless PN_IMAGE_EMBEDS names a directory of rows dumped
 * for these exact pixels (tests/visionref.py): that is how the text half is
 * tested against transformers with no encoder in the way. */
int  pn_image_embed(pn_model *m, const pn_image *img, pn_image_embeds *out,
                    char *why, size_t why_n);
/* The prompt toks[0..n) holds one pad per image, in order; widen pad i to
 * e[i].n pads, in place, within `cap`. at[i] gets the index of image i's
 * first pad. Returns the new length, or -1 with `why` (a count that does not
 * match, or no room). */
int  pn_image_expand(const pn_model *m, int32_t *toks, int n, int cap,
                     const pn_image_embeds *e, int n_img, uint32_t *at,
                     const char **why);

/* An image's rows go in at slots [at, at + e->n) of this context, whose
 * tokens are pads. Copied, because a rewind or a reused prefix can forward
 * those slots again long after the caller's copy is gone. Forgets any image
 * recorded at or past `at`, so a prompt's images are given in order, after
 * any rewind and before the forward. Dies on a file with no image params. */
void pn_ctx_add_image(pn_ctx *c, uint32_t at, const pn_image_embeds *e);
/* pn_embed of an input with images in it: image i's rows go in at slots
 * at[i], where the input holds its pads (pn_image_expand gave both).
 * EmbeddingGemma 2 embeds a picture this way. */
void pn_embed_images(pn_ctx *c, const int32_t *tokens, uint32_t n,
                     const pn_image_embeds *e, const uint32_t *at, int n_img, float *out);
/* An encoder's every position after the final norm, [n][hidden] into out:
 * transformers' last_hidden_state, which pn_embed pools. */
void pn_encode_states(pn_ctx *c, const int32_t *tokens, uint32_t n, float *out);
/* The token heads' logits at every position, [n][m->tc.width], the heads'
 * outputs side by side in file order. */
void pn_token_logits(pn_ctx *c, const int32_t *tokens, uint32_t n, float *out);
/* The forward of a set of questions (pn_set_mask, above): n tokens from the
 * context's start, the images the caller added (pn_ctx_add_image) in line
 * at their slots, and every position's final-normed hidden state,
 * [n][hidden], which the caller frees. The images stay, so each set of one
 * request reads the same ones; nothing else is left to continue from. */
float *pn_forward_set(pn_ctx *c, const int32_t *tokens, uint32_t n, const pn_set_mask *mask);
/* What one image is in an input's text: the start marker, one pad and the
 * end marker, as the tokenizer writes them - the string pn_image_expand
 * widens. The caller frees it. NULL for a file with no image.* params. */
char *pn_image_marker(const pn_model *m);

/* The size a picture is read at: its own, or, where its long edge is under
 * img->edge and img->scale is 2 or more, enlarged toward that edge by
 * img->scale at the most, the aspect kept and the short side to the nearest
 * pixel. An encoder takes its grid from this size and resamples the picture
 * to that grid once, from its own w x h, so a small page is read as the same
 * page rendered larger would be, and is not resampled twice (core/resize.c;
 * core/ocr.c has the measurements). */
void pn_image_read_size(const pn_image *img, uint32_t *w, uint32_t *h);
/* The merged grid an image read at w x h pixels (pn_image_read_size) will
 * be encoded at under the current budget, without encoding it, so a chat
 * layer can size its run of pad tokens first: 0 and gh, gw set, or -1 (no
 * encoder, or a size the encoder refuses, said on stderr). */
int  pn_vision_grid(const pn_model *m, uint32_t w, uint32_t h, uint32_t *gh, uint32_t *gw);
/* The most image tokens one image is given. The file says (v.max_tokens);
 * this overrides it for the life of the model, and 0 goes back to the
 * file's. A page of small text wants more than a photograph does, and only
 * the user knows which they have. */
void     pn_vision_set_budget(pn_model *m, uint32_t max_tokens);
uint32_t pn_vision_budget(const pn_model *m);

/* ----------------------------------------------------------------- arch -- */

struct pn_vision;
struct pn_vit_block;
/* What an arch adds to run its image encoder (core/vision.h): the shape of
 * its blocks, then the two ends - bind the rest of the v.* tensors, say what
 * grid an image gets, and encode one. */
typedef struct pn_vision_arch {
    const struct pn_vit_block *block;
    void (*bind)(pn_model *m, struct pn_vision *v);
    int  (*grid)(const pn_model *m, uint32_t w, uint32_t h, uint32_t *rw, uint32_t *rh,
                 uint32_t *gh, uint32_t *gw);
    int  (*encode)(pn_model *m, const pn_image *img, pn_image_embeds *out);
} pn_vision_arch;

typedef struct pn_arch {
    const char *name;
    /* Read params, bind the layers' tensors, fill m->geom / m->rope /
     * m->max_act / m->widest. The embedding and the head are core's. */
    void (*bind)(pn_model *m);
    /* One layer of the forward pass over T tokens at positions p0..p0+T-1:
     * reads and updates c->x in place, using the ops below. */
    void (*layer)(pn_ctx *c, uint32_t l, uint32_t T, uint32_t p0);
    /* The image encoders its files may carry, NULL-terminated, or NULL for
     * none. A file says which by v.tower, its index here (0 when the file
     * names none): one text block can sit under more than one tower, as
     * LFM2.5-VL's and LFM3-VL's text halves are both lfm2's. */
    const pn_vision_arch *const *vision;
} pn_arch;

const pn_arch *pn_arch_lookup(const char *name);   /* core/archs.c */
/* The compiled-in names, comma separated, for the message a file whose arch
 * is missing gets at load. */
const char *pn_arch_list(void);

/* The op set. Everything an arch may call; all parallel over the pool. */

/* out[r] = rmsnorm(x[r]) * w for `rows` rows of n contiguous floats */
void pn_rmsnorm(pn_ctx *c, float *out, const float *x, const pn_tensor *w,
                uint32_t rows, uint32_t n);
/* The same, with the row cut into `groups` equal chunks that are each scaled
 * by their own RMS; the weight stays full width. `groups` must divide n.
 * groups == 1 is pn_rmsnorm, bit for bit. */
void pn_rmsnorm_g(pn_ctx *c, float *out, const float *x, const pn_tensor *w,
                  uint32_t rows, uint32_t n, uint32_t groups);
/* One row of it, with no context and no pool. This is the whole of the norm's
 * arithmetic and it is what tests/kcheck checks against a double reference. */
void pn_rmsnorm_row(float *out, const float *x, const float *w,
                    uint32_t n, uint32_t groups, float eps);
/* out[T][w->rows] = x[T][w->cols] . W^T; applies a LoRA target if bound */
void pn_matmul(pn_ctx *c, float *out, const float *x, const pn_tensor *w, uint32_t T);
/* One column against `n` named rows: out[rows[i]], as pn_matmul would have
 * written it. 0 and nothing written when `w` is not on the int8 path. */
int  pn_matmul_rows(pn_ctx *c, float *out, const float *x, const pn_tensor *w,
                    const int32_t *rows, uint32_t n);

/* Rows ids[0..n) of w, dequantized into out[n][w->cols]: a table looked up
 * by token, as the input embedding is. Whole rows, because a q8_0 or q4_1 row
 * keeps its scales apart from its quants and a run of columns of one is not
 * a run of bytes. */
void pn_lookup(pn_ctx *c, float *out, const pn_tensor *w, const int32_t *ids, uint32_t n);
/* The output head for one final-normed row `x`: logits into out[vocab].
 * Every one exact, unless c->shortlist says the caller only samples - see
 * core/head.c for what it gets then. */
void   pn_head(pn_ctx *c, const float *x, float *out);
/* m->softcap on `rows` logit vectors in place; nothing when the file has none.
 * Every path that hands logits out of the head calls it. */
void   pn_softcap(pn_ctx *c, float *logits, uint32_t rows);
/* Whether pn_head would try two stages now: c->shortlist set, no adapter
 * bound, and the context has a sketch (built on this call if not yet). */
int    pn_head_two_stage(pn_ctx *c);
/* pn_ctx_new's call: whether this context's head can have a sketch, which
 * takes a file that has one and a board with room for it beside the file and
 * the cache (core/head.c). Where there is no room even before the cache's
 * first row, a line on stderr says so. */
void   pn_head_plan(pn_ctx *c);
/* forward_chunk's: the cache is about to hold `rows` rows. Past the room the
 * sketch had beside them, it is freed for the rest of the context's life. */
void   pn_head_reach(pn_ctx *c, uint32_t rows);
/* What a user of the context holds beside it, at its most, so that the
 * sketch leaves room for it: a generator's rows of logits and its drafter's
 * copy of the state (core/generate.c), a server's two snapshots (core/serve.c).
 * Each says so before it holds it. */
enum { PN_HOLD_GEN, PN_HOLD_SNAP, PN_HOLD_N };
void   pn_head_hold(pn_ctx *c, int what, uint64_t bytes);
/* What the room leaves past the file, the cache and what is held beside them:
 * the rest of the process and an edge for the kernel, both measured on the
 * boards the room is for (core/head.c). A small board's default context is
 * weighed with them too (pn_ctx_default). */
uint64_t pn_head_slack(void);
void   pn_head_free(struct pn_head *h);
/* Build the sketch now, not inside the first token: its bytes, 0 for none. */
size_t pn_head_prepare(pn_ctx *c, double *build_ms);
/* Where the sketch stands, for the reports that say so (bench, serve). */
typedef struct {
    size_t   sketch;      /* this file's sketch, in bytes; 0: it has none */
    int      built;       /* it is in memory */
    int      kept;        /* ...or will be when asked for; 0: no room, for good */
    uint64_t need, avail; /* all that is counted at the cache's rows so far, and
                           * what was available; both 0: the system did not say */
    uint32_t mark;        /* the rows the cache has been written to */
    uint32_t until;       /* the rows it has room beside; UINT32_MAX: any number */
    uint32_t gone_at;     /* where the room ran out, when kept is 0 */
    int      had;         /* ...and whether the sketch had been built by then */
} pn_head_room;
void   pn_head_room_of(const pn_ctx *c, pn_head_room *r);
/* Tokens answered in two stages, and tokens the guard sent to the full head. */
void   pn_head_stats(const pn_ctx *c, long *two, long *back);
int    pn_head_forced(void);       /* PN_HEAD=sketch: `ppl` goes through it too */
/* in-place rotary on T rows of n_heads heads, positions p0.., table `spec` */
void pn_rope(pn_ctx *c, float *v, uint32_t T, uint32_t p0, uint32_t spec,
             uint32_t n_heads, uint32_t head_dim, uint32_t stride);
/* store k/v (already roped) into layer l's cache, then attend q against it.
 * The shapes are layer l's geometry: q and out [T][n_heads*head_dim], k and v
 * [T][n_kv_heads*head_dim]. */
void pn_attn(pn_ctx *c, uint32_t l, const float *q, const float *k,
             const float *v, uint32_t T, uint32_t p0, float *out);
/* The same, attending only columns t0..T-1: all T columns of k and v are
 * stored, and q and out hold the T - t0 attended rows. t0 == T stores only.
 * k and v NULL store nothing: a layer whose geom.kv_from names another layer
 * attends over the cache that layer wrote earlier in the same forward. */
void pn_attn_from(pn_ctx *c, uint32_t l, const float *q, const float *k,
                  const float *v, uint32_t T, uint32_t p0, uint32_t t0, float *out);
/* The first column of a T-column chunk whose output layer l has to produce.
 * 0 for every layer but the last; there, whatever the caller will not read
 * (c->keep) can be skipped, as long as the layer still stores every column's
 * K and V. An arch that ignores this computes columns nobody reads, which is
 * correct and slower. */
uint32_t pn_first_out(const pn_ctx *c, uint32_t l, uint32_t T);
void pn_add(pn_ctx *c, float *a, const float *b, size_t n);        /* a += b */
void pn_swiglu(pn_ctx *c, float *a, const float *b, size_t n);     /* a = silu(a) * b */
void pn_geglu(pn_ctx *c, float *a, const float *b, size_t n);      /* a = gelu(a) * b, erf form */
void pn_geglu_tanh(pn_ctx *c, float *a, const float *b, size_t n); /* a = gelu(a) * b, tanh form */

/* The ops a vision transformer adds (core/vision.c; the LayerNorm and the
 * bias in core/forward.c, which a recipe-2 decision head uses too). A ViT's
 * norms are LayerNorms - the mean taken out, then a scale and a bias - and
 * its MLP is a plain GELU between two biased linears, not a gated one. */
/* out[r] = (x[r] - mean) / sqrt(var + eps) * w + b, for `rows` rows of n;
 * b NULL is no bias (Cohere's norms) */
void pn_layernorm(pn_ctx *c, float *out, const float *x, const pn_tensor *w,
                  const pn_tensor *b, uint32_t rows, uint32_t n, float eps);
void pn_layernorm_row(float *out, const float *x, const float *w, const float *b,
                      uint32_t n, float eps);
/* x[t][i] += b[i] for T rows of b->rows */
void pn_add_bias(pn_ctx *c, float *x, const pn_tensor *b, uint32_t T);
void pn_gelu_tanh(pn_ctx *c, float *a, size_t n);   /* a = gelu(a), tanh form */
void pn_gelu(pn_ctx *c, float *a, size_t n);        /* a = gelu(a), erf form */
void pn_clamp(pn_ctx *c, float *a, float lo, float hi, size_t n);  /* a = min(max(a, lo), hi) */
/* a[i] *= s */
void pn_scale(pn_ctx *c, float *a, float s, size_t n);
/* attn[T][n_heads*head_dim] *= sigmoid(gate[T][n_heads]) per head */
void pn_head_gate(pn_ctx *c, float *attn, const float *gate, uint32_t T,
                  uint32_t n_heads, uint32_t head_dim);
/* Gated short convolution (LFM2): for each channel, y = causal conv over the
 * sequence of (b * x) with `w->cols` taps, then out = cc * y. b, cc, x are
 * [T][stride] views; the carry lives in layer l's cache. */
void pn_shortconv(pn_ctx *c, uint32_t l, const pn_tensor *w,
                  const float *b, const float *cc, const float *x, uint32_t stride,
                  uint32_t T, float *out);
/* Ungated short convolution with an activation (Qwen3.5): out = silu(conv(x)),
 * same taps, same carry, no input or output gate. x is a [T][stride] view and
 * out is [T][w->rows]. */
void pn_conv_silu(pn_ctx *c, uint32_t l, const pn_tensor *w,
                  const float *x, uint32_t stride, uint32_t T, float *out);
/* x[T][stride] holding n_heads heads of head_dim: each head is scaled by
 * rsqrt(sum of its squares + eps). Not an RMSNorm - there is no division by
 * head_dim and no weight - and the difference is a factor of sqrt(head_dim). */
void pn_l2norm_heads(pn_ctx *c, float *x, uint32_t T, uint32_t n_heads,
                     uint32_t head_dim, uint32_t stride, float eps);
/* The gated delta rule (Qwen3.5's linear attention), over layer l's recurrent
 * state. q, k and v are views into one [T][stride] buffer, already convolved
 * and with q and k already l2-normalized; a and b are the raw [T][lin_v_heads]
 * projections and A and dt the per-head vectors, because the parameterisation
 *
 *     beta = sigmoid(b),  g = A * softplus(a + dt)      with A = -exp(A_log)
 *
 * belongs with the recurrence rather than with the architecture module. The
 * 1/sqrt(lin_k_dim) on q is applied here too, as pn_attn applies its own
 * scale. out is [T][lin_v_heads * lin_v_dim]. */
void pn_gated_delta(pn_ctx *c, uint32_t l, const float *q, const float *k,
                    const float *v, uint32_t stride, const float *a,
                    const float *b, const pn_tensor *A, const pn_tensor *dt,
                    uint32_t T, float *out);

/* KDA, Ling 3.0's linear attention: the gated delta rule with a decay per
 * key channel. q, k, v as pn_gated_delta's; f is the raw [T][heads*dim] gate
 * projection, overwritten with the decay; b the raw [T][heads] beta
 * projection; A is exp(A_log) per head and dt the per-lane bias; the decay's
 * log is lower * sigmoid(A * (f + dt)). Key and value heads are one. */
/* the widest linear-attention head pn_kda and the delta rule hold on the stack */
#define PN_MAX_LIN_DIM 256
void pn_kda(pn_ctx *c, uint32_t l, const float *q, const float *k,
            const float *v, uint32_t stride, float *f, const float *b,
            const pn_tensor *A, const pn_tensor *dt, float lower,
            uint32_t T, float *out);

/* A mixture of experts on T rows of x [T][hidden], into out [T][hidden]
 * (core/moe.c). The router, the stacked experts and the routing rule are the
 * arch's to describe; see pn_moe_spec. */
typedef struct {
    const pn_tensor *router;      /* [n_experts][hidden], f32 */
    const pn_tensor *bias;        /* [n_experts]: chooses, never weighs */
    const pn_tensor *gu;          /* [(n_experts + shared) * 2F][hidden] */
    const pn_tensor *down;        /* [(n_experts + shared) * hidden][F] */
    uint32_t n_experts, top_k, n_group, topk_group, dim, shared;
    float    scale;               /* on the normalized routed weights */
    float    norm_eps;            /* added to the picks' score sum before dividing */
} pn_moe_spec;
void pn_moe(pn_ctx *c, const pn_moe_spec *s, const float *x, uint32_t T, float *out);
/* The bounds pn_moe's stack arrays hold, checked when a file binds rather
 * than on its first forward pass (docs/MEMORY_SAFETY.md), together with the
 * routing rule's own consistency: enough experts in the kept groups to fill
 * top_k picks. */
#define PN_MAX_TOPK     16
#define PN_MAX_EXPERTS  512
#define PN_MAX_EXPGROUP 64
void pn_moe_validate(const pn_model *m, const pn_moe_spec *s);
void pn_moe_mark(pn_model *m, const pn_moe_spec *s);  /* its two banks into m->sparse */
size_t pn_act_room(const pn_ctx *c, uint32_t cols);
void pn_matmul_experts(pn_ctx *c, float *out, const float *x, uint32_t xT,
                       const pn_tensor *stack, uint32_t rows,
                       const uint32_t *ex, const uint32_t *xc, const uint32_t *oc,
                       const uint32_t *nc, uint32_t n);

/* ------------------------------------------------------------ tokenizer -- */

typedef struct pn_tokenizer pn_tokenizer;

/* ignore_merges: the file's tok.ignore_merges, 0 or 1 (core/tokenizer.c) */
pn_tokenizer *pn_tok_load(const void *blob, size_t size, uint32_t pretok_id,
                          int ignore_merges);
void          pn_tok_free(pn_tokenizer *t);
int      pn_tok_encode(pn_tokenizer *t, const char *text, int32_t bos,
                       int32_t *out, int max_out);     /* bos < 0: none */
int      pn_tok_decode_piece(pn_tokenizer *t, int32_t id, char *buf, int n);
const char *pn_tok_piece(pn_tokenizer *t, int32_t id);
int      pn_tok_is_special(pn_tokenizer *t, int32_t id);
int      pn_tok_is_control(pn_tokenizer *t, int32_t id); /* special *and* <|...|> scaffolding */
int      pn_tok_is_added(pn_tokenizer *t, int32_t id);   /* matched literally, before BPE */
int32_t  pn_tok_special(pn_tokenizer *t, const char *name);
/* The bytes of the longest special token spelled at s, or 0; a token of one
 * character is never counted (Liquid's plain, core/decide_set.c) */
int      pn_tok_special_at(pn_tokenizer *t, const char *s);
uint32_t pn_tok_vocab_size(pn_tokenizer *t);

/* ------------------------------------------------------------- sampler -- */

typedef struct {
    float    temperature, top_p;
    int      top_k;
    float    min_p;            /* drop p < min_p * p_max after temperature; 0 = off */
    float    repeat_penalty;   /* once on every id the context holds */
    float    presence_penalty; /* subtracted from every token the answer holds */
    uint64_t seed;
} pn_sampler_cfg;

typedef struct pn_sampler pn_sampler;

pn_sampler *pn_sampler_new(const pn_sampler_cfg *cfg, uint32_t vocab);
void        pn_sampler_free(pn_sampler *s);
/* The temperature at which this sampler's draw depends on the weight of the
 * vocabulary's tail, or 0 when it does not: greedy picks the largest logit,
 * and a top-k with no nucleus cut draws among k logits whose shares of each
 * other no total changes. `repeat` and `presence` get the two penalties, which
 * is how far the sampler may lower a logit before it weighs it. */
float pn_sampler_tail_temp(const pn_sampler *s, float *repeat, float *presence);

/* While `hold` is set the repetition penalty is not applied; the context
 * keeps filling, so the answer that follows is penalised against the
 * reasoning it just wrote, as it would be anywhere else. The tail bound above
 * keeps reporting the configured penalty, which is the worst case the head's
 * shortlist has to be safe against. core/generate.c sets it from the think
 * block's state before each draw; the reason and the numbers are there. */
void pn_sampler_hold_repeat(pn_sampler *s, int hold);
int32_t     pn_sample(pn_sampler *s, float *logits);
/* The distribution pn_sample draws from, without the draw: its n candidates,
 * written up to `cap` of them, with probabilities that sum to 1. The penalties
 * change `logits` in place, as in pn_sample. tests/samplecheck.c holds it to
 * transformers. */
uint32_t    pn_sampler_dist(pn_sampler *s, float *logits, int32_t *id, float *p, uint32_t cap);
/* What each penalty counts, as vLLM counts it. pn_sampler_context is what
 * the context holds before the answer - the prompt, a chat's earlier turns -
 * which the repetition penalty counts and the presence penalty does not.
 * pn_sampler_accept is a token of the answer, which both count. A new answer
 * (pn_sampler_answer, which pn_gen_new calls) leaves the context's ids where
 * they are and starts the presence penalty's over; a new conversation
 * (pn_sampler_reset) starts both over. core/generate.c hands the context over
 * from pn_gen_prompt and pn_gen_history. */
void        pn_sampler_context(pn_sampler *s, const int32_t *toks, int n);
void        pn_sampler_accept(pn_sampler *s, int32_t tok);
void        pn_sampler_answer(pn_sampler *s);
void        pn_sampler_reset(pn_sampler *s);

/* Shared by `logits`, `--show-top` and the server's logprobs: the top-k of a
 * logit vector with log-probabilities. `idx`/`logp` get k entries, best first.
 * Returns log(sum exp) so callers can convert any logit. */
float pn_topk_logprobs(const float *logits, uint32_t vocab, int k, int32_t *idx, float *logp);

/* ------------------------------------------------------------ generate -- */

/* One generation step, shared by the chat loop and the server so there is one
 * copy of "sample, feed it back, decide whether to stop" (core/generate.c).
 *
 * A step returns how many tokens it produced rather than one token, so that
 * speculative decoding can later return a verified run of them without any
 * caller changing. Zero means generation is over and `finish` says why. */
enum { PN_FINISH_NONE = 0, PN_FINISH_STOP, PN_FINISH_LENGTH, PN_FINISH_CTX };

/* Prompt-lookup decoding: the most tokens the drafter proposes per step. How
 * many it does propose is decided step by step from how much of the context
 * agrees with the match, a chunk of 2, 4, 8 or 16; core/generate.c carries
 * the tables that chose the rule and the cap. */
#define PN_DRAFT_DEFAULT 15
#define PN_DRAFT_MAX     15

/* What a drafter of up to k tokens holds beside the context at its longest:
 * a row of logits for each position a verify chunk can draw from, and, with
 * snap, the copy of the recurrent state it rewinds to (a file that has none
 * copies nothing). */
uint64_t pn_draft_bytes(const pn_model *m, int k, int snap);

typedef struct pn_gen {
    pn_ctx     *ctx;
    pn_sampler *samp;
    int      max_tokens;      /* -1: until the model stops or the context fills */
    int      finish;          /* PN_FINISH_* */
    int      n_tokens;        /* produced so far; a stop token is not one */
    int32_t  last_tok;        /* the last token fed back, stop token included:
                               * a caller that keeps a copy of what the context
                               * holds needs the one token a step does not
                               * return (core/serve.c's prefix reuse) */
    int      n_prompt;
    double   ms_prefill, ms_decode;

    /* the pre-sampling distributions of the last step, when asked for */
    float   *keep;
    int      n_keep, keep_cap;
    float   *logits;          /* live, owned by the context */
    struct pn_think *th;      /* the reasoning-block watcher, or NULL */

    /* prompt lookup: the drafter and the verify step (core/generate.c) */
    struct pn_look *lk;       /* NULL when drafting is off */
    int      draft_k;         /* the most tokens proposed per step; 0 = off */
    long     n_steps, n_drafted, n_accepted;
    long     n_verify;        /* steps that ran a verify chunk */
    struct pn_json_mode *jm;  /* the JSON constraint, or NULL */
    struct pn_tool_mode *tm;  /* the tool-call constraint, or NULL */
    int exact;                /* the caller reads g->logits itself (the server's
                               * full_logits), so every one of them is exact
                               * and the head never answers in two stages */
    int8_t kind[PN_CHUNK];    /* PN_TOK_* of what the last step returned */
} pn_gen;

/* A template's reasoning block, as it appears on the generated token stream:
 * the markers, whether the generation prompt already opened one, and the text
 * that closes it on the model's behalf when a budget runs out. chat.c fills
 * one in; pn_gen is what watches for them. */
typedef struct {
    const char *open;        /* NULL when only the prompt ever opens a block */
    const char *open_tail;   /* what the model writes right after `open` and
                              * before its reasoning, which is scaffolding and
                              * neither (Gemma 4's "thought\n"); NULL for none */
    const char *close;
    const char *close_alt;   /* a second marker that also ends the block, or
                              * NULL (K2-Horizon's, see pn_chat_think_spec) */
    const char *force_pre;   /* fed in front of the close marker on a timeout */
    const char *force_post;  /* and after it, before the answer */
    int         prompt_opens;
} pn_think_spec;

/* What a generated token is. A marker is scaffolding: it belongs in the cache
 * and in nobody's output. */
/* FORCE: the sentence a think budget feeds in the model's voice - reasoning
 * for every purpose but the reader's, who is owed the difference */
/* CALL: part of a tool call, scaffolding included; what it says is read off
 * the tool-call constraint (pn_tool_mode_call), not off the token text */
enum { PN_TOK_ANSWER = 0, PN_TOK_THINK, PN_TOK_MARK, PN_TOK_FORCE, PN_TOK_CALL };

/* `keep_logits` makes pn_gen_logits work, at one vocab-sized copy per token. */
pn_gen *pn_gen_new(pn_ctx *c, pn_sampler *s, int max_tokens, int keep_logits);
void    pn_gen_free(pn_gen *g);
int     pn_gen_prompt(pn_gen *g, const int32_t *toks, int n);
/* The caller ran the prompt through the context itself (the server's `echo`
 * path prefills in its own chunk loop to collect every position's logits). */
void    pn_gen_prefilled(pn_gen *g, float *logits, int n_prompt);
int     pn_gen_step(pn_gen *g, int32_t *out, int max_out);
/* Prompt-lookup decoding: propose up to k of the tokens that followed the last
 * earlier occurrence of the last few ids, and verify them in one forward
 * pass. On by default at PN_DRAFT_DEFAULT; 0 turns it off and restores the
 * single-token step exactly. Changing k reallocates what a step can keep, so it is set
 * before the first step and not between them. */
void    pn_gen_set_draft(pn_gen *g, int k);
/* The ids the context already held when this generator was made - the server's
 * reused prefix, a chat loop's earlier turns - so the drafter can look for
 * repeats in them. Replaces anything recorded so far, so it comes before the
 * prompt is run; pn_gen_ids hands the whole lot back for the next generator. */
void    pn_gen_history(pn_gen *g, const int32_t *toks, int n);
const int32_t *pn_gen_ids(const pn_gen *g, int *n);
/* The drafter holds the last token or two back so the next chunk can start
 * with them. A caller that stops generating before pn_gen_step says it is over
 * calls this, and the context is left holding exactly the tokens it was given. */
void    pn_gen_finish(pn_gen *g);
/* The vector that produced out[i] of the last step, or NULL. Valid also at
 * i = 0 after a step that returned 0 with finish == PN_FINISH_STOP: that is
 * the distribution the stop token came from. */
const float *pn_gen_logits(const pn_gen *g, int i);
/* reasoning tokens so far; *cut set when the think budget closed the block */
long    pn_gen_reasoning(const pn_gen *g, int *cut);
/* Watch the token stream for `sp`'s markers, so a caller can tell reasoning
 * from the answer, and close the block for the model once it has spent
 * `budget` tokens inside one (0: never). The closing text goes through the
 * forward pass and comes back out of pn_gen_step like any other token, so the
 * cache and the transcript agree on what the model was shown. */
void pn_gen_set_think(pn_gen *g, const pn_think_spec *sp, int budget);
/* PN_TOK_* for out[i] of the last step; PN_TOK_ANSWER when nothing is watching. */
int  pn_gen_kind(const pn_gen *g, int i);

/* ------------------------------------------------------------ JSON mode -- */

/* Constrained decoding for `--json` and response_format json_object: the
 * answer is one valid JSON value and nothing else. The table is built over a
 * whole vocabulary, so it is made once per model and shared by every
 * generation that asks for it; only the automaton's position is per
 * generation, which is what pn_json_mode_reset returns to the start.
 *
 * `eos` is the model's stop tokens: they are the only control tokens the mask
 * ever leaves, and only once a complete value has been written. */
typedef struct pn_json_mode pn_json_mode;

pn_json_mode *pn_json_mode_new(pn_tokenizer *tok, uint32_t vocab,
                               const int32_t *eos, uint32_t n_eos);
void   pn_json_mode_free(pn_json_mode *jm);
void   pn_json_mode_reset(pn_json_mode *jm);
/* -INFINITY on every token that cannot come next, so top-k, top-p and the
 * greedy branch all act on what is left. */
void   pn_json_mode_mask(pn_json_mode *jm, float *logits);
void   pn_json_mode_accept(pn_json_mode *jm, int32_t tok);
int    pn_json_mode_done(const pn_json_mode *jm);     /* the value has closed */
int    pn_json_mode_started(const pn_json_mode *jm);  /* a byte of it is written */
size_t pn_json_mode_bytes(const pn_json_mode *jm);
double pn_json_mode_build_ms(const pn_json_mode *jm);
int    pn_json_mode_rows(const pn_json_mode *jm);
int    pn_json_mode_maybe(const pn_json_mode *jm);
/* Narrow the constraint to one JSON Schema (response_format json_schema) for
 * the generations that follow, or back to any value with NULL. The schema is
 * copied, so the document may be freed. Returns NULL when every keyword in it
 * is enforced, else the first one that is not, for the caller to log. */
struct pn_json_doc;
struct pn_json_node;
const char *pn_json_mode_schema(pn_json_mode *jm, struct pn_json_doc *d,
                                struct pn_json_node *schema);
/* The first keyword of a schema the walker would not enforce, or NULL; the
 * string belongs to the document. */
const char *pn_json_schema_check(struct pn_json_doc *d, struct pn_json_node *schema);
/* Whether a whole document is that schema's value, by the same walker. */
int pn_json_schema_valid(struct pn_json_doc *d, struct pn_json_node *schema,
                         const char *text, int len);
/* The same automaton on a whole document: one complete value and nothing but
 * whitespace around it. What the tests check the generated answers with. */
int    pn_json_valid(const char *text, int len);      /* len < 0: NUL-terminated */
int    pn_json_prefix(const char *text, int len);     /* a valid start of one */

/* Constrain this generation. The mask goes on the logits of every step before
 * sampling, and only once the reasoning block (if the template has one) has
 * closed: the model thinks in prose and answers in JSON. NULL turns it off.
 * The mode is reset here, so one table serves request after request. */
void pn_gen_set_json(pn_gen *g, pn_json_mode *jm);

/* ----------------------------------------------------------- tool calls -- */

/* The constraint that makes a tool call well-formed and typed (core/
 * toolcall.c, docs/tool-calling.md). The table is the vocabulary's bytes as
 * the call automaton reads them, built once per model; NULL when this
 * family's call format is not one the automaton knows. The mode is one
 * request's tools, compiled: their names, their parameter schemas, the
 * request's tool_choice (`only` a named tool, or NULL) and whether more than
 * one call may be made. NULL with `err` filled when a tool cannot be held to
 * its schema in this family's format. */
typedef struct pn_tool_table pn_tool_table;
typedef struct pn_tool_mode  pn_tool_mode;
enum { PN_TOOLS_AUTO, PN_TOOLS_NONE, PN_TOOLS_REQUIRED };

pn_tool_table *pn_tool_table_new(pn_model *m);
void           pn_tool_table_free(pn_tool_table *t);
double         pn_tool_table_ms(const pn_tool_table *t);
struct pn_json_doc;
struct pn_json_node;
pn_tool_mode *pn_tool_mode_new(pn_tool_table *t, struct pn_json_doc *d,
                               struct pn_json_node *tools, int choice,
                               const char *only, int parallel, char *err, size_t errn);
void    pn_tool_mode_free(pn_tool_mode *tm);
void    pn_tool_mode_mask(pn_tool_mode *tm, float *logits);
void    pn_tool_mode_accept(pn_tool_mode *tm, int32_t tok);
/* auto: whether this token starts a call - the family's opener, or, where it
 * has none (Llama 3.2), a first answer token the call could begin with */
int     pn_tool_mode_arms(const pn_tool_mode *tm, int32_t tok, int first);
void    pn_tool_mode_arm(pn_tool_mode *tm);     /* auto: a call was started */
int     pn_tool_mode_armed(const pn_tool_mode *tm);
int     pn_tool_mode_choice(const pn_tool_mode *tm);
int     pn_tool_mode_started(const pn_tool_mode *tm);
int32_t pn_tool_mode_opener(const pn_tool_mode *tm);   /* -1: none */
/* the first schema keyword a tool uses that is not enforced, or NULL */
const char *pn_tool_mode_ignored(const pn_tool_mode *tm);
/* The calls so far: how many have begun, and call i's name (NULL until it is
 * written whole), its `arguments` as OpenAI's JSON text so far, and whether
 * its closer has been written. */
int         pn_tool_mode_calls(const pn_tool_mode *tm);
const char *pn_tool_mode_call(const pn_tool_mode *tm, int i, const char **args,
                              size_t *len, int *done);
/* Constrain this generation's tool calls; NULL turns it off. */
void pn_gen_set_tools(pn_gen *g, pn_tool_mode *tm);

/* ----------------------------------------------------------------- chat -- */

typedef struct pn_chat pn_chat;

pn_chat    *pn_chat_new(uint32_t chat_id);
void        pn_chat_free(pn_chat *c);
void        pn_chat_reset(pn_chat *c);
void        pn_chat_add(pn_chat *c, const char *role, const char *content);
/* Tool calling (docs/tool-calling.md). The request's `tools` as a JSON array,
 * or NULL; a call the last message made, `arguments` being the JSON text the
 * client sent back, and `id` its id or NULL; and whether this template
 * renders tools at all. A tool result is a message of role "tool". */
void        pn_chat_set_tools(pn_chat *c, const char *tools_json);
void        pn_chat_add_call(pn_chat *c, const char *name, const char *arguments,
                             const char *id);
/* A tool result's tool_call_id and name, for the last message added. */
void        pn_chat_set_result_of(pn_chat *c, const char *call_id, const char *name);
/* The tool fields of one OpenAI message: its tool_calls, and for a result,
 * which call it answers. */
struct pn_json_doc;
struct pn_json_node;
void        pn_chat_add_tool_fields(pn_chat *c, struct pn_json_doc *d, struct pn_json_node *m);
int         pn_chat_tools(uint32_t chat_id);
/* What an image renders as in this template's prompt - one pad between the
 * vision markers, before pn_image_expand widens it - or NULL when the
 * template has no images. */
const char *pn_chat_image_marker(uint32_t chat_id);
/* One OpenAI message's `content`, a string or a parts array, as the text
 * this template renders: an image part becomes the marker, in place. The
 * image parts' URLs go to urls[0..max_urls) in order and *n_urls counts
 * them, a refused one included. NULL, with `why` for the client, for an
 * image this template cannot render or a part that is neither text nor an
 * image (input_audio, video_url, ...). The text is malloc'd. */
char       *pn_chat_content(uint32_t chat_id, const char *role, struct pn_json_doc *d,
                            struct pn_json_node *content, const char **urls,
                            int max_urls, int *n_urls, const char *image_prompt,
                            char *why, size_t why_n);
/* Why these tools cannot be rendered for this template, or NULL. */
const char *pn_chat_tools_refused(uint32_t chat_id, const char *tools_json);
void        pn_chat_set_thinking(pn_chat *c, int on);
int         pn_chat_thinking(const pn_chat *c);
/* OpenAI's reasoning_effort. Granite 4.2 reads only "low"; K2-Horizon opens
 * one of three markers for high, medium and low; Spark-X2.6 writes "low" for
 * low and "high" for anything else. Every other template ignores it. NULL
 * clears it. */
void        pn_chat_set_effort(pn_chat *c, const char *effort);
/* The reasoning block this template writes, or 0 when it has none with
 * thinking in this state. */
/* `effort` is OpenAI's reasoning_effort, or NULL. K2-Horizon opens a
 * different marker for each level, so the spec the generation loop watches
 * has to know which one the prompt wrote. */
int         pn_chat_think_spec(uint32_t chat_id, int thinking,
                               const char *effort, pn_think_spec *out);
/* 1 when reasoning_effort changes the prompt this template renders, not
 * only the budget the server derives from it. */
int         pn_chat_effort_in_prompt(uint32_t chat_id);
/* Renders the whole transcript, with the generation prompt if asked. */
const char *pn_chat_render(pn_chat *c, int add_generation_prompt);
/* Whether the last render left a reasoning block open for the model, which
 * `sp` alone may not say: Gemma 4 reopens its block itself in the generation
 * prompt after a tool's results, with thinking on. */
int         pn_chat_prompt_opens(const pn_chat *c, const pn_think_spec *sp);
/* The tail of the last render starting at the latest user turn, so a chat
 * loop that keeps its KV cache only prefills the new text. */
const char *pn_chat_render_tail(pn_chat *c);
const char *pn_chat_name(uint32_t chat_id);

/* ------------------------------------------------------------- adapters -- */

typedef struct pn_steer pn_steer;
typedef struct pn_lora  pn_lora;

pn_steer *pn_steer_load(const char *path, const pn_model *m);
void      pn_steer_free(pn_steer *s);
pn_lora  *pn_lora_load(const char *path, pn_model *m);   /* binds targets into m's tensors */
void      pn_lora_free(pn_lora *a, pn_model *m);
void      pn_ctx_set_steer(pn_ctx *c, const pn_steer *s, float scale);

/* The two hooks forward.c calls unconditionally (core/adapters.c). The first
 * is the residual stream after layer l's FFN add - HuggingFace's
 * output_hidden_states[l+1] - and the second runs after the base matmul of a
 * tensor an adapter targets. */
void      pn_steer_apply(pn_ctx *c, uint32_t l, uint32_t T);
void      pn_lora_apply(pn_ctx *c, float *out, const float *x,
                        const pn_tensor *w, uint32_t T);

/* ----------------------------------------------------------------- pool -- */

typedef void (*pn_job_fn)(void *ud, int idx, int nthreads);

void pn_pool_start(int n);
void pn_pool_stop(void);
int  pn_pool_size(void);
int  pn_pool_fast(void);     /* workers on a core as fast as the fastest (core/pool.c) */
int  pn_readers(uint32_t main_type);   /* decode readers for a file of this type (core/forward.c) */
int  pn_decode_width(void);            /* workers on decode's other jobs (core/forward.c) */
int  pn_decode_probing(void);          /* the next decode token is one of the probe's */
/* What decode's probe raced and kept (core/forward.c), for `pinfer bench`. */
#define PN_DEC_PAIRS  3
#define PN_DEC_ROUNDS 4
typedef struct { int readers, width; } pn_dec_pair;
typedef struct {
    int         n;                          /* pairs; 1 is nothing to race */
    pn_dec_pair pair[PN_DEC_PAIRS];
    int         tokens[PN_DEC_PAIRS];       /* each pair's probe tokens, */
    double      ms[PN_DEC_PAIRS][PN_DEC_ROUNDS];   /* their times, */
    double      best[PN_DEC_PAIRS];         /* and the fastest */
    uint8_t     out[PN_DEC_PAIRS];          /* dropped before the last round */
    int         rounds, pick;               /* the pick: an index into pair, once decided */
    int         probes;                     /* probes run in the process, */
    int         rechecked;                  /* one of them because the pick's tokens trailed */
    double      steady_ms;                  /* the pick's fastest token in its first window */
} pn_dec_probe;
const pn_dec_probe *pn_decode_probe(void);
int  pn_prompt_threads(void);          /* workers on a prompt chunk (core/forward.c) */
int  pn_prompt_probing(void);          /* the next full prompt chunk is one of the race's */
int  pn_pool_pinned(void);   /* 1 when the workers were pinned to cores, fastest first */
int  pn_pool_verdict(void);  /* changes whenever the fast count or the pins do (core/pool.c) */
int  pn_pool_settled(void);  /* the running verdict has looked long enough and holds no change */
double pn_pool_fast_share(void);   /* the fast workers' share of the pool's speed */
/* What the pool decided at start and since (core/pool.c), for `pinfer bench`. */
typedef struct {
    int    start_fast, start_pinned;  /* the start's verdict */
    int    revised, ranking;          /* times the running verdict changed; whether it runs */
    double ranked_ms;                 /* measured jobs it read */
} pn_pool_record;
void pn_pool_record_get(pn_pool_record *r);
/* Under PN_POOL_STATS, how many workers started a job on each core since
 * the last call, " 1 1 1 ..." for a pool spread one a core (core/pool.c) */
void pn_pool_where(char *out, size_t n);
int  pn_pool_core(int c, int *cpu, double *speed, int *slow);   /* core c, or 0 past the last */
/* The prompt's width race (core/forward.c), for `pinfer bench`. */
typedef struct {
    int    how;                       /* 0: no race to run; 1: skipped, share too small; 2: raced */
    double share;                     /* the fast cores' share when the first lap was due */
    int    laps;                      /* pool, fast, fast, pool */
    double lap[4];
} pn_prompt_race;
const pn_prompt_race *pn_prompt_race_get(void);
/* Workers a job for "everyone" gets (pn_pool_run, pn_parallel_*): the pool,
 * or the decode width the forward set for this step (core/forward.c). */
int  pn_pool_width(void);
void pn_pool_set_width(int w);     /* 0 or the pool's size: everyone */
void pn_pool_set_active(int n);    /* workers from n up sleep until a job wants them; 0: none do */
void pn_pool_run(pn_job_fn fn, void *ud);
void pn_pool_run_n(pn_job_fn fn, void *ud, int nact);
/* The same, with a name for the PN_POOL_STATS table (core/pool.c). */
void pn_pool_run_named(pn_job_fn fn, void *ud, int nact, const char *name);
/* The same, for a job the pool can read the cores' speeds off: every item
 * costs the same, nothing inside waits on another worker, and it takes
 * milliseconds (core/pool.c, "the running verdict"). */
void pn_pool_run_measured(pn_job_fn fn, void *ud, int nact, const char *name);
/* pn_pool_run with a name for the PN_POOL_STATS table. */
void pn_pool_run_width(pn_job_fn fn, void *ud, const char *name);
/* Inside a job run on `nth` workers: wait until all of them reach it. */
void pn_pool_sync(int nth);

/* A job's items dealt out as they are finished rather than divided up front
 * (core/pool.c says why and what it costs). The caller owns the deal, inits
 * it before the job and has every worker take from it until it is empty. */
#define PN_MAX_THREADS 128
typedef struct {
    uint32_t n, grain, per;     /* items; the unit no piece splits; a run */
    int      nth;
    _Atomic uint32_t next[PN_MAX_THREADS];   /* each run's cursor */
} pn_deal;
void pn_deal_init(pn_deal *d, uint32_t n, uint32_t grain, int nth);
int  pn_deal_take(pn_deal *d, int idx, uint32_t *i0, uint32_t *i1);
/* Deal [0, n) across the pool if the total `work`, counted in float adds
 * (core/pool.c says why), is worth a barrier. pn_parallel_for's items are
 * whole things - rows, heads, channels - and are cut anywhere;
 * pn_parallel_ew's are elements of one array, cut only on multiples of
 * PN_EW_GRAIN so a backend's vector loop and its scalar tail fall where
 * they would in one call, which keeps the bits the same at every thread
 * count (core/pool.c). */
void pn_parallel_for(uint32_t n, uint32_t work,
                     void (*fn)(void *ud, uint32_t i0, uint32_t i1), void *ud);
void pn_parallel_ew(uint32_t n, uint32_t work,
                    void (*fn)(void *ud, uint32_t i0, uint32_t i1), void *ud);
#define PN_EW_GRAIN 64

/* ---------------------------------------------------------------- utils -- */

void   pn_die(const char *fmt, ...);
void  *pn_alloc(size_t n);          /* zeroed, or dies; 64-byte aligned but
                                     * on Windows (core/os_win.c says why) */
/* A context's buffers, straight from the OS: zeroed, 64-byte aligned on every
 * system, and committed a page at a time as they are first touched, so a KV
 * cache costs only the positions a run reaches (core/os_posix.c says what
 * that saves). Released with pn_free_lazy, never with free(). */
void  *pn_alloc_lazy(size_t n);
void   pn_free_lazy(void *p);
/* Checked size arithmetic for allocations and byte counts.  Use these at
 * the point where dimensions are combined: pn_alloc cannot detect an
 * expression which wrapped before it was called. */
size_t pn_size_add(size_t a, size_t b, const char *what);
size_t pn_size_mul(size_t a, size_t b, const char *what);
double pn_time_ms(void);
int    pn_nthreads(void);
void   pn_set_nthreads(int n);
/* A number from the command line or the environment: the whole word, inside
 * [lo, hi], or pinfer stops and names the flag. atoi read "8x" as 8, "abc"
 * as 0 and "-t 2500" as 2,500 spinning threads. pn_arg_threads is -t's: one
 * at least, and no more than the cpus this process may run on. */
long   pn_arg_int(const char *flag, const char *s, long lo, long hi);
double pn_arg_float(const char *flag, const char *s, double lo, double hi);
int    pn_arg_threads(const char *flag, const char *s);
const char *pn_find_model(void);    /* the one .pnf in ./models or ./, or NULL */
extern const char *pn_backend_name; /* set by the linked backend */
extern const char *pn_build_cc;     /* compiler that built this binary */
extern const char *pn_build_flags;  /* that backend's -m flags, or "" */

int pn_serve_main(int argc, char **argv);

#endif /* PINFER_H */
