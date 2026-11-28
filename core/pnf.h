/* pinfer file formats: .pnf (model), and the quantized row layout shared by
 * every backend. Plain C11, no intrinsics; tools/ mirrors these structs in
 * Python and writes the files.
 *
 * .pnf layout:
 *   [pn_header]                          256 bytes
 *   [pn_param  * n_params]               key/value table (u32, i32, f32)
 *   [pn_tensor_desc * n_tensors]         canonical names, types, shapes
 *   [tokenizer blob]                     see tokdata.h
 *   [metadata]                           key\0value\0 pairs, UTF-8; may be empty
 *   ... pad to 64 ...
 *   [tensor data, each 64-byte aligned]
 *
 * The whole file is mmap'd read-only; tensor bytes are used in place.
 *
 * The header pins the architecture by name and the converter records every
 * shape parameter an architecture module needs as a param, so a file for an
 * arch that was not compiled in fails at load with a message rather than
 * later with wrong numbers.
 */
#ifndef PNF_H
#define PNF_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define PN_MAGIC   0x01464e50u   /* "PNF\1" read as a little-endian u32 */
#define PN_VERSION 1

/* ---------------------------------------------------------- weight types -- */

enum {
    PN_F32  = 0,   /* norms, biases, conv taps: kept full width */
    PN_BF16 = 1,   /* reserved; the numbering is part of the format */
    PN_Q8_0 = 2,   /* 32 weights / block, fp16 scale, symmetric int8       */
    PN_Q4_1 = 3,   /* 32 weights / block, fp16 scale + fp16 min, uint4     */
    PN_Q4_K = 4,   /* 256 weights / super-block, ggml's block_q4_K verbatim */
    PN_Q6_K = 5,   /* 256 weights / super-block, ggml's block_q6_K verbatim */
    PN_Q4_0 = 6,   /* 32 weights / block, fp16 scale, uint4 biased by -8     */
    PN_TYPE_COUNT
};

/* Where the numbers came from. Invisible in the arithmetic, essential in a
 * results table: "our q4_1 from bf16" and "the authors' Q4_K_M repacked" are
 * different models. */
enum {
    PN_SRC_BF16      = 0,   /* checkpoint quantized by the converter */
    PN_SRC_GGUF      = 1,   /* official GGUF, quantized values carried across */
    PN_SRC_MERGED    = 2    /* a LoRA merged into a bf16 base, then quantized */
};

/* Quantized row layout.
 *
 * A row of `cols` weights is made of cols/32 blocks. The obvious encoding, an
 * array of {fp16 scale, int8 q[32]} structs, gives 34-byte blocks that are
 * only 2-byte aligned, so every kernel ends up loading a byte at a time. So a
 * row stores all of its scales up front and its quants in one contiguous run
 * that starts on a 16-byte boundary:
 *
 *   q8_0:  [fp16 d * nb][pad to 16]              [int8  q * nb*32]
 *   q4_1:  [fp16 d * nb][fp16 m * nb][pad to 16] [uint8 q * nb*16]
 *   q4_0:  [fp16 d * nb][pad to 16]              [uint8 q * nb*16]
 *
 * Row sizes stay 34, 20 and 18 bytes per block. A q4_1 byte holds weights 2k
 * in its low nibble and 2k+1 in its high nibble; value = q * d + m. A q8_0
 * value = q * d.
 *
 * q4_0 is ggml's block_q4_0 in value - one fp16 scale per 32, a nibble each,
 * value = d * (q - 8) - and two ascending runs where q4_1 has three: the min
 * is a fixed multiple of the scale beside it, so it is computed rather than
 * stored. 18 bytes per block against q4_1's 20, for the same integers and the
 * same d, which is the whole point: LFM2.5's QAD files are Q4_0 and repacking
 * them to q4_1 spent an fp16 per block on -8d.
 *
 * Two decisions the layout makes, both read off the q4_1 code:
 *
 *   - the scale run is q8_0's, not q4_1's, so `pn_q40_qoff` IS `pn_q8_qoff`
 *     and the quant run starts on a 16-byte boundary. 18 is not a multiple of
 *     16 and an array of ggml's blocks would be 2-byte aligned; splitting the
 *     row into the two runs this format already uses makes the alignment free
 *     rather than something to measure, and costs at most 14 bytes of pad per
 *     row (nothing: every width the fleet runs has nb a multiple of 8).
 *   - the nibbles keep GGML'S order - byte j holds weight j in its low nibble
 *     and weight j+16 in its high - where the q4_1 repack de-interleaves them
 *     to 2k/2k+1. That order is what makes the converter a copy, and it also
 *     makes the fused decode kernel want the activation in TRUE k order (the
 *     low nibbles are k = 0..15, the high ones k = 16..31), so q4_0 is not in
 *     `pn_k_act_deinterleave` and pays nothing for not being.
 *
 * The dot is q4_1's with the min computed: sum(q*a)*d - 8d*sum(a), and the
 * activation sum is already stored for q4_1's M term. No new unpack.
 *
 * q4_k is the exception, and deliberately: it is ggml's `block_q4_K` copied
 * whole, 144 bytes per 256 weights,
 *
 *   [0..1]    fp16 d      super-scale
 *   [2..3]    fp16 dmin   super-min
 *   [4..15]   scales[12]  eight 6-bit scales and eight 6-bit mins, packed
 *   [16..143] qs[128]     group j (32 bytes) is sub-block 2j in the low
 *                         nibbles and 2j+1 in the high, both in true k order
 *
 * value(s,k) = d*sc[s] * q - dmin*m[s], for sub-block s of 32 and index k.
 * 144 = 16*9, so an array of them is 16-byte aligned block by block and every
 * block's quant run starts on a 16-byte boundary - there is nothing to move,
 * so the converter copies a Q4_K tensor instead of unpacking its eight 6-bit
 * scales into eight fp16 ones. That is 4.5 bits a weight against q4_1's 5.0,
 * and it is what the type is *for*: the repack's fp16 rounding costs no
 * measurable quality (paired nll over 2048 positions puts the two
 * indistinguishable, t 0.95), it costs 11% of the bytes. The price is that
 * cols must be a multiple of 256; llama.cpp cannot produce a Q4_K tensor
 * whose row is not, so no real file fails this.
 * backend/neon-dp/CLIMB.md has the measurement.
 *
 * q6_k is the same idea one step wider: ggml's `block_q6_K`, 210 bytes per
 * 256 weights,
 *
 *   [0..127]   ql[128]     the low nibble of every weight
 *   [128..191] qh[64]      two more bits each, four weights to a byte
 *   [192..207] scales[16]  int8, one per SIXTEEN weights
 *   [208..209] fp16 d      super-scale
 *
 * value(i) = d * scales[i/16] * (q6(i) - 32), six bits from a nibble of ql
 * and two bits of qh. 210 is NOT a multiple of 16, so unlike q4_k the blocks
 * are only 2-byte aligned - that was measured rather than assumed, and it
 * costs nothing: a loads-only walk of this layout reaches 13.22-13.32 GB/s at
 * every width the fleet uses, which is this board's two-reader membw. It
 * replaces q6_k -> q8_0, which spends 8.5 bits to carry 6.5625 and re-rounds
 * on the way (the two 16-weight scales of a 32-block collapse into one).
 */
#define PN_QK 32
#define PN_QK_K   256   /* weights in a q4_k or q6_k super-block */
#define PN_Q4K_BB 144   /* bytes in a q4_k one */
#define PN_Q6K_BB 210   /* bytes in a q6_k one */

static inline uint32_t pn_nblocks(uint32_t cols) { return cols / PN_QK; }
static inline uint32_t pn_q8_qoff(uint32_t cols) { return (2u * pn_nblocks(cols) + 15u) & ~15u; }
static inline uint32_t pn_q4_qoff(uint32_t cols) { return (4u * pn_nblocks(cols) + 15u) & ~15u; }
/* q4_0 carries one fp16 per block, as q8_0 does, so its quant run starts at
 * the same offset; the name exists so a kernel says which layout it means. */
static inline uint32_t pn_q40_qoff(uint32_t cols) { return pn_q8_qoff(cols); }
static inline uint32_t pn_nsuper(uint32_t cols) { return cols / PN_QK_K; }

/* ggml's get_scale_min_k4: the eight 6-bit scales and eight 6-bit mins out of
 * `scales[12]`. Bytes 0..3 carry scales 0..3 and bytes 4..7 mins 0..3 in
 * their low six bits; bytes 8..11 carry the low nibbles of scales 4..7 and
 * mins 4..7, and the high two bits of bytes 0..7 carry their top bits. Every
 * backend and tools/pinfer_tools/quant.py agree with this function. */
static inline void pn_q4k_scale_min(const unsigned char *sc, int j,
                                    int *d, int *m) {
    if (j < 4) { *d = sc[j] & 63; *m = sc[j + 4] & 63; }
    else {
        *d = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
        *m = (sc[j + 4] >> 4)   | ((sc[j    ] >> 6) << 4);
    }
}

/* ggml's dequantize_row_q6_K, one weight at a time: super-block `sb`, index
 * `i` in 0..255. Six bits out of ql and qh, biased by -32; the scale of
 * output i is simply scales[i/16]. The four outputs that share a qh byte are
 * i, i+32, i+64, i+96 within a 128-weight half. */
static inline int pn_q6k_quant(const unsigned char *blk, int i) {
    int half = i >> 7, l = (i >> 5) & 3, o = i & 31;   /* i = 128*half+32*l+o */
    const unsigned char *ql = blk + 64 * half, *qh = blk + 128 + 32 * half;
    int lo = (l & 1) ? ql[o + 32] : ql[o];
    lo = (l < 2) ? (lo & 0x0F) : (lo >> 4);
    return (lo | (((qh[o] >> (2 * l)) & 3) << 4)) - 32;
}

static inline size_t pn_row_bytes(uint32_t type, uint32_t cols) {
    uint32_t nb = pn_nblocks(cols);
    switch (type) {
    case PN_F32:  return (size_t)cols * 4;
    case PN_Q8_0: return pn_q8_qoff(cols) + (size_t)nb * PN_QK;
    case PN_Q4_1: return pn_q4_qoff(cols) + (size_t)nb * (PN_QK / 2);
    case PN_Q4_0: return pn_q40_qoff(cols) + (size_t)nb * (PN_QK / 2);
    case PN_Q4_K: return (size_t)pn_nsuper(cols) * PN_Q4K_BB;
    case PN_Q6_K: return (size_t)pn_nsuper(cols) * PN_Q6K_BB;
    default:      return 0;
    }
}

static inline const char *pn_type_name(uint32_t type) {
    switch (type) {
    case PN_F32:  return "f32";
    case PN_BF16: return "bf16";
    case PN_Q8_0: return "q8_0";
    case PN_Q4_1: return "q4_1";
    case PN_Q4_0: return "q4_0";
    case PN_Q4_K: return "q4_k";
    case PN_Q6_K: return "q6_k";
    default:      return "?";
    }
}

/* ---------------------------------------------------------------- header -- */

typedef struct {
    uint32_t magic, version;
    char     arch[32];          /* "llama", "spark", "lfm2", ... */
    char     name[64];          /* human-readable model name */
    uint32_t n_params, n_tensors;
    uint64_t params_off, tensors_off;   /* absolute file offsets */
    uint64_t tok_off, tok_size;         /* tokenizer blob */
    uint64_t data_off;                  /* tensor payload; desc offsets are relative to it */
    uint32_t weight_type;               /* PN_* used for the big matrices */
    uint32_t quant_source;              /* PN_SRC_* */
    uint8_t  digest[32];                /* SHA-256 of the tensor payload; adapters check it */
    /* Free-form metadata: license, credit, source repo, whatever a family
     * needs said about a file. A table of NUL-terminated key, value pairs;
     * neither the engine nor the arithmetic reads it. Both fields are zero in
     * a file written before it existed, which is the same as an empty table,
     * so the version did not move. */
    uint64_t meta_off, meta_size;
    uint8_t  _pad[256 - 4 - 4 - 32 - 64 - 8 - 40 - 8 - 32 - 16];
} pn_header;

enum { PN_PARAM_U32 = 0, PN_PARAM_I32 = 1, PN_PARAM_F32 = 2 };

/* `l<N>.kind`: what a layer is, numbered once across every arch so that a
 * family can mix the kinds it needs without renumbering another's. */
enum { PN_KIND_ATTN = 0, PN_KIND_SLIDING = 1, PN_KIND_CONV = 2, PN_KIND_LINEAR = 3 };

typedef struct {
    char     key[32];
    uint32_t kind;
    union { uint32_t u; int32_t i; float f; } v;
} pn_param;

typedef struct {
    char     name[64];
    uint32_t type;
    uint32_t n_dims;
    uint64_t dims[4];    /* dims[0] = rows, dims[1] = cols for a matrix */
    uint64_t offset;     /* relative to header.data_off; 64-byte aligned */
    uint64_t nbytes;
} pn_tensor_desc;

/* Validate every byte-derived extent before the loader forms a pointer into
 * the mapping.  This includes the tokenizer's nested tables and every tensor
 * payload.  `why` receives a short reason and the function returns 0 on a
 * malformed file; a valid file returns 1. */
int pn_pnf_validate(const void *file, size_t size, char *why, size_t why_size);

/* Parameter keys. Every arch reads the common set; the rest are per arch and
 * the arch module dies on a missing one.
 *
 *   common:  n_layers hidden vocab max_seq_len rms_eps tie_embeddings
 *            tok.pretok tok.chat tok.bos tok.n_eos tok.eos0..tok.eos3
 *            [tok.ignore_merges]
 *   llama:   n_heads n_kv_heads head_dim intermediate rope_theta [qk_norm]
 *            [nope_interval] [norm_groups]
 *            [sliding_window rope_theta_sliding l<N>.kind]   (Aion: 0 full, 1 sliding)
 *   rope:    [rope_scale rope_factor ... rope_truncate]   (SPEC.md)
 *            [rope_scale_full_only]   (the scaling is the full layers' alone)
 *   spark:   n_heads n_kv_heads head_dim intermediate sliding_window
 *            rope_theta_full rope_theta_sliding rotary_full rotary_sliding
 *            l<N>.kind   (0 full attention, 1 sliding)
 *   lfm2:    n_heads n_kv_heads head_dim intermediate rope_theta conv_width
 *            [rope_dim] [attn_gate] [sandwich_norm]
 *            [sliding_window rope_theta_sliding]   (where a layer is sliding)
 *            l<N>.kind   (0 attention, 1 sliding attention (LFM3), 2 short conv)
 *   qwen35:  n_heads n_kv_heads head_dim intermediate rope_theta rope_dim
 *            lin_k_heads lin_v_heads lin_k_dim lin_v_dim conv_width
 *            l<N>.kind   (0 attention, 3 gated-delta linear attention)
 *   cohere:  n_heads n_kv_heads head_dim intermediate sliding_window
 *            rope_theta_sliding
 *            l<N>.kind   (0 full attention with no rope, 1 sliding)
 *   images:  [image.pad image.start image.end] [image.deep]
 *            [rope_mrope_t rope_mrope_h rope_mrope_w rope_mrope_interleaved]
 *
 * Canonical tensor names:
 *   embedding [vocab, hidden]   final_norm [hidden]   lm_head [vocab, hidden]
 *   l<N>.attn_norm  l<N>.wq  l<N>.wk  l<N>.wv  l<N>.wo   (llama, spark full/sliding, lfm2 attn)
 *   l<N>.ffn_norm   l<N>.w_gate  l<N>.w_up  l<N>.w_down       (cohere: one attn_norm, no ffn_norm)
 *   l<N>.q_norm  l<N>.k_norm                             (qk-norm variants)
 *   l<N>.gate                                            (spark per-head output gate; lfm2 attn_gate)
 *   l<N>.post_attn_norm  l<N>.post_ffn_norm              (lfm2 sandwich_norm)
 *   l<N>.conv_in  l<N>.conv_w  l<N>.conv_out             (lfm2 short conv)
 *   l<N>.attn_gate [n_heads*head_dim, hidden]            (qwen35 per-channel output gate)
 *   l<N>.lin_qkv [2*lin_k_heads*lin_k_dim + lin_v_heads*lin_v_dim, hidden]
 *   l<N>.lin_z [lin_v_heads*lin_v_dim, hidden]           (qwen35 linear attention)
 *   l<N>.lin_b  l<N>.lin_a  [lin_v_heads, hidden] f32
 *   l<N>.conv_w [conv_dim, conv_width] f32
 *   l<N>.lin_A  l<N>.lin_dt  [lin_v_heads] f32
 *   l<N>.lin_norm [lin_v_dim] f32   l<N>.lin_out [hidden, lin_v_heads*lin_v_dim]
 *
 * Two things the converter does to a qwen35 checkpoint that the engine then
 * does not have to know about, because both are a property of the weights and
 * not of the arithmetic:
 *
 *   - every zero-centered RMSNorm gets its 1 folded in. The model multiplies by
 *     `1 + w` with `w` zero-initialized, for attn_norm, ffn_norm, final_norm,
 *     q_norm and k_norm. `lin_norm` is a different class - ones-initialized -
 *     and is the one norm that must *not* be touched.
 *   - `lin_A` holds `-exp(A_log)`, not `A_log`, so the decay is one multiply.
 *
 * And one it does to the shapes: the checkpoint's `q_proj` is
 * [n_heads*head_dim*2, hidden] with q and the output gate interleaved per head
 * ([h0 q | h0 gate | h1 q | ...]); it is split into `wq` and `attn_gate`, which
 * keeps the engine's matmul an ordinary one. ggml-org's GGUF has already
 * folded the norms and A_log and has *not* split q_proj, so the GGUF path
 * applies the split and nothing else.
 */

/* ------------------------------------------------------------- fp16 ------ */
/*
 * Portable fp16 <-> fp32, including subnormals, round-to-nearest-even. Every
 * backend may substitute the hardware instruction, but this is the version
 * that tests/fp16check.c checks by name, because an exponent that is off by
 * one is wrong only for subnormals and a converter that stores a scale as one
 * makes a whole tensor come out at half amplitude.
 */
static inline float pn_f16_to_f32_portable(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) & 1, e = (uint32_t)(h >> 10) & 0x1F,
             m = (uint32_t)h & 0x3FF, out;
    if (e == 0) {
        if (m == 0) out = s << 31;
        else {
            int shift = 0;
            while (!(m & 0x400)) { m <<= 1; shift++; }
            m &= 0x3FF;
            out = (s << 31) | ((uint32_t)(127 - 14 - shift) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = (s << 31) | 0x7F800000u | (m << 13) | (m ? 0x00400000u : 0u);
    } else {
        out = (s << 31) | ((e + 112) << 23) | (m << 13);
    }
    float f; memcpy(&f, &out, 4); return f;
}

static inline uint16_t pn_f32_to_f16_portable(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000;
    int32_t  e = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFF;
    if (((x >> 23) & 0xFF) == 0xFF)
        return (uint16_t)(s | 0x7C00 | (m ? 0x200 : 0));
    if (e >= 31) return (uint16_t)(s | 0x7C00);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half = 1u << (shift - 1);
        uint32_t r = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return (uint16_t)(s | r);
    }
    uint32_t half = 1u << 12;
    uint32_t r = m + half - 1 + ((m >> 13) & 1);
    if (r & 0x800000) { r = 0; e++; if (e >= 31) return (uint16_t)(s | 0x7C00); }
    return (uint16_t)(s | ((uint32_t)e << 10) | (r >> 13));
}

/* ------------------------------------------------- adapters: .pnv, .pna -- */
/*
 * Steering vector file, 128-byte header:
 *   [pnv_header] [pnv_entry * n_entries] ... pad to 64 ... [f32[hidden] * n]
 * `data_off` is an absolute file offset and is 64-byte aligned. The vectors
 * are in entry order, `hidden` floats each, contiguous: entry i's vector
 * starts at data_off + i * hidden * 4.
 *
 * A vector is added to the residual stream after layer `layer`'s FFN residual
 * add, which is HuggingFace's output_hidden_states[layer + 1]:
 *   x[t] += ctx_scale * entry.scale * v      for every token of the chunk.
 * `model` is informational; `hidden` and `n_layers` must match the .pnf.
 */
#define PNV_MAGIC 0x01564e50u   /* "PNV\1" */

typedef struct {
    uint32_t magic, version;
    char     model[64];
    uint32_t hidden, n_layers, n_entries, _rsv;
    uint64_t data_off;
    uint8_t  _pad[128 - 4 - 4 - 64 - 16 - 8];
} pnv_header;

typedef struct { uint32_t layer; float scale; } pnv_entry;

/*
 * LoRA adapter file, 192-byte header:
 *   [pna_header] [pna_target * n_targets] ... pad to 64 ... [data, each 64-aligned]
 * `data_off` is an absolute file offset; a target's off_a and off_b are
 * relative to it, each 64-byte aligned, A written before B.
 *
 * For target W [rows, cols]: A is [rank, cols] and B is [rows, rank_pad],
 * both in the quantized row layout above, both of the target's `type`
 * (PN_Q8_0 by default, PN_F32 allowed). rank_pad rounds rank up to a multiple
 * of PN_QK so B's rows are whole blocks; B's padding columns are zero, so the
 * pad contributes nothing whatever the kernel does with it. Shapes are not
 * stored: they follow from `rank` and the base tensor the name binds to. At
 * runtime
 *   y += (alpha / rank) * B (A x)
 * after the base matmul, with the same gemm kernels the base uses.
 */
#define PNA_MAGIC 0x01414e50u   /* "PNA\1" */

typedef struct {
    uint32_t magic, version;
    char     model[64];
    uint8_t  base_digest[32];   /* must equal pn_header.digest of the base */
    uint32_t rank, rank_pad;
    float    alpha;
    uint32_t n_targets;
    uint64_t data_off;
    uint8_t  _pad[192 - 4 - 4 - 64 - 32 - 16 - 8];
} pna_header;

typedef struct {
    char     name[64];      /* canonical tensor name of the target */
    uint32_t type;          /* PN_Q8_0 or PN_F32 */
    uint32_t _pad;
    uint64_t off_a, off_b;  /* relative to data_off, 64-byte aligned */
} pna_target;

/* The layouts above are the contract tools/pinfer_tools/pnf.py mirrors, so a
 * compiler that inserted a byte of padding would be a silent format change.
 * pnv_header carried exactly that bug - a u64 after three u32 - until the
 * explicit _rsv word above; these catch the next one at compile time. */
_Static_assert(sizeof(pn_header) == 256, "pn_header must be 256 bytes");
_Static_assert(sizeof(pn_param) == 40, "pn_param must be 40 bytes");
_Static_assert(sizeof(pn_tensor_desc) == 120, "pn_tensor_desc must be 120 bytes");
_Static_assert(sizeof(pnv_header) == 128, "pnv_header must be 128 bytes");
_Static_assert(sizeof(pnv_entry) == 8, "pnv_entry must be 8 bytes");
_Static_assert(sizeof(pna_header) == 192, "pna_header must be 192 bytes");
_Static_assert(sizeof(pna_target) == 88, "pna_target must be 88 bytes");

#endif /* PNF_H */
