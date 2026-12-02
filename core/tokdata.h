/* Binary layout of the tokenizer blob embedded in a .pnf file.
 *
 * The converter does the awkward work up front: every ordinary vocab entry is
 * mapped out of the GPT-2 byte-level alphabet back into the raw bytes it
 * stands for, and every merge rule is resolved from a string pair into a
 * (left_id, right_id) -> merged_id triple. The runtime therefore does BPE over
 * plain byte strings and integer ids, with no unicode round trip and no
 * string hashing in the merge loop.
 *
 * Which pre-tokenizer to run, which chat template, and which ids stop a turn
 * are params in the .pnf table (tok.pretok, tok.chat, tok.bos, tok.eos*),
 * not fields here, so this blob is exactly the vocabulary and the merges. */
#ifndef PN_TOKDATA_H
#define PN_TOKDATA_H

#include <stdint.h>

#define PN_TOK_MAGIC 0x4b4f5473u  /* "sTOK" */

/* per-token flags */
#define PN_TF_ADDED   1u   /* literal added/special token, matched before BPE */
#define PN_TF_SPECIAL 2u   /* "special": scaffolding, not content */
#define PN_TF_BYTE    4u   /* a byte-fallback token (<0xHH>): its one pool byte is
                            * the byte it stands for, and BPE never merges it */
#define PN_TF_LSTRIP  8u   /* an added token that takes the whitespace before it
                            * (tokenizers' lstrip): mmBERT's <mask> */
#define PN_TF_RSTRIP 16u   /* ... and one that takes the whitespace after it */

typedef struct {
    uint32_t magic;
    uint32_t n_vocab;
    uint32_t n_merges;
    uint32_t n_added;
    uint64_t off_offsets;   /* u32[n_vocab+1] into the string pool           */
    uint64_t off_flags;     /* u8[n_vocab]                                   */
    uint64_t off_merges;    /* pn_merge[n_merges], ordered by rank           */
    uint64_t off_added;     /* u32[n_added]: ids of added tokens, longest first */
    uint64_t off_strings;   /* the pool                                      */
    uint64_t strings_size;
} pn_tok_hdr;

typedef struct { uint32_t a, b, ab; } pn_merge;

/* pre-tokenizer flavors (param tok.pretok) */
enum {
    PN_PRETOK_LLAMA3 = 0,   /* Split(\p{N}{1,3}) + the llama-3 alternation     (MiniCPM5, Llama-3, SmolLM) */
    PN_PRETOK_SPARK  = 1,   /* the 4-stage variant with per-digit splitting    (Spark-X2.5) */
    PN_PRETOK_LFM2   = 2,   /* as recorded by the LFM2 tokenizer.json          */
    PN_PRETOK_GPT2   = 3,   /* Digits(individual) + the GPT-2 alternation      (SmolLM2) */
    PN_PRETOK_QWEN35 = 4,   /* the llama-3 alternation with marks and single digits (Qwen3.5) */
    PN_PRETOK_GRANITE42 = 5,/* the GPT-2 alternation alone, no digit Split      (Granite 4.2) */
    PN_PRETOK_K2     = 6,   /* LFM2's digits and symbols, marks and joiners in the word, NFC (K2-Horizon) */
    PN_PRETOK_QWEN2  = 7,   /* the llama-3 alternation with single digits and no marks, NFC (Qwen2/Qwen3) */
    PN_PRETOK_GEMMA  = 8,   /* no pre-tokenizer: character-level BPE with byte fallback (Gemma 4) */
    PN_PRETOK_COHERE = 9,   /* Split(\d{1,3}) in threes from a number's end, then o200k's cased alternation (North) */
    PN_PRETOK_METASPACE = 10,/* Gemma's BPE behind Metaspace: a leading U+2581 per piece, split before each (mmBERT) */
    PN_PRETOK_O200K  = 11,  /* o200k's cased alternation alone, \p{N}{1,3} inside it (Aion) */
    PN_PRETOK_COUNT
};

/* chat templates (param tok.chat) */
enum {
    PN_CHAT_CHATML_THINK = 0,   /* <s> + ChatML with a <think> block           (MiniCPM5) */
    PN_CHAT_SPARK        = 1,   /* Spark-X2.5 */
    PN_CHAT_CHATML       = 2,   /* plain ChatML, no bos                        (SmolLM2, Qwen) */
    PN_CHAT_LFM2         = 3,   /* LFM2: <|startoftext|> + ChatML */
    PN_CHAT_LLAMA3       = 4,   /* <|start_header_id|> style */
    PN_CHAT_QWEN35       = 5,   /* ChatML, no default system, a <think> prefix  (Qwen3.5) */
    PN_CHAT_GRANITE      = 6,   /* <|start_of_role|>, a default system turn     (Granite 4.0/4.1) */
    PN_CHAT_GRANITE42    = 7,   /* ChatML, an always-present system turn, <think></think> (Granite 4.2) */
    PN_CHAT_CHATML_THINK_ALL = 8, /* chatml+think, every past assistant turn keeps its block (MiniCPM5-2B) */
    PN_CHAT_LFM2_THINK   = 9,   /* lfm2 whose generation prompt opens <think>; always reasons (LFM2.5-2.6B) */
    PN_CHAT_SMOLLM3      = 10,  /* ChatML, an unclosed metadata system turn, /think or /no_think (SmolLM3) */
    PN_CHAT_K2           = 11,  /* bos + ChatML spelled <|ifm|im_start|>, always opens <ifm|think> (K2-Horizon 3.7B) */
    PN_CHAT_K2_NOBOS     = 12,  /* the same, without the opening bos          (K2-Horizon 0.9B) */
    PN_CHAT_MIMO         = 13,  /* ChatML, no newline between turns, <think>..</think> on every assistant turn (MiMo-V2.6 distill of Qwen3.5-9B) */
    PN_CHAT_GEMMA4       = 14,  /* <bos>, <|turn>role ... <turn|>, <|think|> in the system turn, a <|channel>thought block (Gemma 4) */
    PN_CHAT_SPARK26      = 15,  /* spark with a thinking_effort line, compact tools JSON (Spark-X2.6) */
    PN_CHAT_GEMMA4_BOLT  = 16,  /* gemma4 with a model turn's text ahead of its tool calls (Nemotron 3.5 Bolt) */
    PN_CHAT_COHERE       = 17,  /* <BOS_TOKEN>, <|START_OF_TURN_TOKEN|><|USER_TOKEN|> ... <|END_OF_TURN_TOKEN|> (North) */
    PN_CHAT_LFM3         = 18,  /* <|startoftext|> + ChatML, a <think> block on every turn after the last question, tools in <tools> (LFM3) */
    PN_CHAT_AION         = 19,  /* <|system|> identity, cutoff and date, <|user|> ... <|end|> with nothing between turns (Aion) */
    PN_CHAT_LING3        = 20,  /* <role>SYSTEM</role>..<|role_end|>, HUMAN, ASSISTANT, a thinking switch (Ling 3.0) */
    PN_CHAT_LFM2_REASON  = 21,  /* lfm2 whose model opens its own <think>; always reasons, plain arguments (LFM2.5-8B-A1B) */
    PN_CHAT_COUNT
};

#endif
