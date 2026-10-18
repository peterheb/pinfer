"""LFM2 / LFM2.5: what the converter needs to know about this architecture.

Two sources produce the same .pnf: the bf16 checkpoint, which the converter
quantizes itself, and Liquid's own GGUF, whose integers are carried across
untouched (the QAD-Q4_0 build was distilled *at* four bits, so requantizing it
from a dequantized copy would throw away the thing that makes it good).

Both sources are described here as a list of entries - canonical name, source
name, and the role that decides the weight type - plus the parameter table.
Nothing in this file reads or writes bytes; convert.py does that.

One thing that is *not* here, deliberately: a q/k row permutation. Llama-arch
GGUFs interleave the rotary lanes because llama.cpp's NORM rope wants pairs;
LFM2 is registered with NEOX rope and its rows are stored exactly as
transformers holds them, so both sources load with no reordering at all.
"""
from __future__ import annotations

# Roles, which decide the weight type of an entry.
MATRIX = "matrix"     # the 2-D weights: follow the requested --type
EMBED = "embed"       # the embedding: follow the source (Q6_K repacks to q8_0)
F32 = "f32"           # norms and the conv taps: always full width

# l<N>.kind, as core/pnf.h numbers them.
KIND_ATTN, KIND_CONV = 0, 2

PRETOK_LFM2 = 2       # tokdata.h PN_PRETOK_LFM2
CHAT_LFM2 = 3         # tokdata.h PN_CHAT_LFM2
CHAT_LFM2_THINK = 9   # tokdata.h PN_CHAT_LFM2_THINK


def chat_id(template):
    """LFM2.5-2.6B always reasons: its Jinja ends the generation prompt with
    an opened <think>, which is the one line that tells the two apart."""
    if template and "<|im_start|>assistant\n<think>" in template.replace("\\n", "\n"):
        return CHAT_LFM2_THINK
    return CHAT_LFM2

# The chat template writes the bos itself, so the tokenizer must not add a
# second one; tok.bos still records it for the raw completion path. A turn ends
# at <|im_end|>, but the base model was trained to end a document at
# <|endoftext|> and will use it, so both stop generation.
BOS_NAME = "<|startoftext|>"
EOS_NAMES = ("<|im_end|>", "<|endoftext|>")


class Entry:
    """One tensor: source name, canonical name, shape, and the role that
    decides its weight type. `shape` is (rows, cols) the way pinfer stores it,
    which for every tensor here is also the way both sources store it."""

    __slots__ = ("name", "src", "role", "shape", "reshape")

    def __init__(self, name, src, role, shape, reshape=None):
        self.name, self.src, self.role = name, src, role
        self.shape, self.reshape = shape, reshape

    def __repr__(self):
        return "Entry(%s <- %s, %s, %r)" % (self.name, self.src, self.role, self.shape)


class Plan:
    __slots__ = ("arch", "params", "entries", "vocab", "n_layers")

    def __init__(self, params, entries, vocab, n_layers):
        self.arch = "lfm2"
        self.params, self.entries = params, entries
        self.vocab, self.n_layers = vocab, n_layers

    def by_name(self):
        return {e.name: e for e in self.entries}


def _u32(d, k, v):
    d[k] = int(v)


# ---------------------------------------------------------------- geometry --

def adjusted_ff_dim(cfg):
    """The config records the width before the block adjustment; the model uses
    the adjusted one, and getting this wrong is a silent shape error."""
    n = cfg.get("intermediate_size", cfg.get("block_ff_dim"))
    if cfg.get("block_auto_adjust_ff_dim"):
        n = int(2 * n / 3)
        mult = cfg.get("block_ffn_dim_multiplier")
        if mult is not None:
            n = int(mult * n)
            m = cfg["block_multiple_of"]
            n = m * ((n + m - 1) // m)
    return int(n)


def hf_kinds(cfg):
    """Two spellings in the wild: a list of strings, or a set of indices."""
    n = cfg["num_hidden_layers"]
    if "layer_types" in cfg:
        return [KIND_ATTN if t == "full_attention" else KIND_CONV
                for t in cfg["layer_types"]]
    attn = set(cfg["full_attn_idxs"])
    return [KIND_ATTN if i in attn else KIND_CONV for i in range(n)]


def hf_rope_theta(cfg):
    rp = cfg.get("rope_parameters") or {}
    return float(rp.get("rope_theta", cfg.get("rope_theta", 1e6)))


def real_vocab(token_types=None, tokenizer_json=None):
    """The embedding is padded to 65536; only the tokenizer's own tokens were
    trained, and the rows past them must never reach the softmax."""
    if token_types is not None:
        GGUF_UNUSED = 5
        n = len(token_types)
        while n > 0 and int(token_types[n - 1]) == GGUF_UNUSED:
            n -= 1
        return n
    v = len(tokenizer_json["model"]["vocab"])
    for a in tokenizer_json.get("added_tokens", ()):
        v = max(v, int(a["id"]) + 1)
    return v


# ------------------------------------------------------------ name tables --

# The two sources differ only in spelling; the structure below is shared. Two
# spellings are worth pointing at: the operator norm keeps the attention name
# on conv layers as well, because it is the norm in that position of the block
# and not the norm of any particular operator; and LFM2's final norm is filed
# under the embedding in a GGUF (`token_embd_norm`), not under `output_norm`,
# which is the one name a careless mapping gets wrong without any error.
_HF_NAMES = {
    "prefix": "model.layers.%d.",
    "embedding": "model.embed_tokens.weight",
    "final_norm": "model.embedding_norm.weight",
    "attn_norm": "operator_norm.weight",
    "wq": "self_attn.q_proj.weight", "wk": "self_attn.k_proj.weight",
    "wv": "self_attn.v_proj.weight", "wo": "self_attn.out_proj.weight",
    "q_norm": "self_attn.q_layernorm.weight", "k_norm": "self_attn.k_layernorm.weight",
    "conv_in": "conv.in_proj.weight", "conv_w": "conv.conv.weight",
    "conv_out": "conv.out_proj.weight",
    "ffn_norm": "ffn_norm.weight", "w_gate": "feed_forward.w1.weight",
    "w_up": "feed_forward.w3.weight", "w_down": "feed_forward.w2.weight",
    # nn.Conv1d holds the taps as [channels, 1, width]; the middle axis is the
    # input-channel count, which is one per group.
    "conv_w_3d": True,
}

_GGUF_NAMES = {
    "prefix": "blk.%d.",
    "embedding": "token_embd.weight",
    "final_norm": "token_embd_norm.weight",
    "attn_norm": "attn_norm.weight",
    "wq": "attn_q.weight", "wk": "attn_k.weight",
    "wv": "attn_v.weight", "wo": "attn_output.weight",
    "q_norm": "attn_q_norm.weight", "k_norm": "attn_k_norm.weight",
    "conv_in": "shortconv.in_proj.weight", "conv_w": "shortconv.conv.weight",
    "conv_out": "shortconv.out_proj.weight",
    "ffn_norm": "ffn_norm.weight", "w_gate": "ffn_gate.weight",
    "w_up": "ffn_up.weight", "w_down": "ffn_down.weight",
    # ggml dims run fastest-varying first, so (3, channels) is read as the
    # [channels, 3] the engine wants and needs no reshape.
    "conv_w_3d": False,
}


def _entries(N, kinds, hidden, n_heads, n_kv_heads, head_dim, inter, padded, width):
    q_dim, kv_dim = n_heads * head_dim, n_kv_heads * head_dim
    e = [Entry("embedding", N["embedding"], EMBED, (padded, hidden)),
         Entry("final_norm", N["final_norm"], F32, (1, hidden))]
    for l, kind in enumerate(kinds):
        b = N["prefix"] % l
        e.append(Entry("l%d.attn_norm" % l, b + N["attn_norm"], F32, (1, hidden)))
        if kind == KIND_ATTN:
            e += [Entry("l%d.wq" % l, b + N["wq"], MATRIX, (q_dim, hidden)),
                  Entry("l%d.wk" % l, b + N["wk"], MATRIX, (kv_dim, hidden)),
                  Entry("l%d.wv" % l, b + N["wv"], MATRIX, (kv_dim, hidden)),
                  Entry("l%d.wo" % l, b + N["wo"], MATRIX, (hidden, q_dim)),
                  Entry("l%d.q_norm" % l, b + N["q_norm"], F32, (1, head_dim)),
                  Entry("l%d.k_norm" % l, b + N["k_norm"], F32, (1, head_dim))]
        else:
            e += [Entry("l%d.conv_in" % l, b + N["conv_in"], MATRIX, (3 * hidden, hidden)),
                  Entry("l%d.conv_w" % l, b + N["conv_w"], F32, (hidden, width),
                        reshape=(hidden, width) if N["conv_w_3d"] else None),
                  Entry("l%d.conv_out" % l, b + N["conv_out"], MATRIX, (hidden, hidden))]
        e += [Entry("l%d.ffn_norm" % l, b + N["ffn_norm"], F32, (1, hidden)),
              Entry("l%d.w_gate" % l, b + N["w_gate"], MATRIX, (inter, hidden)),
              Entry("l%d.w_up" % l, b + N["w_up"], MATRIX, (inter, hidden)),
              Entry("l%d.w_down" % l, b + N["w_down"], MATRIX, (hidden, inter))]
    return e


# ------------------------------------------------------------ safetensors --

def plan_hf(cfg, vocab, prefix="model."):
    """cfg is the parsed config.json (an LFM2.5-VL checkpoint's text_config);
    vocab is real_vocab()'s answer. `prefix` is where the text model's
    tensors are filed: model.language_model. in an LFM2.5-VL checkpoint."""
    n_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    head_dim = int(cfg.get("head_dim") or hidden // n_heads)
    kinds = hf_kinds(cfg)

    p = {}
    _u32(p, "n_layers", n_layers)
    _u32(p, "hidden", hidden)
    _u32(p, "vocab", vocab)
    _u32(p, "max_seq_len", cfg.get("max_position_embeddings", 128000))
    p["rms_eps"] = float(cfg.get("norm_eps", cfg.get("block_norm_eps", 1e-5)))
    _u32(p, "tie_embeddings",
         1 if cfg.get("tie_embedding", cfg.get("tie_word_embeddings", True)) else 0)
    _u32(p, "n_heads", n_heads)
    _u32(p, "n_kv_heads", cfg["num_key_value_heads"])
    _u32(p, "head_dim", head_dim)
    _u32(p, "intermediate", adjusted_ff_dim(cfg))
    p["rope_theta"] = hf_rope_theta(cfg)
    _u32(p, "conv_width", cfg.get("conv_L_cache", 3))
    for l, k in enumerate(kinds):
        _u32(p, "l%d.kind" % l, k)

    names = {k: v.replace("model.", prefix, 1) if isinstance(v, str) and v.startswith("model.")
             else v for k, v in _HF_NAMES.items()}
    e = _entries(names, kinds, hidden, n_heads, int(p["n_kv_heads"]), head_dim,
                 int(p["intermediate"]), int(cfg["vocab_size"]),
                 int(p["conv_width"]))
    return Plan(p, e, vocab, n_layers)


# ------------------------------------------------------------------- gguf --

def gguf_kinds(g):
    """head_count_kv is an array here, one entry per layer, and a conv layer
    is the one with no kv heads at all."""
    kv = g.kv["lfm2.attention.head_count_kv"]
    return [KIND_ATTN if int(x) else KIND_CONV for x in kv]


def plan_gguf(g, vocab):
    n_layers = int(g.kv["lfm2.block_count"])
    hidden = int(g.kv["lfm2.embedding_length"])
    n_heads = int(g.kv["lfm2.attention.head_count"])
    kinds = gguf_kinds(g)
    kv_heads = [int(x) for x in g.kv["lfm2.attention.head_count_kv"]]
    n_kv_heads = max(kv_heads)
    head_dim = int(g.kv.get("lfm2.attention.key_length") or hidden // n_heads)

    p = {}
    _u32(p, "n_layers", n_layers)
    _u32(p, "hidden", hidden)
    _u32(p, "vocab", vocab)
    _u32(p, "max_seq_len", g.kv.get("lfm2.context_length", 128000))
    p["rms_eps"] = float(g.kv["lfm2.attention.layer_norm_rms_epsilon"])
    _u32(p, "tie_embeddings", 0 if "output.weight" in g.by_name else 1)
    _u32(p, "n_heads", n_heads)
    _u32(p, "n_kv_heads", n_kv_heads)
    _u32(p, "head_dim", head_dim)
    _u32(p, "intermediate", g.kv["lfm2.feed_forward_length"])
    p["rope_theta"] = float(g.kv["lfm2.rope.freq_base"])
    _u32(p, "conv_width", g.kv.get("lfm2.shortconv.l_cache", 3))
    for l, k in enumerate(kinds):
        _u32(p, "l%d.kind" % l, k)

    e = _entries(_GGUF_NAMES, kinds, hidden, n_heads, n_kv_heads, head_dim,
                 int(p["intermediate"]), int(g.kv["lfm2.vocab_size"]),
                 int(p["conv_width"]))
    if "output.weight" in g.by_name:
        e.append(Entry("lm_head", "output.weight", EMBED,
                       (int(g.kv["lfm2.vocab_size"]), hidden)))
    return Plan(p, e, vocab, n_layers)


def token_ids(id_str, names):
    """Resolve special tokens by name, because their ids differ between sizes
    far more often than their spellings do."""
    index = {s: i for i, s in enumerate(id_str) if s}
    return [index[n] for n in names if n in index]
