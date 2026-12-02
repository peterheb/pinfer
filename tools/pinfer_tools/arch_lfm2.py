"""LFM2 / LFM2.5 / LFM3: what the converter needs to know about this
architecture.

Two sources produce the same .pnf: the bf16 checkpoint, which the converter
quantizes itself, and Liquid's own GGUF, whose integers are carried across
untouched (the QAD-Q4_0 build was distilled *at* four bits, so requantizing it
from a dequantized copy would throw away the thing that makes it good).

Both sources are described here as a list of entries - canonical name, source
name, and the role that decides the weight type - plus the parameter table.
Nothing in this file reads or writes bytes; convert.py does that.

One thing that is *not* here, deliberately: a GGUF's q/k row permutation.
Llama-arch GGUFs interleave the rotary lanes because llama.cpp's NORM rope
wants pairs; LFM2 and LFM3 are registered with NEOX rope and their rows are
stored exactly as transformers holds them, so both sources load with no
reordering for that.

LFM3 is the LFM2 block with a sliding-window attention kind, a sigmoid gate
per head, and sandwich norms (arch/lfm2.c says what each does), and one
reordering of its own, the same for both sources: its full layers rotate in
transformers' "proportional" layout, so their q and k rows and their q/k
norms take rope.proportional_lanes, and the file's rope_theta is the
checkpoint's raised to rot/head_dim (`Entry.index`, `lfm3_rope`).

LFM2-MoE (`lfm2_moe`: LFM2.5-8B-A1B, LFM2.5-24B-A2B) is the LFM2 block with
a mixture of experts for the MLP after its first `num_dense_layers` layers.
The checkpoint keeps each expert as three matrices; the engine wants them
stacked, every expert's gate rows then its up rows in one tensor and every
expert's down rows in another (core/moe.c), so those two entries are read
from many sources in order (`Entry.segs`). The router is written at f32,
and its bias beside it, which the checkpoint already keeps at f32.
"""
from __future__ import annotations

from . import rope

# Roles, which decide the weight type of an entry.
MATRIX = "matrix"     # the 2-D weights: follow the requested --type
EMBED = "embed"       # the embedding: follow the source (Q6_K repacks to q8_0)
F32 = "f32"           # norms and the conv taps: always full width

# l<N>.kind, as core/pnf.h numbers them.
KIND_ATTN, KIND_SLIDING, KIND_CONV = 0, 1, 2

PRETOK_LFM2 = 2       # tokdata.h PN_PRETOK_LFM2
CHAT_LFM2 = 3         # tokdata.h PN_CHAT_LFM2
CHAT_LFM2_THINK = 9   # tokdata.h PN_CHAT_LFM2_THINK
CHAT_LFM3 = 18        # tokdata.h PN_CHAT_LFM3
CHAT_LFM2_REASON = 21 # tokdata.h PN_CHAT_LFM2_REASON


def chat_id(template, lfm3=False, moe=False):
    """LFM3's Jinja is its own (core/chat.c, render_lfm3), and the arch says
    so before the template has to. LFM2.5-2.6B always reasons: its Jinja ends
    the generation prompt with an opened <think>, which is the one line that
    tells the two LFM2 templates apart. LFM2.5-8B-A1B always reasons too,
    opening the block itself, behind a Jinja that is LFM2.5-230M's byte for
    byte; the 230M does not reason, so the template cannot say which of the
    two a file is, and the arch does: an LFM2-MoE with that Jinja (its
    reasoning kept after the last user turn) is lfm2+reason."""
    if lfm3:
        return CHAT_LFM3
    t = (template or "").replace("\\n", "\n")
    if "<|im_start|>assistant\n<think>" in t:
        return CHAT_LFM2_THINK
    if moe and "last_user_index" in t:
        return CHAT_LFM2_REASON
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
    which for every tensor here is also the way both sources store it.
    `index`, where it is set, is the source's rows of a matrix, or lanes of a
    vector, in the order they are written: an LFM3 full layer's q and k and
    their norms (`lfm3_rope`). `segs`, where it is set, is the source
    matrices a stacked tensor's rows come from, in order, each `shape[1]`
    wide (an LFM2-MoE's experts); `src` is then the first of them."""

    __slots__ = ("name", "src", "role", "shape", "reshape", "index", "segs")

    def __init__(self, name, src, role, shape, reshape=None, index=None, segs=None):
        self.name, self.src, self.role = name, src, role
        self.shape, self.reshape, self.index = shape, reshape, index
        self.segs = segs

    def __repr__(self):
        return "Entry(%s <- %s, %s, %r)" % (self.name, self.src, self.role, self.shape)


class Plan:
    """`arch` is the engine module, arch/lfm2.c, for LFM3 as well; `lfm3`
    says which family the source was."""
    __slots__ = ("arch", "params", "entries", "vocab", "n_layers", "lfm3")

    def __init__(self, params, entries, vocab, n_layers, lfm3=False):
        self.arch = "lfm2"
        self.params, self.entries = params, entries
        self.vocab, self.n_layers = vocab, n_layers
        self.lfm3 = lfm3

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


_HF_KINDS = {"full_attention": KIND_ATTN, "sliding_attention": KIND_SLIDING,
             "conv": KIND_CONV}


def hf_kinds(cfg):
    """Two spellings in the wild: a list of strings, or a set of indices. A
    layer type with no kind here is refused, not read as a conv."""
    n = cfg["num_hidden_layers"]
    if "layer_types" in cfg:
        types = cfg["layer_types"]
        unknown = sorted(set(types) - set(_HF_KINDS))
        if unknown or len(types) != n:
            raise SystemExit("lfm2: layer_types %s for %d layers; the engine has %s"
                             % (unknown or len(types), n, sorted(_HF_KINDS)))
        return [_HF_KINDS[t] for t in types]
    attn = set(cfg["full_attn_idxs"])
    return [KIND_ATTN if i in attn else KIND_CONV for i in range(n)]


def is_lfm3(cfg):
    return (cfg.get("model_type") or "").lower() == "lfm3"


def hf_rope_lfm3(cfg, head_dim):
    """LFM3's two ropes, (full theta, full rotary width, sliding theta), from
    its per-layer-type rope_parameters. The vendor's compute_rope_parameters
    reads the full layers' partial_rotary_factor as the first
    int(factor * head_dim) // 2 frequencies of the *whole* head's progression
    and zeros after them, transformers' "proportional" layout, which
    `lfm3_rope` turns into core's. Anything else in a nest is refused."""
    rp = cfg.get("rope_parameters") or {}
    full, slide = rp.get("full_attention"), rp.get("sliding_attention")
    if not isinstance(full, dict) or not isinstance(slide, dict):
        raise SystemExit("lfm3: rope_parameters %r has no full_attention and "
                         "sliding_attention settings" % rp)
    for label, n in (("full_attention", full), ("sliding_attention", slide)):
        extra = sorted(set(n) - {"rope_type", "rope_theta", "partial_rotary_factor"})
        if rope.type_of_nest(n) != "default" or extra or "rope_theta" not in n:
            raise SystemExit("lfm3: the %s rope %r is not converted" % (label, n))
    if float(slide.get("partial_rotary_factor", 1.0)) != 1.0:
        raise SystemExit("lfm3: the sliding layers rotate part of the head (%r), "
                         "which arch/lfm2.c does not do" % slide)
    rot = 2 * (int(float(full.get("partial_rotary_factor", 1.0)) * head_dim) // 2)
    return float(full["rope_theta"]), rot, float(slide["rope_theta"])


def gguf_rot_dim(freq_factors, head_dim):
    """The rotary width a GGUF's rope_freqs encodes. llama.cpp writes
    "proportional" as a factor of 1 for each rotated frequency and 1e30 for
    the rest - an angle divided by 1e30 is zero at any position - over the
    whole head (rope.dimension_count = head_dim). Any other factor scales a
    frequency, which this converter does not carry."""
    f = [float(x) for x in freq_factors]
    k = 0
    while k < len(f) and f[k] == 1.0:
        k += 1
    if len(f) != head_dim // 2 or k == 0 or any(x < 1e20 for x in f[k:]):
        raise SystemExit("lfm3: rope_freqs %s... (%d factors) is not ones, then "
                         "zero frequencies, over a head of %d" % (f[:4], len(f), head_dim))
    return 2 * k


def lfm3_rope(theta, rot, head_dim):
    """The full layers' (theta, rope_dim, lane order) in core's terms: pairs
    (i, i + head_dim/2) for i < rot/2 at 1/theta^(2i/head_dim) are core's
    pairs (i, i + rot/2) of the first rot lanes once those lanes are moved
    there (rope.proportional_lanes), at 1/(theta^(rot/head_dim))^(2i/rot).
    No lane order when the whole head rotates."""
    if rot == head_dim:
        return theta, rot, None
    return theta ** (rot / head_dim), rot, rope.proportional_lanes(head_dim, rot)


def _head_rows(n_heads, head_dim, lanes):
    """A head-major matrix's rows in a moved lane order, or None."""
    if lanes is None:
        return None
    return [h * head_dim + j for h in range(n_heads) for j in lanes]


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

# LFM2-MoE's MLP after the dense layers: the router, its selection bias, and
# expert e's three matrices, named as the dense feed_forward.w1/w3/w2 are.
_HF_NAMES_MOE = {"router": "feed_forward.gate.weight",
                 "router_bias": "feed_forward.expert_bias",
                 "expert": "feed_forward.experts.%d.%s.weight"}

# LFM3 renames three of LFM2's attention tensors and adds its gate and its
# two post norms. Its GGUF files the final norm under `output_norm`, where
# LFM2's says `token_embd_norm`: the same tensor, model.embedding_norm,
# applied after the last layer in both.
_HF_NAMES_LFM3 = dict(_HF_NAMES, **{
    "wo": "self_attn.o_proj.weight",
    "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight",
    "gate": "self_attn.gate_proj.weight",
    "post_attn_norm": "post_operator_norm.weight", "post_ffn_norm": "post_ffn_norm.weight",
})

_GGUF_NAMES_LFM3 = dict(_GGUF_NAMES, **{
    "final_norm": "output_norm.weight",
    "gate": "attn_gate.weight",
    "post_attn_norm": "post_attention_norm.weight", "post_ffn_norm": "post_ffw_norm.weight",
})


def _moe_entries(b, l, hidden, moe):
    """Layer l's mixture: the router, its bias, and the stacked experts."""
    M, E, F = _HF_NAMES_MOE, moe["n_experts"], moe["expert_dim"]
    gu = [b + M["expert"] % (e, w) for e in range(E) for w in ("w1", "w3")]  # gate, up
    dn = [b + M["expert"] % (e, "w2") for e in range(E)]
    return [Entry("l%d.router" % l, b + M["router"], F32, (E, hidden)),
            Entry("l%d.router_bias" % l, b + M["router_bias"], F32, (1, E)),
            Entry("l%d.exp_gu" % l, gu[0], MATRIX, (E * 2 * F, hidden), segs=gu),
            Entry("l%d.exp_down" % l, dn[0], MATRIX, (E * hidden, F), segs=dn)]


def _entries(N, kinds, hidden, n_heads, n_kv_heads, head_dim, inter, padded, width,
             gated=False, sandwich=False, lanes=None, moe=None):
    """`lanes` is the full layers' moved lane order (LFM3), or None. `moe` is
    an LFM2-MoE's expert geometry (moe_params), or None."""
    q_dim, kv_dim = n_heads * head_dim, n_kv_heads * head_dim
    e = [Entry("embedding", N["embedding"], EMBED, (padded, hidden)),
         Entry("final_norm", N["final_norm"], F32, (1, hidden))]
    for l, kind in enumerate(kinds):
        b = N["prefix"] % l
        e.append(Entry("l%d.attn_norm" % l, b + N["attn_norm"], F32, (1, hidden)))
        if kind in (KIND_ATTN, KIND_SLIDING):
            mv = lanes if kind == KIND_ATTN else None
            e += [Entry("l%d.wq" % l, b + N["wq"], MATRIX, (q_dim, hidden),
                        index=_head_rows(n_heads, head_dim, mv)),
                  Entry("l%d.wk" % l, b + N["wk"], MATRIX, (kv_dim, hidden),
                        index=_head_rows(n_kv_heads, head_dim, mv)),
                  Entry("l%d.wv" % l, b + N["wv"], MATRIX, (kv_dim, hidden)),
                  Entry("l%d.wo" % l, b + N["wo"], MATRIX, (hidden, q_dim)),
                  Entry("l%d.q_norm" % l, b + N["q_norm"], F32, (1, head_dim), index=mv),
                  Entry("l%d.k_norm" % l, b + N["k_norm"], F32, (1, head_dim), index=mv)]
            if gated:
                # one row per head into a sigmoid: f32, which a Q4_0 source's
                # integers dequantize to exactly
                e.append(Entry("l%d.gate" % l, b + N["gate"], F32, (n_heads, hidden)))
        else:
            e += [Entry("l%d.conv_in" % l, b + N["conv_in"], MATRIX, (3 * hidden, hidden)),
                  Entry("l%d.conv_w" % l, b + N["conv_w"], F32, (hidden, width),
                        reshape=(hidden, width) if N["conv_w_3d"] else None),
                  Entry("l%d.conv_out" % l, b + N["conv_out"], MATRIX, (hidden, hidden))]
        if sandwich:
            e.append(Entry("l%d.post_attn_norm" % l, b + N["post_attn_norm"], F32, (1, hidden)))
        e.append(Entry("l%d.ffn_norm" % l, b + N["ffn_norm"], F32, (1, hidden)))
        if moe and l >= moe["dense_layers"]:
            e += _moe_entries(b, l, hidden, moe)
        else:
            e += [Entry("l%d.w_gate" % l, b + N["w_gate"], MATRIX, (inter, hidden)),
                  Entry("l%d.w_up" % l, b + N["w_up"], MATRIX, (inter, hidden)),
                  Entry("l%d.w_down" % l, b + N["w_down"], MATRIX, (hidden, inter))]
        if sandwich:
            e.append(Entry("l%d.post_ffn_norm" % l, b + N["post_ffn_norm"], F32, (1, hidden)))
    return e


def _lfm3_params(p, kinds, theta, rot, theta_sliding, window, head_dim):
    """The params LFM3 adds to LFM2's, and the full layers' lane order."""
    theta_f, rot_f, lanes = lfm3_rope(theta, rot, head_dim)
    p["rope_theta"] = theta_f
    _u32(p, "rope_dim", rot_f)
    if KIND_SLIDING in kinds:
        p["rope_theta_sliding"] = float(theta_sliding)
        if not window:
            raise SystemExit("lfm3: sliding layers with no sliding_window")
        _u32(p, "sliding_window", window)
    _u32(p, "attn_gate", 1)
    _u32(p, "sandwich_norm", 1)
    return lanes


def is_moe(cfg):
    return (cfg.get("model_type") or "").lower() == "lfm2_moe"


def moe_params(cfg):
    """An LFM2-MoE's expert geometry, as the file's params name it. Every
    switch in its config is held to the one value arch/lfm2.c and
    ref_lfm2.py implement: a checkpoint that flipped one would convert
    cleanly and compute something else."""
    E, K = int(cfg["num_experts"]), int(cfg["num_experts_per_tok"])
    n, d = int(cfg["num_hidden_layers"]), int(cfg["num_dense_layers"])
    if not cfg.get("norm_topk_prob", False):
        raise SystemExit("lfm2_moe: norm_topk_prob is off; the engine always "
                         "normalizes the picks")
    if not cfg.get("use_expert_bias", False):
        raise SystemExit("lfm2_moe: use_expert_bias is off, which is not converted")
    if not 0 < K <= E or not 0 <= d <= n:
        raise SystemExit("lfm2_moe: top %d of %d experts after %d dense layers of %d"
                         % (K, E, d, n))
    return {"n_experts": E, "top_k": K, "dense_layers": d,
            "expert_dim": int(cfg["moe_intermediate_size"]),
            "routed_scale": float(cfg.get("routed_scaling_factor", 1.0))}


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
    lfm3 = is_lfm3(cfg)
    if cfg.get("conv_bias"):
        raise SystemExit("lfm2: conv_bias is set; arch/lfm2.c's conv has no bias")
    if KIND_SLIDING in kinds and not lfm3:
        raise SystemExit("lfm2: sliding_attention layers in a %r checkpoint"
                         % cfg.get("model_type"))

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
    _u32(p, "conv_width", cfg.get("conv_L_cache", 3))
    for l, k in enumerate(kinds):
        _u32(p, "l%d.kind" % l, k)
    moe = moe_params(cfg) if is_moe(cfg) else None
    if moe:
        for k in ("n_experts", "top_k", "dense_layers", "expert_dim"):
            _u32(p, k, moe[k])
        p["routed_scale"] = moe["routed_scale"]
    lanes = None
    if lfm3:
        # The vendor's Lfm3Attention always has its gate; the post norms are
        # use_sandwich_norm's, and the engine has no LFM3 without them.
        if not cfg.get("use_sandwich_norm"):
            raise SystemExit("lfm3: use_sandwich_norm is off, which is not converted")
        theta, rot, theta_s = hf_rope_lfm3(cfg, head_dim)
        lanes = _lfm3_params(p, kinds, theta, rot, theta_s, int(cfg.get("sliding_window") or 0),
                             head_dim)
    else:
        p["rope_theta"] = hf_rope_theta(cfg)

    names = {k: v.replace("model.", prefix, 1) if isinstance(v, str) and v.startswith("model.")
             else v for k, v in (_HF_NAMES_LFM3 if lfm3 else _HF_NAMES).items()}
    e = _entries(names, kinds, hidden, n_heads, int(p["n_kv_heads"]), head_dim,
                 int(p["intermediate"]), int(cfg["vocab_size"]),
                 int(p["conv_width"]), gated=lfm3, sandwich=lfm3, lanes=lanes, moe=moe)
    return Plan(p, e, vocab, n_layers, lfm3)


# ------------------------------------------------------------------- gguf --

def gguf_kinds(g):
    """head_count_kv is an array here, one entry per layer, and a conv layer
    is the one with no kv heads at all. LFM3's sliding_window_pattern marks
    the sliding ones among the rest."""
    A = g.arch
    kv = g.kv["%s.attention.head_count_kv" % A]
    swa = g.kv.get("%s.attention.sliding_window_pattern" % A)
    if swa is not None and len(swa) != len(kv):
        raise SystemExit("%s: sliding_window_pattern has %d layers, head_count_kv %d"
                         % (A, len(swa), len(kv)))
    return [KIND_CONV if not int(x) else
            KIND_SLIDING if swa is not None and int(swa[l]) else KIND_ATTN
            for l, x in enumerate(kv)]


def plan_gguf(g, vocab, rope_freqs=None):
    """`rope_freqs` is the rope_freqs.weight tensor's values, which an LFM3
    GGUF encodes its full layers' rotary width in (gguf_rot_dim)."""
    A = g.arch                  # llama.cpp keys every entry by it: lfm2 or lfm3
    lfm3 = A == "lfm3"
    n_layers = int(g.kv["%s.block_count" % A])
    hidden = int(g.kv["%s.embedding_length" % A])
    n_heads = int(g.kv["%s.attention.head_count" % A])
    kinds = gguf_kinds(g)
    kv_heads = [int(x) for x in g.kv["%s.attention.head_count_kv" % A]]
    n_kv_heads = max(kv_heads)
    head_dim = int(g.kv.get("%s.attention.key_length" % A) or hidden // n_heads)
    if KIND_SLIDING in kinds and not lfm3:
        raise SystemExit("%s: sliding layers in an %s GGUF" % (A, A))

    p = {}
    _u32(p, "n_layers", n_layers)
    _u32(p, "hidden", hidden)
    _u32(p, "vocab", vocab)
    _u32(p, "max_seq_len", g.kv.get("%s.context_length" % A, 128000))
    p["rms_eps"] = float(g.kv["%s.attention.layer_norm_rms_epsilon" % A])
    _u32(p, "tie_embeddings", 0 if "output.weight" in g.by_name else 1)
    _u32(p, "n_heads", n_heads)
    _u32(p, "n_kv_heads", n_kv_heads)
    _u32(p, "head_dim", head_dim)
    _u32(p, "intermediate", g.kv["%s.feed_forward_length" % A])
    _u32(p, "conv_width", g.kv.get("%s.shortconv.l_cache" % A, 3))
    for l, k in enumerate(kinds):
        _u32(p, "l%d.kind" % l, k)
    lanes = None
    if lfm3:
        dims = int(g.kv.get("%s.rope.dimension_count" % A, head_dim))
        if dims != head_dim or rope_freqs is None:
            raise SystemExit("lfm3: rope.dimension_count %d of a %d head%s; only "
                             "rope_freqs over the whole head is converted"
                             % (dims, head_dim, "" if rope_freqs is not None
                                else ", and no rope_freqs"))
        rot = gguf_rot_dim(rope_freqs, head_dim)
        lanes = _lfm3_params(p, kinds, float(g.kv["%s.rope.freq_base" % A]), rot,
                             float(g.kv.get("%s.rope.freq_base_swa" % A, 0.0)),
                             int(g.kv.get("%s.attention.sliding_window" % A, 0)), head_dim)
    else:
        p["rope_theta"] = float(g.kv["%s.rope.freq_base" % A])

    # The embedding's padded row count is its own: LFM3's GGUF writes no
    # vocab_size, and LFM2's says what the tensor does.
    N = _GGUF_NAMES_LFM3 if lfm3 else _GGUF_NAMES
    emb = g.by_name.get(N["embedding"])
    if emb is None:
        raise SystemExit("%s: no %s" % (A, N["embedding"]))
    e = _entries(N, kinds, hidden, n_heads, n_kv_heads, head_dim, int(p["intermediate"]),
                 emb.rows, int(p["conv_width"]), gated=lfm3, sandwich=lfm3, lanes=lanes)
    if "output.weight" in g.by_name:
        e.append(Entry("lm_head", "output.weight", EMBED, (emb.rows, hidden)))
    return Plan(p, e, vocab, n_layers, lfm3)


def token_ids(id_str, names):
    """Resolve special tokens by name, because their ids differ between sizes
    far more often than their spellings do."""
    index = {s: i for i, s in enumerate(id_str) if s}
    return [index[n] for n in names if n in index]
