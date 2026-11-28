"""Qwen3.5: what the converter needs to know about this architecture.

Two sources produce the same .pnf: the bf16 checkpoint, which the converter
quantizes itself, and ggml-org's GGUF, whose integers are carried across
untouched. Both are described here as a list of entries - canonical name,
source name, the role that decides the weight type, and the transform the
source needs - plus the parameter table. Nothing in this file reads or writes
bytes; convert.py does that.

Three transforms, and the GGUF has already applied all three, so this file is
also the record of which source needs which:

  * **+1 on every zero-centred norm.** `Qwen3_5RMSNorm` holds `weight` and
    multiplies by `1 + weight`; the weight is zero-initialised. Folding the 1
    in at conversion means the engine runs one RMSNorm and not two kinds.
    `linear_attn.norm` is a *different* class (`Qwen3_5RMSNormGated`, ones-
    initialised) and must not be touched - that is the one norm below that is
    absent from ZERO_CENTRED.
  * **-exp on A_log.** The decay is `exp(-exp(A_log) * softplus(a + dt))`;
    storing `-exp(A_log)` makes the engine's inner loop one multiply.
  * **the q_proj split.** `q_proj` is `[n_heads * head_dim * 2, hidden]` and
    its rows are interleaved per head - `[h0 q | h0 gate | h1 q | h1 gate |
    ...]` - because the model views it as `[..., n_heads, head_dim * 2]` and
    chunks the last axis. Splitting it here into `wq` and `attn_gate` keeps
    the engine's matmul the ordinary one and lets the two halves carry
    different weight types.

What is *not* here, deliberately:

  * **no q/k row permutation.** `Qwen3_5TextModel` descends from Qwen2Model,
    not LlamaModel, so llama.cpp never applies the interleaving permutation it
    applies to llama GGUFs. Both sources hold the HuggingFace row order and
    both are read straight through.
  * **no V-head reordering.** llama.cpp permutes the V rows of a checkpoint
    with `linear_num_value_heads > linear_num_key_heads` from HuggingFace's
    grouped order into ggml's tiled order so that `ggml_repeat` can stand in
    for `repeat_interleave`. That is a ggml broadcast detail; the engine
    indexes `k_head = v_head / r` and wants the grouped order. 0.8B and 2B
    have 16 == 16 and are unaffected either way; a 4B conversion from a GGUF
    would have to undo it, and `plan_gguf` refuses that case rather than
    reorder rows nobody has checked.
  * **the MTP head.** `mtp.*` is a speculative-decoding accelerator the
    engine does not run, and the entry list simply does not name it.

The vision tower (`model.visual.*`) is a second, smaller entry list under the
`v.` prefix (`plan_vision`), written only from a checkpoint: a GGUF keeps its
tower in a separate mmproj file this converter does not read. Its own three
transforms:

  * **the temporal fold.** The patch embedding is a Conv3d over two frames
    and an image is one frame shown twice, so the two temporal slices of the
    kernel are summed into one 2D kernel. Exact algebra; the engine's patch
    is 768 values, not 1536.
  * **the qkv split.** `attn.qkv` is q, k and v stacked by rows; they are
    written as three matrices so each is an ordinary matmul with its own
    bias.
  * **the intermediate pad.** An MLP width that is not a multiple of 32 (the
    9B's 4304) cannot be a q8_0 row, so fc1 gains zero rows and fc2 zero
    columns up to the next multiple: gelu(0) is 0, and the pad adds exactly
    nothing.

North-Micro-Vision (convert.py, convert_cohere_hf) carries this tower too,
with Qwen3-VL's DeepStack mergers besides: `deepstack_merger_list.*`, which
`plan_vision` writes as `v.deep<k>.*` wherever the config names deepstack
layers. A Qwen3.5 text model adds no such rows, and its converter refuses a
tower that has them.
"""
from __future__ import annotations

# Roles, which decide the weight type of an entry.
MATRIX = "matrix"     # the 2-D weights: follow the requested --type
EMBED = "embed"       # the embedding, which is the tied lm_head
F32 = "f32"           # norms, conv taps, the per-head scalars: always full width

# l<N>.kind, as core/pnf.h numbers them: 0 attention, 3 gated-delta linear
# attention. 1 and 2 are spoken for by sliding attention and the LFM2 conv.
KIND_ATTN, KIND_LINEAR = 0, 3

PRETOK_QWEN35 = 4     # tokdata.h PN_PRETOK_QWEN35
CHAT_QWEN35 = 5       # tokdata.h PN_CHAT_QWEN35
CHAT_MIMO = 13        # tokdata.h PN_CHAT_MIMO

# MiMo-V2.6-Distill-Qwen-9B is Xiaomi's SFT of the 9B and ships with a Jinja
# of Xiaomi's own. The one line of it no Qwen template has: an assistant turn
# is a reasoning field between bare markers, nothing trimmed, no newlines.
# template_check.py keys on the same line to hand the Jinja that field.
MIMO_SIGNATURE = "<think>' ~ reasoning ~ '</think>'"


def chat_id(template, name=""):
    """Which of the two ChatML variants this checkpoint's Jinja is. A GGUF
    carries no Jinja, so there the name has to say."""
    if (template and MIMO_SIGNATURE in template) or "mimo" in (name or "").lower():
        return CHAT_MIMO
    return CHAT_QWEN35

# No BOS: `add_bos_token` is false and the post-processor prepends nothing.
# The two stop tokens disagree in the checkpoint - text_config says
# <|endoftext|> and tokenizer_config says <|im_end|> - so both end a turn.
BOS_NAME = None
EOS_NAMES = ("<|im_end|>", "<|endoftext|>")

# The norms the model writes as 1 + weight. `lin_norm` is deliberately absent.
ZERO_CENTRED = frozenset(("attn_norm", "ffn_norm", "final_norm",
                          "q_norm", "k_norm"))

# Transforms an entry may ask of its source.
X_PLUS1 = "plus1"       # w -> w + 1        (zero-centered RMSNorm)
X_NEGEXP = "negexp"     # w -> -exp(w)      (A_log)
X_DEINT_Q = "deint_q"   # the q rows of the interleaved q_proj
X_DEINT_G = "deint_gate"  # the gate rows of the same


class Entry:
    """One tensor: source name, canonical name, shape, the role that decides
    its weight type, and the transform the source needs. `shape` is
    (rows, cols) the way pinfer stores it."""

    __slots__ = ("name", "src", "role", "shape", "xform", "flat")

    def __init__(self, name, src, role, shape, xform=None, flat=True):
        self.name, self.src, self.role = name, src, role
        self.shape, self.xform, self.flat = shape, xform, flat

    def __repr__(self):
        return "Entry(%s <- %s, %s, %r, %s)" % (self.name, self.src, self.role,
                                                self.shape, self.xform)


class Plan:
    __slots__ = ("arch", "params", "entries", "vocab", "n_layers")

    def __init__(self, params, entries, vocab, n_layers):
        self.arch = "qwen35"
        self.params, self.entries = params, entries
        self.vocab, self.n_layers = vocab, n_layers

    def by_name(self):
        return {e.name: e for e in self.entries}


def _u32(d, k, v):
    d[k] = int(v)


# ---------------------------------------------------------------- geometry --

def text_config(cfg):
    """The text hyperparameters, which live under `text_config` in a
    checkpoint that also carries a vision tower."""
    return cfg.get("text_config", cfg)


def hf_kinds(tc):
    return [KIND_ATTN if t == "full_attention" else KIND_LINEAR
            for t in tc["layer_types"]]


def rope_dim(tc):
    """`partial_rotary_factor` names a fraction of the head; the rotation
    pairs lane i with lane i + dim/2, so the count has to be even."""
    rp = tc.get("rope_parameters") or {}
    f = float(rp.get("partial_rotary_factor", 1.0))
    return int(int(tc["head_dim"] * f)) & ~1


def hf_geometry(tc):
    """The dict both the reference and the plan read the shapes out of."""
    hidden = int(tc["hidden_size"])
    n_heads = int(tc["num_attention_heads"])
    rp = tc.get("rope_parameters") or {}
    return dict(n_layers=int(tc["num_hidden_layers"]), hidden=hidden,
                vocab=int(tc["vocab_size"]), n_heads=n_heads,
                n_kv_heads=int(tc["num_key_value_heads"]),
                head_dim=int(tc.get("head_dim") or hidden // n_heads),
                intermediate=int(tc["intermediate_size"]),
                eps=float(tc.get("rms_norm_eps", 1e-6)),
                theta=float(rp.get("rope_theta", tc.get("rope_theta", 1e7))),
                rope_dim=rope_dim(tc),
                lin_k_heads=int(tc["linear_num_key_heads"]),
                lin_v_heads=int(tc["linear_num_value_heads"]),
                lin_k_dim=int(tc["linear_key_head_dim"]),
                lin_v_dim=int(tc["linear_value_head_dim"]),
                conv_width=int(tc["linear_conv_kernel_dim"]),
                tied=bool(tc.get("tie_word_embeddings", True)),
                kinds=hf_kinds(tc))


def real_vocab(token_types=None, tokenizer_json=None):
    """The embedding has 248320 rows and the tokenizer reaches far fewer; the
    rest were never trained and must not reach the softmax.

    The two sources disagree by seven tokens. tokenizer.json stops at 248069
    (</think>); the GGUF's token_type array marks 248070..248076 - the audio
    and TTS scaffolding of a speech head - as real, because they are listed in
    tokenizer_config.json. A text-only engine cannot use them either way, and
    each source is read on its own terms rather than one being trimmed to the
    other's idea of the vocabulary."""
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

HF_PREFIX = "model.language_model.layers.%d."

HF_NAMES = {
    "embedding": "model.language_model.embed_tokens.weight",
    "lm_head": "lm_head.weight",
    "final_norm": "model.language_model.norm.weight",
    "attn_norm": "input_layernorm.weight",
    "ffn_norm": "post_attention_layernorm.weight",
    # full attention; wq and attn_gate are the two halves of one matrix
    "wq": "self_attn.q_proj.weight", "attn_gate": "self_attn.q_proj.weight",
    "wk": "self_attn.k_proj.weight", "wv": "self_attn.v_proj.weight",
    "wo": "self_attn.o_proj.weight",
    "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight",
    # gated delta net
    "lin_qkv": "linear_attn.in_proj_qkv.weight",
    "lin_z": "linear_attn.in_proj_z.weight",
    "lin_b": "linear_attn.in_proj_b.weight",
    "lin_a": "linear_attn.in_proj_a.weight",
    "conv_w": "linear_attn.conv1d.weight",
    "lin_A": "linear_attn.A_log",
    "lin_dt": "linear_attn.dt_bias",
    "lin_norm": "linear_attn.norm.weight",
    "lin_out": "linear_attn.out_proj.weight",
    "w_gate": "mlp.gate_proj.weight", "w_up": "mlp.up_proj.weight",
    "w_down": "mlp.down_proj.weight",
}

_GGUF_NAMES = {
    "prefix": "blk.%d.",
    "embedding": "token_embd.weight",
    "lm_head": "output.weight",
    "final_norm": "output_norm.weight",
    "attn_norm": "attn_norm.weight",
    "ffn_norm": "post_attention_norm.weight",
    "wq": "attn_q.weight", "attn_gate": "attn_q.weight",
    "wk": "attn_k.weight", "wv": "attn_v.weight",
    "wo": "attn_output.weight",
    "q_norm": "attn_q_norm.weight", "k_norm": "attn_k_norm.weight",
    "lin_qkv": "attn_qkv.weight",
    "lin_z": "attn_gate.weight",
    "lin_b": "ssm_beta.weight",
    "lin_a": "ssm_alpha.weight",
    "conv_w": "ssm_conv1d.weight",
    "lin_A": "ssm_a",
    "lin_dt": "ssm_dt.bias",
    "lin_norm": "ssm_norm.weight",
    "lin_out": "ssm_out.weight",
    "w_gate": "ffn_gate.weight", "w_up": "ffn_up.weight",
    "w_down": "ffn_down.weight",
}

_HF_NAMES_TBL = dict(HF_NAMES, prefix=HF_PREFIX)


def _entries(N, g, padded, folded):
    """The tensor list. `folded` says the source has already applied the +1
    and the -exp, which ggml-org's GGUF has and a checkpoint has not."""
    hidden, hd = g["hidden"], g["head_dim"]
    q_dim, kv_dim = g["n_heads"] * hd, g["n_kv_heads"] * hd
    key_dim = g["lin_k_heads"] * g["lin_k_dim"]
    val_dim = g["lin_v_heads"] * g["lin_v_dim"]
    conv_dim = 2 * key_dim + val_dim
    plus1 = None if folded else X_PLUS1
    negexp = None if folded else X_NEGEXP

    e = [Entry("embedding", N["embedding"], EMBED, (padded, hidden)),
         Entry("final_norm", N["final_norm"], F32, (1, hidden), plus1)]
    for l, kind in enumerate(g["kinds"]):
        b = N["prefix"] % l
        e.append(Entry("l%d.attn_norm" % l, b + N["attn_norm"], F32, (1, hidden), plus1))
        if kind == KIND_ATTN:
            e += [Entry("l%d.wq" % l, b + N["wq"], MATRIX, (q_dim, hidden), X_DEINT_Q),
                  Entry("l%d.attn_gate" % l, b + N["attn_gate"], MATRIX,
                        (q_dim, hidden), X_DEINT_G),
                  Entry("l%d.wk" % l, b + N["wk"], MATRIX, (kv_dim, hidden)),
                  Entry("l%d.wv" % l, b + N["wv"], MATRIX, (kv_dim, hidden)),
                  Entry("l%d.wo" % l, b + N["wo"], MATRIX, (hidden, q_dim)),
                  Entry("l%d.q_norm" % l, b + N["q_norm"], F32, (1, hd), plus1),
                  Entry("l%d.k_norm" % l, b + N["k_norm"], F32, (1, hd), plus1)]
        else:
            e += [Entry("l%d.lin_qkv" % l, b + N["lin_qkv"], MATRIX, (conv_dim, hidden)),
                  Entry("l%d.lin_z" % l, b + N["lin_z"], MATRIX, (val_dim, hidden)),
                  # one row per v head into a sigmoid / a softplus: tiny, and
                  # f32 keeps beta and the decay exact
                  Entry("l%d.lin_b" % l, b + N["lin_b"], F32, (g["lin_v_heads"], hidden)),
                  Entry("l%d.lin_a" % l, b + N["lin_a"], F32, (g["lin_v_heads"], hidden)),
                  Entry("l%d.conv_w" % l, b + N["conv_w"], F32,
                        (conv_dim, g["conv_width"])),
                  Entry("l%d.lin_A" % l, b + N["lin_A"], F32,
                        (1, g["lin_v_heads"]), negexp),
                  Entry("l%d.lin_dt" % l, b + N["lin_dt"], F32, (1, g["lin_v_heads"])),
                  # the one norm that is not zero-centered
                  Entry("l%d.lin_norm" % l, b + N["lin_norm"], F32, (1, g["lin_v_dim"])),
                  Entry("l%d.lin_out" % l, b + N["lin_out"], MATRIX, (hidden, val_dim))]
        e += [Entry("l%d.ffn_norm" % l, b + N["ffn_norm"], F32, (1, hidden), plus1),
              Entry("l%d.w_gate" % l, b + N["w_gate"], MATRIX, (g["intermediate"], hidden)),
              Entry("l%d.w_up" % l, b + N["w_up"], MATRIX, (g["intermediate"], hidden)),
              Entry("l%d.w_down" % l, b + N["w_down"], MATRIX, (hidden, g["intermediate"]))]
    return e


def _params(g, vocab, max_seq):
    p = {}
    _u32(p, "n_layers", g["n_layers"])
    _u32(p, "hidden", g["hidden"])
    _u32(p, "vocab", vocab)
    _u32(p, "max_seq_len", max_seq)
    p["rms_eps"] = float(g["eps"])
    _u32(p, "tie_embeddings", 1 if g["tied"] else 0)
    _u32(p, "n_heads", g["n_heads"])
    _u32(p, "n_kv_heads", g["n_kv_heads"])
    _u32(p, "head_dim", g["head_dim"])
    _u32(p, "intermediate", g["intermediate"])
    p["rope_theta"] = float(g["theta"])
    _u32(p, "rope_dim", g["rope_dim"])
    _u32(p, "lin_k_heads", g["lin_k_heads"])
    _u32(p, "lin_v_heads", g["lin_v_heads"])
    _u32(p, "lin_k_dim", g["lin_k_dim"])
    _u32(p, "lin_v_dim", g["lin_v_dim"])
    _u32(p, "conv_width", g["conv_width"])
    for l, k in enumerate(g["kinds"]):
        _u32(p, "l%d.kind" % l, k)
    return p


# ------------------------------------------------------------ safetensors --

def image_params(cfg):
    """The text half of image input, or {} for a checkpoint with no vision
    tower: the three tokens an image is written as, and how the rotary band
    splits between an image token's three positions. The vision tower itself
    - its tensors and its own params - is the encoder's part of the plan.

    `image.pad` is the token an image's rows stand in for; a template writes
    one between `image.start` and `image.end` and the engine widens it to one
    per row (core/image.c). `rope_mrope_t/h/w` are text_config's
    mrope_section, frequencies per axis, and `rope_mrope_interleaved` says
    they are dealt round-robin (core/model.c, rope_mrope). Every checkpoint of
    the family checked has the same values - 0.8B, 2B, 4B, 9B and MiMo's 9B:
    tokens 248056 / 248053 / 248054, sections [11, 11, 10] interleaved over the
    32 frequencies of a 64-lane rotary - but they are read, not assumed."""
    if "vision_config" not in cfg or "image_token_id" not in cfg:
        return {}
    rp = text_config(cfg).get("rope_parameters") or {}
    sec = rp.get("mrope_section")
    if not sec or len(sec) != 3:
        raise SystemExit("qwen35: a vision checkpoint whose rope_parameters carry no "
                         "three-part mrope_section; the image positions are unknown")
    if not rp.get("mrope_interleaved"):
        raise SystemExit("qwen35: mrope_section %r is not interleaved, and the engine "
                         "only reads the interleaved layout" % (sec,))
    if sum(sec) * 2 != rope_dim(text_config(cfg)):
        raise SystemExit("qwen35: mrope_section %r does not cover a %d-lane rotary"
                         % (sec, rope_dim(text_config(cfg))))
    p = {}
    _u32(p, "image.pad", cfg["image_token_id"])
    _u32(p, "image.start", cfg["vision_start_token_id"])
    _u32(p, "image.end", cfg["vision_end_token_id"])
    for axis, n in zip("thw", sec):
        _u32(p, "rope_mrope_" + axis, n)
    _u32(p, "rope_mrope_interleaved", 1)
    return p


def plan_hf(cfg, vocab, has_lm_head=None):
    """`has_lm_head` is whether the checkpoint carries an lm_head.weight, which
    is the fact the tie flags describe and the only reliable statement of it:
    the 9B writes `tie_word_embeddings: false` at the top of its config and
    nothing in text_config, where the flag was being read with a default of
    tied, so the file went out decoding through its input embedding - a
    matrix unrelated to its head (cosine 0.016 between the two). None keeps
    the flag's word, for a caller with no checkpoint to ask."""
    tc = text_config(cfg)
    g = hf_geometry(tc)
    if has_lm_head is not None:
        g["tied"] = not has_lm_head
    p = _params(g, vocab, tc.get("max_position_embeddings", 262144))
    p.update(image_params(cfg))
    e = _entries(_HF_NAMES_TBL, g, int(tc["vocab_size"]), folded=False)
    if not g["tied"]:
        e.append(Entry("lm_head", _HF_NAMES_TBL["lm_head"], EMBED,
                       (int(tc["vocab_size"]), g["hidden"])))
    return Plan(p, e, vocab, g["n_layers"])


# ------------------------------------------------------------------- gguf --

def gguf_geometry(g):
    """The GGUF spells the linear-attention shapes as ssm.* keys, and does not
    write `layer_types` at all when the stack is a plain repeat: the loader
    derives it from the interval, and so does this."""
    n_layers = int(g.kv["qwen35.block_count"])
    interval = int(g.kv.get("qwen35.full_attention_interval", 4))
    rec = g.kv.get("qwen35.attention.recurrent_layers")
    if rec is not None:
        kinds = [KIND_LINEAR if int(x) else KIND_ATTN for x in rec[:n_layers]]
    else:
        kinds = [KIND_ATTN if (i + 1) % interval == 0 else KIND_LINEAR
                 for i in range(n_layers)]
    hidden = int(g.kv["qwen35.embedding_length"])
    n_v = int(g.kv["qwen35.ssm.time_step_rank"])
    n_k = int(g.kv["qwen35.ssm.group_count"])
    v_dim = int(g.kv["qwen35.ssm.inner_size"]) // n_v
    return dict(n_layers=n_layers, hidden=hidden,
                vocab=len(g.kv["tokenizer.ggml.tokens"]),
                n_heads=int(g.kv["qwen35.attention.head_count"]),
                n_kv_heads=int(g.kv["qwen35.attention.head_count_kv"]),
                head_dim=int(g.kv["qwen35.attention.key_length"]),
                intermediate=int(g.kv["qwen35.feed_forward_length"]),
                eps=float(g.kv["qwen35.attention.layer_norm_rms_epsilon"]),
                theta=float(g.kv["qwen35.rope.freq_base"]),
                rope_dim=int(g.kv["qwen35.rope.dimension_count"]),
                lin_k_heads=n_k, lin_v_heads=n_v,
                lin_k_dim=int(g.kv["qwen35.ssm.state_size"]), lin_v_dim=v_dim,
                conv_width=int(g.kv["qwen35.ssm.conv_kernel"]),
                tied="output.weight" not in g.by_name,
                kinds=kinds)


def plan_gguf(g, vocab):
    geo = gguf_geometry(g)
    if geo["lin_v_heads"] != geo["lin_k_heads"]:
        raise SystemExit(
            "qwen35 GGUF: %d value heads against %d key heads. llama.cpp "
            "rewrites the V rows into ggml's tiled order in that case and this "
            "converter does not undo it; convert the checkpoint instead."
            % (geo["lin_v_heads"], geo["lin_k_heads"]))
    p = _params(geo, vocab, int(g.kv.get("qwen35.context_length", 262144)))
    e = _entries(_GGUF_NAMES, geo, len(g.kv["tokenizer.ggml.tokens"]), folded=True)
    if not geo["tied"]:
        e.append(Entry("lm_head", "output.weight", EMBED,
                       (len(g.kv["tokenizer.ggml.tokens"]), geo["hidden"])))
    return Plan(p, e, vocab, geo["n_layers"])


def token_ids(id_str, names):
    """Resolve special tokens by name: the ids move between sizes far more
    often than the spellings do."""
    index = {s: i for i, s in enumerate(id_str) if s}
    return [index[n] for n in names if n in index]


# ----------------------------------------------------------------- vision --
# The tower's matrices take --vision-type; the patch embedding and the merger
# can each take their own, because one reads pixels and the other writes what
# the text model reads, and a quant ladder over the tower has to be able to
# hold either still.
V_MATRIX, V_PATCH, V_MERGER = "v_matrix", "v_patch", "v_merger"

# v.act: the blocks' MLP activation. The merger's is always the erf GELU
# (nn.GELU() in Qwen3_5VisionPatchMerger).
ACT_GELU, ACT_GELU_TANH = 0, 1

X_FOLD = "fold"                        # Conv3d -> 2D: the temporal slices summed
X_QKV = ("qkv0", "qkv1", "qkv2")       # rows i*hidden.. of attn.qkv
X_PAD = "pad"                          # zeros past the source's own rows / cols

VISION_PREFIX = "model.visual."


def has_vision(index):
    return any(n.startswith(VISION_PREFIX) for n in index)


def vision_geometry(cfg):
    """`deep` is DeepStack's: the blocks after which a merger of its own reads
    the patches, in order (North's [8, 16, 24]; Qwen3.5 has none)."""
    vc = cfg["vision_config"]
    deep = [int(i) for i in vc.get("deepstack_visual_indexes") or ()]
    if deep != sorted(set(deep)) or any(not 0 <= i < int(vc["depth"]) for i in deep):
        raise SystemExit("qwen35 vision: deepstack layers %s are not distinct blocks "
                         "of %d, in order" % (deep, int(vc["depth"])))
    acts = {"gelu_pytorch_tanh": ACT_GELU_TANH, "gelu": ACT_GELU}
    if vc.get("hidden_act") not in acts:
        raise SystemExit("qwen35 vision: hidden_act %r" % vc.get("hidden_act"))
    rp = vc.get("rope_parameters") or {}
    side = int(round(int(vc["num_position_embeddings"]) ** 0.5))
    if side * side != int(vc["num_position_embeddings"]):
        raise SystemExit("qwen35 vision: %d position embeddings is not a square"
                         % vc["num_position_embeddings"])
    return dict(n_layers=int(vc["depth"]), hidden=int(vc["hidden_size"]),
                n_heads=int(vc["num_heads"]), intermediate=int(vc["intermediate_size"]),
                patch=int(vc["patch_size"]), temporal=int(vc["temporal_patch_size"]),
                merge=int(vc["spatial_merge_size"]), out_hidden=int(vc["out_hidden_size"]),
                pos_side=side, act=acts[vc["hidden_act"]],
                rope_theta=float(rp.get("rope_theta", 10000.0)),
                channels=int(vc.get("in_channels", 3)), deep=deep)


def plan_vision(cfg, preproc, max_tokens):
    """(params, entries) for the tower. `preproc` is the image processor's
    settings (convert.image_processor_config), which hold the normalisation
    and the minimum pixel count; the maximum is the engine's own budget,
    `max_tokens` image tokens."""
    g = vision_geometry(cfg)
    h, hd = g["hidden"], g["hidden"] // g["n_heads"]
    if g["hidden"] % g["n_heads"] or hd % 4:
        raise SystemExit("qwen35 vision: head width %s cannot split into two "
                         "rotary axes" % (g["hidden"] / g["n_heads"]))
    if g["channels"] != 3:
        raise SystemExit("qwen35 vision: %d input channels" % g["channels"])
    inter = -(-g["intermediate"] // 32) * 32
    m4 = h * g["merge"] ** 2
    unit = (g["patch"] * g["merge"]) ** 2
    size = preproc.get("size") or {}
    min_px = int(preproc.get("min_pixels") or size.get("shortest_edge") or 56 * 56)
    p = {}
    _u32(p, "v.n_layers", g["n_layers"])
    _u32(p, "v.hidden", h)
    _u32(p, "v.n_heads", g["n_heads"])
    _u32(p, "v.intermediate", inter)
    _u32(p, "v.patch", g["patch"])
    _u32(p, "v.merge", g["merge"])
    _u32(p, "v.out_hidden", g["out_hidden"])
    _u32(p, "v.pos_side", g["pos_side"])
    _u32(p, "v.act", g["act"])
    p["v.eps"] = 1e-6                    # nn.LayerNorm(eps=1e-6) in every block
    p["v.rope_theta"] = g["rope_theta"]
    for i in range(3):
        p["v.mean%d" % i] = float(preproc["image_mean"][i])
        p["v.std%d" % i] = float(preproc["image_std"][i])
    _u32(p, "v.min_tokens", max(1, min_px // unit))
    _u32(p, "v.max_tokens", max_tokens)

    V = VISION_PREFIX
    e = [Entry("v.patch", V + "patch_embed.proj.weight", V_PATCH,
               (h, 3 * g["patch"] ** 2), X_FOLD),
         Entry("v.patch_b", V + "patch_embed.proj.bias", F32, (1, h)),
         Entry("v.pos", V + "pos_embed.weight", F32, (g["pos_side"] ** 2, h))]
    pad = X_PAD if inter != g["intermediate"] else None
    for l in range(g["n_layers"]):
        b, n = V + "blocks.%d." % l, "v.l%d." % l
        e += [Entry(n + "ln1", b + "norm1.weight", F32, (1, h)),
              Entry(n + "ln1_b", b + "norm1.bias", F32, (1, h))]
        for i, s in enumerate("qkv"):
            e += [Entry(n + s, b + "attn.qkv.weight", V_MATRIX, (h, h), X_QKV[i]),
                  Entry(n + s + "_b", b + "attn.qkv.bias", F32, (1, h), X_QKV[i])]
        e += [Entry(n + "o", b + "attn.proj.weight", V_MATRIX, (h, h)),
              Entry(n + "o_b", b + "attn.proj.bias", F32, (1, h)),
              Entry(n + "ln2", b + "norm2.weight", F32, (1, h)),
              Entry(n + "ln2_b", b + "norm2.bias", F32, (1, h)),
              Entry(n + "fc1", b + "mlp.linear_fc1.weight", V_MATRIX, (inter, h), pad),
              Entry(n + "fc1_b", b + "mlp.linear_fc1.bias", F32, (1, inter), pad),
              Entry(n + "fc2", b + "mlp.linear_fc2.weight", V_MATRIX, (h, inter), pad),
              Entry(n + "fc2_b", b + "mlp.linear_fc2.bias", F32, (1, h))]
    e += [Entry("v.merge_ln", V + "merger.norm.weight", F32, (1, h)),
          Entry("v.merge_ln_b", V + "merger.norm.bias", F32, (1, h)),
          Entry("v.merge_fc1", V + "merger.linear_fc1.weight", V_MERGER, (m4, m4)),
          Entry("v.merge_fc1_b", V + "merger.linear_fc1.bias", F32, (1, m4)),
          Entry("v.merge_fc2", V + "merger.linear_fc2.weight", V_MERGER,
                (g["out_hidden"], m4)),
          Entry("v.merge_fc2_b", V + "merger.linear_fc2.bias", F32, (1, g["out_hidden"]))]
    # DeepStack's mergers have the merger's shape but norm the merged row, all
    # four patches at once, rather than each patch (use_postshuffle_norm). How
    # many the text half adds is its own param, image.deep; where each reads
    # is the tower's.
    for k, after in enumerate(g["deep"]):
        n, d = "v.deep%d." % k, V + "deepstack_merger_list.%d." % k
        _u32(p, n + "after", after)
        e += [Entry(n + "ln", d + "norm.weight", F32, (1, m4)),
              Entry(n + "ln_b", d + "norm.bias", F32, (1, m4)),
              Entry(n + "fc1", d + "linear_fc1.weight", V_MERGER, (m4, m4)),
              Entry(n + "fc1_b", d + "linear_fc1.bias", F32, (1, m4)),
              Entry(n + "fc2", d + "linear_fc2.weight", V_MERGER, (g["out_hidden"], m4)),
              Entry(n + "fc2_b", d + "linear_fc2.bias", F32, (1, g["out_hidden"]))]
    return p, e
