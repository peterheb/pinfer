"""Ling 3.0 (BailingMoeV3, `bailing_hybrid`): what the converter and the
reference need to know about this architecture.

A 24-layer hybrid, in blocks of four: three Kimi Delta Attention layers (a
gated delta rule whose decay is per channel rather than per head) and one
multi-head latent attention layer. Every layer but the first replaces its MLP
with a mixture of experts: 128 routed experts of width 512, eight chosen per
token from the best four of eight groups, plus one shared expert.

Every canonical tensor is described here as a recipe: which checkpoint rows,
in which order, with which transform. convert.py writes the bytes and
ref_ling3.py reads the same recipes, so the two cannot disagree about a
permutation without both being wrong in the same way - which is why the
reference is also checked against llama.cpp's port, an independent reading
of the same checkpoint.

The transforms, all of them exact:

  * **the rope lanes de-interleaved.** MLA rotates the last 64 lanes of q
    and a 64-lane k shared by every head, with the *interleaved* convention
    (lane 2i pairs with 2i + 1). The rows that produce those lanes are
    reordered to [0, 2, ..., 62, 1, 3, ..., 63], after which the rotation is
    the split-half one the engine has, and q.k is unchanged because both
    sides move together.
  * **the rope lanes moved to the front of each head.** The engine rotates
    the first `rope_dim` lanes of a head. q's head is [nope 128 | rope 64];
    its rows are reordered to [rope 64 | nope 128], and k is assembled in
    the same order, so again q.k is the same sum in a different order.
  * **v padded to q's width.** The engine's attention has one head width;
    q.k is 192 lanes and v is 128. v gains 64 zero lanes per head and wo
    gains the matching 64 zero columns, which adds exactly nothing. The
    scale stays 1/sqrt(192), which is the model's own (qk_head_dim ** -0.5).
  * **the shared expert as a 129th expert.** It is an MLP of the same width
    as a routed one, applied to every token with weight 1, so it is stored
    as one more expert in the same stacked tensors and the engine always
    selects it.
  * **gate and up stacked per expert.** Expert e's 1024 rows of `exp_gu` are
    its 512 gate rows then its 512 up rows, one matmul per expert.
  * **exp on A_log.** The decay's log is `lower * sigmoid(exp(A_log) * (f +
    dt))`; storing exp(A_log) makes it one multiply.
"""
from __future__ import annotations

import numpy as np

from . import tokblob

KIND_ATTN, KIND_KDA = 0, 3        # core/pnf.h: l<N>.kind (3: linear attention)

PRETOK_QWEN2 = tokblob.PRETOK_QWEN2  # tokdata.h PN_PRETOK_QWEN2: the same alternation, NFC
CHAT_LING3 = tokblob.CHAT_LING3    # tokdata.h PN_CHAT_LING3, one number in one place

BOS_NAME = None
EOS_NAMES = ("<|role_end|>", "<|endoftext|>")

HF_LAYER = "model.layers.%d."


def geometry(cfg):
    n_layers = int(cfg["num_hidden_layers"])
    group = int(cfg["layer_group_size"])
    kinds = [KIND_ATTN if ((l + 1) % group == 0 or l >= n_layers // group * group)
             else KIND_KDA for l in range(n_layers)]
    g = dict(n_layers=n_layers, hidden=int(cfg["hidden_size"]),
             vocab=int(cfg["vocab_size"]), eps=float(cfg["rms_norm_eps"]),
             n_heads=int(cfg["num_attention_heads"]),
             # KDA: one head width for q, k and v
             lin_dim=int(cfg["head_dim"]), conv_width=int(cfg["short_conv_kernel_size"]),
             kda_lower=float(cfg["kda_lower_bound"]),
             # MLA
             q_rank=int(cfg["q_lora_rank"]), kv_rank=int(cfg["kv_lora_rank"]),
             nope=int(cfg["qk_nope_head_dim"]), rope=int(cfg["qk_rope_head_dim"]),
             v_dim=int(cfg["v_head_dim"]), theta=float(cfg["rope_theta"]),
             # MLP and experts
             intermediate=int(cfg["intermediate_size"]),
             dense_layers=int(cfg["first_k_dense_replace"]),
             n_experts=int(cfg["num_experts"]), top_k=int(cfg["num_experts_per_tok"]),
             n_group=int(cfg["n_group"]), topk_group=int(cfg["topk_group"]),
             expert_dim=int(cfg["moe_intermediate_size"]),
             shared_dim=int(cfg["moe_shared_expert_intermediate_size"]) * int(cfg["num_shared_experts"]),
             routed_scale=float(cfg["routed_scaling_factor"]),
             norm_topk=bool(cfg["norm_topk_prob"]),
             tied=bool(cfg.get("tie_word_embeddings", False)),
             kinds=kinds)
    g["qk_dim"] = g["nope"] + g["rope"]           # the engine's MLA head width
    if cfg.get("rope_scaling"):
        raise SystemExit("ling3: rope_scaling is not handled")
    if not cfg.get("rope_interleave", False):
        raise SystemExit("ling3: only the interleaved MLA rotation is handled")
    if cfg.get("gated_attention_proj_granularity_type") != "head_wise":
        raise SystemExit("ling3: only the head-wise MLA gate is handled")
    if not cfg.get("no_kda_lora", True) or cfg.get("use_qkv_bias") or cfg.get("use_bias"):
        raise SystemExit("ling3: KDA LoRA gates and biases are not handled")
    if g["shared_dim"] != g["expert_dim"]:
        raise SystemExit("ling3: the shared expert is stored as a routed one and must be as wide")
    if cfg.get("score_function", "sigmoid") != "sigmoid" or cfg.get("topk_method") != "noaux_tc":
        raise SystemExit("ling3: only sigmoid, group-limited routing is handled")
    # The rest of the config's switches, each at the one value the engine and
    # ref_ling3.py implement (Ling-3.0-tiny's). A checkpoint that flips one
    # would convert cleanly and compute something else, so it stops here.
    want = {"norm_topk_prob": True, "kda_safe_gate": True,
            "moe_router_enable_expert_bias": True, "scale_router_input": False,
            "use_nGPT": False, "value_norm": False, "up_proj_norm": False,
            "use_mla_nope": False, "use_kda_lora": False, "linear_silu": True,
            "num_shared_experts": 1, "group_norm_size": 1, "num_nextn_predict_layers": 0}
    off = {k: cfg.get(k) for k, v in want.items() if k in cfg and cfg[k] != v}
    if off:
        raise SystemExit("ling3: config values this converter does not implement: %s" % off)
    if n_layers % group:
        raise SystemExit("ling3: %d layers do not fill groups of %d" % (n_layers, group))
    return g


# ---------------------------------------------------------------- recipes --

def rope_perm(n):
    """Interleaved pairs (2i, 2i+1) to split halves (i, i + n/2)."""
    return np.concatenate([np.arange(0, n, 2), np.arange(1, n, 2)])


class Recipe:
    """A canonical tensor as checkpoint rows: `segs` is a list of
    (hf_name, source rows) in output order, each source an index array.
    `xform` is applied to the assembled rows; `pad_to` widens each group of
    `pad_group` columns to `pad_to` with zeros (wo, for v's padding)."""

    __slots__ = ("rows", "cols", "segs", "xform", "flat", "pad")

    def __init__(self, cols, segs, xform=None, flat=False, pad=None):
        self.cols, self.segs, self.xform, self.flat, self.pad = cols, segs, xform, flat, pad
        self.rows = sum(len(r) for _, r in segs)


def _r(n, off=0):
    return np.arange(off, off + n)


def recipe(g, name, shape_of):
    """The Recipe for canonical `name`. shape_of(hf) gives a checkpoint
    tensor's shape, for the few whose width is read rather than computed."""
    H, D = g["hidden"], g["n_heads"]
    if name == "embedding":
        return Recipe(H, [("model.word_embeddings.weight", _r(g["vocab"]))])
    if name == "lm_head":
        return Recipe(H, [("lm_head.weight", _r(g["vocab"]))])
    if name == "final_norm":
        return Recipe(1, [("model.norm.weight", _r(H))], flat=True)
    l, leaf = name.split(".", 1)
    l = int(l[1:])
    p = HF_LAYER % l
    a = p + "attention."
    vec = lambda hf, n: Recipe(1, [(hf, _r(n))], flat=True)
    if leaf == "attn_norm":
        return vec(p + "input_layernorm.weight", H)
    if leaf == "ffn_norm":
        return vec(p + "post_attention_layernorm.weight", H)

    # ---- KDA
    ld = g["lin_dim"]
    wd = D * ld
    if leaf == "lin_qkv":
        return Recipe(H, [(a + "q_proj.weight", _r(wd)), (a + "k_proj.weight", _r(wd)),
                          (a + "v_proj.weight", _r(wd))])
    if leaf == "conv_w":
        K = g["conv_width"]
        return Recipe(K, [(a + "q_conv1d.weight", _r(wd)), (a + "k_conv1d.weight", _r(wd)),
                          (a + "v_conv1d.weight", _r(wd))], flat=True)
    if leaf == "lin_f":
        return Recipe(H, [(a + "f_proj.weight", _r(wd))])
    if leaf == "lin_b":
        return Recipe(H, [(a + "b_proj.weight", _r(D))])
    if leaf == "lin_A":
        return Recipe(1, [(a + "A_log", _r(D))], xform=np.exp, flat=True)
    if leaf == "lin_dt":
        return vec(a + "dt_bias", wd)
    if leaf == "lin_z":
        return Recipe(H, [(a + "g_proj.weight", _r(wd))])
    if leaf == "lin_norm":
        return vec(a + "o_norm.weight", ld)
    if leaf == "lin_out":
        return Recipe(wd, [(a + "o_proj.weight", _r(H))])

    # ---- MLA
    nope, rope, vd, qk = g["nope"], g["rope"], g["v_dim"], g["qk_dim"]
    rp = rope_perm(rope)
    if leaf == "q_a":
        return Recipe(H, [(a + "q_a_proj.weight", _r(g["q_rank"]))])
    if leaf == "q_a_norm":
        return vec(a + "q_a_layernorm.weight", g["q_rank"])
    if leaf == "q_b":
        # per head [rope, de-interleaved | nope], from [nope | rope interleaved]
        rows = np.concatenate([np.concatenate([h * qk + nope + rp, h * qk + _r(nope)])
                               for h in range(D)])
        return Recipe(g["q_rank"], [(a + "q_b_proj.weight", rows)])
    if leaf == "kv_a":          # the compressed kv: the first kv_rank rows
        return Recipe(H, [(a + "kv_a_proj_with_mqa.weight", _r(g["kv_rank"]))])
    if leaf == "k_pe":          # the shared rotated k: the last rope rows
        return Recipe(H, [(a + "kv_a_proj_with_mqa.weight", g["kv_rank"] + rp)])
    if leaf == "kv_a_norm":
        return vec(a + "kv_a_layernorm.weight", g["kv_rank"])
    if leaf in ("k_b", "v_b"):
        # kv_b's rows are per head [k nope | v]
        off = 0 if leaf == "k_b" else nope
        n = nope if leaf == "k_b" else vd
        rows = np.concatenate([h * (nope + vd) + off + _r(n) for h in range(D)])
        return Recipe(g["kv_rank"], [(a + "kv_b_proj.weight", rows)])
    if leaf == "attn_gate":
        return Recipe(H, [(a + "g_proj.weight", _r(D))])
    if leaf == "wo":
        return Recipe(D * qk, [(a + "dense.weight", _r(H))], pad=(vd, qk))

    # ---- MLP: dense, or the experts
    m = p + "mlp."
    I = g["intermediate"]
    if leaf == "w_gate":
        return Recipe(H, [(m + "gate_proj.weight", _r(I))])
    if leaf == "w_up":
        return Recipe(H, [(m + "up_proj.weight", _r(I))])
    if leaf == "w_down":
        return Recipe(I, [(m + "down_proj.weight", _r(H))])
    if leaf == "router":
        return Recipe(H, [(m + "gate.weight", _r(g["n_experts"]))])
    if leaf == "router_bias":
        return vec(m + "gate.expert_bias", g["n_experts"])
    E, F = g["n_experts"], g["expert_dim"]
    ex = lambda e: (m + "experts.%d." % e) if e < E else (m + "shared_experts.")
    if leaf == "exp_gu":
        segs = []
        for e in range(E + 1):
            segs += [(ex(e) + "gate_proj.weight", _r(F)), (ex(e) + "up_proj.weight", _r(F))]
        return Recipe(H, segs)
    if leaf == "exp_down":
        return Recipe(F, [(ex(e) + "down_proj.weight", _r(H)) for e in range(E + 1)])
    raise KeyError(name)


def layer_leaves(g, l):
    """The canonical leaves layer l carries, in file order."""
    out = ["attn_norm"]
    if g["kinds"][l] == KIND_KDA:
        out += ["lin_qkv", "conv_w", "lin_f", "lin_b", "lin_A", "lin_dt", "lin_z",
                "lin_norm", "lin_out"]
    else:
        out += ["q_a", "q_a_norm", "q_b", "kv_a", "k_pe", "kv_a_norm", "k_b", "v_b",
                "attn_gate", "wo"]
    out += ["ffn_norm"]
    if l < g["dense_layers"]:
        out += ["w_gate", "w_up", "w_down"]
    else:
        out += ["router", "router_bias", "exp_gu", "exp_down"]
    return out


# Roles: f32 for everything that is not a big matrix, or that the model
# itself keeps in fp32 (the router, and the per-head KDA scalars).
F32_LEAVES = frozenset(("attn_norm", "ffn_norm", "final_norm", "conv_w", "lin_b",
                        "lin_A", "lin_dt", "lin_norm", "q_a_norm", "kv_a_norm",
                        "attn_gate", "router", "router_bias"))


def read_rows(st, rc: Recipe, r0, r1):
    """Rows [r0, r1) of the recipe, float32, assembled from the checkpoint."""
    out = np.empty((r1 - r0, rc.cols if not rc.pad else rc.cols), np.float32)
    pos = 0
    w = 0
    for hf, idx in rc.segs:
        n = len(idx)
        lo, hi = max(r0, pos), min(r1, pos + n)
        if lo < hi:
            sel = idx[lo - pos:hi - pos]
            if rc.flat:
                shape = st.shape(hf)
                per = int(np.prod(shape[1:])) if len(shape) > 1 else 1
                flatv = st.rows(hf, 0, int(np.prod(shape)), cols=1).reshape(-1, per)
                a = flatv[sel]
            else:
                s0, s1 = int(sel.min()), int(sel.max()) + 1
                a = st.rows(hf, s0, s1)[sel - s0]
            if rc.pad:
                grp, to = rc.pad
                k = a.shape[1] // grp
                b = np.zeros((a.shape[0], k, to), np.float32)
                b[:, :, :grp] = a.reshape(a.shape[0], k, grp)
                a = b.reshape(a.shape[0], k * to)
            out[lo - r0:hi - r0] = a
        pos += n
    if rc.xform is not None:
        out = rc.xform(out.astype(np.float64)).astype(np.float32)
    return out
