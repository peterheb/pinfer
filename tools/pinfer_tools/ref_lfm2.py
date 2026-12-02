"""The float64 numpy reference forward for the LFM2 / LFM2.5 / LFM3
architecture.

Same contract as ref_llama.py, and the same two modes:

    pinfer-tools ref model.pnf --ids 1,6,6423,708 --top 5
        from the .pnf's own quantized weights, so a disagreement with the
        engine is arithmetic and nothing else.

    pinfer-tools ref model.pnf --hf-dir dl/LFM2.5-350M --ids ... --top 5
        from the bf16 checkpoint, which says what the quantization cost.

Ten of the sixteen layers have no attention: a depthwise causal convolution
three taps wide, gated before and after by two more projections out of the same
in_proj. The tap order is the thing to get right and the thing a plausible-
looking output will not reveal, so it is written out below in the obvious form
rather than as a correlate/convolve call whose convention has to be looked up.

The rotation, the norm and the matrix reader are imported from ref_llama
rather than re-derived: one definition of the RoPE convention in the tree is
the point of having a reference at all.

LFM3 adds a sliding-window layer, a sigmoid gate per head and two post norms,
and its full layers rotate half the head. The two modes rotate those layers
two ways on purpose: from the checkpoint, transformers' proportional layout
(pairs (i, i + 64) of the whole head, the second half of the frequencies
zero), as the vendor's modeling code computes it; from the .pnf, core's
partial rotary over the lanes the converter moved. The modes agreeing on an
f32 file is the check that the lane move and the file's theta are right.

LFM2-MoE (LFM2.5-8B-A1B) replaces the MLP after its dense layers with a
mixture of experts, written here as modeling_lfm2_moe.py reads: a sigmoid
score per expert, plus a bias that only chooses, the top_k best chosen with
ties to the lower index, their unbiased scores over their sum plus 1e-6,
times routed_scale. The model runs its router in bf16; here it is float64
like everything else, so a near-tie in the expert choice is the one place
this reference and the model can part for a reason other than a bug.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from . import arch_lfm2, ref_llama, tokblob
from .ref_llama import Mat, apply_rope, linear, rmsnorm, rope_table


# ------------------------------------------------------------- providers ---

class PnfWeights(ref_llama.PnfWeights):
    """The .pnf's own weights. The layer mix and the conv width are params,
    and so is everything LFM3 adds."""

    def __init__(self, path):
        super().__init__(path)
        pr = self.p.params
        hd = pr["head_dim"]
        self.cfg.update(conv_width=pr["conv_width"],
                        kinds=[pr["l%d.kind" % l] for l in range(pr["n_layers"])],
                        gated=bool(pr.get("attn_gate", 0)),
                        sandwich=bool(pr.get("sandwich_norm", 0)),
                        window=int(pr.get("sliding_window", 0)),
                        moe=moe_of(pr),
                        # the file's ropes are core's: the first rope_dim lanes
                        ropes={arch_lfm2.KIND_ATTN: ("core", pr["rope_theta"],
                                                     int(pr.get("rope_dim", hd)), hd),
                               arch_lfm2.KIND_SLIDING: ("core", pr.get("rope_theta_sliding", 0.0),
                                                        hd, hd)})


def moe_of(pr):
    """A file's expert geometry, as arch/lfm2.c reads it, or None."""
    if not pr.get("n_experts"):
        return None
    return {k: pr[k] for k in ("n_experts", "top_k", "dense_layers", "expert_dim",
                               "routed_scale")}


def _expert_rows(W, l, e):
    """Expert e of layer l from a file's stacked tensors: [gate; up] [2F][H]
    and down [H][F]."""
    F, H = W.cfg["moe"]["expert_dim"], W.cfg["hidden"]
    return (W.mat("l%d.exp_gu" % l).get(e * 2 * F, (e + 1) * 2 * F),
            W.mat("l%d.exp_down" % l).get(e * H, (e + 1) * H))


PnfWeights.expert = _expert_rows


class HfWeights(ref_llama.HfWeights):
    """The bf16 checkpoint. Almost every geometry key is spelled differently
    from llama's, and `intermediate_size` is the width *before* the block
    adjustment the model applies, so none of it can be inherited."""

    NAMES = {"embedding": "model.embed_tokens.weight",
             "final_norm": "model.embedding_norm.weight",
             "attn_norm": "operator_norm.weight",
             "wq": "self_attn.q_proj.weight", "wk": "self_attn.k_proj.weight",
             "wv": "self_attn.v_proj.weight", "wo": "self_attn.out_proj.weight",
             "q_norm": "self_attn.q_layernorm.weight",
             "k_norm": "self_attn.k_layernorm.weight",
             "conv_in": "conv.in_proj.weight", "conv_w": "conv.conv.weight",
             "conv_out": "conv.out_proj.weight",
             "ffn_norm": "ffn_norm.weight", "w_gate": "feed_forward.w1.weight",
             "w_up": "feed_forward.w3.weight", "w_down": "feed_forward.w2.weight",
             "router": "feed_forward.gate.weight",
             "router_bias": "feed_forward.expert_bias"}

    # LFM3's spellings of the same tensors, and the three it adds
    NAMES_LFM3 = dict(NAMES, wo="self_attn.o_proj.weight",
                      q_norm="self_attn.q_norm.weight", k_norm="self_attn.k_norm.weight",
                      gate="self_attn.gate_proj.weight",
                      post_attn_norm="post_operator_norm.weight",
                      post_ffn_norm="post_ffn_norm.weight")

    def __init__(self, path):
        cfg = json.load(open(os.path.join(path, "config.json")))
        # A VL checkpoint (LFM2.5-VL, LFM3-VL) files its text model's config
        # under text_config and its tensors under model.language_model.,
        # where convert.py reads them too; its text half is this model
        self.vl = "text_config" in cfg
        if self.vl:
            cfg = cfg["text_config"]
        super().__init__(path, cfg)
        tj = json.load(open(os.path.join(path, "tokenizer.json")))
        lfm3 = arch_lfm2.is_lfm3(cfg)
        hd = self.cfg["head_dim"]
        if lfm3:
            self.NAMES = self.NAMES_LFM3
            theta, rot, theta_s = arch_lfm2.hf_rope_lfm3(cfg, hd)
            ropes = {arch_lfm2.KIND_ATTN: ("proportional", theta, rot, hd),
                     arch_lfm2.KIND_SLIDING: ("core", theta_s, hd, hd)}
        else:
            theta = arch_lfm2.hf_rope_theta(cfg)
            ropes = {arch_lfm2.KIND_ATTN: ("core", theta, hd, hd)}
        self.cfg.update(vocab=arch_lfm2.real_vocab(tokenizer_json=tj),
                        eps=cfg.get("norm_eps", cfg.get("block_norm_eps", 1e-5)),
                        theta=theta,
                        tied=bool(cfg.get("tie_embedding",
                                          cfg.get("tie_word_embeddings", True))),
                        conv_width=cfg.get("conv_L_cache", 3),
                        kinds=arch_lfm2.hf_kinds(cfg),
                        gated=lfm3, sandwich=lfm3 and bool(cfg.get("use_sandwich_norm")),
                        window=int(cfg.get("sliding_window") or 0) if lfm3 else 0,
                        ropes=ropes,
                        moe=arch_lfm2.moe_params(cfg) if arch_lfm2.is_moe(cfg) else None)

    def expert(self, l, e):
        """Expert e of layer l, read from its own three matrices: the
        checkpoint's layout, not the file's stacking."""
        p = "model.layers.%d.feed_forward.experts.%d." % (l, e)
        r = lambda w: self.st.rows(p + w + ".weight", 0, self.st.shape(p + w + ".weight")[0])
        return (np.concatenate([r("w1"), r("w3")]).astype(np.float64),
                r("w2").astype(np.float64))

    def _hf(self, name):
        hf, off, rows = super()._hf(name)
        if self.vl and hf.startswith("model."):
            hf = "model.language_model." + hf[len("model."):]
        return hf, off, rows

    def mat(self, name):
        if not name.endswith(".conv_w"):
            return super().mat(name)
        # nn.Conv1d holds the taps as [channels, 1, width]; the reader indexes
        # by the second axis, so read it flat and give it its real shape.
        hf = self._hf(name)[0]          # _hf answers (name, row0, rows)
        shape = self.st.shape(hf)
        ch, width = shape[0], shape[-1]
        a = self.st.rows(hf, 0, ch * width).astype(np.float64).reshape(ch, width)
        return Mat(ch, width, lambda r0, r1: a[r0:r1])


# ---------------------------------------------------------------- blocks ---

def rope_tables(T, spec):
    """cos and sin [T, n/2] and the n lanes they rotate, split-half over the
    first n lanes of a head. "core" is the engine's: n = rot lanes at
    1/theta^(2j/rot). "proportional" is transformers' as the LFM3 modeling
    code builds it: the whole head, its first rot/2 frequencies following
    the whole head's progression, 1/theta^(2i/head_dim), and zero after, so
    those lanes pass through."""
    kind, theta, rot, hd = spec
    if kind == "core":
        cos, sin = rope_table(T, rot, theta)
        return cos, sin, rot
    i = np.arange(hd // 2, dtype=np.float64)
    inv = np.where(i < rot // 2, float(theta) ** (-2.0 * i / hd), 0.0)
    ang = np.arange(T, dtype=np.float64)[:, None] * inv[None, :]
    return np.cos(ang), np.sin(ang), hd


def rotate(x, tables):
    cos, sin, n = tables
    if n == x.shape[-1]:
        return apply_rope(x, cos, sin)
    return np.concatenate([apply_rope(x[..., :n], cos, sin), x[..., n:]], axis=-1)


def lin(W, name, h, imatrix=None):
    """h @ W(name).T, and, when an importance matrix is being collected, the
    mean square of h per column into it under `name` - the .pnf's own tensor
    name, which is the key convert.py's Options.qw() looks up. The lane move
    on LFM3's wq and wk permutes rows, never columns, so their entries need no
    moving."""
    if imatrix is not None:
        ref_llama._imatrix_add(imatrix, name, h)
    return linear(W.mat(name), h)


def attention(W, l, h, c, tables, mask, imatrix=None):
    n_heads, n_kv, hd = c["n_heads"], c["n_kv_heads"], c["head_dim"]
    T = h.shape[0]
    q = lin(W, "l%d.wq" % l, h, imatrix).reshape(T, n_heads, hd)
    k = lin(W, "l%d.wk" % l, h, imatrix).reshape(T, n_kv, hd)
    v = lin(W, "l%d.wv" % l, h, imatrix).reshape(T, n_kv, hd)
    # One weight of head_dim, shared by every head, before the rotation.
    q = rotate(rmsnorm(q, W.vec("l%d.q_norm" % l), c["eps"]), tables)
    k = rotate(rmsnorm(k, W.vec("l%d.k_norm" % l), c["eps"]), tables)

    rep = n_heads // n_kv
    kh = np.transpose(np.repeat(k, rep, axis=1), (1, 0, 2))
    vh = np.transpose(np.repeat(v, rep, axis=1), (1, 0, 2))
    s = (np.transpose(q, (1, 0, 2)) @ np.transpose(kh, (0, 2, 1))) / np.sqrt(float(hd))
    s = s + mask
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    o = np.transpose((e / e.sum(-1, keepdims=True)) @ vh, (1, 0, 2))
    if c.get("gated"):
        # LFM3: each head's output times a sigmoid of one row of the gate,
        # read from the same normed input as q, k and v
        g = lin(W, "l%d.gate" % l, h, imatrix)
        o = o * (1.0 / (1.0 + np.exp(-g)))[:, :, None]
    return lin(W, "l%d.wo" % l, o.reshape(T, n_heads * hd), imatrix)


def masks(T, window):
    """The causal mask, and the sliding layers' one: a position sees itself
    and the window - 1 before it, transformers' sliding_window as the LFM3
    modeling code passes it and the engine's `jlo`."""
    full = np.triu(np.full((T, T), -np.inf), k=1)
    if not window:
        return full, None
    i, j = np.arange(T)[:, None], np.arange(T)[None, :]
    return full, np.where(i - j >= window, -np.inf, full)


def shortconv(W, l, h, width, imatrix=None):
    """in_proj yields B, C and the signal in that order; the signal is gated by
    B, convolved, then gated by C. No activation and no bias anywhere."""
    D = h.shape[1]
    bcx = lin(W, "l%d.conv_in" % l, h, imatrix)
    b, cc, x = bcx[:, :D], bcx[:, D:2 * D], bcx[:, 2 * D:]
    u = b * x
    w = W.mat("l%d.conv_w" % l).all()
    # Tap j multiplies position t - (width-1) + j, so the last tap is the
    # current position and positions before the start are zero.
    pad = np.concatenate([np.zeros((width - 1, D)), u])
    y = sum(w[:, j] * pad[j:j + u.shape[0]] for j in range(width))
    return lin(W, "l%d.conv_out" % l, cc * y, imatrix)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def route(moe, logits, bias):
    """One token's picks and weights from its router logits [E]: the top_k
    biased scores, ties to the lower index as torch.topk's, weighed by the
    unbiased scores normalized over the picks."""
    s = sigmoid(logits)
    top = np.argsort(-(s + bias), kind="stable")[:moe["top_k"]]
    w = s[top]
    return top, w / (w.sum() + 1e-6) * moe["routed_scale"]


def _imatrix_rows(acc, name, e, n_experts, h):
    """An expert's own importance: the inputs of the tokens routed to it,
    one row per expert, since an expert sees only those."""
    a = acc.get(name)
    if a is None:
        a = acc[name] = [np.zeros((n_experts, h.shape[1])), np.zeros(n_experts)]
    a[0][e] += (h * h).sum(axis=0)
    a[1][e] += h.shape[0]


def moe_ffn(W, l, h, c, imatrix=None):
    """The mixture after LFM2-MoE's dense layers, on the normed h [T][H]."""
    moe = c["moe"]
    F = moe["expert_dim"]
    logits = linear(W.mat("l%d.router" % l), h)
    bias = W.vec("l%d.router_bias" % l)
    picks = [route(moe, logits[t], bias) for t in range(h.shape[0])]
    out = np.zeros_like(h)
    for e in sorted({int(i) for top, _ in picks for i in top}):
        tok = [t for t, (top, _) in enumerate(picks) if e in top]
        wt = np.array([picks[t][1][list(picks[t][0]).index(e)] for t in tok])
        gu, dn = W.expert(l, e)
        a = h[tok] @ gu.T
        g = (a[:, :F] / (1.0 + np.exp(-a[:, :F]))) * a[:, F:]
        if imatrix is not None:
            _imatrix_rows(imatrix, "l%d.exp_gu" % l, e, moe["n_experts"], h[tok])
            _imatrix_rows(imatrix, "l%d.exp_down" % l, e, moe["n_experts"], g)
        out[tok] += wt[:, None] * (g @ dn.T)
    return out


def geometry(c, T):
    """The ropes and masks of a T-position sequence, per layer kind."""
    tables = {k: rope_tables(T, spec) for k, spec in c["ropes"].items() if k in c["kinds"]}
    full, sliding = masks(T, c.get("window", 0))
    return tables, {arch_lfm2.KIND_ATTN: full, arch_lfm2.KIND_SLIDING: sliding}


def layer(W, l, x, c, geo, imatrix=None):
    """Layer l on the stream x [T][H]: the operator, then the MLP or the
    experts, each added back."""
    eps, k = c["eps"], c["kinds"][l]
    tables, mask = geo
    h = rmsnorm(x, W.vec("l%d.attn_norm" % l), eps)
    op = (attention(W, l, h, c, tables[k], mask[k], imatrix) if k != arch_lfm2.KIND_CONV
          else shortconv(W, l, h, c["conv_width"], imatrix))
    # LFM3's sandwich: each branch normed again before the residual add
    if c.get("sandwich"):
        op = rmsnorm(op, W.vec("l%d.post_attn_norm" % l), eps)
    x = x + op
    h = rmsnorm(x, W.vec("l%d.ffn_norm" % l), eps)
    if c.get("moe") and l >= c["moe"]["dense_layers"]:
        f = moe_ffn(W, l, h, c, imatrix)
    else:
        g = lin(W, "l%d.w_gate" % l, h, imatrix)
        u = lin(W, "l%d.w_up" % l, h, imatrix)
        f = lin(W, "l%d.w_down" % l, (g / (1.0 + np.exp(-g))) * u, imatrix)
    if c.get("sandwich"):
        f = rmsnorm(f, W.vec("l%d.post_ffn_norm" % l), eps)
    return x + f


class LayerCache:
    """A provider's weights for one layer at a time, held at f32 once read:
    the imatrix runs every chunk through a layer before the next, so a
    24B checkpoint on a slow disk is read once rather than once a chunk."""

    def __init__(self, W):
        self.W, self.cfg, self.l, self.mats, self.exps = W, W.cfg, None, {}, {}

    def at(self, l):
        if l != self.l:
            self.l, self.mats, self.exps = l, {}, {}

    def mat(self, name):
        if name not in self.mats:
            self.mats[name] = self.W.mat(name).all().astype(np.float32)
        a = self.mats[name]
        return Mat(a.shape[0], a.shape[1], lambda r0, r1: a[r0:r1].astype(np.float64))

    def vec(self, name):
        return self.mat(name).all().reshape(-1)

    def expert(self, l, e):
        if e not in self.exps:
            self.exps[e] = tuple(a.astype(np.float32) for a in self.W.expert(l, e))
        return tuple(a.astype(np.float64) for a in self.exps[e])


def forward(W, ids, hidden_states=False, steer=None, head=True, imatrix=None):
    """Logits [T, vocab], and optionally the residual stream at every hook
    point, [n_layers + 1][T][hidden] — hs[0] is the embedding output and
    hs[l + 1] is the stream after layer l's FFN residual add, the single hook
    point of SPEC section 8.1 and HuggingFace's output_hidden_states[l + 1]
    for every l but the last, where transformers reports the post-norm tensor
    instead. The block mix does not change any of that: a conv layer and an
    attention layer end in the same FFN and the same residual add.

    `steer` is {layer: vector}, already multiplied by every scale, added at
    that hook point, which is where the engine adds it. `head=False` stops
    before the output projection, which is most of the work when only the
    hidden states or the importance matrix are wanted: `imatrix` is
    ref_llama._imatrix_add's accumulator, and the head's entry in it is the
    head's input.
    """
    c = W.cfg
    T = len(ids)
    eps = c["eps"]
    x = W.embed(ids)
    geo = geometry(c, T)
    hs = [x.copy()] if hidden_states else None

    for l in range(c["n_layers"]):
        x = layer(W, l, x, c, geo, imatrix)

        # The hook point, and the only one: after the FFN residual add.
        if steer is not None and l in steer:
            x = x + steer[l]
        if hidden_states:
            hs.append(x.copy())

    if imatrix is not None:
        ref_llama._imatrix_add(imatrix, "embedding" if c["tied"] else "lm_head",
                               rmsnorm(x, W.vec("final_norm"), eps))
    if not head:
        return (None, np.stack(hs)) if hidden_states else None
    x = rmsnorm(x, W.vec("final_norm"), eps)
    head = W.mat("embedding" if c["tied"] else "lm_head")
    # The embedding is padded out to a power of two and the rows past the
    # tokenizer's last token were never trained; the engine trims them too.
    head.rows = min(head.rows, c["vocab"])
    logits = linear(head, x)
    return (logits, np.stack(hs)) if hidden_states else logits


def collect_imatrix(model, ids, hf_dir=None, chunk=512, max_chunks=32, hf_config=None,
                    log=None):
    """{tensor name: float32 [cols]}, the mean squared input activation per
    column over `ids` - llama.cpp's imatrix definition, and what
    kquant.py's encoders take as `qw`. Run from the bf16 checkpoint
    (`hf_dir`) so the statistics are the unquantized model's."""
    if hf_config:
        # every rope setting is read from --hf-dir's own config.json, as
        # convert.py reads it; there is no second config to take one from
        raise SystemExit("imatrix: lfm2 takes its RoPE from --hf-dir's config.json;"
                         " --hf-config has nothing to add")
    W = HfWeights(hf_dir) if hf_dir else PnfWeights(model)
    acc = {}
    n = min(max_chunks, len(ids) // chunk)
    # layer by layer over every chunk, each chunk its own sequence: the same
    # sums as one forward a chunk, with each layer's weights read once
    c = W.cfg
    geo = geometry(c, chunk)
    xs = [W.embed(ids[i * chunk:(i + 1) * chunk]) for i in range(n)]
    L = LayerCache(W)
    for l in range(c["n_layers"]):
        L.at(l)
        xs = [layer(L, l, x, c, geo, acc) for x in xs]
        if log:
            log("  imatrix layer %d/%d (%d chunks of %d)" % (l + 1, c["n_layers"], n, chunk))
    L.at(None)
    for x in xs:
        ref_llama._imatrix_add(acc, "embedding" if c["tied"] else "lm_head",
                               rmsnorm(x, W.vec("final_norm"), c["eps"]))
    out = {}
    for k, (s, n) in acc.items():
        if np.ndim(n):
            # per expert; one no calibration token chose takes the layer's
            # pooled mean, which is what it would see if it were chosen
            pooled = s.sum(0) / max(n.sum(), 1)
            s = np.where(n[:, None] > 0, s / np.maximum(n, 1)[:, None], pooled)
            out[k] = s.astype(np.float32)
        else:
            out[k] = (s / max(n, 1)).astype(np.float32)
    return out


# ------------------------------------------------------------------- run ---

def run(model, ids_s, top, arch=None, hf_dir=None, save_logits=None,
        steer=None, steer_scale=1.0, save_hidden=None, all_logits=False):
    ids = [int(t) for t in ids_s.replace(",", " ").split()]
    if hf_dir or os.path.isdir(model):
        W = HfWeights(hf_dir or model)
    else:
        W = PnfWeights(model)
        if arch and arch != W.p.arch:
            raise SystemExit("%s is arch %r, not %r" % (model, W.p.arch, arch))
    sv, _ = ref_llama.load_adapters(model, steer, steer_scale)
    out = forward(W, ids, hidden_states=save_hidden is not None, steer=sv)
    if save_hidden is not None:
        allo, hs = out
        np.save(save_hidden, hs.astype(np.float32))
    else:
        allo = out
    logits = allo[-1]
    if save_logits:
        np.save(save_logits, (allo if all_logits else logits).astype(np.float32))
    k = min(top, logits.shape[0])
    order = np.argsort(-logits)[:k]
    lse = float(np.log(np.exp(logits - logits.max()).sum()) + logits.max())
    out = {"model": W.name, "source": W.source, "n_tokens": len(ids),
           "top": [{"id": int(i), "logit": float(logits[i]),
                    "logprob": float(logits[i] - lse),
                    "prob": float(np.exp(logits[i] - lse)),
                    "piece": W.piece(int(i))} for i in order]}
    json.dump(out, sys.stdout, indent=2, ensure_ascii=False)
    print()
    return 0


def greedy(model, ids, n, hf_dir=None):
    """Twenty tokens of greedy decode: the cheapest test that the whole block
    is assembled right, because a swapped conv gate or a missing q norm gives
    fluent-looking garbage rather than an answer."""
    W = HfWeights(hf_dir or model) if (hf_dir or os.path.isdir(model)) else PnfWeights(model)
    seq = list(ids)
    for _ in range(n):
        seq.append(int(np.argmax(forward(W, seq)[-1])))
    return seq[len(ids):], "".join(W.piece(t) for t in seq[len(ids):])


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="ref_lfm2")
    ap.add_argument("model", help="a .pnf, or an HF checkpoint directory")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--hf-dir", default=None)
    ap.add_argument("--save-logits", default=None)
    ap.add_argument("--hidden", default=None)
    ap.add_argument("--steer", default=None)
    ap.add_argument("--steer-scale", type=float, default=1.0)
    ap.add_argument("--gen", type=int, default=0)
    a = ap.parse_args(argv)
    ids = [int(t) for t in a.ids.replace(",", " ").split()]
    if a.gen:
        toks, text = greedy(a.model, ids, a.gen, a.hf_dir)
        print("%s\n%s" % (toks, text), file=sys.stderr)
    return run(a.model, a.ids, a.top, None, a.hf_dir, a.save_logits,
               a.steer, a.steer_scale, a.hidden)


if __name__ == "__main__":
    sys.exit(main())
