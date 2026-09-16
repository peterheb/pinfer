"""The float64 numpy reference forward for the LFM2 / LFM2.5 architecture.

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
    """The .pnf's own weights. The layer mix and the conv width are params."""

    def __init__(self, path):
        super().__init__(path)
        pr = self.p.params
        self.cfg.update(conv_width=pr["conv_width"],
                        kinds=[pr["l%d.kind" % l] for l in range(pr["n_layers"])])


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
             "w_up": "feed_forward.w3.weight", "w_down": "feed_forward.w2.weight"}

    def __init__(self, path):
        super().__init__(path)
        cfg = json.load(open(os.path.join(path, "config.json")))
        tj = json.load(open(os.path.join(path, "tokenizer.json")))
        self.cfg.update(vocab=arch_lfm2.real_vocab(tokenizer_json=tj),
                        eps=cfg.get("norm_eps", cfg.get("block_norm_eps", 1e-5)),
                        theta=arch_lfm2.hf_rope_theta(cfg),
                        tied=bool(cfg.get("tie_embedding",
                                          cfg.get("tie_word_embeddings", True))),
                        conv_width=cfg.get("conv_L_cache", 3),
                        kinds=arch_lfm2.hf_kinds(cfg))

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

def attention(W, l, h, c, cos, sin, mask):
    n_heads, n_kv, hd = c["n_heads"], c["n_kv_heads"], c["head_dim"]
    T = h.shape[0]
    q = linear(W.mat("l%d.wq" % l), h).reshape(T, n_heads, hd)
    k = linear(W.mat("l%d.wk" % l), h).reshape(T, n_kv, hd)
    v = linear(W.mat("l%d.wv" % l), h).reshape(T, n_kv, hd)
    # One weight of head_dim, shared by every head, before the rotation.
    q = apply_rope(rmsnorm(q, W.vec("l%d.q_norm" % l), c["eps"]), cos, sin)
    k = apply_rope(rmsnorm(k, W.vec("l%d.k_norm" % l), c["eps"]), cos, sin)

    rep = n_heads // n_kv
    kh = np.transpose(np.repeat(k, rep, axis=1), (1, 0, 2))
    vh = np.transpose(np.repeat(v, rep, axis=1), (1, 0, 2))
    s = (np.transpose(q, (1, 0, 2)) @ np.transpose(kh, (0, 2, 1))) / np.sqrt(float(hd))
    s = s + mask
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    o = np.transpose((e / e.sum(-1, keepdims=True)) @ vh, (1, 0, 2))
    return linear(W.mat("l%d.wo" % l), o.reshape(T, n_heads * hd))


def shortconv(W, l, h, width):
    """in_proj yields B, C and the signal in that order; the signal is gated by
    B, convolved, then gated by C. No activation and no bias anywhere."""
    D = h.shape[1]
    bcx = linear(W.mat("l%d.conv_in" % l), h)
    b, cc, x = bcx[:, :D], bcx[:, D:2 * D], bcx[:, 2 * D:]
    u = b * x
    w = W.mat("l%d.conv_w" % l).all()
    # Tap j multiplies position t - (width-1) + j, so the last tap is the
    # current position and positions before the start are zero.
    pad = np.concatenate([np.zeros((width - 1, D)), u])
    y = sum(w[:, j] * pad[j:j + u.shape[0]] for j in range(width))
    return linear(W.mat("l%d.conv_out" % l), cc * y)


def forward(W, ids, hidden_states=False, steer=None, head=True):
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
    hidden states are wanted.
    """
    c = W.cfg
    T = len(ids)
    eps = c["eps"]
    x = W.embed(ids)
    cos, sin = rope_table(T, c["head_dim"], c["theta"])
    mask = np.triu(np.full((T, T), -np.inf), k=1)
    hs = [x.copy()] if hidden_states else None

    for l in range(c["n_layers"]):
        h = rmsnorm(x, W.vec("l%d.attn_norm" % l), eps)
        x = x + (attention(W, l, h, c, cos, sin, mask)
                 if c["kinds"][l] == arch_lfm2.KIND_ATTN
                 else shortconv(W, l, h, c["conv_width"]))
        h = rmsnorm(x, W.vec("l%d.ffn_norm" % l), eps)
        g = linear(W.mat("l%d.w_gate" % l), h)
        u = linear(W.mat("l%d.w_up" % l), h)
        x = x + linear(W.mat("l%d.w_down" % l), (g / (1.0 + np.exp(-g))) * u)

        # The hook point, and the only one: after the FFN residual add.
        if steer is not None and l in steer:
            x = x + steer[l]
        if hidden_states:
            hs.append(x.copy())

    if not head:
        return (None, np.stack(hs)) if hidden_states else None
    x = rmsnorm(x, W.vec("final_norm"), eps)
    head = W.mat("embedding" if c["tied"] else "lm_head")
    # The embedding is padded out to a power of two and the rows past the
    # tokenizer's last token were never trained; the engine trims them too.
    head.rows = min(head.rows, c["vocab"])
    logits = linear(head, x)
    return (logits, np.stack(hs)) if hidden_states else logits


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
