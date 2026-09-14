"""The float64 numpy reference forward for the Spark-X2.5 architecture.

Same contract as ref_llama.py, and the same two modes:

    pinfer-tools ref model.pnf --ids 0,130972,198,6903 --top 5
        from the .pnf's own quantized weights, so a disagreement with the
        engine is arithmetic and nothing else.

    pinfer-tools ref model.pnf --hf-dir dl/Spark-X2.5-1.7B --ids ... --top 5
        from the bf16 checkpoint, which says what the quantization cost.

Three things separate this from a llama block, and all three are per layer
rather than per model:

  * layer_types repeats [sliding, sliding, sliding, full]. A sliding layer
    sees no further back than `sliding_window` positions, which here is a
    second mask and in the engine is a ring that never grows.
  * RoPE differs with the layer type in both theta and width. A sliding layer
    rotates the whole head with theta 10^4; a full layer rotates the first
    quarter of it with theta 5x10^6 and passes the rest through untouched.
  * every head carries a scalar output gate, sigmoid(x . gate[h]), applied to
    that head's attention output before wo, and the MLP is GeGLU with the
    exact erf gelu rather than SwiGLU.

q, k and v ship fused as one q_k_v_proj in the checkpoint. The converter
splits them by row range, so the .pnf side reads three matrices and the
checkpoint side reads three row ranges of one; that difference is confined to
HfWeights.mat and nothing below it knows.

The rotation, the norm and the matrix reader are imported from ref_llama
rather than re-derived: one definition of the RoPE convention in the tree is
the point of having a reference at all.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from . import ref_llama
from .ref_llama import Mat, apply_rope, linear, rmsnorm, rope_table

_erf = np.frompyfunc(math.erf, 1, 1)


def gelu(x):
    """The exact gelu, which is what ACT2FN["gelu"] and the engine's geluf
    both are. The tanh approximation differs from it by ~1e-3 at the knee,
    which is larger than the agreement this reference is here to assert."""
    return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)).astype(np.float64))


# ------------------------------------------------------------- providers ---

class PnfWeights(ref_llama.PnfWeights):
    """The .pnf's own weights. The layer types and both RoPE settings are
    params, and `l<N>.kind` is 1 for a sliding layer and 0 for a full one."""

    def config(self, pr):
        c = ref_llama.geometry(pr)
        c.update(intermediate=pr["intermediate"], window=pr["sliding_window"],
                 theta_full=pr["rope_theta_full"],
                 theta_sliding=pr["rope_theta_sliding"],
                 rotary_full=pr["rotary_full"],
                 rotary_sliding=pr["rotary_sliding"],
                 kinds=[pr["l%d.kind" % l] for l in range(pr["n_layers"])])
        return c


class HfWeights(ref_llama.HfWeights):
    """The bf16 checkpoint. Every leaf is spelled differently from llama's,
    and q/k/v are one fused matrix."""

    NAMES = {"embedding": "model.embedding.weight", "lm_head": "lm_head.weight",
             "final_norm": "model.norm.weight",
             "attn_norm": "input_layernorm.weight",
             "wq": "self_attn.q_k_v_proj.weight",
             "wk": "self_attn.q_k_v_proj.weight",
             "wv": "self_attn.q_k_v_proj.weight",
             "gate": "self_attn.g_proj.weight",
             "wo": "self_attn.out_proj.weight",
             "ffn_norm": "post_attention_layernorm.weight",
             "w_gate": "mlp.gate_proj.weight", "w_up": "mlp.up_proj.weight",
             "w_down": "mlp.down_proj.weight"}

    def __init__(self, path):
        super().__init__(path)
        cfg = json.load(open(os.path.join(path, "config.json")))
        rp = cfg.get("rope_parameters", {})
        full, slid = rp.get("full_attention", {}), rp.get("sliding_attention", {})
        self.cfg.update(intermediate=cfg["intermediate_size"],
                        window=cfg.get("sliding_window", 512),
                        theta_full=full.get("rope_theta", 5000000.0),
                        theta_sliding=slid.get("rope_theta", 10000.0),
                        rotary_full=full.get("partial_rotary_factor", 0.25),
                        rotary_sliding=slid.get("partial_rotary_factor", 1.0),
                        kinds=[0 if t == "full_attention" else 1
                               for t in cfg["layer_types"]])

    # which row range of the fused projection each canonical name stands for
    FUSED = ("wq", "wk", "wv")

    def mat(self, name):
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in self.FUSED:
            return super().mat(name)
        hd = self.cfg["head_dim"]
        q_dim, kv_dim = self.cfg["n_heads"] * hd, self.cfg["n_kv_heads"] * hd
        off, rows = {"wq": (0, q_dim), "wk": (q_dim, kv_dim),
                     "wv": (q_dim + kv_dim, kv_dim)}[leaf]
        hf = self._hf(name)
        return Mat(rows, self.cfg["hidden"],
                   lambda r0, r1: self.st.rows(hf, off + r0, off + r1).astype(np.float64))


# ---------------------------------------------------------------- blocks ---

def rope_pair(T, head_dim, theta, factor):
    """The table for one layer type, plus the width it covers. The width is
    truncated to an even number of lanes because the rotation pairs lane i
    with lane i + width/2, which is what the engine's rotary_dim() does."""
    width = int(head_dim * factor) & ~1
    cos, sin = rope_table(T, width, theta)
    return cos, sin, width


def apply_partial_rope(x, table):
    """x [T, heads, head_dim]. Lanes past the rotary width are passed through
    unrotated, which is what a partial_rotary_factor below 1 means."""
    cos, sin, width = table
    if width >= x.shape[-1]:
        return apply_rope(x, cos, sin)
    return np.concatenate([apply_rope(x[..., :width], cos, sin), x[..., width:]], -1)


def attention(W, l, h, c, table, mask):
    n_heads, n_kv, hd = c["n_heads"], c["n_kv_heads"], c["head_dim"]
    T = h.shape[0]
    q = apply_partial_rope(linear(W.mat("l%d.wq" % l), h).reshape(T, n_heads, hd), table)
    k = apply_partial_rope(linear(W.mat("l%d.wk" % l), h).reshape(T, n_kv, hd), table)
    v = linear(W.mat("l%d.wv" % l), h).reshape(T, n_kv, hd)
    g = linear(W.mat("l%d.gate" % l), h)                   # [T, n_heads]

    rep = n_heads // n_kv
    kh = np.transpose(np.repeat(k, rep, axis=1), (1, 0, 2))
    vh = np.transpose(np.repeat(v, rep, axis=1), (1, 0, 2))
    s = (np.transpose(q, (1, 0, 2)) @ np.transpose(kh, (0, 2, 1))) / np.sqrt(float(hd))
    s = s + mask
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    o = np.transpose((e / e.sum(-1, keepdims=True)) @ vh, (1, 0, 2))
    # one sigmoid per head per token, on that head's output and nothing else
    o = o * (1.0 / (1.0 + np.exp(-g)))[:, :, None]
    return linear(W.mat("l%d.wo" % l), o.reshape(T, n_heads * hd))


def forward(W, ids):
    c = W.cfg
    T = len(ids)
    eps = c["eps"]
    x = W.embed(ids)

    pos = np.arange(T)
    causal = np.triu(np.full((T, T), -np.inf), k=1)
    # a sliding layer additionally forgets everything `window` positions back,
    # which is why its cache is a ring in the engine and does not grow
    windowed = causal + np.where(pos[:, None] - pos[None, :] >= c["window"], -np.inf, 0.0)
    masks = (causal, windowed)
    tables = (rope_pair(T, c["head_dim"], c["theta_full"], c["rotary_full"]),
              rope_pair(T, c["head_dim"], c["theta_sliding"], c["rotary_sliding"]))

    for l in range(c["n_layers"]):
        kind = 1 if c["kinds"][l] else 0
        h = rmsnorm(x, W.vec("l%d.attn_norm" % l), eps)
        x = x + attention(W, l, h, c, tables[kind], masks[kind])
        h = rmsnorm(x, W.vec("l%d.ffn_norm" % l), eps)
        g = linear(W.mat("l%d.w_gate" % l), h)
        u = linear(W.mat("l%d.w_up" % l), h)
        x = x + linear(W.mat("l%d.w_down" % l), gelu(g) * u)

    x = rmsnorm(x, W.vec("final_norm"), eps)
    return linear(W.mat("embedding" if c["tied"] else "lm_head"), x)


# ------------------------------------------------------------------- run ---

def run(model, ids_s, top, arch=None, hf_dir=None, save_logits=None):
    ids = [int(t) for t in ids_s.replace(",", " ").split()]
    if hf_dir or os.path.isdir(model):
        W = HfWeights(hf_dir or model)
    else:
        W = PnfWeights(model)
        if arch and arch != W.p.arch:
            raise SystemExit("%s is arch %r, not %r" % (model, W.p.arch, arch))
    logits = forward(W, ids)[-1]
    if save_logits:
        np.save(save_logits, logits.astype(np.float32))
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
    is assembled right, because a dropped head gate or a full-width rotation
    on a full-attention layer gives fluent-looking garbage rather than an
    answer."""
    W = HfWeights(hf_dir or model) if (hf_dir or os.path.isdir(model)) else PnfWeights(model)
    seq = list(ids)
    for _ in range(n):
        seq.append(int(np.argmax(forward(W, seq)[-1])))
    return seq[len(ids):], "".join(W.piece(t) for t in seq[len(ids):])


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="ref_spark")
    ap.add_argument("model", help="a .pnf, or an HF checkpoint directory")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--hf-dir", default=None)
    ap.add_argument("--save-logits", default=None)
    ap.add_argument("--gen", type=int, default=0)
    a = ap.parse_args(argv)
    ids = [int(t) for t in a.ids.replace(",", " ").split()]
    if a.gen:
        toks, text = greedy(a.model, ids, a.gen, a.hf_dir)
        print("%s\n%s" % (toks, text), file=sys.stderr)
    return run(a.model, a.ids, a.top, None, a.hf_dir, a.save_logits)


if __name__ == "__main__":
    sys.exit(main())
