"""The float64 numpy reference forward for the Qwen3.5 architecture.

Same contract as ref_llama.py, and the same two modes:

    pinfer-tools ref model.pnf --ids 3838,374,279,6722 --top 5
        from the .pnf's own quantized weights, so a disagreement with the
        engine is arithmetic and nothing else.

    pinfer-tools ref model.pnf --hf-dir dl/Qwen3.5-0.8B --ids ... --top 5
        from the bf16 checkpoint, which says what the quantization cost.

Qwen3.5 is a hybrid: three quarters of its layers replace attention with a
Gated DeltaNet linear-attention recurrence, and the remaining quarter is
grouped-query attention with a per-channel sigmoid output gate. Both kinds run
the same SwiGLU MLP after the same pair of norms.

Four things are easy to get wrong and none of them shows up as anything but a
slightly worse model:

  * every RMSNorm but `linear_attn.norm` is zero-centred — the weight is
    `1 + w`, not `w`. The converter folds the 1 in, and HfWeights does the
    same on the way out of the checkpoint, so the arithmetic below is a plain
    RMSNorm everywhere.
  * `q_proj` produces q and the output gate interleaved per head:
    `[h0 q | h0 gate | h1 q | h1 gate | ...]`. Both providers de-interleave, so
    `wq` and `attn_gate` are separate matrices here.
  * the rotation covers only the first 64 of 256 lanes, with theta 1e7. For
    text-only input the mRoPE recomposition is the identity (all three axes
    carry the same position), so this is ordinary split-half partial RoPE.
  * `l2norm` is not `rmsnorm`: `x * rsqrt(sum(x^2) + eps)`, with no division
    by the lane count. It is applied to q and k inside the recurrence only.

The recurrence itself is written as the obvious per-token loop, in the same
order transformers writes it: decay the state, read `k^T S`, correct by beta,
add the rank-1 update, then read `q^T S`. A vectorised form would be faster
and would hide the one thing this file exists to pin down.

The rotation, the norm and the matrix reader are imported from ref_llama
rather than re-derived: one definition of the RoPE convention in the tree is
the point of having a reference at all.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from . import arch_qwen35, ref_llama
from .ref_llama import Mat, apply_rope, linear, rmsnorm, rope_table

KIND_ATTN, KIND_LINEAR = arch_qwen35.KIND_ATTN, arch_qwen35.KIND_LINEAR


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    """log(1 + exp(x)), by the identity that keeps a large x finite."""
    return np.logaddexp(0.0, x)


def l2norm(x, eps=1e-6):
    """Not rmsnorm: the sum of squares, with no division by the lane count."""
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)


# ------------------------------------------------------------- providers ---

class PnfWeights(ref_llama.PnfWeights):
    """The .pnf's own weights. Every norm in the file already has its 1 folded
    in and `lin_A` is already -exp(A_log), so nothing here transforms."""

    def config(self, pr):
        c = ref_llama.geometry(pr)
        c.update(intermediate=pr["intermediate"], theta=pr["rope_theta"],
                 rope_dim=pr["rope_dim"],
                 lin_k_heads=pr["lin_k_heads"], lin_v_heads=pr["lin_v_heads"],
                 lin_k_dim=pr["lin_k_dim"], lin_v_dim=pr["lin_v_dim"],
                 conv_width=pr["conv_width"],
                 kinds=[pr["l%d.kind" % l] for l in range(pr["n_layers"])])
        return c


class HfWeights(ref_llama.HfWeights):
    """The bf16 checkpoint, with the three transformations the converter also
    applies: +1 on every zero-centred norm, -exp on A_log, and the split of
    q_proj into its q rows and its gate rows."""

    NAMES = arch_qwen35.HF_NAMES

    def __init__(self, path):
        from .convert import Safetensors
        self.st = Safetensors(path)
        cfg = json.load(open(os.path.join(path, "config.json")))
        tc = cfg.get("text_config", cfg)
        tj = json.load(open(os.path.join(path, "tokenizer.json")))
        self.cfg = arch_qwen35.hf_geometry(tc)
        self.cfg["vocab"] = arch_qwen35.real_vocab(tokenizer_json=tj)
        self.name = cfg.get("_name_or_path", os.path.basename(os.path.abspath(path)))
        self.source = "bf16 checkpoint"
        self.path = path
        self._vocab = None

    def _hf(self, name):
        if "." in name and name.startswith("l"):
            l, leaf = name.split(".", 1)
            return arch_qwen35.HF_PREFIX % int(l[1:]) + self.NAMES[leaf]
        return self.NAMES[name]

    def mat(self, name):
        leaf = name.rsplit(".", 1)[-1]
        hf = self._hf(name)
        if leaf in ("wq", "attn_gate"):
            # q_proj rows are [head0 q | head0 gate | head1 q | ...]; pick one
            # half of each head, keeping the heads in order.
            hd = self.cfg["head_dim"]
            n = self.cfg["n_heads"] * hd
            base = np.arange(n) // hd * (2 * hd) + np.arange(n) % hd
            if leaf == "attn_gate":
                base = base + hd
            a = np.concatenate([self.st.rows(hf, r, r + 1) for r in base])
            return Mat(n, self.cfg["hidden"],
                       lambda r0, r1: a[r0:r1].astype(np.float64))
        if leaf == "conv_w":
            # nn.Conv1d holds the taps as [channels, 1, width].
            shape = self.st.shape(hf)
            ch, width = shape[0], shape[-1]
            a = self.st.rows(hf, 0, ch * width).astype(np.float64).reshape(ch, width)
            return Mat(ch, width, lambda r0, r1: a[r0:r1])
        m = super().mat(name)
        if leaf in arch_qwen35.ZERO_CENTRED:
            inner = m._get
            return Mat(m.rows, m.cols, lambda r0, r1: inner(r0, r1) + 1.0)
        if leaf == "lin_A":
            inner = m._get
            return Mat(m.rows, m.cols, lambda r0, r1: -np.exp(inner(r0, r1)))
        return m


# ---------------------------------------------------------------- blocks ---

def attention(W, l, h, c, cos, sin, mask):
    """Grouped-query attention over the whole head, rotated over the first
    `rope_dim` lanes, with a sigmoid gate on every output channel."""
    n_heads, n_kv, hd = c["n_heads"], c["n_kv_heads"], c["head_dim"]
    rd = c["rope_dim"]
    T = h.shape[0]
    q = linear(W.mat("l%d.wq" % l), h).reshape(T, n_heads, hd)
    k = linear(W.mat("l%d.wk" % l), h).reshape(T, n_kv, hd)
    v = linear(W.mat("l%d.wv" % l), h).reshape(T, n_kv, hd)
    gate = linear(W.mat("l%d.attn_gate" % l), h)              # [T, n_heads*hd]
    # one weight of head_dim, shared by every head, before the rotation
    q = rmsnorm(q, W.vec("l%d.q_norm" % l), c["eps"])
    k = rmsnorm(k, W.vec("l%d.k_norm" % l), c["eps"])
    # lanes at or past rope_dim pass through unrotated
    q = np.concatenate([apply_rope(q[..., :rd], cos, sin), q[..., rd:]], -1)
    k = np.concatenate([apply_rope(k[..., :rd], cos, sin), k[..., rd:]], -1)

    rep = n_heads // n_kv
    kh = np.transpose(np.repeat(k, rep, axis=1), (1, 0, 2))
    vh = np.transpose(np.repeat(v, rep, axis=1), (1, 0, 2))
    s = (np.transpose(q, (1, 0, 2)) @ np.transpose(kh, (0, 2, 1))) / np.sqrt(float(hd))
    s = s + mask
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    o = np.transpose((e / e.sum(-1, keepdims=True)) @ vh, (1, 0, 2))
    o = o.reshape(T, n_heads * hd) * sigmoid(gate)   # per channel, not per head
    return linear(W.mat("l%d.wo" % l), o)


def gated_delta(W, l, h, c):
    """Gated DeltaNet. One projection produces q, k and v; a depthwise causal
    convolution four taps wide and a SiLU run over all three before they are
    split, and the recurrence carries a [n_v_heads][k_dim][v_dim] state."""
    nk, nv = c["lin_k_heads"], c["lin_v_heads"]
    dk, dv = c["lin_k_dim"], c["lin_v_dim"]
    K, T = c["conv_width"], h.shape[0]
    key_dim, val_dim = nk * dk, nv * dv

    qkv = linear(W.mat("l%d.lin_qkv" % l), h)                 # [T, 2*key+val]
    w = W.mat("l%d.conv_w" % l).all()                         # [conv_dim, K]
    # Tap j multiplies position t - (K-1) + j, so the last tap is the current
    # position and positions before the start are zero. No bias.
    pad = np.concatenate([np.zeros((K - 1, qkv.shape[1])), qkv])
    y = silu(sum(w[:, j] * pad[j:j + T] for j in range(K)))
    q = y[:, :key_dim].reshape(T, nk, dk)
    k = y[:, key_dim:2 * key_dim].reshape(T, nk, dk)
    v = y[:, 2 * key_dim:].reshape(T, nv, dv)

    beta = sigmoid(linear(W.mat("l%d.lin_b" % l), h))         # [T, n_v]
    a = linear(W.mat("l%d.lin_a" % l), h)
    # lin_A is already -exp(A_log), so g <= 0 and exp(g) is a decay.
    g = W.vec("l%d.lin_A" % l) * softplus(a + W.vec("l%d.lin_dt" % l))

    if nv > nk:                       # v head j reads k/q head j // (nv/nk)
        q = np.repeat(q, nv // nk, axis=1)
        k = np.repeat(k, nv // nk, axis=1)
    q = l2norm(q) / np.sqrt(float(dk))
    k = l2norm(k)

    S = np.zeros((nv, dk, dv))
    o = np.empty((T, nv, dv))
    for t in range(T):
        S = S * np.exp(g[t])[:, None, None]
        kv = (S * k[t][:, :, None]).sum(-2)                   # k_t^T S
        delta = (v[t] - kv) * beta[t][:, None]
        S = S + k[t][:, :, None] * delta[:, None, :]          # rank-1 update
        o[t] = (S * q[t][:, :, None]).sum(-2)                 # q_t^T S

    # gated RMSNorm over head_v_dim: norm first, then the silu'd gate. This
    # weight is the one norm in the model that is *not* zero-centered.
    o = rmsnorm(o, W.vec("l%d.lin_norm" % l), c["eps"])
    z = linear(W.mat("l%d.lin_z" % l), h).reshape(T, nv, dv)
    return linear(W.mat("l%d.lin_out" % l), (o * silu(z)).reshape(T, val_dim))


def forward(W, ids):
    c = W.cfg
    T = len(ids)
    eps = c["eps"]
    x = W.embed(ids)
    cos, sin = rope_table(T, c["rope_dim"], c["theta"])
    mask = np.triu(np.full((T, T), -np.inf), k=1)

    for l in range(c["n_layers"]):
        h = rmsnorm(x, W.vec("l%d.attn_norm" % l), eps)
        x = x + (attention(W, l, h, c, cos, sin, mask)
                 if c["kinds"][l] == KIND_ATTN else gated_delta(W, l, h, c))
        h = rmsnorm(x, W.vec("l%d.ffn_norm" % l), eps)
        g = linear(W.mat("l%d.w_gate" % l), h)
        u = linear(W.mat("l%d.w_up" % l), h)
        x = x + linear(W.mat("l%d.w_down" % l), silu(g) * u)

    x = rmsnorm(x, W.vec("final_norm"), eps)
    head = W.mat("embedding" if c["tied"] else "lm_head")
    # 248320 embedding rows, 248070 of which the tokenizer can reach; the rest
    # were never trained and the engine trims them too.
    head.rows = min(head.rows, c["vocab"])
    return linear(head, x)


# ------------------------------------------------------------------- run ---

def run(model, ids_s, top, arch=None, hf_dir=None, save_logits=None,
        all_logits=False):
    ids = [int(t) for t in ids_s.replace(",", " ").split()]
    if hf_dir or os.path.isdir(model):
        W = HfWeights(hf_dir or model)
    else:
        W = PnfWeights(model)
        if arch and arch != W.p.arch:
            raise SystemExit("%s is arch %r, not %r" % (model, W.p.arch, arch))
    allo = forward(W, ids)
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
    is assembled right, because a swapped conv tap or a missing l2norm gives
    fluent-looking garbage rather than an answer."""
    W = HfWeights(hf_dir or model) if (hf_dir or os.path.isdir(model)) else PnfWeights(model)
    seq = list(ids)
    for _ in range(n):
        seq.append(int(np.argmax(forward(W, seq)[-1])))
    return seq[len(ids):], "".join(W.piece(t) for t in seq[len(ids):])


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="ref_qwen35")
    ap.add_argument("model", help="a .pnf, or an HF checkpoint directory")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--hf-dir", default=None)
    ap.add_argument("--save-logits", default=None)
    ap.add_argument("--all", dest="all_logits", action="store_true")
    ap.add_argument("--gen", type=int, default=0)
    a = ap.parse_args(argv)
    ids = [int(t) for t in a.ids.replace(",", " ").split()]
    if a.gen:
        toks, text = greedy(a.model, ids, a.gen, a.hf_dir)
        print("%s\n%s" % (toks, text), file=sys.stderr)
    return run(a.model, a.ids, a.top, None, a.hf_dir, a.save_logits, a.all_logits)


if __name__ == "__main__":
    sys.exit(main())
