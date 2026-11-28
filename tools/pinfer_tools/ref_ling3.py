"""The float64 numpy reference forward for Ling 3.0 (BailingMoeV3).

    pinfer-tools ref-ling3 dl/Ling-3.0-tiny --ids 1,2,3 --top 5 [--gen 20]
    pinfer-tools ref-ling3 model.pnf --ids ...

From the bf16 checkpoint through arch_ling3's recipes, or from a .pnf's own
weights, so a disagreement with the engine is arithmetic and nothing else.

Three block kinds, each written as the obvious loop:

  * **KDA**, the gated delta rule with a decay per key channel. q, k and v
    each run a four-tap causal convolution and a SiLU; q and k are
    l2-normalised; the decay's log is `lower * sigmoid(exp(A_log) * (f +
    dt))`, in [lower, 0]; the output goes through an RMSNorm per head and a
    *sigmoid* gate (Qwen3.5's is SiLU).
  * **MLA**, with q and the compressed kv each through a low-rank step and an
    RMSNorm, a 64-lane rotated k shared by every head, and a sigmoid gate per
    head. Written here in the converter's layout (rope lanes first,
    split-half, v padded to 192), which arch_ling3 shows is the model's own
    arithmetic in a different order.
  * **the MoE**: sigmoid scores, plus a bias that only chooses; the best
    four of eight groups by the sum of each group's top two; the top eight
    experts in those; their unbiased scores normalised and times 2.5; and
    the shared expert, stored as expert 128, at weight 1.

The router runs in fp32 in the model (`router_dtype`); here it is float64
like everything else, so a near-tie in the expert choice is the one place
this reference and the model can disagree for reasons other than a bug.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from . import arch_ling3 as A
from .ref_llama import apply_rope, rmsnorm, rope_table


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def l2norm(x, eps=1e-6):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)


# ------------------------------------------------------------- providers ---

class HfWeights:
    def __init__(self, path):
        from .convert import Safetensors
        self.st = Safetensors(path)
        self.cfg = A.geometry(json.load(open(os.path.join(path, "config.json"))))
        self.name = os.path.basename(os.path.abspath(path))
        self.source = "bf16 checkpoint"
        self._tok = None
        self.path = path
        self._rc = {}

    def _recipe(self, name):
        if name not in self._rc:
            self._rc[name] = A.recipe(self.cfg, name, self.st.shape)
        return self._rc[name]

    def rows(self, name, r0=0, r1=None):
        rc = self._recipe(name)
        return A.read_rows(self.st, rc, r0, rc.rows if r1 is None else r1).astype(np.float64)

    def nrows(self, name):
        return self._recipe(name).rows

    def vec(self, name):
        return self.rows(name)[:, 0]

    def piece(self, i):
        if self._tok is None:
            tj = json.load(open(os.path.join(self.path, "tokenizer.json")))
            inv = {v: k for k, v in tj["model"]["vocab"].items()}
            for t in tj["added_tokens"]:
                inv[t["id"]] = t["content"]
            self._tok = inv
        from .tokblob import bytelevel_decode
        s = self._tok.get(i, "<%d>" % i)
        b = bytelevel_decode(s)
        return s if b is None else b.decode("utf-8", "replace")


class PnfWeights:
    """The .pnf's own weights, dequantized: what the engine holds."""

    def __init__(self, path):
        from . import pnf, tokblob
        self.pnf, self.tokblob = pnf, tokblob
        self.p = pnf.Pnf(path)
        self.cfg = config_from_params(self.p.params)
        self.name = self.p.name
        self.source = "pnf"
        self.tok = tokblob.parse(self.p.tok_blob())

    def rows(self, name, r0=0, r1=None):
        from . import quant
        d = self.p.by_name[name]
        r1 = d.rows if r1 is None else r1
        rb = self.pnf.row_bytes(d.type, d.cols)
        raw = self.p.raw(d)
        return quant.dequantize_rows(raw[r0 * rb:r1 * rb], d.type, r1 - r0, d.cols).astype(np.float64)

    def nrows(self, name):
        return self.p.by_name[name].rows

    def vec(self, name):
        return self.rows(name).reshape(-1)

    def piece(self, i):
        return self.tokblob.piece(self.tok, i).decode("utf-8", "replace")


def config_from_params(pr):
    n = pr["n_layers"]
    return dict(n_layers=n, hidden=pr["hidden"], vocab=pr["vocab"], eps=pr["rms_eps"],
                n_heads=pr["n_heads"], lin_dim=pr["lin_k_dim"], conv_width=pr["conv_width"],
                kda_lower=pr["kda_lower"], q_rank=pr["q_rank"], kv_rank=pr["kv_rank"],
                nope=pr["head_dim"] - pr["rope_dim"], rope=pr["rope_dim"],
                v_dim=pr["v_dim"], theta=pr["rope_theta"], intermediate=pr["intermediate"],
                dense_layers=pr["dense_layers"], n_experts=pr["n_experts"],
                top_k=pr["top_k"], n_group=pr["n_group"], topk_group=pr["topk_group"],
                expert_dim=pr["expert_dim"], shared_dim=pr["expert_dim"],
                routed_scale=pr["routed_scale"], norm_topk=True, tied=False,
                qk_dim=pr["head_dim"], kinds=[pr["l%d.kind" % l] for l in range(n)])


def lin(W, name, x):
    """x [T, cols] @ W[name].T, read in row chunks."""
    R = W.nrows(name)
    out = np.empty((x.shape[0], R))
    step = 8192
    for r0 in range(0, R, step):
        r1 = min(R, r0 + step)
        out[:, r0:r1] = x @ W.rows(name, r0, r1).T
    return out


# ---------------------------------------------------------------- blocks ---

def kda(W, l, h, c):
    D, d, K, T = c["n_heads"], c["lin_dim"], c["conv_width"], h.shape[0]
    wd = D * d
    qkv = lin(W, "l%d.lin_qkv" % l, h)                          # [T, 3*wd]
    w = W.rows("l%d.conv_w" % l)                                # [3*wd, K]
    pad = np.concatenate([np.zeros((K - 1, qkv.shape[1])), qkv])
    y = silu(sum(w[:, j] * pad[j:j + T] for j in range(K)))
    q = l2norm(y[:, :wd].reshape(T, D, d)) / np.sqrt(float(d))
    k = l2norm(y[:, wd:2 * wd].reshape(T, D, d))
    v = y[:, 2 * wd:].reshape(T, D, d)

    f = lin(W, "l%d.lin_f" % l, h) + W.vec("l%d.lin_dt" % l)    # [T, wd]
    eA = W.vec("l%d.lin_A" % l)                                 # exp(A_log), [D]
    g = c["kda_lower"] * sigmoid(eA[None, :, None] * f.reshape(T, D, d))   # log decay
    beta = sigmoid(lin(W, "l%d.lin_b" % l, h))                  # [T, D]

    S = np.zeros((D, d, d))
    o = np.empty((T, D, d))
    for t in range(T):
        S = S * np.exp(g[t])[:, :, None]                        # row i decays by g[t, i]
        kv = (S * k[t][:, :, None]).sum(-2)
        S = S + k[t][:, :, None] * ((v[t] - kv) * beta[t][:, None])[:, None, :]
        o[t] = (S * q[t][:, :, None]).sum(-2)

    o = rmsnorm(o, W.vec("l%d.lin_norm" % l), c["eps"])
    z = lin(W, "l%d.lin_z" % l, h).reshape(T, D, d)
    return lin(W, "l%d.lin_out" % l, (o * sigmoid(z)).reshape(T, wd))


def mla(W, l, h, c, cos, sin, mask):
    D, qk, rope, vd, T = c["n_heads"], c["qk_dim"], c["rope"], c["v_dim"], h.shape[0]
    qa = rmsnorm(lin(W, "l%d.q_a" % l, h), W.vec("l%d.q_a_norm" % l), c["eps"])
    q = lin(W, "l%d.q_b" % l, qa).reshape(T, D, qk)             # [rope | nope]
    ckv = rmsnorm(lin(W, "l%d.kv_a" % l, h), W.vec("l%d.kv_a_norm" % l), c["eps"])
    k_rope = lin(W, "l%d.k_pe" % l, h).reshape(T, 1, rope)
    k_nope = lin(W, "l%d.k_b" % l, ckv).reshape(T, D, qk - rope)
    v = lin(W, "l%d.v_b" % l, ckv).reshape(T, D, vd)

    q = np.concatenate([apply_rope(q[..., :rope], cos, sin), q[..., rope:]], -1)
    k_rope = apply_rope(k_rope, cos, sin)
    k = np.concatenate([np.repeat(k_rope, D, axis=1), k_nope], -1)
    vp = np.concatenate([v, np.zeros((T, D, qk - vd))], -1)

    s = np.einsum("thd,shd->hts", q, k) / np.sqrt(float(qk)) + mask
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    o = np.einsum("hts,shd->thd", e / e.sum(-1, keepdims=True), vp)    # [T, D, qk]
    gate = sigmoid(lin(W, "l%d.attn_gate" % l, h))              # [T, D], per head
    o = o * gate[:, :, None]
    return lin(W, "l%d.wo" % l, o.reshape(T, D * qk))


def route(c, logits, bias):
    """One token's experts and weights from its router logits [E]."""
    E, G, kg, K = c["n_experts"], c["n_group"], c["topk_group"], c["top_k"]
    s = sigmoid(logits)
    sb = s + bias
    grp = np.sort(sb.reshape(G, E // G), axis=-1)[:, -2:].sum(-1)
    keep = np.argsort(-grp, kind="stable")[:kg]
    m = np.full(E, -np.inf)
    for gi in keep:
        m[gi * (E // G):(gi + 1) * (E // G)] = sb[gi * (E // G):(gi + 1) * (E // G)]
    top = np.argsort(-m, kind="stable")[:K]
    w = s[top]
    w = w / (w.sum() + 1e-20) * c["routed_scale"]
    return top, w


def moe(W, l, h, c, trace=None):
    T, E, F, H = h.shape[0], c["n_experts"], c["expert_dim"], c["hidden"]
    logits = lin(W, "l%d.router" % l, h)
    bias = W.vec("l%d.router_bias" % l)
    picks = [route(c, logits[t], bias) for t in range(T)]
    if trace is not None:
        trace.append([p[0].tolist() for p in picks])
    out = np.zeros((T, H))
    need = sorted(set(int(e) for p in picks for e in p[0]) | {E})
    for e in need:
        gu = W.rows("l%d.exp_gu" % l, e * 2 * F, (e + 1) * 2 * F)
        dn = W.rows("l%d.exp_down" % l, e * H, (e + 1) * H)
        for t in range(T):
            if e == E:
                wt = 1.0
            else:
                hit = np.nonzero(picks[t][0] == e)[0]
                if not len(hit):
                    continue
                wt = picks[t][1][hit[0]]
            a = gu @ h[t]
            out[t] += wt * (dn @ (silu(a[:F]) * a[F:]))
    return out


def forward(W, ids, trace=None):
    c = W.cfg
    T, eps = len(ids), c["eps"]
    x = np.stack([W.rows("embedding", i, i + 1)[0] for i in ids])
    cos, sin = rope_table(T, c["rope"], c["theta"])
    mask = np.triu(np.full((T, T), -np.inf), k=1)
    for l in range(c["n_layers"]):
        h = rmsnorm(x, W.vec("l%d.attn_norm" % l), eps)
        x = x + (kda(W, l, h, c) if c["kinds"][l] == A.KIND_KDA
                 else mla(W, l, h, c, cos, sin, mask))
        h = rmsnorm(x, W.vec("l%d.ffn_norm" % l), eps)
        if l < c["dense_layers"]:
            g = lin(W, "l%d.w_gate" % l, h)
            u = lin(W, "l%d.w_up" % l, h)
            x = x + lin(W, "l%d.w_down" % l, silu(g) * u)
        else:
            x = x + moe(W, l, h, c, trace)
    x = rmsnorm(x[-1:], W.vec("final_norm"), eps)
    return lin(W, "lm_head", x)[0]


def load(model):
    return HfWeights(model) if os.path.isdir(model) else PnfWeights(model)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="ref_ling3")
    ap.add_argument("model")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--gen", type=int, default=0)
    ap.add_argument("--save-logits", default=None)
    a = ap.parse_args(argv)
    W = load(a.model)
    ids = [int(t) for t in a.ids.replace(",", " ").split()]
    seq = list(ids)
    for step in range(max(1, a.gen)):
        logits = forward(W, seq)
        if step == 0:
            if a.save_logits:
                np.save(a.save_logits, logits.astype(np.float32))
            lse = float(np.log(np.exp(logits - logits.max()).sum()) + logits.max())
            top = np.argsort(-logits)[:a.top]
            json.dump({"model": W.name, "source": W.source, "n_tokens": len(ids),
                       "top": [{"id": int(i), "logit": float(logits[i]),
                                "logprob": float(logits[i] - lse), "piece": W.piece(int(i))}
                               for i in top]}, sys.stdout, indent=2, ensure_ascii=False)
            print()
        if a.gen:
            seq.append(int(np.argmax(logits)))
            print("%d %r" % (seq[-1], W.piece(seq[-1])), file=sys.stderr, flush=True)
    if a.gen:
        print("".join(W.piece(t) for t in seq[len(ids):]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
