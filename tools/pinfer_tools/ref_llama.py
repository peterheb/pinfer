"""The float64 numpy reference forward for the llama architecture.

This exists to answer one question: is the engine's forward pass *right*? A
perplexity that looks plausible is not evidence of it — a subtly wrong RoPE
convention or a transposed projection still produces fluent text and a loss in
the right ballpark. So this computes the same thing the slow way, in float64,
and the engine is required to agree with it token for token.

Two modes, and both are needed:

    pinfer-tools ref model.pnf --ids 0,130072,8448,220 --top 5
        from the .pnf's own quantized weights, dequantized to float64. This is
        the one the engine is checked against: it isolates "did the arithmetic
        go right" from "what did quantization cost", because both sides are
        looking at the same numbers.

    pinfer-tools ref model.pnf --hf-dir dl/MiniCPM5-1B --ids ... --top 5
        from the bf16 checkpoint, exactly. Comparing the two says what the
        quantization cost: on MiniCPM5-1B at q4_1 it moves logits by ~0.1 and
        leaves the argmax alone.

Token ids rather than text on purpose: it isolates the forward pass from the
tokenizer, which is checked separately.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from . import pnf, quant, tokblob

ROW_CHUNK = 8192      # rows of a big matrix held in float64 at once


class Mat:
    """A weight matrix, fetched in row ranges so the 130k-row ones never land
    in float64 all at once."""

    def __init__(self, rows, cols, get):
        self.rows, self.cols, self._get = rows, cols, get

    def get(self, r0=0, r1=None):
        return self._get(r0, self.rows if r1 is None else r1)

    def all(self):
        return self.get()


def linear(W: Mat, x: np.ndarray) -> np.ndarray:
    """x [T, cols] @ W.T -> [T, rows], in float64, W read in row chunks."""
    out = np.empty((x.shape[0], W.rows), np.float64)
    for r0 in range(0, W.rows, ROW_CHUNK):
        r1 = min(W.rows, r0 + ROW_CHUNK)
        out[:, r0:r1] = x @ W.get(r0, r1).T
    return out


# ------------------------------------------------------------- providers ---

class PnfWeights:
    """The .pnf's own weights, dequantized to float64 — what the engine holds."""

    def __init__(self, path):
        self.p = pnf.Pnf(path)
        self.name = self.p.name
        self.source = pnf.SRC_NAMES.get(self.p.quant_source, "?")
        pr = self.p.params
        self.cfg = dict(n_layers=pr["n_layers"], hidden=pr["hidden"], vocab=pr["vocab"],
                        n_heads=pr["n_heads"], n_kv_heads=pr["n_kv_heads"],
                        head_dim=pr["head_dim"], eps=pr["rms_eps"],
                        theta=pr["rope_theta"], qk_norm=bool(pr.get("qk_norm", 0)),
                        tied=bool(pr["tie_embeddings"]))
        self.tok = tokblob.parse(self.p.tok_blob())

    def has(self, name):
        return self.p.has(name)

    def mat(self, name):
        d = self.p.by_name[name]
        rows, cols = d.rows, d.cols
        rb = pnf.row_bytes(d.type, cols)
        raw = self.p.raw(d)

        def get(r0, r1):
            return quant.dequantize_rows(raw[r0 * rb:r1 * rb], d.type, r1 - r0,
                                         cols).astype(np.float64)
        return Mat(rows, cols, get)

    def vec(self, name):
        return self.mat(name).all().reshape(-1)

    def embed(self, ids):
        d = self.p.by_name["embedding"]
        rb = pnf.row_bytes(d.type, d.cols)
        raw = self.p.raw(d)
        out = np.empty((len(ids), d.cols), np.float64)
        for i, t in enumerate(ids):
            out[i] = quant.dequantize_rows(raw[t * rb:(t + 1) * rb], d.type, 1, d.cols)[0]
        return out

    def piece(self, i):
        return tokblob.piece(self.tok, i).decode("utf-8", "replace")


class HfWeights:
    """The bf16 checkpoint, converted to float64 exactly (bf16 -> f32 is a shift)."""

    def __init__(self, path):
        from .convert import Safetensors
        self.st = Safetensors(path)
        cfg = json.load(open(os.path.join(path, "config.json")))
        hidden = cfg["hidden_size"]
        n_heads = cfg["num_attention_heads"]
        self.cfg = dict(n_layers=cfg["num_hidden_layers"], hidden=hidden,
                        vocab=cfg["vocab_size"], n_heads=n_heads,
                        n_kv_heads=cfg.get("num_key_value_heads", n_heads),
                        head_dim=cfg.get("head_dim") or hidden // n_heads,
                        eps=cfg.get("rms_norm_eps", 1e-6),
                        theta=cfg.get("rope_theta", 10000.0),
                        qk_norm=self.st.has("model.layers.0.self_attn.q_norm.weight"),
                        tied=bool(cfg.get("tie_word_embeddings", False)))
        self.name = cfg.get("_name_or_path", os.path.basename(os.path.abspath(path)))
        self.source = "bf16 checkpoint"
        self.path = path
        self._vocab = None

    NAMES = {"embedding": "model.embed_tokens.weight", "lm_head": "lm_head.weight",
             "final_norm": "model.norm.weight", "attn_norm": "input_layernorm.weight",
             "wq": "self_attn.q_proj.weight", "wk": "self_attn.k_proj.weight",
             "wv": "self_attn.v_proj.weight", "wo": "self_attn.o_proj.weight",
             "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight",
             "ffn_norm": "post_attention_layernorm.weight",
             "w_gate": "mlp.gate_proj.weight", "w_up": "mlp.up_proj.weight",
             "w_down": "mlp.down_proj.weight"}

    def _hf(self, name):
        if "." in name and name.startswith("l"):
            l, leaf = name.split(".", 1)
            return "model.layers.%d.%s" % (int(l[1:]), self.NAMES[leaf])
        return self.NAMES[name]

    def has(self, name):
        return self.st.has(self._hf(name))

    def mat(self, name):
        hf = self._hf(name)
        shape = self.st.shape(hf)
        rows, cols = (shape[0], shape[1]) if len(shape) > 1 else (1, shape[0])
        return Mat(rows, cols, lambda r0, r1: self.st.rows(hf, r0, r1).astype(np.float64))

    def vec(self, name):
        return self.mat(name).all().reshape(-1)

    def embed(self, ids):
        hf = self._hf("embedding")
        return np.concatenate([self.st.rows(hf, t, t + 1) for t in ids]).astype(np.float64)

    def piece(self, i):
        if self._vocab is None:
            p = os.path.join(self.path, "tokenizer.json")
            self._vocab = {}
            if os.path.exists(p):
                tj = json.load(open(p))
                for s, k in tj["model"]["vocab"].items():
                    self._vocab[k] = s
                for a in tj.get("added_tokens", []):
                    self._vocab[a["id"]] = a["content"]
        s = self._vocab.get(i, "")
        raw = tokblob.bytelevel_decode(s)
        return (raw.decode("utf-8", "replace") if raw is not None else s)


# --------------------------------------------------------------- forward ---

def rmsnorm(x, w, eps):
    return (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w


def rope_table(n, head_dim, theta):
    half = head_dim // 2
    inv = 1.0 / (theta ** (np.arange(half, dtype=np.float64) * 2.0 / head_dim))
    ang = np.arange(n, dtype=np.float64)[:, None] * inv[None, :]
    return np.cos(ang), np.sin(ang)


def apply_rope(x, cos, sin):
    """x [T, H, D]; HuggingFace's split-half rotation, which is the convention
    the file format stores (llama.cpp's GGUF row permutation is undone by the
    converter precisely so this is the only convention in the tree)."""
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    co, si = cos[:, None, :], sin[:, None, :]
    return np.concatenate([a * co - b * si, b * co + a * si], axis=-1)


def forward(W, ids):
    c = W.cfg
    T = len(ids)
    n_heads, n_kv, hd = c["n_heads"], c["n_kv_heads"], c["head_dim"]
    eps = c["eps"]
    x = W.embed(ids)
    cos, sin = rope_table(T, hd, c["theta"])
    scale = 1.0 / np.sqrt(float(hd))
    mask = np.triu(np.full((T, T), -np.inf), k=1)

    for l in range(c["n_layers"]):
        h = rmsnorm(x, W.vec("l%d.attn_norm" % l), eps)
        q = linear(W.mat("l%d.wq" % l), h).reshape(T, n_heads, hd)
        k = linear(W.mat("l%d.wk" % l), h).reshape(T, n_kv, hd)
        v = linear(W.mat("l%d.wv" % l), h).reshape(T, n_kv, hd)
        if c["qk_norm"]:
            # Qwen3-class: an RMSNorm per head, over head_dim, before RoPE
            q = rmsnorm(q, W.vec("l%d.q_norm" % l), eps)
            k = rmsnorm(k, W.vec("l%d.k_norm" % l), eps)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        rep = n_heads // n_kv
        kh = np.transpose(np.repeat(k, rep, axis=1), (1, 0, 2))
        vh = np.transpose(np.repeat(v, rep, axis=1), (1, 0, 2))
        qh = np.transpose(q, (1, 0, 2))
        s = (qh @ np.transpose(kh, (0, 2, 1))) * scale + mask
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(-1, keepdims=True)
        o = np.transpose(p @ vh, (1, 0, 2)).reshape(T, n_heads * hd)
        x = x + linear(W.mat("l%d.wo" % l), o)

        h = rmsnorm(x, W.vec("l%d.ffn_norm" % l), eps)
        g = linear(W.mat("l%d.w_gate" % l), h)
        u = linear(W.mat("l%d.w_up" % l), h)
        act = (g / (1.0 + np.exp(-g))) * u                 # silu(gate) * up
        x = x + linear(W.mat("l%d.w_down" % l), act)

    x = rmsnorm(x, W.vec("final_norm"), eps)
    head = W.mat("embedding" if c["tied"] else "lm_head")
    return linear(head, x)


def run(model, ids_s, top, arch=None, hf_dir=None, save_logits=None):
    ids = [int(t) for t in ids_s.split(",") if t.strip() != ""]
    if hf_dir or os.path.isdir(model):
        W = HfWeights(hf_dir or model)
    else:
        W = PnfWeights(model)
        if arch and arch != W.p.arch:
            raise SystemExit("%s is arch %r, not %r" % (model, W.p.arch, arch))
        if W.p.arch != "llama":
            raise SystemExit("ref: arch %r has no reference yet (llama only)" % W.p.arch)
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
