"""The float64 numpy reference forward for the Cohere block (North-Micro-
Vision's text model, arch/cohere.c).

Same contract as ref_llama.py, and the same two modes:

    pinfer-tools ref model.pnf --ids 2,255000,255002,28339 --top 5
        from the .pnf's own weights, so a disagreement with the engine is
        arithmetic and nothing else.

    pinfer-tools ref model.pnf --hf-dir dl/North-Micro-Vision-Instruct --ids ...
        from the bf16 checkpoint, as transformers 5.16.0's CohereCompass code
        lays it out, with the logits multiplied by logit_scale.

The two modes are where the converter's change to the weights is checked: a
.pnf has logit_scale folded into final_norm and the checkpoint does not.
Converted at f32 the file holds the checkpoint's bf16 values exactly, so the
two modes agree to float32 rounding or the fold is wrong. Both turn lane j
at f(j) = theta^(-2j / head_dim), the plain band, which is what 5.16.0 does
for text; 5.17.0 turns it at a reordered frequency, which the checkpoint
was not trained with (convert.py, convert_cohere_hf).

What separates the block from llama's, and each is a few lines below:

  * one LayerNorm, weight only, mean taken out, and both halves read it:
    x + attn(ln x) + mlp(ln x), added in that order;
  * layer_types repeats [sliding, sliding, sliding, full]; a sliding layer
    sees `sliding_window` positions back and rotates at rope_theta, a full
    layer sees everything and does not rotate at all;
  * the final norm is the same LayerNorm, and the head is the embedding.

Token ids only, so text positions only: an image token's three positions,
and DeepStack's rows, are checked against transformers itself
(tests/visioncheck.py), where nothing but the engine stands between the two.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from . import ref_llama
from .ref_llama import attend, linear


def layernorm(x, w, eps):
    """CohereCompassLayerNorm: no bias."""
    d = x - x.mean(-1, keepdims=True)
    return d / np.sqrt((d * d).mean(-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def plain_band(head_dim, theta):
    """f(j) = theta^(-2j / head_dim): what lane j turns at."""
    return 1.0 / theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)


# ------------------------------------------------------------- providers ---

class PnfWeights(ref_llama.PnfWeights):
    """The .pnf's own weights: logit_scale already in final_norm."""

    def config(self, pr):
        c = ref_llama.geometry(pr)
        c.update(intermediate=pr["intermediate"], window=pr["sliding_window"],
                 band=plain_band(pr["head_dim"], pr["rope_theta_sliding"]),
                 kinds=[pr["l%d.kind" % l] for l in range(pr["n_layers"])],
                 logit_scale=1.0)
        return c


class HfWeights(ref_llama.HfWeights):
    """The bf16 checkpoint: the text model sits under model.language_model."""

    T = "model.language_model."
    NAMES = {"embedding": T + "embed_tokens.weight", "final_norm": T + "norm.weight",
             "attn_norm": "input_layernorm.weight",
             "wq": "self_attn.q_proj.weight", "wk": "self_attn.k_proj.weight",
             "wv": "self_attn.v_proj.weight", "wo": "self_attn.o_proj.weight",
             "w_gate": "mlp.gate_proj.weight", "w_up": "mlp.up_proj.weight",
             "w_down": "mlp.down_proj.weight"}

    def __init__(self, path):
        from .convert import Safetensors
        self.st = Safetensors(path)
        cfg = json.load(open(os.path.join(path, "config.json")))
        tc = cfg["text_config"]
        hidden, n_heads = tc["hidden_size"], tc["num_attention_heads"]
        head_dim = hidden // n_heads
        slid = tc["rope_parameters"]["sliding_attention"]
        self.cfg = dict(n_layers=tc["num_hidden_layers"], hidden=hidden,
                        vocab=tc["vocab_size"], n_heads=n_heads,
                        n_kv_heads=tc["num_key_value_heads"], head_dim=head_dim,
                        eps=tc["layer_norm_eps"], tied=True, fused_mlp=False,
                        intermediate=tc["intermediate_size"], window=tc["sliding_window"],
                        band=plain_band(head_dim, slid["rope_theta"]),
                        kinds=[0 if t == "full_attention" else 1 for t in tc["layer_types"]],
                        logit_scale=float(tc["logit_scale"]))
        self.name = os.path.basename(os.path.abspath(path))
        self.source = "bf16 checkpoint"
        self.path = path
        self._vocab = None

    def _hf(self, name):
        if "." in name and name.startswith("l"):
            l, leaf = name.split(".", 1)
            return self.T + "layers.%d." % int(l[1:]) + self.NAMES[leaf], 0, None
        return self.NAMES[name], 0, None


# ---------------------------------------------------------- transformers ---

def use_516_rotary():
    """Run transformers' CohereCompass text rotary as 5.16.0 writes it, the
    version North's card pins: the plain band, with an image token's t, h
    and w positions dealt over it as Qwen3-VL deals them. 5.17.0 to 5.20.2
    turn lane k at a reordered frequency, text included, and the checkpoint
    was not trained that way (convert.py, convert_cohere_hf, has the
    measurements); transformers' main has 5.16.0's rotary again from
    2026-10-20 (huggingface/transformers#49715).
    The forward below is 5.16.0's, line for line; it is put in place whatever
    the installed version, so a reference built here is the same on any of
    them. tests/visionref.py and tests/visionsample.py call it before they
    load North. On the eight WikiText slices it reads what 5.16.0 itself
    reads, 2.7595 nats a token, to four places on every slice."""
    import torch
    from transformers.models.cohere_compass import modeling_cohere_compass as mc

    @torch.no_grad()
    def forward(self, x, position_ids, layer_type=None):
        rp = self.config.rope_parameters[layer_type]
        dim = getattr(self.config, "head_dim", None) or \
            self.config.hidden_size // self.config.num_attention_heads
        inv_freq = 1.0 / (rp["rope_theta"] ** (torch.arange(0, dim, 2, dtype=torch.float,
                                                            device=x.device) / dim))
        inv = inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        freqs = (inv @ position_ids[:, :, None, :].float()).transpose(2, 3)
        section = rp.get("mrope_section", [24, 20, 20])
        freqs_t = freqs[0]                 # t, then h and w dealt over it
        for axis, offset in enumerate((1, 2), start=1):
            idx = slice(offset, section[axis] * 3, 3)
            freqs_t[..., idx] = freqs[axis, ..., idx]
        emb = torch.cat((freqs_t, freqs_t), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)

    mc.CohereCompassRotaryEmbedding.forward = forward


# --------------------------------------------------------------- forward ---

def rotate(x, cos, sin):
    """x [T, heads, head_dim]; lane i turns with lane i + head_dim / 2."""
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    co, si = cos[:, None, :], sin[:, None, :]
    return np.concatenate([a * co - b * si, b * co + a * si], axis=-1)


def forward(W, ids):
    c = W.cfg
    T, hd = len(ids), c["head_dim"]
    nh, nkv = c["n_heads"], c["n_kv_heads"]
    x = W.embed(ids)
    pos = np.arange(T)
    ang = pos[:, None].astype(np.float64) * c["band"][None, :]
    cos, sin = np.cos(ang), np.sin(ang)
    causal = np.triu(np.full((T, T), -np.inf), k=1)
    windowed = causal + np.where(pos[:, None] - pos[None, :] >= c["window"], -np.inf, 0.0)
    scale = 1.0 / np.sqrt(float(hd))
    for l in range(c["n_layers"]):
        p = "l%d." % l
        h = layernorm(x, W.vec(p + "attn_norm"), c["eps"])
        q = linear(W.mat(p + "wq"), h).reshape(T, nh, hd)
        k = linear(W.mat(p + "wk"), h).reshape(T, nkv, hd)
        v = linear(W.mat(p + "wv"), h).reshape(T, nkv, hd)
        sliding = c["kinds"][l] == 1
        if sliding:
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        o = attend(q, k, v, windowed if sliding else causal, lambda s: s * scale)
        mlp = linear(W.mat(p + "w_down"),
                     silu(linear(W.mat(p + "w_gate"), h)) * linear(W.mat(p + "w_up"), h))
        x = x + linear(W.mat(p + "wo"), o) + mlp
    x = layernorm(x, W.vec("final_norm"), c["eps"])
    return linear(W.mat("embedding"), x) * c["logit_scale"]


# ------------------------------------------------------------------- run ---

def run(model, ids_s, top, arch=None, hf_dir=None, save_logits=None, all_logits=False):
    ids = [int(t) for t in ids_s.replace(",", " ").split()]
    if hf_dir or os.path.isdir(model):
        W = HfWeights(hf_dir or model)
    else:
        W = PnfWeights(model)
        if arch and arch != W.p.arch:
            raise SystemExit("%s is arch %r, not %r" % (model, W.p.arch, arch))
    logits = forward(W, ids)
    if save_logits:
        np.save(save_logits, (logits if all_logits else logits[-1]).astype(np.float32))
    last = logits[-1]
    k = min(top, last.shape[0])
    order = np.argsort(-last)[:k]
    lse = float(np.log(np.exp(last - last.max()).sum()) + last.max())
    out = {"model": W.name, "source": W.source, "n_tokens": len(ids),
           "top": [{"id": int(i), "logit": float(last[i]),
                    "logprob": float(last[i] - lse),
                    "prob": float(np.exp(last[i] - lse)),
                    "piece": W.piece(int(i))} for i in order]}
    json.dump(out, sys.stdout, indent=2, ensure_ascii=False)
    print()
    return 0


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="ref_cohere")
    ap.add_argument("model", help="a .pnf, or an HF checkpoint directory")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--hf-dir", default=None)
    ap.add_argument("--save-logits", default=None)
    ap.add_argument("--all-logits", action="store_true")
    a = ap.parse_args(argv)
    return run(a.model, a.ids, a.top, None, a.hf_dir, a.save_logits, a.all_logits)


if __name__ == "__main__":
    sys.exit(main())
