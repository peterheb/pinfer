"""export-hf: a .pnf back into a HuggingFace checkpoint directory.

    pinfer-tools export-hf models/lfm2.5-350m.pnf out/ --ref ~/dl/LFM2.5-350M

Every tensor is dequantized to bf16 and written under the HuggingFace name the
converter read it from; config.json and the tokenizer are copied from --ref.
What comes out is what the engine holds, not what the checkpoint held: a q4_1
row round-trips as q*d+m and bf16 rounds that, so the export is the .pnf's
numbers at bf16 precision and no closer. `pinfer-tools ref` over the .pnf and
over the export agree to exactly that much, which is the check to run.

It exists because the faithful base for a LoRA is the weights the adapter will
be evaluated against. Where the .pnf was repacked from a quantization-aware
GGUF - LFM2.5's QAD-Q4_0, distilled at four bits - the bf16 checkpoint on the
Hub is a *different* model from the one the engine serves, and an adapter
trained on it is trained against the wrong base.

Two architectures are inverted here, the two whose converter path is a 1:1
name map with no arithmetic: `llama` (plain, not Granite) and `lfm2`. (LFM3's
full layers are a map plus a permutation: the converter moves the rotated
lanes of q and k, and they are moved back here.) Spark
fuses q/k/v into one projection, Qwen3.5 interleaves the gate with q, and
Granite folds four scalars into the weights and moves the epsilon with them;
undoing those is a different job and each is refused by name rather than
guessed at.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np

from . import arch_lfm2, granite, pnf, quant, safet

# Copied from --ref beside the weights. Everything the tokenizer needs, and
# nothing that describes the weights themselves.
SIDECARS = ("config.json", "generation_config.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json",
            "chat_template.jinja", "vocab.json", "merges.txt")


class Out:
    """One tensor of the export: where it comes from, the shape it takes, and
    the converter's row (or, for a vector, lane) order where it moved one:
    the .pnf's row r is the checkpoint's row index[r]."""

    __slots__ = ("name", "src", "shape", "index")

    def __init__(self, name, src, shape, index=None):
        self.name, self.src, self.shape, self.index = name, src, shape, index


def _llama(p, cfg):
    """convert_llama_hf's `add` calls, read backwards."""
    if granite.is_granite(cfg):
        raise SystemExit("export-hf: this is a Granite checkpoint, whose converter "
                         "folds four scalars into the weights and moves rms_eps "
                         "with them; that is not inverted here")
    n_layers = int(cfg["num_hidden_layers"])
    hidden, vocab = int(cfg["hidden_size"]), int(cfg["vocab_size"])
    tied = bool(cfg.get("tie_word_embeddings", False))
    out = [Out("embedding", "model.embed_tokens.weight", (vocab, hidden))]
    if not tied:
        out.append(Out("lm_head", "lm_head.weight", (vocab, hidden)))
    for l in range(n_layers):
        b = "model.layers.%d." % l
        pairs = [("attn_norm", "input_layernorm.weight"),
                 ("wq", "self_attn.q_proj.weight"), ("wk", "self_attn.k_proj.weight"),
                 ("wv", "self_attn.v_proj.weight"), ("wo", "self_attn.o_proj.weight"),
                 ("q_norm", "self_attn.q_norm.weight"),
                 ("k_norm", "self_attn.k_norm.weight"),
                 ("ffn_norm", "post_attention_layernorm.weight"),
                 ("w_gate", "mlp.gate_proj.weight"), ("w_up", "mlp.up_proj.weight"),
                 ("w_down", "mlp.down_proj.weight")]
        for ours, theirs in pairs:
            name = "l%d.%s" % (l, ours)
            if p.has(name):                       # q_norm/k_norm only sometimes
                d = p.by_name[name]
                out.append(Out(name, b + theirs, _hf_shape(d)))
    out.append(Out("final_norm", "model.norm.weight", (hidden,)))
    return out


def _lfm2(p, cfg):
    """arch_lfm2's own plan, which already carries both names per tensor."""
    tj = json.load(open(os.path.join(p.ref, "tokenizer.json"), encoding="utf-8"))
    plan = arch_lfm2.plan_hf(cfg, arch_lfm2.real_vocab(tokenizer_json=tj))
    out = []
    for e in plan.entries:
        if not p.has(e.name):
            raise SystemExit("export-hf: %s is not in this .pnf" % e.name)
        d = p.by_name[e.name]
        # the conv taps are an nn.Conv1d: [channels, 1, width] on the HF side,
        # [channels, width] here, and the one axis is the group's input count
        shape = (d.rows, 1, d.cols) if e.name.endswith(".conv_w") else _hf_shape(d)
        out.append(Out(e.name, e.src.replace(".weight", "") + ".weight", shape, e.index))
    return out


def _hf_shape(d):
    return (d.rows, d.cols) if d.n_dims > 1 else (d.cols,)


PLANS = {"llama": _llama, "lfm2": _lfm2}
REFUSED = {
    "spark": "q, k and v ship fused as one q_k_v_proj and the converter splits them",
    "qwen35": "the gate is interleaved into q_proj and the converter de-interleaves it",
    "cohere": "logit_scale is folded into the final norm, and the embedding keeps "
              "the tokenizer's 255033 of the checkpoint's 262144 rows",
}


def dequant(p, name, index=None):
    """One tensor's bytes as bf16, through the definition of its weight type,
    with a moved order put back (Out.index): rows of a matrix, lanes of a
    vector."""
    d = p.by_name[name]
    x = quant.dequantize_rows(p.raw(d), d.type, d.rows, d.cols)
    if index is not None:
        x = x.reshape(d.rows, d.cols) if d.rows > 1 else x.reshape(1, -1)
        back = np.empty_like(x)
        if d.rows > 1:
            back[np.asarray(index)] = x
        else:
            back[:, np.asarray(index)] = x
        x = back
    return safet.f32_to_bf16(x).tobytes()


def run(model_path, out_dir, ref, verbose=True):
    p = pnf.Pnf(model_path)
    if p.arch in REFUSED:
        raise SystemExit("export-hf: arch %r: %s; not inverted here"
                         % (p.arch, REFUSED[p.arch]))
    if p.arch not in PLANS:
        raise SystemExit("export-hf: no inverse name map for arch %r" % p.arch)
    cfg_path = os.path.join(ref, "config.json")
    if not os.path.exists(cfg_path):
        raise SystemExit("%s: no config.json (--ref wants the checkpoint the "
                         ".pnf came from, for its config and tokenizer)" % ref)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    p.ref = ref
    plan = PLANS[p.arch](p, cfg)

    missing = [o.name for o in plan if not p.has(o.name)]
    if missing:
        raise SystemExit("export-hf: %s not in %s" % (", ".join(missing), model_path))
    extra = sorted(set(p.by_name) - {o.name for o in plan})
    if extra:
        print("  not exported (no HuggingFace name maps onto it): %s" % ", ".join(extra))

    os.makedirs(out_dir, exist_ok=True)
    tensors = [(o.src, "BF16", o.shape,
                (lambda n=o.name, ix=o.index: dequant(p, n, ix))) for o in plan]
    path = os.path.join(out_dir, "model.safetensors")
    safet.write(path, tensors, metadata={"format": "pt"})

    copied = []
    for name in SIDECARS:
        src = os.path.join(ref, name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(out_dir, name))
            copied.append(name)
    # the export is bf16 whatever the reference said it was
    cfg["torch_dtype"] = cfg["dtype"] = "bfloat16"
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    if verbose:
        types = {}
        for o in plan:
            types[pnf.TYPE_NAMES[p.by_name[o.name].type]] = \
                types.get(pnf.TYPE_NAMES[p.by_name[o.name].type], 0) + 1
        print("%s: %d tensors from %s (%s) -> bf16, %.1f MB"
              % (path, len(plan), model_path,
                 ", ".join("%d %s" % (v, k) for k, v in sorted(types.items())),
                 os.path.getsize(path) / 1e6))
        print("  config and tokenizer from %s: %s" % (ref, ", ".join(copied)))
        print("  check it: pinfer-tools ref %s --ids 1,2,3 --save-logits a.npy"
              % model_path)
        print("            pinfer-tools ref %s --hf-dir %s --ids 1,2,3 --save-logits b.npy"
              % (model_path, out_dir))
    p.close()
    return 0
