"""export-lora: a PEFT adapter directory into a .pna.

    pinfer-tools export-lora base.pnf adapter_dir/ -o tuned.pna [--type q8_0|f32]

Reads `adapter_config.json` for r, lora_alpha and the targets and
`adapter_model.safetensors` for the matrices, maps HuggingFace module names to
the canonical tensor names of the base .pnf, and writes A [r, cols] and B
[rows, rank_pad] with the base's payload digest so the engine can refuse an
adapter against the wrong weights.

The runtime adds (alpha/r) * B(A x) after the base matmul that owns the
target, which is what PEFT computes and what the merged path folds in, so the
three agree up to quantization.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from . import pnf, safet

# The leaf of an HF module path -> the canonical suffix. Both families of
# names live here because both convert into the same canonical tensors:
# llama/SmolLM2/Qwen on the left of each group, LFM2 on the right.
SUFFIX = {
    "self_attn.q_proj": "wq", "self_attn.k_proj": "wk", "self_attn.v_proj": "wv",
    "self_attn.o_proj": "wo", "self_attn.out_proj": "wo",
    "mlp.gate_proj": "w_gate", "mlp.up_proj": "w_up", "mlp.down_proj": "w_down",
    "feed_forward.w1": "w_gate", "feed_forward.w2": "w_down", "feed_forward.w3": "w_up",
    "conv.in_proj": "conv_in", "conv.out_proj": "conv_out",
    "shortconv.in_proj": "conv_in", "shortconv.out_proj": "conv_out",
}

LAYER_RE = re.compile(r"^(?:.*\.)?layers\.(\d+)\.(.+)$")

# Which spelling of SUFFIX each architecture uses, in the order a checkpoint
# lists them. A name belongs here only if SUFFIX maps it and the canonical
# tensor it maps to is one the base holds as a whole matrix, so every module
# `lora-targets` prints is a module a .pna can carry. What is deliberately
# absent is anything the converter fused, split or permuted on the way in -
# Spark's q_k_v_proj, Qwen3.5's interleaved gate, Granite's shared_mlp - since
# PEFT would happily attach to those and the export would then be partial.
ARCH_MODULES = {
    "llama": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
              "self_attn.o_proj",
              "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
    "lfm2": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
             "self_attn.out_proj", "conv.in_proj", "conv.out_proj",
             "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"],
    # LFM3 is arch lfm2 with o_proj for the attention's output (its gate_proj
    # is held at f32 and is no target)
    "lfm3": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
             "self_attn.o_proj", "conv.in_proj", "conv.out_proj",
             "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"],
}


def moved(base):
    """The base's matrices whose rows the converter permuted: LFM3's full
    layers' wq and wk, whose rotated lanes it moved down (arch_lfm2's
    lfm3_rope). A PEFT B for one of them is in the checkpoint's row order
    and would be added to the wrong rows, so those targets are refused, not
    carried."""
    pr = base.params
    hd = pr.get("head_dim")
    if base.arch != "lfm2" or pr.get("rope_dim", hd) == hd:
        return set()
    return {"l%d.%s" % (l, t) for l in range(int(pr["n_layers"]))
            if pr.get("l%d.kind" % l) == 0 for t in ("wq", "wk")}


def lora_targets(base_path):
    """The PEFT target_modules for this .pnf: every module this file's
    architecture spells and this file actually holds, and nothing else."""
    base = pnf.Pnf(base_path)
    try:
        lfm3 = base.arch == "lfm2" and base.params.get("attn_gate")
        mods = ARCH_MODULES.get("lfm3" if lfm3 else base.arch)
        if mods is None:
            raise SystemExit("lora-targets: arch %r fuses or permutes its "
                             "projections on the way into a .pnf, so a PEFT "
                             "adapter on the checkpoint's modules cannot be "
                             "carried tensor for tensor" % base.arch)
        n = int(base.params["n_layers"])
        out = []
        perm = moved(base)
        for m in mods:
            suffix = SUFFIX[m]
            if not any(base.has("l%d.%s" % (l, suffix)) for l in range(n)):
                continue
            # PEFT's target names a leaf in every layer, so q_proj is out
            # wherever one layer's rows were moved
            if any("l%d.%s" % (l, suffix) in perm for l in range(n)):
                continue
            # PEFT matches the tail of a module path, and LFM2 spells both the
            # attention's and the short conv's output projection `out_proj`:
            # one entry attaches to both, and both are carried.
            leaf = m.split(".")[-1]
            if leaf not in out:
                out.append(leaf)
        return out
    finally:
        base.close()


def targets_run(base_path):
    for m in lora_targets(base_path):
        print(m)
    return 0


def canonical(module: str):
    """An HF module path -> the base's canonical tensor name, or None."""
    if module.endswith("lm_head") or module == "lm_head":
        return "lm_head"
    m = LAYER_RE.match(module)
    if not m:
        return None
    leaf = SUFFIX.get(m.group(2))
    return "l%s.%s" % (m.group(1), leaf) if leaf else None


def collect(reader):
    """{module path: (A, B)} from a PEFT state dict."""
    out = {}
    for key in reader.names():
        for tag in (".lora_A.weight", ".lora_B.weight"):
            if not key.endswith(tag):
                continue
            mod = key[: -len(tag)]
            if mod.startswith("base_model.model."):
                mod = mod[len("base_model.model."):]
            a, b = out.get(mod, (None, None))
            if tag == ".lora_A.weight":
                a = reader.get(key).astype(np.float32)
            else:
                b = reader.get(key).astype(np.float32)
            out[mod] = (a, b)
    for key in reader.names():
        if "lora_magnitude_vector" in key:
            raise SystemExit("export-lora: this adapter is DoRA (it has magnitude "
                             "vectors); the .pna format carries plain LoRA only")
    return out


def run(base_path, adapter_dir, out, type_=pnf.Q8_0):
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    if not os.path.exists(cfg_path):
        raise SystemExit("%s: no adapter_config.json" % adapter_dir)
    cfg = json.load(open(cfg_path))
    rank = int(cfg["r"])
    alpha = float(cfg.get("lora_alpha", rank))
    if cfg.get("use_rslora"):
        # rank-stabilised LoRA scales by alpha/sqrt(r); the file's scaling is
        # alpha/r, so the stored alpha absorbs the difference exactly.
        alpha = alpha * np.sqrt(rank)
    if cfg.get("peft_type", "LORA") != "LORA":
        raise SystemExit("export-lora: peft_type %r is not LORA" % cfg.get("peft_type"))

    base = pnf.Pnf(base_path)
    reader = safet.Reader(adapter_dir)
    pairs = collect(reader)
    if not pairs:
        raise SystemExit("%s: no lora_A/lora_B tensors" % adapter_dir)

    targets, skipped = [], []
    perm = moved(base)
    for mod in sorted(pairs):
        A, B = pairs[mod]
        name = canonical(mod)
        if name is None or not base.has(name):
            skipped.append("%s (%s)" % (mod, "unmapped" if name is None
                                        else "no tensor %s in the base" % name))
            continue
        if name in perm:
            raise SystemExit("export-lora: %s -> %s, whose rows the converter moved"
                             " (LFM3's rotated lanes): an adapter on q_proj or k_proj"
                             " is not carried for this base" % (mod, name))
        if A is None or B is None:
            raise SystemExit("%s: only half of the A/B pair is present" % mod)
        d = base.by_name[name]
        rows, cols = d.rows, d.cols
        if A.shape != (rank, cols) or B.shape != (rows, rank):
            raise SystemExit("%s -> %s: A %s and B %s, base is [%d, %d] at rank %d"
                             % (mod, name, A.shape, B.shape, rows, cols, rank))
        targets.append((name, A, B))
    if not targets:
        raise SystemExit("export-lora: nothing mapped onto %s. Skipped: %s"
                         % (base_path, "; ".join(skipped)))
    if skipped:
        print("  skipped: %s" % "; ".join(skipped))

    pnf.write_pna(out, base.name, base.digest, rank, alpha, targets, type_)
    size = os.path.getsize(out)
    print("%s: rank %d, alpha %g, %d targets, %s, %.2f MB against %s"
          % (out, rank, alpha, len(targets), pnf.TYPE_NAMES[type_], size / 1e6, base.name))
    print("  base digest %s" % base.digest.hex())
    for name, A, B in targets:
        print("    %-18s A[%d, %d]  B[%d, %d]" % (name, A.shape[0], A.shape[1],
                                                  B.shape[0], B.shape[1]))
    base.close()
    return 0
