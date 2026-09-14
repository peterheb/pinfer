"""merge: fold a PEFT adapter into a bf16 checkpoint.

    pinfer-tools merge hf_dir adapter_dir -o merged_hf_dir

W + (alpha/r) * B A, computed in float32 and written back as bf16 safetensors
with the config and tokenizer files copied, so `pinfer-tools convert` can
quantize the result like any other checkpoint. This is the merged path of SPEC
section 8.3: one model file per adapter, and requantization after the fact, as
against `--lora`, which keeps the quantized base and adds the same product at
run time.

numpy only, on purpose: the merge has to be reproducible on a machine with no
torch, and the arithmetic is one gemm per target.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np

from . import export_lora, safet

# Everything a converter or a tokenizer needs, copied verbatim when present.
SIDECARS = ("config.json", "generation_config.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
            "merges.txt", "added_tokens.json", "chat_template.jinja")


def run(hf_dir, adapter_dir, out_dir):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    rank = int(cfg["r"])
    alpha = float(cfg.get("lora_alpha", rank))
    scale = alpha / np.sqrt(rank) if cfg.get("use_rslora") else alpha / rank

    base = safet.Reader(hf_dir)
    pairs = export_lora.collect(safet.Reader(adapter_dir))
    deltas = {}
    for mod, (A, B) in pairs.items():
        w = mod + ".weight"
        if w not in base:
            raise SystemExit("%s: the base has no %s" % (hf_dir, w))
        if A is None or B is None:
            raise SystemExit("%s: only half of the A/B pair is present" % mod)
        deltas[w] = (A, B)
    if not deltas:
        raise SystemExit("%s: no lora_A/lora_B tensors" % adapter_dir)

    os.makedirs(out_dir, exist_ok=True)

    def producer(name):
        def make():
            if name in deltas:
                A, B = deltas[name]
                w = base.get(name).astype(np.float32)
                if (B.shape[0], A.shape[1]) != w.shape:
                    raise SystemExit("%s: B A is [%d, %d], the weight is %s"
                                     % (name, B.shape[0], A.shape[1], w.shape))
                w = w + scale * (B @ A)
                return safet.f32_to_bf16(w).tobytes()
            if base.dtype(name) == "BF16":
                return base.raw(name)          # untouched weights pass through
            return safet.f32_to_bf16(base.get(name)).tobytes()
        return make

    names = sorted(base.names())
    tensors = [(n, "BF16", base.shape(n), producer(n)) for n in names]
    out = os.path.join(out_dir, "model.safetensors")
    safet.write(out, tensors, metadata={"format": "pt"})

    for f in SIDECARS:
        src = os.path.join(hf_dir, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, f))

    print("%s: %d tensors, %d merged at scale %g, %.2f GB bf16"
          % (out, len(names), len(deltas), scale, os.path.getsize(out) / 1e9))
    for n in sorted(deltas):
        print("    %s" % n)
    return 0
