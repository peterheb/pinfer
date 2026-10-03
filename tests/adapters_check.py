#!/usr/bin/env python3
"""M4 end to end on SmolLM2-360M: steering vectors, LoRA, and the merged path.

    python3 tests/adapters_check.py --hf-dir path/to/SmolLM2-360M-Instruct \
        --work /tmp/adapters

The checkpoint directory can come from $HF_DIR instead of --hf-dir.

Needs a build of `pinfer` with the llama arch (the numbers below are quoted
for BACKEND=ref) and a python with numpy, torch, transformers and peft:

    make BACKEND=ref ARCH=llama
    uv pip install --python .venv/bin/python torch --index-url \\
        https://download.pytorch.org/whl/cpu
    uv pip install --python .venv/bin/python transformers peft

Three checks, and each one is chosen so that a failure says where the fault
is rather than that something moved:

  1. steering. The engine with --steer against the numpy reference with
     --steer on the *same* .pnf, which removes quantization from both sides
     and leaves only the hook; and HuggingFace with a forward hook at the same
     layer against `ref --hf-dir --steer`, which removes the engine and leaves
     only the definition of the hook point.
  2. LoRA. A tiny PEFT adapter, exported, then the engine against the numpy
     reference on the same .pnf, and `ref --hf-dir --lora` against PEFT's own
     logits — at --type f32 that comparison is exact arithmetic, so it is the
     one that says the format and the order of operations are right.
  3. merge. The same adapter folded into the checkpoint, requantized, and run:
     the merged file and the runtime adapter must land in the same place to
     within what the base's quantization costs.

Every threshold is an absolute logit difference and is stated where it is
asserted.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IDS = "504,3575,282,4649,314"        # "The capital of France is"
LAYER = 16

PAIRS = [
    {"pos": "I love this. It is wonderful and I am delighted.",
     "neg": "I hate this. It is terrible and I am disgusted."},
    {"pos": "What a beautiful morning, everything is going well.",
     "neg": "What an awful morning, everything is going badly."},
    {"pos": "The service was excellent and the staff were kind.",
     "neg": "The service was appalling and the staff were rude."},
    {"pos": "This is the best news I have heard all year.",
     "neg": "This is the worst news I have heard all year."},
]

# 50 short lines in one narrow register, so a handful of steps moves the
# weights somewhere the base was not and the adapter is not noise.
SUBJECTS = ["the kettle", "a magpie", "the harbour", "my bicycle", "the orchard"]
VERBS = ["hums", "clatters", "drifts", "settles", "gleams"]
CORPUS = (["Field note: %s %s at dawn. Observed on day %d." % (s, v, i)
           for i, (s, v) in enumerate((s, v) for s in SUBJECTS for v in VERBS)] * 2)[:50]

fails = []


def check(name, value, limit, unit="max |dlogit|"):
    ok = value <= limit
    print("  %-58s %s %.5f  (limit %.4g)  %s"
          % (name, unit, value, limit, "ok" if ok else "FAIL"))
    if not ok:
        fails.append(name)
    return ok


def note(name, value, unit="max |dlogit|"):
    print("  %-58s %s %.5f" % (name, unit, value))


def run(cmd, **kw):
    r = subprocess.run(cmd, **kw)
    if r.returncode != 0:
        raise SystemExit("failed: %s" % " ".join(cmd))
    return r


def tools(py, *args):
    return run([py, "-m", "pinfer_tools.cli"] + list(args), cwd=ROOT,
               env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "tools")))


def engine(binary, *args, no_i8=True):
    env = dict(os.environ)
    if no_i8:
        env["PN_NO_I8"] = "1"
    return run([binary] + list(args), cwd=ROOT, env=env,
               stdout=subprocess.DEVNULL)


# --------------------------------------------------------------- torch side

def hf_model(hf_dir):
    import torch
    from transformers import AutoModelForCausalLM
    return torch, AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32).eval()


def hf_steer_vector(hf_dir, layer, out):
    """The mean pos-minus-neg difference at output_hidden_states[layer+1]."""
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_dir)
    _, m = hf_model(hf_dir)

    def h(text):
        ids = tok(text, add_special_tokens=False, return_tensors="pt")
        with torch.no_grad():
            o = m(**ids, output_hidden_states=True)
        return o.hidden_states[layer + 1][0, -1].numpy().astype(np.float64)

    acc = sum(h(p["pos"]) - h(p["neg"]) for p in PAIRS) / len(PAIRS)
    np.save(out, acc.astype(np.float32))
    return acc


def hf_hooked_logits(hf_dir, layer, vec, ids, scale=1.0):
    """HuggingFace with a forward hook adding `vec` at layer `layer`'s output,
    which is the same place the engine adds it."""
    import torch
    torch_, m = hf_model(hf_dir)
    v = torch.tensor(np.asarray(vec, np.float32)) * scale

    def hook(mod, args, out):
        return (out[0] + v,) + out[1:] if isinstance(out, tuple) else out + v

    handle = m.model.layers[layer].register_forward_hook(hook) if vec is not None else None
    with torch.no_grad():
        o = m(input_ids=torch.tensor([[int(x) for x in ids.split(",")]]))
    if handle:
        handle.remove()
    return o.logits[0].numpy().astype(np.float32)


def train_lora(hf_dir, out_dir, steps=30):
    import torch
    from transformers import AutoTokenizer
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(hf_dir)
    _, base = hf_model(hf_dir)
    m = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
                                        target_modules=["q_proj", "v_proj"],
                                        task_type="CAUSAL_LM"))
    batch = tok(CORPUS, return_tensors="pt", padding=True, truncation=True, max_length=32)
    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-3)
    m.train()
    for step in range(steps):
        out = m(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                labels=labels)
        out.loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 10 == 0 or step == steps - 1:
            print("    step %2d loss %.4f" % (step, float(out.loss)))
    m.eval()
    m.save_pretrained(out_dir)
    with torch.no_grad():
        lg = m(input_ids=torch.tensor([[int(x) for x in IDS.split(",")]])).logits[0]
    np.save(os.path.join(out_dir, "peft_logits.npy"), lg.numpy().astype(np.float32))


# -------------------------------------------------------------------- steps

def steering(a, W):
    print("1. steering (.pnv)")
    hf_vec = os.path.join(W, "hf_vec.npy")
    hf_steer_vector(a.hf_dir, LAYER, hf_vec)

    # the same vector the other way: the numpy reference over the quantized
    # .pnf, which is what `pinfer-tools steer --pairs` does on a machine with
    # no torch.
    json.dump(PAIRS, open(os.path.join(W, "pairs.json"), "w"))
    tools(a.python, "steer", a.model, "--pairs", os.path.join(W, "pairs.json"),
          "--layers", str(LAYER), "-o", os.path.join(W, "pn.pnv"),
          "--pinfer", a.pinfer)

    from pinfer_tools import pnf
    _, ents = pnf.read_pnv(os.path.join(W, "pn.pnv"))
    hf = np.load(hf_vec).astype(np.float64)
    pn = ents[0][2].astype(np.float64)
    cos = float(hf @ pn / np.linalg.norm(hf) / np.linalg.norm(pn))
    check("vector from the q4_1 .pnf vs from the bf16 checkpoint", 1 - cos, 0.15,
          unit="1 - cosine     ")

    pnv = os.path.join(W, "hf.pnv")
    tools(a.python, "steer", a.model, "--from-npy", hf_vec, "--layer", str(LAYER),
          "-o", pnv)

    # engine against its own numpy reference, both on the .pnf: only the hook.
    for tag, extra in (("plain", []), ("steer", ["--steer", pnv])):
        engine(a.pinfer, "logits", a.model, "--ids", IDS, "--dump",
               os.path.join(W, "eng_%s.npy" % tag), *extra)
        tools(a.python, "ref", a.model, "--ids", IDS, "--all", "--top", "1",
              "--save-logits", os.path.join(W, "ref_%s.npy" % tag), *extra)
    base = np.abs(np.load(os.path.join(W, "eng_plain.npy"))
                  - np.load(os.path.join(W, "ref_plain.npy"))).max()
    with_ = np.abs(np.load(os.path.join(W, "eng_steer.npy"))
                   - np.load(os.path.join(W, "ref_steer.npy"))).max()
    note("engine vs numpy ref, no adapter (the float32 baseline)", float(base))
    check("engine --steer vs numpy ref --steer, same .pnf", float(with_), 5e-2)

    # HuggingFace's own hook against the reference on the checkpoint: only the
    # definition of the hook point. bf16 weights read exactly into float64 on
    # one side and float32 on the other, so 1e-2 is generous.
    hooked = hf_hooked_logits(a.hf_dir, LAYER, np.load(hf_vec), IDS)
    tools(a.python, "ref", a.model, "--hf-dir", a.hf_dir, "--ids", IDS, "--all",
          "--top", "1", "--steer", pnv,
          "--save-logits", os.path.join(W, "refhf_steer.npy"))
    d = np.abs(hooked - np.load(os.path.join(W, "refhf_steer.npy"))).max()
    check("HF forward hook vs ref --hf-dir --steer", float(d), 1e-2)

    moved = np.abs(np.load(os.path.join(W, "eng_steer.npy"))
                   - np.load(os.path.join(W, "eng_plain.npy"))).max()
    note("the vector moved the engine's logits by", float(moved))


def lora(a, W):
    print("2. LoRA (.pna)")
    adapter = os.path.join(W, "adapter")
    if not os.path.exists(os.path.join(adapter, "adapter_model.safetensors")):
        train_lora(a.hf_dir, adapter, a.steps)
    peft = np.load(os.path.join(adapter, "peft_logits.npy"))

    for ty in ("q8_0", "f32"):
        pna = os.path.join(W, "a_%s.pna" % ty)
        tools(a.python, "export-lora", a.model, adapter, "-o", pna, "--type", ty)
        tools(a.python, "ref", a.model, "--hf-dir", a.hf_dir, "--ids", IDS, "--all",
              "--top", "1", "--lora", pna,
              "--save-logits", os.path.join(W, "refhf_lora_%s.npy" % ty))
        d = np.abs(np.load(os.path.join(W, "refhf_lora_%s.npy" % ty)) - peft).max()
        # f32 A and B make the .pna arithmetic exact; q8_0 costs a little.
        check("ref --hf-dir --lora (%-4s A/B) vs PEFT's own logits" % ty,
              float(d), 1e-3 if ty == "f32" else 5e-2)

    pna = os.path.join(W, "a_q8_0.pna")
    engine(a.pinfer, "logits", a.model, "--ids", IDS, "--lora", pna,
           "--dump", os.path.join(W, "eng_lora.npy"))
    tools(a.python, "ref", a.model, "--ids", IDS, "--all", "--top", "1", "--lora", pna,
          "--save-logits", os.path.join(W, "ref_lora.npy"))
    d = np.abs(np.load(os.path.join(W, "eng_lora.npy"))
               - np.load(os.path.join(W, "ref_lora.npy"))).max()
    check("engine --lora vs numpy ref --lora, same .pnf", float(d), 5e-2)

    moved = np.abs(np.load(os.path.join(W, "eng_lora.npy"))
                   - np.load(os.path.join(W, "eng_plain.npy"))).max()
    note("the adapter moved the engine's logits by", float(moved))

    # A .pna carries the base's payload digest, and an adapter run against the
    # wrong weights is silently wrong, so the refusal is part of the format.
    bad = os.path.join(W, "bad_digest.pna")
    blob = bytearray(open(pna, "rb").read())
    blob[72] ^= 0xFF                     # the first byte of pna_header.base_digest
    open(bad, "wb").write(bytes(blob))
    r = subprocess.run([a.pinfer, "logits", a.model, "--ids", IDS, "--lora", bad],
                       cwd=ROOT, capture_output=True)
    msg = r.stderr.decode("utf-8", "replace")
    ok = r.returncode != 0 and "digest" in msg
    print("  %-58s %s" % ("a mismatched base digest is refused", "ok" if ok else "FAIL"))
    if not ok:
        fails.append("digest refusal")
    else:
        print("      %s" % msg.strip().splitlines()[0][:150])


def merged(a, W):
    print("3. the merged path")
    adapter = os.path.join(W, "adapter")
    out_dir = os.path.join(W, "merged")
    tools(a.python, "merge", a.hf_dir, adapter, "-o", out_dir)
    # The same weight type as the base, so the only difference between the two
    # paths is where the product is added rather than how it is stored.
    from pinfer_tools import pnf
    p = pnf.Pnf(a.model)
    wtype = pnf.TYPE_NAMES[p.weight_type]
    p.close()
    merged_pnf = os.path.join(W, "merged.pnf")
    tools(a.python, "convert", out_dir, merged_pnf, "--type", wtype)
    engine(a.pinfer, "logits", merged_pnf, "--ids", IDS,
           "--dump", os.path.join(W, "eng_merged.npy"))
    m = np.load(os.path.join(W, "eng_merged.npy"))
    r = np.load(os.path.join(W, "eng_lora.npy"))
    b = np.load(os.path.join(W, "eng_plain.npy"))
    quant_noise = float(np.abs(r - b).max())
    d = float(np.abs(m - r).max())
    note("merged .pnf vs runtime --lora, both %s" % wtype, d)
    # The two paths differ only by requantizing after the merge, which cannot
    # be larger than what the adapter itself moved.
    check("merged vs runtime, against the size of the adapter's effect",
          d, max(0.5, 0.5 * quant_noise))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "smollm2-360m.pnf"))
    ap.add_argument("--hf-dir", default=os.environ.get("HF_DIR"),
                    help="the SmolLM2-360M-Instruct checkpoint directory "
                         "(default: $HF_DIR)")
    ap.add_argument("--pinfer", default=os.path.join(ROOT, "pinfer"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work", default=os.path.join(ROOT, "tests", ".adapters"))
    ap.add_argument("--steps", type=int, default=30, help="LoRA training steps")
    ap.add_argument("--only", default=None, choices=("steer", "lora", "merge"))
    a = ap.parse_args()
    if not a.hf_dir:
        raise SystemExit("adapters_check: name the SmolLM2-360M-Instruct "
                         "checkpoint with --hf-dir or $HF_DIR")

    for p in (a.model, a.hf_dir, a.pinfer):
        if not os.path.exists(p):
            raise SystemExit("missing %s" % p)
    os.makedirs(a.work, exist_ok=True)
    sys.path.insert(0, os.path.join(ROOT, "tools"))

    if a.only in (None, "steer"):
        steering(a, a.work)
    if a.only in (None, "lora", "merge"):
        lora(a, a.work)
    if a.only in (None, "merge"):
        merged(a, a.work)

    print("\n%s" % ("all checks passed" if not fails else "FAILED: " + ", ".join(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
