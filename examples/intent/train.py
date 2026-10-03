#!/usr/bin/env python3
"""LoRA on SmolLM2-360M-Instruct so it answers commands with this schema.

    python3 train.py --hf-dir ~/dl/SmolLM2-360M-Instruct --out adapter/

Needs torch and peft. The prompt is rendered with the checkpoint's own
apply_chat_template, and --verify (on by default) renders one record through
`pinfer --dump-prompt` as well and diffs the two in token ids, because
training on a prompt the engine does not produce is the failure that shows up
only as a slightly worse model.

The loss is the assistant turn and nothing else: labels are -100 over the
system and user tokens and over padding, so the gradient never asks the model
to predict the system prompt it is given on every request.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from gen_data import system_prompt            # noqa: E402  (same directory)


def targets_for(model_pnf, override):
    """Which modules the LoRA attaches to.

    Not a list in this file: `pinfer-tools lora-targets` reads the .pnf and
    answers for its architecture, so what trains is exactly what `export-lora`
    can carry and an adapter is never silently half-exported. --targets wins
    where someone wants something else.
    """
    if override:
        return [t.strip() for t in override.split(",") if t.strip()]
    sys.path.insert(0, os.path.join(ROOT, "tools"))     # the tree's own copy
    from pinfer_tools.export_lora import lora_targets
    return lora_targets(model_pnf)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode(tok, rows, max_len):
    """(prompt ids, answer ids) per row, dropped if it does not fit."""
    out, dropped = [], 0
    eos = tok.eos_token_id      # the token the engine stops on, per checkpoint
    for r in rows:
        m = r["messages"]
        text = tok.apply_chat_template(m[:2], tokenize=False, add_generation_prompt=True)
        p = tok(text, add_special_tokens=False)["input_ids"]
        # the answer, then that stop token. The newline the template puts
        # after it belongs to the next turn, and the engine never generates it.
        a = tok(m[2]["content"], add_special_tokens=False)["input_ids"] + [eos]
        if len(p) + len(a) > max_len:
            dropped += 1
            continue
        out.append((p, a))
    if dropped:
        print("  %d of %d rows over %d tokens, dropped" % (dropped, len(rows), max_len))
    return out


def batches(torch, items, size, pad, shuffle, rng):
    idx = list(range(len(items)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), size):
        chunk = [items[j] for j in idx[i:i + size]]
        n = max(len(p) + len(a) for p, a in chunk)
        ids = torch.full((len(chunk), n), pad, dtype=torch.long)
        mask = torch.zeros((len(chunk), n), dtype=torch.long)
        lab = torch.full((len(chunk), n), -100, dtype=torch.long)
        for b, (p, a) in enumerate(chunk):
            s = p + a
            ids[b, :len(s)] = torch.tensor(s)
            mask[b, :len(s)] = 1
            lab[b, len(p):len(s)] = torch.tensor(a)
        yield ids, mask, lab


def verify_template(tok, row, model_pnf, pinfer):
    """The engine's rendering and the tokenizer's, diffed in token ids."""
    work = tempfile.mkdtemp(prefix="intent-verify-")
    msgs = row["messages"][:2]
    mpath = os.path.join(work, "verify_messages.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(msgs, f)
    r = subprocess.run([pinfer, model_pnf, "--dump-prompt", "--messages", mpath,
                        "--no-warm"], capture_output=True, cwd=ROOT)
    if r.returncode != 0:
        print("  verify: %s did not run (%s); skipped"
              % (pinfer, r.stderr.decode("utf-8", "replace").strip()[:120]))
        return
    eng = r.stdout.decode("utf-8")
    eng = eng[:-1] if eng.endswith("\n") else eng     # --dump-prompt's own newline
    hf = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    rpath = os.path.join(work, "verify_render.txt")
    with open(rpath, "w", encoding="utf-8") as f:
        f.write(eng)
    r = subprocess.run([pinfer, "tokenize", model_pnf, "--raw", "--file", rpath],
                       capture_output=True, cwd=ROOT)
    eng_ids = [int(x) for x in r.stdout.split()]
    hf_ids = tok(hf, add_special_tokens=False)["input_ids"]
    same = hf_ids == eng_ids
    shutil.rmtree(work, ignore_errors=True)
    print("  verify: engine %d ids, tokenizer %d ids, %s"
          % (len(eng_ids), len(hf_ids), "identical" if same else "DIFFERENT"))
    if not same:
        for i in range(min(len(hf_ids), len(eng_ids))):
            if hf_ids[i] != eng_ids[i]:
                print("    first differ at %d: hf %s, engine %s"
                      % (i, hf_ids[i:i + 6], eng_ids[i:i + 6]))
                break
        raise SystemExit("training would render a prompt the engine does not")


def evaluate(torch, model, items, batch, pad, device):
    model.eval()
    tot = n = 0
    with torch.no_grad():
        for ids, mask, lab in batches(torch, items, batch, pad, False, random.Random(0)):
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                        labels=lab.to(device))
            k = int((lab != -100).sum())
            tot += float(out.loss.detach()) * k
            n += k
    model.train()
    return tot / max(1, n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-dir", default=os.path.expanduser("~/dl/SmolLM2-360M-Instruct"))
    ap.add_argument("--train", default=os.path.join(HERE, "train.jsonl"))
    ap.add_argument("--val", default=os.path.join(HERE, "val.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "adapter"))
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16, help="CPU only")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "smollm2-360m.pnf"),
                    help="the .pnf the adapter will be served on, relative to "
                         "where you run this")
    ap.add_argument("--pinfer", default="./pinfer")
    ap.add_argument("--targets", default=None,
                    help="comma-separated module names; the default is "
                         "what `pinfer-tools lora-targets` prints for --model")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args(argv)
    # relative to the caller, as a shell user means it; the engine runs from ROOT
    a.model = os.path.abspath(a.model)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(a.threads)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print("device %s, %s" % (device, dtype))

    tok = AutoTokenizer.from_pretrained(a.hf_dir)
    targets = targets_for(a.model, a.targets)
    print("targets: %s" % " ".join(targets))
    train_rows, val_rows = load(a.train), load(a.val)
    if not a.no_verify:
        verify_template(tok, train_rows[0], a.model, a.pinfer)
    # the system turn is identical on every row, so this is also what the
    # server's prefix reuse will see
    assert all(r["messages"][0]["content"] == system_prompt() for r in train_rows)

    tr = encode(tok, train_rows, a.max_len)
    va = encode(tok, val_rows, a.max_len)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    print("  %d train, %d val, longest %d tokens"
          % (len(tr), len(va), max(len(p) + len(x) for p, x in tr)))

    base = AutoModelForCausalLM.from_pretrained(a.hf_dir, dtype=dtype).to(device)
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none",
        target_modules=targets, task_type="CAUSAL_LM"))
    # the adapter trains in float32 even where the base is bf16: 16 bits of
    # mantissa under a 2e-4 step loses most of the update.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(math.ceil(len(tr) / a.batch) / a.accum)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    model.train()
    t0 = time.time()
    for epoch in range(a.epochs):
        tot = n = seen = 0
        for ids, mask, lab in batches(torch, tr, a.batch, pad, True, rng):
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                        labels=lab.to(device))
            (out.loss / a.accum).backward()
            seen += 1
            if seen % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            k = int((lab != -100).sum())
            tot += float(out.loss.detach()) * k
            n += k
        print("epoch %d  train %.4f  val %.4f  %.0f s"
              % (epoch + 1, tot / n, evaluate(torch, model, va, a.batch, pad, device),
                 time.time() - t0))

    model.save_pretrained(a.out)
    print("adapter -> %s  (%.0f s total)" % (a.out, time.time() - t0))
    print("next: pinfer-tools export-lora %s %s -o %s"
          % (a.model, a.out, os.path.join(HERE, "intent-%s.pna"
                 % os.path.splitext(os.path.basename(a.model))[0])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
