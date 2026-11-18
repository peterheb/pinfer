#!/usr/bin/env python3
"""mmBERT's token heads, converted and run, against the torch modules they
came from (docs/token-classification.md).

    tests/mmbertheads.py ~/pinfer-models/dl/mmBERT-small WORKDIR [--type f32]

Two checkpoints are made in WORKDIR from the base model's body and heads
initialised at random from a fixed seed, as a fine-tune would leave them
before training:

  * stock: transformers' ModernBertForTokenClassification, 7 labels, saved
    under its own names (head.*, classifier.*) with id2label in config.json;
  * pair:  the speaker-naming design - ModernBertPredictionHead, then a span
    head of 7 labels and a relation head of 6 - saved under the contract's
    names (head.*, token_heads.<name>.*) with token_heads.json.

The body is not copied: each checkpoint's model.safetensors.index.json maps
the body's tensors to the base file and the heads' to a small file of their
own. Each is converted (--type, f32 by default, with --kv-f32 as the
parity build is), run through `pinfer logits
--json` on a few texts, and held to the torch module's logits in fp32: the
largest difference as a share of the largest logit, and argmax agreement at
every position. With --type q8_0 the same comparison says what the
quantised body does to the labels.

Needs torch, transformers and safetensors.
"""
import argparse, json, os, shutil, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
TEXTS = [
    "<unused0> Hi, I'm Maria, and this is my colleague Tom Becker. <unused1> Thanks Maria.",
    "<unused2> Guten Morgen, ich bin Herr Schmidt. <unused0> Hallo Herr Schmidt!",
    "<unused1> 今日は田中さんと話しました。 <unused0> そうですか。",
    "<unused0> Bonjour à tous. Je m'appelle Claire Dubois. <unused3> Merci, Claire.",
]
SPAN = ["O", "B-NAME", "I-NAME", "B-ROLE", "I-ROLE", "B-ORG", "I-ORG"]
REL = ["NA", "SELF", "PREV", "NEXT", "PRESENT", "NOT_SPEAKER"]


def make(base, out, kind, seed):
    import torch
    from safetensors.torch import save_file
    from transformers import AutoConfig
    from transformers.models.modernbert.modeling_modernbert import (
        ModernBertForTokenClassification, ModernBertPredictionHead)
    os.makedirs(out, exist_ok=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if os.path.exists(os.path.join(base, f)):
            shutil.copy(os.path.join(base, f), out)
    body = os.path.join(out, "body.safetensors")
    if not os.path.exists(body):
        os.symlink(os.path.abspath(os.path.join(base, "model.safetensors")), body)
    cfg = AutoConfig.from_pretrained(base)
    torch.manual_seed(seed)
    if kind == "stock":
        cfg.num_labels = len(SPAN)
        cfg.id2label = dict(enumerate(SPAN))
        cfg.label2id = {v: k for k, v in cfg.id2label.items()}
        cfg.architectures = ["ModernBertForTokenClassification"]
        m = ModernBertForTokenClassification(cfg)
        heads = {k: v.contiguous() for k, v in m.state_dict().items()
                 if k.startswith(("head.", "classifier."))}
    else:
        cfg.architectures = ["ModernBertModel"]
        trunk = ModernBertPredictionHead(cfg)
        lin = {"span": torch.nn.Linear(cfg.hidden_size, len(SPAN)),
               "relation": torch.nn.Linear(cfg.hidden_size, len(REL))}
        heads = {"head." + k: v for k, v in trunk.state_dict().items()}
        for n, l in lin.items():
            heads["token_heads.%s.weight" % n] = l.weight.detach()
            heads["token_heads.%s.bias" % n] = l.bias.detach()
        json.dump({"prediction_head": True,
                   "heads": [{"name": "span", "labels": SPAN}, {"name": "relation", "labels": REL}],
                   "label": "first subword of each word"},
                  open(os.path.join(out, "token_heads.json"), "w"), indent=1)
    # trunk norm weights start at ones; perturb them so the test sees them
    for k in heads:
        if k == "head.norm.weight":
            heads[k] = (1 + 0.1 * torch.randn_like(heads[k]))
    save_file({k: v.float().contiguous() for k, v in heads.items()},
              os.path.join(out, "heads.safetensors"))
    cfg.save_pretrained(out)
    from safetensors import safe_open
    with safe_open(body, "np") as f:
        body_names = list(f.keys())
    wm = {n: "body.safetensors" for n in body_names
          if not n.startswith(("head.", "decoder."))}
    wm.update({n: "heads.safetensors" for n in heads})
    json.dump({"metadata": {}, "weight_map": wm},
              open(os.path.join(out, "model.safetensors.index.json"), "w"))
    return heads


def torch_logits(base, ckpt, kind, heads, ids):
    import torch
    from transformers import AutoModel, AutoConfig
    from transformers.models.modernbert.modeling_modernbert import ModernBertPredictionHead
    body = AutoModel.from_pretrained(base, attn_implementation="eager", dtype=torch.float32).eval()
    cfg = AutoConfig.from_pretrained(base)
    trunk = ModernBertPredictionHead(cfg).eval()
    trunk.load_state_dict({k[5:]: v for k, v in heads.items() if k.startswith("head.")})
    names = ["classifier"] if kind == "stock" else ["span", "relation"]
    pre = "classifier." if kind == "stock" else "token_heads.%s."
    outs = []
    with torch.no_grad():
        h = trunk(body(input_ids=torch.tensor([ids])).last_hidden_state)[0]
        for n in names:
            p = pre if kind == "stock" else pre % n
            outs.append(h @ heads[p + "weight"].T + heads[p + "bias"])
    return [o.numpy().astype(np.float64) for o in outs]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("work")
    ap.add_argument("--type", default="f32")
    ap.add_argument("--pinfer", default=os.path.join(ROOT, "pinfer"))
    ap.add_argument("--tol", type=float, default=None,
                    help="largest |difference| / largest |logit| allowed (f32: 1e-4)")
    args = ap.parse_args()
    tol = args.tol if args.tol is not None else (1e-4 if args.type == "f32" else 1.0)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    py = sys.executable
    bad = 0
    for kind, seed in (("stock", 1), ("pair", 2)):
        ck = os.path.join(args.work, kind)
        heads = make(args.checkpoint, ck, kind, seed)
        pnf = os.path.join(args.work, "%s-%s.pnf" % (kind, args.type))
        r = subprocess.run([py, os.path.join(ROOT, "tools", "pinfer-tools"), "convert", ck, pnf,
                            "--type", args.type, "--kv-f32"], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("convert %s: %s" % (kind, r.stderr[-600:]))
        print("== %s (%s): %s" % (kind, args.type,
                                  "; ".join(l.strip() for l in r.stderr.splitlines()
                                            if "token head" in l)))
        worst, agree, total = 0.0, 0, 0
        for text in TEXTS:
            ids = tok(text)["input_ids"]
            r = subprocess.run([args.pinfer, "logits", pnf, text], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit("pinfer logits: %s" % r.stderr[-300:])
            got = json.loads(r.stdout)
            if got["ids"] != ids:
                print("  ids differ on %r" % text[:40]); bad += 1; continue
            want = torch_logits(args.checkpoint, ck, kind, heads, ids)
            for g, w, name in zip(got["heads"], want, [h["name"] for h in got["heads"]]):
                g = np.asarray(g["logits"], np.float64)
                worst = max(worst, float(np.abs(g - w).max() / np.abs(w).max()))
                agree += int((g.argmax(1) == w.argmax(1)).sum()); total += len(w)
        labels = {h["name"]: len(h["labels"]) for h in got["heads"]}
        ok = worst <= tol and (args.type != "f32" or agree == total)
        bad += not ok
        print("  heads %s; worst |d| / max|logit| %.2e (limit %.0e); argmax %d/%d positions: %s"
              % (labels, worst, tol, agree, total, "ok" if ok else "FAIL"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
