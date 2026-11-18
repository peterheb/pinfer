#!/usr/bin/env python3
"""mmBERT (ModernBERT) against transformers: the f32 parity gate, and the
paired agreement of any build.

    tests/mmbertcheck.py parity models/mmbert-small-f32.pnf ~/pinfer-models/dl/mmBERT-small
    tests/mmbertcheck.py agree  models/mmbert-small.pnf     ~/pinfer-models/dl/mmBERT-small

`parity` is the eval kit's gate (harness/grade.py, from the fp32 bake-off
that preceded the port) on its 17 public cases, tests/mmbert/cases.json:
per case, against transformers' last_hidden_state in fp64,

    rms_ratio = rms(pinfer - ref64) / floor_rms    <= 8, and the median <= 2
    max_ratio = max|pinfer - ref64| / floor_max    <= 20
    cosine(pinfer, ref64) at every position        >= 0.9999

where a floor is how far the worst of three stock torch fp32 runs (eager,
eager on one thread, sdpa) landed from fp64. It is an fp32 gate: an f32
file with an fp32 K/V cache passes it and nothing quantised is expected to.
The cases keep only their ids and floors; the fp64 reference is computed
here, from the checkpoint. Regenerated with torch 2.11 it is within 4e-12 of
the kit's own on 15 cases, 3.4e-6 on code_257 and 5.5e-4 on en_1024 (0.09
of that case's floor_max).

`agree` is the transformers comparison in the style of tests/embedcheck.py:
a few texts tokenised by both (ids must match), each run by pinfer and by
transformers in fp32, and the per-position cosine of the two reported. It
holds any build to a floor the f32 file clears with room, and is how a
quantised file is looked at by eye; the quant pick itself is the paired nll
of tests/mmbertquant.py.

Needs torch and transformers (the converter's venv), so it lives beside the
other checkpoint checks rather than in the fast tier.
"""
import argparse, json, os, statistics, subprocess, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "mmbert", "cases.json")

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Der schnelle braune Fuchs springt über den faulen Hund.",
    "Быстрая коричневая лиса прыгает через ленивую собаку.",
    "敏捷的棕色狐狸跳过了懒狗。",
    "素早い茶色の狐がのろまな犬を飛び越える。",
    "빠른 갈색 여우가 게으른 개를 뛰어넘는다.",
    "الثعلب البني السريع يقفز فوق الكلب الكسول.",
    "<unused0> Hello, how are you? <unused1> Fine, thanks.",
    " ".join(["mmBERT reads a long passage of text to check the windowed layers."] * 40),
]


def pinfer_states(exe, model, ids, tmp):
    out = os.path.join(tmp, "states.npy")
    if os.path.exists(out):
        os.remove(out)
    r = subprocess.run([exe, "embed", model, "--ids", ",".join(map(str, ids)), "--dump", out,
                        "-c", str(max(len(ids), 16))], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("pinfer embed --dump failed: %s" % r.stderr.strip()[-400:])
    y = np.load(out).astype(np.float64)
    os.remove(out)
    return y


def hf_model(ckpt, dtype):
    import torch
    from transformers import AutoModel
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return AutoModel.from_pretrained(ckpt, attn_implementation="eager", dtype=dtype).eval()


def hf_states(model, ids):
    import torch
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids])).last_hidden_state[0].double().numpy()


def cosines(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)


def parity(args):
    import torch
    cases = json.load(open(CASES))["cases"]
    m64 = hf_model(args.checkpoint, torch.float64)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, c in sorted(cases.items()):
            ids = c["ids"]
            ref = hf_states(m64, ids)
            y = pinfer_states(args.pinfer, args.model, ids, tmp)
            if y.shape != ref.shape or not np.isfinite(y).all():
                print("%-12s len=%5d  FAIL  shape %s or non-finite" % (name, len(ids), y.shape))
                rows.append(None)
                continue
            fmax = max(c["floor_max"], 1e-6 * np.abs(ref).max())
            frms = max(c["floor_rms"], 1e-7 * np.abs(ref).max())
            d = np.abs(y - ref)
            r = dict(rms=np.sqrt((d * d).mean()) / frms, max=d.max() / fmax,
                     cos=cosines(y, ref).min())
            r["ok"] = r["rms"] <= 8 and r["max"] <= 20 and r["cos"] >= 0.9999
            rows.append(r)
            print("%-12s len=%5d  %s  rms_ratio=%6.2f  max_ratio=%6.2f  min_cos=%.9f"
                  % (name, len(ids), "ok  " if r["ok"] else "FAIL", r["rms"], r["max"], r["cos"]),
                  flush=True)
    good = [r for r in rows if r]
    med = statistics.median(r["rms"] for r in good) if good else float("inf")
    passed = len(good) == len(rows) and all(r["ok"] for r in good) and med <= 2
    print("\n%d/%d cases ok; median rms_ratio %.2f; worst rms_ratio %.2f, max_ratio %.2f, "
          "min cos %.9f; GATE %s (fp32)"
          % (sum(r["ok"] for r in good), len(rows), med, max(r["rms"] for r in good),
             max(r["max"] for r in good), min(r["cos"] for r in good),
             "PASS" if passed else "FAIL"))
    return 0 if passed else 1


def agree(args):
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    m32 = hf_model(args.checkpoint, torch.float32)
    worst, bad = 1.0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for text in TEXTS:
            ids = tok(text)["input_ids"]
            mine = pinfer_ids(args.pinfer, args.model, text, tmp)
            if mine != ids:
                print("ids differ on %r:\n  pinfer %s\n  hf     %s" % (text[:40], mine[:20], ids[:20]))
                bad += 1
                continue
            cos = cosines(pinfer_states(args.pinfer, args.model, ids, tmp), hf_states(m32, ids))
            worst = min(worst, cos.min())
            print("%4d tokens  min cos %.6f  mean %.6f  %r" % (len(ids), cos.min(), cos.mean(), text[:40]))
    print("\nworst per-position cosine %.6f (floor %.4f)%s"
          % (worst, args.floor, "" if not bad else ", %d texts tokenised differently" % bad))
    return 0 if worst >= args.floor and not bad else 1


def pinfer_ids(exe, model, text, tmp):
    """The ids `pinfer embed --dump` feeds itself for a text: the tokenizer's,
    wrapped in embed.bos / embed.eos (tokenize --raw prints the unwrapped)."""
    path = os.path.join(tmp, "text.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    r = subprocess.run([exe, "tokenize", model, "--raw", "--file", path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("pinfer tokenize failed: %s" % r.stderr.strip()[-300:])
    return [2] + [int(x) for x in r.stdout.split()] + [1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["parity", "agree"])
    ap.add_argument("model")
    ap.add_argument("checkpoint")
    ap.add_argument("--pinfer", default=os.path.join(HERE, "..", "pinfer"))
    ap.add_argument("--floor", type=float, default=0.999,
                    help="agree: the per-position cosine every build must reach")
    args = ap.parse_args()
    sys.exit(parity(args) if args.what == "parity" else agree(args))


if __name__ == "__main__":
    main()
