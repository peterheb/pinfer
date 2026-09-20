#!/usr/bin/env python3
"""What a quantisation costs an embedding model, on STS-B, paired against fp32.

    python3 tests/stsbcheck.py models/qwen3-embedding-0.6b.pnf test.jsonl.gz \\
            --hf-dir ~/pinfer-models/dl/Qwen3-Embedding-0.6B [more .pnf files...]

STS-B's test split is 1379 sentence pairs with a human similarity score; the
usual figure is Spearman's rank correlation between the model's cosine and
that score. On its own that number has an error bar of a few points, wider
than the gap between two quantisations of one model, so - as `ppl --dump-nll`
and nllcmp do for a language model - the comparison is paired: every file
scores the same pairs, the fp32 checkpoint's cosine for each pair is the
reference, and what is reported per file is Spearman, the mean absolute
change in a pair's cosine, and how many of the pairs the reference orders
clearly (a gap above --tie) come out the other way round. The last is the
one a retrieval user feels: a document that overtakes one the model put
clearly ahead of it.

The sentences go in bare, no instruction on either side, which is the
symmetric setting and not what the model's MTEB row was measured with; the
absolute Spearman is therefore not comparable to the leaderboard, and the
paired columns are the point. The fp32 reference is cached beside the data
as <data>.fp32.npy so the torch run happens once.
"""
import argparse, gzip, json, os, subprocess, sys
import numpy as np


def load_pairs(path):
    op = gzip.open if path.endswith(".gz") else open
    rows = [json.loads(l) for l in op(path, "rt", encoding="utf-8") if l.strip()]
    return [(r["sentence1"], r["sentence2"], float(r["score"])) for r in rows]


def reference(hf_dir, sents, batch=64):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_dir, padding_side="left")
    model = AutoModel.from_pretrained(hf_dir, dtype=torch.float32)
    model.eval()
    out = []
    for i in range(0, len(sents), batch):
        b = tok(sents[i:i + batch], padding=True, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            h = model(**b).last_hidden_state[:, -1]
        out.append(F.normalize(h, p=2, dim=1).double().numpy())
        sys.stderr.write("\r  fp32 %d/%d" % (min(i + batch, len(sents)), len(sents)))
    sys.stderr.write("\n")
    return np.concatenate(out)


def pinfer_embed(binary, model, sents):
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        for s in sents:
            f.write(s.replace("\n", " ") + "\n")
        path = f.name
    try:
        r = subprocess.run([binary, "embed", model, "--file", path], capture_output=True, text=True)
    finally:
        os.unlink(path)
    if r.returncode != 0:
        sys.exit("pinfer embed failed on %s:\n%s" % (model, r.stderr))
    v = np.array([json.loads(l) for l in r.stdout.splitlines() if l.strip()], dtype=np.float64)
    if v.shape[0] != len(sents):
        sys.exit("%s: %d vectors for %d sentences" % (model, v.shape[0], len(sents)))
    return v / np.linalg.norm(v, axis=1, keepdims=True), r.stderr.strip().splitlines()[-1]


def spearman(a, b):
    def rank(x):
        order = np.argsort(x)
        r = np.empty(len(x)); r[order] = np.arange(len(x))
        # ties get the mean rank, which is what the usual figure uses
        xs = x[order]
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and xs[j + 1] == xs[i]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return r
    ra, rb = rank(np.asarray(a)), rank(np.asarray(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("models", nargs="+", help=".pnf files, the STS-B jsonl(.gz) among them")
    ap.add_argument("--hf-dir", required=True, help="the checkpoint, for the fp32 reference")
    ap.add_argument("--binary", default=os.path.join(os.path.dirname(__file__), "..", "pinfer"))
    ap.add_argument("--tie", type=float, default=0.02, help="a reference gap under this is a tie")
    ap.add_argument("--limit", type=int, default=0, help="first N pairs only")
    a = ap.parse_args()
    data = [m for m in a.models if m.endswith(".jsonl") or m.endswith(".jsonl.gz")]
    models = [m for m in a.models if m not in data]
    if len(data) != 1:
        sys.exit("give exactly one .jsonl(.gz) of pairs")
    pairs = load_pairs(data[0])
    if a.limit:
        pairs = pairs[:a.limit]
    sents = sorted({s for p in pairs for s in p[:2]})
    idx = {s: i for i, s in enumerate(sents)}
    i1 = np.array([idx[p[0]] for p in pairs]); i2 = np.array([idx[p[1]] for p in pairs])
    gold = np.array([p[2] for p in pairs])

    cache = data[0] + (".%d" % a.limit if a.limit else "") + ".fp32.npy"
    if os.path.exists(cache):
        ref = np.load(cache)
    else:
        ref = reference(a.hf_dir, sents)
        np.save(cache, ref)
    cos_ref = (ref[i1] * ref[i2]).sum(axis=1)
    print("%d pairs, %d sentences; fp32 checkpoint: Spearman %.4f\n" % (len(pairs), len(sents), spearman(cos_ref, gold)))
    print("  %-44s %8s %9s %10s %8s   %s" % ("file", "Spearman", "vs fp32", "mean|dcos|", "flipped", "pinfer"))
    # the pairs of pairs the reference orders clearly: a sample, since all
    # C(1379,2) is 950k and a fixed random 100k of them is plenty
    rng = np.random.default_rng(0)
    pa = rng.integers(0, len(pairs), 100000); pb = rng.integers(0, len(pairs), 100000)
    clear = (cos_ref[pa] - cos_ref[pb]) > a.tie
    pa, pb = pa[clear], pb[clear]
    for m in models:
        v, stats = pinfer_embed(a.binary, m, sents)
        cos = (v[i1] * v[i2]).sum(axis=1)
        flipped = float((cos[pa] < cos[pb]).mean())
        print("  %-44s %8.4f %+9.4f %10.4f %7.2f%%   %s"
              % (os.path.basename(m), spearman(cos, gold), spearman(cos, gold) - spearman(cos_ref, gold),
                 np.abs(cos - cos_ref).mean(), 100 * flipped, stats.replace("pinfer: ", "")))


if __name__ == "__main__":
    main()
