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

By default the sentences go in bare, no instruction on either side, which is
the symmetric setting and not what the model's MTEB row was measured with;
the absolute Spearman is therefore not comparable to the leaderboard, and the
paired columns are the point. `--prompt` puts the same prefix on every
sentence, on both sides of the comparison, for a model trained to expect one
(EmbeddingGemma 2's STS prompt is "task: sentence similarity | query: ").

`--retrieval QUERY_PROMPT DOC_PROMPT` scores the same split as a search
instead, each side with its own prompt (see retrieval() below):

    python3 tests/stsbcheck.py test.jsonl.gz models/embeddinggemma-2.pnf \\
            --hf-dir ~/pinfer-models/dl/embeddinggemma-2 --tie 0.005 \\
            --retrieval "task: search result | query: " "title: none | text: "

The reference is the model card's recipe: a last-token model (Qwen3-Embedding)
through AutoModel with left padding, a mean-pooled encoder (EmbeddingGemma 2)
through sentence-transformers itself with the vision and audio towers left
unloaded. It is cached beside the data as <data>.<checkpoint>[.<prompt
hash>].fp32.npy so the torch run happens once per model and prompt.
"""
import argparse, gzip, json, os, subprocess, sys
import numpy as np


def load_pairs(path):
    op = gzip.open if path.endswith(".gz") else open
    rows = [json.loads(l) for l in op(path, "rt", encoding="utf-8") if l.strip()]
    return [(r["sentence1"], r["sentence2"], float(r["score"])) for r in rows]


def reference(hf_dir, sents, batch=64):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from embedcheck import mean_pooled
    if mean_pooled(hf_dir):
        return reference_st(hf_dir, sents, batch)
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


def reference_st(hf_dir, sents, batch):
    import torch
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(hf_dir, device="cpu", model_kwargs={"dtype": torch.float32},
                                config_kwargs={"vision_config": None, "audio_config": None})
    emb = model.encode(sents, batch_size=batch, convert_to_numpy=True,
                       normalize_embeddings=True, show_progress_bar=True)
    return emb.astype(np.float64)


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


def cached_reference(a, data, sents, tag):
    import hashlib
    cache = (data + "." + os.path.basename(os.path.normpath(a.hf_dir))
             + (".%d" % a.limit if a.limit else "")
             + (".p" + hashlib.sha1(tag.encode()).hexdigest()[:8] if tag else "")
             + ".fp32.npy")
    if os.path.exists(cache):
        return np.load(cache)
    ref = reference(a.hf_dir, sents)
    np.save(cache, ref)
    return ref


def retrieval(a, data, pairs, models):
    """The asymmetric setting, which is the one a RAG user runs: every
    sentence1 of a pair the annotators scored 4 or more is a query (with the
    query prompt), its sentence2 is the one relevant document, and the corpus
    is every distinct sentence2 of the split (with the document prompt). Per
    file: recall@1 and MRR against that answer, then the paired columns - the
    share of queries whose top document is the fp32 checkpoint's, the lowest
    cosine of any vector to its fp32 twin, and of the (query, doc, doc)
    orderings the reference separates by more than --tie, how many flip. The
    STS-B pair cosines alone leave every 6-bit-or-better build of
    EmbeddingGemma 2 at 0.00% flipped; this is the finer instrument."""
    qp, dp = a.retrieval
    docs = sorted({p[1] for p in pairs})
    di = {s: i for i, s in enumerate(docs)}
    qs, gold = [], []
    for s1, s2, score in pairs:
        if score >= 4.0 and s1 not in qs:
            qs.append(s1); gold.append(di[s2])
    gold = np.array(gold)
    texts = [qp + q for q in qs] + [dp + d for d in docs]
    ref = cached_reference(a, data, texts, "retrieval\0" + qp + "\0" + dp)

    def score(v):
        S = v[:len(qs)] @ v[len(qs):].T
        rank = (S > S[np.arange(len(qs)), gold][:, None]).sum(axis=1)
        return S, float((rank == 0).mean()), float((1.0 / (rank + 1)).mean())

    Sr, r1, mrr = score(ref)
    print("%d queries, %d documents; fp32 checkpoint: R@1 %.4f, MRR %.4f\n" % (len(qs), len(docs), r1, mrr))
    print("  %-30s %7s %7s %9s %9s %8s   %s" % ("file", "R@1", "MRR", "top1=fp32", "min cos", "flipped", "pinfer"))
    rng = np.random.default_rng(0)
    q = rng.integers(0, len(qs), 200000)
    da = rng.integers(0, len(docs), 200000); db = rng.integers(0, len(docs), 200000)
    clear = (Sr[q, da] - Sr[q, db]) > a.tie
    q, da, db = q[clear], da[clear], db[clear]
    for m in models:
        v, stats = pinfer_embed(a.binary, m, texts)
        S, f1, fm = score(v)
        print("  %-30s %7.4f %7.4f %8.2f%% %9.5f %7.3f%%   %s"
              % (os.path.basename(m), f1, fm, 100 * (S.argmax(1) == Sr.argmax(1)).mean(),
                 (v * ref).sum(axis=1).min(), 100 * (S[q, da] < S[q, db]).mean(),
                 stats.replace("pinfer: ", "")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("models", nargs="+", help=".pnf files, the STS-B jsonl(.gz) among them")
    ap.add_argument("--hf-dir", required=True, help="the checkpoint, for the fp32 reference")
    ap.add_argument("--binary", default=os.path.join(os.path.dirname(__file__), "..", "pinfer"))
    ap.add_argument("--tie", type=float, default=0.02, help="a reference gap under this is a tie")
    ap.add_argument("--limit", type=int, default=0, help="first N pairs only")
    ap.add_argument("--prompt", default="", help="a prefix for every sentence, both sides")
    ap.add_argument("--retrieval", nargs=2, metavar=("QUERY_PROMPT", "DOC_PROMPT"),
                    help="score retrieval instead (see retrieval()); '' for a side with none")
    a = ap.parse_args()
    data = [m for m in a.models if m.endswith(".jsonl") or m.endswith(".jsonl.gz")]
    models = [m for m in a.models if m not in data]
    if len(data) != 1:
        sys.exit("give exactly one .jsonl(.gz) of pairs")
    pairs = load_pairs(data[0])
    if a.limit:
        pairs = pairs[:a.limit]
    if a.retrieval:
        return retrieval(a, data[0], pairs, models)
    sents = sorted({s for p in pairs for s in p[:2]})
    idx = {s: i for i, s in enumerate(sents)}
    sents = [a.prompt + s for s in sents]
    i1 = np.array([idx[p[0]] for p in pairs]); i2 = np.array([idx[p[1]] for p in pairs])
    gold = np.array([p[2] for p in pairs])

    ref = cached_reference(a, data[0], sents, a.prompt)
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
