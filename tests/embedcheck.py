#!/usr/bin/env python3
"""Diff pinfer's embeddings against the checkpoint run in float32 by transformers.

    python3 tests/embedcheck.py models/qwen3-embedding-0.6b.pnf \\
            ~/pinfer-models/dl/Qwen3-Embedding-0.6B

The reference is the model card's own recipe - AutoModel, left padding, the
last token's hidden state, unit norm - run on the CPU in fp32, which is the
number the model's authors would call right. pinfer is asked through
`pinfer embed <model> <text>...`, one JSON vector per line; the texts go on
the command line so that a newline inside one (the query instruction has one)
arrives as a newline.

Two numbers per run. The cosine between each pair of vectors is what a
quantised file costs directly: q8_0 on Qwen3-Embedding-0.6B should sit above
0.999. The second is what a retrieval user would notice: the pairwise cosine
matrix over the texts, compared entry by entry, and whether every text's
nearest neighbour is the same under both. A vector that is 0.99 cosine to its
reference but ranks a different neighbour first is a bug; one at 0.995 that
ranks the same is quantisation.

`--dims D` checks the Matryoshka truncation the same way, against the
reference truncated and re-normalised.
"""
import argparse, json, os, subprocess, sys

TEXTS = [
    "The ferry to the island runs every two hours from the north pier.",
    "Boats leave for the island from the northern jetty roughly every 120 minutes.",
    "Sourdough needs a long, cool proof; twelve hours in the fridge opens the crumb.",
    "A Raspberry Pi 5 with 4 GB of RAM runs a 1B-parameter model at about 20 tokens a second.",
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:How often does the boat go?",
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:What does a Pi 5 manage?",
    "Photosynthesis converts light, water and carbon dioxide into glucose and oxygen.",
    "汉字测试，这是一句中文。",
    "",
]


def mean_pooled(hf_dir):
    """Whether the checkpoint's sentence-transformers Pooling module takes the
    mean (EmbeddingGemma 2), in either the old or the 6.x config spelling."""
    p = os.path.join(hf_dir, "1_Pooling", "config.json")
    if not os.path.exists(p):
        return False
    pc = json.load(open(p))
    return pc.get("pooling_mode") == "mean" or bool(pc.get("pooling_mode_mean_tokens"))


def reference_st(hf_dir, texts, dims):
    """A mean-pooled encoder is checked against sentence-transformers itself,
    which is the model card's recipe, with the vision and audio towers left
    unloaded: pinfer converts the text tower only."""
    import torch
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(hf_dir, device="cpu", model_kwargs={"dtype": torch.float32},
                                config_kwargs={"vision_config": None, "audio_config": None})
    emb = model.encode(texts, batch_size=1, convert_to_numpy=True,
                       truncate_dim=dims or None, normalize_embeddings=True)
    ids = [model.tokenizer(t)["input_ids"] for t in texts]
    return emb.astype("float64"), sum(len(i) for i in ids), ids[0]


def reference(hf_dir, texts, dims):
    if mean_pooled(hf_dir):
        return reference_st(hf_dir, texts, dims)
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_dir, padding_side="left")
    model = AutoModel.from_pretrained(hf_dir, dtype=torch.float32)
    model.eval()
    batch = tok(texts, padding=True, truncation=True, max_length=8192, return_tensors="pt")
    with torch.no_grad():
        out = model(**batch).last_hidden_state
    mask = batch["attention_mask"]
    # left padding puts every sequence's last token in the last column
    left = mask[:, -1].sum() == mask.shape[0]
    if left:
        emb = out[:, -1]
    else:
        idx = mask.sum(dim=1) - 1
        emb = out[torch.arange(out.shape[0]), idx]
    if dims:
        emb = emb[:, :dims]
    emb = F.normalize(emb, p=2, dim=1)
    ntok = int(mask.sum())
    return emb.double().numpy(), ntok, batch["input_ids"][0][mask[0].bool()].tolist()


def pinfer_embed(binary, model, texts, dims):
    cmd = [binary, "embed", model]
    if dims:
        cmd += ["--dims", str(dims)]
    r = subprocess.run(cmd + list(texts), capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("pinfer embed failed:\n" + r.stderr)
    vecs = [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
    if len(vecs) != len(texts):
        sys.exit("pinfer embed returned %d vectors for %d texts" % (len(vecs), len(texts)))
    return vecs, r.stderr.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("hf_dir")
    ap.add_argument("--file", help="texts, one per line (\\n inside a line is a newline)")
    ap.add_argument("--dims", type=int, default=0)
    ap.add_argument("--binary", default=os.path.join(os.path.dirname(__file__), "..", "pinfer"))
    ap.add_argument("--min-cos", type=float, default=0.995, help="fail below this per-vector cosine")
    ap.add_argument("--tie", type=float, default=0.02,
                    help="a reference nearest-neighbour margin under this is a tie, not a ranking")
    a = ap.parse_args()
    import numpy as np

    texts = TEXTS
    if a.file:
        texts = [l.rstrip("\n").replace("\\n", "\n") for l in open(a.file, encoding="utf-8")]
    texts = [t for t in texts if t != ""]   # the server refuses "", as OpenAI does

    ref, ntok_ref, ids0 = reference(a.hf_dir, texts, a.dims)
    ours, stats = pinfer_embed(a.binary, a.model, texts, a.dims)
    ours = np.array(ours, dtype=np.float64)
    print("reference: %d texts, %d tokens; first text's ids end %s" % (len(texts), ntok_ref, ids0[-3:]))
    print("pinfer:    %s" % stats)
    if ours.shape != ref.shape:
        sys.exit("shape %s vs reference %s" % (ours.shape, ref.shape))

    norms = np.linalg.norm(ours, axis=1)
    cos = (ours * ref).sum(axis=1) / (norms * np.linalg.norm(ref, axis=1))
    print("\nper-vector cosine to the reference (norm of ours):")
    for t, c, nm in zip(texts, cos, norms):
        print("  %.5f  |%.4f|  %s" % (c, nm, t[:60].replace("\n", "\\n")))

    sim_ref = ref @ ref.T
    sim_our = (ours / norms[:, None]) @ (ours / norms[:, None]).T
    np.fill_diagonal(sim_ref, -1); np.fill_diagonal(sim_our, -1)
    nn_ref, nn_our = sim_ref.argmax(axis=1), sim_our.argmax(axis=1)
    # A neighbour the reference itself barely prefers - the margin over its
    # runner-up inside what quantisation moves a score by - is a tie, not a
    # ranking; only a clear preference that comes out differently counts.
    top2 = -np.sort(-sim_ref, axis=1)[:, :2]
    margin = top2[:, 0] - top2[:, 1]
    clear = margin >= a.tie
    wrong = [i for i in range(len(texts)) if clear[i] and nn_ref[i] != nn_our[i]]
    print("\npairwise cosine matrix: max |diff| %.4f, mean |diff| %.4f"
          % (np.abs(sim_ref - sim_our).max(), np.abs(sim_ref - sim_our).mean()))
    print("nearest neighbour agrees for %d of %d texts; %d of the reference's are "
          "clear (margin >= %.2f) and %d of those differ"
          % (int((nn_ref == nn_our).sum()), len(texts), int(clear.sum()), a.tie, len(wrong)))
    for i in wrong:
        print("  differs: %r -> ref %r, ours %r (margin %.3f)"
              % (texts[i][:40], texts[nn_ref[i]][:40], texts[nn_our[i]][:40], margin[i]))

    ok = cos.min() >= a.min_cos and not wrong
    print("\n%s: min cosine %.5f (floor %.3f), %s"
          % ("OK" if ok else "FAIL", cos.min(), a.min_cos,
             "every clear neighbour agrees" if not wrong else "%d clear neighbours differ" % len(wrong)))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
