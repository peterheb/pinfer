#!/usr/bin/env python3
"""What trimming mmBERT's 256,000-row embedding costs, measured before any
code exists for it (docs/mmbert-vocab-trim.md is the design).

    tests/mmberttrim.py rank   --checkpoint CKPT --corpus DIR... --out rank.npy
    tests/mmberttrim.py measure --checkpoint CKPT --data BELEBELE --rank rank.npy \\
        --model f32.pnf --keep 131072,98304,49152 --out DIR

rank: token frequency over calibration text that is not the eval
(wmt24pp's targets and sources, opus-100's test and validation sides), the
tokenizer unchanged. The added tokens and the byte-fallback tokens always
stay; the rest go in order of count, ties by id.

measure: a trimmed table keeps the kept rows unchanged, so a trimmed file is
the untrimmed file fed remapped ids, and that is what is run. A dropped id
is replaced along its BPE merge path: the earliest merge that makes it, its
two halves each kept or expanded the same way, down to UTF-8 bytes. The
eval is tests/mmbertquant.py's: its Belebele sequences, BERT's 15%
corruption from the same seeds, the checkpoint's MLM head in fp64. Masks
fall only on tokens the smallest set keeps, and random replacements come
from it, so every size scores the same targets against one untrimmed run,
paired. The clean pass compares each original token's state with the state
at its first piece, split into word-initial content and the rest as there.
Needs transformers (the tokenizer), numpy and the engine.
"""
import argparse, json, math, os, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mmbertquant as mq                                    # noqa: E402


def corpus_texts(dirs):
    for d in dirs:
        for root, _, files in sorted(os.walk(d)):
            for f in sorted(files):
                p = os.path.join(root, f)
                if f.endswith(".jsonl"):
                    for line in open(p, encoding="utf-8"):
                        r = json.loads(line)
                        if r.get("is_bad_source") or r.get("domain") == "canary":
                            continue
                        yield r["source"]
                        yield r["target"]
                elif f.endswith(".parquet") and ("test-" in f or "validation-" in f):
                    import pyarrow.parquet as pq
                    for row in pq.read_table(p).column("translation").to_pylist():
                        yield from row.values()


def always_kept(tj):
    keep = {a["id"] for a in tj["added_tokens"]}
    keep |= {i for t, i in tj["model"]["vocab"].items() if t.startswith("<0x") and len(t) == 6}
    return keep


def rank(args):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(args.checkpoint, "tokenizer.json"))
    tj = json.load(open(os.path.join(args.checkpoint, "tokenizer.json"), encoding="utf-8"))
    V = tok.get_vocab_size()
    count = np.zeros(V, np.int64)
    batch, n_text = [], 0
    for t in corpus_texts(args.corpus):
        batch.append(t)
        if len(batch) == 4096:
            for e in tok.encode_batch(batch, add_special_tokens=False):
                np.add.at(count, e.ids, 1)
            n_text += len(batch); batch = []
    for e in tok.encode_batch(batch, add_special_tokens=False):
        np.add.at(count, e.ids, 1)
    n_text += len(batch)
    first = sorted(always_kept(tj))
    rest = [i for i in np.lexsort((np.arange(V), -count)) if i not in set(first)]
    order = np.array(first + rest, np.int64)
    np.save(args.out, order)
    np.save(args.out.replace(".npy", "") + "-count.npy", count)
    seen = int((count > 0).sum())
    print("%d texts, %d tokens, %d distinct ids seen; %d always kept -> %s"
          % (n_text, int(count.sum()), seen, len(first), args.out))


class Remap:
    def __init__(self, tj, keep):
        self.vocab = tj["model"]["vocab"]
        self.inv = {i: t for t, i in self.vocab.items()}
        self.keep = keep
        self.made = {}
        for m in tj["model"]["merges"]:
            a, b = m.split(" ", 1) if isinstance(m, str) else m
            t = a + b
            if t in self.vocab and self.vocab[t] not in self.made and a in self.vocab and b in self.vocab:
                self.made[self.vocab[t]] = (self.vocab[a], self.vocab[b])
        self.memo = {}

    def pieces(self, i):
        if i in self.keep:
            return [i]
        if i in self.memo:
            return self.memo[i]
        if i in self.made:
            a, b = self.made[i]
            out = self.pieces(a) + self.pieces(b)
        else:
            s = self.inv[i].replace("▁", " ").encode("utf-8")
            out = [self.vocab["<0x%02X>" % c] for c in s]
        self.memo[i] = out
        return out

    def seq(self, ids):
        new, first = [], []
        for i in ids:
            first.append(len(new))
            new += self.pieces(int(i))
        return new, np.array(first)


def measure(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    tj = json.load(open(os.path.join(args.checkpoint, "tokenizer.json"), encoding="utf-8"))
    order = np.load(args.rank)
    sizes = [int(k) for k in args.keep.split(",")]
    seqs = mq.sequences(args.data, mq.LANGS, tok)
    added = set(tok.get_added_vocab().values())
    smallest = set(order[:min(sizes)].tolist())
    ordinary = np.array(sorted(i for i in smallest if i not in added))
    cor = []
    for k, (_, ids) in enumerate(seqs):
        # mq.masked's corruption, on the positions every size keeps
        rng = np.random.RandomState(mq.SEED + k)
        a = np.asarray(ids)
        inner = np.array([p for p in range(1, len(a) - 1) if a[p] in smallest])
        pick = np.sort(rng.choice(inner, max(1, int(round(mq.RATE * len(inner)))), replace=False))
        shown = a.copy()
        r = rng.rand(len(pick))
        shown[pick[r < 0.8]] = mq.MASK_ID
        rnd = pick[(r >= 0.8) & (r < 0.9)]
        shown[rnd] = ordinary[rng.randint(0, len(ordinary), len(rnd))]
        cor.append((shown, pick))
    initial = np.concatenate([mq.word_initial(tok, ids) for k, (_, ids) in enumerate(seqs) if k % 4 == 0])
    total = sum(len(i) for _, i in seqs)
    print("%d sequences, %d tokens, %d scored (masks on the %d-row set's tokens)"
          % (len(seqs), total, sum(len(p) for _, p in cor), min(sizes)))
    head = mq.Head(args.checkpoint)
    os.makedirs(args.out, exist_ok=True)
    env = {}
    with tempfile.TemporaryDirectory() as tmp:
        def run(remap):
            nll, clean, grown = [], [], 0
            for k, ((lang, ids), (shown, pick)) in enumerate(zip(seqs, cor)):
                if remap:
                    s2, first = remap.seq(shown)
                    grown += len(s2) - len(shown)
                else:
                    s2, first = list(shown), np.arange(len(shown))
                if len(s2) > 8192:
                    raise SystemExit("sequence %d grew past 8192" % k)
                h = mq.states(args.pinfer, args.model, [int(x) for x in s2], env, tmp)
                nll.append(head.nll(h[first[pick]], np.asarray(ids)[pick]))
                if k % 4 == 0:
                    c2, f2 = remap.seq(ids) if remap else (list(ids), np.arange(len(ids)))
                    clean.append(mq.states(args.pinfer, args.model, [int(x) for x in c2], env, tmp)[f2])
            return np.concatenate(nll), clean, grown
        ref_nll, ref_h, _ = run(None)
        rows = []
        for K in sizes:
            keep = set(order[:K].tolist())
            rm = Remap(tj, keep)
            dropped = sum(int(i not in keep) for _, ids in seqs for i in ids)
            nll, clean, grown = run(rm)
            np.savetxt(os.path.join(args.out, "keep%d.nll" % K), nll, fmt="%.6f")
            d = nll - ref_nll
            se = d.std(ddof=1) / math.sqrt(len(d))
            cos = np.concatenate([(a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
                                  for a, b in zip(clean, ref_h)])
            ci, cr = cos[initial], cos[~initial]
            mb = K * 416 / 1e6
            row = dict(keep=K, table_mb=mb, dropped_pct=100.0 * dropped / total,
                       grown_pct=100.0 * grown / total, d=float(d.mean()), se=float(se),
                       t=float(d.mean() / se), wi_min=float(ci.min()), wi_under=float((ci < 0.99).mean()),
                       rest_min=float(cr.min()), rest_under=float((cr < 0.99).mean()))
            rows.append(row)
            print("keep %6d  q8_0 table %5.1f MB  eval tokens dropped %.2f%%, sequences +%.2f%%  "
                  "d %+.4f +- %.4f t %+6.2f | word-initial min %.4f %.2f%%<0.99; rest min %.4f %.2f%%<0.99"
                  % (K, mb, row["dropped_pct"], row["grown_pct"], row["d"], se, row["t"],
                     row["wi_min"], 100 * row["wi_under"], row["rest_min"], 100 * row["rest_under"]),
                  flush=True)
    json.dump(rows, open(os.path.join(args.out, "trim.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rank")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--corpus", nargs="+", required=True)
    r.add_argument("--out", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--checkpoint", required=True)
    m.add_argument("--data", required=True)
    m.add_argument("--rank", required=True)
    m.add_argument("--model", required=True)
    m.add_argument("--keep", default="131072,98304,49152")
    m.add_argument("--out", required=True)
    m.add_argument("--pinfer", default=os.path.join(HERE, "..", "pinfer"))
    a = ap.parse_args()
    rank(a) if a.cmd == "rank" else measure(a)


if __name__ == "__main__":
    main()
