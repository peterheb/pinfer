#!/usr/bin/env python3
"""What a quantisation costs mmBERT: masked-token nll, paired against f32.

    tests/mmbertquant.py --data DIR --checkpoint ~/pinfer-models/dl/mmBERT-small \\
        --out OUT f32=mmbert-f32.pnf q8_0=mmbert-q8_0.pnf q8_0/kv16=mmbert-q8_0.pnf:PN_KV16=1 ...

An encoder has no next token to score, so the measure is the one it was
trained on: mask 15% of a text's positions as BERT does (80% become <mask>,
10% a random token, 10% are left as they are, all of them scored), run the
file, and take the nll of each original token under the MLM head. Every file
sees the same texts and the same masks, so the comparison is paired, as
`pinfer ppl --dump-nll` and nllcmp pair a language model: per file, the mean
difference in nll from the first file given (f32), its standard error over
the scored positions, and t. CLAUDE.md's rule is |t| < 2.

The head - dense, erf GELU, LayerNorm, then the decoder tied to the input
embedding plus its bias - is applied here in fp64 from the checkpoint's own
f32 weights, to the final-normed states pinfer writes (`embed --dump`). So
what moves between files is the body and the input embedding's quantisation
and nothing else: the decoder stays f32 for every file, because the
fine-tune this model is for has no decoder, and a quantised table would
otherwise be charged for the output projection's loss as well.

Beside it, the states themselves on clean text, which is what a
token-classification head reads: every fourth sequence unmasked, and each
position's cosine against the first file's - the least, the 1st percentile,
the mean, and the share of positions under 0.99. The nll can hide a
position that is wrecked, since it scores only the masked ones and a wrecked
position is mostly punctuation or a function word (" the", " of", "。"),
the tokens that carry this model's largest activations. So the cosines
are also split: word-initial content positions - a piece that starts a word
(U+2581 in front, or right after an added token) and has a letter in it,
which is what a head labelling first subwords reads - and the rest. In
scripts written without spaces (zh, ja, th) "starts a word" is only where a
space or a tag was, so their word-initial set is the start of each run.

Texts: Belebele's FLORES passages (facebook/belebele, data/<lang>.jsonl,
CC-BY-SA-4.0), the first 36 distinct passages of each language joined three
to a sequence, at most 512 tokens with <bos> and <eos>, so every sequence is
longer than the 129 positions a windowed layer sees. DIR holds the jsonl
files; --langs picks them (default: the 39 the fine-tune is for, with
zho_Hant standing in for Cantonese, which Belebele lacks). Needs torch and
transformers.
"""
import argparse, json, math, os, subprocess, sys, tempfile

import numpy as np

LANGS = ("bul_Cyrl hrv_Latn ces_Latn dan_Latn nld_Latn eng_Latn est_Latn fin_Latn fra_Latn "
         "deu_Latn ell_Grek hun_Latn ita_Latn lvs_Latn lit_Latn mlt_Latn pol_Latn por_Latn "
         "ron_Latn slk_Latn slv_Latn spa_Latn swe_Latn rus_Cyrl ukr_Cyrl zho_Hans zho_Hant "
         "arb_Arab ind_Latn kor_Hang tha_Thai vie_Latn jpn_Jpan tur_Latn hin_Deva zsm_Latn "
         "tgl_Latn pes_Arab mkd_Cyrl").split()
MASK_ID, SEED, RATE, PER_SEQ, SEQS, MAX_LEN = 4, 20261118, 0.15, 3, 12, 512


def sequences(data, langs, tok):
    out = []
    for lang in langs:
        seen, passages = set(), []
        for line in open(os.path.join(data, lang + ".jsonl"), encoding="utf-8"):
            p = json.loads(line)["flores_passage"]
            if p not in seen:
                seen.add(p); passages.append(p)
        for k in range(SEQS):
            text = " ".join(passages[k * PER_SEQ:(k + 1) * PER_SEQ])
            ids = tok(text, truncation=True, max_length=MAX_LEN)["input_ids"]
            out.append((lang, ids))
    return out


def word_initial(tok, ids):
    """Per position: a word-initial content token (see the docstring)."""
    import unicodedata
    added = set(tok.get_added_vocab().values())
    out = []
    for t, (i, p) in enumerate(zip(ids, tok.convert_ids_to_tokens(ids))):
        starts = p.startswith("\u2581") or (t > 0 and ids[t - 1] in added)
        letter = any(unicodedata.category(ch).startswith("L") for ch in p)
        out.append(i not in added and starts and letter)
    return np.array(out)


def masked(ids, k, vocab, ordinary):
    """BERT's corruption of one sequence, from a seed of its own: which
    positions are scored, and what the model is shown at each."""
    rng = np.random.RandomState(SEED + k)
    ids = np.asarray(ids)
    inner = np.arange(1, len(ids) - 1)                 # never <bos> or <eos>
    pick = np.sort(rng.choice(inner, max(1, int(round(RATE * len(inner)))), replace=False))
    shown = ids.copy()
    r = rng.rand(len(pick))
    shown[pick[r < 0.8]] = MASK_ID
    rand = pick[(r >= 0.8) & (r < 0.9)]
    shown[rand] = ordinary[rng.randint(0, len(ordinary), len(rand))]
    return shown, pick


class Head:
    """ModernBertForMaskedLM's head in fp64, from the checkpoint."""
    def __init__(self, ckpt):
        from safetensors.numpy import load_file
        w = load_file(os.path.join(ckpt, "model.safetensors"))
        cfg = json.load(open(os.path.join(ckpt, "config.json")))
        self.dense = w["head.dense.weight"].astype(np.float64)
        self.norm = w["head.norm.weight"].astype(np.float64)
        self.emb = w["model.embeddings.tok_embeddings.weight"].astype(np.float64)
        self.bias = w["decoder.bias"].astype(np.float64)
        self.eps = cfg.get("norm_eps", 1e-5)

    def nll(self, h, targets):
        from math import erf
        x = h.astype(np.float64) @ self.dense.T
        x = 0.5 * x * (1.0 + np.vectorize(erf)(x / math.sqrt(2.0)))
        mu = x.mean(1, keepdims=True)
        var = ((x - mu) ** 2).mean(1, keepdims=True)
        x = (x - mu) / np.sqrt(var + self.eps) * self.norm
        lg = x @ self.emb.T + self.bias
        mx = lg.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(lg - mx).sum(1))
        return lse - lg[np.arange(len(targets)), targets]


def states(exe, model, ids, env, tmp):
    out = os.path.join(tmp, "s.npy")
    e = dict(os.environ, **env)
    r = subprocess.run([exe, "embed", model, "--ids", ",".join(map(str, ids)), "--dump", out,
                        "-c", str(max(len(ids), 16)), "-t", "4"], capture_output=True, text=True,
                       env=e)
    if r.returncode != 0:
        raise SystemExit("%s: %s" % (model, r.stderr.strip()[-300:]))
    y = np.load(out)
    os.remove(out)
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True, help="per-file nll and the eval set go here")
    ap.add_argument("--pinfer", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     "..", "pinfer"))
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--hf-check", type=int, default=8,
                    help="sequences also run through transformers fp32, to show the first "
                         "file's nll is the checkpoint's")
    ap.add_argument("files", nargs="+", help="name=file.pnf[:ENV=VALUE,...], the first the reference")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    seqs = sequences(args.data, args.langs.split(","), tok)
    added = set(tok.get_added_vocab().values())
    ordinary = np.array([i for i in range(len(tok)) if i not in added])
    cor = [masked(ids, k, len(tok), ordinary) for k, (_, ids) in enumerate(seqs)]
    initial = np.concatenate([word_initial(tok, ids) for k, (_, ids) in enumerate(seqs) if k % 4 == 0])
    n_scored = sum(len(p) for _, p in cor)
    print("%d sequences in %d languages, %d tokens, %d scored"
          % (len(seqs), len(set(l for l, _ in seqs)), sum(len(i) for _, i in seqs), n_scored))
    head = Head(args.checkpoint)
    os.makedirs(args.out, exist_ok=True)

    runs = []
    for spec in args.files:
        name, rest = spec.split("=", 1)
        path, _, envs = rest.partition(":")
        env = dict(kv.split("=", 1) for kv in envs.split(",") if kv)
        runs.append((name, path, env))

    ref_nll = ref_h = None
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, path, env in runs:
            nll, hs, langs = [], [], []
            for k, ((lang, ids), (shown, pick)) in enumerate(zip(seqs, cor)):
                h = states(args.pinfer, path, shown.tolist(), env, tmp)
                nll.append(head.nll(h[pick], np.asarray(ids)[pick]))
                hs.append(h)
                langs += [lang] * len(pick)
            clean = [states(args.pinfer, path, ids, env, tmp)
                     for k, (_, ids) in enumerate(seqs) if k % 4 == 0]
            nll = np.concatenate(nll)
            np.savetxt(os.path.join(args.out, name.replace("/", "_") + ".nll"), nll, fmt="%.6f")
            if ref_nll is None:
                ref_nll, ref_h, ref_langs = nll, clean, np.array(langs)
                if args.hf_check:
                    hf_check(args, seqs, cor, head, hs)
            if ref_h is clean:
                print("  %d clean positions, %d word-initial content"
                      % (sum(len(c) for c in clean), int(initial.sum())), flush=True)
            cos = np.concatenate([(a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
                                  for a, b in zip(clean, ref_h)])
            d = nll - ref_nll
            se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 and d.std() > 0 else 0.0
            t = d.mean() / se if se else 0.0
            worst = max(((d[ref_langs == l].mean(), l) for l in set(ref_langs)), default=(0, ""))
            size = os.path.getsize(path) / 1e6
            under = float((cos < 0.99).mean())
            ci, cr = cos[initial], cos[~initial]
            split = [ci.min(), np.percentile(ci, 1), ci.mean(), float((ci < 0.99).mean()),
                     cr.min(), np.percentile(cr, 1), cr.mean(), float((cr < 0.99).mean())]
            rows.append((name, size, nll.mean(), d.mean(), se, t, cos.min(), np.percentile(cos, 1),
                         cos.mean(), under, *split, worst))
            print("%-18s %6.1f MB  nll %.4f  d %+.4f +- %.4f  t %+6.2f | clean cos: word-initial "
                  "min %.4f p1 %.4f mean %.5f %.2f%%<0.99; rest min %.4f p1 %.4f mean %.5f "
                  "%.2f%%<0.99 | worst language %s %+.4f"
                  % (name, size, nll.mean(), d.mean(), se, t, split[0], split[1], split[2],
                     100 * split[3], split[4], split[5], split[6], 100 * split[7],
                     worst[1], worst[0]), flush=True)
    keys = ("name", "mb", "nll", "d", "se", "t", "cos_min", "cos_p1", "cos_mean", "under_099",
            "wi_min", "wi_p1", "wi_mean", "wi_under_099",
            "rest_min", "rest_p1", "rest_mean", "rest_under_099")
    json.dump([dict(zip(keys, [r[0]] + [float(x) for x in r[1:18]]), worst=[r[18][1], float(r[18][0])])
               for r in rows], open(os.path.join(args.out, "table.json"), "w"), indent=1)


def hf_check(args, seqs, cor, head, hs):
    """The first file against transformers' ModernBertForMaskedLM in fp32 on
    a few sequences: the same nll to rounding, or the harness is wrong."""
    import torch
    from transformers import AutoModelForMaskedLM
    torch.set_num_threads(4)
    m = AutoModelForMaskedLM.from_pretrained(args.checkpoint, attn_implementation="eager",
                                             dtype=torch.float32).eval()
    worst = 0.0
    for k in range(min(args.hf_check, len(seqs))):
        shown, pick = cor[k]
        ids = np.asarray(seqs[k][1])
        with torch.no_grad():
            lg = m(input_ids=torch.tensor([shown.tolist()])).logits[0].double()
        lp = torch.log_softmax(lg[torch.tensor(pick)], -1).numpy()
        theirs = -lp[np.arange(len(pick)), ids[pick]]
        ours = head.nll(hs[k][pick], ids[pick])
        worst = max(worst, float(np.abs(theirs - ours).max()))
    print("first file against transformers' MLM head, %d sequences: worst |d nll| %.2e"
          % (min(args.hf_check, len(seqs)), worst))


if __name__ == "__main__":
    main()
