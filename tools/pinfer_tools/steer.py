"""steer: build a .pnv steering vector from contrastive prompt pairs.

    pinfer-tools steer model.pnf --pairs pairs.json -o kind.pnv \\
        --layers 12,16,20 --scale 1.0 --pool last

`pairs.json` is [{"pos": "text", "neg": "text"}, ...]. Each side is tokenized
with the model's own tokenizer and run through the numpy reference; the vector
for layer l is the mean over pairs of pool(hs[l+1] of pos) - pool(hs[l+1] of
neg), where hs[l+1] is the residual stream after layer l's FFN residual add —
the one hook point of SPEC section 8.1, and HuggingFace's
output_hidden_states[l+1].

    pinfer-tools steer model.pnf --from-npy vec.npy --layer 16 -o kind.pnv

takes a vector computed elsewhere, which is the notebook's path: the same
difference from a GPU run of the bf16 checkpoint, saved as .npy.

Tokenization goes through the engine rather than a second BPE implementation:
`pinfer tokenize <model> "text" --raw` prints one id per line and is by
definition the ids the engine will see.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from . import pnf, ref_llama


def find_pinfer(explicit=None):
    """The engine binary, for tokenizing. Explicit, then $PINFER, then ./pinfer
    beside the tree this package lives in."""
    for cand in (explicit, os.environ.get("PINFER"),
                 os.path.join(os.path.dirname(os.path.dirname(
                     os.path.dirname(os.path.abspath(__file__)))), "pinfer"),
                 "./pinfer"):
        if cand and os.access(cand, os.X_OK):
            return cand
    raise SystemExit("steer: no pinfer binary found; build one, or pass --pinfer PATH")


def tokenize(binary, model, text):
    """The engine's own ids for a raw string, with no chat template."""
    r = subprocess.run([binary, "tokenize", model, "--raw", "--", text],
                       capture_output=True)
    if r.returncode != 0:
        raise SystemExit("steer: %s tokenize failed: %s"
                         % (binary, r.stderr.decode("utf-8", "replace").strip()))
    ids = [int(x) for x in r.stdout.split()]
    if not ids:
        raise SystemExit("steer: %r tokenized to nothing" % text)
    return ids


def pooled(W, ids, layers, pool):
    """pool(hs[l+1]) for each requested layer, as a dict."""
    _, hs = ref_llama.forward(W, ids, hidden_states=True, head=False)
    out = {}
    for l in layers:
        h = hs[l + 1]
        out[l] = h[-1] if pool == "last" else h.mean(axis=0)
    return out


def from_pairs(model, pairs_path, layers, pool, binary=None):
    """The mean pos-minus-neg difference per layer, in float64."""
    pairs = json.load(open(pairs_path))
    if not isinstance(pairs, list) or not pairs:
        raise SystemExit("%s: expected a non-empty list of {pos, neg}" % pairs_path)
    W = ref_llama.PnfWeights(model)
    if W.p.arch != "llama":
        raise SystemExit("steer: the numpy reference covers arch 'llama'; %s is %r "
                         "— use --from-npy with vectors computed elsewhere"
                         % (model, W.p.arch))
    binary = find_pinfer(binary)
    acc = {l: np.zeros(W.cfg["hidden"], np.float64) for l in layers}
    for i, p in enumerate(pairs):
        if "pos" not in p or "neg" not in p:
            raise SystemExit("%s: pair %d has no 'pos'/'neg'" % (pairs_path, i))
        hp = pooled(W, tokenize(binary, model, p["pos"]), layers, pool)
        hn = pooled(W, tokenize(binary, model, p["neg"]), layers, pool)
        for l in layers:
            acc[l] += hp[l] - hn[l]
        print("  pair %d/%d" % (i + 1, len(pairs)), file=sys.stderr)
    for l in layers:
        acc[l] /= len(pairs)
    return W, acc


def run(model, out, pairs=None, from_npy=None, layer=None, layers=None,
        scale=1.0, pool="last", binary=None):
    p = pnf.Pnf(model)
    hidden, n_layers, name = p.params["hidden"], p.params["n_layers"], p.name
    p.close()

    if from_npy:
        if layer is None:
            raise SystemExit("steer --from-npy also needs --layer L")
        v = np.load(from_npy).astype(np.float64).reshape(-1)
        if v.shape[0] != hidden:
            raise SystemExit("%s: %d values, %s is hidden %d"
                             % (from_npy, v.shape[0], model, hidden))
        vecs = {int(layer): v}
    else:
        if not pairs:
            raise SystemExit("steer needs --pairs pairs.json or --from-npy vec.npy")
        want = [int(x) for x in layers.split(",")] if layers else list(range(n_layers))
        for l in want:
            if not 0 <= l < n_layers:
                raise SystemExit("layer %d is outside 0..%d" % (l, n_layers - 1))
        _, vecs = from_pairs(model, pairs, want, pool, binary)

    entries = [(l, scale, vecs[l].astype(np.float32)) for l in sorted(vecs)]
    pnf.write_pnv(out, name, hidden, n_layers, entries)
    print("%s: %d layer(s), scale %g, |v| = %s"
          % (out, len(entries), scale,
             ", ".join("%.3f" % float(np.linalg.norm(v)) for _, _, v in entries)))
    return 0
