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

`--norm residual` divides each layer's difference by its own length and
multiplies it back up by the mean length of the residual stream at that hook
point, measured over the same prompts. The stream does not have the same size
at every depth - on LFM2.5-1.2B the last-token L2 runs from 0.22 at layer 3 to
2.9 at layer 15 - so a scale that is gentle deep in the stack is violent early
in it, and a sweep over layers at a fixed scale compares nothing. Under this
convention `--steer-scale k` means the same thing at every layer: move the
residual by k times its typical length.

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


def reference(arch):
    """The numpy reference module for an architecture. Each one exports
    PnfWeights and a forward(W, ids, hidden_states=, head=) that hands back
    the residual stream at the hook point of SPEC section 8.1."""
    if arch == "llama":
        return ref_llama
    if arch == "lfm2":
        from . import ref_lfm2
        return ref_lfm2
    raise SystemExit("steer: no numpy reference for arch %r — use --from-npy "
                     "with vectors computed elsewhere" % arch)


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


def pooled(ref, W, ids, layers, pool):
    """pool(hs[l+1]) for each requested layer, as a dict."""
    _, hs = ref.forward(W, ids, hidden_states=True, head=False)
    out = {}
    for l in layers:
        h = hs[l + 1]
        out[l] = h[-1] if pool == "last" else h.mean(axis=0)
    return out


def from_pairs(model, pairs_path, layers, pool, binary=None):
    """The mean pos-minus-neg difference per layer in float64, and beside it
    the mean length of the pooled residual stream at the same hook points,
    averaged over both sides of every pair. The second is what makes a scale
    mean the same thing at two different depths."""
    pairs = json.load(open(pairs_path))
    if not isinstance(pairs, list) or not pairs:
        raise SystemExit("%s: expected a non-empty list of {pos, neg}" % pairs_path)
    p0 = pnf.Pnf(model)
    arch = p0.arch
    p0.close()
    ref = reference(arch)
    W = ref.PnfWeights(model)
    binary = find_pinfer(binary)
    acc = {l: np.zeros(W.cfg["hidden"], np.float64) for l in layers}
    rn = {l: 0.0 for l in layers}
    for i, p in enumerate(pairs):
        if "pos" not in p or "neg" not in p:
            raise SystemExit("%s: pair %d has no 'pos'/'neg'" % (pairs_path, i))
        hp = pooled(ref, W, tokenize(binary, model, p["pos"]), layers, pool)
        hn = pooled(ref, W, tokenize(binary, model, p["neg"]), layers, pool)
        for l in layers:
            acc[l] += hp[l] - hn[l]
            rn[l] += 0.5 * (np.linalg.norm(hp[l]) + np.linalg.norm(hn[l]))
        print("  pair %d/%d" % (i + 1, len(pairs)), file=sys.stderr)
    for l in layers:
        acc[l] /= len(pairs)
        rn[l] /= len(pairs)
    return W, acc, rn


def run(model, out, pairs=None, from_npy=None, layer=None, layers=None,
        scale=1.0, pool="last", binary=None, norm="none", report=None):
    p = pnf.Pnf(model)
    hidden, n_layers, name = p.params["hidden"], p.params["n_layers"], p.name
    p.close()
    resid = None

    if from_npy:
        if layer is None:
            raise SystemExit("steer --from-npy also needs --layer L")
        v = np.load(from_npy).astype(np.float64).reshape(-1)
        if v.shape[0] != hidden:
            raise SystemExit("%s: %d values, %s is hidden %d"
                             % (from_npy, v.shape[0], model, hidden))
        vecs = {int(layer): v}
        if norm == "residual":
            raise SystemExit("steer --norm residual needs --pairs: the residual "
                             "lengths are measured on the same prompts")
    else:
        if not pairs:
            raise SystemExit("steer needs --pairs pairs.json or --from-npy vec.npy")
        want = [int(x) for x in layers.split(",")] if layers else list(range(n_layers))
        for l in want:
            if not 0 <= l < n_layers:
                raise SystemExit("layer %d is outside 0..%d" % (l, n_layers - 1))
        _, vecs, resid = from_pairs(model, pairs, want, pool, binary)

    raw = {l: float(np.linalg.norm(v)) for l, v in vecs.items()}
    if norm in ("residual", "unit"):
        for l, v in vecs.items():
            if raw[l] == 0.0:
                raise SystemExit("layer %d: the difference is exactly zero" % l)
            vecs[l] = v / raw[l] * (resid[l] if norm == "residual" else 1.0)

    entries = [(l, scale, vecs[l].astype(np.float32)) for l in sorted(vecs)]
    pnf.write_pnv(out, name, hidden, n_layers, entries)
    print("%s: %d layer(s), scale %g, norm %s, |v| = %s"
          % (out, len(entries), scale, norm,
             ", ".join("%.3f" % float(np.linalg.norm(v)) for _, _, v in entries)))
    if report:
        json.dump({"model": name, "hidden": hidden, "n_layers": n_layers,
                   "pool": pool, "norm": norm, "scale": scale,
                   "raw_norm": {str(l): raw[l] for l in sorted(raw)},
                   "residual_norm": (None if resid is None else
                                     {str(l): float(resid[l]) for l in sorted(resid)}),
                   "ratio": (None if resid is None else
                             {str(l): raw[l] / float(resid[l]) for l in sorted(raw)})},
                  open(report, "w"), indent=1)
        print("%s: per-layer norms" % report)
    return 0
