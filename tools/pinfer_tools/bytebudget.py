"""bytebudget: where a .pnf's bytes actually go, and which of them decode reads.

Answers "what would a narrower format save?" with the real numbers from a real
file rather than an estimate from the parameter count. Decode is bandwidth
bound, so the second number — bytes read per token — is the one that predicts
tokens per second (feed it to `decodefit`).

The embedding is the interesting exclusion: it is one of the two largest
matrices in a model that does not tie it, and a decode step reads exactly one
row of it. Its precision is a quality decision, not a speed one. The lm_head,
the same size, is read in full every step.
"""
from __future__ import annotations

import collections

from . import pnf


def run(path):
    p = pnf.Pnf(path)
    total = sum(d.nbytes for d in p.tensors)
    tied = bool(p.params.get("tie_embeddings", 0))
    per_token = 0
    by_type = collections.Counter()
    by_leaf = collections.Counter()
    print("%s  %s  (%s)" % (path, p.name, pnf.SRC_NAMES.get(p.quant_source, "?")))
    print()
    print("  %-20s %-6s %10s %8s" % ("tensor", "type", "MB", "bits/w"))
    for d in p.tensors:
        n = d.rows * d.cols
        bits = d.nbytes * 8.0 / n if n else 0.0
        # a decode step reads everything except the embedding, of which it
        # reads one row — unless the embedding *is* the lm_head.
        if d.name != "embedding" or tied:
            per_token += d.nbytes
        by_type[pnf.TYPE_NAMES.get(d.type, "?")] += d.nbytes
        by_leaf[d.name.split(".")[-1]] += d.nbytes
        if not d.name.startswith("l") or d.name.endswith((".wv", ".w_down")):
            print("  %-20s %-6s %10.1f %8.3f" % (d.name, pnf.TYPE_NAMES.get(d.type, "?"),
                                                 d.nbytes / 1e6, bits))
    print()
    print("  file total               : %.1f MB" % (total / 1e6))
    print("  read per decode step     : %.1f MB" % (per_token / 1e6))
    if not tied:
        emb = p.by_name["embedding"].nbytes
        print("  embedding (one row/token): %.1f MB  <- irrelevant to decode speed"
              % (emb / 1e6))
    print()
    for t, nb in by_type.most_common():
        print("  %-6s %8.1f MB  %5.1f%% of file" % (t, nb / 1e6, 100.0 * nb / total))
    print()
    for leaf, nb in by_leaf.most_common(6):
        print("  %-12s %8.1f MB  %5.1f%%" % (leaf, nb / 1e6, 100.0 * nb / total))
    p.close()
    return 0
