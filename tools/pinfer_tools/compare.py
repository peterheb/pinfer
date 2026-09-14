"""compare: two .pnf files tensor by tensor, in float.

Two files built from the same checkpoint by different routes — the bf16
safetensors, the official Q4_K_M — should agree to within the quantization
noise of whichever is coarser (a couple of percent RMS). A tensor that
disagrees by a large factor is a bug in one of the paths, and this says which
tensor and by how much.

It is also the q/k permutation test: get llama.cpp's row permutation wrong on
the GGUF side and wq/wk come out uncorrelated with the checkpoint's, which
shows up here as a relative difference near sqrt(2) while every other tensor
sits at a few percent. The model itself still writes fluent sentences, which is
why this tool exists rather than an eyeball.
"""
from __future__ import annotations

import numpy as np

from . import pnf, quant


def _rows(p, name, nrows):
    d = p.by_name[name]
    rb = pnf.row_bytes(d.type, d.cols)
    n = min(nrows, d.rows)
    return quant.dequantize_rows(p.raw(d)[:n * rb], d.type, n, d.cols)


def run(a_path, b_path, nrows=64):
    a, b = pnf.Pnf(a_path), pnf.Pnf(b_path)
    print("a: %s  %s  (%s)" % (a_path, a.name, pnf.SRC_NAMES.get(a.quant_source, "?")))
    print("b: %s  %s  (%s)" % (b_path, b.name, pnf.SRC_NAMES.get(b.quant_source, "?")))
    for k in sorted(set(a.params) | set(b.params)):
        if a.params.get(k) != b.params.get(k):
            print("  param %-20s %s vs %s" % (k, a.params.get(k), b.params.get(k)))
    print()
    print("  %-20s %-14s %8s %9s %9s %9s" %
          ("tensor", "shape", "rms a", "rms b", "rel rms", "max|d|"))
    rows = []
    for d in a.tensors:
        if d.name not in b.by_name:
            print("  %-20s MISSING in b" % d.name)
            continue
        e = b.by_name[d.name]
        if d.dims != e.dims:
            print("  %-20s shape %s vs %s" % (d.name, d.dims, e.dims))
            continue
        va = _rows(a, d.name, nrows)
        vb = _rows(b, d.name, nrows)
        ra = float(np.sqrt((va.astype(np.float64) ** 2).mean()))
        rb_ = float(np.sqrt((vb.astype(np.float64) ** 2).mean()))
        diff = va.astype(np.float64) - vb.astype(np.float64)
        rel = float(np.sqrt((diff ** 2).mean())) / max(ra, rb_, 1e-12)
        ndiff = int((np.abs(diff) > 0).any(axis=1).sum())
        rows.append((rel, d.name, "x".join(str(x) for x in d.dims), ra, rb_,
                     float(np.abs(diff).max()), ndiff, va.shape[0]))
    rows.sort(reverse=True)
    for rel, name, shape, ra, rb_, mx, ndiff, n in rows[:24]:
        print("  %-20s %-14s %8.4f %9.4f %9.4f %9.4f  %d/%d rows differ"
              % (name, shape, ra, rb_, rel, mx, ndiff, n))
    if rows:
        mean = sum(r[0] for r in rows) / len(rows)
        print()
        print("  %d tensors compared (first %d rows of each)" % (len(rows), nrows))
        print("  mean relative rms %.4f, worst %.4f (%s)" % (mean, rows[0][0], rows[0][1]))
    a.close()
    b.close()
    return 0
