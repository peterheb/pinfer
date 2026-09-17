"""decodefit: fit decode time against bytes read, then price a format with it.

Decode is memory bound, but "memory bound" is not "proportional to bytes":
there is a fixed cost per token (attention over the KV cache, the barriers
between matmuls, the norms) that no weight format touches. Fitting

    t = bytes / B + F

over several models of the same architecture separates the two, and B comes out
at the streaming ceiling measured by tests/membw — which is the evidence that
the byte term really is bandwidth and not arithmetic.

The defaults below are the Pi 5 measurements, kept because they are the only
numbers in the tree that were taken with the models interleaved (so drift does
not get attributed to the thing being measured). On a new board, measure again
before believing any of it: the Pi 4 is a 3-5 GB/s machine and the Pi 3 about 2,
and the crossover between "fewer bytes wins" and "cheaper unpacking wins" moves
with B.
"""
from __future__ import annotations

from . import pnf

# (MB read per token, tok/s) on a Pi 5, best of three, models interleaved.
MEASURED_1B = [
    (589.5, 19.5),      # Q4_K_M repacked with --lmhead q4_1
    (640.7, 18.0),      # all q4_1 from bf16
    (677.3, 17.3),      # official Q4_K_M, repacked
    (939.0, 13.0),      # all q8_0
]
# The two that are not on the line, left out of the fit on purpose: they are
# the counterexamples the fit exists to explain. Keeping ggml's Q6_K and Q4_K
# block forms reads fewer bytes and runs 15% slower, because the unpack
# arithmetic no longer hides under the loads.
MEASURED_1B_Q6 = (607.7, 14.8)
MEASURED_1B_Q4K = (640.4, 14.6)

BUDGET_1B = {"q4_1": 494.0, "q8_0": 308.3, "reads": 677.3}
BUDGET_2B = {"q4_1": 1233.7, "q8_0": 576.6, "reads": 1643.8}

BITS = {"q4_1": 5.0, "q8_0": 8.5, "q4_k": 4.5, "q6_k": 6.5625, "q6_aligned": 6.5,
        "q4_0": 4.5}


def fit(points):
    """Least squares of time against bytes; returns (B GB/s, F ms) for
    t[ms] = MB/B + F. The slope is ms per MB, so B is its reciprocal."""
    pts = [(mb, 1000.0 / tps) for mb, tps in points]
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    slope = sxy / sxx
    return 1.0 / slope, my - slope * mx


def run(one_b=False, two_b=False, model=None):
    B, F = fit(MEASURED_1B)
    print("fit from %d measured models (Pi 5, 1B):" % len(MEASURED_1B))
    print("  effective streaming bandwidth B = %.2f GB/s" % B)
    print("  fixed cost per token          F = %.2f ms" % F)
    print()
    print("  %-10s %10s %10s %8s" % ("MB read", "measured", "predicted", "error"))
    for mb, tps in MEASURED_1B:
        pred = 1000.0 / (mb / B + F)
        print("  %-10.1f %10.1f %10.1f %7.1f%%" % (mb, tps, pred, 100.0 * (pred - tps) / tps))
    print()
    print("  and the two kept at ggml's own widths, which the fit over-predicts:")
    for label, (mb, tps) in (("q4_k", MEASURED_1B_Q4K), ("q6_k", MEASURED_1B_Q6)):
        print("  %-6s %8.1f MB  predicts %.1f tok/s, measures %.1f"
              % (label, mb, 1000.0 / (mb / B + F), tps))
    print()

    if model:
        p = pnf.Pnf(model)
        tied = bool(p.params.get("tie_embeddings", 0))
        reads = sum(d.nbytes for d in p.tensors
                    if d.name != "embedding" or tied) / 1e6
        print("%s: %.1f MB read per token -> %.1f tok/s predicted on a Pi 5"
              % (model, reads, 1000.0 / (reads / B + F)))
        print("  (the prediction assumes B survives the format: a kernel whose")
        print("   unpacking does not fit in the shadow of the loads gets its own,")
        print("   lower B. That is exactly what happened to q4_k and q6_k above.)")
        p.close()
        return 0

    if not (one_b or two_b):
        one_b = True
    for tag, bud, want in (("1B", BUDGET_1B, one_b), ("2B", BUDGET_2B, two_b)):
        if not want:
            continue
        reads = bud["reads"]
        t0 = 1000.0 / (reads / B + F)
        print("%s: %.1f MB read per token today -> %.1f tok/s" % (tag, reads, t0))
        print("  %-46s %9s %9s %8s" % ("change", "MB read", "tok/s", "gain"))
        for label, delta in (
            ("q6_k-sourced tensors at 6.5 bits instead of 8.5",
             -bud["q8_0"] * (1 - BITS["q6_aligned"] / BITS["q8_0"])),
            ("q4_k-sourced tensors at 4.5 bits instead of 5.0",
             -bud["q4_1"] * (1 - BITS["q4_k"] / BITS["q4_1"])),
        ):
            n = reads + delta
            t = 1000.0 / (n / B + F)
            print("  %-46s %9.1f %9.1f %7.1f%%" % (label, n, t, 100.0 * (t - t0) / t0))
        print()
    print("Both rows of this fit were wrong until 2026-09-16, for two different")
    print("reasons. The q4_k row carried q6_k's 26.25 bytes per 32 weights, where")
    print("Q4_K is 144/256 = 18.00 and reads 10% LESS than q4_1, not 31% more. The")
    print("q6_k row had the bytes right and the verdict wrong: the model compared a")
    print("per-32 memory term against a per-32 arithmetic term ONE READER AT A TIME,")
    print("and decode runs two, so each core's issue budget is twice the memory term.")
    print("Both types exist now, --type q4_k and --type q6_k, both GGUF passthroughs.")
    print("On a Pi 5, q4_k is -7.5% of a decode token against the same GGUF repacked")
    print("to q4_1 and +4.1% of prefill; q6_k a further -3.9% of decode. See README,")
    print("\"Could narrower weights be faster?\", and backend/neon-dp/CLIMB.md.")
    return 0
