#!/usr/bin/env python3
"""pinfer's decision answers against Liquid's own system_one, line for line.

    python3 tests/decidediff.py LIQUID.jsonl PINFER.jsonl [--tol 0.05]
    python3 tests/decidediff.py --model d1-3b.pnf [--pinfer ./pinfer]

The second form is check-decide's: tests/decide/system_one.jsonl holds 111
text requests in TypeSafe's form, each beside what Liquid's system_one
returned for it in fp32 (d1-3B 051bcc46; 110 of 2026-10-19 and a choice of
one of 2026-10-28), and every body goes through `pinfer decide`. Its
tolerance is the q8_0 file's: 0.1, where the f32 file comes within 1.0e-3
(README, "d1-3B, the product").
With --fixture tests/decide/k2type_reference.jsonl it is recipe 2's: 120
requests beside what K2-Type's own jev code returned for them in fp32 on the
CPU (2026-10-20, K2-Type-0.9B 0648c43; the fixture's key is "reference",
and latency_ms, a wall time, is left out of both sides).
With --fixture tests/decide/system_one-d1-2b.jsonl it is recipe 3's: 124
text requests, in sets of up to 16, one of 20 questions in two, a choice
of one and the last 12 asking 30 reads, beside what d1-2B's system_one
returned for them in fp32 (2026-10-28, d1-2B cfe5760f), where its q8_0
file comes within 6.4e-2 (1.2e-2 on the reads, every span and path
Liquid's) and its f32 within 2.3e-3 (on the first 112).

Each line of LIQUID is json.dumps of what the checkpoint's system_one
returned (run from the d1 venv; see README "d1-3B, the product"), each line
of PINFER what `pinfer decide` wrote for the same request. The two must be
the same object: the same keys in the same order at every level, the same
strings (types, picks, legends) and the same integers (usage), with floats
apart by no more than --tol. A pick may differ only where Liquid's top two
are within --tie, and is counted. Standard library only.
"""
import argparse
import json
import os
import subprocess
import sys


def walk(a, b, path, out):
    if isinstance(a, dict):
        if not isinstance(b, dict):
            out["bad"].append("%s: an object against %r" % (path, type(b).__name__))
            return
        if list(a) != list(b):
            out["bad"].append("%s: keys %s against %s" % (path, list(a), list(b)))
            return
        for k in a:
            walk(a[k], b[k], path + "." + k, out)
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            out["bad"].append("%s: a list of %d against %r" % (path, len(a), b))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, "%s[%d]" % (path, i), out)
    elif isinstance(a, bool) or a is None or isinstance(a, str) or (isinstance(a, int) and isinstance(b, int)):
        if a != b or type(a) is not type(b):
            out["diff"].append((path, a, b))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(b, bool):
        out["dmax"] = max(out["dmax"], abs(a - b))
        if abs(a - b) > out["tol"]:
            out["bad"].append("%s: %r against %r" % (path, a, b))
    else:
        out["bad"].append("%s: %r against %r" % (path, a, b))


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("liquid", nargs="?")
    ap.add_argument("answers", nargs="?")
    ap.add_argument("--model", help="run the fixture's bodies through this file")
    ap.add_argument("--fixture", default=os.path.join(here, "decide", "system_one.jsonl"))
    ap.add_argument("--pinfer", default=os.path.join(here, "..", "pinfer"))
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--tie", type=float, default=0.02)
    ap.add_argument("--marked", action="store_true",
                    help="recipe 2's derived numbers: a score read as a fraction of its range, "
                         "and a score's confidence left out where the reference's top two levels "
                         "are within --tie, since it moves with the likeliest level")
    a = ap.parse_args()
    if a.model:
        rows = [json.loads(l) for l in open(a.fixture, encoding="utf-8")]
        L = [r.get("liquid", r.get("reference")) for r in rows]
        feed = "".join(r["body"] + "\n" for r in rows)
        p = subprocess.run([a.pinfer, "decide", a.model, "--no-warm"], input=feed.encode(),
                           stdout=subprocess.PIPE, check=True)
        P = [json.loads(l) for l in p.stdout.decode().splitlines()]
        for x in P:
            x.pop("latency_ms", None)   # recipe 2's wall time, no answer
        a.tol = 0.1 if a.tol is None else a.tol
    elif a.liquid and a.answers:
        L = [json.loads(l) for l in open(a.liquid, encoding="utf-8")]
        P = [json.loads(l) for l in open(a.answers, encoding="utf-8")]
        a.tol = 0.05 if a.tol is None else a.tol
    else:
        ap.error("give LIQUID and PINFER files, or --model")
    if len(L) != len(P):
        sys.exit("%d answers against %d" % (len(L), len(P)))
    bad = ties = n = 0
    dmax = 0.0
    if a.marked:
        for x, y in zip(L, P):
            for k, ans in x.get("answers", {}).items():
                other = y.get("answers", {}).get(k)
                if ans.get("type") != "score" or not isinstance(other, dict):
                    continue
                span = len(ans["probabilities"]) - 1
                for v in (ans, other):
                    if isinstance(v.get("score"), (int, float)):
                        v["score"] /= span
                pr = sorted(ans["probabilities"].values(), reverse=True)
                if pr[0] - pr[1] < a.tie and "confidence" in other:
                    ans["confidence"] = other["confidence"]
                    ties += 1
    for i, (x, y) in enumerate(zip(L, P)):
        out = {"bad": [], "diff": [], "dmax": 0.0, "tol": a.tol}
        walk(x, y, "line %d" % (i + 1), out)
        dmax = max(dmax, out["dmax"])
        for path, u, v in out["diff"]:
            # a changed pick is allowed only where Liquid's own top two tie
            name = path.split(".")
            if len(name) >= 4 and name[-1] == "choice":
                pr = sorted(x["answers"][name[-2]]["probabilities"].values(), reverse=True)
                if len(pr) > 1 and pr[0] - pr[1] < a.tie:
                    ties += 1
                    continue
            out["bad"].append("%s: %r against %r" % (path, u, v))
        n += len(x.get("answers", {}))
        for m in out["bad"]:
            print(m)
        bad += len(out["bad"])
    print("decidediff: %d requests, %d answers; keys, order, strings and usage %s; "
          "floats within %.2e (tolerance %g); %d near ties set aside"
          % (len(L), n, "identical" if not bad else "%d differences" % bad, dmax, a.tol, ties))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
