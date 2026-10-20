"""pinfer (CPU, shipped file) against the GPU run on the same questions:
reasoning length at the cap, closed share, unbounded accuracy."""
import json, math, os, statistics, sys
from tbcommon import ROOT

for name in sys.argv[1:]:
    P = [json.loads(l) for l in open(os.path.join(ROOT, "runs", "pinfer-%s.jsonl" % name))]
    G = [json.loads(l) for l in open(os.path.join(ROOT, "runs", name + ".jsonl"))][1:]
    cap = 8192
    gq = {}
    for r in G:
        gq.setdefault((r["set"], r["id"]), []).append(r)
    pl = [min(p["think"], cap) for p in P]
    gl = [min(g["think"], cap) for p in P for g in gq[(p["set"], p["id"])]]
    lr = [math.log(max(min(p["think"], cap), 1)) -
          statistics.mean(math.log(max(min(g["think"], cap), 1)) for g in gq[(p["set"], p["id"])]) for p in P]
    sd = statistics.stdev(lr)
    from tbcommon import grade, load_set, SPEC
    rows = {(sn, r["id"]): r for sn in ("gsm8k", "math500", "arc") for r in load_set(sn, 10 ** 6)}
    c_s = SPEC[name][4]
    for p in P:   # regrade with the current graders
        ans = p["text"].split(c_s, 1)[1] if p["closed"] and p["think"] < cap else ""
        p["correct"] = grade(p["set"], rows[(p["set"], p["id"])], ans) if ans else 0
    da = [p["correct"] - statistics.mean(g["correct"] for g in gq[(p["set"], p["id"])]) for p in P]
    print("  paired accuracy pinfer - GPU %+.1f points (t %.1f)" % (
        100 * statistics.mean(da), statistics.mean(da) / (statistics.stdev(da) / math.sqrt(len(da)))))
    print("%s: %d questions. pinfer median %d, closed %.0f%%, acc %.0f%% | GPU (2 seeds) median %d, closed %.0f%%, acc %.0f%% | "
          "paired log length ratio %+.2f (t %.1f)" % (
              name, len(P), statistics.median(pl), 100 * statistics.mean(min(1, p["closed"]) for p in P),
              100 * statistics.mean(p["correct"] for p in P), statistics.median(gl),
              100 * statistics.mean(g["closed"] and g["think"] < cap for p in P for g in gq[(p["set"], p["id"])]),
              100 * statistics.mean(g["correct"] for p in P for g in gq[(p["set"], p["id"])]),
              statistics.mean(lr), statistics.mean(lr) / (sd / math.sqrt(len(lr)))))
