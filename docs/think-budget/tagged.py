"""A run taken again under a tag (tb_run.py --tag), analysed the way the
study's own were, without touching report.md, tables.md or picks.md:
tb_analyze.report on runs/NAME+TAG.jsonl, the pick by summary.py's rule (the
smallest B within a point of the trace left to run and |t| < 2, pooled), the
rows in tables.md's and picks.md's forms with the seconds at NAME's rates,
and, where runs/pinfer-NAME.jsonl exists, compare.py's comparison of pinfer
on the CPU against the tagged GPU run.

usage: tagged.py NAME TAG    (the 2026-10-28 run: tagged.py lfm2.5-2.6b -ctx)
"""
import json, math, os, statistics, sys
from tb_analyze import RATES, ROOT, report
from tbcommon import SPEC, grade, load_set

name, tag = sys.argv[1:3]
res = report(name + tag, sys.stdout)
rp, rn = RATES.get(name, (None, None))


def pick_of(d):
    for B in d["acc"]:
        mu, t = d["vs_unb"][B]
        if B != "unb" and mu > -0.01 and abs(t) < 2:
            return B
    return None


print("\ntables.md, set by set:")
for which in ("all", "gsm8k", "math500", "arc"):
    d = res["sets"][which]
    B = pick_of(d)
    cells = ["%.1f%s" % (100 * d["acc"][b], "" if b == "unb" or abs(d["vs_unb"][b][1]) < 2 else "*")
             for b in d["acc"]]
    u = d["think_used"][B] if B else None
    secs = "%s / %s" % ("%.0f" % (u / rp) if u and rp else "-", "%.0f" % (u / rn) if u and rn else "-")
    print("| %s | %d/%d | %.0f%% | - | %s | %s | None | %s | %s |" % (
        which, d["median"], d["p90"], 100 * d["closed"], " | ".join(cells), B, "%.0f" % u if u else "-", secs))

d = res["sets"]["all"]
print("\ntables.md, pooled against the cap run:")
print("| %s | %s |" % (name, " | ".join("%+.1f (%.1f), %d" % (100 * d["vs_unb"][b][0], d["vs_unb"][b][1],
                                                              d["think_used"][b])
                                         for b in ("384", "1024", "2048", "3072", "4096", "6144"))))
# picks.md: the pick, or the top of the grid where no point passes
B = pick_of(d) or max((b for b in d["acc"] if b != "unb"), key=int)
mu, t = d["vs_unb"][B]
u = d["think_used"][B]
s = lambda r: "%.0f / %.0f" % (u / r, int(B) / r) if r else "-"
print("\npicks.md%s:" % ("" if pick_of(d) else ", no point passes so the top of the grid"))
print("| %s | %d / %d | - | %s | %s | %.1f (%+.1f, %.1f) | %.1f | %.1f%% | %d | %s | %s |" % (
    name, min(d["median"], 8192), min(d["p90"], 8192),
    "%.1f" % (100 * d["acc"]["384"]) if "384" in d["acc"] else "-", B, 100 * d["acc"][B], 100 * mu, t,
    100 * d["acc"]["unb"], 100 * d["noans"][B], u, s(rp), s(rn)))

p_f = os.path.join(ROOT, "runs", "pinfer-%s.jsonl" % name)
if not os.path.exists(p_f):
    sys.exit(0)
# compare.py's comparison, against the tagged records
P = [json.loads(l) for l in open(p_f)]
G = [json.loads(l) for l in open(os.path.join(ROOT, "runs", name + tag + ".jsonl"))][1:]
cap = 8192
gq = {}
for r in G:
    gq.setdefault((r["set"], r["id"]), []).append(r)
P = [p for p in P if (p["set"], p["id"]) in gq]
pl = [min(p["think"], cap) for p in P]
gl = [min(g["think"], cap) for p in P for g in gq[(p["set"], p["id"])]]
lr = [math.log(max(min(p["think"], cap), 1)) -
      statistics.mean(math.log(max(min(g["think"], cap), 1)) for g in gq[(p["set"], p["id"])]) for p in P]
rows = {(sn, r["id"]): r for sn in ("gsm8k", "math500", "arc") for r in load_set(sn, 10 ** 6)}
c_s = SPEC[name][4]
for p in P:   # regrade with the current graders
    ans = p["text"].split(c_s, 1)[1] if p["closed"] and p["think"] < cap else ""
    p["correct"] = grade(p["set"], rows[(p["set"], p["id"])], ans) if ans else 0
da = [p["correct"] - statistics.mean(g["correct"] for g in gq[(p["set"], p["id"])]) for p in P]
print("\npaired accuracy pinfer - GPU %+.1f points (t %.1f)" % (
    100 * statistics.mean(da), statistics.mean(da) / (statistics.stdev(da) / math.sqrt(len(da)))))
print("%s: %d questions. pinfer median %d, closed %.0f%%, acc %.1f%% | GPU (2 seeds) median %d, closed %.0f%%, "
      "acc %.1f%% | paired log length ratio %+.2f (t %.1f)" % (
          name, len(P), statistics.median(pl), 100 * statistics.mean(min(1, p["closed"]) for p in P),
          100 * statistics.mean(p["correct"] for p in P), statistics.median(gl),
          100 * statistics.mean(g["closed"] and g["think"] < cap for p in P for g in gq[(p["set"], p["id"])]),
          100 * statistics.mean(g["correct"] for p in P for g in gq[(p["set"], p["id"])]),
          statistics.mean(lr), statistics.mean(lr) / (statistics.stdev(lr) / math.sqrt(len(lr)))))
