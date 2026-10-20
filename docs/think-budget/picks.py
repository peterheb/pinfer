"""The shipped picks against the measurements: accuracy at 384 (the old
default), at the pick, unbounded and with thinking off, the reasoning it
spends, and that in seconds on a Pi 5 and an N95 (mean over the questions /
the ceiling, B itself)."""
import json, os
from tb_analyze import ROOT, RATES

PICKS = {"qwen3.5-0.8b": 4096, "qwen3.5-2b": 6144, "qwen3.5-4b": 6144, "qwen3.5-9b": 6144,
         "qwen3.5-9b-mimo26": 4096, "gemma-4-e2b": 3072, "gemma-4-e4b": 3072,
         "granite-4.2-3b": 6144, "granite-4.2-8b": 6144, "smollm3-3b": 4096, "lfm2.5-2.6b": 2048,
         "minicpm5-1b": 6144, "minicpm5-2b": 6144, "spark-x2.5-1.7b": 4096, "spark-x2.5-4b": 6144,
         "k2-horizon-0.9b": 4096, "k2-horizon-3.7b": 6144}
R = json.load(open(os.path.join(ROOT, "report.json")))
print("| model | think median / p90 | no-think | 384 | pick | at pick (vs unbounded, t) | unbounded | no answer at pick | mean reasoning at pick | Pi 5 s mean / ceiling | N95 s mean / ceiling |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for name, B in PICKS.items():
    if name not in R:
        continue
    d = R[name]["sets"]["all"]
    b = str(B)
    mu, t = d["vs_unb"][b]
    rp, rn = RATES.get(name, (None, None))
    u = d["think_used"][b]
    s = lambda r: "%.0f / %.0f" % (u / r, B / r) if r else "-"
    a384 = "%.1f" % (100 * d["acc"]["384"]) if "384" in d["acc"] else "-"
    pl = "%.1f" % (100 * d["plain"]) if d["plain"] is not None else "-"
    print("| %s | %d / %d | %s | %s | %d | %.1f (%+.1f, %.1f) | %.1f | %.1f%% | %d | %s | %s |" % (
        name, min(d["median"], 8192), min(d["p90"], 8192), pl, a384, B, 100 * d["acc"][b], 100 * mu, t,
        100 * d["acc"]["unb"], 100 * d["noans"][b], u, s(rp), s(rn)))
