"""One compact table per question set over every model in report.json:
accuracy at each cut point, and the pick (the smallest B within 1 point
and |t| < 2 of the unbounded run, pooled over the three sets)."""
import json, os, sys
from tb_analyze import ROOT, RATES

R = json.load(open(os.path.join(ROOT, "report.json")))
which = sys.argv[1] if len(sys.argv) > 1 else "all"
Bs = None
rows = []
for name, res in R.items():
    d = res["sets"][which]
    if Bs is None or len(d["acc"]) > len(Bs):
        Bs = list(d["acc"].keys())
    pick = None
    for B in d["acc"]:
        mu, t = d["vs_unb"][B]
        if B != "unb" and mu > -0.01 and abs(t) < 2:
            pick = B
            break
    b90 = None
    if d["plain"] is not None and d["acc"]["unb"] > d["plain"]:
        for B in d["acc"]:
            if (d["acc"][B] - d["plain"]) >= 0.9 * (d["acc"]["unb"] - d["plain"]):
                b90 = B
                break
    rows.append((name, d, pick, b90))
print("set: %s" % which)
print("| model | think med/p90 | closed | no-think | " + " | ".join(Bs) + " | pick (noise) | 90% gain | mean think at pick | Pi 5 / N95 s |")
print("|---" * (len(Bs) + 8) + "|")
for name, d, pick, b90 in rows:
    cells = []
    for B in Bs:
        mu, t = d["vs_unb"].get(B, (0, 0))
        cells.append("%.1f%s" % (100 * d["acc"][B], "" if B == "unb" or abs(t) < 2 else "*") if B in d["acc"] else "-")
    pl = "%.1f" % (100 * d["plain"]) if d["plain"] is not None else "-"
    used = d["think_used"][pick] if pick else None
    rp, rn = RATES.get(name, (None, None))
    secs = "%s / %s" % ("%.0f" % (used / rp) if used and rp else "-", "%.0f" % (used / rn) if used and rn else "-")
    print("| %s | %d/%d | %.0f%% | %s | %s | %s | %s | %s | %s |" % (name, d["median"], d["p90"], 100 * d["closed"], pl,
                                                   " | ".join(cells), pick, b90, "%.0f" % used if used else "-", secs))
