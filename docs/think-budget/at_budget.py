"""Every model at a few fixed budgets: points below the unbounded run (t), and
the mean reasoning tokens spent. For choosing the engine's fallback."""
import json, os, sys
from tb_analyze import ROOT
R = json.load(open(os.path.join(ROOT, "report.json")))
Bs = sys.argv[1:] or ["2048", "3072", "4096", "6144"]
print("| model | " + " | ".join("%s: d (t), think" % b for b in Bs) + " |")
for name, res in R.items():
    d = res["sets"]["all"]
    cells = []
    for b in Bs:
        if b in d["vs_unb"]:
            mu, t = d["vs_unb"][b]
            cells.append("%+.1f (%.1f), %d" % (100 * mu, t, d["think_used"][b]))
        else:
            cells.append("-")
    print("| %s | %s |" % (name, " | ".join(cells)))
