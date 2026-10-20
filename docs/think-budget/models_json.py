"""Add each reasoning file's think_budget (value + reason) to models.json,
from picks.md's numbers. usage: models_json.py path/to/models.json"""
import json, os, sys
from tb_analyze import ROOT

path = sys.argv[1]
d = json.load(open(path))
R = json.load(open(os.path.join(ROOT, "report.json")))
PICKS = {"qwen3.5-0.8b": 4096, "qwen3.5-2b": 6144, "qwen3.5-4b": 6144, "qwen3.5-9b": 6144,
         "qwen3.5-9b-mimo26": 4096, "gemma-4-e2b": 3072, "gemma-4-e4b": 3072,
         "granite-4.2-3b": 6144, "granite-4.2-8b": 6144, "smollm3-3b": 4096, "lfm2.5-2.6b": 2048,
         "minicpm5-1b": 6144, "minicpm5-2b": 6144, "spark-x2.5-1.7b": 4096, "spark-x2.5-4b": 6144,
         "k2-horizon-0.9b": 4096, "k2-horizon-3.7b": 6144}
d["fields"]["think_budget"] = (
    "gen.think.budget, the reasoning tokens reasoning_effort medium gets before the engine closes "
    "the block (low halves it, high doubles it). Measured by cutting the file's own unbounded "
    "traces: the smallest B on the grid 256..6144 within one point of the trace run to 8192 and "
    "|t| < 2 apart, paired, pooled over GSM8K, MATH-500 and ARC-Challenge slices "
    "(docs/think-budget/README.md). Accuracies are percent; absent = the file does not reason, or does not chat.")
for m in d["models"]:
    b = PICKS.get(m["id"])
    if not b:
        continue
    s = R.get(m["id"], {}).get("sets", {}).get("all")
    if not s:
        m["think_budget"] = {"medium": b, "reason": "not measured yet; the family's row"}
        continue
    mu, t = s["vs_unb"][str(b)]
    pl = s["plain"]
    m["think_budget"] = {
        "medium": b,
        "reason": "%d: %.1f against %.1f run to 8192 (%+.1f, t %.1f)%s; 384 gave %s. Reasoning median %d, "
                  "p90 %d tokens; %d spent on average at %d." % (
                      b, 100 * s["acc"][str(b)], 100 * s["acc"]["unb"], 100 * mu, t,
                      ", thinking off %.1f" % (100 * pl) if pl is not None else "",
                      "%.1f" % (100 * s["acc"]["384"]) if "384" in s["acc"] else "not measured",
                      min(s["median"], 8192), min(s["p90"], 8192), s["think_used"][str(b)], b)}
json.dump(d, open(path, "w"), indent=2, ensure_ascii=False)
s = open(path).read().replace("\"decide_mean_kl_vs_fp32\": 0.00012,", "\"decide_mean_kl_vs_fp32\": 1.2e-4,")
open(path, "w").write(s + "\n")
