"""Regrade a run from its texts with the current graders (tbcommon.grade).
usage: regrade.py NAME [NAME...]"""
import json, os, sys
from tbcommon import *

for name in sys.argv[1:]:
    base = os.path.join(ROOT, "runs", name)
    key = name.split("-t")[0] if name not in SPEC else name
    spec = SPEC[[k for k in SPEC if name.startswith(k)][-1]] if name not in SPEC else SPEC[name]
    o_s, c_s = spec[2], spec[4]
    lines = [json.loads(l) for l in open(base + ".jsonl")]
    meta, recs = lines[0], lines[1:]
    if name.startswith("k2-") and meta["meta"].get("effort") == "high":
        o_s, c_s = "<ifm|think>", "</ifm|think>"
    texts = {(t["set"], t["id"], t["seed"]): t for t in map(json.loads, open(base + ".text.jsonl"))}
    rows = {}
    for sn in ("gsm8k", "math500", "arc"):
        for r in load_set(sn, 10 ** 6):
            rows[(sn, r["id"])] = r
    ch = 0
    for rec in recs:
        t = texts[(rec["set"], rec["id"], rec["seed"])]
        r = rows[(rec["set"], rec["id"])]
        if "A_reason" in t:              # tb_cpu: content already split
            ans = t["A"] if rec["closed"] else ""
        else:
            a = t["A"]
            if not rec.get("opened", 1):
                ans = a
            else:
                i = 0 if spec[1] else a.find(o_s)
                j = a.find(c_s, max(i, 0))
                ans = a[j + len(c_s):] if (rec["closed"] and j >= 0) else ""
        new = grade(rec["set"], r, ans) if (rec["closed"] or not rec.get("opened", 1)) else 0
        ch += new != rec["correct"]
        rec["correct"] = new
        for B, c in rec["cuts"].items():
            n2 = grade(rec["set"], r, t.get("B" + B, ""))
            ch += n2 != c["correct"]
            c["correct"] = n2
        if "plain" in rec:
            n3 = grade(rec["set"], r, t.get("C") or "")
            ch += n3 != rec["plain"]["correct"]
            rec["plain"]["correct"] = n3
    with open(base + ".jsonl", "w") as f:
        f.write(json.dumps(meta) + "\n")
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    print(name, "changed", ch)
