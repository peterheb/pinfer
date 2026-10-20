"""K2-Horizon opened at <ifm|think_fast> closes with </ifm|think> 97% of the
time; tb_run watched for </ifm|think_fast> alone. Re-split a finished run on
whichever marker comes first, recount the reasoning with the tokenizer, keep
only the cuts that land inside the real reasoning, regrade.
usage: fix_k2.py NAME"""
import json, os, sys
from transformers import AutoTokenizer
from tbcommon import *

name = sys.argv[1]
base = os.path.join(ROOT, "runs", name)
tok = AutoTokenizer.from_pretrained(os.path.join(DL, SPEC[name][0]), trust_remote_code=True)
lines = [json.loads(l) for l in open(base + ".jsonl")]
meta, recs = lines[0], lines[1:]
cap = meta["meta"]["cap"]
texts = {(t["set"], t["id"], t["seed"]): t for t in map(json.loads, open(base + ".text.jsonl"))}
rows = {(sn, r["id"]): r for sn in ("gsm8k", "math500", "arc") for r in load_set(sn, 10 ** 6)}
marks = ["</ifm|think>", "</ifm|think_fast>", "</ifm|think_faster>"]
fixed = 0
for rec in recs:
    a = texts[(rec["set"], rec["id"], rec["seed"])]["A"]
    pos = [(a.find(m), m) for m in marks if a.find(m) >= 0]
    if not pos:
        continue
    i, m = min(pos)
    think = len(tok.encode(a[:i], add_special_tokens=False))
    if think >= cap:
        continue
    ans = a[i + len(m):]
    rec["think"], rec["closed"] = think, 1
    rec["ans_len"] = len(tok.encode(ans, add_special_tokens=False))
    rec["correct"] = grade(rec["set"], rows[(rec["set"], rec["id"])], ans)
    rec["cuts"] = {B: c for B, c in rec["cuts"].items() if int(B) <= think}
    fixed += 1
with open(base + ".jsonl", "w") as f:
    f.write(json.dumps(meta) + "\n")
    for rec in recs:
        f.write(json.dumps(rec) + "\n")
print(name, "re-split", fixed, "of", len(recs))
