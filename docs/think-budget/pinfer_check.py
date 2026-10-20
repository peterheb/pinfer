"""The same questions through pinfer itself on the CPU, unbounded (-n cap),
to check the GPU runs' length distribution and accuracy against the shipped
quantized file and the engine's own sampler.

usage: pinfer_check.py PINFER NAME N_PER_SET SEEDS CAP JOBS THREADS
"""
import json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from tbcommon import *

PINFER, name = sys.argv[1], sys.argv[2]
n, seeds, cap, jobs, threads = map(int, sys.argv[3:8])
spec = SPEC[name]
close = spec[4]
out_f = os.path.join(ROOT, "runs", "pinfer-%s.jsonl" % name)
done = set()
if os.path.exists(out_f):
    for l in open(out_f):
        r = json.loads(l)
        done.add((r["set"], r["id"], r["seed"]))

work = []
for set_name in ("gsm8k", "math500", "arc"):
    for r in load_set(set_name, n):
        for s in range(seeds):
            if (set_name, r["id"], s) not in done:
                work.append((set_name, r, s))


def run(w):
    set_name, r, s = w
    p = subprocess.run([PINFER, INFO[name]["file"], "--think", "-n", str(cap), "-c", str(cap + 1024), "--seed", str(1000 + s),
                        "-t", str(threads), "--draft", "0", "--no-warm", "--", user_text(set_name, r)],
                       capture_output=True, text=True)
    m = re.search(r"think (\d+)", p.stderr)
    think = int(m.group(1)) if m else -1
    txt = p.stdout
    closed = close in txt
    ans = txt.split(close, 1)[1] if closed else ""
    m2 = re.search(r"decode (\d+) tok", p.stderr)
    return {"set": set_name, "id": r["id"], "seed": s, "think": think, "closed": int(closed),
            "decoded": int(m2.group(1)) if m2 else -1,
            "correct": grade(set_name, r, ans) if closed else 0, "text": txt}


with ThreadPoolExecutor(jobs) as ex, open(out_f, "a") as f:
    for rec in ex.map(run, work):
        f.write(json.dumps(rec) + "\n")
        f.flush()
