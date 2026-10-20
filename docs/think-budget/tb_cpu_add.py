"""Add cut points to a finished tb_cpu.py run: for every trace that reasoned
at least B tokens, the cut at B through pinfer serve's /v1/completions, the
same way tb_cpu.py takes its cuts. usage: tb_cpu_add.py NAME B [B...]"""
import json, os, subprocess, sys, time, urllib.request, hashlib
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoTokenizer
from tbcommon import *

name, Bs = sys.argv[1], [int(b) for b in sys.argv[2:]]
PINFER = os.path.join(ROOT, "pinfer-d91f432")
JOBS, THREADS, PORT = 5, 4, 8760
hf, opens, o_s, tail_s, c_s, post_s, switch = SPEC[name]
tok = AutoTokenizer.from_pretrained(os.path.join(DL, hf), trust_remote_code=True)
pt = params(name, 1)
base = os.path.join(ROOT, "runs", name)
lines = [json.loads(l) for l in open(base + ".jsonl")]
meta, recs = lines[0], lines[1:]
texts = {(t["set"], t["id"], t["seed"]): t for t in map(json.loads, open(base + ".text.jsonl"))}
rows = {(sn, r["id"]): r for sn in ("gsm8k", "math500", "arc") for r in load_set(sn, 10 ** 6)}
cap = meta["meta"]["cap"]
servers = [subprocess.Popen([PINFER, "serve", INFO[name]["file"], "--port", str(PORT + j), "-c", str(cap + 3072),
                             "-t", str(THREADS)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
           for j in range(JOBS)]
time.sleep(5)


def post(port, path, body):
    for _ in range(600):
        try:
            req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=36000).read())
        except urllib.error.URLError as e:
            if "refused" not in str(e):
                raise
            time.sleep(1)


def seed_of(*parts):
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


work = [(k, B) for k, r in enumerate(recs) for B in Bs if r["think"] >= B and str(B) not in r["cuts"]]
force = FORCE_PRE + c_s + post_s


def job(i_kb):
    i, (k, B) = i_kb
    r = recs[k]
    t = texts[(r["set"], r["id"], r["seed"])]
    pre = tok.decode(tok.encode(t["A_reason"], add_special_tokens=False)[:B])
    body = dict(prompt=prompt(name, user_text(r["set"], rows[(r["set"], r["id"])]), 1) + pre + force,
                max_tokens=meta["meta"]["ans"], seed=seed_of(name, r["id"], r["seed"], "B", B), draft=0,
                temperature=pt["temperature"], top_p=pt["top_p"], top_k=pt["top_k"], min_p=pt["min_p"],
                presence_penalty=pt["presence"], repetition_penalty=pt["repeat"])
    o = post(PORT + i % JOBS, "/v1/completions", body)
    c = o["choices"][0]
    return k, B, {"correct": grade(r["set"], rows[(r["set"], r["id"])], c["text"]),
                  "len": o["usage"]["completion_tokens"], "finish": c["finish_reason"]}


try:
    with ThreadPoolExecutor(JOBS) as ex:
        for k, B, c in ex.map(job, enumerate(work)):
            recs[k]["cuts"][str(B)] = c
            print(k, B, c, file=sys.stderr, flush=True)
finally:
    for p in servers:
        p.terminate()
meta["meta"]["budgets"] = sorted(set(meta["meta"]["budgets"]) | set(Bs))
with open(base + ".jsonl", "w") as f:
    f.write(json.dumps(meta) + "\n")
    for r in recs:
        f.write(json.dumps(r) + "\n")
print("added", len(work))
