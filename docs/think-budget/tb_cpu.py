"""The think-budget study through pinfer serve on the CPU, for the files vLLM
cannot run (Spark-X2.5). Same records as tb_run.py.

A: /v1/chat/completions, thinking on, no budget, max_tokens cap+ans.
B: /v1/completions on the raw text: the rendered prompt, the first B
   reasoning tokens (HF tokenizer, which matches pinfer's on these prompts:
   tokcheck.py), and the forced close; the answer is what follows. The
   presence/repeat penalties do not see the prefix there, which is exact for
   a file whose card asks for none (Spark: presence 0, repeat 1).
C: thinking off.

usage: tb_cpu.py NAME --n gsm8k=60,... --seeds 1 --cap 8192 --jobs 4 --threads 4
"""
import argparse, json, os, subprocess, sys, time, urllib.request, hashlib
from concurrent.futures import ThreadPoolExecutor
from tbcommon import *

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--pinfer", default=os.path.join(ROOT, "pinfer-d91f432"))
ap.add_argument("--n", default="gsm8k=60,math500=60,arc=60")
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--cap", type=int, default=8192)
ap.add_argument("--ans", type=int, default=2048)
ap.add_argument("--budgets", default="256,384,512,768,1024,1536,2048,3072,4096,6144")
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--port", type=int, default=8710)
a = ap.parse_args()

from transformers import AutoTokenizer
name = a.name
hf, opens, o_s, tail_s, c_s, post_s, switch = SPEC[name]
tok = AutoTokenizer.from_pretrained(os.path.join(DL, hf), trust_remote_code=True)
pt, pp = params(name, 1), params(name, 0)
assert pt["presence"] == 0 and pt["repeat"] == 1, "the completions path drops the prefix's penalties"

servers = []
for j in range(a.jobs):
    port = a.port + j
    servers.append(subprocess.Popen([a.pinfer, "serve", INFO[name]["file"], "--port", str(port),
                                     "-c", str(a.cap + a.ans + 1024), "-t", str(a.threads)],
                                    stdout=subprocess.DEVNULL, stderr=open(os.path.join(ROOT, "logs", "serve-%s-%d.log" % (name, j)), "w")))
time.sleep(5)


def post(port, path, body):
    for _ in range(600):
        try:
            req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=36000).read())
        except (ConnectionRefusedError, urllib.error.URLError) as e:
            if "refused" not in str(e):
                raise
            time.sleep(1)
    raise RuntimeError("server on %d never came up" % port)


def seed_of(*parts):
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def samp(p):
    return {"temperature": p["temperature"], "top_p": p["top_p"], "top_k": p["top_k"],
            "min_p": p["min_p"], "presence_penalty": p["presence"], "repetition_penalty": p["repeat"]}


budgets = [int(b) for b in a.budgets.split(",")] + [a.cap]
sets = [(s.split("=")[0], int(s.split("=")[1])) for s in a.n.split(",")]
items = [(sn, r, s) for sn, n in sets for r in load_set(sn, n) for s in range(a.seeds)]
force = FORCE_PRE + c_s + post_s


def work(job):
    k, (set_name, r, s) = job
    port = a.port + (k % a.jobs)
    ut = user_text(set_name, r)
    res = post(port, "/v1/chat/completions", dict(
        messages=[{"role": "user", "content": ut}], enable_thinking=1, max_tokens=a.cap + a.ans,
        seed=seed_of(name, r["id"], s, "A"), draft=0, **samp(pt)))
    ch = res["choices"][0]
    reason = ch["message"].get("reasoning_content") or ""
    content = ch["message"].get("content") or ""
    think = res["usage"].get("completion_tokens_details", {}).get("reasoning_tokens", 0)
    closed = ch["finish_reason"] != "length" or bool(content)
    if think >= a.cap:
        closed = False
    rec = {"set": set_name, "id": r["id"], "seed": s, "finish": ch["finish_reason"], "opened": 1,
           "think": think, "closed": int(closed), "ans_len": len(tok.encode(content, add_special_tokens=False)),
           "correct": grade(set_name, r, content) if closed else 0, "cuts": {}}
    texts = {"A_reason": reason, "A": content}
    rids = tok.encode(reason, add_special_tokens=False)
    base = prompt(name, ut, 1)
    for B in budgets:
        if think >= B:
            pre = tok.decode(rids[:B])
            o = post(port, "/v1/completions", dict(prompt=base + pre + force, max_tokens=a.ans,
                                                    seed=seed_of(name, r["id"], s, "B", B), draft=0, **samp(pt)))
            c = o["choices"][0]
            rec["cuts"][str(B)] = {"correct": grade(set_name, r, c["text"]), "len": o["usage"]["completion_tokens"],
                                   "finish": c["finish_reason"]}
            texts["B%d" % B] = c["text"]
    if switch:
        o = post(port, "/v1/chat/completions", dict(
            messages=[{"role": "user", "content": ut}], enable_thinking=0, max_tokens=2 * a.ans,
            seed=seed_of(name, r["id"], s, "C"), draft=0, **samp(pp)))
        c = o["choices"][0]
        rec["plain"] = {"correct": grade(set_name, r, c["message"].get("content") or ""),
                        "len": o["usage"]["completion_tokens"], "finish": c["finish_reason"]}
        texts["C"] = c["message"].get("content")
    return rec, texts


t0 = time.time()
recs = []
os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
part = os.path.join(ROOT, "runs", name + ".part.jsonl")
done = set()
if os.path.exists(part):            # resume: keep whole records, drop a cut one
    good = []
    for l in open(part):
        try:
            r0 = json.loads(l)
        except ValueError:
            break
        good.append(r0)
    recs = [g["rec"] for g in good]
    done = {(g["rec"]["set"], g["rec"]["id"], g["rec"]["seed"]) for g in good}
    with open(part, "w") as f:
        for g in good:
            f.write(json.dumps(g) + "\n")
todo = [(k, it) for k, it in enumerate(items) if (it[0], it[1]["id"], it[2]) not in done]
print("resuming with %d done" % len(done), file=sys.stderr)
try:
    with ThreadPoolExecutor(a.jobs) as ex, open(part, "a") as fp:
        for i, (rec, texts) in enumerate(ex.map(work, todo)):
            recs.append(rec)
            texts.update(set=rec["set"], id=rec["id"], seed=rec["seed"])
            fp.write(json.dumps({"rec": rec, "texts": texts}) + "\n")
            fp.flush()
            print("%.0f s: %d/%d" % (time.time() - t0, len(recs), len(items)), file=sys.stderr, flush=True)
    with open(os.path.join(ROOT, "runs", name + ".text.jsonl"), "w") as ft:
        for l in open(part):
            ft.write(json.dumps(json.loads(l)["texts"]) + "\n")
finally:
    for p in servers:
        p.terminate()
with open(os.path.join(ROOT, "runs", name + ".jsonl"), "w") as f:
    f.write(json.dumps({"meta": {"name": name, "cap": a.cap, "ans": a.ans, "budgets": budgets,
                                 "think_params": pt, "plain_params": pp, "seeds": a.seeds, "sets": sets,
                                 "engine": "pinfer serve", "seconds": time.time() - t0}}) + "\n")
    for rec in recs:
        f.write(json.dumps(rec) + "\n")
