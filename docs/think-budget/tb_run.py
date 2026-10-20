"""One model through the think-budget study on the GPU.

A: thinking on, no budget short of --cap, card sampling, --seeds seeds.
B: for every trace that reasoned at least B tokens, the forced close pinfer
   would have fed at B (THINK_FORCE + close + post, each piece tokenised on
   its own as force_append does) and a fresh answer after it. A trace that
   closed before B is its own answer at B: same prefix, nothing cut.
C: thinking off, the file's plain sampling, where the template has a switch.

Streams through the engine: a trace's B requests go in the moment it
finishes, at a higher priority, so its prefix is still in the cache.

Writes runs/<name>.jsonl (one record per question x seed) and
runs/<name>.text.jsonl (the texts, for reading).
"""
import argparse, json, os, sys, time, hashlib
from tbcommon import *


def seed_of(*parts):
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def find(seq, mark, start=0):
    n = len(mark)
    for i in range(start, len(seq) - n + 1):
        if seq[i:i + n] == mark:
            return i
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--n", default="gsm8k=200,math500=200,arc=200")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--cap", type=int, default=12288)
    ap.add_argument("--ans", type=int, default=2048)
    ap.add_argument("--budgets", default="256,384,512,768,1024,1536,2048,3072,4096,6144")
    ap.add_argument("--mem", type=float, default=0.80)
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--hf", default=None, help="checkpoint dir or gguf, overriding SPEC")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-plain", action="store_true")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from pnpen import PinferPenalty

    name = a.name
    hf, opens, o_s, tail_s, c_s, post_s, switch = SPEC[name]
    if name.startswith("k2-") and a.effort != "medium":
        o_s, c_s = {"high": ("<ifm|think>", "</ifm|think>"),
                    "low": ("<ifm|think_faster>", "</ifm|think_faster>")}[a.effort]
    hf = a.hf or os.path.join(DL, hf)
    kw = {}
    if a.tokenizer:
        kw["tokenizer"] = a.tokenizer
    llm = LLM(model=hf, max_model_len=a.cap + a.ans + 1536, gpu_memory_utilization=a.mem,
              enable_prefix_caching=True, logits_processors=[PinferPenalty],
              limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
              trust_remote_code=True, max_num_seqs=a.max_seqs, seed=0,
              scheduling_policy="priority", **kw)
    eng = llm.llm_engine
    tok = llm.get_tokenizer()
    enc = lambda s: tok.encode(s, add_special_tokens=False) if s else []
    open_ids, tail_ids, close_ids = enc(o_s), enc(tail_s), enc(c_s)
    force_ids = enc(FORCE_PRE) + close_ids + enc(post_s)
    vocab = tok.get_vocab()
    stops = sorted({vocab[t] for t in END_TOKENS if t in vocab} |
                   ({tok.eos_token_id} if tok.eos_token_id is not None else set()))
    stops = [s for s in stops if s not in close_ids and s not in open_ids]
    print("open", open_ids, "tail", tail_ids, "close", close_ids, "force", len(force_ids),
          "stops", stops, file=sys.stderr)

    pt, pp = params(name, 1), params(name, 0)

    def sp(p, max_tokens, seed, n_prefix, in_block):
        ex = None
        if p["presence"] != 0.0 or p["repeat"] != 1.0:
            ex = {"pn": {"pres": p["presence"], "rep": p["repeat"], "n_prefix": n_prefix,
                         "in_block": bool(in_block), "close": close_ids}}
        return SamplingParams(temperature=p["temperature"], top_p=p["top_p"],
                              top_k=p["top_k"] if p["top_k"] > 0 else -1, min_p=p["min_p"],
                              max_tokens=max_tokens, seed=seed, stop_token_ids=stops,
                              skip_special_tokens=False, extra_args=ex)

    sets = [(s.split("=")[0], int(s.split("=")[1])) for s in a.n.split(",")]
    budgets = [int(b) for b in a.budgets.split(",")] + [a.cap]
    items = []
    for set_name, n in sets:
        for r in load_set(set_name, n):
            for s in range(a.seeds):
                items.append((set_name, r, s))

    recs = [None] * len(items)
    texts = [None] * len(items)
    prompts = []
    t0 = time.time()
    os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
    base = os.path.join(ROOT, "runs", name + a.tag)
    meta = {"name": name, "hf": hf, "cap": a.cap, "ans": a.ans, "budgets": budgets,
            "think_params": pt, "plain_params": pp, "seeds": a.seeds, "sets": sets,
            "effort": a.effort}
    # Records are written as each question finishes (A, its cuts and its plain
    # run), so a run that dies keeps what it had; a restart skips those.
    part = base + ".part.jsonl"
    done = set()
    if os.path.exists(part):
        good = []
        for l in open(part):
            try:
                r0 = json.loads(l)
            except ValueError:
                break                      # a record cut mid-write
            good.append(l)
            if "meta" not in r0:
                done.add((r0["set"], r0["id"], r0["seed"]))
        open(part, "w").writelines(good)
        tpart = base + ".text.part.jsonl"
        if os.path.exists(tpart):
            tg = []
            for l in open(tpart):
                try:
                    json.loads(l)
                except ValueError:
                    break
                tg.append(l)
            open(tpart, "w").writelines(tg)
    fpart = open(part, "a")
    if not done and os.path.getsize(part) == 0:
        fpart.write(json.dumps({"meta": meta}) + "\n")
    ftext = open(base + ".text.part.jsonl", "a")
    need = {}
    print("resuming: %d records already done" % len(done), file=sys.stderr)

    def complete(k):
        need[k] -= 1
        if need[k] == 0:
            fpart.write(json.dumps(recs[k]) + "\n"); fpart.flush()
            ftext.write(json.dumps(texts[k]) + "\n"); ftext.flush()
            recs[k] = texts[k] = True          # written; free the memory

    for k, (set_name, r, s) in enumerate(items):
        prompts.append(None)
        if (set_name, r["id"], s) in done:
            continue
        need[k] = 1 + (1 if switch and not a.no_plain else 0)
        ids = enc(prompt(name, user_text(set_name, r), 1, a.effort))
        prompts[k] = ids
        eng.add_request("A%d" % k, {"prompt_token_ids": ids},
                        sp(pt, a.cap + a.ans, seed_of(name, r["id"], s, "A"), 0, opens), priority=1)
        if switch and not a.no_plain:
            eng.add_request("C%d" % k, {"prompt_token_ids": enc(prompt(name, user_text(set_name, r), 0))},
                            sp(pp, 2 * a.ans, seed_of(name, r["id"], s, "C"), 0, 0), priority=1)

    def finish_A(k, o):
        set_name, r, s = items[k]
        out = list(o.outputs[0].token_ids)
        ts = 0
        if not opens:
            i = find(out, open_ids)
            ts = -1 if i < 0 else i + len(open_ids)
        if ts >= 0 and tail_ids and out[ts:ts + len(tail_ids)] == tail_ids:
            ts += len(tail_ids)
        rec = {"set": set_name, "id": r["id"], "seed": s, "finish": o.outputs[0].finish_reason,
               "pre": max(ts, 0)}
        if ts < 0:                     # never opened a block: answered outright
            rec.update(think=0, closed=0, opened=0)
            ans_ids = out
        else:
            te, cl = find(out, close_ids, ts), close_ids
            # K2 opened at medium/low mostly closes with the plain marker
            if name.startswith("k2-") and c_s != "</ifm|think>":
                alt = enc("</ifm|think>")
                ta = find(out, alt, ts)
                if ta >= 0 and (te < 0 or ta < te):
                    te, cl = ta, alt
            rec["opened"] = 1
            if te >= 0:
                rec.update(think=te - ts, closed=1)
                ans_ids = out[te + len(cl):]
            else:
                rec.update(think=len(out) - ts, closed=0)
                ans_ids = []
        ans = tok.decode(ans_ids) if ans_ids else ""
        rec["ans_len"] = len(ans_ids)
        rec["correct"] = grade(set_name, r, ans) if rec["closed"] or not rec["opened"] else 0
        rec["cuts"] = {}
        if texts[k] is None:
            texts[k] = {"set": set_name, "id": r["id"], "seed": s}
        texts[k]["A"] = tok.decode(out)
        if recs[k] is not None:                 # the plain run finished first
            rec["plain"] = recs[k]["plain"]
        recs[k] = rec
        if rec["opened"]:
            for B in budgets:
                if rec["think"] >= B:
                    need[k] += 1
                    pre = out[:ts + B]
                    eng.add_request("B%d_%d" % (k, B),
                                    {"prompt_token_ids": prompts[k] + pre + force_ids},
                                    sp(pt, a.ans, seed_of(name, r["id"], s, "B", B),
                                       len(pre) + len(force_ids), 0), priority=0)
        complete(k)

    pending_C = {}
    nA = nB = 0
    last = time.time()
    while eng.has_unfinished_requests():
        for o in eng.step():
            if not o.finished:
                continue
            rid = o.request_id
            if rid[0] == "A":
                finish_A(int(rid[1:]), o)
                nA += 1
            elif rid[0] == "C":
                k = int(rid[1:])
                set_name, r, s = items[k]
                ids = list(o.outputs[0].token_ids)
                txt = tok.decode(ids)
                pl = {"correct": grade(set_name, r, txt), "len": len(ids),
                      "finish": o.outputs[0].finish_reason}
                if recs[k] is None:
                    recs[k] = {"plain": pl}
                    texts[k] = {"set": set_name, "id": r["id"], "seed": s}
                else:
                    recs[k]["plain"] = pl
                texts[k]["C"] = txt
                complete(k)
            else:
                k, B = map(int, rid[1:].split("_"))
                set_name, r, s = items[k]
                ids = list(o.outputs[0].token_ids)
                txt = tok.decode(ids)
                recs[k]["cuts"][str(B)] = {"correct": grade(set_name, r, txt), "len": len(ids),
                                          "finish": o.outputs[0].finish_reason}
                texts[k]["B%d" % B] = txt
                nB += 1
                complete(k)
        if time.time() - last > 60:
            last = time.time()
            print("%.0f s: A %d/%d, B %d done" % (last - t0, nA, len(items), nB), file=sys.stderr, flush=True)
    fpart.close(); ftext.close()
    print("done: %d traces, %d cuts, %.0f s" % (len(items), nB, time.time() - t0), file=sys.stderr)
    os.replace(part, base + ".jsonl")
    os.replace(base + ".text.part.jsonl", base + ".text.jsonl")


if __name__ == "__main__":
    main()
