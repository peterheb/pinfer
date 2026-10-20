"""Length distributions and accuracy against the cut point, per model.

acc(B) for a trace: the cut answer if the trace reasoned >= B tokens, else
the trace's own answer (it closed before B and the budget never fired).
'unb' is the cap row. Paired over questions: each question's seed-mean.
"""
import json, math, os, statistics, sys
from collections import defaultdict

ROOT = os.path.expanduser("~/pinfer-models/tmp/think-budget")
RATES = {  # tok/s while generating: Pi 5 two-stage head column, N95 decode (prose)
    # README tables (Pi 5 4 GB pi5c 2026-10-02/05; the 8 GB ones pi5-8gb), bench-db n95 2026-10-17
    "qwen3.5-0.8b": (19.9, 28.4), "qwen3.5-2b": (8.7, 12.4), "qwen3.5-4b": (4.6, 6.7),
    "qwen3.5-9b": (2.6, 3.7), "qwen3.5-9b-mimo26": (2.6, 3.7), "gemma-4-e2b": (7.2, 9.7),
    "gemma-4-e4b": (3.9, 5.3), "granite-4.2-3b": (5.7, 7.8), "granite-4.2-8b": (2.4, 3.3),
    "k2-horizon-0.9b": (None, 27.1), "k2-horizon-3.7b": (4.7, 6.4), "smollm3-3b": (6.5, 8.9),
    "lfm2.5-2.6b": (8.3, 10.9), "minicpm5-1b": (24.7, 31.5), "minicpm5-2b": (9.4, 12.6),
    "spark-x2.5-1.7b": (9.8, 13.1), "spark-x2.5-4b": (4.7, 6.7),
}


def pct(v, p):
    v = sorted(v)
    if not v:
        return float("nan")
    k = (len(v) - 1) * p
    f = math.floor(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def load(name):
    f = os.path.join(ROOT, "runs", name + ".jsonl")
    lines = [json.loads(l) for l in open(f)]
    return lines[0]["meta"], lines[1:]


def at(rec, B, cap):
    if B == "unb":
        B = cap
    if not rec.get("opened", 1):
        return rec["correct"], 0, rec["ans_len"]
    if rec["think"] >= B:
        c = rec["cuts"].get(str(B))
        return c["correct"], B, c["len"]
    return rec["correct"], rec["think"], rec["ans_len"]


def paired(recs, fa, fb):
    """mean difference fa - fb over questions (seed-means), and its t."""
    byq = defaultdict(list)
    for r in recs:
        byq[(r["set"], r["id"])].append(fa(r) - fb(r))
    d = [statistics.mean(v) for v in byq.values()]
    if len(d) < 2:
        return float("nan"), float("nan")
    m = statistics.mean(d)
    sd = statistics.stdev(d)
    return m, (m / (sd / math.sqrt(len(d))) if sd > 0 else (0.0 if m == 0 else float("inf")))


def report(name, out):
    meta, recs = load(name)
    cap = meta["cap"]
    Bs = [b for b in meta["budgets"] if b != cap] + ["unb"]
    sets = [s for s, _ in meta["sets"]]
    rp, rn = RATES.get(name, (None, None))
    res = {"name": name, "n": len(recs), "sets": {}}
    w = out.write
    w("\n## %s  (%d traces, %d seeds, cap %d)\n" % (name, len(recs), meta["seeds"], cap))
    for sname in sets + ["all"]:
        rs = [r for r in recs if sname == "all" or r["set"] == sname]
        th = [r["think"] for r in rs if r.get("opened", 1)]
        closed = sum(r["closed"] for r in rs) / len(rs)
        caphit = sum(1 for r in rs if r["think"] >= cap) / len(rs)
        eos_unclosed = sum(1 for r in rs if r.get("opened", 1) and not r["closed"] and r["think"] < cap) / len(rs)
        has_plain = all("plain" in r for r in rs)
        plain = statistics.mean(r["plain"]["correct"] for r in rs) if has_plain else None
        plain_len = statistics.median(r["plain"]["len"] for r in rs) if has_plain else None
        d = {"median": statistics.median(th), "p75": pct(th, .75), "p90": pct(th, .9),
             "mean": statistics.mean(th), "closed": closed, "cap": caphit, "eos": eos_unclosed,
             "plain": plain, "plain_len": plain_len, "acc": {}, "vs_unb": {}, "vs_plain": {},
             "think_used": {}, "ans_len": {}, "noans": {}}
        w("### %s: think median %d p75 %d p90 %d mean %d; closed %.0f%%, cap %.1f%%, eos-in-block %.1f%%"
          % (sname, d["median"], d["p75"], d["p90"], d["mean"], 100 * closed, 100 * caphit, 100 * eos_unclosed))
        if has_plain:
            w("; no-think %.1f%% (answer median %d tok)" % (100 * plain, plain_len))
        w("\n| B | acc | vs unb (t) | vs no-think (t) | gain kept | mean think | ans med | no answer |\n|---|---|---|---|---|---|---|---|\n")
        accu = statistics.mean(at(r, "unb", cap)[0] for r in rs)
        for B in Bs:
            acc = statistics.mean(at(r, B, cap)[0] for r in rs)
            mu, tu = paired(rs, lambda r: at(r, B, cap)[0], lambda r: at(r, "unb", cap)[0])
            if has_plain:
                mp, tp = paired(rs, lambda r: at(r, B, cap)[0], lambda r: r["plain"]["correct"])
                kept = (acc - plain) / (accu - plain) if accu != plain else float("nan")
            else:
                mp = tp = kept = float("nan")
            used = statistics.mean(at(r, B, cap)[1] for r in rs)
            al = statistics.median(at(r, B, cap)[2] for r in rs)
            noans = sum(1 for r in rs if B != "unb" and r["think"] >= B and r["cuts"][str(B)]["finish"] == "length") / len(rs)
            d["acc"][str(B)] = acc; d["vs_unb"][str(B)] = (mu, tu); d["vs_plain"][str(B)] = (mp, tp)
            d["think_used"][str(B)] = used; d["ans_len"][str(B)] = al; d["noans"][str(B)] = noans
            w("| %s | %.1f%% | %+.1f (%.1f) | %+.1f (%.1f) | %.0f%% | %d | %d | %.1f%% |\n" % (
                B, 100 * acc, 100 * mu, tu, 100 * mp, tp, 100 * kept, used, al, 100 * noans))
        res["sets"][sname] = d
    if rp or rn:
        w("seconds of reasoning at the median trace / p90: Pi 5 %s, N95 %s\n" % (
            "%.0f/%.0f s" % (res["sets"]["all"]["median"] / rp, res["sets"]["all"]["p90"] / rp) if rp else "n/a",
            "%.0f/%.0f s" % (res["sets"]["all"]["median"] / rn, res["sets"]["all"]["p90"] / rn) if rn else "n/a"))
    return res


if __name__ == "__main__":
    names = sys.argv[1:]
    allres = {}
    with open(os.path.join(ROOT, "report.md"), "w") as out:
        for n in names:
            allres[n] = report(n, out)
    json.dump(allres, open(os.path.join(ROOT, "report.json"), "w"), indent=1)
    print(open(os.path.join(ROOT, "report.md")).read())
