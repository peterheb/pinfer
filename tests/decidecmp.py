#!/usr/bin/env python3
"""Diff decisions against a reference, decision by decision.

    python3 -I tests/decidecmp.py REF.jsonl OTHER.jsonl [--text] [--split]

Both files are one JSON line per request with "id" and "probs" (a list per
question); REF is tests/decidecmp's reference (Liquid's d1 code, or a pinfer
build), OTHER is the same or `pinfer decide`'s TypeSafe answers, one line per
request of --set in its order (the answer carries no id): a noul's
probabilities are [noul, 1 - noul], a choice's and a score's in the order
they are written. With --text,
the rendered prefix and suffixes and the token ids are compared too: the
renderer's bar is byte- and id-identity with Liquid's prompt.py.

Per decision: the max abs difference of the option probabilities, whether
the top pick agrees, KL(ref || other) over the options in nats, and the
change in -log p of the reference's own pick, paired, with t over the
decisions: CLAUDE.md's paired-nll rule read on the answer slot. A
decision whose reference top two are within --tie of each other has no top
pick to agree with, so it is counted apart. --split prints the same per kind
of request (text alone, several questions, a picture).
"""
import argparse, json, math, statistics, sys


def probs(r):
    """A TypeSafe answer's probabilities, question by question."""
    out = []
    for a in r["answers"].values():
        out.append([a["noul"], 1 - a["noul"]] if a["type"] == "noul" else list(a["probabilities"].values()))
    return out


def load(p, ids=None):
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    for i, r in enumerate(rows):
        if "id" not in r:
            if ids is None or i >= len(ids):
                sys.exit("%s: line %d has no id; give the request set with --set" % (p, i + 1))
            r["id"] = ids[i]
        if "probs" not in r:
            r["probs"] = probs(r)
    return {r["id"]: r for r in rows}


def kl(p, q):
    return sum(a * (math.log(a) - math.log(max(b, 1e-300))) for a, b in zip(p, q) if a > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref"); ap.add_argument("other")
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--tie", type=float, default=0.02)
    ap.add_argument("--worst", type=int, default=0)
    ap.add_argument("--set", help="the requests OTHER answers, for their ids")
    a = ap.parse_args()
    ids = [json.loads(l)["id"] for l in open(a.set, encoding="utf-8")] if a.set else None
    R, O = load(a.ref), load(a.other, ids)
    both = [k for k in R if k in O]
    if len(both) < len(R):
        print("%d of %d requests are in both files; comparing those" % (len(both), len(R)))
    rows = []
    bad_text = bad_ids = 0
    for k in both:
        r, o = R[k], O[k]
        if a.text:
            # the reference writes a picture as the chat template does, <image>,
            # which its processor widens; pinfer writes the marker it widens
            pre = o["prefix"].replace("<|image_start|><image><|image_end|>", "<image>")
            if r["prefix"] != pre or r["suffixes"] != o["suffixes"]:
                bad_text += 1
                print("text differs:", k, file=sys.stderr)
            if r["ids"] != o["ids"]:
                bad_ids += 1
                print("ids differ:", k, file=sys.stderr)
        kind = "image" if k.startswith("im") else "multi" if len(r["probs"]) > 1 else "single"
        for j, (p, q) in enumerate(zip(r["probs"], o["probs"])):
            top = sorted(p, reverse=True)
            tied = len(p) > 1 and top[0] - top[1] < a.tie
            agree = max(range(len(p)), key=p.__getitem__) == max(range(len(q)), key=q.__getitem__)
            t = max(range(len(p)), key=p.__getitem__)
            rows.append(dict(id=k, j=j, kind=kind, d=max(abs(x - y) for x, y in zip(p, q)),
                             kl=kl(p, q), agree=agree, tied=tied,
                             dnll=math.log(p[t]) - math.log(max(q[t], 1e-300))))

    def report(name, rs):
        if not rs:
            return
        ds = sorted(x["d"] for x in rs)
        kls = [x["kl"] for x in rs]
        firm = [x for x in rs if not x["tied"]]
        dis = sum(not x["agree"] for x in firm)
        dn = [x["dnll"] for x in rs]
        sd = statistics.stdev(dn) if len(dn) > 1 else 0.0
        t = statistics.mean(dn) / (sd / math.sqrt(len(dn))) if sd > 0 else 0.0
        print("%-8s %4d decisions  max|dp| %.2e  p99 %.2e  median %.2e  KL mean %.2e max %.2e  "
              "top pick %d/%d (%d near-ties apart)  nll of the ref's pick %+.2e (t %.2f)"
              % (name, len(rs), ds[-1], ds[min(len(ds) - 1, int(0.99 * len(ds)))], statistics.median(ds),
                 statistics.mean(kls), max(kls), len(firm) - dis, len(firm), len(rs) - len(firm),
                 statistics.mean(dn), t))

    report("all", rows)
    if a.split:
        for kind in ("single", "multi", "image"):
            report(kind, [x for x in rows if x["kind"] == kind])
    if a.text:
        print("rendered text: %d of %d requests differ; token ids: %d differ" % (bad_text, len(both), bad_ids))
    for x in sorted(rows, key=lambda x: -x["kl"])[:a.worst]:
        print("  %s q%d %s KL %.3e |dp| %.3e%s" % (x["id"], x["j"], x["kind"], x["kl"], x["d"],
                                                 "" if x["agree"] else " (top pick differs)"))


if __name__ == "__main__":
    main()
