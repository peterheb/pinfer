#!/usr/bin/env python3
"""Replay a generated token stream under a prompt-lookup drafting policy.

    tests/draftbench MODEL --dump DIR tests/draftwork/*.txt     (on any machine)
    python3 tests/draftsim.py --cost q6k DIR/*.ids

A greedy answer is the same tokens whatever the drafter proposes, so once the
ids are on disk a policy - which n-gram is the key, which earlier occurrence
is taken, how many tokens are proposed - can be priced without running the
model: walk the stream as core/generate.c's step_look does, charge each
forward what tests/chunkbench measured for a chunk of that many tokens, and
count. The unit is one decode step of the same file, so `x` in the output is
the speed-up over --draft 0.

It ranks policies; it does not replace tests/draftbench on the board. What it
leaves out: the tokens a snapshot architecture has to re-feed after a partial
reject (lfm2, qwen35, spark hold them into the next chunk), and the stop
token's own step.

The COST tables are whole verify chunks in steps that paid the exact head,
from tests/chunkbench on a Pi 5 (backend/neon-dp/CLIMB.md, 2026-10-01) and a
Pi 400 (the `a72-` ones, backend/neon/CLIMB.md, 2026-10-02). The CURVE ones
are in steps through the two-stage head and in parts, so that `--head` can
price a verify whose rows go through the head one at a time
(backend/neon-dp/CLIMB.md, 2026-10-02):

    python3 tests/draftsim.py --cost qwen3.5-0.8b --head 2 --snap 15 DIR/*.ids

Another board wants its own.
"""
import argparse, os

# chunk length T -> cost in decode steps, from tests/chunkbench's verify column
COST = {
    # MiniCPM5-1B, q6_k: decode dot per column at T <= 3, the panel above
    "q6k": {1: 1.00, 2: 1.17, 3: 1.60, 4: 1.75, 5: 1.95, 6: 2.12, 7: 2.32, 8: 2.39,
            9: 2.59, 10: 2.75, 12: 3.06, 14: 3.40, 16: 3.73},
    # Llama-3.2-1B, q4_k with a q6_k head, the same two kernels
    "q4k": {1: 1.00, 2: 1.18, 3: 1.58, 4: 1.83, 5: 1.97, 6: 2.13, 7: 2.28, 8: 2.35,
            9: 2.48, 10: 2.65, 12: 2.88, 14: 3.19, 16: 3.49},
    # LFM2.5-1.2B, q4_0: gemm_small to T = 6, the panel above
    "q40": {1: 1.00, 2: 1.20, 3: 1.25, 4: 1.43, 5: 1.60, 6: 1.80, 7: 1.95, 8: 2.05,
            9: 2.17, 10: 2.36, 12: 2.53, 14: 2.86, 16: 3.10},
    # the same file with the panel at every T > 1, as the tree was at 0596bde
    "q6k-panel": {1: 1.00, 2: 1.56, 3: 1.73, 4: 1.75, 5: 1.94, 6: 2.11, 7: 2.32,
                  8: 2.40, 9: 2.59, 10: 2.74, 12: 2.98, 14: 3.36, 16: 3.66},
    # A Pi 400 (Cortex-A72, backend/neon), where every chunk of T > 1 is the
    # prefill panel on four threads against decode's two readers: a chunk of
    # two is cheap, a long one dear (no SDOT). Two passes averaged, over the
    # mean of four T = 1 cells (backend/neon/CLIMB.md, 2026-10-02).
    "a72-minicpm5-1b": {1: 1.00, 2: 1.35, 3: 1.51, 4: 1.67, 5: 1.93, 6: 2.22, 7: 2.51,
                        8: 2.63, 9: 2.92, 10: 3.24, 12: 3.65, 14: 4.30, 16: 4.78},
    "a72-qwen3.5-0.8b": {1: 1.00, 2: 1.13, 3: 1.22, 4: 1.36, 5: 1.58, 6: 1.82, 7: 2.04,
                         8: 2.11, 9: 2.35, 10: 2.56, 12: 2.89, 14: 3.41, 16: 3.66},
    "a72-llama-3.2-1b": {1: 1.00, 2: 1.29, 3: 1.46, 4: 1.52, 5: 1.76, 6: 2.02, 7: 2.29,
                         8: 2.36, 9: 2.65, 10: 2.94, 12: 3.32, 14: 3.93, 16: 4.32},
    "a72-lfm2.5-350m": {1: 1.00, 2: 1.22, 3: 1.34, 4: 1.45, 5: 1.62, 6: 1.81, 7: 2.07,
                        8: 2.13, 9: 2.41, 10: 2.60, 12: 2.90, 14: 3.41, 16: 3.70},
}

# Since the two-stage head (core/head.c) a plain step and a verify chunk no
# longer pay the same head, so a chunk is priced in parts: `plain` is T
# tokens with one head at the end in two stages, `exact` T tokens with every
# row's exact logits, `head` the batched exact head alone over T rows, `row`
# one row through the two stages; all in steps of a two-stage decode step
# (tests/chunkbench). The body of a chunk is exact - head.
# Pi 5 (pi5-8gb, gcc 12.2), tree 6d73e74, medians of five runs
# (backend/neon-dp/CLIMB.md, 2026-10-02, drafting against the two-stage head).
CURVE = {
    "minicpm5-1b": {  # q6_k
        "plain": {1: 1.00, 2: 1.15, 3: 1.51, 4: 1.71, 5: 1.85, 6: 1.98, 7: 2.18, 8: 2.23,
                  9: 2.40, 10: 2.52, 12: 2.74, 14: 3.05, 16: 3.30},
        "exact": {1: 1.14, 2: 1.34, 3: 1.85, 4: 2.03, 5: 2.25, 6: 2.43, 7: 2.66, 8: 2.74,
                  9: 2.97, 10: 3.14, 12: 3.43, 14: 3.86, 16: 4.18},
        "head":  {1: 0.31, 2: 0.35, 3: 0.49, 4: 0.45, 5: 0.50, 6: 0.54, 7: 0.58, 8: 0.60,
                  9: 0.64, 10: 0.69, 12: 0.75, 14: 0.84, 16: 0.90},
        "row": 0.173},
    "llama-3.2-1b": {  # q4_k, q6_k head
        "plain": {1: 1.00, 2: 1.14, 3: 1.47, 4: 1.78, 5: 1.87, 6: 1.98, 7: 2.11, 8: 2.15,
                  9: 2.26, 10: 2.41, 12: 2.62, 14: 2.85, 16: 3.08},
        "exact": {1: 1.13, 2: 1.33, 3: 1.79, 4: 2.10, 5: 2.23, 6: 2.39, 7: 2.57, 8: 2.63,
                  9: 2.78, 10: 2.97, 12: 3.26, 14: 3.60, 16: 3.90},
        "head":  {1: 0.28, 2: 0.32, 3: 0.43, 4: 0.41, 5: 0.44, 6: 0.48, 7: 0.52, 8: 0.53,
                  9: 0.56, 10: 0.60, 12: 0.65, 14: 0.73, 16: 0.79},
        "row": 0.146},
    "qwen3.5-0.8b": {  # q6_k
        "plain": {1: 1.00, 2: 1.12, 3: 1.35, 4: 1.38, 5: 1.48, 6: 1.57, 7: 1.69, 8: 1.73,
                  9: 1.84, 10: 1.93, 12: 2.11, 14: 2.35, 16: 2.51},
        "exact": {1: 1.15, 2: 1.31, 3: 1.67, 4: 1.68, 5: 1.83, 6: 1.98, 7: 2.15, 8: 2.22,
                  9: 2.38, 10: 2.54, 12: 2.78, 14: 3.15, 16: 3.39},
        "head":  {1: 0.33, 2: 0.36, 3: 0.49, 4: 0.46, 5: 0.51, 6: 0.55, 7: 0.60, 8: 0.62,
                  9: 0.66, 10: 0.71, 12: 0.77, 14: 0.88, 16: 0.94},
        "row": 0.193},
    "lfm2.5-1.2b": {  # q4_0
        "plain": {1: 1.00, 2: 1.15, 3: 1.20, 4: 1.37, 5: 1.57, 6: 1.79, 7: 1.94, 8: 1.98,
                  9: 2.11, 10: 2.26, 12: 2.45, 14: 2.76, 16: 2.99},
        "exact": {1: 1.12, 2: 1.30, 3: 1.36, 4: 1.58, 5: 1.79, 6: 2.04, 7: 2.22, 8: 2.25,
                  9: 2.40, 10: 2.58, 12: 2.80, 14: 3.16, 16: 3.45},
        "head":  {1: 0.21, 2: 0.24, 3: 0.24, 4: 0.27, 5: 0.26, 6: 0.28, 7: 0.29, 8: 0.29,
                  9: 0.30, 10: 0.31, 12: 0.33, 14: 0.36, 16: 0.39},
        "row": 0.086},
}

def chunk_cost(curve, P, K, drawn, head):
    """A verify chunk of P held + K drafted ids whose walk drew from `drawn`
    rows, under head mode `head`: "exact" (every row of the chunk, the tree
    before rows were drawn one at a time), "trailing" (one batched exact head
    over the K + 1 rows the walk can draw from) or an int N (those rows one at
    a time in two stages when K + 1 <= N, else trailing)."""
    if not isinstance(curve, dict) or "exact" not in curve:
        return cost_of(curve, P + K)
    C = P + K
    if head == "exact": return cost_of(curve["exact"], C)
    body = cost_of(curve["exact"], C) - cost_of(curve["head"], C)
    if head != "trailing" and K + 1 <= head:
        return body + drawn * curve["row"]
    return body + cost_of(curve["head"], K + 1)

def plain_cost(curve, P):
    if not isinstance(curve, dict) or "plain" not in curve:
        return cost_of(curve, P)
    return cost_of(curve["plain"], P)

def cost_of(table, T):
    if T in table: return table[T]
    lo = max(t for t in table if t < T); hi = min(t for t in table if t > T)
    return table[lo] + (table[hi] - table[lo]) * (T - lo) / (hi - lo)

def backlen(h, p, i, cap):
    """How many ids ending at p agree with the ids ending at i."""
    n = 0
    while n < cap and p - n >= 0 and h[p - n] == h[i - n]: n += 1
    return n

class Index:
    """Every earlier position of each bigram, newest last."""
    def __init__(self): self.h = []; self.at = {}
    def push(self, tok):
        self.h.append(tok)
        i = len(self.h) - 1
        if i >= 1: self.at.setdefault((self.h[i - 1], tok), []).append(i)
    def candidate(self, pol):
        """(position, match length) of the occurrence the policy drafts from."""
        h = self.h; i = len(h) - 1
        if i < 1: return None
        occ = self.at.get((h[i - 1], h[i]), [])[:-1]      # all but i itself
        if not occ: return None
        if pol.pick == "recent3":
            # generate.c at 0596bde: the newest trigram match, else the newest bigram
            for p in reversed(occ):
                L = backlen(h, p, i, pol.cap)
                if L >= 3: return p, L
            return occ[-1], 2
        best = None                    # "longest": the best of the newest `chain`
        for p in reversed(occ[-pol.chain:]):
            L = backlen(h, p, i, pol.cap)
            if best is None or L > best[1]: best = (p, L)
        return best

class Policy:
    def __init__(self, name, klen, pick="recent3", chain=0, cap=32):
        self.name, self.klen, self.pick, self.chain, self.cap = name, klen, pick, chain, cap
    def k(self, L):
        """klen: (min match length, K) pairs in rising order; the last one reached wins."""
        k = 0
        for lmin, kk in self.klen:
            if L >= lmin: k = kk
        return k

def replay_snap(ids, n_prompt, pol, table, kmax, head="exact"):
    """The same walk on an architecture that cannot rewind by position (lfm2's
    conv carry, qwen35's delta state): a reject restores the snapshot taken at
    the head of the chunk, so everything the chunk fed is held and fed again
    at the head of the next one, which may be no longer than kmax + 1."""
    ix = Index()
    for t in ids[:n_prompt]: ix.push(t)
    out = ids[n_prompt:]
    n = len(out)
    cost = 0.0; drafted = accepted = verify = 0
    i = 0; P = 0
    if n: ix.push(out[0]); i = 1; P = 1
    while i < n:
        c = ix.candidate(pol)
        K = 0
        if c:
            p = c[0]
            K = min(pol.k(c[1]), len(ix.h) - 1 - p, n - i, kmax + 1 - P)
        if K <= 0:
            cost += plain_cost(table, P)
            ix.push(out[i]); i += 1; P = 1
            continue
        draft = ix.h[p + 1 : p + 1 + K]
        j = 0
        while j < K and i + j < n and draft[j] == out[i + j]: j += 1
        cost += chunk_cost(table, P, K, j + 1 if i + j < n else j, head)
        verify += 1; drafted += K; accepted += j
        for t in out[i : i + j]: ix.push(t)
        i += j
        P = 1 if j == K else P + j + 1
        if i < n: ix.push(out[i]); i += 1
    cost += plain_cost(table, P) - 1 if P > 1 else 0   # what is still held at the end
    return dict(n=n, cost=cost, drafted=drafted, accepted=accepted, verify=verify)

def replay(ids, n_prompt, pol, table, stats=None, snap=0, head="exact"):
    if snap: return replay_snap(ids, n_prompt, pol, table, snap, head)
    ix = Index()
    for t in ids[:n_prompt]: ix.push(t)
    out = ids[n_prompt:]
    n = len(out)
    cost = 0.0; drafted = accepted = verify = 0
    i = 0
    if n: ix.push(out[0]); i = 1               # the first draw is from the prompt's logits
    while i < n:
        c = ix.candidate(pol)
        K = pol.k(c[1]) if c else 0
        if c:
            p = c[0]
            K = min(K, len(ix.h) - 1 - p, n - i)   # ids after the match; the cap
        if K <= 0:
            cost += plain_cost(table, 1)
            ix.push(out[i]); i += 1
            continue
        draft = ix.h[p + 1 : p + 1 + K]
        j = 0
        while j < K and i + j < n and draft[j] == out[i + j]: j += 1
        if stats is not None:
            run = 0
            while (i + run < n and p + 1 + run < len(ix.h)
                   and ix.h[p + 1 + run] == out[i + run]): run += 1
            stats.append((c[1], run))
        cost += chunk_cost(table, 1, K, j + 1 if i + j < n else j, head)
        verify += 1; drafted += K; accepted += j
        for t in out[i : i + j]: ix.push(t)
        i += j
        if i < n: ix.push(out[i]); i += 1       # the final draw, held for the next chunk
    return dict(n=n, cost=cost, drafted=drafted, accepted=accepted, verify=verify)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--cost", default="q6k", choices=sorted(COST) + sorted(CURVE))
    ap.add_argument("--head", default="exact",
                    help="with a CURVE cost: exact, trailing, or N (rows one at a "
                         "time in two stages for drafts of up to N - 1)")
    ap.add_argument("--policy", action="append",
                    help="name=pick:chain:L-K,L-K,...  pick is recent3 or longest; "
                         "e.g. a=longest:8:2-1,4-3,8-7 drafts 1 on a bigram match, "
                         "3 once four ids agree and 7 once eight do")
    ap.add_argument("--stats", action="store_true",
                    help="for the last policy: per match length, how long the draft would have run")
    ap.add_argument("--total", action="store_true", help="only the `all` row")
    ap.add_argument("--snap", type=int, default=0, metavar="KMAX",
                    help="replay as an architecture that restores a snapshot on a "
                         "reject, with chunks of at most KMAX + 1")
    a = ap.parse_args()
    # what core/generate.c did at 0596bde: trigram, else bigram, three tokens
    pols = [Policy("fixed3", [(2, 3)])]
    for spec in a.policy or []:
        name, rest = spec.split("=")
        pick, chain, kl = rest.split(":")
        pols.append(Policy(name, [tuple(int(x) for x in e.split("-")) for e in kl.split(",")],
                           pick, int(chain)))
    table = CURVE[a.cost] if a.cost in CURVE else COST[a.cost]
    head = a.head if a.head in ("exact", "trailing") else int(a.head)
    cell = "  %5.2fx %4d/%4d in %3d"
    print("%-40s" % "stream" + "".join("%25s" % p.name for p in pols))
    tot = [dict(n=0, cost=0, drafted=0, accepted=0, verify=0) for _ in pols]
    allstats = []
    for f in sorted(a.ids):
        v = [int(x) for x in open(f).read().split()]
        row = "%-40s" % os.path.basename(f)[:-4]
        for pi, p in enumerate(pols):
            st = allstats if (a.stats and pi == len(pols) - 1) else None
            r = replay(v[1:], v[0], p, table, st, a.snap, head)
            for k in tot[pi]: tot[pi][k] += r[k]
            row += cell % (r["n"] / r["cost"] if r["cost"] else 0, r["accepted"], r["drafted"], r["verify"])
        if not a.total: print(row)
    row = "%-40s" % "all"
    for t in tot:
        row += cell % (t["n"] / t["cost"], t["accepted"], t["drafted"], t["verify"])
    print(row)
    if a.stats:
        print("\nmatch length L -> events, and the share whose draft would have run >= r tokens")
        rs = [1, 2, 3, 4, 6, 8, 12, 16]
        print("%6s %6s " % ("L", "n") + "".join("%6s" % (">=%d" % r) for r in rs))
        for lo, hi in [(2, 2), (3, 3), (4, 7), (8, 15), (16, 999)]:
            ev = [run for L, run in allstats if lo <= L <= hi]
            if not ev: continue
            print("%6s %6d " % ("%d-%d" % (lo, hi) if lo != hi else lo, len(ev))
                  + "".join("%6.2f" % (sum(1 for x in ev if x >= r) / len(ev)) for r in rs))

if __name__ == "__main__":
    main()
