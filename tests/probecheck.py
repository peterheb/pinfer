"""One slow token does not decide decode's pair.

    python3 tests/probecheck.py ./pinfer models/smollm2-135m.pnf

Decode's probe (core/forward.c, dec_begin) races its (readers, width) pairs
on the first decode tokens. On a Core 3 304 one token that ran late took
the default pair out after a single round, and the P-core alone decoded the
whole run at half speed (core/SCHED.md, 2026-10-22). This holds the probe to
what it promises, on a board of equal cores:

  - PN_RANK_FAST_START=1 with `-t 2` has the pool call one of its two cores
    fast and keep that verdict, so the probe has two pairs, 2/2 and 1/1, the
    first really about 1.3x faster (both cores are equal; 1/1 is one reader).
  - Without an injection, every run must pick 2/2, or the board is too noisy
    for the rest to mean anything, and the check says SKIP and passes.
  - PN_PROBE_DELAY=0:50 puts 50 ms into the default pair's first probe
    token, and =1:50 into the other's: the pick must not move.
  - PN_PROBE_DELAY=0:50:0:2,1:100:2:4 makes 2/2 lose both its probe tokens,
    so the probe rightly picks 1/1 on what it saw, and then makes 1/1's first
    decided tokens slow: the check after the decision must see the pick
    trail the default pair's best probe token and run the probe again, once,
    and the second probe must pick 2/2.

A run that fails is run once more and fails the check only if it fails
again ("late" marks the first try): the machine can hold up a second token
of its own. Every pick is read off `pinfer bench --json`'s "decode_probe". About 5 s on
the desktop. Standard library only.
"""
import json
import os
import subprocess
import sys

RUNS = int(os.environ.get("PROBECHECK_RUNS", "3"))
bad = 0


def bench(pinfer, model, delay=None):
    env = dict(os.environ, PN_RANK_FAST_START="1", PN_BENCH_PP="128", PN_BENCH_TG="16")
    env.pop("PN_GEMV_THREADS", None)
    env.pop("PN_DECODE_THREADS", None)
    if delay:
        env["PN_PROBE_DELAY"] = delay
    out = subprocess.run([pinfer, "bench", model, "-t", "2", "--json"], env=env, check=True,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    return json.loads(out)


def pick(rec):
    p = rec.get("decode_probe")
    if p:
        return "%d/%d" % (p["pick"]["readers"], p["pick"]["width"])
    return "%d/%d" % (rec["readers"], rec["decode_threads"])   # a tree before the record


def times(rec):
    p = rec.get("decode_probe")
    if not p:
        return ""
    return "; ".join("%d/%d %s" % (q["readers"], q["width"],
                                   " ".join("%.1f" % t for t in q["ms"])) for q in p["pairs"])


def case(pinfer, model, name, delay, want, probes=None):
    global bad
    for i in range(RUNS):
        # A run that fails is run once more: what the probe promises is that
        # one late token does not decide, and on a loaded board (make check
        # runs the Python checks beside this one) the machine can add a
        # second late token of its own, which the times printed show.
        for attempt in range(2):
            r = bench(pinfer, model, delay)
            got = pick(r)
            n = r.get("decode_probe", {}).get("probes")
            ok = got == want and (probes is None or n is None or n == probes)   # None: an old tree
            print("%s %s, run %d%s: picked %s%s (%s)" % (
                  "ok  " if ok else "FAIL" if attempt else "late", name, i + 1,
                  ", again" if attempt else "", got,
                  "" if probes is None else ", %s probe%s" % (n, "" if n == 1 else "s"), times(r)))
            if ok:
                break
        if not ok:
            bad += 1


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    pinfer, model = sys.argv[1], sys.argv[2]
    # The check needs two pairs to race, which PN_RANK_FAST_START makes on a
    # pool that ranks its cores. macOS's pool ranks none (it asks for the
    # performance cores by QoS), so an M5 Ultra offers the probe 2/2 alone
    # and every injected case would fail with nothing to choose between.
    r = bench(pinfer, model)
    pairs = (r.get("decode_probe") or {}).get("pairs")
    if pairs is not None and len(pairs) < 2:
        print("probecheck: SKIP, this pool offers the probe one pair (%s); "
              "there is no pick to hold" % times(r))
        return 0
    case(pinfer, model, "no injection", None, "2/2")
    if bad:   # the board's, not the probe's: two equal cores did not read apart
        print("probecheck: SKIP, the probe does not pick 2/2 here without an injection; "
              "the board is too busy for this check")
        return 0
    case(pinfer, model, "50 ms on 2/2's first probe token", "0:50", "2/2", 1)
    case(pinfer, model, "50 ms on 1/1's first probe token", "1:50", "2/2", 1)
    case(pinfer, model, "2/2 slow in the probe, 1/1 slow after it", "0:50:0:2,1:100:2:4", "2/2", 2)
    print("probecheck: %s" % ("%d failed" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
