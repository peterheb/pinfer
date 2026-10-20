#!/usr/bin/env python3
"""A decision file's decide.recipe and a file's max_seq_len, refused at load.

pn_model_load reads both before any kernel runs: a recipe that is not 1, or
not a whole number, and a context length past INT_MAX less a chunk (the
engine counts positions in int). This makes one copy of a small chat file,
rewrites one of its params in place for each case and checks that `pinfer`
stops at load with the reason named (docs/MEMORY_SAFETY.md, malformed-input
coverage). Standard library only; about a second on the desktop.

    python3 tests/recipecheck.py models/smollm2-135m.pnf [--pinfer ./pinfer]
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile

U32, I32, F32 = 0, 1, 2
INT_MAX = 2**31 - 1


def params(path):
    with open(path, "rb") as f:
        h = f.read(4096)
    n, _, off = struct.unpack_from("<IIQ", h, 8 + 32 + 64)
    out = {}
    for i in range(n):
        k, _, _ = struct.unpack_from("<32sII", h, off + 40 * i)
        out[k.rstrip(b"\0").decode()] = off + 40 * i
    return out


def put(path, at, key, kind, raw):
    with open(path, "r+b") as f:
        f.seek(at)
        f.write(struct.pack("<32sI4s", key.encode(), kind, raw))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--pinfer", default="./pinfer")
    a = ap.parse_args()
    p = params(a.model)
    spare = "gen.presence"   # read only at a request, never at load
    if spare not in p or "max_seq_len" not in p:
        print("recipecheck: %s has no %s param - skipping" % (a.model, spare))
        return 0
    cases = [
        ("recipe 2", spare, "decide.recipe", U32, struct.pack("<I", 2), "decision recipe 2"),
        ("recipe 0", spare, "decide.recipe", U32, struct.pack("<I", 0), "decision recipe 0"),
        ("recipe 1.5", spare, "decide.recipe", F32, struct.pack("<f", 1.5), "is not a u32"),
        ("recipe -1", spare, "decide.recipe", I32, struct.pack("<i", -1), "is negative"),
        ("max_seq_len INT_MAX", "max_seq_len", "max_seq_len", U32,
         struct.pack("<I", INT_MAX), "invalid context"),
        ("max_seq_len UINT32_MAX", "max_seq_len", "max_seq_len", U32,
         struct.pack("<I", 2**32 - 1), "invalid context"),
    ]
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "m.pnf")
        shutil.copyfile(a.model, f)
        with open(f, "rb") as g:
            g.seek(0)
            orig = {k: (g.seek(v), g.read(40))[1] for k, v in p.items()}
        for name, slot, key, kind, raw, want in cases:
            put(f, p[slot], key, kind, raw)
            r = subprocess.run([a.pinfer, "decide", f], stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=60)
            ok = r.returncode != 0 and want in r.stderr
            if not ok:
                bad += 1
                print("FAIL %s: exit %d, stderr %r" % (name, r.returncode, r.stderr[-300:]))
            with open(f, "r+b") as g:
                g.seek(p[slot])
                g.write(orig[slot])
    print("recipecheck: %d of %d refused at load" % (len(cases) - bad, len(cases)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
