#!/usr/bin/env python3
"""mmBERT's states against transformers', without transformers.

    tests/mmbertstates.py models/mmbert-small.pnf                 # check
    tests/mmbertstates.py models/mmbert-small.pnf --write CKPT    # remake the fixture

tests/mmbert/states.bin holds transformers' fp32 last_hidden_state, rounded
to fp16, for four of the eval kit's cases (tests/mmbert/cases.json: en_5,
es_17, de_64 and ru_66, 152 positions); --write remakes it from a
checkpoint. The check runs the file on the same ids (`pinfer embed --ids
--dump`) and holds every position's cosine to the reference to a floor, and
their mean to another. The floors are the shipped file's, from its paired
measurement (README, "mmBERT-small"): they catch a forward that has gone
wrong, not a rounding. fp16 storage costs the reference about 1e-7 of
cosine. Standard library only, so it runs in `make check`.
"""
import argparse, array, ast, json, math, os, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "mmbert", "states.bin")
CASES = ("en_5", "es_17", "de_64", "ru_66")
H = 384


def load_npy(path):
    with open(path, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise SystemExit("%s: not .npy" % path)
        major = f.read(2)[0]
        hl = struct.unpack("<H" if major == 1 else "<I", f.read(2 if major == 1 else 4))[0]
        hdr = ast.literal_eval(f.read(hl).decode("latin1"))
        if hdr["descr"] != "<f4" or hdr["fortran_order"]:
            raise SystemExit("%s: %s" % (path, hdr))
        a = array.array("f")
        a.frombytes(f.read())
    return a, hdr["shape"]


def pinfer_states(exe, model, ids):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "s.npy")
        r = subprocess.run([exe, "embed", model, "--ids", ",".join(map(str, ids)), "--dump", out,
                            "-c", str(max(len(ids), 16))], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("pinfer embed --dump: %s" % r.stderr.strip()[-300:])
        a, shape = load_npy(out)
    if tuple(shape) != (len(ids), H):
        raise SystemExit("states are %s, not %s" % (shape, (len(ids), H)))
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--pinfer", default=os.path.join(HERE, "..", "pinfer"))
    ap.add_argument("--write", metavar="CKPT")
    # the shipped file (f32 body, q8_0 table, fp16 K/V) reads min 0.997381,
    # mean 0.999970 (0.996516 and 0.999964 on fp32 K/V); the all-q8_0 build, which its nll refused, 0.841784 and
    # 0.997423 and fails both (README, "mmBERT-small")
    ap.add_argument("--min", type=float, default=0.99, help="every position's cosine")
    ap.add_argument("--mean", type=float, default=0.9995, help="the mean cosine")
    args = ap.parse_args()
    cases = json.load(open(os.path.join(HERE, "mmbert", "cases.json")))["cases"]
    if args.write:
        import numpy as np, torch
        from transformers import AutoModel
        m = AutoModel.from_pretrained(args.write, attn_implementation="eager",
                                      dtype=torch.float32).eval()
        with torch.no_grad():
            ref = [m(input_ids=torch.tensor([cases[c]["ids"]])).last_hidden_state[0].numpy()
                   for c in CASES]
        np.concatenate(ref).astype("<f2").tofile(FIXTURE)
        print("wrote %s: %d positions" % (FIXTURE, sum(len(r) for r in ref)))
    raw = open(FIXTURE, "rb").read()
    ref = struct.unpack("<%de" % (len(raw) // 2), raw)
    at, worst, total, n = 0, 1.0, 0.0, 0
    for c in CASES:
        ids = cases[c]["ids"]
        got = pinfer_states(args.pinfer, args.model, ids)
        lo = 1.0
        for t in range(len(ids)):
            a = got[t * H:(t + 1) * H]
            b = ref[(at + t) * H:(at + t + 1) * H]
            dot = sum(x * y for x, y in zip(a, b))
            cos = dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) + 1e-30)
            lo = min(lo, cos); total += cos; n += 1
        worst = min(worst, lo)
        at += len(ids)
        print("%-6s %3d positions  min cos %.6f" % (c, len(ids), lo))
    if at * H != len(ref):
        raise SystemExit("%s holds %d values for %d positions" % (FIXTURE, len(ref), at))
    ok = worst >= args.min and total / n >= args.mean
    print("%d positions: min cos %.6f (floor %.3f), mean %.6f (floor %.4f): %s"
          % (n, worst, args.min, total / n, args.mean, "ok" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
