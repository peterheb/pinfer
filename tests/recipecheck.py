#!/usr/bin/env python3
"""A decision file's decide.* params and head, and a file's max_seq_len,
refused at load.

pn_model_load reads all of them before any kernel runs: a recipe that is not
1 or 2, or not a whole number; a recipe-2 file with no marks or pointer head,
or with marks outside the vocabulary, a head of the wrong shape or a
temperature that is no positive number; and a context length past INT_MAX
less a chunk (the engine counts positions in int). This makes one copy of a
small chat file, rewrites one of its params in place for each case and checks
that `pinfer` stops at load with the reason named (docs/MEMORY_SAFETY.md,
malformed-input coverage). With --marked, a recipe-2 file is checked the same
way through a sparse copy of it: its tables written, its payload a hole the
loader never reads, since every case stops before a weight is touched.
Standard library only; about a second on the desktop.

    python3 tests/recipecheck.py models/smollm2-135m.pnf [--marked models/k2-type-0.9b.pnf]
        [--pinfer ./pinfer]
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
DESC = 120   # pn_tensor_desc: name[64], type, n_dims, dims[4], offset, nbytes


def tables(path):
    """{param key: offset}, {tensor name: offset}, and the header's
    data_off, meta_off, meta_size (core/pnf.h)."""
    with open(path, "rb") as f:
        h = f.read(256)
        n, nt, poff, toff, _, _, data_off = struct.unpack_from("<IIQQQQQ", h, 8 + 32 + 64)
        meta_off, meta_size = struct.unpack_from("<QQ", h, 8 + 32 + 64 + 48 + 8 + 32)
        f.seek(poff)
        praw = f.read(40 * n)
        f.seek(toff)
        traw = f.read(DESC * nt)
    ps = {struct.unpack_from("<32s", praw, 40 * i)[0].rstrip(b"\0").decode(): poff + 40 * i
          for i in range(n)}
    ts = {struct.unpack_from("<64s", traw, DESC * i)[0].rstrip(b"\0").decode(): toff + DESC * i
          for i in range(nt)}
    return ps, ts, data_off, meta_off, meta_size


def put(path, at, key, kind, raw):
    with open(path, "r+b") as f:
        f.seek(at)
        f.write(struct.pack("<32sI4s", key.encode(), kind, raw))


def sparse_copy(src, dst):
    """Everything but the tensor payload, at its own offsets, in a file of
    the original's size."""
    _, _, data_off, meta_off, meta_size = tables(src)
    size = os.path.getsize(src)
    with open(src, "rb") as f, open(dst, "wb") as g:
        g.write(f.read(data_off))
        if meta_size and meta_off >= data_off:
            f.seek(meta_off)
            g.seek(meta_off)
            g.write(f.read(meta_size))
        g.truncate(size)


def run(pinfer, f):
    return subprocess.run([pinfer, "decide", f, "--no-warm"], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=60)


def cases_on(path, pinfer, cases, label):
    """Each case: (name, slot, bytes to write there, wanted stderr text),
    every one restored before the next."""
    bad = 0
    for name, at, raw, want in cases:
        with open(path, "r+b") as g:
            g.seek(at)
            orig = g.read(len(raw))
            g.seek(at)
            g.write(raw)
        r = run(pinfer, path)
        if not (r.returncode != 0 and want in r.stderr):
            bad += 1
            print("FAIL %s %s: exit %d, stderr %r" % (label, name, r.returncode, r.stderr[-300:]))
        with open(path, "r+b") as g:
            g.seek(at)
            g.write(orig)
    return bad


def param(key, kind, raw):
    return struct.pack("<32sI4s", key.encode(), kind, raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--marked", help="a recipe-2 decision file (K2-Type)")
    ap.add_argument("--pinfer", default="./pinfer")
    a = ap.parse_args()
    p, _, _, _, _ = tables(a.model)
    spare = "gen.presence"   # read only at a request, never at load
    if spare not in p or "max_seq_len" not in p:
        print("recipecheck: %s has no %s param - skipping" % (a.model, spare))
        return 0
    u = lambda v: struct.pack("<I", v)
    cases = [
        ("recipe 3", p[spare], param("decide.recipe", U32, u(3)), "decision recipe 3"),
        ("recipe 0", p[spare], param("decide.recipe", U32, u(0)), "decision recipe 0"),
        ("recipe 1.5", p[spare], param("decide.recipe", F32, struct.pack("<f", 1.5)), "is not a u32"),
        ("recipe -1", p[spare], param("decide.recipe", I32, struct.pack("<i", -1)), "is negative"),
        # recipe 2 on a file with no marks and no head
        ("recipe 2, no marks", p[spare], param("decide.recipe", U32, u(2)), "decide.mark.state"),
        ("max_seq_len INT_MAX", p["max_seq_len"], param("max_seq_len", U32, u(INT_MAX)), "invalid context"),
        ("max_seq_len UINT32_MAX", p["max_seq_len"], param("max_seq_len", U32, u(2**32 - 1)),
         "invalid context"),
    ]
    total = len(cases)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "m.pnf")
        shutil.copyfile(a.model, f)
        bad = cases_on(f, a.pinfer, cases, "")
        if a.marked:
            k = os.path.join(d, "k.pnf")
            sparse_copy(a.marked, k)
            r = run(a.pinfer, k)
            if r.returncode != 0:
                print("FAIL the sparse copy of %s does not load: %r" % (a.marked, r.stderr[-300:]))
                return 1
            kp, kt, _, _, _ = tables(k)
            f32 = lambda v: struct.pack("<f", v)
            name = lambda s: struct.pack("<64s", s.encode())
            mc = [
                ("mark past the vocabulary", kp["decide.mark.q"], param("decide.mark.q", U32, u(64256)),
                 "outside the vocabulary"),
                ("two marks one token", kp["decide.mark.opt"], param("decide.mark.opt", U32, u(64151)),
                 "are the same token"),
                ("head_dim 128", kp["decide.head_dim"], param("decide.head_dim", U32, u(128)),
                 "tensor 'decide.q' is [256,1536], expected [128,1536]"),
                ("head_dim 0", kp["decide.head_dim"], param("decide.head_dim", U32, u(0)), "decide.head_dim 0"),
                ("temperature 0", kp["decide.temperature"], param("decide.temperature", F32, f32(0.0)),
                 "decide.temperature must be"),
                ("temperature NaN", kp["decide.temperature"],
                 param("decide.temperature", F32, struct.pack("<I", 0x7fc00000)), "decide.temperature' is not finite"),
                ("norm_eps -1", kp["decide.norm_eps"], param("decide.norm_eps", F32, f32(-1.0)),
                 "decide.norm_eps must be"),
                ("opt_tokens 0", kp["decide.opt_tokens"], param("decide.opt_tokens", U32, u(0)),
                 "decide.opt_tokens 0"),
                ("max_state = context", kp["decide.max_state"], param("decide.max_state", U32, u(8192)),
                 "decide.max_state 8192"),
                ("no mark", kp["decide.mark.decide"], param("decide.mark.decidX", U32, u(64154)),
                 "decide.mark.decide"),
                ("no bos", kp["tok.bos"], param("tok.boX", I32, struct.pack("<i", 0)), "needs tok.bos"),
                ("no k bias", kt["decide.k_b"], name("decide.k_X"), "missing tensor 'decide.k_b'"),
                ("no norm", kt["decide.norm"], name("decide.nrm"), "missing tensor 'decide.norm'"),
                ("q is k", kt["decide.q"], name("decide.qq"), "missing tensor 'decide.q'"),
                # recipe 1 reads the lm_head this file leaves out
                ("recipe 1 without its head", kp["decide.recipe"], param("decide.recipe", U32, u(1)),
                 "missing tensor 'lm_head'"),
            ]
            bad += cases_on(k, a.pinfer, mc, "marked")
            total += len(mc)
    print("recipecheck: %d of %d refused at load" % (total - bad, total))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
