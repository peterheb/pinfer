#!/usr/bin/env python3
"""A decision file's decide.* params, head and calibration, and a file's
max_seq_len and tok.ignore_merges, refused at load.

pn_model_load reads all of them before any kernel runs: a recipe that is not
1 to 3, or not a whole number; a recipe-2 file with no marks or pointer head,
or with marks outside the vocabulary, a head of the wrong shape or a
temperature that is no positive number; a recipe-3 file whose set size,
codes or picture cap are out of range, or whose decide.calibration is
missing or malformed; a context length past INT_MAX
less a chunk (the engine counts positions in int); and an ignore_merges that
is no flag, or is set on Gemma's character-level BPE. This makes one copy of a
small chat file, rewrites one of its params in place for each case and checks
that `pinfer` stops at load with the reason named (docs/MEMORY_SAFETY.md,
malformed-input coverage). With --marked, a recipe-2 file is checked the same
way through a sparse copy of it: its tables written, its payload a hole the
loader never reads, since every case stops before a weight is touched.
With --cohere, North-Micro-Vision's file the same way: its DeepStack params
(image.deep, v.deep<k>.after), its mrope sections, its layer kinds, window
and heads, and a DeepStack merger's tensor. With --lfm3vl, LFM3-VL-2B's: the
tower it names, its key/value heads, its layer kinds and convolution, its
frames, activation and merger epsilon, and its tensors' names, shapes and
types. With --aion, Aion's: its layer kinds, its window, the sliding layers'
theta and rope_scale_full_only, which must be a flag and must have a scaling
to keep off the sliding layers, and a pre-tokenizer and chat template past
the last this build knows. With --lfm2moe, LFM2.5-8B-A1B's: its expert
count, width and dense layers out of range or missing, a routing it cannot
run (top 0, 17, more than its experts, a NaN scale), widths that do not
match its tensors, and a router bias and an expert bank missing. With --set, d1-2B's: its set size, codes and picture cap, and its
calibration (the decide.calibration metadata, rewritten in place to the same
length): missing, truncated, a NaN, 1e999, a table of 65 knots, knots out of
order, per-bucket temperatures (docs/MEMORY_SAFETY.md's malformed-input
cases; tests/decidecheck.c takes pn_decide_calibration through 40 more).
With --ocr, Xiaomi-OCR-0's: its tasks (the ocr.tasks metadata, rewritten in
place to the same length) truncated, not a list, empty, seventeen long, and
with a task missing its prompt, a key twice, a key or an out that is no name,
a number for a newer key, a bad id, an id twice or one a task left out has, a
slot its prompt has no place for, an empty prompt where it has a slot, an
empty bare prompt, a bare prompt and no slot, an escape in a label, beside a
newer out too, a label too long and one nested; a task that sends the
picture alone, its prompt empty, in a file that also asks such a picture its
image.prompt, and LightOnOCR-3's tasks as the converter writes them
(tools/pinfer_tools/gendefaults.py) refused beside that image.prompt and
taken with it renamed away, pinfer info then listing them. A task with a
newer key, input, out or slot is taken the other way: left out with a line
at load, pinfer info listing the rest and --task finding it gone. Left out,
a page task of the picture alone loads beside image.prompt, and with every
task left out the file loads with none. OvisOCR3's are
longer than Xiaomi's, so they cannot be written in its place; check-ocr loads
them from their own file. The small chat file is also refused tasks of its
own, since it takes no images (tests/ocrcheck.c takes pn_ocr_parse through
the rest). With --encoder, an mmBERT file with token heads
(docs/token-classification.md; tests/mmbertheads.py makes one): a head
count of 0, 9 or more than its tensors, a trunk epsilon that is 0 or NaN, a
trunk or head tensor missing, a head of the wrong width or type, a bias of
the wrong length, and the encoder flag cleared. Standard library only;
about a second on the desktop.

    python3 tests/recipecheck.py models/smollm2-135m.pnf [--marked models/k2-type-0.9b.pnf]
        [--cohere models/north-micro-vision.pnf] [--lfm3vl models/lfm3-vl-2b.pnf]
        [--aion models/aion-1.0-instruct-2.3b.pnf] [--lfm2moe models/lfm2.5-8b-a1b.pnf] [--set models/d1-2b.pnf] [--ocr models/xiaomi-ocr-0.pnf] [--encoder heads.pnf]
        [--pinfer ./pinfer]
"""
import argparse
import contextlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from pinfer_tools import tokblob  # noqa: E402

NEXT_CHAT = max(tokblob.CHAT_NAMES) + 1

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


def meta_value(path, key):
    """The file offset and length of metadata `key`'s value (pnf.meta_blob:
    key\\0value\\0 pairs), or None."""
    _, _, _, meta_off, meta_size = tables(path)
    with open(path, "rb") as f:
        f.seek(meta_off)
        blob = f.read(meta_size)
    at = 0
    while at < len(blob):
        kz = blob.index(b"\0", at)
        vz = blob.index(b"\0", kz + 1)
        if blob[at:kz] == key.encode():
            return meta_off + kz + 1, vz - kz - 1
        at = vz + 1
    return None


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


def run(pinfer, f, cmd=("decide",)):
    """`decide` stops a decision file after its load; `tokenize F x` loads
    any file whole - the arch's bind and the vision tower's - and reads no
    weight."""
    argv = [pinfer, cmd[0], f, *cmd[1:], "--no-warm"]
    return subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=60)


@contextlib.contextmanager
def written(path, writes):
    """The file with [(slot, bytes), ...] written over it, and its own bytes
    put back after."""
    origs = []
    with open(path, "r+b") as g:
        for at, raw in writes:
            g.seek(at)
            origs.append((at, g.read(len(raw))))
            g.seek(at)
            g.write(raw)
    try:
        yield
    finally:
        with open(path, "r+b") as g:
            for at, raw in reversed(origs):
                g.seek(at)
                g.write(raw)


def cases_on(path, pinfer, cases, label, cmd=("decide",)):
    """Each case: (name, slot, bytes to write there, wanted stderr text), or
    (name, [(slot, bytes), ...], wanted) for one that writes several; every
    one restored before the next."""
    bad = 0
    for case in cases:
        name, want = case[0], case[-1]
        writes = case[1] if len(case) == 3 else [(case[1], case[2])]
        with written(path, writes):
            r = run(pinfer, path, cmd)
        if not (r.returncode != 0 and want in r.stderr):
            bad += 1
            print("FAIL %s %s: exit %d, stderr %r" % (label, name, r.returncode, r.stderr[-300:]))
    return bad


def taken_on(path, pinfer, name, writes, lines, cmd=("info",), errs=(), gone=()):
    """The other side of cases_on: with [(slot, bytes), ...] written, the
    file loads, `cmd` exits 0, its stdout has each of `lines` whole and no
    line that starts with one of `gone`, and its stderr has each of `errs`.
    0 if so, else 1 and a FAIL line."""
    with written(path, writes):
        r = run(pinfer, path, cmd)
    out = r.stdout.splitlines()
    missing = [s for s in lines if s not in out] + [s for s in errs if s not in r.stderr]
    there = [s for s in gone if any(line.startswith(s) for line in out)]
    if r.returncode == 0 and not missing and not there:
        return 0
    print("FAIL taken %s: exit %d, missing %r, there %r, stderr %r"
          % (name, r.returncode, missing, there, r.stderr[-300:]))
    return 1


def param(key, kind, raw):
    return struct.pack("<32sI4s", key.encode(), kind, raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--marked", help="a recipe-2 decision file (K2-Type)")
    ap.add_argument("--cohere", help="North-Micro-Vision's file, tower and all")
    ap.add_argument("--lfm3vl", help="LFM3-VL-2B's file, tower and all")
    ap.add_argument("--aion", help="Aion's file: sliding and full layers, yarn on the full")
    ap.add_argument("--lfm2moe", help="LFM2.5-8B-A1B's file: experts after dense layers")
    ap.add_argument("--set", help="a recipe-3 decision file (d1-2B)")
    ap.add_argument("--ocr", help="an OCR file with tasks (Xiaomi-OCR-0)")
    ap.add_argument("--encoder", help="an mmBERT file with token heads, a span (7) and a "
                                      "relation (6) after the trunk")
    ap.add_argument("--pinfer", default="./pinfer")
    a = ap.parse_args()
    p, _, _, _, _ = tables(a.model)
    spare = "gen.presence"   # read only at a request, never at load
    if spare not in p or "max_seq_len" not in p:
        print("recipecheck: %s has no %s param - skipping" % (a.model, spare))
        return 0
    u = lambda v: struct.pack("<I", v)
    cases = [
        ("recipe 4", p[spare], param("decide.recipe", U32, u(4)), "decision recipe 4"),
        # recipe 3 on a file with no set size, codes, cap or calibration
        ("recipe 3, no set", p[spare], param("decide.recipe", U32, u(3)), "missing param 'decide.set_size'"),
        ("recipe 0", p[spare], param("decide.recipe", U32, u(0)), "decision recipe 0"),
        ("recipe 1.5", p[spare], param("decide.recipe", F32, struct.pack("<f", 1.5)), "is not a u32"),
        ("recipe -1", p[spare], param("decide.recipe", I32, struct.pack("<i", -1)), "is negative"),
        # recipe 2 on a file with no marks and no head
        ("recipe 2, no marks", p[spare], param("decide.recipe", U32, u(2)), "decide.mark.state"),
        ("max_seq_len INT_MAX", p["max_seq_len"], param("max_seq_len", U32, u(INT_MAX)), "invalid context"),
        ("max_seq_len UINT32_MAX", p["max_seq_len"], param("max_seq_len", U32, u(2**32 - 1)),
         "invalid context"),
        ("ignore_merges 2", p[spare], param("tok.ignore_merges", U32, u(2)),
         "tok.ignore_merges is 2"),
        ("ignore_merges on Gemma's BPE", [(p[spare], param("tok.ignore_merges", U32, u(1))),
                                          (p["tok.pretok"], param("tok.pretok", U32, u(8)))],
         "ignore_merges on a character-level"),
    ]
    # a metadata key of the same length renamed, so a text file carries tasks
    cv = meta_value(a.model, "converted")
    if cv:
        cases.append(("tasks in a text file", cv[0] - len("converted") - 1, b"ocr.tasks",
                      "ocr.tasks in a file that takes no images"))
    total = len(cases)
    taken = taken_bad = 0   # the cases that must load, which taken_on runs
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
        if a.cohere:
            n = os.path.join(d, "n.pnf")
            sparse_copy(a.cohere, n)
            tok = ("tokenize", "x")
            r = run(a.pinfer, n, tok)
            if r.returncode != 0:
                print("FAIL the sparse copy of %s does not load: %r" % (a.cohere, r.stderr[-300:]))
                return 1
            cp, ct, _, _, _ = tables(n)
            name = lambda s: struct.pack("<64s", s.encode())
            nc = [
                ("image.deep 4, no fourth merger", cp["image.deep"], param("image.deep", U32, u(4)),
                 "v.deep3.after"),
                ("image.deep = n_layers", cp["image.deep"], param("image.deep", U32, u(28)),
                 "28 DeepStack sets for a 28-layer model"),
                ("image.deep 9", cp["image.deep"], param("image.deep", U32, u(9)),
                 "9 DeepStack mergers, this build holds 8"),
                ("image.deep, no image tokens", cp["image.pad"], param("image.paX", U32, u(0)),
                 "with no image tokens"),
                ("deep mergers out of order", cp["v.deep1.after"], param("v.deep1.after", U32, u(8)),
                 "DeepStack merger 1 reads after block 8 of 27, out of order"),
                ("deep merger past the tower", cp["v.deep2.after"], param("v.deep2.after", U32, u(27)),
                 "DeepStack merger 2 reads after block 27 of 27"),
                ("mrope in contiguous sections", cp["rope_mrope_interleaved"],
                 param("rope_mrope_interleaveX", U32, u(1)),
                 "mrope in contiguous sections is not a layout this build knows"),
                ("mrope sections short", cp["rope_mrope_h"], param("rope_mrope_h", U32, u(19)),
                 "mrope sections 24+19+20 do not cover the 64 frequencies"),
                ("mrope sections long", [(cp["rope_mrope_h"], param("rope_mrope_h", U32, u(25))),
                                         (cp["rope_mrope_w"], param("rope_mrope_w", U32, u(25)))],
                 "mrope sections 24+25+25 do not cover the 64 frequencies"),
                ("a layer of kind 2", cp["l3.kind"], param("l3.kind", U32, u(2)),
                 "layer 3 has kind 2, cohere knows 0 (full) and 1 (sliding)"),
                ("sliding_window 0", cp["sliding_window"], param("sliding_window", U32, u(0)),
                 "sliding_window is zero"),
                ("16 heads over 3", cp["n_kv_heads"], param("n_kv_heads", U32, u(3)),
                 "invalid attention or MLP geometry"),
                ("head_dim 64", cp["head_dim"], param("head_dim", U32, u(64)),
                 "mrope sections 24+20+20 do not cover the 32 frequencies"),
                ("8 heads", cp["n_heads"], param("n_heads", U32, u(8)),
                 "tensor 'l0.wq' is [2048,2048], expected [1024,2048]"),
                ("no DeepStack norm", ct["v.deep1.ln"], name("v.deep1.lX"),
                 "missing tensor 'v.deep1.ln'"),
            ]
            bad += cases_on(n, a.pinfer, nc, "cohere", tok)
            total += len(nc)
        if a.aion:
            n = os.path.join(d, "a.pnf")
            sparse_copy(a.aion, n)
            tok = ("tokenize", "x")
            r = run(a.pinfer, n, tok)
            if r.returncode != 0:
                print("FAIL the sparse copy of %s does not load: %r" % (a.aion, r.stderr[-300:]))
                return 1
            ap_, _, _, _, _ = tables(n)
            ac = [
                ("a layer of kind 2", ap_["l5.kind"], param("l5.kind", U32, u(2)),
                 "layer 5 has kind 2, llama knows 0 (full) and 1 (sliding)"),
                ("no kind for the last layer", ap_["l27.kind"], param("l27.kinX", U32, u(1)),
                 "missing param 'l27.kind'"),
                ("sliding_window 0", ap_["sliding_window"], param("sliding_window", U32, u(0)),
                 "sliding_window is zero"),
                ("no sliding theta", ap_["rope_theta_sliding"],
                 param("rope_theta_slidinX", F32, struct.pack("<f", 32000.0)),
                 "missing param 'rope_theta_sliding'"),
                ("rope_scale_full_only 2", ap_["rope_scale_full_only"],
                 param("rope_scale_full_only", U32, u(2)),
                 "rope_scale_full_only is 2, and it is 0 or 1"),
                ("full_only with no scaling", ap_["rope_scale"], param("rope_scalX", U32, u(3)),
                 "rope_scale_full_only with no rope_scale to keep off the sliding layers"),
                ("pre-tokenizer 12", ap_["tok.pretok"], param("tok.pretok", U32, u(12)),
                 "unknown pre-tokenizer flavour 12"),
                # the first id past the last template tokblob.py knows, so a
                # new template moves the edge instead of turning the case valid
                ("chat template %d" % NEXT_CHAT, ap_["tok.chat"], param("tok.chat", U32, u(NEXT_CHAT)),
                 "unknown chat template %d" % NEXT_CHAT),
            ]
            bad += cases_on(n, a.pinfer, ac, "aion", tok)
            total += len(ac)
        if a.lfm2moe:
            n = os.path.join(d, "m.pnf")
            sparse_copy(a.lfm2moe, n)
            tok = ("tokenize", "x")
            r = run(a.pinfer, n, tok)
            if r.returncode != 0:
                print("FAIL the sparse copy of %s does not load: %r" % (a.lfm2moe, r.stderr[-300:]))
                return 1
            mp, mt, _, _, _ = tables(n)
            name = lambda s: struct.pack("<64s", s.encode())
            mix = "not a mixture this build runs"
            route = "not a routing this build runs"
            mc = [
                ("no experts", mp["n_experts"], param("n_experts", U32, u(0)),
                 "missing tensor 'l2.w_gate'"),
                ("513 experts", mp["n_experts"], param("n_experts", U32, u(513)),
                 "513 experts of width 1792 after 2 dense layers: " + mix),
                ("expert_dim 0", mp["expert_dim"], param("expert_dim", U32, u(0)),
                 "32 experts of width 0 after 2 dense layers: " + mix),
                ("25 dense layers of 24", mp["dense_layers"], param("dense_layers", U32, u(25)),
                 "32 experts of width 1792 after 25 dense layers: " + mix),
                ("no dense_layers", mp["dense_layers"], param("dense_layerX", U32, u(2)),
                 "missing param 'dense_layers'"),
                ("expert gate+up rows past u32", mp["expert_dim"],
                 param("expert_dim", U32, u(2**31)), "expert gate+up"),
                ("top 0", mp["top_k"], param("top_k", U32, u(0)), route),
                ("top 33 of 32", mp["top_k"], param("top_k", U32, u(33)), route),
                ("top 17", mp["top_k"], param("top_k", U32, u(17)), route),
                ("routed_scale NaN", mp["routed_scale"],
                 param("routed_scale", F32, struct.pack("<f", float("nan"))),
                 "parameter 'routed_scale' is not finite"),
                ("one expert too wide", mp["expert_dim"], param("expert_dim", U32, u(2048)),
                 "tensor 'l2.exp_gu' is [114688,2048], expected [131072,2048]"),
                ("31 experts", mp["n_experts"], param("n_experts", U32, u(31)),
                 "tensor 'l2.router' is [32,2048], expected [31,2048]"),
                ("no router bias", mt["l7.router_bias"], name("l7.router_biaX"),
                 "missing tensor 'l7.router_bias'"),
                ("no experts' down rows", mt["l23.exp_down"], name("l23.exp_dowX"),
                 "missing tensor 'l23.exp_down'"),
            ]
            bad += cases_on(n, a.pinfer, mc, "lfm2moe", tok)
            total += len(mc)
        if a.lfm3vl:
            v = os.path.join(d, "v.pnf")
            sparse_copy(a.lfm3vl, v)
            tok = ("tokenize", "x")
            r = run(a.pinfer, v, tok)
            if r.returncode != 0:
                print("FAIL the sparse copy of %s does not load: %r" % (a.lfm3vl, r.stderr[-300:]))
                return 1
            vp, vt, _, _, _ = tables(v)
            name = lambda s: struct.pack("<64s", s.encode())
            # a descriptor's type at +64, dims[0] at +72 and nbytes at +112,
            # each rewritten so the payload still matches it (pn_pnf_validate)
            desc = lambda t, off, fmt, *x: (vt[t] + off, struct.pack(fmt, *x))
            lc = [
                ("v.tower 2", vp["v.tower"], param("v.tower", U32, u(2)),
                 "vision tower 2, and the lfm2 arch has 2"),
                ("16 heads over 3", vp["v.n_kv_heads"], param("v.n_kv_heads", U32, u(3)),
                 "16 vision heads over 3 key/value heads"),
                ("16 heads over 0", vp["v.n_kv_heads"], param("v.n_kv_heads", U32, u(0)),
                 "16 vision heads over 0 key/value heads"),
                ("16 heads over 16", vp["v.n_kv_heads"], param("v.n_kv_heads", U32, u(16)),
                 "tensor 'v.l2.k' is [512,1024], expected [1024,1024]"),
                ("a layer of kind 1", vp["v.l2.kind"], param("v.l2.kind", U32, u(1)),
                 "vision layer 2 has kind 1"),
                ("no kind for the last layer", vp["v.l13.kind"], param("v.l13.kinX", U32, u(2)),
                 "missing param 'v.l13.kind'"),
                ("an even convolution", vp["v.conv_kernel"], param("v.conv_kernel", U32, u(4)),
                 "a 4 x 4 vision convolution"),
                ("a 17 x 17 convolution", vp["v.conv_kernel"], param("v.conv_kernel", U32, u(17)),
                 "a 17 x 17 vision convolution"),
                ("a 5 x 5 convolution of 3 x 3 taps", vp["v.conv_kernel"],
                 param("v.conv_kernel", U32, u(5)),
                 "tensor 'v.l0.conv_w' is [9,1024], expected [25,1024]"),
                ("one frame", vp["v.frames"], param("v.frames", U32, u(1)),
                 "tensor 'v.patch' is [1024,1536], expected [1024,768]"),
                ("no frames", vp["v.frames"], param("v.frames", U32, u(0)),
                 "invalid vision patch, merge, frame or rope geometry"),
                ("a GELU MLP", vp["v.act"], param("v.act", U32, u(0)),
                 "LFM3-VL's vision MLP is SwiGLU (v.act 2); v.act says 0"),
                ("activation 3", vp["v.act"], param("v.act", U32, u(3)),
                 "invalid vision geometry, epsilon, activation or token budget"),
                ("merger epsilon 0", vp["v.merge_eps"], param("v.merge_eps", F32, struct.pack("<f", 0.0)),
                 "the vision merger's epsilon is 0"),
                ("merger epsilon NaN", vp["v.merge_eps"],
                 param("v.merge_eps", F32, struct.pack("<I", 0x7fc00000)),
                 "parameter 'v.merge_eps' is not finite"),
                ("no taps", vt["v.l0.conv_w"], name("v.l0.conv_X"), "missing tensor 'v.l0.conv_w'"),
                ("no conv output", vt["v.l13.conv_out"], name("v.l13.conv_ouX"),
                 "missing tensor 'v.l13.conv_out'"),
                ("no key norm", vt["v.l12.k_norm"], name("v.l12.k_norX"), "missing tensor 'v.l12.k_norm'"),
                ("a 32-wide q norm", [desc("v.l2.q_norm", 72, "<Q", 32), desc("v.l2.q_norm", 112, "<Q", 128)],
                 "tensor 'v.l2.q_norm' is [1,32], expected [1,64]"),
                ("taps at q8_0", [desc("v.l0.conv_w", 64, "<I", 2),
                                  desc("v.l0.conv_w", 112, "<Q", 9 * 1024 // 32 * 34)],
                 "tensor 'v.l0.conv_w' must be f32"),
            ]
            bad += cases_on(v, a.pinfer, lc, "lfm3vl", tok)
            total += len(lc)
        if a.encoder:
            v = os.path.join(d, "enc.pnf")
            sparse_copy(a.encoder, v)
            tok = ("tokenize", "x")
            r = run(a.pinfer, v, tok)
            if r.returncode != 0:
                print("FAIL the sparse copy of %s does not load: %r" % (a.encoder, r.stderr[-300:]))
                return 1
            vp, vt, _, _, _ = tables(v)
            name = lambda s: struct.pack("<64s", s.encode())
            # type at +64, dims[0] at +72, dims[1] at +80, nbytes at +112
            desc = lambda t, off, fmt, *x: (vt[t] + off, struct.pack(fmt, *x))
            ec = [
                ("no heads", vp["tc.n_heads"], param("tc.n_heads", U32, u(0)),
                 "tc.n_heads 0 is not in 1..8"),
                ("nine heads", vp["tc.n_heads"], param("tc.n_heads", U32, u(9)),
                 "tc.n_heads 9 is not in 1..8"),
                ("a head with no tensors", vp["tc.n_heads"], param("tc.n_heads", U32, u(3)),
                 "missing tensor 'tc.h2.w'"),
                ("trunk epsilon 0", vp["tc.eps"], param("tc.eps", F32, struct.pack("<f", 0.0)),
                 "tc.eps must be finite and positive"),
                ("trunk epsilon NaN", vp["tc.eps"], param("tc.eps", F32, struct.pack("<I", 0x7fc00000)),
                 "parameter 'tc.eps' is not finite"),
                ("no trunk dense", vt["tc.dense"], name("tc.densX"), "missing tensor 'tc.dense'"),
                ("no trunk norm", vt["tc.norm"], name("tc.norX"), "missing tensor 'tc.norm'"),
                ("a head 192 wide", [desc("tc.h1.w", 72, "<Q", 12), desc("tc.h1.w", 80, "<Q", 192)],
                 "tensor 'tc.h1.w' is [12,192], expected [12,384]"),
                ("a head at q8_0", [desc("tc.h0.w", 64, "<I", 2),
                                    desc("tc.h0.w", 112, "<Q", 7 * 416)],  # pn_row_bytes
                 "tensor 'tc.h0.w' must be f32"),
                ("a bias of 6 for 7 labels", [desc("tc.h0.b", 72, "<Q", 6), desc("tc.h0.b", 112, "<Q", 24)],
                 "tensor 'tc.h0.b' is [1,6], expected [1,7]"),
                ("not an encoder", vp["bidirectional"], param("bidirectional", U32, u(0)),
                 "a ModernBERT file is an encoder"),
            ]
            bad += cases_on(v, a.pinfer, ec, "encoder", tok)
            total += len(ec)
        if a.set:
            e = os.path.join(d, "e.pnf")
            sparse_copy(a.set, e)
            r = run(a.pinfer, e)
            if r.returncode != 0:
                print("FAIL the sparse copy of %s does not load: %r" % (a.set, r.stderr[-300:]))
                return 1
            ep, _, _, _, _ = tables(e)
            at, n = meta_value(e, "decide.calibration")
            key_at = at - len("decide.calibration") - 1
            with open(e, "rb") as f:
                f.seek(at)
                cal = f.read(n)
            # each the same length as the calibration it replaces, so the
            # metadata table keeps its shape; JSON reads the spaces after it
            same = lambda b: (at, b + b" " * (n - len(b)))
            dv = repr(json.loads(cal)["default"]).encode()   # the temperature as it is written
            knots = lambda m: ",".join("[%g,%g]" % (i / m, i / m) for i in range(m)).encode()
            sc = [
                ("set size 1", ep["decide.set_size"], param("decide.set_size", U32, u(1)),
                 "decide.set_size 1 is not in 2..128"),
                ("set size 129", ep["decide.set_size"], param("decide.set_size", U32, u(129)),
                 "decide.set_size 129 is not in 2..128"),
                ("codes 3", ep["decide.codes"], param("decide.codes", U32, u(3)),
                 "decide.codes 3 is neither scheme 1 nor 2"),
                ("no picture cap", ep["decide.max_pixels"], param("decide.max_pixels", U32, u(0)),
                 "decide.max_pixels is 0"),
                ("no set size", ep["decide.set_size"], param("decide.set_sizX", U32, u(16)),
                 "missing param 'decide.set_size'"),
                ("no bos", ep["tok.bos"], param("tok.boX", I32, struct.pack("<i", 0)), "needs tok.bos"),
                ("no calibration", key_at, b"decide.calibratioX", "needs decide.calibration"),
                ("calibration truncated", *same(cal[:n // 2]), "decide.calibration: invalid JSON"),
                ("calibration NaN", *same(cal.replace(dv, b"NaN".ljust(len(dv)), 1)),
                 "decide.calibration: invalid JSON"),
                ("calibration 1e999", *same(cal.replace(dv, b"1e999".ljust(len(dv)), 1)),
                 "a number too large to be finite"),
                ("a 65-knot table", *same(b'{"default":1,"temperatures":{},"tables":{"box":[' + knots(65) + b"]}}"),
                 "table \"box\" is not a list of 1 to 64 knots"),
                ("knots out of order", *same(b'{"default":1,"temperatures":{},"tables":{"box":[[0.5,0.5],[0.4,0.6]]}}'),
                 "table \"box\": knots out of order"),
                ("a temperature per bucket", *same(b'{"default":1,"temperatures":{"noul":2},"tables":{}}'),
                 "temperatures must be {}"),
            ]
            bad += cases_on(e, a.pinfer, sc, "set")
            total += len(sc)
        if a.ocr:
            x = os.path.join(d, "x.pnf")
            sparse_copy(a.ocr, x)
            tok = ("tokenize", "x")
            r = run(a.pinfer, x, tok)
            if r.returncode != 0:
                print("FAIL the sparse copy of %s does not load: %r" % (a.ocr, r.stderr[-300:]))
                return 1
            found = meta_value(x, "ocr.tasks")
            if not found:
                print("FAIL %s carries no ocr.tasks" % a.ocr)
                return 1
            at, n = found
            with open(x, "rb") as f:
                f.seek(at)
                tasks = json.loads(f.read(n))
            js = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode()

            def same(b):
                """b in the list's place, padded with the spaces JSON reads
                past; one longer would write over the next key."""
                assert len(b) <= n, "a case of %d bytes for a list of %d" % (len(b), n)
                return at, b + b" " * (n - len(b))

            def listed(edits):
                """The file's list with each {i: {key: value}} of `edits` set
                in task i, a key dropped for None, and the page task's long
                prompt cut short to leave room."""
                t = [dict(k) for k in tasks]
                t[0]["prompt"] = "Read the page."
                for i, keys in edits.items():
                    for k, v in keys.items():
                        if v is None:
                            t[i].pop(k)
                        else:
                            t[i][k] = v
                return js(t)
            edit = lambda i, **keys: same(listed({i: keys}))
            least = lambda i: {"id": "t%d" % i, "label": "T", "input": "page", "out": "text", "prompt": "p"}
            # A key or a value this build does not know is a newer pinfer's
            # task, left out below; malformed, beside one or not, is refused.
            oc = [
                ("tasks truncated", *same(js(tasks)[:n // 2]), "ocr.tasks: invalid JSON"),
                ("tasks not a list", *same(b"{}"), "ocr.tasks: not a list of 1 to 16 tasks"),
                ("no tasks", *same(b"[]"), "ocr.tasks: not a list of 1 to 16 tasks"),
                ("17 tasks", *same(js([least(i) for i in range(17)])), "ocr.tasks: not a list of 1 to 16 tasks"),
                ("a task with no prompt", *edit(2, prompt=None), "ocr.tasks: task 3 has no prompt"),
                # json.dumps writes a key once, so the second is spliced in
                ("a key twice", *same(listed({}).replace(b'"label":"Table"', b'"label":"Table","label":"Tabs"', 1)),
                 'ocr.tasks: task 3: key "label" is repeated'),
                ("a key with a capital", *edit(2, Colour="red"),
                 "ocr.tasks: task 3: a key is 1 to 23 of a-z, 0-9, _ and -"),
                ("a newer key's number", *edit(2, colour=1), "ocr.tasks: task 3: colour is not a string"),
                ("out Layout", *edit(1, out="Layout"),
                 "ocr.tasks: task 2: out is markdown, text, table, latex, json, blocks, layout or a newer name"),
                ("a newer out and an escape in its label", *edit(1, out="chart", label="Text\x1b[2J"),
                 "ocr.tasks: task 2: a label is 1 to 47 bytes and no control characters"),
                ("an id with a capital", *edit(3, id="Formula"), "ocr.tasks: task 4: an id is 1 to 23 of a-z"),
                ("one id twice", *edit(5, id="kie"), 'ocr.tasks: task 6: id "kie" is taken'),
                ("the id of a task left out", *same(listed({2: {"out": "html"}, 5: {"id": "table"}})),
                 'ocr.tasks: task 6: id "table" is taken'),
                ("a question slot and no {question}", *edit(5, prompt="What does it say?"),
                 "ocr.tasks: task 6: its prompt has no {question} for its slot"),
                ("an empty prompt and a slot", *edit(5, prompt=""),
                 "ocr.tasks: task 6: its prompt has no {question} for its slot"),
                ("an empty bare prompt", *edit(4, bare=""),
                 "ocr.tasks: task 5: a bare prompt is 1 to 8192 bytes"),
                ("a bare prompt and no slot", *edit(1, bare="Read it."),
                 "ocr.tasks: task 2: a bare prompt is for a task with a slot"),
                ("an escape in a label", *edit(1, label="Text\x1b[2J"),
                 "ocr.tasks: task 2: a label is 1 to 47 bytes and no control characters"),
                ("a label of 48", *edit(1, label="L" * 48), "ocr.tasks: task 2: a label is 1 to 47 bytes"),
                ("a label nested", *edit(1, label={"en": "Text"}), "nested deeper than 2"),
            ]
            # A task whose prompt is empty sends the picture alone, which a
            # client of serve sends as a picture and no text: in a file that
            # asks such a picture its image.prompt, the task could not be
            # sent at all (core/model.c). LightOnOCR-3's row is such a task,
            # so beside Xiaomi's image.prompt it is refused, and with the key
            # renamed away (the file then has none, as LightOnOCR-3's has
            # none) it is taken and listed.
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
            from pinfer_tools import gendefaults
            lighton = gendefaults.META["lightonocr"]["ocr.tasks"].encode()
            alone = "ocr.tasks: the document task sends the picture alone"
            oc += [
                ("the page task's prompt empty, beside image.prompt", *edit(0, prompt=""), alone),
                ("LightOnOCR-3's tasks beside image.prompt", *same(lighton), alone),
            ]
            bad += cases_on(x, a.pinfer, oc, "ocr", tok)
            total += len(oc)
            # --task finds a task left out gone, and with every one left out
            # there are none (core/cli.c, ocr_task); --dump-prompt runs nothing
            every = listed({i: {"out": "chart"} for i in range(len(tasks))})
            tc = [
                ("--task of a task left out", *edit(2, out="html"), "has no task table. Its tasks:"),
                ("--task with every task left out", *same(every), "has no OCR task this pinfer knows"),
            ]
            bad += cases_on(x, a.pinfer, tc, "ocr", ("run", "--task", "table", "--dump-prompt", "x"))
            total += len(tc)
            ip = meta_value(x, "image.prompt")
            if not ip:
                print("FAIL %s carries no image.prompt" % a.ocr)
                return 1
            key_at = ip[0] - len("image.prompt") - 1
            taken_bad += taken_on(x, a.pinfer, "LightOnOCR-3's tasks with no image.prompt",
                                  [(key_at, b"image.prompX"), same(lighton)],
                                  ["  document   Document         page -> markdown; the picture alone, no text",
                                   "  layout     Layout           page -> blocks"])
            taken += 1
            # A newer pinfer's task, well formed, is left out with a line at
            # load and the rest are kept (core/ocr.h): pinfer info lists them
            # and not it. Left out, a page task of the picture alone no
            # longer meets image.prompt, since core/model.c's rule reads the
            # tasks kept, and with every task left out the file loads with
            # none.
            left = lambda i, what: ('ocr.tasks: leaving out task "%s": %s needs a newer pinfer'
                                    % (tasks[i]["id"], what))
            row = lambda i: "  %-10s %-16s " % (tasks[i]["id"], tasks[i]["label"])   # print_tasks' line
            kept = "tasks (%d), for --task" % (len(tasks) - 1)
            for name, write, i, what in [
                    ("a newer key", edit(2, prompts=tasks[2]["prompt"]), 2, 'key "prompts"'),
                    ("a newer input", edit(1, input="everywhere"), 1, 'input "everywhere"'),
                    ("a newer out", edit(2, out="html"), 2, 'out "html"'),
                    ("a newer slot", edit(4, slot="schema"), 4, 'slot "schema"'),
                    ("a page task of the picture alone with a newer out, beside image.prompt",
                     edit(0, prompt="", out="chart"), 0, 'out "chart"')]:
                taken_bad += taken_on(x, a.pinfer, name, [write], [kept], errs=[left(i, what)], gone=[row(i)])
                taken += 1
            taken_bad += taken_on(x, a.pinfer, "every task left out", [same(every)], [],
                                  errs=[left(i, 'out "chart"') for i in range(len(tasks))], gone=["tasks ("])
            taken += 1
    print("recipecheck: %d of %d refused at load%s" % (total - bad, total,
          ", %d of %d taken" % (taken - taken_bad, taken) if taken else ""))
    return 1 if bad or taken_bad else 0


if __name__ == "__main__":
    sys.exit(main())
