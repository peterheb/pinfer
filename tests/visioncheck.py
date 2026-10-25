"""The text half of image input against transformers, with no encoder in the
way.

    python3 tests/visioncheck.py ./pinfer REFDIR [model.pnf ...]

REFDIR is what tests/visionref.py wrote: the images as PPM, the vision
tower's own output for each (emb/), and transformers' answers (cases.json).
pinfer reads the rows through PN_IMAGE_EMBEDS, so what is compared is
everything after the encoder - the template's placeholder, its widening to
one pad per row, the rows going in at the pads, and the (t, h, w) positions
an image and the text after it get - and nothing before it.

Per case and per file:

  - the prompt: pinfer's widened ids are transformers' processor's, id for
    id;
  - the logits at every position from the first image token on, the text
    after the image held more tightly than the pads: for a float32 file,
    each of transformers' top-5 log-probabilities within TOL_LP, and the
    best token the same wherever transformers' own top two are more than
    TIE apart; for a quantized file, after the image, the mean gap on
    transformers' best token and how often a clear best differs;
  - a greedy continuation, 24 tokens or to the stop, with the file's
    presence and repeat penalties off: text for text for a float32 file,
    printed for a quantized one.

Then, once per run, the first case's dump made malformed eight ways - the
magic, the version, a count that is not the grid, the width, the number of
DeepStack sets, rows cut short, DeepStack rows cut short, and a count of four
billion rows in a file of a few hundred - each of which pinfer has to refuse
with its reason before it allocates (core/image.c, read_dump;
docs/MEMORY_SAFETY.md).

A float32 file of the same checkpoint is the strict comparison: transformers
ran in float32 with TF32 off, so the gap is pinfer's fp16 KV cache and the
order of its additions. A quantized file is checked more loosely, because
there the gap is mostly the quantization, but it is the file people run.

Standard library only.
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

# A float32 file: on transformers' top 5 at every position after the image,
# and a swap of the best token only where transformers' own top two are this
# close; at the pads themselves, the top 5 more loosely. Measured
# (2026-10-14, avx2, six cases): qwen3.5-0.8b 0.008-0.014 everywhere;
# qwen3.5-2b 0.006-0.011, but 0.102 at one pad of the 168-token picture, on a
# token transformers puts at -12.3 nats - the fp16 cache's share, larger in
# a flat distribution's tail.
TOL_LP = {"f32": 0.05, "f32 pads": 0.25}
TIE = {"f32": 0.05, "q": 0.5}
# A quantized file, over every position from the image on (the text after
# one is fifteen-odd positions, too few to hold to a share alone): the mean
# gap on transformers' best token, and the share of clear positions (top two
# more than TIE apart) whose best differs. What breaks here is a position or
# a row in the wrong place, which costs nats and most of the best tokens; what
# does not is quantization. Measured q6_k (2026-10-14, avx2, six cases):
# qwen3.5-0.8b 0.08-0.11 and 1-3% (the same on syl-demo), qwen3.5-2b
# 0.07-0.26 and up to 13 of 152, nearly all at the pads. Against its own
# float32 file the 0.8B q6_k is 0.054 on plain text and 0.078 after an image.
TOL_TOP1_Q = 0.5
FLIPS_Q = 0.15
# Gemma 4 E2B's shipped file (q6_k text, per-layer table q4_k) sits just past
# Qwen's limits, nearly all of it at the image's own tokens: measured
# (2026-10-17, avx2, six cases) 0.27-0.52 and 8.7-15.7% of clear positions,
# 0.05-0.11 and 1 flip in 91 after the image. q8_0 text passes Qwen's limits
# (README, "Gemma 4 E2B's text, chosen again after a picture"). A row in the
# wrong place - the fixtures' two 18 x 15 pictures' rows swapped - reads
# 4.1-4.5 and 68-76%, six and three times this limit.
TOL_Q_BY_CHECKPOINT = {"gemma-4-E2B-it": (0.65, 0.20)}
MISSING = 10.0      # nats: a gap past this is "not in pinfer's top 20" anyway

bad = 0


def fail(what, why):
    global bad
    print("FAIL %s: %s" % (what, why))
    bad += 1


def pinfer_messages(msgs, imgdir):
    """transformers' {"type": "image"} parts as OpenAI image_url parts, which
    is what pinfer reads; on the command line the URL may be a path."""
    out = []
    for m in msgs:
        c = m["content"]
        if isinstance(c, list):
            c = [{"type": "image_url", "image_url": {"url": os.path.join(imgdir, p["image"] + ".ppm")}}
                 if p.get("type") == "image" else p for p in c]
        out.append({"role": m["role"], "content": c})
    return out


def is_f32(model):
    return "f32" in os.path.basename(model)


def check(pinfer, model, ref, case, tmp, data_pad, checkpoint=""):
    kind = "f32" if is_f32(model) else "q"
    name = "%s %s" % (os.path.basename(model), case["name"])
    path = os.path.join(tmp, "m.json")
    with open(path, "w") as f:
        json.dump(pinfer_messages(case["messages"], os.path.join(ref, "img")), f)
    env = dict(os.environ, PN_IMAGE_EMBEDS=os.path.join(ref, "emb"))
    r = subprocess.run([pinfer, "logits", model, "--messages", path, "-c", "1024",
                        "--all", "--json", "--top", "20", "-t", "4"],
                       capture_output=True, encoding="utf-8", errors="replace", env=env)
    if r.returncode:
        fail(name, "pinfer logits: " + r.stderr.strip().splitlines()[-1])
        return
    rows = [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
    ids = [row["tok"] for row in rows]
    if ids != case["input_ids"]:
        k = next((i for i, (a, b) in enumerate(zip(ids, case["input_ids"])) if a != b),
                 min(len(ids), len(case["input_ids"])))
        fail(name, "prompt differs at %d: %r against transformers' %r (lengths %d, %d)"
             % (k, ids[k:k + 4], case["input_ids"][k:k + 4], len(ids), len(case["input_ids"])))
        return
    # the pads' own positions and the text's, kept apart: a pad's logits are
    # what the model guesses at a patch, which nothing reads and which is
    # flat enough that its tail moves most
    st = {k: dict(worst=0.0, flips=0, top1=0.0, clear=0, n=0) for k in ("img", "text")}
    for i, (hf_ids, hf_lp) in enumerate(case["top"]):
        row = rows[case["first"] + i]
        s = st["img" if row["tok"] == data_pad else "text"]
        mine = {t["id"]: t["logp"] for t in row["top"]}
        # a token outside pinfer's top 20 is at least this far off
        floor = row["top"][-1]["logp"]
        gap = lambda t, lp: min(abs(mine[t] - lp) if t in mine else abs(floor - lp), MISSING)
        for t, lp in zip(hf_ids, hf_lp):
            s["worst"] = max(s["worst"], gap(t, lp))
        s["top1"] += gap(hf_ids[0], hf_lp[0])
        s["n"] += 1
        if hf_lp[0] - hf_lp[1] > TIE[kind]:
            s["clear"] += 1
            s["flips"] += row["top"][0]["id"] != hf_ids[0]
    for s in st.values():
        s["top1"] /= max(s["n"], 1)
    t, im = st["text"], st["img"]
    if kind == "f32":
        if t["worst"] > TOL_LP["f32"] or t["flips"] or im["worst"] > TOL_LP["f32 pads"]:
            fail(name, "logits: worst |dlogp| %.4f on transformers' top 5 after the image "
                       "(tolerance %.2f), %d best-token flips; %.4f at the pads (tolerance %.2f)"
                 % (t["worst"], TOL_LP["f32"], t["flips"], im["worst"], TOL_LP["f32 pads"]))
        stats = "worst |dlogp| %.4f after the image, %.4f at the pads" % (t["worst"], im["worst"])
    else:
        n = t["n"] + im["n"]
        top1 = (t["top1"] * t["n"] + im["top1"] * im["n"]) / max(n, 1)
        flips, clear = t["flips"] + im["flips"], t["clear"] + im["clear"]
        tol, fl = TOL_Q_BY_CHECKPOINT.get(checkpoint, (TOL_TOP1_Q, FLIPS_Q))
        if top1 > tol or flips > fl * clear:
            fail(name, "logits: mean |dlogp| of transformers' best %.4f (tolerance %.2f), "
                       "best token differs at %d of %d clear positions"
                 % (top1, tol, flips, clear))
        stats = ("after the image mean |dlogp| of the best %.4f, %d/%d clear best tokens differ; "
                 "at the pads %.4f, %d/%d" % (t["top1"], t["flips"], t["clear"],
                                              im["top1"], im["flips"], im["clear"]))
    n_pos = len(case["top"])

    # the file's own presence and repeat penalties off: transformers' greedy
    # has neither, and Qwen3.5's gen.presence is 2
    r = subprocess.run([pinfer, model, "--messages", path, "-c", "1024", "--temp", "0",
                        "--presence", "0", "--repeat", "1",
                        "-n", str(len(case["greedy"])), "--no-warm", "--no-stats", "-t", "4"],
                       capture_output=True, encoding="utf-8", errors="replace", env=env)
    got = r.stdout.rstrip("\n")
    want = case["greedy_text"]
    same = got == want
    if kind == "f32" and not same:
        fail(name, "greedy: %r against transformers' %r" % (got[:120], want[:120]))
    # and the same answer one token at a time: drafting verifies chunks of
    # text after the image, which is where positions are not slots
    if kind == "f32":
        r0 = subprocess.run(r.args + ["--draft", "0"], capture_output=True, encoding="utf-8",
                            errors="replace", env=env)
        if r0.stdout != r.stdout:
            fail(name, "greedy with --draft 0 differs: %r" % r0.stdout[:120])
    # a quantized file's answer is printed, not judged: one near-tie apart
    # and the rest of it is a different sentence, which the logits above
    # already say whether to worry about
    print("%s: %d tokens, %d positions from the first image, %s, greedy %s"
          % (name, len(ids), n_pos, stats,
             "the same" if same else "differs: %r" % got[:70]))


def malformed(pinfer, model, ref, case, tmp):
    """The first image's dump, broken one way at a time."""
    emb = os.path.join(ref, "emb")
    names = sorted(os.listdir(emb))
    path = os.path.join(tmp, "m.json")
    with open(path, "w") as f:
        json.dump(pinfer_messages(case["messages"], os.path.join(ref, "img")), f)
    # the case's own image: whichever dump the CLI asks for, they are all
    # broken the same way below
    raw = {n: open(os.path.join(emb, n), "rb").read() for n in names}
    ver, n, gh, gw, hid = struct.unpack_from("<IIIII", raw[names[0]], 4)
    head = 36 if ver == 2 else 32

    def at(b, off, fmt, v):
        b = bytearray(b)
        struct.pack_into(fmt, b, off, v)
        return bytes(b)

    def huge(b):
        b = bytearray(b)
        struct.pack_into("<III", b, 8, 65536 * 65535, 65536, 65535)
        return bytes(b)
    breaks = [
        ("magic", lambda b: b"PNIX" + b[4:], "not rows of width"),
        ("version 3", lambda b: at(b, 4, "<I", 3), "not rows of width"),
        ("a count that is not the grid", lambda b: at(b, 8, "<I", n + 1), "not rows of width"),
        ("the width", lambda b: at(b, 20, "<I", hid + 1), "not rows of width"),
        ("rows cut short", lambda b: b[:head + 4 * hid * n // 2], "cut short"),
        ("four billion rows", huge, "cut short"),
    ]
    if ver == 2:
        breaks += [
            ("a DeepStack set more", lambda b: at(b, 32, "<I", struct.unpack_from("<I", b, 32)[0] + 1),
             "not rows of width"),
            ("DeepStack rows cut short", lambda b: b[:-4 * hid], "cut short"),
        ]
    d = os.path.join(tmp, "bad")
    for what, brk, want in breaks:
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        for nm, b in raw.items():
            open(os.path.join(d, nm), "wb").write(brk(b))
        r = subprocess.run([pinfer, "logits", model, "--messages", path, "-c", "1024", "--top", "1",
                            "--no-warm", "-t", "4"], capture_output=True, encoding="utf-8",
                           errors="replace", env=dict(os.environ, PN_IMAGE_EMBEDS=d))
        if r.returncode <= 0 or want not in r.stderr:
            fail("%s malformed dump, %s" % (os.path.basename(model), what),
                 "exit %d, stderr %r" % (r.returncode, r.stderr[-200:]))
    print("%s: %d malformed dumps refused" % (os.path.basename(model), len(breaks)))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    pinfer, ref = sys.argv[1], sys.argv[2]
    models = sys.argv[3:]
    data = json.load(open(os.path.join(ref, "cases.json")))
    with tempfile.TemporaryDirectory() as tmp:
        for model in models:
            for case in data["cases"]:
                check(pinfer, model, ref, case, tmp, data["image_token_id"], data["checkpoint"])
        if models:
            malformed(pinfer, models[-1], ref, data["cases"][0], tmp)
    if bad:
        print("visioncheck: %d failure(s)" % bad)
        sys.exit(1)
    print("visioncheck: ok")


if __name__ == "__main__":
    main()
