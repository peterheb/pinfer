#!/usr/bin/env python3
"""The name a file serves as, and what the converter reads from a name.

`pinfer serve` answers with the .pnf header's name in /v1/models and in
every reply's "model". A GGUF's general.name is whatever its writer left,
and three shipped files served as "Checkpoint_0000249 (Q4_K_M)" (the
third-party K2-Horizon-0.9B repack), "MiniCPM5 1B (Q4_K_M)" and
"LFM2.5-350M-QAD-Q4_0 (Q4_0)"; two more served as "Spark-X2.5-4.0B" and
"Spark-X2.6-4.0B", a size convert formatted itself where the repos write 4B.
So:

  - convert's gguf_name maps the GGUF file names the shelf came from to
    their repos' names;
  - every file in the models directory has a name with no space, no quant
    label, no training-run or commit-hash name and no "4.0B"-style size, and
    a file that records its `source` repo is named as that repo is, less a
    -GGUF or -BF16 suffix, unless NAMED_OTHERWISE says why not;
  - models.json, when it sits beside the tests, names each file the way its
    header does (for the entry whose payload is that file's);
  - gendefaults picks a size's sampling row by the width in the param table
    and refuses a Qwen3.5- or LFM2-shaped checkpoint whose name says nothing:
    a name is usually a directory's, and a Qwen3.5-4B converted from one
    called `ck` once got the 0.8B's row (temperature 1, top_p 1, presence 2).

The gguf_name half needs numpy (convert.py imports it) and is skipped
without it; the rest is the standard library and tools/pinfer_tools.

    tests/namecheck.py models
"""
import glob
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from pinfer_tools import gendefaults, pnf, tokblob  # noqa: E402

GGUF = {
    "K2-Horizon-0.9B-Q4_K_M.gguf": "K2-Horizon-0.9B",
    "LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf": "LFM2.5-1.2B-Instruct",
    "LFM2.5-2.6B-QAD-Q4_0.gguf": "LFM2.5-2.6B",
    "LFM2.5-230M-QAD-Q4_0.gguf": "LFM2.5-230M",
    "LFM2.5-350M-QAD-Q4_0.gguf": "LFM2.5-350M",
    "MiniCPM5-1B-Q4_K_M.gguf": "MiniCPM5-1B",
    "MiniCPM5-2B-Q4_K_M.gguf": "MiniCPM5-2B",
    "Qwen3.5-0.8B-BF16.gguf": "Qwen3.5-0.8B",
    "LFM3-1.7B-Q8_0.gguf": "LFM3-1.7B",
    "Llama-3.2-1B-Instruct-IQ4_XS.gguf": "Llama-3.2-1B-Instruct",
    "dl/some-model.gguf": "some-model",
}

# a space, a bracket, a quant spelled out, a run's checkpoint, a bare hash, or
# a size with a ".0" no repo writes
BAD = re.compile(r"[ ()]|(^|[-_])(QAD|I?Q\d\w*|BF16|F16|F32)$|checkpoint|^[0-9a-f]{12,}$"
                 r"|\d\.0[BM](\b|-|$)", re.I)

# A repo's suffix that names its packaging rather than the model.
REPO_SUFFIX = re.compile(r"-(GGUF|BF16)$")

# Files whose header name is not their source repo's, and why.
NAMED_OTHERWISE = {
    # the checkpoint's decision_config.json names itself so, and the System
    # One answers carry it as "model" (convert's decide_marked)
    "IFM/K2-Type-0.9B": "k2-type-0.9b",
    # the vendor's own spelling, which convert writes; the repo is lowercase
    "google/embeddinggemma-2": "EmbeddingGemma-2",
}

# (arch, template, name, params) -> the card row gendefaults must pick
ROWS = [
    ("qwen35", tokblob.CHAT_QWEN35, "Qwen3.5-0.8B", {"hidden": 1024}, "qwen3.5"),
    ("qwen35", tokblob.CHAT_QWEN35, "Qwen3.5-2B", {"hidden": 2048}, "qwen3.5"),
    ("qwen35", tokblob.CHAT_QWEN35, "Qwen3.5-4B", {"hidden": 2560}, "qwen3.5-large"),
    ("qwen35", tokblob.CHAT_QWEN35, "Qwen3.5-9B", {"hidden": 4096}, "qwen3.5-large"),
    # the width decides, not a size in the name
    ("qwen35", tokblob.CHAT_QWEN35, "qwen3.5-mine", {"hidden": 2560}, "qwen3.5-large"),
    ("qwen35", tokblob.CHAT_QWEN35, "LightOnOCR-3-0.8B", {"hidden": 1024}, "lightonocr"),
    ("qwen35", tokblob.CHAT_MIMO, "ck", {"hidden": 4096}, "mimo"),
    ("lfm2", tokblob.CHAT_CHATML, "LFM2.5-VL-3B", {"n_layers": 30, "v.hidden": 1152}, "lfm2.5-vl-3b"),
    ("lfm2", tokblob.CHAT_CHATML, "ck", {"n_layers": 16, "v.hidden": 1152}, "lfm2.5-vl"),
    ("lfm2", tokblob.CHAT_CHATML, "LFM2.5-350M", {"n_layers": 16}, "lfm2.5"),
    ("lfm2", tokblob.CHAT_CHATML, "LFM2-350M", {"n_layers": 16}, "lfm2"),
]
# ... and the ones it must refuse: nothing in the checkpoint says which card
REFUSED = [
    ("qwen35", tokblob.CHAT_QWEN35, "ck", {"hidden": 2560}),
    ("lfm2", tokblob.CHAT_CHATML, "ck", {"n_layers": 16}),
]
# (arch, template, name, params) -> the medium think budget
BUDGET = [
    ("qwen35", tokblob.CHAT_QWEN35, "Qwen3.5-0.8B", {"hidden": 1024}, 4096),
    ("qwen35", tokblob.CHAT_QWEN35, "Qwen3.5-4B", {"hidden": 2560}, 6144),
    ("spark", tokblob.CHAT_SPARK, "Spark-X2.5-1.7B", {"hidden": 2048}, 4096),
    ("spark", tokblob.CHAT_SPARK, "Spark-X2.5-4B", {"hidden": 2560}, 6144),
    ("spark", tokblob.CHAT_SPARK26, "Spark-X2.6-4B", {"hidden": 2560}, 6144),
]


def check_rows():
    bad = 0
    for arch, chat, name, shape, want in ROWS:
        got = gendefaults.family(arch, chat, name, shape)
        if got != want:
            print("FAIL  family(%s, %r, %s) = %r, not %r" % (arch, name, shape, got, want))
            bad += 1
    for arch, chat, name, shape in REFUSED:
        try:
            got = gendefaults.family(arch, chat, name, shape)
        except SystemExit:
            continue
        print("FAIL  family(%s, %r, %s) = %r: a name that says nothing must be refused"
              % (arch, name, shape, got))
        bad += 1
    for arch, chat, name, shape, want in BUDGET:
        got = gendefaults.think_budget(arch, chat, name, shape)
        if got != want:
            print("FAIL  think_budget(%s, %r, %s) = %r, not %r" % (arch, name, shape, got, want))
            bad += 1
    print("ok    %d card rows, %d refusals, %d budgets" % (len(ROWS), len(REFUSED), len(BUDGET)))
    return bad


def main():
    bad = check_rows()
    try:
        from pinfer_tools.convert import gguf_name
    except ImportError as e:
        print("namecheck: %s - skipping gguf_name" % e)
        gguf_name = None
    if gguf_name:
        for f, want in GGUF.items():
            got = gguf_name(f)
            if got != want:
                print("FAIL  gguf_name(%r) = %r, not %r" % (f, got, want))
                bad += 1
        print("ok    gguf_name on %d file names" % len(GGUF))
    d = sys.argv[1] if len(sys.argv) > 1 else "models"
    files = sorted(glob.glob(os.path.join(d, "*.pnf")))
    heads, before = {}, bad
    for f in files:
        p = pnf.Pnf(f)
        heads[os.path.basename(f)] = (p.name, p.digest.hex())
        name, repo = p.name, p.meta.get("source", "")
        p.close()
        if not name or BAD.search(name):
            print("FAIL  %s serves as %r" % (os.path.basename(f), name))
            bad += 1
        elif repo:
            want = NAMED_OTHERWISE.get(repo, REPO_SUFFIX.sub("", repo.split("/")[-1]))
            if name != want:
                print("FAIL  %s serves as %r, its source %s as %r"
                      % (os.path.basename(f), name, repo, want))
                bad += 1
    if bad == before:
        print("ok    %d names in %s" % (len(files), d))
    mj = os.path.join(ROOT, "models.json")
    if os.path.exists(mj) and heads:
        n, before = 0, bad
        for m in json.load(open(mj, encoding="utf-8"))["models"]:
            b = m["build"]
            h = heads.get(b["file"])
            if h is None or h[1] != b["payload_sha256"]:
                continue        # not here, or another build of it
            n += 1
            if m["name"] != h[0]:
                print("FAIL  models.json names %s %r, its header %r" % (b["file"], m["name"], h[0]))
                bad += 1
        if bad == before:
            print("ok    %d models.json names agree with their headers" % n)
    if bad:
        print("namecheck: %d failure(s)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
