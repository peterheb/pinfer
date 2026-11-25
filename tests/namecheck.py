#!/usr/bin/env python3
"""The name a file serves as, and the converter that gives a GGUF its name.

`pinfer serve` answers with the .pnf header's name in /v1/models and in
every reply's "model". A GGUF's general.name is whatever its writer left,
and three shipped files served as "Checkpoint_0000249 (Q4_K_M)" (the
third-party K2-Horizon-0.9B repack), "MiniCPM5 1B (Q4_K_M)" and
"LFM2.5-350M-QAD-Q4_0 (Q4_0)". So: convert's gguf_name maps the GGUF file
names the shelf came from to their repos' names, and every file in the
models directory has a name with no space, no quant label in brackets and no
training-run or commit-hash name. The quant is the header's weight type.
The gguf_name half needs numpy (convert.py imports it) and is skipped
without it; the file half is the standard library and tools/pinfer_tools/pnf.py.

    tests/namecheck.py models
"""
import glob
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from pinfer_tools import pnf  # noqa: E402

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

# a space, a bracket, a quant spelled out, a run's checkpoint or a bare hash
BAD = re.compile(r"[ ()]|(^|[-_])(QAD|I?Q\d\w*|BF16|F16|F32)$|checkpoint|^[0-9a-f]{12,}$", re.I)


def main():
    bad = 0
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
    for f in files:
        name = pnf.Pnf(f).name
        if not name or BAD.search(name):
            print("FAIL  %s serves as %r" % (os.path.basename(f), name))
            bad += 1
    print("ok    %d names in %s" % (len(files), d) if not bad else "namecheck: %d failure(s)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
