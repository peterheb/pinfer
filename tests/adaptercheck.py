#!/usr/bin/env python3
"""Malformed .pna and .pnv files are refused, not run.

The adapter and steering readers (core/adapters.c) return NULL on a bad file
because `pinfer serve` takes both paths from a request. Each case below
corrupts one field of the shipped adapter, or of a steering file written
here, and `pinfer run` must stop with exit 1 and a line naming the file:
never a signal, never a hang, never a run. The unmodified files must load.
Standard library only.

  tests/adaptercheck.py ./pinfer models/smollm2-360m.pnf examples/intent/intent-smollm2-360m.pna
"""
import os, struct, subprocess, sys, tempfile

pinfer, base, pna = sys.argv[1:4]
U64 = (1 << 64) - 1

def base_dims(path):
    """hidden and n_layers from the .pnf's parameter table (core/pnf.h)."""
    with open(path, "rb") as f:
        h = f.read(256)
        n_params = struct.unpack_from("<I", h, 104)[0]
        f.seek(struct.unpack_from("<Q", h, 112)[0])
        tab = f.read(40 * n_params)
    got = {}
    for i in range(n_params):
        key = tab[40 * i:40 * i + 32].split(b"\0")[0].decode()
        got[key] = struct.unpack_from("<I", tab, 40 * i + 36)[0]
    return got["hidden"], got["n_layers"]

def pnv(hidden, n_layers):
    """A two-entry steering file as tools/pinfer_tools/pnf.py writes one."""
    n, table = 2, 128 + 2 * 8
    data_off = (table + 63) & ~63
    hdr = struct.pack("<II64sIIIIQ32s", 0x01564E50, 1, b"check", hidden, n_layers,
                      n, 0, data_off, b"")
    ents = struct.pack("<If", 0, 0.5) + struct.pack("<If", n_layers - 1, 0.25)
    vecs = struct.pack("<%df" % (n * hidden), *([0.01] * (n * hidden)))
    return hdr + ents + b"\0" * (data_off - table) + vecs

def run(flag, blob, tmp):
    p = os.path.join(tmp, "x" + (".pna" if flag == "--lora" else ".pnv"))
    with open(p, "wb") as f:
        f.write(blob)
    try:
        r = subprocess.run([pinfer, "run", base, flag, p, "-n", "1", "--no-warm",
                            "--no-stats", "--temp", "0", "hi"],
                           capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "hang", ""
    return r.returncode, r.stderr

def patch(blob, at, fmt, value):
    b = bytearray(blob)
    struct.pack_into(fmt, b, at, value)
    return bytes(b)

good_pna = open(pna, "rb").read()
hidden, n_layers = base_dims(base)
good_pnv = pnv(hidden, n_layers)
rank, rank_pad, _, n_targets, data_off = struct.unpack_from("<IIfIQ", good_pna, 104)
T0 = 192                                  # first target: name, type, pad, off_a, off_b
size = len(good_pna)

cases = [
    # the .pna header: rank, rank_pad, alpha, n_targets, data_off
    ("--lora", "rank 0", patch(good_pna, 104, "<I", 0)),
    ("--lora", "rank 2^32-1", patch(good_pna, 104, "<I", 0xFFFFFFFF)),
    ("--lora", "rank_pad 2^32-32", patch(good_pna, 108, "<I", 0xFFFFFFE0)),
    ("--lora", "rank_pad one block too wide", patch(good_pna, 108, "<I", rank_pad + 32)),
    ("--lora", "alpha NaN", patch(good_pna, 112, "<I", 0x7FC00000)),
    ("--lora", "alpha inf", patch(good_pna, 112, "<I", 0x7F800000)),
    ("--lora", "n_targets 0", patch(good_pna, 116, "<I", 0)),
    ("--lora", "n_targets 2^32-1", patch(good_pna, 116, "<I", 0xFFFFFFFF)),
    ("--lora", "n_targets + 1", patch(good_pna, 116, "<I", n_targets + 1)),
    ("--lora", "data_off past the end", patch(good_pna, 120, "<Q", size + 64)),
    ("--lora", "data_off near 2^64", patch(good_pna, 120, "<Q", U64 - 63)),
    ("--lora", "data_off misaligned", patch(good_pna, 120, "<Q", data_off + 8)),
    # the first target: type, off_a, off_b
    ("--lora", "type 99", patch(good_pna, T0 + 64, "<I", 99)),
    ("--lora", "type q4_k", patch(good_pna, T0 + 64, "<I", 4)),
    ("--lora", "off_a near 2^64", patch(good_pna, T0 + 72, "<Q", U64 - 63)),
    ("--lora", "off_b near 2^64", patch(good_pna, T0 + 80, "<Q", U64 - 63)),
    ("--lora", "off_a misaligned", patch(good_pna, T0 + 72, "<Q", 8)),
    ("--lora", "B over A", patch(good_pna, T0 + 80, "<Q", 0)),
    ("--lora", "off_b at the end", patch(good_pna, T0 + 80, "<Q", size - data_off)),
    ("--lora", "name not a tensor", patch(good_pna, T0, "<8s", b"nosuch\0\0")),
    ("--lora", "header only", good_pna[:192]),
    ("--lora", "cut inside the table", good_pna[:T0 + 40]),
    ("--lora", "cut inside the data", good_pna[:data_off + (size - data_off) // 2]),
    # the .pnv: n_entries, data_off, an entry
    ("--steer", "n_entries 2^32-1", patch(good_pnv, 80, "<I", 0xFFFFFFFF)),
    ("--steer", "n_entries + 1", patch(good_pnv, 80, "<I", 3)),
    ("--steer", "data_off near 2^64", patch(good_pnv, 88, "<Q", U64 - 63)),
    ("--steer", "data_off misaligned", patch(good_pnv, 88, "<Q", 132)),
    ("--steer", "data_off inside the header", patch(good_pnv, 88, "<Q", 64)),
    ("--steer", "entry layer past the model", patch(good_pnv, 128, "<I", n_layers)),
    ("--steer", "entry scale NaN", patch(good_pnv, 132, "<I", 0x7FC00000)),
    ("--steer", "hidden wrong", patch(good_pnv, 72, "<I", hidden + 1)),
    ("--steer", "cut inside the vectors", good_pnv[:len(good_pnv) - 4]),
]

fail = 0
with tempfile.TemporaryDirectory(prefix="pinfer-adapter-") as tmp:
    for flag, blob in (("--lora", good_pna), ("--steer", good_pnv)):
        rc, err = run(flag, blob, tmp)
        if rc != 0:
            print("FAIL  the unmodified %s file did not load (exit %s): %s"
                  % (flag, rc, err.strip()[-200:]))
            fail = 1
    for flag, what, blob in cases:
        rc, err = run(flag, blob, tmp)
        if rc != 1 or "x.pn" not in err:
            print("FAIL  %s %s: exit %s: %s" % (flag, what, rc, err.strip()[-160:]))
            fail = 1
print("adaptercheck: %d malformed files refused, the two good ones run" % len(cases)
      if not fail else "adaptercheck: FAILED")
sys.exit(fail)
