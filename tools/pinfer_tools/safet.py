"""safetensors, read and written with numpy and nothing else.

convert.py already maps an HF checkpoint's shards for row-at-a-time reads;
this is the other two jobs the adapter tools need: whole small tensors out of
one file (a PEFT adapter is a few megabytes), and a writer, so `merge` can put
a merged checkpoint back on disk for `convert` to quantize.
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np

# safetensors dtype string -> numpy dtype. bf16 has no numpy type, so it is
# carried as uint16 and converted explicitly.
DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16,
          "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
          "U8": np.uint8, "BOOL": np.bool_}


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Exact: bf16 is the top half of an f32."""
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """f32 -> bf16 bits, round-to-nearest-even, which is what torch does. The
    tie-break term adds half an ulp plus the low bit of the kept mantissa."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def shards(path, required=True):
    """Every safetensors file of a checkpoint directory, in index order.

    With `required=False` a directory that has no weights at all — a card kept
    without them — is an empty list rather than an error.
    """
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
        seen = []
        for f in wm.values():
            if f not in seen:
                seen.append(f)
        return [os.path.join(path, f) for f in sorted(seen)]
    for cand in ("model.safetensors", "adapter_model.safetensors",
                 "model-00000-of-00001.safetensors"):
        p = os.path.join(path, cand)
        if os.path.exists(p):
            return [p]
    if not required:
        return []
    raise SystemExit("%s: no safetensors found" % path)


class Reader:
    """A directory or a single file, mmap'd; tensors materialised on demand."""

    def __init__(self, path):
        files = [path] if os.path.isfile(path) else shards(path)
        self.index = {}
        self._maps = []
        for fn in files:
            m = np.memmap(fn, dtype=np.uint8, mode="r")
            hlen = int(np.frombuffer(m[:8].tobytes(), dtype="<u8")[0])
            hdr = json.loads(m[8:8 + hlen].tobytes())
            self._maps.append(m)
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                self.index[name] = (m, meta["dtype"], tuple(meta["shape"]),
                                    8 + hlen + meta["data_offsets"][0],
                                    8 + hlen + meta["data_offsets"][1])
        self.metadata = hdr.get("__metadata__", {}) if files else {}

    def __contains__(self, name):
        return name in self.index

    def names(self):
        return list(self.index)

    def dtype(self, name):
        return self.index[name][1]

    def shape(self, name):
        return self.index[name][2]

    def raw(self, name) -> bytes:
        m, _dt, _sh, a, b = self.index[name]
        return m[a:b].tobytes()

    def get(self, name) -> np.ndarray:
        """float32 for any float type, the natural type otherwise."""
        if name not in self.index:
            raise SystemExit("missing tensor %s" % name)
        _m, dt, shape, _a, _b = self.index[name]
        if dt not in DTYPES:
            raise SystemExit("%s: unsupported dtype %s" % (name, dt))
        a = np.frombuffer(self.raw(name), dtype=DTYPES[dt])
        if dt == "BF16":
            a = bf16_to_f32(a)
        elif dt == "F16":
            a = a.astype(np.float32)
        return a.reshape(shape)


def write(path, tensors, metadata=None):
    """`tensors` is [(name, dtype string, shape, produce)] where produce()
    returns that tensor's bytes. Written front to back so a merged checkpoint
    never needs to be held whole."""
    header, off = {}, 0
    sizes = []
    for name, dt, shape, _ in tensors:
        n = 1
        for s in shape:
            n *= s
        nb = n * np.dtype(DTYPES[dt]).itemsize
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + nb]}
        sizes.append(nb)
        off += nb
    if metadata:
        header["__metadata__"] = metadata
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * ((-len(hj)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for (name, _dt, _shape, produce), nb in zip(tensors, sizes):
            buf = produce()
            if len(buf) != nb:
                raise RuntimeError("%s: produced %d bytes, header says %d" % (name, len(buf), nb))
            f.write(buf)
    return path
