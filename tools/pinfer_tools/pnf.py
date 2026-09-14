"""The .pnf container: the structs from core/pnf.h, mirrored in struct/numpy.

Everything here is a transcription of core/pnf.h. The C header is the
authority; if the two ever disagree, this file is wrong. The layout is checked
at import time (HEADER_SIZE must come out at 256) so a mistake shows up on the
first call rather than as a model that loads and computes nonsense.
"""
from __future__ import annotations

import hashlib
import mmap
import os
import struct

MAGIC = 0x01464E50          # "PNF\1" little-endian
VERSION = 1

F32, BF16, Q8_0, Q4_1 = 0, 1, 2, 3
SRC_BF16, SRC_GGUF, SRC_MERGED = 0, 1, 2

TYPE_NAMES = {F32: "f32", BF16: "bf16", Q8_0: "q8_0", Q4_1: "q4_1"}
TYPE_IDS = {v: k for k, v in TYPE_NAMES.items()}
SRC_NAMES = {SRC_BF16: "bf16-requantized", SRC_GGUF: "gguf-repacked", SRC_MERGED: "lora-merged"}

PARAM_U32, PARAM_I32, PARAM_F32 = 0, 1, 2

QK = 32

# pn_header: 256 bytes, every field little-endian, no implicit padding.
HEADER_FMT = "<II32s64sIIQQQQQII32s64s"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
PARAM_FMT = "<32sI4s"       # key, kind, raw 4-byte union
PARAM_SIZE = struct.calcsize(PARAM_FMT)
DESC_FMT = "<64sII4QQQ"
DESC_SIZE = struct.calcsize(DESC_FMT)
assert (HEADER_SIZE, PARAM_SIZE, DESC_SIZE) == (256, 40, 120), (HEADER_SIZE, PARAM_SIZE, DESC_SIZE)

ALIGN = 64


def nblocks(cols: int) -> int:
    return cols // QK


def q8_qoff(cols: int) -> int:
    return (2 * nblocks(cols) + 15) & ~15


def q4_qoff(cols: int) -> int:
    return (4 * nblocks(cols) + 15) & ~15


def row_bytes(type_: int, cols: int) -> int:
    """Bytes in one row: scales up front, the quant run 16-byte aligned."""
    nb = nblocks(cols)
    if type_ == F32:
        return cols * 4
    if type_ == Q8_0:
        return q8_qoff(cols) + nb * QK
    if type_ == Q4_1:
        return q4_qoff(cols) + nb * (QK // 2)
    raise ValueError("no row layout for type %r" % (type_,))


def tensor_bytes(type_: int, rows: int, cols: int) -> int:
    return rows * row_bytes(type_, cols)


def _cstr(b: bytes) -> str:
    return b.split(b"\0", 1)[0].decode("utf-8", "replace")


class Param:
    __slots__ = ("key", "kind", "value")

    def __init__(self, key: str, kind: int, value):
        self.key, self.kind, self.value = key, kind, value

    def pack(self) -> bytes:
        if self.kind == PARAM_F32:
            raw = struct.pack("<f", float(self.value))
        elif self.kind == PARAM_I32:
            raw = struct.pack("<i", int(self.value))
        else:
            raw = struct.pack("<I", int(self.value))
        return struct.pack(PARAM_FMT, self.key.encode()[:31], self.kind, raw)

    def __repr__(self):
        return "Param(%s=%r)" % (self.key, self.value)


class TensorDesc:
    __slots__ = ("name", "type", "n_dims", "dims", "offset", "nbytes")

    def __init__(self, name, type_, dims, offset=0, nbytes=0):
        self.name, self.type = name, type_
        self.dims = tuple(dims)
        self.n_dims = len(self.dims)
        self.offset, self.nbytes = offset, nbytes

    @property
    def rows(self) -> int:
        return self.dims[0] if self.n_dims > 1 else 1

    @property
    def cols(self) -> int:
        return self.dims[1] if self.n_dims > 1 else self.dims[0]

    def pack(self) -> bytes:
        d = list(self.dims) + [0] * (4 - self.n_dims)
        return struct.pack(DESC_FMT, self.name.encode()[:63], self.type, self.n_dims,
                           d[0], d[1], d[2], d[3], self.offset, self.nbytes)


def write_pnf(path, arch, name, params, tensors, tok_blob,
              weight_type=Q4_1, quant_source=SRC_BF16, progress=None):
    """Write a .pnf. `tensors` is a list of (TensorDesc, produce) where produce()
    returns the tensor's bytes in the row layout.

    The file is written once, front to back, in the order the caller gave: the
    same input therefore produces byte-identical output, which is what lets a
    second implementation of this converter be checked against it. The payload
    digest is streamed as the bytes go out rather than computed by reading the
    file back, because on a Pi the read back costs more than the conversion.
    """
    descs = [d for d, _ in tensors]
    off = HEADER_SIZE + len(params) * PARAM_SIZE + len(descs) * DESC_SIZE
    params_off = HEADER_SIZE
    tensors_off = HEADER_SIZE + len(params) * PARAM_SIZE
    tok_off, tok_size = off, len(tok_blob)
    off += tok_size
    data_off = (off + ALIGN - 1) & ~(ALIGN - 1)

    cursor = 0
    for d in descs:
        d.offset = cursor
        d.nbytes = tensor_bytes(d.type, d.rows, d.cols)
        cursor += (d.nbytes + ALIGN - 1) & ~(ALIGN - 1)

    sha = hashlib.sha256()
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"\0" * HEADER_SIZE)                    # rewritten at the end
        for p in params:
            f.write(p.pack())
        for d in descs:
            f.write(d.pack())
        f.write(tok_blob)
        f.write(b"\0" * (data_off - (tok_off + tok_size)))
        for i, (d, produce) in enumerate(tensors):
            buf = produce()
            if len(buf) != d.nbytes:
                raise RuntimeError("%s: produced %d bytes, table says %d"
                                   % (d.name, len(buf), d.nbytes))
            pad = b"\0" * (((d.nbytes + ALIGN - 1) & ~(ALIGN - 1)) - d.nbytes)
            f.write(buf)
            f.write(pad)
            sha.update(buf)
            sha.update(pad)          # the padding is part of the payload's bytes
            if progress:
                progress(i, len(tensors), d)
        hdr = struct.pack(HEADER_FMT, MAGIC, VERSION, arch.encode()[:31], name.encode()[:63],
                          len(params), len(descs), params_off, tensors_off,
                          tok_off, tok_size, data_off, weight_type, quant_source,
                          sha.digest(), b"")
        f.seek(0)
        f.write(hdr)
    os.replace(tmp, path)
    return data_off + cursor, sha.hexdigest()


class Pnf:
    """A read-only view of a .pnf, mmap'd like the engine maps it."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self.map = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        (magic, self.version, arch, name, n_params, n_tensors, self.params_off,
         self.tensors_off, self.tok_off, self.tok_size, self.data_off,
         self.weight_type, self.quant_source, self.digest, _) = \
            struct.unpack(HEADER_FMT, self.map[:HEADER_SIZE])
        if magic != MAGIC:
            raise SystemExit("%s: not a .pnf file" % path)
        if self.version != VERSION:
            raise SystemExit("%s: format version %d, this build of pinfer-tools writes %d "
                             "— rerun pinfer-tools convert" % (path, self.version, VERSION))
        self.arch, self.name = _cstr(arch), _cstr(name)
        self.params = {}
        self.param_order = []
        for i in range(n_params):
            o = self.params_off + i * PARAM_SIZE
            key, kind, raw = struct.unpack(PARAM_FMT, self.map[o:o + PARAM_SIZE])
            key = _cstr(key)
            val = struct.unpack("<f", raw)[0] if kind == PARAM_F32 else \
                struct.unpack("<i", raw)[0] if kind == PARAM_I32 else struct.unpack("<I", raw)[0]
            self.params[key] = val
            self.param_order.append(key)
        self.tensors = []
        self.by_name = {}
        for i in range(n_tensors):
            o = self.tensors_off + i * DESC_SIZE
            nm, ty, nd, d0, d1, d2, d3, off, nb = struct.unpack(DESC_FMT, self.map[o:o + DESC_SIZE])
            d = TensorDesc(_cstr(nm), ty, (d0, d1, d2, d3)[:nd], off, nb)
            self.tensors.append(d)
            self.by_name[d.name] = d

    def raw(self, d) -> memoryview:
        if isinstance(d, str):
            d = self.by_name[d]
        return self.map[self.data_off + d.offset: self.data_off + d.offset + d.nbytes]

    def tok_blob(self) -> bytes:
        return self.map[self.tok_off:self.tok_off + self.tok_size]

    def has(self, name) -> bool:
        return name in self.by_name

    def payload_digest(self) -> bytes:
        sha = hashlib.sha256()
        sha.update(self.map[self.data_off:])
        return sha.digest()

    def close(self):
        self.map.close()
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
