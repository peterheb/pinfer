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

F32, BF16, Q8_0, Q4_1, Q4_K, Q6_K, Q4_0 = 0, 1, 2, 3, 4, 5, 6
SRC_BF16, SRC_GGUF, SRC_MERGED = 0, 1, 2

TYPE_NAMES = {F32: "f32", BF16: "bf16", Q8_0: "q8_0", Q4_1: "q4_1",
              Q4_K: "q4_k", Q6_K: "q6_k", Q4_0: "q4_0"}
TYPE_IDS = {v: k for k, v in TYPE_NAMES.items()}
SRC_NAMES = {SRC_BF16: "bf16-requantized", SRC_GGUF: "gguf-repacked", SRC_MERGED: "lora-merged"}

PARAM_U32, PARAM_I32, PARAM_F32 = 0, 1, 2

QK = 32
QK_K = 256          # weights in a q4_k super-block
Q4K_BB = 144        # bytes in one: ggml's block_q4_K, copied whole
Q6K_BB = 210        # and block_q6_K, likewise

# pn_header: 256 bytes, every field little-endian, no implicit padding.
HEADER_FMT = "<II32s64sIIQQQQQII32sQQ48s"   # ..., digest, meta_off, meta_size, pad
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


def q40_qoff(cols: int) -> int:
    """q4_0 carries one fp16 per block, like q8_0, so the quant run starts
    where q8_0's does - 18 B/block with the row's alignment still free."""
    return q8_qoff(cols)


def row_bytes(type_: int, cols: int) -> int:
    """Bytes in one row: scales up front, the quant run 16-byte aligned."""
    nb = nblocks(cols)
    if type_ == F32:
        return cols * 4
    if type_ == Q8_0:
        return q8_qoff(cols) + nb * QK
    if type_ == Q4_1:
        return q4_qoff(cols) + nb * (QK // 2)
    if type_ == Q4_0:
        return q40_qoff(cols) + nb * (QK // 2)
    if type_ in (Q4_K, Q6_K):
        if cols % QK_K:
            raise ValueError("%s needs cols a multiple of %d, got %d"
                             % (TYPE_NAMES[type_], QK_K, cols))
        return (cols // QK_K) * (Q4K_BB if type_ == Q4_K else Q6K_BB)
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


def meta_blob(meta):
    """The metadata table: key\\0value\\0 pairs, UTF-8, in the order given.
    Keys and values may not contain NUL. An empty table is zero bytes, and a
    file without one reads back as {}."""
    out = bytearray()
    for k, v in (meta or {}).items():
        k, v = str(k), str(v)
        if "\0" in k or "\0" in v:
            raise SystemExit("metadata %r: NUL is the separator" % k)
        out += k.encode("utf-8") + b"\0" + v.encode("utf-8") + b"\0"
    return bytes(out)


def read_meta(blob):
    parts = blob.split(b"\0")
    if len(parts) % 2 != 1 or parts[-1] != b"":
        raise SystemExit("metadata table is not key\\0value\\0 pairs")
    return {parts[i].decode("utf-8"): parts[i + 1].decode("utf-8")
            for i in range(0, len(parts) - 1, 2)}


def write_pnf(path, arch, name, params, tensors, tok_blob,
              weight_type=Q4_1, quant_source=SRC_BF16, progress=None, meta=None):
    """Write a .pnf. `tensors` is a list of (TensorDesc, produce) where produce()
    returns the tensor's bytes in the row layout. `meta` is a str->str dict
    written after the tokenizer; None or {} writes nothing and the header
    fields stay zero, which is byte-for-byte the file this writer made before
    the table existed.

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
    mblob = meta_blob(meta)
    meta_off, meta_size = (off, len(mblob)) if mblob else (0, 0)
    off += len(mblob)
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
        f.write(mblob)
        f.write(b"\0" * (data_off - (tok_off + tok_size + len(mblob))))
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
                          sha.digest(), meta_off, meta_size, b"")
        f.seek(0)
        f.write(hdr)
    os.replace(tmp, path)
    return data_off + cursor, sha.hexdigest()


COPY_BYTES = 1 << 22        # payload copy chunk: big enough to be disk-bound


def rewrite_tables(p, out_path, params, meta=None, progress=None):
    """Write a .pnf with a new param table and metadata and `p`'s payload,
    copied through byte for byte. -> (size, hex digest), as write_pnf does.

    The tensor table goes across as it stands: every descriptor's offset is
    relative to the start of the payload, so a longer param table moves the
    payload along without touching one of them. The digest is recomputed from
    the copy rather than carried over from the old header, both because that is
    what checks the copy and because a `.pna` records it as its base digest —
    a retag that changed one weight would silently orphan every adapter built
    against the file, so this refuses rather than re-sign a damaged input.
    """
    descs = p.tensors
    params_off = HEADER_SIZE
    tensors_off = HEADER_SIZE + len(params) * PARAM_SIZE
    off = tensors_off + len(descs) * DESC_SIZE
    tok = p.tok_blob()
    tok_off, tok_size = off, len(tok)
    off += tok_size
    mblob = meta_blob(meta)
    meta_off, meta_size = (off, len(mblob)) if mblob else (0, 0)
    off += len(mblob)
    data_off = (off + ALIGN - 1) & ~(ALIGN - 1)

    payload = p.map.size() - p.data_off
    sha = hashlib.sha256()
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"\0" * HEADER_SIZE)                    # rewritten at the end
        for q in params:
            f.write(q.pack())
        for d in descs:
            f.write(d.pack())
        f.write(tok)
        f.write(mblob)
        f.write(b"\0" * (data_off - off))
        done = 0
        while done < payload:
            buf = p.map[p.data_off + done:p.data_off + done + min(COPY_BYTES, payload - done)]
            f.write(buf)
            sha.update(buf)
            done += len(buf)
            if progress:
                progress(done, payload)
        if sha.digest() != p.digest:
            raise SystemExit("%s: the payload does not match the sha-256 in its own "
                             "header — the file is damaged, not stale" % p.path)
        hdr = struct.pack(HEADER_FMT, MAGIC, VERSION, p.arch.encode()[:31],
                          p.name.encode()[:63], len(params), len(descs),
                          params_off, tensors_off, tok_off, tok_size, data_off,
                          p.weight_type, p.quant_source, sha.digest(),
                          meta_off, meta_size, b"")
        f.seek(0)
        f.write(hdr)
    os.replace(tmp, out_path)
    return data_off + payload, sha.hexdigest()


class Pnf:
    """A read-only view of a .pnf, mmap'd like the engine maps it."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self.map = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        (magic, self.version, arch, name, n_params, n_tensors, self.params_off,
         self.tensors_off, self.tok_off, self.tok_size, self.data_off,
         self.weight_type, self.quant_source, self.digest,
         self.meta_off, self.meta_size, _) = \
            struct.unpack(HEADER_FMT, self.map[:HEADER_SIZE])
        if magic != MAGIC:
            raise SystemExit("%s: not a .pnf file" % path)
        if self.version != VERSION:
            raise SystemExit("%s: format version %d, this build of pinfer-tools writes %d "
                             "— rerun pinfer-tools convert" % (path, self.version, VERSION))
        self.arch, self.name = _cstr(arch), _cstr(name)
        self.meta = read_meta(bytes(self.map[self.meta_off:self.meta_off + self.meta_size])) \
            if self.meta_size else {}
        self.params = {}
        self.param_order = []
        self.param_kind = {}        # kept so a param table can be rewritten as it was
        for i in range(n_params):
            o = self.params_off + i * PARAM_SIZE
            key, kind, raw = struct.unpack(PARAM_FMT, self.map[o:o + PARAM_SIZE])
            key = _cstr(key)
            val = struct.unpack("<f", raw)[0] if kind == PARAM_F32 else \
                struct.unpack("<i", raw)[0] if kind == PARAM_I32 else struct.unpack("<I", raw)[0]
            self.params[key] = val
            self.param_order.append(key)
            self.param_kind[key] = kind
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


# ------------------------------------------------- adapters: .pnv, .pna ----
# The structs at the bottom of core/pnf.h, mirrored. The sizes are asserted
# here for the same reason the C header asserts them: a byte of padding on
# either side is a silent format change, and the engine would read a vector
# out of the middle of a header rather than fail.

PNV_MAGIC = 0x01564E50          # "PNV\1"
PNA_MAGIC = 0x01414E50          # "PNA\1"
ADAPTER_VERSION = 1

PNV_HDR_FMT = "<II64sIIIIQ32s"
PNV_HDR_SIZE = struct.calcsize(PNV_HDR_FMT)
PNV_ENTRY_FMT = "<If"
PNV_ENTRY_SIZE = struct.calcsize(PNV_ENTRY_FMT)

PNA_HDR_FMT = "<II64s32sIIfIQ64s"
PNA_HDR_SIZE = struct.calcsize(PNA_HDR_FMT)
PNA_TGT_FMT = "<64sIIQQ"
PNA_TGT_SIZE = struct.calcsize(PNA_TGT_FMT)

assert (PNV_HDR_SIZE, PNV_ENTRY_SIZE) == (128, 8), (PNV_HDR_SIZE, PNV_ENTRY_SIZE)
assert (PNA_HDR_SIZE, PNA_TGT_SIZE) == (192, 88), (PNA_HDR_SIZE, PNA_TGT_SIZE)


def rank_pad(rank: int) -> int:
    """B's rows have to be whole quantization blocks, so the rank is padded up
    to a multiple of QK and the extra columns are written zero."""
    return (rank + QK - 1) // QK * QK


def write_pnv(path, model_name, hidden, n_layers, entries):
    """Write a .pnv. `entries` is [(layer, scale, vector[hidden])], applied in
    the order given to the residual stream after that layer's FFN add."""
    import numpy as np
    ents = [(int(l), float(s), np.asarray(v, dtype="<f4").reshape(-1)) for l, s, v in entries]
    for l, _, v in ents:
        if v.shape[0] != hidden:
            raise SystemExit("layer %d: vector of %d, model hidden is %d" % (l, v.shape[0], hidden))
        if not 0 <= l < n_layers:
            raise SystemExit("layer %d is outside 0..%d" % (l, n_layers - 1))
    table = PNV_HDR_SIZE + len(ents) * PNV_ENTRY_SIZE
    data_off = (table + ALIGN - 1) & ~(ALIGN - 1)
    with open(path, "wb") as f:
        f.write(struct.pack(PNV_HDR_FMT, PNV_MAGIC, ADAPTER_VERSION,
                            model_name.encode()[:63], hidden, n_layers, len(ents), 0,
                            data_off, b""))
        for l, s, _ in ents:
            f.write(struct.pack(PNV_ENTRY_FMT, l, s))
        f.write(b"\0" * (data_off - table))
        for _, _, v in ents:
            f.write(v.tobytes())
    return path


def read_pnv(path):
    """-> (dict of header fields, [(layer, scale, vector)])."""
    import numpy as np
    blob = open(path, "rb").read()
    magic, version, name, hidden, n_layers, n, _rsv, data_off, _ = \
        struct.unpack(PNV_HDR_FMT, blob[:PNV_HDR_SIZE])
    if magic != PNV_MAGIC:
        raise SystemExit("%s: not a .pnv file" % path)
    if version != ADAPTER_VERSION:
        raise SystemExit("%s: .pnv version %d, this build reads %d" % (path, version, ADAPTER_VERSION))
    hdr = dict(model=_cstr(name), hidden=hidden, n_layers=n_layers, n_entries=n)
    out = []
    for i in range(n):
        o = PNV_HDR_SIZE + i * PNV_ENTRY_SIZE
        layer, scale = struct.unpack(PNV_ENTRY_FMT, blob[o:o + PNV_ENTRY_SIZE])
        v = np.frombuffer(blob, dtype="<f4", count=hidden,
                          offset=data_off + i * hidden * 4)
        out.append((layer, scale, v))
    return hdr, out


def write_pna(path, base_name, base_digest, rank, alpha, targets, type_=Q8_0):
    """Write a .pna. `targets` is [(canonical name, A[rank, cols], B[rows, rank])]
    in float; A and B are quantized to `type_` here, B zero-padded to rank_pad."""
    import numpy as np
    from . import quant
    rp = rank_pad(rank)
    blobs = []
    for name, A, B in targets:
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)
        if A.shape[0] != rank or B.shape[1] != rank:
            raise SystemExit("%s: A is %s and B is %s, rank is %d"
                             % (name, A.shape, B.shape, rank))
        if type_ != F32 and A.shape[1] % QK:
            raise SystemExit("%s: %d columns is not a multiple of %d" % (name, A.shape[1], QK))
        Bp = np.zeros((B.shape[0], rp), np.float32)
        Bp[:, :rank] = B
        blobs.append((name, quant.quantize_rows(A, type_).tobytes(),
                      quant.quantize_rows(Bp, type_).tobytes()))

    table = PNA_HDR_SIZE + len(blobs) * PNA_TGT_SIZE
    data_off = (table + ALIGN - 1) & ~(ALIGN - 1)
    cur, offs = 0, []
    for _, a, b in blobs:
        off_a = cur
        cur = (cur + len(a) + ALIGN - 1) & ~(ALIGN - 1)
        off_b = cur
        cur = (cur + len(b) + ALIGN - 1) & ~(ALIGN - 1)
        offs.append((off_a, off_b))

    with open(path, "wb") as f:
        f.write(struct.pack(PNA_HDR_FMT, PNA_MAGIC, ADAPTER_VERSION,
                            base_name.encode()[:63], bytes(base_digest),
                            rank, rp, float(alpha), len(blobs), data_off, b""))
        for (name, _, _), (off_a, off_b) in zip(blobs, offs):
            f.write(struct.pack(PNA_TGT_FMT, name.encode()[:63], type_, 0, off_a, off_b))
        f.write(b"\0" * (data_off - table))
        pos = 0
        for (_, a, b), (off_a, off_b) in zip(blobs, offs):
            f.write(b"\0" * (off_a - pos)); f.write(a); pos = off_a + len(a)
            f.write(b"\0" * (off_b - pos)); f.write(b); pos = off_b + len(b)
    return path


def read_pna(path, base=None):
    """-> (dict of header fields, {name: (A, B)}) with A and B dequantized to
    float32. Shapes are not stored, so the base .pnf supplies each target's
    column and row count; without one they come from the byte counts."""
    import numpy as np
    from . import quant
    blob = open(path, "rb").read()
    magic, version, name, digest, rank, rp, alpha, n, data_off, _ = \
        struct.unpack(PNA_HDR_FMT, blob[:PNA_HDR_SIZE])
    if magic != PNA_MAGIC:
        raise SystemExit("%s: not a .pna file" % path)
    if version != ADAPTER_VERSION:
        raise SystemExit("%s: .pna version %d, this build reads %d" % (path, version, ADAPTER_VERSION))
    hdr = dict(model=_cstr(name), digest=digest, rank=rank, rank_pad=rp,
               alpha=alpha, n_targets=n, scale=alpha / rank)
    out = {}
    for i in range(n):
        o = PNA_HDR_SIZE + i * PNA_TGT_SIZE
        nm, ty, _p, off_a, off_b = struct.unpack(PNA_TGT_FMT, blob[o:o + PNA_TGT_SIZE])
        nm = _cstr(nm)
        if base is None:
            raise SystemExit("read_pna needs the base .pnf to know each target's shape")
        d = base.by_name[nm]
        rows, cols = d.rows, d.cols
        ra, rb = row_bytes(ty, cols), row_bytes(ty, rp)
        A = quant.dequantize_rows(blob[data_off + off_a: data_off + off_a + rank * ra],
                                  ty, rank, cols)
        B = quant.dequantize_rows(blob[data_off + off_b: data_off + off_b + rows * rb],
                                  ty, rows, rp)
        out[nm] = (np.asarray(A, np.float32), np.asarray(B[:, :rank], np.float32))
    return hdr, out
