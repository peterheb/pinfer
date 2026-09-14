"""A minimal GGUF reader: metadata, the token/merge arrays, and raw tensor rows.

The `gguf` pip package would do the metadata, but the converter's whole point
is to move the authors' *quantized integers* across untouched, which means
reading block bytes at a known offset and never letting a library decide to
dequantize them on the way past. That is about a hundred lines, so it lives
here and the block formats live in quant.py where the repacks can use them.
"""
from __future__ import annotations

import mmap
import struct

import numpy as np

from . import quant

(V_U8, V_I8, V_U16, V_I16, V_U32, V_I32, V_F32, V_BOOL, V_STR, V_ARR,
 V_U64, V_I64, V_F64) = range(13)

_SCALAR = {V_U8: "<B", V_I8: "<b", V_U16: "<H", V_I16: "<h", V_U32: "<I",
           V_I32: "<i", V_F32: "<f", V_BOOL: "<B", V_U64: "<Q", V_I64: "<q", V_F64: "<d"}


class Tensor:
    __slots__ = ("name", "dims", "type", "offset")

    def __init__(self, name, dims, type_, offset):
        self.name, self.dims, self.type, self.offset = name, dims, type_, offset

    @property
    def cols(self):
        """ggml dims are fastest-varying first, so dims[0] is the row length."""
        return self.dims[0]

    @property
    def rows(self):
        return self.dims[1] if len(self.dims) > 1 else 1

    @property
    def type_name(self):
        return quant.GGML_NAMES.get(self.type, "type%d" % self.type)


class Gguf:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self.map = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.buf = memoryview(self.map)
        p = 0
        magic, self.version, n_tensors, n_kv = struct.unpack_from("<IIQQ", self.buf, 0)
        if magic != 0x46554747:
            raise SystemExit("%s: not a GGUF file" % path)
        if self.version not in (2, 3):
            raise SystemExit("%s: GGUF version %d unsupported" % (path, self.version))
        p = 24
        self.kv = {}
        for _ in range(n_kv):
            key, p = self._str(p)
            vtype, = struct.unpack_from("<I", self.buf, p)
            p += 4
            val, p = self._value(vtype, p)
            self.kv[key] = val
        self.tensors = []
        self.by_name = {}
        for _ in range(n_tensors):
            name, p = self._str(p)
            nd, = struct.unpack_from("<I", self.buf, p)
            p += 4
            dims = struct.unpack_from("<%dQ" % nd, self.buf, p)
            p += 8 * nd
            ttype, off = struct.unpack_from("<IQ", self.buf, p)
            p += 12
            t = Tensor(name, dims, ttype, off)
            self.tensors.append(t)
            self.by_name[name] = t
        align = self.kv.get("general.alignment", 32)
        self.data_off = (p + align - 1) & ~(align - 1)

    # -- metadata -----------------------------------------------------------
    def _str(self, p):
        n, = struct.unpack_from("<Q", self.buf, p)
        p += 8
        return bytes(self.buf[p:p + n]).decode("utf-8", "replace"), p + n

    def _value(self, vtype, p):
        if vtype == V_STR:
            return self._str(p)
        if vtype == V_ARR:
            etype, n = struct.unpack_from("<IQ", self.buf, p)
            p += 12
            if etype == V_STR:
                # Strings are length-prefixed and not NUL-terminated; index the
                # offsets and materialize lazily, because a 130k-entry vocab
                # decoded eagerly costs more than the rest of the conversion.
                start = p
                offs = np.empty(n + 1, np.int64)
                for i in range(n):
                    offs[i] = p
                    ln, = struct.unpack_from("<Q", self.buf, p)
                    p += 8 + ln
                offs[n] = p
                return _StrArray(self.buf, offs), p
            fmt = _SCALAR[etype]
            sz = struct.calcsize(fmt)
            a = np.frombuffer(self.buf, dtype=np.dtype(fmt[1:]), count=n, offset=p)
            return a, p + n * sz
        fmt = _SCALAR[vtype]
        v, = struct.unpack_from(fmt, self.buf, p)
        return v, p + struct.calcsize(fmt)

    def u64(self, key, default=None):
        v = self.kv.get(key, default)
        return None if v is None else int(v)

    def f32(self, key, default=None):
        v = self.kv.get(key, default)
        return None if v is None else float(v)

    def str(self, key, default=None):
        return self.kv.get(key, default)

    @property
    def arch(self):
        return self.kv.get("general.architecture", "?")

    # -- tensors ------------------------------------------------------------
    def row_bytes(self, t):
        return quant.ggml_row_bytes(t.type, t.cols)

    def rows(self, t, index=None):
        """Raw block bytes as [rows, row_bytes] uint8. `index` selects and
        reorders rows (the q/k un-permutation), reading them in one gather."""
        rb = self.row_bytes(t)
        base = self.data_off + t.offset
        a = np.frombuffer(self.buf, dtype=np.uint8, count=t.rows * rb, offset=base)
        a = a.reshape(t.rows, rb)
        return a if index is None else a[index]

    def close(self):
        # Views handed out (token arrays, tensor rows) may still be live; the
        # mapping goes when the last of them does.
        try:
            self.map.close()
        except BufferError:
            pass
        self.f.close()


class _StrArray:
    """A GGUF string array, decoded on demand."""

    def __init__(self, buf, offs):
        self.buf, self.offs = buf, offs

    def __len__(self):
        return len(self.offs) - 1

    def raw(self, i):
        p = int(self.offs[i])
        n, = struct.unpack_from("<Q", self.buf, p)
        return bytes(self.buf[p + 8:p + 8 + n])

    def __getitem__(self, i):
        return self.raw(i).decode("utf-8", "replace")

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]
