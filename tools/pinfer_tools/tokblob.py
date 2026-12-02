"""The tokenizer blob: core/tokdata.h, built here.

The converter does the awkward work once so the runtime never does it at all:
every ordinary vocab entry is mapped out of the GPT-2 byte-level alphabet back
into the raw bytes it stands for, and every merge rule is resolved from a pair
of strings into a (left_id, right_id) -> merged_id triple. BPE at run time is
then integer work over byte strings, with no unicode round trip and no string
hashing in the merge loop.

Which pre-tokenizer to run, which chat template and which ids stop a turn are
params in the .pnf table, not fields here.
"""
from __future__ import annotations

import struct

MAGIC = 0x4B4F5473          # "sTOK"
TF_ADDED = 1
TF_SPECIAL = 2
TF_BYTE = 4                 # a SentencePiece byte-fallback token, <0xHH>
TF_LSTRIP = 8               # an added token that takes the whitespace before it
TF_RSTRIP = 16              # ... and after it

HDR_FMT = "<IIII6Q"
HDR_SIZE = struct.calcsize(HDR_FMT)
assert HDR_SIZE == 64

# pre-tokenizer flavors (tok.pretok)
PRETOK_LLAMA3, PRETOK_SPARK, PRETOK_LFM2, PRETOK_GPT2, PRETOK_QWEN35 = 0, 1, 2, 3, 4
PRETOK_GRANITE42 = 5
PRETOK_K2 = 6
PRETOK_QWEN2 = 7
PRETOK_GEMMA = 8
PRETOK_COHERE = 9
PRETOK_METASPACE = 10
PRETOK_O200K = 11
# chat templates (tok.chat)
CHAT_CHATML_THINK, CHAT_SPARK, CHAT_CHATML, CHAT_LFM2, CHAT_LLAMA3, CHAT_QWEN35 = \
    0, 1, 2, 3, 4, 5
CHAT_GRANITE, CHAT_GRANITE42 = 6, 7
CHAT_CHATML_THINK_ALL = 8
CHAT_LFM2_THINK = 9
CHAT_SMOLLM3 = 10
CHAT_K2 = 11
CHAT_K2_NOBOS = 12
CHAT_MIMO = 13
CHAT_GEMMA4 = 14
CHAT_SPARK26 = 15
CHAT_GEMMA4_BOLT = 16
CHAT_COHERE = 17
CHAT_LFM3 = 18
CHAT_AION = 19
CHAT_LING3 = 20
CHAT_LFM2_REASON = 21

PRETOK_NAMES = {PRETOK_LLAMA3: "llama3", PRETOK_SPARK: "spark",
                PRETOK_LFM2: "lfm2", PRETOK_GPT2: "gpt2", PRETOK_QWEN35: "qwen35",
                PRETOK_GRANITE42: "granite42", PRETOK_K2: "k2",
                PRETOK_QWEN2: "qwen2", PRETOK_GEMMA: "gemma",
                PRETOK_COHERE: "cohere", PRETOK_METASPACE: "metaspace",
                PRETOK_O200K: "o200k"}
CHAT_NAMES = {CHAT_CHATML_THINK: "chatml+think", CHAT_SPARK: "spark",
              CHAT_CHATML: "chatml", CHAT_LFM2: "lfm2", CHAT_LLAMA3: "llama3",
              CHAT_QWEN35: "qwen35", CHAT_GRANITE: "granite",
              CHAT_GRANITE42: "granite42",
              CHAT_CHATML_THINK_ALL: "chatml+think-all", CHAT_LFM2_THINK: "lfm2+think",
              CHAT_SMOLLM3: "smollm3", CHAT_K2: "k2",
              CHAT_K2_NOBOS: "k2-nobos", CHAT_MIMO: "mimo",
              CHAT_GEMMA4: "gemma4", CHAT_SPARK26: "spark26",
              CHAT_GEMMA4_BOLT: "gemma4-bolt", CHAT_COHERE: "cohere",
              CHAT_LFM3: "lfm3", CHAT_AION: "aion", CHAT_LING3: "ling3",
              CHAT_LFM2_REASON: "lfm2+reason"}


def bytelevel_map():
    """GPT-2's byte-level alphabet: a bijection byte <-> printable codepoint.
    Inverted, because the checkpoint writes its vocab in it and we want bytes."""
    cp_to_byte = {}
    used = set()
    for b in list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)):
        cp_to_byte[b] = b
        used.add(b)
    n = 0
    for b in range(256):
        if b not in used:
            cp_to_byte[256 + n] = b
            n += 1
    return cp_to_byte


_CP2B = bytelevel_map()


def bytelevel_decode(s: str):
    """The raw bytes a byte-level vocab string stands for, or None when it
    contains a codepoint outside the alphabet — which marks it as an added
    token to be matched literally."""
    out = bytearray()
    for ch in s:
        b = _CP2B.get(ord(ch))
        if b is None:
            return None
        out.append(b)
    return bytes(out)


def sentencepiece_decode(s: str):
    """A SentencePiece vocab string as raw bytes: U+2581 is the space the
    normalizer turned it into, and <0xHH> is the byte it falls back to."""
    if len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
        try:
            return bytes([int(s[3:5], 16)]), True
        except ValueError:
            pass
    return s.replace("\u2581", " ").encode("utf-8"), False


def build(n_vocab, id_str, flags, merges, log=None, sentencepiece=False):
    """Pack the blob.

    id_str[id]  the source's string for that id (byte-level alphabet, or the
                literal text of an added token)
    flags[id]   TF_ADDED / TF_SPECIAL as the source declares them
    merges      [(a, b), ...] token strings in rank order
    sentencepiece  the vocab is SentencePiece's (Gemma), not byte-level
    """
    flags = bytearray(flags)
    index = {s: i for i, s in enumerate(id_str) if s is not None}

    pool = bytearray()
    offs = []
    for i in range(n_vocab):
        offs.append(len(pool))
        s = id_str[i]
        if s is None:
            continue
        if flags[i] & TF_ADDED:
            pool += s.encode("utf-8")
            continue
        if sentencepiece:
            raw, is_byte = sentencepiece_decode(s)
            if is_byte:
                flags[i] |= TF_BYTE
            pool += raw
            continue
        raw = bytelevel_decode(s)
        if raw is None:                 # not representable: match it literally
            flags[i] |= TF_ADDED
            pool += s.encode("utf-8")
        else:
            pool += raw
    offs.append(len(pool))

    triples = bytearray()
    n_merges = 0
    for a, b in merges:
        ia = index.get(a)
        ib = index.get(b)
        iab = index.get(a + b)
        if ia is None or ib is None or iab is None:
            continue
        triples += struct.pack("<III", ia, ib, iab)
        n_merges += 1

    # added ids, longest string first, so greedy literal matching finds the
    # longest token at a position; ties keep vocab order (a stable sort).
    added = [i for i in range(n_vocab) if flags[i] & TF_ADDED]
    added.sort(key=lambda i: -(offs[i + 1] - offs[i]))

    sz_off = (n_vocab + 1) * 4
    sz_flg = n_vocab
    total = HDR_SIZE
    off_offsets = total
    total += sz_off
    off_flags = total
    total += sz_flg
    total = (total + 7) & ~7
    off_merges = total
    total += len(triples)
    off_added = total
    total += len(added) * 4
    off_strings = total
    total += len(pool)

    blob = bytearray(total)
    blob[0:HDR_SIZE] = struct.pack(HDR_FMT, MAGIC, n_vocab, n_merges, len(added),
                                   off_offsets, off_flags, off_merges, off_added,
                                   off_strings, len(pool))
    blob[off_offsets:off_offsets + sz_off] = struct.pack("<%dI" % (n_vocab + 1), *offs)
    blob[off_flags:off_flags + sz_flg] = bytes(flags)
    blob[off_merges:off_merges + len(triples)] = triples
    blob[off_added:off_added + len(added) * 4] = struct.pack("<%dI" % len(added), *added)
    blob[off_strings:off_strings + len(pool)] = pool
    if log:
        log("  tokenizer: %d tokens, %d merges, %d added, %.1f KB strings"
            % (n_vocab, n_merges, len(added), len(pool) / 1024.0))
    return bytes(blob)


def parse(blob):
    """Read a blob back: the summary `info` prints, and the token strings the
    stop-token report needs."""
    magic, n_vocab, n_merges, n_added, off_offsets, off_flags, off_merges, \
        off_added, off_strings, strings_size = struct.unpack(HDR_FMT, blob[:HDR_SIZE])
    if magic != MAGIC:
        raise SystemExit("tokenizer blob: bad magic")
    offs = struct.unpack_from("<%dI" % (n_vocab + 1), blob, off_offsets)
    flags = blob[off_flags:off_flags + n_vocab]
    added = struct.unpack_from("<%dI" % n_added, blob, off_added) if n_added else ()
    return {
        "n_vocab": n_vocab, "n_merges": n_merges, "n_added": n_added,
        "strings_size": strings_size, "offs": offs, "flags": flags, "added": added,
        "pool": blob[off_strings:off_strings + strings_size],
        "off_merges": off_merges,
    }


def piece(tok, i):
    return bytes(tok["pool"][tok["offs"][i]:tok["offs"][i + 1]])
