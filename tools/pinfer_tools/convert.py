"""convert: a checkpoint or an official GGUF into a .pnf.

Two inputs, and the difference between them is the point:

    pinfer-tools convert <hf-dir>    out.pnf    quantize the bf16 checkpoint
    pinfer-tools convert <file.gguf> out.pnf    carry the authors' quant across

The GGUF path is the interesting one. Q4_K_M is not a uniform 4-bit format: it
promotes attn_v, ffn_down and the output projection on roughly half the layers
to Q6_K. That allocation was chosen with information we do not have, so this
reproduces it (Q4_K -> q4_1 with the nibbles untouched, Q6_K -> q8_0 which is
finer than what it came from) rather than inventing its own. Measured at ~5%
perplexity over a uniform q4_1 quantized here from bf16, and at 9.69% (t 6.62,
2048 paired positions) on K2-Horizon-0.9B, whose weights are unusually
quantisation-sensitive: q4_1 from bf16 is +12.15% over f32 where the same
model's repacked Q4_K_M is +2.24%.

The repack is not free in bytes. Q4_K is 4.5 bits a weight and q4_1 is 5.0;
Q6_K is 6.5625 and q8_0 is 8.5. K2-Horizon-0.9B goes from a 666 MB GGUF at
4.923 bits to a 772 MB .pnf at 5.716 - 7.4% larger than the flat q4_1 build
it beats.

`--type` is the way out of that, as a ladder of how much of the source's own
quantization the file carries:

    --type q4_1   both K-quants repacked down     772 MB   +2.08% over f32
    --type q4_k   Q4_K super-blocks kept whole    718 MB   +2.18%
    --type q6_k   Q6_K kept as well               665 MB   +1.97%

(K2-Horizon-0.9B, from a 666 MB GGUF, paired nll over 2048 positions.) The
last of those carries the GGUF across entire - the converter prints *100.0%
of the weight bytes carry the source's own quantization* - and it is the only
step of the three that moves quality in the right direction, because
Q4_K -> q4_1 rounds an effective scale into fp16 at 2^-11 against a
quantisation step of 1/15 (a tie, t 0.95) while Q6_K -> q8_0 collapses two
16-weight scales into one 32-weight scale, which is not free however many
levels q8_0 has.

On a Pi 5, q4_k measured -7.5% of a decode token against the q4_1 repack and
+4.1% of prefill; q6_k a further -3.9% of decode against q4_k. See
backend/neon-dp/CLIMB.md for the prefill side, which is the interesting half.

Both K-quants started as **passthrough types and not quantisers**, taking a
GGUF that already carried those tensors. That changed on 2026-09-16, when the
fleet-wide cost of q4_1 was measured (README: "What each model is quantized
to"): kquant.py is a bf16 -> Q4_K/Q6_K encoder with llama.cpp's own scale
search and an optional importance matrix, because what makes a K-quant
worth having is llama.cpp's iterative per-sub-block scale search and not the
block layout.

`--type q4_0` is a rung of its own, for the other kind of publisher file.
LFM2.5's QAD GGUFs are Q4_0, and Q4_0 is `d*(q-8)` where q4_1 is `q*D + M`, so
`D = d`, `M = -8d` and the q4_1 repack is exact - it just spends an fp16 per
block on a min that is a fixed multiple of the scale beside it. 20 bytes per
32 weights where the publisher used 18. `--type q4_0` keeps the 18: same
integers, same d, the scales split out to the front of the row so the quant
run stays 16-byte aligned, and ggml's nibble order untouched. It is a
passthrough and nothing else - a Q4_0 GGUF at `--type q4_0` keeps its Q4_0
tensors and takes every other tensor the route it always did (Q6_K -> q8_0,
F32 -> f32) - and there is no bf16 -> Q4_0 encoder, because a 4-bit encoder
with a scale search is what `--type q4_k` already is.

Three things have to be right for the result to be usable, and all three have
been wrong at some point in this converter's history:

  * llama.cpp permutes q_proj and k_proj rows when it writes a `llama` GGUF,
    because ggml rotates adjacent lanes there where HuggingFace rotates the two
    halves of a head against each other. Undo it on the way in. Whether it
    permuted at all is per-architecture and is the `GGUF_LLAMA_ARCHS` flag --
    the K2-Horizon GGUFs are written with the NEOX rotation and are not
    permuted. Getting this wrong is not subtle in the weights and *is* subtle
    in the output: the model still writes fluent sentences. `pinfer-tools
    compare` against a safetensors conversion is what catches it.
  * fp16 subnormals: ggml stores a Q6_K super-scale as one, and an exponent
    that is off by one halves a whole tensor. numpy's float16 is correct here.
  * stop tokens. A GGUF carries one eos id; a ChatML model ends its turn with
    another, and generation sails past the end of the turn without it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys

import numpy as np

from . import kquant, arch_ling3, arch_lfm2, arch_qwen35, cardmeta, gendefaults, granite, pnf, quant, rope, tokblob
from .gguf_reader import Gguf

CHUNK_BYTES = 1 << 26          # rows per pass, in source bytes: cache-friendly, not clever

# The image-token budget a file with a vision tower carries (v.max_tokens):
# the most tokens one image is resized to. The checkpoint's processor allows
# 16384, which a Pi 5 would spend minutes encoding. 256 is measured on
# answers and time (README, "Qwen3.5's image encoder, measured on what it
# is for"; tests/visionsample.py on Qwen3.5-0.8B, 419 checked questions):
# below it every category loses (144: 80.9 -> 74.0% right, the OCR ladder
# 85 -> 68%); above it only text in photos larger than 512 x 512 gains
# (scene text 56 -> 65% at 576, 13 answers gained and 6 lost) for 2.9x the
# time per image on pi5-8gb (2.4 -> 7.0 s, encode and prefill), and 1024
# reads no better than 576. A user reading signs passes --image-tokens.
# The history of the number: first set from time alone, on pi5c (neon-dp, 4
# threads, one 2739x3455 photo, best of 3, 2026-10-14) Qwen3.5-0.8B's q8_0
# tower encoded 56 / 238 / 546 / 980 / 2226 tokens in 0.23 / 2.2 / 13.6 / 48
# / 271 s, which set 256 here as the last rung that answers in seconds. The
# attention was the time past it, at 6-10 GMAC/s against the matmuls' 153;
# since the encoder's block path (core/forward.c, backend/neon-dp/CLIMB.md
# v1-v4) the same rungs take 0.20 / 1.12 / 3.87 / 10.5 / 49 s (f32 tower:
# 1.04 / 4.9 / 12.8 / 26 / 85 s), and the text prefill of the image's tokens
# 0.32 / 1.28 / 2.98 / 5.5 / 13.4 s beside them.
VISION_TOKENS = 256
# An OCR file reads whole pages, so its budget is its own: the smallest that
# scores within a point of the page's own size and that pairing by page cannot
# tell apart, on 210 olmOCR-bench pages rendered at 2048 px on the long edge
# (about 3000 image tokens each), scored without the headers-and-footers file.
#   Xiaomi-OCR-0: 85.2 at the page's own size, 84.2 at 2304 (t 1.86), 82.8 at
#     1296 (t 3.85), 73.9 at 784. On a Pi 5, 2304 puts the first token 64 s
#     after the page instead of 114 s (README, "Xiaomi-OCR-0").
#   OvisOCR3: 82.3 at the page's own size, 82.0 at 2304 (t 0.55), 77.7 at 1296
#     (t 4.51); at 2304 its layout finds as many of 40 OmniDocBench pages'
#     blocks (recall -0.001, t -0.09).
#   LightOnOCR-3: 84.0 at the page's own size, 82.3 at 2304 (t 2.29), 82.5 at
#     1296 (1.5 points down, t 1.47), and at 2304 its layout draws boxes where
#     there are no blocks (precision -0.021, t -2.26). So it reads a page at
#     its own size, up to a 2048-px square, as its card's pages are.
#   (README, "LightOnOCR-3 and OvisOCR3".)
OCR_VISION_TOKENS = {"xiaomi-ocr": 2304, "ovisocr": 2304, "lightonocr": 4096}


def log(msg):
    print(msg, file=sys.stderr)


# ------------------------------------------------------------ row order ----

def unpermute_index(rows: int, head_dim: int) -> np.ndarray:
    """llama.cpp's q/k row permutation, undone.

        dest row r = a*hd + b*(hd/2) + c      (HuggingFace order)
        src  row g = a*hd + c*2     + b       (ggml order)

    It is a permutation of rows — each row of q_proj/k_proj is one output lane
    of one head — so it costs nothing but an index. Note it is per head, with
    n_head for q and n_head_kv for k; head_dim is the same for both.
    """
    r = np.arange(rows, dtype=np.int64)
    a, rem = r // head_dim, r % head_dim
    b, c = rem // (head_dim // 2), rem % (head_dim // 2)
    return a * head_dim + c * 2 + b


# --------------------------------------------------------------- sources ---

class Safetensors:
    """The shards of an HF checkpoint, mmap'd; rows converted to f32 on demand."""

    def __init__(self, path):
        files = []
        idx = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(idx):
            wm = json.load(open(idx))["weight_map"]
            seen = []
            for f in wm.values():
                if f not in seen:
                    seen.append(f)
            files = [os.path.join(path, f) for f in sorted(seen)]
        else:
            for cand in ("model.safetensors", "model-00000-of-00001.safetensors"):
                if os.path.exists(os.path.join(path, cand)):
                    files = [os.path.join(path, cand)]
                    break
        if not files:
            raise SystemExit("%s: no safetensors found" % path)
        self.files = []             # what the metadata table hashes, in read order
        self.index = {}
        self.maps = []
        for fn in files:
            self.add_file(fn)
        # A checkpoint saved from the bare body rather than the *ForCausalLM
        # wrapper - Qwen3-Embedding is one - names its tensors without the
        # `model.` the converters ask for, and has no lm_head at all. The
        # names are the same otherwise, so they are entered a second time
        # under the prefix and nothing downstream learns the difference.
        if not any(n.startswith("model.") for n in self.index):
            for n in list(self.index):
                self.index["model." + n] = self.index[n]
            log("  bare-body checkpoint: tensors carry no `model.` prefix")
        log("  %d safetensors shard(s), %d tensors" % (len(files), len(self.index)))

    def add_file(self, fn, prefix=""):
        """One more safetensors file, its tensors entered under `prefix`: a
        head that ships beside the shards (K2-Type's pointer_head)."""
        m = np.memmap(fn, dtype=np.uint8, mode="r")
        hlen = int(np.frombuffer(m[:8].tobytes(), dtype="<u8")[0])
        hdr = json.loads(m[8:8 + hlen].tobytes())
        base = 8 + hlen
        self.files.append(fn)
        self.maps.append(m)
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            self.index[prefix + name] = (m, meta["dtype"], tuple(meta["shape"]),
                                         base + meta["data_offsets"][0])

    def has(self, name):
        return name in self.index

    def shape(self, name):
        if name not in self.index:
            raise SystemExit("missing tensor %s" % name)
        return self.index[name][2]

    def rows(self, name, r0, r1, col0=0, col1=None, cols=None):
        m, dtype, shape, off = self.index[name]
        if cols is None:
            cols = shape[1] if len(shape) > 1 else shape[0]
        if col1 is None:
            col1 = cols
        esz = 2 if dtype in ("BF16", "F16") else 4
        raw = m[off + r0 * cols * esz: off + r1 * cols * esz]
        if dtype == "BF16":
            a = quant.bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
        elif dtype == "F16":
            a = quant.f16_to_f32(np.frombuffer(raw, dtype="<u2"))
        elif dtype == "F32":
            a = np.frombuffer(raw, dtype="<f4")
        else:
            raise SystemExit("%s: unsupported dtype %s" % (name, dtype))
        return a.reshape(r1 - r0, cols)[:, col0:col1]


# ------------------------------------------------------------- producers ---

def _chunked(rows, cols, dst_type, fill):
    out = np.empty((rows, pnf.row_bytes(dst_type, cols)), np.uint8)
    step = max(1, CHUNK_BYTES // max(cols * 4, 1))
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        out[r0:r1] = fill(r0, r1)
    return out.tobytes()


def st_producer(src: Safetensors, name, rows, cols, dst_type, col0=0, col1=None,
                flat=False, scale=1.0, qw=None):
    """`scale` multiplies every element on the way through. It is there for
    Granite, whose four config scalars fold into the weights (granite.py), and
    it is free: a uniform factor moves a quantized row's own scale and leaves
    its integers where they were."""
    def fill(r0, r1):
        n = cols if flat else None
        a = src.rows(name, r0, r1, col0, col1, n)
        return kquant.quantize_rows(a if scale == 1.0 else a * scale, dst_type, qw)
    return lambda: _chunked(rows, cols, dst_type, fill)


def gguf_producer(g: Gguf, t, rows, cols, dst_type, index=None):
    def fill(r0, r1):
        sel = index[r0:r1] if index is not None else slice(r0, r1)
        raw = g.rows(t, sel)
        n = r1 - r0
        packed = quant.repack(raw, t.type, dst_type, n, cols)
        if packed is None:
            packed = kquant.quantize_rows(quant.dequantize_ggml(raw, t.type, n, cols), dst_type)
        return packed
    return lambda: _chunked(rows, cols, dst_type, fill)


# ---------------------------------------------------------------- output ---

class Build:
    """The tensor table and the param table, accumulated in write order."""

    def __init__(self, arch, name, weight_type, quant_source, opt=None):
        self.arch, self.name = arch, name
        self.weight_type, self.quant_source = weight_type, quant_source
        self.opt = opt              # asked for the metadata table once it is filled
        self.meta = {}
        self.derived_meta = {}      # keys a converter learns from the checkpoint
        self.params = []
        self.tensors = []
        self.preserved = 0
        self.total = 0

    def u32(self, key, v):
        self.params.append(pnf.Param(key, pnf.PARAM_U32, int(v)))

    def i32(self, key, v):
        self.params.append(pnf.Param(key, pnf.PARAM_I32, int(v)))

    def f32(self, key, v):
        self.params.append(pnf.Param(key, pnf.PARAM_F32, float(v)))

    def gen(self, pairs):
        """The gen.* block from gendefaults.py, written last so that a file
        retagged later has the same param table as a freshly converted one."""
        for k, v in pairs:
            self.i32(k, v) if isinstance(v, int) else self.f32(k, v)
        if pairs:
            log("  gen defaults: %s" % gendefaults.describe(pairs))

    def descs(self):
        return [d for d, _ in self.tensors]

    def chat_id(self):
        return next((p.value for p in self.params if p.key == "tok.chat"), -1)

    def shape(self):
        """The params so far as a dict: the geometry gendefaults tells sizes
        apart by, since the name is often only a directory's."""
        return {p.key: p.value for p in self.params}

    def tensor(self, name, type_, dims, produce, preserved=False):
        d = pnf.TensorDesc(name, type_, dims)
        nb = pnf.tensor_bytes(type_, d.rows, d.cols)
        self.total += nb
        if preserved:
            self.preserved += nb
        self.tensors.append((d, produce))

    def stop_tokens(self, bos, eos_list):
        eos = []
        for e in eos_list:
            if e is not None and int(e) >= 0 and int(e) not in eos and len(eos) < 4:
                eos.append(int(e))
        self.i32("tok.bos", -1 if bos is None else bos)
        self.u32("tok.n_eos", len(eos))
        for i in range(4):
            self.i32("tok.eos%d" % i, eos[i] if i < len(eos) else -1)
        return eos

    def write(self, out_path, tok_blob):
        # Late, because the parameter count and the types the two big matrices
        # ended up as are only known now that the table is complete.
        self.meta = self.opt.metadata(self) if self.opt else {}
        for k, v in self.derived_meta.items():
            self.meta.setdefault(k, v)

        def progress(i, n, d):
            if i % 16 == 0 or i == n - 1:
                sys.stderr.write("\r  writing %d/%d  %s        " % (i + 1, n, d.name))
                sys.stderr.flush()
        size, digest = pnf.write_pnf(out_path, self.arch, self.name, self.params,
                                     self.tensors, tok_blob, self.weight_type,
                                     self.quant_source, progress, meta=self.meta)
        sys.stderr.write("\r" + " " * 60 + "\r")
        if self.quant_source == pnf.SRC_GGUF:
            log("  %.1f%% of the weight bytes carry the source's own quantization"
                % (100.0 * self.preserved / max(self.total, 1)))
        log("  wrote %s: %.2f GB, %d tensors, digest %s"
            % (out_path, size / 1e9, len(self.tensors), digest[:16]))
        return size


# --------------------------------------------------------- type policies ---

def parse_type(s):
    if s not in pnf.TYPE_IDS or s == "bf16":
        raise SystemExit(
            "unknown type %r (want q4_1, q4_0, q4_k, q6_k, q8_0 or f32)" % s)
    return pnf.TYPE_IDS[s]


def gguf_pick(ggml_type, wtype):
    """What a GGUF tensor becomes. The source's own decision is kept wherever
    pinfer has a type that can hold it exactly."""
    if ggml_type == quant.GGML_F32:
        return pnf.F32
    # --type is a ladder of how much of the source's own quantization the
    # file is willing to carry: q4_1 repacks both K-quants down, q4_k keeps
    # Q4_K whole, q6_k keeps both. Nothing below q4_k is ever a quantizer.
    if ggml_type == quant.GGML_Q4_K and wtype in (pnf.Q4_K, pnf.Q6_K):
        return pnf.Q4_K        # copied whole, six-bit scales and all
    if ggml_type == quant.GGML_Q6_K and wtype == pnf.Q6_K:
        return pnf.Q6_K        # likewise, 6.5625 bits instead of q8_0's 8.5
    # q4_0 is not on that ladder: it is the same four bits the source already
    # has, kept at 18 bytes a block instead of repacked into q4_1's 20.
    if ggml_type == quant.GGML_Q4_0 and wtype == pnf.Q4_0:
        return pnf.Q4_0        # same d, same nibbles, the min recomputed
    if ggml_type in (quant.GGML_Q4_K, quant.GGML_Q4_0, quant.GGML_Q4_1):
        return pnf.Q4_1
    if ggml_type == quant.GGML_Q8_0:
        return pnf.Q8_0
    if ggml_type == quant.GGML_Q6_K:
        return pnf.Q8_0        # finer than what it came from, and 8.5 bits
    if wtype in (pnf.Q4_K, pnf.Q6_K):
        raise SystemExit(
            "--type %s: this GGUF has a %s tensor, which has to be quantized "
            "here, and there is no quantiser for a K-quant. Use a Q4_K_M "
            "GGUF, or --type q4_1."
            % (pnf.TYPE_NAMES[wtype], quant.GGML_NAMES.get(ggml_type, ggml_type)))
    if wtype == pnf.Q4_0:
        raise SystemExit(
            "--type q4_0: this GGUF has a %s tensor, which has to be quantized "
            "here, and q4_0 is a passthrough for a Q4_0 source - there is no "
            "encoder. Use --type q4_1, or --type q4_k for a K-quant GGUF."
            % quant.GGML_NAMES.get(ggml_type, ggml_type))
    return wtype               # f16/bf16: nothing to keep


def check_carries(wtype, census, path):
    """`--type q4_0` on a GGUF with no Q4_0 in it would silently produce a
    q4_1 file whose header says q4_0. The K rungs cannot make that mistake -
    they refuse per tensor on anything they cannot hold - but q4_0 takes
    Q6_K -> q8_0 and F32 -> f32 exactly as today, so nothing on the per-tensor
    path notices. The census does."""
    if wtype != pnf.Q4_0:
        return
    if not any(dst == pnf.Q4_0 for _, dst in census):
        raise SystemExit(
            "--type q4_0: %s carries no Q4_0 tensor, so this would be an "
            "ordinary q4_1 file with q4_0 in its header. q4_0 is a "
            "passthrough for a Q4_0 GGUF (LFM2.5's QAD files); use --type "
            "q4_1, or --type q4_k for a K-quant GGUF." % path)


def values_preserved(ggml_type, dst):
    """Did the source's integers survive, or were they decoded and re-rounded?
    Q6_K -> q8_0 involves a rounding, and the percentage printed should say so."""
    # Q4_0 and Q8_0 to f32 too: an f16 scale times a small integer is exact
    # in f32, which is how LFM3's head gate, Q4_0 in its QAD file, is kept
    return ((ggml_type == quant.GGML_Q4_K and dst == pnf.Q4_K) or
            (ggml_type == quant.GGML_Q6_K and dst == pnf.Q6_K) or
            (ggml_type == quant.GGML_Q4_K and dst == pnf.Q4_1) or
            (ggml_type == quant.GGML_Q4_0 and dst == pnf.Q4_1) or
            (ggml_type == quant.GGML_Q4_0 and dst == pnf.Q4_0) or
            (ggml_type == quant.GGML_Q8_0 and dst == pnf.Q8_0) or
            (ggml_type in (quant.GGML_Q4_0, quant.GGML_Q8_0) and dst == pnf.F32) or
            (ggml_type == quant.GGML_F32 and dst == pnf.F32))


# ------------------------------------------------------------ tokenizers ---

# Pre-tokenizer flavors are hand-coded in the engine and chosen here by
# inspecting what the checkpoint actually declares, not by model name.
def is_metaspace(pre):
    """Metaspace(U+2581) that puts one in front of every run and splits
    before each: prepend_scheme "always" and split true, or the legacy
    add_prefix_space true that tokenizers reads as the same (mmBERT). The
    "first" scheme, which prefixes only the input's first run, is another
    tokenizer and is refused by not matching."""
    if pre.get("type") != "Metaspace" or pre.get("replacement") != "\u2581":
        return False
    scheme = pre.get("prepend_scheme") or ("always" if pre.get("add_prefix_space", True) else "never")
    return scheme == "always" and pre.get("split", True)


def is_sentencepiece_bpe(tj):
    """Gemma's tokenizer.json: a Replace(" " -> U+2581) normalizer, BPE with
    byte fallback, and at most a Split on " " that the normalizer has already
    left nothing to cut - or mmBERT's Metaspace in its place (is_metaspace)."""
    norm = tj.get("normalizer") or {}
    model = tj.get("model") or {}
    pre = tj.get("pre_tokenizer") or {}
    return (norm.get("type") == "Replace"
            and (norm.get("pattern") or {}).get("String") == " "
            and norm.get("content") == "\u2581"
            and model.get("type") == "BPE" and model.get("byte_fallback")
            and (not pre or is_metaspace(pre)
                 or (pre.get("type") == "Split"
                     and (pre.get("pattern") or {}).get("String") == " ")))


# Cohere's two Splits, as North's tokenizer.json writes them. The engine's
# flavor is these two regexes and nothing near them, so they are matched
# whole: o200k's alternation also holds "'s|'t|'re" and "\p{N}{1,3}", and a
# test by fragment would take it for LFM2's.
COHERE_DIGITS = r"\d{1,3}(?=(?:\d{3})*\b)"
O200K = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
         r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
         r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
         r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
         r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def is_cohere_pretok(tj):
    """Split(COHERE_DIGITS) then Split(O200K), both Isolated, then a
    ByteLevel that only maps bytes, and no normalizer (core/tokenizer.c,
    PN_PRETOK_COHERE)."""
    pre = tj.get("pre_tokenizer") or {}
    st = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if tj.get("normalizer") or not st or len(st) != 3:
        return False
    def split(s, rx):
        return (s.get("type") == "Split" and (s.get("pattern") or {}).get("Regex") == rx
                and s.get("behavior") == "Isolated" and not s.get("invert"))
    return (split(st[0], COHERE_DIGITS) and split(st[1], O200K)
            and st[2].get("type") == "ByteLevel" and not st[2].get("use_regex")
            and not st[2].get("add_prefix_space"))


def is_o200k_pretok(tj):
    """Split(O200K) alone, then a ByteLevel that only maps bytes, and no
    normalizer: o200k_base, as Aion's tokenizer.json writes it (core/
    tokenizer.c, PN_PRETOK_O200K). Aion's Split keeps the matches and removes
    the gaps (invert, Removed) where North's isolates them; the alternation
    matches every character, so the gaps are empty and either spelling is
    this flavour."""
    pre = tj.get("pre_tokenizer") or {}
    st = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if tj.get("normalizer") or not st or len(st) != 2:
        return False
    sp = st[0]
    keeps = ((sp.get("behavior") == "Removed" and sp.get("invert"))
             or (sp.get("behavior") == "Isolated" and not sp.get("invert")))
    return (sp.get("type") == "Split" and (sp.get("pattern") or {}).get("Regex") == O200K
            and keeps and st[1].get("type") == "ByteLevel"
            and not st[1].get("use_regex") and not st[1].get("add_prefix_space"))


def pretok_from_json(tj, path):
    if is_sentencepiece_bpe(tj):
        if is_metaspace(tj.get("pre_tokenizer") or {}):
            return tokblob.PRETOK_METASPACE
        return tokblob.PRETOK_GEMMA
    if is_cohere_pretok(tj):
        return tokblob.PRETOK_COHERE
    if is_o200k_pretok(tj):
        return tokblob.PRETOK_O200K
    pre = tj.get("pre_tokenizer") or {}
    stages = pre.get("pretokenizers", []) if pre.get("type") == "Sequence" else [pre]
    kinds = [s.get("type") for s in stages]
    regexes = [(s.get("pattern") or {}).get("Regex", "") for s in stages]
    digits = any(k == "Digits" for k in kinds)
    byte_regex = any(k == "ByteLevel" and s.get("use_regex") for k, s in zip(kinds, stages))
    # LFM2.5-VL-3B's tokenizer.json writes LFM2's rule a second way: the
    # contractions as '(?i:[sdmt]|ll|ve|re), and `\s*[\r\n]`, `\s` for
    # `\s*[\r\n]+`, `\s+`. Each pair matches the same strings (the first
    # takes the longest whitespace run that ends in a newline either way; the
    # second only runs where `\s+(?!\S)` failed, on one blank before a
    # non-blank), and tests/tokcheck.py --fuzz agrees id for id.
    alternation = any("'s|'t|'re" in r or "'(?i:[sdmt]|ll|ve|re)" in r for r in regexes)
    # Spark's alternation shares no branch with the llama-3 one: no
    # contractions, a punctuation-and-symbol class where llama-3 writes
    # "anything that is not a letter or a digit", and a CJK Split of its own
    # ahead of it. Keying off the contraction list would never fire here.
    spark_alt = any("[\\p{P}\\p{S}]+" in r for r in regexes)
    split123 = any(r == "\\p{N}{1,3}" for r in regexes)
    # Qwen3.5 writes the llama-3 alternation with \p{M} folded into the letter
    # and symbol classes and a bare \p{N} that matches one numeral, and no
    # digit Split in front of it.
    qwen35_alt = any("[\\p{L}\\p{M}]+" in r and "'s|'t|'re" in r for r in regexes)
    # K2-Horizon writes the word branch as an explicit alternation with the two
    # zero-width joiners in it, and leaves the symbol class as LFM2 has it. The
    # digit rule is LFM2's, so without this test it would be taken for LFM2 and
    # be wrong on every combining mark and every ZWJ - and on nothing else.
    k2_alt = any("(?:\\p{L}|\\p{M}|\\u200C|\\u200D)+" in r for r in regexes)
    # Qwen2/Qwen3 write the same alternation as Qwen3.5 but without the marks:
    # `\p{L}+` and a bare `\p{N}` that takes one numeral, no digit Split.
    qwen2_alt = any("\\p{L}+|\\p{N}|" in r and "'s|'t|'re" in r for r in regexes)
    # Ling 3.0 writes Qwen2's rule LFM2.5-VL's way (the contractions as
    # '(?i:[sdmt]|ll|ve|re), `\s*[\r\n]` for `\s*[\r\n]+`) and with two
    # possessive quantifiers, `?+` and `++`. A possessive optional class before
    # `\p{L}+` gives back nothing a backtrack would have used: the class
    # excludes letters, so where it matched, the letters that follow are the
    # only way the branch can succeed with or without it. tests/tokcheck.py
    # --fuzz is what says so for the whole rule.
    qwen2_alt = qwen2_alt or any("[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}|" in r
                                 and "'(?i:[sdmt]|ll|ve|re)" in r for r in regexes)
    if split123 and spark_alt and digits:
        return tokblob.PRETOK_SPARK          # the 4-stage variant
    if qwen35_alt and not split123 and not digits:
        return tokblob.PRETOK_QWEN35
    if k2_alt and not split123 and not digits:
        return tokblob.PRETOK_K2
    if qwen2_alt and not qwen35_alt and not split123 and not digits:
        return tokblob.PRETOK_QWEN2
    if split123 and alternation:
        return tokblob.PRETOK_LLAMA3         # Split(\\p{N}{1,3}) + the llama-3 alternation
    if alternation and any("\\p{N}{1,3}" in r for r in regexes):
        # LFM2 folds the digit rule *into* the alternation instead of splitting
        # first, so up to three digits group only when nothing else matched.
        return tokblob.PRETOK_LFM2
    if digits and byte_regex:
        # Digits(individual_digits) then ByteLevel's own GPT-2 alternation:
        # no \p{N}{1,3} stage, so digits never group.
        return tokblob.PRETOK_GPT2
    if byte_regex and not digits and not alternation:
        # one bare ByteLevel(use_regex=true) and nothing else: the same GPT-2
        # alternation with no digit Split in front of it, so a digit run
        # reaches BPE whole (Granite 4.2).
        return tokblob.PRETOK_GRANITE42
    raise SystemExit("%s: pre_tokenizer %s is not one of the hand-coded flavours "
                     "(see core/tokdata.h); add it there first" % (path, kinds))


def tokenizer_from_json(path, n_vocab):
    tj = json.load(open(path))
    model = tj["model"]
    vocab = model["vocab"]
    id_str = [None] * n_vocab
    flags = bytearray(n_vocab)
    for s, i in vocab.items():
        if 0 <= i < n_vocab:
            id_str[i] = s
    # transformers lays tokenizer_config.json's added_tokens_decoder over
    # tokenizer.json, and the training side tokenizes through transformers.
    # The two disagree on mmBERT's <mask>: lstrip true there, false here.
    tc = os.path.join(os.path.dirname(path), "tokenizer_config.json")
    over = json.load(open(tc)).get("added_tokens_decoder") or {} if os.path.exists(tc) else {}
    for a in tj.get("added_tokens", []):
        i = a.get("id", -1)
        if 0 <= i < n_vocab and a.get("content") is not None:
            id_str[i] = a["content"]           # added tokens override the vocab entry
            flags[i] |= tokblob.TF_ADDED
            o = over.get(str(i)) or {}
            if o.get("content", a["content"]) != a["content"]:
                o = {}                          # a different token: tokenizer.json's stands
            if a.get("special"):
                flags[i] |= tokblob.TF_SPECIAL
            if o.get("lstrip", a.get("lstrip")):
                flags[i] |= tokblob.TF_LSTRIP
            if o.get("rstrip", a.get("rstrip")):
                flags[i] |= tokblob.TF_RSTRIP
    merges = []
    for m in model.get("merges", []):
        if isinstance(m, (list, tuple)) and len(m) == 2:
            merges.append((m[0], m[1]))
        elif isinstance(m, str):
            # legacy "a b": byte-level tokens never contain a literal space
            a, _, b = m.partition(" ")
            if b:
                merges.append((a, b))
    blob = tokblob.build(n_vocab, id_str, flags, merges, log,
                         sentencepiece=is_sentencepiece_bpe(tj))
    return blob, id_str, pretok_from_json(tj, path)


def ignore_merges(b, tokenizer_json, pretok):
    """tok.ignore_merges, when the BPE model in tokenizer.json sets
    ignore_merges: a pre-token that is a vocabulary entry is that one token,
    whatever the merges would make of it (core/tokenizer.c). Written only
    when set, so a file whose tokenizer does not ask for it is the file it
    was before the key existed. Gemma's character-level BPE is refused here
    as the engine refuses it, since no lookup by bytes means the same."""
    with open(tokenizer_json) as f:
        if not json.load(f).get("model", {}).get("ignore_merges"):
            return
    if pretok in (tokblob.PRETOK_GEMMA, tokblob.PRETOK_METASPACE):
        raise SystemExit("%s: ignore_merges on a character-level (Gemma) vocabulary,"
                         " which core/tokenizer.c does not implement" % tokenizer_json)
    b.u32("tok.ignore_merges", 1)
    log("  tokenizer: ignore_merges, so a pre-token that is a token is taken whole")


def tokenizer_from_gguf(g: Gguf, n_vocab):
    toks = g.kv.get("tokenizer.ggml.tokens")
    if toks is None or len(toks) < n_vocab:
        raise SystemExit("GGUF has %s tokens but the model wants %d"
                         % (len(toks) if toks is not None else "no", n_vocab))
    ttype = g.kv.get("tokenizer.ggml.token_type")
    id_str = [toks[i] for i in range(n_vocab)]
    flags = bytearray(n_vocab)
    if ttype is not None:
        t = np.asarray(ttype)
        # llama.cpp's token types: 1 NORMAL, 2 UNKNOWN, 3 CONTROL,
        # 4 USER_DEFINED, 5 UNUSED, 6 BYTE. Anything that is not part of the
        # BPE vocabulary is matched literally instead. <think> and </think> are
        # USER_DEFINED, not CONTROL, which is right: they are content, and
        # suppressing them would eat the model's reasoning.
        for i in range(n_vocab):
            k = int(t[i])
            if k in (2, 3, 4):
                flags[i] |= tokblob.TF_ADDED
            if k in (2, 3):
                flags[i] |= tokblob.TF_SPECIAL
    merges = []
    mg = g.kv.get("tokenizer.ggml.merges")
    if mg is not None:
        for i in range(len(mg)):
            a, _, b = mg[i].partition(" ")
            if b:
                merges.append((a, b))
    blob = tokblob.build(n_vocab, id_str, flags, merges, log)
    return blob, id_str


# 'minicpm5' is what llama.cpp writes for the MiniCPM5-2B GGUF; its
# tokenizer.json is the 1B's exactly (same vocab, merges, added tokens and the
# llama-3 alternation), and tokcheck agrees id for id.
GGUF_PRETOK = {"llama-bpe": tokblob.PRETOK_LLAMA3, "smaug-bpe": tokblob.PRETOK_LLAMA3,
               "minicpm5": tokblob.PRETOK_LLAMA3,
               "lfm2": tokblob.PRETOK_LFM2, "gpt-2": tokblob.PRETOK_GPT2,
               "smollm": tokblob.PRETOK_GPT2, "qwen35": tokblob.PRETOK_QWEN35,
               "k2-horizon": tokblob.PRETOK_K2, "qwen2": tokblob.PRETOK_QWEN2}


def chat_id_for(arch, model_type, name, vocab_names, granite_family=False,
                template=None):
    """Chat template id. The templates are C functions; this picks one by what
    the model's vocabulary and family say, since the Jinja never ships. The
    one place the Jinja text itself decides is MiniCPM5, whose 1B and 2B
    differ only in whether a past assistant turn keeps its think block."""
    if arch == "spark":
        # Spark-X2.6's config is X2.5's byte for byte; its Jinja is what
        # differs, by a thinking_effort line, a newline and compact tools.
        if template and "thinking_effort" in template:
            return tokblob.CHAT_SPARK26
        return tokblob.CHAT_SPARK
    if arch == "lfm2":
        return tokblob.CHAT_LFM2
    if arch == "gemma4":
        # NVIDIA's revision of the Gemma 4 template for Nemotron 3.5 Bolt
        # writes a model turn's text ahead of its tool calls, where Gemma's
        # writes it after their results; this test is the line that does it.
        if template and "not (role == 'model' and message.get('tool_calls'))" in template:
            return tokblob.CHAT_GEMMA4_BOLT
        return tokblob.CHAT_GEMMA4
    if arch == "qwen35":
        return arch_qwen35.chat_id(template, name)
    if arch == "cohere":
        return tokblob.CHAT_COHERE
    if model_type == "aion_instruct":
        return tokblob.CHAT_AION
    # K2-Horizon writes ChatML's shape with its own spellings - <|ifm|im_start|>
    # rather than <|im_start|> - so no vocabulary test below can find it, and
    # falling through to CHAT_CHATML would render scaffolding this model has
    # never seen. Its own marker is what says it is this family.
    if "<|ifm|im_start|>" in vocab_names:
        # The 3.7B opens every prompt with <|ifm|begin_of_text|>; the 0.9B's
        # 64k vocabulary has no such token - its id 0 is <|begin_of_text|> -
        # and its Jinja opens with no bos at all. The vocabulary decides,
        # because a renderer that emitted a string this tokenizer does not
        # know would byte-encode it and say nothing.
        return tokblob.CHAT_K2 if "<|ifm|begin_of_text|>" in vocab_names \
            else tokblob.CHAT_K2_NOBOS
    # SmolLM3 carries the whole llama-3 vocabulary, <|start_header_id|>
    # included, but writes ChatML with a metadata system turn of its own, so
    # this has to come before the vocabulary test below.
    if "smollm3" in (model_type + name).lower():
        return tokblob.CHAT_SMOLLM3
    # Granite 4.0/4.1 write <|start_of_role|> scaffolding; 4.2 re-tokenized and
    # went to ChatML, so the vocabulary is what tells them apart.
    if "<|start_of_role|>" in vocab_names:
        return tokblob.CHAT_GRANITE
    if granite_family and "<|im_start|>" in vocab_names:
        return tokblob.CHAT_GRANITE42
    if "<|start_header_id|>" in vocab_names:
        return tokblob.CHAT_LLAMA3
    if "minicpm" in (model_type + name).lower():
        # The 1B guards the replayed reasoning with
        # `loop.index0 > ns.last_query_index`; the 2B has no guard and writes
        # a block for every assistant turn, empty or not.
        if template and "loop.index0 > ns.last_query_index" not in template:
            return tokblob.CHAT_CHATML_THINK_ALL
        return tokblob.CHAT_CHATML_THINK
    return tokblob.CHAT_CHATML


def hf_chat_template(path):
    """The checkpoint's Jinja, from chat_template.jinja or tokenizer_config.json,
    or None. Only read to tell template *variants* apart; never rendered."""
    fn = os.path.join(path, "chat_template.jinja")
    if os.path.exists(fn):
        return open(fn, encoding="utf-8").read()
    fn = os.path.join(path, "tokenizer_config.json")
    if os.path.exists(fn):
        return json.load(open(fn, encoding="utf-8")).get("chat_template")
    return None


# End-of-turn tokens a checkpoint's config sometimes forgets to list. Each is
# structural: without them generation runs straight into the next turn, and
# because they are control tokens nothing is printed to show it happened.
#
# K2-Horizon-0.9B is the case that shows why the list and not the config is
# authoritative. Its config and its GGUF both name eos 1 <|endoftext|>, its
# chat_template.jinja closes every turn with <|ifm|im_end|> (64019) and never
# writes <|eot_id|>, and 64024 <|eot_id|> is in its vocabulary only as an
# unused reserved token. Scanning for the two ChatML spellings alone found
# the one the template does not use and missed the one it does.
END_OF_TURN = ("<|im_end|>", "<|eot_id|>", "<|ifm|im_end|>")


def scan_stop_tokens(id_str):
    out = []
    index = {s: i for i, s in enumerate(id_str) if s}
    for s in END_OF_TURN:
        if s in index:
            out.append(index[s])
    return out


# ------------------------------------------------------------ GGUF: llama --

# The GGUF architectures whose layer body is the one arch/llama.c builds, and
# whether the writer permuted their q and k rows. llama.cpp writes the same
# tensor names for all of them and the same metadata keys under the
# architecture's own prefix, so a new one costs an entry here and a guard, not
# a map: K2-Horizon's 255 tensors are llama's names exactly, and its band, its
# group count and its expert count are three more keys read below. An
# architecture that needs a different *tensor* map - lfm2's conv layers,
# qwen35's interleaved heads - gets an arch_*.py instead.
#
# The permutation is the entry that cannot be guessed. It is a property of the
# architecture, not of the file: llama.cpp rotates adjacent lanes for `llama`
# and permutes q/k to suit, and rotates the two halves of a head for the NEOX
# arches and does not. The K2-Horizon GGUFs come from an MBZUAI-IFM fork that
# registered it the second way. Dequantized from the Q6_K file and measured
# against the bf16 checkpoint, blk.0.attn_q matches at 0.0179 relative rms
# taken straight and 1.3889 - uncorrelated - unpermuted; blk.0.attn_v, which
# is never permuted by anyone, gives the same 1.39 when the index is applied
# to it, so 1.39 is what a wrong answer here looks like. Nothing downstream
# would have said so: the model still writes fluent sentences.
GGUF_LLAMA_ARCHS = {"llama": True, "k2-horizon": False}

# The tensors the map below consumes, per layer and once. Anything a GGUF
# carries that is not here is refused rather than ignored, because the two
# things that show up as extra tensors are both silent wrong answers: a
# llama-3.1 GGUF's `rope_freqs.weight` holds the llama3 band as a per-dimension
# factor, and an MoE checkpoint's `blk.N.ffn_*_exps.weight` holds the experts
# the MLP was replaced by.
GGUF_LLAMA_GLOBAL = ("token_embd.weight", "output.weight", "output_norm.weight")
GGUF_LLAMA_LAYER = ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
                    "ffn_norm", "ffn_gate", "ffn_up", "ffn_down")


# A GGUF's general.name is whatever its writer left there: a training run's
# "Checkpoint_0000249" (the third-party K2-Horizon-0.9B repack), a commit hash
# (LFM2.5-1.2B-Instruct-Q4_K_M), "MiniCPM5 1B" with a space. Every one of
# those files is named as Hugging Face names them, the repo's name and then
# the quant, so the model's name is the file's with the quant taken off:
# K2-Horizon-0.9B-Q4_K_M.gguf is K2-Horizon-0.9B, LFM2.5-350M-QAD-Q4_0.gguf
# LFM2.5-350M, as the bf16 checkpoints' directories name theirs. The quant
# is the header's weight type and bytes_by_type, not part of the name.
# --name says otherwise.
GGUF_QUANT = re.compile(r"[-_.]((QAD|UD)[-_])?(I?Q\d\w*|BF16|F16|F32|MXFP4\w*)$", re.I)


def gguf_name(path):
    stem = os.path.basename(path)
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    return GGUF_QUANT.sub("", stem) or stem


def gguf_leftovers(g, n_layers):
    want = set(GGUF_LLAMA_GLOBAL)
    for l in range(n_layers):
        want |= {"blk.%d.%s.weight" % (l, s) for s in GGUF_LLAMA_LAYER}
    return sorted(t.name for t in g.tensors if t.name not in want)


def log_rope(spec, theta, head_dim):
    """The band, and how far it moves the table it would have had without one.
    The second line is the one worth reading, because dropping the scaling
    prints a plausible first line and nothing else: K2-Horizon-0.9B moves 26
    of its 32 inverse frequencies, the worst of them by 94%."""
    log("  rope: %s" % rope.describe(spec, theta))
    if spec["kind"] == rope.NONE:
        return
    base = rope.base_inv_freq(theta, head_dim)
    got = rope.inv_freq(spec, theta, head_dim)
    moved = np.abs(got - base) / base
    log("  rope: %d of %d inverse frequencies change, worst by %.1f%%"
        % (int((moved > 1e-12).sum()), len(base), 100.0 * moved.max()))


def convert_gguf(path, out_path, opt):
    g = Gguf(path)
    opt.card = cardmeta.from_gguf(g)
    opt.src_info = cardmeta.from_input(path, [path], log)
    arch = g.arch
    if arch in ("lfm2", "lfm3"):
        return convert_lfm2_gguf(g, path, out_path, opt)
    if arch == "qwen35":
        return convert_qwen35_gguf(g, path, out_path, opt)
    if arch not in GGUF_LLAMA_ARCHS:
        raise SystemExit("%s: GGUF architecture %r — only %s, lfm2, lfm3 and qwen35 are "
                         "wired up on the GGUF path. Adding one is a tensor-name map "
                         "and a param block; see arch_lfm2.py for the shape of it, or "
                         "GGUF_LLAMA_ARCHS if it is llama's block under another name."
                         % (path, arch, ", ".join(sorted(GGUF_LLAMA_ARCHS))))
    return convert_llama_gguf(g, path, out_path, opt)


def convert_llama_gguf(g, path, out_path, opt):
    p = g.arch                  # llama.cpp keys every metadata entry by it
    perm = GGUF_LLAMA_ARCHS[p]
    n_layers = g.u64("%s.block_count" % p)
    hidden = g.u64("%s.embedding_length" % p)
    n_heads = g.u64("%s.attention.head_count" % p)
    n_kv = g.u64("%s.attention.head_count_kv" % p, n_heads)
    head_dim = g.u64("%s.attention.key_length" % p) or hidden // n_heads
    inter = g.u64("%s.feed_forward_length" % p)
    vocab = g.u64("%s.vocab_size" % p) or len(g.kv["tokenizer.ggml.tokens"])
    eps = g.f32("%s.attention.layer_norm_rms_epsilon" % p, 1e-6)
    theta = g.f32("%s.rope.freq_base" % p, 10000.0)
    max_seq = opt.max_seq or g.u64("%s.context_length" % p, 4096)
    q_dim, kv_dim = n_heads * head_dim, n_kv * head_dim

    # K2-Horizon norms each group of a row on its own; llama writes no such
    # key and gets 1, the ordinary whole-row norm.
    groups = g.u64("%s.attention.group_norm_groups" % p, 1) or 1
    if groups < 1 or hidden % groups:
        raise SystemExit("%s: group_norm_groups=%d does not divide embedding_length=%d"
                         % (path, groups, hidden))
    # Every larger K2 replaces the MLP with an MoE block and the attention with
    # MoVA; neither exists in arch/llama.c. `expert_count` is what a GGUF says
    # instead of `mlp_only_layers`, and `gguf_leftovers` below catches a fork
    # that spelled it some other way but still wrote the expert tensors.
    experts = g.u64("%s.expert_count" % p, 0) or 0
    used = g.u64("%s.expert_used_count" % p, 0) or 0
    if experts or used:
        raise SystemExit("%s: expert_count %d, expert_used_count %d. An MoE block "
                         "replaces the MLP in the layers that have one, and "
                         "arch/llama.c has only the plain GQA + SwiGLU body."
                         % (path, experts, used))
    # The YaRN or llama3 band the file carries, read through the same module
    # the checkpoint path reads config.json with - so that `ref --hf-config`
    # is comparing two readings and not one reading with itself. A GGUF whose
    # band this cannot express raises rather than converting unscaled: on
    # K2-Horizon-0.9B the band moves 26 of 32 inverse frequencies, the worst
    # by 94%.
    try:
        rspec = rope.spec_from_gguf(g.kv, p, path)
    except rope.Unsupported as e:
        raise SystemExit(str(e))
    rot = g.u64("%s.rope.dimension_count" % p, head_dim)
    if rot != head_dim:
        raise SystemExit("%s: rope.dimension_count %d != head_dim %d, so only part "
                         "of each head rotates. pn_rope rotates the whole head."
                         % (path, rot, head_dim))
    extra = gguf_leftovers(g, n_layers)
    if extra:
        raise SystemExit(
            "%s: %d tensor(s) this map does not carry: %s. Each one is a layer "
            "body or a frequency table arch/llama.c does not have, and a file "
            "converted without it loads, runs, and is quietly a different model."
            % (path, len(extra), ", ".join(extra[:6])))

    name = opt.name or gguf_name(path)
    log("%s: %d layers, hidden %d, %d/%d heads x %d, ffn %d, vocab %d%s"
        % (name, n_layers, hidden, n_heads, n_kv, head_dim, inter, vocab,
           ", norm in %d groups" % groups if groups > 1 else ""))
    log("  rms eps %.3g, max_seq %d, q/k rows %s"
        % (eps, max_seq, "un-permuted on the way in" if perm else "taken straight"))
    log_rope(rspec, theta, head_dim)

    tok_blob, id_str = tokenizer_from_gguf(g, vocab)
    pre = g.str("tokenizer.ggml.pre", "")
    if pre not in GGUF_PRETOK:
        raise SystemExit("tokenizer.ggml.pre = %r is not a hand-coded pre-tokenizer "
                         "(see core/tokdata.h)" % pre)

    tied = "output.weight" not in g.by_name
    # the name is the file's (gguf_name), and a file renamed on disk still
    # says MiniCPM or SmolLM3 in its general.name, which the hint keeps
    chat = chat_id_for(p, "", "%s %s" % (name, g.str("general.name", "")), set(id_str),
                       template=g.str("tokenizer.chat_template", ""))
    b = Build("llama", name, opt.wtype, pnf.SRC_GGUF, opt)
    b.u32("n_layers", n_layers)
    b.u32("hidden", hidden)
    b.u32("vocab", vocab)
    b.u32("max_seq_len", max_seq)
    b.f32("rms_eps", eps)
    b.u32("tie_embeddings", 1 if tied else 0)
    b.u32("tok.pretok", GGUF_PRETOK[pre])
    b.u32("tok.chat", chat)
    # The GGUF carries a single eos id. A ChatML model ends its turn with
    # another one, which the conversion to GGUF drops; recover it from the vocab.
    eos = [g.u64("tokenizer.ggml.eos_token_id")] + scan_stop_tokens(id_str)
    stops = b.stop_tokens(g.u64("tokenizer.ggml.bos_token_id"), eos)
    b.u32("n_heads", n_heads)
    b.u32("n_kv_heads", n_kv)
    b.u32("head_dim", head_dim)
    b.u32("intermediate", inter)
    b.f32("rope_theta", theta)
    rope.write_params(b, rspec)
    b.u32("qk_norm", 0)
    b.u32("norm_groups", groups)
    log("  stop tokens: %s" % ", ".join("%d %r" % (i, id_str[i]) for i in stops))

    census = {}

    def add(our, src, rows, cols, forced=None, perm_heads=0):
        t = g.by_name.get(src)
        if t is None:
            raise SystemExit("%s: missing tensor %s" % (path, src))
        if (t.rows, t.cols) != (rows, cols):
            raise SystemExit("%s: shape [%d,%d] != expected [%d,%d]"
                             % (src, t.rows, t.cols, rows, cols))
        dst = forced if forced is not None else gguf_pick(t.type, opt.wtype)
        index = unpermute_index(rows, head_dim) if perm_heads else None
        dims = (rows, cols) if rows > 1 else (cols,)
        census[(t.type, dst)] = census.get((t.type, dst), 0) + 1
        b.tensor(our, dst, dims, gguf_producer(g, t, rows, cols, dst, index),
                 values_preserved(t.type, dst))

    emb_forced = opt.embed
    lmh_forced = opt.lmhead
    add("embedding", "token_embd.weight", vocab, hidden, emb_forced)
    if not tied:
        add("lm_head", "output.weight", vocab, hidden, lmh_forced)
    for l in range(n_layers):
        add("l%d.attn_norm" % l, "blk.%d.attn_norm.weight" % l, 1, hidden, pnf.F32)
        add("l%d.wq" % l, "blk.%d.attn_q.weight" % l, q_dim, hidden,
            perm_heads=n_heads if perm else 0)
        add("l%d.wk" % l, "blk.%d.attn_k.weight" % l, kv_dim, hidden,
            perm_heads=n_kv if perm else 0)
        add("l%d.wv" % l, "blk.%d.attn_v.weight" % l, kv_dim, hidden)
        add("l%d.wo" % l, "blk.%d.attn_output.weight" % l, hidden, q_dim)
        add("l%d.ffn_norm" % l, "blk.%d.ffn_norm.weight" % l, 1, hidden, pnf.F32)
        add("l%d.w_gate" % l, "blk.%d.ffn_gate.weight" % l, inter, hidden)
        add("l%d.w_up" % l, "blk.%d.ffn_up.weight" % l, inter, hidden)
        add("l%d.w_down" % l, "blk.%d.ffn_down.weight" % l, hidden, inter)
    add("final_norm", "output_norm.weight", 1, hidden, pnf.F32)
    b.gen(gendefaults.resolve("llama", chat, name, shape=b.shape()))

    # Say out loud what happened to the authors' per-tensor choices, because
    # not silently discarding them is the whole reason for this path.
    check_carries(opt.wtype, census, path)
    log("  %-5s -> %-5s  tensors" % ("ggml", "pnf"))
    for (src_t, dst), n in sorted(census.items()):
        log("  %-5s -> %-5s  %d" % (quant.GGML_NAMES.get(src_t, src_t),
                                    pnf.TYPE_NAMES[dst], n))
    b.write(out_path, tok_blob)
    g.close()


# ------------------------------------------------------------------ RoPE --

def check_rope_type(cfg, path="", scaled=False):
    """Refuse a RoPE the engine does not build, rather than assume `default`,
    and return the spec so the caller can write it into the file.

    Nothing downstream of a wrong inv_freq looks broken: the model still
    generates fluent text, the perplexity of a short file is still plausible,
    and the numeric reference used to agree with the engine because both read
    the same theta out of the same .pnf. So an unrecognised type is a silent
    wrong answer, and this is where it gets caught.

    `scaled=False` - what every converter but the llama one passes - refuses
    even the types the engine *can* build, because those converters do not
    emit the rope_* params and would drop the scaling on the floor. Widening
    one of them means teaching it `rope.write_params` first."""
    where = path or "config.json"
    try:
        spec = rope.spec_from_config(cfg, where)
    except rope.Unsupported as e:
        raise SystemExit(str(e))
    if not scaled and spec["kind"] != rope.NONE:
        raise SystemExit(
            "%s: rope_type=%r reshapes the frequency band, and this "
            "architecture's converter does not write the rope_* params that "
            "select it. arch/llama.c's does; teach this one "
            "rope.write_params before converting the checkpoint."
            % (where, rope.type_of(cfg)))
    return spec


def check_rope_types(nests, path=""):
    """Spark keeps a separate nest per layer type. Each one has to be plain,
    and this says which is not rather than reading past it."""
    for label, n in nests:
        rtype = rope.type_of_nest(n) if n else "default"
        if rtype != "default":
            raise SystemExit(
                "%s: rope_type=%r on the %s layers. The engine keeps one "
                "scaling for the whole model, so a checkpoint that reshapes "
                "one layer type's band and not the other's has no honest "
                "conversion here." % (path or "config.json", rtype, label))


def rope_theta_of(cfg, default=10000.0):
    """`rope_theta`, wherever this checkpoint keeps it."""
    return rope.theta_of(cfg, default)


# --------------------------------------------------------------- K2 guard --

def is_k2(cfg):
    return "k2_horizon" in (cfg.get("model_type") or "").lower() or \
           "k2horizon" in " ".join(cfg.get("architectures") or []).lower()


def k2_check(cfg, path=""):
    """K2-Horizon-3.7B and 7B are the llama block plus a grouped norm, but
    only because three switches in their configs are off (the 7B's config
    is the 3.7B's at hidden 4096, ffn 12288 and four norm groups). The
    larger models in the family - 32B, MoVA-36B-A4B, 375B-A23B - turn them
    on, and every one of them changes the layer body rather than a
    parameter:

      * `num_experts > 0` with a layer outside `mlp_only_layers` puts a
        K2HorizonSparseMoeBlock in that layer instead of the MLP;
      * `mova_num_experts > 0` on such a layer replaces the attention with
        K2HorizonMoVAAttention, the "mixture of value attention" the family
        is named for;
      * a missing `mlp_only_layers` entry is what selects both.

    None of that exists in arch/llama.c, and a conversion that ignored it
    would load, run, and produce confident nonsense. So it is refused here,
    naming what was found."""
    where = path or "config.json"
    n_layers = int(cfg.get("num_hidden_layers", 0))
    mlp_only = set(int(x) for x in (cfg.get("mlp_only_layers") or []))
    experts = int(cfg.get("num_experts", 0) or 0)
    mova = int(cfg.get("mova_num_experts", 0) or 0)
    shared = int(cfg.get("num_shared_experts", 0) or 0)

    missing = [l for l in range(n_layers) if l not in mlp_only]
    if experts > 0 or mova > 0 or shared > 0 or missing:
        raise SystemExit(
            "%s: this K2-Horizon uses a layer body arch/llama.c does not have.\n"
            "  num_experts        %d   (an MoE block replaces the MLP when > 0)\n"
            "  mova_num_experts   %d   (mixture-of-value attention when > 0)\n"
            "  num_shared_experts %d\n"
            "  mlp_only_layers    %d of %d layers; %s\n"
            "Only a checkpoint with every layer in mlp_only_layers and no "
            "experts of either kind is the plain GQA + SwiGLU block this "
            "converter writes."
            % (where, experts, mova, shared, len(mlp_only), n_layers,
               "none missing" if not missing else
               "missing %s" % ", ".join(str(l) for l in missing[:8])))

    if cfg.get("attention_gate_func") is not None:
        raise SystemExit("%s: attention_gate_func=%r gates the attention "
                         "output; arch/llama.c has no such gate."
                         % (where, cfg.get("attention_gate_func")))
    rhd, hd = cfg.get("rope_head_dim"), cfg.get("head_dim")
    if rhd is not None and hd is not None and int(rhd) != int(hd):
        raise SystemExit(
            "%s: rope_head_dim %d != head_dim %d, so only part of each head "
            "rotates and the halves are interleaved on the way in. pn_rope "
            "rotates the whole head." % (where, int(rhd), int(hd)))
    if cfg.get("query_key_norm"):
        # the q/k norms are grouped per head, which llama.c already does;
        # this only fires if a future K2 also sets layernorm_num_groups, and
        # says so rather than quietly grouping a head-width norm.
        pass


# ----------------------------------------------------- safetensors: llama --

def hf_stop_tokens(cfg, path, id_str):
    eos = []
    e = cfg.get("eos_token_id")
    if isinstance(e, list):
        eos += [int(x) for x in e]
    elif e is not None:
        eos.append(int(e))
    gc = os.path.join(path, "generation_config.json")
    if os.path.exists(gc):
        e = json.load(open(gc)).get("eos_token_id")
        if isinstance(e, list):
            eos += [int(x) for x in e]
        elif e is not None:
            eos.append(int(e))
    return eos + scan_stop_tokens(id_str)


# An embedding checkpoint is a sentence-transformers directory: modules.json
# names a Pooling module whose 1_Pooling/config.json says which token is
# read, and a Normalize module when the vectors leave at unit length. Both are
# properties of how the file was trained, so they go into the .pnf as params
# and core/serve.c's /v1/embeddings reads them there rather than guessing.
#
#   embed.pool      1 last token, 2 first (CLS), 3 mean; absent = not an
#                   embedding model, and the endpoint says so
#   embed.normalize 1 when a Normalize module follows the pooling
#   embed.bos/eos   what the tokenizer's post-processor wraps a single
#                   sequence in (-1 = nothing). Qwen3-Embedding appends
#                   <|endoftext|> and reads that position, so the wrap is
#                   the pooling and not decoration.
#
# The query and document prompts from config_sentence_transformers.json go
# into the metadata table: the API has no field for them, so a client
# prepends them, and `pinfer info` and /v1/models are where it learns the
# wording. Qwen3-Embedding has a query prompt and an empty document one, so
# its passages go bare; EmbeddingGemma 2 has both ("task: search result |
# query: " and "title: none | text: ").
POOL_MODES = (("pooling_mode_lasttoken", 1), ("pooling_mode_cls_token", 2),
              ("pooling_mode_mean_tokens", 3))


def post_wrap(tj, id_str):
    """The ids the post-processor puts before and after a single text, -1
    for none: the template is the post-processor, or one stage of a Sequence
    of them (Qwen's puts a ByteLevel stage in front of it)."""
    bos = eos = -1
    pp = tj.get("post_processor") or {}
    stages = pp.get("processors", []) if pp.get("type") == "Sequence" else [pp]
    single = next((s.get("single") for s in stages if s.get("single")), [])
    seen_seq = False
    for item in single:
        if "Sequence" in item:
            seen_seq = True
        elif "SpecialToken" in item:
            name = item["SpecialToken"]["id"]
            tid = id_str.index(name) if name in id_str else -1
            if seen_seq: eos = tid
            else:        bos = tid
    return bos, eos


def embed_params(b, path, tj, id_str, log_fn=None):
    mods = os.path.join(path, "modules.json")
    if not os.path.exists(mods):
        return None
    modules = json.load(open(mods))
    pool = norm = None
    for mod in modules:
        t = mod.get("type", "")
        if t.endswith(".Pooling"):
            pc = json.load(open(os.path.join(path, mod.get("path", "1_Pooling"), "config.json")))
            pool = next((v for k, v in POOL_MODES if pc.get(k)), None)
            # sentence-transformers 6 writes one "pooling_mode" string
            pool = pool or {"lasttoken": 1, "cls": 2, "mean": 3}.get(pc.get("pooling_mode"))
        elif t.endswith(".Normalize"):
            norm = 1
    if pool is None:
        return None
    if pool not in (1, 3):
        raise SystemExit("%s: pooling mode %d is not one pinfer runs: last token, "
                         "or the mean on an encoder" % (path, pool))
    bos, eos = post_wrap(tj, id_str)
    b.u32("embed.pool", pool)
    b.u32("embed.normalize", norm or 0)
    b.i32("embed.bos", bos)
    b.i32("embed.eos", eos)
    cst = os.path.join(path, "config_sentence_transformers.json")
    prompts = {}
    if os.path.exists(cst):
        cp = json.load(open(cst)).get("prompts") or {}
        for side in ("query", "document"):
            if cp.get(side):
                prompts[side] = cp[side]
                b.derived_meta["embed.%s_prompt" % side] = cp[side]
    if log_fn:
        log_fn("  embedding model: %s pooling, %s, wrap %d/%d%s"
               % ("last-token" if pool == 1 else "mean",
                  "unit norm" if norm else "raw norm", bos, eos,
                  "".join(", %s prompt %r" % kv for kv in prompts.items())))
    return pool


# A Qwen3 reranker is the chat model's body and head with a fixed prompt: the
# system turn says answer yes or no, the user turn lays out instruction, query
# and document, and the score is P(yes) against P(no) from the two logits at
# the last position. None of that is in config.json - it is the model card -
# so the converter recognizes the family by the card's `pipeline_tag:
# text-ranking` (or a name that says rerank, for a directory stripped of its
# card) and writes it down: the two token ids as params and the three strings
# as metadata, which is where core/serve.c's /v1/rerank and `pinfer rerank`
# read them from. The card, not only the name: the name is usually the
# directory's, and a reranker converted from one called `ck` would otherwise
# become a chat model that answers "yes".
QWEN3_RERANK_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the "
                       "requirements based on the Query and the Instruct provided. Note "
                       "that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
                       "<|im_start|>user\n")
QWEN3_RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN3_RERANK_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"


def rerank_params(b, cfg, name, id_str, log_fn=None, path=None):
    tagged = path and cardmeta.front_matter(path).get("pipeline_tag") == "text-ranking"
    if not tagged and "rerank" not in (name + " " + str(cfg.get("_name_or_path", ""))).lower():
        return None
    if (cfg.get("model_type") or "") != "qwen3":
        raise SystemExit("%s: a reranker of model_type %r; only the Qwen3 prompt is known here"
                         % (name, cfg.get("model_type")))
    try:
        yes, no = id_str.index("yes"), id_str.index("no")
    except ValueError:
        raise SystemExit("%s: the vocabulary has no bare 'yes' / 'no' token" % name)
    b.u32("rerank.yes", yes)
    b.u32("rerank.no", no)
    b.derived_meta["rerank.prefix"] = QWEN3_RERANK_PREFIX
    b.derived_meta["rerank.suffix"] = QWEN3_RERANK_SUFFIX
    b.derived_meta["rerank.instruction"] = QWEN3_RERANK_INSTRUCTION
    if log_fn:
        log_fn("  reranker: yes %d, no %d, the Qwen3 judge prompt" % (yes, no))
    return yes, no


def nope_interval(cfg, n_layers, path=""):
    """SmolLM3's NoPE period: every layer l with (l+1) % interval == 0 leaves
    q and k unrotated. 0 for everything else, which rotates every layer.

    `no_rope_layers` is the authoritative list - 1 means "this layer rotates" -
    and `no_rope_layer_interval` is only the rule the list was generated from,
    so the two are checked against each other rather than one being trusted.
    The engine holds the period and not the list: a checkpoint that ever ships
    an irregular pattern needs a per-layer bit in the file, not a wrong period,
    and is refused here rather than converted into a model that is quietly a
    different one."""
    iv = int(cfg.get("no_rope_layer_interval") or 0)
    flags = cfg.get("no_rope_layers")
    if flags is None:
        return iv                       # SmolLM3-3B-Base ships only the interval
    flags = [int(x) for x in flags]
    if len(flags) != n_layers:
        raise SystemExit("%s: no_rope_layers has %d entries for %d layers"
                         % (path or "config.json", len(flags), n_layers))
    if not iv:
        raise SystemExit("%s: no_rope_layers is set but no_rope_layer_interval "
                         "is not, so there is no period to record" % (path or "config.json"))
    want = [int((l + 1) % iv != 0) for l in range(n_layers)]
    if flags != want:
        bad = [l for l in range(n_layers) if flags[l] != want[l]]
        raise SystemExit(
            "%s: no_rope_layers does not follow no_rope_layer_interval=%d - "
            "layer(s) %s disagree. The .pnf records the period, not the list, "
            "so an irregular pattern needs a per-layer bit in the file first "
            "(see arch/llama.c)."
            % (path or "config.json", iv, ", ".join(str(l) for l in bad[:8])))
    return iv


def llama_layer_kinds(cfg, n_layers, path=""):
    """Aion's two kinds of layer, or None for a model whose layers are all
    full - which every other llama checkpoint is, Qwen3's included: its
    config writes a `layer_types` of n "full_attention" and that file is
    the one it was before this existed.

    Otherwise a dict: the window, each layer's kind (0 full, 1 sliding, as
    core numbers them), and the two ropes. `rope_parameters` is then one nest
    per layer type with no settings at the top, which rope.nest reads as
    nothing at all, so each nest is read here on its own: the full layers'
    may be any band rope.py builds, and the sliding layers' must be the plain
    one, because pn_add_rope_sliding knows two answers - the file's scaling,
    or none - and the file states one scaling. Aion's full layers are yarn
    (factor 16, original 2048) and its sliding ones default, both at theta
    32000."""
    where = path or "config.json"
    lt = cfg.get("layer_types")
    if lt is not None and len(lt) != n_layers:
        raise SystemExit("%s: layer_types has %d entries for %d layers" % (where, len(lt), n_layers))
    if not lt or all(t in ("full_attention", "attention") for t in lt):
        return None             # Granite 4.0 dense spells it "attention"
    kinds = {"full_attention": 0, "sliding_attention": 1}
    if set(lt) - set(kinds):
        raise SystemExit("%s: layer_types %s; arch/llama.c knows full_attention and "
                         "sliding_attention" % (where, sorted(set(lt))))
    window = int(cfg.get("sliding_window") or 0)
    if window <= 0:
        raise SystemExit("%s: sliding layers and a sliding_window of %r" % (where, cfg.get("sliding_window")))
    rp = cfg.get("rope_parameters") or {}
    full, slid = rp.get("full_attention"), rp.get("sliding_attention")
    if not isinstance(full, dict) or not isinstance(slid, dict) \
            or "rope_theta" not in full or "rope_theta" not in slid:
        raise SystemExit("%s: sliding layers want a rope_parameters nest with a rope_theta "
                         "per layer type; found %s" % (where, json.dumps(rp, sort_keys=True)))
    sub = {"max_position_embeddings": cfg.get("max_position_embeddings")}
    try:
        fspec = rope.spec_from_config(dict(sub, rope_parameters=full), where + " (full layers)")
        sspec = rope.spec_from_config(dict(sub, rope_parameters=slid), where + " (sliding layers)")
    except rope.Unsupported as e:
        raise SystemExit(str(e))
    if sspec["kind"] != rope.NONE:
        raise SystemExit("%s: rope_type %r on the sliding layers. A file states one scaling, "
                         "for every layer or for the full ones alone (rope_scale_full_only), "
                         "so a scaled sliding band has no honest conversion here"
                         % (where, rope.type_of_nest(slid)))
    return dict(window=window, kinds=[kinds[t] for t in lt], spec=fspec,
                theta=float(full["rope_theta"]), theta_sliding=float(slid["rope_theta"]))


def convert_llama_hf(path, out_path, opt, cfg, src):
    n_layers = cfg["num_hidden_layers"]
    hidden = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg.get("num_key_value_heads", n_heads)
    head_dim = cfg.get("head_dim") or hidden // n_heads
    inter = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]
    eps = cfg.get("rms_norm_eps", 1e-6)
    lk = llama_layer_kinds(cfg, n_layers, path)
    if lk:
        rspec, theta = lk["spec"], lk["theta"]
    else:
        rspec = check_rope_type(cfg, path, scaled=True)
        theta = rope_theta_of(cfg)
    tied = bool(cfg.get("tie_word_embeddings", False))
    if cfg.get("attention_bias"):
        raise SystemExit("%s: attention_bias; arch/llama.c binds no q/k/v/o bias" % path)
    # K2-Horizon norms each half of its 2560-wide row on its own (3.7B), or
    # each quarter of its 4096 (7B). 1 - every
    # other model, and every file written before this param existed - is the
    # ordinary whole-row norm.
    groups = int(cfg.get("layernorm_num_groups", 1) or 1)
    if groups < 1 or hidden % groups:
        raise SystemExit("%s: layernorm_num_groups=%d does not divide "
                         "hidden_size=%d" % (path, groups, hidden))
    max_seq = opt.max_seq or cfg.get("max_position_embeddings", 8192)
    if cfg.get("hidden_act", "silu") != "silu":
        raise SystemExit("llama: hidden_act=%r is not SwiGLU" % cfg.get("hidden_act"))
    q_dim, kv_dim = n_heads * head_dim, n_kv * head_dim
    qk_norm = src.has("model.layers.0.self_attn.q_norm.weight")
    nope = nope_interval(cfg, n_layers, path)
    if is_k2(cfg):
        k2_check(cfg, path)

    # Granite 4 dense: the same block, plus four scalars that fold into the
    # weights here so the engine never learns about them. granite.py carries
    # the algebra, including why the epsilon moves with them.
    gran = None
    if granite.is_granite(cfg):
        granite.check(cfg, path)
        gran = granite.Fold(cfg, eps)
        eps = gran.eps

    # `or`, not a default: K2-Horizon-7B's config.json writes
    # "_name_or_path": "", which would otherwise name the file nothing.
    name = opt.name or cfg.get("_name_or_path") or os.path.basename(os.path.abspath(path))
    log("%s: %d layers, hidden %d, %d/%d heads x %d, ffn %d, vocab %d%s%s%s"
        % (name, n_layers, hidden, n_heads, n_kv, head_dim, inter, vocab,
           ", q/k norm" if qk_norm else "",
           ", no RoPE on every %dth layer" % nope if nope else "",
           ", norm in %d groups" % groups if groups > 1 else ""))
    log_rope(rspec, theta, head_dim)
    if lk:
        log("  %d sliding layers (window %d, theta %g, no scaling), %d full (the rope above)"
            % (lk["kinds"].count(1), lk["window"], lk["theta_sliding"], lk["kinds"].count(0)))
    if gran is not None:
        log(gran.describe())

    tok_blob, id_str, pretok = tokenizer_from_json(os.path.join(path, "tokenizer.json"), vocab)
    marked = decide_marked(path, id_str)
    if marked:
        # its own name, and the positions it was trained to read
        name = opt.name or marked["name"]
        max_seq = opt.max_seq or marked["max_len"]
        log("  decision model: recipe 2 (jev/encode.py %s), marks %s, temperature %.6g, no lm_head, "
            "no sampling defaults" % (K2TYPE_CODE_SHA256["jev/encode.py"][:16],
                                      ",".join(str(marked["marks"][k]) for k in K2TYPE_MARKS),
                                      marked["temperature"]))

    chat = chat_id_for("llama", cfg.get("model_type", ""), name, set(id_str),
                       granite_family=gran is not None, template=hf_chat_template(path))
    b = Build("llama", name, opt.wtype, pnf.SRC_BF16, opt)
    b.u32("n_layers", n_layers)
    b.u32("hidden", hidden)
    b.u32("vocab", vocab)
    b.u32("max_seq_len", max_seq)
    b.f32("rms_eps", eps)
    b.u32("tie_embeddings", 1 if tied else 0)
    b.u32("tok.pretok", pretok)
    ignore_merges(b, os.path.join(path, "tokenizer.json"), pretok)
    b.u32("tok.chat", chat)
    bos = granite.bos_id(cfg, path) if gran else cfg.get("bos_token_id")
    stops = b.stop_tokens(bos, hf_stop_tokens(cfg, path, id_str))
    b.u32("n_heads", n_heads)
    b.u32("n_kv_heads", n_kv)
    b.u32("head_dim", head_dim)
    b.u32("intermediate", inter)
    b.f32("rope_theta", theta)
    rope.write_params(b, rspec)
    if lk:
        b.u32("sliding_window", lk["window"])
        b.f32("rope_theta_sliding", lk["theta_sliding"])
        if rspec["kind"] != rope.NONE:
            b.u32("rope_scale_full_only", 1)
        for l, k in enumerate(lk["kinds"]):
            b.u32("l%d.kind" % l, k)
    b.u32("qk_norm", 1 if qk_norm else 0)
    b.u32("nope_interval", nope)
    b.u32("norm_groups", groups)
    log("  stop tokens: %s" % ", ".join("%d %r" % (i, id_str[i]) for i in stops))
    embed_params(b, path, json.load(open(os.path.join(path, "tokenizer.json"))), id_str, log)
    rerank_params(b, cfg, name, id_str, log, path)
    if marked:
        b.u32("decide.recipe", 2)
        for k in K2TYPE_MARKS:
            b.u32("decide.mark." + k, marked["marks"][k])
        b.u32("decide.head_dim", marked["dim"])
        b.u32("decide.opt_tokens", K2TYPE_OPT_TOKENS)
        b.u32("decide.max_state", marked["max_len"] - K2TYPE_STATE_ROOM)
        b.f32("decide.norm_eps", K2TYPE_NORM_EPS)
        b.f32("decide.temperature", marked["temperature"])
        for fn, digest in K2TYPE_CODE_SHA256.items():
            b.derived_meta["decide." + fn.split("/")[1].replace(".py", "") + "_sha256"] = digest

    # The lm_head is the one matrix whose error lands directly on the logits,
    # and in a q4_1 build it is ~26% of a 1B decode step's reads, so it defaults
    # to q8_0. A tied embedding *is* the lm_head, so it inherits that default.
    lmh = opt.lmhead if opt.lmhead is not None else opt.head_default()
    emb = opt.embed if opt.embed is not None else (lmh if tied else opt.wtype)

    def add(our, src_name, type_, rows, cols, scale=1.0):
        type_ = opt.pick(our, type_, cols)
        shape = src.shape(src_name)
        got = (shape[0], shape[1]) if len(shape) > 1 else (1, shape[0])
        if got != (rows, cols):
            raise SystemExit("%s: shape %s != expected [%d,%d]" % (src_name, got, rows, cols))
        dims = (rows, cols) if rows > 1 else (cols,)
        b.tensor(our, type_, dims,
                 st_producer(src, src_name, rows, cols, type_, scale=scale, qw=opt.qw(our)))

    # every one of these is 1.0 unless the checkpoint is a Granite
    s_emb = gran.embedding if gran else 1.0
    s_lmh = gran.lm_head if gran else 1.0
    s_wq = gran.wq if gran else 1.0
    s_res = gran.wo if gran else 1.0
    # the Granite 4.0 dense models ship the SwiGLU's gate and up fused as one
    # shared_mlp.input_linear of 2*intermediate rows, gate first
    fused = gran is not None and granite.fused_mlp(cfg)

    add("embedding", "model.embed_tokens.weight", emb, vocab, hidden, s_emb)
    if not tied and not marked:
        add("lm_head", "lm_head.weight", lmh, vocab, hidden, s_lmh)
    for l in range(n_layers):
        p = "model.layers.%d." % l
        add("l%d.attn_norm" % l, p + "input_layernorm.weight", pnf.F32, 1, hidden)
        add("l%d.wq" % l, p + "self_attn.q_proj.weight", opt.wtype, q_dim, hidden, s_wq)
        add("l%d.wk" % l, p + "self_attn.k_proj.weight", opt.wtype, kv_dim, hidden)
        add("l%d.wv" % l, p + "self_attn.v_proj.weight", opt.wtype, kv_dim, hidden)
        add("l%d.wo" % l, p + "self_attn.o_proj.weight", opt.wtype, hidden, q_dim, s_res)
        if qk_norm:
            add("l%d.q_norm" % l, p + "self_attn.q_norm.weight", pnf.F32, 1, head_dim)
            add("l%d.k_norm" % l, p + "self_attn.k_norm.weight", pnf.F32, 1, head_dim)
        add("l%d.ffn_norm" % l, p + "post_attention_layernorm.weight", pnf.F32, 1, hidden)
        if fused:
            gu = p + granite.FUSED_MLP
            shape = src.shape(gu)
            if tuple(shape) != (2 * inter, hidden):
                raise SystemExit("%s: shape %s != expected [%d,%d]"
                                 % (gu, shape, 2 * inter, hidden))
            for nm in ("w_gate", "w_up"):
                our = "l%d.%s" % (l, nm)
                ty = opt.pick(our, opt.wtype, hidden)
                b.tensor(our, ty, (inter, hidden),
                         _slice_producer(src, gu, granite.FUSED_HALF[nm] * inter,
                                         inter, hidden, ty, qw=opt.qw(our)))
            add("l%d.w_down" % l, p + granite.FUSED_DOWN, opt.wtype, hidden, inter, s_res)
        else:
            add("l%d.w_gate" % l, p + "mlp.gate_proj.weight", opt.wtype, inter, hidden)
            add("l%d.w_up" % l, p + "mlp.up_proj.weight", opt.wtype, inter, hidden)
            add("l%d.w_down" % l, p + "mlp.down_proj.weight", opt.wtype, hidden, inter, s_res)
    add("final_norm", "model.norm.weight", pnf.F32, 1, hidden,
        gran.final_norm if gran is not None else 1.0)
    if marked:
        D = marked["dim"]
        shapes = ((1, hidden), (1, hidden), (D, hidden), (1, D), (D, hidden), (1, D))
        for st, our, (rows, cols) in zip(K2TYPE_HEAD, K2TYPE_NAMES, shapes):
            add(our, "pointer_head." + st, pnf.F32, rows, cols)
    else:
        b.gen(gendefaults.resolve("llama", chat, name, path, shape=b.shape()))
    b.write(out_path, tok_blob)


# ----------------------------------------------------- safetensors: spark --

def convert_spark_hf(path, out_path, opt, cfg, src):
    """Spark-X2.5, and X2.6, which is the 4B's config byte for byte with a
    new base and post-train under it and a template variant of its own.

    Three things make it not-llama, and each one is a param rather than a code
    path in the engine:
      * layer_types repeats [sliding, sliding, sliding, full], so only one
        layer in four needs a growing KV cache.
      * RoPE differs per layer type: theta and partial_rotary_factor both.
      * every head has a scalar output gate, g = sigmoid(x . gate[h]), applied
        to the attention output before wo; and the MLP is GeGLU, not SwiGLU.

    q, k and v ship fused as one q_k_v_proj. They are split here into the
    canonical wq/wk/wv, so the engine never learns that some checkpoints fuse
    them — and so their types stay independently choosable, which is the
    decision Q4_K_M makes for MiniCPM5 and might make here.
    """
    n_layers = cfg["num_hidden_layers"]
    hidden = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    inter = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]
    eps = cfg.get("rms_norm_eps", 1e-6)
    window = cfg.get("sliding_window", 512)
    tied = bool(cfg.get("tie_word_embeddings", True))
    max_seq = opt.max_seq or cfg.get("max_position_embeddings", 1 << 20)
    layer_types = cfg["layer_types"]
    rp = cfg.get("rope_parameters", {})
    full = rp.get("full_attention", {})
    slid = rp.get("sliding_attention", {})
    # Spark states its RoPE once per layer type. Neither nest may reshape the
    # band: the engine keeps one scaling for the whole model, so a checkpoint
    # that scaled only its full-attention layers has no honest conversion.
    check_rope_types([("full-attention", full), ("sliding", slid)], path)
    q_dim, kv_dim = n_heads * head_dim, n_kv * head_dim
    if cfg.get("hidden_act", "gelu") != "gelu":
        raise SystemExit("spark: hidden_act=%r is not GeGLU" % cfg.get("hidden_act"))

    # X2.6 is X2.5's config with a new post-train, so only the template's
    # variant says which release this is
    chat = chat_id_for("spark", "", "", (), template=hf_chat_template(path))
    # sized as the repos write it: XHToken/Spark-X2.5-1.7B, Spark-X2.5-4B and
    # Spark-X2.6-4B ("%.1fB" once served the 4B as Spark-X2.5-4.0B)
    name = opt.name or "Spark-X%s-%sB" % ("2.6" if chat == tokblob.CHAT_SPARK26 else "2.5",
                                          "4" if hidden >= 2560 else "1.7")
    log("%s: %d layers, hidden %d, %d/%d heads x %d, ffn %d, vocab %d, window %d"
        % (name, n_layers, hidden, n_heads, n_kv, head_dim, inter, vocab, window))

    tok_blob, id_str, pretok = tokenizer_from_json(os.path.join(path, "tokenizer.json"), vocab)

    b = Build("spark", name, opt.wtype, pnf.SRC_BF16, opt)
    b.u32("n_layers", n_layers)
    b.u32("hidden", hidden)
    b.u32("vocab", vocab)
    b.u32("max_seq_len", max_seq)
    b.f32("rms_eps", eps)
    b.u32("tie_embeddings", 1 if tied else 0)
    b.u32("tok.pretok", pretok)
    ignore_merges(b, os.path.join(path, "tokenizer.json"), pretok)
    b.u32("tok.chat", chat)
    log("  chat template: %s" % tokblob.CHAT_NAMES[chat])
    stops = b.stop_tokens(cfg.get("bos_token_id"), hf_stop_tokens(cfg, path, id_str))
    b.u32("n_heads", n_heads)
    b.u32("n_kv_heads", n_kv)
    b.u32("head_dim", head_dim)
    b.u32("intermediate", inter)
    b.u32("sliding_window", window)
    b.f32("rope_theta_full", full.get("rope_theta", 5000000.0))
    b.f32("rope_theta_sliding", slid.get("rope_theta", 10000.0))
    b.f32("rotary_full", full.get("partial_rotary_factor", 0.25))
    b.f32("rotary_sliding", slid.get("partial_rotary_factor", 1.0))
    for l, t in enumerate(layer_types):
        b.u32("l%d.kind" % l, 0 if t == "full_attention" else 1)
    log("  stop tokens: %s" % ", ".join("%d %r" % (i, id_str[i]) for i in stops))

    lmh = opt.lmhead if opt.lmhead is not None else opt.head_default()
    emb = opt.embed if opt.embed is not None else (lmh if tied else opt.wtype)

    def add(our, src_name, type_, rows, cols):
        type_ = opt.pick(our, type_, cols)
        shape = src.shape(src_name)
        got = (shape[0], shape[1]) if len(shape) > 1 else (1, shape[0])
        if got != (rows, cols):
            raise SystemExit("%s: shape %s != expected [%d,%d]" % (src_name, got, rows, cols))
        dims = (rows, cols) if rows > 1 else (cols,)
        b.tensor(our, type_, dims, st_producer(src, src_name, rows, cols, type_, qw=opt.qw(our)))

    add("embedding", "model.embedding.weight", emb, vocab, hidden)
    if not tied:
        add("lm_head", "lm_head.weight", lmh, vocab, hidden)
    for l in range(n_layers):
        p = "model.layers.%d." % l
        add("l%d.attn_norm" % l, p + "input_layernorm.weight", pnf.F32, 1, hidden)
        # the fused [q_dim + 2*kv_dim, hidden] projection, split by row range
        qkv = p + "self_attn.q_k_v_proj.weight"
        shape = src.shape(qkv)
        if tuple(shape) != (q_dim + 2 * kv_dim, hidden):
            raise SystemExit("%s: shape %s != expected [%d,%d]"
                             % (qkv, shape, q_dim + 2 * kv_dim, hidden))
        for nm, r0, nrows in (("wq", 0, q_dim), ("wk", q_dim, kv_dim),
                              ("wv", q_dim + kv_dim, kv_dim)):
            our = "l%d.%s" % (l, nm)
            ty = opt.pick(our, opt.wtype, hidden)      # wv is a promoted class
            b.tensor(our, ty, (nrows, hidden),
                     _slice_producer(src, qkv, r0, nrows, hidden, ty, qw=opt.qw(our)))
        # one row per head into a sigmoid: tiny, and f32 keeps the gate exact
        add("l%d.gate" % l, p + "self_attn.g_proj.weight", pnf.F32, n_heads, hidden)
        add("l%d.wo" % l, p + "self_attn.out_proj.weight", opt.wtype, hidden, q_dim)
        add("l%d.ffn_norm" % l, p + "post_attention_layernorm.weight", pnf.F32, 1, hidden)
        add("l%d.w_gate" % l, p + "mlp.gate_proj.weight", opt.wtype, inter, hidden)
        add("l%d.w_up" % l, p + "mlp.up_proj.weight", opt.wtype, inter, hidden)
        add("l%d.w_down" % l, p + "mlp.down_proj.weight", opt.wtype, hidden, inter)
    add("final_norm", "model.norm.weight", pnf.F32, 1, hidden)
    b.gen(gendefaults.resolve("spark", chat, name, path, shape=b.shape()))
    b.write(out_path, tok_blob)


def convert_gemma4_hf(path, out_path, opt, cfg, src):
    """EmbeddingGemma 2's text tower (the encoder only; Gemma 4 chat
    checkpoints are refused).

    Folded here so arch/gemma4.c never sees them:
      * the sqrt(hidden) embedding scale, into the embedding - there is no
        tied head in this file to want it unscaled;
      * Gemma's attention logit has no 1/sqrt(head_dim); core's has, so q_norm
        carries sqrt(head_dim) to cancel it;
      * the 1/sqrt(hidden) PLE projection scale, into the projection, which is
        also cut into one [ple_dim, hidden] slice per layer;
      * v's RMSNorm has no weight; it is written as ones.
    The vision tower goes in after the text tower (add_gemma4_vision) unless
    --vision-type is none; the audio tower is not read.
    """
    tc = cfg["text_config"]
    n_layers, hidden = tc["num_hidden_layers"], tc["hidden_size"]
    n_heads, inter, vocab = tc["num_attention_heads"], tc["intermediate_size"], tc["vocab_size"]
    ple_dim, emb_dim = tc["hidden_size_per_layer_input"], tc["embedding_dim"]
    hd_s, kv_s = tc["head_dim"], tc["num_key_value_heads"]
    plc = tc.get("per_layer_config") or {}
    full = [l for l, t in enumerate(tc["layer_types"]) if t == "full_attention"]
    fl = plc.get("%02d" % full[0]) or plc.get(str(full[0])) or {}
    hd_f, kv_f = fl.get("head_dim", 512), fl.get("num_key_value_heads", 1)
    rp = tc["rope_parameters"]
    for kind in ("full_attention", "sliding_attention"):
        if rp[kind].get("rope_type", "default") != "default":
            raise SystemExit("gemma4: %s rope_type %r is not converted yet"
                             % (kind, rp[kind]["rope_type"]))
    if tc.get("hidden_activation") != "gelu_pytorch_tanh":
        raise SystemExit("gemma4: hidden_activation %r" % tc.get("hidden_activation"))
    max_seq = opt.max_seq or 8192      # the model card's context, not the rope's 262144
    name = opt.name or "EmbeddingGemma-2"
    log("%s: %d layers, hidden %d, %d heads, kv %d x %d sliding / %d x %d full, ffn %d, "
        "ple %d, out %d" % (name, n_layers, hidden, n_heads, kv_s, hd_s, kv_f, hd_f,
                            inter, ple_dim, emb_dim))

    tj = json.load(open(os.path.join(path, "tokenizer.json")))
    tok_blob, id_str, pretok = tokenizer_from_json(os.path.join(path, "tokenizer.json"), vocab)
    b = Build("gemma4", name, opt.wtype, pnf.SRC_BF16, opt)
    b.u32("n_layers", n_layers)
    b.u32("hidden", hidden)
    b.u32("vocab", vocab)
    b.u32("max_seq_len", max_seq)
    b.f32("rms_eps", tc.get("rms_norm_eps", 1e-6))
    b.u32("tie_embeddings", 1)         # no head; core binds lm_head to something
    b.u32("tok.pretok", pretok)
    ignore_merges(b, os.path.join(path, "tokenizer.json"), pretok)
    b.u32("tok.chat", tokblob.CHAT_CHATML)
    b.stop_tokens(tc.get("bos_token_id"), [tc.get("eos_token_id")])
    b.u32("bidirectional", 1)
    b.u32("n_heads", n_heads)
    b.u32("head_dim", hd_s)
    b.u32("n_kv_heads", kv_s)
    b.u32("head_dim_full", hd_f)
    b.u32("n_kv_heads_full", kv_f)
    b.u32("intermediate", inter)
    b.u32("ple_dim", ple_dim)
    # HF's bidirectional window is a radius: |q - k| <= sliding_window
    b.u32("sliding_window", tc["sliding_window"])
    b.f32("rope_theta_full", rp["full_attention"]["rope_theta"])
    b.f32("rope_theta_sliding", rp["sliding_attention"]["rope_theta"])
    for l, t in enumerate(tc["layer_types"]):
        b.u32("l%d.kind" % l, 0 if t == "full_attention" else 1)
    embed_params(b, path, tj, id_str, log)

    P = "language_model."

    def add(our, src_name, type_, rows, cols, scale=1.0, row0=0):
        type_ = opt.pick(our, type_, cols)
        dims = (rows, cols) if rows > 1 else (cols,)
        if row0:
            b.tensor(our, type_, dims, _slice_producer(src, src_name, row0, rows, cols, type_,
                                                       scale=scale, qw=opt.qw(our)))
        else:
            b.tensor(our, type_, dims, st_producer(src, src_name, rows, cols, type_,
                                                   scale=scale, qw=opt.qw(our)))

    def const(our, values):
        a = np.asarray(values, np.float32)
        b.tensor(our, pnf.F32, (a.size,), lambda a=a: a.tobytes())

    emb = opt.embed if opt.embed is not None else opt.wtype
    add("embedding", P + "embed_tokens.weight", emb, vocab, hidden, scale=hidden ** 0.5)
    add("embed_proj", P + "embedding_projection.weight", pnf.F32, emb_dim, hidden)
    add("ple_norm", P + "ple.per_layer_projection_norm.weight", pnf.F32, 1, ple_dim)
    wt = opt.wtype
    for l in range(n_layers):
        p = P + "layers.%d." % l
        hd, kv = (hd_f, kv_f) if l in full else (hd_s, kv_s)
        add("l%d.attn_norm" % l, p + "input_layernorm.weight", pnf.F32, 1, hidden)
        add("l%d.wq" % l, p + "self_attn.q_proj.weight", wt, n_heads * hd, hidden)
        add("l%d.wk" % l, p + "self_attn.k_proj.weight", wt, kv * hd, hidden)
        add("l%d.wv" % l, p + "self_attn.v_proj.weight", wt, kv * hd, hidden)
        add("l%d.q_norm" % l, p + "self_attn.q_norm.weight", pnf.F32, 1, hd, scale=hd ** 0.5)
        add("l%d.k_norm" % l, p + "self_attn.k_norm.weight", pnf.F32, 1, hd)
        const("l%d.v_norm" % l, np.ones(hd))
        add("l%d.wo" % l, p + "self_attn.o_proj.weight", wt, hidden, n_heads * hd)
        add("l%d.post_attn_norm" % l, p + "post_attention_layernorm.weight", pnf.F32, 1, hidden)
        add("l%d.ffn_norm" % l, p + "pre_feedforward_layernorm.weight", pnf.F32, 1, hidden)
        add("l%d.w_gate" % l, p + "mlp.gate_proj.weight", wt, inter, hidden)
        add("l%d.w_up" % l, p + "mlp.up_proj.weight", wt, inter, hidden)
        add("l%d.w_down" % l, p + "mlp.down_proj.weight", wt, hidden, inter)
        add("l%d.post_ffn_norm" % l, p + "post_feedforward_layernorm.weight", pnf.F32, 1, hidden)
        add("l%d.ple_proj" % l, P + "ple.per_layer_model_projection.weight", wt, ple_dim, hidden,
            scale=hidden ** -0.5, row0=l * ple_dim)
        add("l%d.ple_gate" % l, p + "ple_block.per_layer_input_gate.weight", wt, ple_dim, hidden)
        add("l%d.ple_up" % l, p + "ple_block.per_layer_projection.weight", wt, hidden, ple_dim)
        add("l%d.post_ple_norm" % l, p + "ple_block.post_per_layer_input_norm.weight",
            pnf.F32, 1, hidden)
        add("l%d.scalar" % l, p + "layer_scalar", pnf.F32, 1, 1)
    add("final_norm", P + "norm.weight", pnf.F32, 1, hidden)
    add_gemma4_vision(b, path, opt, cfg, src)
    b.write(out_path, tok_blob)


def modernbert_layer_kinds(cfg):
    """0 (global) or 1 (window) per layer: config.json's layer_types when it
    has them, else transformers' default, global where layer % n == 0."""
    n_layers = cfg["num_hidden_layers"]
    lt = cfg.get("layer_types")
    if lt:
        if len(lt) != n_layers or set(lt) - {"full_attention", "sliding_attention"}:
            raise SystemExit("modernbert: layer_types %r" % lt)
        return [0 if t == "full_attention" else 1 for t in lt]
    every = cfg.get("global_attn_every_n_layers", 1)
    return [0 if l % every == 0 else 1 for l in range(n_layers)]


# --equalize: SmoothQuant's per-channel scale, s = max|x|^a / max|W col|^(1-a),
# rounded to a power of two so every fold is exact in fp32 (an equalized f32
# file gives the f32 file's bytes, tests/mmbertcalib.py --check). a is the
# measured best on the int8 path: masked-token nll of q8_0 against f32
# (tests/mmbertquant.py, 29,272 tokens) is +0.0041 (t +7.34) unequalized and
# +0.0022 / +0.0013 / +0.0027 / +0.0026 / +0.0028 at a = 0.5 / 0.6 / 0.65 /
# 0.7 / 0.85. The curve is jagged, because the rounding moves in steps and
# the score is set by a few switching positions (README, "mmBERT-small").
EQUALIZE_ALPHA = 0.6


class ModernbertFold:
    """A checkpoint source whose rows come out equalized: each tensor's
    columns and rows multiplied by the fold's vectors on the way through, so
    the producers are the stock ones. Per layer l, with the activation maxima
    from `stats` (tests/mmbertcalib.py):

      A  attn_norm /= s, Wqkv columns *= s     (l > 0: layer 0 reads the
         residual itself, and a scale there would reach every later norm)
      B  Wqkv's V rows /= s, attn.Wo columns *= s
      C  mlp_norm /= s, mlp.Wi columns *= s
      D  mlp.Wi's linear half /= s by row, mlp.Wo columns *= s
    """

    def __init__(self, src, stats, n_layers, hidden, inter, alpha=EQUALIZE_ALPHA):
        self.src, self.cols, self.rowmul = src, {}, {}
        for k, dim in (("A", hidden), ("B", hidden), ("C", hidden), ("D", inter)):
            if k not in stats or stats[k].shape != (n_layers, dim):
                raise SystemExit("--equalize: %s is not [%d][%d]" % (k, n_layers, dim))
        def colmax(name):
            r = src.shape(name)[0]
            return np.abs(src.rows(name, 0, r)).max(0)
        def scale(x, w):
            s = np.power(np.maximum(x, 1e-5), alpha) / np.power(np.maximum(w, 1e-5), 1 - alpha)
            return np.exp2(np.round(np.log2(s))).astype(np.float32)
        self.moved = []
        for l in range(n_layers):
            p = "model.layers.%d." % l
            qkv, wo, wi, wd = (p + "attn.Wqkv.weight", p + "attn.Wo.weight",
                               p + "mlp.Wi.weight", p + "mlp.Wo.weight")
            ones_q = np.ones(3 * hidden, np.float32)
            ones_i = np.ones(2 * inter, np.float32)
            sB = scale(stats["B"][l], colmax(wo))
            sC = scale(stats["C"][l], colmax(wi))
            sD = scale(stats["D"][l], colmax(wd))
            if l > 0:
                sA = scale(stats["A"][l], colmax(qkv))
                self.cols[qkv] = sA
                self.cols[p + "attn_norm.weight"] = 1 / sA
                self.moved.append(("A", l, sA))
            ones_q[2 * hidden:] = 1 / sB
            self.rowmul[qkv] = ones_q
            self.cols[wo] = sB
            self.cols[wi] = sC
            self.cols[p + "mlp_norm.weight"] = 1 / sC
            ones_i[inter:] = 1 / sD
            self.rowmul[wi] = ones_i
            self.cols[wd] = sD
            self.moved += [("B", l, sB), ("C", l, sC), ("D", l, sD)]

    def rows(self, name, r0, r1, col0=0, col1=None, cols=None):
        a = self.src.rows(name, r0, r1, col0, col1, cols)
        c, r = self.cols.get(name), self.rowmul.get(name)
        if c is None and r is None:
            return a
        a = np.array(a, np.float32)
        if c is not None:
            a *= c[col0:col0 + a.shape[1]][None, :]
        if r is not None:
            a *= r[r0:r1][:, None]
        return a

    def largest(self):
        """Per fold point, the five layers whose top scale stands furthest
        above the layer's median: what the fold moved."""
        out = []
        for pt in "ABCD":
            rows = [(float(np.log2(s).max() - np.median(np.log2(s))), l, int(np.argmax(s)), float(s.max()))
                    for q, l, s in self.moved if q == pt]
            rows.sort(reverse=True)
            out.append("%s %s" % (pt, ", ".join("l%d ch%d x%g" % (l, c, m) for _, l, c, m in rows[:5])))
        return out

    def __getattr__(self, k):
        return getattr(self.src, k)


def convert_modernbert_hf(path, out_path, opt, cfg, src):
    """A ModernBERT encoder (mmBERT): the body, its embedding LayerNorm and
    the final norm. An MLM head in the checkpoint is not read.

    Cut here so arch/modernbert.c never sees them: Wqkv into wq, wk and wv
    (transformers views its rows as [3][heads][head_dim]), and Wi into
    w_gate, the half GELU is applied to, and w_up (`input, gate =
    Wi(x).chunk(2)`, `act(input) * gate`). Everything ModernBERT can switch
    on that pinfer does not run - biases, an activation other than erf GELU,
    a rope other than the default - is refused rather than dropped.
    """
    for key in ("attention_bias", "mlp_bias", "norm_bias"):
        if cfg.get(key):
            raise SystemExit("modernbert: %s is set; arch/modernbert.c has no biases" % key)
    if cfg.get("hidden_activation", "gelu") != "gelu":
        raise SystemExit("modernbert: hidden_activation %r" % cfg.get("hidden_activation"))
    rp = cfg.get("rope_parameters") or {}
    for kind, v in rp.items():
        if v and v.get("rope_type", "default") != "default":
            raise SystemExit("modernbert: %s rope_type %r" % (kind, v["rope_type"]))
    theta_g = ((rp.get("full_attention") or {}).get("rope_theta")
               or cfg.get("global_rope_theta", 160000.0))
    theta_l = ((rp.get("sliding_attention") or {}).get("rope_theta")
               or cfg.get("local_rope_theta") or theta_g)
    n_layers, hidden = cfg["num_hidden_layers"], cfg["hidden_size"]
    n_heads, inter, vocab = cfg["num_attention_heads"], cfg["intermediate_size"], cfg["vocab_size"]
    hd = hidden // n_heads
    if hd * n_heads != hidden:
        raise SystemExit("modernbert: hidden %d over %d heads" % (hidden, n_heads))
    # transformers' window is a radius, abs(q - k) <= local_attention // 2,
    # and so is core's encoder window
    window = cfg.get("local_attention", 128) // 2
    kinds = modernbert_layer_kinds(cfg)
    if opt.equalize is not None:
        src = ModernbertFold(src, opt.equalize, n_layers, hidden, inter)
        for line in src.largest():
            log("  equalize %s" % line)
    max_seq = opt.max_seq or cfg.get("max_position_embeddings", 8192)
    name = opt.name or os.path.basename(os.path.normpath(path))
    log("%s: %d layers, hidden %d, %d heads of %d, ffn %d, window +-%d, rope %g / %g, "
        "global layers %s" % (name, n_layers, hidden, n_heads, hd, inter, window,
                              theta_g, theta_l, [l for l, k in enumerate(kinds) if k == 0]))

    tj = json.load(open(os.path.join(path, "tokenizer.json")))
    tok_blob, id_str, pretok = tokenizer_from_json(os.path.join(path, "tokenizer.json"), vocab)
    b = Build("modernbert", name, opt.wtype, pnf.SRC_BF16, opt)
    b.u32("n_layers", n_layers)
    b.u32("hidden", hidden)
    b.u32("vocab", vocab)
    b.u32("max_seq_len", max_seq)
    b.f32("rms_eps", cfg.get("norm_eps", 1e-5))     # every LayerNorm's epsilon
    b.u32("tie_embeddings", 1)         # no head; core binds lm_head to something
    b.u32("tok.pretok", pretok)
    ignore_merges(b, os.path.join(path, "tokenizer.json"), pretok)
    b.u32("tok.chat", tokblob.CHAT_CHATML)
    b.stop_tokens(cfg.get("bos_token_id"), [cfg.get("eos_token_id")])
    bos, eos = post_wrap(tj, id_str)
    b.i32("embed.bos", bos)            # what the tokenizer wraps a text in: <bos> A <eos>
    b.i32("embed.eos", eos)
    b.u32("bidirectional", 1)
    # K and V in fp32 (core/pinfer.h, kv_f32) only when asked (--kv-f32), for
    # the reference build that tests/mmbertcheck.py parity holds to fp64
    # transformers (make check-mmbert-convert). The f32
    # file through the fp16 cache fails the parity gate on all 17 cases,
    # median rms_ratio 131 and a position at cosine 0.99828; through fp32 it
    # passes, median 0.33 (tests/mmbertcheck.py parity, PN_KV16=1 for the
    # first). K and V are not large (|k| <= 16.1, |v| <= 10.5): the rounding
    # lands on the global layers' sharpest scores, channels 31/63 and 0/32,
    # the two slowest rope pairs at theta 160000. A quantized body's own
    # error swamps it: masked-token nll of q8_0 through fp16 against fp32 is
    # +0.0002 +- 0.0005, t +0.42 over 29272 tokens (tests/mmbertquant.py,
    # README "mmBERT"). And the shipped f32 body loses nothing on it either:
    # its nll through fp16 is -0.0000, t -1.11, while fp32 K/V costs 26% at 16
    # threads on the 9950X (6,008.5 against 4,772.8 tok/s, attn_f32_worker
    # parallelizes worse). So every shipped build takes the fp16 cache.
    if opt.kv_f32:
        b.u32("kv_f32", 1)
    b.u32("n_heads", n_heads)
    b.u32("head_dim", hd)
    b.u32("intermediate", inter)
    b.u32("sliding_window", window)
    b.f32("rope_theta_full", theta_g)
    b.f32("rope_theta_sliding", theta_l)
    for l, k in enumerate(kinds):
        b.u32("l%d.kind" % l, k)

    def add(our, src_name, type_, rows, cols, row0=None):
        type_ = opt.pick(our, type_, cols)
        dims = (rows, cols) if rows > 1 else (cols,)
        if row0 is not None:
            b.tensor(our, type_, dims, _slice_producer(src, src_name, row0, rows, cols, type_,
                                                       qw=opt.qw(our)))
        else:
            b.tensor(our, type_, dims, st_producer(src, src_name, rows, cols, type_,
                                                   qw=opt.qw(our)))

    P = "model."
    emb = opt.embed if opt.embed is not None else opt.wtype
    add("embedding", P + "embeddings.tok_embeddings.weight", emb, vocab, hidden)
    add("embed_norm", P + "embeddings.norm.weight", pnf.F32, 1, hidden)
    wt = opt.wtype
    for l in range(n_layers):
        p = P + "layers.%d." % l
        if l > 0:
            add("l%d.attn_norm" % l, p + "attn_norm.weight", pnf.F32, 1, hidden)
        for i, w in enumerate(("wq", "wk", "wv")):
            add("l%d.%s" % (l, w), p + "attn.Wqkv.weight", wt, hidden, hidden, row0=i * hidden)
        add("l%d.wo" % l, p + "attn.Wo.weight", wt, hidden, hidden)
        add("l%d.mlp_norm" % l, p + "mlp_norm.weight", pnf.F32, 1, hidden)
        add("l%d.w_gate" % l, p + "mlp.Wi.weight", wt, inter, hidden, row0=0)
        add("l%d.w_up" % l, p + "mlp.Wi.weight", wt, inter, hidden, row0=inter)
        add("l%d.w_down" % l, p + "mlp.Wo.weight", wt, hidden, inter)
    add("final_norm", P + "final_norm.weight", pnf.F32, 1, hidden)
    modernbert_token_heads(b, path, cfg, src, add, hidden)
    b.write(out_path, tok_blob)


TOKEN_HEADS_MAX = 8      # core/pinfer.h, PN_MAX_TOKEN_HEADS


def modernbert_token_heads(b, path, cfg, src, add, hidden):
    """The token-classification heads, if the checkpoint has any
    (docs/token-classification.md). Two shapes are read:

      * token_heads.json beside the weights: {"prediction_head": bool,
        "heads": [{"name": ..., "labels": [...]}, ...]}, the heads'
        tensors token_heads.<name>.weight / .bias, the trunk's head.dense
        and head.norm (ModernBertPredictionHead's names), and
      * transformers' own ModernBertForTokenClassification: head.* and
        classifier.weight / .bias, the labels from config.json's id2label,
        written as one head named "classifier".

    An MLM checkpoint's head (head.* with a decoder) is neither, and is left
    out. Every head and the trunk go in as f32: they are a few hundred KB
    beside the body, and a head is read once per position."""
    sidecar = os.path.join(path, "token_heads.json")
    archs = cfg.get("architectures") or []
    if os.path.exists(sidecar):
        spec = json.load(open(sidecar))
        pre = bool(spec.get("prediction_head", True))
        heads = [(h["name"], list(h["labels"]), "token_heads.%s." % h["name"])
                 for h in spec.get("heads", [])]
    elif "ModernBertForTokenClassification" in archs and src.has("classifier.weight"):
        pre = True
        n = src.shape("classifier.weight")[0]
        i2l = cfg.get("id2label") or {}
        labels = [i2l.get(str(i), i2l.get(i, "LABEL_%d" % i)) for i in range(n)]
        heads = [("classifier", labels, "classifier.")]
    else:
        return
    if not heads or len(heads) > TOKEN_HEADS_MAX:
        raise SystemExit("modernbert: %d token heads; 1 to %d are carried"
                         % (len(heads), TOKEN_HEADS_MAX))
    b.u32("tc.n_heads", len(heads))
    b.u32("tc.pre", 1 if pre else 0)
    if pre:
        if cfg.get("classifier_activation", "gelu") != "gelu":
            raise SystemExit("modernbert: classifier_activation %r; the trunk's GELU is erf"
                             % cfg.get("classifier_activation"))
        b.f32("tc.eps", cfg.get("norm_eps", 1e-5))
        add("tc.dense", "head.dense.weight", pnf.F32, hidden, hidden)
        if src.has("head.dense.bias"):
            add("tc.dense_b", "head.dense.bias", pnf.F32, 1, hidden)
        add("tc.norm", "head.norm.weight", pnf.F32, 1, hidden)
        if src.has("head.norm.bias"):
            add("tc.norm_b", "head.norm.bias", pnf.F32, 1, hidden)
    for i, (name, labels, prefix) in enumerate(heads):
        w = prefix + "weight"
        shape = src.shape(w)
        if len(shape) != 2 or shape[1] != hidden or shape[0] != len(labels):
            raise SystemExit("modernbert: %s is %s, not [%d labels][%d]"
                             % (w, shape, len(labels), hidden))
        for text in [name] + labels:
            if not isinstance(text, str) or not text or "\n" in text or "\0" in text:
                raise SystemExit("modernbert: head or label name %r" % (text,))
        add("tc.h%d.w" % i, w, pnf.F32, len(labels), hidden)
        if src.has(prefix + "bias"):
            add("tc.h%d.b" % i, prefix + "bias", pnf.F32, 1, len(labels))
        b.derived_meta["tc.h%d.name" % i] = name
        b.derived_meta["tc.h%d.labels" % i] = "\n".join(labels)
        log("  token head %d %r: %d labels%s" % (i, name, len(labels),
                                                 ", after the prediction head" if pre else ""))


def _rows_producer(src, name, index, cols, dst_type, scale=1.0, qw=None):
    """Rows `index` of `name`, in that order: a permutation of a small matrix,
    read whole and reindexed."""
    def produce():
        a = src.rows(name, 0, src.shape(name)[0])[np.asarray(index)]
        return kquant.quantize_rows(a if scale == 1.0 else a * scale, dst_type, qw).tobytes()
    return produce


def convert_gemma4_chat_hf(path, out_path, opt, cfg, src):
    """Gemma 4 E2B (and E4B, which is the same block wider): the decoder.

    Beside EmbeddingGemma 2's block (convert_gemma4_hf) this has
      * a per-layer token table, embed_tokens_per_layer [vocab][layers*256],
        written last as `ple_table` with its sqrt(256) and the 1/sqrt(2) that
        averages it with the projection folded in (that 1/sqrt(2) also goes
        on ple_norm, the other half of the average). --ple picks its type;
      * KV sharing: the last num_kv_shared_layers layers carry k_proj/v_proj
        in the checkpoint but transformers never loads them. Each reads the
        cache of the last earlier layer of its own kind, written here as
        l<i>.kv_from, and its k/v tensors are not written;
      * proportional rope on the full layers, as core's partial rotary after
        a lane permutation of q and k (rope.proportional_lanes) and theta raised
        to rot_dim/head_dim: 1/theta^(2i/head_dim) = 1/(theta^(rot/head))^(2i/rot);
      * a tied head, so the sqrt(hidden) embedding scale cannot go into the
        table and is the `embed_scale` param, and a final logit softcap
        (`logit_softcap`).
    The vision tower goes in before the token table (add_gemma4_vision) unless
    --vision-type is none, and then the table's image-token row is the pad's;
    the audio tower is not read.
    """
    tc = cfg["text_config"]
    for key, ok in (("enable_moe_block", (False, None)), ("attention_k_eq_v", (False, None)),
                    ("use_bidirectional_attention", (None, False))):
        if tc.get(key) not in ok:
            raise SystemExit("gemma4: %s=%r is not converted yet" % (key, tc.get(key)))
    if tc.get("hidden_activation") != "gelu_pytorch_tanh":
        raise SystemExit("gemma4: hidden_activation %r" % tc.get("hidden_activation"))
    n_layers, hidden = tc["num_hidden_layers"], tc["hidden_size"]
    n_heads, inter, vocab = tc["num_attention_heads"], tc["intermediate_size"], tc["vocab_size"]
    ple_dim = tc["hidden_size_per_layer_input"]
    hd_s, kv_s = tc["head_dim"], tc["num_key_value_heads"]
    hd_f = tc.get("global_head_dim") or hd_s
    kv_f = tc.get("num_global_key_value_heads") or kv_s
    if tc.get("vocab_size_per_layer_input", vocab) != vocab:
        raise SystemExit("gemma4: a per-layer vocabulary of %d against %d"
                         % (tc["vocab_size_per_layer_input"], vocab))
    types = tc["layer_types"]
    full = [l for l, t in enumerate(types) if t == "full_attention"]
    n_shared = tc.get("num_kv_shared_layers") or 0
    first_shared = n_layers - n_shared
    kv_from = list(range(n_layers))
    for l in range(first_shared, n_layers):
        kv_from[l] = max(i for i in range(first_shared) if types[i] == types[l])

    rp = tc["rope_parameters"]
    fr, sr = rp["full_attention"], rp["sliding_attention"]
    for kind, r in (("full_attention", fr), ("sliding_attention", sr)):
        if r.get("rope_type", "default") not in ("default", "proportional") \
                or r.get("factor", 1.0) != 1.0:
            raise SystemExit("gemma4: %s rope %r is not converted yet" % (kind, r))
    if sr.get("rope_type", "default") != "default" or sr.get("partial_rotary_factor", 1.0) != 1.0:
        raise SystemExit("gemma4: the sliding layers' rope %r is not converted yet" % sr)
    rot_f = hd_f
    if fr.get("rope_type") == "proportional":
        rot_f = 2 * int(fr.get("partial_rotary_factor", 1.0) * hd_f // 2)
    theta_f = fr["rope_theta"] ** (rot_f / hd_f)
    perm = rope.proportional_lanes(hd_f, rot_f) if rot_f != hd_f else None

    max_seq = opt.max_seq or tc.get("max_position_embeddings", 131072)
    name = opt.name or os.path.basename(os.path.normpath(path))
    log("%s: %d layers, hidden %d, %d heads, kv %d x %d sliding / %d x %d full, ffn %d, "
        "ple %d, %d layers share kv (from %s)"
        % (name, n_layers, hidden, n_heads, kv_s, hd_s, kv_f, hd_f, inter, ple_dim,
           n_shared, sorted(set(kv_from[first_shared:]))))
    log("  full rope: %d of %d lanes, theta %.6g (= %.6g ** %d/%d)"
        % (rot_f, hd_f, theta_f, fr["rope_theta"], rot_f, hd_f))

    tok_blob, id_str, pretok = tokenizer_from_json(os.path.join(path, "tokenizer.json"), vocab)
    b = Build("gemma4", name, opt.wtype, pnf.SRC_BF16, opt)
    b.u32("n_layers", n_layers)
    b.u32("hidden", hidden)
    b.u32("vocab", vocab)
    b.u32("max_seq_len", max_seq)
    b.f32("rms_eps", tc.get("rms_norm_eps", 1e-6))
    b.u32("tie_embeddings", 1)
    b.f32("embed_scale", np.float32(hidden ** 0.5))
    if tc.get("final_logit_softcapping"):
        b.f32("logit_softcap", tc["final_logit_softcapping"])
    b.u32("tok.pretok", pretok)
    ignore_merges(b, os.path.join(path, "tokenizer.json"), pretok)
    chat = chat_id_for("gemma4", "", name, (), template=hf_chat_template(path))
    b.u32("tok.chat", chat)
    log("  chat template: %s" % tokblob.CHAT_NAMES[chat])
    stops = b.stop_tokens(tc.get("bos_token_id", 2), hf_stop_tokens(cfg, path, id_str))
    log("  stop tokens: %s" % ", ".join("%d %r" % (i, id_str[i]) for i in stops))
    b.u32("n_heads", n_heads)
    b.u32("head_dim", hd_s)
    b.u32("n_kv_heads", kv_s)
    b.u32("head_dim_full", hd_f)
    b.u32("n_kv_heads_full", kv_f)
    b.u32("ple_dim", ple_dim)
    b.u32("sliding_window", tc["sliding_window"])
    b.f32("rope_theta_full", theta_f)
    b.u32("rope_dim_full", rot_f)
    b.f32("rope_theta_sliding", sr["rope_theta"])
    for l, t in enumerate(types):
        b.u32("l%d.kind" % l, 0 if t == "full_attention" else 1)
        if kv_from[l] != l:
            b.u32("l%d.kv_from" % l, kv_from[l])

    P = "model.language_model."

    def add(our, src_name, type_, rows, cols, scale=1.0, row0=None, index=None):
        type_ = opt.pick(our, type_, cols)
        got = tuple(src.shape(src_name))
        if index is None and row0 is None and got != ((rows, cols) if rows > 1 else (cols,)):
            raise SystemExit("%s: shape %s != expected [%d,%d]" % (src_name, got, rows, cols))
        dims = (rows, cols) if rows > 1 else (cols,)
        if index is not None:
            prod = _rows_producer(src, src_name, index, cols, type_, scale, opt.qw(our)) \
                if rows > 1 else (lambda: (src.rows(src_name, 0, 1, cols=got[0])[0][index]
                                           * scale).astype(np.float32).tobytes())
        elif row0 is not None:
            prod = _slice_producer(src, src_name, row0, rows, cols, type_, scale=scale,
                                   qw=opt.qw(our))
        else:
            prod = st_producer(src, src_name, rows, cols, type_, scale=scale, qw=opt.qw(our))
        b.tensor(our, type_, dims, prod)

    def const(our, values):
        a = np.asarray(values, np.float32)
        b.tensor(our, pnf.F32, (a.size,), lambda a=a: a.tobytes())

    def heads(n, hd):
        """the permuted row order of n heads of hd lanes"""
        return [h * hd + j for h in range(n) for j in perm]

    lmh = opt.lmhead if opt.lmhead is not None else opt.head_default()
    emb = opt.embed if opt.embed is not None else lmh
    if emb != lmh:
        raise SystemExit("gemma4: the embedding is the tied head; give --lmhead, not --embed")
    add("embedding", P + "embed_tokens.weight", emb, vocab, hidden)
    add("ple_norm", P + "per_layer_projection_norm.weight", pnf.F32, 1, ple_dim,
        scale=2.0 ** -0.5)
    wt = opt.wtype
    for l in range(n_layers):
        p = P + "layers.%d." % l
        is_full = l in full
        hd, kv = (hd_f, kv_f) if is_full else (hd_s, kv_s)
        pq = heads(n_heads, hd) if is_full and perm else None
        pk = heads(kv, hd) if is_full and perm else None
        pn = perm if is_full and perm else None
        own = kv_from[l] == l
        f = src.shape(p + "mlp.gate_proj.weight")[0]
        add("l%d.attn_norm" % l, p + "input_layernorm.weight", pnf.F32, 1, hidden)
        add("l%d.wq" % l, p + "self_attn.q_proj.weight", wt, n_heads * hd, hidden, index=pq)
        if own:
            add("l%d.wk" % l, p + "self_attn.k_proj.weight", wt, kv * hd, hidden, index=pk)
            add("l%d.wv" % l, p + "self_attn.v_proj.weight", wt, kv * hd, hidden)
        add("l%d.q_norm" % l, p + "self_attn.q_norm.weight", pnf.F32, 1, hd,
            scale=hd ** 0.5, index=pn)
        if own:
            add("l%d.k_norm" % l, p + "self_attn.k_norm.weight", pnf.F32, 1, hd, index=pn)
            const("l%d.v_norm" % l, np.ones(hd))
        add("l%d.wo" % l, p + "self_attn.o_proj.weight", wt, hidden, n_heads * hd)
        add("l%d.post_attn_norm" % l, p + "post_attention_layernorm.weight", pnf.F32, 1, hidden)
        add("l%d.ffn_norm" % l, p + "pre_feedforward_layernorm.weight", pnf.F32, 1, hidden)
        add("l%d.w_gate" % l, p + "mlp.gate_proj.weight", wt, f, hidden)
        add("l%d.w_up" % l, p + "mlp.up_proj.weight", wt, f, hidden)
        add("l%d.w_down" % l, p + "mlp.down_proj.weight", wt, hidden, f)
        add("l%d.post_ffn_norm" % l, p + "post_feedforward_layernorm.weight", pnf.F32, 1, hidden)
        add("l%d.ple_proj" % l, P + "per_layer_model_projection.weight", wt, ple_dim, hidden,
            scale=hidden ** -0.5, row0=l * ple_dim)
        add("l%d.ple_gate" % l, p + "per_layer_input_gate.weight", wt, ple_dim, hidden)
        add("l%d.ple_up" % l, p + "per_layer_projection.weight", wt, hidden, ple_dim)
        add("l%d.post_ple_norm" % l, p + "post_per_layer_input_norm.weight", pnf.F32, 1, hidden)
        add("l%d.scalar" % l, p + "layer_scalar", pnf.F32, 1, 1)
    add("final_norm", P + "norm.weight", pnf.F32, 1, hidden)
    vision = add_gemma4_vision(b, path, opt, cfg, src)
    # Last, so that the cold tensor is one run at the end of the file and the
    # rest is one run that load advises the kernel to read ahead.
    ple_t = opt.ple if opt.ple is not None else wt
    ple_name, ple_scale = P + "embed_tokens_per_layer.weight", ple_dim ** 0.5 * 2.0 ** -0.5
    if not vision:
        add("ple_table", ple_name, ple_t, vocab, n_layers * ple_dim, scale=ple_scale)
    else:
        # An image position reads the pad token's row of the table:
        # Gemma4Model.forward swaps the image token for the pad before the
        # lookup. The image token's own row is read by nothing else, so it is
        # written as the pad's, and the engine's lookup needs no case for it.
        img, pad = cfg["image_token_id"], tc.get("pad_token_id", 0)
        cols = n_layers * ple_dim
        ple_t = opt.pick("ple_table", ple_t, cols)

        def fill(r0, r1):
            a = src.rows(ple_name, r0, r1) * ple_scale
            if r0 <= img < r1:
                a = a.copy()
                a[img - r0] = src.rows(ple_name, pad, pad + 1)[0] * ple_scale
            return kquant.quantize_rows(a, ple_t, opt.qw("ple_table"))
        b.tensor("ple_table", ple_t, (vocab, cols), lambda: _chunked(vocab, cols, ple_t, fill))
        log("  ple_table: row %d (the image token) written as row %d (the pad)" % (img, pad))
    b.gen(gendefaults.resolve("gemma4", chat, name, path, shape=b.shape()))
    b.write(out_path, tok_blob)


def _slice_producer(src, name, row0, rows, cols, dst_type, scale=1.0, qw=None):
    def fill(r0, r1):
        a = src.rows(name, row0 + r0, row0 + r1)
        return kquant.quantize_rows(a if scale == 1.0 else a * scale, dst_type, qw)
    return lambda: _chunked(rows, cols, dst_type, fill)


# Gemma 4's position table has 10240 rows an axis; a side of the resized
# image is at most three patches per image token, so the 1120 tokens of
# transformers' largest budget (Gemma4ImageProcessor's _SUPPORTED_SOFT_TOKENS)
# reach row 3359. The rest is 42 MB of float32 nothing reads, and the engine
# caps the budget at what the table holds (arch/gemma4_vision.c).
GEMMA_VISION_MAX_TOKENS = 1120


def has_gemma4_vision(src):
    from . import ref_gemma4_vision
    return ref_gemma4_vision.hf_prefixes(src.index)[0] is not None


def add_gemma4_vision(b, path, opt, cfg, src):
    """Gemma 4's vision tower (E2B, E4B, EmbeddingGemma 2), its params and
    tensors under v.*, and the image.* params of the text half. Nothing when
    the checkpoint has no tower or --vision-type is none. Returns whether it
    wrote one.

    The tensors come from ref_gemma4_vision.HfVision, which holds the
    transforms the engine needs - q and k's lanes permuted for core's
    rotation, q_norm times sqrt(head_dim) - so the reference and the file
    cannot disagree about them. Each linear of a clipped tower carries its
    four clamps as v.l<N>.<linear>_clip."""
    if opt.vision is None or not has_gemma4_vision(src):
        return False
    from . import ref_gemma4_vision as G
    budget = opt.vision_tokens
    if budget is None:
        budget = int(cfg["vision_config"].get("default_output_length", 280))
    if not 0 < budget <= GEMMA_VISION_MAX_TOKENS:
        raise SystemExit("gemma4 vision: --vision-tokens %d is past %d"
                         % (budget, GEMMA_VISION_MAX_TOKENS))
    W = G.HfVision(path, budget, st=src)
    c = W.cfg
    H, L = c["hidden"], c["n_layers"]
    pos_rows = min(c["pos_size"], 3 * GEMMA_VISION_MAX_TOKENS)
    for key in ("image_token_id", "boi_token_id", "eoi_token_id"):
        if key not in cfg:
            raise SystemExit("gemma4 vision: config.json has no %s" % key)
    b.u32("image.pad", cfg["image_token_id"])
    b.u32("image.start", cfg["boi_token_id"])
    b.u32("image.end", cfg["eoi_token_id"])
    params = [("v.n_layers", "u32", L), ("v.hidden", "u32", H),
              ("v.n_heads", "u32", c["n_heads"]), ("v.intermediate", "u32", c["intermediate"]),
              ("v.act", "u32", 1), ("v.eps", "f32", c["eps"]),
              ("v.max_tokens", "u32", budget), ("v.min_tokens", "u32", 0),
              ("v.patch", "u32", c["patch"]), ("v.pool", "u32", c["pool"]),
              ("v.pos_size", "u32", pos_rows), ("v.rope_theta", "f32", c["rope_theta"]),
              ("v.out_hidden", "u32", c["out_hidden"])]
    for k, kind, val in params:
        (b.u32 if kind == "u32" else b.f32)(k, val)

    def kind(ty, cols):
        # a K-quant row is whole 256-weight super-blocks, as Options.pick says
        if ty in (pnf.Q4_K, pnf.Q6_K) and cols % pnf.QK_K:
            return pnf.Q4_1 if ty == pnf.Q4_K else pnf.Q8_0
        return ty

    def producer(ty, array_of):
        def produce():
            a = np.ascontiguousarray(array_of(), np.float32)
            a = a.reshape(a.shape[0] if a.ndim > 1 else 1, -1)    # a vector is one row
            return _chunked(a.shape[0], a.shape[1], ty,
                            lambda r0, r1: kquant.quantize_rows(a[r0:r1], ty))
        return produce

    mt, pt = opt.vision, opt.vision_patch or opt.vision
    jt = opt.vision_merger or opt.vision
    entries = [("v.patch", kind(pt, 3 * c["patch"] ** 2), (H, 3 * c["patch"] ** 2),
                lambda: W.array("v.patch")),
               ("v.pos", pnf.F32, (2 * pos_rows, H),
                lambda: W.array("v.pos").reshape(2, -1, H)[:, :pos_rows].reshape(-1, H))]
    for l in range(L):
        p = "v.l%d." % l
        for leaf in ("attn_norm", "q_norm", "k_norm", "post_attn_norm", "ffn_norm",
                     "post_ffn_norm"):
            n = c["head_dim"] if leaf in ("q_norm", "k_norm") else H
            entries.append((p + leaf, pnf.F32, (n,), lambda nm=p + leaf: W.array(nm)))
        for leaf in G.LINEARS:
            rows = c["intermediate"] if leaf in ("gate", "up") else H
            cols = c["intermediate"] if leaf == "down" else H
            entries.append((p + leaf, kind(mt, cols), (rows, cols),
                            lambda nm=p + leaf: W.array(nm)))
            if c["clipped"]:
                entries.append((p + leaf + "_clip", pnf.F32, (4,),
                                lambda nm=p + leaf + "_clip": W.array(nm)))
    entries.append(("v.proj", kind(jt, H), (c["out_hidden"], H), lambda: W.array("v.proj")))
    for name, ty, dims, get in entries:
        b.tensor(name, ty, dims, producer(ty, get))
    log("  vision: %d blocks, hidden %d, %d heads, MLP %d (gated), %s, pool %d -> %d; "
        "%s (patch %s, projection %s); position table %d of %d rows an axis; "
        "budget %d image tokens"
        % (L, H, c["n_heads"], c["intermediate"], "clipped" if c["clipped"] else "unclipped",
           c["pool"], c["out_hidden"], pnf.TYPE_NAMES[mt], pnf.TYPE_NAMES[pt],
           pnf.TYPE_NAMES[jt], pos_rows, c["pos_size"], budget))
    return True


# The image-token budget an LFM2.5-VL file carries (v.max_tokens), in
# ref_lfm2_vision.layout's sense: the most tokens one image takes, tiles,
# markers and thumbnail together. 256 is one crop of the checkpoint's
# max_image_tokens and never tiles; the checkpoint's own processor tiles a
# large image into up to ten 512 x 512 crops beside the thumbnail, which is
# the budget 2816. README, "LFM2.5-VL's image encoder", has the measurement.
LFM2_VISION_TOKENS = 256


def add_lfm2_vision(b, path, opt, cfg, src):
    """LFM2.5-VL's SigLIP2 tower and projector under v.*, and the image.*
    params of the text half: the pad, the run's two ends, the thumbnail's
    marker and the first of the 10 x 10 tile markers. Nothing when
    --vision-type is none. The tensors come from ref_lfm2_vision.HfVision,
    which holds the one transform (the patch embedding's columns permuted to
    channel-major), so the reference and the file cannot disagree; the MLP
    is padded to a multiple of 32 with zeros (exact: GELU(0) is 0), as
    Qwen3.5's is."""
    if opt.vision is None:
        return False
    from . import ref_lfm2_vision as V
    budget = opt.vision_tokens or LFM2_VISION_TOKENS
    W = V.HfVision(path, budget)
    c = W.cfg
    H, L, P = c["hidden"], c["n_layers"], c["patch"]
    inter = -(-c["intermediate"] // 32) * 32
    for k in ("pad", "start", "end", "thumb_id", "tile0", "tile_side"):
        name = {"pad": "image.pad", "start": "image.start", "end": "image.end",
                "thumb_id": "image.thumb", "tile0": "image.tile",
                "tile_side": "image.tile_side"}[k]
        b.u32(name, c[k])
    if c["pad"] != cfg.get("image_token_id", c["pad"]):
        raise SystemExit("lfm2_vl: <image> is %d in the tokenizer, %d in config.json"
                         % (c["pad"], cfg["image_token_id"]))
    params = [("v.n_layers", "u32", L), ("v.hidden", "u32", H),
              ("v.n_heads", "u32", c["n_heads"]), ("v.intermediate", "u32", inter),
              ("v.act", "u32", 1), ("v.eps", "f32", c["eps"]),
              ("v.max_tokens", "u32", budget), ("v.min_tokens", "u32", c["min_tokens"]),
              ("v.patch", "u32", P), ("v.merge", "u32", c["merge"]),
              ("v.pos_side", "u32", c["pos_side"]), ("v.out_hidden", "u32", c["out_hidden"]),
              ("v.tile", "u32", c["tile"]), ("v.min_tiles", "u32", c["min_tiles"]),
              ("v.max_tiles", "u32", c["max_tiles"]), ("v.thumb_tokens", "u32", c["thumb_tokens"]),
              ("v.large", "f32", c["large"]),
              ("v.filter", "u32", 1 if c["filter"] == "bilinear" else 0)]
    params += [("v.mean%d" % i, "f32", float(c["mean"][i])) for i in range(3)]
    params += [("v.std%d" % i, "f32", float(c["std"][i])) for i in range(3)]
    for k, kind, val in params:
        (b.u32 if kind == "u32" else b.f32)(k, val)

    def kind(ty, cols):
        # a K-quant row is whole 256-weight super-blocks, as Options.pick says
        if ty in (pnf.Q4_K, pnf.Q6_K) and cols % pnf.QK_K:
            return pnf.Q4_1 if ty == pnf.Q4_K else pnf.Q8_0
        return ty

    def padded(a, rows, cols):
        a = a.reshape(a.shape[0] if a.ndim > 1 else 1, -1)
        if a.shape == (rows, cols):
            return a
        out = np.zeros((rows, cols), np.float64)
        out[:a.shape[0], :a.shape[1]] = a
        return out

    def producer(ty, rows, cols, get):
        def produce():
            a = np.ascontiguousarray(padded(get(), rows, cols), np.float32)
            return _chunked(rows, cols, ty, lambda r0, r1: kquant.quantize_rows(a[r0:r1], ty))
        return produce

    mt, pt = opt.vision, opt.vision_patch or opt.vision
    jt = opt.vision_merger or opt.vision
    m4, ph, out = H * c["merge"] ** 2, c["proj_hidden"], c["out_hidden"]
    entries = [("v.patch", kind(pt, 3 * P * P), H, 3 * P * P),
               ("v.patch_b", pnf.F32, 1, H),
               ("v.pos", pnf.F32, c["pos_side"] ** 2, H)]
    for l in range(L):
        p = "v.l%d." % l
        for leaf in ("ln1", "ln1_b"):
            entries.append((p + leaf, pnf.F32, 1, H))
        for s in "qkvo":
            entries += [(p + s, kind(mt, H), H, H), (p + s + "_b", pnf.F32, 1, H)]
        entries += [(p + "ln2", pnf.F32, 1, H), (p + "ln2_b", pnf.F32, 1, H),
                    (p + "fc1", kind(mt, H), inter, H), (p + "fc1_b", pnf.F32, 1, inter),
                    (p + "fc2", kind(mt, inter), H, inter), (p + "fc2_b", pnf.F32, 1, H)]
    entries += [("v.merge_ln", pnf.F32, 1, H), ("v.merge_ln_b", pnf.F32, 1, H),
                ("v.merge_fc1", kind(jt, m4), ph, m4), ("v.merge_fc1_b", pnf.F32, 1, ph),
                ("v.merge_fc2", kind(jt, ph), out, ph), ("v.merge_fc2_b", pnf.F32, 1, out)]
    for name, ty, rows, cols in entries:
        dims = (rows, cols) if rows > 1 else (cols,)
        b.tensor(name, ty, dims, producer(ty, rows, cols, lambda nm=name: W.get(nm)))
    log("  vision: SigLIP2 %d blocks, hidden %d, %d heads, MLP %d (%d in the file), "
        "projector %d -> %d -> %d; %s (patch %s, projector %s); %s resize; "
        "budget %d image tokens (crops of %d, up to %d tiles of %d px)"
        % (L, H, c["n_heads"], c["intermediate"], inter, m4, ph, out, pnf.TYPE_NAMES[mt],
           pnf.TYPE_NAMES[pt], pnf.TYPE_NAMES[jt], c["filter"], budget, c["thumb_tokens"],
           c["max_tiles"], c["tile"]))
    return True


# The image-token budget an LFM3-VL file carries (v.max_tokens). The
# checkpoint's own processor never tiles and resizes a picture down only past
# 16384 tokens, so a phone's photograph would be that; README, "LFM3-VL-2B,
# measured on what it is for", has the measurement that set this.
LFM3_VISION_TOKENS = 256


def add_lfm3_vision(b, path, opt, cfg, src):
    """LFM3-VL's tower and projector under v.*, and the image.* params of the
    text half: the pad and the run's two ends. Nothing when --vision-type is
    none. The tensors come from ref_lfm3_vision.HfVision, which holds the one
    transform (the conv kernel written tap-major), so the reference and the
    file cannot disagree. The patch kernel keeps both temporal slices,
    [hidden][3 * 2 * 16 * 16] as the checkpoint has it: a still is the same
    frame in both (v.frames), which is the processor's own layout and the
    one a video's two frames would take."""
    if opt.vision is None:
        return False
    from . import ref_lfm3_vision as V
    budget = opt.vision_tokens or LFM3_VISION_TOKENS
    W = V.HfVision(path, budget)
    c = W.cfg
    H, L, P, F, K = c["hidden"], c["n_layers"], c["patch"], c["frames"], c["conv_kernel"]
    nh, nkv, I = c["n_heads"], c["n_kv_heads"], c["intermediate"]
    hd = H // nh
    for key, name in (("pad", "image_token_id"), ("start", "vision_start_token_id"),
                      ("end", "vision_end_token_id")):
        if c[key] != cfg.get(name, c[key]):
            raise SystemExit("lfm3_vl: %s is %d in the tokenizer, %d in config.json"
                             % (name, c[key], cfg[name]))
    b.u32("image.pad", c["pad"])
    b.u32("image.start", c["start"])
    b.u32("image.end", c["end"])
    params = [("v.tower", "u32", V.TOWER), ("v.n_layers", "u32", L), ("v.hidden", "u32", H),
              ("v.n_heads", "u32", nh), ("v.n_kv_heads", "u32", nkv),
              ("v.intermediate", "u32", I), ("v.act", "u32", 2), ("v.eps", "f32", c["eps"]),
              ("v.merge_eps", "f32", c["merge_eps"]), ("v.max_tokens", "u32", budget),
              ("v.min_tokens", "u32", c["min_tokens"]), ("v.patch", "u32", P),
              ("v.merge", "u32", c["merge"]), ("v.frames", "u32", F),
              ("v.rope_theta", "f32", c["rope_theta"]), ("v.conv_kernel", "u32", K),
              ("v.out_hidden", "u32", c["out_hidden"])]
    params += [("v.mean%d" % i, "f32", float(c["mean"][i])) for i in range(3)]
    params += [("v.std%d" % i, "f32", float(c["std"][i])) for i in range(3)]
    params += [("v.l%d.kind" % l, "u32", k) for l, k in enumerate(c["kinds"])]
    for k, kind, val in params:
        (b.u32 if kind == "u32" else b.f32)(k, val)

    def kind(ty, cols):
        # a K-quant row is whole 256-weight super-blocks, as Options.pick says
        if ty in (pnf.Q4_K, pnf.Q6_K) and cols % pnf.QK_K:
            return pnf.Q4_1 if ty == pnf.Q4_K else pnf.Q8_0
        return ty

    def producer(ty, rows, cols, get):
        def produce():
            a = np.ascontiguousarray(get().reshape(rows, cols), np.float32)
            return _chunked(rows, cols, ty, lambda r0, r1: kquant.quantize_rows(a[r0:r1], ty))
        return produce

    mt, pt = opt.vision, opt.vision_patch or opt.vision
    jt = opt.vision_merger or opt.vision
    patch_cols, m4, ph, out = 3 * F * P * P, H * c["merge"] ** 2, c["proj_hidden"], c["out_hidden"]
    entries = [("v.patch", kind(pt, patch_cols), H, patch_cols),
               ("v.embed_norm", pnf.F32, 1, H)]
    for l, k in enumerate(c["kinds"]):
        p = "v.l%d." % l
        entries.append((p + "op_norm", pnf.F32, 1, H))
        if k == V.KIND_ATTN:
            entries += [(p + "q", kind(mt, H), nh * hd, H), (p + "k", kind(mt, H), nkv * hd, H),
                        (p + "v", kind(mt, H), nkv * hd, H), (p + "o", kind(mt, nh * hd), H, nh * hd),
                        (p + "q_norm", pnf.F32, 1, hd), (p + "k_norm", pnf.F32, 1, hd)]
        else:
            entries += [(p + "conv_in", kind(mt, H), 3 * H, H), (p + "conv_w", pnf.F32, K * K, H),
                        (p + "conv_out", kind(mt, H), H, H)]
        entries += [(p + "ffn_norm", pnf.F32, 1, H),
                    (p + "w_gate", kind(mt, H), I, H), (p + "w_up", kind(mt, H), I, H),
                    (p + "w_down", kind(mt, I), H, I)]
    entries += [("v.merge_ln", pnf.F32, 1, H), ("v.merge_ln_b", pnf.F32, 1, H),
                ("v.merge_fc1", kind(jt, m4), ph, m4), ("v.merge_fc1_b", pnf.F32, 1, ph),
                ("v.merge_fc2", kind(jt, ph), out, ph), ("v.merge_fc2_b", pnf.F32, 1, out)]
    for name, ty, rows, cols in entries:
        dims = (rows, cols) if rows > 1 else (cols,)
        b.tensor(name, ty, dims, producer(ty, rows, cols, lambda nm=name: W.get(nm)))
    n_conv = sum(1 for k in c["kinds"] if k == V.KIND_CONV)
    log("  vision: LFM3-VL %d blocks (%d conv + %d attention), hidden %d, %d heads over %d, "
        "MLP %d (SwiGLU), %d x %d conv, projector %d -> %d -> %d; %s (patch %s, projector %s); "
        "budget %d image tokens"
        % (L, n_conv, L - n_conv, H, nh, nkv, I, K, K, m4, ph, out, pnf.TYPE_NAMES[mt],
           pnf.TYPE_NAMES[pt], pnf.TYPE_NAMES[jt], budget))
    return True


# ------------------------------------------------------ safetensors: lfm2 --

# ------------------------------------------------------------------ lfm2 --
# The architecture itself — names, shapes, params, which layer is a conv — is
# described in arch_lfm2.py. Everything below is the same machinery the other
# architectures use, driven by that description.

def _lfm2_types(role, opt):
    if role == arch_lfm2.F32:
        return pnf.F32
    if role == arch_lfm2.MATRIX:
        return opt.wtype
    # the embedding is the tied lm_head: its error lands straight on the logits
    if opt.embed is not None:
        return opt.embed
    if opt.lmhead is not None:
        return opt.lmhead
    return opt.head_default()


def _emit_params(b, params):
    for k, v in params.items():
        b.f32(k, v) if isinstance(v, float) else b.u32(k, v)


def _lfm2_census(plan):
    """"13 conv + 6 attention + 5 sliding", for the log"""
    n = [sum(1 for l in range(plan.n_layers) if plan.params["l%d.kind" % l] == k)
         for k in (arch_lfm2.KIND_CONV, arch_lfm2.KIND_ATTN, arch_lfm2.KIND_SLIDING)]
    return "%d conv + %d attention" % (n[0], n[1]) + (" + %d sliding" % n[2] if n[2] else "")


def _stack_producer(src, segs, rows, cols, ty, qw=None):
    """A stacked tensor (arch_lfm2's Entry.segs): every source matrix's rows in
    order. `qw` is one importance vector [cols] for all of them, or one per
    expert [n_experts][cols], each expert `len(segs) / n_experts` sources in
    a row, because an expert's inputs are only the tokens routed to it."""
    shapes = [src.shape(s) for s in segs]
    if any(len(sh) != 2 or sh[1] != cols for sh in shapes) or sum(sh[0] for sh in shapes) != rows:
        raise SystemExit("%s...: %d sources of %s, expected %dx%d in all"
                         % (segs[0], len(segs), sorted(set(map(tuple, shapes))), rows, cols))
    qw = None if qw is None else np.asarray(qw)
    per = len(segs) // qw.shape[0] if qw is not None and qw.ndim == 2 else 0
    if per and per * qw.shape[0] != len(segs):
        raise SystemExit("%s...: an importance row per expert, %d of them for %d sources"
                         % (segs[0], qw.shape[0], len(segs)))

    def produce():
        out = []
        for i, (s, sh) in enumerate(zip(segs, shapes)):
            w = qw[i // per] if per else qw
            out.append(kquant.quantize_rows(src.rows(s, 0, sh[0]), ty, w).tobytes())
        return b"".join(out)
    return produce


def _lanes_producer(values, index):
    """A vector's lanes in a moved order (arch_lfm2's Entry.index), at f32;
    `values` gives the source's float vector."""
    return lambda: np.ascontiguousarray(
        np.asarray(values(), np.float32).reshape(-1)[np.asarray(index)]).tobytes()


def _log_lfm3_rope(plan):
    if plan.lfm3:
        p = plan.params
        log("  full rope: %d of %d lanes after the lane move, theta %.6g; sliding: theta "
            "%.6g, window %d" % (p["rope_dim"], p["head_dim"], p["rope_theta"],
                                 p.get("rope_theta_sliding", 0.0), p.get("sliding_window", 0)))


# Liquid AI's d1 is an LFM2-VL checkpoint post-trained to answer typed
# questions in one forward pass (core/decide.c). Nothing in its config says
# so but the class its remote code loads, and nothing in the weights says how
# it was prompted: that is the prompt.py beside them, which core/decide.c
# carries as recipe 1. The converter writes decide.recipe, which makes the
# file a decision model (pn_model_kind) that chat and run refuse, and no
# sampling defaults, since nothing is sampled. A prompt.py other than the one
# recipe 1 was checked against (tests/decideprompt.py, at d1-3B 051bcc46) is
# refused: the file would answer from a prompt its model was not tuned on.
D1_AUTO_MODEL = "modeling_d1.D1Model"
D1_PROMPT_SHA256 = {"a20b5f52e41a6d29e694bb8c861a5a4803ce3eb69364edad79511ccf8edb5c31": 1}
# The image budget a d1 file is written with: one crop that never tiles.
# Against Liquid's fp32 at its own tiling on 54 pictures that tile (277
# decisions), the q8_0 file at 256 keeps 271 top picks (KL 7.9e-3), every
# one it changes a call the reference made at 0.70 or less; at the native
# 2816 it keeps 276 (KL 1.6e-4) for 5.7x the time on a Pi 5, 65.0 s a
# picture and five questions against 11.5 (README, "d1-3B, the product").
# --image-tokens 2816 is the reference's own.
D1_VISION_TOKENS = 256


def decide_recipe(path, cfg):
    """The recipe a d1 checkpoint was trained on, or None for any other."""
    if (cfg.get("auto_map") or {}).get("AutoModel") != D1_AUTO_MODEL:
        return None
    fn = os.path.join(path, "prompt.py")
    if not os.path.exists(fn):
        raise SystemExit("%s: a d1 checkpoint with no prompt.py, so no way to know its prompt" % path)
    digest = hashlib.sha256(open(fn, "rb").read()).hexdigest()
    if digest not in D1_PROMPT_SHA256:
        raise SystemExit("%s: prompt.py is %s, which no recipe in core/decide.c was checked "
                         "against; run tests/decideprompt.py on it first" % (path, digest[:16]))
    return D1_PROMPT_SHA256[digest], digest


# Liquid AI's d1-2B is LFM3-VL-2B post-trained the same way, with a set of
# questions read after one state in one forward pass, typed answers read at
# named slots, and calibration.json (core/decide_set.c, recipe 3). The code
# recipe 3 was checked against, file by file, is pinned here
# (tests/decideprompt.py --recipe 3 and --readouts, d1-2B cfe5760f), and any
# other is refused. Its config records how the checkpoint reads
# (runner.py's _serve): set attention, the option codes past 26, grids read
# as the tokenizer's own numbers, the set size, the picture cap, box edges at
# their medians, prompt 1. Recipe 3 is that reading alone, so a config that
# records another is refused too. The file gets the set size, codes and cap
# as decide.* params, calibration.json as the decide.calibration metadata
# (core/model.c says why), the pinned files' digests, and no sampling
# defaults.
D1_SET_AUTO_MODEL = "modeling_d1_lfm3_vl.D1Model"
D1_SET_CODE_SHA256 = {
    "prompt.py": "e5344f65481374da6b30e5ceda2a5ee398100b13ee69ed2ce52ac42713a7a048",
    "attention.py": "2608cc3f48bc3f906b64244322df81de5a18cd1faa8243680713289d5540fd2c",
    "runner.py": "ac195b19f60f985a6081ccecc1a5c9f7c9fbe6711e8916c0e9835aaaac0bc2a2",
    "slots.py": "67adea5fb377a79832827c43054b4ce94de0fa48f5ba0a39e6f2867b7e59f373",
    "box.py": "1a123160ce3c94c25074132407c41d553601a6d8cb7056c814397ad0718dd16f",
    "grid.py": "a5626b67094eda0a4a22d50e73346f3bc2f1b4b6eb6d95ba64333c6f71592eff",
    "calibration.py": "04243c3a2c1c727440184901dd60a4b4b04f72204dc577bd9f30b0ea3373d114",
    "api.py": "d57845b414b6766cd0410f0437080244320adebd4f9f031a03777acbec243d2a",
    "media.py": "1b2c76ba9fa13e75bf8b66caa9294682e76fbf463fe56c13b4e1f47c96e81e8e",
    "lfm3.py": "7e90cdc38526be73d435a120ef1722099538255622186be6caa9c84afa2bc180",
}
D1_SET_SIZE = 4                 # attention.py SET_SIZE: for a config that records no d1_set_size
D1_SET_MAX_PIXELS = 1024 * 1024  # runner.py VISION_MAX_PIXELS: for one with no d1_vision_max_pixels
# The image budget a recipe-3 file is written with. Against Liquid's fp32 at
# its own size (media.py's 1638400-pixel cap, up to 1681 tokens) on 158
# requests with a picture (518 picks), the q8_0 file's picks level off at
# 768: from 256 it gains 17 and loses 3 (exact p 0.0026), from 576 it gains
# 16 and loses 3 (p 0.0044), and the own size gains 3 and loses 2 on it (p 1).
# On a Pi 5 a 2048 x 1536 photograph and five questions take 17.3 s at 768,
# 6.4 s at 256 and 45.5 s at the own size (README, "d1-2B, typed questions in
# sets"). --image-tokens 1650 is the reference's own size; 256 is faster and
# coarser.
D1_SET_VISION_TOKENS = 768
# calibration.py's tables, as core/decide.h's PN_CAL_* names them, and the
# most knots core/decide_set.c reads of one (PN_CAL_KNOTS)
D1_CAL_TABLES = ("found:text", "found:number", "found:date", "found:box", "box", "found:boxes", "boxes",
                 "multiple", "estimate")
D1_CAL_KNOTS = 64


def decide_set(path, cfg):
    """A d1-2B checkpoint's recipe-3 settings, or None for any other."""
    if (cfg.get("auto_map") or {}).get("AutoModel") != D1_SET_AUTO_MODEL:
        return None
    shas = {}
    for fn, want in D1_SET_CODE_SHA256.items():
        p = os.path.join(path, fn)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else "missing"
        if got != want:
            raise SystemExit("%s: %s is %s, which recipe 3 in core/decide_set.c was not checked against; "
                             "run tests/decideprompt.py --recipe 3 and --readouts on it first"
                             % (path, fn, got[:16]))
        shas["decide.%s_sha256" % fn[:-3]] = got

    def whole(v):
        return isinstance(v, int) and not isinstance(v, bool)

    def refuse(what):
        raise SystemExit("%s: config.json records %s; recipe 3 reads set attention, codes 1 or 2, "
                         "numbers, a set size of 2 to 128, a picture cap, median box edges and prompt 1"
                         % (path, what))
    if cfg.get("d1_attention") != "set":
        refuse("d1_attention %r" % cfg.get("d1_attention"))
    codes = cfg.get("d1_codes", 1)
    if not whole(codes) or codes not in (1, 2):
        refuse("d1_codes %r" % codes)
    if cfg.get("d1_numbers") is not True:
        refuse("d1_numbers %r" % cfg.get("d1_numbers"))
    size = cfg.get("d1_set_size", D1_SET_SIZE)
    if not whole(size) or not 2 <= size <= 128:
        refuse("d1_set_size %r" % size)
    pixels = cfg.get("d1_vision_max_pixels") or D1_SET_MAX_PIXELS
    if not whole(pixels) or not 1 <= pixels < 2**32:
        refuse("d1_vision_max_pixels %r" % pixels)
    if (cfg.get("d1_box_edges") or "median") != "median":
        refuse("d1_box_edges %r" % cfg.get("d1_box_edges"))
    if (cfg.get("d1_prompt") or 1) != 1:
        refuse("d1_prompt %r" % cfg.get("d1_prompt"))

    # calibration.py's Calibration.load: the temperature (1.0 without one),
    # and a table per typed answer; with no file, neither
    cal = {"default": 1.0, "temperatures": {}, "tables": {}}
    fn = os.path.join(path, "calibration.json")
    if os.path.exists(fn):
        d = json.load(open(fn, encoding="utf-8"))
        if d.get("temperatures"):
            raise SystemExit("%s: per-bucket temperatures, and core/decide_set.c reads the one default" % fn)
        cal = {"default": float(d.get("default", 1.0)), "temperatures": {}, "tables": d.get("tables", {})}
    if not cal["default"] > 0:
        raise SystemExit("%s: temperature %r" % (fn, cal["default"]))
    for name, knots in cal["tables"].items():
        ok = name in D1_CAL_TABLES and isinstance(knots, list) and 1 <= len(knots) <= D1_CAL_KNOTS
        ok = ok and all(isinstance(k, list) and len(k) == 2 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 1 for x in k) for k in knots)
        ok = ok and all(a[0] < b[0] and a[1] <= b[1] for a, b in zip(knots, knots[1:]))
        if not ok:
            raise SystemExit("%s: table %r is not 1 to %d increasing [raw, calibrated] knots in [0, 1]"
                             % (fn, name, D1_CAL_KNOTS))
    return {"codes": codes, "set_size": size, "max_pixels": pixels, "shas": shas,
            "calibration": json.dumps(cal, separators=(",", ":"))}


# IFM's K2-Type is a K2-Horizon-0.9B fine-tuned to answer typed questions in
# one forward pass, and its config is the base model's exactly: what makes it
# a decision model is the decision_config.json, the pointer_head.safetensors
# and the jev/ code beside the weights. core/decide.c carries that code's
# prompt and readout as recipe 2: marks inserted by id, the hidden state at
# each option's end scored against the question's by the pointer head. The
# file gets the head (f32, 3.1 MB, as the reference runs it), the marks and
# limits as decide.* params, and no lm_head, which the model never runs: the
# base model's, left in the checkpoint so it loads as a causal LM, and 98.7M
# of its 1.08B weights. As with d1, code other than what recipe 2 was checked
# against (tests/decideprompt.py --recipe 2, K2-Type-0.9B 0648c43) is refused.
K2TYPE_CODE_SHA256 = {
    "jev/encode.py": "281a930993745f5bbcd1e9a62e5d24bd46c5fa041be8b00e536b5b9f93df35ed",
    "jev/model.py": "969d30b80527bd5b953cf311aa9cb3c63a6faf563423786b3f8fe6e81a47a72a",
    "jev/serve.py": "f67766de87bf28fcd04829f999676ee358b2921c493f582ac4d39ef1674543f2",
}
K2TYPE_OPT_TOKENS = 128     # encode.py: self.text(o)[:128]
K2TYPE_STATE_ROOM = 1024    # serve.py's build(): Encoder(tok, max_len, max_len - 1024)
K2TYPE_NORM_EPS = 1e-5      # model.py's nn.LayerNorm(hidden), torch's default eps
K2TYPE_HEAD = ("norm.weight", "norm.bias", "q.weight", "q.bias", "k.weight", "k.bias")
K2TYPE_NAMES = ("decide.norm", "decide.norm_b", "decide.q", "decide.q_b", "decide.k", "decide.k_b")
K2TYPE_MARKS = ("state", "q", "opt", "end_opt", "decide")


def decide_marked(path, id_str):
    """A K2-Type checkpoint's recipe-2 settings, or None for any other."""
    dc_path = os.path.join(path, "decision_config.json")
    if not os.path.exists(dc_path):
        return None
    for fn, want in K2TYPE_CODE_SHA256.items():
        p = os.path.join(path, fn)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else "missing"
        if got != want:
            raise SystemExit("%s: %s is %s, which recipe 2 in core/decide.c was not checked "
                             "against; run tests/decideprompt.py --recipe 2 on it first"
                             % (path, fn, got[:16]))
    dc = json.load(open(dc_path))
    ids = {}
    for k in K2TYPE_MARKS:
        name = dc["marker_tokens"][k]
        if id_str.count(name) != 1:
            raise SystemExit("%s: marker %s is %r, not one token of the vocabulary" % (dc_path, k, name))
        ids[k] = id_str.index(name)
    return {"name": dc["name"], "temperature": float(dc["temperature"]), "dim": int(dc["head_dim"]),
            "max_len": int(dc["max_len"]), "marks": ids}


def convert_lfm2_hf(path, out_path, opt, cfg, src):
    """An LFM2 / LFM2.5 / LFM3 checkpoint, or an LFM2.5-VL or LFM3-VL one:
    its text model is the same block under model.language_model.
    (text_config), and its vision tower and projector go in after it
    (add_lfm2_vision, add_lfm3_vision) unless --vision-type is none."""
    vl = cfg.get("model_type") in ("lfm2_vl", "lfm3_vl")
    tcfg = cfg["text_config"] if vl else cfg
    check_rope_type(tcfg, path)
    tj = json.load(open(os.path.join(path, "tokenizer.json")))
    vocab = arch_lfm2.real_vocab(tokenizer_json=tj)
    plan = arch_lfm2.plan_hf(tcfg, vocab, "model.language_model." if vl else "model.")
    if opt.max_seq:
        plan.params["max_seq_len"] = opt.max_seq
    name = opt.name or cfg.get("_name_or_path") or os.path.basename(os.path.abspath(path))
    log("%s: %d layers, hidden %d, %s, vocab %d"
        % (name, plan.n_layers, plan.params["hidden"], _lfm2_census(plan), vocab))
    _log_lfm3_rope(plan)

    tok_blob, id_str, pretok = tokenizer_from_json(
        os.path.join(path, "tokenizer.json"), vocab)
    chat = arch_lfm2.chat_id(hf_chat_template(path), plan.lfm3, arch_lfm2.is_moe(tcfg))
    decide = decide_recipe(path, cfg) if vl else None
    dset = decide_set(path, cfg) if vl else None
    b = Build("lfm2", name, opt.wtype, pnf.SRC_BF16, opt)
    _emit_params(b, plan.params)
    if decide:
        b.u32("decide.recipe", decide[0])
        b.derived_meta["decide.prompt_sha256"] = decide[1]
        log("  decision model: recipe %d (prompt.py %s), no sampling defaults"
            % (decide[0], decide[1][:16]))
        if not opt.vision_tokens:
            opt.vision_tokens = D1_VISION_TOKENS
    if dset:
        b.u32("decide.recipe", 3)
        b.u32("decide.set_size", dset["set_size"])
        b.u32("decide.codes", dset["codes"])
        b.u32("decide.max_pixels", dset["max_pixels"])
        b.derived_meta["decide.calibration"] = dset["calibration"]
        b.derived_meta.update(dset["shas"])
        log("  decision model: recipe 3 (prompt.py %s), %d questions a set, codes %d, pictures capped at "
            "%d pixels, calibration %d bytes, no sampling defaults"
            % (dset["shas"]["decide.prompt_sha256"][:16], dset["set_size"], dset["codes"], dset["max_pixels"],
               len(dset["calibration"])))
        decide = (3, dset["shas"]["decide.prompt_sha256"])
        if not opt.vision_tokens:
            opt.vision_tokens = D1_SET_VISION_TOKENS
    b.u32("tok.pretok", pretok)
    ignore_merges(b, os.path.join(path, "tokenizer.json"), pretok)
    b.u32("tok.chat", chat)
    bos = arch_lfm2.token_ids(id_str, [arch_lfm2.BOS_NAME])
    eos = arch_lfm2.token_ids(id_str, arch_lfm2.EOS_NAMES)
    stops = b.stop_tokens(bos[0] if bos else cfg.get("bos_token_id"),
                          eos + hf_stop_tokens(cfg, path, id_str))
    log("  stop tokens: %s" % ", ".join("%d %r" % (i, id_str[i]) for i in stops))

    for e in plan.entries:
        rows, cols = e.shape
        ty = opt.pick(e.name, _lfm2_types(e.role, opt), cols)
        dims = (rows, cols) if rows > 1 else (cols,)
        if e.segs is not None:
            b.tensor(e.name, ty, dims, _stack_producer(src, e.segs, rows, cols, ty,
                                                       opt.qw(e.name)))
            continue
        shape = src.shape(e.src)
        n = 1
        for x in shape:
            n *= x
        if n != rows * cols:
            raise SystemExit("%s: %d elements, expected %dx%d" % (e.src, n, rows, cols))
        if e.index is not None and rows > 1:
            prod = _rows_producer(src, e.src, e.index, cols, ty, qw=opt.qw(e.name))
        elif e.index is not None:
            if ty != pnf.F32:
                raise SystemExit("%s: a moved vector is written at f32, not %s"
                                 % (e.name, pnf.TYPE_NAMES[ty]))
            prod = _lanes_producer(lambda e=e, cols=cols: src.rows(e.src, 0, 1, cols=cols)[0],
                                   e.index)
        else:
            prod = st_producer(src, e.src, rows, cols, ty, flat=True, qw=opt.qw(e.name))
        b.tensor(e.name, ty, dims, prod)
    if vl:
        (add_lfm3_vision if cfg["model_type"] == "lfm3_vl" else add_lfm2_vision)(
            b, path, opt, cfg, src)
    if not decide:
        b.gen(gendefaults.resolve("lfm2", chat, name, path, shape=b.shape()))
    b.write(out_path, tok_blob)


def _gguf_floats(g, t):
    """A small tensor's values as f32, whatever it is stored as."""
    return quant.dequantize_ggml(g.rows(t), t.type, t.rows, t.cols).reshape(-1)


def convert_lfm2_gguf(g, path, out_path, opt):
    toks = g.kv.get("tokenizer.ggml.tokens")
    vocab = arch_lfm2.real_vocab(token_types=g.kv.get("tokenizer.ggml.token_type"))
    # LFM3's full layers say how much of the head they rotate here, and
    # nowhere else (arch_lfm2.gguf_rot_dim)
    rf = g.by_name.get("rope_freqs.weight")
    plan = arch_lfm2.plan_gguf(g, vocab, _gguf_floats(g, rf) if rf is not None else None)
    if opt.max_seq:
        plan.params["max_seq_len"] = opt.max_seq
    name = opt.name or gguf_name(path)
    log("%s: %d layers, hidden %d, %s, vocab %d of %d embedding rows"
        % (name, plan.n_layers, plan.params["hidden"], _lfm2_census(plan), vocab, len(toks)))
    _log_lfm3_rope(plan)

    tok_blob, id_str = tokenizer_from_gguf(g, vocab)
    chat = arch_lfm2.chat_id(g.str("tokenizer.chat_template", ""), plan.lfm3)
    b = Build("lfm2", name, opt.wtype, pnf.SRC_GGUF, opt)
    _emit_params(b, plan.params)
    pre = g.str("tokenizer.ggml.pre", "lfm2")
    b.u32("tok.pretok", GGUF_PRETOK.get(pre, arch_lfm2.PRETOK_LFM2))
    # A GGUF does not carry ignore_merges. LFM3's tokenizer.json sets it
    # (LiquidAI/LFM3-1.7B at 40ebe0aa); llama.cpp's own table sets it for
    # every "lfm2" pre-tokenizer, LFM2-350M's included, whose tokenizer.json
    # does not. So the pre name is no evidence, and the architecture decides.
    if plan.lfm3:
        b.u32("tok.ignore_merges", 1)
    b.u32("tok.chat", chat)
    bos = arch_lfm2.token_ids(id_str, [arch_lfm2.BOS_NAME])
    eos = arch_lfm2.token_ids(id_str, arch_lfm2.EOS_NAMES)
    stops = b.stop_tokens(bos[0] if bos else g.u64("tokenizer.ggml.bos_token_id"),
                          [g.u64("tokenizer.ggml.eos_token_id")] + eos)
    log("  stop tokens: %s" % ", ".join("%d %r" % (i, id_str[i]) for i in stops))

    census = {}
    for e in plan.entries:
        t = g.by_name.get(e.src)
        if t is None:
            raise SystemExit("%s: missing tensor %s" % (path, e.src))
        rows, cols = e.shape
        if (t.rows, t.cols) != (rows, cols):
            raise SystemExit("%s: shape [%d,%d] != expected [%d,%d]"
                             % (e.src, t.rows, t.cols, rows, cols))
        # f32 is type id 0, so these are `is not None` and not `or`.
        ty = gguf_pick(t.type, opt.wtype)
        if e.role == arch_lfm2.F32:
            ty = pnf.F32
        elif e.role == arch_lfm2.EMBED:
            for forced in (opt.embed, opt.lmhead):
                if forced is not None:
                    ty = forced
                    break
        dims = (rows, cols) if rows > 1 else (cols,)
        census[(t.type, ty)] = census.get((t.type, ty), 0) + 1
        if e.index is not None and rows == 1:
            # a moved vector (an LFM3 q/k norm), at f32 like every norm
            prod = _lanes_producer(lambda t=t: _gguf_floats(g, t), e.index)
        else:
            # a moved matrix's rows are whole blocks, so the move is a gather
            # and the source's integers go across unchanged
            prod = gguf_producer(g, t, rows, cols, ty, index=e.index)
        b.tensor(e.name, ty, dims, prod, values_preserved(t.type, ty))
    b.gen(gendefaults.resolve("lfm2", chat, name, shape=b.shape()))
    check_carries(opt.wtype, census, path)
    log("  %-5s -> %-5s  tensors" % ("ggml", "pnf"))
    for (src_t, dst), n in sorted(census.items()):
        log("  %-5s -> %-5s  %d" % (quant.GGML_NAMES.get(src_t, src_t),
                                    pnf.TYPE_NAMES[dst], n))
    b.write(out_path, tok_blob)


# ---------------------------------------------------------------- qwen35 --
# The architecture itself - names, shapes, params, which layer is which, and
# which source needs which transform - is described in arch_qwen35.py.

def _qwen35_type(role, opt, body_embed=False):
    if role == arch_qwen35.F32:
        return pnf.F32
    if role == arch_qwen35.MATRIX:
        return opt.wtype
    # the embedding is the tied lm_head, and at 248320 x 1024 it is a third of
    # the model: its error lands straight on the logits and it is re-read once
    # per decoded token
    if opt.embed is not None:
        return opt.embed
    # untied (the 9B and its MiMo distill), the embedding is read one row per
    # token and never as a matrix, so it takes the body's type as the llama
    # path gives it - 834 MB of q6_k that decode never touches was 470 MB
    # more file than a q4_k of the same rows
    if body_embed:
        return opt.wtype
    if opt.lmhead is not None:
        return opt.lmhead
    return opt.head_default()


def _deint_index(rows, head_dim, half):
    """Destination row -> source row for one half of the interleaved q_proj:
    head h's q lanes are source rows h*2*hd .. h*2*hd+hd-1 and its gate lanes
    the hd after them."""
    r = np.arange(rows, dtype=np.int64)
    return (r // head_dim) * (2 * head_dim) + r % head_dim + half * head_dim


def _qwen35_st_producer(src, e, dst_type, head_dim):
    rows, cols = e.shape
    if e.xform in (arch_qwen35.X_DEINT_Q, arch_qwen35.X_DEINT_G):
        half = 0 if e.xform == arch_qwen35.X_DEINT_Q else 1

        def fill(r0, r1):
            # whole heads, so the read stays one contiguous run
            h0, h1 = r0 // head_dim, -(-r1 // head_dim)
            a = src.rows(e.src, h0 * 2 * head_dim, h1 * 2 * head_dim)
            a = a.reshape(h1 - h0, 2, head_dim, cols)[:, half].reshape(-1, cols)
            return kquant.quantize_rows(a[r0 - h0 * head_dim:r1 - h0 * head_dim],
                                       dst_type)
    else:
        def fill(r0, r1):
            a = src.rows(e.src, r0, r1, cols=cols)
            if e.xform == arch_qwen35.X_PLUS1:
                a = a + 1.0
            elif e.xform == arch_qwen35.X_NEGEXP:
                a = -np.exp(a)
            return kquant.quantize_rows(a, dst_type)
    return lambda: _chunked(rows, cols, dst_type, fill)


def _vision_type(role, opt):
    if role == arch_qwen35.F32:
        return pnf.F32
    if role == arch_qwen35.V_PATCH and opt.vision_patch is not None:
        return opt.vision_patch
    if role == arch_qwen35.V_MERGER and opt.vision_merger is not None:
        return opt.vision_merger
    return opt.vision


def _vision_array(src, e):
    """The whole of one tower entry as float32 [rows][cols], transformed. The
    tower's largest matrix is the merger's 3072 x 3072 on the 0.8B (37 MB in
    float32), so nothing here needs reading in row chunks."""
    shape = src.shape(e.src)
    a = src.rows(e.src, 0, 1, cols=int(np.prod(shape))).reshape(shape)
    rows, cols = e.shape
    if e.xform == arch_qwen35.X_FOLD:
        a = a.sum(axis=2)                      # [h][3][T][p][p] -> [h][3][p][p]
    elif e.xform in arch_qwen35.X_QKV:
        i, n = arch_qwen35.X_QKV.index(e.xform), shape[0] // 3
        a = a[i * n:(i + 1) * n]
    a = a.reshape(a.shape[0] if rows > 1 else 1, -1)    # a vector is one row
    if e.xform == arch_qwen35.X_PAD:
        out = np.zeros((rows, cols), np.float32)
        out[:a.shape[0], :a.shape[1]] = a
        a = out
    if a.shape != (rows, cols):
        raise SystemExit("%s: shape %s, expected %s" % (e.src, a.shape, (rows, cols)))
    return np.ascontiguousarray(a, np.float32)


def _vision_producer(src, e, ty):
    def produce():
        a = _vision_array(src, e)
        return _chunked(a.shape[0], a.shape[1], ty,
                        lambda r0, r1: kquant.quantize_rows(a[r0:r1], ty))
    return produce


def image_processor_config(path):
    """A checkpoint's image-processor settings. transformers saves them as
    preprocessor_config.json; a checkpoint saved by a newer one may carry only
    processor_config.json, with the same keys under `image_processor`
    (Xiaomi-OCR-0's has size, patch, merge, mean and std there and nowhere
    else)."""
    pre = os.path.join(path, "preprocessor_config.json")
    if os.path.exists(pre):
        return json.load(open(pre))
    proc = os.path.join(path, "processor_config.json")
    pp = json.load(open(proc)).get("image_processor") if os.path.exists(proc) else None
    if not isinstance(pp, dict):
        raise SystemExit("%s: no preprocessor_config.json, and no image_processor "
                         "in a processor_config.json" % path)
    return pp


def add_qwen35_vision(b, path, opt, cfg, src):
    """The tower's params and tensors, after the text model's. Nothing at all
    when the checkpoint has no tower or --vision-type is none, so such a file
    is the text-only file this converter has always written."""
    if opt.vision is None or not arch_qwen35.has_vision(src.index):
        return
    preproc = image_processor_config(path)
    budget = opt.vision_tokens or VISION_TOKENS
    params, entries = arch_qwen35.plan_vision(cfg, preproc, budget)
    types = {}
    for e in entries:
        ty = _vision_type(e.role, opt)
        # a K-quant row is whole 256-weight super-blocks; a width that is not
        # takes the 32-block type of the same rung, as Options.pick does
        if ty in (pnf.Q4_K, pnf.Q6_K) and e.shape[1] % pnf.QK_K:
            ty = pnf.Q4_1 if ty == pnf.Q4_K else pnf.Q8_0
        types[e.name] = ty
    _emit_params(b, params)
    for e in entries:
        rows, cols = e.shape
        ty = types[e.name]
        dims = (rows, cols) if rows > 1 else (cols,)
        b.tensor(e.name, ty, dims, _vision_producer(src, e, ty))
    g = arch_qwen35.vision_geometry(cfg)
    log("  vision: %d blocks, hidden %d, %d heads, MLP %d -> %d, merger -> %d%s; "
        "%s (patch %s, mergers %s); budget %d image tokens"
        % (g["n_layers"], g["hidden"], g["n_heads"], g["intermediate"],
           params["v.intermediate"], g["out_hidden"],
           ", DeepStack after blocks %s" % g["deep"] if g["deep"] else "",
           pnf.TYPE_NAMES[opt.vision],
           pnf.TYPE_NAMES[_vision_type(arch_qwen35.V_PATCH, opt)],
           pnf.TYPE_NAMES[_vision_type(arch_qwen35.V_MERGER, opt)], budget))


def convert_qwen35_hf(path, out_path, opt, cfg, src):
    """Qwen3.5 from the bf16 checkpoint.

    Two tensor groups in the file are not loaded and not mentioned again:
    `mtp.*` (a one-layer multi-token-prediction head for speculative decoding,
    20.5 M), and the embedding rows past the tokenizer's last token, which
    were never trained. `model.visual.*`, the vision tower (~100 M params on
    the 0.8B), goes in after the text model unless --vision-type is none."""
    tj = json.load(open(os.path.join(path, "tokenizer.json")))
    tc = arch_qwen35.text_config(cfg)
    check_rope_type(tc, path)
    if "vision_config" in cfg and arch_qwen35.vision_geometry(cfg)["deep"]:
        raise SystemExit("qwen35: a vision tower with DeepStack layers %s, whose rows "
                         "this text model has nowhere to add"
                         % arch_qwen35.vision_geometry(cfg)["deep"])
    vocab = arch_qwen35.real_vocab(tokenizer_json=tj)
    untied = arch_qwen35.HF_NAMES["lm_head"] in src.index
    plan = arch_qwen35.plan_hf(cfg, vocab, has_lm_head=untied)
    log("  lm_head: %s" % ("its own matrix" if untied else "the embedding, tied"))
    if opt.max_seq:
        plan.params["max_seq_len"] = opt.max_seq
    n_lin = sum(1 for l in range(plan.n_layers)
                if plan.params["l%d.kind" % l] == arch_qwen35.KIND_LINEAR)
    name = opt.name or cfg.get("_name_or_path") or os.path.basename(os.path.abspath(path))
    log("%s: %d layers, hidden %d, %d linear + %d attention, vocab %d of %d rows"
        % (name, plan.n_layers, plan.params["hidden"], n_lin,
           plan.n_layers - n_lin, vocab, tc["vocab_size"]))
    log("  head_dim %d, rope %d of %d lanes at theta %.0f, delta state %d x %d x %d"
        % (plan.params["head_dim"], plan.params["rope_dim"], plan.params["head_dim"],
           plan.params["rope_theta"], plan.params["lin_v_heads"],
           plan.params["lin_k_dim"], plan.params["lin_v_dim"]))
    keep_vision = opt.vision is not None
    dropped = sum(1 for n in src.index if n.startswith("mtp.")
                  or (n.startswith("model.visual.") and not keep_vision))
    log("  dropping %d %s tensors" % (dropped, "MTP" if keep_vision else "vision and MTP"))

    tok_blob, id_str, pretok = tokenizer_from_json(
        os.path.join(path, "tokenizer.json"), vocab)
    if (tj.get("normalizer") or {}).get("type") == "NFC":
        log("  note: tokenizer.json asks for an NFC normalizer (see core/tokenizer.c)")

    b = Build("qwen35", name, opt.wtype, pnf.SRC_BF16, opt)
    _emit_params(b, plan.params)
    b.u32("tok.pretok", pretok)
    ignore_merges(b, os.path.join(path, "tokenizer.json"), pretok)
    chat = arch_qwen35.chat_id(hf_chat_template(path), name)
    b.u32("tok.chat", chat)
    log("  chat template: %s" % tokblob.CHAT_NAMES[chat])
    # No bos: add_bos_token is false and the post-processor prepends nothing.
    # Two eos: text_config says <|endoftext|> and tokenizer_config says
    # <|im_end|>, and a turn can end with either.
    eos = arch_qwen35.token_ids(id_str, arch_qwen35.EOS_NAMES)
    stops = b.stop_tokens(None, eos + hf_stop_tokens(tc, path, id_str))
    log("  stop tokens: %s" % ", ".join("%d %r" % (i, id_str[i]) for i in stops))

    head_dim = plan.params["head_dim"]
    for e in plan.entries:
        rows, cols = e.shape
        shape = src.shape(e.src)
        n = 1
        for x in shape:
            n *= x
        want = rows * cols * (2 if e.xform in (arch_qwen35.X_DEINT_Q,
                                               arch_qwen35.X_DEINT_G) else 1)
        if n != want:
            raise SystemExit("%s: %d elements, expected %d" % (e.src, n, want))
        ty = opt.pick(e.name, _qwen35_type(e.role, opt,
                                           untied and e.name == "embedding"), cols)
        dims = (rows, cols) if rows > 1 else (cols,)
        b.tensor(e.name, ty, dims, _qwen35_st_producer(src, e, ty, head_dim))
    ocr = gendefaults.family("qwen35", chat, name, b.shape())
    if not opt.vision_tokens and ocr in OCR_VISION_TOKENS:
        opt.vision_tokens = OCR_VISION_TOKENS[ocr]
    add_qwen35_vision(b, path, opt, cfg, src)
    b.gen(gendefaults.resolve("qwen35", chat, name, path, shape=b.shape()))
    b.derived_meta.update(gendefaults.family_meta("qwen35", chat, name, b.shape()))
    b.write(out_path, tok_blob)


def convert_ling3_hf(path, out_path, opt, cfg, src):
    """Ling 3.0 (BailingMoeV3) from the bf16 checkpoint. arch_ling3.py has the
    recipes and their transforms; this writes them."""
    g = arch_ling3.geometry(cfg)
    tj = json.load(open(os.path.join(path, "tokenizer.json")))
    ids = list(tj["model"]["vocab"].values()) + [a["id"] for a in tj.get("added_tokens", [])]
    vocab = max(ids) + 1
    g["vocab"] = vocab
    name = opt.name or os.path.basename(os.path.abspath(path))
    n_kda = sum(1 for k in g["kinds"] if k == arch_ling3.KIND_KDA)
    log("%s: %d layers, hidden %d, %d KDA + %d MLA, %d experts (top %d) + 1 shared, "
        "vocab %d of %d rows" % (name, g["n_layers"], g["hidden"], n_kda, g["n_layers"] - n_kda,
                                  g["n_experts"], g["top_k"], vocab, cfg["vocab_size"]))
    tok_blob, id_str, pretok = tokenizer_from_json(os.path.join(path, "tokenizer.json"), vocab)

    b = Build("ling3", name, opt.wtype, pnf.SRC_BF16, opt)
    params = dict(n_layers=g["n_layers"], hidden=g["hidden"], vocab=vocab,
                  max_seq_len=opt.max_seq or int(cfg.get("max_position_embeddings", 131072)),
                  rms_eps=g["eps"], tie_embeddings=0, n_heads=g["n_heads"],
                  lin_k_dim=g["lin_dim"], conv_width=g["conv_width"], kda_lower=g["kda_lower"],
                  head_dim=g["qk_dim"], rope_dim=g["rope"], v_dim=g["v_dim"],
                  q_rank=g["q_rank"], kv_rank=g["kv_rank"], rope_theta=g["theta"],
                  intermediate=g["intermediate"], dense_layers=g["dense_layers"],
                  n_experts=g["n_experts"], top_k=g["top_k"], n_group=g["n_group"],
                  topk_group=g["topk_group"], expert_dim=g["expert_dim"],
                  routed_scale=g["routed_scale"])
    for k in ("rms_eps", "kda_lower", "rope_theta", "routed_scale"):
        params[k] = float(params[k])
    for l, kind in enumerate(g["kinds"]):
        params["l%d.kind" % l] = kind
    _emit_params(b, params)
    b.u32("tok.pretok", pretok)
    b.u32("tok.chat", arch_ling3.CHAT_LING3)
    eos = [id_str.index(n) for n in arch_ling3.EOS_NAMES if n in id_str]
    stops = b.stop_tokens(None, eos)
    log("  stop tokens: %s" % ", ".join("%d %r" % (i, id_str[i]) for i in stops))

    names = ["embedding"]
    for l in range(g["n_layers"]):
        names += ["l%d.%s" % (l, leaf) for leaf in arch_ling3.layer_leaves(g, l)]
    names += ["final_norm", "lm_head"]
    for nm in names:
        rc = arch_ling3.recipe(g, nm, src.shape)
        leaf = nm.rsplit(".", 1)[-1]
        if leaf in arch_ling3.F32_LEAVES:
            ty = pnf.F32
        elif nm == "embedding":
            ty = opt.embed if opt.embed is not None else opt.wtype
        elif nm == "lm_head":
            ty = opt.lmhead if opt.lmhead is not None else opt.head_default()
        else:
            ty = opt.pick(nm, opt.wtype, rc.cols)
        rows, cols = rc.rows, rc.cols
        if rc.flat and cols == 1:
            dims = (rows,)
        else:
            dims = (rows, cols)

        def producer(rc=rc, ty=ty, nm=nm):
            def fill(r0, r1):
                a = arch_ling3.read_rows(src, rc, r0, r1)
                return kquant.quantize_rows(a, ty, opt.qw(nm))
            return _chunked(rc.rows, rc.cols, ty, fill)
        b.tensor(nm, ty, dims, producer)
    b.gen(gendefaults.resolve("ling3", arch_ling3.CHAT_LING3, name, path))
    b.write(out_path, tok_blob)


def convert_qwen35_gguf(g, path, out_path, opt):
    """Qwen3.5 from a GGUF.

    ggml-org's converter has already applied the two transforms the checkpoint
    needs - the +1 on every zero-centred norm except ssm_norm, and the -exp on
    A_log - so `plan_gguf` asks for neither and applying them again would be
    silent nonsense. It has *not* permuted q or k (this arch descends from
    Qwen2Model, not LlamaModel), so the rows come across as they stand; the one
    thing still to do is split attn_q into its q half and its gate half."""
    toks = g.kv.get("tokenizer.ggml.tokens")
    vocab = arch_qwen35.real_vocab(token_types=g.kv.get("tokenizer.ggml.token_type"))
    plan = arch_qwen35.plan_gguf(g, vocab)
    if opt.max_seq:
        plan.params["max_seq_len"] = opt.max_seq
    name = opt.name or gguf_name(path)
    n_lin = sum(1 for l in range(plan.n_layers)
                if plan.params["l%d.kind" % l] == arch_qwen35.KIND_LINEAR)
    log("%s: %d layers, hidden %d, %d linear + %d attention, vocab %d of %d rows"
        % (name, plan.n_layers, plan.params["hidden"], n_lin,
           plan.n_layers - n_lin, vocab, len(toks)))

    tok_blob, id_str = tokenizer_from_gguf(g, vocab)
    b = Build("qwen35", name, opt.wtype, pnf.SRC_GGUF, opt)
    _emit_params(b, plan.params)
    pre = g.str("tokenizer.ggml.pre", "qwen35")
    if pre not in GGUF_PRETOK:
        raise SystemExit("tokenizer.ggml.pre = %r is not a hand-coded "
                         "pre-tokenizer (see core/tokdata.h)" % pre)
    b.u32("tok.pretok", GGUF_PRETOK[pre])
    chat = arch_qwen35.chat_id(None, name)
    b.u32("tok.chat", chat)
    eos = arch_qwen35.token_ids(id_str, arch_qwen35.EOS_NAMES)
    stops = b.stop_tokens(None, [g.u64("tokenizer.ggml.eos_token_id")] + eos)
    log("  stop tokens: %s" % ", ".join("%d %r" % (i, id_str[i]) for i in stops))

    head_dim = plan.params["head_dim"]
    census = {}
    for e in plan.entries:
        t = g.by_name.get(e.src)
        if t is None:
            raise SystemExit("%s: missing tensor %s" % (path, e.src))
        rows, cols = e.shape
        deint = e.xform in (arch_qwen35.X_DEINT_Q, arch_qwen35.X_DEINT_G)
        want = (rows * (2 if deint else 1), cols)
        if (t.rows, t.cols) != want:
            raise SystemExit("%s: shape [%d,%d] != expected [%d,%d]"
                             % (e.src, t.rows, t.cols, want[0], want[1]))
        ty = gguf_pick(t.type, opt.wtype)
        if e.role == arch_qwen35.F32:
            ty = pnf.F32
        elif e.role == arch_qwen35.EMBED:
            for forced in (opt.embed, opt.lmhead):
                if forced is not None:
                    ty = forced
                    break
        index = (_deint_index(rows, head_dim,
                              0 if e.xform == arch_qwen35.X_DEINT_Q else 1)
                 if deint else None)
        dims = (rows, cols) if rows > 1 else (cols,)
        census[(t.type, ty)] = census.get((t.type, ty), 0) + 1
        b.tensor(e.name, ty, dims, gguf_producer(g, t, rows, cols, ty, index),
                 values_preserved(t.type, ty) and not deint)
    b.gen(gendefaults.resolve("qwen35", chat, name, shape=b.shape()))
    check_carries(opt.wtype, census, path)
    log("  %-5s -> %-5s  tensors" % ("ggml", "pnf"))
    for (src_t, dst), n in sorted(census.items()):
        log("  %-5s -> %-5s  %d" % (quant.GGML_NAMES.get(src_t, src_t),
                                    pnf.TYPE_NAMES[dst], n))
    b.write(out_path, tok_blob)
    g.close()


# ------------------------------------------------------------- cohere ----

# The context the file allows: the card's "LM Backbone context window | 128K
# tokens". The config's max_position_embeddings says 500000, which nothing
# on the card claims; the card also says multimodal prompts were trained and
# validated to 8K only.
COHERE_MAX_SEQ = 131072


def convert_cohere_hf(path, out_path, opt, cfg, src):
    """North-Micro-Vision-Instruct: Cohere's Command A+ text model, which
    arch/cohere.c runs, under Qwen3.5's vision tower with Qwen3-VL's
    DeepStack mergers (add_qwen35_vision).

    Two things are done to the checkpoint on the way in:
      * logit_scale, 0.25, is folded into the final norm's weight: the norm
        has no bias, so scaling its weight scales the head's input, which is
        the logits scaled; a power of two, so the fold is exact in float32;
      * the embedding keeps the tokenizer's 255033 rows of its 262144. No
        token id reaches the other 7111, which sit near the mean of the rest
        (cosine 0.95); transformers fp32 gives them 1.0e-5 of the softmax on
        average over 16384 positions of WikiText (0.97% at the worst one),
        probability the head no longer hands out.

    The sliding layers' rotary is the plain band, with an image token's
    t, h and w positions dealt over it as Qwen3-VL deals them (the config's
    `mrope_interleaved: true`, sections [24, 20, 20]), which is Qwen3.5's
    layout (core/model.c, rope_mrope). That is transformers 5.16.0, the
    version the card pins. 5.17.0 ignores the flag and turns lane k at a
    reordered frequency ("we prerotate on the hw dim"), text included, and
    the checkpoint was not trained that way: in transformers fp32 the eight
    WikiText slices read 2.760 nats a token under 5.16.0 and 3.397 under
    5.17.0 (t -18.98 over the slices), the 419 questions 80.4% right against
    69.7%, and a request for a box gets four numbers under 5.16.0 and a
    number repeated to the token limit under 5.17.0 (README, North)."""
    tc = cfg["text_config"]
    where = os.path.join(path, "config.json")
    n_layers, hidden = int(tc["num_hidden_layers"]), int(tc["hidden_size"])
    n_heads, n_kv = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"])
    head_dim, inter = hidden // n_heads, int(tc["intermediate_size"])
    window, scale = int(tc["sliding_window"]), float(tc["logit_scale"])
    kinds = {"full_attention": 0, "sliding_attention": 1}
    layer_types = tc["layer_types"]
    rp = tc.get("rope_parameters") or {}
    slid = rp.get("sliding_attention") or {}
    sec = list(slid.get("mrope_section") or ())
    # Everything arch/cohere.c does not do is refused rather than dropped.
    bad = []
    if tc.get("head_dim", head_dim) != head_dim:
        bad.append("head_dim %s is not hidden / heads" % tc.get("head_dim"))
    if tc.get("hidden_act") != "silu":
        bad.append("hidden_act %r is not SwiGLU's silu" % tc.get("hidden_act"))
    if tc.get("attention_bias"):
        bad.append("attention_bias")
    if not tc.get("tie_word_embeddings", True) or src.has("lm_head.weight"):
        bad.append("an lm_head of its own")
    if len(layer_types) != n_layers or set(layer_types) - set(kinds):
        bad.append("layer_types %s" % sorted(set(layer_types)))
    if rp.get("full_attention") is not None:
        bad.append("a rope on the full-attention layers")
    if slid.get("rope_type", "default") != "default" or "rope_theta" not in slid:
        bad.append("a sliding rope of type %r" % slid.get("rope_type"))
    if len(sec) != 3 or sum(sec) * 2 != head_dim:
        bad.append("mrope_section %r over a %d-lane head" % (sec, head_dim))
    if not slid.get("mrope_interleaved"):
        bad.append("mrope_section %r in contiguous blocks, not interleaved" % (sec,))
    if tc.get("pooling") is not None:
        bad.append("pooling %r, a classifier's" % tc.get("pooling"))
    if bad:
        raise SystemExit("%s: cohere: %s" % (where, "; ".join(bad)))
    sec_t, sec_h, sec_w = sec

    tj = json.load(open(os.path.join(path, "tokenizer.json")))
    vocab = arch_qwen35.real_vocab(tokenizer_json=tj)
    name = opt.name or cfg.get("_name_or_path") or os.path.basename(os.path.abspath(path))
    keep_vision = opt.vision is not None and arch_qwen35.has_vision(src.index)
    log("%s: %d layers, hidden %d, %d/%d heads x %d, ffn %d, vocab %d of %d rows, "
        "window %d" % (name, n_layers, hidden, n_heads, n_kv, head_dim, inter, vocab,
                       int(tc["vocab_size"]), window))
    log("  %d sliding layers (rope theta %.0f, t/h/w %d/%d/%d interleaved), %d full "
        "(no rope); logit_scale %g into final_norm"
        % (layer_types.count("sliding_attention"), slid["rope_theta"], sec_t, sec_h, sec_w,
           layer_types.count("full_attention"), scale))
    tok_blob, id_str, pretok = tokenizer_from_json(os.path.join(path, "tokenizer.json"), vocab)

    b = Build("cohere", name, opt.wtype, pnf.SRC_BF16, opt)
    b.u32("n_layers", n_layers)
    b.u32("hidden", hidden)
    b.u32("vocab", vocab)
    b.u32("max_seq_len", opt.max_seq or COHERE_MAX_SEQ)
    b.f32("rms_eps", float(tc["layer_norm_eps"]))      # the LayerNorm's
    b.u32("tie_embeddings", 1)
    b.u32("tok.pretok", pretok)
    ignore_merges(b, os.path.join(path, "tokenizer.json"), pretok)
    chat = chat_id_for("cohere", "", name, ())
    b.u32("tok.chat", chat)
    log("  chat template: %s" % tokblob.CHAT_NAMES[chat])
    # The template writes <BOS_TOKEN> itself, and the tokenizer adds nothing
    # (add_bos_token false), so transformers feeds a raw prompt bare. The
    # file's tok.bos is what a raw prompt gets here (ppl, --raw,
    # /v1/completions), and it is the config's bos, as the other families'
    # is. In transformers fp32 it helps where a raw prompt mostly is: over
    # the first 128 tokens of 16 WikiText passages (the eight slices from
    # their start and from their middle) it is -0.212 nats a token (t -4.44).
    # Further in it costs a little: over the eight whole 2048-token slices it
    # is -0.176 before position 128, +0.027 to 512 and +0.054 after (t 4.96),
    # +0.034 in all (t 2.39) (README, North).
    bos = arch_qwen35.token_ids(id_str, ("<BOS_TOKEN>",))
    if bos != [tc.get("bos_token_id", 2)]:
        raise SystemExit("%s: <BOS_TOKEN> is %s, the config's bos %s"
                         % (where, bos, tc.get("bos_token_id")))
    stops = b.stop_tokens(bos[0], hf_stop_tokens(tc, path, id_str))
    log("  stop tokens: %s" % ", ".join("%d %r" % (i, id_str[i]) for i in stops))
    b.u32("n_heads", n_heads)
    b.u32("n_kv_heads", n_kv)
    b.u32("head_dim", head_dim)
    b.u32("intermediate", inter)
    b.u32("sliding_window", window)
    b.f32("rope_theta_sliding", float(slid["rope_theta"]))
    for l, t in enumerate(layer_types):
        b.u32("l%d.kind" % l, kinds[t])
    if keep_vision:
        b.u32("image.pad", cfg["image_token_id"])
        b.u32("image.start", cfg["vision_start_token_id"])
        b.u32("image.end", cfg["vision_end_token_id"])
        b.u32("image.deep", len(arch_qwen35.vision_geometry(cfg)["deep"]))
        b.u32("rope_mrope_t", sec_t)
        b.u32("rope_mrope_h", sec_h)
        b.u32("rope_mrope_w", sec_w)
        b.u32("rope_mrope_interleaved", 1)
    else:
        log("  dropping the vision tower")

    head = opt.embed if opt.embed is not None else \
        opt.lmhead if opt.lmhead is not None else opt.head_default()
    T = "model.language_model."

    def add(our, src_name, type_, rows, cols, scale=1.0):
        type_ = opt.pick(our, type_, cols)
        shape = src.shape(src_name)
        got = (shape[0], shape[1]) if len(shape) > 1 else (1, shape[0])
        if got != (rows, cols):
            raise SystemExit("%s: shape %s != expected [%d,%d]" % (src_name, got, rows, cols))
        dims = (rows, cols) if rows > 1 else (cols,)
        b.tensor(our, type_, dims, st_producer(src, src_name, rows, cols, type_,
                                               scale=scale, qw=opt.qw(our)))

    emb = T + "embed_tokens.weight"
    if src.shape(emb)[0] < vocab or src.shape(emb)[1] != hidden:
        raise SystemExit("%s: shape %s, expected at least [%d,%d]"
                         % (emb, src.shape(emb), vocab, hidden))
    head = opt.pick("embedding", head, hidden)
    b.tensor("embedding", head, (vocab, hidden),
             st_producer(src, emb, vocab, hidden, head, qw=opt.qw("embedding")))
    for l in range(n_layers):
        p, o = T + "layers.%d." % l, "l%d." % l
        add(o + "attn_norm", p + "input_layernorm.weight", pnf.F32, 1, hidden)
        add(o + "wq", p + "self_attn.q_proj.weight", opt.wtype, n_heads * head_dim, hidden)
        add(o + "wk", p + "self_attn.k_proj.weight", opt.wtype, n_kv * head_dim, hidden)
        add(o + "wv", p + "self_attn.v_proj.weight", opt.wtype, n_kv * head_dim, hidden)
        add(o + "wo", p + "self_attn.o_proj.weight", opt.wtype, hidden, n_heads * head_dim)
        add(o + "w_gate", p + "mlp.gate_proj.weight", opt.wtype, inter, hidden)
        add(o + "w_up", p + "mlp.up_proj.weight", opt.wtype, inter, hidden)
        add(o + "w_down", p + "mlp.down_proj.weight", opt.wtype, hidden, inter)
    add("final_norm", T + "norm.weight", pnf.F32, 1, hidden, scale=scale)
    if keep_vision:
        add_qwen35_vision(b, path, opt, cfg, src)
    b.gen(gendefaults.resolve("cohere", chat, name, path, shape=b.shape()))
    b.write(out_path, tok_blob)


# ------------------------------------------------------------------ entry --

class Options:
    def __init__(self, wtype=pnf.Q4_1, lmhead=None, embed=None, name=None, max_seq=0,
                 meta=None, source=None, promote=None, imatrix=None, ple=None,
                 vision=pnf.Q8_0, vision_patch=None, vision_merger=None,
                 vision_tokens=None, equalize=None, kv_f32=False):
        self.wtype, self.lmhead, self.embed = wtype, lmhead, embed
        # --vision-type: the tower's matrices, None for no tower in the file;
        # the patch embedding and the merger follow it unless given their own.
        # q8_0 on int8 inputs, from the ladder (README, "Qwen3.5's image
        # encoder"): +0.32% nll against the f32 tower (t 3.0) at 1.12 s an
        # image on pi5-8gb; the f32 tower, or q8_0 on fp32 inputs (+0.11%,
        # t 1.4), take 4.8-4.9 s; q6_k is +0.51% and no faster.
        self.vision, self.vision_patch, self.vision_merger = vision, vision_patch, vision_merger
        # --vision-tokens: the budget written into the file as v.max_tokens;
        # None for the family's own (VISION_TOKENS for Qwen3.5, the
        # checkpoint's for Gemma 4)
        self.vision_tokens = vision_tokens
        # --ple: Gemma 4's per-layer token table, which is looked up a row at
        # a time and stays on the card (arch/gemma4.c); --type when not given
        self.ple = ple
        # --imatrix: {tensor name: float32 [cols]} from `pinfer-tools imatrix`,
        # the mean squared input activation per column over a calibration
        # text. Only the K-quant encoders take it (kquant.py).
        self.imatrix = imatrix or {}
        # --equalize: ModernBERT's activation maxima {A, B, C, D: [layers][dim]}
        # from tests/mmbertcalib.py, folded into the weights (ModernbertFold)
        self.equalize = equalize
        # --kv-f32: ModernBERT's K and V in fp32, for the parity build only
        self.kv_f32 = kv_f32
        # --promote: tensor classes ("wv", "w_down", ...) that a q4_1 build
        # carries at q8_0. Measured 2026-09-16 on seven families: the cost of
        # q4_1 is not spread evenly over a layer, wv and w_down carry most of it
        # (on Granite 4.0-350m, each class alone at q4_1 with the rest q8_0:
        # wo -0.2%, w_gate +0.8%, wq +2.7%, w_up +3.2%, wk +3.4%, wv +8.4%,
        # w_down +11.2% of perplexity), and promoting those two costs 11-15% of
        # the bytes for Granite 4.0-1b +17.0% -> +4.5%, Llama-3.2-1B +10.6% ->
        # +3.8%, SmolLM2-360M +14.0% -> +5.0%. It is Q4_K_M's own allocation,
        # found again by splicing. Checkpoint sources only: a GGUF repack
        # carries the source's choices, which already made this call.
        # A K build promotes the same two classes by default - it is Q4_K_M's
        # own allocation, and the measurement that found it again is in the
        # README - and carries them at Q6_K rather than q8_0.
        if promote is None and wtype == pnf.Q4_K:
            promote = ("wv", "w_down")
        self.promote = frozenset(promote or ())
        self.name, self.max_seq = name, max_seq
        self.meta = dict(meta or {})     # str -> str, written verbatim after the tokenizer
        self.source = source             # --source: the org/name this came from
        # What the checkpoint or the GGUF said about itself, and what the file
        # on disk is, filled in by whichever entry point below opened it.
        self.card = {}
        self.src_info = {}

    def head_default(self):
        """The output projection when --lmhead is not given: q8_0 in a q4_1
        build, Q6_K in a Q4_K build (what Q4_K_M does), --type otherwise."""
        return {pnf.Q4_1: pnf.Q8_0, pnf.Q4_K: pnf.Q6_K}.get(self.wtype, self.wtype)

    def pick(self, name, ty, cols=None):
        """The type a matrix ends up as: `ty`, unless its class is promoted;
        and a K type falls back to the 32-block equivalent on a row that is
        not a multiple of 256, which the K formats cannot hold."""
        if self.promote and ty == self.wtype and name.rsplit(".", 1)[-1] in self.promote:
            ty = {pnf.Q4_1: pnf.Q8_0, pnf.Q4_K: pnf.Q6_K}.get(self.wtype, ty)
        if cols is not None and cols % pnf.QK_K and ty in (pnf.Q4_K, pnf.Q6_K):
            ty = pnf.Q4_1 if ty == pnf.Q4_K else pnf.Q8_0
        return ty

    def qw(self, name):
        """The importance vector for `name`, or None."""
        return self.imatrix.get(name)

    def metadata(self, b):
        """The metadata table: what the source said about itself, what this
        conversion made of it, this converter's stamp, and --meta on top."""
        auto = dict(self.card)
        auto.update(self.src_info)
        fam = cardmeta.family_name(b.arch, b.chat_id(), b.name, b.shape())
        if fam:
            auto["family"] = fam
        descs = b.descs()
        auto["params"] = cardmeta.human_params(cardmeta.param_count(descs))
        auto["recipe"] = cardmeta.recipe(b.weight_type, b.quant_source,
                                         {d.name: d.type for d in descs},
                                         encoder=any(p.key == "bidirectional" and p.value
                                                     for p in b.params),
                                         headless=any(p.key == "decide.recipe" and p.value == 2
                                                      for p in b.params))
        return cardmeta.merge(auto, self.meta, self.source)


def detect_arch(cfg):
    """From config.json. model_type first, then the architectures list."""
    mt = (cfg.get("model_type") or "").lower()
    archs = " ".join(cfg.get("architectures") or []).lower()
    if mt == "embedding_gemma2":
        return "gemma4"
    if mt == "gemma4":
        return "gemma4-chat"
    if "spark" in mt or "spark" in archs:
        return "spark"
    if "lfm2" in mt or "lfm2" in archs or "lfm3" in mt or "lfm3" in archs:
        # LFM3 is LFM2's block with three switches on (arch_lfm2.py)
        return "lfm2"
    if "qwen3_5" in mt or "qwen3_5" in archs:
        return "qwen35"
    if mt == "modernbert":
        return "modernbert"
    if mt == "bailing_hybrid" or "bailingmoev3" in archs:
        return "ling3"
    if mt == "cohere_compass":
        # North-Micro-Vision; the older Command R families (cohere, cohere2)
        # are other blocks and are not read as this one
        return "cohere"
    if granite.is_granite(cfg):
        # Granite 4 dense is the llama block with four scalars the converter
        # folds into the weights; granite.py has the algebra.
        return "llama"
    if "granite" in mt or "granite" in archs:
        granite.check(cfg)      # says which Granite this is and why it is not llama
    if "k2_horizon" in mt or "k2horizon" in archs:
        # K2-Horizon-3.7B and 7B: the llama block, a grouped hidden-width RMSNorm,
        # and - only because every layer is in mlp_only_layers and both
        # expert counts are 0 - plain GQA. k2_check refuses the rest.
        return "llama"
    if "smollm3" in mt or "smollm3" in archs:
        # the llama block with NoPE on every nth layer, which is a param
        return "llama"
    if mt == "aion_instruct":
        # Qwen3's block under Qwen3's tensor names, with a sliding window on
        # 21 of its 28 layers and yarn on the other 7 (llama_layer_kinds)
        return "llama"
    if "llama" in mt or "llama" in archs or "minicpm" in mt or "minicpm" in archs:
        return "llama"
    if "qwen3" in mt or "qwen2" in mt:
        return "llama"          # llama plus q/k norm, which is a param
    raise SystemExit("cannot tell the architecture from model_type=%r architectures=%r"
                     % (cfg.get("model_type"), cfg.get("architectures")))


def convert(src_path, out_path, opt):
    # q4_0 is a passthrough and only that: it exists so a Q4_0 GGUF keeps the
    # 18 bytes a block its publisher wrote instead of the 20 a q4_1 repack
    # spends, and a bf16 -> 4-bit encoder with a scale search is --type q4_k.
    if pnf.Q4_0 in (opt.wtype, opt.lmhead, opt.embed) and not os.path.isfile(src_path):
        raise SystemExit(
            "q4_0 takes a GGUF that already carries Q4_0 tensors and copies "
            "their integers across; there is no bf16 -> Q4_0 quantiser here. "
            "Convert the published Q4_0 GGUF, or use --type q4_1 or q4_k for "
            "this checkpoint.")
    # q4_k and q6_k are passthrough types, not quantizers. The quality lives
    # in llama.cpp's iterative per-sub-block scale search, which this tree
    # does not have and is not going to guess at; so a q4_k build carries
    # somebody else's Q4_K tensors across and there is no bf16 -> Q4_K path.
    # A K build from a checkpoint goes through kquant.py (llama.cpp's scale
    # search, --imatrix for the importance weights); from a GGUF the K-quant
    # tensors are still copied whole.
    if os.path.isfile(src_path):
        with open(src_path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise SystemExit("%s is a file but not a GGUF" % src_path)
        return convert_gguf(src_path, out_path, opt)
    if not os.path.isdir(src_path):
        raise SystemExit("%s is neither a directory nor a .gguf file" % src_path)
    cfg = json.load(open(os.path.join(src_path, "config.json")))
    arch = detect_arch(cfg)
    opt.card = cardmeta.from_checkpoint(src_path, cfg)
    src = Safetensors(src_path)
    # a decision head that ships beside the shards (K2-Type, decide_marked)
    # is part of the input, and of its digest
    head = os.path.join(src_path, "pointer_head.safetensors")
    if os.path.exists(head) and os.path.exists(os.path.join(src_path, "decision_config.json")):
        src.add_file(head, "pointer_head.")
    opt.src_info = cardmeta.from_input(src_path, src.files, log)
    return {"llama": convert_llama_hf, "spark": convert_spark_hf,
            "lfm2": convert_lfm2_hf,
            "qwen35": convert_qwen35_hf,
            "ling3": convert_ling3_hf,
            "cohere": convert_cohere_hf,
            "gemma4": convert_gemma4_hf,
            "modernbert": convert_modernbert_hf,
            "gemma4-chat": convert_gemma4_chat_hf}[arch](src_path, out_path, opt, cfg, src)
