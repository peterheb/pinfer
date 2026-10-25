"""The numpy reference for Qwen3.5's vision tower: pixels in, the rows the
text model reads at its image-pad tokens out.

    pinfer-tools vision-ref model.pnf image.ppm [--budget 256] [--save out.npy]
        from the .pnf's own vision weights, so a disagreement with the engine
        is arithmetic and nothing else (tests/visionenc.py).

    pinfer-tools vision-ref model.pnf image.ppm --hf-dir dl/Qwen3.5-0.8B
        from the bf16 checkpoint, which says what the quantisation cost.

This file is also the definition of the engine's preprocessing, because the
engine cannot carry PIL and so the resize has to be one the C side can
reproduce exactly:

  * the grid is transformers' `smart_resize`: both sides rounded to a
    multiple of patch * merge (32), then shrunk to the pixel budget or grown
    to the minimum. The budget is the engine's own (`v.max_tokens`, in image
    tokens): the checkpoint's 16.7 M pixels is 16384 tokens, far past what a
    Pi encodes in reasonable time.
  * the resize is Pillow's bicubic, `Image.resize(..., BICUBIC)`, written out:
    a separable convolution whose support widens with the downscale (so a
    shrink is antialiased), weights in double rounded to 22-bit integers, the
    horizontal pass first, each pass rounding and clipping to uint8. Every
    step after the weights is integer arithmetic, so numpy and C agree to the
    byte, and the weights agree because both evaluate the same double
    expressions in the same order (core/resize.c is built without FMA
    contraction for exactly that). Bicubic rather than area because both of
    the checkpoint's processors resize bicubic, and Pillow's because one of
    them is Pillow: against transformers' PIL processor the pixels are the
    same bytes. The fast processor (torchvision's antialiased bicubic) is a
    different rounding of the same filter; emulated through torch's float
    interpolate, since this venv has no torchvision, it lands 0.08-0.20
    levels from these on average on photographs and downscales (at most 1-6),
    and 0.28 on average, 22 at most, on a 10x upscale of noise.
  * the normalisation is the fast processor's fused one, (q - 255*mean) /
    (255*std) in float32, which for Qwen's mean and std of 0.5 is
    (q - 127.5) / 127.5 and exact to the last bit on both sides.

The tower, as transformers' Qwen3_5VisionModel writes it, with the four
things that are easy to get wrong spelled out:

  * the patch order is merge-block major: patches come in 2x2 groups, each
    group's four in raster order, the groups in raster order. The merger at
    the end reads four consecutive rows as one, which is only right in this
    order, and the position embedding and the rotary angles follow it.
  * the patch embedding is a Conv3d over two frames, and an image is one
    frame shown twice. The two temporal slices of the kernel are summed at
    conversion (`fold_patch`), which is exact algebra, so the engine's patch
    is 3 * 16 * 16 = 768 values and not 1536.
  * the position embedding is a learned 48 x 48 table resampled to the patch
    grid bilinearly with align_corners, in float32 as transformers does it.
  * the rotary embedding is 2D: of a head's 64 lanes, rotation pair i (lane
    i with lane i + 32) turns by the patch's row times inv_freq[i] for
    i < 16 and by its column times inv_freq[i - 16] after, with 16
    frequencies over a dimension of 32 at theta 10000.

`kv_f16` and `act8` make the reference compute what the engine computes and
not what the model means: K and V rounded to fp16 (the engine's attention
cache), and every matmul input on the int8 path quantised the way
pn_k_quantize_row_i8 does it. Off, it is the model in float64. On, what is
left between the two is float32 accumulation order - and the elements that
order puts on the other side of an fp16 or an int8 half, which this model's
last blocks amplify: the reference against itself, with K and V rounded to
fp16 from float64 and from float32, differs by 6e-6 of block 0 and 1e-3 of
the merged rows (tests/visionenc.py has the tolerances this sets).

North-Micro-Vision's tower is this one with DeepStack (Qwen3-VL's): after
blocks 8, 16 and 24 of its 27, a merger of its own reads the patches as they
stand there and writes one more set of rows per image, which the text model
adds to its hidden state after its first three layers. Such a merger norms
the merged row of four patches (width 4608) where the main one norms each
patch (use_postshuffle_norm); the rest is the merger. `Tower.forward` leaves
set k in stages["deep<k>"].

Measured on Qwen3.5-0.8B (tests/visionenc.py, three synthetic images and a
photograph, 2026-10-14): the reference against transformers'
Qwen3_5VisionModel in float32 on the processor's own pixel_values is 4e-5 of
the largest merged value; the preprocessing against transformers' PIL
processor is the same uint8 pixels and 6e-8 after normalisation.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from . import pnf, quant
from .ref_llama import Mat, linear

# ----------------------------------------------------------- the grid ----

def py_round(x_num, x_den):
    """Python's round(x_num / x_den) for positive integers: half to even. The
    division is exact here (factor 32 is a power of two), and the integer
    form says so rather than relying on it."""
    q, r = divmod(x_num, x_den)
    if 2 * r > x_den or (2 * r == x_den and q % 2 == 1):
        q += 1
    return q


def smart_resize(h, w, factor, min_pixels, max_pixels):
    """transformers' smart_resize, with the round spelled out. Returns the
    resized (height, width), both multiples of `factor`."""
    if max(h, w) > 200 * min(h, w):
        raise ValueError("aspect ratio %d:%d is past 200:1" % (w, h))
    hb = py_round(h, factor) * factor
    wb = py_round(w, factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


def grid_for(h, w, cfg, budget=None):
    """(resized height, resized width, merged grid rows, merged grid cols)
    for an h x w image under `budget` image tokens (the file's v.max_tokens
    when None)."""
    f = cfg["patch"] * cfg["merge"]
    budget = budget or cfg["max_tokens"]
    H, W = smart_resize(h, w, f, cfg["min_tokens"] * f * f, budget * f * f)
    return H, W, H // f, W // f


# ---------------------------------------------------------- the resize ----

PRECISION_BITS = 32 - 8 - 2


def _bicubic(x):
    """Pillow's bicubic_filter, a = -0.5, in the order Pillow writes it."""
    a = -0.5
    if x < 0.0:
        x = -x
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    if x < 2.0:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


def _bilinear(x):
    """Pillow's bilinear_filter: a triangle of support 1."""
    if x < 0.0:
        x = -x
    if x < 1.0:
        return 1.0 - x
    return 0.0


# Pillow's filters by name, each with its support at scale 1
FILTERS = {"bicubic": (_bicubic, 2.0), "bilinear": (_bilinear, 1.0)}


def _coeffs(in_size, out_size, filt="bicubic"):
    """Pillow's precompute_coeffs + normalize_coeffs_8bpc for one axis:
    per output index, the first input index, the tap count, and the taps as
    22-bit integers."""
    fn, base = FILTERS[filt]
    scale = float(in_size) / out_size
    filterscale = scale if scale >= 1.0 else 1.0
    support = base * filterscale
    ksize = int(math.ceil(support)) * 2 + 1
    lo = np.zeros(out_size, np.int64)
    n = np.zeros(out_size, np.int64)
    kk = np.zeros((out_size, ksize), np.int64)
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        ss = 1.0 / filterscale
        xmin = int(center - support + 0.5)
        if xmin < 0:
            xmin = 0
        xmax = int(center + support + 0.5)
        if xmax > in_size:
            xmax = in_size
        xmax -= xmin
        k = []
        ww = 0.0
        for x in range(xmax):
            wt = fn((x + xmin - center + 0.5) * ss)
            k.append(wt)
            ww += wt
        for x in range(xmax):
            if ww != 0.0:
                k[x] /= ww
            kk[xx, x] = (int(-0.5 + k[x] * (1 << PRECISION_BITS)) if k[x] < 0
                         else int(0.5 + k[x] * (1 << PRECISION_BITS)))
        lo[xx], n[xx] = xmin, xmax
    return lo, n, kk


def _clip8(acc):
    return np.clip(acc >> PRECISION_BITS, 0, 255).astype(np.uint8)


def _pass(img, lo, n, kk, axis):
    """One separable pass over `axis` (1 = columns, 0 = rows) of a uint8
    [h][w][3] image, in int64, which holds every sum Pillow's int32 does."""
    src = np.moveaxis(img.astype(np.int64), axis, 0)
    out = np.empty((len(lo),) + src.shape[1:], np.uint8)
    for i in range(len(lo)):
        acc = np.full(src.shape[1:], 1 << (PRECISION_BITS - 1), np.int64)
        for t in range(int(n[i])):
            acc += src[lo[i] + t] * kk[i, t]
        out[i] = _clip8(acc)
    return np.moveaxis(out, 0, axis)


def resize(rgb, out_w, out_h, filt="bicubic"):
    """Pillow's Image.resize((out_w, out_h), BICUBIC or BILINEAR) on a uint8
    [h][w][3] array, byte for byte. A pass whose size does not change is
    skipped, as Pillow skips it (the filter at scale 1 is the identity
    anyway)."""
    h, w = rgb.shape[:2]
    img = rgb
    if out_w != w:
        img = _pass(img, *_coeffs(w, out_w, filt), axis=1)
    if out_h != h:
        img = _pass(img, *_coeffs(h, out_h, filt), axis=0)
    return np.ascontiguousarray(img)


def resize_bicubic(rgb, out_w, out_h):
    return resize(rgb, out_w, out_h, "bicubic")


def normalise(rgb, mean, std):
    """uint8 [H][W][3] -> float32 [3][H][W], the fast processor's fused
    (q - 255 mean) / (255 std), in float32."""
    m = (np.float32(255.0) * np.asarray(mean, np.float32)).astype(np.float32)
    s = (np.float32(255.0) * np.asarray(std, np.float32)).astype(np.float32)
    x = rgb.astype(np.float32).transpose(2, 0, 1)
    return ((x - m[:, None, None]) / s[:, None, None]).astype(np.float32)


def patchify(img, patch, merge, temporal=1):
    """float32 [3][H][W] -> [N][3 * temporal * patch * patch] in merge-block
    order. temporal = 2 is transformers' layout (each patch's channel block
    holding the frame twice); the engine's folded patch is temporal = 1."""
    C, H, W = img.shape
    gh, gw = H // patch, W // patch
    p = img.reshape(C, gh // merge, merge, patch, gw // merge, merge, patch)
    p = p.transpose(1, 4, 2, 5, 0, 3, 6)          # [bh, bw, mh, mw, C, py, px]
    p = p.reshape(gh * gw, C, 1, patch, patch)
    p = np.repeat(p, temporal, axis=2)
    return np.ascontiguousarray(p.reshape(gh * gw, -1))


def read_ppm(path):
    """Binary PPM (P6) at maxval 255 -> uint8 [h][w][3], read the way the
    engine reads it: the one format that is the pixels with no decoder."""
    with open(path, "rb") as f:
        data = f.read()
    tok, i = [], 0
    while len(tok) < 4:
        while i < len(data) and data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            while i < len(data) and data[i:i + 1] not in (b"\n", b"\r"):
                i += 1
            continue
        j = i
        while j < len(data) and not data[j:j + 1].isspace():
            j += 1
        tok.append(data[i:j])
        i = j
    if tok[0] != b"P6" or int(tok[3]) != 255:
        raise SystemExit("%s: not a binary PPM at maxval 255" % path)
    w, h = int(tok[1]), int(tok[2])
    i += 1                                    # the one whitespace byte
    return np.frombuffer(data[i:i + w * h * 3], np.uint8).reshape(h, w, 3).copy()


def write_ppm(path, rgb):
    h, w = rgb.shape[:2]
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h))
        f.write(np.ascontiguousarray(rgb, np.uint8).tobytes())


def digest(rgb):
    """FNV-1a 64 over the resized pixels' width, height and bytes: the same
    number pn_vision_encode hands the prefix cache."""
    h, w = rgb.shape[:2]
    x = 0xcbf29ce484222325
    data = np.array([w, h], "<u4").tobytes() + np.ascontiguousarray(rgb, np.uint8).tobytes()
    for b in data:
        x = ((x ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return x


# -------------------------------------------------------- the weights ----

def fold_patch(w5):
    """Conv3d [hidden][3][T][p][p] -> [hidden][3 * p * p]: an image is one
    frame shown T times, so the T slices of the kernel act on identical
    pixels and their sum is the whole kernel."""
    return w5.sum(axis=2).reshape(w5.shape[0], -1)


HF = "model.visual."

def hf_config(cfg):
    vc = cfg["vision_config"]
    rp = vc.get("rope_parameters") or {}
    return dict(n_layers=int(vc["depth"]), hidden=int(vc["hidden_size"]),
                n_heads=int(vc["num_heads"]), intermediate=int(vc["intermediate_size"]),
                patch=int(vc["patch_size"]), temporal=int(vc["temporal_patch_size"]),
                merge=int(vc["spatial_merge_size"]), out_hidden=int(vc["out_hidden_size"]),
                pos_side=int(round(math.sqrt(int(vc["num_position_embeddings"])))),
                eps=1e-6, rope_theta=float(rp.get("rope_theta", 10000.0)),
                act=vc.get("hidden_act", "gelu_pytorch_tanh"),
                deep=[int(i) for i in vc.get("deepstack_visual_indexes") or ()])


class HfVision:
    """The bf16 checkpoint's tower, in float64, under the engine's names."""

    def __init__(self, path, min_tokens=64, max_tokens=1024):
        from .convert import Safetensors
        self.path = os.path.abspath(path)
        self.st = Safetensors(path)
        self.cfg = hf_config(json.load(open(os.path.join(path, "config.json"))))
        pp = json.load(open(os.path.join(path, "preprocessor_config.json")))
        self.cfg.update(mean=pp["image_mean"], std=pp["image_std"],
                        min_tokens=min_tokens, max_tokens=max_tokens)
        self.source = "bf16 checkpoint"
        self.types = {}

    def _t(self, name):
        shape = self.st.shape(name)
        n = int(np.prod(shape))
        return self.st.rows(name, 0, 1, cols=n).reshape(shape).astype(np.float64)

    def mat(self, name):
        a = self._get(name)
        return Mat(a.shape[0], a.shape[1], lambda r0, r1, a=a: a[r0:r1])

    def vec(self, name):
        return self._get(name).reshape(-1)

    def patch5(self):
        return self._t(HF + "patch_embed.proj.weight")

    def _get(self, name):
        hc = self.cfg["hidden"]
        if name == "v.patch":
            return fold_patch(self.patch5())
        table = {"v.patch_b": "patch_embed.proj.bias", "v.pos": "pos_embed.weight",
                 "v.merge_ln": "merger.norm.weight", "v.merge_ln_b": "merger.norm.bias",
                 "v.merge_fc1": "merger.linear_fc1.weight",
                 "v.merge_fc1_b": "merger.linear_fc1.bias",
                 "v.merge_fc2": "merger.linear_fc2.weight",
                 "v.merge_fc2_b": "merger.linear_fc2.bias"}
        if name in table:
            return self._t(HF + table[name])
        if name.startswith("v.deep"):
            _, k, leaf = name.split(".")
            leafs = {"ln": "norm.weight", "ln_b": "norm.bias",
                     "fc1": "linear_fc1.weight", "fc1_b": "linear_fc1.bias",
                     "fc2": "linear_fc2.weight", "fc2_b": "linear_fc2.bias"}
            return self._t(HF + "deepstack_merger_list.%d." % int(k[4:]) + leafs[leaf])
        _, l, leaf = name.split(".")
        b = HF + "blocks.%d." % int(l[1:])
        qkv = {"q": 0, "k": 1, "v": 2, "q_b": 0, "k_b": 1, "v_b": 2}
        if leaf in qkv:
            src = self._t(b + ("attn.qkv.bias" if leaf.endswith("_b") else "attn.qkv.weight"))
            return src[qkv[leaf] * hc:(qkv[leaf] + 1) * hc]
        leafs = {"ln1": "norm1.weight", "ln1_b": "norm1.bias",
                 "ln2": "norm2.weight", "ln2_b": "norm2.bias",
                 "o": "attn.proj.weight", "o_b": "attn.proj.bias",
                 "fc1": "mlp.linear_fc1.weight", "fc1_b": "mlp.linear_fc1.bias",
                 "fc2": "mlp.linear_fc2.weight", "fc2_b": "mlp.linear_fc2.bias"}
        return self._t(b + leafs[leaf])


def pnf_config(pr):
    """The v.* params, which are the whole of the tower's geometry."""
    return dict(n_layers=pr["v.n_layers"], hidden=pr["v.hidden"], n_heads=pr["v.n_heads"],
                intermediate=pr["v.intermediate"], patch=pr["v.patch"], merge=pr["v.merge"],
                out_hidden=pr["v.out_hidden"], pos_side=pr["v.pos_side"],
                eps=pr["v.eps"], rope_theta=pr["v.rope_theta"],
                act="gelu_pytorch_tanh" if pr["v.act"] == 1 else "gelu",
                mean=[pr["v.mean%d" % i] for i in range(3)],
                std=[pr["v.std%d" % i] for i in range(3)],
                min_tokens=pr["v.min_tokens"], max_tokens=pr["v.max_tokens"],
                deep=[pr["v.deep%d.after" % k] for k in range(pr.get("image.deep", 0))])


class PnfVision:
    """The .pnf's own v.* tensors, dequantised to float64: what the engine
    holds."""

    def __init__(self, path):
        self.p = pnf.Pnf(path)
        if "v.n_layers" not in self.p.params:
            raise SystemExit("%s: no vision tower in this file" % path)
        self.path = os.path.abspath(path)
        self.cfg = pnf_config(self.p.params)
        self.source = "the .pnf"
        self.types = {d.name: d.type for d in self.p.tensors if d.name.startswith("v.")}

    def _get32(self, name):
        d = self.p.by_name[name]
        return quant.dequantize_rows(self.p.raw(d), d.type, d.rows, d.cols)

    def mat(self, name):
        a = self._get32(name).astype(np.float64)
        return Mat(a.shape[0], a.shape[1], lambda r0, r1, a=a: a[r0:r1])

    def vec(self, name):
        return self._get32(name).astype(np.float64).reshape(-1)


# ---------------------------------------------------------- the tower ----

def pos_embed(table, side, gh, gw, merge):
    """The learned [side*side][hidden] table resampled to a gh x gw patch grid,
    bilinear with align_corners, in merge-block order. float32 throughout, the
    way transformers' get_vision_interpolation_indices_and_weights and the
    weighted sum after it compute it."""
    N = gh * gw
    i = np.arange(N)
    blocks_w = gw // merge
    in_col, in_row = i % merge, (i // merge) % merge
    bcol, brow = (i // (merge * merge)) % blocks_w, i // (merge * merge * blocks_w)
    row, col = brow * merge + in_row, bcol * merge + in_col

    def axis(idx, size):
        src = (idx.astype(np.float32) * np.float32(side - 1)) / np.float32(max(size - 1, 1))
        fl = np.floor(src)
        taps = np.stack([fl, fl + 1], 1).astype(np.int64)
        dist = np.abs(src[:, None] - fl[:, None] - np.array([0, 1], np.float32))
        return np.clip(taps, 0, side - 1), np.maximum(np.float32(1) - dist, 0).astype(np.float32)

    ht, hw = axis(row, gh)
    wt, ww = axis(col, gw)
    idx = (ht[:, :, None] * side + wt[:, None, :]).reshape(N, 4)
    wts = (hw[:, :, None] * ww[:, None, :]).reshape(N, 4)
    t = table.astype(np.float32)
    out = np.zeros((N, table.shape[1]), np.float32)
    for k in range(4):
        out += t[idx[:, k]] * wts[:, k:k + 1]
    return out.astype(np.float64)


def rope_2d(gh, gw, head_dim, theta, merge):
    """cos, sin [N][head_dim // 2] for rotation pair i (lane i with lane
    i + head_dim/2): the patch's row turns the first quarter of the head's
    frequencies and its column the second, in merge-block order."""
    q = head_dim // 4
    inv = (1.0 / (theta ** (np.arange(0, head_dim // 2, 2, dtype=np.float64)
                            / (head_dim // 2)))).astype(np.float32)
    N = gh * gw
    i = np.arange(N)
    bw = gw // merge
    row = (i // (merge * merge * bw)) * merge + (i // merge) % merge
    col = ((i // (merge * merge)) % bw) * merge + i % merge
    ang = np.empty((N, 2 * q), np.float32)
    ang[:, :q] = row[:, None].astype(np.float32) * inv[None, :]
    ang[:, q:] = col[:, None].astype(np.float32) * inv[None, :]
    # the angle in float32 as transformers has it, its cosine and sine in
    # double and then float32, which is what the engine's table holds
    a64 = ang.astype(np.float64)
    return (np.cos(a64).astype(np.float32).astype(np.float64),
            np.sin(a64).astype(np.float32).astype(np.float64))


def layernorm(x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    d = x - mu
    return d / np.sqrt((d * d).mean(-1, keepdims=True) + eps) * w + b


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


_erf = np.frompyfunc(math.erf, 1, 1)

def gelu_erf(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)).astype(np.float64))


I8_TYPES = (pnf.Q8_0, pnf.Q4_1, pnf.Q4_0, pnf.Q4_K, pnf.Q6_K)


def act_i8(x):
    """pn_k_quantize_row_i8, dequantised: per 32 values d = max|x| / 127 in
    float32, q = x * (1/d) rounded half away from zero; back as q * d."""
    x32 = x.astype(np.float32)
    T, n = x32.shape
    b = x32.reshape(T, n // 32, 32)
    amax = np.abs(b).max(-1, keepdims=True)
    d = (amax / np.float32(127.0)).astype(np.float32)
    with np.errstate(divide="ignore"):
        idv = np.where(d != 0, np.float32(1.0) / d, np.float32(0)).astype(np.float32)
    v = (b * idv).astype(np.float32)
    r = np.trunc(v + np.where(v >= 0, np.float32(0.5), np.float32(-0.5))).clip(-127, 127)
    return (r.astype(np.float64) * d.astype(np.float64)).reshape(T, n)


class Tower:
    """One forward over a set of weights, with the two engine emulations
    switchable. `stages` collects named intermediates for tests/visionenc.py."""

    def __init__(self, W, kv_f16=False, act8=False):
        self.W, self.cfg = W, W.cfg
        self.kv_f16, self.act8 = kv_f16, act8
        self.cache = {}

    def _mat(self, name):
        if name not in self.cache:
            self.cache[name] = self.W.mat(name)
        return self.cache[name]

    def lin(self, name, x, bias=True):
        M = self._mat(name)
        ty = self.W.types.get(name)
        blk = pnf.QK_K if ty in (pnf.Q4_K, pnf.Q6_K) else pnf.QK
        if self.act8 and ty in I8_TYPES and M.cols % blk == 0:
            x = act_i8(x)
        y = linear(M, x)
        return y + self.W.vec(name + "_b") if bias else y

    def forward(self, patches, gh, gw, stages=None):
        """patches [N][3*p*p] float32 in merge-block order, (gh, gw) the PATCH
        grid -> [N/merge^2][out_hidden]."""
        c = self.cfg
        H = c["hidden"]
        st = stages if stages is not None else {}
        x = self.lin("v.patch", patches.astype(np.float64))
        x = x + pos_embed(self.W.vec("v.pos").reshape(-1, H), c["pos_side"], gh, gw, c["merge"])
        st["embed"] = x.copy()
        x = self.blocks(x, rope_2d(gh, gw, H // c["n_heads"], c["rope_theta"], c["merge"]), st)
        return self.merge(x, st)

    def merge(self, x, st, prefix="v.merge_", post=False):
        """Each merge group's rows read as one, the MLP: every patch normed
        first, or, for a DeepStack merger (`post`), the merged row."""
        c = self.cfg
        h = x.reshape(x.shape[0] // (c["merge"] ** 2), -1) if post else x
        h = layernorm(h, self.W.vec(prefix + "ln"), self.W.vec(prefix + "ln_b"), c["eps"])
        h = h.reshape(x.shape[0] // (c["merge"] ** 2), -1)
        out = self.lin(prefix + "fc2", gelu_erf(self.lin(prefix + "fc1", h)))
        if not post:
            st["merged"] = out
        return out

    def blocks(self, x, rope, st):
        """The pre-norm stack over x [N][hidden]; rope is (cos, sin) or None
        for a tower with no rotation. DeepStack's mergers read the patches
        after the blocks the file names, into st["deep<k>"]."""
        c = self.cfg
        deep = c.get("deep") or ()
        H, nh = c["hidden"], c["n_heads"]
        hd = H // nh
        act = gelu_tanh if c["act"] == "gelu_pytorch_tanh" else gelu_erf
        N = x.shape[0]
        for l in range(c["n_layers"]):
            p = "v.l%d." % l
            h = layernorm(x, self.W.vec(p + "ln1"), self.W.vec(p + "ln1_b"), c["eps"])
            q = self.lin(p + "q", h).reshape(N, nh, hd)
            k = self.lin(p + "k", h).reshape(N, nh, hd)
            v = self.lin(p + "v", h).reshape(N, nh, hd)
            if rope is not None:
                q, k = rot(q, *rope), rot(k, *rope)
            if self.kv_f16:
                # float32 first, as the engine's k and v are when they are
                # stored: straight from float64 to fp16 rounds a different
                # number, and an element on the other side of an fp16 half
                # compounds to 1e-3 of the output over twelve blocks
                k = k.astype(np.float32).astype(np.float16).astype(np.float64)
                v = v.astype(np.float32).astype(np.float16).astype(np.float64)
            a = attend(q, k, v, 1.0 / math.sqrt(hd))
            x = x + self.lin(p + "o", a)
            h = layernorm(x, self.W.vec(p + "ln2"), self.W.vec(p + "ln2_b"), c["eps"])
            x = x + self.lin(p + "fc2", act(self.lin(p + "fc1", h)))
            st["block%d" % l] = x.copy()
            if l in deep:
                k = deep.index(l)
                st["deep%d" % k] = self.merge(x, st, "v.deep%d." % k, post=True)
        return x


def rot(x, cos, sin):
    """x [N][heads][hd]: split-half rotation by per-patch angles."""
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    co, si = cos[:, None, :], sin[:, None, :]
    return np.concatenate([a * co - b * si, b * co + a * si], axis=-1)


def attend(q, k, v, scale):
    """Every patch attends to every patch: [N][heads][hd] -> [N][heads*hd]."""
    N, nh, hd = q.shape
    out = np.empty((N, nh, hd), np.float64)
    for h in range(nh):
        s = (q[:, h] @ k[:, h].T) * scale
        s -= s.max(-1, keepdims=True)
        np.exp(s, out=s)
        s /= s.sum(-1, keepdims=True)
        out[:, h] = s @ v[:, h]
    return out.reshape(N, nh * hd)


def preprocess(rgb, cfg, budget=None):
    """uint8 [h][w][3] -> (resized uint8 [H][W][3], patches [N][3*p*p]
    float32, patch grid (gh, gw)): everything the engine does before the
    first matmul."""
    h, w = rgb.shape[:2]
    H, W, mh, mw = grid_for(h, w, cfg, budget)
    small = resize_bicubic(rgb, W, H)
    img = normalise(small, cfg["mean"], cfg["std"])
    p = cfg["patch"]
    return small, patchify(img, p, cfg["merge"]), (H // p, W // p)


def encode(W, rgb, budget=None, kv_f16=False, act8=False, stages=None):
    small, patches, (gh, gw) = preprocess(rgb, W.cfg, budget)
    st = stages if stages is not None else {}
    st["pixels"] = small
    st["patches"] = patches
    return Tower(W, kv_f16, act8).forward(patches, gh, gw, st), (gh, gw)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="pinfer-tools vision-ref")
    ap.add_argument("model", help="a .pnf with a vision tower")
    ap.add_argument("image", help="a binary PPM")
    ap.add_argument("--hf-dir", default=None, help="run from the bf16 checkpoint instead")
    ap.add_argument("--budget", type=int, default=None, help="image tokens (default: the file's)")
    ap.add_argument("--engine", action="store_true",
                    help="emulate the engine: fp16 K/V and int8 activations")
    ap.add_argument("--save", default=None, help="write the merged rows as .npy")
    a = ap.parse_args(argv)
    W = PnfVision(a.model)
    if a.hf_dir:
        cfg = W.cfg
        W = HfVision(a.hf_dir, cfg["min_tokens"], cfg["max_tokens"])
    rgb = read_ppm(a.image)
    out, (gh, gw) = encode(W, rgb, a.budget, a.engine, a.engine)
    m = W.cfg["merge"]
    print("%s: %dx%d -> grid %dx%d, %d image tokens, from %s"
          % (a.image, rgb.shape[1], rgb.shape[0], gw // m, gh // m, out.shape[0], W.source))
    print("  row 0: %s" % " ".join("%.5f" % v for v in out[0, :6]))
    if a.save:
        np.save(a.save, out.astype(np.float32))


if __name__ == "__main__":
    main()
