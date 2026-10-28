"""The numpy reference for LFM3-VL's vision tower: pixels in, the rows the
text model reads at its <|image|> pads out.

    pinfer-tools vision-ref model.pnf image.ppm [--budget 256] [--save out.npy]
    pinfer-tools vision-ref model.pnf image.ppm --hf-dir dl/LFM3-VL-2B

LFM3-VL-2B is an LFM3 text model (LFM3-1.7B's block, with weights of its
own) under a 164M tower and a two-layer projector, Lfm3VlVisionModel and
Lfm3VlMultiModalProjector in the checkpoint's modeling_lfm3_vl.py. The
tower is LFM3's hybrid turned on a picture: half its layers attend, the
other half run a gated convolution, and here the convolution is 2D, a
3 x 3 over the patch grid rather than a run of taps along the sequence.

The pixels are Qwen2-VL's, and so is everything up to the patch embedding,
which is why this file borrows ref_qwen35_vision's preprocessing whole:

  * smart_resize to a grid of 32-pixel cells under the token budget (the
    checkpoint's own processor allows 64 to 16384 tokens and never tiles),
    Pillow's bicubic, (q - 127.5) / 127.5;
  * 16 x 16 patches in merge-block order, each (channel, frame, row,
    column), the frame twice: the processor duplicates a still into both
    temporal slices of the patch kernel, which the file keeps whole
    (v.frames 2), so a video's two frames can take them later;
  * the patch embedding is a Linear over those 1536 values with no bias,
    then an RMSNorm (embedding_norm).

The blocks, 14 of 1024, RMSNorms throughout (eps 1e-5), no biases:

    x += op(operator_norm(x));  x += w2(silu(w1 h) * w3 h),  h = ffn_norm(x)

where op is one of two, by the layer's kind (vision_config.layer_types):

  * attention, layers 2, 4, ..., 12: bidirectional, 16 query heads over 8
    key/value heads of 64, q and k RMS-normed per head (q_layernorm,
    k_layernorm) and then turned by a 2D rotation. The rotation is Qwen3.5's
    tower's, lane for lane: rotation pair i (lane i with lane i + 32) turns
    by the patch's row times inv_freq[i] for i < 16 and by its column times
    inv_freq[i - 16] after, 16 frequencies 1 / 1e6^(2i / 32)
    (Lfm3VlVisionRotaryEmbedding builds cat(row, column) twice and
    rotate_half pairs i with i + 32). The logits carry 1 / sqrt(64);
  * conv, the other seven: B, C, x = in_proj(h) (three thirds of one
    matmul, in that order, as the text model's conv layer has them), then
    out_proj(C * conv(B * x)), where conv is a depthwise 3 x 3 over each
    frame's patch grid with zero padding (nn.Conv2d, groups = hidden). The
    vendor's code turns the merge-block rows into a raster grid to
    convolve and back; here each patch's neighbours are read where they
    sit, which is the same sum.

The projector is Qwen3.5's merger: a LayerNorm on every patch (eps 1e-6,
projector_layer_norm_eps), each 2 x 2 group's four consecutive rows read as
one row of 4096, linear_1 to 4096, GELU (erf), linear_2 to the text width
of 2048, with biases. One row per group is one image token, and the text
model reads the run between <|vision_start|> and <|vision_end|> at plain
sequential positions.

The file's layout differs from the checkpoint's in one tensor: the conv's
kernel is written tap-major, [9][hidden], so that a tap's weights are a row
of channels (HfVision.get, which the converter writes from).

`kv_f16` and `act8` emulate the engine's two roundings as in
ref_qwen35_vision: K and V stored as fp16, and every input of a matmul on
the int8 path quantised the way pn_k_quantize_row_i8 does it.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from . import pnf, quant
from .ref_llama import Mat, linear
from .ref_qwen35_vision import (I8_TYPES, act_i8, digest, gelu_erf, grid_for,  # noqa: F401
                                layernorm, normalise, patchify, read_ppm, resize_bicubic,
                                rope_2d, rot, write_ppm)

HF = "model.vision_tower."
PROJ = "model.multi_modal_projector."

# a layer's v.l<N>.kind: the text model's kinds (arch_lfm2), the two a tower has
KIND_ATTN, KIND_CONV = 0, 2
KINDS = {"full_attention": KIND_ATTN, "conv": KIND_CONV}

# v.tower: which of the lfm2 arch's towers a file carries (0 is LFM2.5-VL's)
TOWER = 1


def hf_config(cfg, pp=None):
    """The tower's geometry from config.json, and the processor's from
    processor_config.json's image_processor (`pp`)."""
    vc = cfg["vision_config"]
    rp = vc.get("rope_parameters") or {}
    if rp.get("rope_type", "axial") != "axial":
        raise SystemExit("lfm3_vl: vision rope_type %r, not axial" % rp.get("rope_type"))
    if cfg.get("projector_hidden_act", "gelu") != "gelu" or not cfg.get("projector_bias", True):
        raise SystemExit("lfm3_vl: a projector with %s / bias %s is not the one converted"
                         % (cfg.get("projector_hidden_act"), cfg.get("projector_bias")))
    kinds = []
    for t in vc["layer_types"]:
        if t not in KINDS:
            raise SystemExit("lfm3_vl: a vision layer of type %r" % t)
        kinds.append(KINDS[t])
    if len(kinds) != int(vc["num_hidden_layers"]):
        raise SystemExit("lfm3_vl: %d layer types for %d vision layers"
                         % (len(kinds), int(vc["num_hidden_layers"])))
    if int(vc.get("in_channels", 3)) != 3:
        raise SystemExit("lfm3_vl: %d input channels" % int(vc["in_channels"]))
    pp = pp or {}
    patch, merge = int(vc["patch_size"]), int(vc["spatial_merge_size"])
    if int(cfg.get("downsample_factor", merge)) != merge:
        raise SystemExit("lfm3_vl: the projector merges %d x %d, the tower's position ids %d x %d"
                         % (cfg["downsample_factor"], cfg["downsample_factor"], merge, merge))
    f = patch * merge
    size = pp.get("size") or {}
    return dict(n_layers=int(vc["num_hidden_layers"]), hidden=int(vc["hidden_size"]),
                n_heads=int(vc["num_attention_heads"]),
                n_kv_heads=int(vc.get("num_key_value_heads") or vc["num_attention_heads"]),
                intermediate=int(vc["intermediate_size"]), patch=patch, merge=merge,
                frames=int(vc["temporal_patch_size"]), conv_kernel=int(vc["conv_kernel_size"]),
                kinds=kinds, eps=float(vc.get("norm_eps", 1e-5)),
                rope_theta=float(rp.get("rope_theta", 1e6)),
                merge_eps=float(cfg.get("projector_layer_norm_eps", 1e-6)),
                proj_hidden=int(cfg["projector_hidden_size"]),
                out_hidden=int(cfg["text_config"]["hidden_size"]),
                min_tokens=int(size.get("shortest_edge", 65536)) // (f * f),
                hf_max_tokens=int(size.get("longest_edge", 16777216)) // (f * f),
                mean=pp.get("image_mean", [0.5] * 3), std=pp.get("image_std", [0.5] * 3))


def tokens_of(tok_json):
    """The image tokens' ids, from tokenizer.json: the pad and the run's two
    ends."""
    ids = {a["content"]: a["id"] for a in tok_json.get("added_tokens", [])}
    ids.update({k: v for k, v in tok_json["model"]["vocab"].items() if k not in ids})
    return dict(pad=ids["<|image|>"], start=ids["<|vision_start|>"], end=ids["<|vision_end|>"])


def conv_taps(w4):
    """nn.Conv2d's depthwise kernel [hidden][1][k][k] -> [k*k][hidden], the
    taps in raster order (row of the kernel, then column), one row each."""
    return w4.reshape(w4.shape[0], -1).T.copy()


class HfVision:
    """The bf16 checkpoint's tower and projector, in float64, under the
    engine's names and in its layout."""

    def __init__(self, path, max_tokens=None):
        from .convert import Safetensors
        self.path = os.path.abspath(path)
        self.st = Safetensors(path)
        cfg = json.load(open(os.path.join(path, "config.json")))
        pp = json.load(open(os.path.join(path, "processor_config.json")))["image_processor"]
        self.cfg = hf_config(cfg, pp)
        self.cfg.update(tokens_of(json.load(open(os.path.join(path, "tokenizer.json")))))
        self.cfg["max_tokens"] = max_tokens or 256
        self.source = "bf16 checkpoint"
        self.types = {}

    def _t(self, name):
        shape = self.st.shape(name)
        n = int(np.prod(shape))
        return self.st.rows(name, 0, 1, cols=n).reshape(shape).astype(np.float64)

    def get(self, name):
        """One engine tensor."""
        table = {"v.patch": HF + "patchifier.weight", "v.embed_norm": HF + "embedding_norm.weight",
                 "v.merge_ln": PROJ + "layer_norm.weight", "v.merge_ln_b": PROJ + "layer_norm.bias",
                 "v.merge_fc1": PROJ + "linear_1.weight", "v.merge_fc1_b": PROJ + "linear_1.bias",
                 "v.merge_fc2": PROJ + "linear_2.weight", "v.merge_fc2_b": PROJ + "linear_2.bias"}
        if name in table:
            return self._t(table[name])
        _, l, leaf = name.split(".")
        b = HF + "layers.%d." % int(l[1:])
        if leaf == "conv_w":
            return conv_taps(self._t(b + "conv.spatial_conv.weight"))
        leafs = {"op_norm": "operator_norm.weight", "ffn_norm": "ffn_norm.weight",
                 "q": "self_attn.q_proj.weight", "k": "self_attn.k_proj.weight",
                 "v": "self_attn.v_proj.weight", "o": "self_attn.out_proj.weight",
                 "q_norm": "self_attn.q_layernorm.weight", "k_norm": "self_attn.k_layernorm.weight",
                 "conv_in": "conv.in_proj.weight", "conv_out": "conv.out_proj.weight",
                 "w_gate": "feed_forward.w1.weight", "w_up": "feed_forward.w3.weight",
                 "w_down": "feed_forward.w2.weight"}
        return self._t(b + leafs[leaf])

    def mat(self, name):
        a = self.get(name)
        return Mat(a.shape[0], a.shape[1], lambda r0, r1, a=a: a[r0:r1])

    def vec(self, name):
        return self.get(name).reshape(-1)


def pnf_config(pr):
    """The v.* params, which are the whole of the tower's geometry."""
    L = pr["v.n_layers"]
    return dict(n_layers=L, hidden=pr["v.hidden"], n_heads=pr["v.n_heads"],
                n_kv_heads=pr["v.n_kv_heads"], intermediate=pr["v.intermediate"],
                patch=pr["v.patch"], merge=pr["v.merge"], frames=pr["v.frames"],
                conv_kernel=pr["v.conv_kernel"], kinds=[pr["v.l%d.kind" % l] for l in range(L)],
                eps=pr["v.eps"], merge_eps=pr["v.merge_eps"], rope_theta=pr["v.rope_theta"],
                out_hidden=pr["v.out_hidden"], min_tokens=pr["v.min_tokens"],
                max_tokens=pr["v.max_tokens"], mean=[pr["v.mean%d" % i] for i in range(3)],
                std=[pr["v.std%d" % i] for i in range(3)],
                pad=pr["image.pad"], start=pr["image.start"], end=pr["image.end"])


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

    def get(self, name):
        return self._get32(name).astype(np.float64)

    def mat(self, name):
        a = self.get(name)
        return Mat(a.shape[0], a.shape[1], lambda r0, r1, a=a: a[r0:r1])

    def vec(self, name):
        return self.get(name).reshape(-1)


# ---------------------------------------------------------- the tower ----

def rmsnorm(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def merge_order(gh, gw, merge):
    """(row, column) of each patch in merge-block order."""
    i = np.arange(gh * gw)
    bw = gw // merge
    row = (i // (merge * merge * bw)) * merge + (i // merge) % merge
    col = ((i // (merge * merge)) % bw) * merge + i % merge
    return row, col


def conv2d(g, taps, gh, gw, merge):
    """The depthwise k x k convolution over the patch grid, zero-padded:
    g [N][hidden] in merge-block order, taps [k*k][hidden] (conv_taps) ->
    [N][hidden] in the same order. nn.Conv2d is a cross-correlation, so tap
    (dy, dx) reads the patch dy - k/2 rows down and dx - k/2 columns right."""
    k = int(round(math.sqrt(taps.shape[0])))
    r = k // 2
    row, col = merge_order(gh, gw, merge)
    grid = np.zeros((gh + 2 * r, gw + 2 * r, g.shape[1]), np.float64)
    grid[row + r, col + r] = g
    out = np.zeros_like(g)
    for dy in range(k):
        for dx in range(k):
            out += taps[dy * k + dx] * grid[row + dy, col + dx]
    return out


def attend(q, k, v, scale):
    """Every patch attends to every patch, query head h to key/value head
    h // (heads / kv heads), as repeat_kv lays them: q [N][heads][hd], k and
    v [N][kv heads][hd] -> [N][heads * hd]."""
    N, nh, hd = q.shape
    grp = nh // k.shape[1]
    out = np.empty((N, nh, hd), np.float64)
    for h in range(nh):
        s = (q[:, h] @ k[:, h // grp].T) * scale
        s -= s.max(-1, keepdims=True)
        np.exp(s, out=s)
        s /= s.sum(-1, keepdims=True)
        out[:, h] = s @ v[:, h // grp]
    return out.reshape(N, nh * hd)


class Tower:
    """One forward over a set of weights, with the engine's two roundings
    switchable. `stages` collects named intermediates for tests/visionenc.py."""

    def __init__(self, W, kv_f16=False, act8=False):
        self.W, self.cfg = W, W.cfg
        self.kv_f16, self.act8 = kv_f16, act8
        self.cache = {}

    def lin(self, name, x, bias=False):
        if name not in self.cache:
            self.cache[name] = self.W.mat(name)
        M = self.cache[name]
        ty = self.W.types.get(name)
        blk = pnf.QK_K if ty in (pnf.Q4_K, pnf.Q6_K) else pnf.QK
        if self.act8 and ty in I8_TYPES and M.cols % blk == 0:
            x = act_i8(x)
        y = linear(M, x)
        return y + self.W.vec(name + "_b") if bias else y

    def forward(self, patches, gh, gw, stages=None):
        """patches [N][3 * frames * p * p] float32 in merge-block order, (gh,
        gw) the PATCH grid -> [N / merge^2][out_hidden]."""
        c = self.cfg
        H, nh, nkv, eps, M = c["hidden"], c["n_heads"], c["n_kv_heads"], c["eps"], c["merge"]
        hd = H // nh
        st = stages if stages is not None else {}
        N = gh * gw
        x = rmsnorm(self.lin("v.patch", patches.astype(np.float64)), self.W.vec("v.embed_norm"), eps)
        st["embed"] = x.copy()
        cos, sin = rope_2d(gh, gw, hd, c["rope_theta"], M)
        for l in range(c["n_layers"]):
            p = "v.l%d." % l
            h = rmsnorm(x, self.W.vec(p + "op_norm"), eps)
            if c["kinds"][l] == KIND_ATTN:
                q = rmsnorm(self.lin(p + "q", h).reshape(N, nh, hd), self.W.vec(p + "q_norm"), eps)
                k = rmsnorm(self.lin(p + "k", h).reshape(N, nkv, hd), self.W.vec(p + "k_norm"), eps)
                v = self.lin(p + "v", h).reshape(N, nkv, hd)
                q, k = rot(q, cos, sin), rot(k, cos, sin)
                if self.kv_f16:
                    k = k.astype(np.float32).astype(np.float16).astype(np.float64)
                    v = v.astype(np.float32).astype(np.float16).astype(np.float64)
                x = x + self.lin(p + "o", attend(q, k, v, 1.0 / math.sqrt(hd)))
            else:
                bcx = self.lin(p + "conv_in", h)
                b, cc, xx = bcx[:, :H], bcx[:, H:2 * H], bcx[:, 2 * H:]
                y = cc * conv2d(b * xx, self.W.get(p + "conv_w"), gh, gw, M)
                x = x + self.lin(p + "conv_out", y)
            h = rmsnorm(x, self.W.vec(p + "ffn_norm"), eps)
            x = x + self.lin(p + "w_down", silu(self.lin(p + "w_gate", h)) * self.lin(p + "w_up", h))
            st["block%d" % l] = x.copy()
        h = layernorm(x, self.W.vec("v.merge_ln"), self.W.vec("v.merge_ln_b"), c["merge_eps"])
        h = h.reshape(N // (M * M), -1)
        out = self.lin("v.merge_fc2", gelu_erf(self.lin("v.merge_fc1", h, True)), True)
        st["merged"] = out
        return out


def preprocess(rgb, cfg, budget=None):
    """uint8 [h][w][3] -> (resized uint8 [H][W][3], patches [N][3 * frames *
    p * p] float32, patch grid (gh, gw)): everything the engine does before
    the first matmul."""
    h, w = rgb.shape[:2]
    H, W, _, _ = grid_for(h, w, cfg, budget)
    small = resize_bicubic(rgb, W, H)
    p = cfg["patch"]
    patches = patchify(normalise(small, cfg["mean"], cfg["std"]), p, cfg["merge"],
                       temporal=cfg["frames"])
    return small, patches, (H // p, W // p)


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
        W = HfVision(a.hf_dir, W.cfg["max_tokens"])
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
