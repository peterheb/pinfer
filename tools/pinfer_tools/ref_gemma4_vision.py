"""The numpy reference for Gemma 4's vision tower: pixels in, the rows the
text model reads at its image tokens out. Gemma 4 E2B and E4B carry it (the
same tower, byte for byte, in both checkpoints) and so does EmbeddingGemma 2,
without the clipped linears.

    pinfer-tools vision-ref model.pnf image.ppm [--budget 280] [--save out.npy]
        from the .pnf's own vision weights (tests/visionenc.py)
    pinfer-tools vision-ref model.pnf image.ppm --hf-dir dl/gemma-4-E2B-it
        from the bf16 checkpoint

`vision-ref` picks this file or ref_qwen35_vision.py by the .pnf's arch.

Preprocessing, as transformers' Gemma4ImageProcessorPil does it:

  * the size is `get_aspect_ratio_preserving_size`: the image scaled, aspect
    kept, to the pixel count of the budget (budget * 9 patches of 16 x 16),
    each side then floored to a multiple of 48 - pool (3) times patch (16) -
    so the patch grid pools into whole 3 x 3 cells. A small image is scaled
    up to the budget, not left alone: there is no minimum to stop at. An
    image so thin that one side floors to zero gets one 48-pixel cell on it
    and the other side at its own aspect, capped.
  * the resize is Pillow's bicubic, ref_qwen35_vision.resize_bicubic, the one
    core/resize.c reproduces to the byte, skipped when the size is already
    right.
  * the value is q * (1/255) in float64 rounded to float32 (the processor's
    rescale), then 2 * (x - 0.5) in float32 (the model's patch embedder).
  * a patch is its 16 x 16 pixels in raster order, each pixel's three
    channels together: (row, column, channel). Patches are in raster order
    over the patch grid. transformers pads the list to the budget's patch
    count with patches the attention mask hides and the pooler drops; the
    reference, like the engine, never makes them.

The tower, Gemma4VisionModel and Gemma4MultimodalEmbedder:

  * embedding: input_proj (no bias) on the patch, plus two learned rows, one
    per axis: table[0][column] + table[1][row].
  * each block is Gemma's: RMSNorm sandwiches around attention and the MLP,
    q and k RMS-normed per head, v normed per head with no weight, no 1 /
    sqrt(head_dim) on the logits, a GELU-tanh gated MLP, no biases.
  * every linear in E2B / E4B is "clipped": its input clamped to a learned
    [input_min, input_max] and its output to [output_min, output_max], four
    scalars per linear. These are tight (block 0's q, k and v read inputs
    clamped to +-6.4) and they bind, so they are not optional arithmetic.
  * the rotation is 2D: in transformers' lane order, each head's first 32
    lanes turn by the patch's column and the last 32 by its row, each half
    split-half, pairs (i, i + 16), 16 frequencies 1 / 100^(2i / 32). The
    converter moves lanes 16..31 and 32..47 of q and k past each other
    (gemma_rope_lanes) so that the pairs are core's (i, i + 32), the first 16
    turning by the column and the next 16 by the row: a dot product does not
    care what order its lanes are in. q_norm carries sqrt(head_dim) so that
    core's 1 / sqrt(head_dim) leaves the logit as Gemma has it.
  * the pooler: every 3 x 3 cell of patches averaged into one row, cells in
    raster order, then times sqrt(hidden).
  * the projection to the text model: an RMSNorm with no weight, then a
    linear to the text width (1536 on E2B, 2560 on E4B, 512 on
    EmbeddingGemma 2).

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
from .ref_qwen35_vision import (I8_TYPES, act_i8, attend, digest, gelu_tanh, read_ppm,
                                resize_bicubic, write_ppm)

__all__ = ["digest", "read_ppm", "write_ppm"]

# ----------------------------------------------------------- the size ----

def target_size(h, w, patch, budget, pool):
    """transformers' get_aspect_ratio_preserving_size: (height, width) of the
    resized image, both multiples of pool * patch, at most budget * pool^2
    patches."""
    max_patches = budget * pool * pool
    total_px = h * w
    target_px = max_patches * patch * patch
    factor = math.sqrt(target_px / total_px)
    side = pool * patch
    th = int(math.floor(factor * h / side)) * side
    tw = int(math.floor(factor * w / side)) * side
    if th == 0 and tw == 0:
        raise ValueError("a %dx%d image resizes to nothing" % (w, h))
    max_side = (max_patches // (pool * pool)) * side
    if th == 0:
        th = side
        tw = min(int(math.floor(w / h)) * side, max_side)
    elif tw == 0:
        tw = side
        th = min(int(math.floor(h / w)) * side, max_side)
    if th * tw > target_px:
        raise ValueError("a %dx%d image resizes past the budget" % (w, h))
    return th, tw


def grid_for(h, w, cfg, budget=None):
    """(resized height, resized width, pooled grid rows, pooled grid cols)."""
    budget = budget or cfg["max_tokens"]
    H, W = target_size(h, w, cfg["patch"], budget, cfg["pool"])
    f = cfg["patch"] * cfg["pool"]
    return H, W, H // f, W // f


def normalise(rgb):
    """uint8 [H][W][3] -> float32 [H][W][3]: the processor's rescale in
    float64 to float32, then the patch embedder's 2 * (x - 0.5) in float32."""
    x = (rgb.astype(np.float64) * 0.00392156862745098).astype(np.float32)
    return (np.float32(2.0) * (x - np.float32(0.5))).astype(np.float32)


def patchify(img, patch):
    """float32 [H][W][3] -> [N][patch * patch * 3], raster order, each patch
    (row, column, channel)."""
    H, W, C = img.shape
    gh, gw = H // patch, W // patch
    p = img.reshape(gh, patch, gw, patch, C).transpose(0, 2, 1, 3, 4)
    return np.ascontiguousarray(p.reshape(gh * gw, patch * patch * C))


def preprocess(rgb, cfg, budget=None):
    """uint8 [h][w][3] -> (resized uint8, patches [N][768] float32, patch grid
    (ph, pw))."""
    h, w = rgb.shape[:2]
    H, W, _, _ = grid_for(h, w, cfg, budget)
    small = rgb if (H, W) == (h, w) else resize_bicubic(rgb, W, H)
    p = cfg["patch"]
    return small, patchify(normalise(small), p), (H // p, W // p)


# -------------------------------------------------------- the weights ----

def gemma_rope_lanes(head_dim):
    """new lane j = old lane perm[j]: transformers' two split-half rotations
    of head_dim/2 lanes each, (i, i + head_dim/4) by the column and then the
    same in the second half by the row, as core's one split-half rotation of
    pairs (i, i + head_dim/2), the first head_dim/4 by the column and the
    next by the row."""
    q = head_dim // 4
    return (list(range(0, q)) + list(range(2 * q, 3 * q))
            + list(range(q, 2 * q)) + list(range(3 * q, 4 * q)))


LINEARS = ("q", "k", "v", "o", "gate", "up", "down")
HF_LINEAR = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
             "o": "self_attn.o_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj",
             "down": "mlp.down_proj"}
HF_NORM = {"attn_norm": "input_layernorm", "post_attn_norm": "post_attention_layernorm",
           "ffn_norm": "pre_feedforward_layernorm",
           "post_ffn_norm": "post_feedforward_layernorm",
           "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm"}


def hf_prefixes(index):
    """(tower prefix, projection prefix) in a checkpoint's names: the chat
    models nest them under model., EmbeddingGemma 2 does not."""
    for t, e in (("model.vision_tower.", "model.embed_vision."),
                 ("vision_tower.", "embed_vision.")):
        if t + "patch_embedder.input_proj.weight" in index:
            return t, e
    return None, None


def hf_config(cfg, max_tokens=None):
    vc = cfg["vision_config"]
    tc = cfg.get("text_config", cfg)
    rp = vc.get("rope_parameters") or {}
    hd = vc.get("head_dim") or vc["hidden_size"] // vc["num_attention_heads"]
    if vc.get("standardize"):
        raise SystemExit("gemma4 vision: a standardized tower (std_bias, std_scale) "
                         "is not converted yet")
    if vc.get("num_key_value_heads", vc["num_attention_heads"]) != vc["num_attention_heads"]:
        raise SystemExit("gemma4 vision: grouped kv heads in the tower")
    if vc.get("hidden_activation") != "gelu_pytorch_tanh":
        raise SystemExit("gemma4 vision: hidden_activation %r" % vc.get("hidden_activation"))
    return dict(n_layers=int(vc["num_hidden_layers"]), hidden=int(vc["hidden_size"]),
                n_heads=int(vc["num_attention_heads"]), head_dim=int(hd),
                intermediate=int(vc["intermediate_size"]), patch=int(vc["patch_size"]),
                pool=int(vc["pooling_kernel_size"]), pos_size=int(vc["position_embedding_size"]),
                eps=float(vc.get("rms_norm_eps", 1e-6)),
                rope_theta=float(rp.get("rope_theta", 100.0)),
                clipped=bool(vc.get("use_clipped_linears")),
                out_hidden=int(tc["hidden_size"]),
                max_tokens=int(max_tokens or vc.get("default_output_length", 280)))


class HfVision:
    """The bf16 checkpoint's tower in float64, under the engine's names and in
    the engine's lane order: what the converter writes, before quantisation."""

    def __init__(self, path, max_tokens=None, st=None):
        from .convert import Safetensors
        self.path = os.path.abspath(path)
        self.st = st or Safetensors(path)
        self.cfg = hf_config(json.load(open(os.path.join(path, "config.json"))), max_tokens)
        self.T, self.E = hf_prefixes(self.st.index)
        if self.T is None:
            raise SystemExit("%s: no Gemma 4 vision tower in this checkpoint" % path)
        self.source = "bf16 checkpoint"
        self.types = {}
        self._cache = {}

    def _t(self, name):
        shape = self.st.shape(name)
        n = int(np.prod(shape)) if shape else 1
        return self.st.rows(name, 0, 1, cols=n).reshape(shape).astype(np.float64)

    def has(self, name):
        if name.endswith("_clip"):
            return self.cfg["clipped"]
        return True

    def mat(self, name):
        a = self.get(name)
        return Mat(a.shape[0], a.shape[1], lambda r0, r1, a=a: a[r0:r1])

    def vec(self, name):
        return self.get(name).reshape(-1)

    def get(self, name):
        if name not in self._cache:
            self._cache[name] = self.array(name)
        return self._cache[name]

    def array(self, name):
        """One tensor under the engine's name, transformed as the converter
        writes it (convert.add_gemma4_vision reads it from here), uncached."""
        c = self.cfg
        if name == "v.patch":
            return self._t(self.T + "patch_embedder.input_proj.weight")
        if name == "v.pos":
            t = self._t(self.T + "patch_embedder.position_embedding_table")
            return t.reshape(-1, t.shape[-1])
        if name == "v.proj":
            return self._t(self.E + "embedding_projection.weight")
        _, l, leaf = name.split(".")
        b = self.T + "encoder.layers.%d." % int(l[1:])
        hd, nh = c["head_dim"], c["n_heads"]
        perm = np.asarray(gemma_rope_lanes(hd))
        if leaf.endswith("_clip"):
            p = b + HF_LINEAR[leaf[:-5]] + "."
            return np.array([self._t(p + k).reshape(()) for k in
                             ("input_min", "input_max", "output_min", "output_max")])
        if leaf in LINEARS:
            w = self._t(b + HF_LINEAR[leaf] + ".linear.weight")
            if leaf in ("q", "k"):
                w = w.reshape(nh, hd, -1)[:, perm].reshape(nh * hd, -1)
            return w
        w = self._t(b + HF_NORM[leaf] + ".weight")
        if leaf in ("q_norm", "k_norm"):
            w = w[perm]
        if leaf == "q_norm":
            w = w * math.sqrt(hd)
        return w


def pnf_config(pr):
    return dict(n_layers=pr["v.n_layers"], hidden=pr["v.hidden"], n_heads=pr["v.n_heads"],
                head_dim=pr["v.hidden"] // pr["v.n_heads"], intermediate=pr["v.intermediate"],
                patch=pr["v.patch"], pool=pr["v.pool"], pos_size=pr["v.pos_size"],
                eps=pr["v.eps"], rope_theta=pr["v.rope_theta"], out_hidden=pr["v.out_hidden"],
                max_tokens=pr["v.max_tokens"], clipped=None)


class PnfVision:
    """The .pnf's own v.* tensors, dequantised to float64: what the engine
    holds."""

    def __init__(self, path):
        self.p = pnf.Pnf(path)
        if "v.n_layers" not in self.p.params:
            raise SystemExit("%s: no vision tower in this file" % path)
        self.path = os.path.abspath(path)
        self.cfg = pnf_config(self.p.params)
        self.cfg["clipped"] = "v.l0.q_clip" in self.p.by_name
        self.source = "the .pnf"
        self.types = {d.name: d.type for d in self.p.tensors if d.name.startswith("v.")}
        self._cache = {}

    def has(self, name):
        return name in self.p.by_name

    def get(self, name):
        if name not in self._cache:
            d = self.p.by_name[name]
            a = quant.dequantize_rows(self.p.raw(d), d.type, d.rows, d.cols)
            self._cache[name] = a.astype(np.float64)
        return self._cache[name]

    def mat(self, name):
        a = self.get(name)
        return Mat(a.shape[0], a.shape[1], lambda r0, r1, a=a: a[r0:r1])

    def vec(self, name):
        return self.get(name).reshape(-1)


# ---------------------------------------------------------- the tower ----

def rope_2d(ph, pw, head_dim, theta):
    """cos, sin [N][head_dim/2] for core's pair i (lane i with lane
    i + head_dim/2): the first head_dim/4 pairs turn by the patch's column,
    the rest by its row, raster order. The angle in float32 as transformers
    has it; its cosine and sine in double, then float32, as the engine's
    table holds them."""
    q = head_dim // 4
    inv = (1.0 / (theta ** (np.arange(0, head_dim // 2, 2, dtype=np.float64)
                            / (head_dim // 2)))).astype(np.float32)
    i = np.arange(ph * pw)
    row, col = i // pw, i % pw
    ang = np.empty((ph * pw, 2 * q), np.float32)
    ang[:, :q] = col[:, None].astype(np.float32) * inv[None, :]
    ang[:, q:] = row[:, None].astype(np.float32) * inv[None, :]
    a64 = ang.astype(np.float64)
    return (np.cos(a64).astype(np.float32).astype(np.float64),
            np.sin(a64).astype(np.float32).astype(np.float64))


def rot(x, cos, sin):
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    co, si = cos[:, None, :], sin[:, None, :]
    return np.concatenate([a * co - b * si, b * co + a * si], axis=-1)


def rmsnorm(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def pool_rows(x, ph, pw, k):
    """[ph*pw][H] raster -> [(ph/k)*(pw/k)][H]: each k x k cell's mean, cells
    in raster order."""
    H = x.shape[1]
    g = x.reshape(ph // k, k, pw // k, k, H)
    return g.mean(axis=(1, 3)).reshape(-1, H)


class Tower:
    def __init__(self, W, kv_f16=False, act8=False):
        self.W, self.cfg = W, W.cfg
        self.kv_f16, self.act8 = kv_f16, act8
        self._mats = {}

    def lin(self, name, x):
        if name not in self._mats:
            self._mats[name] = self.W.mat(name)
        M = self._mats[name]
        ty = self.W.types.get(name)
        blk = pnf.QK_K if ty in (pnf.Q4_K, pnf.Q6_K) else pnf.QK
        if self.act8 and ty in I8_TYPES and M.cols % blk == 0:
            x = act_i8(x)
        return linear(M, x)

    def clipped(self, name, x):
        """A clipped linear: the input clamped, the matmul, the output
        clamped. A plain linear in a tower without the clips."""
        if not self.W.has(name + "_clip"):
            return self.lin(name, x)
        lo, hi, olo, ohi = self.W.vec(name + "_clip")
        return np.clip(self.lin(name, np.clip(x, lo, hi)), olo, ohi)

    def forward(self, patches, ph, pw, stages=None):
        """patches [N][3 p p] float32, raster order; (ph, pw) the patch grid
        -> [N / pool^2][out_hidden]."""
        c = self.cfg
        H, nh, hd, eps = c["hidden"], c["n_heads"], c["head_dim"], c["eps"]
        st = stages if stages is not None else {}
        N = ph * pw
        x = self.lin("v.patch", patches.astype(np.float64))
        pos = self.W.get("v.pos").reshape(2, -1, H)
        i = np.arange(N)
        x = x + pos[0][i % pw] + pos[1][i // pw]
        st["embed"] = x.copy()
        cos, sin = rope_2d(ph, pw, hd, c["rope_theta"])
        for l in range(c["n_layers"]):
            p = "v.l%d." % l
            h = rmsnorm(x, self.W.vec(p + "attn_norm"), eps)
            q = self.clipped(p + "q", h).reshape(N, nh, hd)
            k = self.clipped(p + "k", h).reshape(N, nh, hd)
            v = self.clipped(p + "v", h).reshape(N, nh, hd)
            q = rmsnorm(q, self.W.vec(p + "q_norm"), eps)
            k = rmsnorm(k, self.W.vec(p + "k_norm"), eps)
            v = rmsnorm(v, 1.0, eps)
            q, k = rot(q, cos, sin), rot(k, cos, sin)
            if self.kv_f16:
                k = k.astype(np.float32).astype(np.float16).astype(np.float64)
                v = v.astype(np.float32).astype(np.float16).astype(np.float64)
            a = attend(q, k, v, 1.0 / math.sqrt(hd))
            x = x + rmsnorm(self.clipped(p + "o", a), self.W.vec(p + "post_attn_norm"), eps)
            h = rmsnorm(x, self.W.vec(p + "ffn_norm"), eps)
            m = gelu_tanh(self.clipped(p + "gate", h)) * self.clipped(p + "up", h)
            x = x + rmsnorm(self.clipped(p + "down", m), self.W.vec(p + "post_ffn_norm"), eps)
            st["block%d" % l] = x.copy()
        k = c["pool"]
        pooled = pool_rows(x, ph, pw, k) * math.sqrt(H)
        st["pooled"] = pooled.copy()
        out = self.lin("v.proj", rmsnorm(pooled, 1.0, eps))
        st["merged"] = out
        return out


def encode(W, rgb, budget=None, kv_f16=False, act8=False, stages=None):
    small, patches, (ph, pw) = preprocess(rgb, W.cfg, budget)
    st = stages if stages is not None else {}
    st["pixels"] = small
    st["patches"] = patches
    k = W.cfg["pool"]
    return Tower(W, kv_f16, act8).forward(patches, ph, pw, st), (ph // k, pw // k)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="pinfer-tools vision-ref")
    ap.add_argument("model", help="a .pnf with a vision tower")
    ap.add_argument("image", help="a binary PPM")
    ap.add_argument("--hf-dir", default=None, help="run from the bf16 checkpoint instead")
    ap.add_argument("--budget", type=int, default=None, help="image tokens (default: the file's)")
    ap.add_argument("--engine", action="store_true",
                    help="emulate the engine: fp16 K/V and int8 activations")
    ap.add_argument("--save", default=None, help="write the rows as .npy")
    a = ap.parse_args(argv)
    W = PnfVision(a.model)
    if a.hf_dir:
        W = HfVision(a.hf_dir, W.cfg["max_tokens"])
    rgb = read_ppm(a.image)
    out, (gh, gw) = encode(W, rgb, a.budget, a.engine, a.engine)
    print("%s: %dx%d -> grid %dx%d, %d image tokens, from %s"
          % (a.image, rgb.shape[1], rgb.shape[0], gw, gh, out.shape[0], W.source))
    print("  row 0: %s" % " ".join("%.5f" % v for v in out[0, :6]))
    if a.save:
        np.save(a.save, out.astype(np.float32))


if __name__ == "__main__":
    main()
