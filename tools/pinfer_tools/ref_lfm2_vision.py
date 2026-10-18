"""The numpy reference for LFM2.5-VL's vision tower: pixels in, the rows the
text model reads between <|image_start|> and <|image_end|> out.

    pinfer-tools vision-ref model.pnf image.ppm [--budget 256] [--save out.npy]
    pinfer-tools vision-ref model.pnf image.ppm --hf-dir dl/LFM2.5-VL-1.6B

LFM2.5-VL is an LFM2.5 text model behind a SigLIP2 NaFlex tower (the 86M
base on the 450M, the 400M so400m on the 1.6B and 3B) and a two-layer
projector. The tower is the pre-norm block Qwen3.5's is (LayerNorm, biases,
GELU-tanh MLP) with no rotation inside the attention, so the reference is
ref_qwen35_vision's stack and merger with two ends of its own:

  * the position embedding is a learned 16 x 16 table resampled to the patch
    grid by torch's antialiased bilinear interpolate (align_corners off), a
    separable pass along the width and then the height, in float32
    (`pos_embed` below spells out torch's weights);
  * the merger is the projector behind SigLIP's post_layernorm: each 2 x 2
    group of patches read as one row (transformers' pixel_unshuffle, which
    concatenates a group's four in raster order) through fc1, GELU (erf) and
    fc2, with biases. Qwen3.5's merger is the same shape - LayerNorm per
    patch, four rows as one, a GELU MLP - so the converter files the
    post-layernorm and the projector under the merger's names.

The patches are laid out merge-block major, as Qwen3.5's are, so the merger
reads four consecutive rows. SigLIP's attention has no positions in it - the
only thing that knows where a patch is, is the position row added to it - so
the order of the rows is free, and this one makes the merger a reshape.
transformers flattens a patch as (row, column, channel); the converter
permutes the patch embedding's columns to Qwen's (channel, row, column), so
the patches are cut the same way too. Both are exact permutations.

The preprocessing is the engine's, defined here (core/resize.c and
arch/lfm2_vision.c hold to it), and follows transformers'
Lfm2VlImageProcessor except for the filter's rounding:

  * one image is resized to `smart_resize`'s grid: Qwen's rule (both sides
    rounded to a multiple of patch x 2 = 32, shrunk to the token budget or
    grown to the minimum) with each side at least one cell;
  * an image past twice the budget's pixels is instead cut into a grid of
    512 x 512 tiles - the grid of 2 to max_tiles tiles whose aspect is
    nearest the image's - plus the whole image resized as above (the
    thumbnail), each tile and the thumbnail its own pass through the tower.
    Each tile's rows follow its <|img_row_R_col_C|> token and the thumbnail's
    follow <|img_thumbnail|>; the engine's run of rows holds those tokens'
    embedding rows too, so the text half sees one run per image;
  * the filter is the checkpoint's (processor_config.json's resample:
    bilinear on the 450M and 1.6B, bicubic on the 3B), as Pillow computes
    it (ref_qwen35_vision.resize). transformers resizes with torchvision's
    uint8 antialiased kernel, the same filter with 16-bit weights, so its
    bytes differ from Pillow's by one level now and then
    (tests/visionenc.py measures it).

The engine's budget (v.max_tokens, --image-tokens) is the most tokens one
image takes, tiles and markers and thumbnail together: a budget under three
tiles' worth never tiles and resizes the image to at most that many tokens,
and a budget of (n + 1) tiles' worth allows n tiles beside a thumbnail of
the checkpoint's 256 (`layout`). The checkpoint's own processor is the
budget 256 x 11 = 2816 (max_tiles 10).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from . import pnf, quant
from .ref_llama import Mat
from .ref_qwen35_vision import (Tower as QTower, layernorm, patchify, py_round,  # noqa: F401
                                read_ppm, resize, write_ppm, normalise)

HF = "model.vision_tower.vision_model."
PROJ = "model.multi_modal_projector."
FILTER = {2: "bilinear", 3: "bicubic"}          # PIL's resample numbers

# transformers' sorted(set(...), key=w*h) of the 2..10-tile grids, in the
# order CPython iterates that set: ties between grids equally near the
# image's aspect go to the later one when the image is large enough (see
# closest_grid), so the order is part of the rule. A smaller budget takes
# this list filtered to its tile count, which is the engine's rule there
# (transformers would iterate a smaller set, in an order of its own).
GRIDS = [(1, 2), (2, 1), (3, 1), (1, 3), (2, 2), (4, 1), (1, 4), (5, 1), (1, 5), (1, 6),
         (6, 1), (3, 2), (2, 3), (7, 1), (1, 7), (4, 2), (2, 4), (1, 8), (8, 1), (1, 9),
         (3, 3), (9, 1), (2, 5), (5, 2), (10, 1), (1, 10)]


# ------------------------------------------------------------- layout ----

def round_by_factor(n, f):
    return py_round(n, f) * f


def smart_resize(h, w, f, min_px, max_px):
    """Lfm2VlImageProcessor.smart_resize: (height, width), both multiples of f."""
    hb = max(f, round_by_factor(h, f))
    wb = max(f, round_by_factor(w, f))
    if hb * wb > max_px:
        beta = math.sqrt((h * w) / max_px)
        hb = max(f, math.floor(h / beta / f) * f)
        wb = max(f, math.floor(w / beta / f) * f)
    elif hb * wb < min_px:
        beta = math.sqrt(min_px / (h * w))
        hb = math.ceil(h * beta / f) * f
        wb = math.ceil(w * beta / f) * f
    return hb, wb


def closest_grid(aspect, grids, w, h, tile):
    """find_closest_aspect_ratio: (cols, rows)."""
    best_diff, best = float("inf"), (1, 1)
    area = w * h
    for g in grids:
        diff = abs(aspect - g[0] / g[1])
        if diff < best_diff:
            best_diff, best = diff, g
        elif diff == best_diff and area > 0.5 * tile * tile * g[0] * g[1]:
            best = g
    return best


def layout(h, w, cfg, budget=None):
    """What an h x w image becomes under `budget` tokens (the file's when
    None): {"tiles": (cols, rows) or None, "canvas": (W, H) the tiles are cut
    from, "thumb": (W, H) of the single image or the thumbnail, "tokens": the
    run's length, markers included}."""
    B = budget or cfg["max_tokens"]
    p, m, tile = cfg["patch"], cfg["merge"], cfg["tile"]
    f, cell = p * m, (p * m) ** 2
    tile_tokens = (tile // f) ** 2
    # no crop takes more than the checkpoint's max_image_tokens, the most it
    # was trained on; a larger budget buys tiles
    one = min(B, cfg["thumb_tokens"])
    th, tw = smart_resize(h, w, f, cfg["min_tokens"] * cell, one * cell)
    max_tiles = min(cfg["max_tiles"], B // tile_tokens - 1)
    hb, wb = max(p, round_by_factor(h, f)), max(p, round_by_factor(w, f))
    if max_tiles >= cfg["min_tiles"] and hb * wb > cfg["thumb_tokens"] * cell * cfg["large"]:
        grids = [g for g in GRIDS if cfg["min_tiles"] <= g[0] * g[1] <= max_tiles]
        cols, rows = closest_grid(w / h, grids, w, h, tile)
        n = cols * rows * (tile_tokens + 1) + 1 + (th // f) * (tw // f)
        return dict(tiles=(cols, rows), canvas=(cols * tile, rows * tile), thumb=(tw, th),
                    tokens=n)
    return dict(tiles=None, canvas=None, thumb=(tw, th), tokens=(th // f) * (tw // f))


def crops(rgb, cfg, budget=None):
    """uint8 [h][w][3] -> (layout, [uint8 crop, ...]): the tiles in raster
    order and then the thumbnail, or the one resized image."""
    h, w = rgb.shape[:2]
    L = layout(h, w, cfg, budget)
    filt = cfg["filter"]
    out = []
    if L["tiles"]:
        cols, rows = L["tiles"]
        canvas = resize(rgb, L["canvas"][0], L["canvas"][1], filt)
        t = cfg["tile"]
        out = [np.ascontiguousarray(canvas[r * t:(r + 1) * t, c * t:(c + 1) * t])
               for r in range(rows) for c in range(cols)]
    out.append(resize(rgb, L["thumb"][0], L["thumb"][1], filt))
    return L, out


def digest(images):
    """FNV-1a 64 over each crop's width, height and bytes in turn: for one
    image, ref_qwen35_vision.digest (pn_image_digest) exactly."""
    x = 0xcbf29ce484222325
    for rgb in images:
        h, w = rgb.shape[:2]
        data = np.array([w, h], "<u4").tobytes() + np.ascontiguousarray(rgb, np.uint8).tobytes()
        for b in data:
            x = ((x ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return x


def markers(L, cfg):
    """The token ids inside the run, by position in it: {index: id}."""
    if not L["tiles"]:
        return {}
    cols, rows = L["tiles"]
    tt = (cfg["tile"] // (cfg["patch"] * cfg["merge"])) ** 2
    at, out = 0, {}
    for r in range(rows):
        for c in range(cols):
            out[at] = cfg["tile0"] + r * cfg["tile_side"] + c
            at += tt + 1
    out[at] = cfg["thumb_id"]
    return out


# --------------------------------------------------------- the weights ----

def yxc_to_cyx(w, p):
    """[hidden][p * p * 3] in (row, column, channel) -> (channel, row, column)."""
    return w.reshape(w.shape[0], p, p, 3).transpose(0, 3, 1, 2).reshape(w.shape[0], -1)


def hf_config(cfg, pp=None):
    vc = cfg["vision_config"]
    if cfg.get("projector_use_layernorm"):
        raise SystemExit("lfm2_vl: a projector LayerNorm (projector_use_layernorm) is not "
                         "supported")
    if vc.get("hidden_act") != "gelu_pytorch_tanh" or cfg.get("projector_hidden_act") != "gelu":
        raise SystemExit("lfm2_vl: activations %s / %s" % (vc.get("hidden_act"),
                                                           cfg.get("projector_hidden_act")))
    side = int(round(math.sqrt(int(vc["num_patches"]))))
    pp = pp or {}
    return dict(n_layers=int(vc["num_hidden_layers"]), hidden=int(vc["hidden_size"]),
                n_heads=int(vc["num_attention_heads"]), intermediate=int(vc["intermediate_size"]),
                patch=int(vc["patch_size"]), merge=int(cfg["downsample_factor"]),
                proj_hidden=int(cfg["projector_hidden_size"]),
                out_hidden=int(cfg["text_config"]["hidden_size"]), pos_side=side,
                eps=float(vc.get("layer_norm_eps", 1e-6)), act="gelu_pytorch_tanh",
                tile=int(cfg["tile_size"]), min_tiles=int(cfg["min_tiles"]),
                max_tiles=int(cfg["max_tiles"]) if cfg.get("do_image_splitting", True) else 0,
                thumb_tokens=int(cfg["max_image_tokens"]),
                min_tokens=int(cfg["min_image_tokens"]),
                large=float(cfg["max_pixels_tolerance"]),
                filter=FILTER[int(pp.get("resample", 3))],
                mean=pp.get("image_mean", [0.5] * 3), std=pp.get("image_std", [0.5] * 3))


def tokens_of(cfg, tok_json):
    """The image tokens' ids, from tokenizer.json: the pad, the run's two
    ends, the thumbnail's marker and the first tile marker, whose 100 form a
    10 x 10 raster (checked)."""
    ids = {a["content"]: a["id"] for a in tok_json.get("added_tokens", [])}
    ids.update({k: v for k, v in tok_json["model"]["vocab"].items() if k not in ids})
    t0 = ids["<|img_row_1_col_1|>"]
    for r in range(10):
        for c in range(10):
            if ids.get("<|img_row_%d_col_%d|>" % (r + 1, c + 1)) != t0 + 10 * r + c:
                raise SystemExit("lfm2_vl: the tile markers are not a 10 x 10 raster of ids")
    return dict(pad=ids["<image>"], start=ids["<|image_start|>"], end=ids["<|image_end|>"],
                thumb_id=ids["<|img_thumbnail|>"], tile0=t0, tile_side=10)


class HfVision:
    """The bf16 checkpoint's tower and projector, in float64, under the
    engine's names (the patch embedding already permuted)."""

    def __init__(self, path, max_tokens=None):
        from .convert import Safetensors
        self.path = os.path.abspath(path)
        self.st = Safetensors(path)
        cfg = json.load(open(os.path.join(path, "config.json")))
        pp = json.load(open(os.path.join(path, "processor_config.json")))["image_processor"]
        self.cfg = hf_config(cfg, pp)
        self.cfg.update(tokens_of(self.cfg, json.load(open(os.path.join(path, "tokenizer.json")))))
        self.cfg["max_tokens"] = max_tokens or self.cfg["thumb_tokens"]
        self.source = "bf16 checkpoint"
        self.types = {}

    def _t(self, name):
        shape = self.st.shape(name)
        n = int(np.prod(shape))
        return self.st.rows(name, 0, 1, cols=n).reshape(shape).astype(np.float64)

    def get(self, name):
        """One engine tensor, transformed, unpadded."""
        if name == "v.patch":
            return yxc_to_cyx(self._t(HF + "embeddings.patch_embedding.weight"), self.cfg["patch"])
        table = {"v.patch_b": HF + "embeddings.patch_embedding.bias",
                 "v.pos": HF + "embeddings.position_embedding.weight",
                 "v.merge_ln": HF + "post_layernorm.weight", "v.merge_ln_b": HF + "post_layernorm.bias",
                 "v.merge_fc1": PROJ + "linear_1.weight", "v.merge_fc1_b": PROJ + "linear_1.bias",
                 "v.merge_fc2": PROJ + "linear_2.weight", "v.merge_fc2_b": PROJ + "linear_2.bias"}
        if name in table:
            return self._t(table[name])
        _, l, leaf = name.split(".")
        b = HF + "encoder.layers.%d." % int(l[1:])
        leafs = {"ln1": "layer_norm1.weight", "ln1_b": "layer_norm1.bias",
                 "ln2": "layer_norm2.weight", "ln2_b": "layer_norm2.bias",
                 "q": "self_attn.q_proj.weight", "q_b": "self_attn.q_proj.bias",
                 "k": "self_attn.k_proj.weight", "k_b": "self_attn.k_proj.bias",
                 "v": "self_attn.v_proj.weight", "v_b": "self_attn.v_proj.bias",
                 "o": "self_attn.out_proj.weight", "o_b": "self_attn.out_proj.bias",
                 "fc1": "mlp.fc1.weight", "fc1_b": "mlp.fc1.bias",
                 "fc2": "mlp.fc2.weight", "fc2_b": "mlp.fc2.bias"}
        return self._t(b + leafs[leaf])

    def mat(self, name):
        a = self.get(name)
        return Mat(a.shape[0], a.shape[1], lambda r0, r1, a=a: a[r0:r1])

    def vec(self, name):
        return self.get(name).reshape(-1)


def pnf_config(pr):
    return dict(n_layers=pr["v.n_layers"], hidden=pr["v.hidden"], n_heads=pr["v.n_heads"],
                intermediate=pr["v.intermediate"], patch=pr["v.patch"], merge=pr["v.merge"],
                out_hidden=pr["v.out_hidden"], pos_side=pr["v.pos_side"], eps=pr["v.eps"],
                act="gelu_pytorch_tanh", tile=pr["v.tile"], min_tiles=pr["v.min_tiles"],
                max_tiles=pr["v.max_tiles"], thumb_tokens=pr["v.thumb_tokens"],
                min_tokens=pr["v.min_tokens"], max_tokens=pr["v.max_tokens"],
                large=pr["v.large"], filter="bilinear" if pr["v.filter"] == 1 else "bicubic",
                mean=[pr["v.mean%d" % i] for i in range(3)],
                std=[pr["v.std%d" % i] for i in range(3)],
                pad=pr["image.pad"], start=pr["image.start"], end=pr["image.end"],
                thumb_id=pr["image.thumb"], tile0=pr["image.tile"], tile_side=pr["image.tile_side"])


class PnfVision:
    """The .pnf's own v.* tensors, dequantised to float64: what the engine
    holds. The token table too, for the markers' rows."""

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

    def embed_rows(self, ids):
        """The token table's rows for ids, as the engine's lookup gives them."""
        d = self.p.by_name["embedding"]
        rb = pnf.row_bytes(d.type, d.cols)
        raw = self.p.raw(d)
        return np.stack([quant.dequantize_rows(raw[i * rb:(i + 1) * rb], d.type, 1, d.cols)[0]
                         for i in ids]).astype(np.float64)


# ---------------------------------------------------------- the tower ----

def aa_weights(n_in, n_out):
    """torch's antialiased linear interpolation (align_corners off) along one
    axis as a [n_out][n_in] float32 matrix, computed as
    _compute_indices_min_size_weights_aa does in float32: scale in / out, a
    triangle of half-width max(scale, 1), each output's taps normalised."""
    f32 = np.float32
    scale = f32(n_in) / f32(n_out)
    support = scale if scale >= 1 else f32(1)
    inv = f32(1) / scale if scale >= 1 else f32(1)
    W = np.zeros((n_out, n_in), np.float32)
    for i in range(n_out):
        center = scale * (f32(i) + f32(0.5))
        lo = max(int(center - support + f32(0.5)), 0)
        hi = min(int(center + support + f32(0.5)), n_in)
        w = np.zeros(hi - lo, np.float32)
        for j in range(hi - lo):
            x = abs((f32(j + lo) - center + f32(0.5)) * inv)
            w[j] = f32(1) - x if x < 1 else f32(0)
        tot = np.float32(0)
        for v in w:
            tot = f32(tot + v)
        if tot != 0:
            w = (w / tot).astype(np.float32)
        W[i, lo:hi] = w
    return W


def pos_grid(table, side, ph, pw):
    """The [side*side][hidden] table at a ph x pw patch grid, [ph][pw][hidden]:
    along the width first, then the height, a pass skipped when its size is
    the table's, each a float32 weighted sum in tap order."""
    t = table.reshape(side, side, -1).astype(np.float32)

    def apass(x, W, axis):
        x = np.moveaxis(x, axis, 0)
        out = np.zeros((W.shape[0],) + x.shape[1:], np.float32)
        for i in range(W.shape[0]):
            nz = np.nonzero(W[i])[0]
            acc = x[nz[0]] * W[i, nz[0]]
            for j in nz[1:]:
                acc = (acc + x[j] * W[i, j]).astype(np.float32)
            out[i] = acc
        return np.moveaxis(out, 0, axis)

    if pw != side:
        t = apass(t, aa_weights(side, pw), 1)
    if ph != side:
        t = apass(t, aa_weights(side, ph), 0)
    return t


def merge_order(ph, pw, merge):
    """(row, column) of each patch in merge-block order."""
    i = np.arange(ph * pw)
    bw = pw // merge
    row = (i // (merge * merge * bw)) * merge + (i // merge) % merge
    col = ((i // (merge * merge)) % bw) * merge + i % merge
    return row, col


class Tower(QTower):
    """One crop through the tower and the projector: Qwen3.5's stack and
    merger (ref_qwen35_vision.Tower) with SigLIP2's position rows and no
    rotation."""

    def forward(self, patches, gh, gw, stages=None):
        c = self.cfg
        H = c["hidden"]
        st = stages if stages is not None else {}
        x = self.lin("v.patch", patches.astype(np.float64))
        row, col = merge_order(gh, gw, c["merge"])
        pos = pos_grid(self.W.vec("v.pos").reshape(-1, H), c["pos_side"], gh, gw)
        x = x + pos[row, col].astype(np.float64)
        st["embed"] = x.copy()
        x = self.blocks(x, None, st)
        return self.merge(x, st)


def preprocess(rgb, cfg, budget=None):
    """(layout, [(uint8 crop, patches [N][3*p*p] float32, (ph, pw))])."""
    L, cs = crops(rgb, cfg, budget)
    p, m = cfg["patch"], cfg["merge"]
    return L, [(s, patchify(normalise(s, cfg["mean"], cfg["std"]), p, m),
                (s.shape[0] // p, s.shape[1] // p)) for s in cs]


def encode(W, rgb, budget=None, kv_f16=False, act8=False, stages=None, embed_rows=None):
    """The run of rows for one image: each crop's projected rows, with the
    markers' token rows before each tile's and the thumbnail's when tiled
    (embed_rows(ids) gives them; W.embed_rows by default). Stages are the
    first crop's, and "pixels"/"patches" of it."""
    L, parts = preprocess(rgb, W.cfg, budget)
    st = stages if stages is not None else {}
    st["pixels"], st["patches"] = parts[0][0], parts[0][1]
    st["layout"], st["crops"] = L, [p[0] for p in parts]
    T = Tower(W, kv_f16, act8)
    rows = []
    mk = markers(L, W.cfg)
    er = embed_rows or getattr(W, "embed_rows", None)
    for i, (s, patches, (ph, pw)) in enumerate(parts):
        if L["tiles"]:
            if er is None:
                raise SystemExit("a tiled image needs the token table for its markers")
            at = sum(len(r) for r in rows)
            rows.append(er([mk[at]]))
        rows.append(T.forward(patches, ph, pw, st if i == 0 else {}))
    out = np.concatenate(rows, 0)
    st["merged_all"] = out
    return out, L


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
    W = P = PnfVision(a.model)
    if a.hf_dir:
        W = HfVision(a.hf_dir, P.cfg["max_tokens"])
    rgb = read_ppm(a.image)
    out, L = encode(W, rgb, a.budget, a.engine, a.engine, embed_rows=P.embed_rows)
    print("%s: %dx%d -> %s, %d rows in the run, from %s"
          % (a.image, rgb.shape[1], rgb.shape[0],
             "%dx%d tiles + thumbnail %dx%d" % (L["tiles"] + L["thumb"]) if L["tiles"]
             else "%dx%d" % L["thumb"], out.shape[0], W.source))
    print("  row 0: %s" % " ".join("%.5f" % v for v in out[0, :6]))
    if a.save:
        np.save(a.save, out.astype(np.float32))


if __name__ == "__main__":
    main()
