#!/usr/bin/env python3
"""The f32 reference a vision encoder's quant ladder is measured against.

    python3 tests/visionsample.py sample SET --hf-dir DIR [--pixels hf|pinfer]
    python3 tests/visionsample.py greedy SET --hf-dir DIR [--pixels hf|pinfer]
    python3 tests/visionsample.py teacher SET samples.jsonl --hf-dir DIR --out nll.jsonl
                                         [--fake-quant q8_0|q6_k|q4_k]
    python3 tests/visionsample.py teacher SET samples.jsonl --pnf M.pnf --out nll.jsonl
    python3 tests/visionsample.py greedy SET --pnf M.pnf --out answers.jsonl
    python3 tests/visionsample.py score  SET answers.jsonl [--ref ref.jsonl]
    python3 tests/visionsample.py nll    a.jsonl b.jsonl

SET is the directory tests/visionset.py built: set.jsonl and img/*.ppm.
The checkpoint is Qwen3.5, North-Micro-Vision, Gemma 4 (E2B, E4B),
LFM2.5-VL or LFM3-VL: --hf-dir's config.json says which, and with it the
processor, the pixels' layout, the template's image placeholder and the stop
tokens (Model, make_pixels). North's pixels are Qwen's, and so is its budget.
Qwen3.5's budget is --max-pixels, Gemma 4's, LFM2.5-VL's and LFM3-VL's
--max-tokens (LFM2.5-VL's in the engine's sense, tiles and thumbnail
together: ref_lfm2_vision.layout). LFM3-VL's model and processor are the
checkpoint's own Python, which needs a transformers that can import it
(5.21 can, 5.17 cannot).

`sample` has transformers' model in float32 on the GPU (TF32 off) answer
each image's open prompt by pure sampling - temperature 1, top_p 1, top_k 0,
up to 256 tokens, through the checkpoint's chat template with thinking off,
the engine's default (the 4B's and 9B's templates default to on) - with a
seed fixed per image and prompt. Over the model's own
samples a build's nll above f32's estimates KL(f32 || build), as README's
"Gemma 4 E2B, measured on what it is for" did for text; here every answer is
conditioned on its image, and the t is over images, not tokens. Each line
keeps the answer's token ids (the scored sequence, <|im_end|> included when
the model stopped), so an engine scores exactly these tokens and never a
re-tokenisation of them, and transformers' own per-token nll of them, which
is what pinfer's f32 build should reproduce before any build is compared.

`greedy` asks every checkable question with "Answer the question using a
single word or phrase." appended, greedily, and scores the answers: the
f32 model's accuracy per category, and the reference that `score --ref`
counts changed answers against (right under f32, wrong under the build).

With --pnf in place of --hf-dir, `teacher` and `greedy` run a pinfer build
instead, one process per answer through the CLI a user has: the template's
own rendering, the engine's resize and encoder, `logits --reply` for the
teacher-forced nll and `run --temp 0` for the answers (repeat and presence
penalties off and no drafting, as transformers' greedy has them).
--image-tokens is the engine's budget; each line records the prompt's token
count, which the image's grid decides.

The pixels are an argument, not a side effect. Both commands take a function
from a decoded image (uint8 [h][w][3]) to (pixel_values [N][3*2*16*16]
float32, image_grid_thw [[1, gh, gw]]), in transformers' layout:

  --pixels hf      transformers' PIL image processor at --max-pixels (and the
                   checkpoint's own min_pixels). The provisional reference.
  --pixels pinfer  the engine's own preprocessing as its Python reference
                   defines it (--pinfer-module, default
                   pinfer_tools.ref_qwen35_vision: preprocess(), normalise(),
                   patchify()) at --max-pixels / 1024 image tokens.

The reference answers have to be sampled from the pixels pinfer will see, so
the final reference is `--pixels pinfer`; each output line records the
resized image's size and FNV-1a digest (pn_vision_encode's prefix-cache key)
so a run can be checked against the engine pixel for pixel.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import re
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from visionset import norm  # noqa: E402 - the one normalization, shared with the set's builder

SUFFIX = "\nAnswer the question using a single word or phrase."
SEED = 20261014
MAX_NEW = 256
MAX_NEW_GREEDY = 32


# ----------------------------------------------------------------- set ----

def load_set(d):
    return [json.loads(l) for l in open(os.path.join(d, "set.jsonl"), encoding="utf-8") if l.strip()]


def read_ppm(path):
    """Binary PPM (P6, maxval 255) -> uint8 [h][w][3], as the engine reads it."""
    data = open(path, "rb").read()
    m = re.match(rb"P6\s+(?:#[^\n]*\n\s*)*(\d+)\s+(\d+)\s+(\d+)\s", data)
    if not m or int(m.group(3)) != 255:
        raise SystemExit("%s: not a binary PPM at maxval 255" % path)
    w, h = int(m.group(1)), int(m.group(2))
    return np.frombuffer(data[m.end():m.end() + w * h * 3], np.uint8).reshape(h, w, 3).copy()


# -------------------------------------------------------------- pixels ----

def preprocessor(hf_dir):
    return json.load(open(os.path.join(hf_dir, "preprocessor_config.json")))


def hf_pixels(hf_dir, max_pixels):
    """transformers' PIL processor: Pillow's bicubic to smart_resize's grid,
    the same bytes pinfer's resize is written to produce."""
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    pp = preprocessor(hf_dir)
    proc = Qwen2VLImageProcessorPil(
        min_pixels=pp["size"]["shortest_edge"], max_pixels=max_pixels,
        patch_size=pp["patch_size"], temporal_patch_size=pp["temporal_patch_size"],
        merge_size=pp["merge_size"], image_mean=pp["image_mean"], image_std=pp["image_std"])

    def fn(rgb):
        out = proc(images=[rgb], return_tensors="np")
        return out["pixel_values"].astype(np.float32), out["image_grid_thw"]
    fn.tag = "hf-pil max_pixels=%d" % max_pixels
    return fn


def pinfer_pixels(hf_dir, max_pixels, module):
    """The engine's preprocessing through its Python reference, laid out as
    transformers wants it (the frame twice, temporal = 2)."""
    R = importlib.import_module(module)
    pp = preprocessor(hf_dir)
    cfg = R.hf_config(json.load(open(os.path.join(hf_dir, "config.json"))))
    f = cfg["patch"] * cfg["merge"]
    cfg.update(mean=pp["image_mean"], std=pp["image_std"],
               min_tokens=pp["size"]["shortest_edge"] // (f * f), max_tokens=max_pixels // (f * f))

    def fn(rgb):
        small, _, (gh, gw) = R.preprocess(rgb, cfg)
        pv = R.patchify(R.normalise(small, cfg["mean"], cfg["std"]), cfg["patch"], cfg["merge"],
                        temporal=cfg["temporal"])
        return pv.astype(np.float32), np.array([[1, gh, gw]])
    fn.tag = "pinfer %s max_tokens=%d" % (module, cfg["max_tokens"])
    return fn


def unpatch(pv, thw, patch=16, merge=2, temporal=2):
    """pixel_values back to the resized uint8 image, from the first frame:
    with mean = std = 0.5 the normalisation is (q - 127.5) / 127.5, which
    rounds back to q exactly."""
    _, gh, gw = (int(x) for x in thw[0])
    p = pv.reshape(gh // merge, gw // merge, merge, merge, 3, temporal, patch, patch)[..., 0, :, :]
    img = p.transpose(4, 0, 2, 5, 1, 3, 6).reshape(3, gh * patch, gw * patch).transpose(1, 2, 0)
    return np.clip(np.rint(img * 127.5 + 127.5), 0, 255).astype(np.uint8)


def fnv_digest(rgb):
    """FNV-1a 64 over width, height and bytes: pn_vision_encode's cache key."""
    h, w = rgb.shape[:2]
    data = np.array([w, h], "<u4").tobytes() + np.ascontiguousarray(rgb).tobytes()
    x = 0xcbf29ce484222325
    for b in data:
        x = ((x ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % x


def family(hf_dir):
    """"gemma4", "lfm2_vl", "lfm3_vl" or "qwen35": whose processor and
    template the set is run through."""
    mt = json.load(open(os.path.join(hf_dir, "config.json"))).get("model_type", "")
    return mt if mt in ("gemma4", "lfm2_vl", "lfm3_vl") else "qwen35"


# Gemma 4 lays an image out as transformers' Gemma4ImageProcessor does: the
# patches as rows of q / 255 (the model takes 2x - 1 itself), each (row,
# column, channel), raster order, padded to the budget's patch count; and
# beside them each patch's (column, row), -1 for padding. That pair takes the
# place of Qwen's (pixel_values, image_grid_thw) everywhere below.

def gemma_hf_pixels(max_tokens):
    from transformers.models.gemma4.image_processing_pil_gemma4 import Gemma4ImageProcessorPil
    proc = Gemma4ImageProcessorPil(max_soft_tokens=max_tokens, patch_size=16, pooling_kernel_size=3)

    def fn(rgb):
        from PIL import Image
        out = proc(images=[Image.fromarray(rgb)], return_tensors="np")
        return out["pixel_values"].astype(np.float32), out["image_position_ids"]
    fn.tag = "hf-pil max_soft_tokens=%d" % max_tokens
    return fn


def gemma_pinfer_pixels(hf_dir, max_tokens):
    """The engine's preprocessing through its reference (ref_gemma4_vision),
    in the processor's layout."""
    from pinfer_tools import ref_gemma4_vision as G
    cfg = G.hf_config(json.load(open(os.path.join(hf_dir, "config.json"))), max_tokens)

    def fn(rgb):
        small, _, (ph, pw) = G.preprocess(rgb, cfg)
        pv = G.patchify((small.astype(np.float64) * 0.00392156862745098).astype(np.float32), 16)
        n, full = pv.shape[0], max_tokens * 9
        i = np.arange(n)
        pos = np.full((full, 2), -1, np.int64)
        pos[:n, 0], pos[:n, 1] = i % pw, i // pw
        pad = np.zeros((full, pv.shape[1]), np.float32)
        pad[:n] = pv
        return pad[None], pos[None]
    fn.tag = "pinfer pinfer_tools.ref_gemma4_vision max_tokens=%d" % max_tokens
    return fn


def gemma_unpatch(pv, pos):
    """pixel_values back to the resized uint8 image: q / 255 rounds back to q."""
    p = pos[0]
    ok = p[:, 0] >= 0
    pw, ph = int(p[ok, 0].max()) + 1, int(p[ok, 1].max()) + 1
    x = pv[0, :ph * pw].reshape(ph, pw, 16, 16, 3).transpose(0, 2, 1, 3, 4)
    return np.clip(np.rint(x.reshape(ph * 16, pw * 16, 3) * 255.0), 0, 255).astype(np.uint8)


# LFM2.5-VL lays an image out as transformers' Lfm2VlImageProcessor does:
# each crop (the tiles in raster order, then the thumbnail; or the one
# resized image) its patches as rows of (q - 127.5) / 127.5, each (row,
# column, channel), raster order, padded to 1024 patches; beside them the
# padding mask, each crop's patch grid, and the layout the run of tokens is
# built from (lfm2_run). The digest is over every crop (ref_lfm2_vision.digest).

def lfm2_aux(L, crops):
    return dict(layout=L, crops=crops)


def lfm2_pack(crops):
    rows, mask, shapes = [], [], []
    for c in crops:
        x = ((c.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)).astype(np.float32)
        ph, pw = c.shape[0] // 16, c.shape[1] // 16
        p = x.reshape(ph, 16, pw, 16, 3).transpose(0, 2, 1, 3, 4).reshape(ph * pw, -1)
        pad = np.zeros((1024, p.shape[1]), np.float32)
        pad[:len(p)] = p
        m = np.zeros(1024, np.int64)
        m[:len(p)] = 1
        rows.append(pad), mask.append(m), shapes.append((ph, pw))
    return np.stack(rows), dict(mask=np.stack(mask), shapes=np.array(shapes, np.int64))


def lfm2_hf_pixels(hf_dir, max_tokens):
    """transformers' own processor (torchvision's uint8 resize) at the budget
    the engine's layout reads it as: tiles when it allows two or more."""
    import torch
    from transformers.models.lfm2_vl.image_processing_lfm2_vl import Lfm2VlImageProcessor
    pp = json.load(open(os.path.join(hf_dir, "processor_config.json")))["image_processor"]
    pp.pop("image_processor_type", None)
    tiles = min(pp["max_tiles"], max_tokens // 256 - 1)
    pp.update(max_image_tokens=min(max_tokens, pp["max_image_tokens"]),
              do_image_splitting=tiles >= pp["min_tiles"], max_tiles=max(tiles, pp["min_tiles"]))
    proc = Lfm2VlImageProcessor(**pp)

    def fn(rgb):
        o = proc(images=[[torch.from_numpy(rgb).permute(2, 0, 1)]], return_tensors="np",
                 return_row_col_info=True)
        pv, mask, ss = o["pixel_values"], o["pixel_attention_mask"], o["spatial_shapes"]
        crops = []
        for i in range(pv.shape[0]):
            ph, pw = (int(v) for v in ss[i])
            x = pv[i, :ph * pw].reshape(ph, pw, 16, 16, 3).transpose(0, 2, 1, 3, 4)
            crops.append(np.clip(np.rint(x.reshape(ph * 16, pw * 16, 3) * 127.5 + 127.5), 0, 255)
                         .astype(np.uint8))
        r, c = o["image_rows"][0], o["image_cols"][0]
        th, tw = (int(v) for v in o["image_sizes"][0])
        f = 32
        tiles = (int(c), int(r)) if r * c > 1 else None
        n = (th // f) * (tw // f) + (tiles[0] * tiles[1] * 257 + 1 if tiles else 0)
        L = dict(tiles=tiles, thumb=(tw, th), tokens=n)
        return pv.astype(np.float32), dict(mask=mask.astype(np.int64), shapes=ss.astype(np.int64),
                                           **lfm2_aux(L, crops))
    fn.tag = "hf-torchvision max_tokens=%d" % max_tokens
    return fn


def lfm2_pinfer_pixels(hf_dir, max_tokens):
    from pinfer_tools import ref_lfm2_vision as V
    cfg = V.hf_config(json.load(open(os.path.join(hf_dir, "config.json"))),
                      json.load(open(os.path.join(hf_dir, "processor_config.json")))["image_processor"])
    cfg["max_tokens"] = max_tokens

    def fn(rgb):
        L, crops = V.crops(rgb, cfg)
        pv, aux = lfm2_pack(crops)
        return pv, dict(aux, **lfm2_aux(L, crops))
    fn.tag = "pinfer pinfer_tools.ref_lfm2_vision max_tokens=%d" % max_tokens
    return fn


def lfm2_run(L):
    """The run between <|image_start|> and <|image_end|>, as text."""
    if not L["tiles"]:
        return "<image>" * L["tokens"]
    cols, rows = L["tiles"]
    s = "".join("<|img_row_%d_col_%d|>" % (r + 1, c + 1) + "<image>" * 256
                for r in range(rows) for c in range(cols))
    return s + "<|img_thumbnail|>" + "<image>" * ((L["thumb"][0] // 32) * (L["thumb"][1] // 32))


# LFM3-VL lays an image out as Qwen3.5 does: smart_resize at 32 under a
# budget in image tokens, the frame twice, merge-block order, so Qwen's
# (pixel_values, image_grid_thw) and unpatch serve it. Its processor is the
# checkpoint's own code, and it resizes with torchvision as LFM2.5-VL's does.

def lfm3_hf_pixels(hf_dir, max_tokens):
    import torch
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    IP = get_class_from_dynamic_module("image_processing_lfm3_vl.Lfm3VlImageProcessor", hf_dir)
    pp = json.load(open(os.path.join(hf_dir, "processor_config.json")))["image_processor"]
    for k in ("image_processor_type", "auto_map"):
        pp.pop(k, None)
    f = pp["patch_size"] * pp["merge_size"]
    pp["size"] = dict(pp["size"], longest_edge=max_tokens * f * f)
    proc = IP(**pp)

    def fn(rgb):
        o = proc(images=[torch.from_numpy(rgb).permute(2, 0, 1)], return_tensors="np")
        return o["pixel_values"].astype(np.float32), np.asarray(o["image_grid_thw"])
    fn.tag = "hf-torchvision max_tokens=%d" % max_tokens
    return fn


def lfm3_pinfer_pixels(hf_dir, max_tokens):
    from pinfer_tools import ref_lfm3_vision as L3
    cfg = L3.hf_config(json.load(open(os.path.join(hf_dir, "config.json"))),
                       json.load(open(os.path.join(hf_dir, "processor_config.json")))["image_processor"])
    cfg["max_tokens"] = max_tokens

    def fn(rgb):
        _, pv, (gh, gw) = L3.preprocess(rgb, cfg)
        return pv.astype(np.float32), np.array([[1, gh, gw]])
    fn.tag = "pinfer pinfer_tools.ref_lfm3_vision max_tokens=%d" % max_tokens
    return fn


def make_pixels(a):
    if family(a.hf_dir) == "lfm3_vl":
        fn = lfm3_hf_pixels(a.hf_dir, a.max_tokens) if a.pixels == "hf" else \
            lfm3_pinfer_pixels(a.hf_dir, a.max_tokens)
        fn.small = unpatch
        fn.digest = lambda pv, aux: fnv_digest(fn.small(pv, aux))
        return fn
    if family(a.hf_dir) == "lfm2_vl":
        from pinfer_tools import ref_lfm2_vision as V
        fn = lfm2_hf_pixels(a.hf_dir, a.max_tokens) if a.pixels == "hf" else \
            lfm2_pinfer_pixels(a.hf_dir, a.max_tokens)
        fn.small = lambda pv, aux: aux["crops"][-1]
        fn.digest = lambda pv, aux: "%016x" % V.digest(aux["crops"])
        return fn
    if family(a.hf_dir) == "gemma4":
        fn = gemma_hf_pixels(a.max_tokens) if a.pixels == "hf" else \
            gemma_pinfer_pixels(a.hf_dir, a.max_tokens)
        fn.small = gemma_unpatch
    else:
        fn = hf_pixels(a.hf_dir, a.max_pixels) if a.pixels == "hf" else \
            pinfer_pixels(a.hf_dir, a.max_pixels, a.pinfer_module)
        fn.small = unpatch
    fn.digest = lambda pv, aux: fnv_digest(fn.small(pv, aux))
    return fn


# --------------------------------------------------------------- model ----

class Model:
    """transformers' Qwen3.5 fed pixels from outside: float32 on the GPU by
    default; --dtype bf16, the checkpoint's own dtype, for a model whose
    float32 does not fit, and --device cpu for one the card cannot hold."""

    def __init__(self, hf_dir, device="cuda", fake_quant=None, dtype="f32"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.device = device
        # the tokenizer is tokenizer.json alone: a checkpoint that ships
        # modeling code (LFM3-VL) would otherwise stop here to ask
        self.tok = AutoTokenizer.from_pretrained(hf_dir, trust_remote_code=False)
        # loaded straight onto the device: a float32 4B is 18 GB, more than the host may spare;
        # through the host when the venv has no accelerate, which device_map needs
        dt = {"f32": torch.float32, "bf16": torch.bfloat16}[dtype]
        cfg = json.load(open(os.path.join(hf_dir, "config.json")))
        # North's config asks for its Conv3d patch embedding as a Linear, the
        # same arithmetic; {} keeps the Conv3d. Its text rotary is run as
        # transformers 5.16.0 writes it, whatever is installed
        # (pinfer_tools/ref_cohere.py, use_516_rotary, says why)
        kw = dict(fusion_config={}) if cfg.get("model_type") == "cohere_compass" else {}
        if kw:
            from pinfer_tools import ref_cohere
            ref_cohere.use_516_rotary()
        # LFM3-VL is the checkpoint's own modeling_lfm3_vl.py, read before it
        # is run, from the directory that was converted
        self.lfm3 = cfg.get("model_type") == "lfm3_vl"
        if self.lfm3:
            kw = dict(trust_remote_code=True)
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(
                hf_dir, dtype=dt, device_map=device, **kw).eval()
        except ValueError:
            self.model = AutoModelForImageTextToText.from_pretrained(
                hf_dir, dtype=dt, **kw).to(device).eval()
        self.tag = "transformers %s%s" % (dtype, "" if device == "cuda" else " on " + device)
        self.gemma = cfg.get("model_type") == "gemma4"
        self.lfm2 = cfg.get("model_type") == "lfm2_vl"
        # generate() pads with this; the stop tokens' second where there is one
        self.pad_gen = None
        if cfg.get("model_type") == "cohere_compass":
            # Cohere's turn tokens: one stop, and a <PAD> of its own
            self.merge = cfg["vision_config"]["spatial_merge_size"]
            self.stop = [self.tok.convert_tokens_to_ids("<|END_OF_TURN_TOKEN|>")]
            self.pad_gen = self.tok.convert_tokens_to_ids("<PAD>")
            self.pad_tok, self.pad_id = "<|IMAGE_PAD|>", cfg["image_token_id"]
        elif self.lfm3:
            # the template writes <|vision_start|><|image|><|vision_end|>; the
            # processor widens <|image|> to one per token (Lfm3VlProcessor)
            self.merge = cfg["downsample_factor"]
            self.stop = [self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
            self.pad_tok, self.pad_id = "<|image|>", cfg["image_token_id"]
        elif self.lfm2:
            # the template writes <image>; the processor widens it to the run
            # between <|image_start|> and <|image_end|> (Lfm2VlProcessor)
            self.merge = cfg["downsample_factor"]
            self.stop = [self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
            self.pad_tok, self.pad_id = "<image>", cfg["image_token_id"]
        elif self.gemma:
            # the template writes <|image|>; the processor widens it to the
            # run between the markers (Gemma4Processor.replace_image_token)
            self.merge = cfg["vision_config"]["pooling_kernel_size"]
            self.stop = [self.tok.convert_tokens_to_ids(t) for t in ("<turn|>", "<eos>")]
            self.pad_tok, self.pad_id = "<|image|>", cfg["image_token_id"]
        else:
            self.merge = cfg["vision_config"]["spatial_merge_size"]
            self.stop = [self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
            self.pad_tok = "<|image_pad|>"
            self.pad_id = self.tok.convert_tokens_to_ids(self.pad_tok)
        if fake_quant:
            n = round_trip_vision(self.model, fake_quant)
            self.tag += ", vision Linear weights through %s (%d matrices)" % (fake_quant, n)

    def prompt(self, text):
        """The chat template's rendering with one <|image_pad|> standing for
        the image, as the engine renders it before expanding the pad: thinking
        off, which is the engine's default for every size, where the 4B's and
        9B's templates default to on (their answers would be reasoning about
        the picture, and the engine would score them after a closed block)."""
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def inputs(self, text, pv, aux):
        """aux is Qwen's image_grid_thw, Gemma's image_position_ids or
        LFM2.5-VL's dict (mask, shapes, layout)."""
        t = self.torch
        rendered = self.prompt(text)
        assert rendered.count(self.pad_tok) == 1, rendered
        if self.lfm2:
            n = aux["layout"]["tokens"]
            run = "<|image_start|>" + lfm2_run(aux["layout"]) + "<|image_end|>"
            ids = self.tok(rendered.replace(self.pad_tok, run), add_special_tokens=False)["input_ids"]
            return rendered, n, dict(
                input_ids=t.tensor([ids], device=self.device),
                attention_mask=t.ones(1, len(ids), dtype=t.long, device=self.device),
                pixel_values=t.from_numpy(pv).to(self.device),
                pixel_attention_mask=t.from_numpy(aux["mask"]).to(self.device),
                spatial_shapes=t.from_numpy(aux["shapes"]).to(self.device))
        if self.gemma:
            n = int((aux[0][:, 0] >= 0).sum()) // (self.merge * self.merge)
            run = "<|image>" + self.pad_tok * n + "<image|>"
            img = dict(image_position_ids=t.from_numpy(np.asarray(aux, np.int64)).to(self.device))
        else:
            n = int(np.prod(aux[0])) // (self.merge * self.merge)
            run = self.pad_tok * n
            img = dict(image_grid_thw=t.from_numpy(np.asarray(aux, np.int64)).to(self.device))
        ids = self.tok(rendered.replace(self.pad_tok, run), add_special_tokens=False)["input_ids"]
        x = dict(input_ids=t.tensor([ids], device=self.device),
                 attention_mask=t.ones(1, len(ids), dtype=t.long, device=self.device),
                 pixel_values=t.from_numpy(pv).to(self.device), **img)
        # Qwen's 3-D positions are found from the token types; LFM3-VL's text
        # positions are 1-D, in line, and its forward takes no such ids
        if not self.lfm3:
            x["mm_token_type_ids"] = t.tensor([[int(i == self.pad_id) for i in ids]],
                                              device=self.device)
        return rendered, n, x

    def generate(self, x, sample, max_new, seed=None):
        t = self.torch
        if seed is not None:
            t.manual_seed(seed)
        kw = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0) if sample else dict(do_sample=False)
        with t.no_grad():
            g = self.model.generate(**x, max_new_tokens=max_new, eos_token_id=self.stop,
                                    pad_token_id=self.stop[1] if self.pad_gen is None
                                    else self.pad_gen, repetition_penalty=1.0, **kw)
        new = g[0, x["input_ids"].shape[1]:].tolist()
        stopped = bool(new) and new[-1] in self.stop
        return new, stopped

    def nll(self, x, ids):
        """Per-token nll of `ids` after the prompt, teacher-forced, in float32."""
        t = self.torch
        full = t.cat([x["input_ids"], t.tensor([ids], device=self.device)], 1)
        y = dict(x, input_ids=full, attention_mask=t.ones_like(full))
        if "mm_token_type_ids" in x:
            y["mm_token_type_ids"] = t.cat([x["mm_token_type_ids"],
                                            t.zeros_like(full[:, :len(ids)])], 1)
        with t.no_grad():
            logits = self.model(**y).logits[0, x["input_ids"].shape[1] - 1:-1].float()
        lp = t.log_softmax(logits, -1)
        return (-lp[t.arange(len(ids)), t.tensor(ids, device=self.device)]).tolist()


def round_trip_vision(model, type_name):
    """A preview of a quantised encoder without the engine: every Linear
    weight in the vision tower quantised to type_name and back with
    pinfer-tools' own encoders (the K-quants' scale search, as the converter
    runs it), the patch embedding and everything else left alone. Weights
    only, float activations: pinfer's int8 activations and fp16 attention
    cache are not in it, so it says which way the ladder leans and that the
    harness sees a difference, not what a pinfer build costs."""
    import torch
    from pinfer_tools import kquant, pnf
    t = {v: k for k, v in pnf.TYPE_NAMES.items()}[type_name]
    n = 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not any(t in "." + name + "." for t in (".visual.", ".vision_tower.")) \
                    or not isinstance(mod, torch.nn.Linear):
                continue
            w = mod.weight.detach().float().cpu().numpy()
            q = kquant.quantize_rows(w, t)
            back = kquant.dequantize_rows(q.tobytes(), t, w.shape[0], w.shape[1])
            mod.weight.copy_(torch.from_numpy(back.reshape(w.shape)))
            n += 1
    return n


def seed_for(file, prompt):
    return SEED + zlib.crc32((file + "\0" + prompt).encode()) % (1 << 30)


class Engine:
    """A pinfer build, one process per answer. --jobs processes at once, each
    on --threads threads: the work is bit-exact across thread counts, and on
    a many-core desktop several narrow processes outrun one wide one."""

    def __init__(self, a):
        import subprocess
        self.sp = subprocess
        self.bin, self.pnf, self.tokens = a.pinfer, a.pnf, a.image_tokens
        self.common = ["-t", str(a.threads), "--no-warm", "-c", "4096"]
        if self.tokens:
            self.common += ["--image-tokens", str(self.tokens)]
        self.tag = "pinfer %s%s" % (os.path.basename(a.pnf),
                                    " image-tokens %d" % self.tokens if self.tokens else "")

    def _run(self, args):
        r = self.sp.run([self.bin] + args, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("pinfer failed: %s\n%s" % (" ".join(args[:4]), r.stderr))
        return r

    def nll(self, img, prompt, ids):
        import tempfile
        with tempfile.NamedTemporaryFile("r", suffix=".nll") as f:
            r = self._run(["logits", self.pnf] + self.common +
                          ["--image", img, "--reply", ",".join(map(str, ids)),
                           "--dump-nll", f.name, "--", prompt])
            nll = [float(x) for x in open(f.name)]
        m = re.search(r"(\d+) prompt tokens", r.stderr)
        return nll, int(m.group(1)) if m else -1

    def answer(self, img, text):
        r = self._run(["run", self.pnf] + self.common +
                      ["--image", img, "--temp", "0", "--repeat", "1", "--presence", "0",
                       "-n", str(MAX_NEW_GREEDY), "--draft", "0", "--no-stats", "--", text])
        return r.stdout.strip()


def pmap(fn, work, jobs, label):
    """fn over work on `jobs` threads (each running a pinfer process), results
    in order, progress every tenth."""
    from concurrent.futures import ThreadPoolExecutor
    t0, out = time.time(), []
    with ThreadPoolExecutor(jobs) as ex:
        for i, r in enumerate(ex.map(fn, work)):
            out.append(r)
            if (i + 1) % max(1, len(work) // 10) == 0 or i + 1 == len(work):
                print("  %s %d/%d, %.1f s" % (label, i + 1, len(work), time.time() - t0),
                      file=sys.stderr, flush=True)
    return out


def engine_teacher(a, rows, items):
    E = Engine(a)
    img = lambda r: os.path.join(a.set, "img", items[r["file"]]["file"])
    res = pmap(lambda r: E.nll(img(r), r["prompt"], r["answer_ids"]), rows, a.jobs, "answers")
    # One prompt is the same text tokens in every row, so at the samples' own
    # budget a count that varies says the engine took a different grid.
    text = {}
    with open(a.out, "w", encoding="utf-8") as f:
        for r, (nll, n) in zip(rows, res):
            text.setdefault(r["prompt"], set()).add(n - r["image_tokens"])
            f.write(json.dumps(dict(file=r["file"], prompt=r["prompt"], model=E.tag,
                                    prompt_tokens=n, nll=[round(v, 6) for v in nll])) + "\n")
    bad = [p for p, v in text.items() if len(v) > 1]
    if bad and not a.image_tokens:
        sys.exit("%s: the engine's image grid is not the samples' for %r" % (a.out, bad))
    print("wrote %s (%d answers)" % (a.out, len(rows)), file=sys.stderr)


def engine_greedy(a, items):
    E = Engine(a)
    work = [(it, qq) for it in items for qq in it["questions"]]
    res = pmap(lambda w: E.answer(os.path.join(a.set, "img", w[0]["file"]),
                                  w[1]["question"] + SUFFIX), work, a.jobs, "questions")
    with open(a.out, "w", encoding="utf-8") as f:
        for (it, qq), ans in zip(work, res):
            f.write(json.dumps(dict(qid=qq["qid"], file=it["file"], answer=ans,
                                    correct=correct(qq, ans), model=E.tag),
                               ensure_ascii=False) + "\n")
    print("wrote %s" % a.out, file=sys.stderr)
    report(items, {json.loads(l)["qid"]: json.loads(l) for l in open(a.out, encoding="utf-8")}, None)


def run_sample(a):
    items = load_set(a.set)
    px = make_pixels(a)
    m = Model(a.hf_dir, device=a.device, dtype=a.dtype)
    out = a.out or os.path.join(a.set, "ref", "samples.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t0, ntok = time.time(), 0
    with open(out, "w", encoding="utf-8") as f:
        for i, it in enumerate(items):
            rgb = read_ppm(os.path.join(a.set, "img", it["file"]))
            pv, thw = px(rgb)
            small = px.small(pv, thw)
            for prompt in it["prompts"]:
                rendered, n, x = m.inputs(prompt, pv, thw)
                seed = seed_for(it["file"], prompt)
                ids, stopped = m.generate(x, True, MAX_NEW, seed)
                nll = m.nll(x, ids)
                ntok += len(ids)
                f.write(json.dumps(dict(
                    file=it["file"], category=it["category"], prompt=prompt, rendered=rendered,
                    pixels=px.tag, resized=[small.shape[1], small.shape[0]], digest=px.digest(pv, thw),
                    grid=[small.shape[0] // (16 * m.merge), small.shape[1] // (16 * m.merge)],
                    image_tokens=n, seed=seed,   # grid: the merged or pooled grid, rows x columns
                    answer=m.tok.decode(ids, skip_special_tokens=True), answer_ids=ids,
                    stopped=stopped, hf_nll=[round(v, 6) for v in nll]), ensure_ascii=False) + "\n")
                f.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(items):
                dt = time.time() - t0
                print("  %d/%d images, %d answer tokens, %.1f s (%.2f s/image)"
                      % (i + 1, len(items), ntok, dt, dt / (i + 1)), file=sys.stderr, flush=True)
    print("wrote %s" % out, file=sys.stderr)


def run_greedy(a):
    items = load_set(a.set)
    if a.pnf:
        return engine_greedy(a, items)
    px = make_pixels(a)
    m = Model(a.hf_dir, device=a.device, fake_quant=a.fake_quant, dtype=a.dtype)
    out = a.out or os.path.join(a.set, "ref", "greedy.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time()
    with open(out, "w", encoding="utf-8") as f:
        for i, it in enumerate(items):
            rgb = read_ppm(os.path.join(a.set, "img", it["file"]))
            pv, thw = px(rgb)
            small = px.small(pv, thw)
            for qq in it["questions"]:
                _, n, x = m.inputs(qq["question"] + SUFFIX, pv, thw)
                ids, _ = m.generate(x, False, MAX_NEW_GREEDY)
                ans = m.tok.decode(ids, skip_special_tokens=True).strip()
                f.write(json.dumps(dict(qid=qq["qid"], file=it["file"], answer=ans,
                                        correct=correct(qq, ans), model=m.tag, pixels=px.tag,
                                        digest=px.digest(pv, thw)), ensure_ascii=False) + "\n")
            if (i + 1) % 20 == 0:
                print("  %d/%d images, %.1f s" % (i + 1, len(items), time.time() - t0), file=sys.stderr, flush=True)
    print("wrote %s" % out, file=sys.stderr)
    report(items, {json.loads(l)["qid"]: json.loads(l) for l in open(out, encoding="utf-8")}, None)


def run_teacher(a):
    """The per-token nll of samples.jsonl's answers under a model: with no
    --fake-quant it reproduces the file's hf_nll (the same computation), with
    one it is the preview `nll` compares against the reference."""
    rows = [json.loads(l) for l in open(a.samples, encoding="utf-8") if l.strip()]
    items = {it["file"]: it for it in load_set(a.set)}
    if a.pnf:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        return engine_teacher(a, rows, items)
    px = make_pixels(a)
    m = Model(a.hf_dir, device=a.device, fake_quant=a.fake_quant, dtype=a.dtype)
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            pv, thw = px(read_ppm(os.path.join(a.set, "img", items[r["file"]]["file"])))
            if px.digest(pv, thw) != r["digest"]:
                sys.exit("%s: these pixels are not the ones the answer was sampled from "
                         "(%s against %s)" % (r["file"], px.tag, r["pixels"]))
            _, _, x = m.inputs(r["prompt"], pv, thw)
            f.write(json.dumps(dict(file=r["file"], prompt=r["prompt"], model=m.tag,
                                    nll=[round(v, 6) for v in m.nll(x, r["answer_ids"])])) + "\n")
    print("wrote %s (%d answers, %.1f s)" % (a.out, len(rows), time.time() - t0), file=sys.stderr)


# ------------------------------------------------------------- scoring ----

def alnum(s):
    return re.sub(r"[^0-9A-Z]", "", s.upper())


def first_number(s):
    m = re.search(r"-?\d+(?:\.\d+)?", norm(s))
    return float(m.group()) if m else None


def correct(qq, ans):
    """exact: the normalised answer is one of the accepted ones, spaces aside
    ("soulmates" is "soul mates"). number: its first number equals one of
    theirs. text (synthetic OCR and names): the letters and digits, case
    folded, are exactly the target's."""
    if qq["match"] == "number":
        v = first_number(ans)
        return v is not None and any(abs(v - float(first_number(x))) < 1e-9 for x in qq["answers"])
    if qq["match"] == "text":
        return any(alnum(ans) == alnum(x) for x in qq["answers"])
    return norm(ans).replace(" ", "") in {norm(x).replace(" ", "") for x in qq["answers"]}


def report(items, got, ref):
    """Accuracy per category (and per text size on the OCR ladder); with a
    reference, the answers it got right that `got` gets wrong, and back."""
    rows = {}
    ladder = {}
    types = {}
    for it in items:
        for qq in it["questions"]:
            g = got.get(qq["qid"])
            if g is None:
                continue
            ok = correct(qq, g["answer"])
            r = rows.setdefault(it["category"], [0, 0, 0, 0])
            r[0] += 1
            r[1] += ok
            if ref is not None and qq["qid"] in ref:
                rok = correct(qq, ref[qq["qid"]]["answer"])
                r[2] += rok and not ok
                r[3] += ok and not rok
            tr = types.setdefault((it["category"], qq["type"]), [0, 0])
            tr[0] += 1
            tr[1] += ok
            if it["category"] == "ocr":
                lr = ladder.setdefault(it["px"], [0, 0])
                lr[0] += 1
                lr[1] += ok
    hdr = "%-8s %5s %8s" % ("category", "qs", "right")
    if ref is not None:
        hdr += "  %10s %10s" % ("ref only", "this only")
    print(hdr)
    tot = [0, 0, 0, 0]
    for c in ("photo", "scene", "ocr", "chart", "doc", "screen"):
        if c not in rows:
            continue
        r = rows[c]
        tot = [x + y for x, y in zip(tot, r)]
        line = "%-8s %5d %7.1f%%" % (c, r[0], 100.0 * r[1] / r[0])
        if ref is not None:
            line += "  %10d %10d" % (r[2], r[3])
        print(line)
    line = "%-8s %5d %7.1f%%" % ("all", tot[0], 100.0 * tot[1] / max(tot[0], 1))
    if ref is not None:
        line += "  %10d %10d" % (tot[2], tot[3])
    print(line)
    print("by question type: " + "  ".join(
        "%s/%s %d/%d" % (c, t, r[1], r[0]) for (c, t), r in sorted(types.items())))
    if ladder:
        print("ocr ladder (px: right/asked): " + "  ".join(
            "%d: %d/%d" % (px, r[1], r[0]) for px, r in sorted(ladder.items())))


def run_score(a):
    items = load_set(a.set)
    got = {json.loads(l)["qid"]: json.loads(l) for l in open(a.answers, encoding="utf-8") if l.strip()}
    ref = None
    if a.ref:
        ref = {json.loads(l)["qid"]: json.loads(l) for l in open(a.ref, encoding="utf-8") if l.strip()}
    report(items, got, ref)


def run_nll(a):
    """Paired nll over images. Each file is JSONL with "file", "prompt" and
    "nll" (or "hf_nll"): the per-token nll of the same answer ids. An image's
    figure is the mean over its answers' tokens; what is reported is the mean
    of the images' differences (b - a), as a percentage of perplexity, and its
    t over images (df = images - 1), for the set and per category (the file
    name's prefix), since text is expected to break before photographs."""
    def load(p):
        per = {}
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                v = r.get("nll", r.get("hf_nll"))
                per.setdefault(r["file"], []).extend(v)
        return {k: float(np.mean(v)) for k, v in per.items() if v}
    A, B = load(a.a), load(a.b)
    keys = sorted(set(A) & set(B))
    print("images %d (a only %d, b only %d)" % (len(keys), len(set(A) - set(B)), len(set(B) - set(A))))
    groups = [("all", keys)] + [(c, [k for k in keys if k.split("-")[0] == c])
                                for c in ("photo", "scene", "ocr", "chart", "doc", "screen")]
    print("%-7s %6s %9s %9s %10s %8s %6s" % ("", "images", "nll a", "nll b", "b - a", "", "t"))
    for name, ks in groups:
        if len(ks) < 2:
            continue
        d = np.array([B[k] - A[k] for k in ks])
        se = d.std(ddof=1) / math.sqrt(len(d))
        print("%-7s %6d %9.4f %9.4f %+10.5f %+7.2f%% %6.2f" % (
            name, len(ks), np.mean([A[k] for k in ks]), np.mean([B[k] for k in ks]), d.mean(),
            100 * math.expm1(d.mean()), d.mean() / se if se > 0 else 0.0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sample", "greedy", "teacher"):
        p = sub.add_parser(name)
        p.add_argument("set")
        if name == "teacher":
            p.add_argument("samples", help="a samples.jsonl from `sample`")
        if name != "sample":
            p.add_argument("--fake-quant", choices=("q8_0", "q6_k", "q4_k"), default=None,
                           help="preview: the vision tower's Linear weights through this type")
        p.add_argument("--hf-dir", required=name == "sample")
        if name != "sample":
            p.add_argument("--pnf", default=None, help="run this pinfer build instead")
            p.add_argument("--pinfer", default="./pinfer")
            p.add_argument("--jobs", type=int, default=4)
            p.add_argument("--threads", type=int, default=8)
            p.add_argument("--image-tokens", type=int, default=0,
                           help="the engine's budget (default: the file's)")
        p.add_argument("--dtype", choices=("f32", "bf16"), default="f32",
                       help="transformers' dtype: bf16, the checkpoint's own, when f32 does not fit")
        p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        p.add_argument("--pixels", choices=("hf", "pinfer"), default="hf")
        p.add_argument("--max-pixels", type=int, default=262144, help="Qwen3.5: the budget")
        p.add_argument("--max-tokens", type=int, default=280,
                       help="Gemma 4: the budget, its processor's max_soft_tokens; LFM2.5-VL "
                            "and LFM3-VL: the budget in image tokens (256 for both)")
        p.add_argument("--pinfer-module", default="pinfer_tools.ref_qwen35_vision")
        p.add_argument("--out", default=None, required=name == "teacher",
                       help="default SET/ref/{samples,greedy}.jsonl")
    p = sub.add_parser("score")
    p.add_argument("set")
    p.add_argument("answers", help="JSONL with qid and answer")
    p.add_argument("--ref", default=None, help="the f32 greedy.jsonl, to count changed answers")
    p = sub.add_parser("nll")
    p.add_argument("a")
    p.add_argument("b")
    a = ap.parse_args(argv)
    {"sample": run_sample, "greedy": run_greedy, "teacher": run_teacher, "score": run_score,
     "nll": run_nll}[a.cmd](a)


if __name__ == "__main__":
    main()
