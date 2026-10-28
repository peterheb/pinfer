#!/usr/bin/env python3
"""Hold the C vision encoder to the numpy reference, and the reference to
transformers.

    python3 tests/visionenc.py models/qwen3.5-0.8b.pnf [~/pinfer-models/dl/Qwen3.5-0.8B]
                                 [--image photo.ppm ...] [--visenc tests/visenc]

Three images by default, made here so the check needs no files: a
non-square one (437 x 291: gradients, a checkerboard, noise), a tiny one
(37 x 23, below the minimum pixel count, so it is scaled up) and a large one
(1600 x 1200) that hits the file's token budget and is scaled down.

For each, `tests/visenc --dump` writes every stage the C encoder taps and the
reference (tools/pinfer_tools/ref_qwen35_vision.py) computes the same stages
from the file's own weights, emulating the engine's two roundings - K and V
stored as fp16, and the int8 activations of every quantised matmul - so that
what is left is float32 accumulation order. Per stage, the largest absolute
difference and that over the stage's largest magnitude:

  * patches  the resized, normalised pixels, which must be identical: the
             resize is integer arithmetic and the normalisation one division
  * the grid and the digest, which must be identical
  * embed, block 0, the middle block, the last block, merged

and the merged rows against the reference without the emulation, which is
what the engine's roundings cost against the model in float64.

With the checkpoint directory as the second argument, two more, which need
torch and transformers: the preprocessing against transformers' own
processor (its PIL path, the one this venv can run; the fast one needs
torchvision), and the reference tower against Qwen3_5VisionModel in float32
on the processor's own pixels (CohereCompassVisionModel for North, whose
DeepStack sets, deep0.., are stages here and are checked the same way).

An LFM2.5-VL file (check_lfm2) is checked the same way crop by crop, and its
whole run of rows - tiles, thumbnail and the markers between them - as one
more stage; the large image a second time at the checkpoint's own tiling.
Its processor is torchvision's (no PIL path exists), so against transformers
it needs torchvision and counts the pixels a level off rather than failing
on them.

An LFM3-VL file (v.tower 1, ref_lfm3_vision) is checked as Qwen3.5's is,
the large image a second time at 1024 tokens. Its tower and processor are
the checkpoint's own code (modeling_lfm3_vl.py, image_processing_lfm3_vl.py),
which need transformers 5.21 and torchvision: with a transformers that cannot
run them, the comparison with them is skipped with a line. The processor's
pixels are torchvision's resize, counted a level off as LFM2.5-VL's are.

Exit status 1 if any stage is past its tolerance.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from pinfer_tools import pnf                                    # noqa: E402
from pinfer_tools import ref_gemma4_vision as G                 # noqa: E402
from pinfer_tools import ref_lfm2_vision as LV                  # noqa: E402
from pinfer_tools import ref_lfm3_vision as L3                  # noqa: E402
from pinfer_tools import ref_qwen35_vision as Q                 # noqa: E402

R = Q       # the file's tower's reference, which main() picks by the file's arch

# |C - reference| / |reference| over a stage, the engine's roundings emulated.
# What is left on the float path is the fp16 cache: k and v are rounded from
# the engine's float32 and the reference's float64, which straddle an fp16
# half now and then, and that alone - the reference against itself, rounded
# both ways - is 6e-6 of block 0 and 1e-3 of the last block on Qwen3.5-0.8B,
# whose last blocks carry activations in the thousands. The int8 path adds
# the same kind of straddle at 1/127, on every matmul input. The limits are
# a few times the worst measured; a wiring mistake (a patch out of order, a
# rotation on the wrong lanes) is O(1).
TOL_F32 = {"patches": 0, "embed": 1e-5, "block0": 1e-4, "*": 1e-2}
TOL_I8 = {"patches": 0, "embed": 1e-5, "block0": 2e-2, "*": 2e-1}


def synth_images(d):
    rng = np.random.default_rng(7)
    h, w = 291, 437
    y, x = np.mgrid[0:h, 0:w]
    a = np.stack([x * 255 // (w - 1), y * 255 // (h - 1),
                  ((x // 16 + y // 16) % 2) * 200 + 20], -1)
    a = (a + rng.integers(-12, 13, a.shape)).clip(0, 255).astype(np.uint8)
    tiny = rng.integers(0, 256, (23, 37, 3)).astype(np.uint8)
    h, w = 1200, 1600
    y, x = np.mgrid[0:h, 0:w]
    b = np.stack([128 + 100 * np.sin(x / 37.0), 128 + 100 * np.cos(y / 23.0),
                  128 + 100 * np.sin((x + y) / 61.0)], -1)
    b = (b + rng.normal(0, 8, b.shape)).clip(0, 255).astype(np.uint8)
    out = []
    for name, img in (("nonsquare-437x291", a), ("tiny-37x23", tiny), ("large-1600x1200", b)):
        p = os.path.join(d, name + ".ppm")
        R.write_ppm(p, img)
        out.append(p)
    return out


def load_bin(path):
    raw = np.fromfile(path, np.uint8)
    rows, cols = np.frombuffer(raw[:8].tobytes(), "<u4")
    return np.frombuffer(raw[8:].tobytes(), "<f4").reshape(rows, cols)


def diff(got, ref):
    """max |d|, max |d| over max |ref|, |d| / |ref| over the whole stage, and
    the least cosine between a row and its reference."""
    g, r = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    d = np.abs(g - r)
    scale = max(np.abs(r).max(), 1e-30)
    frob = np.linalg.norm(g - r) / max(np.linalg.norm(r), 1e-30)
    cos = (g * r).sum(1) / np.maximum(np.linalg.norm(g, axis=1) * np.linalg.norm(r, axis=1), 1e-30)
    return d.max(), d.max() / scale, frob, cos.min()


def run_c(visenc, model, image, d, env=None, budget=None):
    r = subprocess.run([visenc, model, image, "--dump", d]
                       + (["--budget", str(budget)] if budget else []), capture_output=True,
                       text=True, env=dict(os.environ, **(env or {})))
    if r.returncode:
        raise SystemExit("visenc failed on %s:\n%s%s" % (image, r.stdout, r.stderr))
    line = r.stdout.splitlines()[0]          # "<img>: WxH -> GWxGH tokens (n), ..., digest X"
    gw, gh = (int(v) for v in line.split("->")[1].split()[0].split("x"))
    dig = int(line.rsplit("digest", 1)[1].strip(), 16)
    got = {k[:-4]: load_bin(os.path.join(d, k)) for k in os.listdir(d)}
    return gh, gw, dig, got


def compare(label, got, st, stages, tol):
    """Stage by stage; a stage fails on |d| / |ref| past its tolerance."""
    bad = 0
    print("  %s" % label)
    for stage in stages:
        a, r, f, c = diff(got[stage], st[stage])
        lim = tol.get(stage, tol["*"])
        ok = a == 0 if lim == 0 else f <= lim
        bad += not ok
        print("    %-8s max abs %.2e  max rel %.2e  |d|/|x| %.2e  min cos %.6f%s"
              % (stage, a, r, f, c, "" if ok else "  FAIL (> %.0e)" % lim))
    return bad


def check(model, image, visenc, W, Whf, budget=None):
    """One image: C against the emulating reference, stage by stage, on the
    engine's own path and, for a quantised tower, on the float path too.
    `budget` None is the file's."""
    name = os.path.basename(image)
    rgb = R.read_ppm(image)
    i8 = any(t in R.I8_TYPES for k, t in W.types.items() if k.startswith("v."))
    st = {}
    R.encode(W, rgb, budget, kv_f16=True, act8=True, stages=st)
    ph, pw = (st["pixels"].shape[0] // W.cfg["patch"], st["pixels"].shape[1] // W.cfg["patch"])
    m, L = W.cfg.get("merge") or W.cfg["pool"], W.cfg["n_layers"]
    stages = ["patches", "embed", "block0", "block%d" % (L // 2), "block%d" % (L - 1)] \
        + (["pooled"] if "pool" in W.cfg else []) \
        + ["deep%d" % k for k in range(len(W.cfg.get("deep") or ()))] + ["merged"]
    print("%s: %dx%d -> %dx%d tokens%s" % (name, rgb.shape[1], rgb.shape[0], pw // m, ph // m,
                                          " (budget %d)" % budget if budget else ""))
    with tempfile.TemporaryDirectory() as d:
        gh, gw, dig, got = run_c(visenc, model, image, d, budget=budget)
    if (gh, gw) != (ph // m, pw // m):
        print("  FAIL grid: C %dx%d, reference %dx%d" % (gw, gh, pw // m, ph // m))
        return 1
    bad = 0
    rdig = R.digest(st["pixels"])
    if dig != rdig:
        print("  FAIL digest: C %016x, reference %016x" % (dig, rdig))
        bad += 1
    bad += compare("the engine's path, against the reference with its roundings:",
                   got, st, stages, TOL_I8 if i8 else TOL_F32)
    if i8:
        # PN_NO_I8=1: the same weights through the float gemm, which leaves
        # the fp16 cache as the only rounding to emulate
        st2 = {"patches": st["patches"]}
        R.Tower(W, kv_f16=True).forward(st["patches"], ph, pw, st2)
        with tempfile.TemporaryDirectory() as d:
            _, _, _, got2 = run_c(visenc, model, image, d, {"PN_NO_I8": "1"}, budget)
        bad += compare("PN_NO_I8=1, against the reference with fp16 K and V:",
                       got2, st2, stages[1:], TOL_F32)
    a, r, f, c = diff(got["merged"], R.Tower(W).forward(st["patches"], ph, pw))
    print("  merged against the reference without the engine's roundings: "
          "|d|/|x| %.2e  min cos %.6f" % (f, c))
    if Whf is not None:
        a, r, f, c = diff(got["merged"], R.Tower(Whf).forward(st["patches"], ph, pw))
        print("  merged against the bf16 checkpoint in float64:              "
              "|d|/|x| %.2e  min cos %.6f" % (f, c))
    return bad


def against_transformers(hf_dir, images, cfg):
    """The preprocessing against transformers' processor, and the reference
    tower against transformers' own, both on the processor's pixels."""
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import \
        Qwen2VLImageProcessorPil
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    full = AutoConfig.from_pretrained(hf_dir)
    if full.model_type == "cohere_compass":
        from transformers.models.cohere_compass.modeling_cohere_compass import \
            CohereCompassVisionModel as VisionModel
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import \
            Qwen3_5VisionModel as VisionModel
    vc = full.vision_config
    vc._attn_implementation = "eager"
    tower = VisionModel(vc).float().eval()
    Whf = R.HfVision(hf_dir, cfg["min_tokens"], cfg["max_tokens"])
    sd = {}
    for n in Whf.st.index:
        if n.startswith(R.HF):
            shape = Whf.st.shape(n)
            sd[n[len(R.HF):]] = torch.from_numpy(
                Whf.st.rows(n, 0, 1, cols=int(np.prod(shape))).reshape(shape)
                .astype(np.float32))
    tower.load_state_dict(sd)
    f = cfg["patch"] * cfg["merge"]
    bad = 0
    print("against transformers (%s):" % os.path.basename(os.path.normpath(hf_dir)))
    for image in images:
        rgb = R.read_ppm(image)
        proc = Qwen2VLImageProcessorPil(
            min_pixels=cfg["min_tokens"] * f * f, max_pixels=cfg["max_tokens"] * f * f,
            patch_size=cfg["patch"], temporal_patch_size=Whf.cfg["temporal"],
            merge_size=cfg["merge"], image_mean=cfg["mean"], image_std=cfg["std"])
        o = proc(images=[rgb], return_tensors="np")
        pv, thw = o["pixel_values"], o["image_grid_thw"]
        small, patches, (ph, pw) = R.preprocess(rgb, cfg)
        mine = R.patchify(R.normalise(small, cfg["mean"], cfg["std"]), cfg["patch"],
                          cfg["merge"], temporal=Whf.cfg["temporal"])
        if (int(thw[0, 1]), int(thw[0, 2])) != (ph, pw):
            print("  FAIL %s: grid %s against %dx%d" % (os.path.basename(image),
                                                       thw.tolist(), ph, pw))
            bad += 1
            continue
        pa = diff(mine, pv)[0]
        with torch.no_grad():
            o = tower(torch.from_numpy(pv).float(), torch.from_numpy(thw))
        ref = o.pooler_output.numpy()
        folded = pv.reshape(pv.shape[0], 3, Whf.cfg["temporal"], -1)[:, :, 0].reshape(pv.shape[0], -1)
        st = {}
        a, r = diff(R.Tower(Whf).forward(folded, ph, pw, st), ref)[:2]
        # DeepStack's sets, each against transformers' own
        for k, d in enumerate(getattr(o, "deepstack_features", None) or ()):
            r = max(r, diff(st["deep%d" % k], d.numpy())[1])
        ok = pa < 1e-6 and r < 1e-4
        bad += not ok
        print("  %s: pixels max abs %.1e against the processor; tower max abs %.3e "
              "max rel %.3e against %s fp32%s"
              % (os.path.basename(image), pa, a, r, VisionModel.__name__
                 + (" (merged and DeepStack rows)" if Whf.cfg.get("deep") else ""),
                 "" if ok else "  FAIL"))
    return bad, Whf


def against_transformers_gemma(hf_dir, images, cfg):
    """The same two for Gemma 4's tower: the PIL processor's pixels, and
    Gemma4VisionModel then Gemma4MultimodalEmbedder on them, against the
    reference on the bf16 checkpoint."""
    import torch
    from PIL import Image
    from transformers import AutoConfig
    from transformers.models.gemma4.image_processing_pil_gemma4 import Gemma4ImageProcessorPil
    from transformers.models.gemma4.modeling_gemma4 import (Gemma4MultimodalEmbedder,
                                                            Gemma4VisionModel)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    try:
        full = AutoConfig.from_pretrained(hf_dir)
    except ValueError as e:
        # EmbeddingGemma 2 needs a newer transformers than Gemma 4 does
        print("against transformers: skipped, this transformers cannot read %s (%s)"
              % (os.path.basename(os.path.normpath(hf_dir)), str(e).splitlines()[0][:80]))
        return 0, None
    vc = full.vision_config
    vc._attn_implementation = "eager"
    tower = Gemma4VisionModel(vc).float().eval()
    emb = Gemma4MultimodalEmbedder(vc, full.text_config).float().eval()
    Whf = G.HfVision(hf_dir, cfg["max_tokens"])
    sdt, sde = {}, {}
    for n in Whf.st.index:
        for pre, sd in ((Whf.T, sdt), (Whf.E, sde)):
            if n.startswith(pre):
                shape = Whf.st.shape(n)
                k = int(np.prod(shape)) if shape else 1
                sd[n[len(pre):]] = torch.from_numpy(
                    Whf.st.rows(n, 0, 1, cols=k).reshape(shape).astype(np.float32).copy())
    tower.load_state_dict(sdt)
    emb.load_state_dict(sde)
    proc = Gemma4ImageProcessorPil(max_soft_tokens=cfg["max_tokens"], patch_size=cfg["patch"],
                                   pooling_kernel_size=cfg["pool"])
    bad = 0
    print("against transformers (%s):" % os.path.basename(os.path.normpath(hf_dir)))
    for image in images:
        rgb = G.read_ppm(image)
        o = proc(images=[Image.fromarray(rgb)], return_tensors="np")
        pv, pos = o["pixel_values"], o["image_position_ids"]
        small, patches, (ph, pw) = G.preprocess(rgb, cfg)
        n = ph * pw
        if int((pos[0, :, 0] >= 0).sum()) != n:
            print("  FAIL %s: the processor makes %d patches, the reference %d"
                  % (os.path.basename(image), int((pos[0, :, 0] >= 0).sum()), n))
            bad += 1
            continue
        # the processor stops at q / 255; the model's 2 x - 1 is the reference's too
        pa = diff(patches, (np.float32(2) * (pv[0, :n] - np.float32(0.5))))[0]
        with torch.no_grad():
            hid = tower(torch.from_numpy(pv).float(), torch.from_numpy(pos)).last_hidden_state
            ref = emb(hid).numpy().reshape(-1, emb.text_hidden_size)
        a, r = diff(G.Tower(Whf).forward(patches, ph, pw), ref)[:2]
        ok = pa == 0 and r < 1e-4
        bad += not ok
        print("  %s: pixels max abs %.1e against the processor; tower max abs %.3e "
              "max rel %.3e against Gemma4VisionModel + Gemma4MultimodalEmbedder fp32%s"
              % (os.path.basename(image), pa, a, r, "" if ok else "  FAIL"))
    return bad, Whf


# LFM2.5-VL: a picture is one crop or several (tiles and a thumbnail), so the
# stages are the first crop's, and "run" is the whole run of rows - every
# crop's, with the tile markers' token rows between them - which a tiled
# picture checks at the image budget 2816, the checkpoint's own tiling.
LFM2_TILED = 2816


def check_lfm2(model, image, visenc, W, Whf, budget):
    name = os.path.basename(image)
    rgb = LV.read_ppm(image)
    i8 = any(t in Q.I8_TYPES for k, t in W.types.items() if k.startswith("v."))
    st = {}
    run, L = LV.encode(W, rgb, budget, kv_f16=True, act8=True, stages=st)
    p, Lyr = W.cfg["patch"], W.cfg["n_layers"]
    ph, pw = st["pixels"].shape[0] // p, st["pixels"].shape[1] // p
    stages = ["patches", "embed", "block0", "block%d" % (Lyr // 2), "block%d" % (Lyr - 1),
              "merged", "run"]
    st["run"] = run
    tiled = "%dx%d tiles + " % L["tiles"] if L["tiles"] else ""
    print("%s: %dx%d -> %s%dx%d, %d rows in the run (budget %d)"
          % (name, rgb.shape[1], rgb.shape[0], tiled, L["thumb"][0], L["thumb"][1],
             run.shape[0], budget))
    want = (1, run.shape[0]) if L["tiles"] else (L["thumb"][1] // 32, L["thumb"][0] // 32)
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([visenc, model, image, "--dump", d, "--budget", str(budget)],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("visenc failed on %s:\n%s%s" % (image, r.stdout, r.stderr))
        line = r.stdout.splitlines()[0]
        gw, gh = (int(v) for v in line.split("->")[1].split()[0].split("x"))
        dig = int(line.rsplit("digest", 1)[1].strip(), 16)
        got = {k[:-4]: load_bin(os.path.join(d, k)) for k in os.listdir(d)}
    bad = 0
    if (gh, gw) != want:
        print("  FAIL grid: C %dx%d, reference %dx%d" % (gw, gh, want[1], want[0]))
        return 1
    rdig = LV.digest(st["crops"])
    if dig != rdig:
        print("  FAIL digest: C %016x, reference %016x" % (dig, rdig))
        bad += 1
    bad += compare("the engine's path, against the reference with its roundings:",
                   got, st, stages, TOL_I8 if i8 else TOL_F32)
    a, r, f, c = diff(got["merged"], LV.Tower(W).forward(st["patches"], ph, pw))
    print("  merged against the reference without the engine's roundings: "
          "|d|/|x| %.2e  min cos %.6f" % (f, c))
    if Whf is not None:
        a, r, f, c = diff(got["merged"], LV.Tower(Whf).forward(st["patches"], ph, pw))
        print("  merged against the bf16 checkpoint in float64:              "
              "|d|/|x| %.2e  min cos %.6f" % (f, c))
    return bad


def against_transformers_lfm2(hf_dir, images, cfg):
    """The pixels against transformers' Lfm2VlImageProcessor (torchvision's
    uint8 resize, which rounds Pillow's filter differently: counted, not
    failed), the layout against its tiles and token counts, and the
    reference tower against Siglip2VisionModel + Lfm2VlMultiModalProjector
    in float32 on the processor's own pixels."""
    import json
    import torch
    from transformers import AutoConfig
    try:
        from transformers.models.lfm2_vl.image_processing_lfm2_vl import Lfm2VlImageProcessor
    except ImportError as e:
        print("against transformers: skipped (%s)" % str(e).splitlines()[0][:80])
        return 0, LV.HfVision(hf_dir, cfg["max_tokens"])
    from transformers.models.lfm2_vl.modeling_lfm2_vl import Lfm2VlMultiModalProjector
    from transformers.models.siglip2.modeling_siglip2 import Siglip2VisionModel
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    full = AutoConfig.from_pretrained(hf_dir)
    vc = full.vision_config
    vc._attn_implementation = "eager"
    tower = Siglip2VisionModel(vc).float().eval()
    proj = Lfm2VlMultiModalProjector(full).float().eval()
    Whf = LV.HfVision(hf_dir, cfg["max_tokens"])
    sdt, sdp = {}, {}
    for n in Whf.st.index:
        for pre, sd in ((LV.HF, sdt), (LV.PROJ, sdp)):
            if n.startswith(pre):
                shape = Whf.st.shape(n)
                sd[n[len(pre):]] = torch.from_numpy(
                    Whf.st.rows(n, 0, 1, cols=int(np.prod(shape))).reshape(shape)
                    .astype(np.float32).copy())
    tower.load_state_dict(sdt)
    proj.load_state_dict(sdp)
    pp = json.load(open(os.path.join(hf_dir, "processor_config.json")))["image_processor"]
    pp.pop("image_processor_type", None)
    proc = Lfm2VlImageProcessor(**pp)
    bad = 0
    print("against transformers (%s), the processor's tiling (budget %d):"
          % (os.path.basename(os.path.normpath(hf_dir)), LFM2_TILED))
    for image in images:
        rgb = LV.read_ppm(image)
        o = proc(images=[[torch.from_numpy(rgb).permute(2, 0, 1)]], return_tensors="pt",
                 return_row_col_info=True)
        pv, mask, ss = o["pixel_values"], o["pixel_attention_mask"], o["spatial_shapes"]
        L, parts = LV.preprocess(rgb, dict(Whf.cfg, max_tokens=LFM2_TILED))
        r_, c_ = int(o["image_rows"][0]), int(o["image_cols"][0])
        hf_tiles = (c_, r_) if r_ * c_ > 1 else None
        th, tw = (int(x) for x in o["image_sizes"][0])
        if hf_tiles != L["tiles"] or (tw, th) != L["thumb"] or pv.shape[0] != len(parts):
            print("  FAIL %s: transformers %s tiles, %dx%d, %d crops; the reference %s, %s, %d"
                  % (os.path.basename(image), hf_tiles, tw, th, pv.shape[0], L["tiles"],
                     L["thumb"], len(parts)))
            bad += 1
            continue
        with torch.no_grad():
            hid = tower(pixel_values=pv, spatial_shapes=ss,
                        pixel_attention_mask=mask).last_hidden_state
        worst, moved, total = 0.0, 0, 0
        for i, (small, _, (ph, pw)) in enumerate(parts):
            n = int(mask[i].sum())
            x = pv[i, :n].numpy().reshape(ph, pw, 16, 16, 3).transpose(0, 2, 1, 3, 4)
            x = x.reshape(ph * 16, pw * 16, 3)
            q = np.clip(np.rint(x * 127.5 + 127.5), 0, 255).astype(np.uint8)
            moved += int((q != small).sum())
            total += q.size
            mine = LV.patchify(LV.normalise(q, cfg["mean"], cfg["std"]), 16, 2)
            with torch.no_grad():
                ref = proj(hid[i, :n].reshape(1, ph, pw, -1)).reshape(-1, proj.linear_2.out_features)
            worst = max(worst, diff(LV.Tower(Whf).forward(mine, ph, pw), ref.numpy())[1])
        ok = worst < 1e-4
        bad += not ok
        print("  %s: %s%d crops; pixels %.3f%% a level off torchvision's; tower max rel %.2e "
              "against Siglip2VisionModel + Lfm2VlMultiModalProjector fp32%s"
              % (os.path.basename(image), "%dx%d tiles, " % L["tiles"] if L["tiles"] else "",
                 len(parts), 100.0 * moved / total, worst, "" if ok else "  FAIL"))
    return bad, Whf


def against_transformers_lfm3(hf_dir, images, cfg):
    """The pixels against the checkpoint's Lfm3VlImageProcessor (torchvision's
    resize, which rounds Pillow's filter differently: counted, not failed),
    and the reference tower against its Lfm3VlVisionModel +
    Lfm3VlMultiModalProjector in float32 on the processor's own pixels. Both
    are the checkpoint's code, run from the directory the operator already
    downloaded and converted (nothing is fetched); a transformers that cannot
    import it gets a line instead."""
    import torch
    Whf = L3.HfVision(hf_dir, cfg["max_tokens"])
    try:
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        full = AutoConfig.from_pretrained(hf_dir, trust_remote_code=True)
        VM = get_class_from_dynamic_module("modeling_lfm3_vl.Lfm3VlVisionModel", hf_dir)
        PJ = get_class_from_dynamic_module("modeling_lfm3_vl.Lfm3VlMultiModalProjector", hf_dir)
        IP = get_class_from_dynamic_module("image_processing_lfm3_vl.Lfm3VlImageProcessor", hf_dir)
    except Exception as e:      # an ImportError or a missing name, depending on the release
        print("against transformers: skipped, this transformers cannot run the checkpoint's "
              "code (%s)" % str(e).splitlines()[0][:100])
        return 0, Whf
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    vc = full.vision_config
    vc._attn_implementation = "eager"
    tower = VM(vc).float().eval()
    proj = PJ(full).float().eval()
    sdt, sdp = {}, {}
    for n in Whf.st.index:
        for pre, sd in ((L3.HF, sdt), (L3.PROJ, sdp)):
            if n.startswith(pre):
                shape = Whf.st.shape(n)
                sd[n[len(pre):]] = torch.from_numpy(
                    Whf.st.rows(n, 0, 1, cols=int(np.prod(shape))).reshape(shape)
                    .astype(np.float32).copy())
    tower.load_state_dict(sdt)
    proj.load_state_dict(sdp)
    f = cfg["patch"] * cfg["merge"]
    proc = IP(size={"shortest_edge": cfg["min_tokens"] * f * f,
                    "longest_edge": cfg["max_tokens"] * f * f})
    bad = 0
    print("against transformers (%s):" % os.path.basename(os.path.normpath(hf_dir)))
    for image in images:
        rgb = L3.read_ppm(image)
        o = proc(images=[torch.from_numpy(rgb).permute(2, 0, 1)], return_tensors="pt")
        pv, thw = o["pixel_values"], o["image_grid_thw"]
        small, _, (ph, pw) = L3.preprocess(rgb, cfg)
        if (int(thw[0, 1]), int(thw[0, 2])) != (ph, pw):
            print("  FAIL %s: grid %s against %dx%d" % (os.path.basename(image), thw.tolist(), ph, pw))
            bad += 1
            continue
        # back to bytes from the first frame: (q - 127.5) / 127.5 rounds back to q
        p, m = cfg["patch"], cfg["merge"]
        x = pv.numpy().reshape(ph // m, pw // m, m, m, 3, cfg["frames"], p, p)[..., 0, :, :]
        x = x.transpose(4, 0, 2, 5, 1, 3, 6).reshape(3, ph * p, pw * p).transpose(1, 2, 0)
        q = np.clip(np.rint(x * 127.5 + 127.5), 0, 255).astype(np.uint8)
        moved = int((q != small).sum())
        with torch.no_grad():
            ref = proj(tower(pv.float(), thw).last_hidden_state).numpy()
        a, r = diff(L3.Tower(Whf).forward(pv.numpy().astype(np.float64), ph, pw), ref)[:2]
        ok = r < 1e-4
        bad += not ok
        print("  %s: pixels %.3f%% a level off torchvision's; tower max abs %.3e max rel %.3e "
              "against Lfm3VlVisionModel + Lfm3VlMultiModalProjector fp32%s"
              % (os.path.basename(image), 100.0 * moved / q.size, a, r, "" if ok else "  FAIL"))
    return bad, Whf


def main_lfm3(a, images):
    W = L3.PnfVision(a.model)
    types = sorted({pnf.TYPE_NAMES[t] for k, t in W.types.items() if k.startswith("v.l")})
    print("== visionenc %s: tower %s, budget %d tokens"
          % (a.model, "/".join(types), W.cfg["max_tokens"]))
    bad = 0
    Whf = None
    if a.hf_dir:
        b, Whf = against_transformers_lfm3(a.hf_dir, images, W.cfg)
        bad += b
    for im in images:
        bad += check(a.model, im, a.visenc, W, Whf)
    # the large picture again past the budget, as a phone's photograph is
    # with --image-tokens 1024
    bad += check(a.model, images[2], a.visenc, W, Whf, 1024)
    return bad


def main_lfm2(a, images):
    W = LV.PnfVision(a.model)
    types = sorted({pnf.TYPE_NAMES[t] for k, t in W.types.items() if k.startswith("v.l")})
    print("== visionenc %s: tower %s, budget %d tokens"
          % (a.model, "/".join(types), W.cfg["max_tokens"]))
    bad = 0
    Whf = None
    if a.hf_dir:
        b, Whf = against_transformers_lfm2(a.hf_dir, images, W.cfg)
        bad += b
    for im in images:
        bad += check_lfm2(a.model, im, a.visenc, W, Whf, W.cfg["max_tokens"])
    # the large picture again at the checkpoint's tiling: markers and tiles
    bad += check_lfm2(a.model, images[2], a.visenc, W, Whf, LFM2_TILED)
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model")
    ap.add_argument("hf_dir", nargs="?")
    ap.add_argument("--image", action="append", default=[], help="another PPM to check")
    ap.add_argument("--visenc", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     "visenc"))
    a = ap.parse_args()
    p = pnf.Pnf(a.model)
    if "v.n_layers" not in p.params:
        print("visionenc: %s has no vision tower - skipping" % a.model)
        return 0
    global R
    if p.arch == "lfm2":
        # v.tower: LFM2.5-VL's SigLIP2 (0) or LFM3-VL's own (1)
        lfm3 = p.params.get("v.tower", 0) == L3.TOWER
        R = L3 if lfm3 else Q
        with tempfile.TemporaryDirectory() as d:
            bad = (main_lfm3 if lfm3 else main_lfm2)(a, synth_images(d) + a.image)
        print("visionenc: %s" % ("ok" if not bad else "%d FAILED" % bad))
        return 1 if bad else 0
    gemma = p.arch == "gemma4"
    R = G if gemma else Q
    W = R.PnfVision(a.model)
    types = sorted({pnf.TYPE_NAMES[t] for k, t in W.types.items() if k.startswith("v.l")})
    print("== visionenc %s: tower %s, budget %d tokens"
          % (a.model, "/".join(types), W.cfg["max_tokens"]))
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        images = synth_images(d) + a.image
        Whf = None
        if a.hf_dir:
            b, Whf = (against_transformers_gemma if gemma else against_transformers)(
                a.hf_dir, images, W.cfg)
            bad += b
        for im in images:
            bad += check(a.model, im, a.visenc, W, Whf)
    print("visionenc: %s" % ("ok" if not bad else "%d FAILED" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
