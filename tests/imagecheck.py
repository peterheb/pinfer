#!/usr/bin/env python3
"""Hold the engine's picture reader to Pillow, and to transformers.

    python3 tests/imagecheck.py tests/imagecheck [--hf ~/pinfer-models/dl/Qwen3.5-0.8B]
                                [--model qwen3.5-0.8b.pnf] [--photos DIR ...]
                                [--keep DIR]

The fixtures are made here, small, so the check needs no files: JPEGs from
Pillow's encoder (libjpeg-turbo) - baseline at 4:4:4, 4:2:2, 4:2:0 and
4:4:0, progressive, restart markers, gray, CMYK and YCCK, the extremes of
quality, each EXIF orientation in both byte orders - and PNGs from a writer
below that Pillow's does not limit: every colour type at every bit depth,
palettes with and without tRNS, tRNS on gray and RGB, Adam7, all five
filters, the IDAT split across chunks. Odd sizes, so no edge is a whole
block. 4:4:0 and YCCK are ones libjpeg's API will not write through Pillow:
4:4:0 is a 4:2:2 file whose frame header says 1x2 instead of 2x1 (the same
four blocks to an MCU, so the scan still decodes - to scrambled blocks,
which both decoders must scramble alike), YCCK a CMYK file whose Adobe
marker says transform 2.

For each, ./tests/imagecheck reads it as --image does and the pixels are
held, byte for byte, to what the model's processor is shown -
transformers' load_image, which is PIL.ImageOps.exif_transpose and then
convert("RGB") - with two exceptions that are pinfer's on purpose:

  * real alpha (a PNG with an alpha channel or tRNS): pinfer lays the
    picture on white (core/image.c says why), so it is held to Pillow's
    paste onto white instead, and how many pixels that changes against
    transformers is printed;
  * 16-bit gray PNG: udecode keeps each sample's high byte, as libpng's
    strip_16 does, where Pillow's I;16 -> RGB clips at 255. Held to the
    high byte; the difference from Pillow is printed.

Then each through the encoder's resize (imagecheck --smart, at the file's
budget: --model, or Qwen3.5's 64-256 tokens) against Pillow's own bicubic
resize of the reference, with the prefix cache's digest.

--hf adds transformers itself: load_image on the original file, then
Qwen2VLImageProcessor's pixel_values, on its PIL backend and, when
torchvision imports, its torchvision one - the one AutoImageProcessor
picks by default when torchvision is installed. Each is compared to what
pinfer would feed the tower (the same normalisation of its resized
pixels), and so are the photographs under --photos. Expect the PIL backend
exact apart from the two exceptions; the torchvision backend resizes with
its own bicubic and is reported, not held.

Exit status 1 on any difference that is not one of the exceptions.
"""
import argparse
import io
import os
import struct
import subprocess
import sys
import tempfile
import zlib

import warnings

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from pinfer_tools import ref_qwen35_vision as R                 # noqa: E402

# Pillow warns that a palette with tRNS "should be converted to RGBA", which
# is what reading it on white does
warnings.filterwarnings("ignore", "Palette images with Transparency")

# ----------------------------------------------------------- the PNGs ----

def _chunk(kind, data):
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))


def _filter(raw, prior, bpp, f):
    """One scanline, filter type f, from the raw bytes of it and the row above."""
    z = np.zeros(bpp, np.int32)
    a = np.concatenate([z, raw])[:len(raw)]                     # left
    b = prior                                                   # above
    c = np.concatenate([z, prior])[:len(raw)]                   # above left
    if f == 0:
        out = raw
    elif f == 1:
        out = raw - a
    elif f == 2:
        out = raw - b
    elif f == 3:
        out = raw - (a + b) // 2
    else:
        p = a + b - c
        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
        pred = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))
        out = raw - pred
    return bytes([f]) + (out & 0xFF).astype(np.uint8).tobytes()


def _rows(samples, depth):
    """[h][w][ch] samples -> per-row raw bytes at `depth` bits a sample."""
    h, w, ch = samples.shape
    out = []
    for y in range(h):
        s = samples[y].reshape(-1).astype(np.uint32)
        if depth == 16:
            r = np.stack([s >> 8, s & 0xFF], -1).reshape(-1)
        elif depth == 8:
            r = s
        else:
            per = 8 // depth
            pad = (-len(s)) % per
            s = np.concatenate([s, np.zeros(pad, np.uint32)]).reshape(-1, per)
            r = np.zeros(len(s), np.uint32)
            for k in range(per):
                r |= s[:, k] << (8 - depth * (k + 1))
        out.append(r.astype(np.int32))
    return out


ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def png(samples, ctype, depth, plte=None, trns=None, interlace=False, exif=None):
    """A PNG of [h][w][ch] samples, every filter in turn, the IDAT in two chunks."""
    h, w, ch = samples.shape
    bpp = max(1, ch * depth // 8)
    passes = ADAM7 if interlace else [(0, 0, 1, 1)]
    raw = b""
    k = 0
    for sx, sy, dx, dy in passes:
        sub = samples[sy::dy, sx::dx]
        if not sub.size:
            continue
        prior = None
        for r in _rows(sub, depth):
            prior = np.zeros_like(r) if prior is None else prior
            raw += _filter(r, prior, bpp, k % 5)
            prior = r
            k += 1
    z = zlib.compress(raw, 9)
    out = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0,
                                                              1 if interlace else 0))
    if plte is not None:
        out += _chunk(b"PLTE", bytes(np.asarray(plte, np.uint8).reshape(-1)))
    if trns is not None:
        out += _chunk(b"tRNS", trns)
    if exif is not None:
        out += _chunk(b"eXIf", exif)
    half = len(z) // 2
    return out + _chunk(b"IDAT", z[:half]) + _chunk(b"IDAT", z[half:]) + _chunk(b"IEND", b"")


def png_fixtures(rng):
    h, w = 23, 37
    y, x = np.mgrid[0:h, 0:w]
    out = {}
    for d in (1, 2, 4, 8, 16):
        top = (1 << d) - 1
        g = ((x * 7 + y * 3) % (top + 1) if d < 8 else (x * 997 + y * 6151 + rng.integers(0, 64, (h, w))) % (top + 1))
        out["png_gray%d" % d] = (png(g[..., None], 0, d), "opaque" if d < 16 else "gray16")
    g8 = (x * 7 + y * 11) % 256
    out["png_gray8_trns"] = (png(g8[..., None], 0, 8, trns=struct.pack(">H", 77)), "alpha")
    for d in (8, 16):
        top = (1 << d) - 1
        g = rng.integers(0, top + 1, (h, w))
        a = (x * top // (w - 1))
        out["png_ga%d" % d] = (png(np.stack([g, a], -1), 4, d), "alpha")
        rgb = rng.integers(0, top + 1, (h, w, 3))
        out["png_rgb%d" % d] = (png(rgb, 2, d), "opaque")
        out["png_rgba%d" % d] = (png(np.concatenate([rgb, a[..., None]], -1), 6, d), "alpha")
    rgb8 = np.stack([x * 6 % 256, y * 11 % 256, (x ^ y) * 9 % 256], -1)
    out["png_rgb8_trns"] = (png(rgb8, 2, 8, trns=struct.pack(">HHH", *rgb8[5, 7])), "alpha")
    for d in (1, 2, 4, 8):
        n = 1 << d
        plte = rng.integers(0, 256, (n, 3))
        idx = (x * 5 + y * 3) % n
        out["png_pal%d" % d] = (png(idx[..., None], 3, d, plte=plte), "opaque")
    plte = rng.integers(0, 256, (200, 3))
    idx = (x * 13 + y * 7) % 200
    out["png_pal8_trns"] = (png(idx[..., None], 3, 8, plte=plte,
                                trns=bytes(rng.integers(0, 256, 120).astype(np.uint8))), "alpha")
    # Adam7, at a size whose passes are all partial
    hh, ww = 29, 33
    rgb = rng.integers(0, 256, (hh, ww, 3))
    a = rng.integers(0, 256, (hh, ww, 1))
    out["png_rgb8_adam7"] = (png(rgb, 2, 8, interlace=True), "opaque")
    out["png_rgba8_adam7"] = (png(np.concatenate([rgb, a], -1), 6, 8, interlace=True), "alpha")
    out["png_pal4_adam7"] = (png(rng.integers(0, 16, (hh, ww, 1)), 3, 4, plte=rng.integers(0, 256, (16, 3)),
                                 interlace=True), "opaque")
    out["png_ga16_adam7"] = (png(rng.integers(0, 65536, (hh, ww, 2)), 4, 16, interlace=True), "alpha")
    out["png_gray16_adam7"] = (png(rng.integers(0, 65536, (hh, ww, 1)), 0, 16, interlace=True), "gray16")
    # every (colour, alpha) pair once: the composite's rounding, all of it
    c, al = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    out["png_rgba8_every_pair"] = (png(np.stack([c, 255 - c, c, al], -1), 6, 8), "alpha")
    # an orientation in an eXIf chunk, which Pillow's exif_transpose obeys
    # and udecode does not report (orientation is 1 for every PNG)
    out["png_exif6"] = (png(rgb8, 2, 8, exif=exif(6)[6:]), "unturned")
    return out


# ---------------------------------------------------------- the JPEGs ----

def exif(orientation, big_endian=False):
    """An APP1 Exif payload whose IFD0 holds Orientation and nothing else."""
    e = ">" if big_endian else "<"
    tiff = (b"MM\x00\x2a" if big_endian else b"II\x2a\x00") + struct.pack(e + "I", 8)
    tiff += struct.pack(e + "H", 1) + struct.pack(e + "HHI", 0x0112, 3, 1)
    tiff += struct.pack(e + "H", orientation) + b"\x00\x00" + struct.pack(e + "I", 0)
    return b"Exif\x00\x00" + tiff


def jpeg(img, **kw):
    b = io.BytesIO()
    img.save(b, "JPEG", **kw)
    return b.getvalue()


def sof(data):
    """Offset of the frame header's marker."""
    i = 2
    while True:
        assert data[i] == 0xFF
        m, n = data[i + 1], struct.unpack(">H", data[i + 2:i + 4])[0]
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            return i
        i += 2 + n


def as_440(data, w, h):
    """A 4:2:2 file (Y 2x1) relabelled 4:4:0 (Y 1x2) at w x h: the same four
    blocks an MCU, now stacked instead of side by side."""
    d = bytearray(data)
    i = sof(d)
    d[i + 5:i + 9] = struct.pack(">HH", h, w)
    assert d[i + 11] == 0x21
    d[i + 11] = 0x12
    return bytes(d)


def as_ycck(data):
    d = bytearray(data)
    i = d.find(b"Adobe")
    assert i > 0 and d[i + 11] == 0
    d[i + 11] = 2
    return bytes(d)


def as_sof(data, marker):
    d = bytearray(data)
    d[sof(d) + 1] = marker
    return bytes(d)


def jpeg_fixtures(rng):
    h, w = 45, 61
    y, x = np.mgrid[0:h, 0:w]
    a = np.stack([x * 255 // (w - 1), y * 255 // (h - 1), ((x // 6 + y // 6) % 2) * 180 + 40], -1)
    a = (a + rng.integers(-20, 21, a.shape)).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    out = {}
    for ss, name in ((0, "444"), (1, "422"), (2, "420")):
        out["jpeg_base_%s" % name] = (jpeg(im, quality=90, subsampling=ss), "opaque")
    big = Image.fromarray(np.tile(a, (1, 2, 1))[:32, :64])
    out["jpeg_base_440"] = (as_440(jpeg(big, quality=90, subsampling=1), 29, 61), "opaque")
    out["jpeg_prog_420"] = (jpeg(im, quality=85, subsampling=2, progressive=True), "opaque")
    out["jpeg_prog_444"] = (jpeg(im, quality=95, subsampling=0, progressive=True), "opaque")
    out["jpeg_restart_420"] = (jpeg(im, quality=90, subsampling=2, restart_marker_blocks=3), "opaque")
    out["jpeg_q100_444"] = (jpeg(im, quality=100, subsampling=0), "opaque")
    out["jpeg_q5_420"] = (jpeg(im, quality=5, subsampling=2), "opaque")
    out["jpeg_gray"] = (jpeg(im.convert("L"), quality=90), "opaque")
    out["jpeg_gray_prog"] = (jpeg(im.convert("L"), quality=90, progressive=True), "opaque")
    cmyk = jpeg(im.convert("CMYK"), quality=90)
    out["jpeg_cmyk"] = (cmyk, "opaque")
    out["jpeg_cmyk_prog"] = (jpeg(im.convert("CMYK"), quality=90, progressive=True), "opaque")
    out["jpeg_ycck"] = (as_ycck(cmyk), "opaque")
    for o in range(1, 9):
        out["jpeg_orient%d" % o] = (jpeg(im, quality=90, subsampling=2, exif=exif(o)), "opaque")
    for o in (3, 6, 8):
        out["jpeg_orient%d_be" % o] = (jpeg(im, quality=90, subsampling=2, exif=exif(o, True)),
                                       "opaque")
    out["jpeg_orient6_prog"] = (jpeg(im, quality=90, progressive=True, exif=exif(6)), "opaque")
    out["jpeg_orient9"] = (jpeg(im, quality=90, exif=exif(9)), "opaque")
    # orientation in XMP and not in EXIF: Pillow's getexif reads it there,
    # udecode only reads the EXIF tag
    xmp = (b"http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF "
           b"xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description "
           b"xmlns:tiff=\"http://ns.adobe.com/tiff/1.0/\" tiff:Orientation=\"6\"/></rdf:RDF>"
           b"</x:xmpmeta>")
    base = jpeg(im, quality=90)
    out["jpeg_xmp_orient6"] = (base[:2] + b"\xff\xe1" + struct.pack(">H", len(xmp) + 2) + xmp
                               + base[2:], "unturned")
    base = jpeg(im, quality=90)
    out["jpeg_arith"] = (as_sof(base, 0xC9), "refuse:does not read")
    out["jpeg_lossless"] = (as_sof(base, 0xC3), "refuse:does not read")
    out["jpeg_cut"] = (base[:len(base) // 3], "refuse:damaged or cut short")
    out["webp"] = (b"RIFF\x24\x00\x00\x00WEBPVP8 " + bytes(32), "refuse:a WebP")
    return out


# ------------------------------------------------------------- checks ----

def has_alpha(im):
    return im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info


def on_white(im):
    """Pillow's own paste onto white, through the alpha it reads."""
    rgba = im.convert("RGBA")
    out = Image.new("RGB", rgba.size, (255, 255, 255))
    out.paste(rgba, mask=rgba.getchannel("A"))
    return np.asarray(out)


def references(path, kind):
    """(what pinfer must give, what transformers' load_image gives)."""
    im = ImageOps.exif_transpose(Image.open(path))
    tf = np.asarray(im.convert("RGB"))
    if kind == "alpha":
        return on_white(im), tf
    if kind == "gray16":
        hi = (np.asarray(im).astype(np.uint32) >> 8).astype(np.uint8)
        return np.repeat(hi[..., None], 3, -1), tf
    if kind == "unturned":
        return np.asarray(Image.open(path).convert("RGB")), tf
    return tf, tf


def run(tool, src, dst, *args):
    r = subprocess.run([tool, src, dst] + [str(a) for a in args], capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def geometry(model):
    cfg = dict(patch=16, merge=2, min_tokens=64, max_tokens=256, mean=[0.5] * 3, std=[0.5] * 3)
    if model:
        cfg = R.PnfVision(model).cfg
    f = cfg["patch"] * cfg["merge"]
    return cfg, cfg["min_tokens"] * f * f, cfg["max_tokens"] * f * f, f


def pixel_values(small, cfg):
    """What the engine feeds the tower, in the processor's layout (temporal 2)."""
    return R.patchify(R.normalise(small, cfg["mean"], cfg["std"]), cfg["patch"], cfg["merge"],
                      temporal=2)


def processors(hf, cfg, lo, hi):
    """Qwen2VLImageProcessor on each backend that imports, as the checkpoint
    configures it, at the engine's pixel budget. Named directly, because
    AutoImageProcessor (transformers 5.17) will not load at all without
    torchvision, and with it picks the torchvision backend."""
    out = []
    from transformers.models.qwen2_vl import image_processing_pil_qwen2_vl as P
    out.append(("pil", P.Qwen2VLImageProcessorPil.from_pretrained(hf, min_pixels=lo, max_pixels=hi)))
    try:
        from transformers.models.qwen2_vl import image_processing_qwen2_vl as T
        out.append(("torchvision", T.Qwen2VLImageProcessor.from_pretrained(
            hf, min_pixels=lo, max_pixels=hi)))
    except Exception as e:                           # noqa: BLE001 - no torchvision
        print("  (no torchvision backend: %s)" % str(e).strip().splitlines()[0][:70])
    return out


def against_processor(name, path, small, kind, procs, cfg, bad, report):
    from transformers.image_utils import load_image
    pil = load_image(path)
    for backend, p in procs:
        o = p(images=[pil], return_tensors="np")
        pv, thw = o["pixel_values"], o["image_grid_thw"]
        gh, gw = int(thw[0, 1]), int(thw[0, 2])
        if (gh * cfg["patch"], gw * cfg["patch"]) != small.shape[:2]:
            if kind == "opaque":
                print("  FAIL %s [%s]: grid %dx%d, pinfer resized to %dx%d"
                      % (name, backend, gw, gh, small.shape[1], small.shape[0]))
                bad.append(name)
            else:                                    # turned one way and not the other
                report.setdefault(backend, []).append((name, kind, pv.size, 255, pv.size))
            continue
        mine = pixel_values(small, cfg)
        # back to 8-bit values, which is what the two can differ in
        q = np.rint((pv * np.asarray(cfg["std"]).repeat(pv.shape[1] // 3)
                     + np.asarray(cfg["mean"]).repeat(pv.shape[1] // 3)) * 255)
        m = np.rint((mine * np.asarray(cfg["std"]).repeat(mine.shape[1] // 3)
                     + np.asarray(cfg["mean"]).repeat(mine.shape[1] // 3)) * 255)
        dv = int((q != m).sum())
        maxd = int(np.abs(q - m).max())
        fl = float(np.abs(pv - mine).max())
        report.setdefault(backend, []).append((name, kind, dv, maxd, q.size))
        exact = dv == 0 and fl < 1e-6
        if backend == "pil" and kind == "opaque" and not exact:
            print("  FAIL %s [pil]: %d of %d values differ (max %d), float max %.1e"
                  % (name, dv, q.size, maxd, fl))
            bad.append(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tool", help="tests/imagecheck")
    ap.add_argument("--hf", help="the Qwen3.5 checkpoint, for transformers' processor")
    ap.add_argument("--model", help="a .pnf whose budget the resize uses")
    ap.add_argument("--photos", action="append", default=[], help="a directory of JPEG/PNG files")
    ap.add_argument("--keep", help="write the fixtures here instead of a temporary directory")
    a = ap.parse_args()
    cfg, lo, hi, f = geometry(a.model)
    rng = np.random.default_rng(11)
    fixtures = {}
    fixtures.update(jpeg_fixtures(rng))
    fixtures.update(png_fixtures(rng))
    procs = []
    if a.hf:
        try:
            procs = processors(a.hf, cfg, lo, hi)
        except ImportError as e:
            print("imagecheck: no transformers (%s) - skipping the processor" % e)
    bad, report, divergent = [], {}, []
    with tempfile.TemporaryDirectory() as tmp:
        d = a.keep or tmp
        os.makedirs(d, exist_ok=True)
        files = []
        for name, (data, kind) in fixtures.items():
            ext = ".png" if name.startswith("png") else ".webp" if name == "webp" else ".jpg"
            p = os.path.join(d, name + ext)
            with open(p, "wb") as fh:
                fh.write(data)
            files.append((name, p, kind))
        for pd in a.photos:
            for fn in sorted(os.listdir(pd)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    files.append((fn, os.path.join(pd, fn), None))
        out = os.path.join(tmp, "o.ppm")
        n_fix = 0
        for name, path, kind in files:
            rc, so, se = run(a.tool, path, out)
            if kind and kind.startswith("refuse:"):
                want = kind.split(":", 1)[1]
                if rc != 1 or want not in se:
                    print("  FAIL %s: wanted a refusal saying %r, got %d %r" % (name, want, rc, se))
                    bad.append(name)
                else:
                    n_fix += 1
                continue
            if rc:
                print("  FAIL %s: %s" % (name, se))
                bad.append(name)
                continue
            if kind is None:
                im = Image.open(path)
                kind = "alpha" if has_alpha(im) else "gray16" if im.mode.startswith("I;16") else "opaque"
            want, tf = references(path, kind)
            got = R.read_ppm(out)
            if got.shape != want.shape or (got != want).any():
                n = (got != want).any(-1).sum() if got.shape == want.shape else -1
                print("  FAIL %s: %s pixels differ from %s (%s against %s)"
                      % (name, n, "Pillow's paste on white" if kind == "alpha" else
                         "the high byte" if kind == "gray16" else "load_image",
                         got.shape, want.shape))
                bad.append(name)
                continue
            if kind != "opaque":
                ndiff = int((got != tf).any(-1).sum()) if got.shape == tf.shape else -1
                divergent.append((name, kind, ndiff, got.shape[0] * got.shape[1]))
            # the resize, against Pillow's own bicubic of the reference
            rc, so, se = run(a.tool, path, out, "--smart", lo, hi, f)
            if rc:
                print("  FAIL %s resized: %s" % (name, se))
                bad.append(name)
                continue
            W, H, dig = so.split()
            small = R.read_ppm(out)
            ref = np.asarray(Image.fromarray(want).resize((int(W), int(H)), Image.BICUBIC))
            rh, rw = R.smart_resize(want.shape[0], want.shape[1], f, lo, hi)
            if (rh, rw) != small.shape[:2] or (small != ref).any() or int(dig, 16) != R.digest(small):
                print("  FAIL %s resized: %sx%s (smart_resize %dx%d), %d pixels differ from Pillow"
                      % (name, W, H, rw, rh, (small != ref).any(-1).sum() if small.shape == ref.shape else -1))
                bad.append(name)
                continue
            if procs:
                against_processor(name, path, small, kind, procs, cfg, bad, report)
            n_fix += 1
    print("imagecheck: %d files read as Pillow and load_image read them, resized as Pillow resizes"
          % n_fix if not bad else "imagecheck: %d of %d FAILED: %s" % (len(bad), len(files), " ".join(bad)))
    for name, kind, n, tot in divergent:
        if kind == "unturned":
            print("  not turned, %-21s: an orientation udecode does not report, so transformers "
                  "turns it and pinfer does not" % name)
            continue
        print("  by design, %-22s %-6s: %5d of %5d pixels differ from transformers' load_image"
              % (name, kind, n, tot))
    for backend, rows in report.items():
        print("  transformers' %s backend against what pinfer feeds the tower:" % backend)
        for kind in ("opaque", "alpha", "gray16", "unturned"):
            k = [r for r in rows if r[1] == kind]
            if not k:
                continue
            vals, tot = sum(r[2] for r in k), sum(r[4] for r in k)
            print("    %-6s %3d of %3d files identical; %d of %d values differ (%.3f%%), by at most %d"
                  % (kind, sum(1 for r in k if not r[2]), len(k), vals, tot, 100.0 * vals / tot,
                     max(r[3] for r in k)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
