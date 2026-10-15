#!/usr/bin/env python3
"""What a picture costs to read, for core/image.c's caps.

    python3 tests/imagebench.py make DIR [--cap 12] [--cap 48] [--cjpeg cjpeg]
    python3 tests/imagebench.py run DIR tests/imagecheck [--runs 3]

`make` (numpy and Pillow; cjpeg for one file) writes the files:

  phone12      4032 x 3024 JPEG, 4:2:0 baseline at quality 92, photo-like
               detail and sensor noise: what a phone hands over, ~4 MB
  phone12p     the same pixels as a progressive JPEG
  shot4k       3840 x 2160 PNG of a screen: flat panels and lines of text
  photo12png   phone12's pixels as an RGB PNG, the largest ordinary PNG
and at each --cap (Mpixel), the slowest kinds of file udecode's own
measurements found, at the most pixels the cap lets through:
  png16_C      16-bit RGBA, Adam7, every row Paeth-filtered
  cmykp_C      progressive CMYK 4:4:4 (libjpeg's default script, 10 scans)
  passes_C     progressive, 3 components, as many refinement scans as
               udecode's work cap allows (cjpeg -scans), on a flat image,
               so a file of kilobytes makes the most work
  empty_C      a 64 x 64 PNG whose zlib stream is padded to the cap's
               file bytes (pn_image_max_bytes) with empty Deflate blocks:
               work that grows with the file and not the pixels
  dynamic_C    the same with dynamic blocks, three tables to build a block
  trail_C      a 64 x 64 PNG followed by IDAT chunks past the end of its
               zlib stream, CRC-correct, to the same size: udecode copies and
               checks them (as libpng accepts them) and never inflates them
  dht_C        the JPEG kind of the same: a 64 x 64 JPEG whose first
               Huffman table is defined again and again to the same bytes
C is the cap in Mi-pixels (2^20), as core/image.c writes its caps.

--input writes only the four that cost by the file's size.

`run` (standard library only, so it runs on a board) decodes each one R
times from memory through tests/imagecheck --runs and prints the best time
and the process's peak RSS, which includes the file itself.
"""
import argparse
import os
import struct
import subprocess
import sys
import zlib


def photo_like(w, h, rng, np):
    """A 1/f field in three colours, plus sensor noise: compresses like a
    photograph, not like noise or a gradient."""
    out = np.zeros((h, w, 3), np.float32)
    amp = 8.0
    s = 4
    while s <= max(w, h):
        g = rng.normal(0, 1, ((h + s - 1) // s + 1, (w + s - 1) // s + 1, 3)).astype(np.float32)
        y = np.linspace(0, g.shape[0] - 1.001, h).astype(np.float32)
        x = np.linspace(0, g.shape[1] - 1.001, w).astype(np.float32)
        y0, x0 = y.astype(int), x.astype(int)
        fy, fx = (y - y0)[:, None, None], (x - x0)[None, :, None]
        out += amp * ((g[y0][:, x0] * (1 - fx) + g[y0][:, x0 + 1] * fx) * (1 - fy)
                      + (g[y0 + 1][:, x0] * (1 - fx) + g[y0 + 1][:, x0 + 1] * fx) * fy)
        s *= 2
        amp *= 1.1
    out = 128 + out * (90 / (out.std() + 1e-6)) + rng.normal(0, 1.5, out.shape)
    return out.clip(0, 255).astype(np.uint8)


def screen_like(w, h, rng, np):
    a = np.full((h, w, 3), 245, np.uint8)
    for _ in range(40):
        x0, y0 = rng.integers(0, w - 200), rng.integers(0, h - 100)
        a[y0:y0 + rng.integers(50, 600), x0:x0 + rng.integers(100, 1200)] = rng.integers(0, 256, 3)
    glyph = rng.integers(0, 2, (14, 8)).astype(bool)
    for y in range(20, h - 20, 22):                           # lines of "text"
        for x in range(30, w - 900 if y % 3 else w - 300, 9):
            if rng.random() < 0.85:
                g = np.roll(glyph, int(rng.integers(0, 8)), 1)
                a[y:y + 14, x:x + 8][g] = 30
    return a


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def png16_paeth_adam7(path, w, h, np):
    """16-bit RGBA, Adam7, Paeth everywhere: the PNG udecode works hardest on."""
    y, x = np.mgrid[0:h, 0:w]
    passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    z = zlib.compressobj(6)
    out = []
    bpp = 8
    for sx, sy, dx, dy in passes:
        ys, xs = np.arange(sy, h, dy), np.arange(sx, w, dx)
        if not len(ys) or not len(xs):
            continue
        prior = np.zeros(len(xs) * 8, np.int32)
        for yy in ys:
            v = np.stack([(xs * 37 + yy * 11) & 0xFFFF, (xs * 5 + yy * 53) & 0xFFFF,
                          (xs * yy) & 0xFFFF, np.full(len(xs), 0xC000 + (yy & 0xFF))], -1)
            raw = np.stack([v >> 8, v & 0xFF], -1).reshape(-1).astype(np.int32)
            zz = np.zeros(bpp, np.int32)
            a = np.concatenate([zz, raw])[:len(raw)]
            c = np.concatenate([zz, prior])[:len(raw)]
            b = prior
            p = a + b - c
            pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
            pred = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))
            out.append(z.compress(b"\x04" + ((raw - pred) & 0xFF).astype(np.uint8).tobytes()))
            prior = raw
    data = b"".join(out) + z.flush()
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 6, 0, 0, 1)))
        for i in range(0, len(data), 1 << 20):
            f.write(chunk(b"IDAT", data[i:i + (1 << 20)]))
        f.write(chunk(b"IEND", b""))


def empty_blocks_png(path, nbytes):
    """A 64 x 64 gray PNG whose zlib stream opens with empty fixed-Huffman
    blocks (ten bits each, eight to ten bytes) until the file is nbytes."""
    w = h = 64
    raw = b"".join(b"\x00" + bytes(range(64)) for _ in range(h))
    body = zlib.compress(raw)[2:-4]                 # the raw Deflate stream
    eight = (sum(1 << (1 + 10 * k) for k in range(8))).to_bytes(10, "little")
    pad = max(0, nbytes - len(body) - 200) // 10
    stream = b"\x78\x01" + eight * pad + body + struct.pack(">I", zlib.adler32(raw))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)))
        for i in range(0, len(stream), 1 << 20):
            f.write(chunk(b"IDAT", stream[i:i + (1 << 20)]))
        f.write(chunk(b"IEND", b""))


def dht_jpeg(path, nbytes, Image, np):
    b = __import__("io").BytesIO()
    Image.fromarray(np.full((64, 64, 3), 99, np.uint8)).save(b, "JPEG", quality=90)
    d = b.getvalue()
    i = d.find(b"\xff\xc4")
    seg = d[i:i + 2 + struct.unpack(">H", d[i + 2:i + 4])[0]]
    with open(path, "wb") as f:
        f.write(d[:i] + seg * max(0, (nbytes - len(d)) // len(seg)) + d[i:])


def dynamic_block():
    """One empty Deflate block with dynamic codes, the smallest this writes:
    literal 0 and end-of-block at one bit each, two distance codes, the code
    lengths sent with code-length codes for 1 and 18. 92 bits, so eight of
    them fill 92 bytes. Each one makes a decoder build three tables."""
    bits = []
    put = lambda v, n: bits.extend((v >> i) & 1 for i in range(n))       # noqa: E731
    put(0, 1); put(2, 2)                         # not final, dynamic
    put(0, 5); put(1, 5); put(14, 4)             # 257 literal codes, 2 distance, 18 code-length codes
    order = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1]
    for sym in order:
        put(1 if sym in (1, 18) else 0, 3)
    one, eighteen = 0, 1                         # canonical: 1 -> '0', 18 -> '1'
    put(one, 1)                                  # literal 0: length 1
    put(eighteen, 1); put(138 - 11, 7)           # 138 zeros
    put(eighteen, 1); put(117 - 11, 7)           # 117 more: literals 1..255
    put(one, 1); put(one, 1); put(one, 1)        # end of block, the two distances
    put(1, 1)                                    # the block: end of block ('1')
    return bits


def dynamic_blocks_png(path, nbytes):
    """empty_blocks_png with dynamic blocks instead of fixed ones."""
    w = h = 64
    raw = b"".join(b"\x00" + bytes(range(64)) for _ in range(h))
    body = zlib.compress(raw)[2:-4]
    bits = dynamic_block() * 8
    v = sum(b << i for i, b in enumerate(bits))
    eight = v.to_bytes(len(bits) // 8, "little")
    pad = max(0, nbytes - len(body) - 200) // len(eight)
    stream = b"\x78\x01" + eight * pad + body + struct.pack(">I", zlib.adler32(raw))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)))
        for i in range(0, len(stream), 1 << 20):
            f.write(chunk(b"IDAT", stream[i:i + (1 << 20)]))
        f.write(chunk(b"IEND", b""))


def trailing_idat_png(path, nbytes):
    w = h = 64
    raw = b"".join(b"\x00" + bytes(range(64)) for _ in range(h))
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    out += chunk(b"IDAT", zlib.compress(raw))
    junk = bytes(range(256)) * 4096                   # 1 MiB a chunk
    parts = [out]
    left = max(0, nbytes - len(out) - 12)
    while left > 0:
        n = min(left, len(junk))
        parts.append(chunk(b"IDAT", junk[:n]))
        left -= n + 12
    with open(path, "wb") as f:
        f.write(b"".join(parts) + chunk(b"IEND", b""))


def side(cap_px, aspect=4 / 3):
    h = int((cap_px / aspect) ** 0.5) // 16 * 16
    w = int(cap_px // h) // 16 * 16
    return w, h


def make(a):
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(5)
    os.makedirs(a.dir, exist_ok=True)
    p = lambda n: os.path.join(a.dir, n)                       # noqa: E731
    if a.input:
        for cap in a.cap:
            px, tag = int(cap * (1 << 20)), "%gM" % cap
            empty_blocks_png(p("empty_%s.png" % tag), px)
            dynamic_blocks_png(p("dynamic_%s.png" % tag), px)
            trailing_idat_png(p("trail_%s.png" % tag), px)
            dht_jpeg(p("dht_%s.jpg" % tag), px, Image, np)
        return
    ph = photo_like(4032, 3024, rng, np)
    im = Image.fromarray(ph)
    im.save(p("phone12.jpg"), quality=92, subsampling=2)
    im.save(p("phone12p.jpg"), quality=92, subsampling=2, progressive=True)
    im.save(p("photo12png.png"), compress_level=6)
    Image.fromarray(screen_like(3840, 2160, rng, np)).save(p("shot4k.png"))
    for cap in a.cap:
        px = int(cap * (1 << 20))
        tag = "%gM" % cap
        w, h = side(px)
        png16_paeth_adam7(p("png16_%s.png" % tag), w, h, np)
        y, x = np.mgrid[0:h, 0:w]
        smooth = np.stack([x * 255 // w, y * 255 // h, (x + y) * 127 // (w + h)], -1).astype(np.uint8)
        Image.fromarray(smooth).convert("CMYK").save(p("cmykp_%s.jpg" % tag), quality=75,
                                                      subsampling=0, progressive=True)
        if a.cjpeg:
            flat = os.path.join(a.dir, "flat.ppm")
            with open(flat, "wb") as f:
                f.write(b"P6\n%d %d\n255\n" % (w, h) + bytes([120, 130, 140]) * (w * h))
            script = os.path.join(a.dir, "passes.txt")
            # DC in one scan, then each component's AC from a point
            # transform of 10 (the most cjpeg writes) down to 0: eleven passes
            # over every AC coefficient, the last three scans one final
            # refinement each. Those three are then sent again until
            # udecode's work cap (UDECODE_JPEG_MAX_PASSES, 16, counted in
            # coefficients) is spent: 16 AC passes and the DC scan.
            lines = ["0 1 2: 0 0 0 0;"]
            lines += ["%d: 1 63 0 10;" % c for c in range(3)]
            for al in range(9, -1, -1):
                lines += ["%d: 1 63 %d %d;" % (c, al + 1, al) for c in range(3)]
            with open(script, "w") as f:
                f.write("\n".join(lines) + "\n")
            out = p("passes_%s.jpg" % tag)
            subprocess.run([a.cjpeg, "-quality", "95", "-sample", "1x1", "-scans", script,
                            "-outfile", out, flat], check=True)
            d = open(out, "rb").read()
            sos = [i for i in range(len(d) - 1) if d[i] == 0xFF and d[i + 1] == 0xDA]
            last3 = d[sos[-3]:len(d) - 2]                    # up to the EOI
            with open(out, "wb") as f:
                f.write(d[:-2] + last3 * 5 + d[-2:])
            os.unlink(flat)
            os.unlink(script)
        empty_blocks_png(p("empty_%s.png" % tag), px)
        dynamic_blocks_png(p("dynamic_%s.png" % tag), px)
        trailing_idat_png(p("trail_%s.png" % tag), px)
        dht_jpeg(p("dht_%s.jpg" % tag), px, Image, np)
    for n in sorted(os.listdir(a.dir)):
        print("%-22s %10d bytes" % (n, os.path.getsize(p(n))))


def run(a):
    print("%-22s %13s %9s %9s %9s" % ("file", "pixels", "MB", "ms", "peak MB"))
    for n in sorted(os.listdir(a.dir)):
        path = os.path.join(a.dir, n)
        pid = os.fork() if hasattr(os, "fork") else None
        if pid == 0:
            fd = os.open(os.path.join(a.dir, ".out"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            os.execv(a.tool, [a.tool, path, os.devnull, "--runs", str(a.runs),
                              "--max-pixels", str(a.max_pixels)])
        _, status, ru = os.wait4(pid, 0)
        out = open(os.path.join(a.dir, ".out")).read().strip()
        rss = ru.ru_maxrss / 1024 if sys.platform != "darwin" else ru.ru_maxrss / 1048576
        if status:
            print("%-22s %s" % (n, out[:100]))
            continue
        w, h, ms = out.split()[:3]
        print("%-22s %13s %9.1f %9s %9.0f" % (n, "%sx%s" % (w, h), os.path.getsize(path) / 1e6,
                                              ms, rss))
    os.unlink(os.path.join(a.dir, ".out"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    m.add_argument("dir")
    m.add_argument("--cap", type=float, action="append", default=[])
    m.add_argument("--cjpeg")
    m.add_argument("--input", action="store_true")
    r = sp.add_parser("run")
    r.add_argument("dir")
    r.add_argument("tool")
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--max-pixels", type=int, default=64 << 20)
    a = ap.parse_args()
    (make if a.cmd == "make" else run)(a)


if __name__ == "__main__":
    main()
