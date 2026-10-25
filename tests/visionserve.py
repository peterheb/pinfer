"""Images through `pinfer serve`: the prefix cache, and what it refuses.

    python3 tests/visionserve.py ./pinfer REFDIR model.pnf [text-only.pnf]
                                 [--imagecheck tests/imagecheck]

REFDIR is tests/visionref.py's, whose rows the server reads through
PN_IMAGE_EMBEDS, as tests/visioncheck.py's runs do. Greedy throughout, with
the file's presence and repeat penalties off, logprobs on, and every answer
compared token for token with its top-5 log-probabilities.

The prefix cache. Every image is a run of one pad token, so "hopper" and
"present_tall" - two pictures of one size - are the same ids in the same
prompt, and a cache keyed on ids alone would answer the second picture from
the first one's KV. So, on one server:

  1. hopper, cold;
  2. present_tall, the same words: must be what present_tall gets on a server
     that has never seen hopper - and must not be hopper's answer, or the
     test could not tell;
  3. hopper again: hopper's answer, after present_tall;
  4. the conversation after (1) - its answer, and a follow-up question - which
     keeps the image from the cache: what a fresh server says to the whole of
     it, and its log line shows the image kept.

Without the digest in the match, (2) restores the snapshot taken inside
hopper's prompt and answers about hopper: the test that fails then is (2).

The formats, with --imagecheck (tests/imagecheck, the engine's own reader)
and the real encoder rather than dumped rows. A JPEG carrying EXIF
orientation 6, and a PNG with an alpha channel, are each held to a PPM of
the pixels the engine reads out of them: the same logits from `pinfer
logits --image`, the same answer and log-probabilities from the server,
and on the server a follow-up that sends the PPM where the first turn sent
the JPEG keeps the image from the prefix cache, which keys on pixels and
not on the bytes they came in. The JPEG needs Pillow to be written; the
PNG is written here.

The refusals, each a 400 whose message says what is supported: a WebP data
URL, a GIF's bytes under a PPM's type, a damaged PNG, a URL that is not
data:, base64 that does not decode, a system message with an image on
Qwen3.5's template, more images than a request may carry, and - given a
second, text-only file - any image at all. /v1/models shows the vision
block (budget, grid multiple, formats, the file caps) the page reads.

Standard library only, and Pillow for the JPEG when it is there.
"""
import base64
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib

Q = "Describe this picture in one sentence."
bad = 0


def fail(what, why):
    global bad
    print("FAIL %s: %s" % (what, why))
    bad += 1


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Server:
    def __init__(self, pinfer, model, ref, *extra):
        self.port = free_port()
        self.url = "http://127.0.0.1:%d" % self.port
        fd, self.log = tempfile.mkstemp(suffix=".log")
        self.err = os.fdopen(fd, "w")
        env = dict(os.environ)
        if ref:
            env["PN_IMAGE_EMBEDS"] = os.path.join(ref, "emb")
        self.p = subprocess.Popen([pinfer, "serve", model, "--port", str(self.port), "--no-warm",
                                   "-c", "2048", "-t", "4"] + list(extra),
                                  stdout=subprocess.DEVNULL, stderr=self.err, env=env)
        for _ in range(600):
            try:
                urllib.request.urlopen(self.url + "/health", timeout=1)
                return
            except Exception:
                if self.p.poll() is not None:
                    break
                time.sleep(0.1)
        raise SystemExit("server did not start: " + open(self.log).read()[-400:])

    def close(self):
        self.p.terminate()
        self.p.wait()
        self.err.close()
        os.unlink(self.log)

    def post(self, body):
        r = urllib.request.Request(self.url + "/v1/chat/completions",
                                   data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        try:
            return 200, json.loads(urllib.request.urlopen(r, timeout=900).read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def ask(self, messages):
        code, j = self.post({"messages": messages, "temperature": 0, "presence_penalty": 0,
                             "repetition_penalty": 1, "max_tokens": 16, "logprobs": True,
                             "top_logprobs": 5})
        if code != 200:
            raise SystemExit("request failed %d: %r" % (code, j))
        ch = j["choices"][0]
        toks = [(e["token"], round(e["logprob"], 4),
                 [(t["token"], round(t["logprob"], 4)) for t in e["top_logprobs"]])
                for e in ch["logprobs"]["content"]]
        return ch["message"]["content"], toks

    def kept(self, n):
        """(kept, prompt) from the log line of request n (1-based), which is
        written after the reply goes out, so it is waited for."""
        for _ in range(300):
            lines = [l for l in open(self.log).read().splitlines() if "/completions prefix " in l]
            if len(lines) >= n:
                w = lines[n - 1].split()
                i = w.index("prefix")
                return int(w[i + 1]), int(w[i + 3])
            time.sleep(0.1)
        return 0, 0


def data_url(path, mime="image/x-portable-pixmap"):
    return "data:%s;base64,%s" % (mime, base64.b64encode(open(path, "rb").read()).decode())


def user(img, text):
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img}},
                                        {"type": "text", "text": text}]}


def checkpoint(ref):
    """Whose fixtures these are: tests/visionref.py names the checkpoint."""
    return json.load(open(os.path.join(ref, "cases.json")))["checkpoint"].lower()


def gemma(ref):
    return "gemma" in checkpoint(ref)


def north(ref):
    return "north" in checkpoint(ref)


def close(name, x, y, tol):
    """The same answer, and every logprob within tol of the other's."""
    tok = lambda a: [t[0] for t in a[1]]
    worst = max((abs(u[1] - v[1]) for u, v in zip(x[1], y[1])), default=0.0)
    if x[0] != y[0] or tok(x) != tok(y) or worst > tol:
        fail(name, "%r against %r, worst logprob gap %.4f (tolerance %.2f)"
             % (x[0][:60], y[0][:60], worst, tol))
        return False
    return True


def same(name, x, y):
    if x[1] != y[1]:
        i = next((k for k, (u, v) in enumerate(zip(x[1], y[1])) if u != v), min(len(x[1]), len(y[1])))
        fail(name, "differs at token %d: %r against %r" % (i, x[0][:60], y[0][:60]))
        return False
    return True


def cache_case(pinfer, model, ref):
    hop = data_url(os.path.join(ref, "img", "hopper.ppm"))
    tall = data_url(os.path.join(ref, "img", "present_tall.ppm"))
    s = Server(pinfer, model, ref)
    try:
        a1 = s.ask([user(hop, Q)])
        b_warm = s.ask([user(tall, Q)])
        a2 = s.ask([user(hop, Q)])
        follow = [user(hop, Q), {"role": "assistant", "content": a1[0]},
                  {"role": "user", "content": "What colour is the background?"}]
        t_warm = s.ask(follow)
        k_b, k_t = s.kept(2), s.kept(4)
        code, models = 0, None
        with urllib.request.urlopen(s.url + "/v1/models", timeout=10) as r:
            models = json.loads(r.read())
    finally:
        s.close()
    s = Server(pinfer, model, ref)
    try:
        b_cold = s.ask([user(tall, Q)])
    finally:
        s.close()
    s = Server(pinfer, model, ref)
    try:
        t_cold = s.ask(follow)
    finally:
        s.close()

    name = os.path.basename(model)
    if a1[1] == b_cold[1]:
        fail(name, "hopper and present_tall got the same answer, so the cache test tells nothing")
    ok = same(name + " present_tall after hopper (digest key)", b_warm, b_cold)
    ok &= same(name + " hopper after present_tall", a1, a2)
    if gemma(ref) or north(ref):
        # Gemma's template replays the answer as it was generated, and so
        # does North's, so the cache keeps the answer's own K and V, written
        # by the decode kernels, where a cold prefill writes them with the
        # prompt's: on a quantised file those round differently (text only,
        # gemma-4-e2b.pnf on avx2: -0.834 against -0.872 on the follow-up's
        # first token; north-micro-vision.pnf -0.336 against -0.343, and
        # 0.081 at worst over the answer's top-5; each f32 file the same to
        # the last place shown), so the bits are not the test there and the
        # answer is
        ok &= close(name + " follow-up from the cache", t_warm, t_cold, 0.25)
    else:
        ok &= same(name + " follow-up from the cache", t_warm, t_cold)
    # the follow-up must actually have kept the image: hopper's pads start at
    # slot 3 (Qwen: <|im_start|>user\n<|vision_start|>; Gemma: <bos><|turn>user\n<|image>
    # is 4; North: <BOS_TOKEN><|START_OF_TURN_TOKEN|><|USER_TOKEN|><|VISION_START|>,
    # 4) and run 168 positions (Qwen and North; 270 on Gemma's grid)
    if k_t[0] < (4 + 270 if gemma(ref) else 4 + 168 if north(ref) else 3 + 168):
        fail(name, "the follow-up kept %d of %d tokens, not past the image" % k_t)
    v = models["data"][0]["pinfer"].get("vision")
    if (not v or v.get("formats") != ["image/jpeg", "image/png", "image/x-portable-pixmap"]
            or not v.get("multiple") or not v.get("max_file_bytes") or not v.get("max_file_pixels")):
        fail(name, "/v1/models has no usable vision block: %r" % v)
    if ok:
        print("ok   %s: present_tall after hopper is present_tall's answer (kept %d of %d), "
              "hopper after it is hopper's, the follow-up kept %d of %d and agrees with cold; "
              "vision %r" % (name, k_b[0], k_b[1], k_t[0], k_t[1], v))


def read_ppm(path):
    data = open(path, "rb").read()
    head = data.split(None, 4)
    w, h = int(head[1]), int(head[2])
    return w, h, data[len(data) - w * h * 3:]


def write_ppm(path, w, h, rgb):
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h) + rgb)


def write_png_rgba(path, w, h, rgba):
    def chunk(k, d):
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + rgba[y * w * 4:(y + 1) * w * 4] for y in range(h))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def logits(pinfer, model, image):
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "l.npy")
        r = subprocess.run([pinfer, "logits", model, Q, "--image", image, "--dump", out],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if r.returncode:
            return "failed: " + r.stderr.strip()[-200:]
        return open(out, "rb").read()


def formats_case(pinfer, model, ref, imagecheck):
    """A JPEG and an alpha PNG against a PPM of what the engine reads out of
    them, with the real encoder: the CLI's logits, the server's answers, and
    the prefix cache across formats."""
    name = os.path.basename(model)
    w, h, rgb = read_ppm(os.path.join(ref, "img", "hopper.ppm"))
    with tempfile.TemporaryDirectory() as d:
        pairs = []
        # alpha that runs from clear at the left to opaque at the right, over
        # the colour hopper has there, so laying it on white shows
        rgba = bytearray()
        for y in range(h):
            for x in range(w):
                i = 3 * (y * w + x)
                rgba += rgb[i:i + 3] + bytes([255 * x // (w - 1)])
        write_png_rgba(os.path.join(d, "alpha.png"), w, h, bytes(rgba))
        pairs.append(("alpha png", os.path.join(d, "alpha.png"), "image/png"))
        try:
            from PIL import Image
            im = Image.frombytes("RGB", (w, h), rgb)
            ex = Image.Exif()
            ex[0x0112] = 6
            im.save(os.path.join(d, "turned.jpg"), quality=90, exif=ex.tobytes())
            pairs.append(("jpeg orientation 6", os.path.join(d, "turned.jpg"), "image/jpeg"))
        except ImportError:
            print("skip %s: no Pillow to write the JPEG with" % name)
        s = Server(pinfer, model, None)
        try:
            for what, path, mime in pairs:
                ppm = path + ".ppm"
                r = subprocess.run([imagecheck, path, ppm], capture_output=True, text=True)
                if r.returncode:
                    fail("%s %s" % (name, what), "imagecheck: " + r.stderr.strip())
                    continue
                lj, lp = logits(pinfer, model, path), logits(pinfer, model, ppm)
                if isinstance(lj, str) or lj != lp:
                    fail("%s %s" % (name, what), "CLI logits differ from the PPM's: %s"
                         % (lj if isinstance(lj, str) else "%d bytes" % len(lj)))
                    continue
                n0 = len([l for l in open(s.log).read().splitlines() if "/completions prefix " in l])
                a_file = s.ask([user(data_url(path, mime), Q)])
                follow = [user(data_url(ppm), Q), {"role": "assistant", "content": a_file[0]},
                          {"role": "user", "content": "What colour is the background?"}]
                s.ask(follow)
                kept = s.kept(n0 + 2)
                a_ppm = s.ask([user(data_url(ppm), Q)])
                ok = same("%s %s served" % (name, what), a_file, a_ppm)
                if kept[0] < 3 + 64:
                    fail("%s %s" % (name, what), "the PPM follow-up after the %s kept %d of %d "
                         "tokens, not past the image" % (what, kept[0], kept[1]))
                    ok = False
                if ok:
                    print("ok   %s %s: the CLI's logits and the server's answer are the PPM's, "
                          "and a follow-up sending the PPM kept %d of %d tokens"
                          % (name, what, kept[0], kept[1]))
        finally:
            s.close()


def refusals(pinfer, model, ref, text_only):
    hop = os.path.join(ref, "img", "hopper.ppm")
    png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 32).decode()
    webp = "data:image/webp;base64," + base64.b64encode(b"RIFF\0\0\0\0WEBPVP8 ").decode()
    cases = [
        ("webp", model, [user(webp, Q)], "image/webp is not read here"),
        ("damaged png", model, [user(png, Q)], "the PNG is damaged or cut short"),
        ("http", model, [user("https://example.com/a.ppm", Q)], "must be a data: URL"),
        ("base64", model, [user("data:image/x-portable-pixmap;base64,@@@@", Q)], "does not decode"),
        ("gif bytes", model, [user("data:image/x-portable-pixmap;base64,"
                                   + base64.b64encode(b"GIF89a" + b"\0" * 16).decode(), Q)],
         "a GIF: convert it to a JPEG, a PNG or a binary PPM"),
        ("system", model, [{"role": "system", "content": [
            {"type": "image_url", "image_url": {"url": data_url(hop)}}]},
            {"role": "user", "content": Q}], "system message cannot carry an image"),
        ("nine images", model, [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(hop)}}] * 9}], "at most 8 images"),
        ("stray pad", model, [{"role": "user", "content": "look: "
                                + ("<|image|>" if gemma(ref) else "<|IMAGE_PAD|>" if north(ref)
                                   else "<|image_pad|>")}],
         "placeholder with no image"),
    ]
    if text_only:
        # a small picture: a text-only server's request cap is 1 MB
        tiny = "data:image/x-portable-pixmap;base64," + base64.b64encode(
            b"P6\n64 48\n255\n" + bytes(range(256)) * 36).decode()
        cases.append(("text-only file", text_only, [user(tiny, Q)], "takes text only"))
    servers = {}
    try:
        for what, m, msgs, want in cases:
            if m not in servers:
                servers[m] = Server(pinfer, m, ref)
            code, j = servers[m].post({"messages": msgs, "max_tokens": 4})
            msg = (j.get("error") or {}).get("message", "")
            if code != 400 or want not in msg:
                fail("%s %s" % (os.path.basename(m), what), "HTTP %d %r, want 400 with %r"
                     % (code, msg[:160], want))
            else:
                print("ok   %s %s: 400 %r" % (os.path.basename(m), what, msg[:110]))
    finally:
        for s in servers.values():
            s.close()


def over_cap(pinfer, model, ref):
    """A request past serve's cap, the whole body sent before the answer is
    read, as most clients do: it must read a 413, not a reset. Then the same
    with Expect: 100-continue, as curl sends past 1 kB: the 413 comes before
    any of the body."""
    s = Server(pinfer, model, ref)
    try:
        info = json.loads(urllib.request.urlopen(s.url + "/v1/models", timeout=10).read())
        cap = info["data"][0]["pinfer"]["vision"]["max_request"]
        for expect in (False, True):
            what = "over the cap" + (", 100-continue" if expect else "")
            n = cap + (1 << 20)
            c = socket.create_connection(("127.0.0.1", s.port), timeout=30)
            head = ("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                    "Content-Type: application/json\r\nContent-Length: %d\r\n%s\r\n"
                    % (n, "Expect: 100-continue\r\n" if expect else ""))
            got = b""
            try:
                c.sendall(head.encode())
                if not expect:
                    chunk = b" " * (1 << 20)
                    left = n
                    while left:
                        k = min(left, len(chunk))
                        c.sendall(chunk[:k])
                        left -= k
                while True:
                    b = c.recv(65536)
                    if not b:
                        break
                    got += b
            except OSError as e:
                fail(what, "%s after %d bytes of answer" % (e.__class__.__name__, len(got)))
                continue
            finally:
                c.close()
            line = got.split(b"\r\n", 1)[0].decode(errors="replace")
            if " 413 " not in line + " " or b"max_request" not in got:
                fail(what, "answer %r" % got[:200])
            else:
                print("ok   %s %s: %s" % (os.path.basename(model), what, line))
    finally:
        s.close()


def main():
    args = sys.argv[1:]
    imagecheck = None
    if "--imagecheck" in args:
        i = args.index("--imagecheck")
        imagecheck = args[i + 1]
        del args[i:i + 2]
    if len(args) < 3:
        sys.exit(__doc__)
    pinfer, ref, model = args[:3]
    text_only = args[3] if len(args) > 3 else None
    cache_case(pinfer, model, ref)
    if imagecheck:
        formats_case(pinfer, model, ref, imagecheck)
    refusals(pinfer, model, ref, text_only)
    over_cap(pinfer, model, ref)
    if bad:
        print("visionserve: %d failure(s)" % bad)
        sys.exit(1)
    print("visionserve: ok")


if __name__ == "__main__":
    main()
