"""Images through `pinfer serve`: the prefix cache, and what it refuses.

    python3 tests/visionserve.py ./pinfer REFDIR model.pnf [text-only.pnf]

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

The refusals, each a 400 whose message says what is supported: a PNG data
URL, a URL that is not data:, base64 that does not decode, a system message
with an image on Qwen3.5's template, more images than a request may carry,
and - given a second, text-only file - any image at all. /v1/models shows the
vision block (budget, grid multiple, formats) the page reads.

Standard library only.
"""
import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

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
        env = dict(os.environ, PN_IMAGE_EMBEDS=os.path.join(ref, "emb"))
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
    ok &= same(name + " follow-up from the cache", t_warm, t_cold)
    # the follow-up must actually have kept the image: hopper's pads start at
    # slot 3 (<|im_start|>user\n<|vision_start|>) and run 168 positions
    if k_t[0] < 3 + 168:
        fail(name, "the follow-up kept %d of %d tokens, not past the image" % k_t)
    v = models["data"][0]["pinfer"].get("vision")
    if not v or v.get("formats") != ["image/x-portable-pixmap"] or not v.get("multiple"):
        fail(name, "/v1/models has no usable vision block: %r" % v)
    if ok:
        print("ok   %s: present_tall after hopper is present_tall's answer (kept %d of %d), "
              "hopper after it is hopper's, the follow-up kept %d of %d and agrees with cold; "
              "vision %r" % (name, k_b[0], k_b[1], k_t[0], k_t[1], v))


def refusals(pinfer, model, ref, text_only):
    hop = os.path.join(ref, "img", "hopper.ppm")
    png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 32).decode()
    cases = [
        ("png", model, [user(png, Q)], "image/png is not read here"),
        ("http", model, [user("https://example.com/a.ppm", Q)], "must be a data: URL"),
        ("base64", model, [user("data:image/x-portable-pixmap;base64,@@@@", Q)], "does not decode"),
        ("not ppm", model, [user("data:image/x-portable-pixmap;base64,"
                                 + base64.b64encode(b"GIF89a").decode(), Q)], "not a binary PPM"),
        ("system", model, [{"role": "system", "content": [
            {"type": "image_url", "image_url": {"url": data_url(hop)}}]},
            {"role": "user", "content": Q}], "system message cannot carry an image"),
        ("nine images", model, [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(hop)}}] * 9}], "at most 8 images"),
        ("stray pad", model, [{"role": "user", "content": "look: <|image_pad|>"}],
         "placeholder with no image"),
    ]
    if text_only:
        cases.append(("text-only file", text_only, [user(data_url(hop), Q)], "takes text only"))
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


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    pinfer, ref, model = sys.argv[1:4]
    text_only = sys.argv[4] if len(sys.argv) > 4 else None
    cache_case(pinfer, model, ref)
    refusals(pinfer, model, ref, text_only)
    if bad:
        print("visionserve: %d failure(s)" % bad)
        sys.exit(1)
    print("visionserve: ok")


if __name__ == "__main__":
    main()
