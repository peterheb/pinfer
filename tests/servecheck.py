#!/usr/bin/env python3
"""What `pinfer serve` owes a request it cannot answer, and one that leaves.

Each case here was a request that got a 200 and the wrong answer, or the
wrong refusal, or kept the model busy for nobody:

  - a content part that is neither text nor a picture (input_audio,
    video_url, a type nobody defined) was dropped, and Gemma 4 answered a
    spoken question with "no audio was provided". It is a 400 that names the
    type, from the server and from the CLI's --messages alike;
  - a picture sent to a text-only file got "takes text only" when it was
    small and "request over 1.0 MB" when it was large, with Expect:
    100-continue or without. Both are the 400 that gives the reason; a long
    text with no picture is still the 413;
  - a client that hung up on a non-streamed request, which writes nothing
    until its end, left the model generating to its cap: 1500 tokens, 17.7 s
    after the client had gone, on SmolLM2-360M. The server must stop
    (finish "abort" in its log) and be free for the next request.

The first model given gets every case; any after it (a file with a vision
tower) the content-part cases, whose refusal takes another path there.
Standard library only.

    tests/servecheck.py ./pinfer models/smollm2-360m.pnf [models/gemma-4-e2b.pnf]
"""
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

bad = 0


def report(what, why):
    global bad
    if why:
        print("FAIL  %-40s %s" % (what, why))
        bad += 1
    else:
        print("ok    %s" % what)


def user(*parts):
    return [{"role": "user", "content": list(parts)}]


TEXT = {"type": "text", "text": "What is this?"}
PARTS = (("input_audio", {"type": "input_audio",
                          "input_audio": {"data": "UklGRiQAAABXQVZF", "format": "wav"}}),
         ("video_url", {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}),
         ("file", {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBE"}}),
         ("an unknown type", {"type": "hologram", "hologram": {}}))


class Server:
    def __init__(self, pinfer, model):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        self.log = tempfile.TemporaryFile("w+")
        self.p = subprocess.Popen([pinfer, "serve", model, "--port", str(self.port), "--no-warm"],
                                  stdout=subprocess.DEVNULL, stderr=self.log)
        self.url = "http://127.0.0.1:%d" % self.port
        for _ in range(600):
            try:
                urllib.request.urlopen(self.url + "/health", timeout=1)
                return
            except Exception:
                time.sleep(0.1)
        raise SystemExit("servecheck: %s never answered /health" % model)

    def post(self, body):
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            r = urllib.request.urlopen(req, timeout=300)
            return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def raw(self, body, expect):
        """POST body over a socket of our own, all of it before the answer is
        read unless `expect`, and then only once the server has not answered
        within curl's second: -> (status, answer)."""
        c = socket.create_connection(("127.0.0.1", self.port), timeout=60)
        got = b""
        try:
            c.sendall(("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: "
                       "application/json\r\nContent-Length: %d\r\n%s\r\n"
                       % (len(body), "Expect: 100-continue\r\n" if expect else "")).encode())
            if expect:
                c.settimeout(1.0)
                try:
                    got = c.recv(65536)
                except socket.timeout:
                    pass
                c.settimeout(60)
            if not got:
                c.sendall(body)
            while True:
                b = c.recv(65536)
                if not b:
                    break
                got += b
        except OSError as e:
            return 0, "%s after %d bytes" % (e.__class__.__name__, len(got))
        finally:
            c.close()
        m = re.match(rb"HTTP/1\.1 (\d+)", got)
        return (int(m.group(1)) if m else 0), got.decode(errors="replace")

    def lines(self):
        self.log.seek(0)
        return self.log.read().splitlines()

    def close(self):
        self.p.terminate()
        self.p.wait()
        self.log.close()


def cli_parts(pinfer, model):
    name = os.path.basename(model)
    for what, part in PARTS:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(user(TEXT, part), f)
        try:
            r = subprocess.run([pinfer, model, "--dump-prompt", "--messages", f.name, "--no-warm"],
                               capture_output=True, text=True, timeout=120)
        finally:
            os.unlink(f.name)
        want = "content part type %s is not supported" % part["type"]
        report("%s CLI refuses %s" % (name, what),
               None if r.returncode != 0 and want in r.stderr else "rc %d, %r" % (r.returncode, r.stderr[-200:]))


def serve_parts(s, name):
    for what, part in PARTS:
        code, body = s.post({"messages": user(TEXT, part), "max_tokens": 2})
        want = "content part type %s is not supported" % part["type"]
        report("%s 400 for %s" % (name, what), None if code == 400 and want in body else "%d %s" % (code, body[:200]))
    # and what is text still is: a typed part, and one a client left untyped
    for what, part in (("a text part", TEXT), ("an untyped text part", {"text": "What is this?"})):
        code, body = s.post({"messages": user(part), "max_tokens": 2})
        report("%s 200 for %s" % (name, what), None if code == 200 else "%d %s" % (code, body[:200]))


def think_switch(s, name):
    """enable_thinking at the top level and inside chat_template_kwargs (how
    vLLM and SGLang clients send it) render the same prompt; on a file whose
    template has a switch, on renders a different prompt from off."""
    mode = json.loads(urllib.request.urlopen(s.url + "/v1/models", timeout=10).read())["data"][0]["pinfer"]["reasoning"]
    n = {}
    for what, extra in (("off", {}), ("top", {"enable_thinking": True}),
                        ("kwargs", {"chat_template_kwargs": {"enable_thinking": True}}),
                        ("top wins", {"enable_thinking": False, "chat_template_kwargs": {"enable_thinking": True}})):
        code, body = s.post(dict({"messages": user(TEXT), "max_tokens": 1}, **extra))
        n[what] = json.loads(body)["usage"]["prompt_tokens"] if code == 200 else None
    report("%s chat_template_kwargs.enable_thinking renders as enable_thinking" % name,
           None if n["kwargs"] is not None and n["kwargs"] == n["top"] and n["top wins"] == n["off"] else repr(n))
    if mode == "switch":
        report("%s thinking on renders a different prompt" % name,
               None if n["top"] != n["off"] else repr(n))


def text_only(s, name):
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    big = png + "A" * (3 << 19)               # 1.5 MB of base64 after a real PNG
    for what, url in (("small", png), ("1.5 MB", big)):
        body = json.dumps({"messages": user(TEXT, {"type": "image_url", "image_url":
                                                   {"url": "data:image/png;base64," + url}}),
                           "max_tokens": 2}).encode()
        for expect in (False, True) if len(body) > 1 << 20 else (False,):
            code, ans = s.raw(body, expect)
            report("%s 400 for a %s picture%s" % (name, what, ", 100-continue" if expect else ""),
                   None if code == 400 and "takes text only" in ans else "%d %s" % (code, ans[:200]))
    body = json.dumps({"messages": [{"role": "user", "content": "word " * (3 << 18)}],
                       "max_tokens": 2}).encode()
    code, ans = s.raw(body, False)
    report("%s 413 for 1.5 MB of text" % name,
           None if code == 413 and "request over" in ans else "%d %s" % (code, ans[:200]))


def hangup(s, name):
    """A non-streamed answer that would run to 1500 tokens (SmolLM2-360M does
    at temperature 0: 17.7 s on the desktop), its client gone after one."""
    body = json.dumps({"messages": [{"role": "user", "content":
                                     "Write a very long story about a dragon, at least 3000 words."}],
                       "temperature": 0, "max_tokens": 1500, "draft": 0}).encode()
    c = socket.create_connection(("127.0.0.1", s.port), timeout=60)
    c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              b"Content-Length: %d\r\n\r\n" % len(body) + body)
    time.sleep(1.0)
    c.close()
    t0 = time.time()
    code, _ = s.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2})
    waited = time.time() - t0
    # the first request's line is the one before this one's
    logs = [l for l in s.lines() if "/v1/chat/completions prefix" in l]
    first = logs[-2] if len(logs) >= 2 else ""
    m = re.search(r"decode (\d+) tok .* finish (\w+)", first)
    ok = code == 200 and m and m.group(2) == "abort" and int(m.group(1)) < 1500
    report("%s stops when a client hangs up" % name,
           None if ok else "%d after %.1f s; log %r" % (code, waited, first))
    if ok:
        print("      %s tokens decoded, the next request answered %.1f s after the hangup"
              % (m.group(1), waited))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    pinfer, models = sys.argv[1], sys.argv[2:]
    for i, model in enumerate(models):
        name = os.path.basename(model)
        cli_parts(pinfer, model)
        s = Server(pinfer, model)
        try:
            serve_parts(s, name)
            think_switch(s, name)
            if i == 0:
                text_only(s, name)
                hangup(s, name)
        finally:
            s.close()
    if bad:
        print("servecheck: %d failure(s)" % bad)
        sys.exit(1)
    print("servecheck: all passed")


if __name__ == "__main__":
    main()
