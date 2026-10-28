#!/usr/bin/env python3
"""End-to-end check that generation stops at the end of a turn.

The failure this exists for is silent. A chat model ends its turn with a
control token that never prints, and if the model file does not record that
id, nothing errors: the model answers the question and then keeps going,
writing a follow-up turn nobody asked for. Perplexity and throughput are
unchanged; the only symptom is an answer that will not end.

Two checks, and the second is the one that matters:

  1. the model file records its stop tokens, and
  2. asking a question whose answer is short produces a short answer.

A file converted for embedding (embed.pool) or reranking (rerank.yes) has no
turn to stop, and the failure there is the opposite one: it answers a chat
it was never trained for, fluently and meaninglessly, when the user forgot
the subcommand. For such a file the checks are that every way of asking it
for text is refused with a line naming the command it is for, that the
command it is for still works, and that `pinfer serve` 400s its completions
with the right endpoint's name. A decision model (decide.recipe) has no turn
either, and is held to the same refusals, then to `pinfer decide` and to
TypeSafe's /v1/systemone with a picture as an asset, the prefix cache and the
error codes. A chat model is checked the other way round: `embed`, `rerank`
and `decide` refuse it. Standard library only.

    tests/smoke.py models/minicpm5-1b.pnf
    PINFER=./pinfer tests/smoke.py models/x.pnf
"""
import json
import os
import re
import base64
import socket
import struct
import subprocess
import sys
import tempfile
import time
import zlib
import urllib.error
import urllib.request

# prompt -> the most tokens a sane answer may take. Generous: the point is to
# catch a model that does not stop at all, not to police verbosity. The first
# limit was 60 until Qwen3.5-0.8B answered it in 61 - a correct answer, one
# sentence and then a short paragraph about the city - and a limit that a
# well-behaved model trips is a limit that will be ignored.
# 3072, not 2048: LFM2.5-2.6B reasons for 2062 tokens on the trick question
# now that the file's own gen.repeat (1.1, from its model card) applies instead
# of the engine's 1.05. It stops on its own, which is all this ceiling asks.
REASONING_CEILING = 3072

# The closing reasoning marker, whichever family wrote it. Every template here
# but K2-Horizon's spells it </think>; K2 spells it </ifm|think> and moves the
# word with `reasoning_effort`, so all three of its spellings are listed. A
# model whose marker is not here is read as one that does not reason, and its
# reasoning is counted against the short-answer limit - which is how
# K2-Horizon-0.9B first read as a failure at 566 tokens for a one-word answer
# it had in fact already given.
THINK_CLOSE = ("</think>", "</ifm|think>", "</ifm|think_fast>",
               "</ifm|think_faster>")

CASES = [
    ("What is the capital of France?", 90),
    # No word limit: the trick question checks that a model ends its answer
    # on its own, which a file that never stops (a broken quantization does
    # this fluently) fails by running into the run's cap. How long the answer
    # is moves with rounding. Greedy decoding branches wherever two logits sit
    # within a rounding of each other, and every branch here is a correct
    # answer of a different length:
    # - LFM2.5-2.6B went from 142 words to 244 when prompt lookup went on by
    #   default, because a verify chunk's int8 gemm sums its blocks in another
    #   order than the T = 1 gemv, about 0.06 of a logit (backend/neon-dp/
    #   CLIMB.md). On PN_NO_I8=1 the two runs are identical token for token.
    # - K2-Horizon-0.9B on avx2 gave 337 tokens on 2026-09-23 and 191 on
    #   2026-10-16. It gave 690 once the attention softmax moved to pn_exp8,
    #   with paired nll unchanged (t -1.03 to +0.53, backend/avx2/CLIMB.md).
    ("What is the capital of Paris?", None),
    # 100, not 40: Spark-X2.5-4B stops correctly at 70, a paragraph of
    # reasoning and then the word.
    ("Name the largest planet in the solar system. One word.", 100),
]


def header_params(path):
    """The tok.* params straight from the file, so a stale file is visible."""
    with open(path, "rb") as f:
        hdr = f.read(256)
        magic, version = struct.unpack_from("<II", hdr, 0)
        if magic != 0x01464E50:
            sys.exit("%s: not a .pnf file" % path)
        n_params, n_tensors = struct.unpack_from("<II", hdr, 104)
        params_off, = struct.unpack_from("<Q", hdr, 112)
        f.seek(params_off)
        out = {}
        for _ in range(n_params):
            key, kind, raw = struct.unpack("<32sI4s", f.read(40))
            key = key.split(b"\0", 1)[0].decode()
            out[key] = struct.unpack("<I", raw)[0] if kind == 0 else \
                       struct.unpack("<i", raw)[0] if kind == 1 else \
                       struct.unpack("<f", raw)[0]
    return out


def run(pinfer, model, prompt, cap):
    """Returns (text, tokens generated). `cap` bounds the generation itself:
    a file that never emits a stop token (a broken quantization does exactly
    this, fluently) would otherwise run to the end of the context, which on a
    1B is half an hour; every limit below is checked against a run that was
    allowed a little more than it."""
    p = subprocess.run([pinfer, model, prompt, "-n", str(cap), "--no-warm", "--temp", "0"],
                       capture_output=True, text=True, timeout=1800)
    m = re.search(r"decode (\d+) tok", p.stderr)
    return p.stdout.strip(), (int(m.group(1)) if m else -1)


def refused(pinfer, args, want):
    """None when `pinfer args` exits non-zero, writes nothing to stdout and
    says `want` on stderr; otherwise what it did instead."""
    p = subprocess.run([pinfer] + args + ["--no-warm"], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=300)
    if p.returncode == 0 or p.stdout.strip() or want not in p.stderr:
        return "rc %d, stdout %r, stderr %r" % (p.returncode, p.stdout[:80], p.stderr[-160:])
    return None


def http(url, path, body=None):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=300)
        return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def kind_checks(pinfer, model, p):
    """The refusals an embedder or a reranker owes a user who asked it for
    text. Returns the number of failures."""
    bad = 0
    embed = "embed.pool" in p
    want = "is an embedding model" if embed else "is a reranker"
    endpoint = "/v1/embeddings" if embed else "/v1/rerank"

    def report(what, why):
        nonlocal bad
        if why:
            print("FAIL  %-30s %s" % (what, why))
            bad += 1
        else:
            print("ok    %s" % what)

    # The bare form and `run` are one answer, `chat` the REPL (stdin is
    # empty, so a model that got that far would print its banner and quit
    # with rc 0). ppl and logits are refused only by an encoder: a decoder
    # turned embedder or reranker still has its head, and a reranker's score
    # is two of its logits.
    report("one answer refused", refused(pinfer, [model, "hello"], want))
    report("run refused", refused(pinfer, ["run", model, "hello"], want))
    report("chat refused", refused(pinfer, ["chat", model], want))
    if p.get("bidirectional"):
        report("ppl refused", refused(pinfer, ["ppl", model, __file__], want))
        report("logits refused", refused(pinfer, ["logits", model, "hello"], want))
    other = ["rerank", model, "--query", "q", "doc"] if embed else ["embed", model, "doc"]
    report("%s refused" % other[0], refused(pinfer, other, want))

    # the command it is for still answers
    cmd = ["embed", model, "hello"] if embed else \
          ["rerank", model, "--query", "capital of China", "Beijing.", "Gravity."]
    r = subprocess.run([pinfer] + cmd + ["--no-warm"], capture_output=True, text=True,
                       timeout=300)
    lines = r.stdout.strip().splitlines()
    ok = r.returncode == 0 and len(lines) == (1 if embed else 2)
    report("%s answers" % cmd[0], None if ok else "rc %d, %r" % (r.returncode, r.stderr[-160:]))

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = subprocess.Popen([pinfer, "serve", model, "--port", str(port), "--no-warm"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = "http://127.0.0.1:%d" % port
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(url + "/health", timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        code, body = http(url, "/v1/models")
        eps = json.loads(body)["data"][0]["pinfer"].get("endpoints") if code == 200 else None
        report("/v1/models endpoints", None if eps == [endpoint] else "got %r" % (eps,))
        for path, req in (("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                          ("/v1/completions", {"prompt": "hi"})):
            code, body = http(url, path, dict(req, max_tokens=4))
            ok = code == 400 and want in body and endpoint in body
            report("%s 400" % path, None if ok else "%d %s" % (code, body[:160]))
        req = {"input": "hello"} if embed else \
              {"query": "capital of China", "documents": ["Beijing.", "Gravity."]}
        code, body = http(url, endpoint, req)
        report("%s 200" % endpoint, None if code == 200 else "%d %s" % (code, body[:160]))
    finally:
        srv.terminate()
        srv.wait()
    return bad


def png(w, h, rgb):
    """A one-colour RGB PNG, from the standard library."""
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    raw = b"".join(b"\0" + bytes(rgb) * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def decide_checks(pinfer, model, recipe=1):
    """A decision model: no text from it any way it is asked, `pinfer decide`
    answers in TypeSafe's shape, and so does `pinfer serve` on both paths,
    with a picture carried as TypeSafe carries one. Recipe 2 (K2-Type) answers
    in its serve.py's shape, reads text only, and has no next-token head, so
    ppl and logits refuse it too. Returns the failures."""
    bad = 0
    want = "is a decision model"

    def report(what, why):
        nonlocal bad
        if why:
            print("FAIL  %-30s %s" % (what, why))
            bad += 1
        else:
            print("ok    %s" % what)

    report("one answer refused", refused(pinfer, [model, "hello"], want))
    report("run refused", refused(pinfer, ["run", model, "hello"], want))
    report("chat refused", refused(pinfer, ["chat", model], want))
    report("embed refused", refused(pinfer, ["embed", model, "doc"], want))
    report("rerank refused", refused(pinfer, ["rerank", model, "--query", "q", "doc"], want))
    if recipe == 2:
        report("ppl refused", refused(pinfer, ["ppl", model, os.devnull], "no next-token head"))
        report("logits refused", refused(pinfer, ["logits", model, "hi"], "no next-token head"))

    qs = {"refund": {"type": "noul", "instructions": "Does the customer ask for money back?"},
          "mood": {"type": "choice", "instructions": "How does the customer sound?",
                   "criteria": {"calm": None, "annoyed": None, "furious": None}},
          "urgency": {"type": "score", "instructions": "How urgent is it?",
                      "criteria": ["not urgent", "soon", "right now"]}}
    state = "I was charged twice for one order. Please refund the second charge."
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(qs, f)
    try:
        r = subprocess.run([pinfer, "decide", model, "-q", f.name, state, "--no-warm"],
                           capture_output=True, text=True, timeout=300)
    finally:
        os.unlink(f.name)
    ans = None
    try:
        ans = json.loads(r.stdout)["answers"]
        pm = ans["mood"]["probabilities"].values()
        ok = (r.returncode == 0 and list(ans) == list(qs) and ans["refund"]["noul"] > 0.5
              and set(ans["mood"]["probabilities"]) == {"calm", "annoyed", "furious"}
              and list(ans["refund"]) == ["type", "noul"]
              and list(ans["mood"]) == ["type", "choice", "confidence", "probabilities"]
              and 0 <= ans["urgency"]["score"] <= 2)
        if recipe == 2:   # serve.py's answer(): its keys, in its order, to four places
            ok = ok and (list(ans["urgency"]) == ["type", "score", "legend", "probabilities", "confidence"]
                         and abs(ans["mood"]["confidence"] - (max(pm) - 1 / 3) / (2 / 3)) < 2e-4)
        else:             # api.py's answer()
            ok = ok and (list(ans["urgency"]) == ["type", "score", "confidence", "probabilities", "legend"]
                         and ans["mood"]["confidence"] == max(pm))
    except Exception:
        ok = False
    report("decide answers", None if ok else "rc %d, %r %r" % (r.returncode, r.stdout[:120], r.stderr[-160:]))

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = subprocess.Popen([pinfer, "serve", model, "--port", str(port), "--no-warm"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = "http://127.0.0.1:%d" % port
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(url + "/health", timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        code, body = http(url, "/v1/models")
        eps = json.loads(body)["data"][0]["pinfer"].get("endpoints") if code == 200 else None
        report("/v1/models endpoints", None if eps == ["/v1/systemone", "/v1/decisions"] else "got %r" % (eps,))
        for path, req in (("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                          ("/v1/completions", {"prompt": "hi"})):
            code, body = http(url, path, dict(req, max_tokens=4))
            ok = code == 400 and want in body and "/v1/systemone" in body
            report("%s 400" % path, None if ok else "%d %s" % (code, body[:160]))
        req = {"state": state, "questions": qs}
        code, body = http(url, "/v1/systemone", req)
        got = None
        try:
            got = json.loads(body)
            keys = ["answers", "model", "input_tokens", "latency_ms"] if recipe == 2 else ["answers", "usage"]
            ok = code == 200 and list(got) == keys and ans is not None and \
                abs(got["answers"]["refund"]["noul"] - ans["refund"]["noul"]) < 1e-3
        except Exception:
            ok = False
        report("/v1/systemone 200, as decide", None if ok else "%d %s" % (code, body[:160]))
        # the same state again starts from the prefix snapshot, and must not move
        code, body = http(url, "/v1/decisions", req)
        try:
            ok = code == 200 and got is not None and json.loads(body)["answers"] == got["answers"]
        except Exception:
            ok = False
        report("/v1/decisions, cached, same", None if ok else "%d %s" % (code, body[:160]))
        pic = {"state": {"photo": "pic-1"},
               "questions": {"red": {"type": "noul", "instructions": "Is the picture mostly red?"}},
               "assets": {"pic-1": {"type": "image", "format": "png",
                                    "data_base64": base64.b64encode(png(320, 320, (220, 20, 20))).decode()}}}
        if recipe == 3:   # d1-2B's typed answers read off the same picture, in api.py's shapes
            pic["questions"].update({
                "where": {"type": "box", "instructions": "Where is the red?"},
                "all": {"type": "boxes", "instructions": "Every red patch.", "max": 2},
                "share": {"type": "number", "instructions": "How much of it is red?", "range": [0, 1], "step": 0.1},
                "colours": {"type": "choice", "multiple": True, "instructions": "Which colours are in it?",
                            "criteria": {"red": None, "blue": None}}})
        code, body = http(url, "/v1/systemone", pic)
        try:
            a = json.loads(body)["answers"] if code == 200 else None
            ok = code == 422 and "reads text only" in body if recipe == 2 else \
                code == 200 and a["red"]["noul"] > 0.5
            if recipe == 3:
                ok = ok and (list(a["where"]) == ["type", "box", "found", "confidence"]
                             and list(a["all"]) == ["type", "boxes", "count", "at_least", "presence"]
                             and len(a["all"]["presence"]) == 2
                             and list(a["share"]) == ["type", "number", "interval", "unit"]
                             and list(a["colours"]) == ["type", "choices", "probabilities"]
                             and "red" in a["colours"]["choices"])
        except Exception:
            ok = False
        report("/v1/systemone, a picture", None if ok else "%d %s" % (code, body[:160]))
        if recipe == 3:   # a read points into the state: api.py's keys, and the text at its span
            code, body = http(url, "/v1/systemone", {"state": state, "questions": {
                "which": {"type": "text", "instructions": "Which charge should be refunded?"}}})
            try:
                w = json.loads(body)["answers"]["which"]
                ok = (code == 200 and list(w) == ["type", "text", "span", "found"] and w["found"] > 0.5
                      and w["text"] == state[w["span"][0]:w["span"][1]])
            except Exception:
                ok = False
            report("/v1/systemone, a read", None if ok else "%d %s" % (code, body[:160]))
        for what, req, status, text in (
                ("unknown type 422", {"state": "x", "questions": {"a": {"type": "boxes", "instructions": "x"}}},
                 422, "boxes"),
                ("unreferenced asset 400", dict(pic, state="no reference here"), 400, "pic-1") if recipe != 2
                else ("an asset 422", dict(pic, state="no reference here"), 422, "text only"),
                ("no questions 422", {"state": "x", "questions": {}}, 422, "questions")) + ((
                ("a date read 422", {"state": "x", "questions": {"a": {"type": "date", "instructions": "When?"}}},
                 422, "parsing.py"),) if recipe == 3 else ()):
            code, body = http(url, "/v1/systemone", req)
            ok = code == status and text in body and '"error"' in body
            report(what, None if ok else "%d %s" % (code, body[:160]))
        # TypeSafe reads both; this server reads neither, and says 415
        for what, data, hdr in (
                ("compressed body 415", zlib.compress(b"{}"),
                 {"Content-Type": "application/json", "Content-Encoding": "gzip"}),
                ("multipart body 415", b"--b\r\n\r\n{}\r\n--b--\r\n",
                 {"Content-Type": "multipart/form-data; boundary=b"})):
            rq = urllib.request.Request(url + "/v1/systemone", data=data, headers=hdr)
            try:
                code = urllib.request.urlopen(rq, timeout=60).status
            except urllib.error.HTTPError as e:
                code = e.code
            report(what, None if code == 415 else "got %d" % code)
    finally:
        srv.terminate()
        srv.wait()
    return bad


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "models/minicpm5-1b.pnf"
    pinfer = os.environ.get("PINFER", "./pinfer")
    bad = 0

    p = header_params(model)
    if "decide.recipe" in p:
        print("model      : %s (a decision model)" % model)
        bad = decide_checks(pinfer, model, p["decide.recipe"])
        print()
        print("PASS" if not bad else "FAIL: %d case(s)" % bad)
        return 1 if bad else 0
    if "embed.pool" in p or "rerank.yes" in p:
        print("model      : %s (%s)" % (model, "embedder" if "embed.pool" in p else "reranker"))
        bad = kind_checks(pinfer, model, p)
        print()
        print("PASS" if not bad else "FAIL: %d case(s)" % bad)
        return 1 if bad else 0
    n_eos = p.get("tok.n_eos", 0)
    eos = [p.get("tok.eos%d" % i) for i in range(n_eos)]
    print("model      : %s" % model)
    print("stop tokens: bos=%s eos=%s" % (p.get("tok.bos"), eos))
    if n_eos == 0:
        print("FAIL  no stop tokens recorded")
        bad += 1
    # and the other way round: a chat model is no embedder, reranker or decider
    for args, want in ((["embed", model, "hello"], "not an embedding model"),
                       (["rerank", model, "--query", "q", "doc"], "not a reranker"),
                       (["decide", model, "-q", os.devnull, "state"], "not a decision model")):
        why = refused(pinfer, args, want)
        if why:
            print("FAIL  %s refused: %s" % (args[0], why))
            bad += 1
    print()

    for prompt, limit in CASES:
        text, n = run(pinfer, model, prompt, max(limit or 0, REASONING_CEILING) + 64)
        excerpt = text.replace("\n", " ")[:60]
        # A model that always reasons (LFM2.5-2.6B opens <think> in its own
        # generation prompt) spends its tokens before the answer, so the limit
        # is held against the answer after </think>, counted in words, which
        # never exceeds its tokens. The reasoning gets a separate, generous
        # ceiling: a model that does not stop blows through it.
        close = next((c for c in THINK_CLOSE if c in text), None)
        if close:
            answer = text.rsplit(close, 1)[1]
            excerpt = answer.strip().replace("\n", " ")[:60]
            if n > REASONING_CEILING:
                print("FAIL  %-50s %4d tokens (reasoning ceiling %d)" % (repr(prompt)[:50], n, REASONING_CEILING))
                print("      %s..." % excerpt)
                bad += 1
                continue
            n = len(answer.split())
        if n < 0:
            print("FAIL  could not read a token count from: %s" % prompt)
            bad += 1
        elif limit is None and n >= REASONING_CEILING + 64:
            print("FAIL  %-50s %4d tokens: it did not stop" % (repr(prompt)[:50], n))
            print("      %s..." % excerpt)
            bad += 1
        elif limit is not None and n > limit:
            print("FAIL  %-50s %4d tokens (limit %d)" % (repr(prompt)[:50], n, limit))
            print("      %s..." % excerpt)
            bad += 1
        else:
            print("ok    %-50s %4d tokens" % (repr(prompt)[:50], n))
            print("      %s" % excerpt)

    print()
    print("PASS" if not bad else "FAIL: %d case(s)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
