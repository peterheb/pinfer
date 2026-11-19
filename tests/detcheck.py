"""The same request twice gives the same bits, on whatever backend `make` built.

    python3 tests/detcheck.py ./pinfer models/granite-4.0-350m.pnf [...] [--stem model ...]

Per model:

  - `pinfer logits --dump` over one fixed prompt, RUNS times (20 by default,
    DETCHECK_RUNS to change it), each in a fresh process: every dump must
    hash the same. The prompt is long enough for a full prefill chunk and a
    short one after it. The runs cycle through what the scheduler may do to
    a request - the default pool; PN_RANK_SHUFFLE, a new verdict on the
    cores after every prompt matmul, so pins, pieces and the fast count move
    hundreds of times a run (core/pool.c, "the running verdict"); and pools
    of two and three threads - because scheduling must never change the
    order of a sum.
  - `pinfer serve`, greedy with logprobs, six requests on one server: A
    cold; A again, warm (the server keeps the prefix and re-forwards the last
    position alone); B, which differs from A in its last word or two, so it
    keeps A's prefix and forwards those few tokens as a chunk of their own; A
    again the same way back; something unrelated; and B once more, now from
    near the start, its last words inside a long chunk. Every token and top-5
    logprob of the three A answers must agree, and of the two B answers, and
    the warm A must have reused the cache, or it tested nothing.
  - `pinfer serve` with and without --no-cache, nine requests each: new
    questions under one system turn, a conversation under it carrying on
    between them, one with no system turn, and a completion's full_logits.
    Both must give the same bits, and the new questions must keep the system
    turn, which the server's stem snapshot is for (stem_runs). The files
    after --stem get this step alone.
    The B requests are there because the template decides how a cold prompt
    is cut (serve forwards the generation prompt after its snapshot point on
    its own), and where that tail is one token, cold and warm both forward the
    last position alone and agree whatever the kernels do.

What it holds the engine to is core/generate.c's promise: a prompt position
computes to the same bits in a cold prefill chunk and re-forwarded alone on a
warm request (pn_ctx.panel_order, backend/kernels.h's pn_k_gemm_i8_panel).
tests/kcheck holds each kernel to it; this is the whole engine.

Standard library only, so it runs wherever `make check` finds a python3.
"""
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

RUNS = int(os.environ.get("DETCHECK_RUNS", "20"))
TEXT = ("The lighthouse keeper climbed the spiral stairs every evening at dusk, "
        "counting the steps as his father had taught him: one hundred and twelve, "
        "never more and never less. At the top he trimmed the wick, polished the "
        "great lens until it shone, and wrote the weather in a leather book. Ships "
        "passed in the dark without knowing his name, and that, he said, was the "
        "whole point of the job. One winter night a storm")
A = "In two short sentences, explain why the sky looks blue."
B = "In two short sentences, explain why the sky looks red."
OTHER = "Name three prime numbers greater than one hundred."

bad = 0


def fail(what, why):
    global bad
    print("FAIL %s: %s" % (what, why))
    bad += 1


def logits_runs(pinfer, model):
    hashes = {}
    with tempfile.TemporaryDirectory() as d:
        npy = os.path.join(d, "l.npy")
        t0 = time.time()
        for i in range(RUNS):
            env, extra = dict(os.environ), []
            if i % 4 == 1:
                env["PN_RANK_SHUFFLE"] = "1"
            elif i % 4 == 2:
                extra = ["-t", "2"]
            elif i % 4 == 3:
                env["PN_RANK_SHUFFLE"] = "1"
                extra = ["-t", "3"]
            subprocess.run([pinfer, "logits", model, TEXT, "--raw", "--dump", npy] + extra,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                           env=env)
            h = hashlib.sha256(open(npy, "rb").read()).hexdigest()
            hashes.setdefault(h, []).append(i)
    if len(hashes) != 1:
        fail(model + " logits", "%d runs gave %d different dumps: %s" % (
             RUNS, len(hashes), "; ".join("%s.. runs %s" % (h[:12], r) for h, r in hashes.items())))
    else:
        print("ok   %s: %d runs of logits --dump, one hash %s.. (%.1f s)"
              % (model, RUNS, next(iter(hashes))[:12], time.time() - t0))


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def ask(url, prompt):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": 16, "logprobs": True, "top_logprobs": 5, "stream": False}
    r = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    ch = json.loads(urllib.request.urlopen(r, timeout=900).read())["choices"][0]
    return [(e["token"], e["logprob"], [(t["token"], t["logprob"]) for t in e["top_logprobs"]])
            for e in ch["logprobs"]["content"]]


# A token can hold part of a character: SmolLM2 and Granite cut Japanese
# characters into parts (58 and 18 of the tokens and alternatives the two
# answers below give, on the desktop; Qwen3.5 0, as it holds them whole). Its text in a log-prob is its bytes as Python's
# decode("utf-8", "backslashreplace") gives them, a stray byte as \xNN
# (core/serve.c, sb_tok), so /v1/completions' top_logprobs, an object keyed
# by token, never holds a key twice, as it did when every part was U+FFFD.
JP = "Translate to Japanese: I live in Tokyo. Japanese:"


def token_text(url):
    """(objects with a key twice, tokens whose text is not their bytes', the
    partial tokens seen), over one completion and one chat answer to JP."""
    def post(path, body):
        r = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(r, timeout=900).read()
    twice = []

    def pairs(kv):
        keys = [k for k, _ in kv]
        if len(set(keys)) != len(keys):
            twice.append(keys)
        return dict(kv)
    json.loads(post("/v1/completions", {"prompt": JP, "max_tokens": 12, "temperature": 0,
                                        "logprobs": 5}), object_pairs_hook=pairs)
    ch = json.loads(post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": JP}], "max_tokens": 12, "temperature": 0,
        "logprobs": True, "top_logprobs": 5}))["choices"][0]
    wrong, partial = [], 0
    for e in ch["logprobs"]["content"]:
        for t in [e] + e["top_logprobs"]:
            text = bytes(t["bytes"]).decode("utf-8", "backslashreplace")
            if t["token"] != text:
                wrong.append((t["token"], t["bytes"]))
            partial += text != bytes(t["bytes"]).decode("utf-8", "replace")
    return twice, wrong, partial


def kept(errpath, n):
    """(kept, prompt) from the server's log line for request n (1-based). The
    line is written after the reply goes out, so wait for it by number, as
    tests/toolserve.py does."""
    for _ in range(300):
        lines = [l for l in open(errpath).read().splitlines() if "/completions prefix " in l]
        if len(lines) >= n:
            w = lines[n - 1].split()
            i = w.index("prefix")
            return int(w[i + 1]), int(w[i + 3])
        time.sleep(0.1)
    return 0, 0


def serve_runs(pinfer, model):
    port = free_port()
    url = "http://127.0.0.1:%d" % port
    fd, errpath = tempfile.mkstemp(suffix=".log")
    err = os.fdopen(fd, "w")
    srv = subprocess.Popen([pinfer, "serve", model, "--port", str(port), "--no-warm"],
                           stdout=subprocess.DEVNULL, stderr=err)
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(url + "/health", timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        a1 = ask(url, A)
        a2 = ask(url, A)
        b1 = ask(url, B)
        a3 = ask(url, A)
        ask(url, OTHER)
        b2 = ask(url, B)
        kept_warm = kept(errpath, 2)
        kept_b = kept(errpath, 3)
        twice, wrong, partial = token_text(url)
    finally:
        srv.terminate()
        srv.wait()
        err.close()
        os.unlink(errpath)
    if twice or wrong:
        fail(model + " serve", "log-prob tokens: %d objects hold a key twice (%r), and %d tokens"
             " are not their bytes' text (%r)" % (len(twice), twice[:1], len(wrong), wrong[:2]))
        return
    # B after A keeps nothing on a model that cannot rewind past its snapshot
    # (LFM2.5's conv state): then it is a cold request, which still has to agree
    if not kept_warm[1] or kept_warm[0] == 0:
        fail(model + " serve", "the warm A kept %d of %d tokens: nothing was reused" % kept_warm)
        return
    for name, x, y in (("A warm", a1, a2), ("A after B", a1, a3), ("B from near the start", b1, b2)):
        diff = [i for i, (u, v) in enumerate(zip(x, y)) if u != v]
        if diff or len(x) != len(y):
            i = diff[0] if diff else min(len(x), len(y))
            fail(model + " " + name, "differs at token %d of %d: %r vs %r"
                 % (i, len(x), x[i][:2] if i < len(x) else None, y[i][:2] if i < len(y) else None))
            return
    print("ok   %s: A cold, warm (kept %d of %d) and after B, and B after A (kept %d of %d) and"
          " from near the start agree on %d tokens, top 5 logprobs; each token's text is its"
          " bytes', %d of them part of a character, and no top_logprobs holds a key twice"
          % (model, kept_warm[0], kept_warm[1], kept_b[0], kept_b[1], len(a1), partial))


# The stem snapshot (core/serve.c, prefix_prefill): one-shot questions under
# one system turn, a conversation under it that carries on between them, a
# request with no system turn, and a completion with full_logits. The same
# requests to a server with --no-cache must get the same bits back: every
# token and top-5 logprob, and every logit of the completion. The second and
# later one-shot questions must also keep a prefix, which on a file that
# cannot rewind past its turn snapshot (Qwen3.5's delta states, LFM2.5's conv
# carries) only the stem gives them: before it, both kept 0.
SYSTEM = ("You are the help desk assistant for a small public library in a mountain town. "
          "Answer in one or two plain sentences. The library opens at nine in the morning "
          "and closes at six in the evening, except on Sundays, when it is closed all day. "
          "Members may borrow up to eight books at once for three weeks, and renew each one "
          "twice unless someone else has reserved it. Late books cost ten cents a day. The "
          "reading room on the second floor is quiet and has power sockets at every desk. "
          "Children's story time is on Wednesday afternoons at four. If you do not know "
          "the answer, say so and suggest asking at the front desk.")
ONE_SHOT = ["When does the library open on Saturday?", "How many books can I borrow?",
            "Is there somewhere quiet to work with a laptop?", "What does a late book cost?"]
CONV = ["Hello, I just moved to town.", "Can my daughter come to story time?",
        "And what day is it on again?"]


def chat_body(msgs):
    return {"model": "x", "messages": msgs, "temperature": 0, "max_tokens": 10,
            "logprobs": True, "top_logprobs": 5, "stream": False}


def stem_sequence():
    """(path, body) for each request, in order."""
    sys_msg = {"role": "system", "content": SYSTEM}
    conv = [sys_msg]
    seq = []

    def turn(i):
        conv.append({"role": "user", "content": CONV[i]})
        seq.append(("/v1/chat/completions", chat_body(list(conv))))
        conv.append({"role": "assistant", "content": "Welcome! Happy to help with that."})

    turn(0)
    seq.append(("/v1/chat/completions", chat_body([sys_msg, {"role": "user", "content": ONE_SHOT[0]}])))
    seq.append(("/v1/chat/completions", chat_body([sys_msg, {"role": "user", "content": ONE_SHOT[1]}])))
    turn(1)
    seq.append(("/v1/chat/completions", chat_body([sys_msg, {"role": "user", "content": ONE_SHOT[2]}])))
    turn(2)
    seq.append(("/v1/chat/completions", chat_body([{"role": "user", "content": ONE_SHOT[3]}])))
    seq.append(("/v1/chat/completions", chat_body([sys_msg, {"role": "user", "content": ONE_SHOT[3]}])))
    seq.append(("/v1/completions", {"prompt": SYSTEM + "\nQ: " + ONE_SHOT[0] + "\nA:",
                                    "max_tokens": 1, "temperature": 0, "full_logits": True}))
    return seq


# the one-shot questions after the first, which share only the system turn
# with the request before them
STEM_HITS = (2, 4)


def stem_server(pinfer, model, extra):
    port = free_port()
    url = "http://127.0.0.1:%d" % port
    fd, errpath = tempfile.mkstemp(suffix=".log")
    err = os.fdopen(fd, "w")
    srv = subprocess.Popen([pinfer, "serve", model, "--port", str(port), "--no-warm"] + extra,
                           stdout=subprocess.DEVNULL, stderr=err)
    out, kepts = [], []
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(url + "/health", timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        seq = stem_sequence()
        for path, body in seq:
            r = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                       headers={"Content-Type": "application/json"})
            out.append(json.loads(urllib.request.urlopen(r, timeout=900).read()))
        kepts = [kept(errpath, i + 1) for i in range(len(seq))]
    finally:
        srv.terminate()
        srv.wait()
        err.close()
        os.unlink(errpath)
    return out, kepts


def stem_runs(pinfer, model):
    t0 = time.time()
    warm, kw = stem_server(pinfer, model, [])
    cold, _ = stem_server(pinfer, model, ["--no-cache"])
    for i, (a, b) in enumerate(zip(warm, cold)):
        if "full_logits" in a:
            x, y = a["full_logits"], b["full_logits"]
        else:
            x, y = a["choices"][0]["logprobs"]["content"], b["choices"][0]["logprobs"]["content"]
        if x != y:
            fail(model + " stem", "request %d differs with and without --no-cache" % (i + 1))
            return
    for i in STEM_HITS:
        if kw[i][0] == 0:
            fail(model + " stem", "request %d, a new question under the same system turn, kept 0"
                 " of %d tokens" % (i + 1, kw[i][1]))
            return
    print("ok   %s: %d requests under one system turn, a conversation between them, agree with"
          " --no-cache to the bit (logprobs, and a completion's %d logits); kept per request %s"
          " (%.1f s)" % (model, len(warm), len(warm[-1]["full_logits"]),
                         " ".join("%d/%d" % k for k in kw), time.time() - t0))


def main():
    pinfer = sys.argv[1]
    stem_only = False
    for m in sys.argv[2:]:
        if m == "--stem":          # the files after it get stem_runs alone
            stem_only = True
            continue
        if not os.path.exists(m):
            print("skip %s: not here" % m)
            continue
        if not stem_only:
            logits_runs(pinfer, m)
            serve_runs(pinfer, m)
        stem_runs(pinfer, m)
    print("%s: %d failures" % ("FAIL" if bad else "ok", bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
