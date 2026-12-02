"""Tool calling through `pinfer serve`, where tests/toolcheck.c cannot see:
the OpenAI shapes, streaming, and the prefix cache.

    python3 tests/toolserve.py ./pinfer models/qwen3.5-0.8b.pnf [...]

Per model, a server on a free port, and at temperature 0:

  - a forced call, an `auto` call and two parallel calls, each asked for
    twice - streamed and not - and the streamed deltas reassembled must be
    the non-streamed message byte for byte: the same content, the same names
    and ids, the same `arguments` strings, the same finish reason. Every
    call's arguments parse as a JSON object.
  - tool_choice "none" on a request for the tool: 200 and no tool_calls.
  - a call sent back with its result: 200 and text.
  - the second request with the same tools reuses the cached prefix past the
    whole tool block (the server's log line says how many tokens it kept).
  - /v1/models says the model takes tools, and a request for a model that
    does not (a family whose calls this build does not constrain) is a 400
    naming the family.

Standard library only, so it runs wherever `make check` finds a python3.
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name, e.g. Paris"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city"], "additionalProperties": False}}}
TIME = {"type": "function", "function": {
    "name": "get_time", "description": "Get the current local time in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"], "additionalProperties": False}}}

# Templates whose replay of the model's turn is not what it wrote, so that the
# agent's next request cannot keep its call (see check)
RESPELL = ("lfm2", "lfm2+think", "lfm2+reason", "chatml+think", "smollm3", "k2", "k2-nobos")

# Templates that do not replay a past call at all (SmolLM3)
DROPS_CALLS = ("smollm3",)

bad = 0
answered = 0    # requests the current server has answered with a 200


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


def post(url, body, stream=False):
    global answered
    body = dict(body, model="x", stream=stream)
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=900)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    data = r.read().decode()
    answered += 1
    if not stream:
        return 200, json.loads(data)
    frames = [json.loads(l[6:]) for l in data.splitlines()
              if l.startswith("data: ") and l != "data: [DONE]"]
    return 200, frames


def reassemble(frames):
    """A streamed reply as the message it adds up to, the way an SDK does it."""
    content, calls, finish = "", {}, None
    for f in frames:
        ch = f["choices"][0]
        d = ch.get("delta", {})
        content += d.get("content") or ""
        for tc in d.get("tool_calls") or []:
            c = calls.setdefault(tc["index"], {"function": {"arguments": ""}, "type": "function"})
            if "id" in tc:
                c["id"] = tc["id"]
            fn = tc.get("function") or {}
            if "name" in fn:
                c["function"]["name"] = fn["name"]
            c["function"]["arguments"] += fn.get("arguments") or ""
        finish = ch.get("finish_reason") or finish
    calls = [calls[i] for i in sorted(calls)]
    msg = {"content": content or None}
    if calls:
        msg["tool_calls"] = calls
    return msg, finish


def plain(msg):
    out = {"content": msg.get("content") or None}
    if msg.get("tool_calls"):
        out["tool_calls"] = [{"id": c["id"], "type": c["type"], "function": c["function"]}
                             for c in msg["tool_calls"]]
    return out


def same_both_ways(url, name, body, want_calls):
    code, r = post(url, body)
    code2, frames = post(url, body, stream=True)
    if code != 200 or code2 != 200:
        fail(name, "HTTP %s / %s: %s" % (code, code2, r if code != 200 else frames))
        return None
    whole, fin = plain(r["choices"][0]["message"]), r["choices"][0]["finish_reason"]
    streamed, sfin = reassemble(frames)
    # ids carry the request number, which differs between the two requests
    strip = lambda m: dict(m, tool_calls=[dict(c, id=c["id"].rsplit("_", 1)[-1])
                                          for c in m.get("tool_calls", [])])
    if strip(whole) != strip(streamed) or fin != sfin:
        fail(name, "streamed %r %s, not %r %s" % (streamed, sfin, whole, fin))
        return None
    calls = whole.get("tool_calls", [])
    if want_calls and (not calls or fin != "tool_calls"):
        fail(name, "no call (finish %s): %r" % (fin, whole))
        return None
    ids = set()
    for c in calls:
        ids.add(c["id"])
        try:
            a = json.loads(c["function"]["arguments"])
            if not isinstance(a, dict):
                raise ValueError("not an object")
        except ValueError as e:
            fail(name, "arguments %r: %s" % (c["function"]["arguments"], e))
    if len(ids) != len(calls):
        fail(name, "two calls share an id")
    print("ok   %s: %s, streamed = whole" % (name, ", ".join(
        "%s(%s)" % (c["function"]["name"], c["function"]["arguments"]) for c in calls) or "no call"))
    return whole


def kept_by_last(errpath):
    """(kept, prompt) from the server's log line for the request it answered
    last. Every 200 writes exactly one such line, but after the response has
    gone out, so the client can hold the reply before the line exists. Reading
    whichever line was last then reads the previous request's: on pi5c
    (neon-dp) that failed "cache" and "agent cache" in 2 to 4 of 4 runs while
    the log itself was the same every run. So wait for the line by number."""
    for _ in range(300):
        lines = [l for l in open(errpath).read().splitlines() if "/completions prefix " in l]
        if len(lines) >= answered:
            words = lines[answered - 1].split()
            i = words.index("prefix")
            return int(words[i + 1]), int(words[i + 3])
        time.sleep(0.1)
    return 0, 1


def check(pinfer, model):
    global answered
    answered = 0
    port = free_port()
    log = open(os.devnull if not os.environ.get("TOOLSERVE_LOG") else os.environ["TOOLSERVE_LOG"], "w")
    errpath = "/tmp/toolserve-%d.log" % port
    err = open(errpath, "w")
    srv = subprocess.Popen([pinfer, "serve", model, "--port", str(port), "--no-warm"],
                           stdout=log, stderr=err)
    url = "http://127.0.0.1:%d" % port
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(url + "/health", timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        models = json.loads(urllib.request.urlopen(url + "/v1/models").read())
        takes = models["data"][0]["pinfer"]["tools"]
        q = lambda t: [{"role": "user", "content": t}]
        if not takes:
            code, r = post(url, {"messages": q("Weather in Paris?"), "tools": [WEATHER]})
            if code != 400 or "not supported for the" not in r:
                fail(model, "a model without tools answered %s: %s" % (code, r))
            else:
                print("ok   %s: no tools here, and a request with them is a 400 naming the family" % model)
            return
        # a family that always reasons gets the room to finish before it calls
        always = models["data"][0]["pinfer"]["reasoning"] == "always"
        base = {"temperature": 0, "max_tokens": 512 if always else 128}
        same_both_ways(url, model + " required", dict(base, messages=q("What's the weather in Paris?"),
                       tools=[WEATHER], tool_choice="required"), True)
        same_both_ways(url, model + " auto", dict(base, messages=q("What's the weather in Berlin?"),
                       tools=[WEATHER, TIME]), True)
        same_both_ways(url, model + " parallel", dict(base, max_tokens=256, messages=q(
                       "What's the weather AND the current time in Tokyo? Call both tools."),
                       tools=[WEATHER, TIME], tool_choice="required"), True)
        same_both_ways(url, model + " auto, no call", dict(base, messages=q("Hello! How are you?"),
                       tools=[WEATHER, TIME]), False)
        code, r = post(url, dict(base, messages=q("What's the weather in Paris? Use the weather tool."),
                                 tools=[WEATHER], tool_choice="none"))
        if code != 200 or r["choices"][0]["message"].get("tool_calls"):
            fail(model + " none", "%s %r" % (code, r))
        else:
            print("ok   %s none: no call" % model)
        hist = q("What's the weather in Paris?") + [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
             "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 18, "conditions": "rain"}'}]
        code, r = post(url, dict(base, messages=hist, tools=[WEATHER]))
        chat = models["data"][0]["pinfer"]["chat"]
        if code == 200 and chat in DROPS_CALLS and r["choices"][0]["message"].get("tool_calls"):
            # the template replayed the history without the call, so the
            # model asks again: the template's doing, and so not a failure
            print("ok   %s: a result back gets the call again - the template drops a past call" % model)
        elif code != 200 or not r["choices"][0]["message"].get("content"):
            fail(model + " result", "%s %r" % (code, r))
        else:
            print("ok   %s: a result back gets an answer: %.60r" % (model, r["choices"][0]["message"]["content"]))
        # the prefix cache: two different questions under the same tools
        post(url, dict(base, max_tokens=4, messages=q("Is it cold in Oslo?"), tools=[WEATHER, TIME]))
        post(url, dict(base, max_tokens=4, messages=q("Is it warm in Rome?"), tools=[WEATHER, TIME]))
        k, n = kept_by_last(errpath)
        new_q = k
        if k < n - 30:
            fail(model + " cache", "the second request kept %d of %d tokens" % (k, n))
        else:
            print("ok   %s: a new question under the same tools kept %d of %d tokens" % (model, k, n))
        # and an agent's next step: the call it made, sent back with its result
        code, r1 = post(url, dict(base, messages=q("What's the weather in Lyon?"), tools=[WEATHER, TIME],
                                  tool_choice="required"))
        if code == 200 and r1["choices"][0]["message"].get("tool_calls"):
            c = r1["choices"][0]["message"]["tool_calls"][0]
            nxt = q("What's the weather in Lyon?") + [
                {"role": "assistant", "content": None, "tool_calls": [c]},
                {"role": "tool", "tool_call_id": c["id"], "content": "14 C, cloudy"}]
            post(url, dict(base, max_tokens=4, messages=nxt, tools=[WEATHER, TIME]))
            k, _ = kept_by_last(errpath)
            p1 = r1["usage"]["prompt_tokens"]
            # A family whose Jinja replays the turn otherwise than the model
            # wrote it cannot keep the call: LFM2.5-350M and 1.2B quote a
            # string argument with " and their Jinja with '; a family that
            # always reasons (LFM2.5-2.6B and 8B-A1B, K2-Horizon) loses the reasoning, which a client
            # does not send back; MiniCPM5-1B's replay of a past turn leaves
            # out the empty think block its generation prompt ends in; SmolLM3's
            # drops the call. Then the tool block is what is kept, as for a
            # new question.
            chat = models["data"][0]["pinfer"]["chat"]
            want = new_q if chat in RESPELL else p1
            if k < want:
                fail(model + " agent cache", "kept %d, the first request's prompt was %d" % (k, p1))
            else:
                print("ok   %s: the agent's next request kept %d tokens (the first prompt was %d)"
                      % (model, k, p1))
    finally:
        srv.terminate()
        srv.wait()
        err.close()
        os.unlink(errpath)


def main():
    pinfer = sys.argv[1]
    for m in sys.argv[2:]:
        if not os.path.exists(m):
            print("skip %s: not here" % m)
            continue
        check(pinfer, m)
    print("%s: %d failures" % ("FAIL" if bad else "ok", bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
