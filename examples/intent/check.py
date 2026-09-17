#!/usr/bin/env python3
"""Score a jsonl file against a running pinfer server.

    ./pinfer serve models/lfm2.5-350m.pnf -p 8800 \
        --lora examples/intent/intent-lfm2.5-350m.pna
    python3 check.py --file wild.jsonl

Every request is temperature 0 and JSON mode, so the answer is always a JSON
value and the run is repeatable. A row counts only if its canonical form is
the expected one: the same steps in the same order with the same fields, and
1 and 1.0 the same number.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_data import system_prompt            # noqa: E402  (same directory)


def canon(obj):
    """What two answers have to agree on. Key order and 1 vs 1.0 are not it."""
    if isinstance(obj, dict):
        return tuple(sorted((k, canon(v)) for k, v in obj.items()))
    if isinstance(obj, list):
        return tuple(canon(v) for v in obj)
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float)):
        return float(obj)
    return obj


def rows(path):
    """(user, expected) from either shape: OpenAI messages, or user/expected."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "messages" in r:
                m = r["messages"]
                out.append((m[1]["content"], json.loads(m[2]["content"])))
            else:
                out.append((r["user"], r["expected"]))
    return out


def ask(server, system, user, lora, draft, timeout=300):
    body = {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
            "temperature": 0, "max_tokens": 256,
            # the engine's default repeat penalty is 1.05, which is right for
            # prose and wrong here: this schema repeats "action" and "device"
            # on every step by design, and penalising that costs answers.
            "repeat_penalty": 1.0}
    if lora:
        body["lora"] = "" if lora == "none" else lora    # "" = no adapter, whatever the server was started with
    if draft is not None:
        body["draft"] = draft
    req = urllib.request.Request(
        server.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", default="http://127.0.0.1:8800")
    ap.add_argument("--file", default=os.path.join(HERE, "val.jsonl"))
    ap.add_argument("--lora", default=None, help="a .pna, as the server sees the path; none = the base model even if the server has --lora")
    ap.add_argument("--draft", type=int, default=None, help="per-request draft K")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--show", type=int, default=5, help="how many mismatches to print")
    a = ap.parse_args(argv)

    data = rows(a.file)
    if a.limit:
        data = data[:a.limit]
    system = system_prompt()
    ok = parsed = 0
    shown = []
    t0 = time.time()
    for user, want in data:
        try:
            text = ask(a.server, system, user, a.lora, a.draft)
        except urllib.error.URLError as e:
            raise SystemExit("%s: %s" % (a.server, e))
        try:
            got = json.loads(text)
            parsed += 1
        except ValueError:
            got = None
        if got is not None and canon(got) == canon(want):
            ok += 1
        elif len(shown) < a.show:
            shown.append((user, want, text))
    dt = time.time() - t0

    print("%s%s" % (os.path.basename(a.file), "  lora %s" % a.lora if a.lora and a.lora != "none" else ("  base" if a.lora else "  server default")))
    print("  %d/%d exact  (%.1f%%)   %d/%d parsed   %.1f s"
          % (ok, len(data), 100.0 * ok / max(1, len(data)), parsed, len(data), dt))
    for user, want, text in shown:
        print("  - %s" % user)
        print("      want %s" % json.dumps(want, ensure_ascii=False))
        print("      got  %s" % text.strip()[:300])
    return 0


if __name__ == "__main__":
    sys.exit(main())
