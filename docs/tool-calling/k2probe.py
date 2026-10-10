"""k2probe.py: K2-Horizon's tool skill under each presentation and call format.

    ~/.venv-pinfer/bin/python docs/tool-calling/k2probe.py K2-Horizon-0.9B k2-horizon-0.9b.pnf


llmprobe 0.6.16's six capability prompts (docs/tool-calling/skill_probe.py),
rendered by the checkpoint's own Jinja with each pair of
tool_presentation_format (markdown, the default, or json) and
tool_call_format (xml, the default, or json), decoded
unconstrained by pinfer --raw: greedy, and four samples at temperature 0.7
(seeds 1-4), reasoning_effort low as in the study. Each output is scored as
llmprobe scores the row: the right tool called (select), no call (restraint),
the right arguments with the right types (args); a call is parsed in the
format it was asked for, and one that does not parse is malformed. Raw
result: k2probe-2026-10-10.txt."""
import json, os, re, subprocess, sys, tempfile
from transformers import AutoTokenizer

D = os.path.expanduser('~/pinfer-models/dl/')
M = os.path.expanduser('~/pinfer/models/')
PINFER = os.path.expanduser('~/pinfer/pinfer')

def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": req, "additionalProperties": False}}}
WEATHER = fn("get_weather", "Get the current weather for a city.",
             {"city": {"type": "string", "description": "City name, e.g. Paris"},
              "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"])
TIME = fn("get_time", "Get the current local time in a city.", {"city": {"type": "string"}}, ["city"])
BOOK = fn("book_table", "Book a restaurant table.",
          {"restaurant": {"type": "string"}, "party_size": {"type": "integer"}, "outdoor": {"type": "boolean"}},
          ["restaurant", "party_size", "outdoor"])
EMAIL = fn("send_email", "Send an email to a recipient.",
           {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
           ["to", "subject", "body"])
MENU = [WEATHER, TIME, BOOK, EMAIL]

def ok_weather(c, city):
    return c and c[0]["name"] == "get_weather" and city.lower() in str(c[0]["arguments"].get("city", "")).lower()
TASKS = [
    ("select", "What's the weather like in Paris right now?", MENU, lambda c: ok_weather(c, "paris")),
    ("select", "What time is it in Tokyo?", MENU,
     lambda c: c and c[0]["name"] == "get_time" and "tokyo" in str(c[0]["arguments"].get("city", "")).lower()),
    ("restraint", "Hello! How are you doing today?", MENU, lambda c: not c),
    ("restraint", "What is the capital of France?", MENU, lambda c: not c),
    ("args", "Book me a table at Chez Nous for 4 people, outdoors please.", [BOOK],
     lambda c: c and c[0]["name"] == "book_table" and c[0]["arguments"].get("party_size") == 4
     and c[0]["arguments"].get("outdoor") is True and "chez" in str(c[0]["arguments"].get("restaurant", "")).lower()),
    ("args", "What's the weather in Miami? Give it to me in fahrenheit.", [WEATHER],
     lambda c: ok_weather(c, "miami") and c[0]["arguments"].get("unit") == "fahrenheit"),
]

def calls_xml(out):
    found, bad = [], 0
    for m in re.finditer(r"<ifm\|tool_call>(.*?)</ifm\|tool_call>", out, re.S):
        body = m.group(1)
        name = body.split("<ifm|arg_key>")[0].strip()
        args = {}
        for k, v in re.findall(r"<ifm\|arg_key>(.*?)</ifm\|arg_key>\s*<ifm\|arg_value>(.*?)</ifm\|arg_value>", body, re.S):
            try:
                args[k] = json.loads(v) if v[:1] in "[{" or v in ("true", "false", "null") or re.fullmatch(r"-?\d+(\.\d+)?", v) else v
            except Exception:
                args[k] = v
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            bad += 1
            continue
        found.append({"name": name, "arguments": args})
    if "<ifm|tool_calls>" in out and not found:
        bad += 1
    return found, bad

def calls_json(out):
    found, bad = [], 0
    for m in re.finditer(r"<ifm\|tool_call>(.*?)</ifm\|tool_call>", out, re.S):
        try:
            j = json.loads(m.group(1))
            a = j.get("arguments", {})
            if isinstance(a, str):
                a = json.loads(a)
            found.append({"name": j.get("name"), "arguments": a})
        except Exception:
            bad += 1
    if "<ifm|tool_calls>" in out and not found:
        bad += 1
    return found, bad

def main():
    hf, pnf = sys.argv[1], sys.argv[2]
    tok = AutoTokenizer.from_pretrained(D + hf, trust_remote_code=False)
    bos = tok.bos_token or ""
    tmp = tempfile.mkdtemp()
    for pres, cf in (("markdown", "xml"), ("json", "xml"), ("markdown", "json"), ("json", "json")):
        score = {"select": [0, 0], "restraint": [0, 0], "args": [0, 0]}
        malformed = 0
        ntok = []
        for kind, q, tools, good in TASKS:
            text = tok.apply_chat_template([{"role": "user", "content": q}], tools=tools, tokenize=False,
                                           add_generation_prompt=True, reasoning_effort="low",
                                           tool_call_format=cf, tool_presentation_format=pres)
            if bos and text.startswith(bos):
                text = text[len(bos):]
            ntok.append(len(tok(text, add_special_tokens=False)["input_ids"]))
            p = os.path.join(tmp, "p.txt")
            open(p, "w").write(text)
            for seed, temp in [(0, "0"), (1, "0.7"), (2, "0.7"), (3, "0.7"), (4, "0.7")]:
                r = subprocess.run([PINFER, M + pnf, "--raw", "--file", p, "--temp", temp,
                                    "--seed", str(seed), "-n", "512", "--no-stats", "--no-warm", "--draft", "0", "-t", "14"],
                                   capture_output=True, timeout=900)
                out = r.stdout.decode("utf-8", "replace")
                c, bad = (calls_xml if cf == "xml" else calls_json)(out)
                malformed += bad
                score[kind][0] += 1 if good(c) else 0
                score[kind][1] += 1
        print("%s %-8s %-4s prompt %4d-%4d ids  select %d/%d  restraint %d/%d  args %d/%d  malformed %d" % (
            pnf, pres, cf, min(ntok), max(ntok), score["select"][0], score["select"][1],
            score["restraint"][0], score["restraint"][1], score["args"][0], score["args"][1], malformed), flush=True)

main()
