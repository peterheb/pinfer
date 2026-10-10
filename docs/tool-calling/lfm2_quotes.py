"""lfm2_quotes.py MODEL: LFM2.5's own odds of `='` against `="` where a string
argument starts, after "<|tool_call_start|>[get_weather(city" on four of the
capability prompts, the prompt rendered by pinfer with the tools.

    python3 docs/tool-calling/lfm2_quotes.py ~/pinfer/models/lfm2.5-350m.pnf

On 2026-10-10: 350M and 1.2B put 1.000 on `="`, 2.6B 1.000 on `='`."""
import json, os, subprocess, sys, tempfile
PINFER = os.path.expanduser("~/pinfer/pinfer")
model = sys.argv[1]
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
CASES = [("What's the weather like in Paris right now?", [WEATHER, TIME, BOOK], "get_weather(city"),
         ("What time is it in Tokyo?", [WEATHER, TIME, BOOK], "get_time(city"),
         ("Book me a table at Chez Nous for 4 people, outdoors please.", [BOOK], "book_table(restaurant"),
         ("What's the weather in Miami? Give it to me in fahrenheit.", [WEATHER], "get_weather(city")]
tmp = tempfile.mkdtemp()
for q, tools, lead in CASES:
    mp, tp = os.path.join(tmp, "m.json"), os.path.join(tmp, "t.json")
    json.dump([{"role": "user", "content": q}], open(mp, "w"))
    json.dump(tools, open(tp, "w"))
    p = subprocess.run([PINFER, model, "--dump-prompt", "--messages", mp, "--tools", tp, "--no-warm"],
                       capture_output=True).stdout.decode()[:-1]
    p += "<|tool_call_start|>[" + lead
    fp = os.path.join(tmp, "p.txt")
    open(fp, "w").write(p)
    r = subprocess.run([PINFER, "logits", model, "--no-warm", "--top", "8", "--json", "--raw", "--file", fp],
                       capture_output=True)
    out = r.stdout.decode()
    try:
        top = json.loads(out.splitlines()[-1])["top"]
        print("%-50s %s" % (lead, "  ".join("%r %.3f" % (t["piece"], t["p"]) for t in top[:6])))
    except Exception:
        print(lead, out[:300], r.stderr.decode()[:300])
