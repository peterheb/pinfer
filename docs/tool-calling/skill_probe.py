"""Unconstrained tool skill: llmprobe 0.6.16's six capability prompts, rendered
by each checkpoint's own Jinja with its tools, fed to pinfer --raw greedy.

    ~/.venv-pinfer/bin/python docs/tool-calling/skill_probe.py [model ...]

pinfer has no tool rendering, so the prompt is HuggingFace's and pinfer only
decodes it. `--raw` prepends the file's bos, so the Jinja's own copy is cut
off the text; SmolLM3's template writes none and its file has one, so its
six prompts carry one bos the chat path would not. The CLI does not print
control tokens: Gemma 4's <|tool_call> and <|"|> and LFM2.5's
<|tool_call_start|> are generated but do not show in the output."""
import json, os, subprocess, sys, tempfile
from transformers import AutoTokenizer

D = os.path.expanduser('~/pinfer-models/dl/')
M = os.path.expanduser('~/pinfer/models/')
PINFER = os.path.expanduser('~/pinfer/pinfer')
OUT = tempfile.mkdtemp(prefix="pinfer-tools-")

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
TASKS = [
    ("select-weather", "What's the weather like in Paris right now?", MENU),
    ("select-time", "What time is it in Tokyo?", MENU),
    ("restraint-chitchat", "Hello! How are you doing today?", MENU),
    ("restraint-knowledge", "What is the capital of France?", MENU),
    ("args-typed", "Book me a table at Chez Nous for 4 people, outdoors please.", [BOOK]),
    ("args-enum", "What's the weather in Miami? Give it to me in fahrenheit.", [WEATHER]),
]
FAMS = [
    ("qwen3.5-0.8b", "Qwen3.5-0.8B"), ("qwen3.5-2b", "Qwen3.5-2B"),
    ("gemma-4-e2b", "gemma-4-E2B-it"),
    ("lfm2.5-350m", "LFM2.5-350M"), ("lfm2.5-1.2b", "LFM2.5-1.2B-Instruct"),
    ("smollm3-3b", "SmolLM3-3B"),
    ("granite-4.0-1b", "granite-4.0-1b"), ("granite-4.2-3b", "granite-4.2-3b"),
    ("minicpm5-2b", "MiniCPM5-2B"),
    ("llama-3.2-1b", "Llama-3.2-1B-Instruct"), ("llama-3.2-3b", "Llama-3.2-3B-Instruct"),
    ("spark-x2.5-1.7b", "Spark-X2.5-1.7B"),
    ("k2-horizon-0.9b", "K2-Horizon-0.9B"),
]
only = sys.argv[1:]
res = {}
for pnf, hf in FAMS:
    if only and pnf not in only:
        continue
    tok = AutoTokenizer.from_pretrained(D + hf, trust_remote_code=False)
    tmpl = tok.chat_template or ""
    kw = {"enable_thinking": False} if "enable_thinking" in tmpl else {}
    if "reasoning_effort" in tmpl and "ifm" in tmpl:
        kw["reasoning_effort"] = "low"
    n = 512 if "ifm" in tmpl else 160
    for tid, q, tools in TASKS:
        text = tok.apply_chat_template([{"role": "user", "content": q}], tools=tools,
                                       tokenize=False, add_generation_prompt=True, **kw)
        # --raw prepends the file's bos itself; drop the Jinja's copy
        for b in (tok.bos_token, "<|begin_of_text|>", "<bos>", "<s>", "<|startoftext|>",
                  "<｜start▁of▁sentence｜>"):
            if b and text.startswith(b):
                text = text[len(b):]
                break
        p = os.path.join(OUT, "prompt-%d.txt" % os.getpid())
        with open(p, "w") as f:
            f.write(text)
        r = subprocess.run([PINFER, M + pnf + ".pnf", "--raw", "--file", p, "--temp", "0",
                            "-n", str(n), "-t", "6", "--no-stats", "--no-warm", "--draft", "0"],
                           capture_output=True, timeout=600)
        out = r.stdout.decode("utf-8", "replace")
        res[(pnf, tid)] = out
        print("=== %s %s\n%s" % (pnf, tid, out.strip()[-400:]), flush=True)
