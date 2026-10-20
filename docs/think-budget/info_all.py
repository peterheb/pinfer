"""Per shipped file: chat id, gen.* params, and the prompts pinfer renders with
thinking on and off. Writes models.json next to the scripts dir."""
import json, os, re, subprocess, sys

PINFER = sys.argv[1]
MODELS = os.path.expanduser("~/pinfer/models")
OUT = os.path.expanduser("~/pinfer-models/tmp/think-budget/models_info.json")
NAMES = ["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-9b-mimo26",
         "gemma-4-e2b", "gemma-4-e4b", "granite-4.2-3b", "granite-4.2-8b",
         "k2-horizon-0.9b", "k2-horizon-3.7b", "smollm3-3b", "lfm2.5-2.6b",
         "minicpm5-1b", "minicpm5-2b", "spark-x2.5-1.7b", "spark-x2.5-4b"]
Q = "QUESTION_HERE"
res = {}
for n in NAMES:
    f = os.path.join(MODELS, n + ".pnf")
    info = subprocess.run([PINFER, "info", f], capture_output=True, text=True).stdout
    params = {}
    for line in info.splitlines():
        m = re.match(r"\s+(gen\.\S+|tok\.chat)\s+(\S+)", line)
        if m:
            params[m.group(1)] = float(m.group(2))
    d = {"file": f, "params": params}
    for think in (0, 1):
        args = [PINFER, f, "--dump-prompt", "--no-warm"] + (["--think"] if think else []) + ["--", Q]
        p = subprocess.run(args, capture_output=True, text=True)
        d["prompt_think" if think else "prompt_plain"] = p.stdout[:-1] if p.stdout.endswith("\n") else p.stdout
        if p.returncode:
            d["err" + str(think)] = p.stderr[-300:]
    for eff in ("medium",):
        args = [PINFER, f, "--dump-prompt", "--no-warm", "--think", "--reasoning-effort", eff, "--", Q]
        p = subprocess.run(args, capture_output=True, text=True)
        d["prompt_think_" + eff] = p.stdout[:-1] if p.stdout.endswith("\n") else p.stdout
    res[n] = d
    print(n, params.get("tok.chat"), {k: v for k, v in params.items() if k.startswith("gen.")})
json.dump(res, open(OUT, "w"), indent=1)
