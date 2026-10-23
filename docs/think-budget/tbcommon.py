"""Shared pieces of the think-budget study: which files reason and how their
block is spelled (mirrors pn_chat_think_spec in core/chat.c), the question
sets, the prompts, and the graders."""
import json, os, random, re

ROOT = os.path.expanduser("~/pinfer-models/tmp/think-budget")
DL = os.path.expanduser("~/pinfer-models/dl")
INFO = json.load(open(os.path.join(ROOT, "models_info.json")))

# THINK_FORCE in core/chat.c
FORCE_PRE = ("\n\nConsidering the limited time by the user, I have to give the solution "
             "based on the thinking directly now.\n")

# name: (hf dir, prompt opens the block, open, open_tail, close, force_post, has switch)
SPEC = {
    "qwen3.5-0.8b":      ("Qwen3.5-0.8B", 1, "<think>", None, "</think>", "\n\n", 1),
    "qwen3.5-2b":        ("Qwen3.5-2B", 1, "<think>", None, "</think>", "\n\n", 1),
    "qwen3.5-4b":        ("Qwen3.5-4B", 1, "<think>", None, "</think>", "\n\n", 1),
    "qwen3.5-9b":        ("Qwen3.5-9B", 1, "<think>", None, "</think>", "\n\n", 1),
    "qwen3.5-9b-mimo26": ("MiMo-V2.6-Distill-Qwen-9B", 0, "<think>", None, "</think>", "", 1),
    "gemma-4-e2b":       ("gemma-4-E2B-it", 0, "<|channel>", "thought\n", "<channel|>", "", 1),
    "gemma-4-e4b":       ("gemma-4-E4B-it", 0, "<|channel>", "thought\n", "<channel|>", "", 1),
    "granite-4.2-3b":    ("granite-4.2-3b", 1, "<think>", None, "</think>", "", 1),
    "granite-4.2-8b":    ("granite-4.2-8b", 1, "<think>", None, "</think>", "", 1),
    "smollm3-3b":        ("SmolLM3-3B", 0, "<think>", None, "</think>", "\n\n", 1),
    "lfm2.5-2.6b":       (ROOT + "/hf/LFM2.5-2.6B", 1, "<think>", None, "</think>", "\n\n", 0),
    "minicpm5-2b":       (ROOT + "/hf/MiniCPM5-2B", 1, "<think>", None, "</think>", "\n\n", 1),
    "minicpm5-1b":       (ROOT + "/hf/MiniCPM5-1B", 1, "<think>", None, "</think>", "\n\n", 1),
    "spark-x2.5-1.7b":   ("Spark-X2.5-1.7B", 1, "<think>", None, "</think>", "\n\n", 1),
    "spark-x2.5-4b":     ("Spark-X2.5-4B", 1, "<think>", None, "</think>", "\n\n", 1),
    "nemotron-3.5-bolt-e4b": ("NVIDIA-Nemotron-3.5-Bolt-E4B-BF16", 0, "<|channel>", "thought\n", "<channel|>", "", 1),
    # K2: the marker is the effort's (k2_markers); medium is think_fast
    "k2-horizon-0.9b":   ("K2-Horizon-0.9B", 1, "<ifm|think_fast>", None, "</ifm|think_fast>", "\n\n", 0),
    "k2-horizon-3.7b":   ("K2-Horizon-3.7B", 1, "<ifm|think_fast>", None, "</ifm|think_fast>", "\n\n", 0),
}

END_TOKENS = ["<|im_end|>", "<turn|>", "<|ifm|im_end|>", "<\uff5cend\u2581of\u2581sentence\uff5c>",
              "<|endoftext|>", "<|end_of_text|>", "</s>", "<eos>"]


def params(name, think):
    """The file's sampling values for a thinking (or plain) request, the way
    pn_gen_default resolves them, with the engine's own fallbacks."""
    p = INFO[name]["params"]
    def g(k, d):
        if think and "gen.think." + k in p:
            return p["gen.think." + k]
        return p.get("gen." + k, d)
    return {"temperature": g("temperature", 0.7), "top_p": g("top_p", 0.95),
            "top_k": int(g("top_k", 0)), "min_p": g("min_p", 0.0),
            "presence": g("presence", 0.0), "repeat": g("repeat", 1.0)}


def prompt(name, user, think, effort="medium"):
    if think and effort == "low" and name.startswith("k2-"):
        return INFO[name]["prompt_think_medium"].replace("<ifm|think_fast>", "<ifm|think_faster>").replace("QUESTION_HERE", user)
    key = "prompt_think_medium" if think and effort in ("medium", "low") else ("prompt_think" if think else "prompt_plain")
    return INFO[name][key].replace("QUESTION_HERE", user)


def load_set(set_name, n, seed=0):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", set_name + ".jsonl"))]
    random.Random(seed).shuffle(rows)
    return rows[:n]


BOX = "Please reason step by step, and put your final answer within \\boxed{}."


def user_text(set_name, r):
    if set_name == "arc":
        opts = "\n".join("%s. %s" % (l, t) for l, t in r["choices"])
        return ("%s\n\n%s\n\nAnswer with the letter of the correct option, and put the letter "
                "within \\boxed{}." % (r["q"], opts))
    return "%s\n\n%s" % (r["q"], BOX)


def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        i = s.rfind("\\fbox")
        if i < 0:
            return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
    return None


NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _num(s):
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace("\\!", "").strip()
    m = NUM.findall(s)
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def grade(set_name, r, answer):
    """1 if the answer text gets the item right."""
    if answer is None:
        return 0
    b = last_boxed(answer)
    if set_name == "gsm8k":
        v = _num(b) if b is not None else _num(answer[-300:])
        try:
            return int(v is not None and abs(v - float(r["gold"])) < 1e-6)
        except ValueError:
            return 0
    if set_name == "arc":
        labels = [l for l, _ in r["choices"]]
        pick = None
        if b is not None:
            m = re.search(r"\b([A-E1-5])\b", b.replace("\\text{", " ").replace("}", " "))
            pick = m.group(1) if m else None
        if pick is None:
            m = re.findall(r"answer is[:\s]*\**\(?([A-E1-5])\b", answer)
            pick = m[-1] if m else None
        return int(pick is not None and pick in labels and pick == r["gold"])
    if set_name == "math500":
        from math_verify import parse, verify
        if b is None:
            # an unboxed answer: math_verify's own extraction over the last
            # lines, the same for every mode (plain answers rarely box)
            try:
                return int(bool(verify(parse("$" + r["gold"] + "$"), parse(answer[-400:]))))
            except Exception:
                return 0
        try:
            g = parse("$" + r["gold"] + "$")
            p = parse("\\boxed{" + b + "}")
            if verify(g, p):
                return 1
        except Exception:
            pass
        norm = lambda x: re.sub(r"\s|\\left|\\right|\\!|\\,|\\dfrac|\\tfrac", lambda m: "\\frac" if "frac" in m.group(0) else "", x)
        return int(norm(b) == norm(r["gold"]))
    raise ValueError(set_name)
