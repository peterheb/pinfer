"""gendefaults: the sampling settings each family's model card asks for.

The engine has one set of built-in defaults for every model and they are wrong
for most of them — Qwen3.5 wants a presence penalty of 2, LFM2.5 wants a
temperature of 0.1 — so a reader who does not know that gets a model that looks
worse than it is. The converter writes the numbers into the file as `gen.*`
params and the engine prefers them to its own.

Three sources, in order:

  1. the table below, of what the family's card asks for, keyed the way
     convert.py already tells families apart: the arch, the chat template id,
     and — for the one arch that ships two cards behind one template — the
     model's name, which is how `chat_id_for` breaks its own ties;
  2. the checkpoint's `generation_config.json`, for the keys the table does not
     name. A GGUF carries none, so there the table is all there is;
  3. nothing, and the engine keeps its own default.

The third case is why an absent key is not a zero. `gen.min_p` of 0 is a card
saying "no min-p" — MiniCPM5's says it in as many words, because llama.cpp's
default of 0.05 makes that model repeat itself — and a file with no `gen.min_p`
at all is a card that did not say.

The two penalties are the exception: every file gets a `gen.repeat` and a
`gen.presence`, and a card that names neither gets 1.0 and 0, which is what
transformers and vLLM apply when nobody asks and so what every vendor measured
their model at. Omission used to hand these files the engine's 1.05 over the
last 256 tokens, and on a model that reasons at temperature 1.0 that is not a
nudge: MiniCPM5-2B with `--think` on "how do I make vanilla ice cream?" (seed
1) never closed its think block in 2500 tokens at 1.05 and drifted into word
salad after ~800, while 1.0 closed it at 961 and stopped at 1870 with a good
recipe (README, "Sampling defaults come from the file"). A penalty only
applies where a card asks for one.

`do_sample` and `max_new_tokens` are ignored where a json has them: the first
is a mode rather than a setting, and the second is the caller's to choose.
"""
from __future__ import annotations

import json
import os

from . import tokblob

# The keys, in the order they are written. top_k is an integer and 0 means off,
# which is what a card's `top_k=-1` means; every other value is a float.
KEYS = ("temperature", "top_p", "top_k", "min_p", "presence", "repeat")

# What generation_config.json calls them.
JSON_NAMES = {"temperature": "temperature", "top_p": "top_p", "top_k": "top_k",
              "min_p": "min_p", "presence": "presence_penalty",
              "repeat": "repetition_penalty"}


# What the cards ask for, read off each family's card on HuggingFace. A "think"
# set appears only where the vendor gives a *distinct* one; Granite 4.2 says in
# as many words that its numbers hold "across all tasks", so it has none, and a
# family whose card says nothing at all is simply absent from this table.
CARDS = {
    # Qwen3.5 "Best Practices". The cards give a row per task kind; these are
    # the text rows. The VL rows (non-thinking: temperature 0.7, top_p 0.8,
    # top_k 20, presence 1.5) are not carried, because a file holds one set
    # for every turn, an image's or not. These are the 0.8B and 2B cards'
    # numbers; the 4B and 9B have their own row below.
    "qwen3.5": {
        "base": {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0,
                 "presence": 2.0, "repeat": 1.0},
        "think": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                  "presence": 1.5, "repeat": 1.0},
    },
    # The 4B and 9B cards: the same thinking row, a cooler non-thinking one.
    # `family` tells the sizes apart by the text model's width.
    "qwen3.5-large": {
        "base": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                 "presence": 1.5, "repeat": 1.0},
        "think": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                  "presence": 1.5, "repeat": 1.0},
    },
    # MiMo-V2.6-Distill-Qwen-9B (Xiaomi's SFT of Qwen3.5-9B) has no row on
    # purpose: its card recommends nothing beyond its generation_config.json
    # (temperature 0.6, top_p 0.95, top_k 20), and Qwen's presence penalty
    # is Qwen's advice for Qwen's weights, not Xiaomi's for theirs. The json
    # is all there is, so `family` names it "mimo" and the json fills it.
    # Three OCR SFTs of Qwen3.5-0.8B carry Qwen's template and config shape
    # unchanged, so `family` tells them apart by name. Qwen's rows are for
    # chat, and a presence penalty of 2 fights a transcription, which repeats
    # whatever words the page repeats. LightOnOCR-3's card samples at
    # temperature 0.2, top_p 0.9 (its vLLM example; the transformers one says
    # temperature 0.2). Xiaomi-OCR-0's card decodes greedily (do_sample=False),
    # which is temperature 0 here. OvisOCR3 has no row, as MiMo has none: its
    # card's vLLM example and its generation_config.json both say temperature
    # 0.0, so the json fills it.
    "lightonocr": {
        "base": {"temperature": 0.2, "top_p": 0.9},
    },
    "xiaomi-ocr": {
        "base": {"temperature": 0.0},
    },
    # Spark-X2.5 evaluates in thinking mode only, so one set covers both.
    # Its generation_config says top_k -1, which is this file's 0.
    "spark": {
        "base": {"temperature": 1.0, "top_p": 0.95, "top_k": 0,
                 "presence": 0.0, "repeat": 1.0},
    },
    # Spark-X2.6's card samples the same way (temperature 1.0, top_p 0.95,
    # top_k -1 in its curl example and 0 in its transformers one, both off),
    # and its generation_config.json is X2.5's byte for byte. It has a row
    # of its own because its think budget is its own.
    "spark-x2.6": {
        "base": {"temperature": 1.0, "top_p": 0.95, "top_k": 0,
                 "presence": 0.0, "repeat": 1.0},
    },
    "granite4.2": {
        "base": {"temperature": 1.0, "top_p": 0.95},
    },
    "smollm3": {
        "base": {"temperature": 0.6, "top_p": 0.95},
    },
    # MiniCPM5's two sizes are two cards. The 1B asks for a warmer temperature
    # while it reasons; the 2B asks for one temperature and pins min_p to zero.
    "minicpm5-1b": {
        "base": {"temperature": 0.7, "top_p": 0.95},
        "think": {"temperature": 0.9, "top_p": 0.95},
    },
    # The 2B's card also says "if you encounter repetitive outputs, try
    # repetition_penalty=1.05": a remedy, not the recommendation, so the file
    # carries the recommendation and `--repeat 1.05` stays the user's to add.
    "minicpm5-2b": {
        "base": {"temperature": 1.0, "top_p": 0.95, "min_p": 0.0},
    },
    # LFM2.5 asks for a cold temperature and a top-k rather than a top-p, and
    # the 2.6B — the one that always reasons — for a heavier repetition
    # penalty. The 2025 LFM2 cards are a different recommendation again.
    "lfm2.5": {
        "base": {"temperature": 0.1, "top_k": 50, "repeat": 1.05},
    },
    "lfm2.5-think": {
        "base": {"temperature": 0.1, "top_k": 50, "repeat": 1.1},
    },
    "lfm2": {
        "base": {"temperature": 0.3, "min_p": 0.15, "repeat": 1.05},
    },
    # The two LFM2.5 mixtures of experts, which always reason, each with its
    # own card's "Generation parameters": LFM2.5-8B-A1B's are temperature
    # 0.2, top_k 80, repetition penalty 1.05, and LFM2.5-24B-A2B's are
    # temperature 0.1, top_k 50, repetition penalty 1.05 - the 2.6B's row
    # but for the penalty, which is 1.1 there. Each generation_config.json
    # says the same as its card. The 24B's Jinja is the 2.6B's (lfm2+think),
    # the 8B's its own (lfm2+reason), so the template id tells them apart.
    "lfm2.5-8b-a1b": {
        "base": {"temperature": 0.2, "top_k": 80, "repeat": 1.05},
    },
    "lfm2.5-24b-a2b": {
        "base": {"temperature": 0.1, "top_k": 50, "repeat": 1.05},
    },
    # LFM3's card, "Sampling parameters", gives a row per kind of task:
    # General (chat, tool use, agents, coding) is temperature 0.1, top_k 50,
    # repetition penalty 1.1, which its generation_config.json says too, and
    # Math & STEM is temperature 1.0, top_p 0.95, top_k 20, naming no
    # penalty. The file carries the general row; the task is the user's to
    # know, and --temp 1 --top-p 0.95 --top-k 20 --repeat 1 says it. The card's
    # thinking is on by default and it names no row for it, so one set
    # covers both modes. LFM3-VL-2B's card has one row, "Sampling
    # parameters": temperature 0.1, top_p 1.0, top_k 50, min_p 0.0,
    # repetition penalty 1.1, which is the general row with top_p and min_p
    # at the values that turn them off, and its generation_config.json says
    # the same, so its file takes this entry too.
    "lfm3": {
        "base": {"temperature": 0.1, "top_k": 50, "repeat": 1.1},
    },
    # The LFM2.5-VL cards are their own again: the 450M's and the 1.6B's
    # "Generation parameters" are temperature 0.1, min_p 0.15, repetition
    # penalty 1.05 (no top-k), the 3B's are temperature 0.2, top_k 50 and no
    # repetition penalty, which its generation_config.json says too.
    "lfm2.5-vl": {
        "base": {"temperature": 0.1, "min_p": 0.15, "repeat": 1.05},
    },
    "lfm2.5-vl-3b": {
        "base": {"temperature": 0.2, "top_k": 50, "repeat": 1.0},
    },
    # K2-Horizon's cards: "Recommended settings: reasoning_effort='high',
    # temperature=1.0, top_p=0.95, and at least 32,768 output tokens" on the
    # 3.7B, said again under its own "Sampling parameters" heading, and the
    # 7B's card says both word for word; the 0.9B's card says the same
    # sentence with temperature=0.6. Their
    # generation_config.json carries only the token ids, so the card is all
    # there is. The model always reasons, so there is one set and no "think".
    # The two sizes have two templates (the 0.9B's vocabulary has no bos), so
    # the template id tells them apart; the 0.9B GGUF's name does not say.
    "k2-horizon": {
        "base": {"temperature": 1.0, "top_p": 0.95},
    },
    "k2-horizon-0.9b": {
        "base": {"temperature": 0.6, "top_p": 0.95},
    },
    # Ling-3.0-tiny's card, "Quickstart": "The recommended sampling parameters
    # for Ling-3.0-tiny are temperature=1.0, top_p=0.95, and top_k=20", one set
    # for thinking and not, as its generation_config.json says too. It names
    # no penalty, so repeat is transformers' 1.0.
    "ling3": {
        "base": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "repeat": 1.0},
    },
    # Gemma 4's card, "Sampling Parameters": "Use the following standardized
    # sampling configuration across all use cases: temperature=1.0, top_p=0.95,
    # top_k=64", for thinking and not alike. Its generation_config.json says
    # the same. The card names no repetition penalty, so it is transformers'
    # 1.0 rather than the engine's 1.05.
    "gemma4": {
        "base": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "repeat": 1.0},
    },
    # Nemotron 3.5 Bolt's card, "Recommended Sampling": "Temperature 1.0,
    # top_p 0.95 in both thinking modes". It names no top_k; its
    # generation_config.json says 64, which is what vLLM, the card's own
    # server, applies when a request names none, so that key stays the json's.
    "nemotron-bolt": {
        "base": {"temperature": 1.0, "top_p": 0.95, "repeat": 1.0},
    },
    # North Micro Vision's card gives two sets that agree but for one key.
    # Its transformers example uses "the recommended Transformers sampling
    # settings", temperature 0.7, top_p 0.8, top_k 20, which is its
    # generation_config.json too; its vLLM section adds presence_penalty 1.5
    # (with min_p 0.0 and repetition_penalty 1.0), a penalty transformers'
    # generate has no argument for. The fuller set is the card's
    # recommendation, as Qwen3.5's vLLM rows are above. It is not a reasoning
    # model, so there is no "think" set and no budget.
    "north": {
        "base": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                 "presence": 1.5, "repeat": 1.0},
    },
    # Aion-1.0-Instruct's card names no sampling, and its generation_config.json
    # carries only token ids (transformers would decode greedily). The card's
    # "Related GitHub repository", microsoft/Aion-Instruct-Preview-Sample,
    # is where Microsoft runs it: AionInstructClient.cs and that README pass
    # LanguageModelOptions { Temperature = 0.5, TopP = 0.9, TopK = 40 } (the
    # Windows preview API rejects null options, so the sample has to name a
    # set). That is the vendor's own published set, so the file carries it.
    # No penalty is named, so none applies.
    "aion": {
        "base": {"temperature": 0.5, "top_p": 0.9, "top_k": 40, "repeat": 1.0},
    },
}


# The medium reasoning budget, `gen.think.budget`: how many reasoning tokens a
# request with reasoning_effort "medium" gets before the engine closes the
# block itself (low halves it, high doubles it; core/serve.c). No card names
# one, so these are measured, and the measurement treats the budget as what
# it is: a cut. The model is never told the number and cannot aim at it, so a
# budget of B is the model's own unbounded trace truncated at B, the forced
# close, and the answer that follows. Each row is the smallest B on the grid
# 256 ... 6144 whose accuracy is within one point of the trace left to run
# (to 8192) and not distinguishable from it (paired over questions, |t| < 2),
# pooled over GSM8K, MATH-500 and ARC-Challenge slices at the file's own
# sampling. The numbers behind every row are README, "How long the medium
# budget is"; the scripts and raw runs are under the measurement's own
# directory named there. Keyed like CARDS; a family measured at more than one
# size is keyed again by the text model's hidden width, which the file's own
# param table carries, and not by its name, which is usually a directory's.
#
# Three rows are the nearest the grid comes rather than a clean pass, the top
# of it: Qwen3.5-2B is 1.3 points short at 6144 (t -1.4), Spark-X2.5-4B 3.3
# (t -1.8, 90 questions on the CPU) and LFM2.5-2.6B 1.0 (t -2.7), all still
# gaining past it. LFM2.5-2.6B's row is from 2026-10-28, with the repetition
# penalty counted once per distinct id of the whole context; counted once per
# occurrence over the last 256 generated tokens, as on 2026-10-20, it held
# every answer down and the grid read 2048.
# K2-Horizon's row is its medium marker's (<ifm|think_fast>); its low and
# high markers are measured too, and reach their own plateau by 6144 and 3072,
# so half and twice this row cover them. Qwen3.5 is where the old 384 hurt
# most: a cut under about 2048 tokens there answers worse than no reasoning.
BUDGETS = {
    "qwen3.5":       {1024: 4096, 2048: 6144},      # 0.8B, 2B
    "qwen3.5-large": {2560: 6144, 4096: 6144},      # 4B, 9B
    "mimo":          4096,
    "gemma4":        3072,
    "granite4.2":    6144,
    "smollm3":       4096,
    "lfm2.5-think":  6144,
    "minicpm5-1b":   6144,
    "minicpm5-2b":   6144,
    "spark":         {2048: 4096, 2560: 6144},      # X2.5-1.7B, X2.5-4B
    # Not measured on the grid: X2.5-4B's config, whose own run took the top
    # of the grid (6144, still gaining), and 6144 is the fallback anyway. A
    # sanity run instead (README, Spark-X2.6-4B): 29 of 30 GSM8K traces
    # close inside 6144, the thirtieth is right when cut there.
    "spark-x2.6":    6144,
    "k2-horizon":    6144,
    "k2-horizon-0.9b": 4096,
    # Nemotron 3.5 Bolt E4B on the grid (README, "How long the medium budget
    # is"): 2048 is -0.8 against the trace run to 8192 (t -1.8). 3072 and
    # 4096 graze the line (t -2.3, -2.0) and 6144 is -0.1; the rule takes the
    # smallest that passes.
    "nemotron-bolt": 2048,
}


QWEN35_NAMES = ("qwen3.5", "lightonocr", "xiaomi-ocr", "ovisocr")


def _width(shape, arch):
    """The text model's hidden width from a file's param table, which every
    .pnf carries and a conversion has written before it asks for sampling."""
    if not shape or "hidden" not in shape:
        raise SystemExit("gendefaults: a %s file's card row depends on its width; "
                         "pass its param table" % arch)
    return int(shape["hidden"])


def family(arch, chat, name="", shape=None):
    """Which card applies, or "" for a family whose card asks for nothing.

    The discriminators are the ones convert.py already uses to choose a chat
    template, because it is the same question asked twice: the arch, then the
    template id, then the geometry in `shape` (the file's param table as a
    dict), and the name only where nothing in the checkpoint separates two
    cards. The name is usually the checkpoint directory's, so a size read off
    it is a size read off a path: a Qwen3.5-4B converted from a directory
    called `ck` once got the 0.8B's row (presence 2, top_p 1). Where the name
    is all there is and it says nothing, this refuses rather than defaults.
    """
    hint = (name or "").lower()
    if arch == "qwen35":
        if chat == tokblob.CHAT_MIMO:
            return "mimo"
        # Three OCR SFTs carry Qwen3.5-0.8B's config byte for byte, so the
        # name is the only thing that tells them from Qwen's own file.
        for ocr in ("lightonocr", "xiaomi-ocr", "ovisocr"):
            if ocr in hint:
                return ocr
        if "qwen3.5" not in hint:
            raise SystemExit(
                "%r has Qwen3.5's shape, and nothing in its config tells Qwen's own "
                "file from an SFT whose card samples differently (%s); name it with "
                "--name" % (name, ", ".join(QWEN35_NAMES[1:])))
        # The 4B and 9B cards have their own row; their widths are 2560 and
        # 4096, the 0.8B's and 2B's 1024 and 2048.
        return "qwen3.5-large" if _width(shape, arch) >= 2560 else "qwen3.5"
    if arch == "ling3":
        return "ling3"
    if arch == "spark":
        return "spark-x2.6" if chat == tokblob.CHAT_SPARK26 else "spark"
    if arch == "cohere":
        return "north"
    if arch == "lfm2":
        if chat == tokblob.CHAT_LFM3:
            return "lfm3"
        if shape is None:
            raise SystemExit("gendefaults: an lfm2 file's card row depends on its tower "
                             "and depth; pass its param table")
        if "v.hidden" in shape:
            # LFM2.5-VL-3B is LFM2.5-2.6B's 30 layers; the 450M and 1.6B have 16
            return "lfm2.5-vl-3b" if int(shape["n_layers"]) >= 30 else "lfm2.5-vl"
        if "n_experts" in shape:
            if chat == tokblob.CHAT_LFM2_REASON:
                return "lfm2.5-8b-a1b"
            if chat == tokblob.CHAT_LFM2_THINK:
                return "lfm2.5-24b-a2b"
            raise SystemExit("%r is an LFM2 mixture of experts with neither LFM2.5-8B-A1B's "
                             "template nor LFM2.5-24B-A2B's; its card row is not known" % name)
        if chat == tokblob.CHAT_LFM2_THINK:
            return "lfm2.5-think"
        # LFM2 and LFM2.5 share a template and a config shape; only the name
        # says which generation of the family a file came from, and a name
        # that says neither is refused rather than given LFM2.5's row.
        if "lfm2" not in hint:
            raise SystemExit("%r has LFM2's shape, and nothing in its config tells "
                             "LFM2 from LFM2.5; name it with --name" % name)
        if "lfm2.5" not in hint:
            return "lfm2"
        return "lfm2.5"
    return {tokblob.CHAT_K2: "k2-horizon",
            tokblob.CHAT_K2_NOBOS: "k2-horizon-0.9b",
            tokblob.CHAT_GRANITE42: "granite4.2",
            tokblob.CHAT_SMOLLM3: "smollm3",
            tokblob.CHAT_GEMMA4: "gemma4",
            tokblob.CHAT_GEMMA4_BOLT: "nemotron-bolt",
            tokblob.CHAT_AION: "aion",
            tokblob.CHAT_CHATML_THINK: "minicpm5-1b",
            tokblob.CHAT_CHATML_THINK_ALL: "minicpm5-2b"}.get(chat, "")


def from_generation_config(path):
    """`generation_config.json` reduced to the keys above. No directory, no
    file, or a file with none of them, is an empty dict."""
    if not path:
        return {}
    fn = os.path.join(path, "generation_config.json")
    if not os.path.exists(fn):
        return {}
    gc = json.load(open(fn, encoding="utf-8"))
    out = {}
    for k in KEYS:
        v = gc.get(JSON_NAMES[k])
        if v is None:
            continue
        out[k] = max(int(v), 0) if k == "top_k" else float(v)
    return out


def resolve(arch, chat, name="", src_dir=None, base=None, shape=None):
    """The gen.* block for one model: [(param key, value)] in write order.

    `src_dir` is the checkpoint directory whose generation_config.json is read,
    and None for a GGUF. The table wins over the json key by key, because the
    json is what a vendor's training harness happened to leave behind and the
    card is what they went on to write down once they had measured it.
    `base`, when given, stands in for the json: retag passes a file's own
    values when it has no checkpoint to read. `shape` is the file's param
    table as a dict, for the families whose sizes have different cards.
    """
    card = CARDS.get(family(arch, chat, name, shape), {})
    base = from_generation_config(src_dir) if base is None else dict(base)
    base.update(card.get("base", {}))
    # a card that names no penalty asked for none (see the module docstring)
    base.setdefault("repeat", 1.0)
    base.setdefault("presence", 0.0)
    out = [("gen." + k, base[k]) for k in KEYS if k in base]
    think = card.get("think", {})
    out += [("gen.think." + k, think[k]) for k in KEYS if k in think]
    b = think_budget(arch, chat, name, shape)
    if b:
        out.append(("gen.think.budget", b))
    return out


def think_budget(arch, chat, name="", shape=None):
    """The medium reasoning budget measured for this model, or None for a
    file that reasons and has no row (the engine's PN_THINK_BUDGET then) or
    one that does not reason at all. A family measured at several sizes is
    looked up by width, and a width it was not measured at has no row."""
    row = BUDGETS.get(family(arch, chat, name, shape))
    if isinstance(row, dict):
        return row.get(_width(shape, arch))
    return row


# What a family's card says about its prompt and its output, as metadata keys
# the engine reads: image.prompt is the question a picture sent with no text
# is asked, out.tables "otsl" says the answer's tables come as OTSL, which the
# engine writes as HTML unless --tables otsl, and ocr.tasks is the card's
# prompt for each job (core/ocr.h), which --task and the web page's OCR
# layout offer by name. Xiaomi-OCR-0's image.prompt is its card's Document
# prompt, the one its olmOCR-bench score in the README was measured with.
XIAOMI_DOC = ("Extract all information from the main body of the document image and "
              "represent it in markdown format, ignoring headers and footers. Tables "
              "should be expressed in OTSL format, formulas in the document should be "
              "represented using LATEX format, and the parsing should be organized "
              "according to the reading order.")

# Xiaomi-OCR-0's tasks. The first four are its card's "Task prompts" table
# (xiaomi-research/Xiaomi-OCR-0 at bbd8cf8). Key information is the card's
# KIE example, the schema in place of {fields}, which is how the repository's
# skills/xiaomi-ocr/mcp_ocr_server.py (_schema_prompt) writes it, and its
# prompt for no fields is that function's own. Ask is demo/server.py's VQA
# prompt (build_task_prompt): the question, then the request for a short
# answer. The demo splits a list of fields at commas, fullwidth commas and
# line ends and strips each name; core/ocr.c does the same at newlines and
# with ASCII white space.
XIAOMI_TASKS = [
    {"id": "document", "label": "Document", "input": "page", "out": "markdown",
     "prompt": XIAOMI_DOC},
    {"id": "text", "label": "Text", "input": "region", "out": "text",
     "prompt": "Extract the text in the image."},
    {"id": "table", "label": "Table", "input": "region", "out": "table",
     "prompt": "Parse the table in the image into OTSL."},
    {"id": "formula", "label": "Formula", "input": "region", "out": "latex",
     "prompt": "Identify the formula in the image and represent it using LATEX format."},
    {"id": "kie", "label": "Key information", "input": "page", "out": "json",
     "slot": "fields",
     "prompt": "Extract key information in the image\n\nPlease output the key information "
               "in JSON format according to the following schema:\n{fields}",
     "bare": "Extract the key information from the document image as a JSON object. Use "
             "concise field names. Return JSON only; use an empty string for missing values."},
    {"id": "ask", "label": "Ask", "input": "page", "out": "text", "slot": "question",
     "prompt": "{question}\nAnswer the question using a single word or phrase."},
]

# LightOnOCR-3-0.8B's two prompt modes, its card's "Prompt Modes"
# (lightonai/LightOnOCR-3-0.8B at 36d8636): "called with an empty prompt
# (`""`; the image only), they output all textual elements of the page as
# markdown", and called with `grounding` each block comes after a placeholder
# giving its label and its box (core/ocr.h, blocks). The card's examples send
# the empty prompt as no text part at all (`if prompt: content.append(...)`),
# so the Document task sends the picture alone, and the file carries no
# image.prompt: a page sent with no text is already the card's transcription
# request, and the engine refuses a file with both (core/model.c). The empty
# prompt is the one its olmOCR-bench score in the README was measured with.
# "Other instructions are out of distribution", so these two are all its tasks.
LIGHTON_TASKS = [
    {"id": "document", "label": "Document", "input": "page", "out": "markdown",
     "prompt": ""},
    {"id": "layout", "label": "Layout", "input": "page", "out": "blocks",
     "prompt": "grounding"},
]

# OvisOCR3's three document parsing modes, its card's "Document Parsing" table
# (ATH-MaaS/OvisOCR3 at 4833d5d): Markdown, Structured and Layout only, each
# prompt its prompts/*.txt byte for byte. Those files end with no newline, and
# the card sends these three as its load_prompt reads them (general_ocr_prompt
# strips the general OCR prompts; these it does not). Structured and Layout
# only answer a JSON array of boxes (core/ocr.h, layout). The file's
# image.prompt is document_markdown, the one its olmOCR-bench score in the
# README was measured with. The card's 15 other prompts (region OCR,
# reference grounding, key information and the rest) are not carried: each
# would ship on a measurement of its own.
OVIS_MARKDOWN = (
    'Extract all readable content from the image in natural human reading order and '
    'output the result as a single Markdown document. For charts or images, represent '
    'them using an HTML image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, '
    'where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). '
    'Format formulas as LaTeX. Format tables as HTML: <table>...</table>. Transcribe all '
    'other text as standard Markdown. Preserve the original text without translation or '
    'paraphrasing.'
)
OVIS_STRUCTURED = (
    'Analyze the document structure and extract text content. Return a single JSON array '
    'in natural reading order.\n'
    '\n'
    'Each element follows this schema:\n'
    '`{"bbox": [x_min, y_min, x_max, y_max], "category": "string", "content": "string"}`\n'
    '\n'
    'Rules:\n'
    '1. The bbox coordinates are integers scaled to [0, 1000).\n'
    '2. The category is exactly one of:\n'
    '["abstract", "algorithm", "aside_text", "chart", "content", "display_formula", '
    '"doc_title", "figure_title", "footer", "footer_image", "footnote", '
    '"formula_number", "header", "header_image", "image", "inline_formula", "number", '
    '"paragraph_title", "reference_content", "seal", "table", "text", "vertical_text", '
    '"vision_footnote"].\n'
    '3. The content formatting depends on category:\n'
    '- For "footer_image", "header_image", "image", or "chart": write as an HTML image '
    'tag <img src="images/bbox_{x_min}_{y_min}_{x_max}_{y_max}.jpg" />.\n'
    '- For "display_formula" or "inline_formula": write in LaTeX.\n'
    '- For "table": write as a standard HTML `<table>...</table>`.\n'
    '- Otherwise: write in Markdown.\n'
    '4. Output must be strictly valid JSON. Properly escape quotes and special '
    'characters inside content.'
)
OVIS_LAYOUT = (
    'Analyze the document structure and return a single JSON array in natural reading '
    'order.\n'
    '\n'
    'Each element follows this schema:\n'
    '`{"bbox": [x_min, y_min, x_max, y_max], "category": "string"}`\n'
    '\n'
    'Rules:\n'
    '1. The bbox coordinates are integers scaled to [0, 1000).\n'
    '2. The category is exactly one of:\n'
    '["abstract", "algorithm", "aside_text", "chart", "content", "display_formula", '
    '"doc_title", "figure_title", "footer", "footer_image", "footnote", '
    '"formula_number", "header", "header_image", "image", "inline_formula", "number", '
    '"paragraph_title", "reference_content", "seal", "table", "text", "vertical_text", '
    '"vision_footnote"].'
)
OVIS_TASKS = [
    {"id": "document", "label": "Document", "input": "page", "out": "markdown",
     "prompt": OVIS_MARKDOWN},
    {"id": "layout", "label": "Layout", "input": "page", "out": "layout",
     "prompt": OVIS_STRUCTURED},
    {"id": "boxes", "label": "Boxes only", "input": "page", "out": "layout",
     "prompt": OVIS_LAYOUT},
]

META_KEYS = ("image.prompt", "out.tables", "ocr.tasks")
META = {
    "xiaomi-ocr": {
        "image.prompt": XIAOMI_DOC,
        "out.tables": "otsl",
        "ocr.tasks": json.dumps(XIAOMI_TASKS, ensure_ascii=False, separators=(",", ":")),
    },
    "lightonocr": {
        "ocr.tasks": json.dumps(LIGHTON_TASKS, ensure_ascii=False, separators=(",", ":")),
    },
    "ovisocr": {
        "image.prompt": OVIS_MARKDOWN,
        "ocr.tasks": json.dumps(OVIS_TASKS, ensure_ascii=False, separators=(",", ":")),
    },
}


def family_meta(arch, chat, name="", shape=None):
    """The META keys this family's file carries: {} for most."""
    return dict(META.get(family(arch, chat, name, shape), {}))


def describe(gen):
    """One line for the conversion log."""
    return ", ".join("%s %g" % (k[4:], v) for k, v in gen)
