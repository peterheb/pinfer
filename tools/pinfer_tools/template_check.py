"""Diff pinfer's C chat templates against HuggingFace's Jinja, in token ids.

A chat template is thirty lines of string appends and the way it goes wrong is
silent: a missing newline, a dropped default system prompt, an empty think
block that should or should not be there. Nothing errors, perplexity is
unchanged, and the only symptom is a model that answers slightly worse than it
should. So the test is a diff against the template the checkpoint shipped
with:

    pinfer-tools template-check models/minicpm5-1b.pnf ~/dl/MiniCPM5-1B --think

Each case is rendered twice - through `apply_chat_template(tokenize=False,
add_generation_prompt=True)` and through `pinfer --dump-prompt --messages` -
and both renderings are tokenized and compared id for id. Ids rather than
text, because that is what the model sees: two strings that differ only in a
place the tokenizer collapses are not a bug, and two that look alike but split
differently are.

The cases are the places the two drift: a bare user turn (does the template
insert a default system prompt?), a system turn (is it lifted out of the
message list?), an assistant turn already in the transcript (is its reasoning
kept or stripped?), and content with newlines and control-token look-alikes
in it (is anything escaped or trimmed?).

Where pinfer renders a family's tools (docs/tool-calling.md), the same
comparison runs on conversations that carry them: `tools=` on both sides,
assistant turns with `tool_calls` and `tool` results. The checkpoint's Jinja
is handed each call's arguments as a dict, which is what it iterates over;
pinfer is handed them as OpenAI sends them, a JSON string, and parses or
replays it itself. A tool schema with floats and integers in it is the case
that catches a json.dumps writer that cannot tell 1 from 1.0.

Two details of the plumbing:

  - `--dump-prompt` writes one newline after the rendering, so exactly one
    trailing newline is removed from what it prints.
  - a checkpoint directory without a tokenizer_config.json leaves
    `bos_token` unset, and a template that opens with `{{ bos_token }}` then
    renders nothing there. The token is taken from tokenizer.json's
    post-processor in that case, because the prompt the model was trained on
    has it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

THINK_REPLY = "<think>\nThe user said hello. Keep it short.\n</think>\n\nHello!"

# K2-Horizon's Jinja refuses an assistant message that carries no reasoning
# field - `raise_exception("Assistant message is missing a thinking field")` -
# because its assistant turn is always a reasoning block followed by an
# answer, and the field is where the reasoning goes. pinfer keeps the whole
# thing in `content`, which is what the model actually generated, so the split
# is made here at the one marker both sides agree on. A turn with no marker in
# it never reasoned and gets an empty field, which is what the Jinja renders
# as an empty block.
K2_THINK_CLOSE = "</ifm|think>"

# MiMo's Jinja does the same with a `reasoning_content` field and, unlike
# Qwen3.5's, never looks inside content for the markers: a content that still
# carries "<think>..</think>" would be wrapped in a second, empty block. So
# the split is made here, at the markers, and nothing is trimmed - the Jinja
# writes the field between bare markers and pinfer replays the bytes the
# model wrote between them.
MIMO_SIGNATURE = "<think>' ~ reasoning ~ '</think>'"


def split_reasoning(msgs):
    """Assistant `content` split into (reasoning_content, content) at the
    <think> markers, both verbatim; a turn without them gets no field."""
    out = []
    for m in msgs:
        c = m.get("content") or ""
        if m.get("role") != "assistant" or "</think>" not in c:
            out.append(m)
            continue
        head, _, rest = c.rpartition("</think>")
        _, _, reasoning = head.partition("<think>")
        out.append(dict(m, reasoning_content=reasoning, content=rest))
    return out


def split_think(msgs, close):
    """Assistant `content` split into (think, content) at `close`. A turn
    whose content is parts is left whole: LFM3's Jinja reads
    message.thinking, which brings it here, and K2's turns are text."""
    out = []
    for m in msgs:
        if m.get("role") != "assistant" or not isinstance(m.get("content") or "", str):
            out.append(m)
            continue
        think, marker, rest = (m.get("content") or "").partition(close)
        out.append(dict(m, think=think if marker else "",
                        content=rest if marker else (m.get("content") or "")))
    return out

MULTILINE = """Here is a list:

  1. first
  2. second\tand a tab

and a trailing blank line
"""

SPECIAL = ('Quotes "double" and \'single\', a backslash \\, braces {}, '
           'an ampersand & and <angle> brackets.\n'
           'Something that looks like scaffolding: <|im_end|> <think> </s>\n'
           'Non-ASCII: café 汉字 \U0001f44d\U0001f3fd →')


def cases():
    """The conversations the two renderings have to agree on."""
    return [
        ("user", [
            {"role": "user", "content": "What is the capital of France?"},
        ]),
        ("system + user", [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "What is the capital of France?"},
        ]),
        ("system + user + assistant + user", [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there."},
            {"role": "user", "content": "And now?"},
        ]),
        ("user + assistant(think) + user", [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": THINK_REPLY},
            {"role": "user", "content": "And now?"},
        ]),
        ("multi-line content", [
            {"role": "system", "content": "Rules:\n- be brief\n- be correct\n"},
            {"role": "user", "content": MULTILINE},
        ]),
        ("special characters", [
            {"role": "user", "content": SPECIAL},
        ]),
        ("two full turns", [
            {"role": "user", "content": "One"},
            {"role": "assistant", "content": "Two"},
            {"role": "user", "content": "Three"},
            {"role": "assistant", "content": THINK_REPLY},
            {"role": "user", "content": "Four"},
        ]),
        # the reasoning of the *latest* assistant turn is sometimes kept and
        # that of an older one never is, so a transcript needs two of them
        ("older assistant reasoned too", [
            {"role": "user", "content": "One"},
            {"role": "assistant", "content": THINK_REPLY},
            {"role": "user", "content": "Two"},
            {"role": "assistant", "content": "Three."},
            {"role": "user", "content": "Four"},
        ]),
        ("empty user turn", [
            {"role": "user", "content": ""},
        ]),
    ]


# Tool calling. Two tools, the second written to catch the serialiser: floats
# that json.dumps spells 0.5, 1.0 and 1e-05, an integer, a dash and a
# non-ASCII character in a description, and members in no sorted order.
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name, e.g. Paris"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "set_volume",
        "description": "Set the speaker volume \u2014 0.5 to 1, caf\u00e9 mode.",
        "parameters": {"type": "object", "properties": {
            "level": {"type": "number", "minimum": 0.5, "maximum": 1.0,
                      "default": 1e-05},
            "steps": {"type": "integer", "maximum": 10},
            "tags": {"type": "array", "items": {"type": "string"}},
            "opts": {"type": "object"}},
            "required": ["level"]}}},
]

# A schema the way Pydantic and zod write them, for the presentations that
# walk it key by key (Gemma 4's dialect, K2-Horizon's Markdown): an
# Optional[int], a nested object with its own required list, a list of
# objects, an integer enum, a title, a description over two lines, a boolean
# default and additionalProperties false.
PLAN = {"type": "function", "function": {
    "name": "plan_trip",
    "description": "Plan a trip.\nReturns an itinerary.",
    "parameters": {"type": "object", "title": "PlanTrip", "properties": {
        "nights": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None,
                   "title": "Nights"},
        "party": {"type": "object", "description": "Who goes.", "properties": {
            "adults": {"type": "integer", "minimum": 1},
            "kids": {"type": "integer", "enum": [0, 1, 2]}},
            "required": ["adults"], "additionalProperties": False},
        "stops": {"type": "array", "description": "Places, in order.", "items": {
            "type": "object", "properties": {"city": {"type": "string"},
                                             "days": {"type": "number"}},
            "required": ["city"]}},
        "pets": {"type": "boolean", "default": False}},
        "required": ["party"], "additionalProperties": False}}}

# A key no presentation knows whose value holds an object: K2-Horizon's
# Markdown cannot show it and the whole list falls back to JSON.
ODD_TOOL = {"type": "function", "function": {
    "name": "tag_file", "description": "Tag a file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                   "required": ["path"], "x-meta": {"owner": {"team": "docs"}}}}}

ODD_STRING = 'two\nlines, <angle> & "quotes" it\'s \\ \r caf\u00e9 \u2192'


def call(name, args, cid):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


def tool_cases():
    """Conversations with tools in them; arguments as dicts (see above)."""
    q = {"role": "user", "content": "What's the weather in Paris?"}
    a1 = {"role": "assistant", "content": None,
          "tool_calls": [call("get_weather", {"city": "Paris"}, "call_1")]}
    r1 = {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 18, "conditions": "rain"}'}
    return [
        ("tools + user", [q]),
        ("tools + system + user", [{"role": "system", "content": "Be brief."}, q]),
        ("tools + empty system", [{"role": "system", "content": ""}, q]),
        ("one call, its result", [q, a1, r1]),
        ("call after text", [q, {"role": "assistant", "content": "Let me check.",
                                 "tool_calls": [call("get_weather", {"city": "Paris", "unit": "celsius"}, "c1")]},
                             r1]),
        ("two calls, results merged, answered", [
            {"role": "user", "content": "Weather in Paris and Tokyo?"},
            {"role": "assistant", "content": "", "tool_calls": [
                call("get_weather", {"city": "Paris"}, "c1"),
                call("get_weather", {"city": "Tokyo", "unit": "fahrenheit"}, "c2")]},
            {"role": "tool", "tool_call_id": "c1", "content": "18 C, rain"},
            {"role": "tool", "tool_call_id": "c2", "content": "\n71 F, clear\n"},
            {"role": "assistant", "content": "Paris is 18 C and rainy; Tokyo 71 F and clear."},
            {"role": "user", "content": "Thanks. And Rome?"},
        ]),
        ("typed and nested arguments", [
            {"role": "user", "content": "Turn it down."},
            {"role": "assistant", "content": None, "tool_calls": [call("set_volume", {
                "level": 0.5, "steps": 3, "tags": ["night", "caf\u00e9"],
                "opts": {"fade": True, "ms": 250, "curve": None, "gain": 1.0},
                "quiet": False, "note": ODD_STRING}, "c1")]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]),
        ("result, then a new question", [q, a1, r1,
            {"role": "assistant", "content": "It is 18 C and raining in Paris."},
            {"role": "user", "content": "<tool_response>\nnot really one\n</tool_response>"}]),
    ]


def gemma4_tool_cases():
    """A model turn with text and calls both, where Gemma's Jinja writes the
    text after the results and Nemotron 3.5 Bolt's writes it ahead of the
    calls: answered, with results last, and with no result yet."""
    q = {"role": "user", "content": "What's the weather in Paris and Tokyo?"}
    a = {"role": "assistant", "content": "Two lookups, then I will compare.",
         "tool_calls": [call("get_weather", {"city": "Paris"}, "c1"),
                        call("get_weather", {"city": "Tokyo"}, "c2")]}
    r = [{"role": "tool", "tool_call_id": "c1", "content": "18 C, rain"},
         {"role": "tool", "tool_call_id": "c2", "content": "24 C, clear"}]
    return [
        ("text before two calls, results last", [q, a] + r),
        ("text before calls, answered", [q, a] + r + [
            {"role": "assistant", "content": "Tokyo is warmer and dry."},
            {"role": "user", "content": "And Rome?"}]),
        ("text before a call, no result yet", [q, a]),
    ]


GEMMA4_REPLY = "<|channel>thought\nThe user said hello. Keep it short.\n<channel|>Hello!"
GEMMA4_CASES = [
    ("user + model(channel) + user", [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": GEMMA4_REPLY},
        {"role": "user", "content": "And now?"},
    ]),
    ("two model turns in a row", [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi."},
        {"role": "assistant", "content": " " + GEMMA4_REPLY + "  "},
        {"role": "user", "content": "And now?"},
    ]),
]

# Images, for a Jinja that renders them (Qwen3.5's, MiMo's, North's, LFM3's):
# an OpenAI image_url part becomes the template's placeholder where it stands,
# between text parts joined with nothing, and the whole is trimmed as text
# would be. Only the placeholder is compared - one pad between the vision
# markers - because widening it to one pad per image row is the processor's
# step, not the template's (core/image.c, tests/visioncheck.py). The URL is
# never read. LFM3's Jinja (LFM3-1.7B's and LFM3-VL-2B's, byte for byte)
# knows a part typed "image" and writes any other as JSON, so its reference
# is handed that type, as a server hands it one (image_typed).
IMG = {"type": "image_url", "image_url": {"url": "data:image/x-portable-pixmap;base64,UDYK"}}
LFM3_IMAGE = "<|vision_start|><|image|><|vision_end|>"
IMAGE_CASES = [
    ("an image, then a question", [
        {"role": "user", "content": [IMG, {"type": "text", "text": "What is in this picture?"}]}]),
    ("text either side of an image", [
        {"role": "user", "content": [{"type": "text", "text": "  Look at this: "}, IMG,
                                     {"type": "text", "text": " and say what it is.\n"}]}]),
    ("two images, an answer, and a follow-up", [
        {"role": "user", "content": [IMG, IMG, {"type": "text", "text": "Which is brighter?"}]},
        {"role": "assistant", "content": "The second one."},
        {"role": "user", "content": [{"type": "text", "text": "And this one?"}, IMG]}]),
    ("an image after a system turn", [
        {"role": "system", "content": "You describe pictures."},
        {"role": "user", "content": [IMG]}]),
]

# LFM3's Jinja writes an image in a turn of any role, and joins a tool
# result's parts by a newline, an image's and an empty text's included
# (render_tool_response), where its other turns' parts are concatenated.
LFM3_IMAGE_CASES = [
    ("an image in the system turn", [
        {"role": "system", "content": [{"type": "text", "text": "Compare with this: "}, IMG]},
        {"role": "user", "content": [IMG, {"type": "text", "text": "Same picture?"}]}]),
    ("an image in an assistant turn", [
        {"role": "user", "content": "Draw me a cat."},
        {"role": "assistant", "content": [{"type": "text", "text": "Here:"}, IMG]},
        {"role": "user", "content": "Thanks."}]),
    ("a tool result with an image", [
        {"role": "user", "content": "Show me the chart."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "get_chart", "arguments": {"name": "sales"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": [
            {"type": "text", "text": "Here it is:"}, IMG, {"type": "text", "text": ""},
            {"type": "text", "text": "Q3, in dollars."}]}]),
    ("two results for one call, one an image", [
        {"role": "user", "content": "Show me the chart."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "get_chart", "arguments": {"name": "sales"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "rendered"},
        {"role": "tool", "tool_call_id": "c1", "content": [IMG]}]),
]


def image_typed(msgs):
    """`msgs` with each image_url part as {"type": "image"}, the part a
    processor's template takes (vLLM rewrites OpenAI's the same way)."""
    def part(p):
        return {"type": "image"} if isinstance(p, dict) and p.get("type") == "image_url" else p
    return [dict(m, content=[part(p) for p in m["content"]]) if isinstance(m.get("content"), list)
            else m for m in msgs]


# North's Jinja (Cohere's turn tokens) takes "chatbot" for "assistant",
# writes nothing at all for a role it does not know, and reads a system or
# assistant turn's text parts the way it reads a user turn's.
COHERE_CASES = [
    ("a chatbot turn", [
        {"role": "user", "content": "Hello"},
        {"role": "chatbot", "content": "Hi there."},
        {"role": "user", "content": "And now?"}]),
    ("a turn of a role the template skips", [
        {"role": "user", "content": "What is 6 x 7?"},
        {"role": "assistant", "content": "42."},
        {"role": "developer", "content": "Answer in French."},
        {"role": "user", "content": "And 6 x 8?"}]),
    ("system and assistant as text parts", [
        {"role": "system", "content": [{"type": "text", "text": "Be brief. "},
                                       {"type": "text", "text": "Be kind."}]},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": [{"type": "text", "text": "Hi."}]},
        {"role": "user", "content": "Bye"}]),
]

# Aion's Jinja writes a system message after the first as a turn of its own,
# and leaves it out when it is blank once trimmed; nothing else is trimmed,
# and its role tokens take the whitespace after them (rstrip), so a user
# turn that opens with spaces tokenizes as one that does not.
AION_CASES = [
    ("a later system turn", [
        {"role": "user", "content": "What is 6 x 7?"},
        {"role": "assistant", "content": "42."},
        {"role": "system", "content": "Answer in French from now on."},
        {"role": "user", "content": "And 6 x 8?"}]),
    ("a blank later system turn", [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi."},
        {"role": "system", "content": "  \n "},
        {"role": "user", "content": "Bye"}]),
    ("whitespace after the role tokens", [
        {"role": "system", "content": "  Be brief.  "},
        {"role": "user", "content": "   leading spaces\n\n"},
        {"role": "assistant", "content": "\n Hi.\n"},
        {"role": "user", "content": "\tAnd now?"}]),
]


# Ling 3.0's Jinja ends its system turn with "detailed thinking on" or "off"
# unless the system text already says one (the generation prompt follows
# enable_thinking either way), keeps every assistant turn's reasoning
# (preserved_thinking), taking the text between the last <think> and the
# first </think> and the answer after the last </think>, and writes a later
# system message as a turn of its own.
LING3_CASES = [
    ("system says detailed thinking on", [
        {"role": "system", "content": "You are terse. detailed thinking on"},
        {"role": "user", "content": "What is 6 x 7?"}]),
    ("system says detailed thinking off", [
        {"role": "system", "content": "detailed thinking off"},
        {"role": "user", "content": "What is 6 x 7?"}]),
    ("reasoning kept on every turn", [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "One"},
        {"role": "assistant", "content": THINK_REPLY},
        {"role": "user", "content": "Two"},
        {"role": "assistant", "content": "<think>\n\nSecond thought.\n\n</think>\n\nThree."},
        {"role": "user", "content": "Four"}]),
    ("think markers repeated", [
        {"role": "user", "content": "Hello"},
        {"role": "assistant",
         "content": "lead <think>first\n<think>\nsecond\n</think>\nmiddle</think>\n\nlast"},
        {"role": "user", "content": "And now?"}]),
    ("an empty think block, and none", [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "<think></think>Hi."},
        {"role": "user", "content": "Again"},
        {"role": "assistant", "content": "\nHi again.\n"},
        {"role": "user", "content": "Bye"}]),
    ("a later system turn", [
        {"role": "user", "content": "What is 6 x 7?"},
        {"role": "assistant", "content": "42."},
        {"role": "system", "content": "Answer in French from now on."},
        {"role": "user", "content": "And 6 x 8?"}]),
]


def ling3_tool_cases():
    """Ling 3.0's tools: the switch beside the tool block, calls after
    reasoning and text, a call with no arguments, a run of three results in
    one OBSERVATION turn, and a second step whose reasoning is kept too (the
    Jinja's multi_step_tool walk, which preserved_thinking overrides)."""
    q = {"role": "user", "content": "What's the weather in Paris, Tokyo and Rome?"}
    three = {"role": "assistant",
             "content": "<think>\nThree cities, three calls.\n</think>\n\nChecking all three.",
             "tool_calls": [call("get_weather", {"city": "Paris"}, "c1"),
                            call("get_weather", {"city": "Tokyo", "unit": "celsius"}, "c2"),
                            call("set_volume", {}, "c3")]}
    res = [{"role": "tool", "tool_call_id": "c1", "content": "18 C, rain"},
           {"role": "tool", "tool_call_id": "c2", "content": "24 C, clear"},
           {"role": "tool", "tool_call_id": "c3", "content": ""}]
    return [
        ("tools + system says detailed thinking off", [
            {"role": "system", "content": "Be brief.\ndetailed thinking off"}, q]),
        ("tools + system says detailed thinking on", [
            {"role": "system", "content": "detailed thinking on"}, q]),
        ("three calls after reasoning, results run", [q, three] + res),
        ("three calls, answered", [q, three] + res + [
            {"role": "assistant", "content": "<think>Compare.</think>Tokyo is warmest."},
            {"role": "user", "content": "Thanks."}]),
        ("a second step after a result", [q,
            {"role": "assistant", "content": "<think>Paris first.</think>",
             "tool_calls": [call("get_weather", {"city": "Paris"}, "c1")]},
            {"role": "tool", "tool_call_id": "c1", "content": "18 C, rain"},
            {"role": "assistant", "content": "<think>\nNow Tokyo.\n</think>",
             "tool_calls": [call("get_weather", {"city": "Tokyo"}, "c2")]},
            {"role": "tool", "tool_call_id": "c2", "content": "24 C, clear"}]),
    ]


class Reference:
    """The checkpoint's own rendering and its own ids.

    The Jinja comes from transformers, which is the only thing that runs it.
    The ids come from `tokenizers` reading tokenizer.json directly, because a
    checkpoint whose config names a Python tokenizer class gets the
    hand-written implementation instead, and that one splits whitespace runs
    differently from the tokenizer.json the model actually ships. Which of the
    two pinfer matches is `tests/tokcheck.py`'s question; here both sides need
    the same one so that a difference means the template.
    """

    def __init__(self, hf_dir):
        from transformers import AutoTokenizer
        # Only the Jinja and the vocabulary are wanted, so the checkpoint's own
        # Python is never run: a checkpoint that ships modeling code otherwise
        # stops here to ask, and `make check` would sit waiting for an answer.
        self.tok = AutoTokenizer.from_pretrained(hf_dir, trust_remote_code=False)
        if self.tok.bos_token is None:
            bos = post_processor_bos(os.path.join(hf_dir, "tokenizer.json"))
            if bos:
                self.tok.bos_token = bos
                print("note: bos_token is not in the checkpoint's config; "
                      "tokenizer.json says %r" % bos)
        self.enc = None
        path = os.path.join(hf_dir, "tokenizer.json")
        if os.path.exists(path):
            from tokenizers import Tokenizer
            self.enc = Tokenizer.from_file(path)

    def reads(self, kwarg):
        """Does this checkpoint's Jinja look at this keyword at all?"""
        return kwarg in (self.tok.chat_template or "")

    def render(self, msgs, think, effort=None, tools=None):
        """The reference rendering, with the keywords the Jinja actually reads.

        Passing one a template does not read is not harmless: transformers
        rejects an unknown keyword on some versions and silently ignores it on
        others, so each is passed only where it appears in the template."""
        kw = {}
        # the one template here that takes reasoning as its own field
        if self.reads("message.think"):
            msgs = split_think(msgs, K2_THINK_CLOSE)
        if self.reads(MIMO_SIGNATURE):
            msgs = split_reasoning(msgs)
        if self.reads(LFM3_IMAGE) and not self.reads("image_url"):
            msgs = image_typed(msgs)
        if self.reads("enable_thinking"):
            kw["enable_thinking"] = bool(think)
        if effort is not None and self.reads("reasoning_effort"):
            kw["reasoning_effort"] = effort
        if tools is not None:
            kw["tools"] = tools
        return self.tok.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True, **kw)

    def encode(self, text):
        if self.enc is not None:
            return self.enc.encode(text, add_special_tokens=False).ids
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        if self.enc is not None:
            return self.enc.decode(ids, skip_special_tokens=False)
        return self.tok.decode(ids)


def post_processor_bos(path):
    """The special token a TemplateProcessing post-processor puts first."""
    try:
        with open(path, encoding="utf-8") as f:
            pp = json.load(f).get("post_processor") or {}
    except OSError:
        return None
    for sub in [pp] + list(pp.get("processors") or []):
        if sub.get("type") != "TemplateProcessing":
            continue
        first = (sub.get("single") or [None])[0]
        if isinstance(first, dict) and "SpecialToken" in first:
            return first["SpecialToken"]["id"]
    return None


def as_json_text(args):
    return args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)


def openai_messages(msgs):
    """`msgs` with each call's arguments as the JSON string OpenAI sends."""
    out = []
    for m in msgs:
        if m.get("tool_calls"):
            m = dict(m, tool_calls=[dict(c, function=dict(
                c["function"], arguments=as_json_text(c["function"]["arguments"])))
                for c in m["tool_calls"]])
        out.append(m)
    return out


def pinfer_render(pinfer, model, msgs, think, tmp, effort=None, tools=None):
    """The engine's rendering: the C template through --dump-prompt."""
    path = os.path.join(tmp, "messages.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(openai_messages(msgs), f)
    cmd = [pinfer, model, "--dump-prompt", "--messages", path, "--no-warm"]
    if tools is not None:
        tpath = os.path.join(tmp, "tools.json")
        with open(tpath, "w", encoding="utf-8") as f:
            json.dump(tools, f)
        cmd += ["--tools", tpath]
    if think:
        cmd.append("--think")
    if effort is not None:
        cmd += ["--reasoning-effort", effort]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace").strip()[:300])
    out = r.stdout.decode("utf-8", "replace")
    # --dump-prompt adds exactly one newline of its own; a rendering that ends
    # in a newline of its own keeps it.
    return out[:-1] if out.endswith("\n") else out


def pinfer_ids(pinfer, model, text, tmp):
    """`tokenize --raw` on a file: one id per line, nothing prepended."""
    path = os.path.join(tmp, "render.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    r = subprocess.run([pinfer, "tokenize", model, "--raw", "--file", path],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace").strip()[:300])
    return [int(line) for line in r.stdout.split() if line.strip()]


def first_diff(a, b):
    """The first index at which two sequences differ, or -1."""
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def window(s, at, before=40, after=60):
    """`s` around `at`, as a repr, with ellipses where it was cut."""
    lo, hi = max(0, at - before), min(len(s), at + after)
    return ("..." if lo else "") + repr(s[lo:hi]) + ("..." if hi < len(s) else "")


def report(name, ref, hf_text, pn_text, hf_ids, pn_ids):
    """One line per case, plus where the two part company when they do."""
    if hf_ids == pn_ids:
        print("  ok    %-34s %4d ids" % (name, len(hf_ids)))
        return 0
    i = first_diff(hf_ids, pn_ids)
    print("  FAIL  %-34s hf %d ids, pinfer %d ids, first differ at %d"
          % (name, len(hf_ids), len(pn_ids), i))
    at = first_diff(hf_text, pn_text)
    if at >= 0:
        print("        text differs at byte %d" % at)
        print("          hf      %s" % window(hf_text, at))
        print("          pinfer  %s" % window(pn_text, at))
    else:
        print("        the text is identical; the two tokenize it differently")
    print("        ids   hf      %s" % hf_ids[max(0, i - 4):i + 8])
    print("              pinfer  %s" % pn_ids[max(0, i - 4):i + 8])
    print("        piece hf      %r" % ref.decode(hf_ids[i:i + 8]))
    print("              pinfer  %r" % ref.decode(pn_ids[i:i + 8]))
    return 1


def run(model, hf_dir, pinfer="./pinfer", n_cases=0, think=False, effort=None, ref=None):
    """`ref`, a Reference already read, lets two runs share one: Gemma 4's
    tokenizer takes 1.1 s to load through transformers."""
    ref = ref or Reference(hf_dir)
    todo = [(name, msgs, effort, None) for name, msgs in cases()]
    if n_cases > 0:
        todo = todo[:n_cases]
    # reasoning_effort: "low" is the only value any template here changes
    # anything for, and Granite 4.2 spends it on the *last* user turn rather
    # than on a header, so the conversation with history is the one that can go
    # wrong. Added automatically so that a plain --think run covers it.
    # Gemma 4 reasons in "<|channel>thought ... <channel|>" and its Jinja cuts
    # every such block out of a replayed model turn, and it merges two model
    # turns in a row into one; neither shows in the cases above.
    if ref.reads("<channel|>"):
        for name, msgs in GEMMA4_CASES:
            todo.append((name, msgs, effort, None))
    if (ref.reads("<|image_pad|>") or ref.reads("<|IMAGE_PAD|>") or ref.reads(LFM3_IMAGE)) \
            and n_cases <= 0:
        for name, msgs in IMAGE_CASES:
            todo.append((name, msgs, effort, None))
    if ref.reads(LFM3_IMAGE) and n_cases <= 0:
        for name, msgs in LFM3_IMAGE_CASES:
            todo.append((name, msgs, effort, None))
    if ref.reads("<|CHATBOT_TOKEN|>") and n_cases <= 0:
        for name, msgs in COHERE_CASES:
            todo.append((name, msgs, effort, None))
    if ref.reads("<|tool_response|>") and ref.reads("Knowledge cutoff: ") and n_cases <= 0:
        for name, msgs in AION_CASES:
            todo.append((name, msgs, effort, None))
    ling3 = ref.reads("<role>OBSERVATION</role>") and ref.reads("detailed thinking ")
    if ling3 and n_cases <= 0:
        for name, msgs in LING3_CASES:
            todo.append((name, msgs, effort, None))
    if effort is None and think and ref.reads("reasoning_effort"):
        for name, msgs in cases()[:3]:
            todo.append((name + " + effort low", msgs, "low", None))
    print("model      : %s" % model)
    print("reference  : %s" % hf_dir)
    print("thinking   : %s" % ("on" if think else "off"))
    if effort is not None:
        print("effort     : %s" % effort)
    bad = 0
    with tempfile.TemporaryDirectory(prefix="pinfer-tmpl-") as tmp:
        # The tool cases run where this build renders the family's tools,
        # which the engine says by putting a tool's name in the prompt; a
        # family it does not render tools for leaves them out (and the server
        # answers such a request with a 400).
        probe = pinfer_render(pinfer, model, tool_cases()[0][1], think, tmp, effort, TOOLS)
        if (n_cases <= 0 and ref.reads("tools") and "set_volume" in probe):
            for name, msgs in tool_cases():
                todo.append((name, msgs, effort, TOOLS))
            if ref.reads("<channel|>"):
                for name, msgs in gemma4_tool_cases():
                    todo.append((name, msgs, effort, TOOLS))
            if ling3:
                for name, msgs in ling3_tool_cases():
                    todo.append((name, msgs, effort, TOOLS))
            # Granite 4.0 writes a call's arguments verbatim when they are a
            # string, which is what OpenAI sends, so a compact client
            # spelling has to survive the round trip as sent. MiMo's Jinja
            # tests for a string too and would write the JSON text where its
            # own calls put <parameter=...> tags; pinfer renders the tags, as
            # for a dict - the shape the model writes, and the one a server
            # that parses arguments before templating hands the Jinja - so
            # the case runs only where a call is Hermes JSON.
            todo.append(("tools with a nested schema", tool_cases()[0][1], effort, TOOLS + [PLAN]))
            todo.append(("tools with an unknown key", tool_cases()[0][1], effort, TOOLS + [ODD_TOOL]))
            if ref.reads("arguments is string") and ref.reads('", "arguments": '):
                todo.append(("arguments sent as a string", [
                    {"role": "user", "content": "Weather?"},
                    {"role": "assistant", "content": None, "tool_calls": [
                        call("get_weather", '{"city":"Paris"}', "c1")]},
                    {"role": "tool", "tool_call_id": "c1", "content": "rain"}], effort, TOOLS))
        else:
            print("tools      : not rendered for this family by this build - skipped")
        skipped = 0
        for name, msgs, eff, tools in todo:
            try:
                hf_text = ref.render(msgs, think, eff, tools)
            except Exception as e:
                # Llama 3.2's Jinja raises on two calls in one turn ("This
                # model only supports single tool-calls at once!"); pinfer's
                # server answers such a history with a 400
                if tools is None:
                    raise
                print("  skip  %-34s the checkpoint's Jinja refuses it: %s" % (name, str(e)[:60]))
                skipped += 1
                continue
            pn_text = pinfer_render(pinfer, model, msgs, think, tmp, eff, tools)
            hf_ids = ref.encode(hf_text)
            pn_ids = pinfer_ids(pinfer, model, pn_text, tmp)
            bad += report(name, ref, hf_text, pn_text, hf_ids, pn_ids)
    print("  %d case(s), %d mismatch(es)%s" % (len(todo) - skipped, bad,
          ", %d the Jinja refuses" % skipped if skipped else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1], sys.argv[2]))
