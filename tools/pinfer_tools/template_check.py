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
    """Assistant `content` split into (think, content) at `close`."""
    out = []
    for m in msgs:
        if m.get("role") != "assistant":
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

    def render(self, msgs, think, effort=None):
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
        if self.reads("enable_thinking"):
            kw["enable_thinking"] = bool(think)
        if effort is not None and self.reads("reasoning_effort"):
            kw["reasoning_effort"] = effort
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


def pinfer_render(pinfer, model, msgs, think, tmp, effort=None):
    """The engine's rendering: the C template through --dump-prompt."""
    path = os.path.join(tmp, "messages.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(msgs, f)
    cmd = [pinfer, model, "--dump-prompt", "--messages", path, "--no-warm"]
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


def run(model, hf_dir, pinfer="./pinfer", n_cases=0, think=False, effort=None):
    ref = Reference(hf_dir)
    todo = [(name, msgs, effort) for name, msgs in cases()]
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
            todo.append((name, msgs, effort))
    if effort is None and think and ref.reads("reasoning_effort"):
        for name, msgs in cases()[:3]:
            todo.append((name + " + effort low", msgs, "low"))
    print("model      : %s" % model)
    print("reference  : %s" % hf_dir)
    print("thinking   : %s" % ("on" if think else "off"))
    if effort is not None:
        print("effort     : %s" % effort)
    bad = 0
    with tempfile.TemporaryDirectory(prefix="pinfer-tmpl-") as tmp:
        for name, msgs, eff in todo:
            hf_text = ref.render(msgs, think, eff)
            pn_text = pinfer_render(pinfer, model, msgs, think, tmp, eff)
            hf_ids = ref.encode(hf_text)
            pn_ids = pinfer_ids(pinfer, model, pn_text, tmp)
            bad += report(name, ref, hf_text, pn_text, hf_ids, pn_ids)
    print("  %d case(s), %d mismatch(es)" % (len(todo), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1], sys.argv[2]))
