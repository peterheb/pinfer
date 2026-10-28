#!/usr/bin/env python3
"""The decision template checks: pinfer's prompts against the reference's own code.

Two modes.

  --golden  runs the checkpoint's own prompt.py on every request of a set and
            writes tests/decide/golden.jsonl: the request body, the prompt text
            of each question and, for text-only requests, the token ids the
            reference feeds the model. prompt.py is third-party code shipped
            with the checkpoint, so this mode is opt-in, loads it by path from
            the directory you name, and needs the `tokenizers` package. Run it
            from a venv, never from the tree's own environment. The set is
            tests/decideset.py's (118 requests: the text set and the cases
            only TypeSafe's form has, pictures as assets among them):

              python3 tests/decideset.py --template /tmp/requests.jsonl
              venv/bin/python -I tests/decideprompt.py --golden \\
                  --set /tmp/requests.jsonl --checkpoint DIR

  --check   (the default) needs only the standard library and a built pinfer:
            feeds every golden body to `pinfer decide MODEL --dump-prompt` and
            diffs the prompts and ids. tests/decidecheck.c checks the same
            prompts without a model, through core/decide.c alone.

              python3 tests/decideprompt.py --model d1-3B.pnf

  --recipe 2  the same for recipe 2, K2-Type-0.9B's: --golden runs its
            jev/encode.py and serve.py's to_record with the transformers
            tokenizer serve.py loads (its venv's requirements.txt), into
            tests/decide/golden-k2type.jsonl; the set is decideset.py
            --template2's 120 (no pictures; the cases only encode.py has).
            The text marks each marker token by its encode.py name, and
            the ids are the state's followed by each question's own.

              python3 tests/decideset.py --template2 /tmp/requests2.jsonl
              venv/bin/python -I tests/decideprompt.py --golden --recipe 2 \\
                  --set /tmp/requests2.jsonl --checkpoint DIR
              python3 tests/decideprompt.py --recipe 2 --model k2-type-0.9b.pnf

  --recipe 3  the same for recipe 3, d1-2B's: --golden runs its prompt.py and
            attention.py's pack_set (which imports torch) from the d1 venv,
            with its tokenizer as its runner holds it (AutoTokenizer, and the
            d1_* settings config.json records on it), into
            tests/decide/golden-d1-2b.jsonl. For a text-only request the
            line carries its sets instead of ids: each set's ids, state
            length, each token's question and each question's answer slots,
            and for a set with a read pointer.py's state_positions: each
            position's character range in the state, and the JSON strings'
            paths. The set is decideset.py --template3's 137, 13 of them
            reads.

              python3 tests/decideset.py --template3 /tmp/requests3.jsonl
              venv/bin/python -I tests/decideprompt.py --golden --recipe 3 \\
                  --set /tmp/requests3.jsonl --checkpoint DIR
              python3 tests/decideprompt.py --recipe 3 --model d1-2b.pnf

  --readouts  recipe 3's answers from given slot probabilities: each case
            below through d1-2B's own api.py answer() (box.py, grid.py,
            calibration.py under it; a read's start and end logits through
            pointer.py's spans and StatePositions.read first), into
            tests/decide/readouts-d1-2b.jsonl, which tests/decidecheck.c
            replays through core/decide_set.c and must match byte for byte,
            but for a read's found, within 1e-12 of torch's log_softmax
            (READ_TOL). The probabilities are written out, or as
            bumps both sides compute in the same order (slot_values), and the
            calibration is a made-up one that reaches every branch of
            through() and level(). From the d1 venv:

              venv/bin/python -I tests/decideprompt.py --readouts --checkpoint DIR

Liquid's renderer takes a state and a count of pictures; TypeSafe's body
carries pictures as assets the state refers to. The mapping is core/decide.c's:
every occurrence of a reference in a string of the state is a picture at the
head of the turn, the reference text stays where it is, and a state that is
only a reference becomes no state.
"""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys

BOS = "<|startoftext|>"


def count_refs(state, refs):
    """Pictures a state refers to, as core/decide.c's walk_refs counts them:
    a string that is a whole reference is one, otherwise each occurrence left
    to right, the longest reference first at each position. Keys are not
    searched."""
    longest = sorted(refs, key=len, reverse=True)
    if isinstance(state, str):
        if state in refs:
            return 1
        n, i = 0, 0
        while i < len(state):
            hit = next((r for r in longest if state.startswith(r, i)), None)
            if hit:
                n, i = n + 1, i + len(hit)
            else:
                i += 1
        return n
    if isinstance(state, dict):
        return sum(count_refs(v, refs) for v in state.values())
    if isinstance(state, list):
        return sum(count_refs(v, refs) for v in state)
    return 0


def load_prompt(checkpoint):
    path = os.path.join(checkpoint, "prompt.py")
    spec = importlib.util.spec_from_file_location("d1_prompt", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod   # dataclasses look their module up there
    spec.loader.exec_module(mod)
    return mod


class Tok:
    """The one method prompt.py calls, on the `tokenizers` package."""
    def __init__(self, path):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(path)

    def encode(self, text, add_special_tokens=False):
        return self.t.encode(text, add_special_tokens=add_special_tokens).ids


def golden(a):
    P = load_prompt(a.checkpoint)
    tok = Tok(os.path.join(a.checkpoint, "tokenizer.json"))
    n = 0
    with open(a.set, encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            body = {k: v for k, v in r.items() if k not in ("id", "answers", "images")}
            refs = list(body.get("assets") or {})
            st = body.get("state")
            pics = count_refs(st, refs) if refs else 0
            if refs and st in refs:
                st = None
            qs = [P.as_question(q) for q in body["questions"].values()]
            img = "<image>" * pics
            prefix = P.prefix_text(tok, st, BOS, "json_only", "none", img)
            suffixes = [P.suffix_text(tok, q, "", "desc") for q in qs]
            prompts = [prefix + s for s in suffixes]
            ids = None
            if not pics:
                if len(qs) == 1:
                    ids = [tok.encode(prompts[0])]
                else:
                    trunk = tok.encode(prefix)
                    ids = [trunk + tok.encode(s) for s in suffixes]
            out.write(json.dumps({"request": r.get("id", str(n)),
                                  "body": json.dumps(body, ensure_ascii=False),
                                  "prompts": prompts, "ids": ids}, ensure_ascii=False) + "\n")
            n += 1
    print("decideprompt: %d golden requests from %s" % (n, os.path.join(a.checkpoint, "prompt.py")))


MARK_NAMES = {"state": "<state>", "q": "<q>", "opt": "<opt>", "end_opt": "</opt>", "decide": "<decide>"}


def golden2(a):
    """Recipe 2: K2-Type's own encode.py and serve.py's to_record, with the
    transformers tokenizer serve.py loads. The ids are encode.py's packed
    sequence cut back into the state and each question after it; the text is
    the same with each mark written as core/decide.c's marked_prompt names
    it, and the options before their 128-token cut."""
    sys.path.insert(0, a.checkpoint)
    from jev import encode, serve   # the checkpoint's code, run from its venv
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.checkpoint, trust_remote_code=True)   # as serve.py loads it
    cfg = json.load(open(os.path.join(a.checkpoint, "decision_config.json")))
    enc = encode.Encoder(tok, cfg["max_len"], cfg["max_len"] - 1024)   # serve.py's build()
    bos = tok.convert_ids_to_tokens(tok.bos_token_id)
    n = 0
    with open(a.set, encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            body = {k: v for k, v in r.items() if k not in ("id", "answers", "images")}
            rec = serve.to_record(body)
            e = enc.encode(rec)
            S = e["seg"].index(1)
            trunk = e["ids"][:S]
            ids = [trunk + [t for t, s in zip(e["ids"], e["seg"]) if s == j + 1]
                   for j in range(len(rec["questions"]))]
            head = MARK_NAMES["state"] + encode.render(rec["state"])
            prompts = []
            for q in rec["questions"].values():
                opts, _ = encode.options_and_target(q)
                p = bos + head + MARK_NAMES["q"] + q["instructions"]
                p += "".join(MARK_NAMES["opt"] + o + MARK_NAMES["end_opt"] for o in opts)
                prompts.append(p + MARK_NAMES["decide"])
            out.write(json.dumps({"request": r.get("id", str(n)), "recipe": 2, "bos": bos,
                                  "body": json.dumps(body, ensure_ascii=False),
                                  "prompts": prompts, "ids": ids}, ensure_ascii=False) + "\n")
            n += 1
    print("decideprompt: %d golden requests from %s" % (n, os.path.join(a.checkpoint, "jev", "encode.py")))


LEAD3 = "<think></think>"   # lfm3.py LEADS: LFM3's template before an answer that does not think


def load_package(checkpoint):
    """d1-2B's modules, which import one another relatively, as one package
    named d1ref whose path is the checkpoint directory."""
    import types
    pkg = types.ModuleType("d1ref")
    pkg.__path__ = [os.path.abspath(checkpoint)]
    sys.modules["d1ref"] = pkg
    return lambda name: importlib.import_module("d1ref." + name)


def recipe3_tokenizer(checkpoint):
    """The tokenizer as SystemOne._serve leaves it: the d1_* record config.json
    holds, each at its default where it holds none. Its class is
    tokenizer_config.json's, so the config's remote code is not needed."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)
    cfg = json.load(open(os.path.join(checkpoint, "config.json"), encoding="utf-8"))
    tok.d1_codes = cfg.get("d1_codes", 1)
    tok.d1_numbers = bool(cfg.get("d1_numbers", False))
    tok.d1_box_edges = cfg.get("d1_box_edges") or "median"
    tok.d1_prompt = cfg.get("d1_prompt") or 1
    return tok, cfg.get("d1_set_size", 16)


def golden3(a):
    """Recipe 3: d1-2B's prompt.py for the text, and for a text-only request
    the sets attention.pack_set lays out, as runner._sequences calls it; a
    set with a read also its pointer.state_positions, the offsets up to the
    pointer mask's end and the JSON strings' paths."""
    mod = load_package(a.checkpoint)
    P, A, PT = mod("prompt"), mod("attention"), mod("pointer")
    tok, size = recipe3_tokenizer(a.checkpoint)
    bos = tok.bos_token
    n = 0
    with open(a.set, encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            body = {k: v for k, v in r.items() if k not in ("id", "answers", "images")}
            refs = list(body.get("assets") or {})
            st = body.get("state")
            pics = count_refs(st, refs) if refs else 0
            if refs and st in refs:
                st = None
            for q in body["questions"].values():
                P.check_question(q, tok)
            qs = [P.as_question(q) for q in body["questions"].values()]
            prefix = P.prefix_text(tok, st, bos, "json_only", "none", "<image>" * pics)
            layouts = [P.suffix_layout(tok, q, LEAD3, "desc") for q in qs]
            sets = None
            if not pics:
                sets, header = [], P.question_header(tok, st)
                for k in range(0, len(qs), size):
                    first = tok.encode(prefix + layouts[k][0], add_special_tokens=False)
                    ids, state, question, ends = A.pack_set(tok, prefix, [s for s, _ in layouts[k:k + size]], header,
                                                            [o for _, o in layouts[k:k + size]], first_ids=first)
                    one = {"ids": ids, "state": state, "question": question, "ends": ends}
                    if any(isinstance(q, P.Read) for q in qs[k:k + size]):
                        text = prefix + layouts[k][0]
                        sp = PT.state_positions(tok, st, prefix, text, "json_only", encoded=tok(
                            text, add_special_tokens=False, return_offsets_mapping=True))
                        keys = len(sp.pointer_mask)
                        one["pointer"] = {"offsets": [None if o is None else list(o) for o in sp.offsets[:keys]],
                                          "paths": [list(p) for p in sp.paths]}
                    sets.append(one)
            out.write(json.dumps({"request": r.get("id", str(n)), "recipe": 3, "bos": bos,
                                  "body": json.dumps(body, ensure_ascii=False),
                                  "prompts": [prefix + s for s, _ in layouts], "sets": sets},
                                 ensure_ascii=False) + "\n")
            n += 1
    print("decideprompt: %d golden requests from %s" % (n, os.path.join(a.checkpoint, "prompt.py")))


# --readouts: the made-up calibration, every table of calibration.json's nine
# with knots past both ends of [0, 1] and inside it, and the estimate's with a
# tie in its calibrated column (level() reads it backwards) and a last knot
# whose share stops short of 0.9, so p90 reads at level 1.0.
CAL3 = json.dumps({"default": 1.337398453966105, "temperatures": {}, "tables": {
    "found:text": [[0.0, 0.0], [1.0, 1.0]],
    "found:number": [[0.2, 0.1], [0.8, 0.9]],
    "found:date": [[0.5, 0.5]],
    "found:box": [[0.1, 0.0], [0.3, 0.2], [0.6, 0.55], [0.9, 0.97]],
    "box": [[0.0, 0.05], [0.25, 0.3], [0.5, 0.45], [0.75, 0.8], [1.0, 0.99]],
    "found:boxes": [[0.05, 0.01], [0.4, 0.35], [0.45, 0.52], [0.7, 0.75], [0.95, 0.99]],
    "boxes": [[0.0, 0.0], [0.33, 0.4], [0.66, 0.7], [1.0, 1.0]],
    "multiple": [[0.0, 0.0], [0.5, 0.42], [0.6, 0.5], [0.8, 0.88], [1.0, 1.0]],
    "estimate": [[0.0, 0.0], [0.2, 0.05], [0.5, 0.5], [0.6, 0.5], [1.0, 0.85]]}}, separators=(",", ":"))


def b(*bumps, tail=1e-06, n=1000):
    """A slot's probabilities as bumps over n values: slot_values."""
    return {"bumps": [list(x) for x in bumps], "tail": tail, "n": n}


def p(*v):
    return {"p": list(v)}


YES = lambda y: p(y, 1 - y)
FLAT = b(tail=1.0)                     # 1000 equal values: an edge no one reads
U = lambda n: b(tail=1.0, n=n)         # n equal values
PIC1 = {"pic-1": {"type": "image", "format": "png", "data_base64": "iVBORw0KGgo="}}


def box_slots(found, top, bottom, left, right):
    return [YES(found), top, bottom, left, right]


READOUT_CASES = [
    ("untyped", CAL3, {"state": "x", "questions": {
        "n": {"type": "noul", "instructions": "Yes?"},
        "c": {"type": "choice", "instructions": "Which?", "criteria": {"a": None, "b": None, "c": None}},
        "tie": {"type": "choice", "instructions": "Which?", "criteria": {"x": None, "y": None}},
        "s": {"type": "score", "instructions": "How much?", "criteria": ["0", "1", "2", "3"]},
        "half": {"type": "score", "instructions": "How much?", "criteria": ["0", "1", "2", "3"]},
        "zero": {"type": "score", "instructions": "How much?", "criteria": ["0", "1", "2"]},
        "wide": {"type": "choice", "instructions": "Which?", "criteria": {"o%d" % i: None for i in range(30)}}}},
     [[p(0.7, 0.30000000000000004)], [p(0.2, 0.5, 0.3)], [p(0.5, 0.5)], [p(0.1, 0.2, 0.2, 0.5)],
      [p(0.25, 0.25, 0.25, 0.25)], [p(0.0, 0.0, 0.0)], [b((17, 1.5, 1.0), (4, 3, 0.4), tail=0.001, n=30)]]),
    ("multiple", CAL3, {"state": "x", "questions": {
        "m": {"type": "choice", "multiple": True, "instructions": "Which?",
              "criteria": {"a": None, "b": "bee", "c": None, "d": None, "e": None, "f": None}},
        "one": {"type": "choice", "multiple": True, "instructions": "This?", "criteria": {"only": None}}}},
     [[YES(0.9), YES(0.2), YES(0.55), YES(0.5), YES(0.6), YES(1.0)], [YES(0.45)]]),
    ("multiple, no table", None, {"state": "x", "questions": {
        "m": {"type": "choice", "multiple": True, "instructions": "Which?",
              "criteria": {"a": None, "b": None, "c": None, "d": None}}}},
     [[YES(0.9), YES(0.2), YES(0.55), YES(0.5)]]),
    ("estimates", CAL3, {"state": "x", "questions": {
        "count": {"type": "number", "instructions": "How many?", "range": [0, 20], "step": 1},
        "share": {"type": "number", "instructions": "What share?", "range": [0, 1], "step": 0.1},
        "far": {"type": "number", "instructions": "How far?", "range": [0, 100], "unit": "m"},
        "temp": {"type": "number", "instructions": "How warm?", "range": [-20, 40], "step": 5, "unit": "°C"},
        "fl": {"type": "number", "instructions": "How long?", "range": [0.0, 10.0], "step": 2.5},
        "even": {"type": "number", "instructions": "Which digit?", "range": [0, 9], "step": 1},
        "top": {"type": "number", "instructions": "How many?", "range": [0, 20], "step": 1}}},
     [[p(*([0.0] * 5 + [0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05] + [0.0] * 9))],
      [p(0.0, 0.0, 0.1, 0.2, 0.4, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0)],
      [b((40.5, 6, 1.0), (90, 2, 0.3), n=128)],
      [b((7, 1.2, 1.0), n=13)],
      [p(0.1, 0.2, 0.3, 0.2, 0.2)],
      [p(*([0.1] * 10))],
      [p(*([0.0] * 18 + [0.1, 0.2, 0.7]))]]),
    ("estimates, no table", None, {"state": "x", "questions": {
        "even": {"type": "number", "instructions": "Which digit?", "range": [0, 9], "step": 1},
        "far": {"type": "number", "instructions": "How far?", "range": [0, 100], "unit": "m"}}},
     [[p(*([0.1] * 10))], [b((40.5, 6, 1.0), (90, 2, 0.3), n=128)]]),
    ("box", CAL3, {"state": "pic-1", "assets": PIC1, "questions": {
        "found": {"type": "box", "instructions": "Where is it?"},
        "missing": {"type": "box", "instructions": "Where is the dog?"},
        "crossed": {"type": "box", "instructions": "Where is the cup?"},
        "sure": {"type": "box", "instructions": "Where is the door?"}}},
     [box_slots(0.8, b((250.5, 8, 1.0)), b((612, 15, 0.8), (640, 4, 0.3)), b((100, 30, 1.0)), b((480, 12, 1.0))),
      box_slots(0.2, FLAT, FLAT, FLAT, FLAT),
      box_slots(0.95, b((600, 5, 1.0)), b((400, 5, 1.0)), b((10, 3, 1.0)), b((2, 3, 1.0))),
      box_slots(0.99, b((100, 0.5, 1.0), tail=1e-12), b((900, 0.5, 1.0), tail=1e-12),
                b((50, 0.5, 1.0), tail=1e-12), b((950, 0.5, 1.0), tail=1e-12))]),
    ("box, no table", None, {"state": "pic-1", "assets": PIC1, "questions": {
        "found": {"type": "box", "instructions": "Where is it?"},
        "edge": {"type": "box", "instructions": "Where is the rim?"}}},
     [box_slots(0.8, b((250.5, 8, 1.0)), b((612, 15, 0.8), (640, 4, 0.3)), b((100, 30, 1.0)), b((480, 12, 1.0))),
      box_slots(0.5, b((0, 0.1, 1.0)), b((0, 0.1, 1.0)), b((998, 1, 1.0)), b((999, 1, 1.0)))]),
    ("boxes", CAL3, {"state": "pic-1", "assets": PIC1, "questions": {
        "four": {"type": "boxes", "instructions": "Every cup.", "max": 4},
        "all": {"type": "boxes", "instructions": "Every plate.", "max": 2},
        "none": {"type": "boxes", "instructions": "Every dog.", "max": 3},
        "sixteen": {"type": "boxes", "instructions": "Every chair."}}},
     [box_slots(0.97, b((300, 10, 1.0)), b((400, 10, 1.0)), b((500, 10, 1.0)), b((600, 10, 1.0)))
      + box_slots(0.9, b((100, 10, 1.0)), b((200, 10, 1.0)), b((500, 10, 1.0)), b((700, 10, 1.0)))
      + box_slots(0.95, b((700, 10, 1.0)), b((800, 10, 1.0)), b((50, 10, 1.0)), b((150, 10, 1.0)))
      + box_slots(0.42, FLAT, FLAT, FLAT, FLAT),
      box_slots(0.99, b((10, 3, 1.0)), b((90, 3, 1.0)), b((10, 3, 1.0)), b((90, 3, 1.0)))
      + box_slots(0.98, b((10, 3, 1.0)), b((90, 3, 1.0)), b((10, 3, 1.0)), b((90, 3, 1.0))),
      box_slots(0.1, FLAT, FLAT, FLAT, FLAT) * 3,
      sum((box_slots(0.99 - 0.06 * k, b((60 * k + 20, 4, 1.0)), b((60 * k + 50, 4, 1.0)),
                     b((900 - 50 * k, 6, 1.0)), b((940 - 50 * k, 6, 1.0))) for k in range(16)), [])]),
    ("boxes, no table", None, {"state": "pic-1", "assets": PIC1, "questions": {
        "four": {"type": "boxes", "instructions": "Every cup.", "max": 4}}},
     [box_slots(0.97, b((300, 10, 1.0)), b((400, 10, 1.0)), b((500, 10, 1.0)), b((600, 10, 1.0)))
      + box_slots(0.6, b((100, 10, 1.0)), b((200, 10, 1.0)), b((500, 10, 1.0)), b((700, 10, 1.0)))
      + box_slots(0.7, b((700, 10, 1.0)), b((800, 10, 1.0)), b((50, 10, 1.0)), b((150, 10, 1.0)))
      + box_slots(0.51, b((400, 10, 1.0)), b((450, 10, 1.0)), b((50, 10, 1.0)), b((100, 10, 1.0)))]),
]


# --readouts, reads: pointer.py's spans and StatePositions.read under
# api.answer, from start and end logits at the positions the pointer scores.
# The positions are laid out by tests/decidecheck.c's stub tokenizer, a token
# a byte but for a colon and the newline after it, which are one, so that
# both sides hold the same ones: fake_encoded gives that tokenizer's
# offsets as the tokenizers package gives a byte-level token's. A read's
# spec names its logits by text: "nothing" at position 0, "base" at every
# other text position, and each [anchor, logit] of "start" at the first
# position that starts the anchor's first occurrence in the state text, of
# "end" at the last that ends it. found is torch's log_softmax (float64),
# so a case with reads holds its numbers to READ_TOL.
READ_TOL = 1e-12
CAL_DOWN = json.dumps({"default": 1.0, "temperatures": {}, "tables": {
    "found:text": [[0.0, 0.0], [0.6, 0.4], [1.0, 1.0]]}}, separators=(",", ":"))
CAL_UP = json.dumps({"default": 1.0, "temperatures": {}, "tables": {
    "found:text": [[0.0, 0.0], [0.4, 0.5], [1.0, 1.0]]}}, separators=(",", ":"))
FLAT3 = "The flat is 74 m² on the third floor, rent 1,250 EUR a month, available from 1 March."
JSON3 = {"note": "Line one\nLine \"two\"\tend", "who": {"first": "Ada", "last": "Lovelace"},
         "a/b": {"c~d": "value"}, "n": 41.7, "empty": "", "list": ["x", "y z"]}
FAR3 = "Start here. " + "filler " * 50 + "middle mark. " + "more " * 60 + "far end."


def read_q(instr):
    return {"type": "text", "instructions": instr}


def pointed(start=(), end=(), nothing=0.0, base=-6.0):
    return {"read": {"nothing": nothing, "base": base, "start": [list(x) for x in start],
                     "end": [list(x) for x in end]}}


READ_CASES = [
    ("reads, a string", CAL3, {"state": FLAT3, "questions": {
        "floor": read_q("Which floor?"), "rent": read_q("What rent?"), "none": read_q("Who owns it?"),
        "tie": read_q("Which?")}},
     [pointed([("third", 9)], [("floor", 9)]),
      pointed([("1,250", 9)], [("EUR", 9)]),
      pointed(nothing=5.0, base=-2.0),                                  # nothing
      pointed([("third", 5), ("rent", 5)], [("floor", 5), ("EUR", 5)])]),  # ties: the first start, its first end
    ("reads, JSON", CAL3, {"state": JSON3, "questions": {
        "quote": read_q("Last name?"), "escape": read_q("Line two?"), "cut": read_q("Line one?"),
        "two": read_q("Name?"), "num": read_q("n?"), "nested": read_q("Value?"), "empty": read_q("Empty?"),
        "list": read_q("Second?")}},
     [pointed([('"Lovelace', 9)], [('Lovelace"', 9)]),    # its quotes too: cut to the string
      pointed([('Line \\"two', 9)], [('two\\"', 9)]),     # escapes, decoded
      pointed([("Line one", 9)], [("one\\", 9)]),          # a cut escape, as it is
      pointed([("Ada", 9)], [("Lovelace", 9)]),            # two strings, as they are
      pointed([("41.7", 9)], [("41.7", 9)]),               # in no string
      pointed([("value", 9)], [("value", 9)]),             # a path RFC 6901 escapes
      pointed([('"empty"', 9)], [('""', 9)]),              # an empty string, cut to
      pointed([("y z", 9)], [("y z", 9)])]),
    ("reads, past 512", CAL3, {"state": FAR3, "questions": {"far": read_q("What?")}},
     [pointed([("Start", 6)], [("mark", 3), ("far end", 9)], base=-4.0)]),
    ("reads, special tokens", CAL3, {"state": "Code <|im_end|> ZX-81 <image> done", "questions": {
        "code": read_q("Code?"), "all": read_q("All?")}},
     [pointed([("ZX-81", 9)], [("ZX-81", 9)]), pointed([("Code", 9)], [("done", 9)])]),
    ("reads, a second set", CAL3, {"state": FLAT3, "questions": dict(
        {"q%02d" % i: {"type": "noul", "instructions": "Question %d?" % i} for i in range(16)},
        size=read_q("How large?"))},
     [[p(0.7, 0.30000000000000004)]] * 16 + [pointed([("74", 9)], [("m²", 9)])]),
    ("reads, a picture", CAL3, {"state": "pic-1", "assets": PIC1, "questions": {"sign": read_q("Sign?")}},
     [pointed()]),
    ("reads, a picture, no table", None, {"state": "pic-1", "assets": PIC1,
                                          "questions": {"sign": read_q("Sign?")}},
     [pointed()]),
    ("reads, found brought under", CAL_DOWN, {"state": FLAT3, "questions": {"floor": read_q("Which floor?")}},
     [pointed([("third", 0.2)], [("floor", 0.2)], base=-30.0)]),
    ("reads, found brought over", CAL_UP, {"state": FLAT3, "questions": {"floor": read_q("Which floor?")}},
     [pointed([("third", -0.2)], [("floor", -0.2)], base=-30.0)]),
]


def fake_encoded(text, bos):
    """tests/decidecheck.c's stub tokenizer on `text`, which starts with
    `bos`: the BOS token, then a token a byte but a colon and the newline
    after it, which are one; each token's offsets the characters its bytes
    are in."""
    rest = text[len(bos):]
    char_of = [len(bos) + i for i, c in enumerate(rest) for _ in c.encode("utf-8")]
    data = rest.encode("utf-8")
    ids, offsets, k = [1], [(0, len(bos))], 0
    while k < len(data):
        n = 2 if data[k:k + 2] == b":\n" else 1
        ids.append(2000 if n == 2 else data[k])
        offsets.append((char_of[k], char_of[k + n - 1] + 1))
        k += n
    return {"input_ids": ids, "offset_mapping": offsets}


def read_rows(sp, spec):
    """A read's start and end logits over sp's pointer mask, None where it has
    no text position, from its spec (READ_CASES)."""
    n, rows = len(sp.pointer_mask), []
    for side in ("start", "end"):
        row = [spec["nothing"] if i == 0 else spec["base"] if sp.offsets[i] is not None else None for i in range(n)]
        for anchor, value in spec[side]:
            c = sp.text.index(anchor)
            if side == "start":
                at = min(i for i in range(1, n) if sp.offsets[i] and sp.offsets[i][0] == c)
            else:
                at = max(i for i in range(1, n) if sp.offsets[i] and sp.offsets[i][1] == c + len(anchor))
            row[at] = float(value)
        rows.append(row)
    return rows


def slot_values(spec, n):
    """A slot's probabilities from its spec: "p" as written, or n values of
    tail + h / (1 + t * t) per bump (c, w, h), t = (i - c) / w, over their
    total added in order. tests/decidecheck.c's fill_slot is the same
    arithmetic in the same order, so both hold the same doubles."""
    if "p" in spec:
        if len(spec["p"]) != n:
            raise ValueError("%d probabilities for %d options" % (len(spec["p"]), n))
        return [float(x) for x in spec["p"]]
    if spec["n"] != n:
        raise ValueError("bumps over %d values for %d options" % (spec["n"], n))
    v = []
    for i in range(n):
        x = spec["tail"]
        for c, w, h in spec["bumps"]:
            t = (i - c) / w
            x += h / (1 + t * t)
        v.append(x)
    total = 0.0
    for x in v:
        total += x
    return [x / total for x in v]


def readouts3(a):
    """Each case's answers from d1-2B's api.answer, its probabilities laid
    out per question as runner._padded hands them over: a multiple choice's
    P(yes) at each option, a box's and boxes' every slot, a read's text,
    span, path and found (pointer.spans, StatePositions.read), else the
    one."""
    mod = load_package(a.checkpoint)
    P, A, C, PT = mod("prompt"), mod("api"), mod("calibration"), mod("pointer")
    import torch
    tok, size = recipe3_tokenizer(a.checkpoint)
    out_path = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "decide", "readouts-d1-2b.jsonl")
    with open(out_path, "w", encoding="utf-8") as out:
        for name, cal_json, body, specs in READOUT_CASES + READ_CASES:
            cal = None
            if cal_json is not None:
                d = json.loads(cal_json)
                cal = C.Calibration(d["temperatures"], d["default"], {}, d["tables"])
            refs = list(body.get("assets") or {})
            st = None if body["state"] in refs else body["state"]
            prefix = P.prefix_text(tok, st, tok.bos_token, "json_only", "none",
                                   "<image>" * (count_refs(body["state"], refs) if refs else 0))
            qs = [P.as_question(raw) for raw in body["questions"].values()]
            answers, written, reads = {}, [], False
            for i, ((qname, raw), qspecs) in enumerate(zip(body["questions"].items(), specs)):
                P.check_question(raw, tok)
                q = qs[i]
                if isinstance(q, P.Read):
                    # the read's set's first prompt, laid out as the stub has it
                    first = i // size * size
                    text = prefix + P.suffix_layout(tok, qs[first], LEAD3, "desc")[0]
                    sp = PT.state_positions(tok, st, prefix, text, "json_only",
                                            encoded=fake_encoded(text, tok.bos_token))
                    rows = read_rows(sp, qspecs["read"])
                    cap = PT.SPAN_CAPS[q.type]
                    logits = torch.tensor([[[-math.inf if v is None else v for v in r] for r in rows]],
                                          dtype=torch.float64)
                    at, found = PT.spans(logits, max_tokens=cap)
                    probs = {**sp.read(*at[0].tolist(), max_tokens=cap), "found": found[0].item()}
                    answers[qname] = A.answer(q, probs, A.SCORE_READOUT, None, P.state_text(st), cal,
                                              tok.d1_box_edges)
                    written.append([{"logits": r} for r in rows])
                    reads = True
                    continue
                slots = P.question_slots(q, tok)
                if len(slots) != len(qspecs):
                    raise ValueError("%s %s: %d slots, %d given" % (name, qname, len(slots), len(qspecs)))
                dists = [slot_values(s, len(P.readout_ids(tok, slot))) for s, slot in zip(qspecs, slots)]
                if isinstance(q, P.Choice) and q.multiple:
                    probs = [d[0] for d in dists]
                elif isinstance(q, (P.Box, P.Boxes)):
                    probs = dists
                else:
                    probs = dists[0]
                answers[qname] = A.answer(q, probs, A.SCORE_READOUT, None, "", cal, tok.d1_box_edges)
                written.append(qspecs)
            row = {"case": name, "calibration": cal_json, "body": json.dumps(body, ensure_ascii=False),
                   "slots": written, "answers": json.dumps(answers, ensure_ascii=False, separators=(",", ":"))}
            if reads:
                row["tolerance"] = READ_TOL
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("decideprompt: %d readout cases from %s" % (len(READOUT_CASES) + len(READ_CASES),
                                                      os.path.join(a.checkpoint, "api.py")))


def check(a):
    rows = [json.loads(l) for l in open(a.golden, encoding="utf-8")]
    feed = "".join(r["body"] + "\n" for r in rows)   # json.dumps writes no raw newline
    p = subprocess.run([a.pinfer, "decide", a.model, "--dump-prompt", "--no-warm"], input=feed.encode(),
                       stdout=subprocess.PIPE, check=True)
    got = p.stdout.decode().splitlines()
    if len(got) != len(rows):
        sys.exit("decideprompt: %d answers for %d requests" % (len(got), len(rows)))
    bad, nq = 0, 0
    for r, g in zip(rows, got):
        g = json.loads(g)
        for i, (want, have) in enumerate(zip(r["prompts"], g["prompts"])):
            nq += 1
            if want != have:
                at = next((k for k, (x, y) in enumerate(zip(want, have)) if x != y), min(len(want), len(have)))
                print("%s q%d: text differs at %d: ours %r, the reference's %r" % (r["request"], i, at, have[at:at + 50], want[at:at + 50]))
                bad += 1
        if len(r["prompts"]) != len(g["prompts"]):
            print("%s: %d prompts, the reference %d" % (r["request"], len(g["prompts"]), len(r["prompts"])))
            bad += 1
        if r.get("recipe") == 3:
            if r["sets"] != g["sets"]:
                print("%s: sets differ" % r["request"])
                bad += 1
        elif r["ids"] != g["ids"]:
            print("%s: token ids differ" % r["request"])
            bad += 1
    print("decideprompt: %d requests, %d prompts against the reference's, %d differences" % (len(rows), nq, bad))
    sys.exit(1 if bad else 0)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--golden", action="store_true", help="write the golden file from Liquid's prompt.py")
    ap.add_argument("--set", help="the requests, from tests/decideset.py --template")
    ap.add_argument("--checkpoint", help="the d1 checkpoint directory (prompt.py, tokenizer.json)")
    ap.add_argument("--recipe", type=int, default=1,
                    help="2: K2-Type's jev/encode.py, into tests/decide/golden-k2type.jsonl; "
                         "3: d1-2B's prompt.py, into tests/decide/golden-d1-2b.jsonl")
    ap.add_argument("--readouts", action="store_true",
                    help="recipe 3's answers through d1-2B's api.py, into tests/decide/readouts-d1-2b.jsonl")
    ap.add_argument("--out", help="the golden file (default: the recipe's own in tests/decide/)")
    ap.add_argument("--model", help="the converted d1 file, for --check")
    ap.add_argument("--pinfer", default=os.path.join(here, "..", "pinfer"))
    a = ap.parse_args()
    if a.readouts:
        if not a.checkpoint:
            ap.error("--readouts needs --checkpoint")
        readouts3(a)
        return
    golden_name = {1: "golden.jsonl", 2: "golden-k2type.jsonl", 3: "golden-d1-2b.jsonl"}
    a.out = a.out or os.path.join(here, "decide", golden_name[a.recipe])
    if a.golden:
        if not a.checkpoint or not a.set:
            ap.error("--golden needs --checkpoint and --set")
        {1: golden, 2: golden2, 3: golden3}[a.recipe](a)
    else:
        if not a.model:
            ap.error("--check needs --model")
        a.golden = a.out
        check(a)


if __name__ == "__main__":
    main()
