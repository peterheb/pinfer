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
            tests/decideset.py's (117 requests: the text set and the cases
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

Liquid's renderer takes a state and a count of pictures; TypeSafe's body
carries pictures as assets the state refers to. The mapping is core/decide.c's:
every occurrence of a reference in a string of the state is a picture at the
head of the turn, the reference text stays where it is, and a state that is
only a reference becomes no state.
"""
import argparse
import importlib.util
import json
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
        if r["ids"] != g["ids"]:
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
                    help="2: K2-Type's jev/encode.py, into tests/decide/golden-k2type.jsonl")
    ap.add_argument("--out", help="the golden file (default: the recipe's own in tests/decide/)")
    ap.add_argument("--model", help="the converted d1 file, for --check")
    ap.add_argument("--pinfer", default=os.path.join(here, "..", "pinfer"))
    a = ap.parse_args()
    a.out = a.out or os.path.join(here, "decide", "golden-k2type.jsonl" if a.recipe == 2 else "golden.jsonl")
    if a.golden:
        if not a.checkpoint or not a.set:
            ap.error("--golden needs --checkpoint and --set")
        golden2(a) if a.recipe == 2 else golden(a)
    else:
        if not a.model:
            ap.error("--check needs --model")
        a.golden = a.out
        check(a)


if __name__ == "__main__":
    main()
