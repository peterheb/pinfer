#!/usr/bin/env python3
"""Diff pinfer's reranker scores against the checkpoint run in float32 by transformers.

    python3 tests/rerankcheck.py models/qwen3-reranker-0.6b.pnf \\
            ~/pinfer-models/dl/Qwen3-Reranker-0.6B

The reference is the model card's recipe - the judge prompt around
instruction, query and document, AutoModelForCausalLM in fp32, log-softmax
over the "no" and "yes" logits at the last position, P(yes). pinfer is asked
through `pinfer rerank <model> --query Q --json doc...`, one score per line
in input order.

What is compared: every pair's score (max abs difference - q8_0 should sit
within a few hundredths, and most of that lands on pairs the model is unsure
about, where the two logits are close), and the ranking, which is what a
caller acts on: the order of the documents by score, counted as agreeing
where the reference separates two documents by more than --tie. A score off
by 0.02 on a 0.98 is quantisation; a document ranked above one the reference
put clearly ahead of it is a bug.
"""
import argparse, json, os, subprocess, sys

QUERY = "How often does the boat to the island go?"
DOCS = [
    "Boats leave for the island from the northern jetty roughly every 120 minutes unless the sea is rough.",
    "The ferry to the island runs every two hours from the north pier, weather permitting.",
    "Children under twelve travel free on the ferry when accompanied by an adult.",
    "Sourdough needs a long, cool proof; twelve hours in the fridge gives a more open crumb.",
    "The library closes at eight on weekdays and at five on Saturdays.",
    "Pack a windproof layer for the coast; the temperature drops fast when the fog rolls in.",
    "A Raspberry Pi 5 with 4 GB of RAM runs a 1B-parameter model at about 20 tokens a second.",
    "The museum's late opening is on Thursdays, when it stays open until ten.",
]
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the "
          "Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
          "<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def reference(hf_dir, query, docs, instruction):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_dir, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32)
    model.eval()
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    texts = [PREFIX + "<Instruct>: %s\n<Query>: %s\n<Document>: %s" % (instruction, query, d) + SUFFIX
             for d in docs]
    batch = tok(texts, padding=True, truncation=True, max_length=8192, return_tensors="pt")
    with torch.no_grad():
        logits = model(**batch).logits[:, -1, :]
    two = torch.stack([logits[:, no], logits[:, yes]], dim=1)
    scores = torch.nn.functional.log_softmax(two, dim=1)[:, 1].exp()
    return scores.double().tolist(), int(batch["attention_mask"].sum()), yes, no


def pinfer_rerank(binary, model, query, docs, instruction):
    cmd = [binary, "rerank", model, "--query", query, "--instruction", instruction, "--json"] + docs
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("pinfer rerank failed:\n" + r.stderr)
    rows = [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
    if len(rows) != len(docs):
        sys.exit("pinfer rerank returned %d scores for %d documents" % (len(rows), len(docs)))
    out = [None] * len(docs)
    for row in rows:
        out[row["index"]] = row["relevance_score"]
    return out, r.stderr.strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("hf_dir")
    ap.add_argument("--query", default=QUERY)
    ap.add_argument("--file", help="documents, one per line, instead of the built-in ones")
    ap.add_argument("--instruction", default=INSTRUCTION)
    ap.add_argument("--binary", default=os.path.join(os.path.dirname(__file__), "..", "pinfer"))
    ap.add_argument("--max-diff", type=float, default=0.05, help="fail above this per-pair |diff|")
    ap.add_argument("--tie", type=float, default=0.02,
                    help="two documents the reference scores within this are a tie")
    a = ap.parse_args()

    docs = DOCS
    if a.file:
        docs = [l.rstrip("\n") for l in open(a.file, encoding="utf-8") if l.strip()]

    ref, ntok, yes, no = reference(a.hf_dir, a.query, docs, a.instruction)
    ours, stats = pinfer_rerank(a.binary, a.model, a.query, docs, a.instruction)
    print("reference: %d documents, %d tokens, yes %d no %d" % (len(docs), ntok, yes, no))
    print("pinfer:    %s\n" % stats)
    print("  reference  pinfer   |diff|   document")
    worst = 0.0
    for d, r, o in zip(docs, ref, ours):
        worst = max(worst, abs(r - o))
        print("  %.4f     %.4f   %.4f   %s" % (r, o, abs(r - o), d[:56]))

    order_ref = sorted(range(len(docs)), key=lambda i: -ref[i])
    order_our = sorted(range(len(docs)), key=lambda i: -ours[i])
    # every pair the reference separates clearly must come out the same way
    wrong = [(i, j) for i in range(len(docs)) for j in range(len(docs))
             if ref[i] - ref[j] > a.tie and ours[i] < ours[j]]
    print("\nreference order: %s\npinfer order:    %s" % (order_ref, order_our))
    for i, j in wrong:
        print("  inverted: %r (ref %.3f, ours %.3f) below %r (ref %.3f, ours %.3f)"
              % (docs[i][:30], ref[i], ours[i], docs[j][:30], ref[j], ours[j]))
    ok = worst <= a.max_diff and not wrong
    print("\n%s: max |diff| %.4f (ceiling %.3f), %s"
          % ("OK" if ok else "FAIL", worst, a.max_diff,
             "every clear pair in order" if not wrong else "%d clear pairs inverted" % len(wrong)))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
