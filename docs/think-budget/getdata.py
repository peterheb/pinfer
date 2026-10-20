"""Fetch the three question sets once, as plain JSONL with gold answers.
Research-time only; nothing in pinfer reads these."""
import json, os, random
from datasets import load_dataset

OUT = os.path.expanduser("~/pinfer-models/tmp/think-budget/data")
os.makedirs(OUT, exist_ok=True)

def dump(name, rows):
    with open(os.path.join(OUT, name + ".jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(name, len(rows))

g = load_dataset("openai/gsm8k", "main", split="test")
dump("gsm8k", [{"id": "gsm%d" % i, "q": r["question"],
                "gold": r["answer"].split("####")[-1].strip().replace(",", "")}
               for i, r in enumerate(g)])

m = load_dataset("HuggingFaceH4/MATH-500", split="test")
dump("math500", [{"id": r["unique_id"], "q": r["problem"], "gold": r["answer"],
                  "level": r["level"], "subject": r["subject"]} for r in m])

a = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
rows = []
for i, r in enumerate(a):
    labels = r["choices"]["label"]
    texts = r["choices"]["text"]
    rows.append({"id": r["id"], "q": r["question"],
                 "choices": list(zip(labels, texts)), "gold": r["answerKey"]})
dump("arc", rows)
