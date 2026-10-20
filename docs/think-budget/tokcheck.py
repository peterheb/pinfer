"""Does the HF tokenizer the GPU runs use give the ids pinfer gives, on the
rendered prompts and on the forced-close text?"""
import os, subprocess, sys, tempfile
from transformers import AutoTokenizer
from tbcommon import *

PINFER = sys.argv[1]
names = sys.argv[2:] or [n for n in SPEC if SPEC[n][0]]
tmp = os.path.join(ROOT, "tmp_tok.txt")
for name in names:
    hf = os.path.join(DL, SPEC[name][0])
    tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=True)
    bad = 0
    texts = []
    for set_name in ("gsm8k", "math500", "arc"):
        for r in load_set(set_name, 3):
            texts.append(prompt(name, user_text(set_name, r), 1))
    texts.append(FORCE_PRE)
    for t in texts:
        open(tmp, "w").write(t)
        p = subprocess.run([PINFER, "tokenize", INFO[name]["file"], "--raw", "--file", tmp],
                           capture_output=True, text=True)
        pi = [int(x) for x in p.stdout.split()]
        hi = tok.encode(t, add_special_tokens=False)
        if pi != hi:
            bad += 1
            k = next((i for i in range(min(len(pi), len(hi))) if pi[i] != hi[i]), min(len(pi), len(hi)))
            print("  %s differs at %d: pinfer %s hf %s" % (name, k, pi[k:k + 5], hi[k:k + 5]))
    print("%-20s %d/%d texts differ" % (name, bad, len(texts)))
