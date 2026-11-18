#!/usr/bin/env python3
"""ModernBERT's per-channel activation maxima, for `pinfer-tools convert
--equalize`.

    tests/mmbertcalib.py CKPT WMT24PP_DIR OUT.npz

Runs the checkpoint in transformers fp32 over calibration text that is not
the eval (google/wmt24pp's target sides, 55 languages, the canary and
bad-source rows left out: every 7th segment, 24 to a sequence, two
sequences a language, 110 sequences of at most 512 tokens) and keeps, per
layer, the largest |x| of each channel at the four places the converter
folds a scale (tools/pinfer_tools/convert.py, ModernbertFold):

  A  the attention's input (Wqkv's)     C  the MLP's input (Wi's)
  B  the attention's output (Wo's)      D  the GeGLU's output (mlp.Wo's)

On mmBERT-small the outliers are at D: layer 11 channel 106 reaches 14,160
(on <bos>) and layer 18 channel 370 5,902 (on punctuation and function
words), where every other layer's D stays under 92 and A, B and C under 62.
Run it again on a fine-tuned checkpoint: the maxima are the weights'.
Needs torch and transformers.
"""
import json, os, sys
import numpy as np


def texts(d, per_lang=2, seg_per_seq=24):
    out = []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".jsonl"):
            continue
        rows = [json.loads(l) for l in open(os.path.join(d, f), encoding="utf-8")]
        rows = [r["target"] for r in rows if not r.get("is_bad_source") and r["domain"] != "canary"]
        rows = rows[::7]
        for k in range(per_lang):
            seg = rows[k * seg_per_seq:(k + 1) * seg_per_seq]
            if seg:
                out.append(" ".join(seg))
    return out


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    ckpt, d, out = sys.argv[1:]
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(ckpt)
    m = AutoModel.from_pretrained(ckpt, dtype=torch.float32, attn_implementation="eager").eval()
    cfg = m.config
    L, H, I = cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size
    acc = {k: np.zeros((L, I if k == "D" else H)) for k in "ABCD"}

    def hook(key, l):
        def f(mod, inp):
            x = inp[0].detach().abs().reshape(-1, inp[0].shape[-1]).amax(0).double().numpy()
            acc[key][l] = np.maximum(acc[key][l], x)
        return f
    for l, layer in enumerate(m.layers):
        layer.attn.Wqkv.register_forward_pre_hook(hook("A", l))
        layer.attn.Wo.register_forward_pre_hook(hook("B", l))
        layer.mlp.Wi.register_forward_pre_hook(hook("C", l))
        layer.mlp.Wo.register_forward_pre_hook(hook("D", l))
    seqs, n = texts(d), 0
    with torch.no_grad():
        for t in seqs:
            enc = tok(t, return_tensors="pt", truncation=True, max_length=512)
            n += enc["input_ids"].shape[1]
            m(**enc)
    np.savez(out, **{k: v.astype(np.float32) for k, v in acc.items()})
    for k in "ABCD":
        top = np.argsort(acc[k].max(1))[::-1][:2]
        print("%s: largest %s" % (k, ", ".join("l%d ch%d %.1f" % (l, acc[k][l].argmax(), acc[k][l].max())
                                               for l in top)))
    print("%d sequences, %d tokens -> %s" % (len(seqs), n, out))


if __name__ == "__main__":
    main()
