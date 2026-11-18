# Trimming mmBERT's vocabulary: sizes, cost, and what a remap would need

mmBERT-small's token embedding is 256,000 rows of 384, 98M of its 140M
parameters: 106.5 MB at q8_0, more than the whole q8_0 body (45 MB). A file
under 100 MB with an 8-bit table therefore needs fewer rows, because a 4-bit
table fails on its own (README, "mmBERT-small": a q4_1 table is +0.0181 nll,
t +13.78). This page sizes and measures the trim before any code exists for
it. The trim it describes is not built.

## The method

The trim follows the speaker-naming PRD:

- **Ranking.** Rows are ranked by how often the unchanged tokenizer emits
  them over text that is not the eval: google/wmt24pp (sources and targets,
  55 languages) and opus-100's test and validation sides (99 languages).
  That is 907,742 texts and 20.4M tokens, in which 184,455 distinct ids
  appear. The 249 added tokens and the 255 byte-fallback tokens always stay.
- **Remap.** A dropped id is replaced along its BPE merge path: the earliest
  merge that makes it, then each half kept or expanded the same way, down to
  UTF-8 bytes.

The kept rows are unchanged, so a trimmed file is the untrimmed file fed the
remapped ids. tests/mmberttrim.py runs exactly that.

## Measured

The eval is tests/mmbertquant.py's 468 Belebele sequences, 196,448 tokens in
39 languages, with BERT's corruption from the same seeds. Masks fall only on
tokens the 48k set keeps (24,778 scored), so every size scores the same
targets. Each row is paired against the same untrimmed file, the shipped
mmbert-small.pnf. A keep-everything control gives d +0.0000 and cosine 1.0000
at every position. The cosines are each original token's state against the
state at its first piece.

| rows kept | q8_0 table | eval tokens dropped | sequences longer by | Δ nll | t | word-initial < 0.99 | the rest < 0.99 |
|---|---|---|---|---|---|---|---|
| 256,000 | 106.5 MB | 0% | 0% | +0.0000 | | 0.00% | 0.00% |
| 131,072 | 54.5 MB | 2.48% | 3.24% | +0.0452 ± 0.0030 | +14.92 | 8.13% | 8.44% |
| 98,304 | 40.9 MB | 5.19% | 7.34% | +0.1092 ± 0.0045 | +24.06 | 20.19% | 18.48% |
| 49,152 | 20.4 MB | 15.44% | 25.60% | +0.4409 ± 0.0087 | +50.97 | 60.89% | 52.63% |

(2026-11-18, the desktop.) With a q8_0 body (44.9 MB) and a q8_0 table, the
file would be about 99.4, 85.8 and 65.3 MB at the three sizes.

The cost is not the dropped tokens' own rows: 2.48% of tokens dropped moves
8% of positions. A merge-path split is a tokenization the model never saw. In
the first German passage at 128k, `▁Touristen` becomes `▁Tourist en`,
`▁üblichen` becomes `▁üb lichen`, and `rüstung` becomes `r üst ung`. Each
reads plausibly, but none is how the tokenizer would write that word. Every
position attends to the split through the global layers, so the damage
spreads well past the token that was split.

The ranking is also thinner than a real one would be. 20.4M tokens over 99
languages is a few hundred thousand per language, which is why a word as
common as `▁üblichen` falls outside 128k. A larger corpus, or pktito's own
text, would drop fewer of the eval's tokens. The cost per split would be the
same. Masked-token nll is the
pretrained model's view. A fine-tune that sees the trimmed ids could recover
some of it, but that is the F1 question and has not been measured.

## What a remap would need, if it were built

The mechanism has three parts, and the training side has to agree with every
one of them:

1. **In the file.** A kept-row table `tok.keep` (u32, one per kept row: the
   original id) and an expansion table `tok.remap` (for each dropped id, its
   pieces as kept-row indices). At 128k that is 4 bytes for each kept row,
   plus 318,164 pieces for the 124,928 dropped ids (2.55 on average) and an
   offset for each: about 2 MB, against the 52 MB the trim saves.
2. **In the tokenizer** (core/tokenizer.c). After BPE, ids map through the
   tables: a kept id becomes its row, a dropped id becomes its pieces. The
   pieces `pinfer logits` returns are then the kept tokens. The added tokens
   stay at their rows, so `<bos>` and `<mask>` keep working. pn_tok_decode
   maps back through `tok.keep`.
3. **In training.** The heads must be trained on the same remapped
   sequences, since their positions are the remapped positions. The training
   repository would apply the identical remap (the converter would write it
   from a file the training side produced, never re-derive it), or its labels
   would sit on the wrong positions.

The alternative, a tokenizer whose merges are cut to the kept vocabulary, is
real BPE over fewer tokens and would split words the way BPE does rather than
along one merge path. It changes the tokenizer, which the PRD's method rules
out, and it is a bigger change again.

**If the 100 MB is about memory rather than download size**, there is a
smaller lever. The table is read a row per token, so binding it as the
file's cold tensor (core/model.c, pn_bind_cold, which Gemma 4's per-layer
table already uses) keeps only the rows a text touches resident. The file is
unchanged and the ids are unchanged. Peak RSS of a 512-token `embed` is
106,928 KiB for the all-q8_0 file on pi5c today, of which the table is the
part a cold binding would shrink. That is not measured either.
