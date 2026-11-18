# Token classification on an encoder

A ModernBERT file (mmBERT) can carry heads that label every position: an
optional prediction trunk shared by all of them, then one or more linear
heads. This page is the contract between a training repository and
`pinfer-tools convert`: what the checkpoint holds, what the `.pnf` holds,
and what `pinfer logits` gives back. tests/mmbertheads.py builds both
checkpoint shapes below from random heads and holds pinfer to the torch
modules they came from.

## The computation

For each position *t* of the input, `h_t` is the encoder's last_hidden_state
(after its final norm), and

    z_t      = LayerNorm(gelu(W_dense h_t + b_dense))      if the trunk is there
             = h_t                                          if not
    logits_t = [ W_1 z_t + b_1 , W_2 z_t + b_2 , ... ]      every head, in order

This is transformers' `ModernBertPredictionHead` (dense, then the
`classifier_activation`, then a LayerNorm at `norm_eps`) with several
`nn.Linear` heads after it where ModernBertForTokenClassification has one.
GELU is the exact erf form; any other activation is refused at conversion.
Every bias is optional, and so is the trunk.

Every position is labelled, and `pinfer logits` returns every position's
logits with its piece. Which positions a task reads is the training side's
choice, and the file does not record it. A piece that starts a word begins
with a space (the tokenizer's U+2581, `▁`, which pinfer's pieces spell as the
space it stands for) or follows an added token such as `<unused0>`. That
marks words in spaced scripts. It cannot mark them in unspaced ones:
"今日は田中さんと話しました。" tokenises as `▁ 今日は 田中 さんと 話 しました 。`,
where the only word start is the lone `▁`, and 田中 is not one. A speaker-naming
head therefore reads word starts in spaced scripts and every piece in
Chinese, Japanese and Thai.

## The checkpoint the converter reads

A Hugging Face directory with `config.json` (`model_type: modernbert`), the
tokenizer files, and safetensors holding the body under transformers' own
names (`model.embeddings.*`, `model.layers.*`, `model.final_norm.*`). The
heads come in one of two shapes.

**Several heads: `token_heads.json`** beside the weights.

```json
{
  "prediction_head": true,
  "heads": [
    {"name": "span",     "labels": ["O", "B-NAME", "I-NAME", "B-ROLE", "I-ROLE", "B-ORG", "I-ORG"]},
    {"name": "relation", "labels": ["NA", "SELF", "PREV", "NEXT", "PRESENT", "NOT_SPEAKER"]}
  ]
}
```

| tensor | shape | |
|---|---|---|
| `head.dense.weight` | [hidden, hidden] | the trunk, when `prediction_head` is true |
| `head.dense.bias` | [hidden] | optional (`classifier_bias`) |
| `head.norm.weight` | [hidden] | |
| `head.norm.bias` | [hidden] | optional (`norm_bias`) |
| `token_heads.<name>.weight` | [labels, hidden] | one per head, in the order of `heads` |
| `token_heads.<name>.bias` | [labels] | optional |

The label count of a head is the length of its `labels`, and the weight must
agree. Names and labels are non-empty strings with no newline. One to eight
heads.

**One head: transformers' `ModernBertForTokenClassification`**, saved as it
saves itself: `head.dense.*`, `head.norm.*`, `classifier.weight` and
`classifier.bias`, with `architectures: ["ModernBertForTokenClassification"]`
and the labels in `config.json`'s `id2label`. It becomes one head named
`classifier`.

A masked-LM checkpoint (`head.*` with `decoder.*`) is neither shape, and its
head is left out.

`classifier_activation` must be `gelu`, and the trunk's LayerNorm epsilon
is `norm_eps`. The tokenizer is converted as transformers resolves it,
tokenizer_config.json's added tokens over tokenizer.json (core/tokenizer.c),
so the ids pinfer feeds the heads are the ids the training loop saw.

## What the `.pnf` holds

| name | type | |
|---|---|---|
| param `tc.n_heads` | u32 | 1-8 |
| param `tc.pre` | u32 | 1 when the trunk is there |
| param `tc.eps` | f32 | the trunk's LayerNorm epsilon |
| tensor `tc.dense`, `tc.dense_b` | f32 [hidden, hidden], [hidden] | the bias optional |
| tensor `tc.norm`, `tc.norm_b` | f32 [hidden] | the bias optional |
| tensor `tc.h<i>.w`, `tc.h<i>.b` | f32 [labels, hidden], [labels] | the bias optional |
| metadata `tc.h<i>.name` | string | |
| metadata `tc.h<i>.labels` | string | the label names, one per line |

The heads stay f32 whatever `--type` the body is: they are a few hundred KB.
core/model.c checks every shape at load (bind_token_heads).

## What `pinfer logits` gives back

    pinfer logits model.pnf "text"                  # one JSON object on stdout
    pinfer logits model.pnf --ids 2,1141,1          # the same, from given ids
    pinfer logits model.pnf "text" --dump out.npy   # the logits alone

A text is tokenised and wrapped as the tokenizer wraps it (`<bos>` text
`<eos>` for mmBERT); `--ids` go in as given. The JSON is

```json
{"ids": [2, ...], "pieces": ["<bos>", ...],
 "heads": [{"name": "span", "labels": ["O", ...], "logits": [[...], ...]},
           {"name": "relation", "labels": [...], "logits": [[...], ...]}]}
```

with one row of logits per position. `--dump` writes a float32 `.npy` of
shape [positions, sum of labels], the heads side by side in file order.
`pinfer embed model.pnf "text" --dump states.npy` gives the states the heads
read, [positions, hidden].
