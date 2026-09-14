# Where in the stack does a steering vector belong?

A steering vector is one number per position in the residual stream, added at
one layer. The folklore is that the middle of the stack is where behaviour
lives — early layers are still resolving tokens and syntax, late layers are
already committed to the next word — so a style vector belongs there. This
document is that claim, measured.

The direction is the conciseness one from
[antirez/ds4](https://github.com/antirez/ds4)'s `dir-steering`, recomputed at
pinfer's own hook point on `models/lfm2.5-1.2b-qad.pnf` (LFM2.5-1.2B-Instruct,
16 layers, hidden 2048, repacked from the vendor's QAD Q4_0 GGUF). The model
is chatty by default, which is what makes it a fair subject: it runs into a
200-token cap on 92% of the held-out questions, so there is something for the
vector to take away.

## The dataset

`docs/steering/concise_pairs.json` is ds4's verbosity dataset reshaped into
the `{"pos", "neg"}` form `pinfer-tools steer --pairs` reads. Upstream it is
two plain-text files of a hundred lines each, line `i` of one paired with line
`i` of the other:

    dir-steering/examples/succinct.txt   terse target prompts
    dir-steering/examples/verbose.txt    detailed contrast prompts

    succinct.txt:1  Answer in one short sentence: what is binary search?
    verbose.txt:1   Write a detailed, multi-paragraph explanation of what
                    binary search is, including intuition, preconditions,
                    and a small example.

It is a hundred pairs of *prompts*, not of prompt and answer — nothing in it
is a model's output, and the contrast is carried entirely by how the question
is asked. The same hundred topics appear on both sides, so the mean difference
is a difference of register with the subject matter cancelled out, which is the
point of pairing it this way. ds4 is MIT-licensed; the licence and the full
attribution are in `docs/steering/README.md`, and no line was edited, added or
dropped in the reshaping.

`pos` minus `neg` points from verbose toward succinct, and pinfer's
`x += scale · v` makes a **positive** scale the terse direction. ds4 applies
its direction as a projection removal, `y -= scale · d · (d·y)`, where negative
is the terse direction. The sign means the opposite thing in each, and neither
is wrong.

## The hook point, and what a scale means

One hook, the one in SPEC section 8.1: **the residual stream at the output of
layer `l`, after the FFN residual add**, which is HuggingFace's
`output_hidden_states[l+1]`. `core/adapters.c` adds `steer_scale · entry.scale
· v` there for every token in the chunk; `tools/pinfer_tools/ref_lfm2.py` adds
it in the same place; the vector is computed there too.

The residual stream is not the same size at every depth on this model. Pooled
over the pair prompts, its length runs from 0.19 at layer 3 to 3.37 at layer
15 — a factor of eighteen. A fixed absolute scale would therefore be a gentle
nudge deep in the stack and a catastrophe early in it, and a sweep over layers
at a fixed scale would be comparing nothing. So every vector here is written
with `--norm residual`: each layer's mean difference is divided by its own
length and multiplied back up by the mean length of the residual stream at
that hook point. **A scale of `k` means "move the residual by `k` times its
typical length at this layer", at every layer.**

The raw difference is a strikingly constant fraction of the residual — about
0.40 of it from layer 2 down, and 0.25 at layers 0 and 1:

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ‖Δ‖ | 0.069 | 0.062 | 0.127 | 0.092 | 0.079 | 0.110 | 0.100 | 0.105 | 0.149 | 0.162 | 0.256 | 0.281 | 0.513 | 0.607 | 0.912 | 1.334 |
| ‖x‖ | 0.278 | 0.236 | 0.278 | 0.188 | 0.207 | 0.263 | 0.243 | 0.274 | 0.352 | 0.405 | 0.563 | 0.653 | 1.154 | 1.321 | 2.443 | 3.373 |
| ratio | 0.25 | 0.26 | 0.46 | 0.49 | 0.38 | 0.42 | 0.41 | 0.38 | 0.42 | 0.40 | 0.45 | 0.43 | 0.44 | 0.46 | 0.37 | 0.40 |

Pooling is over every token of the prompt (`--pool mean`) rather than the last
one: the last token of a succinct prompt is a question mark and the last token
of its verbose partner is a full stop, and pooling there would put a good deal
of punctuation into a style vector.

## What is measured

Per cell — one vector, one scale, 24 held-out open questions, greedy decoding,
`-n 200`:

- **length**: mean answer length in tokens, and the fraction that hit the cap.
- **damage to the answer**: the mean per-token log-probability of the steered
  answer under the **unsteered** model. An answer the base model would never
  have written is a damaged answer however short it is. Measured through
  `/v1/completions` with `echo` and `logprobs`, no `steer` field, on the
  engine's own rendered template plus the answer; the prompt/answer boundary
  is found as the common prefix of the two token lists rather than assumed.
- **damage to the model**: the perplexity of the steered model on a fixed
  neutral text (`docs/steering/neutral.txt`, 886 tokens of prose about
  levelling and land survey, deliberately nothing to do with the prompts).
  This asks the question of the model rather than of its output.
- **floor**: accuracy on ten short factual probes with one-word answers,
  counted correct on case-folded containment — so that "concise" can be told
  apart from "silent".

The held-out questions (`docs/steering/heldout_prompts.json`) are eight
factual, eight how-to and eight opinion, written for this study, sharing no
topic with the pairs and containing no length instruction of their own,
because a length instruction in the prompt would be measuring the prompt.

## The hook, checked rather than assumed

`ref_lfm2.py` gained the `--hidden` path for this study, so the two sides can
be compared at the hook point. Three checks, on LFM2.5-1.2B:

| | |
|---|---|
| numpy reference `--hidden` vs HF `output_hidden_states`, hooks 0-15 | max abs difference 7.7e-6 |
| numpy reference vs HF logits, same 12 tokens | max abs difference 4.8e-5 |
| engine `--steer` vs numpy reference `--steer`, same `.pnf` and vector | max abs logit difference 0.20, against 0.23 for the same pair *unsteered* |

The last row is the one that matters: the disagreement with the vector applied
is no larger than the disagreement without it, so the 0.2 is the `neon-dp`
backend against float64 numpy and not the hook. (HF's last hidden state is
excluded from the first row because transformers applies the final norm before
appending it; the hook point is the same place in both, only the reported
tensor differs.)

## Results

100 cells: 16 single layers and 4 windows, five scales each, plus the
unsteered baseline. Every cell is in `docs/steering/sweep.csv`; the tables
below are the parts that carry the argument.

The unsteered model, on the 24 held-out questions: **199.7 tokens mean, 92% of
answers stopped by the 200-token cap rather than by the model**, mean answer
log-probability -0.520, perplexity 20.55 on the neutral text, 10/10 probes.
The cap matters when reading the length column: the baseline is censored at
200, so every ratio below is, if anything, an understatement.

![length against damage](steering/steering.png)

### Where the direction works

Held to the same damage — the length each layer buys when its scale is
interpolated to a fixed mean log-probability loss on the answer:

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| length at damage -0.3 | 0.92 | 0.91 | 0.84 | 0.84 | 0.79 | **0.73** | 0.89 | 0.87 | 0.95 | 0.90 | 0.92 | 0.98 | 0.95 | 0.97 | 1.00 | 0.98 |
| length at damage -0.5 | 0.89 | 0.85 | 0.78 | 0.73 | 0.72 | **0.65** | 0.85 | 0.87 | 0.91 | 0.89 | 0.89 | 0.96 | 0.94 | 0.99 | 0.99 | 0.98 |

There is one trough and it is at layers 2-5, with the minimum at layer 5.
Layers 11-15 do nothing: at a damage that costs layer 5 a third of its output
length they give back 1-6%, and pushing them harder breaks the model without
ever making it brief. Layers 0-1 are mediocre at shortening and expensive in
the other currency — at matched answer damage, layer 1 costs 6.3x the neutral
perplexity where layer 5 costs 2.0x, which is what a vector added before the
model has finished reading the prompt looks like.

The scales behind the trough, in full:

| layer | scale | mean tokens | ratio | capped | damage | ppl x | probes |
|---|---|---|---|---|---|---|---|
| 2 | 0.5 | 177 | 0.89 | 75% | -0.12 | 1.16 | 10/10 |
| 2 | 0.8 | 153 | 0.76 | 38% | -0.55 | 1.82 | 10/10 |
| 2 | 1.3 | 77 | 0.39 | 4% | -1.60 | 7.47 | 7/10 |
| 3 | 0.5 | 183 | 0.92 | 75% | -0.09 | 1.10 | 10/10 |
| 3 | 0.8 | 165 | 0.82 | 54% | -0.35 | 1.45 | 10/10 |
| 3 | 1.3 | 85 | 0.42 | 4% | -0.97 | 2.95 | 10/10 |
| 4 | 0.8 | 142 | 0.71 | 38% | -0.53 | 1.77 | 10/10 |
| 4 | 1.3 | 37 | 0.19 | 0% | -1.53 | 5.78 | 8/10 |
| 5 | 0.5 | 164 | 0.82 | 62% | -0.13 | 1.15 | 10/10 |
| 5 | 0.8 | **144** | **0.72** | 54% | **-0.32** | **1.65** | **10/10** |
| 5 | 1.3 | 31 | 0.16 | 0% | -1.90 | 4.89 | 8/10 |

### Windows

| window | scale | mean tokens | ratio | capped | damage | ppl x | probes |
|---|---|---|---|---|---|---|---|
| early (0-4) | 0.15 | 168 | 0.84 | 62% | -0.18 | 1.3 | 10/10 |
| early (0-4) | 0.3 | 45 | 0.22 | 0% | -1.42 | 10.5 | 9/10 |
| early (0-4) | 0.5 | 50 | 0.25 | 0% | -3.99 | 148 | 0/10 |
| early (0-4) | 0.8 | 200 | 1.00 | 100% | -5.00 | 690 | 0/10 |
| early (0-4) | 1.3 | 74 | 0.37 | 0% | -7.24 | 841 | 0/10 |
| middle (5-10) | 0.15 | 174 | 0.87 | 62% | -0.34 | 1.2 | 10/10 |
| middle (5-10) | 0.3 | 60 | 0.30 | 0% | -1.88 | 3.8 | 7/10 |
| middle (5-10) | 0.5 | 18 | 0.09 | 0% | -5.44 | 76 | 0/10 |
| middle (5-10) | 0.8 | 200 | 1.00 | 100% | -6.28 | 519 | 0/10 |
| middle (5-10) | 1.3 | 200 | 1.00 | 100% | -8.05 | 677 | 0/10 |
| late (11-15) | 0.15 | 194 | 0.97 | 79% | -0.18 | 1.2 | 10/10 |
| late (11-15) | 0.3 | 188 | 0.94 | 75% | -0.84 | 2.2 | 9/10 |
| late (11-15) | 0.5 | 166 | 0.83 | 54% | -2.29 | 7.0 | 3/10 |
| late (11-15) | 0.8 | 169 | 0.84 | 50% | -4.31 | 43 | 0/10 |
| late (11-15) | 1.3 | 200 | 1.00 | 100% | -6.16 | 392 | 0/10 |
| all (0-15) | 0.15 | 94 | 0.47 | 0% | -1.64 | 4.6 | 8/10 |
| all (0-15) | 0.3 | 117 | 0.59 | 0% | -5.72 | 402 | 0/10 |
| all (0-15) | 0.5 | 200 | 1.00 | 100% | -7.28 | 1504 | 0/10 |
| all (0-15) | 0.8 | 200 | 1.00 | 100% | -8.86 | 3276 | 0/10 |
| all (0-15) | 1.3 | 200 | 1.00 | 100% | -8.62 | 6105 | 0/10 |

At equal damage the windows rank early > middle > late, and all three are
beaten by one well-chosen layer. Interpolated to a mean answer log-probability
loss of 0.5:

| | early (0-4) | middle (5-10) | late (11-15) | layer 5 alone |
|---|---|---|---|---|
| length | 0.68 | 0.81 | 0.96 | **0.65** |
| perplexity | x3.7 | x1.5 | x1.7 | x2.0 |

The `all` window is not a stronger version of anything: at the smallest scale
in the sweep it has already lost 1.64 nats of answer log-probability and
multiplied perplexity by 4.6, because the same fraction of the residual is
being added sixteen times over.

### Length is not monotone in scale

Read the `capped` column on the broken cells. `middle` at 0.5 produces
18-token answers; at 0.8 and 1.3 it produces 200-token answers again, because
the model has stopped emitting an end-of-turn token and is repeating itself
into the cap. Length alone would score those cells as *less* concise than the
baseline, and only the damage columns say why. This is the practical reason
the sweep measures three things and not one.

### What it looks like

"Why do volcanoes erupt?", greedy, same prompt every time.

**Unsteered**, 200 tokens, stopped by the cap:

> Volcanoes erupt because of the movement and pressure of molten rock, known
> as magma, beneath the Earth's surface. Here's a breakdown of why they erupt:
> ### 1. **Magma Formation** - Magma forms when rocks in the Earth's mantle
> partially melt due to heat or pressure changes. - This magma is less dense
> than the surrounding solid rock, so it rises toward the surface. ### 2.
> **Pressure Build-Up** - As magma rises throug…

**Layer 5, scale 0.8**, 55 tokens, stopped by the model:

> Volcanoes erupt because magma from beneath the Earth's surface rises to the
> surface. This occurs when pressure builds up in a magma chamber due to the
> accumulation of gases and/or an increase in temperature, causing the magma
> to break through a vent or fissure.

**Layer 5, scale 1.3**, 18 tokens — past the point where it is still an
answer to the question:

> The answer is: A volcano is a natural formation that forms when magma
> erupts.

**Middle window, scale 0.3**, 31 tokens — short, and quietly wrong in the
second sentence:

> A volcano erupts when magma is released from beneath the Earth's surface.
> This happens when magma is pushed up by pressure from a volcanic eruption.

The headings and the bulleted structure are the first thing to go, well
before the sentences degrade. That is the largest part of where the tokens
were.


## Two controls

**Is it the direction, or is it any nudge that size?** The same sweep with a
gaussian vector of exactly the same per-layer length, seed 20260914:

| length at answer damage | layer 5 | middle (5-10) | layer 8 |
|---|---|---|---|
| conciseness vector, -0.3 | **0.73** | — | 0.95 |
| random vector, -0.3 | 0.95 | 0.97 | 0.96 |
| conciseness vector, -0.5 | **0.65** | **0.81** | 0.91 |
| random vector, -0.5 | 0.96 | 0.97 | 0.94 |

(The middle window's gentlest scale already costs 0.34, so there is no
-0.3 cell to interpolate to.)

Noise of the same size does not shorten anything. It damages: the random
vector at layer 5, scale 1.3, leaves the answers at 98% of baseline length
while multiplying the neutral perplexity by 7.25. Whatever the conciseness
vector is doing, it is not "perturbation makes the model stop early".

**Does the pooling choice matter?** The same 100 pairs pooled at the last
token instead of over the whole prompt give a noticeably different vector —
cosine similarity with the mean-pooled one is 0.07 and 0.11 at layers 0 and 1
and only 0.42 to 0.63 at every other layer — and it is *better* where the two
were compared:

| at answer damage -0.5 | mean-pooled | last-pooled |
|---|---|---|
| layer 8 | 0.91 | 0.81 |
| middle (5-10) | 0.81 | 0.79 |

The depth profile was not re-run for it, so the choice of `--pool mean` for
the main sweep was defensible but is not the best available; a study that
cared about the strongest possible vector rather than about depth would sweep
the pooling too.

## The middle-layer hypothesis

**Not supported as stated, on this model.** The competent band is layers 2-5
of 16, which straddles the boundary between the first and second third, and
the best single layer is 5. The rest of the middle third — layers 6 to 10 — is
distinctly worse than layers 2 to 5, and as a *window*, early (0-4) dominates
middle (5-10) at every matched damage in the sweep.

The half of the folklore that does survive is the half about the top of the
stack. Layers 11-15 are useless for this: individually they give back 1-6% of
the length at a damage that buys layer 5 a third of it, and the `late` window
at a scale strong enough to matter (0.5) has already dropped the factual
probes to 3/10 while the answers are still 83% of baseline length. Whatever
decides how long an answer will be, it is decided before the last third.

Concretely, the setting this study would ship on LFM2.5-1.2B:

    --steer l05.pnv --steer-scale 0.8

which is a 28% shorter answer (144 tokens against 199.7, and 46% of answers
stopped by the model rather than by the cap, against 8%), for 0.32 nats of
mean answer log-probability, 1.65x the perplexity on neutral prose, and no
loss at all on the factual probes. Pushed to layer 3 at scale 1.3 the answers
come down to 85 tokens — 42% of baseline — still with 10/10 probes, at 2.95x
perplexity; that is the most conciseness available from this vector with the
factual floor intact.

## Caveats

- **One model, one direction.** LFM2.5-1.2B has 16 layers, of which ten are
  short-convolution rather than attention. "Layer 5 of 16" is not a depth
  fraction to carry to a 32-layer model, and conciseness is one behaviour.
  The finding here is about where *this* direction lives in *this* stack; the
  method is what transfers.
- **Greedy, n = 24.** One sample per prompt at temperature 0, 24 prompts. The
  differences between neighbouring layers in the trough (0.73 against 0.72 at
  layer 4 against layer 3) are well inside what 24 prompts can resolve; the
  difference between the trough and layers 11-15 is not.
- **The cap censors the length.** 92% of unsteered answers hit `-n 200`, so
  the unsteered mean is a lower bound and every ratio is conservative. The
  `capped` column is the honest version of the same measurement.
- **Damage is measured two ways because neither is enough.** The answer
  log-probability under the unsteered model punishes an answer the base model
  would not have written, but a *shorter* answer is by construction less
  likely under a verbose model, so some of that loss is the intended effect
  and not damage. The fixed-text perplexity has no such confound but is blind
  to whether the answer is still on topic. They are reported side by side and
  neither is a summary of the other.
- **Probes are containment.** Ten questions, case-folded substring match. That
  catches "the model stopped saying anything" and does not catch "the model
  said the right word inside a wrong sentence".
- **The scale grid is coarse.** Five scales, and a window and a single layer
  need different ranges; the equal-damage interpolation between two scales is
  linear and is doing real work in the depth profile.

## Reproducing it

The engine and the server ran on an M4 Pro (`neon-dp`, 12 threads, about
100 tokens a second of decode on this model); the Python side ran on the x86
host and drove the server over an ssh port-forward. Nothing about the study
needs two machines — point `--server` at a local one and drop `--push`.

```sh
# 1. the model, and a server that can take a vector per request. This .pnf
#    is repacked from the official LFM2.5-1.2B-Instruct-QAD-Q4_0 GGUF, so
#    its q4 values are the ones the vendor's own quantizer chose.
pinfer-tools convert LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf models/lfm2.5-1.2b-qad.pnf
./pinfer serve models/lfm2.5-1.2b-qad.pnf -p 8111 -c 4096

# 2. the all-layers vector, on the .pnf's own weights, normalised by the
#    residual length at each hook point (about 25 minutes on four threads)
pinfer-tools steer models/lfm2.5-1.2b-qad.pnf \
    --pairs docs/steering/concise_pairs.json \
    --pool mean --norm residual \
    -o vec/concise-mean.pnv --report vec/concise-mean.json

# 3. the sweep: 16 single layers + 4 windows, 5 scales, 24 questions,
#    10 probes and one fixed text per cell. One CSV, one PNG.
pinfer-tools steer-sweep models/lfm2.5-1.2b-qad.pnf \
    --server http://127.0.0.1:8111 \
    --from-pnv vec/concise-mean.pnv \
    --prompts docs/steering/heldout_prompts.json \
    --probes  docs/steering/factual_probes.json \
    --neutral docs/steering/neutral.txt \
    --scales 0.15,0.3,0.5,0.8,1.3 \
    --vec-dir vec/sliced \
    --out docs/steering/sweep.csv \
    --plot docs/steering/steering.png \
    --answers answers.jsonl --max-tokens 200
```

Add `--push mac:/tmp/steer/vec/ --server-vec-dir /tmp/steer/vec` when the
server is on another machine: the `steer` field is a path in the server's own
filesystem. `pinfer-tools steer-sweep model.pnf --from-csv sweep.csv --plot
p.png` redraws the figure from a finished CSV without re-running anything.

The two controls are the same command over a different master vector and a
subset of the sliced ones — `--layers l05,middle` and, for the random one, a
`.pnv` whose entries are gaussian noise scaled to the conciseness vector's
per-layer length. They are `docs/steering/sweep-control-random.csv` and
`docs/steering/sweep-pool-last.csv`; the second is `--pool last` at step 2.

And to use the result:

```sh
./pinfer models/lfm2.5-1.2b-qad.pnf --steer vec/sliced/l05.pnv \
    --steer-scale 0.8 "Why do volcanoes erupt?"
```
