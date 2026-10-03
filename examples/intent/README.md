# A spoken-command parser for a Pi

LFM2.5-350M with a LoRA adapter turns "blink the red led three times" into
JSON a script can run. JSON mode guarantees the shape — the answer is always
one JSON value — and the adapter supplies the content: the right device, the
right action, the right number. The base model gets 11 of 210 right; the
adapter, 13 MB beside a 253 MB model file, gets 92% of hand-written commands.

Parts: an LED and a 330 Ω resistor on GPIO 17, or nothing at all — with no
`gpiozero` the demo prints each step instead of driving a pin.

## Running it

In this directory — the first two are only needed to rebuild the adapter that
is already here:

```sh
python3 gen_data.py                            # train.jsonl, val.jsonl
pinfer-tools export-hf ../../models/lfm2.5-350m.pnf hf/ \
    --ref ~/pinfer-models/dl/LFM2.5-350M       # train the weights you serve
python3 train.py --hf-dir hf/ --model ../../models/lfm2.5-350m.pnf  # 2 min on a GPU
pinfer-tools export-lora ../../models/lfm2.5-350m.pnf adapter/ -o intent-lfm2.5-350m.pna
```

`export-hf` is the step that matters: the served file is a repack of Liquid's
QAD-Q4_0, so the adapter is trained against the dequantized weights the engine
actually multiplies rather than against the bf16 checkpoint they came from.

From the tree's root, then back here:

```sh
./pinfer serve models/lfm2.5-350m.pnf -p 8800 --lora examples/intent/intent-lfm2.5-350m.pna
python3 run.py "turn on the fan for ten minutes"
python3 check.py --file wild.jsonl                # with the adapter
python3 check.py --file wild.jsonl --lora none    # the base model, for the 0
```

`--lora` on the server applies to every request that names no adapter; a
request's own `lora` field replaces it, so one server can answer for several
adapters. `run.py` needs only the standard library. `finetune.ipynb` is the whole
sequence as a Colab, from `git clone` to the accuracy number.

## The schema

`devices.json` holds the device list and the schema; `gen_data.py` builds the
system prompt from it, so the two cannot drift apart.

    led_red, led_green   led     pins 17, 27    on off toggle set blink
    fan, pump            relay   pins 22, 23    on off toggle blink
    buzzer               buzzer  pin  24        on off toggle blink
    temp, door           sensor  no pin         query

    {"steps": [{"action": "on", "device": "fan", "duration_s": 600}]}
    {"steps": [{"action": "set", "device": "led_red", "level": 25}]}
    {"steps": [{"action": "blink", "device": "buzzer", "count": 3, "interval_s": 2}]}
    {"steps": [{"action": "wait", "duration_s": 30}]}
    {"error": "unsupported"}

`level` is 0-100 and leds only, `count` is whole, `interval_s` and
`duration_s` are seconds. Any step may carry `duration_s`: do it, wait, undo
it. Anything not about these devices is the error object.

## What it scores

`check.py` posts each row in JSON mode at temperature 0 and counts a row only
if the whole step list matches — same steps, same order, same fields.

| | val.jsonl (150) | wild.jsonl (60) |
|---|---|---|
| base LFM2.5-350M | 6.0% | 3.3% |
| with `intent-lfm2.5-350m.pna` | **79.3%** | **91.7%** |
| base SmolLM2-360M | 0.0% | 0.0% |
| with `intent-smollm2-360m.pna` | 62.7% | 73.3% |

Both adapters are here, trained by the same script on the same data at the
same rank, so the gap is the base model and nothing else: **+16.6 points of
`val` and +18.4 of `wild` for a file 1% larger** that also decodes 17% faster
on a Pi 5. LFM2.5-350M is the one the commands above serve. The SmolLM2 row
stays because a second base model is the only way to show that the number
belongs to the model rather than to the recipe.

`val.jsonl` comes from the generator but is the hard half of it: whole
paraphrase templates and whole device-action pairs are held out of training,
so no validation row is phrasing the model has seen. `wild.jsonl` is 60
commands typed by hand in nobody's template, and is the number to believe.
Neither base model is a rounding error: both answer in fluent JSON with keys they
invented, and LFM2.5-350M's 11 correct rows out of 210 are the ones short
enough to guess.

Two engine notes, both measured here. The server's default repeat penalty of
1.05 is wrong for a schema that repeats `"action"` on every step, and
`check.py` and `run.py` send 1.0 instead — 41 of 60 becomes 44.
Prompt-lookup drafting moves none of the 60: with the LFM2.5-350M adapter,
`wild.jsonl` gives the same 54 answers right and the same six wrong at the
default and at `--draft 0`, run twice each on a Pi 5 (2026-10-02, against the
`q4_1` base the adapter was exported from; one row under the table's 55,
which an older tree measured). It could move one: a proposed chunk of four or
more is verified in one forward pass whose arithmetic rounds differently from
the single-token loop, and when the draft was always three tokens long one
row of 60 moved on SmolLM2-360M (73.3% at the default, 71.7% at
`--draft 0`). Since the draft is as long as the match, a chunk of two or three
runs the decode kernel itself. Repeating a run at one setting is
bit-identical.

The system prompt is 135 tokens and never changes, so the server prefills it
once: `prefix 135 of 160 tokens, prefill 25` on every request after the first,
616 of the 620 in the run above.
