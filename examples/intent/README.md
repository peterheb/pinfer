# A spoken-command parser for a Pi

SmolLM2-360M with a LoRA adapter turns "blink the red led three times" into
JSON a script can run. JSON mode guarantees the shape — the answer is always
one JSON value — and the adapter supplies the content: the right device, the
right action, the right number. The base model gets 0 of 210 right; the
adapter, 18 MB beside a 250 MB model file, gets 73% of hand-written commands.

Parts: an LED and a 330 Ω resistor on GPIO 17, or nothing at all — with no
`gpiozero` the demo prints each step instead of driving a pin.

## Running it

In this directory — the first two are only needed to rebuild the adapter that
is already here:

```sh
python3 gen_data.py                                   # train.jsonl, val.jsonl
python3 train.py --hf-dir ~/dl/SmolLM2-360M-Instruct  # 2 min on a GPU
pinfer-tools export-lora ../../models/smollm2-360m.pnf adapter/ -o intent-smollm2-360m.pna
```

From the tree's root, then back here:

```sh
./pinfer serve models/smollm2-360m.pnf -p 8800 --lora examples/intent/intent-smollm2-360m.pna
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
| base SmolLM2-360M | 0.0% | 0.0% |
| with `intent-smollm2-360m.pna` | 62.7% | **73.3%** |

`val.jsonl` comes from the generator but is the hard half of it: whole
paraphrase templates and whole device-action pairs are held out of training,
so no validation row is phrasing the model has seen. `wild.jsonl` is 60
commands typed by hand in nobody's template, and is the number to believe.
The base model's 0% is not a rounding: it answers in fluent JSON with keys it
invented.

Two engine notes, both measured here. The server's default repeat penalty of
1.05 is wrong for a schema that repeats `"action"` on every step, and
`check.py` and `run.py` send 1.0 instead — 41 of 60 becomes 44.
And prompt-lookup drafting moves one row of 60 either way (73.3% at the
default, 71.7% at `--draft 0`): the prompt is identical, but a proposed chunk
is verified in one forward pass whose arithmetic rounds differently from the
single-token loop, and these answers have near-ties in them. Repeating a run
at one setting is bit-identical.

The system prompt is 135 tokens and never changes, so the server prefills it
once: `prefix 135 of 160 tokens, prefill 25` on every request after the first,
616 of the 620 in the run above.
