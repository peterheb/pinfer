# A spoken-command parser for a Pi

LFM2.5-350M with a LoRA adapter turns "blink the red led three times" into
JSON a script can run. JSON mode guarantees the shape — the answer is always
one JSON value — and the adapter supplies the content: the right device, the
right action, the right number. The base model gets 12 of 210 right; the
adapter, 13 MB beside a 235 MB model file, gets 87% of hand-written commands.

Parts: an LED and a 330 Ω resistor on GPIO 17, or nothing at all — with no
`gpiozero` the demo prints each step instead of driving a pin.

## Running it

In this directory — this block is only needed to rebuild the adapter that is
already here:

```sh
python3 gen_data.py                            # train.jsonl, val.jsonl
pinfer-tools export-hf ../../models/lfm2.5-350m.pnf hf/ \
    --ref ~/pinfer-models/dl/LFM2.5-350M       # train the weights you serve
python3 train.py --hf-dir hf/ --model ../../models/lfm2.5-350m.pnf  # 33 s on a GPU
pinfer-tools export-lora ../../models/lfm2.5-350m.pnf adapter/ -o intent-lfm2.5-350m.pna
```

`export-hf` is the step that matters: the served file is a repack of Liquid's
QAD-Q4_0, so the adapter is trained against the dequantized weights the engine
actually multiplies rather than against the bf16 checkpoint they came from.

The whole block took 39 s on an RTX 5090 on 2026-10-02 (`export-hf` 2 s, three
epochs 33 s, `export-lora` under one), and that is how the adapter here was
made. Two things to know before you rerun it. Training on a GPU is not
bit-reproducible even at a fixed seed: three runs of this block gave 81.3%,
78.7% and 72.0% of `val` and 52, 53 and 54 of `wild`, so your number will land
near the table's rather than on it. And an adapter belongs to one base file,
not to a model: the `.pna` records the digest of the `.pnf` it was exported
against and the engine refuses any other, so if you reconvert or repack the
base, run `export-lora` again from `adapter/` (or the whole block, if
`adapter/` is gone). `make check` loads both adapters here onto their bases and
fails when one is stranded.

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
sequence as a Colab, from `git clone` to the accuracy number, on SmolLM2-360M.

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
| base LFM2.5-350M (`q4_0`) | 6.7% | 3.3% |
| with `intent-lfm2.5-350m.pna` | **81.3%** | **86.7%** |
| base SmolLM2-360M (`q8_0`) | 0.0% | 0.0% |
| with `intent-smollm2-360m.pna` | 72.0% | 83.3% |

Measured on a Pi 5 (4 GB, gcc 12.2) on 2026-10-02, on the engine at
`6d73e74`, through `pinfer serve` exactly as above.

Both adapters are here, trained by the same script on the same data at the
same rank. LFM2.5-350M is ahead on both files, by less than it was: three
retrains of each adapter put LFM2.5-350M at 52-54 of `wild` against
SmolLM2-360M's 50-51, and at 72.0-81.3% of `val` (mean 77.3%) against
72.0-73.3% (mean 72.4%). The `wild` lead held in all nine pairings; the `val`
lead is real on average but no larger than LFM2.5's own run-to-run spread.
LFM2.5-350M is also the smaller file, 235 MB against 387, and with its adapter
on decodes at 47.4 tok/s against 28.5 on the same Pi 5 (the server's own
`decode` lines over 60 commands at `--draft 0`), 66% faster. It is the one the
commands above serve. The SmolLM2 row stays because a second base model is the
only way to show that the number belongs to the model rather than to the
recipe.

The table moved since it was first written because both bases did, and the
adapters with them:

- **SmolLM2-360M** became a `q8_0` build from bf16 on 2026-09-16, replacing a
  `q4_1` one. Its adapter's LoRA weights were kept, so the `.pna` here is the
  same 17.8 MB of `A` and `B`, byte for byte, re-exported against the new file
  with only the 32-byte base digest changed. 62.7% → 72.0% of `val` and
  73.3% → 83.3% of `wild` is therefore the base's quantization and nothing
  else: the adapter was trained against the bf16 checkpoint, and a `q8_0`
  file is closer to that than a `q4_1` was.
- **LFM2.5-350M** became a `--type q4_0` repack of the same QAD-Q4_0 GGUF on
  2026-09-17, replacing a `q4_1` one. Its LoRA weights had not been kept, so
  the adapter was retrained from the block above against the new file. The
  old adapter on its old base still scores 79.3% of `val` and 54 of 60 of
  `wild` on the same Pi 5 the same day (the old table's 55 was an older
  tree), against the retrain's 81.3% and 52. Both differences are inside the
  retrain spread above, so this does not say the repack cost or bought
  anything. The base model alone, the same day, scores 8.0% of `val` on the
  old file and 6.7% on the new (12 rows and 10), and 2 of 60 of `wild` on both.

`val.jsonl` comes from the generator but is the hard half of it: whole
paraphrase templates and whole device-action pairs are held out of training,
so no validation row is phrasing the model has seen. `wild.jsonl` is 60
commands typed by hand in nobody's template, and is the number to believe.
Neither base model is a rounding error: both answer in fluent JSON with keys they
invented, and LFM2.5-350M's 12 correct rows out of 210 are the ones short
enough to guess.

Three engine notes, all measured on the same Pi 5 on 2026-10-02.

The server's default repeat penalty of 1.05 is wrong for a schema that repeats
`"action"` on every step, and `check.py` and `run.py` send 1.0 instead. On the
first SmolLM2-360M adapter that was worth three rows of `wild` (41 of 60 became
44); on today's LFM2.5-350M adapter it moves none, the same 52 right and the
same eight wrong at 1.05 as at 1.0. The reason holds, so 1.0 stays.

Prompt-lookup drafting moves none of the 60: `wild.jsonl` gives the same
answers at the default and at `--draft 0`, run twice each, 52 right on the
LFM2.5-350M adapter and 50 on the SmolLM2-360M one, with the same rows wrong
in all four runs of each. It could move one: a proposed chunk of four or more
is verified in one forward pass whose arithmetic rounds differently from the
single-token loop, and when the draft was always three tokens long one row of
60 moved on SmolLM2-360M's `q4_1` base (73.3% at the default, 71.7% at
`--draft 0`). Since the draft is as long as the match, a chunk of two or three
runs the decode kernel itself. Repeating a run at one setting is
bit-identical.

The system prompt is 135 tokens and never changes. On SmolLM2-360M the server
prefills it once: `prefix 135 of 144 tokens, prefill 9` is one request of many,
and 598 of the 600 requests in its run reused at least those 135 (the misses
are the first request and the first after switching to `--lora none`, which
invalidates every cached position). On LFM2.5-350M it reuses none: all 600
requests logged `prefix 0`, and prefill averaged 459 ms a request against
SmolLM2's 108. Ten of LFM2.5-350M's sixteen layers are a short convolution
whose state cannot be rewound by moving a position, so the server returns to a
snapshot instead, and it takes that snapshot at the end of the previous
request's user turn, which is where a chat's next turn picks up. A new command
under the same system prompt diverges before that point and starts over. On
this workload that re-prefill eats LFM2.5's decode lead: a pass over `wild`
takes 59.5-59.8 s against SmolLM2's 56.7-57.9.
