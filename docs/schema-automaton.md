# A schema-derived automaton for `response_format: json_schema`

A brief, not a design. Everything below that is a number was measured; everything
that is a decision was argued for and is recorded with its reason, so that the
next session can disagree with the reason rather than rediscover it.

## What is missing

`core/serve.c` accepts `response_format: {"type": "json_schema", ...}`, turns on
the generic JSON constraint, and puts the schema into the prompt. It does not
enforce the schema. `strict: true` is accepted and not honoured, and the comment
at `response_format` says so. That is the one place the server knowingly
overclaims, and closing it is what this document is about.

Two llmprobe assertions are still red because of it
(`npx llmprobe@0.6.11 <host>/v1`):

    chat/completions: structured outputs (json_schema strict)   "age was undefined"
    chat/completions: marker strings inside constrained JSON     content was: "]}},"

Both are now *partial* successes rather than nonsense, which is worth
understanding before starting. The first returns the right object missing one
required key. The second returns the correct marker-shaped enum value —
`]}},` — as a bare JSON string instead of inside the required object. The model
is no longer confused about what is wanted; it is unconstrained about delivering
it.

## What already exists to build on

`core/jsonmode.c` is a byte automaton for generic JSON compiled into a mask.
Read its header first; the design notes there are load-bearing.

- **State** is `jm_state`: a `phase` (36 of them — `JP_VALUE`, `JP_KEY`,
  `JP_COLON`, `JP_AFTER`, the string, number and literal sub-states), a `depth`,
  and a `kinds` bitstack saying whether each open container is an object or an
  array.
- **A row** is a reachable (phase, context) pair, context being top / in-array /
  in-object. There are 88. The table is one bit per (row, token), built once per
  vocabulary because it depends on nothing else.
- **Two things are deliberately not in the row.** Depth, because a row carrying
  it would need 64 copies; it is checked against the live counter instead. And
  the kinds of the *enclosing* containers, because a token that closes a
  container and keeps going (`},`, `]}`) cannot be judged without the parent.
  Those tokens go on a short per-row `maybe` list and are re-run against the real
  stack each step — **1,577 entries across all 88 rows**, because a token that
  closes and *stops* needs nothing; its own bytes decided it.
- **The API** is `pn_json_mode_new/reset/mask/accept/done/bytes`. `mask()` writes
  `-INFINITY` over disallowed logits; `accept()` advances by the sampled token.
  `serve.c` caches one instance per server.

Cost today, Qwen3.5's 248,070-token vocabulary: **2.73 MB, 22.6 ms to build,
4.9 µs per step** (0.33% of a decode step on the smallest model, the worst case).

## The measurements that should shape the design

Run with a twelve-line instrumentation patch in `pn_json_mode_new` behind
`PN_JM_DENSITY=1` — popcount each row, print the totals. It was reverted; it is
worth re-adding when this work starts.

    88 states x 248,070 tokens = 21,830,160 bits
                          set  =  1,090,875   (5.0%)

      >50% of vocab legal:   4 rows   (all at 99% — the "inside a string" states)
      1-10%:                12 rows
      <1%:                  72 rows
      narrowest rows:        1 legal token   (rows 64, 65, 66)

**The table is 95% zeros, and 80 of 88 rows would be smaller as a sorted list.**
But the naive fix is worse, which is the non-obvious part:

    bitmask table : 2.73 MB
    sorted lists  : 4.36 MB    <- bigger

because the four near-full rows hold ~245,600 entries each. So the right shape is
**per-row representation chosen by measured density** — complement-list for the
near-full rows (2,482 illegal tokens instead of 245,588 legal ones), sorted list
for the sparse majority — which lands around **0.5 MB, roughly 5x smaller**. That
only starts to matter when tables are per-schema and several are resident on a
4 GB board, which is exactly what this feature introduces.

## Four constraints that are not negotiable

**1. Never impose key order.** JSON objects are unordered, so a fixed order is
the engine inventing a requirement the schema did not state. It also actively
degrades output: people write `{"reasoning": ..., "answer": ...}` so the model
thinks before it concludes, and forcing `answer` first removes the scratchpad.
More generally, forcing a low-probability token puts the model in a context it
considers unlikely and the damage propagates.

**2. Determinism is dynamic, not positional.** The win is not "key names are
literals, therefore forced". It is that determinism arrives once the model's own
choice is unambiguous. With `properties: {city, country, currency}`:

    {"      free: any of the three
    {"c     free: all three start with c
    {"ci    determined -> ty": can be forced
    {"cou   determined -> ntry": forced

The model picks; the automaton takes over after the prefix disambiguates. Same
for enums, for `":` after a complete key, for `,` while required keys are
outstanding, and for `}` once `additionalProperties: false` is satisfied.

**3. The seen-keys set belongs in live state, not in the row.** A row per subset
of properties is 2^N and hopeless. But this is the same shape of problem that
depth and enclosing-kinds already solve: row = (schema node, JSON phase), live
state = the bitset, and the handful of tokens whose legality turns on it go on
the `maybe` list. The seam exists; use it.

**4. Fully determined states should skip the forward pass, not get a cheaper
mask.** A row with one legal token does not need a 31 KB bitmask to say so. Emit
the token, advance, move on. On a Pi at ~21 tok/s that is ~47 ms saved against
4.9 µs of mask walk. This is where the real win lives, and it is why a schema
automaton can end up *faster* than unconstrained generation rather than slower.

## Scope for a first version

Support: `type` (object/array/string/number/integer/boolean/null), `properties`,
`required`, `additionalProperties: false`, `enum`, `items`, `minItems`/`maxItems`.

Defer: `pattern` (wants a regex→DFA), `anyOf`/`oneOf` (wants determinisation),
`$ref` and recursion (unbounded states), `format`.

**Reject an unsupported keyword with a 400 rather than ignoring it.** Silently
honouring half a schema is the same failure class as the `n > 1` silent no-op and
the dropped content-parts array that this server was just fixed for. If the
engine cannot promise it, it says so.

Cache tables on a hash of the normalised schema, LRU with a byte ceiling, using
the `pn_json_mode_bytes()` accounting that already exists. Two or three resident
on a 4 GB board.

## Measure these before writing the compiler

1. **How much determinism is actually there.** Take a few realistic schemas —
   llmprobe's, plus a couple of real tool schemas from `docs/` or a model card —
   and count states, and *what fraction of emitted tokens are forced*. If a
   typical schema is 40 states rather than 500, the naive full table is 1.2 MB
   and the density work is a nice-to-have rather than load-bearing. That changes
   what gets built first.

2. **Whether constraining hurts the content.** This is the real risk and it is
   not hypothetical. Constrained decoding can produce perfect form and worse
   substance, because every place the mask bites is a place the model was pushed
   off-distribution. The reason OpenAI's structured outputs works well is that
   their models were *trained* on schema-following, so the grammar is a safety
   net over a distribution that already complies; a 0.8B model has no such
   training and the mask does far more work. `tests/jsoncheck` already generates
   at temperature 1.0 and validates, and `pinfer ppl --dump-nll` exists for
   paired comparisons, so "same prompt, constrained vs unconstrained, is the
   content worse" is answerable with tooling already in the tree.

   **Keep the schema in the prompt regardless.** It is what took an eight-seed
   sample from 0/8 to 7/8 matching the schema exactly, with no automaton at all.
   The mask and the prompt are complements, not alternatives.

## What the automaton will and will not fix

From the one failure in that eight-seed sample:

    {"name":"Elias\",\"age\":28} {"\n}

The model, inside the `name` string, emitted an *escaped* quote instead of
closing it, then wrote the rest of the object inside that string. **An automaton
does not prevent this** — `\"` is legal inside any JSON string and would still be
legal under this schema, since a name may contain a quote. What it fixes is the
step after: `age` is required, so once the string closes, `,"age":` is forced and
`}` is simply unreachable. Worth keeping in mind so the first version is not
judged on the wrong thing.

## Done looks like

Both llmprobe structured-output assertions green with `strict: true` honoured,
the overclaiming comment in `serve.c` deleted, `tests/jsoncheck` extended with
schema cases, and a measured statement of what constraining costs in content
quality — not just in tokens per second.

## What was built (2026-10-08)

Recorded beside the brief rather than over it, so the reasons above stay
readable against what the tree does now.

- **Not a table per schema, a walker behind the generic table.** The walker
  (`core/jsonmode.c`, the schema section) is a stack of frames over the
  schema's nodes, fed bytes. The generic table still throws out everything
  that is not JSON; the walker is asked only about the tokens left whose first
  byte it would take, and inside a string the schema leaves free a plain token
  is not asked at all. There is nothing to build per request and nothing to
  cache, so the density work and the LRU above are not needed.
- Constraints 1-3 hold: key order is the model's, a key or enum value is
  forced only once its prefix leaves one candidate (a sorted range for an
  enum, a bitset of keys still matching), and the seen-keys set is live state.
  Constraint 4 - skipping the forward pass for a forced token - is not built.
- **Unsupported keywords are a 400 only under `strict: true`.** `strict` is the
  promise that lets a client skip validating; without it the server enforces
  what it can and logs the first keyword it held to plain JSON.
- The content-quality measurement under "Measure these" was not made.
- What the marker assertion actually exposed was more than the enum: on
  Qwen3.5 `<think>`, `</think>` and `<tool_call>` are added tokens the file
  calls ordinary, so the generic mask allowed them, and a `<think>` inside the
  string would have reopened the reasoning block. The mask now refuses every
  added token, a token drawn under the mask is never read as a marker, and
  stop strings are not looked for in a constrained answer.

## Reasoning before the JSON (2026-10-09)

Refusing every added token closed a door the reasoning used. Where the
generation prompt opens the block (Qwen3.5, Granite 4.2, LFM2.5-thinking,
K2) the mask is off from the first token and back on at the close marker,
so those models reasoned under JSON mode as before. Where the model opens
the block itself (Gemma 4's `<|channel>`, SmolLM3's and MiMo's `<think>`)
the open marker is an added token, the mask refused it, and
`reasoning_effort` meant nothing: on Gemma 4 E2B a JSON request with
thinking on came back byte-identical to one with it off.

- **One exception in the mask, from the chat table.** `core/generate.c`
  lets the template's open marker (`pn_think_spec.open`, one token in
  every family here) through the mask while no byte of the value has been
  accepted (`pn_json_mode_started`) and no block has opened in this
  generation. Drawing it opens the block, the reasoning runs unconstrained,
  and the mask returns at the close. A token the mask admitted is still
  data, and a closed block cannot reopen, so marker text inside the value
  stays data as before.
- **A budget that runs out closes the block and the JSON follows**, the
  same forced close as without JSON mode.
- **Under a token cap the reasoning gets half.** Allowing the block exposed
  the cap: llmprobe 0.6.16 asks for JSON at `max_tokens` 128 (256 for the
  markers) with `reasoning_effort: medium`, whose budget is 384, and gives
  Gemma 4 no headroom because it does not think unasked. The block ran to
  the cap and the content was empty: JSON mode, json_schema strict and the
  marker test all failed. Under JSON mode the reasoning and its closing
  text now get at most half the cap; the probe's JSON requests then think
  40 and 104 tokens, are cut, and answer.
