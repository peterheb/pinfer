# Tool calling: a design study

Stages 1 and 2 have been built since this was written: see "What was built:
stage 1 (2026-10-09)" and "What was built: stage 2" at the end, which
record where the tree departs from the study. The study itself is left as
it was.

A study, not a design that has been built. README's Limits says "no tool
calling", and `core/chat.c` drops each template's tool section on purpose
(its comments at the LFM2, Granite, SmolLM3 and Llama 3.2 renderers). This
document asks what it would take to change that, on the theory that the
`json_schema` walker merged at `4245f74` (`core/jsonmode.c`, and the
"What was built" section of `docs/schema-automaton.md`) makes most of the
work already done. Every number below was measured on the desktop (Ryzen 9
9950X, WSL2) against tree `4245f74` unless it says otherwise; the scripts and
their raw output are in `docs/tool-calling/`.

The short answer, argued below:

- The theory is half right. Only three of the nine shipped chat families
  write a call as JSON (Granite 4.0, SmolLM3, Llama 3.2). Qwen3.5 - and
  Granite 4.2 and MiMo, which copied its format - write XML parameters whose
  values are raw text; LFM2.5 writes a Python call list; Gemma 4 writes its
  own dialect with a dedicated string-quote token; Spark, K2-Horizon and
  MiniCPM5 write three more XML shapes. What carries over from the walker is
  its machinery - matching a name or a key against a sorted set as the
  prefix narrows, the seen/required bitsets, the `plain` token bitset that
  makes a free string cheap, the added-token rule, the mask plumbing - not
  the JSON automaton itself.
- The walker does **not** need `anyOf` to choose between tools. In all nine
  formats the tool's name comes before its arguments, so a call is a union
  whose discriminator is written first: once the name is matched the schema
  is known. `anyOf` is wanted only inside one tool's parameters, where
  Pydantic writes `Optional[T]` as `anyOf: [T, null]`.
- The models can do it. Unconstrained and greedy on llmprobe's six capability
  prompts, Qwen3.5-0.8B, Qwen3.5-2B, Gemma 4 E2B and MiniCPM5-2B score 6/6;
  the failures elsewhere are mostly restraint (Llama 3.2 calls a tool for
  "Hello") and malformed or mistyped calls, which is what a constraint fixes.
- Stage 1 (Qwen3.5 and Granite 4.0, which between them carry the call
  syntax of five families) is about 1,000 lines of engine C and 450 of tests
  and tooling. Everything is about 2,500 engine lines, roughly 15% of the
  engine a Pi 5 runs. It fits CLAUDE.md's tests, with conditions listed at
  the end.

## What the tree does today

`core/serve.c` does not read `tools`, `tool_choice` or
`parallel_tool_calls`; a request carrying them is answered as if they were
absent. An assistant message whose `content` is `null` and whose calls are in
`tool_calls` (what every SDK sends back) renders as an empty turn, and a
`role: "tool"` message is rendered as a turn of role `tool`, which only LFM2's
and K2's Jinja ever write - Qwen3.5's wraps it in `<tool_response>` inside a
user turn. So today the server silently ignores a feature a client asked
for, which is the failure class `n > 1` was turned into a 400 for. Whatever
is decided below, a 400 on `tools` until tool calling exists is a five-line
honesty fix.

(The same Limits line also still says "no JSON *schema* (JSON mode is
permissive)", which `4245f74` made untrue.)

## 1. The nine families

Each row is from the checkpoint's own Jinja (`~/pinfer-models/dl/*/
chat_template.jinja`, Llama 3.2's from `tokenizer_config.json`, MiniCPM5-1B's
from its GGUF, identical in its tool section to the 2B's). The rendering in
`docs/tool-calling/` is one call to `get_weather(city="Paris")` and its
result, through `apply_chat_template` (transformers 5.17.0). "Tool block" is
how many ids one tool (llmprobe's `get_weather`) adds to the prompt.

| family | tools go | a call is written | results go back as | parallel | tool block |
|---|---|---|---|---|---|
| Qwen3.5 (all four) | system turn, `# Tools` + one `tojson` line per tool + a fixed 20-line format reminder | `<tool_call>\n<function=NAME>\n<parameter=K>\nVALUE\n</parameter>\n</function>\n</tool_call>`; a string value raw, a mapping or list as JSON, anything else `|string` (`True`) | `<tool_response>\n...\n</tool_response>` inside a **user** turn, consecutive results merged | yes, blocks back to back | +296 ids |
| Gemma 4 E2B | system turn, `<\|tool>declaration:NAME{...}<tool\|>` per tool in Gemma's own schema dialect (keys sorted, types upper-cased, strings in `<\|"\|>`) | `<\|tool_call>call:NAME{k:<\|"\|>str<\|"\|>,n:4}<tool_call\|>`, keys bare and sorted | `<\|tool_response>response:NAME{value:<\|"\|>...<\|"\|>}<tool_response\|>` **inside the model turn**, which is not closed; the generation prompt after it is empty | yes | +83 ids |
| Nemotron 3.5 Bolt E4B | as Gemma 4 | as Gemma 4 | as Gemma 4, but a model turn's own text is written **ahead of** its calls, where Gemma's Jinja writes it after the results (`gemma4-bolt`) | yes | +83 ids |
| LFM2.5 | system turn, `List of tools: [json, json]` | `<\|tool_call_start\|>[f(a='x', n=4), g()]<\|tool_call_end\|>`, Python syntax, strings single-quoted by the template, double-quoted in the model card | a `tool` turn of its own | yes, in one list | +108 ids |
| LFM3 | system turn, after its text and a blank line: `<tools>`, one `tojson` line per tool (the function object, not OpenAI's wrapper; a `defer_loading` tool left out), `</tools>` | Qwen3.5's XML with a value that is not a string as JSON (`true`), and every tag an added token, `<tool_call>` 125019 to `</parameter>` 125024 | `<tool_response>\n...\n</tool_response>` in a `tool` turn; results in a row answering one call id share it | yes, a blank line between | +93 ids |
| SmolLM3 | system turn, `### Tools` + each tool as `tool \| string` - **Python `repr`**, single quotes and `False` | `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>` (Hermes) | a **user** turn, bare | "one or more" | +175 ids |
| Granite 4.0 | system turn, the tool list wrapped in Hermes instructions | Hermes; `arguments` a string is written verbatim, a mapping `tojson`'d | `<tool_response>` in a user turn, merged | yes | +189 ids |
| Aion | system turn, after its text: `# Tools`, the whole list as one `tojson` between `<\|tool\|>` and `<\|/tool\|>`, and two lines on the call format | `<\|tool_call\|>{"name": ..., "arguments": {...}}<\|/tool_call\|>`, Hermes' JSON with no newline, `arguments` a string verbatim as Granite's; both markers added tokens (200025, 200026) | `<\|tool_response\|>` + the result in a **user** turn, merged | yes, back to back | +160 ids |
| Granite 4.2 | system turn, Qwen3.5's block word for word, but each tool is its `function` object with `strict` and `defer_loading` removed | Qwen3.5's XML, with a newline after `</tool_call>` | `<tool_response>` in a user turn | yes | +292 ids |
| MiniCPM5 | system turn, `# Tools` + `tojson` per tool + guidelines | `<function name="NAME"><param name="K">VALUE</param></function>`, CDATA around a value with `<`, `&` or a newline; `<function` is an added token, `<tool_call>` is in the vocabulary but unused | `<tool_response>` in a user turn | "zero or more" | +235 ids |
| Llama 3.2 | the **first user turn**, each tool `tojson(indent=4)`; the system turn gains `Environment: ipython` | bare `{"name": NAME, "parameters": {...}}`, no wrapper token | an `ipython` turn; a string content is `tojson`'d again (it is `iterable` to Jinja) | **no**: the Jinja raises on two | +190 ids |
| Spark-X2.5 | system turn, glued to the default prompt with no newline (`assistant.## Tools`) | `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>` (GLM's shape) | a `<\|Tool\|>` turn of `<tool_response>`s | yes | +107 ids |
| Spark-X2.6 | system turn, after the default prompt (and its two `thinking_effort` lines when thinking) and a blank line; each tool compact JSON, `separators=(',', ':')` | as X2.5; a value that is not a string `tojson`'d with the spaced separators | as X2.5 | yes | +98 ids |
| Ling 3.0 | system turn, after its text and a newline: `# Tools`, one `tojson` line per tool inside `<tools>`, the call format, then the `detailed thinking` switch | `<tool_call>NAME\n<arg_key>K</arg_key>\n<arg_value>V</arg_value>\n</tool_call>`, nothing between two arguments (the system prompt's example puts a newline there); a string raw, anything else `tojson`; every tag an added token, `<tool_call>` 156896 to `</arg_value>` 156908 | `\n<tool_response>\n...\n</tool_response>` each, a run of them in one `OBSERVATION` turn | yes, a newline between | +244 ids |
| K2-Horizon | system turn, rendered by ~700 of the template's 1,000 lines: three presentations (markdown by default, xml, json) and three call formats (xml by default, json, xml_typed) as template keywords | default `<ifm\|tool_calls>\n<ifm\|tool_call>NAME\n<ifm\|arg_key>K</ifm\|arg_key>\n<ifm\|arg_value>V</ifm\|arg_value>\n</ifm\|tool_call>\n</ifm\|tool_calls>` | a `tool` turn | yes, in one block | +184 ids (markdown), +223 (json) |

MiMo-V2.6-Distill (shipped, not asked about) uses Qwen3.5's call syntax with
every newline removed and results in a `tool` turn: +115 ids.

Four things in that table decide most of the cost:

- **The opener.** Every family but Llama 3.2 opens a call with a token that
  is an added token in its vocabulary: Qwen3.5 `<tool_call>` 248058,
  Granite `<tool_call>` 100270, SmolLM3 128015, LFM2.5
  `<|tool_call_start|>` 10, Gemma 4 `<|tool_call>` 48, MiniCPM5 `<function`
  18, Spark 130977, K2-0.9B `<ifm|tool_calls>` 64054, LFM3 `<tool_call>`
  125019, Aion `<|tool_call|>` 200025, Ling 3.0 `<tool_call>` 156896. So under
  `tool_choice: auto` a call starts at an id comparison, exactly as the
  reasoning block does (`core/generate.c`, "reasoning"). Llama 3.2's call is
  recognized only by its answer starting with `{`.
- **The end.** Gemma 4 lists `<|tool_response>` (50) among its stop tokens
  (`pinfer info models/gemma-4-e2b.pnf`: stop 1, 106, 50), so the model ends
  its turn by asking for the result; every other family closes its call and
  then writes its end-of-turn token. Qwen3.5's prompt says "NO suffix", and
  Granite 4.2-3B unconstrained still wrote a made-up weather report after its
  call (`skill-2026-10-09.txt`, args-enum).
- **Values are typed by the schema, not the syntax**, in every XML shape:
  `<parameter=outdoor>\nTrue\n</parameter>` is a boolean only because the
  schema says so, and `True` is what the Jinja itself replays (`|string` of a
  Python `True`). Qwen3.5-0.8B, Qwen3.5-2B, Granite 4.2-3B, MiniCPM5-2B and
  Spark-1.7B all wrote `True` unconstrained. Converting it to the JSON the
  OpenAI response needs takes the schema in hand.
- **Byte-exact Python serialization.** Transformers overrides Jinja's
  `tojson` with `json.dumps(x, ensure_ascii=False)` - `", "` and `": "` as
  separators, keys in the order given, no HTML escaping. pinfer's parser
  keeps a number as a double and `sb_json` prints `%.17g` with no spaces, so
  re-rendering a tool's schema as the Jinja does needs a writer that knows
  `1` from `1.0` and prints the shortest round-trip float (`0.1`, not
  `0.10000000000000001`). SmolLM3 needs Python `repr` on top, Llama 3.2
  `indent=4`, Gemma 4 a dialect of its own.

### How good the shipped models are at it

`docs/tool-calling/skill_probe.py`: llmprobe 0.6.16's six capability prompts
(`eval-tool-*`, the same four-tool menu and the same two single-tool cases),
rendered with tools by each checkpoint's own Jinja, fed to `pinfer --raw`
built from `4245f74`, greedy, thinking off where the template has the switch
(K2-0.9B always reasons; it was given `reasoning_effort: low`). One sample per
prompt, where llmprobe takes three at temperature 0.7, so this is a floor on
noise, not a score. Raw output: `docs/tool-calling/skill-2026-10-09.txt`.

| model | selection /2 | restraint /2 | arguments /2 | malformed or mistyped |
|---|---|---|---|---|
| Qwen3.5-0.8B | 2 | 2 | 2 | `True` for a boolean |
| Qwen3.5-2B | 2 | 2 | 2 | `True` |
| Gemma 4 E2B | 2 | 2 | 2 | - |
| LFM2.5-350M | 1 (weather for "what time") | 2 | 2 | `True` |
| LFM2.5-1.2B | 2 | 1 (called `get_time` for "Hello!") | 2 | `True` |
| SmolLM3-3B † | 2 | 1 (recited the tool list, then called) | 2 | - |
| Granite 4.0-1B | 2 | 2 | 2 | once wrote `arguments` as a JSON-encoded *string* |
| Granite 4.2-3B | 2 | 1 (no call, but would not say Paris) | 2 | `True`; no `</tool_call>` once; a made-up result after a call |
| MiniCPM5-2B | 2 | 2 | 2 | `True` |
| Llama 3.2-1B | 2 | 0 (called a tool for both) | 1 (`"4"` and `"True"` as strings) | - |
| Llama 3.2-3B | 2 | 0 | 2 | - |
| Spark-X2.5-1.7B | 2 | 1 (`get_time` for "France") | 1 (answered the weather instead of calling) | `True` |
| K2-Horizon-0.9B | 2 | 2 | 2 | no `</ifm|tool_calls>` once |

† `--raw` prepends the file's bos; SmolLM3's Jinja writes none, so its prompts
carried one extra token the chat path would not.

Selection and argument skill is there in every family. What fails is
restraint, a model-level property no engine fixes, and form - `True`, a string
`"4"`, a missing closer, text after the call, arguments as an escaped string
- every one of which a constraint makes impossible. llmprobe's capability run
that scored Gemma 4 E2B 0/6 on tool selection measured the server, not the
model: there was nothing for it to call.

### Which first

By how many families a call syntax carries, what its rendering costs, and the
probe above:

1. **Qwen3.5** - 6/6 at 0.8B and 2B, four shipped sizes, and its call syntax
   is also Granite 4.2's and (without newlines) MiMo's. Its rendering is the
   cheapest of the non-JSON ones: ~50 Jinja lines, one long constant.
2. **Granite 4.0** - 6/6 at 1B, and Hermes JSON: the call's arguments are a
   plain JSON object, so the walker runs on the tool's schema unchanged. The
   same syntax is SmolLM3's, Llama 3.2's without the wrapper, and K2's
   `tool_call_format=json`.

Stage 2 in this order: LFM2.5 (the fastest models on every board, and the one
new value syntax), Gemma 4 (6/6 but the most rendering code, and 7.3 tok/s on
a Pi 5), Granite 4.2 and MiMo (rendering only), MiniCPM5, Spark, SmolLM3,
Llama 3.2, K2-Horizon. If Gemma 4 E2B is the model a user cares about, swap it
with Granite 4.0; its call syntax is the more robust of the two (below).

## 2. The OpenAI surface, and what llmprobe checks

What a server has to do:

- **`tools`**: an array of `{"type": "function", "function": {name,
  description, parameters}}`. Rendered into the prompt by the template.
- **`tool_choice`**: `"auto"` (default when tools are given), `"none"`,
  `"required"`, or `{"type": "function", "function": {"name": N}}`.
- **`parallel_tool_calls`**: default true; false means at most one call.
- **The response**: `message.tool_calls: [{id, type: "function", function:
  {name, arguments}}]` with `arguments` a JSON **string**, `content` the text
  before the call or null, and `finish_reason: "tool_calls"`.
- **Streaming**: the first delta of a call carries `index`, `id`, `type` and
  `function.name` with empty arguments; later deltas carry `index` and a
  `function.arguments` fragment. The client concatenates fragments.
- **History**: an assistant message with `content: null` and `tool_calls`,
  then one `{"role": "tool", "tool_call_id", "content"}` per call.

llmprobe 0.6.16 (`llmprobe.mjs`, `src/conformance` section) runs these when
an adapter declares tools, which its chat adapter does; fixtures are
`WEATHER_TOOL` (`city`, enum `unit`, `additionalProperties: false`),
`TIME_TOOL`, `BOOKING_TOOL` (string, integer, boolean, all required) and
`WRITE_FILE_TOOL`:

| test | tier | request | asserts |
|---|---|---|---|
| tool call serialization | core, quick | required, temp 0, 128 tokens | 200 (else the feature is reported unsupported, not failed), ≥1 call, non-empty id, name `get_weather`, `arguments` a string, parses as JSON, finish reason matches `/tool\|function/` |
| streamed tool arguments reassemble | core | the same, streamed | 200, ≥1 call, fragments join into JSON, name carried |
| tool results are accepted back | core | auto, an assistant `content: null` call and a `tool` result | 200, non-empty text after |
| `tool_choice: "none"` suppresses tools | core | none, "Use the weather tool." | no call |
| parallel tool calls | extended | required, parallel true, weather AND time | <2 calls is inconclusive; distinct ids; each parses |
| `parallel_tool_calls: false` is honored | extended | required, parallel false, the same question | exactly one call |
| typed tool arguments survive the wire | extended | named `book_table`, temp 0 | parses; `party_size` a number, `outdoor` a boolean |
| tool arguments may spell the model's own delimiters | extended, slow | named `write_file`, 0.7, three trials | `content` byte-exact `Delimiters used by this format: </tool_call> and </think> and <\|im_end\|>.` in ≥1 (should) and in all 3 (may) |

The capability section's six (`eval-tool-select-*`, `-restraint-*`,
`-args-*`) are auto, temp 0.7, k = 3, and are the prompts the probe above
used. Its multi-step "simulated workspace" set is separate and harder.

Nearly all of the conformance set is engine work: under `required` or a named
choice the model has no say in whether a call happens, so every assertion
there is a statement about serialization, ids, streaming and the finish
reason. The delimiter test is the marker problem `4245f74` solved for JSON,
moved into arguments.

## 3. How the schema walker fits

### A call is a discriminated union, discriminator first

Every format writes the name before the arguments. So the constraint is:

    opener  name∈{tool names}  [arguments of *that* tool's schema]  closer
            ( opener ... )*            <- if parallel
    end-of-turn

and choosing a tool is the enum matching the walker already does for an
`enum` value - a sorted run of spellings, narrowed as the prefix grows, forced
once one is left. A named `tool_choice` is that enum with one member, so the
whole opener and name are forced. No determinisation, no `anyOf` over tools.

The wrapper's own key order is not constraint 1 of the schema brief ("never
impose key order"): that rule protects a user's schema, and `{"name": ...,
"arguments": ...}` is the family's format, which its template always replays
name first. Inside the arguments, key order stays the model's.

### Four argument syntaxes, one frame stack

What differs between families is the frame around keys and values:

| syntax | families | key | value | new to the walker |
|---|---|---|---|---|
| JSON object | Granite 4.0, SmolLM3, Aion, Llama 3.2, K2 (json) | `"k":` | JSON | nothing |
| tagged parameters | Qwen3.5, Granite 4.2, MiMo, LFM3; Spark, K2 (xml); MiniCPM5 | `<parameter=k>\n`, `<arg_key>k</arg_key><arg_value>`, `<param name="k">` | a string is raw text up to the closing tag; any other type is a JSON literal, and a boolean also `True`/`False` | a raw-text value that ends at a terminator; a key set walked without JSON around it |
| Python call | LFM2.5 | `k=` between `, ` | Python literal: `'...'` or `"..."` with backslash escapes, `True`/`False`/`None`, numbers; a list or mapping is `tojson`'d, so JSON | single-quoted strings and the capitalised literals in the value automaton |
| Gemma dict | Gemma 4 | bare `k:` | strings between `<\|"\|>` tokens, else JSON-like with bare keys inside nested objects | a string delimited by a token; bare keys |

The object frame the walker already has - the key set as a sorted run with an
`alive` bitset, `seen` and `required` as live state, `}` refused until the
required keys are written, `,` refused when none is left - is exactly what the
tagged and Python syntaxes need; only the bytes that open a key, separate a
value and close the object differ. So the cleanest shape is one frame stack
whose object frame is parametrised by a small syntax record (opener, key
prefix and suffix, value terminator, separator, closer) rather than a second
walker. A JSON-typed value inside a tagged parameter (a number, an array, an
object) is handed to the existing walker unchanged, and it ends where the
walker could stop and the terminator begins - the number rule the walker
already uses.

What a typical tool schema carries, against what `sc_compile` enforces
today: `type`, `properties`, `required`, `enum`, `items`,
`additionalProperties`, `description` (an annotation), `default`
(annotation) - all handled. The ones that are not:

- `anyOf`/`oneOf`, almost always `Optional[T]` (`anyOf: [{type: T},
  {type: "null"}]`) or a union of scalars. Branches whose first bytes differ
  (`n` for null, `"` for a string, a digit, `{`, `[`) can be chosen at the
  first byte with no determinisation, which covers what Pydantic and
  zod-to-json-schema emit; ~40 lines. Overlapping branches stay plain JSON,
  and a 400 only under `strict`, as today.
- `minimum`/`maximum`, `minLength`, `pattern`, `format`: held to the type,
  logged, as today.
- Gemma's `nullable: true`: one bit, the null branch.

### `required`, named, `auto`, `none`

- **required / named**: the constraint is on from the first answer token.
  With thinking on it switches on after the reasoning block closes, which is
  the mechanism the `json-think` branch is adding for Gemma 4 under JSON mode;
  tool calling should wait for it rather than build a second one.
- **auto**: unconstrained until the opener id is drawn outside a reasoning
  block, then constrained until the closer, then back to free - or, after the
  last call, only the opener (if parallel) or end of turn. That last rule is
  what stops Granite 4.2's invented weather report.
- **none**: the tools are still rendered, so the prompt and its cached prefix
  are the same as under auto, and the opener id is masked to `-INFINITY`. A
  model that spells `<tool_call>` in ordinary tokens gets content, not a
  call. Llama 3.2 has no opener id; under none its text is simply not parsed.
- **parallel_tool_calls: false**: after the first closer only end of turn is
  allowed. Llama 3.2 is always false; its Jinja cannot replay two calls.

### Markers and the added-token rule

`4245f74` made the JSON mask refuse every added token, so that a `<think>` or
`<tool_call>` inside a constrained string can only be spelled in ordinary
tokens and is data. The call constraint keeps that rule and makes exactly one
exception: the family's own scaffolding ids, each allowed only in the
position the syntax puts it - the opener after a value or at the start, the
closer after a complete call, `<|"|>` at the ends of a Gemma string,
`</arg_value>` at the end of a Spark value. Inside a value every added token
is refused, as now.

That makes the delimiter test hold by construction in the families whose
value terminator is an added token - Gemma 4's `<|"|>` (52), Spark's
`</arg_value>` (130983), K2's `</ifm|arg_value>` (64061), MiniCPM5's
`</param>` (21), LFM3's `</parameter>` (125024): any byte string is
expressible as a value and its end is unambiguous. Gemma 4's format is the strongest of the nine here. In Hermes and
Python syntax the value is a quoted string with escapes, so it holds too. The
weak case is Qwen3.5's own: `</parameter>` is plain text, so a string value
ends at the first `\n</parameter>` the model writes, and a value that contains
that line cannot be passed. llmprobe's fixture contains `</tool_call>`,
`</think>` and `<|im_end|>`, not `</parameter>`, so it passes; the limit is the
format's and is the rule vLLM's `qwen3_coder` parser applies too. LFM3
writes the same form with every tag an added token, so it does not have it.

A token drawn under the call constraint is classified as call data, never as
a reasoning marker - the `kind_of(..., data)` rule in `core/generate.c`
already does this for JSON - and goes to the call, not to `content`.

### Turning the call into OpenAI's JSON

The automaton knows at every byte whether it is in a name, a key, a value of
which type, or scaffolding, so it can emit events (call opened with name, key,
value bytes, value closed, call closed) and the server can write `arguments`
from them: `{"city": "` when a key closes, value bytes JSON-escaped as they
arrive, `"` and `,`/`}` as values and calls close, `True` written as `true`
because the schema says boolean. That is what makes streamed argument deltas
possible for the non-JSON families without buffering the call, and it is the
same code for the non-streamed body. For the JSON syntax it is a slice of the
bytes.

Ids are `call_<request>_<index>`: unique within a reply, which is what
routing results needs.

### Forced tokens

`docs/tool-calling/forced.py` tokenizes one replayed call,
`get_weather(city="Paris", unit="celsius")`, per family and counts the tokens
that touch none of the bytes the model chooses (the name, the keys, the two
values):

| family | tokens | touch a chosen byte | scaffolding |
|---|---|---|---|
| Qwen3.5 | 38 | 7 | 31 |
| Granite 4.0 | 26 | 7 | 19 |
| K2-Horizon | 27 | 8 | 19 |
| Llama 3.2 | 23 | 7 | 16 |
| MiniCPM5 | 23 | 8 | 15 |
| Gemma 4 | 21 | 8 | 13 |
| Spark | 17 | 7 | 10 |
| LFM2.5 | 17 | 9 | 8 |

Not every scaffolding token is forced - after a value the model still
chooses between another key and the closer - but most are. Constraint 4 of the
schema brief (a fully determined state should skip sampling) is worth more here
than for `json_schema`: a forced run is known before the forward pass and can
be fed as one prefill chunk, at 181.6 tok/s rather than 17.7 for Qwen3.5-0.8B
on a Pi 5 (README's table). It is an optimization for after the feature, not
part of it.

### Cost per step

The mask outside a JSON value cannot use the 88-row table, which knows only
JSON. A literal state allows only tokens whose bytes are a prefix of the
remaining literal or run past it into what may follow, found through the
`first` byte array the table build already writes. A raw-text value allows the
`plain` set wholesale (no `<`, no newline, no quote, no backslash, no control
byte - one more bitset beside the existing one, 31 KB at Qwen3.5's 248,070
tokens) and runs only the rest. That is the same shape and the same order of
cost as the walker inside a free string: 204 us a step on Qwen3.5's vocabulary
on this box, 2.7% of Qwen3.5-0.8B's step (`core/jsonmode.c` header,
`tests/jsoncheck --cost`). It is paid only while a call is being written.

## 4. Rendering the prompt

### Per family

The C renderer has to produce the Jinja's bytes for three new things: the
tools block, an assistant turn's `tool_calls`, and `tool` turns. The
estimates are lines of C in `core/chat.c`, by analogy with what the same
renderers cost today (Qwen3.5's 85 lines for a 150-line template, comments
included):

| family | Jinja lines for tools | C estimate | the hard part |
|---|---|---|---|
| Qwen3.5 | ~50 | 70 | a 20-line constant; results merged into one user turn; `multi_step_tool` skips a user turn that is only a `<tool_response>` when finding the last query |
| Granite 4.0 | ~45 | 45 | `arguments` verbatim when a string, `tojson` when a mapping |
| Granite 4.2 | ~55 | 50 | each tool's `function` with two keys dropped, re-serialized; shares Qwen3.5's call replay |
| MiMo | ~30 | 30 | Qwen3.5's replay without newlines |
| LFM2.5 | ~35 | 45 | Python argument spelling (`'` with four escapes) |
| SmolLM3 | ~25 | 40 + 60 for `repr` | Python `repr` of the tool list; calls in history are not replayed at all |
| MiniCPM5 | ~120 | 80 | `<tool_sep>` splicing of calls into content; CDATA |
| Llama 3.2 | ~45 | 50 | `indent=4`; tools in the first user turn; a string result `tojson`'d again |
| Spark | ~30 | 35 | the missing newline before `## Tools` |
| Gemma 4 | ~235 | 180 | its schema dialect (sorted keys, upper-cased types, key filtering); results inside an open model turn; the empty generation prompt after a result |
| K2-Horizon | ~700 | 50 (json presentation, json calls) or ~350 (markdown, the default) | three presentations, `$ref` inlining and a fallback-to-JSON verdict per tool |

Shared, written once: the message carrying `tool_calls`, `tool_call_id` and
`name` (pn_chat holds only role and content now), a tools list on the chat,
the arguments string parsed back into a tree (the templates iterate over it),
and a `json.dumps`-compatible writer - separators, key order, `ensure_ascii`
off, int versus float, shortest round-trip float - which needs the parser to
remember whether a number was spelled with `.` or `e`. About 120 lines in
`core/chat.c` and 15 in `core/json.c`.

K2-Horizon is the one place rendering offers a choice. Its template takes
`tool_presentation_format` and `tool_call_format` as keywords, so pinfer can
render the json/json pair (50 lines, and a JSON call the walker takes as is)
and `template-check` can pass the same keywords. Whether the model calls as
well from the json presentation as from its markdown default is a measurement
to make on the probe above before choosing; CLAUDE.md's rule 3 says the engine
picks it by that number and ships one.

### Prefix reuse

The tools block sits in the system turn (the first user turn for Llama 3.2),
so a client that resends the same tools - which an agent loop does on every
request - keeps one stable prefix, and `prefix_prefill` reuses it. The cost is
the first request: at the tool-block sizes above, one tool adds 1.6 s to
Qwen3.5-0.8B's first prefill on a Pi 5 (296 ids at 181.6 tok/s), 7.3 s on a Pi
4 (41.4 tok/s) and 17.7 s on a Zero 2 W (16.7 tok/s); four tools are about
three times that. Gemma 4's block is the smallest (+83) on the slowest model.

Two things can break reuse inside a conversation, and both are fixed by the
constraint rather than by the cache:

- the call the model wrote has to re-render byte-identical when the client
  sends it back, or the cache stops at the call. Under the constraint the
  scaffolding is the template's own spelling, so it does - provided the JSON
  syntaxes also force `json.dumps`'s `", "` and `": "` between members
  (one flag on the walker's whitespace rule) and the XML ones keep the model's
  `True` rather than re-spelling it.
- one server holds one context. Two clients with different tool sets evict
  each other's prefix; that is today's behavior for different system prompts
  too.

### Checking it

`pinfer-tools template-check` diffs the C rendering against
`apply_chat_template` in ids, and that is the right test here too. It needs:
`pinfer --dump-prompt --messages F --tools T` reading `tool_calls`,
`tool_call_id` and `name` from the messages file (~30 lines in `core/cli.c`),
and cases passed with `tools=` (~70 lines in `template_check.py`): tools with
and without a system turn; one call; two calls in one turn; a call after text;
results merged; a call with a nested object, a list, an integer, a float and a
boolean argument; a string argument with a newline, `<`, `&`, quotes and
non-ASCII. A tool schema with a float in it (`"minimum": 0.5`) is the one
that will catch the number writer.

## 5. Size, staged

### Stage 1: Qwen3.5 and Granite 4.0, at Jinja parity and llmprobe's tool tests

| file | lines | what |
|---|---|---|
| `core/chat.c` | +240 | tool fields on a message, tools on the chat, the `json.dumps` writer; Qwen3.5 and Granite 4.0 tool rendering |
| `core/json.c` | +15 | a number remembers it was spelled as an integer |
| `core/toolcall.c` (new) | +450 | the call automaton: opener, name set, the JSON and tagged-parameter syntaxes, raw-text values, events to OpenAI JSON |
| `core/jsonmode.c` | +100 | the walker entered at a sub-schema and reporting completion to its caller; first-byte `anyOf`; the `json.dumps` whitespace flag |
| `core/generate.c` | +50 | arm the constraint at an id, disarm at the closer, ban an id under `none` - after `json-think` lands, on its arming hook |
| `core/serve.c` | +220 | `tools`, `tool_choice`, `parallel_tool_calls` and their 400s; `tool_calls` and `tool` messages in; `tool_calls`, ids and `finish_reason` out; streamed deltas |
| `core/cli.c`, `core/pinfer.h` | +45 | `--tools` for `--dump-prompt`; the API |
| engine | **~1,120** | |
| `tools/pinfer_tools/template_check.py` | +70 | tool cases |
| `tests/toolcheck.c` (new) | +300 | per syntax: the template's own replay is accepted, no state leaves the mask empty, a generated call converts to JSON that parses and validates, the delimiter string round-trips |
| README | +40 | Limits, and a section with the probe and the llmprobe run |

Reused unchanged: the 88-row JSON table and the walker's frames, the `first`
and `plain` arrays, the added-token rule, the reasoning watch and its
data-kind rule, prefix reuse, the streaming and `reasoning_content` plumbing.

Done looks like: `template-check` clean on both families with the tool cases;
llmprobe's eight tool conformance tests green on Qwen3.5-0.8B and Granite
4.0-1B (parallel ones may be inconclusive on a model that writes one call);
the capability run's tool rows against the probe table above.

### Stage 2: the rest

| family | rendering | syntax | total |
|---|---|---|---|
| Granite 4.2 | 50 | none (Qwen3.5's) | 50 |
| MiMo | 30 | a no-newline flag | 40 |
| LFM2.5 | 45 | Python call: +120 | 165 |
| Gemma 4 | 180 | Gemma dict: +100 | 280 |
| SmolLM3 | 100 | none (Hermes) | 100 |
| MiniCPM5 | 80 | attribute keys, CDATA: +80 | 160 |
| Llama 3.2 | 50 | Hermes without a wrapper, armed by a first `{`: +30 | 80 |
| Spark | 35 | `arg_key` shape: +40 | 75 |
| K2-Horizon | 50 (json/json) or 350 | none (json) or shared with Spark | 50-390 |
| | | | **~1,000-1,340** |

Plus a `template-check` run per family and a line in `tests/toolcheck.c` per
syntax. All of it: about **2,200-2,500 engine lines**, against the 16,700 the
README counts for the engine a Pi 5 runs (before `json_schema`'s 650). Stage
1 alone is about 7%.

### Risks

- **Small models' skill.** Measured above, and better than feared at the
  sizes that matter: the 0.8B and the E2B pass all six unconstrained. Restraint
  is the weak point and is the model's; no mask helps a model that calls a
  tool for "Hello". A one-sample greedy probe is not llmprobe's k = 3 at 0.7;
  the real run decides.
- **Constraint quality.** The schema brief's open question - does a mask that
  bites push a small model off its distribution - applies here and was not
  measured for `json_schema` either. The call case is milder: most of what the
  mask forces is the template's own scaffolding, which the model was about to
  write anyway (the table above), and the values are free text in most
  syntaxes.
- **Prefix cache.** Covered above; a first-request cost on slow boards, not a
  per-request one.
- **Template drift.** Gemma 4's template is dated 2026-07-09 and says it
  "fixed tool-calling loops"; LFM2's changed its tool list wrapper between
  LFM2 (`<|tool_list_start|>`) and LFM2.5 (none). A re-download can change
  the ids. `template-check` catches it; the converter already records which
  variant a checkpoint carries (`chatml+think` versus `-all`), and tools may
  need the same.
- **chat.c's size.** It is 1,106 lines; all of the above takes it to about
  1,900. CLAUDE.md's "an `arch/*.c` that outgrows one reading has a shared op
  hiding in it" applies by analogy: the shared ops here are the `json.dumps`
  writer and the tagged-parameter replay (Qwen3.5, Granite 4.2, MiMo, and
  close to Spark and K2). Those belong in one place, and the tool rendering
  could live in its own `core/chat_tools.c` so that `chat.c` still reads as
  the conversation templates.
- **Concurrency with `json-think`.** That branch changes the arming of the
  constraint in `generate.c` and `serve.c`'s JSON path. Stage 1's
  `generate.c` and `serve.c` work should start from it, not beside it.

## Does it fit "what decides a change"

1. **Can a learner follow it?** Yes, if it is built as one more frame
   syntax over the walker that exists and not as a second walker. The new
   file is a feature with a reason (this document and its numbers). The risk
   is `chat.c` growing family by family; keep the shared pieces shared.
2. **Is it the most the hardware can give?** The constraint makes a 0.8B
   model's calls always well-formed and typed, which is the difference between
   a usable agent loop on a Pi and one that needs a retry layer, and forced
   scaffolding can later be prefilled at ten times the decode rate.
3. **Does it hand the user a decision?** No new flag. The syntax is the
   template's, the tools are the request's, and the one real choice -
   K2-Horizon's presentation - is made by measurement and shipped. The
   request fields are OpenAI's and carry information only the client has.
4. **Does it work offline?** Yes, and it is arguably the offline feature: a
   local model driving local tools - files, sensors, a home controller - with
   no network at all is what a learner on a board without connectivity would
   build with it.

The reason given for the change was that the `json_schema` work makes it
easy. It makes it *possible* at this size - the hard part of that work was the
mask over a 248k vocabulary in a few hundred microseconds and the rule that
keeps scaffolding out of data, and both carry over - but it does not make it
small: six of nine families do not write JSON, and rendering tools faithfully
is most of the per-family cost. The recommendation is to do stage 1 after
`json-think` merges, to add the 400 on `tools` now, and to decide on stage 2
family by family from llmprobe's capability run on stage 1.

## What was built: stage 1 (2026-10-09)

Recorded beside the study rather than over it. Measured on the desktop
(Ryzen 9 9950X, WSL2, `avx2`), branch `tools` from main `0e3f16c`.

### Which families

Four, carrying two call syntaxes:

| family | files | call syntax | rendering checked (`template-check`, ids) |
|---|---|---|---|
| Qwen3.5 | 0.8B, 2B, 4B, 9B | tagged parameters | 0.8B and 9B, 17/17 with and without `--think` |
| Granite 4.0 | 350M, 1B | Hermes JSON | 1B, 18/18 |
| Granite 4.2 | 3B, 8B | tagged, with Granite's newlines | 3B, 17/17, and 20/20 with `--think` |
| MiMo-V2.6 | 9B | tagged, no newlines, JSON values | 17/17 with and without `--think` |

The study said Granite 4.2 and MiMo copied Qwen3.5's format. They copied its
*call* syntax; neither renders byte for byte like it:

- **Granite 4.2** writes a newline after every `</tool_call>` and one before
  the first call (after its `<think></think>`); lists each tool as its
  `function` object with `strict` and `defer_loading` removed, by a macro
  that quotes each key as it is; prefixes `<think></think>` to an assistant
  turn's text and cuts an old turn's reasoning as it does without calls;
  and writes a result as `<tool_response>\n...\n</tool_response>\n` lines in
  a user turn.
- **MiMo** removes every newline from the call, writes a non-string value
  as JSON (`true`, not Python's `True`), lists tools in a system turn of its
  own ahead of the conversation's, and sends a result back in a `tool` turn.
  Its Jinja also writes an `arguments` that is a *string* - which is what
  OpenAI sends - verbatim, so a client's `{"city": "Paris"}` would appear as
  JSON where the model's own calls have `<parameter=city>` tags. pinfer
  parses it and writes the tags, as the Jinja does for a dict: the shape the
  model generates, and the one a server that parses arguments before
  templating hands the Jinja. `template-check` runs its verbatim-string case
  only for Hermes JSON.

Both cost a row in the syntax record and about 120 lines of rendering,
against the study's 50 + 40.

Of Granite 4.0's Hermes JSON, the study expected SmolLM3, Llama 3.2 and K2's
JSON mode to come along. None is byte-identical in rendering, so all three
are stage 2: SmolLM3 writes the same call but lists its tools as Python
`repr` (single quotes, `False`) and never replays a call in history; Llama
3.2 has no wrapper token, says `"parameters"` for `"arguments"`, puts the
tools in the first user turn with `indent=4` and cannot replay two calls; K2
wraps calls in `<ifm|tool_calls>` and needs its JSON presentation chosen by
measurement first.

### What was built

| file | lines (net) | study's estimate | what |
|---|---|---|---|
| `core/toolcall.c` (new) | 833 (645 without comments) | 450 | the call automaton, the table, the mask, OpenAI `arguments` |
| `core/chat.c` | +321 | 240 (with the writer) | tools, calls and results for four families |
| `core/chat_tools.c`, `.h` (new) | +191 | (in chat.c) | json.dumps and str() spelling |
| `core/json.c`, `.h` | +10 | 15 | a number keeps its spelling |
| `core/jsonmode.c`, `core/schema.h` (new) | +27, +93 | 100 | the walker's types moved to a header (most of schema.h), first-byte anyOf, `sc_in_string` |
| `core/generate.c` | +35 | 50 | arming, `none`, the CALL kind |
| `core/serve.c` | +254 | 220 | the OpenAI surface, streaming, the snapshot |
| `core/cli.c`, `core/pinfer.h` | +24, +52 | 45 | `--tools` for `--dump-prompt`; the API |
| **engine** | **about 1,840** | **about 1,120** (+90 for Granite 4.2 and MiMo) | |
| `tests/toolcheck.c`, `tests/toolserve.py` | 569, 244 | 300 | |
| `template_check.py` | +123 | 70 | |

Over the estimate mostly by comments (toolcall.c is 23% comment) and by the
two extra families; the automaton's code is close to what was guessed.

### Where it departs from the study

- **Added tokens inside a string value are allowed as text.** The study's
  rule was "inside a value every added token is refused". Measured, that
  fails the case it was meant to protect: asked to write llmprobe's file
  content ("... `</tool_call>` and `</think>` and `<|im_end|>`."),
  Qwen3.5-0.8B puts 0.95 on the added `</tool_call>` at that point and, with
  it refused, wrote "1 and 2 and 3". So inside a raw string value or a JSON
  string the schema leaves free, any added token but a stop token is the
  text it spells; everywhere else the opener and closer are allowed only in
  their one position and every other added token is refused. The automaton
  is the parser, so nothing can misread it, and the Jinja's replay of the
  same text tokenizes it back to the same id.
- **The stop token stays refused**, also measured. Let through as text, it
  is what Qwen3.5 uses to end its turn from inside the value, and it then
  wrote an invented next turn into the argument: 2 of 6 trials on 2B, 4 of 6
  on 0.8B (two to the 512-token cap), and 0 of 6 exact either way. So a value
  cannot contain the model's stop token; on Qwen3.5 `<|im_end|>` is one, and
  llmprobe's delimiter test ("should" in at least one of three) is 0/6 on
  Qwen3.5-0.8B, 2B and Granite 4.0-1B. 2B writes `</tool_call>` and
  `</think>` right every time and ends the value where `<|im_end|>` was;
  Granite writes `<tool_call>` for `</tool_call>`, a model error.
- **Python's `None`.** Qwen3.5 and Granite 4.2 replay a null as `None`
  (`|string`), so a tagged parameter that may be null or a boolean takes
  `True`/`False`/`None` at its first byte even when the rest of its type is
  JSON (`Optional[int]`). toolcheck's replay of a null found this.
- **The prefix-cache snapshot moves to the end of the system turn** when a
  request has tools. An agent's next request extends the last one and needs
  no snapshot (Qwen3.5-0.8B: kept 419 tokens, the first prompt's 379 plus its
  generated call - the constraint's call re-renders to the same ids). A new
  conversation under the same tools shares only the block, and Qwen3.5
  cannot rewind its delta state, so with the snapshot before the generation
  prompt it re-prefilled the block from zero; it now keeps 360 of 378.
- **A forced call starts with Granite 4.2's newline** (`lead` in the syntax
  record), where its template writes the turn's empty text.
- **anyOf** was built (first-byte branches, as described) and applies to
  `json_schema` too: a schema with such a union was held to plain JSON, or
  refused under `strict`, and is now enforced.
- **Smaller decisions.** `response_format` with tools (other than `none`) is
  a 400. Under a forced call with a token cap the reasoning gets at most half
  the cap, as JSON mode does. A call cut off by the cap is not returned, and
  the finish reason is `length`. The text before a call is `content`,
  trimmed of trailing whitespace (null when empty); streaming holds that
  whitespace back until it knows. Ids are `call_<request>_<i>`. At most 64
  tools and 63 parameters a tool. A tagged parameter whose name holds `<`,
  `>` or a control byte is a 400 (it cannot be written there), and OpenAI's
  own tool-name rule is enforced.
- Forced runs of scaffolding are still sampled, not prefilled (constraint 4,
  as for `json_schema`).

### What it measured

The mask, `tests/toolcheck --cost`, over the states five replayed calls go
through: 303 us a step on Qwen3.5's 248k vocabulary (3.3% of 0.8B's 9.2 ms
decode step, 1.4% of 2B's 21.3), 335 us on Granite's 100k (2.1% of 15.6 ms).
The worst single step is 2.5 ms on Qwen3.5, inside a raw string just after a
newline, where most tokens need a run because the newline may have started
the terminator; it is paid only while a call is being written.

llmprobe 0.6.16, `--no-bench`, at its default reasoning and with
`--reasoning off`. Before is main the same day, which had no tool calling
(Qwen3.5-0.8B; the other two were not run on main): capability 61.1%, tool
selection 0/6, tool arguments 0/6, restraint 6/6 because nothing could be
called.

| | engine conformance | tool tests (default depth) | selection | restraint | arguments | capability | agentic |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B default | 100% (70/70) | 7/7 | 6/6 | 6/6 | 6/6 | 94.4% | 4/8 |
| Qwen3.5-0.8B off | 100% (69/69) | 7/7 | 6/6 | 6/6 | 6/6 | 94.4% | 5/8 |
| Qwen3.5-2B default | 100% (70/70) | 7/7 | 6/6 | 6/6 | 6/6 | 100% | 4/8 |
| Qwen3.5-2B off | 100% (69/69) | 7/7 | 6/6 | 6/6 | 6/6 | 97.2% | 4/8 |
| Granite 4.0-1B default | 100% (64/64) | 6/7, parallel inconclusive | 6/6 | 6/6 | 6/6 | 97.2% | 2/8 |
| Granite 4.0-1B off | 100% (64/64) | 6/7, parallel inconclusive | 6/6 | 6/6 | 6/6 | 97.2% | 2/8 |

Granite 4.0-1B makes one call where two are asked for, which llmprobe calls
inconclusive and the study expected. The eighth tool test, the delimiter
one, is in llmprobe's slow tier (`--full`); run on its own with its exact
request, it is 0/6 on all three for the reasons above. Against the
unconstrained one-sample probe (`skill-2026-10-09.txt`: 2/2 on each row for
all three), the k = 3 capability rows are 6/6: the constraint did not cost
selection or restraint, and it removed the forms the probe saw fail (`True`
for a boolean, Granite's arguments as an escaped string).

Other checks: `tests/toolcheck` (every replay accepted on all four
families, 10 forced generations at temperature 1.0 per model all valid
under their schemas, `none` makes no call), `tests/toolserve.py` (streamed
deltas reassemble to the non-streamed message byte for byte on four request
kinds per model, the prefix cache, the 400 for SmolLM2), and non-tool output
against main: 38 CLI hashes (answers greedy and sampled, `--think`,
`--json`, logits, two embedders, the reranker) and 27 server responses
(chat streamed and not, logprobs, JSON mode, `json_schema`, completions with
logprobs and `full_logits`) identical.

### Stage 2, in the study's order

LFM2.5 (Python call syntax), Gemma 4 (its dict dialect), MiniCPM5
(attribute keys, CDATA), Spark (`arg_key`), SmolLM3 (Hermes, plus Python
`repr` for the tool list), Llama 3.2 (Hermes without a wrapper, armed by a
first `{`), K2-Horizon (after measuring its presentations). Granite 4.2 and
MiMo, listed there, are done.

## What was built: stage 2 (2026-10-09/10)

Recorded beside the study and stage 1, not over them. Measured on the
desktop (Ryzen 9 9950X, WSL2, `avx2`), branch `tools2` from main `eb50e12`,
one commit per family. Six of the seven families the study listed are on
`tools2`; Llama 3.2 is built and measured on `tools2-llama` and left at the
400, for the reason under "Llama 3.2" below.

### Which families

| family | files | call syntax | rendering checked (`template-check`, ids) |
|---|---|---|---|
| LFM2.5 | 230M, 350M, 1.2B, 2.6B, 8B-A1B | a Python call list in `<\|tool_call_start\|>[...]<\|tool_call_end\|>` | 350M, 1.2B, 2.6B: 19/19 (2.6B also with `--think`); 8B-A1B 19/19 |
| Gemma 4 | E2B | `<\|tool_call>call:f{k:<\|"\|>v<\|"\|>}<tool_call\|>` | 21/21 with and without `--think` |
| MiniCPM5 | 1B, 2B | `<function name="f"><param name="k">v</param></function>`, CDATA | 1B and 2B 19/19, with and without `--think` |
| Spark-X2.5 | 1.7B, 4B | `<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` | 1.7B 19/19 with and without `--think`, 4B 19/19 |
| SmolLM3 | 3B | Hermes JSON, Granite 4.0's row | 19/19 with and without `--think` |
| K2-Horizon | 0.9B, 3.7B, 7B | the template's xml: `<ifm\|tool_call>f` and `<ifm\|arg_key>`/`<ifm\|arg_value>` lines | 0.9B, 3.7B and 7B 19/19 |
| Llama 3.2 (not merged) | 1B, 3B | a bare `{"name": f, "parameters": {...}}`, no opener | 1B and 3B 17/17, the two-call case the Jinja refuses skipped |

`template-check` gained two tool cases that every family runs, stage 1's
included: a schema the way Pydantic and zod write them (an `Optional[int]`,
a nested object, a list of objects, an integer enum, a title, a two-line
description, a boolean default), which is what Gemma 4's dialect and
K2-Horizon's Markdown walk key by key, and a tool with an unknown key
holding an object, which sends K2's whole list to its JSON fallback.
`ODD_STRING` gained an apostrophe and a carriage return, which LFM2.5's
Python strings escape.

LFM2.5-230M ships an older revision of the Jinja: string arguments not
escaped, a list argument written as Python's `str()`, and the reasoning of
the turns after the last user turn kept rather than of the newest assistant
turn. It differs from pinfer on three cases, two of them non-tool ones that
differ on main too; pinfer renders the 350M's, 1.2B's and 2.6B's revision.
LFM2.5-8B-A1B ships that older revision byte for byte, with a generation
prompt that leaves the reasoning block for the model to open, and renders
as its own id, `lfm2+reason` (core/chat.c), which spells all three: 19/19.
The 230M's files keep `lfm2`, since the 230M does not reason.

### The automaton's new pieces

The syntax record in `core/toolcall.c` grew what the six formats need, each
a field rather than a second walker:

- **Literals spelled otherwise than JSON** (`vd`). The walker reads JSON,
  and LFM2.5 and MiniCPM5 write Python - `True`, `None`, a string in either
  quote with backslash escapes, `['a', 'b']` - and Gemma 4 a dialect whose
  strings are quoted by the `<|"|>` token and whose nested keys are bare.
  Their bytes reach the walker through a translation, and what the walker is
  fed is OpenAI's JSON for the value, so it is also what `arguments` gets.
- **Frame tokens** (`toks`). Spark's `<arg_key>`/`<arg_value>` tags, K2's
  `<ifm|...>` ones, MiniCPM5's `<param` and `</param>`, Gemma's `<|"|>` are
  added tokens inside the scaffolding, matched by id where they stand; a
  value ends at one, so it can hold any text but that token.
- **Lists** (`list_sep`, `list_end`). LFM2.5 and K2 put every call of a turn
  in one opener/closer pair.
- **Sets that are not prefix-free.** Spark's names end where its next token
  begins and K2's list ends at a newline the next call also starts with: a
  candidate written whole waits for the byte or token after it.
- **An optional lead** (K2 writes a newline after its reasoning, the 3.7B
  does not) and **CDATA** (MiniCPM5 wraps a value holding `<`, `&` or a
  newline).
- **No opener at all** (Llama 3.2, on `tools2-llama`).

### Where it departs from the study

- **K2-Horizon is the xml call format, not json.** The study proposed
  rendering K2's json presentation with json calls, the cheapest pair and
  one the walker takes as is, and measuring the presentation first. Measured
  (`k2probe.py` in `docs/tool-calling/`, raw output beside it; the six capability prompts, greedy and four samples at 0.7,
  unconstrained, each pair rendered by the checkpoint's own Jinja):

  | file | presentation | calls | prompt ids | selection | restraint | arguments | malformed |
  |---|---|---|---|---|---|---|---|
  | 0.9B | markdown | xml | 213-339 | 10/10 | 10/10 | 9/10 | 0 |
  | 0.9B | json | xml | 254-492 | 10/10 | 10/10 | 6/10 | 0 |
  | 0.9B | markdown | json | 179-305 | 0/10 | 10/10 | 3/10 | 21 |
  | 0.9B | json | json | 220-458 | 0/10 | 10/10 | 1/10 | 26 |
  | 3.7B | markdown | xml | 197-316 | 10/10 | 10/10 | 10/10 | 0 |
  | 3.7B | json | xml | 237-469 | 10/10 | 10/10 | 10/10 | 0 |
  | 3.7B | markdown | json | 166-285 | 0/10 | 10/10 | 0/10 | 40 |
  | 3.7B | json | json | 206-438 | 0/10 | 10/10 | 0/10 | 40 |

  With json calls both models write `get_weather{"city": ...}` and never a
  JSON call; with xml calls they call right every time. Of the two
  presentations Markdown is 40 to 150 ids shorter and the 0.9B's arguments
  come out right more often, so pinfer renders the template's default pair,
  Markdown and xml - the expensive one, about 300 lines of the Jinja ported
  (`pn_k2_tools`, with the template's fallback to JSON for what the
  Markdown cannot show). One part is not ported: inlining `$ref`, so a tool
  that has one is a 400 for K2 naming it.
- **LFM2.5's quotes.** The study expected `'` or `"`. Measured after
  `get_weather(city` (`lfm2_quotes.py`), the 350M and 1.2B put 1.000 on `="` and the 2.6B 1.000
  on `='`; the Jinja replays `'`. The constraint takes either, so on the 350M
  and 1.2B the agent's next request finds its call spelled otherwise and
  keeps the tool block only (175 of 190 tokens on the 350M), not the call.
- **Gemma 4's results stay in the model turn**, as the study said, and
  after them the generation prompt is empty - or, with thinking on, a
  reopened `<|channel>thought\n`, which the reasoning watch is now told of
  (`pn_chat_prompt_opens`): without it the reasoning would have gone to
  `content`.
- **A template that loses the call.** SmolLM3's Jinja never replays a past
  call, MiniCPM5-1B's replays a past turn without the empty think block its
  generation prompt ends in, and a family that always reasons (LFM2.5-2.6B,
  K2) loses the reasoning a client does not send back: in all of these the
  agent's next request keeps the tool block, not the call
  (`tests/toolserve.py` says which). On SmolLM3 it is worse: shown its
  question and the result but not its call, the model calls again.
- **Spark's empty system message** no longer writes a stray `"\n\n"`: the
  Jinja tests the text, not the message.

### What it measured

llmprobe 0.6.16, `--no-bench`, at its default reasoning and with
`--reasoning off`. "Tool tests" are the seven of the eight conformance tool
tests that run at default depth.

| | engine conformance | tool tests | selection | restraint | arguments | capability | agentic |
|---|---|---|---|---|---|---|---|
| LFM2.5-350M default | 100% (67/67) | 7/7 | 6/6 | 3/6 | 6/6 | 77.8% | 1/8 |
| LFM2.5-350M off | 100% (67/67) | 7/7 | 6/6 | 3/6 | 6/6 | 77.8% | 1/8 |
| LFM2.5-1.2B default | 100% (67/67) | 7/7 | 6/6 | 3/6 | 6/6 | 86.1% | 0/8 |
| LFM2.5-1.2B off | 100% (67/67) | 7/7 | 6/6 | 3/6 | 6/6 | 86.1% | 0/8 |
| Gemma 4 E2B default | 100% (70/70) | 7/7 | 6/6 | 6/6 | 6/6 | 100% | 4/8 |
| Gemma 4 E2B off | 100% (69/69) | 7/7 | 6/6 | 6/6 | 6/6 | 100% | 3/8 |
| MiniCPM5-1B default | 100% (67/67) | 6/7, parallel inconclusive | 6/6 | 3/6 | 6/6 | 69.4% | 1/8 |
| MiniCPM5-1B off | 100% (69/69) | 7/7 | 6/6 | 3/6 | 6/6 | 61.1% | 0/8 |
| MiniCPM5-2B default | 100% (70/70) | 7/7 | 6/6 | 3/6 | 6/6 | 91.7% | 7/8 |
| MiniCPM5-2B off | 100% (69/69) | 7/7 | 6/6 | 6/6 | 6/6 | 100% | 3/8 |
| Spark-X2.5-1.7B default | 100% (70/70) | 7/7 | 6/6 | 6/6 | 6/6 | 100% | 5/8 |
| Spark-X2.5-1.7B off | 100% (69/69) | 7/7 | 6/6 | 3/6 | 6/6 | 83.3% | 2/8 |
| Spark-X2.5-4B default | 100% (70/70) | 7/7 | 6/6 | 6/6 | 6/6 | 100% | 6/8 |
| Spark-X2.5-4B off | 100% (69/69) | 7/7 | 6/6 | 6/6 | 6/6 | 94.4% | 7/8 |
| SmolLM3-3B default | 100% (70/70) | 7/7 | 6/6 | 3/6 | 6/6 | 80.6% | 0/8 |
| SmolLM3-3B off | 98.7% (68/69) | 6/7, results get a second call | 6/6 | 3/6 | 3/6 | 66.7% | 0/8 |
| K2-Horizon-0.9B default | 100% (67/67) | 6/7, parallel inconclusive | 6/6 | 6/6 | 6/6 | 97.2% | 1/8 |
| K2-Horizon-0.9B off | 100% (70/70) | 7/7 | 6/6 | 6/6 | 6/6 | 94.4% | 6/8 |
| K2-Horizon-3.7B off | 94% (63/66) | 7/7 | 6/6 | 3/6 | 6/6 | 55.6% | 5/8 |
| *Llama 3.2-1B (not merged)* | 98.6% (63/64) | 5/7, results get a second call, parallel inconclusive | 6/6 | 0/6 | 6/6 | 61.1% | 0/8 |
| *Llama 3.2-3B (not merged)* | 98.5% (63/64) | 5/7, the same | 6/6 | 0/6 | 6/6 | 77.8% | 1/8 |

Against the study's unconstrained one-sample probe (`skill-2026-10-09.txt`)
(one greedy sample a prompt, unconstrained), selection is 6/6 everywhere,
argument fidelity 6/6 wherever the model gets the argument's meaning (the
exception is SmolLM3 with reasoning off, which leaves out "fahrenheit"),
and every form the probe saw fail - `True` for a boolean on LFM2.5, MiniCPM5
and Spark, a weather report instead of a call on Spark, a call with no
closer on K2 - cannot be written. What is left is restraint, which no mask
touches: a call for the capital of France on LFM2.5-350M, MiniCPM5,
Spark-1.7B with reasoning off, SmolLM3 and K2-3.7B, and for small talk on
LFM2.5-1.2B, each 0/3 on its row - the probe's 1/2 rows, at k = 3. LFM2.5-350M,
and MiniCPM5-2B at its default reasoning, call where the probe had them
answer.

Engine conformance is 100% wherever the run is a tool measurement. The two
exceptions are not the engine's tool surface: SmolLM3's "tool results are
accepted back" fails because its template drops the call (below), and the
K2-Horizon-3.7B runs hit llmprobe's 60 s request timeout on this box - its
basic completion fails too. Its default (high-effort) run timed out from the
first request on and is not in the table; a forced call at 128 tokens and
high effort comes back whole in 3.5 s on its own. MiniCPM5-1B's and K2-0.9B's
parallel test is inconclusive at default reasoning: one call where two are
asked for, as stage 1's Granite 4.0-1B.

### Llama 3.2: built, measured, left at the 400

The rendering and the call are on `tools2-llama` (`7ca68ec`): tools in the
first user turn, json.dumps'd with indent=4; a bare `{"name": N,
"parameters": {...}}` call, armed under `auto` by an answer whose first
token could begin it and held to one a turn, since the Jinja raises on two
(the server 400s such a history); and `<|python_tag|>`, which the 1B puts
0.99 on ahead of its call and the Jinja never replays, an optional lead.
Unconstrained under `auto` the 1B then wrote `{"type": "function",
"function": ...}`; constrained, every call is well formed.

It is left at the 400 because what fails is the model, measured: restraint
is 0/6 on both sizes (a tool for "Hello" and for the capital of France - the
study's probe saw 0/2), and after a tool's result comes back it calls the
tool again rather than answer, on llmprobe's "tool results are accepted
back" and in `tests/toolserve.py`, so an agent loop under `auto` never
ends; agentic 0/8 and 1/8. Under `required` or a named tool it is a
dependable extractor (selection and arguments 6/6), but `auto` is what a
client sends by default, and a server that accepts the request would hand
it a loop.

### SmolLM3

Shipped, for one-shot calls. Its Jinja never replays a past call: an
assistant turn's calls are dropped and only its text kept. So the agent's
next request shows the model its question and the tool's result but not
that it asked, and it asks again - "uses a tool result instead of inventing
an answer" is 0/1 at both reasoning settings and agentic 0/8. Rendering the
call anyway would make loops work and would no longer be the checkpoint's
template; that is a decision for the user, not one this build makes.

### Size

| file | lines (net, against `eb50e12`) | what |
|---|---|---|
| `core/toolcall.c` | +394 (1,227) | the syntax record's new fields, the Python and Gemma translations, six rows |
| `core/chat.c` | +439 (1,866) | six families' tools, calls and results |
| `core/chat_tools.c`, `.h` | +762 (953) | Python's repr and call arguments, Gemma 4's dialect (about 240), K2-Horizon's Markdown and its fallback verdict (about 330) |
| `core/serve.c`, `cli.c`, `generate.c`, `pinfer.h`, `jsonmode.c`, `schema.h` | +25 | tool results' ids, the K2 refusal, the reopened reasoning block, sc_key_next and sc_free_key |
| **engine** | **+1,620** | the study estimated 1,000-1,340 for stage 2 with K2's json pair; K2's Markdown is most of the difference |
| `tests/toolcheck.c`, `tests/toolserve.py`, `template_check.py` | +96, +25, +43 | |

Llama 3.2's branch adds 119 more (`pn_dumps_indent`, the first-token mask,
its renderer and row).

The mask (`tests/toolcheck --cost`, over the states five replayed calls go
through, against the same model's plain decode step on this box): LFM2.5-350M
165 µs (6.1% of a 2.72 ms step), Gemma 4 E2B 330 µs (1.3%), MiniCPM5-1B 397 µs
(5.1%), Spark-X2.5-1.7B 185 µs (0.9%), K2-Horizon-0.9B 96 µs (1.1%), and
Qwen3.5-0.8B 324 µs (3.5%) as a check against stage 1's 303. SmolLM3 has no
replay to time; its row is Granite 4.0's. Gemma 4 was 970 µs, and 13.8 ms
at worst, before a bare key in an object the schema leaves free got the
plain-token fast path the strings have: its 262k-token vocabulary run
token by token at every key byte.
