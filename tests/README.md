# tests

Every check here exists because something was once wrong and nothing printed
it. `make check` runs the ones that fit on a host: the three C checks always,
and the Python ones when a Python with `tokenizers` and `transformers` and the
matching checkpoints are on the machine. On a board with nothing but gcc the
Python half prints a line saying what it skipped and `make check` still
passes.

    make BACKEND=ref check          both halves
    make check-c                    only the part that needs a compiler
    make check-python               only the part that needs models

`check-python` takes `PYTHON=`, `MODELS=` (default `models`) and `HFDIRS=` (a
list of directories the checkpoints were downloaded into).

## The C half: no model needed

**`fp16check.c`** — the portable fp16 converter over all 65536 half values,
subnormals included. The KV cache is fp16 and `ref` uses the portable path, so
a converter that rounds a subnormal wrongly is a quality loss that shows up
nowhere else.

**`kcheck.c`** — every backend's int8 dot and panel kernels against `ref`, on
hand-built rows at every real width and on rows of a real file. The integer
paths are bit-exact, so this is an equality test, not a tolerance test: it is
what says a NEON kernel computes what the scalar one does.

**`mdcheck.c`** — the chat's terminal Markdown renderer (`core/mdterm.c`).
Model pieces split anywhere, so every input is rendered whole, byte by byte
and in random chunks, and all three must be the same bytes; the short cases
are also tried at every two-way split. Beyond the rendered text it checks
style composition and the reset at the end, that ordinary text is written at
once, that a failed write latches, that controls and malformed UTF-8 come out
as `?` with only the renderer's own SGR left, and that a line start or link
longer than its buffer comes out as written. `make check-md-sanitize` runs it
under ASan and UBSan.

## The Python half: a model and the checkpoint it came from

**`tokcheck.py`** — pinfer's tokenizer against the checkpoint's
`tokenizer.json`, id for id, on a corpus that lives on the seams: contraction
suffixes in both cases, digit runs of one to five, CJK and emoji, whitespace
runs before a word, added tokens spelled out inside text, decomposed accents
and stacked combining marks, plus fuzz over the same alphabet. The
pre-tokenizers are hand-coded alternations standing in for a regex engine, and
one flavour also normalises (Qwen3.5 declares NFC), so the only honest test of
either is the library they replace. Two bugs came out of this corpus and
neither showed in any other test: a merge table that lost the pair (0, 0), and
`"e" + U+0301` tokenizing differently from `"é"`.

    python3 tests/tokcheck.py models/smollm2-360m.pnf DIR/tokenizer.json

**`pinfer-tools template-check`** — the C chat templates against the
checkpoint's Jinja. The same conversations are rendered by
`apply_chat_template` and by `pinfer --dump-prompt --messages`, both
renderings are tokenized, and the ids are diffed. The cases are the places the
two drift: a bare user turn (is there a default system prompt?), a system turn
(is it lifted out of the message list?), an assistant turn already in the
transcript (is its reasoning replayed or dropped?), multi-line content and
content full of control-token look-alikes. A template that is subtly wrong
costs answer quality and prints nothing, so this is the test that keeps them
honest.

    tools/pinfer-tools template-check models/minicpm5-1b.pnf DIR --think

**`tests/sweep.sh`** — the whole shelf rather than the sample: every
`models/*.pnf` through `smoke.py` and a perplexity read over one page of
English (`make sweep TEXT=page.txt`). A file decoding through the wrong matrix
reads in the hundreds of thousands and still stops on its own turn, which is
how the Qwen3.5-9B that shipped without its head on 2026-09-15 passed every
bench for a week: nothing had scored its tokens. Anything over 100 on a page
of prose is flagged as broken, not as a quantization cost. Slow, and not part
of `make check`.

`make check-python` runs all three over every model in `CHECK_MODELS` that has
a checkpoint on the machine: MiniCPM5-1B and 2B, Spark-X2.5-1.7B,
SmolLM2-360M, LFM2.5-350M and 2.6B, Qwen3.5-0.8B, granite-4.0-1b,
granite-4.2-3b, Llama-3.2-1B, SmolLM3-3B, Qwen3.5-9B and MiMo-V2.6-Distill-Qwen-9B, which between them cover all
four architectures, all eight pre-tokenizer flavours and all fourteen chat
templates. MiniCPM5-2B and LFM2.5-2.6B are there because each ships its
family's template with one rule changed - the 2B replays every past think
block, the 2.6B opens one in its own generation prompt - and a converter that
stops telling them apart would still convert, still tokenize and still answer;
only this diff would say so. Llama-3.2 and SmolLM3 are there because their
templates write today's date into the system turn, so a `%d %b %Y` or a
`%d %B %Y` that drifted from the Jinja's would show up here and nowhere else.
The two Granites are there for a second reason as well: they are the only
files whose weights were rescaled at conversion, so a tokenizer or a template
that drifts on them is the cheapest early warning that the Granite path has
been disturbed.

**`smoke.py`** — generation stops at the end of a turn. A model file that does
not record its stop tokens still answers the question and then keeps going,
writing a follow-up turn nobody asked for; perplexity and throughput are
unchanged. Three questions with short answers, and a generous token limit on
each.

    python3 tests/smoke.py models/minicpm5-1b.pnf

**`adapters_check.py`** — steering vectors and LoRA adapters end to end
against a numpy reference and against HuggingFace. Needs torch and peft, so it
is not part of `make check`; run it by hand after touching `core/adapters.c`
or the `.pnv`/`.pna` writers.

**`make check-adapters`** — the adapters the examples ship, each loaded by the
engine onto its base in `models/` for one token. Part of `make check`, and
skipped per adapter when the base is not here. A `.pna` carries its base's
payload digest, so a re-converted or repacked base strands every adapter built
on it: both intent adapters failed that way after the 2026-09-16/17
re-quantizations, and the first thing to say so was a README re-bench two
weeks later. A failure here means re-export (or retrain) the adapter, which
`examples/intent/README.md` walks through.

**`kquantcheck.py`** — the CUDA K-quant encoder (`kquant_torch.py`) against
the numpy one, byte for byte, at q4_k and q6_k with and without importance:
zero, -0, constant, outlier, denormal and tie rows, plus a slice of a
checkpoint's embedding and first layer. A file must not depend on the machine
that built it. Skips without torch or CUDA, but finding out costs a torch
import, so it is `make check-kquant` and not part of `make check`.

    python3 tests/kquantcheck.py ~/pinfer-models/dl/Llama-3.2-1B-Instruct

## On the board

**`membw.c`** — the memory bandwidth a decode step can actually reach, which
is the ceiling every decode number is measured against.

**`climb.sh`** — sync, build, kcheck, the memory ceiling, then bench N times.
