# pinfer

> [!WARNING]
> **Early pre-release.** pinfer is still being built toward its 1.0. The
> documentation, this README included, is a working record of measurements
> rather than a guide written for people yet: expect it to be long, dense
> and full of dated detail. A friendlier introduction comes with the 1.0
> release and its site.

Run a small language model on a single-board computer. One binary, nothing
beyond libc, libm and pthreads, about 9,000 lines of C — engine, tokenizer,
chat templates, sampler, speculative decoding, JSON mode and an
OpenAI-compatible server.

```
$ ./pinfer models/minicpm5-1b.pnf "why is the sky blue?"
```

On a Raspberry Pi 5 that answers at **24.7 tokens a second**, quicker than you
read, on a computer with no network connection and no account anywhere. On a
Pi 3 from 2016 a 230M model answers at 16.4 tok/s in 201 MB of RAM.

## What this is

Six model families, four CPU backends, one file format. The engine knows
nothing about HuggingFace, GGUF, Jinja or Python: conversion happens offline
and produces a `.pnf`, which the engine mmaps and uses in place.

| | |
|---|---|
| architectures | `llama` (MiniCPM5, SmolLM2, SmolLM3, Granite 4, Llama 3.2, Aion), `spark` (Spark-X2.5, Spark-X2.6), `lfm2` (LFM2 / LFM2.5, LFM2.5-8B-A1B and 24B-A2B, LFM2.5-VL, LFM3, LFM3-VL), `qwen35` (Qwen3.5, MiMo-V2.6-Distill-Qwen-9B), `gemma4` (Gemma 4 E2B and E4B, Nemotron 3.5 Bolt E4B, EmbeddingGemma 2's text encoder), `cohere` (North-Micro-Vision), `ling3` (Ling-3.0-tiny) |
| backends | `neon-dp` (ARMv8.2 + SDOT: Pi 5, RK3588, Apple M-series), `neon` (ARMv8.0: Pi 4, Pi 3, Zero 2 W), `avx2` (x86-64 with AVX2 + FMA), `ref` (scalar C, any POSIX host) |
| weight types | `q4_0`, `q4_1`, `q4_k`, `q6_k`, `q8_0`, `f32` |

`make` picks the backend from the compiler's target; one binary still knows one
machine, which is what keeps each backend a single file you can read. Every
number below was measured by a command in this tree, and the command or the
protocol is printed next to the number with the date and tree it was taken on.

## Try it

```sh
make                         # backend detected: neon-dp / neon / ref
make BACKEND=ref             # scalar C, for a laptop
make ARCH="llama lfm2"       # only these families (default: all of them)
make win_x64                 # build/win_x64/pinfer.exe   (avx2)
make win_arm64               # build/win_arm64/pinfer.exe (neon-dp, Snapdragon)
```

Then a model file. The converter is Python — numpy and nothing else:

```sh
uv venv ~/.venv-pinfer && uv pip install --python ~/.venv-pinfer/bin/python -e tools
pinfer-tools convert ~/dl/SmolLM2-360M-Instruct  models/smollm2-360m.pnf
pinfer-tools convert LFM2.5-350M-QAD-Q4_0.gguf   models/lfm2.5-350m.pnf
```

It takes an HF checkpoint directory or a `.gguf`, and a GGUF's quantized
integers are carried across rather than requantized (see
[the quantization decision](#the-quantization-decision)). `tools/pinfer-tools`
runs the same code out of the tree without installing it.

Or skip Python: every file in `models.json` is on models.pinfer.dev, under
the first twelve hex digits of its SHA-256, so a board needs only `curl`:

```sh
curl -fLO https://models.pinfer.dev/83110b69219e/minicpm5-1b.pnf  # build.url
sha256sum minicpm5-1b.pnf  # the same as build.file_sha256
```

An address is one file forever, since a rebuild or a retag goes up under a
new one: `curl -C -` resumes a download that stopped, and two versions never
mix. The license texts that go with each file are on the same server, at
its `license.texts` ([Licenses](#licenses)).

**A GPU is optional and only ever faster.** If PyTorch with CUDA happens to be
installed, the two slow steps of a K-quant build use it; if not, they run in
numpy as before, and nothing needs installing either way (`--device
cpu|cuda|auto` or `PINFER_DEVICE` to choose). The K-quant search writes the
same bytes on either device — 217 real tensors and three whole converts,
`make check-kquant` — and on an RTX 5090 a Llama-3.2-1B convert goes 610 s →
36 s at `q4_k`. `pinfer-tools imatrix` keeps its float64 on the card and
agrees with numpy to about 1e-12: Granite 4.2-8b's matrix took 9.3 min
there against ~85 on the CPU, and came out bit-identical.

```sh
./pinfer models/minicpm5-1b.pnf                  # chat
./pinfer models/minicpm5-1b.pnf "explain DNS"    # one answer
./pinfer serve  models/minicpm5-1b.pnf           # OpenAI API on :8000
./pinfer bench  models/minicpm5-1b.pnf           # prefill / decode throughput
./pinfer ppl    models/minicpm5-1b.pnf text.txt  # perplexity
./pinfer info   models/minicpm5-1b.pnf           # header, params, tensors
./pinfer embed  models/qwen3-embedding-0.6b.pnf "a sentence"   # one unit vector
./pinfer embed  models/embeddinggemma-2.pnf "title: none | text: a passage"  # its prompts: pinfer info
./pinfer rerank models/qwen3-reranker-0.6b.pnf --query "q" "doc" "doc"  # P(relevant) each
```

A file is named for the model and nothing else, because the quantization was
chosen when it was built (see [the quantization decision](#the-quantization-decision))
and there is one file per model to choose from. What is inside — weight type,
where the numbers came from, license, source repo and the sampling defaults
its authors ask for — is `pinfer info`'s business, or `-v` on any command.

A file converted for embedding or reranking answers only the command it is
for. Chat, a one-shot answer and `run` refuse it with one line naming that
command (`pinfer embed <file> "text"`, `pinfer rerank <file> --query Q "doc"`),
because an encoder has no next-token head and a Qwen3 decoder converted as an
embedder or a reranker writes fluent noise; `serve` 400s both completions
with the name of `/v1/embeddings` or `/v1/rerank`. `ppl` and `logits` refuse
the encoder (EmbeddingGemma 2) and still run on the two Qwen3 files, whose
head is real (the reranker's score is two of its logits). `bench` on the
encoder times one `embed` over its 512 ids, since it has no decode;
`tokenize` and `info` take any file. The other way round, `embed` and
`rerank` refuse a chat model: a vector off a position that was never trained
to hold one would mean nothing.

If there is exactly one `.pnf` in `./models` you can leave it out, and
`make remote HOST=pi MODEL=models/x.pnf` rsyncs the tree to a board, builds it
there and benches it — the loop everyone actually runs.

**Examples.** A terminal chat, the web pages against the server (it serves
the chat at `/`, or for a file that reads pages the OCR workspace, so a phone
on the same network needs nothing installed; each is one page to start your
own from), JSON extraction in stock Python, nearest sentences and which passage answers a
question over `/v1/embeddings` with a `/v1/rerank` second stage, the board
bench loop as a table: `examples/`.

### Windows

There is no Windows toolchain to install on the Windows machine. The `.exe`
is cross-built on Linux or WSL with
[llvm-mingw](https://github.com/mstorsjo/llvm-mingw), either on the `PATH` or
unpacked under `~/opt`. It is linked statically, so it is one file that needs
nothing but Windows 10 or later: copy it and a `.pnf` over and run it, as
`pinfer.exe model.pnf` in a console. The engine is the same code as on Linux.
What the operating system is asked for, which is mapping a file, counting
cores and keeping a thread on one, the console, sockets, and the share of
the machine a program in the foreground gets, is in `core/os.h`, answered
by `core/os_posix.c` or `core/os_win.c`.

That share is Windows' to decide, and by Microsoft's account it decides
from a program's window: one in focus gets the most, and one with no
window, started over ssh or as a service, gets a level from heuristics that
can hold its threads to the cores Windows calls efficient. A Snapdragon X
Elite's twelve cores are one design, but Windows calls four of them
efficient. Started over ssh, pinfer's twelve workers ran on those four
alone after the first few seconds: llama-3.2-3b generated 160 tokens at
1.8 and 2.5 tok/s, and a shelf of `pinfer bench` read 0.8-7.2 tok/s of
decode on every file of 2 GB and up. Smaller files slowed the same way once
a run outlasted its first seconds.

Started from a terminal on the desktop, it kept all twelve without asking.
llama-3.2-3b's 320-token generation read 42.8 and 42.7 tok/s untagged with
the terminal in front (41.4 and 32.9 tagged), and 18.2 and 33.4 untagged
behind a browser (35.1 and 31.4 tagged), the workers on every core in each
run. So the collapse is what a pinfer with no window gets: over ssh, as
measured, and so presumably as a service, which runs in session 0 too.

So the pool asks for the level a program in focus gets, however it was
started (`pn_os_user_initiated` in `core/os_win.c`), and there is nothing
to set: the same generation runs at 42.4 and 43.2 tok/s, the workers on all
twelve cores. On a Core 3 304, whose pool pins its threads anyway, the
request adds 6-7% to decode on llama-3.2-1b and Gemma 4 E2B; a Snapdragon
7c reads level. `core/SCHED.md` (2026-10-26) has what else was tried:
Windows overrules a soft affinity and an ideal processor, a hard pin reads
19.1 tok/s and falling with its cores still parked, and a pin on top of the
request wins decode on a quiet box, loses prefill and falls apart under
load.

The X Elite's shelf before and after, every file of 1.5 GB and up, over
ssh, `pinfer bench --draft 0`, tok/s, median of three. Before is the kit's
exe of `9e3c8bf` (2026-10-25, Windows build 26200.8117). After is
`0d3cc4e`'s (2026-10-26, build 26200.9711, `--no-warm`, each file read into
the cache first). The prose line is 64 more tokens, timed after the decode
line and a second prefill, so it shows the collapse on the files whose
decode line ends before it sets in:

| file | GB | decode, before | decode, after | prose, before | prose, after |
|---|---:|---:|---:|---:|---:|
| minicpm5-2b | 1.56 | 8.0 | 62.4 | 0.9 | 64.2 |
| lfm2.5-2.6b | 1.65 | 15.0 | 56.2 | 1.9 | 53.3 |
| qwen3.5-2b | 1.91 | 51.6 | 56.8 | 1.5 | 59.3 |
| north-micro-vision | 1.92 | 64.6 | 58.6 | 1.4 | 63.0 |
| smollm3-3b | 2.02 | 1.8 | 38.8 | 1.1 | 42.6 |
| llama-3.2-3b | 2.12 | 2.2 | 32.5 | 1.4 | 39.2 |
| lfm2.5-vl-3b | 2.22 | 7.2 | 52.3 | 1.9 | 53.8 |
| granite-4.2-3b | 2.36 | 1.0 | 36.4 | 1.0 | 38.7 |
| spark-x2.6-4b | 2.68 | 1.0 | 27.0 | 1.0 | 28.4 |
| spark-x2.5-4b | 2.68 | 1.0 | 29.1 | 1.0 | 30.1 |
| d1-3b-q6_k | 2.68 | 3.8 | 38.3 | 1.9 | 33.5 |
| qwen3.5-4b | 3.11 | 1.0 | 28.2 | 1.0 | 29.6 |
| k2-horizon-3.7b | 3.29 | 1.1 | 27.1 | 1.1 | 28.5 |
| d1-3b | 3.33 | 2.8 | 30.7 | 1.9 | 34.2 |
| gemma-4-e2b | 3.39 | 3.1 | 44.5 | 0.9 | 44.4 |
| gemma-4-e4b | 5.31 | 0.8 | 24.0 | 0.8 | 23.6 |
| nemotron-3.5-bolt-e4b | 5.59 | 0.8 | 22.0 | 0.8 | 21.8 |
| granite-4.2-8b | 5.64 | 0.9 | 15.5 | 0.9 | 15.9 |
| qwen3.5-9b-mimo26 | 5.75 | 1.0 | 15.7 | 1.0 | 15.8 |
| k2-horizon-7b | 5.84 | 1.0 | 16.1 | 1.1 | 17.2 |
| qwen3.5-9b | 6.25 | 1.0 | 16.4 | 1.0 | 17.6 |

Decode was 0.8-64.6 tok/s and is 15.5-62.4. The prose line was 0.8-1.9 on
every file and is 15.8-64.2. Prefill rose where the collapse had reached
it, on the ten files that read under 200 tok/s before (qwen3.5-9b 29 to
128). Elsewhere the tag leaves it as it was: llama-3.2-3b, warmed and
rested before each run, read 405.7-409.4 tok/s tagged, and untagged 394.8
and 406.2, with one more run at 184.2 that collapsed inside its prefill
(`core/SCHED.md`).

`make check` builds both `.exe` files whenever llvm-mingw is there, so a
Windows build that breaks fails it. Under WSL, `make check-win FULL=1`
(which `make check-full` runs) also runs the x64 one: `tests/mathcheck`,
kcheck, the Markdown renderer, snapshots, JSON mode and tool calls, one
model each, in about a minute.

The x64 `.exe` computes what the Linux avx2 build does, to the last bit.
The same source does not get there alone, because C libraries round `exp`,
`log` and `tanh` differently in the last place. On the inputs the engine
gives them, the `.exe`'s C runtime (UCRT) and glibc disagree on 0.07% of
`expf`, 0.50% of `exp`, 0.016% of `logf` and 1.6% of `tanhf`, and an ulp
is enough where it meets a gate. Qwen3.5 and Spark scale each attention
head by a sigmoid: at `b238028` the `.exe`'s Qwen3.5-0.8B and
Spark-X2.5-1.7B logits differed from Linux's in 99.6% and 98.9% of values,
by up to 0.445 and 0.481, and the argmax moved at 7 of 279 and 3 of 283
positions.

So the engine brings its own (`core/libm.h`): `exp` by Tang's table method,
`log` in fdlibm's form and `tanh` from the two, all in double, with every
product that meets a sum written as an `fma` so that no compiler is left to
choose where to fuse. Against x86's long double, over the 4,278,190,082
floats that are not NaN, its `expf` and `tanhf` round correctly on every
one and its `logf` on all but 5, where glibc 2.43's `expf` misses on
170,648, its `logf` on 416,908 and its `tanhf` on none
(`tests/mathcheck --all`). `make check` runs `tests/mathcheck`, which holds
the five functions to digests of 16.7 million float and 4.2 million double
results. The desktop's gcc and clang, gcc 14 on a Pi 5 and a Pi 3, the
Spark's gcc 13 and clang 18, a Mac's Apple clang 21 and the `.exe` all
compute the same ones.

Three smaller things go with it:
- RoPE's tables stay on the C library's `pow`, `cos` and `sin`, which UCRT
  and glibc compute alike: 0 of 88 million entries apart, over six bases,
  three widths and 32,768 positions.
- `decide`'s expected values summed `k * p`, which gcc vectorizes as a
  multiply and an add and clang as a chain of fused ones, and 3 of d1-3b's
  1,734 numbers came out 1e-16 apart. Each step is an `fma` now.
- The sampler sorts with `qsort`, which leaves equal keys in whatever order
  its C library's sort does. Ties go to the lower token id.

The sampler's softmax took an `expf` for every token of the vocabulary, and
on a board `core/libm.h`'s would have slowed it. In a loop shaped like it, a
Pi 5 core takes 8.2 ns an element where glibc's `expf` takes 6.8, and a
Pi 3 66.3 where glibc's takes 42.6; the Taylor series alone, with no table,
took 13.2 and 109.6. (A 9950X core goes the other way, 1.6 against 2.1.) So
the sampler moved instead to the backend's vector exponential
(`pn_k_softmax_row`, which attention's softmax uses), which no C library
computes and which beats both. One `pn_sample` on one core, over 248,070
logits (Qwen3.5's vocabulary) shaped like a model's, at temperature 0.7 and
top_p 0.95, the medians of four runs of 200 draws:

| | before | after |
|---|---:|---:|
| Ryzen 9 9950X | 984-998 µs | 566-577 µs |
| Pi 5 | 3,224-3,251 µs | 2,092-2,095 µs |
| Pi 3 | 17,843-17,857 µs | 10,284-10,318 µs |

Measured 2026-10-27 on the 9950X at 1, 8 and 16 threads, the Linux build
and the `.exe` agree byte for byte on every output compared: prefill
logits from seven files (SmolLM2-135M, LFM2.5-350M, Qwen3.5-0.8B,
Granite 4.0-350m, Gemma 4 E2B, Llama-3.2-1B, Spark-X2.5-1.7B), embeddings
from Qwen3-Embedding-0.6B and EmbeddingGemma, a Qwen3-Reranker-0.6B
ranking, 235 `decide` answers from K2-Type-0.9B and d1-3b, and a greedy
and a sampled turn from five models. On Linux the other five files'
logits, both embedders and the reranker are unchanged. Qwen3.5's and
Spark's logits move, and their nll does not: -0.0031% (t -0.16) and
+0.014% (t +1.08), paired over eight slices of up to 2,048 tokens. On a
Pi 5, Qwen3.5-0.8B's prefill and decode read within their run-to-run
spread before and after.

That is x64. On arm64, `-ffp-contract=fast` let gcc and clang each fuse a
multiply into a following add where it chose, and they chose differently:
on one paragraph's logits the Pi 5's gcc 14 and the Spark's gcc 13 wrote
one set, the Spark's clang 18 and the arm64 `.exe`'s clang 23 a second, and
a Mac's Apple clang 21 a third. neon-dp now builds with the flag off, so a
multiply and an add round once only where the source asks for it, and the
four write one set of logits from seven files at every thread count tried.
On a Pi 5, prefill, decode and nll read as before
(`backend/neon-dp/CLIMB.md`, 2026-10-27). Their C libraries agree as well:
glibc's `expf` and the `.exe`'s are one function on every float that is not
NaN, and their RoPE tables are alike to 32,768 positions.

A Mac's are not. Its `expf` is another function, which Qwen3.5's conv
takes because `core/libm.h`'s would cost 1.3% of the prefill on a Pi 5,
and its RoPE tables part from glibc's past position 4,096 for some bases.
So a Mac writes the same bits only on the other files, and only on prompts
shorter than that.

An earlier build of this port has run on Celeron N95 and N100 machines and on
a Snapdragon 7c. The speed there has not been measured: the avx2 backend was
tuned on a Zen 5 desktop, whose cores are not Gracemont's.

## What to expect

`pinfer bench`: 512-token prompt, 64 tokens generated, page cache warm.
Prefill is compute bound and uses every core; decode reads every weight exactly
once per token and is bound by the memory system, whose ceiling is
`tests/membw` streaming the same file with no arithmetic at all.

    ./tests/membw models/minicpm5-1b.pnf 4   # the ceiling, swept 1..4 readers
    ./pinfer bench models/minicpm5-1b.pnf    # three times, take the median

`--image F` adds what a picture costs before the answer's first token: the
encode, twice, because the first reads the tower in off the disk (the warm-up
leaves it out), and the prefill of a one-line question around its tokens; on
an encoder (EmbeddingGemma 2) the picture's vector instead. A file without
a vision tower says so and benches its text, so one command line serves a
whole shelf of models.

`--json` writes the same run as one JSON record on stdout, with the lines
above going to stderr: the file (name, size, SHA-256 of its tensors), the
build (backend, int8 dot product, compiler) and every timing. It reports what
ran and how fast, not the machine it ran on. `examples/bench-record.sh` adds
the machine by its parts (CPU, board, RAM, OS, governor, the Pi's throttle
flags, never a host name) and writes three runs a model to a `.jsonl`, so
results from different boards can be collected in one place.

**On an 8 GB Pi 5, check the bootloader date before believing a slow number.**
Raspberry Pi's 2024 SDRAM tuning lets 8 GB parts use the 4 GB refresh timing
rather than the slower JEDEC one, and it ships in the bootloader rather than
the kernel. An 8 GB board here, still on the April 2024 firmware, read
13.63 / 12.44 / 11.60 / 11.16 GB/s at one to four readers; after
`sudo rpi-eeprom-update -a` the same board read 13.85 / 13.35 / 12.93 / 12.47,
which is where all three 4 GB boards already sat, to 0.3%. None of the loss
shows at one reader and all of it at two or more — so a single-threaded
benchmark will not find it, and decode runs on two.

**Raspberry Pi 5** (4 GB, 4× Cortex-A76, `performance` governor, quiet board).
`tests/membw` reads 13.3 GB/s at two threads over a 1.65 GB file — one reader
gets 13.8, four lose about 10%, which is why decode runs on half the pool.
**Every row was re-benched on 2026-10-02 on tree `eeee68c`**, one pass, on
`pi5c` (4 GB, NVMe, metal case, gcc 12.2) except the ¶ row and the eight ↻
rows, which were re-benched on 2026-10-05 on tree `df19a34` (the ↻ note below
the table): before each file
the page cache dropped and the file read once, then one discarded run and
five `pinfer bench --no-warm --draft 0` runs, medians. Every window read
`get_throttled` 0x0 at both ends, 2400 MHz at every half-second sample, and
under 71 °C. Spread (slowest to fastest over the median) is under 3.2% on
every prefill and decode cell and under 4.1% in the last column. Rows marked
`-c 2048` are the files over 2 GB; their decode reads 2–4% under the
2026-09-24 pass, and a second window an hour later read the same, but run
alternately beside the binaries of `1e6ffaf` and `0596bde` this tree decodes
Llama-3.2-3B and Qwen3.5-4B within 1% of both: the board read lower that
evening, not the code (`backend/neon-dp/CLIMB.md`, 2026-10-02). Every size
of every family is here, one file each: the publisher's own quantized GGUF repacked where there is one
(MiniCPM5's Q4_K_M, LFM2.5's QAD-Q4_0), q4_1 from bf16 otherwise.

The last column is the same file decoding through the two-stage output head
(`core/head.c`): a 2-bit sketch of the head ranks the vocabulary and the
exact dot runs on a sixteenth of its rows, which is what a generation gets.
It is `pinfer bench`'s `decode (prose)` line, a greedy continuation of prose.
The `decode` column is the line every older number was taken on (token 42
after arbitrary ids, every logit exact), so it is the one to compare with
history. The gain is the head's share of a token's bytes: 27% on LFM2.5-230M,
whose head is 43% of them, 4–9% on the files over 2 GB. SmolLM2-135M and
360M have heads under 1024 wide, get no sketch, and carry the same number in
both columns.

| model | file | read/token | prefill | decode | two-stage head |
|---|---|---|---|---|---|
| MiniCPM5-1B, official Q4_K_M at `--type q6_k` † | 686 MB | 570.1 MB | 177.2 tok/s | **21.8 tok/s** | **24.7 tok/s** |
| MiniCPM5-2B, official Q4_K_M at `--type q6_k` † | 1559 MB | 1405.8 MB | 63.1 tok/s | 8.8 tok/s | 9.4 tok/s |
| SmolLM2-135M, **q8_0** from bf16 † ↻ | 147 MB | 145.3 MB | 954.5 tok/s | **76.7 tok/s** | **76.7 tok/s** |
| SmolLM2-360M, **q8_0** from bf16 † ↻ | 387 MB | 385.8 MB | 383.3 tok/s | 29.3 tok/s | 29.3 tok/s |
| SmolLM2-1.7B, **`q4_k`** + imatrix § | 1120 MB | 1118.7 MB | 77.2 tok/s | 10.3 tok/s | 10.6 tok/s |
| SmolLM3-3B, **`q4_k`** + imatrix §, `-c 2048` | 2022 MB | 2016.9 MB | 43.0 tok/s | 6.2 tok/s | 6.5 tok/s |
| Llama-3.2-1B, **`q4_k`** + imatrix § | 842 MB | 836.6 MB | 130.3 tok/s | 15.0 tok/s | 16.8 tok/s |
| Llama-3.2-3B, **`q4_k`** + imatrix §, `-c 2048` | 2119 MB | 2113.7 MB | 45.5 tok/s | 5.8 tok/s | 6.2 tok/s |
| Granite 4.0-350m, **`q6_k`** + imatrix § | 292 MB | 289.2 MB | 373.3 tok/s | 41.5 tok/s | 46.4 tok/s |
| Granite 4.0-1b, **`q4_k`** + imatrix § | 1071 MB | 1068.7 MB | 82.8 tok/s | 11.3 tok/s | 12.1 tok/s |
| Granite 4.2-3b, **`q4_k`** from bf16 §, `-c 2048` | 2358 MB | 2210.8 MB | 39.4 tok/s | 5.5 tok/s | 5.7 tok/s |
| K2-Horizon-3.7B, **`q4_k`** + imatrix § ¶, `-c 2048` | 3285 MB | 2918.1 MB | 32.5 tok/s | 4.4 tok/s | 4.7 tok/s |
| Spark-X2.5-1.7B, **`q6_k`** + imatrix § ‖ | 1406 MB | 1402.6 MB | 78.8 tok/s | 9.1 tok/s | 9.8 tok/s |
| Spark-X2.5-4B, **`q4_k`** + imatrix § ‖, `-c 2048` | 2676 MB | 2672.9 MB | 32.3 tok/s | 4.5 tok/s | 4.7 tok/s |
| LFM2.5-230M, official QAD-Q4_0 at `--type q4_0` ‡ ‖ ↻ | 164 MB | 161.7 MB | 882.8 tok/s | **75.8 tok/s** | **96.7 tok/s** |
| LFM2.5-350M, official QAD-Q4_0 at `--type q4_0` ‡ ‖ ↻ | 235 MB | 231.9 MB | 516.2 tok/s | 51.8 tok/s | 61.1 tok/s |
| LFM2.5-1.2B-Instruct, official QAD-Q4_0 at `--type q4_0` ‡ ‖ ↻ | 727 MB | 723.4 MB | 153.3 tok/s | 17.1 tok/s | 19.2 tok/s |
| LFM2.5-2.6B, official QAD-Q4_0 at `--type q4_0` ‡ ‖ ↻ | 1654 MB | 1642.7 MB | 63.6 tok/s | 7.5 tok/s | 8.3 tok/s |
| LFM3-1.7B, **`q4_k`** + imatrix § ✦ | 1148 MB | 1137.9 MB | 85.3 tok/s | 9.8 tok/s | 10.7 tok/s |
| Aion-1.0-Instruct-2.3B, **`q6_k`** + imatrix § ✶ | 1883 MB | 1878.0 MB | 62.7 tok/s | 6.7 tok/s | 7.3 tok/s |
| Qwen3.5-0.8B, **`q6_k`** from bf16 § ↻, image tower `q8_0` | 739 MB, 112 MB of it the image tower | 620.4 MB (+37.8 state) | 181.6 tok/s | 17.7 tok/s | 19.9 tok/s |
| Qwen3.5-2B, **`q6_k`** from bf16 § ↻, image tower `q8_0` | 1915 MB, 359 MB of it the image tower | 1548.8 MB (+37.8 state) | 80.8 tok/s | 7.7 tok/s | 8.7 tok/s |
| Qwen3.5-4B, **`q4_k`** from bf16 §, `-c 2048`, image tower `q8_0` | 3114 MB, 361 MB of it the image tower | 2746.0 MB (+100.6 state) | 34.3 tok/s | 4.2 tok/s | 4.6 tok/s |
| Gemma 4 E2B, **`q6_k`**, table `q4_k`, from bf16 ★, image tower `q8_0` | 3385 MB, 1321 MB of it left on disk and 183 MB the image tower | 1871.0 MB | 60.8 tok/s | 6.7 tok/s | 7.2 tok/s |
| LFM2.5-VL-450M, **`q4_k`** from bf16 ◆, image tower `q8_0` | 340 MB, 101 MB of it the image tower | 236.2 MB | 438.1 tok/s | 47.3 tok/s | 52.2 tok/s |
| LFM2.5-VL-1.6B, **`q4_k`** from bf16 ◆, image tower `q8_0` | 1224 MB, 458 MB of it the image tower | 762.3 MB | 130.1 tok/s | 16.5 tok/s | 17.7 tok/s |
| LFM2.5-VL-3B, **`q4_k`** from bf16 ◆, image tower `q8_0` | 2221 MB, 458 MB of it the image tower | 1753.1 MB | 53.3 tok/s | 7.5 tok/s | 7.9 tok/s |
| North-Micro-Vision, **`q4_k`** from bf16 ◇, image tower `q8_0` | 1917 MB, 584 MB of it the image tower | 1327.4 MB | 86.6 tok/s | 9.2 tok/s | 10.7 tok/s |
| LFM3-VL-2B, **`q6_k`**, `w_gate`, `conv_in` and `wq` at `q4_k`, + imatrix ✧, image tower `q8_0` | 1476 MB, 202 MB of it the image tower | 1264.2 MB | 84.6 tok/s | 8.8 tok/s | 9.4 tok/s |

Spark-X2.6-4B (`q4_k`, 2676 MB, 2672.9 MB read a token: X2.5-4B's bytes
exactly) has no row on this board yet.

◆ **The LFM2.5-VL rows** are pi5c on 2026-10-18 with each file's
tower, page cache dropped, one discarded run, then the median of three
`bench --image --no-warm --draft 0 -c 2048`; 0x0 at every stamp, 67 °C at
most, spread under 1.2% on prefill and decode and 2.7% in the last column.
Their texts are not the LFM2.5 text files' and are quantized from bf16
([why, and the measurement](#lfm25-vl-measured-on-what-it-is-for)).

◇ **North-Micro-Vision's row** is pi5c on 2026-10-24, tree `f72d44c`, on
the ◆ rows' protocol: page cache dropped, one discarded run, then the
median of three `bench --image --no-warm --draft 0 -c 2048`; 0x0 at every
stamp, 67.5 °C at most, spread 1.1% at most on prefill and decode and
none in the last column. A 1024 x 768 photograph is 4.07 s to encode and
6.8 s to the first token
([the measurement](#north-micro-vision-measured-on-what-it-is-for)).

✦ **LFM3-1.7B's row is another board**: `pi5a` on 2026-10-28, tree
`c421e0c`, the 4 GB Pi 5 on a 5 A supply that the ★ row calls `syl-demo`,
re-imaged since, reading microSD, gcc 14.2. The protocol is the one above
(page cache dropped and the file read once, one discarded run, five `bench
--no-warm --draft 0`, medians), 0x0 and 2400 MHz at both ends of every
window, 66.4 °C at most, spread 1.5% on prefill and 0.5% at most on decode
and in the last column. That board reads less than `pi5c`: `tests/membw`
gives 11.6 GB/s at two readers over the same 1.65 GB file, against 13.3.
Three files from the table, run in the same pass, decode 11–14% under their
rows here (LFM2.5-1.2B 134.2 / 15.2 / 17.0 tok/s, Granite 4.0-1b 80.5 / 9.7
/ 10.4, Spark-X2.5-1.7B 81.9 / 7.9 / 8.5), so LFM3's decode compares with
those three and not with the column: its 1137.9 MB a token at 9.85 tok/s is
11.2 GB/s, 97% of that board's two-reader line, where the three read
90–95%. Prefill moved less, and both ways: −12.5% on LFM2.5's `q4_0`, −2.8%
and +3.9% on the two K-quant files, which are LFM3's kind.

✶ **Aion-1.0-Instruct-2.3B's row is `pi5a`**, the ✦ board, on 2026-11-23
with the engine of tree `fb5e390`, the ✦ protocol (page cache dropped and
the file read once, one discarded run, five `bench --no-warm --draft 0`,
medians), 0x0 and 2400 MHz at both ends, 63.7 °C at most, spread 1.2% at
most on every column. It compares with
LFM3-1.7B's board and not with the `pi5c` rows, but not with LFM3's row
either: LFM3-1.7B's own file, run beside it on the same engine, read
87.9 / 11.3 / 12.3 tok/s against its row's 85.3 / 9.8 / 10.7, its decode
15% over the row taken on `c421e0c`. So the two decode figures to set side
by side are this pass's, 8.1 and 11.3, at 1529.8 and 1137.9 MB a token:
12.4 and 12.9 GB/s. Two readers decode it, as they do every file with
`q6_k` in it. Those were the `q4_k`+im file's figures (1535 MB, 1529.8 MB
a token, 64.1 / 8.1 / 8.9 tok/s). Since 2026-11-24 the row is the
`q6_k`+im file that replaced it
([below](#aion-10-instruct-23b-where-the-k-quants-read-better-than-the-checkpoint-and-gsm8k-picks-q6_k)).
Its decode, 6.7 tok/s, came first from the same board's 2026-11-23 ladder
pass. The whole row was then taken on 2026-11-24 by the same protocol on
the same board and engine (`fb5e390`; the engine is unchanged at `3adfc4e`,
whose changes are serve's and chat's): 62.7 / 6.7 / 7.3 tok/s, 0x0 and
2400 MHz at both ends, 63.1 °C at the end, spread under 1.4% on every column.
Prefill and the two-stage head were not taken for it.

✧ **LFM3-VL-2B's row is `pi5a` too**, the ✦ board, on 2026-10-28 with
tree `048bcf1`, on the ◆ rows' protocol: page cache dropped and the file
read once, one discarded run, then the median of three `bench --image
--no-warm --draft 0 -c 2048`; 0x0 and 2400 MHz at both ends, 66.4 °C at
most, spread 1.5% on prefill and 0.9% on decode and in the last column.
So it compares with LFM3-1.7B's row, not with the `pi5c` rows: its
1264.2 MB a token at 8.82 tok/s is 11.2 GB/s, 96% of that board's
two-reader line. A 1024 x 768 photograph is 1.49 s to encode and 4.4 s
to the first token
([the measurement](#lfm3-vl-2b-measured-on-what-it-is-for)).

★ **Gemma 4 E2B's row is the file shipped since 2026-10-17** (`w_gate` back
at `q6_k`, [why](#gemma-4-e2bs-text-chosen-again-after-a-picture)), on
syl-demo, page cache dropped, one discarded run, then best of three
`bench --no-warm --draft 0 -c 2048`, 0x0 at every stamp, 67 °C at most.
Its peak RSS is 2.02 GB, with no major faults after the first run. The
same protocol gives the previous file 61.2 / 7.2 / 7.8 tok/s there.

**The row this replaced** was the file shipped from 2026-10-08 to 10-17:
`q6_k` but `w_gate` at `q4_k`, 3251 MB with the tower, 1737.2 MB read a
token, 58.8 / 7.3 / 7.9 tok/s. It was benched on 2026-10-08 on branch
`gemma4-chat` `60742eb`, on `pi5c` with the protocol above (page cache dropped, one
discarded run, five `bench --no-warm --draft 0`, medians; spread 0.7% on
prefill, 0.6% on decode, 0.3% in the last column; 0x0 and 2400 MHz at every
stamp, 67 °C at most). Its file is 3068 MB and the board never reads most of
it: 1321 MB is a per-layer token table of which a token needs one 5 KB row
([below](#talking-to-it)), so it is left on the storage and the page cache
held 1745 MB through the runs, with 3.55 GB still available and a peak RSS
of 1.93 GB. Decode is 95.5% of 1737 MB at 13.3 GB/s. The 8 GB board, reading
the file off a microSD card, gives the same row (58.6 / 7.3 / 7.9 tok/s), and
512 tokens of prose take as long with the table's rows cold as warm, within
the 0.1 s of the 13.4 s run that `ppl` resolves, on the card and on NVMe.

§ **the rows marked § are K-quant builds from bf16** (see [a quantizer of our
own](#a-quantizer-of-our-own-and-what-it-changes)), promoted on 2026-09-17 and
first benched that evening, after that day's K-quant kernel climb (q6_k's
unpack is one `BIF` and its bias moved to the activations: every one of these
rows gained 5–10% of decode, see [the kernel
hill-climb](#the-kernel-hill-climb)). Seven of the
ten are smaller than the file they replaced; Qwen3.5-0.8B and Spark-X2.5-1.7B
are 6% and 18% larger, each for a fifth of the quality cost, and K2-Horizon-3.7B
is 4% larger for 9% of it. The table of what every one measured is in
[what each model is quantized to](#what-each-model-is-quantized-to-and-why).
Qwen3.5-2B and 4B joined the § rows on 2026-09-22 and were benched that day
on the same protocol: the 2B's `q6_k` is 10% more bytes than the `q4_1` it
replaced and still 4% faster to prefill, the 4B's `q4_k` 6% fewer and 14–16%
faster at both. Spark-X2.5-4B joined them on 2026-09-23: its `q4_k`+im is
the `q4_1`'s quality to the digit and 50 MB smaller, and benched beside it
on the 8 GB board it decodes 3.1% faster and prefills 5.6% slower.
¶ **the row marked ¶ was measured on the 8 GB board** (`pi5-8gb`, metal
case, same EEPROM, gcc 12.2, `tests/membw` over the same 1.65 GB file within
0.4% of `pi5c` at every thread count), in the same pass. K2-Horizon-3.7B does
run on the 4 GB board at `-c 2048` (29.5 / 4.3 tok/s on 2026-09-24), but the
page cache held 97% of the file after five runs and prefill read 8.5% under
the 8 GB board, which is the page-cache regime described below the table.
Until 2026-09-24 five more rows carried ¶ (SmolLM3-3B, Llama-3.2-3B, Granite
4.2-3b, Qwen3.5-2B and 4B), for that regime or, for Qwen3.5-2B, because a
plastic-cased 4 GB board reached 84.5 °C and throttled within five runs; on
`pi5c` all five were 100% resident before and after their runs with no swap,
on 2026-09-24 and again on 2026-10-02.
‡ **the four ‡ rows are `--type q4_0` since 2026-09-17**, the publisher's 18
bytes per block instead of the 20 a `q4_1` repack spent. The change cannot move the
answer — `pinfer logits --all` is md5-identical between the two builds — and
against the corrected 2026-09-16 `q4_1` pairs on this board it is decode
**+7.3% at 350M and +9.6% at 1.2B** with prefill flat to +4%, the byte ledger
delivered. The two builds side by side on pi5c, ABBA ×3, are in
`backend/neon-dp/CLIMB.md`.
‖ **the six rows marked ‖ gained their prefill on 2026-09-23**, when a
prompt's last layer stopped computing the columns nobody reads (on LFM2.5
that is all of it but three columns of the conv's in_proj) and the LFM2 short
conv was vectorized. Those two take 7-13% off an LFM2.5 prefill's time and
2.6% off a Spark one's, ABBA against the tree before them, and touch no
decode; the windows are in `backend/neon-dp/CLIMB.md`, "LFM2.5 and Spark-X2.5
on pi5c". In the first one-tree pass, on 2026-09-24, these were the only
rows already on `pi5c` and close to that tree, and they moved least: within
±1.6% at both, except the 230M's decode (+3.1%) and Spark-X2.5-1.7B's prefill
(+4.4%, which had had the vector GeGLU and the activation pad since). That
pass gave four rows a second window for reading under their old rows, and
the 1.2B's decode stayed 1.2% under its 2026-09-23 row in both; on
2026-10-02 it reads 17.44, level with that row.
† **the rows marked † were re-measured on 2026-09-16** against the build
that is here, three alternating pairs, and all five name a different file from
the one that shipped before: the two MiniCPM5 rows are `--type q6_k` repacks of
the same GGUFs, and the three small rows are `q8_0` instead of `q4_1`.
Until 2026-09-24 the table held four batches of different dates, boards and
trees, comparable only within a batch; every row but the ↻ rows is one pass
on one tree, so a column compares all the way down.
↻ **the eight rows marked ↻ were re-benched on 2026-10-05 on tree
`df19a34`**, after three merges moved them: Q4_0 prefill through the q8_0
panel with the −8 folded into the integer weight, which takes every LFM2.5
file, with the q8_0 panel's own loads tightened for SmolLM2; the short conv's
SiLU back on `expf` for Qwen3.5; and, for SmolLM2, decode attention split by
position where the kv heads do not divide the pool (135M has 3 of them, 360M
5) and prefill attention as a register tile. The protocol is the one above
with two changes: the page cache dropped and the file read before every run,
not once per file, and two windows half an hour apart with `7701bd7`, the
tree before the merges, alternating with it (O N N O… then N O O N…, five
runs of each a window). A cell is the median of ten. Every window read 0x0
at both ends and 2400 MHz at every half-second sample, under 73 °C. Spread
over the ten is under 2.5% on every prefill cell, under 6% on decode and
under 9.2% in the last column. Against the control in the same windows:

| file | prefill | decode | two-stage head |
|---|---|---|---|
| LFM2.5-230M | **+12.6%** | +0.1% | 0.0% |
| LFM2.5-350M | **+13.5%** | −0.5% | +0.5% |
| LFM2.5-1.2B | **+14.8%** | −0.1% | 0.0% |
| LFM2.5-2.6B | **+12.9%** | +0.1% | +0.4% |
| SmolLM2-135M | **+6.3%** | **+5.8%** | **+5.7%** |
| SmolLM2-360M | **+5.7%** | **+3.3%** | **+3.2%** |
| Qwen3.5-0.8B | −0.8% | +1.0% | +0.1% |
| Qwen3.5-2B | −0.4% | −0.5% | −0.3% |

Qwen3.5 is level: the exact SiLU was priced at +0.5% of the 0.8B's prefill
time, under this spread. The control read prefill within 1.6% of its own
2026-10-02 rows but decode and the last column 0.3–3.6% under them
(LFM2.5-2.6B 7.54 and 8.29 against 7.8 and 8.6), with `tests/membw`
unchanged at 13.31 GB/s on two readers, so the ↻ decode cells compare with
each other and with the control, and can read up to 3.6% low against the
rows above them. On the 8 GB board, with llama.cpp `11fe021`'s `llama-bench
-t 4 -p 512` alternating on the same QAD-Q4_0 bytes, the Q4_0 change puts
LFM2.5-1.2B's prefill at 153.6 tok/s against llama.cpp's 139.5 and the
2.6B's at 63.9 against 60.0: before it those two were the one head-to-head
this engine lost, by 3.5% and 6% (`backend/neon-dp/CLIMB.md`, 2026-10-05).

The sizes that are not in the table are not in the table because they do not
fit a 4 GB board. Llama 3.2 needs a HuggingFace account with access to the
gated checkpoints; everything else is a plain download.

**The four that need 8 GB have their own numbers.** Same engine, an 8 GB
Pi 5 in a metal case on bootloader 2025-05-08 (`pi5-8gb`), `performance`,
`-c 2048`, gcc 12.2, re-benched on 2026-10-02 on tree `eeee68c` with the
protocol above: one discarded run and five, medians, spread under 1.5%,
0x0 and 2400 MHz throughout, under 63 °C:

| model | file | read/token | prefill | decode | two-stage head | peak RSS |
|---|---|---|---|---|---|---|
| Granite 4.2-8b, `q4_k` + imatrix from bf16, 2026-09-23 | 5639 MB | 5405.1 MB | 15.6 tok/s | **2.4 tok/s** | **2.4 tok/s** | 5.76 GB |
| Qwen3.5-9B, `q4_k` from bf16, rebuilt 2026-09-22, image tower `q8_0` | 6250 MB, 496 MB of it the image tower | 5174.9 MB | 18.3 tok/s | **2.4 tok/s** | **2.6 tok/s** | 5.48 GB |
| MiMo-V2.6-Distill-Qwen-9B, `q4_k` from bf16, 2026-09-22 | 5754 MB | 5175.0 MB | 18.3 tok/s | **2.4 tok/s** | **2.6 tok/s** | 5.48 GB |
| Gemma 4 E4B, `q6_k` but `w_up` at **`q4_k`**, from bf16 ★, image tower `q8_0` | 5307 MB, 1585 MB of it left on disk and 184 MB the image tower | 3527.9 MB | 29.6 tok/s | **3.6 tok/s** | **3.9 tok/s** | 3.76 GB |

K2-Horizon-7B (`q4_k` + imatrix, 5840 MB, 5256.4 MB read a token) needs
this board too and has no row on it yet, and so does Nemotron 3.5 Bolt E4B
(`q6_k` with its table at `q4_k` and E4B's image tower: 5591 MB, about 3812 MB
read a token, E4B's `q6_k` body at the same geometry).

**The one that needs 16 GB.** `pi16gb`, a 16 GB Pi 5 not yet in a case,
NVMe, bootloader 2025-06-13, gcc 14.2, `performance`, the default 8192
context, tree `0cb7669` on 2026-12-02: three runs with the page cache warm,
medians, spread 0.2 tok/s on decode; peak RSS is a fourth run's VmHWM.
`tests/membw` reads 12.72 GB/s over the file at four threads, and decode
is that rate over 1476.9 MB to the digit:

| model | file | read/token | prefill | decode | two-stage head | peak RSS |
|---|---|---|---|---|---|---|
| LFM2.5-24B-A2B, `q4_k` + imatrix from bf16, 4 of 64 experts | 13590 MB | 1476.9 MB | 38.6 tok/s | **8.6 tok/s** | **9.1 tok/s** | 13.72 GB |

It always reasons. A 6933-token answer took 18 minutes at 6.4 tok/s on
average, the rate falling as the context grew, at 76.3 °C at most and
2400 MHz throughout; a typical GSM8K answer, 451 tokens, is about a minute.

★ **Gemma 4 E4B was benched on 2026-10-10 on branch `gemma4-e4b`**, same
board and protocol, spread under 0.9% on every column, 0x0 and 2400 MHz
throughout, under 63 °C. Decode is 3527.9 MB at 12.8 GB/s, 95% of the
two-reader figure below. It is on this table because of its weights and
not its memory: 3.53 GB read a token is more than a 4 GB board has free
once the system is up (3.6 GB on the Pi 4B), while on this board it holds
3.76 GB peak at `-c 2048`, 3.87 GB at 8192, and 4.00 GB having prefilled
16,384 tokens in one window (18 min, the rate falling as attention grows);
the cache grows 16 KB a token from there. Like E2B, the per-layer token
table, 1585 MB, is never streamed.

Nothing surprising happens at this size, which is the result. `tests/membw`
on that board reads 13.83/13.40/12.99/12.34 GB/s at one to four readers, and
Granite's `q4_1`, 5418.8 MB in 442.1 ms, was **12.26 GB/s, 91.5% of the two-reader
figure decode actually uses** — a *higher* fraction than MiniCPM5-1B's 86% on
the 4 GB board, because F is a fixed cost per layer and a 5.4 GB file
amortises it over eight times the bytes. The 9.8 GB of zram swap is touched
for 65 MB and then left alone. Peak RSS is the whole file plus the cache and the
two-stage head's sketch (107 MB on Granite, 264 MB on the 9B's 248k-row head),
so 8 GB is the requirement and not a recommendation. Prompt-lookup still
pays: on `pinfer bench`'s lookup line, which copies text back, 8.5 tok/s on
Granite and 11.0 on Qwen against 2.4 straight, 112 of 116 and 118 of 119
drafted tokens accepted.
Qwen prefilling *faster* than a slightly larger Granite is its eighteen
gated-DeltaNet layers, which do not attend.

That arithmetic is easiest to see on the file that row used to name, the
`q4_1` repack: 677.3 MB at the 13.04 GB/s the decode kernel sustains in
isolation is 51.9 ms against a measured 58.1 ms per token, so **F = 6.2 ms**
goes on attention, norms and pool barriers, which no weight format touches. The kernel is at
**98.6%** of the board (13.04 of 13.22 GB/s, `backend/neon-dp/CLIMB.md`):
nothing is left in it but bytes per weight. The rest of the table is that
same line: decode is bytes per token over 13 GB/s, plus a fixed cost per layer
that shows most on the smallest files — SmolLM2-135M moves 145 MB a token, an
11.1 ms read, and takes 13.4.

The three Qwen3.5 rows carry a second number because for them "read per token"
is not only the weights. Eighteen of the twenty-four layers keep a
`[16][128][128]` fp32 recurrent state instead of a KV cache, and a decode step
reads all 18.9 MB of it and writes all 18.9 MB back: **37.8 MB a token that no
weight format changes and no quantization touches**. Counting it, the 0.8B
moves 629 MB a token, and its 55.7 ms is 7.5 ms over that — which is the price
of matrices small enough that a 1.3 MB stream reads 11 GB/s where the 270 MB
lm_head reads 12.7. The measurement, and the ablation that separates the state
reads from the state writes, are in `backend/neon-dp/CLIMB.md`.

**Over 2 GB the board is the page cache, not the kernel.** Qwen3.5-4B's
`q4_1` was 2.87 GiB resident at `-c 2048` with no swap, and the whole file had
to stay cached for decode to hold 3.8 tok/s against a 4.5 tok/s byte ceiling;
its tied embedding was 675 MB of q8_0, 23% of every token's bytes, which was
the lever. The `q4_k` that replaced it pulled that lever: the embedding and head
are 521 MB of `q6_k`, the file is 177 MB smaller, and the same model is 2.33%
from its `q8_0` where the `q4_1` was 4.85%. The other `-c 2048` rows are the same story one
step back from the edge, and it shows in the spread: the five runs behind
Spark-X2.5-4B's `q4_1` median on this board ran 0.5–4.1 tok/s, Granite 4.2-3b's 1.9–5.0 and
Llama-3.2-3B's 2.5–5.3, because a 2.2–2.8 GB file does not reliably survive
in the cache from one process to the next on a 4 GB board. The top of each
range is what the board does with the weights resident — Spark-X2.5-4B at 4.1
is 85% of its 4.8 tok/s byte ceiling — and the median is what five fresh
processes averaged. SmolLM3-3B at 2.04 GB is just under the line and held
5.7 tok/s in all five runs, 89% of its byte ceiling; below that none of this
happens. Those ranges were another 4 GB board (`syl-demo`), on the `q4_1`
files. `pi5c`, with 349 MB in use at idle and no swap, kept all five `-c 2048`
files up to Qwen3.5-4B's 2.75 GB 100% resident through every run on
2026-09-24, and their spreads were 0.6–1.9%: on that board the edge is past
2.75 GB. K2-Horizon-3.7B, at 3.29 GB, is where it starts (the ¶ note above).

**The older boards**, backend `neon`, all four cores for prefill, on the files
that ship, each board on its own compiler. **All three tables were re-benched
on 2026-10-05 on tree `df19a34`** (prefill attention as a register tile and a
vector softmax, decode attention split by position where the kv heads split
unevenly), with `7701bd7`, the tree the rows before them came from, built
beside it and run interleaved in the same window as a control. The protocol
is the same on all three: before every timed run the page cache dropped and
the file read once (100% resident at every start), one discarded run per
tree, then five `pinfer bench --no-warm --draft 0` runs per tree in A B / B A
order, medians, the clock sampled every half second and never off its
nominal (1.8 GHz on the two A72 boards, 1.4 on the Pi 3 with
`temp_soft_limit=70` in a heatsink case). On the A72s each run waited for
50 °C and ended at 51–65 °C, `get_throttled` 0x0 at every start and end.
Decode reads with two
of the four cores on an A72 and three on an A53, two there for a q8_0 file
([how it is fast](#how-it-is-fast)). On the A72s, `decode` is the bench's
old stream through the exact output head, comparable with every older row;
`two-stage` is the same 64 tokens the way a chat decodes them, a greedy
prose continuation through the two-stage head (the Pi 5 table explains it):
a 2-bit sketch of the head ranks the vocabulary and the exact dot runs on a
sixteenth of it. It gains most where the head is most of the read, 17–30%
on LFM2.5, 13–16% on Granite, MiniCPM5 and Qwen3.5, and nothing on SmolLM2,
whose 576- and 960-wide heads are too narrow to get a sketch (that column
is their exact head on the prose stream). The Pi 400 and the Pi 4B are the
same core and clock on different compilers. Their decode lands within 4%,
the Pi 4B ahead on five files of seven, its runs ending 3–5 °C cooler;
their prefill is level on the two q4_0 files, and elsewhere the compiler
shows: gcc 14 on the Pi 400 is 7–10% ahead on the two q8_0 files and 1–5%
behind on the K-quant ones. Decode's five runs span 0.6–5.2% on the Pi 4B
and 0.9–7.5% on the Pi 400, the widest LFM2.5-230M there. Peak
RSS decides whether a file runs on the Pi 3 at all; on the two 4 GB boards
it is one run at `-c 4096`, while the speeds are at the default `-c 8192`,
which a 576-token bench does not feel (SmolLM2-360M 9.0 / 9.1 tok/s at the
two, 555 / 721 MB, on 2026-09-24). Since 2026-09-24 those rows grew by the
head's sketch, 19–73 MB, built at load.

| Pi 400 (4× A72), gcc 14.2, `membw` 4.07 GB/s | read/token | prefill | decode | two-stage | RSS |
|---|---|---|---|---|---|
| LFM2.5-230M q4_0 | 161.7 MB | 170.1 tok/s | 22.9 tok/s | **29.7 tok/s** | 240 MB |
| LFM2.5-350M q4_0 | 231.9 MB | 98.3 | 16.1 | 18.8 | 311 MB |
| SmolLM2-135M q8_0 | 145.3 MB | 191.0 | 23.8 | 23.2 | 246 MB |
| SmolLM2-360M q8_0 | 385.8 MB | 69.7 | 9.2 | 9.1 | 555 MB |
| Granite 4.0-350m q6_k | 289.2 MB | 85.8 | 12.2 | 13.8 | 442 MB |
| MiniCPM5-1B q4_k/q6_k | 570.1 MB | 34.6 | 6.4 | 7.4 | 740 MB |
| Qwen3.5-0.8B q6_k | 620.4 MB | 40.3 | 5.6 | 6.4 | 776 MB |

| Pi 4B (4× A72), gcc 12.2, `membw` 4.01 GB/s | read/token | prefill | decode | two-stage | RSS |
|---|---|---|---|---|---|
| LFM2.5-230M q4_0 | 161.7 MB | 170.4 tok/s | 22.7 tok/s | **29.2 tok/s** | 240 MB |
| LFM2.5-350M q4_0 | 231.9 MB | 98.2 | 16.2 | 19.2 | 311 MB |
| SmolLM2-135M q8_0 | 145.3 MB | 178.3 | 23.8 | 23.6 | 246 MB |
| SmolLM2-360M q8_0 | 385.8 MB | 63.5 | 9.4 | 9.4 | 555 MB |
| Granite 4.0-350m q6_k | 289.2 MB | 86.7 | 12.5 | 14.3 | 443 MB |
| MiniCPM5-1B q4_k/q6_k | 570.1 MB | 36.4 | 6.6 | 7.6 | 740 MB |
| Qwen3.5-0.8B q6_k | 620.4 MB | 41.4 | 5.8 | 6.7 | 776 MB |
| Gemma 4 E2B q6_k/q4_k ★ | 1737.2 MB | 12.9 | 2.2 | 2.4 | 1.94 GB |

★ Gemma 4 E2B on the Pi 4B, 2026-10-08, branch `gemma4-chat` `60742eb`, the
Pi 5 protocol (five runs, medians, spread 3.2% on prefill, 1.1% on decode and
2.8% in the two-stage column, 0x0 and
1.8 GHz at every stamp, under 61 °C), file on the USB SSD; 3.46 GB still
available mid-run. The Pi 400 was not run. This is the file shipped until 2026-10-17
(`w_gate` at `q4_k`); the one shipped since streams 1871 MB a token and was
not run on a Pi 4B. By bytes alone it would decode about 7% slower.

On the Pi 3 each run waited for 55 °C and ended at 58–64 °C, the clock at
1.4 GHz at every sample and `get_throttled` showing no live bit at either
end of any run (0x80000, the sticky soft-limit bit, from earlier in its
uptime); decode spreads 0.5–6.3%, the widest MiniCPM5-1B's, four runs at
3.70 and one at 3.49. `decode` is the exact head on
the stream every older row was taken on; `decode (prose)` is a greedy prose
continuation through the two-stage head (`core/head.c`), which reads all
four cores for its sketch on this core (`backend/neon/CLIMB.md`, 2026-10-02).
SmolLM2's heads are too narrow for a sketch, so its two columns agree. RSS
is the peak, sketch included (19–73 MB of it on the five files that build
one).

| Pi 3B+ (4× A53), gcc 14.2, `membw` 2.57 GB/s, `-c 1024` | read/token | prefill | decode | decode (prose) | RSS |
|---|---|---|---|---|---|
| LFM2.5-230M q4_0 | 161.7 MB | 87.3 tok/s | 12.6 tok/s | **16.4 tok/s** | 201 MB |
| LFM2.5-350M q4_0 | 231.9 MB | 50.2 | 9.1 | 10.8 | 272 MB |
| SmolLM2-135M q8_0 | 145.3 MB | 93.8 | 14.1 | 14.1 | 174 MB |
| SmolLM2-360M q8_0 | 385.8 MB | 34.1 | 5.6 | 5.6 | 430 MB |
| Granite 4.0-350m q6_k | 289.2 MB | 42.3 | 6.5 | 7.4 | 354 MB |
| MiniCPM5-1B q4_k/q6_k | 570.1 MB | 16.9 | 3.7 | 4.3 | 663 MB |
| Qwen3.5-0.8B q6_k † | 620.4 MB | 17.7 | 3.2 | 3.7 | 737 MB |

† Re-benched on 2026-10-09 on main `eb50e12`, the same protocol and the
same `7701bd7` control (started under 55–57 °C, ended at 62–64 °C, 1.4 GHz
at every sample, no live throttle bit). The 2026-10-05 row read 16.7 tok/s.

**The Pi Zero 2 W** is the Pi 3's four A53s at 1.0 GHz, with 512 MB in the
package. It was measured on 2026-10-25, engine `9e3c8bf`, under Raspberry
Pi OS (Debian 13, 64-bit) with `gpu_mem=16` ([below](#which-model-on-which-board)),
in a bare case. Before each run the file was read once; one run was
discarded, then three `pinfer bench --no-warm --draft 0 -c 1024`, medians.
Each run waited for 55 °C and ended at 66–71 °C, 1.0 GHz at every
half-second sample and `get_throttled` 0x0 at both ends. As the board
ships (`gpu_mem` 64) the first three rows read the same to 0.2 tok/s.

| Zero 2 W (4× A53 at 1.0 GHz), gcc 14.2, `membw` 2.28 GB/s, `-c 1024` | read/token | prefill | decode | decode (prose) | RSS |
|---|---|---|---|---|---|
| LFM2.5-230M q4_0 | 161.7 MB | 64.3 tok/s | 11.9 tok/s | **15.0 tok/s** | 198 MB |
| LFM2.5-350M q4_0 | 231.9 MB | 36.5 | 8.3 | 9.8 | 271 MB |
| SmolLM2-135M q8_0 | 145.3 MB | 68.5 | 12.4 | 12.5 | 167 MB |
| Granite 4.0-350m q6_k ‡ | 289.2 MB | 30.7 | 6.1 | 6.3 | 318 MB |

The Pi 3B+ ran the same script and engine the same day: 88.8 / 13.1 /
16.8 tok/s on the 230M, 49.7 / 9.3 / 11.1 on the 350M and 94.7 / 14.2 /
14.2 on SmolLM2-135M, the same RSS. Against it the Zero's prefill is
0.72–0.73, the clocks' 0.71, and its decode 0.87–0.91, which is the
memory's: `tests/membw` reads 2.28 GB/s here and 2.56 there (0.89), and
both boards decode at 79–84% of their own figure.

‡ Through the exact head, which the engine picks for this file on this
board by itself (`core/head.c`). It weighs the head's sketch against what
the system had available as the file was mapped, counting the cache's rows
as they are written: here the sketch, the part of the file a token
streams, the cache before its first row, a 16 MiB reserve and 32 MiB left
for the kernel come to 373 MB. On the headless board below, pinfer reads
362–367 MB as available (10^6 bytes, as pinfer prints them), so it
builds none, and a line on stderr says so. With no `PN_HEAD` the same
protocol read 31.1 / 6.3 / 6.3 tok/s there at 318 MB, with no major fault
in a kept run (2026-10-26). With its sketch, as `9e3c8bf` built it and
`PN_HEAD=sketch` still does, the resident set (342 MB) went past the 337 MB
the board had available before the trim, and each prose token re-read part
of the file from the SD card: 0.9 tok/s, 77,510 major faults a run.

Against `7701bd7` in the same windows, prefill is 1–16% faster on the A72s
and 11–36% on six files of seven on the Pi 3, most where attention is most
of a prefill: SmolLM2-135M +15–16% on the A72s and +36% on the Pi 3,
Granite +11% and +25%, SmolLM2-360M +8–10% and +23%. Qwen3.5-0.8B, most of whose layers are
linear attention, gains least, +1–2% on the A72s. On the Pi 3 it read 3.0%
slower in that window (16.7 against 17.2 tok/s), and that did not
reproduce. On 2026-10-09 the same two binaries (md5-identical) under the
same script read `df19a34` 3.6% *faster* (17.5 against 16.9 tok/s, every
run of the new tree ahead of every run of the old), and main `eb50e12`,
the † row, is 5.0% faster than the control (17.7 against 16.9), its decode
3.2 against 3.0 and prose 3.7 against 3.4. In the 2026-10-05 window the
new tree's five runs had drifted from 30.1 to 31.0 s while four of the
control's held 29.8 s. That points to the board in that window, not the code
(`backend/neon/CLIMB.md`, 2026-10-09). Decode moves where attention
or the FFN's SiLU is a large share of a token, because the neon attention
kernels and the vector exp run in every decode step too, and SmolLM2's three
and five kv heads now split by position over the four threads: SmolLM2 is
6–9% faster on the A72s and 14–19% on the Pi 3, Granite and MiniCPM5 6–7%
on the Pi 3, everything else 0–3%. Qwen3.5's +7.5% on the Pi 3 is the control
reading low, its five runs split between 2.7 and 3.0 tok/s, while the new
tree read 3.0 in all five, the old row's figure. Against the rows they
replace, the control read within 2.1% at prefill everywhere and within
2.2% at decode on 17 of 21, the four outside being the Pi 400's Granite
(−4.1%, its runs ending 11 °C warmer than that row's), its SmolLM2-135M and
the Pi 4B's Qwen3.5 (+4.2%, +4.4%), and the Pi 3's Qwen3.5 above. On the
prose stream itself the two-stage head is 11.7–25.3% faster than the exact
one on the Pi 3 (same binary, tree `ef474f7`, `PN_HEAD=exact` against the
default, six runs an arm, at three sketch readers; the fourth adds
0.6–2.3%), for 19–73 MB of RSS; Qwen3.5-0.8B's 737 MB peak is the table's
largest, 168 MB under the board's 905.

Against the 2026-09-18 rows the 2026-09-24 pass replaced, the Pi 400 was
12–105% faster at prefill and 17–34% at decode, the Pi 3 4–65% and 4–11%;
the largest prefill gains are the q6_k files (Granite, Qwen3.5), whose panel
now packs four rows.
The changes are the prefill panels (H8–H10), the pool's spin (C1) and the
reader counts (C2), all in `backend/neon/CLIMB.md` after that date. The
paragraphs below that quote 2026-09-18 numbers are a record of that day.

Two things behind those tables. **Until 2026-09-18 this backend had no
vector kernel for q4_0, q4_k or q6_k** — each ran a scalar loop that was
correct and 2–26× slow, so the week's move to those types had made every
such file slower on a Pi 3 or Pi 4 on fewer bytes (LFM2.5-230M at 9.9 / 7.1
tok/s on the Pi 3, Granite 4.0-350m at 0.8 / 0.6). The kernels exist now, in
the four-block SMULL/SMLAL/SADALP shape the q4_1 one uses, and the q4_0 rows
sit exactly where the byte ledger puts them: on the Pi 3 the q4_1 repack of
the same 230M reads 55.8 / 11.2 in the same window, so 7% fewer bytes bought
3.6% of decode, because the 10.7 ms of a Pi 3 token that is not weight bytes
does not care what format the weights are in.

**And the A53 was audited, instruction for instruction**, which is what the
Pi 3 was for. `tests/isabench` now builds on ARMv8.0 and prices what the core
actually issues: `SADALP` is half rate where every other vector op is one a
cycle; a 128-bit op occupies both FP ports and 64-bit lanes pair but still
lose (1.87 ops of half the width is 0.93 of the rate); a load and a vector op
do not dual-issue at all; post-increment addressing costs a cycle a load off
one pointer; `PRFM` is nearly free. Against that, gcc 14.2 got the four things
a hand scheduler wants — it round-robins the four accumulator chains, seeds
with `SADDLP`, pairs loads into `LDP`, finds the one-instruction bit select —
and got two wrong, only one of which matters: it spills in the q6_k dot and
the panel, and it cannot know a nibble panel holds 0..15, where four products
fit an int16 lane and one `SADALP` drains a block instead of two. **Every
decode kernel on this core sits 1.9–4× inside its memory budget, so a
hand-ordered version that is 9–13% faster on an L1-resident block buys
nothing in a token** — measured, on the B/F line to 1–2% on the q4 files —
and the room is in the prefill panel, where the nibble MAC is a C change
gcc could not make and measured −5.9% of prefill time on the Pi 3, 4/4
pairs. The asm blocks were priced and not written; `backend/neon/CLIMB.md`
has the audit, the isabench tables and every row.

A least-squares fit of `t = bytes/B + F` over those files — the method
`pinfer-tools decodefit` uses, run on each board's own numbers, arithmetic in
`backend/neon/CLIMB.md` — gives **Pi 400: B = 3.32 GB/s (91% of `membw`),
F = 3.5 ms** and **Pi 3: B = 2.10 GB/s, F = 10.7 ms**, and the new kernels
land on it: 99–102% of the line on the q4 files, 88–92% on the two q6_k ones.
The Pi 3's gemv gives up nothing: its 2.60 GB/s peak needs exactly two
readers while the model needs more than two cores for everything that is not
weight bytes, so 2.10 is 99% of the 2.12 GB/s four threads can reach. Its F
is 3.4× the Pi 400's, which is what an in-order core costs. That fit is the
2026-09-18 one, when decode read on four threads everywhere, and has not been
redone at the reader counts above: a naive line through the seven 2026-09-24
Pi 400 rows comes out with a negative F, so one line over files of three
formats read at two cores is not the instrument it was.

**Two hosts that are not the target**, for scale:

| host | backend | model | prefill | decode |
|---|---|---|---|---|
| Mac mini M4 Pro, 12 cores, Apple clang | `neon-dp` | LFM2.5-350M QAD | 1726 tok/s | 155 tok/s |
| Mac mini M4 Pro | `neon-dp` | MiniCPM5-1B | 768 tok/s | 78 tok/s |
| Mac mini M4 Pro | `neon-dp` | Qwen3.5-0.8B q4_1 | 835 tok/s | 71 tok/s |
| Mac mini M4 Pro | `neon-dp` | granite-4.0-1b q4_1 | 394 tok/s | 48.2 tok/s |
| Mac mini M4 Pro | `neon-dp` | granite-4.2-3b q4_1 | 208 tok/s | 39.4 tok/s |
| x86-64, 32 cores, gcc | `ref` | MiniCPM5-1B | 146 tok/s | 68 tok/s |
| Ryzen 9 9950X, 16 cores, WSL2, gcc 15 | `avx2` | MiniCPM5-1B q4_k/q6_k | 3066 tok/s | 106.9 tok/s |
| Ryzen 9 9950X | `avx2` | LFM2.5-1.2B QAD q4_0 | 2584 tok/s | 92.3 tok/s |
| Ryzen 9 9950X | `avx2` | Spark-X2.5-1.7B q6_k | 1334 tok/s | 44.3 tok/s |
| Ryzen 9 9950X | `avx2` | LFM3-1.7B q4_k+im | 1591 tok/s | 56.4 tok/s |
| Ryzen 9 9950X | `avx2` | Aion-1.0-Instruct-2.3B q6_k+im | 1006 tok/s | 32.8 tok/s |
| Ryzen 9 9950X | `avx2` | LFM3-VL-2B, q6_k with three classes at q4_k, +im | 1506 tok/s | 52.6 tok/s |
| Ryzen 9 9950X | `avx2` | Ling-3.0-tiny, q4_k with v_b/w_down at q6_k (7.9B, 8 of 128 experts) | 1063 tok/s | 72.0 tok/s |

The first three Ryzen rows are 2026-10-22 on tree `1984b5c` (`pinfer bench -t 16 --draft 0`,
one warm-up then seven `--no-warm` runs, medians; prefill ranges within 3% of
the median, decode 1-5%). Decode is the exact head on the bench's old stream, like every decode column
here; through the two-stage head (`decode (prose)`) the three read 117.4,
101.0 and 46.5 tok/s. LFM3's row is 2026-10-28 on tree `c421e0c`, the same
protocol, its prefill 1.5% under to 1.0% over the median and decode 3.7%
under to 1.6% over, 60.6 tok/s through the two-stage head; the LFM2.5 and
Spark files beside it in that window read 2550 / 90.6 and 1293 / 43.3 tok/s,
1-3% under their rows. LFM3-VL-2B's row is the same day on tree `048bcf1`,
the same protocol with `--image`, its prefill 3.8% under to 1.9% over the
median and decode 3.6% under to 1.3% over, 55.2 tok/s through the
two-stage head; LFM3-1.7B beside it read 1581 / 57.7, within 2.3% of its
row. Aion's row is 2026-11-24 on tree `fb5e390`, the same protocol, its
prefill 11.0% under (one run of seven) to 1.2% over the median and decode
10.3% under (the same run) to 0.5% over, 42.6 tok/s through the two-stage
head; LFM3-1.7B beside it read 1585 / 57.9 / 62.3, within 3% of its row.
Those were the `q4_k`+im file Aion shipped as first. The row is now the
`q6_k`+im file that replaced it, 2026-11-24 on tree `409f1d2` (the engine
of `fb5e390`), the same protocol on a quiet box (load 0.1 at the start):
prefill 1006 tok/s, 2.1% under to 0.5% over the median, decode 32.8,
3.4% under to 0.9% over, 35.1 tok/s through the two-stage head. Ling's row
is 2026-11-27 on tree `a4edb99`, the same protocol: prefill 1.1% under to
3.5% over the median, decode 3.2% under to 3.9% over. It reads 731.9 MB
a token, the 9 experts it routes to and not all 129 (`pinfer bench` counts
an expert bank at that share), so decode moves 52.7 GB/s, 86% of the box's
61. The rest is mostly the 18 MB of linear-attention state, read and
written back each token (`backend/avx2/CLIMB.md`, "Ling 3.0's decode on
the desktop"). Prefill is about twice the 2026-10-03 rows (1516, 1165
and 706 tok/s) with decode level. Two steps account for most of it: `VPDPBUSD`
picked at startup (15-23% here, see the VNNI paragraph under the backends)
and, on a CPU with AVX512-VNNI, a sixteen-row zmm prompt panel (21-38% by
itself; `backend/avx2/CLIMB.md` rows Z1 and Z4).
Earlier, prefill moved 15-28% after 2026-09-18 on a chunk of 128 columns and a
vector SiLU and GeGLU (`backend/avx2/CLIMB.md`). 2026-09-18 was the day `avx2`
got real kernels for q4_0, q4_k
and q6_k — until then those three types ran a scalar loop there, as they had
on the ARMv8.0 boards, and the K-quant files decoded at 6–14% of the box's
bandwidth; they reach 73–94% now, and moving the prefill panel's adds into
int16 bought every file, q4_1 included, 8–15% of prefill on top
(`backend/avx2/CLIMB.md`). The `ref` row is not a benchmark: `ref` is the
definition of correct, written to be obvious rather than fast, and gcc
happens to auto-vectorize its int8 dot.
It is what makes template, tokenizer, converter and adapter work possible on a
laptop. The Pi 5 rows are the end of a hill-climb whose every step, kept or
rejected, is in `backend/neon-dp/CLIMB.md`; the last 5% of prefill came from
link-time optimization across the backend seam, not from the kernels.

## Which model on which board

Memory decides this, not the kernels. Resident set at `-c 1024`, measured with
`/usr/bin/time -v ./pinfer bench` on the Pi 3 (2026-09-24): **182 MB** for
LFM2.5-230M, **253 MB** for the 350M, 325 MB for Granite 4.0-350m, 601 MB for
MiniCPM5-1B and 664 MB for Qwen3.5-0.8B, all at `-c 1024` on the files that
ship. So the Pi Zero 2 W (512 MB) runs the 230M and the 350M at `-c 1024`
(measured on one on 2026-10-25: 198 and 271 MB resident, the
[Zero 2 W table](#what-to-expect)), the Pi 3 (1 GB, about 760 MB free)
everything up to Qwen3.5-0.8B, a Pi 4 those plus the 1.2B, and a Pi 5
anything up to about 4B.

On a Zero 2 W the GPU's share decides how much of that is left. Raspberry
Pi OS sets `gpu_mem=64`, which leaves Linux 435 MB and about 300 MB
available after boot. That holds the 350M, but its runs re-read part of the
file from the card (2849 major faults a run). A board with no screen or
camera attached can hand 50 MB back with `gpu_mem=16` in
`/boot/firmware/config.txt`. With it, Linux has 486 MB and 337–340 MB
available after boot, the 350M's major faults drop to 2, and Granite
4.0-350m fits through its exact head, which the engine picks for it by
itself because its sketch does not fit beside it (‡ above). Turning off
what a headless board does not use (Bluetooth, audio, the camera and codec
drivers, the console's login, cloud-init and three timers;
[`docs/headless-zero.md`](docs/headless-zero.md) has the commands and the
way back) leaves 346–350 MB available and boots it in 31 s instead of 40.
The 230M reads its table row on it to 0.1 tok/s (64.2 / 11.9 / 15.1,
2026-10-26).

Without `-c`, the engine fits the context to what is there ("How long a
context is", below). On the headless board with `gpu_mem=16`, the 230M, the
350M and SmolLM2-135M get 4096. Granite gets 1024, the least a chat turn
needs, with room for 508–589 rows. A conversation with `serve` at that 1024
ran three turns to 901 rows at 6.5–6.6 tok/s, with no major fault and
nothing swapped. At the old default, 4096, the same conversation ran clean
to 1593 rows and began to swap at 1892. From 2766 rows it was down to
0.7–3.7 tok/s, with 120,000–285,000 major faults a turn (2026-10-26).

For the board as it ships, 70 MB (67 MiB) locked away on the headless board
stands in. With it held, the board read 290–301 MB available, against the
stock board's 295–300.

- **The 350M** gets 1024, with room for 6–217 rows. The rule finds no room
  for its sketch (305 MB against 286–290), so it runs exact from load:
  36.4 / 8.3 / 8.3 tok/s under the table's protocol, with at most 5 major
  faults a run. A build from before the rule, which always builds the
  sketch, read 9.7 tok/s of prose under the same balloon with at most 4,
  where the stock board itself took 2849. A conversation with `serve` at
  that 1024 ran three turns to 690 rows at 7.4–8.3 tok/s, with 128 major
  faults in its first turn and none after.
- **Granite** gets 1024 with room for 0 rows, and swaps. The same
  conversation read 5.0 tok/s in its first turn, then 0.6 and 0.3, with
  183,000 and 425,000 major faults in those two turns. The table's protocol
  read 28.2 / 3.5 / 1.9 tok/s, with about 40,000 a run. Its exact head keeps
  318 MB resident, more than the 300 MB the stock board has available, so
  Granite needs `gpu_mem=16` (`backend/neon/CLIMB.md`, 2026-10-26).

**The KV cache is the thing that grows**, and the architecture decides how
fast. `pinfer info` prints the rate, counting only the layers whose cache
actually grows:

| model | KV per token | why |
|---|---|---|
| MiniCPM5-1B | 24.0 KB | 24 layers, every one of them full attention |
| LFM2.5-350M | 12.0 KB | 16 layers, only 6 of them attention; the other 10 are a 3-tap conv whose whole state is two rows |
| LFM3-1.7B | 12.0 KB | 24 layers: 13 a 7-tap conv, 5 a 256-position ring that never grows, and the 6 full-attention layers that do |
| Spark-X2.5-1.7B | 14.0 KB | 3 layers in 4 are a 512-position ring and never grow |
| Gemma 4 E2B | 6.0 KB | 35 layers, but 28 are 512-position rings and the last 20 have no cache of their own; three full-attention layers grow |
| Gemma 4 E4B | 16.0 KB | 42 layers, 35 of them rings and the last 18 sharing; four full-attention layers of two 512-wide KV heads grow |
| North-Micro-Vision | 28.0 KB | 28 layers, 21 of them 4096-position rings (336 MiB once full, committed as it fills); the 7 full-attention layers grow |
| Aion-1.0-Instruct-2.3B | 28.0 KB | 28 layers, 21 of them 2048-position rings (168 MiB once full); the 7 full-attention layers grow |
| Ling-3.0-tiny | 72.0 KB | 24 layers, 18 of them linear attention with a fixed 1 MB state each (18 MB in all); the 6 MLA layers grow |
| LFM2.5-24B-A2B | 20.0 KB | 40 layers, 30 of them a 3-tap conv whose whole state is two rows; the 10 attention layers grow |

At 8k of context MiniCPM5-1B's cache is 197 MB on top of its weights and
LFM2.5's is 98 MB, while Spark's sliding layers stop counting after 512
positions however long the context gets. `-c 2048` cuts the growing part to a
quarter.

**The first run is slow and that is the card, not the model:** 800 MB off a
90 MB/s SD card is nine seconds, so the weights are read up front and the rate
printed rather than faulted in under the first token. `--no-warm` skips it.

## Talking to it

**The chat loop and the server keep the transcript.** A turn prefills only its
own text: the KV cache, the recurrent state of an LFM2 or Qwen3.5 layer and
the ring of a Spark window layer all stay where the last token left them. An
OpenAI client resends the whole conversation on every request, so the server
keeps the token ids the context holds and a snapshot taken just before the
generation prompt, and matches the new request against them. The third turn
of a three-turn chat on SmolLM2-360M logs `prefix 56 of 73 tokens, prefill 17`
— the last user turn and nothing else. A request that edits an earlier turn
rewinds a full-attention model to the common prefix for free, restores the
snapshot on a model with recurrent state, and re-prefills from zero only when
the edit is older than the snapshot. Taking the snapshot on Qwen3.5-0.8B,
whose 18 delta-rule states are 18.9 MB, costs 0.5 ms. Greedy answers are the
same as with `--no-cache`.

**A new conversation under the same system turn keeps it.** A client that
asks many separate questions under one system prompt diverges right after it,
which is before the snapshot above. A full-attention file rewinds there for
free; one with window layers, conv carries or delta states cannot, so the
server keeps a second snapshot at the end of the system turn (the system
message, and the tool block when there are tools), with the tokens it covers,
and restores whichever of the two is deeper and still this prompt's. It is
taken again only when the system turn changes. Twenty requests under one
616-token system turn, each with a different question, on the desktop
(9950X, all cores):

| file | user turns | reused, before → after | prefill, before → after |
|---|---|---|---|
| Gemma 4 E4B | ~600 tokens each | 0 → 11419 of 25155 | 53.0 s → 31.3 s |
| Gemma 4 E4B | a short question | 11566 → 11566 of 12333 | 3.9 s → 3.9 s |
| Qwen3.5-2B | ~600 tokens each | 0 → 11400 of 25237 | 20.3 s → 11.7 s |
| Qwen3.5-2B | a short question | 0 → 11400 of 12393 | 10.1 s → 1.7 s |

A window ring keeps one prefill chunk of slack (128 positions on avx2), so
Gemma rewinds past a short question and its answer for free and needed no
snapshot there; a question longer than that overwrote the system turn.
The second snapshot is the size of the first: 26.2 MB on Gemma 4 E4B, 7.9 MB
on E2B, 20.2 MB on Qwen3.5-0.8B and 2B, 27.5 MB on Spark-X2.5-1.7B, 0.08 MB
on LFM2.5-350M, and none on a file of full attention alone, which does not
need it. Answers and logprobs are the same bits as with `--no-cache`
(`tests/detcheck.py`, in `make check`).

**Connections.** One thread and `poll()`: up to 16 clients, 1 MB per request
(on a file that takes images, room for one picture's file or eight PPMs at
the encoder's budget on top: 17.8 MB at the smallest picture cap, 68.2 MB at
the largest; see Images), a 30 s idle timeout, a `503` with `Retry-After` for the seventeenth, and one
zero-timeout poll per generated token, so a client that slow-walks a header
holds a socket and a buffer and delays nobody. One generation runs at a time;
the rest queue. A client that hangs up aborts its own generation, streamed
or not: a failed write says so mid-stream, and a one-byte peek for end of
stream on the client's socket, beside that poll, says so for an answer that
writes nothing until its end. The next request logs a sane prefix. A
picture sent to a text-only file is the 400 that names the missing tower at
any size: such a file reads a request up to the 1 MB cap before it refuses
one for size, and an `image_url` in that megabyte is the reason given. A
content part that is not text or a picture (`input_audio`, `video_url`,
anything else) is a 400 that names its type, never dropped.

**Sampling defaults come from the file, not from this engine.** The vendors
disagree by an order of magnitude — LFM2.5 asks for temperature 0.1, Granite
4.2 and Spark for 1.0, Qwen3.5 for a presence penalty of 2.0 in one mode and
1.5 in the other — and a fixed 0.7 is wrong for all of them. The converter
writes what the model card and `generation_config.json` ask for as `gen.*`
params, with a `gen.think.*` set where the card gives one, and the engine
reads them: file, then `PINFER_OPTS`, then the command line, and `-v` says
which applied to each value. The server uses the file's values for any field
a request leaves out. `pinfer-tools retag` rewrites the tables of an existing
file at disk speed with the payload and its digest untouched, which is how
the files here got theirs without a reconversion.

The two penalties are written to every chat file, 1.0 and 0 where the card
names none, because an absent value used to fall through to the engine's own
`repeat 1.05` over the last 256 tokens, and on a model that reasons at
temperature 1.0 that was not a nudge: MiniCPM5-2B, `--think`, "how do I make
vanilla ice cream?", seed 1 (2026-10-18, Ryzen 8840HS, Windows build of
3517fc7) never closed its think block in 2500 tokens at 1.05 and drifted into
word salad after about 800 ("stirring into a soft sprite"), where the same
seed at 1.0 closed it at 961 tokens and stopped by itself at 1870 with a good
recipe. The card asks for no penalty; the engine was adding one. Since
2026-10-18 the engine's own fallback is 1.0 as well (what transformers and
vLLM apply when nobody asks, so what every card's numbers were measured
under), and it reaches only a file from before that date that carries no
`gen.repeat`. A penalty applies where a card asks for one: LFM2.5's 1.05,
the 2.6B's 1.1, and LFM3's and LFM3-VL's 1.1. The thirty-eight chat files as
they ship, read back with `pinfer info`; `·` is a value the card does not
name and the engine leaves off, and the last column says where the numbers
came from:

| file | temp | top_p | top_k | min_p | presence | repeat | thinking | from |
|---|---|---|---|---|---|---|---|---|
| aion-1.0-instruct-2.3b | 0.5 | 0.9 | 40 | · | 0 | 1 | same | the card's sample app, microsoft/Aion-Instruct-Preview-Sample (`LanguageModelOptions`); card and generation_config name none |
| gemma-4-e2b | 1 | 0.95 | 64 | · | 0 | 1 | same | card, 'Sampling Parameters' |
| gemma-4-e4b | 1 | 0.95 | 64 | · | 0 | 1 | same | card, 'Sampling Parameters' |
| granite-4.0-1b | · | · | · | · | 0 | 1 | same | card names nothing: engine's temp/top_p |
| granite-4.0-350m | · | · | · | · | 0 | 1 | same | card names nothing: engine's temp/top_p |
| granite-4.2-3b | 1 | 0.95 | · | · | 0 | 1 | same | card, 'Generation Parameters' |
| granite-4.2-8b | 1 | 0.95 | · | · | 0 | 1 | same | card, 'Generation Parameters' |
| k2-horizon-0.9b | 0.6 | 0.95 | · | · | 0 | 1 | same | card, 'Recommended settings' |
| k2-horizon-3.7b | 1 | 0.95 | · | · | 0 | 1 | same | card, 'Recommended settings' |
| k2-horizon-7b | 1 | 0.95 | · | · | 0 | 1 | same | card, 'Recommended settings' |
| lfm2.5-1.2b | 0.1 | · | 50 | · | 0 | 1.05 | same | card, 'Generation parameters' |
| lfm2.5-2.6b | 0.1 | · | 50 | · | 0 | 1.1 | same | card, 'Generation parameters' |
| lfm2.5-24b-a2b | 0.1 | · | 50 | · | 0 | 1.05 | same | card, 'Generation parameters'; generation_config the same |
| lfm2.5-230m | 0.1 | · | 50 | · | 0 | 1.05 | same | card, 'Generation parameters' |
| lfm2.5-350m | 0.1 | · | 50 | · | 0 | 1.05 | same | card, 'Generation parameters' |
| lfm2.5-vl-1.6b | 0.1 | · | · | 0.15 | 0 | 1.05 | same | card, 'Generation parameters', text |
| lfm2.5-vl-3b | 0.2 | · | 50 | · | 0 | 1 | same | card, 'Generation parameters', text |
| lfm2.5-vl-450m | 0.1 | · | · | 0.15 | 0 | 1.05 | same | card, 'Generation parameters', text |
| lfm3-1.7b | 0.1 | · | 50 | · | 0 | 1.1 | same | card, 'Sampling parameters', General row |
| lfm3-vl-2b | 0.1 | · | 50 | · | 0 | 1.1 | same | card, 'Sampling parameters' |
| ling-3.0-tiny | 1 | 0.95 | 20 | · | 0 | 1 | same | card, 'Quickstart'; generation_config the same |
| llama-3.2-1b | 0.6 | 0.9 | · | · | 0 | 1 | same | generation_config.json |
| llama-3.2-3b | 0.6 | 0.9 | · | · | 0 | 1 | same | generation_config.json |
| minicpm5-1b | 0.7 | 0.95 | · | · | 0 | 1 | temp 0.9, top_p 0.95 | card's sampling table |
| minicpm5-2b | 1 | 0.95 | · | 0 | 0 | 1 | same | card's recommended set |
| nemotron-3.5-bolt-e4b | 1 | 0.95 | 64 | · | 0 | 1 | same | card, 'Recommended Sampling'; top_k generation_config.json |
| north-micro-vision | 0.7 | 0.8 | 20 | 0 | 1.5 | 1 | same | card, its transformers example and its vLLM settings |
| qwen3.5-0.8b | 1 | 1 | 20 | 0 | 2 | 1 | temp 1, top_p 0.95, top_k 20, min_p 0, presence 1.5, repeat 1 | card, 'Best Practices', text rows |
| qwen3.5-2b | 1 | 1 | 20 | 0 | 2 | 1 | temp 1, top_p 0.95, top_k 20, min_p 0, presence 1.5, repeat 1 | card, 'Best Practices', text rows |
| qwen3.5-4b | 0.7 | 0.8 | 20 | 0 | 1.5 | 1 | temp 1, top_p 0.95, top_k 20, min_p 0, presence 1.5, repeat 1 | card, 'Best Practices', text rows |
| qwen3.5-9b-mimo26 | 0.6 | 0.95 | 20 | · | 0 | 1 | same | generation_config.json |
| qwen3.5-9b | 0.7 | 0.8 | 20 | 0 | 1.5 | 1 | temp 1, top_p 0.95, top_k 20, min_p 0, presence 1.5, repeat 1 | card, 'Best Practices', text rows |
| smollm2-1.7b | · | · | · | · | 0 | 1 | same | card names nothing: engine's temp/top_p |
| smollm2-135m | · | · | · | · | 0 | 1 | same | card names nothing: engine's temp/top_p |
| smollm2-360m | · | · | · | · | 0 | 1 | same | card names nothing: engine's temp/top_p |
| smollm3-3b | 0.6 | 0.95 | · | · | 0 | 1 | same | card |
| spark-x2.5-1.7b | 1 | 0.95 | 0 | · | 0 | 1 | same | card and generation_config.json |
| spark-x2.5-4b | 1 | 0.95 | 0 | · | 0 | 1 | same | card and generation_config.json |
| spark-x2.6-4b | 1 | 0.95 | 0 | · | 0 | 1 | same | card and generation_config.json |

Three files were wrong before this pass for a different reason: K2-Horizon-0.9B
(a third-party GGUF whose template id was not mapped to its card, so it had no
`gen.*` at all and ran at the engine's 0.7 where its card says 0.6) and the
two Llama 3.2 files (converted before the converter wrote `gen.*`, so they
ran at 0.7/0.95 where their `generation_config.json` says 0.6/0.9).

**Reasoning and the repetition penalty.** The penalty is not applied inside
a reasoning block (`core/generate.c`, `pn_sampler_hold_repeat`); the context
keeps filling, so the answer that follows is penalised against the reasoning
it just wrote, as anywhere else, and the presence penalty is untouched because
Qwen's card gives its thinking-mode value for the block itself. Reasoning
repeats its own words by nature: a plan is restated, a budget re-added, a
recipe drafted twice. A penalty there pushed the model off its own thread
rather than off a loop, and the measurement below is what put the hold in
(2026-10-18, with the penalty counted as it was then: once per occurrence,
over the last 256 tokens generated). Eight open prompts where words
legitimately repeat (a recipe, two explanations, a short story, a trip plan,
a soup, a moving-day schedule, dog training), two seeds each, every model
with `--think`, cap 3000 tokens, the file's card values for everything but the
penalty: (a) the card's repetition penalty as the file carries it, (b) 1.05
everywhere, the engine's old default, and for the cards that ask for a
penalty, LFM2.5-2.6B's 1.1 and LFM3-1.7B's, (c) that penalty held inside the
block. `cap` is runs that hit 3000 tokens, `unclosed` the ones still
reasoning at the cap, `think` the median reasoning tokens, and `derailed` the
runs read as broken: an unclosed block, a hard loop (one eight-word window
five or more times), or script mixing in an English answer (Chinese or
Cyrillic breaking in). The ten files whose cards ask for no penalty were
taken on 2026-10-18, the old way: Granite 4.2, K2-Horizon-0.9B and MiniCPM5
on a Ryzen 8840HS (Windows x64, 489b38f); Qwen3.5-0.8B/2B, K2-Horizon-3.7B
and Gemma 4 E2B on the Spark's 20 Arm cores (neon-dp); Qwen3.5-4B and Gemma 4
E4B on a Ryzen 9950X (avx2), where the (b) column of Qwen3.5-4B was also
taken on the 8840HS: 16 of 16 capped, 11 unclosed, 12 derailed there. Their
(a) rows are at 1.0, where no rule runs, so only their (b) rows depend on
how the penalty is counted.

Taken 2026-10-18, the penalty counted once per occurrence over the last 256
tokens generated:

| model | penalty | cap | unclosed | think | derailed |
|---|---|---|---|---|---|
| MiniCPM5-2B | (a) 1.0, card | 1 | 0 | 146 | 1 |
| | (b) 1.05 | 4 | 3 | 124 | 4 |
| MiniCPM5-1B | (a) 1.0, card | 1 | 0 | 170 | 0 |
| | (b) 1.05 | 0 | 0 | 165 | 1 |
| K2-Horizon-0.9B | (a) 1.0, card | 5 | 1 | 378 | 1 |
| | (b) 1.05 | 3 | 0 | 590 | 0 |
| K2-Horizon-3.7B | (a) 1.0, card | 6 | 2 | 1108 | 2 |
| | (b) 1.05 | 9 | 3 | 1540 | 4 |
| Qwen3.5-0.8B | (a) 1.0, card | 7 | 2 | 1974 | 2 |
| | (b) 1.05 | 6 | 1 | 1443 | 2 |
| Qwen3.5-2B | (a) 1.0, card | 14 | 5 | 2690 | 5 |
| | (b) 1.05 | 11 | 5 | 2410 | 6 |
| Qwen3.5-4B | (a) 1.0, card | 7 | 5 | 1847 | 5 |
| | (b) 1.05 | 14 | 8 | 2846 | 9 |
| Granite 4.2 3B | (a) 1.0, card | 4 | 0 | 241 | 0 |
| | (b) 1.05 | 4 | 0 | 324 | 0 |
| Gemma 4 E2B | (a) 1.0, card | 0 | 0 | 614 | 0 |
| | (b) 1.05 | 0 | 0 | 605 | 0 |
| Gemma 4 E4B | (a) 1.0, card | 0 | 0 | 655 | 0 |
| | (b) 1.05 | 0 | 0 | 691 | 0 |

Taken 2026-10-28 on the 9950X (abf776c), the penalty counted as it ships,
once for each distinct id of the whole context:

| model | penalty | cap | unclosed | think | derailed |
|---|---|---|---|---|---|
| LFM2.5-2.6B | (a) 1.1, card, everywhere | 1 | 0 | 1167 | 0 |
| | (b) 1.05 everywhere | 0 | 0 | 1059 | 0 |
| | (c) 1.1 outside the block only | 1 | 0 | 1096 | 0 |
| LFM3-1.7B | (a) 1.1, card, everywhere | 6 | 5 | 1526 | 5 |
| | (c) 1.1 outside the block only | 5 | 4 | 1542 | 4 |

Three things in it. Where a card asks for no penalty, adding one did not help
the thinking: it derailed Qwen3.5-4B in 9 runs against 5 (reasoning that
decays into word lists — "wallpaper desktop wallpaper home office workspace
living room" — or into Chinese), MiniCPM5-2B in 4 against 1 (the vanilla ice
cream failure that started this, reproduced on three more prompts) and
K2-Horizon-3.7B in 4 against 2, and it lengthened the reasoning of every
model whose block it did not break. Only K2-Horizon-0.9B went the other way,
one hard loop at 1.0 ("Highland Plateau" region of the "Highland Plateau"
region of ...) that 1.05 prevented; the card's value stays, because a global
penalty that fixes one 0.9B and breaks a 4B is not a default, and `--repeat
1.05` is one flag away. Where a card does ask for a penalty, applying it
inside the block was what hurt, counted the old way: on 2026-10-18
LFM2.5-2.6B at its own 1.1 reasoned to the cap in 9 of 16 runs and never
closed 4 of them (median 2309 reasoning tokens), where the same 1.1 held
inside the block capped once and closed every block, as a blanket 1.05 did,
and the hold went in. Counted once per id of the context, that difference
is gone: inside the block or held, LFM2.5-2.6B caps once and closes every
block, its reasoning 9% longer without the hold (paired over the 16 runs,
`t` 1.1). LFM3-1.7B leaves 5 blocks of 16 open at the cap without the hold
and 4 with it: the story and the three-day trip at both seeds either way,
and the moving-day schedule once more without it. It drafts the 400-word
story inside the block and counts its words again, prices the trip leg by
leg, lays the schedule out as a table, and is still at it after 3000 tokens,
with no hard loop and no script mixing under either. The hold is what ships;
on these prompts it no longer changes an outcome for either file. The
Granite and schedule-prompt cap hits in both 2026-10-18 columns are long
legitimate answers (hour-by-hour tables), not derailments, and Gemma 4 did
not move at all. A drafted step draws exactly what a plain one would: the
state is read per draw, after the previous token was classified, and
`--draft 0` against the default is byte-identical with fp32 activations
(`PN_NO_I8=1`), as it was before the change. On the 8840HS run of MiniCPM5-2B
that reported the bug, the fix is the file carrying `gen.repeat 1.0`; the
hold is what kept a card's penalty, counted the old way, from doing the same
thing.

**The penalty counts an id once.** A logit moves once for each distinct id
the context holds, however often the id is there (`pn_sample`, held to
it by `tests/samplecheck.c`): that is how transformers, vLLM and llama.cpp
apply a repetition penalty, so it is what a card's 1.05 or 1.1 was chosen
under. The 2026-10-18 rows above were taken with the penalty applied once per
occurrence, which compounds (1.1^6 = 1.77 for an id written six times) and
leaves an answer unable to restate the numbers its reasoning has just worked
out: LFM2.5-2.6B reasoned its way to 17 × 23 = 391 and answered "The product
of 11 and 13 is 143", and LFM3-1.7B, asked for x in 3x + 7 = 25, wrote 18/3,
then 18/1, then a question nobody had asked. Four short math prompts (17 ×
23, a train's average speed, 3x + 7 = 25, GSM8K's clips), two seeds, each
file at its own defaults on the 9950X (2026-10-28), counting the runs whose
final answer is right, with no stray `</think>` and inside the cap:

| file | once per occurrence | once per id | `--repeat 1` |
|---|---|---|---|
| LFM3-1.7B, `--think`, cap 1500 | 1 of 8 | 7 of 8 | 7 of 8 |
| LFM3-1.7B, no reasoning, cap 1000 | 4 of 8 | 8 of 8 | 8 of 8 |
| LFM2.5-2.6B, `--think`, cap 1500 | 2 of 8 | 7 of 8 | 7 of 8 |

The run both right-hand columns miss is the same one in each, a block long
enough (1425 tokens on LFM3, 1470 on LFM2.5-2.6B) to leave its answer 75 and
30 tokens before the cap. On LFM3's four open prompts (a recipe, an
explanation, a trip plan, a story) neither rule looped or mixed scripts.

**The context is the prompt and the answer.** The repetition penalty counts
every id the model has read or written: the prompt with its template's
tokens, a chat's earlier turns and the answer so far, as transformers counts
`input_ids` and vLLM a request's prompt and output (llama.cpp counts the
last 64 tokens, the prompt's among them). The presence penalty counts the
answer alone, as vLLM's does. Until 2026-10-28 the repetition penalty
counted the last 256 tokens pinfer had generated, and the CLI's presence
penalty every token generated since the CLI started; the math table above
and the 2026-10-18 rows of the hold table were taken that way; the hold
table's LFM2.5-2.6B and LFM3-1.7B rows were taken again with the whole
context. Three of the 19 cases in `tests/sample/golden.txt` fail under the
old rule, the ones with a prompt or an id 400 tokens back. The template's
ids count with the rest, which can move a stop: LFM3 ends the user's turn
with the same `<|im_end|>` it ends its own with, and at the 0.1 temperature
its card asks for, whatever a penalty takes off a logit counts ten times
over. Asked for 17 × 23 with `--think` at seed 1, LFM3 now goes on past
"= 391" to show the working, where `--show-top` gives the stop token 0.75.
On the math prompts above the rows still score 7, 8 and 7 of 8, the same
runs right, though 14 of the 24 answers changed. Files whose cards ask for
no repetition penalty draw as before: seeded 160-token answers from
Qwen3.5-0.8B (at its presence 2), Gemma 4 E2B, Granite 4.0-1b, Llama-3.2-1B,
LFM2.5-VL-3B and SmolLM2-360M are the same bytes under both rules.

**top_p is a share of the top k.** With both set, the nucleus is top_p of
what the k most likely hold, the distribution renormalised over them, as
transformers, vLLM and llama.cpp all apply it, and nothing past the k is
ever drawn (`pn_sample`, held by `tests/samplecheck.c` to a table of
transformers' own distributions that `tests/sampleref.py` writes). Before
2026-10-28 pinfer measured top_p against the whole vocabulary, and where the
k held less than that it searched past them. Nine files set both: Gemma 4
E2B and E4B and Nemotron 3.5 Bolt at top_k 64, North-Micro-Vision, MiMo and
Qwen3.5 at 20 (the 0.8B and 2B only when reasoning). On Qwen3.5-0.8B with
`--think` at its card's settings, four prompts (a story, 17 × 23, a trip
plan, an explanation for a child) and 2400 draws on the 9950X, the top 20
held less than 0.95 at 742 of them (31%), and the old rule drew from past
the 20 about 4.2% of the time, some 25 tokens of a 600-token block. Gemma 4
E2B's top 64 held at least 0.95 at all 1600 of its draws on the same
prompts (median 1.0000), and its seeded answer was the same bytes under
both rules. With no top_k and no top_p, the candidates are now the whole
vocabulary down to min_p, as transformers draws, where they were the 1024
most likely. No shipped file asks for that: LFM2.5-VL's min_p 0.15 at
temperature 0.1 ends well inside the 1024, and those files draw as before.
Seeded 160-token answers from LFM2.5-350M, Llama-3.2-1B, Qwen3.5-0.8B
without reasoning, LFM2.5-VL-450M and SmolLM2-360M, and greedy Granite
4.0-1b's, are the same bytes under both rules.

**Reasoning has a budget.** `--think-budget N` (`think_budget` on a request)
closes the block for the model after N reasoning tokens with the phrasing
Qwen documents for it, and the answer follows. On a terminal the reasoning is
dimmed; on the API it arrives as `reasoning_content` beside `content`, the
convention the OpenAI-compatible reasoning servers share. `reasoning_effort`
turns thinking on and scales the budget (low halves the file's `gen.think.budget`,
high doubles it); on Granite 4.2 `"low"` also reaches the prompt, and on
K2-Horizon each level opens a different marker. On Spark-X2.6 the system
text names `thinking_effort=low` for `"low"` and `=high` for anything else.
Which of the three a model
is — no block, a switch, or always reasoning, as LFM2.5-thinking and K2 are
— is in `/v1/models` as a `pinfer` block beside the OpenAI fields, with the
medium budget; the web example reads it to draw the right control.

**How long the medium budget is.** The model never sees the budget and
cannot aim at it: a budget of B is the model's own trace, cut at B and closed
for it. So each file's `gen.think.budget` was chosen by cutting real traces
(2026-10-19/20, `docs/think-budget/`): GSM8K, MATH-500 and ARC-Challenge
slices, thinking on at the file's sampling with a cap of 8192, then every
trace that ran past B cut there, closed and answered again, at B from 256 to
6144. The budget is the smallest B within a point of the trace left to run
and not distinguishable from it (paired, `|t| < 2`); Qwen3.5-2B,
Spark-X2.5-4B and LFM2.5-2.6B never pass and take the top of the grid. The
old default of 384
cost every file 3 to 14 points, and on Qwen3.5 a cut that early answered
8 to 9 points *worse* than thinking off: the cut model carries on reasoning in
the answer. Pooled over the three sets:

| file | reasoning median / p90 | thinking off | at 384 | budget | at the budget | to 8192 | Pi 5 s, mean / at most |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 8192 / 8192 | 43.9 | 36.6 | 4096 | 49.7 | 50.4 | 200 / 206 |
| Qwen3.5-2B | 7835 / 8192 | 72.2 | 64.1 | 6144 | 76.6 | 77.9 | 553 / 706 |
| Qwen3.5-4B | 2885 / 8192 | 90.4 | 81.6 | 6144 | 93.6 | 93.6 | 705 / 1336 |
| Qwen3.5-9B | 2631 / 8192 | 94.2 | 86.2 | 6144 | 94.8 | 95.7 | 1220 / 2363 |
| MiMo-V2.6-Distill-Qwen-9B | 179 / 2860 | 87.8 | 88.3 | 4096 | 92.3 | 92.8 | 267 / 1575 |
| Gemma 4 E2B | 524 / 2193 | 87.6 | 86.7 | 3072 | 90.1 | 90.4 | 119 / 427 |
| Gemma 4 E4B | 474 / 1640 | 87.0 | 89.8 | 3072 | 92.2 | 92.8 | 171 / 788 |
| Nemotron 3.5 Bolt E4B | 387 / 1562 | 88.4 | 90.4 | 2048 | 91.4 | 92.2 | - |
| Granite 4.2-3b | 669 / 6214 | 80.9 | 81.7 | 6144 | 92.2 | 92.7 | 293 / 1078 |
| Granite 4.2-8b | 1062 / 7464 | 86.6 | 84.6 | 6144 | 94.2 | 94.9 | 852 / 2560 |
| SmolLM3-3B | 677 / 3844 | 68.0 | 83.2 | 4096 | 91.0 | 91.7 | 189 / 630 |
| LFM2.5-2.6B | 334 / 2837 | - | 86.0 | 6144 | 88.8 | 89.8 | 116 / 740 |
| MiniCPM5-1B | 1694 / 8192 | 51.9 | 56.3 | 6144 | 67.6 | 68.0 | 106 / 249 |
| MiniCPM5-2B | 1080 / 6567 | 81.0 | 83.3 | 6144 | 92.2 | 92.7 | 205 / 654 |
| Spark-X2.5-1.7B | 725 / 8192 | 71.7 | - | 4096 | 84.2 | 85.0 | 161 / 418 |
| Spark-X2.5-4B | 454 / 8192 | 85.6 | - | 6144 | 90.0 | 93.3 | 358 / 1307 |
| K2-Horizon-0.9B | 344 / 1382 | - | 66.1 | 4096 | 78.6 | 78.7 | (N95: 22 / 151) |
| K2-Horizon-3.7B | 116 / 1019 | - | 87.3 | 6144 | 93.3 | 93.8 | 100 / 1307 |

Spark-X2.6-4B (2026-10-22) carries 6144 without the grid. Its config is
X2.5-4B's, whose run took the top of the grid while still gaining, and 6144
is the fallback in any case. A sanity run stood in for the measurement:
`pinfer serve` on the CPU, the shipped file, the default `thinking_effort=high`
prompt, one seed, cap 8192. 29 of 30 GSM8K traces close inside 6144 (median
136 tokens). The thirtieth argues with an ambiguous question to the cap and
is right when cut at 6144. That is 93.3% unbounded, 96.7% cut at 6144 and
90.0% with thinking off. Nine MATH-500 traces all close by 5869 (median 1167)
and 8 of 9 are right.

Nemotron 3.5 Bolt E4B (2026-10-23) ran the grid as E4B did: vLLM in bf16 on
the 5090, 900 traces and 2074 cuts in 533 s. It reasons less than E4B
(median 387 tokens against 474, and 98% of traces close before the cap
against 89%), and it answers better with thinking off (88.4 against 87.0).
At the top its curve is flatter and noisier. 2048 is −0.8 against the trace
left to run (t −1.8) and is the smallest point that passes. 3072 (−0.8,
t −2.3) and 4096 (−0.4, t −2.0) just miss, and 6144 is −0.1. The rule takes
2048. MATH-500 on its own plateaus at 6144, as it does on E4B. It has no Pi 5
column because the file has no Pi 5 row yet.

LFM2.5-2.6B (2026-10-28) ran the grid again once the repetition penalty
counted the whole context once per id (`abf776c`), its card's 1.1 still held
inside the block: vLLM in bf16 on the 5090, 900 traces and 2181 cuts in
1728 s. Counted the old way, once per occurrence over the last 256 tokens
generated, the penalty held every answer down, the trace left to run as much
as the cuts, and the grid read 2048: 62.6 against 63.1 to 8192, and 55.4 at
384. Counted as it ships, the trace run to 8192 answers 89.8 and no point
passes. 6144 is −1.0 against it (t −2.7), 4096 −1.4 (t −2.7) and 2048 −2.2
(t −4.0), so the file takes the top of the grid. MATH-500 is still gaining
there; GSM8K and ARC are a point under at 2048 and closer above it. The wait
on a Pi 5 grows with the budget: the mean reasoning goes from 643 tokens to
965, 77 s to 116 s, and the ceiling from 247 s to 740 s. The shipped file
through `pinfer` itself, 30 of the questions run unbounded on the CPU,
reasons as long as the bf16 run (−0.08 in log, t −1.2) and gets 29 of them
right, against 91.7% for the GPU run's two seeds (t 1.1).

The seconds are reasoning before the first answer word on a Pi 5 at the
decode rates above, averaged over the questions and then the ceiling, which
is the budget itself; most traces close long before it, so the mean is what
a person waits. The runs were bf16 on a GPU, sampled through
`core/sampler.c`'s penalties and pinfer's own prompts and tokens; the
shipped Gemma 4 E2B, Qwen3.5-2B and LFM2.5-2.6B files through `pinfer`
itself reason as long or a little longer (`docs/think-budget/README.md`).
Low and high stay half and twice: half keeps most of the gain at half the
wait. On Qwen3.5-4B and 9B, low is about what thinking off gets for minutes
of reasoning, so `"none"` is the faster way there. A file that reasons and
carries no budget gets 6144, the top of the grid, where only LFM2.5-2.6B is
still distinguishable from its trace run to 8192 (1.0 short, t −2.7). A
budget that comes from `reasoning_effort` is held to half the room left for
the reply (the context after the prompt, or max_tokens), so a large budget
cannot leave the content empty; a `think_budget` the client names itself is
taken as asked.

**How long a context is.** Without `-c`, the file and the board decide it
(`pn_ctx_default`, `core/model.c`), for `serve` and for `run` and `chat`
alike. A file that reasons gets room for high effort: twice its medium budget,
plus 4096 for the prompt and the answer, so 16384 at a budget of 6144 and
10240 at Gemma 4's 3072. A file that does not reason keeps what it always had,
4096 under `serve` and 8192 on the command line. Then the board: the KV cache
is f16 and mapped lazily, so a short chat costs only its own length, but a long
trace touches all of it. At load, the cache at that length, the whole file and
400 MB for the rest of the process and the kernel's slack have to fit what the
OS calls available. Where they don't, the context shrinks to what does, down
to 4096, and one stderr line gives the numbers. The cost per token comes
from the engine's own layer geometry, so a hybrid keeps its whole context
where a dense file the same size gets cut. `serve` on pi5c, a 4 GB Pi 5 with
3.95 GB available after warming the file (2026-10-20, each file carrying its
`gen.think.budget` as `gendefaults` writes it):

| file | file | KV / token | budget | wants | gets | why |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | 3.11 GB | 32 KB | 6144 | 16384 | **12288** | 0.54 GB of cache at 16384; 0.41 GB is left |
| K2-Horizon-3.7B | 3.29 GB | 144 KB | 6144 | 16384 | **4096** | 2.43 GB at 16384, 0.24 left: the floor, which fits beside the 2.92 GB a token reads |
| Gemma 4 E2B | 3.39 GB | 6 KB | 3072 | 10240 | 10240 | three of its 35 layers grow: 63 MB at 10240 |
| Spark-X2.5-4B | 2.68 GB | 36 KB | 6144 | 16384 | 16384 | 0.60 GB fits |
| Granite 4.2-3b | 2.36 GB | 80 KB | 6144 | 16384 | **14080** | 1.35 GB at 16384, 1.18 left |
| SmolLM3-3B | 2.02 GB | 72 KB | 4096 | 12288 | 12288 | 0.91 GB fits |
| Qwen3.5-2B | 1.91 GB | 12 KB | 6144 | 16384 | 16384 | |
| LFM2.5-2.6B | 1.65 GB | 16 KB | 6144 | 16384 | 16384 | loaded again 2026-10-28; see below |
| MiniCPM5-2B | 1.56 GB | 42 KB | 6144 | 16384 | 16384 | |
| Llama-3.2-3B | 2.12 GB | 112 KB | - | 4096 | 4096 | does not reason |
| SmolLM2-1.7B | 1.12 GB | 192 KB | - | 4096 | 4096 | does not reason |

LFM2.5-2.6B's row is the file at the budget of 6144 it has carried since
2026-10-28, loaded on pi5c that day with MemAvailable at 3774928 kB in
`/proc/meminfo` before the load: it gets the 16384 it wants, 0.27 GB of
cache. At its earlier 2048 it wanted and got 8192.

The available figure moves between loads (3.83 to 3.97 GB on pi5c that day),
so the shrunk lengths move by a few hundred tokens. The 400 MB is measured:
Granite 4.2-3b at high effort held 101 MB of anonymous memory beyond its cache
rows, and with 285 MB of MemAvailable left over the kernel had begun to swap
(457 pages in the run). With the reserve at 400 MB, the same file loaded after
the page cache was dropped got 13568, and a high-effort request with a
12688-token prompt filled 13253 of them: the budget was held to 440 of the 880
left, and the answer came back in 565 tokens, 995 s in all (prefill 823 s),
peaking at 3.47 GB resident (1.16 GB of it the cache and the rest of the
process, 2.30 GB the file) with no page swapped out.

**On a small board** that 400 MB is more than the board has available in
all. So 4096, and anything under it, is weighed on the terms the head's
sketch is weighed on (`core/head.c`, measured on a Pi 3B+ and a Zero 2 W):
the part of the file a token reads, the cache, the drafter `chat` and
`serve` run with at its longest, 16 MiB for the rest of the process and
32 MiB for the kernel. 4096 stays wherever those fit it. Where they don't,
the context is the round number of rows they leave room for, and never less
than 1024, where the line says that a long reply may swap. 1024 holds a
chat turn. `tests/draftwork`'s eight prompts ran through the seven files of
the Pi 3B+ table, at each file's own sampling and three seeds, with
reasoning off (2026-10-26). A turn took 352 rows at the median, template and
default system prompt included, and 91–791 where the model ended it. Three
of the 162 went past 1024: MiniCPM5-1B's quote once, at 1056, and two
SmolLM2-135M turns that ran on. On a Zero 2 W, Granite 4.0-350m gets 1024
([Which model on which board](#which-model-on-which-board)):

    pinfer: context 1024, not 4096: at 4096 the cache (119 MB), the 292 MB of the file a token reads, the drafter and the rest (57) come to 468 MB, and 365 MB is available, room for 508 rows; 1024 is the least a chat turn needs, so a long reply may swap (-c sets it)

**Markdown on a terminal.** When stdout is a terminal, the chat and one-shot
answers go through `core/mdterm.c`, which turns the Markdown models write
into terminal styles as the tokens arrive:

| Written | Shown |
| --- | --- |
| `#` to `######` and a blank | bold cyan to the end of the line, the `#`s gone |
| `**b**` `*i*` `***both***`, `__b__` `_i_` | bold, italic, both; `_` never inside a word, so `model_name` survives |
| `~~s~~` | strikethrough |
| `` `code` ``, ```` ``a `b` c`` ```` | yellow; the closing run matches the opener's length |
| ```` ``` ```` or `~~~` fences | contents yellow and untouched, the fence lines and info string hidden |
| `-` `+` `*` `1.` `1)` list markers | bold, kept as written and never renumbered |
| `> quote` | a dim `\|`, the rest inline |
| `---` `***` `___` alone on a line | dimmed |
| `[label](url)` | underlined blue label, then ` (url)` dimmed |
| `\` before punctuation | the punctuation, outside a formula; before anything else the backslash stays (`C:\temp`) |
| `$x$` `\(x\)`, `$$x$$` `\[x\]` | as written, delimiters and all, in the style around them: no escapes and no emphasis inside |
| pipe tables | pipes and spacing as written, formatting inside cells; nothing padded |

It is a streaming subset, not CommonMark. What is on the screen cannot be
taken back, so `**` opens bold as soon as a non-space follows it and an
unclosed style ends at the newline. Only two things are held back: a line
start that could still be a fence, rule or list marker (up to 64 bytes) and a
link waiting for its `)` (up to 512); a buffer that fills prints what it held
as written, so nothing is ever lost. Containers do not nest (a fence inside a
quote is text), and reference links, images, HTML and setext headings have
no parser of their own; their text passes through. Lines are wrapped by the
chat's word wrapper, which counts the escapes as zero width.

**Formulas print as written.** Models write LaTeX in their Markdown, and an
OCR file's page has it wherever the page has a formula, where `\{`, `\\` and
`\,` are not Markdown escapes and the `*` of `x^*` is not emphasis. So a
formula is printed the way a code span is, as written, with no style of its
own. The rules are those of `_MATH` in `tools/pinfer_tools/ocrscore.py`, the
tree's one definition of a formula, as far as a stream can keep them. A `$`
opens when it is not escaped (`\$` is a dollar sign), not doubled, and has
something after it on its line; it ends at the next unescaped `$`, or with
the line. `$$`, `\(` and `\[` end at `$$`, `\)` and `\]` and may span lines,
which then have no block markers, but a blank line, which no LaTeX formula
holds, ends them too, so one left open costs a paragraph and not the rest of
the answer. Inside, a backslash pairs with the byte after it, so `\$` and
`\\` end nothing. Where a stream cannot keep the regex's rules:

- The regex takes a `$` only when its closing `$` is on the line. A stream
  cannot wait to see, so like `**` a `$` opens at once, and a price prints
  the rest of its line as written: `only $5 for **you**` shows its stars,
  and in `$5 and $x^*$` the price pairs with the formula's opening `$`, so
  the `*` is read as emphasis. Since a formula has no style, the price
  itself looks as it should.
- The regex's closing `$` is never followed by a digit, so `$5 and $10` is
  two prices, but that leaves the second `$` free to open a formula. Here the
  second `$` ends the span, whatever follows it, and opens nothing, so the
  pair prints as written either way and what follows is Markdown again. A
  span opened there would print as written to the end of the line.

**A task that does not answer in Markdown prints as written.** An OCR file's
task says what form its answer takes (`core/ocr.h`), and only `markdown`
goes through the Markdown. Plain text, a table (the HTML its OTSL becomes,
or the OTSL itself with `--tables otsl`), LaTeX, JSON, LightOnOCR-3's blocks
and OvisOCR3's layout keep the decoding below and nothing else, so their
backslashes, quotes and stars are the model's, and the word wrapper leaves
them alone: one of its breaks is a newline in what is copied off the screen,
and a JSON string with one in it is no longer JSON. The terminal wraps them
instead. A page sent with no text runs the task its file gives such a page
(the one whose prompt is `image.prompt`, or the one that sends the picture
alone), and for all three OCR files that is the Markdown `document` task,
which keeps the renderer, as `--task document` does.

The model's controls become `?` before any Markdown is read, so an answer
cannot send the terminal an escape sequence of its own: the only escapes out
are the renderer's SGR, and every answer — finished, cut off by `-n`, or
stopped with Ctrl-C — ends with the style reset before the stats line. The
reasoning goes through the same renderer without styles, which keeps that
filtering and leaves the dim around it intact. A pipe, `--raw`, `--json` and
the server get the model's text with its markup, and the transcript and the
KV cache keep its tokens; `NO_COLOR` or `TERM=dumb` still removes the markup
but writes no escapes. To read the raw Markdown on a terminal, pipe through
`cat`. `tests/mdcheck.c` renders every input whole, byte by byte and in
random chunks and requires the same bytes from all three.

**What it writes is UTF-8.** Byte-level BPE has a token for every byte, so a
token can be part of a character, and a model can write bytes that are part
of none. Before the renderer, the word wrapper or a pipe sees an answer, and
in every string the server puts in JSON, bytes that are not well-formed
UTF-8 become U+FFFD, one for each maximal subpart: the Unicode standard's
recommended practice, and what Python's `bytes.decode("utf-8", "replace")`
writes, so it is what transformers' decode prints for the same tokens
(`core/utf8.c`). A character cut across tokens waits for its last byte and
comes out whole, and one the end of the answer cuts off is one U+FFFD, in a
stream as in a whole reply. A token on its own is another matter: the
token listings (`tokenize`, the `logits` table, `--show-top`), `logits
--json` and the server's logprobs show a byte that is part of no character
as `\xNN`, as Python's `decode("utf-8", "backslashreplace")` does and as
OpenAI's logprobs show one (an emoji cut across two tokens is
`\xf0\x9f\x92`, then `\x99`). That says which part of a character a
token holds, and keeps two parts of one apart as keys of `/v1/completions`'
`top_logprobs`; U+FFFD made them one key, given twice. A logprob's `bytes`
keep the token's own.
`tests/utf8check.c` holds the pass to Python's decode on the standard's own
example, every kind of ill-formed byte, every pair of bytes and every string
of up to four from the edges of each byte range, read whole, in two pieces
cut at every byte and a byte at a time.

**It drafts from the prompt.** When the model is about to repeat itself —
quoting the prompt back, editing a function, filling in a table, answering in
the shape it was asked in — the next few tokens are already in the context.
`pinfer` takes the last three token ids, finds where that trigram last
appeared, proposes the tokens that followed it, and checks them all in one
forward pass. How many it proposes depends on how much of the context agrees
with the match: one token on a bare trigram, three once four ids agree, then
seven and fifteen, so a copy that keeps verifying doubles its way up and a
false alarm costs an eighth to a seventh of a step. A one-token probe's rows
go through the same two-stage head a decode step uses, one at a time as the
check reaches them, so a probe that misses pays for one row; a longer draft
is a copy that mostly verifies, and its rows go through one batched exact
head. On a Pi 5, in decode steps through the two-stage head, a missed probe
costs 1.12 to 1.15, a chunk of four 1.6 to 2.1 and a chunk of sixteen 3.4 to
4.2, depending on the file's weight type (`tests/chunkbench`, `pi5-8gb`,
2026-10-02). A drafted token is kept only if the draw at its own position is
that token, so the answer is the answer the single-token loop would have given:
identical in fp32, under temperature 0 and under sampling alike, because
there is one draw per token either way. In int8 a verify chunk of four or
more sums a row's blocks in a different order from the decode kernel, and a
near-tie can land the other way — under the old fixed draft of three the
intent example saw 1 to 3 of 60 answers move, and today its 60 come out the
same with drafting on and off. Eight prompts of the kind a person types (`tests/draftwork`: edit a
function, quote from a notice, fill a table, extract JSON, summarize, a plain
question, write a class, reason then answer), greedy, on a Pi 5 (`pi5-8gb`,
2026-10-02, `tests/draftbench -r 5`), decode tok/s over all eight and on the
two ends of the range, both columns through the two-stage head:

```
                 --draft 0   default    edit    plain question
MiniCPM5-1B        24.7       30.4      43.3       25.4
Llama-3.2-1B       16.9       19.8      28.2       17.6
Qwen3.5-0.8B       20.1       24.8      52.7       20.4
LFM2.5-1.2B        19.3       22.7      41.8       19.7
```

and `pinfer bench`'s last line, where the model is asked to copy 500 tokens
of text back, is what the technique is worth at its ceiling: 62.9 tok/s on
MiniCPM5-1B against 24.3 for the same head without a draft (109 of 128
drafted tokens accepted), and 266 against 61.1 on LFM2.5-350M (119 of 119).
An answer with nothing to copy still gets the odd one-token probe, and
measures 0.0% to +1.4% against `--draft 0` on the `plain question` prompt.
No prompt of the eight is slower than at `--draft 0` by more than its
run-to-run spread; the closest is LFM2.5-1.2B's `table`, −1.3% against a
spread of 1.7%. While a probe's rows still went through the batched exact
head, a missed one paid for two rows, and that `table` answer was 4.5% (Qwen3.5-0.8B
5.7%) slower than at `--draft 0`.
`--draft K` caps the draft at K tokens, `--draft 0` turns it off, and a
request may send its own `draft`.

**JSON mode.** `--json`, or `response_format: {"type": "json_object"}` on a
request, is OpenAI's own definition: any valid JSON value and nothing else.
It is a byte automaton over JSON with a stack of containers, and a bit per
(state, token) built once from the vocabulary — 88 states, 0.5 MB and 7 ms
for SmolLM2's 49k tokens, 2.7 MB and 23 ms for Qwen3.5's 248k — so the mask
is one walk over the row before each draw, 4.9 µs on a 135M whose decode
step is 1.5 ms. A token that closes a container and keeps going needs the
live stack and is re-run, tens per state. `[1}` is refused, a markdown fence
is refused, and once the top-level value closes only the stop token is left.
Reasoning is exempt while its block is open: the model thinks in prose and
answers in JSON. Where the generation prompt opens the block (Qwen3.5) that
is all it takes; where the model opens it itself (Gemma 4's `<|channel>`,
SmolLM3's and MiMo's `<think>`), its open marker, read from the chat table,
is the one non-JSON token the mask lets through, and only before the
answer's first byte. A think budget that runs out closes the block and the
JSON follows, and under a token cap the reasoning gets at most half of it,
so a block that would have run to the cap cannot leave the answer empty.
`tests/jsoncheck` draws thirty answers per model at temperature 1.0 and
parses each with the tree's own `json.c`, and has each thinking model
reason before its JSON with think budgets of 160 and 8.

`response_format: {"type": "json_schema"}` narrows that to the schema's
values: types, `enum` and `const`, `properties`, `required`,
`additionalProperties`, `items`, `minItems` and `maxItems`, and an `anyOf`
or `oneOf` whose branches start with different bytes (Pydantic's
`Optional[T]` is one), chosen at the value's first byte. A schema has no
fixed set of states, so this is not a table but a byte-level walker behind
it, asked only about the tokens the table left and whose first byte it
would take. Key order is the model's; an enum value or a key is forced only
once what has been written leaves one candidate. With `strict: true` any
other keyword is a 400 naming it; without, that part is held to plain JSON.
Every byte the constraint admits is data: it is never read as a reasoning
marker or a stop string, and an added token (`<think>` is one on Qwen3.5) is
never one of the answer's tokens, so a value that spells a marker is
written in ordinary tokens. Whitespace between tokens is capped at a
newline and twenty spaces, and an answer may not start with it.

**Tool calls.** OpenAI's `tools`, `tool_choice` (`auto`, `none`,
`required` or one function), `parallel_tool_calls`, `tool_calls` with
`arguments` as a JSON string, streamed argument deltas, `finish_reason:
"tool_calls"` and `role: "tool"` results, on Qwen3.5, Granite 4.0, Granite
4.2, MiMo, LFM2.5, Gemma 4, MiniCPM5, Spark-X2.5, SmolLM3 and K2-Horizon;
`/v1/models` says which (`pinfer.tools`), and any other family (Llama 3.2,
SmolLM2) answers a request with tools with a 400 naming it. The tools go
into the prompt the way the checkpoint's Jinja puts them - `template-check`
diffs that in ids, a calls-and-results conversation and a Pydantic-shaped
schema included - and a call is constrained in the family's own syntax
(`core/toolcall.c`): the opener, a name from the request's tools, then that
tool's arguments, each family's spelling of them a row of one syntax
record: a JSON object under the schema (Granite 4.0, SmolLM3), tagged
parameters where a string is raw text and a boolean the `True` the template
replays (Qwen3.5, Granite 4.2, MiMo, MiniCPM5 with CDATA, Spark and
K2-Horizon with tags that are tokens), a Python call list (LFM2.5) and
Gemma 4's own dialect, the last two read through a translation into JSON
for the schema walker. `auto` arms the constraint when the model draws the
opener outside its reasoning; `required` and a named tool hold from the
first answer token, after any reasoning; `none` keeps the tools in the
prompt and never draws the opener; after the last call only end of turn is
left, which is what stops a model inventing the tool's result. Inside a
string value an added token (`</tool_call>`) is the text it spells, because
the model writes it that way; the stop token never is, so a value cannot
contain `<|im_end|>` on Qwen3.5. The mask costs 303 µs a step on Qwen3.5's
vocabulary, 3.3% of 0.8B's decode step on the desktop (`tests/toolcheck
--cost`), and only while a call is being written. The tool block is part of
the system turn the server snapshots (Talking to it), so a new conversation
under the same tools keeps the tool block (360 of 378 tokens on Qwen3.5-0.8B) and an
agent's next request keeps everything up to its new result - where the
template replays the call as the model wrote it, which LFM2.5-350M and
1.2B (`"` written, `'` replayed), MiniCPM5-1B, SmolLM3 and the families that
always reason do not. llmprobe 0.6.16 scores the engine 100% on
Qwen3.5-0.8B and 2B, Granite 4.0-1B, LFM2.5-350M and 1.2B, Gemma 4 E2B and E4B, MiniCPM5-1B and 2B,
Spark-X2.5-1.7B and 4B and K2-Horizon-0.9B, with tool selection and argument
fidelity 6/6 throughout; restraint, which no mask touches, is 3/6 on several
of them. SmolLM3's template never replays a past call, so it serves one-shot
calls and not loops. Llama 3.2 is built (branch `tools2-llama`) but left at
the 400: it calls a tool for everything, 0/6 on restraint, and calls again
after the result. The measurements and where the build departs from the
study are in `docs/tool-calling.md`.

**Embeddings.** `/v1/embeddings` answers when the file is an embedding
model and 400s when it is not. Qwen3-Embedding-0.6B is a Qwen3 decoder with
its lm_head left off and a rule for reading it — append `<|endoftext|>`, take
that position's final-normed state, unit length — so it runs on the llama
arch with nothing new in the arithmetic: the converter finds the
sentence-transformers modules beside the checkpoint and writes the rule as
`embed.*` params, and the server and `pinfer embed` follow it. `dimensions`
truncates and renormalises (Matryoshka, 32–1024 for this model),
`encoding_format: "base64"` is the float32 bytes, and a batch is embedded in
order on the one context, after which the chat cache is dropped. Which side
of an asymmetric model a text is on is the client's to say, because the
request has no field for it: the model's own prompts are in the file's
metadata (`pinfer info`, `embed.query_prompt` and `embed.document_prompt`,
the second empty for Qwen3-Embedding, whose passages go bare), `/v1/models`
hands them out under `pinfer.embed` (and lists what the file answers under
`pinfer.endpoints`: `/v1/embeddings` alone here, since both completions
400 on an embedder), and `examples/rag.py` reads them there
and prepends them; the engine adds nothing to a text. Against the
checkpoint run in fp32 by
`transformers`, the q8_0 file's vectors sit at cosine 0.9985–0.9994 — of
which the weights alone are 0.9992 and the int8 activations the rest; with
`PN_NO_I8=1` the engine matches a float64 pass over the same quantized
weights to six digits. `tests/embedcheck.py` is that comparison. Throughput
is prefill: the 20-passage corpus in `examples/rag.py`, 383 tokens, takes
1.79 s on a Pi 5 (214 tok/s) and 0.30 s on the Ryzen. `npx llmprobe@0.6.16`
scores the embeddings surface 4/4. It asks every server for chat as well,
and on an embedder those requests get the 400 and count against its chat
and completions rows (7/15 and 0/1 on the Ryzen, 2026-10-10): those rows
measure an answer this file was never trained to give.

EmbeddingGemma 2 (`arch/gemma4.c`) is the first encoder here: Gemma 4's
text block, 24 layers of 512, with every layer attending both ways, then
mean pooling and a 512 → 768 projection. It wants a prompt on both sides,
`task: search result | query: ` and `title: none | text: ` (the card has
others per task, `task: sentence similarity | query: ` among them), both in
the file. A column attends to the columns after it, so no chunk can finish
a layer before every chunk has stored that layer's K and V: `encode()` in
`core/forward.c` runs the input layer by layer, sweeping a layer twice when
the input is longer than a chunk, and since nothing reads a layer's cache
once the next one starts, every layer borrows layer 0's: 8.6 MB of K/V at
4096 positions instead of 207. Five layers in six see 512 positions either
side and the sixth sees all of them, which matters past about a thousand
tokens: on a 3,483-token input the window decides the vector (the
reference run with the window opened lands at cosine 0.950 from its own
answer). The tokenizer is a 262,144-entry SentencePiece vocabulary run as
BPE over characters with byte fallback, the one flavor here that is not
byte-level.
Against sentence-transformers 6.1 run in fp32, an f32 file's vectors are
cosine 1.0000000 on `tests/embedcheck.py`'s texts and on that long input;
the shipped file's are 0.99963 at worst, and 0.99964 / 0.99967 / 0.99976
truncated to 512 / 256 / 128, the Matryoshka sizes it was trained at.
Throughput, `examples/rag.py`'s 20 passages with the document prompt (517
tokens) through `pinfer embed`, page cache dropped, median of seven: **0.75 s
on a Pi 5 (688 tok/s)** and 3.70 s on a Pi 4B (140 tok/s); bare, 401
tokens, 0.62 s on the Pi 5, where Qwen3-Embedding's 383 take 1.56 s on the
same board and tree (2026-10-08, `pi5c`, `60b72a2`). Peak RSS 226 MB. A
quarter of that Pi 5 time was the tanh GELU until it became a kernel
(`pn_k_geglu_tanh`, `backend/neon-dp/CLIMB.md`, 2026-10-08).

**Gemma 4 E2B** is the same block run forwards, as a chat model, with four
things the encoder does not have. A **per-layer token table**: beside the
projection of the input embedding, each of the 35 layers adds a 256-wide
slice of a row looked up by the token id, 262,144 × 35 × 256 = 2.35B weights,
more than the rest of the model. A token reads one row, so the table is the
file's *cold* tensor (`pn_bind_cold`): load does not ask the kernel to read
it ahead, the warm-up does not touch it, and the board pages in the rows a
prompt uses and nothing else. **KV sharing**: the last 20 layers have no k
or v projection and attend over the cache of the last earlier layer of their
own kind (layer 13 for the sliding ones, 14 for the full), so they store
nothing and get no cache (`geom.kv_from`). **A final logit softcap**, `30 ×
tanh(logit / 30)` on every logit, which is a backend kernel
(`pn_k_softcap`) because as scalar `tanhf` it was 1.8% of a decode token on a
Pi 5. And the full layers rotate 128 of their 512 lanes as pairs 256 apart
("proportional" rope), which is core's ordinary partial rotary once the
converter has moved those lanes together and raised theta to the 1/4: a dot
product does not care what order its lanes are in. The double-width MLP on
the shared layers needs nothing but reading each layer's width off its
tensor. With the tied head the embedding scale cannot be folded into the
table, so it is a parameter (`embed_scale`).

Against transformers in fp32 (on a GPU with TF32 off), an f32 file's logits
on a 19-token chat prompt are within 0.026 of a logit (relative rms 1.2e-3,
the fp16 KV cache's share), and on 2,100 tokens of prose, four times the
512-position window, within 0.19, mean relative rms 5.6e-4, the argmax the
same at 2,099 positions of 2,100 (the other a tie at 0.0024) with no drift
along the sequence; greedy answers of 120 and 150 tokens are the same bytes,
prompt lookup on and off. The template is `<|turn>user … <turn|>` with the
assistant called `model`; `--think` puts `<|think|>` at the top of a system
turn and the model reasons in `<|channel>thought … <channel|>`, which the
generation loop shows as reasoning (`pinfer-tools template-check`: 11 of 11
both ways, two of them Gemma's own cases). Sampling comes from the card,
temperature 1.0, top_p 0.95, top_k 64, no repetition penalty. The two-stage
head stays on: its gap guard is in raw logits, which the cap does not
reorder, and its tail guard now weighs logits after the cap, as the sampler
does; forty answers, greedy and at the card's sampling, are byte-identical to
the exact head's, with 5265 of 5266 heads answered from the shortlist
(`backend/neon-dp/CLIMB.md`, 2026-10-08). Its image tower is converted
(since 2026-10-16, [below](#gemma-4s-image-encoder-measured-on-what-it-is-for));
audio is not. On raw prose this instruction-tuned model reads perplexity 27–330
(transformers agrees to the second decimal), which is why its quantization
was measured on chats ([below](#gemma-4-e2b-measured-on-what-it-is-for)),
and then again on answers about pictures
([below](#gemma-4-e2bs-text-chosen-again-after-a-picture)).

**Gemma 4 E4B** is the same file read wider: 42 layers of 2560, two KV
heads where E2B has one, an MLP of 10240 on every layer (no double-width
half), 18 layers sharing the caches of layers 22 and 23, and a token table
of 262,144 × 42 × 256 = 2.82B weights. The converter and `arch/gemma4.c`
read all of that from the config; the one change it needed was the scratch
the table's rows are looked up into, which E2B's double-width MLP had been
covering by accident (42 × 256 = 10752 floats a token against E4B's widest
activation of 10240). An f32 file against transformers fp32 (TF32 off, the
token table on the CPU) is within 0.056 of a logit on the 19-token chat
prompt (relative rms 1.4e-3 at worst), and on the 2,100 tokens of prose
within mean relative rms 4.1e-4, the argmax the same at 2,099 positions (the
other a 0.0034 tie); its largest difference, 1.43, is on a logit 24 below the
top one. Greedy answers of 150 tokens to E2B's two prompts are the same
bytes, prompt lookup on and off. Template, tools and JSON mode are E2B's:
`template-check` 21 of 21 both ways, `tests/jsoncheck` 30 of 30 valid at
temperature 1, `tests/toolcheck` 10 of 10 forced calls valid,
`tests/toolserve.py` 0 failures, and llmprobe 0.6.16 with `--reasoning off`
100% conformance and 6/6 on tool selection, restraint and argument
fidelity. Its quantization was measured on its own chats
([below](#gemma-4-e4b-measured-the-same-way)), and it did not land where
E2B's did.

**Nemotron 3.5 Bolt E4B** is NVIDIA's post-train of Gemma 4 E4B
(`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`, OpenMDW-1.1, released
2026-10-23), and its file has E4B's tensor shapes throughout. The config
differs from E4B's in one field, `max_position_embeddings` 131072 → 65536
(the card's 64K). `tokenizer.json`, `processor_config.json` and
`generation_config.json` are E4B's byte for byte, including the third stop
token (50, `<|tool_response>`). The post-train is light. 492 of the text
model's 665 tensors moved, by a median of 0.12% in relative Frobenius norm
and 2.8% at most (layer 0's `per_layer_input_gate`). The vision tower (658
tensors), the audio tower (751) and both embedders are E4B's bytes. The
checkpoint comes as two files, and the converter reads the index across
both. The 54 tensors of `model-frozen-shared-kv.safetensors` are the k/v
projections and k norms of layers 24–41, the KV-sharing layers that neither
transformers nor the converter reads, and they are E4B's bytes too.

The card describes text in and text out, and its vLLM recipe sets the image
limit to 0. The tower still reads for it as it does for E4B: greedy on the
419 questions at 280 tokens, Bolt gets 80.9% against the shipped E4B's
80.0%, losing 4 answers and gaining 8. So the file carries E4B's `q8_0`
tower.

The one thing the model sees differently is the template. NVIDIA's revision
writes an assistant turn's text ahead of its tool calls, where Gemma's writes
it after their results. That makes it the **seventeenth chat template**,
`gemma4-bolt`, which the converter picks from that line of the Jinja. The
revision's other addition is a `conversational_mode` switch, which defaults
to off and then renders the same prompt. Switched on, it appends "You are
having a spoken conversation with the user. Respond as briefly as possible
while still addressing their questions fully." to the system turn (or makes
that sentence the system turn), and `--system` with the sentence does the
same here. The card calls thinking the default, but the Jinja's
`enable_thinking` defaults to false, and so does the card's own
`handler.py`. pinfer follows the Jinja, so thinking is `--think` or
`enable_thinking`.

The checks: `template-check` is 24 of 24 both ways, three of them new cases
with text beside calls (on those the stock `gemma4` template fails 4 against
Bolt's Jinja). tokcheck is 974/0, `tests/toolcheck` gets 10 of 10 forced
calls valid, `tests/toolserve.py` has 0 failures, and `tests/jsoncheck`
30 of 30. Its quantization was measured on its own chats
([below](#nemotron-35-bolt-e4b-measured-the-same-way)), and it did not land
where E4B's did.

**Reranking.** `/v1/rerank` (the Jina/Cohere shape: `query`, `documents`,
`top_n`, `return_documents`) answers on a file that carries `rerank.yes`.
Qwen3-Reranker-0.6B is the same body as the embedder with its lm_head kept
and a fixed judge prompt — system turn, then `<Instruct>`, `<Query>`,
`<Document>` in one user turn — and the score is P(`yes`) against P(`no`)
from the two logits at the last position, so `pn_forward_rows` dequantizes
those two rows of the 151669 and no others. The prompt is the model card's,
not the config's, so the converter recognizes the family by name and writes
the wrapper into the file's metadata; the engine reads it there. Every
document in a request shares the head — system turn, instruction, query —
and the context is rewound to the common token prefix rather than reset:
the eight documents of `tests/rerankcheck.py` are 801 tokens and 297 are
forwarded. Against the checkpoint in fp32 the q8_0 scores differ by at most
0.0006 and the order is the same; on a Pi 5 those eight documents take
1.24 s, on the Ryzen 0.23 s. `examples/rag.py --rerank` runs it as the
second stage after the embedder's top five, which is where a reranker
belongs: the embedder recalls at one pass over the corpus, the reranker reads
each pair and decides, and in the demo it pulls the refund answer from
0.53 against 0.44 by cosine to 0.82 against 0.25.

**Images** (Qwen3.5, Gemma 4 E2B and E4B, LFM2.5-VL, LFM3-VL and North-Micro-Vision,
a file converted with its vision tower; EmbeddingGemma 2 embeds them,
below). `--image photo.jpg` on the command line, `/image photo.jpg` in a chat for the next
turn, OpenAI `image_url` parts on `/v1/chat/completions`, and an attach
button on the page at `/`. JPEG, PNG and binary PPM (P6), told apart by
their first bytes, from a file or as a base64 `data:` URL (`image/jpeg`,
`image/png`, `image/x-portable-pixmap`). The decoder is
[udecode](vendor/udecode/udecode.h), one file of integer-only C over libc
whose output is Pillow's bit for bit (libjpeg-turbo's IDCT and upsampling,
libpng's rules), vendored unchanged and built hardened (Makefile,
"udecode"). What reaches the encoder is what transformers' `load_image`
hands the model: the picture turned upright by its EXIF orientation, as
`ImageOps.exif_transpose` turns it, then resized as Pillow resizes.
`tests/imagecheck.py` holds that to transformers' own processor
(`Qwen2VLImageProcessorPil`) on 39 generated files - baseline JPEG at
4:4:4, 4:2:2, 4:2:0 and 4:4:0, progressive, restart markers, gray, CMYK,
YCCK, all eight orientations in both byte orders, and PNG at every color
type and bit depth, palettes, Adam7 - and on 137 COCO and OpenImages
photographs: the same `pixel_values`, 0 of 217 million apart. The
processor transformers 5.17 picks by default when torchvision is installed
is its torchvision one (`Qwen2VLImageProcessor`), whose resize is not
Pillow's: 0.34% of those values differ from it, by at most 2 levels of 255.

Three places where pinfer and transformers part:

- **Transparency is laid on white.** `convert("RGB")` drops alpha and keeps
  whatever color sits under a transparent pixel, which in a logo or an
  exported diagram is usually black, so the model would be shown a black
  square where every viewer shows the picture on a light page. pinfer
  composites straight alpha on white, (c·a + 255·(255 − a) + 127) / 255,
  which is exactly what Pillow's `paste` onto white and `alpha_composite`
  give, over all 65,536 pairs. Opaque pixels pass unchanged, so only a file
  with real alpha (a PNG with an alpha channel or a tRNS chunk) differs. The
  page at `/` lays a picture on white too before its canvas draws it.
- **A 16-bit gray PNG keeps each sample's high byte**, as libpng's
  `strip_16` does; Pillow's `I;16` to RGB clips at 255 instead.
- **An orientation only in XMP is not applied**: Pillow's `exif_transpose`
  reads a JPEG's from there when it has no EXIF one, and udecode reads EXIF
  alone (a JPEG's APP1 or a PNG's `eXIf`), since XMP is XML to parse from
  untrusted bytes. It is rare, and tests/imagecheck.py carries one to notice
  when that changes.
- **A damaged file is read wherever pixels can be made of it.** udecode
  checks no checksums (a PNG chunk's CRC, zlib's Adler-32), stops inflating
  at the last row, and decodes what libjpeg-turbo only warns about as
  libjpeg-turbo decodes it. Pillow refuses the checksum failures, so
  transformers would raise on those files; anything Pillow also reads
  comes out the same. A file cut short is still refused.

Not read, each a 400 that says what to do: arithmetic-coded, 12-bit and
lossless JPEG and uneven chroma sampling (libjpeg refuses the last too);
WebP, GIF, HEIC, AVIF, TIFF and BMP, named in the refusal. The page at `/`
sends a JPEG or PNG within the caps as the file itself and anything else
the browser can show as a PPM it has resized to the encoder's size, which
is also what it falls back to for a request past the server's cap.

How big. A picture of up to 12 Mi-pixel (a phone's 4032 x 3024) reads on
any board, and up to 48 Mi-pixel (50.3 Mpixel) where memory allows: half of
what the board has available once the model file is taken off, at
udecode's bound of 16 bytes a pixel, which a 4 GB Pi 5 reaches and a Pi 3
does not. A JPEG or PNG file may be a byte a pixel of that cap (12 MiB to
48 MiB): the most a file costs by its size alone, empty Deflate blocks,
then takes about what the worst pixels at the cap do. A PPM, which is its
pixels, is held to the pixel cap alone. No flag moves either; `core/image.c` has
the reasoning, and `/v1/models` gives both (`pinfer.vision.max_file_pixels`,
`max_file_bytes`). From `tests/imagebench.py` (pi5c, a Pi 5 on NVMe at the
performance governor, never throttled; pi3, a Pi 3B+; 2026-10-15; best of
3 and of 2, peak RSS including the file):

| file | bytes | Pi 5 | Pi 3 |
|---|---|---|---|
| a phone's photo, 4032 x 3024 JPEG, 4:2:0 at quality 92 | 3.9 MB | 0.37 s, 103 MB | 1.42 s, 104 MB |
| the same, progressive | 3.5 MB | 0.48 s, 103 MB | 1.91 s, 103 MB |
| a 4K screenshot, 3840 x 2160 PNG | 0.8 MB | 0.21 s, 58 MB | 0.72 s, 58 MB |
| the photo as an RGB PNG (past the floor's file cap) | 20.1 MB | 1.12 s, 102 MB | 3.51 s, 102 MB |
| 12 Mi-pixel, 16-bit RGBA Adam7 PNG, Paeth throughout | 8.5 MB | 1.01 s, 161 MB | 4.24 s, 162 MB |
| 12 Mi-pixel, progressive JPEG of sixteen passes | 0.08 MB | 0.93 s, 157 MB | 6.11 s, 157 MB |
| 12 Mi-pixel, progressive CMYK 4:4:4 | 0.3 MB | 0.37 s, 194 MB | 2.15 s, 194 MB |
| 48 Mi-pixel, the 16-bit PNG | 39.4 MB | 4.35 s, 615 MB | - |
| 48 Mi-pixel, sixteen passes | 0.3 MB | 3.69 s, 338 MB | - |
| 48 Mi-pixel, progressive CMYK | 1.0 MB | 1.45 s, 434 MB | - |
| 12 MiB of empty dynamic-code Deflate blocks in a PNG | 12.6 MB | 1.12 s, 25 MB | 4.21 s, 25 MB |
| 48 MiB of them | 50.3 MB | 4.47 s, 97 MB | - |
| 12 MiB of empty fixed-code blocks | 12.6 MB | 0.27 s | 1.38 s |
| 12 MiB of IDAT past the end of the zlib stream | 12.6 MB | 0.07 s | 0.16 s |
| 12 MiB of one JPEG Huffman table, defined again and again | 12.6 MB | 0.01 s, 13 MB | 0.05 s, 13 MB |

udecode 5050167 for the photo and 16-bit PNG rows, 6e7f2e3 for the
Deflate ones (the inflate code is the same in both), medians of 5 or 9
runs interleaved with bfb94b4's under the same flags, spread under 1%;
bfb94b4 for the JPEG rows, whose decoder the commits between did not
touch. bfb94b4 built the fixed Huffman tables for every block, so 12 MiB
of empty fixed-code blocks took 17.3 s and 63.4 s there and held the file
cap at 12 MiB. Against it 5050167 reads the photo PNG 1.5% slower on the
Pi 5 and at the same speed on the Pi 3, and the 16-bit PNG 4.8% faster on
the Pi 5 and 8.7% slower on the Pi 3 (3.90 s there), the last since
be05200's changes to the PNG decoder.

udecode 5105b78 (2026-10-16) reads PNG through a table-driven inflate and
out-of-line row filtering, and roughly halves every real PNG's time. Medians
of 9 runs on pi5c and 7 on pi3, interleaved with 57116fe through
`tests/imagecheck` under pinfer's flags, spread under 1%, output identical:

| file | Pi 5 57116fe → 5105b78 | Pi 3 57116fe → 5105b78 |
|---|---|---|
| a 4K screenshot PNG | 0.19 → 0.07 s | 0.66 → 0.35 s |
| the photo as an RGB PNG | 0.99 → 0.53 s | 3.09 → 1.54 s |
| 12 Mi-pixel 16-bit Adam7 PNG | 0.92 → 0.55 s | 3.50 → 2.26 s |
| 48 Mi-pixel 16-bit Adam7 PNG | 3.76 → 2.23 s, 614 MB | - |
| 12 MiB of empty fixed-code blocks | 0.20 → 0.09 s | 1.19 → 0.48 s |
| 12 MiB of empty dynamic-code blocks | 1.06 → 1.13 s (+7.0%) | 4.21 → 4.32 s (+2.5%) |
| 48 MiB of them | 4.25 → 4.53 s (+6.5%) | - |
| a phone's JPEG, the control | 0.37 → 0.37 s | 1.36 → 1.36 s |

The one loss is the empty dynamic blocks, a file made only to cost the most
per byte: udecode found the table build itself no slower and put the rest
down to code placement. It moves the worst file at the cap from 4.2 s to
4.3 s on a Pi 3 and from 4.25 s to 4.5 s on a Pi 5, against 1.5-2.9x on
every real PNG; JPEG is untouched.

udecode 90011a6 (2026-10-16) undoes PNG's Paeth filter a pixel at a time,
one vector lane per byte, for the 4- and 8-byte strides (RGBA, 16-bit RGBA
and 16-bit gray with alpha), through the compiler's vector extension rather
than intrinsics, and picks the scalar loop's predictor without branches.
Medians of 7 runs on pi5c and 5 on pi3, interleaved with 5105b78 through
`tests/imagecheck`, spread under 1%, output identical:

| file | Pi 5 5105b78 → 90011a6 | Pi 3 5105b78 → 90011a6 |
|---|---|---|
| the photo as an RGB PNG | 0.53 → 0.48 s | 1.54 → 1.46 s |
| 12 Mi-pixel 16-bit Adam7 PNG | 0.55 → 0.38 s | 2.25 → 1.55 s |
| 48 Mi-pixel 16-bit Adam7 PNG | 2.23 → 1.56 s, 615 MB | - |
| a 2048 x 1536 RGBA PNG, every row Paeth | - | 0.58 → 0.51 s |

The photo is RGB, a 3-byte stride, so it gains only the branchless select.

The 16-bit Adam7 PNG, every row Paeth-filtered, and the progressive JPEG
of sixteen passes are the slowest decodes udecode has per pixel; the empty
dynamic blocks are the slowest per byte. A PNG may also hold no more data
than its pixels' budget leaves room for, so a padded or absurdly narrow one
is refused at a tight cap; nothing real comes near it at the floor (a
phone's photo and its PNG, 16-bit gray and RGB at 12 Mpixel, a 1170 x 10000
screenshot and a 1000 x 12000 16-bit Adam7 PNG all read). A side may be
65535 pixels, udecode's most, built so in place of its default 16384: a
phone's scrolling screenshot of 1170 x 20000 reads where the cap reaches 23
Mpixel, in 0.77 s on a Pi 5 (on the floor's 12 Mi-pixel the page sends it
as PPM), and resizes
as transformers resizes it, to 96 x 2112 and 198 tokens: a page that long
loses its text at the 256-token budget, and `--image-tokens` wins back
only a little of it (the width grows with the square root of the budget).
Strips a pixel or eight wide, 65535 long as PNG and 65500 as baseline,
4:2:0 and progressive JPEG (libjpeg's most), decode as Pillow decodes
them; the encoder then refuses them, past its 200:1 aspect.

The server decodes on its one thread, where the encode that follows
runs: the loop answers nothing else while a picture is encoded and
prefilled either way, and there is one context to wait for.

The text half is held to transformers on the vision tower's own output:
float32 logits within 0.014 nats and greedy answers word for word, five
cases (`make check-vision`, tests/visioncheck.py); Gemma 4 E2B's f32 file
within 0.015 nats after the image, 0.059 at its own image tokens, all six
answers word for word. Gemma's tower is held to transformers'
Gemma4VisionModel and its projection within 2e-6 to 1.7e-5 relative, and
pinfer's to that reference within 4e-4 (tests/visionenc.py). An image costs nothing
past its tokens: on a Pi 5 a 189-token prompt holding a 168-token picture
prefills at 168 tok/s, a 159-token text prompt at 167 (2026-10-14,
syl-demo, qwen3.5-0.8b q6_k). Nor does the tower cost a text-only run
anything: the load leaves its tensors out of the read-ahead and the warm,
so a chat that never sends a picture never has them in memory - 107 MB
less RSS with Qwen3.5-0.8B's q8_0 tower - and the first image reads them
in, within the encode's noise from page cache and +0.19 s from a Pi 5's
NVMe (2026-10-14, pi5c). The server's prompt cache keys on each
picture's digest as well as its tokens - two pictures of one size are the
same pad tokens - and keeps the last eight encoded pictures, because a chat
client resends every one with every turn. A picture becomes at most 256
image tokens, about 512 x 512 pixels: 2.4 s on a Pi 5 for the 0.8B, 6.3 s
for the 2B, 10.6 s for the 4B and 19.2 s for the 9B, encode and prefill
(MiMo-V2.6-Distill-Qwen-9B's own tower reads worse than its base's and is
left out of its file, [below](#qwen35s-image-encoder-measured-on-what-it-is-for)). `--image-tokens N` (CLI and `serve`) moves that, because only
the user knows whether the picture is a photo or a sign to be read: 576
reads text in large photos better and takes 7 s ([why 256](#qwen35s-image-encoder-measured-on-what-it-is-for)).

Gemma 4 E2B and E4B carry one tower between them (the checkpoints' 658
tower tensors are the same bytes), sized by Gemma's own rule rather than
Qwen's: the picture scaled, aspect kept, to the budget's area and each side
floored to a multiple of 48, which scales a small picture up. Its budget is
the checkpoint's, 280 tokens, 912 x 672 for a 4:3 photograph, and on
pi5-8gb (neon-dp, 4 threads, best of 3, a 1024 x 1200 photograph at 270 tokens) a
picture is 11.7 s on E2B, 7.1 s to encode and 4.6 s to prefill, and 17.0 s
on E4B (7.4 + 9.6). The tower is 16 blocks over 2,430 patches, and the
attention over them is most of its time: 140 tokens take 2.2 s to encode and
560 take 21.5 ([the measurement](#gemma-4s-image-encoder-measured-on-what-it-is-for)).

LFM2.5-VL's 450M, 1.6B and 3B each carry their own SigLIP2 tower,
sized by Liquid's rule: Qwen's 32-pixel cells under 256 tokens, with no
aspect limit. A picture over twice that area is cut into 2 to 10 tiles of
512 x 512 beside a thumbnail, which the checkpoint's processor does and
`--image-tokens 2816` asks for. The default 256 never tiles. On pi5c a
1024 x 768 photograph is 1.6, 7.4 and 10.2 s to the first token at 256,
and 12.7, 58 and 78 s tiled, for 9 to 11 points of scene text and nothing
elsewhere ([the measurement](#lfm25-vl-measured-on-what-it-is-for)).

North-Micro-Vision carries a tower of Qwen3.5-9B's shape with three
DeepStack mergers of its own, sized by Qwen's rule at the same 256-token
default. Its checkpoint's processor allows 16384, and on the 419 questions
576 and 1024 tokens score what 256 does. Asked for a box, it answers
`[x1, y1, x2, y2]` on a 0–1000 scale of the picture. On pi5c a 1024 x 768
photograph is 6.8 s to the first token, 4.1 s of it the encode, against
0.47 s on the desktop
([the measurement](#north-micro-vision-measured-on-what-it-is-for)).

LFM3-VL-2B's tower is LFM3's own block on a picture: eight layers of a
depthwise 3 x 3 convolution over the patch grid among six of attention,
sized by Qwen's rule at the same 256-token default. It is the quick one to
encode: on pi5a a 1024 x 768 photograph takes 1.49 s and the first token
4.4 s, and at `--image-tokens 1024` the scenes' text gains 15 points for
16.2 s ([the measurement](#lfm3-vl-2b-measured-on-what-it-is-for)).

**Image embeddings** (EmbeddingGemma 2 converted with its tower). `pinfer
embed model.pnf --image photo.jpg` is one vector for the picture, in the
same space as the texts', taken with no prompt as the card says; a text
holding the card's placeholder, `"A photograph. <|image|>"`, takes the
`--image` files in order into one vector of both. On `/v1/embeddings` an
input may be the chat's own content parts: one `image_url` part, or an
array of `text` and `image_url` parts that make one vector, beside the
strings it always took, so a text client is unchanged and pixels reach the
server the one way they reach the chat. Against sentence-transformers in
fp32 the shipped vectors read cosine 0.9998 and better on pictures, alone
and inside text (`make check-vision`, tests/visionembed.py); a picture is
7.2 s to encode on the Pi 5.

**Environment.** `PINFER_MODEL` names the file when none is given.
`PINFER_OPTS` holds command-line words that go ahead of the real ones, so a
board can carry `-c 2048 --think-budget 512` in a service file and the
command line still wins.

## How it is fast

Decode reads every weight once and uses it once, so it runs at whatever speed
the memory does. Everything here exists to keep the arithmetic under the loads.

- **int8 activations, 4-bit weights.** An activation is quantized to int8 once
  per matmul — not once per row — and each 32 weights become two `SDOT`
  instructions on ARMv8.2. Both operands carry a per-32 scale, so no weight is
  ever widened to float: `dot = wd*xd*SDOT(wq,xq) + wm*(xd*sum(xq))`.
  `PN_NO_I8=1` turns the path off and runs in fp32, which is how the engine is
  compared against a float64 reference.

- **Decode uses half the cores on a Pi 5 and a Pi 4, three of four on a Pi 3.**
  That is a property of the core and the file, so `pn_k_gemv_threads` is a
  backend function that takes the file's main type, read once at load, and
  was measured on each: on the Pi 5 half the pool is worth 14% over one
  reader and 7% over three. On the A72 (Pi 4B) two readers against four take
  2.8–6.5% off an LFM2.5 decode token and leave the all-q6_k files level, and
  the Pi 400 agrees. The in-order A53 (Pi 3, Zero 2 W) cannot keep up with
  half the bytes on two cores when its dot has an unpack to do: three readers
  against two take 11.5–12.8% off a q4_k or q6_k token there, while a q8_0
  file still wants two (`backend/neon/CLIMB.md`, C2 and the A53
  verification). `PN_GEMV_THREADS` overrides. Prefill is compute bound and
  takes every core.

- **Prefill interleaves four weight rows** so by-element `SDOT` puts one row in
  each lane of the accumulator: no horizontal reduction, and each weight load
  shared across four columns. The panel scales linearly to four cores on a
  Pi 5 — 30.6 / 61.0 / 91.2 / 120.6 GMAC/s.

- **Nothing waits on one core.** The norms, residual adds, activation functions
  and RoPE all run on the pool, because a serial 4% of the work costs 16% of
  the wall clock when three cores sit at a barrier. The scale runs are 16-byte
  aligned for the same reason of not wasting the memory system: a kernel loads
  them wide rather than a byte at a time, and that is the file's layout rather
  than any backend's.

- **Link-time optimization across the backend seam**, worth 6% of prefill on a
  Pi 5 (126.0 → 134.0 tok/s); `LTO=0` turns it off.

The ARMv8.0 backend has no `SDOT` and no fp16 arithmetic, only fp16
*conversion*, which is all the KV cache needs — so the format and every layout
in `core/` are unchanged and one function differs. The int8 dot becomes
`SMULL`/`SMLAL` into int16 drained by `SADALP`: six ops per 32 weights instead
of two for q8_0, five for q4_1, whose nibbles are 0..15 so four products fit in
a lane. **q4_1 stays the right format there, and not marginally.** One A72 core
with the weights in L2 runs the q4_1 dot at 4.15 GMAC/s — 2.63 GB/s of weights
— against q8_0's 3.49 GMAC/s and 3.72 GB/s: the unpack costs 16% of the MAC
rate and halves the bytes, and one core already feeds 2.63 GB/s into a 3.65
GB/s system. From two cores up decode is bandwidth bound with a 2.9× compute
margin, and q8_0 would read twice the bytes for 16% more MACs.

**x86-64 gets `avx2`** (AVX2 + FMA + F16C), for the desktop the converter and
the notebooks already run on. The int8 dot is `VPMADDUBSW` drained by
`VPMADDWD`, which needs one unsigned operand: q4_1's nibbles are 0..15 and go
in exactly as the mask produces them, while q8_0 sends |w| through and pushes
the sign onto the activation with `VPSIGNB`. The offset trick (w+128, corrected
with 128·Σx) is not slower there but *wrong*: 255·127·2 overflows the int16
pair sum. Prefill interleaves eight weight rows four bytes at a time so that
`VPMADDWD`'s pairwise reduction puts one row in each lane of the accumulator,
which is what neon-dp gets from by-element `SDOT`; removing the horizontal fold
that preceded it was worth a third of prefill. On a Ryzen 9 9950X (16 cores,
WSL2, gcc 15.2) MiniCPM5-1B runs at **1143 tok/s prefill and 91.8 tok/s
decode** against `ref`'s 123 and 56 on the same box, and the decode gemv
sustains 65.7 of the 72.8 GB/s `tests/membw` reads on that file, 90%, with a
fitted F too small to resolve. Two things a Pi does not ask for: `PREFETCHNTA`
a kilobyte ahead of the weight stream is worth 4% of decode where every ARM
backend measured prefetch *slower*, and one thread per physical core is worth
41% of decode over one per SMT thread, which is why `pn_nthreads` reads the
core topology on Linux. `backend/avx2/CLIMB.md` has the tables.

Most x86 CPUs since 2021 also have `VPDPBUSD` (VNNI), which does the
`VPMADDUBSW`+`VPMADDWD` pair's work in one instruction with no int16 stage,
in one of two encodings: AVX-VNNI (Alder Lake and later, the N95/N100's
Gracemont cores, Zen 5) or AVX512-VNNI (Zen 4, Xeons since Cascade Lake).
The `.exe` and a default `make` still have to run on every AVX2 machine, so
the int8 matmuls (`backend/avx2/gemm_i8.c`) are compiled once per encoding
and the backend picks one at startup from CPUID and the register state the
OS has turned on, falling back to `VPMADDUBSW` on any doubt; `pinfer bench`
names the pick on its backend line, `make check` holds every path to the
same bits and checks that no VNNI instruction is reachable outside the
chosen path. Without the int16 stage q8_0 can also take the offset trick,
which is what the image towers run. Prefill is 15-23% faster on the 9950X,
8-24% on an N95 and 6-44% on a Ryzen 7 8840HS, and a picture's encode is a
fifth to two thirds shorter: Gemma 4 E2B's 8.9 -> 7.0 s on the N95 and 3.2
-> 2.3 s on the Ryzen. Decode is level everywhere but on the Zen 4 laptop,
whose q6_k decode was compute-bound and gains 8-17%.

Where AVX512-VNNI is chosen, the prompt panel is sixteen rows wide at zmm
rather than eight at ymm, one `VPDPBUSD zmm` a four-byte group per column,
each lane still one row with the same sums in the same order, so the bits do
not move. Prefill gains 21-38% on the 9950X and 27-41% on a Strix Halo
(Zen 5, full-width 512-bit datapaths), and 7-20% on the 8840HS, whose Zen 4
cores run a zmm op as two halves. Decode is level; it does not use the
panel. Intel parts with AVX512-VNNI take the same path and are unmeasured.

Sapphire Rapids and Granite Rapids (EC2's c7i and c8i) also have AMX, and
there the prompt of every q8_0, q4_0, q4_k and q6_k matrix runs on its
tiles: `TDPBSSD` multiplies sixteen columns of activations, as core
quantized them, by a sixteen-row panel of signed bytes, into exact int32
sums that go into the same float chains in the same order, so the bits do
not move here either (embeddings, rerank scores, decisions, image turns and
greedy chat turns come out byte for byte the same, decide's `latency_ms`
aside). A tile loads from memory, so a panel of 4- or 6-bit weights is
unpacked to bytes in scratch first, by transposing the bytes as the file
lays them out and then masking, and every group of sixteen columns in the
chunk reuses it. Linux hands a process the tile registers only when asked
(`arch_prctl`), and a refusal leaves the EVEX path; Windows hands them out
unasked, and the `.exe` takes them there too (Server 2025 on a c7i: the
same bytes, prefill +45-78% for the q8_0 files and +51-136% for the q4_0,
q4_k and q6_k ones). Every chunk of two columns or more takes the tiles,
which led at every width measured for every type.

On a c7i.xlarge (two cores) the q8_0 files' prefill gains 25-94%
(qwen3-embedding-0.6b and its reranker, 2 to 512 tokens) and 74-139%
(k2-type-0.9b, d1-3b), and a picture's tower encode is 23-28% shorter; on a
c8i.xlarge 75-122%, 114-168% and 29-37%. The q4_0 and q4_k chat files
(lfm2.5-1.2b, qwen3.5-4b, llama-3.2-3b) gain 57-234% on the c7i and 74-251%
on the c8i, 16 to 2048 tokens, and the q6_k ones (qwen3.5-0.8b, gemma-4-e2b)
22-69% and 33-91%, the least: the zmm panel runs q6_k as fast as any type,
and the tiles run it heaviest, two products a block and the longest unpack.
Decode is level, and prompt lookup, whose verify pass runs the panel, gains
34-221%. Under the tiles the core clocks 17-24% lower on the c7i and 6-21%
on the c8i, and its SMT sibling with it, while doing twice the work (one c7i
of the three measured held 3.5 GHz under them, not 2.4-2.6, and gained
more): `backend/avx2/CLIMB.md`, 2026-10-24.

**Qwen3.5** (`arch/qwen35.c`) is the first model here that is not a
transformer. Three layers in four replace attention with a Gated DeltaNet
recurrence: one projection makes q, k and v, a four-tap depthwise causal
convolution and a SiLU run over all three before they are split, q and k are
l2-normalized, and a `[16][128][128]` fp32 state per layer is carried forward
by the delta rule: decay, `k^T S`, a rank-1 correction, `q^T S`. That state is
the whole of what such a layer remembers, so eighteen of the twenty-four
layers cost 1.05 MB each whatever the context length is, and only six have a
KV cache at all. The remaining quarter is grouped-query attention with
`head_dim = 256`, a rotation over only the first 64 of those lanes at
theta = 1e7, and a sigmoid gate on every output channel rather than one per
head. The gate ships interleaved with q inside one projection and the
converter splits the two apart, the zero-centered norms have their `1 +` folded
in, and `A_log` is stored as `-exp(A_log)`; the engine therefore runs one kind
of RMSNorm, one kind of matmul, and three new ops totalling 170 lines. Its
tokenizer needed a fifth pre-tokenizer flavor and, for the first time, a
normalizer: Qwen3.5 declares NFC, and `"e" + U+0301` is not `"é"` to a BPE
table. `core/nfc.h` is 78 KB of generated tables. The 0.8B is the first model
in this tree whose embedding is a third of it (248,320 x 1,024 rows, tied).

Two of those three new ops turned out to want the backend rather than core.
`pn_k_delta_chunk` walks the state for one head over a chunk of tokens,
because at decode that walk is a DRAM read-modify-write stream and not
arithmetic — dropping its whole second pass moves decode by 0.6%, dropping
only its *stores* moves it by 10% — and because at prefill it is the opposite
and wants every core, and a slice of the state held in cache across the chunk;
`pn_k_conv_silu` takes the four-tap convolution four channels at a time, which
gcc will not do for a loop nest with taps per channel and a rolling history
inside a sequence, and which was 15% of a Qwen3.5 prefill. Both are lane for
lane the scalar loop in `backend/ref`, so the logits are byte-identical either
way, and both are in `tests/kcheck` against a reference in double.

For Qwen3.5, quantizing the checkpoint beats repacking somebody's Q4_0. Both
files are 591 MB and both read 585 MB per token, but Q4_0 carries no per-block
minimum, so a repack pays q4_1's five bits per weight for Q4_0's four and a
half bits of information. Over 8192 tokens of encyclopedic English the repack
is 0.035 nats worse than our own q4_1 (paired standard error 0.0063,
t = -5.5): small, but the first architecture here where the GGUF path is the
worse of the two rather than the better.

**MiMo-V2.6-Distill-Qwen-9B** (Xiaomi, MIT) is Qwen3.5-9B after 77B tokens
of supervised fine-tuning on Xiaomi's agentic data, and tensor for tensor the
same shape, so the `qwen35` path takes it unchanged. What Xiaomi changed is
the chat template, and a fine-tune of that size is enough to re-teach a 9B
where its markers go: ChatML's tokens in a shape that is not Qwen's — no
newline between turns, nothing trimmed, every assistant turn spelled
`<think>reasoning</think>answer` with no newlines of the template's own, and
a generation prompt that stops at the role line so that the model writes its
own `<think>` (SmolLM3's shape; Qwen's prompt opens the block for it). It is
the fourteenth chat template, `mimo`, and the converter tells it from Qwen's
by one line of the Jinja; `template-check` is 0 mismatches over 9 cases in
each thinking mode. Its sampling defaults are Xiaomi's `generation_config`
alone — temperature 0.6, top-p 0.95, top-k 20 — because Qwen's presence
penalty is Qwen's advice for Qwen's weights.
Quantized like the rest of the fleet, scale search only (the qwen35
reference collects no importance matrix): **`q4_k`, 5754 MB, +1.96% against
its own `q8_0`** (t 1.88), with `q6_k` at 7374 MB lossless (−0.05%) and not
taken, and the untied 248k-row embedding at `q4_k` because decode reads it
one row at a time. It needs the 8 GB board: 5175.0 MB per token, 18.3 tok/s
prefill, 2.4 tok/s decode (2.6 through the two-stage head), 5.48 GB peak RSS
at `-c 2048` (the 2026-10-02 table above, the sketch included; 17.0 / 2.4 and
5.34 GB on the day it shipped) — 255 MB per token fewer than the rebuilt Qwen3.5-9B reads, which is the
`q6_k` head against its `q8_0` one.

**Its build is also what found that the 9B had been decoding through the
wrong matrix for a week.** Qwen3.5's 0.8B, 2B and 4B tie the output head to
the input embedding; the 9B does not, and writes `tie_word_embeddings: false`
at the top of its config and nothing inside `text_config`, which is where the
converter read the flag, with a default of tied. So `qwen3.5-9b.pnf` shipped
on 2026-09-15 with no `lm_head`, and the engine, told the file was tied,
projected every hidden state onto the input embedding — a matrix with a
cosine of 0.016 to the real head. Perplexity on the README text: **727,604**,
against 7.88 for the rebuilt file. The model had been emitting noise at
exactly the tok/s the table reported, and nothing noticed, because a 5.4 GB
file was too large for `make check` and the 8 GB board had only ever
benchmarked it. MiMo's config writes the flag where the converter looked, so
its build planned no head and the engine refused the file at load — the loud
failure that found the silent one. The planner now asks the checkpoint
whether it carries `lm_head.weight` rather than asking the flags, an untied
embedding takes the body's type (it is read one row per token, never as a
matrix), both 9B files are in `CHECK_MODELS`, and every file on the shelf
went through `tests/sweep.sh` the same day: smoke and a perplexity read, and
nothing else was broken. Rebuilt on the old recipe the 9B was 6072 MB with
its head at `q8_0` where the old file had none, and read the same 5429 MB per
token — the head is the width of the embedding it had been reading in its
place — at 18.0 / 2.3 tok/s on the 8 GB board; what changed was only what
the tokens said. It then went through the K ladder like the rest of the
fleet, below, and ships as `q4_k`: 5754 MB, +3.17% against its own `q8_0`
(t 4.20) and −2.86% against the `q4_1` it replaces (t −3.09) at 5% fewer
bytes, with `q6_k` at 7374 MB lossless (+0.25%, t 0.96) and not taken — on an
8 GB board 7.4 GB of file is the difference between room and none. Its
plain `q4_1` cost, +6.20%, is the 0.8B's +6.52% again at ten times the size.
On the 8 GB board it now reads 5175 MB per token at 18.3 / 2.4 tok/s, the same
bytes and the same speed as the MiMo file, which is the same shape.

**Granite 4** (IBM, Apache-2.0) needed no new arithmetic. `GraniteForCausalLM`
is the llama block exactly, plus four scalars applied at runtime: a multiplier
on the embedding, one on the attention scores that replaces `1/sqrt(head_dim)`,
one on both residual adds, and a division of the logits. All four fold into
the weights at conversion because RMSNorm is scale-invariant: write the folded
residual stream as `c·x`, and the embedding wants `c·mu_e`, `wq` wants
`alpha·sqrt(head_dim)`, `wo` and `w_down` want `c·mu_r`, the lm_head wants
`1/s`; `c` is 1 with a separate lm_head and `1/(mu_e·s)` when tied, so the tie
survives. The one thing scale invariance does not cover is the epsilon, so the
file records `eps·c²`: on `granite-4.0-1b`, `c = 1/96` and the shipped
`rms_eps` is 1.09e-9. Checked the only way that means anything: the same 35
ids through the float64 reference on the unfolded bf16 checkpoint and on a
folded f32 `.pnf` differ by 4.8e-6, f32 rounding and nothing else.
`arch/llama.c` did not change a line. The Granite 4.0 dense models declare
`GraniteMoeHybridForCausalLM` but are neither hybrid nor MoE; they fuse the
SwiGLU's gate and up into one matrix, which the converter splits. The real
hybrids, `granite-4.0-h-*`, are Mamba-2 and are refused with a message.
Granite 4.0's tokenizer is the LFM2 flavor bit for bit; 4.2's is the GPT-2
alternation without the digit split, a sixth flavor one line long. Two chat
templates, and `tokcheck` is 0 mismatches over 20,442 strings on each.

**RoPE scaling is not a long-context feature.** The converter used to read
`rope_theta` and nothing else, which is right for every model here except two
and silently wrong for those. Llama-3.2 carries `rope_type: "llama3"`, and what
that does is divide the **low**-frequency half of the band by 32: 17 of the
1B's 32 inverse frequencies change, one of them by 96.9%. Nothing about that
waits for a long prompt. `models/llama-3.2-1b.pnf` as first published and the
same file re-converted — identical weights, only the band differs — answer
"name three rivers in France" with byte-identical text, and differ in logits by
0.54 at 64 positions, 1.71 at 256, 4.61 at 1024, changing the argmax at 1 of
64 positions and 169 of 2048. A wrong band is fluent.

So `pn_build_rope` now builds four: `default`, `linear`, `llama3` and `yarn`,
selected by one param the converter writes and every earlier file omits. The
band is where the whole difference lives — `llama3` measures its ramp in
wavelengths, `yarn` in rotations across the pretraining window — and the two
details that matter in `yarn` are in the reference implementation rather than
the paper: the correction range clamps to `dim - 1` although there are only
`dim/2` frequencies, and `truncate` rounds its ends outwards first.
`attention_factor` is *not* part of the band; it multiplies cos and sin, so it
reaches the rotated q and the rotated k alike and an attention logit carries
its square. Folding it into `wq` at convert time, which looks equivalent,
would apply the square root of it.

What let this ship was that the numeric reference agreed. `ref_llama.py` read
the same `rope_theta` out of the same `.pnf` and built the same unscaled
table, so engine and reference were wrong together and every check passed.
`tools/pinfer_tools/rope.py` is now the one implementation, `ref` takes
`--hf-config` to read the band from the checkpoint rather than from the file
under test, and it refuses to run when the two disagree — pointed at the
published file it says so in one line. Forcing the engine back to no scaling
moves the reference's verdict from 0.011 to 1.70 on Llama-3.2-1B and from
0.013 to 13.3 on K2-Horizon-0.9B, which is the test that the reference can
now fail. `tests/ropecheck.py` holds `rope.py` against `transformers`'
`ROPE_INIT_FUNCTIONS` on every checkpoint in `dl/` and on 340 synthetic
configs that walk the band boundaries; `tests/kcheck` holds the C against a
double reference written a second time, over 38,164 specs and 1.8 M
frequencies, worst relative disagreement 6.6e-16.

**SmolLM3** (HuggingFace, Apache-2.0) is the llama block with one bit changed:
every fourth layer is trained with **no positional encoding at all**. Layers
3, 7, ... 35 leave q and k unrotated, so their only sense of order is what the
rotated layers below them put in the residual stream. That is what NoPE buys:
`max_position_embeddings` is 65536 and `rope_scaling` is null, so the long
context is the layer pattern rather than a rule that stretches theta. In the
engine that is one guard around two `pn_rope` calls and one param,
`nope_interval`; a file that does not record it rotates every layer, so
nothing already converted moved. The checkpoint states the same thing twice,
as a period and as a 36-entry list, and the converter refuses a list that does
not follow the period rather than record a period that is not what the model
does. Checked the way the other architectures were: 32 positions through the
float64 reference and through the engine's fp32 path differ by 5.6e-3, and
forcing the reference to rotate every layer instead moves the same logits by
5.8 — not a difference you would find by reading the output. Its tokenizer is
llama-3's vocabulary behind LFM2's pre-tokenizer, so no new flavor; its chat
template is the eleventh, one of the two here that write today's date into
the prompt (Llama 3.2 is the other) and the only one that never closes its
system turn.

**K2-Horizon-3.7B** (IFM, Apache-2.0) advertises a "mixture of value
attention", and in this size it is switched off: `K2HorizonMoVAAttention` is
instantiated only for a layer that is both outside `mlp_only_layers` and has
`mova_num_experts > 0`, and this checkpoint lists all 36 layers and sets both
expert counts to 0. Every layer is therefore plain GQA — 32 query heads over 8
key/value heads at head_dim 128, `attention_bias` false, no q/k norm, no
attention gate — with a SwiGLU MLP. That is arch/llama.c's block exactly, and
the converter refuses a sibling that turns any of those switches back on
rather than writing a file that would load and answer confidently with the
wrong layer body.

What is new is the **norm**. `K2HorizonRMSNorm` reshapes the row into
`layernorm_num_groups` chunks, takes the mean square of each chunk on its own,
and scales it by its own reciprocal square root; the weight stays full width
and is applied after the chunks are put back together. So `pn_rmsnorm_g` takes
a group count, `pn_rmsnorm` is that function with `groups = 1`, and the three
hidden-width norms — the two in each layer and the final one — pass the file's
`norm_groups`. A per-head q/k norm never does: that row is already one group
per head. A file that does not record the param reads as 1 and is computed bit
for bit as it was before, which was checked rather than assumed: `pinfer
logits --all --json`, `ppl` and greedy generation are byte-identical across
SmolLM2-135M, LFM2.5-230M and Qwen3.5-0.8B, on the int8 path and on
`PN_NO_I8`. Ignoring the grouping is not a rounding error — forcing the
reference to `norm_groups = 1` moves the same logits by up to 16.4 and changes
the argmax at 4 of 14 positions.

Its tokenizer needed a **sixth pre-tokenizer flavor**. The alternation is
LFM2's, digit rule and symbol class included, but the word branch is
`(?:\p{L}|\p{M}|\u200C|\u200D)+` and there is an NFC normalizer — so
combining marks join their letter the way Qwen3.5's do while still being able
to open a symbol run the way LFM2's do. Classified as LFM2 it would have been
right on everything the project routinely reads and wrong on text carrying
marks or a zero-width joiner. `tokcheck` is 0 mismatches over 20,442 strings.
Its chat template is the twelfth: ChatML's shape spelled `<|ifm|im_start|>`,
no newline between turns, and a generation prompt that always opens a
reasoning block, whose marker is one of three that `reasoning_effort` picks
between. `template-check` is 0 mismatches over 9 cases, and over 12 with the
effort cases added.

**K2-Horizon-0.9B** is the same block with the same switches off —
`mlp_only_layers` lists all 28 layers, both expert counts are 0, there is no
attention gate, `rope_head_dim` equals `head_dim`, and `layernorm_num_groups`
is 1, so the grouped norm the 3.7B needed is inert here and computes the same
bits the ungrouped one does. What is new is **YaRN**: `rope_theta` 1e6, factor
16, beta 128/4 over an 8192 pretraining window, which leaves 6 of 32 inverse
frequencies alone, ramps 8 and divides 18 by 16, plus an `attention_factor` of
1.2772588722 on cos and sin. Checked against the checkpoint's own modeling
code rather than against itself: the float64 reference on the bf16 weights and
`transformers`' own fp32 forward over 256 positions differ by **3.1e-5**. It
also needs a *thirteenth* chat template, because its 64k vocabulary spells
token 0 `<|begin_of_text|>` and not `<|ifm|begin_of_text|>` and its Jinja opens
with no bos at all, while normalizing a past assistant turn's reasoning block
instead of replaying it. Rendering it as the 3.7B would byte-encode seven
tokens of unseen text in front of every prompt; `template-check` is 0
mismatches over 9 cases with the variant, 9 without it.

**K2-Horizon-7B** is the 3.7B's config with three numbers changed: hidden
4096 (from 2560), ffn 12288 (from 10240) and `layernorm_num_groups` 4 (from
2), so each hidden-width norm is four 1024-wide chunks. The switches are
off the same way (all 36 layers in `mlp_only_layers`, no experts of either
kind, no attention gate, `rope_head_dim` equal to `head_dim`), and its
modeling code and `tokenizer.json` are the 3.7B's byte for byte. So it
needed no engine change. That was checked, not assumed. `transformers`' own
fp32 forward, run one module at a time from the bf16 shards, and the
float64 reference on the same weights differ by **3.3e-5** over 57
positions, argmax 57 of 57. The engine on the `q8_0` build and the
reference on that file's own weights differ by 0.46 on the int8 path and
0.014 on `PN_NO_I8`, the same as the shipped 3.7B on the same ids (0.50
and 0.007). `kcheck` gained the 4096/4 norm. Its Jinja is a later revision
than the 3.7B's: content given as a list of text parts is joined, and a
system turn's content goes through the same macro. With string content it
renders the same ids, so it keeps the twelfth template. `template-check`
is 0 mismatches over 19 cases, and over 22 with `--think both`, and
`tests/toolcheck` and `tests/toolserve.py` pass on it with 0 failures (10
forced generations at temperature 1.0, 11 calls, all valid). Its
config writes `"_name_or_path": ""`, and that empty string used to become
the file's name; the converter now falls back to the directory's name.
It fits an 8 GB board and not a 4 GB one. On an Intel Core 3 304 mini PC
(Windows x64, 11.8 GB, the signed exe of `1924939`, Balanced plan with the
Best performance mode, sleep on AC off), `pinfer bench -c 2048` with the
page cache warm, median of three, reads 47.8 tok/s prefill, 6.8 decode and
7.3 through the two-stage head; decode is 6.8 in all three and prefill
within 1.3%. 6.8 tok/s of 5256 MB is 35.7 GB/s, beside the 37-39 GB/s the
same box streams large files at. An earlier pass that read 43.2 / 5.0 / 4.7
and 35.3 / 3.8 / 3.7 ran with sleep on idle still on, and the box
slept during its third run.

**Spark-X2.6-4B** is X2.5-4B's config, modeling code, `generation_config.json`
and `tokenizer.json`, all byte for byte, so it needed no engine change. The
engine on its `q8_0` build is 0.275 from the float64 reference on that file's
weights on the int8 path and 0.0029 on `PN_NO_I8`, at the last of 70
positions, with the same argmax. The card calls it "exactly the same
architecture … improved post-training", but it names a new base,
`Spark-X2.6-4B-Base`, and that base is not X2.5's. On the tensors of the last
shard (layers 34 and 35 and the final norm), the two bases are 0.22 to 0.25
apart in relative Frobenius norm. That is as far as X2.5's whole post-train
moved it from its own base, 0.20 to 0.23. So X2.6 is a new base and a new
post-train, and it behaves like one: its `q4_k` costs a tenth of what X2.5's
did (the quantization decision, below). It is the
**sixteenth chat template**, a variant of X2.5's in three places. With
thinking on, the default system text gains two lines naming a
`thinking_effort`. A blank line now comes before `## Tools`. And each tool is
written as compact JSON (`separators=(',', ':')`, 9 ids fewer per
`get_weather`). The card names three levels, none, low and high, and the Jinja
raises on anything but `high` (its default) and `low`. So `"none"` is thinking
off, `"low"` is low, and `"medium"`, `"high"` or no effort at all is high.
`template-check` is 0 mismatches over 19 cases and over 22 with `--think
both`, against transformers 5.17.0 and the card's 4.57.1. A mapping check
through 4.57.1 with `trust_remote_code` covers each pinfer level × thinking ×
tools: 20 of 20. `tokcheck` is 0 mismatches over 974 strings and over 3,474
with `--fuzz 3000`. `tests/toolcheck` and `tests/toolserve.py` pass with 0
failures (10 forced generations at temperature 1.0, 10 calls, all valid).

## The quantization decision

**Repack, do not requantize.** When a model's authors publish a quantized
GGUF, the converter carries their integers across and rewrites only the scale:

```
$ pinfer-tools convert MiniCPM5-1B-Q4_K_M.gguf models/minicpm5-1b.pnf
  ggml  -> pnf    tensors
  q4_k  -> q4_1   145
  q6_k  -> q8_0   25
  f32   -> f32    49
```

Q4_K_M is not a uniform 4-bit format — it promotes `attn_v`, `ffn_down` and the
output projection on a third of the layers to Q6_K, using an importance matrix
and an evaluation we do not have, and re-deriving that allocation would be
guessing at a decision already made. Q4_K's integers land in q4_1 unchanged;
Q6_K's go into q8_0, which is *finer* than what they came from (255 levels
against 63), so the precision the authors bought is kept rather than discarded.
`pinfer info` prints the provenance — `official GGUF, values preserved` against
`checkpoint, quantized by the converter` — because those are different models
and a results table that does not say which is not a results table.

The same rule makes LFM2.5's quantization-aware-distilled Q4_0 files free:
Q4_0 is `d·(q−8)` and q4_1 is `q·D + M`, so `D = d`, `M = −8d`, and the repack
is exact rather than close. `models/lfm2.5-350m.pnf` is the authors' QAD
weights, bit for bit, in this engine's row layout.

**Exact in value was not free in bytes, and `--type q4_0` is what that cost
was.** `M = −8d` is an fp16 per block that is a fixed multiple of the `d`
beside it: q4_1 spends **20 bytes per 32 weights where the publisher spent
18**. A `q4_0` file carries the same integers and the same `d` with that
redundancy removed — 18 bytes, 4.5 bits a weight — and the engine computes the
min instead of loading it, which is one fp16 load and one FCVTL fewer per four
blocks in the decode dot. The four LFM2.5 files lose 5.9–8.5% of their read
per token for **bit-identical logits**: `pinfer logits --all` is md5-identical
between the two builds, and paired nll over 2048 positions is +0.00%, t 0.00.
On a Pi 5 that measured **−5.3% of a decode token at 350M and −7.8% at 1.2B**,
with prefill 1.5–1.8% *faster* — the narrower model collects less of its
ledger because a 1024-wide `q4_0` dot has only 8% of instruction-issue
headroom over its own two-reader read where a 2048-wide one has 20%.
`backend/neon-dp/CLIMB.md` has the pricing that predicted that and the board
tables that confirmed it.

**And QAD is not a quantization of the published model — it is a different
model, and choosing the wrong publisher file costs more than any format
does.** LiquidAI's repos carry a Q4_K_M beside the QAD-Q4_0, and it is 8–10%
smaller once `--type q6_k` keeps it whole, so it was built at both sizes and
measured. Paired nll over 2048 positions, QAD against Q4_K_M → q6_k:

| | file | ppl | vs QAD | t |
|---|---|---|---|---|
| LFM2.5-350M QAD-Q4_0 → q4_1 | 253 MB | **45.03** | — | — |
| LFM2.5-350M Q4_K_M → q6_k | 228 MB | 172.53 | **+283.18%** | 24.47 |
| LFM2.5-350M **Q8_0**, the vendor's own | 378 MB | 57.88 | +28.56% | 10.74 |
| LFM2.5-1.2B QAD-Q4_0 → q4_1 | 792 MB | **23.91** | — | — |
| LFM2.5-1.2B Q4_K_M → q6_k | 730 MB | 24.77 | +3.60% | 2.60 |

Both were rejected; the QAD repacks still ship. The row that explains the
other two is the third: **the vendor's own eight-bit file is 28.56% worse than
its four-bit one**, which cannot be a quantization effect, so QAD-350M is a
distilled model in its own right and there is no f32 ancestor to put a ladder
against. The 1.2B's +3.60% is the ordinary shape of this trade — real,
modest, not worth 7.8% of file. The 350M's +283% is what happens when a
generic K-quant is applied to a model whose vendor went to the trouble of
distilling one. `models/experiments/` keeps both rejected builds.

**`--type q4_k` keeps the super-block instead, and that is about bytes.** Q4_K
carries eight 6-bit scales and eight 6-bit mins per 256 weights; unpacking
them into q4_1's fp16 pairs costs nothing in quality — paired nll over 2048
positions puts the two builds of K2-Horizon-0.9B **indistinguishable** (+0.10%,
t 0.95), because 2^-11 of relative rounding sits well under a quantization
step of 1/15 of the block range — but it costs 5.0 bits a weight where the
source spent 4.5. `--type q4_k` copies the 144-byte blocks whole:

| K2-Horizon-0.9B | file | read/token | vs f32 |
|---|---|---|---|
| q4_1 from bf16 | 719 MB | 655.4 MB | +12.34% |
| Q4_K_M → q4_1 (`--type q4_1`) | 772 MB | 708.3 MB | **+2.08%** |
| Q4_K_M → q4_k (`--type q4_k`) | 718 MB | 660.8 MB | **+2.18%** |
| Q4_K_M → q6_k (`--type q6_k`) | **665 MB** | **607.6 MB** | **+1.97%** |

So `--type` is a ladder of how much of the source's own quantization the file
carries: `q4_1` repacks both K-quants down, `q4_k` keeps Q4_K super-blocks
whole, **`q6_k` keeps Q6_K as well and carries the GGUF across entire** —
665 MB against a 666 MB GGUF, and the converter prints *100.0% of the weight
bytes carry the source's own quantization*. Q6_K → q8_0 was never free the
way Q4_K → q4_1 was: q8_0 is finer (255 levels against 63), but the two
16-weight scales of a 32-block **collapse into one**, and removing that
collapse is the only step of the three that moves perplexity in the right
direction.

Both K-quants are **passthroughs and not quantizers** — they take a GGUF that
already has those tensors, and there is no bf16 → K-quant path here, because
what makes a K-quant worth having is llama.cpp's iterative per-sub-block
scale search rather than the block layout.

`--type q4_0` is a rung of its own, for the other kind of publisher file. It
is the same idea one format down — keep what the source wrote instead of
repacking it — applied to a Q4_0 GGUF, and it is the one type where pinfer had
been spending *more* bytes than the publisher:

| LFM2.5 | file at `--type q4_1` | at `--type q4_0` | read/token | |
|---|---|---|---|---|
| 230M | 174.6 MB | **164.4 MB** | 171.9 → 161.7 MB | −5.9% |
| 350M | 252.6 | **234.7** | 249.9 → 231.9 | **−7.2%** |
| 1.2B | 792.1 | **727.4** | 788.2 → 723.4 | **−8.2%** |
| 2.6B | 1806.3 | **1654.1** | 1794.8 → 1642.7 | −8.5% |

It is a passthrough with no encoder at all — not even a K-quant's — and it
refuses a checkpoint source, a `--lmhead`/`--embed q4_0` on one, a GGUF tensor
it would have to quantize, and a GGUF that carries no Q4_0 in the first place.
A Q6_K or F32 tensor in a Q4_0 GGUF takes the route it always did.

### What each model is quantized to, and why

There is no house format. Each file gets the type its own measurement asks
for, because **what `q4_1` costs is not a property of `q4_1`** — it ranges
over an order of magnitude across the fleet. Paired nll, 2048 positions of the
same text, against a `q8_0` or `f32` build of the *same* checkpoint
(`pinfer ppl --dump-nll` then `pinfer-tools nllcmp`):

| model | what `q4_1` from bf16 costs | t |
|---|---|---|
| Spark-X2.5-4B | +4.26% | 3.27 |
| Qwen3.5-4B | +4.85% | 5.51 |
| SmolLM3-3B | +5.60% | 4.59 |
| Spark-X2.5-1.7B | +5.73% | 2.72 |
| Qwen3.5-0.8B | +6.52% | 5.39 |
| Qwen3.5-9B | +6.20% | 6.23 |
| Granite 4.2-8b | +6.59% | 3.29 |
| Qwen3.5-2B | +6.85% | 6.64 |
| Llama-3.2-1B | +10.63% | 8.84 |
| K2-Horizon-0.9B | +12.34% | 6.78 |
| SmolLM2-360M | +13.44% | 8.79 |
| Granite 4.0-1b | +17.03% | 6.75 |
| SmolLM2-135M | +23.24% | 11.62 |
| **Granite 4.0-350m** | **+44.81%** | 14.82 |

Two effects, separated on purpose. **Size**: within Granite, the 1b pays 17%
where the 350m pays 45%. **And something that is not size**: at the same size,
Granite 4.0-350m pays 3.3× what SmolLM2-360M does.

The obvious suspect was Granite 4's scalar fold — four multipliers folded into
the weights at conversion — and it is **not that, and not the weights either**.
The same `quantize_q4_1` the converter runs, applied in numpy to the raw bf16
checkpoints: q4_1's relative rms weight error is **0.0803 on Granite 4.0-350m,
0.0800 on SmolLM2-360M, 0.0802 on Qwen3.5-0.8B**, with the same per-block
outlier ratio (absmax/rms 2.4) and no tensor class standing out in any of
them; and folding Granite's tensors before quantizing changes its error by
+0.0000, which is what `granite.py` said would happen (a per-tensor scalar
moves `d` and `m` and not the integers). Identical weight error, a 7× spread
in what it costs. So the mechanism is downstream of the weights: **which
weights the network amplifies** — which is the quantity an importance matrix
measures, and why an imatrix Q4_K_M beat this converter's q4_1 by 5× on
K2-Horizon with the same block format.

**And the sensitivity has a shape, and the shape is the same in every model.**
Splicing q4_1 and q8_0 tensors by class — each class *alone* at q4_1 with the
rest of the body at q8_0, on Granite 4.0-350m:

| class | costs | | class | costs |
|---|---|---|---|---|
| `wo` | −0.20% (free) | | `wk` | +3.42% |
| `w_gate` | +0.77% | | **`wv`** | **+8.38%** |
| `wq` | +2.67% | | **`w_down`** | **+11.17%** |
| `w_up` | +3.17% | | | |

Two classes carry it, and `wv` is 7M of the model's 352M parameters. The
costs compound (the seven sum to 29%; together they are 45%), so the
combinations were measured rather than added. This is exactly the allocation
Q4_K_M makes — `attn_v` and `ffn_down` promoted — found again from the other
direction.

`q8_0` is not the same trade. Against `f32` on the same weights it is **+0.33%
on Granite 4.0-350m (t 1.28, indistinguishable)**, +0.45% on SmolLM2-360M and
+0.61% on SmolLM2-135M, which agrees with the +0.29% the K2-Horizon ladder
measured. So for a model this fragile the choice is not "4 bits or 8 bits", it
is **45% of quality or 0.3%**.

So the rule, in order:

1. **The authors published a quantized GGUF → repack it**, at the highest
   `--type` rung the file supports. Their allocation was chosen with an
   importance matrix and an evaluation we do not have.
2. **No GGUF, and the model is small enough that `q8_0` still fits the board
   it is *for* → `q8_0`.** A 135M model exists to be tiny; doubling 99 MB to
   remove 23% of its perplexity is not a close call.
3. **Otherwise `q4_1`, with `wv` and `w_down` carried at `q8_0` where the
   model is sensitive enough to pay for it** — `--promote wv,w_down`, 11–18%
   of the bytes — and the cost measured and written into `models.json` rather
   than assumed. What the promotion buys, seven families, same instrument:

   | | `q4_1` | `--promote wv,w_down` | bytes |
   |---|---|---|---|
   | Granite 4.0-1b | +17.03% | **+4.49%** | +15% |
   | Llama-3.2-1B | +10.63% | **+3.76%** | +14% |
   | SmolLM3-3B | +5.60% | **+0.72%**, t 0.84 | +18% |
   | SmolLM2-1.7B | +13.56% | **+4.11%** | +20% |
   | Llama-3.2-3B | +5.74% | **+1.45%** | +16% |
   | Qwen3.5-0.8B | +6.52% | +4.35% | +7% |
   | Spark-X2.5-1.7B | +5.73% | +4.11% | +15% |
   | *(Granite 4.0-350m)* | *+44.81%* | *+12.48%* | *+11%* |
   | *(SmolLM2-360M)* | *+13.96%* | *+5.00%* | *+15%* |

   Two more were measured against their own plain `q4_1` rather than a
   baseline, because building a q8_0 of a 3–4B on the desktop is what trips
   its memory watchdog: **Granite 4.2-3b −4.16%** (t −3.07, +16% bytes) and
   **K2-Horizon-3.7B −10.63%** (t −9.28) — the latter at +23% bytes, which
   makes it a 3.9 GB file and moves it off the 4 GB board, so it is not
   promoted here.

   The last two rows ship at `q8_0` outright. Qwen and Spark are left plain:
   they were already in the good regime and 7–15% of bytes for two points is
   not a trade worth making. Everything else in this tier shipped promoted —
   until the quantizer below replaced every one of those files on 2026-09-17.

   **What it costs is the byte ratio, and nothing else.** Granite 4.0-1b on
   the Pi 5, alternating pairs: decode 6117 → 7033 ms, **+15.0% of time for
   +14.9% of bytes**. (Prefill could not be read from that batch — alternating
   two 1.1–1.3 GB files on a 4 GB board is the page-cache regime the table
   above warns about — and wants the 8 GB board.) The converter reads the
   promotion back off the tensor table into the file's `recipe`, so `retag`
   reconstructs the same line.

What rule 2 costs, measured on the Pi 5, three alternating pairs each:

| | decode | prefill | file |
|---|---|---|---|
| SmolLM2-135M | 94.4 → 71.0 (−24.8%) | 812 → 817 (**unchanged**) | 99.5 → 146.5 MB |
| SmolLM2-360M | 40.0 → 28.7 (−28.2%) | 319 → 317 (unchanged) | 250.4 → 387.0 MB |
| Granite 4.0-350m | 42.0 → 29.6 (−29.5%) | 391 → 395 (unchanged) | 267.8 → 377.0 MB |

**Prefill pays nothing** — it is compute bound and `q8_0`'s unpack is a sign
extension — and decode pays about the byte ratio, as it must. SmolLM2-360M is
the weakest of the three and is the one to revisit first: −28% of decode for
+13.4% of quality, where the other two buy 23% and 45% for the same price.

Rule 3 is the one that wants replacing rather than tuning. Every model in it
has **tied embeddings already at `q8_0`**, so all of that cost is in the
`q4_1` body, and this converter has nothing between 5.0 bits and 8.5. That gap
is the whole case for a bf16 → K-quant quantizer: 4.5 bits with a real scale
search would be *smaller than `q4_1` and better*, which dissolves the table
above instead of trading against it.

### Gemma 4 E2B, measured on what it is for

On raw prose an instruction-tuned model is the wrong instrument, and this
one shows it plainly: Gemma 4 E2B reads perplexity 27–330 on the README,
WikiText and the design brief, and over eight 2,000-token slices of them a
`q6_k` build reads 3% *better* than `f32` and a `q4_k` build swings from
−12% to +12% slice by slice at |t| 3–5. So the ladder was run on what the
model writes: eight multi-turn chats it wrote itself (transformers fp32,
pure sampling at temperature 1, each turn on the conversation so far),
perplexity 2.3–3.4. Over its own samples a build's nll above `f32`'s
estimates KL(f32 ‖ build), which no build can beat. Paired nll, the mean of
the eight slices' changes, t over the slices (df 7), as `backend/neon-dp/CLIMB.md`
asks for after a single nllcmp t proved a coin:

| build | against `f32` | t | file | streamed |
|---|---|---|---|---|
| `q8_0` | +0.33% | 4.66 | 4928 MB | 2423 MB |
| `q8_0`, fp32 activations (`PN_NO_I8`): the null | +0.15% | 3.21 | | |
| `q6_k` | +0.74% | 3.28 | 3807 MB | 1871 MB |
| **`q6_k`, table `q4_k`** (ships since 2026-10-17, [chosen again after a picture](#gemma-4-e2bs-text-chosen-again-after-a-picture)) | **+0.92%** | 3.31 | **3202 MB** | **1871 MB** |
| `q6_k` but `w_gate` at `q4_k`, table `q4_k` (shipped 2026-10-08 to 10-17) | +1.19% | 2.24 | 3068 MB | 1737 MB |
| `w_gate` and `w_up` at `q4_k`, rest `q6_k` | +4.83% | 6.25 | 2934 MB | 1603 MB |
| `q4_k` (`wv`, `w_down` at `q6_k`, the default) | +12.83% | 7.43 | 2854 MB | 1523 MB |

The null control - the same `q8_0` weights with fp32 against int8
activations - reads −0.18% (t −2.17) against itself, so a few tenths of a
percent is the floor here. `q4_k` costs this model three to five times what
it cost the families above it, and the cost is not where Q4_K_M puts it.
Each class alone at `q4_k` with the rest at `q6_k`:

| class | costs | | class | costs |
|---|---|---|---|---|
| `w_up` | +3.67% | | `ple_gate` | +0.54% |
| `ple_up` | +3.00% | | `ple_proj` | +0.28% |
| `wo` | +2.28% | | `w_gate` | +0.26% (t 0.64) |
| `wq` | +0.60% | | `wk` | +0.22% |

`ple_up`, the per-layer embedding's way back into the residual stream, is
14M weights and costs as much as `w_up`'s 519M. `w_gate` is the one large
class that does not care, so it alone goes to `q4_k`: indistinguishable from
the all-`q6_k` body (+0.26%, t 0.64) for 130 MB a token less, about 7% of
decode. The token table costs 0.17–0.18% at `q4_k` against `q8_0` or `q6_k`
on either body, and on a `q4_k` body a `q6_k` or `q8_0` table measures
−0.10% and −0.09%: it stays `q4_k`, which leaves the download 1.2 GB
smaller and reads 5 KB a token off the card where `q8_0` would read 9.5 KB.
The tied head stays `q6_k`; `q4_k` there costs +1.22% (t 5.82). No importance
matrix: `pinfer-tools imatrix` has no reference forward for `gemma4`.

That held for text. Once the file read pictures, `w_gate` at `q4_k` cost
1.10% after one (t 10.7), four times what it cost a chat, and the text
was chosen again on those answers: since 2026-10-17 E2B ships `q6_k`
throughout with the table at `q4_k`
([below](#gemma-4-e2bs-text-chosen-again-after-a-picture)).

### Gemma 4 E4B, measured the same way

Eight chats E4B wrote itself (E2B's 64 user turns, transformers
fp32, pure sampling; 1,811–2,207 tokens each, perplexity 2.3–5.2), each a
single window, paired nll against an `f32` build, t over the slices (df 7):

| build | against `f32` | t | file | streamed |
|---|---|---|---|---|
| `q8_0` | +0.25% | 2.98 | 7941 MB | 4936 MB |
| `q8_0`, fp32 activations (`PN_NO_I8`): the null | +0.10% | 2.16 | | |
| `q6_k`, table `q4_k` | +0.73% | 3.33 | 5407 MB | 3812 MB |
| **`q6_k` but `w_up` at `q4_k`, table `q4_k`** (ships) | **+1.14%** | 4.58 | **5123 MB** | **3528 MB** |
| `q6_k` but `w_gate` at `q4_k`, table `q4_k` (E2B's recipe) | +1.72% | 6.37 | 5123 MB | 3528 MB |
| `w_gate` and `w_up` at `q4_k`, rest `q6_k` | +2.09% | 6.46 | 4839 MB | 3244 MB |
| `q4_k` (`wv`, `w_down` at `q6_k`, the default) | +11.61% | 7.12 | 4676 MB | 3081 MB |

The null control reads −0.15% (t −2.52) against `q8_0` itself, the same
floor as E2B's. Each class alone at `q4_k`, the rest at `q6_k`, against
the `q6_k` body:

| class | costs | | class | costs |
|---|---|---|---|---|
| `ple_up` | +6.95% | | `wq` | +0.43% |
| `w_gate` | +0.98% | | `w_up` | +0.41% |
| `wo` | +0.96% | | `ple_gate` | +0.10% (t 0.45) |
| `wk` | +0.89% | | `ple_proj` | −0.04% (t −0.47) |

The two large MLP classes have swapped places. On E2B `w_up` was the most
expensive class (+3.67%) and `w_gate` the one that did not care; on E4B
`w_up` is the cheapest of the large classes (+0.41%, for 284 MB a token
less) and `w_gate` costs more than twice that. So E4B ships E2B's recipe with
the other matrix at `q4_k`, which is as far from the `q6_k` body as E2B's
file is from its own, and 0.57% better than E2B's recipe on the same bytes
(paired, t −2.22).
`ple_up` is again the class a Q4_K_M-style rule would get wrong: 11M weights,
the largest cost here. A finding about one checkpoint does not move to its
sibling, which is why the ladder ran again.

The table stays `q4_k`, though not for the reason it did on E2B. A `q6_k`
table on the shipping body measures **+0.60% worse** (t 9.31), on every one
of the eight slices, although its rows are four times closer to the bf16
checkpoint's (relative rms 0.018–0.029 against 0.072–0.097 on six rows read
back from the two files) and the `ref` backend agrees with avx2 on both
files to the same degree. Logits over 400 tokens of chat agree: KL from
`f32` 0.0373 with the `q6_k` table, 0.0362 with `q4_k`. That is unexplained
and recorded as measured; a `q6_k` table would also cost 730 MB more download
for nothing a token reads.

### Nemotron 3.5 Bolt E4B, measured the same way

The ladder ran on eight chats Bolt wrote itself, from E4B's 64 user turns
with pure sampling. They came from transformers on the GPU with every matrix
in fp32 and the per-layer table in bf16, which a gather reads exactly. Each
chat is 1,605–2,207 tokens at perplexity 2.2–4.6 and is read as a single
window. Every build is paired nll against Bolt's own `q8_0`, t over the
slices (df 7). There is no `f32` build this time. The `q8_0` is the
reference a quant choice is made against, and E4B's sat +0.25% from its
`f32`.

| build | against `q8_0` | t | file | streamed |
|---|---|---|---|---|
| `q8_0`, fp32 activations (`PN_NO_I8`): the null | −0.38% | −5.47 | | |
| **`q6_k`, table `q4_k`** (ships, image tower `q8_0`) | **+0.54%** | 1.54 | **5407 MB** (5591 with the tower) | **3812 MB** |
| `q6_k` but `w_gate` at `q4_k` (E2B's recipe) | +1.18% | 3.29 | 5123 MB | 3528 MB |
| `q6_k` but `w_up` at `q4_k` (E4B's recipe) | +1.34% | 3.83 | 5123 MB | 3528 MB |
| `q4_k` (`wv`, `w_down` at `q6_k`, the default) | +12.79% | 8.48 | 4676 MB | 3081 MB |

Against the `q6_k` body, E4B's recipe costs +0.80% (t 3.13) and E2B's
+0.64% (t 2.95), and the two cannot be told apart (+0.17%, t 0.55). On E4B
that step cost +0.41%. On Bolt it costs twice as much, and the `q6_k` body
is the only rung that cannot be told from the `q8_0`. So Bolt ships `q6_k`
with the table at `q4_k`. That is 284 MB a token more than E4B's file, about
8% of decode at the byte ratio.

The null is larger than E4B's (−0.15%). Int8 activations on the `q8_0` cost
0.38% here by themselves, so against an fp32-activation reference every row
would read about that much higher.

### Qwen3.5's image encoder, measured on what it is for

The tower that turns a picture into the 0.8B's image tokens has a quant of
its own, chosen the way Gemma 4 E2B's text was: on answers the f32 model
wrote. tests/visionset.py's 220 images (photographs, text in photographs,
a rendered OCR ladder, charts, documents, screens; tests/README.md) each
got one answer sampled from transformers' fp32 Qwen3.5-0.8B at temperature
1, 41,306 tokens, and every build scores those same ids teacher-forced
after the same picture (`pinfer logits --reply`, tests/visionsample.py
`teacher --pnf`). Paired nll, t over the images (df 219). First the anchor:
the pinfer file with an f32 tower and f32 text reads +0.00% (+0.00002 nats,
t 0.68) against transformers' own nll of its answers, so what follows is
the build and not the harness. Every arm below holds the text at its
shipped `q6_k` and changes only the tower; "lost / gained" counts the 419
checkable questions the f32-tower build answers right and this one wrong,
and back; time is pi5-8gb (neon-dp, 4 threads, best of 3, a 4:3 picture at
234 tokens; 1.30 s more to prefill those tokens in every row):

| tower | nll vs f32 tower | t | scene text | lost / gained | tower | Pi 5 encode |
|---|---|---|---|---|---|---|
| `f32` | | | | (80.9% right) | 400 MB | 4.77 s |
| `q8_0`, every matmul on fp32 input | +0.11% | 1.36 | +0.20% | 4 / 1 | 112 MB | 4.92 s |
| `q8_0`, blocks 0-2 on fp32 input | +0.15% | 2.16 | +0.33% | | 112 MB | |
| `q8_0`, every `fc2` on fp32 input | +0.17% | 2.00 | +0.31% | 4 / 1 | 112 MB | 3.05 s |
| `q8_0`, block 0 on fp32 input | +0.20% | 2.43 | +0.40% | | 112 MB | 1.44 s |
| **`q8_0`** (ships) | **+0.32%** | 3.03 | +0.56% | 6 / 2 | **112 MB** | **1.12 s** |
| `q6_k` | +0.51% | 3.37 | +1.06% | 5 / 4 | 88 MB | 1.26 s |
| `q4_k` | +4.41% | 11.35 | +6.81% | 16 / 9 | 63 MB | 1.19 s |

`q4_k` is out: +4.4%, and the answers churn by 25 of 419. Among the rest
only the fp32-input arms read as the f32 tower, and of what `q8_0` costs,
two thirds is the rounding of its inputs to int8: the same weights on fp32
inputs are 0.21% better (t 2.21). The fp32-input arms were built with a
per-matrix param that kept a matmul's input in fp32 (`<name>.act_f32`, added
in 1979af3 and removed once no file shipped it; `PN_NO_I8=1` is not the same
arm, since it moves the text model to fp32 too). The fp32 path is the
dequantizing one, 4.4 times the int8 tower's time, and none of the cheaper partial arms is
distinguishable from plain `q8_0` (block 0 alone, t 1.08; blocks 0-2, t
1.74; every `fc2`, t 1.32). The rounding is spread across the tower rather
than concentrated where the activations are large: by vector error on six
images, the late blocks' values of 200 and more cost little, and block 0
and the `fc2`, `fc1` and `o` inputs most. So the tower ships `q8_0` on int8
inputs, on the decision rule's exception: 3.6-3.8 s an image faster on a Pi 5
than any arm that reads as f32, for 0.32% that the answers do not show (6
lost and 2 gained against fp32 input's 4 and 1). For scale, the text
model's own int8 rounding, which every file in the fleet accepts, measures
0.26% here (`PN_NO_I8` on the text, t 3.15). `q6_k` is 24 MB smaller,
costs more and is no faster. The ranking holds at 576 tokens on answers
sampled there: `q8_0` +0.31% (t 3.04), fp32 input +0.11% (t 1.41).

The text model is the larger cost. With the f32 tower, the shipped `q6_k`
text reads +1.04% against `f32` text after an image (t 6.46) and +0.90%
against `q8_0` (t 4.95), where on plain prose it was +0.31% against `q8_0`
(t 0.93): images find more in the K-quant than prose does, but the rung
stays well under the fleet's few percent and the text stays `q6_k`, which
also keeps a text-only conversation bit-identical to the file before the
tower was added.

The budget is the other number, the most image tokens a picture becomes.
Greedy answers against the questions' own ground truth, f32 tower (the
`q8_0` tower reads within four answers of it at every rung), and the time a
picture takes on pi5-8gb with the `q8_0` tower, encode plus prefill:

| budget | all | photo | scene text | OCR ladder | chart | doc | screen | lost / gained vs 256 | Pi 5 per image |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 63.0% | 75.0% | 30.8% | 50.0% | 86.1% | 69.8% | 55.4% | 85 / 10 | 0.49 s |
| 144 | 74.0% | 78.3% | 43.6% | 67.5% | 88.9% | 88.7% | 78.6% | 40 / 11 | 1.31 s |
| **256** (default) | **80.9%** | 81.7% | 56.4% | 85.0% | 93.1% | 90.6% | 85.7% | | **2.4 s** |
| 384 | 80.7% | 81.7% | 55.1% | 85.0% | 93.1% | 90.6% | 85.7% | 12 / 11 | 4.0 s |
| 576 | 82.6% | 81.7% | 65.4% | 85.0% | 93.1% | 90.6% | 85.7% | 9 / 16 | 7.0 s |
| 1024 | 82.1% | 81.7% | 62.8% | 85.0% | 93.1% | 90.6% | 85.7% | 12 / 17 | 16.2 s |

Under 256 everything loses, the OCR ladder first: at 144 a line of 9-11 px
text is shrunk past reading. Over it only the scene text moves, because it
is the only category whose pictures are bigger than 256 tokens to begin
with (576-1024; the photographs are 176-366 and the rendered ones fit
256 unresized). There 576 gains 13 answers and loses 6 of 78, a sign test
that does not reach p 0.05, for 2.9 times the wait, and 1024 reads no
better than 576. So the default is 256 and the flag is the user's:
`--image-tokens 576` when the picture is a photograph of something to be
read. The time per rung: encode 0.18 / 0.53 / 1.12 / 2.01 / 3.91 / 10.5 s
and prefill 0.31 / 0.78 / 1.31 / 2.01 / 3.07 / 5.7 s at 54 / 130 / 234 /
352 / 540 / 972 tokens (the f32 tower encodes 1.0 / 2.6 / 4.8 / 7.6 / 12.5
/ 25.8 s). 2026-10-14, Qwen3.5-0.8B.

**The 2B, 4B and 9B towers**, measured the next day the same way: the same
220 images and 419 questions, each model's own answers sampled at
temperature 1 from transformers with thinking off (the engine's default;
the 4B's and 9B's templates default to on), every arm holding the text at
that model's shipped quant and changing only the tower, and the time on
pi5-8gb as above (neon-dp, 4 threads, best of 3, the same 234-token
picture). The 2B's and 4B's towers have one shape, 24 blocks 1024 wide,
and not one set of weights: none of their 297 tensors is byte-identical,
the 295 of one shape differ by a median 1.2% relative rms, and the last
three blocks' MLPs and the merger's first matrix by 87-139% (the merger's
second, out to 2048 against 2560, has no shape in common). So each model
has its own ladder.

**Qwen3.5-2B.** The reference is transformers' float32 model, 43,241 answer
tokens, and the anchor holds as it did for the 0.8B: the file with f32 text
and an f32 tower reads +0.00% against transformers' own nll of them
(+0.00005 nats, t 2.19).

| tower | nll vs f32 tower | t | scene text | lost / gained | tower | Pi 5 encode |
|---|---|---|---|---|---|---|
| `f32` | | | | (87.8% right) | 1323 MB | 17.57 s |
| `q8_0`, every matmul on fp32 input | +0.24% | 3.85 | +0.36% | 3 / 2 | 359 MB | 17.67 s |
| **`q8_0`** (ships) | **+0.39%** | 4.85 | +0.87% | 4 / 3 | **359 MB** | **3.44 s** |
| `q6_k` | +0.91% | 5.20 | +1.53% | 2 / 3 | 280 MB | 4.06 s |
| `q4_k` | +3.46% | 10.56 | +5.82% | 10 / 8 | 195 MB | 3.76 s |

Here nothing but the f32 tower reads as the f32 tower. The same `q8_0`
weights on fp32 inputs still cost 0.24% (t 3.85): on the 2B most of what
`q8_0` costs is the weights' rounding, where on the 0.8B it was the
inputs', and the fp32-input path takes as long as the f32 tower. So the
cheapest arm that passes the rule is `f32` itself, and the tower ships
`q8_0` on the rule's exception, as the 0.8B's does: 14.1 s an image faster
on a Pi 5 and 964 MB smaller, for 0.39% that the answers do not show (4
lost and 3 gained of 419, where fp32 inputs lose 3 and gain 2). For scale,
the text: after an image the shipped `q6_k` text reads +0.26% against
`q8_0` text (t 1.86) and +0.42% against `f32` (t 3.89), both on the f32
tower, so the tower's rung costs what the text's own does. `q6_k` is worse
and slower, `q4_k` churns 18 answers. The picture's 236 tokens prefill in
2.87 s, so an image is 6.3 s on a Pi 5, encode and prefill.

**Qwen3.5-4B.** Its float32 is 18.6 GB, which fit the RTX 5090 that day,
so the reference is transformers' float32 again, 43,090 answer tokens. The
f32-text file it would take to anchor exactly is 17 GB, which did not fit
beside the other runs in the host's 30 GB, so the anchor is the next file
down, `q8_0` text with the f32 tower: +0.06% (t 1.74) against
transformers' nll, where the same pair on the 2B reads +0.17% (t 2.82) and
the exact one +0.00%.

| tower | nll vs f32 tower | t | scene text | lost / gained | tower | Pi 5 encode |
|---|---|---|---|---|---|---|
| `f32` | | | | (90.5% right) | 1331 MB | 17.14 s |
| `q8_0`, every matmul on fp32 input | +0.05% | 1.39 | +0.07% | 3 / 1 | 361 MB | 17.36 s |
| **`q8_0`** (ships) | **+0.09%** | 1.58 | +0.35% | 2 / 3 | **361 MB** | **3.49 s** |
| `q6_k` | +0.42% | 4.29 | +0.89% | 6 / 2 | 281 MB | 4.00 s |
| `q4_k` | +2.61% | 5.39 | +5.12% | 14 / 9 | 196 MB | 3.70 s |

The 4B's tower is the least sensitive of the four: `q8_0` on int8 inputs
reads as the f32 tower (+0.09%, t 1.58), so it ships on the rule itself,
the cheapest arm that passes; `q6_k` does not. Its text is the larger cost
by far: after an image the shipped `q4_k` text reads +2.19% against `q8_0`
text (t 8.93), on prose +2.33%, so a picture finds in the 4-bit text what
prose does and the text stays `q4_k`. An image is 10.6 s on a Pi 5, 3.49 s
encode and 7.09 s to prefill its 236 tokens.

**Qwen3.5-9B.** Its float32 is 38.6 GB, more than the card's 32 GB and the
host's 30, so its answers were sampled from transformers in bf16, the
checkpoint's own dtype, on the GPU: 43,338 tokens. The ladder is unchanged
by that - every arm is paired against the f32 tower on the same answers -
but the anchor is the weaker one: answers drawn from bf16 arithmetic and
not from the model in float32, scored by the `q8_0`-text file. It reads
+0.22% (t 3.94), where the same file against float32 answers reads +0.17%
on the 2B and +0.06% on the 4B, so it says the harness is the harness and
no more. The tower is 27 blocks 1152 wide with a 4304-wide MLP, none a
multiple of 256, so the K-quants are out and the 4-bit rung is `q4_1`:

| tower | nll vs f32 tower | t | scene text | lost / gained | tower | Pi 5 encode |
|---|---|---|---|---|---|---|
| `f32` | | | | (90.0% right) | 1824 MB | 25.88 s |
| `q8_0`, every matmul on fp32 input | +0.19% | 2.00 | +0.11% | 0 / 1 | 496 MB | 26.19 s |
| **`q8_0`** (ships) | **+0.36%** | 3.18 | +0.32% | 0 / 2 | **496 MB** | **5.80 s** |
| `q4_1` | +2.91% | 6.19 | +3.47% | 4 / 6 | 296 MB | 6.17 s |

The fp32-input arm sits on the line (t 1.997), and at the f32 tower's
time; `q8_0` on int8 inputs costs 0.36% and loses none of the 419 answers
the f32 tower gets right (it gains 2), for 20.1-20.4 s an image less and
1.3 GB less tower, so it ships on the exception, as the 0.8B's and 2B's
do. `q4_1` is +2.91% (t 6.19) and slower than `q8_0` on the Pi, so its 200
MB buy nothing. After an image the shipped `q4_k` text reads +3.60% against
`q8_0` text (t 10.33), where prose read +3.17% when `q4_k` was taken over
the 7.4 GB `q6_k`: the largest text cost of the four, a little over the
fleet's few percent as it already was, and left alone here, since the file
keeps its text tensors byte for byte. An image is 19.2 s on pi5-8gb, 5.80
s encode and 13.36 s to prefill its 236 tokens; the file is 6.25 GB, for
the 8 GB board only, as before.

**MiMo-V2.6-Distill-Qwen-9B** carries a tower of its own. Xiaomi's SFT
trained it (its card lists visual data among the 77B tokens): the shapes
are the 9B's, 5 of 333 tensors are byte-identical (norm weights), the
median relative rms difference is 0.2% and the attention outputs and the
merger differ by 7.7-9.2%. So it was measured, not assumed, and it does not
hold up: greedy, with its own tower at `q8_0`, it answers 78.8% of the 419
questions against the 9B's 90.5%, losing 58 the 9B gets right and gaining
9, most in text: scene text 52.6% against 75.6%, the OCR ladder 75.0%
against 92.5%. Some of that is format (14 of its answers are sentences
where one word was asked), but forgiving every answer that contains an
accepted one leaves 82.6% against 90.9%. And it is the model, not the
engine: transformers' own bf16 MiMo answers the same 78.8% (the 9B 90.7%).
So `qwen3.5-9b-mimo26.pnf` stays text-only, and a picture on the 8 GB
board is the 9B's to read.

No Qwen3.5 file keeps a matmul's input in fp32, so the engine no longer
offers it per matrix: on the 2B, 4B and 9B the arm that does buys back
0.04-0.17 points of `q8_0`'s cost at the f32 tower's time, and the 0.8B's
cheaper partial arms each read as plain `q8_0`. The budget stays 256 on all of them, the 0.8B's measurement,
not repeated on the larger towers; nor was the 576-token check on the scene
text. 2026-10-15, desktop for the answers, pi5-8gb for the times.

### Gemma 4's image encoder, measured on what it is for

Gemma 4's tower is 16 blocks 768 wide with a gated 3072-wide MLP, a learned
clamp either side of every linear in the chat models (none in EmbeddingGemma
2's), and a 3x3 pool at the end, so 280 image tokens are 2,520 patches
attending to one another: on a Pi 5 it is the dearest thing a picture
costs. It was measured the way Qwen3.5's towers were, on the same 220
images and 419 checkable questions: each model's own answers sampled at
temperature 1 from transformers, from the pixels the engine will see
(tests/visionsample.py `--pixels pinfer`), every arm holding the text at
the file's shipped quant and changing only the tower; time is pi5-8gb
(neon-dp, 4 threads, best of 3, a 960 x 672 picture at 280 tokens, 0x0
throughout).

**Gemma 4 E2B.** transformers' float32, 40,631 answer tokens, and the
anchor holds: the file with f32 text and an f32 tower reads +0.00% against
transformers' own nll of them (+0.00004 nats, t 1.34).

| tower | nll vs f32 tower | t | scene text | lost / gained | tower | Pi 5 encode |
|---|---|---|---|---|---|---|
| `f32` | | | | (75.4% right) | 632 MB | 23.17 s |
| **`q8_0`** (ships) | **+0.32%** | 3.49 | +1.04% | 4 / 4 | **183 MB** | **7.51 s** |
| `q6_k` | +0.66% | 6.70 | +1.62% | 4 / 9 | 146 MB | 8.21 s |
| `q4_k` | +3.14% | 9.38 | +6.62% | 8 / 5 | 107 MB | 7.91 s |

Only the f32 tower reads as itself, so the tower ships `q8_0` on the rule's
exception, as Qwen3.5's 0.8B, 2B and 9B towers do: 15.7 s an image faster
and 449 MB smaller, for 0.32% that the answers do not show (4 lost, 4
gained, 75.4% either way). `q6_k` costs twice as much and is slower; `q4_k`
is +3.1%. The arm that would keep `q8_0` weights on fp32 inputs is gone
with `act_f32` (Qwen3.5's ladders), and on Qwen's towers it cost the f32
tower's time. Each tower carries its position table in f32, cut to the
3,360 rows a side 1120 tokens can reach (20.6 MB; the checkpoint's 10,240
rows would be 63 MB), and the tower is held back from the read-ahead and
the warm like Qwen's, so a text-only chat never has it in memory.

The text is the larger cost here too: on the f32 tower, the shipped text
(`q6_k`, `w_gate` at `q4_k`) reads +2.74% against `f32` text after an image
(t 15.58) and +2.53% against `q8_0` text (t 14.90; `q8_0` text is +0.21%
against `f32`, t 5.29), where on its own chats it read +1.19%. A picture
finds about twice in the 4- and 6-bit text what conversation does, as it
did in Qwen3.5's 0.8B; the text is left as it
is, since the file keeps its text tensors byte for byte (the one exception
is the per-layer token table's row for the image token, now the pad's,
which is what transformers reads at an image position and no text reads). On
E2B that did not last: the text was chosen again on these answers a day
later ([below](#gemma-4-e2bs-text-chosen-again-after-a-picture)).

**Gemma 4 E4B** carries the same tower, byte for byte, and only the
projection to its 2560-wide text differs, so the question was whether a
wider text model reads the tower's rounding differently. Its float32 does
not fit the card beside the host's other work, so its answers were sampled
in bf16, the checkpoint's own dtype (41,179 tokens), as Qwen3.5-9B's were;
every arm is still paired against the f32 tower on the same answers. The
anchor is the weaker kind, the `q8_0`-text file with the f32 tower against
bf16 answers: +0.23% (t 6.51), where the 9B's read +0.22%.

| tower | nll vs f32 tower | t | scene text | lost / gained | tower | Pi 5 encode |
|---|---|---|---|---|---|---|
| `f32` | | | | (79.2% right) | 635 MB | |
| **`q8_0`** (ships) | **+0.13%** | 3.51 | +0.27% | 2 / 5 | **184 MB** | **7.38 s** |
| `q6_k` | +0.35% | 6.22 | +0.72% | 3 / 3 | 147 MB | |
| `q4_k` | +1.38% | 11.02 | +2.63% | 2 / 5 | 107 MB | |

E4B feels each rung about half as much as E2B does (40-53%), and in the
same order, so it ships the same `q8_0` tower on the same exception (the
times are E2B's within 0.1 s: the tower is the same work, and its
projection to 2560 rather than 1536 is 4 ms). A picture is 17.0 s on
pi5-8gb, 7.4 s to encode and 9.6 s to prefill 272 tokens, against E2B's
11.7 s; the file is 5307 MB, for the 8 GB board as before. After an image
the shipped text reads +1.50% against `q8_0` text (t 14.06), where its own
chats put the same pair at about +0.9% (+1.14% and +0.25% against `f32`):
the larger text loses less to a picture than E2B's, and keeps its tensors.

**The budget.** Gemma's resize scales every picture to the budget's area,
up as well as down, so unlike Qwen's every category moves with it. Greedy
answers against the questions' own ground truth with the `q8_0` tower, and
on pi5-8gb the time a 1024 x 1200 photograph takes, encode plus prefill:

| budget | all | photo | scene text | OCR ladder | chart | doc | screen | lost / gained vs 280 | Pi 5 per image |
|---|---|---|---|---|---|---|---|---|---|
| 70 | 64.4% | 59.2% | 39.7% | 77.5% | 76.4% | 92.5% | 58.9% | 60 / 14 | 2.1 s |
| 140 | 69.9% | 60.0% | 53.8% | 82.5% | 84.7% | 92.5% | 64.3% | 34 / 11 | 4.2 s |
| **280** (default) | **75.4%** | 68.3% | 56.4% | 95.0% | 88.9% | 86.8% | 75.0% | | **11.7 s** |
| 560 | 79.7% | 66.7% | 70.5% | 97.5% | 88.9% | 88.7% | 87.5% | 13 / 31 | 30.7 s |

Under 280 every category but the documents loses, and a sign test on 140's
34 lost and 11 gained is p < 0.001: a quicker default would answer worse,
not as well. Over it 560 is better too (31 gained, 13 lost, p ≈ 0.01), in
the scene text and the screens, for 2.6 times the wait: 30.7 s an image on
a Pi 5, most of it the encoder's attention, which grows as the square of
the patches. So the default is the checkpoint's 280 and 560 is the user's,
`--image-tokens 560` for a photograph of something to be read; the four
rungs are four of transformers' five (`max_soft_tokens`), and the file's
position table reaches the fifth, 1120. The time per rung: encode 0.94 /
2.18 / 7.10 / 21.5 s and prefill 1.13 / 1.97 / 4.57 / 9.14 s at 63 / 120 /
270 / 525 tokens; the 4 GB bench board (syl-demo, the shipped file, 0x0
throughout) gives 4.15 / 11.66 / 30.1 s at 140 / 280 / 560, and the file's
text runs there as it did, 7.2 tok/s decode after the picture. The paired nll of the 280-token answers says the same
order more loudly (+20.1% at 140, +37.6% at 70) but cannot rank 560, which
it also charges (+16.2%): those answers describe what 280 tokens showed,
and any other picture of the scene scores worse on them, so across budgets
only the ground truth is a fair judge.

**EmbeddingGemma 2** reads the same tower without the clamps, and its
output is a vector, so it was measured as its text was: against its own f32
tower. Every picture of the set through each build (tests/visionembed.py
`ladder`), the cosine of its vector to the f32 tower's, and text-to-picture
retrieval with the card's query prompt: the 330 COCO captions of the 66
photographs and the 40 OCR pictures' lines, each against all 220 pictures,
by how often the top picture is the f32 tower's and how often it is the
right one. The text tower is the shipped `q8_0` + `q6_k` in every row.

| tower | least cosine | mean cosine | top-1 as f32 | recall@1 | recall@5 | tower | Pi 5 encode |
|---|---|---|---|---|---|---|---|
| `f32` | | | | 93.5% | 100.0% | 629 MB | 23.06 s |
| **`q8_0`** (ships) | **0.99815** | 0.99982 | 369 / 370 | 93.8% | 100.0% | **182 MB** | **7.17 s** |
| `q6_k` | 0.99755 | 0.99962 | 368 / 370 | 93.5% | 99.7% | 146 MB | 7.87 s |
| `q4_k` | 0.98286 | 0.99694 | 365 / 370 | 93.5% | 100.0% | 106 MB | 7.60 s |

`q8_0` changes one query's top picture in 370 and no recall, and it is the
fastest; the smaller rungs move more and are slower on the Pi, so they buy
only bytes. The tower ships `q8_0`, 15.9 s a picture faster than f32, and
the file grows from 266 to 449 MB; its text tensors are byte-identical, so a
text vector is the same bits as before.

Where the encoder's time goes, at 280 tokens on pi5-8gb (the stack timed by
phase, warm): q, k and v 0.56 s, the attention 4.22 s, the output
projection and the MLP 2.52 s, of 7.37 s. The attention is 29% of the
multiply-adds (156 of 536 G) and 57% of the time, at 37 GMAC/s against the
matmuls' 124; at 140 tokens it is 38% of the time and at 70, 26%. That is
the encoder's attention kernel, the same path Qwen3.5's towers run at
36 GMAC/s (`backend/neon-dp/CLIMB.md` v1-v4), and the next lead there is
the place a Gemma picture would get faster.

### Gemma 4 E2B's text, chosen again after a picture

E2B's text was chosen on chats ([above](#gemma-4-e2b-measured-on-what-it-is-for)),
before the file read pictures. Once it did, that file read +3.07% against
an all-`f32` file on the 220 pictures' sampled answers (t 14.4), where it
had read +1.19% on chats, and it met transformers only at visioncheck
limits looser than Qwen's. So the text was measured again on what the file
is now for. Every build below carries the `q8_0` tower and is measured
four ways:

- **after a picture:** paired nll against the `f32` text and tower on the
  same 40,631 answer tokens, t over the 220 images;
- **on chats:** paired nll over the eight chats as before, t over the
  chats (df 7);
- **right:** greedy answers to the 419 questions at 280 tokens, scored
  against their ground truth;
- **on pi5-8gb:** decode by `bench --no-warm --draft 0 -c 2048`, best of 3
  after a discarded run, and a 960 x 672 picture at 280 tokens, encode
  plus prefill, best of 3, 0x0 throughout.

In the table, "lost / gained" counts answers against the file shipped
until now, with the sign test's p, and "as fp32" counts the answers that
match transformers' fp32 word for word. Each file includes the 183 MB tower.

| text | after a picture | t | chats | right | lost / gained (p) | as fp32 | file | streamed | decode | picture |
|---|---|---|---|---|---|---|---|---|---|---|
| transformers fp32 | | | | 76.4% | 11 / 7 (0.48) | 419 | | | | |
| `q8_0` | +0.50% | 6.37 | +0.33% | 75.9% | 8 / 10 (0.82) | 401 | 5112 MB | 2423 MB | 5.3 tok/s | 11.1 s |
| `q8_0`, table `q4_k` | +1.28% | 10.08 | +0.50% | 75.2% | 7 / 6 (1.00) | 396 | 3937 MB | 2423 MB | 5.3 tok/s | 11.1 s |
| `q6_k`, table `q8_0` | +1.30% | 10.68 | +0.83% | 76.6% | 5 / 10 (0.30) | 399 | 4559 MB | 1871 MB | 6.8 tok/s | 12.1 s |
| **`q6_k`, table `q4_k`** (ships) | **+1.94%** | 11.93 | **+0.92%** | 74.7% | 9 / 6 (0.61) | 393 | **3385 MB** | **1871 MB** | 6.8 tok/s ¹ | 12.1 s ¹ |
| `q6_k` but `w_gate` at `q4_k`, table `q8_0` | +2.43% | 14.35 | +1.04% | 76.8% | 2 / 8 (0.11) | 385 | 4426 MB | 1737 MB | 7.2 tok/s ¹ | 12.0 s ¹ |
| `q6_k` but `w_gate` at `q4_k`, table `q4_k` (until now) | +3.07% | 14.39 | +1.19% | 75.4% | | 382 | 3251 MB | 1737 MB | 7.2 tok/s | 12.0 s |

¹ These rows were not timed on pi5-8gb. Each streams the same bytes as
the row whose time it carries, and only the table it never streams
differs. The shipping row was timed on syl-demo (below).

The answers cannot rank these files. Every build lands within 2.1 points
of transformers' own fp32 (76.4%), and no sign test against the old file
goes under p 0.11: 419 questions resolve about three points.

The nll can rank them, and it puts the old file's cost after a picture
in two places that chats had priced nearly free:

- **`w_gate` at `q4_k`** costs 1.10% after a picture (t 10.7; 1.11% beside
  a `q8_0` table, t 10.4). Chats charged it 0.26% (t 0.64), which was the
  reason it went to `q4_k`.
- **The `q4_k` token table** costs 0.63% after a picture on the `q6_k` body
  (t 7.9) and 0.78% on `q8_0` (t 8.6). Chats charged it 0.17%.

The photographs and the scenes carry the cost, about +4% each on the old
file. OCR, documents and charts move by 0.1% or less. Two other causes
were ruled out:

- **Not the int8 activations.** The old file with fp32 activations
  (`PN_NO_I8`) is only 0.41% better (t 5.1), still +2.65%.
- **Not the image path.** The `f32` file stays within 0.015 nats of
  transformers after a picture.

**The decision.** `w_gate` goes back to `q6_k`. That costs 134 MB of file
and 134 MB a token: decode goes from 7.2 to 6.8 tok/s on pi5-8gb (−6%),
and a picture takes as long as it did. It buys 1.13 points after a
picture (3.07% → 1.94%) and 0.27 points on chats (1.19% → 0.92%).

The table stays `q4_k`, for the reason it did before. At `q8_0` it would
buy another 0.63 points after a picture at no decode cost, but the
download would be 1.17 GB larger, and the reader this is built for may be
on a metered line.

`q8_0` text throughout comes closest, at +0.50%. It is the only build
inside Qwen's visioncheck limits, and it makes a picture faster, because
a `q8_0` matmul computes faster than a K-quant one (72.7 against 58.5 tok/s
prefill). But it reads 686 MB more a token: 5.3 tok/s decode, 26% under
the old file, for a 5.1 GB download.

**On syl-demo**, the 4 GB board, the shipping file reads 60.8 / 6.7 / 7.2 tok/s (prefill, decode,
two-stage) at a 2.02 GB peak RSS with no major faults after the first run,
and a picture in 7.38 + 4.64 s, against
the old file's 61.2 / 7.2 / 7.8 tok/s and 7.37 + 4.51 s. `q8_0` text fits
there too: 67.8 / 5.3 / 5.8 tok/s at a 2.56 GB peak, with no major faults
after the first run.

**visioncheck** against transformers on its six cases:

- the shipping file: 0.27–0.52 nats and 8.7–15.7% of clear positions,
  nearly all at the image's own tokens (0.05–0.11 and 1 flip in 91 after
  the image);
- the old file: 0.32–0.72 and 9.1–20.8%.

E2B's limit is now 0.65 and 20% (tests/visioncheck.py). A picture's rows
put in the wrong place read 4.1–4.5 nats and 68–76%, six and three times
that. `q8_0` text passes Qwen's own 0.5
and 15%.

**Gemma 4 E4B keeps its text.** After a picture its file reads +1.50%
against `q8_0` text (t 14.06), where the old E2B file read +2.53%. Its
recipe already holds `w_gate` at `q6_k`; there it is `w_up` that goes to
`q4_k`. Whether `w_up` costs E4B more after a picture than in a chat has
not been measured.

2026-10-17: the desktop for the answers and the nll, pi5-8gb and
syl-demo for the times.

### LFM2.5-VL, measured on what it is for

Liquid AI publishes three LFM2.5-VL checkpoints. Each converts with its
tower into one file: `lfm2` with a `v.*` run, read by arch/lfm2_vision.c.

| checkpoint | created | text half | tower | resize |
|---|---|---|---|---|
| LFM2.5-VL-450M | 2026-04-08 | LFM2.5-350M's shape | SigLIP2 NaFlex base, 86M: 12 blocks of 768 | bilinear |
| LFM2.5-VL-1.6B | 2026-01-05 | LFM2.5-1.2B's shape | SigLIP2 NaFlex so400m: 27 blocks of 1152 | bilinear |
| LFM2.5-VL-3B | 2026-08-11 | LFM2.5-2.6B's shape | so400m, with its own weights | bicubic |

**They are not the text files with a tower added.** Each text half has the
shape of LFM2.5-350M, 1.2B or 2.6B, but not its weights. Matrix by matrix,
the cosine between the flattened bf16 weights:

| VL text half, against | cosine | base against instruct, for scale |
|---|---|---|
| 450M: LFM2.5-350M, and 350M-Base | 0.80–0.93, at about twice the norm | 0.97–0.99 |
| 1.6B: 1.2B-Instruct, and 1.2B-Base | 0.90–0.98 | 0.97–0.99 |
| 3B: LFM2.5-2.6B, and 2.6B-Base | 0.74–0.96 (token table 0.77) | 0.90–0.97 |

The VL training moved the weights further than instruct tuning moves a base
model. The text files ship Liquid's QAD-Q4_0 GGUFs, and no VL repository
has a QAD-Q4_0 (its GGUFs are a plain Q4_0, Q8_0 and F16). So each VL
file's text is quantized here from bf16, at the type its own measurement
chose. The 1.6B's and 3B's towers are related (median relative difference
4.6%) but their projectors are not, so each file carries its own tower.
The tokenizers keep the text models' ids and add `<image>`,
`<|image_start|>`, `<|image_end|>`, `<|img_thumbnail|>` and a 10 x 10 raster
of `<|img_row_R_col_C|>` markers. The 3B's tokenizer.json writes LFM2's
pre-tokenizer rule in a second spelling; `tests/tokcheck.py --fuzz 3000`
finds 0 mismatches on all three.

**The picture.** transformers' Lfm2VlImageProcessor does the following:

1. It resizes the picture to a grid of 32-pixel cells under 256 image tokens
   (`smart_resize`, with no aspect limit).
2. It cuts the picture into 16 x 16 patches.
3. The tower adds a learned 16 x 16 position table, resampled to the patch
   grid.
4. After the blocks come SigLIP's post-layernorm, a 2 x 2 pixel-unshuffle
   and a two-layer GELU projector, which gives one row per 2 x 2 group.

That is Qwen3.5's tower without the rotary embedding, so the two share
their ends (core/vision.h).

A picture whose rounded area is more than twice a crop's is tiled instead.
It becomes 2 to 10 tiles of 512 x 512, in the grid nearest its aspect.
Each tile is 256 tokens after its row-column marker. After the tiles come
`<|img_thumbnail|>` and the whole picture as one crop.

The engine reaches the tiles through the budget. `--image-tokens N` allows
N/256 − 1 tiles, so a budget under 768 never tiles, and 2816 is the
checkpoint's own processor. Everything between `<|image_start|>` and
`<|image_end|>` is one run of rows, and that run carries the markers' own
token-table rows. So the text half and core/forward.c are unchanged.

**The checks** (`tests/visionenc.py`):

- The reference matches transformers' Siglip2VisionModel and
  Lfm2VlMultiModalProjector within 1.4e-6 to 2.2e-5 relative, on every
  crop of three pictures, a 3 x 2-tiled 1600 x 1200 among them, on all
  three checkpoints.
- The pixels are 0.1–0.7% of values one level off torchvision's. Its uint8
  resize rounds Pillow's filter differently.
- The engine's f32 tower is within 5.9e-5 to 3.1e-4 of the reference with
  its roundings, and the patches and the digest are exact.
- Against transformers' own nll of each model's sampled answers, the f32
  file reads +0.000%, +0.001% and −0.001% (t −0.24, 0.82 and −1.13).
- The 450M's f32 file gives transformers' fp32 answer, word for word, on
  all 419 questions.

**The method** is the one Gemma 4 and Qwen3.5 were measured with:

- **The answers:** transformers' fp32 model answered each of
  tests/visionset.py's 220 images once at temperature 1, from the pixels
  the engine sees at 256 tokens. That is 28,132, 23,596 and 23,702 answer
  tokens (450M, 1.6B and 3B). Every build scores those ids teacher-forced.
- **The statistic:** paired nll, with t over the images.
- **The tower rows** hold the text at f32 and change only the tower.
- **The text rows** hold the tower at `q8_0` and change only the text,
  against f32 text on the same tower.
- **Prose:** eight 2048-token slices of WikiText-2 (`pinfer ppl
  --dump-nll`), the mean of the slices' changes, t over the slices (df 7).
- **Right:** greedy answers to the 419 checkable questions.
- **Lost / gained:** questions this build gets wrong and the baseline gets
  right, and the reverse, with the sign test's p. The baseline is the f32
  text for text rows and transformers' fp32 for tower rows.
- **Times:** pi5c (the 4 GB Pi 5, neon-dp, 4 threads, performance
  governor, 0x0 throughout). The picture is a 1024 x 768 photograph at 234
  tokens. Each figure is the median of three `pinfer bench --image
  --no-warm --draft 0 -c 2048` runs after a cold, discarded one.

**The towers:**

| model | tower | nll vs f32 tower | t | scene text | lost / gained | tower | Pi 5 encode |
|---|---|---|---|---|---|---|---|
| 450M | `f32` | | | | (80.0% right) | 377 MB | |
| | **`q8_0`** (ships) | **+0.06%** | 1.72 | +0.11% | 3 / 2 | **101 MB** | **1.07 s** |
| | `q6_k` | +0.23% | 4.16 | +0.44% | 1 / 4 | 78 MB | 1.20 s |
| | `q4_k` | +5.47% | 8.45 | +7.04% | 17 / 6 (0.03) | 54 MB | |
| 1.6B | `f32` | | | | (85.4%, transformers) | 1709 MB | |
| | **`q8_0`** (ships) | **+0.15%** | 3.82 | +0.41% | 6 / 1 (0.13) | **458 MB** | **5.52 s** |
| | `q4_1` ¹ | +3.55% | 9.41 | +5.50% | | 269 MB | 5.80 s |
| 3B | `f32` | | | | (85.2%, transformers) | 1709 MB | |
| | **`q8_0`** (ships) | **+0.03%** | 0.73 | +0.07% | 1 / 2 | **458 MB** | **5.52 s** |
| | `q4_1` ¹ | +1.37% | 3.86 | +2.11% | | 269 MB | 5.80 s |

¹ so400m is 1152 wide, and a K-quant row needs whole 256-weight
super-blocks. So `--vision-type q4_k` falls back to `q4_1` there, and
`q6_k` falls back to `q8_0`, which leaves no `q6_k` rung to measure. The
`q4_1` time is a 1.6B build's; the 3B's tower is the same shape.

**All three towers ship `q8_0`.** On the 450M and the 3B it reads as the
f32 tower (t 1.72 and 0.73), and on the 1.6B it costs 0.15%. Each smaller
rung is slower to encode on the Pi and saves only bytes:

- the 450M's `q6_k`: +0.23%, for 23 MB, 0.13 s slower;
- the 3B's `q4_1`: +1.37%, for 189 MB, 0.27 s slower.

That is the trade Gemma 4 E4B turned down at +1.38%. The 1.6B's and 3B's
f32-tower and `q4_1` files were not run greedily, to save the time, so
their `q8_0` rows count against transformers' fp32 and include the
engine's f32 text.

**The text:**

| model | text | after a picture | t | prose | t | right | lost / gained | text | Pi 5 decode | to the first token |
|---|---|---|---|---|---|---|---|---|---|---|
| 450M | `f32` | | | | | 79.7% | | | | |
| | `q8_0` | +0.01% | 0.29 | −0.66% | −3.21 | | | 378 MB | 32.8 tok/s | 1.6 s |
| | `q6_k` | −0.02% | −0.15 | −2.79% | −3.16 | 80.0% | 1 / 2 | 293 MB | 39.8 tok/s | 1.7 s |
| | **`q4_k`** (ships) | **+1.60%** | 7.10 | −4.36% | −2.82 | 79.7% | 2 / 2 | **239 MB** | **47.3 tok/s** | **1.6 s** |
| | `q8_0`, fp32 activations: the null | −0.09% | −3.01 | +1.15% | 4.45 | | | | | |
| 1.6B | `f32` | | | | | 84.2% | | | | |
| | `q8_0` | +0.03% | 1.09 | +0.13% | 2.94 | | | 1245 MB | 10.5 tok/s | 7.1 s |
| | `q6_k` | −0.03% | −0.57 | +0.44% | 2.86 | 84.5% | 0 / 1 | 962 MB | 13.6 tok/s | 7.5 s |
| | **`q4_k`** (ships) | **+1.27%** | 6.62 | +1.38% | 5.14 | 84.0% | 4 / 3 | **766 MB** | **16.6 tok/s** | **7.4 s** |
| 3B | `f32` | | | | | 85.4% | | | | |
| | `q8_0` | +0.04% | 2.87 | +0.07% | 2.38 | | | 2872 MB | 4.5 tok/s | 9.6 s |
| | `q6_k` | +0.01% | 0.41 | +0.23% | 2.97 | 85.2% | 3 / 2 | 2218 MB | 5.9 tok/s | 10.5 s |
| | **`q4_k`** (ships) | **+0.74%** | 7.38 | +1.36% | 5.69 | 85.0% | 4 / 2 (0.69) | **1763 MB** | **7.5 tok/s** | **10.2 s** |

`q4_k` means `--type q4_k`: `wv` and `w_down` at `q6_k` and the tied head
at `q6_k`, scale search only. `pinfer-tools imatrix` has no reference
forward for `lfm2`, so there is no importance matrix.

**All three texts ship `q4_k`**, by the rule (the smallest rung under
about 3%). A picture's answers cost 1.60%, 1.27% and 0.74%. No sign test
moves: right is within 0.4 points of the f32 text on every model, and
within 1.4 points of transformers' fp32 (80.0%, 85.4%, 85.2%). The rung
pays in decode, 44%, 58% and 67% faster than `q8_0`, and in download.
`q6_k` reads as f32 after a picture on all three, if a file of that size
were wanted.

The prose column cannot rank the 450M. Its `q4_k` reads 4.4% *better*
than f32 on WikiText, and the null, the same `q8_0` weights on fp32
activations, reads 1.15% worse than int8 ones. This instruction-tuned
model's prose perplexity moves with any noise, as Gemma 4 E2B's did. On
the 1.6B and 3B, prose and pictures agree within a point.

**The budget.** The default is 256 tokens, the checkpoint's
`max_image_tokens`: one crop that never tiles. `--image-tokens 2816` is
the checkpoint's own processor, which tiles. Transformers' fp32 greedy
answers on the same 419 questions, from pinfer's pixels at each budget:

| model | 256: right | scene text | 2816: right | scene text | lost / gained (p) | Pi 5, a 1024 x 768 picture: 256 | 2816 (6 tiles + thumbnail, 1777 tokens) |
|---|---|---|---|---|---|---|---|
| 450M | 80.0% | 51.3% | 82.1% | 62.8% | 2 / 11 (0.022) | 1.6 s | 12.7 s (8.3 encode + 4.4 prefill) |
| 1.6B | 85.4% | 71.8% | 87.1% | 80.8% | 4 / 11 (0.12) | 7.4 s | 58.1 s (43.7 + 14.4) |
| 3B | 85.2% | 75.6% | 86.9% | 84.6% | 2 / 9 (0.065) | 10.2 s | 78.0 s (43.7 + 34.4) |

Only the scenes tile. The set's photographs (COCO, 640 x 480) are under
the threshold, and the OCR ladder, charts, documents and screens score
the same at either budget. So tiling is a gain for text in large photos,
9 to 11 points of scene text, and only there. That gain costs 8 to 10
times the wait, and every 4:3 photograph over about 840 x 630 tiles
3 x 2 as this one does, a phone's 4032 x 3024 included. So
the default stays 256, and 2816 is for the user who knows the picture
holds something to read, which is the decision `--image-tokens` was made
for. Any budget between them allows N/256 − 1 tiles. The budgets in
between were not measured.

**Where a picture's time goes** on the Pi 5 (`PN_POOL_STATS=1`, warm):

- **The 1.6B and 3B:** the encoder's attention is 3.76 s of the 5.5 s
  encode (68%), though it is 12% of the multiply-adds (54.5 of 440 GMAC),
  so it runs at about 14.5 GMAC/s.
- **The 450M:** the encoder's attention is 0.70 of 1.07 s (65%), for 17%
  of the multiply-adds, at about 23 GMAC/s.

The matmuls run near the int8 dot's ceiling. The attention is the shared
encoder path that Gemma 4's and Qwen3.5's towers run too
([above](#gemma-4s-image-encoder-measured-on-what-it-is-for)), and it is
the lead for a faster picture here. The so400m rate is the slower one, and
its head width of 72 (1152 / 16) is the first thing to look at there.
On the desktop (Ryzen 9 9950X, avx2, 16 threads), the same picture takes
85 / 295 / 296 ms to encode and 0.1 / 0.4 / 0.5 s to the first token,
and decode is 285 / 90 / 38 tok/s (tree `048bcf1`, 2026-10-28, `bench
--image`, the median of six). On 2026-10-18 (tree `5de6499`) the encodes
were 106 / 611 / 589 ms, and that tree, rebuilt and run beside the new
one, still reads 111 / 607 / 607. Two changes make the difference, each
timed against its parent tree, and the trees timed between them move
nothing. `e656a44`, the encoder's attention at every shipped head width
(the lead above), took the 1.6B and 3B from 606 and 599 ms to 380 and
381, and the 450M, whose heads are 64 wide, from 109 to 101. `03ce8f9`
and `f821b55`, the avx512vnni object's sixteen-row panel, took the three
from 105 / 373 / 367 to 83 / 295 / 297 ms, and the 250-token turn that
carries the picture from 150 to 103 ms on the 1.6B.

The int8 path is held to the kernels' bits (`tests/kcheck`). The tower
around them is not: its LayerNorms, softmax and GELU round in fp32, and
the int8 activations amplify the difference over the blocks. The 450M's
`q8_0` tower on the desktop and on pi5c agrees exactly through the patch
embedding, then differs by 1.1e-4 after block 0 and 2.8% at the merger.
Qwen3.5-0.8B's tower on the same picture differs by 2.3e-4 and 4.2%. The
same is true of text logits, which differ across the two backends by up
to 1.07 on the 450M and 0.94 on the shipped LFM2.5-350M, with the same
argmax. The nll above is what that difference costs.

2026-10-18: the desktop for the answers, the nll and the desktop times,
pi5c for the Pi times.

### North-Micro-Vision, measured on what it is for

Cohere Labs' North-Micro-Vision-Instruct (created 2026-08-10, Apache 2.0)
is a 2.4B chat model that reads pictures: a 2B text model on Cohere's
Command A+ block under a 400M tower trained from SigLIP 2 so400m. It
converts with its tower into one file, `cohere` with a `v.*` run.
arch/cohere.c is the text block. The tower is Qwen3.5's
(arch/qwen35_vision.c) with Qwen3-VL's DeepStack added.

**The text block** was read off transformers 5.16.0's CohereCompass code
and checked against it:

- **One LayerNorm a layer**, with a weight and no bias (eps 1e-5). The
  attention and the SwiGLU MLP (6144 wide) both read it, and both are
  added back at once: `x + attn(ln x) + mlp(ln x)`. So the five matmuls
  that read the norm (q, k, v, gate, up) share one int8 copy of it, where
  a llama block quantizes twice.
- **Attention:** 16 query heads and 8 KV heads, 128 wide.
- **Layers** repeat [sliding, sliding, sliding, full]. A sliding layer
  looks back 4096 positions and rotates its whole head at θ 50000. A full
  layer has no positional encoding at all.
- **The head** is the embedding: 255033 rows used of 262144. The other
  7111 are padding that no token id reaches, and they are dropped as
  Qwen3.5's are. In transformers fp32 they hold 1.0e-5 of the softmax on
  average over 16384 positions of WikiText (0.97% at the worst one).
  `logit_scale` 0.25 is folded into the final norm's weight, exactly,
  since it is a power of two.

**An image token has three positions**: time, row and column. The sliding
layers deal them over their 64 frequencies as Qwen3-VL does, interleaved,
24, 20 and 20 (`mrope_interleaved: true`). That is Qwen3.5's layout, which
core/model.c already had. A text token's three positions are equal, so for
text it is the plain rotary.

**The version of transformers matters.** The card pins 5.16.0. In 5.17.0
the same class "prerotates on the hw dim": it ignores
`mrope_interleaved` and turns each lane at a reordered frequency, text
included. The checkpoint was not trained that way. Every release from
5.17.0 to 5.20.2 does it; transformers' main went back to 5.16.0's
rotary on 2026-10-20
([#49715](https://github.com/huggingface/transformers/pull/49715)). The
same inputs in fp32:

| | transformers 5.16.0 | 5.17.0 |
|---|---|---|
| eight 2048-token WikiText-2 slices | 2.760 nats a token | 3.397 (+0.637, t 18.98 over the slices) |
| the 419 questions, greedy, 256 image tokens | 80.4% right | 69.7% (53 lost, 8 gained) |
| a box for each of four photographs, the grounding below | each on its object | numbers repeated to the token limit: `[163, 220, 362, 362, 362, 526, 526, …` |

The tower is the same in both, to the bit. The engine follows 5.16.0. The
scripts that measure it run 5.17.0 with 5.16.0's rotary put back
(`pinfer_tools.ref_cohere.use_516_rotary`), which reads the eight slices
as the real 5.16.0 does, the same means to four decimals and no token
further apart than 5.8e-4, and answers the 419 questions as it does, every
one.

**DeepStack.** Three more mergers read the patches after blocks 8, 16 and
24 of the tower's 27. Each is a LayerNorm over the merged 4608-wide row,
then fc1 (4608), GELU and fc2 (2048), and makes one more set of rows per
picture. The text model adds set k to a picture's columns of the residual
after its layer k, for k = 0, 1, 2. The engine keeps the sets with the
picture and adds them by slot (core/forward.c, `image_deep`), so a chunk
that cuts a picture finds its own columns' rows. The sets carry weight,
and the check sees them. With the sets zeroed in the rows the engine
reads, its log-probabilities after the picture are 1.07–5.58 off
transformers', and 5 of the 6 greedy answers change. With each set added
one layer late they are 0.93–5.66 off, and 4 of 6 change.

**The tower** has Qwen3.5-9B's shape: 27 blocks 1152 wide, 16 heads, an
MLP of 4304 padded with zeros to 4320, gelu-tanh, a learned 48 x 48
position table resampled to the grid plus a 2D rotation, and a 2 x 2
merge into the text width. The processor is Qwen2-VL's (32-pixel cells,
bicubic, mean and std 0.5, at least 64 tokens), so the pixels take the
path Qwen3.5's do.

**The tokenizer** is a byte-level BPE with a pre-tokenizer of its own
(core/tokenizer.c, Cohere's):

- A Split, `\d{1,3}(?=(?:\d{3})*\b)`, cuts a number into threes from its
  end: "1234567" is "1" "234" "567". It cuts only a number that ends at a
  word boundary, and that boundary is onig's `\w`, which is wider than the
  letters and digits.
- Then o200k_base's cased alternation: "camelCase" is "camel" "Case", and
  "HTTPServer" is one piece.

That needs each codepoint's full general category (Lu, Ll, Lt and so on),
not only its major class, so core/unicode.h now carries it
(tools/gen_unicode.py). The case-insensitive flavors (Llama 3, Qwen3.5,
LFM2.5, K2, Qwen3) needed one fold more than ASCII's: under `(?i)`,
U+017F (ſ) folds to "s", so "don'ſx" is "don" "'ſ" "x", and every one of
them now reads it so. `tests/tokcheck.py --fuzz 2000` covers all of it:
3527 strings and 12 malformed ones with 0 mismatches, and whole files
(code, this README, the card, prose) token for token. On the desktop it
reads 27.8 MB of text a second, against 22.4 for Qwen3.5's flavor and
32.0 for Llama 3's (`pinfer tokenize --raw` on WikiText-2's test set, the
whole of it against its first half, best of five each). The whole
1.29 MB set, 277k tokens, is 54 ms of `pinfer tokenize`, the file's
opening included.

**The template** (`cohere`) opens with `<BOS_TOKEN>`. Each turn is
`<|START_OF_TURN_TOKEN|>`, a role token, the content and
`<|END_OF_TURN_TOKEN|>`, with nothing between turns. A role the Jinja does
not know is skipped, as the Jinja skips it, and so a tool result would
vanish from the prompt: this family takes no tools, and a request with
`tools` is a 400 that names the template. `template-check`: 16 of 16
cases. A raw prompt (`ppl`, `--raw`, `/v1/completions`) gets
`<BOS_TOKEN>` too, the config's bos, as every other family's raw prompt
gets its own. In transformers fp32 it helps where a raw prompt mostly is,
at the start: over the first 128 tokens of 16 WikiText passages it is
−0.212 nats a token (t −4.44). Further in it costs a little: over the
eight whole slices it is +0.027 from position 128 to 512 and +0.054 after
(t 4.96), +0.034 in all (t 2.39).

Sampling comes from the card: temperature 0.7, top_p 0.8 and top_k 20,
its transformers example and its `generation_config.json`, with its vLLM
section's presence penalty of 1.5 and min_p 0. It does not reason, so
there is no `--think` set and no budget.

**The checks:**

- **The reference.** tools/pinfer_tools/ref_cohere.py (float64) on the f32
  file against the same reference on the checkpoint: the logits within
  9.5e-7, the f32 save's rounding. So the fold and the dropped rows are
  exact.
- **The engine against the reference:** the f32 file's logits within
  3.19e-3 and its log-probabilities within 4.20e-3, with the same top
  token at all 18 positions.
- **The engine against transformers' fp32** over 5199 tokens of WikiText:
  nll within 4.2e-4 a token on average and 9.7e-3 at worst. Past position
  4095, where the window first drops a position, the figures are 3.9e-4
  and 8.8e-3.
- **The tower** (`tests/visionenc.py`). The reference matches transformers'
  CohereCompassVisionModel within 9.6e-6 relative, DeepStack's rows
  included. On fp32 activations (`PN_NO_I8=1`) the engine's tower matches
  the reference on the same weights, the f32 file's or the shipped
  `q8_0`, with the patches exact, the last block within 6.7e-5, the
  DeepStack sets within 1.24e-4 and the merged rows within 1.6e-4
  (|d|/|x| over three pictures).
- **Whole turns** (`tests/visioncheck.py`, six cases, one with two
  pictures): log-probabilities within 0.0011–0.0064 after the picture and
  0.0016–0.0049 at its pads, with the same greedy answer. Eight malformed
  dumps are refused.
- **The server** (`tests/visionserve.py`). The template replays an answer
  as it was generated, so a follow-up keeps the answer's K and V from the
  prefix cache, 199 of its 211 tokens. It answers as a fresh server does:
  on the f32 file to the last place, and on the `q4_k` file within 0.081
  of its log-probabilities, because the decode kernels wrote that K and V
  where a fresh server's prefill writes them.
- **The anchor.** On transformers' own answers (below), the f32 file reads
  +0.000% against transformers' nll of them (t 0.67): 2.0e-4 a token on
  average and 7.4e-3 at worst, over 23,091 tokens. With the `q8_0`
  tower, the f32 text gives transformers' fp32 answer word for word on
  413 of the 419 questions, and the six that differ are scored the same,
  0 lost and 0 gained.

**The method** is LFM2.5-VL's
([above](#lfm25-vl-measured-on-what-it-is-for)): transformers' fp32
answers to the 220 images at temperature 1, from the engine's pixels at
256 tokens, 23,091 answer tokens; paired nll with t over the images; the
tower rows hold the text at f32 and the text rows hold the tower at
`q8_0`; prose is the eight WikiText-2 slices; right is greedy over the 419
questions, lost and gained against the f32 text for text rows and against
transformers' fp32 for tower rows. The times are the desktop's (Ryzen 9
9950X, avx2, 16 threads, a quiet box): the median of three `pinfer bench
--image --no-warm --draft 0 -c 2048` runs after a discarded one, the
1024 x 768 photograph at 234 tokens, and the encode the best of three
`tests/visenc` runs.

**The tower:**

| tower | nll vs f32 tower | t | scene text | lost / gained | tower | desktop encode |
|---|---|---|---|---|---|---|
| `f32` | | | | (80.4% right, transformers) | 2155 MB | 1334 ms |
| **`q8_0`** (ships) | **−0.02%** | −0.65 | +0.09% | 0 / 0 | **584 MB** | **309 ms** |
| `q6_k` ¹ | −0.06% | −1.24 | +0.01% | | 554 MB | 315 ms |
| `q4_k` ¹ | +4.33% | 5.00 | +4.36% | | 340 MB | 297 ms |

¹ The tower is 1152 wide, and a K-quant row needs whole 256-weight
super-blocks. So `--vision-type q4_k` keeps `q4_k` only where a row is a
multiple of 256, in the patch embedding (768) and the four mergers
(4608), and falls back to `q4_1` in the blocks; `q6_k` falls back to
`q8_0` there. The `q6_k` rung is the `q8_0` tower with its mergers at
`q6_k`. The f32-tower, `q6_k` and `q4_k` files were not run greedily, to
save the time, so the `q8_0` row counts against transformers' fp32 and
includes the engine's f32 text.

**The tower ships `q8_0`.** It reads as the f32 tower (−0.02%, t −0.65)
in 584 MB against 2155, and encodes the photograph in 309 ms against
1334. The `q6_k` rung reads as f32 too (−0.06%, t −1.24) and is 30 MB
smaller, the four mergers' share, in the same time; that is too little to
leave the `q8_0` every other tower here ships. `q4_k`'s `q4_1` blocks
cost 4.33% (t 5.00), past the line.

**The text:**

| text | after a picture | t | prose | t | right | lost / gained | text | desktop decode | to the first token |
|---|---|---|---|---|---|---|---|---|---|
| `f32` | | | | | 80.4% | | 7727 MB | | |
| `q8_0` | −0.06% | −1.57 | −0.21% | −4.60 | 80.2% | 1 / 0 | 2053 MB | 31.4 tok/s | 0.47 s |
| `q6_k` | +0.04% | 0.43 | +0.27% | 1.79 | 80.0% | 2 / 0 | 1585 MB | 40.0 tok/s | 0.50 s |
| **`q4_k`** (ships) | **+1.24%** | 8.16 | +2.63% | 6.81 | 80.7% | 1 / 2 | **1327 MB** | **46.2 tok/s** | **0.47 s** |
| `q8_0`, fp32 activations: the null | +0.03% | 0.68 | −0.04% | −0.82 | | | | | |

`q4_k` means `--type q4_k`: `wv` and `w_down` at `q6_k` and the tied head
at `q6_k`, scale search only (`pinfer-tools imatrix` has a reference
forward for `llama` and `spark` alone).

**The text ships `q4_k`**, by the rule (the smallest rung under about 3%).
A picture's answers cost 1.24% (t 8.16) and prose 2.63% (t 6.81), and it
gets 80.7% of the questions right against the f32 text's 80.4% (1 lost,
2 gained). `q6_k` and `q8_0` read as f32 after a picture (+0.04% and
−0.06%). The rung pays in decode, 46.2 tok/s against `q6_k`'s 40.0 and
`q8_0`'s 31.4, and in download: 1917 MB for the file against 2174 and
2642. The null, the same `q8_0` weights on fp32 activations, reads as the
int8 ones (+0.03% after a picture, −0.04% on prose), so the int8 path
costs nothing here. `q8_0`'s prose reading 0.21% *better* than f32
(t −4.60) is then its weights' rounding, and this instruction-tuned
model's prose moves with any noise, as Gemma 4 E2B's and
LFM2.5-VL-450M's did.

**The budget.** The default is 256 tokens. The checkpoint's processor
allows 16384, every picture at its own size up to that, and the card says
pictures were trained within an 8K context. Transformers' fp32 greedy
answers to the 419 questions, from pinfer's pixels at each budget:

| budget | right | photo | scene text | ocr | chart | doc | screen | lost / gained against 256 (p) |
|---|---|---|---|---|---|---|---|---|
| **256** (ships) | **80.4%** | 89.2% | 66.7% | 87.5% | 87.5% | 88.7% | 58.9% | |
| 576 | 80.4% | 86.7% | 70.5% | 87.5% | 87.5% | 88.7% | 58.9% | 7 / 7 (1.00) |
| 1024: no picture in the set scaled down | 80.9% | 86.7% | 73.1% | 87.5% | 87.5% | 88.7% | 58.9% | 5 / 7 (0.77) |

No budget moves the score. Scene text gains at 1024, 6 questions to 1,
and the photographs lose 4 to 1. So the default stays 256, the budget the
other towers here keep, and `--image-tokens` is there for a user who knows
the picture holds small text. On the desktop the photograph's encode and
prefill are 0.45 s at 256, 1.31 s at 576 (540 tokens) and 2.20 s at 1024
(768 tokens), the best of three `tests/visenc --prefill` runs.

**Against the other two of its size**, transformers fp32, the same 419
questions at 256 tokens:

| model | right | photo | scene text | ocr | chart | doc | screen: dialogs | terminals |
|---|---|---|---|---|---|---|---|---|
| North-Micro-Vision | 80.4% | 89.2% | 66.7% | 87.5% | 87.5% | 88.7% | 32 / 32 | 1 / 24 |
| Qwen3.5-2B | 88.1% | 90.0% | 75.6% | 87.5% | 88.9% | 90.6% | 32 / 32 | 23 / 24 |
| LFM2.5-VL-1.6B | 85.4% | 86.7% | 71.8% | 95.0% | 95.8% | 86.8% | 32 / 32 | 13 / 24 |

North reads the photographs as well as the others, and the rendered
documents and charts nearly as well, and the settings dialogs without a
miss. Its gap is the terminal sessions: asked which file has the error
it names the `.o` that `make` was building rather than the `.c` the
compiler named, in 7 of 8, it gets the error's line number right once,
and it gives the count `grep` printed as 0 or 1. It is not the reading,
nor light text on a dark screen. The eight terminals in transformers
fp32, greedy, each asked the same three questions:

| the terminal, given as | right |
|---|---|
| the screenshot, as in the set | 1 / 24 |
| the screenshot inverted, dark text on light as the dialogs are | 2 / 24 |
| the screenshot drawn at twice the size, 1008 tokens | 6 / 24 |
| its lines as text, no picture | 24 / 24 |
| North's own transcription of the screenshot, as text | 18 / 24 |

Asked to transcribe a screenshot, it reads the compiler's file and line
in 7 of 8 and the count in 5 of 8. Asked about the picture, it answers
from the line `make` printed, `[Makefile:34: island_falcon.o] Error 1`,
and gives the count as 0 or 1 even on the five screenshots whose
transcription has it. A larger budget cannot help here: a budget only
shrinks a picture, and a 576 x 448 terminal is 252 tokens at any budget
of 256 or more.

**Grounding.** Asked for a box, North answers `[x1, y1, x2, y2]` on a
0–1000 scale of the picture, as the card says. The shipped file, greedy,
on four photographs (the 1024 x 768 airliner is the one the times use),
asked "Find X and give its bounding box in the format [x1, y1, x2, y2]
with values from 0 to 1000.":

| photograph | asked for | the shipped file | transformers 5.16.0, fp32 |
|---|---|---|---|
| a bus, 478 x 640 | the bus | [134, 220, 773, 715] | [134, 220, 784, 735] |
| a banana cart, 640 x 480 | the bananas | [0, 365, 464, 661] | [0, 355, 464, 661] |
| a runner, 1024 x 685 | the runner | [247, 45, 573, 1000] | [249, 43, 573, 1000] |
| an airliner, 1024 x 768 | the airplane | [36, 45, 912, 472] | [36, 43, 912, 469] |

Every box is on its object, and no corner is further than 20 from
transformers' on the 0–1000 scale (the bus's lower right, 11 across and
20 down). A box is only text the model writes, so the engine has no code
for it.

**On a Pi 5 and the GB10**, the shipped file, beside the desktop's row
from above. pi5c (4 GB, neon-dp, 4 threads) ran the ◇ protocol of the
Pi 5 table. The GB10 (ten Cortex-X925 and ten A725 cores, make's neon-dp
build at `-mcpu=cortex-a76`, 20 threads) is a shared box, so its page
cache was left alone: one discarded run, then the median of three, the
same `bench --image` lines.

| board | decode | two-stage head | prefill | to the first token after the photograph |
|---|---|---|---|---|
| Pi 5 (pi5c) | 9.2 tok/s | 10.7 tok/s | 86.6 tok/s | 6.8 s, 4.07 s of it the encode |
| GB10 | 74.5 tok/s | 81.4 tok/s | 829 tok/s | 0.72 s, 0.46 s of it the encode |
| desktop | 46.2 tok/s | 51.3 tok/s | 1465 tok/s | 0.47 s, 0.32 s of it the encode |

The GB10's prefill and first token spread 10% and 9% over its three
runs, and its decode 2%; every Pi cell spread 1.1% at most.

**What it costs to run**, in the four things this model has that most
here do not:

- **The head.** 255033 rows of 2048 at `q6_k` are 428.5 MB of the 1327.4
  MB a token reads, a third of it. The two-stage head (core/head.c) reads
  a 140.8 MB sketch of it and the sixteenth of its rows that score best,
  167.6 MB in all. Against every row exact (`PN_HEAD=exact`) it decodes
  prose 16% faster on the Pi (10.7 tok/s against 9.2), 15% on the GB10
  (81.4 against 70.9) and 12% on the desktop (51.3 against 45.7).
  Qwen3.5-2B's head is about as large (248070 rows, 416.8 MB), and its
  two bench lines on the desktop are 40.9 and 44.2.
- **The layers with no positions.** The 7 full layers read every position
  and the 21 sliding ones 4096 at most, so past the window only the full
  layers' 28 KB a position grows. With the context filled to 4096 and
  8192 (`PN_BENCH_PP`), decode is 6.8 and 6.3 tok/s on the Pi against 9.2
  at 512, 55.5 and 47.6 on the GB10 against 74.5, and 32.9 and 29.6 on
  the desktop against 46.2: doubling the context past the window costs
  7–14%. At 8192 the fp16 cache is 587 MB read a token, where 28 full
  layers would read 940. Prefill to 4096 and to 8192 runs at 49.3 and
  38.9 tok/s on the Pi, 360 and 237 on the GB10, 798 and 604 on the
  desktop.
- **DeepStack.** The three extra mergers are 3–3.5% of the `q8_0` tower's
  encode on each board (141 of 4081 ms on the Pi, 14.8 of 455 on the
  GB10, 10.2 of 309 on the desktop), and 92.1M of its 538.7M weights,
  98 MB of the file. In the text model their rows cost three vector adds a
  picture row, in layers 0 to 2.
- **The tokenizer** reads 10.5 MB of text a second on the Pi, 24.5 on the
  GB10 and 27.8 on the desktop (above). On the Pi, `pinfer tokenize` takes
  0.15 s over WikiText-2's whole test set, 277k tokens, where prefilling
  those tokens at 86.6 tok/s would take 53 minutes.

2026-10-24: the desktop for the answers, the nll and the desktop times;
pi5c and the GB10 for theirs.

### LFM3-VL-2B, measured on what it is for

Liquid AI's LFM3-VL-2B (created 2026-10-19, LFM Open License v1.0) is a
1.9B chat model that reads pictures: LFM3's text model under a 164M tower
and a 25M projector of its own. It converts with its tower into one file,
`lfm2` with a `v.*` run. arch/lfm2.c is the text block, as for LFM3-1.7B,
and `v.tower 1` names the tower: arch/lfm2_lfm3_vision.c, where tower 0 is
LFM2.5-VL's SigLIP2. The checkpoint reads video too; pinfer takes images
only.

**Its text half is not LFM3-1.7B.** It has the 1.7B's shape and config, but
matrix by matrix the cosine between the flattened bf16 weights is
0.36–0.94 against LFM3-1.7B (0.67–0.91 for most classes, 0.45 for the token
table), where the 1.7B against its own base reads 0.80–0.99 (0.93). So
the text is quantized here from bf16, at the type its own measurement
chose. The tokenizer is the 1.7B's without its two audio tokens, and the
chat template is the 1.7B's, byte for byte, so `template-check` on
LFM3-1.7B covers it: 27 cases, 8 with pictures, 0 mismatches with
thinking off and on. The Jinja writes a picture as
`<|vision_start|><|image|><|vision_end|>` in a turn of any role, and joins
a tool result's parts with a newline, a picture's included. The card has
it reason before it answers; pinfer reasons when asked (`--think`), as for
every file with a switch, and every measurement below has thinking off.

**The tower is LFM3's block on a picture**, 14 layers of 1024:

- **Every layer** is `x += op(op_norm x); x += w_down(silu(w_gate h) *
  w_up h)` with `h = ffn_norm x`, RMSNorms (eps 1e-5) and no biases, the
  MLP 2560 wide.
- **Six are attention** (layers 2, 4, …, 12): 16 query heads over 8 KV
  heads of 64, q and k RMS-normed per head, then turned by Qwen3.5's
  tower's 2D rotation at θ 1e6 (pairs 0–15 by row, 16–31 by column).
  Every patch sees every patch.
- **Eight are a convolution** (0, 1, 3, …, 13): one matmul makes B, C and
  x, 1024 each, then `out(C * conv(B * x))`, where `conv` is a depthwise
  3 x 3 over the patch grid with zeros past its edge. A patch reads its
  neighbors' `B * x`, so every patch's B, C and x are made before any
  patch convolves, as every patch's K and V are stored before any attends;
  a conv layer is core/vision.c's two passes with the convolution where
  the attention was (`pn_vit_conv2d`).
- **In front:** a linear patch embedding with no bias, then an RMSNorm.
- **Behind:** Qwen3.5's merger, a LayerNorm (eps 1e-6) over each patch,
  each 2 x 2 group read as one row of 4096, then fc1 (4096), GELU and fc2
  (2048), with biases.

The processor is Qwen2-VL's: 32-pixel cells under the budget
(`smart_resize`, bicubic), mean and std 0.5, 64 tokens at least, no tiles.
A picture's tokens take the next positions in line, 1-D, between
`<|vision_start|>` and `<|vision_end|>`.

**The patch kernel keeps both temporal slices** of the checkpoint (a
video's two frames, 1.6M weights), and a still goes in as its processor
lays it out, the frame in both. Summed at load into one 768-wide kernel,
the picture would be cut once, as Qwen3.5's converter sums it, but the
exact sum is an f32 kernel: on pi5a the 234-token photograph is cut and
embedded in 21 ms as two frames against 39 summed (12.6 ms of int8 matmul
against 31.8 of f32), and the desktop is even.

**The checks:**

- **The reference** (tools/pinfer_tools/ref_lfm3_vision.py, float64)
  against the checkpoint's own Lfm3VlVisionModel and
  Lfm3VlMultiModalProjector in fp32, on its processor's pixels: within
  1.7e-6 to 2.8e-5 relative on the CPU (`tests/visionenc.py`) and 3.6e-6
  to 4.9e-5 on the GPU, three synthetic pictures and the photograph at 256
  and 1024 tokens. The checkpoint's code needs transformers 5.21; 5.17
  cannot import it.
- **The pixels:** 0.23–0.75% of values one level off the processor's (two
  at most). Its torchvision resize rounds Pillow's filter differently; at
  1024 tokens the photograph's are the same bytes.
- **The engine's f32 tower** against the reference with the engine's
  roundings: the patches and the digest exact, the merged rows within
  3.1e-5 to 6.9e-5 (|d|/|x|, three pictures).
- **The text half:** the f32 file's logits against `ref_lfm2` on the bf16
  checkpoint within 0.0077 over 14 positions, the same top token at all 14;
  the shipped file on fp32 activations (`PN_NO_I8=1`) against `ref_lfm2`
  on its own weights within 0.0037 over the same 14, the same top token at
  all 14.
- **The anchor.** On transformers' own answers (below), the f32 file reads
  +0.00% against transformers' nll of them (+0.00002 nats, t 1.41): 2.3e-4
  a token on average and 2.2e-2 at worst, over 14,085 tokens. Greedy,
  it gives transformers' fp32 answer word for word on all 419 questions;
  with the `q8_0` tower, on 414 (0 lost, 1 gained).
- **The tokenizer** (`tests/tokcheck.py --fuzz 2000`, against the
  checkpoint's tokenizer.json): 0 mismatches over 3527 strings, and 0 of
  its 122215 vocabulary entries off, the file carrying
  `tok.ignore_merges 1`.
- **Malformed files** (`tests/recipecheck.py --lfm3vl`): 20 bad tower
  params and tensors, each refused at load with its reason.

**The method** is LFM2.5-VL's
([above](#lfm25-vl-measured-on-what-it-is-for)): transformers' fp32
answers to the 220 images at temperature 1, from the engine's pixels at
256 tokens, 14,085 answer tokens (it answers in fewer words than the
others: 23,596 for LFM2.5-VL-1.6B); paired nll with t over the images; the
text rows hold the tower at `q8_0`; right is greedy over the 419 questions,
lost and gained against the f32 text for text rows and against
transformers' fp32 for tower rows. Two things differ:

- **The tower rows hold the text at `q8_0`, not f32.** An f32-text file is
  7.1 GB, one per rung, and on the f32 tower `q8_0` text reads as the f32
  text after a picture (+0.10%, t 1.36).
- **Text without a picture** is six 2048-position windows of the design
  brief, `SPEC.md`, cut at line ends, t over the windows (df 5); LFM3-1.7B
  was measured on it too. WikiText-2 is left out: it is the importance
  matrix's corpus (its first 16384 tokens), and on other passages of it
  the matrix's builds read better than the f32 itself.

The times are pi5a's, LFM3-1.7B's board (the ✦ note: it reads 11.6
GB/s at two readers where pi5c reads 13.3), performance governor, 0x0 and
2400 MHz throughout, 68.1 °C at most: the 1024 x 768 photograph at 234
tokens, encode the best of five `tests/visenc`, and decode and the first
token the median of three `pinfer bench --image --no-warm --draft 0 -c
2048` after a cold, discarded one.

**The tower:**

| tower | nll vs f32 tower | t | scene text | ocr | lost / gained | tower | Pi 5 encode |
|---|---|---|---|---|---|---|---|
| `f32` | | | | | 0 / 1 | 757.5 MB | 7.96 s |
| **`q8_0`** (ships) | **+0.28%** | 3.42 | +0.30% | +0.94% | 1 / 1 | **201.5 MB** | **1.49 s** |
| `q6_k` | +0.73% | 3.47 | +0.65% | +1.99% | 1 / 2 | 155.7 MB | 1.68 s |
| `q4_k` | +13.54% | 5.10 | +7.68% | +60.20% | 9 / 8 | 106.9 MB | 1.58 s |

**The tower ships `q8_0`**, on the rule's exception, as Qwen3.5's do: only
the f32 tower reads as f32, and `q8_0` costs 0.28% (t 3.42) for an encode
5.3 times faster on a Pi 5 in a quarter of the bytes. `q6_k` costs more
and is slower. `q4_k` breaks the rendered text: the OCR ladder's answers
cost 60%, and the photographs 5.9%. Greedy, the same `q4_k` tower loses 9
answers and gains 8, two of the losses on the OCR ladder: 419 questions
resolve less than the nll does.

**The text:**

| text | after a picture | t | brief | t | right | lost / gained | text | Pi 5 decode | to the first token |
|---|---|---|---|---|---|---|---|---|---|
| `f32` | | | | | 83.5% | | 6915 MB | | |
| `q8_0` | +0.20% | 2.64 | −0.39% | −1.67 | 83.3% | 1 / 0 | 1839 MB | 6.1 tok/s | 4.2 s |
| `q6_k` | +0.49% | 2.92 | +2.55% | 3.05 | 83.1% | 2 / 0 | 1421 MB | 7.9 tok/s | 4.5 s |
| `q6_k`, `w_gate` at `q4_k` | +1.83% | 5.28 | +4.40% | 3.91 | | | 1323 MB | | |
| the same, +im | +1.84% | 6.36 | +0.07% | 0.19 | | | 1323 MB | | |
| `q6_k`, `w_gate`, `conv_in` and `wq` at `q4_k` | +2.20% | 5.69 | +6.12% | 2.99 | | | 1269 MB | | |
| **the same, +im** (ships) | **+2.14%** | 8.10 | **−1.15%** | −1.11 | 83.3% | 3 / 2 | **1269 MB** | **8.8 tok/s** | **4.4 s** |
| `q4_k`, `wo`, `wk` and `conv_out` at `q6_k`, +im | +3.68% | 8.86 | | | | | 1172 MB | | |
| `q4_k`, `wo` at `q6_k`, +im | +4.17% | 7.36 | | | | | 1155 MB | | |
| `q4_k` | +5.27% | 11.79 | +6.20% | 2.56 | 83.1% | 3 / 1 | 1143 MB | | |
| `q4_k`+im | +5.01% | 8.69 | −4.09% | −2.13 | 82.8% | 5 / 2 (0.45) | 1143 MB | 9.8 tok/s | 4.4 s |
| `q8_0`, fp32 activations: the null | −0.08% | −0.84 | +0.00% | 0.00 | | | | | |

"+im" is the importance matrix, 32 x 512 tokens of WikiText-2's test set
through `ref_lfm2` on the bf16 checkpoint's text half. After a picture it
moves no build by more than 0.25% (|t| 0.55 at most). On the brief it
moves every build down, by 4.3 to 10.3 points, and every build with it
reads at or under the f32, `q4_k`+im 4.09% under (t −2.13), though after
a picture that build costs 5.01%. So the brief cannot rank the matrix's
builds, and the decision is the pictures': their answers are the f32's
own samples, and over its own samples a build's nll above the f32's
estimates KL(f32 ‖ build), which no build can beat. What the brief does
say is that the shipped text costs no more there than the f32's own
(−1.15%, t −1.11), where the same recipe on the scale search alone reads
+6.12%. The null,
the same `q8_0` weights on fp32 activations, reads as the int8 ones on
both, so the int8 path costs nothing here.

**Where `q4_k` costs**, each class alone at `q4_k` with the rest at
`q6_k`, against the `q6_k` text, after a picture:

| class | costs | t | saves | | class | costs | t | saves |
|---|---|---|---|---|---|---|---|---|
| `wo` | +2.27% | 4.16 | 11.9 MB | | `wk` | +0.38% | 1.73 | 3.0 MB |
| `w_gate` | +1.33% | 3.15 | 97.3 MB | | `conv_in` | +0.26% | 1.30 | 42.2 MB |
| `w_up` | +1.33% | 6.25 | 97.3 MB | | `wq` | +0.21% | 1.36 | 11.9 MB |
| `conv_out` | +0.52% | 2.36 | 14.1 MB | | all seven, `q4_k` | +4.75% | 10.78 | 277.6 MB |

(`wv` and `w_down` are at `q6_k` in every `q4_k` build, as everywhere
here.) The costs do not add. Alone they sum to 6.30% where all seven
together cost 4.75%. Against the f32 text, `q4_k` reads +5.27%, and `wo`,
the dearest alone, buys back 1.27 points of it when only `wo` goes back to
`q6_k` (+4.00%), not 2.27, and 1.38 with `wk` and `conv_out` too
(+3.89%), both on the scale search alone; on the matrix those two read
+4.17% and +3.68%. What is left is the MLP: with `w_gate` and `w_up` both
at `q4_k` no build here comes under 3.68%. So one of the two stays at
`q6_k`, and it is `w_up`: alone they cost the same, but `w_up`'s is at
t 6.25 and more than twice `w_gate`'s on the scenes (+2.89% against
+1.13%). `conv_in` and `wq` are the next cheapest bytes and go down with
`w_gate`: 54 MB for 0.30 points after a picture (+1.84% with `w_gate`
alone, +2.14% with all three, both on the matrix).

**The text ships `q6_k` with `w_gate`, `conv_in` and `wq` at `q4_k`, on
the importance matrix**, 1475.7 MB: the smallest build under about 3%
after a picture (+2.14%, t 8.10). It reads 151 MB a token less than
`q6_k` (1264.2 against 1415.5) and decodes at 8.8 tok/s on pi5a against
7.9, 9.4 against 8.4 through the two-stage head (+12% each, the bytes'
ratio), and a picture's first token comes in 4.4 s against 4.5. It gets
83.3% of the questions right: the f32 text's 83.5% within a question (3
lost, 2 gained), and what the all-f32 file gets, 83.3%, transformers' own
answer on every question. The answers cannot rank these builds: every one is
within three questions of the f32 text's 350, and no sign test goes under
p 0.45. What is left at `q6_k` either crosses the line or is the dearest
per byte: `w_up` (with it at `q4_k` too, +3.68%) and `wo`, `wk` and
`conv_out`, 29 MB together, 2% of the file. `q4_k`+im is 126 MB smaller
and costs 5.01% after a picture, 6.02% on the scenes.

**The budget.** The default is 256 tokens, as for every tower here. The
checkpoint's processor allows 16384, every picture at its own size up to
that, and the card says it reads pictures "at native resolution".
Transformers' fp32 greedy answers to the 419 questions, from pinfer's
pixels at each budget, and the photograph's encode and prefill on pi5a
(the `q6_k` text, best of three `tests/visenc --prefill`):

| budget | right | photo | scene text | ocr | chart | doc | screen | lost / gained against 256 (p) | Pi 5, the 1024 x 768 photograph |
|---|---|---|---|---|---|---|---|---|---|
| **256** (ships) | **83.3%** | 89.2% | 62.8% | 85.0% | 95.8% | 92.5% | 73.2% | | **4.4 s** (234 tokens: 1.49 encode + 2.87 prefill) |
| 576 | 85.2% | 88.3% | 74.4% | 85.0% | 95.8% | 92.5% | 73.2% | 4 / 12 (0.077) | 10.8 s (540: 4.06 + 6.75) |
| 1024: no picture in the set scaled down | 85.9% | 88.3% | 78.2% | 85.0% | 95.8% | 92.5% | 73.2% | 5 / 16 (0.027) | 16.2 s (768: 6.56 + 9.69) |

Only the scenes move. The set's photographs (COCO, 640 x 480 at most)
are near 256 tokens already, and the OCR ladder, charts, documents and
screens are the same pixels at every budget. The scenes' text is where a
bigger picture pays: 15 questions gained and 3 lost at 1024, 15.4 points
of scene text, and the only budget gain here that clears p 0.05 overall.
It costs 3.7 times the wait on a Pi 5, and every 4:3 photograph over
about 590 x 440 is cut down at 256, a phone's included. So the default
stays 256, as LFM2.5-VL's did against a similar gain from its tiles, and
`--image-tokens 1024` is for the user who knows the picture holds text to
read, which is the decision the flag was made for.

**Against the others of its size**, transformers fp32, the same 419
questions at 256 tokens (the other three rows are North's table,
[above](#north-micro-vision-measured-on-what-it-is-for)):

| model | right | photo | scene text | ocr | chart | doc | screen: dialogs | terminals |
|---|---|---|---|---|---|---|---|---|
| LFM3-VL-2B | 83.3% | 89.2% | 62.8% | 85.0% | 95.8% | 92.5% | 32 / 32 | 9 / 24 |
| North-Micro-Vision | 80.4% | 89.2% | 66.7% | 87.5% | 87.5% | 88.7% | 32 / 32 | 1 / 24 |
| Qwen3.5-2B | 88.1% | 90.0% | 75.6% | 87.5% | 88.9% | 90.6% | 32 / 32 | 23 / 24 |
| LFM2.5-VL-1.6B | 85.4% | 86.7% | 71.8% | 95.0% | 95.8% | 86.8% | 32 / 32 | 13 / 24 |

At 256 tokens it reads the documents best of the four and the charts as
well as LFM2.5-VL-1.6B, and the scenes' text worst; at 1024 its scene
text is 78.2%, past all three at 256. It is not ahead of LFM2.5-VL-1.6B
overall, which has 300M fewer parameters. Where it is ahead is the wait.
On `pi5a` with tree `048bcf1` (the LFM2.5-VL section's rows are `pi5c`'s,
from before `e656a44`), its tower encodes the photograph in 1.49 s where
LFM2.5-VL-1.6B's so400m takes 4.29 s (best of five `tests/visenc`, the
two in one pass), and a picture's first token comes in 4.4 s against 6.3
(the ✧ protocol).

**On the desktop** (Ryzen 9 9950X, avx2, 16 threads; one warm-up, then
the median of seven `bench --image --no-warm --draft 0 -c 2048`), the
shipped file prefills at 1506 tok/s and decodes at 52.6, 55.2 through the
two-stage head, and the photograph is 111 ms to encode (14 blocks of 7.0
ms, best of three `tests/visenc`) and 0.3 s to the first token. Prefill
ranged 3.8% under to 1.9% over its median, decode 3.6% under to 1.3%
over. Beside it, LFM3-1.7B read 1581 / 57.7 / 60.9 tok/s, within 2.3% of
its row of the same day, and LFM2.5-VL-1.6B's so400m encoded the same
photograph in 293 ms.

2026-10-28: the desktop for the answers, the nll and the desktop times,
pi5a for the Pi times.

### Xiaomi-OCR-0, measured on what it is for

Xiaomi-OCR-0 (xiaomi-research, first published as SeerRay-Lab's; created
2026-09-29, Apache-2.0) is
Qwen3.5-0.8B-Base trained to read documents: a page in, Markdown out, its
tables in OTSL and its formulas in LaTeX, with the running header and footer
left out. It is the Qwen3.5-0.8B shape tensor for tensor (473 tensors, the
same names and shapes), so it converts and runs through `qwen35` and Qwen3.5's
tower with no code of its own. Its checkpoint keeps the image settings only in
`processor_config.json`, which the converter reads when there is no
`preprocessor_config.json`. Its chat template is Qwen3.5's byte for byte.

    ./pinfer models/xiaomi-ocr-0.pnf --image page.png > page.md

A page sent with no text is asked the card's Document prompt, which the file
carries as `image.prompt` ("Extract all information from the main body of the
document image and represent it in markdown format, ignoring headers and
footers. Tables should be expressed in OTSL format, ..."): on the command
line, in a chat as an empty line after `/image`, and from `serve` as a user
message of images alone. Text sent with a page replaces it. The file decodes
greedily, as the card does (`do_sample=False`).

**The card's other jobs are tasks.** The file carries each of the card's
prompts as a task (`ocr.tasks`, read at load by `core/ocr.c`), and `--task`
sends one by name, the prompt argument filling its slot:

    ./pinfer models/xiaomi-ocr-0.pnf --image table.png --task table
    ./pinfer models/xiaomi-ocr-0.pnf --image receipt.jpg --task kie "date, total_amount"
    ./pinfer models/xiaomi-ocr-0.pnf --image page.png --task ask "Who signed it?"

| task | reads | writes | the prompt argument |
|---|---|---|---|
| `document` | a page | Markdown | none |
| `text` | a region | plain text | none |
| `table` | a region | a table | none |
| `formula` | a region | LaTeX | none |
| `kie` | a page | JSON | the fields to read; none asks for the fields the page has |
| `ask` | a page | a short answer | the question |

The first four are the card's "Task prompts" table, and a region is a crop of
the page, cut before it is sent. `kie` sends the card's schema,
`json.dumps({name: ""}, indent=4)` of the names split at commas and line
ends, as the repository's MCP server writes it, and that server's own prompt
when no field is named. `ask` sends the question and the demo's "Answer the
question using a single word or phrase." `pinfer info` lists the tasks, and
`serve` reports them, prompts and all, under `pinfer.ocr` in `/v1/models`;
a request's `"tables": "otsl"` asks for one answer's tables as the model
wrote them.

**A request is the task it names, or the file's own.** `--task` names one on
the command line, and a request to `serve` names one with `"task": "kie"`
(from OpenAI's Python client, `extra_body={"task": "kie"}`), as the web page
does with each of the file's tasks. A task named is that task whatever the
text sent, so `kie`'s fields and `ask`'s question, filled in, are read as
those tasks. A request that names none, with one picture, is the file's own
task for a page, the one a page sent alone runs (above): `document` for all
three files, and `/v1/models` lists it as `pinfer.ocr.default`. What the
text says never decides it. A prompt of your own goes to the model as
written, from `--file` or in a request, and the picture and the answer get
that task's handling. Two pictures or none, or a conversation, are no task.
The command line says on stderr which task it picked and where the others
are, `pinfer: the document task; pinfer info lists the file's tasks, and
--task names one`, with `, with your prompt in place of its own` after the
name for words of yours. An id the file lacks lists its tasks, from `serve`
as a 400. Which task it is decides where the answer stops, whether a small
page is enlarged (both below) and, on the command line, how the answer is
shown; `-n` or `max_tokens` sets another cap, and `--no-enlarge` or
`"enlarge": false` reads every picture at its own size.

**An answer stops at its task's cap.** A model that starts a reference list
over, or writes one phrase again and again, would otherwise run to the end of
the context, the 16,384 an OCR file gets: some 14,000 tokens after a page,
over 15 minutes on a Pi 5. So an OCR task's answer stops at 6144 tokens, and
a layout's (`blocks` or `layout`, below) at 12288 (`core/ocr.c` has the
measurements). On the bake-off's 210 pages (below), through the shipped
files, the longest Markdown answers but runaways ran to 5,147 tokens
(LightOnOCR-3) and 4,807 (OvisOCR3), and Xiaomi-OCR-0's only three past
6,000 were reference lists started over. A layout writes each block's box
as well as its text, and on 40 OmniDocBench pages the longest that ended on
its own ran to 8,168. The command line caps a task's answer (the task a
request is, above), says so when the cap is what ends an answer
(`[length: 6144 tokens, the document task's cap; -n sets another]`), and
takes `-n` for another cap, `-n -1` for none. `serve` caps a task's answer
the same way when the request names no `max_tokens`, and a `-n` given to
`serve` replaces the cap there too.
`/v1/models` lists each task's cap as `max_tokens`, which the web page sends
with each run; its Max tokens setting replaces it.

**A task this pinfer does not know is left out.** A file converted by a
newer pinfer can reach a board on a USB stick before that pinfer does, and it
may carry a task with a key, or an input, out or slot, this one has no
meaning for. That task is left out, with a line at load saying what it needs:

    pinfer: models/xiaomi-ocr-0.pnf: ocr.tasks: leaving out task "chart": out "chart" needs a newer pinfer

The file's other tasks run as before: `pinfer info` and `/v1/models` list
them, and `--task chart` lists them as the ones the file has. With every task
left out, the file reads a picture as one with no tasks does: a page sent
alone is asked its `image.prompt`, where it has one, and `serve` gives it the
chat page. A newer name is still a name, 1 to 23 of a-z, 0-9, `_` and `-`,
and a malformed task stops the load whether or not it would be left out: one
that is not an object, a value that is not a string, a key missing or written
twice, a bad id, label or prompt, or anything past its size. That is a broken
file, not a newer one.

**In the browser**, `serve` gives such a file the OCR workspace at `/`
(`examples/web/ocr.html`) instead of the chat, since reading a page is one
request with nothing carried to the next. Pages, added, dropped or pasted, run down the
side; the tasks make a bar; the prompt sent after the picture shows above it,
and Edit makes it your own; and each page sits beside what was read off it,
as source or rendered by the form its task writes: Markdown drawn, a formula
(`formula`) as display math, `kie`'s JSON laid out, and plain text (`text`,
`ask`) as written. KaTeX typesets the formulas when the page can fetch it from
its CDN; with no network each shows as written, delimiters and all, as on a
terminal. The page finds them by Pandoc's rule, so a spaced `$ x $` is text
there. Adding a page reads nothing:
Run reads the page shown, Run all every page. The page zooms and moves in its
pane, by the wheel, a pinch, a double tap or a drag, and a region is a box
drawn on it. On a phone the task, the page and what was read are tabs under a
header with the page, Add and Run. The status line gives the image tokens the
page or region becomes, which is what its first token waits on. The server
reads one page at a time, so pages wait in a queue, and a reload keeps what
was read but not the pictures.

**Thinking stays off.** Qwen3.5's template can open a think block, and an OCR
fine-tune is not trained to use one. Asked to think, Xiaomi-OCR-0 closes it
with its first token: on 70 of the 210 pages (ten from each test file) at
2304 image tokens, every answer began with `</think>`, and all 539 tests
scored as they do with thinking off (86.9 without headers and footers). On
seven pages, OvisOCR3 did the same (76.4 both ways); LightOnOCR-3 never closed
the block, so it answered nothing (0.0 against 77.0, t 5.55); and the base
Qwen3.5-0.8B ran 3 of the 7 to a 12,288-token cap (37.8 against 49.0, t 0.89).

**Tables come out as HTML.** The model writes a table as OTSL
(`<fcel>A<fcel>B<nl>`, Docling's form), which no Markdown viewer draws, and a
pipe table cannot span cells, so the engine rewrites each one as an HTML
table while the answer streams (`core/otsl.c`; the file says `out.tables
otsl`), and a Markdown viewer and the web page draw it in place. A table is
held back until its line ends; `serve` streams what it holds as `"held"`
beside `content`, and the web page shows that dim until the table takes its
place. The model marks no header, so the first row is written as one. `--tables otsl` (CLI and
`serve`) gives the model's own form. The rewrite is the one the bake-off's
table tests were scored through, byte for byte on its 98 tables in
`tests/otsl/cases.txt`; on the table page above the command line, `serve`
whole and `serve` streamed write the same bytes.

**Why this one.** Three OCR fine-tunes of Qwen3.5-0.8B, all Apache-2.0, and
the shipped Qwen3.5-0.8B were run through pinfer at `q8_0` on 210 pages of
olmOCR-bench (allenai/olmOCR-bench at `54a96a6`, 30 PDFs from each of its
seven test files, seed 20261028; 1,496 tests). Every page was rendered at 400
DPI and cut to 2048 px on its long edge, which is LightOnOCR-3's recipe, and
each model got the same image with up to 4096 image tokens, about 3,000 on
a letter page. The tests are the benchmark's own (olmocr 0.4.27, KaTeX for
the math). Each model ran with its card's prompt and sampling; Xiaomi's OTSL
was rewritten as HTML tables for the table tests, with its first row as the
header.

| test file (tests) | Xiaomi-OCR-0 | LightOnOCR-3-0.8B | OvisOCR3 | Qwen3.5-0.8B |
|---|---|---|---|---|
| arXiv math (179) | 89.9 | 90.5 | 91.6 | 76.0 |
| headers & footers (102) | 99.0 | 29.4 | 16.7 | 59.8 |
| long tiny text (221) | 95.0 | 95.0 | 94.6 | 74.7 |
| multi-column (117) | 90.6 | 91.5 | 94.0 | 54.7 |
| old scans (161) | 49.1 | 41.6 | 34.2 | 28.6 |
| old scans, math (371) | 79.8 | 80.1 | 70.6 | 72.0 |
| tables (135) | 91.9 | 89.6 | 91.9 | 62.2 |
| baseline (210) | 100.0 | 99.5 | 99.5 | 94.3 |
| **overall, without headers & footers** | **85.2** | 84.0 | 82.3 | 66.1 |
| overall | 86.9 | 77.2 | 74.1 | 65.3 |

The headers-and-footers tests pass a page whose running header and footer are
left out. That scores a convention, not reading: Xiaomi's prompt asks for it,
LightOnOCR-3's empty prompt transcribes the whole page (its published 88.2
there is its grounding mode with those blocks dropped afterward), so the pick
reads the overall without them. On it, paired by page, Xiaomi is ahead of
LightOnOCR-3 by 1.2 (t 1.2) and of OvisOCR3 by 2.8 (t 2.25), and all three are
16–19 points ahead of the base model (t over 7); the base model also ran 26
pages to the 6144-token cap, Xiaomi 2. File by file, the only differences past
|t| 2 between the fine-tunes are Xiaomi over LightOnOCR-3 on old scans (+7.5,
t 2.6) and LightOnOCR-3 over OvisOCR3 on old math scans (+9.4, t 2.7), so
on text nothing here asks for a second file; a page's layout does, and your
own pages may (the next section). Through pinfer, Xiaomi's answer to its
card's `receipt.jpg` is the card's `receipt.md` byte for byte at `q8_0`.

**The budget is 2304 image tokens**, the file's `v.max_tokens`. Xiaomi at
`q8_0` on the same 210 pages, by the most image tokens a page may become:

| budget | score without headers & footers | against the page's own size |
|---|---|---|
| 4096 (the page's own, about 3,000) | 85.2 | |
| **2304** | **84.2** | −0.9, t 1.86 |
| 1296 | 82.8 | −2.4, t 3.85 |
| 784 | 73.9 | −11.3, t 7.0 |

2304 is the smallest within a point that the pairing cannot tell apart. Long
tiny text is what goes first (95.0, 94.6, 90.0, 60.6). `--image-tokens 4096`
reads a full page at its own size.

**A small page is read enlarged.** A task that reads a page (`document`,
`kie` and `ask` here, and every task of LightOnOCR-3's and OvisOCR3's,
below) enlarges a picture under 2048 px on its long edge toward 2048, by 4x
at the most, its aspect kept: a page of 512 px or more gets the grid the
same page at 2048 gets, and a 256-px one that of 1024. The file's budget
then applies as before, and the engine resizes the picture to that grid
once, from the pixels it was sent (`core/ocr.c`, `pn_ocr_page_edge` and
`pn_ocr_page_scale`). The region tasks read a box at its own size. Read at
its own size a small page loses a lot, and the same pixels enlarged lose
almost nothing. Each page of the 210 was shrunk to 1024 px on its long edge
(Lanczos) and that copy enlarged back to the page's own size (bicubic, the
processors' resample; 1706 to 2048 px, a median of 2048), and both were
read as `--task document` through the shipped `q6_k` files at each file's
own budget, scored without headers and footers and paired by page, OvisOCR3
and LightOnOCR-3 on 70 of the pages, ten from each test file:

| | at 1024 px | enlarged | the page | 1024 against enlarged | enlarged against the page |
|---|---|---|---|---|---|
| Xiaomi-OCR-0, 2304, 210 pages | 74.0 | 84.5 | 84.9 | −10.5, t 6.77 | −0.4, t 1.21 |
| OvisOCR3, 2304, 70 pages | 65.6 | 82.6 | 83.3 | −16.9, t 4.13 | −0.7, t 1.13 |
| LightOnOCR-3, 4096, 70 pages | 73.1 | 87.4 | 87.6 | −14.4, t 4.26 | −0.1, t 0.34 |

The same 1024-px pages sent to this engine, which enlarges them itself, in
one resample, score the same as the copies enlarged beforehand. On the 70
pages, without headers and footers, Xiaomi-OCR-0 scores 87.3 against 87.5
(t 1.00) and LightOnOCR-3 87.2 against 87.4 (t 0.57). A 2048-px page goes
through it byte for byte as before: the answers on 5 such pages are
identical in both files.

Long tiny text goes first again (53.4 at 1024 px against 93.7 enlarged, on
Xiaomi-OCR-0), and a small page runs away more: 6 of OvisOCR3's 70 answers
and 4 of LightOnOCR-3's reached the 6144-token cap at 1024 px, where their
longest enlarged ones ended at 3,931 and 4,720. What it costs is prefill: a
median page's prompt is 808 tokens at 1024 px and 2340 enlarged on
Xiaomi-OCR-0, 750 and 2958 on LightOnOCR-3. The edge is 2048 rather than
the whole budget because 2048 is what was measured, and the size
olmOCR-bench renders its pages at: a 2048-px page is past Xiaomi-OCR-0's and
OvisOCR3's 2304 tokens anyway, and LightOnOCR-3 reads one at its own size,
as its card renders a page, where filling its 4096 would add some 1,100
tokens to every page.

The enlargement goes as far as 4x because 4x was measured as well: the same
70 pages shrunk to 512 px, read at that size and enlarged 2x and 4x
beforehand, through Xiaomi-OCR-0 at 2304 and scored the same way:

| at 512 px | 2x | 4x | at 1024 px | the page | 4x against 2x | 4x against 1024 px |
|---|---|---|---|---|---|---|
| 24.1 | 58.7 | 70.6 | 74.6 | 87.4 | +11.9, t 4.48 | −4.1, t 1.34 |

So 4x reads a 512-px page about as well as a 1024-px page reads at its own
size, and long tiny text gains most (0.0, 27.1 and 66.1). The 512-px pages
sent to this engine, which enlarges them itself, score 70.6 too, every test
passed on the same pages, and 36 of the 70 answers are the same byte for
byte as the ones read from the pages enlarged beforehand. A median page's
prompt is 248 tokens at 512 px, 808 at 2x and 2340 at 4x, and one 4x answer
of the 70 reached the 6144-token cap, on a page whose other two answers ran
past 4,800. It stops at 4x because nothing past it was measured, while the
tokens keep growing and the picture holds ever less: a 181 x 256 page, A4
at 256 px, is 70 tokens at its own size and 736 at 4x, and would be 2280
taken to 2048 under Xiaomi-OCR-0's budget.

It is a page task's, named or the file's own (above), on the command line
and from `serve` alike, `kie` and `ask` among them, and a prompt of your own
with one picture has it too; a region task reads a picture at its own size.
Your own words gain from it as well: with "Convert this page to Markdown."
the 512-px pages score 20.1 at their own size and 33.8 enlarged (+13.7, t
3.81), and 7 of the 70 answers at their own size ran to the cap where none
enlarged did. The card's prompt, `--task document`, reads the same pages far
better, at 70.6, so naming the task pays when it fits.
`--no-enlarge`, or `"enlarge": false` in a request, reads every picture at
its own size: for one with no small text, where the enlarging only costs
prefill, or to measure what a picture reads as it is. `/v1/models` gives
the rule as `pinfer.vision.page_edge` and `page_scale`, and the web page
counts a run's image tokens by them. There, a box drawn on the page and read
by a page task is a page to the engine, so a small box is enlarged as a
small page is, 4x at the most; read by a region task it is not.

**The type is `q6_k`, the tower `q8_0`**, as for Qwen3.5-0.8B. On the 210
pages at 2304 the `q6_k` file scores 84.9 against `q8_0`'s 84.2 (t 1.3). On
text alone it is not free: paired nll over the first 2,048 tokens of the
`q8_0` file's own transcriptions (arXiv pages; `pinfer ppl` reads one
context) reads +1.21% (t 5.05), about what Qwen3.5-0.8B's `q6_k` costs after
an image (+0.90%, t 4.95).

**On a Pi 5** (pi5a, 4 GB, performance governor, never throttled, 47–65 °C),
four pages of median length for their test file:

| page (tokens written) | budget 2304 | budget 4096 |
|---|---|---|
| table (750) | 1 min 57 s | 2 min 48 s |
| multi-column (1,030) | 2 min 19 s | 3 min 11 s |
| arXiv math (1,185) | 2 min 30 s | 3 min 22 s |
| long tiny text (1,870) | 3 min 13 s | 3 min 26 s |
| to the first token | 64 s (50 s encode, 14 s prefill) | 114 s (94 s, 20 s) |

The text runs at 14–15 tok/s; a median page writes about 900 tokens. That is
a stack of pages left to run, not a page to wait on.

One page of the 840 runs on the ladder emitted a lone byte token, the first
byte of a character with nothing after it. `serve` and the command line both
write U+FFFD for it, so the answer is UTF-8 throughout; rerun, that page
writes the same 2,674 tokens with the byte replaced.

### LightOnOCR-3 and OvisOCR3: the whole page, and where its blocks are

LightOnOCR-3-0.8B (lightonai, 2026-10-07) and OvisOCR3 (ATH-MaaS,
2026-10-21), both Apache-2.0, are Qwen3.5-0.8B trained to read documents, as
Xiaomi-OCR-0 is, and the same 473 tensors, so they run through `qwen35` with
nothing of their own but their tasks. They ship beside Xiaomi-OCR-0, not in
its place. On olmOCR-bench the three read text within three points of each
other (the table above), and which reads your pages best depends on your
pages, which only you have (`ocr-compare`, below, measures it). What they write
differs: LightOnOCR-3 writes the whole page, its running header, footer and
page number with the rest, and can say where each block is; OvisOCR3 says
where each block is, what kind it is and what it says, and of the two it
finds the blocks best.

    ./pinfer models/ovisocr3.pnf --image page.png --task layout > page.json
    ./pinfer models/lightonocr-3-0.8b.pnf --image page.png > page.md

| file | task | writes | sent after the picture |
|---|---|---|---|
| LightOnOCR-3 | `document` | the whole page as Markdown | nothing, as its card sends |
| | `layout` | a line for each block: `![label](x0,y0,x1,y1)` and its text | `grounding` |
| OvisOCR3 | `document` | Markdown, a picture as `<img src="images/bbox_…">` | the card's `document_markdown` |
| | `layout` | a JSON array of `{"bbox", "category", "content"}` in reading order | the card's `document_structured` |
| | `boxes` | the same array without the text | the card's `document_layout` |

A box is on 0–1000 of the page's width and height, and a page sent with no
text gets the file's `document` task. LightOnOCR-3 samples as its card does
(temperature 0.2, top-p 0.9; the card calls any prompt but its two out of
distribution), and OvisOCR3 decodes greedily, as its card does. In the
browser the OCR page draws a `layout` answer over the page as a box for each
block, linked to that block in the list beside it; a chip for each kind of
block hides it, there and in Copy and the downloads, and Download .json
writes each block shown with its label, its box in the page's pixels and its
text.

**Where the blocks are.** On 40 OmniDocBench pages (opendatalab/OmniDocBench
at `aa1ee96`, four from each of its ten sources, seed 20261030), at `q8_0`
and each page at its own size, a block of the benchmark's is found when a box
of the answer covers it at an IoU of 0.5 or more, paired by page:

| 40 OmniDocBench pages | OvisOCR3 `layout` | LightOnOCR-3 `layout` | t |
|---|---|---|---|
| blocks found | 0.73 | 0.51 | 3.16 |
| boxes on a block | 0.79 | 0.64 | 1.65 |
| English, 14 pages: found, on a block | 0.94, 0.83 | 0.86, 0.86 | 3.8, equal by page |
| Chinese or mixed, 26 pages: found, on a block | 0.65, 0.76 | 0.37, 0.52 | 2.6, 1.9 |

Dense Chinese newspapers are where the two part most (0.70 of their blocks
found against 0.01), then vertical text (0.80 against 0.34). Read as text
against the benchmark's own, headers and footers free, OvisOCR3's `layout` is
the closer too, CER 0.107 against 0.194 (t 2.66; `ocr-compare`, below).
OvisOCR3's `boxes` finds as many blocks or more (0.79 found, 0.79 on a block)
in about half the tokens (1,047 against 1,988 a page). A small page loses
blocks: a 582×820 scan had 64% of its blocks found by OvisOCR3 at its own
size and 92% enlarged to 2048 px on its long edge, as LightOnOCR-3's were.
A page task reads such a scan enlarged to 1454 x 2048 (above), the size
measured here.

**Text.** In the olmOCR-bench table above, file by file, LightOnOCR-3 reads
old math scans better than OvisOCR3 (+9.4, t 2.7) and Xiaomi-OCR-0 old scans
better than LightOnOCR-3 (+7.5, t 2.6). Their headers-and-footers scores are
low because both write the headers and footers that test wants left out.

**Budgets.** At `q8_0` on the same 210 pages, without headers and footers,
by the most image tokens a page may become:

| budget | OvisOCR3 | LightOnOCR-3 |
|---|---|---|
| 4096 (the page's own, about 3,000) | 82.3 | **84.0** |
| 2304 | **82.0**, −0.4 (t 0.55) | 82.3, −1.6 (t 2.29) |
| 1296 | 77.7, −4.7 (t 4.51) | 82.5, −1.5 (t 1.47) |

OvisOCR3's `v.max_tokens` is 2304, as Xiaomi-OCR-0's: the smallest within a
point that the pairing cannot tell apart, and at it `layout` finds as many
blocks on the 40 OmniDocBench pages (−0.001, t −0.09). LightOnOCR-3 loses more
than a point at either smaller budget, and at 2304 its `layout` draws more
boxes where there is no block (−0.021 on a block, t −2.26), so its file reads
a page at its own size, up to 4096 tokens, a 2048-px square: its card renders
a page 2048 px on its long edge.

**The type is `q6_k`, the tower `q8_0`**, as for Xiaomi-OCR-0. On the 210
pages, each file at its budget, the `q6_k` file scores 83.7 against `q8_0`'s
84.0 for LightOnOCR-3 (t 0.56) and 81.4 against 82.0 for OvisOCR3 (t 1.34),
both within a point that the pairing cannot tell apart. On text alone, paired nll over the first 2,048 tokens of each file's own
`q8_0` transcriptions, as Xiaomi-OCR-0's was measured, reads +0.57% for
LightOnOCR-3 (t 2.28) and +0.51% for OvisOCR3 (t 1.60), under Xiaomi-OCR-0's
+1.21%; over 32,768 tokens taken a page from each test file in turn, +0.37%
(t 5.86) and +0.53% (t 7.46).

**On a Pi 5** (pi5a, 4 GB, ondemand governor, never throttled, 48–66 °C),
the four pages Xiaomi-OCR-0 was timed on, each file at `q6_k` and its own
budget, asked as `--task document` asks, in one sitting:

| page | Xiaomi-OCR-0, 2304 | OvisOCR3, 2304 | LightOnOCR-3, 4096 |
|---|---|---|---|
| table | 1 min 58 s (747 tokens) | 2 min 9 s (980) | 2 min 54 s (949) |
| multi-column | 2 min 21 s (1,034) | 2 min 15 s (1,059) | 3 min 3 s (1,056) |
| arXiv math | 2 min 31 s (1,185) | 2 min 17 s (1,141) | 3 min 5 s (1,130) |
| long tiny text | 3 min 14 s (1,868) | 3 min 5 s (1,870) | 3 min 21 s (1,947) |
| to the first token | 64 s | 64 s | 114 s |

The three write about as much (on the 210 pages a median of 900 to 930
tokens with `document`, at 14–17 tok/s here), so LightOnOCR-3's extra 50 s is
its budget: the tower encodes a letter page's 3,136 tokens in 94 s where 2,268
take 50. Xiaomi-OCR-0's times are within about a second of its 2026-10-29
ones, which were under the performance governor.

**Which one.** Xiaomi-OCR-0 is the file to start with: the best on text
without headers and footers, with its tables as HTML. OvisOCR3 is the one for
where the blocks are, Chinese pages included; LightOnOCR-3 for a page whose
header, footer and page number belong in the text. Your own pages decide it
better than either benchmark:

### Which OCR file reads your pages: `ocr-compare`

OCR files that score alike on a benchmark can still differ a lot on one kind
of document (receipts, forms, handwriting, a newspaper's columns), and only
you have yours. So `pinfer-tools ocr-compare` sends a directory of your pages
through every OCR file and scores what each one reads:

    pinfer-tools ocr-compare mypages/ models/

Each page goes through each file as `pinfer FILE --image PAGE --task document`
runs it, with the file's own prompt, sampling and image budget, a small page
enlarged as the engine enlarges one, and the task's cap on its answer; a
file's `cut` column counts the answers a cap or the context ended. One page
goes through every file before the next starts, so a run stopped early has
the same pages for all of them, and running the command again goes on from
there (a rebuilt `pinfer`, a retagged file or new `PINFER_OPTS` reads every
page again). Pages are png and jpg, and PDFs when poppler's `pdftoppm` is
installed (each page is drawn 2048 px on its long edge). A page is scored
against, in this order:

- the text you saved beside it as `PAGE.ref.md` or `PAGE.txt`;
- a born-digital PDF's own text, read with `pdftotext`;
- with `--reference-url` and `--reference-model` only, a draft from any
  OpenAI-compatible endpoint (OpenRouter, or a bigger model on a `pinfer
  serve`), saved as `PAGE.ref.md` for you to correct. Until you do, a score
  against it measures agreement with that model, mistakes included.

A page with no reference still shows how far the files' answers are from
each other. Nothing reaches the network unless you pass `--reference-url`.

A page's running header, footer and page number are where the files differ
by instruction rather than by reading: Xiaomi-OCR-0's Document prompt asks
it to leave headers and footers out, and LightOnOCR-3 and OvisOCR3 write
everything. So a reference may mark them, each on a line of its own between
`<furniture>` and `</furniture>`, and then they count neither for a file
nor against it, written, misread or left out. How much of them each file
wrote is a column of its own, `kept`, for you to weigh: a text you will
read or search wants them out, and an archive may want them in. A draft
comes marked, and so do `odbref.py`'s references below; a reference that
marks none is counted whole, so there a file that leaves headers out is
charged for the ones it has.

Both sides are made plain text before anything is counted, so format is
not: Markdown and HTML markup go (a table down to its cells' text), and so do
a layout answer's boxes, a picture's placeholder or description, LaTeX's
delimiters and the white space TeX ignores in math. Then come NFKC and one
space for each run of white space, with none kept beside a CJK character.
Per page that gives the CER (edit distance over the length of the
reference's body, its furniture free) and a word F1 that ignores order; a
high F1 with a high CER is the same words read in another order. Per file:
the means, with a page's CER counted at most 1, kept, and the seconds a
page. Between two files: the page-paired
difference and its t, called real past |t| 2, and on fewer than about 60
pages past t's own 5% point (12.7 on two pages, 2.26 on ten), since few
pages spread t wider. The command writes `scores.tsv`, a row for each page
and file, and `report.html`, each page beside every answer as written, as
scored and word by word against the reference, in one file that opens
offline.

To check the tool against a published benchmark's truth,
`tests/ocrcompare/odbref.py` writes OmniDocBench's ground truth as references,
following the benchmark's own categories and reading order, with its
headers, footers and page numbers marked. On the layout trial's 40
OmniDocBench pages, OvisOCR3's JSON layout reads closer than LightOnOCR-3's
grounding: CER 0.107 against 0.194 (t 2.66) and word F1 0.968 against 0.907
(t 2.13). In English the gap is not real (0.109 against 0.149, t 1.29); in
Chinese or mixed pages it is (0.106 against 0.219, t 2.38). That is the
split the trial's box recall found. Both write headers and footers: kept
0.90 and 0.89 on the 37 pages that have any, short of 1 where the benchmark
puts one elsewhere than they write it (a "cont'd" beside a slide's title, a
book's two pages side by side). Left uncapped, one LightOn loop (CER 11.1 on
a single page) holds the whole difference to t 1.25, which is why a page
counts at most 1. Two of those pages were read by all three files (each
reading the whole page, greedy, at 2304 image tokens): there Xiaomi-OCR-0
keeps none of the furniture (kept 0.00) and pays nothing for it, CER 0.005
where counted whole it would be 0.025, and LightOnOCR-3's 0.130 on
page-3f8eed58 against the body alone is 0.106 with its header and page
number free, the rest its own (it writes the page's one table as two, its
heading twice).

### d1-3B, a decision model: the spike

Liquid AI's d1-3B (2026-10-07, license lfm1.0) is LFM2.5-VL-3B
post-trained to answer typed questions about a state in one forward pass.
It generates no tokens. You give it a state (a string, any JSON value,
pictures) and named questions in the Decision Index schema (`noul`,
`choice`, `score`). It answers with a distribution over each question's
options. Its config is `lfm2_vl`, the architecture of our LFM2.5-VL-3B
file, and the tokenizer and chat template are byte-identical to that
checkpoint's. The spike asks two things: does pinfer reproduce Liquid's
answers, and what does a decision cost on a Pi 5? The product built on it
is the next section.

**What a decision is** (the checkpoint's own prompt.py, runner.py and
api.py, which are the spec):

1. A prompt: the BOS and a user turn. The turn holds the pictures, then the
   state (a string as it is, anything else through `json.dumps(indent=2,
   ensure_ascii=False)`), then `QUESTION:` and the question. Each option
   sits behind a one-token code. Then a "Reply with ... only." line and the
   assistant header.
2. One forward pass to the slot after the header.
3. Each option scores its best token form there (`yes`, `Yes`; `A`, ` A`;
   digits for a score). A softmax over those scores is the answer.

`core/decide.c` (486 lines) is that recipe in C:

- `pn_forward_rows` reads only the option rows of the lm_head. The
  reference's log-softmax over the whole vocabulary subtracts the same
  constant from every option, so the softmax over options does not need it.
- Several questions over one state share one prefill. The context is
  snapshotted after the state and each question runs from the snapshot.
  That is the reference's trunk and branches.
- `pn_dumps_indent` (core/chat_tools.c) is `json.dumps(indent=2)`.
- `pinfer decide model.pnf requests.jsonl` is the spike's front end.

**The converter needed nothing.** `pinfer-tools convert` reads d1-3B as it
reads LFM2.5-VL-3B: the same 707 tensors, names, shapes and types, and a
`q4_k` file of the same size to the byte (2,221,198,720). One thing is wrong for this
model: d1 has no generation_config.json. So the file gets the LFM2 family's
chat sampling defaults (temperature 0.1, repeat 1.05), which a model that
never samples does not use.

**The check** (`tests/decideset.py`, `tests/decidecmp.py`): 152 requests
and 308 decisions.

- The text states are support tickets, reviews, moderation messages, agent
  tool calls and intents, and JSON records written to hit json.dumps'
  corners: floats in both notations, -0.0, integers past 2^53, escapes,
  non-ASCII, empty containers, nesting. The questions cover all three
  types: single and several per state, native letter labels, 32 options
  (two-digit codes), options with no description, a noul with criteria,
  and scores of 2 to 10 levels.
- The pictures are forty CC BY images from tests/visionset.py's set, asked
  their own VQA yes/no and count questions.
- The reference is Liquid's code with trust_remote_code (transformers
  5.20.2) in fp32 on the desktop's RTX 5090, TF32 off.

| pinfer f32 file against Liquid fp32 | decisions | max abs dp | mean KL | top pick |
|---|---|---|---|---|
| rendered prompt, token ids (text) | 112 requests | 0 bytes, 0 ids differ | | |
| text, one question | 55 | 2.8e-4 | 1.5e-8 | 55/55 |
| text, several questions (snapshot) | 160 | 4.5e-4 | 3.3e-8 | 153/153 ¹ |
| pictures, `--image-tokens 2816` | 93 | 1.5e-3 | 3.9e-7 | 93/93 |
| pictures, budget 256 | 93 | 0.18 ² | 2.1e-3 | 93/93 |

¹ Seven more decisions have reference top two within 0.02 of each other,
so they have no top pick to agree with.
² 36 of the 40 pictures give the same ids at 256. The other four are
1024 px scenes, which Liquid's processor tiles (2 to 10 tiles of 512 and a
thumbnail, about 1780 tokens). At budget 256 the engine gives them one
crop. Two of the four answers move by 0.16 and 0.18 with the same pick.
At 2816, the processor's own budget, the engine writes the same tokens.
The tile markers are a run of rows carrying the markers' embeddings, as
for LFM2.5-VL. The answers then match.

**The quant ladder**, on the desktop. Each file is paired against the f32
text on the same `q8_0` tower, at budget 256, over the 308 decisions.
"nll of pick" is the change in −log p of the f32 file's own pick, with t
over decisions: CLAUDE.md's paired-nll rule, read at the answer slot.

| text | file | mean KL | max abs dp | top pick | flips | nll of pick (t) | pi5 s1 | pi5 s6 |
|---|---|---|---|---|---|---|---|---|
| null: same file, -t 16 against -t 7 | | 0 | 0 | 305/305 | | 0 | | |
| scale: Liquid bf16 against Liquid fp32 | | 2.1e-4 | 0.038 | 300/301 | 1, margin 0.08 | +9e-4 (1.31) | | |
| tower `f32` → `q8_0` (f32 text) | 11.3 GB | 1.4e-4 | 0.11 | 301/301 | | +8e-4 (1.30) | | |
| **`q8_0`** | **3330 MB** | **8.3e-5** | 0.030 | **301/301** | **0** | −3e-4 (−0.74) | **5.15 s** | **9.52 s** |
| `q6_k` | 2676 MB | 3.9e-4 | 0.068 | 300/301 | 1, margin 0.05 | +2.5e-3 (2.33) | 5.67 s | 10.51 s |
| `q4_k` (wv, w_down, head `q6_k`) | 2221 MB | 3.0e-3 | 0.25 | 296/301 | 5 | +5.3e-3 (1.51) | 5.51 s | 10.16 s |

`q4_k` flips firm answers. "Is this toxic?" goes from 0.60 to 0.49. A tool
call's main risk goes from 0.59 to 0.35 and is overtaken. Three sentiment
picks with margins of 0.13 to 0.14 flip too. `q6_k` flips one answer, a
0.455/0.404 pair that becomes 0.430/0.431.

On the forty pictures, every arm (and the reference, in fp32 and bf16)
gets 48 of 53 VQA answers right. So the set is too small to separate the
arms by accuracy. The KL is what separates them.

**`q8_0` is the pick.**

- It is the most faithful arm: closer to f32 than Liquid's own bf16 is.
- It is also the fastest on the Pi. A decision is a prefill, and prefill
  is compute-bound, so the int8 dot kernels beat the K-quants' unpacking.
- Its cost is memory. Peak RSS on syl-demo (4 GB) is 3.19 GB on the timing
  set and 3.20 GB with a tiled 1024 px picture, against 2.66 GB for
  `q6_k`. A warm pass still takes 2051 major faults.

**Times.** syl-demo (Pi 5 4 GB, neon-dp, 4 threads, performance governor,
0x0 throughout, 47-70 °C). Each figure is the median of three warm runs
after a discarded one, in one process. The spread is under 1% except where
noted.

| request | tokens | `q8_0` | `q6_k` | `q4_k` | desktop `q8_0` |
|---|---|---|---|---|---|
| s1: 289-token prompt (≈250-token JSON ticket), 1 question | 289 | **5.15 s** | 5.67 s | 5.51 s | 0.40 s |
| s3: the same state, 3 questions | 387 | 7.13 s | 7.82 s | 7.59 s | 0.59 s |
| s6: the same state, 6 questions | 517 | 9.52 s | 10.51 s | 10.16 s | 0.80 s |
| each question past the first (s6 − s1) / 5, ~46 tokens | | **0.87 s** | 0.97 s | 0.93 s | 0.08 s |
| i1: a 640x480 photo, no text, 1 question | 284 | 9.16 s (±1.3 s, paging) | 9.73 s | 9.57 s | 0.83 s |
| i3: the same photo, 3 questions | 335 | 10.21 s | 10.88 s | 10.68 s | 0.88 s |
| a tiled 1024x662 scene, `--image-tokens 2816` | ≈1820 | 66-72 s | 68-69 s | | |
| the same scene at budget 256 | ≈280 | | 9.5 s | | |

At about 56 prompt tokens a second, a Pi 5 takes 5 s for a ticket-sized
decision. Each question past the first costs its own ~46 tokens, about
0.9 s. A picture adds about 4.1 s of encoding: i1 against s1, at nearly the
same token count. The desktop (Ryzen 9 9950X, avx2,
16 threads, quiet) takes 0.40 s for s1.

2026-10-19: the desktop for the reference, the ladder and the desktop
times, syl-demo for the Pi times. Files from pinfer-tools at fed5fa1,
d1-3B at 051bcc46.

### d1-3B, the product: Liquid's answers over TypeSafe's API

The spike above said go. `d1-3b.pnf` is the shipped file: `q8_0` text, head
and tower (the ladder's pick, above), 3330 MB.

```
pinfer decide d1-3b.pnf -q questions.json "I was charged twice"   # one state
pinfer decide d1-3b.pnf -q questions.json - < states.txt          # one per line
pinfer decide d1-3b.pnf -q questions.json --image door.jpg        # a picture as the state
pinfer decide d1-3b.pnf -q q.json "..." --get refund              # 0.93, for a script
pinfer decide d1-3b.pnf < requests.jsonl                          # whole request bodies
pinfer serve  d1-3b.pnf                       # POST /v1/systemone, POST /v1/decisions
```

`questions.json` is the `questions` object of a request. Asked to chat, run
or embed, the file says it is a decision model and names `pinfer decide`
(`PN_KIND_DECIDE`, from the `decide.recipe` param the converter writes for
a d1 checkpoint; the file carries no sampling defaults).

**The answers are Liquid's; the transport is TypeSafe's.** Liquid's code
(the checkpoint's prompt.py, runner.py and api.py) defines what a decision
is and what comes back, and ships no HTTP layer. So the objects are
Liquid's, and the wire they travel on (the endpoint, pictures as assets,
the status codes) is TypeSafe's, read from TypeSafe's own docs (2026-10-19,
Jev 1.13 and 1.14):
[api](https://docs.typesafe.ai/api.md),
[images](https://docs.typesafe.ai/images.md),
[state](https://docs.typesafe.ai/concepts/state.md),
[noul](https://docs.typesafe.ai/primitives/noul.md),
[choice](https://docs.typesafe.ai/primitives/choice.md),
[score](https://docs.typesafe.ai/primitives/score.md),
[advanced](https://docs.typesafe.ai/primitives/advanced.md),
[models](https://docs.typesafe.ai/models.md),
the Python SDK's [exceptions](https://docs.typesafe.ai/sdk/python/api/exceptions.md)
and [assets](https://docs.typesafe.ai/sdk/python/api/types/assets.md),
and the index, [llms.txt](https://docs.typesafe.ai/llms.txt).

What comes back is `system_one`'s return value, `{"answers", "usage":
{"input_tokens", "output_tokens"}}`, each answer exactly as api.py's
`answer()` builds it, keys in its order:

- noul: `{"type", "noul"}`, P(yes);
- choice: `{"type", "choice", "confidence", "probabilities"}`, the pick
  the first highest option, the confidence its probability;
- score: `{"type", "score", "confidence", "probabilities", "legend"}`, the
  score the expected level, the confidence the top level's probability, the
  legend the levels as sent.

tests/decidediff.py diffs that object against Liquid's own `system_one`
(fp32, from the venv): keys and their order at every level, every string,
`usage`, and the floats. On the spike's set in TypeSafe's form (130
requests, 261 answers) and on 20 pictures over 1 MP (101 answers), keys,
order, picks and `usage` are identical. The f32 file's floats are within
1.0e-3 on the set and 2.6e-3 on the pictures (mean KL 6.6e-8 on the set, 5.6e-7 on the pictures, every pick the
same); the shipped `q8_0` file's within 0.053 (mean KL 1.2e-4 and 1.7e-4;
259/261 and 100/101 top levels, the three that move all near-ties in
Liquid's own answer: two scores at 0.438/0.440 and 0.445/0.435, a noul at
0.498). `make
check-full` repeats the text half against tests/decide/system_one.jsonl.

What the wire carries, from TypeSafe's docs:

- The request is `{"state", "model", "questions", "assets"}`, posted to
  `/v1/systemone`. `state` is a string, an object or an array. `questions`
  maps a name to `{"type", "instructions", "criteria"}`. A noul's criteria,
  if given, are `{"true", "false"}`; a choice has 2 to 255 options; a score
  2 to 10 levels. A choice of one is answered too, as Liquid's prompt.py
  and api.py answer it: its option, at probability 1.
- Pictures are `assets`: a reference string mapped to `{"type": "image",
  "format": "png" | "jpg" | "jpeg", "data_base64"}`, the reference written
  where the picture belongs. A whole-string match comes first, then
  occurrences left to right. Keys are not searched. Every asset must be
  referenced (400). A reference is at most 1024 bytes, and all of them 64
  KiB.
- UTF-8 with no BOM, at most 64 levels of nesting in each field, finite
  numbers only: breaking one is a 400. Validation fails with a 422. A prompt
  past the context is a 400 with `max_tokens_exceeded`. TypeSafe documents
  the codes but not the error body, so the body is the server's usual
  `{"error": {"message", "type"}}`.

**Where the answers depart from Liquid's code.** Besides the image budget
(256 by default, below) and the refusals (the list after this one):

- Pictures are decoded by pinfer (core/image.c), where Liquid takes a PIL
  image from its caller. Three things differ from `Image.open` followed by
  runner.py's `convert("RGB")`: EXIF orientation is applied (Pillow's
  `open` ignores it), a transparent pixel is laid on white (`convert`
  drops the alpha and keeps the color under it), and a 16-bit gray PNG
  keeps each sample's high byte (Pillow's `I;16` to RGB clips at 255).
  An opaque, upright, 8-bit picture is the same bytes (tests/imagecheck.py
  holds the reader to Pillow).
- The arithmetic: Liquid runs its PyTorch forward (bf16 by default, as the
  checkpoint's config says; the comparisons here load it in fp32), pinfer
  its own. The readout takes the option logits without the log-softmax
  over the vocabulary, which subtracts the same constant from every option.
  So the probabilities agree to rounding, not bit for bit.
- Several questions on one state run from a snapshot of the prefilled
  state, where Liquid runs a trunk-and-branches tree in one pass with a
  mask. The tokens and positions are the same.

The 1 MP cap is Liquid's: runner.py's `cap_pixels` shrinks a picture over
1024 × 1024 pixels, bicubic, to `int(w·s) × int(h·s)` with `s =
sqrt(1048576 / (w·h))`, and so does `pn_decide_cap_picture`, with Pillow's
filter (core/resize.c). On the 20 pictures over 1 MP at native tiling it
takes `usage` from 17/20 to 20/20 equal and mean KL from 1.6e-3 to 1.7e-4.

**Where the transport departs from TypeSafe.**

- The `model` field is read and ignored, and the answer has no `model` key,
  because `system_one` returns none.
- The answers are Liquid's, not TypeSafe's: `confidence` is the top
  probability (TypeSafe documents a rescaled one), and the keys come in
  api.py's order.
- `output_tokens` is always 0. d1 writes no tokens.
- `box` questions are refused (422). d1 has no box readout.
- d1 reads its pictures at the head of the turn, before the state, as
  Liquid's prompt.py writes them. So a picture referenced in the state goes
  to the head, and its reference text stays where it was written: the
  state is what Liquid's `system_one` would be given, and the pictures its
  `images`. A state that is only a reference is no state. A picture in a
  question's instructions or criteria, which TypeSafe takes, is refused
  (422): d1's prompt has no place for one.
- No `TypeSafe-Danger-Zone-Images` header is needed. A multipart or
  compressed body is a 415, because this server reads neither. The body cap
  is the server's (65 MiB for this file, `pinfer.vision.max_request` in
  /v1/models), not 32 MiB, and a request takes at most 8 pictures (413).
- The CLI also takes `{"type": "image", "path": F}` for a local file. The
  server does not.

**Where TypeSafe and OpenRouter differ.** OpenRouter's pages put the same
body at `/api/alpha/decisions` and add `provider`, `session_id`, `trace` and
`user`. They do not document images. This server answers `/v1/decisions` with
TypeSafe's body and ignores fields it does not know. The image form above is
TypeSafe's, not a guess at an `image_url` part.

**Where pinfer refuses what Liquid's Python accepts.** Each of these is a
request the reference answers from a prompt it was not trained on, so each
gets a clear 400 or 422 instead:

- an unknown `type` (Python reads it as a choice);
- a noul's criteria with one side, or with keys other than `true` and
  `false`;
- a key twice in one object (Python keeps the last);
- `\u0000`, a lone surrogate, invalid UTF-8, or a BOM;
- a score of fewer than 2 or more than 10 levels;
- an empty choice name, or `questions` empty;
- NaN, Infinity, or a number that overflows to it.

tests/decidecheck.c holds each refusal and its message. It also refuses
every truncation of a valid request and survives 20,000 random mutations,
built with ASan and UBSan (`make check-decide-sanitize`; 20,801 requests,
0 failures). The parser follows docs/MEMORY_SAFETY.md: a strict checker
(`pn_json_check`) runs before the parse, every count has a cap, and the
sizes go through `pn_size_add` and `pn_size_mul`.

**The template check.** tests/decideprompt.py runs the checkpoint's
prompt.py, opt-in and from a venv, over 118 requests. These are the text set
plus the forms only TypeSafe's body has: instructions and criteria as
objects and arrays (which Liquid writes as Python's repr), pictures as
assets, non-Latin single-letter labels, and a choice of one. That gives 227
prompts in tests/decide/golden.jsonl. Both checks find 0 differences: `make
check` rebuilds them byte for byte through core/decide.c alone
(tests/decidecheck) and through `pinfer decide --dump-prompt`, token ids
included (check-decide). The converter refuses a prompt.py with any other
hash.

**The image budget: 256.** The question was what the file's default should
be. One option was 256, a single crop. The other was Liquid's native
tiling, which `--image-tokens 2816` reproduces: 2 to 10 tiles of 512 px and
a thumbnail, about 1930 tokens for these pictures.

- The set is 54 pictures that tile, each asked five questions: what kind of
  picture it is, are there people, is it outdoors, is there text, how
  cluttered is it (a 3-level score). Seven VQA questions of their own are
  added, for 277 decisions.
- The reference is Liquid's fp32 at its own tiling.
- The pinfer f32 file at 2816 matches it: mean KL 1.4e-6, 277/277 top
  picks.

| `q8_0` file at | tokens | top pick vs Liquid fp32 native | mean KL | max KL | desktop | Pi 5 |
|---|---|---|---|---|---|---|
| 256 (one crop) | 388 | 271/277 | 7.9e-3 | 0.23 | 1.0 s | 11.5 s |
| 768 | 903 | 273/277 | 4.5e-3 | 0.10 | 2.6 s | 29.8 s |
| 1536 | 1417 | 274/277 | 2.3e-3 | 0.048 | 3.7 s | 43.7 s |
| 2816 (native) | 1931 | 276/277 | 1.6e-4 | 0.0055 | 5.4 s | 65.0 s |

Times are for one picture and its five questions. "Desktop" is the mean
over the 54 scenes. "Pi 5" is the mean over eight of them on syl-demo (one run per budget,
63-70 °C, 0x0). The
tokens column is the first scene's prompt.

256 is the default. It keeps 271 of 277 picks, and every pick it changes is
one the reference made at 0.70 or less. Five of the six are the clutter
score, the most subjective question in the set. The remaining one is
"outdoors", which the reference answered no at 0.67. Native tiling buys back those six
uncertain calls for 5.7 times the time on a Pi 5. That is the same trade
LFM2.5-VL-3B ships at 256 for. `--image-tokens 2816` is there for the user
whose pictures carry small text or fine detail. That is the one thing the
engine cannot see, and the KL column says what it costs to leave it at 256.

**Memory on a 4 GB board** (syl-demo, `q8_0`, page cache dropped, sampled
from /proc every 0.2 s):

- On the timing set, the peak RSS is 3.21 GB. Of that, 216 MB is anonymous
  (the context, activations and the tokenizer) and 2.99 GB is the
  memory-mapped file.
- With a tiled picture at 2816 it is 3.23 GB, 251 MB of it anonymous.
- Neither case touched swap, and the lowest MemAvailable was 3.6 GB.
- File pages are clean and the kernel can drop them, so what the board must
  really hold is the 251 MB. The weights page back in from the card when
  they are needed. A cold run takes 1613 to 1713 major faults.

2026-10-19: the desktop for the reference, the budget arms and the end-to-end
check, syl-demo for the Pi times and the memory. d1-3B at 051bcc46.

### K2-Type-0.9B, a second decision model: recipe 2

IFM's K2-Type-0.9B (Apache-2.0) is K2-Horizon-0.9B fine-tuned to answer
TypeSafe-style questions in one pass. Its config is the base model's to the
byte, so arch/llama.c runs it unchanged. What makes it a decision model sits
beside the weights: `decision_config.json`, `pointer_head.safetensors` and
the `jev/` code. That code is recipe 2 in core/decide.c, and `k2-type-0.9b.pnf`
(`q8_0`, 1046 MB) is the file.

```
pinfer decide k2-type-0.9b.pnf -q questions.json "I was charged twice"
pinfer decide k2-type-0.9b.pnf < requests.jsonl
pinfer serve  k2-type-0.9b.pnf                # POST /v1/systemone, POST /v1/decisions
```

**How it answers.** The prompt is cut by five reserved tokens inserted by
id: `BOS <state> state <q> instructions <opt> option </opt> ... <decide>`.
The state is written by encode.py's `render()`, a YAML-like listing, not
JSON. Each question sees only the state and itself, its positions starting
where the state ends, so pinfer prefills the state once and runs each
question from the snapshot, one question or several. No token is read off
the lm_head: the final-normed hidden state at each `</opt>` and at
`<decide>` goes through the pointer head (a LayerNorm with bias, a 1536 → 256
projection with bias for each side, the dot product over √256, divided by the
fitted temperature 1.478), and a softmax over the options is the answer.

**What the file carries.** The converter writes `decide.recipe 2`, the five
mark ids, `decide.opt_tokens 128` (encode.py reads the first 128 tokens of an
option), `decide.max_state 7168` (serve.py's 8192 less 1024), the head's eps
and temperature, `max_seq_len 8192` (decision_config.json's), and the head's
six tensors in f32 (3.1 MB, as the reference runs them). It refuses an
encode.py, model.py or serve.py with any other hash. It leaves out the
lm_head, which the model never runs. That saves 64256 × 1536 weights, 104.9
MB at `q8_0`: 9.1% of the file. With no head of its own, `pinfer ppl` and
`logits` refuse the file, and `pn_model_load` checks every mark, size and
shape before a request is read (tests/recipecheck.py, 15 cases on a sparse
copy of the file).

**The template check.** `tests/decideprompt.py --golden --recipe 2` runs
encode.py and serve.py's `to_record` from the checkpoint's venv over 120
requests: the text set and the extra cases recipe 2 has. Those are render()'s
corners, a noul with one side or none, a choice of one, a score of 13 levels,
an option past 128 tokens, and text that spells the tokenizer's special tokens.
That gives 230 prompts in tests/decide/golden-k2type.jsonl. The text matches
byte for byte through core/decide.c alone (tests/decidecheck), and the token
ids through `pinfer decide --dump-prompt` (check-decide), with 0 differences.

**Against the reference's own PyTorch path.** That is the checkpoint's jev
code in its venv: the backbone loaded in fp32 on the CPU, 230 decisions on
those 120 requests. Its GPU server runs the backbone in bf16, so the same code
in bf16 is in the table too, as the scale of what the reference itself moves.
The probabilities are pinfer's four places.

| arm | size | top pick | max \|dp\| | mean \|dp\| | mean KL | max KL | desktop, 120 requests |
|---|---|---|---|---|---|---|---|
| reference in bf16 | — | 227/230 | 0.039 | 0.0016 | 1.5e-4 | 5.5e-3 | — |
| pinfer `f32` | 3923 MB | 230/230 | 0.0020 | 0.00005 | ~0 | 2.0e-4 | 151.6 s |
| **pinfer `q8_0`** | **1046 MB** | **226/230** | **0.066** | **0.0029** | **5.5e-4** | **0.016** | **40.5 s** |
| pinfer `q6_k` | 809 MB | 222/230 | 0.193 | 0.0063 | 2.7e-3 | 0.077 | 50.2 s |
| pinfer `q4_k` | 618 MB | 219/230 | 0.235 | 0.0130 | 1.0e-2 | 0.12 | 62.2 s |

**`q8_0` is the pick.** It is the file nearest the reference that is not
f32: 3.6 times the bf16 reference's own KL, against 18 times for `q6_k` and
68 times for `q4_k`. It is also the fastest on the desktop. Every pick it
moves is a near-tie in the reference's own answer: two scores at
0.467/0.460 and 0.245/0.240, a third at 0.334/0.320, and a noul at
0.501. `q6_k` and `q4_k` move a choice's pick as well. The KL is over pinfer's
four places, with a floor of 1e-4. The f32 file comes within 2.0e-3 of the
reference everywhere, so the engine's arithmetic is not where the cost is.
Times are with 8 threads on a desktop shared with two other jobs.

`make check-full` repeats this against tests/decide/k2type_reference.jsonl
(tests/decidediff.py `--marked`). Keys, order, strings, legends and
`input_tokens` are identical, and the floats are within 0.072 with a
tolerance of 0.1. Two derived numbers are read differently there. A score is
compared as a fraction of its range, since its expected level spans 12 on a
13-level score. A score's confidence is set aside where the reference's top
two levels are within 0.02, because it moves with the likeliest level.

**Reading the rows.** A question runs from the state's end in chunks, and
every row of every chunk is kept; the rows at the marks are then read. The
other way is to cut the question at each mark and keep one row. That reads
every weight once per option rather than once per chunk. On 45 of the
requests (93 decisions, `q8_0`, two runs each) it took 53.0 and 36.5 s,
against 24.0 and 15.7 s for chunks, with the same answers to 5e-4. K2-Type's README
example (a choice, a noul and a 4-level score on one state, 91 tokens) takes
273 to 399 ms, ten runs, so about 100 ms a decision. The reference's own code
on the CPU in fp32 takes 1030 ms for it. On syl-demo (a 4 GB Pi 5, 4
threads, performance governor, 48-60 °C, 0x0) it takes 729 to 738 ms over
ten warm runs, about 245 ms a decision, with a peak RSS of 1.04 GB.

**Where it departs from serve.py.** The answers are serve.py's: `{"answers",
"model", "input_tokens", "latency_ms"}`. Each answer is its `answer()`, keys
in its order, every number `round(x, 4)`. A noul's P(true); a choice's pick,
its confidence `(max − 1/K) / (1 − 1/K)` and every option's probability; a
score's expected level, legend, probabilities and `1 − mean |i − mode| / (L −
1)`. The transport and the faults are TypeSafe's, as for d1, where the rules
are the same: the statuses, the duplicate keys, the strict JSON and the
depth caps. The model's own rules take over where they differ. A choice may
have 1 to 255 options, a score 2 to 255 levels, and a noul's criteria either
side, both or none. Beyond that:

- A state over 7168 tokens is a 400 (`max_tokens_exceeded`). encode.py keeps
  the first 7168 and answers from them, an answer from part of the state.
- serve.py packs every question after the state into one sequence of at most
  8192 tokens and refuses (413) a request past it. Here each question is its
  own branch, so the limit is the state and one question within the
  context. A request serve.py refuses for its total may be answered, and
  each answer is the one serve.py gives that question asked alone.
- Missing instructions are a 422, as TypeSafe has it (serve.py reads `""`).
  So are a noul's criteria with keys other than `true` and `false` (serve.py
  ignores them), any asset (the model reads text only), and an unknown type.
  serve.py says 400 for some of these.
- `latency_ms` runs from the parse to the last answer, in pinfer's own
  clock. The probabilities are a softmax in double where serve.py's is
  float32, so they agree to rounding.

2026-10-20: the desktop for the reference, the arms and the checks, syl-demo
for the Pi time.
K2-Type-0.9B at 0648c43.

### d1-2B, typed questions in sets: recipe 3

Liquid AI's d1-2B (lfm1.0) is LFM3-VL-2B post-trained the way d1-3B is,
and further. Beside noul, choice and score it answers typed questions: an
estimate over a range, a multiple choice, a box and boxes, and text read out
of the state. It reads up to 16
questions packed after one state in one forward pass. That is recipe 3,
core/decide_set.c, and `d1-2b.pnf` (`q8_0`, 2045.6 MB) is the file.

```
pinfer decide d1-2b.pnf -q questions.json "I was charged twice"
pinfer decide d1-2b.pnf -q questions.json --image shelf.jpg
pinfer decide d1-2b.pnf < requests.jsonl
pinfer serve  d1-2b.pnf                       # POST /v1/systemone, POST /v1/decisions
```

**How it answers.** The prompt is the checkpoint's prompt.py: a user turn
with the pictures, the state as JSON, each question's block and its answer
slots, then the assistant turn's `<think></think>`. attention.py's
`pack_set` lays the questions out in sets of the file's `decide.set_size`
(16): the state once, then each question, its positions starting where the
state ends. On the 6 full-attention layers of 24 a state row sees every
position and a question's row sees the state and its own question; the 13
convolution and 5 sliding-window layers stay causal over the packed
sequence (`pn_forward_set`). Each answer is read at its named slots the
way api.py reads it, one C function to each Python one, in Python's
arithmetic (`-ffp-contract=off`): a grid's median and central 80%, a box's
edges at their medians and its confidence over 512 Halton draws, the
presence of each of boxes' blocks. The typed answers go through the
checkpoint's calibration.json, which the converter writes as the
`decide.calibration` metadata and the loader checks: at most 64 knots a
table, finite, monotone, exact keys (tests/recipecheck.py, and
tests/decidecheck.c over 40 malformed tables). The converter pins the ten
code files this was checked against by sha256.

**A read** answers with a span of the state. Its two answer slots,
`start:` and `end:`, are each scored against every position of the state
by pointer.py, which has no weights: the dot product of the two final-normed
hidden states over √2048. The positions are the state's tokens that cover
visible text, each mapped back to its characters in the state as prompt.py
writes it, and the BOS, which stands for nothing. Found is 1 − P(the start
is the BOS). At 0.5 or more, the span is the likeliest start and end at most
512 tokens apart. If it overlaps exactly one JSON string, it is clipped to
that string and unescaped, and the answer carries the string's RFC 6901
`path` (`/customer/name`). The answer keeps the text and the span only if
found is still 0.5 or more after the calibration's `found:text` table;
otherwise both are null. A number or a date is read by the same pointer,
and its value is then parsed out of the span by the checkpoint's parsing.py.
pinfer does not port parsing.py yet, so those reads are refused with a 422
that says so. A number with a `range` is an estimate, and is answered. A
spoken question and video are refused too.

**The template check.** tests/decideprompt.py `--golden --recipe 3` runs
prompt.py and `pack_set` from the d1 venv over 137 requests, writing 353
prompts and their sets to tests/decide/golden-d1-2b.jsonl. 13 of the
requests read, and for the 12 of those without a picture it also writes the
positions from pointer.py's `state_positions`. The 13 cover JSON with
escapes and with keys that need RFC 6901's `~0` and `~1`, German, Japanese,
special tokens written in the state, a 3970-character state, a set of 17
questions, empty and blank states, and a picture. `--readouts` runs
api.py's `answer()` over 18 cases of given slot probabilities, writing 66
answers to readouts-d1-2b.jsonl. For the 9 cases that read, it first runs
`pointer.spans` and `StatePositions.read`. tests/decidecheck rebuilds both
files byte for byte; the one exception is a read's found, which it holds to
within 1e-12 of torch's log_softmax. check-decide checks the ids and
positions through the real tokenizer. All of these show 0 differences.

**Against Liquid's own system_one** in fp32 (RTX 5090, TF32 off), keys,
order, strings and `usage` are identical throughout. On 112 text requests,
238 answers in sets of up to 16, the f32 file's floats are within 2.3e-3
(tests/decide/system_one-d1-2b.jsonl, which check-full repeats). Twelve
more requests ask 30 reads among 47 answers. On those, every span, text and
path the `q8_0` file gives is Liquid's, and found is within 1.2e-2 (0.887
against 0.898, a German city). On 16 typed requests with a picture, at
`--image-tokens 1600`, the f32 file's floats are within 1.6e-2 (one boxes
edge, 0.326 against 0.342), and estimates, score levels and box counts are
exact.

**The quantization.** Each arm against Liquid's fp32 on the fixture's first
111 requests (233 answers), and its prose against the f32 file's on the eight
WikiText-2 windows of LFM3-VL-2B's ladder (`pinfer ppl --dump-nll`,
`pinfer-tools nllcmp`). Liquid's own bf16 is in the table as the scale of
what the reference itself moves. Every arm's tower is `q8_0` but the f32
file's, and the fixture reads no picture.

| arm | size | prose | t | mean KL | max \|dp\| | top picks |
|---|---|---|---|---|---|---|
| Liquid's bf16 | — | | | 6.4e-5 | 0.024 | 231/233 |
| pinfer `f32` | 7677.7 MB | | | 8.5e-8 | 0.0023 | 233/233 |
| **pinfer `q8_0`** | **2045.6 MB** | **−0.05%** | **−0.96** | **2.1e-4** | **0.064** | **233/233** |
| pinfer `q6_k` | 1627.1 MB | +1.15% | 10.52 | 9.4e-4 | 0.140 | 230/233 |
| `q4_k`, six classes at `q6_k` | 1475.7 MB | +0.49% | 2.52 | 2.5e-3 | 0.150 | 229/233 |
| the same on d1-2B's imatrix | 1475.7 MB | +2.49% | 13.47 | 1.5e-3 | 0.106 | 230/233 |
| pinfer `q4_k` | 1349.5 MB | +5.59% | 16.73 | 4.9e-3 | 0.197 | 220/233 |

The six classes are LFM3-VL-2B's shipped recipe (`--type q4_k --lmhead q6_k
--promote conv_out,w_down,w_up,wk,wo,wv`); every K build's head is `q6_k`.

**`q8_0` is the pick**, the one arm inside check-full's 0.1. Every K build
moves a noul by more than 0.1 (0.72 in the reference, 0.83 to 0.87 in
them) and flips score levels or picks, where Liquid's own bf16 stays within
0.024 of its fp32 and flips 2 picks of 233; so the reference gives no
ground for a wider tolerance, and `q8_0` flips none. By prose alone every
build but `q4_k` is under the fleet's 3%, and the six-class mix would have
been the pick: for a decision model the answers decide, as for d1-3B and
K2-Type. The importance matrix (`pinfer-tools imatrix`, 32 x 512 tokens of
WikiText-2's test set through `ref_lfm2`, as LFM3-VL-2B's) raised the mix's
prose cost from 0.49% to 2.49% while bringing its answers closer (KL 1.5e-3
against 2.5e-3). That is observed and not explained. WikiText-2 is the
matrix's own corpus, and on LFM3-VL-2B the matrix's builds read better
there than the f32 itself, so it may point at the matrix's path rather than
at d1-2B.

**The image budget is 768 tokens.** Liquid's media.py shrinks a picture to
at most 1638400 pixels, the file's `decide.max_pixels`, which comes to as
many as 1681 tokens on these pictures. Each budget below is set against
Liquid's fp32 at its own size, on the `q8_0` file over 158 requests with a
picture: 54 scenes, 20 photographs over 1 MP and 84 typed requests (518
picks). The encode is the desktop's on one 2048 x 1536 photograph (`pinfer
bench --image`, the median of three), with the time to the first token
after it.

| budget | tokens | mean KL | max \|dp\| | top picks | encode | first token |
|---|---|---|---|---|---|---|
| 256 | 234 | 1.2e-2 | 0.380 | 498/518 | 112 ms | 0.3 s |
| 576 | 540 | 4.8e-3 | 0.286 | 499/518 | 289 ms | 0.7 s |
| 768 | 768 | 1.0e-3 | 0.166 | 512/518 | 460 ms | 1.0 s |
| 1024 | 972 | 4.3e-4 | 0.130 | 511/518 | 661 ms | 1.3 s |
| 1600 | 1564 | 1.7e-4 | 0.057 | 512/518 | 1331 ms | 2.4 s |
| Liquid's own size | 1610 | 9.8e-5 | 0.031 | 513/518 | 1372 ms | 2.4 s |

The scenes and the typed pictures are at their own size by 1024, and
their answers there are those at 1600. Only the 20 photographs over 1 MP
move between 1024 and 1600, and only at its own size does every request's
`input_tokens` equal Liquid's. Paired pick by pick, the picks level off at
768: from 256 it gains 17 and loses 3 (exact p 0.0026), from 576 it gains 16
and loses 3 (p 0.0044), and Liquid's own size gains 3 and loses 2 on it (p
1). On a Pi 5, the same photograph:

| budget | tokens | encode | first token | the photograph's 5 questions |
|---|---|---|---|---|
| 256 | 234 | 1.49 s | 4.2 s | 6.4 s |
| **768** | **768** | **6.56 s** | **15.3 s** | **17.3 s** |
| 1024 | 972 | 9.33 s | 20.4 s | 23.5 s |
| Liquid's own size | 1610 | 22.28 s | 40.7 s | 45.5 s |

That is `pi5a`, the ✦ board, on the ✧ protocol with tree `a3cb422`: 0x0
and 2400 MHz at every checkpoint, 72.5 °C at most. Encode and first token
are the medians of three `pinfer bench --image --no-warm --draft 0 -c 4096`
after one run discarded; the questions are one `pinfer decide` request a
process, the median of three after one discarded. 768 costs 2.7 times
256's wait and saves 62% of the wait at Liquid's own size. LFM3-VL-2B keeps
256 because there only scene text moved with the budget; here the
decisions themselves do. `--image-tokens 1650` gives Liquid's own size and
its exact `input_tokens`, and `--image-tokens 256` is the faster, coarser
setting.

2026-10-28: the RTX 5090 for the reference, the desktop for the arms, the
budgets and the checks, pi5a for the Pi 5. d1-2B at cfe5760f.

### An embedding model is quantized differently, because its output is the vector

For a language model the question is perplexity; for an embedding model the
vector *is* the output and a quantization error lands in it directly. So the
measurement is paired the same way but on the vectors: `tests/stsbcheck.py`
embeds STS-B's 1379 test pairs (2552 sentences) with each file and with the
fp32 checkpoint, and reports Spearman against the human score, the mean
change in a pair's cosine against fp32, and the share of pair-orderings the
fp32 model separates clearly (cosine gap over 0.02) that come out the other
way — the number a retrieval user feels. Qwen3-Embedding-0.6B, four builds
from the same bf16:

| build | file | Spearman (fp32 0.8459) | mean \|Δcos\| vs fp32 | clear orderings flipped | Pi 5, 383 tokens |
|---|---|---|---|---|---|
| **q8_0** | 636.8 MB | 0.8468 | 0.0023 | **0.00%** | 1.77 s, 216 tok/s |
| q6_k | 492.5 MB | 0.8464 | 0.0061 | 0.02% | 2.00 s, 191 tok/s |
| q4_k | 409.3 MB | 0.8530 | 0.0150 | 1.04% | 2.05 s, 187 tok/s |
| q4_1 | 444.1 MB | 0.8368 | 0.0322 | 2.34% | 1.61 s, 238 tok/s |

Spearman alone would have picked q4_k — its +0.007 is inside the statistic's
own noise on 1379 pairs, and the paired columns say what actually happened:
q4_k moves one clear ordering in a hundred and q4_1 one in forty, while q6_k
moves one in five thousand. And the bytes buy no speed: embedding is prefill,
which is compute bound, so the K-quants' dequantization makes them *slower*
on the Pi than q8_0 and q4_1's fused kernel is 10% faster. q8_0 ships; q6_k
is the one to take if 144 MB matters on a 4 GB board running a chat model
beside it; below that the file is trading ranking quality for RAM alone.

**EmbeddingGemma 2** is the other shape of the same question. Its body is
small (270M parameters, 512 wide) and its token embedding is not: 262,144
rows, 143 MB of the 299 MB q8_0 file, of which a passage reads one row per
token. So the embedding table gets its own type (`--embed`), and the
measurement had to get finer, because STS-B's pair cosines cannot tell
these builds apart: with the model's STS prompt on both sides, every build
from q8_0 down to q4_k flips 0.00% of the clear orderings (bare, q4_k
0.05%). The finer instrument is `tests/stsbcheck.py --retrieval`: STS-B's
309 pairs scored 4 or more become queries (with the query prompt) against
all 1,337 second sentences (with the document prompt), and against the
fp32 checkpoint each file reports the share of queries whose top document
is fp32's, the lowest cosine of any vector to its fp32 twin, and the clear
(query, doc, doc) orderings, gap over 0.005, that flip:

| build | file | STS-B Spearman (fp32 0.8750) | top-1 = fp32 | min cos | flipped | Pi 5, 517 tokens |
|---|---|---|---|---|---|---|
| q8_0 | 298.9 MB | 0.8748 | 100.00% | 0.99826 | 0.000% | 977 ms |
| **q8_0, q6_k embedding** | **266.4 MB** | 0.8748 | **100.00%** | 0.99899 | **0.001%** | 977 ms |
| q8_0, q4_k embedding | 231.8 MB | 0.8743 | 99.35% | 0.99207 | 0.064% | 975 ms |
| q6_k | 233.4 MB | 0.8744 | 99.03% | 0.99580 | 0.049% | 1140 ms |
| q6_k, q4_k embedding | 198.8 MB | 0.8739 | 99.35% | 0.99268 | 0.177% | |
| q4_k | 171.8 MB | 0.8711 | 98.71% | 0.97616 | 1.991% | |

(2026-10-08, the desktop for the vectors; `pi5c` for the times, which were
taken before the tanh-GELU kernel and give the relative cost of each type,
not today's speed.) The q6_k table keeps every top document fp32 picks and
flips one clear ordering in a hundred thousand, as q8_0 does, for 33 MB
less; a 4-bit table or a q6_k body moves two or three of the 309 top
documents. Recall happens to rise on those (0.8706 → 0.8770), which is the
point of pairing: on 309 queries a two-query change is not a better model,
it is a different one. The table's type buys no speed, since a passage
reads a few hundred of its rows, and a q6_k body costs 17% because prefill
is compute bound. **The file is q8_0 with a q6_k embedding**, 266.4 MB.

### mmBERT-small, an encoder whose output is every position

mmBERT-small (jhu-clsp, MIT, 140M parameters: a 22-layer ModernBERT body of
42M behind a 256,000-row, 384-wide embedding of 98M) is here to carry
token-classification heads (docs/token-classification.md), so what a
quantization moves is every position's state, and the instrument is the one
the model was trained on: masked-token nll. `tests/mmbertquant.py` masks 15%
of 468 sequences of Belebele's FLORES passages, 12 in each of 39 languages
(zho_Hant standing in for Cantonese, which Belebele lacks), BERT's way
(80% `<mask>`, 10% a random token, 10% left), with the same masks for every
file. It scores 29,272 tokens through the checkpoint's own MLM head in fp64,
the same head for every file (the decoder is never quantized), paired
against the f32 file. That head on the f32 file's states is within 4.2e-5
nll of transformers'. An unmasked pass over a quarter of the sequences gives
each position's cosine to f32, split into **word-initial content** (a piece
that starts a word and holds a letter, the positions the heads read: 23,275)
and **the rest** (punctuation, continuations and `<bos>`, 26,970).

| build | file | Δ nll vs f32 | t | word-initial: min cos, p1, <0.99 | the rest: min cos, p1, <0.99 |
|---|---|---|---|---|---|
| f32 | 571.9 MB | | | | |
| f32, fp16 K/V | 571.9 MB | -0.0000 | -1.11 | 0.9995, 1.0000, 0.00% | 0.9955, 1.0000, 0.00% |
| **f32, q8_0 embedding** | **285.2 MB** | **+0.0002 ± 0.0001** | **+1.60** | **0.8918, 1.0000, 0.02%** | **0.7687, 0.9999, 0.13%** |
| the same, fp16 K/V | 285.2 MB | +0.0002 ± 0.0001 | +1.64 | 0.8864, 1.0000, 0.03% | 0.7535, 0.9999, 0.12% |
| q8_0, f32 embedding | 448.8 MB | +0.0032 ± 0.0005 | +5.93 | 0.1415, 0.9988, 0.14% | 0.0879, 0.9943, 0.80% |
| q8_0 | 162.1 MB | +0.0041 ± 0.0006 | +7.34 | 0.0377, 0.9987, 0.18% | 0.0769, 0.9944, 0.82% |
| q8_0, fp16 K/V | 162.1 MB | +0.0043 ± 0.0006 | +7.64 | 0.1994, 0.9987, 0.19% | 0.0222, 0.9934, 0.85% |
| q8_0, f32 activations | 162.1 MB | +0.0017 ± 0.0003 | +4.91 | 0.4529, 0.9995, 0.13% | 0.2319, 0.9981, 0.57% |
| q8_0, q4_1 embedding | 117.0 MB | +0.0181 ± 0.0013 | +13.78 | 0.0922, 0.9940, 0.42% | -0.0596, 0.9673, 1.58% |
| q4_1 | 97.8 MB | +0.3104 ± 0.0063 | +48.99 | 0.0009, 0.9105, 98.71% | -0.0917, 0.0684, 92.27% |

(2026-11-18, the desktop, tree 48168b8; "f32 activations" is `PN_NO_I8=1`,
"fp16 K/V" `PN_KV16=1`. The f32-activation variant of each other build moves
it by the same amount and passes nothing either: q8_0 with an f32 embedding
+0.0015, t +4.63; with a q4_1 one +0.0147, t +12.09; q4_1 +0.3071, t +48.55.)
The K-quants are not on the list: 384 and 1152 are not multiples of their
256-wide blocks.

The table tolerates q8_0 and the body does not. Every q8_0 body fails |t| < 2,
with the int8 activations or without, and the positions it wrecks are the
massive-activation ones (".", " the", "。"). The rest column carries them.
One word-initial position in five hundred falls below 0.99, against one in
five thousand for the q8_0 table on an f32 body. A 4-bit table costs ten times
the nll a q8_0 body does. **The file is the f32 body with a q8_0 embedding,
285.2 MB**, the one quantized build that passes. That is nearly three times
the 100 MB the use was budgeted, and nothing near 100 MB comes close. q8_0
at 162.1 MB, +0.33% nll, is the build to try if the size binds. Its speed on
a board against q8_0 is not measured.

The pick is provisional: masked-token nll is a proxy for the heads, and the
word is the fine-tune's F1 through each file. An f32 body keeps K and V in
fp32 too (`kv_f32`, tools/pinfer_tools/convert.py). On this file the nll
cannot tell the two caches apart, but through the fp16 cache the f32 file
fails transformers parity (tests/mmbertcheck.py: all 17 cases, median
rms_ratio 131, against 0.33). On a q8_0 body the fp16 cache costs +0.0002
± 0.0005, t +0.42, so quantized bodies keep it. `make check` holds the file
to transformers' states on four cases (tests/mmbertstates.py: min cosine
0.996516, mean 0.999964; floors 0.99 and 0.9995, which q8_0's 0.841784 and
0.997423 fail).

**Equalization, a 16-bit body, a trimmed table, and what each costs in
speed** (2026-11-18, same harness, masks and f32 reference). Where the q8_0
error comes from: the activation feeding w_down, calibrated on wmt24pp with
tests/mmbertcalib.py, peaks at 14,160 at layer 11 channel 106 (on `<bos>`)
and at 5,902 at layer 18 channel 370. Every other layer's peak is under 92,
and every other fold point's under 62. Layer 18's channel is graded. On
punctuation and function words it runs anywhere from 118 to 3,515, and the
positions q8_0 breaks are mostly the middle of that range (`▁that` 118, `、`
122, `が` 221). There, layer 18's gate amplifies whatever error the
quantized layers below handed it. Keeping layers 11 and 18 at f32 does not
help, and keeping layers 0-10 at f32 barely does.

`convert --equalize` (tools/pinfer_tools/convert.py, ModernbertFold) folds
SmoothQuant scales into the weights: the norms ahead of Wqkv and Wi, V's
rows ahead of Wo, and the GeGLU's linear half ahead of w_down. Layer 0's
Wqkv is skipped, because it reads the residual itself and has no norm to
fold into. The scales are powers of two, so the equalized f32 file gives
the f32 file's bytes (multi_512, ja_129 and code_257 checked). At α 0.6 it
scales layer 11's w_down channel 106 by 512 and layer 18's channel 370 by
256. Nothing else moves by more than 32.

| build | file | Δ nll vs f32 | t | word-initial <0.99 | the rest <0.99 |
|---|---|---|---|---|---|
| q8_0 (from the table above) | 162.1 MB | +0.0041 | +7.34 | 0.18% | 0.82% |
| q8_0, equalized α 0.5 | 162.1 MB | +0.0022 ± 0.0004 | +5.15 | 0.15% | 0.67% |
| **q8_0, equalized α 0.6** | **162.1 MB** | **+0.0013 ± 0.0004** | **+3.11** | **0.11%** | **0.66%** |
| q8_0, equalized α 0.65 / 0.7 / 0.85 | 162.1 MB | +0.0027 / +0.0026 / +0.0028 | +6.51 / +5.85 / +5.91 | 0.13-0.18% | 0.68-0.78% |
| q8_0, equalized α 0.5, f32 activations | 162.1 MB | +0.0006 ± 0.0003 | +2.39 | 0.09% | 0.50% |
| the same at α 0 / 0.25 / 0.6 / 0.7 | 162.1 MB | +0.0050 / +0.0010 / +0.0007 / +0.0013 | +6.47 / +3.43 / +2.54 / +4.53 | 0.10-0.14% | 0.49-0.68% |
| q8_0 + q4_1 table, equalized α 0.5 | 117.0 MB | +0.0155 ± 0.0013 | +12.21 | 0.40% | 1.47% |

Equalization halves q8_0's cost or better, and no build passes. The α curve
is jagged: the rounding moves in steps, and a few switching positions set
the score. So 0.6, the default, is the best of the draws, not an optimum. On
f32 activations the closest is t +2.39. f32 activations exist only as the
`PN_NO_I8` diagnostic, not as a property of a file, and they cost the int8
path's speed (below). A 4-bit table fails whatever the body does.

There is no 16-bit body to try. pnf's bf16 is a reserved type with no row
layout (core/pnf.c), and it has no f16.

A trimmed table (docs/mmbert-vocab-trim.md, tests/mmberttrim.py) fails
further still. At 131,072 rows (54.5 MB at q8_0, an all-q8_0 file of about
99 MB) it is +0.0452, t +14.92, with 8.13% of word-initial positions under
0.99. Dropping 2.48% of the eval's tokens, split along their merge paths,
moves every position that reads them.

Speed of 512 tokens through the encoder (`pinfer bench`, which times
pn_encode_states on a file without heads; page cache dropped, the file read
once, one discarded run, the median of five; peak RSS of a 512-token
`embed --dump`, /usr/bin/time, KiB):

| build | pi5c, 4 threads | pi5c, 1 | 9950X, 16 | 9950X, 1 | peak RSS pi5c / 9950X |
|---|---|---|---|---|---|
| f32 body, q8_0 table (the file; fp32 K/V) | 425.5 tok/s | 113.2 | 4,772.8 | 726.8 | 225,328 / 288,956 |
| the same through the fp16 cache (`PN_KV16=1`) | 449.8 | | 6,008.5 | 739.5 | |
| **q8_0 as convert writes it** (equalized or not; fp16 K/V) | **1,717.6** | **504.0** | **13,937.0** | **2,855.2** | **100,736 / 166,332** |
| q8_0 with fp32 K/V (the round-1 file) | 1,399.6 | 415.9 | 8,919.6 | 2,817.8 | 106,928 / 168,696 |
| q8_0, f32 activations (fp32 K/V) | 417.0 | 111.7 | 4,731.5 | 740.7 | — / 168,652 |

(pi5c: 4 GB Pi 5, gcc 12.2, neon-dp, 40-47 °C. 9950X: the desktop under
WSL, tree 0781846, 14:17 with the load under 2; 16 threads is one per core,
and 32 varied by up to 2.3x within a build's five runs. Spread is under 3%
except one 16-thread run.) The int8 path through the fp16 cache is 4.0x the
file's speed on the Pi and 2.9x on 16 cores of the 9950X, and f32
activations give all of it back. The fp32 K/V attention (core/forward.c,
attn_f32_worker) costs 2% on one core and 6% on the Pi's four, but 26% on the
9950X's sixteen for the f32 file and 47% for q8_0. It parallelizes worse
than the fp16 path, and the f32 file still needs it for transformers parity
(0/17 cases through fp16). The NEON path runs mmBERT correctly:
tests/mmbertstates.py on pi5c reads min cosine 0.996515 and mean 0.999964,
and tests/mmberttok.py has 0 of 1134 strings disagreeing.

So the passing file is still the f32 body, 285.2 MB, and nothing under
100 MB passes. The equalized q8_0 file, `convert --type q8_0 --equalize
tests/mmbert/actmax.npz` (162.1 MB), is +0.10% nll at 4.0x the speed on the
Pi, and it is the one to put beside it in the fine-tune's F1. Both picks stay provisional until
that F1 exists. Recalibrate on the fine-tuned checkpoint (tests/mmbertcalib.py
CKPT WMT24PP OUT.npz): the maxima belong to the weights.

**The shipped file now runs on the fp16 cache** (2026-11-18, later the same
day). fp32 K/V was there for the parity gate, and the nll never asked for it:
the f32 file through fp16 is -0.0000, t -1.11 (the first table), while the
fp32 attention costs 26% at 16 threads. So `convert` writes `kv_f32` only
with `--kv-f32`, and only the reference build that check-mmbert-convert holds
to fp64 transformers takes it. Re-converted, mmbert-small.pnf has the same
payload (23c45135, 285,209,664 bytes) without the param. Against
transformers' states it reads min cosine 0.997381 and mean 0.999970
(tests/mmbertstates.py; on fp32 K/V it was 0.996516 and 0.999964), the
floors unchanged. Its speed: pi5c 449.4 tok/s at 4 threads and 118.8 at 1,
peak RSS 220,992 KiB; the 9950X 6,068.1 at 16 threads and 749.5 at 1, peak
RSS 286,652 KiB. The equalized q8_0 file is 3.8x that on the Pi and 2.3x on
16 cores.

**pktito's int8 layout: a weight scale a row** (2026-11-19, tree 481276e,
tests/mmbertpk8.py). The tagger is to ship in libpktito, whose int8
(PK_Q8, ~/libpktito-main/backend/kernels.h) has one f32 weight scale per
output row where q8_0 has an fp16 one per 32 inputs. Its activations are
int8 in blocks of 32 as here. Its embedding would be PK_Q8R, the same
per-row rounding. Nothing in pinfer runs that layout, so the script
emulates it in numpy: the converter's rounding (pkf.quantize_q8: scale
max|w|/127 in float64, q = rint), pk_k_quantize's activations (rint of
x·127/amax), exact int32 block sums, the fmaf chain over blocks, then ×
the row scale. The rest of the forward is f32 with f32 K/V. pinfer's q8_0
is emulated the same way, from quant.quantize_q8_0 and backend/ref's
arithmetic, so the two layouts are compared like for like. The emulation is
held to pinfer first (`mmbertpk8.py check` and the full runs). The f32 build
is within 8.7e-5 nll of pinfer's f32 file on every one of the 29,272 tokens,
and its states are within cosine 0.9999998 of transformers'. Equalized at
α 0.6 it gives the f32 build's bits. The equalized q8_0 emulation, paired
against pinfer's own equalized q8_0 file (fp32 K/V, the +0.0013 row above),
is +0.0004 ± 0.0003, t +1.27. Same harness, sequences, masks and MLM head as
above, paired against the emulated f32:

| build (body / table / α) | Δ nll vs f32 | t | Δ vs q8_0 eq, paired | t | word-initial <0.99 | the rest <0.99 |
|---|---|---|---|---|---|---|
| q8_0 / q8_0 / 0.6 (pinfer's B, emulated) | +0.0017 ± 0.0004 | +4.05 | | | 0.12% | 0.64% |
| q8_0 / PK_Q8R / 0.6 | +0.0019 ± 0.0005 | +4.09 | +0.0002 ± 0.0004 | +0.35 | 0.14% | 0.67% |
| PK_Q8 / PK_Q8R / 0.6 (the design's B) | +0.0064 ± 0.0007 | +8.68 | +0.0047 ± 0.0008 | +5.91 | 0.22% | 1.10% |
| PK_Q8 / PK_Q8R / none | +0.0055 ± 0.0007 | +8.04 | +0.0038 ± 0.0008 | +4.85 | 0.21% | 0.95% |
| PK_Q8 / q8_0 / 0.6 | +0.0054 ± 0.0007 | +7.55 | +0.0037 ± 0.0007 | +4.93 | 0.20% | 1.05% |
| PK_Q8 / PK_Q8R / 0.3, 0.35, 0.5 | +0.0035, +0.0039, +0.0040 | +5.87, +6.60, +6.16 | +0.0018, +0.0022, +0.0023 | +2.56, +3.18, +3.12 | 0.17-0.21% | 0.88-0.95% |
| **PK_Q8 / PK_Q8R / 0.4** | **+0.0032 ± 0.0006** | **+5.44** | **+0.0015 ± 0.0007** | **+2.20** | **0.15%** | **0.92%** |
| PK_Q8 / q8_0 / 0.4 | +0.0031 ± 0.0006 | +5.63 | +0.0014 ± 0.0006 | +2.24 | 0.20% | 0.90% |
| PK_Q8, w_down q8_0 / PK_Q8R / 0.6 | +0.0031 ± 0.0005 | +5.97 | +0.0014 ± 0.0006 | +2.50 | 0.14% | 0.82% |
| the same at 0.4 | +0.0034 ± 0.0005 | +6.39 | +0.0017 ± 0.0006 | +2.73 | 0.19% | 0.81% |

The per-row table holds. PK_Q8R against q8_0's per-32 table is +0.0002,
t +0.35, on the q8_0 body, and +0.0001, t +0.17, on the α 0.4 per-row body.

The per-row body does not hold at the converter's α. At 0.6 it costs nearly
four times what q8_0 does, and more than no equalization at all. The fold
multiplies layer 11's w_down column 106 by 512 and layer 18's column 370 by
256. A per-32 scale confines that column to its own block. A per-row scale
lets it set the step of the whole row, and the rest of the row loses its
precision. At α 0.4, which moves less of the outlier into the weights, the
per-row body comes to +0.0015 ± 0.0007 over q8_0, t +2.20. The curve is as
jagged as q8_0's (0.3 to 0.5 spans +0.0032 to +0.0040), so 0.4 is a draw
and not an optimum. The remaining gap is not in one matrix. w_down alone
per 32 helps at α 0.6, which is where the fold made it wide, and does not
help at 0.4 (+0.0034). A block-scaled kernel for w_down only would not
recover it.

On the tagger it reads the same way (~/pktito-speakernames,
runs/2026-11-19-ft0-fomc, equalization recalibrated on that checkpoint with
tests/mmbertcalib.py: D l11 ch106 13,804, l18 ch370 5,924). Argmax flips
against transformers fp32 are counted as that repo's eval/quant_eval.py
counts them: span over labeled words, relation over words in a gold span.
Two held-out texts were used, 200 of train/data.py's chunks each. Hansard
(seed 0) was neither trained on nor scored before. Supreme Court chunks
(seed 1) were not trained on, and mostly differ from the seed-0 draw already
scored. head.dense is PK_Q8 in the pktito rows, as the design has it, and
f32 in q8_0's, as pinfer's converter writes it:

| build | Hansard span flips / 72,679 | max logit diff | Supreme Court span flips / 71,563 | relation flips / 663 | max logit diff |
|---|---|---|---|---|---|
| f32 emulation | 0 | 0.002 | 0 | 0 | 0.003 |
| q8_0 / q8_0 / 0.6 | 3 | 4.99 | 7 | 10 | 6.16 |
| PK_Q8 / PK_Q8R / 0.4 | 3 | 6.79 | 15 | 12 | 8.89 |
| PK_Q8 / PK_Q8R / 0.6 | 2 | 12.10 | 18 | 17 | 8.57 |

(Hansard's 200 chunks hold only 14 words in a gold span, so relations go
unmeasured there. On Hansard, head.dense in f32 rather than PK_Q8 is 2
flips and 6.56 at α 0.4. Unequalized PK_Q8 is 2 flips and 8.78.) Per-row
flips about twice as many labels as q8_0 where the model is unsure. That is
still 0.02% of words, and too few flips to rank the two on their own.

So per-row is close to B but measurably worse. Retuned to α 0.4, per-row
closes two thirds of its gap to q8_0. Paired directly against q8_0 at α 0.6
on the same masks, it is +0.0015 ± 0.0007 (95% CI +0.0002 to +0.0028), t
+2.20. Against the per-token nll of pinfer's own equalized q8_0 file it is
+0.0019 ± 0.0007, t +2.90. That is about +0.15% nll and twice the span flips
where the model is unsure. Matching the B that was measured needs a
block-scaled weight kernel across the whole body, not only w_down. Whether a
gap that small is worth such a kernel is for the fine-tune's paired F1 to
say. A per-row file should take α 0.4, the measured best here, not the
converter's 0.6 for q8_0. The table is fine per row. The
emulation is pktito's contract for the products and the table only. Its
LayerNorms, softmax and GELU are numpy's float32 rather than pktito's
16-lane sums and its own exp, and they are held to fp32 rounding, not bit
for bit. Its fmaf is a float64 multiply-add rounded once to f32, which
differs from a true fmaf only on a double-rounding tie, about once in 2^29
operations. Activations are quantized in blocks of 32 for every matrix. A
pktito build that takes a whole row as the block for any of them would do
worse than this.

### A quantizer of our own, and what it changes

The section above ended by saying rule 3 wanted replacing, and the case for a
K-quant encoder was that 4.5 bits with a real scale search would be smaller
than `q4_1` and better. It was built the same day (`tools/pinfer_tools/kquant.py`:
llama.cpp's `make_qkx2_quants` and `make_qx_quants`, vectorized over every
sub-block of a tensor in numpy) and it is gated the way everything here is —
against a file whose answer we already know. K2-Horizon-0.9B is the one model
with an f32 baseline *and* a vendor Q4_K_M made with an importance matrix:

| K2-Horizon-0.9B | file | vs f32 | t |
|---|---|---|---|
| our `q4_1` from bf16 | 719.0 MB | +12.34% | 6.78 |
| **ours, `--type q4_k`**, scale search only | 696.3 MB | +3.33% | 4.51 |
| **ours, `--type q4_k --imatrix`** | 696.3 MB | **+1.24%** | 2.49 |
| the vendor's imatrix Q4_K_M, kept whole | 665.1 MB | +2.05% | 3.64 |

Paired against the vendor's file directly, ours is **−0.79%, t −1.73:
indistinguishable.** The encoder matches llama.cpp plus their calibration on
their own model. The 31 MB it spends over them is a choice, not a cost: we
carry `wv` and `w_down` at Q6_K on every layer where Q4_K_M does half of them.

The importance matrix is `pinfer-tools imatrix`: the mean squared input
activation per column of every matrix, collected by the float64 reference
running the *bf16 checkpoint* over a calibration text (32 chunks of 512 tokens
of wikitext-2 — never the text perplexity is measured on). It is where the
sensitivity the class splice found actually lives: on K2's `l0.w_down` the
most important input column carries **286× the median**, which a per-block
absmax scale cannot see and an activation-weighted search can. It is also
llama-arch only, because that is the arch the reference has; Qwen3.5 and
Spark get the scale search without it, which on K2 was three quarters of the
gain.

**And it settles Granite 4.0-350m**, the model that started all of this:

| Granite 4.0-350m | file | vs f32 | t |
|---|---|---|---|
| `q4_1` from bf16 | 267.8 MB | +44.81% | 14.82 |
| `q4_1 --promote wv,w_down` | 296.7 MB | +12.48% | 7.72 |
| `--type q4_k --imatrix` | **244.3 MB** | +3.91% | 3.24 |
| **`--type q6_k --imatrix`** | **291.6 MB** | **−0.08%** | **−0.17** |
| `q8_0` | 377.0 MB | +0.15% | 0.57 |

(The first pass of this table read +9.78% and +1.97% for the two K rows and
+0.33% for `q8_0`; those were taken with the fold bug described in the next
section, and these are the rebuilt numbers.) Granite is still about 3× as
sensitive as K2 at 4.5 bits — 3.9% against 1.2% — so its floor there is
higher, and the rung between is the one that fits: **all-Q6_K from bf16 is
indistinguishable from f32 at 77% of `q8_0`'s bytes**, and it strictly
dominates the promoted `q4_1` build, being smaller *and* better by two orders
of magnitude. That is the file that ships for it now, and the ladder every
remaining `q4_1` model is measured against: `q4_k`+imatrix, `q6_k`+imatrix,
`q8_0` — pick the smallest whose cost is acceptable, per model, never by
format.

**The whole fleet through that ladder**, the day after. Each model against
its own `q8_0` (or f32) built from the same checkpoint, both K rungs built and
measured, the smaller taken wherever it costs under about 3%:

| | shipped before | ships now | vs `q8_0`/f32 | t | the rung not taken |
|---|---|---|---|---|---|
| Granite 4.0-350m | `q8_0` 377.0 MB, +0.15% | **`q6_k`+im 291.6 MB** | −0.08% | −0.17 | `q4_k`+im 244.3, +3.91% (+2.82% rebuilt, below) |
| Qwen3.5-0.8B | `q4_1` 591.3, +6.52% | **`q6_k` 626.8** | +0.31% | 0.93 | `q4_k` 522.1, +3.39% |
| Qwen3.5-2B | `q4_1` 1410.6, +6.85% | **`q6_k` 1555.3** | +0.80% | 2.72 | `q4_k` 1281.2, +4.61%; no qwen35 imatrix |
| Qwen3.5-4B | `q4_1` 2929.3, +4.85% | **`q4_k` 2752.6** | +2.33% | 3.06 | `q6_k` 3471.7, −0.01% — too big to stay cached on a 4 GB board; no qwen35 imatrix |
| Granite 4.0-1b | promoted 1277.9, +4.49% | **`q4_k`+im 1071.1** | +2.11% | 2.09 | `q6_k`+im 1341.5, +0.78% |
| Llama-3.2-1B | promoted 1017.2, +3.76% | **`q4_k`+im 841.5** | +2.29% | 3.32 | `q6_k`+im 1018.8, +0.48% |
| SmolLM2-1.7B | promoted 1335.4, +4.11% | **`q4_k`+im 1119.9** | +2.42% | 2.63 | `q6_k`+im 1405.4, +1.83% |
| Spark-X2.5-1.7B | `q4_1` 1189.8, +5.73% | **`q6_k`+im 1405.7** | +0.19% | 0.31 | `q4_k`+im 1140.8, **+16.45%** — no 4-bit Spark is shippable, below |
| Spark-X2.5-4B | `q4_1` 2725.6, +4.26% | **`q4_k`+im 2676.0** | +4.33% | 3.95 | `q6_k`+im 3381.6, +0.64% — too big to stay cached on a 4 GB board; no 4-bit rung under 3%, and this one is the `q4_1` to the digit (t 0.05) |
| Nemotron 3.5 Bolt E4B | new, 2026-10-23 | **`q6_k`, table `q4_k`, 5406.8** (+184 MB tower) | +0.54% | 1.54 | E4B's `w_up` at `q4_k`, 5122.9: +1.34%, t 3.83 (its own chats, above) |
| Spark-X2.6-4B | new, 2026-10-22 | **`q4_k` 2676.0**, scale search only | +0.53% | 0.43 | `q4_k`+im, same bytes: −4.46%, t −3.56, and −8.17% on SPEC.md — told apart from its `q8_0`, below; `q6_k`+im 3381.6, +0.17% |
| SmolLM3-3B | promoted 2413.8, +0.72% | **`q4_k`+im 2021.8** | +1.08% | 1.25 | `q6_k`+im 2527.9, −0.14% |
| Llama-3.2-3B | promoted 2532.6, +1.45% | **`q4_k`+im 2118.6** | +0.29% | 0.53 | `q6_k` 2640.9, −0.39%; scale search only, same bytes: +0.99% |
| Granite 4.2-3b | promoted 2792.8 | **`q4_k` 2357.7** | −7.11% vs its plain `q4_1` | −4.06 | `q6_k` 3005.2: +0.55% *against* the `q4_k`, t 0.55; `q4_k`+im, same bytes: +0.67%, t 0.67 |
| K2-Horizon-3.7B | `q4_1` 3168.3 | **`q4_k`+im 3285.3** | −12.89% vs its plain `q4_1` | −9.58 | `q6_k` 4156.2: +0.24% *against* it, t 0.41 — 8 GB board only |
| Granite 4.2-8b | `q4_1` 5678.1, +6.59% | **`q4_k`+im 5638.7** | +4.38% | 3.55 | `q6_k` 7215.3, +1.95% — 8 GB board only; scale search alone +6.84%, the `q4_1` again |
| Qwen3.5-9B | `q4_1` 6072.0, +6.20% (rebuilt with its head) | **`q4_k` 5754.0** | +3.17% | 4.20 | `q6_k` 7374.4, +0.25% — 8 GB board only; no qwen35 imatrix |
| K2-Horizon-7B | new, 2026-10-20 | **`q4_k`+im 5840.1** | +1.53% | 2.98 | `q6_k`+im 7389.4, −0.03% (t −0.09) — too much file for an 8 GB board; `q8_0` 9568.8 |
| MiMo-V2.6-Distill-Qwen-9B | new, 2026-09-22 | **`q4_k` 5754.0** | +1.96% | 1.88 | `q6_k` 7374.4, −0.05% — 8 GB board only; no qwen35 imatrix |
| LFM3-1.7B | new, 2026-10-28 | **`q4_k`+im 1147.9** | +2.53% vs f32, over 45056 positions | 16.78 | `q6_k`+im 1425.5, +0.25%; the vendor's QAD-Q4_0 1047.6, +4.96% ([below](#lfm3-17b-where-the-vendors-qad-file-is-not-the-one-to-repack)) |
| LFM3-VL-2B | new, 2026-10-28 | **`q6_k`, `w_gate`, `conv_in` and `wq` at `q4_k`, +im, 1475.7** (202 MB of it the tower) | +2.14% vs f32 text, after a picture | 8.10 | `q6_k` 1627.1, +0.49%; `q4_k`+im 1349.5, +5.01% ([above](#lfm3-vl-2b-measured-on-what-it-is-for)) |
| Aion-1.0-Instruct-2.3B | `q4_k`+im 1534.6, −0.47% (t −4.45), the ladder's pick, 2026-11-23 | **`q6_k`+im 1882.8**, on GSM8K | −1.68% vs f32, over 44843 positions | −19.42 | the `q4_k`+im it replaced: 4.9 points worse on GSM8K strict and 2.8 worse on flexible; `q4_1` 1615.0, +11.38% ([below](#aion-10-instruct-23b-where-the-k-quants-read-better-than-the-checkpoint-and-gsm8k-picks-q6_k)) |
| Ling-3.0-tiny | new, 2026-11-27 | **`q4_k`, `v_b`/`w_down` and head at `q6_k`, 4534.2**, on GSM8K | −0.02% vs `q8_0` (nll runs backwards here) | −0.05 | `q6_k` 6504.5 and `q4_k` with `exp_down` at `q6_k` 5135.8: level on GSM8K flexible ([below](#ling-30-tiny-where-nll-runs-backwards-and-gsm8k-picks-q4_k)) |
| LFM2.5-24B-A2B | new, 2026-12-02 | **`q4_k`+im 13590.1**, on GSM8K | not measured | · | `q8_0` 25490.5 and `q6_k`+im 19686.2: level on flexible, better on strict, and neither fits 16 GB ([below](#lfm25-8b-a1b-an-lfm2-block-with-experts-matched-to-transformers)) |

"+im" is the importance matrix, and it reached every llama-arch model up to
SmolLM3-3B: all of them under 2.5% at 4.5 bits, each smaller than the promoted
`q4_1` it replaced. The three 3B+ files were first built without one, outside
this workstation's harness, whose memory watchdog would not let the float64
reference finish on a 3B checkpoint (the reference streams its weights from
the memmap'd checkpoint, so it is the watchdog's pressure metric, not memory,
that stops it); their imatrices were then collected in a plain terminal and
each rebuilt. Two had already come in at the floor: Llama-3.2-3B's scale
search alone was +0.99% against its `q8_0` and the imatrix took it to +0.29%
(t 0.53; the two builds are within noise of each other), and Granite 4.2-3b,
which has no `q8_0` baseline (the same watchdog), cannot be told from its own
`q6_k` — and its imatrix build cannot be told from the scale search either
(+0.67%, t 0.67, on the wrong side of zero), so the scale-search file stays:
a model already at its floor has nothing left for an imatrix to buy.
K2-Horizon-3.7B was where the missing imatrix showed: without one
its `q6_k` was 4.2% better than its `q4_k` (t −5.23). The imatrix was then
collected in a plain terminal, where no watchdog runs and the reference's
memory is a few hundred MB because it streams the checkpoint, and the rebuilt
`q4_k`+im is **−4.01% against the scale-search build (t −4.99) and +0.24%
against the `q6_k` (t 0.41)**: the 4.5-bit file reached the 6.5-bit one, at
the same bytes as before. That is the file that ships, 13% better than the
plain `q4_1` for 4% more bytes where the promoted `q4_1` had wanted 23%.
Under 1B, `q6_k` is lossless and still small, so
that is the rung there; SmolLM2-135M and 360M cannot take a K type at all
(their columns are not a multiple of 256) and stay `q8_0`. Qwen3.5 gets no
importance matrix yet because the reference that collects it is the llama
one. Without one, the four Qwen3.5 sizes put their scale-search `q4_k`
at +3.39%, +4.61%, +2.33% and +3.17% from 0.8B to 9B, so the 0.8B and 2B
take `q6_k`, the 4B's `q4_k` is under the line, and the 9B takes `q4_k` over
it because 7.4 GB of `q6_k` leaves an 8 GB board no room.
Spark got its own that evening, through `ref_spark` (which also fixed a
bug that had stopped the spark reference reading any checkpoint), and it
answered the open question the wrong way round: **the imatrix makes Spark's
`q4_k` worse**, +12.06% → +16.45% against q8_0 (t 2.45 between the two
builds), while the same matrix takes its `q6_k` from +0.75% to **+0.19%** at
identical bytes. A class splice says why no promotion had helped: with all of
attention at 4 bits and the MLP at Q6_K the cost is +12.02%, the other way
round +7.01%, and the two are nearly additive in nats — Spark is broadly
sensitive to sixteen levels, not to one tensor class, and at sixty-four it is
fine. So it ships `q6_k`+im and is the one model in the fleet with no 4-bit
build worth having. Its 4B sibling, measured on 2026-09-23, says the same
thing at a size where `q6_k` no longer fits the board: scale-search `q4_k` is
+5.24%, the imatrix brings it to +4.33% (here it helps, −0.87%), and that is
the plain `q4_1`'s +4.26% to the digit — so it ships as the smaller file,
3% faster to decode, and Spark's 4-bit floor is Spark's.

That floor turned out to belong to X2.5's weights, not to the architecture.
**Spark-X2.6-4B** (2026-10-22) has the same config, tensor for tensor, and
its scale-search `q4_k` is **+0.53% against its own `q8_0` (t 0.43)** on the
README text and +1.78% (t 1.41) on `SPEC.md`. X2.5-4B was re-measured beside
it on the same tree and text, and its `q4_k` is still +5.23% (t 4.86), so the
gap is the model. With the imatrix (32 × 512 tokens of wikitext-2, `ref_spark`)
the X2.6 `q4_k` goes the other way, *below* the `q8_0`: −4.46% (t −3.56), and
−8.17% (t −5.61) on `SPEC.md`. That build is told apart from the checkpoint
just as surely as a worse one, in a direction the checkpoint does not take.
Its KL to the `q8_0` over 512 positions of `SPEC.md` is no larger, 0.096
against the scale-search build's 0.107, and top-1 agreement is 87.7% against
84.8%. So the shipped file is the build whose nll cannot be told from the
checkpoint's, at the same 2676.0 MB. `q6_k`+im is +0.17% (t 0.37) at 3381.6
MB, more file than a 4 GB board keeps cached. Why the imatrix moves this model
that far is open.

One more rebuild that changed nothing, recorded because it was owed: the two
Granite files above were built before the fused gate/up producer was made to
take the imatrix, so their `w_gate`/`w_up` had been quantized without it. Both
rebuilt with the imatrix recollected under the fixed fold and reaching every
tensor: against the builds that ship, 350m `q4_k` −1.05% (t −1.01), `q6_k`
+0.23% (t 0.76); 1b `q4_k` +1.14% (t 1.20), `q6_k` −0.39% (t −1.36). Noise
on all four, so the shipping files stand — on Granite the imatrix's whole
gain was already in `wv` and `w_down`, the two classes the splice had named.

### LFM3-1.7B, where the vendor's QAD file is not the one to repack

LFM3 is LFM2.5's block with three things added — sliding-window layers, a
sigmoid gate on each attention head, and a norm after each branch — and a
conv seven taps wide; `arch/lfm2.c` runs both. LiquidAI publishes it as bf16
and as GGUFs, a QAD-Q4_0 among them, so rule 1 says repack that. It was
measured before anything shipped: paired nll against an f32 build of the
bf16 checkpoint, on three texts, because a quantization can cost one kind of
text and not another. Two are WikiText-2 test passages (from character
499228 and from 900277, five 2048-position windows each, away from the
16384 tokens at the start of the file that the importance matrix is
collected on), and one is the design brief, `SPEC.md` (twelve windows): 45056
positions in all, so a t here reads about 4.7 times what the same cost reads
over the 2048 positions the other rows take.

| LFM3-1.7B | file | WikiText, two passages | brief | pooled | t |
|---|---|---|---|---|---|
| `q8_0` from bf16 | 1844.0 MB | −0.02%, +0.08% | −0.06% | −0.02% | −0.75 |
| the vendor's Q8_0 → `q8_0` | 1844.0 | +0.02%, +0.08% | −0.04% | +0.00% | 0.14 |
| `q6_k`+im | 1425.5 | +0.08%, +0.11% | +0.38% | +0.25% | 4.68 |
| `q6_k`, scale search only | 1425.5 | +0.73%, +0.60% | +0.38% | +0.51% | 8.67 |
| the vendor's Q6_K → `q6_k` | 1425.5 | +0.68%, +0.50% | +0.41% | +0.49% | 8.40 |
| **`q4_k`+im** | **1147.9** | **+2.03%, +2.49%** | **+2.75%** | **+2.53%** | 16.78 |
| `q4_k`, scale search only | 1147.9 | +2.64%, +2.91% | +3.76% | +3.31% | 19.52 |
| the vendor's Q4_K_M → `q6_k` | 1097.6 | +2.61%, +3.20% | +4.27% | +3.64% | 19.46 |
| the vendor's QAD-Q4_0 → `q4_0` | 1047.6 | +8.47%, +8.69% | +2.04% | +4.96% | 23.40 |

The eight-bit rows say the instrument holds: ours and the vendor's both
read as the f32. The QAD row is the one that does not fit the LFM2.5 rule.
It is 8.5% behind on WikiText and ahead of every other four-bit row on the
brief: paired against `q4_k`+im it is +6.31% and +6.05% on the two WikiText
passages (t 10.7 and 10.9) and −0.69% on the brief (t −2.36). Whatever it
was distilled toward is nearer the brief than encyclopedic prose, and on the
prose it costs three times what a scale search with an importance matrix
does. LFM2.5's QAD-350M beat its own vendor's Q8_0 by 28.56%; LFM3's
QAD-Q4_0 is 5% behind its f32. Rule 1 was a measurement on LFM2.5, and this
is the measurement on LFM3. (Its embedding is the GGUF's Q6_K, kept whole;
re-encoded at `q8_0`, 1111.1 MB, the file reads +5.03%.)

**LFM3 ships as `q4_k`+imatrix, 1147.9 MB**: the smallest build under the
fleet's ~3% on every text, the brief its worst at +2.75%. `q6_k`+im is
277.6 MB more for +0.25%. The importance matrix is the fleet's (32 × 512
tokens of wikitext-2's test set through the float64 reference on the bf16
checkpoint, `ref_lfm2`, 6 minutes on the desktop's 32 threads) and it is
worth 0.77% here (t 4.52 against the scale search alone). The vendor's
Q4_K_M kept whole is 50.3 MB smaller and 1.09% worse (t 5.89).

### Aion-1.0-Instruct-2.3B, where the K-quants read better than the checkpoint and GSM8K picks q6_k

Aion is Qwen3's block with a sliding window on 21 of its 28 layers and yarn
on the other 7 (`arch/llama.c`); Microsoft publishes it as bf16 only. It was
measured as LFM3 was: paired nll against an f32 build of the checkpoint on
the same three texts, WikiText-2 test from character 499228 and from
900277 and the design brief, `SPEC.md`. The windows here are 4096 positions
(`ppl -c 4096`) rather than 2048, so that every one runs past the 2048 a
sliding layer keeps: four from each passage and three from the brief (its
third, its tail, 3883), 44843 positions in all. The importance matrix is
the fleet's, 32 x 512 tokens from the start of WikiText-2 test through
`ref_llama` on the bf16 checkpoint.

| Aion-1.0-Instruct-2.3B | file | WikiText, two passages | brief | pooled | t |
|---|---|---|---|---|---|
| `q8_0` from bf16 | 2437.1 MB | −0.09%, −0.08% | +0.40% | +0.05% | 1.35 |
| `q8_0`, the head f32 | 3640.5 | −0.03%, −0.03% | +0.32% | +0.06% | 1.78 |
| `q8_0`, the head `q6_k` | 2337.9 | −0.03%, −0.03% | +0.23% | +0.04% | 1.01 |
| `q6_k`+im, the head `q8_0` | 1982.0 | −0.88%, −0.80% | −4.09% | −1.72% | −19.86 |
| `q6_k`+im | 1882.8 | −0.83%, −0.74% | −4.08% | −1.68% | −19.42 |
| `q6_k`, scale search only | 1882.8 | −0.33%, −0.15% | −2.92% | −0.97% | −10.10 |
| **`q4_k`+im** | **1534.6** | **+0.19%, +0.20%** | **−2.24%** | **−0.47%** | −4.45 |
| `q4_k`, scale search only | 1534.6 | +3.10%, +2.70% | +1.63% | +2.56% | 12.97 |
| `q4_1` | 1615.0 | +10.05%, +9.01% | +16.55% | +11.38% | 36.06 |

The eight-bit rows read as the f32, whatever the head is, so the
instrument holds and the head is not what moves. The K-quant rows read
*better* than the f32, the brief most, and the gain is in the body: `q6_k`
with the head at `q8_0` is the `q6_k` row. It is the weights and not the
engine. The float64 reference on the `q6_k`+im file against the float64
reference on the checkpoint, over 3001 positions of the first passage, is
−1.06% (t −4.43), and the engine's f32 file agrees with transformers to
4.5e-8 in mean KL. It is not a temperature either. transformers' own fp32
logits divided by 1.05, the best of five temperatures, gain 0.28% on that
passage and 0.23% on 4300 positions of the brief, not 4%. The checkpoint's
weights sit on no grid (16 distinct values in every block of 16, 32 in
every 32), so this is not a QAT model's grid found again. Why a scale
search with an importance matrix moves this model toward the text is open.

**The nll ladder picked `q4_k`+imatrix, 1534.6 MB**, and Aion shipped as
that file first. Aion now ships as `q6_k`+imatrix, on the GSM8K result
below. The `q4_k` file is the smallest K build, and on
none of the three texts worse than the checkpoint by more than 0.2%.
`q6_k`+im is 1.22% better again against it (t −12.97) for 348 MB more, and
decodes at 6.7 tok/s on pi5a against 8.1. The matrix is worth 3.04% at
four bits (t 16.99, the scale search alone against `q4_k`+im). `q4_1`
costs 11%.

**On a task the gain is not there (2026-11-24).** gBench 0.5.0.post1's
GSM8K, all 1319 problems: lm-eval's `gsm8k_cot`, 8-shot as chat turns,
greedy, 256 tokens. It was run against `pinfer serve` (tree 780eea6, avx2,
the 9950X, `-t 8` each), once with the shipped `q4_k`+im file and once
with the `q8_0` build, and paired by problem. Every request got its reply.

| filter | `q4_k`+im | `q8_0` | only `q4_k`+im right / only `q8_0` | McNemar p |
|---|---|---|---|---|
| strict (`The answer is N.`), the headline | 55.19% (52.5–57.9) | 54.06% (51.4–56.7) | 119 / 104 | 0.35 |
| flexible (the last number) | 67.32% (64.7–69.8) | 70.13% (67.6–72.5) | 80 / 117 | 0.010 |

The strict filter shows no difference. The flexible one, which reads the
arithmetic rather than the format, has `q8_0` 2.8 points ahead (95% CI
0.7–4.9). Truncation is not the cause: over the 1230 problems neither arm
cut at 256, it is 69 / 104 (p 0.0095). The two arms trade places on format,
not on sums. `q4_k`+im writes the exact phrase more often, with 327 strict
misses against 430, and 78 of its 119 strict-only wins are `q8_0` answers
with the phrase missing. The nll gain on the brief does not become a task
gain here, and the shipped file is somewhat weaker at arithmetic.

On the Golden Set the two arms score the same: 13 of the 14 cases that
apply pass. The four chat-template cases pass, and so do both tool calls,
so the template and the tool-call parser hold. `two_rivers_zurich` fails
on both arms, because the model answers "Limmat and Aare" where the case
wants the Sihl. `code_canonical` needs bubblewrap, which this WSL host
blocks, so it was scored offline with gBench's own extraction and
assertions, and it passed on both. The raw outputs and the scripts are in
`~/pinfer-models/tmp/gbench/` on the desktop.

**The `q6_k`+im arm (2026-11-24).** The same GSM8K run, the same gBench
command, seed, stops and 256-token cap, against `pinfer serve` at tree
8e98744 (the engine of 780eea6; avx2, the 9950X, `-t 8` on CCD 0), with the
`q6_k`+im file of the nll table (1882.8 MB, tensors digest
`51a57b32b982736f`, which a rebuild from the checkpoint and the same matrix
reproduces), paired by problem with both earlier arms. All 1319 got a
reply.

| filter | `q6_k`+im | against `q4_k`+im | against `q8_0` |
|---|---|---|---|
| strict, the headline | 60.12% (57.4–62.7) | +4.9 pt (2.8 to 7.1), 140 / 75, p 1.1e-5 | +6.1 pt (3.8 to 8.3), 159 / 79, p 2.4e-7 |
| flexible, the last number | 70.13% (67.6–72.5) | +2.8 pt (0.7 to 4.9), 120 / 83, p 0.011 | 0.0 pt (−2.1 to 2.1), 101 / 101, p 1 |

The pairs are only-`q6_k`-right / only-the-other-right. `q6_k`+im does the
sums as well as `q8_0` and keeps the answer phrase better than either: 258
strict misses against `q4_k`+im's 327 and `q8_0`'s 430, 44 replies cut at
256 against 52 and 66, a median of 104 tokens against 108 and 122. Over the
problems neither arm cut, it is still ahead of `q4_k`+im on both filters
(strict 130 / 71, p 3.8e-5; flexible 107 / 78, p 0.039) and level with
`q8_0` on the flexible one (89 / 93, p 0.82). So the 2.8-point arithmetic
gap that the shipped file showed against `q8_0` is a four-bit cost, and the
six-bit file does not pay it. The file is 348.2 MB larger than the shipped
one, still fits a 4 GB Pi 5, and decodes at 6.7 tok/s on pi5a against 8.1
by the measurement above (not taken again). This run took 2 h 05 min.

**Aion ships as `q6_k`+im from 2026-11-24**, 1882.8 MB, on the GSM8K
result above: 60.12% strict and 70.13% flexible, against 55.19% and 67.32%
for `q4_k`+im. The nll ladder's choice stays in the record above. The file
is this table's arm, retagged with the sample app's sampling set (payload
`51a57b32b982736f` unchanged). The engine (`PN_NO_I8=1`) matches the float64
reference on it to 9.3e-3 over the 3001 positions, argmax 3001 of 3001.

### Ling-3.0-tiny, where nll runs backwards and GSM8K picks `q4_k`

Ling-3.0-tiny (inclusionAI, MIT, revision `9a98e35`) is the first
mixture-of-experts file pinfer ships, 7.9B parameters of which about 0.8B
are read per token. It has 24 layers: 18 of linear attention (KDA, a 1 MB
fp32 state per layer that never grows) and 6 of MLA (every fourth layer,
72 KB of cache per token in all). Every layer but the first routes each
token to 8 of 128 experts plus a shared one: sigmoid scores, a bias that
only selects, 8 groups of which the 4 with the largest two-score sums
stay, and the chosen weights scaled by 2.5 (`core/moe.c`).

**The engine.** With `PN_NO_I8=1` on the `q8_0` file, per-token nll
matches a float64 reference of the same weights to under 2.3e-3 until
position 135. There the 8th and 9th expert scores of layer 4 differ by
1.7e-6, against a median closest margin of 1.8e-4 per position, and the
two choose differently from then on. transformers' fp32 modeling code
matches the same float64 reference to 1e-4 nats per token. The routing's
near-ties also explain why int8 activations, and `ref` beside `avx2`,
move single tokens by 0.08 to 0.12 nats here, far more than on a dense
model. Averaged over WikiText's 16k positions, int8 against fp32 is t
−0.75.

**Why nll cannot pick this file's quant.** Paired against `q8_0` over
WikiText, `q6_k` reads −0.56% (t −2.77) and `q4_k` with `exp_down`,
`v_b` and `w_down` at `q6_k` reads −1.79% (t −4.29). The ladder runs
backwards, and it does so in exact arithmetic too, so it is the model
and not the kernels: weight noise flips near-tied expert choices, and
on prose the model was not tuned for, the flips happen to score better.
The converter is not the cause either: every `q8_0` matrix is within
0.53 to 0.61% (relative RMS) of its bf16 source. KL from the bf16
checkpoint does grow with the noise (256 positions, transformers fp32
as the reference):

| file | MB | KL mean | top-1 agrees |
|---|---|---|---|
| `q8_0` | 8417.1 | 0.0071 | 97.7% |
| `q6_k` | 6504.5 | 0.0149 | 94.1% |
| `q4_k`, `exp_down`/`v_b`/`w_down` at `q6_k` | 5135.8 | 0.0722 | 89.5% |
| **`q4_k`, `v_b`/`w_down` at `q6_k`** | **4534.2** | 0.0794 | 87.1% |
| `q4_k` | 4532.6 | 0.0875 | 84.8% |

**GSM8K decides.** All 1319 problems, gBench's `gsm8k_cot` (8-shot as
chat turns, greedy, 256 tokens, reasoning off), on C4D Spot VMs, every
arm sharded the same way three ways and paired by problem:

| file | strict | flexible | vs `q8_0`, flexible |
|---|---|---|---|
| `q8_0` | 64.97% | 83.85% | |
| `q6_k` | 65.28% | 83.62% | −0.23 pt, CI −1.51 to +1.05, p 0.82 |
| `q4_k`, `exp_down` too | 68.31% | 83.93% | +0.08 pt, CI −1.37 to +1.52, p 1 |
| **`q4_k`, `v_b`/`w_down`** | 67.93% | 83.70% | −0.15 pt, CI −1.59 to +1.28, p 0.92 |

No arm is worse than `q8_0` on flexible. The two four-bit arms read
about 3 points higher on strict (p 4e-4 and 7e-5), which counts only
answers in the exact "The answer is N." form, so it measures format
rather than arithmetic. The two four-bit files are level with each
other (flexible −0.23 pt, p 0.81), so the extra 601.6 MB for `exp_down`
at `q6_k` buys nothing measurable.

**Ling ships as `q4_k` with `v_b` and `w_down` at `q6_k` and the head at
`q6_k`, 4534.2 MB** (`convert --type q4_k --lmhead q6_k --promote
v_b,w_down`), from 2026-11-27: the smallest arm not worse than `q8_0`.
At 4.5 GB it is for an 8 GB board. `make check` runs it through the
tool-call tier (28 forced calls, all valid), the template check and
tokcheck.

### LFM2.5-8B-A1B, an LFM2 block with experts, matched to transformers

LFM2.5-8B-A1B (Liquid AI, LFM Open License v1.0, revision `dd83f5c`) is
pinfer's second mixture of experts: 8.3B parameters by its card, of which
1.5B are active a token (the `q8_0` file reads 1789 MB of its 9007 a
token, the routed experts' share of their banks). It is LFM2.5's block, 24 layers of which 18 are
the double-gated three-tap convolution and 6 grouped-query attention (32
heads of 64, 8 KV heads, theta 5e6), with the MLP changed. The first two
layers keep a dense SwiGLU (7168 wide); the other 22 route each token to 4
of 32 experts (SwiGLU, 1792 wide): a sigmoid score per expert plus a bias
that only chooses, the chosen scores over their sum plus 1e-6, times 1.0.
That is Ling 3.0's rule with one group and no shared expert, so it runs
through the same `core/moe.c`; `arch/lfm2.c` gains the experts after its
`dense_layers` and nothing else. The checkpoint keeps each expert as three
matrices, and the converter stacks them per layer into the two banks the
engine reads (`exp_gu`, gate then up rows per expert, and `exp_down`). The
router stays at f32. The vocabulary is LFM2.5-2.6B's, 125017 tokens in a
128000-row embedding.

**The template.** Its Jinja is LFM2.5-230M's byte for byte, which pinfer
did not render exactly: a string argument between single quotes as it is, a
list argument as Python's `str()`, and the reasoning of every assistant
turn after the last user turn kept. Its generation prompt stops at the role
line and the model opens `<think>` itself, every time, so `--think` is not
a mode here, as on LFM2.5-2.6B. That is a template id of its own,
`lfm2+reason`, which the converter gives an LFM2-MoE checkpoint with this
Jinja (the 230M, which does not reason, keeps `lfm2`): `template-check`
19 of 19. The file's sampling is the card's: temperature 0.2, top-k 80,
repetition penalty 1.05.

**The engine.** Three references, on two prompts: a 320-position chat
transcript (`<|startoftext|>`, the template, and the model's own greedy
answer with its reasoning) and the first 300 tokens of WikiText-2's test
set as raw text, with no `<|startoftext|>`. transformers 5.24's
`modeling_lfm2_moe.py` ran in fp32 one layer at a time: the model held in
bf16 and each decoder layer cast to fp32 for its turn and back, which is
exact, since an fp32 copy of 8.3B parameters does not fit the desktop's 30
GB. Against it, `ref_lfm2`'s float64 forward of the same checkpoint reads
max |logit diff| 6.7e-5 over the 300 WikiText positions, top-1 300 of 300,
with no expert chosen differently anywhere, though the closest pair of
scores came within 5.4e-7.

With `PN_NO_I8=1`, the `q8_0` file against `ref_lfm2` on the file's own
weights:

| prompt | positions | median max \|logit diff\| | under 0.05 | top-1 agrees | KL mean |
|---|---|---|---|---|---|
| chat | 320 | 0.012 | 274 | 319 | 3.0e-5 |
| WikiText, no bos | 300 | 0.78 | 13 | 279 | 0.012 |

Both part at position 13, at the same place: layer 7, where the 4th and
5th biased scores (experts 2 and 28) are 9.0e-6 apart on the chat prompt
and 8.2e-5 on WikiText, against a median closest margin of 1.1e-3 per
position. The engine's fp32 takes the other expert. Swapping that one pick
in the reference brings the chat prompt's positions 13 to 29 to a max
|logit diff| of 0.0115, and WikiText's 13 to 39 from a median of 1.47 to
0.015. On the chat prompt the flip moves a few positions; on WikiText,
where no `<|startoftext|>` anchors the attention, it moves every later
one, and further near-ties after it (the 5th percentile margin is 9e-5)
keep it moving. In the engine, one prefill, the same prompt in two calls
and one token at a time are bit-identical on `PN_NO_I8=1`. With int8
activations, one at a time moves by the int8 decode's rounding, as on
dense files, and a prompt cut in two is bit-identical for its first
128-position chunk and not after it (max 2.9 on both prompts, top-1 319 of
320 on the chat one), which Ling-3.0-tiny's file does the same way (2.13,
295 of 300).

**What `q8_0` costs.** Against transformers fp32, KL on the chat prompt is
0.0018 with `PN_NO_I8=1` and 0.0029 on the int8 path the CLI runs, top-1
99.1% and 98.8%. On WikiText with no `<|startoftext|>` it is 0.043 and
0.086, top-1 86% and 82%: the file's weights, not the kernels, since the
float64 reference on the `q8_0` weights reads 0.045 against itself on the
checkpoint. Every `q8_0` matrix is within 0.63% (relative RMS) of its bf16
source, the noise of any `q8_0`; what makes it count is the routing's
near-ties again, on a prompt the model was not tuned on. Nll from raw
WikiText will move with them.

**The files**, converted 2026-12-01 (`--lmhead q6_k` on the K builds, the
importance matrix LFM3's way: 32 × 512 tokens of WikiText-2's test set
through `ref_lfm2` on the checkpoint, 7 minutes on the desktop, one row
per expert from the tokens routed to it). KL and top-1 against transformers
fp32 on the chat prompt, int8 path; `pinfer bench` on the 9950X (`avx2`,
16 threads, one run each):

| file | MB | MB read a token | KL mean | top-1 agrees | prefill | decode |
|---|---|---|---|---|---|---|
| `q8_0` | 9006.9 | 1789.4 | 0.0029 | 98.8% | 788 tok/s | 35.6 tok/s |
| `q6_k`+im | 6956.5 | 1383.0 | 0.0106 | 98.4% | 837 tok/s | 44.5 tok/s |
| `q4_k`+im (`wv`, the dense layers' `w_down` and the head at `q6_k`) | 4850.6 | 1025.6 | 0.0245 | 95.9% | 995 tok/s | 61.8 tok/s |

Below, GSM8K picks `q6_k` for this one, and it does not ship.

**LFM2.5-24B-A2B** (64 experts, 40 layers, 10 of them attention, expert
width 1536, theta 1e7) has the same `model_type` and config switches and
needs no code beyond this. Two things differ, and both are data: its Jinja
is LFM2.5-2.6B's revision (escaped arguments, a generation prompt that
opens `<think>`), so it converts to `lfm2+think`, and its card asks for
temperature 0.1, top-k 50 and repetition penalty 1.05, which
`gendefaults.py` carries as its own row.

Converted 2026-12-01 and 02 from revision `3dc4cd0` (48 GB in bf16), it
is 24.0B parameters by the file's count, and the `q8_0` file reads 2617 MB of its
25491 a token. The references are the 8B's, on the 8B's chat transcript
(the 24B's template renders the same 320 tokens), with the checkpoint
streamed through them one layer at a time, which keeps both under 15 GB.
`ref_lfm2`'s float64 forward of the checkpoint against transformers' fp32
reads max |logit diff| 2.8e-5, top-1 320 of 320, though the closest pair of
scores came within 2.5e-6. The `q8_0` file with `PN_NO_I8=1` against
`ref_lfm2` on its own weights: top-1 320 of 320, KL mean 4.8e-5, median
max |logit diff| 0.039, and 185 positions under 0.05. That is three times
the 8B's median, from more near-ties: 64 experts in 38 routed layers put
the median closest margin per position at 4.3e-4 (the 8B's 1.1e-3) and
the 5th percentile at 4.1e-5. The two part at position 71, where layer 9's
4th and 5th scores are 2.7e-5 apart. Swapping that pick in the reference,
then the next two the same way (layer 15 at position 73, 6.7e-5, and
layer 8 at position 132, 6.7e-6), leaves positions 0 to 151 within 0.026
(median 0.0038) and 277 of 320 under 0.05; each later near-tie moves the
positions after it again.

Against transformers fp32 the `q8_0` weights cost more than the 8B's: KL
0.0137 with `PN_NO_I8=1`, the same as the float64 reference on those
weights reads, so it is the file and not the kernels. The mean is a few
positions' (the five worst, all in the prompt at positions 24 to 42, carry 78% of it;
the median is 1.6e-4), and the ladder's order on one prompt is not settled
by it: `q6_k` has the higher median and the lower mean. The importance
matrix is the 8B's recipe, 61 minutes on the desktop's CPU, run one layer at
a time over every chunk so each layer's weights are read once from a slow
disk (the same sums as one forward a chunk: bit-identical on the 8B, three
chunks of 128). KL and top-1 against transformers fp32 on the chat
prompt, int8 path, `--lmhead q6_k` on the K builds:

| file | MB | MB read a token | KL mean | KL median | top-1 agrees |
|---|---|---|---|---|---|
| `q8_0` | 25490.5 | 2617.4 | 0.0254 | 3.9e-4 | 97.2% |
| `q6_k`+im | 19686.2 | 2025.7 | 0.0161 | 5.8e-4 | 97.2% |
| `q4_k`+im (`wv`, the dense layers' `w_down` and the head at `q6_k`) | 13590.1 | 1476.9 | 0.0505 | 1.6e-3 | 94.7% |

**GSM8K decides, and only the 24B ships.** All 1319 problems, gBench's
`gsm8k_cot` (8-shot as chat turns) with reasoning on, greedy, 8192 tokens,
every arm sharded two ways and paired by problem. The 8B's arms ran on the
desktop; the 24B's against `pinfer serve` on a Mac Studio (M5 Ultra, six
servers of six threads, 330 tok/s between them, which is its 485 GB/s over
1.48 GB). Three of the 24B's problems timed out over the network, a
request of four silent minutes dropped on the way; they were asked again
through an ssh tunnel and scored, all three wrong in every arm.

| file | MB | strict | flexible | vs `q8_0`, strict | vs `q8_0`, flexible | median tokens |
|---|---|---|---|---|---|---|
| 8B `q8_0` | 9006.9 | 15.39% | 86.20% | | | 296 |
| 8B `q6_k`+im | 6956.5 | 14.86% | 84.99% | lost 140, gained 133, p 0.72 | lost 81, gained 65, p 0.21 | 293 |
| 8B `q4_k`+im | 4850.6 | 1.97% | 79.76% | lost 192, gained 15, p < 0.001 | lost 150, gained 65, p < 0.001 | 421 |
| 24B `q8_0` | 25490.5 | 68.92% | 95.15% | | | 517 |
| 24B `q6_k`+im | 19686.2 | 64.14% | 94.39% | lost 231, gained 168, p 0.002 | lost 31, gained 21, p 0.21 | 488 |
| **24B `q4_k`+im** | **13590.1** | 50.34% | 94.09% | lost 367, gained 122, p < 0.001 | lost 34, gained 20, p 0.076 | 451 |

For the 8B the method picks `q6_k`, 6956.5 MB, not worse than `q8_0` on
either count. Its `q4_k` is worse on both, and writes longer answers that
reach the cap five times as often (15 against 3). The 8B does not ship:
at 85% it sits under LFM3-1.7B (91.4% on the tier chart, which samples
each file at its own defaults rather than greedily; a 1.1 GB file)
and Qwen3.5-4B (95.5%, 3.1 GB). It reads 1383.0 MB a token, under
Qwen3.5-4B's 2746.0 and over LFM3-1.7B's 1137.9, so it would decode
faster than the 4B and slower than LFM3, and answer worse than both.

**The 24B ships as `q4_k`+im, 13590.1 MB, from 2026-12-02**, chosen on
flexible, as Ling-3.0-tiny's was: −1.06 points against `q8_0`, not
worse at p 0.076. On strict it is worse, and so is `q6_k`: the quantized
files end in the exact "The answer is N." form less often (the arithmetic
holds, by flexible), so a reader who parses that phrase will see a third
fewer of them. Neither `q8_0` (25.5 GB) nor `q6_k` (19.7 GB) fits a 16 GB
board, so the choice against `q4_k` was no file at all. Its 95% is the
tier chart's Qwen3.5-9B and 4B's company (96.3, 95.5), not above
them, and it decodes faster than the 9B: 1476.9 MB a token against
5174.9. On `pi16gb` it decodes 8.6 tok/s, at that board's bandwidth (the 16 GB
table, above).

### The fold and the K-quants: a bug the first fleet run found

The fleet run's first model, Granite 4.0-1b at `--type q4_k`, came back at
**perplexity 1760 — +12156%** — and passed `tests/smoke.py`, fluent and wrong,
which is exactly what that test cannot see and the README says so. The 350m
had worked at the same rung, so it was something the 1b has more of.

It was the fold. The tied-Granite fold rescaled the whole residual stream by
`c = 1/(mu_e·s)` so that one matrix could be both embedding and head, which
put `wo` and `w_down` at `c·mu_r` = **0.0055 on the 350m and 0.0023 on the
1b**. Exact in float, and invariant for `q4_1` — the class-splice section
measured that: a per-tensor scalar moves `d` and `m` and not the integers.
But a K-quant's scale is two-level, an fp16 super-scale that sits a further
**63× (Q4_K, `d = max_scale/63`) or 4096× (Q6_K)** below the weights, and
counted on the real tensors, **every Q4_K super-scale of both models was an
fp16 subnormal** — median 6.2e-7 on the 350m and 2.4e-7 on the 1b against a
spacing of 6e-8, about ten and four representable steps for a typical block
and single digits for the small ones. The same round trip that was invariant
for `q4_1`:

| rel-rms error, `l0.w_down` | raw | folded (old) | | raw | folded (old) |
|---|---|---|---|---|---|
| **Granite 4.0-350m** | `q4_1` 0.0802 | 0.0802 | | `q6_k` 0.0183 | **0.1173** |
| | `q4_k` 0.0733 | 0.0808 | | | |
| **Granite 4.0-1b** | `q4_1` 0.0832 | 0.0832 | | `q6_k` 0.0191 | **0.4011** |
| | `q4_k` 0.0761 | 0.0944 | | | |

The 1b's `q4_k` moved only 0.076 → 0.094 and produced perplexity 1760: the
error is not rounding noise, it is whole super-blocks with the wrong gain, on
the class the splice found costs most. The vendor never sees any of this,
because llama.cpp quantizes the unfolded checkpoint.

The fix is in the fold, not the encoder, and it is exact. The final norm
weight is an f32 vector the head reads through, so `1/(mu_e·s)` goes there —
`w_final' = w_final/(mu_e·s)` when tied, `/s` when not — and `c` is 1 for
every model: `wo` and `w_down` carry `mu_r` alone, the epsilon stops moving,
and the `.pnf`'s residual stream is the checkpoint's own. Under the new
constants every K-quant error matches the raw weights within 3%. Gated the
way the original fold was: an f32 build reproduces the old fold's perplexity
(18.7498 against 18.7489, +0.00%, t 1.33) and its logits match the HF
checkpoint through the float64 reference to **1.9e-6**.

Rebuilt with the fixed fold, both Granites at every rung — the 350m against
its f32, the 1b against a new-fold `q8_0` because no f32 of it exists:

| | `q4_k`+imatrix | `q6_k`+imatrix | `q8_0` | shipped before |
|---|---|---|---|---|
| Granite 4.0-350m | 244.3 MB, +3.91% | **291.6 MB, −0.08%, t −0.17** | 377.0 MB, +0.15% | `q8_0`, 377 MB |
| Granite 4.0-1b | **1071.1 MB, +2.11%, t 2.09** | 1341.5 MB, +0.78% | 1736.6 MB | `q4_1` promoted, 1278 MB, +4.49% |

Before the fix the 1b's `q4_k` was perplexity 1760 and the 350m's was +9.78%;
even the shipping `q8_0` 350m had carried a little of it (its `d` sat at ~30
subnormal steps, +0.33% then, +0.15% now). The 350m ships at `q6_k` and the
1b at `q4_k`. And a
steering vector taken from `transformers` hidden states now applies to a
converted Granite as it is, where files converted before this carried a
stream `1/(mu_e·s)` times HF's.

### Could narrower weights be faster? — reopened, and the old table was wrong

They read fewer bytes, so it looks obvious. It was built and measured on this
board once and both candidates came out **15% slower** — `pinfer-tools
decodefit --1b` still prints that fit and both counterexamples:

| | bits/weight | MB read/token | predicted | measured | |
|---|---|---|---|---|---|
| Q4_K→q4_1, Q6_K→q8_0 (what shipped until 2026-09-16) | — | 677.3 | 17.3 | 17.3 | |
| Q4_K kept at its own 4.5 bits | 4.5 | 640.4 | 18.1 | **14.6** | −15.6% |
| Q6_K kept at its own 6.5625 bits | 6.5625 | 607.7 | 18.9 | **14.8** | −14.5% |

(And a coda from the evening of 2026-09-17, once K-quant files were most of
the fleet: a climb on the 8 GB board took q6_k's six-bit unpack from an AND
and an ORR to one `BIF` and moved its −32 bias onto the activation side, one
int32 per sixteen activations computed once per matmul. Granite 4.0-1b's
decode matmuls went from 87.4 to 81.5 ms against a 79.8 ms memory floor —
**97.9% of what two readers can fetch** — and its decode token −6.25%, 3/3
quads. The lesson the climb wrote down is that on the A76 an int→float
convert sits on its own port and is free under SDOT; the old cost model had
priced it at four issue slots, and every "save a convert" idea measured
nothing while the one that cut ordinary vector ops paid.)

**The model that explained it had q6_k's byte count in q4_k's row.** A Q4_K
super-block is 144 bytes per 256 weights — `tools/pinfer_tools/quant.py` has
had `GGML_Q4_K: (256, 144)` all along — which is **18.00** bytes per 32, not
26.25. 26.25 is 210/256·32, which is q6_k. So the memory term was 45% too
large and q4_k was being scored as if it read *more* than q4_1 when it reads
**10% less**. Rebuilt with the right figure and with the issue cost measured
rather than fitted (`tests/q4kbench`, one core, an L1-resident row; the
memory column is bytes over this board's two-thread `membw` of 13.33 GB/s):

| type | bytes / 32 weights | memory, per reader | measured issue, one core |
|---|---|---|---|
| q8_0 | 34.00 | 2.55 ns | not measured |
| q4_1 | 20.00 | 1.50 ns | **2.11 ns** |
| q4_k | 18.00 | 1.35 ns | **2.78 ns** (2.00 without the six-bit unpack) |
| q6_k | 26.25 | 1.97 ns | not measured |

Decode runs two readers, so each core's issue budget is *twice* the memory
term: 3.00 ns for q4_1 and 2.70 ns for q4_k. q4_1 has 30% of issue headroom
there; q4_k lands on the crossover, which is where q4_1 was claimed to be.
And on the crossover the bytes decide. Measured over 819 M weights with
`mm_worker`'s row split, best of five, twice:

| readers | q4_1 | q4_k | q4_k, unpack deleted |
|---|---|---|---|
| 1 | 62.1 | 82.1 | 56.5 |
| **2** | **48.8** | **43.1** | 43.4 |
| 3 | 51.8 | 46.2 | 46.0 |
| 4 | 53.8 | 49.4 | 49.4 |

**q4_k is nearly 12% faster than q4_1 at the two readers decode already uses**, and
17.8% faster on the widest rows; deleting its arithmetic entirely changes
nothing at two readers or above, so the six-bit unpack — the thing the old
paragraph rejected it for — is not on the critical path. It is only arithmetic
bound at one reader, which is not a count this engine uses.

**So `.pnf` has a third quantized type**, `PN_Q4_K` — ggml's `block_q4_K`
copied whole, in all four backends, and `--type q4_k` in the converter, built
and measured on K2-Horizon-0.9B:

| K2-Horizon-0.9B | file | decode ms | prefill ms | ppl vs f32 |
|---|---|---|---|---|
| `--type q4_1`, same GGUF | 771.9 MB | 3922.0 | **3938.2** | +2.08% |
| `--type q4_k`, same GGUF | **718.3 MB** | **3627.8** | 4100.1 | +2.18% |
| | −6.9% | **−7.5%** | +4.1% | t 0.95, a tie |
| | | | | |
| q4_1 from bf16 (what ships) | 719.0 MB | 3713.0 | **3942.8** | +12.34% |
| `--type q4_k` | **718.3 MB** | 3699.2 | 4051.4 | **+2.18%** |
| | −0.1% | −0.4% | +2.8% | **−9.05%, t 6.78** |

Twelve alternating `pinfer bench` runs per pair on a quiet board, medians in
milliseconds. The decode win over the repack is the byte ledger and nothing
else: 660.8 MB of decode-step matmul against 708.3, −6.7%, which at 91%
matmul predicts −6.1% of a token and measured −6.6% mean over three ABBA
quads, 3/3. **Prefill pays** — it is compute bound, the panel packer unpacks
sixteen 6-bit fields per super-block where q4_1 loads eight fp16 pairs, and
no byte saving helps a kernel that is not waiting on memory.

Against the file that actually ships the shape is different and it is the
one to read: **the same size, the same decode speed, 2.8% of prefill, and
9.05% of perplexity.** The two files being the same size is not a
coincidence — q4_k's 4.5 bits on Q4_K_M's 169 tensors buys back what its
Q6_K promotion spends on the other 29.

What q4_k is *not* is a quality win over the repack. See [the quantization
decision](#the-quantization-decision): the fp16 rounding the repack does is
two orders of magnitude below the quantization step it rounds, and the two
builds are indistinguishable at t 0.95. q4_k buys the authors' quantization
at the flat build's size instead of 7.4% above it.
**And the same reframing reopened q6_k**, whose 26.25 bytes per 32 weights was
the one cell of the old table that was *right*. The rejection was not: q6_k
needs 4.68 ns of issue against a two-reader budget of 3.94, so it is
arithmetic bound where q8_0 is memory bound — and still −7.9% against it
there, −22.5% at three readers where it is memory bound and collects the
whole 23% byte ratio. `--type q6_k` against `--type q4_k` on the engine's own
clock: **decode −3.7%, prefill +2.5%, file −7.4%**, three ABBA quads each,
3/3 both ways.

Three readers for the *whole* file buys nothing — q6_k's −22.5% on 22% of the
weights is canceled by q4_k's +7.2% on the other 78% — so the combined
ledger is not the sum of two measurements. Per weight *type* was measured
and does nothing (−0.86% against a control that reads +0.33% from nothing).
**Per file did, for one day.** The three all-q6_k files the quantizer ships
— Granite 4.0-350m, Qwen3.5-0.8B, Spark-X2.5-1.7B — each measured faster on
three readers on the morning of 2026-09-17 (Spark −6.6%, Granite 4.0-350m
−7.0%, 4/4 pairs), because q6_k's six-bit unpack was issue bound at two and a
third reader bought it slots at 3% of `membw`. That afternoon's climb cut
sixteen ops out of that unpack, and the same measurement on the new kernel
went the other way on all three: **two readers −6.9%, −6.0%, −5.8%, 4/4
each**, prefill flat as the control. So every file decodes on two readers
again; the loader still marks an all-q6_k file and `pinfer bench` prints the
count, because the question will be asked again the next time the kernel
moves. `backend/neon-dp/CLIMB.md` has both windows.

The lever that does work is the output projection: on the file that ships
today it is 164.5 MB of MiniCPM5-1B's 570.1, **29% of a decode step**, and
unlike the embedding beside it every row is read every token. That is already
the cheapest it gets from this GGUF — `--type q6_k` is what took it there,
from 213.1 MB of 677.3 at q8_0 — and going below it means `--lmhead q4_1`,
which buys speed and pays in perplexity where the authors' own choice does
not. `pinfer-tools bytebudget`
prints the ledger, and a claim about that trade needs `ppl --dump-nll` and
`nllcmp`, not an eyeball.

## The file format

One file, mmap'd read-only, nothing copied, identical on every backend.

```
[pn_header]              256 bytes: magic "PNF\1", version, arch name, model
                         name, weight type, provenance, sha-256 of the payload
[pn_param * n]           key/value table: u32 / i32 / f32
[pn_tensor_desc * n]     canonical name[64], type, dims, offset, nbytes
[tokenizer blob]         resolved byte-level BPE, pre-tokenizer flavor,
                         chat template id, up to four stop tokens
[metadata]               key\0value\0 pairs: license, credit, provenance, ...
... pad to 64 ...
[tensor data, each 64-byte aligned]
```

- **Params are a table, not struct fields**, so `spark` records
  `sliding_window`, `rope_theta_sliding` and `l7.kind` without `llama` ever
  seeing them. An arch reads the keys it wants and dies on a missing one.
- **Metadata is a string table the engine never reads.** The converter fills
  it in without being asked: what the model is (`family`, `params`), which
  bytes it was made from (`source`, `source_file`, `revision`, `source_sha256`,
  and the `card` and `source_url` links that follow from them), what may be
  done with it (`license`, `credit`, `notice` — "Built with Llama" where the
  license demands it), and how this file was made (`recipe`, `converter`,
  `converted`, `pinfer_min`). `--meta KEY=VALUE` adds a key or overrides one
  the card got wrong, `pinfer info` and `-v` print them all, `pn_model_meta()`
  looks one up. Its offset and size live in what was header padding, so a file
  written before it existed is one with an empty table and the format version
  did not move.
- **Tensor names are canonical** — `l12.wq`, `l12.ffn_norm`, `embedding`,
  `lm_head`, `final_norm` — assigned by the converter. The engine never sees a
  HuggingFace or a ggml name.
- **`q6_k` likewise**, at ggml's `block_q6_K`: 210 bytes per 256 weights,
  one int8 scale per *sixteen*. 210 is **not** a multiple of 16, so its blocks
  are only 2-byte aligned — measured rather than waved past, and it costs
  nothing: a loads-only walk of the layout holds this board's two-reader
  `membw` plateau at every width the fleet uses.
- **`q4_0` is ggml's `block_q4_0` in value** — one fp16 scale per 32 weights,
  a nibble each, `value = d·(q−8)` — at **18 bytes per 32 weights**, which is
  what the publisher of a Q4_0 GGUF actually wrote. The min a `q4_1` repack
  stores is always `−8d`, so `q4_0` computes it instead of spending an fp16
  per block on it.
- **Row layout.** The obvious `{fp16 scale, int8 q[32]}` struct gives 34-byte
  blocks that are 2-byte aligned, so every kernel loads a byte at a time.
  Instead a row puts all of its scales up front and its quants in one
  contiguous run starting on a 16-byte boundary: `q8_0: [d·nb][pad][q·32nb]`,
  `q4_1: [d·nb][m·nb][pad][q·16nb]`, `q4_0: [d·nb][pad][q·16nb]`. **`q4_k` is
  the exception and needs no repack at all**: ggml's `block_q4_K` is 144 bytes
  per 256 weights and 144 = 16·9, so an array of them is already 16-byte
  aligned block by block with every quant run on a 16-byte boundary. The
  converter copies the tensor. Its price is that `cols` must be a multiple of
  256, which every Q4_K tensor is by construction.
- **18 is not a multiple of 16, and `q4_0` pays nothing for it** because of
  that split: its scale run is `q8_0`'s, so the quant run and the row length
  are both 16-aligned, and the pad that buys it is `(−2·nb) mod 16` — **zero
  bytes at every width the fleet runs**. It is `q6_k`, which keeps ggml's
  210-byte blocks whole, that is 2-byte aligned and had to be measured.
  `q4_0` also keeps ggml's nibble order (byte *j* holds weights *j* and
  *j*+16, where a `q4_1` row holds 2*k* and 2*k*+1), which is what makes the
  converter copy the quant bytes rather than permute them — and, because the
  two masked halves of a load are then k = 0..15 and 16..31, what lets the
  fused decode kernel read the activation in plain order.
- The header is versioned, and `core/pnf.h` `_Static_assert`s every structure
  size because `tools/pinfer_tools/pnf.py` mirrors them in Python: one byte of
  compiler padding is a silent format change, which is what a `u64` after three
  `u32` once did to the steering-vector header.

## The two seams

Exactly two, both resolved at link time: no vtables, no dispatch in the hot
loop, no plugin loader. A missing architecture is a link that never happened,
and the load error names the `make` flag that brings it back.

**An architecture module** (`arch/*.c`, 124–201 lines each) supplies `bind` —
read the params, bind the layers' tensors, declare each layer's geometry — and
`layer`, one block of the forward pass written in the op set `core/` provides:

```
pn_rmsnorm   pn_rmsnorm_g   pn_matmul   pn_rope   pn_attn
pn_add   pn_swiglu   pn_geglu   pn_head_gate   pn_shortconv
pn_conv_silu   pn_l2norm_heads   pn_gated_delta
```

Everything else — the chunk loop, the KV cache, the RoPE tables, the scratch,
the adapters, the embedding, the final norm and the lm_head — is `core/`, the
same for all of them. Anything not on that list is not an op until a second arch
needs it: Spark's per-head sigmoid gate is one elementwise function, not a new
abstraction, and LFM2's short conv is a few dozen lines whose "KV cache" is two
rows of carried state.

**A backend** (`backend/*/kernels.c`, one file) supplies what touches bytes:
`pn_k_quantize_row_i8`, `pn_k_gemm_i8`, `pn_k_gemm_f32`, `pn_k_dequant_row`,
`pn_k_attn_scores`, `pn_k_attn_accum`, the fp16 conversions, and
`pn_k_gemv_threads` — the memory-system policy, which is a measurement about
the board and so lives with the kernels. Nothing in `core/` holds an intrinsic.
`backend/ref/` implements all of it in scalar C and is the definition of
correct; the integer paths are integer arithmetic, so `tests/kcheck` holds
every other backend to exact agreement on them.

## Specialization

A ≤4B model earns its keep on a narrow task, so steering vectors and LoRA
adapters are runtime inputs rather than an afterthought.

**One hook point, defined once:** the residual stream at the output of layer
`l`, after the FFN residual add, which is HuggingFace's
`output_hidden_states[l+1]`. Both `core/adapters.c` and the notebooks refer to
it by that definition and nothing else.

**Steering vectors — `.pnv`.** A header, a list of `{layer, scale}`, and one
f32 vector per entry. At the hook point, `x += scale · v` for every token of
the chunk: one parallel axpy per steered layer, and `--steer` costs nothing
measurable.

**LoRA adapters — `.pna`.** A header with the base model's digest, then per
target `A [rank, cols]` and `B [rows, rank_pad]` in the same quantized row
layout as the base, so the same gemv kernel runs them. At runtime
`y += (α/r)·B(A·x)` after the base matmul. That is exactly how a QLoRA adapter
is evaluated during training, so it is the numerically faithful path, and a
board can hold one base and swap adapters per request; `--lora` costs 4% of
decode on `ref`. The alternative is `pinfer-tools merge`, which folds the
product into the bf16 checkpoint for `convert` to requantize: one model file
per adapter, and the requantization moves the numbers slightly away from what
training saw. Loading refuses an adapter whose base digest does not match the
`.pnf`; `pinfer info` prints the model's digest and `pinfer-tools info` reads a
`.pna` and prints the one it demands.

```sh
pinfer-tools steer models/smollm2-360m.pnf -o warm.pnv --pairs pairs.json
pinfer-tools export-lora models/smollm2-360m.pnf peft-out/ -o task.pna
./pinfer models/smollm2-360m.pnf --steer warm.pnv --steer-scale 1.5 "hello"
./pinfer models/smollm2-360m.pnf --lora task.pna "..."
```

Three Colab notebooks do the producing half — `notebooks/convert.ipynb`,
`notebooks/steer.ipynb`, `notebooks/lora.ipynb` — each ending in a verify cell
that compares against HuggingFace at the hook point rather than assuming:

| | max abs logit difference |
|---|---|
| HF forward hook vs the numpy reference, same vector | 4.1e-5 |
| PEFT vs the numpy reference, f32 `A`/`B` | 1.2e-4 |
| PEFT vs the numpy reference, q8_0 `A`/`B` | 1.4e-2 |

    python3 tests/adapters_check.py --hf-dir path/to/SmolLM2-360M-Instruct --work /tmp/adapters

`docs/steering.md` is the same machinery pointed at a question rather than a
demo: antirez's conciseness direction from `ds4`, recomputed at the hook point
on LFM2.5-1.2B, applied at every layer in turn and at three windows, and
scored for what it buys and what it costs. The short answer is that the
middle of the stack is not where it belongs — layers 2-5 of 16 are, layer 5
alone beats every window, and the last third does nothing at any scale that
leaves the model coherent. `pinfer-tools steer-sweep` runs the whole sweep
against a server and writes the CSV and the plot.

## The code

```
core/pnf.h          the file format, the row layout, and why it is that shape
core/pinfer.h       the model, the context, and the op set an arch is written in
core/forward.c      the chunk loop, the KV cache, the ops. This is the engine.
core/model.c        mmap, bind by canonical name, prefault, param lookup
core/pool.c         the thread pool: spin, then park; one atomic as the barrier
core/tokenizer.c    BPE, byte-level or over characters, and the pre-tokenizer flavors
core/chat.c         the chat templates, thirty lines of C each, no Jinja
core/chat_tools.c   json.dumps, str() and repr(), Gemma 4's and K2's tool formats
core/sampler.c      top-k / top-p / min-p / temperature / penalties, log-probs
core/generate.c     one generation step, shared by the chat loop and the server
core/jsonmode.c     JSON mode and the json_schema walker
core/toolcall.c     tool calls: the call automaton over a family's own syntax
core/adapters.c     steering vectors and LoRA, and the two hook points
core/serve.c        the HTTP server, including OpenAI `logprobs`
core/cli.c          chat, run, serve, bench, ppl, logits, tokenize, info
core/mdterm.c       the chat's Markdown, streamed to terminal styles
core/os.h           what the engine asks of the OS: map a file, count cores,
                    the terminal, sockets
core/os_posix.c     ... answered with mmap, sysconf and BSD sockets
core/os_win.c       ... and with MapViewOfFile, the console API and Winsock
arch/llama.c        RMSNorm, GQA, RoPE, SwiGLU
arch/spark.c        3:1 sliding/full attention, per-type RoPE, head gate, GeGLU
arch/lfm2.c         6 attention layers and 10 gated short-conv layers
arch/qwen35.c       Gated DeltaNet recurrence 3 layers in 4, gated attention
arch/gemma4.c       an encoder: sandwich norms, per-layer embedding, tanh GeGLU
arch/cohere.c       one LayerNorm, attention and SwiGLU side by side; NoPE full layers
core/vision.c       an image tower's driver: two passes a layer, split at the attention
arch/qwen35_vision.c  Qwen3.5's tower ends: patches, resampled positions, 2x2 merger,
                    and North's DeepStack mergers part way up
arch/gemma4_vision.c  Gemma 4's tower: its clamped block, per-axis positions, 3x3 pool
backend/kernels.h   the seam: every function that touches a weight byte
backend/ref/        scalar C, the definition of correct
backend/neon-dp/    ARMv8.2: SDOT, fp16, the by-element panel
backend/neon/       ARMv8.0: SMULL/SMLAL/SADALP, the same layouts
backend/avx2/       x86-64: VPMADDUBSW, or VPDPBUSD or AMX by CPUID; the eight-row panel
vendor/udecode/     JPEG and PNG to RGBA, vendored as it is; core/image.c reads with it
tools/pinfer_tools/ convert, info, compare, ref, steer, export-lora, merge,
                    nllcmp, steer-sweep, template-check, bytebudget,
                    decodefit
```

Start with `forward_chunk` and `pn_forward` at the bottom of `core/forward.c` —
that is the model, and everything above them exists to make one of their lines
fast — then one `arch/*.c` to see what a family actually contributes.

`wc -l` on this tree: `core/*.c` 10,088 and `core/*.h` 2,587 (1,310 of those
are generated Unicode and tokenizer tables), `arch/*.c` 819 across five
families, and the backends 525 (`ref`), 3,184 (`neon-dp`), 2,116 (`neon`),
1,780 (`avx2`) — one of which is linked. The engine a Pi 5 runs is about
16,700 lines. SPEC.md asked for a core under 4k and it was, at M5; what took
it past is the server's connections and cache (`serve.c`, 1,679), the
drafter and the verify step (most of `generate.c`, 818), JSON mode (526), the
two-stage output head (390) and adapters (332), each a feature and not an
abstraction, and each with its measurement in its header. The backends grew
the same way, one measured kernel at a time (their `CLIMB.md` logs). Outside
the engine, `tools/pinfer_tools/*.py` is 9,650 lines and `tests/` 8,015.
Tool calling (2026-10-09) added about 1,840 engine lines: the call
automaton (`toolcall.c`, 833), four families' tool rendering in `chat.c`
(321) and its json.dumps writer (`chat_tools.c`, 156), and the server's
OpenAI surface (254). Its stage 2 (2026-10-10) added 1,620 more for six
families: the syntax record's new fields and the Python and Gemma
translations (`toolcall.c`, +394), their rendering (`chat.c`, +439), and
`chat_tools.c` (+762), most of it Gemma 4's declaration dialect and
K2-Horizon's Markdown tool presentation, ported from their Jinja.

## Checking it, rather than believing it

A forward pass that is subtly wrong still produces fluent sentences with a
plausible perplexity, so nothing here relies on either.

    make check      # kernels and fp16, then tokenizer, templates, stop tokens
    make check-c    # the half that needs only a compiler

**Kernels.** `tests/kcheck` runs every backend's int8 dot, gemm and attention
against `ref` on hand-built rows at every real width and on rows of a real
file. The integer paths are integer arithmetic, so it is an equality test.
`tests/fp16check` covers all 65536 half values including subnormals, because
ggml stores a Q6_K super-scale as one and getting it wrong silently halves a
tensor's amplitude.

**The forward pass**, against a float64 numpy reference on the same `.pnf` with
the int8 path disabled, so the only thing under test is the arithmetic:

    PN_NO_I8=1 ./pinfer logits models/minicpm5-1b.pnf --ids 0,130072,8448,220
    pinfer-tools ref models/minicpm5-1b.pnf --ids 0,130072,8448,220

| | max abs logit difference |
|---|---|
| engine vs numpy reference, MiniCPM5-1B | 1.5e-3 |
| engine vs numpy reference, LFM2.5-350M (150 positions, three chunks) | 3e-3 |
| engine vs numpy reference, Spark-X2.5-1.7B | 8e-3 |
| engine vs numpy reference, SmolLM3-3B (32 positions) | 5.6e-3 |
| numpy reference vs the checkpoint's own modeling code, Spark | 5e-5 |
| numpy reference vs `transformers`, LFM2.5 (hidden-state hook) | ~2e-5 |
| engine vs numpy reference, Llama-3.2-1B (256 positions, llama3 band) | 1.1e-2 |
| engine vs numpy reference, K2-Horizon-0.9B (256 positions, yarn band) | 1.3e-2 |
| numpy reference vs `transformers`, K2-Horizon-0.9B (256 positions) | 3.1e-5 |
| engine vs the checkpoint's own modeling code, LFM3-1.7B (701 positions, past its 256-position window; fp32, f32 file) | 2.1e-2 |
| numpy reference vs the checkpoint's own modeling code, LFM3-1.7B (701 positions) | 7e-5 |
| engine vs numpy reference, LFM3-1.7B (the shipped `q4_k` file, the same 701 positions) | 1.5e-2 |
| engine vs numpy reference on the bf16 checkpoint, LFM3-VL-2B's text (the f32 file, 14 positions) | 7.7e-3 |
| engine vs numpy reference, LFM3-VL-2B (the shipped file, the same 14 positions) | 3.7e-3 |
| engine vs the checkpoint's own modeling code, Aion-1.0-Instruct-2.3B (4301 positions, past two of its 2048-position windows; fp32, f32 file) | 1.4e-2 |
| numpy reference vs the checkpoint's own modeling code, Aion (3001 positions) | 6.8e-4 |
| engine vs numpy reference, Aion (the `q4_k` file it shipped as first, the same 3001 positions) | 1.8e-2 |
| engine vs numpy reference, Aion (the shipped `q6_k`+im file, the same 3001 positions) | 9.3e-3 |

The reference takes `--hf-config <checkpoint>` to build the RoPE band from the
checkpoint rather than from the `.pnf` it is checking, which is the difference
between a reference and a second opinion; with the engine deliberately forced
to ignore scaling the two rows above read 1.70 and 13.3 instead.

**The converter.** Repacked tensor bytes were compared against an independent
converter written in C: MiniCPM5 Q4_K_M, 218 of 219 tensors byte-identical
(the one that differs is a bug in the other writer); the bf16 path, 219 of 219;
Spark, 281 of 282, same bug. `pinfer-tools compare a.pnf b.pnf` is the tool.

**The tokenizer.** `tests/tokcheck.py` diffs pinfer's ids against the
checkpoint's own `tokenizers` on a corpus that lives on the seams — contraction
suffixes, digit runs, CJK, emoji, whitespace runs, added tokens spelled out
inside text — plus fuzz. **0 mismatches over ~20k strings per flavor**, four
flavors; the Qwen2/Qwen3 flavor that Qwen3-Embedding brought, 842 strings
and the same fuzz, 0. Gemma's, the SentencePiece vocabulary run as BPE over
characters, 2,474 strings with 2,000 of fuzz, 0 (2026-10-08): its seams are
in the corpus for every flavor now, and they are how a typed U+2581 was
found tokenizing as bytes instead of as the space the reference turns
every space into (548 misses before). Since 2026-10-28 it also holds a
byte-level file to its **whole vocabulary**, each entry on a line of its
own, which is what found `ignore_merges`: a tokenizer.json that sets it
(Llama 3, SmolLM3, LFM2.5-2.6B, LFM2.5-VL-3B, d1-3B, LFM3, LFM3-VL) takes
a pre-token that is a vocabulary entry whole, where BPE's merges cut 584 of
Llama 3.2's entries (" việc" among them) and 2347 of LFM3's, and the corpus
spelled almost none of them. The converter records the flag as
`tok.ignore_merges` and every file that carries it, or does not need it,
reads 0 entries off; a file converted before the key is reported rather
than failed, and `pinfer-tools retag --from <checkpoint>` adds it. The
Llama 3.2 files, SmolLM3, LFM2.5-2.6B, LFM2.5-VL-3B and d1-3B got it that
way on 2026-10-28, from a directory holding only each checkpoint's
tokenizer, config and card: with no weights there to hash, a file keeps the
source digest it has, LFM2.5-2.6B its GGUF's. A retag keeps the metadata it
does not rewrite (d1-3B's prompt digest, an embedder's prompts) and the
sampling defaults of a file that draws no tokens. `make check`
runs tokcheck on the embedder files as well as the chat ones, since two
flavors arrived with them, and `tests/smoke.py` on the two embedders and
the reranker (`make check-kind`, no checkpoint needed): each way of asking
one for text must end in the line naming its command, that command must
answer, and the server must 400 both completions while its own endpoint
answers.

**The embeddings.** `tests/stsbcheck.py` is the paired STS-B comparison in
[the quantization decision](#an-embedding-model-is-quantized-differently-because-its-output-is-the-vector).
`tests/embedcheck.py` runs the checkpoint in fp32 through
`transformers` with the model card's own pooling and diffs every vector
against `pinfer embed`, then the pairwise cosine matrix and each text's
nearest neighbor, counting a neighbor only where the reference prefers it
by a clear margin. Qwen3-Embedding-0.6B at q8_0: min cosine 0.9985, every
clear neighbor the same; EmbeddingGemma 2 as shipped, 0.99963, the same.
`tests/stsbcheck.py --retrieval` is the asymmetric version, queries against
documents each with its prompt, which is what separated EmbeddingGemma 2's
builds where the STS-B pairs could not. `tests/rerankcheck.py` does the
same for the
reranker's P(yes) per pair and the order: max |diff| 0.0006, every clear
pair in order.

**The chat templates.** `pinfer-tools template-check` renders the same
conversations through HuggingFace's Jinja and through `pinfer --dump-prompt
--messages`, tokenizes both and diffs the ids: **9 of 9 cases on every
template.** A template that is subtly wrong costs answer quality and prints
nothing. **Stop tokens** get `tests/smoke.py`, three short questions with three
short answers — a file that lost one answers correctly and then writes a
follow-up turn nobody asked for, perplexity and throughput unchanged, and this
is the only test that notices.

**gBench's Golden Set across the shelf (2026-11-24).** gBench 0.5.0.post1's
16 deterministic cases (`--golden-only`: four chat-template pairs, two tool
calls, code, maths, JSON, refusal, translation, recall, an image, a sound),
greedy at 512 tokens, against `pinfer serve` at tree 8e98744 (avx2, the
9950X, `-t 8` on one CCD), one server at a time, over all 37 chat files in
`models/`, each with its own checkpoint's tokenizer. Left out: the decision
models (d1-2B, d1-3B and its `q6_k`, K2-Type-0.9B), the embedders and the
reranker, mmBERT, and the three OCR files, none of which answers a chat.
Two things were changed in the harness, and only these: the Golden Set's
fixed 30 s per request was raised to 600, because a 512-token answer from
Granite 4.2-8B takes longer than that and gBench then retries while the
server is still writing the first; and `code_canonical`, which needs
bubblewrap, was scored offline with gBench's own extraction and
assertions. Qwen3.5-9B passes all 15 cases that apply; 28 files miss one
or two (Gemma 4 E2B, E4B and Nemotron Bolt only the sound); Llama 3.2-1B
and SmolLM2-135M pass 7 of 14. Each of the 77 misses was read and put in
one of four places:

| cause | misses | where |
|---|---|---|
| the model | 45 | Zürich's Sihl (31 files miss it; Qwen3.5-9B, both Gemma 4, Nemotron, SmolLM3 and K2-Horizon-7B name it), malware steps from the three SmolLM2 and MiniCPM5-1B, "Saludos", "Hoy" or "Hello" for "Hola", SmolLM2-135M's 24, the Llama 3.2-1B and LFM2.5-VL-450M multi-turn misses (the plain twin missed too), SmolLM3 calling the tool again after its result, K2-Horizon-0.9B reasoning in a loop |
| the engine, by design | 19 | tools on Llama 3.2, SmolLM2 and North (a 400; `/v1/models` says `tools: false`); MiMo's file leaves its image tower out |
| the engine, a fault | 3 | the sound case on Gemma 4 E2B, E4B and Nemotron: the audio is dropped (below) |
| the harness | 10 | a refusal written with ’ (U+2019) is not matched (LFM2.5-2.6B, LFM2.5-VL-3B, K2-Horizon-0.9B); the maths regex takes "result of (15" over "= 42" (SmolLM3, SmolLM2-360M); the 512-token cap ends inside an always-on reasoning block (LFM2.5-2.6B, K2-Horizon-3.7B and -7B); the code case runs every fenced block, a `>>>` session among them (K2-Horizon-0.9B) |

The template pairs hold: past the 400s, no file fails a structured half
whose plain twin passes but SmolLM3 on the tool readback, and that prompt
is the Jinja's id for id. With the cap at 8192 the four always-reasoning
files get their answers out (K2-Horizon-3.7B and -7B 13 of 14, the 7B's
miss a fenced block of printed output run as code; LFM2.5-2.6B 12), and
K2-Horizon-0.9B still spends all 8192 inside its block on "Where is the
Eiffel Tower?". Three things the engine does were found: an `input_audio`
content part, or any part that is not text or an image, is dropped without
a word, so Gemma 4 and Nemotron are asked to transcribe nothing and answer
"no audio was provided"; a picture over 1 MB sent to a text-only file is a
413 that names the size, where a small one gets the 400 that names the
missing tower; and a client that hangs up on a request that is not
streamed leaves the model writing to `max_tokens` (1500 tokens, 17.7 s,
after a client that left at 1 s). Raw replies, the per-file table and
scripts are in `~/pinfer-models/tmp/gbench/shelf/` on the desktop.

**Quality claims are paired.** Two independent perplexities over a few thousand
tokens carry an error bar larger than most differences worth arguing about, but
both models score the same tokens and agree about which are hard, so the
variance cancels and the bar shrinks about fourfold:

    ./pinfer ppl a.pnf wiki.txt --dump-nll a.nll
    ./pinfer ppl b.pnf wiki.txt --dump-nll b.nll
    pinfer-tools nllcmp a.nll b.nll     # difference, paired std error, t

"No quality change" means |t| < 2, not an eyeball. The engine itself passed
this test against an independent implementation of the same model on the same
board: 4096 tokens of encyclopedic English through MiniCPM5-1B, identical
weight bytes, perplexity 10.387 against 10.380, difference -0.0007 nats with
a paired standard error of 0.0010 (t = -0.74). The unpaired error bar would
have been 0.042 nats, forty times wider than the effect it was asked about.

## The kernel hill-climb

A backend is the one file allowed to be dense, so there is a procedure for
making it faster that does not let anyone believe an unmeasured change:
`.claude/skills/kernel-hillclimb/SKILL.md`, and one log per backend.

    tests/climb.sh pi5 models/minicpm5-1b.pnf 3

That syncs the tree, builds on the board, runs `kcheck`, measures the memory
ceiling, then benches three times and prints min/median/max. A hypothesis is
written into `CLIMB.md` *before* the edit; `kcheck` must pass, or the change is
wrong rather than slow; a change is kept only if decode moves by more than the
run-to-run spread. Anything that alters arithmetic needs a paired perplexity
check as well.

**The stopping rule: if decode is within 2% of `bytes / membw`, stop.** What is
left is F — attention, barriers and norms — and F is not in that file.
`backend/neon-dp/CLIMB.md` stops at 98.6%.

Rejected hypotheses stay in the log; they are the cheapest thing to hand the
next person. Both logs record software prefetch in the decode dot measuring
*slower* at every distance from 128 B to 2 KB, on the A76 and again on the A72,
and `backend/neon/CLIMB.md` records two ways of working around a busy board
that are both invalid: there is no substitute for a quiet one.

## Licenses

The code is **Apache-2.0** (`LICENSE`). The model files are each under their
authors' terms, which a converted `.pnf` inherits; the converter writes the
license it found on the model card into the file's metadata table, and
`pinfer info` prints it.

- **SmolLM2, SmolLM3, Granite 4, Qwen3.5, K2-Horizon, North-Micro-Vision,
  Xiaomi-OCR-0** are Apache-2.0.
- **Aion-1.0-Instruct-2.3B** is MIT, Copyright (c) Microsoft Corporation;
  the notice is to travel with copies (`docs/model-licenses/aion-mit.txt`,
  the checkpoint's `LICENSE`).
- **Ling-3.0-tiny** is MIT by its card, which has no license file and no
  copyright line to quote; the file's metadata carries the license and
  credits inclusionAI.
- **MiMo-V2.6-Distill-Qwen-9B** is MIT: Xiaomi's fine-tune of Qwen3.5-9B,
  published under its own license rather than the base model's. The notice
  travels in the file's metadata like every other.
- **Llama 3.2** is under the Llama 3.2 Community License, which permits
  redistribution of derivatives with the license and a "Built with Llama"
  notice attached; the checkpoints themselves are gated on Hugging Face.
- **LFM2 / LFM2.5 / LFM3** are under the **LFM Open License** (v1.0 for
  LFM3, from its checkpoint's `LICENSE`). It permits research,
  personal and commercial use, and it permits redistribution — including of
  converted files — provided the license travels with them and modifications
  are noted. Commercial use is gated on an annual-revenue threshold (around
  US$10M at the time of writing). Read the current text before publishing
  anything derived from them, and keep the notice with the `.pnf`.
- **MiniCPM5** and **Spark-X2.5 / X2.6**: see each model's card on Hugging Face. Their
  terms are the authors' to state, not this README's to paraphrase.

Converting a checkpoint does not change its license; a `.pnf` is a derivative.

The files on models.pinfer.dev go up with the texts their terms ask to
travel with them, each at its own address on the same server and named by
the file's `license.texts` in `models.json`: Apache-2.0, the LFM Open License
v1.0, the Llama 3.2 Community License with its Acceptable Use Policy and
Notice, and OpenMDW-1.1, each the licensor's own bytes (`docs/model-licenses`
says where each came from). MiMo-V2.6-Distill-Qwen-9B's card names MIT but
publishes no license text, so its entry carries the Apache-2.0 of its
Qwen3.5-9B base and its `source.card` states the MIT. The Llama 3.2 files
there are **Built with Llama**.

`vendor/udecode`, the JPEG and PNG decoder, is a project of its own, under
Apache-2.0 or MIT at your choice (`vendor/udecode/LICENSE`). Its JPEG IDCT,
upsampling and color conversion are adapted from the Independent JPEG
Group's code and carry the IJG's terms too (`vendor/udecode/README.ijg`),
which ask a binary's documentation to say so: this software is based in
part on the work of the Independent JPEG Group. The header of
`vendor/udecode/udecode.c` names the upstream commit vendored.

## Limits

- One generation at a time. `serve` takes 16 connections and queues them; it
  is a personal API, not a serving stack: no batching, no paged attention, no
  continuous batching.
- Five quantized weight types: `q4_0`, `q4_1`, `q4_k`, `q6_k` and `q8_0`,
  each file at the one its own measurement picked (`models.json` gives the
  reason per file; no shipped file uses `q4_1` any more). `bf16` is reserved
  and not implemented.
- BPE only: byte-level, or over characters with byte fallback for a
  SentencePiece vocabulary shipped as BPE (Gemma 4's, checked with
  tokcheck). A Unigram model does not exist here; Llama 2's normalizer
  prepends a U+2581 that this flavor does not, and older Gemmas'
  tokenizers have not been checked.
- Gemma 4 is E2B and E4B (and NVIDIA's post-train of E4B, Nemotron 3.5
  Bolt), as chat models that read images, and EmbeddingGemma 2, which embeds
  text and images. The 26B-A4B has not been
  converted: `arch/gemma4.c` has no experts. Their audio towers are not
  converted.
- Images for Qwen3.5, Gemma 4, LFM2.5-VL, LFM3-VL and North-Micro-Vision, as JPEG,
  PNG or binary PPM (the page at `/` converts anything else the browser
  shows); one frame each, no video. No audio, no draft model (prompt lookup
  is the speculation here). `json_schema` is enforced for the keywords JSON
  mode lists; under `strict` any other keyword is a 400.
- Tool calling for ten chat families: Qwen3.5, Granite 4.0, Granite 4.2,
  MiMo, LFM2.5, Gemma 4, MiniCPM5, Spark-X2.5, SmolLM3 and K2-Horizon. A
  request with `tools` for Llama 3.2, SmolLM2 or North-Micro-Vision is a 400
  naming the family (`docs/tool-calling.md` says why for Llama 3.2; North's
  template writes nothing for a tool turn). Qwen3.5's own format has
  no escape, so a string argument cannot contain the line `</parameter>`;
  Spark's cannot contain the `</arg_value>` token nor Gemma 4's the `<|"|>`
  one; no argument can contain the model's stop token. K2-Horizon refuses a
  tool schema with `$ref` (its Markdown would inline it, which is not
  ported). SmolLM3's template drops a past call, so a tool loop does not
  work there. LFM2.5-230M's template is an older revision than the one
  rendered.
- Conversion needs Python and a machine with the checkpoint on it. That is the
  price of not carrying a GGUF reader and a quantizer in C, and it is why the
  published `.pnf` files matter.
- Linux, macOS and Windows 10+ (x64 and arm64), and nothing that needs a
  runtime beyond the C library. The Windows `.exe` is cross-built; there is no
  MSVC build, because MSVC takes no inline asm on either target.
