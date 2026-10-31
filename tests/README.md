# tests

Every check here exists because something was once wrong and nothing printed
it. `make check` runs the ones that fit on a host: the C checks always,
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

**`utf8check.c`** — the UTF-8 pass every answer and every JSON string goes
through (`core/utf8.c`), against Python's `bytes.decode("utf-8",
"replace")`: one U+FFFD for each maximal subpart. The Unicode standard's own
example, each kind of ill-formed byte (overlong, surrogate, past U+10FFFF,
F5 to FF, a lone continuation, a start cut short in the text and at its end)
and well-formed text of every length, each read whole, in two pieces cut at
every byte boundary and a byte at a time, both the command line's way and
the way `serve` cuts a stream; then every pair of bytes and every string of
up to four drawn from the edges of each byte range, the same ways, against
a CRC-32 of Python's answers. `make check-md-sanitize` runs it under ASan
and UBSan too.

**`samplecheck.c`** — the sampler (`core/sampler.c`). The repetition penalty
on its own, as an equality: each id in the context moves once, however often
it is there, a new answer keeps the context and starts the presence
penalty's ids over, and a new conversation starts both over. Then
`sample/golden.txt`, nineteen cases of a logit vector, a prompt, an answer
so far and settings with the distribution transformers draws from for them,
written by `sampleref.py` with transformers' own processors (vLLM's formula
for the presence penalty, which transformers lacks). Five model cards'
settings, the cases where pinfer's search goes past the 1024 most likely,
masked ids, greedy, and a prompt the repetition penalty counts and the
presence penalty does not. Each must give the same candidates, each
probability within 2e-5, and 500 of pn_sample's draws that all land on
them. With the cut as it was before 2026-10-28, top_p against the whole
vocabulary and no widening past the 1024, six of the first sixteen fail;
with the repetition penalty over the last 256 tokens generated, as it was
until the same day, the three cases with a prompt or an id 400 tokens back
fail.

## Pictures: Pillow, and no model

**`imagecheck.py`** (with **`imagecheck.c`**) — the picture reader,
`core/image.c` over `vendor/udecode`, against Pillow. It writes its own
small files: JPEG from Pillow's encoder at 4:4:4, 4:2:2, 4:2:0 and 4:4:0,
progressive, restart markers, gray, CMYK, YCCK, the extremes of quality and
all eight EXIF orientations in both byte orders; PNG from a writer of its
own at every colour type and bit depth, palettes with and without tRNS,
tRNS on gray and RGB, Adam7, every filter; and the refusals (arithmetic,
lossless, cut short, WebP). Each is read by `tests/imagecheck` exactly as
`--image` reads it and held byte for byte to transformers' `load_image`
(`exif_transpose`, then `convert("RGB")`), except where pinfer departs on
purpose - alpha is laid on white and held to Pillow's paste on white, a
16-bit gray PNG keeps its high byte - and two orientations udecode does not
report (a PNG's eXIf, XMP alone), which it notes and holds to the picture
as stored. Then the encoder's resize, against Pillow's bicubic, and the
digest. With the Qwen3.5 checkpoint and transformers, its processor's
`pixel_values` too, on the PIL backend (held) and the torchvision one when
it imports (reported). `make check-image`; `IMAGE_PHOTOS=dir` adds real
photographs. About 3 s, or 10 with the processor.

    make check-image IMAGE_PHOTOS="$HOME/pinfer-models/tmp/vision/quant/src/coco"

**`visionserve.py`**, given `--imagecheck` (as `make check-vision` does),
holds a JPEG with an EXIF orientation and an alpha PNG to the PPM of the
pixels the engine reads out of them, on the real encoder: the same logits
from `pinfer logits --image`, the same answer from the server, and a
follow-up that sends the PPM where the first turn sent the file keeps the
image from the prefix cache. It runs on Gemma 4 E2B's fixtures as well as
Qwen3.5's; there the cache also keeps the replayed answer's own K and V,
which the decode kernels wrote and a cold prefill writes with the prompt's,
so on a quantised file the follow-up is held to the same answer within 0.25
of a logprob rather than to the bit (text only, gemma-4-e2b.pnf: -0.834
against -0.872; the f32 file agrees to the last place shown).

## OCR scores: numpy, and no model

**`ocrcomparecheck.py`** — what `pinfer-tools ocr-compare` measures
(`tools/pinfer_tools/ocrscore.py`). `ocrcompare/*.md` are real answers,
unedited: one olmOCR-bench table page as LightOnOCR-3 transcribes it and as
its grounding writes it, as OvisOCR3 writes it in Markdown and in its JSON
layout (twice: at 2304 image tokens it wrote a box with a fullwidth comma
and a label it never closed, and all 28 elements are read, those two a field
at a time), and as Xiaomi-OCR-0 writes it with its tables rewritten as HTML;
an arXiv page with `$ $` and with `\( \)`; and a Chinese OmniDocBench page.
Each `.txt` beside one is the plain text the normalizer makes of it, read
when it was written; `--golden` rewrites them, and the diff is the review.
Beyond the texts: the five forms of the table page come out as one (Ovis's
Markdown and its JSON to the character), the arXiv page's two forms within a
CER of 0.01, and 29 rules one line each (a numbered list keeps its numbers,
`$5 and $6` stays prices, Hangul keeps its spaces, a formula holds escaped
dollars). The distance against known pairs (kitten and sitting are 3 edits),
300 random pairs against a plain DP, and two 10,000-character pages whose
distance is exact by construction (50 deletions, 40 insertions); one `$`
before a 200,000-character line, which has to plain in under half a second
(the rule for a single `$` once took 7 s at 40,000); word F1; the paired t
against the bake-off scorer's own formula. A reference's furniture (its
headers, footers and page numbers between `<furniture>` tags): the mask
`marked` makes of four references, 600 random pairs with random free
characters against the plain DP made to cost them nothing, and an answer
with its furniture and the same answer without it scoring alike against
one marked reference (CER, F1, a misread word in the body and all), kept
1.00 and 0.00, once on a made-up page and once on LightOnOCR-3's reading of
OmniDocBench's page-3f8eed58. `ocrcompare/odbref.py`'s reading order,
truncation merges and marked furniture on a made-up page; a PDF's pages and
text layer through stand-ins for poppler's tools; a draft reference from a
stub of an OpenAI-compatible endpoint on 127.0.0.1 (the request, the key
from the named variable, the draft read back as a draft); the diff's
furniture dimmed rather than struck as an error; and the command end to end
against a stand-in for pinfer: the run, `scores.tsv`, `report.html` whole in
one file, a rerun that calls nothing, a reference added later that calls
nothing, the same reference marking its furniture (kept 1.00 for the file
that writes it, under 0.5 for the one that does not), and new `PINFER_OPTS`
or a rebuilt pinfer that read every page again. `make check-ocr-compare`, about
2 s.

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

`make check-python` runs the first two over every model in `CHECK_MODELS` that
has a checkpoint on the machine (`make check-smoke` runs `smoke.py`, below, on
one file per family, and on all of them with `FULL=1`): MiniCPM5-1B and 2B, Spark-X2.5-1.7B,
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

## Measurement sets

**`visionset.py`** and **`visionsample.py`** — the images a vision encoder's
quant is chosen on, and the f32 reference it is measured against. Not part of
`make check`: the set is downloaded once, into a directory outside the tree,
and the reference needs transformers and a CUDA card.

    python3 -I tests/visionset.py ~/pinfer-models/tmp/vision/quant
    python3 tests/visionsample.py greedy SET --hf-dir dl/Qwen3.5-0.8B [--pixels pinfer]
    python3 tests/visionsample.py sample SET --hf-dir dl/Qwen3.5-0.8B [--pixels pinfer]

The set is 220 images, a third of them photographs, because the expectation
(unmeasured when the set was made) is that fine detail - text - is what a
quantised encoder loses first:

| category | images | questions | from | licence | f32 greedy right |
|---|---|---|---|---|---|
| photo | 66 | 120 | COCO val2014 + VQA v2 human answers | CC BY 2.0 (Flickr), answers CC BY 4.0 | 80.8% |
| scene | 54 | 78 | OpenImages + TextVQA human answers | CC BY 2.0 (Flickr), answers CC BY 4.0 | 56.4% |
| ocr | 40 | 40 | one line, 4 fonts x 10 sizes, 7-28 px | rendered here | 85.0% (7 px 1/4, 8 px 2/4, 9 px 3/4, 10+ px all) |
| chart | 24 | 72 | matplotlib bar, line and pie charts | rendered here | 93.1% |
| doc | 20 | 53 | receipts, tables, invoices | rendered here | 92.5% |
| screen | 16 | 56 | terminal sessions, settings dialogs | rendered here | 85.7% |

COCO's images carry their Flickr licences and most are NC or ND, so a COCO
image is in only when COCO lists it CC BY (or no known restrictions) and its
Flickr page still said so when the set was built; the page also gives the
author, which COCO does not carry. OpenImages lists every TextVQA image as CC
BY 2.0 and asks users to check; Flickr stopped serving pages to this host
partway through (429, then 403), so 13 of the 54 were checked and 41 rest on
OpenImages' per-image listing, which `MANIFEST.tsv` says image by image. Only
questions the annotators agree on are used (8 of 10 on one answer for VQA v2,
6 for counting, 5 for TextVQA), and an answer is right when it matches one
that 3 or more of them gave. The rendered images' answers are exact by
construction and every canvas fits a 256-token budget unresized, so the OCR
ladder's px is the px the encoder sees.

Two measurements, both paired against f32 and both taken over images:

  * **nll of the model's own answers.** `sample` draws each image's answer
    from transformers' fp32 model at temperature 1, top_p 1, top_k 0 (256
    tokens at most, seed fixed per image) and keeps the token ids; a build
    scores those ids, and its nll above f32's estimates KL(f32 ‖ build), the
    method of README's "Gemma 4 E2B, measured on what it is for". `nll A B`
    is the mean of the images' differences with t over images, per category.
  * **changed answers.** `greedy` asks every question with "Answer the
    question using a single word or phrase."; `score SET build.jsonl --ref
    f32.jsonl` counts what f32 gets right and the build gets wrong, and the
    OCR ladder per text size.

A model whose float32 does not fit the card takes `--dtype bf16`, the
checkpoint's own dtype, which is the weaker reference: its answers are
bf16 arithmetic's, so a build is held to them and not to the model in
float32 (Qwen3.5-9B's is 38.6 GB). `--device cpu` runs either on the host.

The pixels are an argument (`--pixels hf|pinfer`): the reference answers
must be sampled from the pixels the engine will see, and every output line
carries the resized size and the FNV-1a digest pn_vision_encode keys its
cache on, so a mismatch is caught (`teacher` refuses one). `teacher
--fake-quant` scores the samples with the tower's Linear weights put through
pinfer-tools' own quantisers in transformers: a preview that proves the
harness sees a difference, not a measurement of a pinfer build.

The provisional reference (Qwen3.5-0.8B, transformers' PIL processor at
262144 pixels, 2026-10-14) is 41306 answer tokens, 3.2 s an image on the
RTX 5090 with the reference nll pass included; the greedy pass is a minute.
Sampled from the encoder branch's Python preprocessing instead, all 220
answers come out token for token the same: the resized pixels are the same
bytes and pixel_values differ by at most 6e-8. The preview, weights only:

| tower Linears | nll vs f32 | t | photo | scene | ocr | chart | doc | screen | f32 right, this wrong / back |
|---|---|---|---|---|---|---|---|---|---|
| `q8_0` | +0.08% | 3.12 | +0.06% | +0.16% | +0.10% | +0.01% | +0.08% | +0.00% | 1 / 0 |
| `q6_k` | +0.41% | 4.45 | +0.41% | +0.82% | +0.24% | +0.14% | +0.06% | +0.24% | 7 / 1 |
| `q4_k` | +4.35% | 11.25 | +4.67% | +6.23% | +5.79% | +1.09% | +1.05% | +2.31% | 14 / 9 |

A pinfer build is measured with the same two commands and `--pnf FILE`
in place of `--hf-dir`: `teacher` scores the samples through `pinfer logits
--reply` and `greedy` asks through `pinfer run --temp 0`, one process per
answer, `--image-tokens N` for another budget. The f32 file (f32 text, f32
tower) reproduces transformers' nll of its own answers to +0.00002 nats (t
0.68); README's "Qwen3.5's image encoder, measured on what it is for" has
the ladder this chose the shipped tower and budget from.

The same commands run Gemma 4 E2B and E4B: `--hf-dir`'s config says which,
and with it Gemma4ImageProcessor's layout, the template's `<|image|>`
widened between `<|image>` and `<image|>`, the stop tokens, and the budget
as `--max-tokens` (the processor's `max_soft_tokens`, 280 by default)
rather than `--max-pixels`.

And LFM2.5-VL: Lfm2VlImageProcessor's tiles, markers and thumbnail, the
template's `<image>` widened between `<|image_start|>` and `<|image_end|>`,
and `--max-tokens` in the engine's sense, tiles and thumbnail together
(256 never tiles; 2816 is the checkpoint's processor). It needs
torchvision, which transformers' processor for it requires.

And North-Micro-Vision: Qwen2-VL's processor, as Qwen3.5's, the template's
`<|IMAGE_PAD|>` widened between `<|VISION_START|>` and `<|VISION_END|>`,
and `<|END_OF_TURN_TOKEN|>` to stop on. transformers 5.17.0's text rotary
for it is not the one the checkpoint was trained with (README,
"North-Micro-Vision, measured on what it is for"), so `visionsample.py`
and `visionref.py` put 5.16.0's back
(`pinfer_tools.ref_cohere.use_516_rotary`) before they load it. `visionref.py`'s dumps for it carry DeepStack's three
sets after the rows, and `visioncheck.py` feeds them to the engine with
the rows.

And LFM3-VL: Qwen2-VL's resize and patch layout at `--max-tokens` (256,
the file's), the template's `<|image|>` widened between `<|vision_start|>`
and `<|vision_end|>` at the text's own 1-D positions, and the checkpoint's
own model and processor (`modeling_lfm3_vl.py`,
`image_processing_lfm3_vl.py`), read before they are run. They need a
transformers that can import them (5.21 can, the venv's 5.17 cannot) and
torchvision for the processor's resize.

**`visionembed.py`** — EmbeddingGemma 2's image embeddings against
sentence-transformers (`ref`, once, needs torch), and through `pinfer embed
--image` and `/v1/embeddings` content parts (`check`, standard library, in
`make check-vision`): the cosine of each vector to its reference, whether
each caption still ranks its own picture first, and the server's vectors
the CLI's to the bit. `ladder` measures a tower's quant on the set above:
every picture's cosine to the f32 tower's vector, and text-to-image
retrieval with the 66 photographs' COCO captions and the OCR pictures'
lines as queries against all 220.

On this set the nll is the sharper instrument: at `q4_k` the answers churn
both ways (14 lost, 9 gained of 419) while the nll reads t 11. And the
photographs lose nearly as much as the scene text, so "text breaks first"
is not what the preview shows; the rendered documents, charts and screens
lose least.

## On the board

**`membw.c`** — the memory bandwidth a decode step can actually reach, which
is the ceiling every decode number is measured against.

**`imagebench.py`** — what a picture costs to decode, the numbers
`core/image.c`'s caps were chosen from: a phone's 12 Mpixel JPEG, large PNGs,
and at each cap the slowest files udecode has per pixel and per byte. `make`
on a host with numpy, Pillow and cjpeg writes them; `run` needs only the
standard library and `tests/imagecheck`, so it runs on the board.

    python3 tests/imagebench.py make DIR --cap 12 --cap 48 --cjpeg cjpeg
    python3 tests/imagebench.py run DIR tests/imagecheck

**`climb.sh`** — sync, build, kcheck, the memory ceiling, then bench N times.
