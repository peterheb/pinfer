# Changelog

## 0.3.0 (2026-12-03)

0.3.0 is the first release since 0.2.0. `models.json` lists 48 shipping
files, and every file carried over from 0.2.0 has been rebuilt or
retagged: q4_1 is
gone from the shelf, replaced by K-quants (`q4_k`, `q6_k`) the
converter writes itself, `q4_0` at the publisher's own block, and `q8_0`
where a model is too fragile for less. Pictures, OCR, tool calling,
embeddings, reranking, decision models and mixtures of experts are new,
and so are four architectures (`gemma4`, `cohere`, `ling3`, `modernbert`).
Windows x64 and arm64 builds are new, and so are real kernels for x86 and
for ARMv8.0. Sampling now follows transformers' and vLLM's rules, and every
reasoning file carries its own measured think budget. From this release on,
a quant is chosen by a paired GSM8K eval against `q8_0` (CLAUDE.md,
Measuring); files chosen before 2026-11-24 were picked by paired nll, and
README says which is which.

### Models

New files, with the quant `models.json` records and the board they were
measured for:

- Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B, `q8_0`; `pinfer embed`, `pinfer rerank`.
- EmbeddingGemma 2, `q8_0` with a `q6_k` embedding; text and, through its tower, images.
- K2-Horizon-0.9B (`q6_k`, a GGUF repack), 3.7B and 7B (`q4_k` + imatrix); the 7B for an 8 GB Pi 5.
- K2-Type-0.9B, `q8_0`: a decision model (recipe 2: a marked prompt and a pointer head).
- MiMo-V2.6-Distill-Qwen-9B, `q4_k`, text only, with its own `mimo` template; 8 GB Pi 5.
- Gemma 4 E2B, `q6_k` with a `q4_k` per-layer token table left on disk (3385 MB with its tower).
- Gemma 4 E4B, `q6_k` with `w_up` at `q4_k`, image tower `q8_0`; 8 GB Pi 5.
- NVIDIA Nemotron 3.5 Bolt E4B, `q6_k`, table `q4_k`, template `gemma4-bolt`; 8 GB Pi 5.
- LFM2.5-VL 450M, 1.6B and 3B, `q4_k` text with a `q8_0` SigLIP2 tower.
- LFM3-1.7B, `q4_k` + imatrix; LFM3-VL-2B, `q6_k` with `w_gate`, `conv_in` and `wq` at `q4_k`, + imatrix.
- d1-3B and d1-2B, `q8_0`: Liquid's decision models with picture input (d1-2B at 768 image tokens); 4 GB Pi 5.
- Spark-X2.6-4B, `q4_k`, template `spark26`; 4 GB Pi 5.
- North-Micro-Vision-Instruct (Cohere, 2.4B), `q4_k` text, `q8_0` tower.
- Xiaomi-OCR-0, LightOnOCR-3-0.8B and OvisOCR3, `q6_k` with a `q8_0` tower: OCR files, each with its tasks.
- Aion-1.0-Instruct-2.3B, `q6_k` + imatrix, picked by GSM8K over the nll ladder's `q4_k`.
- Ling-3.0-tiny (7.9B, 1.3B active), `q4_k` with `v_b`, `w_down` and the head at `q6_k`, by GSM8K; 8 GB Pi 5.
- LFM2.5-24B-A2B (4 of 64 experts), `q4_k` + imatrix, 13590 MB, by GSM8K; a 16 GB Pi 5, 8.6 tok/s decode.

Carried over from 0.2.0 and rebuilt:

- MiniCPM5 1B/2B `q6_k`; SmolLM2-135M/360M `q8_0`; SmolLM2-1.7B, SmolLM3-3B, Llama 3.2 1B/3B, Granite 4.0-1b, 4.2-3b and 4.2-8b `q4_k`; Granite 4.0-350m `q6_k`.
- LFM2.5 230M, 350M, 1.2B and 2.6B at the publisher's `q4_0` (18 bytes a block), 5.8-8.4% smaller than the 0.2.0 repacks.
- Spark-X2.5-1.7B `q6_k` + imatrix, Spark-X2.5-4B `q4_k` + imatrix.
- Qwen3.5 0.8B and 2B `q6_k`, 4B and 9B `q4_k`, each now with its image tower at `q8_0`.
- Every chat file retagged with its card's sampling penalties, its measured think budget and its license texts; Llama 3.2 reconverted with its RoPE band (see Fixes).

mmBERT-small (ModernBERT, `f32` body, `q8_0` embedding) is in `models.json` as `internal`, not shipping.

### Engine

- Weight types `q4_k`, `q6_k` and `q4_0`, with kernels on every backend.
- Image input: JPEG and PNG decoded in the engine (`udecode`, vendored), binary PPM; `--image`, `/image` in a chat, `--image-tokens`. Towers for Qwen3.5, Gemma 4, LFM2.5-VL, LFM3-VL, North-Micro-Vision and d1; a tower is loaded only at the first picture.
- OCR: a file's tasks by name (`--task`, `pinfer info` lists them); one picture with no task named is the file's own page task; small pages enlarged toward 2048 px, at most 4x (`--no-enlarge` turns it off); an answer cap of 12288 tokens for a layout and 6144 for the rest; Xiaomi-OCR-0's OTSL tables written as HTML (`--tables`).
- Tool calling (`--tools` with `--messages`): calls constrained to each family's own syntax for Qwen3.5, Granite 4.0 and 4.2, MiMo, LFM2.5, LFM3, Gemma 4, Nemotron Bolt, MiniCPM5, Spark-X2.5 and X2.6, SmolLM3, K2-Horizon and Ling 3.0 (docs/tool-calling.md).
- JSON mode enforces a `json_schema`, and a model may reason before the JSON's first byte (reasoning capped at half of `max_tokens`).
- Decision models: `pinfer decide` (recipes 2 and 3), for d1 and K2-Type.
- Encoders: `pinfer embed` and `pinfer rerank`; ModernBERT with per-position token-classification heads.
- Mixtures of experts (`core/moe.c`) for Ling 3.0 and LFM2-MoE; Ling 3.0's KDA linear attention and MLA (`arch/ling3.c`).
- Gemma 4: per-layer token table read from flash, KV sharing across layers, the logit softcap as a kernel.
- A two-stage output head: a 2-bit sketch ranks the vocabulary and the exact dot runs on a sixteenth of it, during generation only; `PN_HEAD=exact` turns it off.
- Reasoning budgets per file (`gen.think.budget`), and `--reasoning-effort` for Granite 4.2, K2-Horizon and Spark-X2.6.
- The default context comes from the file and the board: twice the think budget plus 4096 for a file that reasons, held to what memory fits, with a floor sized for small boards (Pi Zero 2 W).
- The KV cache, scratch and RoPE tables are committed as positions are reached, not at load.
- A core-aware thread pool: cores timed and pinned fastest first, decode readers and width probed per file on whole tokens, idle workers parked, High QoS asked of Windows (`PN_POOL_PIN`, `PN_POOL_QOS`).
- Kernels: real ARMv8.0 NEON kernels for `q4_0`, `q4_k` and `q6_k` (Pi 3, Pi 4, Zero 2 W); real AVX2 kernels, VNNI and a 16-row zmm panel chosen at run time, and AMX tiles for `q8_0`, `q4_0`, `q4_k` and `q6_k` prompts on Sapphire and Granite Rapids.
- Windows x64 and arm64 builds through `core/os.h`; the x64 `.exe` computes Linux's bits (`core/libm.h`'s own exp, log and tanh), and arm64 Linux and Windows agree (`-ffp-contract=off` on neon-dp).
- Determinism: every int8 path matches `backend/ref` bit for bit (kcheck), and a request gives the same bits cold or warm (`make check-det`).
- Terminal: the chat's Markdown rendered as it streams (`core/mdterm.c`), `NO_COLOR` and `TERM=dumb` honored, `/new` starts a conversation, a mistyped slash command is an error.
- Text output is always well-formed UTF-8; a character split across tokens comes out whole.
- `pinfer --version`; the version in the usage line and `bench`'s banner; a warning when the binary runs under emulation (Prism, Rosetta).
- `bench --json` writes one record a run; `bench --image` times a picture's encode.
- `.pnf`, adapter and steering-vector loading hardened per docs/MEMORY_SAFETY.md.

### Server

- `GET /` serves the chat page, built into the binary; a file that reads pages gets an OCR workspace with layout boxes drawn over the page.
- `/v1/embeddings` (text and image content parts), `/v1/rerank`, and `/v1/systemone` and `/v1/decisions` for decision models.
- Tools, `tool_choice` and `tool_calls` on `/v1/chat/completions`; `response_format` with a `json_schema`.
- Images as `image_url` content parts; `"task"` and `"enlarge"` for OCR files.
- OpenAI conformance: text content-part arrays read, `max_completion_tokens` and `reasoning_effort` honored, `n` > 1 a 400.
- `enable_thinking` read at the top level or inside `chat_template_kwargs`.
- A second snapshot at the end of the system turn, so a new conversation under a shared system prompt reuses it on windowed and hybrid files.
- A client that hangs up stops its generation.
- `/v1/models` lists each file's endpoints, its reasoning and its OCR tasks.

### Tools and converter

- A K-quant encoder of its own (bf16 to `q4_k`/`q6_k`, with an importance matrix); `--promote` for tensor classes kept at a wider type; `--lmhead`, `--ple`, `--embed`, `--vision-type`.
- GGUF passthrough for `q4_k`, `q6_k` and `q4_0`; a GGUF file's name taken from the file, not `general.name`.
- Converters for every new architecture and tower, with float64 references; RoPE scaling (`llama3`, `yarn`) read from the config.
- Provenance in every file: family, parameters, revision, source SHA-256, URLs, license, recipe, `pinfer_min`.
- Sampling defaults and think budgets from each model card (`gendefaults`); `pinfer-tools retag` rewrites a file's metadata without touching its payload.
- An optional GPU path (`--device`) for the K-quant search and the float64 reference, byte-identical to numpy.
- `pinfer-tools ocr-compare`: which OCR file reads a set of pages best, and how fast.
- `pinfer-tools export-hf` and `lora-targets`, to train against the file that is served.
- `tools/models-upload.sh`; `models.json` gives each file's address on models.pinfer.dev and its SHA-256.

### Changed behavior

- The repetition penalty counts every distinct id of the context (prompt, earlier turns, answer) once, as transformers and vLLM do; it was each occurrence among the last 256 generated tokens. The presence penalty counts the answer only.
- No repetition penalty inside a reasoning block.
- A file with no `gen.repeat` gets 1.0, not 1.05. A 0.2.0 file carries none, so it now samples without a penalty.
- With both `top_k` and `top_p` set, `top_p` is a share of the top k's mass; with neither, every id down to `min_p` is a candidate, not the 1024 most likely.
- The think budget comes from the file; the engine's fallback for a file without one went from 384 to 6144.
- Without `-c`, the context depends on the file and on the board's free memory (see Engine), and `-v` says why.
- Every flag's number is checked against its range (`-t 2500`, `8x` and `abc` are refused); `pinfer serve` refuses an unknown option, a flag missing its value and a second model path.
- Embedding, reranking and decision files answer only their own command and endpoint; asked to chat they say which.
- An OCR request is a task when it names one or sends one picture alone; a prompt that matches a task's text word for word is no longer that task.
- `serve` returns 400 for audio, video and file content parts, which it used to drop; a picture sent to a text-only file is a 400 at any size.
- A log-prob token that is a stray byte is written as `\xNN`; a byte that is part of no character is U+FFFD.
- A file names the oldest engine it is for (`pinfer_min`). This build warns when a file asks for a newer one, and refuses with that version named when the file's architecture is unknown. The converter now writes `pinfer_min` 0.3.0.
- A 0.2.0 binary reads none of this release's K-quant or `q4_0` files, nor its new architectures: update the engine before the files.
- The converter's `--vision-act-f32` is gone; no shipped file used it.

### Fixes

- `pinfer serve` on macOS (Apple clang 21) crashed in `accept()` on its first connection; mdterm's static `accept` shadowed libc's.
- `serve` put the file's BOS ahead of a chat prompt whose template had already written one, so every such chat file read its prompt with two.
- Llama 3.2's `llama3` RoPE scaling was dropped by the converter; the 0.2.0 files carry the unscaled band.
- K2-Horizon's GGUF path permuted q/k where the writer had not.
- Qwen3.5-9B was missing its output head.
- Granite's tied rescale put every K-quant super-scale in fp16 subnormals; it moved into the final norm.
- A drafted chunk ran a second exact head for rows nothing read.
- An activation block whose scale is not a normal float quantizes to zeros on every backend, where backends disagreed.
- A 32-bit Raspbian build (ARMv6 default) links again.

## 0.2.0 (2026-09-15)

Milestones M6 to M10: a cached transcript, persistent connections, sampling
defaults read from the file, a thinking budget, prompt-lookup drafting, and
JSON mode.
