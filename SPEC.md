# pinfer — requirements and design brief

A small, readable inference engine for language models of 4B parameters and
under, on single-board computers. The successor to three engines already
written, which this document borrows from freely and cites by path:

| engine | where | runs | lines of C |
|---|---|---|---|
| `pix5` | `~/pi5cpm5` (this box) and `syl-demo:~/pi5cpm5` | MiniCPM5 1B/2B on Pi 5 | 8.3k (2.0k of it converter + GGUF reader) |
| `pixmini` | `syl-demo:~/pixmini` | Spark-X2.5 1.7B/4B on Pi 5 | 5.2k |
| `pix`/`sx` | `syl-demo:~/pix` | Spark-X2.5 on Pi 5 *and* Strix Halo (ROCm) | 6.3k incl. HIP |

Each of those knows exactly one architecture and one machine. That discipline
is what kept them small and fast, and pinfer keeps it at the level of a *build*
rather than a *codebase*: one binary still knows one machine, but the tree
holds a few architectures and a few backends, and `make` picks.

This is a brief for a separate build session. It says what to build, what
to lift from the existing engines and from where, and what not to do. It is
opinionated where the existing code has already settled a question and
explicit about the places where the answer is still "measure it".

---

## 1. Goals, in priority order

1. **Tiny and legible.** Core engine under ~4k lines of C; each architecture
   module ≤ 300 lines; each CPU backend ≤ 1.2k lines. Someone should be able to
   read `forward()` in one sitting and every line above it should exist to make
   one of its lines fast. `pix5`'s README ("The code" section) is the standard.
2. **Bandwidth-bound decode on the Pi 5.** pix5 sustains 99% of measured DRAM
   bandwidth (13.7 GB/s) on a 1B model at 17.2 tok/s. pinfer must match that on
   the same file, or the refactor cost something.
3. **A few architectures, a few backends, one file format.** Build-time
   selection, no runtime plugin system, no dlopen.
4. **Specialisation is the point.** Steering vectors and LoRA adapters are
   first-class runtime inputs, produced by a Colab notebook. A ≤4B model's best
   use is a narrow downstream task, and pinfer should be the reference for
   how to do that end to end on cheap hardware.
5. **Educational.** Every non-obvious decision is written down next to the
   code, with the measurement that justified it. Copy the tone of
   `pi5cpm5/src/pix.h` and `pi5cpm5/README.md`.

## 2. Non-goals

- Reading GGUF or safetensors at runtime. Conversion is offline, in Python.
- Jinja. Chat templates are per-model C functions (≈30 lines each).
- Batching, multi-user serving, continuous batching, paged attention.
- Speculative decoding, vision/audio, tool-calling JSON schemas (v1).
- A BLAS, an autograd, a tensor library, or a graph IR.
- Windows native. POSIX only; Windows users build under WSL.
- Quantising on the device. The converter quantises, or repacks the authors'
  quantisation, and it runs in Python wherever numpy runs.
- Supporting every ggml block type. Two runtime weight types (§6).

## 3. Lessons carried over (what to lift, and from where)

These are the techniques the three engines converged on. Every one is
measured, not assumed; the measurement is in the cited README.

**Kernels and memory** (`pi5cpm5/src/model.c`, `pi5cpm5/README.md` "How it is fast"):
- Activations quantised to int8 once per matmul, then `SDOT` against 4-bit or
  8-bit weights. Biggest single win on Cortex-A76.
- Row layout: scales up front, quant run 16-byte aligned (`pix.h`, "Quantized
  row layout"). Identical on NEON and ROCm, so it is the format's layout, not
  a backend's.
- Decode on half the cores, prefill on all. Two readers saturate the Pi 5's
  memory; four lose 8%. `pix_gemv_threads()`, env override `PIX_GEMV_THREADS`.
- Prefill interleaves four weight rows so by-element `SDOT` fills all four
  accumulator lanes (`pack_q4_panel`, `panel_gemm`). `PIX_CHUNK=64` tokens.
- Every elementwise step runs on the pool too (`parallel_for` with a minimum
  work threshold): a serial 4% costs 16% of wall clock at four cores.
- Prefault the weights sequentially at load and report MB/s, because an SD
  card at 90 MB/s makes lazy faulting look like a slow model.
- **q6_k is PAST the crossover and still worth it.** Its 26.25 bytes per 32
  was the one cell of the old table that was right, but the rejection rested
  on the same one-reader-at-a-time comparison: at two readers the budget is
  twice the memory term, and q6_k needs 4.68 ns against 3.94. It is therefore
  arithmetic bound where q8_0 is memory bound, and still **-7.9%** against it
  at two readers (-22.5% at three, where it is memory bound and collects the
  whole byte ratio). On a mixed q4_k/q6_k file at two readers that is -3.9%
  of a decode token; the reader count would have to become per-type to get
  the rest, which is measured and not done.
- **q4_1 is near the crossover on the A76 and q4_k is on it.** The table that
  rejected Q4_K-at-source-width scored it at q6_k's 26.25 bytes per 32
  weights; Q4_K is 144/256 = 18.00, so it reads 10% *fewer* bytes than q4_1
  rather than 31% more. Measured 2026-09-16: `--type q4_k` is **-7.5% of a
  decode token** against the same GGUF repacked to q4_1, and **+4.1% of
  prefill**, which is compute bound and pays for the six-bit unpack. Q6_K at
  source width is still only a prediction and nobody has built it.

**Thread pool** (`pi5cpm5/src/model.c` lines ~35–180): generation counter,
spin-then-park workers, single atomic done-counter as the barrier,
`pool_run_n` to run on a subset of threads. ~150 lines, identical in all
three engines. Lift verbatim into `core/`.

**File format** (`pi5cpm5/src/pix.h` "file format"; `pix/src/sx.h`):
header, tensor table with canonical names, tokenizer blob, 64-byte-aligned
tensor data, whole file mmap'd, nothing copied. Proven portable across NEON
and ROCm byte-for-byte.

**Tokenizer** (`pi5cpm5/src/tokenizer.c`, `tokdata.h`): the converter
resolves byte-level BPE into raw bytes and integer merge triples, so the
runtime never touches the GPT-2 unicode alphabet or hashes strings in the
merge loop. Pre-tokenizer is hand-coded per model (3-stage for MiniCPM5,
4-stage for Spark) using generated Unicode category tables (`unicode.h`,
`tools/gen_unicode.py`). No regex engine.

**Converter lessons that must survive the move to Python**
(`pi5cpm5/README.md` "Checking it, rather than believing it"):
- llama.cpp permutes q/k rows when writing a `llama` GGUF (adjacent-lane vs
  split-half RoPE). Undo it on the way in if the engine follows HuggingFace's
  convention. Whether it permuted is per-architecture and not per-file: the
  NEOX arches are written unpermuted, and the K2-Horizon GGUFs are among them
  (`convert.py`'s `GGUF_LLAMA_ARCHS`). Dequantize one tensor and measure it
  against the checkpoint; the wrong choice reads as ~1.39 relative rms, which
  is uncorrelated, and still generates fluent text.
- Repack, don't requantise: carry the authors' Q4_K integers into q4_1 and
  Q6_K into q8_0 exactly; only the scale is rewritten. Q4_K_M's mixed
  allocation is worth 5% perplexity over a uniform q4_1 from bf16, and 9.05%
  (t 6.78) on K2-Horizon-0.9B. It is not free in bytes: q4_1 is 5.0 bits
  against Q4_K's 4.5 and q8_0 is 8.5 against Q6_K's 6.5625, so the repacked
  file is larger than the GGUF it came from. **`--type q4_k` removes the
  Q4_K half of that cost** by keeping the super-blocks whole - same quality
  (paired nll, +0.10%, t 0.95, indistinguishable), 6.9% fewer bytes. It is a
  passthrough and not a quantiser: there is no bf16 -> Q4_K path, because
  what Q4_K_M is worth lives in llama.cpp's per-sub-block scale search and
  not in the block layout.
- The same cost runs the other way on a **Q4_0** source, and further: Q4_0 is
  `d*(q-8)` and q4_1 is `q*D + M` with `D = d`, `M = -8d`, so the repack is
  exact in value and spends 20 bytes per 32 weights where the publisher spent
  18 - an fp16 per block on a min that is a fixed multiple of the scale
  beside it. **`--type q4_0` keeps the 18.** Bit-identical logits, 5.9-8.5%
  off the read per token of the four LFM2.5 QAD files, and measured -5.3%
  (350M) to -7.8% (1.2B) of a decode token on a Pi 5. Passthrough with no
  encoder at all.
- A GGUF's RoPE band is metadata like any other (`<arch>.rope.scaling.*`) and
  has to be read. K2-Horizon-0.9B's YaRN band moves 26 of its 32 inverse
  frequencies, the worst by 94%.
- fp16 subnormals: ggml Q6_K stores its super-scale as one. numpy's
  `astype(np.float16)` makes this bug class go away, which is one of the
  reasons conversion moves to Python.
- Multiple stop tokens (`eos_id`, `eos_id2`). The GGUF drops one; recover it
  from the vocab. `make smoke` is the only test that notices.

**Validation tooling** (`pi5cpm5/tools/`): numpy float64 reference forward
(`ref_minicpm5.py`, `pix/tools/ref_spark.py`), `logits --ids` for token-level
comparison, `ppl --dump-nll` plus `nllcmp.py` for *paired* perplexity
comparisons (4× tighter error bars than unpaired), `m5compare.py`,
`m5digest.py`, `bytebudget.py`, `decodefit.py`, `membw.c`, `smoke.py`.
All of this generalises to any `.pnf` file and should move over.

**What was literally shared already** (diff of pi5cpm5 vs pixmini `src/`):
`json.c/h`, `unicode.h`, `tokdata.h` are identical; `serve.c` differs by 10
lines; the pool, sampler, fp16 helpers and CLI scaffolding are near-identical.
That is the `core/` directory, and it is already written.

## 4. Architecture of the tree

```
pinfer/
  core/            portable C11, no intrinsics, compiled into every build
    pnf.h          file format: header, tensor table, param table, row layouts
    model.c        mmap, bind tensors by name, prefault, param lookup
    forward.c      the generic transformer loop (§5), calls arch + backend
    pool.c         thread pool + parallel_for               (from pix5 model.c)
    tokenizer.c    byte-level BPE + pretokenizer flavours    (from pix5)
    chat.c         per-model templates, selected by id      (from pix5/pixmini main.c)
    sampler.c      top-k/top-p/temp/repeat                  (from pix5 main.c)
    adapters.c     steering vectors + LoRA (§8)
    json.c/h       as-is
    serve.c        OpenAI-compatible HTTP, as-is
    cli.c          chat / run / serve / bench / ppl / logits / info
  arch/            one file per model family; ≤300 lines each
    llama.c        RMSNorm, GQA, full RoPE, SwiGLU  (MiniCPM5, Llama-3.2-class, SmolLM-class,
                   K2-Horizon; `norm_groups` splits the hidden-width norms)
    spark.c        3:1 sliding/full, per-type RoPE, head gate, GeGLU (from pixmini)
    lfm2.c         10 gated short-conv + 6 GQA blocks, tied embeddings (LFM2 / LFM2.5)
    (later) qwen3.c  llama + q/k norm;  gemma3.c  sliding/full + GeGLU + q/k norm
  backend/         one directory per kernel provider; exactly one is linked
    ref/           scalar C, any POSIX host        (from pix5 model_ref.c)
    neon-dp/       ARMv8.2 NEON + SDOT + fp16: Pi 5, RK3588 boards, Apple M-series (from pix5 model.c)
    neon/          ARMv8.0 NEON, no SDOT: Pi 4, Pi 3 (64-bit), Pi Zero 2 W
    (later) rvv/   RISC-V vector 1.0
    (later) hailo/ whole-model delegate (§7.4)
  tools/           Python: pinfer-tools package (§9)
  notebooks/       Colab: convert, train LoRA, compute steering vectors
  tests/
```

`make BACKEND=neon-dp ARCH="llama spark"` produces `./pinfer`. Default
`BACKEND` is detected from the compiler target: aarch64 with `dotprod` →
`neon-dp`, aarch64 without → `neon`, anything else → `ref`. Default `ARCH`
is all of them; they are small.

## 5. The two seams

There are exactly two interfaces, and both are link-time (a set of functions
with fixed names, one implementation linked in), not vtables. No dispatch in
the hot loop, no function-pointer tables to read past.

### 5.1 Architecture module → generic forward

An arch module contributes three things:

```c
/* arch/llama.c */
const pn_arch pn_arch_llama = {
    .name       = "llama",
    .bind       = llama_bind,      /* pn_model* -> fill per-layer tensor slots by canonical name */
    .forward    = llama_forward,   /* the ~40-line loop, in terms of the op set below */
    .kv_layout  = llama_kv_layout, /* per layer: growing | ring(window) | conv(state rows) */
    .rope       = llama_rope,      /* per layer: theta, rotary dim, convention */
};
```

`forward.c` owns the chunk loop, the KV cache allocation, the RoPE tables,
the scratch buffers, adapters, and the final norm + lm_head. The arch's
`forward` is the body of `forward_chunk` in `pi5cpm5/src/model.c` (lines
~1335–1385) with the architecture-specific lines left in and everything else
factored out. Read that function first; it is the model.

The op set the arch may call, all provided by `core/` on top of the backend:

```
pn_rmsnorm(out, x, w, n, eps)          parallel
pn_matmul(ctx, out, x, W, rows, cols, T)   the only heavy op; picks gemv/gemm, int8 path
pn_rope(v, table, rope_dim)            per-layer table chosen by arch
pn_attn(ctx, layer, q, T, p0, out)     KV write + scores + softmax + weighted sum; ring or growing
pn_ew_add / pn_ew_swiglu / pn_ew_geglu / pn_ew_sigmoid_gate   parallel elementwise
pn_shortconv(ctx, layer, bx, T, out)   depthwise causal conv, width 3 along the sequence,
                                       carry = previous 2 rows per layer (LFM2); parallel over channels
pn_embed(out, W, tokens, T)
```

Anything not on that list is not an op; add it only when a second arch needs
it. Spark's per-head sigmoid gate is the test case: it is one elementwise op,
not a new abstraction. LFM2's short conv is the other: a few dozen lines, and
for the layers that use it the "KV cache" is two rows of carried state, so the
per-layer block-kind mechanism spark already needs (sliding vs full) is the
same one that says conv vs attention here.

The arch id is a string in the file header. `pn_model_load` looks it up in
the compiled-in table; a file for an arch not compiled in fails with a clear
message naming the `make` flag.

### 5.2 Backend → kernels

A backend provides the small set of functions that touch bytes:

```
pn_k_quantize_row_i8(x, q, d, sum, cols, deinterleave)
pn_k_dot_q8_i8(row, cols, xq, xqd, xqs)        decode: one row · int8 activations
pn_k_dot_q4_i8(row, cols, xq, xqd, xqs)
pn_k_pack_q4_panel / pn_k_pack_q8_panel         prefill: 4-row interleave
pn_k_panel_gemm(out, rows, r0, T, ...)          prefill: 4 rows × T columns
pn_k_dequant_row(out, row, type, n)             f32 path (embedding, norms)
pn_k_attn_scores / pn_k_attn_accum              fp16 KV dot and axpy
pn_k_fp16_to_fp32 / pn_k_fp32_to_fp16           (hardware or portable)
pn_k_threads_for_gemv(n_pool)                   memory-system policy (half on Pi 5)
```

`core/forward.c` and `core/pool.c` never see an intrinsic. `backend/ref/`
implements every function in plain C and is the definition of correct; every
other backend must match it bit-for-bit on the int8 paths (they are integer
arithmetic; there is no excuse) and to fp32 rounding on the rest.

A **delegate backend** (§7.4) instead replaces `pn_forward` wholesale:
tokens in, logits out. Tokenizer, chat, sampler, server and CLI are untouched.
This is the seam that lets an accelerator that only runs whole compiled
graphs live in the same binary as the CPU kernels.

## 6. File format: `.pnf`

Keep `.m5`/`.sx` and generalise the header. One file runs on every CPU
backend; the layout is chosen for 16-byte loads on all of them.

```
[pn_header]            magic "PNF\1", version, arch name[32], model name[64]
[pn_param * n_params]  {char key[32]; u32 kind; union {u32 u; i32 i; f32 f;} v}
[pn_tensor * n_tensors] {name[64], type, n_dims, dims[4], offset, nbytes}
[tokenizer blob]       sTOK (pi5cpm5/src/tokdata.h) + pretokenizer flavour id
                       + chat template id + stop token list (up to 4)
[metadata]             key\0value\0 pairs, UTF-8, located by meta_off/meta_size
                       in the header; zero in older files means an empty table
... pad to 64 ...
[tensor data, each 64-byte aligned]
```

- **Params are a key/value table**, not fixed struct fields, so `spark` can
  record `sliding_window`, `rope_theta_full`, `partial_rotary_full`,
  `layer_types` and `llama` can not, without either arch seeing the other's
  fields. The arch's `bind` reads the keys it wants and dies on a missing one.
- **The RoPE band is a param, and its absence means the unscaled band.**
  `rope_scale` is 0 `default`, 1 `linear`, 2 `llama3`, 3 `yarn`; `rope_factor`,
  `rope_low_freq`, `rope_high_freq`, `rope_beta_fast`, `rope_beta_slow`,
  `rope_attn_factor`, `rope_orig_ctx` and `rope_truncate` carry the rest.
  `pn_add_rope` reads them and dedupes a table on all of them, and every one
  is optional, so a file written before they existed builds the table it
  always built, bit for bit. They are stated once for the whole model rather
  than per rope spec, with one exception: `rope_scale_full_only` 1 says the
  scaling belongs to the full-attention layers and a sliding layer turns the
  plain band (`pn_add_rope_sliding`). That is Aion's shape - yarn on its
  full layers, `default` on its sliding ones - and the converter writes the
  flag for it and still refuses a per-layer-type `rope_parameters` that
  scales the sliding layers.

  The compatibility runs one way only. A new engine reads an old file
  correctly; an **older engine reads a scaled file silently wrong**, because
  it ignores params it does not know and builds the unscaled band from a file
  that asked for `llama3`. The engine has no version gate and cannot grow one
  retroactively, so this is an operational rule and not a check: do not leave
  a `.pnf` carrying `rope_scale` beside a binary built before it existed.
- **Tensor names are canonical** (`l12.wq`, `l12.ffn_norm`, `embedding`,
  `lm_head`, `final_norm`), assigned by the converter. The engine never sees
  a HuggingFace or ggml name.
- **Runtime weight types: `f32`, `q8_0`, `q4_1`, `q4_0`, `q4_k`, `q6_k`.**
  Row layouts exactly as in `pix.h` for the first three; the two K-quants are
  ggml's `block_q4_K` and `block_q6_K` copied whole, 144 and 210 bytes per
  256 weights. 144 = 16*9 already gives the alignment the repack exists to
  buy; 210 does not, and that was measured rather than assumed - the
  2-byte-aligned layout holds the two-reader membw plateau at every width.
  `q4_0` is ggml's `block_q4_0` in value (18 bytes per 32 weights,
  `d*(q-8)`) but NOT copied whole: it takes the same two-run split the other
  32-block types take - `[fp16 d * nb][pad][uint8 q * nb*16]`, the scale run
  of q8_0 with the quant run of q4_1 - which keeps the alignment free where
  an array of 18-byte blocks would be 2-byte aligned, and leaves the decode
  loop one demand stream rather than two. Its nibble order stays ggml's
  (byte j = weights j and j+16), so the converter copies the quant bytes and
  the fused kernel reads the activation in plain k order. `bf16` is
  reserved.
- **Tied embeddings** via a param flag; otherwise `lm_head` is its own tensor
  and its type is chosen independently (`--lmhead q8_0` is the measured
  quality/speed lever on MiniCPM5: 31% of decode bytes).
- **Provenance param** (`quant_source`): bf16-requantised vs official GGUF
  repacked. Invisible in the numbers, essential in the README tables.
- Version the header; refuse a mismatch with a message that says which
  converter to rerun.

Accelerator backends that need a compiled artifact (Hailo's HEF) carry it as a
sidecar next to the `.pnf`; the `.pnf` still supplies tokenizer, template,
stop tokens and params, so the user-facing story stays "one model file plus
one accelerator file".

## 7. Backends and targets

### 7.1 `neon-dp` — Pi 5 and friends

Lift `pi5cpm5/src/model.c` kernels unchanged: `quantize_row_i8`,
`dot_q8_i8`, `dot_q4_i8`, `unpack_q4_row`, `pack_q4_panel`, `pack_q8_panel`,
`panel_gemm`, `panel_gemm_q8`, the attention inner loops. Drop `dot_q4k_i8`
and `dot_q6_i8`. Build flag `-mcpu=cortex-a76` with the `-march=armv8.2-a+fp16+dotprod`
fallback from the existing Makefile.

Also covers, untested but by ISA: RK3588 boards (Orange Pi 5, Rock 5 — four
A76 + four A55, so `pn_k_threads_for_gemv` should pin to the big cores),
and **Apple M-series under clang**, which is the dev-host answer in §10.

Acceptance: 1B MiniCPM5 q4_k_m-repacked file, 512-token prompt, 64 generated,
warm cache: ≥ 17 tok/s decode, ≥ 130 tok/s prefill on a Pi 5 4 GB. Same
numbers as `pix5 bench` today.

### 7.2 `neon` — Pi 4, Pi 3, Pi Zero 2 W

Cortex-A72 (Pi 4) and A53 (Pi 3, Zero 2 W) are ARMv8.0: NEON, no `SDOT`, no
fp16 arithmetic, but fp16 *conversion* (`FCVT`) is present, so the fp16 KV
cache stays. The int8 dot becomes `SMULL`/`SMLAL` into int16 then `SADALP`
into int32, roughly 4 instructions per 16 MACs instead of 1. Same panel
layout, same activation quantisation, same file.

Measure before tuning, in this order: `membw` on the board (expect the Pi 4
in the 3–5 GB/s range, the Pi 3 around 2), then `decodefit.py` to get the
board's B and F, then decide whether decode is still bandwidth-bound at q4_1
or has become compute-bound and wants q8_0's cheaper unpack. Do not assume
the Pi 5 answer.

Memory decides the model, not the kernels: Pi 4 has 2/4/8 GB (a 1B q4 at
~800 MB is fine), Pi 3 has 1 GB and Zero 2 W 512 MB, which means a
≤500M-parameter model and `-c 1024`. The `llama` arch covers the SmolLM-class
models that fit there; the converter should have a tested path for one.

Acceptance: `ref` and `neon` produce identical int8 dot results on
`tests/kcheck` rows; `bench` on a Pi 4 reports a decode rate within 15% of
`membw`-predicted for the file.

### 7.3 `ref` — everywhere else

`pi5cpm5/src/model_ref.c` generalised: single-threaded or pool-threaded scalar
C, the definition of correct for every kernel. Builds with gcc or clang on
x86-64, aarch64, riscv64, macOS, WSL. Same CLI, same files, ~50× slower.
It is not the thing being measured, so keep it obvious rather than fast.

### 7.4 `hailo` — a delegate, later

Be honest about what the hardware is. The Hailo-8/8L on the Pi AI Kit and AI
HAT+ has no on-chip DRAM and is built for CNN dataflow; it does not run
transformer decode. The Hailo-10H does, but through HailoRT's GenAI API over
a HEF compiled by Hailo's own toolchain from the original checkpoint, i.e. it
runs the whole model, not our matmuls. The right integration is therefore the
delegate seam from §5.2: `backend/hailo/` implements `pn_forward` by handing
tokens to HailoRT and receiving logits (or, if the API only offers text, an
even higher seam that bypasses our sampler and is called out as such). Nothing
in the kernel interface should be bent to anticipate it; the delegate seam is
the entire accommodation.

### 7.5 `rvv` — later

`ref` already compiles on RISC-V. An RVV 1.0 backend is the same shape as
`neon`: int8 widening multiply-accumulate with vector length agnostic loops.
Only worth writing once there is a board on the desk with `membw` numbers.

## 8. Specialisation: steering vectors and LoRA

This is what makes pinfer more than a smaller llama.cpp, and it is where the
Colab notebook and the engine must agree to the bit on where things plug in.

### 8.1 Hook point

One residual-stream hook, defined once: **the residual stream at the output
of layer `l`, after the FFN residual add**, which equals HuggingFace's
`output_hidden_states[l+1]`. Both the notebook and `forward.c` refer to it by
that definition and nothing else.

### 8.2 Steering vectors — `.pnv`

```
[magic "PNV\1"] [model name, hidden, n_layers] [n_entries]
[{layer u32, scale f32} * n]  [f32[hidden] * n]
```

Runtime: after layer `l`'s FFN add, `x += scale * v_l` for every token in the
chunk. One parallel axpy per steered layer; cost is unmeasurable. CLI
`--steer file.pnv [--steer-scale k]` (k multiplies the file's scales);
server accepts the same as a per-request field. v1 supports one `.pnv` at a
time; several is a loop, add it when someone asks.

Notebook: contrastive prompt pairs through the HF model with
`output_hidden_states=True`, mean difference at the hook point per layer,
write `.pnv`. Include a "verify" cell that runs the same prompt through
`pinfer-tools ref` with the vector applied and through HF with a forward hook,
and asserts the logits agree.

### 8.3 LoRA adapters — `.pna`

Two paths, both supported, because they teach different things:

- **Merged.** `pinfer-tools merge base.pnf adapter/ -o tuned.pnf` merges
  `W + (α/r)·B·A` into the bf16 base and requantises. Simplest to run, costs
  a full model file per adapter, and requantisation moves the numbers slightly
  away from what training saw.
- **Runtime.** `--lora adapter.pna` keeps the quantised base and adds
  `y += (α/r)·B(A·x)` after each targeted matmul. `A` is `[r, cols]`, `B` is
  `[rows, r]`, stored `q8_0` in the same row layout as the base (so the same
  gemv kernel runs them). For `r = 16` on a 1536×1536 projection that is
  ~100 KB against 1.2 MB of q4 weight, about 8% more bytes per token on the
  targeted matrices. This is exactly how a QLoRA-trained adapter is evaluated
  during training, so it is the numerically faithful path, and it lets a Pi
  hold one base and swap adapters per request.

```
[magic "PNA\1"] [base model name, base digest] [rank, alpha] [n_targets]
[{tensor name[64] (canonical), type, offA, offB} * n]  [data, 64-aligned]
```

The converter refuses an adapter whose base digest doesn't match the `.pnf`
it is being applied to; `pinfer info` prints both digests.

Notebook: PEFT QLoRA on the bf16 checkpoint with the 4-bit base, targets
chosen from the canonical names, export with `pinfer-tools export-lora`,
then the verify cell as above. The educational arc of the repo is: convert
→ run → measure → steer → fine-tune → run the adapter on the Pi.

## 9. Conversion and tools: Python, not C

**Decision: conversion leaves the engine.** `pi5cpm5`'s `convert.c` +
`gguf.c` are ~2k lines, 40% of that tree, and three of the four bugs found
while writing it lived there (fp16 subnormal, q/k permutation, dropped stop
token). numpy has correct fp16, `safetensors` and `gguf` are pip packages,
and the LoRA/steering pipeline is Python regardless. What is lost is
`curl … | pix5 convert -` on a bare Pi and the "no Python anywhere" purity.
What is gained is ~2k fewer lines of C, one converter for every arch, and one
toolchain for convert/merge/steer/verify. Publish converted `.pnf` files for
the supported models so the bare-Pi story is `curl` alone.

`tools/` is a small package, `pinfer-tools`, numpy + safetensors + gguf, no
torch (torch lives in the notebooks only):

```
pinfer-tools convert  <hf-dir | file.gguf> out.pnf [--type q4_1] [--lmhead q8_0] [--embed ...]
pinfer-tools info     x.pnf                     header, params, per-tensor digests (m5digest.py)
pinfer-tools compare  a.pnf b.pnf               tensor-by-tensor in float (m5compare.py)
pinfer-tools ref      x.pnf --ids ... --top 3   float64 numpy forward per arch (ref_minicpm5.py, ref_spark.py)
pinfer-tools nllcmp   a.nll b.nll               paired perplexity comparison (nllcmp.py)
pinfer-tools bytebudget / decodefit             the bandwidth model (as-is)
pinfer-tools steer / export-lora / merge        §8
pinfer-tools template-check x.pnf               render pinfer's C template vs HF apply_chat_template, diff tokens
```

Converter rules, carried from `pi5cpm5`: repack official quants rather than
requantise (Q4_K→q4_1 or, with `--type q4_k`, Q4_K→q4_k whole; Q6_K→q8_0;
Q4_0→q4_1 or, with `--type q4_0`, Q4_0→q4_0 at the source's own 18 bytes a
block; exact integers, scale rewritten or not rewritten at all); undo
llama.cpp's q/k row permutation; recover every stop token from the vocab and
config; resolve the tokenizer into the sTOK blob; record provenance; write
tensors sequentially, deterministic bytes (so a future C converter, if anyone
wants one, can be checked against it).

The engine keeps `pinfer info` (header + params + tensor table, no digests)
because it is 40 lines and it is the first thing you run on a file that
won't load.

## 10. Dev hosts

Most Pi users edit on a Mac, a Windows machine, or a Linux desktop. The
answer has three tiers, and the point is that none of them require cross
compilation, emulation, or a container:

1. **Correctness on any host: `make BACKEND=ref`.** Same CLI, same file,
   fifty times slower, which is fine for template, tokenizer, sampler,
   adapter and format work. This is `pix5`'s `make host` and it earned its
   keep every day of that project.
2. **Speed on a Mac: `make BACKEND=neon-dp`.** Apple M-series is aarch64 with
   `dotprod` and `fp16`; the Pi 5 kernels compile under clang with
   `-march=armv8.2-a+dotprod+fp16` and the pool is mutex/cond/atomic, not
   Linux-specific. Expect it to be *faster* than the Pi. The one Linux-only
   call in the tree today (`memfd_create`) was in the converter, which is
   gone. Verify `sysconf(_SC_NPROCESSORS_ONLN)`, `posix_memalign`,
   `clock_gettime(CLOCK_MONOTONIC)` and `mmap` — all present on macOS.
3. **The heavy stuff runs in Colab.** Conversion of anything large, LoRA
   training, steering-vector extraction. The notebook ends by writing a
   `.pnf`/`.pna`/`.pnv` to Drive and printing the `scp` line.

x86 hosts get `ref`. An `avx2` backend is a possible later addition (`sx` has
AVX-512 kernels to lift from), but it is not on the path to anything an SBC
user needs, so it waits for a volunteer.

Add `make remote HOST=pi` that rsyncs the tree and runs `make && ./pinfer
bench` over ssh, because that is the loop everyone actually runs. The build
should also work on the Pi itself with only gcc, make and libc, as today.

## 11. CLI and server

Keep `pix5`'s surface, which is already the right size:

```
pinfer [model.pnf] ["prompt"]        chat, or one answer
pinfer serve  model.pnf [-p 8000]    /v1/chat/completions (stream + not), /v1/completions, /v1/models
pinfer bench  model.pnf
pinfer ppl    model.pnf text.txt [--dump-nll f]
pinfer logits model.pnf ["text" | --ids ...] [--top k] [--all] [--json] [--dump f.npy]
pinfer info   model.pnf
common: -c ctx  -n tokens  -t threads  --temp --top-p --top-k --repeat --seed
        --think  --raw  --no-warm  --steer f [--steer-scale k]  --lora f  --dump-prompt
```

"Exactly one `.pnf` in `./models` means you can leave it out" stays.
The chat loop keeps the KV cache across turns and only prefills new text.
`serve.c` moves over as-is; add `steer`/`lora` as optional request fields.

### 11.1 Logits and logprobs, for teaching

Seeing the distribution is the fastest way to understand what a model, a
quantisation, a steering vector or an adapter actually did, so it is a
first-class output on both surfaces rather than a debugging hatch.

CLI, `pinfer logits` (exists today as `pix5 logits`, `pi5cpm5/src/main.c`
`cmd_logits`): prompt as text or `--ids`; default prints the top-k tokens of
the final position with logit, log-prob and probability; `--all` does it for
every position (the `ppl` path already computes per-position logits in
chunks, reuse it); `--json` emits one object per position for piping into a
notebook; `--dump f.npy` writes the full `[positions, vocab]` fp32 matrix as
a plain `.npy` (a 128-byte header, no library needed) for `pinfer-tools`
and numpy. `--steer`/`--lora` apply here too, which is how the notebooks'
verify cells compare against HF hooks. Chat generation gains `--show-top k`,
printing the top-k alternatives under each generated token as it streams.

Server: implement the OpenAI fields rather than inventing any. Chat and
text completions accept `logprobs: true` and `top_logprobs: N` (N ≤ 20) and
return the standard `logprobs.content[]` objects, in streaming chunks as
well. `/v1/completions` also accepts `echo: true` with `logprobs`, which
returns the log-probs of the *prompt* tokens; that is what a teaching
notebook wants for "how surprised was the model by this sentence", and it
is the `ppl` computation exposed over HTTP. One non-standard addition,
because the educational case needs it and it is ten lines: a request field
`"full_logits": true` on `/v1/completions` returns the whole final-position
logit vector as a JSON array (65k floats, ~1 MB; refuse if `stream` is set).
Softmax and top-k live in `sampler.c` and are the same code in both places.

## 12. Tokenizers and chat templates

- v1 tokenizer is **byte-level BPE only** (GPT-2/Llama-3/Qwen/MiniCPM/Spark
  style). Pre-tokenizer is an enum of hand-coded flavours recorded in the
  blob; today's two (`pi5cpm5` 3-stage, `pixmini` 4-stage) are the first two
  entries. A SentencePiece/Unigram tokenizer (Gemma, Llama 2) is a second
  tokenizer *kind* behind the same `pn_tok_*` API, added only when a
  supported model needs it.
- Chat templates are C functions selected by an id in the blob: `chatml`
  (MiniCPM5, Qwen, SmolLM — with the `<think>` handling from `pi5cpm5/src/main.c`),
  `spark` (from `pixmini/src/main.c`), `llama3` header style. Each ≈30 lines.
  `pinfer-tools template-check` renders the same conversation through HF's
  Jinja and through `pinfer --dump-prompt` and diffs the token ids; that is
  the test, and it runs in CI on the `ref` backend.
- Stop tokens: a list of up to four in the blob. Generation stops on any.
  `tests/smoke.py` asks three short questions and checks for three short
  answers.

## 13. Testing

Everything below exists in `pi5cpm5/tools` or `Makefile` in some form.

- `tests/kcheck.c`: every backend's int8 dot and panel kernels against
  `ref` on hand-built rows at every real width and on rows of a real file.
  Bit-exact for integer paths.
- `tests/fp16check.c`: the portable fp16 converter including subnormals
  (`pi5cpm5/tools/hostcheck.c`). Still needed: the KV cache is fp16 and `ref`
  uses the portable path.
- `pinfer logits --ids` vs `pinfer-tools ref --ids`: token-level agreement
  per arch, on the `ref` and the native backend.
- Paired perplexity (`ppl --dump-nll` + `nllcmp`) for any change to a
  kernel, a format, or a converter default. A claimed "no quality change"
  needs a t-statistic, not an eyeball.
- `smoke.py` for stop tokens; `template-check` for templates;
  `bench` numbers in the README with the board, the file and the cache state.
- `make check` runs the host-side subset on `ref`; `make check-native` runs
  the rest on the board.

## 14. Model targets for v1

Pick by architecture coverage, not by name, and by what fits the boards:

| tier | arch | example class | board |
|---|---|---|---|
| must | `llama` | MiniCPM5-1B/2B (have files, have reference, have numbers) | Pi 5 |
| must | `spark` | Spark-X2.5-1.7B (proves the arch seam: ring KV, per-type RoPE, gate, GeGLU) | Pi 5 |
| must | `lfm2` | LFM2-1.2B (proves the conv seam; ~700 MB/token at q4_1, predicted ≈18 tok/s) | Pi 5 |
| must | `lfm2` | LFM2-350M / 700M (≈220 MB at q4_1: the Pi 3 / Zero 2 W model) | Pi 4/3/Zero 2 |
| should | `llama` | a ≤500M SmolLM-class model, as a second small-board option | Pi 4/3 |
| should | `llama`+qk-norm | a Qwen3-class 0.6B–4B (one 20-line delta to `llama.c`) | Pi 5 |
| later | `gemma3` | needs SPM tokenizer + sliding/full + softcap; only if wanted | Pi 5 |

Ship converted `.pnf` files for the "must" rows.

LFM2 notes: verify head counts and whether q/k carry their own RMSNorm from
each size's `config.json` before writing the module; check whether Liquid's
official GGUFs permute q/k rows the way llama-arch GGUFs do (`pinfer-tools
compare` against a safetensors conversion will say). Licence: the LFM Open
License allows research, personal and commercial use, with commercial use
gated on an annual-revenue threshold (around $10M at the time of writing);
read the current text, and in particular the redistribution terms, before
publishing converted `.pnf` files. LFM2-VL/-Audio (encoders) and the LFM2
MoE (8B total) are out of scope.

## 15. Milestones for the build session

Each has an acceptance test; do not start the next until it passes.

- **M0 — skeleton.** `core/` + `arch/llama.c` + `backend/ref/`.
  `pinfer-tools convert` of the MiniCPM5-1B GGUF to `.pnf`. `pinfer logits
  --ids` matches `pix5 logits --ids` on the same tokens to fp32 rounding.
- **M1 — speed parity.** `backend/neon-dp/` lifted from `pix5`. `bench` on
  the Pi 5 ≥ 17 tok/s decode on the 1B; paired ppl vs `pix5` shows t≈0.
- **M2 — second arch.** `arch/spark.c` from `pixmini`; convert Spark-1.7B;
  logits match `pix/tools/ref_spark.py`; ≥ 10 tok/s decode as before.
- **M2b — third arch.** `arch/lfm2.c` with `pn_shortconv`; convert LFM2-1.2B
  and LFM2-350M from Liquid's GGUFs; logits match a numpy reference written
  for it (`pinfer-tools ref --arch lfm2`); the 350M runs in under 300 MB RSS.
- **M3 — second backend.** `backend/neon/` on a Pi 4 (and Zero 2 W if one is
  around) with a ≤500M model. `kcheck` bit-exact vs `ref`; `membw` +
  `decodefit` numbers in the README.
- **M4 — specialisation.** `.pnv` and `.pna` formats, runtime application,
  both notebooks, verify cells passing against HF hooks.
- **M5 — polish.** `serve` fields, `template-check`, `make remote`, README
  in the `pix5` voice with every number reproduced by a command in the tree.

## 16. Budget

Rough line counts, to be held to:

| part | lines | source |
|---|---|---|
| `core/` | ~3.5k | json 250, tokenizer 550, chat 150, sampler 200, pool 150, serve 300, cli 600, forward+model+pnf 800, adapters 250 |
| `arch/llama.c`, `arch/spark.c`, `arch/lfm2.c` | ~250 each | |
| `backend/ref/` | ~500 | |
| `backend/neon-dp/` | ~1.0k | |
| `backend/neon/` | ~1.0k | |
| `tools/` (Python) | ~2k | most of it already written |

About 6.8k lines of C for three archs and three backends, against 8.3k for
one arch and one backend today. If a milestone pushes `core/` past 4k,
something has been abstracted that should have been measured instead.

## 17. Second build session: M6–M10

Everything below M5 was the engine. These are the parts that make it usable
by someone who did not build it, ordered so each lands on the last and the
one with a risk in it is gated by a measurement, not an opinion.

- **M6 — one primitive, one loop.** `pn_snap_new` / `pn_snap_take` / `pn_snap_restore`
  for the state that cannot be rewound by moving `pos`: a conv layer's carry
  rows, a linear layer's delta state, and a window layer's ring. Attention
  KV rewinds by `pos` alone; the ring already carries `PN_CHUNK` slots of
  slack, so a rewind of ≤ 64 positions needs no copy there. A shared
  generation step in `core/generate.c` that both the chat loop and the server
  drive, replacing the two copies of the loop. The sampler gains `min_p`,
  `presence_penalty`, and a mark/rewind on its repetition history. The default
  token cap becomes -1 (the context is the bound) and the CLI prints
  `[length]` when it was the cap that stopped generation. `--system`;
  `--file` reads a pipe; a missing `.pnf` names itself in the error.
  Acceptance: `make check` unchanged; `PN_NO_I8=1 logits --ids` byte-identical
  before and after on one model per arch; snapshot → 20 tokens → restore →
  the same 20 tokens gives identical logits on lfm2, qwen35 and spark.
- **M7 — the server.** One thread and `poll()`: the listen socket plus up to
  16 clients, non-blocking reads into a per-client buffer capped at 1 MB, a
  30 s idle timeout, a FIFO of complete requests, and a zero-timeout poll once
  per generated token so a slow client or a new connection is serviced
  mid-stream. A full queue is a 503 with `Retry-After`; a failed write aborts
  that generation. Prefix reuse across requests: the previous transcript's
  tokens (prompt and what was generated) are kept; the longest common prefix
  is kept in the cache; a divergence inside the previous answer restores the
  end-of-prompt snapshot; a shorter prefix re-prefills from zero. Startup
  prints the context in tokens and that it is kept across requests; each
  request logs `prefix N of M`. Acceptance: two clients, one slow-walking a
  header, the other gets its answer; a three-turn conversation's third
  request prefills only its last turn; `template-check` still passes through
  the server path.
- **M8 — defaults and reasoning.** `gen.temperature`, `gen.top_p`,
  `gen.top_k`, `gen.min_p`, `gen.presence`, `gen.repeat` written by the
  converter from `generation_config.json`, overridden by a per-family table
  of what the model card asks for, with a `gen.think.*` set where the vendor
  gives one. Precedence in the engine: file, then `PINFER_OPTS`, then argv;
  `-v` says which applied; the server uses the file's values for any field a
  request omits. `PINFER_MODEL`. A thinking budget (`--think-budget N`): past
  N reasoning tokens the block is closed for the model and it answers.
  `reasoning_effort` on the request, mapped to Granite 4.2's low-effort flag
  and ignored elsewhere. Acceptance: `pinfer info` shows the gen table on
  every converted file; `template-check` covers the effort flag.
- **M9 — prompt lookup decoding.** Gate: `pn_forward` timed at T = 1, 2, 4,
  8 on the Pi 5; the feature is worth building only if a chunk of 5 costs
  under ~1.3 decode steps on the 1B. Then: an n-gram drafter over the tokens
  already in the context, a verify step over the M6 primitive, exact under
  sampling (draw from each verified distribution, stop at the first draw
  that differs from the draft), on by default, acceptance rate in `bench`.
  Acceptance: greedy output byte-identical with and without; decode on a
  summarise-this prompt improves by the amount the T-timing predicts.
- **M10 — JSON mode.** `response_format: {"type": "json_object"}` and
  `--json`: any valid JSON and nothing else. A byte automaton of about ten
  states plus a depth counter; at load, every vocabulary token is run through
  it from every state and its end state, net depth and minimum depth are
  tabled, so the per-token mask is one scan. Applied only after a think block
  closes; EOS forced when the top-level value closes. Acceptance: 200
  requests on three models parse with the tree's own `json.c`; decode cost
  of the mask under 1% on the 135M.
- **Publishing.** Apache-2.0, a remote, the converter filling `license`,
  `source` and `converter` into the metadata table, the notebooks' URLs, a
  tag, and the `.pnf` files on HuggingFace.
