# backend/neon — the climb

Every number a change to `kernels.c` had to show before it was kept, and the
ones that are still missing. The rule is `tests/climb.sh`'s: a change is kept
only if it moves `bench` on a real file by more than the run-to-run spread, not
if it looks better in the source. Rejected hypotheses stay in the log — they
are the cheapest thing to hand the next person.

## The boards

| | Pi 400 (`pi4`) | Pi 3 (`pi3`) | Pi 5 (`syl-demo`) | Pi 4B (`pi4b`) |
|---|---|---|---|---|
| cores | 4 x Cortex-A72 | 4 x Cortex-A53 | 4 x Cortex-A76 | 4 x Cortex-A72, 1.8 GHz |
| ISA | ARMv8.0, `fp asimd` | ARMv8.0, `fp asimd` | ARMv8.2 + dotprod + fp16 | ARMv8.0, `fp asimd` |
| RAM | 4 GB | 905 MB | 8 GB | 4 GB, USB SSD |
| gcc | 12.2 | 14.2 | 14.2 | 12.2 (Debian 12) |
| `membw` peak | **3.65 GB/s** | **2.60 GB/s** | 13.4 GB/s | **4.27 GB/s** (2026-09-23) |

The first two are the targets. The Pi 5 appears only where it was used to
develop against before a board existed; it runs this code at `-march=armv8-a`,
which is the right ISA on the wrong core, so its numbers compare two versions
of this file and nothing else.

`membw` thread sweeps, which are the whole reason `pn_k_gemv_threads` exists:

| threads | Pi 400 GB/s | Pi 3 GB/s |
|---|---|---|
| 1 | 3.65 | 2.39 |
| 2 | 3.65 | **2.60** |
| 3 | 3.46 | 2.36 |
| 4 | 3.40 | 2.12 |

Both boards are saturated by one or two readers and get *slower* with four —
the A72 by 7%, the A53 by 18%. That is the same shape the Pi 5 shows. It is
not what the whole model does; see the thread policy below.

## Where it stands

Pi 400, 4 threads, 512-token prompt, 64 generated, warm cache, medians of 3:

| model | bytes/token | prefill | decode | weights/membw | of ceiling |
|---|---|---|---|---|---|
| SmolLM2 360M q4_1 | 249.2 MB | 53.6 tok/s | 10.4 tok/s | 14.65 | 71% |
| LFM2.5 350M QAD | 249.9 MB | 64.7 tok/s | 12.0 tok/s | 14.61 | 82% |
| MiniCPM5 1B Q4_K_M | 677.3 MB | 27.4 tok/s | 4.4 tok/s | 5.39 | 82% |

Pi 3, `-c 1024`, 4 threads. Peak RSS is the number that decides whether a file
fits in 905 MB at all:

| model | bytes/token | prefill | decode | peak RSS |
|---|---|---|---|---|
| LFM2.5 230M | 179.2 MB | 44.4 tok/s | 10.4 tok/s | 195 MB |
| LFM2.5 350M QAD | 249.9 MB | 25.4 tok/s | 7.7 tok/s | 265 MB |

The "of ceiling" column divides weight bytes per token by `membw`'s peak,
which is the acceptance number SPEC §7.2 asks for. It is also the wrong
denominator, because it counts no KV cache: at a 512-token prompt the cache
adds 21.8 MB/token for SmolLM2 (40 KB x 544 positions), 6.5 MB for LFM2.5 and
13.1 MB for MiniCPM5. Take the KV out of the picture (`PN_BENCH_PP=8`) and all
three files are inside the 15% band on the Pi 400:

| model | decode @ pp=8 | implied GB/s | of membw |
|---|---|---|---|
| SmolLM2 360M | 12.5 tok/s | 3.11 | 85% |
| LFM2.5 350M | 13.0 tok/s | 3.24 | 89% |
| MiniCPM5 1B | 4.8 tok/s | 3.27 | 90% |

### B and F

Least-squares fit of `t = bytes/B + F` over the three Pi 400 files at `pp=8`
(249.2 MB / 80.1 ms, 249.9 / 77.1, 677.3 / 207.4):

> **Pi 400: B = 3.32 GB/s, F = 3.5 ms/token**

B is 91% of the 3.65 GB/s `membw` ceiling: the gemv gives up 9% of the
streaming rate to do arithmetic at the same time. F = 3.5 ms is everything
that is not weight bytes — norms, RoPE, the sampler, and 24-32 pool barriers a
token. Predicted against measured: 12.7 / 12.5, 12.7 / 13.0, 4.82 / 4.8.

Two files on the Pi 3 (179.2 MB / 96.2 ms, 249.9 / 129.9), so this is a line
through two points, not a fit:

> **Pi 3: B = 2.10 GB/s, F = 10.7 ms/token**

Those ran on four threads, where the Pi 3's streaming ceiling is 2.12 GB/s, not
2.60 — so the gemv is at **99%** of the bandwidth actually available to it. The
gap to the 2.60 GB/s peak is not the kernel: the peak needs exactly two
readers, and the model needs more than two cores for everything else. F is 3.4x
the Pi 400's, which is what an in-order core and slower barriers buy you.

The remaining SmolLM2 gap at a real prompt is the KV cache and is not in this
file. 21.8 MB/token of cache costs 12.5 ms where 3.32 GB/s would spend 6.6,
because SmolLM2 has **5 kv heads** and `core/forward.c` parallelises attention
over kv heads: on four threads the critical path is a thread holding two heads
while two threads hold one. LFM2.5 (8 kv heads) and MiniCPM5 (2 heads, 24
layers) do not show it. Splitting attention over positions as well as heads is
a `core/` change.

## Is q4_1 still the right format on an A72? (SPEC §7.2)

Yes, and not marginally. One A72 core, `kbench`, weights resident in L2, so
this is the compute rate and not the memory rate:

| | q4_1 | q8_0 |
|---|---|---|
| decode dot | 4.15 GMAC/s (2.63 GB/s of weights) | 3.49 GMAC/s (3.72 GB/s) |
| prefill panel | 6.04 GMAC/s | 6.28 GMAC/s |

q4_1's extra unpack costs 16% of the MAC rate and halves the bytes. One core
already feeds 2.63 GB/s of q4_1 weights into a 3.65 GB/s memory system, so from
two cores up decode is bandwidth-bound with a 2.9x compute margin: there is
nothing to buy by making the dot cheaper, and q8_0 would read twice the bytes
to get 16% more MACs per second. Do not reopen this without a board whose
`membw` is above ~10 GB/s.

## The log

Baseline: `-march=armv8-a`, `pn_k_gemv_threads` = all cores, on the Pi 400.
prefill/decode columns are SmolLM2 / LFM2.5-350M / MiniCPM5, medians of three.

| # | hypothesis | prefill | decode | kept |
|---|---|---|---|---|
| — | baseline | 48.2 / 63.3 / 26.5 | 10.4 / 12.6 / 4.6 | — |
| H1 | attention: G=3 falls off the specialised switch | 51.2 / — / — | 10.8 / — / — | **kept** |
| H2 | tune the compiler for the actual core | 53.6 / 64.7 / 27.4 | 10.4 / 12.0 / 4.4 | **kept** |
| H3 | five-op nibble MAC for unpacked q4_1 | 54.5 / — / 27.3 | 10.8 / — / 4.5 | reverted |
| H4 | software prefetch in the decode dot | — | 10.6-10.8 | reverted |

**H1 — `pn_k_attn_scores` had no case for G=3, and SmolLM2 is 15 query heads
over 5 kv heads.** The fallback walked the cache row once per query head, so
the KV traffic was three times what it should have been. Fixed by adding
`case 3` and by replacing the fallback with a path that keeps per-head
accumulators on the stack and still converts each cache row once, so no future
group size is ever G-times worse again. Decode 10.4 -> 10.8, prefill
48.2 -> 51.2. Worth saying plainly: this was a bug, not a missing
optimisation, and it was found only because a model with an odd group size
turned up. `backend/neon-dp` has the same switch and needs the same look.

**H2 — naming the core is worth 5% of prefill on the A72 and nothing on the
A53.** Same instructions, different scheduling; decode is bandwidth-bound so it
does not move. SmolLM2 prefill on the Pi 400: 51.2 plain, 53.4 with
`-mcpu=cortex-a72`, 54.0 with `-march=armv8-a -mtune=native`.

`-mtune=native` is what went in, and the difference matters, because the same
`neon` build serves an A72 board and an A53 one. On the **Pi 3**, LFM2.5-230M
prefill: 45.0 plain, **44.1 with `-mcpu=cortex-a72`** — tuning for the wrong
core costs 2% — and 44.8 with `-mtune=native`. So `-mtune` tracks the board it
is built on (which is where pinfer is built), while `-march=armv8-a` stays
pinned so that a `neon` build is the same instructions everywhere, including on
a Pi 5 borrowed to check ARMv8.0 code. That is the one Makefile edit this
backend owns.

**H3 — reverted.** A q4_1 panel holds nibbles, 0..15, so four products fit in
an int16 lane (15*127*4 = 7620) and one SADALP could drain a block instead of
two: five ops per 32 weights instead of six. Measured +2.5% on the `kbench`
panel rate, +1.3% on SmolLM2 prefill (spread 0.7) and **0.0% on MiniCPM5**,
which is the file the acceptance number is quoted on. Not worth a second MAC
helper whose contract is "hand it a q8_0 row and the int16 accumulator
overflows silently". The idea is sound and worth revisiting if the panel ever
stops being bound by something else.

**H4 — reverted.** `__builtin_prefetch` on the weight stream inside the decode
dot, at 128, 256, 512 and 1024 bytes ahead: 10.8, 10.8, 10.7, 10.6 tok/s
against a 10.7-10.8 baseline. The A72's prefetcher is weaker than the A76's and
it still does not want help; rows are walked strictly ascending and a thread's
rows are contiguous, which is the case hardware handles best. Same answer the
earlier engines got on the A76, now measured on the A72 too.

## `pn_k_gemv_threads`: all cores, and this time it is measured

`membw` says two readers saturate both boards and four are 7-18% worse, which
argues for half the pool the way `neon-dp` does on a Pi 5. The model disagrees,
because a decode step is not pure streaming: the cores that are not fetching
weights are quantising activations, walking the KV cache and doing norms, and
taking cores away from that costs more than the memory system gives back.

Decode tok/s, medians of three (the `1` row is a single run):

| `PN_GEMV_THREADS` | SmolLM2 (Pi 400) | LFM2.5-350M (Pi 400) | MiniCPM5 (Pi 400) | LFM2.5-230M (Pi 3) |
|---|---|---|---|---|
| 1 | 8.1 | 9.2 | 3.8 | 6.3 |
| 2 | **10.7** | 11.9 | 4.4 | 10.3 |
| 3 | 10.5 | 11.7 | 4.4 | **10.6** |
| 4 | 10.4 | **12.1** | 4.4 | 10.4 |

Two, three and four are within 3% of each other everywhere and the winner is
not consistent — two on SmolLM2, four on LFM2.5-350M, three on the Pi 3, a tie
on MiniCPM5. One is the only answer that is clearly wrong, on both boards. So
the default stays `n_pool`, now because it was measured rather than guessed,
and `PN_GEMV_THREADS` is there for the board that disagrees.

**No per-core-type policy.** The A53 and the A72 gave the same answer to within
the noise, and the one difference between them — the A53 loses 18% of raw
streaming bandwidth at four readers against the A72's 7% — does not survive
contact with the rest of the forward pass. A policy that branched on a core id
the backend cannot portably read would be a guess dressed up as a measurement.

## Correctness

* `tests/kcheck` on both boards: 0 failures, including with
  `models/minicpm5-1b.pnf` and `models/lfm2.5-350m.pnf` on the command
  line so that real weight rows are used.
* The int8 gemm is checked over **every** `(r0, r1)` pair for rows up to 16 and
  widths up to 3840, so the 1-, 2- or 3-row tail that a vocab which is not a
  multiple of four hands the last thread (LFM2.5's 64402) goes through the
  single-row path, and no row outside `[r0, r1)` is written.
* `pn_k_f16_to_f32` is bit-identical to the portable version for all 65536 half
  patterns; `pn_k_f32_to_f16` and `pn_k_store_f16` for 4M float patterns
  including NaN and infinity.
* Attention is checked for G in 1..8, 11, 12, 16 and 17 — both the specialised
  bodies and the generic path — at head_dim 8, 13, 64, 72 and 128.

### Agreement with `ref`, on the Pi 400

`./pinfer logits models/lfm2.5-350m.pnf --ids 0,130072,8448,220`, which is
the file whose 64402-row `lm_head` runs through the ragged tail path:

| | top logit |
|---|---|
| `neon`, fp32 path (`PN_NO_I8=1`) | 14.9702 |
| `ref`, fp32 path (`PN_NO_I8=1`) | 14.9702 |
| `ref`, int8 path | 14.9595 |
| `neon`, int8 path | 14.8503 |

With the int8 dot out of the picture the two backends agree to **1e-5
relative**, which settles the tail path: the f32 gemm walks exactly the same
rows in both. On the int8 path the honest comparison is against a third
quantity; over the 57-59 logits the two builds both list:

| | rms | max |
|---|---|---|
| `neon` int8 vs `ref` int8 | 0.079 | 0.191 |
| `ref` int8 vs `ref` fp32 | 0.104 | 0.320 |
| `neon` int8 vs `ref` fp32 | 0.103 | 0.274 |

The two int8 backends are closer to each other than either is to the exact
fp32 answer, and this backend is fractionally the closer of the two. The
integers are identical — that is what `kcheck` proves — and what is left is 16
layers of fp32 rounding amplified by the residual stream. Top-5 tokens and
their order match.

## One deliberate divergence from `ref`, and a core bug it exposed

`pn_k_quantize_row_i8` finds a block's `max|x|` with `FMAX`, which propagates a
NaN. `backend/ref` uses a scalar `if (a > amax)`, which is false for a NaN and
therefore *skips* it: a block whose 32 activations are all NaN comes out of
`ref` as `d = 0`, `q = 0`, `sum = 0` — 32 hidden dimensions silently deleted,
and the model goes on producing plausible-looking numbers. This backend
produces NaN instead, and the whole logit vector goes NaN.

That difference is kept, because it found a real bug: on
the Q4_K_M repack of LFM2.5-350M (now `models/experiments/lfm2.5-350m-q4km.pnf`;
the shipped `models/lfm2.5-350m.pnf` is the QAD file), **`pn_shortconv` returns
a row of 1024 NaNs** for the first conv layer, at the second matmul of the
forward pass.

```
call 0  n=1024  nan=0     x=-0.201059 -0.0616148 ...   conv_in's input, fine
call 1  n=1024  nan=1024  x=-nan -nan ...              conv_out's input
```

Both lines come from a build with *every* kernel replaced by a scalar one, so
it is not this backend's arithmetic: `ref` sees the same all-NaN row and
quantises it to zeros, which is why `ref` prints a sensible top token for that
file while its conv layers contribute nothing. `llama`-arch files are
unaffected, the QAD file is unaffected, and `tests/kcheck`'s `check_shortconv`
passes, so it is in how the arch feeds the op rather than in the tap
arithmetic.

## Still to do

1. Splitting attention over positions as well as kv heads (`core/`), which is
   what SmolLM2's 5-kv-head shape needs and is worth ~10% of its decode.
2. `PN_PR = 8` panels. Predicted to buy about 1%: the MAC ops scale with the
   row count, so only the two activation loads per block are amortised
   further, and they are already 1.5% of the inner loop. Measure it anyway.
3. The Pi Zero 2 W: the same A53 as the Pi 3 with half the RAM, so the
   question is which files fit, not how fast they run. LFM2.5 230M peaks at
   195 MB resident on the Pi 3 at `-c 1024`.

### Follow-up: the NaN row did not reproduce

Re-run on the Pi 400 with the shipped `models/lfm2.5-350m.pnf` (sha256
cb2d4f74…) and the current tree: `PN_NO_I8=1 ./pinfer logits` over the 512
bench ids gives finite logits that match the x86 `ref` build to 1e-3, and the
chat answer is correct. The earlier trace was against a copy of the file that
predates its final conversion. Kept here so the symptom is on record; the
quantiser's NaN-propagating `FMAX` stays, because a NaN that reaches it should
be visible rather than turned into a zero block.

---

# 2026-09-17 — the A53 climb (Pi 3B+, `pi3`): the missing kernels first

The board for everything below is a **Raspberry Pi 3 Model B+ Rev 1.3**, 4x
Cortex-A53 at 1.4 GHz, 905 MB, gcc 14.2 on the board, `-march=armv8-a
-mtune=native`, governor `performance`, passive heatsink case: 32-44 C across a
batch, `get_throttled` 0x0 throughout, `scaling_cur_freq` sampled every 0.5 s
and its minimum printed with every row. `tests/membw` reads 2.36 / **2.60** /
2.39 / 2.24 GB/s at one to four readers. Benches are `-c 1024 --no-warm`, page
cache dropped and the file read once before each window, and where two builds
are compared they alternate A B B A on **one** file inside one window — the
board cannot hold two model files in 905 MB of page cache.

## What the file did not have

`pn_k_gemm_i8` had vector kernels for q8_0 and q4_1 only. q4_0, q4_k and q6_k
each ran a scalar "correct, not fast" loop, added when the types were so that
every backend would load every file. The fleet then moved its small files to
q4_0 and its K-quants to q4_k/q6_k, and on this board that turned into a 2-6x
regression against the q4_1 files they replaced, on **fewer** bytes.

So the exercise starts here and the compiler/asm comparison follows, because
comparing gcc's scheduling against hand-written asm is only meaningful once the
C kernel is the kernel a reasonable person would write.

## Why the A53 makes this the whole game (the numbers the design is drawn from)

Per core, per 32 weights, at 2.6 GB/s shared four ways and 1.4 GHz:

    0.464 bytes/cycle/core  ->  q8_0 (34 B/32w): 73 cycles     q4_1 (20 B): 43
                                q4_0 (18 B):     39 cycles     q4_k (18 B): 39
                                q6_k (26.25 B):  57 cycles

A 128-bit NEON op occupies both FP ports on this core, so it issues one per
cycle and never beside another vector op; the one AGU allows one memory op per
cycle and L1D delivers 8 bytes of it, so a 128-bit load costs two cycles of L1D
throughput. The four-block group in this file costs, per 32 weights:

| type | unpack | multiply/accumulate | loads | ~cycles | budget |
|---|---|---|---|---|---|
| q8_0 | — | 6 (SMULL, SMLAL2, x2, 2 SADALP) | 4 x 128b | 6 + 8 | 73 |
| q4_0/q4_1/q4_k | 2 (AND, USHR) | 5 | 3 x 128b | 7 + 6 | 39 |
| q6_k | ~2.5 | 6 (two 16-weight runs) | ~3.5 x 128b | 8.5 + 7 | 57 |

Every one of them is two to four times inside its memory budget, which is the
finding that decides the design: **on this core a decode kernel does not have to
be clever, it has to exist.** A scalar loop is 100-300 cycles per 32 weights
and misses the budget by 3-6x, which is exactly the factor the baseline shows.

## H5 — real NEON kernels for q4_0, q6_k and q4_k

**Hypothesis, stated before the edit.** Writing the three missing decode dots in
the existing four-block SMULL/SMLAL/SADALP shape, and giving the prefill panel
q4_0 and q4_k packers, puts all five quantised types at the same fraction of
`membw` that q8_0 already reaches. Predicted: the q4_0 files return to at least
their q4_1 numbers on 7% fewer bytes (lfm2.5-230m decode >= 11.7 tok/s, prefill
about 52), and the q6_k and q4_k files reach the same fraction of the 2.1-2.2
GB/s four-reader ceiling that q8_0 does.

The pieces, and why each is shaped the way it is:

* **q4_0 decode** is `pn_dot_q4`'s loop with the min computed instead of loaded.
  ggml's nibble order — byte j of a block is weights j and j+16 — means the two
  masked registers index the activation block directly at +0 and +16, which is
  what `pn_mac32_q4` already takes, so the existing five-op nibble MAC is
  reused unchanged and only the epilogue differs: `d*(xd*S - 8*xs)` is three
  vector ops against q4_1's three plus a 64-bit load and an FCVTL.
* **q4_k decode** is the same five-op MAC twice per 64 weights: the low nibbles
  of 32 packed bytes are sub-block 2s and the high nibbles sub-block 2s+1, both
  in true k order. The eight 6-bit scales and eight 6-bit mins come out of the
  12-byte header with one TBL/USHL/AND/TBL/USHR/SHL/ORR sequence instead of
  eight scalar extractions and eight scalar-to-vector moves, which on an
  in-order core with no store-forwarding tricks is the difference that matters.
* **q6_k decode** carries the -32 **in the weights** here, not on the activation
  side. That is the opposite of what `backend/neon-dp` does, and deliberately:
  the activation-sum form saves 16 SUBs per super-block and costs 4 loads and 4
  int32 adds, i.e. 8 issue slots per 256 weights = 1 slot per 32 weights, and
  this core has 57 cycles of budget per 32 weights against ~15 of work. Buying
  1 slot in 15 with a second activation array plumbed through `pn_k_gemm_i8` is
  not a trade this board can see. Predicted: below the noise; it is a cheap A/B
  later if anything says otherwise.
  The six-bit unpack is the bit-select form (BIF against a 0x30 mask), 2 ops a
  run rather than 3.
* **The prefill panel now carries fp32 scales instead of fp16.** One 128-bit
  load replaces a 64-bit load plus an FCVTL — on this core an even trade on
  issue slots and a better one on the L1D port — and it is what lets q4_k into
  the panel at all, because `d*sc[s]` and `-dmin*m[s]` are not fp16 quantities.
  The values are identical for q8_0 and q4_1 (the same `f16_to_f32`, hoisted to
  pack time), so those two types' prefill stays bit for bit what it was.
* **q4_0 into the panel** is `-8*d` stored as the min, exact in fp32, and a
  nibble unpack with no zip: ggml's order already puts weights 0..15 and 16..31
  in the two masked registers.
* **q6_k does not go through the panel.** It carries a scale per sixteen
  weights where the panel carries one per thirty-two. On an A76 the panel is
  worth a lot because SDOT-by-element removes the horizontal fold; here it is
  worth much less, and the arithmetic says how much: a 16-weight four-row panel
  costs 21 issue slots per 64 MACs (3.05 MACs/slot) against 6 slots per 16 MACs
  (2.67) for unpacking the row once per chunk and running the columns against
  it — 14%, of a prefill term that enters the score at the fourth root. So
  q6_k prefill unpacks a row to int8 and per-16 fp32 scales once per chunk of
  64 columns and runs the chunk against that, and the panel is left alone.

**Gate.** `tests/kcheck` 0 failures with all seven files on the command line,
and the logits compared against the scalar-loop build on every type.

## The codegen audit: what gcc 14.2 emits for these kernels on the A53

`gcc -O3 -march=armv8-a -mtune=native -ffp-contract=fast --param=max-inline-insns-auto=1500`,
`objdump -d` of `backend/neon/kernels.o` built without LTO so the functions are
still named. The shipped binary is LTO'd into `pn_matmul`; spot checks there
show the same loop bodies, and the counts below are the non-LTO ones because
they can be attributed.

Each row is ONE iteration of the innermost loop, so "weights" is the unit of
work the row does. "budget" is how many cycles that many weight bytes buy at
0.40 B/cycle/core, which is 2.24 GB/s (`membw` at four readers) over four
cores at 1.4 GHz.

| loop | weights | ins | MAC ops | load ins | 128-bit regs loaded | spills | MAC/ins | budget |
|---|---|---|---|---|---|---|---|---|
| q8_0 decode, four-block group | 128 | 49 | 24 | 10 | 18 | 0 | 2.61 | 340 |
| q4_0 decode, four-block group | 128 | 52 | 20 | 9 | 15 | 0 | 2.46 | 180 |
| q4_k decode, one super-block | 256 | 121 | 40 | 18 | 32 | 0 | 2.12 | 360 |
| q6_k decode, one super-block | 256 | 180 | 48 | 21 | 36 | **7** | 1.42 | 525 |
| q6_k row unpack (prefill) | 256 | 98 | — | 8 | 14 | 0 | — | once per 64 columns |
| q6_k unpacked dot (prefill) | 128 | 57 | 24 | 10 | 19 | 0 | 2.25 | — |
| **q8_0 prefill panel**, one block x four columns | 512 MACs | 149 | 96 | 20 | 24 | **5** | 3.44 | — |

### Four things gcc got right, and they are the same four a hand scheduler wants

1. **It round-robins the independent chains.** The q8_0 decode group is four
   blocks against four accumulators, and gcc issues all four blocks' SMULLs,
   then all four SMLAL2s, then the SADDLP/SADALP drains — not block by block.
   On an in-order core that is exactly the schedule that hides SMULL's latency,
   and it is the schedule the asm section below was written to test against.
2. **It turns the zero-seeded first accumulate into SADDLP.** `vpadalq_s16(s,
   p)` with `s` a compile-time zero becomes `SADDLP` — no MOVI to seed the
   accumulator and no dependency on it. Four MOVIs and four false dependencies
   per group, gone, for free, in every kernel here.
3. **It pairs the 128-bit loads into LDP.** Eighteen registers arrive in ten
   load instructions in the q8_0 group. One AGU means ten AGU slots instead of
   eighteen; the L1D still has to move the same 288 bytes.
4. **It found the one-instruction bit select.** The q6_k unpack's "mask the
   shifted qh to its two bits, OR it onto the nibble" is 14 BIF + 2 BIT per
   super-block, not 16 AND + 16 ORR.

### Two things it got wrong, and only one of them matters

5. **It spills.** The q6_k decode loop spills seven times a super-block and the
   prefill panel five times a block. ARMv8.0 needs two int16 temporaries per 32
   MACs where SDOT needs none, so the same kernel shape carries four to eight
   more live registers here than on an A76, and 32 is not enough. The panel is
   the one that matters, because it is the only loop in the file that is
   instruction-bound rather than memory-bound.
6. **It leaves 16 MAC ops per panel block on the table for the four-bit types.**
   `PN_PANEL_COL` calls `pn_mac32`, which is the six-op q8_0 form, for every
   type — but a q4_0, q4_1 or q4_k panel holds nibbles, 0..15, so four products
   fit in an int16 lane and the five-op `pn_mac32_nib` would serve. gcc cannot
   know the range; this is the compiler being told the wrong thing rather than
   the compiler being wrong. It is h6 below.

### And the finding that decides where asm can and cannot pay

Divide `ins` into `budget`. **Every decode kernel in the table has between 2.9x
and 6.9x more memory budget than it has instructions**, and that is before
counting that a load and an ALU op can dual-issue on this core. A decode step on
a Pi 3 is a memory stream with arithmetic hidden underneath it, and no
instruction schedule can make a stream shorter. The scalar loops were 3-6x
slower than the budget, which is why they cost 2-6x of decode; a vector kernel
that is 3x inside it has nothing left to win.

The prefill panel is the opposite: it reads each weight row once per 64 columns
out of L1 and is bound by what it can issue. That is where the asm question is
a real question, and it is where h6 and h7 below are aimed.

### h5 measured — the three kernels

One window per file: page cache dropped, the file read once, then the
scalar-loop build once and the vector build two or three times. The delta is
between 2x and 26x, so this is a window and not a pairing; every row below h5,
where the delta is percent, is ABBA on one file with paired medians.

At the bench's default shape, `-c 1024 --no-warm`, 512 prompt and 64 generated:

| file | type | MB/token | prefill | decode | score | peak RSS |
|---|---|---|---|---|---|---|
| lfm2.5-230m | q4_0 | 161.7 | 9.9 -> **51.1** (+416%) | 7.1 -> **11.5** (+62%) | 7.72 -> **16.70** | 200 MB |
| lfm2.5-350m | q4_0 | 231.9 | 5.4 -> **27.8** (+415%) | 4.3 -> **8.2** (+91%) | 4.55 -> **11.13** | 272 MB |

The three K-quant files could not be measured at that shape, because the scalar
loop makes their **prefill** 512 columns of `pn_q6k_quant` per weight per
column and one baseline run takes 12 to 25 minutes. They are measured at
`PN_BENCH_PP=64 PN_BENCH_TG=8` instead, which is the same code on a shorter
prompt; the absolute numbers for these three at the standard shape are in the
final table, on the vector build:

| file | type | MB/token | prefill (64) | decode (8) | peak RSS |
|---|---|---|---|---|---|
| granite-4.0-350m | q6_k | 289.2 | 0.8 -> **22.2** (26x) | 0.6 -> **6.2** (10x) | 353 MB |
| minicpm5-1b | q4_k | 570.1 | 1.4 -> **12.7** (9.1x) | 0.6 -> **3.6** (6.0x) | 639 MB |
| qwen3.5-0.8b | q6_k | 620.4 | 0.4 -> **9.8** (24x) | 0.2 -> **2.9** (14.5x) | 753 MB |

Kept, on every file. Spread over the repeated vector runs is about 3%: prefill
50.8/51.1/52.5 and decode 11.5/11.5/10.9 on lfm2.5-230m, 27.8/27.8/28.6 and
8.2/8.2/7.8 on lfm2.5-350m. That is this board's run-to-run at these lengths,
which is why everything smaller than 3% below is ABBA.

### h5 against the prediction, and the one place the prediction was wrong

The prediction was "the q4_0 files return to at least their q4_1 numbers on 7%
fewer bytes: lfm2.5-230m decode >= 11.7, prefill about 52", and "the q6_k and
q4_k files reach the same fraction of the four-reader ceiling that q8_0 does".

Prefill landed: 51.1 against the q4_1 file's 51.8 on the same board, same
window. **Decode landed at 11.5 against the prediction's 11.7 and the q4_1
file's 11.4** — 7% fewer bytes bought 1% — and the B/F fit at the top of this
file said so before the fact:

    t = bytes/B + F = 161.7/2100 + 10.7 = 77.0 + 10.7 = 87.7 ms -> 11.4 tok/s
    measured                                            86.9 ms -> 11.5 tok/s

**The new q4_0 decode dot is on the Pi 3's B/F line to within 1%**, which is all
a decode kernel on this board can be. The prediction was wrong because it
divided the byte saving into a token instead of into the 77 ms of a token that
is bytes: F = 10.7 ms is 12% of a decode step here and does not care what
format the weights are in. The same arithmetic on the other four files:

| file | MB/token | predicted ms | measured ms | of the line |
|---|---|---|---|---|
| lfm2.5-230m q4_0 | 161.7 | 87.7 | 86.9 | 101% |
| lfm2.5-350m q4_0 | 231.9 | 121.1 | 122.1 | 99% |
| granite-4.0-350m q6_k | 289.2 | 148.4 | 160.5 | 92% |
| minicpm5-1b q4_k | 570.1 | 282.2 | 277.0 | 102% |
| qwen3.5-0.8b q6_k | 620.4 | 306.1 | 346.8 | 88% |

Both q6_k files are the ones off the line, at 92% and 88%, and there are two
candidates. The audit says the q6_k decode dot is the heaviest of the four —
180 instructions a super-block against q4_k's 121, and the only one that
spills — but it is still 2.9x inside its own byte budget, so issue slots are
not what is missing. On qwen3.5-0.8b the likelier answer is that the byte
budget is wrong rather than the kernel: that architecture carries a
`[heads][128][128]` fp32 gated-delta state that a decode token reads AND
writes, and `weights: 620.4 MB read per token` does not count it. Neither is
chased here; the 8-12% is one file's decode against a 14.5x move.

## What the A53 actually issues (`tests/isabench 3 10`, cpu0, 1400 MHz both ends)

The tool did not build on this board at all before this branch — every sequence
in it was made of SDOT. It builds now, and these are the ARMv8.0 rows.
`ins/cyc` is sustained throughput over sixteen independent destinations.

| | ins/cyc | cyc/ins | |
|---|---|---|---|
| `smull v.8h`, `smlal2 v.8h` | 0.965 | 1.04 | one 128-bit vector op a cycle |
| `and`, `ushr`, `bsl`, `tbl`, `zip1`, `uzp1`, `addp`, `add v.16b` | 0.963-0.965 | 1.04 | the same, all of them |
| `mla v.4s`, `fmla v.4s`, `fmla v.s[i]`, `scvtf`, `fcvtl`, `fcvtn`, `movi` | 0.963-0.965 | 1.04 | the same again |
| **`sadalp v.4s, v.8h`** | **0.490** | **2.04** | **half rate, and it is in every block** |
| `fdiv v.4s` | 0.099 | 10.1 | |
| `add v.8b` (64-bit) | 1.769 | 0.57 | |
| `mla v.2s` (64-bit) | **1.873** | 0.53 | |
| `fmla v.2s` (64-bit) | 1.769 | 0.57 | |
| `ldr q` (128-bit) | 0.490 | 2.04 | L1D hands over 8 bytes a cycle |
| `ldr d` / `ldr s` | 0.995 | 1.01 | the same 8 bytes a cycle |
| `ldp q, q` | 0.245 | 4.08 | two registers, one AGU slot, same 8 B/cycle |
| `ldr q` post-increment | 0.349 | 2.87 | **+1 cycle a load** |
| `ldr d` post-increment | 0.520 | 1.92 | **+1 cycle a load** |
| `fmla` 1 / 4 / 8 chains | 0.249 / 0.965 / 0.965 | | four accumulators is enough |
| `smlal` 1 / 2 / 4 / 8 chains | 0.910 / 0.498 / 0.965 / 0.964 | | accumulator forwarding, and a two-chain hole |
| `sadalp` 1 / 2 / 4 chains | 0.490 / 0.490 / 0.490 | | half rate is throughput, not latency |
| 8 `add v.16b` + 8 `ldr q` | 0.650 | | 49.2 cycles; 33.2 + 65.3/2 = 49.3 apart |
| 8 `add v.8b` + 8 `ldr d` | 1.385 | | 23.1 cycles; 16.6/2 + 16.1/2 = 16.3 apart |
| 16 `add v.16b` / 16 `add v.8b` | 0.965 / 1.872 | | |
| 8 `add v.16b` + 8 `prfm` | 1.027 | | 31.1 cycles against 33.2 for sixteen adds |

Five of those change how a kernel is written on this core, and three of them are
not what the microarchitecture write-ups say:

1. **64-bit lanes issue 1.87 a cycle where 128-bit lanes issue 0.97.** They do
   pair, exactly as advertised — and it is still a *loss*, because 1.87 ops of
   half the width is 0.93 of the 128-bit rate. A 64-bit formulation of the dot
   is not worth writing on this core, and that is now measured rather than
   assumed.
2. **SADALP is half rate.** Every other vector op in these kernels is one a
   cycle and the pairwise accumulate is two. A 32-weight q8_0 block is four
   one-cycle multiplies and two two-cycle drains: eight cycles, not six. The
   five-op nibble form of the same block is four multiplies and ONE drain: six
   cycles, not five. **The four-bit MAC is 25% cheaper than the instruction
   count says, not 17%** — which is h6.
3. **Post-increment addressing costs an extra cycle a load**, at both widths,
   when sixteen loads walk one pointer: each address depends on the previous
   load's writeback. The chipsandcheese note recommends post-increment for the
   stream; on this core, off a single pointer, it is the slower of the two.
4. **A load and a vector op do not dual-issue.** The two mixes cost exactly what
   the two halves cost apart, to within 0.5%. The one AGU is not a second port
   that arithmetic can hide behind — it is a slot that arithmetic gives up.
5. **PRFM is nearly free**: eight of them in place of eight `add v.16b` cost 7.3
   cycles rather than 8.3. It takes its AGU slot and never stalls, which makes
   software prefetch cheap enough to be worth a row.

### The kernels themselves, instruction for instruction

`MAC/cyc` on an L1-resident block, with the pack, the memory system and the
loop overhead all removed. "budget" is the cycles the same block's weight bytes
buy at 0.40 B/cycle/core, which is `membw`'s four-reader 2.24 GB/s over four
cores at 1.4 GHz.

| block | ins | MAC/cyc | cycles | budget | inside by |
|---|---|---|---|---|---|
| q8_0 decode group, gcc order | 41 | 1.39 | 92 | 340 | 3.7x |
| q8_0 decode group, hand order + post-inc LDP | 43 | 1.51 | 85 | 340 | 4.0x |
| q4_0 decode group, gcc order | 42 | 1.36 | 94 | 180 | 1.9x |
| q4_0 decode group, hand order + post-inc LDP | 44 | 1.54 | 83 | 180 | 2.2x |
| q6_k half super-block, bias in the weights | 84 | 0.73 | 175 | 262 | **1.5x** |
| q6_k half super-block, bias on the activations | 80 | 0.76 | 168 | 262 | 1.6x |
| **prefill panel**, six-op MAC, temps reused | 150 | 1.90 | 270 | — | — |
| prefill panel, six-op MAC, interleaved (gcc's order) | 150 | **2.15** | 238 | — | — |
| prefill panel, five-op nibble MAC, temps reused | 134 | 2.02 | 253 | — | — |
| **prefill panel, five-op nibble MAC, interleaved** | 134 | **2.49** | 206 | — | — |

Three things fall out, and they set the rest of this climb:

* **A hand order buys 9-13% of the decode dots and they are 1.9-4.0x inside
  their memory budget, so it buys nothing at all.** That is the answer to the
  question this exercise was set: on a Pi 3, asm cannot make a decode kernel
  faster, because the decode kernel is not what is slow. The measured decode
  rows agree — 99-102% of the B/F line on the q4 files.
* **q6_k is the exception at 1.5x**, and it is the one kernel where the 4% that
  moving the bias to the activation side buys is worth asking about. h7.
* **The prefill panel is where the room is**: 1.90 -> 2.49 MAC/cycle between the
  worst and the best of four orderings of the same 512 MACs. gcc already emits
  the interleaved order (2.15) — the disassembly shows four distinct int16
  temporaries and the four row groups' SMULLs round-robined against one
  activation register — so the part that is left is the five-op nibble MAC,
  **+16% of the panel's inner block**, and it is a C change and not an asm one.
  h6.

## h6 and h7, stated before the edit

**h6 — the panel's MAC is the six-op q8_0 one at every type, and three of the
four types hand it nibbles.** A q4_0, q4_1 or q4_k panel row holds 0..15, so
four products fit in an int16 lane and one drain serves where two were used.
That is 16 of the block's 96 MAC ops, and because SADALP is half rate on this
core it is 32 of its 270 cycles rather than 16. isabench prices the block at
2.15 MAC/cycle in gcc's order and **2.49 in the same order with the five-op
MAC, +16%**. Prefill is not all panel — attention, the conv, the norms and the
activation quantiser are in it too — so predicted: **prefill +5 to +10% on the
three four-bit files, decode unchanged** (decode never touches the panel).
`backend/neon/CLIMB.md` H3 measured the same idea on an A72 at +2.5% of the
panel rate and +1.3% of prefill and reverted it as not worth a second helper;
the A53 answers differently because SADALP costs it double.

**h7 — q6_k's -32 on the activation side rather than in the weights.** The
first commit of this branch put it in the weights and predicted the difference
would be below the noise, because it is one issue slot per 32 weights out of
fifteen. isabench disagrees with the denominator: the q6_k half super-block is
**175 cycles against a 262-cycle byte budget, 1.5x, the tightest of the four
decode dots**, and the two forms measure 0.73 and 0.76 MAC/cycle. Predicted:
**decode +1 to +3% on the two all-q6_k files**, and nothing anywhere else. The
prefill path keeps the bias in the weights, because the activation-sum form
needs one int32 array per activation column and a chunk has 64 of them.

## h6 and h7 measured — 2026-09-18, the second board, soft limit 70 C

The first h6 window (2026-09-17 23:50–00:20) ran into the 60 C soft limit
on the first case and is discarded. Re-taken by the integrator on the same SD
card in a high-contact heatsink case with `temp_soft_limit=70`, the agent's own
`abba.sh`: page cache dropped and the file read once before each quad, clock
sampled every 0.5 s, `-c 1024 --no-warm`, A B B A x3, milliseconds.

**h6 — the five-op nibble MAC in the prefill panel. Kept.** lfm2.5-230m, A = h5
(six-op MAC everywhere), B = h6. Clock 1400000 min and max on every run, 52.6
→ 60.1 C across the window.

| | A prefill | B prefill | | A decode | B decode |
|---|---|---|---|---|---|
| r1 | (19144.5, cold, discarded) / 9701.4 | 9141.1 / 9155.1 | | 5634.9 / 5259.7 | 5269.8 / 5250.3 |
| r2 | 9697.9 / 9730.8 | 9123.7 / 9120.9 | | 5271.4 / 5270.9 | 5279.5 / 5281.0 |
| r3 | 9629.6 / … | … | | 5282.3 / … | … |
| median | 9699.7 | **9132.4** | **−5.85%, 4/4** | 5270.9 | 5275.2, +0.08% |

Prefill 52.8 → 56.0 tok/s; decode 12.1 both, which is the control — h6 does
not touch a decode path. The isabench prediction was +16% of the panel's
inner block and +5 to +10% of prefill; −5.85% of prefill time is +6.2% of
prefill rate, inside the band. Not paired but worth the note: the h7 control
window below ran lfm2.5-350m on the h6 build at **32.5 prefill / 8.5 decode**
against the h5 window's 27.8 / 8.2 — the q4_0 350M panel is 74% of its bytes
at cols 1024, and the nibble MAC pays there in the same proportion.

**h7 — q6_k's −32 on the activation side. Reverted.** granite-4.0-350m
(all-q6_k), A = h6, B = h6+h7. 61.2 → 69.3 C, clock 1400000 throughout,
`throttled` low nibble 0x0 at both ends.

| | A decode | B decode | A prefill (control) | B prefill (control) |
|---|---|---|---|---|
| r1 | 11141.9 / 11307.7 | 11147.1 / 11190.8 | 25081.7 / 24862.8 | 25014.6 / 24978.6 |
| r2 | 11148.1 / 11187.1 | 11313.0 / 11312.0 | 25043.9 / 25040.6 | 24840.0 / 24989.5 |
| r3 | 11325.1 / 11313.9 | 11210.0 / 11167.9 | 24859.0 / 25080.1 | 24968.3 / 25088.1 |
| mean | 11237.3 | 11223.5 | −0.12% | 24994.7 | 24979.9 |

The prediction was +1 to 3% of decode from four fewer ops in a half
super-block that isabench put at 1.5x inside its byte budget; the board says
0.1%, inside a spread of 1.6%. 1.5x inside the budget is still inside it.
Reverted: the decode dot keeps the bias in the weights, `pn_q6k_act_bias` and
the per-matmul scratch go, and the kernel is the shorter one. (The same move
paid −3.1% on the A76, where q6_k's unpack was issue bound at two readers;
here it never was.)

### The correctness gate for the three kernels, stated precisely

`tests/kcheck`: 0 failures on all seven files at 1e-4·amax, both boards. Logits
against the scalar loops (`main` before this branch) and against the x86 avx2
build, same prompt, every top-K row matched by token id:

| | int8 path, scalar vs vector | f32 path (`PN_NO_I8=1`), scalar vs vector | f32 path, vector vs avx2 | avx2's own int8 vs f32 |
|---|---|---|---|---|
| lfm2.5-350m (q4_0) | **0, bit-identical** | 0 | 2.7e-1 (int8) | — |
| granite-4.0-350m (q6_k) | 3.5, top-1 36/37 | **0, bit-identical** | 2.0e-2 | 1.44 |
| minicpm5-1b (q4_k) | 0.57, 19/20 | **0** | 4.1e-3 | 0.42 |
| qwen3.5-0.8b (q6_k) | 0.54, 19/19 | **0** | 8.0e-4 | 0.47 |

So the kernels compute the same numbers as the scalar loops exactly, and the
int8-path gap is the int8 path: activations are requantized at every layer,
and a 1e-4 difference in one matmul's output lands a value on the other side
of a rounding step, after which the two runs diverge by the size of the int8
footprint itself — which avx2 shows against its own f32 path at 0.4–1.4
logits on these files. The q4_0 kernel is bit-identical even on the int8 path
because its per-block arithmetic is associated the same way the scalar loop's
is; the K-quant kernels fold four accumulators before the scale, and that is
the 1e-4.

---

# 2026-09-23 — LFM2.5 and Spark-X2.5 on a Pi 4B (`pi4b`)

Board: **Raspberry Pi 4 Model B Rev 1.5** (hostname `pi4argon`), 4x Cortex-A72
at 1.8 GHz, 4 GB, Argon case, USB SSD. Debian 12 bookworm, kernel 6.12.109,
EEPROM 2026-05-17, **gcc 12.2.0**, `-march=armv8-a -mtune=native`, governor
`performance` (forced by `cpu-performance.service`, checked before every
window). Tree `16beb7e` for the first baselines, `e62fe18` for everything
after. `tests/membw` reads **4.24 / 4.27 / 4.06 / 3.97 GB/s** at 1-4 readers
at 39 C, and 4.16 / 4.11 / 3.95 / 3.88 after a 16-minute bench batch at 53 C.
This is a different board from the Pi 400 above (older OS, 3.65 GB/s): none of
that section's numbers carry over.

Files, all copied from the fleet's `models/`:

| file | type | MB read/token | kv/token/pos | G (q heads / kv head) |
|---|---|---|---|---|
| `lfm2.5-230m.pnf` | q4_0, q8_0 tied head | 161.7 | 12.0 KB | 2 |
| `lfm2.5-350m.pnf` | q4_0, q8_0 tied head (70 MB of the 232) | 231.9 | 12.0 KB | 2 |
| `lfm2.5-1.2b.pnf` | q4_0, q8_0 tied head | 723.4 | 12.0 KB | 4 |
| `lfm2.5-2.6b.pnf` | q4_0, q8_0 tied head | 1642.7 | 16.0 KB | 4 |
| `spark-x2.5-1.7b.pnf` | all q6_k (1406 MB file) | 1402.6 | 14.0 KB (hd 256) | 4 |

Window discipline for every row below: governor checked, cooled under 55 C,
page cache dropped, the file read once and `tests/resident` at 100%, then A B B
A with `--no-warm --draft 0`, 512 prefill / 64 decode, `get_throttled` and
`measure_temp` at both ends and `scaling_cur_freq` sampled every 0.5 s (never
below 1.8 GHz in any window here). Milliseconds.

## Baseline at `16beb7e`, and the ceiling

One quad per file with the **same binary on both sides**, so its spread is the
instrument's: 17:17-17:33, 39.9 -> 54.0 C, 0x0.

| file | prefill ms (4) | decode ms (4) | prefill tok/s | decode tok/s |
|---|---|---|---|---|
| lfm2.5-230m | 4216.7 .. 4336.5 | 2877.9 .. 2889.4 | 119.4 | 22.2 |
| lfm2.5-350m | 7214.6 .. 7467.4 | 4096.7 .. 4154.3 | 70.2 | 15.5 |
| lfm2.5-1.2b | 25719.0 .. 26735.4 | 12773.0 .. 12904.7 | 19.2 | 5.0 |
| spark-x2.5-1.7b | 57025.1 .. 58892.0 | 24203.6 .. 24301.2 | 8.9 | 2.6 |
| lfm2.5-2.6b | 59618.2 .. 61842.4 | 28625.5 .. 28766.7 | 8.4 | 2.2 |

Prefill's run-to-run is 2-4% on one binary; decode's is under 1%.

`bytes / membw`, against the four-reader 3.97 GB/s the engine runs at and the
two-reader 4.27 peak:

| file | decode ms/token | floor at 3.97 | of it | floor at 4.27 | of it |
|---|---|---|---|---|---|
| lfm2.5-230m | 45.0 | 40.7 | 90.5% | 37.9 | 84.2% |
| lfm2.5-350m | 64.5 | 58.4 | 90.5% | 54.3 | 84.2% |
| lfm2.5-1.2b | 200.4 | 182.2 | 90.9% | 169.4 | 84.5% |
| lfm2.5-2.6b | 448.1 | 413.8 | 92.3% | 384.7 | 85.8% |
| spark-x2.5-1.7b | 378.7 | 353.3 | 93.3% | 328.5 | 86.7% |

The KV cache at the bench's positions (512-576) adds 6.5 MB a token on LFM2
and about 29 MB on Spark (7 full layers x 544 positions and 21 sliding layers
x 512, 2 KB each), which is 7 ms of Spark's 25 ms gap.

## The engine against the instruments

`tests/gemvbench` (one decode step's matmuls and nothing else, the engine's
row split, barrier per matrix, medians of the last four of five passes):

| file | 4 readers | 3 | 2 | 4, no barrier |
|---|---|---|---|---|
| lfm2.5-350m (93 matrices, 232.9 MB) | 63.2 ms, 3.69 GB/s | 62.1 | **59.6, 3.91** | 62.7 |
| lfm2.5-1.2b (93, 725.4 MB) | 198.5 ms, 3.66 GB/s | 188.7 | **181.8, 3.99** | 191.4 |
| spark-x2.5-1.7b (197, 1400.3 MB) | 369.9 ms, 3.79 GB/s | 364.8 | 362.9 | 364.7 |

**On the q4_0 files two readers stream 6-9% faster than four**, which is
`membw`'s shape (4.27 against 3.97). The all-q6_k file barely moves.

A timing build (`clock_gettime` around every op in `arch/lfm2.c` and
`arch/spark.c`, not committed), `e62fe18`, one run each:

| per decode token, ms | 350m | 1.2b | spark-1.7b |
|---|---|---|---|
| bench decode | 63.6 | 198.0 | 375.8 |
| layer matmuls | 42.6 | 188.2 | 305.7 |
| lm_head + embed row (the remainder) | 18.2 | 36.1 | 57.5 |
| attention | 2.04 | 2.49 | **10.55** |
| shortconv | 0.15 | 0.37 | — |
| SwiGLU / GeGLU | 0.38 | 0.89 | 1.18 |
| norms, adds, rope, head gate | 0.23 | 0.45 | 0.83 |

The 350m's tied head is q8_0 (70 MB, 30% of its bytes) and reads at 3.9 GB/s,
on its floor. Decode on these files is the matmuls and their reader count;
Spark adds 10.6 ms of attention against a ~7 ms KV read.

| per 512-token prefill, ms | 350m | 1.2b | spark-1.7b |
|---|---|---|---|
| total | 7305 | 26834 | 58422 |
| matmuls | 6547 (90%) | 24390 (91%) | 55303 (95%) |
| attention | 332 | 580 | 2297 |
| shortconv | 183 | 665 | — |
| SwiGLU / GeGLU | 179 | 309 | 509 |
| norms, adds, rope | 64 | 143 | 314 |

Prefill is the panel (q4_0) or the unpacked-row q6_k path, and nothing else is
over 4%.

## What the A72 issues (`tests/isabench 3 10`, cpu0, 1800 MHz both ends)

| | ins/cyc | |
|---|---|---|
| `smull v.8h`, `smlal2 v.8h`, `sadalp v.4s` | 1.00 | one a cycle, and accumulate forwarding: one `smlal` chain also runs at 1.00 |
| `add`/`and`/`zip1`/`addp v.16b`, `movi` | 1.48 | |
| `add v.8b`, `fmla v.2s` (64-bit) | 2.00 | |
| `fmla v.4s` | 1.00 | the 128-bit FP op takes both halves |
| `scvtf v.4s`, `fcvtl`, `fcvtn`, `mla v.4s` | **0.50** | two cycles each |
| `tbl v.16b` | 0.66 | |
| `ldr q`, `ldr d` | 1.00; mixed with 8 `smull` the loads are free | |
| `fdiv v.4s` | 0.076 | 13 cycles |
| panel block, five-op nibble MAC (1024 MACs) | | **3.90 MAC/cycle** (six-op: 3.32) |

So on this core a 128-bit vector op costs about one cycle whichever it is,
with SCVTF and FCVTL at two, and the loads hide. The prefill panel is bound by
the number of vector instructions it issues per MAC, and every op taken out of
the inner block is worth its share.

## Hypotheses, written before the edit

| | | |
|---|---|---|
| H8 | **The panel's nibble MAC drains each row's int16 products with its own SADDLP and then folds the four rows' int32 lanes with three ADDP.4s.** A nibble product is at most 15 x 127 = 1905 and a row's int16 lane holds four, so the fold can happen in int16 first: ADDP.8h (t0,t1), ADDP.8h (t2,t3), ADDP.8h of those - each lane then carries sixteen products, at most 30480 < 32767 - and one SADDLP gives the four row sums. Seven ops become four per column per block, of about 28. Integer sums are exact, so bit-identical. Predict the q4_0 panel **+8 to +11%** in `gemvbench` T=64 and LFM2 prefill **+6 to +9%**; decode untouched |
| R | **Two decode readers instead of four** (`PN_GEMV_THREADS=2`, no code yet): `gemvbench` says -6 to -9% of the matmul time on the q4_0 files. The Pi 400 measured 2/3/4 within 3% of each other on an older OS, and the engine's other ops take the pool as well, so the engine may not see it. Predict decode **+4 to +7%** on the LFM2 files, flat on Spark, prefill untouched |

### H8 measured: prefill +10 to +13% on the three q4_0 files, bit-identical

`pinfer logits --all` over 70 ids on lfm2.5-350m: md5 identical to `e62fe18`.
`tests/kcheck` 0 failures with lfm2.5-350m, lfm2.5-1.2b and spark-x2.5-1.7b on
the command line. `gemvbench` T=64, rowdiv 4, four threads, lfm2.5-350m,
builds alternating three times: **22.0-22.3 GMAC/s -> 22.8-25.1** (the H8
build's passes are the noisier of the two). On the engine's clock, A = `e62fe18`,
B = H8, 17:57-18:06, 49.6 -> 55.0 C, 0x0:

| | prefill ms, A | B | by quad | decode ms (control) |
|---|---|---|---|---|
| lfm2.5-230m (6 each) | 4171.3 .. 4282.5, median 4261.4 | 3734.5 .. 3827.4, median **3782.4** | **-10.56 / -10.64 / -11.22%** | 2905.2 -> 2896.1 (-0.31%) |
| lfm2.5-350m (6 each) | 7164.9 .. 7362.9, median 7239.2 | 6384.2 .. 6609.5, median **6492.2** | **-9.79 / -11.54 / -10.32%** | 4126.5 -> 4118.3 (-0.20%) |
| lfm2.5-1.2b (4 each) | 25665.4 .. 26944.1, median 26695.2 | 23545.9 .. 24455.0, median **24273.2** | **-10.73 / -7.06%** | 12865.0 -> 12832.2 (-0.26%) |

**Kept.** Prefill tok/s +12.7% (230m), +11.5% (350m), +10.0% (1.2b); every
quad, ranges disjoint; decode, which never enters the panel, flat. That is
more than three ops in 28 predicted, and why is not established here; the
ADDPs that remain are the kind isabench issues at 1.48 a cycle where SADDLP
issues at one. The change is in
`PN_PANEL_COL`, so it reaches every q4_0, q4_1 and q4_k panel in the tree,
llama and qwen3.5 files included, with the same integers.

| | | |
|---|---|---|
| H9 | **q6_k prefill gets a four-row panel, folded in int16.** Spark-X2.5-1.7B is all q6_k, and 95% of its prefill is `pn_dot_q6k_unpacked`: one row against one column, three ops per 16 MACs plus a fold, SCVTF and two FP ops per 64 - about 3.2 MAC/cycle by the one-op-a-cycle count above. The A53 section priced a 16-weight panel at +14% and left it, because a q6_k run carries its own scale and the fold was four SADALPs deep. H8's fold removes that: a run's int16 lane holds two products of at most 32 x 127 = 4064, and two ADDP.8h levels put eight in a lane, 32512 < 32767 - exactly inside. So per run and column: four rows x (SMULL, SMLAL2), three ADDP.8h, one SADDLP, then per 32-block two SCVTF, FMUL, FMLA and one FMLA by the activation scale: ~31 ops per 128 MACs, **4.1 MAC/cycle**. Not bit-exact (the float sums associate by row instead of by run lane), so paired nll. Predict Spark prefill **+15 to +25%**, decode untouched. This path is shared with every q6_k file (Granite, Qwen3.5, the q6_k matrices of the K-quant files) |

### H9 measured: Spark prefill +68%, quality indistinguishable

`tests/kcheck` 0 failures (the q6_k cases run T = 1, 2, 3, 4, 7, 8, 64 at
every width, 13 rows, so four-row panels plus a leftover row), and with
spark-x2.5-1.7b and lfm2.5-350m on the command line. `gemvbench` T=64,
rowdiv 8, four threads, spark-x2.5-1.7b, builds alternating three times:

| | passes, ms | GMAC/s |
|---|---|---|
| H8 tree (one-row q6_k path) | 1009.9 1006.7 / 1006.3 1003.6 / 1005.5 1003.9 | 13.5-13.6 |
| H9 (four-row q6_k panel) | 586.4 582.2 / 583.4 596.6 / 573.3 563.9 | **23.1-24.2** |

On the engine's clock, A = `e62fe18`, B = H9 (which contains H8; Spark has
no nibble matrix, so H8 does not reach it), 18:15-18:25, 50.6 -> 57.4 C, 0x0:

| spark-x2.5-1.7b | prefill ms (4) | median | decode ms (4) | median |
|---|---|---|---|---|
| A | 57200.2 57315.7 57344.6 57380.5 | 57330.1 = 8.93 tok/s | 24189.2 .. 24263.8 | 24220.8 |
| B | 33102.1 33706.5 34704.0 34762.0 | **34205.2 = 14.97 tok/s** | 24214.0 .. 24400.6 | 24349.2 (+0.53%) |
| by quad | **-39.42 / -41.69%** | | +0.32 / +0.55% | |

Paired nll, `pinfer ppl -c 4096 --dump-nll` on wikitext-2 test, `nllcmp`:
2.6808 -> 2.6807 nats, difference -0.0001, paired se 0.0008, **t = -0.14,
indistinguishable**. The logits are not bit-identical (position 0's top
logit -1.4507 against -1.6526, the same top ten in the same order), which is
the int8 path's requantisation carrying a last-bit change in one matmul
through 28 layers, as the h5 correctness table above found for the q6_k
kernels against the scalar loops.

**Kept.** The model said 3.2 -> 4.1 MAC/cycle, +28%; the kernel moved 1.72x.
What the count did not see: the one-row loop re-read all 64 activation
columns - 426 KB for a 6656-wide w_down row - for every weight row, and the
panel reads them once per four rows. That is the likelier reason, and it is
not measured separately here. Score on this file, decode held: 8.93^0.25 x
4.13^0.75 -> 14.97^0.25 x 4.11^0.75, **+13.3%**. This path is every q6_k
matrix's prefill on this backend: Granite, Qwen3.5, and the q6_k heads and
w_down of the K-quant files.

## Hypotheses, second round (tree `2efeb16`: H8, H9 and main at `1546a5a`)

| | | |
|---|---|---|
| R2 | **R's small files are the pool, not the memory.** With two readers the other two workers finish a decode matmul at once, outlast `PN_POOL_SPIN` (20000 polls, tens of microseconds) while a 0.2-1.5 ms matmul runs, and park on the condvar; the next op pays a futex wake. The 1.2B's matmuls are long enough that this is small against the 8% `gemvbench` gains, the 230M's and 350M's are not. Probe, not a change: a build with `PN_POOL_SPIN` 1000000 and two readers against the shipping four. Predict the 350m and 230m then gain what `gemvbench` said (-5 to -6% of decode ms), the 1.2B keeps its -5% |
| H10 | **q4_0's panel carries the -8 in the weights.** The panel's q4_0 rows are stored as 0..15 with `-8*d` as a per-block min, so every column pays an FMLA by the activation sum per block. Unpacking to -8..7 at pack time (once per 64 columns) drops it: 24 ops a column per block where H8 left 25. The int16 fold's contract holds (four products of at most 8 x 127 = 1016 a lane). Not bit-exact (the -8 moves from a float FMA into the integer sum), so paired nll. Predict LFM2 prefill **+2 to +4%**, decode untouched (the decode dot keeps its own form) |
| H11 | **The SwiGLU's scalar `expf` and divide.** `pn_k_swiglu` is the platform's `expf` one element at a time: 179 ms of the 350m's prefill (2.8% after H8) and 0.38 ms of a decode token. `backend/neon-dp`'s `silu4` (Cody-Waite exp, one divide per four lanes; 3.1e-7 worst relative error, gated there on three families) is ARMv8.0 code. `fdiv v.4s` is 13 cycles here, so the vector form is maybe 8 cycles an element against 30-40. Predict 350m prefill **+1.5 to +2.5%**, decode +0.3 to +0.5%; paired nll, with neon-dp's caveat that a single t from an ulp-level change is a draw from a wide scatter |

### R measured: two readers win on the larger files only, and R2 says why

`PN_GEMV_THREADS=2` (B) against the shipping four (A), same binary
(`e62fe18`), 17:41-18:13, 44.3 -> 55.0 C, 0x0, decode ms:

| file | A | B | by quad |
|---|---|---|---|
| lfm2.5-230m (4 each) | 2896.2 .. 2933.8, median 2904.5 | 2835.0 .. 3042.8, median 2953.2 | -0.99 / +3.50% |
| lfm2.5-350m (4 each) | 4083.7 .. 4123.4, median 4103.8 | 4082.8 .. 4142.6, median 4111.2 | +0.03 / +0.38% |
| lfm2.5-1.2b (4 each) | 12810.5 .. 12892.5, median 12860.5 | 12085.7 .. 12342.8, median **12190.3** | **-5.28 / -4.89%** |
| lfm2.5-2.6b (2 each) | 28651.5 / 28665.2 | 27649.7 / 27688.0 | **-3.45%** |
| spark-x2.5-1.7b (2 each) | 24254.8 / 24297.3 | 23998.9 / 24656.9 | +0.21% |
| lfm2.5-1.2b, **three** readers (2 each) | 12768.5 / 12865.9 | 12601.8 / 12620.8 | -1.61% |

So `gemvbench`'s 6-9% arrives on the two big LFM2 files and not on the two
small ones, although the small ones' matmuls gained as much in isolation.
Prefill is the control (the reader count is decode-only) and moved +0.3 to
+1.6% in noise.

**R2, the pool.** `core/pool.c`'s workers spin `PN_POOL_SPIN` = 20000 polls
before parking on the condvar, and one poll (an acquire load and a YIELD) is
**3.9 ns** on this A72 (a copy of the loop, 10M polls, three runs 3.90-3.96),
so the spin is 78 us. A 350m decode matmul at two readers takes 0.64 ms on
average, so the two workers a matmul does not use park during every one of
them and the next op pays two futex wakes. At four readers nobody is idle
long enough to park. A build with `PN_POOL_SPIN` 1000000 (3.9 ms) and
`PN_GEMV_THREADS=2` (B) against the shipping build (A, four readers, 78 us),
18:44-19:28, 48.2 -> 56.0 C, 0x0, tree `2efeb16`:

| file | decode A | decode B | by quad | prefill (control) |
|---|---|---|---|---|
| lfm2.5-230m (6 each) | median 2904.1 | **2825.1** | **-2.68 / -2.78 / -2.65%** | +0.62% |
| lfm2.5-350m (6 each) | median 4129.0 | **3946.2** | **-5.37 / -6.07 / -3.19%** | +1.31% |
| lfm2.5-1.2b (4 each) | median 12826.4 | **11918.3** | **-7.44 / -6.15%** | +1.00% |
| lfm2.5-2.6b (2 each) | 28549.8 | **27380.6** | **-4.10%** | -1.37% |
| spark-x2.5-1.7b (4 each) | median 24320.3 | 24091.4 | -1.41 / -2.96% | +1.38% |
| lfm2.5-350m, both at two readers: spin 78 us (A) against 3.9 ms (B), 4 each | 4092.8 | **3914.7** | **-4.10 / -6.51%** | +0.58% |

The last row isolates the spin: at two readers the parking alone costs the
350m 4-6% of a decode token. With it gone two readers win on every file,
most on the 1.2B (-7.1%), least on the all-q6_k Spark, whose q6_k decode dot
is near its issue limit at two readers (`gemvbench` 362.9 against 369.9 ms,
-1.9%, where the q4_0 files gained 6-9%). Prefill moved +0.6 to +1.4% slower
on four of five files with the long-spin build, which is not established as
the spin: the long-spin binary is a different build of a different core file.
It is under the 3% line either way.

### H10 measured: prefill another +8 to +10% on the q4_0 files

`tests/kcheck` 0 failures (lfm2.5-350m and lfm2.5-1.2b on the command line).
A = `2efeb16`, B = H10, 19:03-19:11, 53.0 -> 55.5 C, 0x0:

| | prefill ms, A | B | by quad | decode (control) |
|---|---|---|---|---|
| lfm2.5-230m (6 each) | median 3821.4 | **3546.3** | **-8.84 / -5.91 / -5.58%** | +0.01% |
| lfm2.5-350m (6 each) | median 6479.1 | **5970.2** | **-7.65 / -7.95 / -7.47%** | +0.32% |
| lfm2.5-1.2b (4 each) | median 23806.3 | **21606.9** | **-10.70 / -6.78%** | -0.01% |

Three times the prediction
of one op in 25; the per-block min load and its register are gone too, and
gcc's schedule of the four-column loop is not examined here.

Paired nll, `ppl -c 4096 --dump-nll`, `nllcmp`, four texts x files:

| | ppl A -> B | difference | t |
|---|---|---|---|
| lfm2.5-350m, wikitext-2 test from byte 0 | 415.30 -> 416.92 | +0.0039 nats | +2.01 |
| lfm2.5-350m, wikitext-2 test from byte 600000 | 561.21 -> 558.39 | -0.0050 | **-2.59** |
| lfm2.5-230m, from byte 0 | 44.78 -> 44.70 | -0.0018 | **-2.27** |
| lfm2.5-1.2b, from byte 0 | 14.118 -> 14.121 | +0.0002 | +0.30 |

Three of four past |t| = 2 and in both directions, which is the scatter
`backend/neon-dp/CLIMB.md` documented for an ulp-level change on the int8
path (a last-bit difference in one matmul, requantised through every layer
after it) rather than a quality move; the mean of the four is -0.0007 nats.
(The 350m's 415 on wikitext is the model on that text, not this backend: the
x86 `avx2` build reads 415.94.) The direct argument is the stronger one: the
old form rounded the activation sum `xd * sum(q)` and then an FMA by `-8d`,
and the new one folds the -8 into the integer sum, which is exact, so H10
removes two roundings and adds none. **Kept.**

| | | |
|---|---|---|
| H12 | **The decode dots fold in int16 too.** At two readers a core has to stream 2 GB/s, 1.1 bytes a cycle: a q6_k super-block (210 B) in ~190 cycles against a dot of ~180 instructions, a q4_0 four-block group (72 B) in ~65 against ~40. Spark's 1.9% where the q4_0 files gained 6-9% in `gemvbench` says q6_k is at that limit. `pn_fold4_s16` serves every decode dot but q8_0's: q6_k's eight runs a half (two products a lane, 8128), q4_0/q4_1's four blocks and q4_k's eight sub-blocks (four, 7620). Per q6_k half, 30 integer ops become 24; per q4_0 group, 31 become 28. Bit-exact. Predict `gemvbench` at two readers: spark 362.9 -> ~350 ms, q4_0 files -0 to -2%; engine decode at two readers the same. It also matters most where nothing here can measure it: the A53, whose decode dots were 1.5-1.9x inside their four-reader budget and would be at or past it at two |

### H12 measured: slower, reverted

Bit-exact as designed (`logits --all` and 48 greedy tokens with the top five
under each, md5 identical to H10 on lfm2.5-350m and spark-x2.5-1.7b; kcheck
0 failures). Both builds with the long spin and `PN_GEMV_THREADS=2`, A = H10,
B = H10 + H12, 19:38-19:53, 47.7 -> 56.4 C, 0x0, decode ms:

| file | A | B | by quad |
|---|---|---|---|
| spark-x2.5-1.7b (4 each) | 22709.5 23429.4 24097.6 24141.8 | 24237.9 24864.9 24939.8 25006.9 | **+4.70 / +5.21%** |
| lfm2.5-1.2b (4 each) | median 11962.8 | 12289.9 | +2.17 / +2.20% |
| lfm2.5-350m (6 each) | median 3958.4 | 4064.3 | -0.61 / +3.27 / +0.26% |

`gemvbench` at two readers could not see either direction: its passes
scatter 340-400 ms on Spark and 176-189 on the 1.2B, bimodal, for both
builds. **Reverted.** Three fewer ops a group and slower on every file: the
fold's ADDP-ADDP-SADDLP is a serial tail where the SADALPs were independent,
and at two readers the dot may be latency- rather than issue-bound; that is
a guess, not measured. The prefill control moved -1.1 / +1.6 / +0.1% with
no prefill code changed, which is the size of this compiler's layout noise
on the engine clock.

## C1 and C2: the pool's spin, then two readers

**C1 (`core/pool.c`): `PN_POOL_SPIN` 20000 -> 1000000**, 78 us -> 3.9 ms on
this A72. Timing only, so the output cannot move, and does not:
`logits --all` over 70 ids and 48 greedy tokens with the top five printed
under each, md5 identical before and after on all five files
(lfm2.5-230m a874e8e3692e / 07d43e3888e8, lfm2.5-350m f33a71fa0ff3 /
7bdc708b875b, lfm2.5-1.2b f3e3ce204be7 / 80cd5c780ec2, lfm2.5-2.6b
7b56e12b50ce / f81ee0eaaf33, spark-x2.5-1.7b 348a6955d4f7 / dd315ebb9d6f).
At the shipping four readers it is worth a little on its own; A = H10
(`71969e3`), B = H10 with the long spin, 19:56-20:03, 52.5 -> 55.0 C, 0x0:

| | decode A | B | by quad | prefill (control) |
|---|---|---|---|---|
| lfm2.5-350m (6 each) | median 4111.4 | 4077.6 | -0.68 / -0.47 / -0.81% | -0.82% |
| lfm2.5-1.2b (4 each) | median 12852.7 | 12766.1 | -0.16 / -1.32% | +2.08% (+2.09 / +3.40) |

The 1.2B's prefill control moved +2% with no prefill code changed; the
coordinator's note from the Pi 5 climb (gcc 12 moved LFM2.5 prefill 1.9-2.8%
by link layout alone) is the likely reading, and the 350m moved the other way.
What C1 is for is R2's last row: at two readers the parking costs the 350m
4-6% of a decode token.

**C2 (`pn_k_gemv_threads`): half the pool reads, as on neon-dp.** A = H10
(four readers, 78 us spin), B = H10 + C1 + `PN_GEMV_THREADS=2`, which is
C1 + C2; 20:03-20:24, 52.1 -> 55.5 C, 0x0, decode ms:

| file | A | B | by quad | prefill (control) |
|---|---|---|---|---|
| lfm2.5-230m (6 each) | median 2902.9 | **2822.2** | **-1.96 / -2.71 / -3.35%** | -0.37% |
| lfm2.5-350m (6 each) | median 4125.1 | **3957.6** | **-5.29 / -3.11 / -4.09%** | +0.49% |
| lfm2.5-1.2b (4 each) | median 12865.5 | **12023.5** | **-6.77 / -6.26%** | +0.14% |
| lfm2.5-2.6b (2 each) | 28487.5 | **27239.4** | **-4.38%** | +0.43% |
| spark-x2.5-1.7b (4 each) | median 24228.7 | 24229.9 | +0.16 / -0.27% | +0.30% |

Decode tok/s +2.9% (230m), +4.2% (350m), +7.0% (1.2B), +4.6% (2.6B), flat
on Spark (-0.9% and -2.3% in the two earlier windows, 0.0% here: q6_k's
dot does not stream faster at two, see H12 and the `gemvbench` rows).
Four of five files gain and none loses, so the default is `n_pool / 2`
for every file, as on neon-dp. **This is measured on the Pi 4B only.** The
Pi 400's and Pi 3's own reader sweeps above predate C1, and the Pi 3's A53
dots are close enough to their issue limit at two readers that it has to
be re-asked there before this ships to that board.

## Main at `de40d9f` on this board: L1, S1 and the vectorised short conv

`main` brought three changes from the Pi 5 LFM2/Spark climb that reach the
A72 unchanged: L1 (`arch/lfm2.c`, a prompt's last layer computes only what is
read and what the conv carries), S1 (`arch/spark.c`, the same trim) and C1
there (`core/forward.c`, the LFM2 short conv walked position by position over
a 64-channel tile so gcc vectorises it). Builds, all from this branch:
x0 = `186bb2a` (C2, before the merge), x0p = x0 with a 2 KB never-called
function linked early in `core/cli.c` (a same-code relink control), x1 = the
merge with `core/forward.c` from x0 (L1 and S1 without the conv), x2 = the
merge. Output: `logits --all` and the 48 greedy tokens md5-identical x0 against
x2 on all five files. 20:31-21:05, 50.6 -> 56.4 C, 0x0, ms:

| | prefill A | prefill B | by quad | decode |
|---|---|---|---|---|
| 350m, x0 / x0p (layout control) | median 5960.0 | 5923.2 | +0.03 / -1.79 / +0.38% | +1.16% |
| 1.2B, x0 / x0p (layout control) | median 21619.2 | 21802.8 | +2.44 / -0.18% | +0.20% |
| 350m, x0 / x2 | median 5980.9 | **5508.2** | **-7.87 / -8.99 / -6.99%** | +0.26% |
| 350m, x1 / x2 (the conv alone) | median 5578.6 | 5488.1 | -1.77 / -2.41 / -1.71% | +0.04% |
| 1.2B, x0 / x2 | median 21690.5 | **19543.5** | **-7.79 / -12.06%** | -0.04% |
| 1.2B, x1 / x2 (the conv alone) | median 20038.8 | 19942.1 | -2.49 / -0.08% | +0.08% |
| 230M, x0 / x2 | median 3530.3 | **3186.3** | **-10.61 / -8.70 / -10.03%** | -0.89% |
| 2.6B, x0 / x2 | 50509.4 | **47713.6** | **-5.54%** | -0.02% |
| Spark 1.7B, x0 / x2 (S1) | median 33376.4 | 32460.4 | -1.29 / -3.24% | +1.76% (bimodal) |

On the A72 the trim is most of it: L1 is -6 to -10% of LFM2 prefill (the
Pi 5 measured -6.0 to -7.0% and -3.6% on the 2.6B). The vectorised conv
reads -1.6% on the 350m (3/3 quads) and -0.5% on the 1.2B, which is the size
of the relink control's own spread (+2.4 / -1.8%): real on the 350m perhaps,
not established on the 1.2B. The conv was 2.8% of the 350m's prefill and
3.1% of the 1.2B's in the timing build at `e62fe18`, so there was little to
take on this board either way. S1 is -2.7% on Spark, as on the Pi 5, and
inside what a relink can do. Decode does not move (x2 at two readers, the
default since C2; Spark's decode at two readers is bimodal, 22.6 or 24.2 s,
in both builds).

### What gcc 12 emits for the decode dots, and H13

`objdump` of `backend/neon/kernels.c` built on the board without LTO (the
same flags otherwise). The q6_k decode loop, one super-block: **204
instructions**, 16 SMULL + 16 SMLAL2 + 16 SADALP, 15 BIF + 1 BIT, 16 SUB,
**16 MOV**, 12 ADDP, 8 SCVTF, 7 stack accesses. The q4_0 group has the same
MOVs, one per block. Each MOV copies a hoisted zero into a fresh register so
that SADALP can accumulate into it: every accumulator in these dots starts
at zero, and gcc 14 turns `vpadalq_s16(zero, t)` into one SADDLP (the A53
audit above, point 2) where **gcc 12 does not**.

| | | |
|---|---|---|
| H13 | **Say SADDLP where the seed is zero.** Every MAC helper in the file is called with a zero accumulator, so each drops its `s` and widens with `vpaddlq_s16` (SADDLP) instead of `vpadalq_s16(z, .)`: the same integers by construction, and one instruction fewer per block on gcc 12 (16 of 204 in a q6_k super-block, 4 of about 45 in a q4_0 group), nothing on gcc 14. The chains keep their shape, which is what H12 changed. Predict decode at two readers -1 to -3% on Spark, flat to -1% on the q4_0 files; the panels' q8_0 form loses one MOV per block too, and no file here uses it |

### H13 measured: fewer instructions, slower again, reverted

The build did what it said: 80 fewer `mov vN.16b` in the object file (188 ->
108) and 77 more SADDLP, kcheck 0 failures, all ten output hashes identical
to x2. At the default two readers, A = x2 (the merge), B = x2 + H13,
21:10-21:29, 48.2 -> 57.4 C, 0x0, decode ms:

| file | A | B | by quad |
|---|---|---|---|
| spark-x2.5-1.7b (6 each) | 22608.3 22636.0 23156.8 23243.1 23873.9 24279.8 | 22719.7 23504.8 24835.9 24863.8 25037.2 25053.8 | **+3.53 / +3.71 / +6.08%** |
| lfm2.5-1.2b (4 each) | median 12103.5 | 12070.7 | -0.27 / -0.17% |
| lfm2.5-350m (6 / 5) | median 3951.8 | 4059.7 | +2.97 / +2.50% |

`gemvbench` at two readers is bimodal for both builds (Spark: 341-348 or
362-379 ms a pass, switching between consecutive passes of one process), so
it cannot referee. **Reverted.** H12 and H13 took work out of the decode
dots in two different ways and both made two-reader decode slower on Spark
and the 350m and no faster on the 1.2B. Whatever bounds a two-reader decode
here, it is not the dot's instruction count, and a shorter dot can land the
two streams in the slower of the two modes more often. The modes are not a
core placement (`taskset` over {0,1}, {2,3}, {0,2}, {1,3} and all four gave
the same 181-189 ms on the 1.2B, with no second mode that time). The row
split puts the two readers half a matrix apart, and whether two concurrent
streams that far apart share DRAM banks is the next thing to ask of
`tests/streambw`; that is a core question and is not taken here.

## Where this leaves the five files (tree `9cc540d`, 21:29-21:45)

Five `--no-warm` runs a file, page cache dropped and the file read once
(`tests/resident` 100.00% every time), medians, 49.1 -> 57.9 C, 0x0, clock
never below 1.8 GHz. Peak RSS is `getrusage`'s, file pages included.

| file | MB/token | prefill | decode | RSS | `16beb7e` | score |
|---|---|---|---|---|---|---|
| lfm2.5-230m | 161.7 | **159.6 tok/s** (3208.1 ms) | **22.6** (2827.9) | 266 MB | 119.1 / 22.2 | +9.1% |
| lfm2.5-350m | 231.9 | **94.0** (5449.1) | **16.2** (3957.0) | 335 MB | 70.2 / 15.5 | +11.1% |
| lfm2.5-1.2b | 723.4 | **26.0** (19689.8) | **5.34** (11974.4) | 810 MB | 19.2 / 5.0 | +13.6% |
| lfm2.5-2.6b | 1642.7 | **10.8** (47589.9) | **2.34** (27384.9) | 1737 MB | 8.4 / 2.23 | +10.3% |
| spark-x2.5-1.7b | 1402.6 | **15.8** (32490.1) | **2.65** (24128.3) | 1506 MB | 8.9 / 2.6 | +15.9% |

Score is `prefill^0.25 x decode^0.75` against the `16beb7e` baseline at the
top of this section, whose medians of four are 4298.8 / 2881.8 ms (230m; the
119.4 in that table is a slip for 119.1), 7293.9 / 4130.9, 26691.7 / 12824.0,
61230.4 / 28679.4 and 57747.9 / 24237.2. Where it came from, by the windows above: prefill H8
(+10 to +13%), H10 (+8 to +10%), H9 (Spark +68%), and from `main` the
attention block (`e62fe18`, not measured separately here), L1 (-6 to -10% of
LFM2 prefill ms) and S1 (-2.7%); decode C1 + C2 (+3 to +7% on LFM2, Spark
flat).

Against the ceiling now (two readers, 4.27 GB/s):

| file | decode ms/token | floor | of it |
|---|---|---|---|
| lfm2.5-230m | 44.2 | 37.9 | 85.7% |
| lfm2.5-350m | 61.8 | 54.3 | 87.8% |
| lfm2.5-1.2b | 187.1 | 169.4 | 90.5% |
| lfm2.5-2.6b | 427.9 | 384.7 | 89.9% |
| spark-x2.5-1.7b | 377.0 | 328.5 (+ ~29 MB of KV: 335) | 87.1% (88.9%) |

The timing build on this tree (core's ops wrapped in timers, not committed),
one run each:

| | 350m | 1.2b | spark-1.7b |
|---|---|---|---|
| prefill: matmuls | 4993 ms (89%) | 17892 (94%) | 28735 (90%) |
| prefill: attention | 344 (6.2%) | 579 (3.1%) | 2211 (7.0%) |
| prefill: SwiGLU / GeGLU | 164 (2.9%) | 307 (1.6%) | 484 (1.5%) |
| prefill: short conv | 27 (was 183) | 63 (was 665) | — |
| decode: matmuls, ms/token | 58.7 of 61.6 | 182.9 of 186.7 | 363.0 of 375.7 |
| decode: attention, ms/token | 2.0 | 2.5 | 10.5 |

## What is left, priced and not built

1. **Two-reader decode is bimodal on this board**, in `gemvbench` as well as
   in the engine: Spark's passes read 341-348 or 362-379 ms, switching
   between consecutive passes, and H12/H13 showed that a cheaper dot does
   not move it and can make it worse. The two readers stream half a matrix
   apart; whether they collide in DRAM banks, and whether an interleaved
   row split (a `core/` change to `mm_worker`) settles them in the fast
   mode, is worth ~5% of Spark's decode and 1-3% of the LFM2 files'.
2. **Spark's decode attention** is 10.5 ms a token against ~7 ms of KV read:
   two kv heads, so `attn_worker` keeps two of four cores busy. Splitting a
   head's positions across workers is `core/`.
3. **H11, the vector SiLU**, priced at +2% of the 350m's prefill and +0.5%
   of its decode, less on the larger files. Not built here: `kernels.h`
   ties `pn_k_conv_silu`'s SiLU to `pn_k_swiglu`'s, so it would change the
   arithmetic of every llama and Qwen3.5 file on this backend while those
   are being climbed on the Pi 400. Worth doing after that climb lands, with
   neon-dp's `silu4` as is.
4. The q4_0 panel after H8 and H10 is 24 vector ops per column per block,
   16 of them the multiplies ARMv8.0 has no way around; the next op out of
   it is the SCVTF (two cycles here).
5. `core/adapters.c:188` (and `:104`): gcc 12's maybe-uninitialized warning
   on `size` is not real. `map_file` sets `*size` on every path that returns
   non-NULL and `afail` always returns NULL, but `afail` is a varargs
   function gcc 12 does not look through. Left alone; one `*size = 0` at the
   top of `map_file` would silence it if a clean gcc 12 build is wanted.

### Spark-X2.5-4B fits

`spark-x2.5-4b.pnf` (2676.0 MB, q4_k with a q6_k head) on the same tree,
21:52-21:59, 45.7 -> 53.0 C, 0x0: read twice after the cache drop,
`tests/resident` 100.00% before the first run and after each of three,
swap unchanged at 15 MB, `free` 3568 MB available with the file cached, peak
RSS 2938 MB. So its numbers can be trusted on a 4 GB board: prefill
86149.5 / 88247.7 / 90053.0 ms, **5.80 tok/s**; decode 45891.4 / 46100.2 /
46309.1 ms, **1.39 tok/s** (2672.9 MB/token: 720 ms against a 626 ms floor at
4.27 GB/s, 86.9%). No baseline was taken for it, so it is not scored; H8
reaches its q4_k panels and H9 only its head.

---

# 2026-09-23 — the A72 again (Pi 400, `pi4`): Debian 13, gcc 14.2, llama and qwen35

Board: **Raspberry Pi 400** (`pi4`, 192.168.86.57), 4x Cortex-A72 at 1.8 GHz,
4 GB, re-imaged the same day: Debian 13 (trixie), kernel 6.18.50, **gcc
14.2.0** (the rows above were gcc 12.2), EEPROM 2026-05-17, `performance`
governor forced at boot. `-march=armv8-a -mtune=native`. Tree `16beb7e`, then
`e62fe18` (main, merged before the kept changes were measured). `tests/membw`
**3.97 / 3.98 / 3.79 / 3.84 GB/s** at one to four readers; `tests/streambw`
is flat from 0.41 MB to 262 MB runs at 3.98-4.01 (two readers) and 3.80-3.84
(four). Every number above this section is a different OS, compiler and
memory figure, so nothing here is compared against them.

Files (all on the board at once; each window drops the page cache and reads
its one file first):

| file | arch | recipe | MB read/token | kv KB/token |
|---|---|---|---|---|
| `llama-3.2-1b.pnf` | llama | q4_k, lm_head q6_k (54% of bytes are q6_k) | 836.6 | 32.0 |
| `k2-horizon-0.9b.pnf` | llama | q4_k + q6_k (GGUF repack) | 608.0 | 56.0 |
| `minicpm5-2b.pnf` | llama | q4_k + q6_k (GGUF repack) | 1405.8 | 42.0 |
| `qwen3.5-0.8b.pnf` | qwen35 | all q6_k | 620.4 | 12.0 |
| `lfm2.5-1.2b.pnf` | lfm2 | q4_0 + q8_0 | 723.4 | 12.0 |
| `spark-x2.5-1.7b.pnf` | spark | all q6_k | 1402.6 | 14.0 |

lfm2 and spark were baselined here and then handed to the gcc-12 Pi 4B
(`pi4b`); their rows are kept for the record and nothing below climbs them.

## a0. The A72 issues one 128-bit multiply-class op a cycle, full stop

`tests/isabench` alone says SMULL, SMLAL2, SADALP, USHR, FMLA each issue once
a cycle and AND/ADD/ZIP/ADDP 1.48 a cycle. What it does not ask is whether
they share. A scratch probe (sixteen independent SMLAL2 plus eight of
something else, cpu2, 1.8 GHz, cycles per iteration):

| mix | cycles | if they overlapped | |
|---|---|---|---|
| 16 smlal2 | 16.0 | | |
| + 8 sadalp | **23.0** | 16 | serialised |
| + 8 ushr #4 | **23.0** | 16 | serialised |
| + 8 fmla .4s | **24.0** | 16 | serialised |
| + 4 scvtf .4s | **24.0** | 16 | serialised, 2 cycles each |
| + 8 and | 20.6 | 16 | partly |
| 4 / 8 five-op nibble chains (smull, smlal2, smlal, smlal2, sadalp) | 19.5 / 38.9 | | one op a cycle |
| 16 mul .8h / mla .16b | 32.0 | | half rate |

So on this core the Q-form multiply, the pairwise drain, the shift, the FP
multiply-add and the convert all come out of **one op per cycle** between
them, and only plain logic and adds get a second slot. The cost model for a
kernel here is the count of those ops, not the instruction count.

Measured against it, one core with L1-resident rows (scratch `dotbench`:
real rows of the file copied into a buffer, `pn_k_gemm_i8` over them):

| kernel | cycles / 256 weights | GB/s of weights per core |
|---|---|---|
| q4_k decode dot | 114-118 | 2.20-2.26 |
| q4_k decode dot, header/scale epilogue deleted (wrong answer) | 71.9 | 3.60 |
| q6_k decode dot | 156.7 | 2.41 |
| q4_0 decode dot | 103.2 | 2.51 |
| q4_k prefill panel, T=64 | 69.3 (3.69 MAC/cycle) | |
| q6_k prefill (unpacked row), T=64 | 98.3 (2.61 MAC/cycle) | |
| q4_0 prefill panel, T=64 | 68.5 (3.74 MAC/cycle) | |

At two readers a core has to supply 2.0 GB/s. **The decode dots are only
1.1-1.25x inside that**, not the 2.9-6.9x the A53 audit found — the A53
table's conclusion does not carry to the A72 at two readers. At four readers
(0.96 GB/s a core) they are 2.3-2.6x inside it.

## Hypotheses, written before the edit

**a1 — drain the int16 products with ADDP, not one SADALP per scale.** A
nibble block's int16 lane holds four products (4 x 15 x 127 = 7620), and a
q6_k run's holds two (2 x 32 x 127 = 8128). An int16 lane can hold sixteen
of the first (30480) and eight of the second (32512), so four blocks' (or
four runs') int16 sums can be folded *in int16* with two levels of ADDP and
widened once with SADDLP, landing in the same four int32 lanes `pn_fold4`
produced — the same integers, bit for bit. Per four blocks that is 3 ADDP +
1 SADDLP where it was 4 SADALP + 3 ADDP, and by a0 the SADALPs are the
expensive ones (one-a-cycle class) while ADDP is the 1.48-a-cycle kind.
Applies to the q4_k, q4_0, q4_1 and q6_k decode dots, the q6_k unpacked
prefill dot, and the nibble prefill panel. Predict: q4_k decode dot 114 ->
~102 cycles/256w and q6_k 157 -> ~140 in `dotbench`; the panel 3.69 -> ~4.0
MAC/cycle; **prefill +4 to +8%** on every file in scope; decode by whatever
the extra headroom buys at the reader count in use (a0 says little at four
readers).

**a2 — the int-to-float convert by magic number.** SCVTF is a two-cycle op
in the one slot (a0). Accumulating the widening pairwise add onto
0x4B400000 (1.5 x 2^23) and subtracting 12582912.0 gives the same float
exactly for |sum| < 2^22, for one SADALP (which replaces the SADDLP) and one
one-cycle FSUB. Bit-exact. One convert per 128 panel MACs, so predict the
nibble panel +3 to +4% and prefill +1 to +2%; nothing on decode.

**a3 — a four-row panel for q6_k prefill.** q6_k prefill unpacks one row
and runs every column against it, so each column's activation block is
loaded once per row and each row's runs are reduced on their own. Unpack
four rows instead, interleave their per-16 scales [run][row], and let one
activation load feed all four rows; a run's four int16 product registers
then fold (pn_fold4_i16) into one vector of the four rows' run sums, and the
two runs that share an activation scale combine in two FP ops. By a0's count
that is ~15 one-slot ops per 64 MACs against ~23 now. Changes the float
summation order (runs are summed per row in a different association), so it
needs the nll check. Predict the q6_k prefill kernel +25 to +40% in
`dotbench` (2.8 -> ~3.6 MAC/cycle), qwen3.5-0.8b prefill **+15 to +25%**
(all q6_k), llama-3.2-1b +5 to +8% (w_down and wv are q6_k, 29% of the
prefill MACs), decode untouched.

**a4 — two decode readers.** `pn_k_gemv_threads` takes all four cores on
this backend, from the gcc-12 measurement above ("two, three and four within
3%"). a0 changes the premise: a core supplies only 2.2-2.7 GB/s of q4_k or
q6_k weights, so two readers need 1.1x of it and four need 0.45x, and
`tests/gemvbench` on minicpm5-2b's q4_k matrices reads 3.1-3.5 GB/s at four
readers, 3.56 at three and 3.5-3.9 at two. Predict two readers faster by
3-5% of decode on every file in scope, prefill untouched (it takes the whole
pool regardless).

## Window discipline for everything below

`abba.sh` on the board under `nohup`: governor checked, page cache dropped,
the file read once, `get_throttled` and temperature at both ends, cpu0's
clock sampled every 0.5 s (its minimum is printed; it was 1800000 in every
window), then A B B A quads of `pinfer bench --no-warm --draft 0`,
milliseconds. From r4 on, one discarded run opens each window: in the first
windows the second run of a window read ~10% slow on prefill
(28679/29161/28810 ms against ~26000 on llama-3.2-1b) whichever binary it
was. Llama-3.2-1B prefill still throws a ~28.5 s run about one time in five
after that, in either arm, so its quad deltas are noisier than its medians;
qwen3.5-0.8b does not. Windows started at 49-54 C and ended at 60-64 C,
throttled 0x0 throughout.

## a1 measured: kept

Bit-exact: `pinfer logits --all` over a three-chunk prompt and 32 greedy
tokens hash identically to the base binary on llama-3.2-1b, qwen3.5-0.8b and
k2-horizon-0.9b; `tests/kcheck` 0 failures with four real files on the
command line; `dotbench` checksums identical.

`dotbench`, one core, L1-resident rows, cycles per 256 weights (two
alternations each):

| kernel | before | a1 |
|---|---|---|
| q4_k decode dot | 115.5 / 116.5 | 110.2 / 110.5 |
| q6_k decode dot (cols 1024) | 148.4 / 144.7 | 141.2 / 141.0 |
| q4_k panel, T=64 | 68.6 / 69.0 (3.73 MAC/c) | **62.3 / 62.1 (4.11)** |
| q6_k unpacked prefill, T=64 (cols 1024) | 98.2 / 98.2 | **91.1 / 91.1** |

The decode dots moved 4-5%, less than predicted: their SADALPs were not the
binding ops (the q4_k epilogue is, below). The prefill kernels moved 7-10%.

Engine, `e62fe18` against `e62fe18` + a1, ms:

| window | file | prefill A -> B (median) | quads | decode (control) |
|---|---|---|---|---|
| 17:47, 53 -> 63 C, n=4 | qwen3.5-0.8b | 20064 -> **19228, -4.2%** | -4.41 / -2.69 | 12917 -> 12916 |
| 17:41, 50 -> 61 C, n=4 | llama-3.2-1b | 26133 -> 25482, -2.5% | +5.43 / -6.21 | 16308 -> 16454 |
| 18:19, 54 -> 64 C, n=6, tg 16 | llama-3.2-1b | 26473 -> **25680, -3.0%** | +3.14 / -4.83 / -2.38 | flat |

The llama quads carry the ~28.5 s outliers above (one in each positive
quad); the medians agree with each other and with the kernel. Kept.

## a3 measured (on the a2-carrying scratch build): +44% of qwen3.5 prefill

`tests/kcheck` 0 failures on three files. `dotbench`, one core, T=64,
cycles per 256 weights: q6_k prefill **91.1 -> 65.7** (cols 1024, 24 rows),
90.8 -> 68.1 / 73.2 (cols 3584, 8 rows), 88.4 -> 74-82 (cols 6144, 4 rows):
2.8 -> 3.5-3.9 MAC/cycle, inside the predicted band. The same build carried
a2's convert in the decode dots and the nibble panel; a2 alone moved the
q4_k panel 4.03/4.11 -> 4.36/4.21 MAC/cycle and nothing else outside the
noise, so a2 is not pursued further on its own and only the panel's use of
it (pn_fold4_f32) goes in with a3.

Engine, a1 (A) against a1 + a2 + a3 (B), `PN_BENCH_TG=16`, ms:

| window | file | prefill A -> B (median) | quads | decode (control) |
|---|---|---|---|---|
| 18:08, 50 -> 64 C, n=6 | qwen3.5-0.8b | 19410 -> **13494, -30.5%** | -30.31 / -31.58 / -30.83 | +0.1% |
| 18:13, 53 -> 63 C, n=6 | llama-3.2-1b | 25664 -> **23219, -9.5%** | -6.48 / -9.34 / -13.22 | -1.4% |

Paired nll, `pinfer ppl -c 4096 --dump-nll` over the first 22 KB of
wikitext-2 test (4096 positions), a1 against a3, the `nllcmp` statistic:

| file | ppl a1 -> a3 | difference | se | t |
|---|---|---|---|---|
| qwen3.5-0.8b | 15.0078 -> 15.0010 | -0.00045 nats | 0.00071 | **-0.63** |
| llama-3.2-1b | 12.6930 -> 12.6819 | -0.00087 nats | 0.00054 | **-1.62** |

Both inside |t| < 2. The float association changed and nothing else.

## More hypotheses, stated before each went into kernels.c

**a5 — neon-dp's vector exp (pn_k_exp4, silu4) for SwiGLU, the conv SiLU and
the softmax.** All three call scalar `expf` per element here. Arithmetic
change (1.2e-7 relative on exp, 3-4 ulp on silu, the softmax sum in float
rather than double), so nll-gated. Predict prefill +1 to +3% on llama and
qwen35 (SwiGLU ~1%, softmax part of attention's 3-7%, conv 2%).

**a6 — neon-dp's column-slice walk of the delta rule for a prompt chunk**,
now that `pn_k_delta_chunk` hands the backend T tokens (main 1546a5a). A
16-column slice of a 128 x 128 head state is 8 KB and stays in L1 for the
whole chunk; the per-token step walks all 64 KB, twice the A72's L1.
Bit-exact. Predict qwen3.5 prefill -2 to -4%.

**a7 — neon-dp's line-per-row conv walk with a four-row prefetch**
(`pn_k_conv_silu`, K = 4). Bit-exact. A qwen3.5-0.8b conv row is 6144
channels, 24 KB. Predict -1 to -2% of qwen3.5 prefill.

**a8 — the q4_k decode epilogue.** With the SADALPs gone (a1) the header
chain (two TBLs, shifts, widen, four UCVTFs, multiplies) trails the MACs and
costs ~40 of ~110 cycles per super-block (deleting it: 71.9). Start it before
the MACs, convert the six-bit scales by the magic number (OR onto 2^23, FSUB)
and the sums through pn_fold4_f32. Bit-exact. Predict the q4_k decode dot
-8 to -10% in `dotbench`; in the engine only if decode runs at two readers
(a4), where a core has to supply 2.0 GB/s against the dot's 2.3.

## a6 and a7 measured

Both bit-exact (hashes above identical to a1). `PN_BENCH_TG=16`, ms,
a1 on `1546a5a` (A) against the same plus one change (B):

| window | change | qwen3.5-0.8b prefill A -> B | quads | decode |
|---|---|---|---|---|
| 19:01, 54 -> 65 C, n=6 | a6 delta slice | 19184 -> 18854, **-1.7%** | -2.28 / -0.94 / -0.30 | +0.1% |
| 19:06, 56 -> 66 C, n=6 | a7 conv line walk | 18802 -> 18904, +0.5% | +1.90 / -0.48 / ... | -0.1% |

a7 is **refuted on this board**: the A76's page-crossing penalty that it
fixed does not show at 24 KB rows on the A72. Not taken. a6 is the right
sign in every quad but under the A-arm's own 4% range; it is re-asked in the
combined window below rather than kept on this alone.

## a5 and a8 measured: both refuted

**a5 (vector exp).** a1 (A) against a1 + a5 (B), `PN_BENCH_TG=16`, ms:

| window | file | prefill A -> B | quads | decode |
|---|---|---|---|---|
| 19:59, 55 -> 65 C, n=6 | qwen3.5-0.8b | 18799 -> 19046, **+1.3%** | +1.80 / +0.25 / -0.71 | -0.2% |
| 20:04, 56 -> 65 C, n=6 | llama-3.2-1b | 25776 -> 25709, -0.3% | +9.92 / -11.33 / +2.49 | -0.2% |

No gain on either file, and the reason is on the isabench sheet: `fdiv
v.4s` is **8.0 cycles** on the A72 (`frecpe` 2.0), and silu4 ends in one, so
the vector SiLU costs about what glibc's scalar `expf` plus a scalar divide
does here. The Pi 5's gate for it was a 4-cycle divide. Not taken; the nll
runs were stopped once the speed gate had failed.

**a8 (q4_k decode epilogue first, magic-number scale convert).** `dotbench`,
q4_k decode dot, cycles per 256 weights, two alternations: a3 111.5 / 112.5
and 110.2 / 110.2 (two files' rows) against a8 109.9 / 108.3 and
110.1 / 110.3. Nothing. A variant that also split the accumulator (the mins
into their own vector, an arithmetic change) read 112.2 / 109.4 and
111.5 / 111.3: nothing either. Before a1 the same split was worth 10%
(114.4 -> 102.4); with the SADALPs gone, the out-of-order window already
overlaps the header chain with the MACs, and ~110 cycles is what this mix of
ops costs on the one slot. Not taken.

## a4 measured, first pass: two readers win on two files of four

`PN_GEMV_THREADS=2` (B) against the default four (A), same binary, standard
512 / 64 shape, ms of decode (prefill is the control: it takes the whole
pool either way):

| window | file | decode A -> B | quads | prefill (control) |
|---|---|---|---|---|
| 17:57, 53 -> 63 C, n=4 | llama-3.2-1b | 16490 -> 15717, **-4.7%** | -4.52 / -5.01 | noise |
| 19:47, 53 -> 62 C, n=4 | minicpm5-2b | 28710 -> 26841, **-6.5%** | -7.08 / -5.07 | +0.6% |
| 19:37, 52 -> 63 C, n=4 | qwen3.5-0.8b | 12909 -> 12708, -1.6% | +0.34 / -2.91 | +0.1% |
| 19:42, 55 -> 64 C, n=4 | k2-horizon-0.9b | 12170 -> 12210, +0.3% | +0.47 / +0.93 | -0.6% |

and three readers on llama-3.2-1b: 16410 -> 16214, -1.2% (-1.25 / -1.40).
So the answer is per file, which is what CLAUDE.md says the reader count
should be: picked from the file at load. The three-reader column for every
file is in the next window.

## What main brought, on this board

The coordinator's changes that reach this backend unchanged, each ABBA x3,
`PN_BENCH_TG=16`, prefill ms (decode flat in every row):

| change | file | A -> B | quads |
|---|---|---|---|
| T1 + blocked attention (`16beb7e` -> `e62fe18`) | k2-horizon-0.9b | 24667 -> 23127, **-6.2%** | -4.04 / -3.73 / -5.04 |
| the same | llama-3.2-1b | 28363 -> 27894, -1.7% | -2.33 / -6.59 / -5.42 |
| T1 for qwen35 (`e62fe18` -> `1546a5a`) | qwen3.5-0.8b | 20079 -> 19246, **-4.2%** | -1.79 / -4.04 / -5.90 |
| `PN_ATTN_CB` 8 -> 4 | k2-horizon-0.9b | 22460 -> 21850, -2.7% | -0.29 / -0.08 / -3.66 |

T1 wins here as on the A76. The blocked attention only gates in on k2
(G = 3) among these files (llama-3.2-1b and qwen3.5-0.8b are G = 4,
minicpm5-2b G = 8); the width sweep is not resolved: two of three quads read
zero. The G < 4 gate is re-asked at G = 4 on llama-3.2-1b in the next window.

## The merged tree (`de40d9f` + a1 + a3): a relink control, a6 again, the gate, a4's third column

`PN_BENCH_TG=16` for the prefill rows, ms:

| window | A -> B | file | prefill | quads | decode |
|---|---|---|---|---|---|
| 20:17, 52 -> 66 C, n=6 | same code, relinked (two unused functions appended to core/cli.c) | qwen3.5-0.8b | 12922 -> 12886, -0.3% | -0.54 / +1.23 / -1.01 | +0.1% |
| 20:21, 55 -> 65 C, n=6 | the same | llama-3.2-1b | 23093 -> 23130, +0.2% | -0.38 / -0.37 / ... | -0.6% |
| 20:28, 56 -> 65 C, n=6 | a6 delta slice | qwen3.5-0.8b | 12889 -> 12811, -0.6% | -0.00 / -2.25 / -0.51 | -0.2% |
| 20:31, 56 -> 62 C, n=6 | blocked attention gated in at G = 4 (`< 5`) | llama-3.2-1b | 22876 -> 23249, **+1.6%** | +2.63 / +0.17 / ... | +1.0% |

**The relink effect the gcc-12 Pi 5 showed (1.9-2.8% of prefill from layout
alone) does not show here on gcc 14.2**: a same-code relink moved prefill
-0.3% and +0.2%, with single quads out to 1.2%. So on this board a prefill
change needs about 1.5% to be believed, not 3%.

**a6 is not kept.** Two windows, -1.7% and -0.6%, five quads of six
negative, both inside the A-arm's own range. It is bit-exact and the right
sign, and the reason it is small is that the delta rule is a small share of
a Qwen3.5-0.8B prefill once a3 has taken 30% out of the matmuls; the Pi 5's
win came from its store budget at 9B. Recorded as the size of the prize.

**The G < 4 gate holds on the A72**: blocking at G = 4 costs llama-3.2-1b
1.6% of prefill.

Three readers against four, `PN_BENCH_PP=256` (decode only moves):

| window | file | decode 4 -> 3 | quads |
|---|---|---|---|
| 20:38, 56 -> 65 C | qwen3.5-0.8b | 12801 -> 12988, +1.5% | +1.39 / +1.56 |
| 20:44, 54 -> 63 C | k2-horizon-0.9b | 11831 -> 12247, **+3.5%** | +3.42 / +3.51 |
| 20:48, 53 -> 62 C | llama-3.2-1b | 16174 -> 15999, -1.1% | -0.86 / -1.20 |
| 20:52, 53 -> 62 C | minicpm5-2b | 28067 -> 27302, -2.7% | -1.39 / -3.87 |

and two against four once more on qwen3.5-0.8b at pp 256: 12828 -> 12652,
-1.4% (+0.42 / -1.64).

## a4: kept — half the pool

| file | 2 of 4 | 3 of 4 |
|---|---|---|
| llama-3.2-1b | **-4.7%** | -1.1 / -1.2% |
| minicpm5-2b | **-6.5%** | -2.7% |
| qwen3.5-0.8b | -1.6 / -1.4% | +1.5% |
| k2-horizon-0.9b | +0.3% | +3.5% |

Two readers is best or level on every file and three is never the best, so
the default is half the pool, the same rule neon-dp has on a Pi 5, and
`pn_k_gemv_threads` no longer needs anything from the file. Before this the
neon comment said "two, three and four within 3%, the winner not
consistent" (gcc 12.2, the older kernels, a 3.65 GB/s membw): with the
kernels as they are now and on this install, a core supplies 2.2-2.7 GB/s of
dot, and two readers is where the bus saturates without the readers
fighting over it. The A53 table at the top of this file is inside its noise
at two and is not re-measured here.

## Where a prefill goes now (`de40d9f` + a1 + a3 + a4)

A timing build (`clock_gettime` around each core op, not committed), one
512-token prefill, `--draft 0`, per matrix shape (rows x cols, type), ms, and
the MAC rate per core that implies:

| file | matrix | ms | share | MAC/cycle/core |
|---|---|---|---|---|
| llama-3.2-1b (22.0 s) | gate, up 8192 x 2048 q4_k | 9495 | 43% | 4.03 |
| | **w_down 2048 x 8192 q6_k** | **7525** | **34%** | **2.53** |
| | wq, wo 2048 x 2048 q4_k | 2427 | 11% | 3.9 |
| | attention | 1400 | 6.4% | |
| minicpm5-2b (46.7 s) | gate, up 6144 x 2048 q4_k | 20823 | 45% | 4.0 |
| | **w_down 2048 x 6144 q4_k** | **6713** | 14% | **2.8** |
| | **w_down 2048 x 6144 q6_k** | **6354** | 14% | **2.9** |
| | attention | 3583 | 7.7% | |
| k2-horizon-0.9b (20.8 s) | gate, up 5120 x 1536 q4_k | 8475 | 41% | 3.7 |
| | **w_down 1536 x 5120 q4_k / q6_k** | 2453 / 2390 | 23% | 3.2 / 3.3 |
| | attention | 2518 | 12% | |
| qwen3.5-0.8b (12.8 s) | 3584 x 1024 q6_k | 3455 | 27% | 3.8 |
| | 1024 x 3584 q6_k | 1905 | 15% | 3.4 |
| | gated delta / conv SiLU | 1199 / 479 | 9.4% / 3.7% | |

The same kernel runs a third slower on the long rows. `dotbench` says the
same thing on one core: the q6_k panel reads 3.9 MAC/cycle at cols 1024 and
3.1-3.5 at cols 6144. A four-row panel of an 8192-wide row is 32 KB of int8
plus 8 KB of scales, and the A72's L1D is 32 KB and two-way, so every
four-column pass over it comes back from L2.

**a10 — slice the panels along k.** Run the panel over a slice of the row
(a few thousand weights) for every column of the chunk, park the four rows'
partial sums in `out`, and pick them up for the next slice. The FMA chain
into each accumulator is the same sequence in the same order — a float
stored and reloaded is the same float — so it is bit-exact. Predict the
long-row matmuls at the short-row rate: llama-3.2-1b w_down 7.5 -> ~5.3 s,
**prefill -8 to -10%**; minicpm5-2b and k2 **-4 to -6%**; qwen3.5-0.8b
(3584 wide) -1 to -3%; decode untouched.

## a10 measured on one core: refuted, and the long-row gap is not L1 capacity

`dotbench`, T = 64, cycles per 256 weights, three alternations of the
committed kernel (A) against a k-sliced one (B; PN_KSLICE = 2048 weights,
the first slice's accumulators a literal zero so a short row runs its old
loop):

| rows x cols | A | B |
|---|---|---|
| q6_k, 8 x 8192 | 88.5 / 92.7 / 91.5 | 91.6 / 92.4 / 87.9 |
| q4_k, 8 x 6144 | 74.0 / 73.3 / 68.7 | 81.8 / 71.3 / 72.0 |
| q4_k, 12 x 2048 | 62.6 - 64.1 | **70.5 - 73.4** |
| q6_k, 24 x 1024 | 67.5 - 67.8 | **74.1 - 74.7** |

Slicing buys nothing on the long rows, and splitting each panel into an
always-inline pass with a `first` flag costs the short rows 10-12% of
codegen they did not need to lose. Two side probes, same tool: interleaving
the q6_k panel's four rows [run][row] so no two rows sit 8 KB apart made
cols 8192 2.8 -> 3.1 MAC/cycle and cols 1024 **3.77 -> 3.47**; padding the
activation stride by 64 or 256 bytes moved nothing. `dotbench` single runs
also wander by ~5% between invocations (a fresh buffer is a fresh physical
placement against a two-way L1), which is why every row above is three
alternations. Reverted; the long-row gap is recorded, not explained: it is
not the panel's L1 footprint, not the activation stride, and not the pack.

## P1 (activations packed at the matmul's width) on the A72: not neutral

`16beb7e` with c15fe84 reverted (A: every column at the widest stride) against
`16beb7e` (B: at the matmul's own width), `PN_BENCH_TG=16`, prefill ms:

| window | file | A -> B | quads |
|---|---|---|---|
| 21:21, 50 -> 62 C, n=4 | minicpm5-2b (widest 6144) | 50906 -> 52440, **+3.0%** | +3.28 / +2.65, ranges disjoint |
| 21:16, 48 -> 61 C, n=4 | llama-3.2-1b (widest 8192) | 28202 -> 29462, +4.5% | -4.51 / +9.31 |

On the Pi 5 the fix was +4.4 / +5.0% of prefill; on this board it **costs**
MiniCPM5-2B 3.0% and Llama-3.2-1B is unresolved (its ~28.5 s outliers again).
The A72's L2 is 16-way and 1 MB, so the A76's 8-way fold does not happen here,
and what the wider stride may be buying instead is not established. It is a
core/ layout shared by every backend, so it is reported here rather than
changed; the stride sweep on the current tree is the next window.

## Where the files stand: `de40d9f` (main) against this branch

a1 + a3 + a4 on `de40d9f`, the standard 512 / 64 shape, ABBA, ms
(membw 3.96 / 3.90 / 3.79 / 3.85 at the start of the window):

| window | file | prefill main -> branch | quads | decode main -> branch | quads |
|---|---|---|---|---|---|
| 21:30, 54 -> 63 C, n=6 | qwen3.5-0.8b | 18997 -> 12912, **-32.0%** | -32.9 / -31.8 / -32.1 | 12878 -> 12774, -0.8% | -0.9 / -2.0 / -0.6 |
| 21:37, 54 -> 61 C, n=6 | llama-3.2-1b | 26658 -> 22959, **-13.9%** | -16.8 / -15.3 / -16.5 | 16356 -> 15874, **-2.9%** | -4.1 / -0.2 / -3.2 |
| 21:47, 55 -> 62 C, n=4 | k2-horizon-0.9b | 23454 -> 21585, **-8.0%** | -7.8 / -9.0 | 12187 -> 12234, +0.4% | +0.7 / +1.3 |
| 21:52, 54 -> 62 C, n=4 | minicpm5-2b | 51416 -> 45896, **-10.7%** | -10.7 / -10.9 | 28811 -> 27047, **-6.1%** | -6.4 / -8.3 |

| file | prefill tok/s | decode tok/s | score `pp^0.25 * tg^0.75` |
|---|---|---|---|
| qwen3.5-0.8b | 26.95 -> **39.65** | 4.97 -> 5.01 | **+10.8%** |
| llama-3.2-1b | 19.21 -> **22.30** | 3.91 -> **4.03** | **+6.1%** |
| k2-horizon-0.9b | 21.83 -> 23.72 | 5.25 -> 5.23 | +1.8% |
| minicpm5-2b | 9.96 -> **11.16** | 2.22 -> **2.37** | **+7.9%** |

Decode against its byte floor (bytes / 3.97 GB/s; the second figure adds the
KV cache at positions 512-576 and, for qwen35, the 37.8 MB of delta state a
token reads and writes):

| file | MB/token | floor ms | branch ms/token | of weights floor | of weights + KV/state |
|---|---|---|---|---|---|
| llama-3.2-1b | 836.6 | 210.7 | 248.0 | 85.0% | 86.7% |
| qwen3.5-0.8b | 620.4 | 156.3 | 199.6 | 78.3% | 83.9% |
| k2-horizon-0.9b | 608.0 | 153.1 | 191.2 | 80.1% | 84.1% |
| minicpm5-2b | 1405.8 | 354.1 | 422.6 | 83.8% | 85.2% |

and the two handed-over files, from the first-look timing run on `16beb7e`
(not re-measured): lfm2.5-1.2b 723.4 MB, 223.1 ms against 182.2 (81.7%);
spark-x2.5-1.7b 1402.6 MB, 408.4 ms against 353.3 (86.5%).

The rest of a decode token on this board is not in one place: at two
readers every q4_k/q6_k gemv runs at 3.3-3.8 GB/s against streambw's 4.0
(the dots are only 1.1-1.3x faster than the bus at two readers, a0), and
qwen35's lm_head (248070 x 1024 q6_k, 208 MB) alone is 56 ms of its 200.

## The Pi 4B branch's kernels on this board, and what this branch keeps

The gcc-12 Pi 4B climb (`worktree-agent-a2a734c22aaf6c13c`, LFM2.5 and
Spark) landed H8 (the nibble panel folded in int16), H9 (a four-row q6_k
panel folded in int16), H10 (q4_0's panel carries its -8), C1 (the pool
spins 1000000 polls before parking) and C2 (half the pool at decode) the
same afternoon. **H8 is a1's panel half, H9 is a3, C2 is a4.** Measured
here, gcc 14.2, their tip `2a9aeb9` (B) against this branch's a1 + a3 + a4
with C1 added (A), same `de40d9f` base:

| window | file | prefill A -> B | quads | decode A -> B | quads |
|---|---|---|---|---|---|
| 22:12, 53 -> 63 C, n=6 | qwen3.5-0.8b | 12931 -> 12953, +0.2% | +0.61 / -2.07 / +0.43 | 12796 -> 12513, -2.2% | -0.49 / -0.55 / -2.14 |
| 22:18, 55 -> 64 C, n=6 | llama-3.2-1b | 22983 -> 22074, **-4.0%** | -1.42 / -3.33 / -6.42 | 16144 -> 16085, -0.4% | -2.38 / -0.95 / -1.30 |

`logits --all` and 32 greedy tokens hash **identically** between the two
builds on llama-3.2-1b, qwen3.5-0.8b and minicpm5-2b: H9 and a3 do the same
float arithmetic in the same order (a run pair's two converted sums, an FMUL,
an FMLA, one FMLA by the activation scale), and a1's extra decode-dot folds
are integer-exact. So **H9's paired nll on q6_k-heavy files is a3's**:
t = -0.63 on qwen3.5-0.8b and -1.62 on llama-3.2-1b (above). Where they
differ is layout: H9 packs the four rows [run][row][16], which on this board
is 4% faster on llama-3.2-1b's 8192-wide w_down and level on qwen3.5's
narrow rows; a1's decode folds bought nothing measurable in the engine (a1
row: decode flat). **So this branch goes back to main's kernels and the
merge should take H8 + H9 + C2 rather than a1 + a3 + a4.** H10 touches only
q4_0 panels, which no file in this scope has.

**C1 (spin 1000000)** on this board, a1 + a3 + a4 without (A) and with (B):

| window | file | decode A -> B | quads | prefill |
|---|---|---|---|---|
| 22:27, 56 -> 62 C, n=4 | qwen3.5-0.8b | 12837 -> 12845, +0.1% | -2.20 / +1.40 | +0.4% |
| 22:31, 55 -> 61 C, n=4 | llama-3.2-1b | 15607 -> 15666, +0.4% | +0.72 / -0.51 | -0.2% |

Level on both: no parking cost to remove at these files' matmul lengths,
and no harm.

**C2's reader sweep with C1 in**, `PN_BENCH_PP=256`, four readers (A)
against the default two (B):

| window | file | decode A -> B | quads |
|---|---|---|---|
| 22:37, 54 -> 63 C | qwen3.5-0.8b | 12883 -> 12585, **-2.3%** | -1.40 / -2.40 |
| 22:41, 54 -> 62 C | llama-3.2-1b | 16196 -> 16071, -0.8% | +0.49 / -4.19 |
| 22:45, 54 -> 63 C | k2-horizon-0.9b | 11777 -> 11442, **-2.8%** | -3.39 / -2.31 |
| 22:49, 54 -> 63 C | minicpm5-2b | 28379 -> 27057, **-4.7%** | -5.44 / -4.44 |

With the spin, two readers win on all four files, including k2, which was
level without it (+0.3%). C2 holds on the Pi 400 at gcc 14.2.

**The activation stride once more**, on the a1 + a3 + a4 tree,
minicpm5-2b, `PN_BENCH_TG=16`: at the matmul's width (A) against the
widest (B) 45667 -> 46078, +0.9% (-1.38 / +3.29), and against cols + 64
bytes (B) 46978 -> 45542, **-3.1%** (-3.20 / -0.99), decode -1.5%. The P1
cost measured on `16beb7e`'s kernels does not reproduce on these; a padded
stride is the better-looking of the three and is a core/ question, left for
whoever owns `pn_matmul`.

## The boards, as of this section

| | Pi 400 (`pi4`) |
|---|---|
| cores | 4 x Cortex-A72, 1.8 GHz |
| OS, kernel | Debian 13, 6.18.50 |
| gcc | **14.2** |
| `membw` 1-4 readers | **3.97 / 3.98 / 3.79 / 3.84 GB/s** |
| `streambw`, 0.4-262 MB runs | 3.98-4.01 (2 readers), 3.80-3.84 (4) |
| one core, L1-resident (dotbench) | q4_k decode 110-116 cyc/256w, q6_k 141-157; q4_k panel 4.0-4.1 MAC/cyc, q6_k panel 3.5-3.9 |
| decode readers | half the pool (C2) |

---

# 2026-09-24 — Verifying the Pi 4B branch: H10's quality on `pi4b`, and all of it on the A53 (`pi3`)

The section above landed H8, H9, H10, C1 and C2 on an A72 with gcc 12. This
one settles what it left open, on two boards: H10's paired nll, which read
t = +2.01, -2.59, -2.27, +0.30 over four text x file pairs and so failed
`|t| < 2` as recorded; and everything on the Pi 3's A53 with gcc 14, where
none of it had been measured. H9's paired nll on q6_k-heavy files is the
Pi 400 section's a3 (hash-identical outputs; t = -0.63 on qwen3.5-0.8b,
-1.62 on llama-3.2-1b) and is not repeated here.

## H10's paired nll, settled on `pi4b`

**Texts.** 24 slices of about 12 KB each, cut at line boundaries, every one
scored as its own `ppl -c 2048 --dump-nll` window (2048 positions): 13 from
wikitext-2 test at byte offsets 60k to 1.1M, avoiding the two windows the
first run used (bytes 0 and 600000); 3 from this README, 2 from `SPEC.md`,
1 from `docs/steering.md`, 4 of C (`core/forward.c`, `serve.c`, `chat.c`,
`tokenizer.c`) and 2 of Python (`tools/pinfer_tools/convert.py`). The 1.2B
used the first 16, the 2.6B the first 12 (the list interleaves the kinds, so
each file sees all five). A = `2efeb16` (the tree just before H10), B =
`71969e3` (H10), both built on the board, gcc 12.2. A repeated run of one
binary on one slice is md5-identical, so every difference below is the
change's.

**Sign convention** (`tools/pinfer_tools/nllcmp.py`): d = nll(B) - nll(A)
per position, so a positive difference and a positive t mean **H10 has the
higher loss**; its verdict reads "b is worse" past t = +2 and "a is worse"
past -2.

| file | positions | nll A -> B, nats | d | `nllcmp` t (positions) | slice-level t (k slices) | slices past \|t\| = 2 |
|---|---|---|---|---|---|---|
| lfm2.5-230m | 49152 | 3.41747 -> 3.41665 | -0.00083 | **-3.56** | -1.64 (24) | 7 (1 +, 6 -) |
| lfm2.5-350m | 49152 | 5.46755 -> 5.46920 | +0.00165 | **+2.88** | +0.64 (24) | 10 (6 +, 4 -) |
| lfm2.5-1.2b | 32768 | 2.84430 -> 2.84326 | -0.00104 | **-3.35** | -1.59 (16) | 4 (1 +, 3 -) |
| lfm2.5-2.6b | 24576 | 3.03885 -> 3.03830 | -0.00055 | -1.20 | -0.31 (12) | 6 (3 +, 3 -) |
| **all four, pooled** | 155648 | | **-0.00005** (-0.00%) | **-0.21** | -0.05 (76) | 27 of 76 |

The slice-level t takes each slice's mean difference as one observation, so
it does not assume that 2048 positions of one text are independent. They are
not: if they were, the per-slice t would scatter as a unit normal, and its
standard deviation across slices is **2.15 (230m), 4.59 (350m), 1.99 (1.2B)
and 3.56 (2.6B)**. A last-bit change in one matmul is carried through every
layer after it and shifts a whole slice one way: on the 350m, `docs/steering.md`
reads +0.048 nats in every 256-position eighth of its window (t = +18.35) and
`SPEC.md`'s first slice -0.023 in every eighth (t = -7.53).

**A null control** says how large that scatter is for a change with no
direction at all: A against A built with `-ffp-contract=off` (no FMA
contraction anywhere in the engine, the kernels' intrinsics untouched), the
same slices.

| null, A -> A without FMA contraction | d | `nllcmp` t | slice-level t | slices past \|t\| = 2 | sd of slice t |
|---|---|---|---|---|---|
| lfm2.5-230m (24) | -0.00047 | **-2.06** | -1.21 | 7 (2 +, 5 -) | 1.66 |
| lfm2.5-350m (24) | -0.00013 | -0.24 | -0.08 | **13** (5 +, 8 -) | 2.77 |

The null crosses `|t| = 2` on the 230m with 49152 positions, and puts more
single slices past it on the 350m than H10 does. So `nllcmp`'s t on one text
or one file is not a verdict for an ulp-level change on these models, which
is what `backend/neon-dp/CLIMB.md` found for the vector SiLU; what does hold
is the pooled number over enough independent text.

**Verdict: H10 kept, with this evidence.** Over all four files and 155,648
positions `nllcmp` reads **-0.0000 nats, t = -0.21, indistinguishable**, and
the slice-level t is -0.05 over 76 slices. No file reaches `|t| = 2` at the
slice level. The per-file position-level t is past 2 on three files, two of
them in H10's favour; an inverse-variance combination of the four per-file
slice estimates is -0.00083 +- 0.00039 nats (t = -2.16), also in H10's
favour, which is the direction the arithmetic predicts (the -8 folded into an
exact integer sum instead of a float product of the rounded activation sum,
added to an accumulator of the opposite sign). Nothing measured here says
H10 is worse on any file.

## The A53 (`pi3`): Pi 3B+, 905 MB, gcc 14.2, `temp_soft_limit=70`, heatsink case

Trees, each built on the board with `make -j4`: **M** = main `de40d9f`; **Mp**
= M plus a 2 KB never-called function linked into `core/cli.c` (`.text`
+0x840), the same-code relink control; **K** = the branch tip `2a9aeb9` with
`core/pool.c` from main and C2's hunk reversed, which is main + H8 + H9 + H10;
**T** = the tip, which is K + C1 + C2; **T20** = T with `PN_POOL_SPIN` 20000,
which is C1 alone taken out. `tests/kcheck` on T: 0 failures (lfm2.5-230m,
granite-4.0-350m, smollm2-135m, and the synthetic q6_k cases at T = 1, 2, 3,
4, 7, 8, 64). Window discipline for every row: nothing else running (checked
before each file), governor `performance`, cache dropped and the file read
once (`tests/resident` 100.00%), cooled below 52 C before every run, `bench
-c 1024 --no-warm --draft 0` (512 prefill / 64 decode), and the real ARM clock
(`vcgencmd measure_clock arm`) sampled every 0.5 s with a run marked
throttled if it fell under 1390 MHz. **No run in any window was.**
`get_throttled` read 0x80000 at both ends of every window, the sticky
"soft limit has occurred" bit from before this section, never 0x8 (active).
A poll of `core/pool.c`'s spin is **3.59-3.60 ns** on this core (the
`spintime` loop, three runs, cpu1), so 1000000 polls is 3.6 ms.

### H8 + H9 + H10 together: M against K, 22:13-23:20, 47.2 -> 56.9 C

| file | prefill ms M -> K | by quad | prefill tok/s | decode (control) |
|---|---|---|---|---|
| lfm2.5-230m (q4_0) | 7779.4 -> **6762.5** | -13.06 / -13.03 / -12.79% | 65.8 -> 75.7, **+15.0%** | +0.14% |
| lfm2.5-350m (q4_0) | 13325.9 -> **11310.0** | -15.15 / -15.17 / -15.10% | 38.4 -> 45.3, **+17.8%** | +0.08% |
| granite-4.0-350m (q6_k) | 22377.2 -> **15184.9** | -32.23 / -32.23 / -31.78% | 22.9 -> 33.7, **+47.4%** | +0.46% |
| smollm2-135m (q8_0) | 7348.6 -> 7476.2 | **+1.57 / +1.37 / +2.13%** | 69.7 -> 68.5, **-1.7%** | +0.20% |
| relink control, M -> Mp, 2 quads each | | +0.35 / +0.18, -0.37 / +0.79, +0.05 / +0.40, +0.19 / -0.51% | | +0.55 / +0.14 / +0.11 / -0.01% |

Medians of six; the relink control's spread is under 0.8% on every file, so
the three wins are the kernels and the q8_0 loss is real. H9 does not reach
the q4_0 files, so their -13 to -15% is H8 and H10 together (on the A72 they
were -10 to -11% and -6 to -8% of what was left); Granite's -32% is H9.

**The q8_0 panel lost 1.7% without its code changing.** H8-H10 do not touch
q8_0's arithmetic (`logits --all` md5-identical, M against K, on
smollm2-135m), and H8 left its path the same operations in the same order,
now written as one expression. What moved is gcc 14's LTO: in M
`pn_k_gemm_i8` is inlined into `mm_worker` (9.6 KB), in K it has grown to
10.9 KB and stays out of line, and the q8_0 four-column inner loop goes from
149 instructions with 5 stack accesses to 151 with 7 (`objdump`, the loop
with 32 SMULL + 16 SADALP + 16 SADDLP per block). Two more stack accesses a
block on an in-order core is the likely reading, not isolated here. Not
chased: it
is a register-allocation question for the next climb on this file, and q8_0
is two of the Pi 3's seven files.

### C1 and C2: the reader sweep, with the spin and without, 23:25-00:44

Decode ms, medians of three, the T/T20 order flipped each rep; T is the tip
(1000000 polls), T20 the same tree at 20000. Same two binaries at every
reader count, set by `PN_GEMV_THREADS`.

| file | readers | T (C1) | T20 | C1, by rep |
|---|---|---|---|---|
| lfm2.5-230m (q4_0) | 1 / 2 / 3 / 4 | 8349.8 / **5221.9** / 5252.5 / 5355.4 | 8445.1 / 5345.8 / 5323.7 / 5446.6 | -0.8..-1.9 / **-1.7..-2.4** / -1.1..-1.9 / -1.6..-1.8% |
| lfm2.5-350m (q4_0) | 1 / 2 / 3 / 4 | 12724.7 / 7507.5 / **7294.9** / 7395.9 | 12833.9 / 7693.2 / 7411.8 / 7543.5 | -0.9..-1.1 / -2.2..-2.6 / -1.3..-3.9 / -1.4..-3.0% |
| granite-4.0-350m (q6_k) | 1 / 2 / 3 / 4 | 21331.1 / 12554.2 / 10944.5 / **10902.7** | 21405.8 / 12843.8 / 11391.9 / 11427.0 | -0.4..-0.6 / -1.9..-2.9 / -3.8..-4.3 / -4.4..-6.2% |
| smollm2-135m (q8_0) | 1 / 2 / 3 / 4 | 6828.1 / **5421.7** / 5675.2 / 5904.7 | 6960.8 / 5723.6 / 5837.5 / 6053.5 | -1.7..-1.9 / -4.7..-5.5 / -1.7..-3.8 / -2.3..-2.6% |

And the two other Pi 3 files on T alone, two runs a count (02:33-03:03):

| file | 2 readers | 3 | 4 |
|---|---|---|---|
| qwen3.5-0.8b (q6_k) | 25428.9 / 25349.1 | 22653.6 / 22054.0 | 22231.2 / 22234.1 |
| minicpm5-1b (q4_k) | 21292.5 / 21008.3 | **18734.6 / 18710.2** | 19035.9 / 19006.2 |

**C1 is kept on the A53**: faster at every reader count on every file, 16
of 16 file x count cells and every rep in them, -0.4 to -6.2%; prefill (the
control) within 0.7%.

**C2 is not right for the A53 as it stands.** Two readers against four:
-2.5% (230m), +1.5% (350m), **+15.1% (Granite)**, -8.2% (SmolLM2), +14.2%
(Qwen3.5-0.8B), +11.2% (MiniCPM5-1B). The branch's own warning was the
right one: this core's decode dots are 1.5x (q6_k) and 1.9x (q4_0) inside
their four-reader byte budget (the A53 isabench table above), so a core
asked to stream half the bytes cannot, and every type with an unpack wants
three readers (four is within 0.5% of three on the two q6_k files). q8_0,
3.7x inside, still wants two by 4.7%.

### The gate: C2 per core, from the machine and the file

`pn_k_gemv_threads` now reads the core from MIDR_EL1
(`/sys/devices/system/cpu/cpu0/regs/identification/midr_el1`: 0x410fd034 on
the Pi 3, part 0xd03, Cortex-A53; 0x410fd083 on the Pi 4B, part 0xd08) once,
and on an A53 reads with three of four for every file whose main weight type
is not q8_0; everywhere else, and wherever MIDR cannot be read, half the pool
as before. The file's side of it is `pn_model.main_type`, the type holding
most of its matrix bytes, which replaces the all-q6_k flag in the same slot
(`neon-dp`, `avx2` and `ref` ignore it, as they ignored the flag). No user
flag; `PN_GEMV_THREADS` still overrides.

Built on the board as G, 03:04-03:23: `logits --all` md5-identical to T on
smollm2-135m, lfm2.5-230m and granite-4.0-350m; `bench` prints three readers
for the two q4_0 files, the two q6_k files and MiniCPM5-1B (q4_k), two for
SmolLM2 (q8_0). T (two) against G, A B B A x 2:

| file | decode T -> G | by quad | prefill (control) |
|---|---|---|---|
| granite-4.0-350m | 12612.8 -> **10950.9** | -13.52 / -12.91% | +0.00% |
| smollm2-135m (both two: relink control) | 5367.5 -> 5361.3 | -0.09 / -0.30% | +0.21% |

On the Pi 4B the same build prints two readers for all eight files there
(the four LFM2.5, Spark-X2.5-1.7B, Qwen3.5-0.8B, Granite 4.0-350m,
Llama-3.2-1B), so the A72 keeps C2 exactly.

### The spin's heat

A decode batch back to back with no cooling between runs: lfm2.5-350m, 64
prompt tokens and 896 decoded at `-c 1024`, ten runs (about 17.5 minutes),
from 50 C, temperature and the real clock every 2 s.

| configuration | decode, 896 tokens (median of ten) | temperature after run 1 / 5 / 10 | peak | clock |
|---|---|---|---|---|
| main's (four readers, 20000 polls: T20 at 4) | 104.5 s | 56.9 / 61.8 / 63.4 C | 64.5 C | 1400 MHz throughout |
| C2 without C1 (two readers, 20000 polls), two batches | 106.7 s | 53.7-56.4 / 58.5-59.1 / 60.1-61.2 C | 60.7 / 61.2 C | 1400 |
| the branch tip (two readers, 1000000 polls) | 104.1 s | 57.5 / 63.4 / 66.6 C | **67.1 C** | 1400 |
| **G, the gate (three readers, 1000000 polls)** | **101.4 s** | 56.9 / 62.3 / 65.0 C | **65.5 C** | 1400 |

At two readers the long spin keeps the two idle cores busy and the board
runs **6 C warmer** than the same readers with the short spin, 3 C over
main. It never reached this board's 70 C soft limit and the clock never
moved, but on a Pi 3B+ at the firmware's default 60 C limit every
configuration here would throttle, main's included. The gate
reads with three, so one core spins where the tip had two: 1 C over main's
peak for a batch 3.0% faster than main's and 2.6% faster than the tip's.
That is the configuration this board ships with, and C1 stays.

## Verdicts

| change | A72 (Pi 4B, gcc 12; Pi 400, gcc 14) | A53 (Pi 3, gcc 14) | verdict |
|---|---|---|---|
| H8 (nibble panel in int16) | prefill +10 to +13% | with H9 and H10: q4_0 prefill +15.0 / +17.8% | **keep** |
| H9 (q6_k four-row panel) | Spark prefill +68%; nll t = -0.14 (Spark), -0.63, -1.62 (Pi 400) | Granite prefill +47.4% | **keep** |
| H10 (q4_0 panel carries its -8) | prefill +8 to +10%; nll pooled over four files t = -0.21 | in the +15 to +18% above | **keep, with this section's nll** |
| H8-H10, side effect | — | q8_0 prefill -1.7% (gcc 14 spills two more registers in the panel loop) | recorded, open |
| C1 (spin 1000000) | decode level to -6% (Pi 4B), level (Pi 400) | decode -0.4 to -6.2% at every reader count; with the gate, 1 C over main's peak in a 17-minute decode | **keep** |
| C2 (half the pool) | decode +3 to +7% (LFM2.5), level on q6_k | right for q8_0 only; +12 to +15% slower on q4_k and q6_k | **gate: three of four on an A53 unless the file is q8_0** |

Against main on this board, with the gate (decode from the sweep, prefill
from M against K; the two come from different windows an hour apart, which
the relink control bounds at under 1%):

| Pi 3B+, `-c 1024` | prefill tok/s, main -> gate | decode tok/s, main -> gate |
|---|---|---|
| LFM2.5-230M (q4_0) | 65.8 -> 75.7 (+15.0%) | 11.79 -> 12.18 (+3.3%) |
| LFM2.5-350M (q4_0) | 38.4 -> 45.3 (+17.8%) | 8.52 -> 8.77 (+3.0%) |
| Granite 4.0-350m (q6_k) | 22.9 -> 33.7 (+47.4%) | 5.64 -> 5.85 (+3.6%) |
| SmolLM2-135M (q8_0) | 69.7 -> 68.5 (-1.7%) | 10.58 -> 11.80 (+11.6%) |

The decode column is 3.0-3.6% on the three files with an unpack and 11.6%
on SmolLM2: C1 and the reader count, since no decode kernel changed.

## Left open

1. **The q8_0 panel's two extra spills** on gcc 14 (above): -1.7% of
   SmolLM2's prefill on the A53. Whether a `noinline` on the q8_0
   specialisation, or a panel written so `pn_k_gemm_i8` inlines again, gets
   it back is a question for `tests/isabench` and a relink control.
2. **The README's Pi 3 rows** (2026-09-18) predate every change here. The
   rows above are A B B A medians against main, not the README's five fresh
   `--no-warm` runs, so they were not copied into it.
3. **The A53's decode sits at three readers** because its dots are too slow
   for two. H12 and H13 (the decode dots folded in int16, and SADDLP for zero
   seeds) were slower on the A72 at two readers; on the A53 at three, where
   the dot is the limit, they are worth asking again.

# 2026-09-24 — two activation-layout questions on the A72 (Pi 400, `pi4`): the chunk and the stride

Board as in the Pi 400 section above: `pi4`, 4 x Cortex-A72 at 1.8 GHz,
Debian 13, gcc 14.2, `-march=armv8-a -mtune=native`, `performance` forced
at boot. Tree: main `746baf2` with the Pi 4B branch's `b5b126f` (H8),
`9fe8fb5` (H9), `71969e3` (H10), `6c9247c` (C1) and `186bb2a` (C2) picked
onto it, which is what is to ship once the A53 check clears them. They
merged as main `fdb2431` while these windows ran, with one more change
(`5a0f46a`, three decode readers on an A53) whose branch an A72 never
takes, so on this board the measured tree and `fdb2431` run the same code;
the final windows below are on `1ab28ea`, main after the pool's spin became
a time from the backend (4 ms on neon, which is what 1000000 polls came to
here). Six files
(widest matmul width, i.e. `intermediate`, in brackets): qwen3.5-0.8b
(3584), k2-horizon-0.9b (5120), minicpm5-2b (6144), spark-x2.5-1.7b (6656),
llama-3.2-1b (8192), lfm2.5-1.2b (8192).

## Hypotheses, written before measuring

The panel (pn_panel_gemm, pn_panel_q6k) packs four weight rows and then runs
every column of the chunk against them, four columns at a time. So for each
four rows it re-reads the chunk's whole activation block: T x cols int8 plus
two fp32 per 32 (d and the sum), **1.25 x T x cols bytes**. All four cores
read the same block, and on the A72 they share one 1 MB, 16-way L2 with no
L3 behind it; the A76 has 512 KB of L2 per core and a 2 MB L3, which is
where the Pi 5's line at 10240 (1.6 MB at 128) came from.

| | |
|---|---|
| K1 | **The chunk, 512-token prompt, 128 against 64.** At T = 128 the w_down block is 573 KB (qwen3.5-0.8b), 800 KB (k2), 983 KB (minicpm5-2b), 1065 KB (spark), 1311 KB (llama, lfm2.5-1.2b); at 64, half. The A72's panel does ~4 MACs a cycle where the A76's SDOT panel does several times that, so the per-panel pack is a smaller share of a chunk here and 128 buys less than on the Pi 5. Predict **-0.5 to -1.5% on qwen3.5-0.8b and k2**, **flat to +1% on minicpm5-2b and spark** (near the L2), **+1 to +3% on llama-3.2-1b and lfm2.5-1.2b** (past it), decode flat. The A72's line, if there is one, at widest 5120-6144, well under the A76's 10240 |
| K2 | **100-token prompt**: one chunk at 128 against 64 + 36 at 64. Saves a pass over the weights and a chunk's fixed work: **-1 to -3% where the block fits** (qwen, k2), flat to a loss on the 8192-wide files (100 x 8192 x 1.25 = 1.0 MB) |
| K3 | 96, only if 128 is mixed: between the two, and at 100 tokens a 96 + 4 split, which on this backend costs no kernel change (neon has no small-T kernel below the panel) |
| K4 | **Hashes identical at every chunk** on this backend: neon has no second kernel for short chunks (neon-dp's C3 tail came from `gemm_small`), and the four-column and one-column panel loops do the same arithmetic per column |
| K5 | **The A53 wants a lower line, if any.** Its L2 is 512 KB: the same budget puts 128's line near widest 3000, where the A72's is predicted at 5120-6144, so a width-only rule that suits the A72 would move the Pi 3's qwen3.5-0.8b (3584), lfm2.5-350m and minicpm5-1b (4608) onto 128 against half the cache. Not measured here (`pi3` is another agent's) |
| S1 | **The stride, cols + 64 bytes against cols.** The panel's four columns are four read streams `q_stride` apart. The A72's L1D is 32 KB, **2-way**: a 16 KB way, 256 sets. At stride 8192 the four streams sit at 0, 8, 16, 24 KB, i.e. on two sets, two streams a set plus the packed weights passing through: conflict misses, every block. At 2048, 3584, 5120, 6144 and 6656 the four land on four different sets. Predict a 64-byte pad helps **only the 8192-wide matmuls**: llama-3.2-1b and lfm2.5-1.2b prefill **-2 to -5%** (w_down is 34% of llama's prefill and runs at 2.5 MAC/cycle against 4.0 for the gate), every other file **flat within 1%**, so minicpm5-2b's -3.1% on the a1 tree does not reproduce. `dotbench` said a 64- or 256-byte pad moved nothing at 8 x 8192 q6_k (a10 above), which is the evidence against this |
| S2 | Hashes identical: only addresses move |
| S3 | **The Pi 5, by argument.** P1's problem was the widest stride folding 64 short columns onto a quarter of the A76 L2's sets; cols + 64 keeps the block contiguous but for one line a column (+64/cols of footprint: 3% at 2048, 6% at 1024), so it does not fold. The A76's L1D is 64 KB 4-way, so its four panel streams at 8192 fit their set's ways anyway. Predict neutral there, by argument; if the pad wins here and the argument is not good enough, the backend answers it |

## Windows

`win.sh` on the board under `nohup`: governor checked (`performance`), page
cache dropped, the file read once, `get_throttled` and temperature at both
ends, cpu0's lowest clock over the window (1800000 in every one), one
discarded run, then palindromic passes (A B C D D C B A) of `pinfer bench
--no-warm --draft 0`, three passes a window, `PN_BENCH_TG=16`. Every window
here read 0x0 at both ends and ran 49-54 C to 61-66 C; `membw` read
3.96 / 3.86 / 3.93 GB/s at two to four readers after the last one. Medians
of six runs an arm; the bracket is the three per-pass ratios against the
first arm (the mean of an arm's two runs in a pass over the first arm's
two).

Each question carries a **relinked same-code control**: the tree with an
unused 1.1 KB function appended to `core/util.c` (marked `used`, so the link
keeps it). On `746baf2` + picks it moves `mm_worker`, which the panels
inline into, by 0x80 and later code by 0x5e0; on `1ab28ea` it moves
`mm_worker` from 0xfaac to 0x4c00. Here that control reads **-2.2 to +2.2%
of prefill** on single arms, more than the ±0.3% the Pi 400 section above
measured on `de40d9f`: at these kernels a layout alone is worth about 2% on
this board, and a change is believed only when it clears that on both
layouts.

Decode after the prompt is the control for everything here, and at 16
tokens it is bimodal in every arm and every build (two bands 5-9% apart:
qwen3.5-0.8b 2820-2850 or 3020-3090 ms), so a single decode median moves by
up to 6% with nothing changed. None of the decode columns below moves
outside that.

## K4 holds: identical output at 64, 96 and 128

`logits --all` (top 5 at every position) over a prompt of ~330 tokens
(three chunks at 128 with a tail, six at 64) and 32 greedy tokens after it:
every build (64, 96, 128, and both pads below) hashes the same as the tree
on all six files, on `746baf2` + picks and again on `1ab28ea`. neon has no
kernel below the panel for short chunks, so the chunk here changes where
the chunk boundaries fall and nothing else.

## K1 and K2 measured: 128 is not a win on the A72, so 64 stays

`746baf2` + picks. Four builds: b64 (the tree), b128 (`pn_k_chunk` returns
128), and a relinked copy of each (b64r, b128r). The pooled column is the
median of both 128 builds' twelve runs against both 64 builds' twelve.

512-token prompt, prefill ms:

| file (widest) | b64 | b128 | b64r (control) | b128r | pooled 128 vs 64 |
|---|---|---|---|---|---|
| qwen3.5-0.8b (3584) | 12866 | +1.63% [+1.20 / +1.48 / +1.10] | -2.13% | +2.40% [+2.37 / +3.03 / +1.84] | **+2.25%** |
| k2-horizon-0.9b (5120) | 20667 | -0.37% [-2.61 / +1.54 / -0.59] | +0.36% | -1.23% [-2.48 / -0.91 / +0.05] | -1.23% |
| minicpm5-2b (6144) | 45664 | +4.73% [+4.67 / +4.37 / +4.36] | -0.14% | +3.00% [+2.63 / +4.58 / +3.39] | **+4.55%** |
| spark-x2.5-1.7b (6656) | 34018 | -3.19% [-3.42 / -0.63 / +0.13] | -5.02% | -4.56% [-4.18 / +0.03 / -2.82] | -0.74% |
| llama-3.2-1b (8192) | 22169 | +0.30% [+1.38 / +2.58 / -1.74] | -2.17% | +0.94% [+0.74 / +3.10 / +0.31] | +1.11% |
| lfm2.5-1.2b (8192) | 19252 | +2.82% [+4.33 / +3.15 / -0.25] | -0.82% | +1.34% [+2.28 / +1.93 / -1.70] | **+2.56%** |

100-token prompt (one chunk at 128, 64 + 36 at 64), prefill ms:

| file | b64 | b128 | b64r (control) | b128r | pooled 128 vs 64 |
|---|---|---|---|---|---|
| qwen3.5-0.8b | 2523 | +0.48% [+0.07 / -0.61 / +0.63] | -1.19% | +0.33% | +0.68% |
| k2-horizon-0.9b | 3729 | +0.09% [-3.12 / +1.33 / +1.26] | +2.15% | -2.58% [-4.00 / -1.15 / -1.78] | -1.68% |
| minicpm5-2b | 8559 | -1.41% [-2.91 / +0.85 / -2.75] | +0.93% | -2.54% [-3.22 / +0.10 / -3.44] | -2.40% |
| spark-x2.5-1.7b | 6349 | -1.30% [+2.52 / -1.86 / -4.10] | +0.22% | -4.39% [-2.15 / -5.61 / -1.52] | -3.36% |
| llama-3.2-1b | 4205 | -0.21% [+0.52 / -1.12 / -0.13] | -0.73% | -2.67% [-3.24 / +0.10 / -3.31] | -0.47% |
| lfm2.5-1.2b | 3773 | -0.56% [-1.74 / -2.13 / -0.27] | -2.12% | -1.34% | -0.01% |

At 512 tokens 128 loses on four files of six (+1.1 to +4.6%, minicpm5-2b's
every pass on both layouts) and ties on the other two inside the 2% layout
effect; at 100 tokens it is level on three and -1.7 to -3.4% on k2,
minicpm5-2b and spark, where the passes disagree in sign on both 128 builds.
Nothing gains at both lengths. **K1 is refuted in its shape** (qwen3.5-0.8b,
the narrowest file, loses where the L2 argument said it gains) and **K2
holds only at the edge of the noise.**

Where the time goes, from a timing build (wall clock around every
`pn_matmul` with T > 1, keyed by shape; not committed), the mean of two runs
of each build in one A B C C B A window a file, ms of a 512-token prefill:

| file | matmuls at the widest cols, 64 -> 128 | narrower matmuls | the rest (norms, attention, conv, delta rule, elementwise) |
|---|---|---|---|
| qwen3.5-0.8b | 1842 -> 1973 (+7.1%) | 8195 -> 7939 (-3.1%) | 2648 -> 3047 (**+15.1%**) |
| k2-horizon-0.9b | 4720 -> 5286 (**+12.0%**) | 12844 -> 11910 (**-7.3%**) | 3181 -> 3243 (+1.9%) |
| minicpm5-2b | 12824 -> 13477 (+5.1%) | 28343 -> 29041 (+2.5%) | 4704 -> 4895 (+4.1%) |
| spark-x2.5-1.7b | 9120 -> 9247 (+1.4%) | 20747 -> 20481 (-1.3%) | 2982 -> 3182 (+6.7%) |
| llama-3.2-1b | 6596 -> 6520 (-1.2%) | 13392 -> 13270 (-0.9%) | 1962 -> 2034 (+3.7%) |
| lfm2.5-1.2b | 5301 -> 5655 (+6.7%) | 12351 -> 12607 (+2.1%) | 1125 -> 1193 (+6.0%) |

So the half of K1 that was about the L2 is right: the wide matmuls, whose
activation block at 128 is 0.57-1.3 MB against a 1 MB L2 shared by all four
cores, lose on five files of six. The narrow matmuls gain from the longer
chunk where their block is small (k2, qwen3.5), which is the Pi 5's pack
amortisation. What K1 did not price is everything that is not a matmul,
which grows on every file, by 15% on qwen3.5-0.8b. The likely reason (not
measured) is the fp32 activation each op hands the next, T x width x 4
bytes: at 64 a 3584-wide one is 0.9 MB and can still be in the 1 MB L2 when
the next op reads it, at 128 it is 1.8 MB and comes back from DRAM, and
qwen3.5's 6144-wide projections are 1.5 and 3 MB. The Pi 5 had a 2 MB L3
behind its L2 for the same buffers.

**K3, 96**, on `1ab28ea`, m64 / m96 / m64r, ms:

| prompt | file | m64 | m96 | m64r (control) |
|---|---|---|---|---|
| 512 | minicpm5-2b | 45911 | -0.84% [-2.78 / +1.32 / -1.24] | -0.21% |
| 512 | llama-3.2-1b | 21579 | **+2.55%** [+1.28 / +3.94 / +2.38] | +0.36% |
| 100 (96 + 4) | minicpm5-2b | 8588 | -2.86% [-1.91 / -0.97 / +0.92] | -0.29% |
| 100 (96 + 4) | llama-3.2-1b | 4192 | +1.84% [+0.92 / -0.56 / +5.97] | +1.17% |

96 loses on llama-3.2-1b at 512 and is otherwise inside the noise. **So 64
stays for every file on the A72**: no line in `widest` is right on this
core, since qwen3.5-0.8b (the narrowest) and lfm2.5-1.2b (the widest) both
lose. `pn_k_chunk` is unchanged but for its comment, and so **the Pi 3 gets
exactly what it got (K5 is moot)**: no split between the A53 and the A72 is
needed for this, and none was built. Were the A53 ever to want 128, it has
half this L2 and no L3 either, so this section is the evidence against it,
not for it.

## S1 measured: a line of pad wins on the 2048-wide files, for a reason S1 did not give

First pass, `746baf2` + picks: b64 (packed at cols), p64 (cols + 64 bytes),
b64r (the relink control), p256 (cols + 256), 512-token prompt, prefill ms:

| file (hidden, widest) | b64 | p64 | b64r (control) | p256 |
|---|---|---|---|---|
| qwen3.5-0.8b (1024, 3584) | 12821 | -0.10% [-0.79 / +0.85 / +2.12] | -0.99% | +0.36% |
| k2-horizon-0.9b (1536, 5120) | 20687 | +0.41% [-0.62 / +0.09 / -1.64] | +0.81% | +0.11% |
| minicpm5-2b (2048, 6144) | 45891 | **-1.66%** [-1.63 / -0.52 / -2.87] | -0.43% | -1.72% |
| spark-x2.5-1.7b (2048, 6656) | 33171 | **-2.32%** [-2.43 / -1.42 / -1.89] | -0.90% | -0.67% |
| llama-3.2-1b (2048, 8192) | 21880 | **-1.90%** [-1.90 / -3.15 / +1.07] | +0.87% | -0.89% |
| lfm2.5-1.2b (2048, 8192) | 18950 | +0.55% [-0.68 / +2.13 / +0.72] | -0.09% | +1.68% |

Final pass, on `1ab28ea`, with the pad relinked too: m64, mp64 (cols + 64),
m64r, mp64r. The last column is the same-layout pair, mp64r against m64r:

| file | m64 | mp64 | m64r (control) | mp64r | mp64r vs m64r | pooled pad vs none |
|---|---|---|---|---|---|---|
| minicpm5-2b | 45801 | -1.36% [-0.75 / -1.31 / -1.76] | -0.02% | -3.74% [-0.72 / -1.26 / -4.92] | -3.72% | **-2.68%** |
| spark-x2.5-1.7b | 32647 | -0.21% [+0.58 / -0.02 / -1.70] | +2.00% | +0.39% | -1.58% | -1.51% |
| llama-3.2-1b | 21827 | **-2.88%** [-2.61 / -1.91 / -3.25] | +1.05% | -1.87% [-2.38 / -1.93 / -2.05] | -2.89% | **-2.73%** |
| lfm2.5-1.2b | 19470 | -2.51% [-2.44 / +0.66 / -2.26] | +0.41% | -0.21% | -0.61% | -1.82% |
| qwen3.5-0.8b | 12721 | +0.53% [-0.16 / +0.88 / +0.58] | -0.47% | +0.29% | +0.76% | +0.71% |
| k2-horizon-0.9b | 20664 | -0.77% [-1.83 / -0.44 / +0.73] | +1.67% | +0.74% | -0.94% | -0.67% |

Decode flat in both passes (inside its two bands). Hashes identical on all
six files (S2), as they have to be.

Across the three windows (these two and the earlier section's -3.1% on the
a1 tree), MiniCPM5-2B reads -1.3 to -3.7% and Llama-3.2-1B -1.9 to -2.9% on
both layouts, every pass but one negative; Spark-X2.5-1.7B -0.2 to -2.3% and
LFM2.5-1.2B +0.6 to -2.5%, the right sign more often than not and inside
the 2% layout effect; Qwen3.5-0.8B and K2-Horizon flat every time. The pad
never read as a loss past the control.

**S1's mechanism is wrong in its detail.** It predicted a gain only on the
8192-wide matmuls, and the timing build (the same A B C C B A windows as
above, prof-b64 against prof-p64) puts it on the 2048-wide ones as well:

| file | matmuls at cols 2048, ms | at the widest cols | prefill |
|---|---|---|---|
| minicpm5-2b | 28343 -> 26467 (**-6.6%**) | 6144: 12824 -> 12634 (-1.5%) | 45871 -> 43763 |
| llama-3.2-1b | 13392 -> 13101 (-2.2%) | 8192: 6596 -> 6407 (-2.9%) | 21950 -> 21460 |
| spark-x2.5-1.7b | 20747 -> 20665 (-0.4%) | 6656: 9120 -> 8943 (-1.9%) | 32848 -> 32582 |
| lfm2.5-1.2b | 12351 -> 12656 (+2.5%) | 8192: 5301 -> 5358 (+1.1%) | 18777 -> 19148 |
| qwen3.5-0.8b | (1024) 8195 -> 8220 | 3584: 1842 -> 1902 | 12685 -> 12779 |
| k2-horizon-0.9b | (1536) 12844 -> 13092 | 5120: 4720 -> 4808 | 20746 -> 21100 |

What S1 left out is that the A72's L1D is physically indexed. Its set is
address bits 6-13, and on this kernel's 4 KB pages bits 12-13 belong to the
page frame, not to the virtual offset S1 reasoned from. At a stride of cols
bytes, the panel's four columns t .. t+3 start at the same page offset in
pairs whenever 2 x cols is a multiple of 4096, which is every width that is
a multiple of 2048 (2048, 6144, 8192), and never at 1024, 1536, 3584 or 5120.
Such a pair shares a set whenever its two frames agree in bits 12-13, which
depends on what the kernel handed out for that buffer, and a two-way set
with both columns and the panel's weights in it cannot hold all three. So
every file whose hidden width is 2048 has its fast and slow runs by page
placement (the unpadded arms above are bimodal: minicpm5-2b 43.9-46.6 s,
llama-3.2-1b 21.1-22.2 s), and a line of pad puts the four columns at four
different page offsets whatever the frames are. That explains which files
gain and which do not; it is the likely mechanism, not a measured one
(no counter was read), and it does not explain why p256 (which separates
them as well) did less on spark and llama in the one window it ran.

**The long-row gap.** The q6_k panel at cols 6656 (Spark's w_down) runs at
2.9 MAC a cycle a core against 3.5-3.6 at cols 2048, and minicpm5-2b's q4_k
w_down (6144) at 2.8 against 3.6 for its gate and up: 20-25% slower. The pad
takes 1.5-2.9% off those matmuls. **So the stride explains at most a tenth of
the long-row gap**, and its cause is still open. Four packed rows of a
6144-8192-wide row are 24-32 KB of int8 plus 3-8 KB of scales, all of the
32 KB L1D, which is where a10 above looked; the k-slice there was measured
on one core, and the gap is in the four-core engine as well.

**Kept: `pn_matmul` packs at cols + 64 bytes.** One line, in core/, for
every backend. The argument for the others, checked against the P1 section
of backend/neon-dp/CLIMB.md (Llama 3.2 on pi5-8gb): P1's loss was the
widest stride folding short columns onto a quarter of the A76 L2's sets;
cols + 64 keeps a chunk's columns contiguous but for one line each (+64/cols
of footprint: 3% at 2048, 6% at 1024, 11% at SmolLM2-135M's 576), so the
fold does not come back. The A76's L1D is 64 KB and four-way and the Pi 5
has four ways for the four panel columns (neon-dp's small-T path holds up to
six), so the pad can only matter there where it helps. The A53's L1D is
four-way as well. That makes it neutral-or-better on the Pi 5 and the Pi 3
by argument; **neither was measured**, and a window on each is owed before
anyone relies on it.

The committed tree, built on the board: `tests/kcheck` 0 failures with
llama-3.2-1b, minicpm5-2b, lfm2.5-1.2b and qwen3.5-0.8b on the command line,
and the hashes above identical to `1ab28ea` on all six files.

## Verdicts

| question | A72 (Pi 400, gcc 14.2) | what changes |
|---|---|---|
| the chunk (K1-K5) | 128 loses +1.1 to +4.6% of a 512-token prefill on four files of six and ties on two; 100 tokens level to -3.4% in passes of both signs; 96 no better | **nothing**: `pn_k_chunk` stays 64 on neon, its comment carries the numbers; the Pi 3 gets what it got, so no A53/A72 split was needed or built |
| the stride (S1-S3) | cols + 64: MiniCPM5-2B -1.3 to -3.7%, Llama-3.2-1B -1.9 to -2.9%, Spark-X2.5 and LFM2.5 the same sign inside the noise, Qwen3.5 and K2-Horizon flat; bit-exact | **`pn_matmul` packs at cols + 64** (`PN_XQ_PAD`), every backend; neutral on the Pi 5 and the Pi 3 by argument, not measured |
| the long-row gap | 20-25% slower panels at cols 6144-8192; the pad takes 1.5-2.9% of it | open |

# 2026-09-24 — the activation pad (cols + 64) on the A53 (`pi3`): checking the A72's argument

Board: `pi3`, Pi 3B+, 4 x Cortex-A53 at 1.4 GHz, 905 MB, heatsink case,
Debian 13, **gcc 14.2**, `performance`, `-c 1024`. The change under test:
`db76925` (on main `1ab28ea` + the comment-only `5c4829c`), `pn_matmul`
packing the int8 activation columns at cols + 64 bytes (`PN_XQ_PAD`), which
the section above measured on the A72 and argued, without measuring, to be
neutral-or-better here. Files: lfm2.5-350m, granite-4.0-350m, smollm2-135m,
minicpm5-1b; none has a hidden width that is a multiple of 2048.

## Hypotheses, written before measuring

| | |
|---|---|
| W1 | **Prefill neutral on all four files**: the pad's effect sits inside the relinked control's spread. The A53's L1D is 32 KB four-way (8 KB a way, set bits 6-12, bit 12 from the frame): two of the panel's four columns meet at one page offset only when 2 x cols is a multiple of 4096, which no width here is, and even then a set would hold two of them and the weights in four ways |
| W2 | **The footprint costs nothing measurable**: +64/cols is +6% at 1024 and +11% at SmolLM2-135M's 576, on a 64-column chunk of 36-64 KB against a 512 KB L2. If anything loses it is smollm2-135m, by under 1% |
| W3 | Decode flat, and `logits`, `logits --all` and greedy text hash the same with and without the pad |

(W1's "none is a multiple of 2048" holds for the hidden widths, 576, 1024,
1024 and 1536, but not for granite-4.0-350m's w_down, whose cols are its
intermediate width, 2048. Noted before its window's numbers were read; the
four-way argument covers it: two columns in a set, and the weights, in four
ways.)

## Windows

Four builds, each built on the board with gcc 14.2: **A** = `5c4829c`
(packed at cols, the code on main), **Ar** = A relinked, **B** = `db76925`
(cols + 64), **Br** = B relinked. The relink is an unused 1120-byte
function (280 NOPs, marked `used`) appended to `core/cli.c`, the one place
where the LTO link puts it ahead of the hot code (on the Pi 5's gcc 12,
`core/util.c` put it after): it moves `mm_worker`, which the panels inline
into, from 0xfaac to 0xff0c; the pad itself moves it by 0x20.

`win.sh` under `nohup` on the board, one window a file: `performance` set,
page cache dropped, the file read once, `get_throttled` and temperature at
both ends, the ARM clock (`vcgencmd measure_clock arm`) sampled every 0.5 s,
one discarded run, then three palindromic passes (A Ar B Br Br B Ar A) of
`pinfer bench --no-warm --draft 0 -c 1024`, 512-token prompt,
`PN_BENCH_TG=16`, each run started below 55 C. Every window read 0x80000 at
both ends (the soft-limit-has-occurred bit, already set before the first
build; the live bits 0x4 and 0x8 never), ran 59-61 C, and the ARM clock
read 1399-1400 MHz at every sample. Medians of six runs an arm, ms;
brackets are the three per-pass ratios; the last column pools both pad
builds' twelve runs against both unpadded builds' twelve.

| prefill, 512 tokens | A | Ar vs A (control) | B vs A | Br vs Ar | pooled pad vs none |
|---|---|---|---|---|---|
| smollm2-135m (576, 1536) | 7268.9 | +0.51% [+0.07 / +3.17 / +1.59] | +0.27% [+0.06 / +0.50 / -0.03] | +0.20% [+0.51 / -2.25 / -0.24] | **+0.18%** |
| lfm2.5-350m (1024, 4608) | 11131.8 | +0.80% [+1.36 / +0.69 / +0.74] | +0.54% [+1.55 / -1.26 / +0.48] | -0.28% [+0.03 / -1.46 / -0.18] | **+0.39%** |
| granite-4.0-350m (1024, 2048) | 15324.7 | -0.43% [-1.57 / -0.57 / +0.59] | -0.05% [-0.45 / +0.32 / -0.54] | +1.03% [+0.51 / +2.76 / -0.52] | **+0.31%** |
| minicpm5-1b (1536, 4608) | 34076.6 | -0.17% [+0.10 / -0.02 / -0.27] | +0.15% [+0.38 / -0.23 / +0.68] | +0.18% [-0.29 / -0.10 / +1.23] | **+0.20%** |

| decode, 16 tokens (control) | A | Ar vs A | B vs A | Br vs Ar | pooled |
|---|---|---|---|---|---|
| smollm2-135m | 1320.0 | +0.11% | -0.24% | -0.38% | -0.25% |
| lfm2.5-350m | 1819.8 | -0.20% | -0.28% | +0.03% | -0.08% |
| granite-4.0-350m | 2708.9 | +3.65% | -0.76% | -4.43% | -0.82% |
| minicpm5-1b | 4694.2 | -2.02% | -2.01% | -0.29% | -0.19% |

Decode is bimodal here as on the A72 (granite-4.0-350m 2680-2690 or
2920-2950 ms, minicpm5-1b 4570-4600 or 4790-4850, in every build), which is
all its big medians are.

**W3 holds.** `logits` (top 5), `logits --all` and 32 greedy tokens with
and without the drafter, `-c 1024`, over a 575-659-token prompt (the first
1800 bytes of README, nine to eleven 64-column chunks): md5 identical
across A, Ar, B and Br on all four files.

**W1 holds, W2 about.** No file's pad reads outside the control: B against
A and Br against Ar run -0.28 to +1.03% on medians, and -2.25 to +2.76% on
single passes, where the control runs -0.43 to +0.80% and -1.57 to +3.17%.
All four pooled columns do lean the same way, +0.18 to +0.39%, and that is
the size W2 gave the footprint; it is not separable from the layout at
three passes a file, and a real +0.3% would take several times this many to
show. **Verdict on this board: neutral within the control**, so by the
brief's rule (neutral-or-better on both boards beyond the control) the pad
stays in core; the Pi 5's windows are in backend/neon-dp/CLIMB.md, "The
activation pad (cols + 64) on pi5c".

# 2026-09-24 — the README's older-board rows re-benched on `1e6ffaf`: Pi 400, Pi 4B, Pi 3

Not a climb: no code changed. README's Pi 400 and Pi 3 rows were
2026-09-18's and predate H8-H10, C1, C2, the A53 reader gate, the spin as a
time and the activation pad (every section above from "the Pi 4B branch"
on). One pass on main `1e6ffaf`, each board building in `~/rebench` with
its own gcc: **`pi4`** (Pi 400, gcc 14.2), **`pi4b`** (Pi 4B, gcc 12.2,
new to the README), **`pi3`** (Pi 3B+, gcc 14.2, `-c 1024`,
`temp_soft_limit=70`, heatsink case). `tests/kcheck` 0 failures on each;
every file md5-identical to the desktop's.

`rb.sh` under `nohup`, one window a file: `performance`, the page cache
dropped, the file read once, `tests/resident` (100% on every file, both
ends), `get_throttled` and temperature at both ends, the ARM clock every
0.5 s, one discarded run, five `pinfer bench --no-warm --draft 0` (512 /
64), medians, peak RSS from `getrusage`. On the Pi 3 each run waited for
55 C. Clocks: 1800 MHz at every sample on both A72s, 1399-1400 on the
A53. `get_throttled` 0x0 throughout on the A72s; 0x80000 on the Pi 3 at
both ends of every window (the sticky soft-limit bit, set before this
pass; the live bits never). Temperatures 38-58 C (A72s), 45-61 C (Pi 3).
Readers as `pn_k_gemv_threads` reports: 2 of 4 on the A72s, 3 of 4 on the
A53 except 2 on the two q8_0 files.

`tests/membw` over `minicpm5-1b.pnf`, 1-4 readers: Pi 400 4.17 / 4.11 /
3.99 / 3.98, Pi 4B 4.22 / 4.20 / 4.06 / 3.99, Pi 3 2.37 / 2.60 / 2.42 /
2.24 GB/s.

Pi 400 against its 2026-09-18 rows (prefill tok/s, decode tok/s, RSS MB);
RSS is one run at `-c 4096`, the speeds at the default `-c 8192`
(SmolLM2-360M: 9.0 and 9.1 tok/s, 555 and 721 MB at the two, so the
context moves RSS and not speed; 555 MB is the old row's figure exactly):

| file | 09-18 | prefill | decode | RSS | pp | tg |
|---|---|---|---|---|---|---|
| lfm2.5-230m | 115.8 / 18.4, 233 | **158.0** (156.7-158.5) | **23.36** (21.80-23.57) | 221 | +36% | +27% |
| lfm2.5-350m | 70.0 / 12.9, 302 | **92.8** (92.6-93.3) | **15.65** (15.54-16.77) | 292 | +33% | +21% |
| smollm2-135m | 144.7 / 18.0, 253 | **165.3** (154.5-166.6) | **22.14** (21.89-22.34) | 245 | +14% | +23% |
| smollm2-360m | 56.4 / 6.7, 555 | **62.9** (62.7-63.5) | **8.97** (8.95-8.97) | 555 | +12% | +34% |
| granite-4.0-350m | 38.9 / 10.1, 430 | **78.3** (78.0-78.8) | **12.44** (11.69-12.52) | 413 | +101% | +23% |
| minicpm5-1b | 26.8 / 5.3, 704 | **32.6** (32.6-33.0) | **6.44** (6.03-6.48) | 677 | +22% | +21% |
| qwen3.5-0.8b | 19.6 / 4.5, 773 | **40.2** (39.3-40.4) | **5.29** (5.16-5.59) | 703 | +105% | +17% |

Pi 4B (no earlier README rows; last two columns against the Pi 400 above):

| file | prefill | decode | RSS | pp vs Pi 400 | tg vs Pi 400 |
|---|---|---|---|---|---|
| lfm2.5-230m | **160.3** (158.1-160.9) | **22.62** (22.46-23.15) | 221 | +1.5% | -3.1% |
| lfm2.5-350m | **94.1** (93.6-94.8) | **15.99** (15.35-16.40) | 292 | +1.4% | +2.2% |
| smollm2-135m | **153.8** (153.0-154.4) | **21.94** (21.65-22.42) | 245 | -7.0% | -0.9% |
| smollm2-360m | **59.1** (58.9-59.5) | **8.92** (8.90-8.95) | 555 | -6.1% | -0.5% |
| granite-4.0-350m | **78.3** (77.3-79.1) | **11.96** (11.91-12.68) | 413 | 0.0% | -3.9% |
| minicpm5-1b | **33.7** (33.1-33.9) | **6.25** (6.22-6.65) | 677 | +3.4% | -3.0% |
| qwen3.5-0.8b | **40.7** (40.0-40.9) | **5.54** (5.48-5.80) | 703 | +1.2% | +4.7% |

The q8_0 prefill is 6-7% lower on the Pi 4B (gcc 12) on both q8_0 files, the
largest and only consistent difference between the two; one window a file
on two boards does not separate the compiler from the board, and it is the
opposite sign to gcc 14's two extra q8_0 spills on the A53 (left-open item
1 above). The decode differences go both ways by up to 4.7%, and
several A72 decode windows have one run 5-8% off the others (the bimodal
decode noted in the A72 sections above), so they are not read as a
compiler effect from one window each.

Pi 3, `-c 1024`, against its 2026-09-18 rows:

| file | 09-18 | prefill | decode | RSS | pp | tg |
|---|---|---|---|---|---|---|
| lfm2.5-230m | 56.0 / 11.6, 195 | **77.2** (73.5-77.3) | **12.13** (11.28-12.21) | 182 | +38% | +5% |
| lfm2.5-350m | 33.0 / 8.5, 265 | **46.5** (46.3-46.6) | **8.83** (8.79-8.85) | 253 | +41% | +4% |
| smollm2-135m | 66.5 / 10.8, 184 | **69.9** (69.7-70.1) | **11.88** (11.83-11.91) | 174 | +5% | +10% |
| smollm2-360m | 27.0 / 4.4, 433 | **28.2** (28.1-28.2) | **4.89** (4.88-4.91) | 430 | +4% | +11% |
| granite-4.0-350m | 20.5 / 5.7, 345 | **33.7** (33.0-33.9) | **5.95** (5.91-5.96) | 325 | +65% | +4% |
| minicpm5-1b | 12.8 / 3.3, 630 | **15.2** (15.2-15.3) | **3.47** (3.42-3.48) | 601 | +19% | +5% |
| qwen3.5-0.8b | 10.4 / 2.8, 735 | **17.2** (17.2-17.2) | **2.94** (2.94-2.95) | 664 | +65% | +5% |

Nothing on any of the three boards read slower than its old row. The Pi 3
rows sit where the A53 verification's A B B A medians put them (LFM2.5-230M
75.7 / 12.18 there, 77.2 / 12.13 here; SmolLM2-135M 68.5 / 11.80 and
69.9 / 11.88), so its left-open item 2 (the README's Pi 3 rows) is closed.
The B/F fit README quotes (Pi 400 B = 3.32 GB/s, F = 3.5 ms; Pi 3 2.10,
10.7) is the 2026-09-18 one at four readers and was not redone: a plain
least-squares line through these seven Pi 400 rows comes out with F < 0,
because they mix three formats and the readers changed.

# 2026-09-24 — the A72's long-row gap under the PMU (Pi 4B, `pi4b`)

Board: **`pi4b`** (192.168.86.208), Pi 4B, 4 x Cortex-A72 r0p3 (MIDR part
0xd08) at 1.8 GHz, Debian 12, kernel 6.12.109+rpt-rpi-v8, **4 KB pages**,
**gcc 12.2**, `performance`. Tree: main `38a1813` plus `tests/pmu` (new) and
`tests/pmu.h`, built in `~/pmuwork`. `kernel.perf_event_paranoid` is 2 (the
OS default), which allows counting one's own threads in user space; nothing
was changed or installed. The A72's PMU has six counters beside the cycle
counter, no stall events and no prefetch event, and no L3 behind its 1 MB
16-way L2, so `L2D_CACHE_REFILL_RD` (0x52) is a read from DRAM.

The question: the prefill panel runs 20-25% slower per MAC on 6144-8192-wide
rows than on 2048-wide ones (the timing build in "Where a prefill goes now":
w_down 2.5-2.9 MAC/cycle a core against 3.6-4.0 for gate and up), on one
core as well as four. Ruled out so far: the panel's L1 footprint by a
k-slice (a10), the activation stride (the pad took 1.5-2.9%), the pack.

What the panel does per four rows (`pn_panel_gemm`, `pn_panel_q6k`): it
packs them into `5 x cols` bytes (four int8 rows plus their fp32 scales,
and mins or the q6_k per-16 scales), then for each four columns streams that
panel once and, beside it, the four columns' int8 activations and their
d and sum: another `5 x cols` bytes, 16 x cols MACs. The L1D is 32 KB,
two-way, LRU, 256 sets of 64 B, physically indexed.

## Hypotheses, written before measuring

| | |
|---|---|
| L1 | **The panel stops fitting in L1 beside the activation streams, and the gap is its refills.** At cols 2048 the panel is 10 KB and a pass's activations 10 KB: 0.6 lines of each per set, which two ways hold. At 4096 it is 1.25 + 1.25 lines a set, so every pass evicts panel lines, and from ~6144 every panel line comes back from L2 every pass. Predict `L1D_CACHE_REFILL_RD` (0x42) per 1024 MACs **about 5 at short rows (the activations) rising to about 10 (activations + panel)** between cols 3072 and 6144, the cycle count per MAC bending at the same widths, `L2D_CACHE_REFILL_RD` flat. If so, a10's null result was its codegen: the k-slice cost the short rows 10-12%, and a 10% gain on the long ones would read as level |
| L2 | **Four cores overflow the shared L2.** The activation block at T = 64 is 1.25 x 64 x cols: 655 KB at 8192, beside four panels streaming through a 1 MB L2. Predict 0x52 per 1024 MACs flat with cols at one reader and rising past ~6144 at four. This cannot be the one-core half of the gap |
| L3 | **The L1 DTLB.** At a stride of cols + 64 the four columns of a pass are on four different 4 KB pages from cols 4096 up, and the panel another 5 x cols / 4096 pages; the A72's L1 DTLB has 32 entries. Predict `L1D_TLB_REFILL_RD` (0x4C) per 1024 MACs rising past cols 4096, but each refill from the 1024-entry main TLB is a few cycles, so under 2% of the time |
| L4 | **None of those, if the counts do not move where the time does.** Then the cost is on the hit path, which these counters cannot see |

Method: `tests/pmu` with a synthetic q4_k and q6_k matrix (the file's bytes
at each width; the same MACs at every point, 1 GMAC a pass), T = 64 as the
engine's chunk, cols 1024 to 12288, at one reader and at four, each point
under both of the A72's event sets; then the real matrices of
`llama-3.2-1b.pnf` and `minicpm5-2b.pnf` by shape.

## The sweep, first pass (19:10-19:13, 38.9 -> 47.7 C, 0x0, 1800 MHz)

`tests/pmu` over a synthetic matrix from `llama-3.2-1b.pnf`'s bytes, T = 64,
1 GMAC a pass at one reader (4 at four), five passes a point after a warm
one. Per 1024 MACs, the reader's own counts (four readers: summed):

| q4_k, one reader | cycles | `L1D_CACHE_REFILL_RD` | `L2D_CACHE_RD` (L1 fills, prefetch included) | `L2D_CACHE_REFILL_RD` (DRAM) | `L1D_TLB_REFILL_RD` |
|---|---|---|---|---|---|
| cols 1024 | 235 | 4.53 | 5.98 | 0.142 | 0.045 |
| 2048 | 240 | 6.28 | 6.25 | 0.143 | 0.054 |
| 4096 | 245 | 7.66 | 8.86 | 0.141 | 0.064 |
| 6144 | 267 | 8.55 | 12.29 | 0.248 | 0.053 |
| 8192 | 321 | 9.23 | 15.82 | 0.832 | 0.055 |
| 10240 | 358 | 9.27 | 20.37 | 1.786 | 0.050 |
| 12288 | 399 | 9.32 | 20.73 | 3.500 | 0.054 |

(`L2D_CACHE_RD` is from the second event set, a second run of the same
points; cycles agree with the first to 1-5%.) q6_k, one reader: cycles 260
at 2048, 268 at 4096, 277 at 6144, **314 at 8192**, 375 at 12288; DRAM
refills 0.206 flat to 5120, 0.49 at 8192, 1.98 at 12288; L1 read refills
4.8 -> 7.8 by 6144 and flat after. q4_k at four readers: cycles 263 (2048),
266 (4096), 314 (6144), **349 (8192)**, 390 (12288); DRAM refills 0.142 to
5120, 0.585 at 8192, 1.15 at 12288; `L2D_CACHE_RD` per core 10.9 at 2048
against 16.2 at 8192.

Instructions per MAC are flat to 0.2% across every width (277-281 per
1024), so the kernel does the same work at every width and every cycle of
the gap is waiting. TLB refills are flat (L3 refuted). Three counts move,
at two different places:

- **L1 demand refills rise from 6.3 to ~9.2 between 2048 and 6144 and stop
  rising there**: the panel falling out of L1 beside the activations, the
  first half of L1, at the widths it predicted. But cycles rise only 11%
  over that range, and keep rising past it where these refills are flat.
- **L1 fills from L2 including the prefetcher's** keep rising, 8.9 at 4096 to
  15.8 at 8192 and 20.7 at 12288, twice the demand refills: past 4096 the
  L1 prefetcher is fetching about as many lines as demand does.
- **DRAM reads**: flat at the weights' own 0.14 per 1024 MACs to 5632, then
  0.25 (6144), 0.83 (8192), 1.8 (10240), 3.5 (12288), at **one reader**,
  where L2 predicted nothing. The chunk's activations, 1.25 x 64 x cols, are
  491 KB at 6144 and 655 KB at 8192: they fall out of a 1 MB L2 well before
  they fill it, which is what a physically indexed L2 does with 4 KB pages
  (16 page colours of 64 KB a way, so a buffer's pages land on the sets
  unevenly) or a non-LRU replacement.

## More hypotheses, before the loop-order runs

| | |
|---|---|
| L5 | **Slice-major order removes both.** Walk the row in slices of 2048 weights, each slice over all of a reader's panels (pack four rows' slice, run all T columns, carry each column's four sums in `out` to the next slice), and a 8192-wide matmul is four 2048-wide ones: the panel slice is 10 KB in L1 beside 10 KB of activations, and the activations a slice needs are 160 KB of L2. Priced with `tests/pmu kslice=2048`, which makes exactly those calls with no kernel change. Predict q4_k at cols 8192: **321 -> ~245 cycles per 1024 MACs at one reader, 349 -> ~265 at four**; L1 refills ~6.3, DRAM reads ~0.15; q6_k 314 -> ~265. Carrying the sums in `out` is bit-exact: the FMA chain into each lane is the same sequence, and a float stored and reloaded is the same float (a10's argument) |
| L6 | **Fewer columns per sweep fixes only the DRAM half.** `tsub=32` (the chunk's 64 columns in two halves, each over all the panels, each panel packed twice) halves the activation block: DRAM reads at 8192 back to ~0.2, L1 refills unchanged, cycles 321 -> ~290 at one reader, and it pays a second pack |
| L7 | **Slices of 1024** do no better than 2048 at 8192 and pay more `out` traffic and packs' loop overhead |

## The loop orders priced (19:20-19:23, 39.4 -> 48.2 C, 0x0, 1800 MHz)

Same tool and matrices, each option a separate run under each event set;
cycles are the mean of the two runs, against the same width's plain order:

| cycles per 1024 MACs | q4_k, 1 reader | q4_k, 4 readers | q6_k, 1 reader | q6_k, 4 readers |
|---|---|---|---|---|
| cols 2048, plain | 246 | 265 | 260 | 273 |
| 2048, `kslice=2048` (the same calls: the run-to-run spread) | -2.3% | +3.1% | -0.2% | +3.0% |
| 4096, plain / `kslice=2048` | 248 / **-2.1%** | 282 / **-7.8%** | 272 / -1.2% | 297 / **-6.2%** |
| 6144, plain / `kslice=2048` | 275 / **-12.7%** | 327 / **-17.9%** | 287 / **-7.8%** | 335 / **-15.1%** |
| 8192, plain / `kslice=2048` | 325 / **-25.9%** | 353 / **-24.4%** | 323 / **-17.7%** | 379 / **-22.7%** |
| 12288, plain / `kslice=2048` | 392 / **-38.3%** | 390 / **-33.5%** | 397 / **-32.1%** | 424 / **-34.8%** |
| 8192, `kslice=1024` | -24.5% | -25.5% | -16.9% | -26.0% |
| 8192, `tsub=32` | -14.4% | -4.0% | -7.1% | -3.2% |

With slices of 2048 every width runs at the 2048-wide rate, 240-268
cycles per 1024 MACs, and the counts go with it: at 8192, four readers, L1
read refills 9.5 -> 6.5, L1 fills from L2 16.6 -> 10.7, DRAM reads 0.54 ->
0.23 (q4_k). **L5 holds**, at the size it predicted, at one reader and at
four. **L6 holds as the partial fix it predicted**: halving the columns
takes the DRAM reads down at one reader (-14% at 8192) and does almost
nothing at four (-3 to -4%), where the cost is the L1 fills. **L7 holds**:
1024 is no better than 2048.

So the long-row gap is two capacity effects the panel order creates, one
per level, and both are the order's, not the kernel's: per four rows the
panel streams the chunk's whole activation block, 1.25 x T x cols bytes,
past a panel of 5 x cols bytes. Past ~4096 the panel and a pass's
activation streams do not fit the two-way 32 KB L1 together (L1 refills
+50%, and the L1 prefetcher fetches as many lines again), and past ~6144
the block does not stay in the 1 MB L2 between one panel and the next
(DRAM reads 1.5-25x the weights' own). Four cores share that L2, so at
four readers the L1 traffic, all of it served by the one L2, is the larger
half. None of it is the stride, the pack or the TLB; a10's k-slice ran the
slices inside each panel, which fixes neither: the whole block is still
walked once per four rows.

**L8 — slice-major prefill in `pn_k_gemm_i8`.** For T > 1 and cols over
2048, walk the row in equal slices of at most 2048 weights (a multiple of
256, so a q4_k/q6_k slice is whole super-blocks), each slice over all of the
reader's panels: pack the four rows' slice, run every column against it, and
start each column's four sums from `out` after the first slice. Bit-exact:
the FMA chain into every lane is the same sequence, and a float stored and
reloaded is the same float; rows of 2048 or fewer take exactly today's path.
Predict from the pricing above and the timing build's shares ("Where a
prefill goes now"): Llama-3.2-1B prefill **-6 to -8%** (w_down, 8192, q6_k,
34% of it), LFM2.5-1.2B (w_down 8192, q4_0) -4 to -8%, MiniCPM5-2B (6144,
28%) **-4 to -5%**, Spark-X2.5-1.7B (6656) -3 to -5%, Qwen3.5-0.8B (3584,
15%) about -1%, decode and every 2048-wide file flat. Hashes identical.

## L8 measured: prefill -3.6 to -7.3% on the wide files, bit-exact

`tests/kcheck` 0 failures on the board with llama-3.2-1b, minicpm5-2b,
lfm2.5-1.2b and qwen3.5-0.8b on the command line (its synthetic cases run
widths 4096, 6144 and 8192 at T up to 64 for every type).

Four builds on the board, gcc 12.2: **A** = main `38a1813` (md5 `3a7a50ba`),
**Ar** = A relinked (an unused, `used` 280-NOP function appended to
`core/cli.c`: `mm_worker` 0x10e90 -> 0x11300), **B** = A + L8 (`6ea00e41`),
**Br** = B relinked. `logits --all` over 70 ids (a 64-column chunk and a
tail) and 48 greedy tokens with the top 5 under each, md5: **identical across
all four builds on all six files** (llama-3.2-1b `51d558fc`, minicpm5-2b
`470cdb8e`, lfm2.5-1.2b `f3e3ce20`, spark-x2.5-1.7b `348a6955`,
qwen3.5-0.8b `73fabcbf`, granite-4.0-350m `bf20f9c0`), so no nll check
applies.

`pal.sh` under `nohup`, one window a file: `performance`, the file read
once, `get_throttled` and temperature at both ends, the ARM clock every
0.5 s (1800 MHz lowest in every window), one discarded run, then
palindromic passes A Ar B Br Br B Ar A of `pinfer bench --no-warm --draft
0`, 512-token prompt, `PN_BENCH_TG=16`, each pass started below 55 C.
19:36-20:33, 0x0 at both ends of every window, 48.7-58.9 C. The
page cache was not dropped (no sysctl was touched); `tests/resident` after
the read said 55-87% of minicpm5-2b, spark and llama were resident, and the
discarded run brings the rest in. (The one run a rebuild on the board
overlapped, 19:47:50-19:48:20, was lfm2.5-1.2b's discarded one.) Medians of
the arm's runs, ms; brackets are the per-pass ratios; pooled is B and Br's
runs against A and Ar's:

| prefill, 512 tokens | A | Ar vs A (control) | B vs A | Br vs Ar | **pooled** |
|---|---|---|---|---|---|
| llama-3.2-1b (w_down 8192, q6_k) | 21553 | -0.26% [+0.15 / -0.75 / +0.55] | -7.96% [-10.12 / -7.45 / -5.48] | -6.88% [-10.32 / -3.94 / -6.65] | **-7.26%** |
| minicpm5-2b (6144) | 44425 | -0.17% [+1.49 / -1.40] | -5.96% [-3.25 / -7.36] | -4.76% [-4.76 / -4.45] | **-5.80%** |
| lfm2.5-1.2b (8192, q4_0) | 19356 | +0.98% [+2.44 / +1.58 / -1.06] | -4.24% [-2.21 / -4.45 / -5.37] | -5.13% [-4.43 / -6.45 / -3.46] | **-4.69%** |
| spark-x2.5-1.7b (6656, q6_k) | 32574 | -0.40% [+0.68 / +0.58] | -3.41% [-4.99 / +0.40] | -3.41% [-4.30 / -3.44] | **-3.62%** |
| qwen3.5-0.8b (3584) | 12760 | +0.30% [+0.50 / +1.75 / -0.08] | -0.64% [-0.24 / +1.40 / -1.21] | -1.01% [-1.75 / +0.78 / -1.08] | -0.81% |
| granite-4.0-350m (2048: one slice) | 6615 | -0.03% | -0.23% | +0.31% | -0.08% |

| decode, 16 tokens (control) | A | Ar vs A | B vs A | Br vs Ar | pooled |
|---|---|---|---|---|---|
| llama-3.2-1b | 3667 | -2.85% | -4.01% | +2.95% | -1.16% |
| minicpm5-2b | 6236 | +0.17% | +1.97% | +0.62% | +1.12% |
| lfm2.5-1.2b | 3114 | -1.97% | -2.57% | -0.34% | -1.50% |
| **spark-x2.5-1.7b** | 5864 | -1.83% | **+6.52%** | **+7.01%** | **+6.86%** |
| qwen3.5-0.8b | 2924 | +0.11% | -0.27% | +0.52% | +0.47% |
| granite-4.0-350m | 1264 | +11.42% | +3.19% | -5.44% | -1.79% |

Prefill lands where L8 put it: -7.3% on Llama-3.2-1B (predicted -6 to -8),
-5.8% on MiniCPM5-2B (-4 to -5), -4.7% on LFM2.5-1.2B (-4 to -8), -3.6% on
Spark-X2.5-1.7B (-3 to -5), -0.8% on Qwen3.5-0.8B (about -1), level on the
2048-wide Granite; the relinked control reads -0.4 to +1.0%, and every pass
of the four wide files is negative on both layouts but two (+0.40 on
spark's second B pass, level against its own A).

Decode, which L8 does not touch, is inside its known two bands on five
files and **not on Spark**: B and Br ran 7 of 8 decode runs in the upper
band (6120-6265 ms) and A and Ar 6 of 8 in the lower (5743-5915). Both
builds with L8 are also the only ones in which `pn_k_gemm_i8` is not
inlined into `mm_worker` by the LTO link (`nm`: an 11.5 KB function in B and
Br, absent in A and Ar), which moves Spark's q6_k decode dot. Qwen3.5-0.8B,
all q6_k too, is level.

**L9 — Spark's decode reading is the two bands, not the change.** At 64
decode tokens after a 64-token prompt (`PN_BENCH_PP=64 PN_BENCH_TG=64`),
three palindromic passes: spark-x2.5-1.7b B against A within the relinked
control's spread, and qwen3.5-0.8b and llama-3.2-1b the same. If spark reads
+3% or worse on both layouts, the de-inlining costs its q6_k decode and the
change needs `pn_k_gemm_i8`'s prefill half moved out of line instead.

## L9 holds: decode level at 64 tokens (20:34-21:00, 49.6 -> 56.4 C, 0x0, 1800 MHz)

Same four builds and protocol, `PN_BENCH_PP=64 PN_BENCH_TG=64`, three passes:

| | decode A (ms) | Ar vs A | B vs A | Br vs Ar | pooled | prefill (64 tokens), pooled |
|---|---|---|---|---|---|---|
| spark-x2.5-1.7b | 23931 | -0.83% [-3.28 / +3.11 / +0.59] | -0.64% [-0.93 / +0.76 / -2.00] | +1.52% [+0.92 / -0.69 / +1.31] | +1.09% | **-4.38%** |
| qwen3.5-0.8b | 11684 | -0.21% | -1.31% | +0.26% | -0.03% | -0.65% |
| llama-3.2-1b | 14470 | -3.09% | +0.10% | +2.68% | +0.25% | **-6.46%** |

Spark's decode with L8 is inside the relinked control's own +-3% at 64
tokens, so its +6.9% at 16 was the two bands; the de-inlined
`pn_k_gemm_i8` costs decode nothing measurable. The 64-token prompt, one
chunk, gains as the 512-token one did.

## Verdicts

| question | answer | what changes |
|---|---|---|
| L1, the panel beside the activations in L1 | right at its widths (read refills 6.3 -> 9.2 per 1024 MACs, 2048 -> 6144, flat after) but only part of the gap | - |
| L2, the activation block in L2 | right, and at **one** reader as well as four: DRAM reads 0.14 -> 0.83 (8192) -> 3.5 (12288) per 1024 MACs | - |
| L3, the DTLB | refuted: flat | - |
| L5-L7, the loop orders priced | slices of 2048 put every width on the 2048 rate (-18 to -26% at 8192); column halves only fix the DRAM half; 1024 no better | - |
| L8, slice-major prefill | prefill -7.3% (Llama-3.2-1B), -5.8% (MiniCPM5-2B), -4.7% (LFM2.5-1.2B), -3.6% (Spark-X2.5-1.7B), -0.8% (Qwen3.5-0.8B), level at 2048; bit-exact on six files | **kept**: `PN_KSLICE` in `pn_k_gemm_i8` |
| L9, decode | level | - |

The long-row gap was the panel's loop order meeting two capacities: each
four rows' panel walks the chunk's whole activation block, so past ~4096
weights a row the panel and its activation streams outgrow the A72's
two-way 32 KB L1 (and its prefetcher fetches as many lines again from the
shared L2, which four cores then queue on), and past ~6144 the block
itself stops surviving in the 1 MB L2 from one panel to the next. It was
invisible to a10 because a10 sliced inside each panel. Instructions per
MAC are the same at every width to 0.2%, which is what says every cycle of
the gap was a wait.

## Left open

- **The A53 runs this code and was not measured.** `backend/neon` is also
  the Pi 3 and Zero 2 W's backend, and L8 applies wherever a row is over
  2048 weights (lfm2.5-350m's and minicpm5-1b's 4608-wide w_down there).
  By the same capacities (a 32 KB four-way L1, a 512 KB L2 shared by four
  cores) it should gain there, possibly more; the in-order core's price for
  the per-slice reload of `out` is unknown. `tests/pmu syn=q4_k T=64 th=4
  gmac=1 cols=4608` with and without `kslice=2048` on `pi3` is a minute's
  run, and the four-build window of this section is the check. It is
  bit-exact, so the question is speed only.
- README's Pi 4B and Pi 400 prefill rows predate L8, and the Pi 400
  (gcc 14.2) was not measured here.
- At four readers the 2048-wide panel itself runs ~10% more cycles per MAC
  than at one (263 against 240 per 1024, q4_k), with `L2D_CACHE_RD` per
  core 10.9 against 6.2: the shared L2 serving four cores' L1 fills is the
  next limit on this core, at every width.

# 2026-09-24 — `PN_KSLICE` on the A53 (`pi3`): the check the section above left open

Board: `pi3` (192.168.86.155), Pi 3B+, 4 x Cortex-A53 (MIDR part 0xd03) at
1.4 GHz, 905 MB, Debian 13, kernel 6.18.39+rpt-rpi-v8, 4 KB pages, **gcc
14.2**, `performance`, `-c 1024`, `temp_soft_limit=70`; `get_throttled`
carries the sticky 0x80000 from before this section, so only the live bits
count. `perf_event_paranoid` 2, nothing changed or installed. Built in
`~/pmuwork` on the board. The A53's L1D is 32 KB four-way, its L2 512 KB
shared by the four cores, no L3; its PMU exposes the same common events
as the A72's (`tests/pmu.h` has no A53 table, so the tool counts cycles and
instructions there, which is what the pricing needs).

The change under test is `469490d` above: prefill rows over 2048 weights
walked in equal slices of at most 2048, each over all of a thread's
panels. What reaches it on this board's files (share of a layer's MACs):
lfm2.5-230m w_down 2560 (23%, two slices of 1280), smollm2-360m w_down 2560
(25%, q8_0), lfm2.5-350m and minicpm5-1b w_down 4608 (26% and 24%, three
of 1536), qwen3.5-0.8b 3584 (18%, two of 1792). smollm2-135m (1536) and
granite-4.0-350m (2048) take one slice: they are the controls.

## Hypotheses, written before measuring

| | |
|---|---|
| A1 | **4608 gains.** A four-row panel of 4608 is 23 KB, beside 23 KB of a pass's activation streams: over the 32 KB L1, as on the A72 at 4096-6144; the chunk's block at T = 64 is 369 KB of a 512 KB L2 four cores share. Predict `tests/pmu kslice=2048` at cols 4608, T = 64, four readers: **-8 to -15% cycles per MAC**, and lfm2.5-350m and minicpm5-1b prefill **-2 to -4%** |
| A2 | **2560 and 3584 are level to a small gain.** 2560: 12.8 + 12.8 KB fits the L1, so slicing buys nothing and pays a second pass's `out` reload and loop overhead; 3584: 18 + 18 KB is just over. Predict lfm2.5-230m and smollm2-360m within the control, qwen3.5-0.8b -0 to -2% |
| A3 | **The A53 is in order, so the slice's cost is exposed**: each extra slice reloads four columns' sums from `out` per panel, and the pack's loop starts over. If the pricing shows the 2048-wide point paying more than 2% at `kslice=1024`, the same cost sits in every slice here and A2's files may lose |
| A4 | Output hashes identical across all four builds on all seven files, as on the A72 |

## The kernel priced, main against `PN_KSLICE` (21:15-21:27)

A first pass used `tests/pmu kslice=2048` on the tree that already had
`PN_KSLICE`, which prices nothing (the kernel slices the "plain" run
itself), and the tool's last slice ran at the full slice width where the
row left less: fixed in `tests/pmu.c` (equal slices, as the kernel cuts
them; the A72 pricing above used only widths the slice divides, so it
stands). What replaces it is the direct question: `tests/pmu` linked
against main's `kernels.c` (**A**) and against `469490d`'s (**B**), a
synthetic matrix of each type, T = 64, 1 GMAC a pass, the two builds
alternating A B B A per point. Cycles per 1024 MACs, B against A:

| A53 (`pi3`), 4 readers | 2048 (one slice) | 2560 (2 x 1280) | 3584 (2 x 1792) | 4608 (3 x 1536) | 6144 (3 x 2048) |
|---|---|---|---|---|---|
| q4_0 | +0.1% | **+5.5%** | +1.5% | -6.0% | **-24.8%** |
| q4_k | +0.4% | **+4.8%** | +2.4% | **-15.3%** | **-40.9%** |
| q6_k | **+3.6%** | **+6.8%** | +4.1% | -3.9% | **-26.3%** |
| q8_0 | -0.4% | +4.5% | +1.7% | -8.8% | **-24.8%** |

(one reader: the same shape, 2560 +3.8 to +6.6%, 4608 -1.6 to -11.3%,
6144 -12 to -21%.) A second pass with q6_k's first-slice panel called with
a literal flag (**B2**) took its one-slice cost from +3.6-4.2% to +1.8-2.3%
at 1024 and 2048, and left the rest as it was.

| A72 (`pi4b`), 4 readers | 2048 | 2560 | 3072 | 3584 | 4096 | 4608 |
|---|---|---|---|---|---|---|
| q4_0 | +6.2% | +2.5% | +2.8% | -3.5% | -9.8% | -5.7% |
| q4_k | -2.6% | +1.9% | +0.7% | -5.9% | -3.1% | -10.6% |
| q6_k | +4.0% | +1.6% | -1.1% | -5.2% | -3.6% | -4.4% |
| **q8_0** | **+6.6%** | **+15.8%** | **+12.8%** | **+9.6%** | **+5.1%** | **+5.1%** |

(one reader: q8_0 **+7.7 to +12.7% at every width**, the rest -5.8 to
+4.8%, 2560 +2.2 to +4.8%.) The A72's single-run spread at four readers is
3-10% in this table (A's own two runs), so only q8_0's column and the signs
at 2560 and 4608 are read from it.

What that says, against A1-A4:

- **A1 holds**: 4608 gains on the A53, and 6144 gains more (a width no Pi 3
  file has today).
- **A2 is refuted at 2560 and 3584**: two slices of rows that fit the L1
  whole cost 2-7% on the A53, and on the A72 2560-3072 are level to +5%.
  The in-order core pays the slice's reload of `out` and the second pack
  loop, which is A3's cost, where there is nothing to buy.
- **A regression the engine windows above did not see: q8_0.** `pn_panel_gemm`
  takes the new start-from-`out` flag as a runtime value; for the q8_0
  instance (the only one with `nib = 0`) gcc 12 on the A72 then compiles a
  panel that is 7-16% slower even where there is one slice. No file in
  those windows had a q8_0 matrix large enough to show it (lfm2.5-1.2b's
  q8_0 is its embedding); smollm2-135m/360m are all q8_0 and were not in
  them. On the A53 (gcc 14.2) q8_0 is level at one slice.

**A5 — slice only rows over 4096, with the flag a literal at every call.**
Every width at or under 4096 then takes main's loop and main's code on
both cores, and every width that gained on both (4608 and up) keeps its
slices; no per-core gate is needed, because the break-even is a width on
both cores (2560-3584 lose or tie on both, 4608 gains on both). The price
is the A72's 3584 (qwen3.5-0.8b's w_down, -0.8% of its prefill in the
engine) and 4096 (no file on these boards). Predict with `tests/pmu`: every
type at 2048, 2560 and 3584 within 1% of A on both cores (q8_0's +7-16% on
the A72 gone), 4608 and 6144 as B. In the engine on the A53: lfm2.5-350m and
minicpm5-1b (4608) **-2 to -4%**, the other five files level; hashes
identical.

## A5 priced, and the codegen under it (21:32-21:51)

Same method, A (main) against each candidate, cycles per 1024 MACs, the
two builds alternating A X X A per point, four readers (one reader in
brackets where it differs):

| candidate | A53: 2048-3584 (one slice) | A53: 4608 / 6144 | A72: 2048-3584 (one slice), q8_0 | A72: 6144 / 8192 |
|---|---|---|---|---|
| **C**: A5 as written (over 4096; literal flags at all six panel calls) | -4.6 to +2.5% | -3 to -24% / -24 to -42% | **+5.2 to +8.5%** | -6 to -18% / -13 to -20% |
| **C2**: C with `pn_panel_gemm` forced inline | q4_0 **+3.2 to +6.4%**, q4_k 3584 +5.5% | as C | -1.9 to +2.0% | as C |
| **D**: C, but the sliced panels in a `noinline` function of their own, the unsliced ones exactly main's code | **-1.9 to +2.1%** (q6_k one reader +2.1 to +3.0%; one A run of 511 makes a -6.7%) | **-6.6 to -13%** (one reader +2.5 to -4.0%) / **-12 to -38%** | **-1.2 to +1.1%** | **-3 to -19%** / **-16 to -29%** |

`nm` says why. Main's `pn_k_gemm_i8` inlines into `mm_worker` with all
three panel types in it. With first-slice and later-slice instances of
each in one function (B, C), gcc 12 on the A72 moves `pn_k_gemm_i8` out of
line and clones some panels out of line as well (`pn_panel_gemm.constprop`),
and the q8_0 panel it gets is 5-16% slower. Forcing the panels inline (C2)
fixes that on gcc 12 and costs q4_0 3-6% on the A53's gcc 14. D keeps the
unsliced path's source exactly main's and puts every later-slice panel in
`pn_gemm_sliced`, which zeroes the panel rows of `out` first and starts
every slice from `out` (a +0.0f loaded is the +0.0f the unsliced panel
starts from, so still bit-exact). D is the only candidate level at every
unsliced width on both cores; the A72's four-reader points at 2048-3584
read -6 to +9% in both directions on single runs here, where A's own two
runs differ by up to 10%, so the engine is the judge of those.

`tests/kcheck` 0 failures with D on both boards (the A72 with
llama-3.2-1b, lfm2.5-1.2b, smollm2-360m and minicpm5-2b on the command
line; the A53 with minicpm5-1b, lfm2.5-350m, smollm2-360m and
qwen3.5-0.8b).

## The engine: D, E, F, G, H on both boards (21:44 on the 24th to 01:47 on the 25th)

Four-build palindromic windows as above (A = main `38a1813`, Ar = A relinked,
X = the candidate, Xr = X relinked), 512-token prompt, `PN_BENCH_TG=16`, the
Pi 3 at `-c 1024`; every window 0x0 (A72) or the sticky 0x80000 with no
live bit (A53) at both ends, 1800 / 1400 MHz at every sample, 50-66 C.
Prefill, X's and Xr's runs pooled against A's and Ar's (the relinked
control, Ar against A, in brackets):

| file (widest) | D | E = D + panel always inlined | H = E, and no sliced path in an A53 build |
|---|---|---|---|
| A72 llama-3.2-1b (8192) | -7.11% (-1.35) | -7.10% (-0.08) | -10.41% (-0.68)* |
| A72 minicpm5-2b (6144) | -6.99% (-1.09) | -5.00% (+1.57) | **-5.44%** (+3.02) |
| A72 lfm2.5-1.2b (8192) | -1.86% (+0.10) | -6.51% (-1.58) | -5.45% (+0.95)* |
| A72 spark-x2.5-1.7b (6656) | -4.79% (+0.44) | -4.52% (-0.50) | |
| A72 **smollm2-360m** (2560, all q8_0) | **+5.79%** (+0.23) | -0.50% (-0.24) | **-0.31%** (-0.18) |
| A72 qwen3.5-0.8b (3584) | -0.42% (-1.22) | -1.93% (-0.61) | |
| A53 minicpm5-1b (4608) | +0.63% (-0.18) | **+1.92%** (-0.34) | **-0.08%** (-0.25) |
| A53 lfm2.5-350m (4608) | -1.53% (+0.30) | +0.71% (-0.11) | +0.09% (+0.38) |
| A53 qwen3.5-0.8b (3584) | +1.12% (-0.48), one pass | +0.57% (-0.41) | +0.01% (-0.04) |
| A53 smollm2-360m (2560) | | +0.29% (-0.33) | |
| A53 lfm2.5-230m (2560) | | -1.44% (+0.44) | |

(* G, which is E with the A53 gated off at run time by MIDR; on the A72 it
runs E's code, and H on the A72 is byte-identical to it but for that
check.) Decode, the control, inside its two bands in every window.

What they say:

- **D's q8_0 regression is real in the engine**: SmolLM2-360M, whose rows
  are never sliced, +5.8% on the A72, from gcc 12 cloning the q8_0 panel
  out of line. E forces the panel inline and it is gone (-0.3 to -0.5%).
- **On the A53, slicing buys nothing in the engine.** The panel pricing
  said 4608 gains 7-13% at four readers; MiniCPM5-1B and LFM2.5-350M, whose
  w_down is 4608 wide, read +0.6% and -1.5% under D and +1.9% and +0.7%
  under E. The pricing's synthetic matrix (~3400 rows a pass) is not the
  engine's w_down (1536 rows, 384 a core), and on this core it was the
  pricing that was wrong. **A1 is refuted in the engine.**
- **And the sliced path costs the A53 by being there.** F (E built with
  `-DPN_KSLICE_OVER=1000000`, so no row is ever sliced; md5 checked distinct
  from E), minicpm5-1b, three passes: F against A **+2.43%** [+2.67 / +2.25 /
  +2.08], E +1.76%, and A relinked against F -2.50%. The unsliced code
  compiled beside the sliced one is 2.4% slower on gcc 14 for the A53, so a
  run-time gate (G) would have kept the loss. The coordinator's suggested
  gate reused `pn_cpu_is_a53`; the measurement says the gate has to be at
  build time instead.
- **H**: the Makefile adds `-DPN_NO_KSLICE` to an A53 build (it asks
  `/proc/cpuinfo` for part 0xd03, because gcc 14 resolves `-mtune=native` to
  nothing on this core), and `pn_gemm_sliced` and its two call sites
  compile out. The A53 is then level on all three files it was measured on
  (-0.08%, +0.09%, +0.01%, every per-pass ratio within 0.9%), and the A72
  keeps E: MiniCPM5-2B -5.4%, SmolLM2-360M level.

Output identity: `logits --all` over 70 ids and 48 greedy tokens with the
top 5 are md5-identical across every build of every candidate on every file
it ran: seven A53 files (granite-4.0-350m, lfm2.5-230m, lfm2.5-350m,
minicpm5-1b, qwen3.5-0.8b, smollm2-135m, smollm2-360m) and six A72 files.
`tests/kcheck` 0 failures with each candidate on both boards. **The
committed source builds byte-identical to the measured H binaries on both
boards** (A72 `65e6a9e9`, A53 `155f0d4c`, gcc 12.2 and 14.2).

## Verdicts

| | A72 (Pi 4B, gcc 12.2) | A53 (Pi 3B+, gcc 14.2) |
|---|---|---|
| rows over 4096 | sliced: prefill -5 to -10% on the four wide files | not sliced (`PN_NO_KSLICE`): level |
| rows of 2560-4096 | not sliced (A5: two slices cost the panel 2-7%) | not sliced |
| q8_0, never sliced | level once the panel is always inlined | level |
| output | bit-identical on six files | bit-identical on seven |

`PN_KSLICE` changes from `469490d` to here: slices only past 4096 (was
2048), `pn_gemm_sliced` out of line with the unsliced path's source as
main's, `pn_panel_gemm` always inlined, and none of it in an A53 build.
The Llama-3.2-1B, MiniCPM5-2B, LFM2.5-1.2B and Spark numbers in `469490d`'s
comment were taken with its 2048 line; every one of those files is over
4096, and E/H re-measured them at -4.5 to -10.4%.

# 2026-10-01 — the A72's decode gap to its memory ceiling (Pi 400 `pi4`, Pi 4B `pi4b`)

Boards: **`pi4`**, Pi 400, 4 x Cortex-A72 at 1.8 GHz, 4 GB, Debian 13,
kernel 6.18.50, 4 KB pages, no THP in the kernel, **gcc 14.2**; **`pi4b`**,
Pi 4B, the same core, Debian 12, kernel 6.12.109, **gcc 12.2**. Both
`performance`, `-march=armv8-a -mtune=native`, built on the board in
`~/hill-a72` from main `0596bde`. Two decode readers of four (C2), a 4 ms
spin (C1), `perf_event_paranoid` 2.

The question: the 2026-09-24 re-bench puts decode tok/s x bytes per token at
3.2-3.4 GB/s on the q4_k/q6_k files against a `membw` of 4.1-4.2, where the
Pi 5 runs at 93-98% of its own. How much of that is the gemv, how much is
everything else in a token (F), and what moves either.

## Hypotheses, written before measuring

Stated after reading the 512 / 64 baseline's raw runs (table below) and
before any instrument or variant ran.

| | |
|---|---|
| G0 | **The split.** A timing build (the T = 1 matmuls wrapped in a clock, each reader's busy time and PMU counts beside it; not committed) says per file how a decode token divides into matmul wall time and the rest. Predict the matmuls are 88-95% of a token on the llama-arch files and ~75% on Qwen3.5-0.8B (its delta state is 37.8 MB a token), and that the gemv itself runs at 3.5-3.8 GB/s, so the kernel's share of the gap is about half of it |
| G1 | **Three readers** on the q4_k/q6_k files. Asked before: a4 (Pi 400, before C1's spin) read Llama-3.2-1B -1.1% and MiniCPM5-2B -2.7% at three against -4.7% and -6.5% at two, and Qwen3.5-0.8B +1.5%; the Pi 4B's R row read LFM2.5-1.2B -1.6% at three against -5.3% at two. The only thing that changed since is the spin (a third reader no longer parks). Predict three is **level to +3% slower than two** on every file again: three streams give up 5% of `membw` (4.24 -> 4.01) and the dot's headroom at two is not what bounds it (H12, H13) |
| G2 | **The two bands are a property of the process, not of the moment**: a run is fast or slow from its first decode token to its last, because what differs is where the kernel put the run's own pages (the int8 activation, its scales and sums, `out`, the readers' stacks) relative to each other in the A72's two-way, physically indexed L1D. A weight line passing through a set shares it with one activation line and that fits; where two of the run's own hot lines already share the set, the third evicts one and it comes back from L2 once a row. Predict the timing build shows (a) per-token times in one band for a whole process, (b) the readers on the same cores in both bands, (c) `L1D_CACHE_REFILL_RD` per 64 B of weights higher in the slow band by an amount that prices the 5-8% (a refill from L2 is ~15 cycles; 7% of ~55 cycles per 64 B is one extra refill per four lines), instructions equal. If (a) fails, the modes are scheduling or DRAM and G2 is wrong |
| G3 | **If G2 holds, placement fixes it**: the per-matmul activation buffers and `out` laid out so that no two of them can share an L1 set whatever the frames (one allocation, the streams at distinct offsets within a page, as S1's pad did for the prefill columns), in `core/`. Predict the slow band disappears: the median moves 0-2% and the worst run of five 5-8%. Needs a Pi 5 check (its L1D is four-way, so by argument neutral) |
| G4 | **The readers' split.** Rows are handed out as two contiguous halves; if one reader's half takes longer the other spins. The timing build's sum of abs(busy0 - busy1) over a token's matmuls is the prize for claiming rows dynamically. Predict it is **under 2% of matmul time** (both halves are the same bytes on the same bus), so no dynamic claim is built |
| G5 | **Software prefetch across the page boundary, at two readers.** H4 (2026-09-18) tried PRFM 128-1024 B ahead in the q4_1 decode dot at four readers on gcc 12 and read nothing. Two things are different now: the readers are two, each asked for 2 GB/s by a q4_k/q6_k dot that supplies 2.2-2.4 (a0), and a super-block's dot is ~150-200 instructions against a 128-entry reorder window, so the window never holds the next line's load. The hardware prefetcher stops at every 4 KB page (frames are not contiguous) and has to see misses in the new page before it runs again; `membw`'s ten-instruction loop has six lines of loads in its window and hides that, the dot cannot. Predict `tests/pmu` on real q4_k matrices at one and two readers shows more cycles per 256 weights from DRAM than the L1-resident 110, and that one PRFM per super-block 4-8 lines ahead takes **3-6%** off q4_k/q6_k gemv time at two readers. If `tests/pmu` shows no gain at any distance, H4's verdict stands at two readers as well |
| G6 | **The dot's mix against the one slot** (a0: SMULL/SMLAL, SADALP, shifts, FMLA, FMUL, SCVTF share one op a cycle). The q4_k super-block spends ~77 of its ~110 cycles on that slot by count: 32 multiplies, 8 SADALP, 4 USHR, 6 UXTL, 6 converts at two cycles, 10 FP multiplies. a8 (epilogue first, magic-number converts, a split accumulator) read nothing in `dotbench`, and H12/H13 (fewer ops) were slower in the engine at two readers. Only asked again if G0 and G5's counters say the gemv is compute-bound at two readers; then priced with `tests/isabench` first |

## The two bands are the bus's arbitration between two cores (20:13-20:25, `pi4` and `pi4b`)

The timing build: `core/forward.c` with each T = 1 matmul's wall time, each
reader's time inside `mm_worker`, and a `tests/pmu.h` counter group per
reader thread around it (user space only); `PN_PROF_PIN=a,b` pins reader 0
and reader 1 to those CPUs. Not committed; it lives in `~/hill-a72-prof` on
both boards. MiniCPM5-1B (q4_k, 570.1 MB a token), `PN_BENCH_PP=64`, 16
decode tokens, eight unpinned processes on `pi4`, events per 64 B of each
reader's half:

| process | decode ms | matmul GB/s | reader 0: busy ms, cycles | reader 1: busy ms, cycles | idle (wall - busy), both readers |
|---|---|---|---|---|---|
| 1 | 2658.6 | 3.48 | 2658.1, 62.73 | 2333.9, 54.45 | 350.1 |
| 2 | 2660.9 | 3.47 | 2660.1, 62.71 | 2339.7, 54.61 | 363.3 |
| 3 | 2660.5 | 3.48 | 2356.7, 54.98 | 2656.5, 62.64 | 330.1 |
| 4 | 2697.6 | 3.44 | 2336.1, 54.52 | 2657.8, 62.70 | 421.1 |
| 5 | 2489.4 | 3.73 | 2466.7, 57.80 | 2465.5, 57.80 | 58.7 |
| 6 | 2490.9 | 3.72 | 2449.7, 57.39 | 2478.6, 57.61 | 70.8 |
| 7 | 2646.8 | 3.49 | 2641.6, 62.30 | 2384.9, 55.69 | 300.3 |
| 8 | 2464.0 | 3.76 | 2442.9, 57.24 | 2453.8, 57.36 | 48.5 |

Every other count is the same in every process and for both readers:
52.333 instructions, 11.955 L1D reads, 0.09-0.19 `L1D_CACHE_REFILL_RD`,
1.003-1.004 `L2D_CACHE_REFILL_RD`, 4.03 `BUS_ACCESS_RD`, 0.000-0.001
`L1D_TLB_REFILL_RD` per 64 B. A band holds for the whole process, token
after token (165.5-166.1 ms over 16 tokens in one process).

**G2 is refuted**: (a) holds and (c) does not. The slow band has the same
L1 refills as the fast one. What differs is that one reader takes 54.5
cycles per line and the other 62.7, for the same instructions and the same
misses, and the matmul waits for the slower one: the split is static, so
the faster reader spins at the barrier for 11-14% of every matmul.

Which reader is the slow one is a function of the two CPUs and nothing
else. Each pair pinned, three tokens of each, reader busy ms per token
(`pi4`, two passes, every token within 1.5 ms of these):

| readers on | busy ms | token ms |
|---|---|---|
| cpu0, cpu2 (either order) | 150 / 150 (once 145 / 145 for two tokens) | 154-156 (149) |
| cpu1, cpu3 (either order) | 150 / 150 | 153-157 |
| cpu0, cpu1 | cpu0 **162**, cpu1 **144** | 165 |
| cpu1, cpu2 | cpu1 **162**, cpu2 **143** | 166 |
| cpu2, cpu3 | cpu2 **161**, cpu3 **145** | 165 |
| cpu3, cpu0 | cpu3 **162**, cpu0 **144** | 165-166 |

and on `pi4b` (kernel 6.12, gcc 12.2): opposite pairs 146 / 146 and a
150 ms token, every adjacent pair 156 for cpu n against 141 for cpu n+1 and
a 159-160 ms token. So of two streaming cores that are neighbours in the
order 0-1-2-3-0, the later one is served first: the cluster's arbitration
for the shared L2 and the bus behind it is a rotating priority, not a fair
one, and two readers land on a neighbouring pair in four placements of six.
That is the slow band, on both boards and both kernels, and it is why
`taskset` to a pair in the Pi 4B section found one mode: a pair is either
fair or not. The two rates add up to nearly the same throughput in both
cases (1/144 + 1/162 against 2/150 ms: 1.3% apart); the unfair pair loses
only because the halves are equal and the readers are not.

**G4 is refuted in the other direction**: the readers' busy times differ by
11-14% of the matmul in two placements of three, and that idle time is the
whole of the band.

## More hypotheses, written before the edit

| | |
|---|---|
| G7 | **Claim the rows at decode instead of halving them** (`core/forward.c`, `mm_worker` at T = 1; the kernel is not the place, it is handed a row range). Each reader still owns a contiguous run of rows and walks it ascending, but takes it a chunk at a time from an atomic cursor, and when its own run is finished it takes chunks from the other readers' cursors. A fair pair then behaves as today plus one atomic add per chunk; an unfair pair ends each matmul together. Predict, MiniCPM5-1B at pp 64: neighbouring cores **165-166 -> 153-156 ms a token (-6 to -7%)**, opposite cores level within 1%, the timing build's idle 300-420 ms per 16 tokens -> under 60; five unpinned runs of a file in one band; output bit-identical (a row's dot does not depend on who computes it). Prefill keeps its static split: it is compute-bound on four cores, and `PN_KSLICE` walks a slice over all of a thread's panels. The neon-dp log's c8 (rows interleaved between threads in 4-64 row chunks, -2 to -15% on the A76) is the reason each reader keeps its own ascending run and only the leftover is shared; a Pi 5 and an A53 check are needed, since this is core |
| G8 | **Or put the two readers on opposite cores.** Pinned to cpu0 and cpu2 the pair is fair on both boards (150 / 150). That is `sched_setaffinity` in a pool that is otherwise portable, a policy about CPU numbers the engine does not own, and wrong the moment something else runs on one of the two. Measured as the bound on what G7 leaves, not built unless G7 ends more than 2% behind it |
| G1b | **Three readers again, after G7**: an unfair arbiter is a reason three could have lost for the wrong reason (one of three finishing late). Re-ask G1 on the G7 build, two against three |

## One more, written before the kernel edit (21:10)

| | |
|---|---|
| G6a | **H12 again, with a referee that can see it.** H12 (the decode dots' int16 products folded with ADDP.8h and one SADDLP per four, instead of one SADALP each and ADDP.4s) and H13 were judged by four to six unpinned engine runs an arm at two readers, and a run is in one of two bands 5-8% apart by which cores its readers landed on (above): those verdicts measured the placement. a1's `dotbench` read the same fold at -4 to -5% of the q4_k and q6_k decode dots L1-resident on gcc 14. Since then `tests/pmu` counts cycles per line per reader and the timing build pins the pair. The counts so far (`tests/pmu`, MiniCPM5-1B's real matrices, cycles per 64 B): q4_k 51.3 from L2, 53.8 one reader from DRAM, 57.8-59.5 at two; q6_k 45.9, 45.8, 55.5-57.2. Two readers sharing a 4.1-4.2 GB/s bus get 54.3-56.2 cycles a line each, so **q6_k is on the bus at two readers and q4_k is 3-6% over it for want of compute**. Predict the fold takes q4_k's dot from ~51 to ~48 cycles a line from L2 (six one-slot ops of ~77 a super-block) and **1-2% off q4_k gemv cycles at two readers**; q6_k's dot 4-5% from L2 and nothing at two readers (already on the bus). Bit-exact (integer sums, the lanes within pn_fold4_s16's +-8191: 7620 for a nibble block, 8128 for a q6_k run). Kept only if the pinned pair's token time moves by more than its 0.5% spread on a q4_k file on both compilers; the A53 (three readers, its dots the limit there) is the board this should matter on most and needs its own check |

## The baseline, main `0596bde` (19:31-20:12, both boards)

`win.sh` under `nohup`, one window a file: governor checked, page cache
dropped, the file read once, `tests/resident` 100% at both ends,
`get_throttled` 0x0 at both ends of every window on both boards, the ARM
clock sampled every 0.5 s (1800.4-1800.5 MHz at every sample), one
discarded run, five `pinfer bench --no-warm --draft 0` (512 / 64). Pi 400
44 -> 65 C, Pi 4B 41 -> 61 C. `tests/membw` over `minicpm5-1b.pnf`, 1-4
readers: Pi 400 4.16 / 4.24 / 4.01 / 4.00 GB/s before the windows (45 C)
and 3.65 / 3.81 / 3.53 / 3.60 after them (64 C, the page cache full of
nine models; 4.00 / 3.97-4.06 / 3.85 / 3.84 at 64-66 C two hours later, so
that low reading is not the temperature alone); Pi 4B 4.18 / 4.11 / 3.99 /
3.91 and 4.16 / 4.24 / 3.99 / 3.92. The floor below is bytes over
4.24 GB/s, the best either board read at two readers.

| Pi 400, gcc 14.2 | MB/token | prefill tok/s | decode ms/token, median (min-max of five) | tok/s | tok/s x MB = GB/s | floor ms | floor / median |
|---|---|---|---|---|---|---|---|
| llama-3.2-1b (q4_k, q6_k) | 836.6 | 24.6 | 224.3 (221.9-238.2) | 4.46 | 3.73 | 197.3 | 88.0% |
| qwen3.5-0.8b (q6_k) | 620.4 | 37.2 | 188.2 (185.1-191.7) | 5.31 | 3.30 | 146.3 | 77.8% |
| minicpm5-1b (q4_k, q6_k) | 570.1 | 32.5 | 162.6 (154.8-166.7) | 6.15 | 3.51 | 134.5 | 82.7% |
| minicpm5-2b (q4_k, q6_k) | 1405.8 | 11.6 | 403.5 (392.3-404.0) | 2.48 | 3.48 | 331.6 | 82.2% |
| k2-horizon-0.9b (q4_k, q6_k) | 608.0 | 24.8 | 176.5 (173.6-183.2) | 5.67 | 3.45 | 143.4 | 81.3% |
| granite-4.0-350m (q6_k) | 289.2 | 72.0 | 88.1 (81.5-90.8) | 11.35 | 3.28 | 68.2 | 77.4% |
| lfm2.5-1.2b (q4_0) | 723.4 | 27.9 | 198.3 (194.0-199.7) | 5.04 | 3.65 | 170.6 | 86.0% |
| lfm2.5-350m (q4_0, q8_0 head) | 231.9 | 93.7 | 66.9 (62.9-67.2) | 14.95 | 3.47 | 54.7 | 81.8% |
| spark-x2.5-1.7b (q6_k) | 1402.6 | 14.8 | 399.2 (371.0-400.3) | 2.50 | 3.51 | 330.8 | 82.9% |

| Pi 4B, gcc 12.2 | MB/token | prefill tok/s | decode ms/token, median (min-max of five) | tok/s | GB/s | floor ms | floor / median |
|---|---|---|---|---|---|---|---|
| llama-3.2-1b | 836.6 | 26.0 | 227.5 (226.0-227.8) | 4.40 | 3.68 | 197.3 | 86.7% |
| qwen3.5-0.8b | 620.4 | 41.2 | 181.6 (173.5-183.0) | 5.51 | 3.42 | 146.3 | 80.6% |
| minicpm5-1b | 570.1 | 33.3 | 160.1 (151.9-160.8) | 6.24 | 3.56 | 134.5 | 84.0% |
| minicpm5-2b | 1405.8 | 12.2 | 385.6 (369.9-389.3) | 2.59 | 3.65 | 331.6 | 86.0% |
| granite-4.0-350m | 289.2 | 78.9 | 84.0 (78.6-84.1) | 11.90 | 3.44 | 68.2 | 81.2% |
| lfm2.5-1.2b | 723.4 | 28.0 | 188.8 (186.8-193.8) | 5.30 | 3.83 | 170.6 | 90.4% |
| lfm2.5-350m | 231.9 | 95.0 | 62.1 (61.2-62.4) | 16.11 | 3.74 | 54.7 | 88.1% |
| spark-x2.5-1.7b | 1402.6 | 16.6 | 378.1 (374.4-380.5) | 2.64 | 3.71 | 330.8 | 87.5% |

Every file has one or two runs of five 5-9% away from the others, in either
direction, which is what the next section explains.

## G0: where a decode token goes (22:56-23:27, both boards)

The timing build with its counters off (`PN_PROF_SET=none`: two clock reads
a reader a matmul and nothing else), 512 / 64, the 63 whole tokens after
the first, the readers pinned to an opposite pair (cpu0, cpu2) and to a
neighbouring one (cpu0, cpu1), the split static as on main. "Matmuls" is
the wall time of the T = 1 `pn_matmul` dispatches, the lm_head included;
"rest" is the token less that: attention over 512-576 cached positions, the
norms, the activation quantiser, the sampler, Qwen3.5's delta state.

| Pi 400, ms per token | floor (MB / 4.24) | matmuls, opposite pair | their GB/s | matmuls, neighbours | their GB/s | rest | rest, share of the token |
|---|---|---|---|---|---|---|---|
| llama-3.2-1b | 197.3 | 213.9 | 3.91 | 228.6 | 3.66 | 8.2 | 3.7% |
| qwen3.5-0.8b | 146.3 | 164.3 | 3.75 | 175.7 | 3.51 | 14.9 | 8.3% |
| minicpm5-1b | 134.5 | 145.1 | 3.93 | 155.7 | 3.66 | 9.9 | 6.4% |
| minicpm5-2b | 331.6 | 357.3 | 3.93 | 378.7 | 3.71 | 17.9 | 4.8% |
| k2-horizon-0.9b | 143.4 | 153.3 | 3.96 | 165.5 | 3.67 | 13.5 | 8.1% |
| granite-4.0-350m | 68.2 | 73.8 | 3.92 | 79.6 | 3.63 | 7.6 | 9.3% |
| lfm2.5-1.2b | 170.6 | 186.3 | 3.88 | 195.1 | 3.71 | 4.3 | 2.3% |
| lfm2.5-350m | 54.7 | 58.3 | 3.98 | 63.1 | 3.67 | 3.2 | 5.3% |
| spark-x2.5-1.7b | 330.8 | 349.0 | 4.01 | 383.1 | 3.66 | 14.0 | 3.8% |

On the Pi 4B the same columns read 3.73-3.98 GB/s on the opposite pair
(matmuls 215.3, 165.3, 145.3, 366.9, 73.2, 189.6, 59.8, 352.3 ms in the
file order above without K2) and 3.50-3.77 on neighbours, rest 8.4, 14.8,
10.1, 18.6, 7.8, 4.5, 3.3, 14.2 ms.

**G0 holds in part.** The matmuls are 91-98% of a token, as predicted, and
91.7% on Qwen3.5-0.8B too (predicted ~75%: its delta state and attention
together are 14.9 ms of 179). The gemv on a fair pair runs at 3.75-4.01
GB/s, 88-95% of a 4.24 `membw`, a little better than the 3.5-3.8 predicted;
on neighbours it runs at 3.51-3.71. So the gap of the table above, 12-23% of
a median token, is in three places: **5-10% of the matmuls is the pair of
cores a run's readers landed on**, 6-13% is the gemv on a fair pair against
`membw`, and 2-9% of the token is the rest (most of it attention over the cache at
position 512: MiniCPM5-1B's rest is 9.9 ms here and 3.3 ms at a 64-token
prompt).

## G5, G1b and the spinners (20:40-21:35)

**G5 (PRFM) is refuted at two readers; H4 stands.** A scratch copy of the
tree (`~/hill-a72-pf` on `pi4b`, gcc 12.2) with one PRFM per line of each
super-block in `pn_dot_q4k` and `pn_dot_q6k`, `PN_PF` bytes ahead of the
block, `tests/pmu` over MiniCPM5-1B's real matrices (145 q4_k, 25 q6_k),
two passes, user cycles per 64 B summed over readers and the wall rate:

| PRFM distance | q4_k, 1 reader | q4_k, 2 readers (cpu0, cpu1) | q6_k, 1 reader | q6_k, 2 readers |
|---|---|---|---|---|
| none | 53.2-53.4, 2.09-2.11 GB/s | 57.8, 3.73-3.74 | 48.9-49.0, 2.33 | 55.5, 3.79-3.81 |
| 256 B | 52.8, 2.09-2.16 | 57.6-57.7, 3.66-3.72 | 47.1-47.3, 2.39-2.41 | 54.9-55.1, 3.70-3.72 |
| 512 B | 52.5-52.6, 2.15-2.17 | 57.5, 3.73-3.74 | 47.8-47.9, 2.37-2.39 | 55.4-55.5, 3.69-3.74 |
| 1024 B | 52.5-52.6, 2.17 | 57.5, 3.73 | 47.9, 2.37-2.39 | 55.3-55.4, 3.69 |
| 2048 B | 52.6-52.7, 2.15-2.16 | 57.5, 3.69-3.74 | 48.0-48.5, 2.38 | 55.4-55.5, 3.70-3.72 |
| 4096 B | 53.0-53.1, 2.15 | 57.6-57.7, 3.76-3.78 | 48.7, 2.34-2.35 | 55.5-55.6, 3.75-3.77 |

The premise was wrong at one reader already: from DRAM a lone reader takes
53.1-53.8 cycles a line of q4_k against 51.3-53.2 from L2, and 45.8-50.6 of
q6_k against 45.9-50.4 (both compilers), so the hardware prefetcher covers
a single stream, page boundaries included, to within 0-5%. PRFM takes
1-3% off the one-reader count and nothing measurable off two readers
(57.8 -> 57.5, 55.5 -> 54.9-55.5 cycles; the wall rate no better at any
distance). What two readers lose is the bus, not a late line.

**G1b: two readers are still the count, with G7 in.** The G7 timing build
(counters on), Pi 400, `PN_GEMV_THREADS` 2 / 3 / 4, pp 64, 12 tokens, three
processes each, decode matmuls GB/s and ms per token:

| readers | MiniCPM5-1B | Llama-3.2-1B |
|---|---|---|
| 2 | 3.65-3.66, 159.0-159.4 | 3.76-3.84, 221.0-225.6 |
| 3 | 3.59-3.60, 161.8-162.5 | 3.65-3.68, 230.5-232.2 |
| 4 | 3.53-3.54, 164.7-165.0 | 3.55, 238.2-238.6 |

G1 as predicted: three is 1.5-4% slower than two and four 3.5-7%, with
every reader busy the whole matmul in each case (idle 9-34 ms of ~1800).

**The idle workers' spin is not the arbitration** (not a hypothesis written
down beforehand; asked because the pool's two idle workers spin on the two
cores between and beside the readers). The timing build with the spin cut
to 0.02 ms, so the idle workers park through every matmul, `pi4b`,
MiniCPM5-1B, pp 64, reader busy ms per token: neighbours 151-158 / 134
parked against 149-150 / 134 spinning, opposite 139-145 / 140 against
142-146 / 138; the token 0-8 ms longer parked (the wakes). The unfairness
is the same with the other two cores asleep.

## G7 measured: claimed rows (20:45-22:10, both boards)

`core/forward.c`: at T = 1 on the int8 path, each reader takes its own
contiguous run of rows 32 KB of weights at a time from an atomic cursor,
then what is left of the other readers' runs. The measured build carried
an environment switch (`PN_MM_CLAIM=0` is main's static split), so both
arms are one binary; the committed source is that build without the
switch.

Bit-exact: `logits --all` over 70 ids and 48 greedy tokens with the top 5,
md5 identical between main's binary and the committed build's on nine
files on the Pi 400 and eight on the Pi 4B (llama-3.2-1b 51d558fc774d /
a922fb4bdc71, qwen3.5-0.8b 73fabcbf5d38 / f22f0fd5ca0b, minicpm5-1b
5ff8ae511375 / 8cd66821de6b, minicpm5-2b 470cdb8ee8b3 / 1749debf8b3b,
k2-horizon-0.9b 10d3c3e303f5 / f2fa5863f0bd, granite-4.0-350m bf20f9c0a58f
/ da40ee2ea4a5, lfm2.5-1.2b f3e3ce204be7 / 80cd5c780ec2, lfm2.5-350m
f33a71fa0ff3 / 7bdc708b875b, spark-x2.5-1.7b 766d2a35cd67 on gcc 14 and
348a6955d4f7 on gcc 12 / dd315ebb9d6f). `tests/kcheck` 0 failures on both
boards with every file on the command line. `make check` on the desktop
(avx2 host build, the tree as committed): PASS, exit 0, `kcheck` 0
failures; the Python half skipped the checkpoints it has no config for, as
on main.

**Pinned first** (the timing build with counters, Pi 400, MiniCPM5-1B, pp
64, ms per token): cpu0 + cpu2 static 156.4, claimed 155.7; cpu0 + cpu1
167.8 -> 159.1 (**-5.2%**); cpu3 + cpu0 166.0 -> 158.9 (**-4.3%**). The
readers' idle time, 203-240 ms per 11 tokens on a neighbouring pair,
falls to 10. The claim size on cpu0 + cpu1, two passes: 4 KB 159.6-160.2,
16 KB 158.8-160.3, **32 KB 158.8-158.9**, 64 KB 159.0-159.3, 128 KB
159.9-160.0, 256 KB 160.3-164.0.

**Unpinned, A B B A x 4**, `win.sh`, pp 64 / tg 64 (decode only moves; the
64-token prefill is the control), A = static, B = claimed, eight runs an
arm, decode ms median (min-max):

| Pi 400, 20:45-21:33, 51 -> 68 C, 0x0, 1800 MHz | A static | B claimed | B / A | prefill B / A |
|---|---|---|---|---|
| minicpm5-1b | 9596.0 (9455.2-10153.0) | 9738.9 (9705.2-9898.5) | **+1.49%** | -0.84% |
| llama-3.2-1b | 14578.9 (14190.0-14972.9) | 14099.9 (13825.7-14243.3) | **-3.29%** | +0.15% |
| qwen3.5-0.8b | 12056.5 (11377.1-12257.6) | 11473.2 (11308.1-11567.7) | **-4.84%** | +0.13% |
| k2-horizon-0.9b | 10950.6 (10144.5-11090.8) | 10399.2 (10165.1-10489.8) | **-5.04%** | -2.31% |
| granite-4.0-350m | 5275.2 (4893.3-5347.0) | 5016.7 (4917.6-5035.1) | **-4.90%** | +0.85% |
| lfm2.5-1.2b | 12303.4 (12102.8-12588.1) | 12370.3 (12144.4-12706.5) | +0.54% | +3.01% |
| lfm2.5-350m | 4126.1 (3858.8-4172.0) | 3980.1 (3894.1-4007.2) | **-3.54%** | -0.30% |
| minicpm5-2b | 24606.8 (23538.0-25016.6) | 24008.2 (23800.4-24705.6) | **-2.43%** | +0.29% |
| spark-x2.5-1.7b | 24542.1 (23239.2-24839.9) | 23392.8 (23195.0-23558.7) | **-4.68%** | +1.86% |

| Pi 4B, 21:33-22:10, 44 -> 61 C, 0x0, 1800 MHz | A static | B claimed | B / A | prefill B / A |
|---|---|---|---|---|
| minicpm5-1b | 9840.2 (9246.0-9889.4) | 9396.5 (9296.6-9494.1) | **-4.51%** | -0.15% |
| llama-3.2-1b | 14208.6 (13582.0-14315.4) | 13649.2 (13460.5-13742.3) | **-3.94%** | -1.91% |
| qwen3.5-0.8b | 11421.0 (10933.4-11702.4) | 10961.3 (10844.4-11466.2) | **-4.03%** | +0.17% |
| granite-4.0-350m | 5125.7 (4693.3-5148.1) | 4849.5 (4756.4-4862.1) | **-5.39%** | -1.23% |
| lfm2.5-1.2b | 11938.4 (11823.5-12178.1) | 11939.3 (11831.5-12071.7) | +0.01% | -0.42% |
| lfm2.5-350m | 3880.8 (3821.9-4086.9) | 3863.8 (3809.7-3904.3) | -0.44% | +0.54% |
| minicpm5-2b | 24658.0 (23088.1-25125.3) | 24187.0 (23125.4-24475.0) | **-1.91%** | +0.34% |
| spark-x2.5-1.7b | 24036.6 (23103.0-25290.1) | 23526.3 (23153.9-23986.3) | **-2.12%** | +1.37% |

The static arm's runs are in two bands (Granite on the Pi 400: 4893-4912
or 5273-5347); the claimed arm's are in two much closer ones (4918-4926 or
5015-5035). A median of eight is then a draw of placements as much as a
measurement: where the static arm drew mostly opposite pairs its median is
a fair pair's, which claimed rows do not beat. The two Pi 400 rows that
read the wrong way are that, shown the next day below.

**Pinned, 512 / 64, both builds** (the timing builds with counters off,
22:56-23:27, the baseline's protocol, one run each, decode ms for 64
tokens):

| Pi 400 | opposite: static -> claimed | neighbours: static -> claimed | claimed, neighbours over opposite |
|---|---|---|---|
| llama-3.2-1b | 14208.8 -> 14049.2 (-1.1%) | 15150.8 -> 14289.3 (**-5.7%**) | +1.7% |
| qwen3.5-0.8b | 11467.7 -> 11334.5 (-1.2%) | 12131.5 -> 11448.8 (**-5.6%**) | +1.0% |
| minicpm5-1b | 9917.1 -> 9865.1 (-0.5%) | 10601.2 -> 10107.5 (**-4.7%**) | +2.5% |
| minicpm5-2b | 24011.3 -> 24138.3 (+0.5%) | 25376.5 -> 24475.1 (**-3.6%**) | +1.4% |
| k2-horizon-0.9b | 10674.1 -> 10676.6 (0.0%) | 11446.1 -> 11003.3 (**-3.9%**) | +3.1% |
| granite-4.0-350m | 5207.3 -> 5189.6 (-0.3%) | 5571.5 -> 5304.8 (**-4.8%**) | +2.2% |
| lfm2.5-1.2b | 12206.7 -> 12162.7 (-0.4%) | 12773.5 -> 12730.7 (-0.3%) | +4.7% |
| lfm2.5-350m | 3937.5 -> 3945.1 (+0.2%) | 4242.1 -> 4061.0 (**-4.3%**) | +2.9% |
| spark-x2.5-1.7b | 23225.7 -> 23362.0 (+0.6%) | 25414.3 -> 23849.0 (**-6.2%**) | +2.1% |

| Pi 4B | opposite: static -> claimed | neighbours: static -> claimed | claimed, neighbours over opposite |
|---|---|---|---|
| llama-3.2-1b | 14307.1 -> 14199.8 (-0.7%) | 14946.2 -> 14468.1 (**-3.2%**) | +1.9% |
| qwen3.5-0.8b | 11522.0 -> 11396.1 (-1.1%) | 12171.8 -> 11446.0 (**-6.0%**) | +0.4% |
| minicpm5-1b | 9943.2 -> 9931.7 (-0.1%) | 10591.9 -> 10265.8 (**-3.1%**) | +3.4% |
| minicpm5-2b | 24658.5 -> 24929.0 (+1.1%) | 25729.0 -> 24757.1 (**-3.8%**) | -0.7% |
| granite-4.0-350m | 5180.7 -> 5255.8 (+1.4%) | 5593.2 -> 5339.8 (**-4.5%**) | +1.6% |
| lfm2.5-1.2b | 12432.7 -> 12503.0 (+0.6%) | 12599.1 -> 12588.1 (-0.1%) | +0.7% |
| lfm2.5-350m | 4036.7 -> 4020.8 (-0.4%) | 4144.4 -> 4060.7 (**-2.0%**) | +1.0% |
| spark-x2.5-1.7b | 23453.3 -> 23536.2 (+0.4%) | 25326.8 -> 23891.8 (**-5.7%**) | +1.5% |

Single runs, so the opposite-pair column's -1.2 to +1.4% is their spread:
level. On neighbours claimed rows take 2-6% off every file but LFM2.5-1.2B
(all q4_0, where the static split's neighbours cost only 1.3-4.6% to begin
with and in these two runs the claim returned none of it; asked again the
next day below).

## The five-run windows again, the committed build (22:00-23:05)

Same protocol and files as the baseline, two to three hours later, the
boards warmer at the start (Pi 400 64 -> 66 C, `membw` 4.00 / 3.97 / 3.85
/ 3.84 before and 4.00 / 4.06 / 3.85 / 3.86 after; Pi 4B 59 -> 61 C, 4.12
/ 3.96 / 3.84 / 3.78 and 4.15 / 4.12 / 3.85 / 3.78), 0x0, 1800 MHz.
Different binaries hours apart: the A B B A tables above are the claim,
this is where the files stand.

| Pi 400 | prefill tok/s | decode ms/token, median (min-max) | decode tok/s | worst run of five, ms/token | GB/s | floor / median |
|---|---|---|---|---|---|---|
| llama-3.2-1b | 24.6 -> 24.6 (0.0%) | 224.3 -> 225.2 (220.8-227.8) | 4.46 -> 4.44 (-0.4%) | 238.2 -> 227.8 (-4.3%) | 3.73 -> 3.71 | 88.0 -> 87.6% |
| qwen3.5-0.8b | 37.2 -> 37.2 (0.0%) | 188.2 -> 180.1 (179.2-180.3) | 5.31 -> 5.55 (+4.5%) | 191.7 -> 180.3 (-5.9%) | 3.30 -> 3.44 | 77.8 -> 81.2% |
| minicpm5-1b | 32.5 -> 32.7 (+0.6%) | 162.6 -> 158.9 (155.6-159.7) | 6.15 -> 6.29 (+2.4%) | 166.7 -> 159.7 (-4.2%) | 3.51 -> 3.59 | 82.7 -> 84.6% |
| minicpm5-2b | 11.6 -> 11.6 (-0.4%) | 403.5 -> 386.2 (383.7-387.3) | 2.48 -> 2.59 (+4.5%) | 404.0 -> 387.3 (-4.1%) | 3.48 -> 3.64 | 82.2 -> 85.8% |
| k2-horizon-0.9b | 24.8 -> 24.7 (-0.4%) | 176.5 -> 172.9 (168.6-173.1) | 5.67 -> 5.78 (+2.1%) | 183.2 -> 173.1 (-5.5%) | 3.45 -> 3.52 | 81.3 -> 82.9% |
| granite-4.0-350m | 72.0 -> 71.6 (-0.6%) | 88.1 -> 82.4 (81.8-83.4) | 11.35 -> 12.14 (+6.9%) | 90.8 -> 83.4 (-8.1%) | 3.28 -> 3.51 | 77.4 -> 82.8% |
| lfm2.5-1.2b | 27.9 -> 28.4 (+1.9%) | 198.3 -> 195.4 (193.3-197.7) | 5.04 -> 5.12 (+1.5%) | 199.7 -> 197.7 (-1.0%) | 3.65 -> 3.70 | 86.0 -> 87.3% |
| lfm2.5-350m | 93.7 -> 94.6 (+1.0%) | 66.9 -> 63.8 (62.1-64.5) | 14.95 -> 15.66 (+4.7%) | 67.2 -> 64.5 (-4.0%) | 3.47 -> 3.63 | 81.8 -> 85.7% |
| spark-x2.5-1.7b | 14.8 -> 14.8 (0.0%) | 399.2 -> 373.0 (369.2-374.7) | 2.50 -> 2.68 (+7.0%) | 400.3 -> 374.7 (-6.4%) | 3.51 -> 3.76 | 82.9 -> 88.7% |

| Pi 4B | prefill tok/s | decode ms/token, median (min-max) | decode tok/s | worst run of five, ms/token | GB/s | floor / median |
|---|---|---|---|---|---|---|
| llama-3.2-1b | 26.0 -> 25.9 (-0.1%) | 227.5 -> 218.7 (216.7-221.9) | 4.40 -> 4.57 (+4.0%) | 227.8 -> 221.9 (-2.6%) | 3.68 -> 3.83 | 86.7 -> 90.2% |
| qwen3.5-0.8b | 41.2 -> 41.3 (+0.4%) | 181.6 -> 173.3 (172.7-173.5) | 5.51 -> 5.77 (+4.8%) | 183.0 -> 173.5 (-5.2%) | 3.42 -> 3.58 | 80.6 -> 84.4% |
| minicpm5-1b | 33.3 -> 34.0 (+1.9%) | 160.1 -> 154.6 (151.3-155.3) | 6.24 -> 6.47 (+3.6%) | 160.8 -> 155.3 (-3.5%) | 3.56 -> 3.69 | 84.0 -> 87.0% |
| minicpm5-2b | 12.2 -> 12.6 (+3.4%) | 385.6 -> 383.9 (376.2-388.0) | 2.59 -> 2.60 (+0.4%) | 389.3 -> 388.0 (-0.3%) | 3.65 -> 3.66 | 86.0 -> 86.4% |
| granite-4.0-350m | 78.9 -> 79.0 (0.0%) | 84.0 -> 80.7 (79.5-81.7) | 11.90 -> 12.39 (+4.1%) | 84.1 -> 81.7 (-2.9%) | 3.44 -> 3.58 | 81.2 -> 84.5% |
| lfm2.5-1.2b | 28.0 -> 28.1 (+0.3%) | 188.8 -> 189.0 (185.8-189.9) | 5.30 -> 5.29 (-0.1%) | 193.8 -> 189.9 (-2.0%) | 3.83 -> 3.83 | 90.4 -> 90.3% |
| lfm2.5-350m | 95.0 -> 95.0 (0.0%) | 62.1 -> 61.5 (61.0-62.6) | 16.11 -> 16.26 (+0.9%) | 62.4 -> 62.6 (+0.3%) | 3.74 -> 3.77 | 88.1 -> 88.9% |
| spark-x2.5-1.7b | 16.6 -> 16.5 (-0.4%) | 378.1 -> 369.0 (354.3-373.7) | 2.64 -> 2.71 (+2.5%) | 380.5 -> 373.7 (-1.8%) | 3.71 -> 3.80 | 87.5 -> 89.7% |

Prefill moved -0.6 to +3.4% with no prefill code changed (the Pi 4B's
MiniCPM5-2B +3.4% and the Pi 400's LFM2.5-1.2B +1.9% are the largest; both
have a 4-7% range within one arm). Llama-3.2-1B on the Pi 400 is level on
medians because the baseline's median run was on a fair pair (three of its
five at 221.9-224.3) and this window's first file ran at 64-65 C where the
baseline's ran at 44-59; its worst run is 4.3% shorter.

## G6a measured: the int16 fold, refereed (21:15-22:30)

`kernels.c` built with the decode dots' products folded as H12 had them
(`pn_mul32_nib` / `pn_mul16` into `pn_fold4_s16` in `pn_dot_q4k`,
`pn_dot_q6k`, `pn_dot_q40`, `pn_dot_q4`) against the file as it is, same
tree otherwise (claimed rows in both). `tests/kcheck` 0 failures on both
boards. `tests/pmu`, two alternations, user cycles per 64 B summed over
readers (L2: a 256-row synthetic matrix of 2048 columns; DRAM:
MiniCPM5-1B's q4_k and q6_k and LFM2.5-1.2B's q4_0 matrices; two readers
on cpu0 + cpu1, static halves):

| | Pi 4B, gcc 12.2: L2 | 1 reader | 2 readers | Pi 400, gcc 14.2: L2 | 1 reader | 2 readers |
|---|---|---|---|---|---|---|
| q4_k | 53.1 -> 48.5 (**-8.7%**) | 53.3 -> 48.8 | 57.80 -> 56.76 (-1.8%) | 51.3 -> 49.6 (-3.3%) | 53.8 -> 52.1 | 59.48 -> 59.20 (-0.5%) |
| q6_k | 49.9 -> 42.9 (**-14.0%**) | 49.7 -> 43.0 | 55.47 -> 54.35 (-2.0%) | 46.2 -> 42.8 (-7.4%) | 46.1 -> 43.2 | 57.09 -> 56.40 (-1.2%) |
| q4_0 | 53.4 -> 48.6 (**-9.0%**) | 54.0 -> 50.1 | 57.34 -> 56.86 (-0.8%) | 45.7 -> 44.6 (-2.4%) | 49.7 -> 49.1 | 58.88 -> 57.83 (-1.8%) |

One reader's wall rate follows the cycles (Pi 4B q4_k 2.13 -> 2.33 GB/s,
q6_k 2.30 -> 2.65, q4_0 2.11 -> 2.28). Two readers' wall rate on the
static neighbouring pair does not: Pi 4B q4_k 3.66 -> 3.61, q6_k 3.78 ->
3.70, q4_0 3.88 -> 3.76 GB/s, lower with the shorter dot although the
readers' summed cycles fell. That is H12's and H13's "fewer instructions,
slower at two readers" reproduced and explained: on a neighbouring pair
with static halves the wall is the disfavoured reader's, and a faster dot
lets the favoured core take more of the bus from it.

The engine, the timing builds with claimed rows and counters off, readers
pinned, pp 64, 24 tokens, A B B A x 2, decode ms median of four an arm:

| | Pi 4B, gcc 12.2: opposite (0,2) | neighbours (0,1) | neighbours (2,3) | Pi 400, gcc 14.2: opposite | neighbours (0,1) |
|---|---|---|---|---|---|
| minicpm5-1b (q4_k), first pass | 3522.4 -> 3428.3 (**-2.7%**) | 3545.6 -> 3519.0 (-0.8%) | | 3514.9 -> 3512.1 (-0.1%) | 3623.8 -> 3624.1 (0.0%) |
| minicpm5-1b, second pass | 3614.2 -> 3534.6 (**-2.2%**) | 3634.9 -> 3620.5 (-0.4%) | 3633.2 -> 3618.0 (-0.4%) | | |
| llama-3.2-1b (q4_k, q6_k) | 5179.6 -> 5070.7 (**-2.1%**) | 5268.2 -> 5247.2 (-0.4%) | 5250.3 -> 5226.7 (-0.5%) | 5169.1 -> 5142.3 (-0.5%) | 5259.2 -> 5264.0 (+0.1%) |
| minicpm5-2b (q4_k, q6_k) | 9010.6 -> 8758.3 (**-2.8%**) | 9192.3 -> 9008.0 (-2.0%) | 9075.9 -> 9006.6 (-0.8%) | | |
| granite-4.0-350m (q6_k) | 1768.9 -> 1761.1 (-0.4%) | 1805.6 -> 1808.9 (+0.2%) | | 1832.9 -> 1831.2 (-0.1%) | 1868.7 -> 1868.0 (0.0%) |
| lfm2.5-1.2b (q4_0) | 4461.3 -> 4474.2 (+0.3%) | 4477.4 -> 4450.8 (-0.6%) | | 4555.2 -> 4485.0 (-1.5%) | 4572.7 -> 4562.1 (-0.2%) |

An arm's four runs span 0.2-2.5% (the Pi 400's LFM2.5-1.2B opposite pair
5.7%, which is all its -1.5% is). **Not kept.** G6a's prediction holds for
the kernel (q4_k -3 to -9% from L2, q6_k -7 to -14%) and for q6_k and q4_0
in the engine (nothing: on the bus at two readers), and for q4_k on gcc 12
on an opposite pair, -2.1 to -2.8% in four windows. It fails the rule it
was given: on gcc 14.2 the engine does not move (gcc 14 already emits
SADDLP for the zero-seeded SADALPs, so there is less to take), and on gcc
12 a neighbouring pair, four placements of six, reads -0.4 to -0.8% inside
its spread in six windows of seven on the q4_k files (MiniCPM5-2B on cpu0 +
cpu1 read -2.0%). The fold is worth what it does to q4_k
on a fair pair with gcc 12 and no more on this core today.

# 2026-10-02 — claimed rows: the two rows that read the wrong way, and the verdicts (Pi 400 `pi4`)

Board and tree as the section above; the timing build with the
environment switch (`PN_MM_CLAIM=0` is the static split), counters off
unless said, 02:04-02:16, 46.7 -> 65.2 C, 0x0, 1800 MHz.

## Hypothesis, written before the runs

| | |
|---|---|
| G7b | **MiniCPM5-1B's +1.49% and LFM2.5-1.2B's +0.54% in the Pi 400's A B B A window are the draw of placements, not a cost of the claim.** A run's readers sit on an opposite pair in two placements of six; a median of eight unpinned runs compares whatever each arm drew. In that window MiniCPM5-1B's static arm had five runs of eight at 9455-9727 ms (a fair pair's band) and its claimed arm all eight at 9705-9899. Predict, recording the pair each run's readers sat on: on an opposite pair static and claimed within 1% of each other; on neighbours claimed **3-5% under static on MiniCPM5-1B** and 0-3% under on LFM2.5-1.2B (whose pinned 512 / 64 pair read -0.3%); and the claimed neighbours' band for MiniCPM5-1B at the 9705-9899 the window's claimed arm sat in. If claimed reads over static within a placement, the claim costs something and G7 is not kept as it is |

## Measured: each unpinned run with its readers' cores

`unpin.sh`: page cache dropped, the file read once, one discarded run, six
quads of A B B A (A static, B claimed), pp 64 / tg 64, readers not pinned;
each run prints its decode ms and the CPU pair its two readers were on for
most of its 64 tokens (`sched_getcpu` at each matmul). Runs that changed
pair part-way are marked with the tokens spent on the pair named.

| MiniCPM5-1B, decode ms | opposite pair (0-2, 1-3) | neighbours |
|---|---|---|
| A static | 9426.5, 9471.8, 9733.7 (49 of 64) | 10089.5, 10096.2, 10104.1, 10108.7, 10129.0, 10145.4, 10176.6, 10258.5, 9576.7 (39 of 64) |
| B claimed | 9359.2, 9363.8, 9431.0, 9476.0, 9579.1, 9528.5 (48), 9768.7 (35) | 9648.5, 9648.8, 9759.9, 9766.4, 9791.3 (41) |
| median | 9471.8 -> 9476.0 (**0.0%**) | 10108.7 -> 9759.9 (**-3.5%**) |

| LFM2.5-1.2B, decode ms | opposite pair | neighbours |
|---|---|---|
| A static | 12022.8, 12048.7, 12049.6, 12078.5, 12114.8, 12306.1, 12515.4 (57) | 12529.3, 12661.8, 12392.7 (54), 12540.8 (55), 12572.5 (49) |
| B claimed | 12099.3, 12141.8, 12100.2 (56) | 12070.0, 12219.1, 12253.8, 12254.9, 12284.3, 12508.2, 12590.2, 12343.8 (53), 12645.7 (36) |
| median | 12078.5 -> 12100.2 (+0.2%) | 12540.8 -> 12284.3 (**-2.0%**) |

By arm, as the 10-01 window counted them: MiniCPM5-1B 10100.2 -> 9613.8,
**-4.8%** (twelve runs each; the static arm drew three opposite pairs of
twelve this time and the claimed arm seven); LFM2.5-1.2B 12349.4 ->
12254.4, -0.8% (seven of twelve and three of twelve).

**G7b holds.** Within a placement the claim never reads over the static
split: level on opposite pairs (0.0%, +0.2%), -3.5% and -2.0% on
neighbours. MiniCPM5-1B's claimed neighbours sit at 9648-9791 here; the
10-01 window's claimed arm was 9705-9899, all eight on neighbours by that
band, against a static arm with five of eight on a fair pair's 9455-9727:
its +1.49% was a fair pair against claimed neighbours, which is the +3.0%
between this table's 9476 and 9760. LFM2.5-1.2B is the same at a smaller
size: its static neighbours cost 3.8% here, the claim returns 2.0 of it,
and an arm's median moves by which pairs it drew (+0.5% on 10-01, -0.8%
today).

LFM2.5-1.2B with the counters on, readers on cpu0 + cpu1, pp 64, 12
tokens: static 191.5 ms a token (q4_0 matrices 3.76 GB/s, the q8_0 head
4.10), claimed 186.0 (3.90 and 4.11), claimed 256 KB at a time 193.3;
`BUS_ACCESS_RD` 4.025, 4.024 and 4.025 per 64 B, so the claim does not make
the two cores fetch a line twice. Llama-3.2-1B the same way: 229.2 ->
215.4 ms (-6.0%), 4.025 both. The pinned 512 / 64 pair of 10-01 that read
-0.3% on this file was one run an arm at 67 C; -2.9% here and -2.0%
unpinned are what it does on neighbours.

## Verdicts

| | prediction | measured | verdict |
|---|---|---|---|
| G0, the split | matmuls 88-95% of a token, gemv 3.5-3.8 GB/s | matmuls 91-98%; gemv 3.75-4.01 GB/s on an opposite pair, 3.51-3.71 on neighbours; rest 2-9% of the token | the gap is the pair first, the gemv against `membw` second, the rest third |
| G1, G1b, three readers | level to +3% slower than two | +1.5 to +4% (four: +3.5 to +7%), every reader busy throughout | refuted again; two stays |
| G2, the bands are the run's own pages in a two-way L1 | L1 refills higher in the slow band | the same in both bands; one reader 54.5 cycles a line, the other 62.7 | **refuted**: the bands are which two cores read |
| G3, placement of the activation buffers | - | not built (G2) | - |
| G4, the readers' split is worth under 2% | under 2% of matmul time | 11-14% of every matmul idle on a neighbouring pair | **refuted, the other way** |
| G5, PRFM across the page boundary | 3-6% off q4_k/q6_k gemv at two readers | -1 to -3% of one reader's cycles, 0 to -1% of two readers', wall no better | **refuted**; H4 stands |
| G6, G6a, the dot's mix / the int16 fold | q4_k -1 to -2% of gemv cycles at two readers | kernel -3 to -14% from L2; engine: q4_k -2.1 to -2.8% on gcc 12 on an opposite pair, -0.4 to -0.8% on neighbours, 0 on gcc 14; q6_k and q4_0 0 | **not kept** (fails on gcc 14 and on four placements of six); H12's and H13's "slower" explained |
| **G7, claimed rows at decode** | neighbours -6 to -7%, opposite level, one band | neighbours -2 to -6%, opposite level (-1.2 to +1.4% single runs, 0.0 / +0.2% medians), bands 5-8% apart become 2-3%; A B B A medians -1.9 to -5.4% on seven files of nine (Pi 400) and six of eight (Pi 4B), the others level or the draw of placements (G7b); bit-exact | **kept** (`core/forward.c`) |
| G7b, the two wrong-way rows | placement | level within a placement, -3.5 / -2.0% on neighbours | holds |
| G8, opposite cores for the two readers | bound on what G7 leaves | claimed neighbours 0.4-3.4% over an opposite pair on both boards (one pair of 17 at -0.7%, one at +4.7%) | **not built**; open, below |
| the idle workers' spin | (not written beforehand) | the unfairness is the same with them parked | not the cause |

## Where the files stand, and what is left

After G7 a median decode token on these two boards is at 81-90% of bytes
over a 4.24 GB/s `membw` (the tables above; 77-90% before), and a run of
five no longer has a run 5-9% off. What remains, per token: the gemv on a
fair pair reads 3.75-4.01 GB/s (88-95% of 4.24), a neighbouring pair with
claimed rows about 2% under that, and 2-9% of the token is not a matmul.

Left open:

1. **The pair of cores (G8).** Four placements of six put the readers on
   neighbours, and with claimed rows those run 0.4-3.4% behind an opposite
   pair (a median near 2%). Getting it means the pool placing its two
   decode readers two cores apart on this cluster: `sched_setaffinity` in
   `core/pool.c`, Linux only, a statement about CPU numbers that is true of
   the BCM2711's four A72s and unmeasured anywhere else, and wrong when
   another process holds one of the two. Measured, not built; the numbers
   are the "claimed, neighbours over opposite" columns above.
2. **The int16 fold in the decode dots (G6a)** is bit-exact, 3-14% of the
   dot from L2, and worth 2-3% of a q4_k file's decode on gcc 12 only where
   the readers are on a fair pair. If item 1 is built it should be asked
   again on gcc 12. **The A53** (three readers, where the dot and not the
   bus is the limit) is the core it was always most likely to pay on, and
   it has not been measured there with a referee that pins the readers.
3. **The A53 and the Pi 5 have not run G7.** It is `core/` code, so it
   reaches every backend. On the A53 the question is whether its decode
   bands (Granite 4.0-350m 2680-2690 or 2920-2950 ms in the pad's windows
   above) are the same arbitration at three readers, in which case claimed
   rows should close them; on the Pi 5, whether the claim is level, since
   its decode is already at 93-98% of its `membw`. `tests/kcheck` and the
   output hashes are the same question on both: bit-exact by construction.
4. **Qwen3.5's delta state and decode attention still split statically**
   between the same two readers (`delta_split`, `attn_worker`): 14.9 ms of
   a 179 ms Qwen3.5-0.8B token is not a matmul, and whatever part of it is
   the 37.8 MB of state would get the same 5-10% on neighbours. Under 1%
   of a token; not built.
5. **q4_k is 3-6% over the bus at two readers for want of compute** (57.8-
   59.5 cycles a line where q6_k, on the bus, takes 55.5-57.2), and the
   fair-pair gemv is 5-12% under `membw`'s loop, which has nothing to
   compute. PRFM does not close it (G5); a faster dot closes a little of it
   on gcc 12 (G6a).
6. `tests/membw` itself read 3.81 to 4.24 GB/s at two readers on the Pi 400
   across this section (4.24 cold with the file alone in the page cache,
   3.97-4.06 at 64-66 C, 3.81 once with the cache full), so a "share of the
   ceiling" is good to about 5% unless the ceiling is read in the same
   minute.
7. README's Pi 400 and Pi 4B decode rows are 2026-09-24's and were not
   rewritten here; the five-run tables above are the same protocol.

The committed source builds byte-identical to the binaries the five-run
windows and the pinned 512 / 64 pairs measured (`pinfer` md5 da8f700777b0
on the Pi 400's gcc 14.2, 848bf0692d9d on the Pi 4B's gcc 12.2);
`tests/kcheck` 0 failures with that build on both boards, every file on
the command line.

# 2026-10-02 — the claim size becomes a backend's answer (`pi4b`; the Pi 5 side is in backend/neon-dp/CLIMB.md)

The Pi 5 check of `acf2792` (the commit above) read Llama-3.2-1B's decode
-4% there. The A76 feeds every pair of cores evenly, and 32 KB claims cost
its q6_k decode path a per-call pass (backend/neon-dp/CLIMB.md,
2026-10-02). The claim size is now `pn_k_claim_bytes()` in
`backend/kernels.h`: 32768 here, 0 (a static split) on neon-dp, ref and
avx2. `core/forward.c` keeps one path: one cursor per thread, where a
static split is a step of the whole run. That path now carries prefill too,
at one atomic per thread per matmul.

On this backend the claim is unchanged, so the question is whether the
restructured code runs as `acf2792`'s did. Checked on `pi4b` (gcc 12.2),
02:49-04:08, 41 -> 59 C, 0x0, 1800 MHz:

- `kcheck` 0 failures; `logits --all` over 70 ids and 48 greedy tokens
  with the top five md5-identical across main, `acf2792` and the final tree
  on eight files.
- The final source builds byte-identical to the binary measured here
  (`pinfer` md5 077f1ff81abd).
- The Pi 400 ran the same hash and pinned checks on the final code, 02:49-03:10: identical hashes on nine files, `kcheck` 0 failures, and pinned A B B A against `acf2792` of -1.1 to +0.6% on five files and two placements. It was then handed to another agent, so its prefill check was stopped after one file (Llama-3.2-1B 21578 -> 21085 ms, -2.3%, with `acf2792`'s four runs at 20894-22878).

Decode, timing builds, readers pinned, pp 64 / 24 tokens, A B B A x 2,
medians of four, `acf2792` -> the final tree, and the final tree against
itself relinked (an unused 280-NOP function appended to `core/cli.c`):

| Pi 4B | opposite (0,2), first pass | neighbours (0,1), first pass | opposite, second | neighbours, second | final vs relinked, opposite / neighbours |
|---|---|---|---|---|---|
| llama-3.2-1b | +0.12% | -0.49% | +1.35% | -1.18% | +0.22% / -0.46% |
| minicpm5-1b | +0.35% | -0.03% | -0.19% | +1.42% | +1.29% / -0.37% |
| granite-4.0-350m | +0.94% | +0.86% | +0.36% | -0.71% | +0.06% / +0.19% |
| lfm2.5-350m | +0.39% | +0.26% | | | |
| spark-x2.5-1.7b | 0.00% | -0.25% | | | |

The first pass's Granite +0.9% did not reproduce (+0.4% and -0.7%), and the
same code relinked moves -0.5 to +1.3%. **Decode is as `acf2792`'s within
layout.**

Prefill, 512-token prompt, `acf2792` (A) against the final tree (B), A B B A
x 2 through `win.sh`, medians of four:

| Pi 4B | A | B | B / A |
|---|---|---|---|
| llama-3.2-1b | 19741.6 (19107.0-20411.7) | 19456.6 (19221.5-19751.8) | -1.44% |
| minicpm5-2b | 42058.6 (40696.5-42155.3) | 41483.3 (40680.4-42310.3) | -1.37% |
| qwen3.5-0.8b | 12480.1 (12347.3-12570.7) | 12438.9 (12375.7-12618.6) | -0.33% |

Prefill is level or slightly better, inside the A arm's own 2-7% range. The
cursor is free at prefill.

## The claim on the A53 (`pi3`): hypotheses, written before measuring

Board: `pi3`, Pi 3B+, 4 x Cortex-A53 at 1.4 GHz, 905 MB, gcc 14.2,
`-DPN_NO_KSLICE` from the Makefile, `temp_soft_limit=70`, `-c 1024`, three
decode readers of four except on q8_0 files (two). Until now
`pn_k_claim_bytes` returned 32 KB here by inheritance from the A72.

| | |
|---|---|
| A1 | **The A53 shows no unequal pair.** The A72's bands came from its cluster's arbitration for the shared L2 and the bus between two streaming neighbours. On the A53 the readers are not bus-limited: at three readers its q6_k and q4_k dots are the limit (a core supplies 1.5-1.9x its four-reader share and less than its two-reader share, the A53 isabench table above), and a core that is computing does not queue on the bus. Predict: readers pinned to each placement, per-reader busy times within 2% of each other, so the claim has nothing to even out. If one reader is consistently slower on some placements, A1 is wrong and the claim may pay here too |
| A2 | **What the claim costs is per call, and this file's T = 1 path has none**: `pn_k_gemm_i8` at T = 1 goes straight to the row loop on every type (no activation pass, unlike neon-dp's q6_k). A claim adds one atomic and one call per 32 KB, against 20-40 ms of rows. Predict: main against `2c97c44`, decode level within the relinked-control spread (0.8% in the A53 sections above) on a q6_k, a q4_k, a q4_0 and a q8_0 file; prefill level (the cursor is one atomic per thread per matmul) |
| A3 | **Bands on the A53 would be something else.** The pad's A53 windows saw decode bimodal on Granite (2680-2690 or 2920-2950 ms) and MiniCPM5-1B. If A1 holds, those bands are not reader placement, and the claim will not remove them. Recorded rather than chased: it is a question for a later window |

Verdict rule: if A2 holds (level or better on all four files), the A53 keeps
32 KB and the comment says so with these numbers. If the claim loses beyond
the spread on any file, `pn_k_claim_bytes` returns 0 on an A53, read once
through `pn_cpu_is_a53()` as `pn_k_gemv_threads` already does.

## The claim on the A53 measured (04:24-05:16)

`~/hill-a53` on the board, every binary built there with gcc 14.2 and
`-DPN_NO_KSLICE`. Main `0596bde` (md5 155f0d4c5735, the same binary as
"`PN_KSLICE` on the A53" above), main relinked (an unused 280-NOP function
appended to `core/cli.c`, 1481a46096f8) and the branch tip `2c97c44`
(65444d87e8dc). Throughout: `performance` governor, 1400 MHz at every
0.5 s sample, `get_throttled` 0x80000 at both ends (the sticky bit from
before these sections, no live bit).

**A1 holds: no placement makes one reader slower.** The timing build,
readers pinned to each set of cores, pp 64, 10 decode tokens, `-c 1024`,
below 55 C before each run. Reader busy ms per token, for the static split
and for a 32 KB claim:

| file (readers) | placements | static: readers | static: token | claimed: readers | claimed: token |
|---|---|---|---|---|---|
| minicpm5-1b (3) | 0,1,2 / 1,2,3 / 2,3,0 / 3,0,1 | 243-251, no reader consistently last | 258-263 (one token of 28 at 338) | 248-254, equal within 1 ms | 257-264 |
| granite-4.0-350m (3) | the same | 127-135, the last one changing token to token | **151-153** (two tokens of 0,1,2 excluded: 201 and 167) | 134-138, equal within 1 ms | **145-148** |
| smollm2-135m (q8_0, 2) | 0,1 / 1,2 / 2,3 / 3,0 / 0,2 / 1,3 | 58-60 / 58-60 on every pair | 66-68 | 58-61 | 65-68 |

None of the A72's 144-against-162 split shows up here. Granite still gains
3.5% of its token from the claim. Its readers trade places from matmul to
matmul, and a claim lets the early one finish the late one's rows.

**A2 holds: level or better on all four files.** Main (M), the tip (G),
main relinked (Mr), palindromic M G Mr Mr G M twice per file after one
discarded run, `bench -c 1024 --no-warm --draft 0` (512 / 64), each run
started below 55 C, page cache dropped and the file read once,
`tests/resident` 100% at both ends. Medians of four, ms:

| file (type, readers) | decode M | G | Mr (control) | G / M | Mr / M | prefill G / M | prefill Mr / M |
|---|---|---|---|---|---|---|---|
| minicpm5-1b (q4_k, 3) | 18575.8 | 18508.1 | 18639.0 | -0.36% | +0.34% | +0.40% | +0.45% |
| granite-4.0-350m (q6_k, 3) | 10794.0 | 10669.4 | 10792.6 | **-1.15%** | -0.01% | -1.08% | +0.02% |
| lfm2.5-350m (q4_0, 3) | 7288.7 | 7299.4 | 7322.7 | +0.15% | +0.47% | -1.07% | -0.12% |
| smollm2-135m (q8_0, 2) | 5525.8 | 5380.8 | 5402.0 | -2.62% | -2.24% | +0.28% | +0.23% |

All four of Granite's G runs (10506.8-10758.3) are under all four of
main's (10779.2-11039.1), with the control at 0.0%. SmolLM2's decode is
bimodal in every arm (5368-5419 or 5646-5688 ms; main drew two slow runs,
G one, Mr none), so its -2.6% is the bands. The relinked control reads
-2.2% on it. `kcheck` 0 failures on each file. `logits --all` over 70 ids
and 48 greedy tokens with the top five md5-identical, main against the tip,
on all four (minicpm5-1b 5ff8ae511375 / 8cd66821de6b, granite-4.0-350m
bf20f9c0a58f / da40ee2ea4a5, lfm2.5-350m f33a71fa0ff3 / 7bdc708b875b,
smollm2-135m 70516aa215e9 / bf22526484d2).

**A3 holds as far as asked.** SmolLM2's two decode bands, 5% apart, are on
the A53 too, and the pinned probe shows both its readers equal on every
pair. On this core the bands are not reader placement, and the claim does
not remove them. Not chased here.

**Verdict: the A53 keeps the 32 KB claim**, level or better on every file
measured. No A53 gate in `pn_k_claim_bytes`, and the comment there carries
these numbers.

---

# 2026-10-02 — the length-from-agreement drafting rule on the A72 (Pi 400, `pi4`)

The rule in `core/generate.c` at 3ff431d (chunk = how far back the match
agrees, rounded down to a power of two, cap 15; a bare 2-3 id match is a
one-token probe) was chosen from Pi 5 cost curves (backend/neon-dp/CLIMB.md,
2026-10-01): a verify chunk of two at 1.16-1.20 decode steps, sixteen at
3.0-3.8. Those cheap chunks of two come from `PN_KDOT_T` in neon-dp, which
this backend does not have: here every K-quant and q4_0 chunk of T > 1 takes
the prefill panel (`pn_k_gemm_i8`; there is no `gemm_small` either). This
section checks the rule on the A72, where nothing of it was measured.

Board: `pi4` (Pi 400, Cortex-A72 1.8 GHz, 4 GB, gcc 14.2, `performance`).
Trees: `~/val-draft/main` (0596bde plus `tests/draftbench.c` and
`tests/draftwork/` copied in, its verify counter printed as -1) and
`~/val-draft/branch` (3ff431d).

## Hypotheses, written before measuring

From README's Pi 400 rows (a 64-column prefill panel at 0.13-0.20 of a
decode step a column: MiniCPM5-1B 30.7 ms a column against a 156 ms step)
and the panel's Pi 5 curve at 0596bde (T = 2 at 1.56-1.67, T = 4 at 1.75-1.83):

| # | hypothesis |
|---|---|
| A1 | Cost curve: on the A72 a verify chunk of two costs 1.3-1.6 decode steps on all three types (panel, four threads against decode's two readers), four 1.7-2.0, eight 2.3-2.9, sixteen 3.5-4.5. The one-token probe is then a 0.3-0.6 step bet on a 0.49 chance of one token, so about break-even on prose |
| A2 | `summary` and `qa` (little to copy): the branch is level with `--draft 0` within spread or up to 3% below it, and at or above main, whose wrong chunk of four costs 0.7-1.0 of a step |
| A3 | Overall (the `all` row) the branch beats main by 3-10% on each of llama-3.2-1b, minicpm5-1b and lfm2.5-350m, carried by `edit`, `quote`, `table` and `extract.json`, where long chunks verify |
| A4 | `tests/draftsim.py` with the A72's own tables: if T = 2 is above ~1.45 steps the best rule drops the bare bigram probe (probe only from three ids, or no draft below four); the cap of 15 stays, because the curve's slope past 8 is no steeper than the Pi 5's |
| A5 | Correctness: `kcheck` 0 failures, `snapcheck` passes, and greedy and fixed-seed answers of an f32 file identical with drafting on and off; the branch's `kernels.c` change is neon-dp only, so nothing in this backend's arithmetic moves |

## The cost curve (04:09-04:49, 51.6 -> 70.1 C, `throttled=0x0` at every stamp, 1800 MHz)

`tests/chunkbench <file> 12` on the branch, two passes over the four files
(`verify` column, ms, mean of the passes with both in brackets at the ends;
the multiple is over the mean of that file's four T = 1 cells, plain and
verify in both passes, because those alone moved 7% between passes on
Qwen3.5-0.8B and Llama-3.2-1B: the decode readers' core placement):

| T | MiniCPM5-1B (q4_k/q6_k) | Qwen3.5-0.8B (q6_k) | Llama-3.2-1B (q4_k, q6_k head) | LFM2.5-350M (q4_0) |
|---|---|---|---|---|
| 1 (step) | 150.5 | 182.6 | 225.9 | 64.4 |
| 2 | 203 (194-211) **1.35** | 205 (201-210) **1.13** | 291 (289-293) **1.29** | 78 (77-79) **1.22** |
| 3 | 227 1.51 | 223 1.22 | 329 1.46 | 87 1.34 |
| 4 | 251 1.67 | 247 1.36 | 343 1.52 | 94 1.45 |
| 5 | 290 1.93 | 289 1.58 | 398 1.76 | 105 1.62 |
| 6 | 334 2.22 | 332 1.82 | 457 2.02 | 117 1.81 |
| 7 | 378 2.51 | 372 2.04 | 517 2.29 | 133 2.07 |
| 8 | 396 2.63 | 386 2.11 | 534 2.36 | 137 2.13 |
| 9 | 439 2.92 | 429 2.35 | 598 2.65 | 155 2.41 |
| 10 | 488 3.24 | 467 2.56 | 664 2.94 | 167 2.60 |
| 12 | 549 3.65 | 528 2.89 | 750 3.32 | 187 2.90 |
| 14 | 647 4.30 | 623 3.41 | 888 3.93 | 219 3.41 |
| 16 | 719 (710-729) **4.78** | 668 (660-676) **3.66** | 977 (968-986) **4.32** | 238 (234-243) **3.70** |

**A1 half holds.** The short end is cheaper than predicted: a chunk of two
is 1.13-1.35 steps, about what neon-dp reaches only with `PN_KDOT_T`,
because here a decode step reads with two of the four cores
(`pn_k_gemv_threads`) and a chunk runs on all four, so the panel's work
lands on cores the step leaves idle. The long end is dearer than the Pi 5's
(sixteen at 3.7-4.8 against 3.0-3.8): past eight a column costs 0.19-0.27 of
a step with no SDOT, and `verify` minus `plain` (the per-position lm_head)
is 0.5-0.8 of a step at sixteen. So a probe is a 0.13-0.35 bet, and a chunk
of sixteen needs about four accepted tokens before it pays.

## The workload (04:49-10:51, 59.9 -> 66.7 C, `throttled=0x0` and 1800 MHz at every stamp)

`tests/draftbench MODEL -r 5` over `tests/draftwork/*.txt` (one discarded
run, medians of five), six windows a file in the order main, branch,
`--draft 0`, `--draft 0`, branch, main; each cell is the mean of its two
windows (the windows in brackets). main is 0596bde (a fixed draft of three),
branch is 3ff431d (the rule, cap 15); `--draft 0` is the branch with drafting
off. On MiniCPM5-1B and Llama-3.2-1B main and the branch generate the
**same ids on all eight prompts**, so every cell between them is the same
text; on LFM2.5-350M six of eight answers differ between the two (int8
near-ties in the panel), so only `edit` and `quote` compare like with like
there. Decode tok/s:

**MiniCPM5-1B**

| prompt | `--draft 0` | main, three | branch, the rule | branch / main | branch / `-k 0` | main acc/drafted | branch acc/drafted in chunks |
|---|---|---|---|---|---|---|---|
| code | 6.44 (6.68 / 6.19) | 6.41 (6.47 / 6.35) | 6.45 (6.38 / 6.52) | +0.6% | +0.2% | 21/93 | 18/48 in 34 |
| edit | 6.35 (6.58 / 6.12) | 10.53 (10.81 / 10.24) | 10.76 (10.64 / 10.88) | +2.2% | +69% | 95/120 | 111/156 in 24 |
| extract.json | 6.40 (6.16 / 6.64) | 7.59 (7.76 / 7.43) | 7.64 (7.53 / 7.75) | +0.6% | +19% | 47/111 | 47/79 in 37 |
| qa | 6.20 (6.21 / 6.19) | 6.17 (6.18 / 6.16) | 6.15 (6.13 / 6.17) | -0.3% | -0.8% (other answer) | 2/18 | 1/9 in 7 |
| quote | 6.08 (6.09 / 6.07) | 8.98 (9.24 / 8.71) | 8.43 (8.44 / 8.43) | **-6.0%** | +39% (other answer) | 82/125 | 78/123 in 45 |
| reason.think | 6.22 (6.23 / 6.22) | 8.25 (8.31 / 8.20) | 9.02 (8.94 / 9.09) | **+9.2%** | +45% (other answer) | 62/86 | 72/93 in 19 |
| summary | 6.04 (6.05 / 6.04) | 6.47 (6.53 / 6.42) | 6.45 (6.36 / 6.53) | -0.5% | +6.6% | 11/39 | 9/23 in 15 |
| table | 6.35 (6.10 / 6.60) | 7.20 (7.32 / 7.07) | 6.73 (6.63 / 6.84) | **-6.4%** | +6.1% (other answer) | 45/144 | 34/101 in 59 |
| **all** | **6.28** (6.29 / 6.26) | **7.76** (7.88 / 7.64) | **7.75** (7.68 / 7.83) | **-0.1%** | +23.6% | | |

**Llama-3.2-1B**

| prompt | `--draft 0` | main, three | branch, the rule | branch / main | branch / `-k 0` | main acc/drafted | branch acc/drafted in chunks |
|---|---|---|---|---|---|---|---|
| code | 4.33 (4.37 / 4.29) | 4.64 (4.67 / 4.62) | 4.55 (4.56 / 4.54) | -2.0% | +5.1% | 27/81 | 22/48 in 32 |
| edit | 4.40 (4.55 / 4.26) | 6.79 (6.94 / 6.63) | 7.22 (7.14 / 7.31) | **+6.5%** | +64% | 92/129 | 108/151 in 27 |
| extract.json | 4.24 (4.24 / 4.24) | 5.27 (5.46 / 5.08) | 5.36 (5.44 / 5.27) | +1.6% | +26% | 51/132 | 50/89 in 45 |
| qa | 4.38 (4.29 / 4.46) | 4.30 (4.31 / 4.29) | 4.34 (4.35 / 4.33) | +0.9% | -0.8% (other answer) | 6/33 | 6/13 in 11 |
| quote | 4.37 (4.21 / 4.53) | 5.36 (5.52 / 5.20) | 5.28 (5.18 / 5.37) | -1.6% | +21% (other answer) | 24/54 | 23/39 in 19 |
| reason.think | 4.32 (4.36 / 4.28) | 4.75 (4.83 / 4.68) | 4.67 (4.59 / 4.74) | -1.9% | +8.0% (other answer) | 29/90 | 24/49 in 35 |
| summary | 4.21 (4.21 / 4.20) | 4.42 (4.52 / 4.32) | 4.45 (4.45 / 4.44) | +0.6% | +5.7% | 15/69 | 14/34 in 24 |
| table | 4.39 (4.23 / 4.55) | 4.84 (4.98 / 4.69) | 4.95 (4.90 / 4.99) | +2.3% | +12.6% (other answer) | 39/122 | 42/79 in 39 |
| **all** | **4.33** (4.32 / 4.35) | **4.97** (5.07 / 4.88) | **5.01** (4.99 / 5.03) | **+0.7%** | +15.6% | | |

**LFM2.5-350M (q4_0, lfm2: restores a snapshot on a reject)**

| prompt | `--draft 0` | main, three | branch, the rule | branch / main | branch / `-k 0` | main acc/drafted | branch acc/drafted in chunks | main, branch same ids? |
|---|---|---|---|---|---|---|---|---|
| code | 15.25 (15.39 / 15.12) | 17.34 (17.64 / 17.05) | 17.27 (17.39 / 17.16) | -0.4% | +13% | 28/73 | 33/55 in 33 | no (137 / 176 tokens) |
| edit | 15.13 (15.13 / 15.13) | 31.29 (30.68 / 31.90) | 33.71 (33.76 / 33.66) | **+7.7%** | +123% | 101/123 | 121/145 in 23 | yes |
| extract.json | 15.90 (15.54 / 16.26) | 16.08 (15.88 / 16.28) | 17.02 (17.14 / 16.90) | +5.8% | +7.0% | 17/62 | 18/36 in 22 | no (105 / 106) |
| qa | 15.94 (16.39 / 15.49) | 15.98 (16.11 / 15.85) | 15.38 (15.28 / 15.48) | -3.8% | -3.5% | 8/23 | 5/18 in 12 | no (112 / 118; `-k 0` 68) |
| quote | 15.35 (15.84 / 14.86) | 17.20 (16.90 / 17.51) | 15.86 (15.53 / 16.19) | **-7.8%** | +3.3% | 11/32 | 8/20 in 14 | yes |
| reason.think | 15.31 (15.33 / 15.29) | 16.88 (16.78 / 16.98) | 16.02 (16.20 / 15.85) | -5.1% | +4.7% | 35/97 | 20/53 in 39 | no |
| summary | 15.59 (15.03 / 16.14) | 15.72 (15.79 / 15.66) | 15.12 (15.20 / 15.04) | -3.8% | -3.0% | 12/45 | 6/17 in 13 | no (97 / 75; `-k 0` 95) |
| table | 15.23 (15.30 / 15.17) | 14.33 (14.21 / 14.45) | 14.80 (14.67 / 14.94) | +3.3% | -2.8% | 11/89 | 12/47 in 41 | no |
| **all** | **15.39** (15.38 / 15.39) | **17.51** (17.46 / 17.56) | **17.45** (17.47 / 17.42) | **-0.4%** | +13.4% | | | |

Reading it:

- **A3 is refuted: on the A72 the rule is level with three-always**, -0.1%,
  +0.7% and -0.4% over all eight answers, each inside its window-to-window
  spread (Llama's two main windows alone are 5.07 and 4.88). On the Pi 5 the
  same comparison read +7.6% / +9.3% on the K-quant files and +0.6% on
  LFM2.5-1.2B. Both are well clear of `--draft 0` (+13 to +24%).
- **It moves the gain between prompts rather than adding to it.** On the
  same ids it wins `edit` by 2-8% and MiniCPM5's `reason.think` by 9%, and
  loses MiniCPM5's `quote` by 6.0% and `table` by 6.4% and LFM's `quote` by
  7.8%, each beyond the spread of its two windows (MiniCPM5 `quote`: main
  9.24 / 8.71, the rule 8.44 / 8.43). On MiniCPM5's `table` it runs 59
  chunks where three-always ran 47 and accepts 34 tokens to 45: the table's
  cells repeat in runs of three to six ids after a bare bigram match, which a
  probe of one takes a token at a time and a draft of three takes whole, and
  on this board the chunk of four that three-always pays for is only 1.5-1.7
  steps. LFM's `quote` lost 7.6% on the Pi 5 too (backend/neon-dp/CLIMB.md,
  2026-10-01), so that one is the snapshot path, not this core.
- **A2 holds**: `summary` and `qa`, where little repeats, are level with
  main on the two files whose answers are the same text (-0.5% to +0.9%) and
  at or above `--draft 0` wherever the answer is the same ids (the -0.8% and
  the LFM -3.0 / -3.5% cells are different answers of different lengths).
  The probe is cheap enough here not to cost prose.

## The simulator with the A72's tables

`tests/draftsim.py` now carries the four curves above (`--cost a72-<file>`).
Speed-up over `--draft 0`; the first six columns are the forty desktop
streams of backend/neon-dp/CLIMB.md (2026-10-01) priced on the A72 table
nearest their type (lfm2 and qwen35 with `--snap 15`), the last three are
this board's own `--draft 0` answers (`--dump`, window 3):

| policy | MiniCPM5-1B | Llama-3.2-1B | Granite-4.0-1B | Spark-X2.5-1.7B | LFM2.5-1.2B (snap) | Qwen3.5-2B (snap) | A72 MiniCPM5-1B | A72 Llama-3.2-1B | A72 LFM2.5-350M (snap) |
|---|---|---|---|---|---|---|---|---|---|
| three, always (0596bde) | 1.248 | 1.150 | 1.208 | 1.230 | 1.117 | 1.167 | 1.23 | 1.19 | 1.112 |
| **the rule, cap 15 (3ff431d)** | **1.255** | **1.162** | **1.222** | **1.282** | **1.147** | **1.245** | **1.23** | **1.20** | **1.151** |
| the rule, cap 7 | 1.256 | 1.166 | 1.224 | 1.276 | 1.150 | 1.243 | 1.23 | 1.20 | 1.150 |
| the rule, cap 3 | 1.241 | 1.159 | 1.211 | 1.251 | 1.142 | 1.226 | | | 1.138 |
| probe only from a trigram | 1.232 | 1.124 | 1.187 | 1.283 | 1.126 | 1.216 | | | 1.142 |
| no probe (draft from four ids) | 1.222 | 1.127 | 1.178 | 1.255 | 1.126 | 1.200 | | | 1.139 |
| three from three ids, else the rule | | | | | | | 1.23 | 1.20 | |
| at least three, growing to 7 / 15 | | | | | | | 1.23 | 1.20 | |
| best of a 4-threshold grid | 1.267 | 1.168 | 1.224 | 1.284 | 1.152 | 1.249 | | | 1.151 |

(The two-decimal cells are draftsim's own output.)

**A4 is refuted.** The probe stays: dropping it costs 1-4% on every
rewindable class, because a chunk of two is as cheap here as on any board.
The cap does not matter: 7 and 15 are within 0.6% everywhere. No threshold
table in the grid beats the rule by more than 1.0% on any class, and on this
board's own MiniCPM5 and Llama answers every policy tried, three-always
included, lands on the same 1.23x and 1.20x: the rule's `quote` and `table`
losses (simulated 1.39 -> 1.34 and 1.14 -> 1.06 on MiniCPM5) and its `edit`
and `reason` gains cancel, as they do on the board. Simulated against
measured, the rule over `--draft 0`: MiniCPM5 1.23 / 1.24, Llama 1.20 /
1.16, LFM 1.151 / 1.134. No length rule recovers `quote` and `table` without
giving back `edit`, so there is no backend-chosen cap or probe threshold to
add through `backend/kernels.h`.

## Correctness on neon (03:59-11:38, `throttled=0x0`)

- `tests/kcheck`: 0 failures without a file and with llama-3.2-1b,
  minicpm5-1b, lfm2.5-350m and qwen3.5-0.8b.
- `tests/snapcheck`: 0 failures on lfm2.5-350m and qwen3.5-0.8b ("snapshot
  only" for the rewind by position, as they should), spark-x2.5-1.7b and
  minicpm5-1b (rewind by position into a fed run that diverged a whole
  chunk: 20 tokens and every logit identical).
- fp32 exactness, two f32 conversions made on the desktop for this
  (`pinfer-tools convert --type f32 --lmhead f32 --embed f32` of
  SmolLM2-135M-Instruct and LFM2.5-230M; `~/val-draft/f32` on the board,
  not in `models/`): `tests/draftbench -k 0` against the default, the eight
  prompts, (prompt, tokens out, id hash) compared:

| file | greedy | `--temp 0.7 --seed 7` | `--temp 0.7 --seed 11` | drafted / accepted in chunks (greedy) |
|---|---|---|---|---|
| SmolLM2-135M f32 (llama, rewinds by position) | 8/8 identical | 8/8 | 8/8 | 494 / 253 in 246 |
| LFM2.5-230M f32 (lfm2, snapshot) | 8/8 identical | 8/8 | 8/8 | 450 / 249 in 217 |

  The greedy draft counts are the Pi 5's to the token (backend/neon-dp/
  CLIMB.md, "Exactness in fp32"). **A5 holds.**

## Verdicts

| # | | verdict |
|---|---|---|
| A1 | chunk costs on the A72 | **half**: a chunk of two is 1.13-1.35 steps (cheaper than predicted: decode leaves two of four cores idle), sixteen 3.7-4.8 (dearer than the Pi 5) |
| A2 | prose costs nothing | **holds**: `summary` / `qa` level with main (-0.5 to +0.9%) and with `--draft 0` on the same ids |
| A3 | the rule beats three-always by 3-10% | **refuted**: level, -0.1 / +0.7 / -0.4%; it wins `edit` 2-8% and loses `quote` / `table` 6-8% on the same ids |
| A4 | a different rule or cap for the A72 | **refuted**: the simulator finds nothing more than 1% better; cap 7 and 15 tie; the probe earns its place |
| A5 | exactness | **holds** |

The branch is safe to merge for the A72: nothing in it is slower over the
workload than 0596bde, prose is not taxed, every answer is exact, and the
copy-shaped prompt (`edit`) is faster. It does not repeat the Pi 5's
+8% here, and no change to the rule or cap would, by the simulator: on this
core a chunk of four is cheap enough that three-always was already about as
good as a length rule gets on this key. What could move it is the cost of
long chunks (0.19-0.27 of a step a column past eight, with the
per-position lm_head half a step of it at sixteen), not the policy.

# 2026-10-02 — the two-stage output head on the A72 (Pi 4B, `pi4b`)

`core/head.c` and `pn_k_sketch` are described in backend/neon-dp/CLIMB.md
(2026-10-01 and 2026-10-02): a 2-bit sketch of the head scores every row,
the exact dot runs on the best vocab/16, and two guards send a token back to
the full head (a 12-logit gap, and a tail-weight check for nucleus
samplers). Everything there was set on a Pi 5. Board: `pi4b`, Pi 4B 4 GB,
Cortex-A72 at 1.8 GHz, gcc 12.2, USB SSD, performance governor; tree
`93625f4`. `kcheck` with the sketch cases: 0 failures on this backend (the
SDOT-less kernel, int16 sums of four products, at both extremes of
code x activation).

## Hypotheses, written before measuring

- **A1.** The neon kernel keeps the sketch pass bandwidth-bound at two
  readers. Its inner loop is 4 VMULL + 4 VMLAL + 2 VPADAL plus the unpack, about
  twice neon-dp's instruction count per 64 weights, and the A72 has half the
  A76's issue width; this may be the one place the A72 runs out of core
  before bus.
- **A2.** The scattered exact rows cost relatively more here than on the
  A76: a q6_k row is 13 lines, every one a demand miss, and the A72's
  prefetcher and memory latency are both worse. If so, a smaller shortlist
  (vocab/32) could pay where it did not on the Pi 5; the guard's firing rate
  is the price.
- **A3.** Decode gains in the same order as on pi5c, in proportion to the
  head share, smaller in absolute terms if A1 or A2 hold.
- Protocol: decode on this board runs in two bands 5-9% apart (the K-section
  above), so every comparison is the same binary, `PN_HEAD=exact` against
  the default, in A B B A rounds, and both bands are reported where they show.

## The stages on the A72 (04:30-05:10, 40-57 C, 0x0)

A profiling copy of the tree (stage timers, not committed), Qwen3.5-0.8B,
ms a token over 64 greedy tokens. `tests/membw` on this file: 4.16 / 4.19 /
3.99 / 3.94 GB/s at one to four readers.

| readers for the sketch pass | sketch pass (73.4 MB) | cutoff + list | exact rows (15957, 13.4 MB) |
|---|---|---|---|
| 2 (the decode gemv's) | 23.1 (3.18 GB/s, 76% of membw) | 0.74-0.81 | 6.3-6.8 (2.1 GB/s) |
| 3 | 19.9-20.0 (3.68 GB/s, 88%) | 0.72-0.81 | 6.3-6.7 |
| 4 | 19.8-19.9 | 0.73-0.81 | 6.5-6.8 |

A token is 184 ms with the exact head and 153 ms in two stages at two
sketch readers (11.78 and 9.77 s over 64).

- **A1 holds.** At two readers the SDOT-less sketch dot is not keeping up
  with the bus (76% of `membw`, where the A76 reached 87% with SDOT), and a
  third reader buys 3.1 ms. That is the opposite of the A76, where a third
  sketch reader cost 0.8 ms.
- **A2 is refuted.** The scattered exact rows read at 2.1 GB/s, half this
  board's stream rate, where the A76 got a third of its own. They cost
  relatively less here, not more.

## A4: three readers for the sketch pass, as a backend decision

`PN_SKT=3` (the profiling copy's override, sketch pass only), against the
default, same binary, A B B A, four rounds, eight runs an arm:

| file | two readers | three readers | change |
|---|---|---|---|
| Qwen3.5-0.8B | 6.30 (6.29-6.56) | 6.46 (6.35-6.68) | +2.5% |
| Llama-3.2-1B | 4.98 (4.92-5.19) | 5.16 (5.12-5.28) | +3.7% |

Seven of eight three-reader runs sit above every two-reader run but one on
each file. **Kept**, as `pn_k_sketch_threads` in `backend/kernels.h`: neon
answers 3 of 4, neon-dp and avx2 answer their gemv count (two on a Pi 5,
measured on 2026-10-01), ref answers the pool. The A53 is not measured; its
gemv already wants three readers on every type with an unpack.

## vocab/16 and the 12-logit gap on this board

The gap guard is a bound on the sketch's error, which is a property of the
file and not of the board; what the board changes is the price of each
stage. Halving the shortlist halves the exact-row stage (3.2 against 6.3 ms
on Qwen3.5-0.8B) and doubling it costs 5.6 ms (vocab/8: 11.9 ms). Measured,
same binary, three sketch readers in both arms, A B B A, three rounds, six
runs an arm, greedy bench:

| file | vocab/16 | vocab/32 | change |
|---|---|---|---|
| Qwen3.5-0.8B | 6.42 (6.37-6.45) | 6.67 (6.48-6.77) | +3.9% |
| MiniCPM5-1B | 7.36 (7.23-7.73) | 7.46 (7.36-7.62) | +1.3%, inside the range |

The greedy bench never sends a token back (0 of 64 at both sizes). In chat
the gap guard fires more at vocab/32: offline on 2026-10-01, 2.7% of
Qwen3.5-0.8B's chat tokens against 0.3%, and 5.4% of MiniCPM5-1B's against
1.8%. Each one costs the full head on top of the sketch, about 45 ms more
than a two-stage token on Qwen3.5-0.8B here. Charged that way, vocab/32 nets
about 2 ms a token on Qwen3.5-0.8B (1.3%) and about 1 ms on MiniCPM5-1B
(0.6%). The tail-weight guard would also fire more, unmeasured, and every
agreement run would have to be repeated. **vocab/16 stays on every core.**
A per-backend shortlist is a reasonable next question for the A72 if a
sampled-chat bench measures more than this arithmetic does.

## A3 holds: the table (pi4b)

Same binary, `PN_HEAD=exact` against the default, A B B A after one
discarded run, page cache warm, medians with each arm's range. Rounds as
listed. 39-59 C, `get_throttled` 0x0 at both ends of every window.

Two sketch readers (tree `d2848cb`), three rounds, six runs an arm:

| file | head share | exact | two-stage | change |
|---|---|---|---|---|
| LFM2.5-230M | 43.8% | 22.70 (22.48-23.15) | 28.54 (28.35-29.01) | +25.8% |
| LFM2.5-350M | 30.6% | 16.30 (16.07-16.37) | 18.88 (18.35-19.02) | +15.8% |
| Granite 4.0-350m, five rounds | 29.1% | 11.81 (11.26-12.83) | 13.44 (13.06-14.27) | +13.8% |
| Qwen3.5-0.8B | 33.6% | 5.46 (5.41-5.83) | 6.32 (6.29-6.57) | +15.8% |
| MiniCPM5-1B | 28.9% | 6.27 (6.17-6.65) | 7.09 (6.97-7.17) | +13.2% |
| Llama-3.2-1B | 25.8% | 4.41 (4.37-4.60) | 5.03 (4.93-5.12) | +13.9% |

Granite showed both of this board's bands in its first three rounds (exact
11.65-11.76 and 12.67-12.74; one two-stage run at 11.65), so it got five
more; the arms then do not overlap.

The committed tree, with three sketch readers, three rounds:

| file | exact | two-stage | change |
|---|---|---|---|
| Qwen3.5-0.8B | 5.47 (5.44-5.79) | 6.43 (6.40-6.47) | **+17.6%** |
| Llama-3.2-1B | 4.40 (4.34-4.61) | 5.17 (5.12-5.32) | **+17.5%** |
| LFM2.5-350M | 16.08 (15.65-16.34) | 19.15 (18.34-19.23) | **+19.1%** |

Prefill unchanged in every pair (largest median difference 0.9 of 94 tok/s).
The gains are larger than the Pi 5's on the same files (+14.1, +11.9, +17.6%
there): this board's exact rows are relatively cheaper, and its head is the
same share of a slower token.

## The agreement gate on the A72

Twenty prompts, 200 tokens, greedy and at the file's own sampling with one
seed, exact head against two stages, answers compared byte for byte:

| file | greedy identical | seeded identical | heads through the shortlist |
|---|---|---|---|
| LFM2.5-230M | 20/20 | 20/20 | 6157 / 6198 (99.3%) |
| LFM2.5-350M | 20/20 | 20/20 | 5300 / 5320 (99.6%) |
| Qwen3.5-0.8B | 20/20 | 20/20 | 6539 / 6548 (99.9%) |

The neon backend computes different exact logits from neon-dp (its own
kernels, same integers, different float order), and the answers still match
its own exact head on every prompt.

## The bench's `decode` line against main (11:45-12:40, 46-58 C, 0x0)

`pinfer bench`'s `decode` line is main's stream again (backend/neon-dp/
CLIMB.md, "Two decisions taken on the gates"). This checks that the history
stays comparable. Main `0596bde` against this branch, `PN_HEAD=exact` in both
(main ignores it), A B B A after one discarded run each. Only the
`decode     :` and `prefill    :` lines are read:

| file | rounds | main decode | branch decode | change | prefill change |
|---|---|---|---|---|---|
| LFM2.5-350M | 3 | 16.24 (15.11-16.37) | 16.19 (16.00-16.33) | -0.3% | -0.7% |
| Llama-3.2-1B | 3 | 4.42 (4.39-4.48) | 4.41 (4.36-4.60) | -0.1% | -1.1% |
| Qwen3.5-0.8B | 3 | 5.62 (5.54-5.86) | 5.47 (5.41-5.49) | -2.7% | -0.4% |
| Qwen3.5-0.8B, again | 5 | 5.57 (5.48-5.84) | 5.49 (5.44-5.84) | -1.3% | -0.8% |

In its first window Qwen3.5-0.8B's arms do not overlap. In the second, both
arms show this board's two decode bands, three runs of ten in the upper one
each. Within a band, main against branch: lower 5.513 against 5.463
(-0.9%), upper 5.822 against 5.826 (+0.1%). So the first window's -2.7% is
mostly which band the runs fell into. What is left is under 1% on decode
and 0.4-1.1% on prefill, inside the 2% this board's layout alone moves
prefill (the K-section above). An old `decode` number and a new one on this
board are comparable to about 1%.

# 2026-10-02 — README's Pi 400 and Pi 4B rows re-benched on `eeee68c`, and gcc 14's q6_k prefill under `PN_KSLICE`

Not a climb: no code changed. README's Pi 400 and Pi 4B rows were
2026-09-24's on `1e6ffaf` and predate `PN_KSLICE` (`0596bde`), row claims at
decode (`ec5df8d`), the length-from-agreement draft (`44743bb`) and the
two-stage head (`aa9e0a6`). One pass on main `eeee68c`, each board building
in `~/rb-1002` with its own gcc: **`pi4`** (Pi 400, gcc 14.2, `pinfer` md5
fe18622c8d2d) and **`pi4b`** (Pi 4B, gcc 12.2, c2b22e491ae5). `tests/kcheck`
0 failures on both; the seven files md5-identical to the desktop's. The Pi 3
rows are not part of this pass.

Protocol as on 2026-09-24 (`rb.sh`, one window a file, under `nohup`):
`performance`, the page cache dropped, the file read once, `tests/resident`
100.00% at both ends of every window, `get_throttled` and temperature at both
ends, the ARM clock every 0.5 s, one discarded run, five `pinfer bench
--no-warm --draft 0` (512 / 64), medians with (min-max). Clock 1800 MHz at
every sample on both boards, `get_throttled` 0x0 at every start and end.
Temperatures start-end: Pi 400 46-55 C to 60-67 C, Pi 4B 45-58 C to 52-62 C.
Readers 2 of 4 on every file on both. `bench` now prints three lines: the
old `prefill` and `decode` (the token-42 stream, exact head, comparable with
every row above) and `decode (prose)`, a greedy prose continuation through
the two-stage head; every prose run on both boards sent 0 of 64 tokens back
to the full head. SmolLM2's heads (576 and 960 wide) get no sketch, so its
prose line is the exact head on the prose stream.

`tests/membw` over `minicpm5-1b.pnf`, 1-4 readers, at the end of each pass:
Pi 400 4.01 / 4.07 / 3.85 / 3.84, Pi 4B 4.01 / 3.97 / 3.84 / 3.76 GB/s
(2026-09-24: 4.17 / 4.11 / 3.99 / 3.98 and 4.22 / 4.20 / 4.06 / 3.99).

## Pi 400, gcc 14.2

| file | 09-24 pp / tg | prefill | decode | prose (two-stage) | prose / decode | pp | tg |
|---|---|---|---|---|---|---|---|
| lfm2.5-230m | 158.0 / 23.36 | **161.1** (159.0-162.4) | **22.62** (21.42-23.33) | **28.56** (26.34-29.82) | +26.3% | +2.0% | -3.2% |
| lfm2.5-350m | 92.8 / 15.65 | **95.0** (90.8-95.0) | **15.64** (15.03-16.09) | **18.56** (17.37-18.99) | +18.7% | +2.4% | -0.1% |
| smollm2-135m | 165.3 / 22.14 | **164.0** (161.0-165.1) | **21.17** (20.11-21.67) | **21.07** (20.30-21.56) | -0.5% | -0.8% | -4.4% |
| smollm2-360m | 62.9 / 8.97 | **62.8** (62.6-63.0) | **8.62** (8.59-8.73) | **8.44** (8.42-8.54) | -2.1% | -0.2% | -3.9% |
| granite-4.0-350m | 78.3 / 12.44 | **71.9** (71.6-73.2) | **12.01** (12.00-12.12) | **13.64** (13.17-13.82) | +13.6% | **-8.2%** | -3.5% |
| minicpm5-1b | 32.6 / 6.44 | **32.6** (31.7-32.9) | **6.30** (6.27-6.37) | **7.37** (7.17-7.43) | +17.0% | 0.0% | -2.2% |
| qwen3.5-0.8b | 40.2 / 5.29 | **37.3** (37.1-37.7) | **5.55** (5.48-5.61) | **6.39** (6.31-6.44) | +15.1% | **-7.2%** | +4.9% |

## Pi 4B, gcc 12.2

| file | 09-24 pp / tg | prefill | decode | prose (two-stage) | prose / decode | pp | tg |
|---|---|---|---|---|---|---|---|
| lfm2.5-230m | 160.3 / 22.62 | **161.0** (159.4-161.5) | **22.64** (22.38-22.86) | **29.22** (29.14-29.32) | +29.1% | +0.4% | +0.1% |
| lfm2.5-350m | 94.1 / 15.99 | **95.0** (92.4-95.2) | **16.01** (15.28-16.30) | **18.96** (18.08-19.13) | +18.4% | +1.0% | +0.1% |
| smollm2-135m | 153.8 / 21.94 | **154.2** (148.2-155.7) | **21.98** (20.88-22.33) | **21.91** (21.50-22.41) | -0.3% | +0.3% | +0.2% |
| smollm2-360m | 59.1 / 8.92 | **59.0** (58.4-59.1) | **8.92** (8.86-8.99) | **8.81** (8.76-8.97) | -1.2% | -0.2% | 0.0% |
| granite-4.0-350m | 78.3 / 11.96 | **78.3** (76.3-79.6) | **12.45** (12.41-12.49) | **14.14** (13.97-14.17) | +13.6% | 0.0% | +4.1% |
| minicpm5-1b | 33.7 / 6.25 | **34.4** (33.5-34.6) | **6.40** (6.29-6.57) | **7.45** (7.27-7.47) | +16.4% | +2.1% | +2.4% |
| qwen3.5-0.8b | 40.7 / 5.54 | **40.5** (40.2-41.4) | **5.53** (5.49-5.57) | **6.38** (6.35-6.47) | +15.4% | -0.5% | -0.2% |

Peak RSS, one run at `-c 4096`, MB, within 1 MB between the boards:
lfm2.5-230m 240 (09-24: 221), lfm2.5-350m 311 (292), smollm2-135m 246 / 245
(245), smollm2-360m 555 (555), granite-4.0-350m 442 / 443 (413),
minicpm5-1b 740 (677), qwen3.5-0.8b 776 (703). The growth is the head's
sketch, which `bench` builds like a chat does: 19.1 MB on both LFM2.5 files,
29.7 on Granite, 55.4 on MiniCPM5, 73.4 on Qwen3.5 (built in 85-954 ms on
the Pi 4B).

Decode spread (max-min over median) on the three K-quant files, 09-24 ->
today: Pi 400 Granite 6.7 -> 1.0%, MiniCPM5 7.0 -> 1.6%, Qwen3.5 8.1 ->
2.3%; Pi 4B 6.4 -> 0.6%, 6.9 -> 4.4%, 5.8 -> 1.4%. The claims took the two
bands out of those files. LFM2.5's q4_0 files still span 6.8-8.4% on the Pi
400 and 2.1-6.4% on the Pi 4B, and SmolLM2-135M widened to 6.6-7.4% on one
low run each.

The Pi 4B is level with its 09-24 rows or above on every line (Granite
decode +4.1%, MiniCPM5 +2.4% / prefill +2.1%). The Pi 400 has four lines
below their 09-24 spreads, so they were taken apart.

## The Pi 400's four slower lines: four trees, A B C D D C B A twice

`~/rb-1002/ab` on `pi4`: `1e6ffaf` (the 09-24 tree), `0596bde`
(`PN_KSLICE`), `ec5df8d` (row claims) and `eeee68c`, all gcc 14.2. One
discarded run each, then the palindrome twice, every run started under 52 C
(19:29-20:24, 0x0 throughout, 1800 MHz at every sample, files 100%
resident). Medians of four:

| file | | 1e6ffaf | 0596bde | ec5df8d | eeee68c |
|---|---|---|---|---|---|
| granite-4.0-350m | prefill | **77.2** (75.4-77.8) | 71.9 (71.1-72.6) | 72.6 (71.6-73.3) | 73.4 (72.1-73.6) |
| | decode | 11.36 (11.30-11.49) | 11.34 (11.04-11.37) | **12.21** (11.95-12.31) | 12.00 (11.67-12.02) |
| qwen3.5-0.8b | prefill | **40.0** (39.7-40.7) | 37.4 (37.3-37.7) | 37.2 (37.0-37.4) | 37.5 (37.2-38.4) |
| | decode | 5.30 (5.16-5.50) | 5.25 (5.16-5.57) | **5.51** (5.46-5.54) | 5.53 (5.51-5.58) |
| smollm2-360m | prefill | 62.9 (62.8-63.5) | 62.3 (61.3-62.9) | 62.7 (61.2-63.0) | 62.7 (61.9-63.8) |
| | decode | 8.71 (8.57-8.83) | 8.65 (8.44-8.81) | 8.58 (8.45-8.63) | 8.73 (8.64-8.80) |
| smollm2-135m | prefill | 165.1 (156.2-166.3) | 164.9 (164.2-165.5) | 164.7 (163.3-165.4) | 164.1 (163.9-165.0) |
| | decode | 21.54 (20.50-22.00) | 21.55 (21.52-21.83) | 21.51 (21.34-21.64) | 21.42 (21.30-21.55) |

- **The q6_k prefill loss is `0596bde`'s, on gcc 14**: Granite -6.9%,
  Qwen3.5 -6.7% at that step, and nothing after it gives it back. Neither
  file has a row over `PN_KSLICE_OVER` (4096): Granite's widest is 2048,
  Qwen3.5's 3584 (`pinfer info`), so no row is sliced and this is the path's
  presence moving gcc 14's code, the same class as gcc 12 cloning the q8_0
  panel out of line before `00a33c8` made the sliced path its own noinline
  function. `00a33c8` was measured on the Pi 4B's gcc 12 only (its table),
  and the Pi 4B's q6_k prefill is level here.
- **The claims are worth +7.7% (Granite) and +4.8% (Qwen3.5) of decode on
  the Pi 400**, at `ec5df8d`, and level on both q8_0 files.
- **The q8_0 decode lines are the board's day, not the code**: `1e6ffaf`
  reads 8.71 and 21.54 in this window, where it read 8.97 and 22.14 on
  09-24, the same 3-4% as the table. Its `membw` at two readers was 4.07
  against 4.11, and its windows ended at 60-67 C where 09-24's two A72s
  read 38-58 C throughout. LFM2.5-230M's -3.2% is the same: its five runs fell
  monotonically with temperature (23.33 at 54.5 C to 21.42 at 58.9 C,
  clock at 1800 throughout; the prose line too, 29.82 to 26.34).

Then `eeee68c` against the same tree built with `-DPN_NO_KSLICE` (the A53's
Makefile flag, given by hand), A B B A twice, 20:26-20:46, same conditions:

| file | eeee68c prefill | `PN_NO_KSLICE` prefill | change | decode |
|---|---|---|---|---|
| granite-4.0-350m | 73.06 (72.40-73.13) | 76.54 (76.10-77.09) | **+4.8%** | 11.99 / 11.96 |
| qwen3.5-0.8b | 37.04 (35.28-37.28) | 39.90 (39.61-40.75) | **+7.7%** | 5.55 / 5.55 |

The arms do not overlap on either file. So on gcc 14 the A72 pays 5-8% of
q6_k prefill for a path these two files never enter; the four wide files the
path was kept for (Llama-3.2-1B, MiniCPM5-2B, LFM2.5-1.2B, Spark-X2.5-1.7B)
were not measured on gcc 14 here, so whether gcc 14 still nets a gain is
open. That is a kernel question for the hill-climb (gcc 14's q6_k panel
with and without the sliced function, `tests/isabench` / objdump, and the
four wide files on the Pi 400), not a README one. README carries the rows
as measured and says why.

Left open:
1. `PN_KSLICE` on gcc 14 for the A72: the presence cost above, against the
   wide files' gain, on the Pi 400. MiniCPM5-1B is one of the sliced files
   (its `w_down` is 4608 wide) and its Pi 400 prefill is level with 09-24
   (32.6 both) where the Pi 4B's rose 2.1%, which reads as gain and cost
   cancelling on gcc 14; not measured apart.
2. LFM2.5's q4_0 decode still spans 2-8% under claims on both boards.

---

# 2026-10-02 — the two-stage head on the A53 (Pi 3B+, `pi3`)

The two-stage head (`core/head.c`, backend/neon-dp/CLIMB.md 2026-10-01 and
2026-10-02) was measured on this backend on the A72 only (the sections
above): three sketch readers of four, +2.5 to +3.7% over two, and +17.5 to
+19.1% over the exact head. The A53 runs the same file and nothing of it was
measured here. Board: `pi3`, Pi 3B+, 4 x Cortex-A53 at 1.4 GHz, 905 MB,
gcc 14.2, `-DPN_NO_KSLICE` from the Makefile, `temp_soft_limit=70`,
`performance`, `-c 1024`; tree `eeee68c`. `tests/membw` read 2.36 / 2.60 /
2.39 / 2.24 GB/s at one to four readers on 2026-09-17.

## Hypotheses, written before measuring

The sketch dot's issue cost on this core, from the A53 rules above (a 128-bit
vector op one a cycle and never beside another, `SADALP` half rate, a 128-bit
load two cycles of L1D and no dual issue with vector ops). Per group of 64
weights (16 code bytes): 6 unpack ops, 8 `SMULL`/`SMLAL`, 2 `SADALP` at two
cycles, and five 128-bit loads (the codes and 64 activation bytes, reloaded
every row) at ten cycles: about 28 cycles for 16 bytes, 0.57 B/cycle, 0.8 GB/s
a core.

| # | hypothesis |
|---|---|
| B1 | **The head pays on the A53, by less than on the A72.** The exact head is a q8_0 (the LFM2.5 files) or q6_k stream read at what the gemv gets (2.3-2.6 GB/s); the sketch is 27% of a q8_0 head's bytes and 35% of a q6_k's, read at the sketch dot's rate, plus vocab/16 scattered exact rows and a scalar cutoff and list that an in-order core runs slower than the A72. Predict decode +8 to +20% (`PN_HEAD=exact` against the default, same binary) on every file whose head is 1024 wide or more, largest on LFM2.5-230M (head share 43.8%), smallest on MiniCPM5-1B and Granite; SmolLM2 level (its heads get no sketch) |
| B2 | **The sketch pass is core-bound at two readers and near the bus at three.** At 0.8 GB/s a core, two readers move about 1.6 GB/s (62% of `membw`'s 2.60), three about 2.4 (`membw` at three reads 2.39). Predict, on the stage timers: three readers at least 25% faster than two on the sketch pass; four level with three to within 5% either way (`membw` at four is 2.24, so a fourth core adds issue slots and costs bus) |
| B3 | **Three stays the answer.** If B2 holds, the decode difference between three and four sketch readers is inside the run-to-run spread, and `pn_k_sketch_threads` needs no A53 gate. If four beats three by more than the spread on two or more files, the A53 gets four through `pn_cpu_is_a53()`, as `pn_k_gemv_threads` does |
| B4 | **The answers do not change.** kcheck has the sketch cases and passes on this core; greedy and seeded answers through the two stages are byte-identical to the exact head's on the files checked, as on the A72 |

## The table: exact head against two stages (19:02 on the 2nd to 01:06 on the 3rd)

`~/head-a53/main` (tree `eeee68c`, built on the board) for the head on and
off, `~/head-a53/prof` (the same tree plus stage timers in `core/head.c` and
a `PN_SKT` override in `pn_k_sketch_threads`, neither committed) for the
reader counts. One window a file: page cache dropped and the file read once,
one discarded run, then `PN_HEAD=exact` against the default in A B B A, three
rounds (six runs an arm), then sketch readers 2 3 4 4 3 2, two rounds (four
runs an arm). Every run `bench -c 1024 --no-warm --draft 0` and started at
55 C by the probe (54.8-56.4 at the first reading after it), ending at
57-64 C. The ARM clock at 1399-1400 MHz and `scaling_cur_freq` at 1400000
at every 0.5 s sample of every run; `get_throttled` 0x80000 at both ends of
every window (the sticky soft-limit bit from before these sections, no live
bit). The `decode (prose)` line is read, tok/s, median and range; it is the
same greedy prose continuation in both arms.

| file (head) | head share | exact | two-stage | change | `decode` line, the two arms |
|---|---|---|---|---|---|
| LFM2.5-230M (65536 x 1024 q8_0) | 43.8% | 12.26 (12.05-12.29) | 15.36 (15.30-15.38) | **+25.3%** | 12.26 / 12.28 |
| LFM2.5-350M (same head) | 30.6% | 8.83 (8.76-8.85) | 10.35 (10.24-10.43) | **+17.2%** | 8.90 / 8.88 |
| Granite 4.0-350m (100352 x 1024 q6_k) | 29.1% | 6.01 (6.00-6.02) | 6.72 (6.70-6.72) | **+11.7%** | 6.03 / 6.03 |
| Qwen3.5-0.8B (248320 x 1024 q6_k) | 33.6% | 2.94 (2.93-2.95) | 3.35 (3.32-3.36) | **+13.8%** | 2.95 / 2.96 |
| MiniCPM5-1B (130560 x 1536 q6_k) | 28.9% | 3.46 (3.45-3.46) | 3.91 (3.86-3.92) | **+13.2%** | 3.47 / 3.46 |

Every two-stage run is above every exact run on every file. All 64 heads of
every run went through the shortlist (0 sent back). Prefill and the exact
`decode` line are level between the arms (largest median difference 0.1
tok/s of prefill). Peak RSS (`time -v`, kB / 1000 as README's) grows by the
sketch: 182 -> 201, 254 -> 273, 325 -> 355, 665 -> 737, 609 -> 664 MB. SmolLM2-135M and 360M have heads
under 1024 wide, get no sketch, and were not run.

- **B1 holds**, within its range at both ends: +11.7 to +25.3%, largest on
  LFM2.5-230M, smallest on Granite. The A72's gains on the same files were
  +13.2 to +25.8% at two sketch readers, so this core keeps about as much of
  the head's saving, not less: its exact head is as slow for its bus as its
  sketch.

## The stages and the reader count

Stage times from the timing build, ms a token over the 64 prose tokens,
medians of four (ranges within 2% of the median on every cell):

| file | sketch MB | sketch, 2 readers | 3 | 4 | cutoff + list | exact rows |
|---|---|---|---|---|---|---|
| LFM2.5-230M | 19.1 | 14.68 (1.30 GB/s) | 10.17 (1.88) | 8.85 (2.16) | 0.44 | 3.04-3.17 |
| LFM2.5-350M | 19.1 | 14.71 (1.30) | 10.27 (1.86) | 8.83 (2.16) | 0.44 | 3.11-3.24 |
| Granite 4.0-350m | 29.7 | 22.90 (1.30) | 15.73 (1.89) | 13.84 (2.15) | 0.69 | 5.31-5.38 |
| Qwen3.5-0.8B | 73.4 | 56.35 (1.30) | 38.89 (1.89) | 34.92 (2.10) | 1.81 | 13.50-13.60 |
| MiniCPM5-1B | 55.4 | 43.21 (1.28) | 30.05 (1.84) | 26.07 (2.12) | 0.90 | 9.90-10.02 |

Decode (`decode (prose)`, tok/s), the same runs:

| file | 2 readers | 3 (the tree's) | 4 | 4 against 3 |
|---|---|---|---|---|
| LFM2.5-230M | 14.32 (14.23-14.37) | 15.32 (15.27-15.37) | 15.67 (15.64-15.69) | **+2.3%** |
| LFM2.5-350M | 9.94 (9.76-9.95) | 10.33 (10.23-10.38) | 10.53 (10.41-10.54) | **+2.0%** |
| Granite 4.0-350m | 6.40 (6.26-6.42) | 6.72 (6.70-6.73) | 6.80 (6.77-6.82) | **+1.2%** |
| Qwen3.5-0.8B | 3.17 (3.14-3.17) | 3.35 (3.33-3.35) | 3.37 (3.33-3.40) | +0.6%, overlapping |
| MiniCPM5-1B | 3.71 (3.68-3.72) | 3.92 (3.91-3.92) | 3.97 (3.96-3.99) | **+1.3%** |

- **B2 is half right.** Two readers are core-bound (1.28-1.30 GB/s, half of
  `membw`'s 2.60), and three are 31-32% faster on the pass. But the
  estimate of the dot was optimistic: a core moves 0.63-0.66 GB/s, not 0.8,
  so three readers reach 1.84-1.89 GB/s, under `membw`'s 2.39 at three,
  and a fourth still adds 11-14% (2.10-2.16 GB/s, near `membw`'s 2.24 at four).
- **B3 is refuted.** Four readers beat three by more than the spread on four
  files of five (the arms' ranges do not touch), and the fifth leans the
  same way. The decode gains are what the stage timer predicts: 1.3 / 1.4 /
  1.9 / 4.0 / 4.0 ms of sketch saved against 65 / 97 / 149 / 299 / 255 ms
  tokens, 2.0 / 1.5 / 1.3 / 1.3 / 1.6%, measured 2.3 / 2.0 / 1.2 / 0.6 /
  1.3%. The cutoff and list are scalar and run 1.5-2.4x the A72's time
  (0.44 ms for 65536 rows, 1.81 for 248320) but stay under 1% of a token;
  the exact rows read at 1.0 GB/s, about 40% of this board's stream rate.

**Decision: the A53 takes all four cores for the sketch pass.**
`pn_k_sketch_threads` reads `pn_cpu_is_a53()` once, as `pn_k_gemv_threads`
does, and answers the pool there; the A72 keeps three of four. No knob.
A per-core cost of 0.65 GB/s says this dot has room on the A53 (the
activations are reloaded for every row, 64 bytes against 16 of codes; two
rows a pass would halve that), which is a kernel question for a later climb
and is not taken here.

## B4: kcheck and the agreement gate

`tests/kcheck` on the board, the committed tree: 0 failures, the seven
sketch cases among them (max abs err 1.1e-5 to 2.1e-5 against ref).

`agree.sh` from the A72 section, unchanged but for its output directory,
on the committed tree (four sketch readers): twenty prompts, `-n 200
--draft 0`, greedy `--temp 0` and the file's own sampling at
`--seed 100+i`, both heads, answers compared byte for byte (01:08-02:14):

| file | greedy identical | seeded identical | heads through the shortlist |
|---|---|---|---|
| LFM2.5-230M | 20/20 | 20/20 | 6157 / 6198 (99.3%) |
| LFM2.5-350M | 20/20 | 20/20 | 5300 / 5320 (99.6%) |
| Granite 4.0-350m | 20/20 | 20/20 | 5761 / 5762 (99.98%) |

**B4 holds.** The two LFM2.5 tallies are the A72's to the head: this core
runs the same kernels in the same order, and the reader count only splits
the rows.

# 2026-10-02 — gcc 14's q6_k prefill under `PN_KSLICE` (Pi 400 `pi4`, Pi 4B `pi4b`)

The README re-bench of 2026-10-02 (its section in this file, on its own
branch) found the Pi 400 (A72, gcc 14.2) prefilling Granite 4.0-350m and
Qwen3.5-0.8B, both q6_k, 6.7-6.9% slower since `0596bde`, and `eeee68c`
built with `-DPN_NO_KSLICE` 4.8% / 7.7% faster than `eeee68c` itself.
Neither file has a row over 4096 (widest 2048 and 3584), so the sliced
path never runs on them: its presence changes gcc 14's code for the
unsliced one. Main `eeee68c`; `pi4` = Pi 400, gcc 14.2; `pi4b` = Pi 4B,
gcc 12.2.

## Hypotheses, written before the edit

| | |
|---|---|
| K1 | **The cause is `pn_panel_q6k`'s second call site.** `pn_panel_gemm` was made `always_inline` for gcc 12's q8_0 clone (E above), but `pn_panel_q6k` is plain `static`: without the sliced path it has one call, `acc` = 0 literal, and is inlined into `pn_k_gemm_i8` (so into `mm_worker`) with the `out` reload folded away; with `pn_gemm_sliced` it has two, and gcc 14 keeps one out-of-line body taking `acc` at run time (or a clone whose hot loop is allocated differently). The A53 pricing above already saw the flag's cost on gcc 14 (B2: a literal flag took q6_k's one-slice cost from +3.6% to +1.8%). Predict in `nm`/objdump of the two gcc 14 binaries: a `pn_panel_q6k` symbol (or `.constprop`/`.isra`) in the KSLICE build and none in the `PN_NO_KSLICE` one, and a different inner loop (spills of `w0..w7`, `s4a`/`s4b` or the four accumulators to the stack) |
| K2 | **`pn_pack_panel_q6k` likewise** (two call sites, `cols` vs `kc`): a smaller share, the pack runs once per four rows per chunk |
| K3 | **Fix: force `pn_panel_q6k` inline, as `pn_panel_gemm` is.** The unsliced call site then gets main's literal-`acc` code again on both compilers; `pn_gemm_sliced` stays `noinline` and gets its own copy. Predict on gcc 14: Granite and Qwen3.5 prefill back within 1% of the `PN_NO_KSLICE` build; the four wide files keep their slicing gain; gcc 12 level (if gcc 12 already inlines it at the unsliced site, the binary's hot loop is unchanged) |
| K4 | If K3 is not enough (gcc 14 still treats `pn_k_gemm_i8` differently because the q6_k branch grew), split the dispatch so the unsliced call site is exactly main's: the `cols > PN_KSLICE_OVER` test before the q6_k/other branch, one call, and the rest of the function main's source |
| K5 | Fallback: if gcc 14 does not gain from slicing at all on the four wide files, gate `PN_KSLICE` off for gcc 14 (`__GNUC__ >= 14`) with the numbers, as neon-dp gates `PN_PANEL_ASM` |
| K6 | Bit-exact: an inlining attribute changes no arithmetic; `logits --all` md5-identical and `kcheck` 0 failures on both boards |

## The codegen, both compilers (20:52-21:20)

Built on each board in `~/ks14` (`pi4`) and `~/ks12` (`pi4b`): **a** =
`eeee68c`, **n** = `eeee68c` with `-DPN_NO_KSLICE` (the re-bench's two
binaries, md5-identical to its `fe18622c` and `993757ae` on `pi4`, and
`c2b22e49` on `pi4b`), and six variants that put `always_inline` or
`noinline` on `pn_panel_q6k` and `pn_pack_panel_q6k` (v1-v5, below).
`nm` on the gcc 14 binaries:

| build | out-of-line q6_k symbols in `pinfer` |
|---|---|
| a | `pn_pack_panel_q6k`, `pn_panel_q6k.constprop.1` (the `acc` = 1 instance, called only from `pn_gemm_sliced.constprop.0`), `pn_gemm_sliced`, `pn_gemm_sliced.constprop.0` |
| n | none: pack and panel inlined into `pn_k_gemm_i8` |

So K1 as written is wrong about which function: the unsliced site still
inlines `pn_panel_q6k` with `acc` = 0 in **a**. What moved out of line is
the pack (K2), and with it the panel's inner loop changed shape. The q6_k
panel's four-column inner loop (the one with 64 SMULL/SMLAL2, 8 SADDLP
and 4 by-element FMLA), found by a script over `objdump -d`:

| gcc 14.2 | pack at the unsliced site | inner loop | stack accesses | vector registers |
|---|---|---|---|---|
| a | call | 143 instructions | 0 | v0-v7, v16-v31 (the 24 caller-saved) |
| n | inlined | 156 | 12 | all 32 |
| v1: panel `always_inline` | call | 143 (the same text as a) | 0 | |
| v2: pack `always_inline` | inlined | 156 | 12 | |
| v3: both | inlined | 156 | 12 | |
| v4: pack `noinline` | call | 143 (a's text) | 0 | |
| v5: panel `noinline` | call, and the panel too | 142 | 0 | |

Every build where the q6_k branch's loop over panels holds a call gets the
143-instruction loop, which works one column after another in the 24
registers a call clobbers; every build without the call gets the
156-instruction loop, which interleaves the four columns over all 32
registers and pays twelve spill and reload instructions a pass for it. Why
gcc 14's allocator does this when the inner loop itself holds no call is
not taken further: the effect is the observable one.

`tests/pmu` (`T=64 th=2 reps=3`, the file's own matrices, built in the
same trees; its binaries have the same two loops, a's and n's, byte for
byte in the instruction text), Granite 4.0-350m, a against n:
**302.7 against 275.7 cycles per 1024 MACs (+9.8%)**, at 296.9 against
323.1 instructions: 0.98 against 1.17 instructions a cycle. The spill-free
loop is the slow one. A reading, not measured apart: the A72 issues ASIMD
integer multiplies on one pipe (F0, per its optimisation guide), and the
column-serial order leaves each column's SMULL -> SMLAL2 -> ADDP -> ADDP ->
SADDLP -> SCVTF -> FMUL -> FMLA chain exposed where the interleaved one
overlaps four of them.

Whole-matrix time, all variants, `n v0 v1 v2 v3 v4 v5` then reversed, each
run started under 52 C, ms for the file's matrices at T = 64, two readers
(v0 is a rebuilt with the variant switch at 0):

| gcc 14.2 (`pi4`) | n | v0 (= a) | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|---|
| granite-4.0-350m | 1714.6 / 1700.1 | 1858.9 / 1859.5 | 1698.4 / 1707.7 | 1696.5 / 1696.6 | 1727.1 / 1711.6 | 1870.4 / 1850.1 | 1833.4 / 1865.4 |
| qwen3.5-0.8b | 3627.9 / 3617.2 | 3967.4 / 3965.5 | 3640.7 / 3596.1 | 3622.5 / 3636.6 | 3616.9 / 3595.3 | 3978.2 / 3974.6 | 3926.6 / 3920.4 |

| gcc 12.2 (`pi4b`) | n | v0 (= a) | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|---|
| granite-4.0-350m | 1664.1 / 1665.2 | 1655.5 / 1674.1 | 1667.0 / 1689.1 | 1693.5 / 1650.0 | 1675.5 / 1653.5 | 1635.2 / 1637.1 | 1645.1 / 1671.5 |
| qwen3.5-0.8b | 3588.3 / 3556.7 | 3541.7 / 3493.4 | 3560.6 / 3563.0 | 3552.6 / 3556.4 | 3546.5 / 3553.5 | 3536.5 / 3514.1 | 3572.2 / 3560.3 |

On gcc 14
a is 8.9-9.5% slower than n and every variant that inlines the pack is
level with n; v1 is level in `tests/pmu` only because that binary's
inliner also took the pack in once the panel was forced (its `nm` shows no
pack), where `pinfer`'s v1 keeps the pack out of line and a's loop. On gcc
12 every variant is within the run-to-run spread (2-3%): gcc 12 builds a
151-instruction loop with nine stack accesses at the unsliced site in a, n
and v2 alike.

**K2 holds and K3 is amended: the fix is `always_inline` on
`pn_pack_panel_q6k`** (v2). The panel is already inlined at the unsliced
site on both compilers without being told. `pn_gemm_sliced` gets its own
copy of the pack, and with it gcc 14 builds its later-slice panel as a
149-instruction loop (6 stack accesses) inline in `pn_gemm_sliced` where a
called `pn_panel_q6k.constprop.1`'s 142; gcc 12 goes the other way there
(148 with 7 in a's `constprop.1`, 142 with none inline in v2). That is the
path Spark-X2.5-1.7B's 6656-wide rows take, so the engine has to say what
it is worth on each compiler.

## K7, written before measuring it (23:30)

The first engine window (below) has gcc 12 on the Pi 4B reading b 1.0-1.7%
under a on the two sliced q6_k files it had finished (Llama-3.2-1B,
MiniCPM5-2B, b and its relink both under a), where gcc 14 on the Pi 400
reads b 2.6% over a on Llama-3.2-1B. The one place gcc 12's code moved is
the later-slice panel in `pn_gemm_sliced` (148 instructions, 7 stack
accesses, out of line in a; 142, none, inline in b). **K7: b2 = b, but
`pn_gemm_sliced` calls the pack through a `noinline` wrapper**, so the
sliced path keeps a call in its loop over panels as in a, and only the
unsliced site gets the inlined pack. Predict: on gcc 12 b2's sliced loop is
a's again and Llama-3.2-1B / MiniCPM5-2B / Spark-X2.5-1.7B are level with
a; on gcc 14 the unsliced gain stays (Granite, Qwen3.5 as b), and the sliced
files read between a and b, since gcc 14's later-slice loop goes back to
a's 142-instruction form.

## The engine, both boards (21:25 on the 2nd to 05:31 on the 3rd)

Builds, each on its own board: **a** = `eeee68c`; **b** = the fix
(`always_inline` on `pn_pack_panel_q6k`, nothing else); **br** = b
relinked (an unused 1120-byte function, 280 NOPs marked `used`, appended to
`core/cli.c`, as in the sections above); **n** = `eeee68c` with
`-DPN_NO_KSLICE`; **b2** = K7. `eng.sh` / `eng2.sh` under `nohup`, one
window a file: the file read once, `tests/resident` at the start, one
discarded run of each build, then the builds in order and reversed (a b br
n n br b a), twice; `pinfer bench --no-warm --draft 0` (512 / 64), every
run started at or under 52.x C (the Pi 400 idles at 50-52 C, so its runs
started at 50.1-53.5 and the Pi 4B's at 49.6-53.0), `get_throttled` 0x0
at both ends of every window, the ARM clock 1800 MHz at every 0.5 s sample
on both. The Pi 400's first batch was stopped during MiniCPM5-2B to price
K7, and the files it had not reached ran in later batches with the same
protocol; its MiniCPM5-2B, Llama-3.2-1B, SmolLM2-360M and Granite numbers
pool two windows, as do the Pi 4B's Llama-3.2-1B, MiniCPM5-2B and Spark.

Prefill tok/s, median (min-max) over n runs, and the change against a:

| Pi 400, gcc 14.2 (`pi4`) | widest row | a | b | br | n (`PN_NO_KSLICE`) | b2 |
|---|---|---|---|---|---|---|
| granite-4.0-350m (q6_k) | 2048 | 71.97 (67.34-73.27), 8 | **77.12** (75.66-78.27), 8, **+7.2%** | 77.00, 4, +7.0% | 78.43, 4, +9.0% | |
| qwen3.5-0.8b (q6_k) | 3584 | 37.48 (37.18-38.07), 4 | **39.87** (39.00-40.05), 4, **+6.4%** | 40.20, 4, +7.2% | 39.75, 4, +6.1% | |
| llama-3.2-1b (q4_k, w_down q6_k) | 8192 | 25.12 (23.69-25.21), 8 | **26.03** (25.44-26.15), 8, **+3.6%** | 25.52, 4, +1.6% | 24.11, 8, -4.0% | 25.04, 4, -0.3% |
| minicpm5-2b (q4_k/q6_k) | 6144 | 11.57 (11.54-11.86), 8 | **11.88** (11.82-12.29), 8, **+2.7%** | 12.21, 4, +5.6% | 11.34, 4, -2.0% | 11.71, 4, +1.2% |
| lfm2.5-1.2b (q4_0) | 8192 | 27.42 (26.95-28.83), 4 | **28.39** (26.99-29.09), 4, **+3.5%** | 28.44, 4, +3.7% | 26.67, 4, -2.8% | |
| spark-x2.5-1.7b (q6_k) | 6656 | 14.81 (14.77-15.08), 4 | **16.29** (16.23-16.37), 4, **+10.0%** | | 15.60, 4, +5.4% | 15.71, 4, +6.1% |
| lfm2.5-230m (q4_0, control) | 2560 | 160.38 (156.55-160.62), 4 | 159.47 (158.89-161.17), 4, -0.6% | 160.92, 4, +0.3% | 159.68, 4, -0.4% | |
| smollm2-360m (q8_0, control) | 2560 | 63.33 (62.57-63.70), 8 | 62.86 (62.26-63.78), 8, -0.8% | 62.85, 4, -0.8% | 63.24, 4, -0.1% | |

| Pi 4B, gcc 12.2 (`pi4b`) | a | b | br | n (`PN_NO_KSLICE`) | b2 |
|---|---|---|---|---|---|
| granite-4.0-350m | 78.34 (77.66-79.08), 4 | 78.25 (77.17-78.66), 4, -0.1% | 78.44, 4, +0.1% | 77.77, 4, -0.7% | |
| qwen3.5-0.8b | 40.54 (40.48-40.84), 4 | 41.10 (39.89-41.17), 4, +1.4% | 40.40, 4, -0.3% | 40.28, 4, -0.6% | |
| llama-3.2-1b | 26.03 (25.73-26.72), 8 | 25.90 (24.83-26.73), 8, -0.5% | 25.90, 4, -0.5% | 23.51, 8, -9.7% | 26.15, 4, +0.4% |
| minicpm5-2b | 12.50 (12.07-12.58), 8 | 12.45 (12.11-12.63), 8, -0.4% | 12.28, 4, -1.8% | 11.69, 8, -6.5% | 12.32, 4, -1.5% |
| lfm2.5-1.2b | 28.41 (28.02-28.45), 4 | 27.72 (27.20-28.72), 4, -2.4% | 28.57, 4, +0.6% | 26.58, 4, -6.4% | |
| spark-x2.5-1.7b | 16.50 (16.35-17.02), 8 | 16.48 (16.31-17.01), 8, -0.1% | 16.33, 4, -1.0% | 15.72, 8, -4.7% | 16.57, 4, +0.5% |
| lfm2.5-230m | 160.52 (160.23-160.75), 4 | 160.74 (159.93-162.89), 4, +0.1% | 160.86, 4, +0.2% | 160.46, 4, -0.0% | |
| smollm2-360m | 58.91 (57.83-59.39), 4 | 58.78 (58.43-58.99), 4, -0.2% | 58.21, 4, -1.2% | 58.81, 4, -0.2% | |

Decode, the control: every build within 2.1% of a on every file on both
boards (b against a: -1.0% to +0.8% on the Pi 400, -0.4% to +1.7% on the
Pi 4B, the largest SmolLM2-360M's, whose relinked build reads +2.0%).

Output identity: `pinfer logits --dump` over a 1100-byte prompt (README's
first lines, chat-templated: every prefill path at T > 4) is md5-identical
across a, b, br and n on all eight files on each board (granite 3cb2a3fd,
qwen3.5 c061cef1, llama 38d75b7d, minicpm5-2b 1cafbf02, lfm2.5-1.2b
26f96dad, lfm2.5-230m 7c53ffce, smollm2-360m b7fd4d85 on both boards;
spark-x2.5-1.7b 2d5095eb on the Pi 400 and 3de6bdaa on the Pi 4B, the same
across that board's four builds). `tests/kcheck` with b: 0 failures on both
boards (granite, qwen3.5, spark, llama, smollm2-360m, lfm2.5-230m on the
command line). The committed source builds byte-identical to the measured
b on both boards (`pinfer` md5 5705cec7 on the Pi 400, 6f6b54fd on the Pi
4B).

`tests/pmu` on the Pi 4B, the sliced q6_k files, builds in the order a b
b2 b2 b a, ms for the file's matrices at T = 64, two readers:
Spark a 7829 / 7777, b 8002 / 8034, b2 8111 / 8097; MiniCPM5-2B a 11245 /
10985, b 11161 / 10873, b2 11129 / 11048; Llama-3.2-1B a 5541 / 5685, b
5462 / 5737, b2 5546 / 5567. b2 has a's later-slice loop byte for byte and
still reads 4% over a on Spark, so on gcc 12 these kernel-level gaps are
the binaries' layout, not the loop forms.

## Verdicts

| | |
|---|---|
| K1 | **Refuted as written**: `pn_panel_q6k` stays inlined at the unsliced site in a; the out-of-line function that matters is the pack |
| K2 | **Holds, and is the whole effect**: the pack's call in the loop over panels changes the panel's inner loop (24 registers, column-serial, 143 instructions) on gcc 14; with the pack inlined the loop is n's again, instruction for instruction |
| K3 | **Amended to the pack and kept**: Granite +7.2% and Qwen3.5 +6.4% on the Pi 400, level with `PN_NO_KSLICE` (n's +9.0% and +6.1% are within b's and br's spread) |
| K4 | Not needed |
| K5 | **Refuted: gcc 14 gains from slicing.** With b, the four wide files read 4.2-8.0% faster than n on the Pi 400 (Llama-3.2-1B 26.03 against 24.11, MiniCPM5-2B 11.88 against 11.34, LFM2.5-1.2B 28.39 against 26.67, Spark 16.29 against 15.60; as times -7.4%, -4.5%, -6.1%, -4.2%). With a, Spark read 5.4% slower than n and MiniCPM5-2B only 2.0% faster: the unsliced q6_k rows' loss ate the slices' gain, which is how the re-bench came to see MiniCPM5-1B level with 09-24 |
| K6 | **Holds**: bit-identical outputs, kcheck 0 failures, both boards |
| K7 | **Refuted**: on the Pi 400 b2 gives back what b gains on the sliced files (Spark +6.1% against b's +10.0%, Llama-3.2-1B -0.3% against +3.6%): gcc 14's inlined later-slice loop (149 instructions, 6 stack accesses) is worth 3-4% of those prefills over a's out-of-line 142. On the Pi 4B b and b2 are both level with a; the 1-2% under a that the first window showed on Llama-3.2-1B and MiniCPM5-2B did not repeat in the second (+0.8% and +1.9%), and the pooled eight runs are -0.5% and -0.4% |

On gcc 12, b against a pooled over every window: -2.4% to +1.4% across the
eight files, br against a -1.8% to +0.6%, and the one file under -1.5%
(LFM2.5-1.2B, q4_0, whose loops b does not touch) reads +0.6% relinked:
nothing outside what a relink moves. On gcc 14 the two controls read -0.6%
and -0.8% (SmolLM2-360M's q8_0 panel loop is the same 151 instructions
with 7 stack accesses in a and b, register names apart; br reads the same
-0.8%, and the arms overlap), and LFM2.5-1.2B, q4_0 throughout, +3.5% with
b and +3.7% relinked, inside its 7% spread on a.

**The A53 build** (`PN_NO_KSLICE`): `pn_pack_panel_q6k` has one caller
there, which gcc already inlined, and gcc 14.2 with the A53's flags
(`-march=armv8-a -DPN_NO_KSLICE`, no tune, which is what gcc 14 resolves
`-mtune=native` to on that core) builds `pn_k_gemm_i8` and `mm_worker` the
same size from a and b, `mm_worker` instruction for instruction and
`pn_k_gemm_i8` with two branch conditions inverted and every inner loop
identical. Built on the Pi 400; the Pi 3 was not run.

So the fix is one attribute: `pn_pack_panel_q6k` always inlined, like
`pn_panel_gemm`. It gives the Pi 400 its September q6_k prefill back (Granite
77.1 against the re-bench's 77.2 for `1e6ffaf`; Qwen3.5 39.9 against 40.0), adds
3-10% on top to the wide files that take q6_k slices, and leaves the Pi 4B
and the A53 build where they were.

---

# 2026-10-03 — the Pi 400's three q6_k rows re-benched on `e8e8894` (after the q6_k pack fix)

Not a climb. README's Pi 400 Granite, MiniCPM5-1B and Qwen3.5 rows were
taken on `eeee68c`, before the q6_k pack was always inlined. Re-run on
`e8e8894` with the re-bench section's own `rb.sh` (copied to `~/rb-1003`):
caches dropped, file read once, one discarded run and five
`pinfer bench --no-warm --draft 0`, every run started at or under 52 C
(`COOLFILE=52 COOLRUN=52`). 1800 MHz at every 0.5 s sample, `get_throttled`
0x0 at both ends, 44.8-61.3 C. `tests/kcheck` 0 failures.

| file | prefill (5 runs) | median | decode | two-stage | `eeee68c` prefill |
|---|---|---|---|---|---|
| granite-4.0-350m | 77.1 77.1 78.1 78.5 78.6 | **78.1** | 12.6 | 14.1 | 71.9 |
| minicpm5-1b | 32.3 32.5 32.8 33.8 33.9 | **32.8** | 6.4 | 7.3 | 32.6 |
| qwen3.5-0.8b | 37.1 39.7 39.9 40.0 40.8 | **39.9** | 5.6 | 6.4 | 37.3 |

Granite and Qwen3.5 are back where `1e6ffaf` read them (78.3, 40.2);
MiniCPM5-1B, whose q6_k rows are a smaller share, moved inside its spread.

---

# 2026-10-05 — prefill on the small, attention-heavy files (Pi 4B `pi4b`, A72, gcc 12.2)

Board `pi4b` (Pi 4B 4 GB, `performance`, 1800 MHz, Ollama stopped), gcc
12.2.0, tree `7701bd7`. The roofline pass (`~/pinfer-models/tmp/shipbench/
roofline/summary.md`, gap 1) found that a prefill on SmolLM2-135M/360M (q8_0),
Granite-4.0-350m (q6_k) and Qwen3.5-0.8B (q6_k) gets only 63-76% of the
engine's own isolated panel rate on all three ARM cores, and guessed fp32
prefill attention at ~1/3 of FMA peak. This section profiles before picking
a kernel.

## Where a 512-token prefill goes (timing build, not committed)

`clock_gettime` around every op an `arch/*.c` layer body calls (a macro
header included under `-DPN_TPROF`), and around the three phases of the
attention item on pool thread 0. `bench --no-warm --draft 0`,
`PN_BENCH_TG=1`, so each file ran two 512-token prefills (the id stream and
the prose one) and the ms below are the sum of both; shares are of the
layer bodies' total. 49-52 C, 0x0.

| op | smollm2-135m | smollm2-360m | granite-4.0-350m | qwen3.5-0.8b |
|---|---|---|---|---|
| prefill, tok/s (this build) | 155.3 | 59.1 | 77.6 | 40.9 |
| matmuls | 4672 (70.5%) | 13876 (79.4%) | 10198 (76.8%) | 19757 (79.0%) |
| **attention** | **1666 (25.1%)** | **2986 (17.1%)** | **2598 (19.6%)** | 847 (3.4%) |
|   scores / softmax / accum, thread 0 | 774 / 230 / 599 | 1378 / 428 / 1073 | 1046 / 384 / 1114 | 372 / 36 / 406 |
|   K/V store | 13 | 18 | 11 | 9 |
| swiglu | 189 (2.9%) | 366 (2.1%) | 238 (1.8%) | 510 (2.0%) |
| gated delta / conv SiLU | | | | 2453 (9.8%) / 949 (3.8%) |
| norms, rope, adds, gates | 104 (1.6%) | 241 (1.4%) | 243 (1.8%) | 476 (1.9%) |

Attention is a fifth to a quarter of these three llama files' prefill, not
the 8% its MAC share predicted. SmolLM2-135M does 4.54 GMAC of attention in
a 512-token prefill (9 heads x 64 x 2 x 131328 position-pairs x 30 layers)
in ~833 ms: **5.5 GMAC/s, 19% of the A72's 28.8 GFMA/s fp32 peak.** The
softmax is 14% of it (scalar `expf`, summed in double).

Why, from the kernels: this backend's `pn_k_attn_scores_n` and
`pn_k_attn_accum_n` are still the loop over the per-position pair that
neon-dp replaced in h3/h4. SmolLM2 (9/3, 15/5) is G = 3, so it takes the
A1 block path (8 columns of one head as G = 8); Granite (16/4) is G = 4 and
takes the per-column item. Per position the scores body does 16 q loads
per 16 FMAs and a horizontal fold per row (the A72 has one load pipe), and
the accumulate re-loads and re-stores the whole G x 64 output block per
position (one store pipe).

## Hypotheses, written before the edit

| | |
|---|---|
| P1 | scores_n, head_dim 64: a register tile of several query rows x several positions, each (row, position) keeping the two lane accumulators the per-position body keeps and folding them the same way (`vpaddq` x2 is `vaddvq`'s ((l0+l1)+(l2+l3))), so it is bit-exact against today's output. One q load feeds P FMAs and one converted K load feeds R. Predict scores -50% on the block path (G = 8 rows), attention -25%, prefill +6% on SmolLM2-135M, +4% on Granite and SmolLM2-360M |
| P2 | accum_n: neon-dp's h3 order (a head_dim slice of every row in registers for the whole run, positions inside), weights broadcast by lane. Bit-exact (same FMAs per element in ascending position order). Predict accum -40%, prefill +4-5% on the three llama files |
| P3 | softmax: neon-dp's vector exp (`pn_k_exp4`) and a float sum. Changes arithmetic: nll-gated. Predict softmax -70%, prefill +2-3% on SmolLM2-135M |
| P4 | the rest of the gap on Qwen3.5-0.8B is the delta rule and the conv's scalar SiLU; looked at only after P1-P3 |
| P5 | SwiGLU and the conv's SiLU on neon-dp's `silu4` (one `pn_k_exp4`, reflected, a vector divide) instead of scalar `expf` and a divide per element. Changes arithmetic: nll-gated. Predict SwiGLU -70%: prefill +2% on SmolLM2-135M, +1.5% on the others; the conv SiLU a fifth of that op (neon-dp q7): +1% on Qwen3.5-0.8B; decode +1% where the FFN is wide |

## P1, P2 measured: the kernels, then the engine

`tests/kcheck` compares `pn_k_attn_scores_n` and `pn_k_attn_accum_n` with the
per-position pair bit for bit; eight geometries were added for the tiles
(every row-tile remainder, both position parities, either side of a run),
0 failures. The timing build above, thread 0's phases, ms over the two
prefills, base against P1+P2 (49-52 C):

| | scores | softmax | accum | attention | prefill (this build) |
|---|---|---|---|---|---|
| smollm2-135m, base | 780 | 231 | 604 | 1686 | 154.7 |
| smollm2-135m, P1+P2 | **335** | 233 | **313** | 919 | 175.1 |
| granite-4.0-350m, base | 1032 | 381 | 1103 | 2581 | 77.9 |
| granite-4.0-350m, P1+P2 | **548** | 382 | **494** | 1480 | 86.1 |

The softmax, untouched, is now a quarter of SmolLM2-135M's attention.

A single-core instrument for the kernels (a scratch `anb.c` linking
`kernels.o`: `pn_k_attn_scores_n` / `pn_k_attn_accum_n` over a 256-position
run at head_dim 64, best of seven, GMAC/s; `-O3 -mcpu=native`), and what the
first tile's code showed:

| | G 8 | G 4 | G 3 | G 1 | G 4, hd 256 |
|---|---|---|---|---|---|
| base, scores / accum | 1.49 / 2.26 | 1.78 / 2.01 | 1.65 / 1.89 | 0.90 / 1.14 | 2.10 / 2.07 |
| P1+P2 | 2.74 / 3.98 | 2.75 / 3.95 | 2.91 / 3.51 | 1.71 / 1.86 | 3.49 / 3.71 |
| + queries packed into a stack row (P1a) | 2.92 / 3.99 | 2.95 / 3.88 | 2.81 / 3.47 | 1.85 / 1.86 | 3.25 / 3.70 |
| + `GCC unroll 4` on the lane loop (P1b) | **3.56** / 3.99 | **3.54** / 3.78 | **3.21** / 3.38 | | 3.32 / 3.59 |

- **P1a** (kept): the tile's query loads were `q + r*qs + i` with `qs` a
  run-time stride, and gcc 12 kept a pointer per (row, offset) and spilled
  them; packing the tile's rows into a contiguous stack copy (1 KB at G 4,
  once per run of positions) makes every query address a constant offset
  from one register.
- **P1b** (kept): no pragma 3.49, unroll 2 3.57, **4 3.54-3.56**, 8 2.88 at
  G 4: the full unroll at head_dim 64 hoists all 32 conversions and spills
  the accumulators (26 `str q` to the stack in the loop, by `objdump`).
- **P1c**, eight rows a position (one converted K chunk feeding eight rows'
  FMAs, two vectors of four scores folded with shared `vpaddq` levels):
  **rejected**, G 8 3.31 against 3.57, G 16 3.32 against 3.57.
- **P1d**, the run's K chunk converted to fp32 once into a stack buffer when
  G > 4, so the row tiles share one conversion: **rejected on this core**,
  G 8 3.26 against 3.54 (G 16 3.82 against 3.65, a geometry nothing ships at).
  The A72 tile is not bound by its FCVTLs; the A76's is (neon-dp CLIMB.md,
  same date).

At 3.5 GMAC/s a core the scores run at 1.95 MAC/cycle against the 2.67 the
tile's issue count allows (16 FMLA + 4 FCVTL at two cycles per 64 MACs) and
the accumulate at 2.2.

## The engine: base against P1+P2+P3 (`pi4b`, ending 00:46 on its clock)

A B B A x 2 (a scratch script, not in the tree), the page cache
dropped and the file read once before every run, every run started under
52 C, `bench --no-warm --draft 0`, 1800 MHz and 0x0 at every stamp, 45-58 C.
A = `7701bd7`, B = P1 (with P1a, P1b) + P2 + P3.

| file | prefill A (4) | prefill B (4) | | decode A | decode B | |
|---|---|---|---|---|---|---|
| smollm2-135m | 151.3 156.1 156.4 156.6 | 178.4 179.4 180.6 180.7 | **+15.4%** | 22.0 | 23.4 | **+6.4%** |
| smollm2-360m | 58.7 58.7 58.8 58.9 | 63.8 63.8 64.6 65.2 | **+9.4%** | 8.9 | 9.25 | **+3.9%** |
| granite-4.0-350m | 76.8 77.1 77.3 77.4 | 87.9 88.0 88.0 88.5 | **+14.1%** | 12.45 | 12.6 | +1.2% |
| qwen3.5-0.8b | 40.4 40.5 41.1 41.3 | 41.6 41.6 41.6 41.7 | **+1.4%** | 5.8 | 5.8 | 0 |

Every B run is above every A run on all four files. Decode gains too,
because a decode token's attention goes through the same two entry points
(G = 3 on SmolLM2, one column).

P3 (the vector softmax) paired against P1+P2 on the same build otherwise,
`pinfer ppl --dump-nll -c 4096` over the first 200 kB of `~/wiki.txt`
(4096 positions, so the softmax rows reach 4096 long), `nllcmp`:
SmolLM2-135M +0.0006 nats (+0.06%), se 0.0012, **t = 0.52**; Granite-4.0-350m
+0.0008 nats (+0.08%), se 0.0013, **t = 0.63**. Indistinguishable.

## P5 measured: the SwiGLU yes, the conv no

This is a5 again (the 2026-09 section above: vector exp for the SwiGLU, the
conv and the softmax, refuted on the Pi 400 on gcc 14 because `fdiv v.4s`
is 8 cycles there and silu4 ends in one). a5 was priced on Qwen3.5-0.8B and
Llama-3.2-1B, where the SwiGLU is ~1% of a prefill; the files here are
where it is largest, and P3's softmax has no divide at all.

A = P1+P2+P3, B = A + P5 (silu4 in the SwiGLU and the conv), `pi4b`,
ending 01:02, the same protocol:

| file | prefill A (4) | B (4) | | decode |
|---|---|---|---|---|
| smollm2-135m | 178.3 179.1 179.4 179.7 | 181.0 181.4 181.7 182.4 | **+1.3%**, every B above every A | 23.0 -> 23.25 |
| granite-4.0-350m | 86.4 88.0 88.1 88.2 | 86.6 87.4 87.7 88.4 | -0.3%, inside | 12.6 -> 12.6 |
| qwen3.5-0.8b | 40.6 41.5 41.5 41.7 | 41.5 41.7 42.0 42.4 | +0.8%, inside | 5.8 -> 5.8 |

nll, paired, `-c 4096` over the first 200 kB of `~/wiki.txt`:

| | difference | se | t |
|---|---|---|---|
| smollm2-135m, B against A | -0.0004 nats (-0.04%) | 0.0012 | -0.31 |
| **qwen3.5-0.8b, B against A** | **+0.0026 nats (+0.26%)** | 0.0007 | **+3.99** |
| qwen3.5-0.8b, SwiGLU only (the conv back on scalar `expf`) against A | -0.0001 nats (-0.01%) | 0.0007 | -0.14 |

**The conv's silu4 fails the gate on Qwen3.5-0.8B**, and the SwiGLU's does
not. The conv output is the delta rule's q, k and v, so an error there
feeds a recurrence over the whole 4096 positions rather than one FFN row;
neon-dp gated its silu4 on Qwen3.5-4B (t = 1.57, the Qwen3.5-4B section) and
not on the 0.8B, so **the same check is owed on neon-dp's conv for the
0.8B**. Kept: silu4 in the SwiGLU only. The conv keeps scalar `expf`.

## The kept form: P1 (P1a, P1b), P2, P3, P5 in the SwiGLU only

Where a prefill goes now, the same timing build, base against the kept
form, ms over the two prefills (`pi4b`, 0x0):

| op | smollm2-135m | smollm2-360m | granite-4.0-350m | qwen3.5-0.8b |
|---|---|---|---|---|
| attention | 1667 -> **800** | 2954 -> **1428** | 2559 -> **1265** | 832 -> **498** |
|   scores (t0) | 774 -> 343 | 1381 -> 624 | 1033 -> 556 | 375 -> 235 |
|   softmax (t0) | 230 -> 105 | 411 -> 188 | 382 -> 173 | 36 -> 17 |
|   accum (t0) | 601 -> 312 | 1074 -> 559 | 1097 -> 492 | 401 -> 228 |
| swiglu | 188 -> 124 | 330 -> 277 | 239 -> 237 | 505 -> 454 |
| layers, total | 6628 -> 5658 | 17336 -> 15839 | 13074 -> 11732 | 25324 -> 24907 |
| attention's share | 25.2% -> 14.1% | 17.0% -> 9.0% | 19.6% -> 10.8% | 3.3% -> 2.0% |

Attention is now ~11 GMAC/s on four A72s on SmolLM2-135M (4.54 GMAC in
~400 ms a prefill), 39% of the fp32 FMA peak where it was 19%. What is left
of the gap on these files is the panel itself and, on Qwen3.5-0.8B, the
delta rule (2411 ms, 9.7%) and the conv (927 ms, 3.7%), neither touched
here.

The engine, A = `7701bd7`, B = the kept form, `pi4b`, ending 02:27 on its
clock, A B B A x 2 for the four files and x 1 for three controls, the same
protocol (caches dropped, file read, every run started under 52 C, 1800 MHz
and 0x0 at every stamp, 50-58 C), medians:

| file | prefill A | B | | decode A | B | |
|---|---|---|---|---|---|---|
| smollm2-135m | 154.2 (149.9-155.6) | 181.6 (181.2-182.8) | **+17.8%** | 22.15 | 23.35 | **+5.4%** |
| smollm2-360m | 59.05 (58.2-59.4) | 64.75 (64.6-65.5) | **+9.7%** | 8.95 | 9.35 | **+4.5%** |
| granite-4.0-350m | 78.5 (77.6-78.9) | 87.7 (85.1-88.4) | **+11.7%** | 12.5 | 12.75 | +2.0% |
| qwen3.5-0.8b | 40.8 (40.5-41.2) | 41.45 (40.8-42.2) | +1.6% | 5.8 | 5.8 | 0 |
| minicpm5-1b (2 runs an arm) | 33.5 | 36.25 | +8.2% | 6.5 | 6.55 | |
| llama-3.2-1b (2 runs) | 25.35 | 26.6 | +4.9% | 4.6 | 4.65 | |
| lfm2.5-350m (2 runs) | 94.9 | 98.45 | +3.7% | 16.2 | 16.4 | |

Decode attention, one token from DRAM, one thread (`tests/attnbench`, the
shipping geometries at 544 positions, scores + softmax + accumulate ms):
SmolLM2-135M 12.1 -> 7.5, SmolLM2-360M 21.4 -> 13.2, Granite-4.0-350m
19.0 -> 11.5, Llama-3.2-1B 21.6 -> 13.1, MiniCPM5-1B 14.6 -> 10.3-10.6,
Qwen3.5-0.8B 6.7-7.4 -> 5.9 (its accumulate, head_dim 256 in runs of 32
positions, 3.3-3.8 -> 3.5 ms, level).

## Verdicts

- **Kept**: P1 with P1a and P1b, P2 (both bit-exact, kcheck), P3 (nll t 0.52
  and 0.63), P5 in the SwiGLU only (t -0.31 on SmolLM2-135M, -0.14 on
  Qwen3.5-0.8B). Prefill +10-18% on the three llama files, +1.6% on
  Qwen3.5-0.8B, +4-8% on the controls; decode level or better everywhere.
- **Rejected**: P1c (eight rows a position), P1d (the run's K converted to
  fp32 once; it is the A76's answer, see neon-dp), the full unroll, P5 in
  the conv (nll t +3.99 on Qwen3.5-0.8B).
- **Not measured**: the A53. This file serves it too and every change but P3
  and P5 is bit-exact, so its answers do not move, but the tiles were sized
  on the A72's one load pipe and the A53's loads do not pair with arithmetic;
  the Pi 3 owner should price them before quoting a number.
- **Left**: Qwen3.5-0.8B's delta rule (a6 was the right sign at -0.6 to
  -1.7% on the Pi 400 and not kept; it is 9.7% of the prefill now), and the
  scores at 1.95 MAC/cycle against the 2.67 their issue count allows.

---

# 2026-10-05 — decode attention split by position (`core/forward.c`), Pi 400 and Pi 3

Tree `7701bd7`. Boards: **pi4** (Pi 400, A72 1800 MHz, gcc 14.2, glibc
2.41) and **pi3** (Pi 3B+, A53 1400 MHz, gcc 14.2, `-DPN_NO_KSLICE`).

What the roofline pass (`7701bd7`, pp=8 against pp=512 decode) charges to
attention plus the KV read at ~540 positions: SmolLM2-135M 22% of a Pi 3
token, 14% on the Pi 400; SmolLM2-360M 17% / 12%; Granite 4.0-350m 12% /
8%; MiniCPM5-1B 10% / 7%.

Why, from `attn_worker`: decode is one column, so a work item is a kv head,
and for a kv head count the pool does not divide it splits the query heads
instead.
- SmolLM2-135M (9 heads over 3 kv, head_dim 64), four threads: `splits`
  goes to 4 against a group of 3, so twelve items of which three are empty,
  and they are exactly thread 3's (`it = 3, 7, 11`). Three cores do three
  G = 1 items each and the fourth idles.
- SmolLM2-360M (15 over 5, head_dim 64): twenty items, fifteen real, at
  G = 1; the threads take 4, 4, 4, 3.
- MiniCPM5-1B (16 over 2, head_dim 128): four items of G = 4, each kv
  head's cache read twice. neon-dp CLIMB.md's "Decode attention: issue,
  not bytes" measured that this is issue bound at G = 4 on the A76.

The position split has been priced twice and never built:
- neon-dp CLIMB.md, "Decode attention: issue, not bytes" and the summary
  after it (item 2): scores split by position and the accumulate by
  head_dim across the pool, bit-exact, each K/V byte read once, "about
  0.3 ms of a 46 ms MiniCPM5-1B token after its two extra barriers" on the
  Pi 5.
- neon-dp CLIMB.md, the LFM2.5/Spark summary: the other form, a partial
  softmax merged across position items (flash-decoding), "worth up to
  0.7 ms, 0.7% of decode [Spark-1.7B, Pi 5], and is neither bit-exact nor
  small".
- neon CLIMB.md "Still to do" item 1 (SmolLM2's kv heads, ~10% of its
  decode on the Pi 400), and neon-dp c9 / h7, which deferred it to a model
  with the awkward geometry. These three files are that model.

Nothing was tried and rejected: both forms stopped at a price, taken on a
board where attention is a smaller share of a token than here.

The form here is the bit-exact one, because it is the only one that keeps
decode, verify and prefill attention the same floats: the block worker is
bit-exact against `attn_worker`, so speculative verify and plain decode
agree today, and a merged softmax at T = 1 alone would end that. It needs
no perplexity gate, since no arithmetic changes, and it is reproducible
across thread counts by construction.

**D1** (hypothesis): at T = 1, when the pool does not divide the kv heads,
one pool job in three phases separated by in-job spin barriers (not pool
dispatches): (1) every thread scores its slice of the positions for every
kv head, at the file's whole G, into one shared score row per query head,
keeping its own row maxima; (2) the rows' softmaxes, rows dealt out over
the threads, each row's maximum the max of the threads' (a max is exact in
any order); (3) the accumulate, each thread a run of 16-wide head_dim
slices at the whole G, every position in ascending order. Every score is
the same dot, every softmax the same row with the same maximum, and every
output element the same FMAs in the same order: bit-exact against the
head split, so `pinfer logits` / greedy output hashes must match.
Predict on the Pi 3 SmolLM2-135M decode at ~540 -8 to -12% of a token
(attention 22% of it, three cores at G = 1 becoming four at G = 3),
SmolLM2-360M -5 to -8%, MiniCPM5-1B -1 to -3%; about half that on the
Pi 400; more at 2048; level or slightly worse at pp=8, where the two
barriers are the whole change. Granite (4 kv heads) and LFM2.5 (8) keep the
head split and must not move.

### D1 measured

Bit-exact, as argued: decode logits (a scratch tool that prefills 300-700
ids, then greedy-decodes 6-40 tokens one at a time and writes every step's
logits) md5-identical against `7701bd7` on x86 (avx2) at 2, 3, 4, 5, 7 and
16 threads for SmolLM2-135M/360M and MiniCPM5-1B, and at 3 and 4 threads for
Spark-X2.5-1.7B past its 512-slot window (the ring-wrap runs), Qwen3.5-0.8B,
MiniCPM5-2B, Granite 4.0-1b, K2-Horizon-0.9B and LFM2.5-350M; on the Pi 400
(neon) at 2, 3 and 4 threads for the first three; on the Pi 5 (neon-dp, gcc
12.2) at 3 and 4 threads for the first three and Spark. `tests/kcheck` 0
failures on all three boards; `make check` passes on x86 with the model
directory (snapcheck included).

The Pi 400, first window (`ab.sh`: A B B A x 2, caches dropped and the file
read once before every run, `--no-warm --draft 0`, each run started under
52 C, 1800 MHz and 0x0 at both ends). tok/s, as the bench prints them:

| file | pp | A (7701bd7) | B (D1) |
|---|---|---|---|
| smollm2-135m | 512 | 22.1 22.2 22.7 22.2 | 23.9 23.3 23.3 23.4 |
| smollm2-360m | 512 | 8.8 8.8 8.9 8.7 | 9.2 9.2 9.2 9.2 |
| minicpm5-1b | 512 | 6.3 6.3 6.4 6.5 | 6.3 6.3 6.2 6.2 |
| smollm2-135m | 2000 | 15.0 15.0 14.6 14.7 | 16.4 15.0 15.8 16.5 |
| smollm2-360m | 2000 | 6.6 6.6 6.6 6.5 | 7.4 7.4 7.4 (one B run overlapped a build and is left out) |
| minicpm5-1b | 2000 | 5.6 5.6 | 5.5 5.4 (stopped there) |

The SmolLM2 files move as predicted. **MiniCPM5-1B does not, and at 2000
it reads 2-3% slower**: its head split was already even (four G = 4 items
on four threads), so the position split adds two barriers and buys only
the G 8 conversion amortisation, which on this core's per-position
accumulate is nothing (the accumulate re-loads and re-stores the output
block every position, so its store count is the same at G 4 and G 8).

**D2** (hypothesis): take the position split only where the head split is
uneven, i.e. unless the kv heads fill the pool whole (`nkv % nth == 0`) or
split into equal groups (`nth % nkv == 0` and `G % (nth/nkv) == 0`).
MiniCPM5-1B, Spark-X2.5-1.7B (2 kv, G 4) and Granite go back to the item
above; SmolLM2-135M (3 kv) and 360M (5 kv) keep D1. Predict MiniCPM5 level
with `7701bd7`, SmolLM2 as D1.

### D2 measured (kept)

The code path for MiniCPM5 and Granite is now `7701bd7`'s, so their rows
are controls. `ab2.sh`: as above but times in ms, A B B A x 2 (Pi 400) or
x 3 (Pi 5), start under 54 C (Pi 400) / 55 C (Pi 5). Medians, [range]:

Pi 400 (A72, gcc 14.2), decode ms for 64 tokens:

| file | pp | 7701bd7 | D2 | |
|---|---|---|---|---|
| smollm2-135m | 8 | 2502 [2450-2679] | 2517 [2463-2735] | +0.6%, noise |
| smollm2-360m | 8 | 6515 [6450-6525] | 6470 [6397-6521] | -0.7%, noise |
| smollm2-135m | 512 | 2960 [2923-3134] | 2841 [2834-2891] | **-4.0%** |
| smollm2-360m | 512 | 7359 [7204-7557] | 7017 [7010-7025] | **-4.6%** |
| smollm2-135m | 2000 | 4337 [4270-4339] | 3972 [3832-4196] | **-8.4%** |
| smollm2-360m | 2000 | 9678 [9613-9753] | 8657 [8633-8765] | **-10.6%** |
| minicpm5-1b | 512 | 10122 [9950-10174] | 10134 [10040-10322] | +0.1%, control |
| granite-4.0-350m | 512 | 5285 [5230-5480] | 5308 [5293-5362] | +0.4%, control |

Prefill in the same runs: SmolLM2-135M at 512 read 165.9 -> 161.1 tok/s
with overlapping ranges ([161.9-166.8] against [155.8-165.2]), and Granite,
whose binary differs only in layout, 77.7 -> 76.2; the D1 window had the
same 135M prefill level (166.0 against 166.2), and no prefill code changed.

Pi 5 (pi5-8gb, A76 2400 MHz, gcc 12.2, `neon-dp`, two windows), decode ms:

| file | pp | 7701bd7 | D2 | second window (`e40d88e` vs + D2) |
|---|---|---|---|---|
| smollm2-135m | 8 | 732.9 [732.5-733.8] | 730.1 [727.1-782.4] | |
| smollm2-135m | 512 | 853.3 [851.6-930.6] | 802.5 [801.8-805.9] **-6.0%** | 851.2 -> 804.3 **-5.5%** |
| smollm2-360m | 512 | 2167.8 [2165-2176] | 2090.4 [2080-2103] **-3.6%** | 2171.3 -> 2096.1 **-3.5%** |
| smollm2-135m | 2000 | 1197.0 [1194-1203] | 1037.2 [1030-1040] **-13.4%** | 1195.6 -> 1033.7 **-13.5%** |
| smollm2-360m | 2000 | 2790.5 [2780-2808] | 2514.2 [2507-2565] **-9.9%** | 2784.8 -> 2545.5 **-8.6%** |
| minicpm5-1b | 512 | 2906.5 | 2900.0 | control |
| granite-4.0-350m | 512 | 1536.3 | 1537.1 | control |

`e40d88e` (the prefill-attention climb) does not change neon-dp's decode
attention (its decode logits are md5-identical to `7701bd7`'s there), so
the second Pi 5 window is the same comparison taken again.

Pi 3B+ (A53 1400 MHz, gcc 14.2, `-DPN_NO_KSLICE`), `ab2.sh` with a 53 C
start, A B B A x 2 at 512 and x 1 at 2000, decode ms for 64 tokens. The
first window (`ab.sh`, tok/s) read the same at 512 (135M 12.1 -> 13.1, 360M
5.0 -> 5.3, MiniCPM5 under D1 3.5 -> 3.5, prose 4.1 -> 4.0); its log was
lost to a second copy of the script started on top of it, and nothing from
after that point is used.

| file | pp | 7701bd7 | D2 | |
|---|---|---|---|---|
| smollm2-135m | 512 | 5303 [5295-5318] | 4904 [4892-4931] | **-7.5%** |
| smollm2-360m | 512 | 12844 [12828-12864] | 12079 [12045-12093] | **-6.0%** |
| smollm2-135m | 2000 | 8676 [8661-8692] | 7119 [7117-7122] | **-17.9%** |
| smollm2-360m | 2000 | 18892 [18835-18949] | 15966 [15834-16099] | **-15.5%** |
| minicpm5-1b | 512 | 18149 [18127-18171] | 18230 [18136-18324] | +0.4%, control |

The 2000-position runs on the Pi 3 ended at 60-65 C, over the firmware's
60 C soft limit, where the ARM clock can drop to 1200 MHz while cpufreq
still reports 1400 (`~/lib.sh` on the board); both arms alternate and
start at the same temperature, so the ratio stands and the absolute times
are a little long.

Against the roofline's attention shares (pp=8 against pp=512): on the Pi 3
SmolLM2-135M's 22% became about 14% (the 7.5% saved), 360M's 17% about 11%.

### On top of `e40d88e` (the prefill-attention climb)

`e40d88e` changes the neon `_n` kernels that decode also calls (a bit-exact
4 x 2 scores tile, an accumulate that holds the output in registers, a
vector softmax), so the attention D2 divides is smaller there. It touches
no core file, so D2 applies to it unchanged, and it stays bit-exact: decode
logits md5-identical between `e40d88e` and `e40d88e` + D2 at 3 and 4
threads on the Pi 400, the Pi 3 and the Pi 5 (SmolLM2-135M, 360M);
`tests/kcheck` 0 failures with both on every board. Same protocol, decode ms:

| board | file | pp | e40d88e | + D2 | |
|---|---|---|---|---|---|
| Pi 400 | smollm2-135m | 8 | 2495 [2474-2507] | 2503 [2483-2508] | +0.3%, noise |
| Pi 400 | smollm2-135m | 512 | 2842 [2816-2846] | 2746 [2737-2760] | **-3.4%** |
| Pi 400 | smollm2-360m | 512 | 7186 [7033-7296] | 6935 [6922-6936] | **-3.5%** |
| Pi 400 | smollm2-135m | 2000 | 3796 [3683-4050] | 3582 [3532-3619] | **-5.6%** |
| Pi 400 | smollm2-360m | 2000 | 8725 [8681-8857] | 8487 [8371-8626] | **-2.7%** |
| Pi 3 | smollm2-135m | 512 | 4628 [4612-4998] | 4439 [4414-4826] | **-4.1%** |
| Pi 3 | smollm2-360m | 512 | 11588 [11557-12036] | 11298 [11276-11355] | **-2.5%** |
| Pi 3 | smollm2-135m | 2000 | 6545 [6349-6740] | 5946 [5904-5989] | **-9.1%** |
| Pi 3 | smollm2-360m | 2000 | 14714 [14707-14722] | 14025 [14001-14048] | **-4.7%** |

Prefill level in every row (the change is decode-only). D2 keeps about half
of what it bought on `7701bd7`: `e40d88e` made each core's share of the
attention faster, and D2's gain is the idle core and the unequal shares,
which scale with it.

### `e40d88e` against `7701bd7` on the A53

Asked for because `e40d88e`'s tiles were sized on the A72. Pi 3, same
protocol, A B B A x 2, 512-token prompt; `tests/kcheck` 0 failures with
`e40d88e` (SmolLM2-135M, Granite 4.0-350m, LFM2.5-350M on the command line).

| file | prefill tok/s, 7701bd7 | e40d88e | decode ms, 7701bd7 | e40d88e |
|---|---|---|---|---|
| smollm2-135m | 70.0 [69.6-70.2] | **95.7** [95.4-96.0] (+37%) | 5302 [5279-5653] | **4639** [4617-5213] (-12.5%) |
| smollm2-360m | 28.0 [27.5-28.1] | **33.9** [33.3-34.7] (+21%) | 12848 [12836-13159] | **11619** [11571-11651] (-9.6%) |
| granite-4.0-350m | 34.2 [34.1-34.2] | **42.9** [42.8-43.1] (+25%) | 10740 [10431-10764] | **10094** [9695-10112] (-6.0%) |
| lfm2.5-350m | 46.1 [46.0-46.2] | **50.8** [49.2-50.9] (+10%) | 7085 [7044-7452] (3 runs) | **6935** [6926-6941] (-2.1%) |

The A72-sized tiles hold on the A53, and its decode gains more than the
+2-5% `e40d88e` reports for the A72 (Pi 4B). That an in-order core cannot
hide the old per-position accumulate's re-loads and re-stores is the
likely reason; not measured. No other tile size was tried on the A53.

---

# 2026-10-08 — tanh-GELU for EmbeddingGemma 2

pi4b (Pi 4B, A72, gcc 12.2, `performance`; Ollama installed and stopped),
tree `gemma4` 9c66f2b. Same file, workload and protocol as the neon-dp log
of this date (20 passages, 517 tokens, cache dropped, one discarded run,
median of five). Hypothesis t1 is neon-dp's: `pn_k_geglu_tanh` as
x*sigmoid(2u) on silu4 and pn_k_exp4, which this file already carries line
for line.

| # | hypothesis | result | kept |
|---|---|---|---|
| t1 | `pn_k_geglu_tanh` on silu4's sigmoid (see the neon-dp log, 2026-10-08) in place of core's scalar `tanhf` loop | Priced first, identity GELU: 4208.1 -> 3643.3 ms, **the tanh-GELU is 13% here** (less than the Pi 5's 25%, because the A72's matmul is the slower part). t1: **4194.0 / 4198.3 -> 3687.1 / 3675.7 ms** (two windows), **123 -> 140.5 tok/s, -12.3%**, 91% of the ceiling. kcheck 0 failures, geglu_tanh 5.2e-9 of x*b/2; vectors identical to pi5c's (neon-dp) bit for bit on the 20 passages. | **kept** |

---

# 2026-10-09 — one order: decode and panel agree bit for bit

Boards: pi4b (Pi 4B, A72, gcc 12.2, `performance`; Ollama installed and
stopped) and pi3 (Pi 3B+, A53, gcc 14.2, `-DPN_NO_KSLICE`). Base A = main
`4245f74`; B = branch `int8-exact-neon` on `9a462cb`, where backend/ref now
spells out its float order (one fma chain a row from +0, blocks ascending,
ref's per-type block forms) and `tests/kcheck --exact` holds every path to
it as bits.

What `kcheck --exact-report` found on this file before the change, against
the new ref, on both cores: the prefill panels (sliced or not, every type)
already were ref's chain - lane = row, block loop = chain - and every other
path was not. T = 1 decode kept four *blocks* of one row in four lanes and
added the lanes at the end of the row (`vaddvq_f32`), the rows a split left
over after the panels did the same per column (q4_1 through an unpacked row,
q6_k through `pn_dot_q6k_unpacked`), and q4_0's decode epilogue was
`d*(xd*S - 8*xs)` where the panel's is `d*xd*sum((q-8)*a)`. So a position
decoded at T = 1 and the same position inside a prefill chunk differed in
the last bits on every type.

| # | hypothesis | result | kept |
|---|---|---|---|
| e1 | Decode, the head's rows (`pn_k_gemv_rows`) and the leftover rows all through one 4-row kernel per type with the rows in the lanes: each block's four row sums folded across rows (`pn_fold4`, or the panel's `pn_fold4_s16` for the nibble types), the four rows' fp16 scales 4x4-transposed to meet them, one fma chain a lane; q4_0's -8 as an int32 column bias added after the fold; q6_k's run sums turned into ref's block pairs per row and the pairs transposed. Expected free or better at the gemv's reader count: the float ops a (row, block) are the same as before, the int16 fold saves an op a nibble block, and four rows share each activation load (on the A53 a 128-bit load is two cycles that do not pair) - against 4 rows' streams in flight and the transposes | **Faster arithmetic, slower decode.** Out of L2 (a 64-row, 2048-wide q4_0 matrix looped, `ubench`): 8.31 -> **5.64 ns** a block on the A72, 15.1 -> 11.3 on the A53. From DRAM, `tests/gemvbench` lfm2.5-1.2b at two readers: 3.98 -> **3.41-3.45 GB/s (-13%)**; the A53 at three, lfm2.5-350m: 2.22 -> 1.92. The engine agreed on the first pair of a window (pi4b decode 5.3 -> 4.6 tok/s, pi3 9.2 -> 8.0) and the window was stopped. kcheck --exact 0 differences on both cores | rejected |
| e2 | e1's loss is the A72 prefetcher losing four row streams: PRFM each row 128, 256, 512 or 1024 B ahead (PLDL1KEEP), 1-2 KB to L2, 256 B streaming | 3.66-3.68 GB/s at 128-512 B, 3.52 at 1 KB, 3.28-3.47 to L2, 3.55-3.66 streaming; main 3.92-3.99 in the same rounds | rejected |
| e3 | ... or the four streams' DRAM pages: rows a quarter of the call apart instead of adjacent, so each lane is one long ascending stream | **2.30 GB/s** (2.56 with e2's 256 B prefetch). Four far-apart streams are much worse than four adjacent ones, so it is the number of places a core reads at once, not prefetch training: these cores' decode is bound by the misses one core keeps in flight (one A72 alone reads 2.3 GB/s through either kernel, where `tests/membw` reads 4.16) | rejected |
| e4 | Keep one stream: each row's block sums (and d*xd) for up to 256 blocks to the stack, a row at a time, then the four rows' 4-block groups transposed (`vld4q`) into the chain | 3.75 at 256 blocks, 3.62 at 64, 3.42 at 32: longer runs better, all short of main. n = 8 medians 3.73-3.74 against 3.96. Taking the stores out, the chain pass out, or the int16 fold back to SADALP each left it at 3.66-3.78, so it is none of those; main's own dot called through this file's group dispatch read 3.88-3.90 | rejected |
| e5 | Main's one-row dots as they were (four blocks in the lanes, one stream), with only the end of a group changed: its four terms into one scalar chain by FMLA by element, issued in the next group's iteration so the dependent FMAs have that group's integer work under them; q4_0's -8*sum(a) a per-call table | A72, `gemvbench` medians of 6, main / e5: lfm2.5-1.2b (q4_0) 3.96 / 3.86 (-2.5%, ranges overlap), llama-3.2-1b (q4_k) 3.82 / 3.83, minicpm5-1b (q6_k) 3.79 / 3.79, smollm2-360m (q8_0) 3.99 / 3.95. A53 at its reader counts: lfm2.5-350m 2.21 / 2.21, smollm2-360m 2.38 / 2.37, granite-4.0-350m (q6_k) 1.94 / 1.91 (-1.5%), minicpm5-1b 2.22 / 2.18. kcheck --exact 0 on both | kept, with e6 |
| e6 | The q4_0 table costs an O(cols) pass per call, and decode calls once per 32 KB claim: 8 rows of an 8192-wide w_down a claim makes it ~6% of the row work. Recover sum(a) from the block's own xs instead - xs = d*sum(a) rounded once and |sum(a)| <= 4064, so xs/d rounds to it exactly - one FDIV and a convert per four blocks | `gemvbench` (one call per matrix, so the table's cost is not in it): A72 3.75 against e5's 3.86, A53 2.21 / 2.21. The engine, pi4b, lfm2.5-1.2b, A B B A, decode ms: main 12841, 12906 against **13745, 13639 (+6.5%)**, where e5 with the table was level with main in its own window (12018 / 12201 / 12762 against 12349 / 11984 / 12460 / 11983). One FDIV per four blocks is not free on the A72 the way the table is; a reciprocal estimate and one Newton step instead (exact too: 2^-16 of 4064 is 0.06) read 3.67 in `gemvbench`, worse again | rejected |
| e7 | e5's chain is FMLA by element on a scalar, and gcc 12 and 14 both turn that into a DUP of each lane and an FMADD. Lane 0 of a 64-bit vector instead, the element straight from S, p[i] to lane 0 as a free half or one EXT; where one side is a run in memory (xs, xd) it is loaded as one vector and is the element. And for q6_k, fold the even runs and the odd ones apart (`pn_fold4(r0, r2, r4, r6)`) so the sums need no UZP | Per type, out of L2 (`ubench`, 32 rows x 2048, ns a 32-weight block), main / e5 / 64-bit lane: A72 q8_0 7.09 / 7.71 / **7.04**, q4_k 8.29 / 8.89 / **8.38**, q4_1 7.35 / 8.96 / **8.16**, q4_0 8.31 / **7.99** / 8.43, q6_k 10.93 / 11.54 / 11.89. q6_k with the split fold: 11.8 with LD2 for the scales, 11.3 with UZP, **11.06-11.12** with UZP and xd as four scalars - so q4_0 and q6_k keep the scalar chain and the other three take the vector one. The A53 disagrees on two: q8_0 15.05 / 16.4 / 17.3 and q4_k 16.2 / 19.9 / 21.3 favour the scalar chain there, q6_k 23.5 / 24.3 / **23.05** and q4_0 15.0 / - / 15.4 take what the A72 took. Interleaving q4_k's sixteen chain steps between its four integer groups instead of issuing them together: 21.5 (vector), 22.0 (scalar) - no help; the A53's q4_k cost is the chain's latency, sixteen dependent FMAs a super-block where main had four independent vector ones. No q4_k file fits a Pi 3's 1 GB in practice, so the A72's choice stands for both cores | kept |
| e8 | The engine disagreed with e7 on the A53: SmolLM2-360M (q8_0) decode **+18%** with the vector chain (11361 -> 13440 ms, pi3, A B B A x 3), where e5's scalar chain had been +3.3%; the A72 was level (pi4b: q8_0 7025 / 7026, q4_0 12769 / 12675 ms). Try q8_0 and q4_0 two adjacent rows at a time, one chain per lane of a 64-bit vector - a plain FMLA a block, no lane fetch, activation loads shared, and still one stream since row r+1 starts where row r ends | Out of L2 it is the fastest of all, ns a block main / e7 / pair: A72 q8_0 7.09 / 7.02 / 6.61, q4_0 8.31 / 8.00 / 7.00; A53 q8_0 15.09 / 17.27 / 15.49, q4_0 15.24 / 15.37 / 14.11 (q4_k 10.00 and q6_k 12.53 on the A72, slower than one row). In the engine it is the slowest: pi4b lfm2.5-1.2b decode 12402 -> **13478 ms (+8.7%)**, smollm2-360m +1.5%; pi3 smollm2-360m 11428 -> **15150 ms (+33%)**. Two streams a core already cost what four did in e1; `gemvbench`, one call per matrix and no claims, had them level. So q8_0 goes back to e5's scalar chain and q4_0 stays on it | rejected |

Where it landed: one row at a time on every type, one stream; the chain is
e5's scalar FMLA by element for q8_0, q4_0 and q6_k (q6_k's runs folded even
and odd apart, e7), and e7's lane-0 vector chain for q4_k and q4_1. Every
path - decode, the head's rows (`pn_k_gemv_rows`, a row at a time through the
same dots), the rows a prefill split leaves over (the decode dot per column,
q4_1's halves zipped back), sliced or not - is backend/ref's float:
`kcheck --exact` 0 values differ on both cores, full `kcheck` 0 failures on
lfm2.5-1.2b, llama-3.2-1b, minicpm5-1b, smollm2-360m (pi4b) and lfm2.5-350m,
smollm2-360m, granite-4.0-350m, minicpm5-1b (pi3).

A caution on this section's windows: one pi3 window (granite-4.0-350m, e7)
ran alongside another for part of its length, which shows as doubled prefill
times; its rows are not quoted.

Main (A) against the kept code (B), `pinfer bench --no-warm --draft 0`, A B B A,
caches dropped and the file read before each run, every run started under
60 C (pi4b) or 62-65 C (pi3), 0x0 throttle on pi4b, 1.8 / 1.4 GHz throughout,
medians [min-max] in ms (lower is better). Each row is the window that ran the
type's kept code; q6_k's (minicpm5-1b) ran the e7 form before its last 0.7 ns
(LD2 scales, xd as a vector), so it is an upper bound.

| board | file (type) | n | decode A | decode B | | prefill A | prefill B | |
|---|---|---|---|---|---|---|---|---|
| pi4b | lfm2.5-1.2b (q4_0) | 6/6 | 12769 [12703-12996] | 12675 [12589-13076] | -0.7% | 18497 | 17872 | -3.4% |
| pi4b | llama-3.2-1b (q4_k, q6_k head) | 6/6 | 14436 [14288-14574] | 14551 [14464-14824] | +0.8% | 19252 | 19008 | -1.3% |
| pi4b | minicpm5-1b (q6_k) | 6/6 | 9813 [9678-10169] | 9917 [9762-10215] | +1.1% | 14116 | 14144 | +0.2% |
| pi4b | smollm2-360m (q8_0) | 6/6 | 7130 [6995-7203] | 7113 [6999-7179] | -0.2% | 7951 | 7997 | +0.6% |
| pi3 | lfm2.5-350m (q4_0) | 6/6 | 6975 [6963-6995] | 7066 [7055-7100] | +1.3% | 10082 | 9825 | -2.6% |
| pi3 | smollm2-360m (q8_0) | 4/4 | 11669 [11436-11939] | 11669 [11488-11982] | 0.0% | 15472 | 14994 | -3.1% |

Every decode change but pi3's q4_0 is inside its own run-to-run spread; that
one is +1.3% with tight ranges. Not measured on the A53 with the kept q6_k
form: its window was the contaminated one above (e5's q6_k read +1.1% on
granite-4.0-350m and +1.5% on qwen3.5-0.8b there, in a clean window).

---

# 2026-10-09 — the Pi 3's Qwen3.5-0.8B prefill "regression" across `e40d88e`

Boards: pi3 (Pi 3B+, A53 1400 MHz, gcc 14.2, `-DPN_NO_KSLICE`, 21 days up)
and pi4b (Pi 4B, A72 1800 MHz, gcc 12.2, `performance`, Ollama installed and
stopped). File `qwen3.5-0.8b.pnf` (q6_k). Trees, each built from `git
archive` with plain `make`: A = `7701bd7`, B = `df19a34` (the merge that
brought `e40d88e`'s tiles, `pn_k_exp4`, silu4 in the SwiGLU and D2), C = main
`eb50e12` (B plus the int8-exact work and prompt tokens through the panel).
On pi3 the `7701bd7` and `df19a34` binaries are md5-identical to the ones
in `~/rb-1005`, the 2026-10-05 window that README's Pi 3 table came from.

What README said: on the Pi 3 this file's prefill was 3.0% slower on
`df19a34` than on `7701bd7` (16.7 against 17.2 tok/s, four of the control's
five runs above every new run), a cost not traced, where every other Pi 3
file gained 10-37%.

## Hypotheses, written before measuring

| | |
|---|---|
| q0 | the 2026-10-05 reading reproduces on today's board: B and C below A on the same protocol. If not, nothing below is worth bisecting |
| q1 | (if q0) the generic head_dim path of the scores tile, `PN_SC_RUN(hd)` at hd 256 with a run-time stride in the packed rows, is slower than the per-position body on the in-order A53. Qwen3.5 is the only Pi 3 file at head_dim 256, and the only one that did not gain |
| q2 | (if q0) silu4's `fdiv v.4s` in the SwiGLU, which on Qwen3.5 also gates every delta-rule output (val_dim x T elements a layer on top of the FFN's), costs the A53 more than scalar `expf` did |
| q3 | (if q0) a code layout or LTO inlining change in the matmul panels on gcc 14 (79% of this file's prefill), from the new code in this file |

## q0 measured: it does not reproduce

Three windows on pi3, each run with the page cache dropped and the file read
once before it, every run started under 55-57 C and ended at 57-64 C,
`get_throttled` 0x80000 (the sticky soft-limit bit from earlier in the
board's uptime) and no live bit at either end of every run, `measure_clock
arm` at 1.4 GHz at every half-second sample.

| window | protocol | A `7701bd7` | B `df19a34` | C `eb50e12` |
|---|---|---|---|---|
| 1 | scratch script, A B C C B A x 3, `bench --no-warm --draft 0 -c 1024`, `PN_BENCH_TG=1`, tok/s | 16.75 [16.6-16.9] | **17.30** [17.2-17.4] (+3.3%) | **17.40** [17.2-17.5] (+3.9%) |
| 2 | `~/rb-1005/rbi.sh` unchanged, the 2026-10-05 binaries, `COOLRUN=56`, one discarded run a tree then A B / B A x 3, `-c 1024`, prefill ms | 30331 [30127-30420] | **29229** [29058-29590] (-3.6%) | |
| 3 | the same script on A and C, x 5 (README's protocol), prefill ms | 30383 [29916-30876] | | **28938** [28704-29318] (-4.8%) |

Every run of B or C was faster than every run of A in all three windows.
Window 3's decode: A 21589 [21417-22523] ms, C **19968** [19925-20643]
(-7.5%); the prose stream, A 18697 [18654-18760], C **17367** [17360-17621]
(-7.1%); peak RSS 737 MB on both.

The 2026-10-05 window, re-read from `~/rb-1005/out/qwen3.5-0.8b.log`: the new
tree's warm-up run read 28758 ms (17.8 tok/s, today's figure), then its five
timed runs rose monotonically, 30124, 30468, 30721, 31011, 31036 ms, while
the control read 29781, 29807, 29811, 32068, 29920. A drift in one arm over
seventy minutes, in the last file of a seven-file window, is the board, not
the code. What disturbed it cannot be recovered: the journal is volatile and
was rotated, and no file under `~` is dated inside that window but its own
logs.

The A72 control, pi4b, A B B A x 3 (window 1's script, `-c 8192`,
`PN_BENCH_TG=1`, every run started under 50 C and ended at 50-55 C, 0x0 and
1.8 GHz at every sample), prefill ms: A 12833 [12745-12994], C **12564**
[12396-12631] (-2.1%), every C run below every A run.

`tests/kcheck` on C on pi3: `--exact` 0 values differ, 0 values depend on
T; with `qwen3.5-0.8b.pnf`, 0 failures.

## Verdicts

- **q0 refuted.** `e40d88e` made this file's prefill on the A53 faster, not
  slower: +3.3-3.6% at `df19a34`, +3.9-5.0% at main, in three windows and
  two protocols, one of them the original script on the original binaries.
- **q1-q3 not measured.** There is no regression to bisect, so the
  head_dim 256 scores tile, silu4's divide and the layout question stay
  untested on the A53. B as a whole is faster here. One of them could still
  cost something the others more than paid for, but finding that is a
  climb for the A53, not the fix for a regression.
- No code change. README's Pi 3 Qwen3.5-0.8B row is window 3's main figure,
  marked with its tree, and the note that called the cost untraced now says
  it did not reproduce.

# 2026-10-19 — the image towers' attention at head width 72, and the engine's encoder schedule

Trees: `0aa6539` against it plus the encoder changes of
`backend/neon-dp/CLIMB.md`'s 2026-10-19 entry. That entry is the climb on
the A76; this one is what the same tree does on the two neon boards.

Two of those changes are in core and reach this file unchanged. a7: one
attention job a layer, in place over Q, so a head's K and V are swept once
a layer rather than once a 128-column chunk. a8: an encoder job's items
taken one at a time from a counter, in head-major order, so the four
threads share one head's K and V. This file does not take the block whole
(`pn_k_attn_bidir_hd` is 0), so core composes it from the three kernels as
before, and the bits are base's.

| # | hypothesis |
|---|---|
| n1 | **The sixteen-row accumulate at head_dim 72.** `pn_k_attn_accum_n`'s tiled path keyed on hd % 16 == 0, so SigLIP2 so400m's 72 (LFM2.5-VL-1.6B and 3B, Qwen3.5-9B's tower) took the scalar body. With an 8-lane tail in `PN_AC_ROWS` (two vectors a row, `pn_ld4h`, `vfmaq_n_f32`) the tiled path takes hd % 8 == 0. Every output element takes the same fused FMAs in the same position order as before, so the same bits. Predict head width 72's attention -20% or more on the A72 |

(n1 was stated here after the edit, not before it. It went in with the
neon-dp climb, and `tests/kcheck`'s head_dim 72 cases of `attn_accum_n`
passed on pi4b before anything was timed.)

pi4b (Pi 4, A72, `performance`, gcc 12.2), A B B A. `tests/encattn N heads
5 4 hd`, medians, digests identical in every pair:

| geometry | base ms | new ms |
|---|---|---|
| 936 x 16 x 72 | 236 | 175 (-26%) |
| 936 x 12 x 64 | 111 | 108.5 |

`tests/visenc --runs 2`, airliner.jpg, best encode; attention is the pool's
total over the process (`PN_POOL_STATS`). 41-54 C, 0x0 throughout, rows
hashes identical in every pair:

| tower | encode base ms | encode new ms | attention base -> new ms |
|---|---|---|---|
| Qwen3.5-0.8B (64) | 5349 / 5356 | 5210 / 5224 (-2.5%) | 2826 -> 2582 |
| LFM2.5-VL-1.6B (72) | 24.6 s | 23.1 s (-6%) | 12.4 s -> 9.5 s |
| Gemma 4 E2B (64, 2394 patches) | 30523 / 30789 | 29802 / 29632 (-3.1%) | 26.0-26.7 s -> 24.2-24.4 s |

pi3 (Pi 3, A53, 905 MB, `performance` for the run, gcc 12.2), A B B A, the
same tests (`encattn ... 3 4`). 50-60 C. `get_throttled` read 0x80000 at
every sample, the sticky soft-limit bit from earlier in its uptime; the
live bits were 0. Digests and rows hashes identical in every pair:

| | base | new |
|---|---|---|
| encattn 936 x 16 x 72 | 872 / 871 ms | 346 / 348 ms (-60%) |
| encattn 936 x 12 x 64 | 228 / 231 ms | 214 / 215 ms (-6%) |
| LFM2.5-VL-450M encode | 10421 / 10434 ms | 10033 / 10025 ms (-3.8%) |
| Qwen3.5-0.8B encode | 10552 / 10527 ms | 10112 / 10102 ms (-4.1%) |

Kept: n1, and a7 + a8 as they land here. The A53 gains more at 72 than
the A72 does. Its scalar body converted one fp16 element an FMA, in order,
on an in-order core. Why the A72's figure stops at -26% was not looked
into. The attention left at width 64 is the scores (`PN_SC_RUN`) and the
accumulate in the proportions of the 2026-10-17 entry.

# 2026-10-26 — the head's sketch against the memory the board has (Zero 2 W `piz2w`, Pi 3B+ `pi3`)

Tree: `185c3c0` plus `core/head.c`'s load-time rule (`pn_head_plan`): the
sketch is built only where the file a token streams, the cache at the
whole context, the sketch and a reserve fit what the system had available
when the file was mapped. The drafter's share joined those terms partway
through, after m5 below. Not a kernel change; this is the record of the
measurements the rule and its reserve were set by.

What started it: on piz2w (`gpu_mem=16`, 463 MiB visible, about 329 MiB
available after boot) Granite 4.0-350m with its 29.7 MB sketch read 0.9
tok/s on the prose stream, 77,510 major faults a run at a 326 MiB peak,
and 6.3 tok/s with 2090 faults at 303 MiB through the exact head (the
2026-10-25 runs on `9e3c8bf` behind README's Zero 2 W table and its ‡
note).

Units: zbench.py and `free -m` print MiB, pinfer prints 10^6 bytes, so
the board's 329 "MB" available is 345 MB in pinfer's lines.

## Hypotheses, written before the scan's results were read

| | |
|---|---|
| m1 | The cliff belongs to the board, not the file: with its sketch forced (`PN_HEAD=sketch`), LFM2.5-350M at `-c 1024` keeps its prose speed and takes next to no major faults during the prose stream while what was available at load exceeds its peak resident set by more than some E of 10-20 MB. Granite's exact run at about 23 MB of such headroom and the as-shipped 350M at about 30 MB both held their speed |
| m2 | Below E the sketch loses to the exact head on the same board state: its 19 MB are what push the file out |
| m3 | What the process holds beside the file, the cache and the sketch (scratch, the tokenizer's tables, logits, the binary and libc) is under 10 MB on the files these two boards run at `-c 1024`; pi3 already read 6-8 MiB of anonymous memory past the sketch and the cache rows touched on LFM2.5-230M, 350M and Granite |
| m4 | A context actually filled to 4096 holds what `pn_cache_bytes` counts, so where the rule builds the sketch at `-c 4096` a run that fills the context takes no meaningful major faults |
| m5 | Added after m1-m4, before the drafter runs below had finished: chat and serve hold more than `bench --draft 0`. The drafter they run with by default keeps a row of logits for each of up to 16 positions (16 x vocab x 4 bytes: 15.9 MB for Qwen3.5's 248,070 tokens, 4.1 MB for LFM2.5's 64,402) and, on a file with recurrent state, a snapshot of it (20.2 MB for Qwen3.5-0.8B). On pi3 at a filled 4096 context, where Qwen3.5-0.8B's sketch was already at its edge without them (prose 3.20 and 2.90 tok/s in two runs against the exact head's 2.80), bench's lookup line, which holds both, runs slower with the sketch than without it |

## How it was measured

`~/pnmem/zmem.py` on each board: zbench.py's protocol (wait for 55 C, read
the file once, one discarded run, then N runs of `pinfer bench --no-warm
--draft 0 -c C`) with the memory sampled every 0.2 s: the process's VmRSS,
RssAnon, RssFile, VmSwap and major faults, MemAvailable, and
`/proc/vmstat`'s `workingset_refault_file` (a page of some file read back
after it was dropped) and `pswpin` (a page read back from swap), each put
in the bench phase its sample fell in. Both boards swap to zram, so a major
fault is either a swap-in, which costs a decompression, or a refault, which
costs a read from the SD card. Only the second is the thrash.

Less memory came from a balloon: `mmap` of N MiB, every byte written,
`mlock`ed and held for the whole configuration, under a memlock limit raised
by `sudo prlimit` for the harness's process alone. The boards' configuration
was not touched (piz2w keeps `gpu_mem=16`). A balloon of N does not take N
off MemAvailable, because the kernel first compresses other processes'
memory into zram, so past 70 MiB it moved what was available very little.
The scan is therefore read by what each run had available before it
started. "Headroom" below is that figure less the run's peak RSS, both in
MiB.

## The four files at full memory (piz2w)

zbench.py on the first tree with the rule (`185c3c0+room-wip2`: a 32 MiB
reserve and no drafter term, which decide these four the same way),
02:06-02:36, 1.0 GHz at every sample, 0x0 at both ends:

| | prefill | decode | prose | RSS, MiB | major faults | head |
|---|---|---|---|---|---|---|
| LFM2.5-230M | 64.3 | 11.80 | 14.90 | 189 | 0 | two-stage |
| LFM2.5-350M | 36.6 | 8.30 | 9.80 | 258 | 2 | two-stage |
| SmolLM2-135M | 67.9 | 12.40 | 12.30 | 159 | 0 | none to build |
| Granite 4.0-350m | 31.2 | 6.20 | 6.30 | 303 | 1 | exact, by the rule |

pinfer read 350-360 MB (334-343 MiB) available at load.

## The edge: LFM2.5-350M with its sketch forced (piz2w, m1, m2)

`-c 1024`, sketch forced (`PN_HEAD=sketch`) and exact (`PN_HEAD=exact`) at
each balloon, every run listed, the first of each three discarded by the
protocol:

| balloon | sketch: headroom, MiB | sketch prose, tok/s | sketch prose faults | exact prose, tok/s |
|---|---|---|---|---|
| 40 | +42, +32, +47 | 9.7, 9.7, 9.7 | 128, 0, 0 | 8.2, 8.1, 8.2 |
| 50 | +29, +29, +31 | 9.7, 9.7, 9.8 | 0, 0, 0 | 8.2, 8.2, 8.2 |
| 55 | +23, +28, +23 | 9.7, 9.8, 9.6 | 0, 0, 0 | 8.2, 8.2, 8.2 |
| 60 | +18, +16, +17 | 9.7, 9.5, 9.7 | 0, 0, 6 | 8.3, 7.8, 8.3 |
| 65 | +13, +20, +21 | 9.6, 9.7, 9.7 | 5958, 2, 0 | 8.3, 8.1, 8.2 |
| 70 | +4, +2, +12 | 9.7, 9.6, 9.6 | 3404, 8447, 0 | 8.3, 8.2, 8.3 |
| 75 | +1, +12, +3 | 9.7, 9.7, **5.9** | 5525, 0, 8635 | 8.2, 8.3, 8.2 |
| 80 | -1, +8, +8 | 9.7, 9.7, 9.7 | 624, 19, 1675 | 8.2, 8.3 |
| 85 | +1, +6, +1 | 9.7, 9.7, 9.3 | 2980, 2942, 9001 | 8.2, 8.3 |
| 90 | -2, +2, -7 | 9.6, 9.6, 9.7 | 5123, 3763, 874 | 8.3, **6.8** |

The sketch's peak was 255.5-257.6 MiB and the exact head's 238.7-239.1
throughout, and past 70 MiB of balloon what was available stayed at
250-269 MiB whatever the balloon. From 13 MiB of headroom down, most runs
took thousands of major faults in the prose stream, nearly all swap-ins,
and kept their speed, down to 7 MiB past the peak. Two did not: balloon
85's third run, at +1.3 MiB, read 27,049 pages of files back and fell to
9.3 tok/s, and balloon 75's third, at +2.9 MiB, read 39,815 back during its
64 prose tokens and fell to 5.9, under every exact run's. At 90 the exact
head's kept run lost too: 6.8 tok/s, 11,171 pages of files read back, the
clock at 600 MHz in some samples. Within a few MiB of the line the outcome
is a draw the kernel makes, not a threshold, and past it the board is short
whichever head runs.

## Granite 4.0-350m through the exact head as memory shrinks (piz2w)

`PN_HEAD=exact`, `-c 1024`, kept runs, 04:24-05:16:

| balloon | available, MiB | prose, tok/s | peak RSS, MiB | major faults |
|---|---|---|---|---|
| 0 | 339-341 | 6.2, 6.2 | 303 | 5, 0 |
| 10 | 323-328 | 5.9, 6.2 | 303 | 25, 3 |
| 20 | 319-321 | 6.2, 6.2 | 303 | 7, 0 |
| 30 | 286-311 | 6.2, 6.2 | 303 | 1, 5 |
| 43, as the board ships | 299 | 6.2 | 302 | 8 |

The exact head keeps this file's speed down to 286 MiB available, 17 MiB
under its own peak: MemAvailable leaves out the other processes' memory the
kernel can still compress into zram. The first run after the 43 MiB
balloon locked (discarded) paid for that once: 10,418 major faults, 123,012
pages of files read back, prefill 22.2 tok/s against 30.7.

## A filled context (m4)

piz2w, LFM2.5-350M, `PN_BENCH_PP=3900 bench -c 4096`, one run each,
04:56-05:10. Both runs reached 81 C and the sketch's touched 600 MHz, so
their speeds are only roughly comparable; the memory is the point.

| | available, MiB | peak RSS, MiB | anonymous past the cache and sketch | file past its hot part | prose |
|---|---|---|---|---|---|
| exact | 337 | 280 | 5.8 MB | 1.3 MB | 5.9 |
| sketch forced | 326 | 298 | 6.1 MB | 0.7 MB | 6.5 |

The sketch's run read 66,507 pages of files back during the prompt's two
fills (the file once over) and 9,400 during the prose, at 28 MiB of
headroom, with no cost the prefill line shows (30.4 against 30.5).

pi3, the same bench with a 3900-token prompt, 02:46-03:55, one run each:

| | available, MiB | peak RSS, MiB | prose faults | file refaults (all phases) | prose |
|---|---|---|---|---|---|
| Qwen3.5-0.8B exact | 767 | 680 | 0 | 103 | 2.80 |
| Qwen3.5-0.8B sketch forced | 764 | 751 | 3985 | | 3.20 |
| Qwen3.5-0.8B sketch forced, again | 770 | 750 | 1829 | 180,291 | 2.90 |
| MiniCPM5-1B exact | 769 | 661 | 0 | 70 | 2.90 |
| MiniCPM5-1B sketch forced | 753 | 714 | 80 | 165,485 | 3.20 |

A filled context holds what `pn_cache_bytes` counts: past the cache and the
sketch, Qwen3.5-0.8B held 12-14 MB of anonymous memory and 2 MB of the file
past its hot part, MiniCPM5-1B 6 MB and 10-12 MB (rows of its untied
embedding, which a token reads one of), and LFM2.5-350M (the Zero's table
above) 6 MB and 1 MB.
Qwen3.5-0.8B's sketch at 4096 was already at its edge here, before the
drafter: one run 14% ahead of the exact head, the other 4%, with the file
read back once.

## The drafter on a filled context (pi3, Qwen3.5-0.8B, m5)

`PN_BENCH_PP=3900 bench -c 4096 --draft 15`, one run each, 04:19-04:50:
the pp and prose lines fill the context, then the lookup line resets it
and drafts at its longest (bench's copy task) with the filled rows still
resident.

| | available, MiB | peak RSS, MiB | swap, MiB | major faults | prose | lookup |
|---|---|---|---|---|---|---|
| exact | 763 | 719 | 0 | 7 | 2.80 | **10.20** |
| sketch forced | 760 | 768 | 141 | 48,422 | 3.20 | 9.30 |

Through the exact head the lookup phase added 38 MiB (39.8 MB) of anonymous
memory to the filled context's 81 MiB: the drafter's sixteen rows and
snapshot, 36.1 MB, and the generator's own vocabulary-sized buffers. With
the sketch beside them the process outgrew what the board had: the kernel
compressed 141 MiB of it into zram, read 48,317 pages back and 7,612 pages
of files, and the lookup line ran 9% under the exact head's.

The same as a chat runs it, 04:47-05:00 and 05:03-05:12: `pinfer
qwen3.5-0.8b.pnf --raw --file P -c C -n N --temp 0`, P being bench's passage
repeated, so the model copies on and drafts long.

| `-c`, prompt + generated | | available, MiB | peak RSS, MiB | swap, MiB | major faults | file refaults | decode, tok/s |
|---|---|---|---|---|---|---|---|
| 4096, 3289 + 700 | exact | 754 | 718 | 1.7 | 921 | 336 | **8.7** |
| 4096, 3289 + 700 | sketch forced | 757 | 769 | 162 | 56,968 | 17,059 | 7.8 |
| 1024, 756 + 240 | exact | 766, 768 | 682 | 0 | 0, 3 | 425, 57 | 7.7, 7.6 |
| 1024, 756 + 240 | sketch forced | 758, 763 | 753 | 0 | 5, 5 | 1521, 124 | **7.8, 7.8** |

647 of 656 drafted tokens were accepted in both 4096 runs. Through the
exact head the 4096 run held 16.3 MB of anonymous memory and 1.9 MB of the
file past what the rule counts (the hot part of the file, the cache at
4096, the drafter's 36.1 MB): the largest anonymous rest measured, and
the reserve's figure. The file's pages past its hot part are not counted:
they belong to tensors a token reads one row of or none, and the kernel can
drop one for the price of reading that row again. With the sketch the kernel compressed 162 MiB of the process into
zram as the head went live at the end of the prompt, read 54,340 pages back
while it decoded, and the decode ran 10% under the exact head's. At 1024
the same generation fits with its sketch: peak 789.6 MB against the rule's
787.4, no swap.

## When the figure is read: Linux and Windows (the 9950X, no timing)

What "available" means once a file is mapped differs. A scratch program on
Windows 11 mapped granite-4.0-1b.pnf (1071 MB, already cached), read
`ullAvailPhys` (GlobalMemoryStatusEx), touched every page, read it again
and unmapped, five rounds: the touch took 963-990 MB off it and the unmap
gave it back. The same in Python under WSL2 (Linux 6.18) moved
MemAvailable by 0-11 MB. Linux counts a cached page as available whether or
not a process maps it; Windows stops counting it once it is in a working
set. So `pn_model_load` reads the figure before it maps the file
(`m->mem_avail`), where both mean what the system can give the model, its
file included, and the rule counts the file in its need. The context cap
(`pn_ctx_default`) and the picture budget (`pn_image_max_pixels`) still read
it after the prefault, so on Windows they count the file twice. They are
left as they are here.

## The rule as kept

`pn_head_plan` builds the sketch where the file's hot part, the cache at
the whole context, the sketch, the drafter at its longest ((PN_DRAFT_MAX +
1) rows of logits and a copy of the recurrent state) and a 16 MiB reserve
fit what was available as the file was mapped. Otherwise the exact head
runs, and a line at load gives the sum and the context at which it would
fit. The final tree (`185c3c0+room-final`) on pi3, 05:16-05:32, no
`PN_HEAD`, one run each:

| | `-c` | MB needed | MB available | head | prose |
|---|---|---|---|---|---|
| LFM2.5-230M | 1024 | 218 | 779 | two-stage | 16.3 |
| LFM2.5-350M | 1024 | 288 | 793 | two-stage | 10.8 |
| Granite 4.0-350m | 1024 | 376 | 806 | two-stage | 8.0 |
| MiniCPM5-1B | 1024 | 680 | 805 | two-stage | 4.2 |
| Qwen3.5-0.8B | 1024 | 787 | 809 | two-stage | 3.6 |
| MiniCPM5-1B | 4096 | 756 | 808 | two-stage | 4.2 |
| Qwen3.5-0.8B | 4096 | 824 | 811 | exact | 3.1 |

`chat` with no `-c`, the same binary, one load each, 06:10-06:12:
`pn_ctx_default` gave the two LFM2.5 files the 8192 they want and Granite,
MiniCPM5-1B and Qwen3.5-0.8B its 4096 floor ("this is the floor, so a long
reply may swap"); `serve` gives all five 4096, its own base or the same
floor. Every
file but Qwen3.5-0.8B built its sketch there. Qwen3.5-0.8B's line at load
read "come to 824 MB, and 789 MB is available (at -c 1024 it fits)", and in
the table's run, with 811 available, "(at -c 2816 it fits)". So on this
board a chat with that file at its default context gives up what the
sketch was worth on a short one, 3.6 against 3.1 tok/s prose above, to keep
a filled context with the drafter off the sketch's 7.8 (m5).

The same arithmetic on README's 4 GB Pi 5 table, at the context `serve`
gave each file and the 3.83 GB low end of that day's figure, leaves every
sketch in, K2-Horizon-3.7B the closest at 80 MB to spare (desk check, not
run). More generally, `pn_ctx_default` keeps 400 MiB (419.4 MB) past the
whole file and the KV cache at whatever context it picks, and what this
rule counts past those (the sketch, the drafter's rows, the recurrent state
twice, live and the drafter's copy, and the reserve, less the part of the
file it does not count as hot) is at most 128.6 MB over the 37 files in
`models/` that have a sketch: Llama-3.2-3B's 103.6 MB sketch, 8.2 MB of
rows and the 16.8 MB reserve (the desktop's avx2 build, desk check). So at
any context that cap picks above its floor the sketch fits, and the exact
head is left to boards where the cap sits at its 4096 floor, as every file
does on the Zero 2 W and the three larger ones on this board, and to a
`-c` past what the cap would give.

The final tree on piz2w, 05:53-06:27, no `PN_HEAD`: zbench.py, README's
protocol at `-c 1024`. The clock read 800 MHz in some of the 230M's samples
and 1.0 GHz in all the others, and `get_throttled` was 0x20000 at both ends
of every file, a capping that happened before this run. Major faults are
the most in any of the three kept runs.

| | prefill | decode | prose | RSS, MiB | major faults | head |
|---|---|---|---|---|---|---|
| LFM2.5-230M | 64.1 | 11.90 | 14.90 | 189 | 0 | two-stage |
| LFM2.5-350M | 36.3 | 8.30 | 9.80 | 258 | 1 | two-stage |
| SmolLM2-135M | 68.5 | 12.40 | 12.40 | 159 | 2 | none to build |
| Granite 4.0-350m | 31.3 | 6.30 | 6.30 | 303 | 189 | exact, by the rule |

At `-c 1024` Granite's sum is 376 MB, against the 350-360 MB available at
the first table's loads and 358 at the chat line below. `chat` with no
`-c` gives it the 4096 floor, and its line at load reads "the cache
at 4096 tokens (119.3) ... come to 464 MB, and 358 MB is available (-c sets
the cache)": at that context the file and the cache alone, 411 MB, are more
than the board has, as the context line before it says ("this is the
floor, so a long reply may swap"). The 350M builds its sketch at chat's
4096 here.

The 350M at `-c 4096` with the board as it ships stood in for by 43 MiB
locked, `zmem.py`, one run each, 06:22-06:26:

| balloon | available, MiB | pinfer's MB needed / available | head | prose | peak RSS, MiB | major faults |
|---|---|---|---|---|---|---|
| 0 | 331 | 326 / 347 | two-stage | 9.70 | 258 | 14 |
| 43 | 298 | 326 / 313 | exact | 8.30 | 239 | 0 |

So on a Zero 2 W as it ships, `chat` and `serve` with the 350M at their
default context take the exact head, 14% under the sketch's prose on a
short run, and the line at load reads "(at -c 2816 it fits)"; with
`gpu_mem=16` the sketch stays. As with Qwen3.5-0.8B on pi3, that is the
whole context being counted for a chat that may never fill it.

## Verdicts

- **m1 refuted in its number.** The sketch kept its speed much nearer the
  edge than 10-20 MB: in all but two of the sixteen runs with 13 MiB of
  headroom or less, down to 7 MiB past its peak, it read 9.6-9.7 tok/s, and
  the thousands of major faults it took there were mostly swap-ins the
  prose line does not show.
  The edge is a few MiB wide and a matter of chance inside it. It belongs
  to the board's state as much as to the board: Granite's exact head held
  its speed 17 MiB under what MemAvailable promised while the kernel still
  had other processes to compress.
- **m2 confirmed where the edge was crossed, and not only for the
  sketch.** Balloon 75's third run read 5.9 tok/s, under the exact head's
  8.2-8.3 at the same balloon, and balloon 85's third lost a little (9.3)
  and still led it; at 90 the sketch's three runs held and the exact head's
  kept run fell to 6.8.
- **m3 refuted for the large vocabularies.** The rest was 12-16 MB of
  anonymous memory on Qwen3.5-0.8B and 6 MB, plus 10-12 MB of embedding
  rows, on MiniCPM5-1B; under 10 MB only on LFM2.5. The reserve is 16 MiB,
  the largest anonymous rest measured, not the 32 the first tree guessed.
- **m4 confirmed for the cache**: a filled 4096 context held what
  `pn_cache_bytes` counts and 6-16 MB more, on three files. Where the rule
  without the drafter built a sketch at 4096, filling the context cost
  nothing measurable on piz2w's LFM2.5-350M and put pi3's Qwen3.5-0.8B at
  its edge.
- **m5 confirmed.** With the drafter on a filled 4096 context Qwen3.5-0.8B's
  sketch lost to the exact head on pi3: 9.30 against 10.20 on bench's lookup
  line, 7.8 against 8.7 generating as a chat does. The rule counts the
  drafter at its longest; with it that file runs exact at 4096 on pi3 and
  keeps its sketch at 1024, where the same generation fits.

# 2026-10-26 — the sketch against the rows the cache has written (piz2w, pi3)

Tree: `be10e23` plus a change to `core/head.c`'s rule. The sketch's room
counts the cache's rows as they are written, a mark that only grows,
instead of the whole context at load. Where the mark leaves the sketch no
room it is freed for good, checked as a chunk is about to write its rows,
with 4 MiB (`PN_HEAD_EDGE`) kept short of the line. A drafter is counted
once a generator that drafts says what it holds, before its first token.
Not a kernel change.

Why: `be10e23` counted the whole context at load, so at the 4096 that
`chat` and `serve` give on these boards two setups whose short chats fit
lost their sketch: Qwen3.5-0.8B on pi3, prose 3.6 to 3.1 tok/s, and
LFM2.5-350M on piz2w as it ships, 9.7 to 8.3 (the entry above). The margin
is that entry's edge table: all 21 runs with 4 MiB or more between their
peak and what was available held the sketch's prose speed, and two of the
nine with less lost it.

## Hypotheses, written before measuring

| | |
|---|---|
| d1 | The two setups get their sketch back on a short run at `-c 4096`: bench's prose on pi3's Qwen3.5-0.8B at 3.5-3.7 tok/s (exact 3.1), and on piz2w as it ships (43 MiB locked) LFM2.5-350M's at 9.6-9.8 (exact 8.3). Both have room for thousands of rows there without a drafter: about 3800-5600 for Qwen at 789-811 MB available, about 3000 for the 350M at 313 |
| d2 | A generation that runs past the line lets the sketch go before the rows that cross it are written: over the same run, its major faults are within the exact head's and its decode is no slower than the exact head's. One that starts past the line (pi3's Qwen3.5-0.8B on the 3289-token prompt, drafter on) never builds the sketch and reads the exact head's 8.7 |
| d3 | Granite 4.0-350m on piz2w at `-c 1024` (`gpu_mem=16`) still runs exact under README's protocol: its room ends at 200-550 rows, and bench's lines before the head line write 590 or more; prose 6.2-6.3 |
| d4 | README's protocol is unchanged elsewhere: on piz2w the 230M and the 350M keep their sketch at `-c 1024` and read their 14.9 and 9.8; on pi3 the five files at `-c 1024` keep theirs |

## Results at the 4 MiB edge

The boards ran `d3a7575` (`be10e23`'s engine) with this change, labelled
`185c3c0+room-dyn1` on them, 08:28-09:40. One run each unless "kept": then
two under one balloon, the first discarded. Faults are the process's major
faults over the run, swap its peak VmSwap; MB are 10^6 bytes, MiB from
`/proc`.

- **d1 confirmed.** pi3, Qwen3.5-0.8B, bench at `-c 4096`: prose 3.60
  two-stage, "the sketch fits beside any of the cache's 4096 rows; at its
  584 so far, 749 MB counted of 803 available", against 3.10 exact (the
  clock dipped to 600-1400 MHz in both). piz2w as it ships, LFM2.5-350M:
  9.60, room for 3602 of 4096 rows (283 MB at 584, of 320), against 8.20.
- **d3 confirmed.** Granite on piz2w at `-c 1024`: "exact, no room for its
  29.7 MB sketch", room for 485 rows, 361 MB counted at 584 of 358; prose
  6.30, 30 faults. Under zbench below, 6.20.
- **d4 confirmed.** zbench on piz2w at `-c 1024`, 08:41-09:11, against the
  README rows: 230M 64.3 / 11.80 / 14.80 (64.3 / 11.9 / 15.0), 350M 35.6 /
  8.40 / 9.80 (36.5 / 8.3 / 9.8), SmolLM2-135M 68.2 / 12.50 / 12.20 (68.5 /
  12.4 / 12.5; its kept runs 10.8-12.5, the clock at 600 MHz in some
  samples), Granite 30.8 / 5.90 / 6.20 (30.7 / 6.1 / 6.3), the same RSS.
  pi3 at `-c 1024`, one run each: all five two-stage, prose 16.5, 10.8,
  8.0, 4.1 and 3.6.
- **d2 rejected as written.** The sketch went before the line, but the
  kernel began to swap before the sketch went, and only in the first run
  of a configuration:

| pi3, Qwen3.5-0.8B, `-c 4096` | head | run | faults | swap, MiB | short of available at the first swap | decode | prefill |
|---|---|---|---|---|---|---|---|
| prompt1k, 2400 tokens | rule | first | 10,684 | 70 | 16 MiB | 9.40 | 16.6 |
| | exact | first | 40 | 0 | - | 9.40 | 17.3 |
| | sketch forced | first | 58,623 | 133 | 5 MiB | 9.20 | 16.5 |
| prompt1k, 1200 tokens | rule | first | 13,776 | 25 | 20-23 MiB | 9.20 | 15.7 |
| | rule | kept | 75 | 0 | none, to 3 MiB | 9.60 | 16.5 |
| | exact | first, kept | 16, 0 | 0 | - | 9.50 | 17.7 |

  The rule let the sketch go at 3 MiB short of what was available (about
  row 1560 of the 2400-token run): the count held to within a MiB of the
  process. The copy is 98% drafted, its drafts verified through the exact
  head (20 of 2400 tokens went through the sketch), so the sketch sat cold
  and the kernel took it to zram, and decode did not move. On piz2w as it
  ships, prompt1k stops after 140 tokens, 913 rows, short of its line: the
  first runs after a balloon was locked took 9,159 faults with the rule
  and 76 exact, the kept ones 0 and 0, decode 9.5 against 9.0 and prefill
  34.2 against 34.5. Filled (prompt.txt, 3359 tokens) the line falls inside
  the prompt and the sketch is never built: 0 faults kept, decode 14.7
  against 15.5 exact (89 of 93 tokens drafted); on pi3, 8 faults and 8.60
  against the 8.7 d2 expected.
- **serve.** pi3, `zserve.py` with prompt1k and requests of 64, 2400 and 64
  tokens: the 2400-token request's log line reads "head exact from row
  2094", and it decoded at 3.56 tok/s where the chat decodes the same 2400
  tokens at 9.40. The full snapshot the server holds is not counted, so the
  process ran past what was available until row 2094.

## d5, written before measuring it

The edge goes to 20 MiB, past the 10-16 MiB at which the first runs above
began to swap (and the 13 MiB inside which `be10e23`'s bench runs took
thousands of faults with their prose intact, m1 above). A generator tells
the head what its drafter holds as the block grows, two rows of logits in
a chat that only probes and sixteen in one that copies, instead of sixteen
from its first token. serve counts its full snapshot (the next commit).
The boards' tree is `d3a7575+room-dyn2`, the same binary on both (md5
08f93e8022b0).

| | |
|---|---|
| d5a | d1 still holds: pi3's Qwen3.5-0.8B keeps its sketch under bench at `-c 4096` (prose 3.5-3.7, room for about 2700-3100 rows), and piz2w's 350M as it ships (9.5-9.8, about 2200) |
| d5b | On pi3, generating past the line, the first run of a configuration takes faults within a few hundred of the exact head's, swaps nothing and decodes no slower: the copy (prompt1k, 1200 tokens), whose first long draft takes the room, and prose (the first 450 words of prompt.txt, 900 tokens on), which crosses at about 1000 rows |
| d5c | On piz2w as it ships, a conversation with serve that runs past the line (about 2200 rows) takes faults within a few hundred of the exact head's and decodes no slower; the request log says the row once |
| d5d | serve on pi3 decodes the 2400-token request at the chat's 9.2-9.6 tok/s |
| d5e | Granite on piz2w at `-c 1024` runs exact from load, with its line at load, prose 6.2-6.3; the 230M and the 350M keep their sketch at `-c 1024` |

## Results for d5, 09:45-10:20

- **d5a confirmed on pi3**: prose 3.60 two-stage against 3.10 exact, "the
  sketch fits beside 3014 of the cache's 4096 rows; 766 MB counted at the
  584 written so far, of 796 available". **Rejected in practice on piz2w
  as it ships**: the sketch was kept (room for 1321 and 2028 rows at 309
  and 317 MB) and read 3.70 in the first run after the balloon was locked
  (18,400 faults) and 8.10 in the kept one (9,864, 27 MiB swapped), against
  the exact head's 7.60 and 7.40 (2,158 and 1,750) in the same window. The
  board itself had slowed: the exact head read 8.20 with 10 faults in d1's
  window three hours before.
- **d5b**: pi3, the copy. The first run swapped up to 129 MiB and took
  30,399 faults as the sketch was built at its first decode token, toward
  19 MiB short of what was available; the kept run took 123 and exact 232, decode 9.5 all
  three. The sketch went at the first long draft, as the drafter's block
  grew. The prose run copied its passage (399 of 479 tokens drafted), so it
  went there too, near row 530: 3 and 0 faults, decode 4.4.
- **d5c rejected.** piz2w as it ships, `zsession.py`, the rule's head
  against exact (MiB of swap, tok/s):

| turn | rows | rule: faults | swap | decode | exact: faults | swap | decode |
|---|---|---|---|---|---|---|---|
| 1 | 459 | 4,770 | 13.9 | 9.25 | 556 | 7.6 | 7.57 |
| 2 | 858 | 8,490 | 26.8 | 7.57 | 1,779 | 4.9 | 6.99 |
| 3 | 1223 | 48,356 | 29.4 | 3.42 | 0 | 0.2 | 6.41 |
| 4 | 1574 | 35,367 | 32.0 | 2.19 | 1 | 0.2 | 7.78 |
| 5 | 1922 | 14,348 | 33.4 | 7.81 | 10,304 | 15.4 | 9.38 |
| 6 | 2270 | 5,616 | 11.9 | 9.09 | 9,786 | 22.2 | 8.33 |
| 7 | 2620 | 28,646 | 26.4 | 4.07 | 25,386 | 21.1 | 3.79 |
| 8 | 2960 | 21,666 | 23.6 | 4.83 | 25,870 | 32.3 | 2.81 |
| 9 | 3308 | 31,931 | 33.5 | 2.31 | 30,769 | 35.2 | 2.19 |
| 10 | 3650 | 36,383 | 27.9 | 2.96 | 37,292 | 41.7 | 2.05 |

  The request log said "head exact from row 1868", once, in turn 5. Two
  findings: with the sketch the board swapped from the first turn, about
  50 MiB short of what was available at load, and lost to the exact head
  from turn 3, a thousand rows before the line; and past 2600 rows the
  exact head thrashes too. The board as it ships cannot hold the 350M's
  4096-row context in a server whatever the head does.
- **d5e**: Granite at `-c 1024` runs exact from load, with "the head runs
  exact: with its 29.7 MB sketch, the file (291.6 MB), the cache before its
  first row (1.8) and the rest (37.7) come to 361 MB, and 359 MB is
  available"; prose 4.60 in one run with 4,268 faults, in the slow window.
- **d5d** not measured: the 4 MiB tree's serve result was enough to count
  the snapshot, and the run was stopped for the next tree.

## d6, written before measuring it

The edge goes to 32 MiB, which puts the line before turn 2's end in the
conversation above and keeps bench's 584 rows inside it on both boards. A
drafter is counted at its longest again, from its first token: counted as
its block grew, the copy built the sketch only to free it at its first
long draft, and the build was what swapped 129 MiB. The boards' tree is
`d3a7575+room-dyn3`, md5 3f48296a376b on both.

| | |
|---|---|
| d6a | bench keeps the sketch at `-c 4096`: on pi3 with room for about 1990 rows, on piz2w as it ships for about 900-1200, prose ahead of the window's exact head |
| d6b | On pi3 a chat with the drafter, which holds 16 rows and the state (36 MB) beside a 73 MB sketch, has no room at its first token: the sketch is never built (no shortlist in the tail), faults as the exact head's |
| d6c | piz2w as it ships, the same conversation: the sketch goes in turn 2, near row 600-850; turns 3-6 read within the exact session's |
| d6d | serve on pi3: exact from the first request, said once, and the 2400-token request at the chat's 9.2-9.6 tok/s |
| d6e | Granite at `-c 1024` with `gpu_mem=16`: exact from load with its line; the 350M keeps its sketch there |

## Results for d6, 10:14-10:51

A login on piz2w starts about 30 MiB of processes (`systemd --user`,
`sd-pam`, a session `dbus-daemon` and two `sshd-session`s) when no other
session holds them, and the polls above logged in every 20-90 s. From
10:38 one connection was held open for the polls; the runs after it are
marked "held".

- **d6a confirmed.** pi3, bench at `-c 4096`: two-stage, prose 3.60, "the
  sketch fits beside 2616 of the cache's 4096 rows; 779 MB counted at the
  584 written so far, of 804 available". It was the first run after the
  board compiled the tree: 48,748 of its 64,627 faults read the file back
  in the prefill, and it swapped 61 MiB; the prose held. piz2w as it ships,
  held: two-stage both runs, room for 851 and 736 rows (315 and 314 MB),
  prose 9.70 and 9.70 with 1,301 and 4 faults, against the exact head's
  8.30 and 8.20 with 0 and 0. Before the connection was held one load had
  room for 325 rows (309 MB): exact, 8.30.
- **d6b confirmed.** pi3, the copy: the sketch was never built, 43 and 1
  faults, decode 9.50 and 9.60, anonymous memory the exact head's 94.9 MiB.
- **d6c confirmed.** piz2w as it ships, the same conversation (polled):

| turn | rows | rule: faults | swap | decode | exact: faults | swap | decode |
|---|---|---|---|---|---|---|---|
| 1 | 459 | 6 | 0.0 | 9.30 | 1 | 0.0 | 8.11 |
| 2 | 858 | 3,419 | 6.6 | 7.29 | 1 | 0.0 | 6.98 |
| 3 | 1223 | 475 | 2.2 | 6.78 | 4,732 | 9.1 | 6.57 |
| 4 | 1574 | 1 | 0.3 | 8.19 | 425 | 1.5 | 7.63 |
| 5 | 1922 | 4,579 | 12.4 | 13.21 | 2,249 | 10.9 | 10.90 |
| 6 | 2270 | 17,369 | 21.1 | 4.18 | 5,909 | 14.7 | 9.32 |
| 7 | 2620 | 18,503 | 20.4 | 3.07 | 43,323 | 34.6 | 2.26 |
| 8 | 2960 | 23,278 | 28.1 | 3.09 | 25,058 | 26.9 | 4.50 |
| 9 | 3308 | 26,861 | 24.9 | 2.69 | 28,790 | 22.5 | 2.72 |
| 10 | 3650 | 41,851 | 46.9 | 1.93 | 27,415 | 25.7 | 3.37 |

  "head exact from row 524", in turn 2. Turns 1-5 took 62.2 s of decode
  against the exact head's 67.9; from turn 6 both heads are exact and both
  swap, the one or the other first.
- **d6d confirmed.** serve on pi3: "head exact from row 0", in the first
  request's line only; the 2400-token request decoded at 9.62 tok/s (3.56
  on the 4 MiB tree).
- **d6e confirmed.** Granite at `-c 1024`, held: exact from load ("the
  sketch, the file (291.6 MB), the cache before its first row (1.8) and the
  rest (50.3) come to 373 MB, and 361 MB is available"), 31.1 / 6.10 /
  6.20 tok/s at 303 MB with 7 faults; its polled run in the slow window
  read 2.80. LFM2.5-350M at `-c 1024`: two-stage, prose 9.30, "fits beside
  any of the cache's 1024 rows; 312 MB counted at the 584 written so far,
  of 360 available", so room to about 4490 rows (4140 under `chat`'s
  drafter).

## Verdicts

- Counting the rows as the cache writes them gives a short run its sketch
  back where the whole context took it: bench's prose at `-c 4096` is 3.60
  against 3.10 on pi3's Qwen3.5-0.8B and 9.70 against 8.20 on piz2w's
  LFM2.5-350M as it ships.
- The edge is the kernel's, not bench's. A context that keeps growing was
  swapped from 16-23 MiB short of what was available on pi3, in the first
  run of a configuration, and about 50 MiB short on piz2w as it ships in a
  conversation with serve, where 4 MiB had been enough for a bench run.
  32 MiB keeps every measured case clear, and puts piz2w as it ships within
  a few hundred rows of the line at `-c 4096` (325-914 rows of room over
  four loads).
- A drafter counted as its block grows is a trap in a copy: the sketch is
  built for its first token and freed at its first long draft, and the
  build was what swapped 129 MiB. Counted at its longest from the first
  token, the copy never builds it.
- serve's snapshot belongs in the count: uncounted, it cost pi3's server
  63% of its decode.
- Not this change's to fix: piz2w as it ships holds the 350M's 4096-row
  context in a server only to about 2300 rows, through either head. The
  4096 floor of `pn_ctx_default` is more than that board holds, as it is
  for Granite.
- "Clear" above is of a fault storm, not of every fault. The run at 32 MiB
  nearest the kernel's edge, d6c's turn 2, took 3,419 faults and swapped
  6.6 MiB with the rule where the exact head took 1 and none, and decoded
  at 7.29 tok/s against 6.98.

# 2026-10-26 — the default context on a headless Zero 2 W (piz2w)

Tree: `26fa697`. Its `pn_ctx_default` weighs 4096, and anything under it,
on the terms the head's sketch is weighed on, down to 1024 (`core/model.c`).
Not a kernel change. The board now runs headless (`docs/headless-zero.md`,
the display driver kept), which gives it 6-8 MB more available with
`gpu_mem=16` than the entries above had. The as-shipped board is stood in
for by a balloon that brings MemAvailable, read idle, to the 286 MiB the
stock board had after boot (2026-10-25).

## Hypotheses, written before measuring

| | |
|---|---|
| r1 | With `gpu_mem=16`, the 230M, the 350M and SmolLM2-135M get 4096 with no line. Granite 4.0-350m gets 1024, with the line's "may swap" and room for a few hundred rows |
| r2 | A conversation with serve at Granite's 1024 runs to its last turn with no fault storm: hundreds of faults a turn at most, a few MiB of swap at most, decode near bench's 6.2 |
| r3 | Granite's bench at `-c 1024` (README's ‡ row) ends exact in every run, prose 6.2-6.3, whether or not a load has the room to start with the sketch |
| r4 | As it ships, the 350M gets 1024-2048, Granite 1024 with "may swap", and the 230M and SmolLM2-135M 4096 |
| r5 | As it ships, a conversation with the 350M at its default runs to its last turn with no fault storm, and one with Granite at its 1024 has no turn below 4 tok/s |
| r6 | As it ships, Granite's bench at `-c 1024` reads about 6.2 with faults in the tens (6.2 and 8 on 2026-10-26, untrimmed with 43 MiB locked). The 350M keeps its sketch there on most loads, prose ahead of the exact head's |
| r7 | At the old default, 4096, Granite with `gpu_mem=16` swaps past about 1000-1500 rows, and the 350M as it ships past about 2300, as d6c's did |

## Results, 13:28-15:07

`26fa697` was built on the board (md5 e02b513a3246, the same binary as
pi3's). The round ran over one held ssh connection. MB are 10^6 bytes, as
pinfer prints them; MiB and kB are `/proc`'s, and its kB is KiB.

- **r1 confirmed, except "with no line".** A one-shot run starts from the
  command line's 8192, so it prints what fits: "context 4096, not 8192: ...
  4096 fits beside the 0.16 GB of the file a token reads". That's the 230M;
  the 350M reads 0.23 and SmolLM2-135M 0.15, at 342-353 MB available.
  Granite 4.0-350m gets 1024, with room for 589 rows at 367 MB, and for 508
  under serve at 365 MB.
- **r2 confirmed.** serve at Granite's 1024 ran qa, code and table to 164,
  482 and 901 rows, each reply ended by the model. Decode read 6.46 / 6.56 /
  6.61 tok/s, with no major fault and nothing swapped; VmRSS was at most
  316.7 MiB. The first request's line says "head exact from row 0".
- **r3 confirmed.** Granite's bench at `-c 1024` ran exact from load in all
  four runs ("come to 373 MB, and 362-367 MB is available"). The kept runs
  read 30.9-31.1 / 6.30 / 6.20-6.30 tok/s at 303 MiB, with 0 major faults
  (4 in the discarded run).
- **The as-shipped stand-in: 67 MiB.** It was sized against the idle
  reading, right after r3's runs.
  - With nothing locked the board read 350.3 MiB, against 333 at the fresh
    boot.
  - Then 64 MiB read 291.1, 69 read 284.1 and 67 read 279.8: the baseline
    fell as it was measured, and the size stopped at 67.
  - With 67 MiB held, the idle readings over phase B were 276.6-286.9 MiB.
    pinfer read 281-301 MB at load, where the old 43 MiB stand-in read
    313-317.
- **r4 confirmed at 67 MiB.** The 230M and SmolLM2-135M get 4096. The 350M
  gets 1024, with room for 217 rows at 293 MB. Granite gets 1024 with room
  for 0 rows at 300 MB. Both heads run exact from load: 305 MB against 293,
  and 373 against 300.
- **r5 at 67 MiB: half rejected.**
  - serve at the 350M's 1024 (room for 6 rows at 290 MB) ran three turns to
    690 rows at 8.24 / 8.28 / 7.38 tok/s, with 128 / 0 / 0 major faults and
    at most 0.9 MiB swapped.
  - Granite at its 1024 (room for 0 rows at 296 MB) ran three turns to 901
    rows at 5.01 / 0.58 / 0.26 tok/s, with 3,016 / 183,090 / 424,517 faults
    and up to 33.3 MiB swapped: a fault storm from turn 2.
- **r6 rejected at 67 MiB, for both files.**
  - Granite's bench at `-c 1024` ran exact from load in all four runs (373
    MB against 281-300). The kept runs read 27.7-28.7 / 2.5-4.6 / 1.5-2.3
    tok/s, with 37,504-40,903 major faults and 22.6 MiB swapped. The clock
    fell to 600 MHz in samples, waiting on the card.
  - The 350M's bench ran exact from load in all four runs (305 MB against
    286-290), so the sketch was never built. The kept runs read 36.4 / 8.30
    / 8.30 tok/s at 239 MiB, with 0-5 faults (583 in the discarded run).
    Forced exact, the same.
- **r7, Granite: it swaps later than predicted.** serve at `-c 4096`,
  `gpu_mem=16`, headless, no balloon. The prompts went round one and a half
  times before the next would have overrun the 4096: twelve turns to 3533
  rows, each reply ended by the model.
  - Turns 1-5 ran to 1593 rows at 6.2-6.7 tok/s (9.7 on the edit, which the
    drafter copies), with 722 major faults in turn 1, then 98, then none.
  - Turn 6, at 1892 rows, took 2,376 faults and swapped 5.2 MiB.
  - From 2766 rows it was a storm: 120,567, 285,375 and 147,325 faults in
    turns 10-12, decode 3.67, 1.20 and 0.72 tok/s, up to 98.4 MiB swapped.
  - The line puts this board's room at 508-589 rows. The kernel's edge came
    about 1100-1300 rows later, about the 48 MiB the line keeps in hand. So
    1024 sits about 600 rows inside it.
  - r7's 350M half (at 4096 as it ships) was not run: the round was
    stopped there for the calibration below. The step ran for about 30 s
    beside the calibration's first start, whose one reading is discarded.
- **Calibration, on `pinfer.old` (md5 42d7d69ba345).** That build always
  builds the sketch, as the build the stock board was read with did. The
  350M ran README's protocol at `-c 1024`; the stock board took 2849 major
  faults a run there (2026-10-25).
  - Under 67 MiB (idle 278.8 MiB, 285,484 kB, with it held): two-stage in
    every run. The kept runs read 36.5 / 8.30 / 9.70 tok/s at 258 MiB, with
    0-4 faults (1,340 in the discarded run).
  - Under 55 MiB, the hardware's difference (48 MiB of GPU memory and the
    trim's 7; idle 288.2 MiB, 295,072 kB): 36.3 / 8.30 / 9.70, with 0
    faults in all four runs.
  - Neither comes near 2849, so phase B was not rerun at 55, and README's
    as-shipped figures rest on 67. By the idle reading 55 is the nearer, at
    288.2 MiB against the stock board's 286.
- **Correction to this file's first entry for 2026-10-26** ("the head's
  sketch against the memory the board has"). Its "about 329 MiB available
  after boot" and its units note are wrong.
  - The 329 was MemAvailable, 329,560 kB, read as kB/1000. That is 321.8 MiB
    and 337.5 MB; `free -m` read 323 MiB at the time.
  - The stock board's 286 is `free -m`'s MiB, 299.9 MB.
  - So the 43 MiB stand-in was a difference between two units. In MiB
    throughout it would have been 37, and by the hardware it is 48 MiB of
    firmware memory.
  - README's ‡ note had the same mistake, and is corrected with this entry.

## Verdicts

- With `gpu_mem=16` on the headless board, Granite gets 1024 and a chat at
  that 1024 runs clean: no major fault, 6.5-6.6 tok/s. At the old 4096 the
  same chat swapped from about 1900 rows and stormed from about 2750.
- The line's room on that board (508-589 rows) is short of the kernel's edge
  by about 1100-1300 rows, the 48 MiB the head keeps in hand. 1024 sits
  about 600 rows inside the edge.
- As it ships (67 MiB), Granite cannot hold its exact head: it keeps
  318 MB resident against about 300 MB available. It storms from its second
  turn under serve and reads 1.9 tok/s of prose under the protocol, so it
  needs `gpu_mem=16`. The 350M runs exact at 1024 and stays clean.
- The 32 MiB edge costs the 350M its sketch as it ships, even on a run as
  short as bench's: 8.30 tok/s of prose against 9.70 on the build that
  always builds the sketch, which took at most 4 faults.

# 2026-10-27 — the conv's scalar tail as fmaf

Not a speed change. tests/kcheck.c's conv case now holds a split of the
channels, run at every position, to the whole run bit for bit
(backend/neon-dp/CLIMB.md, the same date, says why its first form could
not fail). On the Spark, with the tail as it stood (`y += w[r] * hist[r]`
under -ffp-contract=fast), gcc 13's build failed it, 3 values, the same
pattern as avx2's gcc 15 down to its first value (backend/avx2/CLIMB.md,
the same date);
clang 18's passed. With the tail as `fmaf(w[r], hist[r], y)`, which is
the group's vfmaq one channel at a time, both pass.

The engine had been lucky, as avx2's was: gcc 13's pinfer, neon backend,
writes Qwen3.5-0.8B's paragraph logits as c9851b3d2f011da8 at -t 1, 2, 4
and 8, with the old tail and with fmaf. Measured on the Spark's X925 and
A725 cores, not on a Pi 4 or a Pi 3. Not timed: the tail is a few channels
of a thread's piece.
