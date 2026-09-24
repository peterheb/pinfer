# backend/neon — the climb

Every number a change to `kernels.c` had to show before it was kept, and the
ones that are still missing. The rule is `tests/climb.sh`'s: a change is kept
only if it moves `bench` on a real file by more than the run-to-run spread, not
if it looks better in the source. Rejected hypotheses stay in the log — they
are the cheapest thing to hand the next person.

## The boards

| | Pi 400 (`pi4`) | Pi 3 (`pi3`) | Pi 5 (`syl-demo`) |
|---|---|---|---|
| cores | 4 x Cortex-A72 | 4 x Cortex-A53 | 4 x Cortex-A76 |
| ISA | ARMv8.0, `fp asimd` | ARMv8.0, `fp asimd` | ARMv8.2 + dotprod + fp16 |
| RAM | 4 GB | 905 MB | 8 GB |
| gcc | 12.2 | 14.2 | 14.2 |
| `membw` peak | **3.65 GB/s** | **2.60 GB/s** | 13.4 GB/s |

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
