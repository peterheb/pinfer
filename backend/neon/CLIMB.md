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
