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
