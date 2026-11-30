# backend/neon-dp — measurement log

Board: Raspberry Pi 5, 4 GB, 4x Cortex-A76 @ 2.4 GHz, Debian 6.18, gcc 14.2.
Model: `models/minicpm5-1b.pnf` — MiniCPM5 1B, official Q4_K_M repacked,
802.6 MB on disk.

## Reading absolute prefill numbers across boards (2026-09-16)

**Every within-board before/after delta in this file is unaffected by what
follows, which is most of what is in it.** But an *absolute* prefill figure
carries the compiler that produced it, and the boards here do not agree:
before `PN_PANEL_SDOT4` landed, a gcc 12 build ran prefill **7.3-8.6% faster**
than a gcc 14 build of the same source, bit-identical output, the whole
difference in one basic block's instruction order. See "gcc 12.4 against
gcc 14.2" at the end of this file.

So: absolute prefill from **pi5c** (gcc 12.2) and the **8 GB board** (gcc 12)
runs ~8% ahead of the same tree on **syl-demo** (gcc 14.2), and the sections
"Granite 4.2-3B on a Pi 5", "Attention on Granite 4.2-3B", "Attention on
Spark-X2.5 4B: h4b" and "Qwen3.5-4B: a vector SiLU and an fp16 delta state"
are gcc-12 numbers. Decode is not affected — it did not move in any window
(t = +0.8 to +1.2) — so **decode ceilings and every "% of ceiling" claim
stand as written**.

## Byte budget (what decode actually reads)

The bench line "weights: 803 MB read per token" counts the whole tensor
payload. A decode step does not read the embedding matrix — it reads one row
of it — so the traffic that sets the speed limit is:

| tensor group | type | MB |
|---|---|---|
| lm_head | q8_0 | 213.1 |
| w_gate + w_up | q4_1 | 212.4 |
| w_down | q8_0 + q4_1 | 143.3 |
| wq + wo | q4_1 | 94.4 |
| wk + wv | q4_1 + q8_0 | 13.8 |
| norms | f32 | 0.2 |
| **read per token** | | **677.3** |
| embedding (one row per token) | q4_1 | 125.3 |

677.3 MB is the number to divide the memory ceiling by. Dividing 803 instead
understates the kernel by 19% and makes the acceptance target look
unreachable.

## Ceiling and where the kernel sits

`tests/membw` on a quiet board:

| threads | GB/s |
|---|---|
| 1 | 13.14 |
| 2 | **13.22** |
| 3 | 12.71 |
| 4 | 12.16 |

Two readers saturate this memory system and four lose 8%, which is what
`pn_k_gemv_threads` returns `n/2` for. Measured again here rather than
assumed, and it reproduces.

Decode gemv in isolation (a 180k-row q4_1 matrix, 2048 cols, streamed once —
the same access pattern a decode step makes, with none of the attention,
norms or barriers around it):

| threads | q4_1 GB/s | q8_0 GB/s |
|---|---|---|
| 1 | 10.03 | 13.53 |
| 2 | **13.04** | 13.13 |
| 3 | 12.38 | 12.35 |
| 4 | 11.76 | 11.82 |

**13.04 of a 13.22 GB/s ceiling is 98.6%.** Per the hill-climb stopping rule
that is inside the 2% band where the remaining time is F — attention,
barriers and norms — and F is not in this file. The q4_1 curve also confirms
the nibble unpack is fully hidden under the loads: at two threads q4_1 and
q8_0 land within 1% of each other in GB/s despite q4_1 doing an extra mask
and shift per 32 weights.

Prefill panel, same matrix at T=64 columns:

| threads | GMAC/s |
|---|---|
| 1 | 30.6 |
| 2 | 61.0 |
| 3 | 91.2 |
| 4 | 120.6 |

Linear to four cores, i.e. compute bound with no memory wall in sight, which
is why prefill takes every core while decode takes half.

## Acceptance run

Quiet board (`/proc/loadavg` 0.46, nothing else running), `performance`
governor, 2.4 GHz, 58.7 C, `throttled=0x0`. Three runs, 512-token prompt,
64 generated, page cache warm:

| run | prefill tok/s | decode tok/s |
|---|---|---|
| 1 | 127.0 | 16.9 |
| 2 | 126.8 | 16.9 |
| 3 | 125.4 | 17.1 |
| **median** | **126.8** | **16.9** |
| target | 130 | 17 |

Spread is under 1% on both, so these are the board's numbers rather than a
sample of the contention. Decode lands on its target within the run-to-run
spread (individual runs 16.9-17.1); prefill is 2.5% short of it.

Where decode's 59.2 ms/token goes: 677.3 MB at the 13.04 GB/s this file
sustains is 51.9 ms, leaving **F = 7.3 ms** for attention, norms and the
barriers. That F is smaller than the 8.57 ms the previous engine fitted on
this board, so the residual is the byte term, i.e. the board's bandwidth on
the day, not the kernel or the fixed cost.

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| 1 | `pn_k_gemv_threads` = n/2 is right for this board | end-to-end sweep on a quiet board, three runs each: 1 thread 14.8, **2 threads 16.9**, 3 threads 15.7 tok/s decode. n/2 wins by 14% over one reader and 7% over three, and prefill is flat across the knob (125-129) as it should be since it never consults it | kept as written |
| 1b | `membw` peaking at one thread (13.59 vs 12.63) means decode should use one reader | **rejected by measurement**: one reader gives 14.8 tok/s against two readers' 16.9. A pure 16-byte read loop and a gemv that also unpacks nibbles and folds four block scales do not saturate the same way, so `membw`'s thread curve is not a substitute for the real kernel's |
| 2 | Cache `pn_k_gemv_threads`'s whole answer, not just the env read | wrong: the first caller's `n_pool` would be frozen for the process. Changed to cache only the `getenv` and recompute from `n_pool` | fixed |
| 3 | Software prefetch in the decode dot | not attempted — the source measurement this kernel came from found PRFM 1-5% slower at every distance from 128 B to 2 KB, and at 98.6% of ceiling there is nothing left for it to buy | not tried |

## Board hazards found while measuring

Both of these invalidate a bench run and neither is visible in the output:

1. **The `ondemand` governor never ramps.** During a full `pinfer bench` the
   A76s sat at 1.5-1.6 GHz and only reached 2.4 GHz after the run finished;
   `get_throttled` stayed `0x0`, so nothing reports it. Prefill is compute
   bound and reads ~35% low as a result. Set
   `/sys/devices/system/cpu/cpufreq/policy*/scaling_governor` to
   `performance` before benching.
2. **The board is shared.** Several agents bench on it at once; a
   `pinfer`/`pnlogits` run from another tree takes 3 of the 4 cores and load
   average reaches 5-7. Bench only when `/proc/loadavg` is below ~0.6, and
   re-run `membw` in the same window so the ceiling and the kernel are
   measured under the same conditions.

   Two ways of working around contention were tried and **both are invalid**,
   recorded here so nobody repeats them:

   - *Best-of-N on alternating `membw` and gemv runs.* Contention varies
     faster than the runs, so the two maxima come from different machine
     states and the ratio is meaningless (it read 83% when the quiet-board
     pair reads 98.6%).
   - *Scaling decode by the `membw` measured immediately before it.* Decode
     is bandwidth bound only while the cores are free. When the pool is
     oversubscribed the fixed cost F — attention, norms and the barriers,
     all of which want four threads — inflates far more than bandwidth
     falls, so the scaling under-corrects badly: four paired samples gave
     9.0-9.7 tok/s measured and 9.3-13.1 "corrected", against 15.5-15.9
     actually measured on the same build when the board was quieter.

   There is no substitute for a quiet board. The isolated gemv and `membw`
   numbers in the tables above are the ones taken in a quiet window and are
   the evidence for this file; the end-to-end acceptance run needs one too.

---

# core — the fixed cost around the kernels

The kernel is at 98.6% of the memory ceiling in isolation (above), so this
half of the log is about everything else: the barriers, the quantiser, the
attention loop and the build. Same board and the same rules — quiet board
(`/proc/loadavg` under 0.35 before every run), `performance` governor,
2.4 GHz, `tests/climb.sh` for the medians. `tests/membw` in this window:
13.83 / 13.13 / 12.42 / 12.00 GB/s at one to four threads.

## Where a decode token goes

Measured with temporary timers around every op in `core/forward.c` (removed
again; the numbers are what they were for). MiniCPM5 1B, 512-token prompt,
128 generated, 60.0 ms per token:

| op | ms/token | share |
|---|---|---|
| matmul (7 per layer + lm_head = 169 calls) | 55.4 | 92.9% |
| attention | 3.3 | 5.5% |
| SwiGLU | 0.46 | 0.8% |
| activation quantiser | 0.35 | 0.6% |
| rmsnorm | 0.11 | 0.2% |
| rope, residual adds, KV store | 0.12 | 0.2% |

So **F is 4.6 ms**, and 72% of it is attention. Inside the matmul the whole
677.3 MB moves at 12.3-12.5 GB/s against a two-thread ceiling of 13.13, and
the lm_head on its own — 213 MB in a single call — reaches 12.9. The
difference between those two is the price of doing it in 169 pieces:
`pn_pool_run_n` minus worker 0's own time is 3.3 us per matmul, 0.56 ms per
token, 0.9% of the step. That is the entire barrier cost, and it is not
where the gap was.

Prefill, same run, 3.9 s per 512 tokens: matmul 73%, attention 17-18%,
activation quantiser 4.2%, SwiGLU 3.2%, residual adds 0.9%.

## Finding the gap: bench the engine this one replaced

The previous single-arch engine is on the same board with the same weights
(the two files are the same 805,717,504 bytes) and benching them alternately
in one window is worth more than any amount of reading. It read 131.5
prefill / 17.2-17.3 decode where this engine read 126.1 / 16.9.

The useful half of that: with `PN_BENCH_PP=8`, so that decode runs at
position 8-208 and attention is nearly free, the two engines tie (17.8 old,
18.0 new). **The whole decode gap was position-dependent, i.e. attention** —
and the attention code is line-for-line the same in both. Which meant it was
not the code.

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| c1 | The backend seam costs what the old engine saved by being one file: `pn_k_gemm_i8`, `pn_k_attn_scores` and `pn_k_attn_accum` are cross-module calls, made once per weight row and once per cached position. Build with `-flto`. | **yes.** Prefill 126.0 -> 134.0 tok/s (+6%), decode +0.3, logits bit-identical. The old engine's advantage was never an algorithm, it was one translation unit. | **kept** (Makefile `LTOFLAGS`) |
| c2 | LTO is not enough on its own: the two attention kernels are ~1000 instructions each and sit just past the default inline budget, so whether they land *inside* the attention loop is a coin toss that moves with the size of unrelated files. | **yes, and it bites.** A day's commits elsewhere in `core/` grew the LTO unit and the kernels stopped being inlined: prefill fell 133.4 -> 128.1 with no change to any file in this directory. `nm -S` tells you which build you have — if `pn_k_attn_scores` is a symbol, it is not inlined. Fixed with `-finline-limit=3000`, probed. | **kept** (Makefile), but **this row's mechanism and its check are both superseded** - see "What `-finline-limit=3000` actually is" at the end of this file. The flag is one parameter (`max-inline-insns-auto`), it is not the attention kernels, `nm -S` cannot detect it, and on gcc 14.2 it is worth 0.6% of score and not 4-6% of prefill. `make check-inline` is the check. |
| c3 | Quantise an activation once per *run* of matmuls that share it, not once per matmul: q/k/v read one normed row and gate/up read another, so a llama layer quantises four times instead of seven and a spark layer three. | Removes 30% of the quantiser (163.5 -> 114.0 ms per 512-token prefill) for output that is bit-identical, but end to end that is 1.3% of prefill and 0.17% of decode — inside the run-to-run spread. Kept for the work it demonstrably removes, not for a median that moved. | kept |
| c4 | Group sizes outside {1,2,4,8,16} walk the K row once per query head. Add `case 3` and a fours-plus-remainder path for the rest. | No effect here (MiniCPM5 and Spark both give G of 2 or 4) but it is 3x fewer passes for a 15-over-5 geometry. **The first version recursed into itself, which gave it three callers, which stopped LTO inlining it — 4% of prefill.** The cold path has to be a separate function. | kept, carefully |
| c5 | Attention duplicates KV reads: with `splits`=2 each of two threads reads the whole cache for its kv head, 28.3 MB per token instead of 14.2. Force `splits`=1. | **rejected.** 16.2 vs 17.2 decode. Two threads reading half as much is slower than four reading twice as much, so the loop is issue-bound, not bandwidth-bound, and splitting is right. `splits`=4 (16.3) and 8 (16.2) are also worse, so 2 is a maximum and not a floor. | current policy kept |
| c6 | The pool's uninvited workers park during a decode matmul (330 us against a 20000-iteration spin) and every barrier then pays a futex wake. Raise `PN_POOL_SPIN`. | **rejected.** 200k and 2M iterations both read 17.0-17.3, i.e. the same. The 0.56 ms/token of barrier is not parking. | unchanged |
| c7 | `pn_k_gemv_threads` = n/2 again, now that LTO has changed the kernel. | Still n/2: 1 thread 15.0, **2 threads 17.2**, 3 threads 15.9, 4 threads 14.8 tok/s decode. | unchanged |
| c8 | Give each thread interleaved row chunks rather than one contiguous run, so the memory system sees one forward stream from two cores instead of two (`membw` reads 13.83 at one thread and 13.13 at two). | **rejected, badly.** Decode 14.5 (4-row chunks), 16.2 (16), 16.7 (64) against 17.1 contiguous; 256-row chunks also cost prefill 15% by breaking panel locality. The A76 prefetcher wants one long ascending run per core and nothing else. | unchanged |
| c9 | Split attention over kv-head *count* for geometries where the item count is not a multiple of the thread count (5 kv heads, 4 threads). | Not adoptable here: forcing more splits is what c5 rejected. Worth revisiting only on a model that actually has the awkward geometry, and then as a position split rather than a head split, since a head split is what costs the duplicate read. | not tried |
| c10 | The elementwise hooks — `pn_lora_apply`, `pn_steer_apply`, the fp16 KV store, `pn_rope` at T=1 — are a real share of F. | **rejected by measurement**: 0.002, 0.002, 0.018 and 0.05 ms/token respectively, 0.1% of the step between them. `pn_parallel_for` already runs all of them serially at T=1, which is the right answer: rmsnorm on the pool would add 48 barriers per token to save 0.08 ms. | unchanged |

## Before and after

`tests/climb.sh HOST MODEL 5`, quiet board, `--no-warm`, min / median / max:

| model | | prefill tok/s | decode tok/s |
|---|---|---|---|
| minicpm5-1b | before | 126.1 / **128.3** / 128.6 | 16.7 / **16.7** / 17.0 |
| minicpm5-1b | after | 126.9 / **133.0** / 133.4 | 16.9 / **17.2** / 17.3 |
| minicpm5-1b | target | 130 | 17.2 |
| spark-1.7b | before | 66.5 / **67.4** / 67.7 | 9.5 / **9.5** / 9.6 |
| spark-1.7b | after | 67.6 / **68.8** / 69.3 | 9.6 / **10.0** / 10.0 |
| spark-1.7b | target | — | 10 |

Decode's spread is 2-3% and prefill's 3-5%, which is wider than several of
the rows above, so the two builds were also run alternately in one window,
five pairs each, which cancels the drift:

| model | prefill before -> after | decode before -> after |
|---|---|---|
| minicpm5-1b | 126.1 -> 133.2 (+5.6%) | 16.9 -> 17.1 (+1.2%) |
| spark-1.7b | 67.4 -> 68.3 (+1.3%) | 9.5 -> 9.6 (+1.1%) |

Spark gains less because its layers are 3:1 sliding, so attention is capped
at a 512-position window and is a smaller share of the step to begin with.

Nothing above changes a single output bit: `pinfer logits --ids
0,130072,8448,220` is byte-identical before and after on both models, on
both the int8 and the `PN_NO_I8` path, and `tests/kcheck` passes against
both files.

## A hazard to add to the two above

3. **A host-built test binary blocks the board's rebuild.** `tests/climb.sh`
   excluded `./pinfer` from the rsync but not `tests/kcheck` and
   `tests/membw`, so a `make check-c` on the dev host would ship an x86
   binary to the Pi, where `make` saw it as newer than its sources and left
   it alone. It fails loudly (`Exec format error`) rather than silently, but
   only after the build has already been declared fine. Now excluded.

---

# Qwen3.5 — the fixed cost of a recurrence

Same board and the same rules as the two sections above: quiet board
(`/proc/loadavg` under 0.45 checked before every run), `performance` governor,
2.4 GHz, `tests/climb.sh` or paired alternating runs for the medians.
`tests/membw` in this window: 13.85 / 12.98 / 12.03 / 11.23 GB/s at one to
four threads.

Two files: `models/qwen3.5-0.8b.pnf` (584.9 MB read per token, 24 layers, 18 of
them Gated DeltaNet) and `models/qwen3.5-2b.pnf` (1403.9 MB, the same 24
layers and the same `[16][128][128]` state).

## What F actually was

Bytes over the 13.04 GB/s the decode gemv sustains in isolation says 44.9 ms
for the 0.8B against 58.9 ms measured, so F = 14.0 ms — against 4.6 ms for
MiniCPM5-1B on the same board. Temporary per-op timers in `core/forward.c`
(`PN_PROF=1`, removed again; three runs, medians, 64 decode tokens) put it
here:

| component | ms/token | share of F | what it is |
|---|---|---|---|
| `pn_gated_delta` | 3.85 | 27% | 18 layers x 16 heads, two passes over a 64 KB fp32 state |
| matmul short of 13.04 GB/s | 5.1 | 36% | this model's matrices are 1.3-3.9 MB and reach 10.9-11.7 |
| state writeback, charged to `lin_out` | 2.1 | 15% | 18.9 MB of dirty state evicted through the next matmul |
| `pn_conv_silu` | 0.88 | 6% | 6144 channels x 18 layers, scalar, plus an `expf` and a divide each |
| `pn_attn` | 0.88 | 6% | 6 layers, 8 query heads over 2 kv heads, head_dim 256 |
| `pn_swiglu` | 0.71 | 5% | 24 MLP + 18 gated norms, `expf` and a divide each |
| `pn_rmsnorm` | 0.16 | 1% | 78 calls |
| per-channel gate | 0.11 | 1% | `pn_head_gate` with head_dim 1, 6 layers |
| `pn_l2norm_heads` | 0.09 | 1% | 36 calls |
| residual adds | 0.05 | | |
| rope | 0.004 | | 6 layers, 64 of 256 lanes |
| **F** | **14.05** | | |

A decode token makes 193 matmul calls, 18 convolutions, 18 delta steps and 24
parallel SwiGLUs — about 253 pool barriers. Worker 0's own in-kernel time is
92-99% of every matmul's wall time, so the barrier is 1-8% of each and about
1.3 ms of the token in total: real, but not the gap.

**The two biggest rows are the same fact.** The `[16][128][128]` fp32 state is
1.05 MB a layer and 18.9 MB for the model, and a decode token reads all of it
and writes all of it back — **37.8 MB a token that the weights-only byte
budget does not count**, on top of 584.9 MB of weights. It shows up twice:
once as `pn_gated_delta`'s own time, and once as the *next* matmul running at
half speed while the dirty lines drain. `lin_out` is the tell — it is the same
shape and the same 1.31 MB as `lin_z` two ops earlier, and measured 5.9 GB/s
against `lin_z`'s 11.3. On the 2B, where `lin_out` and `lin_z` are literally
the same 2048x2048 matrix, it is 7.3 against 12.5.

So the honest byte budget for the 0.8B is 584.9 MB of weights + 37.8 MB of
state + about 6 MB of KV at position 512 = **629 MB a token**, which at
13.04 GB/s is 48.2 ms. Against 57.0 ms measured after the changes below, the
residual is 8.8 ms, and most of *that* is the fifth row of the table: a
1.31 MB matrix cannot reach the bandwidth a 270 MB one does. **F under 8 ms is
not reachable for this architecture while the state is fp32**, and the target
should be read against 629 MB rather than 585.

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| q1 | The delta rule is scalar portable C, so gcc left it scalar | **no** — `-fopt-info-vec` on the board says both passes are "vectorized using 16 byte vectors", with a runtime alias version around each. The portable loop was already 4-wide | — |
| q2 | Then it is compute bound and a NEON kernel is worth 4x | **no, and this is the load-bearing measurement.** Ablations on the same build: dropping the *whole* second pass moved decode 17.0 -> 17.1 tok/s; dropping only the *stores* to S (both passes still reading it) moved it 17.0 -> **18.7**, `gated_delta` 247 -> 163 ms and `lin_out` 253 -> 132 ms. The step is a DRAM read-modify-write stream, not arithmetic | — |
| q3 | `pn_k_delta_step` as a backend kernel anyway: two vectors per step, accumulators in L1, bit-identical lane order | **yes, and it is worth having** even though the stream is memory bound: `gated_delta` 3.85 -> 3.39 ms/token at decode and the prefill path is the one that is compute bound. Logits byte-identical on the `PN_NO_I8` path | **kept** |
| q4 | Fold the decay so S is stored *once* instead of twice — a read-only first pass, the second recomputing the identical `row * decay` product, still bit for bit the same answer | **rejected by measurement**: decode 17.0 against the two-store form's 17.4, prefill 143.2 against 143.5. The second multiply costs more than the store saves, and the DRAM writeback is once either way because 64 KB of state stays in a 512 KB L2 between the passes | reverted |
| q5 | Heads over four threads is wrong at T=1 for a stream this shape | **yes.** `gated_delta` over the 64-token decode at one to four threads: 228 / 211 / **203** / 254 ms. One core nearly saturates it and the fourth costs 20%. Prefill is the opposite — 1506 / 768 / 592 / **414** — because a chunk reuses each state element across all T positions out of cache. Split by `pn_k_gemv_threads` at T=1 and by the whole pool otherwise | **kept** |
| q6 | fp16 state would halve the 37.8 MB and is the only lever that reaches the biggest row of the table | not attempted: it moves every logit, which the contract for this work forbids. Recorded because it is the *only* thing left that would take F below 10 — worth about 3 ms/token if a future file format wanted to offer it | not tried |
| q7 | `pn_conv_silu` is `expf`-bound | **half.** With `siluf` replaced by the identity: decode `conv_silu` 62.5 -> 39.6 ms and prefill 500 -> 404 ms. So the exp and its divide are a third of it at decode and a fifth at prefill — and the *scalar walk* is the rest | — |
| q8 | And gcc does not vectorise that walk either | **confirmed**: `missed: not vectorized: loop nest containing two or more consecutive inner loops cannot be vectorized`. Taps per channel, a rolling history, a sequence inside a channel — nothing gcc will touch | — |
| q9 | `pn_k_conv_silu` as a backend kernel: four channels at a time, taps de-interleaved with `vld4q_f32` for the four-tap case, history in registers for the length of the chunk, the SiLU left scalar on the platform's `expf` so the floats do not move | **yes.** Prefill `conv_silu` 555 -> 313 ms (-44%), decode 0.88 -> 0.56 ms/token. Logits byte-identical | **kept** |
| q10 | Fuse `pn_l2norm_heads` into the delta kernel (one less pass over q and k) | not adopted: l2norm is 0.09 ms/token, 0.6% of F. The fusion would put a norm inside a kernel whose contract is one head of one token, for a number smaller than the run-to-run spread | not tried |
| q11 | A vectorised `expf` for the SiLU in `pn_conv_silu` and `pn_swiglu` | measured but not taken: worth 0.88 ms/token at decode and ~6% of prefill (q7's ablation is the bound). Every vector `expf` within reach is 1-4 ulp, which moves logits, and the contract for this work was bit-exactness. The prize is recorded so the next person does not have to re-measure it | not tried |
| q12 | Small matrices are the other half of F, so give the decode gemv more threads | **no.** Isolated gemv at the 0.8B's shapes, cold DRAM, one thread: 1.31 MB reads 10.2 GB/s whether it is 2048x1024 or 1024x2048, 2.29 MB reads 10.2, 3.93 MB reads 10.2, and the 270 MB lm_head reads 13.4. It is the *size* of the stream, not the shape or the thread count, and `pn_k_gemv_threads` is already right | unchanged |

## Before and after

Alternating runs of the two builds in one window, which is what cancels the
drift; medians of five pairs for the 0.8B and three for the rest.

| model | | prefill tok/s | decode tok/s |
|---|---|---|---|
| qwen3.5-0.8b | before | 139.5 | 17.0 |
| qwen3.5-0.8b | after | **147.4** (+5.7%) | 17.0 |
| qwen3.5-2b | before | 67.7 | 7.9 |
| qwen3.5-2b | after | **68.7** (+1.5%) | 7.9 |
| minicpm5-1b | before | 132.7 | 17.0 |
| minicpm5-1b | after | 134.0 | 16.9 |
| lfm2.5-1.2b | before | 94.9 | 14.8 |
| lfm2.5-1.2b | after | 96.5 | 14.6 |

Decode's end-to-end spread on this board is 16.8-17.6 tok/s for one build, so
the 0.8B's decode gain is under the noise floor of that number and is only
visible per op: with the timers in (three runs each, same window) the token
goes **58.9 -> 57.0 ms**, `gated_delta` 3.85 -> 3.39 and `conv_silu` 0.88 ->
0.56, and the instrumented builds read 16.9 against 17.5 tok/s. That is the
claim: -1.9 ms of a 14.0 ms F, measured where it happened. MiniCPM5 and LFM2
are the no-regression check — neither touches `pn_k_delta_step`, and LFM2's
short conv deliberately kept the portable loop.

Nothing above changes an output bit. `PN_NO_I8=1 pinfer logits --ids <30 ids>
--all` is byte-identical before and after on both `qwen3.5-0.8b` and
`minicpm5-1b`, and `tests/kcheck` passes on `neon-dp` and `neon` on the board
and on `avx2` and `ref` on the dev host, with new cases for both kernels.

## A fourth board hazard

4. **A 1.4 GB model's first run is a disk read, not a benchmark.** The 2B's
   first `--no-warm` run on a cold page cache read 17.3 prefill / 3.8 decode
   against 67 / 7.9 warm, and the per-tensor bandwidths in that run all read
   about half — which looks exactly like a kernel regression. Run once and
   throw it away before pairing anything on a file this size.

---

# Small T: the verify chunk

Prompt-lookup decoding (SPEC.md section 17, M9) verifies k drafted tokens as
one forward of 1+k tokens at a decode position. That chunk reads the weights
once, exactly as a decode step does, and does T times the dot products, so its
floor ought to be near a decode step and not the 1.42x (T=4) and 1.58x (T=5)
the engine charged. Same board and the same rules as every section above:
quiet board, `performance` governor, 2.4 GHz, `throttled=0x0`, medians of
twelve `pn_forward` calls at position 256 from the new `tests/chunkbench`,
driven by `tests/climb-chunk.sh`. `tests/membw` in this window: 13.33 / 12.89 /
12.48 / 12.01 GB/s at one to four threads.

Baseline, `models/minicpm5-1b.pnf`:

| T | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| ms/call | 55.2 | 69.9 | 77.8 | 79.2 | 87.6 | 93.7 | 105.8 |
| x T=1 | 1.00 | 1.27 | 1.41 | 1.43 | 1.59 | 1.70 | 1.92 |

## The profile first

Temporary timers around every op in `core/forward.c` (removed again; the
numbers are what they were for). MiniCPM5-1B, position 256, ms per
`pn_forward` call, mean of twelve:

| op | T=1 | T=2 | T=3 | T=4 | T=5 | T=6 | T=8 |
|---|---|---|---|---|---|---|---|
| matmul (168 layer calls) | 37.04 | 49.21 | 53.98 | 54.75 | 59.64 | 65.08 | 72.38 |
| lm_head (1 call) | 16.12 | 16.15 | 16.15 | 16.10 | 16.08 | 16.08 | 16.10 |
| attn | 1.45 | 2.72 | 5.43 | 5.59 | 8.53 | 8.71 | 12.15 |
| quantise | 0.25 | 0.45 | 0.69 | 0.91 | 1.12 | 1.34 | 1.80 |
| swiglu | 0.45 | 0.50 | 0.78 | 0.94 | 1.23 | 1.40 | 1.85 |
| add | 0.05 | 0.22 | 0.31 | 0.32 | 0.34 | 0.39 | 0.49 |
| rmsnorm | 0.11 | 0.17 | 0.17 | 0.18 | 0.24 | 0.25 | 0.26 |
| rope + kv store + embed | 0.06 | 0.07 | 0.09 | 0.13 | 0.14 | 0.15 | 0.17 |
| **sum** | **55.5** | **69.5** | **77.6** | **78.9** | **87.3** | **93.4** | **105.2** |

Three facts come out of it and they set the whole section:

1. **The lm_head is already free of T.** `pn_forward` with `all == NULL` norms
   and projects only the last column, so the biggest matrix in the model is a
   T=1 gemv whatever the chunk is: 16.1 ms, 213 MB, 13.2 GB/s, flat to two
   decimal places across the row. 29% of a T=1 step is therefore *already* at
   the chunk's floor, and any ratio target has to come out of the other 39 ms.
   (A verifier that wants a logit for every drafted position will call
   `pn_forward` with `all` and pay a T-column lm_head instead; this table is
   the `all == NULL` shape the benchmark asks for.)
2. **The layer matmuls are the cost**: +17.7 ms of the +23.3 at T=4 and +22.6
   of the +31.8 at T=5. And the shape of that row is the tell —
   49.2 / 54.0 / **54.8** / 59.6 / 65.1: T=4 is nearly free over T=3, then T=5
   costs 5 ms again. That is `panel_gemm`'s four-column group. Columns outside
   a group of four run its tail loop, which re-loads all eight weight vectors
   of every block for one column, so T=2 and T=3 pay two and three times the
   panel's load traffic for two and three columns.
3. **Attention is the other 18%**: 1.45 -> 5.59 ms at T=4. A work item in
   `attn_worker` is one (column, kv head) pair; MiniCPM5-1B has two kv heads,
   so a chunk of T is 2T items over four threads and T=3, 5 and 7 leave half
   the pool idle for a whole round.

## What the two regimes actually are

Two calibrations worth having before any hypothesis:

- **The memory floor.** The same 168 matmuls with nothing but a T=1 dot in
  them, `PN_GEMV_THREADS` 1 / 2 / 3 / 4: 46.61 / **37.02** / 37.74 / 39.26 ms
  for 463 MB. So four readers cost 6% as usual, and **39.3 ms is the floor a
  four-thread chunk is working against**.
- **Which side of it a chunk is on.** The small-T kernel below at two threads
  against four: T=2 44.2 / 41.3, T=4 72.0 / 44.5, T=5 87.8 / 53.0, T=8 142.7 /
  75.0. Nearly 2x from the third and fourth core at T>=4, i.e. **a chunk of
  four or more is compute bound, not memory bound** — which is why the answer
  is not fewer readers but fewer instructions.

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| s1 | At T <= 8 the prefill panel is the wrong kernel — not because it is slow per column (per column it is the faster of the two) but because it repacks four rows into scratch first, so its DRAM read has no arithmetic to hide under and its arithmetic has no DRAM left to overlap. Its cost fits 37.1 + 4.41*T ms, an intercept at the memory floor with a full column price stacked on top. Walk one row instead, unpack four blocks of nibbles into registers, and run every column of the chunk against them before dropping them, so nothing is written, no weight is read twice, and each column sits on top of the same row's cache miss | **yes, and it is the whole of the T<=4 win.** Layer matmuls 49.2 -> 41.1 (T=2), 54.8 -> 44.3 (T=4), 59.6 -> 52.8 (T=5), 72.4 -> 74.6 (T=8, worse before s4 below). T=4 goes 1.43 -> 1.24x | **kept** (`gemm_small`) |
| s1b | Then hold eight columns against one register-load of weights rather than four | **half.** T=5 52.8 -> 50.3 and T=6 58.9 -> 56.5, but `-S` says the NC=7 and NC=8 clones open 512- and 528-byte stack frames and T=8 gets *worse*, 74.6 -> 75.7. Six is the widest that does not spill (15 vector registers of state plus one accumulator per column), and column groups of equal width (3+2, 4+4) beat a full group and a remainder (4+1, 6+2) because a group is a whole re-load of the row either way | kept at `PN_SMALL_C` 6 |
| s2 | Four readers lose 8% of the bandwidth, so a chunk should use `pn_k_gemv_threads` like decode does | **rejected by measurement**, and it is the calibration above: two threads take T=5 from 53.0 to 87.8 ms and T=8 from 75.0 to 142.7. Only T=2 is close (41.3 four, 44.2 two) and it is not close enough to be worth a special case. A chunk does T times the arithmetic for the same bytes, so it wants every core | unchanged |
| s3 | The panel's per-column advantage is that four rows share one activation register — eight SDOTs and *two* activation loads per 128 MACs where a one-row dot needs eight and eight. Keep that and drop the scratch: build the four-row panel in registers, unpacking, transposing 4x4 and gathering the scales without ever storing, then run the columns against it | **rejected.** T=4 52.8 against the one-row kernel's 44.5, T=5 58.7 against 53.0. Sixteen live vectors during the transpose plus one accumulator per column is past what the register file holds, and what the shared activation loads save the transpose and the scale gather spend twice over. (It also needs true k order, which is the other half of why it is not compatible with `pn_k_act_deinterleave` being on for the whole small-T range) | reverted |
| s4 | The one-row kernel is memory bound below T=5 and still leaves 10 ms of the 39.3 exposed above it, because the out-of-order window is about one four-block group wide and cannot run ahead of a DRAM miss. Prefetch the same block of a later row, one line per group, which is exactly the rate the group consumes them at | **yes.** Rows ahead 1 / 2 / 3 / 4 / 6 on the layer matmuls: T=5 52.2 / 50.2 / **49.6** / 50.3 / 51.2, T=8 68.3 / 67.2 / **66.7** / 67.2 / 67.8. But a narrow chunk is still memory bound and reaching further only adds pressure: T=2 reads 41.4 at one row ahead and 42.8 at three. So one row below T=4 and three at or above it | **kept** |
| s4b | The locality hint matters: these weights are streamed and never re-read, so PLDL1STRM should beat PLDL1KEEP | **no.** T=5 layer matmuls at hints 0 / 1 / 2 / 3: 49.2 / 50.2 / 49.7 / 51.2, which is the run-to-run spread of that number. Left as the plain `__builtin_prefetch` | unchanged |
| s5 | The block scales sit at the head of the row, a second stream the quant prefetch never touches, and a cold miss on them at every row start would be worth 10 ms. Prefetch the row header too | **rejected by measurement**: T=5 49.72 without against 49.13 with, T=4 43.75 against 44.57, T=8 66.94 against 67.72 — inside the spread in both directions. The hardware prefetcher already has that stream; it is a constant stride like any other | reverted |
| s6 | Attention at T=3, 5 and 7 is not slow, it is *unbalanced*: with two kv heads a chunk is 2T work items over four threads, so ten items at T=5 is three rounds for two and a half rounds of work. Split the query heads once more when the item count does not divide by the pool | **yes.** attn 5.42 -> 4.26 ms at T=3 and 8.50 -> 7.39 at T=5; T=2, 4, 6 and 8 already divide evenly and do not move. The extra pass over the same kv head's cache is free for the reason c5 above gives — this loop is issue bound, not bandwidth bound | **kept** (one `while` in `core/forward.c`) |
| s7 | Two rows in flight, so the core has two outstanding lines instead of one — the memory-level parallelism s4's prefetch only partly bought | **rejected.** Layer matmuls T=3 43.8 against 41.6, T=4 44.3 against 43.5(*), T=6 58.1 against 55.6, T=8 71.0 against 67.1. Two rows' packed quants plus one row unpacked plus two accumulators per column is 19 + 2*NC vector registers and it spills. (*) the paired T=4 sample was taken through a scheduler hiccup; its best-of-eleven agrees with the kept build | reverted |

## Where it ended up

MiniCPM5-1B, medians of twelve, quiet board:

| T | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| before ms | 55.2 | 69.9 | 77.8 | 79.2 | 87.6 | 93.7 | 105.8 |
| after ms | 55.6 | 61.8 | 64.1 | **68.0** | **75.6** | 84.1 | 100.0 |
| before x | 1.00 | 1.27 | 1.41 | 1.43 | 1.59 | 1.70 | 1.92 |
| after x | 1.00 | 1.11 | 1.15 | **1.22** | **1.36** | 1.51 | 1.80 |
| target x | | | | 1.25 | 1.30 | | |

Qwen3.5-0.8B: 54.5 / 60.9 / 63.6 / 69.1 / 75.1 / 81.6 / 91.3 ms, i.e. 1.00 /
1.12 / 1.17 / **1.27** / **1.38** / 1.50 / 1.68 against 1.00 / 1.17 / 1.25 /
1.28 / 1.41 / 1.50 / 1.66 before. It gains least because eighteen of its
twenty-four layers are Gated DeltaNet, whose matrices are 1.3-3.9 MB and whose
`pn_gated_delta` is a per-column state walk that this kernel does not touch.

LFM2.5-350M: 20.7 / 24.0 / 24.9 / 27.1 / 30.5 / 33.7 / 39.7 ms, i.e. 1.00 /
1.16 / 1.20 / **1.31** / **1.47** / 1.63 / 1.92 against 1.00 / 1.27 / 1.39 /
1.44 / 1.58 / 1.72 / 1.93 before.

**T=4 lands on its target on the 1B (1.22 against 1.25) and T=5 does not
(1.36 against 1.30).** What is left of the T=5 gap is one number: the layer
matmuls take 49.6 ms against the 39.3 ms floor the same bytes read at in the
calibration above, and 28.8 ms of arithmetic that should have hidden under
them does not. Four hypotheses went at that 10 ms — fewer readers (s2), a
register panel (s3), a deeper or differently-hinted prefetch (s4b, s5) and two
rows in flight (s7) — and only the plain one-line-per-group prefetch moved it,
by 3.4 ms. The stopping rule was three consecutive hypotheses failing to move
the number beyond the spread: s5 and s7 both did, with s6 (a different op) in
between, and there is no fifth idea for it that is not a rewrite of how
`mm_worker` hands rows to threads.

The other half of the T=5 budget, for whoever picks this up: attention is
7.4 ms of the 75.6, and it is 5x off its own FMA peak because a cache position
costs a `pn_k_attn_scores`, a `pn_k_attn_accum`, a slot in the `scores` array
and an `expf` per query head. Batching the T columns against one pass over the
cache — a `pn_k_attn_scores` that takes T query rows — is worth maybe 2 ms of
it and needs a new kernel entry point and a loop-nest change in `attn_worker`.

## No regression, and what did move

- `tests/kcheck` passes on `neon-dp` against all three model files and on
  `ref` and `avx2` on the dev host, with T = 2 and 8 added to its sweep so the
  new path's boundaries are covered (T = 1, 2, 3, 4, 7, 8, 64; the 32-, 64-
  and 96-wide cases have fewer than four blocks and exercise its tail).
- `pinfer bench models/minicpm5-1b.pnf --no-warm`, the two builds alternating
  in one window, five pairs: prefill 134.9 -> 134.2 tok/s (-0.5%), decode
  17.5 -> 17.5. Prefill runs at PN_CHUNK = 64 and never enters the new path.
- **T=1 logits are byte-identical** (`pinfer logits --ids 0`, same md5), which
  is the decode path and the acceptance number.
- **T=2..8 logits move, and this is the one thing in this file that is not bit
  exact.** The per-block integer sums are identical — a deinterleaved SDOT
  chunk is a permutation of the same products and int32 cannot round — but the
  block *contributions* are summed in a different order, four blocks into four
  lanes and the lanes folded at the end. Against the `PN_NO_I8=1` fp32 path on
  the same four tokens: the panel reads max 0.543 / rms 0.076, the small-T
  kernel max 0.664 / rms 0.082, and the two int8 paths differ from each other
  by rms 0.058, i.e. by less than either differs from fp32. Same argmax. The
  int8 activation quantiser is the error term here and the summation order is
  not, so this is a different but equally good answer rather than a worse one.
  A perplexity check would not say more than that: `pinfer ppl` runs in chunks
  of 64 and only its last partial chunk would take the new path at all.


---

# Granite 4.2-3B on a Pi 5 — 2026-09-16

Board: `pi5c`, Raspberry Pi 5, 4 GB, 4x Cortex-A76 @ 2.4 GHz, **NVMe** where
the sections above are SD-card boards, Debian 6.12.25-rpi-2712, **gcc 12.2**
where everything above was measured on gcc 14.2, 5A supply. `performance`
governor and `scaling_cur_freq` 2400000 checked before every batch,
`/proc/loadavg` under 0.5, first run of each window thrown away.
`vcgencmd get_throttled` read after every batch and **read `0x0` every time**:
45.5 / 47.2 / 62.6 / 62.0 / 62.0 / 53.2 / 62.6 / 62.6 / 65.9 C, peak 65.9.
Nothing here was measured through a throttle.

Model: `models/granite-4.2-3b.pnf`, 2,402,822,592 bytes, `llama` arch, 40
layers, hidden 2560, vocab 100352, untied embeddings, **40 q heads over 8 kv
heads (G = 5)**, head_dim 64, intermediate 8192.

## The budget this model sets

| tensor group | type | MB |
|---|---|---|
| w_gate + w_up | q4_1 | 1048.6 |
| w_down | q4_1 | 524.3 |
| wq + wo | q4_1 | 327.7 |
| lm_head | q8_0 | 273.0 |
| wk + wv | q4_1 | 65.5 |
| norms | f32 | 0.8 |
| **read per decode step** | | **2239.9** |
| embedding (one row per token) | q4_1 | 160.6 |

`pinfer bench` prints the same 2239.9 MB. At the 13.04 GB/s the decode gemv
sustains in isolation that is 171.8 ms, a **5.82 tok/s ceiling**. KV is
81.9 KB/token over 40 layers, another 44.6 MB a token at the bench's
positions. `tests/membw` in these windows: 13.84 / 13.35-13.40 / 12.90 /
12.49 GB/s at one to four threads, stable to 0.4% across four hours.

## Baseline

`tests/climb.sh HOST models/granite-4.2-3b.pnf 5`, cold run discarded first.
The physical thermal arrangement of the boards changed mid-session, so the
baseline was taken twice, once either side of it:

| | prefill tok/s | decode tok/s | score |
|---|---|---|---|
| before the change | 31.30 / **31.80** / 32.00 | 5.20 / **5.20** / 5.30 | 8.17 |
| after, and the one built on | 31.40 / **31.70** / 31.90 | 5.20 / **5.20** / 5.30 | **8.17** |

The two agree well inside the spread; the rearrangement moved nothing.

**Decode 5.20 tok/s is 192.3 ms a token against the byte budget's 171.8, so
F = 20.5 ms** - against 4.6 ms for MiniCPM5-1B in the section above. Four
hypotheses below went at that F and none of them moved it. See "What F is
not" at the end; it is the most useful thing in this section.

**A note on the instrument.** `pinfer bench` prints tok/s to one decimal, and
at this speed that is a 1.9% quantisation step: 5.2 and 5.3 are adjacent
prints, not a measurement of a 1.9% change. Every sub-3% claim below is
therefore decided on the **millisecond** field of the same line, with the two
builds run alternately in one window. Where the two disagree, the paired
milliseconds are the authority and the tok/s table is reported for continuity
with the sections above.

## Answered without spending a bench run

| | question | answer |
|---|---|---|
| a1 | Is the run paging? 2.4 GB on a 4 GB board | **no.** `majflt` 0 at t=20 s and t=45 s of a warm run, `buff/cache` 2786 MB. This is the NVMe board; hazard 4 above is an SD-card finding and does not reproduce here |
| a2 | Did LTO and `-finline-limit=3000` take on gcc 12.2? | **yes.** `nm -S ./pinfer` finds no `pn_k_attn_scores`, `pn_k_attn_accum` or `pn_k_gemm_i8`. No 4% of prefill lying on the floor |
| a3 | `MADV_HUGEPAGE` for the TLB (2.2 GB over 4 KB pages) | **not applicable, do not spend a run on it.** `/sys/kernel/mm/transparent_hugepage/` does not exist on this kernel, and `getconf PAGESIZE` is **16384** - four times the TLB reach the idea assumes. 2239.9 MB / 16 KB is 137k walks, well under 1 ms/token |

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| g1 | 40 q heads over 8 kv heads gives G = 5, which `scores_wide`/`accum_wide` serve as a `dotx4` plus a `dotx1` - two passes over the fp16 K and V rows where one would do. Give G = 5 its own case (c9 above parked this for "a model that actually has the awkward geometry"; this is that model) | **yes, and it is the only thing that moved a number today.** One decode token's worth of this model's attention, single threaded over a realistic 44.6 MB cache, the two paths alternating in one binary: **16.0 ms against 18.3, -12.3%**, spread under 1%, and `0 rows differ` - `PN_DOTX_BODY(5)` folds its lanes with the identical expression `dotx4` and `dotx1` use, so it is bit-exact and needs no ppl gate. End to end, five alternating pairs: **prefill 16100.2 -> 15873.6 ms (+1.43%)**, with all five G=5 runs faster than all five base runs; **decode 12116.3 -> 12131.5 ms, i.e. nothing** (-0.13%, spreads overlapping). Score +0.26%. `nm` confirms `case 5:` did not push either entry point past the inline budget, so c4's trap is avoided | **kept** |
| g1b | The size of g1's win says what the loop is bound by | **12.3% is the op-count saving, not the byte saving.** Halving the cache traffic would have been worth far more if this loop were DRAM bound; it is not, because the *query* loads dominate the inner body and they do not halve (scores drop ~11%, accum ~8%). This is c5's "issue bound, not bandwidth bound" confirmed independently, on a geometry c5 never saw | — |
| g2 | `w_gate` and `w_up` are byte-adjacent, 13.1 MB each, and read the same normed activation; `wq`/`wk`/`wv` likewise. Run each group as ONE dispatch so that at `pn_k_gemv_threads` = 2 a core walks one unbroken 13.1 MB run instead of the front half of each matrix, with one barrier where there were two or three. 1277.9 MB of the 2239.9 MB budget, 57% | **rejected by measurement, and this is the most informative row here.** Five alternating pairs: decode 12153.0 -> 12149.0 ms, **-0.03% against a 1.8% spread**; prefill flat. Verified with a trace on the real file that both fusions fire on every layer at T=1 (`FUSED n=3 rows=2560`, `FUSED n=2 rows=8192`), so this is a refutation and not a silent fallback. **Doubling each core's contiguous run and removing 40 barriers a token buys nothing on this board** | reverted |
| g2b | Then `pn_k_gemm_i8` losing its inlining must cost prefill, as it did for the attention kernels in c2 | **no.** g2's build had `pn_k_gemm_i8` as a 21 KB symbol where the baseline had it inlined, and prefill was flat to -0.26%. It is called about 560 times a token, not once per cached position, so the call is free. The inline budget is load-bearing for the attention kernels and not for this one | — |
| g3 | `pn_k_gemv_threads` = n/2 was tuned at 0.8-1.7B; these matrices are 3x larger and the stream far longer | **still n/2, no edit.** Decode ms, three runs each: 1 thread 16717.9, **2 threads 12092.6**, 3 threads 12416.0 (+2.7%), 4 threads 12785.1 (+5.7%). Prefill flat at 16058-16129 across the knob, as it should be since it never consults it. The curve has *flattened* with size - c7's 1B put four readers 14% behind two, here they are 5.7% behind - but not enough to move the policy | unchanged |
| g4 | A vectorised `expf` (prize q11): `siluf` feeds `pn_swiglu`, and `pn_softmax_inplace` runs 40 layers x 40 query heads x ~544 positions per decode token | **measured as a ceiling and not taken.** `expf` removed from both consumers at once (q7's ablation method; the arithmetic is deliberately wrong, the timing is not), four alternating pairs: prefill 15933.1 -> 15565.8 ms and decode 12121.3 -> 11969.3 ms, both cleanly separated. **The ceiling with `expf` made free is +2.36% prefill, +1.27% decode, +1.54% score.** A vector `expf` is 3-5x faster than scalar rather than free, so the realistic capture is about +1% of score, against a new kernel in `backend/kernels.h` and all four backends, a `core/` change, new `kcheck` cases and a ppl gate because every vector `expf` within reach is 1-4 ulp. **q11 recorded ~6% of prefill on a 0.8B; on Granite it is 2.36%** - about three quarters of the calls are softmax, and attention is only ~5% of a decode step, which caps what any of it can return | not taken |

## Before and after

`tests/climb.sh HOST models/granite-4.2-3b.pnf 5`, cold run discarded, quiet
board, min / median / max:

| | prefill tok/s | decode tok/s | score |
|---|---|---|---|
| before | 31.40 / **31.70** / 31.90 | 5.20 / **5.20** / 5.30 | **8.17** |
| after | 32.10 / **32.20** / 32.30 | 5.30 / **5.30** / 5.30 | **8.32** |

**That decode column is one print step and is not evidence.** The paired
alternating measurement of the same two builds, in milliseconds, is:

| | prefill | decode | score |
|---|---|---|---|
| before | 16100.2 ms = 31.80 tok/s | 12116.3 ms = 5.282 tok/s | 8.274 |
| after | 15873.6 ms = **32.25 tok/s** | 12131.5 ms = 5.276 tok/s | 8.296 |
| | **+1.43%** | **-0.13%, i.e. unchanged** | **+0.26%** |

**The honest claim for this section is +1.43% of prefill and no change to
decode.** The `climb.sh` table's apparent decode gain is 5.2 and 5.3 being
adjacent prints of numbers 0.1% apart.

Nothing above changes an output bit. The kept change is bit-exact by
construction and measured to be so (`0 rows differ` over 512 cache rows
against the `dotx4`+`dotx1` path it replaces), and `tests/kcheck` passes on
the board against the 3B file with three new G=5 shapes - `check_attn(64, 5)`
as the model has it, `(68, 5)` for a head_dim past the 8-lane unroll and
`(5, 5)` for a group with no vector iteration at all - and on `ref` and
`avx2` on the dev host.

## What F is not

Decode did not move all session, and F stayed at 18-20 ms of a ~190 ms token.
Four independent measurements say where it is *not*, which is worth more than
the one place it might be:

- **not the barriers, and not the length of the run a core walks.** g2 moved
  57% of the byte budget into half as many, twice-as-long per-core runs and
  removed 40 barriers a token: 0.03%.
- **not the reader count.** g3: two is already the optimum and the curve is
  flatter at this size than at 1B.
- **not the transcendentals.** g4: deleting every `expf` in the model is
  worth 1.27% of decode.
- **not attention.** g1 took 12.3% out of the attention kernel and decode did
  not move, which puts attention's whole share of a decode step at the few
  percent the profile above implies.

What is left is the gemv itself: 2239.9 MB at 11.8 GB/s end to end against
the 13.04 the same kernel sustains in isolation on one long matrix. q12 above
found the same shape of thing - a 1.31 MB matrix reads 10.2 GB/s where a
270 MB one reads 13.4 - and attributed it to the size of the stream. g2 rules
out the obvious mechanism for that (short per-core runs), so **the cause of
the small-matrix bandwidth deficit is still unexplained, and on this model it
is worth about 18 ms a token, 9% of decode.** That is the open question and
it is the whole of the remaining gap.

## A fifth board hazard

5. **`pinfer bench`'s tok/s print is too coarse to hill-climb on at 3B.** At
   5.2 tok/s one decimal is a 1.9% step, so a build that is 0.1% faster can
   print a 1.9% gain and a real 1.5% gain can print as nothing. Two of the
   rows above would have been read backwards from the tok/s column alone.
   Use the millisecond field on the same line, and run the two builds
   alternately in one window.

---

# Spark-X2.5 4B on a Pi 5 — 2026-09-16

Board: syl-demo, Raspberry Pi 5, 4 GB, 4x Cortex-A76 @ 2.4 GHz, kernel
6.18.39+rpt-rpi-2712, gcc 14.2, `performance` governor, **16 KB pages**.
Model: `models/spark-4b.pnf`, 2,725,565,312 bytes.

**The desktop session was stopped for this climb** (`systemctl stop lightdm`),
so these numbers are not comparable with any earlier syl-demo measurement,
including the Ollama head-to-head. It bought 17 MB of RAM and 33 MB of page
cache — nothing — but it made the board a much quieter instrument: prefill's
spread over five runs went from 11% to 0.5%. `ollama` is still resident as an
idle service at 16 MB.

Health, every batch: `throttled=0x0` at every single reading, start to finish.
Idle 46.1 C; 56.0-63.1 C between back-to-back batches; **peak 71.9 C** over a
sustained five-run batch (87 samples at 2 s).

## Byte budget and ceiling

36 layers, hidden 2560, 16 q heads over 4 kv, head_dim 256, intermediate
10240, vocab 131072, tied embeddings, layers [sliding, sliding, sliding, full]
with a 512 window. The MLP is GeGLU through `erff`.

| group | type | MB |
|---|---|---|
| w_gate / w_up / w_down | q4_1 | 589.8 each |
| lm_head (= embedding, tied) | q8_0 | 356.5 |
| wq / wo | q4_1 | 235.9 each |
| wk + wv | q4_1 | 118.0 |
| **weights per decode step** | | **2722.5** |

The weight budget is not the whole traffic. A decode step also walks the KV
cache: 4 kv heads x 256 x 2 bytes x (k and v) = 4 KB per position per layer,
so at the bench's positions 512-576 it is 27 x 512 + 9 x ~544 positions =
**73.1 MB a token**. The honest figure is **2795.6 MB**, and at the 13.04 GB/s
the q4_1 decode gemv sustains in isolation that is **214.4 ms**, a 4.66 tok/s
ceiling rather than the 4.79 the weights alone suggest.

`tests/membw` in this window: 13.84 / 13.34 / 12.88 / 12.41 GB/s at one to
four threads.

## Baseline, and it is also the final result

`tests/climb.sh HOST models/spark-4b.pnf 5`, quiet board, `--draft 0`,
milliseconds rather than the tok/s field (hazard 6):

| | min | median | max | spread |
|---|---|---|---|---|
| prefill ms (512 tok) | 18932.6 | **18973.0** | 19025.8 | 0.5% |
| decode ms (64 tok) | 15260.7 | **15299.2** | 15470.1 | 1.4% |

**prefill 26.99 tok/s, decode 4.183 tok/s, 239.05 ms a token, score 6.667.**
`tests/kcheck` passes. Decode is at 89.7% of the 214.4 ms honest ceiling.
The protocol run printed `decode 4.20` for all five runs — one print step is
2.4% here, which is why every row below is milliseconds.

**Nothing in this section was kept.** Six hypotheses, five of them measured on
the board, and the two that were real were smaller than the spread. The
baseline is the final number. What follows is what the 24.7 ms of F is not.

## Where the decode step goes

`perf record` on a decode-dominated run (`PN_BENCH_PP=8 PN_BENCH_TG=96`), no
code change: LTO leaves `mm_worker`, `attn_worker` and `ew_geglu` as symbols,
so the split is free. `nm -S` finds no `pn_k_attn_scores`, `pn_k_attn_accum`
or `pn_k_gemm_i8`, i.e. LTO and `-finline-limit=3000` both take on gcc 14.2.

| symbol | share | what it is |
|---|---|---|
| `mm_worker` | 91.2% | the matmul, ~212.5 ms a token = **12.81 GB/s** |
| `gemm_small` | 3.3% | the T=8 prefill of this configuration, not decode |
| `pool_worker` | 2.9% | idle spin, not cost — see s2 |
| `attn_worker` | 0.7% | almost nothing at position 8-72 |
| `erff32` + `ew_geglu` | 0.8% | the GeGLU, ~1.8 ms a token |

Position dependence, measured directly by moving the decode window:
`PN_BENCH_PP=8` gives 226.98 ms a token against 239.05 at `PN_BENCH_PP=512`,
so **attention over the KV cache is 12.07 ms** and everything else is flat.
73.1 MB in 12.07 ms is 6.1 GB/s, half of what four readers manage on a pure
stream — this loop is issue bound, which is what c5 concluded and is still the
largest single identified piece of F.

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| s1 | **Fuse w_gate and w_up into one decode matmul.** They are byte-adjacent (gap 0, checked for all 36 layers of spark-4b and all 28 of spark-1.7b) and share one normed row, so at T=1 the pair can run as a single dispatch over 20480 rows; at `pn_k_gemv_threads` = 2 the split lands exactly on the boundary and each reader walks 16.38 MB unbroken instead of 8.19. That is 65% of the byte budget. | **probe-rejected before a single bench run.** `tests/streambw` sweeps per-core run length on the real file with `mm_worker`'s exact row split: at two readers the curve is 12.7-13.3 GB/s from 0.41 MB to 262 MB with no trend, and a first pass that appeared to show a knee at 8.19 MB did **not reproduce** on a second (12.69 -> 13.24 at the same point). Stream length does not matter on this board at any size this model uses. The granite climber implemented the same idea end to end on its model and got -0.03% against a 1.8% spread, independently. | **not written** |
| s1b | The same fusion for wq/wk/wv (also gap 0, also one shared activation; wk and wv are 1.64 MB each, the size q12 measured at 10.2 GB/s) | written and proved bit-identical off-board, then **not measured**: s1's probe rejects the mechanism for both. Kept in the log because the adjacency fact is worth having and the patch was free | **not written** |
| s2 | **The barrier waits for workers it did not invite.** A decode matmul runs on 2 of 4 (`pn_k_gemv_threads`), but `pn_pool_run_n` counted to `n - 1`, so both idle workers were dragged through all ~400 dispatches a token. Lead: a 2-worker pool beat a 4-worker pool at the same `nact` by 1.0% (`PN_THREADS=2` 14678 ms against 14823). Fix: count to `nact - 1` and let an uninvited worker take the generation and nothing else. | **rejected by measurement.** Five alternating pairs: decode 15302.2 -> 15294.5 ms, **-0.05% against a 1.2% spread**; prefill +0.3%. `kcheck` passes and logits are bit-identical, so it is a real test of a real change. The `PN_THREADS` lead did not survive pairing — that batch had a 5% spread. c6's "barriers are not the gap" holds at 4B. | reverted |
| s3 | **GeGLU goes through `erff`, which is far more expensive than `expf`.** Replace it with Abramowitz & Stegun 7.1.28 — degree-6 Horner, four squarings, one divide, `copysignf`, **no exponential at all** — so that gcc vectorises `ew_geglu` whole instead of leaving it scalar around a libm call. | **measured, gated, and still reverted — the prize is not there.** `-fopt-info-vec` on the board confirms the mechanism exactly: "loop vectorized using 16 byte vectors" for `ew_geglu` appears only in the polynomial build. Five alternating pairs: **prefill -0.7%** (and erf won 9 of 9 pairs, so the effect is real), **decode +0.3% slower**. Score +0.03%. GELU max absolute error 9.54e-7 against `erff` over [-30,30]; `ppl --dump-nll` on 8192 positions gives **t = 1.17, indistinguishable** — it passes the quality gate and fails the speed one. | reverted |
| s3b | Then bound it: what is the whole GeGLU worth? `geluf` replaced by the identity — a deliberately wrong answer, run only to price the ceiling. | **0.91% of prefill and 0.43% of decode, total, for making GeGLU free.** Four three-way alternating passes: prefill 19049.5 (base) / 18876.4 (identity) / 18921.8 (erf); decode 15311.9 / 15246.5 / 15294.8. So s3 captures 74% of an available prefill prize that is itself under 1%, and the ceiling on the whole idea is +0.55% of score. **This refutes q11's recorded "~6% of prefill" for this model and board** — and q11 was measured on a 0.8B where the matmul is a fifth of the size. A host (avx2, 32 cores) reported +6.8% prefill for the same patch: with 32 cores the matmul is ~8x faster relative to fixed elementwise work, which inflates every transcendental's share. **A many-core host is not a valid instrument for the share of a scalar loop on a 4-core board.** | — |
| s4 | `pn_k_gemv_threads` = n/2 at 4B shapes, where the matrices are 2-4x the size the policy was tuned on | **unchanged, confirmed.** Decode ms at 1/2/3/4 readers: 19213.9 / **14823.4** / 14945.2 / 16053.3. Two readers win by 30% over one, 0.8% over three and 8.3% over four. `tests/streambw` agrees on pure reads: 13.3-13.8 / 12.7-13.3 / 12.7 / 12.2-12.4 GB/s. | unchanged |
| s5 | **Residency.** 2.7 GB of weights plus 368 MB of KV on a 4 GB board with zram already in use — prove the bench is not paging before trusting any median. | **clean, and the worry was unfounded.** `/usr/bin/time -v` over a decode run: **major faults 0**, max RSS 3.06 GB, minor faults 66,385. zram 58 -> 61 MB across the run, buff/cache flat at 3.2 GB. Also: `pn_alloc` memsets, so the nine full-attention layers hold 304 MB of ring the bench never reaches at the default ctx 8192 — it is resident and idle, but with 3.7 GB available it costs nothing here. It would matter on a smaller board or a longer model. | — |

## Not applicable on this board

- **`MADV_HUGEPAGE` / TLB pressure.** The seed hypothesis assumed 4 KB pages
  and ~700k page walks over a 2.7 GB stream. This kernel uses **16 KB pages**
  (`getconf PAGESIZE` = 16384), four times that TLB reach, and
  `/sys/kernel/mm/transparent_hugepage/` does not exist, so `MADV_HUGEPAGE`
  has nothing to act on. A fact about the kernel, not a measurement.

## Before and after

| | prefill tok/s | decode tok/s | score |
|---|---|---|---|
| before | 26.99 | 4.183 | **6.667** |
| after | 26.99 | 4.183 | **6.667** |

No change was kept. The honest summary is that this file is closer to done on
this model than the 86%-of-ceiling figure suggests: the matmul already runs at
12.81 GB/s against 13.34 for a pure two-thread read of the same file, so
**only ~4% of the decode step is recoverable from the matmul at all**, and
s1-s4 could not find a mechanism that recovers any of it. What is left of the
24.7 ms of F is 12.07 ms of issue-bound attention, ~1.8 ms of GeGLU worth at
most 1.0 ms, and about 10 ms spread across the quantiser, the norms, the rope,
the gate and 289 dispatch boundaries, none of which is individually larger
than this board's run-to-run spread.

## A fifth board hazard, and a note on instruments

5. **`pgrep -f "pinfer|..."` matches its own command line**, and so does the
   ssh whose remote command embeds the pattern. A wait-for-quiet poll built on
   it never returns and reads as a permanently busy board; the same bug in
   `pkill -f` kills the ssh session running it. Use `pgrep -x pinfer` or the
   bracket trick `'[p]infer bench'`, and corroborate with temperature: an idle
   Pi 5 sits near 46-50 C and one mid-bench is 60 C+. Temperature cannot lie
   about whether a board is working.

`tests/streambw.c` is committed with this section because it is what rejected
s1 and s1b in 8 seconds rather than two bench batches. It reproduces
`mm_worker`'s row split — thread i takes run i of each group of `nth` runs,
group after group in file order — over the real model file with no arithmetic,
and sweeps the per-core run length. Run it twice: the first pass here showed a
4% knee that the second did not reproduce, and a single pass would have sent
this climb down a dead end.

---

# Spark-X2.5 4B on a Pi 5, second pass: the gemv's last 4% — 2026-09-16

Board: syl-demo, the same one and the same conditions as the section above —
desktop session stopped (`systemctl stop lightdm`), `performance` governor,
`scaling_cur_freq` 2400000 checked before and after every batch, 16 KB pages,
gcc 14.2. Model `models/spark-4b.pnf`, 2,725,565,312 bytes.

Health, every batch: `throttled=0x0` at every reading, start to finish. Idle
47.2 C, 54-62 C between batches, peak 65.9 C. Nothing here was measured
through a throttle.

The previous section ended with a number and a question: the decode matmul
runs at 12.81 GB/s where a pure two-thread read of the same file runs at
13.34, so about 4% of 91% of a decode step is the only thing left in the
kernel — and nothing it tried recovered any of it. This section prices that
4%, finds it is smaller than it looks and mostly not removable, and then
takes 6.3% out of the *prefill* panel instead.

## Two instruments, because `pinfer bench` cannot answer this

`pinfer bench` measures a whole token. 91% of it is the matmul and the other
9% — attention, GeGLU, softmax — moves with the *values* the matmul produces,
which makes it useless as a control for an ablation that deliberately returns
the wrong answer. Two probes are committed with this section:

- **`tests/gemvbench`** runs only `pn_k_gemm_i8`, over every q4_1/q8_0 matrix
  of a real `.pnf`, with `mm_worker`'s exact row split and a barrier per
  matrix. At T=1 a pass is one decode step's weights and takes 217 ms, so a
  five-rep sweep costs a second rather than a bench batch; at T>1 it runs the
  prefill panel over the same file and prints GMAC/s. It reproduces the real
  engine: 12.51 GB/s against the 12.81 `perf` attributes to `mm_worker`, the
  0.3 GB/s being its pthread barriers where the engine has a spin pool.
- **`tests/rowbw`** reads the same bytes two ways — each q4_1 row front to
  back, and in the order `dot_q4_i8` consumes it — to ask whether the row's
  three interleaved streams cost bandwidth.

Every number below was taken twice. `tests/membw` in these windows: 13.84 /
13.36 / 12.89-12.95 / 12.44-12.49 GB/s at one to four threads.

## Baseline

`tests/climb.sh`-equivalent, five runs, first discarded, milliseconds
(hazard 6 — one tok/s print step is 2.4% here):

| | min | median | max | spread |
|---|---|---|---|---|
| prefill ms (512 tok) | 18951.5 | **18967.4** | 19130.1 | 0.94% |
| decode ms (64 tok) | 15244.8 | **15293.8** | 15314.5 | 0.46% |

**prefill 26.99 tok/s, decode 4.185 tok/s, score 6.669** — the previous
section's baseline to three digits.

## Pricing the decode gemv's arithmetic, before writing anything

An ablation ladder in `dot_q4_i8`/`dot_q8_i8`: the same bytes in the same
order with parts of the arithmetic removed. `tests/gemvbench`, two readers,
2715.8 MB a pass, four reps, run twice:

| | ms | GB/s | vs real |
|---|---|---|---|
| the kernel as it is | 217.0 | 12.51 | — |
| **loads only** — no SDOT, no unpack, no scales | **211.0** | **12.87** | **-2.8%** |
| no nibble unpack (SDOT the packed byte) | 213.2 | 12.75 | -1.7% |
| no fp16 scale convert, no fold, no FMAs | 216.3 | 12.56 | -0.3% |
| as it is, quant loads issued as `LDNP` | 217.2 | 12.50 | +0.1% |

End to end the same ablation says the same thing: three alternating triples of
`pinfer bench`, decode 15306 -> 14953 ms, **-2.3%** of a decode step, prefill
flat across every level as it must be (the panel is a different kernel).

**So the whole arithmetic of the decode matmul is 2.8% of the matmul, 2.3% of
a decode step and 1.7% of score — and that is the ceiling with every
instruction deleted.** Two thirds of it is the nibble unpack, which is one
`vandq_u8` and one `vshrq_n_u8` per sixteen bytes of quants: one instruction
per operand produced, which is the floor for producing them at all. The whole
fp16-scale epilogue — two `pn_ld4h`, the `pn_fold4`, the convert, the multiply
and two FMAs — is 0.3%.

There is no 3.6% in this kernel. There is 0.3% that could be restructured and
1.7% that is arithmetically necessary.

## Where the rest of the 4% is, and it is not the layout

`tests/rowbw` on the real file, two readers, cols 2560 (row 1600 B) and cols
10240 (row 6400 B), three reps each, run twice — first rep of each pair is
cold and discarded:

| | GB/s |
|---|---|
| linear (each row front to back) | 13.30 / 13.32 / 13.35 / 13.37 |
| grouped (`dot_q4_i8`'s order) | 13.30 / 13.34 / 13.36 / 13.37 |
| `tests/membw`, two threads, same window | 13.35 |

**Identical, and both at the two-thread membw plateau.** A q4_1 row is three
ascending streams — `wd`, `wm` and the quants — consumed 64 bytes of quants
and 8+8 bytes of scales at a time, and two readers make that six streams for
the prefetcher. It costs nothing. Repacking the format to interleave the
scales with the quants would buy nothing, and that is worth knowing because
it is the expensive idea this layout invites.

That leaves the gap as: 2.8% arithmetic, ~1.5% barriers (253 of them in a
gemvbench pass; the engine's spin pool is cheaper), and per-row overhead.

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| t1 | **Bound the prize first.** Strip the arithmetic out of `dot_q4_i8`/`dot_q8_i8` and leave the loads, then put it back one layer at a time | the table above. **2.8% of the matmul, 2.3% of decode, 1.7% of score is the whole prize with every instruction deleted**, and 68% of it is an unpack that is already one instruction per operand. This is the answer to the question the previous section left open | — |
| t2 | The row's three interleaved streams cost bandwidth; a repacked layout would read them as one | **no.** `tests/rowbw`: grouped and linear both read 13.30-13.37 GB/s, equal to two-thread `membw`. Twice. The layout is free | not written |
| t3 | **`LDNP`.** A decode weight is read once and never re-read, so 2.7 GB of it streams through L1 and L2 evicting the activation and the KV rows. No intrinsic reaches `LDNP`; inline asm does | **exactly nothing**: 217.2 ms against 217.0, twice, spread 0.3%. This is the last untried item of the seed list and it is now tried. The A76's memory system does not reward being told about non-temporality any more than it rewarded `PRFM` | reverted |
| t4 | **Two rows against one pass over the activation.** At T=1 nothing amortises the activation: the whole quantised row is re-read for every weight row, eight 16-byte L1 loads per four-block group. Two rows share them — 22 loads per group-pair where two independent rows cost 32 — with the same operations in the same order per row, so it is bit-exact by construction | **rejected, and badly: 11.43 GB/s against 12.50, -8.6%**, reproduced in two alternating pairs. Two rows 1600 bytes apart advancing in lockstep is not one ascending run per core, and this is c8's finding again on a geometry c8 never saw. The A76 prefetcher's preference for a single stream per core costs more than a third of the load slots are worth | reverted |
| t5 | Then the barriers, with the arithmetic already priced | ~1.5% of a `gemvbench` pass for 253 `pthread_barrier`s — and the engine's spin pool is cheaper than that. Consistent with c6, g2 and s2; not re-litigated | — |

## So the gemv is done, and prefill was not

With the decode matmul priced at 1.7% of score in total, the rest of the
session went to prefill, which is 25% of the objective and had been tuned on
1B-shaped matrices. `perf record` on a prefill-dominated run
(`PN_BENCH_TG=1`), no code change:

| symbol | share |
|---|---|
| `mm_worker` | **86.4%** |
| `attn_worker` | 8.6% |
| `erff32` + `expf` + `ew_geglu` | 2.8% |
| `pn_matmul` (the activation quantiser) | 0.5% |
| everything else | 1.7% |

The same ablation method on the panel — `tests/gemvbench` at T=64, four
threads, a quarter of each matrix's rows so a pass stays near a second, five
reps, run twice:

| | GMAC/s | vs real |
|---|---|---|
| the panel as it was | 116.5 | — |
| the four-row pack skipped entirely | 125.3 | +7.6% |
| the q4_1 min FMA dropped | 126.8 | +8.8% |
| the whole float epilogue dropped | 146.3 | +25.6% |

and with the working set small enough to stay in cache (one thread, four rows
per matrix) the pack costs 4.4% rather than 7.6% — so 4.4% of it is its
instructions and 3.2% is the DRAM miss it has nothing to overlap with.

The `-S` output is what the win came out of. Per column per block the panel
issues eight `SDOT`s and seven other vector ops, and two of the seven are the
second accumulator: a `MOV` to zero it and an `ADD` to fold it back in.

| # | hypothesis | result | kept |
|---|---|---|---|
| t6 | **One int32 accumulator per column, not two.** Two keep the SDOT chain off its own latency, but the four columns of a group already supply four independent chains, and the second accumulator costs a zeroing MOV and a vector ADD out of the fifteen vector ops per column that are not SDOTs | **yes, and it is the whole of this section's win.** `gemvbench` over the whole of spark-4b, the two builds alternating, seven reps each, twice: **117.0 -> 124.4 GMAC/s, +6.3%**, spread under 1%. End to end, six alternating pairs: **prefill 19075.1 -> 18211.1 ms, -4.5%, and the new build won all six pairs**; decode 15593.3 -> 15566.1 ms, i.e. nothing (-0.17%), which is right because decode does not enter the panel. int32 addition is exact, so the block sum is the same integer and **`pinfer logits` over 70 tokens is byte-identical on both the int8 and the `PN_NO_I8` path, on spark-4b and granite-4.2-3b** | **kept** |
| t7 | The panel's four-column group was chosen against 1B shapes; 4B matrices want a wider one | **unchanged, confirmed.** GMAC/s at group widths 2 / 3 / 4 / 5 / 6 / 8: 110.9 / 114.4 / **116.5** / 114.4 / 114.1 / 114.5 with two accumulators, and 124.4 / — / **124.4** / — / 121.3 / 119.8 with one. Four is the maximum in both, and past it the accumulators and the eight weight vectors stop fitting. The sweep was written as a `switch` over six clones of `panel_gemm` and then **reverted with the rest of the scaffolding**, because six clones of a kernel that big is exactly the LTO-unit growth c2 records as costing 4% of prefill | reverted |
| t8 | The pack is the only place a prefill weight is read from DRAM and it has nothing to overlap the miss with, so prefetch the next panel's four rows during the current one — one line per four blocks, which is the rate the pack consumes them at, and a full panel of `panel_gemm` for them to arrive in | **no.** 122.8 GMAC/s against 123.5, twice, i.e. inside the spread and on the wrong side of it. The four rows of a panel are contiguous and ascending and the hardware prefetcher is already following them into the next panel; the 3.2% the hot/cold pair attributes to memory is not reachable this way. s4's prefetch works in the small-T kernel and does not work here | reverted |

## Before and after

Six pairs of the two builds alternating in one window, which is the only
measurement here with any authority: the board drifted about 2% between the
baseline window at 02:00 and the last window at 04:00, so the two standalone
batches are NOT comparable with each other and the paired table is.

| | prefill | decode | score |
|---|---|---|---|
| before | 19075.1 ms = 26.84 tok/s | 15593.3 ms = 4.104 tok/s | 6.563 |
| after | **18211.1 ms = 28.12 tok/s** | 15566.1 ms = 4.112 tok/s | 6.649 |
| | **-4.5%, six pairs of six** | **-0.17%, i.e. unchanged** | **+1.32%** |

Holding decode fixed at the paired value, which is the honest reading of it,
the claim is **prefill +4.8% tok/s, decode unchanged, score +1.17%**.

The standalone batches, five runs each, first discarded, for continuity with
the sections above — and as an illustration of hazard 6 and of drift:

| | prefill ms min/med/max | decode ms min/med/max |
|---|---|---|
| before, 02:00 window | 18951.5 / **18967.4** / 19130.1 | 15244.8 / **15293.8** / 15314.5 |
| after, 04:00 window | 18164.9 / **18201.5** / 19171.9 | 15573.4 / **15580.3** / 15681.2 |

The "after" decode column is 1.9% worse than the "before" one for a change
that cannot touch decode, and the paired run of the same two builds says
-0.17%. Whatever the board is doing between 02:00 and 04:00, it is not the
kernel — read the paired table, not this one.

Two other models, same method, three and four pairs, each file warmed twice
before the window:

| model | prefill before -> after | decode before -> after |
|---|---|---|
| lfm2.5-1.2b | 5504.0 -> 5160.1 ms (**-6.2%**) | 4540.4 -> 4498.6 ms (-0.9%, inside spread) |
| granite-4.2-3b | 16277.2 -> 15647.8 ms (**-3.9%**) | 12989.5 -> 12919.3 ms (-0.5%, inside spread) |

## No regression

- `tests/kcheck` passes on the board against `spark-4b`, `granite-4.2-3b` and
  `lfm2.5-1.2b`, and on `ref` and `avx2` on the dev host. No new case was
  needed: the change is inside `panel_gemm`, which kcheck already covers at
  T = 64 and at every row split it makes.
- **Byte-identical logits.** `pinfer logits --ids <70 ids> --all` gives the
  same md5 before and after on `spark-4b` and `granite-4.2-3b`, on the int8
  path and on `PN_NO_I8=1`. T = 70 is past `PN_SMALL_T`, so it is the panel
  that ran. This is the proof rather than the assertion that reassociating an
  int32 sum is exact; no ppl gate is needed and none was run.
- `nm -S ./pinfer` still finds no `pn_k_attn_scores`, `pn_k_attn_accum` or
  `pn_k_gemm_i8`, so LTO and `-finline-limit=3000` still take with the change
  in. t7's `switch` over six clones of `panel_gemm` was reverted partly for
  that reason.

## What the decode gemv is, now that it is priced

The previous section's open question was where the 4% between 12.81 GB/s and
13.34 goes. The answer, measured three ways:

- **2.8% of the matmul is all of its arithmetic** — every SDOT, every mask,
  every shift, every scale. Two thirds of that is the nibble unpack, at one
  instruction per operand produced.
- **0% is the row layout.** Three interleaved streams read exactly as fast as
  one linear one, at the two-thread `membw` plateau.
- **~1.5% is the barriers** in the probe, and the engine's spin pool is
  cheaper than the probe's `pthread_barrier`s.

So `dot_q4_i8` is within about 1% of what its own instruction stream allows,
and the ceiling on any rewrite of it is **1.7% of score with the arithmetic
deleted entirely**. That is the number to weigh the next idea against, and it
is small enough that the answer for this backend on this board is: the decode
gemv is done. What remains of a decode step is 12.07 ms of issue-bound
attention (s2 above) and about 10 ms spread over the quantiser, the norms, the
rope and 289 dispatch boundaries, none of them individually larger than the
run-to-run spread.

## A seventh board hazard

7. **Benching a second big model between two runs of the first voids the
   window.** A batch taken right after `pinfer logits` had walked
   `granite-4.2-3b` read `membw` 11.98 GB/s at one thread instead of 13.84,
   prefill 20.1-28.7 s instead of 19.0, and every number in it was junk: two
   2.4-2.7 GB files do not both fit in a 3.2 GB page cache, so the batch was
   re-reading the model off the SD card. It looks exactly like a kernel
   regression, and the run-to-run spread within the batch (19.8 to 28.7 s)
   is the only thing that says otherwise. **Run `tests/membw` on the model
   file at the start of every window** - it reads the file, so it prices the
   page cache as well as the memory system, and 13.8/13.4 at one and two
   threads is this board's "the file is resident" signature. Re-warm with
   `cat model.pnf > /dev/null` (0.34 s warm, tens of seconds cold) and throw
   the window away.

---

# Attention on Granite 4.2-3B — 2026-09-16

Board: `pi5c`, Raspberry Pi 5, 4 GB, 4x Cortex-A76 @ 2.4 GHz, NVMe, Debian
6.12.25-rpi-2712, gcc 12.2, 16 KB pages, 5A supply. `performance` governor and
`scaling_cur_freq` 2400000 checked before every batch, `/proc/loadavg` under
0.5 at the start of every window, the first run of each window thrown away.
`vcgencmd get_throttled` read after every batch and **read `0x0` every time**:
46.1 (idle) / 64.8 / 51.0 / 49.4 / 71.4 / 67.0 / 67.5 / 63.7 / 69.2 / 69.7 /
71.4 / 54.9 / 68.1 / 68.1 / 66.4 C. **Peak 71.4 C**, against the 65.9 C the
Granite section above recorded on the same board; this session ran longer
back-to-back batches. Still well under where this board throttles, and the
register never moved.

Model: `models/granite-4.2-3b.pnf`, 2,402,822,592 bytes, 40 layers, 40 q heads
over 8 kv (G = 5), head_dim 64, full attention, KV 81.9 KB/token. `main`
already carries the G = 5 attention case from the Granite section (g1), so
that build is the baseline here.

`tests/membw` in these windows: 13.84-13.85 / 13.34-13.36 / 12.90-12.91 /
12.43-12.48 GB/s at one to four threads, the same to 0.4% as the previous
session. `nm -S ./pinfer` finds no `pn_k_attn_scores`, `pn_k_attn_accum` or
`pn_k_gemm_i8`, so LTO and `-finline-limit=3000` still take on gcc 12.2.

## Pricing the prize before touching anything

g1 concluded "not attention" because taking 12.3% out of the attention kernel
moved decode by nothing. That is a statement about the size of the cut, not
about the size of attention, so the first measurement here is the share
itself: a temporary timer around `pn_pool_run(attn_worker, &a)` in `pn_attn`
(removed again; `--draft 0`, so the prompt-lookup phase is not in the count).

| | attention ms | phase ms | share |
|---|---|---|---|
| prefill, 512 tokens | 1713.8 | 15802.7 | **11.0%** |
| decode, 64 tokens at position 512-576 | 548.2 | 12132.9 | **4.5%** |
| decode, 64 tokens at position 2048-2112 | ~2065 | 13680.3 | ~15% |

So **attention made free is worth 0.25 x 11.0 + 0.75 x 4.5 = 6.1% of score**
on this model, and no more. That is the ceiling every row below is measured
against, and it also says where the leverage is: attention is two and a half
times bigger a share of prefill than of decode, so under this objective the
two halves of the prize are about equal.

## The instrument

`tests/attnbench` is committed with this section. It is one decode token's
attention — 40 layers x 8 kv heads x 544 cached positions, 49.8 MB of fp16
cache, the pool splitting (layer, kv head) items exactly as `attn_worker`
splits them, the score row stride the engine's 8256 rather than something
convenient — with the old and the new path alternating in one process and a
float-by-float comparison of the two outputs, so bit-exactness is settled for
free. Single threaded its spread is under 0.5% against 0.9-1.8% end to end,
and it separates scores, softmax and accumulate. **At four threads its medians
are worth much less** (spread 20-30%: four pool threads on four cores against
the same machine's ssh and daemons), so every row below is decided on the
single-threaded figure and then confirmed end to end. Single threaded, the
baseline token divides scores 12.08 / softmax 7.15 / accum 9.56 = 31.2 ms.

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| h1 | `pn_softmax_inplace` accumulates the sum in `double`, which stops gcc vectorising the exp pass; make it `float` | **rejected, and the premise is wrong.** `-fopt-info-vec` on the board, gcc 12.2: of the three loops in that function only the third (`x[i] *= inv`) vectorises, and the exp pass cannot vectorise with *either* accumulator because it contains a call to `expf`. Measured anyway: softmax 7.26 -> 6.97 ms of a 31.2 ms token's attention, i.e. **0.9% of attention and 0.04% of a decode step**, for a change that alters arithmetic and would need a ppl gate of its own. The right fix for that loop is h6 | not taken |
| h2 | Batch the query heads against one pass over the cache | **already done, one level down.** `PN_DOTX_BODY(G)` loads the K row once and runs all G query heads against it, and g1 added the G = 5 case. There is nothing left at that level. What is left is one level *up*: both kernels are called once per cached position, so the traversal order is fixed from outside, and it is the wrong order for the accumulate | — |
| h3 | Give the kernels the whole run of positions (`pn_k_attn_scores_n`, `pn_k_attn_accum_n`) so each picks its own traversal. The accumulate then puts head_dim outside and positions inside: at G = 5, head_dim 64 the old order re-loads and re-stores the whole 5 x 64 output block for *every* position — 80 loads and 80 stores against 96 vector ops of arithmetic, so it runs against the single store port rather than the two ASIMD pipes | **yes.** Single threaded, medians of five: **accum 9.56 -> 5.59 ms (-42%)**, scores 12.08 -> 10.43 (-14%, from dropping the per-position `PN_MAX_GROUP` stack array and folding the scale into the kernel), attention 31.2 -> 23.2. **Bit-identical**: for a given output element the FMAs happen in the same ascending order with the same operands, and a position whose weights are all zero contributes an exact zero instead of being skipped. `PN_ACC_DB`, the head_dim slice held in registers, at 4 / 8 / 16 / 32: 10.15 / 6.81 / **5.59** / 6.16 ms — 32 spills 40 accumulators and 4 walks V sixteen times | **kept** |
| h3b | The V rows are then walked head_dim/`PN_ACC_DB` times instead of once, which is free at head_dim 64 and is not at 256 | **caught by measuring another geometry before keeping it.** A Spark-shaped 36 x 4 kv x G=4 x head_dim 256 read **+7.4% slower**, because 16 passes over a 278 KB run of V rows is 16 trips to L2. Fixed by chunking the position loop so the V footprint held across the passes is `PN_ACC_KB`. At 8 / 16 / 32 / 64 / 1024 KB the three geometries read: granite -28.8 / -28.8 / **-30.0** / -30.3 / -30.4%, spark -11.4 / -10.6 / **-9.7** / -6.5 / **+5.4**%, qwen -9.9 / -11.2 / **-10.7** / -0.1 / +1.8%. 32 KB is the compromise | **kept** |
| h4 | The head_dim loop inside the scores body has a runtime trip count, so an eight-iteration loop spends as much on its own bookkeeping and address arithmetic as on arithmetic. Specialise it on `head_dim == 64` so it is fully unrolled with constant offsets | **yes, and it is the largest single row here.** scores **10.43 -> 6.53 ms (-37%)**, bit-identical. It is the *literal* that does it and not the unrolling: `#pragma GCC unroll` 2 / 4 / 8 on the runtime loop reads 9.65 / 9.75 / 10.31 ms, and a literal 64-lane block inside a runtime outer loop — the general form, which would have covered every head_dim — reads 11.17. gcc needs the whole nest bounded at compile time before it will use immediate offsets. `vld1q_f32_x2` for the two halves of the query row was tried on top and is worse (attention 20.16 against 19.32 ms). Affordable because these entry points are called once per (layer, kv head) rather than once per position, so unlike the pair they replace they do not have to fit the inline budget | **kept** |
| h4b | Then the same literal treatment for head_dim 128 and 256, which is what the other two models in the fleet use | **measured and not kept.** At head_dim 256 it is worth **-25% of scores at G = 4** (12.65 -> 9.51 ms, a Spark-shaped geometry) and **+20% at G = 8** (1.98 -> 2.37), where 32 unrolled chunks against 16 accumulators spill. It also takes `pn_k_attn_scores_n` from 22 KB of text to 123 KB. Worth having for a model that is G <= 4 at head_dim 256, and not worth it unconditionally — recorded here rather than guessed at by whoever owns those models. **Taken in the section below, and neither negative reproduced: without the `#pragma GCC unroll 8` that came with the literal, G = 8 is -46.7% rather than +20% and the symbol grows to 35 KB rather than 123 KB. Read the -25% as sound and the +20% and the 123 KB as not reproduced.** | superseded |
| h4c | And the same for the accumulate | **no.** `head_dim == 64` as a literal there: attention 18.88 against 18.98 ms and accum 5.82 against 5.85, i.e. nothing. Its inner loop is over *positions* — hundreds of them — so the head_dim loop's bookkeeping is already amortised. The win in h4 is specific to a loop whose whole trip count is eight | reverted |
| h5 | Fold the row maximum into the scores kernel: it has every score in a register as it writes it, so the softmax's first pass over the row is redundant | **yes.** softmax 7.14 -> 6.32 ms and scores 6.53 -> 6.87 (the compare is not free), attention 20.4 -> 18.9 ms, **-7%**, bit-identical. An ablation that deletes the max pass outright prices it at 1.19 ms, so the fold captures two thirds of it; vectorising the max pass in place instead would have captured 1.03 ms and needed a kernel of its own | **kept** |
| h6 | What is left of softmax is the exponential. A NEON `expf` — Cody-Waite range reduction and a degree-6 Taylor, one ulp at the end of the reduced range — as `pn_k_softmax_row`, with the sum and the normalise pass vectorised along with it | **yes, and gated.** softmax **6.32 -> 1.82 ms (-71%)**, which is *below* the 1.73 ms an ablation that deletes `expf` outright measures, because the normalise pass vectorises too. Attention 18.9 -> 14.57 ms. Not bit-exact: `tests/kcheck` measures max relative error **2.6e-7** against a double reference (the scalar path's own is 1.1e-7) and the microbench max absolute error 6.0e-8 over 102400 attention outputs. **`pinfer ppl --dump-nll` over 8192 positions, `pinfer-tools nllcmp`: difference +0.0000 nats, paired standard error 0.0009, `t = 0.04`, indistinguishable.** A degree-5 polynomial was 0.13 ms faster and 25 ulp, which is not a trade worth making | **kept** |
| h7 | c9's position split rather than a head split, for geometries whose item count does not divide by the pool | **not applicable to this model, and the arithmetic says why.** A work item is one (column, kv head) pair. At decode T = 1 over 8 kv heads and 4 threads that is 8 items and two full rounds, so `splits` stays 1 and no thread idles; at prefill T = 64 it is 512 items. The round-robin `it += nth` also spreads the columns evenly, so the `n` per item is balanced to within one chunk. There is nothing here for it to fix; it still wants the model c9 describes | not tried |

## What the kernel change is worth, measured where it happens

One decode token's attention, single threaded, medians of five, `tests/attnbench`:

| geometry | scores | softmax | accum | total | |
|---|---|---|---|---|---|
| **granite** 40 x 8 kv, G=5, hd 64 | 12.08 -> **6.87** | 7.15 -> **1.82** | 9.56 -> **5.85** | 31.20 -> **14.57** | **-53.3%** |
| spark-shaped 36 x 4 kv, G=4, hd 256 | 13.32 -> 12.57 | 2.58 -> 0.66 | 12.59 -> 10.76 | 31.38 -> 24.05 | -23.4% |
| minicpm-shaped 24 x 2 kv, G=8, hd 64 | 2.66 -> 1.87 | 1.71 -> 0.44 | 2.26 -> 1.39 | 7.46 -> 3.68 | -50.7% |
| qwen-attn-shaped 6 x 2 kv, G=8, hd 256 | 2.06 -> 2.00 | 0.43 -> 0.11 | 2.05 -> 1.62 | 5.12 -> 3.76 | -26.7% |
| granite at 64 cached positions | 1.48 -> 0.97 | 0.93 -> 0.24 | 1.20 -> 0.76 | 3.86 -> **1.93** | -50.0% |

The two head_dim-256 rows gain half as much because h4 does not apply to them
(see h4b) — their scores kernel is unchanged apart from dropping the stack
round-trip.

And in the engine, with the timer back in (`--draft 0`, two runs each, which
agree to 0.8%):

| | attention ms | share of the phase | |
|---|---|---|---|
| prefill, before / after | 1713.8 / **879.1** | 11.0% -> 5.9% | **-48.7%** |
| decode, before / after | 548.2 / **366.9** | 4.5% -> 3.1% | **-33.1%** |

-834.7 ms of prefill and -181.3 ms of decode, against -833 and -128 measured
end to end below. The prefill numbers agree to 0.2%; decode's paired median
moved less than the timer says the op did, which is what a 1% effect against a
1.5% spread looks like.

## Before and after

`tests/climb.sh HOST models/granite-4.2-3b.pnf 6`, cold run discarded, quiet
board, min / median / max:

| | prefill tok/s | decode tok/s | score |
|---|---|---|---|
| before | 32.10 / **32.30** / 32.50 | 5.30 / **5.30** / 5.30 | **8.33** |
| after | 33.70 / **34.10** / 34.20 | 5.30 / **5.40** / 5.40 | **8.53** |

Hazard 6 still applies to that decode column: 5.3 and 5.4 are adjacent prints.
The authority is the paired alternating measurement in milliseconds — **ten
pairs**, five with the baseline first and five with it second, so that neither
a warming board nor the order within a pair can be the effect:

| | prefill | decode | score |
|---|---|---|---|
| before | 15893.0 ms = 32.215 tok/s | 12055.8 ms = 5.3087 tok/s | 8.332 |
| after | 15059.8 ms = **33.997 tok/s** | 11928.0 ms = **5.3655 tok/s** | **8.513** |
| | **-5.24% (+5.53% tok/s)** | **-1.06% (+1.07% tok/s)** | **+2.18%** |

Prefill's ten runs do not overlap at all (before 15756.6-15987.4, after
14963.2-15218.9). Decode's do (before 12004.8-12215.9, after
11883.0-12059.5), but nine of the ten pairs favour the new build and the
reversed-order batch on its own separates completely (after 11883.0-11989.1
against before 12004.8-12212.6). **The honest claim for decode is about 1%**,
which is what a 33% cut in something that is 4.5% of the step should give.

That is 2.18% of a 6.1% ceiling, i.e. a little over a third of everything
attention has to give on this model.

## Quality

Everything through h5 is bit-identical, by construction and by measurement
(`tests/attnbench` reports 0 of 102400 output floats differing; `tests/kcheck`
compares the run-at-a-time kernels against the per-position pair directly,
including the ring-wrap split and the zero weights the old loop skipped). h6
is not, and it is the only thing in this section that moves an output:

- `pn_k_softmax_row` max relative error against a double reference: **2.6e-7**,
  where the scalar path it replaces measures 1.1e-7 on the same test.
- Attention outputs: max absolute error **6.0e-8** over 102400 of them.
- Logits: `pinfer logits --ids 0,1000,...,7000 --all` moves in the third and
  fourth significant figure (largest among the printed top-ten: 10.4022 ->
  10.4521) and the argmax does not move at any of the eight positions. The
  amplifier is not the softmax, it is the int8 activation quantiser: a change
  of 1e-7 in an activation occasionally lands on the other side of a bucket,
  which is the same effect the "Small T" section above measured.
- **The gate: `pinfer ppl` over 8192 positions of 197 KB of prose, both builds
  on the same text, `pinfer-tools nllcmp`: 2.7926 against 2.7926 nats,
  difference +0.0000, paired standard error 0.0009, `t = 0.04`.**

`tests/kcheck` passes on `neon-dp` against the 3B file on the board and on
`ref` and `avx2` on the dev host, with ten new `check_attn_n` cases (position
counts either side of the accumulate's 256-position chunk, head dims past the
16-wide slice, and group sizes with no case of their own) and four
`check_softmax_row` cases.

## What is left in attention, for whoever is next

After this, one token's attention is scores 6.87 / softmax 1.82 / accum 5.85 =
14.57 ms single threaded, and it is 5.9% of prefill and 3.1% of decode — a
3.8% ceiling on the score if the rest of it were free.

- **scores is 6.87 ms for 174,080 cache positions = 95 cycles each, against a
  59-cycle floor** (111 ASIMD ops over two pipes). The remaining 36 is not the
  operands: the ablation in h4's row says pinning both of them is worth 17%.
  Two things in it were not tried — zeroing the accumulators with the first
  chunk's `fmul` instead of ten `movi` (bit-exact, maybe 5%), and folding four
  accumulators through a 4x4 transpose instead of four `vaddvq` (not
  bit-exact, maybe 8% of scores).
- **accum is 5.85 ms = 80 cycles a position against a 48-cycle floor.**
- **softmax is 1.82 ms and 1.73 of that is not the exponential any more**, so
  there is nothing left in it.
- The two per-position entry points `pn_k_attn_scores` and `pn_k_attn_accum`
  are no longer on the engine's hot path; they survive as the cold fallback
  for group sizes with no case and as what `tests/kcheck` checks the new pair
  against. Whether `-finline-limit=3000` is still load-bearing now that they
  are not inlined into the attention loop (c2) was not re-measured.
  **It was, in the section below: it is worth 2.80% of score on minicpm5-1b,
  and `nm -S` on those two symbols no longer detects what it protects.**

---

# Attention on Spark-X2.5 4B: h4b, on the model it was recorded for — 2026-09-16

The section above rewrote attention run-at-a-time on one model and left one
thing measured but not taken: **h4b**, the `head_dim == 256` literal, recorded
as "-25% of scores at G = 4 and **+20% at G = 8**, `pn_k_attn_scores_n` from
22 KB of text to **123 KB**, worth having for a model that is G <= 4 at
head_dim 256 and not worth it unconditionally". This section puts that model
in front of it.

Three answers, and the second and third are the useful ones:

1. The run-at-a-time rewrite **transfers**, but it is worth much less here
   than on the model it was built for: **+1.91% of prefill and nothing at all
   on decode**, against Granite's +5.53% and +1.07%. Spark's attention is a
   smaller share of its step, and the reason is in the file's own metadata.
2. **h4b's two negatives did not reproduce.** Neither the +20% at G = 8 nor
   the 123 KB of text appears in any of the six builds tried here. With the
   literal and nothing else, **G = 8 is the biggest winner of all (-46.7% of
   scores)**, so there is nothing to key on but `head_dim`, and the symbol
   grows 25,820 -> 35,264 bytes rather than to 123 KB.
3. The same treatment at **head_dim 128** is worth more than at 256 and was
   never on anyone's list: **+5.32% of prefill and +0.95% of decode on
   MiniCPM5-1B, +2.02% of score**, ten rounds out of ten.

Board: `pi5c`, Raspberry Pi 5, 4 GB, 4x Cortex-A76 @ 2.4 GHz, NVMe, Debian
6.12.25-rpi-2712, gcc 12.2, 16 KB pages, 5A supply, all-metal case.
`performance` governor and `scaling_cur_freq` 2400000 checked with every
batch, the first run of every window thrown away. `vcgencmd get_throttled`
read after every round of every batch — **thirty consecutive reads of `0x0`**
— and `scaling_cur_freq` 2400000 on all thirty. Temperatures: 49.4 (idle) /
51.0 / 51.6 / 56.5 / 65.9 C in the microbench and logits windows, then
65.9-68.1 C across the spark batch, 65.3 C across the minicpm batch and
65.9-68.1 C across the granite batch. **Peak 68.1 C**, against the 71.4 C the
section above recorded on this board. Nothing to report.

Models. `models/spark-4b.pnf` landed on this board during the session, so it
was checked both ways before it was benched: **2,725,565,312 bytes**, stable
across a 20-second re-stat, and `pinfer info` digest
`0c238c72f061b0ceb71b34b4a48349192a11a08d1a86ddbc4d52ee4a5b07ffb8` identical
to the desktop copy's. 36 layers, 16 q heads over 4 kv (**G = 4**),
**head_dim 256**, 27 sliding layers capped at a 512-position window and 9
full, KV **36.0 KB/token**. `models/granite-4.2-3b.pnf` (G = 5, head_dim 64,
KV 81.9 KB/token) is the control. `models/minicpm5-1b.pnf` (805,718,912
bytes, G = 8, **head_dim 128**) was brought over because it is the model c2's
inline-budget measurement was taken on, and it turned out to be the biggest
prize here.

`tests/membw` on the model file at the start and end of every window, which
is this board's "the file is resident" signature (hazard 7):

| window | start | end |
|---|---|---|
| spark-4b | 13.85 / 13.41 / 12.99 / 12.48 | 13.82 / 13.36 / 13.00 / 12.46 |
| minicpm5-1b | 13.85 / 13.20 / 12.63 / 12.01 | 13.82 / 13.26 / 12.71 / 12.13 |
| granite-4.2-3b | 13.83 / 13.40 / 12.82 / 12.47 | 13.84 / 13.36 / 12.82 / 12.35 |

Every one-thread figure is 13.82-13.85 against the 13.84-13.85 the section
above recorded, i.e. **0.2%**, and each window was re-warmed with
`cat model.pnf > /dev/null` after the previous model had been walked thirty
times. The minicpm column sits lower at two to four threads because the file
is 805 MB rather than 2.4-2.7 GB, not because anything was evicted; the
one-thread figure is the one that moves when it is.

## Why Spark has less to give than Granite did

Before touching anything: the same ratio that made attention worth 6.1% of
Granite's score makes it worth less here, and it is readable off the two
files. Granite carries **81.9 KB of KV per token** over 40 full-attention
layers; Spark carries **36.0 KB** over 36 layers of which 27 never look back
further than 512 positions. At the bench's decode position (512-576) a
Granite token's attention walks 544 positions in every one of its 40 layers,
and a Spark token walks 512 in 27 of its 36 and ~545 in the other 9 — but
over a cache row that is four times narrower per kv head, and with 4 kv heads
rather than 8.

So the prediction before the first bench was that the rewrite transfers in
kind and not in size, and that is what happened. Recorded here because it is
the cheap half of "does it transfer": the answer was available from
`pinfer info` and cost no bench time.

## The instrument, and one change to it

`tests/attnbench` as the section above left it, plus **`PN_AB_PREPS`**, which
repeats the profiled pass and reports **medians** of scores / softmax / accum
instead of a single pass. One profiled pass spreads 2-4%, which is the size
of several of the differences weighed against each other below. Every scores
figure here is a median of nine, and every comparison was taken three times
with the builds alternating inside one window; the three windows agree to
under 0.5%.

Six builds, all from this tree, differing only in flags:

| build | what it is |
|---|---|
| `off` | `-DPN_HD_LIT=0`. **Reproduces `main` exactly**: 341,097 bytes of text and `pn_k_attn_scores_n` at 25,820, both identical to a plain `main` build |
| `cand` | the default, i.e. what this section keeps |
| `u0` / `u8` / `u32` | head_dim 256 for G <= 4 only, with no pragma / `unroll 8` / `unroll 32` |
| `p8` | `cand` with `PN_UNROLL8` added back at head_dim 256, to try to reproduce h4b as recorded |
| `noil` | `cand` built with `LTOFLAGS=-flto=auto`, i.e. without `-finline-limit=3000` |

`tests/climb.sh`'s measurement, but with the builds alternating inside one
window on the **millisecond** field and the order reversed at the halfway
round (hazard 6), ten rounds, first round discarded.

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| h4b2 | Take h4b as recorded and give head_dim 256 the literal | **yes, and it is worth what the handover guessed on Spark and much more elsewhere.** scores at G = 4, head_dim 256, n = 512: **12.64 -> 8.96 ms, -29.1%**, against the -25% recorded. Bit-identical | **kept** |
| h4b2a | The `#pragma GCC unroll 8` that the head_dim-64 case carries should come along | **no, and at 256 it is not even the same instruction.** At 64 the pragma asks for a *full* unroll of an eight-iteration loop; at 256 it asks for a partial unroll of a 32-iteration one. Measured, head_dim 256 at G = 4 with only G <= 4 instantiated: no pragma **8.99**, `unroll 8` 9.23, `unroll 32` 9.48, text 344,285 / 347,497 / 354,025. gcc's own choice beats both forcings and forcing the full 32 is the worst | **kept (no pragma)** |
| h4b2b | h4b's **+20% at G = 8** means the specialisation has to be keyed on G as well as head_dim, or Qwen-shaped models regress | **did not reproduce, and the opposite is true.** With every group size instantiated at 256, **G = 8 goes 2.27 -> 1.21 ms, -46.7%** — the *biggest* win in the table. `head_dim` alone is the key and the `switch (G)` the file already has covers the rest | **kept** |
| h4b2c | Then the same for head_dim 128, which six files in the fleet use and which nobody had asked about | **yes, and it is the larger prize.** G = 4 **7.45 -> 5.07 (-32.0%)**, G = 8 (MiniCPM5) **4.81 -> 2.66 (-44.7%)**. End to end on minicpm5-1b: **+5.32% prefill, +0.95% decode, +2.02% of score**, 10/10 rounds on prefill | **kept** |
| h4b2d | Drop the pragma at head_dim 64 too, so there is one rule instead of two | **no, and this is probably why h4b read the way it did.** scores **6.66 -> 7.67 ms, +15%**. The pragma stays at 64 and is absent at 128 and 256; the rule is not "literals want unrolling", it is "gcc will not fully unroll eight iterations unasked and will not be told what to do with thirty-two" | reverted |
| h4b2e | The **22 KB -> 123 KB** growth makes this the LTO-unit growth c2 prices at 4% of prefill | **did not reproduce.** `pn_k_attn_scores_n` 25,820 -> **35,264** bytes, whole binary 341,097 -> **353,189 (+3.5%)** — for head_dim 128 *and* 256 at *every* group size, i.e. more specialisation than h4b described, at a fifth of the cost. And `nm -S` finds no `pn_k_attn_scores`, `pn_k_attn_accum`, `pn_k_gemm_i8`, `dotx*`, `axpyx*`, `scores_wide` or `accum_wide` in either build, so nothing lost its inlining | **kept** |
| h4b2f | Then reproduce h4b's build directly: `cand` with `PN_UNROLL8` restored at 256 (`p8`), which should show the spill and the 123 KB | **could not reproduce it.** `p8` has *byte-identical text size* to `cand` (353,189, `scores_n` 35,264) and is indistinguishable in time at every geometry (G=4 hd256 8.96 vs 8.96; G=8 hd256 1.21-1.22 vs 1.21-1.22; G=8 hd128 2.65-2.66 vs 2.65-2.66). At this loop shape gcc already picks what the pragma asks for and ignores it. **Whatever produced +20% and 123 KB is not any of the six builds here, and h4b's two negatives should be treated as not reproduced rather than as facts about the literal** | — |
| h4b2g | The head_dim-64 control must not regress | **it does not.** The one place it moves is the scores microbench, 6.66 -> 6.76 ms (+1.5%), on a path where **not one instruction changed** — head_dim 64 returns from its own branch before anything added here. The same build measures granite's whole attention token *faster* (14.36/14.39/14.37 against 14.52/14.49/14.47 ms), so the two timers disagree in sign on a 0.1 ms effect. End to end on granite-4.2-3b, ten rounds: prefill -0.39% and decode +0.07%, 5/10 and 3/10 rounds, against spreads of 7.7% and 1.4%. **No change** | **kept** |

## What the kernel change is worth, measured where it happens

`tests/attnbench`, one decode token's attention, single threaded,
`PN_AB_KSOFT=1`, **scores** in core-ms as medians of nine, three windows.
Only `pn_k_attn_scores_n` is touched; softmax and accumulate are unchanged in
every row and are not reprinted.

| geometry | files with it | before | after | |
|---|---|---|---|---|
| G=4, hd 256, n=512 | **spark-4b**, qwen3.5-4b/9b | 12.63 / 12.64 / 12.64 | **8.96 / 8.96 / 8.97** | **-29.1%** |
| G=2, hd 256, n=544 | qwen3.5-0.8b/2b, spark-1.7b *at decode* | 2.45 / 2.45 | **2.13 / 2.14** | **-13.1%** |
| G=8, hd 256, n=544 | none — synthetic | 2.27 / 2.28 / 2.27 | **1.21 / 1.21 / 1.22** | **-46.7%** |
| G=4, hd 128, n=544 | granite-4.0-1b, smollm3-3b, granite-4.2-8b | 7.45 / 7.44 / 7.45 | **5.07 / 5.07 / 5.08** | **-32.0%** |
| G=8, hd 128, n=544 | **minicpm5-1b**, minicpm5-2b | 4.80 / 4.80 / 4.83 | **2.66 / 2.65 / 2.65** | **-44.7%** |
| G=5, hd 64, n=544 | granite-4.2-3b — **the control** | 6.66 / 6.66 / 6.66 | 6.75 / 6.76 / 6.76 | +1.5% |

The last row is layout, not code — see h4b2g. Whole attention token, same
instrument: spark geometry **22.65 -> 19.72 ms (-12.9%)**, minicpm geometry
**7.62 -> 5.89 ms (-22.7%)**, granite geometry 14.49 -> 14.38 ms.

## A correction to the record: nothing in the fleet is G = 8 at head_dim 256

The handover for this section said the +20% G = 8 case "is Qwen3.5's attention
geometry", which would have made keying on head_dim alone a regression for a
shipping model. It is not. `n_heads / n_kv_heads` from `pinfer info` over
every converted file:

| head_dim | files | n_heads / n_kv | G |
|---|---|---|---|
| 256 | qwen3.5-0.8b, qwen3.5-2b, spark-1.7b | 8 / 2 | **4** |
| 256 | qwen3.5-4b, qwen3.5-9b, **spark-4b** | 16 / 4 | **4** |
| 128 | granite-4.0-1b, smollm3-3b | 16 / 4 | 4 |
| 128 | granite-4.2-8b | 32 / 8 | 4 |
| 128 | llama-3.2-3b | 24 / 8 | 3 |
| 128 | minicpm5-1b, minicpm5-2b | 16 / 2 | **8** |

**Every head_dim-256 file in the fleet is G = 4**, at all four Qwen3.5 sizes
and both Spark sizes, so the "qwen-attn-shaped 6 x 2 kv, G = 8, hd 256" row
in the section above is a geometry no model has. G = 8 at head_dim 256 was
never a shipping risk. G = 8 at head_dim **128** is one, it is MiniCPM5, and
it is a 45% win.

One thing that *does* move G below `n_heads / n_kv_heads`, and that anything
keyed on the metadata would get wrong: `attn_worker` splits the query heads
when there are fewer (column, kv head) pairs than pool threads. At decode
T = 1 on four threads a model with 2 kv heads gets `splits` = 2, so
**qwen3.5-0.8b, qwen3.5-2b and spark-1.7b call the kernel with G = 2 at
head_dim 256**, not the G = 4 their headers advertise. That is why the switch
has to cover the small group sizes, and it is the row that is worth -13.1%.

## Before and after

`tests/climb.sh`'s measurement with the builds alternating in one window on
the millisecond field, order reversed at round 6, ten rounds, cold round
discarded. `pre` is `main` at 476a01d, i.e. **before** the attention rewrite.

**spark-4b** — the assignment:

| | prefill ms | decode ms | prefill tok/s | decode tok/s | score |
|---|---|---|---|---|---|
| before the rewrite (`pre`) | 17355.8 | 15062.7 | 29.500 | 4.2489 | 6.8971 |
| `main` | 17030.8 | 15049.0 | 30.063 | 4.2528 | 6.9344 |
| **+ h4b2** | **16854.2** | 15066.3 | **30.378** | 4.2479 | **6.9465** |

| | prefill | decode | score |
|---|---|---|---|
| rewrite (`pre` -> `main`) | **-1.87% ms (+1.91% tok/s)**, 10/10 rounds | -0.09%, 5/10 — **nothing** | +0.54% |
| h4b2 (`main` -> this) | **-1.04% ms (+1.05% tok/s)**, 10/10 rounds | +0.11%, 1/10 — **nothing** | **+0.17%** |
| both (`pre` -> this) | **-2.89% ms (+2.98% tok/s)** | +0.02% — nothing | **+0.72%** |

Prefill's ten runs do not overlap at any step: `pre` 17279.0-17504.1, `main`
16952.1-17082.1, this 16788.3-16934.9 — the *slowest* run of each build is
faster than the *fastest* run of the one before it. Decode's overlap
completely (15011.7-15262.8 across all thirty runs, spreads 0.7-1.5%) and the
honest claim for decode on this model is **zero**, for either change.

**minicpm5-1b** — head_dim 128, G = 8, and the larger prize:

| | prefill ms | decode ms | prefill tok/s | decode tok/s | score |
|---|---|---|---|---|---|
| `main` | 3522.8 | 3705.7 | 145.34 | 17.271 | 29.416 |
| **+ h4b2** | **3344.8** | **3670.9** | **153.07** | **17.434** | **30.011** |
| | **-5.05% ms (+5.32%)** | **-0.94% ms (+0.95%)** | | | **+2.02%** |

10/10 rounds on prefill and 8/10 on decode, and every `main` run is slower
than every candidate run on prefill (3442.4-4021.3 against 3324.0-3421.5).

**granite-4.2-3b** — the control, which must not move:

| | prefill ms | decode ms | prefill tok/s | decode tok/s | score |
|---|---|---|---|---|---|
| `main` | 14518.6 | 12278.5 | 35.265 | 5.2123 | 8.4064 |
| + h4b2 | 14461.7 | 12287.0 | 35.404 | 5.2088 | 8.4104 |
| | -0.39%, 5/10 | +0.07%, 3/10 | | | +0.05% |

Both medians moved by far less than the spread (7.7% and 1.4%) and the rounds
split evenly. **Granite did not move**, which is the right answer: its
head_dim-64 path is untouched.

## `-finline-limit=3000` is still load-bearing, for a reason c2 does not give

The section above left this open: c2 attributed 4-6% of prefill to keeping
the two per-position attention kernels inlined, and those kernels are no
longer on the hot path. So the flag was re-measured, on **minicpm5-1b, the
model c2 measured on**, same code both sides, in the same window as the rows
above:

| | prefill ms | decode ms | score |
|---|---|---|---|
| with `-finline-limit=3000` | 3344.8 | 3670.9 | **30.011** |
| without | 3407.9 | 3788.8 | 29.171 |
| removing it costs | **+1.89% ms (-1.85% tok/s)** | **+3.21% ms (-3.11% tok/s)** | **-2.80%** |

**0/10 rounds on prefill and 0/10 on decode** favour the build without it.
The flag keeps its place.

What has changed is the *reason*, and it matters for whoever prices this
next. `nm -S` on the build **without** the flag still finds no
`pn_k_attn_scores`, `pn_k_attn_accum` and no `pn_k_gemm_i8` — the three
symbols c2 and a2 watch. The kernels c2 named are inlined either way on
gcc 12.2 with this tree; the 2.8% is somewhere else in the LTO unit, and it
is now mostly **decode** (-3.11%) where c2's was prefill. So:

- **the flag is worth keeping and the measurement above is the evidence**;
- **`nm -S` on those three symbols is no longer a sufficient check for it.**
  A build can pass a2's test and still be 2.8% down. Whatever it protects now
  has not been identified, and finding it is a job of its own.

## Quality

Everything in this section is **bit-exact**. The literal changes only the
trip count the compiler can see: for a given output element the same FMAs
happen on the same operands in the same ascending order, and 128 and 256 are
both multiples of the eight-lane step, so the scalar tail is empty on both
sides.

- `tests/kcheck` compares `pn_k_attn_scores_n` and `pn_k_attn_accum_n`
  against the per-position pair and asserts **bit-equality**. This section
  adds **fourteen** cases so that every body it creates is covered: head_dim
  256 and 128 crossed with G = 1, 2, 3, 4, 5, 8 and 16, at position counts on
  both sides of the accumulate's chunk (1, 63, 64, 65, 127, 128, 129, 130 and
  512, Spark's sliding-window cap). **23 `attn_n` cases, 0 failures**, on
  `neon-dp` against all three model files on the board.
- `pinfer logits --ids <64 positions> --all` is **md5-identical** between the
  before and after builds on **both** the int8 and the `PN_NO_I8` paths, on
  **three** models covering both touched head dims and the untouched one:

| model | head_dim | int8 | `PN_NO_I8` |
|---|---|---|---|
| spark-4b | 256 | `9065be4e74fa` both | `c37f652eed13` both |
| minicpm5-1b | 128 | `2aeac2ee9034` both | `f10bc2786030` both |
| granite-4.2-3b | 64 | `84fb3a21be22` both | `ae603612775d` both |

No perplexity gate is needed and none was run: nothing here alters
arithmetic. While in the file, the `t = TBD` the section above left in the
`pn_k_exp4` comment was filled in with the value that section measured
(t = 0.04).

## What is left in attention, for whoever is next

- **The accumulate has no head_dim literal and does not want one.** h4c
  priced it at nothing at head_dim 64, and the reason — its inner loop is
  over hundreds of positions, so the head_dim bookkeeping is already
  amortised — gets *stronger* at 128 and 256, not weaker. It was not
  re-measured here and it is the obvious thing to try next; the prediction
  from h4c is that it is worth nothing, and that is a cheap prediction to
  falsify.
- **The scores kernel's two open ideas are now worth more**, because scores
  is a larger share of a head_dim-256 token than of a head_dim-64 one:
  zeroing the accumulators with the first chunk's `fmul` instead of the
  `movi`s (bit-exact, maybe 5% of scores) and folding four accumulators
  through a 4x4 transpose instead of four `vaddvq` (not bit-exact, maybe 8%).
- **Spark's decode did not move for either change and is unlikely to.** Its
  36.0 KB/token of KV over a 512-position window is a small enough share of a
  2,722 MB weight read that the whole attention op could be free and decode
  would barely notice; the measured decode here is 4.25 tok/s against the
  4.79 tok/s the weights alone set, i.e. **89% of its ceiling**. Prefill is
  where Spark's remaining attention money is.
- **What `-finline-limit=3000` actually protects is unknown** and `nm -S` on
  the three usual symbols no longer detects it. See the section above.

---

# Is the prefill panel at its instruction bound? — 2026-09-16

Board: syl-demo, the same Pi 5 and the same conditions as the three sections
above — desktop session stopped, `performance` governor, `scaling_cur_freq`
2400000 read before and after every batch, 16 KB pages, gcc 14.2.

Health, every batch: `throttled=0x0` at every reading, start to finish. Idle
48.3 C, 51-65 C between batches, **peak 67.5 C** — 1.6 C above the previous
section's peak and still not a throttle. `scaling_cur_freq` 2400000 on every
reading, and `tests/isabench` refuses its own run if the frequency moves
between its first and last test; it never did.

The previous section closed with a number it did not believe:

> The panel is still at ~66% of its own instruction-issue bound (124.4 GMAC/s
> = 12.96 MAC/cycle/core against ~19.7 for 13 vector ops per 128 MACs at
> 2/cycle). I could not attribute the rest — likely SDOT issue restrictions
> rather than the mix.

Both halves of that are wrong, and they are wrong in opposite directions. The
A76 *does* issue two SDOTs per cycle, so the arithmetic ceiling is 32
MAC/cycle/core and not 19.7. And the panel is not at 66% of its bound: it is
at **98.7%** of what its own instruction stream can issue. The whole of the
gap to 32 is the forty-nine instructions per block that are not SDOTs, and
none of it is a stall.

> **Superseded in part, see "gcc 12.4 against gcc 14.2" below (2026-09-16).**
> The 98.7% is true and stays true: the panel really did issue at 98.7% of
> what *that instruction stream* could. What is wrong is this section's next
> step, which treats that stream as the bound. It was measured on gcc 14.2,
> and gcc 14.2 schedules the block's four SDOT chains in fours; the same
> instructions in gcc 12.4's round-robin order issue **13.0% faster** on the
> same core, on this kernel's own mix (the +11.3% first published for this was
> measured on a pre-h2 pack and understated it — see "The panel table
> re-based"). The bound below is a compiler's schedule, not the machine's.

## A fourth instrument: `tests/isabench`

Nothing in the tree could answer "how many SDOTs per cycle", so the first
thing written was a microbenchmark that asks the core directly. Each test is a
loop of sixteen *independent* instructions — sixteen destination registers, so
no chain ever waits on its own latency — written in inline asm so that no
compiler decides what is emitted. It pins itself to cpu0, reads
`scaling_cur_freq` before and after and voids the run if it moved, and prints
cycles per instruction at 2.4 GHz.

    ./tests/isabench [reps] [Miters]

One core, on purpose: the question is what one core issues. Three reps, best
of, and every number below reproduced to better than 0.5% across six runs
spread over two hours.

| instruction | cyc/ins | per cycle | |
|---|---|---|---|
| `SDOT v.16b` | **0.500** | **2** | 32.0 MAC/cycle |
| `SDOT v.4b[i]` (by element) | **0.500** | **2** | 32.0 MAC/cycle — the same |
| `UDOT v.16b` | 0.500 | 2 | |
| `FMLA v.4s` / `FMLA v.s[i]` | 0.500 | 2 | |
| `FMUL v.s[i]`, `ADD v.4s`, `TRN1 v.4s` | 0.500 | 2 | |
| `LDR q` (128-bit), `LDR d`, `LDR s` | 0.500 | 2 | from L1 |
| `LDP q,q` | 1.001 | 1 | same bytes, half the instructions |
| `MOVI v.4s, #0` | **0.281** | **3.55** | a zero idiom, renamed |
| `SCVTF v.4s` | **2.002** | **0.5** | |
| `FCVTL v.4s, v.4h` | **2.001** | **0.5** | |
| `MLA v.4s` (integer) | 2.001 | 0.5 | |

So the assumption this section was sent to test is **false**: `SDOT` is not
restricted to one pipe on the A76. Both the vector and the by-element form
sustain two per cycle, and the by-element form — which is what the panel uses
and which nobody had measured separately — is not one cycle slower.

**`SDOT`'s accumulator latency is 1.** Sweeping the number of independent
chains, sixteen SDOTs per iteration spread over N accumulators:

| chains | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| cyc/ins | **1.001** | 0.501 | 0.500 | 0.501 | 0.500 | 0.501 | 0.500 |

A dependent chain of SDOTs runs at one per cycle and *two* independent chains
already saturate both pipes. That kills the obvious hypothesis before it costs
a bench batch: the panel's four columns are four chains of eight, and the
chain is not what is holding it. (`FMLA` is the opposite — latency 2, one
chain 2.001 cyc/ins, four chains 0.500. The panel's four column accumulators
are exactly the four it needs.)

**The converts are the expensive instructions, and they own a pipe.** Mixing
eight SDOTs with eight of something else, sixteen instructions per iteration:

| mix | cyc/ins | reading |
|---|---|---|
| 8 `SDOT` + 8 `ADD` | 0.500 | free: both pipes, 2/cycle throughout |
| 8 `SDOT` + 8 `LDR q` | **0.266** | 3.76 ins/cycle — loads and SDOTs fully co-issue |
| 8 `SDOT` + 8 `FMLA` | 0.530 | very nearly free |
| 8 `SDOT` + 8 `SCVTF` | **1.000** | the SCVTFs take 32 cycles; the SDOTs hide inside |
| 8 `SDOT` + 8 `FCVTL` | **1.001** | the same |
| 8 `SDOT` + 8 `MLA` | 1.110 | |

A convert holds one pipe for two cycles and the other pipe stays open — so a
convert is not "one instruction", it is four SDOT slots.

## The panel's own block, in isolation

`isabench` then runs the panel's actual inner block as asm over an
L1-resident panel: `PN_PANEL_LOADW` plus four `PN_PANEL_COL`s, 512 MACs (four
rows, thirty-two k, four columns), no pack, no memory system, no outer loop.
That is the panel's instruction-issue bound with everything else removed.

| block | MAC/cycle | |
|---|---|---|
| raw `SDOT`, nothing else | **32.00** | the arithmetic ceiling |
| the 32 SDOTs + the weight loads only, whole epilogue gone | 23.67 | |
| **exactly what gcc emitted, before this section** | **13.92** | LDP-paired loads, MOV seed, 2 FCVTL |
| **exactly what gcc emits now** | **14.63** | the two FCVTLs gone |
| by hand: separate LDRs and a fresh `MOVI` seed | 15.86 | **gcc will not emit this** — and asm now does; **re-priced, and it is two items, not one**: the `MOVI` seed is +6.8% and `PN_PANEL_SDOT4` already takes it, the separate `LDR`s are +2.7% on top of round robin and are still on the table. See h3 and the re-basing section |
| + the activation scales transposed to `[block][column]` | 16.32 | not implemented, see h5. **Re-priced at +1.8%** composed with round robin, not the +2.9% it reads alone here |
| + `SCVTF` deleted outright (not implementable) | 16.32 | |
| + the activation loads deleted too (not implementable) | 16.54 | |
| q8_0 block, before / after | 16.88 / 17.63 | no per-block min to pay for |

> **Re-measured and re-based, see "The panel table re-based" at the end of this
> file (2026-09-16).** Every row above reproduces inside 0.7% a day later, so
> none of them is stale. What they need is their base written down: the
> "before" row is `P_LOADW` (fp16 scale and min, two `FCVTL`) and every row
> under it is `P_LOADW32`, and **all of them read the four columns'
> activations from one address**, where the real panel walks four rows. On the
> shipped mix with four addresses, gcc 14.2's block is **14.69** and the
> shipped `PN_PANEL_SDOT4` build is **17.65**.

And the real kernel, `tests/gemvbench` at T = 64 over the whole of
`spark-4b`, four threads, the engine's own row split, 2715.8 MB a pass:

| | GMAC/s | MAC/cycle/core | vs its own block |
|---|---|---|---|
| before | 131.9 | 13.74 | **98.7%** of 13.92 |
| after | 138.2 | 14.40 | **98.4%** of 14.63 |

**That is the answer to this section's question.** The panel is within 1.5% of
the throughput of its exact instruction stream, measured with no memory
system, no pack and no loop around it. There is no stall to find, no prefetch
to add, no scheduling to fix. Every remaining percent is an instruction that
has to stop being issued.

> **The last two sentences are wrong, and the section below them says so.**
> There *was* a scheduling fix, and it was worth 13.0% of this block and 4.15%
> of prefill: reissuing the same thirty-two SDOTs round robin instead of four
> chains at a time. It is not reachable from source — three spellings compile
> to a byte-identical loop — which is why this section could not see it and
> concluded there was nothing there. The right reading of the 98.7% is
> narrower than the one taken here: the kernel is at the throughput of the
> schedule it was given, and on gcc 12.4 and 13.3 it was given a better one
> all along. See "gcc 12.4 against gcc 14.2".

The block is 81 instructions for 512 MACs — 6.3 MACs per instruction where
`SDOT` alone gives 16. The 49 that are not SDOTs are: 8 weight loads (128
bytes of packed quants, irreducible), 8 activation loads (4 columns x 32
bytes, irreducible), 2 scale loads, 8 scalar activation-scale loads, 4 `MOVI`,
4 `SCVTF`, 4 `FMUL`, 8 `FMLA`, 2 `FCVTL` and 4 address adds. The float
epilogue is 30 of the 81.

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| h1 | **Measure the machine before arguing about it.** Establish `SDOT` (both forms), `FMLA`, `ADD`, the loads and the converts on a real A76 | `tests/isabench`, the tables above. **SDOT dual-issues, accumulator latency 1, and the converts run at one per two cycles and occupy a pipe.** The panel's assumed 19.7 MAC/cycle bound was wrong; the real arithmetic ceiling is 32.0 and the real bound *for this instruction mix* is 13.92 | **kept (instrument)** |
| h2 | **Widen the fp16 scales to fp32 in the pack.** `PN_PANEL_LOADW` did `LDR d` + `FCVTL` twice per block per column group. The pack runs once per panel and the block loop once per column group, so for a 64-column chunk the same convert was being done sixteen times over | **yes, and it is this section's win.** Block 13.92 -> 14.63 MAC/cycle; `gemvbench` over the whole of spark-4b, builds alternating, **131.9 -> 138.2 GMAC/s (+4.8%)**, and +3.5% on lfm2.5-1.2b, +5.5% on granite-4.2-3b. One net instruction out of 81 (`perf`: 131.59 -> 130.21 G instructions a pass, -1.04%) buys 3.3% of the cycles, because the instruction removed was worth four SDOT slots. fp16 to fp32 is exact either way, so **`pinfer logits` over 70 ids is byte-identical on spark-4b, granite-4.2-3b and lfm2.5-1.2b, on the int8 path and on `PN_NO_I8`** | **kept** |
| h3 | **Ask for `MOVI` by name.** The SDOT seed is a zero, and `MOVI v.4s, #0` is a renamed zero idiom at 3.55/cycle while gcc hoists the constant and issues `MOV vd.16b, vz.16b` per column — a real vector op at the head of the chain. In isolation that is worth 7% (15.86 against 14.74 MAC/cycle) | **no — rejected by the real kernel, 4 rounds, unambiguous.** An `asm volatile("movi %0.4s, #0")` produces the wanted instruction: the emitted loop is 80 instructions either way, `MOVI` in place of `MOV`, nothing else changed. It measured **129.2 GMAC/s against 138.4 for the same build without it, and 131.9 for the baseline** — a 7% loss where the block said a 7% win. A `volatile` asm cannot be moved, and pinning four of them per block costs the scheduler more than the zero idiom returns. **The synthetic block is a valid instrument for the cost of an instruction mix and not for the cost of a barrier on what the compiler may schedule** | reverted |
| h4 | **The 1.5 x 2^23 bias trick instead of `SCVTF`.** Seed the SDOT chain at `0x4B400000` rather than zero; the int32 sum then *is* `12582912.0 + dot` as a float with no convert at all, and one `FSUB` at 0.5 cyc/ins takes the bias off where `SCVTF` costs 2. Exact for \|dot\| < 2^22, which a 32-product block cannot approach | **no, and the block says why.** 14.47 MAC/cycle against 15.42, and 15.34 against 15.86 with the fp32 scales. The trick trades a 2-cycle `SCVTF` for a 0.5-cycle `FSUB`, but it also trades the free `MOVI` seed for a real `MOV` from the constant register — h3's instruction, and h3's cost. The two cancel and then some. Not written into the kernel | not written |
| h5 | **Transpose the activation scales to `[block][column]`.** The epilogue loads `xd[b]` and `xs[b]` as eight 32-bit scalars per block; with the four columns of a group adjacent they would be two 128-bit loads and two by-element multiplies | **measured at +2.9% of the block (15.86 -> 16.32) and not taken.** It needs the quantiser's output layout changed, which `pn_k_act_deinterleave`, the decode kernel and the small-T kernel all read, or a transpose into scratch that `pn_k_scratch_bytes` cannot size because it is not told T. +2.9% of the panel is about +0.2% of score. **This is the largest remaining identified item and its number is on the table for whoever wants it** | not written |
| h6 | **`PN_PR = 8`** — eight rows per panel, two accumulators per column, halving the activation re-reads per weight byte. Never swept | **not reachable on this register file, and the arithmetic says so before a line is written.** Eight rows need sixteen weight vectors live; four columns then need eight accumulators; that is 24 of 32 before the two activation vectors, the two int32 sums, four scale vectors and a temp. Eight rows x *two* columns fits, but it spends the sixteen weight loads over two columns instead of four, which is the opposite of what the previous section's group-width sweep found. A synthetic 8-row block that cheats on registers reads 16.35 MAC/cycle against 15.42 — a real one would spill, and spills are loads | not written |
| h7 | gcc pairs the eight weight loads into four `LDP q,q`; separate `LDR q`s are 1.6% better in the block (15.86 against 15.61) | true and not actionable: `LDP` moves the same bytes in half the instructions and there is no clean way to refuse it. Recorded so nobody measures it twice | — |

## Before and after

Fifteen pairs of the two builds alternating in one window on `spark-4b`, which
is the only end-to-end measurement here with any authority. Milliseconds
(hazard 6), first run discarded, `tests/membw` on the model file 13.84 / 12.89
GB/s at the start.

| | prefill ms | decode ms | |
|---|---|---|---|
| before | 18174.4 | 15295.6 | medians of 15 |
| after | **17951.4** | 15302.5 | |
| median delta | **-1.23%** | +0.05% | |
| mean of the 15 pair deltas | **-1.36%**, se 0.33, **t = -4.10**, new wins **13/15** | -0.03%, se 0.19, t = -0.16 | |
| within-batch spread | 3.33% / 2.91% | 3.07% / 0.99% | |

| | prefill | decode | score |
|---|---|---|---|
| before | 18174.4 ms = 28.17 tok/s | 15295.6 ms = 4.1842 tok/s | 6.7400 |
| after | **17951.4 ms = 28.52 tok/s** | 15302.5 ms = 4.1823 tok/s | **6.7586** |
| | **-1.23%** | unchanged (t = -0.16) | **+0.28%** |

Holding decode at the paired value, which is the honest reading of a change
that cannot enter the decode kernel, the claim is **prefill +1.24% tok/s,
decode unchanged, score +0.31%**.

Two other models, each file warmed twice and `membw`-checked before its own
window, six pairs each:

| model | prefill before -> after | decode | panel probe |
|---|---|---|---|
| lfm2.5-1.2b (792 MB) | 5172.6 -> **5021.8 ms (-2.92%)**, mean pair -2.39%, t = -3.64, **6/6** | 4505.8 -> 4454.6 ms (-1.14%, t = -2.27, and the change cannot enter the decode kernel) | 133.1 -> 137.8 GMAC/s (+3.5%) |
| granite-4.2-3b (2403 MB) | 15615.1 -> **15390.8 ms (-1.44%)**, mean pair -2.53%, t = -2.18, **6/6** | 12912.1 -> 12882.0 ms (-0.23%, t = -0.41) | 133.6 -> 141.0 GMAC/s (+5.5%) |

Scores, holding decode at the paired value: lfm2.5-1.2b **+0.74%**,
granite-4.2-3b **+0.36%**, spark-4b **+0.31%**.

## The probe and the engine disagree, and only on the 4B

This is the part of the section that is not resolved, and it is worth more
than the win.

`tests/gemvbench` runs `pn_k_gemm_i8` at T = 64 over the model's real weights
with the engine's real row split — the same 2715.8 MB, the same four threads,
the same T the engine uses (`PN_CHUNK` is 64) — and says **+4.8%**. The
engine's prefill, fifteen alternating pairs, says **-1.23%**. `perf` says
mm_worker is 86-88% of a prefill-dominated run, so those two cannot both be
right: +4.8% of 87% is -4.2% of prefill.

What was checked, and closes:

- **The two binaries run the same loop.** Disassembling `mm_worker` out of
  the shipped `./pinfer` finds the q4_1 four-column panel loop at 81
  instructions with 2 `FCVTL` before and **80 instructions with none** after —
  identical to the standalone compile and to what `gemvbench` links.
- **The instruction accounting closes.** `perf stat` on the engine, prefill
  only: 399.94 -> 396.29 G instructions, **-0.91%**. Predicted from the loop:
  1 instruction out of 81, times the panel's 87.8% share, is -1.08%.
- **The cycle accounting closes for the probe and not for the engine.**
  `gemvbench`: 57.97 -> 56.05 G cycles, -3.3%, for a -1.04% instruction
  change — superlinear exactly as a convert-pipe instruction should be. The
  engine: 169.85 -> 167.99 G cycles, **-1.10%**. Same loop, same removal, a
  third of the payoff.

What the ratio does across models:

| model | file | probe | prefill (median of 6-15 pairs) | ratio |
|---|---|---|---|---|
| lfm2.5-1.2b | 792 MB | +3.5% | -2.92% | **0.83** |
| granite-4.2-3b | 2403 MB | +5.5% | -1.44% | **0.26** |
| spark-4b | 2726 MB | +4.8% | -1.23% | **0.26** |
| (previous section, spark-4b) | 2726 MB | +6.3% | -4.5% | 0.71 |

**The two files that do not comfortably fit the page cache give 0.26 and the
one that does gives 0.83**, which is the reading: on a 2.4-2.7 GB file against
a 3.3 GB cache the engine's prefill is partly paying to move the weights, and
a compute win is partly absorbed, while `gemvbench` reads the same bytes and
does nothing else with them. Against that reading stands the previous
section's 0.71, on the same file with the same instrument, unexplained. So it
is recorded as a pattern, not a mechanism. **Weigh a `gemvbench` panel number
against end-to-end pairs before believing it; on this board the panel probe
overstated the 4B's prefill win by about four times.**

The first granite batch was **voided and re-taken**: run in a window where
`pinfer logits` had already walked the file twice, it read prefill 22918 /
15912 / 17806 / 17397 / 16429 ms for the *same* build — a 44% spread, hazard 7
exactly as the previous section describes it. The numbers in the table above
are from a second window, re-warmed with `cat`, `membw` 13.82 / 13.41 GB/s,
nothing else touched.

## No regression

- `tests/kcheck` passes on the board against `spark-4b`, `granite-4.2-3b` and
  `lfm2.5-1.2b`. No new case was needed: the change is inside the panel pack
  and `PN_PANEL_LOADW`, which kcheck already covers at T = 64 and at every row
  split it makes. `tests/isabench` is a measurement, not a kernel, and has no
  kcheck case to add.
- **Byte-identical logits.** `pinfer logits --ids <70 ids> --all` gives the
  same md5 before and after on **spark-4b, granite-4.2-3b and lfm2.5-1.2b**,
  on the int8 path and on `PN_NO_I8=1`. T = 70 is past `PN_SMALL_T`, so it is
  the panel that ran. fp16 to fp32 is exact in either place, so no ppl gate is
  needed and none was run.
- `nm -S ./pinfer` still finds no `pn_k_gemm_i8`, `pn_k_attn_scores` or
  `pn_k_attn_accum`, so LTO and `-finline-limit=3000` still take. `mm_worker`
  grew 6368 -> 6560 bytes and `.text` 323178 -> 323306, which is the pack's
  two vector converts and two vector stores.
- `pn_k_scratch_bytes` grows by `2 * PN_PR * (cols/32 + 1) * 2` bytes per
  thread — 5 KB at the widest row in these models, against a panel that was
  already 40 KB.

## What the panel is, now that it is measured

- **The arithmetic ceiling on this core is 32 MAC/cycle**, not 19.7: `SDOT`
  dual-issues, in both forms, with accumulator latency 1.
- **The panel's instruction mix allows 14.6 of those 32**, and the panel
  achieves **14.4** — 98.4% of it. There is no stall left in this kernel.
  *(Amended: 14.6 is what that mix allows **in gcc 14.2's order**. The same
  mix round robin reaches 17.17 — the bound is the schedule, not the mix. See
  "gcc 12.4 against gcc 14.2".)*
- **The only lever left is the instruction count**, 81 per 512 MACs. The 32
  SDOTs and the 16 weight-and-activation loads are irreducible for this data
  layout. That leaves the float epilogue, 30 instructions, of which the
  per-block min FMA is the 8 the previous section already priced as
  arithmetically required by the q4_1 format, and the scalar activation-scale
  loads are the 8 that h5 measured at +2.9% and did not take.
- **So the honest ceiling on any further work inside `panel_gemm` is about
  13%** — the block at 16.5 MAC/cycle with the epilogue's loads and converts
  deleted outright, against 14.6 now — and reaching even half of that needs
  the activation quantiser's output layout changed, not the kernel.

## What I believe and did not prove

- That the probe-versus-engine gap is page-cache pressure on a file that does
  not comfortably fit. Two files that do not fit give 0.26 and one that does
  gives 0.83, which is suggestive and is three points. The previous section's
  0.71 on `spark-4b` contradicts it outright, and nothing here separates the
  two — a run of `gemvbench` and `pinfer bench` at several file sizes on a
  board with more RAM would.
- That h3 failed because `asm volatile` pins the schedule rather than because
  `MOVI` stops being a zero idiom in context. The instruction counts are
  identical and the emitted `MOVI` is there, so the mix is not what changed —
  but "the scheduler" is an inference, not a measurement.

---

# Qwen3.5-4B: a vector SiLU and an fp16 delta state — 2026-09-16

Two changes were written for this model in an earlier session, cleared a
perplexity gate, and were never measured: a vectorised SiLU and an fp16
gated-delta state. They sit unmerged on `climb/qwen`, on a `main` four merges
stale and on a board that has since been replaced. This section ports both
onto current `main`, prices them on the board that ships, and **keeps one and
reverts the other**.

The reverted one is the more interesting. It does exactly what its byte budget
says it will do at decode — to within 4% of the prediction — and still loses,
because of what it costs somewhere the byte budget does not look.

It also closes q6 and q11 of the Qwen3.5 section above, both recorded there as
"not tried" because the contract for that work was bit-exactness. That is not
the contract here; a paired perplexity gate is, and **the last part of this
section is about that gate being a weaker instrument than the tree assumes.**

## The board, which is not the board the abandoned work used

**Raspberry Pi 5 Model B Rev 1.0, 8 GB**, 4x Cortex-A76 @ 2.4 GHz, official
plastic case, root on SD card, eth0 at .91. Kernel 6.12.25+rpt-rpi-2712, gcc
12.2.0, `getconf PAGESIZE` **16384**, no `/sys/kernel/mm/transparent_hugepage`,
`performance` governor.

**Its hostname still reads `pi5-4gb` and that name is wrong** — it is the 8 GB
replacement for the 4 GB machine, and nothing measured on that machine may be
paired with a number here.

**Its bootloader was updated to 2025/05/08 immediately before this session**
(`vcgencmd bootloader_version`), which recovered 7-12% of its memory
bandwidth: it had shipped on April 2024 firmware, predating Raspberry Pi's
SDRAM refresh-timing tuning for the 8 GB parts. `tests/membw` on the model
file, at the start and end of the session, now reads **13.85 / 13.36 / 12.92 /
11.98** and **13.85 / 13.34 / 12.95 / 12.45 GB/s** at one to four readers —
the same to 0.2% except at four threads, where the first reading was taken
with `/proc/loadavg` at 1.15 and is the one to distrust. That matches the
4 GB boards in the sections above to 0.3%. **Anything measured on this board
before that bootloader update is void**, including everything in the abandoned
`climb/qwen` section.

Residency, a live question on 4 GB, is not one here. `/usr/bin/time -v` over a
whole bench: **major page faults 0**, minor 73892, max RSS 3,325,984 KB
against 7775 MB available and 3097 MB of buff/cache. The medians below are not
measuring the SD card.

## Byte budget and ceiling

32 layers, hidden 2560, vocab 248070, **tied embeddings**, 16 q heads over 4
kv (G = 4) at head_dim 256, intermediate 9216, rope over 64 of 256 lanes,
conv_width 4, `lin_v_heads` 32 at 128x128. Layers 3, 7, 11, ..., 31 are
attention; the other 24 are Gated DeltaNet.

| group | type | MB |
|---|---|---|
| **weights read per token** (embedding = lm_head, tied, so read in full) | | **2923.2** |
| gated-delta state, 24 x 32x128x128 fp32, read AND written | f32 | **100.7** |
| KV at the bench's mean decode position 544 | fp16 | 17.4 |
| **honest total** | | **3041** |

At 13.17 GB/s — 98.6% of `membw`'s two-reader 13.36, which is what the q4_1
decode gemv sustains — that is 230.9 ms, a **4.33 tok/s decode ceiling**. The
baseline below is 87.1% of it.

**Write down 1.654% before measuring anything.** The fp16 state removes 50.3 MB
of those 3041, and that is the whole of what the byte count predicts. If the
measured decode gain is 1.65% the change bought its bytes and nothing else; if
it is much more, it also unclogged the matmul behind it the way q2 of the
Qwen3.5 section saw on the 0.8B. That one number decides which story is true,
and — unusually — **both turned out to be true, of different changes.**

## Baseline, and it supersedes the abandoned one

The abandoned section's 27.80 prefill / 3.90 decode was taken on the 4 GB
board on April-2024 firmware and is void. (Its "Score = 7.10" is also simply
wrong arithmetic: 27.80^0.25 x 3.90^0.75 is 6.37, not 7.10. Nothing was built
on it.)

Taken here on `main` at `285a73e`, five runs, first discarded, `GAP` 15 s:

| | prefill tok/s | decode tok/s | score |
|---|---|---|---|
| min | 29.77 | 3.767 | |
| **median** | **30.14** | **3.776** | **6.3473** |
| max | 30.45 | 3.797 | |

and the same build measured again inside the five-way window below reads
30.04 / 3.786 / 6.3544, i.e. the two agree to 0.3% on prefill and 0.26% on
decode. Peak 79.8 C, `scaling_cur_freq` 2400000 on every 1 Hz sample.

## Pricing the SiLU before porting it

An ablation build with the SiLU deleted outright — `silu(x) = x` in
`pn_k_conv_silu`, `a[i] * b[i]` in `ew_swiglu` — measured in the same
alternating window as everything else. **This is the whole prize and no row
below can beat it: prefill +2.62%, decode +0.50%, score +1.03%.**

Worth doing first because CLIMB.md's own q11 says "~6% of prefill" for this
op on the 0.8B, and that number does not survive the move to a 4B: the SiLU
count per token is 3.6x larger but the step it sits in is five times longer,
so the share more than halves.

## One exponential in the file, not two

The abandoned branch brought its own `expf4`: two-sided, clamped to [-87, 88],
degree-6 Taylor, worst 4.24 ulp. `main` has since grown `pn_k_exp4` from the
attention climb — narrower (**x <= 0 only**), 1.2e-7 relative, with a kcheck
case — backing `pn_k_softmax_row`. **Two vector exponentials in one file is
not a thing to merge**, so the port had to pick one, and the narrower one is
the one to keep.

SiLU can use it, because the sigmoid has a reflected form that keeps the
argument non-positive on both branches. With `e = exp(-|x|)`:

```
x >= 0    sigmoid(x) = 1 / (1 + e)        because e = exp(-x)
x <  0    sigmoid(x) = e / (1 + e)        because e = exp(x)
```

Only the numerator differs, so one `vcltzq_f32` select covers both halves and
the exponential is called once. Checked rather than assumed:

- **The branch boundary is not a discontinuity.** At x = 0 both halves read
  e = 1 and sigmoid = 1/2. `tests/kcheck` walks 2001 points on a 1e-6 grid
  through zero and the largest step between neighbours is **5.01e-7**, which
  is the grid spacing and not a jump. `-0.0f` is not less than zero, so it
  takes the upper half and returns `-0.0f`; the test asserts the sign bit.
- **It is not more accurate than the `expf4` it replaces, and the handover's
  expectation that it would be is wrong.** Against a double reference over
  [-60, 60] the reflected form is worst **3.5e-7** relative and the two-sided
  one **2.9e-7**, with the same 1.3e-6 absolute. They are the same to within a
  factor of 1.2. The reason to take it is one exponential instead of two.
- **The large-magnitude end is where it breaks, and the new test caught it.**
  `pn_k_exp4` pins at exp(-87) = 1.6e-38 rather than continuing down, so below
  -87 the product `x * e` stops shrinking with x and starts *growing* with it.
  The first build read **silu(-3.4e38) = -5.6** where the true function has
  long since underflowed to zero. The fix is one `vmaxq_f32` clamping the
  *factor* to -88 as well, after which the whole negative tail reads 1.4e-36;
  a one-sided clamp cannot bind above zero, so silu(1e10) is still exactly
  1e10. **The naive `x / (1 + exp(-x))` has the identical hole from the other
  side** — its denominator saturates at exp(88) — so this was not a defect of
  the reflected form, it was a defect nobody had tested for. `check_silu_points`
  is in `tests/kcheck` so that it stays tested.

## What one A76 core issues, for the instructions this section turns on

`tests/isabench`, extended here with three rows it did not have. One core,
2400 MHz confirmed at both ends, 2 reps x 6M iterations:

| instruction | cyc/ins | ins/cycle | |
|---|---|---|---|
| `fmul v.s[i]`, `ldr q` | 0.500 | 2 | for scale |
| `scvtf v.4s` | 2.001 | 0.5 | from the panel section |
| `fcvtl v.4s, v.4h` | 2.002 | 0.5 | fp16 -> fp32, from the panel section |
| **`fcvtn v.4h, v.4s`** | **2.001** | **0.5** | fp32 -> fp16, the other direction |
| **`fdiv v.4s`** | **6.003** | **0.167** | |
| **`frecpe v.4s`** | **2.001** | **0.5** | |

Two facts fall straight out, and they are the two results of this section:

- **A convert costs the same in both directions**, so the panel section's "a
  convert is four SDOT slots" applies to `fcvtn` as well as `fcvtl`. An fp16
  state pays **three converts per vector** — widen on load, narrow on store,
  widen again to accumulate from what was stored — against an fp32 state's
  zero. That is Q5's whole story.
- **A vector divide is twelve `fmla` slots**, and it is the most expensive
  instruction left in `silu4`. That is Q4's whole remainder. `frecpe` at
  2.001 says a Newton-Raphson reciprocal would cost about 4 cycles against
  `fdiv`'s 6, i.e. it would buy 2 cycles of a ~16-cycle `silu4` for a lost ulp
  and another quality gate. Priced, not built.

## Hypotheses tried

Rows Q2-Q8 are one window on `main` at `285a73e`: five builds alternating,
five rounds, the order reversed at round 4, the first round discarded, medians
of four on the **millisecond** field (hazard 6). Run-to-run spread 1.1-3.6% on
prefill and 0.02-0.6% on decode.

| # | hypothesis | result | kept |
|---|---|---|---|
| Q1 | Residency first: 2.93 GB of model on a board whose hostname claims 4 GB | **not a question, and the hostname is a lie.** 8063 MB total, 7775 available, **majflt 0**, max RSS 3.17 GB. The 4 GB section's Q1 had to argue this; here it is free | — |
| Q2 | Price the SiLU by ablation before porting anything | **prefill +2.62%, decode +0.50%, score +1.03%.** That is the ceiling for every SiLU row below. CLIMB.md's q11 "~6% of prefill" did not transfer — the third model tonight for which it did not | — |
| Q3 | Two vector exponentials in one file is wrong; build `silu4` on `main`'s `pn_k_exp4` through the reflected sigmoid rather than merging the branch's `expf4` | **yes, and it also found a bug.** One exponential, one `vcltzq_f32` select, no second clamp — and `check_silu_points`, written to test the claim, caught `silu(-3.4e38) = -5.6`. See above | **kept** |
| Q4 | The vector SiLU itself (q11 at this model's size): `pn_k_swiglu` as a backend seam so `pn_swiglu` stops going through the platform's `expf`, plus the SiLU inside `pn_k_conv_silu`, which `main` still had scalar | **yes. prefill +2.47%, which is 94% of Q2's ceiling; decode +0.00%, which is 0% of it; score +0.61%.** ref, neon and avx2 keep the scalar form, so only this backend's arithmetic moves | **kept** |
| Q4b | Why decode gets nothing when the ablation says there is 0.50% there | **it is at the instrument's resolution and stays there.** Two independent windows read +0.00% and +0.54% for the same change, against a decode spread of 0.35-0.6%. The ablation's 0.50% is real — its slowest run is faster than the baseline's fastest — but the vector form's share of it cannot be resolved by `pinfer bench`. Claimed as "positive and under 0.6%", not as a number | — |
| Q5 | fp16 gated-delta state (q6 above): 100.7 MB a token becomes 50.3 | **no. decode +1.59%, prefill -7.24%, score -0.69%.** Reverted | **reverted** |
| Q5a | Is Q5's decode gain its bytes, or the dirty-line drain as well? | **exactly its bytes, and this is the load-bearing number.** The prediction written down before measuring was 1.654%; measured +1.59% and +1.70% (with Q4). There is no drain component in it | — |
| Q5b | Then where does the 7.24% of prefill go? At decode this loop is DRAM bound, but a prefill chunk keeps the state in cache and the loop is issue bound | **three converts per vector, at 2.0 cyc/ins each while holding a pipe.** Per 8 lanes the fp32 body is 12 instructions at 0.5 = 6 cycles; the fp16 body adds 6 converts = 12 cycles on one pipe, with the original 12 instructions hiding in the other. The inner loop roughly doubles, in both passes. `isabench` above measures the instruction; the -7.24% is the loop | — |
| Q5c | Accumulate from the unrounded fp32 value instead of re-reading what was stored: two converts per vector instead of three, all four backends still agreeing bit for bit | **written and quality-checked, not benched, and the arithmetic says not to.** It removes one convert of three, so at best it takes prefill from -7.24% to about -4.8%, which is 0.25 x -4.8 + 0.75 x +1.6 = **-0.0%** — a wash, for a second quality gate and a weaker contract ("memory is what the next read sees" becomes "memory is what the next *pass* sees"). Code is on `tmp/q5b` if anyone wants it | **not taken** |
| Q6 | So how much *is* the delta-state write stream worth, if fp16 only reaches its byte count? | **4.03% of decode, and 59% of that is not bytes.** An ablation that deletes the stores to S outright (reads and arithmetic intact) on pinned `main`: decode **+4.03%**, score +2.61%. Its byte count is the same 1.654% Q5's was. So the delta state's prize is two and a half times its bytes, the rest is the dirty-line drain q2 measured on the 0.8B — and **narrowing the state does not touch that part.** That is the whole reason Q5 underdelivers | — |
| Q7 | `PN_GEMV_THREADS` at 4B sizes, and the `w_gate`/`w_up` single-dispatch idea the abandoned section listed as Q6 and Q8 | not run — the window went to Q6, which was the larger unknown | not tried |
| Q8 | `tests/climb.sh` rsyncs host-built `gemvbench`, `rowbw`, `snapcheck` and `jsoncheck` to the board, where they are the wrong architecture and look newer than their sources | one line of excludes, the same fix the file already carries for five other binaries | **kept** |

## Before and after

`main` moved three times during this session, so the deliverable was rebased
and re-measured on a pinned commit: **`487c7db`** (`Merge climb/attn2`).
Three builds alternating, five rounds, order reversed at round 4, first round
discarded, medians of four, 40 s between runs and a cool-to-62 C gate every
five runs.

| build | prefill tok/s | decode tok/s | score | |
|---|---|---|---|---|
| `main` 487c7db | 31.78 | 3.773 | 6.4276 | |
| **+ the vector SiLU (this commit)** | **32.35** | **3.793** | **6.4826** | prefill **+1.81%**, decode +0.54%, **score +0.86%** |
| delta-state stores deleted (ablation, not shippable) | 31.29 | 3.925 | 6.5953 | decode +4.03%, score +2.61% |

Spreads: prefill 1.93 / 2.96 / 2.84%, decode 0.59 / 0.55 / 0.35%. The
ablation's prefill column is noise — deleting stores cannot slow prefill — and
is shown only because the batch produced it.

Prefill reads +1.81% here against +2.47% in the `285a73e` window, because the
panel and attention merges in between made the rest of prefill faster and the
SiLU a smaller share of it. Both windows are internally paired; neither
number is transferable to the other's base, which is the point of re-measuring
rather than carrying the old one forward.

## Quality

`tests/kcheck` passes on **neon-dp on the board** and on **ref and avx2 on the
desktop**, with two new cases:

- `check_swiglu` at 9216 / 4096 / 23 elements and spreads 12 and 40, against a
  double reference, plus a `5 + n-5` split that must be **bit-identical** to
  the uncut run so the answer cannot depend on where `pn_parallel_for` cut it.
  neon-dp reads **max relative 1.5e-7 to 3.1e-7**; ref, which uses the
  platform's `expf`, reads 1.0e-7 to 1.9e-7.
- `check_silu_points`: the branch boundary, both signed zeros, and both ends
  of the range. This is the case that caught the -3.4e38 bug.

The paired-nll gate on the shipping neon-dp build, `ppl --dump-nll` over 4096
positions of the same text, `nllcmp`'s statistic:

| | perplexity | difference | t | |
|---|---|---|---|---|
| vector SiLU | 4.8643 -> 4.8677 | +0.00070 nats | **+1.57** | passes |
| fp16 state | 4.8643 -> 4.8674 | +0.00064 nats | **+1.19** | passes |
| both | 4.8643 -> 4.8668 | +0.00051 nats | **+0.99** | passes |

which is what was owed, and it is also where this section has to add a caveat
that applies to the whole tree.

### The paired-nll gate is a weak instrument for an ulp-level change

The vector SiLU moves `pn_swiglu`, which llama, lfm2 and qwen3.5 all use, so
it was checked on two more families. It does not read as "indistinguishable"
on either:

| model | perplexity | t |
|---|---|---|
| qwen3.5-4b | 4.8643 -> 4.8677 | +1.57 |
| minicpm5-1b | 10.3691 -> 10.3891 | **+2.25** |
| lfm2.5-350m | 38.9518 -> 38.7892 | **-2.87** |

Opposite signs, both past the |t| = 2 line, and the largest move on the
smallest and noisiest model. The decisive check is the same model and the same
two builds on an **independent 4096-token slice** of the same corpus:

| lfm2.5-350m | perplexity | per-token sd | t |
|---|---|---|---|
| text A | 38.9518 -> 38.7892 | 0.0931 | **-2.87** |
| text B | 201.8843 -> 201.7687 | 0.1256 | **-0.29** |

**It does not reproduce.** `nllcmp`'s docstring justifies its tight error bars
by "both models find the same tokens easy and hard, so the variance largely
cancels in the difference". That holds for a quantisation change, where the
per-token difference is a small consistent shift. It does **not** hold here:
a few-ulp perturbation of every SiLU is amplified through 24-32 layers into a
per-token difference with a standard deviation of **0.09-0.13 nats** — as
large as the between-model differences the test exists to detect — and of
random sign. The `se` still looks small because n is 4096, so the t statistic
is a draw from that scatter and will cross 2 in either direction about as
often as chance says.

So: **an isolated |t| > 2 from this gate is not evidence of a quality change
for a transcendental-accuracy patch**, and the +1.57 above is not evidence of
its absence either. What the gate is good for here is bounding the size of the
move — 0.05% to 0.4% of perplexity across three families and four texts, with
no consistent direction. The evidence that actually carries the decision is
the direct one: `kcheck`'s **3.1e-7 worst relative error against a double
reference**, three orders below the int8 activation quantiser the value feeds.
Whoever gates the next few-ulp change should quote both, and should not read
a single t as a verdict. `pn_k_exp4`'s own t = 0.04 in the attention section
was measured on one model and one text and is subject to exactly the same
caveat.

`tests/snapcheck` passes both sizes on `qwen3.5-0.8b` and `lfm2.5-350m`, the
two families this change reaches that carry per-layer recurrent state. It was
also run against the fp16-state build before that change was reverted, where
it was the thing most likely to break, and it passed there too.

## An eighth board hazard

8. **This board crosses the 80 C soft limit and the register that says so is
   useless afterwards.** It is the official plastic case, not the fan, which
   verifiably ramps to 6600 rpm; the all-metal `pi5c` peaks 65.9-71.4 C under
   comparable load and this one reaches 82.3.

   - `vcgencmd get_throttled` bit 19 (`0x80000`) is **latched for the rest of
     the uptime** once the limit is crossed, so after the first crossing it is
     not a per-run check. Its **low nibble is live**: `0x8` means soft-limited
     *right now*. This board read `0x80008` during a perplexity window.
   - **Gate on `scaling_cur_freq` instead**, sampled at 1 Hz for the whole of
     every run, and report the minimum with the medians. Every one of the 40
     bench runs in this section held **2400000 on every sample**, including
     runs whose peak was 80.4 C, so nothing here was taken through a throttle
     and nothing was discarded for it.
   - **What actually cooks it is back-to-back work with no gaps, not the
     individual run.** A 25-run bench batch at 30 s spacing plateaued at
     78-80 C. Four `ppl -c 4096` runs at 20 s spacing — which are 136 s of
     unbroken four-thread prefill each, with no decode phase to idle in —
     took it to **82.3 C** and set the latch. Perplexity is bit-deterministic
     and does not depend on the clock, so those four results stand; but the
     board was left too hot for whatever came next.
   - What works: 40 s between runs, and a **cool-to-62 C gate every five
     runs** (it falls from 79 to 61 C in about 20 s once the load stops, so
     this is nearly free). Do not gate below its ~51 C idle floor.

## What is left

- **The delta-state write stream is the biggest single thing left on this
  model: 4.03% of decode, of which only 1.65 points is bytes.** Q5 proves that
  narrowing the state reaches the byte part and nothing else, and pays more
  than that back in prefill converts. The remaining ~2.4 points is the cost of
  handing the memory system 50.3 MB of dirty lines a token, and the instrument
  for attacking it is a non-temporal store (`STNP`) on the second pass, not a
  narrower type. **LDNP was tried elsewhere tonight and did nothing, but that
  was loads; the stores are a different question and were not tried.**
- **`silu4`'s `fdiv` is 6 of its ~16 cycles per four lanes.** `frecpe` at 2.0
  bounds a Newton-Raphson replacement at 2 cycles saved, i.e. ~12% of the
  SiLU, i.e. ~0.3% of prefill and ~0.1% of score, for a lost ulp. Priced so
  nobody has to build it to find out.
- **Q4's decode share is unresolved and `pinfer bench` cannot resolve it.**
  The ablation says 0.50% is there; two windows of the real change read
  +0.00% and +0.54%. A `tests/`-level microbench of `pn_k_swiglu` and
  `pn_k_conv_silu` at T = 1, in the shape `attnbench` has, would settle it.
- Everything the abandoned section listed as Q6-Q8 (`PN_GEMV_THREADS` at 4B
  sizes, `PN_PROF` to localise F, fusing `w_gate` and `w_up` into one
  dispatch) is still untried, and F is still the 11% of the step it was.

---

# The night's five climbs, end to end; and the activation quantiser — 2026-09-16

Board: syl-demo, Raspberry Pi 5, 4 GB, 4x Cortex-A76 @ 2.4 GHz, 16 KB pages,
gcc 14.2, `performance` governor, desktop session stopped. Two jobs: measure
what the five climbs above are worth **together**, and climb the one region
that had never been climbed.

Health, every batch: `throttled=0x0` at every reading, start to finish. Idle
47.7 C; 51-58 C at the start of each window; **peak 70.3 C**, in the one
window that was voided for swapping (below) and where the board was working
much harder than the kernel asked. Every other batch peaked 64-67.5 C.
`scaling_cur_freq` 2400000 on all 28 readings.

## Job 1: what the five climbs bought, measured once

`ae2003e` (the session's start) against `main` at `cf9c342`, both trees built
on the board, alternating in one window, milliseconds (hazard 6), first run
discarded, order reversed at the half. Six pairs per model, each model warmed
and residency-checked in its own window.

What is in the difference: a G=5 attention case; attention rewritten
run-at-a-time with a NEON `expf` softmax; one redundant accumulator removed
from the prefill panel; one redundant fp16→fp32 convert hoisted out of the
panel's block loop.

| model | file | prefill ms | | decode ms | |
|---|---|---|---|---|---|
| lfm2.5-1.2b | 792 MB | 5354.5 → **4943.6** | **+7.67%** | 4362.9 → 4373.9 | −0.25% |
| qwen3.5-2b | 1411 MB | 7425.9 → **6984.5** | **+5.94%** | 8171.4 → 8218.0 | −0.57% |
| granite-4.2-3b | 2403 MB | 16611.7 → **14654.6** | **+11.78%** | 12823.9 → 12679.5 | +1.13% |
| spark-4b | 2726 MB | 18989.5 → **17547.8** | **+7.59%** | 15243.8 → 15271.3 | −0.18% |

Medians. The paired statistics, which are the honest form:

| model | prefill mean pair Δ | se | t | wins | decode mean pair Δ | t | wins |
|---|---|---|---|---|---|---|---|
| lfm2.5-1.2b | **+7.75%** | 0.77 | +10.1 | **6/6** | −0.46% | −1.3 | 2/6 |
| qwen3.5-2b | **+6.66%** | 0.92 | +7.3 | **6/6** | −0.57% | **−4.9** | 0/6 |
| granite-4.2-3b | **+10.63%** | 1.13 | +9.4 | **6/6** | **+1.23%** | +4.8 | **6/6** |
| spark-4b | **+7.91%** | 0.38 | **+21.1** | **6/6** | −0.10% | −0.3 | 3/6 |

And the objective:

| model | prefill tok/s | decode tok/s | score | |
|---|---|---|---|---|
| lfm2.5-1.2b | 95.6 → **103.6** | 14.67 → 14.63 | 23.44 → **23.87** | **+1.82%** |
| qwen3.5-2b | 68.9 → **73.3** | 7.83 → 7.79 | 13.49 → **13.64** | **+1.11%** |
| granite-4.2-3b | 30.8 → **34.9** | 4.99 → **5.05** | 7.87 → **8.19** | **+4.06%** |
| spark-4b | 27.0 → **29.2** | 4.20 → 4.19 | 6.68 → **6.81** | **+1.86%** |

**Prefill is 6-12% faster on every model tested, 24 pairs out of 24.** Decode
moved only on Granite (+1.23%, t = 4.8, 6/6), which is the model the attention
rewrite was measured on and the only one here with full attention over 40
heads; on the other three it is flat, and on qwen3.5-2b it is **0.57% slower**
with t = −4.85 and 0/6 — small, real, and the one thing in the night that went
the wrong way. Qwen3.5 is the hybrid recurrence, so it has the least attention
per token of the four and pays the rewrite's fixed cost without the win.

Cumulative score: **+1.1% to +4.1%**, and it is prefill that carries it.

### Quality: the softmax `expf` did not move anything

Four of the five changes are bit-exact; the NEON `expf` in the softmax is 1
ulp and every model's attention runs it, so there is no model for which a
byte-comparison is the right test. Instead, on `lfm2.5-1.2b`:

- **The argmax is unchanged at all 70 positions** of `pinfer logits --ids <70
  ids> --all --top 1`, on the int8 path *and* on `PN_NO_I8=1` — same md5 of
  the top-1 column in all four runs.
- **Paired ppl over 8192 positions**, `--dump-nll` + `nllcmp`: 3.4844 against
  3.4848 nats (ppl 32.6018 / 32.6158), difference **+0.0004 nats**, paired
  standard error 0.0005, **t = 0.80, indistinguishable**. The attention
  section gated the same kernel at t = 0.04 on Granite; this is the whole
  session's arithmetic measured at once and it is still inside the noise.

## Job 2: `pn_k_quantize_row_i8`, the last unclimbed region

### Pricing it first, because the old number is stale and wrong twice over

The "core" section above measured the activation quantiser at **4.2% of
prefill** on MiniCPM5 1B with temporary timers. That was before LTO, the panel
rewrite and the attention rewrite, so the expectation going in was that the
*share* had grown. It has not; it has shrunk, and the old number was measured
on a model this board no longer benches.

A temporary timer around the quantise call in `pn_matmul` (throwaway build,
never committed), over **one 512-token prefill and nothing else**. This last
part matters: `pinfer bench` also runs a prompt-lookup phase whose chunks go
through the same code, and timing inside `bench` charges the quantiser with
1153 calls where a prefill makes 512. `pinfer logits --ids <512 ids>` is one
prefill, one lm_head and nothing more.

| model | prefill wall | quantiser | share | calls |
|---|---|---|---|---|
| lfm2.5-1.2b | 4.89 s | 110.1 ms | **2.25%** | 512 |
| granite-4.2-3b | 14.44 s | 304.0 ms | **2.11%** | 1280 |
| spark-4b | 17.57 s | 350.1 ms | **1.99%** | 1152 |

Three reps each, spread under 1%. **So the whole region is 2.0-2.3% of
prefill, i.e. 0.50-0.56% of score if it were deleted outright**, and the
quantiser is *smaller* on bigger models, because its work is O(T·cols) against
the row loop's O(rows·cols·T) and big models have more rows. lfm2.5-1.2b is
the best case in the models on this board and it is 2.25%.

That is the answer to the question this section was sent to ask, and
everything below is the third of it that was reachable.

### How much of prefill is even serial: 4%

`/usr/bin/time` on the same prefill-only run, four cores:

| build | %CPU of 400 |
|---|---|
| main | **383-390%** |
| with the quantiser on the pool | **388-396%** |

**Prefill already runs at 96% of four cores.** There is about 0.8 s of
idle-core time in a 17.6 s prefill and the quantiser is most of it. Any future
hypothesis of the form "there is serial work left in prefill" is bounded by
that 4% before it is written, and this is one cheap number.

### Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| q1 | **The quantiser is the last serial block in prefill.** `pn_matmul` quantises the chunk's T activation rows in a bare loop on the calling thread while three cores wait; rmsnorm, rope, the KV store, swiglu and the conv all went onto `pn_parallel_for` long ago for exactly this reason, and the quantiser was missed because its cost is charged to the matmul it precedes rather than to a step of its own. Rows are independent and write disjoint memory | **yes, and it is this section's only win.** The timer, three reps: lfm2.5-1.2b **110.1 → 77.5 ms**, granite-4.2-3b **304.0 → 194.3 ms**, spark-4b **350.1 → 268.4 ms** — a third of the region, not the three quarters four cores would suggest, because 512-1280 dispatches per prefill is 512-1280 extra barriers and the rows are short. %CPU 386 → 394. End to end: **prefill +0.58% (lfm, t = 1.4), +1.05% (granite, t = 2.3), +0.63% (spark)**, pooled over lfm and granite **+0.82%, se 0.30, t = 2.68, 8/12**; decode untouched, because T = 1 falls through `pn_parallel_for`'s `n < 2` guard. **Byte-identical logits** on spark-4b, granite-4.2-3b and lfm2.5-1.2b, int8 and `PN_NO_I8` | **kept** |
| q2 | **The two scalar `FDIV`s per block are on the critical path.** A block is eight loads → an abs/max tree → `FMAXV` (~6 cycles) → `amax/127` → `1/dd` → the first `FCVTAS`; `isabench` prices the cheap ops at 2/cycle and `FCVTAS` at one per two, so the block's issue cost is ~30 cycles and its dependency chain ~50. Blocks are independent, so lift the body into a `static inline` and call it twice per iteration: two chains interleave and each one's divide latency hides under the other's converts. Bit-exact by construction | **no. gcc was already doing it.** spark-4b **270.1 → 269.1 ms**, lfm2.5-1.2b 71.3 → 70.1 ms — 0.4% and 1.7%, both inside the timer's own spread, on an instrument that separates 110 from 77.5 without difficulty. The premise was not tested before it was written and it was wrong: at `-O3` with the body inlined the scheduler already has the next block's loads in flight. **The quantiser is not latency-bound** | reverted |
| q3 | **Transpose the activation scales to `[block][column]`** (the panel section's h5, the "largest remaining identified item" at +2.9% of the block and about +0.2% of score) | **not taken, and its price has fallen.** h5's +2.9% comes from `isabench`'s synthetic block, and this section measures the transfer from that instrument to the engine at **0.33** (below). +2.9% of the block is therefore about +1.0% of the engine's gemm, +0.85% of prefill, **+0.21% of score at the block and +0.07% in the engine** — against changing `pn_act8`'s layout under `pn_k_act_deinterleave`, the decode kernel, the small-T kernel, `kcheck` and `gemvbench`, or adding a scratch transpose and a `T` argument to `pn_k_scratch_bytes`. **It is no longer the largest remaining item and it does not pay for its blast radius** | not written |
| q4 | Cheapen `dd = amax/127` and `id = 1/dd` (two unpipelined scalar divides per 32 values) by multiplying by `1/127.0f` and by a Newton-refined reciprocal | **not attempted, on purpose.** `backend/ref` defines those two expressions and `kcheck` holds every backend to the same integers, so this is not a NEON change — it is a change to what "correct" means, in all four backends, for every matmul in the engine, to buy part of a region worth 0.5% of score. q2 having shown the quantiser is not latency-bound removes the reason to want it | not tried |

### The quantiser, now that it is priced

- **2.0-2.3% of prefill**, 0.5% of score if deleted outright. The "core"
  section's 4.2% was a different model on a much slower engine; the share went
  *down* as prefill got faster, because prefill's other work got faster than
  the quantiser did and the quantiser was never the point.
- **q1 takes a third of it** and is bit-exact. What stops it taking three
  quarters is barrier count, not scaling: a prefill makes 512-1280 separate
  quantise calls, and at ~0.3 ms of work each a pool dispatch is a real
  fraction. Removing that needs the quantise folded into `mm_worker` behind a
  mid-job barrier the pool does not have — worth about +0.3% of score, and it
  is the only thing left in this region above noise.
- **The arithmetic is not the problem** (q2), and the layout item is the
  panel's, not the quantiser's (q3), and it has got smaller.
- So: **the region is closed.** It was 2% of prefill and there was a third of
  that in it.

## The probe and the engine: not the page cache, and it is inside the kernel

The panel section ended on an unresolved disagreement — `gemvbench` said the
FCVTL hoist was worth +4.8% of a kernel `perf` attributes 87% of prefill to,
and prefill moved 1.23% — and offered page-cache pressure as the reading,
with the previous section's 0.71 on the same file standing against it. This
section can settle it, because it has an instrument that section did not.

**Step 1: `membw` is not a residency check, so the page-cache evidence was
never measured.** `tests/resident` (committed with this section) is mmap +
mincore, touches nothing and warms nothing. Three `cat` passes over
`granite-4.2-3b` on this board left it **51.1% resident** while `tests/membw`
on the same file read **13.75 / 13.29 GB/s** — this board's documented
"resident" signature, to 0.7%. Two discarded bench runs took it to 96.1%. The
batch taken before that had a 24% prefill spread; the batch after had 0.67%.
Every residency claim in the sections above rests on `membw` and none of them
is evidence.

**Step 2: with residency actually verified, the ratio does not move.**
`spark-4b`, page cache dropped and swap cycled first, file **100.00%
resident** before and after, swap **0**, `membw` 13.85 / 13.39:

| | probe (`gemvbench` T=64, whole file, 4 reps each order) | engine prefill, 6 pairs |
|---|---|---|
| `285a73e` (hoist out) | 1992.6 ms / **131.9 GMAC/s** | 17745.2 ms |
| `cf9c342` (hoist in) | 1908.1 ms / **137.9 GMAC/s** | 17477.8 ms |
| | **+4.55%** | **−1.51%**, mean pair −1.30%, **6/6**, spreads 1.0% / 1.1% |

**ratio 0.33**, against the panel section's 0.26 in a window it suspected of
cache pressure. Residency was not the mechanism. The hypothesis is refuted,
not merely unsupported.

**Step 3: it is not `perf`'s attribution and it is not prefill's other 14%.**
A temporary timer around `pn_pool_run_n(mm_worker, ...)` in `pn_matmul`, on
spark-4b, 512-token prefill:

| | ms | share of prefill |
|---|---|---|
| matmul dispatch | 15181 / 2305 calls | **85.9%** |
| activation quantiser | 350 / 1153 calls | 2.0% |
| lora hook | 0.2 | 0.001% |
| everything else (attention, norms, rope, elementwise, load) | 2149 | 12.2% |

`perf`'s 86-88% was right. And putting that same timer in **both** panel
builds takes prefill's other 14% out of the question entirely — four
alternating pairs, spread under 0.7%:

| | matmul-dispatch ms | |
|---|---|---|
| `285a73e` | 15319.6 | median of 4 |
| `cf9c342` | **15089.5** | |
| | **−1.50%**, 4/4 | against the probe's +4.55% |

**The same ratio, 0.33, on the gemm alone.** So the disagreement is not in
prefill's composition, not in the profiler and not in the page cache: it is
between two measurements of `pn_k_gemm_i8` itself.

**Step 4: where it is.** Eight `gemvbench` passes against one prefill's
dispatch time, same weights, same T, same row split:

| build | 8 x probe pass | engine gemm | probe's deficit |
|---|---|---|---|
| `285a73e` | 15941 ms | 15319.6 ms | **−3.9%** |
| `cf9c342` | 15265 ms | 15089.5 ms | **−1.2%** |

`gemvbench` runs the *older* kernel 3.9% slower than the engine does and the
newer one 1.2% slower. Whatever constant offset there is between "eight probe
passes" and "one prefill's matmuls" is common to both rows, so the **2.7
points of difference is real, and 2.7 is the whole of the missing 3.05.** The
probe does not measure the engine's win badly; it measures the *baseline*
badly, and by a build-dependent amount.

I did not isolate why. The candidates left are the things `gemvbench` does
that the engine does not — `pthread_create` per rep instead of a persistent
pool, and 253 matrices back to back with nothing between them where the engine
puts attention, norms and the quantiser between every pair and arrives at each
panel with colder caches. Both would plausibly hurt a kernel with two `FCVTL`
in its block more than one with none.

### The rule, which is sharper than the warning it replaces

> `tests/gemvbench` in panel mode tells you **whether** an instruction stream
> got faster and in **which direction**. It does not tell you by how much, and
> its error is build-dependent, so its *ratios* do not transfer either. On
> this board it overstated a panel win by three times, on a fully resident
> file, twice, with different baselines.
>
> Take the size of a panel win from the engine's own clock. **A temporary
> timer around `pn_pool_run_n(mm_worker, ...)` in `pn_matmul` separates the
> two panel builds at 1.50% with a 0.7% spread in eight runs**, where
> `pinfer bench` needed six pairs to see 1.30% and `climb.sh`'s one-decimal
> tok/s cannot see it at all. It is three lines, it is thrown away
> afterwards, and it is now the right instrument for anything inside
> `pn_k_gemm_i8`.

## Two more board hazards

**Hazard 8: `tests/membw` on the model file is not a residency check.** It
reads 13.75 / 13.29 GB/s — indistinguishable from this board's resident
signature — on a file the kernel is holding 51% of. Use `tests/resident`
before a window and again after it, and want 99%+. Three `cat` passes are not
enough on a 2.4 GB file; two discarded bench runs are what actually got it
there.

**Hazard 9: on a 4 GB board, hazard 7 is not only the page cache.** A
`spark-4b` window read prefill **24.6 / 23.9 / 24.4 s** against the same
build's 17.5 s in a clean window, with the model file **99.96% resident**,
`free` showing 3.4 GB of cache and `membw` reading 13.40 GB/s. What had moved
was **swap**: `pswpout` climbing and 190 MB of the engine's own anonymous
pages — KV, scratch, the 33 MB `logits_all` — paged out, faulting back every
run. Nothing in the page-cache instruments sees it. Before a 2.4 GB+ window:

    sync; echo 3 | sudo tee /proc/sys/vm/drop_caches
    sudo swapoff -a && sudo swapon -a

and check `free` for `Swap used 0` afterwards as well as before. The window
taken that way had a **0.48% prefill spread**; the one before it had 45.8%.
This is why two of Job 1's four windows had to be re-taken.

## No regression

- `tests/kcheck` passes on the board against `spark-4b`, `granite-4.2-3b` and
  `lfm2.5-1.2b`, and on `ref` and `avx2` on the dev host. q1 changes no
  kernel, only who calls it, so no new case was needed and none would have
  caught anything.
- **Byte-identical logits.** `pinfer logits --ids <70 ids> --all` gives the
  same md5 before and after on **spark-4b, granite-4.2-3b and lfm2.5-1.2b**,
  on the int8 path and on `PN_NO_I8`. Quantising row *t* does not read or
  write anything row *t'* touches, so this is the proof rather than the
  assertion; no ppl gate applies and none was run for q1.
- `nm -S ./pinfer` still finds no `pn_k_gemm_i8`, so LTO and
  `-finline-limit=3000` still take. `mm_worker` is unchanged at 0x19a0 bytes
  and `.text` is the same 350283 either way: the loop moved into `quant_rows`,
  which the pool takes the address of, rather than growing anything.
- Decode is untouched by construction and measured so: −0.22% (lfm, t = −0.8),
  +0.76% (granite, t = +1.3), both spanning zero.

## What I believe and could not prove

- That `gemvbench`'s build-dependent deficit is cache state between matrices
  rather than its threading. Step 4 localises the disagreement to within
  `pn_k_gemm_i8` and shows the deficit is 2.7 points larger on the build with
  the two `FCVTL`s, which is the shape a cold-cache explanation predicts —
  but "colder caches hurt a convert-heavy block more" is an inference, not a
  measurement. A `gemvbench` that interleaved a fake attention read between
  matrices would settle it in one run.
- That folding the quantise into `mm_worker` behind a mid-job barrier is worth
  the remaining two thirds of q1's region, ~+0.3% of score. The arithmetic is
  512-1280 pool dispatches replaced by 512-1280 spin barriers among threads
  already awake; the trap is that `mm_worker` returns early when a thread's
  row range is empty, so the barrier has to sit above that return or it
  deadlocks. Not attempted tonight.
- That qwen3.5-2b's −0.57% decode (t = −4.85, 0/6) is the attention rewrite's
  fixed cost on a model with almost no attention to amortise it over. It is
  the only regression in the night and it was not chased.

---

# What `-finline-limit=3000` actually is, and a check that can see it — 2026-09-16

Board: syl-demo, Raspberry Pi 5, 4 GB, 4x Cortex-A76 @ 2.4 GHz, 16 KB pages,
gcc 14.2, `performance` governor, desktop session stopped. Tree: `main` at
`642b0b0`, worktree `climb/inline`. `gcc-12` (12.4.0) was installed on the
board for one window of this section and nothing else uses it.

Health, every batch: `throttled=0x0` on **all 54 readings**, start to finish.
Idle 47-49 C; 49.4-51.6 C between runs; **peak 59.8 C**, well under the 67.5 C
this board's previous section recorded. `scaling_cur_freq` **2400000 on every
one of the 54 readings**. `tests/resident` 100.00% on the model file before and
after every window, `Swap used 0` throughout. Nothing to report.

The section "`-finline-limit=3000` is still load-bearing, for a reason c2 does
not give" closed with three open items, and this section answers all three and
disagrees with the first:

> removing `-finline-limit=3000` costs prefill -1.85%, decode -3.11%, score
> **-2.80%**, 0/10 rounds either way ... **What the flag protects now is
> unidentified** ... **`nm -S` on those three symbols is no longer a
> sufficient check for it.**

**The 2.80% does not reproduce on this board, on either compiler, on either
tree.** What the flag *is*, on the other hand, turned out to be answerable
exactly and without a bench run at all.

## What the flag is: one parameter, and the proof is a checksum

`-finline-limit=n` is a legacy spelling that gcc turns into two `--param`s. Ask
the compiler rather than the manual (`gcc -O3 [flag] -Q --help=params`):

| build | `max-inline-insns-auto` | `max-inline-insns-single` |
|---|---|---|
| default at `-O3` | **30** | 200 |
| `-finline-limit=3000` | **1500** | 1500 |

`max-inline-insns-auto` is the budget for inlining a function that is **not**
declared `inline` — which is nearly every helper in this tree — and 30 is a
very small number. `max-inline-insns-single` governs the ones that are. Build
each half on its own and checksum the result:

| build | `.text` | md5 of `./pinfer` |
|---|---|---|
| default | 355,519 | `f33a9e629744` |
| `-finline-limit=3000` | 356,699 | `f24561d55c2a` |
| **`--param=max-inline-insns-auto=1500` alone** | **356,699** | **`f24561d55c2a`** |
| `--param=max-inline-insns-single=1500` alone | 356,375 | `5c4fe865a77b` |

**The `auto` half on its own is byte-identical to the whole flag.** The
`single` half changes the binary on its own and adds nothing once `auto` is
raised. The same holds on **gcc 12.4** (`c73de45c3cae` both ways), and gcc 15
on the dev host maps the flag to the same 1500. So:

> **`-finline-limit=3000` in this Makefile *is*
> `--param=max-inline-insns-auto=1500`, and nothing else.**

That is a bit-for-bit result, not a measurement, and it is the answer to "what
does the flag protect": not two named kernels, but the whole class of `static`
helpers with more than one call site — `pn_parallel_for`, `pn_rope`,
`pn_k_dequant_row`, `forward_chunk`, `run_n` and about thirty others whose
symbols appear in the default build and not in the flagged one. A function with
exactly one call site is inlined at either budget (gcc does that regardless of
`auto`), which is why the kernels c2 named are inlined either way and why
`nm -S` on them cannot see this flag.

## The budget is a plateau, and `.text` is not monotone in it

Sweeping `max-inline-insns-auto` alone, rebuilding and checksumming at each
step — 21 builds, no bench:

| auto | 30 | 35 | 40 | 45 | 50 | 55 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `.text` | 355519 | 356603 | 356487 | 357203 | 358147 | 358083 | 358523 | 359855 | 357359 | 358987 | **362279** |

| auto | 120 | 150 | 200 | 250 | 300 | 400 | 500 | 750 | 1000 | 1500 |
|---|---|---|---|---|---|---|---|---|---|---|
| `.text` | 358371 | 360399 | 359515 | 362795 | **363271** | 356571 | 356571 | 356627 | 356699 | 356699 |

Two things fall out, and the second kills an obvious check:

- **Every value up to 1000 produces a different binary; from 1000 to 1500 (and
  to the flag's 1500) they are identical.** The shipped setting is not on a
  knife edge, it is 500 past the last change the inliner makes.
- **`.text` is not monotone in the budget.** It peaks at 363,271 bytes at
  auto=300 — 7.6 KB *above* the value the flag produces — and the flagged build
  is only 1,180 bytes (0.33%) larger than the default one. **No `.text` bound
  separates a good build from a bad one**, in either direction.

## Reproduction: it does not reproduce

`pinfer bench <model> --no-warm --draft 0`, milliseconds (hazard 6), builds
alternating in one window, order reversed at the half, first round discarded,
15 s between runs. MiniCPM5-1B, the model the 2.80% was taken on, 100.00%
resident, `membw` 13.84-13.85 / 13.21-13.42 GB/s at the head of every window.

| window | builds | pairs | prefill mean Δ | t | decode mean Δ | t |
|---|---|---|---|---|---|---|
| A | none vs `-finline-limit=3000` | 10 | **−1.13%** | −2.33 | −0.47% | −1.13 |
| B | the same, inside a four-build window | 10 | **−0.84%** | −1.53 | −0.49% | −1.53 |
| C | the same, inside the budget sweep | 8 | **−0.66%** | −2.09 | +0.13% | +0.38 |
| **pooled** | | **28** | **−0.89%**, se 0.27 | **−3.31** | −0.30%, se 0.21 | −1.44 |

Pooled, 22/28 pairs favour the flag on prefill and 17/28 on decode.

| | prefill | decode | **score** |
|---|---|---|---|
| this section, gcc 14.2, 28 pairs | **+0.89% tok/s** | +0.30% (t = −1.44) | **+0.45%** |
| the section above, pi5c, gcc 12.2 | +1.85% | **+3.11%** | **+2.80%** |

**Prefill reproduces in direction and roughly half in size. Decode does not
reproduce at all** — it is the half the previous section called the larger and
more surprising one (-3.11%, 0/10), and here it is 0.30% with t = -1.44 over
28 pairs. The flag is still worth keeping; it is worth about **a sixth** of
what the record says.

## The second model says the same thing

`spark-4b` (2,725.6 MB, 100.00% resident before and after, page cache dropped
and swap cycled first per hazard 9, `membw` 13.85 / 13.36), four builds
alternating in one window, 7 rounds, first discarded, 20 s between runs:

| build | prefill ms | decode ms | prefill tok/s | decode tok/s | score |
|---|---|---|---|---|---|
| gcc 14.2, no flag | 17351.5 | 15274.1 | 29.51 | 4.190 | 6.8258 |
| gcc 14.2, `-finline-limit=3000` | **17237.3** | 15275.9 | 29.70 | 4.190 | **6.8365** |
| gcc 12.4, no flag | **16007.5** | 15294.3 | 31.99 | 4.185 | **6.9578** |
| gcc 12.4, `-finline-limit=3000` | **15928.5** | 15357.6 | 32.14 | 4.167 | 6.9449 |

| comparison | prefill mean Δ | t | wins | decode mean Δ | t | score |
|---|---|---|---|---|---|---|
| the flag, on gcc 14.2 | −0.81% | −1.51 | 5/6 | +0.07% | +0.19 | **+0.16%** |
| the flag, on gcc 12.4 | −0.53% | −1.98 | 5/6 | +0.33% | +1.60 | −0.19% |
| **gcc 12.4 vs 14.2, no flag** | **−8.02%** | **−27.0** | **6/6** | +0.41% | +1.55 | **+1.94%** |
| **gcc 12.4 vs 14.2, flagged** | **−8.51%** | **−22.7** | **6/6** | +0.75% | +3.33 | +1.75% |

**The 4B agrees with the 1B on both counts.** The flag is a small prefill win
and nothing on decode — score +0.16% here against +0.45% on MiniCPM5-1B, and
on a 2.7 GB model whose prefill is 17 s rather than 3.2 s. And the compiler
gap reproduces at the same size, 6/6 with t of 22-27.

One thing goes the other way and is recorded rather than explained: on this
model **gcc 12.4's decode is slightly slower**, +0.41% and +0.75% of
milliseconds with t = 1.55 and 3.33. It is a fifth of what the prefill win is
worth and it did not appear on MiniCPM5-1B (t = +0.06), but it is not nothing
and whoever takes the compiler question further should price decode as well as
prefill.

## Three explanations for the gap, two of them tested and dead

The previous measurement differs from this one in three ways at once: a
different board (`pi5c`), a different compiler (gcc 12.2 against 14.2) and a
tree two merges older. Two of those are controllable on this board.

**The compiler is not it.** `gcc-12` (12.4.0) was installed and the same two
builds made with it, then all four binaries run in **one** window, 10 pairs
each:

| comparison | prefill mean Δ | t | wins | decode mean Δ | t |
|---|---|---|---|---|---|
| gcc 14.2, flag on vs off | −0.84% | −1.53 | 8/10 | −0.49% | −1.53 |
| **gcc 12.4, flag on vs off** | **−0.39%** | −0.97 | 7/10 | −0.16% | −0.44 |

On the older compiler the flag is worth **less**, not more — score +0.22%
against gcc 14.2's +0.58% in the same window. Whatever made it 2.80% on pi5c,
it was not gcc 12.

**The tree is not it either.** `487c7db` (`Merge climb/attn2`) is the commit
the previous section's work landed as, and it was checked out, built both ways
with gcc 14.2 and run for 10 pairs on the same model in the same conditions:

| tree | prefill mean Δ | t | wins | decode mean Δ | t | wins | score |
|---|---|---|---|---|---|---|---|
| `main` 642b0b0 | −0.89% | −3.31 | 22/28 | −0.30% | −1.44 | 17/28 | **+0.45%** |
| **`487c7db`** | **−0.21%** | −0.52 | 7/10 | **+0.27%** | +0.70 | 3/10 | **−0.13%** |

On the older tree the flag measures **nothing at all** on this board. So the
two merges in between did not destroy a 2.80%; there was no 2.80% here to
destroy.

**What is left is the board**, and this brief forbids benching on pi5c (another
job owns it), so it was not tested and this is where the trail stops. Recorded
as an open item and not as a conclusion. The one thing that can be said against
the old number without touching pi5c is that it claimed **0/10 rounds either
way** — an unambiguous separation — where every window here splits 6-8 out of
10. Two boards of the same model, the same weights and the same source should
not disagree by a factor of six on a compiler flag, and one of the two readings
is probably a window rather than a build.

## The accident: gcc 12.4 builds this tree's prefill 7.9% faster than gcc 14.2

The gcc window above was run to price a flag and priced something much larger.
Same source, same `-O3 -flto=auto -mcpu=cortex-a76`, same board, same window,
10 pairs each:

| comparison | prefill mean Δ | se | t | wins | decode mean Δ | t |
|---|---|---|---|---|---|---|
| gcc 12.4 vs 14.2, neither flagged | **−7.91%** | 0.46 | **−17.4** | **10/10** | +0.03% | +0.06 |
| gcc 12.4 vs 14.2, both flagged | **−7.48%** | 0.29 | **−25.7** | **10/10** | +0.35% | +1.06 |

| build | prefill ms | decode ms | prefill tok/s | decode tok/s | score |
|---|---|---|---|---|---|
| gcc 14.2, flagged | 3192.0 | 3590.1 | 160.40 | 17.827 | 30.875 |
| **gcc 12.4, flagged** | **2961.1** | 3598.9 | **172.91** | 17.783 | **31.402** |
| | **+7.8% tok/s** | unchanged | | | **+1.7%** |

**Decode does not move** (t = +0.06 and +1.06), which is the right shape:
decode is DRAM-bound and prefill is instruction-bound, so a code-generation
difference should land entirely on prefill, and it does. **This is worth three
to four times what the flag this section was sent to investigate is worth**,
it is 10/10 and 20/20 with t of 17 and 26, and nothing in the tree mentions it.

It also reframes every cross-board comparison in this file: **pi5c and pi5b run
gcc 12, syl-demo runs gcc 14.2, and they have not been building the same
program.** A 7.9% prefill difference between compilers is larger than most of
the wins recorded in the eight sections above, and any number carried from one
board to another without noting the compiler is suspect. It was **not** chased
further here — this section had a different job — and what it costs is not
known: gcc 12.4 is two releases behind, and no quality, warning or
`kcheck` difference was looked for beyond the ones below.

## Is 3000 the right number?

Never swept before; swept here, in one window, four builds alternating, 8 pairs
each, on MiniCPM5-1B:

| `-finline-limit` | auto / single | prefill mean Δ vs default | t | decode mean Δ | t | score |
|---|---|---|---|---|---|---|
| (none) | 30 / 200 | — | — | — | — | — |
| **1000** | 500 / 500 | −0.59% | −1.68 | −0.12% | −0.40 | +0.34% |
| **3000** | 1500 / 1500 | −0.66% | −2.09 | +0.13% | +0.38 | +0.04% |
| **10000** | 5000 / 5000 | −0.86% | −1.64 | +0.37% | +0.99 | +0.07% |

**The three budgets are indistinguishable from each other**; every difference
between them is smaller than its own standard error. That is the answer, and
the checksum staircase above is the stronger form of it: **the binary stops
changing at auto=1000 and 3000 is already on the flat.** A larger budget is not
a free win and a smaller one is not a loss — anywhere from 1000 up is the same
program. Leave the number alone.

(Note that the staircase varies `auto` only; `-finline-limit=10000` also raises
`single` to 5000 and so is not one of the staircase's builds. It measured the
same as the other two.)

## The check that replaces `nm -S`, because the value here is the check

The old check was

    nm -S ./pinfer | grep pn_k_attn_scores     # absent = inlined = good

and the section above already showed it passes on a build that has lost the
flag. This section can say why it must: those kernels have one call site each,
and gcc inlines a single-call-site static regardless of `max-inline-insns-auto`.
The symbol test was never testing the parameter; it was testing something the
parameter does not control, and it happened to correlate once.

Three candidate replacements were considered and two rejected:

- **A `.text` bound.** Rejected by the staircase: `.text` is not monotone in
  the budget and the flagged build is 0.33% larger than the default one while
  an intermediate budget is 2.2% larger than either.
- **A different symbol.** `forward_chunk`, `pn_rope`, `pn_k_dequant_row` and
  `run_n` are symbols in the default build and are gone in the flagged one, so
  any of them would work *today*. Rejected because that is exactly the property
  c2's check had: it is an accident of where the inliner's greedy ordering
  happened to stop, it moves with the size of unrelated files, and the next
  person would be back here. A check should test the thing, not a correlate.
- **The parameter itself**, which the checksum result above proves *is* the
  thing. Taken.

`make check-inline`, wired into `make check-c` so it runs with every `make
check` on every host:

    check-inline: max-inline-insns-auto=1500 ok

and when the budget is gone:

    check-inline: FAIL - max-inline-insns-auto=30, want >= 1000
      This build has lost its inline budget: CFLAGS no longer
      carries -finline-limit=3000 or an equivalent --param.
      ...
    make: *** [Makefile:234: check-inline] Error 1

It reads the value out of `$(CC) $(CFLAGS) -Q --help=params`, so it tests the
flags this tree will actually build with rather than the flags someone meant to
pass. The bound is **1000**, which is where the staircase says the binary stops
changing, so it is a statement about the program and not about the spelling of
a flag. Three cases are handled deliberately:

- `LTO=0` is a documented escape hatch, so the check skips with a line.
- A compiler that will not report `--param` values at all (clang, or a future
  gcc that renames them) skips with a line rather than blocking a port.
- Everything else fails the build.

**The failure this catches is the realistic one and is otherwise silent**: the
Makefile discovers `-finline-limit` with a `-Werror` probe, so the day a
compiler drops the legacy spelling the probe fails, `LTOFLAGS` quietly loses
it, every test still passes and the tree is slower with nothing to say so. That
is now a hard build failure with the reason printed. The Makefile also gained a
fallback to `--param=max-inline-insns-auto=1500` for exactly that day, which
the checksum result shows is the same binary.

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| i1 | The flag is not "an inline budget" in general — find out which parameters it moves and whether both matter | **`max-inline-insns-auto` 30 -> 1500 is the whole of it.** `--param=max-inline-insns-auto=1500` alone builds a **byte-identical** `./pinfer` on gcc 14.2 *and* on gcc 12.4. `max-inline-insns-single` (200 -> 1500) changes the binary on its own and adds nothing once `auto` is up. A checksum, not a measurement | **this is the section's result** |
| i2 | What it protects is therefore not the two attention kernels: it is every `static` helper with more than one call site | **consistent with the symbol tables** — `pn_parallel_for`, `pn_rope`, `pn_k_dequant_row`, `forward_chunk` and `run_n` are out-of-line at the default budget and gone at 1500, while `pn_k_gemm_i8`, `pn_k_attn_scores` and `pn_k_attn_accum` are inlined at **both**, because a single-call-site static is inlined regardless of `auto`. That is why a2's `nm -S` test cannot see this flag | — |
| i3 | Reproduce the recorded prefill -1.85% / decode -3.11% / score -2.80% | **no.** 28 pairs over three windows on the same model: prefill **-0.89% ms** (se 0.27, t = -3.31, 22/28), decode **-0.30%** (se 0.21, t = -1.44, 17/28), **score +0.45%**. Prefill reproduces in direction at about half the size; **decode, which was the larger half of the old number, does not reproduce at all** | flag kept, number corrected |
| i4 | The gap is the compiler (pi5c is gcc 12.2, this board 14.2) | **no, and it is the wrong way round.** `gcc-12` 12.4 installed, all four builds in one window: on gcc 12.4 the flag is worth **+0.22%** of score against gcc 14.2's +0.58% in the same window | ruled out |
| i5 | The gap is the tree (this `main` is two merges past the commit that measurement landed as) | **no.** `487c7db` checked out and built both ways: prefill -0.21% (t = -0.52), decode +0.27% (t = +0.70), **score -0.13%**, 10 pairs. The flag measures *nothing* on the older tree on this board | ruled out |
| i6 | Then it is the board, and `pi5c` would show it | **not tested — the brief forbids benching on pi5c.** Recorded as the one live explanation and not as a finding. Against it stands only that the old reading was 0/10 both ways where every window here is 6-8/10 | open |
| i7 | A `.text` size bound is the cheap mechanical check | **no.** 21 rebuilds sweeping the parameter: `.text` is **not monotone**, peaking 7.6 KB *above* the flagged value at auto=300, and the flagged and default builds differ by 0.33%. No bound separates them | rejected |
| i8 | A different symbol (`forward_chunk`, `pn_rope`, ...) is the cheap mechanical check | works today and rejected anyway: it is a correlate of the inliner's greedy ordering, which is the same property that made c2's check rot. Testing the parameter tests the thing | rejected on purpose |
| i9 | Check the parameter, out of the CFLAGS the tree will really build with | **taken.** `make check-inline`, in `make check-c`, bound at auto >= 1000 because that is where the staircase says the binary stops changing. Skips with a line on `LTO=0` and on a compiler that will not report params; fails the build otherwise | **kept** |
| i10 | 3000 is a guess; a bigger budget may be a free win, or 3000 may be a knife edge | **it is a plateau and the sweep cannot separate the three budgets.** 1000 / 3000 / 10000 all read prefill -0.6 to -0.9% against the default and decode inside noise, with every difference between them smaller than its own se. The checksum staircase is the sharper statement: **the binary is identical for every auto >= 1000**, so 3000 is 500 past the last change. Do not fiddle with it | unchanged, now with a reason |
| i11 | (accident) the gcc window prices the compiler as well as the flag | **gcc 12.4 builds this tree's prefill 7.9% faster than gcc 14.2**, 10/10 and t = -17.4 unflagged, 10/10 and t = -25.7 flagged, with **decode unchanged** (t = +0.06). Score +1.6 to +2.0%, i.e. three to four times the flag. Not chased | **recorded, not acted on** |

## A tenth board hazard, and it cost this session a window

10. **A build not named `pinfer` is invisible to `pgrep -x pinfer`, and
    `ps -eo comm` shows a shell script as `sh`.** Hazard 5 says to use
    `pgrep -x pinfer` rather than `pgrep -f`, and that is still right — but
    this session first built its variants as `bin/pinfer.none` and
    `bin/pinfer.3000`, whose `comm` is `pinfer.none`, which `pgrep -x pinfer`
    does not match. A running batch was therefore reported as an idle board,
    `ps -eo pid,pcpu,etime,comm` showed its driver script only as `sh`, the
    batch was declared dead, and a second batch was started on top of it.

    **The two ran concurrently for ten minutes.** The numbers were prefill
    6935 / 6899 / 6774 ms and decode 7318 / 7425 / 7544 ms against the same
    builds' clean 3200 / 3590 — a clean factor of two on both halves, with
    `throttled=0x0`, 49-53 C and `scaling_cur_freq` 2400000 throughout. Every
    health check this file asks for passed on a window that was pure
    contention. What gave it away was that the *absolute* numbers were twice
    the previous section's, not anything within the batch.

    Fixes, all cheap: keep every build at `bin/<tag>/pinfer` so `comm` is
    always `pinfer`; use `ps -eo pid,args` and not `-eo comm` when looking for
    a driver script; and check the absolute milliseconds against the last
    section's before trusting a window, because a 2x contention error is
    invisible in a paired comparison — **both** builds were slowed equally and
    the ratio would have looked perfectly respectable.

## Quality

Nothing in this section changes a line of C. It changes which functions the
inliner folds together, and this tree builds with `-ffp-contract=fast`, so the
question "can an inlining decision move a float" is a real one and was checked
rather than assumed.

- **`tests/kcheck` passes with 0 failures on every build in this section** —
  `none`, `-finline-limit=1000/3000/10000`, each `--param` half on its own, the
  two gcc 12.4 builds and the two `487c7db` builds — against
  `models/minicpm5-1b.pnf` on the board.
- **No float moves, at any budget, on either compiler.** `pinfer logits --ids
  <70 ids> --all` over **eight** builds - default, 1000, 3000, 10000, each
  `--param` half alone, and the two gcc 12.4 builds - gives **one md5 per model
  per path**, on `spark-4b` (`12dcb1fa2246` int8, `e01e487f5b23` `PN_NO_I8`)
  and on `minicpm5-1b` (`d17dc54afc95`, `3dd60d1546bd`). Thirty-two runs, two
  distinct digests each, exactly as many as there are (model, path) pairs.

  This was worth checking and not assuming: the tree builds with
  `-ffp-contract=fast`, so whether a multiply and an add contract into an FMA
  can in principle depend on whether they ended up in the same function. On
  this tree they do not, and **that includes the gcc 12.4 build**, which is the
  stronger result of the two - the compiler swap in the section above is
  bit-exact on both models and both paths.
- No perplexity gate applies and none was run: nothing here alters arithmetic,
  and the byte-identical logits are the proof rather than the assertion.

## What is left, and what I believe but did not prove

- **The 2.80% is unexplained and the board is the only suspect left.** The
  compiler and the tree were both tested on this board and both are dead. What
  was not tested is `pi5c`, because this brief forbids it, and until somebody
  re-runs the flag there with the four builds alternating in one window, "it is
  the board" is a guess. **Whoever has pi5c should spend ten minutes on it**:
  `bin/none/pinfer` and `bin/il3000/pinfer` alternating for ten rounds on
  `minicpm5-1b` is the whole experiment.
- **I believe the old 2.80% was a window, not a build**, and this is an
  inference and not a measurement. The reasons: it reads 0/10 both ways where
  three independent windows here read 6-8/10; its decode half (-3.11%) is four
  times anything decode does in any window here and decode is the half of the
  step a code-generation change has the least purchase on; and the same flag on
  the same commit measures zero on this board. Against that, it was taken by
  the same protocol this section uses and its prefill half does reproduce in
  direction. **The honest statement is that the flag is worth about +0.45% of
  score on this board and that the record's 2.80% could not be reproduced.**
- **I did not identify a single function that carries the flag's 0.45%**, and
  I do not think there is one. The parameter it moves governs a whole class of
  inlines at once, the `.text` staircase shows the inliner reshuffling
  continuously from 30 to 1000, and the effect is prefill-weighted, which is
  where thirty small call-sites-per-chunk would show up. A per-translation-unit
  bisection (`--param` on `core/` only, then `backend/` only) was built and not
  run: at 0.45% of score the effect is at the instrument's resolution, and
  splitting it three ways puts every piece under it. That is the reason to stop,
  and it is also why the check tests the parameter rather than a symbol.
- **The gcc 12.4 prefill win is the largest thing this session found and it is
  not understood at all.** 7.5-8.5% of prefill, 20/20 and 12/12 across two
  models, decode flat or very slightly worse (spark-4b reads decode +0.41 to
  +0.75% ms against gcc 14.2, t up to 3.3, which is small and real and against
  it). Nobody has looked at what gcc 14 emits differently in `panel_gemm`.
  **This is worth a section of its own** and it should start with `perf stat`
  on the two prefills and a disassembly diff of the panel block, not with a
  bench batch.

---

# An eleventh board hazard, found while checking a correctness change — 2026-09-16

Board: pi5c, Raspberry Pi 5, 4 GB, NVMe, all-metal case, `performance`
governor, `throttled=0x0` at every reading, 48.3 C idle and 64.2 C at the end
of the batch. Caches dropped and swap cycled before each window (hazards 7 and
9). Model: `models/llama-3.2-1b.pnf`, 892,392,064 bytes, and the file it
replaces, which has the *same weights* and differs only in the RoPE band
written into its params — so the arithmetic per token is identical and any
difference is instrumental.

Alternating the two files new/old, new/old, four pairs, milliseconds
(hazard 6), first run discarded:

| | prefill median (ms) | decode median (ms) |
|---|---|---|
| re-converted (llama3 band) | 4185.6 | 4639.1 |
| the file it replaces | 4214.9 | 4585.2 |
| ratio | 0.993 | 1.012 |

Decode read 1.2% slower on the new file and — worse — it read slower in
**all four pairs**, which is the pattern a consistent regression makes.

11. **In an A/B alternation the first run of a pair reads slow, and four
    consistent pairs are not evidence.** Running the *same file under two
    names* in the same alternation reproduces it exactly: 4719.5/4603.0,
    4675.1/4627.1, 4664.5/4635.0, 4650.1/4646.9 — first position slower in
    four pairs out of four, medians 4670 against 4631, a 0.8% bias with
    nothing whatever between the two runs. Prefill shows the same sign at
    0.4%. So an ABAB schedule assigns its own bias to whichever build is
    first, and repeating the pair does not average it out because the bias is
    not random.

    The fix is ABBA, or a same-file control run in the same window. The
    control costs one extra batch and is the only thing here that could
    distinguish a 1% regression from the schedule. Hazard 10's lesson was
    that a paired comparison hides a 2x error in the absolute numbers; this
    is the other half — a paired comparison can also *manufacture* a 1%
    difference that is not in either build.

With the control subtracted there is nothing to see, which is the expected
answer: same weights, same kernels, same number of operations, and the band is
built once into a table at context creation rather than per token.

---

# Is q4_k really slower? The rejected table had q6_k's bytes in it — 2026-09-16

Board: pi5c, Raspberry Pi 5, 4 GB, all-metal case, `performance` governor,
`throttled=0x0` and `scaling_cur_freq` 2400000 at every reading, 45.0 C idle
and 52.1 C at the end of the longest batch, `/proc/loadavg` below 0.8
throughout. No swap configured on this board, so hazard 9 does not apply.
`tests/membw` read **13.84 / 13.33 / 12.83 / 12.41 GB/s** at one to four
threads at the start, the middle and the end of the session — this board's
signature to 0.2% — and `tests/resident` put `k2-0.9b-q41.pnf` at 100.00%
before the one window that used a real file.

README's *Could narrower weights be faster?* rejects a `q4_k` weight type on a
build that measured 15% slower, and explains it with a crossover table. This
section re-opens it, and the first thing it does is check the table.

## The cell is wrong, and it is the one the whole argument rests on

    | q4_k | 26.25 bytes / 32 weights | 1.91 ns memory |

A Q4_K super-block is **144 bytes per 256 weights** — `ggml_half d`,
`ggml_half dmin`, `uint8_t scales[12]`, `uint8_t qs[128]` — which is **18.00**
bytes per 32 and 4.5 bits a weight, exactly what the row above it in the same
README says. 26.25 is 210/256·32, which is **q6_k**'s figure; the q4_k row
carries it. The tree has had the right number in
`tools/pinfer_tools/quant.py` since the repack was written:

    GGML_Q4_1: (32, 20), GGML_Q4_K: (256, 144), GGML_Q6_K: (256, 210)

So the memory term is **1.35 ns** per 32 weights at this board's two-reader
13.33 GB/s, not 1.91, and q4_k reads **10% fewer** bytes than q4_1 rather
than 31% more. Everything the old paragraph concludes follows from having
scored it as the wider format.

## The kernel, and a probe that does not need the file format

`tests/q4kbench` is committed with this section. It synthesises q4_k
super-blocks in ggml's own layout, repacks each one into the q4_1 row the
converter would have produced — same integers, `D = d*sc`, `M = -dmin*m` — and
runs both kernels over **the same weights**, with `mm_worker`'s row split, so
the only difference between two timings is the bytes and the instructions.
No `.pnf` has to carry q4_k to learn what it costs. `verify` checks both
against a float reference: q4_k lands at 1.6e-7 relative and the q4_1 repack
at 4.3e-5, which is the fp16 rounding of the effective scale — the quality
this format loses, visible in miniature.

144 = 16·9, so an array of Q4_K blocks is 16-byte aligned block by block and
every block's quant run starts on a 16-byte boundary. **Nothing needs
repacking**; the converter can copy the tensor. That is not true of any
unpacked-scale variant: a 20-byte header pads to 32 and the block becomes 160
bytes, which is q4_1 again.

The body is the q4_1 body with twice the group. ggml packs byte *k* of group
*j* as index *k* of sub-blocks 2*j* (low nibble) and 2*j*+1 (high), both in
true k order — so q4_k wants the **plain** activation order, not the
`[even][odd]` one `pn_k_act_deinterleave` produces for q4_1. Eight quant
loads, eight `AND`, eight `USHR`, sixteen `SDOT` into eight accumulators.

The epilogue is the whole difference between the formats, and it is the thing
the old paragraph rejected q4_k for. All sixteen 6-bit fields come out of the
16-byte header in **seven instructions**:

    ta = TBL(hdr, [4 5 6 7 | 12 13 14 15 | 8 9 10 11 | 12 13 14 15])
    ta = USHL(ta, [0 x12 | -4 x4])              high nibble of scales[8..11]
    ta = AND (ta, [3F x4 | 0F x4 | 3F x4 | 0F x4])
    tb = TBL(hdr, [-- x4 | 4 5 6 7 | -- x4 | 8 9 10 11])   out of range -> 0
    tb = SHL(USHR(tb, 6), 4)                    the two high bits, moved up
    t  = ta | tb            lanes 0..7 scales, lanes 8..15 mins

## What it costs to issue, measured

`tests/q4kbench l1`, cols 2048, one core, an L1-resident row, so there is no
memory system in it at all. ns per thousand weights, best of five, run twice,
2.4 GHz:

| kernel | ns/kw | cycles / 256 weights | |
|---|---|---|---|
| q4_1, the engine's own `pn_k_gemm_i8` | **66.0 / 66.1** | 40.6 | |
| q4_k | **87.0 / 87.0** | 53.5 | **+31.7%** |
| q4_k, the six-bit unpack deleted | **62.1 / 62.2** | 38.2 | **−5.9%** |
| q4_1, loads only | 47.0 / 46.9 | 28.9 | |
| q4_k, loads only | 42.2 / 42.2 | 26.0 | |

**The six-bit unpack costs 24.9 ns/kw — 15.3 cycles per super-block, 29% of
the whole kernel** — and everything else about q4_k is 6% *cheaper* to issue
than q4_1, because q4_1 pays eight fp16 scale/min pairs per 256 weights (eight
`FCVTL` and eight 64-bit loads) where q4_k pays two.

15.3 cycles is more than seven instructions, and the section above this one
says why: the seven-instruction TBL sequence is followed by six widening ops
and **four `UCVTF`**, and `isabench` measured a convert at 2.001 cyc/ins
holding a pipe — four SDOT slots each. The four converts are 16 of the ~37
slots. If this ever needs to be cheaper there are two known moves, neither
implemented: the bias trick `isabench` already prices (`ORR` into the mantissa
of 1.5·2^23 and one `FSUB`, 8 slots for 16), and putting the scales in the
file as bytes, which costs 4 bytes a super-block and saves the seven TBL ops.

## Against q4_1 at 2 and 4 readers, which is the question

819.2 M weights, 512.0 MB of q4_1 against 460.8 MB of q4_k, `mm_worker`'s row
split, best of five, **run twice** — both passes below, cols 2048 (row 1280 B):

| readers | q4_1 | q4_k | q4_k, unpack deleted | q4_k vs q4_1 |
|---|---|---|---|---|
| 1 | 62.08 / 62.05 | 81.85 / 82.43 | 56.50 / 56.46 | **+32%** |
| **2** | **48.72 / 48.86** | **43.16 / 43.04** | 43.20 / 43.61 | **−11.4% / −11.9%** |
| 3 | 51.80 / 51.81 | 46.26 / 46.22 | 45.88 / 46.02 | −10.7% |
| 4 | 55.03 / 52.48 | 49.01 / 49.70 | 49.40 / 49.35 | −11.0% / −5.3% |

and at cols 8192 (row 5120 B), 2 readers: q4_1 52.02, q4_k 42.76, **−17.8%**.
In GB/s at two readers q4_k reaches **13.03-13.15** against `membw`'s 13.33,
and q4_1 **12.79-12.91**.

**The reader count does not open anything, because the premise is false.**
The idea this section was sent to test was that q4_k might be arithmetic
bound at two readers and memory bound at four, and that doubling the
arithmetic for a 6% bandwidth loss would be the trade it wants. It is not
arithmetic bound at two readers: deleting its entire unpack moves it by
nothing at two, three or four readers, and four readers is 14% *slower* than
two for both formats, exactly as `pn_k_gemv_threads` already says. q4_k is
arithmetic bound only at one reader, and one reader is not a count this engine
uses. **`pn_k_gemv_threads` = n/2 stands for q4_k as it does for q4_1.**

What does decide it is the bytes, and at two readers the win is the byte ratio
160/144 = 11.1% almost exactly. That is the number to plan on.

## A correction to this file: `rowbw`'s "the layout is free" is not general

Building the probe turned up something that is not about q4_k at all. The
first cols the probe used was 4096, and q4_1 read **9.2 GB/s** there against
12.8 at every other width — a 28% hole. It is not the probe:
`tests/rowbw` reproduces it on the real `k2-0.9b-q41.pnf`, two readers, three
reps each, and shows it is the *kernel's* interleaved order and not the bytes:

| cols | row bytes | linear | grouped (`dot_q4_i8`'s order) |
|---|---|---|---|
| 1536 | 960 | 13.35 | 13.38 |
| 2048 | 1280 | 13.35 | 13.33 |
| 3072 | 1920 | 13.38 | 13.38 |
| **4096** | **2560** | 13.33 | **11.79** |
| **5120** | **3200** | 13.36 | **12.79** |
| 6144 | 3840 | 13.33 | 13.24 |
| 8192 | 5120 | 13.30 | 13.28 |
| 10240 | 6400 | 13.29 | 13.39 |

The second-pass section above concluded "identical, and both at the two-thread
membw plateau — repacking the format to interleave the scales with the quants
would buy nothing". It measured cols 2560 and 10240. **Both are outside the
hole**, and the conclusion is true there and false at 4096 and 5120. This
model's down projection is cols 5120 — 137.6 MB, 21% of its decode matmul,
reading 4.3% slow — and cols 4096 is the `wo` width of every 4096-hidden
model in the fleet's future. That is worth about 0.9% of this model's decode
matmul and more elsewhere, and it is a separate climb. Note that q4_k does
not have it: one Q4_K block is one contiguous 144-byte run, so there is only
ever one stream.

The narrow lesson for anyone using this file: **do not baseline q4_1 at cols
4096 or 5120.** Every comparison above is at 2048 and 8192 for that reason.

## What the prize is, and what it would cost

`k2-0.9b-q41.pnf`, decode-step matmul bytes, from `pinfer info -v`:

| | bytes | |
|---|---|---|
| q4_1 (wq, wk, wv, wo, w1, w2, w3) | 550.5 MB | 84% |
| q8_0 (lm_head) | 104.9 MB | 16% |
| total | **655.4 MB** | |

At 4.5 bits those 550.5 MB become 495.5 MB and the total 600.3 MB, **−8.4% of
a decode step's read**. Decode is ~91% matmul, so about **−7.6% of a decode
token** — and the file ships 53 MB smaller. Beside that, the paired-perplexity
run this session was given: Q4_K_M repacked is +2.24% over f32 where q4_1 from
bf16 is +12.15%, so **q4_1's fp16 scales are throwing away 9.69% of this
model's quality (t 6.62)** and a native q4_k build keeps it. That model is
unusually quantisation-sensitive — the same test puts Qwen3.5-0.8B at +6.52% —
so do not carry 9.69% to the fleet.

## Hypotheses tried

| | | |
|---|---|---|
| h1 | q4_k's 26.25 bytes/32 is right | **refuted** — 144/256 = 18.00; 26.25 is q6_k |
| h2 | the six-bit unpack is what sinks q4_k | **refuted at 2+ readers** — deleting it moves nothing; it costs 29% of issue and the kernel still has issue headroom |
| h3 | q4_k is arithmetic bound at 2 readers and wants 4 | **refuted** — memory bound at 2; 4 readers is 14% slower for both formats |
| h4 | q4_1's three-stream row is free (this file, earlier) | **refuted at two widths** — 11.6% at cols 4096, 4.3% at cols 5120, on the real file |
| h5 | q4_k wins by the byte ratio at the shipping reader count | **held** — 11.4/11.9% measured against 11.1% predicted |

## What this does not show

The probe is a probe. It runs the engine's own `pn_k_gemm_i8` as the q4_1
baseline and reproduces `gemvbench` on the real file at the plateau widths
(12.79-12.91 GB/s here against `gemvbench`'s 12.55 over `k2-0.9b-q41.pnf`),
which is the strongest cross-check available without the format work — but
**no q4_k weight has been through the engine**. The end-to-end number is a
prediction from the byte ledger, not a measurement, and the rule three
sections up applies: take the size of a win from the engine's own clock.

Nothing in the tree changed except `tests/q4kbench`, the Makefile rule for it
and the README section it refutes. `tests/kcheck` passes.

## Recommendation

**The rejection does not stand.** Do the format work: `PN_Q4_K` in
`core/pnf.h` (144-byte super-blocks, copied whole, `pn_row_bytes` =
cols/256·144), a converter path that copies Q4_K tensors instead of repacking
them, `pn_k_act_deinterleave` returning 0 for it, the dot in all four
backends — `tests/q4kbench`'s is the neon-dp one and it is correct against a
float reference — and a `kcheck` case. Then re-measure decode on the engine's
own clock and re-run the paired perplexity. The predicted prize is a file 53 MB
smaller, a decode token ~7.6% faster and 9.7% of K2-Horizon's quality that
repacking currently throws away; the honest floor, if the end-to-end
disagrees with the ledger, is the quality and the size, which do not depend on
the kernel at all.

---

# gcc 12.4 against gcc 14.2: the same eighty instructions in a worse order — 2026-09-16

Board: syl-demo, Raspberry Pi 5, 4 GB, 4x Cortex-A76 @ 2.4 GHz, 16 KB pages,
`performance` governor, desktop session stopped. Tree: `main` at `dc92734`,
worktree `climb/gcc`. Compilers: `gcc-12` 12.4.0, `gcc-13` 13.3.0 and `clang`
19.1.7 (both installed for this section), `gcc-14` 14.2.0, all Debian, all
building the same source with the same `CFLAGS`.

Health, every batch: `throttled=0x0` on **all 114 runs**, start to finish.
Idle 48.8-49.9 C; 54.9-57.6 C through every MiniCPM5-1B window and 58.7-61.5 C
through the Spark-4B one, with a **peak of 66.4 C** on a spot reading during
the 4B window — under the 67.5 C this board's panel section recorded.
`scaling_cur_freq` **2400000 on every one of the 114 runs**, sampled at 1 Hz
for the whole of each run and reported as that run's minimum.
`tests/resident` 100.00% on the model file before and after every window,
`Swap used 0` throughout, `tests/membw` 13.84-13.85 / 13.27-13.50 GB/s on
minicpm5-1b and 13.85 / 13.32 on spark-4b at the head of each window.
`tests/kcheck` passes with 0 failures on **every one of the eleven builds** in
this section. Nothing to report.

The section above found this by accident and left it with a sentence:

> **The gcc 12.4 prefill win is the largest thing this session found and it is
> not understood at all.** ... Nobody has looked at what gcc 14 emits
> differently in `panel_gemm`. **This is worth a section of its own** and it
> should start with `perf stat` on the two prefills and a disassembly diff of
> the panel block, not with a bench batch.

It is understood now. It is **one basic block, eighty instructions, and the
order they are in**: gcc 12 and 13 interleave the block's four independent
SDOT chains and gcc 14 does not, and `tests/isabench` prices those two orders
of the same eighty instructions at **17.17 against 15.43 MAC/cycle** with no
compiler anywhere near the measurement. Writing the order down in one asm
statement takes **+4.15% of prefill** back on gcc 14, on both models, and
leaves a gcc 14 build scoring what a gcc 12 build scores. It is gated to
gcc 14+ because gcc 12, gcc 13 and clang are each measurably worse with it,
and the clang half of that is not what the disassembly predicted.

## 1. It reproduces, at −8.6% of prefill

`pinfer bench --draft 0 -c 2048`, milliseconds (hazard 6), the two builds
alternating in one window at `bin/<tag>/pinfer` (hazard 10), order reversed at
the half, first round discarded, 20 s between runs. MiniCPM5-1B, 100.00%
resident.

| | prefill ms | decode ms | prefill tok/s | decode tok/s | score |
|---|---|---|---|---|---|
| gcc 14.2 | 3261.3 | 3610.6 | 157.0 | 17.726 | 30.481 |
| **gcc 12.4** | **2972.4** | 3641.3 | **172.3** | 17.576 | **31.091** |
| | **−8.86%** | +0.85% | | | **+2.00%** |

Medians of nine pairs. The paired form, which is the honest one:

| | mean pair Δ (gcc 12.4 vs 14.2) | se | t | gcc 12 wins |
|---|---|---|---|---|
| prefill | **−8.62%** | 0.66 | **−13.0** | **9/9** |
| decode | +0.51% | 0.67 | +0.8 | 3/9 |
| score | **+1.91%** | 0.38 | **+5.0** | 8/9 |

And Spark-X2.5-4B, in its own window after a `drop_caches`, 100.00% resident,
five pairs, within-batch spreads of **0.28% and 0.81%**:

| | prefill ms | decode ms | prefill tok/s | decode tok/s | score |
|---|---|---|---|---|---|
| gcc 14.2 | 17265.5 | 15153.2 | 29.65 | 4.2235 | 6.8748 |
| **gcc 12.4** | **16024.8** | 15301.1 | **31.95** | 4.1827 | **6.9542** |
| | **−7.19%** | +0.98% | | | **+1.16%** |

| | mean pair Δ (gcc 12.4 vs 14.2) | se | t | gcc 12 wins |
|---|---|---|---|---|
| prefill | **−7.31%** | 0.15 | **−47.9** | **5/5** |
| decode | **+1.01%** | 0.22 | **+4.7** | **0/5** |
| score | **+1.16%** | 0.18 | **+6.3** | 5/5 |

Direction and size both match the accident's reading (−7.9% and −8.5%,
t = −17.4 and −25.7) on both of the models it used. These are independent
windows, on a tree two commits further on, with the first round discarded, and
the **absolute** numbers agree with the record: gcc 14.2 reads 17265 ms on
spark-4b against the five-climbs section's 17548 ms on gcc 14.2 at a different
commit, 1.6% apart, which is hazard 10's check that a window is not contended
(that hazard's contaminated window was a clean factor of two out).

**Decode does not move on the 1B**, which is the shape a code-generation
difference has to have. On the 4B it moves 1.0% **against** gcc 12 (t = +4.7,
0/5) — small, real, reproducing the accident's +0.4 to +0.75%, and the only
thing anywhere in this section that favours gcc 14.

## 2. All of it is in `mm_worker`, and 87% of that is one loop

`perf stat` on a prefill-only run (`PN_BENCH_TG=1`), three alternating reps
each, medians:

| | instructions | cycles | IPC | branch misses | backend-stalled cycles |
|---|---|---|---|---|---|
| gcc 12.4 | **68.93 G** | **28.27 G** | **2.44** | 2.07 M | 9.66 G |
| gcc 14.2 | 67.98 G | 30.56 G | 2.22 | 1.59 M | **12.59 G** |
| | **−1.4%** | **+8.1%** | **−9.0%** | | **+30.3%** |

**gcc 14 retires 1.4% fewer instructions and takes 8.1% more cycles.** It is
not the instruction count, it is not branches, and the whole of the extra
2.29 G cycles is backend stall (+2.93 G). That is the signature of an issue
problem, not of more work.

`perf record` of the same run, cycles, flat:

| symbol | gcc 12.4 | gcc 14.2 | cycles 12.4 | cycles 14.2 | Δ |
|---|---|---|---|---|---|
| `mm_worker` | 82.57% | 83.90% | 23.28 G | 25.58 G | **+2.30 G** |
| `pn_k_attn_scores_n` | 5.80% | 5.01% | 1.63 G | 1.53 G | −0.10 G |
| `pn_k_attn_accum_n` | 5.38% | 5.08% | 1.52 G | 1.55 G | +0.03 G |
| `ew_swiglu` | 2.06% | 1.72% | 0.58 G | 0.52 G | −0.06 G |
| `quant_rows` | 1.29% | 1.30% | 0.36 G | 0.40 G | +0.03 G |
| | | | | **these five** | **+2.20 G** |

of a whole-run difference of **+2.30 G**. **The regression is inside
`mm_worker` and nothing else moves.**

`perf annotate`, summed over the addresses of the panel's inner block loop,
puts 78.6% of `mm_worker` in it on gcc 12 and 79.3% on gcc 14 — 18.30 G
against 20.29 G cycles, **+1.99 G, which is 87% of the whole difference**.
The loop is 11% slower and there is nothing else to find.

## 3. The two loops are the same instructions

The q4_1 panel block, `PN_PANEL_LOADW` + four `PN_PANEL_COL`s, as emitted:

| | instructions | sdot | ldr | ldp | ldur | mov/movi | fmul | scvtf | fmla |
|---|---|---|---|---|---|---|---|---|---|
| gcc 12.4 | **81** | 32 | 19 | 3 | 1 | 4 | 4 | 4 | 8 |
| gcc 13.3 | **81** | 32 | 19 | 3 | 1 | 4 | 4 | 4 | 8 |
| gcc 14.2 | **80** | 32 | 18 | 4 | — | 4 | 4 | 4 | 8 |

Twenty-two load instructions either way for the same twenty-six loads; gcc 14
pairs one more of them. Nothing here explains 11%.

What differs is the **order and the register assignment of the four SDOT
chains**. Each column accumulates eight dependent SDOTs into one int32
register, and the four columns are four independent chains:

| | accumulator registers | longest run of consecutive same-chain SDOTs |
|---|---|---|
| gcc 12.4 | 4 | **1** — perfect round robin, all 32 |
| gcc 13.3 | 4 | **1** |
| gcc 14.2 | **3** (one reused) | **4**, four times over |
| clang 19.1 | 4 | **4** — and section 8 is what that turned out to be worth |

gcc 14 writes each column's chain out largely in a run, with that column's
float epilogue next to it, and reuses one register for two of the four chains.
gcc 12 and 13 interleave all four chains one SDOT at a time and put the four
epilogues at the end.

The mechanism is already measured in this file, in the panel section's chain
sweep: **a dependent chain of `SDOT`s issues at one per cycle and two
independent chains issue at two.** A run of four same-chain SDOTs is four
cycles where two would do, and the A76's window does not always reach past the
column's epilogue to find the next chain.

## 4. `tests/isabench`: the order alone is worth 11.3%

The inference above is testable without a compiler. `tests/isabench` gained
one test, `PANEL q4_1 rr`: the existing `PANEL q4_1 blk` block **instruction
for instruction** — twelve panel loads, eight activation loads, four zero
seeds, thirty-two SDOTs and four six-instruction epilogues — with the four
chains round robin and the epilogues at the end. Same opcodes, same operands,
same L1-resident panel, no loop around it, no memory system. Only the order.

| block | MAC/cycle | |
|---|---|---|
| `PANEL q4_1 blk` — column at a time, gcc 14's order | **15.43** | what this file has measured since the panel section |
| **`PANEL q4_1 rr` — round robin, gcc 12/13's order** | **17.17** | **+11.3%** |
| | | *and see the note below: this pair is on the wrong base* |
| `PANEL q8_0 blk` | 16.77 | |
| `PANEL sdots only` | 23.58 | |

Five runs of three reps each: `blk` reads 15.38-15.43 and `rr` 17.11-17.19
every time. `isabench` voids its own run if `scaling_cur_freq` moves between
its first and last test, and it never did. One caveat on the instrument: a
**clang**-built `isabench` reads the same 15.38 for `blk` and **16.85** for
`rr`, so which compiler builds the harness around the asm moves the gap
between **9.6% and 11.4%**. The direction and the order of magnitude do not
move, and the engine's own +11% of cycles in the same loop is inside that
range; the third digit of 11.3% is not load-bearing.

**+11.3% of the block, against +11% of cycles in the engine's own loop and
−8.6% of prefill end to end.** The three numbers are the same number.

> **Re-based, see "The panel table re-based" at the end of this file
> (2026-09-16).** `P_BLOCK` and `P_BLOCK_RR` are built on `P_LOADW`, which
> loads the four-row scale and min as two `LDR d` and `FCVTL`s each — the mix
> the pack emitted **before** h2 landed, and not what `PN_PANEL_LOADW` has
> done since. They also read all four columns' activations from one address.
> The conclusion stands and the number was **too small**: on the kernel's own
> mix, with four addresses, the same comparison at equal instruction count and
> equal load form reads **15.62 against 17.65, +13.0%**. The two `FCVTL`s were
> masking part of the effect.

## 5. Source order is not the source's to choose

Three spellings of the same loop were compiled with both compilers:

- column at a time, as the tree has it (`PN_PANEL_COL` x 4);
- dot-then-epilogue, the four SDOT chains written out first and the four
  epilogues after (`PN_PANEL_DOT` + `PN_PANEL_EPI`);
- round robin, the thirty-two SDOTs written k-step at a time across the four
  columns, which is exactly what gcc 12 emits.

**All three produce a byte-identical inner loop on each compiler** — md5 of
the extracted basic block, gcc 12 `658426f95f8f` for all three, gcc 14
`598ed4f22249` for all three. gcc re-derives the order from the dataflow
graph and the source's order contributes nothing. Rewriting the panel macros,
which is where this investigation was told to look first, cannot reach it.

**Sixty optimisation flags cannot reach it either.** Every scheduling flag
(`-fno-schedule-insns2`, `-fschedule-insns`, all five `-fno-sched-*-heuristic`,
`-fsched-pressure`, `--param=sched-autopref-queue-depth`,
`--param=max-sched-ready-insns`, `--param=sched-mem-true-dep-cost`), every
register-allocation flag (`-fira-algorithm=priority`, `-fira-region=one`,
`-fno-rename-registers`, `-fno-caller-saves`, `-fno-web`, `-fno-ree`), the
whole tree-optimiser list, `-O2`, `-funroll-loops`, every `-mtune=` the
compiler knows and `-march=armv8.2-a+fp16+dotprod` instead of
`-mcpu=cortex-a76`: the q4_1 panel loop is the same eighty instructions in the
same order in all of them. The only flag that changes it at all is
`-fno-tree-slp-vectorize`, and **it does not recover the time**: +0.53% of
prefill (t = +0.76, 3/6) in the four-way window below, on a build whose loop
really is different (84 instructions, chains interleaved). That is this
file's own lesson about proxies, repeating: a schedule that looks right is not
a schedule that is fast, and only the clock says which.

## 6. Which release: gcc 13.3 is on gcc 12's side

`gcc-13` 13.3.0 was installed for one window. Its q4_1 panel loop is gcc 12's
— 81 instructions, four accumulators, round robin — and it benches as gcc 12
does. Four builds alternating in one window on MiniCPM5-1B, six pairs, first
round discarded:

| build | prefill ms | vs gcc 14.2 | t | wins | decode ms | vs 14.2 | score vs 14.2 |
|---|---|---|---|---|---|---|---|
| gcc 12.4 | **2950.7** | **−8.00%** | **−10.6** | **6/6** | 3650.6 | +0.61% | **+1.67%** |
| **gcc 13.3** | **2957.2** | **−7.97%** | **−11.7** | **6/6** | 3627.4 | +0.34% | **+1.85%** |
| gcc 14.2 | 3223.8 | — | — | — | 3612.8 | — | — |
| gcc 14.2 `-fno-tree-slp-vectorize` | 3244.4 | +0.53% | +0.8 | 3/6 | 3583.8 | −0.33% | +0.15% |

**The regression is gcc 13 → gcc 14**, not gcc 12 → gcc 14, and it is a clean
step: 12.4 and 13.3 are indistinguishable from each other and both are 8%
ahead of 14.2.

## 7. The fix: the thirty-two SDOTs as one asm statement

If the order is the whole of it and no source order and no flag reaches it,
the only thing left is to write the order down. `PN_PANEL_SDOT4` is the
block's thirty-two `SDOT`s and four zero seeds as a single `__asm__`
statement, round robin, with the eight weight vectors and eight activation
vectors as `"w"` inputs and the four sums as `"=&w"` outputs. **Every load,
all the addressing, the whole float epilogue and the loop stay the
compiler's**; the asm is the arithmetic core and nothing else. It is one
statement, not a barrier per instruction — h3 in the panel section rejected
the latter and its reason does not apply here.

gcc 14.2 then emits the interleaved loop: 80 instructions, four accumulators,
longest same-chain run **1**. gcc 12.4 emits it too, one instruction shorter
than its intrinsic version (`movi` where it had `mov`).

It is gated `#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 14`,
with `PN_PANEL_COL` as the fallback, and **every clause of that gate is a
bench result** rather than a guess about who needs it — section 8 has the
three measurements that produced it, including the one that is not what the
disassembly predicted.

## 8. Before and after

Four builds alternating in one window per model, at `bin/<tag>/pinfer`, order
rotated every round, first round discarded, 20 s between runs; milliseconds.
MiniCPM5-1B 100.00% resident, seven rounds; Spark-X2.5-4B 100.00% resident in
its own window after a `drop_caches`, six rounds, within-batch spreads
**0.28-2.36%**.

**On gcc 14.2**, which is what `make` gives on this board and on current
Debian:

| model | prefill ms | | decode ms | | score | |
|---|---|---|---|---|---|---|
| minicpm5-1b | 3203.9 → **3085.8** | **−4.15%**, se 0.59, **t = −7.0, 6/6** | 3626.7 → 3589.8 | −0.49%, t = −0.6 | 30.512 → **31.006** | **+1.47%**, t = +2.2 |
| spark-4b | 17265.5 → **16525.5** | **−4.15%**, se 0.13, **t = −30.9, 5/5** | 15153.2 → 15152.3 | +0.01%, t = +0.1 | 6.8748 → **6.9497** | **+1.06%**, t = +9.7 |

**On gcc 12.4 and 13.3: nothing changes**, by construction — the gate leaves
them on `PN_PANEL_COL` and the object file is byte-identical to the one this
tree built before. That is checked rather than assumed: `objdump` of
`kernels.o` built by gcc 12.4 from this commit and from `main` at `dc92734`
differ in no instruction.

The reason for the gate is the fourth build in each window. The asm block was
measured on gcc 12.4 as well, and **it costs gcc 12 a little**:

| model | gcc 12.4, asm block vs not | prefill | decode | score |
|---|---|---|---|---|
| minicpm5-1b | 2962.1 → 3018.1 ms | **+1.82%**, t = +3.4, 0/6 | −0.40%, t = −0.7 | −0.13%, t = −0.3 |
| spark-4b | 16024.8 → 16319.5 ms | **+2.18%**, t = +6.9, 0/5 | −0.16%, t = −0.5 | −0.41%, t = −1.7 |

gcc 12 already schedules the block round robin, so the asm gives it nothing
and takes away the freedom to issue four of the eight activation loads inside
the block. Small, real, and avoidable by asking for the asm only where it
helps.

**clang wants it even less, and that is the surprise.** clang 19.1 emits the
same defect as gcc 14 — chains in runs of four, longest run 4 — so the asm
looked like an obvious win for it, and the asm assembles under clang without
a change. It is **slower**: `clbase` (the tree's existing code) against
`clasm` (the asm block), six pairs in one window on minicpm5-1b, 100.00%
resident:

| | prefill ms | decode ms | score |
|---|---|---|---|
| clang 19.1, `PN_PANEL_COL` | **3182.7** | 3588.8 | **30.893** |
| clang 19.1, asm block | 3295.2 | 3610.3 | 30.506 |
| | **+3.32%**, se 0.39, **t = +8.6, 0/6** | +0.64%, t = +1.2 | **−1.28%**, t = −3.8 |

Whatever clang is doing with the rest of the block, the chain order is not its
problem, and the emitted schedule predicted the opposite of the result. That
is the third time in this section that a static reading of the assembly points
the wrong way, and the reason the gate names gcc 14 and not "every compiler
whose loop looks like this". clang keeps `PN_PANEL_COL`.

(clang's own prefill sits at 3182.7 ms against gcc 12.4's 2962.1 and gcc
14.2's 3203.9 in the adjacent window, so **clang is about 7% behind gcc 12
here too** and this section has no fix for it.)

The whole picture against a gcc 12.4 baseline, which is the number the fleet
question turns on:

| build | minicpm5-1b score | spark-4b score |
|---|---|---|
| gcc 12.4 (this commit, gate off) | — | — |
| gcc 14.2, before | **−1.68%** (t = −4.5) | **−1.14%** (t = −6.4) |
| **gcc 14.2, after** | **−0.24%** (t = −0.4) | **−0.10%** (t = −0.6) |

**A gcc 14.2 build now scores what a gcc 12.4 build scores**, on both models,
with the difference inside its own standard error. Prefill is still 3.4-4.1%
behind and that is the part that is not finished.

## 9. Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| G1 | Reproduce the accident's −7.9% before explaining anything | **yes.** MiniCPM5-1B, nine pairs in one window, prefill **−8.62%** (se 0.66, **t = −13.0, 9/9**), decode +0.51% (t = +0.8), score **+1.91%**. Spark-X2.5-4B in its own window agrees. The accident's direction and size are both right | **the section's premise stands** |
| G2 | It is the instruction count — LTO, inlining, something emitting more work | **no, and backwards.** gcc 14 retires **1.4% fewer** instructions and takes **8.1% more cycles**; IPC 2.44 → 2.22. Backend-stalled cycles +30.3%, which is +2.93 G against a +2.29 G cycle difference | ruled out |
| G3 | Localise it: `perf record` both prefills | **`mm_worker` is 100% of it.** +2.30 G cycles there against +2.29 G in the whole run; attention, swiglu and the quantiser are flat or slightly favour gcc 14. `perf annotate` puts **87% of the difference in the panel's inner block loop** | — |
| G4 | The panel block's instruction *mix* differs | **no.** 81 instructions against 80, same 32 SDOTs, same 22 load instructions, same 4 `MOVI`/`MOV`, 4 `FMUL`, 4 `SCVTF`, 8 `FMLA`. gcc 14 pairs one more load into an `LDP`. Nothing in the mix is worth 11% | ruled out |
| G5 | It is the **order**: gcc 12/13 interleave the four SDOT chains one instruction at a time, gcc 14 runs them in fours with each column's float epilogue beside it and one accumulator register serving two chains | **yes, and `tests/isabench` prices it with no compiler in the way.** The same eighty instructions round robin instead of column at a time: **17.17 against 15.43 MAC/cycle, +11.3%**, three runs inside 0.5%. This file's own chain sweep already says why — one dependent SDOT chain issues at 1/cycle, two independent chains at 2/cycle | **this is the section's result** |
| G6 | Rewrite the panel macros so the source says what gcc 12 emits | **no, and it cannot work.** Column at a time, dot-then-epilogue and round robin all compile to a **byte-identical** inner loop on each compiler (md5 of the block: `658426f95f8f` x3 on gcc 12, `598ed4f22249` x3 on gcc 14). The scheduler re-derives the order from the dataflow graph. **This was the first thing the brief asked for and it is dead** | rejected, with a checksum |
| G7 | A flag recovers it | **no.** ~60 flags screened on the emitted loop: every `-fsched-*`, every `-fira-*`, the tree-optimiser list, `-O2`, `-funroll-loops`, every `-mtune=`, `-march=` instead of `-mcpu=`. Only `-fno-tree-slp-vectorize` changes the loop, and it buys **+0.53% of prefill (t = +0.76, 3/6)** — nothing. A better-looking schedule that is not faster | rejected |
| G8 | Which release? | **gcc 13 → 14.** `gcc-13` 13.3.0 emits gcc 12's loop and benches as gcc 12 does: prefill −7.97% against 14.2, t = −11.7, 6/6. 12.4 and 13.3 are indistinguishable from each other | — |
| G9 | Write the order down: the 32 SDOTs as one asm statement, loads and epilogue left to the compiler | **yes, and it is the fix.** gcc 14.2 emits the interleaved loop again | **kept** |
| G10 | Does the q8_0 panel need it too? | **no.** gcc 14 already emits `panel_gemm_q8` round robin, four accumulators, longest run 1. The q4_1 block is the one it gets wrong, and the difference between them is the q4_1 epilogue's second `FMLA` and its scalar load — two more instructions per column between one chain and the next | not changed |
| G13 | clang has the same defect in its emitted loop (runs of four, longest run 4), so give it the asm too | **no, and the disassembly predicted the wrong sign.** `clang` 19.1.7 installed on the board, the asm assembles under it unchanged, and it is **3.32% of prefill slower** with it (t = +8.6, **0/6**), score −1.28%. Measured rather than assumed, which is the only reason the gate is right | **rejected on measurement** |
| G11 | Pin or prefer `gcc-12` in the Makefile | **no** — see below. With G9 in, what is left between the compilers is 0.24% of score with t = −0.44 | rejected |
| G12 | Warn at build time on a compiler known to be slower | **no** — see below. After G9 there is nothing to warn about, and a mechanical check on the emitted schedule would have passed the `-fno-tree-slp-vectorize` build, which was slow | rejected |

## 10. What the tree should do, and what it should not

The brief offered four options. The recommendation is **one source change and
no Makefile change at all**, and the evidence for each rejection is above.

- **Take the asm block (G9).** It is worth **+4.1% of prefill on gcc 14.2** and
  costs **1.8% of prefill on gcc 12.4**, which on the objective is **−0.24%**
  and **−0.13%** of score against a gcc 12.4 baseline — both inside their own
  standard error. So it hands gcc 14 back the 1.7% of score the compiler was
  taking and charges gcc 12 and 13 nothing that this instrument can see. It is
  bit-exact (section 11), it is 40 lines including its comment, and it leaves
  the loads, the addressing and the epilogue where they were.
- **Do not pin or prefer `gcc-12` in the Makefile.** With the asm block in,
  what is left between the two compilers is 0.24% of score at t = −0.44.
  `CC ?= gcc` respecting what the user has is worth more than a quarter of a
  percent, gcc 12.4 is two releases behind on warnings and fixes, and a
  Makefile that silently reaches for an older compiler is a surprise that
  outlives the compiler release that justified it. Someone who cares about
  prefill specifically is still 4.1% better off with `make CC=gcc-13`, and
  that sentence is the whole of what needs saying.
- **Do not warn at build time.** There is nothing left to warn about at the
  score level, and the two mechanical checks that could carry a warning both
  rot: a `-mcpu`/version test would be a statement about a compiler release
  rather than about the program, and a check on the emitted schedule —
  "no run of same-chain SDOTs longer than one" — **would have passed the
  `-fno-tree-slp-vectorize` build**, which has that property and is slow. That
  is `nm -S`'s failure mode exactly, and this file has now been bitten by it
  twice. The right place for this is the comment on the macro and this
  section.
- **`make check-c` passes on gcc 12.4, 13.3, 14.2 and clang 19.1.7 on the
  board, and on gcc 15.2 on the dev host** (avx2 backend). The gate is
  measured on all four, and the binaries it produces are **byte-identical to
  the binaries that were benched**: `make CC=gcc-12` gives `bb0c3df89172`,
  `CC=gcc-13` `ea808fd88398`, `CC=gcc-14` `8ec276d42a1a`, `CC=clang`
  `8d4fdd445b8b`, which are the four builds in the tables above. There is no
  configuration in this section that was reasoned about rather than run.

## 11. Quality

- **`tests/kcheck` passes with 0 failures on every build in this section** —
  gcc 12.4, 13.3, 14.2, the two `-fno-tree-slp-vectorize` builds and the two
  asm-block builds — against `models/minicpm5-1b.pnf` on the board.
- **No float moves.** `pinfer logits --ids <70 ids> --all` gives **one md5 per
  model per path** over all of them: minicpm5-1b `453c10f5a615` (int8) and
  `e5849010687a` (`PN_NO_I8`), spark-4b `caf32293fc64` and `7e075dc44f64`.
  Eighteen runs, four distinct digests, exactly as many as there are
  (model, path) pairs. This is not an assumption worth skipping: the tree
  builds with `-ffp-contract=fast`, and the asm block moves the SDOTs out of
  the compiler's reach while leaving the `FMUL`/`FMLA` epilogue inside it.
  Integer addition is exact and the block computes the same four int32 sums in
  the same order per chain, so the epilogue is handed identical inputs — and
  the digests are the proof rather than the assertion.
- No perplexity gate applies and none was run: nothing here alters arithmetic.
- `make check-inline` passes on all three compilers; the inline budget is
  untouched.

## 12. The fleet has not been building the same program, and which claims that touches

`pi5c` and the 8 GB board run gcc 12; `syl-demo` runs gcc 14.2. Everything in
this section says that is an **8% difference in prefill and nothing at all in
decode**, so the annotation needed is narrow and specific rather than general.

**Unaffected, and worth saying first:** every *within-board* before/after
delta in this file. Both builds of a pair were built by the same compiler on
the same board, so a percentage in a "Before and after" table is what it says
it is. That is most of the file.

**Affected:**

1. **"Is the prefill panel at its instruction bound?" (the panel section) is
   the one with real consequences.** It concluded that the panel is at
   **98.7% / 98.4% of its own instruction-issue bound**, that "there is no
   stall to find, no prefetch to add, no scheduling to fix", and that "every
   remaining percent is an instruction that has to stop being issued". The
   first clause is still true and the rest is not. The bound it measured —
   `P_BLOCK`, column at a time — **is gcc 14's order**, and the same eighty
   instructions in gcc 12's order issue **11.3% faster**. So: the engine is at
   ~98% of *whatever order its compiler chose*, the order was a free variable
   nobody had varied, and there was 11% of the panel sitting in it. Its h7
   ("gcc pairs the eight weight loads into `LDP`... not actionable") and its
   "what is left" list should both carry the note. `tests/isabench` now has
   `PANEL q4_1 rr` and the two numbers side by side.
2. **Absolute prefill numbers taken on `pi5c` are gcc 12.2 numbers** and run
   about 8% faster than the same tree on `syl-demo` would: "Granite 4.2-3B on
   a Pi 5", "Attention on Granite 4.2-3B" and "Attention on Spark-X2.5 4B:
   h4b". Same for "Qwen3.5-4B: a vector SiLU and an fp16 delta state", which
   is the 8 GB board and also gcc 12. Their internal deltas stand; their
   prefill tok/s do not transfer to a syl-demo section's.
3. **The `-finline-limit` section's pi5c-vs-syl-demo row** (`+1.85%` on pi5c
   against `+0.89%` here) already flagged the compiler difference and ruled it
   out as the *flag's* explanation. Nothing here changes that: the flag is
   small on both compilers. Its open item i6 — "then it is the board" — is
   still open and this section does not touch it.
4. **The decode ceilings and every "% of ceiling" claim are not affected.**
   Decode moved in no window here: t = +0.8, +0.9, +0.8 and +1.1 on four
   windows across two models. The one reading anywhere that is not noise is
   spark-4b's decode being **0.4-0.8% slower** on gcc 12, which is against
   gcc 12 and is inside a percent.

After this section's fix lands, the fleet's prefill difference is 4.1% rather
than 8.6%, and its score difference is inside noise — but **the boards still
do not run the same program** and a cross-board prefill number still needs the
compiler written next to it.

## 13. What I believe and could not prove

- **That the mechanism is SDOT chain issue and not something else about the
  order.** What is measured is that the two orders of the same eighty
  instructions differ by 11.3% in isolation and that the fast one has all four
  chains interleaved while the slow one runs them in fours. The chain sweep in
  the panel section (one chain 1.001 cyc/ins, two chains 0.501) says a run of
  four costs four cycles where two would do, and the arithmetic of that —
  about sixteen SDOTs per block issuing at half rate, +8 cycles on a ~35-cycle
  block — is the right size for the effect. But an order is many things at
  once, and I did not sweep run length between 1 and 4 to show the cost is
  monotone in it. **An inference with the right size and sign, not a
  measurement.**
- **That the remaining 4.1% of prefill on gcc 14 is the loads.** *(Answered,
  and this guess was wrong — see "The panel table re-based" below. On the
  kernel's real instruction mix the load placement is worth +1.8% of the
  block, not the +4.8% the pre-h2 block says, and an eight-statement asm that
  captures part of it cannot be resolved from zero end to end. Where the rest
  of the 4.1% is, is still unknown.)* With the asm
  block in, gcc 14's loop is still not gcc 12's: the asm forces all eight
  activation vectors to be materialised before the block, where gcc 12 issues
  four of them inside it, and gcc 14 pairs one more load into an `LDP`. Both
  cost issue slots in the wrong place. I did not build the isabench variant
  that would price it, and until somebody does, "the loads" is a guess with a
  plausible shape. It is the obvious next thing and it is worth about 4% of
  prefill on every gcc-14 host.
- **That gcc 15 and 16 behave like 14.** Not tested — the board's Debian has
  12, 13 and 14 and nothing newer, and a many-core dev host is not a valid
  instrument for this. If a later gcc fixes the scheduler, the asm block
  becomes a no-op rather than a regression: it emits the order the fixed
  compiler would emit anyway.
- **That there is nothing in the panel for clang.** clang 19.1.7 builds this
  tree, passes `kcheck`, and its prefill is about 7% behind gcc 12.4's on the
  same board — so it very probably *has* the same 8% sitting somewhere. Its
  loop even has the same visible defect. But the asm block makes it slower,
  and I did not go on to find out why: no `perf` run was done on a clang
  build, and `tests/isabench` was not rebuilt under clang. **The clang result
  here is a negative one and nothing more.** The board's clang is not Apple's,
  either; an M-series is a different core with a different issue width, and
  nothing in this section transfers to it. Someone with one should run
  `tests/isabench` before assuming either way.

- **That `-fno-tree-slp-vectorize`'s failure is the whole answer about flags.**
  ~60 flags were screened by looking at the emitted loop, and only one of them
  changed it — but a flag could in principle change the *schedule* in a way my
  extraction metric does not see. The metric found the loop by "the innermost
  loop with 32 `SDOT`s and 8 `FMLA`s", which is unambiguous, so I think this
  is safe; but it is a screen, and only the one candidate it produced was
  benched.

---

# q4_k, shipped: the format, four backends, and what the engine says — 2026-09-16

"Is q4_k really slower?" above priced a q4_k weight type with a probe and
recommended the format work. This is the format work, the engine's own number for it, and a
correction: the probe's speed prediction held and its *quality* prediction
did not.

Board: pi5c, Raspberry Pi 5, 4 GB, all-metal case, `performance` governor.
Every window below: caches dropped and both files re-read first, `tests/resident`
100.00% before **and** after, `tests/membw` at this board's signature at both
ends, `throttled=0x0` and `scaling_cur_freq` 2400000 throughout, ABBA
alternation (hazard 11) three quads deep, `--no-warm`, milliseconds and not
tok/s (hazard 6). No swap is configured on this board.

## What a `--type q4_k` file actually contains, because the name is ambiguous

Q4_K_M is a mix and "a q4_k build" means three different things unless it is
written down. `K2-Horizon-0.9B-Q4_K_M.gguf`, 663.5 MB:

| ggml | tensors | MB | which |
|---|---|---|---|
| q4_k | 169 | 482.8 | `token_embd`, every `attn_q`/`attn_k`/`attn_output`, every `ffn_gate`/`ffn_up`, and **14 of 28** `attn_v` and `ffn_down` |
| q6_k | 29 | 180.3 | `output.weight`, and the **other 14** `attn_v` and `ffn_down` |
| f32 | 57 | 0.4 | the norms |

and what `--type q4_k` writes:

    ggml  -> pnf    tensors
    f32   -> f32    57
    q4_k  -> q4_k   169        copied whole, 4.5 bits
    q6_k  -> q8_0   29         unchanged policy: finer than the source, 8.5 bits

So **the Q6_K half keeps going to q8_0** and the output projection with it;
this type changes the Q4_K tensors and nothing else. 718.3 MB against the
`--type q4_1` build's 771.9 and the flat q4_1-from-bf16 build's 719.0.

## Quality: the repack was not throwing anything away, and that matters

The section above guessed that the q4_1 repack's fp16 rounding of `d*sc` and
`-dmin*m` was costing quality and that q4_k would get it back. **It is not and
it does not.** `pinfer ppl --dump-nll` over the same 2048 positions, then
`nllcmp`:

| K2-Horizon-0.9B | ppl | vs f32 | t |
|---|---|---|---|
| f32 | 10.9870 | — | |
| Q4_K_M -> q4_k (new) | 11.2265 | +2.18% | 3.85 |
| Q4_K_M -> q4_1 (the repack) | 11.2158 | +2.08% | 3.70 |
| q4_1 from bf16 (what ships) | 12.3430 | +12.34% | 8.43 |

| paired | difference | t | verdict |
|---|---|---|---|
| q4_k against the q4_1 repack | +0.10% | **0.95** | **indistinguishable** |
| q4_k against q4_1 from bf16 | **-9.05%** | **6.78** | the bf16 build is worse |

`pinfer-tools compare` says the same thing in the weights: mean relative rms
**0.0004**, worst 0.0009, which is 2^-11 — the fp16 mantissa — against a
quantisation step of 1/15 of a sub-block's range. The rounding is real and it
is two orders of magnitude below the thing being rounded.

**So the prize is not quality, it is bytes at constant quality.** Q4_K_M's
9% was already reachable through the existing repack; it cost 7.4% more file
than requantizing ourselves, which is why `models/k2-horizon-0.9b.pnf` is the
bf16 build. q4_k removes the 7.4% and the choice with it. Saying it any other
way overstates it, and the section above did.

## The engine's own clock: q4_k against the q4_1 repack of the same GGUF

The controlled pair — same weights, same Q4_K_M allocation, the only
difference is whether the 169 Q4_K tensors kept their six-bit scales.
`pinfer bench`, ABBA x3, `--no-warm`, milliseconds; both files 100.00%
resident before and after; `membw` 13.85 / 13.20 / 12.88 / 12.47 at the start
and 13.84 / 13.21 / 12.85 / 12.50 at the end; 49.4 C at both ends,
`throttled=0x0`, 2400000 on every reading.

| | decode ms (6 runs) | median | prefill ms (6 runs) | median |
|---|---|---|---|---|
| `--type q4_k`, 718.3 MB | 3585.9 3598.0 3614.7 3640.8 3726.7 3804.1 | **3627.8** | 4063.8 4081.4 4096.4 4103.8 4115.5 4150.7 | **4100.1** |
| `--type q4_1`, 771.9 MB | 3865.5 3872.3 3908.0 3936.0 3943.2 4006.5 | **3922.0** | 3888.4 3893.5 3934.9 3941.4 3942.6 4031.4 | **3938.2** |
| | | **-7.50%** | | **+4.11%** |

By ABBA quad, which is the number hazard 11 says to quote:

| quad | decode q4_k | decode q4_1 | | prefill q4_k | prefill q4_1 | |
|---|---|---|---|---|---|---|
| 1 | 3600.3 | 3939.4 | -8.6% | 4088.9 | 3962.5 | +3.2% |
| 2 | 3765.4 | 3925.6 | -4.1% | 4089.7 | 3915.5 | +4.4% |
| 3 | 3619.4 | 3900.8 | -7.2% | 4127.3 | 3938.2 | +4.8% |
| | | **mean -6.6%, 3/3** | | | **mean +4.1%, 3/3** |

**The byte ledger predicted it.** Decode-step matmul bytes, from
`pinfer info -v`: 427.3 MB of q4_k plus 233.5 MB of q8_0 is **660.8 MB**,
against the repack's 474.8 + 233.5 = **708.3 MB**, so **-6.7%** of the read.
Decode is ~91% matmul, so -6.1% of a token predicted against -6.6% measured.
That is the ledger and the engine agreeing to half a point, which is what the
section above asked for and did not have.

**Prefill pays 4.1%, and it should.** Prefill is compute bound; the panel
packer unpacks sixteen 6-bit fields per super-block where q4_1 loads eight
fp16 pairs, and a byte saving buys nothing in a kernel that is not waiting on
memory. The whole difference is in the pack: `pack_q4k_panel` writes exactly
the panel `pack_q4_panel` writes, so `panel_gemm` is shared, unchanged and
common to both columns of this table.

### The panel packer, and a decode control that prices this instrument

The obvious fix for the prefill 4% is to unpack a super-block's sixteen 6-bit
fields **once per super-block** instead of once per sub-block — the first
`pack_q4k_panel` called `pn_q4k_scale_min` 32 times per super-block per panel
and converted `d` and `dmin` eight times per row. Hoisting it is strictly less
work for the same bytes out. Two binaries, one model file, ABBA x2, same
window (`membw` 13.85/13.34/12.92/12.41 to 13.84/13.39/12.89/12.39, 50.5 to
49.9 C, 100.00% resident at both ends):

| | prefill ms | median | |
|---|---|---|---|
| per sub-block | 4080.0 4061.0 4044.3 4044.2 | 4052.7 | |
| hoisted | 4032.6 4128.7 3988.4 3988.2 | 4010.5 | **-1.0%**, and 1/2 quads |

**It is a wash.** Quad 1 says +0.25% and quad 2 says -1.38%; the pack is not
where prefill's time is, or not enough of it to see. The hoisted version is
kept because it is the same code doing less, not because it measured faster,
and the +4.1% in the table above stands.

What the run is really worth is the **decode column**, which is a control:
both binaries run the identical `dot_q4k_i8` over the identical file, so any
difference is instrument and not code.

| | decode ms | median |
|---|---|---|
| per sub-block | 3797.3 3712.6 3652.8 3620.8 | 3682.7 |
| hoisted | 3619.1 3645.7 3599.3 3693.3 | 3632.4 |
| | | **-1.4% from nothing at all** |

So this board and this schedule manufacture about **1.4% of decode** between
two builds that cannot differ — hazard 11's bias, measured rather than
assumed. The -7.5% above is five times that; the -1.0% here is not.


## Against what actually ships, which is a different question

`models/k2-horizon-0.9b.pnf` is not the repack — it is **q4_1 from bf16**,
719.0 MB, chosen because the repack cost 7.4% more file for its 9% of
quality. So the question a user has is q4_k against *that*, and the answer is
not the same shape as the one above. Same window discipline, ABBA x3
(`membw` 13.84/13.28/12.95/12.44 to 13.85/13.31/12.93/12.39, 49.9 to 49.4 C,
both files 100.00% resident at both ends):

| | decode ms (6) | median | prefill ms (6) | median |
|---|---|---|---|---|
| q4_k, 718.3 MB | 3625.2 3644.7 3669.0 3729.3 3752.0 3772.0 | **3699.2** | 3991.5 4019.2 4048.8 4053.9 4092.8 4094.8 | **4051.4** |
| q4_1 from bf16, 719.0 MB | 3680.8 3683.5 3701.5 3724.5 3753.2 3868.9 | **3713.0** | 3907.8 3928.4 3942.5 3943.0 3956.4 4007.9 | **3942.8** |
| | | **-0.4%** | | **+2.8%** |

| quad | decode | | prefill | |
|---|---|---|---|---|
| 1 | 3740.7 / 3704.0 | +1.0% | 4057.0 / 3925.2 | +3.4% |
| 2 | 3635.0 / 3727.4 | -2.5% | 4042.2 / 3949.7 | +2.3% |
| 3 | 3720.5 / 3774.9 | -1.4% | 4051.4 / 3968.2 | +2.1% |
| | **mean -1.0%, 2/3** | | **mean +2.6%, 3/3** | |

**Decode is a wash and the ledger says it should be.** The two files are the
same size for a reason that is not a coincidence: q4_k's 4.5 bits on 169
tensors buys back exactly what Q4_K_M's Q6_K promotion spends on the other
29. Decode-step matmul: **660.8 MB against 655.4**, +0.8%, and the measured
-1.0% sits inside the 1.4% the window above says this instrument
manufactures between identical builds. Prefill is 2.6% worse, 3/3, which is
outside it.

**So the trade against the shipping build is: the same file size, the same
decode speed, 2.6% of prefill, and 9.05% of perplexity (t 6.78).** That is a
straight win for anything decode-shaped and a judgement call for a
prefill-heavy one, which is not a call this file gets to make — but it is
the first time the choice has not also cost 53 MB.

## The format work, in the order that kept a wrong answer cheap

1. **`PN_Q4_K` in `core/pnf.h`**, `pn_row_bytes` = cols/256 * 144, plus
   `pn_q4k_scale_min` — ggml's `get_scale_min_k4` as one static inline that
   every backend and `tools/pinfer_tools/quant.py` are checked against. 144 =
   16*9, so an array of blocks is 16-byte aligned block by block and every
   quant run starts on a 16-byte boundary: **nothing is repacked, the
   converter copies the tensor.** No unpacked-scale variant can do that — a
   20-byte header pads to 32 and the block is 160 bytes, which is q4_1 again.
   cols must be a multiple of 256; llama.cpp cannot emit a Q4_K tensor whose
   row is not, and `pn_matmul` falls through to the f32 path if one ever
   appears.
2. **`backend/ref` first**, plain C, because it is the definition and
   everything else is checked against it.
3. **`tests/kcheck` before any optimised dot existed** — 8 widths x 7 values
   of T on synthesised rows, and the real-file pass taught to look at q4_k
   tensors (it filtered on `PN_Q8_0 || PN_Q4_1` and would have walked straight
   past every q4_k tensor in the file it was handed).
4. **neon-dp**: `dot_q4k_i8` lifted from `tests/q4kbench`, where it was
   already verified against a float reference, plus `pack_q4k_panel` for
   T > 1. T in 2..8 takes the panel rather than a third six-column kernel;
   correct, and the one shape here that is not measured.
5. **neon and avx2**: the ref loop, verbatim. Correct, not fast, and said so
   in the comment.
6. `pn_k_dequant_row` in all four (the embedding lookup and the f32 fallback
   reach it), `pn_k_act_deinterleave` already answers 0 for anything that is
   not q4_1 — which is the right answer, because ggml's nibbles are in true k
   order where pinfer's q4_1 byte holds 2k and 2k+1.
7. Converter: `gguf_pick` keeps Q4_K when `--type q4_k`, `repack` returns the
   bytes unchanged, `values_preserved` says so, and three separate places
   refuse cleanly rather than producing a wrong file — a non-GGUF source, a
   GGUF with no Q4_K in it, and any forced `--lmhead q4_k`.
   `quant.dequantize_rows` learned the type too, which is what `compare` and
   `export_hf` go through.

**Deliberately not done: a bf16 -> Q4_K quantiser.** What makes Q4_K worth
having is llama.cpp's iterative per-sub-block scale search, not the block
layout, and the table above is the evidence for that reading: the layout is
worth 0.10% of nll and the search is worth 9%. `--type q4_k` is a passthrough
and the three refusals say so to the user's face.

### Hazard 10 again, from the other end: killing the ssh does not kill the batch

Recorded because it cost this session a window and the file's existing
hazard 10 does not quite cover it. A batch was started as
`ssh board '/tmp/win.sh ...'`; the local end was stopped, which killed the
ssh and nothing else. The remote `win.sh` kept running and kept spawning
`pinfer bench`, and a second batch was started on top of it — hazard 10's
two-concurrent-batches failure, reached by a different door. What gave it
away was `membw` reading **11.48 / 11.48 / 10.51 / 10.84** where this board's
signature is 13.84 / 13.33 / 12.83 / 12.41, on a board that `ps | grep` had
just been asked about and answered "idle" (the grep landed in one of the
script's twelve-second sleeps).

Three things that would have caught it, in order of cheapness: run the batch
**detached on the board** (`nohup ... &`) and poll its log, so there is no
ssh to kill; kill it by name on the board (`pkill -f '[w]in.sh'`) and check
`ps` twice, not once, because a one-shot `ps` samples the sleep as often as
the run; and **gate the batch on the board itself** — every window below
waits for `pgrep -x pinfer` to be empty *and* `/proc/loadavg` under 0.6
before it drops caches, which is what makes a contaminated window impossible
rather than merely detectable.

## Hypotheses tried

| | | |
|---|---|---|
| h1 | the probe's per-weight -11% carries to the engine | **held** — the probe compared equal weights; a whole decode step also reads 233.5 MB of q8_0 that does not change, so the ledger says -6.7% of the read and the clock says -6.6% of the token. Agreeing to half a point is the strongest thing here |
| h2 | q4_k is a quality win over the q4_1 repack | **refuted** — +0.10%, t 0.95, indistinguishable. It is a *byte* win at constant quality |
| h3 | the six-bit unpack is free in prefill too | **refuted** — prefill is compute bound and pays 4.1% for it, 3/3 quads |
| h4 | Q4_K_M is "the 4-bit build" | **refuted by the census** — 169 of 198 matrices, 482.8 of 663.5 MB; the other 180.3 MB is Q6_K and still goes to q8_0 |

## What is left, for whoever is next

- **Prefill's 4%**, and the obvious fix is already spent. `pack_q4k_panel`
  writes exactly the panel `pack_q4_panel` writes, so `panel_gemm` is shared
  and the whole difference is in the pack — but hoisting the scale unpack out
  of the sub-block loop measured as a wash, so the 4% is not (only) the
  unpack. What has not been tried: the bias trick `tests/isabench` prices, in
  place of the four `UCVTF`s; and an `isabench` block for the two packers, to
  find out where the 4% is before spending another batch on it. That is the
  order this file's own rule asks for and this session did it backwards.
- **T in 2..8** takes the panel rather than a `dot_q4k_multi`. Correct,
  unmeasured, and the q4_1 table above `gemm_small` says the panel is 15-20%
  worse there.
- **neon and avx2 are the ref loop.** A q4_k file runs everywhere and is
  slow on two of the four backends. avx2 in particular has the registers for
  the same eight-accumulator shape.
- **q6_k.** The same table cell that was wrong about q4_k gives q6_k 26.25
  bytes per 32, and that one is *right*. But it is 6.5625 bits against
  q8_0's 8.5, which on this model is 180.3 MB of source becoming 233.5, and
  nothing in this session touched it. The 29 Q6_K tensors are 35% of the
  decode read.
- **One board, one model.** Everything here is pi5c and K2-Horizon-0.9B.
  MiniCPM5-1B and Qwen3.5 have Q4_K_M GGUFs in `pinfer-models/dl` and none
  of them has been converted with `--type q4_k`.

---

# The panel table re-based: what every row sits on, and what is left — 2026-09-16

Board: syl-demo, Raspberry Pi 5, 4 GB, 4x Cortex-A76 @ 2.4 GHz, 16 KB pages,
`performance` governor, desktop session stopped. Tree: `main` at `1fba84c`,
worktree `climb/loads`. `tests/isabench` built by gcc 12.4 for every number
below; it pins itself to cpu0 and voids its own run if `scaling_cur_freq`
moves between its first and last test, and it never did.

Health, every batch: `throttled=0x0` on all readings, idle 46.1-52.1 C, peak
**57.6 C** in the one engine window, `scaling_cur_freq` 2400000 throughout,
`tests/resident` 100.00% and `Swap used 0` for that window, `tests/membw`
13.84-13.85 / 13.22-13.39 GB/s at its head. `tests/kcheck` passes with 0
failures on gcc 12.4, 13.3, 14.2 and clang 19.1, and all four still build
`./pinfer` to the byte-identical binaries the section above benched.

This section was sent to find the other half of the gcc 14 gap. It found
instead that **two different blocks in this file have been called "the panel"**,
and that the table in "Is the prefill panel at its instruction bound?" and the
table in "gcc 12.4 against gcc 14.2" are not on the same footing. Sorting that
out is the section, and it changes the answer to the loads question on the way
past.

## The discrepancy is a base, not drift

First the reassuring half: **every row of the panel section's table reproduces
today**, on the same board a day later, three passes each, inside 0.7%:

| row as recorded | recorded | today |
|---|---|---|
| raw `SDOT`, nothing else | 32.00 | 31.98 |
| the 32 SDOTs + weight loads only | 23.67 | **23.67** |
| exactly what gcc emitted, before that section | 13.92 | **13.95** |
| exactly what gcc emits now | 14.63 | **14.63** |
| by hand: separate LDRs and a fresh `MOVI` seed (h3) | 15.86 | **15.89** |
| + the activation scales transposed (h5) | 16.32 | 16.21 |
| + the activation loads deleted too | 16.54 | **16.54** |
| q8_0 block, before / after | 16.88 / 17.63 | 16.91 / 17.64 |

Nothing is stale and no row gets struck. What is wrong is that the section
above quoted **`PANEL q4_1 blk` = 15.43 and `PANEL q4_1 rr` = 17.17** as though
they belonged in that table, and they do not. `P_BLOCK` is built on `P_LOADW`,
which loads the four-row scale and min as two `LDR d` and converts each with an
`FCVTL` — the mix the pack emitted **before** h2 landed. The shipped
`PN_PANEL_LOADW` has loaded them as two `LDR q` with no convert since then. So
`blk` and `rr` carry two converts the kernel has not had for a day, and on this
core a convert holds a pipe for two cycles and is worth four SDOT slots.

That is not a small bookkeeping point. It changes numbers this file has
published, in both directions, and section 5 below is the list.

## The shipped block, and the whole ladder above it

Re-asked on `P_LOADW32` — the mix that is really in `./pinfer` — and with the
four columns reading **four different addresses** rather than one, because the
real panel walks four rows and the load unit sees three cache lines where the
old tests gave it one. Three passes, every number inside 0.5%:

| block | instructions | MAC/cycle | |
|---|---|---|---|
| **what gcc 14.2 emits**: `LDP`-paired weights, `MOV` seed, column at a time | 74 | **14.69** | the baseline the tree started from |
| + a fresh `MOVI` seed instead of `MOV` | 74 | 15.62 | **+6.3%** |
| + separate `LDR`s instead of `LDP` (this is h3, whole) | 78 | 15.92 | +1.9% |
| **the shipped `PN_PANEL_SDOT4` build**: `MOVI` seed, round robin, weights still `LDP` | 74 | **17.65** | **+20.1% over gcc** |
| + separate `LDR`s for the weights | 78 | 18.13 | +2.7% |
| + every load spread through the SDOTs | 78 | 18.46 | +1.8% |
| + the activation scales transposed (this is h5) | 72 | **18.78** | +1.8% |

Read down the middle and the shipped asm's +20.1% decomposes cleanly into two
things it took at once:

- **the `MOVI` seed, +6.3%** — which is *half of h3*. h3 was recorded as one
  item, "separate LDRs and a fresh MOVI seed", and the two halves are not worth
  the same: the seed is +6.3% and the load form is +1.9%.
- **the chain order, +13.0%** — `LDP`+`MOVI` column at a time reads 15.62 and
  `LDP`+`MOVI` round robin reads 17.65, same instructions, same load form.

1.063 x 1.130 = 1.201 against the 1.201 measured from 14.69 to 17.65, so the
decomposition closes exactly. (The `MOVI` and `LDP` rows are taken from the
one-address tests, which is legitimate here and only here: column at a time is
insensitive to it — `blk` reads 15.42 at one address and 15.41 at four, and
`h3 col` 15.89 against 15.92. It is the **hoisted** forms that care, and every
one of those is measured at four addresses.)

**And the order number the section above published was too small, not too
large.** On the fp16 base it read +11.3%; on the base the kernel actually has
it is **+13.0%**. The two FCVTLs were masking part of it.

## So h3 and h5 are alive, and here is what they are worth

h3 was parked because "gcc will not emit this" and h5 because it was not
implemented. Neither is superseded by round robin — they compose with it:

- **h3's `MOVI` half is already taken**, by `PN_PANEL_SDOT4`, which emits
  `movi` seeds. Nobody noticed, because the asm was written to fix the order.
- **h3's separate-`LDR` half is not taken and is worth +2.7%** of the block on
  top of round robin. It needs the asm to do its own weight loads.
- **h5 is not taken and is worth +1.8%** on top of round robin with the loads
  spread — less than the +2.9% it was recorded at, because round robin has
  already absorbed some of what it was going to buy.

**Total left in the block: 17.65 -> 18.78, +6.4%.**

## What +6.4% of the block is worth in the engine, which is the part that matters

Not 6.4% of anything. This board has a measured exchange rate now and it is
poor. `PN_PANEL_SDOT4` moved the block **+20.1%** and moved prefill **+4.15%**
on two models. `perf` this session puts the panel's inner loop at 63% of
prefill, so a +20.1% block predicts +10.5% of prefill and delivered +4.15% —
**the block over-predicts by about 2.5x**, which is the same direction and
roughly the same size as the "`gemvbench` overstated a panel win by three
times" already recorded in this file.

At that exchange rate the **+6.4% of block left is about +1.6% of prefill and
+0.4% of score**, for three separate changes, two of which need the asm block
to swallow the loads and one of which needs the activation quantiser's output
layout changed. **None of it was taken here**, and the reason is the size, not
the difficulty.

## The loads, which is what this section was sent to do

The answer changed when the base did, and that is the whole lesson of it.

On the **fp16** base the ladder said the loads were worth a lot: hoisting all
of them costs 16.87 against 17.68 for spreading them, **+4.8%**. On the
**fp32** base — the kernel's actual mix — the same change is **+1.8%** (18.13
-> 18.46). The two converts were inflating it: a block with a pipe tied up for
four cycles has more to gain from loads issuing early, and the kernel does not
have those converts.

The engine agrees with the smaller number. An eight-statement form of
`PN_PANEL_SDOT4` — the same 32 SDOTs in the same order, split into eight asm
statements of four so the compiler can place the loads between them — puts
**9 of 22 loads inside the SDOT stream** where the single statement puts 0 and
gcc 12 puts 14. Built, `kcheck` clean, `pinfer logits` bit-identical, and
measured against the shipped build in one window on minicpm5-1b, six pairs:

| | prefill ms | decode ms | score |
|---|---|---|---|
| gcc 14.2, shipped single asm | 3110.4 | 3616.6 | 30.886 |
| gcc 14.2, eight asm statements | **3087.6** | 3619.4 | 30.919 |
| | −1.49%, se 1.18, **t = −1.26, 4/6** | +0.40%, t = +0.8 | +0.11% |
| gcc 12.4, for reference | 2980.6 | 3610.6 | 31.263 |

**Not resolved from zero**, in a window whose spreads were 2.6-4.8% — worse
than this board's usual 2-3% and the reason the t is what it is. It is the
right sign and about the size the fp32 block predicts (+1.8% of block x 0.39 =
+0.7% of prefill, against −1.49% measured with an se of 1.18). **Not taken**:
a change that needs a better window to see is not a change this file should
carry on one window's word, and it is worth a third of a percent of score if
it is real.

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| L1 | The panel section's table has drifted and its rows need re-measuring | **no. Every row reproduces inside 0.7%** a day later on the same board. Nothing to strike | — |
| L2 | Then the discrepancy with `blk`/`rr` is real: find it | **found, and it is a base.** `P_BLOCK` and `P_BLOCK_RR` are built on `P_LOADW`, two `LDR d` + `FCVTL`, which is the pre-h2 pack. The shipped kernel loads fp32 scales and converts nothing. The two tables were never comparable | **this is the section's result** |
| L3 | Re-ask order, loads, h3 and h5 on `P_LOADW32` and on four column addresses | the ladder above. gcc's block **14.69**, shipped **17.65**, ceiling as priced **18.78** | **kept (five new tests)** |
| L4 | The order effect published as +11.3% is wrong | **yes, and low.** On the kernel's own mix it is **+13.0%** at equal instruction count and equal load form | record corrected |
| L5 | h3 is superseded by round robin | **no, and half of it was already taken without anyone saying so.** The `MOVI` seed is +6.8% and `PN_PANEL_SDOT4` emits it; the separate-`LDR` half is +2.7% and is still on the table | h3 re-priced, split in two |
| L6 | h5 is superseded by round robin | **no.** +1.8% composed with round robin and spread loads, against the +2.9% it was recorded at alone | h5 re-priced |
| L7 | The loads are the other half of the gcc 14 gap | **no, on the base that counts.** +4.8% on the fp16 block and **+1.8%** on the fp32 one; the converts were inflating it | rejected |
| L8 | Eight asm statements instead of one, so the compiler places the loads | **builds, bit-exact, 9 of 22 loads land inside, and it does not resolve from zero end to end**: −1.49% of prefill, se 1.18, t = −1.26, 4/6 | **not taken** |
| L9 | Take the +6.4% that is left | **not attempted, and priced instead.** At this board's measured block-to-prefill exchange rate (~0.39, from the one change that has been measured both ways) it is about +1.6% of prefill and +0.4% of score, for three changes, two of which need the asm to take over the loads | priced, not taken |

## Marks on earlier rows

Written into the two sections concerned rather than left here:

1. **"Is the prefill panel at its instruction bound?"** — its table gets a note
   naming the base every row sits on (`P_LOADW` fp16 for the "before" row,
   `P_LOADW32` for the rest, one activation address for all of them), and the
   h3 and h5 rows get their re-prices and the note that "gcc will not emit
   this" stopped being a wall when `PN_PANEL_SDOT4` went in.
2. **"gcc 12.4 against gcc 14.2"** — its `PANEL q4_1 blk` / `PANEL q4_1 rr`
   pair and the **+11.3%** it draws from them get the note that they are on the
   pre-h2 fp16 base, with the +13.0% that replaces it. The same two numbers are
   quoted in `backend/neon-dp/kernels.c`'s header and are corrected there.
3. That section's open item "**the remaining 4.1% of prefill on gcc 14 is the
   loads**" gets marked **answered and wrong**: the loads are +1.8% of the
   block, the engine cannot resolve the change that captures part of them, and
   where the rest of the 4.1% is remains unknown.

## What I believe and could not prove

- **That the exchange rate is ~0.39 and not something else.** It rests on one
  change measured both ways — `PN_PANEL_SDOT4`, +20.1% of block against +4.15%
  of prefill — and on `perf`'s 63% for the panel loop's share. Two points would
  make it a rate; one makes it an observation with the right order of
  magnitude. Everything in section 4 that converts block percent to prefill
  percent inherits that, and I have written the block percent next to it every
  time so a better rate can be applied later.
- **That the 2.5x over-prediction is the loop and the memory system rather
  than the block being wrong.** The synthetic has no outer loop, no pack
  between panels, no thread barrier and an L1-resident 512-byte buffer; the
  engine has all four. Which of them eats the difference is not measured here
  and this file has wanted to know for two sections now.
- **Where the rest of gcc 14's remaining 4.1% of prefill is.** Not the loads.
  `perf` says 63% of what is left is still inside the panel loop, and the
  block says the shipped order is within 6.4% of everything I know how to ask
  for. Those two do not add up, and the honest statement is that the block and
  the engine disagree about this loop by more than the effects being chased.
  **That disagreement is now the most interesting thing in this file**, and it
  is bigger than any of the three prizes above.

---

# q6_k: the cell was right and the rejection still was not — 2026-09-16

The q4_k section found q6_k's byte count intact — 210/256·32 = 26.25 is real —
and left it there. But the cell being right does not make the rejection right:
the old model compared a per-32 memory term against a per-32 arithmetic term
**one reader at a time**, and decode runs two. That reframing is the whole of
what turned q4_k around, and nothing had applied it to q6_k.

Board: pi5c, the usual discipline — caches dropped, both files 100.00%
resident before and after, `membw` at signature at both ends, `throttled=0x0`
and 2400000 on every reading, ABBA quads, milliseconds.

## The five-minute calculation, which did not settle it

Counting the kernel before writing it, per 256-weight super-block: 32 loads,
142 ALU of which 9 are converts (76 of the 142 are the unpack — four ql
extracts, seven qh extracts, four ORs and four SUBs per 64 weights). At four
SDOT slots per convert,

    cycles ~ (ALU - conv + 4*conv)/2 + overhead = (133 + 36)/2 + 7 = 91.5

which the same formula puts at 40.5 for q4_1 and 53.4 for q4_k, both of which
measured exactly that. So **4.77 ns per 32 weights of issue** against a
two-reader budget of 2 x 1.97 = **3.94 ns** — outside by 21%, where q4_k
landed on its budget at 2.78 against 2.70.

Outside the budget is not the same as losing, because what q6_k replaces is
q8_0 at 34 bytes, which has issue to spare:

    wall per 32 weights = max(bytes/BW(R), issue/R)
    q8_0 @2  max(2.55, 0.76) = 2.55   memory bound
    q6_k @2  max(1.97, 2.39) = 2.39   ARITHMETIC bound   -6%
    q6_k @3  max(2.04, 1.59) = 2.04   memory bound      -20%

Not hopeless, not a slam dunk, and +/-20% on the estimate. So: probe it.

## `tests/q4kbench` grew a second family, and the model was right to 1%

The probe from the q4_k section takes `[family]` now: `q6` synthesises
`block_q6_K` and its exact q8_0 repack — the two 16-weight scales of a
32-block collapsed into one, which is what the converter does today — and
runs both kernels over the same weights. ns per thousand weights, cols 2048,
best of five, run twice:

| readers | q8_0 | q6_k | q6_k, scale widen deleted | q6_k loads only | vs q8_0 |
|---|---|---|---|---|---|
| 1 | 78.5 | 143.6 | 126.8 | 61.3 | **+83%** |
| **2** | **79.9** | **73.6** | 64.7 | 61.5 | **-7.9%** |
| 3 | 82.9 | **64.2** | 64.6 | 64.7 | **-22.5%** |
| 4 | 86.9 | 67.0 | 66.6 | 66.9 | -22.9% |

Predicted 73.1 / 63.9 / 79.5; measured 73.6 / 64.2 / 79.9. **The hand count
was right to under 1%** — which is worth recording because it means the
budget arithmetic at the top of this section is a real instrument and not a
rationalisation.

The diagnosis is in the last three columns. At two readers q6_k is
**arithmetic bound**: full 73.6, unpack-only 64.7, loads-only 61.5, all
different. At three and four they collapse into each other — memory bound,
and 64.2 against 61.5 of loads is the byte ratio 26.25/34 = -22.8% almost
exactly. q8_0 is memory bound everywhere (full 79.9 against loads 79.5).

Also measured rather than assumed: **210 is not a multiple of 16**, so unlike
q4_k these blocks are only 2-byte aligned. It costs nothing — `q6_k loads`
holds 13.22-13.32 GB/s at cols 1536, 2048 and 5120 against this board's
13.37 two-reader membw — so the passthrough layout stands.

## The format work, and the one place it stops

Same ladder as q4_k: `PN_Q6_K` in `core/pnf.h` with `pn_q6k_quant` as the one
scalar definition every backend and `quant.py` agree with; ref; kcheck on ref
(8 widths x 7 T, plus the real-file pass); neon-dp; neon and avx2 as the ref
loop. `--type` is now a ladder of how much of a GGUF's own quantization the
file carries: `q4_1` repacks both K-quants down, `q4_k` keeps Q4_K whole,
`q6_k` keeps Q6_K as well. Both are passthroughs and refuse cleanly; there is
still no quantiser.

**q6_k does not go through the prefill panel, on purpose.** The panel carries
one scale per 32 weights per row and q6_k has two, so it would need a second
accumulator and a second epilogue inside `PN_PANEL_COL` — which is
hand-scheduled asm, gated per compiler, and priced at 17.17 against 15.43
MAC/cycle for that exact instruction order. Changing it for one weight type
means re-pricing it on four compilers, which is a whole climb of its own. So
T > 1 unpacks the row **once** into int8 lanes plus its sixteen scales and
runs every column of the chunk against that — the expensive part off the
per-column loop, the panel untouched. What it gives up is the panel's
four-row by-element amortisation, and the prefill column below is the bill.

## Quality: the most faithful build yet, and for once it is not a tie

Q4_K -> q4_k was a tie because the fp16 rounding it removes is 2^-11 against
a quantisation step of 1/15. Q6_K -> q8_0 is a different rounding: **two
16-weight scales collapse into one 32-weight scale** and the integers are
re-derived. q8_0 is finer (255 levels against 63), which is why this was
always thought free — but the collapse is not.

| K2-Horizon-0.9B, all from the same GGUF | file | ppl | vs f32 |
|---|---|---|---|
| f32 | 4315 MB | 10.9870 | — |
| `--type q4_1` | 771.9 MB | 11.2158 | +2.08% |
| `--type q4_k` | 718.3 MB | 11.2265 | +2.18% |
| **`--type q6_k`** | **665.1 MB** | **11.2032** | **+1.97%** |

paired against the q4_k build: **-0.21%, t 1.78** — the right sign, still
inside the noise, and the first of the three that is not a tie in the wrong
direction. The headline is not the 0.21%: it is that **665.1 MB is 663.5 MB
of tensors, which is the GGUF's own tensor bytes to the byte.** The converter
now prints *100.0% of the weight bytes carry the source's own quantization*.

## The combined ledger, which is not the sum of two measurements

A decode step of the q4_k build is 759.7 M weights of q4_k and 219.8 M of
q8_0 (lm_head, and half of `attn_v` and `ffn_down`). Putting the probe's
per-type numbers against those counts:

| | q4_k part | q6_k/q8_0 part | matmul total | |
|---|---|---|---|---|
| q4_k + q8_0, 2 readers (today) | 759.7k x 43.1 = 32.74 ms | 219.8k x 79.9 = 17.56 | **50.30 ms** | |
| q4_k + q6_k, 2 readers | 32.74 | 219.8k x 73.6 = 16.18 | **48.92 ms** | **-2.7%** |
| q4_k + q6_k, 3 readers | 759.7k x 46.2 = 35.10 | 219.8k x 64.2 = 14.11 | **49.21 ms** | -2.2% |
| q4_k @2 + q6_k @3 | 32.74 | 14.11 | **46.85 ms** | **-6.9%** |

**Three readers for the whole file buys nothing**: q6_k's -22.5% on 22% of
the weights is cancelled almost exactly by q4_k's +7.2% on the other 78%.
That is why the ledger is not additive, and it is why `pn_k_gemv_threads`
returning n/2 for everything leaves 4% of a decode step on the floor. The
reader count would have to become **per weight type** — the call site in
`pn_matmul` already knows the type and `pn_pool_run_n` already takes a count
per call. That is a three-line change and it is NOT in this commit, because
it is a separate claim that wants its own window.

## The engine's own clock, and prefill is where it hurt

`--type q6_k` against `--type q4_k`, same GGUF, ABBA x3, both files 100.00%
resident at both ends, `membw` 13.84/13.42/12.92/12.43 to 13.85/13.34/12.95/
12.42, 49.4 to 48.3 C, `throttled=0x0`, 2400000 throughout. Medians of six:

| | decode ms | | prefill ms | |
|---|---|---|---|---|
| `--type q4_k`, 718.3 MB | 3634.2 | | **4021.4** | |
| `--type q6_k`, 665.1 MB, one unpack per row | **3502.6** | **-3.62%** | 4618.2 | **+14.84%** |
| by quad | -2.75 / -4.36 / -4.66% | 3/3 | +16.5 / +14.2 / +13.9% | 3/3 |

Decode came in where the ledger put it: the probe's per-width numbers
(-9.2% at cols 1536, -11.2% at 5120 — these tensors are `lm_head` and `wv` at
1536 and `w2` at 5120) on 22% of the weights predict -3.5% of the matmul, and
the clock says -3.9% of a token. **Prefill cost 15%**, which is the bill for
not being in the panel, and 15% of prefill for 4% of decode is not a trade
worth shipping.

### So q6_k got a panel of its own, and that was the whole 15%

Not by touching the one that exists. `pack_q6k_panel` and `panel_gemm_q6k`
are the same shape over **16-weight units**: four by-element SDOTs against one
activation vector where the 32-weight block does eight against two, so the
SDOTs per weight are identical and the float epilogue is paid twice as often.
`PN_PANEL_COL` and its gated asm are untouched.

Two binaries, one model file, ABBA x3, `membw` 13.85/13.38/12.87/12.53 to
13.84/13.29/12.89/12.44, 49.4 to 48.8 C, 100.00% resident at both ends:

| | prefill ms (6) | median | |
|---|---|---|---|
| one unpack per row | 4571.9 4604.1 4605.7 4609.5 4647.1 4659.8 | 4606.8 | |
| 16-weight panel | 4152.4 4152.4 4152.5 4166.6 4166.9 4173.4 | **4159.6** | **-9.70%** |
| by quad | | -9.13 / -9.86 / -10.62% | **3/3** |

and the decode column is the control — T = 1 never reaches either path, both
binaries run the identical `dot_q6k_i8` — at 3481.6 against 3541.1, **+1.7%
from nothing at all**, which is this window's instrument.


## What ships: `--type q6_k` against `--type q4_k`, panel and all

Same GGUF, ABBA x3, both files 100.00% resident at both ends, `membw`
13.84/13.26/12.82/12.14 to 13.85/13.32/12.96/12.37, 49.9 C at both ends,
`throttled=0x0`, 2400000 throughout. Medians of six:

| | decode ms | | prefill ms | | file |
|---|---|---|---|---|---|
| `--type q4_k` | 3688.1 | | **4047.3** | | 718.3 MB |
| `--type q6_k` | **3553.0** | **-3.66%** | 4148.4 | **+2.50%** | **665.1 MB** |
| by quad | -2.53 / -3.65 / -4.44% | 3/3 | +1.47 / +2.84 / +2.38% | 3/3 | |

So the trade `--type q6_k` offers over `--type q4_k` is **7.4% of the file,
3.7% of a decode token, 0.21% of perplexity in the right direction, and 2.5%
of prefill against it.** Before the panel that prefill column read +14.8%,
which is the difference between a flag worth having and one nobody would use.

The ledger said -2.7% of the matmul at two readers using the probe's cols-2048
numbers, and -3.5% using its per-width ones (these tensors are `lm_head` and
`wv` at cols 1536 and `w2` at 5120, where q6_k measured -9.2% and -11.2%
rather than -7.9%). The clock says -3.5% mean pair. The ledger holds for the
third time this session, and the per-width correction is what made it exact.

## Hypotheses tried

| | | |
|---|---|---|
| h1 | q6_k's byte cell was right, so the rejection was right | **refuted** — the cell was right and the *comparison* was not: one reader at a time against a two-reader engine. Same flaw that hid q4_k |
| h2 | q6_k is arithmetic bound at two readers | **held, and it is the whole story** — 4.68 ns of issue against a 3.94 ns budget, so it collects a third of its byte saving at two readers and all of it at three |
| h3 | a hand count cannot price a kernel that does not exist | **refuted** — 73.1 / 63.9 / 79.5 predicted against 73.6 / 64.2 / 79.9 measured, under 1%. The budget arithmetic is an instrument |
| h4 | 210-byte blocks being 2-byte aligned will cost | **refuted** — loads-only holds the two-reader membw plateau at cols 1536, 2048 and 5120 |
| h5 | three readers is the answer for a q4_k/q6_k file | **refuted** — q6_k's -22.5% on 22% of the weights is cancelled by q4_k's +7.2% on the other 78%. Per-type is the answer, and it is not done |
| h6 | one unpack per row is good enough for prefill | **refuted at 15%** — and a 16-weight panel took 9.9% of it back, 3/3 |

## What is left

- **The per-type reader count**, worth a further ~3% of a decode step on this
  file by the ledger above. Three lines in `pn_matmul`, one signature in
  `backend/kernels.h`, and its own window. This is the single biggest thing
  left in either K-quant.
- **q6_k's unpack is still 76 ALU ops a super-block** and the two cheapest
  reductions are unmeasured: the -32 bias could come off the activation side
  if the engine stored a per-16 activation sum (it stores per-32), and the
  four `UCVTF` of the scale widen could be `isabench`'s bias trick. Together
  the count says ~130 ns/kw against 146 — still outside the two-reader
  budget, which is why neither was worth doing before the panel.
- **The q6_k panel has not been through `isabench`.** The asm question the
  header poses — does hand-scheduling `PN_PANEL_COL_Q6`'s four SDOTs beat
  what gcc emits — has not been asked. The 32-weight block needed it; the
  16-weight one may not, and nobody has priced it.
- **neon and avx2 are the ref loop** for both K-quants now.
- **One board, one model.** MiniCPM5-1B and Qwen3.5-4B have Q4_K_M GGUFs and
  neither has been through `--type q6_k`.

---

# Pricing a weight type before anyone writes its kernel — 2026-09-16

Four sections above used the same arithmetic to decide whether a format was
worth building, and it was right four times: q4_1 and q4_k against kernels
that already existed, q6_k and q8_0 against kernels that did not. It is
currently spread across two of those sections. This is it in one place, in
the form the next person needs, with what it is good to.

It answers one question: **given a block layout and a sketch of the kernel,
how fast will a decode gemv of it run, and at how many readers?** It does not
need the kernel to exist.

## The two halves

**Half one: what one core can issue.** Count the inner loop for one
super-block (or any fixed run of weights) and split it three ways:

    loads       every LDR, of weights and of activations
    converts    SCVTF, UCVTF, FCVTL, FCVTN, and integer MLA
    ALU         everything else - SDOT, AND, SHR, ORR, SUB, ADDP, TBL, USHL,
                MOVI, FMUL, FMLA, FMLS, ZIP, MOVL

then

    cycles ~ (ALU + 3 * converts) / 2 + overhead          overhead 6 to 9

Two things make that work and both are `tests/isabench` measurements, not
assumptions. **Loads do not appear**: 8 SDOT + 8 LDR q issue at 3.76 per
cycle, so a kernel with fewer than about two loads per ALU op gets them free.
**A convert is four SDOT slots, not one**: 2.001 cyc/ins holding one pipe
while the other stays open, which is where `+ 3 * converts` comes from (one
slot it would have had, plus three more). `MOVI` is a renamed zero idiom at
0.281 cyc/ins and counting it as one is already pessimistic.

**Half two: whether that is what you get.** Decode reads every weight once,
so with R readers

    wall per 32 weights = max( bytes_per_32 / BW(R) , issue_per_32 / R )

and the format's best R is the one that minimises it. `tests/membw` gives
BW(R). **This is the half the old table got wrong**, and it got it wrong the
same way twice: it compared a per-32 memory term against a per-32 arithmetic
term *at one reader*, with no R in it at all. Decode runs two. Each core's
issue budget is therefore **twice** the memory term, and a format that looks
2x over at one reader is on the line at two.

## What it has predicted

ns per thousand weights on pi5c at 2.4 GHz, `tests/q4kbench`:

| kernel | ALU | conv | predicted | measured | |
|---|---|---|---|---|---|
| q4_1 decode dot | 52 | 6 | 40.5 cyc/256w | 40.5 | existed |
| q4_k decode dot | 69 | 7 | 53.4 cyc/256w | 53.4 | existed |
| q8_0 decode dot | 34 | 4 | 29 cyc/256w | 31 | existed |
| **q6_k decode dot** | **142** | **9** | **91.5 cyc/256w** | **~91** | **did not exist** |

and the wall-time half, q6_k against q8_0, predicted before either kernel was
written: **79.5 / 73.1 / 63.9** ns/kw at one, two and three readers against
**79.9 / 73.6 / 64.2** measured. Under 1% on all three.

## What it is good to, and where it stops

- **+/- 2 cycles per super-block, not +/- 20%** - see the amendment at the
  end of this section. The percentage figure was the wrong shape.
- **It prices issue, not wall clock.** Half two is what turns it into a time,
  and half two needs a real `membw` sweep from the board in question.
- **It assumes the loads are free**, which stops being true if the kernel's
  load count approaches twice its ALU count, or if the row layout defeats the
  prefetcher. Both are measurable: a loads-only variant of the kernel in
  `tests/q4kbench` is four lines and tells you the floor directly.
- **It has no standing off the A76**, and none outside int8 SDOT gemv. Every
  constant in it - the 2 per cycle, the four slots a convert costs, the free
  loads - is an `isabench` number from one core.
- **It says nothing about prefill.** Prefill is compute bound through a
  different kernel, and q6_k is the case in point: the formula got its decode
  dot right to 1% and had nothing to say about the 15% its first prefill path
  cost. Price that separately or measure it.
- **Half two's R does not transfer to the engine, and half one's bytes do.**
  This is the sharpest limit and it was found the hard way; the section after
  next has it. Picking the R that minimises the max() is right in the probe,
  where a reader sweeps 460 MB contiguous, and about three times too strong
  in the engine, where a decode matmul is 0.65 to 81 MB with attention
  between. Use half two to decide **whether a format is memory or arithmetic
  bound** - that is what it got right about q4_k and q6_k - and do not use it
  to pick a thread count. That needs `PN_GEMV_THREADS` on the real model.

## Amendment: what the +/-20% should have said — 2026-09-16

The figure above was first written as "+/-20% on a shape it has not seen",
quoted while the reader half was still inside the model and before anyone
asked which half the four successes belonged to. They were all half one. So
half one was re-scored on its own, and the honest figure is not a percentage.

**Every issue prediction this session made, against a single fixed overhead
of 7** rather than the per-kernel value that was fitted at the time - which
promotes q4_1 and q4_k from calibration points to two more data points:

| | predicted | measured | error |
|---|---|---|---|
| q4_1 decode dot | 42.0 | 40.6 | **+1.4** cyc, +3.6% |
| q4_k decode dot | 52.0 | 53.5 | **-1.5** cyc, -2.7% |
| q8_0 decode dot | 30.0 | 32.0 | **-2.0** cyc, -6.3% |
| q6_k decode dot | 91.5 | 89.8 | **+1.7** cyc, +1.9% |
| q4_k six-bit unpack | 14.5 | 16.2 | **-1.7** cyc, -10.6% |
| q6_k scale widen | 11.0 | 9.7 | **+1.3** cyc, +13.0% |

**Six for six inside +/- 2.0 cycles, rms 1.6, mean -0.1.** The percentage
column is not a property of the formula at all - it is 2 cycles divided by
however big the thing is. +1.9% on a 90-cycle kernel and +13.0% on a 10-cycle
component are the same error.

So the figure to quote is **+/- 2 cycles per super-block on the issue
estimate**, which is:

    a whole decode dot, 30-90 cycles      +/- 2 to 7%
    one phase of one, 10-16 cycles        +/- 13 to 20%

and the old +/-20% was right only for the smallest thing anyone would use it
on. Two other things fall out of scoring it this way:

- **The overhead does not need fitting per kernel.** One constant, 7, covers
  a 30-cycle kernel and a 90-cycle one. It was fitted twice before because
  nobody had checked whether it needed to be.
- **The error is unbiased** (mean -0.1 cycles), so it is scatter and not a
  systematic lean. There is no correction to apply, only a band.

### The part the band does not cover, which is the part that matters

All six predictions above are of an instruction count that was either already
compiled or that the same person wrote immediately afterwards. **The formula's
input is a guess about a kernel that does not exist, and nothing here bounds
the error in that guess.** q6_k's 142 was right because it was a count of the
kernel that then got written; a count of a kernel you end up writing
differently - with `SLI` instead of shift-and-or, with eight accumulators
instead of sixteen - is wrong by 10-20% before the formula sees it, and the
formula will faithfully convert that into a 10-20% wrong answer.

That is the honest version of the old +/-20%: it was never the formula's
error, it was the instruction count's, and it belongs on the count.

### And what the band is for

Not the size of a win. Four-times-right was four times at classifying a
format as memory or arithmetic bound - the `max()` of half two - and the
margin there is usually large. q6_k's was 4.77 ns of issue against a 3.94 ns
budget, 21%, against a band of +/-2 cycles on 91.5 which is 2.2%: the
classification was safe by ten times over, and it was right. What was *not*
safe was the consequence, which is why q6_k got a probe. **The formula
decides the classification. It has never once been asked for the size of a
win and been right about it** - the reader-count section is what happens when
you try.

The honest summary: this is not a model of the machine, it is four measured
constants and a max(). Half one has been right six times, within +/- 2 cycles
each, because the kernels it was pointed at are all the same shape - int8
SDOT gemv over a 256-weight super-block on one A76 core. Half two classifies
and does not size. Point either at a different shape and check it against a
probe before spending a board-hour on the answer.

---

# The reader count per weight type: the ledger said 4%, the engine says nothing — 2026-09-16

The q6_k section ended by naming this as the biggest thing left in either
K-quant: q6_k wants three readers and q4_k wants two, `pn_k_gemv_threads`
answered n/2 for everything, and the ledger put ~3% of a decode step on the
floor. This is that change, measured, and it does not deliver.

Board: pi5c, the usual discipline. `tests/resident` 100.00% and `membw`
13.85 / 13.43 / 12.96 / 12.48 immediately after the window (the script that
ran it had not built the two probes, so the bookends are after rather than
side by side - noted because it is a gap, not because it changed the answer).
47.7 to 49.4 C, `throttled=0x0`, 2400000 throughout.

## The change, and why it is not three lines but is still small

`pn_k_gemv_threads(n_pool)` becomes `pn_k_gemv_threads(uint32_t type, int
n_pool)`. Two callers: `pn_matmul`, which has the type, and
`pn_gated_delta`, which does not - it is streaming an f32 recurrent state,
not a quantized matrix, so it passes `PN_F32` and gets the backend's plain
memory-bound answer. ref, neon and avx2 ignore the type; neon-dp returns
`n_pool * 3 / 4` for `PN_Q6_K` and `n_pool / 2` for everything else.

**The pool does not care**, and that is worth writing down because it was the
obvious thing to be afraid of. `pn_pool_run_n` bumps one generation counter
and broadcasts to *all* n workers whatever `nact` is; a worker with
`id >= nact` wakes, skips the job and increments `done` like everyone else,
and the caller waits for `done >= n - 1` either way. So varying the count
between matmuls costs nothing at the barrier - the wake pattern is identical.
That is from the code, and the measurement below agrees.

## Control: the output does not move, and it cannot

Each `out[r]` is computed start to finish by one thread whatever the row
split, so a different reader count cannot change a single float. `pinfer
logits` on three models, before and after, md5 of the full distribution:

| model | | |
|---|---|---|
| k2-0.9b-q6k (readers change: 2 -> 3 on 29 tensors) | 0dca8fd0703923f4 | **identical** |
| k2-0.9b-q4k (no q6_k tensor; nothing changes) | f0d3c4dfb8843910 | **identical** |
| k2-0.9b-q41 (no q6_k tensor; nothing changes) | 1c08cd86c1f817e3 | **identical** |

## The measurement: the ledger says -3.9% of a decode token, the engine says nothing

Two binaries, one model, ABBA x3, `--no-warm`, milliseconds. Prefill is a
**control** here - a chunk never reaches `pn_k_gemv_threads`, so it cannot
move, and what it reads is the instrument.

| | decode ms (6) | median | prefill ms (6), control | median |
|---|---|---|---|---|
| n/2 for everything | 3449.1 3477.5 3500.4 3509.4 3532.0 3580.7 | 3504.9 | 4106.5 4115.0 4140.6 4157.7 4161.1 4216.4 | 4149.2 |
| 3n/4 for q6_k | 3375.9 3436.3 3480.4 3502.6 3531.4 3541.0 | **3491.5** | 4120.7 4138.5 4159.0 4165.4 4165.7 4228.8 | 4162.2 |
| | | **-0.38%** | | +0.31% |

| quad | decode | prefill (control) |
|---|---|---|
| 1 | +0.61% | +0.79% |
| 2 | -1.01% | -0.51% |
| 3 | -2.19% | +0.71% |
| | **mean -0.86%, 2/3** | **mean +0.33%, 2/3** |

**-0.86% against a control that reads +0.33% from nothing at all.** The
predicted -3.9% would have been visible; this is not.

## Why, and it is not the pool

The obvious suspect was the barrier, and the code rules it out before the
clock does: `pn_pool_run_n` bumps one generation and broadcasts to all n
workers whatever `nact` is, a worker with `id >= nact` skips the job and
increments `done` like the others, and the caller waits for `done >= n - 1`
either way. Alternating 2 and 3 changes which workers do work, not how many
wake. The prefill control agrees - if entering the pool had got more
expensive, prefill would have paid it too.

So the reader count itself was swept, globally, on the same model and binary:
`PN_GEMV_THREADS` 2/3/4, two reps of a palindrome (2 3 4 4 3 2) so position
bias cancels without ABBA, same window discipline, 100.00% resident, `membw`
13.85 / 13.31 / 12.90 / 12.47:

| readers | decode, four runs | mean | vs 2 | **ledger said** |
|---|---|---|---|---|
| 2 | 3483.8 3663.3 3590.4 3484.1 | 3555.4 | — | — |
| 3 | 3518.1 3486.1 3560.2 3502.2 | **3516.7** | **-1.09%** | **+0.6%** |
| 4 | 3657.7 3591.9 3786.8 3601.7 | 3659.5 | **+2.93%** | **+6.8%** |

and prefill across all three is 4134.9 / 4158.5 / 4160.9, a 0.6% spread from
a quantity that cannot move.

**The reader half of the budget model does not transfer to the engine.** Its
byte half has now been right four times, including two kernels that did not
exist. Its reader half predicted +0.6% and +6.8% and the engine returned
-1.1% and +2.9% - right in sign for four readers, wrong in sign for three,
and about three times too large throughout. The per-type change is the same
story: -4.2% of the matmul predicted, -0.9% of a token measured.

The mechanism is the shape of the work, not the arithmetic.
`tests/q4kbench` sweeps **460 MB contiguous per reader** and measures the
asymptotic bandwidth each count reaches. A decode step's matmuls are
**0.65 MB (`wv`), 3.2 MB (`w2`) and 81 MB (`lm_head`)**, each its own
`pn_pool_run_n`, with attention and norms between them. A third core's
marginal bandwidth over a 200 microsecond burst it enters with cold caches is
not its marginal bandwidth over a 35 millisecond sweep, and the probe only
knows the second number.

## So the change is reverted, and what is left is the number

`pn_k_gemv_threads` keeps its old signature. Reverting rather than keeping it
is the point: it is byte-identical in output, free at the pool, correct in
principle and **worth less than this instrument can see**, and a type
parameter that no measurement justifies is a permanent cost on a call site
every arch and every weight type goes through.

What the sweep does establish, and it is worth having:

- **n/2 is right, and its content is "not four".** Four readers is +2.9% on
  this model; two and three are within 1% of each other. The original
  justification for n/2 was a `membw` curve, and on a real decode step the
  2-vs-3 part of that curve is not there.
- **A q6_k-heavy file is untested.** K2-Horizon-0.9B is 22% q6_k by weight,
  so the most the per-type count could have bought is 22% of q6_k's own
  -12.8%, and the engine delivers about a third of any reader effect. A file
  that is *mostly* q6_k - a Q6_K GGUF rather than a Q4_K_M one - is where
  this would be worth re-asking, and `k2-horizon-0.9b-Q6_K.gguf` is sitting
  in `pinfer-models/dl` unconverted.
- **`pinfer bench`'s decode half on this model spreads 5%** run to run
  (3483.8 to 3663.3 at one fixed setting). Three ABBA quads resolve about 1%
  of it. Anything smaller needs a different instrument, and the timer around
  `pn_pool_run_n` that the gemvbench section recommends is the one to reach
  for next.

---

# The row hole: three streams in a q4_1 row — 2026-09-16

Board: **pi5-4gb at .91** — and the name is still a lie, it is the 8 GB Pi 5
Model B Rev 1.0 the Qwen3.5-4B section describes, official plastic case, root
on SD card, kernel 6.12.25+rpt-rpi-2712, **gcc 12.2.0**, 16 KB pages,
`performance` governor, zram swap configured (10.1 GB, **0 used at every
reading**). Its bootloader was updated to 2025/05/08 in that session and this
is the first climb taken after it.

Health, every batch: `throttled=0x0` and `scaling_cur_freq` **2400000** at
every one of the 100+ readings, start to finish — one per bench run and one
either side of every probe batch. Idle 41.1-46.1 C; 46-55 C between probe
batches; **peak 56.0 C** over the bench batches, which were run at 12-15 s
spacing with a cool-to-62 C gate (hazard 8) that therefore never fired. This
board reached 82.3 C in the Qwen3.5-4B section and set the latch; a 512/64
bench on a 0.25-0.8 GB model is a much gentler load than four `ppl -c 4096`
runs. `/proc/loadavg` under 0.7 at the head of every window and never above
1.7 inside one, which is the probe's own threads plus the driver.
`tests/resident` **100.00%** on every model file before its window.

`tests/membw` on the model file, this board's signature:

| threads | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| GB/s | **13.83** | **13.36** | 12.93 | 12.51 |

which is `pi5c`'s 13.84 / 13.33 / 12.83 / 12.41 to 0.4% and syl-demo's
13.84 / 13.36 / 12.89 / 12.44 to 0.2%. The three boards are the same
instrument.

Tree: `main` at **`10284c4`** (`Merge feat/gemv-readers`), worktree
`climb/rowhole`. The branch was started on `49ca4e6` and main moved four merges
under it during the session, so **every engine number below was re-taken on
`10284c4` after the rebase**, eight pairs a model, and the `rowbw`
reproduction with it. The anatomy sweeps were taken on `49ca4e6` and were not:
`tests/rowhole` links nothing out of `backend/` or `core/`, so no merge can
reach it, and the `rowbw` re-run on the new base agrees with the old one to
0.4%. Where an earlier window is quoted for an engine figure it says so.

Model: `models/k2-horizon-0.9b.pnf`, 718,951,296 bytes, digest
`220b7fcc…a56446`, 28 layers, hidden 1536, intermediate 5120, 655.7 MB read
per decode step. Its q4_1 widths are cols 1536 (row 960 B), 2048 (1280 B) and
**5120 (3200 B)**, the last being `w_down` — 137.6 MB, 21% of the decode read.

## It reproduces, on a different board

`tests/rowbw` exactly as the q4_k section ran it — the real file, two readers,
three reps, first (cold) rep discarded:

| cols | row bytes | linear | grouped | | pi5c's grouped |
|---|---|---|---|---|---|
| 1536 | 960 | 13.42 / 13.28 | 13.37 / 13.37 | | 13.38 |
| 2048 | 1280 | 13.26 / 13.19 | 13.26 / 13.23 | | 13.33 |
| 3072 | 1920 | 13.31 / 13.32 | 13.19 / 13.38 | | 13.38 |
| **4096** | **2560** | 13.21 / 13.17 | **11.68 / 11.71** | **−11.5%** | **11.79** |
| **5120** | **3200** | 13.27 / 13.30 | **12.65 / 12.62** | **−4.8%** | **12.79** |
| 6144 | 3840 | 13.38 / 13.31 | 13.13 / 13.23 | | 13.24 |
| 8192 | 5120 | 13.36 / 13.31 | 13.39 / 13.11 | | 13.28 |
| 10240 | 6400 | 13.37 / 13.27 | 13.22 / 13.22 | | 13.39 |

and it is still there after the rebase: on `10284c4`, cols 4096 grouped
11.79 / 11.75 against linear 13.30 / 13.35, cols 5120 12.80 / 12.73 against
13.39 / 13.34, cols 2048 13.34 / 13.20 against 13.26 / 13.30. Four merges of
other people's work moved nothing about it.

**Same hole, same two widths, same size**, on a board that is not `pi5c` — a
different SoC stepping, a different case, 8 GB rather than 4, SD rather than
NVMe, and a bootloader from a different year. It is a property of the kernel's
traversal, not of one board's memory configuration.

It also survives the four merges main took during the session. Re-run on
`10284c4` after the rebase: cols 4096 grouped **11.79 / 11.75** against linear
13.30 / 13.35, cols 5120 **12.80 / 12.73** against 13.39 / 13.34, cols 2048
13.34 / 13.20 against 13.26 / 13.30.

## Its shape, and the hole is the small end of a cliff

`tests/rowhole` is committed with this section. It is `rowbw` with every
quantity the hole could track on its own knob — the row stride (`pitch=`), the
three stream offsets (`perm=`), how many streams are in flight (`mode=`) and
the reader count (`th=`) — so one can be moved without the others. Medians of
five passes over the whole file.

Sweeping cols at the **two readers decode uses**, step 128 (row bytes step 80),
1024 to 12288, grouped as a fraction of linear:

| row bytes | 640-2320 | 2400 | 2480 | **2560** | 2640 | 2880 | 3120 | 3200 | 3280 | 3360-7680 |
|---|---|---|---|---|---|---|---|---|---|---|
| grouped / linear | 0.99-1.02 | 0.978 | 0.980 | **0.888** | 0.951 | 0.933 | 0.967 | 0.951 | 0.989 | 0.99-1.01 |

So at two readers it is a **band, not two points**: every width from row bytes
2400 to 3200 — cols 3840 to 5120 — is 2 to 11% down, the floor is at 2560, and
it is over by 3280. (One point in that sweep, row bytes 5120, printed 0.952 and
did not reproduce: three further pairs read 13.02-13.15 grouped against
13.27-13.36 linear. The two-reader sweep's per-point spread is 1-2% and a
single `<<` in it is not a finding.)

At **one** reader the same sweep is a different picture entirely, and it is the
one that says what is going on:

| row bytes | 640-1840 | 1920 | 2240 | 2400 | **2560** | 2880 | 3200 | 3840 | 5120 | 6400-7680 |
|---|---|---|---|---|---|---|---|---|---|---|
| linear GB/s | 13.8 | 13.82 | 13.83 | 13.83 | **13.83** | 13.84 | 13.83 | 13.83 | 13.82 | 13.8 |
| grouped GB/s | 13.8 | 12.89 | 12.69 | 10.97 | **7.91** | 9.42 | 9.51 | 10.94 | 10.80 | 11.2 |
| ratio | 1.00 | 0.93 | 0.92 | 0.79 | **0.57** | 0.68 | 0.69 | 0.79 | 0.78 | 0.81 |

**The grouped traversal is broken for every row wider than about 1900 bytes**,
by 18 to 43%, and it never recovers — it settles at 0.81 and stays there out to
cols 12288. What the two-reader table calls a hole is the part of that cliff
that survives two cores sharing a memory system which is already at 96% of its
plateau: a core only has to deliver 6.7 GB/s of the two-reader 13.36, so a core
capable of 11.2 solo still saturates and one capable of 7.9 does not. The
two-reader deficit is monotone in the one-reader ratio across every width
measured, which is the check that the two tables are the same effect.

## What it tracks, and what it does not

Four knobs, one at a time, at cols 4096 (row 2560 B) unless said otherwise.

**Not the bytes.** The same bytes read front to back are at the plateau at
every width in both sweeps. Whatever this is, it is the order.

**Not the row stride, and not page or bank aliasing.** Padding the stride
while leaving the row's content and the three stream offsets exactly as they
are, one reader, pad 16 to 240 bytes in steps of 16: grouped reads 0.56-0.72 of
linear at **every** pad, with no pad that recovers it. 2560 bytes against a
4 KB page was the obvious first guess and it is dead. (Past 256 bytes of pad
the instrument stops working — skipping that much of every row breaks the
*linear* control too, which falls from 13.8 to 7.0-9.4 GB/s. The useful range
of this knob is a pad under one cache line's worth of rows, and inside it the
answer is unambiguous.)

**Not simply the stream offsets.** Permuting which of `wd`, `wm` and the
quants sits where in the row, same stride, same bytes, two readers:

| perm | off d | off m | off q | g/l at cols 4096 | g/l at cols 5120 |
|---|---|---|---|---|---|
| `dmq` (the shipping layout) | 0 | 256 | 512 | **0.880** | 0.950 |
| `dqm` | 0 | 2304 | 256 | 0.936 | 0.930 |
| `mdq` | 256 | 0 | 512 | 0.888 | 0.956 |
| `mqd` | 2304 | 0 | 256 | 0.974 | 0.953 |
| `qdm` | 2048 | 2304 | 0 | 0.987 | **0.882** |
| `qmd` | 2304 | 2048 | 0 | 0.975 | **0.862** |

Every permutation is holed at one width or the other, and the two widths
disagree about which one is worst. **Reordering the streams in the file moves
the hole; it does not remove it**, which kills the cheapest of the format
changes before it is written.

**It is the three streams being in flight together, and that is the whole of
it.** Same bytes, same row, same file, one reader:

| mode | what it does | cols 2048 | cols 4096 | cols 5120 | cols 8192 |
|---|---|---|---|---|---|
| `lin` | the row front to back | 13.82 | 13.48 | 13.83 | 13.83 |
| `grp` | `dot_q4_i8`'s order | 13.80 | **7.91** | **9.50** | **10.66** |
| `seq` | all of `wd`, then all of `wm`, then the quants | 13.81 | **13.83** | **13.83** | **13.82** |
| `pre` | touch `wd` and `wm` one load per line, then `grp` | 13.83 | **13.83** | **13.83** | **13.77** |
| `prf` | the same with `__builtin_prefetch` | 13.84 | **13.84** | 13.77 | 13.33 |
| `chk` | `pre` in chunks of 16 groups | 13.84 | 7.59 | 9.84 | 11.36 |

`seq` is the same bytes in three per-row runs instead of one interleaved walk
and it is at the plateau at every width. `pre` is **the kernel's exact loop**
with the two short runs pulled in first, one load per 64-byte line, so that the
`wd` and `wm` loads inside the group loop hit L1 and the only demand misses
left are the quants: also at the plateau, at every width. `chk` — the same pull
but every 16 groups, so the streams still alternate every 16 cache lines —
recovers almost nothing.

So the rule is **one ascending run of misses per core**, which is c8's finding
(interleaved row chunks, −15%), t4's (two rows in lockstep, −8.6%) and s1's
(stream length does not matter, stream *shape* does) for the third time, now
inside a single row. The A76 does not care how many *loads* are in flight; it
cares that the misses form one run. Why the threshold sits at about 1900 bytes
of row, and not at 1 KB or 4 KB, is not identified here.

`prf` is worth its own line: **this is the one place in this file where PRFM
does something.** The record is PRFM 1-5% slower at every distance (the source
measurement), s4b's hint sweep flat, s5 reverted, t8 reverted, t3's `LDNP`
exactly nothing — and here a prefetch of ten cache lines at the head of a row
takes a single reader from 7.91 to 13.84 GB/s. The difference is that every
earlier attempt prefetched *ahead in a stream the hardware was already
following*; this one is the only stream the hardware is **not** following.

## Pricing the four candidates before writing one

The brief listed five. The probe above prices four of them without a build:

| candidate | what the probe says | cost |
|---|---|---|
| pad the row stride when it lands in the hole | **dead.** No pad from 16 to 240 bytes recovers anything, and past 256 the pad breaks the linear read too | a format change, for nothing |
| reorder the three streams in the row | **dead.** Every permutation is holed at one width or the other, and the best order at cols 4096 is the worst at cols 5120 | a format change, for a hole that moves |
| interleave the scales with the quants | **works** — it is exactly the `lin` row, which is at the plateau everywhere | a format change: `pn_q4_qoff`, the converter, all four backends, `pn_k_act_deinterleave`, the panel pack, `gemm_small`, `kcheck`, and every `.pnf` in the fleet re-converted |
| do not have the three streams in flight at once | **works** — `seq` and `pre` are both at the plateau at every width | **six lines in one kernel, no format change, no arithmetic** |
| prefetch | **works here**, uniquely in this file | the same six lines with `__builtin_prefetch` instead of a load |

The last two are the same change with two spellings, and they dominate the
format change: they reach the same plateau and cost nothing outside
`backend/neon-dp/kernels.c`. So the format change is **priced and not taken**,
and the thing to build is the pull.

## The change

Six lines at the head of `dot_q4_i8`, and the same one line at the head of
`dot_q8_i8`:

```c
static inline void pn_pull1(const void *a, size_t n) {
    const volatile char *p = a;
    for (size_t o = 0; o < n; o += 64) (void)p[o];
    (void)p[n - 1];
}
```

`volatile` rather than an `asm volatile` with a register input, because h3 of
the panel section measured the latter costing 7% where the block predicted a
7% win: a `volatile` load cannot be elided or reordered against another
volatile load, and does not pin everything around it. The trailing load covers
the last line when `nb * 2` is not a multiple of 64 and the run does not start
on a line boundary.

It is `PN_Q4_HDR` / `PN_Q8_HDR` so the three spellings can be alternated in one
window; the shipping value is 1 for both.

## What this does not show

- **No q4_k weight has been through anything here**, and this section says
  nothing about the format question the q4_k section left open. What it does
  say is that the q4_k section's aside — "note that q4_k does not have it: one
  Q4_K block is one contiguous 144-byte run, so there is only ever one stream"
  — is exactly the mechanism measured above, from the other side. A native
  q4_k dot is `lin`-shaped by construction; q4_1 now behaves like it.
- **The probe's `cols` is a synthetic geometry, not the file's tensor shapes.**
  `rowbw` and `rowhole` stride over the whole 719 MB file treating it as rows
  of the width they are given, which is what makes a fine sweep possible and is
  also why the sweep tables above are a property of the *access pattern* rather
  than of K2-Horizon. The engine numbers are the ones that come from real
  tensors.
- **Prefill is untouched and unmeasured.** `panel_gemm` packs four rows through
  `pack_q4_panel`, which walks the same three streams over four rows at once —
  twelve runs rather than three. Whether it has the same cliff was not
  measured; the pull is not in it, and every prefill figure below is a control
  that must not move, not a result.
- **`gemm_small` is untouched.** The verify-chunk kernel (T <= `PN_SMALL_T`)
  walks one row exactly as the decode kernel does and should have the identical
  hole. It was not measured and not changed, and the bench runs here all use
  `--draft 0` so they never enter it. That is the cheapest remaining follow-up.
- **The threshold is unexplained.** The cliff starts at about 1900 bytes of row
  and the reason is not identified. It is not the page size (16 KB here), not
  the stride, and not any alignment the pitch knob can move.
- **One board, one compiler.** gcc 12.2 on .91. The compiler section above
  measured gcc 12.4 building this tree's prefill 7.9% faster than gcc 14.2 with
  decode flat, so a decode-only, memory-bound result should carry — but it was
  not checked on a gcc 14.2 board, and syl-demo and pi5c were both off limits.

## Where the fleet sits, from the file headers and no bench time

Row bytes for a q4_1 tensor are `4*cols/32 + cols/2`, so the two-reader band
(2400-3200 B) is **cols 3840 to 5120** and the one-reader cliff starts at about
cols 3040. `pinfer info -v` over every converted file, layer 0:

| model | tensors in the two-reader band | share of the decode read |
|---|---|---|
| **granite-4.2-8b** | `wq wk wv wo w_gate w_up` at cols 4096 | most of it |
| **qwen3.5-9b** | `lin_qkv lin_z lin_out w_gate w_up` at cols 4096 | most of it |
| **granite-4.0-1b** | `w_down` at cols 4096 | the largest single group |
| **lfm2.5-350m** | `w_down` at cols 4608 | |
| **k2-horizon-0.9b** | `w_down` at cols 5120 | 21% |
| **k2-horizon-3.7b** | `wo` at cols 4096 | |
| **qwen3.5-4b** | `lin_out` at cols 4096 | |
| **spark-4b** | `wo` at cols 4096 | |
| minicpm5-1b/2b, granite-4.0-350m, smollm2-*, llama-3.2-1b | none — every width is 1280 B or under | — |

and the one-reader cliff, which the two-reader plateau mostly hides, covers
every `w_down` in the fleet: cols 6144 to 12800 at 3840 to 8000 bytes a row.

**minicpm5-1b has nothing in the band**, which makes it the control this
section needs: if the change is the hole, minicpm must not move.

## What it is worth: the probe first, then the engine's own clock

`tests/rowhole`, two readers, seven reps, the shipping geometry against the
same geometry with the pull — this is the row-hole band and nothing else:

| cols | 3968 | **4096** | 4224 | 4352 | 4480 | 4608 | 4736 | 4864 | 4992 | **5120** | 5248 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| grouped / linear | 0.977 | **0.892** | 0.964 | 0.958 | 0.948 | 0.950 | 0.956 | 0.963 | 0.971 | **0.954** | 0.984 |
| with the pull | 1.007 | **1.002** | 1.010 | 1.009 | 1.005 | 1.003 | 1.003 | 1.004 | 1.007 | **1.000** | 0.998 |

and at one reader, where the effect is four times larger, the same: 0.856 /
0.764 / 0.722 / 0.697 / 0.692 / 0.714 / 0.752 / 0.780 becomes 1.004-1.007 at
every one of them. **The pull puts every width on the linear plateau.**

`tests/gemvbench` — one decode step's matmuls over the real file with
`mm_worker`'s row split — two readers, five reps, the builds alternating
`off pull pull off`, twice:

| model | off | with the pull |
|---|---|---|
| k2-horizon-0.9b | 12.56 | **13.02** (+3.7%) |
| minicpm5-1b | 12.89 | **13.09** (+1.6%) |

**+3.7% and +1.6% of the decode gemv**, against a two-reader `membw` of 13.41,
and the same on `49ca4e6` before the rebase (12.52 → 13.07 and 12.87 → 13.15).
K2 gains more because 21% of its read is a width in the band; MiniCPM5 has
nothing in the band at all and still gains 1.6%, which is the first sign that
the engine's threshold is lower than the pure-read probe's.

## The engine's own clock

`pinfer bench <model> --no-warm --draft 0`, milliseconds (hazard 6), the two
builds alternating `off pull pull off` inside one window, four rounds, the file
`cat`-warmed and `tests/resident` 100.00% before the window, 12-15 s between
runs. Eight pairs per model, medians and the paired statistics.

| model | | prefill ms | decode ms | decode tok/s | |
|---|---|---|---|---|---|
| **k2-horizon-0.9b** | off | 3913.1 | 3726.0 | 17.18 | `w_down` cols 5120, 21% of the read |
| | **pull** | 3903.9 | **3565.4** | **17.95** | **−4.31% ms, mean pair −4.72%, t = −18.2, 8/8** |
| **minicpm5-1b** | off | 2961.9 | 3607.1 | 17.74 | **nothing in the band** — the control |
| | **pull** | 2949.9 | **3509.1** | **18.24** | **−2.72% ms, mean pair −2.69%, t = −12.6, 8/8** |
| **lfm2.5-350m** | off | 1269.1 | 1355.9 | 47.20 | `w_down` cols 4608, in the band |
| | **pull** | 1265.7 | **1292.9** | **49.50** | **−4.64% ms, mean pair −5.24%, t = −9.6, 8/8** |

**Decode +4.5%, +2.8% and +4.9% of tok/s, 24 pairs out of 24.** `tests/membw`
on the model file at the head and the foot of the batch: 13.85 / 13.41 and
13.84 / 13.38 GB/s, so the board did not move under it, and
`scaling_cur_freq` read 2400000 and `get_throttled` `0x0` on every one of the
48 runs.

Two earlier windows on `49ca4e6` agree: k2 −3.25 to −4.41%, minicpm −1.69 to
−2.96%, lfm −3.69 to −4.36%, 6/6 or 8/8 every time. Four independent windows,
three models, one direction.

**The control moved, and that is the most interesting number here.**
MiniCPM5-1B has nothing in the two-reader band — every q4_1 width it has is
1280 bytes or under — and gains 2.8% of decode anyway. The pure-read probe says
grouped equals linear at those widths at two readers; the engine says
otherwise, and the reason it can is that the engine's core is not idle between
misses. It is issuing SDOTs, masking nibbles and reading the activation out of
L1, so it has less slack to absorb an interrupted miss stream than a probe that
does nothing but load. **The probe locates the mechanism and understates its
size.** Read the band table as where the effect is *largest*, not as where it
exists.

### Prefill did not move, and here is the control that says so

Prefill reads −0.23%, −0.41% and −0.27% here and **+0.29%, +0.49% and +0.07%**
in the windows on `49ca4e6` — both signs, for a change that cannot enter
`panel_gemm`. It is the schedule, and this section can prove that rather than
assert it, because one batch accidentally ran **two byte-identical binaries**
against each other: a `-DPN_Q8_HDR=1` build whose source had not yet reached
the board compiled to the same `md5 226600e63e6e` as the `-DPN_Q8_HDR=0` build
beside it (hazard 12 below). In one window, on one model, those two binaries
measured **prefill +0.16% (3/6) and +1.04% (t = +4.13, 0/6)** and **decode
−4.41% and −4.62%**. So this protocol's prefill bias is about ±1% with a t of
4, and its decode resolution is about ±0.2%. That is hazard 11 measured
directly, and it is worth more than the run it came from: **a 0.5% prefill
difference out of an alternating schedule is not a measurement**, and the
decode numbers above, which are 5 to 20 times the same bias, are.

## Hypotheses tried

| # | hypothesis | result | kept |
|---|---|---|---|
| r1 | **Does it reproduce off pi5c at all?** The finding is one board's, and "the hole does not reproduce here" would make it a property of pi5c's memory configuration | **yes, to the decimal.** `tests/rowbw` on the same file: cols 4096 grouped 11.68/11.71 against pi5c's 11.79, cols 5120 12.65/12.62 against 12.79, everything else at the plateau. Different board, different case, 8 GB rather than 4, SD rather than NVMe, a bootloader from a different year | — |
| r2 | It is DRAM page or bank aliasing: 2560 and 3200 bytes against a 4 KB page | **refuted.** Padding the row stride 16 to 240 bytes, content and stream offsets untouched, leaves it at 0.56-0.72 of linear at every pad. Nothing about the stride matters | — |
| r3 | It is the two widths the q4_k section found | **no, it is a band and then a cliff.** At two readers every row from 2400 to 3200 bytes is 2-11% down. At **one** reader every row over ~1900 bytes is 18-43% down and never recovers. The two-reader hole is the part of a much bigger single-core effect that survives two cores sharing a saturated memory system | — |
| r4 | Reorder the three streams in the row | **refuted, and this is the cheapest format change dying.** All six permutations measured at both widths: every one is holed at one width or the other, and the best order at cols 4096 (`qdm`, 0.987) is the worst at cols 5120 (0.882) | not written |
| r5 | Interleave the scales with the quants — the repack the second-pass section said would buy nothing | **it would work**, and the `lin` row is the measurement of it: at the plateau at every width, at one reader and at two. It is also **dominated**: r6 reaches the same plateau for six lines in one file | **priced, not taken** |
| r6 | **Do not have the three streams in flight at once.** Pull the two short scale runs into L1 at the head of the row, one load per 64-byte line, then run the group loop unchanged — so the only demand misses left are the quants, one ascending run | **yes, and it is the whole of this section.** Probe: every width in the band goes from 0.89-0.98 to 1.00-1.01 of linear at two readers and from 0.69-0.86 to 1.004-1.007 at one. `gemvbench`: 12.56 → 13.02 GB/s on k2, 12.89 → 13.09 on minicpm. End to end, eight pairs each: **decode −4.31% (k2, t = −18), −2.72% (minicpm, t = −13), −4.64% (lfm2.5-350m, t = −9.6), 8/8 rounds on all three**. Byte-identical logits | **kept** |
| r6b | Touch one whole run and then the other, rather than a line of each | **the interleaved form is better, on both models it was paired on**: k2 −0.70% median (mean pair −0.48%, t = −2.0, 4/6), minicpm −0.53% (mean pair −1.15%, t = −2.3, 5/6). Each is inside its own window's noise and the two agree in sign, so it is kept on the pooled reading and not on either alone | **kept (interleaved)** |
| r7 | `__builtin_prefetch` instead of a demand load — and CLIMB.md's record is that PRFM does nothing on this core | **it works here, and it is the only place in this file where it does.** Probe: 13.84 / 13.77 / 13.33 GB/s at cols 4096 / 5120 / 8192 against grouped's 7.91 / 9.50 / 10.66. End to end on k2 it was indistinguishable from the demand load (−3.49% against −3.36% in the first window). Not kept because the demand load is at least as good, is uniform across widths where the prefetch falls off at cols 8192, and does not depend on a hint the hardware may ignore | reverted, recorded |
| r8 | The same pull for the q8_0 row, which is two streams (one fp16 scale run and the quants) | **positive on all three models and under the instrument on any one of them**: decode mean pair −0.33% (k2, t = −1.8), −0.32% (minicpm, t = −1.8), −0.19% (lfm, t = −0.2), 13 of 18 rounds. `gemvbench` reads it as neutral. Kept because it is four loads per row, never measured the wrong way, and the widest q8_0 row in the fleet (granite's lm_head at cols 2560 is 2720 bytes) sits inside the band | **kept, with the number as it is** |
| r9 | Chunk the pull — touch the scales for 16 groups, run 16 groups, repeat — so the warm set is L1-sized however wide the row is | **refuted, and it is the control that pins the mechanism.** 7.59 GB/s at cols 4096 against the unpulled 7.91 and the whole-row pull's 13.83. Alternating the streams every 16 cache lines is as bad as alternating every one: it is not the working-set size, it is that the miss stream is interrupted at all | reverted |
| r10 | The same pull in `gemm_small` (the verify-chunk kernel, T <= 8) and in `pack_q4_panel` (prefill), which walk the same row layout | **not tried.** `gemm_small` walks one row exactly as the decode kernel does and should have the identical cliff; the panel walks four rows at once, which is twelve runs rather than three, and may be a different problem. Neither is on the path any measurement here took (`--draft 0`, `PN_CHUNK` 64). This is the cheapest thing left | not tried |

## No regression

- **`tests/kcheck` passes with 0 failures** on the board against
  `k2-horizon-0.9b`, `minicpm5-1b` and `lfm2.5-350m-qad`, on every build in
  this section — off, the demand load in both spellings, the prefetch, and with
  and without the q8_0 pull — and on `ref` and `avx2` on the dev host. No new
  case was added and none would catch anything: the change reads bytes and
  discards them, so there is no arithmetic for a test to check.
- **Byte-identical logits, and that is the proof rather than the assertion.**
  `pinfer logits --ids <20 ids> --all` gives the same md5 as the unmodified
  build on all three models, on the int8 path **and** on `PN_NO_I8=1`:

| model | int8 | `PN_NO_I8` |
|---|---|---|
| k2-horizon-0.9b | `73c95fac6c41` both | `56bda5e5c5d4` both |
| minicpm5-1b | `75b10f0d5f67` both | `2e219894a220` both |
| lfm2.5-350m | `6550a50ade0f` both | `d3d8056d8297` both |

  and the same six digests before and after the rebase, i.e. across four
  merges of other people's work as well as across this change.

  **No perplexity gate applies and none was run.** The change adds loads whose
  results are discarded; it does not touch an operand, an order or a rounding.
  The tree's own caveat about the paired-nll gate being weak for few-ulp
  changes is beside the point here — there is no ulp.
- **The shipping build is the binary the numbers were taken on**
  (`md5 a53775fd0dce`, checked after the defaults were set). `pn_pull1` and
  `pn_pull_hdr` also carry a `n == 0` early return, which cannot happen for a
  real row (`nb >= 1` for every matrix, and kcheck's narrowest is cols 32) but
  would otherwise read `p[SIZE_MAX]`; it was added after the first batch and
  paired against the build without it, four rounds on k2-horizon-0.9b:
  **decode mean pair −0.00% (t = −0.01, 4/8), prefill −0.08% (t = −0.40)**. The
  guard costs nothing, and the record is exact rather than nearly exact.
- `make check-inline` reads `max-inline-insns-auto=1500 ok`.
- `tests/membw` on the model file at the start and the end of the final
  batch: 13.85 / 13.41 / 12.85 / 12.32 and 13.84 / 13.38 GB/s — 0.1% at one
  reader and 0.2% at two, so the board did not move under it.
- **Prefill is untouched by construction and measured so**, with the
  byte-identical-binary control above as the yardstick for what "so" means.

## What is left

- **`gemm_small` has the same cliff and nobody has looked.** Three lines, the
  same three lines, and `tests/chunkbench` is the instrument. A verify chunk
  reads the weights once exactly as a decode step does, so whatever fraction of
  a chunk is `dot_q4_multi`'s row walk is subject to the same 18-43%.
- **The prefill panel is the open question, and it is bigger.** `pack_q4_panel`
  walks four rows at once — twelve ascending runs against the decode kernel's
  three — and prefill is 25% of the objective. t8 of the second-pass section
  prefetched the *next panel's* quants and got nothing; nobody has tried
  pulling the four rows' *scale runs*, which is a different stream and is the
  one the hardware is not following. The panel is at 98.4% of its own
  instruction-issue bound, so if there is anything there it is in the pack, not
  the block.
- **The threshold is unexplained.** ~1900 bytes of row at one reader, lower
  than that in the engine (MiniCPM5's widest q4_1 row is 1280 bytes and it
  gains 2.5%). Neither figure matches a page, a way, a line or an L1 size on
  this core. `tests/isabench` cannot reach it; it would want PMU counters
  (`L1D_PREFETCH`, `L2D_CACHE_REFILL`) and nothing in the tree reads them yet.
- **The fleet's exposure is in the table above and is not evenly spread.**
  granite-4.2-8b and qwen3.5-9b carry *most* of their decode read at cols 4096,
  the deepest point of the band; neither has been converted onto a board yet.
  If they land, this is worth more on them than on anything measured here.
- **Two other boards run gcc 14.2 and this one runs gcc 12.2.** The compiler
  section measured an 8% prefill difference between them with decode flat, so a
  decode-only memory result should carry — but "should" is not a measurement,
  and the cheapest confirmation is ten minutes of `bin/off` against `bin/mix`
  on syl-demo.

## A twelfth board hazard

12. **A `-D` for source that has not reached the board compiles, links, runs
    and reads as a null result.** This session built `-DPN_Q8_HDR=1` against a
    tree whose `kernels.c` predated the macro: the flag matched no `#if`, the
    build succeeded with no warning, the binary was **byte-identical** to the
    one without it, and the whole batch — kcheck, logits, `gemvbench`, eighteen
    bench runs — dutifully reported the q8_0 pull as worth nothing. It is the
    same shape as hazard 3 (a host-built binary the board's `make` leaves
    alone) and hazard 10 (a build that `pgrep` cannot see): the experiment ran
    and measured something other than what it was asked to.

    The check is one line and it is free: **print `md5sum` of every variant
    binary as you build it and refuse a batch in which two of them match.**
    `tests/climb.sh` rsyncs before it builds and is immune; anything driven by
    hand from a worktree is not. (The accident was worth having once — two
    byte-identical binaries alternating in one window is the same-file control
    hazard 11 asks for, and it is what prices the prefill bias above — but it
    was luck, not design.)

## A note for the q4_k sections, and a number of theirs that has moved

The first q4_k section's aside — "note that q4_k does not have it: one Q4_K
block is one contiguous 144-byte run, so there is only ever one stream" — is
this section's mechanism stated from the other side, and it is right. **q4_k
has no row hole, and it cannot gain from the pull.** That is the good news for
it and it is also the problem with its headline.

`The engine's own clock: q4_k against the q4_1 repack of the same GGUF` above
measures **decode −7.50% (mean pair −6.6%, 3/3)** for q4_k against q4_1 on the
same weights, and closes the ledger at −6.7% of the read predicted against
−6.6% measured. That pair was taken on a `main` whose **q4_1 side did not carry
this change**, on a K2-Horizon-0.9B whose `w_down` is cols 5120 — inside the
band — and whose decode the pull moves by 4.3%.

So arithmetically the margin shrinks: the q4_1 baseline of 3922.0 ms becomes
about 3753 ms with the pull, against q4_k's 3627.8, i.e. **about −3.3% rather
than −7.5%**. The byte ledger is untouched — q4_k still reads 6.7% fewer bytes
and still ships a file 53 MB smaller with the quality the repack throws away —
but **about half of the measured decode win was q4_1 reading its rows badly**,
not q4_k reading fewer of them.

That last paragraph is arithmetic, not a measurement, and it should not be
carried as one. **The pair wants re-taking against a `main` that has this
change**, and it is three ABBA quads. The prediction to falsify is that q4_k
comes out about −3% of decode rather than −7.5%, and that the ledger's −6.7%
of bytes no longer closes on decode because the q4_1 side has stopped losing
bandwidth to its layout.

---

# PN_Q4_0: the one type where we spend more bytes than the publisher — 2026-09-16

Priced, not built. Written before the edit, as the procedure asks.

## The claim

`--type q4_1` on a Q4_0 GGUF is **exact in value and lossy in bytes**. Q4_0 is
`d(q-8)` and q4_1 is `qD + M`, so the repack sets `D = d`, `M = -8d` and no
integer moves - the README's quantization section already says so, and that is
why LFM2.5's QAD files are the authors' weights bit for bit. What it does not
say is the cost: **q4_1 spends 20 bytes per 32 weights where Q4_0 spent 18**,
because it stores an fp16 `M` per block that is a fixed multiple of the `D`
beside it. Every LFM2.5 file we ship carries that redundancy.

| | file now | file at q4_0 | | read/token now | at q4_0 | |
|---|---|---|---|---|---|---|
| lfm2.5-230m | 174.6 MB | 164.4 | -5.8% | 173.1 MB | 162.9 | **-5.9%** |
| lfm2.5-350m | 252.6 | 234.7 | -7.1% | 251.1 | 233.1 | **-7.2%** |
| lfm2.5-1.2b | 792.1 | 727.4 | -8.2% | 790.6 | 725.9 | **-8.2%** |
| lfm2.5-2.6b | 1806.3 | 1654.1 | -8.4% | 1801.3 | 1649.1 | **-8.4%** |

Decode on these files is ~91% matmul and the byte half of the budget model has
now been right four times, so the prediction to falsify is **-5 to -8% of a
decode token**, largest on the 2.6B. That is larger than any single kernel
change in this log.

## Why it is cheap, and where it is not

A q4_0 block IS a q4_1 block whose min is computed rather than loaded. The
dot product needs `sum(q_i * a_i) * d - 8d * sum(a_i)`, and the activation sum
is already formed for q4_1's `M` term - so the inner loop is the q4_1 loop
with **one fewer fp16 load per block** and one multiply moved outside it. No
new unpack, no new shuffle, no six-bit anything. This is not q4_k.

Where it will actually cost work:
- 18 bytes per block is **not** a multiple of 16, like q6_k's 210 and unlike
  q4_k's 144, so rows are 2-byte aligned. q6_k measured that as free at cols
  1536/2048/5120 (`loads only` held the two-reader plateau); LFM2.5's widths
  want the same check rather than the same assumption.
- The row layout question is the row-hole section's, and it is the reason to
  expect *more* than the byte ratio rather than less: a q4_1 row is three
  ascending streams (scales, mins, quants) and a q4_0 row is **two**. The
  hole this log spent a section on is partly a q4_1-only artefact.
- `pn_q4_1` appears in four backends, `kcheck`, the panel packer and the
  converter. The q4_k commit is the template for the order: ref, then kcheck,
  then neon-dp, then neon and avx2 as the ref loop.

## What would make this not worth doing

If the engine's q4_1 kernel is issue-bound rather than memory-bound at two
readers on these widths, the bytes do not convert. `tests/q4kbench` prices
that directly and should be run on an LFM2.5 width **before** the kernel is
written - the q6_k section established that counting the kernel first is worth
the hour, and the q4_k section is what happens when the table has the wrong
number in one cell.

## The second reason to want it

`pinfer` cannot be compared like for like against llama.cpp on any Q4_0 source
while this is true: on the QAD files, ollama reads 18 bytes per block and we
read 20 for the identical integers. Measured on syl-demo 2026-09-16, medians
of five, both engines on `LFM2.5-350M-QAD-Q4_0.gguf`: **pinfer 387.0 prefill /
47.9 decode against ollama 420.0 / 45.0**, and at 1.2B **110.4 / 15.6 against
132.5 / 14.3**. We win decode by 6-9% while reading 15% more bytes, and lose
prefill. The decode column is where this change lands.

## The row layout, decided before the kernel

The entry left this open and it is the one design choice in the change. A
q4_0 block in ggml is 18 bytes — fp16 `d`, then sixteen nibble bytes — and an
array of them is what the source file holds. Two ways to put it in a row:

  1. copy the blocks whole, as q4_k and q6_k do. 18 is not a multiple of 16,
     so this is q6_k's 2-byte alignment, which q6_k measured as free.
  2. split the row into the two ascending runs this format already uses —
     `[fp16 d * nb][pad to 16][uint8 q * nb*16]` — which is q8_0's scale run
     with q4_1's quant run behind it.

It is (2), and not because of the alignment. The alignment is a side effect:
`pn_q40_qoff` IS `pn_q8_qoff`, so the quants start 16-byte aligned and the row
length is 16-aligned too, which makes every row aligned. **The pad that buys
it is zero bytes at every width the fleet runs** — it is `(-2*nb) mod 16`, and
nb is a multiple of 8 at every LFM2.5 width (1024, 2048, 4608, 8192, 10752),
so the four files came out at exactly the 164.4 / 234.7 / 727.4 / 1654.1 MB
the entry's table priced, to the tenth of a megabyte. The alignment cost
nothing, and unlike q6_k's it did not have to be measured to find that out.

The reason is the decode kernel, and it is the row-hole section's. A row of
whole 18-byte blocks interleaves the scales with the quants, so the group
loop would take a 2-byte load every 18 bytes inside the SDOT stream — and the
row-hole section is 2,000 words about what a second demand stream does to this
memory system. Splitting gives q4_0 the same shape q8_0 has: one short scale
run, pulled in a line at a time by `pn_pull1` before the group loop, and then
a single ascending quant stream. A q4_1 row is three runs and this is two;
the hole that section measured is partly a q4_1-only artefact, and q4_0 is the
version with one fewer of them.

The second decision is the nibble order, and it goes the other way — **q4_0
keeps ggml's**. q4_1's repack de-interleaves byte j from (j, j+16) to
(2k, 2k+1), which is why `pn_k_act_deinterleave` exists: the fused kernel's
two masked registers are the even and odd weights and the activation has to
match. Keep ggml's order and the two masked registers are k = 0..15 and
16..31, which is *plain* order. So q4_0 needs no de-interleave, the prefill
panel packer needs no zip, and the converter copies the sixteen quant bytes
instead of permuting them. The cheaper choice was the one that changes
nothing.

## The pricing, on this board, before the kernel was written

`tests/q4kbench` at the four LFM2.5 widths — 1024 and 2048 are the hidden
sizes, 4608 and 8192 the two `ffn_down` widths. pi5c, `performance`,
`throttled=0x0`, 45–51 C. `tests/membw` on this board: 13.83 / 13.51 GB/s at
one and two readers.

`l1`, one core, L1-resident, pure instruction issue, ns per thousand weights:

| cols | q4_1 kernel | loads only | q4_1's own 2-reader read budget | q4_0's |
|---|---|---|---|---|
| 1024 | 77.77 | 59.02 | 94.0 | 84.6 |
| 2048 | 67.71 | 47.34 | 94.0 | 84.6 |
| 4608 | 61.66 | 41.04 | 94.0 | 84.6 |
| 8192 | 59.68 | 38.99 | 94.0 | 84.6 |

(the budget is bytes per thousand weights over one core's share of the
two-reader plateau: 625 B and 562.5 B over 6.65 GB/s.)

`dram`, 512 MB of weights, two readers, five reps — the decisive one:

| cols | q4_1 kernel | loads only | q4_k, at q4_0's 18 B/block |
|---|---|---|---|
| 1024 | 13.21 GB/s | 12.95 | 12.92, **−8.0%** of a dot |
| 2048 | 13.37 | 13.13 | 13.28, **−9.4%** |
| 4608 | 13.26 | 11.83 | 13.54, **−11.9%** |
| 8192 | 12.83 | 12.33 | 13.35, **−13.5%** |

**The question the entry asked is answered no: q4_1's decode kernel is memory
bound, not issue bound, at every LFM2.5 width.** It holds 12.8–13.4 GB/s at
two readers, which is this board's plateau, and it is at or *above* a
loads-only walk of the same layout. The bytes convert. q4_k, which reads the
same 18 bytes per 32 weights q4_0 will, already measures −8 to −13.5% of a
decode dot at these widths against q4_1, which brackets the −10% the byte
ratio asks for.

The one cell that is tight is cols 1024. q4_1's issue there is 83% of its own
read budget, and q4_0's budget is 10% smaller, so the same issue is **92%** of
it. At 2048 it is 80%, at 8192 71%. If any file collects less than the ledger,
it is the one whose hidden width is 1024.

## Measured, pi5c, 2026-09-17 16:05–16:20

`performance`, `throttled=0x0`, `scaling_cur_freq 2400000` on every reading,
45.0 → 64.2 C over the whole run. ABBA, three quads a pair, `--no-warm`, the
page cache dropped and **both** files read once before each quad, paired on
the millisecond fields. A is the `--type q4_0` build, B the shipping q4_1
repack of the same GGUF. Predictions restated: decode −5 to −8%, prefill
unchanged or better, output identical.

**Gate.** `tests/kcheck` 0 failures on all four backends, on synthesised rows
(9 widths × 7 values of T) and on both real q4_0 files. `pinfer logits --all`
is **md5-identical** between the two builds at both sizes, on neon-dp and on
avx2 — not merely the same top-K. Paired nll over 2048 positions of the same
text: **+0.00%, t 0.00** at both sizes, which is what identical integers and
an exactly-representable `-8d` have to give. `make check` passes.

**LFM2.5-350M**, 252.6 → 234.7 MB file, 249.9 → 231.9 MB read per token
(−7.20%). Decode ms, 64 tokens:

| | quad 1 | quad 2 | quad 3 | median |
|---|---|---|---|---|
| A q4_0 | 1217.0 1220.2 | 1217.3 1222.0 | 1222.8 1228.3 | **1221.1** |
| B q4_1 | 1279.9 1295.5 | 1296.2 1283.3 | 1292.4 1287.5 | 1290.0 |

**−5.34% on medians**, mean pair −5.26%, 3/3 quads. Prefill ms, 512 tokens:

| | quad 1 | quad 2 | quad 3 | median |
|---|---|---|---|---|
| A q4_0 | 1251.9 1252.5 | 1251.0 1255.0 | 1250.5 1254.4 | **1252.2** |
| B q4_1 | 1264.6 1269.5 | 1271.0 1277.0 | 1270.5 1273.8 | 1270.8 |

**−1.46%**, 3/3 quads.

**LFM2.5-1.2B-Instruct**, 792.1 → 727.4 MB file, 788.2 → 723.4 MB read per
token (−8.22%). Decode ms:

| | quad 1 | quad 2 | quad 3 | median |
|---|---|---|---|---|
| A q4_0 | 3629.0 3687.8 | 3631.5 3632.8 | 3647.5 3751.1 | **3640.2** |
| B q4_1 | 3941.1 3941.0 | 3970.4 3957.1 | 3963.6 3935.4 | 3949.1 |

**−7.82% on medians**, mean pair −7.29%, 3/3 quads. Prefill ms:

| | quad 1 | quad 2 | quad 3 | median |
|---|---|---|---|---|
| A q4_0 | 4379.9 4269.0 | 4288.2 4252.5 | 4319.0 4268.0 | **4278.6** |
| B q4_1 | 4356.3 4382.9 | 4338.3 4344.3 | 4358.7 4421.7 | 4357.5 |

**−1.81%**, 3/3 quads.

## What the two rows say

The prediction holds at both sizes and **the spread between them is the
pricing table, not noise**. The ledger is −7.20% of bytes at 350M and −8.22%
at 1.2B; decode came back at −5.34% and −7.82%, which is **74%** of the 350M's
ledger and **95%** of the 1.2B's. At the 91%-matmul figure the q4_k section
established, the ledger predicts −6.55% and −7.48%, so the 1.2B is *slightly
ahead* of its ledger and the 350M is 1.2 points behind it.

That is the cols-1024 cell of the `l1` table, and it was on the page before
the kernel existed. Standing q4_1's issue in for q4_0's — which overstates it,
by the one 64-bit load and one FCVTL per four blocks q4_0 does not do — a
q4_0 dot has **8% of headroom** over its own two-reader read at cols 1024,
20% at 2048 and 29% at 8192. And the two files have the same *shape*: **74%
of the 350M's q4_0 bytes are cols 1024 and 74% of the 1.2B's are cols 2048**,
the rest being one `ffn_down` width each. The only thing that differs between
these two rows is which width three quarters of the bytes sit at.

**A narrower model collects less of a byte saving on this board**, and the way
to see it coming is to price the kernel's issue against a per-core share of
membw at the widths the model actually has, which is what `tests/q4kbench l1`
is for.

Prefill was predicted "unchanged or better" and is better, 6/6 quads at both
sizes. It is compute bound, so this is not the read: the panel packer does one
fewer 64-bit load and one fewer FCVTL per block per panel, and the min it
writes is a broadcast multiply outside the sub-block loop instead of a second
fp16 stream. q4_k paid +4.1% of prefill for its six-bit unpack; q4_0 has no
unpack to pay for — its inner loop is q4_1's with a register removed.

**Kept.** pi5c tok/s from the quad medians, q4_1 → q4_0: LFM2.5-350M decode
49.6 → **52.4**, prefill 402.9 → **408.9**; LFM2.5-1.2B decode 16.2 → **17.6**,
prefill 117.5 → **119.7**. The 230M and 2.6B builds exist and were not benched
on a board; their ledgers are −5.9% and −8.5% of read per token, and the
reading above says the 230M (77% of its q4_0 bytes at cols 1024) should land
nearer the 350M's fraction of that and the 2.6B (73% at cols 2048) nearer the
1.2B's.

## What it did not cost

- **Alignment: nothing**, and by construction rather than by measurement —
  see the row-layout section above. q6_k's 210 had to be measured because it
  kept ggml's blocks whole; q4_0 does not.
- **A quantiser: there is none, deliberately.** `--type q4_0` is a passthrough
  for a Q4_0 GGUF and refuses in four places — a checkpoint source, a forced
  `--lmhead`/`--embed q4_0` on one, a GGUF tensor that would have to be
  quantized here, and (this is the new one) a GGUF that carries no Q4_0 at
  all, which the K rungs cannot get wrong but this one could: q4_0 takes
  Q6_K → q8_0 and F32 → f32 exactly as today, so nothing on the per-tensor
  path would have noticed. `check_carries` looks at the census instead.
- **A verify-chunk kernel: it has one.** q4_k was left on the panel at T ≤ 8
  because writing a third six-column kernel was a measurement that session
  had not made; q4_0's is `dot_q4_multi` with the min register deleted, so it
  is the same kernel and it got one.

---

# The reader count per file: three all-q6_k files now ship, and each wants three readers — 2026-09-17

Written before the edit. The per-type version above measured -0.86% and was
reverted, on a file that is 22% q6_k. The q6_k section's note that followed
it said the knob is per *file*, not per call site — a 100% q6_k file
(K2-Horizon-0.9B-Q6_K at `--type q6_k`) decoded **-5.59% at three readers**,
every run at 3 beating every run at 2 and at 4, with prefill flat as the
control. That was one file that did not ship. Today three do: the quantiser's
`--type q6_k` builds of Granite 4.0-350m (291.6 MB), Qwen3.5-0.8B (626.8 MB)
and Spark-X2.5-1.7B (1405.7 MB) are all-q6_k from bf16, and on syl-demo,
pre-warmed, `PN_GEMV_THREADS` alternated 2/3/3/2/2/3/3/2, decode ms:

| | readers=2 | readers=3 | |
|---|---|---|---|
| Spark-X2.5-1.7B | 8288.8 8380.6 8307.5 8342.4 | 7931.4 7878.8 7881.0 7858.4 | **-5.3%**, 4/4 |
| Qwen3.5-0.8B | 4053.5 4048.3 4048.6 4088.1 | 3987.8 3946.7 3940.7 3977.4 | **-2.4%**, 4/4 |

The same shape as K2's: q6_k's sub-block unpack is arithmetic bound at two
readers (4.68 ns of issue against a 3.94 ns budget, in the q6_k section), and
a third reader is more issue at a membw cost of 3% (13.4 -> 12.9 GB/s). Qwen
gains less because 37.8 MB a token of f32 recurrent state and a delta kernel
that is not a gemv sit outside the knob.

## The change

The loader sums the matrix bytes of the file by type once; when q6_k is at
least 90% of them the model carries `q6k_file = 1`. `pn_k_gemv_threads`
gains that flag; neon-dp answers `n_pool * 3 / 4` for a q6_k file and
`n_pool / 2` otherwise, ref/neon/avx2 ignore it as before, and
`PN_GEMV_THREADS` still overrides everything. Both callers in forward.c pass
the file's flag — including the Qwen delta site, because the measurement above
was taken with the env var, which set both. `pinfer bench` prints the count
it chose. A `q4_k` build with `wv`/`w_down` at Q6_K is 25-40% q6_k and stays
at two; the MiniCPM5 repacks are 22% and stay at two; so no other file moves.

## Predictions to falsify, on syl-demo

1. New binary at its default against `PN_GEMV_THREADS=2`, the three files:
   Spark about -5%, Qwen about -2.5%, Granite 4.0-350m unmeasured but the same
   sign. Prefill flat on all three (control).
2. Llama-3.2-1B (`q4_k`+im, 31% q6_k) prints `readers 2` and does not move.
3. Output identical: a different row split cannot change a float.

## Measured, syl-demo, 2026-09-17 14:24–14:35

New binary at its default (D) against `PN_GEMV_THREADS=2`, D/2/2/D/D/2/2/D,
page cache dropped and the file read once first, `--no-warm`, 49.9 → 66.4 C,
`throttled=0x0`, kcheck 0 failures. Decode ms; prefill is the control.

| | D (3 readers) | 2 readers | decode | prefill (control) |
|---|---|---|---|---|
| Spark-X2.5-1.7B | 7506.5 7898.8 7829.1 7811.2 | 8299.0 8283.0 8371.1 8300.2 | **−6.6% mean, 4/4** | 67.7–68.4 vs 67.5–68.4 tok/s |
| Granite 4.0-350m | 1695.4 1746.1 1717.7 1708.1 | 1883.1 1834.9 1838.2 1831.7 | **−7.0% mean, 4/4** | 333.4–335.8 vs 320.6–335.0 |
| Qwen3.5-0.8B | 4019.0 4062.0 4047.7 3935.5 | 4045.4 4059.1 4044.3 4086.0 | −1.0% mean, 2/4 | 149.1–156.0 vs 151.5–153.1 |
| Llama-3.2-1B (`q4_k`+im, control) | prints `readers 2`: 4749.8 4732.6 4736.0 4819.6 | 4733.8 4733.4 4790.7 4745.0 | 0.0% | flat |

Prediction 1 holds on the two files that are pure gemv, above what the env
sweep said (−5.3% → −6.6% on Spark: the sweep's first pair sat at a cooler
board). Qwen's gain is real in the sweep (−2.4%, 4/4) and within noise here
(−1.0%, 2/4): 37.8 MB a token of f32 delta state and the delta kernel are
outside the knob, and a 0.8B on a two-reader budget has less issue to
recover. Prediction 2 holds — a `q4_k`+im file is 31% q6_k and stays at two,
and its numbers are the same binary's two-reader numbers to the millisecond.
Prediction 3 holds: `pinfer logits --all` md5 identical at default, 2 and 3.

Kept. The rows: Spark 7.7 → **8.2 tok/s**, Granite 4.0-350m 35.4 → **37.4**,
Qwen 15.8 → **15.9** (medians of the four D runs; prefill unchanged).

---

# The K-quant converts: what an integer costs to make a float — 2026-09-17

Board: **pi5-8gb** (192.168.86.91; its hostname prints `pi5-4gb`, it is the
8 GB Rev 1.0 board). `performance`, `tests/membw` 13.84 / 13.31 / 13.00 /
12.40 GB/s at 1-4 readers, gcc 12.2, so `PN_PANEL_ASM` is **not** compiled in
here and every panel below is the intrinsic one. Two files:

| file | recipe | MB/token | readers | today |
|---|---|---|---|---|
| `granite-4.0-1b.pnf` | `--type q4_k --lmhead q6_k` + imatrix | 1068.7 | 2 of 4 | 75.8 pp / 10.3 tg |
| `granite-4.0-350m.pnf` | `--type q6_k` + imatrix | 289.2 | 3 of 4 (all-q6_k) | 328.7 pp / 37.4 tg |

## The census the brief did not have: the q4_k file is 45% q6_k

`pinfer info -v`, per layer: `wq`+`wk`+`wo`+`w_gate`+`w_up` = 14.75 MB of
q4_k, `wv`+`w_down` = 7.74 MB of q6_k, and the tied `embedding`/lm_head is
168.6 MB of **q6_k**. Over 40 layers that is 590.0 MB of q4_k against 478.2 MB
of q6_k — **55/45**, not "the q4_k file". It is 45% q6_k, which is under the
90% the reader-count policy wants, so it decodes on two readers, and
**q6_k on two readers is the arithmetic-bound one**: 4.68 ns of issue per 32
weights against a 3.94 ns two-reader budget (21% over), where q4_k is 2.78
against 2.70 (3% over). So the biggest arithmetic-bound block in this file is
the kernel the brief did not name.

The ledger for a decode step of this file, `max(bytes/BW(R), issue/R)` per 32
weights at R=2, using this board's 13.31 GB/s at two readers:

| | n(32-weight units) | memory | issue/2 | wall | |
|---|---|---|---|---|---|
| q4_k | 32.8 M | 1.352 ns | 1.390 | **1.390** | arithmetic, by 3% |
| q6_k | 18.2 M | 1.972 | 2.340 | **2.340** | arithmetic, by 19% |
| | | | matmul | **88.2 ms** | floor 80.3 ms |

**9% of this file's matmul is issue over the memory floor and 6.7 of the 7.9
ms is q6_k's.** That is the size of the prize and where it sits.

## `tests/isabench` on this board, and the one number that decides the shape

    sdot v.16b   0.500 cyc   movi v.4s,#0  0.281   add/orr/sub v.4s  0.500
    mla  v.4s    2.001       scvtf v.4s    2.001   fcvtl v.4s,.4h    2.001
    8 sdot + 8 scvtf  1.000 cyc/ins      8 sdot + 8 add  0.500 cyc/ins
    8 sdot + 8 mla    1.110               8 sdot + 8 ldrq 0.266

Two things fall out. **Integer multiply is as expensive as a convert** — 2.0
cycles, four times an ADD — so the obvious "fold the sub-block scale into the
int32 sum and convert once" is a wash before it is written, and it is not
attempted below. And **a convert costs four cheap ops**, which is what makes
the bias trick worth trying again: an integer with a known bound becomes a
float by ORing it into the mantissa of 2^23 and subtracting 2^23, which is
one ORR and one FSUB — 1.0 cycle against 2.0, and **exact**, so the logits do
not move and there is no perplexity gate to argue about.

Counting `dot_q6k_i8` per super-block: 142 ALU of which **9 are converts**
(4 SCVTF widening the sixteen int8 scales, 4 SCVTF on the four folded sums,
1 FCVTL on `d`), plus 76 ALU of unpack of which **16 are the `-32` bias**.
At 2 ops/cycle and 2 cycles a convert that is 66.5 + 18 = 84.5 cycles, and
the probe's 4.68 ns is 11.2 cycles per 32 weights = 89.9 per super-block, so
the count is good to 6%.

## Hypotheses, written before the edit

| | | |
|---|---|---|
| k1 | `dot_q6k_i8`'s four SCVTFs on the folded sums can be seeded away: `pn_fold4` sums four lanes, so a `vdupq_n_s32(1<<20)` seed instead of zero puts `1<<22` in the result for free, and ORR+FSUB then converts it exactly. **-4 cycles of 84.5** |
| k2 | `q6k_scales`' four SCVTFs likewise: EOR 0x80 turns the int8 scale into a uint8, and the widened lanes go through ORR+FSUB. **-3.5 cycles** |
| k3 | the `-32` of q6_k's value is 16 int8 SUBs per super-block per row; `sum((q-32)a) = sum(qa) - 32*sum(a)` moves it to the activation side, where a per-16 int sum computed once per matmul costs nothing. Four int32 ADDs replace sixteen int8 SUBs. **-6 cycles**. Decode only — in the panel the correction is per column and would cost more than it saves |
| k4 | k1+k2 in `dot_q4k_i8` (4 UCVTF on the scales and mins, 2 SCVTF on the sums) is **-6 cycles of 53.4** and takes q4_k under its own budget |
| k5 | `panel_gemm_q6k` pays its float epilogue twice per 32 weights because its unit is 16 weights. Factoring `xd` out of the pair — `(d_a*Sa + d_b*Sb)*xd` instead of `(d_a*xd)*Sa + (d_b*xd)*Sb` — drops one FMUL and one scalar load per 32 weights per column, 90 instructions to 82. NOT bit-exact; perplexity gated |
| k6 | the int32 fold (`sa*sc_a + sb*sc_b` in the integer domain, one convert instead of two) | **refuted before writing** by `mla v.4s` at 2.001 cycles: two MLAs cost exactly what the convert they save costs, and the block gets longer |

## What the board said, and the model above was wrong about converts

`tests/gemvbench` is the instrument for all of this: one decode step's
matmuls and nothing else, a pass a second, and on this file it reproduces to
0.4%. Medians of three passes at two readers, granite-4.0-1b, 1068 MB:

| build | ms | vs base | |
|---|---|---|---|
| base | **87.36** | | 12.23 GB/s |
| k1+k2+k3 | 85.31 | -2.3% | the first binary, and the whole 2.3% is k3 |
| k1+k3+k4, k2 out | 82.04 | | |
| k3+k4, k1 and k2 out | **81.57** | | k1 and k2 are worth *nothing* |
| **k3 + k4 + BIF** | **81.54** | **-6.7%** | 13.10 GB/s, memory floor 79.8 |

and the attribution, same window, medians of three:

| | ms | |
|---|---|---|
| base | 87.36 | |
| BIF unpack alone | 83.86 | **-4.0%** |
| k3 alone (+k4) | 84.69 | **-3.1%** |
| both | 81.54 | -6.7%, so they are additive |

**k1 and k2 are refuted, and the reason is the model at the top of this
section.** It priced a convert at four issue slots. `8 sdot + 8 scvtf` at
1.000 cyc/ins says something else: the eight SDOTs *hide completely* under
the eight SCVTFs, so converts sit on their own port at one per two cycles and
do not take general slots at all. A kernel is convert-bound only when
`2 * converts > other_ops / 2`, and q6_k's decode super-block has nine
converts against 133 other ops — 18 cycles of convert port against 66 of
vector issue. They were already free. Trading them for ORR+FSUB *adds* to the
side that is full, and the two changes cancelled to within the instrument.

Which leaves **the count of ordinary vector ops as the only lever**, and the
unpack is where they are: 76 of q6_k's 142.

### k7, which is where the decode win actually came from

Written after k1-k3 measured 2.3% and the reason was understood. **The AND
that masks a shifted `qh` to its two bits and the ORR that joins it to the
nibble are one bit-select against a constant 0x30.** gcc emits BIF, whose
destination is the nibble register — dead after — so the mask register
survives and nothing is copied. In the object file, `unpack_q6k_row`'s
super-block goes from `24 and + 16 orr` to `16 bif + 8 and`: **sixteen of
seventy-six instructions out**, and `dot_q6k_i8`'s unpack from 60 to 44.

### The two kept, on the engine's own clock

`pinfer bench`, ABBA x3, `--no-warm`, milliseconds, page cache dropped and
the file read once first. 46.1 → 59.3 C, `throttled=0x0`, 2400000 on every
reading, `membw` 13.85/13.30/13.00/12.41 to 13.84/13.24/12.88/12.48,
`tests/kcheck` 0 failures on both files.

| granite-4.0-1b | decode ms (6) | median | prefill ms (6) | median |
|---|---|---|---|---|
| base | 5950.3 6044.1 6074.6 6080.5 6088.8 6189.3 | **6077.6** | 6572.4 6583.2 6590.3 6615.9 6646.1 6649.9 | **6603.1** |
| k3 + k7 + k4 | 5638.5 5656.5 5677.6 5715.4 5715.9 5823.3 | **5696.5** | 6590.5 6660.4 6667.2 6712.9 6715.2 6741.8 | **6663.8** |
| by quad | -6.52 / -4.95 / -6.65% | **3/3** | +1.00 / +0.81 / +1.44% | 3/3 |

**decode 10.53 → 11.23 tok/s (+6.7%), prefill 77.54 → 76.83 (-0.9%),
score +4.70%.** Kept.

Bit-exact, and checked rather than argued: `pinfer ... --temp 0 -n 48
--draft 0` md5 identical on both files, which is 48 decode steps of the
changed kernel. Both changes are integer identities — `sum((q-32)a) =
sum(qa) - 32*sum(a)` and a bit-select for a mask-and-or — and `pn_cvt_bias`
is exact for every integer it is handed.

**The prefill -0.9% is real (3/3) and is not in any prefill code.** Every
prefill path in this binary is the same or shorter: `pack_q6k_panel` gets the
BIF unpack and measures -0.85% on the all-q6_k file, `pack_q4k_panel` gets
`pn_cvt_bias` and measures -1.1% over six pairs. What changed around it is
inlining: `q6k_act_bias` is a new call inside `pn_k_gemm_i8`, which LTO
inlines into `mm_worker` along with both panel loops. Marking it `noinline`
read 107.55 against 108.01 ms of the panel path where the base reads 107.77 —
inside an instrument whose outliers reach 130 ms, so it is not a claim. The
0.9% is recorded and not chased; at the objective's weights it costs 0.23%
against the decode gain's 5.0%.

## Hypotheses, settled

| | | |
|---|---|---|
| k1 | seed the fold away and convert the sums with ORR+FSUB | **refuted** — 82.0 against 81.9 ms. The converts were never on the critical port |
| k2 | the same for `q6k_scales`' four SCVTFs | **refuted** — same window, same nothing. Reverted |
| k3 | the -32 moves to the activation side, once per matmul | **held** — 87.4 → 84.7 ms, **-3.1%**, and exactly |
| k4 | `pn_cvt_bias` in the q4_k decode dot and the q4_k packer | **half held** — the packer is -1.1% of the panel path, 6/6 pairs; the decode dot is 82.1 against 82.0, 2/6 pairs, and was reverted |
| k6 | the int32 fold | **refuted before writing**, `mla v.4s` at 2.001 cycles |
| k7 | AND+ORR is one BIF against a constant mask | **held, and it is the whole win** — 87.4 → 83.9, **-4.0%**, additive with k3 |

## k5: q6_k's prefill panel pays its epilogue twice, and half of that is free

Written before the edit. `granite-4.0-350m` is all-q6_k and prefills 17%
under the same model built at q8_0 (338.7 against 395.4 tok/s), and the whole
of that is one count. Per 32 weights per column, the vector ops that are not
loads:

| | movi | sdot | scvtf | fmul | fma | total |
|---|---|---|---|---|---|---|
| `PN_PANEL_COL_Q8` | 1 | 8 | 1 | 1 | 1 | **12** |
| `PN_PANEL_COL_Q6` x2 units | 2 | 8 | 2 | 2 | 2 | **16** |

16/12 is +33% of the inner loop, and 17% of prefill is what that comes to
once the packer and everything that is not the panel is in the average.

**k5**: the activation's 32-weight block holds exactly two of q6_k's
16-weight scales, so both units multiply by the same `xd`. Factor it out -
`(da*Sa + db*Sb)*xd` for `(da*xd)*Sa + (db*xd)*Sb` - and one FMUL and one
scalar load go, 16 ops to 15. It is not bit-exact (`xd` multiplies the pair
once instead of each half), so it is perplexity gated.

### k5 measured: the panel takes it, the engine takes a third of it

`tests/gemvbench` at T = 64 over every matrix of granite-4.0-350m, four
threads, five passes each, alternating:

| | ms | |
|---|---|---|
| k3+k7+k4 | 104.18 104.29 104.31 104.57 104.85 | **104.31** |
| + k5 | 97.96 98.07 98.13 98.38 98.61 | **98.13**, **-5.9%**, 5/5 |

Perplexity, `--dump-nll` over the same 2048 positions, `nllcmp`:

| | difference | t | |
|---|---|---|---|
| granite-4.0-350m | **-0.46%** | **-2.12** | the *paired* form is the better one |
| granite-4.0-1b | +0.14% | 0.70 | indistinguishable |

The sign is not luck: three roundings per 32 weights instead of four, and the
pair's sum is accumulated before it meets `xd`. There is no quality to trade.

Engine, ABBA x3, base against k3+k7+k4+k5, granite-4.0-350m, 47.7 → 58.2 C,
`throttled=0x0`, `membw` 13.84/13.47/12.80/12.40 to 13.84/13.61/12.77/12.40:

| | prefill ms (6) | median | decode ms (6) | median |
|---|---|---|---|---|
| base | 1505.2 1506.4 1506.8 1507.2 1509.5 1513.8 | **1507.0** | 1657.8 1658.5 1660.4 1668.3 1701.7 1743.0 | 1664.4 |
| all four | 1480.0 1480.0 1480.5 1485.1 1488.4 1549.2 | **1482.8** | 1670.1 1673.0 1675.1 1680.8 1693.8 1761.1 | 1677.9 |
| | **-1.61%**, and the two ranges do not overlap | | +0.81%, inside a 5% spread | |

**-5.9% of the panel is -1.6% of prefill, because the panel is about a
quarter of this file's prefill** — 512 tokens is 128 GMAC of layer weights
against a measured 85 GMAC/s of whole-prefill throughput, so attention, the
norms, the activation quantiser and the packer are the other three quarters.
On granite-4.0-1b, where the q6_k tensors are `wv` and `w_down` and the
q6_k lm_head runs once per chunk rather than per token, k5 is a wash: prefill
6637.9 → 6680.7 ms and decode 5755.0 → 5679.6, both inside their spreads.

Kept: it is faster on the kernel it changes, 5/5, it is not worse on either
file, and the perplexity moves the right way.

## The thing this session did not change, and somebody should

**The reader count for an all-q6_k file was measured yesterday and the kernel
under it is not the same kernel today.** `pn_k_gemv_threads` answers
`n_pool * 3 / 4` for a q6_k file because q6_k's unpack was issue bound at two
readers — 4.68 ns against a 3.94 ns budget. k7 took sixteen instructions out
of that unpack. `tests/gemvbench` on granite-4.0-350m, one decode step's
matmuls, medians of three:

| readers | base | with k3+k7+k4+k5 | |
|---|---|---|---|
| 2 | 26.10 | **22.79** | -12.7%, and the memory floor at 13.47 GB/s is 21.5 |
| 3 | 24.22 | 24.25 | unchanged, as a memory-bound number should be |
| 4 | 26.42 | 27.46 | |

**The comparison has inverted.** Three readers beat two by 7.2% before and
lose to them by 6.0% now. The engine says the same, `PN_GEMV_THREADS=2`
against the binary's own default of 3, ABBA x3, prefill flat as the control:

| granite-4.0-350m | decode ms (6) | median | |
|---|---|---|---|
| default, 3 readers | 1671.2 1681.9 1693.4 1696.0 1696.1 1700.3 | **1694.7** | 37.8 tok/s |
| `PN_GEMV_THREADS=2` | 1570.4 1571.4 1572.7 1573.4 1575.1 1726.7 | **1573.1** | **40.7 tok/s** |
| by quad | -2.1 / -7.3 / -6.9% | **3/3** | **-7.2%** |

(the 1726.7 is the first B run of the window and the only reading over 1580.)

That is **7% of a decode token on every all-q6_k file that ships** —
Granite 4.0-350m, Qwen3.5-0.8B and Spark-X2.5-1.7B — and it is one predicate
in `pn_k_gemv_threads`. It is NOT in this branch: the reader-count policy was
settled in its own window this morning and is not this climb's to move. It
wants a window of its own, on the three files, and this section is the reason
to open one.

## Baseline against the branch, both files, one window each

granite-4.0-1b, ABBA x3, `--no-warm`, page cache dropped and the file read
once first. 48.8 → 61.5 C, `throttled=0x0`, 2400000 on every reading,
`membw` 13.84/13.31/12.87/12.42 to 13.82/13.33/12.92/12.49.

| | decode ms (6) | median | prefill ms (6) | median |
|---|---|---|---|---|
| `main` | 5964.1 5971.7 6003.8 6029.7 6059.5 6128.7 | **6016.8** | 6576.9 6581.0 6585.0 6589.2 6595.8 6638.6 | **6587.1** |
| `climb/kquant` | 5606.8 5621.0 5637.8 5643.7 5721.5 5741.6 | **5640.8** | 6581.7 6586.9 6596.9 6619.0 6632.1 6639.3 | **6608.0** |
| by quad | -7.21 / -5.24 / -5.67% | **3/3** | -0.04 / +0.70 / +0.02% | 1/3 |

**decode 10.64 → 11.35 tok/s, prefill 77.73 → 77.48, score +4.87%.** The
prefill column has gone back inside its own spread against the +0.9% the
first of the two commits read alone, which is what a layout effect does.

granite-4.0-350m, same discipline (the table under k5): **prefill 339.7 →
345.3 tok/s, decode 38.45 → 38.14, score -0.20%** — flat, and the decode
column is noise in a kernel k5 never reaches and k7 cannot help at three
readers, where the file is already memory bound. What that file actually
wants is the reader count, above, and that is 7%.


---

# The reader count per file, re-asked after the BIF unpack: two readers win again — 2026-09-17, 17:00

The climb section above ends by saying the all-q6_k policy had inverted under
it and deserved its own window. This is that window: pi5-8gb, the merged tree
(q4_0 + climb/kquant), page cache dropped and the file read once, `--no-warm`,
D/2/2/D/D/2/2/D where D is the binary's default of three readers and 2 is
`PN_GEMV_THREADS=2`, 48.8 → 63.1 C, `throttled=0x0`, kcheck 0 failures on
granite-4.0-350m, granite-4.0-1b and lfm2.5-350m first. Decode ms; prefill is
the control.

| | D, 3 readers | 2 readers | decode | prefill (control) |
|---|---|---|---|---|
| Granite 4.0-350m | 1709.1 1707.4 1671.6 1766.9 | 1651.0 1575.1 1579.7 1576.6 | **−6.9%, 4/4** | 344.9–346.4 vs 330.1–346.1 tok/s |
| Qwen3.5-0.8B | 3822.5 3819.8 3911.9 3980.9 | 3754.5 3656.8 3583.1 3601.4 | **−6.0%, 4/4** | 154.4–161.8 vs 158.5–161.1 |
| Spark-X2.5-1.7B | 7627.6 7577.4 7638.1 7583.1 | 7188.5 7186.7 7210.3 7082.7 | **−5.8%, 4/4** | 70.9–71.1 vs 70.5–71.2 |

Yesterday's measurement was right and today's kernel made it wrong: three
readers paid 3% of membw to buy issue slots q6_k's unpack needed, and the
unpack no longer needs them. **Reverted to two readers for every file.** The
`q6k_file` flag and the `bench` line stay, because this is the second time
the answer has flipped in two days and the next kernel change will ask again.

---

# Llama 3.2, 1B and 3B, on pi5-8gb: where the last six percent of decode is, and a prefill layout bug — 2026-09-23

Board: **pi5-8gb** (192.168.86.91, all-metal case; its hostname prints
`pi5-4gb`), EEPROM 2025-05-08, `performance`, gcc 12.2.0 (so no
`PN_PANEL_ASM`), tree `35d21fa`. `tests/membw` 13.85 / 13.29 / 12.83 / 12.48
GB/s at 1-4 readers. Files:

| file | recipe | MB/token | kv/token/position |
|---|---|---|---|
| `llama-3.2-1b.pnf` (841491072 B) | `q4_k --lmhead q6_k` + imatrix | 836.6 | 32.0 KB (16 x 8 kv x 64, fp16) |
| `llama-3.2-3b.pnf` (2118601984 B) | same | 2113.7 | 112 KB (28 x 8 kv x 128) |

## Baseline, and the ceiling redone

ABBA with the same binary on both sides (a same-file control, so the quad
deltas are the instrument's spread), page cache dropped and the file read
once, `--no-warm`, milliseconds for 512 prefill / 64 decode tokens.

| 1B, 13:36-13:41, 46.6 -> 59.3 C, 0x0 | decode ms (8) | median | prefill ms (8) | median |
|---|---|---|---|---|
| base | 4229.8 4237.1 4250.2 4265.1 4271.7 4282.7 4291.3 4299.0 | **4264** = **15.01 tok/s** | 4493.7 .. 4583.8 | **4518** = **113.3 tok/s** |
| quad deltas (control) | -0.14 / -0.47% | | +0.33 / -0.15% | |

| 3B, 13:41-13:45, 47.7 -> 60.9 C, 0x0 | decode ms (4) | median | prefill ms (4) | median |
|---|---|---|---|---|
| base | 10736.8 10742.0 10743.9 10832.2 | **10743** = **5.96 tok/s** | 12663.0 12675.0 12784.0 12842.3 | **12730** = **40.2 tok/s** |

README's 14.4 for the 1B is stale by 4%; the 3B row stands. Against the
two-reader membw of 13.29-13.37 GB/s (13.33 used below):

| | weights/token | floor | + KV read at the bench's position 512-576 | measured | of weights floor | of weights+KV floor |
|---|---|---|---|---|---|---|
| 1B | 836.6 MB | 62.8 ms | +17.4 MB at 4 readers -> 64.1 ms | 66.6 ms | **94.2%** | 96.2% |
| 3B | 2113.7 MB | 158.6 ms | +61 MB -> 163.5 ms | 167.9 ms | **94.5%** | 97.4% |

So the brief's 90% / 95% split is not today's: **both files sit at 94% of
the weight floor**, and the 1B's apparent gap was the README row. The KV
cache is not counted in "MB read per token" and at position 544 it is 2.1%
(1B) and 2.9% (3B) of the bytes.

## Where the 1B's 3.8 ms goes

Three instruments, same window discipline:

`tests/gemvbench` with a local type/shape filter, one decode step's matmuls
only, two readers, medians of 8:

| subset | MB | ms | GB/s | floor at 13.33 | over |
|---|---|---|---|---|---|
| all 113, barrier per matrix | 836.4 | 63.7 | 13.13 | 62.75 | +1.5% |
| all 113, **no** barrier | 836.4 | 62.95 | 13.29 | | +0.3% |
| lm_head (q6_k, 128256 x 2048) | 215.5 | 16.2 | 13.30 | 16.17 | 0 |
| rows 8192 (gate, up; q4_k) | 302.0 | 23.08 | 13.08 | 22.66 | +1.9% |
| rows 2048 (wq, wo q4_k; w_down q6_k) | 295.7 | 22.76 | 12.99 | 22.18 | +2.6% |
| rows 512 (wk q4_k, wv q6_k) | 23.2 | 1.98 | 11.7 | 1.74 | +14% |

and at 3 / 4 readers every subset is slower (all: 68.0 / 71.1 ms; q6_k alone
18.0 / 18.9 / 20.0 at 2 / 3 / 4). **The q6_k gemv is at the floor at two
readers, lm_head included**; the brief's suspicion that the q6_k head is
arithmetic bound predates the BIF unpack and no longer holds. The reader count
stays at two for both files: nothing measured wants three.

Decode position sweep (`PN_BENCH_PP` 8 / 512 / 1536, 3 rounds interleaved):
64.7 / 66.5 / 70.8 ms a token, so attention costs 3.6-4.2 us per cached
position, 2.0 ms at the bench's position, where its 17.4 MB would take 1.4 ms
at the four-reader membw.

A timing build (`clock_gettime` around each call of `llama_layer_fwd`, not
committed), `--draft 0`, per decode token:

| | ms | floor | over |
|---|---|---|---|
| wq wk wv | 4.81 | 4.57 | +0.24 |
| attention (store + pool run) | 2.13 | 1.40 (KV bytes) | +0.73 |
| wo | 3.23 | 2.83 | **+0.40** |
| gate, up | 23.28 | 22.66 | +0.62 |
| swiglu, 2 norms, 2 adds, rope | 0.44 | | |
| w_down | 16.90 | 16.51 | +0.39 |
| lm_head + final norm + embed row | 16.05 | 16.17 | 0 |
| | **66.8** | 64.1 | |

So the decode gap is barriers and stream ramps at matrix boundaries (~1.6 ms,
of which 0.8 ms is the barrier itself by the gemvbench pair above), attention
0.7 ms over its own byte floor, and 0.4 ms of elementwise work. There is no
kernel in this file standing more than 2% off its floor at two readers.

## Prefill, and the number that does not add up

The same timing build, per 64-token chunk of the 1B's prefill (8 chunks,
4518 ms, so 565 ms a chunk):

| | engine ms/chunk | `gemvbench` T=64, same matrices, 4 threads | |
|---|---|---|---|
| gate, up (cols 2048) | 262.3 | 245.5 | **+16.8, +6.8%** |
| wq wk wv wo (cols 2048) | 86.6 | ~71 | **+15.6, +22%** |
| w_down (cols 8192) | 153.2 | ~149 | +4, +3% |
| attention | 37.7 | | |
| swiglu | 13.3 | | |
| norms, adds, rope | 5.7 | | |

The panel is the same code in both and the bytes are the same, so a 7-22%
gap on the cols-2048 matrices and 3% on the cols-8192 one is not the kernel.
What differs is the activation's layout: gemvbench quantises each column at
stride `cols`; the engine at `c->xq_stride`, which is the model's widest
activation, 8192 on the 1B. A cols-2048 matrix's 64 columns then sit 8 KB
apart, and on the A76's 512 KB 8-way L2 (1024 sets of 64 B, a 64 KB period)
column t's line k lands in set `(128 t + k) mod 1024` - eight groups of 32
sets, **a quarter of the L2 for 128 KB of activation that the panel re-reads
for every four weight rows**, with the panel's weight stream and the output
competing for the same ways. At stride = cols the same 128 KB spreads over
every set. w_down's cols equal the stride, which is why it alone is close.

## Hypotheses, written before the edit

| | | |
|---|---|---|
| P1 | quantise the chunk's activations at the matmul's own width (stride `cols`) rather than the widest one. Bit-exact: the same bytes at different addresses. Predict prefill 565 -> ~535 ms a chunk on the 1B, **+5 to +6%**, the 3B (hidden 3072 at stride 8192, the same fold) by a similar amount, decode untouched (T = 1 has one column) |

### P1 measured: +4.4% and +5.0% of prefill, bit-exact

`pinfer logits --all`, `logits`, and 48 greedy tokens with and without the
drafter: md5 identical to the base binary on the 1B. `tests/kcheck` 0
failures. ABBA, base (A) against P1 (B), `--draft 0`, page cache dropped and
the file read once:

| 1B, 13:59-14:01, 47.2 -> 58.2 C, 0x0, membw 13.84/13.26/12.88/12.42 -> 13.83/13.30/12.94/12.45 | prefill ms (6) | median | decode ms (6) | median |
|---|---|---|---|---|
| base | 4489.8 4495.3 4507.7 4512.3 4521.7 4525.4 | 4510.0 = 113.5 tok/s | 4215.0 .. 4295.3 | 4235.2 |
| P1 | 4309.7 4314.1 4318.2 4320.9 4323.1 4331.4 | **4319.5 = 118.5 tok/s** | 4222.2 .. 4298.6 | 4239.1 |
| by quad | -4.11 / -4.39 / -4.08% | **3/3, ranges disjoint** | -0.09 / -0.82 / +1.13% | flat |

| 3B, 14:02-14:06, 48.3 -> 57.6 C, 0x0, membw 13.84/13.41/12.90/12.45 -> 13.85/13.24/12.93/12.44 | prefill ms (4) | median | decode ms (4) | median |
|---|---|---|---|---|
| base | 12703.7 12766.7 12816.7 12827.7 | 12791.7 = 40.0 tok/s | 10691.6 .. 10848.8 | 10725.4 |
| P1 | 12162.0 12181.5 12186.4 12345.1 | **12184.0 = 42.0 tok/s** | 10704.6 .. 10940.4 | 10745.2 |
| by quad | -4.41 / -4.36% | **2/2** | +0.18 / +0.49% | flat |

**Kept.** Score +1.0% (1B), +1.1% (3B). The timing build with P1 in it, per
1B chunk: gate+up 262.3 -> **250.4 ms** (gemvbench 245.5), wq/wk/wv 52.3 ->
49.7, wo 34.3 -> 32.1, w_down 153.2 -> 153.9. So the fold was most of the
gate/up gap and about a third of the q/k/v/o one; the rest of that (about 11
ms a chunk) is not the stride and is not chased here. Every file whose widest
activation is wider than its hidden size has had this - every llama-block
file in the fleet - so it is not a Llama result, only a Llama measurement.

## The rest of prefill, priced before choosing

The timing build with P1, per 512-token prefill of the 1B (4339 ms): gate+up
1981, w_down 1240, wq 257 (with its quantise), wk 64, wv 76, wo 257,
attention 302, swiglu 106, the activation quantiser 75 (inside the matmul
figures), norms/adds/rope 55. So the matmuls are 89%, and the one q6_k
matrix, w_down, is **27.6% of the MACs and 32% of the matmul time**. The
panel rates in `gemvbench` T=64: q4_k 140 GMAC/s, q6_k 121.

Three cheap probes, none of them kept:

| | | |
|---|---|---|
| O1 | the panel's output tile is written at `out_stride = rows`, so a 64-column chunk's 16-byte stores fold onto one L1 set (rows 8192: 32 KB apart); pad the stride | **refuted by probe**: `gemvbench` T=64 with the output stride padded by 16 floats, alternating, rows 8192: 123.2 123.2 122.9 122.7 against 123.5 123.3 123.6 123.8 ms; rows 2048: 103.8 103.9 104.2 104.0 against 103.7 103.7 103.8 103.8. Nothing. Not written |
| O2 | the chunk size: `gemvbench` over the layers at T = 32 / 64 / 128 reads 118 / 129 / 138 GMAC/s, so a fixed per-panel cost (the pack and the weight read) is about 9.5 columns' worth, 13% of a T=64 panel | **not pursued**: `PN_CHUNK` also sizes the sampler's undo ring, the light snapshot's reach, a window layer's ring and `ppl`'s `[PN_CHUNK][vocab]` logits (65 MB at 128 on a 128256 vocab, on boards with 512 MB). A policy with that reach is not a kernel climb's to move; recorded as the size of the prize |
| O3 | `pn_k_quantize_row_i8` is latency bound on its two scalar divides: 2.19 cycles a float single-threaded in L1 (`qbench`, scratch), so 27 of the quantiser's 75 ms a prefill are its own arithmetic | **not pursued here**: the ceiling is 0.4% of prefill; the other 48 ms are cross-core traffic on `xq`, which the divides do not touch |

## The convert, again, in the shape gcc 12 actually emits

`objdump` of this build's `mm_worker`: the q6_k panel loop seeds each SDOT
chain with `mov vN.16b, v7.16b` from a hoisted zero (eight per iteration) and
converts each 16-weight sum with SCVTF (eight per iteration, 2.0 cycles each
by isabench). h4 in the panel section refuted the 1.5 x 2^23 bias seed
against a **MOVI** seed, because it turns a free zero idiom into a real MOV;
gcc 12 already pays the MOV. `tests/isabench` on this board, the rows that
compare like with like:

| block (q4_1 panel, fp32 scales) | MAC/cycle |
|---|---|
| MOV seed + SCVTF (`PANEL fp32, MOV`) | 14.78 |
| MOV-from-constant seed + FSUB (`PANEL bias+fp32`) | **15.34, +3.8%** |
| MOVI seed + SCVTF (`PANEL fp32 scale`, gcc 14's asm path) | 15.97 |

| | | |
|---|---|---|
| P2 | q6_k panel: seed both SDOT chains of a 32-weight pair at 0x4B400000 and take 12582912.0f off with FSUB instead of two SCVTFs. Exact for \|sum\| < 2^22 (a 16-weight unit is at most 16 x 32 x 127 = 65024), so bit-identical. Two SCVTF of the pair's ~17 issue slots go. Predict the q6_k panel 151 -> ~142 ms a chunk in `gemvbench`, prefill **+1.5 to +2.5%** |
| P3 | the same in `PN_PANEL_COL` (q4_k, q4_1, q4_0; not the gcc-14 asm path, which has MOVI seeds and where h4 stands). One SCVTF of ~14 slots. Predict q4_k panel +2 to +4%, prefill **+1.5 to +3%** |

### P2 and P3 on the real kernels

Both bit-identical (the four hashes above match; kcheck 0 failures on both
files). gcc 12.2 emits exactly the intended shape in both: the seed becomes a
`mov` from a hoisted 0x4B400000 register where it was a `mov` from a hoisted
zero, and each SCVTF becomes one `fadd` of -12582912. `gemvbench` T=64, four
threads, whole matrices, three passes a build, builds alternating three times:

| | base (P1) ms | with the seed | |
|---|---|---|---|
| P2, q6_k (w_down + wv) | 150.53 150.64 150.58 / 151.15 150.61 150.84 / 151.47 151.20 151.13 | 152.03 152.16 152.30 / 151.79 151.67 151.68 / 152.04 152.12 152.00 | **+0.8%, 3/3: refuted, reverted** |
| P3, q4_k (the other five) | 313.58 314.26 313.68 / 316.73 314.05 313.87 / 314.18 313.88 314.04 | 308.31 307.68 307.26 / 308.69 308.14 307.82 / 307.39 307.32 307.33 | **-2.0%, 3/3, disjoint** |

The same substitution loses on q6_k and wins on q4_k, and why is not
established here: the q6_k loop's two converts each end a four-SDOT chain and
feed an FMUL/FMLA pair, the q4_k loop's one ends an eight-SDOT chain. Only
P3 goes forward to the engine.

### P3 on the engine's own clock: the kernel wins, the binary does not

ABBA, P1 (A) against P1+P3 (B), `--draft 0`, page cache dropped and the
file read once:

| | prefill ms, A (6) | B (6) | by quad | decode (control) |
|---|---|---|---|---|
| 1B, 14:19-14:21, 46.1 -> 58.2 C, 0x0 | 4319.2 .. 4339.8, median 4329.0 | 4324.9 .. 4337.0, median 4331.9 | +0.19 / +0.08 / -0.03% | -0.22 / -0.34 / -0.55% |
| 3B, 14:23-14:26, 47.7 -> 57.6 C, 0x0 (4 each) | median 12198.4 | median 12144.8 | -0.79 / +0.15% | -0.30 / +0.48% |

Flat. The timing build (the same kernels.c with timers in `arch/llama.c`)
says otherwise, three rounds alternating: total layer time 4328 / 4323 ->
4253 / 4277 ms, gate+up 1976 -> 1925 (-2.6%), wq and wo -4%. And the two
binaries side by side, prefill ms, three rounds:

| | round 1 | 2 | 3 |
|---|---|---|---|
| engine, P1 | 4317.8 | 4327.7 | 4315.5 |
| engine, P1+P3 | 4334.8 | 4353.6 | 4354.7 |
| timing build, P1+P3 | 4293.1 | 4279.5 | 4260.4 |
| timing build, P1 | 4338.3 | 4341.7 | 4342.6 |

**P3 is worth +1.5% of prefill in one link and -0.6% in another**, with
`panel_gemm` itself the same 80-instruction loop in both (its loop head sits
at 12 mod 64 in the fast one and 44 mod 64 in the slow one). A build with
`-falign-loops=64` did not settle it (P1 4328.5 4325.1 4335.6 against P3
4345.4 4300.7 4288.1). A change whose sign depends on where the linker put
something else is not a kernel win. **Reverted.** Recorded because the
next climb on this panel should expect the engine to disagree with
`gemvbench` by about this much, in either direction.

## The reader count on these files, on the engine's clock

`gemvbench` above already has three and four readers slower on every subset;
the engine agrees. P1 binary at its default (2 readers, A) against
`PN_GEMV_THREADS=3` (B), 1B, ABBA x2, 14:34-14:36, 47.2 -> 56.0 C, 0x0,
membw 13.84/13.34/12.88/12.45 -> 13.85/13.21/12.85/12.53:

| | decode ms (4) | median | prefill (control) |
|---|---|---|---|
| 2 readers | 4216.3 4242.4 4258.1 4264.7 | 4250.2 = 15.06 tok/s | 4324.1 |
| 3 readers | 4528.2 4567.4 4586.0 4603.3 | 4576.7 = 13.98 tok/s | 4319.2 |
| by quad | **+7.75 / +7.60%** | | -0.08 / -0.17% |

**Two readers stays**, for both files; the policy does not move.

## Output identity for P1 beyond Llama

P1 changes where every int8 activation lives, for every architecture, so
the hashes were taken wider than the two files being climbed. Base binary
against P1 on this board, `logits --all` over a 30-token prompt and 24 greedy
tokens: identical on qwen3.5-0.8b (qwen35), lfm2.5-350m (lfm2),
granite-4.0-350m (llama, all-q6_k), spark-x2.5-1.7b (spark) and
llama-3.2-3b. On the desktop's avx2 build: `embed` on
qwen3-embedding-0.6b, `rerank` on qwen3-reranker-0.6b and `logits --all` on
smollm2-135m, identical. `make check` passes.

## Where this leaves the two files

| | prefill | decode | of the weights floor | of weights + KV |
|---|---|---|---|---|
| 1B, 35d21fa | 113.3 tok/s | 15.01 tok/s | 94.2% | 96.2% |
| 1B, with P1 | **118.5** | 15.10 | 94.8% | 96.8% |
| 3B, 35d21fa | 40.0-40.2 | 5.96 | 94.5% | 97.4% |
| 3B, with P1 | **42.0** | 5.96 | | |

Decode is not in this file any more. What is left of a 1B token over its
byte floor is 1.0 ms of matrix-boundary ramps spread over 113 matrices (no
single matrix more than 2.4% off its own floor, and fusing the boundaries
was refuted as g2 and s1), 0.7 ms of attention over its KV read at position
544, and 0.65 ms of quantiser, SwiGLU, norms and adds. The only large lever
on decode is bytes, which is the quant choice, and at longer contexts the
fp16 KV cache (at position 1536 attention is 6.1 ms a token, 9%, against a
4.0 ms read).

Prefill, priced and not built, largest first:

1. **The chunk.** `gemvbench` over the layers reads 129 GMAC/s at T=64 and
   138 at T=128 (+6.7%), because the four-row pack and the weight read are a
   fixed cost per panel per chunk. See O2 for why that is not this climb's
   to change.
2. **Prefill attention** is 7% of the 1B's prefill (302 ms) at 28.5 GMAC/s,
   about a third of the fp32 FMA peak of four A76s: each (column, kv head)
   item reloads its queries per cached position and converts every K and V
   row from fp16 once per column. A blocked kernel (K and V converted once
   per chunk, a query x position register tile) is a new entry point in
   `kernels.h` and so in every backend; worth perhaps 3% of prefill.
3. **SwiGLU and the w_down quantiser** are memory bound together: the wide
   quantise costs 458 us a call against 120 us of its own arithmetic
   (`QPROF`, 128 calls, 58 ms a prefill), because it re-reads the 2 MB that
   SwiGLU (106 ms a prefill, 6.9 cycles an element in cache on its
   `vdivq_f32`) has just written. Computing silu(g)*u inside the quantiser
   saves the re-read, about 1% of prefill, at the cost of a new core op.
4. Anything under ~1.5% of prefill cannot be established on the engine's
   clock on this compiler, because P3 moved +1.5% in one link and -0.6% in
   another.

# Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B on pi5c: the objective is a batch, not a token — 2026-09-23

Board: **pi5c** (4 GB Pi 5, NVMe, all-metal case), EEPROM 2025-05-08,
kernel 6.12.25+rpt-rpi-2712 (16 KB pages), `performance`, **gcc 12.2.0
(Debian 12.2.0-14+deb12u1)**, so no `PN_PANEL_ASM`. Tree `16beb7e`.
`tests/membw` 13.83 / 13.35 / 12.80 / 12.31 GB/s at 1-4 readers. Files, both
llama arch, q8_0 throughout (`--lmhead q8_0`), 28 layers, hidden 1024, 16 q
heads / 8 kv heads of 128, intermediate 3072, tied embedding:

| file | bytes | serves |
|---|---|---|
| `qwen3-embedding-0.6b.pnf` | 636795456 | `pinfer embed`, `/v1/embeddings`: `pn_embed`, last-token pooling |
| `qwen3-reranker-0.6b.pnf` | 636795776 | `pinfer rerank`, `/v1/rerank`: `pn_forward_rows`, two lm_head rows |

## The objective, chosen before measuring

Neither file ever decodes. `pn_embed` resets the context, runs the whole input
through `pn_prefill` in `PN_CHUNK` = 64 column chunks, and final-norms the
last position; `pn_forward_rows` does the same from wherever the shared
rerank head left the context and dots two lm_head rows. So `pinfer bench`'s
decode number measures a path these files never take, and its 512-token
prefill is one clean multiple of the chunk where real inputs are not. What a
user waits for is a whole request, and the three a RAG user actually makes
are different shapes:

| | workload | why this shape |
|---|---|---|
| **E1** index | `pinfer embed --file`, 24 passages of this tree's README prose, 850-1100 chars each, 7450 tokens (~310 a passage, so 4 full chunks + a 54-column tail) | building the index: throughput over typical RAG chunks (256-512 tokens) |
| **E2** query | `pinfer embed`, 16 questions with the file's own instruction prefix, 446 tokens (~28 each, one short chunk) | the latency a user sees per question; one chunk shorter than 64, so the per-call costs (weights re-streamed from DRAM, pool barriers, the tail) weigh most here |
| **R1** rerank | `pinfer rerank --query`, one query against 20 of the same passages, 7811 tokens of which 6403 fed (the ~70-token head is reused) | the reranker's real call: a head once, then a ~320-token tail per document |

Measured on the command's own clock (the line it prints: model load and
page-cache warming excluded, per-input tokenise, forward, pool and output
included). The CLI and the server run the same `pn_embed` / `rerank_one`
loop per input, so this is the server's number minus HTTP and JSON. Reported
as ms and as tok/s at those lengths, which is the second number the brief
asks for: prefill throughput at ~310 and ~28 tokens, not at 512.

**Score**: the three wall times, each compared paired (ABBA, same window,
page cache dropped, both files read once per quad). A change is kept if it
moves E1 or R1 by more than the quad spread without costing E2, or E2 without
costing the others. `tests/kcheck` must pass; output hashes (`embed` on the
embedder, `rerank` on the reranker, `logits --all` on a llama chat file)
decide whether a change is bit-exact; if it is not, `tests/embedcheck.py`,
`tests/rerankcheck.py` and `tests/stsbcheck.py` against the fp32 checkpoint
decide whether it is kept.

A trial run of the three before any window, to size them: E1 31688 ms
(235 tok/s), E2 1732 ms (108 ms a query, 258 tok/s), R1 30481 ms (1.52 s a
document, 210 tok/s fed). Two things already show: E2's short chunk runs
*faster* per token than E1's full ones, and a two-token `embed "hello"` takes
47.9 ms, which is the weights streamed once at four readers (~440 MB of layer
weights at 12.3 GB/s = 36 ms) plus 12 ms of everything else.

## Baseline, one window, same binary on both sides

`abwl.sh`: per quad the page cache dropped, both files read once, then the
three workloads for binary A, B, B, A. A and B are copies of one build, so
the quad deltas are the instrument's own spread.

| 15:42-15:51, 47.7 -> 63.7 C, 0x0, membw 13.83/13.31/12.83/12.35 -> 13.84/13.37/12.86/12.44 | ms (8 runs) | median | per item | tok/s | control quad deltas |
|---|---|---|---|---|---|
| E1, 24 passages, 7450 tokens | 31244 .. 31629 | **31384** | 1308 ms a passage | **237.4** | -0.87 / +0.05% |
| E2, 16 queries, 446 tokens | 1708 .. 1788 | **1712** | 107.0 ms a query | **260.5** | -0.18 / -2.16% |
| R1, 20 documents, 6403 fed | 29592 .. 29897 | **29652** | 1483 ms a document | **215.9** | +0.15 / +0.24% |

So a change has to clear about 1% on E1 and R1 and about 2% on E2.

## Where a passage goes

A timing build (`clock_gettime` around every op of `llama_layer_fwd`, and
around the three phases of `attn_worker` on pool thread 0; not committed),
E1 and eight of E2's queries:

| | E1, 7450 tokens: ms | % | E2, 8 queries, 228 tokens: ms | % |
|---|---|---|---|---|
| wq (with the q/k/v quantise) | 2994 | 9.5 | 103.5 | 11.9 |
| wk, wv | 1503 + 1504 | 9.6 | 52.0 + 51.1 | 11.9 |
| **attention** | **6741** | **21.5** | 28.6 | 3.3 |
| wo | 3158 | 10.1 | 109.5 | 12.6 |
| gate, up | 4480 + 4448 | 28.5 | 154.2 + 151.2 | 35.0 |
| swiglu | 680 | 2.2 | 15.5 | 1.8 |
| w_down | 4982 | 15.9 | 180.7 | 20.7 |
| norms, q/k norm, rope, adds | 896 | 2.9 | 26.9 | 3.1 |

The matmuls run at **139 GMAC/s** on E1 (wk: 1M MACs a token x 28 layers x
7450 tokens in 1503 ms), which is the panel's rate in `gemvbench` on the
Llama section's q4_k. Attention does not: at ~310-token passages it is
16 heads x 128 x 2 x ~155 positions = 0.64M MACs a token a layer, 132 GMAC
over E1, in 6741 ms: **19.6 GMAC/s, a quarter of the 77 GMAC/s fp32 FMA peak
of four A76s at 2.4 GHz**. Inside it, on pool thread 0: scores 3009 ms,
softmax 330, accumulate 3115, the K/V store 207.

Why, from the kernel: Qwen3 has **two** query heads per kv head. A work item
is one (column, kv head) and hands `pn_k_attn_scores_n` G = 2 rows, so every
K element converted from fp16 feeds two FMAs, and the two rows' four
accumulator chains are sixteen FMAs deep at four cycles each: 64 cycles a
position for 256 MACs, latency bound. `pn_k_attn_accum_n` at G = 2 does two
FCVTLs and two loads for every eight FMAs. The Llama section priced this at
7% of a 1B's prefill with G = 4; at G = 2, head_dim 128 and a hidden size
of only 1024, it is a fifth of these files' work.

## Hypotheses, written before the edit

| | | |
|---|---|---|
| A1 | prefill attention, in core: a work item becomes (a block of CB columns, one query head) rather than (one column, one kv head). The CB columns' query rows for one head are `q_stride` apart and their output rows `n_heads*head_dim` apart, both uniform, so the existing `pn_k_attn_scores_n` / `pn_k_attn_accum_n` take all CB as their G with no gather and no new entry point: every K and V element converted feeds CB rows, and CB independent chains replace two. The positions the later columns of a block see beyond the first one's (at most CB-1) go through the same two kernels in a triangle of one-position calls. Bit-exact by construction: each score is its own dot, the row max is a max over the same set, and every output element takes the same FMAs in the same ascending position order. Decode (T = 1) and windowed layers keep the old item. Predict at CB = 8: scores and accumulate each ~1.6x faster, attention 6.7 -> ~4.3 s of E1, **E1 and R1 -7%**, E2 about -1% |
| A2 | the last layer of a pooled forward (`pn_embed`, `pn_forward_rows`) needs every column's K and V but only the last column's output. Predict ~3% of E1/E2/R1 (13 of a layer's 15M MACs a token, of 28 layers), less the one-column stream of that layer's weights (~1 ms a call). Not built until A1 is settled; it changes arch code |

### A1 measured: E1 -7.1%, R1 -9.9%, bit-exact

Output identity, base (`16beb7e`) against A1: `embed` over six passages and
over three short inputs, `rerank --json` over five documents, and
`logits --all` over 1500 bytes of prose on minicpm5-1b, md5 identical on
this board; the same four on the desktop's avx2 build (with smollm2-135m
for the logits). `tests/kcheck` 0 failures. ABBA, base (A) against A1 (B):

| 15:58-16:07, 51.6 -> 64.8 C, 0x0, membw 13.84/13.45/12.90/12.45 -> 13.85/13.40/12.92/12.45 | base ms (4) | A1 ms (4) | by quad | |
|---|---|---|---|---|
| E1, 7450 tokens | 31163 31206 31420 31507, med 31313 = 237.9 tok/s | 29043 29046 29135 29325, **med 29090 = 256.1 tok/s** | -7.18 / -6.78% | **-7.1%** |
| E2, 446 tokens | med 1713.2 | med 1715.9 | +0.25 / +0.09% | flat |
| R1, 6403 fed | 29591 29607 29635 29742, med 29621 = 216.2 tok/s | 26596 26646 26724 26786, **med 26685 = 239.9 tok/s** | -10.33 / -9.61% | **-9.9%** |

R1 gains more than E1 because every document's tail attends from position
~70, behind the shared head. E2 does not move: 28 positions of a query are
3% of its time before and after.

The block width, on the timing build (attention ms over E1, two rounds,
alternating):

| PN_ATTN_CB | 4 | **8** | 16 | 8, accumulate in fours |
|---|---|---|---|---|
| attention | 4812 / 4876 | **4341 / 4358** | 8619 / 8707 | 4462 / 4471 |

Eight, where `pn_k_attn_scores_n` holds sixteen accumulators; at sixteen
rows it holds thirty-two plus the converted K and spills, and attention is
slower than before A1. Splitting the accumulate into two four-row calls,
which keeps its accumulators out of the spill `PN_ACC_DB` warns about,
reads the V run twice and loses 2.7%. **Kept at CB = 8.** Attention on E1
6741 -> 4350 ms (-35%), 19.6 -> 30 GMAC/s.

### Not built: A2, and what is left for these two files

The brief changed scope here, to the llama arch as the chat models use it.
Priced, for whoever returns to the embedders:

- **A2**, the pooled forward's last layer on one column (hypothesis above):
  ~3% of E1, E2 and R1. It needs `pn_attn` to store T columns of K/V but
  attend only the trailing ones, and the layer body to know which layer is
  last, so it touches every arch that has attention; the same trim applies
  to a chat prompt's prefill (only the last column's logits are read), where
  on a 16-layer 1B it would be worth up to ~5%, which is the better reason
  to build it.
- After A1, E1 is matmuls 79%, attention 15%, the rest 6%. The matmuls run
  at the panel's own 139 GMAC/s, so what is left there is the chunk (O2 in
  the Llama section) and the q8_0 panel itself.
- E2's 28-token query is 92% matmul at 125 GMAC/s against E1's 139: at
  T = 28 the 440 MB of layer weights (36 ms at four readers) are streamed
  per query and only partly hidden behind 90 ms of arithmetic.

# The llama arch as the chat models use it: MiniCPM5-2B, K2-Horizon-0.9B, MiniCPM5-1B on pi5c — 2026-09-23

The same board and compiler as the section above (pi5c, gcc 12.2.0, no
`PN_PANEL_ASM`), tree `8c2a4e1` (A1 above on top of `16beb7e`). The brief
moved here from the embedders: a pass over `arch/llama.c` as the chat files
run it, looking for what these files do that Llama-3.2 does not. Objective
back to the skill's: `pinfer bench --no-warm --draft 0`, 512 prefill and 64
decode tokens, score `prefill^0.25 * decode^0.75`, ABBA with the page cache
dropped and the file read once per quad.

| file | bytes | layers | hidden | heads / kv x head_dim (G) | FFN | head | bytes read a decode token |
|---|---|---|---|---|---|---|---|
| `minicpm5-2b.pnf` | 1559302144 | 42 | 2048 | 16 / 2 x 128 (8) | 6144 | untied, q6_k | 1405.1 MB |
| `k2-horizon-0.9b.pnf` | 665053056 | 28 | 1536 | 32 / 8 x 64 (4) | 5120 | untied, q6_k | 607.6 MB |
| `minicpm5-1b.pnf` | 686040000 | 24 | 1536 | 16 / 2 x 128 (8) | 4608 | untied, q6_k | 569.8 MB |

All three are Q4_K_M GGUF repacks with the same per-role types as the
Llama-3.2 files: wq, wk, wo, w_gate, w_up q4_k; wv, w_down and lm_head q6_k.
What differs from Llama-3.2 is shape, not code: no file here takes a branch
of `arch/llama.c` that Llama-3.2 does not. MiniCPM's muP scalars
(scale_emb, scale_depth, dim_model_base) are folded into the weights by the
converter, so they cost nothing at run time; K2-Horizon-0.9B records no
`norm_groups` (the grouped RMSNorm is the 3.7B's), `qk_norm` is off on all
three and every head is untied. The shapes that are new: hidden 1536 (six
q4_k super-blocks a row, 864-byte rows), a q_dim wider than hidden on both
MiniCPM5 files (wo is 2048 columns into 1536 or 2048 rows), eight query
heads per kv head on MiniCPM5, and kv matrices of only 256 rows.

## A1 on these files, and A1b

A1 changes the prefill attention item for every llama-block file, so the
first window here is `16beb7e` (A) against A1 (B), three quads a file,
16:20-16:27, 46.6 -> 61.5 C, 0x0, membw 13.84-13.85 / 13.27-13.48 /
12.84-12.96 / 12.38-12.51:

| | prefill ms, A | B | by quad | decode ms, A | B | by quad |
|---|---|---|---|---|---|---|
| minicpm5-2b (G 8) | 8533.5 = 60.00 tok/s | 8594.6 | **+1.14 / +0.90 / +0.62%** | 7300.1 = 8.77 tok/s | 7276.2 | +0.43 / -1.30 / +0.53% |
| k2-horizon-0.9b (G 4) | 4090.0 = 125.18 | 4093.1 | -0.80 / -0.24 / +0.18% | 3313.8 = 19.31 | 3325.4 | +0.85 / +0.13 / +1.12% |
| minicpm5-1b (G 8) | 3101.8 = 165.07 | 3123.4 | **+0.76 / +0.62 / +0.67%** | 2940.6 = 21.76 | 2962.7 | +1.72 / -1.34 / +0.57% |

Decode cannot see A1 (T = 1 keeps the old item), so its column is this
window's control: about 1.5% of quad spread. Prefill says the block does
nothing at G = 4 and costs 0.7% at G = 8, which is what the chain count
predicts. Eight query heads per kv head already hand the old item eight rows
and sixteen accumulator chains; a block only adds its triangle of
one-position calls and a K run re-read per head. G rows keep 2G FMA chains
in flight and the A76 wants eight (two pipes, four-cycle latency), so a
group under four is latency bound and a group of four or more is not.

| | | |
|---|---|---|
| A1b | the block only where the old item is latency bound: `n_heads / n_kv_heads < 4`. Qwen3 (G 2) keeps A1's gain, MiniCPM5 and K2 take the old item (their binaries' attention is then the base's line for line), and Llama-3.2-3B (G 3), the one shipping file in between, should gain | **kept**. Llama-3.2-3B on this board, `16beb7e` (A) against A1b (B), 16:32-16:37, 47.2 -> 59.8 C, 0x0: prefill 12156.3 -> **11925.2 ms (42.12 -> 42.93 tok/s, -1.90%, quads -2.18 / -2.00 / -1.45)**, decode 10725.2 -> 10758.9 (+0.31%, control). Embed and rerank hashes unchanged from A1 on avx2 |

## Where a token goes, engine against instrument

The timing build (per-op `clock_gettime` in `llama_layer_fwd`, the head
timed in `pn_forward`; A1b in it, not committed), one `bench` each, against
`tests/gemvbench` with a local name filter (the untied embedding is not a
decode read and is left out), two readers, medians of nine, 16:38-16:45,
all 0x0. Decode, ms a token:

| | minicpm5-1b engine | gemvbench | floor | k2-0.9b engine | gemvbench | floor | minicpm5-2b engine | gemvbench | floor |
|---|---|---|---|---|---|---|---|---|---|
| wq | 3.53 | 3.42 | 3.19 | 3.95 | 3.98 | 3.71 | 7.76 | 7.75 | 7.43 |
| wk + wv | 1.01 | 1.03 | 0.89 | 2.15 | 2.23 | 2.07 | 2.21 | 2.46 | 2.07 |
| wo | 3.41 | 3.44 | 3.19 | 3.95 | 3.91 | 3.71 | **8.32** | 7.76 | 7.43 |
| gate + up | 14.85 | 14.94 | 14.34 | 19.69 | 19.18 | 18.59 | 44.91 | 45.04 | 44.61 |
| w_down | 9.23 | 9.10 | 8.81 | 11.50 | 11.63 | 11.42 | 27.96 | 27.73 | 27.41 |
| lm_head (+ final norm) | 12.40 | 12.41 | 12.34 | 6.09 | 6.11 | 6.08 | 16.28 | 16.55 | 16.45 |
| **attention** | **2.19** | | 1.08 (13.4 MB KV) | **3.65** | | 2.52 (31.2 MB) | **3.60** | | 1.89 (23.4 MB) |
| swiglu, norms, adds, rope | 0.52 | | | 0.60 | | | 0.82 | | |

(floors: bytes / 13.33 GB/s two-reader membw; KV at the bench's positions
512-576, at the four-reader 12.4, since attention runs on the whole pool.)
Every matmul role is within 1-4% of its floor and the engine within 1% of
`gemvbench` on the same matrices, except MiniCPM5-2B's wo at +7%; the q6_k
roles (wv, w_down, lm_head) are no further off than the q4_k ones, so the
q6_k gemv at two readers is not where these files lose. Against the floor
of weights plus KV at 13.33 GB/s, the bench's decode (A above) is 95.2% (1B), 92.5% (K2), 94.0% (2B). What
Llama-3.2 did not show is **decode attention at 1.7-2.1x its KV read**: 1.1
to 1.8 ms a token. MiniCPM5 has two kv heads, so decode splits each head's
eight query heads over two items (G = 4 each) and two cores walk the same K
and V; the loop is issue bound at that size, not DRAM bound.

Prefill, ms of 512 tokens: attention is 356 of 3163 (11.3%, 1B), 532 of 4224
(12.6%, K2) and 622 of 8658 (7.2%, 2B), at 36, 28 and 36 GMAC/s. The panels
run at 121-133 GMAC/s (q4_k gate 133, q6_k w_down 121, on the 1B).

The accumulate kernel's frame says why G = 8 is slow: `pn_k_attn_accum_n`
has 283 q-register loads and stores against the stack in this binary. At
`PN_ACC_DB` 16 a group of eight holds 8 x 4 = 32 accumulators, all of the
register file before the converted V row, and the comment at `PN_ACC_DB`
already records that 32 spill.

| | | |
|---|---|---|
| K1 | the accumulate at G >= 8 with a head_dim slice of 8 rather than 16: sixteen accumulators, no spill, the V row walked sixteen times per chunk from L1 instead of eight. Bit-exact (the slice only partitions d; every element takes the same FMAs in the same order). Predict prefill attention -15 to -25% on MiniCPM5 (old item, G 8) and on Qwen3 (A1's block of 8): prefill +1.5% (1B, K2 unaffected at G 4), E1 +2%; decode unaffected (G 4 after the split) |

**K1 measured: the kernel moves, the engine does not. Reverted.** `kcheck`
0 failures; the spill count in `pn_k_attn_accum_n` drops 283 -> 233 q
loads/stores (G = 16 keeps the rest). Timing build, two rounds alternating:
MiniCPM5-1B prefill attention 355.4 / 355.9 -> 340.3 / 338.8 ms (-4.5%),
Qwen3-Embedding E1 attention 4346 / 4385 -> 4271 / 4238 ms (-2.5%): a
quarter of what the spill story predicted, so the accumulate at G = 8 was
not mostly its spills. ABBA, A1b (A) against K1 (B), minicpm5-1b, four
quads, 16:44-16:46, 52.7 -> 60.9 C, 0x0: prefill 3114.7 -> 3117.9 ms
(+0.10%; quads +0.02 / -0.07 / +0.16 / +0.11), decode -0.19% (control).
Fifteen milliseconds of a 3.1 s prefill is under what this compiler's link
layout moves by itself (the Llama section's P3), and the engine says zero.

## Decode attention: issue, not bytes

The timing build with the three phases of `attn_worker` timed on pool
thread 0, one bench each (ms over 64 decode tokens / over the 512-token
prefill):

| | decode: scores | softmax | accum | prefill: scores | softmax | accum |
|---|---|---|---|---|---|---|
| minicpm5-1b (decode G 4 after the split, prefill G 8) | 54.8 | 8.3 | 58.1 | 161.8 | 27.9 | 160.5 |
| k2-horizon-0.9b (G 4) | 87.8 | 19.0 | 89.3 | 245.4 | 65.3 | 216.0 |
| minicpm5-2b (decode G 4, prefill G 8) | 96.2 | 14.6 | 102.8 | 284.2 | 48.7 | 284.6 |

MiniCPM5's two kv heads made it look as though decode attention paid its
KV read twice (two items per kv head on two cores). A probe says no: the
timing build with the head split turned off (one item per kv head, G = 8,
two cores) takes scores 54.7 -> 86.5 ms and accumulate 58.5 -> 91.1, 1.57x
the time for twice the rows on half the cores, and decode attention
132 -> 197 ms. If the duplicated stream were the cost, halving it would have
paid. So a decode attention item is issue bound: 4 rows x 544 positions x
128 = 279k MACs in 35.6 us, 3.3 MACs a cycle on a core that issues eight.
A scheme that splits the scores by position and the accumulate by head_dim
(bit-exact, each byte read once) would buy the conversion amortisation of
G = 8 on four cores, about 0.3 ms a token after its two extra barriers:
priced, not built.

The scores loop at G = 4, head_dim 128 is where the issue goes: each row
has two accumulator chains sixteen FMAs deep, eight chains in all, so a
position costs 64 cycles of FMA latency against about 50 of issue, and the
out-of-order window (the next position's ~190 instructions) cannot cover it.

| | | |
|---|---|---|
| Q1 | scores for G <= 4: two cache positions per iteration. Each position keeps its own two chains in the same order, so every score is the same float, bit-exact, but sixteen chains are in flight instead of eight and each query load feeds two positions' FMAs. Predict scores -25 to -35% on G 4 (MiniCPM5 and K2 decode, K2 and Llama-1B prefill), decode +0.5-1% (K2 most), K2 prefill +1-2% |

**Q1 measured: bit-exact, and the wrong side of zero where it matters most.
Reverted.** `kcheck` 0 failures; `logits --all` and 32 greedy tokens md5
identical on k2-horizon-0.9b, minicpm5-1b and llama-3.2-3b. Timing build,
thread-0 scores ms, two rounds alternating, both rounds agreeing to 1%:

| | decode scores, base | Q1 | prefill scores, base | Q1 |
|---|---|---|---|---|
| minicpm5-1b (decode G 4, head_dim 128) | 54.8 | **49.9 (-9%)** | 162.9 (G 8, untouched) | 162.1 |
| k2-horizon-0.9b (G 4, head_dim 64) | 100.7 | **120.7 (+20%)** | 246.2 | **338.6 (+38%)** |

At head_dim 64 the loop is fully unrolled (`GCC unroll 8`, load-bearing for
the one-position body per h4), and with two positions in it the eight query
vectors per row stop fitting beside sixteen accumulators. At 128 it gains
9% of scores, which is 0.08 ms of a 46 ms MiniCPM5-1B token: below anything
the engine's clock resolves. The latency story was right in direction and
small in size.

## The last layer of a prompt

What a chat prompt's prefill reads when it is done is one column: the last
position's final hidden state, for its logits. Every layer below the last
has to run every column, because the next layer's K and V come out of it;
the last layer's K and V are needed (the next token attends to them) but its
q, attention, wo and FFN matter only for the column that is read, and for a
chunk that is not the prompt's last, for no column at all. On these files
that is 13 of a llama layer's 15 matmul shares (all but wk and wv) of one
layer in n_layers.

| | | |
|---|---|---|
| T1 | `pn_prefill` tells the chunk how many trailing columns its caller reads (1 for the last chunk, 0 before it); the llama layer body, on the last layer, runs attn_norm, wk, wv, the k norm and rope over all T columns and everything else over only those; `pn_attn` gains a form that stores T columns of K and V and attends only the trailing ones. `pn_forward` with `all`, `pn_forward_logprobs` and every other arch keep every column. Bit-exact if the gemv (T = 1) and the panel produce the same float for a column, which `backend/ref` defining the int8 paths for both is supposed to guarantee; the hashes decide. Predict prefill -3.4% (MiniCPM5-1B, 24 layers; wk+wv are 1.4 of the layer's ~37 matmul-ms), -3.0% (K2, 28), -2.0% (MiniCPM5-2B, 42), and E1 / R1 / E2 on the embedders -2.5 to -3% (28 layers). Decode untouched (T = 1 keeps its one column) |

### T1 measured: prefill -3.7 to -4.6% on the chat files, -3% on the embedders; last-bit rounding on one column

**Not bit-exact everywhere, and why.** `logits` (the last position, which is
the trimmed path), `logits --all` (untrimmed) and 24 greedy tokens: md5
identical to A1b on minicpm5-1b and k2-horizon-0.9b on this board and on
smollm2-135m and llama-3.2-1b on avx2. They differ on llama-3.2-3b's last
logits and on the Qwen3 embed and rerank outputs, because the one kept
column now goes through the decode gemv where it went through the panel, and
on some shapes those two round the last bit differently. How far apart,
this board, A1b against T1:

| | | |
|---|---|---|
| embed, the 24 E1 passages | max abs diff 9e-8 on unit vectors, min cosine 1.0000000000 | q8_0 against fp32 is 0.9985-0.9994 |
| rerank, the 20 R1 documents | max score diff 7.1e-8, same order | q8_0 against fp32 is 6e-4 |
| llama-3.2-3b, last position, top 50 | same ids, same order, max logit diff 4e-6 on logits near 20 (1-2 ulp) | |
| qwen3-reranker as an LM, top 50 | same, 6e-6 | |

`ppl --dump-nll` cannot see this (it runs `pn_forward_logprobs`, which keeps
every column), and a paired t over differences of 1e-7 is not a test of
anything, so the table above is the quality record: three to four orders
below the quantisation the files already carry, and the same arithmetic a
one-token decode of the prompt's last position would have used.
`tests/kcheck` 0 failures, `tests/snapcheck` on smollm2-135m and
spark-x2.5-1.7b ok (the last layer's K and V still land for every position),
`make check` passes.

ABBA, A1b (A) against T1 (B), three quads a file, 17:06-17:13, 51.6 -> 62.6
C, 0x0, membw 13.83-13.85 / 13.30-13.47 / 12.74-12.98 / 12.43-12.55:

| | prefill ms, A | B | by quad | decode ms, A | B | by quad | score |
|---|---|---|---|---|---|---|---|
| minicpm5-1b | 3141.4 = 162.98 tok/s | **2998.6 = 170.75** | -6.52 / -3.68 / -4.82% | 2951.4 | 2976.8 | +1.64 / +2.54 / +0.38% | +0.52% |
| minicpm5-1b, again, five quads, 17:21-17:23 | 3118.0 = 164.21 | **3002.9 = 170.50** | -4.51 / -3.96 / -3.50 / -3.41 / -4.04% | 2952.2 | 2951.1 | -0.96 / +0.09 / +0.64 / -1.53 / -0.29% | **+0.97%** |
| k2-horizon-0.9b | 4129.2 = 123.99 | **3970.6 = 128.95** | -4.21 / -3.92 / -3.83% | 3319.6 | 3328.4 | +0.19 / +0.19 / +0.23% | **+0.78%** |
| minicpm5-2b | 8542.3 = 59.94 | **8388.6 = 61.04** | -2.07 / -1.59 / -1.86% | 7239.8 | 7293.5 | +0.25 / -0.00 / +0.50% | -0.10% |

Every prefill range is disjoint from its base. Decode cannot see T1 (a
one-token chunk keeps its one column) and the second MiniCPM5-1B window,
five quads, reads -0.04%: the first window's +0.86% was the build-to-build
spread this compiler shows on decode (A1's window, where decode could not
move either, read -0.33 to +0.75%). The embedders, 17:13-17:21, 60.9 ->
65.9 C, 0x0:

| | A1b ms | T1 ms | by quad | |
|---|---|---|---|---|
| E1, 7450 tokens | 29179.1 = 255.3 tok/s | **28321.7 = 263.0 tok/s** | -2.98 / -3.12% | **-2.9%** |
| E2, 446 tokens | 1708.4 = 106.8 ms a query | **1679.1 = 104.9** | -2.72 / -1.70% | **-1.7%** |
| R1, 6403 fed | 26730.4 | **25866.5 = 247.5 tok/s** | -2.96 / -3.48% | **-3.2%** |

Against the predictions: MiniCPM5-1B beat its -3.4% because its last layer
was also paying the prefill attention of 511 columns, K2 likewise; E2 gains
least because a 28-token query now streams the last layer's wq, wo and FFN
once at T = 1 (about 1 ms at two readers) instead of inside the panel.
**Kept.**

## Where this leaves the llama arch on a Pi 5

| | prefill tok/s, `16beb7e` | now | decode tok/s | score |
|---|---|---|---|---|
| minicpm5-1b | 164.2-165.1 | **170.5-170.8** (T1) | 21.7, unchanged | +1.0% |
| k2-horizon-0.9b | 124.0-125.2 | **129.0** (T1) | 19.3, unchanged | +0.8% |
| minicpm5-2b | 59.9-60.0 | **61.0** (T1) | 8.8, unchanged | +0.4% (prefill only; the window read -0.1% on decode noise) |
| llama-3.2-3b | 42.1 | 42.9 (A1b; T1 not benched on it) | 5.97, unchanged | |
| Qwen3 embed E1 / query E2 / rerank R1 | 237.4 tok/s / 107.0 ms / 1483 ms a doc | **263.0 tok/s / 104.9 ms / 1293 ms a doc** (A1 + T1) | | |

What these files do that Llama-3.2 does not, answered:

- **The q6_k-heavy MiniCPM5 gemv at two readers is at its floor.** Every
  q6_k role (wv, w_down, the untied q6_k head) is 1-4% off its byte floor,
  no worse than the q4_k roles, and the engine is within 1% of
  `gemvbench` on each. The prefill panel runs q6_k w_down at 121 GMAC/s
  against q4_k's 133, as on Llama-3.2, and nothing here moved that.
- **Nothing in `arch/llama.c` is file-specific on the engine's clock.**
  MiniCPM's scalars are folded at convert time, K2-Horizon-0.9B has no
  grouped norm (the 3.7B does, and it is the same two passes over the row,
  cut in two), and tied against untied heads is a question of which
  tensor `lm_head` names. The arch-level cost these files did show is the
  one every llama file had: the last layer computing columns nobody reads,
  now T1.
- **The per-token F.** Decode sits at 95.2% (MiniCPM5-1B), 92.5% (K2),
  94.0% (MiniCPM5-2B) of the weights-plus-KV floor. What is left is decode
  attention at 1.4-2x its KV read (1.1-1.7 ms a token, issue bound, not
  duplicated DRAM traffic: the head-split probe above), 1-4% of matrix
  ramps, and 0.5-0.8 ms of elementwise work. K2 carries the largest KV of
  the three (8 kv heads x 64 x 28 layers, 56 KB a position), which is why it
  is furthest from its floor at the bench's position.

Priced and not built, largest first:

1. **The chunk** (the Llama section's O2), still the biggest prefill lever
   and still a policy with a reach beyond the kernel file.
2. **Decode attention for G <= 4**, scores split by position and the
   accumulate by head_dim across the pool: bit-exact, each K/V byte read
   once, eight-row conversion amortisation; ~0.3 ms of a 46 ms MiniCPM5-1B
   token after two more barriers per layer.
3. **Q1 at head_dim 128 only** would be 9% of decode scores there, 0.2% of
   a token: under the clock.
4. **SwiGLU and the w_down quantiser**, as priced in the Llama section, and
   `vdivq_f32` in `silu4` (2.2% of prefill for swiglu on these files).
5. **K2-Horizon-3.7B** (3285 MB) on this 4 GB board was not tried; whether
   it stays resident with `-c 2048` wants `tests/resident` first.

For the A72 (Pi 400, `backend/neon`): A1, A1b and T1 are all core, so they
reach that backend as they are, and T1's saving is arithmetic the A72 is
slower at, so it should be at least as large there in proportion. A1b's
gate (G < 4) is argued from the A76's two FMA pipes and four-cycle latency;
the A72 has the same two pipes and a longer FMA latency, so the same rule
should hold, but the block's own width (8) was tuned on the A76's register
use and wants one timing-build sweep on the A72 before it is trusted. The
Q1 result (a two-position scores loop that spills at head_dim 64 under full
unrolling) is gcc 12's register allocation, not the A76's, and will repeat
on any core built with it.

---

# MiMo-V2.6-Distill-Qwen-9B (qwen35) on pi5-8gb: the state, not the panel — 2026-09-23

Board: **pi5-8gb** (192.168.86.91, all-metal case; hostname prints
`pi5-4gb`), EEPROM 2025-05-08, `performance`, **gcc 12.2.0** (no
`PN_PANEL_ASM`), tree **`16beb7e`** (with P1 of the Llama section, the
activations packed at the matmul's width). File
`qwen3.5-9b-mimo26.pnf`, 5754013184 B, `convert --type q4_k --lmhead q6_k`:
32 layers (24 Gated DeltaNet, 8 attention), hidden 4096, intermediate 12288,
`lin_v_heads` 32 at 128x128, 16 q heads over 4 kv at head_dim 256. Every
matrix is q4_k at cols 4096 except `w_down` (q6_k, cols 12288), `wv` (q6_k)
and the q6_k lm_head; `lin_a`/`lin_b` are f32 32x4096.

Protocol for every row below: `pinfer bench --no-warm -c 2048 --draft 0`
(the brief's `-c 2048`; `--draft 0` because the lookup line after decode
doubles the run for nothing measured here), ABBA quads, page cache dropped
and the file read once per window, `tests/resident` 100.00% at both ends of
every window, `get_throttled` and temperature logged per run, a cool-to-60 C
gate armed at 70 C.

## Baseline, and the ceiling redone

Same binary on both arms (the control), two quads, 15:40-15:56, 43.9 -> 61.5
C, 0x0 throughout, membw 13.85/13.30/12.91/12.45 -> 13.85/13.33/12.91/12.48
(this window alone ran without `--draft 0`, which does not touch the two
lines):

| 8 runs | ms | median | tok/s |
|---|---|---|---|
| prefill (512) | 29319.9 29359.5 29474.4 29549.2 29554.4 29599.8 29838.4 29877.2 | 29551.8 | **17.33** |
| decode (64) | 26319.1 26357.3 26435.1 26520.2 26529.7 26540.2 26574.7 27004.8 | 26525.0 | **2.413** (414.5 ms) |
| quad deltas (control) | prefill +1.01 / -0.14%, decode -1.13 / +0.58% | | |

So this protocol resolves about **1% on either line per quad** on this
file, and anything smaller needs more quads or a per-op instrument.

| per decode token | MB | floor at 13.315 GB/s |
|---|---|---|
| weights (bench's "read per token") | 5175.0 | 388.7 ms = 2.573 tok/s |
| gated-delta state, 24 x 32 x 128 x 128 fp32, read **and** written | 100.7 | 7.6 ms |
| KV at the bench's mean decode position 544 (8 layers x 4 kv x 256, fp16) | 17.8 | 1.3 ms |
| honest total | 5293.5 | 397.6 ms = 2.515 tok/s |

Decode at 414.5 ms is **93.8% of the weight floor and 95.9% of the honest
one**: the brief's 388 ms / 93% stands. Prefill: 6.913 GMAC a token in the
layers (5.235 in the 24 linear layers, 1.678 in the 8 attention ones), so
512 tokens are 3.54 TMAC at **119.8 GMAC/s** end to end.

## Where the time goes: a timing build against `gemvbench`

A timing build (`clock_gettime` around every call in `qwen35_layer_fwd`,
prefill and decode apart; not committed), two runs, and `tests/gemvbench`
(a local copy with a shape filter) at T=64 on four threads over the same
matrices of the same file, 15:58-16:00, 48.3 -> 66.4 C, 0x0:

| prefill, ms per 512 tokens | engine (2 runs) | `gemvbench` x 8 chunks | over |
|---|---|---|---|
| lin_qkv (8192x4096 q4_k, 24) | 2896 / 2901 | 2852 (144.5 GMAC/s) | +1.6% |
| cols-4096 square q4_k (lin_z, lin_out, wq, attn_gate, wo; 72) | 4373 / 4412 | 4296 (144.0) | +2.2% |
| w_gate + w_up (12288x4096 q4_k, 64) | 11484 / 11495 | 11472 (143.5) | +0.1% |
| wk (q4_k) / wv (q6_k) | 120 / 145 | 122 / 141 (141 / 122) | 0 |
| **w_down (4096x12288 q6_k, 32)** | 7311 / 7346 | 6985 (**118.0**) | **+4.9%** |
| lin_a + lin_b (f32) | 228 / 221 | | |
| **gated_delta** | **1063 / 1071** | | 3.6% of prefill |
| conv_silu | 631 / 536 | | |
| swiglu (MLP) | 299 / 309 | | |
| attention | 286 / 287 | | |
| adds / norms / z-gate / head-gate / l2norm / q-k norms / rope | 171 / 85 / 77 / 38 / 26 / 43 / 2 | | |
| **layers total** | **29275 / 29284** | matmuls 25867 | |

So the engine loses to the instrument by 2.0% over the matmuls, and all but
a few tenths of that is the quantise each first-of-a-run matmul pays inside
its own timer (w_down's is the wide one: 64 x 12288 out of the SwiGLU's
3 MB). **P1 already took what the stride was costing.** The panel rates are
the known ones (q4_k 144, q6_k 118-122 GMAC/s) and the q6_k gap is its
second SCVTF, which the Llama section's P2 priced and lost. 91% of prefill is
the panel at its instruction bound; what is left is 2.7 s of other ops, and
the largest by far is the recurrence.

| decode, ms per token | engine | floor at 13.315 GB/s | over |
|---|---|---|---|
| w_gate + w_up | 137.2 | 136.1 | +0.8% |
| w_down | 99.9 | 99.2 | +0.7% |
| lin_qkv | 34.5 | 34.0 | +1.3% |
| lin_z | 17.1 | 17.0 | 0 |
| **lin_out** (same shape and bytes as lin_z) | **23.6 / 26.1** | 17.0 | **+6.6 to +9.1 ms** |
| **gated_delta** | **8.4 / 10.3** | 3.8 (read) + 3.8 (write back) | |
| wq, attn_gate, wo, wk, wv | 23.1 | 22.4 | |
| lm_head (outside the layers) | ~62.5 | 62.7 | 0 |

The decode gap is where the Qwen3.5 sections put it on the smaller files:
**lin_out runs at 9.6 GB/s against lin_z's 13.3 on the same bytes**, because
it follows the recurrence and streams while 2 MB a layer of dirty state
drains. Delta plus lin_out's excess is 15-19 ms a token against the state's
7.6 ms byte floor, i.e. **8-12 ms (2-3%) of a decode token is the state's
write-back pattern, not its bytes.** Everything else in decode is inside 1.3%
of its floor.

## Hypotheses, written before the edit

| | | |
|---|---|---|
| D1 | `pn_k_delta_step` walks S twice per token, each pass storing the row *and* re-loading and re-storing a 128-float accumulator (`kv`, `out`) in L1: 5 loads and 4 stores per 4 lanes, store-bound at about 16K cycles a head-token where the FMAs need 8K. The lanes of the delta rule are independent (kv[d] and out[d] read only column d of S), so walk S in **16-lane column slices** with kv and out in registers: pass 1 and pass 2 of one slice back to back (the 8 KB slice stays in L1 between them), 2 loads and 2 stores per 4 lanes. Every lane sees the same operations in the same order, so it is **bit-identical**. Predict prefill gated_delta 1067 -> ~600 ms (**+1.5% prefill**). Decode is the risk: a pass becomes eight strided walks of one line per 512-byte row where it was one ascending walk, which the kernel's own comment says to keep; predict decode flat to -1% |

### D1 measured: the op wins where predicted, and decode pays for the walk

Bit-identical: `logits --all`, `logits` and 48 greedy tokens hash the same
as the base binary on this file and on qwen3.5-0.8b; `tests/kcheck` 0
failures. ABBA, base (A) against D1 (B), two quads, 16:07-16:15, 48.3 ->
57.6 C, 0x0, membw 13.85/13.28/12.93/12.46 -> 13.84/13.33/12.89/12.46:

| | prefill ms (4) | median | decode ms (4) | median |
|---|---|---|---|---|
| base | 29326.6 29419.9 29422.8 29565.8 | 29421.3 | 26435.7 26448.9 26463.9 26469.5 | 26456.4 |
| D1 | 29565.1 29589.2 29714.0 29720.4 | 29651.6 (**+0.78%**) | 26555.0 26613.3 26745.6 26874.6 | 26679.4 (**+0.84%**) |
| by quad | +0.95 / +0.50% | | +0.86 / +0.98% | |

and the timing build with D1 in it, one run: prefill gated_delta **1067 ->
733 ms** (-31%, the prediction's direction and two thirds of its size),
layers total 29280 -> 29056 ms; decode gated_delta **8.4-10.3 -> 12.2 ms a
token**. So:

- **Decode: the walk matters, as the kernel's comment says.** Eight strided
  walks of one line per 512-byte row lose 2-4 ms a token to one ascending
  walk, and that is the +0.84%. The slice cannot be the decode path.
- **Prefill: the op is 334 ms faster on the timing build's clock and the
  engine's clock reads +0.78% slower.** The same shape as P3 in the Llama
  section: a sub-1.5% prefill move on gcc 12 is not resolvable on the
  engine's clock, and here it is not even the right sign. Recorded, not
  claimed.

**Reverted as the shipping form.** What it establishes is that the
recurrence at prefill is store- and L2-bound and responds to keeping the
accumulators in registers; it needs the kernel to know it is in a chunk,
which `pn_k_delta_step`'s one-token contract does not tell it.

| | | |
|---|---|---|
| E1 | The decode drain (lin_out at 9.6 GB/s after the recurrence) is the dirty state being written back while lin_out streams. **Non-temporal stores (`STNP`) on the second pass**, the one untried item in the Qwen3.5-4B section's "what is left", write the state past the caches so the drain happens inside the delta rather than under lin_out. Instrument first, on both the ascending and the sliced kernels: predict decode -1 to -2%, and prefill badly worse (the next token re-reads what was pushed out), which would make it a decode-only path |
| E2 | Or the recurrence's decode split is wrong for this file: 2 MB of state a layer rather than the 0.8B's 1 MB, where q5 of the Qwen3.5 section picked two threads. Predict three or four threads no better (q5's 0.8B curve), i.e. a control |
| C1 | `pn_k_conv_silu` walks four channels (16 bytes) down T rows 32 KB apart, in and out. At that stride every row maps to one L1 set (4-way, 16 KB period) and two L2 sets, so each 64-byte line is fetched four times, once per 4-channel group. Walk **16 channels (a whole line) per group** for the four-tap case. Same arithmetic per channel, bit-identical. Prefill conv_silu is 536-631 ms, 3 ms a call for 0.5M outputs, ten times its arithmetic; predict it to about half, **+1% of prefill** |

### E1 and E2 measured: neither touches the drain, and a free control on the prefill clock

Six builds in one window, arms in order then reversed, twice (four runs
each), 16:20-16:43, 48.8 -> 59.8 C, 0x0, membw 13.85/13.31/12.94/12.48 ->
13.85/13.32/12.93/12.45. `old` is byte-identical to the base binary
(`0e0fd51e4d6a`, rebuilt), `oldnt` is it with STNP on the second pass,
`d1nt` is D1 with STNP, and `olddt` is `old` with an environment override on
the recurrence's decode thread count (in `core/forward.c`, not kept):

| arm | prefill ms median [range] | vs old | decode ms median [range] | vs old |
|---|---|---|---|---|
| old | 29443.6 [29292.1..29724.7] | | 26414.7 [26358.9..26520.6] | |
| oldnt (E1) | 29258.9 [29167.6..29273.9] | -0.63% | 26367.1 [26330.3..26434.5] | **-0.18%** |
| d1 | 29699.7 [29532.8..29728.2] | +0.87% | 26666.8 [26473.1..26695.7] | +0.95% |
| d1nt | 29135.5 [29054.2..29319.8] | -1.05% | 26691.4 [26606.3..26887.8] | +1.05% |
| olddt, 3 threads (E2) | 29960.2 [29813.8..30086.1] | +1.75% | 26435.8 [26340.1..26601.7] | **+0.08%** |
| olddt, 4 threads (E2) | 29842.0 [29776.7..29925.4] | +1.35% | 26545.4 [26467.9..26717.5] | +0.49% |

- **E1 refuted**: STNP on the second pass moves decode by -0.18%, inside the
  spread, on either kernel. The A76 does not turn this hint into an earlier
  or cheaper write-back. It did not cost prefill either, which says the core
  does not treat STNP as cache-bypassing for a line it is about to re-read.
  Not kept.
- **E2 refuted, as predicted**: three or four threads on the recurrence at
  decode are no better than two. q5 holds at 2 MB a layer.
- D1 reproduces its decode loss (+0.95%) in a second window.
- **The olddt rows are the prefill control this file needed.** Their prefill
  path is instruction for instruction the base's - the edit is inside
  `T == 1 ?` - and they read **+1.35% and +1.75%**, 4/4 runs each outside
  the base's range. So on this file and compiler, relinking moves the
  engine's prefill clock by up to 1.75% with no change to what prefill runs.
  Any prefill claim below that size needs the timing build's per-op clock
  behind it, and gets it.

Where decode stands after this: every matmul within 1.3% of its floor except
lin_out, and lin_out's 7-9 ms is the state's 50 MB of write-back arriving
under it. Neither the write hint nor the thread count moves it; the only
lever left on it is the state's width (the Qwen3.5-4B section's Q5, fp16,
which prices a file-format and quality question, not a kernel one).

| | | |
|---|---|---|
| D2 | D1's lesson, applied where it belongs: the kernel needs to know it has a chunk. `pn_k_delta_step` (one token) becomes **`pn_k_delta_chunk`** (T tokens of one head, strided in and out, a decay and beta per token); ref, neon and avx2 answer it with a loop over their unchanged step, and neon-dp keeps the ascending two-pass step for T = 1 (so decode is the base binary's walk, instruction for instruction) and for T > 1 takes each 16-lane column slice through **the whole chunk**: the 8 KB slice stays in L1 from the first token to the last, and token t's second pass fuses with token t+1's first (`r = S + k_t u_t; out_t += q_t r; S = r decay_{t+1}; kv += k_{t+1} S`), **one load and one store an element a token** against the step's three and three. Bit-identical to T one-token calls - a new kcheck case asserts it with memcmp. Written before measuring: predict prefill gated_delta 1067 -> 350-450 ms (the FMA bound is 4 ops per 4 lanes, ~8K cycles a head-token, 334 ms), **+2 to +2.4% of prefill**, decode unchanged |

### D2 and C1 on the timing build's clock, and the output

Both bit-identical: `logits --all`, `logits` and 48 greedy tokens hash the
same as the base binary on this file (`ea623843fb1f` / `c4ba94a8c386` /
`dc97430a9b9d`) and on qwen3.5-0.8b; `tests/kcheck` 0 failures on the board
with the five new chunk cases. Timing builds of base, D2 and D2+C1,
alternated, two runs each, 16:51-16:57, 48.3 -> 60.4 C, 0x0, membw 13.85/13.34
-> 13.85/13.31, resident 100.00% both ends:

| ms per 512-token prefill | base | D2 | D2+C1 |
|---|---|---|---|
| gated_delta | 1060.6 / 1067.6 | **681.8 / 683.6** | 686.5 / 692.0 |
| conv_silu | 642.9 / 656.0 | 557.6 / 516.5 | **310.1 / 307.9** |
| layers total | 29417.1 / 29344.4 | 29007.3 / 28836.9 | 28980.0 / 28834.7 |
| engine prefill (these binaries) | 29419.3 / 29491.5 | -1.56% | -1.61% |

- **D2: the recurrence 1064 -> 683 ms (-36%)**, short of the 350-450
  predicted. At 683 ms a head-token costs about 16.7K cycles a core against
  the ~8.5K its FMAs and stores need. The slice is 128 rows at a 512-byte
  stride, which on a 4-way, 256-set L1 lands in 32 sets and fills all four
  ways of each: any other line the loop touches (q, k, v, out) evicts slice
  lines. That is D3 below.
- **C1: conv_silu 650 -> 309 ms (-52%)**, the prediction's size: a line
  walked once rather than four times. D2 alone reads 517-558 against the
  base's 643-656 on the same conv code, which is the next op seeing a warmer
  cache, not this one.
- Decode's recurrence is the base's code at T = 1 and reads so: 534-661 ms
  over 64 tokens on all three builds.

| | | |
|---|---|---|
| D3 | Give the chunk's slice a **contiguous tile**: copy the 128 x 16 slice into an aligned 8 KB stack buffer, run the chunk on it at stride 16, copy it back. 128 consecutive lines take 128 sets, one way each, so nothing the loop streams can evict it; the copies are 2 x 8 KB against the chunk's 64 x 8 KB of loads and stores. Bit-identical (a copy). Predict gated_delta 683 -> ~450 ms, **+0.8% of prefill** |
| F1 | `lin_a` and `lin_b` are f32 32x4096 and go through `pn_k_gemm_f32`, which takes a row and walks all 64 columns with `dotf`: every row re-reads the chunk's whole 1 MB of activation, and each dot is four FMA chains at latency, about 4 MAC a cycle. 225 ms a prefill for 3.2 GMAC, 14 GMAC/s. **Four rows against each column** (`dotf4`, each row's accumulators, tail and fold exactly `dotf`'s, so bit-identical): a quarter of the activation traffic and sixteen chains. Predict 225 -> ~80 ms, **+0.5% of prefill** |

### D2 + C1 on the engine's clock

ABBA, base (A) against D2+C1 (B), three quads, 16:59-17:11, 49.9 -> 59.3 C,
0x0, membw 13.85/13.41/12.88/12.48 -> 13.85/13.35/12.89/12.47, resident
100.00% both ends:

| | prefill ms (6) | median | decode ms (6) | median |
|---|---|---|---|---|
| base | 29324.8 29344.2 29364.1 29375.8 29386.8 29627.2 | 29369.9 = 17.43 tok/s | 26377.5 .. 26643.6 | 26406.5 = 2.424 |
| D2+C1 | 28768.8 28859.1 28862.6 28876.6 28963.1 29036.7 | **28869.6 = 17.73 tok/s** | 26302.8 .. 26552.7 | 26439.7 = 2.421 |
| by quad | **-1.59 / -1.73 / -1.87%** | **3/3, ranges disjoint** | -0.16 / -0.06 / -0.10% | flat |

Score +0.34%. The size is inside the 1.75% the relink control above can
move on its own, so it does not stand on this table alone: it stands on
this table **and** the timing build, a different link of the same source,
reading -1.56/-1.61% with the saving located in the two ops that changed
(-381 and -340 ms, against a total of -500 ms end to end here).

### D3 and F1 measured on the timing build: one refuted, one too small to carry

Timing builds of D2+C1, +D3, +F1 and +both, one round each way (two runs a
build), 17:15-17:23, 49.4 -> 59.8 C, 0x0, resident 100.00% both ends; all
four hash identically to the base binary on this file and qwen3.5-0.8b.

| ms per 512-token prefill | D2+C1 | +D3 (tile) | +F1 (`dotf4`) | +both |
|---|---|---|---|---|
| gated_delta | 693.6 / 688.1 | 690.5 / 690.6 | 694.1 / 689.3 | 691.7 / 693.2 |
| lin_a + lin_b | 233.5 / 219.8 | 228.3 / 220.8 | **172.0 / 167.4** | **166.7 / 167.8** |

- **D3 refuted**: the tile moves the recurrence by nothing. So the 690 ms is
  not the slice being evicted. A single-thread probe of one head (scratch
  `dbench`, the kernel linked alone, the slice L1-resident with H = 1) reads
  **13.5 cycles a row-slice-token**; gcc 12's loop is the intended one - two
  LDP Q, two STP Q, three scalar loads feeding by-element FMLAs, 17 FP ops,
  no DUPs - so the loop is at about 1.5x its FP-pipe count (8.5 cycles, and
  the A76's vector stores take a V-pipe slot for their data, which makes it
  nearer 10.5). The engine's 16.5 is that plus the pool. Nothing cheap is
  left in it. Reverted.
- **F1 works and is too small to keep**: lin_a + lin_b 227 -> 169 ms (-26%,
  4/4 runs apart), which is 0.2% of prefill, a tenth of the relink noise,
  for thirty lines of the dense file. Short of its prediction (80 ms)
  because at four rows a thread-share of 8 rows is only two blocks. Reverted,
  and the number is here for whoever next finds an f32 matrix in a prefill.

| | | |
|---|---|---|
| C2 | conv_silu is still 309 ms, 1.6 ms a call for 0.5M outputs whose arithmetic is ~0.14 ms on four cores. Its walk goes down T rows 32 KB apart, and with **16 KB pages every row is a new page**: the hardware prefetcher does not cross pages and the 48-entry L1 TLB does not hold 64 input and 64 output pages, so each line is a demand miss at full latency. This is the one shape where the row-hole section's r7 found PRFM works (the hardware is not following). **Prefetch x and out D rows ahead** inside the 16-channel walk. Bit-identical (hints). Predict 309 -> ~150 ms at the best D, +0.5% of prefill |

### C2 measured, on the timing build

Timing builds of D2+C1 and of it with the prefetch 4, 8 and 16 rows ahead,
arms in order then reversed, 17:27-17:35, 48.3 -> 58.2 C, 0x0; hashes as
the base:

| ms per 512-token prefill | none | 4 ahead | 8 ahead | 16 ahead |
|---|---|---|---|---|
| conv_silu | 309.4 / 309.8 | **207.2 / 216.5** | 220.8 / 210.7 | 259.9 / 227.9 |

**Kept at 4 rows ahead: conv_silu 310 -> 212 ms**, -0.33% of prefill for
two hints. Four is enough because the loop is short: sixteen channels of
arithmetic a row cover the latency of about four rows' misses. Taken with C1,
the op is 650 -> 212 ms, a third of what it was.

## Rebased onto e62fe18, and T1 for qwen35

`main` moved during the climb (blocked prefill attention, and T1: a prompt's
last layer computes only the columns its caller reads, used by llama). The
branch is rebased and everything from here is measured against `e62fe18`.

| | | |
|---|---|---|
| T1q | MiMo's last layer (l31) is an attention layer, so T1 applies as it does to llama: wk, wv, the k norm and rope over every column (the cache needs them), and wq, attn_gate, the q norm, rope, the attention itself, the gate, wo and the whole FFN over only the kept columns. A linear last layer (none in the shipped qwen35 files, but the code has to be right for one) runs lin_qkv, lin_a/b, the convolution and the recurrence over every column - the state has to see them all - and lin_z, the gated norm and lin_out over only the kept ones. The last layer is 209.7M of the 6.913 GMAC a token, so skipping 63 of 64 columns on the final chunk and all of them before it is **about -3% of prefill** predicted. `logits --all` and `ppl` keep every column and must hash as before; the last-token logits go through the decode gemv instead of the panel and may move in the last bit, as they did for llama-3.2-3b |

### T1q: the output

Hashes on the board, `e62fe18` against the branch without T1q (the kernel
changes alone) and with it: `logits --all`, last-token `logits`, and 48
greedy tokens with `--draft 0` and with the drafter:

| file | without T1q | with T1q |
|---|---|---|
| qwen3.5-9b-mimo26 | all four identical | `--all`, both generations identical; last logits max \|d\| **4e-6**, top 50 in the same order |
| qwen3.5-4b | all four identical | `--all`, both generations identical; last logits max \|d\| **0.0107** (mean 0.0019), top 1 the same, top 50 the same set, one swap at rank 35 where the two logits were 0.003 apart |
| qwen3.5-0.8b | all four identical | all four identical |
| llama-3.2-1b, lfm2.5-350m | (T1q does not reach them) | all four identical |

With `PN_NO_I8=1` the 4B's last logits are **identical** (max \|d\| 0.0), so
the arch code computes the same thing and the whole difference is the one
kept column going through the int8 decode gemv instead of the panel, as T1
says of llama-3.2-3b; the 4B's residual carries larger values than the 9B's
and shows it more. `ppl` and `--all` keep every column and do not move. On
the desktop's avx2 build, qwen3.5-0.8b and qwen3.5-2b: `--all` and 32 greedy
tokens identical, last logits differ in the same way; llama-3.2-1b identical
throughout. `tests/snapcheck` passes on qwen3.5-0.8b and qwen3.5-4b on the
board (neon-dp) and on qwen3.5-0.8b and lfm2.5-350m on the desktop (avx2).

## Before and after, on `e62fe18`

Three builds in one window, arms in order then reversed, three rounds (six
runs each), 17:58-18:15, 47.7 -> 59.3 C, 0x0 on every run, the cool gate
never armed, membw 13.85/13.28/12.92/12.48 -> 13.85/13.25/12.90/12.48,
resident 100.00% both ends:

| build | prefill ms, in schedule order | median | decode ms | median |
|---|---|---|---|---|
| `e62fe18` | 29655.2 29398.0 29456.8 29710.0 29397.8 29471.9 | 29464.3 = **17.38 tok/s** | 26531.0 26549.7 26578.4 26425.5 26655.2 26666.8 | 26564.1 = **2.409 tok/s** |
| + D2, C1, C2 | 28624.1 28679.2 28748.7 28656.2 28729.7 28638.6 | 28667.7 (**-2.70%**) | 26738.9 26427.4 26407.1 26389.5 26496.1 26432.6 | 26430.0 (-0.50%) |
| + T1q | 27763.4 27836.6 27843.8 27698.1 27735.5 27858.7 | 27800.0 = **18.42 tok/s (-5.65%)** | 26395.7 26543.9 26648.8 26476.5 26378.3 26659.9 | 26510.2 = 2.414 tok/s (-0.20%) |

Every prefill range is disjoint from the next, and all six paired rounds
put the final build under the base (-5.31 to -6.77%). Decode is flat, as it
has to be: nothing on its path changed but the call shape of the
recurrence. **Score +1.62%** (prefill 17.38 -> 18.42 tok/s, decode 2.409 ->
2.414). T1q alone is -3.03% of prefill, its prediction; the kernel changes
read -2.70% here against -1.70% (D2+C1) plus the timing build's -0.33% (C2)
in earlier windows, which is the relink spread again and not a claim of
more.

## Where this leaves the file

| | prefill | decode | of the weight floor | of weights + state + KV |
|---|---|---|---|---|
| 16beb7e | 17.33 tok/s | 2.413 tok/s | 93.8% | 95.9% |
| e62fe18 | 17.38 | 2.409 | | |
| branch | **18.42** | 2.414 | 93.8% | 96.0% |

Decode's remainder, largest first: lin_out's 7-9 ms a token of state
write-back arriving under it (E1 and E2 say neither the store hint nor the
thread count moves it; the state's width is the only lever, and that is a
format and quality question), about 1% spread over the matmuls' ramps and
barriers, and ~4 ms a token of small ops (adds, norms, the SwiGLUs, the
convolution) most of which is pool dispatch: `PN_PAR_MIN` (3072 scalar ops,
unmeasured since M0) sends a 4096-float add to four threads at 16 us a call
where one thread would take about 2. That is ~1 ms a token, 0.25% of
decode, a core policy that reaches every model, and it was not measured
here.

Prefill's remainder: the panel is 91% and at its known rates (q4_k 144,
q6_k 118 GMAC/s at T=64); the recurrence 690 ms at 13.5 cycles a
row-slice-token; the MLP SwiGLU 300 ms and the wide w_down quantise behind
it (the Llama section's item 3, a fused silu-quantise, ~1%); attention 286
ms; lin_a/lin_b 227 ms (F1 has the 58 ms that is there).

For the A72 (Pi 400, backend/neon): C1 and C2 are about the walk, not the
ISA, and backend/neon's `pn_k_conv_silu` has the same four-channel walk
down 32 KB rows; the A72's L1 is 32 KB and 2-way, so the quarter-line
refetch should cost it at least as much, and whether PRFM pays there (and at
what distance) depends on its page size and prefetcher, which were not
measured here. D2's chunk entry is in `kernels.h` now and
backend/neon answers it with a loop over its step; the fused slice is plain
NEON (no SDOT, no fp16) and would port as written, but its win here came
from the A76's store and V-pipe budget and needs its own measurement there.

# LFM2.5 and Spark-X2.5 on pi5c: the last layer of a prompt, in a conv stack — 2026-09-23

Board: **pi5c** (4 GB Pi 5, NVMe, all-metal case), `performance`, gcc
12.2.0 (so no `PN_PANEL_ASM`), tree `e62fe18` (P1, A1b and T1 above).
`tests/membw` 13.83 / 13.35 / 12.80 / 12.31 GB/s at 1-4 readers. Files, the
shipped builds (sizes checked against `models/`; the board's older
`lfm2.5-1.2b.pnf`, `lfm2.5-350m.pnf` and `spark-4b.pnf` are pre-q4_0 /
pre-release builds and are not used):

| file | bytes | layers (conv / attn) | hidden | FFN | weights |
|---|---|---|---|---|---|
| `lfm2.5-230m.pnf` | 164446528 | 14 (7 / 7), last conv | 1024 | 2560 | q4_0, tied q8_0 head |
| `lfm2.5-350m.pnf` | 234678528 | 16 (10 / 6), last conv | 1024 | 4608 | q4_0, tied q8_0 head |
| `lfm2.5-1.2b.pnf` | 727374080 | 16 (10 / 6), last conv | 2048 | 8192 | q4_0, tied q8_0 head |
| `lfm2.5-2.6b.pnf` | 1654127808 | 30 (22 / 8), last conv | 2048 | 10752 | q4_0, tied q8_0 head |
| `spark-x2.5-1.7b.pnf` | 1405740032 | 28, 3:1 sliding, last full | | | all q6_k |
| `spark-x2.5-4b.pnf` | 2676003712 | 36, 3:1 sliding, last full | | | |

## Hypotheses, written before the edit

| | | |
|---|---|---|
| L1 | T1 for lfm2. Every LFM2.5 file ends on a **conv** layer, which stores no K or V: what the next token needs from it is the carry, the gated input `B*x` at the last K-1 = 2 columns. Output t reads the input at t-2..t, so with only columns t0.. read the layer needs its operator norm and in_proj from t0-2 on, the conv over those columns (its first two outputs see the chunk's carry in place of their true history, and are columns before t0 that nothing reads), and conv_out and the whole FFN only from t0. For a chunk before the prompt's last (keep 0) that is two columns of in_proj and nothing else. An attention last layer takes llama's T1 shape (wk, wv over every column). Predict prefill **-5 to -6%** on the 16-layer files (the whole of one layer in 16, less a three-column in_proj and the one-column gemv stream of that layer's FFN), about -3% on the 30-layer 2.6B; decode untouched |
| S1 | T1 for spark, as llama has it: the last layer (full attention) runs attn_norm, wk, wv and the k rope over every column and wq, the gate, attention, the head gate, wo and the FFN only over the kept ones. Predict prefill -3% (1.7B, 28 layers), -2.5% (4B, 36 layers); decode untouched |

### L1 measured: prefill -6.0 to -7.0% on the 14- and 16-layer files, -3.6% on the 2.6B

Output identity, `e62fe18` (base) against L1, on this board, every LFM2.5
file: `logits --all` (a 350-token prompt, untrimmed) md5 identical; 40
greedy tokens of a repetitive prompt and 32 of the prose prompt, each with
`--draft 0` and with the drafter, md5 identical; last-position logits over a
2-token and a 5-token prompt identical to the bit (those chunks run the kept
column through the small-T kernel in both builds). The 350-token prompt's
last logits differ, max 2e-6 on logits of 14-19 (one ulp), same top 50 in the
same order: the kept column goes through the decode gemv where it went
through the panel, as T1 found on llama. The conv carry is exercised by the
five 64-column chunks before the last (keep 0: two columns of in_proj, no
conv_out, no FFN), and the greedy continuations after them are identical.
`tests/snapcheck` ok on lfm2.5-350m and spark-x2.5-1.7b (avx2); `make
check` passes.

ABBA, base (A) against L1 (B), 17:48-17:55, 46.1 -> 59.3 C, 0x0, 2.4 GHz
every quad, 100.00% resident, membw 13.82/13.15/12.35/11.81 ->
13.85/13.22/12.87/12.46, 512 prefill / 64 decode, `--no-warm --draft 0`:

| | prefill ms, A (6) | B (6) | by quad | decode ms, A | B | score |
|---|---|---|---|---|---|---|
| lfm2.5-230m | 734.7 [733.6-738.8] = 696.9 tok/s | **685.8** [684.7-687.7] = **746.6** | -6.58 / -6.81 / -6.72% | 866.0 | 870.9 (+0.57%; quads +0.75 / -0.63 / +0.27) | +1.31% |
| lfm2.5-350m | 1252.7 [1237.1-1259.0] = 408.7 | **1165.7** [1164.5-1176.0] = **439.2** | -7.20 / -6.19 / -6.44% | 1221.5 | 1226.5 (+0.41%; +3.14 / +2.50 / -0.34) | +1.50% |
| lfm2.5-1.2b | 4144.2 [4131.9-4180.1] = 123.5 | **3896.7** [3873.2-3973.5] = **131.4** | -5.04 / -6.20 / -6.43% | 3687.7 | 3703.9 (+0.44%; +1.85 / -0.11 / +0.49) | +1.22% |
| lfm2.5-2.6b | 9621.8 [9564.2-9671.4] = 53.2 | **9271.7** [9246.9-9334.3] = **55.2** | -3.72 / -3.24 / -3.67% | 8228.8 | 8239.0 (+0.13%; -0.51 / +0.78 / +0.33) | +0.84% |

Every prefill range disjoint from its base, every quad the same sign.
Decode cannot see L1 (a one-token chunk keeps its column); its medians read
+0.1 to +0.6% and its quads straddle zero on three of four files, which is
the build-to-build spread the T1 section recorded. Against the prediction:
the 16-layer files land at the -5 to -6% predicted and slightly past it
(-6.0 / -7.0%), the 14-layer 230M at -6.7% (one layer in 14), the 30-layer
2.6B at -3.6% against -3%, because a conv last layer skips everything but
three columns of in_proj where a llama last layer keeps wk and wv over the
whole chunk. **Kept.**

The two Spark rows of the file table, filled in: `spark-x2.5-1.7b` is hidden
2048, 8 q heads / 2 kv x 256 (G 4), FFN 6656, all q6_k (`--type q6_k
--lmhead q6_k`), tied, 1402.6 MB read a decode token; `spark-x2.5-4b` is
hidden 2560, 16 / 4 x 256 (G 4), FFN 10240, `q4_k --lmhead q6_k` (wv and
w_down q6_k), tied, 2672.9 MB a token. The per-head gate is an f32 matrix of
n_heads rows in both. The 4B (2676 MB) is 100.00% resident on this 4 GB
board after one read with no swap in use, at `-c 2048`, in every quad below.

### S1 measured: prefill -2.6% (1.7B) and -2.7% (4B)

Output identity on spark-x2.5-1.7b, base against S1, the same checks as L1:
`logits --all` and the four greedy runs md5 identical; last-position logits
differ on all three prompts by at most 3e-6 (same top 50, same order),
because at q6_k the one kept column goes through the gemv rather than the
small-T kernel or the panel. (On the desktop's avx2 build one 5-token
prompt moved a logit by 1.3e-2 with the top 50 reordered, and by 0 on
`PN_NO_I8`: a last-bit difference in an activation that the next int8
quantisation rounded to a different step. The neon-dp build shows 2e-6 on
the same prompt.)

ABBA, base (A) against S1 (B), both files at `-c 2048`, 17:55-18:04, 52.1
-> 57.6 C, 0x0, 2.4 GHz, 100.00% resident, membw 13.84/13.39/12.89/12.45 ->
13.82/13.32/12.89/12.47:

| | prefill ms, A (6) | B (6) | by quad | decode ms, A | B | score |
|---|---|---|---|---|---|---|
| spark-x2.5-1.7b | 7281.0 [7276.3-7326.0] = 70.3 tok/s | **7090.8** [7033.4-7151.0] = **72.2** | -2.20 / -3.00 / -3.21% | 7068.8 | 7109.0 (+0.57%; +2.31 / +0.10 / +0.87) | +0.24% |
| spark-x2.5-4b | 16833.9 [16776.9-16896.3] = 30.4 | **16378.7** [16349.2-16513.8] = **31.3** | -2.11 / -2.87 / -2.72% | 13494.2 | 13478.8 (-0.11%; -0.22 / +0.05 / -0.11) | +0.77% |

As predicted (-3% and -2.5%). The 1.7B's score reads +0.24% because its
decode median drew +0.57% of noise that S1 cannot have caused (the quad
spread is 2.2%). **Kept.**

## Where a token goes, engine against instrument

The timing build (`clock_gettime` around every op of the layer body, split
by chunk width; not committed) with L1 and S1 in it, one bench each, against
`tests/gemvbench` over the same role's matrices (a local name filter, not
committed), 18:16-18:22, 0x0, 100.00% resident. Decode, ms a token:

| | 350M engine | gemvbench | 1.2B engine | gemvbench | Spark-1.7B engine | gemvbench |
|---|---|---|---|---|---|---|
| conv in_proj / wq | 1.42 / 0.28 | 1.50 / 0.25 | 5.45 / 1.11 | 5.37 / 1.14 | wq 7.30 | 7.60 |
| conv out_proj / wo | 0.45 / 0.30 | 0.45 / 0.27 | 1.96 / 1.21 | 1.90 / 1.15 | wo 7.56 | 7.71 |
| wk + wv | 0.28 | 0.29 | 0.55 | 0.51 | 3.67 | 3.90 |
| gate + up + down | 9.96 | 10.18 | 35.04 | 34.56 | 71.03 | 71.52 |
| lm_head (tied q8_0 / q6_k) + final norm | ~5.4 | 5.55 | ~11.0 | 10.87 | ~16.5 | 16.48 |
| attention | 0.69 | KV 0.54 | 0.83 | KV 0.54 | **3.22** | KV 2.46 |
| conv / swiglu or geglu / norms, adds | 0.11 / 0.18 / 0.10 | | 0.19 / 0.29 / 0.14 | | - / **0.77** / 0.25 | |
| bench decode | 19.16 | floor 17.37 | 57.76 | floor 54.19 | 110.62 | floor 105.07 |

(floors: MB read a token over the two-reader membw, 13.35 GB/s; KV at the
bench's positions 512-576 over the four-reader 12.4.) **Every matrix role is
within 1-3% of `gemvbench` on the same matrices**, so the engine adds
nothing to the gemv; what separates these files from their byte floor is
the gemv itself at these widths. `gemvbench` over the whole of each file
reads 12.6 ms (230M, 161.7 MB: 12.8 GB/s), 18.2 ms (350M, 231.9 MB: 12.7
GB/s) and 55.0 ms (1.2B, 723.4 MB: 13.2 GB/s): the hidden-1024 files' q4_0
rows at cols 1024 hold 12.5 GB/s where the 2048-wide ones hold 13.1, as the
q4_0 section's `l1` table predicted (issue at 92% of the read budget at cols
1024). Of a 350M token, 0.9 ms of the 1.8 ms over the floor is that, 0.15 ms
is attention over its KV read and 0.4 ms elementwise work.

| | | |
|---|---|---|
| R1 | the hidden-1024 files' q4_0 gemv is issue bound at two readers (92% of its budget), so a third reader could buy issue slots for 3% of membw | **refuted by probe, not built.** `gemvbench` over the whole file, 2 / 3 / 2 / 3 / 4 / 2 readers, medians of seven: 230M 12.62 / 13.41 / 12.73 / 13.50 / 14.43 / 12.60 ms; 350M 18.17 / 19.10 / 18.26 / 19.00 / 20.71 / 18.12; 1.2B 55.22 / 58.89 / 55.06 / 58.67 / 60.99 / 54.75. Three readers lose 5-7% on every file, and on the q4_0 FFN and in_proj alone (5.89 against 6.46 ms on the 230M). Two stays |

Prefill, ms of the 512-token bench (the same runs):

| | 230M | 350M | 1.2B | Spark-1.7B |
|---|---|---|---|---|
| matmuls | 548 (80%) | 1003 (86%) | 3446 (89%) | 6178 (88%) |
| of which w_down, engine / gemvbench T=64 | 127 / 134 | 281 / 273 | 960 / 999 | **1667 / 1580** |
| attention | 59 (8.6%) | 59 (5.1%) | 116 (3.0%) | 451 (6.4%) |
| **short conv** | **36.8 (5.4%)** | **44.8 (3.8%)** | **104.6 (2.7%)** | - |
| swiglu / **geglu** | 13.8 (2.0%) | 43.1 (3.7%) | 97.3 (2.5%) | **246.1 (3.5%)** |
| norms, adds, rope, head gate | 16 | 17 | 43 | 90 |
| total | 679 | 1168 | 3867 | 7001 |

The panels run at `gemvbench`'s rate on every role except Spark's w_down,
whose extra 5% is the activation quantiser re-reading the GeGLU output (the
Llama section's item 3). Two ops stand out for what they are:

- **The short conv** takes 0.56 ms a call on the 350M, 64 columns x 1024
  channels x 3 taps: 0.35 GMAC/s. It is core's scalar loop (channel outer,
  position inner, a rolling history in a small array), which gcc does not
  vectorise; Qwen3.5's version of the same loop went to the backend for that
  reason. Its data, 1 MB a call, would take 0.1 ms at DRAM speed.
- **GeGLU** is core's scalar `erff`, 0.77 ms of a Spark-1.7B decode token
  (27 us a call for 6656 elements, about 40 cycles an element on each of
  four cores) and 3.5% of its prefill. SwiGLU, which went to the backend as
  `pn_k_swiglu`, costs 0.18-0.29 ms a token on the LFM files.

| | | |
|---|---|---|
| C1 | the short conv, bit-exact and in core: walk the chunk position by position over a tile of channels, with the tile's taps transposed onto the stack, so that every inner loop is one elementwise pass over contiguous channels that gcc vectorises. The history is the gated input of the previous K-1 rows, recomputed (`b*x` is one rounding either way) or read from the carry; the carry is written after the walk. Each output takes the same multiplies and the same fused multiply-adds in the same tap order, so the same bits. Predict the conv 0.56 -> ~0.12 ms a call on the 350M, prefill **-3% (350M), -4% (230M), -2% (1.2B, 2.6B)**; decode flat (0.1 ms a token) |

### C1 measured: prefill -3.1 to -6.3%, bit-exact

main moved to `1546a5a` (the qwen35 climb: `pn_k_delta_chunk`, the line-wide
`pn_k_conv_silu`) during this section, so from here the base is `1546a5a`
with L1 and S1 on it (the two arch files; main touches neither), built on
the board as a tree rather than a merge. C1's output against that base, on
this board, all four LFM2.5 files: every hash above identical (`logits
--all`, the four greedy runs, last-position logits on the three prompts,
max difference 0), `tests/kcheck` 0 failures, `tests/snapcheck` ok on the
350M and 230M (avx2), `make check` passes. gcc 12.2 reports every inner
loop of the tile vectorised at 16 bytes (`-fopt-info-vec`), each behind a
runtime alias check.

ABBA, base (A) against C1 (B), 18:34-18:40, 47.2 -> 58.7 C, 0x0 every quad,
100.00% resident, membw 13.85/13.17/12.64/12.18 -> 13.84/13.14/12.86/12.44:

| | prefill ms, A (6) | B (6) | by quad | decode ms, A | B | score |
|---|---|---|---|---|---|---|
| lfm2.5-230m | 703.9 [700.8-758.5] = 727.4 tok/s | **659.8** [659.0-662.0] = **776.1** | -6.40 / -5.79 / -9.66% | 866.2 | 865.9 (-0.04%) | **+1.66%** |
| lfm2.5-350m | 1198.4 [1191.7-1319.0] = 427.2 | **1138.1** [1137.7-1142.1] = **449.9** | -5.05 / -10.87 / -4.58% | 1219.4 | 1221.1 (+0.14%) | **+1.20%** |
| lfm2.5-1.2b | 3948.1 [3944.6-3990.3] = 129.7 | **3824.6** [3821.4-3874.6] = **133.9** | -2.49 / -3.62 / -3.17% | 3652.8 | 3644.1 (-0.24%) | **+0.98%** |
| lfm2.5-2.6b | 9474.1 [9401.5-9514.4] = 54.0 | **9169.8** [9159.6-9234.7] = **55.8** | -2.96 / -2.84 / -3.04% | 8216.4 | 8218.5 (+0.02%) | **+0.80%** |

Two A runs are outliers (1319.0 on the 350M, 758.5 on the 230M, both in the
second half of a quad) and move the -10.9 and -9.7 quads; the medians and
the other quads agree with each other. More than predicted on every file
(-3 / -4 / -2 / -2%): the conv was 36.8 / 44.8 / 104.6 ms of the 230M /
350M / 1.2B prefill in the timing build, and C1 took 44 / 60 / 124 ms off,
so the old loop was costing more than its own time, most likely by leaving
the chunk's 1-2 MB of gated input spread over other cores' caches for the
out_proj that follows. Decode flat (control; the conv is 0.1 ms of a
token). **Kept.**

### What `1546a5a` did to the LFM2.5 prefill, which is not an LFM change

The C1 window's base read 3-4% slower prefill than the L1 window's B side
on every LFM file, on the same arch code. Same-window check, `e62fe18` + L1
(A) against `1546a5a` + L1 (B), 18:41-18:43, 53.2 -> 59.3 C, 0x0:

| | prefill ms, A | B | by quad | decode |
|---|---|---|---|---|
| lfm2.5-350m | 1165.8 | 1196.5 | **+2.68 / +2.58 / +2.02%** | +0.35% |
| lfm2.5-230m | 685.0 | 703.9 | **+2.70 / +2.30 / +2.98%** | -0.62% |
| lfm2.5-1.2b | 3882.7 | 3956.6 | **+3.46 / +1.17 / +1.69%** | +0.48% |

Nothing `1546a5a` changed runs on an LFM2.5 file (the delta rule and
`pn_k_conv_silu` are qwen35's; the q4_0 panel, `dot_q40_*` and `mm_worker`
are the same source), and `panel_gemm` and `mm_worker` sit at the same
address mod 64 in both binaries. The timing builds of the two trees,
alternating three rounds on the 350M, read 1173.2 / 1215.7 / 1175.6 against
1216.7 / 1198.0 / 1173.8 ms, per op within noise of each other. So this is
the link-layout effect the Llama section's P3 recorded (a change's sign
depending on where the linker put something else), here costing 2-3% of
LFM prefill on gcc 12.2. Not chased further; recorded so the next window on
these files knows its base moved, and so a later tree that "wins" 2-3% on
LFM prefill without touching it is read with that in mind. C1 above is
measured against `1546a5a`, so its gain is net of this.

### A vector GeGLU, priced by a probe, not built

GeGLU is core's scalar `erff` (3.5% of a Spark-1.7B prefill, 0.77 ms of a
decode token in the timing build). A vector erf is a new `kernels.h` entry
(ref, neon, neon-dp, avx2, kcheck) and a perplexity gate, so it was priced
first: the same binary with `ew_geglu` calling `pn_k_swiglu` instead (wrong
values, a vector activation's cost), ABBA against C1, 18:44-18:50, 0x0:

| | prefill ms, A / B | decode ms, A / B |
|---|---|---|
| spark-x2.5-1.7b, quad 2 (quad 1 discarded: a build ran on the board during it) | 7027.8 7032.5 / 6982.3 6912.6: **-1.1%** | 7137.8 7147.2 / 7140.2 7119.7: -0.2% |
| spark-x2.5-4b, two quads | 16346.5 16318.0 16530.8 16349.5 / 16104.2 16085.1 16141.7 16107.8: **-1.6%** | 13451.2 13556.5 13455.5 13632.6 / 13503.1 13476.8 13441.7 13419.6: -0.3% |

So the whole of the prize is about +0.4% of score on the Spark files, less
whatever a vector erf costs over a vector SiLU: GeGLU at prefill is a 1.7 MB
elementwise pass as much as it is an `erff`. Left for whoever owns the
kernel contract; it is not in this section's files.

| | | |
|---|---|---|
| SW1 | SwiGLU on the LFM files is memory bound, not arithmetic bound: 0.36 ms a call on the 350M for 295k elements (3.5 MB of traffic, 10 GB/s), 0.80 ms on the 1.2B (7.9 GB/s), where the same vector SiLU does a 230M call at 15 GB/s. `pn_swiglu` splits the flat [T][I] run into four contiguous pieces, so each core reads columns the gate and up matmuls wrote on the other three. Split it the way `mm_worker` splits those matmuls' rows (each core the same column range of every row) and each core reads back what it wrote. Bit-exact (`pn_k_swiglu` is checked to give the same bits wherever the run is cut). Predict swiglu -40% and prefill -1.5% (350M), -1% (1.2B); decode untouched (T = 1 keeps the old split) |

**SW1 measured: under what this compiler can resolve. Not kept.** A probe
build (a `pn_swiglu_rows` beside `pn_swiglu`, called from `arch/lfm2.c`
only), bit-exact against C1 (`logits --all` and last-position logits
identical on the 350M). ABBA, C1 (A) against SW1 (B), 18:52-18:54, 51.6 ->
59.8 C, 0x0, membw 13.84/13.09/12.98/12.33 -> 13.85/13.32/12.87/12.42:

| | prefill ms, A | B | by quad | decode |
|---|---|---|---|---|
| lfm2.5-350m | 1140.4 | 1128.8 (-1.02%) | -1.02 / -1.83 / -1.98% | +0.39% |
| lfm2.5-230m | 660.2 | 661.0 (+0.12%) | +0.23 / +0.31 / -1.31% | +0.01% |
| lfm2.5-1.2b | 3829.3 | 3797.8 (-0.82%) | -0.74 / -0.74 / -0.45% | -0.39% |

A third of the predicted -1.5% on the 350M, nothing on the 230M, and every
number inside the 1.5% that link layout alone moves prefill by on gcc 12
(the section above measured 2-3% from a commit that touched no LFM code).
Keeping it would mean a second SwiGLU entry point or a signature change in
every arch for a gain this clock cannot confirm. Reverted; the memory-bound
SwiGLU stays priced at 1-2.5% of an LFM prefill, and the whole of it is
more likely in fusing SiLU into the w_down quantiser's read (the Llama
section's item 3) than in where the pass runs.

The same objection was checked against the gemv before writing anything
there: a q4_0 decode dot two rows at a time, which would share the
activation's loads at the hidden-1024 widths where the gemv is issue bound,
is `t4` in "Spark-X2.5 4B on a Pi 5, second pass" (-8.6%, two lockstep rows
defeat the A76 prefetcher's one stream per core). Not retried.

### The quality record for L1 and S1

`ppl --dump-nll` cannot see L1 or S1 (it runs `pn_forward_logprobs`, which
keeps every column), so the paired test is taken on the path that changed:
24 prose prompts cut from this tree's README, 500-900 characters (two to
four chunks, so the keep-0 chunks and the kept column both run), each
prompt's last-position distribution from `1546a5a` (A) and from `1546a5a`
+ L1 + S1 + C1 (B), each scored as KL against the same file's fp32 path
(`PN_NO_I8`) over the ids both top-500 lists share, renormalised. Paired t
of B - A, on this board, `-c 2048`:

| | mean KL, A | B | t | prompts bit-identical |
|---|---|---|---|---|
| spark-x2.5-4b | 6.59394e-4 | 6.59441e-4 | +0.40 | 0 / 24 |
| spark-x2.5-1.7b | 1.13761e-3 | 1.13585e-3 | -0.28 | 0 / 24 |
| lfm2.5-1.2b | 3.45673e-3 | 3.45785e-3 | +1.19 | 3 / 24 |

(The avx2 build on the desktop, spark-x2.5-1.7b, the same 24: t = -0.66.)
|t| < 2 on every file: the kept column's trip through the gemv rather than
the panel moves the last bit and, once in a while, an int8 rounding step
downstream of it (Spark-4B's 350-token prompt moved one logit by 1.1e-2),
and neither direction is closer to fp32 than the other.

## Where this leaves the six files

The README protocol on the final tree (`1546a5a` + L1 + S1 + C1, the build
this branch gives merged with main), 19:42-19:49, 55.4 -> 63.7 C, 0x0,
100.00% resident and no swap on every file, five `--no-warm` runs, medians;
membw at the end 13.86 / 13.38 / 12.76 / 12.41:

| file | prefill tok/s | decode tok/s | MB/token | weights floor at 13.35 GB/s | decode of it | + KV at 512-576 |
|---|---|---|---|---|---|---|
| lfm2.5-230m | **774.2** (770.7-776.3) | 73.7 (72.5-74.1) | 161.7 | 12.11 ms | 89.3% | 93% |
| lfm2.5-350m | **449.3** (449.0-450.1) | 52.4 (52.0-52.6) | 231.9 | 17.37 ms | 91.0% | 93% |
| lfm2.5-1.2b | **133.5** (125.7-134.0) | 17.4 (17.2-17.7) | 723.4 | 54.19 ms | 94.3% | 95% |
| lfm2.5-2.6b | **55.6** (55.4-55.9) | 7.8 (7.6-7.8) | 1642.7 | 123.05 ms | 96.0% | 96.5% |
| spark-x2.5-1.7b | **72.7** (72.1-73.1) | 9.0 (8.8-9.0) | 1402.6 | 105.07 ms | 94.6% | 97% |
| spark-x2.5-4b, `-c 2048` | **31.3** (31.3) | 4.7 (4.6-4.7) | 2672.9 | 200.22 ms | 94.1% | 97% |

The score, `prefill^0.25 * decode^0.75`, chained through the ABBA windows
from `e62fe18`: L1 then C1 on the LFM files +1.31 then +1.66% (230M), +1.50
then +1.20% (350M), +1.22 then +0.98% (1.2B), +0.84 then +0.80% (2.6B);
S1 on the Spark files +0.66% from prefill alone (the 1.7B's window read
+0.24% because its decode drew +0.57% of noise) and +0.77%. Net of the 2-3%
of LFM prefill `1546a5a`'s layout took back, which C1's window already
includes.

What is left, priced and not built:

- **Decode is the gemv.** Every matrix role is within 1-3% of `gemvbench`
  on the same matrices. The 2.6B and the two Spark files sit at 94-96% of
  their weight floor and 97% with the KV read; the hidden-1024 LFM files at
  89-91%, because their q4_0 rows at cols 1024 hold 12.5 GB/s where every
  other width holds 13.1 (issue at 92% of the two-reader budget, as the
  q4_0 section's `l1` table said before the kernel existed). R1 and `t4`
  close the two obvious doors on that: a third reader loses 5-7%, two rows
  in lockstep lose 8.6%.
- **A vector GeGLU**: about -1.1% (1.7B) and -1.6% (4B) of Spark prefill by
  the probe above, 0.2-0.3% of decode; a `kernels.h` entry and a
  perplexity gate.
- **Spark-1.7B decode attention**: 3.22 ms a token against a 2.46 ms KV
  read. Two kv heads over four cores make four items of two query rows,
  four FMA chains where the A76 wants eight (the llama section's issue
  story); splitting by position instead (G 4 on every core, a partial
  softmax merged across items) is worth up to 0.7 ms, 0.7% of decode, and
  is neither bit-exact nor small. The 4B already runs G 4 per item.
- **SwiGLU and the w_down quantiser**: 1-2.5% of LFM prefill, 5% extra on
  Spark's w_down; SW1 above says where the pass runs is not the lever, so
  the fusion (SiLU inside the quantiser's read) is.
- The chunk (the Llama section's O2) is still the largest prefill lever
  on every file here, and still a policy beyond this file.

`1546a5a`'s 2-3% on LFM prefill is a layout effect and not an LFM change;
a later tree that moves LFM prefill by that much without touching it
should be read with that in mind. How C1 took more off prefill than the
conv's own time in the timing build (44 / 60 / 124 ms against 37 / 45 /
105 ms on the 230M / 350M / 1.2B) is not established here; the explanation
offered with C1 (the old loop's effect on the caches the out_proj reads)
was not measured.


# A vector GeGLU on pi5c: Spark-X2.5's erf as a rational — 2026-09-23

Board: **pi5c** (4 GB Pi 5, NVMe, metal case), `performance`, gcc 12.2.0,
glibc 2.36; tree `de40d9f` (the LFM2.5 / Spark section above merged). Files
`spark-x2.5-1.7b.pnf` (all q6_k, FFN 6656 x 28 layers) and
`spark-x2.5-4b.pnf` (q4_k, FFN 10240 x 36 layers, `-c 2048`). The only arch
that calls `pn_geglu` is `arch/spark.c` (`grep -rn geglu arch core`).

## Hypothesis, written before the edit

| | | |
|---|---|---|
| G1 | GeGLU becomes a `kernels.h` entry, `pn_k_geglu`, the way `pn_k_swiglu` did: ref is core's scalar erf form on the platform's `erff`, neon and avx2 run that same loop, and neon-dp computes erf four lanes at a time as z*P(z^2)/Q(z^2), a (5,5) rational fitted minimax on [0, 3.9192] (past which `erff` itself rounds to 1) with P's constant pinned to 2/sqrt(pi), one divide like `silu4`, and 1 + erf, the half and the two products in ref's order so that only erf differs. The probe above (`ew_geglu` calling `pn_k_swiglu`) priced a vector activation at -1.1% (1.7B) and -1.6% (4B) of prefill and 0.2-0.3% of decode. Predict the `pn_geglu` op in the timing build 246 -> ~60 ms of a 1.7B 512-token prefill and 0.77 -> ~0.2 ms of a decode token; end to end prefill -1 to -1.5%, decode -0.3 to -0.5%, which is inside what a relink alone moves on gcc 12, so the per-op number carries it. Not bit-exact: the fp32-evaluated rational is ~3.6e-7 from erf at worst (a desktop exhaustive sweep, the next section), so it takes the paired nll on both files |

Prior art, found in this log after G1 was written: s3 in "Spark-X2.5 4B on a
Pi 5" (2026-09-16, gcc 14.2, the pre-release `spark-4b`) vectorised an
Abramowitz & Stegun 7.1.28 erf inside core, measured prefill -0.7% and
decode +0.3%, and was reverted; s3b priced the whole GeGLU there at 0.91%
of prefill. G1 differs in the instrument (the per-op timing build, which
s3 did not have), the board, compiler and file (GeGLU is 3.5% of a
Spark-X2.5-1.7B prefill on this tree, per the section above, after the
panels got faster), and in living in the backend with ref's operations
around it. The approximation is of the same order: s3 measured 9.5e-7
absolute against `erff` over [-30, 30]; this one is at most 1.4e-6
absolute there (2.7e-7 of |x| at x = 5.38, below).

## The erf question

ref is the platform's `erff`, and that is not one function. Exhaustive
sweeps of every float (scratch harnesses, not committed):

| | max error | where |
|---|---|---|
| desktop glibc 2.43 `erff` against erf in double | 2.98e-8 = half an ulp of 1 | correctly rounded, as far as the sweep can see |
| pi5c glibc 2.36 `erff` against erf in double | 5.1e-8, 0.86 ulp | z = 0.814 (fdlibm's form) |
| the rational in fp32 (fma Horner, one divide) against erf, desktop | **3.84e-7**, 6 ulp of 1 | z = 3.64 |
| the same coefficients evaluated in double | 3.3e-8 | the fit itself |

So a vector erf that is bit-exact against ref on the desktop is wrong on the
Pi and the other way round, and a Pi-exact one means reproducing fdlibm's
five branches, two of which call `expf` twice, together with glibc 2.36's
table-driven double `expf` and whatever fused multiply-adds its build
chose: every branch computed for every vector, well over twice the work of
the rational, and wrong again on a newer glibc. Not built. The rational's
own floor is the fp32 evaluation (a quotient of two sums near 110 at z =
3.6), not the fit; getting under it needs erfc through an exponential above
z = 1, about twice the operations. The per-op numbers below suggest that
might cost little (prefill GeGLU now runs at two thirds of membw), but
nothing downstream can see 3.8e-7, and the nll below says so, so it is
priced here and not built.

The shipped kernel, swept over every float x on pi5c with b = 1 against
ref's loop on the board's own `erff` (`tests/gsweep`, scratch): 0.66% of
all floats differ in any bit (most floats are too small or too large for
erf to matter); worst **5.31e-7 of |x|/2** (x = 5.384, where 1 + erf also
rounds), i.e. the activation is within 2.7e-7 of |x| of ref's everywhere;
4.64e-7 of |x|/2 from gelu in double, where ref itself is 2.17e-7 from it.
kcheck's metric (error against double, less 2.4e-7 of |want| for the two
products) reads 3.84e-7 at worst over every float against its bound of
6e-7. gelu(+-0), the saturation (exactly x, and -0, at kcheck's points past
|x| = 6), inf, -inf (NaN, as ref: -inf * 0) and NaN all match ref.

## G1 measured

**Output**: the plumbing commit (neon, avx2, ref and neon-dp all on ref's
loop) is md5-identical to `de40d9f` on both Spark files (`logits --all`
over a README prompt, last-position logits on two prompts, two greedy
continuations), on the desktop's avx2 build and on pi5c's neon-dp build;
the `neon` backend built on pi5c with the vector kernel in the tree is
identical to its base as well. With the vector erf on neon-dp, every logit
hash moves (it is not bit-exact) and both greedy continuations stay
identical on both files. How far the last-position distribution of a
5-token prompt ("The capital of France is", top 50) moves, max |d logprob|:

| | 1.7B | 4B |
|---|---|---|
| base against G1, the shipping int8 path | 0.295 | 0.633 |
| base, int8 path against its own fp32 path (`PN_NO_I8`) | 0.221 | 0.430 |
| base against G1, both on the fp32 path | 0.0026 | 0.0022 |

A 3e-7 change amplifies to 2e-3 even on the fp32 path (the fp16 KV cache
rounds it to a step of 2^-11 somewhere), and on the int8 path it moves an
activation across a quantisation step and the answer by as much as
quantisation itself moves it. So a short prompt's logits are not the
instrument for a change this size; the paired nll over 8192 positions is. `tests/kcheck` 0 failures on pi5c (geglu at the
4B and 1.7B widths: 2.4e-7 and 2.3e-7 of x*b/2; the points 1.0e-7).

**Quality**: `pinfer ppl --dump-nll` over 8192 positions of the pinfer
design brief (`~/ppl.txt`), `-c 8192`, base (A) against G1 (B),
`pinfer-tools nllcmp`:

| | ppl A | ppl B | difference | paired s.e. | t |
|---|---|---|---|---|---|
| spark-x2.5-1.7b | 14.5172 | 14.5061 | -0.0008 nats | 0.0007 | **-1.03** |
| spark-x2.5-4b | 9.6304 | 9.6325 | +0.0002 nats | 0.0006 | **+0.36** |

|t| < 2 on both: indistinguishable.

**Per op**: the timing build (`clock_gettime` around `pn_geglu`, split by
width; not committed) of `de40d9f` (At) and G1 (Bt), two ABBA quads a
file, 21:37-21:44, 52.7 -> 63.1 C, 0x0, 100.00% resident, `--no-warm
--draft 0`. Prefill is the 216 (1.7B) / 280 (4B) chunk-wide calls of one
512-token bench, decode the 64-token run's calls (plus the prompt's last
column on the last layer):

| ms, median of 4 [range] | At | Bt | change |
|---|---|---|---|
| 1.7B GeGLU, 512-token prefill | 247.1 [246.4-250.6] | **130.0** [127.5-132.7] | **-117 ms, -47%** |
| 1.7B GeGLU, a decode token | 0.881 [0.863-0.947] | **0.436** [0.401-0.450] | -0.45 ms, -51% |
| 1.7B bench prefill / decode | 7054.6 / 7153.4 | 6926.1 / 7088.0 | **-1.82%** / -0.91% |
| 4B GeGLU, 512-token prefill | 497.2 [492.7-501.4] | **284.4** [280.7-289.1] | **-213 ms, -43%** |
| 4B GeGLU, a decode token | 1.448 [1.431-1.518] | **0.683** [0.633-0.717] | -0.77 ms, -53% |
| 4B bench prefill / decode | 16500.9 / 13560.8 | 16209.2 / 13598.2 | **-1.77%** / +0.28% |

Every Bt run is below every At run on both ops of both files. Prefill
GeGLU now moves 92.0 M (1.7B) and 183.5 M (4B) elements at 12 bytes each
(read a, read b, write a) in 130 and 284 ms: 8.5 and 7.7 GB/s, two
thirds of the four-reader membw for a pass whose 5-8 MB chunk does not fit
the 2 MB L3, so most likely the memory and not the erf is most of what it
costs now; the prediction of ~60 ms assumed it would stay compute bound. Decode is 6656 / 10240 elements a call, 15-19 us
a call on four cores, most of which is the dispatch.

**End to end**: the shipping build, ABBA x3 on each file, with a relinked
same-code control: C is G1's tree with neon-dp's `pn_k_geglu` put back to
ref's scalar loop, which links byte-identical to the plumbing commit
(`7f22481`, md5 of the binary e7639eca2c48 both): the same bits as A,
checked by hash, and a different link.
21:44-22:04, 52.7 -> 63.1 C, 0x0 every quad, 2.4 GHz, 100.00% resident
both ends, `-c 2048 --no-warm --draft 0`, membw 13.83/13.27/12.89/12.41
-> 13.82/13.45/12.97/12.34:

| | prefill ms, A (6) | B (6) | by quad | decode ms, A | B | by quad | score |
|---|---|---|---|---|---|---|---|
| 1.7B, A vs G1 | 7032.6 [7022.4-7164.1] | 7017.0 [6992.7-7044.6] | -0.26 / -0.24 / -1.26% | 7136.9 | 7158.2 (+0.30%) | +0.99 / +0.35 / -0.18 | -0.17% |
| 1.7B, A vs control | 7095.0 [7023.6-7143.6] | 7084.6 [7029.0-7180.3] | -1.07 / +0.83 / +0.40% | 7118.5 | 7132.4 (+0.20%) | +1.39 / -2.28 / +1.28 | -0.11% |
| 4B, A vs G1 | 16362.4 [16329.2-16466.3] | **16151.9** [16128.9-16236.8] | **-1.50 / -1.14 / -1.21%** | 13658.0 | **13529.2 (-0.94%)** | -1.11 / -1.36 / -0.64 | **+1.04%** |
| 4B, A vs control | 16423.2 [16303.3-16617.5] | 16409.8 [16371.7-16441.5] | -0.23 / -0.60 / -0.09% | 13618.3 | 13582.2 (-0.27%) | -0.21 / -0.67 / -0.55 | +0.22% |

- **4B**: prefill -1.29%, every quad -1.1 to -1.5%, ranges disjoint, where
  the control's quads read -0.1 to -0.6%. Outside the control. Decode
  -0.94% is more than the op's 0.77 ms (0.36% of a token) accounts for;
  the rest is the -0.2 to -0.7% the control shows on decode.
- **1.7B**: prefill -0.22%, decode +0.30%, **inside the control's spread**
  (its quads read -1.1 to +0.8% prefill and -2.3 to +1.4% decode on the
  same code). The per-op saving, 117 ms, is 1.7% of this prefill, and the
  timing build (another link of the same source) shows all of it end to
  end (-1.82%); this link of G1 does not. That is the gcc 12 layout
  effect the section above measured at 2-3% on LFM, in the other
  direction here: in the shipping binaries `mm_worker` sits at 0 mod 64 in
  A and C and at 32 in G1, but also at 32 in the timing G1 that shows the
  full gain, so that alone is not it. Not chased further.

**Kept.** The per-op win is unambiguous on both files (-43 to -47% of the
op at prefill, -51 to -53% at decode, no overlap in any range), the nll
is indistinguishable on both (t -1.03, +0.36), the 4B moves outside its
control by +1.04% of score, and the kernel is 60 lines in the one file
allowed to be dense, next to the `silu4` it mirrors. The 1.7B's
end-to-end number is inside the control and is recorded as that.

---

# The prefill chunk and the parallel floor: two engine-wide constants, on pi5-8gb — 2026-09-23

Board: **pi5-8gb** (192.168.86.91, all-metal case; hostname prints
`pi5-4gb`), `performance`, **gcc 12.2.0**, tree **`1546a5a`**. The two
numbers are core's, not this backend's: `PN_CHUNK` (core/pinfer.h, the
prompt chunk, 64) and `PN_PAR_MIN` (core/pool.c, the work below which
`pn_parallel_for` stays on the calling thread, 3072, set at M0 and never
measured). They are logged here because this is the board they were
measured on; the Pi 3 (192.168.86.155, backend `neon`) was used for memory
fit only.

## What the chunk sizes, priced from the code

`grep -rn PN_CHUNK core arch backend tools tests`, and what each use costs
per column of chunk:

| use | size | touched when |
|---|---|---|
| `c->x`, `c->xn` | 2 x hidden x 4 B | every prompt |
| `c->s[0..5]` | 6 x max_act x 4 B (upper bound: each arch writes q, k, v, att at their own widths and the two MLP buffers at intermediate) | every prompt |
| `c->xq`, `xqd`, `xqs` | widest + 8 x (widest/32 + 1) B | every prompt |
| a **window** layer's ring headroom | n_kv x head_dim x 2 x 2 B per window layer | once the ring wraps |
| a full-attention layer's headroom | the same, per full layer | **never**: slot = pos mod (max_ctx + C) and pos < max_ctx, so it is address space only |
| `c->logits_all` | vocab x 4 B | `ppl`, `logits --all`, the drafter's verify never (it has its own `[k+1][vocab]`) |
| `serve`'s echo-logprobs buffer | vocab x 4 B | `/v1/completions` with `echo` and `logprobs` only |
| adapters `t`, `tp`, `u` | rank, rank_pad, rows_max floats | a LoRA is loaded |
| sampler `undo`/`save`, `pn_think.kind`, the delta rule's `decay`/`beta` | C ints/floats on the stack or in a struct | always; under 1 KB |

Per file (`pn_model` fields read by a scratch program linked against the
engine; MB = 1e6 B):

| file | hidden / max_act / widest / vocab | scratch + ring, C = 64 / 96 / 128 / 256 | `logits_all`, C = 64 / 128 / 256 |
|---|---|---|---|
| smollm2-135m | 576 / 1536 / 1536 / 49152 | 2.8 / 4.2 / 5.6 / 11.1 | 12.6 / 25.2 / 50.3 |
| lfm2.5-230m | 1024 / 3072 / 2560 / 64402 | 5.4 / 8.2 / 10.9 / 21.8 | 16.5 / 33.0 / 65.9 |
| lfm2.5-350m | 1024 / 4608 / 4608 / 64402 | 8.0 / 12.0 / 15.9 / 31.9 | 16.5 / 33.0 / 65.9 |
| granite-4.0-350m | 1024 / 2048 / 2048 / 100352 | 3.8 / 5.8 / 7.7 / 15.3 | 25.7 / 51.4 / 102.8 |
| smollm2-360m | 960 / 2560 / 2560 / 49152 | 4.6 / 6.9 / 9.3 / 18.5 | 12.6 / 25.2 / 50.3 |
| minicpm5-1b | 1536 / 4608 / 4608 / 130560 | 8.2 / 12.4 / 16.5 / 32.9 | 33.4 / 66.8 / 133.7 |
| qwen3.5-0.8b | 1024 / 6144 / 3584 / 248070 | 10.2 / 15.4 / 20.5 / 41.0 | **63.5 / 127.0 / 254.0** |
| llama-3.2-1b | 2048 / 8192 / 8192 / 128256 | 14.3 / 21.4 / 28.6 / 57.1 | 32.8 / 65.7 / 131.3 |
| lfm2.5-1.2b | 2048 / 8192 / 8192 / 64402 | 14.3 / 21.4 / 28.6 / 57.1 | 16.5 / 33.0 / 65.9 |
| spark-x2.5-1.7b (21 window layers) | 2048 / 6656 / 6656 / 131072 | 14.6 / 21.8 / 29.1 / 58.2 | 33.6 / 67.1 / 134.2 |
| spark-x2.5-4b (27 window layers) | 2560 / 10240 / 10240 / 131072 | 24.9 / 37.4 / 49.9 / 99.7 | 33.6 / 67.1 / 134.2 |
| qwen3.5-9b-mimo26 | 4096 / 12288 / 12288 / 248077 | 22.0 / 32.9 / 43.9 / 87.8 | 63.5 / 127.0 / 254.0 |

So the chunk costs a small file under 16 MB more at 128 for a chat or
bench (the scratch column, an upper bound), and the one use that is large
is `logits_all`, which only `ppl` and `logits --all` touch: 63.5 MB more at
128 on a 248k-vocab Qwen3.5. That buffer does not have to follow the prompt
chunk at all; the lm_head could run in 64-column slices of it.

What the chunk means rather than costs: it bounds the sampler's undo
(`pn_sampler_rewind`), a light snapshot's reach and a window ring's slack.
The only caller of all three is the drafter, which rewinds at most
`PN_DRAFT_MAX + 1` positions, so a larger chunk only lengthens a reach
nothing uses.

## Hypotheses, written before measuring

| | | |
|---|---|---|
| C1 | **128 is faster on a 512-token prompt.** `gemvbench` over the llama layers read 129 GMAC/s at T = 64 and 138 at T = 128 (the Llama section, O2): a fixed per-panel cost (pack plus the weight read) of about 9.5 columns. Matmuls are 89% of a 1B prefill, so predict **prefill -5 to -6% on llama-3.2-1b**, a little less where the panel is a smaller share (qwen35: the recurrence and conv; lfm2: the conv), about -3% at 96, and **decode flat** (T = 1 never sees C). 256: the same fit gives another -3%, but `xq` at T = 256 x 8192 is 2 MB, four times an A76's L2, so predict it gains less than that or loses |
| C2 | **A 64-token prompt is flat** at every C (one chunk of 64 either way; only allocation sizes differ). A 100-token prompt is one chunk at 128 where it is 64 + 36 at 64: predict it is **faster** at 128, not slower |
| C3 | **Every output hash is identical** at every C: an int8 dot is exact whatever kernel computes it and the column split only changes which kernel (panel, `gemm_small` at T <= 8, the decode dot for the kept column), attention's block worker is bit-exact against the item worker by construction, and a delta-rule chunk boundary is invisible. If a hash moves, one of those claims is wrong |
| C4 | **Peak RSS of a chat or bench** grows by the touched part of the scratch column only: under the table's upper bound (llama-3.2-1b +14 MB at 128) |
| P1 | `PN_PAR_MIN`: at decode every row-wise op (norm, rope, quantise, cache store) already stays serial (n = T = 1); what the threshold moves is the elementwise ops (the adds, SwiGLU, the gate, the conv) whose n is elements. The MiMo section priced a 4096-float add at 16 us on four threads against about 2 on one. Predict raising the floor until no T = 1 op splits removes **tens of dispatches a token** and moves decode by **0.1-0.3%**, likely inside the spread on the small files; prefill does not move while the floor stays below a T = 64 op (64 x 576 = 36864 on the narrowest file) |

## Output identity: C3 holds on four files and fails on the q4_0 one, for a reason older than the chunk

`hashes.sh` per file per build: `logits --ids` over synthetic prompts of
90, 200 and 300 tokens, both the whole `[n][vocab]` dump (the `all` path)
and the last position's top 40 in JSON (the prefill path, T1 included);
the last position after 1100 tokens at `-c 2048` (past Spark's 512-token
window and its ring's wrap); 48 and 160 greedy tokens with and without the
drafter; 160 sampled tokens with and without it; `ppl -c 1024 --dump-nll`.
Builds C = 64, 96, 128, 256, plus the floor's two extremes below.

| file | 96 | 128 | 256 | `PN_PAR_MIN` 65536, "never at T = 1" |
|---|---|---|---|---|
| llama-3.2-1b (q4_k) | identical | identical | identical | identical |
| qwen3.5-0.8b (q6_k) | identical | identical | identical | identical |
| spark-x2.5-1.7b (q6_k) | identical | identical | identical | identical |
| minicpm5-1b (q4_k/q6_k) | identical | identical | identical | identical |
| lfm2.5-350m (**q4_0**) | identical | **the 200-token prompt differs** | the same | identical |

The one difference is the 200-token prompt, which is 64 + 64 + 64 + **8**
at C = 64 and 128 + 72 at 128. Eight columns is `PN_SMALL_T`: for q4_0,
q4_1 and q8_0, `pn_k_gemm_i8` sends T <= 8 to `gemm_small` (the verify
kernel) and anything wider to the panel, and the two sum the per-block
float products in different orders. The proof is a build with `PN_SMALL_T`
set to 1 (every T > 1 through the panel): at C = 64 it gives exactly the
128 build's hashes for the 200-token prompt. So the chunk does not change
arithmetic; it changes which prompt lengths end in a tail short enough for
the other kernel, and that is already true at 64 for every prompt of 64k + 1
.. 64k + 8 tokens. q4_k and q6_k have no second kernel below the panel,
which is why the other four files cannot tell the builds apart.

How far the two kernels disagree, `ppl -c 200 --dump-nll` (the eight tail
positions are the only ones that differ): |d nll| 0.0004 to 0.120, mean
0.038 nats. For scale, the same file on the same text, per position against
`ref`: avx2 mean |d| 0.068, neon-dp 0.066, max 0.50. The LFM2.5-350M logit
is that sensitive to the last bit, and the tail sits inside the spread every
backend already has against the definition.

Snapshot reach, the sampler's undo and the drafter: a larger chunk only
lengthens the reach, and the drafter's rewind is at most `PN_DRAFT_MAX + 1`;
the drafter hashes above (greedy and sampled, with and without it) are
identical at every C on every file.

## First pass: 64 / 96 / 128 / 256 on `1546a5a`

`pinfer bench --no-warm --draft 0` with `PN_BENCH_PP` / `PN_BENCH_TG`, the
four builds in ABCD DCBA quads, three quads a window (two for 64 tokens),
the page cache dropped and the file read once per window, 0x0 and 2400 MHz
at both ends of every window, 50-64 C, membw 13.85/13.3/12.9/12.45 at both
ends. Medians of six; the bracket is the range of the three per-quad paired
ratios; decode after the prompt. RSS is `/usr/bin/time -v` peak of the same
run.

512-token prompt, 64 decoded (prefill ms / decode ms):

| file | 64 | 128 | 96 | 256 |
|---|---|---|---|---|
| llama-3.2-1b | 4059.6 / 4257.4 (1092.9 MB) | 3968.0 **-2.26%** [-3.8..-1.1] / -0.25% (1108.5 MB) | 4001.8 **-1.42%** [-2.3..-0.8] / -0.73% (1100.4 MB) | 4256.1 **+4.84%** [+4.3..+5.1] / -0.10% (1140.0 MB) |
| qwen3.5-0.8b | 2877.6 / 3567.3 (735.5 MB) | 2854.6 **-0.80%** [-0.9..-0.6] / +0.07% (746.2 MB) | 2873.8 -0.13% [-1.0..+1.3] / +0.45% (741.5 MB) | 2928.8 **+1.78%** [+1.6..+2.0] / +0.22% (767.4 MB) |
| lfm2.5-350m | 1242.7 / 1258.7 (334.5 MB) | 1245.3 +0.21% [-2.7..+0.1] / -3.22% (343.0 MB) | 1238.2 -0.36% [-3.1..-0.2] / -3.17% (338.5 MB) | 1451.8 **+16.82%** [+15.9..+22.0] / -3.26% (359.9 MB) |
| spark-x2.5-1.7b | 7318.4 / 7125.8 (1506.0 MB) | 7059.0 **-3.54%** [-4.0..-3.4] / -0.14% (1520.4 MB) | 7163.8 **-2.11%** [-2.2..-2.2] / +0.02% (1512.9 MB) | 7135.0 **-2.50%** [-3.0..-2.0] / +0.03% (1549.9 MB) |

(LFM2.5's "decode -3.2%" is the 64 binary's alone: its six decode runs
alternate 1212-1234 and 1283-1299 ms where every other build sits at
1210-1226, a layout effect of that one link, which is why the final pass
below carries a relinked control.)

100-token prompt (one chunk at 128 and 256, 64 + 36 at 64, 96 + 4 at 96):

| file | 64 | 128 | 96 | 256 |
|---|---|---|---|---|
| llama-3.2-1b | 787.5 | 756.7 **-3.92%** [-4.7..-3.8] | 812.2 **+3.13%** | 757.5 **-3.82%** |
| qwen3.5-0.8b | 578.1 | 563.2 **-2.58%** [-2.9..-2.4] | 597.2 **+3.31%** | 564.8 **-2.31%** |
| lfm2.5-350m | 241.2 | 240.1 -0.48% [-0.8..+0.1] | 249.8 **+3.54%** | 241.6 +0.17% |
| spark-x2.5-1.7b | 1408.8 | 1343.3 **-4.65%** [-6.3..-3.7] | 1437.8 **+2.05%** | 1341.0 **-4.82%** |

64-token prompt (one chunk of 64 at every C): llama +1.02% at 128 [+0.7..+4.7],
+1.21% at 256; qwen, lfm2 and spark within +0.08 .. +0.74% at every C.

C1 half right: 128 is the fastest of the four on every file at 512 tokens,
by less than predicted (-0.8 to -3.5%, not -5 to -6%). 256 loses on three
files of four, by 17% on LFM2.5: at T = 256 the `[T][act]` fp32 buffers of
a 1B are 8 MB each, and the elementwise passes between the matmuls go to
DRAM. 96 is a trap for short prompts: 96 + 4 puts four columns through
`gemm_small`, +2 to +3.5% at 100 tokens. C2 holds for 64 tokens and the
100-token prompt is 0.5-4.7% faster at 128, as predicted.

## Peak RSS, and whether the small files still fit

The Pi 3B+ (192.168.86.155, backend `neon`, gcc 14.2, 905 MB, `-c 1024`
as in README), one run of each build, `bench` (512 + 64) and `ppl` over a
600-token text at `-c 512`, MiB:

| file | bench, 64 -> 128 | ppl, 64 -> 128 |
|---|---|---|
| lfm2.5-230m | 177.8 -> 184.0 (+6.2) | 188.8 -> 210.4 (+21.6) |
| smollm2-135m | 170.6 -> 174.8 (+4.2) | 171.5 -> 187.3 (+15.8) |
| lfm2.5-350m | 247.4 -> 255.7 (+8.3) | 258.3 -> 282.2 (+23.9) |
| granite-4.0-350m | 317.6 -> 323.0 (+5.4) | 328.0 -> 358.0 (+29.9) |
| smollm2-360m | 420.3 -> 427.4 (+7.1) | 412.2 -> 431.3 (+19.1) |
| minicpm5-1b | 587.0 -> 596.4 (+9.4) | 713.8 -> 755.0 (+41.2) |
| qwen3.5-0.8b | 644.7 -> 659.2 (+14.6) | 703.3 -> 768.5 (+65.2) |

Every file still runs at `-c 1024` on the Pi 3 at 128, and the two a 512 MB
Zero 2 W is said to run stay under 256 MiB. C4 holds: a chat or bench pays
4-15 MiB, well under the table's upper bound, and `ppl` pays the
`logits_all` column, 16-65 MiB. On the Pi 5 (4 threads, default context):
+15.6 (llama-3.2-1b), +10.7 (qwen3.5-0.8b), +8.5 (lfm2.5-350m), +14.4 MiB
(spark-x2.5-1.7b).

These are memory measurements only. The Pi 3's prefill at 128 was not
measured with any protocol, and nothing here says what 128 is worth on an
A53 or an A72, whose one shared L2 (512 KB on the Pi 3, 1 MB on the Pi 4)
is an eighth and a quarter of the Pi 5's four 512 KB L2s and 2 MB L3.

## Final pass: 64 against 128 on `de40d9f`, with a relinked pair

`de40d9f` (the LFM2 short conv that walks positions over a channel tile,
and the lfm2/spark last-layer trims) landed during the first pass, so every
number from here on is on it. Four builds: `n64` and `n128` (the branch's
Makefile, `BDEFS=` for 64), and `n64r` / `n128r`, the same code with an
unused 1540-byte function in core/util.c, which moves the panel kernel by
0x640 bytes: a relinked same-code control for each side, because on gcc 12 a
link layout alone has moved an LFM2.5 prefill by 2-3%. ABCD DCBA, three
quads (two at 64 tokens), 20:29-20:47, 50-62 C, 0x0 and 2400 MHz at both
ends of every window, membw 13.82-13.85 / 12.98-13.53 / 12.84-12.91 /
12.38-12.48 across them.

Prefill ms, median of six (four at 64 tokens), paired per-quad range in
brackets:

| prompt | file | n64 | n128 | n64r (control) | n128r |
|---|---|---|---|---|---|
| 512 | llama-3.2-1b | 4063.6 | 3961.8 **-2.51%** [-2.7..-2.0] | 4103.6 +0.98% | 3956.3 **-2.64%** [-2.8..-2.3] |
| 512 | qwen3.5-0.8b | 2883.0 | 2845.2 **-1.31%** [-1.4..-1.1] | 2875.1 -0.28% | 2850.8 **-1.12%** [-1.5..-0.3] |
| 512 | lfm2.5-350m | 1140.0 | 1131.3 **-0.76%** [-7.0..-0.4] | 1137.1 -0.26% | 1131.8 **-0.72%** [-4.6..-0.6] |
| 512 | spark-x2.5-1.7b | 7031.9 | 6805.1 **-3.23%** [-3.5..-2.9] | 7040.6 +0.12% | 6805.2 **-3.22%** [-3.3..-2.8] |
| 100 | llama-3.2-1b | 790.8 | 756.4 **-4.35%** | 801.8 +1.40% | 756.4 **-4.34%** |
| 100 | qwen3.5-0.8b | 579.5 | 562.7 **-2.91%** | 579.0 -0.09% | 564.7 **-2.56%** |
| 100 | lfm2.5-350m | 223.8 | 219.0 **-2.12%** [-2.2..-1.9] | 222.1 -0.72% | 218.8 **-2.21%** |
| 100 | spark-x2.5-1.7b | 1366.1 | 1295.0 **-5.20%** [-5.4..-5.0] | 1364.9 -0.08% | 1295.3 **-5.18%** |
| 64 | llama-3.2-1b | 502.9 | 504.4 +0.31% | 510.9 +1.59% | 505.5 +0.51% |
| 64 | qwen3.5-0.8b | 372.4 | 373.1 +0.19% | 372.9 +0.12% | 373.0 +0.15% |
| 64 | lfm2.5-350m | 144.3 | 144.1 -0.14% | 143.7 -0.42% | 144.4 +0.03% |
| 64 | spark-x2.5-1.7b | 860.0 | 860.4 +0.05% | 861.7 +0.20% | 860.0 -0.01% |

Decode after the 512-token prompt, n128 against n64: -1.34, -0.28, -0.13,
+0.19%, n128r -1.06 .. +0.32%, the control -1.50 .. +0.18%: flat, as it has
to be. Peak RSS n64 -> n128: 1093.1 -> 1108.8, 735.5 -> 746.2, 335.0 ->
343.3, 1505.9 -> 1520.5 MiB.

Both 128 builds agree with each other to 0.4% on every row and both sit
under both 64 builds, so the prefill gain is the chunk and not the link: the
largest layout effect in these windows is `n64r` at +1.0 to +1.6% on
Llama-3.2-1B, under half the gain. LFM2.5-350M gains now (-0.7%) where it
was flat on `1546a5a`, which is its new conv walking a 128-position chunk
per tile as cheaply as a 64-position one.

Paired nll where the chunk changes arithmetic (C3's tails): LFM2.5-350M
(q4_0), `ppl -c 200 --dump-nll` over 61 slices of README.md, 12200
positions, 488 of which (the eight tail positions of each slice) differ:
mean nll 6.4067 -> 6.4064, difference -0.0003 nats, paired standard error
0.0002, **t = -1.58, indistinguishable**.

Peak RSS where README states one on this board (`bench -c 2048`, KiB x 1024
as README counts it), at 128: Qwen3.5-9B 5.337 -> 5.360 GB (+22.7 MB),
Granite 4.2-8b +33 MB (warm, 64 / 128 / 64). Neither file ends up at 128
(next section), so README's figures stand.

The first reading of these four files was **128 for every neon-dp build,
set at build time** (a Makefile `-DPN_CHUNK=128` in the neon-dp branch): the
fastest of 64, 96, 128 and 256 on every file at 512 tokens and at 100, flat
at 64 tokens and on decode, 8-16 MiB of peak RSS on a board with at least
1 GB, and no measurement saying a neon-dp board wanted anything else. The
wider files below say otherwise.

## The wider files: the gain shrinks with width and turns over

Same protocol (n64 / n128 / n64r / n128r, ABCD DCBA, two quads, 512-token
prompt, 8 decoded), `de40d9f`, 23:36-01:20, 0x0 at both ends of every
window, 49-64 C; `lfm2.5-1.2b`, `lfm2.5-230m` and `lfm2.5-2.6b` copied to
the board for it:

| file | widest (= max_act) | n64 prefill ms | n128 | n64r | n128r |
|---|---|---|---|---|---|
| lfm2.5-230m | 2560 (act 3072) | 661.2 | **-0.79%** [-1.1..-0.6] | -0.20% | **-0.81%** |
| lfm2.5-350m (again) | 4608 | 1140.5 | **-0.90%** [-0.9..-0.4] | -0.36% | **-0.99%** |
| qwen3.5-2b | 6144 | 6686.6 | **-2.95%** [-3.0..-2.9] | -0.36% | **-2.45%** |
| minicpm5-2b | 6144 | 8360.8 | **-2.01%** [-2.1..-2.1] | +1.48% | **-2.13%** |
| lfm2.5-1.2b | 8192 | 3844.7 | +0.80% [-0.3..+0.8] | -0.31% | -0.25% |
| llama-3.2-3b | 8192 | 11550.1 | **-1.82%** [-2.2..-1.6] | +0.33% | **-1.65%** |
| qwen3.5-4b | 9216 | 15139.7 | **-1.51%** [-1.8..-1.0] | +0.85% | **-1.07%** |
| spark-x2.5-4b | 10240 | 16295.2 | **-0.83%** [-1.1..-0.9] | +0.80% | **-0.65%** |
| k2-horizon-3.7b | 10240 | 16157.4 | **-1.16%** [-1.2..-0.8] | +0.85% | **-1.25%** |
| lfm2.5-2.6b | 10752 | 9199.6 | **+2.15%** [+1.8..+3.3] | -0.53% | **+1.16%** |
| smollm3-3b | 11008 | 11973.8 | **-1.09%** [-1.5..-0.9] | +1.36% | **-1.27%** |
| qwen3.5-9b-mimo26 | 12288 | 27853.6 | **+1.36%** [+1.1..+1.9] | +0.34% | **+1.45%** |
| granite-4.2-8b | 12800 | 32552.6 | **+1.92%** [+2.3..+2.3] | +0.18% | **+2.25%** |

With the four small files (-0.7 to -3.2% at widest 3584-8192), the pattern
is width, with LFM2 the weakest of the architectures: the gain is 1-3% up
to 9216, under 1.3% at 10240, and a loss at 10752 (LFM2.5-2.6B), 12288 and
12800; LFM2.5-1.2B is already flat at 8192 and SmolLM3-3B still gains at
11008. What grows with width is the int8 activation block the panel
re-reads for every four weight rows, chunk x widest bytes: at 128 columns
0.75 MB at 6144, 1.25 MB at 10240, 1.4-1.6 MB past it, against the A76's
512 KB L2 and the cluster's 2 MB L3. That is the likely reason, not a
measured one; the line itself is measured.

So the chunk is a function of the file as well as the backend, and it is
chosen the way the reader count is: **the backend answers `pn_k_chunk(widest)`
at load**, into `c->chunk`. neon-dp says 128 up to widest 10240 and 64
above, which is right or flat on every file measured and leaves SmolLM3-3B's
1.2% on the table (the only line that takes it also takes LFM2.5-2.6B's
loss). `neon`, `avx2` and `ref` say 64, the only length measured on them
(`neon` because the Pi 3 and Pi 4 are where 16-65 MiB matters and an A53's
or A72's L2 is not an A76 cluster's). `PN_CHUNK` becomes the most any
backend may ask for (128), sizing only what is fixed at compile time: the
sampler's undo, a step's token buffers, the delta rule's per-chunk gates.
The scratch, the window rings' slack, a light snapshot's reach,
`logits_all`, serve's echo buffer and a LoRA's scratch follow the chunk, so
a file that gets 64 costs what it did.

The committed build (`g1`: the rule and the floor below, `de40d9f` under
it) against `de40d9f` itself and against its own relink, 512 + 64 tokens,
two quads, 00:52-01:14:

| file | chunk | n64 prefill / decode ms | g1 | g1r |
|---|---|---|---|---|
| llama-3.2-1b | 128 | 4067.8 / 4245.8 | **-2.87%** [-3.0..-2.4] / -0.55% | **-2.18%** / +0.19% |
| qwen3.5-0.8b | 128 | 2872.1 / 3563.7 | **-0.81%** [-0.9..-0.9] / -0.42% | **-0.58%** / +0.48% |
| llama-3.2-3b | 128 | 11553.3 / 10771.3 | **-1.94%** [-2.0..-1.8] / **-1.31%** | **-2.22%** / **-1.36%** |
| granite-4.2-8b | 64 | 32479.9 / 27116.9 | +0.11% / -0.37% | +0.30% / -0.45% |

Output hashes of `g1` against `de40d9f` (the `hashes.sh` set above):
identical on llama-3.2-1b, qwen3.5-0.8b and spark-x2.5-1.7b; on
lfm2.5-350m the 200-token prompt differs and nothing else, the C3 tail.
`tests/kcheck` 0 failures, `make check-c check-snap check-json` clean on the
board with the build (snapcheck's light rewind is now a chunk, 128 here,
and its full one PN_CHUNK + 72, past any chunk).

And the `neon` build (the Pi 3 / Pi 4 / Zero 2 W backend), before and
after, built with `BACKEND=neon` on this board because what it allocates
does not depend on the core: peak RSS at `-c 1024`, `bench` / `ppl`, KiB,
lfm2.5-230m 181952 / 193648 -> 181440 / 193664, qwen3.5-0.8b 663696 /
720512 -> 663248 / 720528, minicpm5-1b 600752 / 731232 -> 600688 / 731216,
and every output hash identical on lfm2.5-350m and qwen3.5-0.8b. README's
Pi 3 and Zero 2 W fit claims do not move.

## The parallel floor: what a dispatch costs, and what each op is worth

The pointer first: a build that counts `pn_pool_run_n` calls and times every
`pn_parallel_for` by (n, work, parallel or not), over 32 decode tokens after
a 64-token prompt, at the floor (3072) and with no floor at all (65536: no
decode op splits), same tree, one run each:

| file | dispatches a token, floor / none | the ops the floor splits at decode | us a call, 4 threads / 1 thread |
|---|---|---|---|
| llama-3.2-1b | 145 / 129 | SwiGLU 8192, 16 a token | 25.0 (13.9 in another run) / 25.5 |
| qwen3.5-0.8b | 259 / 217 | conv 6144 x 4 taps, 18; SwiGLU 3584, 24 | 23.2 / 32.2; 10.6 / 11.4 |
| lfm2.5-350m | 125 / 99 | conv 1024 x 3, 10; SwiGLU 4608, 16 | 18.8 (9.6) / 6.1; 28.0 (11.9) / 14.2 |
| spark-x2.5-1.7b | 281 / 253 | GELU 6656, 28 | 26.8 / **71.6** |
| llama-3.2-3b | 309 / 225 | **add 3072, 56**; SwiGLU 8192, 28 | **12.9 / 1.6**; 19.7 / 25.2 |
| qwen3.5-9b-mimo26 | 473 / 289 | **add 4096, 64**; conv 8192 x 4, 24; l2 norm 32 x 128, 24; SwiGLU 12288, 32; SwiGLU 4096 and the gate, 32; q/k norm 16 x 256, 8 | **~12.7 / 2.2**; 42.6 / 43.6; 14.4 / 5.7; 25.3 / 36.6; ~13 / ~19; 12.4 / 5.8 |

So a parallel call costs about 10-13 us on this board whatever it carries
(the MiMo section's 16 us was one of the noisier samples), and what one
core takes for the same op runs from 1.6 us (an add) to 72 us (GELU with
`erff`): per element, an add is 0.55 ns, a norm 1.4, a conv tap 1.3-2.0,
SwiGLU 3.1 (the backend's vector exp), a sigmoid 8.9, GELU 10.8. A floor on
"scalar operations" treats all of those alike, so no value of it is right
for both ends. P1 was half right: the dispatches it names exist, but most
of what the floor splits at decode is an activation that *should* split.

Measured, in ABCD DCBA windows at 128 + 128 tokens (decode ms median of
six, paired per-quad range), first on `1546a5a` against a same-binary copy
(`c64b`) and then on `de40d9f` against the relinked control:

| file | 1024 | 8192 | 16384 | 65536 | never at T = 1 | control |
|---|---|---|---|---|---|---|
| llama-3.2-1b, `1546a5a` | **+1.18%** [+0.6..+2.4] | -0.31% | **+1.35%** [+1.5..+2.0] | **+1.00%** | **+1.02%** | -0.14% |
| qwen3.5-0.8b, `1546a5a` | -0.23% | -0.76% | -0.16% | -0.98% | -1.31% | -0.94% |
| lfm2.5-350m, `1546a5a` | **+2.54%** [+1.7..+4.3] | +1.14% | +0.92% | +0.99% | +0.60% | +0.58% |
| spark-x2.5-1.7b, `1546a5a` | +0.13% | **+1.79%** [+0.9..+2.0] | **+1.75%** | **+1.04%** | **+1.68%** | -0.21% |
| llama-3.2-1b, `de40d9f` | **+1.04%** [+0.4..+1.2] | +0.06% | | | | -0.37% |
| qwen3.5-0.8b, `de40d9f` | +0.23% | +1.40% [+0.5..+2.0] | | | | +0.68% |
| lfm2.5-350m, `de40d9f` | **+1.64%** | -0.12% | | | | -0.44% |
| spark-x2.5-1.7b, `de40d9f` | +0.03% | **+1.63%** [+0.8..+2.6] | | | | -0.49% |

Every direction loses somewhere: down to 1024 splits the norms and small
adds (+1.0 to +2.5% on Llama and LFM2), up to 8192 and past it sends
Spark's GELU and Llama's SwiGLU back to one core (+1.0 to +1.8%). The
spread of the controls is 0.2-0.9% on the small files, so qwen3.5-0.8b's
column is noise.

What the pointer says instead: count work in float adds and let an
activation say what its element costs. Probe `addq` (an add counts a
quarter, nothing else changed) and then `wt` (work in adds: SwiGLU x 6,
GELU x 20, the head gate's sigmoid +6 an item; the floor 16384 adds, about
9 us on one core, about one dispatch), `de40d9f`, n64 / probe / n64r:

| file | decode ms n64 | probe | control |
|---|---|---|---|
| llama-3.2-3b, `addq` | 21001.4 | 20792.8 **-0.99%** [-1.0..-0.5] | -0.11% [-0.6..+1.3] |
| qwen3.5-9b-mimo26, `addq` | 52952.2 | 52461.8 **-0.93%** [-1.0..-0.7] | -0.42% [-0.6..-0.1] |
| llama-3.2-1b, `wt` | 8332.6 | +0.52% [-1.0..+1.7] | -0.19% |
| qwen3.5-0.8b, `wt` | 7047.9 | -0.07% | +0.62% |
| lfm2.5-350m, `wt` | 2377.6 | +0.25% | +0.21% |
| spark-x2.5-1.7b, `wt` | 13995.9 | -0.60% [-0.7..-0.2] | -0.69% |
| llama-3.2-3b, `wt` | 20989.7 | 20795.4 **-0.93%** [-1.1..-0.8] | -0.24% [-0.6..-0.2] |
| qwen3.5-9b-mimo26, `wt` | 52836.5 | 52636.9 **-0.38%** [-0.5..-0.5] | +0.37% |

The two files whose hidden-size add reached the old floor (3072 and 4096
wide) lose 56 and 64 dispatches a token and gain 0.4-1.0% of decode, about
twice what the pointer's per-call difference predicted (0.38% and 0.22%):
a dispatch also costs the workers' wakeup and a cache line of the result on
another core, which a stopwatch around the call does not see. Every other
file is flat within its control, which is what the pointer says it should
be: their decode dispatches are all activations, which split either way.

**Chosen: work in float adds, floor 16384.** `pn_parallel_for`'s `work` is
now what the op costs in adds: `pn_swiglu` passes 6 per element,
`pn_geglu` 20, `pn_head_gate` its head_dim plus 17 per head for the
sigmoid (8.9 ns, measured in the qwen3.5-0.8b pointer run of the probe;
`wt` had +6 there, which changes the split of one op on one file here,
Qwen3.5-0.8B's six 2048-wide attention gates, to parallel). Everything
else - adds, norms, rope, the conv taps, the cache store - is within 3x of
an add and counts as one. The committed form is `f1` in the spin window
below: Llama-3.2-3B **-0.97%** [-1.9..-0.8] again (its third window, all
three -0.9 to -1.0%), the 9B -0.13% there (so across its three windows -0.1
to -0.9%, beyond its control in two), the rest within their controls.
Dispatches a token at decode: 309 -> 253 (Llama-3.2-3B), 473 -> 377 (9B),
125 -> 115 (LFM2.5-350M, its conv), unchanged on the other three.

## The pool's spin, measured beside the floor

`6c9247c` (another branch, from the A72 climb) raises `PN_POOL_SPIN` from
20000 polls to 1000000, because on an A72 a poll is 3.9 ns and 20000 of them
(78 us) end inside every two-reader decode matmul, so the idle workers park
and the next op pays a futex wake for each. Here a poll (the pool's own
loop, an acquire load and a `yield`) is **0.83 ns**: 20000 polls are 17 us,
1000000 are 0.83 ms, timed three times on this board. A decode matmul on
two readers of four takes 0.1-3 ms on these files, so at 20000 the other two
workers park in nearly every one, and at 1000000 they stay up through the
small files' matmuls and not the 9B's.

Five builds in one window per file, all at the branch's chunk: `n128`
(chunk only, the old floor), `f1` (+ the floor in adds), `n128s` and `f1s`
(the same with 1000000 polls), `f1r` (f1 relinked). ABCDE EDCBA, three
quads, 128 + 128 tokens, 22:32-23:34, 0x0, 50-64 C. Decode ms, median of
six, paired per-quad range:

| file | n128 | f1 | n128s | f1s | f1r |
|---|---|---|---|---|---|
| llama-3.2-1b | 8302.3 | +0.81% [-1.1..+1.3] | +0.94% [-0.4..+1.4] | +0.44% | -0.16% |
| qwen3.5-0.8b | 7112.6 | -0.80% | **-2.76%** [-3.6..-1.7] | **-3.29%** [-3.6..-2.6] | -0.78% |
| lfm2.5-350m | 2374.1 | +0.00% | +0.04% | -0.36% | +0.20% |
| spark-x2.5-1.7b | 13900.5 | -0.05% | **-0.92%** [-1.0..-0.9] | **-1.37%** [-1.9..-0.2] | +0.39% |
| llama-3.2-3b | 20980.2 | **-0.97%** [-1.9..-0.8] | **-1.08%** [-1.9..-0.6] | -0.50% | -0.74% |
| qwen3.5-9b-mimo26 | 52656.8 | -0.13% | +0.60% [+0.4..+0.8] | +0.15% | -0.08% |

Prefill moves by less than 0.6% in every column. So on this board the long
spin is worth 1-3% of decode on the files that dispatch most per token
(Qwen3.5-0.8B, 259 dispatches a token; Spark-X2.5-1.7B, 281), is flat on
Llama-3.2-1B and LFM2.5-350M, and costs 0.2-0.7% on the 9B, whose matrices
outlast even 0.83 ms of spinning, so the workers still park and the extra
spin is only burnt. With the floor in adds the two are roughly additive on
the small files and not on Llama-3.2-3B, where each alone is about -1% and
both together -0.5%: both remove the same kind of cost, a wake per dispatch.

Idle, `pinfer serve` on LFM2.5-350M (CPU time from `schedstat` over all
four threads): 10 s before any request, 77 us (20000) and 56 us (1000000);
the second after answering, 11 us and **684 us**; the next 10 s, 50 and 57
us, every thread asleep (S). The long spin burns under a millisecond after
the last op and then parks, so it costs nothing between requests.

Verdict for the Pi 5: the change pays where it was built to and does not
hurt a waiting server; it is worth taking. Its unit is polls, and a poll is
4.7 times shorter here than on an A72, so 1000000 polls buy an A76 0.83 ms
where they buy an A72 3.9 ms: if the rule is "outlast a decode matmul", it
wants stating in time, and on a Pi 5 that would be about 3-5 ms for the 9B.
That was not measured here.

# The pool's spin as a time budget, on pi5-8gb — 2026-09-24

Board: **pi5-8gb** (192.168.86.91; hostname prints `pi5-4gb`), `performance`,
**gcc 12.2.0**. Base: main `746baf2` with `6c9247c` cherry-picked (the
1000000-poll spin, measured above at 0.83 ms here and 3.9 ms on a Pi 4's
A72; its Pi 4B log lives on its own branch). The question the section
above left open: a spin counted in polls is a different wait on every core,
so if the rule is "outlast one decode matmul" it should be a time.

The change: `core/pool.c` spins until `PN_POOL_SPIN_MS` have passed,
reading `pn_time_ms()` (`clock_gettime(CLOCK_MONOTONIC)`, the vDSO) once
every 64 polls, and starting the clock at the first read, so a barrier that
ends within 64 polls never reads it. No intrinsic and nothing ARM-specific:
the same code on avx2 and ref.

Builds: `p1m` (the 1000000-poll base), `p1mr` (the same code relinked by an
unused 1540-byte function in core/util.c, the layout control), `tenv` (the
time budget read from an environment variable at pool start, measurement
only, so that every budget is one binary and one layout), `thist` (`tenv`
plus a histogram of every worker's wait, for the pointer), and the
committed form with the budget compiled in.

## Hypotheses, written before measuring

| | |
|---|---|
| S1 | **0.83 ms is the 1000000-poll build** within the control's spread on every file: the same wait, counted differently. The clock read every 64 polls costs a few tens of ns a read and nothing a barrier can see |
| S2 | **Short budgets lose where dispatches are many:** 0.08 ms against `p1m`, decode +1 to +3% on Qwen3.5-0.8B and +0.5 to +1.5% on Spark-X2.5-1.7B (back most of the way to the 17 us spin's numbers above, since a two-reader matmul on these files is 0.1-3 ms), 0.25 ms about half of that; Llama-3.2-1B flat at every budget, Llama-3.2-3B within 1% |
| S3 | **Long budgets are flat on the small files and help the 9B:** at 2 and 4 ms the small files' decode sits within the control of 0.83 ms (their idle waits already end inside 0.83 ms); on Qwen3.5-9B-MiMo the workers stop parking inside the long matmuls, so 2-4 ms gains the 0.2-0.7% that 0.83 ms cost against 20000 polls, i.e. **-0.2 to -0.7% against `p1m`** |
| S4 | **Prefill is flat** at every budget (<0.6%): its matmuls run on all four readers, so its waits are barriers, microseconds long |
| S5 | **Idle:** a waiting `serve` burns about three workers x the budget once after an answer (6-12 ms of CPU at 2-4 ms), then every thread is asleep and the next 10 s cost what they did at 1000000 polls (~50 us) |
| S6 | **A request every ~5 ms** cannot keep the pool spinning longer than the budget after each one: every wait is bounded by the budget, so the pool parks in any gap longer than it, and a client that polls a route that runs no model (`/health`) costs no spin at all |

## The pointer: how long an idle worker waits, per file

`thist` records, for every wait of every worker, how long it lasted and
whether it parked, in power-of-two buckets of microseconds; one run per
file and budget, 8 prompt tokens and 64 decoded at `-c 2048`, 01:46-01:53,
0x0, 44-58 C. With the budget at 1000 ms nothing parks, so that run is the
true distribution. The waits that matter are the long ones, and they come in
three kinds: a barrier (under 64 us, most of them), a layer matmul that runs
on two readers of four (the other two workers wait all through it), and the
lm_head, also on two readers, 2 waits a token:

| file | layer matmul waits, per token | how long | lm_head waits |
|---|---|---|---|
| qwen3.5-0.8b | ~320 | 0.13-0.5 ms, a handful to 1 ms | 8-16 ms |
| llama-3.2-1b | ~160 | 0.13-0.5 ms (~100), **0.5-2 ms (~96)** | 8-32 ms |
| spark-x2.5-1.7b | ~290 | 0.06-1 ms | 8-32 ms |
| llama-3.2-3b | ~390 | 0.13-0.5 ms (~220), **1-2 ms (~168)** | 16-32 ms |
| qwen3.5-9b-mimo26 | ~470 | up to 2 ms (~280), **2-4 ms (~192)** | 32-128 ms |

Parks a decode token, by budget (the lm_head's two left out, since they
park at every budget below 8 ms):

| file | 0.08 ms | 0.25 ms | 0.83 ms (= 1000000 polls) | 2 ms | 4 ms |
|---|---|---|---|---|---|
| qwen3.5-0.8b | 325 | 80 | 0 | 0 | 0 |
| llama-3.2-1b | 161 | 96 | **32** | 0 | 0 |
| spark-x2.5-1.7b | 288 | 230 | **69** | 0 | 0 |
| llama-3.2-3b | 392 | 281 | **168** | 0 | 0.5 |
| qwen3.5-9b-mimo26 | 472 | 453 | **293** | **192** | 0 |

So 1000000 polls stop the parking on Qwen3.5-0.8B only, which is the file
where they measured the largest gain; 2 ms stops it on every file but the
9B, and 4 ms on all five. A layer matmul's wait is its bytes over two
readers' bandwidth, so the budget that covers a file grows with its widest
matrix. On the same runs a poll is **0.833 ns** and a `clock_gettime` read
**39 ns** (timed over a million of each), so the clock every 64 polls adds
45% to the loop's period and nothing to how fast a worker sees its job.

A revised prediction from this, before the sweep's numbers: a park costs
the next dispatch a futex wake, a few us. At 4 us a park (the 0.08 ms run on
Qwen3.5-0.8B lost 80 ms over 20778 parks, one run), 0.83 -> 2 ms is worth
about 0.4% on Llama-3.2-3B, 0.2% on Spark and Llama-3.2-1B, and 2 -> 4 ms
0.2% on the 9B: **small, near the controls' spread**. The lm_head waits (8
to 128 ms) are the reason not to go past about 4 ms: a spin through them saves
2 wakes a token and keeps two cores busy for a third of every Qwen3.5-0.8B
token.

## The sweep: five budgets against 1000000 polls

`pinfer bench -c 2048 --no-warm --draft 0`, 128 prompt tokens and 128
decoded, seven arms in ABCDEFG GFEDCBA quads, three quads a file, the page
cache dropped and the file read once per window, 0x0 and 2400 MHz at both
ends of every window, 50-64 C, membw 13.84-13.85 / 13.19-13.51 /
12.84-12.96 / 12.43-12.50. 01:53-03:17. Medians of six; the bracket is the
range of the three per-quad paired ratios against `p1m`. The budgets are
all `tenv` (one binary) and `p1mr` is `p1m` relinked.

Decode ms:

| file | `p1m` (1000000 polls) | `p1mr` (control) | 0.08 ms | 0.25 ms | 0.83 ms | 2 ms | 4 ms |
|---|---|---|---|---|---|---|---|
| qwen3.5-0.8b | 6931.8 | +0.40% [-0.2..+0.7] | **+1.15%** [+0.9..+2.0] | **+1.14%** [+0.0..+1.9] | -0.70% [-0.8..-0.1] | +0.32% | +0.07% |
| llama-3.2-1b | 8330.8 | +0.53% [+0.3..+0.5] | -0.41% | -0.13% | +0.08% | +0.31% | +0.11% |
| spark-x2.5-1.7b | 13644.9 | +0.48% [+0.1..+0.7] | **+1.15%** [+0.9..+1.4] | **+1.10%** [+0.9..+1.3] | +0.06% | -0.21% | +0.06% |
| llama-3.2-3b | 20873.4 | -0.46% [-0.5..+0.4] | -0.36% | -0.72% [-0.6..-0.1] | -0.05% | -0.27% | -0.45% |
| qwen3.5-9b-mimo26 | 52514.8 | -0.30% [-0.3..+0.5] | -0.22% | -0.27% | -0.25% | **+0.48%** [+0.3..+0.6] | **+0.92%** [+0.6..+1.3] |

Prefill moved by less than 0.5% in every cell (the largest, +0.49% at
0.08 ms on the 9B, inside its own quads' -0.7..+1.2).

S1 holds: 0.83 ms is the 1000000-poll build within the control on every
file. S2 holds for Qwen3.5-0.8B and Spark-X2.5-1.7B (+1.1% at 0.08 and
0.25 ms, the files with 230-325 parks a token there) and for the two
Llamas, which do not move at any budget. **S3 is wrong where it mattered:**
the 9B, whose 2-4 ms waits stop parking at 4 ms, is not faster there but
**slower, +0.9%**, and +0.5% at 2 ms, where half of them still park. So
spinning through a long wait costs the two readers it waits on more than
the wake it saves. That is the same sign as the section above (the 9B +0.2
to +0.6% at 1000000 polls against 20000), now beyond the control in both
windows. Why a core that polls an L1-resident line slows the other two is
not measured here. And the Llamas lose nothing to 168 parks a token at
0.83 ms (Llama-3.2-3B), so a park after a millisecond-long wait costs
nothing measurable; what a park costs is its latency on the short waits.

CPU time of one run (user + sys, `/usr/bin/time`, 128 + 128, one run per
cell, 03:20-03:27; `p1m`'s wall time includes a cold read of the file, so
compare its CPU seconds only):

| file | `p1m` | 0.83 ms | 2 ms | 4 ms | 8 ms | never park |
|---|---|---|---|---|---|---|
| qwen3.5-0.8b | 26.99 s | 26.88 | 27.08 | 27.38 | 28.80 | 30.78 |
| llama-3.2-3b | 83.29 s | 81.29 | 90.18 (+11%) | 91.18 | 91.72 | 96.02 |
| qwen3.5-9b-mimo26 | 179.55 s | 178.88 | 213.83 (+20%) | 225.28 (+26%) | | |

A longer budget buys no decode here and costs 11-26% more core time on
the larger files: heat on a board that throttles (syl-demo does) and power
on a battery.

## Idle, a burst, and a client that polls

`pinfer serve` on LFM2.5-350M, CPU from `schedstat` for the whole process
and for the three workers alone, 03:17-03:21:

| arm | 10 s before a request | the 1 s after an answer | the 10 s after | threads | 40 requests 5 ms apart: worker parks | /health every 5 ms for 10 s |
|---|---|---|---|---|---|---|
| `p1m` | 44 us, workers 0 | 14 us, 0 | 60 us, 0 | main in poll, 3 workers in futex_wait | 922 | ~700 polls, workers 0 us, 0 wakes |
| 0.83 ms | 55 us, 0 | 12 us, 0 | 70 us, 0 | the same | 921 | 0 us, 0 wakes |
| 2 ms | 56 us, 0 | 2777 us, 0 | 63 us, 0 | the same | 921 | 0 us, 0 wakes |
| 4 ms | 75 us, 0 | 4535 us, 4520 | 68 us, 0 | the same | 923 | 0 us, 0 wakes |
| 8 ms | 57 us, 0 | 7777 us, 5316 | 73 us, 0 | the same | **121** | 0 us, 0 wakes |

(The second after an answer starts when `curl` returns, so part of each
spin is before it; it is bounded by three workers x the budget either way.)
S5 and S6 hold: every worker is asleep on its futex within a budget of the
last op, and a route that runs no model never wakes the pool. A client that
sends a request 5 ms after each answer (40 of them, about 9 s, so about 225
ms a request with `curl`'s own start-up in the gap) costs the same 23 worker
parks a request at every budget up to 4 ms, and 3 at 8 ms, where the waits
inside a request stop parking; the three a request that remain are the three
workers parking in the gap. The workers' CPU through the burst grows with
the budget (21.2 s at 1000000 polls, 21.0 at 0.83 ms, 22.3 at 2, 24.0 at 4,
26.0 at 8), and a second after the last request they are asleep at every
budget. A client faster than the budget would keep them spinning for as
long as it keeps sending, which is to say while the pool has work; it
cannot outlast its last request by more than one budget.

## Chosen: the backend says, 1 ms here; the committed build on main `fdb2431`

On this board the curve has one edge that is measured and one side that
costs: under 0.83 ms Qwen3.5-0.8B and Spark-X2.5-1.7B lose 1.1%, and from
2 ms up the 9B loses 0.5-0.9% and the larger files burn 11-26% more core
time; between them nothing moves. **1 ms** is the round number in that
flat: long enough for every short wait the pointer found on the four small
files (the longest a handful at 0.5-1 ms), short enough to park inside the
9B's 2-4 ms waits and every lm_head.

**Is one time right for the A72 and the A53 too? No.** The waits a spin
has to outlast are a matmul's bytes over two or three readers' bandwidth,
so they scale with the board's memory, not with a clock. The three
measurements in hand: the A76 here, best from 0.83 to 1 ms and worse at 4
ms (the 9B); the A72 (Pi 4B, backend/neon/CLIMB.md R2 and C1), 3.9 ms
against 78 us, LFM2.5-350M -4 to -6% at two readers; the A53 (Pi 3, "The
spin's heat" there), 3.6 ms against 72 us, -0.4 to -6.2% at every reader
count, for 1 C of peak at its three readers. A Pi 4's bandwidth is under a
third of a Pi 5's, so its 0.2-3 ms waits would park under a 1 ms budget,
and 4 ms here costs the 9B 0.9% and the larger files a fifth more core
time. No one number keeps all three winners, so the budget is the
backend's, as the reader count is: **`pn_k_spin_ms()`**, read once at pool
start. neon-dp says 1 ms (measured here); neon says **4 ms**, the time both
of its cores measured best (3.9 and 3.6 ms), so the Pi 3, Pi 4 and Zero
2 W keep exactly the wait they shipped with; avx2 and ref say 1 ms,
unmeasured, a desktop's DRAM making its waits shorter than a Pi 5's. Open
for the neon boards: nothing between 72-78 us and 3.6-3.9 ms has been
measured there, and on the Pi 3, where heat is in the balance under a 60 C
soft limit, 1-2 ms may keep the speed for less spin. That is a sweep of
`pn_k_spin_ms` on the A53 and the A72, not this board's.

The committed build `c1` (main `fdb2431` + this change) against main
itself (`m1m`, 1000000 polls) and both relinked, `m1m c1 m1mr c1r` in
ABCD DCBA, three quads (two on the 9B), 128 + 128 at `-c 2048`,
04:23-05:03, 0x0 and 2400 MHz at both ends of every window, 51-64 C,
membw 13.83-13.86 / 13.16-13.62 / 12.88-12.95 / 12.43-12.56. Decode ms,
median of six (four), paired per-quad range against `m1m`:

| file | `m1m` | `c1` (1 ms) | `m1mr` (control) | `c1r` |
|---|---|---|---|---|
| qwen3.5-0.8b | 6894.1 | -0.10% [-0.4..+0.4] | +0.12% [-0.4..+0.9] | +0.25% |
| spark-x2.5-1.7b | 13688.8 | -0.33% [-0.2..-0.1] | -0.27% [-0.6..+0.2] | -0.27% |
| llama-3.2-1b | 8369.6 | -0.47% [-0.8..-0.5] | -0.31% [-0.4..-0.1] | -0.47% |
| llama-3.2-3b | 20728.4 | -0.01% [-0.1..+0.3] | -0.17% [-0.7..+0.1] | +0.05% |
| qwen3.5-9b-mimo26 | 52381.6 | +0.26% [+0.2..+0.2] | -0.08% [-0.5..+0.2] | +0.13% |

Prefill within 0.5% in every cell but `c1r` on the 9B (+0.9%, its own
link; `c1` +0.2%). As it should be, 1 ms on this board is the 1000000-poll
build within the control on every file: the change here is the unit, and
what it buys is that a Pi 5 and a Pi 4 each get the wait their own
measurement picked, whatever a poll costs. (A first confirmation window on
`746baf2`, Qwen3.5-0.8B only, read `c1` +1.00% [+0.0..+1.2] and its relink
`c1r` +0.19%: one link's layout, and it did not repeat on `fdb2431`.)

Idle, `c1` beside `m1m`, 05:03-05:05: 75 / 45 us in the 10 s before a
request, 11 / 14 us in the second after an answer, 61 / 43 us in the 10 s
after, main thread in `poll` and all three workers in `futex_wait`; 40
requests 5 ms apart, 923 / 928 worker parks and nothing a second later;
/health every 5 ms for 10 s, 0 us of worker CPU and 0 wakes on both.

Output: timing only. The `hashes.sh` set (logits `--ids` at 90, 200, 300
and 1100 tokens, greedy and sampled generation with and without the
drafter, `ppl --dump-nll`) is identical, `c1` against `m1m`, and the
`neon` build of this change against main's `neon` build (both built on this
board), on qwen3.5-0.8b and llama-3.2-1b. `tests/kcheck` 0 failures and
`make check-c check-snap check-json` clean on the board; `make check` clean
on x86 (avx2) with `ref` built.

# The activation pad (cols + 64) on pi5c: checking the A72's argument — 2026-09-24

Board: **pi5c** (192.168.86.114), Pi 5 4 GB, 4 x Cortex-A76 at 2.4 GHz,
all-metal case, NVMe, `performance`, **gcc 12.2.0** (no `PN_PANEL_ASM`).
The change under test: `db76925` (on main `1ab28ea` + the comment-only
`5c4829c`), which makes `pn_matmul` pack the int8 activation columns at
cols + 64 bytes (`PN_XQ_PAD`) instead of cols. On a Pi 400 it took 1.9-3.7%
off prefill on the files whose hidden width is 2048 (backend/neon/CLIMB.md,
"two activation-layout questions on the A72"), and its commit argued, without
measuring, that it is neutral-or-better here. Files (hidden, widest; neon-dp
packs 128 columns a chunk on all of them): llama-3.2-1b (2048, 8192),
minicpm5-2b (2048, 6144), spark-x2.5-1.7b (2048, 6656), lfm2.5-1.2b (2048,
8192), qwen3.5-0.8b (1024, 3584).

## Hypotheses, written before measuring

| | |
|---|---|
| V1 | **Prefill neutral on all five files**: the pad's effect against no pad sits inside the relinked control's spread. The A76's L1D is 64 KB four-way (16 KB a way, set bits 6-13, 12-13 from the frame, as on the A72): at stride 2048 the panel's columns meet at one page offset in pairs, so a set holds at most two activation streams and the weights, three of four ways, where the A72's two-way set could not. So the A72's mechanism has nothing to fix here |
| V2 | **P1's L2 fold does not come back**: a chunk's 128 columns stay contiguous but for a line each, +3% of footprint at 2048 and +6% at 1024, which spreads over every L2 set as stride = cols does. No loss beyond the control on qwen3.5-0.8b, where the footprint grows most |
| V3 | Decode flat (T = 1 packs one column), and `logits`, `logits --all` and greedy text hash the same with and without the pad: only addresses move |

## Windows

Four builds, each built on the board: **A** = `5c4829c` (packed at cols,
the code on main), **Ar** = A relinked, **B** = `db76925` (cols + 64),
**Br** = B relinked. The relink is an unused 1120-byte function (280 NOPs,
marked `used`) appended to `core/cli.c`. It has to go there on gcc 12's LTO
link: in `core/util.c`, `core/jsonmode.c` or `core/forward.c` it landed
after the hot code and moved nothing that runs. In `core/cli.c` it moves
`mm_worker` (the matmul job, which the four-column panels inline into) from
0x11420 to 0x11880 and `panel_gemm` by +0x4e0; the pad itself moves
`mm_worker` by +0x80 and the backend by -0x400.

`win.sh` under `nohup` on the board, one window a file: `performance` set,
page cache dropped, the file read once, `get_throttled` and temperature at
both ends, the ARM clock sampled every 0.5 s, one discarded run, then three
palindromic passes (A Ar B Br Br B Ar A) of `pinfer bench --no-warm --draft
0`, 512-token prompt, 64 decode tokens, each run started below 62 C. Every
window read 0x0 at both ends, 2400 MHz at every sample, and 57-66 C.
Medians of six runs an arm, ms; brackets are the three per-pass ratios
(the mean of an arm's two runs in a pass over the other arm's two). The
last column pools both pad builds' twelve runs against both unpadded
builds' twelve.

| prefill, 512 tokens | A | Ar vs A (control) | B vs A | Br vs Ar | pooled pad vs none |
|---|---|---|---|---|---|
| llama-3.2-1b | 3980.5 | -0.18% [+1.08 / -0.45 / +0.79] | -0.75% [-0.92 / -0.10 / -0.48] | +0.51% [-0.99 / +0.95 / -0.15] | **-0.02%** |
| minicpm5-2b | 8237.5 | -0.23% [-0.43 / +0.31 / -0.43] | -0.29% [-0.28 / +0.14 / -0.80] | -0.42% [-0.39 / -0.17 / -0.53] | **-0.49%** |
| spark-x2.5-1.7b | 6766.0 | -0.16% [-0.51 / -0.07 / -0.21] | -0.79% [-0.23 / +0.01 / -1.50] | -0.77% [-0.44 / -0.46 / -0.94] | **-0.86%** |
| lfm2.5-1.2b | 3825.4 | +0.48% [+0.26 / +0.05 / +0.93] | -0.01% [-0.12 / +0.12 / -0.50] | -0.98% [-0.00 / +0.37 / -1.57] | **-0.47%** |
| qwen3.5-0.8b | 2843.6 | +0.25% [+0.76 / +0.54 / +1.93] | -0.39% [+0.64 / +0.17 / -0.67] | -0.60% [+0.24 / +0.42 / -2.31] | **-0.46%** |

| decode, 64 tokens (control) | A | Ar vs A | B vs A | Br vs Ar | pooled |
|---|---|---|---|---|---|
| llama-3.2-1b | 4284.2 | +1.13% | -0.59% | -1.97% | -1.66% |
| minicpm5-2b | 7356.5 | -0.74% | -0.19% | -0.33% | +0.30% |
| spark-x2.5-1.7b | 7049.1 | +0.11% | +0.04% | -0.23% | -0.16% |
| lfm2.5-1.2b | 3678.2 | +0.08% | +0.33% | -0.05% | +0.09% |
| qwen3.5-0.8b | 3530.6 | -0.51% | +0.89% | -0.74% | +0.74% |

(`lfm2.5-1.2b` here is the shipped file, md5 `5e30e2cd`, which this board
keeps as `lfm2.5-1.2b-q40.pnf`; its `lfm2.5-1.2b.pnf` is an older build.)

**V3 holds.** `logits` (top 5), `logits --all` and 32 greedy tokens with
and without the drafter, `-c 1024`, over a 575-632-token prompt (the first
1800 bytes of README, five 128-column chunks): md5 identical
across A, Ar, B and Br on all five files. Decode moves with the layout,
not the pad: llama's -1.97% same-layout pair sits beside a +1.13% control,
and T = 1 packs one column.

**V1 holds, and V2.** Every file's pooled prefill leans to the pad, -0.02 to
-0.86%, and no pass of B against A or Br against Ar reads worse than +0.95%,
where the control reads -0.51 to +1.93% on single passes. Nothing here is a
win that clears the control; Spark-X2.5 comes closest (-0.77 and -0.79% on
both layouts against a -0.16% control). The A72's 1.9-3.7% does not appear,
as a four-way L1D predicts, and the extra line a column costs nothing on
qwen3.5-0.8b, where it is 6% of the footprint. **Verdict on this board:
neutral, so the pad in core is not a loss here.**

The A53 (`pi3`, gcc 14.2) was measured in the same way the same day
(backend/neon/CLIMB.md, "the activation pad (cols + 64) on the A53"):
pooled +0.18 to +0.39% on four files, inside a control of -0.43 to +0.80%,
hashes identical. Neither board loses beyond its control, so `PN_XQ_PAD`
stays in core/forward.c for every backend and no backend answer
(`pn_k_xq_pad`) was built.


# The README's Pi 5 rows re-benched on one tree, `1e6ffaf` — 2026-09-24

Not a climb: no code changed. Every Pi 5 row in README came from one of
four batches (syl-demo 2026-09-16/17, pi5-8gb 2026-09-17/22/23, pi5c
2026-09-23), each on its own tree. This is one pass on main `1e6ffaf`,
which has the eight climbs of 2026-09-23/24 in it.

Boards: **pi5c** (4 GB, NVMe, metal case, gcc 12.2.0, no swap, 349 MB in
use at idle) for every row but one; **pi5-8gb** (EEPROM 2025-05-08, gcc
12.2.0) for K2-Horizon-3.7B and the three 8 GB rows. Tree synced to
`~/rebench` and built there; `tests/kcheck` 0 failures on each; every
file md5-identical to the desktop's. `rb.sh` under `nohup`, one window a
file: `performance`, wait under 60 C, page cache dropped, the file read
once, `tests/resident` and `free` and `get_throttled` at both ends, the ARM
clock sampled every 0.5 s, one discarded run, five `pinfer bench --no-warm
--draft 0` (512 / 64), medians, peak RSS from `getrusage`. Every window:
0x0 at both ends, 2400 MHz at every sample, 47-65 C (pi5c), 42-61 C
(pi5-8gb). `-c 2048` where the row says so, the default 8192 otherwise.

`tests/membw` depends on the file it streams: over `minicpm5-1b.pnf`
(686 MB) pi5c reads 13.85 / 12.80-13.01 / 11.92-12.25 / 11.03-11.27 GB/s at
1-4 readers in three runs, over `lfm2.5-2.6b.pnf` (1654 MB) 13.83 / 13.35 /
12.68 / 12.30, and pi5-8gb over the same 1654 MB file 13.84 / 13.31 / 12.78
/ 12.25. The larger file is the one that matches the boards' earlier
figures; README quotes it.

Old row (batch, board) against this pass; ranges are the five runs; `*`
rows read under their old row on the first pass and got a second window
20 minutes later, and for them the median is over both windows' ten runs:

| file | old batch | old pp / tg | prefill | decode | pp | tg | peak RSS MB |
|---|---|---|---|---|---|---|---|
| minicpm5-1b | 09-16 syl-demo | 157.7 / 19.9 | **173.4** (172.5-175.1) | **21.59** (20.9-21.7) | +9.9% | +8.5% | 788 |
| minicpm5-2b | 09-16 syl-demo | 57.3 / 8.2 | **62.2** (61.4-62.5) | **8.68** (8.61-8.73) | +8.6% | +5.9% | 1759 |
| smollm2-135m | 09-16 syl-demo | 816.6 / 71.0 | **913.8** (859.6-920.7) | **74.85** (74.5-75.0) | +11.9% | +5.4% | 343 |
| smollm2-360m | 09-16 syl-demo | 317.2 / 28.7 | **366.1** (356.9-366.2) | **28.93** (28.2-29.5) | +15.4% | +0.8% | 728 |
| smollm2-1.7b | 09-17 syl-demo | 61.3 / 9.9 | **75.4** (75.0-75.8) | **10.17** (10.10-10.29) | +23.0% | +2.7% | 2727 |
| smollm3-3b, -c 2048 | 09-17 pi5-8gb | 42.0 / 6.3 | **42.5** (42.4-42.6) | **6.28** (6.23-6.34) | +1.1% | -0.3% | 2162 |
| llama-3.2-1b * | 09-23 pi5-8gb | 118.5 / 15.1 | **127.6** (126.8-129.3) | **14.87** (14.46-15.02) | +7.7% | -1.5% | 1135 |
| llama-3.2-3b, -c 2048 | 09-17 pi5-8gb | 42.0 / 6.0 | **44.7** (44.4-45.1) | **5.98** (5.94-5.99) | +6.4% | -0.3% | 2358 |
| granite-4.0-350m | 09-17 syl-demo | 352.9 / 39.9 | **365.8** (351.2-367.6) | **41.11** (39.8-41.7) | +3.6% | +3.0% | 535 |
| granite-4.0-1b | 09-17 syl-demo | 76.9 / 11.0 | **80.9** (80.4-82.0) | **11.09** (11.06-11.26) | +5.2% | +0.9% | 1739 |
| granite-4.2-3b, -c 2048 | 09-17 pi5-8gb | 36.3 / 5.7 | **39.0** (38.8-39.1) | **5.65** (5.63-5.68) | +7.5% | -0.9% | 2372 |
| spark-x2.5-1.7b | 09-23 pi5c | 72.7 / 9.0 | **75.9** (75.5-76.1) | **9.07** (8.90-9.15) | +4.4% | +0.8% | 1556 |
| spark-x2.5-4b, -c 2048 | 09-23 pi5c | 31.3 / 4.7 | **31.8** (31.6-31.9) | **4.72** (4.67-4.74) | +1.5% | +0.4% | 2804 |
| lfm2.5-230m | 09-23 pi5c | 774.2 / 73.7 | **782.6** (718.5-786.7) | **75.96** (74.8-76.2) | +1.1% | +3.1% | 277 |
| lfm2.5-350m * | 09-23 pi5c | 449.3 / 52.4 | **454.1** (439.9-454.7) | **52.09** (48.6-52.8) | +1.1% | -0.6% | 351 |
| lfm2.5-1.2b * | 09-23 pi5c | 133.5 / 17.4 | **132.8** (130.0-133.9) | **17.18** (16.64-17.35) | -0.5% | -1.2% | 844 |
| lfm2.5-2.6b * | 09-23 pi5c | 55.6 / 7.8 | **55.9** (55.1-56.1) | **7.73** (7.62-7.77) | +0.5% | -0.9% | 1778 |
| qwen3.5-0.8b | 09-17 syl-demo | 160.5 / 17.5 | **178.9** (177.4-180.8) | **17.96** (17.80-18.09) | +11.4% | +2.6% | 764 |
| qwen3.5-2b | 09-22 pi5-8gb | 71.8 / 8.0 | **78.5** (77.5-78.7) | **8.01** (7.93-8.03) | +9.3% | +0.1% | 1672 |
| qwen3.5-4b, -c 2048 | 09-22 pi5-8gb | 30.8 / 4.4 | **34.0** (33.8-34.1) | **4.39** (4.36-4.42) | +10.3% | -0.3% | 2850 |

pi5-8gb, `-c 2048`:

| file | old pp / tg, RSS | prefill | decode | peak RSS |
|---|---|---|---|---|
| k2-horizon-3.7b | 30.5 / 4.4 (09-17) | **32.3** (32.2-32.4) | **4.34** (4.33-4.37) | 3.22 GB |
| granite-4.2-8b | 15.3 / 2.4, 5.69 GB | **15.8** (15.6-15.9) | **2.37** (2.36-2.37) | 5.65 GB |
| qwen3.5-9b | 17.0 / 2.4, 5.34 GB | **18.3** (18.2-18.3) | **2.42** (2.40-2.43) | 5.21 GB |
| qwen3.5-9b-mimo26 | 17.0 / 2.4, 5.34 GB | **18.3** (18.2-18.4) | **2.42** (2.41-2.43) | 5.21 GB |

What read under its old row, and why it is not a regression:

- **Llama-3.2-1B decode, 15.1 -> 14.87.** The old row was pi5-8gb's
  (the Llama section above, P1). The same pass on pi5-8gb reads
  **129.0 / 15.00** (128.9-129.4, 14.92-15.05), and Llama-3.2-3B there
  45.1 / 5.96 against pi5c's 44.7 / 5.98: the board is about 1% of prefill,
  and 15.0 against 15.1 on the same board is 0.7%, inside that section's
  own spread.
- **LFM2.5-1.2B, -0.5% / -1.2%; 2.6B, +0.5% / -0.9%; 350M, +1.1% / -0.6%.**
  Same board as their 2026-09-23 rows, whose decode spread was 1-3%. The
  1.2B's decode repeated in the second window (17.20 and 17.18 medians), so
  it is probably real at about 1%, and small against that spread; nothing
  since `1546a5a` + L1 + S1 + C1 was aimed at it, and the spin budget (1 ms,
  "The pool's spin as a time budget") was measured flat on the files that
  section ran, not on this one.
- **Granite 4.2-3b decode 5.7 -> 5.65; the 3B/4B rows -0.3%.** Board moved
  from pi5-8gb to pi5c; inside the rounding of the old one-decimal rows.
- **K2-Horizon-3.7B decode 4.4 -> 4.34** on the same board: inside the old
  row's rounding plus 1%.

**K2-Horizon-3.7B on the 4 GB board**, which README said had never been
tried: `-c 2048` runs, **29.5 / 4.29 tok/s** (29.0-29.6, 4.27-4.31), peak
RSS 3.22 GB, no swap to use; the file was 100% resident after the read and
**97.0%** after the five runs, and prefill read 8.5% under pi5-8gb. Every
other `-c 2048` file (2.02-2.75 GB) was 100% before and after. So the
page-cache edge on this board is between 2.75 and 3.29 GB, and K2 keeps its
8 GB row.

# The spin budget on LFM2.5 at pi5c: is 1 ms why the 1.2B lost 1% — 2026-09-24

Board: **pi5c** (192.168.86.114), Pi 5 4 GB, NVMe, metal case,
`performance`, **gcc 12.2.0**. Tree: main `f3d843b`. The question: the
re-bench above read LFM2.5-1.2B's decode at 17.18-17.20 tok/s against its
2026-09-23 row's 17.4 on the same board, and the one change since that row
that touches every decode dispatch on this file without being aimed at it is
the spin, 20000 polls (about 0.017 ms on the A76) to `pn_k_spin_ms()` = 1 ms,
which was chosen on five files that include no LFM2.5. Files: the shipped
`lfm2.5-1.2b.pnf` (md5 `5e30e2cd`) and `lfm2.5-350m.pnf` (`91b2f09c`).

Builds, all from `f3d843b`, built on the board: **A** as main (1.0 ms),
**Ar** A relinked by an unused ~1 KB function in `core/cli.c` (the pad
section's control), **S** neon-dp's `pn_k_spin_ms()` returning 0.017 (the
old 20000-poll wait, as a time), **M** returning 0.25.

## Hypotheses, written before measuring

| | |
|---|---|
| W1 | **S is A within Ar's spread on both files' decode.** LFM2.5-1.2B has Llama-3.2-1B's widths (hidden 2048, FFN 8192) and a similar 723 MB a token, so its two-reader matmul waits are the same 0.1-0.7 ms, and Llama-3.2-1B was flat at every budget from 0.08 to 4 ms ("The sweep" above); LFM2.5-350M was flat, 20000 against 1000000 polls, in "The pool's spin, measured beside the floor". So the spin does not explain the 1% |
| W2 | M (0.25 ms) sits with A and S, whatever they read |
| W3 | Prefill flat in every arm (<0.6%): its waits are barriers on four readers |
| W4 | If W1 fails, S is faster than A by about the 1% the re-bench lost, **-0.8 to -1.2%** of the 1.2B's decode ms, and the 350M moves less (its 125 -> 115 dispatches and quarter-size matrices mean shorter waits, which 1 ms already covers) |

## Two windows a file

The four binaries: Ar's filler moves `mm_worker` 0x114a0 -> 0x11900 and
`pool_worker` 0x16170 -> 0x165d0. S and M lay out as A: M differs from A in
one instruction (the `fmov` of the constant), and S, whose 0.017 is not an
`fmov` immediate, puts it in `.rodata`, which shifts that section by 8 bytes
and leaves every text address where A has it.

`win.sh` under `nohup` on the board, one window a file: `performance`,
page cache dropped, the file read once, `get_throttled` and temperature at
both ends, the ARM clock sampled every 0.5 s, one discarded run, then
palindromic passes of `pinfer bench --no-warm --draft 0`, 512 / 64, the
default context, each run started below 62 C. Window 1 in the order
A Ar S M M S Ar A, four passes a file; window 2 rotated to S M A Ar Ar A M S
(four passes on the 1.2B, five on the 350M), so that no arm sits at the
pass edges in both. 18:31-18:45, 0x0 at both ends of all four windows,
2400 MHz at every sample, 46-64 C. The 1.2B read `readers 2 of 4` at decode.
Decode ms, median of the window's runs; the bracket is the per-pass
ratios (an arm's two runs in a pass over A's two), then their mean:

| lfm2.5-1.2b decode | A | Ar (control) | S (0.017 ms) | M (0.25 ms) |
|---|---|---|---|---|
| window 1 | 3721.3 | -1.12% [-1.58 / -1.21 / -1.23 / +0.32] -0.93 | -1.08% [-1.72 / -0.39 / -1.33 / -0.54] -0.99 | -0.40% [+0.66 / -0.93 / -0.62 / -0.45] -0.34 |
| window 2 (rotated) | 3694.4 | +0.06% [+0.49 / -0.45 / -1.25 / +2.23] +0.26 | +0.43% [+0.42 / +0.93 / +0.37 / -1.14] +0.14 | +1.33% [+0.87 / +1.20 / -1.35 / +1.16] +0.47 |
| pooled, 16 runs an arm | 3717.2 (17.22 tok/s) | 3686.4 (17.36) | 3694.4 (17.32) | 3734.2 (17.14) |
| S against Ar, per pass | | | [-0.14 / +0.83 / -0.10 / -0.85 / -0.07 / +1.38 / +1.64 / -3.30], mean **-0.08** | |

| lfm2.5-350m decode | A | Ar (control) | S (0.017 ms) | M (0.25 ms) |
|---|---|---|---|---|
| window 1 | 1236.2 | -1.04% [-6.07 / -0.05 / -1.11 / -0.99] | +0.12% [-6.32 / +1.69 / -0.03 / +3.61] | +0.01% [-5.93 / +0.83 / -0.01 / +0.37] |
| window 2 (rotated) | 1227.2 | +0.15% [+0.63 / -0.53 / +1.72 / -2.27 / -4.23] | +0.52% [+4.42 / +1.63 / +0.83 / -2.54 / -4.92] | +0.02% [+0.86 / -0.52 / -1.11 / -0.05 / -3.69] |
| pooled, 18 runs an arm | 1227.8 (52.12 tok/s) | 1226.8 (52.17) | 1237.2 (51.73) | 1231.7 (51.96) |
| S against Ar, per pass | | | mean **+1.25**, range -0.87..+4.64 | |

(The 350M's 64 tokens take 1.2 s, and single runs of 1.32-1.35 s in four
arms make its per-pass spread several percent; its medians are the reading.)

Prefill, pooled against A: the 1.2B's arms +0.15 to +0.34% (A 3853.6 ms,
132.9 tok/s), the 350M's +0.10 to +0.48% (A 1127.5, 454.1), every per-pass
S-against-Ar mean within 0.6%. **W3 holds.**

**W1 holds, and W4 did not happen.** In window 1 S read 1.1% faster than A,
the size of the gap in question, but Ar, which has A's spin and only moves
the code, read the same -1.1%: A was slow in that window, and it sat at both
edges of every pass. With the order rotated, A is Ar within 0.1% and S reads
+0.4%. S against Ar over all eight passes is -0.08% on the 1.2B, with a
per-pass spread of -3.3..+1.6, and on the 350M the short spin is if
anything slower (+0.8% pooled median). M sits with the others on both files
(W2). **The 1 ms spin is cleared as the cause** of the 1.2B's lower decode.

What the windows say instead: the 1.2B's pooled decode at A is 17.22 tok/s,
the re-bench's 17.18-17.20, and Ar, the same code relinked, 17.36, beside
the 2026-09-23 row's 17.4 (whose own five runs spanned 17.2-17.7). A single
window moved A against Ar by 1.1% in one order and 0.1% in the other. So the
1% is the size of this board's window-to-window and layout spread at 64
decode tokens, and of the old row's range; it is not established as a loss.
Of the two remaining suspects the data point at layout over the parallel
floor. The floor in adds takes the 1.2B's decode conv (2048 x 3 = 6144 adds,
under 16384) back to one core, 10 dispatches a token as on the 350M, where
`f1` measured +0.00%; at the pointer's prices (1.3-2.0 ns a tap on one core
against a 10-13 us dispatch) that is 8-12 us on one core against a dispatch
of about the same, under 0.2% of a 57 ms token either way. Neither was
built here.

# The asm panel on the build a new Pi 5 user gets: gcc 14.2 on syl-demo — 2026-09-24

Board: **syl-demo** (192.168.86.79), Pi 5 4 GB, 4 x Cortex-A76 at 2.4 GHz,
SD card, re-cased with a working fan, **Debian 13.5 (trixie)**, kernel
6.18.39+rpt-rpi-2712, 16 KB pages, GUI desktop session and an idle Ollama
service left running. Compiler: **gcc 14.2.0** (Debian 14.2.0-19), what
`make` gives on current Raspberry Pi OS; `gcc-12` 12.4.0 is installed
alongside it and is the same-board reference. Tree: `38a1813`, whose code is
`f3d843b`'s and `1e6ffaf`'s (only `.md` and `models.json` differ), so it is
the tree README's Pi 5 rows were re-benched on.

Every Pi 5 section dated 2026-09-23/24 above ran gcc 12.2 on pi5c or
pi5-8gb, where the gate leaves `PN_PANEL_ASM` out. The last time the asm
block was measured on the compiler it is for was "gcc 12.4 against gcc
14.2" (2026-09-16, tree `dc92734`): +4.15% of prefill on two files that
were q4_1 then, with gcc 14 + asm still 3.4-4.1% of prefill behind gcc 12.4.
Since then P1 (activations at the matmul's width), the 128-column chunk,
the cols + 64 pad, T1 (the last layer's one column) and the move of most
files to q4_k / q6_k / q4_0 have all changed what surrounds the block.

What reaches the asm, read from `pn_k_gemm_i8` before measuring: only
`panel_gemm`, i.e. **q4_k, q4_1 and q4_0 weights at T > 8** (q4_k at T > 1).
q6_k has its own panel (`panel_gemm_q6k`, compiler-scheduled on every
compiler) and q8_0 its own (`panel_gemm_q8`). Decode (T = 1) never reaches
any panel. The five files:

| file | md5 | weights | reaches the asm |
|---|---|---|---|
| llama-3.2-1b | `a4c8baef` | q4_k 387 MB + q6_k 449 MB (w_down, wv, lm_head) | wq wk wo gate up: 71% of a layer's MACs |
| minicpm5-1b | `38c09849` | q4_k 445 MB + q6_k 238 MB | the q4_k matrices |
| lfm2.5-350m | `91b2f09c` | q4_0 + q8_0 71 MB | the q4_0 matrices |
| qwen3.5-0.8b | `f7ff0235` | **q6_k only** | **nothing** |
| spark-x2.5-1.7b | `23d47694` | **q6_k only** | **nothing** |

Builds, each built on the board from this tree: **A** as shipped (`make`,
gcc 14.2, asm in); **Ar** A relinked by an unused function (the same-code
control); **N** gcc 14.2 with the `#define PN_PANEL_ASM 1` line deleted
(the compiler's own `PN_PANEL_COL`); **Nr** N relinked; **G** `make
CC=gcc-12` (12.4, gate off, as a gcc 12 user builds it); **Gr** G relinked.

## Hypotheses, written before measuring

| | |
|---|---|
| H1 | **The asm still earns its place on gcc 14.2 on the three files that reach it.** A against N, prefill ms: llama-3.2-1b **-2 to -4%** (q4_k is ~60% of its prefill time at the Llama section's 140 / 121 GMAC/s panel rates, against the q4_1 file's larger share that gave -4.15%), minicpm5-1b -2 to -4%, lfm2.5-350m -1 to -3% (its conv and attention are a larger share). Each outside Ar's and Nr's spread |
| H2 | **On the two q6_k-only files A against N is a relink**: inside the controls' spread in prefill and decode, because no instruction of the asm executes |
| H3 | Decode A against N flat on all five (T = 1 reaches no panel) |
| H4 | `logits --all`, top-k `logits` and greedy text hash **identical across A, N and G** on all five files: the asm computes the same int32 sums in the same per-chain order, and the float epilogue is the same source on both paths. The 2026-09-16 section found one md5 per (file, path) across gcc 12.4, 13.3, 14.2 and clang |
| H5 | **gcc 12.4 (G) still builds faster prefill than gcc 14.2 + asm (A)** on the q4 files, by 2-4% (the 2026-09-16 residual, 3.4-4.1%, shrunk by whatever share q6_k now has). On the q6_k-only files: open. `panel_gemm_q6k` was written after the gcc section and has only ever been benched on gcc 12. It has two four-SDOT chains a column, so gcc 14's column-at-a-time order still has two chains in flight: predict G ahead by **0-3%**, and if it is more than that, the q6_k block is gcc 14's defect again |
| H6 | Decode G against A within 1% on all five |
| H7 | syl-demo's G against README's pi5c rows (gcc 12.2, same tree): within 2% on prefill and decode, given `tests/membw` within 1% on both boards at one and two readers |

## Output identity and kcheck, before any bench

`tests/kcheck` 0 failures for A, N and G on each of the five files. Over the
first 1800 bytes of README (575 tokens on minicpm5-1b, five 128-column
chunks, `-c 1024`): `logits --all`, `logits --top 5`, and 32 greedy tokens
with and without the drafter give **one digest per file across A, N and G**
(`--all`: lfm2.5-350m `c6c9a511`, minicpm5-1b `2d8ffabc`, llama-3.2-1b
`87689db1`, qwen3.5-0.8b `8ee068a4`, spark-x2.5-1.7b `99304977`). **H4
holds**: neither the asm nor the compiler moves a bit.

The disassembly of `panel_gemm`'s four-column block, SDOT destinations in
issue order: A (gcc 14, asm) strict round robin over four accumulators; N
(gcc 14, `PN_PANEL_COL`) two columns at a time with runs up to four
(`v3 v3 v3 v7 v3 v7 ...`); G (gcc 12.4) near round robin. gcc 14's own order
is no longer the pure column-at-a-time of 2026-09-16, and is still not round
robin.

The relink (an unused 280-NOP function appended to `core/cli.c`) moves
`mm_worker` +0x3c0 and `panel_gemm` +0x480 on gcc 14, `mm_worker` +0x460 on
gcc 12. N lays out exactly as A (the same address for every hot symbol).

## Window 1: the six builds, one window a file

`win.sh` under `nohup` on the board: `performance` set (the board was on
`ondemand`, and was put back after every batch), the window started below
55 C, page cache dropped and the file read once, `tests/resident` 100.00% at
both ends of every window, one discarded run, then three palindromic passes
of `A Ar N Nr G Gr Gr G Nr N Ar A` of `pinfer bench --no-warm --draft 0`
(512 / 64, default context), each run started below 60 C, the ARM clock
sampled every 0.5 s. 19:20-19:53. **180 runs, 2400 MHz at every sample,
`throttled=0x0` at both ends of all five windows, 48.3-68.1 C.**
`tests/membw` at the head: 13.47 / 13.09 / 12.53 / 12.09 GB/s at 1-4 readers
over minicpm5-1b.pnf, 13.46 / 12.92 / 12.39 / 12.04 over
spark-x2.5-1.7b.pnf.

Medians of six runs an arm, ms; the bracket is the three per-pass ratios
(an arm's two runs in a pass over the other arm's two); "pooled" is both
builds of one code against both of the other, twelve runs each.

**Prefill:**

| file | A | Ar vs A (control) | N vs A | Nr vs Ar | **pooled N vs A** | G vs A | Gr vs Ar | **pooled G vs A** |
|---|---|---|---|---|---|---|---|---|
| lfm2.5-350m | 1173.7 | -0.08% [+0.57 / +0.41 / -2.85] | +6.11% [+9.40 / +6.11 / +3.21] | +6.34% [+5.99 / +5.72 / +6.61] | **+6.23%** | -2.79% | -2.26% | **-2.53%** |
| minicpm5-1b | 2979.2 | +0.34% [-0.22 / +0.38 / +2.57] | +5.71% [+5.57 / +6.42 / +5.88] | +5.26% [+5.61 / +4.98 / +3.90] | **+5.57%** | -1.58% | -2.21% | **-1.75%** |
| llama-3.2-1b | 4055.1 | +1.53% [+1.89 / +0.85 / +1.41] | +4.71% [+4.74 / +4.39 / +4.69] | +4.12% [+4.82 / +4.32 / +3.47] | **+4.27%** | -1.53% | -3.16% | **-2.18%** |
| qwen3.5-0.8b | 2822.2 | +0.39% [+1.72 / +1.66 / +0.50] | +0.35% [+0.25 / +0.84 / +0.13] | +0.72% [-0.70 / -0.53 / +0.92] | +0.25% | +2.18% | +1.66% | **+2.01%** |
| spark-x2.5-1.7b | 6778.2 | -0.86% [+0.07 / -0.73 / -0.96] | -1.05% [-0.50 / -0.82 / -1.22] | +0.05% [+0.10 / +0.10 / -0.16] | -0.38% | -0.58% | +0.91% | +0.44% |

**Decode:**

| file | A | Ar vs A | N vs A | Nr vs Ar | pooled N vs A | G vs A | Gr vs Ar | **pooled G vs A** |
|---|---|---|---|---|---|---|---|---|
| lfm2.5-350m | 1262.2 | +0.02% | -0.09% | -0.12% | -0.10% | +0.54% | -0.57% | -0.09% |
| minicpm5-1b | 3052.4 | -0.18% | -0.01% | -0.21% | -0.10% | -0.94% | -0.53% | -0.63% |
| llama-3.2-1b | 4503.9 | -0.32% | -0.66% | +1.13% | -0.28% | -1.65% [-2.07 / -1.89 / -1.45] | -1.82% [-0.75 / -2.15 / -2.79] | **-1.94%** |
| qwen3.5-0.8b | 3725.6 | -0.57% | -0.48% | -0.92% | -0.82% | -3.33% [-2.70 / -2.20 / -3.71] | -1.84% [-0.41 / -2.09 / -0.80] | **-2.35%** |
| spark-x2.5-1.7b | 7454.5 | -0.65% | -0.59% | +0.17% | -0.04% | -1.97% [-2.26 / -1.74 / -1.92] | -1.94% [-1.28 / -3.35 / -1.87] | **-1.56%** |

**H1 holds, and larger than predicted.** Taking the asm out costs gcc 14
**+6.2% of prefill on lfm2.5-350m, +5.6% on minicpm5-1b and +4.3% on
llama-3.2-1b**; all eighteen per-pass ratios on those three files are
positive (+3.2 to +9.4%), on both layouts, against same-code controls of
-0.1 to +1.5%. The asm block still earns its place on the compiler it is
for, on this tree, and by more than the +4.15% that admitted it.
**H2 holds**: on the two q6_k-only files A against N reads +0.25% and
-0.38%, inside the controls. **H3 holds**: decode A against N, pooled,
-0.82 to -0.04% on all five.

**H5 holds on the q4 files and fails on the q6_k ones, the other way
round.** gcc 12.4 still builds 1.75-2.5% faster prefill than gcc 14.2 + asm
where the asm runs; that residual is the one "gcc 12.4 against gcc 14.2" left
at 3.4-4.1% and "The panel table re-based" priced (L7, L8) without closing.
`perf record` of 512-token prefills puts it in `panel_gemm`: 7323 / 7326
samples (A) against 7132 (G) on lfm2.5-350m, 15421 / 15423 against 14990 /
14935 on minicpm5-1b, +2.7% and +3.1%. On qwen3.5-0.8b **gcc 14 is 2.0%
faster** in prefill, and on spark the compilers tie: the q6_k panel, inlined
in `mm_worker`, is ~3% faster on gcc 14 (minicpm5-1b: 3701 / 3684 samples
against 3844 / 3795).

**H6 fails.** gcc 12.4 decodes faster than gcc 14.2 on every file that has
q6_k weights, and by about their share of the bytes: spark (all q6_k)
-1.6%, qwen3.5-0.8b (all q6_k) -2.4%, llama-3.2-1b (q6_k 54% of the read)
-1.9%, minicpm5-1b (q6_k 42%) -0.6%, lfm2.5-350m (none) -0.1%.

**H7: prefill holds, decode does not.** syl-demo's gcc 12.4 against README's
pi5c rows (gcc 12.2, the same code): prefill -1.2 / +0.7 / +0.5 / -0.7 /
+0.1% (lfm, minicpm, llama, qwen, spark), decode -3.2 / -1.9 / -2.9 / -1.1 /
-3.4%. `tests/membw` at two readers is the difference: 12.92 GB/s here over
a 1.4 GB file against pi5c's 13.35 over 1.65 GB, -3.2%, where this board read
13.27-13.50 on 2026-09-16 with its desktop session stopped. The desktop is
running here, and a display's scanout is a DRAM reader, so the likely
reading is that syl-demo as a desktop has about 3% less memory for decode
than pi5c headless. Not tested: stopping the desktop was not in this
section's remit.

So what a new Pi 5 user on Debian 13 gets from this tree against README
(A, tok/s): lfm2.5-350m 436 / 50.7 (README 454 / 52.1), minicpm5-1b 172 /
21.0 (173 / 21.6), llama-3.2-1b 126 / 14.2 (128 / 14.9), qwen3.5-0.8b 181 /
17.2 (179 / 18.0), spark-x2.5-1.7b 75.5 / 8.6 (75.9 / 9.1): prefill within
4%, decode 2.7-5.3% under, of which about 3% is this board's memory and the
rest gcc 14's q6_k decode.

## Where gcc 14's decode goes: one loop, and six MOVs

Started with `perf`, not with bench batches.

- **`tests/gemvbench`** over spark-x2.5-1.7b's matrices at two readers, A
  and G alternating, three rounds: **108.4-108.8 ms on both** (12.9 GB/s).
  No gap, where the engine's decode is 1.7% slower on A.
- **`perf stat`**, `PN_BENCH_PP=16 PN_BENCH_TG=192`, spark, ABBA x2: decode
  21.60-21.73 s (A) against 21.28-21.32 s (G); cycles 193.5-194.3 G against
  189.9-190.8 G, +2.0%; IPC 2.26-2.28 against 2.29. The instruction excess
  (+0.9%) is spinners spinning longer, so it localises nothing.
- **`perf record`** (1999 Hz), the same shape, ABBA: every symbol's share is
  the same on both (mm_worker 53.2 / 53.3%; the pool's spin and its clock
  reads 45%). Counting samples inside the q6_k decode loop's address range:
  **55668 / 55538 (A) against 54223 / 54469 (G), +2.4%**, and the rest of
  `mm_worker` 2720 / 2678 against 2741 / 2587. The decode gap is that loop.
- **Why gemvbench cannot see it:** it does not contain the engine's loop.
  The q6_k super-block loop (the one that steps `add x1, x1, #0xd2`) is
  **155 instructions in `./pinfer` on both compilers**, but 152 in gcc 14's
  `tests/gemvbench` and 157 in gcc 12's, each in its own order: LTO inlines
  `dot_q6k_i8` into a different caller in each binary and schedules it anew.
  gemvbench measures a q6_k loop, not the one decode runs.
- **Disassembly diff** of the two engine loops: the same 16 SDOTs, 16 bit
  selects, 12 ADDP, 8 FMUL, 8 SCVTF, 4 FMLA; but gcc 14 has **24 vector MOVs
  against 18** (six register copies, from choosing BIT forms for six of the
  selects and bouncing the float accumulator through three registers where
  gcc 12 uses two) and five fewer load instructions (more LDP pairing).
  Vector-pipe ops: **131 against 125, +4.8%**; the loads ride their own pipes.
- **Priced with no memory system**: both loops lifted verbatim out of the
  two binaries into one probe (`q6price`: eight super-blocks L1-resident, one
  core, the same inputs, both printing the same sum): **gcc 14's order 72.57
  cycles a super-block, gcc 12's 69.03, +5.1%**, four rounds each inside
  0.02%. The loop is bound by the two vector pipes, and gcc 14 puts six more
  ops on them. At two readers memory allows about 78 cycles a super-block
  (1402.6 MB a token at 12.9 GB/s over 3.34 M blocks a reader), so the loop
  is near enough to that edge for 5% of issue to show as 2% of decode.

Every SDOT in both loops is seeded by a `MOV` from a zeroed register (16 of
the 24 and of the 18 MOVs): `vdotq_s32(vdupq_n_s32(0), ...)` is CSE'd into
one zero and copied. "The panel table re-based" priced a `MOVI` seed against
a `MOV` seed at +6.3% of the panel block. The same probe with each seed
`MOV` rewritten as `MOVI #0`, nothing else changed:

| loop, cycles a super-block | as emitted | MOVI seeds | |
|---|---|---|---|
| gcc 14.2's | 72.57 | **64.53** | **-11.1%** |
| gcc 12.4's | 69.03 | **61.49** | **-10.9%** |

On the A76 a `MOVI #0` does not cost what a vector `MOV` does, and sixteen
of them come off the pipes that bound this loop.

## Hypothesis, written before the edit

| | |
|---|---|
| D1 | **q6_k decode dot: seed each SDOT with its own `MOVI`**, one small asm statement per SDOT (`movi` + `sdot`, early-clobber output; the loads and everything else left to the compiler), so no zero register is copied. Bit-exact: the same int32 sums. Predict the engine's q6_k loop near 64 cycles a super-block on gcc 14 in the probe, and decode **-2 to -3.5% on spark-x2.5-1.7b and qwen3.5-0.8b**, -1 to -2% on llama-3.2-1b, -0.5 to -1.5% on minicpm5-1b, flat on lfm2.5-350m (no q6_k); prefill flat everywhere. On gcc 12.4, nearer the memory edge already, -0.5 to -1.5% on the q6_k-only files. Either way gcc 14 should then decode at least as fast as gcc 12 does today |

### D1 built: what each compiler emits

`pn_sdot_z()`, one `movi` + `sdot` asm statement, in place of the eight
`vdotq_s32(vdupq_n_s32(0), ...)` of each half of `dot_q6k_i8`. The q6_k
decode loop inside `mm_worker`, per build:

| build | instructions | vector MOV | MOVI | vector ops less MOVI | L1 probe, cycles a super-block |
|---|---|---|---|---|---|
| A, gcc 14.2 | 155 | 24 | 0 | 131 | 72.55 |
| **F, gcc 14.2 + D1** | **151** | **4** | 16 | **111** | **62.4 (-14.0%)** |
| G, gcc 12.4 | 155 | 18 | 0 | 125 | 68.95 |
| GF, gcc 12.4 + D1 | 160 | 4 | 16 | 111 | 62.57 (-9.3%) |
| M, gcc 13.3 | 155 | 18 | 0 | 125 | 68.91 |
| MF, gcc 13.3 + D1 | 160 | 4 | 16 | 111 | 62.45 (-9.4%) |

(The probe here lifts each loop out of its binary automatically, pointers
and masks found from the loop itself; it reproduces the hand-set 72.57 /
69.03 above to 0.1%. Three rounds, each loop inside 0.2%.) Besides the
sixteen seeds, gcc 14 drops four of its other copies once the seeds stop
tying up a zero register. All three compilers land within 0.3% of each
other.

Output: `logits --all`, `--top 5` and 32 greedy tokens with and without
the drafter (which is what exercises `dot_q6k_i8`) give the digests above for
F, GF, MF and M on all five files; `tests/kcheck` 0 failures on each.

The relinks for this pair: **Ar** (280 NOPs) moves gcc 14's `mm_worker` by
+0x3c0, fifteen cache lines, so it leaves the q6_k loop at the same offset
mod 64 (24) and is **not** an alignment control for it; **As** / **Fs** (284
NOPs) move it +0x3e0, putting the loop at 56 (A) / 52 (F) mod 64. Both kinds
are in the windows below.

### D1 on gcc 14.2: two windows, the order rotated between them

Window 2 (20:22-20:56, five files, `A Ar As F Fr Fs Fs Fr F As Ar A`) and
window 4 (21:18-21:43, the three q6_k-heavy files, `F Fs As A Ar Fr Fr Ar A
As Fs F`), each three passes, the same discipline as window 1: 288 runs,
2400 MHz at every sample, `throttled=0x0` at both ends of all eight
windows, 53.2-68.6 C, `tests/resident` 100.00% at both ends, membw at the
head of window 2 13.46 / 12.91 / 12.57 / 12.13. Decode ms, medians over both
windows (twelve runs an arm), then the pooled change (F Fr Fs against A Ar
As, 36 runs a side) and every per-pass ratio of a D1 build against the
same-layout A build:

| file | A | Ar | As | F | Fr | Fs | **pooled** | per pass, both windows |
|---|---|---|---|---|---|---|---|---|
| spark-x2.5-1.7b | 7436.5 | 7440.9 | 7415.3 | 7320.4 | 7304.9 | 7305.9 | **-1.63%** | 18 of 18 below A, -0.94 to -3.12% |
| qwen3.5-0.8b | 3686.9 | 3706.9 | 3693.9 | 3646.2 | 3647.1 | 3649.8 | **-1.18%** | 16 of 18 below, +1.09 to -2.88% |
| llama-3.2-1b | 4499.6 | 4510.6 | 4538.5 | 4454.4 | 4462.9 | 4451.1 | **-1.18%** | 16 of 18 below, +0.53 to -2.68% |
| minicpm5-1b (window 2) | 3058.6 | 3058.1 | 3057.6 | 3044.2 | 3046.9 | 3030.7 | -0.59% | 4 of 9 below |
| lfm2.5-350m (window 2, no q6_k) | 1256.3 | 1264.2 | 1268.8 | 1273.3 | 1255.8 | 1260.3 | -0.03% | the control |

Same-code controls, pooled per window: Ar and As against A -0.38 to +1.32%
on decode medians, per-pass means -0.33 to +1.57%. Prefill, pooled D1
against not: +0.05, +0.18, -0.22, -0.08, -0.16%: flat, as it must be (T > 1
never reaches this dot but for one column of `lm_head`).

**D1 holds on gcc 14, at about half the size predicted**: -1.6% on the
all-q6_k spark, -1.2% on qwen3.5-0.8b and llama-3.2-1b, -0.6% on
minicpm5-1b, nothing without q6_k, the order of the files' q6_k shares. The
probe's -14% of issue turns into what gcc 14 was losing to the memory edge
and no more: F's decode now sits with window 1's gcc 12.4 (spark 7305-7320
against G's 7308; qwen 3646-3650 against 3601-3641; llama 4451-4463 against
4405-4430, where gcc 12 keeps about 0.7%). On spark it clears the per-arm
spread outright (F's twelve runs 7258-7406 against A's 7405-7501); on qwen
and llama the ranges overlap by single slow runs, and the reading rests on
the pooled change being the opposite sign to, and larger than, every
same-code control, with 16 of 18 passes agreeing in each.

### D1 on gcc 12.4 and 13.3: nothing to take

Window 3 (20:57-21:18, the three q6_k-heavy files, `G Gr GF M MF MF M GF Gr
G`, three passes; 90 runs, 2400 MHz throughout, 0x0 at both ends, 52.1-68.1
C). Decode:

| file | G | Gr | GF | GF, pooled vs G+Gr [per pass vs G] | M | MF | MF vs M |
|---|---|---|---|---|---|---|---|
| spark-x2.5-1.7b | 7298.0 | 7332.9 | 7314.6 | -0.19% [+0.35 / -0.11 / -0.18] | 7275.2 | 7305.9 | +0.42% [+0.36 / +1.27 / -0.48] |
| qwen3.5-0.8b | 3640.6 | 3637.0 | 3623.8 | -0.41% [-0.02 / -0.38 / -0.48] | 3643.4 | 3650.8 | +0.20% [+0.90 / -0.14 / +0.27] |
| llama-3.2-1b | 4405.4 | 4411.4 | 4444.0 | **+0.86%** [+0.11 / +0.04 / +1.03] | 4421.0 | 4442.4 | +0.49% [+1.29 / +0.53 / -1.23] |

Prefill: GF against G and Gr -0.33 to +0.51%, MF against M -0.34 to +0.54%. The
gcc 12 and gcc 13 loops were already under the memory edge (69 cycles
against about 78 allowed), so 9% more issue buys them nothing, and on
llama-3.2-1b gcc 12 reads slower with it on all six passes against G and
Gr, by less than 1%. Which is what the rule about benching every compiler
is for.

**Kept, gated `__GNUC__ >= 14`** like `PN_PANEL_ASM`, with the reason in
the comment. The committed source builds, on the board: gcc 14.2
`d48d0f60` (**the F binary benched above, byte for byte**), gcc 12.4
`54a39d66` and gcc 13.3 `6875f03b` (**G and M, the binaries main builds
today**, byte for byte). clang was not measured and keeps the intrinsic.
No paired nll: nothing here changes arithmetic, and the digests say so.

## The q6_k prefill panel has the same seeds

`panel_gemm_q6k`, inlined in `mm_worker`, runs two four-SDOT chains a
column, each seeded by `vdotq_laneq_s32(vdupq_n_s32(0), ...)`: eight seeds
per iteration (two 16-weight units, four rows, four columns: 512 MACs). gcc
14.2 emits them as eight `mov vN.16b, v24.16b` from a zero register, in an
88-instruction loop with ten vector MOVs; gcc 12.4's is 96 instructions with
ten as well. The same lift-and-price probe on gcc 14's loop (one core, L1,
64 iterations a call, four rounds), as emitted and with the eight seed MOVs
rewritten as `MOVI #0`:

| gcc 14.2's q6_k panel loop | cycles an iteration | MAC/cycle |
|---|---|---|
| as emitted | 36.37 | 14.1 |
| MOVI seeds | **32.90** | 15.6 |
| | **-9.5%** | |

(gcc 12's loop builds its addresses through chains of ADDs that the lifter
cannot set up safely, so it is not priced here; the engine decides it.)

## Hypothesis, written before the edit

| | |
|---|---|
| P1 | **q6_k prefill panel: seed each of `PN_PANEL_COL_Q6`'s two chains with its own `MOVI`**, one `movi` + by-element `sdot` asm statement per chain head, the rest of the macro untouched. Bit-exact. Prefill is issue bound, so unlike D1 this should reach the engine at the panel's measured block-to-prefill rate (about 0.4, "The panel table re-based"): predict prefill **-2.5 to -4% on spark-x2.5-1.7b and qwen3.5-0.8b** (all q6_k), -1 to -1.5% on llama-3.2-1b (w_down, 32% of its matmul time), -0.3 to -1% on minicpm5-1b, flat on lfm2.5-350m and on every decode. On gcc 12.4 and 13.3, whose loop has the same eight MOV seeds: the same direction, size to be measured, and gated by what the windows say |

### P1 built

`pn_sdot_z_lane0()`, `movi` + `sdot ... .4b[0]` as one asm statement, at the
head of each chain in `PN_PANEL_COL_Q6`. The q6_k panel loop inside
`mm_worker`: gcc 14.2 88 -> **86 instructions, 10 -> 0 vector MOVs**, 8
MOVIs; gcc 12.4 96 -> 95, 10 -> 1; gcc 13.3 88 -> 87, 10 -> 1 (gcc 12 and
13 built with the gate forced on, for measuring). The q4 panel and the q8_0
panel loops are untouched. `logits --all` over the 575-token prompt (which
runs this panel), `--top 5` and greedy text: the same digests as every build
above, on all five files and all three compilers; `tests/kcheck` 0 failures.

### P1 on gcc 14.2

Window 5 (21:58-22:32, five files, `F Fr Fs P Pr Ps Ps Pr P Fs Fr F`, three
passes, D1 in every arm; 180 runs, 2400 MHz at every sample, 0x0 at both
ends of all five windows, 53.8-68.6 C). Prefill ms, then the pooled change
(P Pr Ps against F Fr Fs, eighteen runs a side) and the nine per-pass
ratios against the same-layout F build:

| file | F | Fr | Fs | P | Pr | Ps | **pooled** | per pass |
|---|---|---|---|---|---|---|---|---|
| spark-x2.5-1.7b | 6709.9 | 6699.7 | 6713.5 | 6337.7 | 6314.7 | 6305.8 | **-5.79%** | 9/9, -5.31 to -6.07% |
| qwen3.5-0.8b | 2833.9 | 2824.6 | 2832.4 | 2699.8 | 2709.2 | 2702.6 | **-4.48%** | 9/9, -2.99 to -5.55% |
| llama-3.2-1b | 4074.3 | 4066.4 | 4056.9 | 4021.8 | 4018.0 | 4044.4 | **-1.08%** | 9/9, -0.11 to -1.63% |
| minicpm5-1b | 2976.0 | 2986.8 | 2973.9 | 2956.2 | 2955.9 | 2959.5 | **-0.71%** | 8/9 |
| lfm2.5-350m (no q6_k) | 1174.3 | 1173.5 | 1169.1 | 1171.3 | 1170.7 | 1166.5 | -0.29% | the control |

Controls Fr and Fs against F: -0.45 to +0.36% on prefill medians. Decode,
pooled: -0.08, -0.85, -0.18, +0.05, +0.25%: flat. On the two all-q6_k files
every P build's slowest run is faster than every F build's fastest.

### P1 on gcc 12.4 and 13.3

Window 6 (22:32-22:53, the three q6_k-heavy files, `G Gr GP M MP MP M GP Gr
G`, three passes; 90 runs, 2400 MHz throughout, 0x0 at both ends, 53.2-68.1
C). Prefill:

| file | G | Gr | GP | GP, pooled vs G+Gr [per pass vs G] | M | MP | MP vs M [per pass] |
|---|---|---|---|---|---|---|---|
| spark-x2.5-1.7b | 6735.8 | 6736.8 | 6546.3 | **-2.83%** [-3.02 / -2.55 / -2.85] | 6677.1 | 6237.2 | **-6.59%** [-7.20 / -7.02 / -5.44] |
| qwen3.5-0.8b | 2884.5 | 2893.7 | 2821.9 | **-2.34%** [-2.22 / -3.59 / -0.73] | 2826.2 | 2683.8 | **-5.04%** [-6.15 / -5.34 / -4.60] |
| llama-3.2-1b | 4009.1 | 3988.6 | 3976.8 | -0.48% [-1.18 / -0.17 / -1.66] | 3978.0 | 3901.9 | **-1.91%** [-1.87 / -2.71 / -1.48] |

Gr against G +0.01 / +0.32 / -0.51%. Decode, GP and MP against their base:
-0.56 to +0.31% pooled, flat.

**P1 holds on every compiler measured, and larger than predicted on gcc 14
and 13**: prefill is issue bound, so the MOVs come straight off it, and the
block-to-prefill rate on the all-q6_k files is about 0.6 here (-9.5% of
block, -5.8% of prefill) where the q4 panel's asm gave about 0.4. gcc 12.4's
q6_k loop was already scheduled better than gcc 14's (window 1: gcc 14 read
2.0% faster on qwen3.5-0.8b prefill *despite* that loop; now it is -6.4%)
and it gains half as much. **Kept, gated `__GNUC__ >= 12` (clang not
measured)**. The committed source builds, on the board, gcc 14.2
`f40ebf83`, gcc 12.4 `6a8ef62e` and gcc 13.3 `74a7d900`: **P, GP and MP,
the binaries benched, byte for byte**.

## Where this leaves the build a new Pi 5 user gets

The shipped tree on gcc 14.2 (A, window 1) against this branch on gcc 14.2
(P, window 5), syl-demo, tok/s from the medians:

| file | prefill A -> P | decode A -> P |
|---|---|---|
| spark-x2.5-1.7b | 75.5 -> **80.8** (+7.0%) | 8.59 -> **8.75** (+1.9%) |
| qwen3.5-0.8b | 181.4 -> **189.6** (+4.5%) | 17.18 -> **17.60** (+2.4%) |
| llama-3.2-1b | 126.3 -> 127.3 (+0.8%) | 14.21 -> 14.32 (+0.8%) |
| minicpm5-1b | 171.9 -> 173.2 (+0.8%) | 20.97 -> 21.08 (+0.5%) |
| lfm2.5-350m | 436.2 -> 437.2 | 50.70 -> 50.54 |

(Across windows, so each row carries about the windows' 0.5-1% drift; the
within-window changes are the tables above.)

Against gcc 12.4 on the same board and tree, which is what pi5c and the
8 GB board build: **gcc 14 now leads prefill by about 6% on the all-q6_k
files** (spark 6316 against GP's 6546 and G's 6736; qwen 2700 against 2822 /
2885), decodes them within 0.6%, and still trails by what the q4 panel's
asm leaves: prefill 2.5% on lfm2.5-350m (q4_0), 0.8% on minicpm5-1b and
~0.5% on llama-3.2-1b, decode ~0.7% on llama-3.2-1b.

## Not done, and why

- **README's Pi 5 rows are not re-benched.** They are pi5c / gcc 12.2
  numbers on `1e6ffaf`, and P1 moves gcc 12 prefill on every file with q6_k
  weights, by up to 2.8% on the three measured here and presumably by their
  q6_k share on the rest. A re-bench belongs to a headless board, not to
  this section.
- **syl-demo's decode sits ~3% under pi5c's at the same compiler**, and
  `tests/membw` at two readers says the same. The desktop session is the
  suspect (a display's scanout reads DRAM) and was not stopped to test it.
- **The q4 panel's gcc 14 residual** (prefill -1.75 to -2.5% against gcc
  12.4 on the q4 files) is `panel_gemm`, +2.7-3.1% of samples; "The panel
  table re-based" (L7, L8, L9) priced what is left in that block, and
  nothing here changes that pricing.
- **Two more loops have MOV seeds**, found on the way and not measured: the
  q8_0 panel (by its shape, the 71-instruction loop in gcc 14's `mm_worker`
  with 32 by-element SDOTs and 4 MOV seeds; SmolLM2-135M/360M are q8_0
  files) and gcc 12/13's `PN_PANEL_COL`
  (one a column). The first is the same question as P1 on a smaller share
  of the fleet. The second has history: the asm panel, which seeds with
  MOVI, cost gcc 12 1.8% (the 2026-09-16 section), for its order and its
  hoisted loads rather than its seeds, so it would need its own probe.
- **`tests/gemvbench` does not measure the engine's q6_k decode loop**: LTO
  schedules `dot_q6k_i8` separately into each binary's caller (152, 155 and
  157 instructions in three binaries). A claim about that loop's speed needs
  the engine's own instructions, as the lifted probe here does, or the
  engine's own clock.

---

# The row hole's threshold under the PMU, on pi5c — 2026-09-24

Board: `pi5c` (192.168.86.114), Pi 5 4 GB, Cortex-A76 r4p1 (MIDR part
0xd0b), kernel 6.12.25+rpt-rpi-2712, **16 KB pages**, gcc 12.2, `performance`.
Tree: main `38a1813` plus `tests/pmu` (new) and `tests/rowhole`'s `set=`
(counters in its cols sweep), both through `tests/pmu.h`. Built in
`~/pmuwork` on the board. `kernel.perf_event_paranoid` is 2 (the OS default)
and user-only counting of one's own threads needs nothing more, so no
sysctl was changed and `perf` is not installed: the counters are opened by
`perf_event_open(2)` from the tools themselves.

The question the 2026-09-16 section ("The row hole") left: a one-reader q4_1
row walk in `dot_q4_i8`'s grouped order falls off a cliff at about 1900
bytes of row, matching no page, way, line or L1 size, and "would want PMU
counters". The tree has since left q4_1: q4_k and q6_k rows are one
contiguous run per super-block, q4_0 and q8_0 are a scale run plus a quant
run, and their decode dots pull the scale run into L1 first (`pn_pull1`).

**The instrument, checked before any hypothesis below was measured.** One
`rowhole` call at cols 2048 and 4096 on `lfm2.5-1.2b.pnf`, one reader, to
see that the counters count: on the plain front-to-back read (`lin`)
`L3D_CACHE_REFILL` (0x2A) is **1.000 per 64-byte line read** and
`BUS_ACCESS` (0x19) 8.00 (a 64-byte line in eight 8-byte beats, by the
look of it), and `L1D_TLB_REFILL` 0.004 per line, one per 16 KB page. That
call also printed the grouped walk at 4096 (it is `rowhole`'s default
sweep), and its numbers are in the hypotheses' background below; it was one
reading, and nothing is concluded from it alone.

## Hypotheses, written before measuring

| | |
|---|---|
| R11 | **The cliff is gone from today's decode kernels.** `tests/pmu`'s synthetic sweep, one reader, cols 1024 to 12288: q4_k, q6_k (one stream) and q4_0, q8_0 (the scale run pulled) read within 2% of flat GB/s at every width. q4_0 built with `-DPN_Q4_HDR=0` (its two streams in flight together) falls at some width, as q4_1 did; if it does not, two streams are not enough to make the hole |
| R12 | **The hole is not extra traffic.** In `rowhole`'s grouped walk every line still comes from DRAM once (0x2A = 1.00 per line) and `BUS_ACCESS` is unchanged across the cliff, so the bytes are the same and what falls is how many of them are in flight: memory-level parallelism, i.e. the prefetchers, not the bus |
| R13 | **Not the TLB.** `L1D_TLB_REFILL` and `DTLB_WALK` stay at one per 16 KB page read either side of the cliff |
| R14 | **The bend is set by the scale runs' length in lines, not by the row's bytes.** A q4_1 row is d (cols/16 B), m (cols/16 B), q (cols/2 B), and the grouped walk touches d's and m's k-th lines only when q has reached its 8k-th line, i.e. **behind** the stream the prefetcher is following, which by then is a row's worth of lines ahead. While d and m are at most two lines (cols <= 2048, row <= 1280 B) every such touch is to a line the pass over the previous row's end already brought in; from three lines on (cols ~3072, row ~1920 B: the old "about 1900") a touch lands on a line nobody prefetched. Predict: the time and the demand counters (`L1D_CACHE_REFILL` 0x03 and its `_INNER` 0x44 / `_OUTER` 0x45 split, `L2D_CACHE_REFILL` 0x17) bend together at a width where the scale run crosses a line count, and `STALL_BACKEND` (0x24) per line rises with it |
| R15 | **The A72's prefill finding, asked of the A76** (backend/neon/CLIMB.md, "the A72's long-row gap under the PMU": walking a wide row in 2048-weight slices, each over all of a reader's panels, took 18-26% off the A72's panel at cols 8192). The A76's L1D is 64 KB four-way and its L2 is 512 KB a core with a 2 MB L3 behind, so the panel beside a pass's activations fits L1 to about twice the A72's width, while the chunk's block (655 KB at 8192, T = 64) is past the L2 and inside the L3. Predict `tests/pmu kslice=2048` against the plain order at T = 64: **flat to 2048, -3 to -10% at 8192 and more at 12288**, the gain tracking `L2D_CACHE_REFILL` (0x17) rather than L1 refills |

(R15 was added after R11-R14 had been measured and before its own run.)

## R11: today's decode kernels have no cliff, and the pull is why (19:14-19:16, 47.2 -> 51.6 C)

`tests/pmu`, one reader, a synthetic matrix of each type at every width from
1024 to 12288 in steps of 256, 256 MB a pass, five passes after a warm one.
`-DPN_Q4_HDR=0 -DPN_Q8_HDR=0` is the same tree with the scale-run pull
compiled out (md5 checked distinct: `4f4da91b` against `cabc1f1b`). 0x0 and
2400 MHz at both ends of every window here.

| type (row bytes at 1024 / 12288) | GB/s, cols 1024-4608 | GB/s, 5120-12288 | L1 demand refills per line |
|---|---|---|---|
| q4_k (576 / 6912) | 7.38-7.51 | 7.33-7.51 | 0.06-0.08 |
| q6_k (840 / 10080) | 7.05-7.13 | 7.00-7.09 | 0.07-0.08 |
| q4_0, pulled (576 / 6912) | 8.98-9.48 | 9.05-9.51 (9.1-9.2 past 9216) | 0.07-0.13 |
| **q4_0, not pulled** | 9.12-9.47 | **7.11-8.35** | 0.07 -> 0.15 -> 0.30 |
| q8_0, pulled (1088 / 13056) | 13.28-13.46 | 12.77-13.30 | 0.85-0.94 |
| **q8_0, not pulled** | 11.97-13.42, alternating | **10.26-11.62** | 0.92 -> 0.46 |

**R11 holds.** The shipping kernels are flat across every width (q4_k 2.4%
end to end, q6_k 1.9%), with a -2 to -4% taper past 6 KB rows on the two
pulled types. Two things qualify it. At one reader q4_k, q6_k and q4_0 are
bound by the dot, not the bus (7.0-9.5 GB/s against 13.8): a core that slow
leaves the prefetcher every line in time (0.06-0.13 demand refills a line)
and could not show a memory cliff whatever the pattern. q8_0 is the one
decode kernel at the bus, and it is flat because of the pull: without it
q8_0 falls 13-23% past 5 KB rows (cols 5120 on), and q4_0, a scale run and a quant run like
q8_0, falls 12-25% from 2880-byte rows (cols 5120) on. **Two streams are
enough to make the hole**, and the 2026-09-16 pull, measured then on q4_1
and q8_0, is what keeps it out of q4_0 today.

The verify chunk (`gemm_small`, T = 4, which has no pull): one reader, q8_0
6.1-6.5 GB/s to 8 KB rows and 5.7-6.3 past (L1 refills 0.07 -> 4.1 per 1024
MACs as four columns' activations and three rows of look-ahead outgrow the
64 KB L1), q4_0 2.7-3.1 flat; four readers 9.8-15.4 GB/s with no trend in
width (passes of ~20 ms: noisy). No cliff to find there, so the "What is
left" item that expected one in `gemm_small` is answered no.

## R12 and R13 hold; R14 is refuted; the threshold is the prefetcher's share

`tests/rowhole set=mem` and `set=rd`, one reader, cols 1024 to 6144 in steps
of 128, five passes over `lfm2.5-1.2b.pnf` (727 MB) a mode, counts per 64 B
line read. The grouped walk (`grp`, the q4_1 kernel's order), and beside it
the same bytes front to back (`lin`) and with the scale runs pulled first
(`pre`):

| cols (row B) | grp / lin | grp: L1 demand refills | of which from DRAM (0x45) / from L2-L3 (0x44) | L2 demand refills | `STALL_BACKEND` |
|---|---|---|---|---|---|
| 1024 (640) | 1.00 | 0.98 | 0.90 / 0.09 | 0.91 | 5.3 |
| 2048 (1280) | 1.00 | 0.89 | 0.75 / 0.15 | 0.85 | 5.6 |
| 2560 (1600) | 1.00 | 0.79 | 0.67 / 0.12 | 0.85 | 5.7 |
| 2944 (1840) | 1.00 | 0.75 | 0.61 / 0.14 | 0.79 | 5.8 |
| **3072 (1920)** | **0.94** | **0.61** | 0.42 / 0.19 | 0.58 | 6.6 |
| 3584 (2240) | 0.91 | 0.58 | 0.41 / 0.17 | 0.54 | 7.0 |
| 3840 (2400) | 0.81 | 0.49 | 0.31 / 0.18 | 0.43 | 8.6 |
| **4096 (2560)** | **0.585** | **0.39** | 0.20 / 0.20 | 0.29 | 13.9 |
| 5120 (3200) | 0.69 | 0.33 | 0.14 / 0.20 | 0.25 | 11.0 |
| 6144 (3840) | 0.78 | 0.44 | 0.23 / 0.22 | 0.32 | 9.2 |
| `lin`, every width | 1 | 0.96-1.00 | 0.83-0.89 / 0.11-0.13 | 0.87-0.91 | 6.3-7.2 |
| `pre`, every width | 1.00 | 0.95-0.99 | 0.84-0.94 / 0.05-0.13 | 0.86-0.94 | 4.8-5.5 |

In every mode and at every width `L3D_CACHE_REFILL` reads **1.000** per
line (1.023 at most, on one plain read) and `BUS_ACCESS_RD` **4.002** (4.09), and `L2D_TLB_REFILL` 0.004 (one per
16 KB page). **R12 holds**: the hole moves not one byte more or less over
the bus. **R13 holds**: not the TLB.

**R14 is refuted in its shape.** The bend is not a step at a scale-run line
count. What the counts show instead is continuous. A demand refill is a
line the core asked for before anything else did, so one minus that
column is the share of the lines a prefetcher fetched first. On the plain
read the core fetches 96-100% of its lines itself at every width, and with
the scale runs pulled 95-99%. On the grouped walk the prefetcher's share grows
smoothly with the row: **2% at 640-byte rows, 11% at 1280, 25% at 1840**,
with the bandwidth unchanged at 13.8 GB/s all the way, and then the time
breaks at 1920 bytes, where the share reaches 39%. Past that, grouped
bandwidth falls in step with it: 61% at 2560 bytes, where the walk runs at
0.585 of the plain read, and the cycles per line the core stalls on its
back end (0x24) double. The slow runs are not reading more; the prefetcher
is fetching more of what they read, and a core whose lines are the
prefetcher's gets fewer of them per microsecond than one that misses on
them itself. Two rows that start on a line boundary are the deepest points of their
neighbourhoods: 1920 B (0.94 against 0.99-1.00 either side) and 2560 B
(0.585 against 0.77 and 0.72); 2240 B is not (0.915 against 0.97 and 0.855).

So the ~1900 bytes is not the size of any structure. It is where the
prefetcher's share of a three-stream walk, rising with the row's length
(longer runs give its stream detection longer to train before each row
restarts them), passes about a third of the lines. A single stream (`lin`,
`pre`, q4_k, q6_k) never hands it that share at any length, which is why
the pull works and why a q4_k row "has no row hole". This is inference
from the counts about a mechanism the A76's PMU does not count directly:
there is no prefetch event in the A76's list (Linux's
`pmu-events/arch/arm64/arm/cortex-a76`), so the share is read as the lines
demand did not refill. Two readers, same sweep in steps of 256: the plain
read already hands the prefetcher 48% of its lines at full bandwidth (each
core needs only half of it), and the grouped walk's hole is the 3840-5120
band (0.89-0.98), where its share is 52-65%, though 5376-6144 run level at
54-61%: at two readers a core needs half the bus, and a high share is not
by itself a loss there. The engine threshold
lower than the probe's (MiniCPM5's 1280-byte rows gaining 2.5%) fits the
same reading, since a core busy with the dot runs further behind its own
misses, but it was not measured here.

## R15 refuted: the A76 has no long-row prefill gap (19:29, 48.3 -> 58.7 C)

`tests/pmu`, T = 64, 1 GMAC a pass (the passes are 2-8 ms here, so times are
noisy and the cycles are the reading), seven passes:

| cycles per 1024 MACs | q4_k, 1 reader | q4_k, 4 | q6_k, 1 | q6_k, 4 |
|---|---|---|---|---|
| cols 2048 | 68.3 | 68.8 | 80.0 | 80.7 |
| 4096 | 67.9 | 67.9 | 79.4 | 79.5 |
| 8192 | 69.2 | 69.7 | 78.4 | 78.9 |
| 12288 | 69.1 | 70.9 | 79.2 | 82.8 |
| 8192, `kslice=2048` | 70.3 (+1.7%) | 71.5 (+2.5%) | 83.6 (+6.7%) | 84.6 (+7.1%) |

Flat within 6% from 2048 to 12288, with L1 refills 1.1-2.2 per 1024 MACs
(the A72's were 6-9), and the slice order costs 2-7%. The A76's 64 KB
four-way L1 holds a panel and its activation streams at every width here,
and its L2 misses land in the L3. **neon-dp keeps its order**; the A72's
fix does not carry.

# 2026-10-02 — claimed decode rows on the A76 (`syl-demo`): why `acf2792` cost Llama-3.2-1B 4%

Board: `syl-demo`, Pi 5 4 GB, 4 x Cortex-A76 at 2.4 GHz, 16 KB pages, gcc
14.2, neon-dp. `acf2792` (backend/neon/CLIMB.md, 2026-10-01, G7) made
`pn_matmul` hand a decode matmul's rows out by claim, 32 KB of weights at a
time from a cursor per reader, on every backend; it was measured on the
A72 only. The lead's check here, main `0596bde` against `acf2792`, A B B A
x 3, `bench --no-warm --draft 0`, 49 -> 69 C, 0x0, decode tok/s:
llama-3.2-1b 15.0 15.0 15.0 15.0 15.0 14.9 against 14.5 14.4 14.4 14.4
14.6 14.4 (**-4%**, six of six), minicpm5-1b 21.5-21.7 against 20.7-21.6
(-1%), spark-x2.5-1.7b 8.9-9.1 against 8.9 x 6 (-1%), qwen3.5-0.8b,
lfm2.5-350m and granite-4.0-350m level; prefill level; `kcheck` 0 failures
and `logits --all` identical on all six (`~/val-g7/run.log`).

## Hypotheses, written before measuring

| | |
|---|---|
| D1 | **It is a per-call cost in this backend's q6_k decode path, multiplied by the claim.** `pn_k_gemm_i8` at T = 1 on a q6_k matrix starts with `q6k_act_bias`: one ADDLV per sixteen activations over the whole column, cols bytes read and cols / 16 words written, once per call. Dealt, that is once per reader per matmul. Claimed 32 KB at a time it is once per claim, and a claim is few rows where the rows are wide: Llama-3.2-1B's `w_down` is q6_k, 8192 wide, 6720 B a row, so a claim is **four rows** and the bias pass is 8 KB read for every 27 KB of weights. MiniCPM5-1B's q6_k `w_down` (4608 wide, 3780 B) and Spark's (6656 wide, 5460 B) claim eight rows; Qwen3.5-0.8B's and Granite's q6_k rows are 1024 wide for the most part (840 B, 40 rows a claim) and LFM2.5 has no q6_k. That is the order the six files lost in. Predict: with the readers timed, the loss sits in the q6_k matmuls and not the q4_k ones; and a claim-size sweep on llama-3.2-1b reads static = 15.0, 32 KB -4%, and each fourfold larger claim a quarter of the remaining loss (128 KB -1%, 512 KB level) |
| D2 | **Not the atomics**: one fetch-add per 32 KB is under 0.01% of the bytes' time. **Not the prefetcher at the claim boundary**: a reader's claims are contiguous and ascending inside its own run, so its stream is the one the static split gave it; only what it takes from another reader's run is a second stream, and on a core pair that is served evenly that is at most the last claim. If D1's sweep does not close with size, this is what is left to ask, with `tests/pmu.h` counters around each reader |
| D3 | **The A76 has nothing for the claim to win**: decode here is at 93-98% of `membw` and no file has shown two bands. Predict the two readers' busy times within 1-2% of each other whichever cores they sit on (the timing build of the A72 section, readers pinned to each pair), so no claim size beats the static split by more than the spread and the backend's answer is 0 |

The decision moves to the backend whatever the sweep says: a
`backend/kernels.h` entry that returns the claim in bytes, 0 for a static
split, so that a number measured on one core does not reach another.

## Measured (02:40-03:51)

`~/hill-a76` on the board, built with its own gcc 14.2. The governor on
this board is `ondemand` (the lead's check above ran under it too) and was
left so; every comparison is A B B A or palindromic, so both arms ran under
it alike, and 0x0 held at both ends of every window.

**D3 holds: the A76 feeds every pair evenly.** The timing build of
backend/neon/CLIMB.md (2026-10-01; each reader's time inside `mm_worker`),
static split, readers pinned to each pair, Llama-3.2-1B, pp 64, reader busy
ms for each of four tokens:

| pair | 0,1 | 0,2 | 1,2 | 2,3 | 3,0 | 1,3 |
|---|---|---|---|---|---|---|
| reader a / reader b | 63-64 / 63 | 63-64 / 63-64 | 63 / 63 | 63-64 / 63-64 | 63 / 63-64 | 64 / 63-64 |

The A72's neighbouring pairs read 144 against 162 in the same probe. There
is nothing for a claim to even out here.

**D1 holds as far as it was asked; D2 is not needed.** A build with the
claim size read from the environment (not committed), Llama-3.2-1B,
512 / 64, two palindromic passes over the sizes, decode ms for 64 tokens:

| claim | runs | median | against static | prefill median |
|---|---|---|---|---|
| static | 4294.9, 4259.3, 4255.9, 4265.1 | 4262.2 | | 3939.9 |
| 32 KB | 4418.3, 4429.4, 4427.1, 4428.9 | 4428.0 | **+3.9%** | 3935.3 |
| 128 KB | 4335.1, 4301.3, 4280.9, 4276.4 | 4291.1 | +0.7% | 3950.7 |
| 512 KB | 4254.9, 4298.1, 4255.9, 4260.5 | 4258.2 | -0.1% | 3943.9 |
| 2 MB | 4281.3, 4253.8, 4290.7, 4289.8 | 4285.6 | +0.5% | 3985.3 |

32 KB reproduces the lead's -4% of tok/s. The timing build splits it
by type, two runs a size, ms for 64 tokens:

| claim | q4_k matmuls | q6_k matmuls | decode |
|---|---|---|---|
| static | 1867.2, 1867.1 (13.07 GB/s) | 2170.2, 2176.7 (13.13) | 4242.9, 4246.7 |
| 32 KB | 1876.3, 1886.0 | **2324.2, 2338.9** (12.20-12.28) | 4404.0, 4434.9 |
| 128 KB | 1872.2, 1874.3 | 2188.6, 2192.6 | 4263.3, 4272.5 |

The loss is in the q6_k matmuls, it is nearly gone at 128 KB, and the
readers' busy times stay within 0.5% of each other in every arm. That
matches a cost paid once per call, which this backend's q6_k decode path
has: `q6k_act_bias` makes one pass over the activation column before the
rows. At 32 KB a call to Llama's 8192-wide q6_k `w_down` (6720 B a row) is
four rows. The q4_k decode path does no per-call work and barely moved. The
bias pass was not timed on its own, so this is the reading the
measurements fit rather than a measured mechanism. No size beats the static
split, so the backend's answer is 0.

**The decision moves to the backend.** `pn_k_claim_bytes()` in
`backend/kernels.h` returns the claim in bytes, 0 meaning a static split:
32768 on backend/neon (the A72 measurement), 0 on backend/neon-dp (this
one), 0 on ref and avx2 (nothing measured). `core/forward.c` keeps one path:
one cursor per thread, where a static split is a step of the whole run.

**The final tree against main**, the lead's main binary (`0596bde`, md5
f40ebf83b9c7) against the final tree's (3288b1b10cc5), 02:48-02:59,
57 -> 69 C, 0x0, one discarded run, A B B A x 3, 512 / 64. `kcheck` 0
failures on all six files, and `logits --all` over 70 ids plus 48 greedy
tokens with the top five md5-identical between the two on all six.
Medians of six, decode ms for 64 tokens (tok/s):

| file | main | final tree | decode | prefill |
|---|---|---|---|---|
| llama-3.2-1b | 4266.9 (15.0) | 4273.0 (15.0) | +0.14% | -0.5% |
| qwen3.5-0.8b | 3556.6 (18.0) | 3577.3 (17.9) | +0.58% | -0.7% |
| minicpm5-1b | 2971.7 (21.5) | 2987.1 (21.4) | +0.52% | +0.3% |
| lfm2.5-350m | 1202.3 (53.2) | 1206.4 (53.1) | +0.34% | -0.1% |
| granite-4.0-350m | 1569.4 (40.8) | 1565.5 (40.9) | -0.25% | -0.6% |
| spark-x2.5-1.7b | 7104.9 (9.0) | 7111.2 (9.0) | +0.09% | -1.3% |

With `acf2792` the lead read Llama-3.2-1B at 14.4-14.6 tok/s against
main's 14.9-15.0; the final tree reads 14.6-15.0 (five of six at 14.9-15.0).

Three files read under +1%, which is under the line for a relinked control.
The final tree relinked (an unused 280-NOP function appended to
`core/cli.c`; md5 f1676a24d3dd), palindromic main / final / relinked x 2,
03:45-03:51, 48 -> 65 C, 0x0, medians of four, decode ms:

| file | main | final tree | relinked, same code |
|---|---|---|---|
| minicpm5-1b | 2976.5 | 2983.7 (+0.24%) | 3028.7 (+1.75%) |
| qwen3.5-0.8b | 3607.6 | 3608.2 (+0.02%) | 3656.9 (+1.37%) |
| llama-3.2-1b | 4268.8 | 4295.0 (+0.61%) | 4293.5 (+0.58%) |

The relink alone moves decode by as much as anything above, so the final
tree is **level with main on all six files**. Llama-3.2-1B's -3.9% is gone.

| | prediction | measured | verdict |
|---|---|---|---|
| D1, a per-call cost in the q6_k decode path, multiplied by the claim | 32 KB -4%, shrinking with size | +3.9% at 32 KB, +0.7% at 128 KB, level at 512 KB; all of it in the q6_k matmuls | holds (bias pass not timed alone) |
| D2, atomics / the prefetcher at the claim boundary | not the cause | not needed: q4_k matmuls barely moved under the same claims | - |
| D3, nothing to win on the A76 | readers within 1-2% on every pair | 63-64 ms each on all six pairs | holds; **neon-dp claims 0** |

---

# Tokens per weight pass: what is left in prompt-lookup drafting — 2026-10-01

Board: `pi5-8gb` (Pi 5 8 GB, Cortex-A76, gcc 12.2.0, `performance` governor),
tree at 0596bde built in `~/hill-draft`. Decode is at 93-98% of `tests/membw`,
so the only number left to move is tokens per pass over the weights, and the
one mechanism that moves it is the verify chunk of `core/generate.c`. This
section prices what is left in it. The file that changes, if any does, is
`core/generate.c` (and `backend/kernels.h` only if the right run length turns
out to differ by backend).

What the tree does today, read off the code before measuring anything:

- Key: the last three ids, most recent earlier occurrence (a hash table that
  keeps one position per trigram, so "most recent" is all it can answer);
  **a bigram fallback is already there** (`look_draft`: three first, two when
  three has nothing).
- Source: every id the context holds, prompt and answer alike
  (`look_push` on every sampled token, `pn_gen_history` for earlier turns), so
  drafting from this same answer is not a thing to add.
- Length: `PN_DRAFT_DEFAULT` 3, `PN_DRAFT_MAX` 8. `PN_SMALL_T` 8 only decides
  the kernel for q4_0 / q4_1 / q8_0; **q6_k and q4_k take the prefill panel at
  every T > 1** (`pn_k_gemm_i8`), and the "1.30 at T = 4" in `generate.c` and
  README was measured when MiniCPM5-1B was a q4_1 file. It is q6_k today, so
  that number is unverified on the shipped files.
- JSON mode masks each row and draws; nothing asks the grammar whether the
  next token is forced.

## Hypotheses, written before the measurements

| # | hypothesis |
|---|---|
| D1 | Coverage: on edit / quote / table / JSON-extraction prompts more than half the answer tokens arrive as accepted drafts; on summarise and plain Q&A almost nothing is drafted. The bigram fallback is the one that fires on prose, mostly wrongly, and each wrong chunk of four costs ~0.3 of a step, so prose pays 1-5% for it rather than the "nothing" README states |
| D2 | Cost curve: on q6_k and q4_k (panel at every T) ms(T) is a line a + b·T through T = 16 with b about a tenth of a decode step; on q4_0 it has a step at T = 9 where `gemm_small` hands over to the panel. If b/step is ~0.1 an extra drafted token pays whenever its chance of being accepted, given everything before it was, is above ~0.1-0.15, and on a run that is already verifying that chance is far higher: the fixed K = 3 leaves most of a copy on the table |
| D3 | Streak rule: K grows after a draft that verified whole (3 -> 7 -> 15) and falls back to 3 on a miss. Copy-shaped workloads gain 20-50% over fixed 3; prose is unchanged because a first draft is still 3 |
| D4 | Match length is a better confidence signal than a streak: how far back the context agrees with the text before the match is known before the first verify, so a long match can draft long at once, and a bare bigram match should draft short (1-2) or not at all |
| D5 | Longest match versus most recent: with one slot per n-gram the table answers "most recent"; a candidate whose agreement runs further back is right more often. Expect a small gain on documents with repeated boilerplate (tables, JSON keys), none elsewhere |
| D6 | JSON forced tokens: with a schema-less JSON grammar almost no state allows exactly one token (whitespace is legal nearly everywhere, and strings and numbers are open), so the only forced token is the stop token after the value closes. Worth at most one step per answer |
| D7 | Cost side: `verify` minus `plain` in chunkbench is the T-column lm_head; on a q6_k head through the panel it is no longer the 0.05-0.07 of a step it was. If the chunk's intercept (T -> 1 limit) is far above a decode step, a q6_k / q4_k small-T kernel is the cheap thing left |

Instruments: `tests/chunkbench` extended to T = 16; `tests/draftbench`, which
runs the workload set under `tests/draftwork/` greedy through the same
`pn_gen` the chat loop uses and prints tokens, passes, drafted, accepted and
tok/s per prompt; `tests/draftsim.py`, which replays a dumped token stream
under a drafting policy and prices it with the measured cost curve, so a
policy can be judged on every workload before it is written in C. Every kept
change is then measured for real with draftbench; the simulator only ranks.

## The cost curve first (19:30, 45.5 -> 63.7 C, `throttled=0x0` both ends)

`tests/membw models/minicpm5-1b.pnf`: 13.85 / 13.38 / 12.80 / 12.45 GB/s at
one to four readers. `tests/chunkbench <file> 12` (medians of twelve
forwards at position 256), base tree, `verify` column (every position's
logits, which is what a verify step calls), ms and multiples of that file's
T = 1 decode step:

| T | MiniCPM5-1B (q6_k) | | Llama-3.2-1B (q4_k, q6_k head) | | LFM2.5-1.2B (q4_0) | |
|---|---|---|---|---|---|---|
| 1 | 44.4 | 1.00 | 65.8 | 1.00 | 57.6 | 1.00 |
| 2 | 68.8 | 1.56 | 110.0 | 1.67 | 69.0 | 1.20 |
| 3 | 76.5 | 1.73 | 118.9 | 1.81 | 72.2 | 1.26 |
| 4 | 77.3 | 1.75 | 120.2 | 1.83 | 82.1 | 1.43 |
| 5 | 85.9 | 1.94 | 128.5 | 1.95 | 91.5 | 1.59 |
| 6 | 93.3 | 2.11 | 137.8 | 2.10 | 103.3 | 1.80 |
| 7 | 102.7 | 2.32 | 147.7 | 2.25 | 118.0 | 2.05 |
| 8 | 105.9 | 2.40 | 152.0 | 2.31 | 131.8 | 2.29 |
| 9 | 114.7 | 2.59 | 161.4 | 2.46 | 124.3 | 2.16 |
| 10 | 121.2 | 2.74 | 170.7 | 2.60 | 134.5 | 2.34 |
| 12 | 131.9 | 2.98 | 187.2 | 2.85 | 144.8 | 2.52 |
| 14 | 148.3 | 3.36 | 205.7 | 3.13 | 162.8 | 2.83 |
| 16 | 161.9 | 3.66 | 225.3 | 3.43 | 180.1 | 3.13 |

`plain` (one lm_head column) for the same rows, T = 2 / 4 / 8 / 16:
MiniCPM5 64.4 / 69.9 / 91.0 / 132.7, Llama 100.9 / 108.7 / 131.9 / 187.1,
LFM 66.9 / 78.3 / 124.1 / 162.6.

**D7 is confirmed and it is the largest thing in this section.** The chunk
of four that `generate.c` and README price at 1.30 steps costs **1.75** on
the q6_k file and **1.83** on the q4_k one. The 1.30 was true of the q4_1
MiniCPM5 file and of `gemm_small`; the shipped K-quant files never reach
`gemm_small`. Their curve is the panel's: an intercept of 1.1-1.5 steps that
a single drafted token already pays (T = 2 is 1.56 / 1.67), then ~0.16 of a
step a column. A wrong draft costs 0.75-0.83 of a step, not 0.3, and a fully
accepted K = 3 is worth 4 / 1.75 = 2.3x, not 3.1x.

**D2 holds in shape**: a line through T = 16 on the K-quants; q4_0 has its
step, but the wrong way round from what PN_SMALL_T assumes on this file:
T = 7 and 8 through `gemm_small` (118.0, 131.8) cost more than T = 9 through
the panel (124.3). On 2048-column rows `gemm_small` loses to the panel from
about T = 7.

## K1 (hypothesis, before the edit): a K-quant chunk of a few columns should run the decode dot per column

q6_k and q4_k have no verify-chunk kernel: T = 2 already takes the panel
(q4_k) or the unpack-a-row-then-panel path (q6_k), written for 64-128
columns. `dot_q6k_i8` and `dot_q4k_i8`, the decode kernels, read a packed row
once and are memory bound with compute to spare; a row is 0.8-1.7 KB and is
in L1 after the first column has walked it. So for a narrow chunk, walk each
row once per column with the decode dot: the DRAM read happens once, columns
two to T run out of L1, nothing is unpacked to scratch. Prediction: T = 2
from 1.56 to ~1.2 and T = 4 from 1.75 to ~1.4 on MiniCPM5-1B, with a
crossover back to the panel somewhere in T = 6-10 because the panel's
per-column price (0.16 of a step, verify) is lower than a whole fused dot's.
Arithmetic: each column's result is then exactly the decode kernel's, so a
verified token's logits are the single-token loop's own bits on these two
types, which is stricter than what the panel gives (README's int8 near-tie
caveat would stop applying to K-quant files below the crossover). `kcheck`
covers T = 2 and 8 for both types.

### K1 result (19:35-19:55, 53 -> 66 C, `throttled=0x0`): kept at T <= 3

`kcheck` 0 failures on MiniCPM5-1B, Llama-3.2-1B and LFM2.5-1.2B. First with
the per-column decode dot at every T up to 16, to see the whole curve
(`verify` ms; the panel's column is the table above):

| T | MiniCPM5-1B panel | per-column dot | Llama-3.2-1B panel | per-column dot |
|---|---|---|---|---|
| 2 | 68.8 | **51.8** | 110.0 | **77.0** |
| 3 | 76.5 | **71.5** | 118.9 | **101.9** |
| 4 | 77.3 | 92.1 | 120.2 | 132.3 |
| 5 | 85.9 | 114.8 | 128.5 | 164.1 |
| 8 | 105.9 | 181.5 | 152.0 | 258.9 |
| 16 | 161.9 | 356.7 | 225.3 | 508.2 |

The prediction was right at T = 2 (1.56 -> 1.17 and 1.67 -> 1.19 of a step)
and wrong about how far it carries: the fused dot is not memory bound with
much to spare, a column of it costs 22 ms of arithmetic on four cores against
a 44 ms step, so the line is 1 + 0.5 per column where the panel's is
1.1 + 0.16. The crossover is between 3 and 4, not 6-10. With the hand-over at
3 (`PN_KDOT_T`), the panel above it, and two more files:

| T | MiniCPM5-1B | Llama-3.2-1B | Granite-4.0-1B (q4_k) | Qwen3.5-0.8B (q6_k) | Qwen3.5-2B (q6_k) |
|---|---|---|---|---|---|
| 1 | 44.7 (1.00) | 65.8 (1.00) | 88.7 (1.00) | 55.7 (1.00) | 127.5 (1.00) |
| 2 | 51.9 (1.17) | 77.0 (1.18) | 110.8 (1.25) | 65.8 (1.19) | 147.9 (1.18) |
| 3 | 71.1 (1.60) | 102.4 (1.58) | 137.8 (1.56) | 81.4 (1.47) | 191.9 (1.53) |
| 4 | 79.8 (1.79) | 122.4 (1.88) | 159.0 (1.80) | 82.8 (1.49) | 202.5 (1.62) |
| 8 | 106.4 (2.39) | 155.5 (2.39) | 206.0 (2.33) | 107.5 (1.94) | |
| 16 | 166.2 (3.73) | 230.3 (3.54) | 312.8 (3.54) | 165.2 (2.98) | |

The panel at T = 2 / 3 on the two Qwen files, same window: 0.8B 76.1 / 81.0,
2B 190.9 / 202.1. So T = 2 gains 13-30% on every file and T = 3 gains 5-14%
on four of five and is a tie on Qwen3.5-0.8B (81.4 against 81.0), whose
1024-column rows and 248k-row head leave the least for the layers to save.
**Kept: `PN_KDOT_T` 3.** A chunk of two is now a 0.17-0.25 bet instead of a
0.56-0.67 one, which changes what the drafter should do with weak evidence
(below).

### S1 (the q4_0 hand-over to the panel): `PN_SMALL_T` 8 -> 5

Prompted by the first table: T = 9 through the panel cost less than T = 8
through `gemm_small` on LFM2.5-1.2B. Hypothesis: on the files that ship (q4_0
with q8_0 tensors; no q4_1 file is left) the panel takes over before 8.
`verify` ms, three builds in one window (19:46-19:53, 64-65 C):

| T | 1.2B, `PN_SMALL_T` 8 | 6 | 4 | 350M, 8 | 6 | 4 |
|---|---|---|---|---|---|---|
| 4 | 82.0 | 82.0 | 81.8 | 27.6 | 27.6 | 27.9 |
| 5 | 91.6 | 91.6 | 98.1 | 30.6 | 30.6 | 30.0 |
| 6 | 103.5 | 103.1 | 105.3 | 35.4 | 35.2 | 32.9 |
| 7 | 118.3 | 113.0 | 113.6 | 38.9 | 36.3 | 35.7 |
| 8 | 132.1 | 115.5 | 116.4 | 42.0 | 36.8 | 36.0 |

The panel wins by 4-13% at 7 and 8 on both, by 7% at 6 on the 350M (and
loses 2% there on the 1.2B), and loses 7% at 5 on the 1.2B. **Kept:
`PN_SMALL_T` 5**, the last width where `gemm_small` wins or ties on both.
`kcheck` 0 failures.

### K2 (hypothesis, before the edit): q6_k at 4 <= T <= 8, unpack one row and run the columns against it

The q6_k chunk path packs four rows into a transposed panel before any
column runs. `unpack_q6k_row` + `dot_q6k_unpacked` already exist for the
leftover rows: one row unpacked to int8 in L1, each column a plain SDOT walk
over it. That is `gemm_small`'s idea with L1 standing in for the registers.
If the panel's 1.1-step intercept is mostly the four-row pack and transpose,
this should bring T = 4 from 1.79 towards 1.4-1.5; if the per-column walk is
as dear as the fused dot's (0.5 a column) it loses like K1 did past 3.

### K2 result (20:05, 52.7 -> 66.4 C, `throttled=0x0`): rejected

`kcheck` 0 failures. `verify` ms with the unpacked-row path at every
3 < T <= 16, against the panel:

| T | MiniCPM5-1B panel | unpacked row | Qwen3.5-0.8B panel | unpacked row |
|---|---|---|---|---|
| 4 | 79.8 | 79.1 | 82.8 | 88.1 |
| 5 | 87.2 | 89.6 | 90.3 | 100.0 |
| 6 | 94.3 | 99.8 | 96.9 | 112.3 |
| 8 | 106.4 | 117.8 | 107.5 | 138.3 |
| 16 | 166.2 | 196.2 | 165.2 | 246.9 |

A tie at T = 4 on one file (0.9%, inside the 2% the same cell moved between
two runs of the base build) and a loss everywhere else. The panel's
intercept is not its pack: one row unpacked and four columns of plain SDOT
walks cost what four rows packed and four panel columns do. Reverted. What
would beat both at T = 4-8 is `gemm_small`'s shape for a K-quant row, the
unpacked weights held in registers across the columns; q6_k's unpack already
uses most of the register file (K1's fused dot is 125 vector ops a
super-block) and that kernel was not written here. The simulator below
prices it: a q4_0-shaped curve on the K-quant files (T = 4 at 1.42, 8 at
2.0) would be worth +3 to +4% on the workload set.

## The workload set

`tests/draftwork/`, eight single-turn prompts: `edit` (change one function
of two and print both), `quote` (answer from a pasted notice with quotes),
`table` (seven log lines into a markdown table), `extract.json` (five people
into JSON, JSON mode), `summary` (three sentences from 230 words), `qa`
(one paragraph, nothing to copy), `code` (write a class from a description),
`reason.think` (a word problem, reasoning on where the template has a
block). `tests/draftbench` runs them through `pn_gen` greedy, repeat penalty
as the command line would set it, 192 tokens at most, and prints tokens,
forward passes, verify chunks, drafted, accepted, decode ms (median of `-r`
runs after one discarded) and tok/s. `--dump DIR` writes each answer's ids.

`tests/draftsim.py` replays those ids under a policy and charges each
forward the chunkbench `verify` cost of its length. Against the board on
MiniCPM5-1B (below): fixed three, simulated 1.22x over `--draft 0`, measured
1.19x; the kept rule, simulated 1.31x, measured 1.28x; `edit` alone 1.58x /
1.54x and 1.85x / 1.85x. It ranks policies; every kept number below is from
the board.

Forty streams (MiniCPM5-1B, Llama-3.2-1B, Granite-4.0-1B, LFM2.5-1.2B,
Qwen3.5-2B, dumped on the desktop's avx2 build; the ids differ from the
board's in places, as any two int8 backends' do). For every step that has a
match, how many ids agree going back from it (L) and how many tokens of the
continuation the model then really produced:

| L | events | >= 1 | >= 2 | >= 3 | >= 4 | >= 8 | >= 16 |
|---|---|---|---|---|---|---|---|
| 2 (bigram only) | 760 | 0.49 | 0.24 | 0.15 | 0.11 | 0.07 | 0.03 |
| 3 | 110 | 0.47 | 0.25 | 0.19 | 0.13 | 0.05 | 0.01 |
| 4-7 | 411 | 0.65 | 0.51 | 0.35 | 0.30 | 0.16 | 0.09 |
| 8-15 | 189 | 0.86 | 0.76 | 0.64 | 0.57 | 0.42 | 0.30 |
| 16+ | 261 | 0.95 | 0.93 | 0.87 | 0.85 | 0.73 | 0.52 |

**D4 holds.** A bare bigram or trigram match is a coin toss for one token
and little after it, so today's three tokens on that evidence spend 0.75 of
a step to win 0.88 of a token on average; sixteen ids of agreement is a copy
in progress and three tokens leave most of it on the table.

Policies, speed-up over `--draft 0` summed over each model's eight streams,
Pi 5 cost curves as measured above (K-quants with `PN_KDOT_T` 3, q4_0 with
`PN_SMALL_T` 5; past 16 extrapolated on the 12-16 slope); `(snap)` replays
the held run a conv or delta-state architecture re-feeds after a reject:

| policy | MiniCPM5-1B | Llama-3.2-1B | Granite-4.0-1B | LFM2.5-1.2B (snap) | Qwen3.5-2B (snap) |
|---|---|---|---|---|---|
| three, trigram else bigram (0596bde) | 1.222 | 1.079 | 1.125 | 1.141 | 1.049 |
| three, trigram only | 1.208 | 1.084 | 1.125 | 1.120 | 1.082 |
| seven, always | 1.174 | 1.049 | 1.102 | 1.060 | 0.980 |
| **chunk = L rounded down to a power of two (K = 1 / 3 / 7 / 15)** | **1.312** | **1.173** | **1.235** | **1.165** | **1.158** |
| the same, trigram only | 1.274 | 1.124 | 1.194 | 1.137 | 1.161 |
| the same, capped at 7 | 1.300 | 1.170 | 1.227 | 1.163 | 1.151 |
| the same, on to 31 at L >= 32 | 1.312 | 1.175 | 1.236 | 1.162 | 1.163 |
| the same, longest of the last 4 occurrences | 1.331 | 1.164 | 1.235 | 1.170 | 1.165 |
| the same, longest of the last 16 | 1.314 | 1.170 | 1.235 | 1.170 | 1.165 |
| K = L - 1 | 1.295 | 1.168 | 1.231 | 1.165 | 1.140 |
| best of a 5-threshold grid search | 1.316 | 1.178 | 1.232 | 1.166 | 1.162 |

- **D3 is subsumed by D4.** A streak rule needs no state of its own: a
  draft that verified whole *is* that many more ids of agreement at the next
  step, so the match length doubles the chunk by itself (2, 4, 8, 16).
- **The power-of-two rule is within 0.5% of the best table a grid search
  finds** on every class, and it has no constants to tune beyond the cap.
- **The bigram fallback earns its place now and did not before**: with a
  one-token probe at 0.17-0.25 of a step it adds 3-5% on the rewindable
  files and is neutral on the snapshot ones; at three tokens a time it was
  -0.5 to +2%.
- **D5 rejected**: the longest of several earlier occurrences against the
  most recent is +1.5% on one model, -0.8% on another and nothing on three.
  It would need a chain through the table for that.
- **Past 15 is not worth its memory**: a 32-token chunk adds nothing on this
  set (a 192-token answer rarely holds a 32-token run after the ramp), and
  `all` would be 32 rows of a megabyte on a 248k vocabulary.
- An oracle that drafts exactly the tokens that will be accepted, from the
  same candidates, reaches 1.48 / 1.28 / 1.37 on the first three columns:
  that is the ceiling for any length rule on this key, and the kept rule is
  two thirds of the way from `--draft 0` to it.
- The snapshot architectures get less (1.16) because a reject restores the
  head of the chunk and re-feeds what it held. If lfm2 and qwen35 could
  rewind by position the same rule would read 1.201 and 1.255.

### D6 (JSON mode): confirmed, nothing to build

A probe in `draw()` (not kept) counted the tokens the mask leaves on
`extract.json`: MiniCPM5-1B 157 draws, Qwen3.5-0.8B 184, LFM2.5-1.2B 186,
**none with exactly one token allowed**. The smallest set before the value
closes is 157 tokens (a structural position: the closers, the comma and
every token that is whitespace or starts with one); after it closes there
are two, the model's two stop tokens. A schema-less JSON grammar forces
nothing, so there is no forced run to ride in a chunk; treating the stop
tokens as one would save one step an answer. A forced token would in any
case be the same mechanism as a draft (propose it, let the masked draw at
its position confirm it), which is where it should go if a schema-constrained
mode ever exists. The drafter already works under the mask: `extract.json`
is 47 of 79 accepted on MiniCPM5-1B below.

## The rule on the board (20:16-22:19, 53.8 -> 65.3 C, `throttled=0x0` at every stamp)

Three trees built side by side on `pi5-8gb`: `~/hill-draft-base` (0596bde
plus `tests/draftbench` and its counter), `~/hill-draft-kern` (base plus
this section's `kernels.c`), `~/hill-draft` (kernels plus the rule in
`core/generate.c`: chunk = match length rounded down to a power of two,
`PN_DRAFT_MAX` 15). `tests/draftbench MODEL -r 5`, one discarded run then
five, medians; the largest spread of any cell was 1.9% and most are under
1%. Decode tok/s:

**MiniCPM5-1B (q6_k, llama arch)**

| prompt | `-k 0` | base, three always | accepted/drafted in chunks | kernels only | rule | accepted/drafted in chunks |
|---|---|---|---|---|---|---|
| code | 22.34 | 22.44 | 22/84 in 28 | 22.46 | 23.77 | 15/40 in 28 |
| edit | 22.09 | 34.09 | 95/120 in 40 | 34.11 | **40.90** | 111/156 in 24 |
| extract.json | 22.16 | 25.04 | 47/111 in 37 | 25.10 | 27.56 | 47/79 in 37 |
| qa | 22.44 | 21.95 | 2/15 in 5 | 21.85 | 22.43 | 1/7 in 5 |
| quote | 22.07 | 27.53 | 70/119 in 40 | 27.58 | 30.19 | 69/107 in 39 |
| reason.think | 22.42 | 30.69 | 75/89 in 30 | 30.71 | 32.30 | 76/99 in 17 |
| summary | 21.74 | 22.02 | 11/39 in 13 | 22.10 | 23.47 | 9/23 in 15 |
| table | 22.01 | 23.84 | 47/141 in 47 | 23.90 | 23.83 | 30/94 in 60 |
| **all** | **22.18** | **26.38** | | 26.41 | **28.38** | |

**Llama-3.2-1B (q4_k, q6_k head)**

| prompt | `-k 0` | base | accepted/drafted in chunks | kernels only | rule | accepted/drafted in chunks |
|---|---|---|---|---|---|---|
| code | 15.19 | 15.52 | 27/81 in 27 | 15.52 | 16.33 | 22/48 in 32 |
| edit | 15.07 | 20.88 | 92/129 in 43 | 21.06 | **26.26** | 108/151 in 27 |
| extract.json | 15.10 | 16.16 | 51/132 in 44 | 16.27 | 18.30 | 50/89 in 45 |
| qa | 15.16 | **14.86** | 5/39 in 13 | 14.78 | 15.48 | 5/13 in 11 |
| quote | 14.87 | 16.53 | 24/54 in 18 | 16.61 | 18.33 | 23/39 in 19 |
| reason.think | 15.33 | 15.62 | 33/96 in 32 | 15.64 | 15.64 | 14/45 in 31 |
| summary | 14.93 | **13.92** | 13/69 in 23 | 13.95 | 16.03 | 12/28 in 24 |
| table | 15.08 | 17.84 | 74/143 in 49 | 15.75 | 19.45 | 72/135 in 47 |
| **all** | **15.12** | **16.35** | | 16.09 | **17.87** | |

**LFM2.5-1.2B (q4_0, lfm2: restores a snapshot on a reject)**

| prompt | `-k 0` | base | accepted/drafted in chunks | kernels only | rule | accepted/drafted in chunks |
|---|---|---|---|---|---|---|
| code | 17.58 | 18.86 | 31/100 in 35 | 18.82 | 18.77 | 27/59 in 39 |
| edit | 17.41 | 33.80 | 100/127 in 45 | 33.64 | **38.97** | 120/155 in 25 |
| extract.json | 17.51 | 21.86 | 58/114 in 45 | 19.64 | 22.30 | 59/84 in 41 |
| qa | 17.29 | 17.47 | 4/20 in 7 | 17.33 | 17.44 | 3/10 in 8 |
| quote | 17.24 | 24.83 | 53/82 in 28 | 24.78 | 22.95 | 50/83 in 29 |
| reason.think | 17.44 | 18.27 | 23/85 in 29 | 18.27 | 17.83 | 17/55 in 35 |
| summary | 17.10 | 17.78 | 5/15 in 5 | 17.68 | 17.74 | 4/8 in 6 |
| table | 17.28 | **16.63** | 14/104 in 42 | 16.57 | 17.10 | 13/50 in 46 |
| **all** | **17.39** | **20.43** | | 20.04 | **20.55** | |

**Qwen3.5-0.8B (q6_k, qwen35: restores a snapshot on a reject)**

| prompt | `-k 0` | base | accepted/drafted in chunks | kernels only | rule | accepted/drafted in chunks |
|---|---|---|---|---|---|---|
| code | 17.23 | 20.20 | 55/118 in 41 | 20.42 | 21.28 | 54/98 in 44 |
| edit | 17.07 | 30.72 | 103/139 in 51 | 31.10 | **48.20** | 134/149 in 22 |
| extract.json | 17.06 | 20.83 | 63/131 in 46 | 21.03 | 21.97 | 65/114 in 52 |
| qa | 17.08 | **16.53** | 7/51 in 18 | 16.20 | 17.16 | 2/12 in 10 |
| quote | 17.04 | 21.28 | 50/99 in 35 | 21.48 | 23.95 | 61/81 in 33 |
| reason.think | 17.23 | 20.06 | 53/116 in 44 | 20.14 | 20.05 | 47/94 in 54 |
| summary | 17.07 | 18.94 | 47/127 in 44 | 19.13 | 19.06 | 40/107 in 52 |
| table | 17.07 | **16.38** | 34/160 in 68 | 16.49 | 17.51 | 33/95 in 75 |
| **all** | **17.11** | **20.13** | | 20.26 | **21.75** | |

Reading it:

- **D1 confirmed.** The mechanism fires on every prompt, not only the copy
  ones: even `qa` drafts 15-51 tokens. Where the answer copies (`edit`,
  `quote`, `reason.think` on MiniCPM5, whose reasoning restates the
  question) base is 1.2-1.8x; where it does not, base **loses**: Llama
  `summary` -6.8% and `qa` -2.0%, Qwen `qa` -3.2% and `table` -4.0%, LFM
  `table` -3.8%. README's "nothing is proposed and nothing is paid for" is
  true of `Explain DNS` and not of prose in general.
- **The rule is +7.6% / +9.3% / +8.0% over base on the three K-quant files
  and +0.6% on LFM2.5-1.2B**, which is inside that file's noise taken as a
  whole (its cells move both ways: `edit` +15%, `quote` -7.6%). With it no
  cell on any of the four files is below `-k 0` by more than the spread
  (the lowest are MiniCPM5 `qa` 22.43 against 22.44 and LFM `table` 17.10
  against 17.28, -1.0%).
- **The kernels alone change nothing at three-always** (26.41 against 26.38,
  20.26 against 20.13), as they should: a draft of three is a chunk of four,
  which is the panel either way. They pay through the rule, whose probes are
  chunks of two. The two cells that moved in that column (Llama `table`, LFM
  `extract.json`) are a different answer, not a different speed: the hash
  column changed, see below.
- **A cell is not always the same text.** The hash of the generated ids
  differs between `-k 0`, base and the rule on some prompts (MiniCPM5: `qa`,
  `quote`, `reason`, `table`), which is README's int8 caveat at work: a
  verify chunk through the panel is not the decode kernel's float order, an
  activation that rounds the other way moves a logit by more than an ulp,
  and a greedy near-tie then takes the other branch. So the `all` row is the
  fair comparison and a single cell can be a different answer of a different
  length. With the rule fewer answers move than with base (Llama: 6 of 8
  hashes equal `-k 0`'s against 4 of 8), because a chunk of two or three now
  *is* the decode kernel.
- The simulator had MiniCPM5 at 1.31x and Llama at 1.17x over `-k 0`; the
  board says 1.28x and 1.18x. For LFM it said 1.165 against base's 1.141 and
  the board says 1.182 against 1.175: it is good to about 2%, which is
  enough to rank a family of rules and not enough to split the top few.

## The final build: curves, ceiling, cap, identity (2026-10-01 22:18-23:11, 57.1 -> 66.4 C, `throttled=0x0`)

`tests/membw`: 13.84 / 13.30 / 12.92 / 12.37 GB/s. `tests/chunkbench <file>
12` on `~/hill-draft` (`PN_KDOT_T` 3, `PN_SMALL_T` 5), `verify` ms and
multiples of the file's own decode step:

| T | MiniCPM5-1B q6_k | Llama-3.2-1B q4_k | Qwen3.5-0.8B q6_k | LFM2.5-1.2B q4_0 | LFM2.5-350M q4_0 |
|---|---|---|---|---|---|
| 1 | 44.9 | 65.4 | 58.5 | 57.0 | 19.1 |
| 2 | 52.5 (1.18) | 76.7 (1.16) | 68.3 (1.20) | 68.8 (1.20) | 22.8 (1.20) |
| 3 | 71.5 (1.60) | 102.1 (1.55) | 83.4 (1.46) | 71.5 (1.25) | 24.2 (1.27) |
| 4 | 81.3 (1.82) | 126.1 (1.91) | 85.7 (1.50) | 81.4 (1.42) | 27.2 (1.44) |
| 5 | 88.1 (1.97) | 136.4 (2.07) | 92.5 (1.62) | 91.3 (1.59) | 30.4 (1.60) |
| 6 | 96.2 (2.16) | 145.1 (2.20) | 99.6 (1.75) | 105.7 (1.84) | 33.1 (1.74) |
| 8 | 108.3 (2.43) | 159.9 (2.42) | 111.6 (1.96) | 117.2 (2.04) | 36.3 (1.92) |
| 12 | 136.6 (3.06) | 195.2 (2.96) | 139.5 (2.44) | 146.1 (2.55) | 46.6 (2.46) |
| 16 | 168.4 (3.77) | 232.6 (3.52) | 171.9 (3.01) | 178.8 (3.12) | 55.6 (2.94) |

**The "1.30 for a chunk of four" in README and `core/generate.c` is
replaced by this table's row**: 1.82 (q6_k) and 1.91 (q4_k) on the llama
files, 1.50 on Qwen3.5-0.8B, 1.42-1.44 on q4_0. The window-to-window spread
of the T = 4 cell on the K-quants is about 3% (77.3 / 79.8 / 81.3 on
MiniCPM5-1B in three windows of this section).

**The ceiling** (`pinfer bench --no-warm`, the `lookup` line, six runs, the
decode line beside it for scale; base is 0596bde):

| file | decode | lookup, base | accepted | lookup, rule | accepted | |
|---|---|---|---|---|---|---|
| MiniCPM5-1B | 21.8 | 40.3 (40.2-40.6) | 88/106 | **62.8** (62.7-63.1) | 109/128 | +56% |
| Llama-3.2-1B | 15.1 | 27.0 (26.9-27.4) | 91/107 | **57.3** (56.9-57.9) | 116/120 | +112% |
| Qwen3.5-0.8B | 17.1 | 39.0 (38.6-39.8) | 90/103 | **84.2** (82.8-85.1) | 118/119 | +116% |
| LFM2.5-1.2B | 17.4 | 34.2 (33.9-34.2) | 81/103 | **50.8** (50.7-50.9) | 105/131 | +49% |
| LFM2.5-350M | 51.9 | 116.9 (116.1-117.4) | 89/101 | **261** (259-262) | 119/119 | +123% |

A copy is now worth 2.9x to 5.0x a decode step where it was 1.8x to 2.6x.

**The cap** (`-k`, the rule in force below it, eight prompts, three runs):
MiniCPM5-1B 27.38 / 28.08 / 28.29 tok/s at 3 / 7 / 15; LFM2.5-1.2B 20.14 /
20.52 / 20.66. Each doubling is worth less than the one before on a
192-token answer (+2.6%, +0.7%), and on the ceiling line it is most of the
gain. 15 stays; 31 was priced by the simulator at +0.0 to +0.2%.

**A chunk of two or three is the decode kernel, bit for bit, on the K-quant
files.** `tests/draftbench -k 0` against `-k 1` and `-k 2` (chunks of at most
two and three): the id hash of all eight answers is identical on MiniCPM5-1B,
Llama-3.2-1B and Qwen3.5-0.8B, 24 of 24 at each, with 29-106 tokens drafted
per answer. Base at `-k 3` moved 4 of 8 on both llama files. So README's
int8 caveat now needs a chunk of four or more on these files.

## Exactness in fp32 (2026-10-02 02:05, 47.2 -> 58.7 C, `throttled=0x0`)

Two f32 conversions made for this check (`pinfer-tools convert --type f32`
of SmolLM2-135M-Instruct, llama arch, and LFM2.5-230M, lfm2, the snapshot
path; in `~/hill-draft-f32` on the board, not in `models/`). The eight
prompts with drafting off and at the default, (prompt, tokens out, id hash)
compared:

| file | greedy | `--temp 0.7 --seed 7` | `--temp 0.7 --seed 11` | drafted / accepted (greedy) |
|---|---|---|---|---|
| SmolLM2-135M f32 | identical | identical | identical | 494 / 253 in 246 chunks |
| LFM2.5-230M f32 | identical | identical | identical | 450 / 249 in 217 chunks |

The same six comparisons on the desktop's avx2 build: identical.
`make check` on the host (ref backend): exit 0; `kcheck` 0 failures on the
board for MiniCPM5-1B, Llama-3.2-1B and LFM2.5-1.2B.

## Verdicts

| # | | verdict |
|---|---|---|
| D1 | coverage; prose pays for wrong drafts | **confirmed**: three-always loses 2-7% on five prose / table cells |
| D2 | the curve is a line on the K-quants, a step on q4_0 | **confirmed**, and the q4_0 step was on the wrong side: `PN_SMALL_T` 8 -> 5 kept |
| D3 | a streak rule | **subsumed** by D4: the match length is the streak |
| D4 | draft length from match length | **kept**: chunk = agreement rounded down to a power of two, cap 15 |
| D5 | longest match over most recent | **rejected**, -0.8 to +1.5% |
| D6 | JSON forced tokens | **nothing to build**: 0 forced of 157-186 draws |
| D7 | the 1.30 is stale | **confirmed**: 1.75-1.83 at 0596bde on the K-quants |
| K1 | decode dot per column on a narrow K-quant chunk | **kept at T <= 3**: T = 2 from 1.56-1.67 to 1.16-1.20 |
| K2 | unpack one q6_k row, columns against it | **rejected**: a tie at 4, slower above |
| S1 | `gemm_small` hands to the panel too late on q4_0 | **kept**: T = 7, 8 gain 4-13% |

What is left, priced and not built:

- A register-held small-T kernel for q6_k / q4_k rows (T = 4-8): +3 to +4%
  on the workload set by the simulator if it reaches q4_0's curve.
- Rewinding by position on the architectures that restore a snapshot: the
  simulator reads lfm2 at 1.165 -> 1.201 and qwen35 at 1.158 -> 1.255 with
  it. lfm2's conv carry could be rebuilt from a chunk's inputs; qwen35's
  delta state is 18.9 MB a position and would have to be replayed.
- `examples/intent/README.md` quotes 73.3% against 71.7% at `--draft 0`,
  measured with three-always; not re-run here.

---

# A rejected draft on a window-ring model is a position rewind — 2026-10-02

Board, tree and protocol as the section above (`pi5-8gb`, `~/hill-draft` at
98f2279). The file that changes is `core/forward.c`.

## W1 (hypothesis, before the edit)

Spark's layers are all attention, some with a sliding window. `pn_ctx_rewind`
refuses any model with a window layer, so the drafter treats Spark like lfm2:
a reject restores the light snapshot taken at the head of the chunk and the
tokens that did verify are fed again. But a light snapshot of Spark holds
nothing except `pos`: a ring carries `c->chunk` slots more than its window,
which is why a light restore is good for a chunk's distance, and the same
argument covers a rewind to *any* position that close, not only to where a
snapshot was taken. The distance has to be measured from the furthest
position the context has reached, not from `pos`, because two rewinds of 40
clobber what one rewind of 80 does. With that tracked, `pn_ctx_rewind` can
say yes within the slack, the drafter's reject on Spark becomes a `pos` move,
and the held run stays one token. The simulator on Spark-X2.5-1.7B's eight
streams, q6_k costs: 1.271x with the snapshot path, 1.367x with a rewind
(+7.5%). `tests/snapcheck` gets the case: rewind by position into the middle
of a fed run after diverging a whole chunk, bits identical, and one position
further refused.

## W1 result (02:35-03:30, 56.5 -> 65.9 C, `throttled=0x0` at every stamp): kept

`kcheck` 0 failures; `tests/snapcheck` on the board (neon-dp) and the desktop
(avx2): the new case passes on both Spark files and MiniCPM5-1B, bits
identical after a rewind into a fed run that had diverged a whole chunk,
and lfm2 / qwen35 report "snapshot only" as they should. `make check` on the
host: exit 0.

Spark-X2.5-1.7B (q6_k), `tests/draftbench -r 5`, decode tok/s; `-k 0` from
the same window, 02:23 (8.64 over all eight, every cell 8.55-8.72):

| prompt | `-k 0` | 98f2279, snapshot on reject | rewind by position | same answer? |
|---|---|---|---|---|
| code | 8.71 | 9.09 | 9.31 | no (int8 near-tie) |
| edit | 8.64 | 21.59 | **25.20** (+16.7%) | yes |
| extract.json | 8.62 | 9.22 | 11.56 | no: 109 -> 192 tokens |
| qa | 8.56 | 9.15 | 9.49 (+3.7%) | yes |
| quote | 8.55 | 11.87 | 12.55 (+5.7%) | yes |
| reason.think | 8.72 | 12.98 | 13.42 (+3.4%) | yes |
| summary | 8.55 | 8.44 | 8.68 (+2.8%) | yes |
| table | 8.59 | **7.99** | 8.90 (+11.4%) | yes |
| **all** | **8.64** | **10.71** | **11.58** | |

On the six prompts whose answer is the same ids in both builds every one is
faster, +2.8% to +16.7%, and the two that were below `-k 0` with the
snapshot path (`summary` -1.3%, `table` -7.0%: every partial reject re-fed
its verified tokens) are above it now. The `all` row is +8.1%, close to the
simulator's +7.5%. `-k 1` (probes only), same ids in all eight: 9.59 ->
9.94, +3.6%. The copy ceiling does not move (`pinfer bench` lookup 42.4
against 42.4, 119 of 119 accepted: with no reject there is nothing to
rewind). Control: MiniCPM5-1B, which never took the snapshot path, 28.18
against 28.29 in the 98f2279 window, -0.4%, inside its spread. fp32
exactness on the rewind build: the six comparisons above, identical.

The same change makes the server's and the chat loop's prefix reuse
(`pn_ctx_rewind` in `core/serve.c` and `core/cli.c`) a position move on a
Spark file when the shared prefix is within a chunk of where the context
has been; further back they fall to the snapshot or the reset as before.
Not measured separately.

---

# The draft rule on gcc 14.2 — 2026-10-02

Board `syl-demo` (Pi 5 4 GB, gcc 14.2.0, a desktop session running, the
governor `ondemand`, recorded at every stamp with the current clock and the
load). Trees: `~/hd-main` (0596bde plus `tests/draftbench` and its
counter), `~/hd-branch` (3ff431d), `~/hd-kdot16` (3ff431d with `PN_KDOT_T`
16, to see the whole per-column curve).

G1 (before measuring): the `PN_KDOT_T` crossover rests on the fused q6_k
decode dot, and gcc 14 compiles that loop differently (the MOVI note on
`pn_sdot_z`: 72.55 against gcc 12's 68.95 cycles a super-block before the
seeds, 62.4 with them, and this board's build has them). If gcc 14's
per-column dot is dearer, the crossover moves down towards 2; if it is as
cheap as gcc 12's, it stays between 3 and 4 and the constant stands.

## G1 result (04:20-05:54): the crossover does not move, nothing to gate

Every stamp `throttled=0x0`, 46.6 -> 70.3 C (65-70 C through the benches),
governor `ondemand` with the current clock 2.0-2.4 GHz at the stamps, load
about 4 (the benches themselves; the desktop session idle). `kcheck` 0
failures on all three trees for MiniCPM5-1B, Llama-3.2-1B and
Spark-X2.5-1.7B; `snapcheck` 0 failures on both trees, the branch's
position-rewind case passing on Spark and MiniCPM5-1B. (`tests/membw` was
not built in `hd-main`, so there is no ceiling row for this window.)

`tests/chunkbench <file> 12`, `verify` ms. "Panel" is 0596bde, "per column"
is `hd-kdot16`, and gcc 12.2 on pi5-8gb (2026-10-01) is beside them:

| T | MiniCPM5-1B panel | per column | gcc 12: panel / per column | Llama-3.2-1B panel | per column | gcc 12: panel / per column |
|---|---|---|---|---|---|---|
| 1 | 45.5 | 45.4 | 44.4 / 44.4 | 65.7 | 66.1 | 65.8 / 65.8 |
| 2 | 69.8 | **53.4** | 68.8 / 51.8 | 108.7 | **76.3** | 110.0 / 77.0 |
| 3 | 77.5 | **70.0** | 76.5 / 71.5 | 117.0 | **99.1** | 118.9 / 101.9 |
| 4 | **80.3** | 90.6 | 77.3 / 92.1 | **120.7** | 127.8 | 120.2 / 132.3 |
| 5 | **87.1** | 112.4 | 85.9 / 114.8 | **128.5** | 157.9 | 128.5 / 164.1 |
| 8 | **106.4** | 176.6 | 105.9 / 181.5 | **151.6** | 249.5 | 152.0 / 258.9 |

Per column wins by 23-30% at T = 2 and 10-15% at T = 3, and loses by 6-13%
at T = 4, on both compilers; gcc 14's per-column dot is if anything 1-3%
cheaper than gcc 12's (the MOVI seeds). **`PN_KDOT_T` 3 stands on gcc 14.2;
no compiler gate.** The branch build (`hd-branch`) reads 53.5 / 71.4 / 79.3
at T = 2 / 3 / 4, the per-column numbers below 4 and the panel's at 4.

`tests/draftbench -r 5`, one discarded run, medians, decode tok/s; spread
under 1% in all but four cells (largest 2.5%):

**MiniCPM5-1B**

| prompt | main (three always) | branch | branch `-k 0` |
|---|---|---|---|
| code | 22.37 | 23.50 | 22.03 |
| edit | 34.33 | **40.49** | 21.75 |
| extract.json | 25.17 | 27.18 | 21.85 |
| qa | 21.75 | 22.11 | 22.07 |
| quote | 27.59 | 29.77 | 21.86 |
| reason.think | 30.75 | 31.92 | 22.25 |
| summary | 22.10 | 23.16 | 21.61 |
| table | 24.11 | 23.39 | 21.72 |
| **all** | **26.45** | **28.00** (+5.9%) | **21.91** |

**Llama-3.2-1B**

| prompt | main | branch | branch `-k 0` |
|---|---|---|---|
| code | 15.63 | 16.39 | 15.32 |
| edit | 21.44 | **26.58** | 15.22 |
| extract.json | 16.57 | 18.49 | 15.02 |
| qa | 15.11 | 15.65 | 15.32 |
| quote | 18.75 | 23.59 | 14.93 |
| reason.think | 15.44 | 16.93 | 15.24 |
| summary | **14.12** | 16.16 | 14.97 |
| table | 17.69 | 17.95 | 15.07 |
| **all** | **16.66** | **18.39** (+10.4%) | **15.16** |

**Spark-X2.5-1.7B**

| prompt | main | branch | branch `-k 0` |
|---|---|---|---|
| code | 8.81 | 10.16 | 9.18 |
| edit | 16.36 | **27.54** | 9.12 |
| extract.json | 10.58 | 13.03 | 9.11 |
| qa | 9.60 | 10.29 | 9.06 |
| quote | 12.40 | 13.79 | 9.02 |
| reason.think | 12.25 | 14.58 | 9.21 |
| summary | **8.29** | 9.34 | 9.03 |
| table | **7.74** | 9.98 | 9.06 |
| **all** | **10.41** | **12.75** (+22.5%) | **9.12** |

On gcc 14 the branch is +5.9% / +10.4% / +22.5% over main, where gcc 12 on
pi5-8gb measured +7.6% / +9.3% and (Spark, both commits) +8.1% over 98f2279
plus 98f2279 over main, which this window measures in one step. Main is
below `--draft 0` on Llama `summary` (-5.7%), Spark `summary` (-8.2%) and
Spark `table` (-14.6%); no branch cell is below `--draft 0`. Several
answers are different ids between builds (the hash column, README's int8
caveat), so the `all` rows are the comparison and some answers differ in
length (Llama: 1291 tokens on main, 1335 on the branch, 1309 at `-k 0`).
This board's `--draft 0` on Spark reads 9.12 against pi5-8gb's 8.64; the
boards differ, and nothing above is compared across them except the
chunkbench crossover, which is a ratio within one window.

# 2026-10-01: a two-stage output head (fewer bytes, not a faster kernel)

Board `pi5c` (Pi 5 4 GB, gcc 12.2, NVMe, kernel 6.12.25+rpt-rpi-2712), tree
`0596bde`. Decode already runs at 93-98% of the two-reader `membw` ceiling
(README, "What to expect"), so no kernel edit has anything left to win; the
only lever is the bytes a token reads. Every decode token reads the whole
output head, `vocab x hidden`, to produce logits of which the sampler uses a
few dozen.

## What the head is, per file (measured from the tensor tables)

`read/token` is every tensor but an untied embedding, which is what
`pinfer-tools bytebudget` counts; `head` is `lm_head`, or the embedding where
the file ties them.

| file | MB | head | type | head MB | read/token MB | head share |
|---|---|---|---|---|---|---|
| smollm2-135m | 146 | 49152x576 tied | q8_0 | 30.7 | 145.3 | 21.1% |
| lfm2.5-230m | 164 | 65536x1024 tied | q8_0 | 71.3 | 162.9 | 43.8% |
| lfm2.5-350m | 235 | 65536x1024 tied | q8_0 | 71.3 | 233.2 | 30.6% |
| granite-4.0-350m | 292 | 100352x1024 tied | q6_k | 84.3 | 289.2 | 29.1% |
| smollm2-360m | 387 | 49152x960 tied | q8_0 | 50.3 | 385.8 | 13.0% |
| qwen3.5-0.8b | 627 | 248320x1024 tied | q6_k | 208.6 | 620.7 | 33.6% |
| k2-horizon-0.9b | 665 | 64256x1536 | q6_k | 81.0 | 608.0 | 13.3% |
| minicpm5-1b | 686 | 130560x1536 | q6_k | 164.5 | 570.1 | 28.9% |
| lfm2.5-1.2b | 727 | 65536x2048 tied | q8_0 | 142.6 | 725.9 | 19.6% |
| llama-3.2-1b | 841 | 128256x2048 tied | q6_k | 215.5 | 836.6 | 25.8% |
| granite-4.0-1b | 1071 | 100352x2048 tied | q6_k | 168.6 | 1068.7 | 15.8% |
| smollm2-1.7b | 1120 | 49152x2048 tied | q6_k | 82.6 | 1118.7 | 7.4% |
| spark-x2.5-1.7b | 1406 | 131072x2048 tied | q6_k | 220.2 | 1402.6 | 15.7% |
| qwen3.5-2b | 1555 | 248320x2048 tied | q6_k | 417.2 | 1549.2 | 26.9% |
| minicpm5-2b | 1559 | 130560x2048 | q6_k | 219.3 | 1405.8 | 15.6% |
| lfm2.5-2.6b | 1654 | 128000x2048 tied | q8_0 | 278.5 | 1649.1 | 16.9% |

(The files over 1.7 GB: 9.5-19.0% on the 2-4 GB ones, 6.2-16.1% on the 8-9B.)
Ten of the twelve generative files under 1.1 GB read 15-44% of their token in
the head. That is the prize: an exact head costs a third of a Qwen3.5-0.8B
token and a quarter of a Llama-3.2-1B one.

## Hypotheses, written before measuring

- **H1 (sign sketch).** One bit per head weight (its sign), built at load and
  held in RAM (`hidden/8` bytes a row, 4.9% of a q6_k head), scored against
  the final hidden state, ranks the vocabulary well enough that the exact
  top-40 lies inside the top N by sketch score at 99.9% of positions for an N
  of a few percent of the vocabulary. Expectation from the Gaussian case: the
  sign score correlates 0.80 (sqrt(2/pi)) with the true logit, so a token 6
  sigma out is safe and one 3 sigma out is not; the top-1 should pass easily
  and the 40th may not.
- **H2 (low-rank sketch).** `r` int8 numbers a row, the head projected on `r`
  directions (principal directions of the head rows, or of the hidden states,
  or random), does better than H1 at the same bytes.
- **H3 (the saving).** For the better of the two, sketch bytes + N exact rows
  is under half the head, which is over 10% of the decode read on the files
  under 1 GB.
- The gate is not recall of rank 40 alone. What a sampler loses is the
  probability mass of the tokens left out, so the table also carries the mass
  of the exact distribution that falls outside the shortlist, and the rate at
  which the exact top-1 is missed (which is what greedy decoding sees).

Method: a throwaway probe build (not committed) dumps the final-norm hidden
state at every position of a `ppl` run and of chat generations; numpy/torch
offline computes exact logits from the dequantised head and each sketch's
scores, and reads the rank of the worst-placed exact top-k token in sketch
order.

## Offline recall (desktop, numpy/torch, before any engine edit)

Hidden states: a probe build dumped the final-norm row at every position of
five `ppl -c 2048` runs (three 60 KB slices of wikitext-2 test, the 197 KB
design brief, 40 KB of `core/forward.c`: 10240 positions of raw text, no
template) and of twelve chat answers of up to 200 tokens at the file's own
sampling (1478-2018 positions a file). Exact logits are the dequantised head
times the state in fp32. For each sketch, "N" is the sketch rank of the
worst-placed member of a set, so the set is inside a shortlist of that size:
the exact top-1, top-20 (Qwen's `top_k`), top-50 (LFM2.5's), and the nucleus
the engine's default sampler keeps (temperature 0.7, top_p 0.95, the files
with no `top_k`).

Qwen3.5-0.8B (248070 x 1024, q6_k, 840 B a row), raw text, N at 99.9% of
positions / worst position:

| sketch | B/row | top-1 | top-20 | top-40 | nucleus |
|---|---|---|---|---|---|
| rank 64, head PCA, int8 | 68 | 113203 / 228954 | 245113 / 247987 | 247059 / 248009 | 174051 / 234222 |
| rank 256, head PCA, int8 | 260 | 32403 / 183138 | 216143 / 247510 | 231534 / 247536 | 87418 / 188616 |
| rank 256, hidden-state PCA, int8 | 260 | 2271 / 5343 | 26599 / 76591 | 43473 / 119512 | 28703 / 80360 |
| rank 256, random projection | 260 | 192713 / 247539 | 247818 / 248067 | 248005 / 248069 | 247180 / 248022 |
| first 256 dims | 210 | 217831 / 247201 | 248025 / 248069 | 248065 / 248070 | 248017 / 248070 |
| sign, row scale | 130 | 578 / 1370 | 26075 / 68545 | 47135 / 120489 | 60857 / 200855 |
| 2 bit, row scale | 258 | 61 / 198 | 1165 / 3496 | 2208 / 3496 | 6575 / 15277 |
| q6_k's own top 2 bits (qh + scales + d, in place) | 328 | 30 / 81 | 483 / 840 | 815 / 1073 | 3886 / 9204 |
| 3 bit, row scale | 386 | 17 / 45 | 426 / 688 | 685 / 2117 | 3187 / 6374 |

- **H2 refuted.** The head is not low rank and neither is what it is asked:
  at the bytes of a 2-bit copy, the best 256 directions (fitted on held-out
  hidden states, which the engine does not even have at load) need a shortlist
  of a tenth of the vocabulary for the top-20, and directions from the head
  itself or at random need all of it. Leading dimensions are no sketch at all.
- **H1 holds for the top-1 and fails for the sampler.** The sign finds the
  best token inside 1370 rows at every position, but the top-20 needs 26-69
  thousand and the nucleus more. At N = 60000 rows of 840 B it reads more
  than the 2-bit copy does at N = 8000.
- **Two bits a weight is the knee.** A uniform four-level code (-1.5, -0.5,
  0.5, 1.5 steps, step = the row's rms) puts the top-20 inside 3496 rows of
  248070 at every one of 12123 positions. Three bits buys a factor of two in N
  for 50% more sketch, and N is the small term: 8192 rows are 6.9 MB against
  the sketch's 64. Quantising the hidden state to int8 changes nothing (61/194,
  1154/3515 against 61/198, 1165/3496).

The same 2-bit row-scale sketch on the other files found two ways to fail,
and both are in the table that follows:

- **A few hidden dimensions carry the error.** On MiniCPM5-1B 8 of 1536
  dimensions hold 39% of the hidden state's energy on raw text (rms 22x the
  median) and 94% of the sketch's score error; on SmolLM2-135M 93%. Top-20 N
  at 99.9%: 23695 of 130560 and 44973 of 49152. The file does not say which
  dimensions (the final norm's gain does not pick them: 8 exact columns chosen
  by gain made MiniCPM5 worse), but the head's own column rms does well enough:
  the 32 columns of largest rms hold 27% (MiniCPM5) and 63% (SmolLM2-135M) of
  the hidden energy, and keeping those 32 at 8 bits brings the top-20 to
  866 / 1444 and 1752 / 3344. 64 columns instead of 32 changes no row of the
  guard table below by more than its last digit, so 32.
- **A row with a few huge weights.** LFM2.5-230M's row 1 has kurtosis 160
  (median row 3.0); the rms step clips it, the sketch keeps 0.69 of its norm
  as error (median 0.335, 99.9th percentile 0.368) and scores it 1.61 where
  the exact logit is 15.38, the best in the vocabulary, at the five positions
  that follow a BOS. Rows whose residual is over 0.45 of their norm go on a
  list that is always computed exactly: 0-6 rows a file.

With both (2 bit + row scale, 32 columns by column rms at 8 bits, the always
list): the shortlist is the N best sketch scores, **N = vocab/16**, and a
token is sent to the full head when the gap between the best exact logit and
the weakest sketch score admitted is under 12 logits. Sketch error is the sd
of (sketch - exact) over the vocabulary. "Misses" counts positions where a
member of the nucleus / the top-20 / the top-1 is outside the shortlist.

| file | set | sketch error sd | misses, no guard (nuc/top20/top1) | worst nucleus mass lost | guard fires | misses left |
|---|---|---|---|---|---|---|
| SmolLM2-135M | raw text | 1.15 | 324 / 1 / 0 | 2e-2 | 46.6% | 0 |
| | chat | 1.43 | 1 / 0 / 0 | 1e-3 | 11.3% | 0 |
| LFM2.5-230M | raw text | 0.66 | 7 / 0 / 0 | 2e-4 | 42.2% | 0 |
| | chat | 0.93 | 0 | 0 | 0.66% | 0 |
| LFM2.5-350M | raw text | 0.88 | 5 / 0 / 0 | 2e-4 | 10.6% | 0 |
| | chat | 0.92 | 0 | 0 | 0.61% | 0 |
| Granite 4.0-350m | raw text | 0.86 | 2 / 0 / 0 | 9e-5 | 10.3% | 0 |
| | chat | 1.19 | 0 | 0 | 0.00% | 0 |
| Qwen3.5-0.8B | raw text | 0.81 | 0 | 0 | 0.99% | 0 |
| | chat | 0.89 | 0 | 0 | 0.27% | 0 |
| MiniCPM5-1B | raw text | 0.89 | 13 / 0 / 0 | 3e-3 | 21.2% | 0 |
| | chat | 0.97 | 0 | 0 | 1.83% | 0 |
| Llama-3.2-1B | raw text | 0.70 | 10 / 0 / 0 | 7e-3 | 17.0% | 0 |
| | chat | 0.73 | 0 | 0 | 1.29% | 0 |

Seven files, 84000 positions: with the guard no position loses a token of the
nucleus, of the top-20 or the top-1. Without it the top-1 and top-20 are still
never lost at vocab/16 (one top-20 on SmolLM2-135M) and the nucleus is, on
0.02-3% of raw-text positions, by under 2% of its mass. A guard at 10 logits
leaves one position (SmolLM2-135M, 3e-3 of the nucleus) and fires on 1-19%
of raw-text positions where 12 fires on 1-47%; at 14 it fires on 0.4-30% of
chat tokens. N = vocab/8 fires less (0-0.3%
of chat tokens, 3% on SmolLM2-135M) and reads 6% of the head more on every
token, which is the worse trade everywhere but SmolLM2-135M, where it is even.
A guard on estimated mass (the sketch scores outside the shortlist, summed as
if exact, against 1e-3 of the mass inside) fires on 0.2-25% of chat tokens and
24-78% of raw text: the sketch's error inflates the sum.

What the sketch costs in bytes, per row: `cols/4` of codes, 32 int8, two
fp32 scales. Against the head it shadows, with vocab/16 exact rows on top:

| file | head B/row | sketch B/row | sketch + vocab/16 rows, of the head | of the decode read saved |
|---|---|---|---|---|
| SmolLM2-135M | 624 (q8_0, 576) | 184 | 35.7% | 13.6% |
| LFM2.5-230M | 1088 (q8_0, 1024) | 296 | 33.5% | 29.1% |
| LFM2.5-350M | 1088 | 296 | 33.5% | 20.3% |
| Granite 4.0-350m | 840 (q6_k, 1024) | 296 | 41.5% | 17.0% |
| Qwen3.5-0.8B | 840 | 296 | 41.5% | 19.7% |
| MiniCPM5-1B | 1260 (q6_k, 1536) | 424 | 39.9% | 17.4% |
| Llama-3.2-1B | 1680 (q6_k, 2048) | 552 | 39.1% | 15.7% |

**H3 holds**: 14-29% of the decode read on these seven, before the guard's
fallbacks (a token the guard sends back pays the sketch and the whole head).
Bytes are not time, though: the sketch pass does 2-bit unpacks at four times
the weights per byte of q6_k, so whether it streams at the bus rate is the
next measurement, on the board.

## The engine form, written before the edit

- **H4.** A sketch of the head built at load from the file's own rows (no
  format change), a first pass `pn_k_sketch` in the backend that scores every
  row from it, a shortlist of vocab/16 by a histogram of the scores, the
  existing decode dot on the shortlisted rows, the guard. Expected on pi5c if
  the sketch pass streams at the bus rate: Qwen3.5-0.8B 18.0 -> ~21.5 tok/s,
  Llama-3.2-1B 14.9 -> ~17.4, MiniCPM5-1B 21.6 -> ~25.5.
- The logits handed on are exact on the shortlist and the sketch's estimate
  everywhere else (within about a logit, all at least 12 under the best).
  Callers that need every logit exact keep the full head: `ppl`, `logits`,
  the server's logprobs and `full_logits`, JSON mode (its mask can leave only
  tokens the shortlist never held), a bound LoRA, a draft-verify chunk.

## H4 on the board: the stages of a two-stage head (pi5c, 19:55-20:50, 49-66 C, 0x0)

Built as written above: `core/head.c`, `pn_k_sketch` in every backend,
`pn_matmul_rows` for the exact rows. `kcheck` 0 failures on neon-dp, ref and
avx2 with the sketch cases in. `PN_HEAD=exact` turns the two stages off in
the same binary and is the control everywhere below; it decodes what tree
`0596bde` decodes (Qwen3.5-0.8B, three runs each: 16.3 / 16.4 / 16.6 against
16.2 / 16.3 / 16.5 tok/s). Both are under the README's 18.0 for this file
from 2026-09-24, and so is prefill (155-157 against 178.9); `membw` reads
13.06 GB/s at two readers today against 13.3 then. Not looked into here: every
comparison below is one binary against itself inside one window.

`pinfer bench` changed with it, because it had to: its decode fed token 42
sixty-four times after a prompt of arbitrary ids, and on that stream the
guard sent LFM2.5-350M's head back 64 times of 64. The prompt is now the
prose `bench` already carried for its lookup line, repeated to 512 tokens,
and decode is its greedy continuation. With the exact head neither number
depends on what the tokens are.

Stage times, Qwen3.5-0.8B (248070 x 1024, head 208.4 MB, sketch 73.4 MB,
15.5-16.0 thousand exact rows), ms a token over 64, two readers. The exact
head is about 16 ms of a 60.6 ms token: 16.5 tok/s exact, and 18.5 tok/s is
54.1 ms with a 9.9 ms two-stage head in it.

| form | sketch pass | cutoff + list | exact rows | head total |
|---|---|---|---|---|
| scales in an array of their own, full histogram of the scores | 7.02 | 1.24 | 3.19 | 11.5 |
| cutoff from a histogram of every 15th score, branch-free list | 6.96 | 0.33 | 3.16 | 10.5 |
| scales inside the row: one ascending stream a reader | 6.65 | 0.32 | 3.13 | 10.1 |
| the same, final code | 6.47 | 0.32 | 3.12 | 9.9 |

Kept: the sampled cutoff (0.9 ms) and the one-stream row (0.4 ms; the same
finding as the q4_1 row hole, a second stream costs a reader bandwidth).

Tried and not kept, each against the row above it:

- **More readers for the sketch pass.** 1 / 2 / 3 / 4 readers: 9.9 / 6.65 /
  7.31 / 8.16 ms. Two, as for every other decode stream on this board. The
  pass moves 73.4 MB in 6.5 ms, 11.3 GB/s where `membw` reads 13.06: it is the
  memory system that bounds it, at 87% of the plain stream.
- **Fewer vector ops.** Masking the two middle runs in place (SDOT against 4c
  and 16c, the accumulators shifted once per row: eight ops per 64 weights for
  ten) took one reader from 10.70 to 9.40 ms and two readers from 6.47 to
  6.61. No gain where decode runs; the plain shift-and-mask stayed.
- **Pulling the next rows in.** Demand loads 1 / 2 / 4 / 8 rows ahead: 6.50-6.55
  / 6.51-6.53 / 6.75-7.00 / 7.71-7.77 ms against 6.62-6.64 with none. PRFM 2 /
  4 / 8 rows ahead: 6.72-6.75 / 6.90 / 8.74-9.15. Nothing, then worse, as this
  file's header says of every other stream.
- **The exact rows on more threads, or prefetched.** The rows are scattered,
  13 lines each, and read at 4.2 GB/s. Three or four threads: 2.77 / 2.78 ms
  for 3.16. `__builtin_prefetch` of the row 1 / 2 / 4 ahead: 2.52 / 2.46 /
  2.63. As decode, medians of five: 18.30 and 18.50 with neither (two
  windows), 18.50 with the prefetch, 18.50 with four threads, 18.70 with
  both, spreads 1.1-2.2%; Llama-3.2-1B 16.00 and 16.10 against 16.20 / 16.10 /
  16.20, spreads 0.6-1.9%. Under one percent and inside the spread, and the
  prefetch would have been one more kernel entry in four backends.

The build, same file, page cache warm: 733 ms as first written, 143-155 ms
now (Llama-3.2-1B 134-141, MiniCPM5-1B 104, LFM2.5-350M 39). Two things:
`pn_k_dequant_row` for q6_k was a scalar loop on neon-dp (one embedding row a
token was all that used it) and is now the panel's unpack widened to fp32,
the same two multiplies in the same order; and the encode in `core/head.c`
is four passes the compiler vectorises as written, with the two sums of
squares held as sixteen partial sums (as one loop, gcc 12.2 vectorised none
of it: 9 ns a weight against about 1). At 143 ms and 5.7 ms saved a token the
sketch has paid for itself after 25 tokens.

# 2026-10-02: the two-stage head's gates, a second guard, and the table

Same board, tree `60a2d04` plus the edits below. Everything in this section
was measured today, except where a line says 2026-10-01.

## The seeded answers that differed, and why

The agreement gate answers twenty prompts a file four ways: greedy and at the
file's own sampling with one seed each, with the exact head and through the
two stages. On 2026-10-01 (pi5c, before this section's edits), over 13 files:
greedy was byte-identical 260 of 260; seeded was 20/20 on ten files, 18/20 on
SmolLM2-135M and SmolLM2-360M, and **6/20 on Spark-X2.5-1.7B**.

Traced on the desktop on SmolLM2-135M's prompt 15: the two runs draw the
same 140 tokens and part at the 141st with the same top two logits and the
same random number. What differs is the nucleus: top_p 0.95 kept 148 tokens
from the exact distribution and 143 from the two-stage one. A nucleus cut is
a cut on the *total*, and the gap guard bounds no total. The 12-logit gap
makes any one left-out token weigh under e^-12 of the best one at
temperature 1, but a hundred thousand of them at their estimates are a mass
the sampler reads. Offline (the four-file states, temperature 1, chat
tokens), with the gap guard alone, total variation between the exact and
the two-stage distribution: mean 1.6e-4 to 3.8e-4, worst token 4e-3 to 6e-3.
At temperature 0.7 it is 1e-6 to 4e-6, which is why the files sampling at
0.7 or lower agreed and Spark (temperature 1, top_p 0.95, no top_k) did not.

- **H5.** A second guard: send the token back when the rows left out, at
  their estimates, weigh more than 1e-3 of the best token at the sampler's
  temperature, after the sampler's own penalties on the best token. Only a
  sampler whose draw reads the total asks for it (`pn_sampler_tail_temp`:
  0 for greedy, and for a top-k with no nucleus cut). The weight comes from
  the histogram that already sets the cutoff, so it costs nothing new.
  Offline, at temperature 1, eps 1e-3: worst token's total variation 3.9e-4
  to 7.4e-4 on four files, at the cost of the guard firing on 13-36% of chat
  tokens; at temperature 0.7 it adds nothing (the gap guard's rate stands).
- **Rejected on the way:** the same check against the best token before its
  penalties (left SmolLM2-360M's prompt 19 different: a repetition penalty
  of 1.05 lowers the best logit and so raises the tail's share); and a guard
  scaled by the sketch's error measured per token (gap >= z * sd over the
  shortlist): to bring the worst total variation under 1e-5 it fires on
  34-99% of tokens.
- **H6.** SmolLM2-135M and 360M still differed (2/20 and 1/20) with H5. Their
  heads are 576 and 960 wide, the narrowest in the fleet, and a score is a sum
  over the columns: sketch error sd 1.15-1.43 logits against 0.66-1.19 on the
  1024-and-wider heads, the gap guard firing on 5-11% of chat tokens. A head
  under 1024 wide gets no sketch (`PN_HEAD_MIN_COLS`). That gives up about 10%
  of decode on SmolLM2-135M (70.5 -> 77.7 tok/s, one run each, 2026-10-01).

With H5 and H6, seeded, pi5c, eleven files with a sketch: **20/20 on every
file, 220 of 220**, Spark included. Greedy answers do not pass through H5,
and H6 changes no file that has a sketch, so the 260/260 above stands. The
share of heads the shortlist answered in those seeded runs:

| file | sampling (file's own) | heads through the shortlist |
|---|---|---|
| LFM2.5-230M | T 0.1, top_k 50, repeat 1.05 | 3197 / 3217 (99.4%) |
| LFM2.5-350M | same | 2686 / 2694 (99.7%) |
| Granite 4.0-350m | engine default, T 0.7, top_p 0.95 | 2897 / 2897 |
| Qwen3.5-0.8B | T 1, top_k 20, presence 2 | 3219 / 3223 (99.9%) |
| K2-Horizon-0.9B | engine default | 3970 / 4020 (98.8%) |
| MiniCPM5-1B | T 0.7, top_p 0.95 | 3355 / 3437 (97.6%) |
| LFM2.5-1.2B | T 0.1, top_k 50 | 2972 / 2990 (99.4%) |
| Llama-3.2-1B | engine default | 3314 / 3331 (99.5%) |
| Granite 4.0-1b | engine default | 2980 / 2980 |
| SmolLM2-1.7B | engine default | 3356 / 3427 (97.9%) |
| Spark-X2.5-1.7B | T 1, top_p 0.95 | **2406 / 3240 (74.3%)** |

Spark at its own sampling keeps about three quarters of the gain the greedy
bench below shows.

## Paired nll through the two stages (`PN_HEAD=sketch pinfer ppl`)

`pinfer ppl` keeps the exact head; `PN_HEAD=sketch` sends every position
through the two stages (with the H5 guard at temperature 1) so the
distribution it hands on can be scored. 6144 positions a file (two wikitext-2
test slices and the design brief, -c 2048), pi5c, against the exact head in
the same binary:

| file | diff (nats) | t | positions that moved > 0.01 | their exact nll | their diff |
|---|---|---|---|---|---|
| LFM2.5-230M | -0.00002 | -21.9 | 0 | | |
| LFM2.5-350M | **+0.0079** | **4.71** | 90 (1.5%) | 19.35 | +0.544 |
| Granite 4.0-350m | +0.0006 | 1.60 | 4 | 16.86 | +1.050 |
| Qwen3.5-0.8B | +0.0003 | 0.96 | 1 | 19.98 | +1.967 |
| K2-Horizon-0.9B | -0.00004 | -31.6 | 0 | | |
| MiniCPM5-1B | +0.00000 | 0.98 | 1 | 16.73 | +0.296 |
| LFM2.5-1.2B | +0.0005 | 1.21 | 4 | 17.21 | +0.809 |
| Llama-3.2-1B | -0.00004 | -28.4 | 0 | | |
| Granite 4.0-1b | -0.0001 | -1.55 | 2 | 18.23 | -0.323 |
| SmolLM2-1.7B | -0.0001 | -1.13 | 4 | 20.75 | -0.099 |
| Spark-X2.5-1.7B | +0.00000 | 0.53 | 1 | 19.05 | -0.238 |

Seven files are inside |t| < 2. The other four fail it two ways, and neither
is something a sampler sees:

- **LFM2.5-350M, +0.8% perplexity.** All of it is 90 positions whose target
  the model gave about e^-19 (exact nll 19.35): tokens left out of the
  shortlist and scored at their estimate, half a nat low on average (a target
  that was left out is one the sketch under-scored, so the estimate is biased
  against exactly the tokens a perplexity run asks about). Over the other
  6054 positions the difference is -5e-5 nats. This file's perplexity on raw
  text is 279 (wikitext slices 379-955 on 2026-10-01), far above every other
  file's 15-30, which is why it asks about the tail this often. At its own
  sampling (temperature 0.1) such a token is drawn with probability about
  e^-190.
- **LFM2.5-230M, K2-Horizon-0.9B, Llama-3.2-1B: t -22 to -32, on a
  difference of -2e-5 to -4e-5 nats** (-0.002% to -0.004% perplexity). No
  position moves by 0.01; every position moves by the same tiny amount. A
  desktop control separates the candidates: the exact T=1 decode kernel on
  every row through the same path, against the batched head, is t -1.15
  (Llama-3.2-1B) and 1.08 (LFM2.5-230M), so kernel rounding is not it; the
  two-stage head against that control is t -19 and -13. It is the
  normaliser: the rows left out are the ones the sketch scored low, so as a
  set their estimates are low and the tail's weight a little short, and
  every log-probability comes out a hair higher.

So the claim is the narrow one: **the token drawn is the one the exact head
would have given** (greedy 260/260, seeded 220/220 byte-identical answers,
and the total variation held under 1e-3 at the files' temperatures), **and
`ppl`, `logits`, logprobs, `full_logits` and JSON mode keep the exact head**,
because what they report is the tail.

## The table: decode, exact head against two stages (pi5c, about 03:00-03:40)

House protocol: page cache warm, one discarded run, five `pinfer bench
--no-warm --draft 0`, medians, spread = (max - min) / median. Same binary,
`PN_HEAD=exact` as the control, each pair back to back, exact first.
Temperature 62.6-72.5 C, `get_throttled` 0x0 at both ends of every window.
The bench decodes greedily, so this is the shortlist on every token (320 of
320 through it on every file with a sketch).

| file | head share | exact tok/s | two-stage tok/s | change | spreads | sketch build |
|---|---|---|---|---|---|---|
| SmolLM2-135M (no sketch, 576 wide) | 21.1% | 72.84 | 72.79 | -0.1% | 3.5 / 3.5% | |
| SmolLM2-360M (no sketch, 960 wide) | 13.0% | 28.66 | 28.63 | -0.1% | 3.0 / 2.0% | |
| LFM2.5-230M | 43.8% | 74.64 | **95.77** | **+28.3%** | 3.0 / 4.1% | 34 ms |
| LFM2.5-350M | 30.6% | 51.79 | **60.89** | **+17.6%** | 2.2 / 2.7% | 34 ms |
| Granite 4.0-350m | 29.1% | 40.41 | **45.70** | **+13.1%** | 4.2 / 1.8% | 54 ms |
| Qwen3.5-0.8B | 33.6% | 17.72 | **20.22** | **+14.1%** | 1.0 / 0.9% | 134 ms |
| K2-Horizon-0.9B | 13.3% | 19.26 | 20.34 | +5.6% | 1.8 / 0.6% | 48 ms |
| MiniCPM5-1B | 28.9% | 21.25 | **24.07** | **+13.3%** | 1.5 / 1.1% | 98 ms |
| LFM2.5-1.2B | 19.6% | 16.70 | 18.74 | +12.2% | 1.7 / 1.2% | 63 ms |
| Llama-3.2-1B | 25.8% | 14.33 | **16.03** | **+11.9%** | 1.8 / 1.6% | 124 ms |
| Granite 4.0-1b | 15.8% | 10.75 | 11.63 | +8.2% | 1.7 / 0.8% | 98 ms |
| SmolLM2-1.7B | 7.4% | 9.65 | 9.91 | +2.7% | 0.8 / 0.9% | 47 ms |
| Spark-X2.5-1.7B | 15.7% | 8.87 | 9.54 | +7.6% | 0.4 / 0.2% | 127 ms |

Every change on a file with a sketch is larger than both its spreads; the
two files without one move 0.1%, inside theirs. Prefill is unchanged on every
file (largest median difference 1.7 of 132 tok/s, K2-Horizon). Against what
the bytes predicted (head share times 1 - 0.415 on the 2026-10-01 table, for
the q6_k heads), they collect 55-65% of it: Qwen3.5-0.8B was +24.5% on bytes
and got +14.1%. The sketch pass runs at 87% of the plain stream and the
scattered exact rows at about a third of it. The exact-head numbers here sit
1-4% under the README's 2026-09-24 table (Qwen3.5-0.8B 17.72 against 18.0,
Llama-3.2-1B 14.33 against 14.9); not looked into, and every change above is
one binary against itself.

**Kept.** The only new setting is `PN_HEAD=exact|sketch`, an environment
variable for measuring, as `PN_NO_I8` is; the engine sets the shortlist
(vocab/16), both guards and the minimum width itself, from this log.

## Two decisions taken on the gates (2026-10-02)

**The paired-nll gate, read as satisfied.** Through the two stages the
paired nll fails |t| < 2 on four of eleven files (the table above): on
LFM2.5-350M from targets the model gave e^-19, and on three files from a
constant 2e-5 to 4e-5 nats that the estimated tail is short. The user
decided to read the gate as satisfied by two facts taken together. First,
sampled-token identity: greedy and seeded answers are byte-identical to the
exact head's, 260/260 and 220/220 here, and 60/60 and 60/60 on a Pi 4B
(backend/neon/CLIMB.md, 2026-10-02). Second, every caller that reports the
tail keeps the exact head (`ppl`, `logits`, logprobs, `full_logits`, JSON
mode), so its numbers do not move. The reasoning: nll measures the whole
distribution, and the two stages only claim the token drawn. The decision
is also written where the two stages are restricted to the generation loop
(`gen_forward` in core/generate.c), so a caller added there later knows it
must only ever draw.

**`pinfer bench` keeps its history.** The `decode` line is again main's
stream (`0596bde`): arbitrary ids as the prompt, token 42 sixty-four times,
every logit exact. A new `decode (prose)` line beside it prefills the prose
`bench` carries, greedy-continues it through the two-stage head, and prints
how many tokens went through the shortlist and how many were sent back. The
sketch is built after the first two lines, so nothing before them differs
from main. `tests/climb.sh` reads only the `decode     :` line. The two
pi5c tables above (2026-10-02) were taken on the prose stream for both
arms, before this change. The check that the old line still reads what main
reads is in backend/neon/CLIMB.md.

# 2026-10-02: the two-stage head on gcc 14.2 (syl-demo)

Board **syl-demo** (Pi 5 4 GB, gcc 14.2.0-19, kernel 6.18.39+rpt-rpi-2712, a
desktop session running, governor `ondemand`), tree `93625f4`. The table
above was measured with gcc 12.2 on pi5c, and gcc 14 schedules this file's
loops differently (`PN_PANEL_ASM`, the MOVI seeds), so the sketch pass's
speed and the decode gain are re-measured here, the same binary against
itself with `PN_HEAD=exact` as the control.

## Hypotheses, written before measuring

- **G1 (the gain carries).** The sketch pass is bound by the memory system
  at two readers (6.5 ms for 73.4 MB on pi5c, 87% of `membw`), and its inner
  loop is ten vector ops per 16 bytes with no dependence a scheduler can
  get wrong, so gcc 14's code streams it at the same share of the bus. The
  relative decode gain on each of the eight files is within the larger of
  the two boards' spreads of pi5c's (+28.3% LFM2.5-230M ... +7.6%
  Spark-X2.5-1.7B). syl-demo's decode sits about 3% under pi5c's at one
  compiler (2026-09-24 section), so absolute tok/s are not compared, only
  the ratio.
- **G2 (where it would fail).** If a file's gain falls short of G1, the
  suspects in order: the sketch pass (gcc 14 spilling or reordering the four
  SDOT chains, visible as more instructions per sketch byte in `perf`); the
  exact rows (`pn_matmul_rows` goes through the q6_k / q8_0 decode dot,
  whose gcc 14 form is the one the asm panel notes describe); the cutoff
  and list (scalar code in `core/head.c`). The smallest files (LFM2.5-230M,
  head 44% of the read) magnify any of them.
- **G3 (agreement is a property of the arithmetic).** The sketch scores are
  integer dots times two fp32 scales, and `pn_k_dequant_row` keeps ref's
  multiply order, so a gcc 14 build gives the same shortlist and greedy and
  seeded answers byte-identical to its own exact head: 20/20 greedy and
  20/20 seeded on every file checked.

## Checks

`tests/kcheck` on syl-demo (gcc 14.2, neon-dp, the seven sketch cases
576-4096 wide among them): 0 failures. `make check` on the desktop: passes.
`tests/membw` on qwen3.5-0.8b.pnf: 13.83 GB/s one reader, 13.32 two.

## The table on gcc 14.2 (syl-demo, 10:20-10:55)

House protocol, with exact and two-stage alternated run by run inside each
file's window rather than as two windows: page cache warm, one discarded run
of each, five `pinfer bench --no-warm --draft 0` runs of each, medians,
min-max, spread = (max - min) / median. Same binary, `PN_HEAD=exact` as the
control. Temperature 43.9-51.0 C at the start of a window and 58.2-66.4 C at
its end, `get_throttled` 0x0 at both ends of every window. `ondemand` reads
1.5-1.6 GHz on the idle board between windows and 2.3-2.4 GHz at their end.
Every two-stage run answered 320 of 320 heads through the shortlist.

| file | exact tok/s (min-max) | two-stage tok/s (min-max) | gcc 14.2 change | gcc 12.2 change (pi5c, above) | spreads here |
|---|---|---|---|---|---|
| LFM2.5-230M | 73.62 (70.96-73.91) | 94.17 (93.44-94.76) | +27.9% | +28.3% | 4.0 / 1.4% |
| LFM2.5-350M | 51.18 (50.69-51.38) | 60.15 (59.91-60.35) | +17.5% | +17.6% | 1.4 / 0.7% |
| Granite 4.0-350m | 40.03 (39.59-40.18) | 44.95 (44.64-45.11) | +12.3% | +13.1% | 1.5 / 1.1% |
| Qwen3.5-0.8B | 17.22 (17.02-17.56) | 19.77 (19.58-19.86) | +14.8% | +14.1% | 3.1 / 1.4% |
| MiniCPM5-1B | 21.22 (21.17-21.32) | 24.28 (24.09-24.32) | +14.4% | +13.3% | 0.7 / 0.9% |
| LFM2.5-1.2B | 17.15 (16.99-17.23) | 19.33 (19.20-19.37) | +12.7% | +12.2% | 1.4 / 0.9% |
| Llama-3.2-1B | 14.85 (14.63-14.95) | 16.85 (16.72-16.95) | +13.5% | +11.9% | 2.2 / 1.4% |
| Spark-X2.5-1.7B | 8.97 (8.85-9.00) | 9.63 (9.52-9.68) | +7.4% | +7.6% | 1.7 / 1.7% |

**G1 holds.** The gains differ from pi5c's by -0.8 to +1.6 points, every one
inside the larger of its two boards' spreads (the widest, Llama-3.2-1B's
+1.6, against spreads of 2.2% here and 1.8% there). Prefill is unchanged
(largest median difference 1.0 of 128.6 tok/s, LFM2.5-1.2B and
Llama-3.2-1B), and the sketch builds in 35-135 ms as on pi5c.

**G2 was not needed.** No file falls short, so `perf` was not run. gcc
14.2's code for the sketch loop (inlined into `sk_worker` under LTO) is the
form the source asks for: per 16 sketch bytes one `ldr q`, two `ldp q` of
activation, three `ushr` and three `and` against one `movi #3`, four `sdot`
into four accumulators, then the pointer compare. Nothing spills and no
chain waits on another.

The control and tree `0596bde` on this board, Qwen3.5-0.8B, three runs each,
alternated: 17.9 / 17.8 / 17.8 tok/s for 0596bde against 17.6 / 17.7 / 17.5
for `93625f4` under `PN_HEAD=exact`, 1.2% apart. The two do not decode the
same thing. 0596bde's bench feeds token 42 after arbitrary ids; `93625f4`'s
greedy-continues prose and takes a scalar argmax over 248320 logits each
token. So this is not a regression of the exact head. Both arms of the table
above pay the argmax.

**G3 holds.** `agree.sh` from pi5c, unchanged but for its output directory:
twenty prompts, `-n 200 --draft 0`, greedy `--temp 0` and the file's own
sampling at `--seed 100+i`, both heads.

| file | greedy identical | seeded identical | heads through the shortlist (greedy + seeded) |
|---|---|---|---|
| LFM2.5-230M | 20/20 | 20/20 | 6369 / 6407 (99.4%) |
| Qwen3.5-0.8B | 20/20 | 20/20 | 6478 / 6489 (99.8%) |
| MiniCPM5-1B | 20/20 | 20/20 | 6643 / 6787 (97.9%) |
| Llama-3.2-1B | 20/20 | 20/20 | 6484 / 6517 (99.5%) |
| Spark-X2.5-1.7B | 20/20 | 20/20 | 5494 / 6379 (86.1%) |

100 of 100 greedy and 100 of 100 seeded answers are byte-identical to the
exact head in the same gcc 14.2 binary. The two-stage head needs no
per-compiler change.


# The README's Pi 5 rows re-benched on `eeee68c`, with the two-stage head beside them — 2026-10-02

Not a climb: no code changed. Three merges landed today after the
2026-09-24 pass (`f3d843b`): claimed decode rows (`ec5df8d`; neon-dp keeps
its static split, so Pi 5 decode should be level), length-from-agreement
drafting (`44743bb`) and the two-stage output head (`aa9e0a6`). `pinfer
bench` now prints the old `prefill` and `decode` lines (token 42 after
arbitrary ids, every logit exact) and a `decode (prose)` line through the
two-stage head; README's tables gain a column for the second.

Boards: **pi5c** (4 GB, NVMe, metal case, gcc 12.2.0, no swap) for every
4 GB row but K2-Horizon-3.7B; **pi5-8gb** (EEPROM 2025-05-08, gcc 12.2.0)
for K2 and the three 8 GB rows. Tree `eeee68c` from `git archive` into
`~/rb-1002` on each board, models symlinked; `tests/kcheck` 0 failures on
both; every benched file md5-identical to the desktop's. `rb.sh` as on
2026-09-24 (governor `performance`, cool to under 60 C, page cache dropped,
the file read once, `tests/resident`, `free` and `get_throttled` at both
ends, the ARM clock sampled every 0.5 s, one discarded run then five
`pinfer bench --no-warm --draft 0`, medians), now also logging the `head`
and `decode (prose)` lines. Every window: 0x0 at both ends, 2400 MHz at
every sample, 47.7-69.7 C on pi5c, 46.6-62.0 C on pi5-8gb (the 2026-09-24
pass stayed under 65 C on pi5c). Every file 100.00% resident before and
after its window; no swap on pi5c.

Old row (2026-09-24, same boards) against this pass; ranges are the five
runs; `prose` is `decode (prose)`; the last three columns are prefill and
exact decode against the old row, and the two-stage head's gain over the
exact decode in the same runs:

| file | old pp / tg | prefill | decode | prose | pp | tg | prose/tg | peak RSS MB |
|---|---|---|---|---|---|---|---|---|
| minicpm5-1b | 173.4 / 21.59 | **177.2** (173.8-177.5) | **21.82** (21.74-22.15) | **24.68** (23.94-24.91) | +2.2% | +1.1% | +13.1% | 851 |
| minicpm5-2b | 62.2 / 8.68 | **63.1** (62.6-63.4) | **8.78** (8.53-8.81) | **9.41** (9.38-9.43) | +1.5% | +1.2% | +7.1% | 1839 |
| smollm2-135m | 913.8 / 74.85 | **912.7** (892.1-914.0) | **74.90** (73.89-75.28) | **74.57** (74.09-74.83) | -0.1% | +0.1% | -0.4% | 343 |
| smollm2-360m | 366.1 / 28.93 | **364.4** (363.6-365.5) | **29.36** (29.26-29.38) | **29.34** (29.03-29.40) | -0.5% | +1.5% | -0.0% | 728 |
| smollm2-1.7b | 75.4 / 10.17 | **77.2** (76.2-77.3) | **10.31** (10.22-10.33) | **10.55** (10.52-10.68) | +2.4% | +1.3% | +2.4% | 2754 |
| smollm3-3b | 42.5 / 6.28 | **43.0** (42.9-43.1) | **6.15** (6.05-6.20) | **6.46** (6.40-6.54) | +1.2% | -2.0% | +4.9% | 2232 |
| llama-3.2-1b | 127.6 / 14.87 | **130.3** (129.7-131.1) | **15.00** (14.94-15.07) | **16.82** (16.78-16.94) | +2.2% | +0.9% | +12.2% | 1204 |
| llama-3.2-3b | 44.7 / 5.98 | **45.5** (44.9-45.5) | **5.79** (5.72-5.81) | **6.18** (6.12-6.21) | +1.8% | -3.2% | +6.8% | 2460 |
| granite-4.0-350m | 365.8 / 41.11 | **373.3** (372.4-374.7) | **41.53** (40.94-41.60) | **46.41** (46.34-46.54) | +2.0% | +1.0% | +11.8% | 564 |
| granite-4.0-1b | 80.9 / 11.09 | **82.8** (80.7-82.9) | **11.33** (11.17-11.35) | **12.10** (12.02-12.13) | +2.4% | +2.1% | +6.9% | 1793 |
| granite-4.2-3b | 39.0 / 5.65 | **39.4** (39.4-39.8) | **5.49** (5.40-5.52) | **5.69** (5.61-5.73) | +1.1% | -2.9% | +3.8% | 2448 |
| spark-x2.5-1.7b | 75.9 / 9.07 | **78.8** (78.4-79.0) | **9.14** (9.13-9.19) | **9.82** (9.79-9.88) | +3.9% | +0.8% | +7.4% | 1628 |
| spark-x2.5-4b | 31.8 / 4.72 | **32.3** (32.3-32.4) | **4.53** (4.48-4.55) | **4.72** (4.70-4.77) | +1.7% | -4.0% | +4.3% | 2892 |
| lfm2.5-230m | 782.6 / 75.96 | **784.0** (779.9-785.5) | **75.90** (75.18-76.18) | **96.24** (95.95-97.47) | +0.2% | -0.1% | +26.8% | 296 |
| lfm2.5-350m | 454.1 / 52.09 | **454.2** (451.4-455.0) | **52.61** (52.09-52.95) | **61.57** (61.45-61.75) | +0.0% | +1.0% | +17.0% | 370 |
| lfm2.5-1.2b | 132.8 / 17.18 | **133.1** (133.0-134.9) | **17.44** (17.23-17.47) | **19.53** (19.49-19.59) | +0.2% | +1.5% | +12.0% | 879 |
| lfm2.5-2.6b | 55.9 / 7.73 | **56.6** (55.8-56.6) | **7.82** (7.62-7.83) | **8.56** (8.41-8.58) | +1.2% | +1.1% | +9.5% | 1846 |
| qwen3.5-0.8b | 178.9 / 17.96 | **183.6** (183.2-185.0) | **18.14** (17.79-18.31) | **20.44** (20.38-20.65) | +2.6% | +1.0% | +12.7% | 837 |
| qwen3.5-2b | 78.5 / 8.01 | **81.3** (81.2-81.4) | **8.02** (7.84-8.05) | **9.02** (8.78-9.06) | +3.6% | +0.1% | +12.5% | 1807 |
| qwen3.5-4b | 34.0 / 4.39 | **34.3** (34.2-34.5) | **4.22** (4.18-4.24) | **4.58** (4.54-4.60) | +0.7% | -4.0% | +8.7% | 3016 |

pi5-8gb, `-c 2048`:

| file | old pp / tg | prefill | decode | prose | pp | tg | prose/tg | peak RSS MB |
|---|---|---|---|---|---|---|---|---|
| k2-horizon-3.7b | 32.3 / 4.34 | **32.5** (32.4-32.5) | **4.38** (4.32-4.38) | **4.74** (4.67-4.76) | +0.5% | +0.9% | +8.2% | 3393 |
| granite-4.2-8b | 15.8 / 2.37 | **15.6** (15.6-15.8) | **2.37** (2.37-2.37) | **2.44** (2.43-2.44) | -1.1% | -0.1% | +2.9% | 5764 |
| qwen3.5-9b | 18.3 / 2.42 | **18.3** (18.2-18.4) | **2.41** (2.40-2.43) | **2.59** (2.58-2.61) | +0.0% | -0.4% | +7.3% | 5480 |
| qwen3.5-9b-mimo26 | 18.3 / 2.42 | **18.3** (18.2-18.4) | **2.41** (2.40-2.43) | **2.60** (2.59-2.61) | -0.2% | -0.3% | +7.9% | 5480 |

Peak RSS rose by the sketch on every file that has one (`pinfer bench`
builds it after the `decode` line): MiniCPM5-1B 788 -> 851 MB, Qwen3.5-4B
2850 -> 3016, Granite 4.2-8b 5.65 -> 5.76 GB (a 106.8 MB sketch), Qwen3.5-9B
and MiMo 5.21 -> 5.48 GB (263.9 MB). SmolLM2-135M and 360M, whose heads are
576 and 960 wide, print `head : exact` and their RSS did not move (343 and
728 MB, as on 2026-09-24). The prose line on those two is the same exact head
on a different stream: 74.57 and 29.34 against 74.90 and 29.36.

Spread (slowest to fastest over the median): prefill 0.2-2.6%, decode
0.3-3.1%, prose 0.3-4.0% (MiniCPM5-1B, one run of five at 23.94).

## What read under its old row: the files over 2 GB

The rows under 2 GB moved -0.5% to +3.9% at prefill and -0.1% to +2.1% at
decode. All five `-c 2048` rows on pi5c read 2.0-4.0% under their old decode,
outside both passes' spreads; K2 and the three 8 GB rows on pi5-8gb are
level (-0.4% to +0.9%). A second window on pi5c an hour later, same
protocol, read the same:

| file | old pp / tg | prefill | decode | prose | pp | tg | prose/tg | peak RSS MB |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | 42.5 / 6.28 | **43.1** (42.8-43.2) | **6.11** (6.08-6.13) | **6.42** (6.38-6.47) | +1.3% | -2.7% | +5.0% | 2231 |
| llama-3.2-3b | 44.7 / 5.98 | **45.5** (45.2-45.8) | **5.73** (5.70-5.81) | **6.16** (6.14-6.20) | +1.7% | -4.2% | +7.5% | 2460 |
| granite-4.2-3b | 39.0 / 5.65 | **39.7** (39.4-39.9) | **5.43** (5.39-5.50) | **5.68** (5.67-5.75) | +1.8% | -3.9% | +4.6% | 2448 |
| spark-x2.5-4b | 31.8 / 4.72 | **32.1** (32.1-32.2) | **4.57** (4.54-4.59) | **4.77** (4.75-4.81) | +1.1% | -3.3% | +4.4% | 2892 |
| qwen3.5-4b | 34.0 / 4.39 | **34.4** (34.4-34.5) | **4.19** (4.16-4.22) | **4.57** (4.52-4.58) | +1.2% | -4.6% | +9.1% | 3016 |

So the arms were run side by side. `ab.sh`: three binaries built on pi5c,
**O** = `~/rebench/pinfer` (`1e6ffaf`, the tree of the 2026-09-24 rows;
`core/forward.c`, `core/pool.c` and `backend/neon-dp/kernels.c`
md5-identical to `git show 1e6ffaf:`), **M** = `0596bde` (main before the
three merges), **N** = `eeee68c`. Per file: page cache dropped, the file
read once, one discarded N run, then O M N N M O O M N N M O, `pinfer bench
--no-warm --draft 0`, medians of four, 52.1-71.4 C, 0x0 at both ends:

| file | O `1e6ffaf` pp / tg | M `0596bde` pp / tg | N `eeee68c` pp / tg |
|---|---|---|---|
| llama-3.2-3b, -c 2048 | 45.11 / **5.983** (5.904-6.019) | 45.44 / **5.914** (5.897-5.943) | 45.59 / **5.969** (5.913-6.005) |
| qwen3.5-4b, -c 2048 | 34.18 / **4.248** (4.215-4.282) | 34.36 / **4.255** (4.241-4.261) | 34.37 / **4.222** (4.211-4.268) |
| llama-3.2-1b | 128.89 / **14.583** (14.408-14.629) | 130.38 / **14.532** (14.303-14.607) | 130.47 / **14.506** (14.245-14.605) |

Interleaved, the three trees decode within 1% of each other on all three
files (N against O: -0.2%, -0.6%, -0.5%), and N prefills 0.6-1.2% faster.
The 2026-09-24 binary itself reads Qwen3.5-4B at 4.25 tonight against the
4.39 it read that day, and Llama-3.2-1B at 14.58 against 14.87. **The tree
did not slow the big files; the board read lower this evening.** What
about the board is not settled: the windows ran warmer (to 69.7 C against
65), the board had been up 16 days, and the second window and the
interleaved one disagree on Llama-3.2-3B (5.73 sequential against 5.97
interleaved, same binary), which says a window's state matters by about 4%
on a 2.1 GB file. A reboot was not tried. README keeps the first pass, as
the protocol says, and says why the column reads low.

## Drafting figures on today's tree (pi5c)

`tests/draftbench -r 5` over `tests/draftwork`, one discarded run then five,
medians, decode tok/s, `-k 0` and the default rule; every window 0x0, 2400
MHz, 53.8-70.3 C. Both arms now draw through the two-stage head, which is
why `-k 0` is above the bench `decode` column:

| file | `-k 0` all | default all | edit | plain question (qa) | `-k 0` qa | on 2026-10-01 (pi5-8gb, exact head): `-k 0` / rule |
|---|---|---|---|---|---|---|
| MiniCPM5-1B | 24.77 | **30.23** | 43.24 | 25.38 | 25.73 | 22.18 / 28.38 |
| Llama-3.2-1B | 16.30 | **18.80** | 27.02 | 16.60 | 16.78 | 15.12 / 17.87 |
| Qwen3.5-0.8B | 17.35 | **21.63** | 47.41 (spread 8.1%) | 18.08 | 17.66 | 17.11 / 21.75 |
| LFM2.5-1.2B | 18.74 | **21.29** | 39.46 | 18.73 | 18.99 | 17.39 / 20.55 |

Cells where the default reads under `-k 0` by more than its spread, and
whether the answer is the same (hash column):

| file | prompt | `-k 0` | default | | hash |
|---|---|---|---|---|---|
| LFM2.5-1.2B | table | 19.03 | 17.68 | -7.1% | same (5e2c2d74) |
| Qwen3.5-0.8B | table | 17.69 | 17.13 | -3.2% | same (73a4b8de) |
| MiniCPM5-1B | table | 25.14 | 24.35 | -3.1% | differs |
| LFM2.5-1.2B | reason.think | 19.22 | 18.85 | -1.9% | same (8b043604) |

On 2026-10-01 no cell of the rule was under `-k 0` by more than its spread.
The two-stage head is why that changed: it makes a T=1 step cheaper (12% on
LFM2.5-1.2B in bench) and leaves a verify chunk as it was, because
`pn_forward` with `all` computes every column's exact logits
(`core/forward.c`; only the `all == NULL` path calls `pn_head`). A miss costs
a larger fraction of a step than the rule was priced at. Not acted on here;
the rule (and whether a verify chunk could take the two stages for the
columns it only draws from) is a question for the next drafting climb.

Qwen3.5-0.8B's `-k 0` gained 1.4% over 2026-10-01 where bench's prose line
gains 12.7% on the same file; the other three gained 7.8-11.7%. Not
investigated.

`pinfer bench` without `--draft 0`, one discarded run then five, medians:

| file | decode | decode (prose) | lookup | accepted |
|---|---|---|---|---|
| MiniCPM5-1B | 21.53 | 24.31 | **62.93** (61.45-64.01) | 109/128 |
| LFM2.5-350M | 51.94 | 61.13 | **266.4** (264.1-268.0) | 119/119 |

README said 21.8 -> 62.8 and 51.9 -> 261 (2026-10-01, exact head); it now
compares the lookup line with the prose line, the same head without a
draft. pi5-8gb, `-c 2048`, one discarded run then three: Granite 4.2-8b
lookup **8.46** tok/s (112/116 accepted) against 2.37 / 2.44, Qwen3.5-9B
**10.98** (118/119) against 2.41 / 2.59; README's 8 GB paragraph had said
4.7 and 3.1 from the fixed draft of three.

`tests/chunkbench`, verify cost in decode steps at T = 2 / 4 / 8 / 16,
against the table in `core/generate.c` (2026-10-01):

| file | today | `core/generate.c` |
|---|---|---|
| MiniCPM5-1B (q6_k) | 1.18 / 1.76 / 2.36 / 3.70 | 1.18 / 1.82 / 2.43 / 3.77 |
| Llama-3.2-1B (q4_k) | 1.24 / 1.88 / 2.37 / 3.46 | 1.16 / 1.91 / 2.42 / 3.52 |
| Qwen3.5-0.8B (q6_k) | 1.25 / 1.50 / 1.92 / 2.87 | 1.20 / 1.50 / 1.96 / 3.01 |
| LFM2.5-1.2B (q4_0) | 1.21 / 1.42 / 2.05 / 3.09 | 1.20 / 1.42 / 2.04 / 3.12 |

Within 0.08 of a step everywhere; README's ranges move to sixteen at 2.9 to
3.7 and the shipped q6_k / q4_k chunk of four to 1.76 / 1.88. The
`core/generate.c` table was left as it is.

**The intent example.** Neither adapter loads on the shipped base files:
`intent-lfm2.5-350m.pna` was exported against digest 573f046e..., the
`q4_1` LFM2.5-350M that `--type q4_0` replaced on 2026-09-17 (now
`models/experiments/lfm2.5-350m-prev.pnf` on the desktop, and
`lfm2.5-350m.stale-q41.pnf` on pi5c, md5 c89fe06d... on both), and
`intent-smollm2-360m.pna` against 27633085..., a SmolLM2-360M build that is
no longer on any host (the shipped file is the 2026-09-16 `q8_0`,
81827672...). `pinfer serve` refuses both with the digest message, so the
example's own commands fail on today's `models/`. Served on the `q4_1` base,
`check.py --file wild.jsonl`, default draft and `--draft 0`, twice each:
**54/60 every time, the same six misses, outputs identical** apart from the
timing line. examples/intent/README.md's table says 55/60 (91.7%) for this
adapter and its drafting note said one row of 60 moved (SmolLM2, fixed draft
of three). Only the drafting note was changed; the adapters, the table and
the serve command need a re-export that this pass did not do.


# 2026-10-02: drafting against the two-stage head (pi5-8gb)

The re-bench above found the length-from-agreement rule (`44743bb`) under
`--draft 0` on `table` for three files (LFM2.5-1.2B -7.1%, Qwen3.5-0.8B
-3.2%, MiniCPM5-1B -3.1%), where on 2026-10-01 no prompt lost. The rule was
priced in decode steps that paid the whole exact head; a plain step now pays
the two-stage head (`aa9e0a6`) and a verify chunk still computes every
column's exact logits (`pn_forward` with `all` -> `chunk_logits` ->
`pn_matmul(lm_head, T)`). Board **pi5-8gb** (8 GB, hostname `pi5-4gb`, gcc
12.2.0), tree `6d73e74`.

## Hypotheses, written before measuring or editing

- **V1 (the instrument).** `tests/chunkbench` never sets `c->shortlist`, so
  its T = 1 baseline and its `plain` column price the exact head, while
  every plain step of a generation pays the two-stage one, and its ids are
  arbitrary, where the head's guard is a property of the distribution
  (`pinfer bench`'s comment: LFM2.5-350M sent back 64 of 64 on the id
  stream). Fixed, with a prose stream and the base through the two stages,
  every cell of the verify curve in new steps rises by the file's prose gain
  (12-14% on these four, the re-bench table): T = 2 from ~1.2 to ~1.33-1.40,
  T = 16 to 3.3-4.2.
- **V2 (the rule alone, candidate a).** draftsim with the new tables will
  still keep the one-token probe in the `all` rows: over draftwork a bare 2-3
  id match verifies its first token 0.49 of the time, against a probe's
  extra cost of ~0.35-0.4 of a new step. So a threshold or a shifted ladder
  buys at most a point or two in `all` and removes `table`'s loss only by
  giving up probes the other prompts win on. Expected: (a) alone does not
  meet the gate.
- **V3 (the head where the walk draws, candidate b).** The walk draws from
  row P-1, then from the next row only if the previous draft token was
  accepted, and every row it never reaches is a vocabulary of exact logits
  thrown away: on a missed probe, half the head work of the chunk. Let the
  verify forward return the chunk's final normed hidden states and the walk
  compute each row's logits when it reaches it, through `pn_head` with the
  same guards a plain step gets; past R rows drawn, the remaining rows go to
  one batched exact `pn_matmul`, because a long copy is where the batched
  head is cheap per column and the sketch pass is a whole sketch read per
  row. Exactness: a drawn row's logits are what `pn_head` gives a plain step
  for that hidden state (exact shortlist, estimates elsewhere, the full head
  when either guard fires), and neither guard reads the sampler's history
  (the best token is weighed as if already penalised), so a draw at a verify
  row is the plain step's draw under the same argument and the same
  identity tests. Predicted cost of a missed probe: from ~1.35 new steps to
  body(2) + one two-stage head, ~1.10-1.15; `table`'s losses gone; `all`
  +2-5% on every file. R is a backend number: the A72 note prices a
  two-stage head per drafted position at 27 ms against 6-10 ms a batched
  column on Qwen3.5-0.8B, so R there may be 0 or 1, which this pass cannot
  measure.
- **V4 (the held run).** On the snapshot architectures (LFM2.5's conv carry,
  Qwen3.5's delta state) a chunk after a partial reject re-feeds the held
  run, and rows 0..P-2 of its logits are computed and never read. V3 makes
  them free; part of LFM2.5-1.2B's -7.1% on `table` is expected to be this.

## V1: the cost curve in steps of the new decode step (22:33-23:06, 48.8 -> 64.8 C, `throttled=0x0` at every stamp)

`tests/chunkbench` was as V1 says: `c->shortlist` never set, so its T = 1
cell and its `plain` column ran the exact head, on arbitrary ids. It now
tokenizes a prose paragraph, builds the sketch before timing, and its T = 1
step is one token through the two-stage head with a greedy draw's guards;
the line under the table counts the plain heads (169 of 169 through the
shortlist on three files, 168 and 1 sent back on LFM2.5-1.2B, every run).
The columns are `plain` (T tokens, one head at the end in two stages),
`exact` (every row's exact logits in one batched head, which is what a
verify chunk paid) and `exact head` (the batched head alone over T rows),
and a line for one row in two stages. Page cache warm, one discarded run,
five `chunkbench FILE 12`, medians of the five medians; every cell's
min-max is within 0.11 of a step (widest: MiniCPM5-1B T = 16 exact,
4.15-4.26).

| file | step ms | exact T = 2 / 4 / 8 / 16 | same, re-bench (old step) | plain T = 2 / 4 / 8 / 16 | head over 2 / 4 / 8 / 16 rows | one row, two stages |
|---|---|---|---|---|---|---|
| MiniCPM5-1B q6_k | 39.12 | 1.34 / 2.03 / 2.74 / 4.18 | 1.18 / 1.76 / 2.36 / 3.70 | 1.15 / 1.71 / 2.23 / 3.30 | 0.35 / 0.45 / 0.60 / 0.90 | 0.173 |
| Llama-3.2-1B q4_k | 57.92 | 1.33 / 2.10 / 2.63 / 3.90 | 1.24 / 1.88 / 2.37 / 3.46 | 1.14 / 1.78 / 2.15 / 3.08 | 0.32 / 0.41 / 0.53 / 0.79 | 0.146 |
| Qwen3.5-0.8B q6_k | 47.60 | 1.31 / 1.68 / 2.22 / 3.39 | 1.25 / 1.50 / 1.92 / 2.87 | 1.12 / 1.38 / 1.73 / 2.51 | 0.36 / 0.46 / 0.62 / 0.94 | 0.193 |
| LFM2.5-1.2B q4_0 | 50.61 | 1.30 / 1.58 / 2.25 / 3.45 | 1.21 / 1.42 / 2.05 / 3.09 | 1.15 / 1.37 / 1.98 / 2.99 | 0.24 / 0.27 / 0.29 / 0.39 | 0.086 |

All thirteen T are in `tests/draftsim.py` as `CURVE`. **V1 holds**: a chunk
of two is now 1.30-1.34 steps (V1 said 1.33-1.40), sixteen 3.39-4.18
(3.3-4.2), and the exact head over T rows is a fifth to a third of the
whole chunk. The batched head over two rows costs 0.24-0.36 of a step and
one row through the two stages 0.09-0.19, so on every file a missed probe
paid a second head for a row nothing read.

## V2 and V3 in draftsim (dumps: `tests/draftbench -k 0 --dump`, 6d73e74, greedy, 192 tokens)

`tests/draftsim.py` now prices a chunk in parts: body = exact - head, plus
what the head mode costs. `--head exact` is every row of the chunk batched,
`trailing` only the K + 1 rows the walk can draw from, batched, and `N`
those rows one at a time in two stages, as many as the walk draws, when
K + 1 <= N (trailing above). LFM2.5 and Qwen3.5 replay with `--snap 15`.
`all` rows, speed-up over `--draft 0`, three policies: `rule` (today's,
`recent3:0:2-1,4-3,8-7,16-15`), `noprobe` (nothing on a bare 2-3 id match),
`tri` (a probe only on a trigram):

| head | MiniCPM5-1B rule / noprobe / tri | Llama-3.2-1B | Qwen3.5-0.8B | LFM2.5-1.2B |
|---|---|---|---|---|
| exact | 1.21 / 1.17 / 1.19 | 1.15 / 1.12 / 1.12 | 1.19 / 1.18 / 1.19 | 1.14 / 1.13 / 1.13 |
| trailing | 1.21 / 1.17 / 1.19 | 1.15 / 1.12 / 1.12 | 1.20 / 1.18 / 1.20 | 1.14 / 1.13 / 1.13 |
| 2 | 1.22 / 1.17 / 1.20 | 1.17 / 1.12 / 1.13 | 1.22 / 1.18 / 1.21 | 1.17 / 1.13 / 1.14 |
| 4 | 1.23 / 1.17 / 1.20 | 1.17 / 1.13 / 1.13 | 1.22 / 1.18 / 1.20 | 1.17 / 1.13 / 1.14 |
| 8 | 1.22 / 1.17 / 1.20 | 1.17 / 1.12 / 1.13 | 1.21 / 1.17 / 1.19 | 1.17 / 1.13 / 1.14 |
| 16 | 1.20 / 1.15 / 1.18 | 1.16 / 1.11 / 1.12 | 1.19 / 1.15 / 1.18 | 1.16 / 1.12 / 1.13 |

`table` alone under the rule: exact 1.00 / 1.16 / 0.93 / 0.97, by row at 2
1.03 / 1.18 / 1.00 / 1.00. `longest:8` with the same ladder (D5) read 1.24 /
1.17 / 1.22 / 1.17 at N = 4, within 0.01 of the rule, and a later-starting
ladder (`2-1,6-3,10-7,16-15`) read under the rule on three files.

**V2 holds.** Under every head the rule beats both probe thresholds in `all`
by 0.01-0.05x: the probe still pays on average, the costs moved too little
to move the ladder, and no threshold fixes `table` without losing more
elsewhere. The rule stays as it is. **V3 is the change**: drawing a short
draft's rows one at a time moves every file's `all` by +0.01 to +0.03x and
brings `table` to break-even where it lost. N = 2, 4 and 8 are within 0.01
of each other; 16 loses, because a sixteen-row copy is cheaper batched.
**V4** is the `trailing` row: +0.01 on Qwen3.5 alone, nothing measurable
by itself.

## V3 on the board: draftbench (23:14-00:50, 53.2 -> 66.4 C, `throttled=0x0` at every stamp)

`tests/draftbench -r 5` (one discarded run, five, medians), the eight
draftwork prompts, greedy, 192 tokens; per file the arms back to back, the
board cooled under 55 C before each: `-k 0` and the default on `6d73e74`,
then this tree with the line at 2 and, on the first two files, at 4. tok/s,
with the spread draftbench prints:

| file | prompt | `-k 0` | 6d73e74 | this tree | 6d73e74 vs `-k 0` | this tree vs `-k 0` | this tree vs 6d73e74 |
|---|---|---|---|---|---|---|---|
| MiniCPM5-1B | code | 25.25 (1.1%) | 25.93 (1.6%) | 26.51 (1.4%) | +2.7% | +5.0% | +2.2% |
| | edit | 25.08 (0.6%) | 43.05 (1.7%) | 43.27 (0.3%) | +71.7% | +72.5% | +0.5% |
| | extract.json | 21.97 (1.1%) | 27.37 (1.0%) | 27.30 (1.1%) | +24.6% | +24.3% | -0.3% |
| | qa | 25.29 (1.7%) | 25.18 (2.5%) | 25.44 (0.3%) | -0.4% | +0.6% | +1.0% |
| | quote | 24.97 (1.2%) | 31.98 (1.5%) | 32.12 (1.0%) | +28.1% | +28.6% | +0.4% |
| | reason.think | 25.59 (1.5%) | 35.32 (1.7%) | 35.47 (1.4%) | +38.0% | +38.6% | +0.4% |
| | summary | 24.71 (0.5%) | 25.37 (0.5%) | 25.85 (3.9%) | +2.7% | +4.6% | +1.9% |
| | table | 24.90 (1.3%) | 24.61 (1.6%) | 25.23 (1.6%) | -1.2% | +1.3% | +2.5% |
| | **all** | 24.66 | 30.10 | **30.41** | +22.1% | +23.3% | +1.0% |
| Llama-3.2-1B | code | 17.19 (1.1%) | 17.75 (0.6%) | 18.10 (0.7%) | +3.3% | +5.3% | +2.0% |
| | edit | 17.17 (1.1%) | 27.78 (1.3%) | 28.15 (0.9%) | +61.8% | +63.9% | +1.3% |
| | extract.json | 15.07 (0.6%) | 18.23 (0.8%) | 18.13 (1.0%) | +21.0% | +20.3% | -0.5% |
| | qa | 17.33 (0.4%) | 17.26 (0.6%) | 17.57 (0.6%) | -0.4% | +1.4% | +1.8% |
| | quote | 16.99 (1.0%) | 24.17 (1.1%) | 24.48 (1.7%) | +42.3% | +44.1% | +1.3% |
| | reason.think | 17.28 (0.7%) | 18.29 (0.5%) | 18.72 (0.8%) | +5.8% | +8.3% | +2.4% |
| | summary | 16.90 (1.0%) | 17.38 (1.3%) | 17.94 (0.4%) | +2.8% | +6.2% | +3.2% |
| | table | 16.96 (1.4%) | 19.08 (0.7%) | 19.45 (0.2%) | +12.5% | +14.7% | +1.9% |
| | **all** | 16.85 | 19.51 | **19.83** | +15.8% | +17.7% | +1.6% |
| Qwen3.5-0.8B | code | 20.73 (1.2%) | 24.23 (1.0%) | 24.40 (0.7%) | +16.9% | +17.7% | +0.7% |
| | edit | 20.42 (1.4%) | 52.14 (1.8%) | 52.73 (1.3%) | +155.3% | +158.2% | +1.1% |
| | extract.json | 18.10 (0.9%) | 23.31 (0.8%) | 23.28 (0.7%) | +28.8% | +28.6% | -0.1% |
| | qa | 20.36 (2.2%) | 20.11 (1.5%) | 20.36 (0.5%) | -1.2% | 0.0% | +1.2% |
| | quote | 20.49 (1.9%) | 26.92 (1.2%) | 27.43 (0.3%) | +31.4% | +33.9% | +1.9% |
| | reason.think | 20.66 (2.0%) | 22.68 (1.5%) | 23.15 (0.9%) | +9.8% | +12.1% | +2.1% |
| | summary | 20.29 (2.1%) | 21.61 (1.1%) | 22.02 (0.9%) | +6.5% | +8.5% | +1.9% |
| | table | 20.35 (1.8%) | 19.20 (0.7%) | 20.54 (0.9%) | **-5.7%** | +0.9% | +7.0% |
| | **all** | 20.11 | 24.30 | **24.80** | +20.8% | +23.3% | +2.1% |
| LFM2.5-1.2B | code | 19.78 (0.7%) | 20.74 (0.9%) | 21.05 (0.2%) | +4.9% | +6.4% | +1.5% |
| | edit | 19.63 (0.8%) | 41.26 (1.6%) | 41.75 (2.1%) | +110.2% | +112.7% | +1.2% |
| | extract.json | 17.44 (1.1%) | 22.67 (0.9%) | 22.64 (0.9%) | +30.0% | +29.8% | -0.1% |
| | qa | 19.60 (0.4%) | 19.55 (1.2%) | 19.67 (1.2%) | -0.3% | +0.4% | +0.6% |
| | quote | 19.54 (1.2%) | 24.88 (0.5%) | 25.17 (1.9%) | +27.3% | +28.8% | +1.2% |
| | reason.think | 19.81 (0.7%) | 19.70 (0.8%) | 20.10 (0.6%) | -0.6% | +1.5% | +2.0% |
| | summary | 19.43 (0.1%) | 19.94 (0.1%) | 20.01 (0.6%) | +2.6% | +3.0% | +0.4% |
| | table | 19.68 (1.7%) | 18.79 (1.4%) | 19.43 (0.6%) | **-4.5%** | -1.3% | +3.4% |
| | **all** | 19.29 | 22.34 | **22.66** | +15.8% | +17.5% | +1.4% |

Every hash of this tree equals 6d73e74's at the default, cell for cell: the
answers did not move, only their cost. On this board 6d73e74 lost to `-k 0`
beyond both spreads on `table` for Qwen3.5-0.8B (-5.7%) and LFM2.5-1.2B
(-4.5%); MiniCPM5-1B's -1.2% sits inside its spreads here (pi5c read -3.1%,
with a different answer). This tree has no cell under `-k 0` beyond its
spread: the lowest is LFM2.5-1.2B's `table`, -1.3% against a `-k 0` spread
of 1.7%. `all` rose on every file, +1.0% to +2.1%, and 28 of 32 cells rose;
the four that fell (`extract.json`, -0.1 to -0.5%) are inside their
spreads.

Against V3's prediction: a missed probe is now plain(2), 1.12-1.15 steps
(predicted 1.10-1.15); `table`'s losses are gone (predicted); `all` moved
+1.0-2.1%, under the +2-5% predicted, and in line with draftsim's
+0.01-0.03x on a 1.15-1.22x base. LFM2.5-1.2B keeps the largest share of its
old loss because a missed probe on a snapshot architecture also puts the
held token back at the head of the next chunk: it pays plain(2) on the next
step as well.

**The line at four changed answers.** At 4, MiniCPM5-1B read `all` 30.55
with the same eight hashes. Llama-3.2-1B read `all` 19.31, and its greedy
answers to `qa`, `quote`, `reason.think` and `table` differ from the
default's (`quote` 19.95 tok/s, a different and less copyable answer). A
draft of three is four rows; batched, Llama's q6_k head takes the panel at
T = 4 (K1 above: the decode dot per column only to T = 3), and row by row
it takes the decode dot, whose blocks sum in another order: the same
integer sums, a different last bit, and greedy near-ties that land the
other way. The by-row answer is the one a plain step's head gives that
hidden state, but it is not the batched head's, and `PN_HEAD=exact`, which
batches, would no longer reproduce the default. At two rows both are the
decode dot. draftsim puts 2 and 4 within 0.01x of each other, so the line
is **2**, `pn_k_verify_by_row` in backend/neon-dp/kernels.c. neon, ref and
avx2 return 0, the batched head, because none of them is measured.

**What the Pi 4 needs.** The sketch pass costs more per row on the A72 (no
SDOT, three readers for 88% of the bus). A planning figure of 27 ms a row
against 6-10 ms a batched column on Qwen3.5-0.8B is not a measurement in
this tree. With this tree's `tests/chunkbench` on a Pi 4B or Pi 400, the
`exact head` cells at 1 and 2 rows and the `one row in two stages` line
make the comparison: by row is never worse on a probe while two rows in
two stages cost no more than the batched head over two, and wins on a
missed one while one row does. Then `tests/draftsim.py` with that board's
curves at `--head trailing`, `2` and `4`, and draftbench to confirm, before
backend/neon/kernels.c returns anything but 0.

## Gates on the committed form (00:50-02:01, 56.0 -> 60.9 C, `throttled=0x0` both ends)

The tree with `pn_k_verify_by_row` returning 2 (no environment override),
built on pi5-8gb. draftbench over the eight prompts, (prompt, tokens out,
id hash) compared:

| file | greedy | `--temp 0.7 --seed 7` | `--temp 0.7 --seed 11` |
|---|---|---|---|
| SmolLM2-135M f32, `-k 0` vs default | identical (494 / 253 in 246) | identical | identical |
| LFM2.5-230M f32, `-k 0` vs default | identical (450 / 249 in 217) | identical | identical |
| MiniCPM5-1B, `PN_HEAD=exact` vs default, drafting on | identical | identical | identical |
| Llama-3.2-1B, same | identical | identical | identical |
| Qwen3.5-0.8B, same | identical | identical | identical |
| LFM2.5-1.2B, same | identical | identical | identical |
| each of the four, 6d73e74 vs this tree, drafting on | identical | identical | identical |

The f32 files have no sketch (an f32 head is not on the int8 path), so they
check the new forward (`pn_forward_hidden`, the last layer keeping only the
rows the walk can draw from) and the batched head over those rows; drafted
and accepted counts are the 2026-10-02 f32 section's to the token. The
`PN_HEAD=exact` rows check the by-row head: 12 of 12 comparisons
identical, 96 answers, with 433-750 tokens drafted per comparison. The
6d73e74 rows say the change moved no answer at all on these files.
`tests/snapcheck` (LFM2.5-350M, Qwen3.5-0.8B, Spark-X2.5-1.7B) and
`tests/kcheck` (MiniCPM5-1B, Llama-3.2-1B, LFM2.5-1.2B) on the board: 0
failures. `make check` on the desktop (avx2, where the line is 0): exit 0.

Not explained here: on this board Qwen3.5-0.8B's `-k 0` row reads 20.11
tok/s over the eight prompts, where pi5c read 17.35 on the same tree that
afternoon (the re-bench section above already noted pi5c's Qwen `-k 0`
gaining 1.4% where bench's prose line gains 12.7%). The other three files
read 0.4-3.4% above pi5c. README's drafting table now carries this board's
numbers, both columns from the same session.

# 2026-10-05 — Q4_0 prefill against llama.cpp's 4x4 dotprod GEMM (pi5-8gb)

Board: pi5-8gb (Pi 5 8 GB, A76 @ 2.4 GHz, hostname prints pi5-4gb), gcc
12.2.0, `performance`, Ollama stopped. Tree: `main` at `7701bd7`, branch
`climb/q40-prefill`. The one head-to-head this tree loses
(~/pinfer-models/tmp/shipbench/pi5/summary.md, 2026-10-04): llama.cpp
`11fe021` `llama-bench -t 4 -p 512` on the same QAD-Q4_0 bytes pinfer
repacks reads **139.0 tok/s on LFM2.5-1.2B against pinfer's 134.2 (-3.5%)
and 59.9 against 56.4 on the 2.6B (-6%)**, level on the 230M/350M, while
every K-quant and q8_0 file prefills 1.25-1.9x faster here.

## What ggml does, read from `ggml-cpu/arch/arm/repack.cpp` on the board

`ggml_gemm_q4_0_4x4_q8_0` (dotprod, no i8mm on the A76) is one asm block:

- **weights**: four rows interleaved four bytes at a time, as this panel
  does, but kept as nibbles. The repack XORs every byte with 0x88, so
  `sshl #4` and `and #0xF0` give `(q-8)*16` as a signed int8 directly: the
  -8 is folded into the integer, there is **no min term and no activation
  sum**, and the x16 comes back out of `scvtf ..., #4` (fixed-point convert,
  same cost as a plain one). Two ALU ops unpack 32 weights per 16-byte load.
- **tile**: 16 activation rows (our columns) x 4 weight rows, sixteen fp32
  accumulators live, four int32 sums at a time. The eight unpacked weight
  vectors are loaded and unpacked once per block and used by 16 columns.
- **activation scales**: `block_q8_0x4` interleaves four rows' fp16 `d`, one
  `ldr d` + `fcvtl` per four columns, multiplied by lane (`fmul v, d4, a.s[i]`).
- **per block per column**: 8 SDOT, 1 MOVI seed, 1 SCVTF, 1 FMUL, 1 FMLA.

Per 2048 MACs that is 128 SDOT + 8 unpack + 16 MOVI + 16 SCVTF (two slots
each, CLIMB "What one A76 core issues") + 16 FMUL + 16 FMLA + 5 FCVTL (two
each) = 226 vector slots, a bound of **18.1 MAC/cycle**. This panel's block
per 512 MACs is 32 SDOT + 4 MOVI + 4 SCVTF + 4 FMUL + 4 FMLA + **4 FMLA for
the min** = 56 slots, **18.3**. So on paper ggml's block is no better; what
it does not pay is the min, and its 16-wide tile trades our L1 weight panel
for an L1 activation tile (R15 above already says the A76 does not care which
is resident).

## Baseline (00:05-00:15, 46 C, `throttled=0x0`)

`tests/gemvbench lfm2.5-1.2b.pnf 4 5 1 128 4`, two windows: **144.4 / 145.2
GMAC/s**, i.e. 15.1 MAC/cycle a core, 47% of SDOT peak. `tests/pmu T=128
th=4`: **66.9 cycles and 164.5 instructions per 1024 MACs**, l1d refills
1.85, l2d refills 0.43, stall_backend 22.1. `tests/isabench` on this board:
`PANEL fp32 scale` (q4_1/q4_0 mix, column at a time) **16.05**, `PANEL fp32
q8_0` (the same block without the min FMLA and its scalar load) **17.62**,
`PANEL 4a rr+all` 17.68, `PANEL sdots only` 23.66.

## Hypotheses, written before the edit

| # | hypothesis |
|---|---|
| Q1 | **Fold the -8 into the integer, as ggml does, and run q4_0 through the q8_0 panel.** `pack_q40_panel` writes `q-8` (int8 in [-8, 7]) and the q8_0 panel runs it: no `pm`, no `xs` load, one FMLA fewer per block per column. isabench prices the block 16.05 -> 17.62 (+9.8%); at the 0.35-0.39 block-to-prefill rate this log has measured, predict **prefill +3 to +4%** on LFM2.5-1.2B/2.6B, decode unchanged (T = 1 and T <= 5 do not enter the panel). Arithmetic changes: `d*xd*(S - 8*Sa)` in one product where the tree has `d*xd*S + (-8d)*xs`, so paired nll |

### Q1 measured (00:10-00:50, 55-60 C, `throttled=0x0` at every run)

`tests/kcheck lfm2.5-1.2b.pnf`: 0 failures. `gemvbench` T = 128, three
alternating pairs: base 126.8 (first, cold) / 145.1 / 145.2 GMAC/s, Q1
160.1 / 160.4 / 158.5: **+10.4%**, about the isabench block's +9.8%.

The engine, `pinfer bench -c 2048 --draft 0 --no-warm`, page cache dropped
and the file read once before every run, builds alternating (2.6B with
`llama-bench -t 4 -p 512 -n 0 -r 1` in the same rotation, its GGUF dropped
and read the same way):

| file | base prefill | Q1 prefill | | llama.cpp pp512 | decode base / Q1 |
|---|---|---|---|---|---|
| lfm2.5-1.2b, n=4 | 134.35 (130.1-134.7) | **146.65** (144.5-149.0) | **+9.2%**, 4/4 | (139.0, 2026-10-04) | 17.4 / 17.5 |
| lfm2.5-2.6b, n=3 | 56.70 (56.6-56.8) | **61.50** (61.5-61.6) | **+8.5%**, 3/3 | **60.30** (60.0-60.3) | 7.8 / 7.8 |

The block-to-prefill rate is about **0.9**, not the 0.35-0.39 the asm order
change gave: what came out here was an instruction and a load per block per
column, not a reordering, and the q4_0 matrices are nearly all of these two
files' prefill. Decode does not enter the panel and did not move.

Paired nll, `ppl -c 2048 --dump-nll`, README.md and a 100 KB prose file,
4096 positions: **+0.02%, t 0.31** (the two texts alone t -0.91 and +1.45).
**Kept.**

| # | hypothesis |
|---|---|
| Q2 | **MOVI seeds in the q8_0 panel.** gcc 12.2 emits `panel_gemm_q8` round robin already, but seeds each column's chain with `mov vN.16b, v3.16b` from a zero register, four per block: the same MOVs P1 ("The q6_k prefill panel has the same seeds") took out of the q6_k panel for -2.8% of prefill on gcc 12.4, and isabench prices MOV against MOVI at 14.79 / 15.61 on the column-at-a-time block. `pn_sdot_z_lane0` at the head of each chain in `PN_PANEL_COL_Q8`, bit-exact (the int32 sum does not change). Predict q4_0 and q8_0 prefill **-1.5 to -3%**, decode flat |

### Q2 measured (00:55-01:20, 57-60 C, `throttled=0x0`)

The q8_0 panel loop goes from four `mov vN.16b, v3.16b` seeds to four
`movi`; kcheck 0 failures. `gemvbench` T = 128 on lfm2.5-1.2b, three pairs:
Q1 160.0 / 158.5 / 160.3, Q2 **163.4 / 161.0 / 163.3 GMAC/s, +1.9%**. The
engine, alternating, page cache dropped and the file read before each run:

| file | Q1 prefill | Q2 prefill | | decode |
|---|---|---|---|---|
| lfm2.5-1.2b (q4_0), n=4 | 148.35 (147.8-149.0) | **150.35** (149.8-151.3) | **+1.35%**, 4/4, every Q2 run above every Q1 run | 17.4 / 17.35 |
| smollm2-360m (q8_0), n=3 | 368.7 (368.0-369.2) | **374.7** (372.4-376.0) | **+1.6%**, 3/3 | 29.5 / 29.5 |

(base on the 360M, the same rotation: 364.8 median, its first run 311.8 an
outlier; Q1 does not touch a q8_0 file.) Bit-exact by construction. **Kept.**

| # | hypothesis |
|---|---|
| Q3 | **Eight columns per weight load in the q8_0 panel.** Without the min, the block has room the q4_1 panel did not (t7 measured widths 6 and 8 as losses *with* `m4` and the min FMLA live): eight W + d4 + eight accumulators + one column's two activation vectors and sum at a time is ~22 registers, and the eight weight loads and `d4` are paid per eight columns instead of four. Predict `gemvbench` +2 to +4%, prefill +1.5 to +3% on q4_0 and q8_0; if gcc spills, it loses, and that is the answer |

### Q3 measured: rejected

`gemvbench` T = 128, lfm2.5-1.2b, three pairs: Q2 163.9 / 159.2 / 163.3, Q3
157.7 / 153.1 / 158.0 GMAC/s, **-3.5%**. gcc 12.2 spills in the eight-column
loop (21 stack references in `panel_gemm_q8` against the prologue's handful),
and what the halved weight loads save the spills spend. t7's answer, four,
holds without the min as well. Reverted.

| # | hypothesis |
|---|---|
| Q4 | **Separate `LDR q` for the q8_0 panel's weights.** gcc 12.2 loads the eight weight vectors as three `LDP q` + two `LDR`; "The panel table re-based" priced separate LDRs at **+2.7%** of the round-robin block (17.65 -> 18.13), the half of h3 nobody took. Each load as its own non-volatile one-instruction asm with a memory operand, so gcc still places them. Bit-exact. Predict `gemvbench` +1.5 to +2.5%, prefill +1 to +2% on q4_0 and q8_0 |

### Q4 measured (01:35-02:00, 58-61 C, `throttled=0x0`)

The loop now has eight `ldr`/`ldur q` for the weights and no `ldp q`; gcc
still spreads them through the SDOTs. kcheck 0 failures. `gemvbench` T =
128, three pairs: Q2 163.4 / 160.3 / 161.6, Q4 **165.1 / 167.3 / 165.0
GMAC/s, +2.4%**. The engine, lfm2.5-1.2b, alternating, n=4: Q2 150.10
(149.2-152.0), Q4 **154.25** (151.7-154.7), **+2.8%, 4/4 pairs**; decode
17.5 / 17.5. **Kept**, at the size "The panel table re-based" priced it
(+2.7% of block): the block-to-prefill rate on these files is near 1.

### gcc 14 and clang: what the kept changes do where they were not measured

This board has gcc 12.2 only. Q1 sends q4_0 into `panel_gemm_q8`, which on
gcc 14 compiled column at a time, the order `PN_PANEL_SDOT4` exists to fix
in `panel_gemm` (+4.15% of prefill there). So under `PN_PANEL_ASM` the q8_0
panel now takes the same asm block, with the q8_0 epilogue: a gcc 14 build
gets q4_0 round robin *and* without the min, which is the pair Q1 measured
here (gcc 12 emits round robin by itself). Forced on gcc 12 with
`-DPN_PANEL_ASM=1`: kcheck 0 failures on lfm2.5-1.2b and smollm2-360m,
`pinfer logits --all` md5-identical to the shipped path, and 158.9 against
167.5 GMAC/s, the 2% gcc 12 has always lost to that asm ("gcc 12.4 against
gcc 14.2"). Q4's single LDRs are gated to gcc 12/13 (`PN_Q8_PANEL_LDR`), and
Q2's seed is `pn_sdot_z_lane0`, P1's gate. **None of this is benched on gcc
13, 14 or clang; syl-demo's gcc 14.2 should run the before/after table below
before a release relies on it.**

## Before and after, and against llama.cpp (02:20-03:40, 57-62 C, `throttled=0x0` at every run)

`main` `7701bd7` (base) against the branch (Q1 + Q2 + Q4), gcc 12.2, builds
alternating with `llama-bench -t 4 -p 512 -n 0 -r 1` (`11fe021`) in the same
rotation, the page cache dropped and the file read once before every run.
Medians, tok/s, (min-max):

| file | base prefill | branch prefill | | llama.cpp pp512 | branch vs llama.cpp | decode base / branch |
|---|---|---|---|---|---|---|
| lfm2.5-1.2b (q4_0), n=4 | 133.75 (132.7-134.1) | **153.55** (150.9-155.3) | **+14.8%** | 139.45 (139.2-140.0) | **+10.1%** | 17.4 / 17.5 |
| lfm2.5-2.6b (q4_0), n=3 | 56.70 (56.6-56.7) | **63.90** (63.6-64.2) | **+12.7%** | 60.00 (60.0-60.0) | **+6.5%** | 7.8 / 7.8 |
| lfm2.5-350m (q4_0), n=3 | 456.6 (456.1-457.7) | **514.7** (514.2-514.8) | **+12.7%** | 431.8 (430.8-432.4) | +19.2% | 52.6 / 52.6 |
| lfm2.5-230m (q4_0), n=3 | 786.0 (784.4-786.4) | **877.5** (874.6-880.5) | **+11.6%** | 687.6 (683.5-688.7) | +27.6% | 76.0 / 76.2 |
| smollm2-360m (q8_0), n=3 | 366.4 (364.7-366.4) | **381.4** (380.0-381.8) | **+4.1%** | | | 29.5 / 29.4 |
| llama-3.2-1b (q4_k), n=3 then n=4 | 130.9 / 130.95 | 130.4 / 131.1 | -0.4% / +0.1% | | | 15.0 / 15.0 |
| minicpm5-1b (q4_k), n=3 | 178.4 (177.8-178.7) | 177.7 (175.8-178.0) | -0.4%, inside spread | | | 22.0 / 21.9 |

The K-quant files run code these changes do not touch, and read level over
two windows. Decode does not enter the panel and is level on every file.

**Quality.** Q2 and Q4 are bit-exact (`pinfer logits --all` md5-identical
to Q1 on lfm2.5-1.2b). Q1, paired nll, `ppl -c 2048 --dump-nll`, base
against branch:

| file, text | positions | difference | t |
|---|---|---|---|
| lfm2.5-1.2b, README.md + 100 KB prose | 4096 | +0.02% | 0.31 |
| lfm2.5-350m, README.md | 2048 | +0.21% | 1.01 |
| lfm2.5-2.6b, 100 KB prose | 2048 | +0.08% | 0.50 |
| lfm2.5-2.6b, README.md | 2048 | **-1.19%** | **-5.66** |

Three of four inside |t| < 2; the fourth is outside it **in the branch's
favour**, spread over the text (the 20 largest of 2044 changed positions
carry 30% of it), not one flipped token. The mechanism is plausible and
partly checked: the base formed each block as `d*xd*S + (-8d)*xs`, two
terms about eight times the size of their sum, through two roundings into
the accumulator; the branch rounds the exact integer `S - 8*Sa` once. A
temporary `tests/kcheck` that printed relative RMS error against its double
reference read the branch 10-30% closer on every panel case (cols 8192, T =
64: 1.86e-7 -> 1.33e-7), and identical where the panel is not used. That is
small on synthetic rows; why it is -1.2% on one text of the 2.6B and nothing
on the other is not explained. The decode dot (`dot_q40_i8`) and
`gemm_small` still use the two-term form.

## Hypotheses, settled

| # | hypothesis | result | kept |
|---|---|---|---|
| Q1 | fold the -8 into the integer, q4_0 through the q8_0 panel | gemvbench +10.4%, prefill +9.2% (1.2B) / +8.5% (2.6B); nll above | **kept** |
| Q2 | MOVI seeds in the q8_0 panel | +1.9% panel, prefill +1.35% (1.2B), +1.6% (360M q8_0), bit-exact | **kept** |
| Q3 | eight columns per weight load | -3.5% panel, gcc 12 spills | reverted |
| Q4 | separate LDRs for the q8_0 panel's weights | +2.4% panel, prefill +2.8% (1.2B), bit-exact | **kept** (gcc 12/13) |

## Left on the table

- `PN_SMALL_T` for q4_0 was set to 5 against the old panel (2026-10-01:
  T = 5, gemm_small 91.6 ms against the panel's 98.1 on the 1.2B). The panel
  is ~14% faster now, so the crossover has likely moved to 4 or 5; it is a
  drafting (verify chunk) question, not pp512, and needs `tests/chunkbench`
  and the draft rule's cost curve re-run.
- The decode dot and `gemm_small` could fold the -8 the same way (the
  activation sum would go, a `sub` per nibble vector would come); it is the
  decode kernel, memory bound at 2 readers, and was not touched.
- The block is now 32 SDOT + 4 MOVI + 4 SCVTF + 4 FMUL + 4 FMLA, a bound of
  19.7 MAC/cycle against 17.4 measured in gemvbench (167 GMAC/s on four
  cores). What is left is the epilogue itself, which a per-32 scale on both
  operands requires, and the activation-scale layout (h5), which is a
  `kernels.h` change.

# 2026-10-05 — the q4_0 prefill branch under gcc 14.2 (syl-demo)

Board: syl-demo (Pi 5 4 GB, A76 @ 2.4 GHz), gcc 14.2.0 (Debian 14.2.0-19),
`performance` for the runs and `ondemand` put back after, desktop session
and Ollama left running (idle), `throttled=0x0` at every run, 48-66 C.
Trees: `main` `7701bd7` (A) and `climb/q40-prefill` `1b7ce3c` (B), each a
`git archive` built with the default `make`, so B's q8_0 panel takes
`PN_PANEL_SDOT4` and not Q4's LDRs (`PN_Q8_PANEL_LDR` is off under
`PN_PANEL_ASM`). Model files md5-checked against the desktop copies, one at
a time. `pinfer bench -c 2048 --draft 0 --no-warm`, page cache dropped and
the file read once before every run, every run started below 55 C, one
discarded run, then A B B A passes. Medians, tok/s, (min-max):

| file | n | main prefill | branch prefill | change | decode main / branch |
|---|---|---|---|---|---|
| lfm2.5-230m (q4_0) | 6 | 762.05 (757.1-763.9) | **814.3** (812.3-820.3) | **+6.9%**, every B above every A | 75.8 / 75.8 |
| lfm2.5-350m (q4_0) | 6 | 440.45 (423.6-443.1) | **478.8** (476.0-480.0) | **+8.7%**, every B above every A | 52.2 / 52.5 |
| lfm2.5-1.2b (q4_0) | 4 | 129.5 (128.0-130.3) | **142.95** (142.7-143.7) | **+10.4%**, every B above every A | 17.5 / 17.5 |
| smollm2-360m (q8_0) | 6 | 340.2 (337.9-342.0) | **353.25** (332.5-353.7) | **+3.8%**, 5/6 B above every A | 29.3 / 29.35 |
| minicpm5-1b (q4_k) | 4 | 175.0 (174.0-175.8) | 174.9 (169.1-175.5) | -0.1%, inside spread | 21.9 / 21.95 |

Smaller than gcc 12.2's +11.6-14.8% on the q4_0 files because gcc 14's
`main` already ran q4_0 round robin (`PN_PANEL_ASM` in `panel_gemm`): what
is left here is Q1's dropped min. The q8_0 file gains what it gained on gcc
12 (+4.1% there). The K-quant file runs code the branch does not touch.

**Correctness.** `tests/kcheck` on the B build: 0 failures bare and on
lfm2.5-230m, lfm2.5-1.2b, smollm2-360m and minicpm5-1b. Greedy (`--temp 0
-n 96`, one prose prompt) is byte-identical to A on smollm2-360m and
minicpm5-1b, and `pinfer logits --all` md5-identical on smollm2-360m: on
gcc 14 the SDOT4 q8_0 panel is bit-exact with the column form `main` ran.
On the q4_0 files greedy diverges (lfm2.5-350m at the ninth word, "ideal"
for "excellent"; lfm2.5-1.2b after ~70 words), as Q1's one-product block
must. Over 835 positions of README.md, `logits --all`, the top-1 token
differs A to B at 22 (350m) and 21 (1.2b) positions, mean |top-1 logit
change| 0.10 / 0.08. For scale, the `ref` backend (identical on A and B)
differs from A at 31 positions and from B at 30, mean 0.100 / 0.106: the
branch moves no further from `ref` than `main` sits. The paired nll above
(gcc 12, same arithmetic) stands.

**Where gcc 14 leaves something.** B rebuilt with the q8_0 panel's asm
taken out, every other line the same (C: column form, `vld1q` loads; D:
column form with Q4's single LDRs, i.e. the gcc 12 path), and B with
`PN_PANEL_ASM` undefined everywhere (N). C, D and N are md5-identical to B
in `logits --all` on lfm2.5-350m, and kcheck passes on C and D. Rotations
B C D D C B and N B B N, n=4:

| file | B (SDOT4) | C (column) | D (column + LDR) | N (no asm anywhere) |
|---|---|---|---|---|
| lfm2.5-1.2b | 143.2 (142.9-143.2) | 141.15 (139.6-141.6), -1.4% | 144.2 (143.3-144.9), +0.7% | 145.05 (143.4-145.8), +1.3% against its own B 143.25 |
| smollm2-360m | 353.15 (327.4-353.2) | 351.0 (350.0-351.6), -0.6% | 354.9 (345.8-357.6), +0.5% | 358.3 (358.1-358.7), +1.8% against its own B 351.8 |
| lfm2.5-350m | | | | 482.95 (464.9-485.0), +0.8% against its own B 478.95 |

So on gcc 14 the round-robin asm is worth more than the column form without
LDRs (+1.4% / +0.6%), but the single LDRs are worth more again: the gcc 12
path beats the asm by 0.5-0.7% (D), 0.8-1.8% in the N rotation, both near
the run-to-run spread. lfm2.5-1.2b has only q4_0 and one q8_0 tensor, so
N's further edge over D is not `panel_gemm`'s asm; it is spread or layout.
**Lead, not kept**: drop `PN_PANEL_SDOT4` from `panel_gemm_q8` and let gcc
14 take `PN_Q8_PANEL_LDR` (gate on `PN_Q6K_PANEL_MOVI` alone). It is
bit-exact, about +0.5-1.5% of q4_0 and q8_0 prefill here, and should go
through `tests/isabench` (LDR-split SDOT4 against the column form) and a
quiet-board window before it replaces the asm. The branch as it stands
loses nowhere on gcc 14 against `main`.

---

# 2026-10-05: the conv's SiLU on Qwen3.5-0.8B and 2B — the owed gate (pi5c)

`silu4` went into `pn_k_conv_silu` in the Qwen3.5-4B section (Q4), gated
by paired nll on the 4B only (t = +1.57, both SiLUs at once). On the A72,
`backend/neon` tried the same silu4 in the conv and it failed on
Qwen3.5-0.8B: +0.26%, t = +3.99 (backend/neon/CLIMB.md, "P5 measured", on
`climb/prefill-attn-a72`), so neon kept its conv on scalar `expf`. The
same check was owed here.

**Board: pi5c**, Pi 5 4 GB, gcc 12.2.0 (`-mcpu=cortex-a76`), `performance`,
0x0 and 2400 MHz at every stamp, 48-56 C. Tree `main` 0010050.

Builds, all differing only in the conv's SiLU (the SwiGLU keeps silu4):

- **main**: `silu4` (pn_k_exp4, degree-6 Taylor, reflected sigmoid).
- **exact**: the platform's scalar form, lane by lane,
  `y * (1.0f / (1.0f + expf(-y)))`, which is ref's form and what the 4B
  gate compared against.
- **exact2**: `y / (1.0f + expf(-y))`, the same `expf` with one rounding
  fewer. A null control: nobody would call it a quality change.
- **d7**: silu4 with a seventh Taylor term in its exponential, conv only.
  A probe on the board (4M points a range, error in units of
  |silu(x)| x 2^-23, against double) reads pn_k_exp4's mean signed error
  at +0.02 to +0.06 over [-20, 0] where glibc's `expf` reads 0.000, and
  silu4's at -0.02 to -0.07 over the negative half where the scalar form
  reads 0.000. The seventh term takes the exponential's bias to within
  +-0.015 and its mean |error| from 0.26 to 0.18. A bias, unlike rounding
  noise, is something a recurrence could accumulate; d7 tests that.

`pinfer ppl -c 2048 --dump-nll`, four 2048-token slices: README.md, ~120 KB
of prose (`wikiA` + `wikiB`, WikiText), `wikiB` alone, and the design brief
(`~/hill-text/brief.txt`, 197 KB). nllcmp's t, per slice:

| | file | readme | prose | wikiB | brief |
|---|---|---|---|---|---|
| main vs exact | 0.8b | -0.07 | **+3.01** | -1.03 | +1.94 |
| | 2b | +1.95 | +1.89 | -0.44 | -0.22 |
| **exact2 vs exact (null)** | 0.8b | -0.23 | **+2.88** | **-2.73** | +0.89 |
| | 2b | +1.07 | **+2.42** | **-2.37** | -0.45 |
| main vs exact2 | 0.8b | +0.17 | +0.14 | +1.80 | +0.96 |
| | 2b | +0.95 | -0.56 | +1.97 | +0.23 |
| d7 vs exact | 0.8b | +0.73 | **+2.91** | -1.60 | +1.62 |
| | 2b | +0.05 | **+2.34** | -0.21 | -0.16 |
| d7 vs main | 0.8b | +0.80 | -0.08 | -0.63 | -0.25 |
| | 2b | -1.90 | +0.48 | +0.21 | +0.06 |

Perplexity on the 0.8B prose slice: exact 12.5808, exact2 12.6155, main
12.6172, d7 12.6163.

**By the letter, main fails**: on the brief's two texts Qwen3.5-0.8B prose
reads t = +3.01 (+0.29%) and README -0.07; the 2B passes both (+1.95,
+1.89).

**The null control fails on four slices of eight**, in both directions, at
|t| 2.37-2.88. So for an ulp-level change in this op a per-slice |t| > 2 is
a draw, as the Qwen3.5-4B section found for the SwiGLU on LFM2.5, and the
one slice main fails on is the one where `exact` is the outlier (the other
three builds agree to 0.01%). It is not autocorrelation: the per-position
differences are white (lag 1-8 autocorrelation within +-0.05 on every
slice), and batch means of 32 and 128 positions give the same t. The
perturbation moves each text's mean by a real ~0.1-0.3% whose sign depends
on the text, and nllcmp's se, being within one text, cannot see across
texts.

With the eight slices as the samples (mean of the slice differences, se
from their spread, df 7):

| | mean | t |
|---|---|---|
| main vs exact | +0.089% | +1.72 |
| exact2 vs exact (null) | +0.019% | +0.27 |
| main vs exact2 | +0.070% | **+2.32** |
| d7 vs exact | +0.072% | +1.37 |
| d7 vs exact2 | +0.053% | +1.63 |
| d7 vs main | -0.017% | -0.56 |

Both vector forms sit above both scalar forms on average, by 0.05-0.09%, at
t 1.4-2.3, while the two scalar forms agree. That is weak evidence of a
small real cost, and removing the exponential's bias (d7) does not remove
it, so a more accurate silu4 is not the fix. The neon backend's +0.26% /
t 3.99 on the A72 was one text and is the same kind of single draw.

**Hypothesis C1**: put the conv back on the platform's `expf` (the exact
form, which is what neon kept). The divide can stay a vector `fdiv`, since
IEEE division gives the same bits in a lane as in a scalar register, so only
the `expf` calls go scalar. Predict decode level (the conv at T = 1 is 110k
SiLUs a token over four cores, ~0.3 ms of 54) and prefill 1-2% slower on the
0.8B and under 1% on the 2B: the exact build in a first ABBA window read
0.8B prefill 2770.9 -> 2821.9 ms (+1.8%) and 2B 6296.6 -> 6347.4 (+0.8%),
decode level.

## C1 measured: kept

The build (`silu4_libm`: `expf` lane by lane through the stack, then
`1 + e`, the `fdiv` and the multiply as vectors) gives the **same nll dump
as `exact`, md5 identical** on the 0.8B prose slice, so every `exact` row
above is its row. `tests/kcheck` on the board: 0 failures on qwen3.5-0.8b and
qwen3.5-2b. `make check` on the desktop: exit 0.

`main` (A) against C1 (B), A B B A x 3 per file, page cache dropped and the
file read before every run, every run started under 55 C,
`bench --no-warm`, 0x0 and 2400 MHz at every stamp, ms, medians of six
with the range:

| file | | main | C1 | |
|---|---|---|---|---|
| qwen3.5-0.8b | prefill 512 | 2767.1 (2757.5-2780.4) | 2780.6 (2772.8-2800.3) | **+0.49%** |
| | decode 64 | 3490.8 (3468.6-3511.2) | 3499.9 (3472.2-3540.6) | +0.26% |
| | decode (prose) | 3098.1 (3079.9-3118.5) | 3098.6 (3082.2-3132.2) | +0.02% |
| qwen3.5-2b | prefill 512 | 6304.4 (6262.9-6391.1) | 6287.4 (6278.3-6357.7) | -0.27% |
| | decode 64 | 7925.3 (7872.3-7959.9) | 7874.6 (7858.6-7943.9) | -0.64% |
| | decode (prose) | 7033.6 (6962.9-7085.8) | 7007.2 (6962.6-7053.1) | -0.37% |

In tok/s: 0.8B prefill 185.0 -> 184.1, decode 18.33 -> 18.29; 2B prefill
81.2 -> 81.4, decode 8.08 -> 8.13. The 0.8B prefill cost is real in sign
(every C1 run above the main median) but inside the 0.8% range of either
arm; everything else is noise. The vector divide is what makes it cheap: the
first `exact` build, which did the divide lane by lane as well, read +1.8%
on the 0.8B and +0.8% on the 2B prefill in its own window.

**Verdict.** By the gate's letter `main` failed (0.8B prose t = +3.01), but
the per-slice gate is a coin for this kind of change: the null control fails
it on four slices of eight. Over eight slices the vector forms read
0.05-0.09% above the scalar ones at t 1.4-2.3, and a more accurate silu4 (d7)
did not move that. C1 settles it for about half a percent of a 0.8B
prefill, so neon-dp's conv and neon's now agree: the platform's `expf` in
the conv, silu4 in the SwiGLU. The SwiGLU's silu4 is untouched here (neon's
A72 gate on it read t -0.14 on Qwen3.5-0.8B).

**For whoever gates the next transcendental change**: quote the eight-slice
table and a null control, not one nllcmp t. Two scalar forms of one SiLU
read |t| up to 2.88 against each other.

---

# 2026-10-05 — prefill attention as a register tile (pi5c, A76, gcc 12.2)

pi5c (Pi 5 4 GB, NVMe, `performance`, Ollama disabled), gcc 12.2.0 (no
`PN_PANEL_ASM`), tree `7701bd7`. The A72 side of this climb, with the
profile that started it, is in backend/neon/CLIMB.md under the same date.

The same timing build there (per-op `clock_gettime` in the arch layer
bodies, the attention item's phases on pool thread 0), `bench --no-warm
--draft 0`, `PN_BENCH_TG=1`, two 512-token prefills summed, 58 C, 0x0:

| | smollm2-135m | smollm2-360m | granite-4.0-350m | qwen3.5-0.8b |
|---|---|---|---|---|
| prefill tok/s (this build) | 922.6 | 366.9 | 381.5 | 187.2 |
| attention, ms (share of layers) | 310 (27.5%) | 548 (19.3%) | 511 (19.0%) | 171 (3.1%) |
| scores / softmax / accum, thread 0 | 153 / 38 / 112 | 271 / 67 / 197 | 235 / 63 / 200 | 83 / 6 / 76 |
| swiglu | 38 (3.4%) | 96 (3.4%) | 51 (1.9%) | 180 (3.3%) |
| gated delta / conv SiLU | | | | 521 (9.5%) / 325 (5.9%) |

Granite's attention is 7.5 GMAC a prefill; thread 0's share of the scores
half runs at 8.0 GMAC/s and of the accumulate at 9.4, 42% and 49% of one
A76's 19.2 GFMA/s. h3/h4 made the run the kernel's to traverse, but the
scores still fold every (row, position) on its own and load a query chunk
per FMA, and the accumulate at G = 8 (SmolLM2's block of eight columns)
holds 32 accumulators and spills (K1).

| | |
|---|---|
| T1 | the A72's tiles here: scores as four rows x two positions with the per-position fold kept (bit-exact), accumulate as row tiles of four x a 16-lane slice with weights by lane (bit-exact; no spill at G = 8). Predict scores -30%, accumulate -25% on SmolLM2 (block path) and Granite (G = 4), prefill +5% on SmolLM2-135M, +3% on Granite and SmolLM2-360M; decode attention no worse |

### T1 on this core: the kernels

`tests/kcheck` 0 failures (bit-exact against the per-position pair, with the
eight tile geometries added to it). A single-core instrument (a scratch
`anb.c` linking `kernels.o`, a 256-position run at head_dim 64, best of
seven, GMAC/s, `-O3 -mcpu=native`), and `tests/attnbench` for decode (one
token over a 28-layer cache read from DRAM, one thread, core-ms):

| | G 8 scores / accum | G 4 | G 3 | G 16 (64 pos) | G 4, hd 256 (64 pos) |
|---|---|---|---|---|---|
| base | 7.73 / 10.56 | 8.23 / 9.51 | 7.66 / 8.90 | 4.52 / 5.04 | 8.52 / 9.36 |
| A72 tiles (packed rows, unroll 4) | 8.11 / 10.73 | 8.14 / 10.56 | 7.70 / 9.63 | 8.05 / 10.59 | 9.04 / 10.20 |
| + the run's K converted to fp32 once, G > 4 (T1b) | **9.44** | | | **10.92** | |
| + the same for V in the accumulate (T1c) | / 10.02 | | | / 11.58 | |

The A76 sits at 8 GMAC/s, 3.4 MAC/cycle against its 8, whichever loop the
scores use, and the isabench table above says why: FCVTL issues one per two
cycles. The tile's extra FMAs per conversion buy nothing until the
conversion is shared, and T1b, which converts each K row once per call
rather than once per four-row tile, is the first thing that moves it: +17%
at G 8, +35% at G 16. T1c does not carry to the accumulate (G 8 -5%).

Decode is where the tiles lose. `attnbench`, Granite-4.0-350m's decode
geometry (28 layers, 4 kv heads, G 4, head_dim 64, 544 positions) and the
file's default (Granite 4.2-3B: 40 x 8, G 5):

| | G 4: scores / accum | G 5: scores / accum |
|---|---|---|
| base | 1.97 / 1.88 | 6.77 / 5.81 |
| A72 tiles | 1.99 / **2.44** | |
| tiles, accumulate chunk 16 / 32 / 64 / 1024 KB | / 2.13 / 2.16-2.19 / 2.20-2.22 / 2.23-2.26 | |
| T1b for every G > 4 | | **7.97-8.02** / 5.83 |
| T1b for G >= 8 only, everything else the base | 1.96 / 1.88 | 6.70 / 5.83 |

From DRAM the per-position walk streams K and V in one pass, and both the
tiled accumulate (+30%) and the converted K run (+18% at G 5) break that
stream. So what this file keeps is T1b alone, for eight rows and more: the
block of eight columns core hands a G < 4 model in a prompt chunk, and a
chunk's per-column item at G 8 (MiniCPM5); a decode token with eight query
heads per kv head is split into fours before it gets here, so no shipping
file's decode takes it. The accumulate stays the base's.

First pass, A72 tiles and T1b everywhere (A = `7701bd7`), pi5c, ending 00:43,
A B B A x 3, caches dropped and the file read before each run, every run
started under 55 C, 2400 MHz and 0x0 at every stamp, 48-64 C, prefill tok/s:

| file | A | B | | decode A | B |
|---|---|---|---|---|---|
| smollm2-135m | 907.2-914.0 | 932.8-938.8 | +2.8% | 75.2 | 75.2 |
| smollm2-360m | 365.2-367.4 | 371.9-373.8 | +1.8% | 29.45 | 29.35 |
| granite-4.0-350m | 372.0-379.0 | 383.8-386.5 | +2.0% | 41.7 | **41.35 (-0.8%)** |
| qwen3.5-0.8b | 177.1-185.7 | 188.0-189.2 | +1.8% | 18.3 | 18.35 |

Granite's decode loss is the tiled accumulate above; that window is why the
kept form is T1b at G >= 8 and nothing else.

The kept form against a control: `ctl` is this tree with the base's
`backend/neon-dp/kernels.c` (its text is 526,870 bytes, the base binary's
size to the byte), B is T1b at G >= 8 alone. pi5c, ending 01:07, A B B A x 3,
the same protocol, 49-63 C, 0x0, 2400 MHz:

| file | prefill ctl (6) | B (6) | | decode ctl | B |
|---|---|---|---|---|---|
| smollm2-135m | 902.5-916.4, med 912.9 | 930.5-938.6, med 937.4 | **+2.7%** | 75.15 | 75.35 |
| granite-4.0-350m (G 4: no line of its path changed) | 372.9-377.4, med 375.5 | 379.6-387.4, med 386.2 | +2.8% | 41.7 | 41.5 (-0.5%) |

Granite takes none of the new code: G = 4 returns into the same body before
anything added here. But adding `scores_n_tiled` changed what gcc 12 made of
`pn_k_attn_scores_n` around it (its `.constprop.0` clone, which served the
block's one-position triangle calls, is gone, and the function is 596 bytes
shorter), and Granite's prefill and decode both moved, consistently, by
more than their spread. `tests/attnbench` at Granite's decode geometry reads
1.96 / 1.88 ms of scores / accumulate in both builds, so the attention
kernels themselves did not change speed; this is the layout effect the
Llama section's P3 measured at +1.5% in one link and -0.6% in another, here
on a file whose code did not change. SmolLM2-135M's +2.7% is therefore
read as T1b's with the same caveat. It is about what the timing build
predicts: thread 0's scores over the two prefills 152.5 -> 128.6 ms (that
build had T1b for G > 4 and the tiled accumulate; the accumulate moved
111.3 -> 111.9), 24 ms of the 1125 ms of layer time, 2.1%.

The whole tree on this board (A = `7701bd7`, B = this file's T1b at G >= 8
plus the neon backend's changes, which this build does not compile), pi5c,
ending 01:22, A B B A x 2, 48-64 C, 0x0, 2400 MHz:

| file | prefill A (4) | B (4) | | decode A | B |
|---|---|---|---|---|---|
| smollm2-135m | 911.1-913.5 | 935.6-941.1 | +2.9% | 75.15 | 75.35 |
| smollm2-360m | 365.2-366.4 | 372.7-374.6 | +2.1% | 29.45 | 29.35 |
| qwen3.5-0.8b (no new code taken) | 185.0-185.5 | 189.2-189.9 | +2.2% | 18.3 | 18.2 |
| llama-3.2-1b (none) | 130.3-131.4 | 130.8-132.0 | +0.3% | 15.05 | 15.0 |
| minicpm5-1b (G 8, head_dim 128) | 178.3-179.0 | 178.6-179.0 | 0.0% | 22.1 | **21.8 (-1.4%)** |

MiniCPM5's prefill took the tile at head_dim 128 and did not move, and the
single-core instrument says why: the base's literal head_dim-128 body
already runs 10.2 GMAC/s at G 8 and the tile 10.4 (at 256, 11.1 against
10.6). Its decode, which takes none of the new code, lost 1.4%, and Qwen3.5,
which takes none either, gained 2.2%: the layout effect again, both signs
in one window. **Kept: T1b at head_dim 64 only** (SmolLM2, LFM2.5), which
is where the instrument says it pays. The final form's own window is below.

The kept form (T1b at head_dim 64 and G >= 8), A = `7701bd7`, pi5c, ending
02:29, A B B A x 2, 52-64 C, 0x0, 2400 MHz, medians of four:

| file | prefill A | B | | decode A | B |
|---|---|---|---|---|---|
| smollm2-135m | 912.0 (910.2-915.7) | 935.1 (918.0-938.6) | **+2.5%** | 75.15 | 75.25 |
| smollm2-360m | 366.3 (365.4-367.3) | 371.4 (370.5-371.9) | **+1.4%** | 29.5 | 29.5 |
| lfm2.5-350m (G 2: its attention layers take it) | 457.3 (455.8-457.9) | 459.7 (458.9-460.5) | +0.5% | 52.65 | 52.45 |
| granite-4.0-350m (none) | 377.1 | 376.8 | 0.0% | 41.7 | 41.7 |
| minicpm5-1b (none) | 178.5 | 178.3 | -0.1% | 22.1 | 22.05 |

The two controls are flat this time, prefill and decode. Logits
(`pinfer logits --all --json`, a 24-token prompt) hash the same as the
base's on SmolLM2-135M, LFM2.5-350M and MiniCPM5-1B; `tests/kcheck` 0
failures.

## Verdicts

- **T1b kept, at head_dim 64 and eight rows or more**: +2.5% / +1.4% prefill
  on SmolLM2-135M / 360M, +0.5% on LFM2.5-350M, nothing lost on decode or on
  the files it does not touch. Bit-exact.
- **Rejected on this core**: the A72's tiled accumulate (+30% slower from
  DRAM at decode; +11% from L1 is not worth a decode loss), T1b for G 5-7
  (+18% slower at Granite 4.2-3B's decode), T1b at head_dim 128 and 256
  (+1.6% and -5%), T1c (V converted once: -5% at G 8).
- **Not built, priced**: `PN_ATTN_CB` 16 and the block gate at G <= 4 (so
  Granite's prompt chunks take the block with T1b): in the timing build
  SmolLM2-135M's scores 128.7 -> 117.0 ms with CB 16 and Granite's 236 -> 192
  with both, each about +1% of prefill in a single run. Both are core's,
  shared with the A72, where neither moves the kernel (G 16 3.58 against
  G 8 3.57 GMAC/s), so they would want a backend answer; under 1.5% is
  under what this compiler's layout moves a prefill by itself.
- What bounds A76 prefill attention is the FCVTL. The lever left is sharing
  a K or V conversion across the columns and heads that read it, which needs
  either a new entry point taking fp32 K/V or the caller converting a head's
  cache run once per chunk: a kernels.h change. If it let the scores and
  the accumulate run at the FMA bound (about twice their rate now), it would
  be worth roughly 10% of SmolLM2-135M's prefill (attention is 26% of it);
  an estimate from the issue count, not a measurement. Not built here.

---

# 2026-10-05 — decode attention split by position: the Pi 5 rows

Not a climb of this file; recorded here because it settles c9 / h7 and
the "decode attention for G <= 4" item priced above. The change is in
`core/forward.c` (`attn_decode_worker`) and its log, with the hypotheses,
the bit-exactness evidence and the Pi 400 / Pi 3 rows, is
backend/neon/CLIMB.md, 2026-10-05.

At T = 1, where the kv heads do not split evenly over the pool, every thread
scores a slice of the positions for every kv head at the whole G, the rows'
softmaxes are dealt out, and every thread accumulates a run of 16-wide
head_dim slices, with an in-job spin barrier (`pn_pool_sync`) between the
three. Bit-exact: decode logits md5-identical to `7701bd7` at 3 and 4
threads here (SmolLM2-135M, 360M, MiniCPM5-1B, Spark-X2.5-1.7B), `kcheck`
0 failures.

pi5-8gb, 2400 MHz, gcc 12.2, `performance`; caches dropped and the file
read before every run, `--no-warm --draft 0`, A B B A x 3, decode ms for 64
tokens, medians [range]:

| file | pp | 7701bd7 | position split | |
|---|---|---|---|---|
| smollm2-135m (3 kv heads) | 8 | 732.9 [732.5-733.8] | 730.1 [727.1-782.4] | level |
| smollm2-135m | 512 | 853.3 [851.6-930.6] | 802.5 [801.8-805.9] | **-6.0%** |
| smollm2-360m (5 kv heads) | 512 | 2167.8 [2165-2176] | 2090.4 [2080-2103] | **-3.6%** |
| smollm2-135m | 2000 | 1197.0 [1194-1203] | 1037.2 [1030-1040] | **-13.4%** |
| smollm2-360m | 2000 | 2790.5 [2780-2808] | 2514.2 [2507-2565] | **-9.9%** |
| minicpm5-1b (head split kept) | 512 | 2906.5 | 2900.0 | control |
| granite-4.0-350m (head split kept) | 512 | 1536.3 | 1537.1 | control |

A second window, `e40d88e` against `e40d88e` + the split (`e40d88e` does not
change this backend's decode attention), read -5.5% / -3.5% at 512 and
-13.5% / -8.6% at 2000. MiniCPM5-1B keeps the head split by rule (its four
G = 4 items already fill four threads; by position it was 2-3% slower on
the Pi 400 at 2000). Whether the G 8 conversion amortisation priced above
(0.3 ms of a 46 ms token) would pay on this core was not measured: the rule
sends MiniCPM5 to the head split on every backend.

---

# 2026-10-08 — tanh-GELU for EmbeddingGemma 2

pi5c (Pi 5 4 GB, NVMe, gcc 12.2, `performance`, throttled 0x0), tree
`gemma4` 9c66f2b. File: EmbeddingGemma 2 at `--type q8_0 --embed q6_k`
(266.4 MB). Workload: `pinfer embed --file` over examples/rag.py's 20
passages with the document prompt, 517 tokens; page cache dropped, one
discarded run, then seven timed runs, median of the ms `pinfer embed`
prints (embedding only, load excluded).

Gemma's MLP and its per-layer-embedding gate are GeGLU with the *tanh*
GELU (`gelu_pytorch_tanh`), which core/forward.c had as a plain-C loop on
`tanhf`. Pricing it first, the s3b way: the GELU factor replaced by the
identity (wrong answers, timing only):

| build | median ms | tok/s |
|---|---|---|
| base (scalar `tanhf`) | 975.3 [973.2-980.6] | 530 |
| identity GELU (ceiling) | 735.6 [733.4-737.9] | 703 |

**The tanh-GELU is 25% of an embedding on this board** (240 ms of 975) —
12.6M elements per 517 tokens (24 layers x (2048 MLP + 512 PLE) wide), about
19 ns each on one core. Unlike Spark's erf GeGLU (s3b: under 1%), this is
worth a kernel: the body is 270M parameters spread thin, so the
elementwise work is a large share.

| # | hypothesis | result | kept |
|---|---|---|---|
| t1 | `pn_k_geglu_tanh` as a kernel, through the identity 0.5(1 + tanh u) = sigmoid(2u): x*sigmoid(z) with z = x(c1 + c2 x^2), on silu4's reflected sigmoid and pn_k_exp4 — one exponential, one divide, no tanh. Error against ref (`tanhf`) a few ulp of x*b (ref's own 1 + tanh cancels for u < 0, so the sigmoid form is if anything the more accurate one); gate is kcheck's bound plus paired vectors (tests/stsbcheck.py --retrieval, tests/embedcheck.py) against the scalar build. | **977.7 / 974.5 -> 750.8 / 752.6 ms** (two windows, base then t1, cache dropped before each five), **530 -> 688 tok/s, -23%**; the identity ceiling was 735.6, so 94% of the prize. `tests/kcheck`: 5.2e-9 of x*b/2 on 2048 random activations, 3.4e-11 on the specials (bound 6e-7), split-exact. Vectors: with `PN_NO_I8=1` the old and new builds agree to cosine 1.0000000 on the 20 passages; with int8 activations (the shipping path) 0.99968, which is a re-draw of activation rounding, not GELU error - q8_0 against fp32 is the same size. Paired against the fp32 checkpoint (`stsbcheck --retrieval`, --tie 0.005, avx2, same arithmetic): top-1 = fp32 on 100% of 309 queries before and after, min cosine 0.99899 -> 0.99908, flipped 0.001% -> 0.000%; STS-B with the STS prompt, 0.00% flipped both. pi5c and pi4b give identical vectors. | **kept** |

---

# 2026-10-08 — Gemma 4 E2B: the two-stage head under the softcap, and the softcap as a kernel

pi5c (Pi 5 4 GB, NVMe, gcc 12.2, `performance`, throttled 0x0), branch
`gemma4-chat` 5ed3407. File: Gemma 4 E2B as built on 5ed3407's ladder
(`e2b-q4_k.pnf`, 2854 MB, 1533 MB streamed a token; the head is the tied
262144 x 1536 embedding at q6_k, 330 MB). E2B multiplies every logit
through `30 * tanh(logit / 30)` after the head (core/head.c, `pn_softcap`).

## The two-stage head's thresholds on capped logits

The head's two guards are in logit units: the 12-logit gap between the
weakest admitted sketch score and the best exact logit, and the tail
weight at the sampler's temperature. The cap is monotone, so the gap guard
keeps its meaning in raw units - it bounds the sketch's error, which is
raw - and moves no row across the cutoff. The tail guard reads the
distribution the sampler reads, so it now weighs the histogram's bin
centres and the best logit after the cap. The agreement gate as on
2026-10-02 (twenty prompts, 200 tokens, greedy and at the file's own
sampling - temperature 1.0, top_p 0.95, top_k 64 - seed = prompt number,
`PN_HEAD=exact` against the two stages, desktop avx2):

| tail guard weighs | identical answers | heads through the shortlist |
|---|---|---|
| capped logits (kept) | **40 / 40** | 5265 / 5266 |
| raw logits (control) | 40 / 40 | 5266 / 5266 |

So the thresholds hold under the cap; the head stays on for this file. On
pi5c `bench` decodes the prose line through the shortlist on 64 of 64
tokens, 0 sent back: 8.2 -> 9.0 tok/s (7818.6 -> 7143.8 ms), the sketch 111
MB, built in 191 ms.

## Pricing the softcap

`tanhf` on one A76 core, gcc 12.2, a 262144-logit vector: 6.06 ms, 23 ns a
logit. Spread over the pool by `pn_parallel_for` it is still on every
token. One binary, the cap skipped under an environment variable (wrong
answers, timing only), A B B A x 3, `bench --no-warm --draft 0`, ms per 64
decoded tokens:

| | decode, median of 6 | range | prose line |
|---|---|---|---|
| A: with the cap | 7835.0 | 7813.3-7900.4 | 7164.3 |
| B: cap skipped | 7695.9 | 7676.2-7710.1 | 7011.5 |

**2.2 ms a token, 1.8% of decode (2.1% of the prose line)**; every B run
under every A run, against a 1.1% spread within A.

| # | hypothesis | result | kept |
|---|---|---|---|
| s1 | `pn_k_softcap` as a kernel: cap * tanh(x / cap) as cap * sign(u) * (1 - e) / (1 + e), e = pn_k_exp4(-2\|u\|), one exponential and one divide a lane, as `pn_k_geglu_tanh` already has. ref keeps the scalar `tanhf`. Near u = 0 the 1 - e cancels: an absolute error of about cap x 2e-7 (6e-6 of a logit at cap 30), far under any gap a sampler reads. Predict decode -1.5 to -1.8% (most of the 2.2 ms; the vector form is ~10x the scalar), prefill level. Gate: kcheck bound, the head agreement gate, and paired nll on the eight E2B transcripts with a null control. | Measured against a control built from the same tree with the scalar loop back in `cap_range`, A B B A x 3 on pi5c, medians of six: **decode 7815.6 -> 7718.9 ms (-1.24%)**, prose line 7156.5 -> 7048.9 (-1.50%), every kernel run under every control run; prefill 8391.8 -> 8394.7, level. 1.5 of the 2.2 ms priced (68%). `tests/kcheck` 4.76e-7 of the answer at worst, split-exact, on neon-dp (pi5c), neon (pi4b) and avx2; the odd series takes the region below \|u\| = 1/8 where 1 - e would cancel. Paired nll, the eight E2B transcripts, the shipping file, desktop avx2 (same form as here): kernel against scalar `tanhf` +1.6e-8 nats a token (t over slices 3.78), the null - `tanh` in double against `tanhf` - -3.1e-9 (t -1.00); no position moves by more than 5e-6 nats, which is the dump's own resolution. | **kept** |

---

# 2026-10-09 — one order: decode, verify chunk and panel agree bit for bit

pi5c (Pi 5 4 GB, NVMe, gcc 12.2, `performance`), tree `int8-exact-ndp` on
`9a462cb`. A desktop serve of Gemma 4 E2B answered the same greedy request
differently cold and warm: a warm request re-forwards the last prompt token
at T = 1 through the decode dot, a cold one computes it in the prefill
panel, and the two added the same exact integer block sums in different
float orders (the decode dot four blocks to the four lanes, folded at the
end of the row; the panel one chain a row). backend/ref now spells out one
order with explicit fmaf (one accumulator a row from +0, blocks ascending,
the per-type block forms the panels already had), and `tests/kcheck
--exact` holds every path to it bit for bit.

What differed on this backend before (`kcheck --exact-report` on `9a462cb`,
13 rows, the new ref): every panel row matched ref; T = 1 decode, the
gemm_small verify kernel (q8_0, q4_1, q4_0 up to T = 5), the PN_KDOT_T
decode-per-column path (q4_k, q6_k up to T = 3), the rows a split leaves
after the panels and `dot_q6k_unpacked` did not, all five types.

| # | hypothesis | result | kept |
|---|---|---|---|
| o1 | Decode in the chain order at no cost: four rows at a time, each row's integer work as before (one row, one stream - the row hole), its per-block terms (d*xd, sum, min; q6_k's run pair) stored four blocks to a vector in scratch, then LD4 de-interleaves four rows' tiles so a register holds one block of four rows and the chain runs a row to a lane. Short chunks run the same kernel per column, four rows at a time, so a column's answer does not depend on T. Predict decode within the spread on the q4_0/q4_k/q8_0 files (two readers are DRAM-bound there with ALU to spare), q6_k at risk (arithmetic-bound at two readers, +1 store and +1 LD4 per four blocks); prefill unchanged (panels untouched). | kcheck --exact 0 differences first time. A B B A x 3, decode ms medians: lfm2.5-1.2b 3655 -> 3688 (+0.9%), smollm2-360m 2095 -> 2099 (+0.2%), **llama-3.2-1b 4229 -> 4910 (+16%), minicpm5-1b 2910 -> 3375 (+16%)**; prefill level. A scratch gemv bench (pn_k_gemm_i8 at T = 1 over 400 MB of random rows, the board's two readers; `gb` below) says why: q4_k 13.46 -> 11.83 GB/s, q6_k 13.47 -> 11.74, and one core over an L1-resident row 78.5 -> 88.4 and 117.5 -> 135.1 ns per thousand weights. The A76 decode kernels sit 5-7% inside the DRAM edge at two readers (one core does 6.9-7.2 GB/s of the 6.7 each reader needs); anything that costs the dot that much ALU shows up whole. | first version |
| o2 | Rows in the lanes from the start for the K-quants: four rows walked side by side, each row's SDOT chains as before, the activation loaded once for four rows, pn_fold4 across the four rows' chains putting each sub-block's four sums in the lanes; the header fields transposed as bytes (eight zips for sixteen fields of four rows). No stores, no transposes of sums. | One core, L1: q4_k **75.6** ns/kweight against main's 78.5, cheaper than the one-row kernel. But four streams: two readers 9.99 GB/s at cols 2048. Software prefetch of the next group's rows (PRFM, one group ahead, per row): 2048 **12.9**, 8192 **10.5** against main 13.3 / 13.2; L2 target, streaming hint, in-row distances 256-2048, a sequential pull of the next group (PRFM or demand loads), and quarter-spaced row groups (each stream continuous across rows) all 8.4-12.8. One reader is fine at every width (8192: 7.34 against main's 6.97 GB/s), so it is two readers' eight streams the memory system does not take. q6_k this way: L1 135 ns/kw. | rejected |
| o3 | q6_k's row pass cheaper than the one-row kernel's epilogue: fold each block's first runs (0 2 4 6) into one vector and its second runs (1 3 5 7) into another, with the bias table and the scales (one TBL on the int8 scales) built in that order, so a half is one FMUL and one FMLA of pairs and one store - against the old two ZIPs, two FMULs, two FMLAs. And four LD1 + eight TRN instead of LD4. | q6_k two readers 11.6 -> **12.66** (2048) / 12.40 (8192) against main 13.45 / 13.26; L1 122.0 ns/kw (LD4) -> 121.1 (LD1+TRN) against 117.5. The row pass alone (chain skipped, timing only) is 119.6, already main's whole kernel: the stores cost what the FMAs they replace did. | kept |
| o4 | q4_k: the row pass stores only the eight sub-block sums and a 16-byte copy of the header; the chain pass builds (d*sc)*xd and dmin*m for four rows at once from the header copies (byte transpose, then the one-row widening field by field) and runs the chain. | L1 87.6 -> **81.0** ns/kw (main 78.5), two readers 12.48 / 12.12 GB/s (main 13.48 / 13.32). Reading the headers back out of the rows themselves instead of a copy: 11.47. Interleaving a quarter of the chain after each of the next group's row passes, so that no stretch is without weight reads: 10.6 / 11.2, worse - rejected. | kept |
| o5 | Spell the four row passes with a literal row index rather than a loop over r. | q4_k two readers 10.75 -> **12.13** (2048), same instructions in a different shape; the build-to-build swing on this edge is several percent, which is why every row here is a measured build and not an inference. | kept |
| o6 | PN_SMALL_T, PN_KDOT_T re-picked now that every path is exact and the short path is the decode kernel per column (gemm_small, which summed in its own order, is gone). tests/chunkbench plain column, ms, short / panel. | LFM2.5-1.2B (q4_0): T=2 60.3 / 70.9, T=3 73.5 / 75.8, T=4 90.6 / 76.5, T=5 111.5 / 80.8 -> **PN_SMALL_T 5 -> 3**. Llama-3.2-1B (q4_k): T=2 70.4 / 93.5, T=3 89.2 / 99.4, T=4 100.7 / 101.0 -> PN_KDOT_T stays 3. Against main (gemm_small): q4_0 T=2 57.6 -> 60.3 (+4.7%), T=3 60.8 -> 73.5 (+21%), T=4 69.3 -> 76.5 (+10%), T=5 79.2 -> 80.8 (+2%), T >= 6 level; q4_k file T=2 68.4 -> 70.4 (+3%), T=3 85.8 -> 89.2 (+4%), T=4-8 4-8% faster. | kept |

The tree as committed against main, pi5c, ending 04:20, A B B A x 3, caches
dropped and the file read before each run, every run started under 55 C,
0x0 and 2400 MHz at every stamp, `bench --no-warm --draft 0`, medians of six:

| file | decode ms A | B | | prefill tok/s A | B |
|---|---|---|---|---|---|
| llama-3.2-1b (q4_k, q6_k head) | 4242 (4233-4329) | 4648 (4637-4684) | **+9.6%** | 130.8 | 133.1 |
| minicpm5-1b (q6_k) | 2903 (2885-2934) | 3273 (3260-3312) | **+12.8%** | 178.4 | 178.2 |
| lfm2.5-1.2b (q4_0) | 3672 (3644-3688) | 3705 (3693-3717) | +0.9% | 154.0 | 154.0 |
| smollm2-360m (q8_0) | 2087 (2077-2105) | 2094 (2081-2126) | +0.4% (spread) | 387.2 | 387.6 |

Three readers do not buy it back: minicpm5-1b decode, PN_GEMV_THREADS=3,
3127 / 3123 ms against main's 2911 / 2925 at two (main at three 3094 /
3076). `tests/kcheck --exact` 0 differences; full kcheck 0 failures, and on
lfm2.5-1.2b, llama-3.2-1b, minicpm5-1b and smollm2-360m.

So on this board exact agreement is free for q8_0 and q4_0 (inside or at the
spread) and is not for the K-quants: q4_k decode about -9% and q6_k -11 to
-13% of tok/s, prefill level. What is left is structural. The one-row kernel
adds a row's blocks four to a vector and folds the lanes at the end; the
order ref and the panels fix is one serial chain a row, so decode has to put
rows in the lanes, and every way of doing that measured here costs either
ALU (stores and transposes: o1, o3, o4) or the single weight stream (o2),
on a kernel that had 5-7% of slack. The way back would be the other order:
a row's blocks into four accumulators by block mod 4, folded (l0+l1)+(l2+l3)
at the end, which the decode kernels already do, and four accumulators per
column in the panels instead of one - a ref and kcheck change, and a panel
cost (register pressure: sixteen accumulators beside eight weight vectors,
and the gcc 14 asm panel) that has not been measured.

`gb`, the scratch bench (not in the tree): pn_k_gemm_i8 at T = 1 linked
against the tree's objects, random rows with sane fp16 scales, best of three
or five; `gb TYPE COLS 0.1 1 N` is one core on an L1-resident row, `gb TYPE
COLS 400 2 N` two readers over 400 MB with mm_worker's split.

Not merged (2026-10-09): main keeps this backend's old decode kernels, and
`tests/kcheck` reports this backend's differences from ref without failing
on them (`exact_exempt`) until the climb below closes the gap. The exact
kernels measured above are on branch `int8-exact`.

---

# 2026-10-09 — one order, second round: two rows, two lanes

pi5c, tree `int8-climb` on `6f0d591` (int8-exact-a: this backend still
main's kernels, exempt in kcheck). The first round (above) found the A76's
two decode readers 5-7% inside the DRAM edge, so the chain's own arithmetic
shows whole, and rows read side by side (o2: four rows, eight streams on
two readers) lose the memory system. Two forms are on the table:

- **neon's form** (backend/neon, kept there at level on the A72 and A53):
  one row, one stream, each 4-block group's terms into a scalar chain
  issued during the next group. It differs from o4's rejected "a quarter of
  the chain after each of the next group's row passes" in that nothing is
  stored and reloaded - the chain reads registers the group just made - but
  it does not differ in the budget. Priced here before building it: q4_k's
  chain is two dependent FMLAs a sub-block, sixteen a 144-byte super-block,
  64 cycles of latency at 4 a FMLA, where a reader has to clear a
  super-block in ~52 cycles (6.7 GB/s at 2.4 GHz); and 16 FMLA + 8 EXT a
  super-block against main's 4 vector FMAs is ~+25% of the dot's issue on a
  kernel with 5-7% slack. So it is predicted to lose on q4_k by more than
  the first round did, and is not built first.
- **two rows per reader, a row to a lane of a 64-bit vector** (two streams a
  reader, four in all, where o2 had eight). The chain covers two rows, so
  its latency is 64 cycles per 288 bytes, inside the budget. The integer
  work stays the one-row kernel's, with each group's two rows folded
  together by the same three ADDPs main spends on four blocks of one row
  (lanes come out [A j, B j, A j+1, B j+1], the chain's own layout), the
  activation loaded once for the two rows, and q4_k's header fields read
  for both rows by one TBL2 sequence per field set, so they arrive
  interleaved the same way and need no zips.

| # | hypothesis |
|---|---|
| p1 | **q4_k two rows a reader** as above. Count against main per row and super-block: header unpack, widening, the three scale multiplies, folds and converts the same; the chain 8 two-lane FMLAs a row where main had 4 four-lane ones (+4); 4 activation loads saved. Predict the dot level with main out of L1 and decode within the spread if the Pi 5 takes four streams on two readers - the thing o2 did not test |
| p1 measured | `gb` (the first round's scratch bench), q4_k: one core over an L1-resident row **92.7** ns/kweight against main's 78.5 (+18%, the count predicted level: the two TBL2 field sets, four ZIPs of xd and the sixteen two-lane chain steps cost more than the four activation loads they save), two readers over 400 MB **9.99 / 9.65 GB/s** at 2048 / 8192 against main's 12.6 / 12.5. Four streams on two readers are not the problem the ALU is: one core's 6.07 GB/s out of L1 is already under the 6.3 a reader needs. Rejected |
| p2 | **neon's form** on the SDOT kernels, despite the price above, because it is the form that was asked for and its prediction should be measured: main's one-row q4_k and q6_k dots unchanged up to the end of a super-block, then the previous super-block's terms into one scalar chain (FMLA by element, P/M rotated by EXT; q6_k's runs folded even/odd so each block's pair is one FMUL+FMLA and the chain one FMLA a block). Predict q4_k worse than the first round (chain-bound, 64 cycles a super-block), q6_k possibly level (eight chain FMLAs a 210-byte super-block) |
| p2 measured | `kcheck --exact` clean on both types' T = 1. `gb`, against main: **q4_k** one core L1 **101.7** ns/kweight against 78.5 (+30%), two readers **10.6** GB/s against 12.5 (-16%); **q6_k** L1 **132.7 / 137.1** against 117.5 / 122.9 (2048 / 8192, +13%), two readers **11.75** against 12.8-12.9 (-8.5%). As priced: on this core the chain is not free in either form, because the A76's two readers need ~6.5 GB/s each and main's one-row dots clear 7.0-7.2 out of L1, so the 13-30% of issue a scalar chain adds has nowhere to go. Rejected |

So the second round ends where the first did. The order ref fixes - one
serial chain a row - costs the A76 decode dot more issue than its 5-7% of
slack in every form tried: rows in lanes (stores and transposes, o1/o3/o4;
four rows side by side, o2; two rows, p1) and one row with a scalar chain
(p2, backend/neon's form). q8_0 and q4_0 were level in the first round (o1)
and would be again; q4_k and q6_k are the files that carry the loss
(llama-3.2-1b -9.6%, minicpm5-1b -12.8% in the first round's engine table).
The kernels of p1 and p2 are not in the tree; this backend stays exempt.

### The fallback: a prompt in the panel's order (2026-10-09)

What the user approved for a backend whose decode cannot take ref's order
for free: every prompt matmul goes through `pn_k_gemm_i8_panel` (new in
kernels.h) - this backend's prefill panel at every T, T = 1 included, with
prefill's row split - so a prompt position is the same bits cold, in a
prefill chunk, and warm, re-forwarded alone after a prefix reuse. Decode,
verify chunks and the head keep their kernels (`pn_ctx.panel_order`, set by
`pn_gen_prompt`). kcheck holds every backend's panel entry to
T-independence (`prompt order: 0`), exemption or not.

pi5c, `pinfer serve`, a fresh server per binary, three prompts each cold
(after a different prompt) then warm, 8 tokens, A = main, B = fallback,
alternating rounds, medians of 12 (Llama) and 6 (E2B), ms:

| file | cold prefill A / B | warm prefill A / B | decode ms/token A / B |
|---|---|---|---|
| llama-3.2-1b | 293 / 295 | **58 / 100** | 53.3 / 52.7 |
| gemma-4-e2b | 592.5 / 663.5 | **126.5 / 246** | 127.6 / 127.2 |

So a warm request pays about one more decode step's worth (+42 ms Llama,
+120 ms E2B): its re-forwarded token runs the panel's repack of every
weight for one column. A cold E2B request pays +70 ms because its prompt
ends in a short chunk (serve forwards the generation-prompt tail after its
snapshot point separately) that now takes the panel instead of gemm_small /
the K-quant dots. `pinfer bench` (no prompt flag) A B B A x 2, decode tok/s:
llama 15.0 / 14.9-15.1, minicpm5-1b 21.9-22.1 / 21.9, lfm2.5-1.2b 17.1-17.5
/ 17.1-17.5, prefill level. Cold == warm logprobs identical on Llama-3.2-1B
and Gemma 4 E2B (48 tokens, top 5), where main differed.

A cheaper short-T path exists if the cost matters: the first round's exact
per-column kernels (branch `int8-exact`, e5f21c0, 10-16% over decode a
column) as the panel entry's T <= 3 path would make a warm request ~+10%
of one step instead of ~+80-95%.

---

# 2026-10-09 — the prompt's short chunks off the panel, still in its order (pi5c)

pi5c (Pi 5 4 GB, NVMe, gcc 12.2, `performance`), tree `exact-small` on main
`eb50e12`. Since the fallback above, every prompt matmul goes through
`pn_k_gemm_i8_panel`, so a warm request's one re-forwarded token and a cold
request's short tail chunk pay the panel's repack of every weight for one to
three columns: Llama-3.2-1B warm 58 -> 100 ms, Gemma 4 E2B warm 126.5 -> 246,
E2B cold 592.5 -> 663.5.

| # | hypothesis |
|---|---|
| s1 | **The first round's exact kernels as the panel entry's short path.** Bring back o1/o3/o4/o5's row passes and chain (branch `int8-exact-ndp`, e65f5b0: four rows a group, each row's integer work as decode does it, its per-block terms stored and the chain run a row to a lane), as new code beside main's decode kernels, which stay. `pn_k_gemm_i8_panel` at T <= PN_PROMPT_T runs them over the whole groups of four from r0 - exactly the rows the panel would pack - and leaves the at most three rows after them to the panel's own leftover code, so every row computes what the panel computes for it at any T and kcheck's prompt-order check needs nothing new. q6_k's activation bias in that path is the chain's even-runs-first order (o3), a copy of the table, so main's decode bias is untouched. Predict: a warm request about one decode step plus the 10-16% the chain cost decode in the first round (Llama warm ~60-65 ms, E2B ~135-145), E2B's cold tail chunk back near main's 592.5, decode and prefill level (neither path is touched); the crossover where the panel wins again near T = 3-4, as o6 found for the chain against the panel |
| s1 measured | `kcheck` prompt order 0 first time, synthetic and on llama-3.2-1b, minicpm5-1b, lfm2.5-1.2b, smollm2-360m; cold == warm logprobs on Llama-3.2-1B and Gemma 4 E2B (coldwarm, 48 tokens, top 5). `pinfer serve`, three prompts each cold (after a different prompt) then warm, 8 tokens, fresh server per binary, alternating rounds, medians of 12, A = main, B = s1, ms: Llama-3.2-1B warm **92.5 -> 67.0** (A's range 92-95, B's 66-67), cold 283 / 285; E2B warm **221.5 -> 153.0**, cold **627 -> 588.5**; decode ms/token level (53.0 / 52.9, 126.4 / 127.6). Short of the prediction on warm: the re-forwarded token runs on all four cores, where decode takes two readers. Kept |
| s2 | **The warm token on decode's readers.** pn_matmul gives a prompt position prefill's split at every T, because which rows land in a panel is part of what it computes. But every boundary of either split is a multiple of four (per and the claims are rounded to four), which is this backend's panel, so the partition is the same under decode's two readers and claims; avx2's eight-row panel gets an identical split anyway (its gemv readers are the pool, no claims), and ref and neon are one order everywhere. So T = 1 can take decode's split whatever panel_order says. Predict warm a few ms closer to main's 58 / 126.5, cold untouched |
| s2 measured | Same harness, B = s1, C = s1 with s2 (an env switch for the A/B, then made unconditional): Llama-3.2-1B warm **66.0 -> 63.0** (66-67 / 63-64); E2B warm **153.0 -> 133.0** (153-155 / 133-135), cold 588 / 586. Cold == warm still holds (coldwarm on Llama). Kept, as a core change (core/forward.c), with tests/detcheck.py as the thing that breaks if a later split stops putting the same rows in panels |
| s3 | **Where the chain stops paying.** One prompt forward at position 256 with panel_order set, T = 1..8 (a scratch bench, pbench: pn_forward under `panel_order = 1`, medians of 15), PN_PROMPT_T = 0 (panel always) against 8 (chain always), P C C P. Predict the crossover at 3-4 for every type, as o6 found against the panel for verify chunks |
| s3 measured | ms, panel / chain, the two passes averaged: **llama-3.2-1b (q4_k)** T=1 95.3 / 66.3, 2 100.1 / 71.8, 3 105.4 / 89.9, 4 107.6 / 111.2, 8 128.9 / 200.3; **minicpm5-1b (q6_k)** 58.9 / 45.2, 63.9 / 50.0, 69.3 / 62.9, 71.5 / 77.1, 92.9 / 137.5; **lfm2.5-1.2b (q4_0)** 84.6 / 69.0, 85.8 / 68.5, 88.7 / 77.7, 90.7 / 93.6, 106.1 / 164.8; **smollm2-360m (q8_0)** 56.4 / 50.3, 56.6 / 50.5, 58.3 / 50.7, 61.0 / 51.3, 69.6 / 63.3 (T=5 62.2 / 52.7, 6 67.2 / 58.4, 7 70.1 / 63.3). So PN_PROMPT_T = 3 for the nibble and six-bit types and, against the prediction, 8 for q8_0 (PN_PROMPT_T_Q8): its row pass is SDOTs on the bytes as stored, nothing to unpack, and it still wins at the bias table's limit. Kept |

The tree as committed (s1 + s2 + s3) against main `eb50e12`, pi5c, gcc 12.2,
0x0 at every stamp, 51-69 C.

`pinfer serve`, three prompts each cold then warm, 8 tokens, fresh server per
binary, alternating rounds, medians of 12, ms (pre-fallback main from the
section above for reference):

| file | warm: before fallback | main | this | cold: main | this | decode ms/token main / this |
|---|---|---|---|---|---|---|
| llama-3.2-1b | 58 | 91.0 (90-93) | **63.0** (62-63) | 291.0 | 288.5 | 51.9 / 52.0 |
| gemma-4-e2b | 126.5 | 210.0 (209-212) | **131.0** (130-145) | 619.5 | **585.0** | 122.2 / 123.7 |

So a warm request is about +5 ms over the pre-fallback main on both files
(+9% / +4% of a decode step) instead of +33 / +84 ms, and E2B's cold request,
whose generation-prompt tail is a short chunk, is back at or under the 592.5
it had before the fallback.

`pinfer bench --no-warm --draft 0`, A B B A x 3, caches dropped and the file
read before each run, medians of six (min-max), tok/s:

| file | decode main | this | prefill main | this |
|---|---|---|---|---|
| llama-3.2-1b (q4_k) | 14.9 (14.6-15.1) | 15.1 (15.0-15.2) | 129.1 (124.8-130.2) | 130.3 (129.1-131.2) |
| minicpm5-1b (q6_k) | 21.9 (21.6-22.1) | 22.1 (21.5-22.1) | 177.1 (175.6-178.0) | 174.8 (173.2-177.5) |
| lfm2.5-1.2b (q4_0) | 17.4 (17.3-17.6) | 17.5 (17.4-17.6) | 154.4 (150.3-155.1) | 153.8 (150.0-154.8) |
| smollm2-360m (q8_0) | 30.6 (30.1-30.8) | 30.8 (30.2-30.9) | 387.5 (380.8-388.1) | 381.4 (375.5-383.9) |

Decode level. Prefill level on two files and 1.3% / 1.6% lower on minicpm5
and smollm2 with the ranges overlapping; bench's 512-token prompt is four
128-column chunks, so no matmul in it reaches the new path, and the decode
and panel code are unchanged: read as build-to-build placement until a
second window says otherwise. kcheck 0 failures and prompt order 0,
synthetic and on the four files above; `make check-det` passes; cold == warm
on Llama-3.2-1B and Gemma 4 E2B (coldwarm, 48 tokens, top 5).

---

# 2026-10-14 — the image encoder's attention (pi5c)

pi5c (Pi 5 4 GB, all-metal case, NVMe, gcc 12.2, `performance`), tree on
`vision` f1fd879. The Qwen3.5 vision tower (hidden 768, 12 heads of 64, one
kv head per query head, 12 blocks) attends bidirectionally over every patch
through `attn_worker`: an item is one (column, head), G = 1, so each fp16 K
and V element is converted to feed one FMA. Four patches make an image token
(the 2x2 merge), so 980 tokens is 3920 patches and its attention is
2 x 3920^2 x 768 x 12 = 283 GMAC: 46.0 s of a 48.2 s q8_0 encode on this
board, 6.2 GMAC/s, against 153 GMAC/s for the tower's matmuls. Instrument:
`tests/visenc` on the Met photo (2739x3455) at budgets 576 and 1024, best of
3, with pass 2's attention calls timed in a measuring build (not committed);
bit-identity by the encoder's output digest and every tapped stage's dump.

| # | hypothesis |
|---|---|
| v1 | **Encoder chunks through `attn_block_worker`.** Every column of an encoder chunk sees the same run, [0, n) on a full-attention layer, so the block worker's eight columns of one head share the whole run with no triangle, and the scores take the head_dim-64 tiled path (G >= 8). Bit-identical by the block worker's own argument. Predict the encoder agent's unshipped number: 980 tokens 48.2 -> ~15 s |
| v2 | **Head-major items for an encoder chunk.** v1 deals items head-minor (h = it % nh), so the four threads stream four different heads' K and V at once: 1 MB each at 3920 patches, 4 MB against a 2 MB L3, and every block re-reads its head from DRAM - ~190 MB per chunk per layer. Dealing them head-major (h = it / nblk) puts the four threads on one head's 1 MB at a time, which L3 holds. Predict attention a further 25-40% faster at 3920 patches, less at 952 (a head is 250 KB there) |
| v3 | **Sixteen columns a block for an encoder chunk.** Halves the K/V traffic per MAC again and the tiled scores run 10.9 GMAC/s at G = 16 against 9.4 at 8 (T1b); the accumulate at G = 16 spills (64 accumulators at PN_ACC_DB 16), so v3b runs it as two G = 8 calls over the same scores. Predict v3b 5-10% over v2, v3 (one G = 16 accumulate) slower |
| v1-v3 measured | Met photo, q8_0 tower, best of 3, pass-2 attention timed in a measuring build; digests identical across all five builds (43e51f88ac41c41d at 546 tokens, d0d515be0986fdca at 980). Attention s (encode s) at 2184 / 3920 patches: **before** 13.63 (15.25) / 48.9 (51.8); **v1** 3.65 (5.25) / 13.6 (16.4); **v2** 2.63 (4.23) / 8.51 (11.41); **v3** one G = 16 accumulate 3.60 (5.23) / 11.74 (14.66); **v3b** two G = 8 accumulates 2.50 (4.10) / 8.23 (11.11). Runs within 1%. 283 GMAC at 3920 patches: 5.8 -> 34.4 GMAC/s. v1, v2 kept, v3b kept (as the kernel's own G = 16 case, so core passes sixteen rows), v3 rejected. Note this board's baseline read 7% slower than the encoder's ladder (48.2 s at 980 tokens) on the same digest, and the same build gap shows at 546 tokens (13.57 -> 15.25); not chased, the comparison here is within one session |
| v3b single-thread | `vab` (a scratch bench: one item, R rows of one head over n positions, medians of 31) at n = 3920: R = 16 scores 10.2 GMAC/s, softmax 0.13 ms, accumulate 10.6 as two eights (5.0 as one sixteen), item 8.9 GMAC/s; four cores at that rate is 35.4, so the engine's 34.4 is the kernels' and not the schedule's. An unrolled FMLA loop on this core runs 4.8 per ns (2 a cycle, by element or not), so scores and accumulate sit at 53-55% of the FMA peak |
| v4 | **A sixteen-row accumulate from a converted run.** As T1b did for the scores: convert PN_ACC_KB of V rows to fp32 once into a stack buffer, then 8 rows x 8 lanes of output in registers with the weights loaded four positions at a time (FMLA by lane, positions in order), the two halves of the sixteen rows sharing one conversion. Same FMAs on the same operands in the same order, so bit-identical. A scratch version in `vab` read 10.6 -> 11.7 GMAC/s, identical bits. Predict attention -4% at 3920 patches |
| v4 measured | Same harness, v3b-in-the-kernel (`PN_ACC_CONV16=0`) against v4, A B B A, both at 546 and 980 tokens: attention 2.51 / 2.52 -> 2.39 / 2.39 s at 2184 patches, 8.19 / 8.19 -> 7.87 / 7.88 s at 3920 (runs within 0.4%), -4.8% and -3.9%; encode 4.00-4.04 -> 3.91 s and 10.89-10.91 -> 10.60-10.63 s. 36.0 GMAC/s at 3920 patches. kcheck 0 failures with `check_attn_n(64, 16, 1001)` added. Kept |
| proof | Every output hash identical before (f1fd879) and after, on pi5c (neon-dp) and on x86 (avx2), 41 each: logits at every position and greedy text for smollm2-135m (the causal block path, G = 3) and qwen3.5-0.8b on three prompts up to multi-chunk; embed for EmbeddingGemma 2 (the other bidirectional file: sliding layers keep `attn_worker`, its global layers are G = 4 and do too) and Qwen3-Embedding on three inputs; rerank on three documents; and the image encoder's every tapped stage (patches, embed, block0-11, merged) for three synthetic images and the Met photo at 256 and 1024 tokens, q8_0 and f32 towers, plus logits and greedy text through `--image` |
| v5, not tried | The scores' 4 x 2 tile reads 12 loads per 16 FMAs and sits at 53% of the FMA peak with the softmax at 15% of an item; a 3-row x 4-position tile (24 accumulators) is the next thing to price. Left for a later climb |

The tree as committed (v1 + v2 + v3b + v4) against the encoder's own
ladder from earlier the same day (tests/visenc, the Met photo, best of 3,
`--text-ctx 4096 --prefill`, `performance`, 0x0 before and after, 52-70 C),
seconds:

| tokens (patches) | q8_0 encode before | after | f32 encode before | after | text prefill of the image | peak RSS q8_0 / f32 |
|---|---|---|---|---|---|---|
| 56 (224) | 0.23 | 0.20 | 1.07 | 1.04 | 0.32 | 637 / 912 MB |
| 238 (952) | 2.24 | 1.12 | 5.99 | 4.88 | 1.28 | 646 / 921 MB |
| 546 (2184) | 13.57 | 3.87 | 21.95 | 12.77 | 2.98 | 655 / 930 MB |
| 980 (3920) | 48.15 | 10.50 | 65.46 | 26.02 | 5.46 | 676 / 950 MB |
| 2226 (8904) | 270.8 | 49.2 | 305.5 | 84.7 | 13.38 | 667 / 941 MB |

The f32 tower's remaining time is its matmuls (f32 weights through the f32
gemm), not the attention, which is the same code at either type.

---

# 2026-10-17 — the image encoder's attention, second climb (pi5-8gb)

pi5-8gb (Pi 5 8 GB, gcc 12.2, `performance` for the session), tree
`180cfab`. Gemma 4's tower at 266 tokens (airliner.jpg, 1024 x 768: 2394
patches, 16 blocks 768 wide, 12 heads of 64) through a phase-timing build
(`tests/visenc --runs 3`, not committed): q, k and v 0.55 s, attention 3.83
s, the rest of the block 2.37 s, of 6.78 s. Thread 0 of the attention:
scores 1.71 s, softmax 0.57 s, accumulate 1.54 s. The attention is 141 GMAC
(2 n^2 x 768 x 16) at 36.8 GMAC/s.

The new instrument is `tests/encattn` (one tower layer's attention on random
K and V, the engine's schedule, thread 0 split by phase, an output digest),
which reproduces the engine: 234.7 ms a layer x 16 = 3.76 s.

| n, heads, threads | layer ms | GMAC/s | scores (GMAC/s a core) | softmax (ns/elt) | accumulate (GMAC/s a core) |
|---|---|---|---|---|---|
| 2394, 12, 4 | 234.7 | 37.5 | 106.2 (10.4) | 35.5 (2.07) | 92.8 (11.9) |
| 936, 16, 4 (Qwen3.5-2B) | 48.2 | 37.2 | 22.2 (10.1) | 7.2 (2.04) | 18.8 (11.9) |
| 2394, 12, 1 | 930.3 | 9.5 | 420.0 (10.5) | 140.3 (2.04) | 369.9 (11.9) |

One core is four cores' rate to the percent, so this is each core's issue
and not the memory system. The FMA peak is 19.2 GMAC/s a core (isabench).
`tests/isabench` now also prices the exponential's two converts: FRINTN and
FCVTZS are 2.0 cycles each, like FCVTL and SCVTF, where FADD is 0.5.

| # | hypothesis |
|---|---|
| e1 | **The exponential without FRINTN and FCVTZS.** Round x*log2(e) to an integer by adding 1.5 * 2^23 and take n from the sum's low bits: one FADD and one FSUB in place of the two 2-cycle converts, and the integer add that pastes the exponent on does the rest. The same nf and the same exponent for every argument the clamp lets in, so bit-identical, as long as the multiply and the add are not fused (a compiler barrier between them). Predict softmax -20%, and the SiLU, the tanh-GELU and the softcap faster by their share of the same two ops |
| e2 | **Four exponentials a step in the softmax.** The step is two vectors and each is a chain of a dozen dependent operations; four in flight, with the sum taking them in the same order as two steps of two, is the same bits. Predict softmax -20% on top of e1 if the chain and not the issue is what it waits on |

Measured with `tests/encattn 2394 12 5 4` (medians of 5, thread 0's
phases); every build's output digest is 58e0e4e96a121927, the baseline's:

| build | softmax ms a layer (ns/elt) | scores ms a layer | kept |
|---|---|---|---|
| before | 35.8 (2.07) | 103.3 | |
| e1 alone | -2.6% | | yes: bit-identical, and the SiLU, tanh-GELU and softcap share it |
| e1 + e2 | 30.5 (1.77), -15% | | yes |

The chain, not the issue, was what the softmax waited on: e1 alone is small
because two converts at 2 cycles are not the critical path of one
exponential at a time; four at a time is.

| # | hypothesis |
|---|---|
| s1 | **A three-row by four-position scores tile** (twelve pairs of accumulators) in place of two rows by two, the queries reused over four K rows. Predict scores -10% |
| s2 | **Peel the first eight dimensions of each tile with FMUL** instead of zeroing the accumulators and fusing into zero: the PMU (`pmusc`, scratch, n 1024 on one core: 233K cycles, IPC 2.48, 369.5K ASE ops for 262K FMLA) charges ~33K ops to MOVI zeroing and ~57K to the fold. 0*a + b*c = b*c in every case but the sign of an exact zero, which the softmax cannot see. Predict scores -5% |
| s3 | **The same peel in the per-position scores body** (`PN_SCORES_N_BODY`, the decode path, and `PN_DOTX_BODY`). Predict decode attention -2% |

| build | scores ms a layer | result |
|---|---|---|
| s1 (3 x 4) | 103 -> 110 | rejected: gcc 12 spills the twelve accumulator pairs (two to a pair) with the query and K vectors live |
| s2 | 103.3 -> 99.0 (-4%) | kept; the PMU reads 336.6K ASE ops and 223K cycles after it |
| s3 | `tests/attnbench 9`, one thread: 18.93 / 18.99 ms before, 19.09 / 19.08 after | rejected: +0.5% in both pairs, the wrong way; outputs identical |

Priced and not built, all against scores at 10.4-10.5 GMAC/s a core:

- **An fp32 shadow of K and V for the encoder** (converted once per layer,
  not once per row group): a prototype took a layer from 227 to 212 ms
  (-7%) at 2394 and nothing at 3920, where streaming fp32 V (twice the
  bytes) costs what the conversion did. Not worth a second cache.
- **32-row items** (every K run converted for twice the rows): -2 to -3% at
  2394, -1% at 3920. Not worth the slab.
- **Scores as a GEMM with K transposed** (positions in lanes, each score one
  FMA chain over head_dim, which is ref's order: 37888 of 37888 scores equal
  ref's chain bit for bit): 10.5 -> 11.7 GMAC/s, 15.0 if the K conversion
  were free; a rows-in-lanes variant spills, 8.6. The faster form changes the
  order every other scores path sums in, so prefill chunk and decode step
  would differ; worth it only as the encoder's own entry point.
- **The conversions themselves** (wrong; a price): scores 103 -> 91 ms and
  accumulate 93 -> 80 ms a layer with FCVTL taken out. That 12-14% is the
  ceiling on any conversion-amortising scheme here.

Engine, the phase-timing build on airliner.jpg (`tests/visenc --runs 3`,
gemma-4-e2b.pnf, throttle 0x0 throughout): attention 3825 -> 3685 ms
(-3.7%), encode 6768 / 6777 -> 6643 / 6652 ms (-1.8%), output identical.
Kept: e1, e2, s2. `tests/kcheck` 0 failures.

`pinfer bench --image airliner.jpg`, `180cfab` A against this tree B, both
`-mcpu=cortex-a76`, A B B A x 3, throttle 0x0 throughout: gemma-4-e2b
encode 6803 / 6804 / 6797 -> 6667 / 6666 / 6639 ms (-2.0%), first token
11.7 -> 11.5 s. Text, `PN_BENCH_PP=512 PN_BENCH_TG=16`, tok/s: smollm2-135m
prefill 951.2 / 945.4 / 947.6 -> 964.4 / 964.4 / 966.8 (+1.8%, its block
of eight rows takes the scores tile and the softmax); qwen3.5-0.8b prefill
183.2 / 184.6 / 185.1 -> 183.3 / 183.1 / 184.1 and gemma-4-e2b prefill
56.8 / 56.4 / 56.8 -> 56.9 / 57.1 / 57.0, within spread; every decode flat.
Every kept change is bit-identical, so no nll.

What stays at 10-11 GMAC/s a core is the shape, not an instruction this
file could swap for asm: two FMLAs per 8 dimensions per (row, position)
pair, a fold per score, and FCVTL at 2 cycles per 4 halves, against an
FMA peak of 19.2. The lead is structural: the GEMM form as the encoder's
own entry point (no fold, ref's chain), 11.7 GMAC/s as prototyped and 15.0
if K arrived in fp32, which means paying the conversion once per layer
rather than per row block, a cache the fp32-shadow price above says costs
what it saves at 3920 patches.

---

# 2026-10-19 — the image towers' attention at every shipped head width (pi5c)

pi5c (Pi 5 4 GB, all-metal case, NVMe, gcc 12.2, `performance` for the
session), tree `0aa6539`. The shipped towers are two head widths, not one:
64 (Qwen3.5-0.8B, the 2B/4B tower, Gemma 4, LFM2.5-VL-450M's SigLIP2 base)
and 72 (SigLIP2 so400m in LFM2.5-VL-1.6B and 3B, and Qwen3.5-9B's tower,
1152 wide over 16 heads). Every fast case in this file's run kernels keys
on head_dim 64: at 72 the scores take `PN_SCORES_N_BODY` at a run-time
width (no tile, each K chunk converted per row group of the body), and the
sixteen-row accumulate falls back to two eight-row bodies whose 16-lane
slices leave the last 8 of 72 lanes to the scalar tail, one fp16 element
converted per FMA.

Hypotheses, written before the edit:

| # | hypothesis |
|---|---|
| a1 | **The scores tile at head_dim 72.** `PN_SC_RUN` at a literal 72: nine 8-lane chunks, the same two accumulators per (row, position) and the same fold as the body, so the same bits. Predict scores at 72 from the body's ~4.5 GMAC/s a core (G = 16, the T1b figure at 64) to the tile's ~10 |
| a2 | **The converted sixteen-row accumulate at head_dim 72.** `accum_n_conv16` at a literal width with 8-lane slices, nine of them: every output element takes the same fused FMAs in the same position order as the body and its scalar tail (`-ffp-contract=fast` fuses the tail), so the same bits. Predict the accumulate at 72 at least 2x |
| a3 | **Sixteen rows' scores with the rows in the lanes.** At G = 16 the block's queries are packed transposed once (Q^T, [hd][16]), and a tile of four positions x sixteen rows is sixteen accumulators, each lane one (row, position) score: per K chunk of 4 dims one fp16 load and one FCVTL a position, four Q^T loads, sixteen FMLA by element. No fold at all and no zeroing; each score is one fused chain over dims 0..hd-1 in order, which is ref's order and not the body's two-accumulator fold, so it changes bits (paired nll owed). The tile's 4 x 4 blocks are transposed back to [row][position] on the way out, 32 permutes per 1024 FMLA at 64. Predict scores 10.4 -> ~15 GMAC/s a core at both widths |

Baseline and a1-a3 measured, `tests/encattn N heads 7 4 hd` (medians of 7,
thread 0's phases), at the geometries airliner.jpg (1024 x 768) gives the
shipped towers: 936 patches for the merge-2 towers, 2394 for Gemma 4. Each
row is one build in one session, 46-58 C, `throttled=0x0` throughout.

| build | 936 x 12 x 64 ms | 936 x 16 x 64 | 936 x 16 x 72 | 2394 x 12 x 64 | scores / accum GMAC/s a core (936 x 16 x 72) | digest |
|---|---|---|---|---|---|---|
| base `0aa6539` | 33.96 | 45.81 | 97.04 | 222.40 | 4.3 / 8.0 | base |
| a1 + a2 | 33.95 | 45.55 | **50.12** | 223.58 | 11.1 / 12.0 | same at all four |
| a1 + a2 + a3 (intrinsics) | 32.44 | 43.50 | 47.96 | 212.64 | 12.2 / 12.0 | new (ref's chain) |
| a1 + a2 + a3b (asm tile) | 30.63 | | 45.06 | 200.81 | 14.3 / 12.0 | same as a3 |

a1 + a2 halve head width 72's attention (97.0 -> 50.1 ms a layer) and
leave 64 where it was, bit-identical everywhere (kcheck's new 72 cases
pass, 0 failures). a3 as intrinsics bought 10% of the scores where 40% was
predicted: gcc 12.2 hoists all sixteen Q^T loads of a step and spills the
accumulators (objdump: 4-5 store/reload pairs and a dozen MOVs per 64
FMLA). **a3b** is the same tile as one asm block, accumulators in v0-v15:
scores 11.1 -> 14.2 GMAC/s a core at 64, 11.1 -> 14.3 at 72, the same bits
as a3. The rest of the way to the ~17 the pipes allow is the four FCVTL a
step (8 of ~72 pipe-cycles) and the epilogue.

| # | hypothesis |
|---|---|
| a4 | **The sixteen-row accumulate's inner loop as asm.** objdump of `accum_n_conv16` under gcc 12.2: per 64 FMLA, eight `mov v.16b` (an ASIMD op each, taking an FMLA slot) and two dozen integer ops recomputing each row's weight address from 32-bit indices. The same loop with the accumulators in v0-v15, the eight rows' weight vectors in v16-v23 off eight post-incremented pointers and four positions' V in v24-v31: the same FMAs in the same order, so the same bits. Predict the accumulate 12.0 -> ~15 GMAC/s a core |

a4 measured (same harness): the accumulate 12.0 -> 12.9-13.2 GMAC/s a core,
attention 45.06 -> 43.46 ms at 936 x 16 x 72, 30.63 -> 29.50 at 936 x 12 x
64, 200.8 -> 194.0 at 2394; digests unchanged (bit-identical). Kept. What is
left in it is the conversion pass: with the V conversion compiled out (a
priced build, wrong answers) the same loop reads 15.6-15.8 GMAC/s, so the
pass is 17% of the accumulate. It is store-bound: sixteen 128-bit stores a
position at head_dim 64 on the A76's one store port.

The engine on the same day, `tests/visenc --runs 3`, airliner.jpg, sum of
the pool's job times over the process (`PN_POOL_STATS`; three encodes and
the load), base -> a1-a4: attention 8169 -> 4120 ms on Qwen3.5-9B's tower
and 8160 -> 4064 on LFM2.5-VL-1.6B's (head width 72), 1357 -> 1216 on
Qwen3.5-0.8B's, 13701 -> 12066 on Gemma 4's. At this budget (936 patches)
attention was 40% of an encode at width 64 and 47% at 72 before, not the
65-68% of the larger LFM2.5-VL tilings; Gemma's 2394 patches, 58%.

| # | hypothesis |
|---|---|
| a5 | **The encoder block as one kernel, every phase with the rows in the lanes.** `pn_k_attn_bidir`: sixteen rows of one head over the whole run, scores into S^T [n][16] (a3b's tile without its transposes), the softmax down the columns (four vectors a position, the sums lane-wise), and the accumulate as O^T [hd][16] += P^T[j] x V[j][d] by element: per position and four dims one 64-bit V load and one FCVTL feed sixteen FMLA, so V is converted in registers and never stored, the cost a4's pass had. The 1/sum folds into the output, (sum_j e_j v_j) / sum_j e_j, so the normalising pass goes too. Changes bits (the sum order, the fold); nll owed. Predict the accumulate ~16 GMAC/s a core and attention -12% on a4 |

a5 measured (the block's phases timed in a measuring build, summed over
four threads and eight runs at 936 x 16 x 72): attention 43.43 -> 42.96 ms
at 936 x 16 x 72, 29.54 -> 28.98 at 936 x 12 x 64, 193.9 -> 186.0 at 2394
(-1.1%, -1.9%, -4.1%). The phases: scores 538 ms (a3b's 565, its
transposes gone), softmax 179 (199), accumulate 630 (624): the rows-in-lanes
accumulate bought nothing. Pricing its pieces by deleting them (wrong
answers, timing only): without its FCVTL 630 -> 503 (-20%), without the V
load 602, without the P^T loads 601. One FCVTL per sixteen FMLA costs a
fifth of the loop, where isabench's 2 cycles for it predicted a ninth; the
FMLAs queued behind it on its pipe are the likely rest. The same holds for
the scores' four FCVTL a step.

The price of K and V arriving in fp32, converted once per layer and read
at twice the bytes (the block's loads widened, the FCVTLs deleted, buffers
twice the size): 43.05 -> 36.71 ms at 936 x 16 x 72 (-14.7%), 29.00 ->
24.88 at 936 x 12 x 64 (-14.2%), 186.5 -> 162.8 at 2394 x 12 x 64
(-12.7%); scores -15%, accumulate -20%. At 2394 a head's fp32 K and V are
1.2 MB, past the 512 KB L2, and it still pays: the earlier fp32-shadow
price (2026-10-17) was taken under kernels bound by something else.

| # | hypothesis |
|---|---|
| a6 | **fp32 copies of the encoder's K and V, made as they are stored.** Where the backend takes the block whole (`pn_k_attn_bidir_hd`), core keeps a second, fp32 copy of the bidirectional cache, written beside the fp16 one in `attn_store` by a new `pn_k_load_f16` (fp16 widened, exact, so the values are the fp16 ones) and handed to `pn_k_attn_bidir`, whose K and V loads are then 128-bit and FCVTL-free. a5's arithmetic unchanged (the same bits as a5). Predict attention -13% on a5 at all three geometries, RSS + 4 bytes a K/V element of one layer |

a6 measured: `tests/encattn` 43.0 -> 36.6 ms at 936 x 16 x 72 (55.1
GMAC/s), 29.0 -> 25.0 at 936 x 12 x 64, 186.0 -> 164.3 at 2394; digests
a5's, so bit-identical to it. The engine disagreed: `tests/visenc` (the
pool's job totals as before) read attention *worse* than a4, 1216 -> 1345
ms on Qwen3.5-0.8B, 4120 -> 4506 on Qwen3.5-9B, 12066 -> 16663 on Gemma 4.
The difference between the two is the schedule: encattn attends the whole
image in one job, so a head's K and V are read by its n/16 blocks while
they are in L2, where the encoder's second pass attends one chunk of 128
columns a job (core/vision.c) and every chunk sweeps every head's K and V
again: 8 sweeps a layer at 936 patches, of 4.3 MB in fp16 and 8.6 MB in
fp32 against a 2 MB L3. a6 doubled the bytes of each sweep; the
per-chunk sweep was already costing the fp16 kernels, unmeasured.

| # | hypothesis |
|---|---|
| a7 | **One attention job a layer.** In `pn_vit_forward`'s second pass, attend all n columns in one `pn_attn_from` call, written in place over Q (each item reads its own sixteen rows of one head before it writes them, and no other item reads them), then run the rest of the block chunk by chunk from there. A head's K and V are then swept once a layer by four threads together, not once a chunk. Blocks still start on multiples of sixteen (the chunk is a multiple of it), so the composition backends' items, and their bits, are unchanged. Predict the engine's attention at or under encattn's figures: Gemma's tower -25% or more on a4, the 936-patch towers -15% |

a7 measured (`tests/visenc`, the pool's totals over three encodes):
attention 1345 -> 1090 ms on Qwen3.5-0.8B, 4506 -> 3935 on Qwen3.5-9B, but
Gemma 4 16663 -> 17489: a Gemma layer's job took 364 ms where encattn takes
164 for the same geometry. The cause is the deal, not the kernel: `pn_deal`
gives each thread a contiguous quarter of the items, so with the items
head-major the four threads work on four different heads, each streaming
its own head's K and V (1.2 MB in fp32 at 2394 patches, past a 512 KB L2)
for every block, where encattn's round robin keeps the four on one head
whose K and V the shared L3 holds. FPCR.FZ set in every worker (a check
that denormals were not it): 368 ms, the same output.

| # | hypothesis |
|---|---|
| a8 | **An encoder job's items one at a time from a shared counter, in head-major order.** The four threads then take consecutive blocks of one head and finish it together. Bits unchanged (an item's arithmetic does not depend on who runs it). Predict Gemma's layer at ~170 ms, the 936-patch towers at encattn's 25 / 37 ms a layer |

a8 measured, the engine (`tests/visenc --runs 3`, airliner.jpg, the pool's
totals): attention a layer 25.1 ms on Qwen3.5-0.8B's tower, 36.5 on
Qwen3.5-9B's and LFM2.5-VL-1.6B's, 164.6 on Gemma 4's: encattn's figures
(25.0, 36.6, 164.3), so the engine now runs the kernel at the rate it was
priced at. Kept with a7 (a7 alone is not a state worth keeping). The block's
phases at 936 x 16 x 72 (the measuring build, per thread and layer): scores
14.3 ms (17.8 GMAC/s a core, 93% of the 19.2 FMA peak), accumulate 15.7
(16.2), softmax 5.6, the output 0.4.

| # | hypothesis |
|---|---|
| a9 | **Two positions a step in the column softmax.** Eight exponentials in flight instead of four, each lane's sum still taking the positions in order, so the same bits. The e2 lesson again (2 -> 4 chains was -15% on the row softmax): at ~3.8 cycles an element the exponential's chain, not its issue, is what the step waits on. Predict softmax -10% |

a9 measured (the phase-timing build, two rounds, 936 x 16 x 72, summed
over four threads and eight runs): softmax 179.6 / 180.0 -> 181.8 / 181.8
ms, the same digest. Rejected and reverted: the column softmax is not
waiting on its chains the way the row softmax was.

What the file keeps. With `pn_k_attn_bidir` taking every encoder block at
64 and 72, a1-a4's paths (the scores tile at a literal 72, the sixteen-row
accumulate at 72, a3b's rows-in-lanes scores for sixteen rows, a4's asm
accumulate) have no caller left in the engine: the encoder is the only
caller that passes sixteen rows of a head, and no shipped decoder has
head width 72. They are dropped, and the file is `0aa6539`'s plus
`pn_k_load_f16` and the block. A `PN_BIDIR=0` build is therefore `0aa6539`'s
encoder attention, not a4's. The kernel's arithmetic is a6's: `tests/encattn`
digests are the same at all three geometries before and after the cleanup.

kcheck holds the block to the block in double, from the same fp16 K and V.
The bar is twice the larger of two compositions' errors: on this file's
kernels and on ref's. The two are not the same order. This file's
composition (two accumulators a score, a split accumulate) is the more
accurate. Ref's, and the block's, is one chain a score and sequential sums.
Measured (pi5c, `tests/kcheck`), max abs from the double block:

| head_dim, R, n | the block | this file's composition | ref's |
|---|---|---|---|
| 64, 16, 936 | 7.9e-06 | 4.3e-06 | 8.9e-06 |
| 72, 16, 936 | 9.2e-06 | 3.7e-06 | 9.4e-06 |
| 64, 16, 2394 | 1.4e-05 | 3.5e-06 | 1.3e-05 |
| 72, 9, 37 | 9.3e-06 | 3.2e-06 | 8.9e-06 |
| 64, 1, 5 | 3.4e-07 | 2.7e-07 | 1.5e-07 |

The outputs are of order 3. The block sits where ref does, and a wrong
lane would be O(1).

The order's gate: the image-conditioned paired nll. `tests/visionsample.py
teacher` scored the f32 references' own samples, 220 image questions over
six categories, with `--image-tokens 256` on pi5c. Arms: base `0aa6539`,
the new tree (a8's kernel arithmetic, which the cleanup kept: the same
encattn digests), and a null. The null is the desktop's avx2 build, base's
composition in another backend's fp32 order, which no one would call a
quality change. `visionsample.py nll`, b - a with t over images:

| model | new - base, all | t | worst category t | null (avx2 - base), all | t | worst category t |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | -0.00050 (-0.05%) | -0.62 | chart -1.18 | -0.00018 | -0.27 | chart -1.17 |
| LFM2.5-VL-1.6B (72) | -0.00007 (-0.01%) | -0.19 | chart -2.09, photo -2.08 | +0.00026 | +0.77 | chart -2.13 |

|t| < 2 on all 220 images for both models. Two of LFM's six categories go
past 2 toward lower nll. The null goes past 2 in chart too, in the same
direction, so with seven t a model this is the spread of the test, not
the kernel.

`tests/visionenc.py` against the numpy reference, through pi5c's encoder
(dumps copied back): ok on Qwen3.5-0.8B, LFM2.5-VL-450M, Gemma 4 E2B and
LFM2.5-VL-1.6B. LFM2.5-VL-1.6B's last stage, `run` min cos: base 0.965,
new 0.936, the avx2 build 0.934. `merged` |d|/|x|: 4.39e-02, 4.86e-02,
4.42e-02. The same tower moves that far between two backends' fp32 orders,
under one int8 activation path.

The final line, pi5c, base `0aa6539` against the tree as committed, A B B
A in one window (12:10-12:19), 52-69 C, `throttled=0x0` and `performance`
at every sample. `tests/visenc --runs 3`, airliner.jpg, best encode a run.
Attention is the pool's total over three encodes and the load
(`PN_POOL_STATS`):

| tower (head width) | encode base ms | encode new ms | | attention base -> new ms | a layer, new | peak RSS |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B (64) | 1086 / 1091 | 951 / 952 | -12.6% | 1345 -> 891 | 24.8 ms | 145 -> 151 MB |
| Qwen3.5-2B, 4B (64) | 3350 / 3349 | 3162 / 3064 | -7.1% | 3579 -> 2381 | 33.1 | 386 -> 395 |
| Qwen3.5-9B (72) | 5664 / 5604 | 4138 / 4065 | -27.2% | 8122 -> 2964 | 36.6 | 520 -> 529 |
| Gemma 4 E2B (64, 2394 patches) | 7756 / 7538 | 6092 / 6021 | -20.8% | 13833 -> 7942 | 165.5 | 222 -> 237 |
| LFM2.5-VL-450M (64) | 1102 / 1149 | 978 / 999 | -12.2% | 1383 -> 898 | 24.9 | 131 -> 136 |
| LFM2.5-VL-1.6B (72) | 5695 / 5698 | 4023 / 3992 | -29.6% | 8187 -> 2953 | 36.5 | 480 -> 491 |
| LFM2.5-VL-3B (72) | 5679 / 5752 | 4065 / 4075 | -28.8% | 8190 -> 2954 | 36.5 | 493 -> 505 |

A layer's attention at 936 patches is 1.35 GMAC at width 64 (12 heads)
and 2.02 GMAC at 72 (16 heads), the softmax aside. That is 54 and 55
GMAC/s on four cores, 71-72% of the 76.8 the FMA pipes allow, where base ran
36 at 64 and 20 at 72. The width-72 towers lose the most because
base had no fast case at 72 at all.

One picture and bench's question, `pinfer bench --image airliner.jpg
--draft 0 -c 2048`, same window:

| file | encode base / new ms | the turn's prefill base / new ms | to the first token, base / new |
|---|---|---|---|
| Qwen3.5-0.8B | 1208, 1175 / 1051, 1070 | 1475, 1523 / 1516, 1503 | 2.7, 2.7 / 2.6, 2.6 s |
| LFM2.5-VL-1.6B | 5894, 5918 / 4358, 4322 | 2583, 2169 / 2139, 2147 | 8.5, 8.1 / 6.5, 6.5 s |

What is left of an encode. On LFM2.5-VL-1.6B's tower, attention is now 25%
of the encode, where it was 48%. The int8 matmuls are most of the rest.
Leads not taken:
- the softmax fused into the accumulate, 5.6 of 36 ms a layer;
- attention in int8 (SDOT), whose quality would need its own gate;
- Gemma's elementwise jobs, about a tenth of its encode.

# 2026-10-24 — leads from libpktito: I8MM's SMMLA and the M4's SME2 (measured there, not here)

Two int8 product paths libpktito measured on Arm, recorded here because
neon-dp's prompt panel has the shape they were tried against: SDOT over
32-input q8 blocks, each block's integer sums going into a float chain by
a convert and a fused multiply-add. Neither was built or measured in
pinfer, and neither reaches a board pinfer is for: the A76 (Pi 5) has
dotprod and no I8MM, the A72 (Pi 4) has neither, and of the cores to hand
only the M4 has SME2. The numbers are libpktito's, on its kernel, compiler
and files (its backend/neon-dp/CLIMB.md, 2026-10-24, "the int8 product on
I8MM's SMMLA", hypothesis and result), and would want measuring again on
pinfer's before anything is built on them.

**I8MM's SMMLA: rejected there.** SMMLA multiplies a 2x8 of signed bytes by
another's transpose into a 2x2 of int32 sums, 32 MACs an instruction to
SDOT's 16. libpktito's tile fed it from the file's own layout with ZIPs,
no repack, ran its chains in ref's order and kept ref's bits. Interleaved
against its SDOT tile:

- Neoverse V1 (c7g) +7.3% end to end, V2 (c8g) +4.2%, V3 (c9g) +3.6%;
- the GB10 at ten threads: the product +3% on the X925 (202-204 to 209
  GMAC/s) and +5% on the A725 (61.0 to 63.9), end to end +1.4%; level at
  twenty threads;
- the M4 Pro: -12 to -15% end to end, the product 182-186 to 148 GMAC/s,
  because SMMLA issues there at half SDOT's rate with twice its latency.

Where SMMLA issues as fast as SDOT (V2, X925, A725) the multiply is not
what limits the tile. Each SMMLA operand costs a ZIP that SDOT's lane form
does not (0.75 a SMMLA at four columns by eight rows), the 32-input blocks
put a convert and an FMA on every accumulator every four SMMLAs, and the
loads stay as they were: the SIMD instructions a MAC fell about 8%, and a
wider tile to share the ZIPs ran out of the 32 registers. Untried there,
and the question for whoever looks here: weights laid out in SMMLA's order
ahead of time (a second copy of the model or a format of its own, either
giving up the page cache's one copy), whose most is bounded first by the
same tile timed with its ZIPs taken out.

**SME2 on the M4 Pro: a measurement, not a kernel.** The sources are
mac:~/pkito-share/sme/ (smerate.c, drain.c, drain2.c and drain3.c, Apple
clang, -mcpu=apple-m4). A SMOPA unit runs about 2.0 T int8 MAC/s raw. With
32-input blocks a 16x16 int32 tile holds one block after 8 SMOPAs and has
to be drained (read out, converted, scaled into a float accumulator,
zeroed) before the next, and with the drains of drain.c to drain3.c (SVE
reads, SME2's four-vector forms, two tiles double-buffered) that came to
0.50-0.73 T MAC/s a unit. Both units together came to 1.46 T, about
SDOT's 1.5 T. It pays
only where a drain is rarer: a scale per row, or blocks of 128 inputs or
more, which q8_0 does not have.

# 2026-10-27 — the conv's SiLU and the softmax's tail on core/libm.h's exp (pi5a)

Hypothesis, written before the edit: `pn_k_conv_silu`'s lane-by-lane
`expf` (both its groups of four and the channels past them) and
`pn_k_softmax_row`'s scalar tail take `pn_expf` from core/libm.h in place
of the platform's, so that the arm64 .exe and macOS compute what a Linux
board does. It is not a speed change. The claim to test is that it costs
no more than the run-to-run spread on Qwen3.5-0.8B and LFM2.5-350M, the two
families with a conv, and that nll does not move: `pn_expf` is the
correctly rounded expf on every float, where glibc's is off on 170,648 of
them (tests/mathcheck --all).

Not timed, and not kept. Before pricing it, the question it was for was
asked end to end, and libm turned out not to be what makes a Mac's bits
differ from a Pi's:

- tests/mathcheck's five digests (core/libm.h over 16.7 million floats or
  4.2 million doubles each) are the desktop's on pi5a (gcc 14.2), on the
  Mac (Apple clang 21) and on the Spark (gcc 13 and clang 18).
- Logits of a 1,226-byte paragraph at four threads, this edit and
  core/libm.h in, on smollm2-135m, lfm2.5-350m and qwen3.5-0.8b: the
  Spark's gcc 13 build writes pi5a's gcc 14 bytes on all three, its clang
  18 build other bytes on all three, and the Mac a third set. The Mac
  differed from pi5a on all seven files tried, before the edit and after.

So the compilers differ. The build's -ffp-contract=fast lets each fuse a
multiply into a following add wherever it chooses, and they do not choose
alike: core/decide.c had one such sum that gcc and clang compiled
differently on x86 too. Until that is settled the edit buys a Mac nothing
and moves every file's bits on a Pi, so it waits for that question.
core/libm.h went in without it.

# 2026-10-27 — -ffp-contract=off, with the conv's SiLU and the softmax's tail on pn_expf (pi5a, the Mac)

Hypothesis, written before the edit. The build's -ffp-contract=fast lets
gcc and clang each fuse a multiply into a following add wherever they
choose, in plain C and in the intrinsics written as a separate vmulq and
vaddq. With it off, a fused multiply-add is only where the source asks for
one (vfmaq, fma()), so every compiler computes the same operations.
Together with the edit the entry above set aside (`pn_k_conv_silu`'s
lane-by-lane `expf` and `pn_k_softmax_row`'s scalar tail on core/libm.h's
`pn_expf`), the claim is that gcc 14 on pi5a and Apple clang 21 on the Mac
write the same logits for the 1,226-byte paragraph on smollm2-135m,
lfm2.5-350m and qwen3.5-0.8b, which the entry above found in three
different sets. It is not a speed change. The claims to price are that it
costs pi5a no more than the run-to-run spread in prefill and decode
(qwen3.5-0.8b, lfm2.5-350m, llama-3.2-1b, smollm2-135m, gemma-4-e2b; old
and new builds alternated, two rounds of A B B A), and that nll does not
move (eight 2048-token slices, t over the slices).

**Boards and compilers.** pi5a: Pi 5 4 GB, Debian's gcc 14.2.0, `ondemand`,
0x0 at every stamp, 61-70 C. The Spark: gcc 13 and clang 18, `make CC=...
BACKEND=neon-dp`. The Mac: Apple clang 21.0.0. armlet: the win_arm64 `.exe`
from llvm-mingw's clang 23.1.2. Every build is `-mcpu=cortex-a76`, tree
ed84ee3.

- **a**: ed84ee3, `-ffp-contract=fast`.
- **b**: `-ffp-contract=off` on the CFLAGS line. In this file, `silu4_libm`
  and the conv's channels past its last group of four on `pn_expf`,
  `pn_k_softmax_row`'s tail on `pn_expf`, and five scalar tails that sit
  beside `vfmaq` bodies and had left the fusing to the compiler written as
  `fmaf` (below).
- **c**: b with the conv's two `pn_expf` back on the platform's `expf`.

**Identity.** The sha256 of `pinfer logits --file long.txt --raw --dump`
over the 1,226-byte paragraph, seven files. a writes three sets, each
different from the other two on all seven files: gcc 14 (pi5a) and gcc 13
(the Spark) write one, clang 18 (the Spark) and clang 23.1.2 (armlet) a
second, Apple clang 21 a third. b writes one hash a file on all five, at
every thread count tried: the Spark's two at -t 1, 2, 4 and 8, armlet at 1,
2 and 8 and three runs at 4, pi5a and the Mac at 4.

| file | b, all five compilers |
|---|---|
| SmolLM2-135M | 82797e44f5cfdeae |
| LFM2.5-350M | ac5aa52181daec1f |
| Qwen3.5-0.8B | 13448fe022402758 |
| Granite 4.0-350m | 85438cf401b0d00c |
| Llama-3.2-1B | d65619d05c8b846c |
| Spark-X2.5-1.7B | 91f1a59f6169950b |
| Gemma 4 E2B | 8c3668b82c5753e7 |

a is one hash at every thread count as well (the Spark's gcc, -t 1 to 8, on
three of the files). On armlet, tests/mathcheck's digests pass in both
builds, and RoPE's float tables come out the same from the `.exe`'s `pow`,
`cos` and `sin` as from glibc's, over the 18 bases and widths and 32,768
positions, though the double frequencies under them differ for three
(1e4 at 256, 1e6 at 128 and at 256).

**What kcheck caught, and what it did not.** b's first form, the flag and
the two `pn_expf`, failed kcheck on every compiler: 43 values of
`attn_accum_n`, at d 64-71, past its 16-wide slices. kcheck holds a run's
accumulate to the one-position `attn_accum` bit for bit, and the run's tail
summed `acc[g] += w * vv`, which rounds twice with the flag off where the
other's `vfmaq` rounds once. Under fast every compiler had fused it. `fmaf`
there, and in `PN_AXPYX_BODY`'s tail, which has the same shape.

kcheck then passed, and the logits found what it does not look for:
Qwen3.5-0.8B's hash moved with the thread count, on the Spark's gcc and
clang alike (13448fe0 at -t 1, 1e46654f at 2, a57d274d at 4, 231eb969 at
8), and two runs at -t 4 on armlet, whose split between its A76s and A55s
comes from timing them, differed from each other. The conv's channels past
its last group of four summed their taps as `y += wc[r] * hist[r]`, two
roundings with the flag off where a group's `vfmaq` is one, and where a
thread's range of channels ends decides which channels fall in that tail.
At -t 1 one range covers all 6,144 channels, leaves no tail, and already
wrote the final hash. kcheck's conv case checks its split against a double
reference to a tolerance, not against the whole run to the bit, and
tests/detcheck.py, which runs pools of two and three threads, runs SmolLM2
and Granite, neither with a conv. `fmaf` there, and in the delta rule's two
tails (dv past the last four, which no file has), and every hash was then
one at every count.

**Time** on pi5a, `pinfer bench`, one warm-up a file, then two rounds of
A B B A; tok/s, the four runs' range and median:

| file | prefill a | prefill b | decode a | decode b |
|---|---|---|---|---|
| Qwen3.5-0.8B | 182.3-185.2 (183.7) | 180.5-181.9 (181.2) | 15.5-15.7 | 15.3-15.7 |
| LFM2.5-350M | 455.0-457.8 (456.2) | 455.8-458.1 (457.4) | 45.5-45.9 | 45.2-45.7 |
| Llama-3.2-1B | 120.7-123.9 (123.7) | 121.9-124.2 (124.0) | 12.8-13.0 | 12.7-12.9 |
| SmolLM2-135M | 869.8-876.0 (873.8) | 851.8-872.1 (870.9) | 68.1-68.9 | 67.6-69.0 |
| Gemma 4 E2B | 56.8-58.0 (57.9) | 57.5-58.3 (57.8) | 5.6 | 5.6 |

That round ran on b before the conv's and the delta rule's tails took
`fmaf`. The six files without a conv wrote the same hashes before those
edits and after, so the code they changed does not run for them.
Qwen3.5-0.8B was timed again on the final b, beside c, in two rounds of
A B C C B A:

| | prefill | decode |
|---|---|---|
| a | 183.3-184.6 (184.2) | 15.6-15.7 |
| b | 181.0-182.0 (181.8) | 15.4-15.8 |
| c | 182.8-184.4 (184.2) | 15.5-15.8 |

**nll**, a against b on pi5a. Eight slices of 7,600 characters, each cut
at a paragraph: README.md at 5, 30, 55 and 80% of its length, and
docs/tool-calling.md, docs/schema-automaton.md, docs/steering.md and
docs/MEMORY_SAFETY.md. `pinfer ppl -c 2048 -t 4 --dump-nll`; the mean of
the eight slices' changes, with t from their spread (df 7). Beside it is a
null control: the Spark's clang build of a against its gcc build of a. That
is one source under each compiler's own fusing, which is what each
compiler's users get today.

| file | b against a | t | null: clang's a against gcc's | t |
|---|---|---|---|---|
| Qwen3.5-0.8B | +0.0079% | +0.51 | -0.0428% | **-3.73** |
| LFM2.5-350M | -0.0102% | -0.16 | +0.0062% | +0.19 |
| Llama-3.2-1B | -0.0045% | -0.49 | +0.0066% | +0.52 |

Single slices read |t| up to 1.75 on Qwen3.5 and Llama. LFM2.5 reads up
to 5.73, in both directions (-3.68, -5.73, +5.44, +3.89), and its null up
to 2.99. That is the per-slice scatter the 2026-10-05 entry ("the conv's
SiLU") found.

The null put clang's Qwen3.5 build of the unchanged tree 0.043% under
gcc's, and it was also below every other build measured. Against b, on the
Spark's clang, these read:

- core/forward.c at fast: -0.015%;
- this file, arch/qwen35.c, core/head.c or core/cli.c at fast alone, or
  the rest of core/ together: 0.000%, the same bits;
- b at fast throughout: -0.015%;
- a at off throughout: -0.014%;
- c: -0.021%.

None of those passed |t| 1.7. On eight other slices, six of WikiText and
two of the design brief, it does not hold: clang's a reads +0.014% against
gcc's (t +0.95), and b reads +0.008% against gcc's (t +0.40) and -0.006%
against clang's (t -0.52). So the null was a draw, and the eight README and
docs slices drew it together. Slices of one corpus share a perturbation's
luck, so t over them is not t over independent texts.

**The conv's exp.** c puts the whole 1.3% on the conv's `pn_expf`; with
the flag alone, Qwen3.5 reads a's median. The C library's `expf` was
digested over all 4,278,190,082 floats that are not NaN (FNV-1a over the
results' bits):

| library | digest | floats off `pn_expf` |
|---|---|---|
| glibc 2.39 (the Spark) | 72d7d9dab8663fd2 | 170,646 |
| glibc 2.41 (pi5a) | 72d7d9dab8663fd2 | 170,646 |
| the arm64 `.exe` (armlet) | 72d7d9dab8663fd2 | 170,646 |
| macOS 27.0.1 | 1b0ebf01dba19080 | 2,041,856 |

So c is also one bit pattern on Linux and Windows arm64: its Qwen3.5-0.8B
logits are 823517e0463b2726 on pi5a and on armlet at -t 1 and 4, and its
other six files write b's hashes. Only the Mac's libm stands apart, and it
is more than the conv's `expf`. The RoPE probe on the Mac (Apple clang 21,
macOS 27.0.1) has the double frequencies differ from glibc's for 11 of the
18 bases and widths, and the float tables for five of them (1e4 at 128 and
256, 1e5 at 64, 128 and 256): alike through position 4,095, then apart
somewhere in 4,096-8,191 and in each block of 4,096 from 20,480 to 32,767.
b's logits on the Mac are Linux's on the paragraph, and are not promised
past 4,096 positions.

**Kept: c.** On pi5a it costs nothing measurable: Qwen3.5-0.8B's prefill
reads a's median, 184.2 tok/s, and the other four files read within their
spread. Its nll against a is -0.0132% (t -1.52) on Qwen3.5-0.8B over the
README and docs slices, and on the other two files it runs b's code. It is
one bit pattern on Linux and on Windows arm64 at every thread count tried.
b's further 1.3% of Qwen3.5's prefill would buy only a Mac's Qwen3.5, and
only below 4,096 positions, past which the Mac's RoPE tables part from
glibc's for some bases. Both of the Mac's gaps are core/libm.h's to close
(a four-lane pn_exp for the conv, to be priced against the scalar one's
1.3%, and RoPE's frequencies and tables computed there), and they wait for
a reason. tests/kcheck.c now holds the conv's
split to the whole run bit for bit, and check-det runs Qwen3.5-0.8B, whose
twenty logits runs take 29 s on pi5a and 8 s on the desktop.

# 2026-10-27 — kcheck's conv split, at every position

The bit-exact split check that went in with c could not fail. It compared
the run split as one position over two pieces of channels, then the other
positions over all of them, against the whole run. At the first position
the carry is zero, so every tap but the current one adds an exact zero and
one rounding or two give the same bits; at the others the channels were
split as in the whole run. On the Spark (gcc 13), the conv's tail put back
as `y += w[r] * hist[r]` under -ffp-contract=off passed it.

It now runs both pieces of channels over every position. On the Spark,
gcc 13 and clang 18: c's tree passes, 0 failures; with the old tail put
back it fails 14 values on each, first at position 1 of channel 0. The
same check found the avx2 and neon tails split-dependent in kcheck's own
builds (their CLIMB.md, the same date), though not in their pinfer
builds.

# 2026-11-27 — Ling 3.0's kernels as measured on the Mac branch (M4 Pro, pi5-8gb; reported, not re-run here)

The Ling 3.0 work (arch/ling3.c, core/moe.c, the KDA slices, the panel
tails) was written and measured on a branch built on a copy of the tree,
then rebased onto main. Its comments cite the numbers below. They were
reported by the session that took them, with these conditions. **The M4 Pro
was in use while it measured, so its rows are not quiet-board rows.** Only
the Pi 5's are (pi5-8gb, gcc 12.2.0, neon-dp, 4 threads, throttled=0x0 on
every run). M4 Pro: Apple clang 21.0.0, neon-dp, -mcpu=cortex-a76, 8
threads. File: Ling-3.0-tiny q4_k (`--type q4_k --lmhead q6_k --promote
exp_down,v_b,w_down`). Method: `PN_BENCH_PP=.. PN_BENCH_TG=.. pinfer bench`,
the commit before and the commit after built and run alternately.

- **Decode experts in two pool rounds (36ea6fb against 5f04eb1; core/moe.c).**
  M4 Pro, pp 512 / tg 128, two pairs: decode 149.3, 152.5 -> 198.2, 197.6;
  prefill 676.6, 694.5 -> 695.8, 692.6. Pi 5, pp 256 / tg 64, two pairs:
  decode 13.9, 14.0 -> 14.2, 14.2; prefill 87.0, 87.6 -> 88.5, 89.2. The Pi's
  +2% decode rests on two pairs, which is thin.
- **A prompt chunk's experts in waves (pn_k_batch_experts; kept off on
  neon-dp).** M4 Pro, pp 512 / tg 0, one binary switched by environment,
  three pairs: per-expert 670.3, 652.6, 634.2; waves 626.6, 612.0, 597.7. The
  waves lost every pair, by 6-7%. A wave-size sweep (128/192/256/400) gave
  643/620/606/617, inside the noise. Strix Halo's 896 -> 972 is avx2's, in
  backend/avx2/CLIMB.md ("Ling 3.0's experts on Strix Halo").
- **The 2- and 3-column panel tails (36ea6fb).** Kernel only: one thread,
  a bench outside the tree (panelbench.c), best of 7, random q4_k 1024x1536,
  M4 Pro, a single run each. T=6 116.6 -> 99.6 us, T=2 92.8 -> 80.0 us. The
  Pi 5 showed the same shape. End to end it is inside the bench's noise.
- **KDA chunks in column slices (9b65112 against 36ea6fb).** Pi 5, pp 256 /
  tg 32, three pairs: prefill 88.7, 89.0, 88.6 -> 90.1, 90.1, 89.7 (+1.2%);
  decode unchanged (one token keeps kda.h's order). A stage timer, not in
  the tree, put the recurrence at 1584 -> 1480 ms. The prompt's time on the
  Pi by stage, from the same timer: MoE 59%, KDA projections 17.5%,
  recurrence 7.3%, conv + l2 norm 3.4%. The gate's two expf, replaced by a
  constant, changed nothing measurable (1522/1487 against 1585/1577 ms).

None of these went through kcheck-then-measure on a quiet board as the
hill-climb asks. They stand as the reasons the code has its shape, and the
Pi 5 rows are the ones to re-measure before any of them decides a further
change.

## KDA's one token, fused like its chunk (2026-11-30)

tests/kcheck's `kda chunk` failed 3 of 5 on neon-dp (T=64, T=3, and dk=7
dv=20 T=5), on a Pi 5 with gcc 14.2 (Debian 13) and on another with gcc
12.2, at a3c142c. The chunk kernel (kda_slice) writes vfmaq; one token and
ref run backend/kda.h's C, whose `a += b * c` this backend's
-ffp-contract=off leaves unfused. So on a Pi a prompt and the tokens after
it rounded the KDA update apart, and neither matched ref bit for bit. avx2
passed only because its build lets the compiler contract that C.

Hypothesis: write kda.h's three multiply-adds as fmaf(), which every build
fuses, in the order the SIMD chunks already use.

- kcheck on neon-dp (Pi 5, gcc 12.2): 5 of 5 kda chunk cases bit-identical
  to ref and to one token at a time; 0 failures. avx2 and ref: 0 failures.
- avx2, Ling-3.0-tiny: prompt logits and a 60-token greedy reply hash the
  same before and after (the compiler had fused these already).
- Pi 5 (16 GB), Ling-3.0-tiny q4_k, `ppl -c 2048 -t 4 --dump-nll`, four
  4,000-character slices of README.md cut at a paragraph at 10, 35, 60 and
  85% of its length: the nll dumps are byte-identical before and after
  (perplexity 10.2047, 28.9270, 32.3986, 18.9736). A prompt goes through
  the chunk kernel, which did not change.
- Decode does change: greedy 200-token replies to four prompts diverge in
  three, at characters 543, 478 and 193. What one token computes is now the
  chunk's bits, which kcheck holds; a paired nll through one-token steps
  was not possible, as ppl with the chunk forced to 1 (a test-only patch,
  not kept) gave a non-finite logprob at token 0 on Ling, before and after,
  while Qwen3.5-0.8B scored normally under the same patch.

Kept.
