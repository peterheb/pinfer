# backend/neon-dp — measurement log

Board: Raspberry Pi 5, 4 GB, 4x Cortex-A76 @ 2.4 GHz, Debian 6.18, gcc 14.2.
Model: `models/minicpm5-1b.pnf` — MiniCPM5 1B, official Q4_K_M repacked,
802.6 MB on disk.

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
| c2 | LTO is not enough on its own: the two attention kernels are ~1000 instructions each and sit just past the default inline budget, so whether they land *inside* the attention loop is a coin toss that moves with the size of unrelated files. | **yes, and it bites.** A day's commits elsewhere in `core/` grew the LTO unit and the kernels stopped being inlined: prefill fell 133.4 -> 128.1 with no change to any file in this directory. `nm -S` tells you which build you have — if `pn_k_attn_scores` is a symbol, it is not inlined. Fixed with `-finline-limit=3000`, probed. | **kept** (Makefile) |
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
| lfm2.5-1.2b-qad | before | 94.9 | 14.8 |
| lfm2.5-1.2b-qad | after | 96.5 | 14.6 |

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
