# backend/avx2 — the climb

Every number a change to `kernels.c` had to show before it was kept, and the
ones that were rejected. The rule is `tests/climb.sh`'s — a change is kept only
if it moves `bench` on a real file by more than the run-to-run spread — with
one local amendment, because this box does not behave like a Pi: see
[the drift](#the-hazard-on-this-box-the-machine-is-not-stationary). Rejected
hypotheses stay in the log; they are the cheapest thing to hand the next
person.

## The box

| | |
|---|---|
| CPU | AMD Ryzen 9 9950X, Zen 5, 16 cores / 32 SMT threads |
| RAM | 30 GB visible to WSL2, DDR5 |
| OS | WSL2, Linux 6.18.33.2-microsoft-standard-WSL2 |
| compiler | gcc 15.2.0, `-O3 -flto=auto -finline-limit=3000 -mavx2 -mfma -mf16c` |
| models | `minicpm5-1b.pnf`, `lfm2.5-1.2b.pnf`, `lfm2.5-350m.pnf`, `spark-1.7b.pnf` |

`tests/climb.sh` is the ssh form of the loop; this backend is built and
measured on the machine it targets, so the same steps were run locally —
`make BACKEND=avx2 && make BACKEND=avx2 check-c && ./tests/kcheck <file> &&
./tests/membw <file> && ./pinfer bench <file> --no-warm -t 16` three to five
times, medians reported, spread shown.

## The ceiling

`tests/membw` on `models/minicpm5-1b.pnf`:

| threads | GB/s | | threads | GB/s |
|---|---|---|---|---|
| 1 | 51.74 | | 12 | 70.09 |
| 2 | 60.20 | | 14 | 72.51 |
| 4 | 61.64 | | **16** | **72.81** |
| 8 | 64.01 | | 17 | 71.48 |
| 10 | 67.23 | | 20 | 69.98 |

A pure read loop climbs to the low 70s at 14–17 threads and is flat to 32
(70.6). Per file at 16 threads: minicpm5-1b 72.81, lfm2.5-1.2b 71.33,
lfm2.5-350m 69.53 (77.59 at 12 — the 250 MB file gets some L3 reuse),
spark-1.7b 68.94. One reader gets 51–52 GB/s on every file, which is the
number that makes the thread policy below uninteresting: a single Zen 5 core
already has 71% of the machine's streaming bandwidth.

**`membw` itself moves by 5% across a session on this box** — 16 threads read
73.56, 72.81 and 68.52 GB/s in three sweeps an hour apart, with nothing else
running. Every ratio below is quoted against a `membw` taken in the same
window.

## Where it ends up

`./pinfer bench <file> --no-warm -t 16`, avx2 and ref run alternately in one
window (five pairs), medians. "read/token" is the bench line's own weights
figure and counts no KV cache.

| model | read/token | ref prefill | **avx2 prefill** | ref decode | **avx2 decode** |
|---|---|---|---|---|---|
| MiniCPM5-1B Q4_K_M | 677.3 MB | 123.4 | **1143.0** | 56.4 | **91.8** |
| LFM2.5-1.2B QAD-Q4_0 | 788.2 MB | 101.7 | **804.0** | 62.8 | **84.2** |
| LFM2.5-350M QAD-Q4_0 | 249.9 MB | 351.0 | **2698.4** | 182.3 | **272.0** |
| Spark-X2.5-1.7B q4_1 | 1186.7 MB | 66.7 | **568.7** | 30.2 | **50.8** |

At the default `-t 32` (every online *thread*, which is two per core):

| model | ref prefill | avx2 prefill | ref decode | avx2 decode |
|---|---|---|---|---|
| MiniCPM5-1B | 148.7 | **1319.0** | 39.1 | **62.6** |
| LFM2.5-1.2B | 124.1 | **1028.3** | 49.3 | **58.7** |
| LFM2.5-350M | 390.0 | **2797.0** | 128.4 | **199.0** |
| Spark-X2.5-1.7B | 78.1 | **677.5** | 22.3 | **36.1** |

Prefill is 8–9× `ref` and decode 1.3–1.7×, which is the right shape: `ref`'s
scalar dot is auto-vectorised well enough that decode was already partly
bandwidth bound, and prefill was not.

### B and F

Decode at `PN_BENCH_PP=8`, so the KV cache is nearly out of the picture and
what is left is weight bytes plus the fixed cost, `-t 16`, medians of three:

| model | bytes | ms/token | implied GB/s | `membw` same file | of ceiling |
|---|---|---|---|---|---|
| MiniCPM5-1B | 677.3 MB | 10.309 | 65.70 | 72.81 | 90% |
| LFM2.5-1.2B | 788.2 MB | 11.723 | 67.23 | 71.33 | 94% |
| LFM2.5-350M | 249.9 MB | 3.570 | 70.00 | 69.53 | 101% |
| Spark-X2.5-1.7B | 1186.7 MB | 18.248 | 65.03 | 68.94 | 94% |

Least squares of `t = bytes/B + F` over those four:

> **B = 64.0 GB/s, F = −0.4 ms/token**

A negative F is not a fixed cost, it is the fit saying **F is not resolvable
here**: the four points are equally well described by F = 0 and B = 67.0
GB/s, and −0.4 ms is smaller than the drift between two `membw` sweeps. The
honest statement is that at `pp=8` a decode step on this machine is weight
streaming at **65–70 GB/s, 90–101% of what `membw` reads on the same file**,
and everything else is under half a millisecond. The Pi 5's F of 4.6–7.3 ms
has no analogue here because the fixed work — attention, norms, 169 pool
barriers — is the part that got 20× faster along with the clock.

The gap to `membw` at the full 512-token prompt is the KV cache, which the
bytes column does not count: MiniCPM5-1B reads 24.0 KB/token over ~544
positions, 13.1 MB, and 10.309 ms at `pp=8` becomes 10.893 ms at `pp=512`.

**Decode is not arithmetic bound and there is nothing left in this file for
it.** One reader, pool of 16, `pp=8`: 45.5 tok/s, i.e. one core alone pushes
30.8 GB/s of weights through the q4_1 dot. Sixteen of them only have to
supply 65.7/16 = 4.1 GB/s each, a **7.5× compute margin**. Making the dot
cheaper cannot move decode; only bytes per weight could, and §"Could narrower
weights be faster?" in the README settles that.

## The log

Baseline: the first version that passed `kcheck` — four weight rows folded
into the four lanes of a VPHADDD tree, `pn_k_gemv_threads` = `n_pool/2`, no
prefetch. Columns are minicpm5-1b / lfm2.5-350m at `-t 16`, medians.

| # | hypothesis | prefill | decode | kept |
|---|---|---|---|---|
| — | baseline | 854.5 / 2116.4 | 88.6 / 268.2 | — |
| H1 | `pn_k_gemv_threads` should be `n_pool`, not `n_pool/2` | — | 89.6 at 16 vs 81.6 at 8 | **kept** |
| H2 | the prefill panel earns its keep against a per-row loop | 854.5 / 2116.4 vs 733.5 / 1713.5 | unmoved | **kept** |
| H3 | `PN_PC`: how many columns per loaded panel block | 2 → 863.5 / 2087.7, 4 → 854.5 / 2116.4, 8 → 818.9 / 1921.3 | unmoved | 4 |
| H4 | software prefetch in the decode dot | unmoved | 88.0 → 91.8 | **kept (NTA only)** |
| H5 | build flags: `-mtune=native`, `-mavxvnni`, `-march=native` | +0% / +6.7% / +6.5% | +0% / +0% / +4% | flags unchanged |
| H6 | kill the VPHADDD tree: an 8-row panel whose lanes *are* the rows | 872.5 → 949.8, 2056.6 → 2311.0 | unmoved | **kept** |
| H7 | hold the eight panel vectors across the four columns | 955.0 → 1153.3, 2255.0 → 2668.9 | unmoved | **kept** |
| H8 | pack the panel with a hand-written 8×8 dword transpose | 1141.0 vs 1136.0 | unmoved | reverted |
| H9 | `PN_PC` again, now that the loads are hoisted | 2 → 1106.3, 4 → 1128.1, 6 and 8 worse | — | 4 |

**H1 — the whole pool, and the lever is not this function.** Decode tok/s on
minicpm5-1b, medians of five, `PN_GEMV_THREADS` against the pool size:

| pool `-t` | 1 | 4 | 6 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| 16 | — | — | 80.4 | 81.6 | 85.8 | **89.6** | — | — |
| 24 | — | — | 78.0 | 78.4 | 78.8 | 79.0 | **82.3** | — |
| 32 | 31.3 | 63.7 | 66.4 | **66.7** | 64.3 | 62.6 | 52.6 | 63.2 |

The whole pool wins at 16 and at 24. At 32 it does not — 8 readers read 6%
above 32 — but a 32-thread pool's spread is 10% against 1% at 16, so that is
inside the noise and the rule rejects it. What is *not* inside the noise is
the pool size itself, and that is `core/`'s to pick, not this file's:

| pool `-t` | 8 | 12 | 14 | 16 | 18 | 20 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| prefill | 804.6 | 877.0 | 800.8 | 867.7 | 906.7 | 951.7 | 1091.1 | **1119.0** |
| decode | 85.1 | 87.9 | 88.6 | **89.2** | 86.9 | 85.0 | 82.3 | 63.2 |

Decode peaks at one thread per *physical* core and loses 29% at two per core,
because two hardware threads sharing one load/store unit fetch no faster than
one. Prefill is compute bound and gains 22% from the second thread. So the
right answer on this machine is `-t 16` for generation and the default for a
long prompt, and no setting of `pn_k_gemv_threads` substitutes for it: telling
a 32-thread pool to use 16 of its threads is not the same as having 16, since
nothing pins them and the OS is free to put both on one core.

**H2 — the panel is worth 16–24% of prefill.** Compiled with the panel loop
removed so every row goes through `pn_dot_row`: prefill 854.5 → 733.5 on
minicpm5-1b and 2116.4 → 1713.5 on lfm2.5-350m. Decode does not touch the
panel and does not move.

**H4 — PREFETCHNTA, and only NTA.** This is the one place where an x86 desktop
disagrees with both ARM backends, which measured `PRFM` slower at every
distance. Decode on minicpm5-1b, medians of five, interleaved:

| | decode | |
|---|---|---|
| no prefetch | 88.0 | (85.8–89.6) |
| 1 KB ahead, `__builtin_prefetch(p,0,3)` — all cache levels | 87.9 | (86.7–88.8) |
| 1 KB ahead, `__builtin_prefetch(p,0,0)` — non-temporal | **91.8** | (91.4–92.9) |

256 B, 512 B and 1.5 KB with NTA all read 91–92, so the distance is not
delicate and the *temporal hint is the entire effect*. That is the physics:
sixteen cores streaming 677 MB of weights per token have no use for any of it
a second time, and a prefetch into L2/L3 evicts what the KV cache and the
activations actually want. Prefill is unmoved (869.8 against 867.7) because
its weights come out of L1 through the panel and never enter this loop.

**H5 — the shipped flags are the ones the file asks for.** Paired runs on
minicpm5-1b, A = `-mavx2 -mfma -mf16c`:

| B | prefill | decode |
|---|---|---|
| `-mtune=native` | 823.2 vs 824.2 | 80.4 vs 81.4 |
| `-mavxvnni` | **891.5 vs 835.2** | 83.8 vs 83.2 |
| `-march=native` (AVX-512 and all) | **909.6 vs 854.4** | 90.6 vs 87.2 |

`-mtune=native` is worth nothing, unlike the A72 where it bought 5% of
prefill. AVX-VNNI is worth 6.7% of prefill and is most of what `-march=native`
buys, which is the expected answer: `VPDPBUSD` replaces the
`VPMADDUBSW`+`VPMADDWD` pair, and `pn_dot32` already has the guarded path, so
a build with `-mavxvnni` in `CFLAGS` picks it up and a build without pays
nothing for it. The Makefile still pins `-mavx2 -mfma -mf16c` so that an
`avx2` binary is the same instructions on every x86-64 machine that can run
it, and decode — which is what the backend exists for — does not move either
way.

**H6 — the horizontal fold was a quarter of prefill.** The first panel put one
row in each lane of a `VPHADDD` tree, three 256-bit hadds per block per
column. Replacing the tree with three plain `VPADDD` (wrong answers, timing
only) took prefill from 863.3 to 1070.9 on minicpm5-1b and 2035.6 to 2520.6 on
lfm2.5-350m: the tree cost **24%**, because `VPHADDD` is three to four uops
where `VPMADDUBSW` is one.

The fix is a layout, not a cheaper tree. `VPMADDWD` reduces four adjacent
bytes into one int32 lane, so interleaving *eight* rows four bytes at a time
makes lane `r` of the result row `r`'s own partial sum — no reduction at all —
and the activation operand becomes a single `VPBROADCASTD` shared by all eight
rows. That is neon-dp's by-element `SDOT` panel reached through the pairwise
reduction instead of a lane index. Paired, medians of four: 872.5 → 949.8 and
2056.6 → 2311.0. An 8×8 transpose replaced a 4-lane fold and the eight scales
now arrive as one `VCVTPH2PS` of 128 bits instead of 64.

**H7 — and then hold the panel across the columns.** With the fold gone the
inner loop was reloading the same eight 32-byte panel vectors for each of the
four columns. Hoisting them into an array declared outside the column loop —
eight ymm live, which fits — is worth another 18–21%: 955.0 → 1153.3 and
2255.0 → 2668.9. Between H6 and H7 prefill is up 32% from the hadd version.

**H8 — reverted.** The panel packer scatters sixty-four four-byte groups per
block with `memcpy`. A hand-written 8×8 dword transpose (24 AVX2 shuffles)
measured 1136.0 against 1141.0 and 2683.8 against 2674.2 — identical. gcc
already does something reasonable with the small `memcpy`s, and packing is
amortised over 64 columns, so it is not where the time is. Twenty-five lines
of shuffles for nothing is a bad trade; reverted, and the comment in
`pack_panel` records the measurement so nobody tries it twice.

**Not tried, with the arithmetic.** A 16-row panel would need sixteen weight
vectors live where AVX2 has sixteen registers, so H7's hoist would spill; the
op count falls from 4.6 to 4.1 per 32 MACs, ~11%, and the spill would eat it.
An 8-block accumulator group in the *decode* dot would remove one fold and one
FMA per 256 weights — and decode has a 7.5× per-core compute margin, so by
construction it cannot move.

## The hazard on this box: the machine is not stationary

A Pi's hazards are the governor and a shared board. This machine's is that a
9950X under sustained AVX2 load, in WSL2, gets slower as the session goes on
and faster again when it rests. Measured, with nothing else running and the
same binary:

| | prefill | decode | `membw` @16 |
|---|---|---|---|
| start of a session | 857.3 | 91.9 | 73.56 |
| forty minutes of benching later | 826.4 | 81.6 | 68.52 |

That is 11% of decode, which is larger than most of the rows in the log above.
**So every comparison in this file is paired**: both binaries are built first,
then run alternately in one window, A B A B A B, and the medians compared.
Measuring A for five minutes and then B for five minutes on this box produces
a result whose sign is set by the order. The first prefetch sweep was run that
way by accident and only survived because the losing variants happened to be
interleaved between the winning ones.

The second hazard is the page cache. `--no-warm` measures DRAM only if the
file is already resident; `free` should show the model's bytes in `buff/cache`
and `/proc/pressure/io` should be flat before a run.

## Correctness

* `make BACKEND=avx2 check-c`: `tests/fp16check` and `tests/kcheck`, 0
  failures, and `./tests/kcheck models/minicpm5-1b.pnf` and
  `./tests/kcheck models/lfm2.5-350m.pnf` (real weight rows, and the
  64402-row `lm_head` whose last thread gets a row count that is not a
  multiple of the panel) also 0.
* `kcheck` runs the int8 gemm over every `(r0, r1)` cut in
  `{0,1,3,4,7,rows/2,rows}`, so the 1-to-7-row tail that falls off an 8-row
  panel goes through `pn_dot_row` and is checked against the double-precision
  reference at every width.
* `pn_k_quantize_row_i8` is **bit-identical to `backend/ref`'s** — every
  int8, every block scale and every block sum — over 16.4M values with both
  activation orders, all-zero blocks, and inputs scaled by 1e-6 and 1e4. The
  three float operations are written in ref's order (multiply, add a signed
  half, truncate) precisely so that they are, since `_mm256_round_ps` rounds
  halves to even where the reference rounds them away from zero.
* `pn_k_f16_to_f32` is bit-identical to `pn_f16_to_f32_portable` for all 65536
  half patterns, and `pn_k_f32_to_f16` / `pn_k_store_f16` for 12.8M floats
  including NaN, infinity and both subnormal ranges — the hardware keeps a
  NaN's payload where the portable version canonicalises it, which is the one
  case the scalar function hands back to the portable code.

### Agreement with `ref`, on this host

`logits --ids 0,130072,8448,220 --top 5`, same file, same ids, `ref` built
from the same tree:

| | `minicpm5-1b` top logit | max |Δ| over the listed logits |
|---|---|---|
| `PN_NO_I8=1`, avx2 vs ref | 17.1009 vs 17.1013 | **4e-4** |
| int8, avx2 vs ref | 17.0935 vs 17.1510 | **0.058** |

and on `lfm2.5-350m.pnf`, the file whose 64402-row `lm_head` runs through
the ragged tail: 14.9703 vs 14.9701 on the fp32 path, 14.8853 vs 14.8819 on
the int8 path. Top-5 tokens and their order match on both files and both
paths. The fp32 agreement settles the tail: both backends walk exactly the
same rows. On the int8 path the two are 0.058 apart while each is 0.05–0.07
from the exact fp32 answer, so the difference between the backends is the
same size as the quantisation itself: 24 layers of fp32 rounding accumulated
in a different order, not a different set of integers — `kcheck` proves the
integers.

### `tests/smoke.py` and one greedy answer that diverges

`make check` reports one failure, on `models/minicpm5-1b.pnf`, and it is
neither a stop-token bug nor an arithmetic one:

```
FAIL  'What is the capital of France?'   65 tokens (limit 60)
      The capital of France is **Paris**.  Paris is the largest ci...
```

The model stops cleanly; it just says more first. Greedy decoding at
`--temp 0` is chaotic, and the two backends' int8 logits differ by 0.058 out
of 17, which is enough to flip one token — `ref` writes "Paris." and this
backend writes "**Paris**", and from there the two answers are different
answers. With `PN_NO_I8=1` both backends produce the identical seven-token
reply, and the other three models pass all three smoke cases on both. Since
the quantised integers are identical (above), what is left is fp32 rounding in
a different summation order across blocks, which `backend/kernels.h` explicitly
allows. The rest of `make check` is clean: `tokcheck` 0 mismatches over ~950
strings on each of four tokenizer flavours, `template-check` 9 of 9 on all
four models including both `--think` variants.

One note on a file that is not this backend's fault:
`logits --ids 0,130072,...` on `lfm2.5-1.2b.pnf` returns NaN from **both**
backends, because 130072 is past that model's 64402-token vocabulary and the
embedding lookup reads whatever follows the tensor. In-range ids agree to 1e-4
on the fp32 path.

---

# Real kernels for q4_0, q4_k and q6_k — 2026-09-18

Three of the five weight types this backend loads reach `pn_k_gemm_i8` and fall
into a scalar "correct, not fast" loop: `q4_0` (every LFM2.5), `q4_k` and
`q6_k` (every K-quant build and the MiniCPM5 repacks). `pn_k_dequant_row` is
scalar for the same three. Only `q8_0` and `q4_1` have the
VPMADDUBSW/VPMADDWD kernels. This section is the baseline, taken before a
line of `kernels.c` was changed.

## The box, in this window

Same machine as the sections above (Ryzen 9 9950X, 16 cores / 32 threads,
WSL2, gcc 15.2.0, `-mavx2 -mfma -mf16c`). `tests/membw` on
`models/minicpm5-1b.pnf`, one sweep, this session:

| threads | GB/s | | threads | GB/s |
|---|---|---|---|---|
| 1 | 50.96 | | 12 | 72.29 |
| 2 | 59.47 | | 13 | 73.41 |
| 4 | 62.98 | | **14** | **74.21** |
| 8 | 63.60 | | 16 | 73.71 |
| 10 | 68.19 | | 20 | 72.27 |

and per file at 16 threads: lfm2.5-350m **78.74**, granite-4.0-350m 74.85,
llama-3.2-1b 69.33, minicpm5-1b 74.29, lfm2.5-1.2b 74.88, qwen3.5-2b 73.26.
That is the same 69–79 GB/s band the earlier sections measured (72.81 on
minicpm5-1b then, 74.29 now), so the hazard section's 5% session drift is the
right size and every ratio below is quoted against this window.

## The files, and what they are made of

`pinfer info -v`, bytes by tensor type:

| file | q4_0 | q4_1 | q4_k | q6_k | q8_0 | read/token |
|---|---|---|---|---|---|---|
| lfm2.5-350m | 69.3% | | | | 30.6% | 231.9 MB |
| lfm2.5-1.2b | 80.3% | | | | 19.6% | 723.4 MB |
| granite-4.0-350m | | | | **99.9%** | | 289.2 MB |
| llama-3.2-1b (+imatrix) | | | 46.2% | 53.7% | | 836.6 MB |
| minicpm5-1b (Q4_K_M repack) | | | 65.1% | 34.9% | | 570.1 MB |
| qwen3.5-2b (the yardstick) | | 61.0% | | | 38.5% | 1403.9 MB |

`llama-3.2-1b` is 46/54 by file bytes rather than the 69/31 the brief quotes,
because its 128256-row embedding is tied to the `lm_head` and is q6_k; by
*layer* tensors it is 69% q4_k. Either way both types are load bearing, which
is what the file was picked for.

## Baseline

`./pinfer bench <file> --no-warm -t 16`, five runs each, one process at a
time, file read once first so `--no-warm` measures DRAM and not the disk.
Medians, and the spread as (max − min) / median:

| file | prefill tok/s | spread | decode tok/s | spread |
|---|---|---|---|---|
| lfm2.5-350m (q4_0) | **450.2** | 8.8% | **244.5** | 4.6% |
| lfm2.5-1.2b (q4_0) | **146.5** | 2.5% | **80.4** | 2.1% |
| granite-4.0-350m (q6_k) | **26.0** | 1.5% | **16.3** | 1.8% |
| llama-3.2-1b (q4_k/q6_k) | **21.0** | 0.5% | **10.7** | 0.9% |
| minicpm5-1b (q4_k/q6_k) | **56.1** | 0.9% | **17.9** | 2.2% |
| qwen3.5-2b (q4_1, yardstick) | **620.7** | 2.5% | **43.1** | 0.9% |

and the same runs in milliseconds, which is what the ABBA comparisons below
are paired on:

| file | prefill ms (5) | median | decode ms (5) | median |
|---|---|---|---|---|
| lfm2.5-350m | 1093.0 1132.2 1137.4 1163.4 1193.5 | **1137.4** | 255.1 258.5 261.7 266.4 267.0 | **261.7** |
| lfm2.5-1.2b | 3438.4 3481.6 3494.0 3504.1 3524.2 | **3494.0** | 794.3 795.3 796.2 796.8 810.9 | **796.2** |
| granite-4.0-350m | 19378.7 19670.7 19683.8 19684.4 19696.3 | **19683.8** | 3896.4 3922.1 3934.1 3944.7 3971.1 | **3934.1** |
| llama-3.2-1b | 24254.1 24287.0 24335.5 24370.7 24389.3 | **24335.5** | 5950.2 5951.8 5994.2 6004.3 6008.2 | **5994.2** |
| minicpm5-1b | 9062.8 9096.4 9119.4 9124.0 9148.3 | **9119.4** | 3529.3 3548.3 3567.6 3580.5 3622.5 | **3567.6** |
| qwen3.5-2b | 817.2 821.1 824.8 827.7 837.7 | **824.8** | 1474.4 1480.9 1483.4 1484.8 1486.8 | **1483.4** |

**How far off the floor the three scalar types are.** Decode reads every
weight once, so `read/token ÷ ms/token` is the rate the kernel achieves and
`membw` on the same file is the ceiling:

| file | MB/token | ms/token | implied GB/s | `membw` | of ceiling |
|---|---|---|---|---|---|
| qwen3.5-2b (q4_1, has a kernel) | 1403.9 | 23.18 | 63.5 | 73.26 | **87%** |
| lfm2.5-350m (q4_0) | 231.9 | 4.09 | 59.5 | 78.74 | 76% |
| lfm2.5-1.2b (q4_0) | 723.4 | 12.44 | 60.9 | 74.88 | 81% |
| minicpm5-1b (q4_k/q6_k) | 570.1 | 55.74 | **10.7** | 74.29 | **14%** |
| llama-3.2-1b (q4_k/q6_k) | 836.6 | 93.66 | **9.4** | 69.33 | **13%** |
| granite-4.0-350m (q6_k) | 289.2 | 61.47 | **4.9** | 74.85 | **6%** |

The two q4_0 files are *not* the disaster the K-quants are, and that is worth
knowing before writing anything: gcc auto-vectorises the q4_0 scalar loop
(sixteen `uint8` lanes, a mask, a shift, two widening multiplies) well enough
to reach 76–81% of `membw` on decode. Prefill is where q4_0 is broken — 450
tok/s on lfm2.5-350m where the same model as q4_1 measured 2698 in the
section above, and 146 against 804 on lfm2.5-1.2b, because prefill is
compute bound and the scalar loop never reaches the panel.

The K-quants are broken in both directions. `tests/gemvbench` on
granite-4.0-350m, one decode step's matmuls, 16 readers, three passes:
**2.81 / 2.51 / 2.68 GB/s** against a 74.85 GB/s ceiling — **26× off**.

So the prize, stated before the edit:

* **q4_0 prefill** should reach the q4_1 panel's rate once the type gets into
  the panel: ~2700 tok/s on lfm2.5-350m and ~800 on lfm2.5-1.2b, i.e. **5–6×**.
* **q4_0 decode** has 19–24% of headroom to `membw`, no more.
* **q4_k and q6_k decode** should land where q4_1's does, 85–95% of `membw`:
  granite-4.0-350m **16.3 → ~140 tok/s**, llama-3.2-1b **10.7 → ~70**,
  minicpm5-1b **17.9 → ~100**. That is **6–9×**.
* **q4_k and q6_k prefill** should land where the panel puts q4_1, which on
  this box is 8–9× `ref`: **20–40×** on these three files.

`tests/gemvbench` builds here and is the fast instrument (a pass a second at
T = 1, one decode step's matmuls and nothing else). `tests/isabench` does
not — it is aarch64 inline asm and `#error`s on x86 — so the op counts below
are read off the object file and the ISA tables, not measured on this box.
