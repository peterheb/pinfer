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

## Hypotheses, written before the edit

| | | predicted |
|---|---|---|
| h1 | **q4_0 is q4_1's decode dot with the min computed.** ggml's nibbles put k = 0..15 in the low nibbles of the sixteen packed bytes and k = 16..31 in the high, which is exactly what `pn_nib32` already returns, and `pn_k_act_deinterleave` already says no for this type — so the activation is loaded straight and the only change is `-8d` computed instead of a second fp16 run loaded | decode inside the spread (it is already at 76–81% of `membw`); prefill 5–6× once the type reaches the panel |
| h2 | **the panel's scales go from fp16 to fp32.** q4_k's effective scale is `d*sc[s]` and q4_0's min is `-8d`; neither is an fp16 quantity, so widening at pack time is what lets all five types share one panel. It also moves 32 `VCVTPH2PS` per block per 64-column chunk down to 8 | q8_0 and q4_1 prefill unmoved or slightly up, and bit-identical, since fp16 → fp32 is exact |
| h3 | **q4_k is the q4_1 identity with a 6-bit unpack per super-block.** Four 32-byte loads, four ANDs, four shifts, eight `pn_dot32`s into eight accumulators — one per sub-block — and two `pn_fold4`s put the eight block sums in the eight lanes of one ymm where the eight scales are waiting, so 256 weights get ONE 8-wide float epilogue | decode to 85–95% of `membw`, i.e. 6–9× |
| h4 | **q6_k's −32 belongs on the activation side on this ISA, and it is not close.** `VPMADDUBSW` needs one unsigned operand; the raw six bits are 0..63 and `63*127*2 = 16002` fits, but `q−32` is signed and forces q8_0's `VPSIGNB` pair. On the panel only one of the two hoists out of the column loop, so the weight side costs 8 ops per 32 weights per column against the identity's 2 | the activation side, by ~15% of the panel's inner loop |
| h5 | **q6_k's two scales per activation block are nearly free on this panel.** The accumulator lane here is a ROW, so halving the unit from 32 weights to 16 does not change a single `VPMADDUBSW`; it only doubles the float epilogue, which is 6 of the 38 ops a block spends per column. neon-dp measured +33% for the same change because SDOT does four MACs an op | 38 → 40 ops per 256 MACs, +5%, so q6_k goes through the same panel rather than round a one-unpack-per-row loop |
| h6 | **`pn_k_dequant_row` vectorised for the three types.** Not a hot path — the fp32 fallback, the embedding lookup and the small f32 tensors — but it is what the `PN_NO_I8` logits gate compares, so it has to be **bit-identical** to the scalar loops it replaces. With `-ffp-contract=fast` that is a question, not an assumption | the object file of the version before this one has four `vfmsub132ss` in `pn_k_dequant_row`, so q4_k's `ds*nib − ms` IS fused and the vector form must use `_mm256_fmsub_ps`; q4_0's `(nib − 8) * d` is `vsubss` + `vmulss` and must stay two operations |
| h7 | **where q6_k's panel gets its per-16 activation sums.** The bias table is `T × cols/16` int32, built once per `pn_k_gemm_i8` call into the thread's scratch, and read as a `VPBROADCASTD` seed for each unit's accumulator rather than added afterwards. It is the only new scratch this section asks for and it is why `pn_k_scratch_bytes` grows | +12% of the panel's L1 traffic, 2 ops per 32 weights per column |

h4 and h5 are the two the brief asked to be priced both ways, and both are
priced by op count rather than by a sweep, because `tests/isabench` — the
instrument the ARM backends use for exactly this — is aarch64 inline asm and
does not build here.

## What the kernels are worth, measured

`./pinfer bench <file> --no-warm -t 16`, **A B B A x3 in one window per
file** — A the scalar-loop build of `main`, B this branch, both built first
and run alternately, six readings each, medians. A = B for the control file,
which is what says the window is honest.

| file | A prefill ms | B prefill ms | **prefill** | A decode ms | B decode ms | **decode** |
|---|---|---|---|---|---|---|
| lfm2.5-350m (q4_0) | 1177.8 | 181.7 | **6.48×** | 253.3 | 219.6 | **1.15×** |
| lfm2.5-1.2b (q4_0) | 3558.1 | 622.5 | **5.72×** | 786.5 | 704.0 | **1.12×** |
| granite-4.0-350m (q6_k) | 19546.3 | 209.7 | **93.2×** | 3944.2 | 337.6 | **11.68×** |
| llama-3.2-1b (q4_k/q6_k) | 24722.3 | 622.3 | **39.7×** | 5983.2 | 821.9 | **7.28×** |
| minicpm5-1b (q4_k/q6_k) | 8897.2 | 435.1 | **20.5×** | 3477.4 | 609.7 | **5.70×** |
| qwen3.5-2b (q4_1, control) | 819.6 | 829.3 | 0.99× | 1468.4 | 1472.0 | 1.00× |

in tok/s, which is the table the README would want:

| file | prefill | decode |
|---|---|---|
| lfm2.5-350m | 434.8 → **2818.2** | 252.7 → **291.4** |
| lfm2.5-1.2b | 143.9 → **822.4** | 81.4 → **90.9** |
| granite-4.0-350m | 26.1 → **2442.1** | 16.2 → **189.6** |
| llama-3.2-1b | 20.7 → **822.8** | 10.7 → **77.8** |
| minicpm5-1b | 57.5 → **1176.6** | 18.4 → **105.0** |
| qwen3.5-2b | 624.7 → 617.4 | 43.6 → 43.5 |

Spreads over the six readings were 0.9–5.6% on prefill and 0.7–4.6% on
decode, so every one of these but the control is many spreads wide.

**The control is the interesting row.** qwen3.5-2b is q4_1 and q8_0 only and
touches none of the new kernels — but it does go through the rewritten panel,
whose scales are now fp32 (h2) and whose packer is now five per-type
functions rather than one branch. 0.99× and 1.00×, and the logits are
byte-identical, so the panel rewrite costs nothing and h2 holds.

**Where decode ends up against `membw`**, using the same `read/token` the
bench line prints (which counts no KV cache, so these are lower bounds):

| file | MB/token | ms/token | implied GB/s | `membw` | of ceiling | was |
|---|---|---|---|---|---|---|
| lfm2.5-350m | 231.9 | 3.43 | 67.6 | 78.74 | **86%** | 76% |
| lfm2.5-1.2b | 723.4 | 11.00 | 65.8 | 74.88 | **88%** | 81% |
| granite-4.0-350m | 289.2 | 5.28 | 54.8 | 74.85 | **73%** | 6% |
| llama-3.2-1b | 836.6 | 12.84 | 65.2 | 69.33 | **94%** | 13% |
| minicpm5-1b | 570.1 | 9.53 | 59.8 | 74.29 | **81%** | 14% |
| qwen3.5-2b | 1403.9 | 23.00 | 61.0 | 73.26 | 83% | 83% |

h1 predicted q4_0 decode would not move because it was already at 76–81%;
it moved 12–15%, which is the whole of the gap it had, so the prediction was
right about the ceiling and wrong about there being nothing to collect. h3
predicted 85–95% of `membw` for the K-quants and llama-3.2-1b landed at 94%;
granite-4.0-350m at 73% is the one that did not, and §"granite is the one
that is not at the ceiling" below is what that is.

## The gate

* **`tests/kcheck`, 0 failures**, on the synthetic sweep (every type, `cols`
  32…512, `T` 1,2,3,4,7,8,64, every `(r0, r1)` cut, so the 1-to-7-row tail
  that falls off an 8-row panel is checked at every width) and on real weight
  rows of all six files.
* **`PN_NO_I8=1 pinfer logits <file> "<170 chars>" --all --json --top 10`,
  md5 IDENTICAL** between the scalar-loop build and this one on all six
  files. That is `pn_k_dequant_row` bit for bit, which is what h6 was about:
  q4_k needed `_mm256_fmsub_ps` because the scalar `ds*nib - ms` was already
  one `VFMSUB`, and q4_0 needed a separate subtract and multiply because
  `(nib - 8) * d` is not an FMA shape.
* **the int8 path differs, and by the size of the quantisation itself.**
  Matching on `(position, token id)` over the same prompt, largest `|Δlogit|`:

  | file | this build vs the scalar build | this build vs its own fp32 answer |
  |---|---|---|
  | lfm2.5-350m | **0.0000** (byte-identical) | 0.42 |
  | lfm2.5-1.2b | **0.0000** (byte-identical) | 0.33 |
  | qwen3.5-2b | **0.0000** (byte-identical) | 0.80 |
  | minicpm5-1b | 0.45 | 0.41 |
  | llama-3.2-1b | 1.55 | 1.03 |
  | granite-4.0-350m | 2.63 | 2.89 |

  The three unchanged-or-q4_0 files are byte-identical, which is worth
  stating: q4_0's new dot happens to sum its blocks in the order gcc had
  already auto-vectorised the scalar loop into, and q4_1/q8_0 only changed the
  *representation* of a panel scale. On the three K-quant files the two
  backends' int8 answers are as far apart as each is from the exact fp32
  answer — 24-40 layers of fp32 rounding accumulated in a different order, not
  a different set of integers. `kcheck` proves the integers.

## The climb: the prefill panel

Decode is done — 86–94% of `membw` on four of the five files, and the B and F
section above says there is nothing in this file for it. Prefill is a sixteen
core desktop's compute-bound half, so that is where the climb is.

**The instrument is `pinfer bench`, and `tests/gemvbench` is not.** It builds
here, unlike `tests/isabench` and `tests/q4kbench` which are aarch64 asm, but
its per-matrix `pthread_barrier` at sixteen threads is a much larger fraction
of a pass than it is on a four-core Pi. On qwen3.5-2b it reports 44.5 ms for
one decode step's matmuls where the engine does the whole token in 23.0; on
granite-4.0-350m, whose 197 matrices average 1.5 MB, it reports 45 ms against
the engine's 5.3. It is usable *paired*, as a same-file A/B, and the panel
numbers below were sanity-checked against it — but every verdict here is
`bench`, A B B A x3, medians of six.

| # | hypothesis | prefill, paired | decode | kept |
|---|---|---|---|---|
| c1 | the panel's adds belong in the int16 domain | **+8 to +15%** on all five files | unmoved | **kept** |

**c1 — eight VPMADDWD and eight VPADDD become seven VPADDW and one
VPMADDWD.** `VPMADDUBSW`'s output lane is the sum of two products, so for a
nibble type it is bounded by `2*15*127 = 3810` and all eight groups of a
32-weight block sum to at most 30480 — inside int16 — so one `VPMADDWD` at
the end drains the lot instead of one per group. A block's cost per column
goes from 38 ops to 30, and on the resource that is actually scarce it is
nearly half: `VPMADDUBSW` and `VPMADDWD` both want the two vector multiply
pipes and `VPADDW` does not, so 16 multiply-pipe ops a block become 9.

q6_k gets the same treatment with the pairing halved, because its quants
reach 63 and `2*63*127 = 16002` means only two fit in an int16 lane; sixteen
ops a 32-weight block become thirteen. q8_0 is left alone: `|w|` reaches 128
and `2*128*127 = 32512` fills a lane on its own.

`bench --no-warm -t 16`, A = the commit above, B = c1, A B B A x3, medians:

| file | A prefill ms | B prefill ms | | A decode ms | B decode ms |
|---|---|---|---|---|---|
| granite-4.0-350m (q6_k) | 210.9 | **195.2** | **+8.0%** | 334.5 | 335.9 |
| minicpm5-1b (q4_k/q6_k) | 429.8 | **381.8** | **+12.6%** | 606.9 | 604.0 |
| llama-3.2-1b (q4_k/q6_k) | 622.6 | **546.4** | **+13.9%** | 833.3 | 829.9 |
| lfm2.5-350m (q4_0) | 179.4 | **158.7** | **+13.0%** | 219.5 | 219.8 |
| qwen3.5-2b (q4_1) | 835.4 | **727.0** | **+14.9%** | 1466.8 | 1451.1 |

**The last row is not a control any more, it is a finding.** qwen3.5-2b is
q4_1 and q8_0, the two types this backend has had a kernel for since it was
written, and it gains 14.9% of prefill from a change that was made for the
three new ones. Every q4_1 file in the fleet gets it.

Integer addition is exact and associative, so summing the int16 partials and
draining once is the same int32 as draining eight times and summing — the
bound is what makes it legal, not an approximation. Measured rather than
argued: `logits --all --json --top 10` is **md5-identical** on both the int8
and the fp32 path, on all five files. `kcheck` 0 failures.

### The three that were rejected

| # | hypothesis | result |
|---|---|---|
| c2 | `PN_PC` again, now that a block is 30 ops instead of 38 | **4, unchanged** |
| c3 | the q6_k panel holds four weight vectors, not eight | **rejected**, inside the spread |
| c4 | load the panel's eight vectors inside the column loop, so gcc has registers left for the four accumulators | **rejected, and badly**: −20 to −34% |

**c2 — `PN_PC` is still 4.** Four variants built and run interleaved,
four readings each, prefill ms, medians:

| file | **4** | 2 | 6 | 8 |
|---|---|---|---|---|
| granite-4.0-350m | **194.6** | 204.9 | 219.1 | 218.9 |
| minicpm5-1b | **386.1** | 416.7 | 396.5 | 456.4 |
| llama-3.2-1b | **554.1** | 593.2 | 586.9 | 648.9 |
| lfm2.5-350m | **158.3** | 171.4 | 158.8 | 190.1 |
| qwen3.5-2b | **728.2** | 791.4 | 724.8 | 898.2 |

6 ties on the two files whose panels are narrowest and loses on the other
three; 8 is 8–23% worse everywhere. Same answer as H9, for a different inner
loop.

**c4 — and this is the useful one, because it says what the panel is bound
by.** The object file says gcc spills all four column accumulators to the
stack and read-modify-writes them once a block, while reloading the eight
panel vectors for each of the four columns. Both are symptoms of sixteen ymm
not being enough for `8 wv + 4 acc + d8 + m8 + temporaries`. Writing the
weight loads *inside* the column loop — telling gcc to stop trying to hoist
them, and freeing the registers the accumulators want — made prefill
**worse**, by 20% on llama-3.2-1b, 21% on minicpm5-1b, 23% on lfm2.5-350m and
34% on qwen3.5-2b, and did nothing on granite-4.0-350m. So the accumulator
spill is not the bottleneck and the H7 hoist is: a store-forwarded
accumulator costs less than eight extra L1 loads a column.

That also settles where the panel sits. Per 32-weight block per column it now
issues 8 `VPBROADCASTD`, 8 `VPMADDUBSW`, 7 `VPADDW`, 1 `VPMADDWD` and a
six-op float epilogue — **9 multiply-pipe ops for 256 MACs**, where the AVX2
ceiling without VNNI is 8 (one `VPMADDUBSW` covers 32 byte products and
nothing covers more). The inner loop is at **89% of what the ISA allows**,
and the co-critical resource is the load ports: 8 broadcasts plus two
amortised vector loads plus the two `VBROADCASTSS` of the epilogue.

**c3 — the q6_k panel's register pressure is real and does not cost.** Its
body holds eight weight vectors, two scale vectors, four accumulators and
eight int32 partials, and has the most stack traffic of the three panel
bodies in the object file. Splitting it so unit `u`'s four vectors run
against all four columns before unit `u+1`'s are loaded reads 193.1 ms
against 194.8 on granite-4.0-350m, 385.9 against 391.6 on minicpm5-1b, and is
a wash or slightly worse on the other three — every one of them inside the
run-to-run spread, so the rule rejects it. Recorded because the sign is
consistent and somebody with a sharper instrument may be able to collect it.

**Not tried, with the arithmetic.** A 16-row panel would let the eight
activation broadcasts serve 512 MACs instead of 256 — 64 ops per 512 MACs
against 2 x 32, **−12.5%** — but it needs sixteen weight vectors live where
AVX2 has sixteen registers in total, and c4 has just measured what happens
when the panel vectors stop being hoisted. Holding the eight broadcasts
instead and streaming the weights past them costs 16 loads a column where
there are now 2, which c4 prices at −20% and more.

## Where decode ends up, and what the last 5–18% is

Decode at `PN_BENCH_PP=8`, so the KV cache is nearly out of the picture, `-t
16`, against `membw` on the same file in the same window:

| file | MB/token | ms/token | implied GB/s | `membw` | of ceiling | matmuls/token |
|---|---|---|---|---|---|---|
| llama-3.2-1b | 836.6 | 12.69 | 65.9 | 69.33 | **95%** | 112 |
| minicpm5-1b | 570.1 | 8.82 | 64.6 | 74.29 | **87%** | ~130 |
| granite-4.0-350m | 289.2 | 4.70 | 61.5 | 74.85 | **82%** | 196 |

The residual is not the kernel and it is not the reader count. In absolute
terms it is 0.62 ms on llama-3.2-1b and 0.84 ms on granite-4.0-350m, which is
**5.5 and 4.3 microseconds per matmul** — the same number on both files, and
what differs is only how many matmuls a token has. granite-4.0-350m is a
28-layer 350M model whose 196 matmuls each end in a pool barrier; llama-3.2-1b
is 16 layers. That is `core/`'s dispatch, not this file's, and it is why the
B and F section above could not resolve F on files with fewer, larger
matrices.

**The reader count was re-measured on the file that most wanted it changed.**
`PN_GEMV_THREADS` against the default (the whole 16-thread pool) on
granite-4.0-350m, which is 99.9% q6_k, three readings each, decode ms:

| readers | 6 | 8 | 10 | 12 | 14 | 16 | **default** |
|---|---|---|---|---|---|---|---|
| decode ms | 379.6 | 371.1 | 360.8 | 352.1 | 341.0 | 339.2 | **337.7** |

Monotone: every reader helps, right up to the whole pool. neon-dp's
`n_pool * 3 / 4` answer for an all-q6_k file was a property of a board where
q6_k's unpack was issue bound at two readers; here one Zen 5 core has a 7.5x
compute margin over the 4.7 GB/s it has to supply, so `pn_k_gemv_threads`
keeps ignoring `q6k_file` and H1's answer stands.

## The instrument, and a warning for the next person

`tests/gemvbench` builds on x86 and `tests/isabench` and `tests/q4kbench` do
not (both are aarch64 inline asm and `#error` out). But **gemvbench is not
usable here as an absolute number**: it puts a `pthread_barrier` between
every matrix, and at sixteen threads on 197 matrices averaging 1.5 MB that
barrier is most of the pass. It reports 45 ms for one decode step's matmuls
on granite-4.0-350m where the engine does the whole token in 5.3, and 44.5 ms
on qwen3.5-2b against the engine's 23.0.

Worse, it is not even a clean *paired* instrument for the panel: c1 measured
+5.4 to +8.9% through gemvbench and +8.0 to +14.9% through `bench`, so the
barrier dilutes the very change it is supposed to isolate. On a four-core Pi
neon-dp's CLIMB.md says it reproduces to 0.4%; on a sixteen-core desktop it
does not. **`pinfer bench`, paired A B B A, is the instrument on this box**,
and every number in this section is one.

## Before and after

The whole branch against a build of `main`, one window per file, A B B A x3,
`--no-warm -t 16`, six readings each, medians. `membw` at the start of the
window read 73.71 GB/s on minicpm5-1b and 74.29 at the end of it.

| file | prefill tok/s | | decode tok/s | |
|---|---|---|---|---|
| lfm2.5-350m (q4_0) | 437.6 → **3177.3** | **7.26x** | 251.2 → **285.9** | **1.14x** |
| lfm2.5-1.2b (q4_0) | 142.5 → **942.0** | **6.61x** | 79.1 → **87.3** | **1.10x** |
| granite-4.0-350m (q6_k) | 26.2 → **2587.9** | **98.9x** | 16.2 → **186.8** | **11.50x** |
| llama-3.2-1b (q4_k/q6_k) | 20.9 → **910.2** | **43.5x** | 10.6 → **75.3** | **7.06x** |
| minicpm5-1b (q4_k/q6_k) | 57.0 → **1301.0** | **22.8x** | 18.1 → **101.5** | **5.59x** |
| qwen3.5-2b (q4_1/q8_0) | 612.9 → **694.5** | **1.13x** | 43.0 → 43.0 | 1.00x |

and in milliseconds, which is what the medians are taken on:

| file | A prefill ms (6) | B prefill ms (6) | A decode ms | B decode ms |
|---|---|---|---|---|
| lfm2.5-350m | 1169.8 | 161.2 | 254.8 | 223.8 |
| lfm2.5-1.2b | 3593.6 | 543.6 | 809.8 | 733.0 |
| granite-4.0-350m | 19562.8 | 197.8 | 3939.4 | 342.5 |
| llama-3.2-1b | 24463.3 | 562.6 | 6002.6 | 850.1 |
| minicpm5-1b | 8981.0 | 393.6 | 3524.9 | 630.2 |
| qwen3.5-2b | 835.3 | 737.2 | 1491.5 | 1487.5 |

Spreads were 0.8–13.4% on prefill and 0.8–5.5% on decode, and the 13.4% is
one slow first reading of the scalar build on lfm2.5-1.2b.

**The last row is the one to notice.** qwen3.5-2b touches none of the three
new kernels — and it is 13% faster at prefill with byte-identical logits,
because c1 changed the panel every type shares.

## Quality

* **`tests/kcheck`, 0 failures.** The synthetic sweep covers every type at
  `cols` 32…512 and `T` 1,2,3,4,7,8,64 over every `(r0, r1)` cut in
  `{0,1,3,4,7,rows/2,rows}`, so the 1-to-7-row tail that falls off an 8-row
  panel is checked at every width; and real weight rows of all six files.
* **`PN_NO_I8=1 pinfer logits --all --json --top 10`, md5 IDENTICAL** to the
  scalar-loop build on all six files: `pn_k_dequant_row` is bit for bit what
  it replaced.
* **the int8 path is byte-identical on three of the six** — lfm2.5-350m,
  lfm2.5-1.2b and qwen3.5-2b — and on the three K-quant files differs by as
  much as each differs from its own fp32 answer (2.63 against 2.89 on
  granite-4.0-350m, 1.55 against 1.03 on llama-3.2-1b, 0.45 against 0.41 on
  minicpm5-1b). Different summation order across blocks, not different
  integers; `kcheck` proves the integers.
* **paired perplexity, 2048 positions of `ppl.txt`, `--dump-nll` +
  `pinfer-tools nllcmp` against the scalar build:**

  | file | difference | t | verdict |
  |---|---|---|---|
  | granite-4.0-350m | **−0.09%** | **−0.41** | indistinguishable |
  | lfm2.5-350m | +0.00% | 0.00 | identical |
  | lfm2.5-1.2b | +0.00% | 0.00 | identical |
  | qwen3.5-2b | +0.00% | 0.00 | identical |
  | minicpm5-1b | −0.06% | −0.53 | indistinguishable |
  | llama-3.2-1b | +0.14% | 1.47 | indistinguishable |

  All six inside |t| < 2, and the paired standard error is 0.0010–0.0021 nats
  against an unpaired 0.066–0.087, which is the whole reason the comparison is
  paired.
* **`make check`: one failure, and it is the known one.** `tests/smoke.py` on
  `k2-horizon-0.9b.pnf`, "What is the capital of Paris?", over the 300-token
  limit. The scalar build writes 311 tokens and this one writes 337 — that
  file is a q6_k repack, so its int8 logits move by the requantisation
  footprint, greedy decoding at `--temp 0` is chaotic, and the two answers
  diverge after the first token they disagree on. Both fail; the case was
  failing before this branch. Everything else is clean: `fp16check`,
  `kcheck`, `jsoncheck` and `ropecheck` 0 failures, `tokcheck` 0 mismatches
  over ~950 strings on every tokenizer flavour, `template-check` 9 or 12 of 9
  or 12 on every model, and `smoke` PASS on the other twelve.

---

# Tonight's ARM wins, priced on the 9950X — 2026-09-24

Tree `38a1813` (main). Same box as above: Ryzen 9 9950X, WSL2, gcc 15.2.0,
glibc 2.43, `-mavx2 -mfma -mf16c`. Files: `minicpm5-1b` (q4_k/q6_k),
`llama-3.2-1b` (q4_k/q6_k), `qwen3.5-0.8b` (q6_k, Qwen3.5: conv SiLU and
gated norms), `lfm2.5-1.2b` (q4_0), `spark-x2.5-1.7b` (q6_k, GeGLU — the
only arch that calls `pn_k_geglu`), `granite-4.0-350m` (q6_k). The
instrument is `pinfer bench --no-warm -t 16` paired, per "The instrument,
and a warning for the next person" above; gemvbench is not used.

## Prices, before any edit

A scalar microbench on one core (`-O3 -mavx2 -mfma`, 426k elements, ref's
two expressions, less a copy loop): **`erff` GeGLU 3.95 ns an element,
`expf` SwiGLU 1.42 ns** (glibc 2.43; about 22 and 8 cycles at 5.5 GHz).

## Hypotheses, written before the edit

| | | predicted |
|---|---|---|
| G1 | **Vector GeGLU**: neon-dp's (5,5) rational erf, eight lanes with FMA Horner and one `VDIVPS`, the saturation and sign by select, ref's operations around it in ref's order. A 512-token Spark-X2.5-1.7B prefill runs 6656 x 28 x 512 = 95.4M GeGLUs: 377 ms of CPU at 3.95 ns, **23.6 ms a prefill at 16 threads, 2.9% of ~820 ms** | spark prefill **+2 to +3%**; decode inside the spread (186k elements, 0.05 ms of a 23 ms token); every other file untouched. Not bit-exact: nll on spark |
| S1 | **Vector SiLU** (neon's H11): neon-dp's Cody-Waite `exp` and reflected `silu4`, eight lanes, in `pn_k_swiglu` *and* `pn_k_conv_silu` (kernels.h ties the two). At 1.42 ns an element the SwiGLU is ~1% of a 1B prefill (llama-3.2-1b: 8192 x 16 x 512 = 67M, 6 ms of ~560) | prefill **+0.5 to +1.5%** on the SwiGLU files, most on qwen3.5-0.8b (conv SiLU too); decode inside the spread; possibly not resolvable on one file. Not bit-exact: nll on a llama and the Qwen3.5 |
| X1 | **Vector softmax exp** (neon-dp's, sum in float): the same `exp`, over the attention rows. Prefill scores are heads x 512^2/2 per layer, the same order as the SwiGLU's count | prefill **+0.5 to +1%**; decode flat. Not bit-exact: nll |
| K1 | **Chunk 128 against 64.** The panel repack is amortised over twice the columns, but the activations the panel re-reads per eight rows double too: 64 x 8192 = 512 KB fits Zen 5's 1 MB L2, 128 x 8192 does not. H8 above measured the packer as not where the time is | narrow files (widest <= 4096) **+0 to +2%**, 8192-wide files flat or worse. q6_k's bias tile `PN_BT` goes to 128 for the probe, or it re-tiles at 64 |
| P1 | **Spin 0.25 / 1 / 4 ms.** A decode matmul here is 0.02-0.2 ms, so every wait inside a token is far below 0.25 ms | all three **inside the spread** on decode and prefill; keep 1 ms unless one of them wins |
| Q1 | **q4_0's -8 on the activation side (H10's analogue).** H10 itself (weights stored as -8..7) has no AVX2 form: `VPMADDUBSW` needs the weight side unsigned, and signed weights cost q8_0's two `VPSIGNB` per group. But the -8 can leave the float epilogue anyway, the way q6_k's -32 did: an int32 seed of -8·Σxq per block per column, added after the `VPMADDWD`, replaces a `VBROADCASTSS` + `VFMADD` with a `VPBROADCASTD` + `VPADDD`, and the per-block `m8` load goes. Same op count, one fewer op on the FMA pipes (which `VPMADDUBSW` shares on Zen), two fewer roundings | lfm2.5-1.2b prefill **+0 to +4%**; decode untouched (the decode dot is not changed). Not bit-exact: nll |

The ARM ideas with no work left here, with the evidence:

* **H8 (nibble panel folded in int16)** is c1 above, kept 2026-09-18: seven
  `VPADDW` and one `VPMADDWD` a block, md5-identical logits.
* **H9 (a four-row q6_k panel folded in int16)**: the fold is c1's q6_k half
  (pairs, because 2·63·127 = 16002). The four-row part is an A72 register
  answer; this panel is eight rows, one per ymm lane, and c3 above measured
  a four-vector q6_k body inside the spread.
* **The q6_k -32 on the activation side** is h4/h7 above, since 2026-09-18.
* **neon-dp's activation pad and last-layer-of-a-prompt work** are `core/`
  and already on this tree for every backend.

## Method

One **probe build** carries every candidate behind an environment switch
read once (`PN_X_GEGLU`, `PN_X_SILU`, `PN_X_SMAX`, `PN_X_Q40`, `PN_X_CHUNK`,
`PN_X_SPIN`), so the price of each is a same-binary A/B with no link-layout
term. A candidate the probe prices outside its spread is then built on its
own, and measured shipping-binary A (main) against B, A B B A, with the
probe's off-switch against A as the relinked control.

## The spread on this box, tonight

Same binary against itself (`pinfer-P` twice, 8 rounds, minicpm5-1b):
single readings spread 12-15% on prefill and 6-7% on decode, and the two
medians of eight agree to **+0.3% (prefill) and -0.4% (decode)**. Pinning
the sixteen threads to one per core (`taskset -c 0,2,...,30`; siblings are
0-1, 2-3, ...) did not narrow it (10-27% prefill), so nothing is pinned. A
verdict below is a median of six to eight paired rounds that also moves the
same way in (nearly) every round, against a control that does not.

## K1 measured: chunk 128 is -6% of prefill on every file

Probe, same binary, `PN_X_CHUNK=128` against 64, 8 rounds, prefill ms:

| file | widest | 64 | 128 | | rounds faster |
|---|---|---|---|---|---|
| minicpm5-1b | 4096 | 375.7 | 342.0 | **-9.0%** | 8/8 |
| llama-3.2-1b | 8192 | 491.1 | 456.3 | **-7.1%** | 7/8 |
| qwen3.5-0.8b | 3584 | 325.1 | 309.9 | **-4.7%** | 7/8 |
| lfm2.5-1.2b | 8192 | 475.1 | 431.4 | **-9.2%** | 8/8 |
| spark-x2.5-1.7b | 6656 | 768.2 | 723.9 | **-5.8%** | 8/8 |
| granite-4.0-350m | 2048 | 186.3 | 172.8 | **-7.2%** | 7/8 |
| lfm2.5-2.6b (4 rounds) | 10752 | 1105.5 | 1094.7 | -1.0% | 4/4 |
| smollm3-3b (4) | 11008 | 1392.2 | 1356.7 | -2.6% | 4/4 |
| granite-4.2-8b (4) | 12800 | 3945.2 | 3600.7 | **-8.7%** | 4/4 |
| qwen3.5-9b (4) | 12288 | 3399.8 | 3189.1 | **-6.2%** | 4/4 |

Decode moved -4.8 to +2.5%, inside its spread, as it should: the chunk is
a prefill quantity. No width turns it over, unlike neon-dp's 10240 line: at
128 x 12800 the int8 activations are 1.6 MB against Zen 5's 1 MB L2, and
the 32 MB L3 behind it is close enough.

**Output**: `logits --all --json --top 10` over a 449-token prompt is
md5-identical at 64 and 128 on five files, both paths. On spark-x2.5-1.7b
the int8 path differs **at position 448 only** (max |dlogit| 0.128, top-1
the same): 449 = 7x64 + 1, so at 64 the last column is a chunk of one and
goes through the q6_k decode dot, whose fp32 epilogue sums in another order
than the panel's. Not an arithmetic change of either path; `ppl` over 4096
tokens of lfm2.5-1.2b reads 14.8684 at both.

**Shipping**, A = main `38a1813`, K = `pn_k_chunk` 128 and `PN_BT` 128, C =
the probe with every switch off (main's arithmetic, another link), 6 rounds
A K C / C K A, 19:56-19:59:

| file | A prefill ms | K | | C (control) | A decode ms | K | C |
|---|---|---|---|---|---|---|---|
| minicpm5-1b | 372.2 | 349.8 | **-6.0%** (6/6) | -1.0% | 611.8 | +2.6% | +0.8% |
| lfm2.5-1.2b | 477.6 | 447.9 | **-6.2%** (6/6) | -1.0% | 710.5 | +1.1% | +0.2% |
| spark-x2.5-1.7b | 774.8 | 727.9 | **-6.1%** (6/6) | +1.7% | 1428.2 | +1.6% | -0.1% |

**Kept.** `tests/kcheck` 0 failures.

## P1 measured: 0.25 ms, and a band with a cliff under it

P1 predicted no difference. It is the largest number in this section.
Probe, same binary, prefill / decode ms against 1 ms, 6 rounds each:

| spin | chunk | lfm2.5-1.2b | qwen3.5-0.8b | minicpm5-1b | llama-3.2-1b | spark-x2.5-1.7b | granite-4.0-350m |
|---|---|---|---|---|---|---|---|
| 4 ms | 64 | +3.4 / +2.9% | +0.1 / -0.7% | -1.9 / -0.3% | | | -0.9 / -0.7% |
| 0.5 ms | 64 | +1.6 / +0.2% | +0.9 / +0.9% | | | | |
| 0.4 ms | 128 | -2.6 / -0.7% | -1.5 / +0.1% | -1.4 / +0.0% | -0.6 / -0.1% | -2.5 / -4.3% | -0.1 / +0.0% |
| 0.3 ms | 128 | | -6.6 / +0.4% | **-18.1** / +0.5% | | | |
| **0.25 ms** | 128 | **-16.6** / -2.0% | **-12.7** / +0.3% | **-16.8** / +0.1% | **-13.7** / -1.4% | **-14.9** / -3.7% | -2.5 / +0.8% |
| 0.2 ms | 128 | | **-13.1** / +0.5% | **-12.9** / -2.0% | | | |
| 0.15 ms | 128 | | +7.7 / **+21.7%** | +12.8 / **+25.8%** | | | |
| 0.1 ms | 64 | +94 / **+64%** | +194 / **+114%** | | | | |

Every 0.25 ms round of the five files was faster at prefill (29 of 30).
At 64 columns the same 0.25 ms read -21% on lfm2.5-1.2b and -1% on
qwen3.5-0.8b, so where the band sits depends on the chunk.

Two things are measured and one is not. **Measured:** with 0.25 ms a
prefill parks far more (`/usr/bin/time`, lfm2.5-1.2b: 5400-8000 voluntary
context switches a bench against 400-2400) and spends less CPU (30.9-32.7 s
user against 36.2-37.4), and the wall clock of `pinfer ppl` over 4096
tokens, a second instrument, is -8 to -17% (5.28-5.71 s against 6.19-6.38,
three pairs, perplexity identical). And a spinning thread costs a working
one: a scratch test of one (four) threads running a fixed FMA loop beside
fifteen (twelve) threads on `PAUSE` reads 3-10% slower than beside idle
ones. Pinning one thread per core does not change the 0.25 ms result
(-21.4% pinned, -21.7% not, lfm2.5-1.2b), so it is not SMT siblings.
**Not measured:** why the gain is all of it at 0.3 ms and none of it at
0.4. Prefill splits a matmul's rows evenly and static, so the workers that
finish first wait out the others' tails, and those waits are the likely
population between 0.25 and 0.4 ms; the 3-10% of the scratch test on its
own is too small to be all of 13-17%, so WSL2's vCPU scheduling is the
suspect for the rest. Under 0.2 ms the parks reach decode's waits between
matmuls and each pays a wake: that is the cliff.

The wide files could not be read in the window they got (qwen3.5-9b and
granite-4.2-8b spread 20-87%, load average 17-18 from outside this run),
except lfm2.5-2.6b: 0.25 ms -19.4% prefill / -4.2% decode, 0.3 ms -21.8 /
-5.2%, 4 rounds.

**Shipping**, K = the chunk commit, S = 0.25 ms, C = the probe at chunk
128 and 1 ms (K's behaviour, another link), 6 rounds, 20:05-20:08:

| file | K prefill ms | S | | C | K decode ms | S | C |
|---|---|---|---|---|---|---|---|
| qwen3.5-0.8b | 304.2 | 243.6 | **-19.9%** (6/6) | -1.6% | 678.1 | +0.3% | +0.3% |
| llama-3.2-1b | 439.9 | 384.4 | **-12.6%** (5/6) | -1.6% | 808.6 | +0.1% | -0.2% |
| granite-4.0-350m | 171.4 | 159.4 | **-7.0%** (5/6) | +0.2% | 330.1 | -0.2% | -0.6% |
| lfm2.5-1.2b | 435.5 | 349.0 | **-19.9%** (6/6) | -2.3% | 681.2 | -0.9% | -0.3% |

**Kept, at 0.25 ms**: the middle of the 0.2-0.3 band, 1.7x above the
decode cliff. On a machine whose futex wake is cheaper (bare-metal Linux)
the cliff moves down, not up; on one where spinning costs the workers
nothing the band gives nothing and 0.25 ms is 1 ms. `make check`: the known
K2 case only.

## G1 measured: prefill -2.5 to -3.4% on Spark, and an nll that needs reading

Probe, same binary, `PN_X_GEGLU=1` against 0, spark-x2.5-1.7b, 6 rounds,
two windows at 64 columns and 1 ms: prefill **-2.9%** (805.5 -> 785.1 ms
median, ranges disjoint) and **-2.5%** (5 of 6 rounds);
decode -0.0 and -0.6%. The price said 2.9%.

Shipping, S = the spin commit, G = this, C = the probe with every switch off
at S's chunk and spin, 8 rounds, 20:39-20:41 (a first window at 20:16 was
thrown away: another session's `make check` was running, load 19, spreads
to 190%; `abba.py` now waits for an idle machine before every reading):

| | S | G | | C (control) |
|---|---|---|---|---|
| prefill ms | 595.2 [572.2-640.4] | 574.6 [558.0-668.3] | **-3.4%** (5/8) | -1.1% |
| decode ms | 1423.8 | 1411.2 | -0.9% | -0.6% |

`logits --all` md5 moves on spark only, both paths, as it must; the other
five files identical. `tests/kcheck` 0 failures (geglu 2.43e-7 of x*b/2
against 6e-7; gelu specials 1.02e-7).

**The nll**, `ppl -c 8192 --dump-nll`, S against G, `nllcmp`:

| file, text | ppl S -> G | difference | paired s.e. | t |
|---|---|---|---|---|
| spark-x2.5-1.7b, `ppl.txt` (the pinfer brief) | 10.7728 -> 10.8038 | +0.0029 | 0.0012 | **+2.36** |
| spark-x2.5-1.7b, wikitext-2 test | 16.7858 -> 16.7716 | -0.0008 | 0.0006 | -1.38 |
| spark-x2.5-4b, `ppl.txt` | 8.1307 -> 8.1439 | +0.0016 | 0.0008 | **+2.10** |
| spark-x2.5-1.7b, `ppl.txt`, **fp32 path** (`PN_NO_I8=1`) | 10.7956 -> 10.7958 | +0.0000 | 0.0000 | +0.86 |

Two of the three int8 reads are past |t| = 2 on the worse side, one is on
the better side, and the inverse-variance pool of the three is +0.00046 +-
0.00045 nats, **t = +1.02**. The fp32 row is the one that isolates the
change: without the int8 requantisation between layers the same 3e-7 erf
error moves the mean nll by less than 5e-5 nats. On the int8 path a
last-bit change in one activation crosses a quantisation step and the
answer moves by as much as quantisation itself, which is the scatter
neon-dp's CLIMB.md documents (and which read -1.03 and +0.36 there for this
same rational). **Kept, with this evidence stated rather than a single t**:
the rule's |t| < 2 is met by the pool and by the fp32 path, not by two of
the three int8 reads, and the reader should weigh that.

## S1 measured: the vector SiLU, prefill -2 to -10%

Probe, same binary, `PN_X_SILU=1` against 0 (the SwiGLU and the conv SiLU
together), prefill ms:

| file | at 64 columns, 1 ms, 6 rounds | at 128, 0.25 ms, GeGLU on, 8 rounds |
|---|---|---|
| qwen3.5-0.8b | **-5.2%** (6/6) | **-10.2%** (8/8) |
| minicpm5-1b | -3.1% (5/6) | -2.5% (5/8) |
| llama-3.2-1b | -0.1% | -2.2% (5/8) |
| lfm2.5-1.2b | -0.4% | |
| granite-4.0-350m | | -1.9% (5/8) |

Decode -1.5 to +1.3%, inside its spread. The second column is larger
because the first two commits took 30% out of a prefill and the SiLU's
share of what is left grew. Qwen3.5 gains most: its conv SiLU and gated
norms are the same function, and `kernels.h` 's 12%-of-prefill for the
conv is mostly the exponential.

Shipping, G = the GeGLU commit, L = this, C = the probe at G's behaviour,
6 rounds, 20:52-20:56:

| file | G prefill ms | L | | C (control) | G decode ms | L | C |
|---|---|---|---|---|---|---|---|
| qwen3.5-0.8b | 250.2 | 244.3 | -2.4% (4/6) | +1.0% | 673.3 | +0.3% | +0.4% |
| minicpm5-1b | 261.3 | 259.3 | -0.8% | +5.9% | 589.3 | -0.8% | +0.3% |
| llama-3.2-1b | 376.8 | 363.0 | -3.7% (4/6) | +1.3% | 804.3 | -0.2% | +0.2% |
| lfm2.5-1.2b | 359.8 | 363.2 | +1.0% | -4.5% | 673.2 | -0.0% | +0.5% |
| granite-4.0-350m | 172.6 | 166.2 | -3.7% | -1.6% | 333.1 | **-4.6%** | -1.2% |

This window's controls read -4.5 to +5.9% on prefill, as wide as the
effect, so it is the same-binary column above that carries S1; the
shipping window agrees in sign on four files of five.

`logits --all` md5 moves on the five SwiGLU files, both paths, and not on
spark. `tests/kcheck` 0 failures (swiglu 2.3e-7 relative, silu specials
6.8e-8, conv+silu with its splits). Paired nll, `ppl.txt`, `-c 8192`:

| file | ppl G -> L | difference | paired s.e. | t |
|---|---|---|---|---|
| llama-3.2-1b | 20.2877 -> 20.2836 | -0.0002 | 0.0005 | -0.42 |
| qwen3.5-0.8b | 12.5185 -> 12.5302 | +0.0009 | 0.0005 | +1.85 |

Both inside |t| < 2. **Kept.** `make check` passes whole, the K2 "capital
of Paris" case included (76 tokens where it wrote 337): its greedy answer
moved with the arithmetic, which says nothing about quality either way.

## X1 measured: the vector softmax exp, rejected

Neon-dp's softmax on `pn_exp8`, sum folded in float, built and measured
four times. Prefill ms against the tree without it:

| window | granite-4.0-350m | llama-3.2-1b | minicpm5-1b | qwen3.5-0.8b |
|---|---|---|---|---|
| probe, 64 / 1 ms, 6 rounds | | -1.1% | -2.5% | -0.5% |
| probe, 128 / 0.25 ms, 8 rounds | **-14.6%** (6/8) | -5.0% | -1.6% | -3.1% |
| shipping, 8 rounds (relinked control) | -4.0% (-4.1%) | -3.4% (-0.7%) | -2.2% (+6.1%) | +0.7% (+1.1%) |
| probe again, 8 rounds | -1.8% | +0.8% | | |

Decode flat throughout. The nll was clean (`-c 8192`, `ppl.txt`: llama
t +0.84, minicpm t -1.66, granite t +0.54), `kcheck` 0 failures (2.3e-7
relative). But granite's -14.6% did not repeat (-4.0% beside a control that
read -4.1%, then -1.8%), and llama's sign changed between windows. The
exponential is a small share of attention here - the scores and the
weighted sum are the rest - and whatever it is worth is inside what a
window of eight rounds resolves on this box. **Rejected**; the scalar loop
with its double sum stays, still agreeing with ref exactly.

## Q1 measured: q4_0's -8 as an integer, rejected on its nll

Built as hypothesised: `q40_act_bias` writes -8*sum(xq) per block per
column into the scratch's bias table (the XOR-and-SAD block sum
`q6k_act_bias` uses), the panel adds it after the `VPMADDWD` and drops the
min FMA and the `pm` load. `tests/kcheck` 0 failures, and a copy of kcheck
that prints the worst |got - want| / |out|max reads the same 1e-7 level for
this form and the float-min one on every q4_0 case.

Prefill ms, lfm2.5-1.2b: probe -3.3% (6 rounds, 64 / 1 ms) and -5.8% (8
rounds, the tree after S1), lfm2.5-350m -3.1%; but the shipping window (8
rounds, L = the SiLU commit against Q = this) read **-0.6%** on the 1.2B
and **+6.1%** on the 350M beside a control of +1.7% and -5.9%.

And the nll, `ppl.txt`, `-c 8192`:

| file | ppl L -> Q | difference | t |
|---|---|---|---|
| lfm2.5-1.2b | 20.0803 -> 20.0567 | -0.0012 | -2.25 |
| lfm2.5-350m | 59.9195 -> 60.4668 | **+0.0091** | **+8.74** |
| lfm2.5-350m, against its own fp32 path (59.7606) | L: +0.0027, Q: **+0.0117** | | L +2.63, Q +11.61 |

The 350M's gap is spread evenly over the text (+0.003 to +0.013 nats in
every 1024 positions), the same through the probe's independent
implementation (60.4668 both, and at chunk 64 as at 128), and not a
tolerance kcheck is loose enough to hide. The two forms differ only in
where two float roundings fall — d*xd*isum + (-8d)*(xd*qsum) against
d*xd*(isum - 8*qsum) — and yet the integer form is four times as far from
the fp32 answer on this file and a little nearer on the 1.2B. Why is not
settled here. What is settled is enough: no prefill gain in the shipping
window and t = +8.74. **Rejected.** (neon's H10 moved the same -8 and read
t from -2.59 to +2.01 on these files' siblings; the A72 kept it on a
pooled t.)

## Before and after, main `38a1813` against this branch

`bench --no-warm -t 16`, 512-token prompt, 64 decoded, A = main, B = the
SiLU commit (the last kernel change), A B / B A x4, eight readings each,
medians, 21:23-21:29, `membw` at 16 threads 72.42 GB/s after the window:

| file | prefill ms A -> B | | tok/s | decode ms A -> B | tok/s |
|---|---|---|---|---|---|
| minicpm5-1b | 360.5 -> 277.9 | **-22.9%** (7/8) | 1420 -> **1842** | 585.1 -> 587.2 (+0.4%) | 109.4 -> 109.0 |
| llama-3.2-1b | 476.6 -> 367.0 | **-23.0%** (8/8) | 1074 -> **1395** | 801.0 -> 801.1 (+0.0%) | 79.9 -> 79.9 |
| qwen3.5-0.8b | 326.1 -> 234.6 | **-28.1%** (8/8) | 1570 -> **2182** | 676.6 -> 675.7 (-0.1%) | 94.6 -> 94.7 |
| lfm2.5-1.2b | 469.4 -> 352.0 | **-25.0%** (8/8) | 1091 -> **1455** | 672.8 -> 674.6 (+0.3%) | 95.1 -> 94.9 |
| spark-x2.5-1.7b | 771.6 -> 570.2 | **-26.1%** (8/8) | 664 -> **898** | 1410.0 -> 1418.2 (+0.6%) | 45.4 -> 45.1 |
| granite-4.0-350m | 182.8 -> 160.1 | **-12.4%** (8/8) | 2801 -> **3198** | 323.1 -> 322.9 (-0.1%) | 198.1 -> 198.2 |

Prefill is 1.14-1.39x; decode does not move, as none of this was for it
(the decode matmuls were already 82-95% of `membw`, the sections above).
Single-reading spreads were 5-27% on prefill and 2-7% on decode.

| | verdict | the number |
|---|---|---|
| K1 chunk 128 | **kept** | prefill -6.0 to -6.2% shipping, -4.7 to -9.2% probe on six files |
| P1 spin 0.25 ms | **kept** | prefill -7 to -20%, decode flat; 0.15 ms is a +22-26% decode cliff |
| G1 vector GeGLU | **kept** | Spark prefill -2.5 to -3.4%; nll pooled t +1.02, fp32-path t +0.86, two int8 reads past +2 |
| S1 vector SiLU | **kept** | prefill -2 to -10% (probe), nll t -0.42 / +1.85 |
| X1 vector softmax exp | rejected | -15% to +1% across windows, not resolvable |
| Q1 q4_0 -8 as an integer | rejected | no shipping gain; nll t +8.74 on lfm2.5-350m |

**Left open.** Why spinning costs a prefill 13-20% here and only between
0.25 and 0.4 ms: the scratch test finds 3-10% of a working thread, and the
rest is most likely WSL2's vCPU scheduling; bare-metal Linux on the same
CPU would say. Whether a chunk past 128 pays: that is `PN_CHUNK` in
`core/pinfer.h`, not this file's. Why Q1's integer min is four times as far
from fp32 on lfm2.5-350m when it only moves two roundings.

## G1's nll, settled on slices — 2026-09-24

The three reads above put two of three past |t| = 2, and a pooled t does
not settle that. So the method of `backend/neon/CLIMB.md`, "Verifying the
Pi 4B branch": **24 slices of ~12 KB**, cut at line boundaries, each scored
as its own `ppl -c 2048 --dump-nll` window (2048 positions): 13 from
wikitext-2 test at byte offsets 80k to 1040k (not the 0-40 KB the run above
used), 3 from README.md, 2 from SPEC.md, 4 of C (`core/forward.c`,
`serve.c`, `chat.c`, `tokenizer.c`) and 2 of Python
(`tools/pinfer_tools/convert.py`), interleaved. A = `8cc8b00` (the tree
before G1), B = `6a733d2` (G1), and a **null**: A built with
`-ffp-contract=off` across the whole engine (the kernels' intrinsics
untouched), a change with no expected direction. A repeated run of one
binary on one slice is md5-identical. d = nll(B) - nll(A); positive is B
worse. Both Spark files, all 24 slices each.

| | d, nats | `nllcmp`-style t (positions) | **slice-level t** (24) | slices past \|t\| = 2 | sd of slice t |
|---|---|---|---|---|---|
| spark-x2.5-1.7b, **G1** | -0.00005 | -0.19 | **-0.18** | 1 (1 +) | 1.05 |
| spark-x2.5-1.7b, null | -0.00003 | -0.12 | -0.13 | 1 (1 -) | 0.99 |
| spark-x2.5-4b, **G1** | -0.00015 | -0.50 | **-0.45** | 2 (1 +, 1 -) | 1.22 |
| spark-x2.5-4b, null | -0.00059 | **-2.10** | -1.68 | 2 (2 -) | 1.32 |
| both, **G1** (48) | -0.00010 | -0.50 | **-0.47** | 3 of 48 | |
| both, null (48) | -0.00031 | -1.55 | -1.40 | 3 of 48 | |

No file reaches |t| = 2 at the slice level; G1 reads nearer zero than the
null on both files, and the null itself crosses |t| = 2 at the position
level on the 4B. The single slice past 2 on the 1.7B is wikitext at 240k
(+3.01); on the 4B, `core/serve.c` (+2.01) and wikitext at 560k (-2.37).
The earlier +2.36 and +2.10 were one text (`ppl.txt`, the pinfer brief)
read as 8192 correlated positions. **G1 stays.**

## The spin, re-measured: back to 1 ms — 2026-09-24

P1 kept 0.25 ms on sixteen threads of one box. The question it left: does
the decode cliff (0.15 ms: +22-26%) move with the machine, and does 0.25 ms
have a margin anywhere but here.

**Fewer threads, same binary** (`PN_X_SPIN` read at pool start, 4 rounds,
decode ms against 1 ms):

| | qwen3.5-0.8b | spark-x2.5-1.7b | llama-3.2-1b |
|---|---|---|---|
| `-t 8`: 0.4 / 0.3 / 0.25 / 0.2 / 0.15 ms | -0.0 / +0.9 / +0.2 / +0.4 / +0.1% | -0.1 / -0.2 / -0.2 / +0.0 / -0.4% | -0.2 / +0.1 / -0.1 / +0.1 / -0.1% |
| `-t 4`: same budgets | +0.2 / +0.4 / -0.4 / +0.1 / +0.0% | +0.2 / +0.1 / -0.0 / -0.1 / +0.1% | |

No cliff at 8 or 4 threads, and **no prefill gain either**: at `-t 8`
0.25-0.3 ms read +0.1 to +9.8% of prefill ms against 1 ms (llama +3.2 /
+3.8%, qwen +0.4 / +9.8%), at `-t 4` -0.6 to +1.2%. Both P1 effects are
sixteen-thread effects.

**Bigger files at sixteen threads** (8-token prompt, 4 rounds, decode ms
against 1 ms, 0.4 / 0.25 / 0.15 ms): granite-4.2-8b -0.0 / +0.1 / +1.0%,
llama-3.2-3b +0.6 / -1.1 / +1.5%, qwen3.5-9b -6.1 / -6.7 / -3.8% (its 1 ms
arm spread 18%), and qwen3.5-0.8b +0.7 / +0.0 / **+24.7%**. The cliff is
steepest on the small file, not the big ones.

**What the waits are.** A pool built with a clock on every worker wait
(measurement only, not committed): at `PN_X_SPIN=1000`, so nothing parks,
decode-only waits a token (TG=128 minus TG=64), all workers, by lower edge:

| | threads | total | 64-128 us | 128-256 | 256-512 | 0.5-1 ms | 1-2 ms |
|---|---|---|---|---|---|---|---|
| qwen3.5-0.8b | 16 | 3975 | 6.2 | 3.5 | 2.8 | 2.7 | 0.1 |
| | 8 | 1855 | 0.2 | 0.0 | 0.3 | 0.0 | 0 |
| | 4 | 795 | 0.4 | 0 | 0 | 0 | 0 |
| llama-3.2-1b | 16 | 2175 | 29.9 | 4.5 | 4.0 | 2.4 | 0.7 |
| | 8 | 1015 | 1.6 | 0.9 | 0 | 0 | 0 |
| spark-x2.5-1.7b | 16 | 4215 | 62.3 | 2.5 | 2.5 | 2.2 | 0.3 |
| | 8 | 1989 | 1.5 | 0 | 0 | 0 | 0 |
| lfm2.5-1.2b | 16 | 1725 | 54.6 | 2.3 | 1.1 | 0.6 | 0 |
| | 8 | 806 | 1.6 | 0.1 | 0 | 0 | 0.1 |

The same pool with each wait of 128 us or more charged to the job the
worker had just finished: **all but a few percent are `mm_worker`**.
Decode, 64 tokens, sixteen threads: qwen3.5-0.8b 754 waits (321 ms of
worker time), spark-x2.5-1.7b 973 (374 ms). A 512-token prefill: lfm2.5-1.2b
2989 waits, **1642 ms** of worker time at `-t 16` in a 476 ms prefill
(1111 / 1055 ms at `-t 8`), llama-3.2-1b 3075 / **1758 ms** (282 / 270 ms
at `-t 8`); `attn_worker` 37-121 ms and `par_worker` under 11 ms. So at
sixteen threads the workers that finish a matmul early wait 0.1-1 ms for
the ones still on it, and in a prompt that is about a quarter of the
pool's time. That is `core/forward.c`'s static row split (equal rows per
worker), not this file.

**What that says about the budget.** The cliff sits where the budget falls
into those matmul tails, and a park there costs far more than a futex wake
on this VM (0.15 ms adds ~2.5 ms a token on qwen3.5-0.8b over a few parks a
token). The tails scale with matmul time and with how unevenly sixteen
workers finish, and the park cost with the OS; this file knows none of it
on another x86, and the one machine measured has 1.7x of margin at 0.25
ms. The prefill gain is the same tails seen from the other side: parking
the early finishers at 0.25 ms lets the late ones finish sooner under
WSL2 (spinners cost a working thread 3-10%, the P1 section), and it is
gone at eight threads.

**Chosen: (c), back to 1 ms**, the budget measured not to cost decode on
any file or thread count here or on the Pi 5. The prefill finding is
logged as WSL2-observed and open, and the lead it points at is `core/`: a
matmul split whose workers finish together would give the same prompt
time back at any spin, on every backend.

Main (A) against this tree at 1 ms (R) and at 0.25 ms (H), 6 rounds
A R H / H R A, 22:09-22:14, `membw` 72.06 GB/s at the end:

| file | A pp ms | R | H | A tg ms | R | H |
|---|---|---|---|---|---|---|
| minicpm5-1b | 355.9 | 332.8 (-6.5%) | 261.2 (-26.6%) | 588.2 | -1.5% | +1.2% |
| llama-3.2-1b | 478.1 | 441.1 (-7.7%) | 391.4 (-18.1%) | 799.4 | -0.2% | +0.4% |
| qwen3.5-0.8b | 328.8 | 290.9 (-11.5%) | 244.4 (-25.7%) | 679.9 | -2.0% | -1.6% |
| lfm2.5-1.2b | 467.1 | 421.4 (-9.8%) | 356.6 (-23.7%) | 673.6 | -0.3% | -0.0% |
| spark-x2.5-1.7b | 774.0 | 697.2 (-9.9%) | 567.0 (-26.8%) | 1405.7 | +0.1% | +0.5% |
| granite-4.0-350m | 179.7 | 166.6 (-7.3%) | 168.1 (-6.4%) | 326.0 | -2.3% | -2.1% |

So the branch as it stands (R) is prefill -6.5 to -11.5% against main,
from the chunk, GeGLU and SiLU, with decode flat; the 0.25 ms spin was
another 10-17 points of that on this box, left on the table on purpose.
`tests/kcheck` 0 failures; `make check` passes whole.

---

# 2026-10-03 — README's Ryzen rows re-benched on `e8e8894`

Not a climb. The 9950X (WSL2, gcc 15), `pinfer bench -t 16 --draft 0`, one
warm-up and seven `--no-warm` runs, medians (min-max), tok/s:

| file | prefill | decode (exact head) | decode (prose, two-stage) |
|---|---|---|---|
| minicpm5-1b | 1515.8 (1489.4-1542.8) | 104.9 (103.2-105.9) | 113.7 (112.4-115.3) |
| lfm2.5-1.2b | 1165.4 (1133.5-1199.5) | 91.3 (86.6-92.1) | 100.1 (98.8-101.1) |
| spark-x2.5-1.7b | 706.0 (702.9-711.2) | 44.2 (43.0-44.6) | 46.5 (45.7-46.9) |

1-5% under the 2026-09-24 rows (1534 / 108.8, 1213 / 95.6, 731 / 45.4).
`0596bde` (the pre-row-claims tree, `avx2` claim 0 then as now) alternated
with `e8e8894` in one window, old new new old x3, two files:

| file | prefill old / new | decode old / new |
|---|---|---|
| minicpm5-1b | 1540.5 (1506.5-1579.0) / 1525.0 (1510.8-1571.9) | 106.2 (105.5-108.1) / 104.0 (102.1-106.3) |
| lfm2.5-1.2b | 1184.9 (1157.4-1193.8) / 1164.3 (1149.2-1211.3) | 91.2 (90.9-92.6) / 91.2 (86.0-91.9) |

So most of the gap to 09-24 is the box on the day; MiniCPM5-1B's decode
is 2% apart inside overlapping ranges, not established either way. Since
`ec5df8d` every matmul on this backend runs through the per-thread cursor
(a static split, claim 0); that path has not been priced on its own here.

---

# 2026-10-08 — tanh-GELU for EmbeddingGemma 2

The desktop (9950X, WSL2), tree `gemma4`. `pn_k_geglu_tanh` as neon-dp's
t1 (backend/neon-dp/CLIMB.md, this date): x*sigmoid(2u) on pn_silu8's
reflected sigmoid and pn_exp8, in place of core's scalar `tanhf` loop.
EmbeddingGemma 2 (`--type q8_0 --embed q6_k`), `pinfer embed --file` over
examples/rag.py's 20 passages with the document prompt, 517 tokens, warm
cache, seven A B pairs: **197.1 -> 187.1 ms median, -5%** (A 193.6-201.8,
B 173.7-189.5). Small here for the reason s3b gives on neon-dp: 32 cores
shrink the matmul against fixed elementwise work, so this host is not the
instrument for the share; the boards are (Pi 5 -23%, Pi 4B -12%). kcheck
0 failures, geglu_tanh 5.2e-9 of x*b/2; the paired retrieval check against
fp32 is in the neon-dp entry (it ran here). Kept.

---

# 2026-10-09 — One order: decode, verify chunk and panel agree bit for bit

The finding: a warm `pinfer serve` request re-forwards the prompt's last
token at T = 1 through the decode dot, a cold one computes the same
position in a prefill chunk through the panel, and the two added their
per-block fp32 terms in different orders - the decode dot kept four blocks
in the four lanes of an xmm and summed the lanes at the end of the row, the
panel runs one chain per row (a row to a lane). Same greedy request, cold
against warm on Llama-3.2-1B (main `4245f74`, this desktop): the first
token's logprob -0.18506 against -0.19007 and the text apart by token 10.
`BACKEND=ref` and `PN_NO_I8=1` were already exact. kcheck held gemm against
gemv only to a tolerance, which is how it lived.

backend/ref now spells its float order out with explicit `fmaf` (one
accumulator a row, blocks ascending; its comment has why the contraction
could not be left to `-ffp-contract`), in the forms the panels already had,
and `tests/kcheck` holds every path to it bit for bit (`check_exact`). On
this backend that took:

| # | hypothesis |
|---|---|
| O1 | **Decode four rows at a time, a row to a lane.** Each row's integer work as before (four blocks to a group, `pn_fold4`), then the group's per-block terms of four rows transposed 4x4 (`_MM_TRANSPOSE4_PS`) so the chain runs per row: two transposes a group for q8_0, three for q4_1/q4_k, one for q6_k, against an epilogue of the same FMA count. Rows by pointer, so the rows a split leaves over and the head's scattered rows (`pn_k_gemv_rows`, new in kernels.h) take the same kernel. Predict decode flat: sixteen readers need ~0.9 B a cycle each and the old loop had the ALU to spare (CLIMB.md's gemv at 90% of `membw`) |
| O2 | **q4_0's -8 as an integer in the panel and the decode dot**: the block is `d*xd*sum((q-8)*a)` (ref), so each column carries -8*sum(a) per block (PSADBW, once per matmul) added after the fold, and the panel's min FMA and `pm` go. Predict q4_0 prefill flat to slightly faster (a VPADDD for a VFMADD per block per column) |

### O1, O2 measured (9950X, WSL2, gcc 15.2, 2026-10-09 02:30-04:40)

The box was shared with other jobs until 03:30 (load 40-60); every number
below is from after that, load under 2 at the start of each window unless a
row says otherwise. Single-thread cache-resident timings are from a probe
(one thread, T = 1 gemm over 64 rows x 2048 columns, best of five, ns a
row), which isolates the kernel's arithmetic from the memory system.

| step | probe q8_0 / q4_1 / q4_0 / q4_k / q6_k, ns a row | engine |
|---|---|---|
| main | 29.0 / 36.1 / 35.6 / 32.7 / 37.3 | |
| O1 as first written: four rows, each row's terms transposed (`_MM_TRANSPOSE4_PS` on P, S and M) | | `gemvbench` at 4 threads -33% on Llama-3.2-1B, engine decode -7 to -10%. Rejected |
| O1b: S folded over rows (one VPHADDD tree a block for four rows, no S transpose), activation loaded once per block, P/M by one in-lane 4x8 transpose | 31.3 / 37.4 / 38.5 / 38.9 / 46.6 | decode -9 to -12% at -t 16. Rejected |
| P left untransposed (wrong answers, timing only) | 29.9 on q8_0 | the transposes are the cost, ~10%: the loop is short of shuffle issue, not of uops |
| P built from broadcasts and blends instead of shuffles | 32.6 on q8_0 | no better. Rejected |
| P by VPGATHERDD, two blocks a gather | 36.5 on q8_0 | worse. Rejected |
| **eight rows, a row to a ymm lane** (pn_tr88 a group of eight blocks, pn_fold8) | 27.3 / 36.1 / 33.7 / 35.4 / 44.0 | q8_0 and q4_0 now *faster* than main cache-resident; but one reader on Llama-3.2-1B decodes **18 tok/s against main's 39**: eight streams a row apart defeat the core's prefetcher |
| + every line of every row prefetched NTA 1 KB ahead | | 24 tok/s (T0 23, 2 KB T0 25.6, 3 KB NTA 24.7) |
| **+ the next group's rows prefetched front to back** (pn_pf8, one stream) | | 35 tok/s; two groups ahead / T0 the same |
| + q6_k's two runs a block split by two lane swaps instead of extracts and an insert | q6_k 42.6 | |
| + the last group of a row is the last eight blocks (18 = 8 + 8 + 2 paid two gathers a block before) | | |
| + a short prefill panel (a split ending on four rows) runs as a padded panel into scratch, not through the decode dot per column | | SmolLM2-360M prefill -12% -> level |
| + four-row groups where a split leaves four (960 rows over 16 threads is 60 each) | | |

The kept form against main, `bench --no-warm --draft 0 -t 16`, A B B A x 3,
caches dropped and the file read before each run, 04:2x-04:40, tok/s,
median (range):

| file | prefill A | B | decode A | B | |
|---|---|---|---|---|---|
| smollm2-360m (q8_0) | 2166.8 (2098-2288) | 2119.9 (2072-2322) | 137.1 (136.6-139.0) | **133.2** (127.9-134.8) | **-2.9%** |
| lfm2.5-1.2b (q4_0) | 1193.8 (1184-1222) | 1191.7 (1183-1207) | 88.9 (87.6-92.2) | 89.9 (88.9-90.4) | level |
| llama-3.2-1b (q4_k, q6_k head) | 1127.5 (1116-1182) | 1127.7 (1110-1147) | 76.7 (75.9-78.1) | **74.0** (73.1-75.1) | **-3.5%** |
| minicpm5-1b (q6_k) | 1496.5 (1471-1730) | 1537.8 (1485-1561) | 105.6 (101.5-108.3) | **102.0** (99.0-103.6) | **-3.4%** |

Prefill level everywhere; the two-stage head's decode (`decode (prose)`)
level on Llama-3.2-1B (A 81.0-84.9, B 80.3-84.1). Decode is **3-3.5% down
on q8_0, q4_k and q6_k files** and level on q4_0. What is left is the
arithmetic of putting the scales of eight rows into the lanes the chain
needs, against a loop that had none; the probe's q4_k (+8%) and q6_k
(+14%) carry most of it. **Not kept on this evidence alone: it is the
user's call whether bit-exact cold/warm is worth 3% of desktop decode.**

Exactness: `tests/kcheck --exact` 0 differences (every type, T 1-9, 64, 129,
odd cuts, single rows, the head's row list); full kcheck 0 failures with
real rows of a q4_0, q8_0, q4_k and q6_k file. `pinfer serve`, same greedy
prompt cold then warm then after another prompt, 48 tokens with
`top_logprobs` 5: main differs from the first token (Llama-3.2-1B
-0.18506 / -0.19007; Gemma 4 E2B -0.00661 / -0.00791, texts apart), this
tree identical in every printed logprob on both.

The ref change's paired nll (`BACKEND=ref`, `4245f74` against the fused
order, `ppl -c 1024` over README.md's first 24 KB, 1024 positions each):
smollm2-135m (q8_0) t -0.52, lfm2.5-230m (q4_0) t -1.28, granite-4.0-350m
(q6_k) t -1.13, granite-4.0-1b (q4_k) t -0.00. All indistinguishable.

Not merged (2026-10-09): main keeps this backend's old decode kernels, and
`tests/kcheck` reports this backend's differences from ref without failing
on them (`exact_exempt`) until the climb below closes the gap. The exact
kernels measured above are on branch `int8-exact`.

---

# 2026-10-17 — the image towers' attention on an N95

The N95 (`ssh peter@192.168.86.141`, Windows 11, 4 Gracemont cores, High
performance: 158% of the 1.7 GHz base on all four, 2.69 GHz), llvm-mingw
clang 23, tree `180cfab`. Gemma 4 E2B's tower took 11.36 s to encode
airliner.jpg (1024 x 768, 266 tokens, 2394 patches) where pi5-8gb takes
6.78 s. A phase-timing build (`tests/visenc --runs 3`, not committed):

| phase | N95 s | pi5-8gb s | N95 GMAC/s | Pi GMAC/s |
|---|---|---|---|---|
| q, k and v (68 GMAC) | 1.10 | 0.55 | 62 | 124 |
| attention (141 GMAC) | 5.65 | 3.83 | 24.9 | 36.8 |
| the rest: o, the gated MLP, norms (294 GMAC) | 4.63 | 2.37 | 63 | 124 |

Thread 0 of the N95's attention: scores 1.94 s, softmax 1.52 s, accumulate
2.09 s. Qwen3.5-2B's tower (936 patches, 16 heads of 64) was worse: 5.0 s of
its 9.6 s encode in 43 GMAC of attention, 8.6 GMAC/s, the accumulate 3.53 s
of it. Reading this file says why. The run-at-a-time pair was never written
for x86: `pn_k_attn_scores_n` and `pn_k_attn_accum_n` call the per-position
kernels once per position, so

- the accumulate loads and stores the sixteen-row output block once per
  position - against the store port, and on Qwen's towers, whose rows are
  1024 floats apart, sixteen rows 4 KB apart that share one L1 set;
- the scores convert K per row group and fold every score with its own
  horizontal add;
- the softmax is the platform's scalar `expf` with a double sum: 1.2 billion
  of them for one Gemma picture, a quarter of the attention, on UCRT's expf.

The instrument is `tests/encattn` (new: one tower layer's attention on random
K and V under the engine's schedule, thread 0 split by phase, an output
digest), which reads 347 ms a layer x 16 = 5.56 s for Gemma (the engine 5.65)
and 187 ms x 24 = 4.5 s for Qwen3.5-2B (5.0).

| # | hypothesis |
|---|---|
| A1 | **Accumulate as neon-dp's: a converted V run, output held in registers.** Convert 16 KB of V rows to fp32 once, then four rows x sixteen lanes of output stay in eight ymm for the whole run, the weights broadcast a position at a time. Each element's chain is the per-position body's, so bit-identical. Predict the accumulate 2x on Gemma's geometry and the Qwen collapse gone |
| A2 | **Scores as a register tile from a converted K run.** R rows x four positions, one ymm accumulator each as the per-position body has, the four scores of a row folded together in pn_hsum256's order (bit-identical), the queries packed beside the run so no row is 4 KB from the next. Predict scores +30% |
| A3 | **A vector softmax on pn_exp8,** four vectors a step, the sum in float, as neon-dp's: changes arithmetic (X1 measured it clean on nll and rejected it for not moving text prefill), so it needs its nll again. Predict softmax 4x on the N95 |

Measured with `tests/encattn 2394 12 5 4` on the N95 (medians of 5; thread
0's phases), digests compared:

| build | layer ms | scores (GMAC/s a core) | softmax ns/elt | accumulate (GMAC/s a core) | digest |
|---|---|---|---|---|---|
| before | 347.4 | 128.6 (8.6) | 5.34 | 121.9 (9.0) | adeb353d88aab55b |
| A1 + A2 (R = 2) | 269.9 | 102.4 (10.7) | 5.58 | 65.2 (16.9) | adeb353d88aab55b |
| A2 at R = 1 / 3 / 4 | 246.5 / 251.7 / 259.3 | 87.4 / 88.6 / 99.3 | | | same |
| A2, R = 2, K not converted after the first run (wrong; a price) | 253.9 | 95.6 | | | |
| A2, R = 2, the fold replaced by three adds (wrong; a price) | 238.4 | 80.7 | | | |
| A2 at P = 8 positions, R = 1 / 2 | 244.1 / 264.4 | 85.5 / 98.7 | | | same |
| + A3, R = 1 / 3 | 180.8 / 177.9 | 88.2 / 90.6 | 1.38 | 63.8 (17.2) | 7e5be3268db632f5 |
| A1 at six rows (12 accumulators) | 191.7 / 189.8 | | | 73.6 (14.9) | same |
| pn_exp8 rounding by adding 1.5 * 2^23 instead of VROUNDPS + VCVTPS2DQ (bit-identical) | 181.6 / 176.5 | | 1.34 / 1.35 | | same |

One core alone (`tests/encattn 2394 12 3 1`, A1 + A2 at R = 2): scores
13.6, accumulate 22.8 GMAC/s, the accumulate 84% of a lone core's FMA peak
at its 3.4 GHz turbo. The 9950X (WSL2, gcc 15.2, four threads) picks R = 3
for the scores (61.0 GMAC/s a core against 51.4 at R = 1 and 54.8 at 2) and
the N95 cannot tell 1 from 3 (12.4-12.9), so the tile is three rows. The
fold is the scores' largest cost after the FMAs (a fifth of them on the
N95), and it is the per-position body's order that sets it; a GEMM-shaped
tile with positions in lanes would need that order changed for every path.
The 1.5 * 2^23 rounding is 3% of the softmax here and nothing on the 9950X,
so pn_exp8 keeps its two converts (on the A76 the same change is worth
having: backend/neon-dp/CLIMB.md, e1).

Kept: A1, A2 at R = 3, A3. Same digest from the N95's clang build and the
desktop's gcc build. `tests/kcheck`: 0 failures, with the tiles' row and
position remainders added (`check_attn_n` at G 9-15) and two longer
softmax rows.

A3's paired nll (the desktop, `ppl -c 4096` over the first 100 KB of
wikitext-2 test, `180cfab` against this tree): smollm2-135m t +0.53,
llama-3.2-1b t -0.02, qwen3.5-0.8b t -1.03. Indistinguishable.

What it lifts beyond the towers, `bench --no-warm`, PN_BENCH_TG=8 on the
N95 (A B B A x 3, medians, tok/s) and PN_BENCH_TG=16 `-t 16` on the 9950X:

| file | N95 prefill A -> B | N95 decode | 9950X prefill | 9950X decode |
|---|---|---|---|---|
| smollm2-135m (G 3: block of eight, tiles + softmax) | 485.0 -> 540.7 (+11.5%) | 83.8 -> 84.6 | 5033 -> 5725 (+13.7%) | 325.8 -> 323.7 |
| lfm2.5-350m (block of eight) | 316.3 -> 326.1 (+3.1%) | 69.2 -> 67.9 (ranges overlap) | | |
| minicpm5-1b (G 8, head_dim 128: tiles in the prompt's items) | 124.9 -> 128.1 (+2.6%) | 28.6 -> 28.6 | 1473 -> 1609 (+9.3%) | 106.1 -> 103.0 (ranges overlap) |
| granite-4.0-350m (G 4: softmax only) | 230.0 -> 237.8 (+3.4%) | 53.8 -> 55.7 (+3.5%) | 2905 -> 3081 (+6.1%) | 190.5 -> 194.5 |
| qwen3.5-0.8b (softmax only) | 117.2 -> 117.6 | 26.0 -> 25.8 | | |
| llama-3.2-1b (softmax only) | 86.6 -> 87.1 | 20.4 -> 20.2 | 1126 -> 1148 | 78.7 -> 77.6 |

The engine, `pinfer bench --image airliner.jpg` on the N95 (`180cfab` A
against this tree B, A B B A x 3, encode ms, each of three):

| file | encode A | encode B | first token A -> B |
|---|---|---|---|
| gemma-4-e2b (2394 patches, 12 heads of 64) | 11327 / 11502 / 11377 | 8910 / 9060 / 8937 (-21%) | 18.7 -> 16.3 s |
| qwen3.5-2b (936 patches, 16 heads of 64) | 9386 / 9474 / 9362 | 5703 / 5513 / 5491 (-41%) | 14.3 -> 10.4 s |
| qwen3.5-0.8b (936 patches, 12 heads of 64) | 1997 / 1968 / 1999 | 1721 / 1741 / 1718 (-14%) | 4.1 -> 3.8 s |

Gemma's tower is now 8.9 s against pi5-8gb's 6.6. What is left of the gap
is not the attention (3.2 s here, 3.7 on the Pi) but the int8 matmuls: q,
k, v and the rest of the block run at 62-63 GMAC/s on the N95 against the
Pi's 124, 5.7 s of the encode. A build with -mavxvnni (not one this
Makefile can ship as the pinned x86 artifact) took those parts 5.77 ->
4.78 s and the encode 8.90 -> 7.95 s: the next lead is the int8 panel,
not attention.

`make check`'s smoke test on k2-horizon-0.9b ("What is the capital of
Paris?", limit 300) goes 191 -> 690 tokens with A3: greedy decoding takes
another path at a rounding difference, and the case is the one smoke.py
already records as failing on avx2 (337 tokens, 2026-09-23). With A3 off
(the scalar softmax) it passes at 191.

# 2026-10-17 — VNNI chosen at run time

The shipped x86 build is `-mavx2 -mfma -mf16c` so that one binary runs on
every AVX2 machine, and so it never runs the `#ifdef __AVXVNNI__` paths in
`pn_dot32`, `pn_blk_nib` and `pn_unit_q6`. H5 above priced `-mavxvnni` at
+6.7% of prefill on the 9950X before the H6/H7 panel rewrite, and the N95
section above measured a `-mavxvnni` build at 8.90 -> 7.95 s of Gemma's
encode. The aim is one binary that runs `VPDPBUSD` where the CPU has it.

Machines: the 9950X (Zen 5: AVX-VNNI and AVX512-VNNI both), the N95
(Gracemont, said to have AVX-VNNI: to be confirmed on the box), LENNY
(Ryzen 7 PRO 8840HS, Zen 4: AVX512-VNNI with VL and no AVX-VNNI).

Hypotheses, written before the edit:

| # | hypothesis |
|---|---|
| V1 | **The int8 gemm compiled once per dot product, the pick made from CPUID and XCR0 at the first call.** The integer sums are exact on both paths, so the float out is bit-identical to the `VPMADDUBSW` build and kcheck can hold every path to path 0. Predict prefill +5-10% on the 9950X and the N95 (H5's 6.7%, though the H7 int16 adds in `pn_blk_nib` took part of what VNNI used to win on the four-bit panels), Gemma's encode on the N95 8.9 -> 8.0 s, decode unchanged everywhere (it is bandwidth) |
| V2 | **The dispatch costs nothing:** one indirect call per gemm call. Predict decode and prefill of the `VPMADDUBSW` path inside the spread of the build before this one |
| V3 | **The EVEX form at ymm (`AVX512_VNNI` + `AVX512VL`) for Zen 4,** the same `VPDPBUSD` with the other encoding. Zen 4 runs a ymm op at full width, so predict LENNY gains what the 9950X gains from V1. If it is inside LENNY's spread, it is not carried |
| V4 | **q8_0's prefill panel on VNNI takes the offset trick.** With no int16 stage the weights can go in as w+128 (one XOR at pack time) against the signed activations, and -128 times each block's activation sum, an int32 per block per column computed once per matmul like q6_k's bias, seeds the accumulator. The inner loop loses its VPSIGNB and its separate add: per group per column a broadcast and one VPDPBUSD where it was a broadcast, a VPSIGNB, a VPDPBUSD and a VPADDD. Exact, so bit-identical. Every image tower ships q8_0, so predict the q8_0 panel ~1.5x on VNNI and the towers' encode down by a fifth to a quarter (smollm2-135m, the q8_0 text file, is V1's one non-gain on the 9950X) |
| V5 | **The VNNI panels walk the block group by group, columns inside.** On the 9950X the EVEX object's prefill reads 0-6% above the VEX object's on the same CPU (q6_k files the most), and the disassembly says why: the VEX gemm has 20 ymm spill slots where the EVEX one, with 32 registers, has none. The panel loads a block's eight weight groups into eight registers and then runs each column through all of them; with VPDPBUSD there is no int16 stage to keep per column, so looping groups outside and columns inside needs one weight register and NC accumulators. Predict the VEX spills gone and VEX prefill level with EVEX on the 9950X, and the N95, which has only VEX, up by as much |

### What detects what

`gemm_i8.c` (the decode dots, the prefill panels, `gemm_i8`) is compiled
three times, plain, `-mavxvnni` and `-mavx512vnni -mavx512vl`, and
`kernels.c` calls one through a pointer set by a constructor before `main`:

| path | runs when |
|---|---|
| `avx512vnni` (EVEX `VPDPBUSD` at ymm) | max leaf >= 7, OSXSAVE, XCR0 bits 1-2 (xmm, ymm) and 5-7 (opmask, zmm), CPUID.(7,0) EBX bit 16 (AVX512F) and bit 31 (VL) and ECX bit 11 (VNNI) |
| `avxvnni` (VEX `VPDPBUSD`) | max leaf >= 7, OSXSAVE, XCR0 bits 1-2, CPUID.(7,0).EAX >= 1, CPUID.(7,1) EAX bit 4 |
| `maddubs` | always |

Any question without a yes is a no. `PN_I8_DOT=<name>` asks for a path for
an A/B on one binary and is ignored where the CPU lacks it. `bench` prints the
pick on its backend line (`backend: avx2, int8 dot avxvnni`). The N95 reports
`avxvnni` (so Gracemont has AVX-VNNI, and runs it), LENNY `avx512vnni`, the
9950X both. A compiler that does not know a flag (gcc < 11, clang < 12)
builds without that path (`make DOTS=` builds the plain binary, checked).

The separation is checked as well as the CPUID logic: `tests/isacheck.sh`
reads the binary's disassembly (GNU objdump, or llvm-objdump for the .exe)
and fails if any function with an EVEX or `VPDPBUSD` instruction is reached
from a function without one, or is not one of the two entries. On gcc 15 LTO
the 9950X build has 8 such functions (14 before V4), all behind the entries;
the static `-mavxvnni` build of `2283f68` fails it as it should (`mmr_worker`
reaches `gemm_i8`). It runs in `make check-c` on pinfer and kcheck, and in
check-win on the .exe files.

### Correctness

Integer sums are exact on every path, so the floats are the same bits.
kcheck's new `check_dots` runs every path the CPU has against path 0 on
q8_0, q4_1, q4_0, q4_k and q6_k at T 1, 3, 8, 9, 64 and 129 (past `PN_BT`),
five shapes each (a chunk, odd cuts, the panel order, a column alone, the
head's scattered rows), random and with every quant and activation at the
end of its range: 216 cases, 0 values differ on the 9950X (both VNNI paths),
the N95 (`kcheck.exe`, avxvnni) and LENNY (`kcheck.exe`, avx512vnni). A
mutation (VPDPBUSD's operands swapped in the EVEX object) failed all 180
cases the check had then.
`logits --all --json --top 10` hashes on smollm2-135m, lfm2.5-350m,
minicpm5-1b, qwen3.5-0.8b and granite-4.0-1b and `tests/visenc` digests on
Gemma 4 E2B and Qwen3.5-0.8B are identical on all three paths and to the
`2283f68` binary. Arithmetic did not change, so no nll was needed.

### Measured

`pinfer bench --no-warm` (PP 512), the variants interleaved and the order
reversed every other round, medians with (min-max). `base` is `2283f68`'s
binary; the other columns are one binary of this tree with `PN_I8_DOT`.

**V1 and V2.** The 9950X (WSL2, gcc 15.2, 16 threads, five rounds), the
V1 binary (before V4):

| file (type) | prefill base | maddubs | avxvnni | avx512vnni | decode base -> avx512vnni |
|---|---|---|---|---|---|
| smollm2-135m (q8_0) | 6278 (5977-7383) | 5894 (5801-6214) | 5583 (5486-6381) | 6622 (6458-6750) | 329.4 -> 338.3 |
| lfm2.5-350m (q4_0) | 4028 (2330-4280) | 4053 | 4674 (+16.0%) | 4745 (+17.8%) | 289.5 -> 289.3 |
| minicpm5-1b (q4_k) | 1537.5 (763-1588) | 1564.3 | 1846.9 (+20.1%) | 1887.9 (+22.8%) | 104.8 -> 104.5 |
| llama-3.2-1b (q6_k) | 1127.1 | 1141.4 | 1353.5 (+20.1%) | 1336.8 (+18.6%) | 76.9 -> 77.1 |
| qwen3.5-2b (q6_k) | 739.6 | 748.1 | 856.7 (+15.8%) | 848.7 (+14.8%) | 39.4 -> 39.6 |
| granite-4.0-1b (q4_k) | 718.5 | 719.6 | 855.2 (+19.0%) | 851.2 (+18.5%) | 52.6 -> 53.1 |

(Base's low minimums are its first round, which read the files in.) VNNI
is worth 15-23% of prefill on every four- and six-bit file, three times H5's
6.7%: the H6/H7 panel is now short enough that the multiply is most of it.
Decode does not move on this box (it is bandwidth). The dispatch costs
nothing: `maddubs` is inside base's spread on every file and the logits are
the same bits. But the q8_0 file did not gain, and the q8_0 panel is what
every image tower runs: V1 made the towers' encode *slower* on the 9950X
(Gemma 808 -> 849 ms, Qwen3.5-2B 447 -> 496 ms). The sign trick's two
`VPSIGNB` and the separate add stay in the loop with VNNI, and a
`VPDPBUSD` from zero costs what the pair did. That is V4.

**V4: q8_0's offset trick on VNNI. Kept.** The 9950X, three rounds of the
towers (`--image airliner.jpg`, encode ms) and five of the q8_0 text files:

| file | base | maddubs | V1 avxvnni | V4 avxvnni | V4 avx512vnni |
|---|---|---|---|---|---|
| gemma-4-e2b encode | 807.7 (800-808) | 798.1 | 848.8 | 637.2 (626-641, -21.1%) | 648.1 (644-652, -19.8%) |
| qwen3.5-2b encode | 446.7 (439-463) | 454.9 | 496.4 | 332.3 (322-333, -25.6%) | 324.1 (323-329, -27.4%) |
| qwen3.5-0.8b encode | 142.2 (139-143) | 144.1 | 150.2 | 109.6 (109-111, -22.9%) | 105.8 (103-111, -25.6%) |
| smollm2-135m prefill | 6006 (5634-6622) | 6065 | 5519 | 7624 (+26.9%) | 7664 (7161-7847, +27.6%) |
| smollm2-360m prefill | 2338 (1290-2436) | 2369 | 2221 | 3275 (+40.1%) | 3296 (2884-3336, +41.0%) |

The N95 (Windows 11, llvm-mingw clang 23, 4 threads, three rounds; base
`2283f68`'s .exe; PP 512 TG 8, Gemma's from `C:\pinfer-bench\e2b` at PP 64):

| file | base | maddubs | V1 avxvnni | V4 avxvnni |
|---|---|---|---|---|
| gemma-4-e2b encode ms | 8928.7 (8926-8931) | 8941.9 | 7981.0 (-10.6%) | **7019.0 (7012-7051, -21.4%)** |
| qwen3.5-2b encode ms | 5515.2 (5510-5526) | 5553.9 | 4766.0 (-13.6%) | **4040.0 (4022-4068, -26.7%)** |
| qwen3.5-0.8b encode ms | 1725.4 (1683-1745) | 1725.6 | 1501.2 (-13.0%) | **1283.9 (1262-1285, -25.6%)** |
| gemma-4-e2b prefill | 40.4 (39.8-40.4) | 40.3 | 48.7 | 48.9 (+21.0%) |
| qwen3.5-2b prefill | 50.3 (49.5-50.4) | 50.1 | 62.6 | 62.1 (+23.5%) |
| qwen3.5-0.8b prefill | 117.4 (115-118) | 117.4 | 140.8 | 138.6 (+18.1%) |
| smollm2-135m prefill (q8_0) | 515.6 (515-522) | 515.4 | 639.5 | 727.4 (719-753, +41.1%) |
| smollm2-360m prefill (q8_0) | 192.4 (192-196) | 193.3 | 231.9 | 281.9 (257-284, +46.5%) |

and the V1 run of the rest (V4 does not touch their kernels):
lfm2.5-350m 323.5 (316-329) -> 350.5 (344-352, +8.3%), minicpm5-1b 127.7
(125-128) -> 140.0 (134-140, +9.6%), llama-3.2-1b 87.0 (85-87) -> 98.1
(96-98, +12.8%), granite-4.0-1b 55.6 (55-56) -> 62.2 (62.2-62.4, +11.9%).
Decode on every file inside its spread (gemma 9.7 -> 9.7, qwen3.5-2b 11.1 ->
11.2, minicpm5-1b 28.8 -> 28.6, smollm2-135m 84.9 -> 85.6). Gemma's encode
is 7.0 s against 8.9; pi5-8gb's is 6.6.

**V3: the EVEX form for Zen 4. Kept.** LENNY (Ryzen 7 PRO 8840HS, Windows
11, "Best performance" on mains, clang 23, 8 threads, three rounds; the
laptop's spread is wider than the desktop's):

| file | base | maddubs | V1 avx512vnni | V4 avx512vnni |
|---|---|---|---|---|
| gemma-4-e2b encode ms | 3234.6 (3218-3241) | 3210.2 | 2831.7 (-12.5%) | **2314.9 (2293-2351, -28.4%)** |
| qwen3.5-2b encode ms | 1949.6 (1948-1950) | 1936.5 | 1600.3 (-17.9%) | **1178.6 (1155-1184, -39.5%)** |
| qwen3.5-0.8b encode ms | 591.4 (591-596) | 593.1 | 276.4 (-53.3%) | **215.5 (213-229, -63.6%)** |
| gemma-4-e2b prefill | 232.3 (229-239) | 237.5 | 318.6 | 330.6 (+42.3%) |
| qwen3.5-2b prefill | 320.6 (304-323) | 318.5 | 436.0 | 436.7 (+36.2%) |
| smollm2-135m prefill (q8_0) | 2103.6 (2094-2432) | 2168.3 | 2674.5 | 3284.7 (3082-3426, +56.1%) |
| smollm2-360m prefill (q8_0) | 753.7 (714-867) | 739.5 | 962.3 | 1292.5 (1288-1528, +71.5%) |

and V1's text run: lfm2.5-350m 1726 (1663-1778) -> 2087 (2034-2231,
+20.9%), minicpm5-1b 655 (649-710) -> 766 (696-884, +16.9%; a second run
read 679 -> 666 with ranges overlapping, so call it unresolved),
llama-3.2-1b 501 (488-503) -> 666 (606-694, +32.7%), qwen3.5-2b 311
(311-312) -> 447 (434-452, +43.7%), granite-4.0-1b 333 (318-343) -> 353
(332-357, +6.0%). **Decode moves on LENNY**, unlike on the other two: the
q6_k files' decode dot is compute-bound at eight Zen 4 threads, and
llama-3.2-1b reads 53.1 -> 57.1 (+7.5%), qwen3.5-2b 27.2 -> 31.5 (+15.8%),
gemma-4-e2b 21.5 -> 25.1 (+16.7%), qwen3.5-0.8b 62.6 -> 71.4 (+14.1%); the
four-bit and q8_0 files are level. `maddubs` against base, six rounds at TG
64 (V2 on this box): decode 189.6 -> 189.6, 197.2 -> 195.8, 60.3 -> 60.5.
The 0.8B's tower is the largest single gain here, 2.7x, where the other two
boxes see a quarter; why Zen 4 gains so much more on the smallest tower was
not looked into.

The EVEX form is the only VNNI Zen 4 has, it is worth 6-44% of LENNY's
prefill and a quarter to two thirds of its towers' encode, and it costs one
more compile of one file: carried.

**Which form where a CPU has both.** The 9950X, the V4 binary, six rounds
each, `avxvnni` against `avx512vnni` prefill: smollm2-360m -1.3%,
lfm2.5-350m +1.6%, minicpm5-1b +1.6%, llama-3.2-1b +1.9%, qwen3.5-2b
+6.0% (873-954 against 434-902), gemma-4-e2b +5.5% (637-676 against
392-635), and again in a second run: qwen3.5-2b +5.7%, gemma +6.0%. The
EVEX object has 32 ymm registers and no spill slots in the gemm where the
VEX one has twenty. So `avx512vnni` is preferred where both are present
(measured on Zen 5 only; on an Intel part with both it is a guess).

**V5: the VEX panel group-outer. Rejected.** Two forms, the second leaving
the plain object's code byte-identical (the first had moved its FMAs and
spilled more). On the 9950X: VEX prefill +3.5-5.9% on gemma in one run and
+0.2% in the next, spill slots 20 -> 5 or 15 depending on the form. On the
N95, the machine VEX matters for, three rounds of each against V4: qwen3.5-2b
62.4 / 62.8 / 62.4, lfm2.5-350m 353.4 / 358.2 / 363.7, minicpm5-1b 139.3 /
138.2 / 138.0, smollm2-360m 288.0 / 285.5 / 285.5, Gemma's encode 7078 /
7066 / 7018 ms: inside the spread. Gracemont's ymm ops are two 128-bit
halves, and a spill is not what it waits on. Reverted.

# 2026-10-19 — the image towers' attention at head width 72, and the engine's encoder schedule

Trees: `0aa6539` against it plus the encoder changes of
`backend/neon-dp/CLIMB.md`'s 2026-10-19 entry. This file does not take the
block whole (`pn_k_attn_bidir_hd` is 0), so core composes it from the
three kernels, as before. Of that entry's changes, two reach this file:
a7, one attention job a layer in place over Q, and a8, an encoder job's
items one at a time from a counter in head-major order.

| # | hypothesis |
|---|---|
| x1 | **The tiled accumulate at head_dim 72.** `accum_n_tiled` keyed on hd % 16 == 0, so SigLIP2 so400m's 72 (LFM2.5-VL-1.6B and 3B, Qwen3.5-9B's tower) took the untiled body. An 8-lane tail in `PN_AC_ROWS` (one ymm a row) and a `PN_AC_RUN(72)` literal let the tile take hd % 8 == 0. The same FMAs in the same order per element, so the same bits. Predict head width 72's attention -20% |

(x1 was stated here after the edit, which went in with the neon-dp climb.
`tests/kcheck`'s head_dim 72 cases pass.)

Bits: `tests/visenc`'s rows hashes are identical, base against new, on all
seven shipped towers x two images (Qwen3.5-0.8B, 2B, 9B, Gemma 4 E2B,
LFM2.5-VL-450M, 1.6B, 3B). `tests/encattn` digests are identical at all
three geometries.

Timing, the desktop (9950X, WSL2), shared with other jobs: load average
18.4-19.6 on 32 threads through the run. These are noisy, and are a
no-regression line rather than a measurement of the gain. A B B A, 8
threads. `encattn N heads 5 8 hd`, medians:

| geometry | A | B | B | A |
|---|---|---|---|---|
| 936 x 16 x 72 | 13.75 | 10.41 | 15.13 | 13.19 ms |
| 936 x 12 x 64 | 6.14 | 8.49 | 5.70 | 5.95 ms |
| 2394 x 12 x 64 | 40.04 | 44.36 | 40.64 | 38.39 ms |

`tests/visenc --runs 3`, airliner.jpg, best encode. Attention is the
pool's total over the process:

| tower | encode A / B / B / A ms | attention A / B / B / A ms |
|---|---|---|
| Qwen3.5-0.8B | 259 / 203 / 211 / 214 | 215 / 187 / 192 / 217 |
| LFM2.5-VL-1.6B (72) | 923 / 805 / 690 / 898 | 913 / 656 / 621 / 890 |
| Gemma 4 E2B | 1074 / 1264 / 1150 / 1335 | 1570 / 1618 / 1510 / 1759 |

Kept. At width 72 every B is under every A (attention -29% on the
medians). At 64 the spread on this box is wider than any difference.

# 2026-10-20 — the Windows x64 exe: MSYS2 gcc 16.2 against llvm-mingw clang 23

Tree `6b19283`, unchanged; only the compiler differs. The shipped
`make win_x64` is llvm-mingw 20260922's clang 23.1.2. The other build is
the same Makefile run under MSYS2 UCRT64 on the Core 3 304 with
`CC=gcc WINDRES=windres` (gcc 16.2.0 Rev6): the same -O3, -flto=auto,
-mavx2 -mfma -mf16c and both VPDPBUSD objects, plus the
`-finline-limit=3000` the probe takes for gcc and drops for clang.

| # | hypothesis |
|---|---|
| g1 | **gcc 16 builds a faster pinfer.exe than clang 23.** A sibling C project's Windows exe ran 20% faster built with MSYS2 gcc 16.2 than with a mingw gcc 13 cross-build, on a 9950X. Predict: decode level (it is bandwidth: the file's bytes over membw), prefill within the spread or a few percent either way, since the panel is intrinsics either compiler schedules and the 20% was gcc 13 against gcc 16, not clang |

Bits. Both builds pass `tests/kcheck` (0 failures; on the 9950X its 441
lines differ in one, the rope sweep's worst relative error, 5.4e-16 against
6e-16; the int8 dot paths, maddubs and both VPDPBUSD forms, 0 values
differ on both CPUs). `pinfer logits` on llama-3.2-1b, qwen3.5-0.8b and
gemma-4-e2b prints the same bytes from the clang and the gcc 16 exe. The
gcc 16 exe also passes the `win_x64_check` set, run by hand on the 9950X
(fp16check, kcheck, mdcheck, decidecheck, isacheck on pinfer.exe and
kcheck.exe, snapcheck on qwen3.5-0.8b, jsoncheck on smollm2-360m and
qwen3.5-0.8b, toolcheck on qwen3.5-0.8b): 0 failures. `tests/isabench` is
aarch64 inline asm and does not build for x86-64, so kcheck is the
compiler check here.

Build. gcc 16 (UCRT) builds with 0 warnings. The one friction is
`WINDRES`, which the Makefile derives by replacing `clang` in `CC`: with
`CC=gcc` it comes out `gcc`, so it has to be named. Ubuntu's mingw gcc 13
(`x86_64-w64-mingw32-gcc-posix`, msvcrt) builds with 26 `-Wformat`
warnings, all `%zu`, and its logits differ from the other two in the
printed bytes.

Timing: `pinfer bench` (512 prompt, 64 decode tokens), default threads,
native .exe files, one model at a time, clang then gcc per model (A B A B).
Medians, (min-max), tok/s.

The 304 (Core 3 304, 1P + 4 LP-E, avxvnni chosen; Balanced scheme as
found; tasklist and typeperf idle, 0-6%, before each run). Eight rounds:

| file | phase | clang 23 | gcc 16 | gcc/clang |
|---|---|---|---|---|
| llama-3.2-1b | prefill | 337.6 (325.0-341.5) | 340.9 (338.0-348.2) | +1.0% |
| llama-3.2-1b | decode | 42.0 (40.9-43.1) | 42.0 (41.6-42.6) | -0.1% |
| qwen3.5-0.8b | prefill | 517.0 (510.7-533.0) | 499.1 (411.2-515.8) | -3.5% |
| qwen3.5-0.8b | decode | 54.7 (52.2-55.7) | 53.9 (23.6-55.3) | -1.5% |
| gemma-4-e2b | prefill | 162.1 (156.6-163.5) | 157.3 (138.2-158.3) | -3.0% |
| gemma-4-e2b | decode | 19.1 (19.0-19.4) | 19.2 (19.1-19.3) | +0.3% |

(The 411.2 / 23.6 pair is one disturbed gcc run in round 2; the 138.2 one
gcc run in round 8. Rounds 4-8 alone: gemma prefill 162.2 (161.6-163.5)
against 157.9 (138.2-158.3), every gcc run under every clang run.)

The desktop (9950X, avx512vnni chosen, Windows idle at 1.5%, WSL load
0.1). Six rounds; gcc 13 as a third column in the last three:

| file | phase | clang 23 | gcc 16 | gcc/clang | gcc 13 (n=3) |
|---|---|---|---|---|---|
| llama-3.2-1b | prefill | 1814.7 (1766.0-1914.1) | 1754.7 (1717.8-2003.4) | -3.3% | 1781.8 (1670.8-1891.6) |
| llama-3.2-1b | decode | 83.2 (83.1-83.9) | 84.0 (83.3-84.4) | +0.8% | 82.8 (82.4-83.2) |
| qwen3.5-0.8b | prefill | 2550.3 (2428.5-2707.4) | 2483.8 (2255.7-2749.9) | -2.6% | 2245.2 (2242.7-2260.4) |
| qwen3.5-0.8b | decode | 97.2 (96.7-98.2) | 97.7 (92.6-99.3) | +0.4% | 97.8 (97.4-98.0) |
| gemma-4-e2b | prefill | 849.7 (823.0-914.4) | 816.8 (784.3-864.5) | -3.9% | 862.9 (859.3-871.8) |
| gemma-4-e2b | decode | 35.8 (35.5-36.1) | 36.0 (35.7-36.1) | +0.6% | 36.2 (36.1-36.2) |

Where: the int8 gemm, split by forcing the path (`PN_I8_DOT`, A B A B, three
rounds each). The plain AVX2 object (maddubs, built with -mavx2 only) is
faster from gcc; the two VPDPBUSD objects are faster from clang:

| box | file | path | clang prefill | gcc prefill | gcc/clang |
|---|---|---|---|---|---|
| 304 | llama-3.2-1b | maddubs | 248.4 (247.9-251.2) | 272.8 (268.0-274.9) | +9.8% |
| 304 | gemma-4-e2b | maddubs | 118.2 (118.0-120.2) | 120.7 (120.6-121.6) | +2.1% |
| 9950X | llama-3.2-1b | maddubs | 1407.9 (1381.0-1527.5) | 1506.2 (1427.5-1521.2) | +7.0% |
| 9950X | gemma-4-e2b | maddubs | 654.0 (623.1-671.9) | 690.2 (685.3-697.7) | +5.5% |
| 9950X | gemma-4-e2b | avxvnni | 808.8 (760.3-840.1) | 784.3 (769.4-784.7) | -3.0% |
| 9950X | gemma-4-e2b | avx512vnni | 893.2 (846.4-907.4) | 846.9 (810.0-863.4) | -5.2% |
| 9950X | llama-3.2-1b | avx512vnni | 1834.7 (1791.2-1928.5) | 1750.7 (1722.7-1904.6) | -4.6% |

Decode is the same under every path (inside 2.5%, mostly inside the spread).

**g1 rejected.** On the paths the shipped exe takes on the machines it is
for (avxvnni on Alder Lake-N and the Core 3, avx512vnni on Zen 4/5), gcc 16
is 3-4% slower in prefill on qwen3.5-0.8b and gemma-4-e2b, level on
llama-3.2-1b, and level in decode. The sibling project's 20% does not carry
over: it was gcc 13 against gcc 16, and here clang is already where gcc 16
is (gcc 13 is 12% under both on qwen3.5-0.8b prefill on the desktop, though
level or ahead on gemma). The shipped build stays clang.

Lead, not taken: on a CPU without VNNI (Haswell to Comet Lake, Zen 1-3)
the exe runs the maddubs gemm, and gcc builds that 2-10% faster in
prefill. That is a difference in how the two compilers schedule the same
intrinsics in `gemm_i8.c`'s plain object, so the next step is to diff the
two objects' inner loops (llvm-objdump on each) and, if one form is the
cause, write it into the source so clang emits it too; measured on a
non-VNNI AVX2 box, since forcing maddubs on a VNNI CPU is a stand-in.

# 2026-10-20 — a 512-bit int8 prompt panel for Zen 4 and Zen 5

Tree `4fd3e1f`. The `avx512vnni` object runs VPDPBUSD at ymm width, eight
weight rows to a vector (PN_PR). Every CPU that takes that path has zmm
registers and the EVEX encoding at 512 bits as well: Zen 5 desktop (the
9950X) and Strix Halo (evo1) run a zmm op on full-width datapaths, Zen 4
(LENNY, Ryzen 7 PRO 8840HS) as two 256-bit halves. The panel's lane is a
row, so a sixteen-row panel at zmm does per row exactly the integer and
float operations the eight-row one does, in the same order, and its
answers are the same bits.

Machines: the 9950X (Zen 5, WSL2, gcc 15.2), evo1 (Ryzen AI Max+ 395,
Zen 5, Ubuntu, gcc), LENNY (8840HS, Zen 4, Windows 11, llvm-mingw clang 23).

Hypotheses, written before the edit:

| # | hypothesis |
|---|---|
| Z1 | **A sixteen-row panel at zmm in the `avx512vnni` object.** Pack sixteen rows `[group of 4 k][16 rows][4 bytes]`, one zmm load a group; one broadcast (an embedded `{1to16}`) and one `VPDPBUSD zmm` per group per column, the scale and min epilogue at zmm. The eight-row ymm panel stays for an eight-row remainder (a dealt piece is a multiple of eight rows, not sixteen), so which rows meet which panel does not change any row's bits. Per sixteen rows the panel issues half the instructions. Predict prefill on the 9950X +15-30% on the four- and six-bit files (the panel is most of a chunk since V1), q8_0 files the same, decode unchanged (it does not use the panel); on LENNY +0-10% (the multiplies cost what they did, only the front end and the epilogue halve) |
| Z2 | **Nothing else moves.** The `maddubs` and `avxvnni` objects compile to the same inner loops (the row count is a constant in them), so a CPU without AVX-512 takes the path it took. Check: their panel functions' disassembly before and after, and `PN_I8_DOT=avxvnni` / `maddubs` prefill inside the spread of the base binary |

### Bits

The zmm panel's lane is a row, so `tests/kcheck`'s `check_dots` holds it
to the `maddubs` path as it holds the ymm one. Its case had 13 rows, which
never fills a sixteen-row panel, so it is now 29 (one zmm panel, one ymm
panel, five rows over): 216 cases x 5 shapes, 0 values differ. A mutation
(+1 in the zmm panel's integer seed) fails all 216. `pinfer logits --all
--json --top 10` digests on smollm2-360m (q8_0), lfm2.5-350m (q4_0),
minicpm5-1b (q4_k), llama-3.2-1b and qwen3.5-0.8b (q6_k), granite-4.0-1b
and qwen3.5-4b are the same from the base binary, this one, and this one
with `PN_I8_DOT=maddubs`. Arithmetic did not change, so no nll.

### Z1 and Z2 measured

The 9950X, WSL2, gcc 15.2, 16 threads, `pinfer bench --no-warm` (PP 512,
TG 64), base `4fd3e1f` against Z1, five rounds with the order reversed
every other round, WSL busy under 4% and Windows under 8% before each run.
Medians (min-max), tok/s:

| file (type) | prefill base | prefill Z1 | | decode base | decode Z1 |
|---|---|---|---|---|---|
| smollm2-360m (q8_0) | 4077.1 (3986.8-4224.7) | 4943.6 (4742.8-5023.0) | +21.3% | 137.9 (135.2-139.0) | 138.6 (135.7-139.9) |
| lfm2.5-350m (q4_0) | 5903.9 (5504.7-6028.7) | 8134.2 (7950.2-8384.3) | +37.8% | 284.6 (264.3-291.8) | 287.6 (282.4-294.3) |
| minicpm5-1b (q4_k) | 2245.8 (2210.5-2311.8) | 2942.9 (2895.9-3018.8) | +31.0% | 107.5 (99.7-108.2) | 106.5 (106.0-109.4) |
| llama-3.2-1b (q6_k) | 1652.3 (1626.3-1672.6) | 2183.0 (2139.2-2276.4) | +32.1% | 78.7 (75.1-80.1) | 78.2 (77.1-79.1) |
| qwen3.5-0.8b (q6_k) | 2281.3 (2222.6-2316.4) | 2782.7 (2681.8-2904.0) | +22.0% | 94.7 (90.9-96.1) | 95.7 (95.0-96.2) |
| llama-3.2-3b (q6_k) | 600.8 (596.7-612.3) | 821.6 (811.3-855.2) | +36.8% | 29.5 (29.4-30.3) | 29.5 (29.2-30.3) |
| qwen3.5-4b (q6_k) | 447.1 (441.0-450.2) | 591.1 (586.1-594.8) | +32.2% | 22.5 (22.0-22.8) | 22.4 (22.1-22.9) |

Every Z1 run is over every base run in prefill, on every file. Decode is
inside its spread on all seven. The gain is above the prediction: the
nibble and q6_k files +31-38% where the panel is the chunk, the q8_0 and
the Qwen3.5 0.8B less, since more of their chunk is elsewhere (embedding
and head width, the delta layers).

**Z2.** The same two binaries forced onto the other paths, three rounds,
four binaries interleaved:

| file | `avxvnni` base | `avxvnni` Z1 | `maddubs` base | `maddubs` Z1 |
|---|---|---|---|---|
| lfm2.5-350m | 5866.9 (5682.2-5882.5) | 5812.5 (5802.3-5872.9) | 4925.7 (4912.3-4934.3) | 4865.6 (4831.6-4995.1) |
| llama-3.2-1b | 1614.2 (1605.7-1614.3) | 1612.7 (1593.3-1617.1) | 1339.3 (1336.7-1397.8) | 1352.3 (1352.0-1375.5) |
| minicpm5-1b | 2226.3 (2209.5-2283.1) | 2266.1 (2154.7-2274.1) | 1895.1 (1884.2-1957.6) | 1896.2 (1887.2-1929.9) |

All inside the spread, decode too (80-108 on every cell, within 1.3%).
The two objects' code is not byte-identical (`pack_panel` takes the row
count; gcc 15 without LTO emits 3 and 2 more instructions in the two
entries, with registers renumbered), and it does not measure.

Z1 kept on the 9950X with gcc 15; Zen 4, the other Zen 5 and clang below.

Two more, written before their edits:

| # | hypothesis |
|---|---|
| Z3 | **Eight columns against a loaded zmm block, not four.** The zmm panel loads a block's eight weight vectors once per four columns; with 32 registers, eight weight vectors and eight accumulators fit (and the four-column body uses 14). Each weight load then feeds eight VPDPBUSD instead of four, so the load ports carry one 64-byte load per eight multiplies besides the broadcasts. Predict +3-8% prefill on the 9950X if the loop is load bound, level if it is the multiplies |
| Z4 | **Deal rows sixteen at a time where the zmm panel runs.** `pn_k_panel_rows` is 8, so the pool's halving pieces end in eight-row pieces, which go to the ymm panel at half the rate. Returning 16 when the chosen path has the zmm panel moves those rows onto it; the rows a split leaves after its last multiple of eight are the same rows either way, so the bits do not change. Predict +1-4% on files whose matrices are short (qwen3.5-0.8b, smollm2-360m), level on the 3B files |

**Z3 measured: rejected.** The 9950X, gcc 15.2, Z1 against Z3, five rounds:
prefill smollm2-360m 4920.6 (4586.1-5042.4) -> 4371.5 (4344.9-4456.2),
lfm2.5-350m 8130.0 -> 6935.3, minicpm5-1b 2998.6 -> 2661.3, llama-3.2-1b
2204.2 -> 1945.3, qwen3.5-0.8b 2715.8 -> 2551.5, llama-3.2-3b 813.2 ->
719.6, qwen3.5-4b 589.7 -> 521.9: -6 to -15%, every Z3 run under every Z1
run; decode level. The eight-column body does not fit: gcc gives each
zmm panel function 16 zmm spill slots (none at four columns) and triples
its length (331-389 instructions to 1009-1073), since the column pointers,
scales and accumulators of eight columns are live across the block loop
along with the eight weight vectors. Reverted; four columns stays.

**Z4 measured: kept.** The 9950X, gcc 15.2, Z1 against Z4, five rounds,
prefill (decode alongside):

| file | Z1 | Z4 | | decode Z1 -> Z4 |
|---|---|---|---|---|
| smollm2-360m | 4899.2 (4822.9-5017.5) | 5277.3 (5106.2-5413.9) | +7.7% | 139.2 -> 133.6 (132.2-143.9) |
| lfm2.5-350m | 8235.5 (7941.5-8396.2) | 8283.9 (7645.3-8508.0) | +0.6% | 281.0 -> 281.4 |
| minicpm5-1b | 2939.7 (2856.3-3055.5) | 3027.3 (2979.2-3047.5) | +3.0% | 105.1 -> 105.6 |
| llama-3.2-1b | 2162.9 (2128.4-2386.5) | 2219.3 (2175.4-2357.0) | +2.6% | 79.5 -> 80.5 |
| qwen3.5-0.8b | 2747.6 (2559.5-2770.9) | 2795.4 (2748.3-2820.1) | +1.7% | 95.3 -> 95.3 |
| llama-3.2-3b | 803.7 (797.7-816.2) | 822.0 (802.8-830.1) | +2.3% | 30.0 -> 30.1 |
| qwen3.5-4b | 587.9 (585.9-604.5) | 603.8 (601.7-609.0) | +2.7% | 22.7 -> 22.5 |

smollm2-360m's decode median read 4% low with its range over Z1's, so the
three smallest files again, eight rounds at TG 128: decode smollm2-360m
140.3 (139.2-145.4) -> 141.8 (138.8-148.7), smollm2-135m 349.9 (337.6-357.1)
-> 356.7 (346.1-363.4), lfm2.5-350m 296.3 (285.0-300.2) -> 293.8
(288.3-303.3): level. Prefill in that run: smollm2-360m 5005.6 -> 5426.0
(+8.4%), smollm2-135m 10505.8 -> 11338.7 (+7.9%), lfm2.5-350m 8204.4 ->
8624.6 (+5.1%), every Z4 run over every Z1 run on all three. The small
files gain most, as predicted: their matrices are short, so a larger share
of the dealt pieces were eight-row ones. Logits digests unchanged on all
seven files; the bits do not depend on the grain.

### The other compiler and the other two boxes

**clang 21.1.8 on the 9950X** (Linux build, `CC=clang`, kcheck 0 values
differ, isacheck ok), base against Z1, three rounds: smollm2-360m 3806.4
(3680.4-3894.9) -> 4554.2 (4341.0-4835.4, +19.6%), lfm2.5-350m 5851.3 ->
8098.2 (+38.4%), minicpm5-1b 2326.5 -> 3058.1 (+31.4%), llama-3.2-1b
1689.2 -> 2245.6 (+32.9%), qwen3.5-0.8b 2277.9 -> 2821.3 (+23.9%),
llama-3.2-3b 600.4 -> 836.7 (+39.4%), qwen3.5-4b 453.9 -> 603.8 (+33.0%);
every Z1 run over every base run. Decode inside the spread on six; on
smollm2-360m 144.6 (142.6-147.0) -> 138.5 (133.2-144.5), ranges overlapping,
and gcc's five rounds and Z4's eight read that file level. The two
compilers agree to within 3% of each other on every gain.

**evo1** (Ryzen AI Max+ 395, Strix Halo, Zen 5 with full-width zmm; Ubuntu,
gcc 13.3, 16 threads, `balance_performance`; kcheck 0 values differ), five
rounds, base against Z1:

| file | prefill base | prefill Z1 | | decode base -> Z1 |
|---|---|---|---|---|
| smollm2-360m | 3391.8 (3248.1-3396.2) | 4429.8 (4303.4-4465.9) | +30.6% | 194.2 -> 194.0 |
| lfm2.5-350m | 5589.4 (5010.1-5654.9) | 7466.0 (7290.6-7514.4) | +33.6% | 426.3 -> 430.8 |
| minicpm5-1b | 2341.6 (2301.8-2410.2) | 2979.8 (2815.6-3030.8) | +27.3% | 154.4 -> 155.8 |
| llama-3.2-1b | 1728.9 (1715.6-1732.5) | 2282.0 (2265.7-2296.1) | +32.0% | 112.3 -> 114.8 |
| qwen3.5-0.8b | 2254.2 (2102.8-2293.7) | 2723.4 (2635.9-2770.8) | +20.8% | 138.4 -> 139.0 |
| llama-3.2-3b | 595.0 (590.6-597.5) | 773.3 (770.0-777.9) | +30.0% | 39.2 -> 39.2 |
| qwen3.5-4b | 420.1 (399.1-429.6) | 573.4 (546.0-576.4) | +36.5% | 31.5 -> 31.5 |

and base, Z1, Z4 interleaved, five rounds: smollm2-360m 3423.6 / 4348.8 /
4448.8, minicpm5-1b 2380.5 / 2969.5 / 3212.9, qwen3.5-0.8b 2245.7 / 2682.3 /
2846.8, qwen3.5-4b 419.1 / 574.1 / 591.6 (Z4 over Z1 +2.3% to +8.2%; base
to Z4 +26.8% to +41.2%); decode level (193.5 / 192.5 / 196.9 on
smollm2-360m, 31.4 / 31.6 / 31.4 on qwen3.5-4b).

**LENNY** (Ryzen 7 PRO 8840HS, Zen 4, a zmm op in two halves; Windows 11 on
mains, power scheme Balanced as found, llvm-mingw clang 23.1.2 .exe files,
default threads; `kcheck.exe` 0 values differ, CPU under 6% before each
run; the model files there carry pre-retag headers, which differ only in
sampling defaults), five rounds, base against Z1:

| file | prefill base | prefill Z1 | | decode base -> Z1 |
|---|---|---|---|---|
| smollm2-360m | 1923.5 (1689.4-2104.7) | 2152.8 (2103.4-2180.9) | +11.9% | 112.1 -> 111.0 |
| lfm2.5-350m | 2635.5 (2591.6-3042.6) | 3032.8 (2951.5-3342.7) | +15.1% | 205.9 -> 205.0 |
| minicpm5-1b | 1002.4 (946.6-1106.4) | 1123.6 (1116.8-1174.1) | +12.1% | 82.5 -> 83.1 |
| llama-3.2-1b | 744.7 (709.2-759.2) | 817.4 (760.8-826.2) | +9.8% | 61.3 -> 60.7 |
| qwen3.5-0.8b | 1088.9 (958.7-1139.2) | 1199.1 (1136.9-1277.6) | +10.1% | 74.7 -> 74.4 |
| llama-3.2-3b | 275.1 (265.9-282.1) | 300.6 (296.7-305.6) | +9.3% | 22.5 -> 22.8 |
| qwen3.5-4b | 181.4 (179.7-183.7) | 216.8 (214.7-223.9) | +19.5% | 17.1 -> 17.1 |

and base, Z1, Z4 interleaved, five rounds: smollm2-360m 1972.5 / 2105.2 /
2245.8, minicpm5-1b 1038.7 / 1107.9 / 1113.3, qwen3.5-0.8b 1104.1 / 1217.8 /
1256.4, qwen3.5-4b 187.3 / 218.7 / 216.5 (Z4 over Z1 -1.0% to +6.7%, the
two small files up, the others inside the laptop's spread; base to Z4
+7.2% to +15.6%); decode level on all four.

Zen 4 gains about a third of what Zen 5 gains, above Z1's prediction of
0-10%: with the multiplies at the same rate, the halved broadcasts,
loads, converts and FMAs per row are what it buys. Both Zen generations
take the zmm panel; the path stays `avx512vnni`, chosen by CPUID as before,
so there is no new flag and nothing changes on a CPU without AVX-512 (Z2).
On an Intel part with AVX-512 VNNI (Ice Lake and later Xeons, Sapphire
Rapids) the zmm panel is unmeasured: it is the same instructions, and
whether 512-bit work lowers the clock there is the open question.

`make check` on the branch (models linked in): 0 failures, isacheck ok,
check-win built (2m33s).

# 2026-10-24 — AMX for q8_0's prompt panel, on Sapphire and Granite Rapids

Every file pinfer serves as a CPU sidecar for prompt-shaped work is q8_0:
qwen3-embedding-0.6b, qwen3-reranker-0.6b, k2-type-0.9b, d1-3b,
EmbeddingGemma 2's body and every image tower. Their decode is bandwidth
and does not change here; their prompt (prefill, encode) runs the q8_0
panel. The Xeons EC2 rents as c7i and c8i (Sapphire Rapids, Granite
Rapids) have AMX: eight tile registers of up to 16 rows of 64 bytes, and
TDPBSSD, which multiplies two tiles of signed bytes into a tile of exact
int32 sums.

Machines: EC2 c7i.xlarge (Xeon 8488C, two cores, four threads) for the
climb, c8i.xlarge (Xeon 6975P-C) to confirm; Ubuntu 24.04, built there
with its gcc 13.3. The desktop (Zen 5, no AMX) builds the new object and
checks that nothing else moves.

Leads, measured in libpktito and not here (its backend/avx2/CLIMB.md,
2026-10-24 entries): TDPBSSD takes 16 cycles at K = 16, 32 or 64 alike;
beside it zmm converts and FMAs dispatch to port 0 only (32 take 32
cycles), ymm ones still two a cycle; a TILESTORED of C is 17 cycles, 19
of its uops on port 5; its block loop, pipelined (block b multiplied
while b-1's C is stored and b-3's sums run their chains), ran 46 cycles
a block. Its weights carry one scale a row, so its chain is a convert and
an FMA a block. **pinfer's q8_0 carries a scale per 32 weights per row**,
and ref's chain is `acc = fma(d*xd, S, acc)`: a convert, a multiply and an
FMA, 48 zmm operations a block of 16 columns by 16 rows, all on port 0,
against libpktito's 32. That puts the floor near 50 cycles a block of
8,192 MACs, some 160 MAC a cycle. The zmm panel spends 8 VPDPBUSDs and 3
float operations a block per column per 16 rows.

The layout. A q8_0 row in the file is its fp16 scales and then its quants.
The zmm panel repacks sixteen rows a chunk as `[group of 4 k][16 rows][4
bytes]`, and that is AMX's B operand as it stands: a block of 32 inputs is
512 bytes, eight tile rows of 64. Only the +128 goes, which the VNNI panel
adds for VPDPBUSD's unsigned operand: TDPBSSD is signed by signed. A is
sixteen columns' 32 bytes of the block, `q_stride` apart in the quantised
activations as core lays them out, so the activations need no repack. C is
sixteen columns by the panel's sixteen rows.

Bits: C holds each block's exact integer sums, the zmm panel's `s` without
its `-128*sum(a)` seed (which only cancels its +128). Stored and read back
a column at a time, each goes into its column's chain by the zmm panel's
own `fma(d16*xd, cvt(S), acc)`, blocks ascending: ref's bits, whichever
path a chunk takes (kcheck).

Hypotheses, written before the edit:

| # | hypothesis |
|---|---|
| A1 | **An `amx` dot object.** gemm_i8.c compiled once more with `-mamx-tile -mamx-int8` beside the avx512vnni object's flags, taken where CPUID.(7,0):EDX bits 24 and 25, XCR0 bits 17 and 18 and, on Linux, `ARCH_REQ_XCOMP_PERM` all say yes. Its q8_0 prompt panels at T >= 16 run on the tiles, in libpktito's pipeline, with the panel's repack as it is minus the +128; every other type, decode and narrower chunks run the avx512vnni object's own code. Predict the q8_0 panel 2-2.5x the zmm panel's GMAC/s on one core (`tests/gemvbench`, T 128), prefill on qwen3-embedding-0.6b and qwen3-reranker-0.6b +30-60% at 512 tokens, an image tower's encode -25-40%, decode level |
| A2 | **The crossover.** Below some T the per-call setup, and a short group padded to sixteen columns, lose to the zmm panel. Sweep T on each shape for the kernel and the prompt length for the whole files; gate at the T measured, not with a flag |
| A3 | **The AMX panel's repack in zmm.** First reading of A1 on the c7i (gcc 13.3, one thread, `tests/gemvbench` over qwen3-embedding-0.6b's matrices at T 128, PN_I8_DOT alternated): avx512vnni 139.2 and 139.9 GMAC/s, amx 202.1 and 203.0, 1.45x, and `perf annotate` puts 36% of amx_q8's samples in its scalar repack (a four-byte store per group per row per block, a scalar fp16 widening per scale) and 23% of the zmm path's in pack_panel. A block of sixteen rows is eight dwords a row; loaded two rows to a zmm (8 inserts) and transposed (24 shuffles), it is the block's eight B rows in eight stores. The scales, sixteen blocks of sixteen rows at a time: a VCVTPH2PS a row and a 16x16 transpose. Predict amx +40-50% at T 128 on one thread, more at small T, where the repack weighs more. The same bytes land in the same places: the bits are untouched |
| A4 | **The next panel's rows prefetched while this panel's groups run.** A3 measured, the same sitting: amx 243.3 and 242.0 GMAC/s against the zmm path's 139.7 and 139.6 (+20% over A1, not +40-50%). `perf stat` puts the zmm run at 3.36 GHz and the amx run at 2.5 GHz (`cycles` over `task-clock`): the core clocks down under the tiles, so 242 GMAC/s is about 97 MAC a cycle, some 84 cycles a block of 8,192, and the steady tile loop's share (71% of the samples) about 60 against A1's floor near 50. The pack still holds 27% of the samples, and that is not its arithmetic: it is where each panel's sixteen rows first arrive from DRAM (the file is 637 MB, the L3 105 MB). PREFETCHT1 of the sixteen rows after the panel (17 KB at 1024 wide), spread over the panel's block steps (about one line a step at T 128), and past the piece's end too, since a thread's next piece starts there. Predict amx +20-30% at T 128 on one thread. Bits untouched |
| A5 | **The zmm panel given A4's prefetch, as a burst.** A measurement and not an edit to the tree, and this row is written after it: a copy of the tree on the c7i whose zmm q8_0 panel issues PREFETCHT1 over the next sixteen rows (17 KB, 272 lines) before running each panel, to price how much of the tiles' lead under sixteen columns is that prefetch. Rotated with the tree's avx512vnni and amx in one sitting, qwen3-embedding-0.6b's prefill on two threads, three rounds each: PP 8 113.2-113.9 tok/s against the zmm panel's 124.9-125.2 and amx's 178.4-179.0; PP 32 311.2-312.3 against 329.3-331.1 and 597.8-604.7; PP 128 532.8-534.5 against 542.1-544.6 and 1056.9-1062.2; PP 512 459.5-460.5 against 466.3-466.5 and 801.6-802.6. **Rejected**: the burst costs the zmm panel 2-10%, and the tiles' lead is not the prefetch alone. A burst holds the core while the fill buffers drain, where amx_panel's lines go out a few at a time between its tile steps; the zmm panel's pack is also scalar, where A3 made the tiles' one zmm. A spread prefetch and a zmm pack on the zmm panel are untried, and are a lead for every VNNI object, not for this one |
| A6 | **Tiles configured at each call and released at its end.** amx_config loads the shapes once per thread and nothing releases them, so every thread that has run a prompt panel holds 8 KB of tile data from then on: each context switch saves and restores it (XSAVES skips a component only in its initial state), and Sapphire Rapids's C6 wants it initial, which Linux's idle loop does with a TILERELEASE of its own. LDTILECFG at the top of amx_q8 and TILERELEASE before it returns, as oneDNN brackets each primitive, and no `_Thread_local`. Predict level within the spread on `tests/gemvbench` at T 2 and T 128 on one thread (a call is at least one sixteen-row panel, some 2,000 cycles of tile steps at T 2), and keep it unless it costs more than the spread |

Results, in the order measured.

**A1, A3, A4: the kernel.** `tests/gemvbench` over qwen3-embedding-0.6b's
int8 matrices at T 128, PN_I8_DOT alternated on one binary, the c7i's
first sitting, GMAC/s:

| | threads | avx512vnni | amx | |
|---|---|---|---|---|
| A1, the tiles, the repack scalar | 1 | 139.2, 139.9 | 202.1, 203.0 | 1.45x |
| A3, the repack in zmm | 1 | 139.7, 139.6 | 243.3, 242.0 | 1.74x |
| A4, the next panel prefetched | 1 | 139.9, 139.0 | 301.4, 300.8 | 2.16x |
| A4 | 2 | 267.6, 272.0 | 571.6, 574.6 | 2.12x |

A1's 2-2.5x for the panel holds once A3 and A4 are in; all three kept.
A3's +40-50% came in at +20%, because what was left of the repack's
samples was DRAM, which is what A4 went after, and A4's +20-30% came in at
+24%. At the tiles' clock (2.59 GHz, below) 302 GMAC/s is 117 MAC a cycle,
70 cycles a block of 8,192 with the pack, the scales and the panels' ends
in it, against the floor near 50.

**A2: the crossover.** The same bench after A4, the same sitting, two runs
each, GMAC/s:

| T | 1t avx512vnni | 1t amx | 2t avx512vnni | 2t amx |
|---|---|---|---|---|
| 2 | 10.16, 10.17 | 14.24, 14.25 | 19.35, 19.29 | 27.15, 27.39 |
| 4 | 19.49, 19.55 | 28.48, 28.53 | 37.10, 36.86 | 54.40, 53.07 |
| 8 | 35.43, 35.50 | 57.14, 56.92 | 66.98, 65.55 | 107.00, 105.91 |
| 16 | 58.40, 58.68 | 111.00, 112.14 | 112.18, 112.28 | 210.97, 212.78 |
| 32 | 89.04, 88.65 | 188.57, 186.91 | 170.33, 171.60 | 357.93, 359.36 |
| 64 | 119.29, 119.01 | 280.02, 279.95 | 232.04, 227.70 | 534.20, 532.69 |
| 128 | (A4's row) | | 267.62, 271.95 | 571.56, 574.56 |

No crossover above one column: at T 2, where fourteen of the group's
sixteen columns are padding, the tiles lead by 40% on one thread and on
two. So the gate is PN_AMX_T 2, a chunk of two columns or more. One column
never meets it in a prompt: a one-token prefill is decode's dot (PP 1 on
two threads: 22.5-22.8 tok/s against 22.6-22.8), the same code in both
objects, and a warm request's re-forwarded position stays on the zmm panel.
The c7i's last sitting ran the same sweep on the final tree within 3% of
these rows at every T.

The c8i, its own sitting, the same bench on the final tree:

| T | 1t avx512vnni | 1t amx | 2t avx512vnni | 2t amx |
|---|---|---|---|---|
| 2 | 9.01, 8.99 | 24.59, 24.81 | 17.43, 17.38 | 41.21, 41.59 |
| 4 | 17.40, 17.92 | 48.40, 48.62 | 33.27, 33.07 | 82.04, 82.22 |
| 8 | 33.57, 33.64 | 91.11, 92.23 | 63.25, 63.26 | 160.89, 136.14 |
| 16 | 56.78, 57.36 | 175.18, 174.85 | 107.91, 108.70 | 302.25, 305.12 |
| 32 | 88.27, 86.76 | 250.83, 251.99 | 166.27, 167.27 | 453.35, 456.40 |
| 64 | 114.79, 122.17 | 339.04, 339.22 | 232.19, 231.13 | 604.43, 607.66 |
| 128 | 149.15, 137.13 | 384.75, 391.76 | 270.61, 269.03 | 746.03, 740.78 |

2.3x to 3.1x at every T (amx's two runs at T 8 on two threads disagree,
161 and 136). At T 2 the zmm panel is no faster here than on the c7i (9.0
against 10.2 GMAC/s on one thread, at a higher clock) while the tiles'
panel, which prefetches, is 1.7x the c7i's: the zmm panel's small chunks
wait on its pack's reads from DRAM rather than on its arithmetic, as A3's
profile had it on the c7i.

**A6** is kept, within the spread on every row:

| | threads | before A6 | A6 |
|---|---|---|---|
| T 2 | 1 | 15.64-15.75 | 15.54-15.70 |
| T 128 | 1 | 377.2-380.6 | 376.0-378.9 |
| T 2, the matrices cut to an eighth (rowdiv 8) | 1 | 21.53-22.07 | 21.69-22.01 |
| T 16, rowdiv 8 | 1 | 159.1-167.1 | 160.3-167.5 |
| T 2 | 2 | 29.51-29.93 | 29.35-30.01 |
| T 128 | 2 | 731.6-740.8 | 725.9-741.4 |

GMAC/s, both PN_I8_DOT=amx, the tree before A6 and A6 rotated over four
rounds, on the c7i in a sitting where amx at T 128 ran 25% faster than in
the first (377 against 301 GMAC/s: compare rows within a sitting only). A
call an eighth as long, where a cost a call would weigh eight times as
much, shows none; A6's first run at rowdiv 8, 16.16 GMAC/s against
21.5-22.1 for every other, is left out of its row.

**The workloads.** `pinfer bench` on one binary built on the instance,
PN_I8_DOT=avx512vnni against amx, A B then B A on alternate rounds, three
rounds a row, each table one sitting: prefill tok/s at each prompt length
with `--draft 0` (EmbeddingGemma 2's line is its encode), an image's
tower encode in ms (a 1024x768 photo: 234 tokens on LFM2.5-VL), and a
decode check (64 tokens after a 16-token prompt, prompt lookup left on).
A decoder turned embedder or reranker runs bench's prefill exactly as an
embed or a rerank costs (core/cli.c, bench), and a decision is one
prefill of its prompt and a branch per question, so prefill at 16 to 512
tokens is what these files do. Ranges are low to high over the three
runs; the change is of the medians.

c7i.xlarge (Xeon 8488C):

| file | PP | measure | 2t avx512vnni | 2t amx | change | 1t avx512vnni | 1t amx | change |
|---|---|---|---|---|---|---|---|---|
| qwen3-embedding-0.6b | 2 | tok/s | 33.8-34.1 | 42.8-43.2 | +27.1% | 16.2-16.3 | 20.4-20.5 | +25.2% |
| qwen3-embedding-0.6b | 4 | tok/s | 64.7-65.3 | 84.9-85.3 | +30.6% | 31.3-31.4 | 40.2-40.8 | +28.7% |
| qwen3-embedding-0.6b | 8 | tok/s | 118.8-120.2 | 166.1-166.9 | +39.1% | 57.3-57.8 | 78.9-79.9 | +38.4% |
| qwen3-embedding-0.6b | 16 | tok/s | 198.2-200.4 | 323.6-326.6 | +63.8% | 95.9-96.5 | 152.2-154.1 | +59.1% |
| qwen3-embedding-0.6b | 32 | tok/s | 294.7-302.1 | 542.7-545.2 | +83.6% | 148.6-149.5 | 260.9-261.2 | +75.2% |
| qwen3-embedding-0.6b | 64 | tok/s | 404.8-406.7 | 784.6-786.6 | +94.0% | 205.6-206.2 | 372.6-383.8 | +85.7% |
| qwen3-embedding-0.6b | 128 | tok/s | 483.3-485.2 | 867.6-871.8 | +79.7% | 245.5-247.1 | 425.9-429.2 | +73.5% |
| qwen3-embedding-0.6b | 256 | tok/s | 458.4-461 | 779.5-791.3 | +70.7% | 237.1-238.2 | 397.6-400.6 | +67.6% |
| qwen3-embedding-0.6b | 512 | tok/s | 406.2-407.9 | 635.3-639.7 | +56.3% | 210.4-211.3 | 330.6-332.3 | +57.4% |
| qwen3-reranker-0.6b | 16 | tok/s | 198.8-199.9 | 325.9-328.2 | +63.4% | 94.5-95 | 143.8-144.8 | +52.8% |
| qwen3-reranker-0.6b | 64 | tok/s | 405.9-408.1 | 786-789.3 | +93.8% | 203-203.9 | 354.7-367.1 | +79.2% |
| qwen3-reranker-0.6b | 256 | tok/s | 459.9-461.1 | 785.3-790.5 | +71.3% | 237-237.5 | 392.7-398.5 | +67.6% |
| qwen3-reranker-0.6b | 512 | tok/s | 406.5-407.8 | 640.1-643.2 | +57.3% | 210.4-210.6 | 321.7-330.6 | +56.2% |
| embeddinggemma-2, encode | 16 | tok/s | 671.2-683.4 | 953.3-973 | +44.5% | 384.6-389 | 581.6-592.3 | +52.8% |
| embeddinggemma-2, encode | 64 | tok/s | 1086.1-1099.5 | 1576.4-1604.3 | +47.2% | 591.5-594.3 | 930.3-934.8 | +56.8% |
| embeddinggemma-2, encode | 256 | tok/s | 824.8-828.4 | 1020.6-1026.7 | +23.5% | 412.8-414.5 | 538-547.5 | +31.4% |
| embeddinggemma-2, encode | 512 | tok/s | 605.2-609 | 681.6-685.5 | +12.8% | 297.5-299.4 | 356.5-360.5 | +20.2% |
| k2-type-0.9b | 16 | tok/s | 109.2-110 | 213.7-214.4 | +95.3% | 52.8-53 | 92.1-92.6 | +74.3% |
| k2-type-0.9b | 64 | tok/s | 225.4-226.6 | 492.6-496.1 | +118.3% | 113.1-113.2 | 223.8-224.4 | +98.2% |
| k2-type-0.9b | 256 | tok/s | 251.9-253 | 461.6-463.2 | +83.4% | 128.3-128.7 | 234.5-235.1 | +82.9% |
| d1-3b | 16 | tok/s | 40.3-40.4 | 81.8-82.3 | +103.0% | 19.6-19.7 | 37.3-37.4 | +90.8% |
| d1-3b | 64 | tok/s | 86.9-87.4 | 208-208.6 | +138.6% | 43.3-43.4 | 96.1-96.4 | +121.7% |
| d1-3b | 256 | tok/s | 106.2-106.7 | 239.5-240 | +125.9% | 53.6-53.9 | 118.1-118.7 | +120.7% |
| lfm2.5-vl-450m, the tower | 16 | encode ms | 658.9-667.1 | 507.5-515.5 | -23.5% | 1294.1-1306.9 | 960.7-966.9 | -25.7% |
| qwen3.5-0.8b, the tower | 16 | encode ms | 677.5-684.4 | 509.8-512.7 | -24.5% | 1323.4-1331.4 | 970-974.7 | -26.9% |
| d1-3b, the tower | 16 | encode ms | 2812.3-2836.4 | 2042.8-2053.7 | -27.4% | 5498-5542.9 | 3977.6-4007 | -27.5% |
| qwen3-reranker-0.6b | 16 | decode tok/s | 22.2-22.4 | 22.1-22.4 | -0.4% | 11.3-11.4 | 11.3-11.3 | +0.0% |
| qwen3-reranker-0.6b | 16 | prose decode | 24.4-24.5 | 24.2-24.6 | -0.4% | 12.4-12.4 | 12.3-12.4 | -0.8% |
| qwen3-reranker-0.6b | 16 | lookup tok/s | 75.5-76.2 | 103-103.1 | +36.0% | 39.2-39.5 | 53.4-54 | +36.3% |
| k2-type-0.9b | 16 | decode tok/s | 14.3-14.4 | 14.4-14.5 | +0.0% | 7.2-7.3 | 7.3-7.3 | +0.0% |
| k2-type-0.9b | 16 | prose decode | 13.7-13.9 | 13.7-13.8 | +0.0% | 6.9-7 | 7-7 | +0.0% |
| k2-type-0.9b | 16 | lookup tok/s | 17.2-17.2 | 25.3-25.3 | +47.1% | 8.7-8.7 | 13-13 | +49.4% |

c8i.xlarge (Xeon 6975P-C):

| file | PP | measure | 2t avx512vnni | 2t amx | change | 1t avx512vnni | 1t amx | change |
|---|---|---|---|---|---|---|---|---|
| qwen3-embedding-0.6b | 2 | tok/s | 34.6-34.9 | 61.9-62.5 | +79.3% | 15.5-15.8 | 27.6-27.7 | +75.3% |
| qwen3-embedding-0.6b | 4 | tok/s | 66.4-66.7 | 120.6-122 | +81.4% | 31-31.2 | 54.1-54.5 | +74.7% |
| qwen3-embedding-0.6b | 8 | tok/s | 119.1-120.4 | 231.2-235.2 | +96.6% | 57.3-58 | 106-106.5 | +83.9% |
| qwen3-embedding-0.6b | 16 | tok/s | 203.5-206.6 | 443.1-446.8 | +116.3% | 99.2-99.9 | 202.5-203.3 | +104.5% |
| qwen3-embedding-0.6b | 32 | tok/s | 312.2-320.8 | 672.8-676.4 | +111.1% | 154-155.2 | 314.7-317.9 | +104.9% |
| qwen3-embedding-0.6b | 64 | tok/s | 421.7-437.2 | 899.7-920.9 | +115.9% | 210.5-213.9 | 438.8-441.5 | +106.8% |
| qwen3-embedding-0.6b | 128 | tok/s | 506.3-522.9 | 1042.1-1044.3 | +99.8% | 253.7-261 | 513.2-514.5 | +100.7% |
| qwen3-embedding-0.6b | 256 | tok/s | 484.3-499.6 | 951.8-955.5 | +95.0% | 245.1-246.5 | 486.1-490.1 | +99.2% |
| qwen3-embedding-0.6b | 512 | tok/s | 431-446.6 | 780.6-782.5 | +79.4% | 221.5-222.5 | 403.5-407.5 | +83.3% |
| qwen3-reranker-0.6b | 16 | tok/s | 202.1-202.7 | 446.3-452.4 | +122.4% | 97.7-99.1 | 202.1-203.2 | +105.6% |
| qwen3-reranker-0.6b | 64 | tok/s | 420.4-434.5 | 919.1-925.5 | +115.6% | 209.5-213.2 | 439.7-443.5 | +107.4% |
| qwen3-reranker-0.6b | 256 | tok/s | 482.8-499.4 | 955.1-961.3 | +98.0% | 245.9-247.5 | 484-493 | +98.9% |
| qwen3-reranker-0.6b | 512 | tok/s | 434-447.4 | 781.4-783.1 | +79.3% | 221.5-223.2 | 401-405 | +82.1% |
| embeddinggemma-2, encode | 16 | tok/s | 732.8-757.1 | 1294.6-1317.4 | +76.3% | 415.8-422.3 | 855.1-888.2 | +107.2% |
| embeddinggemma-2, encode | 64 | tok/s | 1149.3-1163.2 | 1829.3-1863.8 | +59.1% | 630.7-646.7 | 1100.6-1115 | +74.6% |
| embeddinggemma-2, encode | 256 | tok/s | 873.9-877.5 | 1197.5-1200.8 | +37.1% | 458-459.9 | 652.3-653.6 | +42.2% |
| embeddinggemma-2, encode | 512 | tok/s | 643.5-648.1 | 793.5-802.1 | +23.5% | 336.5-339.1 | 423.7-428.3 | +26.1% |
| k2-type-0.9b | 16 | tok/s | 110.2-111 | 281.8-286.9 | +158.0% | 53.7-54.3 | 123.7-124.4 | +128.8% |
| k2-type-0.9b | 64 | tok/s | 229.5-231.8 | 570.5-571.9 | +148.5% | 113.9-115.3 | 264.1-268.8 | +132.6% |
| k2-type-0.9b | 256 | tok/s | 259.3-261.1 | 557-558.3 | +113.6% | 131.8-133.6 | 281.5-282.2 | +113.6% |
| d1-3b | 16 | tok/s | 40.6-41.3 | 105.5-105.7 | +158.4% | 19.9-19.9 | 45.9-46.1 | +131.2% |
| d1-3b | 64 | tok/s | 86.5-89.7 | 232.2-234.1 | +167.7% | 42.8-42.9 | 108.7-110.3 | +155.6% |
| d1-3b | 256 | tok/s | 107.3-108.7 | 277.6-280.1 | +160.0% | 54-54.2 | 137.9-139.7 | +156.4% |
| lfm2.5-vl-450m, the tower | 16 | encode ms | 575.5-586.1 | 406.6-411.5 | -29.3% | 1109.2-1149.4 | 762.8-769.6 | -32.1% |
| qwen3.5-0.8b, the tower | 16 | encode ms | 592.3-594.7 | 410.1-413.6 | -30.9% | 1111.2-1150.2 | 761.6-770.9 | -31.1% |
| d1-3b, the tower | 16 | encode ms | 2540.5-2547.7 | 1644.9-1646.4 | -35.3% | 4987.7-4992.1 | 3133.5-3174.6 | -37.2% |
| qwen3-reranker-0.6b | 16 | decode tok/s | 25.6-26.2 | 26.3-26.4 | +0.8% | 13.5-13.5 | 13.4-13.6 | +0.7% |
| qwen3-reranker-0.6b | 16 | prose decode | 28.6-28.7 | 28.8-29 | +0.7% | 14.9-15 | 15-15 | +0.0% |
| qwen3-reranker-0.6b | 16 | lookup tok/s | 77.1-77.2 | 141.8-141.9 | +83.7% | 39.9-40 | 77.1-77.5 | +93.0% |
| k2-type-0.9b | 16 | decode tok/s | 17.4-17.4 | 17.4-17.6 | +0.0% | 9-9.1 | 8.8-9 | +0.0% |
| k2-type-0.9b | 16 | prose decode | 16.5-16.7 | 16.6-16.8 | +0.0% | 8.6-8.7 | 8.6-8.7 | +0.0% |
| k2-type-0.9b | 16 | lookup tok/s | 15.9-16 | 36.3-36.6 | +129.6% | 8.1-8.1 | 19-19.3 | +137.0% |

What the rows say:

- Every q8_0 prompt runs faster on the tiles, at every length measured,
  on one thread and two, on both machines.
- The most where the matmuls are the most of the work: d1-3b (+91-139% on
  the c7i, +131-168% on the c8i) and k2-type-0.9b (+74-118%,
  +114-158%). The two 0.6B files gain the most at 64 tokens on the c7i
  (+79-94%) and from 16 to 64 on the c8i (+105-122%), and give some back
  by 512 (+56-57%, +79-83%), where the attention, which this change leaves
  as it was, has grown. EmbeddingGemma 2 gains least at length (+13-20%,
  +24-26% at 512): its encoder reads the input both ways, so attention is
  more of its work there.
- A1 predicted +30-60% at 512 tokens for embed and rerank: +56-57% on the
  c7i, +79-83% on the c8i. It predicted a tower's encode -25-40%: -23.5% to
  -27.5% on the c7i, at the bottom, two of the six just short of it, and
  -29% to -37% on the c8i. The towers' int8 matmuls halve; their
  attention, norms and patch embedding do not move.
- Decode is level on both files and machines. Prompt lookup is not: its
  verify pass runs the drafted tokens through the panel at T > 1, so it
  gains +36% on qwen3-reranker-0.6b and +47-49% on k2-type-0.9b on the
  c7i, +84-93% and +130-137% on the c8i.
- Whole requests, `pinfer decide` over the golden request bodies (below):
  k2-type's 120 in 94.6 s on avx512vnni and 49.9 s on amx on the c7i
  (1.90x), 91.1 s and 41.2 s on the c8i (2.21x); d1-3b's 115 in 214.3 s and
  102.8 s (2.08x), 208.7 s and 90.7 s (2.30x).

**The bits, end to end.** On each machine, one binary, PN_I8_DOT=avx512vnni
and amx over the same inputs, the outputs compared byte for byte:
`pinfer embed` on qwen3-embedding-0.6b and embeddinggemma-2 and `pinfer
rerank` on qwen3-reranker-0.6b, each over inputs of 1 to 640 words (a
few tokens to several chunks), `pinfer decide` on k2-type-0.9b and d1-3b
over the golden request bodies of tests/decide/golden-k2type.jsonl and
golden.jsonl (235 requests, the two whose pictures are stand-ins left
out), and a greedy 32-token turn on lfm2.5-vl-450m and qwen3.5-0.8b with
the photo. All the same, and the same between the c7i and the c8i, once
decide's `latency_ms` fields, its one timing, are taken out. kcheck: ref's bits with amx chosen on both
(324 cases by 5 shapes), and it catches a +1e-3 planted in the tiles'
output.

**The clock.** `perf stat` cycles over task-clock around the same bench, a
sitting each, with the run's GMAC/s beside it to show the path it took:

| | T | threads | avx512vnni | amx |
|---|---|---|---|---|
| c7i | 128 | 1 | 3.36, 3.40 GHz (139.7, 140.0 GMAC/s) | 2.59, 2.59 GHz (304.0, 301.7) |
| c7i | 128 | 2 | 3.34, 3.33 (271.6, 272.1) | 2.54, 2.55 (568.7, 539.2) |
| c7i | 16 | 1 | 3.39, 3.39 (58.7, 58.9) | 2.83, 2.83 (112.1, 112.5) |
| c8i | 128 | 1 | 3.70, 3.73 (148.3, 149.3) | 3.01, 3.01 (393.9, 381.9) |
| c8i | 128 | 2 | 3.71, 3.72 (275.4, 267.9) | 2.95, 2.95 (729.6, 733.0) |
| c8i | 16 | 1 | 3.71, 3.73 (56.7, 56.7) | 3.49, 3.50 (172.5, 174.9) |

A core runs the tiles 17-24% slower on the c7i and 6-21% on the c8i than
it runs the zmm panel, and still does 2.0-2.2x and 2.6-2.7x the work at
T 128. The slower clock is the core's, and an SMT sibling on it shares it
while a prompt runs: worth knowing for a sidecar beside other work, not a
reason to leave the tiles off. (A first try at this table ran perf under sudo,
whose reset environment dropped PN_I8_DOT, and put both columns at the
tiles' clock.)

**Between sittings.** On the same c7i the zmm panel's PP 512 on two
threads was 406 tok/s in the first sitting and in the suite's, 466 in the
sitting of A5, and amx's 633-640 and 802; A6's sitting ran the kernel 25%
above the first. Comparing within a sitting, interleaved, is what keeps
these rows honest; a figure carried from one sitting to another is not.

**Windows.** EC2 c7i.xlarge (Xeon 8488C, two cores), Windows Server 2025
(10.0.26100), fresh and run from user data, the two .exe files `make
check-win` built on the desktop with llvm-mingw's clang. kcheck.exe: "amx
chosen; this CPU runs maddubs amx avx512vnni avxvnni", 324 cases by 5
shapes, 0 values differ. pinfer.exe takes amx by itself (bench's backend
line). Windows hands a thread the tiles on its first use with nothing
asked, as libpktito found on Server 2022 and 2025. On the one .exe, under
PN_I8_DOT=avx512vnni and amx: `pinfer embed` on qwen3-embedding-0.6b over
the same 12 inputs, `pinfer decide` on k2-type-0.9b over its 120 golden
request bodies (`latency_ms` taken out) and the greedy turn on
lfm2.5-vl-450m with the photo come out byte for byte the same, and every
run exited 0. The turn's text is Linux's to the byte; the embeddings and
the decisions differ from Linux's under both dots alike, which is the x64
.exe's C runtime `expf` (README, the Windows build), not the tiles.

`pinfer bench`, two threads, three rounds, A B then B A:

| | avx512vnni | amx | change |
|---|---|---|---|
| qwen3-embedding-0.6b, PP 16 | 159.9-166.2 tok/s | 281.3-296.4 | +78.3% |
| PP 128 | 435.8-455.9 | 711.1-745.4 | +65.6% |
| PP 512 | 370.0-383.9 | 513.9-552.8 | +45.0% |
| lfm2.5-vl-450m, the tower's encode | 716.2-731.6 ms | 522.7-745.6 | -24.0% |

One amx encode, 745.6 ms, ran slower than any avx512vnni one; the other two
took 522.7 and 548.9. `pinfer decide` over the 120 requests: 116.4 s on
avx512vnni, 60.6 s on amx (1.92x). Another instance and another sitting
from the Linux c7i's, so the two compare in kind and not in number.

Leads, none of them built:

- The tile loop at 70 cycles a block on the c7i (64 on the c8i) against
  the floor near 50 that port 0's 48 float operations set.
- The zmm and ymm panels' scalar repack, which waits on DRAM at small T
  (the c8i's T 2 row above; A3's samples): A3's zmm transpose with the
  +128 put back, and amx_panel's prefetch spread between the steps where
  A5's burst lost, for every VNNI object. The desktop's 9950X and Strix
  Halo run that panel and no tiles.
- The other types on the tiles. TDPBSSD takes q4_0's and q4_1's nibbles
  unpacked to bytes; q6_k's scale every 16 inputs would drain C twice as
  often as q8_0's every 32. The q6_k bodies of LFM2.5-VL and Qwen3.5 run
  their prompt on the zmm panel today.
- The towers' attention, which this leaves as it was: AMX-BF16 is on both
  machines, and bf16 changes the arithmetic, so it would need its own
  quality gate.

# 2026-10-24 — AMX for q4_0, q4_k and q6_k's prompt panels

31 of the library's 38 chat files are q4_k (18), q6_k (9) or q4_0 (4),
and most of the rest of their bytes are q6_k bodies and heads; their
prompt (a long system prompt, retrieved context, a tool schema, prompt
lookup's verify pass) runs the zmm panel on a Xeon. The q8_0 tiles above
are the model: the same pipeline, the same B layout, the same gate. What
is new is that a tile loads bytes from memory, so a panel's 4- or 6-bit
weights have to be unpacked to signed bytes in scratch before TILELOADD;
each unpacked panel then serves every sixteen-column group of the chunk,
so the unpack is amortised at a long prompt and not at a short one.

Machines as above: EC2 c7i.xlarge (Xeon 8488C) to climb, c8i.xlarge (Xeon
6975P-C) to confirm, Ubuntu 24.04 and its gcc 13.3, one binary built there,
PN_I8_DOT alternated in one sitting.

The order to keep is the zmm panel's, because tests/kcheck holds every dot
path to the plain object's bits (check_dots, which fails on a difference):

- q4_k: `acc = fma((d*sc)*xd, S, acc); acc = fma(-(dmin*m), xs, acc)`, S
  over nibbles 0..15. ref's form.
- q4_0: `acc = fma(d*xd, S, acc); acc = fma(-8d, xs, acc)`, S over nibbles
  0..15: panel_gemm_z's form, which is **not** ref's (ref takes the -8 into
  S, `fma(d*xd, sum((q-8)*a), acc)`; O2 above, not merged: this backend is
  exempt from ref's order, exact_exempt). The tiles take the panel's.
- q6_k: `p = (d*sc_a)*S_a; p = fma(d*sc_b, S_b, p); acc = fma(p, xd, acc)`,
  ref's form, S over q-32. TDPBSSD is signed by signed, so q-32 goes into
  B as it is and S_a and S_b come out of the tiles with no -32*sum(a) seed.

Counted at sixteen columns by sixteen rows by 32 inputs, the chains' zmm
operations a block, all on port 0 beside the tiles (A1's lead): q8_0 48
(a convert, a multiply, an FMA a column), q4_0 and q4_k 64 (and the min's
FMA), q6_k 80 (two converts, a multiply, two FMAs). q8_0's loop runs 70
cycles a block against its 48.

Hypotheses, written before the edit:

| # | hypothesis |
|---|---|
| B1 | **q4_0, q4_k and q6_k on the tiles.** amx_q8 becomes amx_gemm, one pipeline whose chain is the type's (above), at T >= 2 like q8_0. The unpack transposes packed bytes and then unmasks: sixteen rows' 32-byte runs go through amx_pack's transpose as they lie in the file, and each B row out of it is one AND (and a shift) away from two B rows, because a q4_k run is two sub-blocks (low nibbles 2j, high 2j+1) and a q4_0 pair of blocks is two blocks' dwords (low nibbles k, high k+16); q6_k is three transposes a half (ql's two runs and qh) and llama.cpp's four runs on dword g of sixteen rows at once, minus 32. So the transposes move half the bytes the unpacked rows would for q4 and three quarters for q6_k. q4_0's scales are q8_0's fp16 run (amx_tr16) and -8 times it; q4_k's and q6_k's are gathered a lane a row (four VPGATHERDDs a super-block), so nothing of theirs is transposed. q6_k's two sums a block are two K = 16 products (A at the block and sixteen bytes on, B its first and last four rows), its C tiles double-buffered (all eight tiles). Predict, against the zmm panel on one c7i thread at T 128 (`tests/gemvbench`, one type at a time): q4_0 and q4_k 1.6-2.0x, q6_k 1.3-1.7x; prefill +40-90% at PP 64-512 on two threads, less at 2048 where attention has grown; decode and every bit level |
| B2 | **The crossover, per type.** The unpack is paid once a panel and the zmm panel pays its own (pack_panel, scalar), so expect the tiles ahead at T 2 for q4_0 and q4_k as for q8_0; q6_k's unpack is the heaviest (about one group's chains a block), so its crossover may sit above 2. Sweep T 2-128 on each type's matrices and prompts 2-2048; gate each type at the T measured (PN_AMX_T for q8_0 stays 2) |
| B3 | **q6_k's half-blocks as one K = 32 product into zero-padded B.** The other layout: one A load a block, B twice as long (each half's rows with the other half's four rows zero), two products into two C tiles. Predict no better than B1's two K = 16 products: the B bytes double (2 bytes a weight, out of L1 at 1536 inputs and up) to save one A load of 256 bytes a block |
| B4 | **One pipeline a panel, not a group.** B1's profile on the c7i (q6_k, qwen3.5-0.8b's matrices, T 128, one thread): 65% of amx_gemm's samples in the steady loop, 18% in its fill (the first four blocks' products and stores before the first chains run) and 9% in its drain (the last three blocks' chains, where gcc spills), and 7% in the unpack. The pipeline fills and drains once for each group of sixteen columns, eight times a panel at T 128. Run the panel's groups through one pipeline instead: step i is group i / nb's block i % nb, the products of the next group's first blocks issued while the chains of this group's last ones run, the sixteen accumulators written out and zeroed after a group's last block. The column scales (and sums) are already laid out [group][block][column], so they index by i; nothing changes in what is added in what order, so the bits hold. Predict q6_k +15-25% at T 128 and less at T 32, nothing at T 16 and under (one group); q8_0, q4_0 and q4_k the same in kind |
| B4b | **B4's bookkeeping by bumped pointers.** B4 as first written (measured below) loses 1.8% on q8_0 at T 128 and 1.1% on q6_k at T 16, and gcc 13's steady loop reloads its group counters from the stack every step (some ten `(%rsp)` loads and stores a pair of steps): a step's A and B addresses rebuilt from the group and block numbers, and its scales from the block number. Carry instead the pointers themselves (A, B, the scales, the column scales and sums), bumped a block a step and rewound at a group's end by a down-counter, so a step costs a few adds and one fused decrement-and-branch on each side. Predict q8_0 back to level with B1 at T 128 and T 16, and q4_0, q4_k and q6_k keeping B4's +5-7% |
| B5 | **The zmm panel's own unpack on the tiles, the ablation of B1's.** pack_panel (pack_row_q40, pack_row_q4k and pack_row_q6k, a row at a time, q4_k's header through the scalar pn_q4k_scale_min) writes the same B layout (pack_blk's slots are PN_AMX_B's) and the same scales and mins, so the tiles can take its panel as it is, q6_k's -32 added over the packed panel after. Reusing it would drop amx_pack_q40, amx_pack_q4k and amx_pack_q6k. Predict it slower everywhere, and most at small T, where the unpack is most of a panel's time: at T 2 the zmm panel, which pays this unpack, runs q4_k at 5.65 GMAC/s against the tiles' 22 (B2). The bits hold either way |
| B6 | **One dispatch to the tiles, at the top of the gemm.** The c8i's workloads (below) decode every q4_k and q6_k file 6-15% slower under amx than under avx512vnni, on the same binary, while the c7i's are level and main's amx object is level on the c8i too. The cause is the q6_k branch's own call to the tiles: a copy whose gates never take the tiles decodes as slowly (so nothing the tiles do is it), and the same copy without that call in the q6_k branch decodes level; the q6_k decode loop that gcc 13 lays out beside it has the same 86 instructions in another order, and takes 2.5x the dTLB misses (perf). Take the tiles once, before the q6_k branch and before decode, for every type (amx_takes is false at T 1), so the q6_k branch and the decode dots are main's code again. Predict decode level with avx512vnni on the c8i, and no change to the tiles' prefill on either machine |

Results, in the order measured. The c7i of this sitting clocks higher than
the one above: 3.76-3.78 GHz on the zmm panel and 3.49-3.57 GHz under the
tiles (`perf stat` cycles over task-clock, one thread, q4_k and q6_k at
T 128 and q6_k at T 2), against 3.36 and 2.59 there; its rows compare with
each other and not with those.

**B1: the kernel.** `tests/gemvbench` one type at a time (its new `type`
argument), PN_I8_DOT alternated on one binary, A B then B A, one thread,
T 128, GMAC/s:

| type, over the matrices of | avx512vnni | amx | |
|---|---|---|---|
| q4_0, lfm2.5-1.2b | 147.2, 147.0 | 341.4, 333.2 | 2.29x |
| q4_k, llama-3.2-3b (rowdiv 2) | 127.0, 126.9 | 344.9, 346.6 | 2.72x |
| q6_k, qwen3.5-0.8b | 156.7, 156.8 | 243.6, 244.8 | 1.56x |
| q8_0, qwen3-embedding-0.6b, for scale | 152.9, 152.6 | 362.9, 372.5 | 2.41x |

kcheck on the instance: amx chosen, 324 cases by 5 shapes, 0 values
differ, and the exempt counts (chunk/ref 31968, chunk/col 35121, ...) the
desktop's to the value. A 1e-3 planted in the q4 chain fails 48 q4_0 and 48
q4_k cases and nothing else; one planted in the q6_k chain, 48 q6_k cases.

The q4 prediction (1.6-2.0x) came in above, 2.3-2.7x, and q6_k's (1.3-1.7x)
in, 1.56x. q4_k is the zmm panel's slowest type (127 against 147-157:
pack_row_q4k decodes each sub-block's 6-bit scale and min with the scalar
pn_q4k_scale_min) and the tiles' fastest after q8_0. At 3.49 GHz the q6_k
panel's 244 GMAC/s is 117 cycles a block of 8,192 against the 80 its chains
take on port 0, q4_k's 346 is 83 against 64, q8_0's 368 is 78 against 48:
not port-bound. A profile of the q6_k run (perf, amx_gemm's samples by
address): 65% the steady loop, 18% the pipeline's fill, 9% its drain, 7% the
unpack (B4, below).

**B2: the crossover.** The same bench from T 2 to 64, two rounds each,
GMAC/s:

| T | q4_0 1t vnni | amx | q4_k 1t vnni | amx | q6_k 1t vnni | amx | q4_0 2t vnni | amx | q4_k 2t vnni | amx | q6_k 2t vnni | amx |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 10.16, 10.17 | 21.88, 21.96 | 5.65, 5.65 | 22.06, 22.12 | 12.62, 12.65 | 14.61, 14.61 | 19.93, 19.94 | 42.32, 42.55 | 11.20, 11.22 | 39.11, 43.23 | 21.45, 24.42 | 27.89, 27.94 |
| 4 | 19.08, 19.09 | 43.37, 43.62 | 11.29, 11.30 | 44.10, 44.23 | 24.26, 24.28 | 29.12, 29.28 | 36.46, 37.46 | 79.12, 84.39 | 22.34, 22.36 | 84.19, 84.89 | 47.14, 47.31 | 55.47, 55.88 |
| 8 | 34.30, 34.34 | 86.80, 86.89 | 21.34, 21.35 | 87.91, 88.33 | 43.09, 43.21 | 58.00, 58.20 | 67.78, 67.82 | 167.69, 167.89 | 42.24, 42.27 | 169.59, 169.63 | 84.24, 84.25 | 109.70, 111.06 |
| 16 | 58.23, 58.34 | 172.31, 172.68 | 38.44, 38.45 | 174.49, 174.99 | 70.21, 70.31 | 114.25, 114.45 | 113.21, 115.62 | 307.77, 335.43 | 75.03, 76.21 | 301.08, 302.39 | 136.78, 137.85 | 219.38, 221.25 |
| 32 | 89.30, 89.47 | 270.08, 271.33 | 64.09, 64.12 | 275.39, 276.64 | 103.84, 103.95 | 189.12, 190.34 | 177.19, 177.37 | 464.15, 520.35 | 127.09, 127.32 | 528.48, 531.32 | 201.36, 205.29 | 359.43, 361.18 |
| 64 | 122.03, 122.06 | 324.53, 327.35 | 96.12, 96.17 | 329.23, 331.26 | 135.99, 136.09 | 241.41, 242.51 | 241.54, 242.22 | 589.11, 635.44 | 190.73, 190.92 | 634.53, 640.65 | 268.79, 269.08 | 452.98, 472.41 |

No crossover above two columns for any type, on one thread or two: at T 2
the tiles lead q4_0 2.1x, q4_k 3.5-3.9x and q6_k 1.14-1.30x. So the three
types take the tiles from PN_AMX_T, as q8_0 does, and PN_AMX_T4 and
PN_AMX_T6 exist only to measure with. q6_k's lead is thin at two to four
columns, where fourteen or twelve of the group's sixteen chains are
padding and its unpack is the heaviest.

**B3: rejected.** The zero-padded K = 32 layout as a copy of the tree on the
instance (pq twice as long, the panel scratch doubled; kcheck 0
differences), rotated with B1 in one sitting, q6_k, one thread, GMAC/s:

| T | B1, two K = 16 products | B3, one A, zero-padded B |
|---|---|---|
| 128 | 243.2-245.1 | 227.1-228.6 (-7%) |
| 32 | 191.3-191.7 | 162.0-162.9 (-15%) |
| 2 | 14.5-14.7 | 12.9-12.9 (-12%) |

**B4: kept.** Rotated with B1, three rounds, one thread, GMAC/s, two
sittings (the second rows of q8_0 and q6_k from the second):

| type | T | B1 | B4 | |
|---|---|---|---|---|
| q6_k | 128 | 235.5-244.9; 243.7-244.2 | 261.2-262.6; 261.7-262.6 | +7.3% |
| q6_k | 32 | 190.1-191.6 | 192.0-192.3 | +0.5% |
| q6_k | 16 | 114.1-114.3; 114.1-114.3 | 112.9-113.1; 112.4-113.0 | -1.2% |
| q4_k | 128 | 345.6-346.9; 345.9-350.3 | 360.1-367.9; 360.2-364.8 | +4.6-5.2% |
| q4_k | 32 | 274.7-275.9 | 273.7-277.3 | level |
| q4_0 | 128 | 339.6-342.1 | 343.6-359.3 | +5.0% |
| q4_0 | 32 | 268.1-269.4 | 268.3-272.5 | level |
| q8_0 | 128 | 367.5-372.3; 367.5-371.0 | 362.2-369.5; 362.2-365.2 | -1.6% |
| q8_0 | 32 | 215.6-217.9 | 215.9-217.4 | level |
| q8_0 | 16 | 121.1-121.9 | 122.2-122.6 | +0.6% |

Less than predicted for q6_k (+7% for +15-25%): what the profile put in the
fill and drain was mostly not theirs to give back. The prompt it is for,
`pinfer bench` PP 512 on two threads, B1 and B4 rotated, three rounds,
tok/s: qwen3.5-0.8b 541.0-542.4 against 562.9-568.0 (+4.6%), llama-3.2-3b
188.8-192.6 against 197.1-198.7 (+3.3%), lfm2.5-1.2b 550.7-552.7 against
567.6-568.9 (+2.9%), and q8_0's qwen3-embedding-0.6b 807.1-813.1 against
811.9-822.3 (+0.6%, the ranges overlapping): the kernel's -1.6% on q8_0
does not reach its prefill. Kept for the q4 and q6_k files' +3-5%; q6_k's
-1.2% at one group is the price, on chunks of sixteen columns and fewer.

**B4b: rejected.** Bumped pointers and down-counters for B4's bookkeeping,
rotated with B1 and B4 in one sitting, one thread, GMAC/s: q8_0 T 128
350.7-353.2 (B1 367.5-371.0, B4 362.2-365.2), q6_k T 128 252.3-252.7
(243.7-244.2, 261.7-262.6), q4_k T 128 321.7-326.0 (345.9-350.3,
360.2-364.8), q6_k T 16 111.5-112.3, q8_0 T 16 121.6-122.2. Worse than B4
on every row: more pointers live across the loop than gcc 13 has
registers for.

**A probe at two and four columns.** There the one group's chains are
fourteen or twelve of padding, run in full. A copy of B4 whose chains and
outputs stop at the group's fourth column (right only for T <= 4: a timing,
not a kernel) bounds what trimming them could give. Rotated with B4, three
rounds, one thread, GMAC/s:

| type | T | avx512vnni | B4 | chains for four columns |
|---|---|---|---|---|
| q6_k | 2 | 12.59-12.63 | 14.33-14.51 | 16.61-16.65 (+15%) |
| q6_k | 4 | 24.19-24.21 | 28.87-29.01 | 32.99-33.07 (+14%) |
| q4_k | 2 | | 22.10-22.20 | 24.78-24.87 (+12%) |
| q4_k | 4 | | 44.10-44.12 | 48.17-49.43 (+11%) |
| q8_0 | 2 | 10.44-10.45 | 15.47-15.61 | 16.19-16.22 (+4%) |
| q8_0 | 4 | 20.16-20.20 | 30.97-31.17 | 32.19-32.37 (+4%) |

Not built (leads, below).

**B2 on the c8i**, the kernel as shipped (B4), the same sweep to T 128, two
rounds each, GMAC/s and the ratio of the medians:

| T | q4_0 1t vnni | amx | | q4_k 1t vnni | amx | | q6_k 1t vnni | amx | | q8_0 1t vnni | amx | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 10.14, 10.19 | 21.48, 22.16 | 2.15x | 5.65, 5.70 | 22.27, 22.43 | 3.94x | 12.53, 12.60 | 15.02, 15.04 | 1.20x | 9.40, 9.44 | 22.40, 22.59 | 2.39x |
| 4 | 20.28, 20.30 | 42.71, 42.93 | 2.11x | 11.44, 11.47 | 44.02, 44.39 | 3.86x | 23.54, 23.60 | 30.00, 30.24 | 1.28x | 17.72, 17.95 | 44.04, 44.98 | 2.50x |
| 8 | 36.01, 36.05 | 84.31, 84.73 | 2.35x | 21.51, 21.52 | 84.30, 86.89 | 3.98x | 41.00, 41.21 | 59.84, 59.97 | 1.46x | 34.10, 34.81 | 85.53, 85.64 | 2.48x |
| 16 | 59.35, 59.67 | 164.98, 167.05 | 2.79x | 38.27, 38.41 | 164.03, 167.79 | 4.33x | 65.84, 65.88 | 117.64, 118.49 | 1.79x | 57.81, 58.52 | 164.70, 167.33 | 2.85x |
| 32 | 88.12, 88.41 | 230.86, 237.12 | 2.65x | 64.19, 65.13 | 236.12, 237.59 | 3.66x | 95.21, 95.81 | 170.20, 170.69 | 1.78x | 88.34, 92.46 | 236.74, 243.41 | 2.66x |
| 64 | 115.96, 123.67 | 283.82, 288.93 | 2.39x | 93.14, 98.13 | 279.43, 291.48 | 2.98x | 122.69, 123.17 | 218.38, 223.82 | 1.80x | 124.53, 127.61 | 320.86, 329.88 | 2.58x |
| 128 | 137.26, 149.13 | 300.03, 309.63 | 2.13x | 122.17, 129.90 | 313.09, 316.88 | 2.50x | 140.84, 144.57 | 247.38, 250.10 | 1.74x | 137.85, 148.01 | 379.70, 382.11 | 2.66x |

| T | q4_0 2t vnni | amx | | q4_k 2t vnni | amx | | q6_k 2t vnni | amx | | q8_0 2t vnni | amx | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 19.80, 19.80 | 42.04, 42.55 | 2.14x | 10.89, 10.93 | 41.45, 42.10 | 3.83x | 23.49, 23.54 | 28.20, 28.37 | 1.20x | 17.75, 17.88 | 38.39, 38.99 | 2.17x |
| 4 | 38.76, 39.02 | 84.42, 85.36 | 2.18x | 21.65, 21.73 | 82.82, 82.89 | 3.82x | 44.21, 44.25 | 55.98, 56.62 | 1.27x | 33.91, 34.04 | 74.57, 76.43 | 2.22x |
| 8 | 69.59, 69.69 | 165.57, 168.82 | 2.40x | 40.38, 40.75 | 146.84, 163.18 | 3.82x | 77.44, 77.53 | 113.52, 113.74 | 1.47x | 64.28, 64.46 | 148.26, 152.12 | 2.33x |
| 16 | 115.97, 116.56 | 320.03, 320.52 | 2.75x | 73.03, 73.24 | 318.86, 322.62 | 4.39x | 122.49, 124.72 | 220.93, 222.86 | 1.80x | 110.08, 110.46 | 293.64, 296.12 | 2.67x |
| 32 | 174.29, 175.26 | 443.11, 448.86 | 2.55x | 119.01, 120.86 | 445.26, 447.17 | 3.72x | 183.57, 184.49 | 322.09, 323.24 | 1.75x | 166.75, 167.05 | 432.85, 438.95 | 2.61x |
| 64 | 228.29, 230.35 | 545.13, 552.56 | 2.39x | 182.40, 182.68 | 550.24, 557.29 | 3.03x | 240.10, 241.76 | 419.80, 427.22 | 1.76x | 228.90, 233.26 | 606.68, 619.86 | 2.65x |
| 128 | 274.39, 274.96 | 576.16, 606.59 | 2.15x | 241.72, 243.96 | 614.78, 616.22 | 2.53x | 276.74, 277.14 | 481.20, 485.32 | 1.74x | 275.11, 276.88 | 722.81, 725.00 | 2.62x |

No crossover above two columns on the c8i either, so the gates stay at 2.

**The workloads before B6, and the c8i's decode.** The suite below
(`pinfer bench`, one binary, the dots alternated) ran first on the branch
before B6, two threads, on the c7i and then the c8i. Prefill came in on both much as the
final binary's tables further down. Decode did not: after a 512-token
prompt, 64 tokens, three rounds, tok/s,

| file | c7i avx512vnni | amx | | c8i avx512vnni | amx | |
|---|---|---|---|---|---|---|
| lfm2.5-1.2b (q4_0) | 15.2-15.4 | 15.2-15.3 | -0.7% | 19.5 | 19.2-19.5 | -0.5% |
| qwen3.5-4b (q4_k) | 5.9-6.0 | 5.9-6.0 | -1.7% | 7.3-7.4 | 6.5 | -12.2% |
| llama-3.2-3b (q4_k) | 7.7 | 7.6-7.7 | -1.3% | 9.3-9.4 | 8.0 | -14.9% |
| qwen3.5-0.8b (q6_k) | 25.9-26.2 | 26.0-26.1 | 0.0% | 29.2-29.4 | 26.7-27.1 | -7.8% |
| gemma-4-e2b (q6_k) | 8.9 | 8.8-8.9 | -1.1% | 10.7 | 9.3-9.4 | -12.1% |
| gemma-4-e4b (q6_k, w_up q4_k) | 4.7 | 4.7 | 0.0% | 5.5-5.6 | 4.9 | -10.9% |

(the c7i's moves are a tenth of a token at bench's one decimal). Decode
never takes the tiles (amx_takes is false at T 1), so under amx it runs the
AMX object's own copy of the decode dots. Taken apart on the c8i, each
variant a copy of the tree built there, rotated with the branch and main,
three rounds, two threads, PP 16 and TG 64, decode tok/s of llama-3.2-3b and
qwen3.5-0.8b (the branch: 8.2-8.3 and 27.0-27.8 under amx, 9.4-9.6 and
29.2-29.6 under avx512vnni; main under amx 9.4-9.6 and 29.1-29.4):

- the gates past any chunk (PN_AMX_T, _T4 and _T6 at 100000), so that no
  tile is ever touched: 8.2 and 27.3-27.6, as slow. Not the tiles.
- PN_I8_DOT=amx calling the avx512vnni object's gemm: 9.4 and 29.2-29.6.
  Not the tiles' permission or the pick.
- `tests/gemvbench` at T 1, the decode dots alone over llama-3.2-3b's q4_k
  and q6_k matrices, two threads: level (q4_k 32.7-33.1 GMAC/s under amx,
  33.0-33.7 under avx512vnni; q6_k 22.8-23.3 and 23.0-23.2). The dots are
  not slower by themselves; the engine's decode around them is.
- the AMX object built with -falign-loops=32 or 64: 8.2 and 27.2-27.6, as
  slow.
- the q6_k branch without its own call to the tiles (q6_k's prompt back on
  the zmm panel): 9.4 and 29.2-29.6, level.
- perf stat around llama-3.2-3b's decode (PP 16, TG 128), two rounds: under
  amx 304.3G instructions in 243.8-245.7G cycles, under avx512vnni 330.4G in
  227.8-229.1G; dTLB load misses 25.5-25.6M against 11.9-12.0M, L1 misses
  614-620M against 452-458M. Sampled every 2,000 dTLB misses, 11,275 fall in
  pn_avx2_gemm_i8_amx and 4,570 in pn_avx2_gemm_i8_avx512vnni, in their q6_k
  decode loops, which hold the same instructions in another order.

So B6 (above): one call to the tiles at the top of the gemm.

**B6: kept.** On the c8i, the branch before it, B6 and main rotated, both
dots, three rounds, two threads, `pinfer bench` PP 16, TG 64, `--draft 0`,
decode tok/s:

| file | before, avx512vnni | before, amx | B6, avx512vnni | B6, amx | main, amx |
|---|---|---|---|---|---|
| llama-3.2-3b (q4_k) | 9.4-9.5 | 8.2 | 9.4-9.5 | 9.7 | 9.5 |
| qwen3.5-0.8b (q6_k) | 29.2-29.5 | 27.3-27.8 | 29.2-29.5 | 29.8-30.1 | 29.2-29.5 |
| gemma-4-e2b (q6_k) | 10.9-11.0 | 10.1 | 11.0 | 11.3-11.4 | 11.0 |
| lfm2.5-1.2b (q4_0) | 19.4-19.6 | 19.7-19.8 | 19.3-19.7 | 19.1-19.6 | 19.5-19.6 |

The q4_k and q6_k files decode under amx at avx512vnni's speed again, and
2-4% above it: the AMX object's copy of the same source, laid out its own
way. Prefill under amx, before against B6: PP 512 llama-3.2-3b 170.8-172.0
against 171.0-171.7, qwen3.5-0.8b 510.9-513.5 against 512.6-515.2,
lfm2.5-1.2b 509.3-511.7 against 508.8-511.8, level; PP 16 llama-3.2-3b
92.3-92.5 against 93.1-94.2, qwen3.5-0.8b 261.7-263.8 against 266.6-270.1,
gemma-4-e2b 103.3-104.4 against 104.8-106.4, lfm2.5-1.2b 258.3-261.2
against 255.4-257.7, within 2% either way. kcheck on the instance 0 values
differ, and isacheck passes.

With the tiles taken at the top, gcc 15 on the desktop splits the AMX
entry: the early return stays and the body moves to a local
pn_avx2_gemm_i8_amx.part.0 that only the entry calls, which
tests/isacheck.sh first failed as tile code that is not the entry. It now
reads a piece of an entry (`.part.N`, `.cold`) as that entry; a disassembly
doctored so that the plain entry calls the piece, or the avx512vnni entry
calls amx_gemm, still fails.

**B5: rejected.** The tiles fed by pack_panel, the zmm panel's own unpack
(a row at a time; q6_k's -32 added over the packed panel after), as a copy
of the tree on the c7i (kcheck 0 values differ), rotated with the branch
and with B4 as first built (its unpack picked by a switch on type, not by
kind), three rounds, one thread, GMAC/s:

| type | T | branch | B4, unpack by type | pack_panel on the tiles |
|---|---|---|---|---|
| q4_0 | 2 | 21.71-21.77 | 21.69-21.75 | 7.83-7.86 (-64%) |
| q4_0 | 16 | 169.46-170.22 | 168.88-170.38 | 61.61-61.80 (-64%) |
| q4_0 | 128 | 354.14-355.63 | 356.52-357.49 | 235.34-237.22 (-33%) |
| q4_k | 2 | 21.95-22.01 | 22.08-22.15 | 4.98-5.01 (-77%) |
| q4_k | 16 | 172.49-172.99 | 172.91-173.34 | 39.56-39.65 (-77%) |
| q4_k | 128 | 362.02-362.96 | 363.49-366.45 | 182.03-184.11 (-49%) |
| q6_k | 2 | 14.45-14.50 | 14.46-14.50 | 8.33-8.36 (-42%) |
| q6_k | 16 | 112.52-112.95 | 112.69-113.11 | 64.98-65.24 (-42%) |
| q6_k | 128 | 261.03-261.97 | 260.72-261.73 | 208.36-209.39 (-20%) |
| q8_0 | 16 | 122.14-122.87 | 121.44-122.79 | |
| q8_0 | 128 | 363.58-368.14 | 367.50-370.00 | |

At two columns the tiles fed this way fall below the zmm panel itself, which
pays the same unpack (B2's 10.16, 5.65 and 12.6 GMAC/s): the transposes are
what put the tiles ahead at a short prompt, and at T 128 pack_panel still
costs the tiles a fifth to a half of their speed. Picking the unpack by kind
(amx_run), so that gcc 13 keeps no amx_pack_q6k that nothing calls, costs
0.5-0.7% on three rows, q4_0 at T 128 and q4_k at T 2 and 128 (medians
354.23 against 356.80, 22.00 against 22.11, 362.80 against 365.35), and
nothing outside the spread on the other eight: the price of a binary
tests/isacheck.sh can read.

**B6 on a c7i.** The final binary against the suites' (the branch before
B6), on the c7i of the final sitting below, the same runs as on the c8i
(PP 16, TG 64, `--draft 0`, two threads, three rounds; tok/s):

| file | before, avx512vnni | before, amx | B6, avx512vnni | B6, amx |
|---|---|---|---|---|
| llama-3.2-3b, decode | 7.4-7.5 | 7.2-7.6 | 7.2-7.5 | 7.1-7.3 |
| qwen3.5-0.8b, decode | 21.3-25.1 | 24.7-25.2 | 23.7-24.5 | 24.5-25.5 |
| gemma-4-e2b, decode | 8.3-8.6 | 8.1-8.7 | 8.6-8.8 | 8.5-8.8 |
| lfm2.5-1.2b, decode | 13.9-14.2 | 13.7-14.1 | 13.4-13.9 | 13.9-14.0 |
| llama-3.2-3b, PP 16 prefill | | 74.1-75.3 | | 73.3-75.0 |
| qwen3.5-0.8b, PP 16 prefill | | 209.9-214.1 | | 208.4-212.7 |
| gemma-4-e2b, PP 16 prefill | | 78.6-83.2 | | 81.5-82.8 |
| lfm2.5-1.2b, PP 16 prefill | | 208.6-212.4 | | 190.0-210.9 |
| llama-3.2-3b, PP 512 prefill | | 134.9-137.8 | | 135.0-137.9 |
| qwen3.5-0.8b, PP 512 prefill | | 284.4-411.8 | | 409.3-413.4 |
| lfm2.5-1.2b, PP 512 prefill | | 402.8-408.4 | | 396.2-407.0 |

Level before and after, as the first c7i's decode was (the low ends, 284.4
and 190.0 among them, are single runs of a host that stalls now and then).
B6's prediction holds on both machines.

**The workloads, the final binary.** `pinfer bench` on one binary built on
each instance (gcc 13.3; the c7i's build and the c8i's byte for byte the
same), PN_I8_DOT=avx512vnni against amx, A B then B A on alternate rounds,
three rounds a row, two threads and then one, in one sitting with nothing
else running: prefill tok/s at each prompt length (`--draft 0`), then a
decode check after a 512-token prompt, 64 tokens, prompt lookup left on
(bench's lookup line is a copy of the prompt, its verify chunks at T 2 to
16 on the panel). Ranges are low to high over the three runs; the change
is of the medians. At one thread the four larger files stop at 1024 tokens,
to end the sitting inside the instance's backstop. The files: lfm2.5-1.2b
(q4_0), qwen3.5-4b and llama-3.2-3b (q4_k; their w_down, wv and tied head
q6_k), qwen3.5-0.8b and gemma-4-e2b (q6_k), and gemma-4-e4b (a q6_k body
whose w_up is q4_k, so each layer's matrices take both kinds of chain).

The c7i is a third one. The second ran slow and uneven from the start
(qwen3.5-0.8b at PP 16 under amx 164.1, 214.1 and 183.8 tok/s in three
runs) and went after its byte check. This one clocks 3.15-3.18 GHz on the
zmm panel and 2.42-2.43 GHz under the tiles (perf, before the sitting, q6_k
at T 128, one thread), where the first, whose rows are above, held
3.76-3.78 and 3.49-3.57: a c7i.xlarge is more than one machine, and on
this kind the tiles gain less (q6_k's panel at T 128 185.0-186.0 GMAC/s
against the zmm panel's 133.2-133.3 here, 1.39x; 1.56-1.66x on the first).

c7i.xlarge (Xeon 8488C), the third:

| file | PP | | 2t avx512vnni | 2t amx | | 1t avx512vnni | 1t amx | |
|---|---|---|---|---|---|---|---|---|
| lfm2.5-1.2b, q4_0 | 2 | prefill | 15.5-15.9 | 24.7-26.4 | +60.8% | 7.5-7.6 | 12.2-12.3 | +60.5% |
| lfm2.5-1.2b, q4_0 | 4 | prefill | 29.4-29.7 | 52.6-53.8 | +81.1% | 14.2 | 24.4-24.5 | +72.5% |
| lfm2.5-1.2b, q4_0 | 8 | prefill | 53.2-54.2 | 103.6-107.1 | +95.4% | 25.7-26.1 | 47.6-48.8 | +85.0% |
| lfm2.5-1.2b, q4_0 | 16 | prefill | 91.5-92.1 | 191.7-210.2 | +128.3% | 44.2-44.5 | 92.5-96.3 | +114.9% |
| lfm2.5-1.2b, q4_0 | 64 | prefill | 194.1-194.9 | 381.0-391.8 | +97.1% | 95.7-95.9 | 186.9-188.0 | +95.7% |
| lfm2.5-1.2b, q4_0 | 256 | prefill | 234.9-236.0 | 422.3-428.3 | +80.9% | 117.2-117.4 | 207.7-210.2 | +78.2% |
| lfm2.5-1.2b, q4_0 | 1024 | prefill | 215.3-217.1 | 366.6-370.3 | +70.0% | 108.2-108.9 | 182.3-184.8 | +69.2% |
| lfm2.5-1.2b, q4_0 | 2048 | prefill | 193.4-194.6 | 302.2-306.1 | +56.6% | 96.9-97.1 | 153.4-154.0 | +58.1% |
| qwen3.5-4b, q4_k | 16 | prefill | 18.5 | 50.8-52.4 | +174.6% | 9.1-9.2 | 23.4-23.6 | +159.3% |
| qwen3.5-4b, q4_k | 64 | prefill | 42.8-43.1 | 87.9-90.7 | +110.7% | 21.1-21.4 | 41.7-42.5 | +99.5% |
| qwen3.5-4b, q4_k | 256 | prefill | 53.9-54.2 | 95.1-97.1 | +78.5% | 26.9-27.2 | 47.6-47.7 | +76.0% |
| qwen3.5-4b, q4_k | 1024 | prefill | 52.4-52.6 | 90.4-91.5 | +72.6% | 26.3-26.4 | 45.0-45.9 | +73.5% |
| qwen3.5-4b, q4_k | 2048 | prefill | 50.1-50.4 | 84.1-84.4 | +67.2% | | | |
| llama-3.2-3b, q4_k | 16 | prefill | 22.2-22.3 | 73.9-74.6 | +234.1% | 11.0 | 33.1-33.6 | +203.6% |
| llama-3.2-3b, q4_k | 64 | prefill | 55.9-56.4 | 137.3-139.5 | +147.9% | 27.8-28.0 | 63.8-65.1 | +129.4% |
| llama-3.2-3b, q4_k | 256 | prefill | 72.8-73.3 | 146.1-146.7 | +101.2% | 36.6-36.7 | 67.5-72.6 | +97.8% |
| llama-3.2-3b, q4_k | 1024 | prefill | 65.7-66.5 | 119.9-121.6 | +82.8% | 33.3-33.4 | 60.0-60.5 | +81.1% |
| llama-3.2-3b, q4_k | 2048 | prefill | 58.1-58.6 | 96.3-97.3 | +65.4% | | | |
| qwen3.5-0.8b, q6_k | 2 | prefill | 29.5-30.0 | 32.4-32.9 | +9.8% | 14.0-14.3 | 15.0-15.1 | +5.6% |
| qwen3.5-0.8b, q6_k | 4 | prefill | 53.5-56.4 | 62.4-63.0 | +11.4% | 26.8-26.9 | 28.1-29.2 | +7.4% |
| qwen3.5-0.8b, q6_k | 8 | prefill | 96.6-99.4 | 115.6-118.9 | +21.4% | 43.8-47.1 | 54.6-55.2 | +16.3% |
| qwen3.5-0.8b, q6_k | 16 | prefill | 147.0-153.1 | 196.5-212.3 | +32.9% | 76.3-77.1 | 89.0-99.9 | +20.2% |
| qwen3.5-0.8b, q6_k | 64 | prefill | 273.6-285.8 | 376.3-383.1 | +34.6% | 144.3-145.9 | 182.6-190.1 | +30.8% |
| qwen3.5-0.8b, q6_k | 256 | prefill | 331.0-333.3 | 422.9-424.1 | +27.3% | 163.0-167.6 | 202.5-207.0 | +22.9% |
| qwen3.5-0.8b, q6_k | 1024 | prefill | 303.6-311.8 | 378.8-385.7 | +23.7% | 154.3-157.4 | 189.7-194.6 | +23.9% |
| qwen3.5-0.8b, q6_k | 2048 | prefill | 280.1-281.5 | 341.9-346.4 | +21.8% | 140.4-141.7 | 169.1-171.3 | +19.8% |
| gemma-4-e2b, q6_k | 16 | prefill | 48.4-48.7 | 79.9-82.9 | +68.8% | 23.6-24.0 | 36.8-37.1 | +55.7% |
| gemma-4-e2b, q6_k | 64 | prefill | 98.4-98.9 | 163.3-165.2 | +65.8% | 48.3-49.2 | 76.8-77.3 | +57.3% |
| gemma-4-e2b, q6_k | 256 | prefill | 113.4-114.0 | 172.4-174.1 | +53.2% | 58.8-59.4 | 82.7-86.3 | +42.3% |
| gemma-4-e2b, q6_k | 1024 | prefill | 101.0-103.3 | 142.8-145.1 | +41.2% | 51.8-52.9 | 72.3-73.4 | +38.0% |
| gemma-4-e2b, q6_k | 2048 | prefill | 88.7-94.8 | 121.6-129.9 | +37.9% | | | |
| gemma-4-e4b, q6_k + q4_k | 16 | prefill | 16.5-17.5 | 43.3-45.2 | +157.1% | 8.5 | 19.8-20.0 | +132.9% |
| gemma-4-e4b, q6_k + q4_k | 64 | prefill | 41.2-41.5 | 85.7-86.6 | +108.2% | 20.4-20.6 | 40.0-40.2 | +96.1% |
| gemma-4-e4b, q6_k + q4_k | 256 | prefill | 51.3-51.9 | 85.8-91.2 | +75.0% | 25.7-26.1 | 44.5-44.7 | +71.5% |
| gemma-4-e4b, q6_k + q4_k | 1024 | prefill | 46.7-47.9 | 79.7-80.4 | +67.2% | 24.1-24.5 | 39.7-40.4 | +65.8% |
| gemma-4-e4b, q6_k + q4_k | 2048 | prefill | 45.1-45.7 | 73.5-74.2 | +62.3% | | | |
| lfm2.5-1.2b, q4_0 | 512 | decode | 13.5-14.0 | 13.7-14.1 | +2.9% | 7.0 | 6.8-7.0 | +0.0% |
| lfm2.5-1.2b, q4_0 | 512 | prose | 14.6-15.1 | 14.8-15.1 | -1.3% | 7.5-7.6 | 7.5 | -1.3% |
| lfm2.5-1.2b, q4_0 | 512 | lookup | 36.0-36.5 | 69.9-70.5 | +93.1% | 18.7-18.9 | 36.1-36.5 | +92.1% |
| qwen3.5-4b, q4_k | 512 | decode | 5.5-5.6 | 5.4-5.7 | +1.8% | 2.7-2.8 | 2.8-2.9 | +0.0% |
| qwen3.5-4b, q4_k | 512 | prose | 5.9-6.0 | 5.8-5.9 | +0.0% | 3.0 | 3.0 | +0.0% |
| qwen3.5-4b, q4_k | 512 | lookup | 10.4-10.5 | 27.1-28.3 | +164.8% | 5.4 | 14.2-14.6 | +164.8% |
| llama-3.2-3b, q4_k | 512 | decode | 7.0-7.2 | 7.1-7.3 | +2.9% | 3.6 | 3.5-3.6 | +0.0% |
| llama-3.2-3b, q4_k | 512 | prose | 7.4-7.7 | 7.5-7.8 | +1.3% | 3.8-3.9 | 3.8-3.9 | +2.6% |
| llama-3.2-3b, q4_k | 512 | lookup | 13.9-14.0 | 41.2-42.0 | +199.3% | 7.2-7.3 | 21.7-22.3 | +209.7% |
| qwen3.5-0.8b, q6_k | 512 | decode | 22.0-24.5 | 21.6-25.0 | +4.2% | 12.5-12.6 | 11.8-12.7 | -5.6% |
| qwen3.5-0.8b, q6_k | 512 | prose | 25.2-26.4 | 25.5-26.6 | +2.7% | 13.3-13.5 | 13.3-13.9 | +3.0% |
| qwen3.5-0.8b, q6_k | 512 | lookup | 103.2-106.1 | 140.4-141.9 | +33.9% | 57.0-58.0 | 75.4-76.0 | +32.1% |
| gemma-4-e2b, q6_k | 512 | decode | 8.1-8.3 | 8.3-8.5 | +1.2% | 4.2-4.3 | 4.2-4.3 | +2.4% |
| gemma-4-e2b, q6_k | 512 | prose | 8.4-8.5 | 8.5-8.7 | +0.0% | 4.3-4.5 | 4.4-4.5 | +0.0% |
| gemma-4-e2b, q6_k | 512 | lookup | 36.7-36.9 | 57.5-59.9 | +62.9% | 19.3-19.7 | 30.1-31.6 | +57.9% |
| gemma-4-e4b, q6_k + q4_k | 512 | decode | 4.4-4.5 | 4.4-4.5 | +2.3% | 2.2-2.3 | 2.2-2.3 | +4.5% |
| gemma-4-e4b, q6_k + q4_k | 512 | prose | 4.6 | 4.6-4.7 | +0.0% | 2.4 | 2.4 | +0.0% |
| gemma-4-e4b, q6_k + q4_k | 512 | lookup | 14.0-14.1 | 33.7-34.1 | +141.4% | 7.2-7.3 | 17.1-17.7 | +145.8% |

c8i.xlarge (Xeon 6975P-C):

| file | PP | | 2t avx512vnni | 2t amx | | 1t avx512vnni | 1t amx | |
|---|---|---|---|---|---|---|---|---|
| lfm2.5-1.2b, q4_0 | 2 | prefill | 18.4-18.5 | 33.5-33.9 | +82.7% | 8.9-9.0 | 15.7-15.9 | +78.7% |
| lfm2.5-1.2b, q4_0 | 4 | prefill | 36.5-36.6 | 66.2-66.9 | +81.7% | 17.3-17.4 | 31.4-31.6 | +80.5% |
| lfm2.5-1.2b, q4_0 | 8 | prefill | 65.0-65.4 | 129.2-130.4 | +98.8% | 31.4-31.6 | 61.6-62.0 | +95.9% |
| lfm2.5-1.2b, q4_0 | 16 | prefill | 108.8-109.1 | 254.3-257.8 | +134.8% | 53.1-53.2 | 119.6-119.7 | +125.4% |
| lfm2.5-1.2b, q4_0 | 64 | prefill | 217.4-218.3 | 468.6-473.1 | +116.8% | 107.4-108.4 | 226.7-228.1 | +111.5% |
| lfm2.5-1.2b, q4_0 | 256 | prefill | 259.4-260.3 | 529.6-530.9 | +104.4% | 129.6-133.2 | 263.2-263.7 | +103.1% |
| lfm2.5-1.2b, q4_0 | 1024 | prefill | 242.5-246.6 | 461.0-464.2 | +90.4% | 121.3-121.7 | 232.6-233.8 | +91.8% |
| lfm2.5-1.2b, q4_0 | 2048 | prefill | 217.9-222.4 | 379.9-380.7 | +74.1% | 108.6-109.9 | 189.6-190.5 | +74.1% |
| qwen3.5-4b, q4_k | 16 | prefill | 23.5 | 64.3-64.4 | +173.6% | 11.5-11.6 | 29.1-29.3 | +153.9% |
| qwen3.5-4b, q4_k | 64 | prefill | 51.5-52.4 | 109.2-109.9 | +113.0% | 25.4-25.5 | 48.9-52.5 | +106.3% |
| qwen3.5-4b, q4_k | 256 | prefill | 63.7-65.2 | 119.4-120.9 | +87.3% | 31.5-31.7 | 59.2-59.6 | +88.6% |
| qwen3.5-4b, q4_k | 1024 | prefill | 61.9-62.0 | 113.3-114.4 | +84.4% | 30.7-30.8 | 57.1-57.4 | +86.0% |
| qwen3.5-4b, q4_k | 2048 | prefill | 59.1-59.9 | 104.6-105.5 | +77.2% | | | |
| llama-3.2-3b, q4_k | 16 | prefill | 26.4 | 92.2-93.0 | +250.8% | 12.9-13.0 | 41.4-42.1 | +221.7% |
| llama-3.2-3b, q4_k | 64 | prefill | 64.2-64.6 | 168.6-168.8 | +161.6% | 31.9-32.0 | 79.2-79.5 | +148.1% |
| llama-3.2-3b, q4_k | 256 | prefill | 83.2-83.3 | 181.2-182.1 | +118.5% | 41.6 | 89.3-90.7 | +117.5% |
| llama-3.2-3b, q4_k | 1024 | prefill | 76.2-76.5 | 151.6-151.7 | +98.7% | 38.3-38.4 | 75.7-76.6 | +98.7% |
| llama-3.2-3b, q4_k | 2048 | prefill | 68.4-69.0 | 122.2-123.2 | +78.8% | | | |
| qwen3.5-0.8b, q6_k | 2 | prefill | 34.6-34.7 | 41.4-41.6 | +19.3% | 15.6-15.7 | 18.8-18.9 | +19.7% |
| qwen3.5-0.8b, q6_k | 4 | prefill | 64.5-64.8 | 79.4-79.8 | +23.2% | 29.4-29.5 | 36.3-36.9 | +24.5% |
| qwen3.5-0.8b, q6_k | 8 | prefill | 111.2-111.8 | 147.9-149.4 | +34.0% | 51.8-52.1 | 68.1-69.2 | +32.7% |
| qwen3.5-0.8b, q6_k | 16 | prefill | 176.7-176.9 | 263.3-265.0 | +49.2% | 84.7-85.0 | 123.7-124.6 | +45.8% |
| qwen3.5-0.8b, q6_k | 64 | prefill | 317.5-319.9 | 463.5-465.1 | +46.2% | 158.4-159.8 | 225.9-227.3 | +41.9% |
| qwen3.5-0.8b, q6_k | 256 | prefill | 368.0-371.1 | 518.3-519.9 | +40.5% | 187.3-188.8 | 261.6-263.9 | +40.1% |
| qwen3.5-0.8b, q6_k | 1024 | prefill | 349.5-350.6 | 480.3-481.1 | +37.1% | 178.5-178.8 | 245.0-246.7 | +37.4% |
| qwen3.5-0.8b, q6_k | 2048 | prefill | 320.3-320.6 | 427.0-427.4 | +33.3% | 162.9-163.5 | 219.1-219.5 | +34.2% |
| gemma-4-e2b, q6_k | 16 | prefill | 55.0-55.1 | 105.2-105.5 | +91.3% | 26.5-26.6 | 46.3 | +74.1% |
| gemma-4-e2b, q6_k | 64 | prefill | 110.3-110.8 | 197.7-199.3 | +79.6% | 54.7-55.1 | 92.8-93.7 | +70.3% |
| gemma-4-e2b, q6_k | 256 | prefill | 125.5-130.0 | 214.0-215.1 | +65.9% | 65.4-65.6 | 106.7-106.9 | +63.3% |
| gemma-4-e2b, q6_k | 1024 | prefill | 111.5-116.8 | 179.8-181.3 | +55.9% | 58.4-59.4 | 91.4-91.7 | +54.3% |
| gemma-4-e2b, q6_k | 2048 | prefill | 105.5-108.6 | 161.8-162.1 | +49.9% | | | |
| gemma-4-e4b, q6_k + q4_k | 16 | prefill | 22.1-22.2 | 56.5-56.8 | +155.0% | 10.7 | 25.1-25.3 | +135.5% |
| gemma-4-e4b, q6_k + q4_k | 64 | prefill | 47.9-49.6 | 98.1-105.1 | +112.6% | 24.4-24.7 | 49.2-49.3 | +100.8% |
| gemma-4-e4b, q6_k + q4_k | 256 | prefill | 60.1-60.7 | 112.7-113.2 | +86.8% | 30.4 | 55.6-55.8 | +83.6% |
| gemma-4-e4b, q6_k + q4_k | 1024 | prefill | 55.5-56.5 | 98.3-99.3 | +76.0% | 28.2-28.6 | 49.7-50.0 | +75.4% |
| gemma-4-e4b, q6_k + q4_k | 2048 | prefill | 53.1-54.1 | 91.5-92.1 | +70.6% | | | |
| lfm2.5-1.2b, q4_0 | 512 | decode | 18.6-18.9 | 18.7-18.9 | -0.5% | 9.7-9.8 | 9.6-9.7 | +0.0% |
| lfm2.5-1.2b, q4_0 | 512 | prose | 20.5-20.7 | 20.4-20.5 | -0.5% | 10.6 | 10.5-10.6 | +0.0% |
| lfm2.5-1.2b, q4_0 | 512 | lookup | 43.6-44.0 | 90.2-91.3 | +107.8% | 22.1-22.2 | 46.4-46.5 | +109.5% |
| qwen3.5-4b, q4_k | 512 | decode | 7.4-7.5 | 7.5-7.6 | +2.7% | 3.7-3.8 | 3.8 | +2.7% |
| qwen3.5-4b, q4_k | 512 | prose | 7.8 | 7.9 | +1.3% | 3.9 | 4.0 | +2.6% |
| qwen3.5-4b, q4_k | 512 | lookup | 13.6-13.7 | 35.3-35.4 | +157.7% | 6.9 | 18.2-18.3 | +163.8% |
| llama-3.2-3b, q4_k | 512 | decode | 9.4-9.5 | 9.6-9.7 | +2.1% | 4.8 | 4.8-4.9 | +2.1% |
| llama-3.2-3b, q4_k | 512 | prose | 9.8 | 9.9-10.0 | +1.0% | 5.0 | 5.0-5.1 | +2.0% |
| llama-3.2-3b, q4_k | 512 | lookup | 16.7-16.8 | 52.6-53.6 | +221.0% | 8.5 | 27.7-27.8 | +227.1% |
| qwen3.5-0.8b, q6_k | 512 | decode | 28.8-29.0 | 28.9-29.6 | +2.4% | 15.3-15.6 | 15.7-15.9 | +2.6% |
| qwen3.5-0.8b, q6_k | 512 | prose | 31.4-31.5 | 32.0 | +1.6% | 17.3 | 17.4-17.6 | +1.2% |
| qwen3.5-0.8b, q6_k | 512 | lookup | 119.6-120.0 | 173.5-174.8 | +45.4% | 62.8 | 94.3-94.8 | +50.6% |
| gemma-4-e2b, q6_k | 512 | decode | 10.9 | 11.2-11.3 | +3.7% | 5.6 | 5.8 | +3.6% |
| gemma-4-e2b, q6_k | 512 | prose | 11.1-11.4 | 11.5-11.7 | +3.6% | 5.8 | 6.0-6.1 | +3.4% |
| gemma-4-e2b, q6_k | 512 | lookup | 42.6-43.0 | 75.0-75.3 | +75.3% | 21.9 | 39.4-39.5 | +79.9% |
| gemma-4-e4b, q6_k + q4_k | 512 | decode | 5.9 | 6.1 | +3.4% | 3.0 | 3.1 | +3.3% |
| gemma-4-e4b, q6_k + q4_k | 512 | prose | 6.1 | 6.3 | +3.3% | 3.1 | 3.2 | +3.2% |
| gemma-4-e4b, q6_k + q4_k | 512 | lookup | 17.8-17.9 | 42.6-42.8 | +139.1% | 9.1 | 22.3-22.4 | +145.1% |

Every run got the dot it asked for and the whole prompt. No crossover at
any prompt length: at two tokens the tiles lead q4_0 by 61-83% and q6_k
by 6-20%, on the slow c7i as on the c8i, so the gates stay at 2. The
thinnest lead anywhere is q6_k's panel at T 2 on this c7i, one thread,
11.09-11.18 GMAC/s against 10.92-10.96 (the clock below), where the tiles
clock 25% under the zmm panel. Decode is level on the c7i, and 2-4% ahead
under amx on the c8i's q4_k and q6_k files (B6); qwen3.5-0.8b's -5.6% at
one thread on the c7i is two slow amx runs of three, and five rounds more
after the sitting (PP 16, TG 64) gave 11.9-12.7 tok/s under avx512vnni,
12.1-12.9 under amx and 12.3-12.8 under amx before B6. Prompt lookup gains
32-227%.

**The bits, end to end.** kcheck, 324 cases by 5 shapes, 0 values differ:
with amx chosen on the c8i (gcc 13.3), on the c7i (gcc 13.3, gcc 14.2 and
clang 18.1.3) and on Windows (below), and on the desktop (gcc 15.2, no AMX)
for avx512vnni and avxvnni. tests/isacheck.sh passes pinfer and
tests/kcheck from each of those builds, and the two .exe files
(llvm-objdump). On each machine, one
binary, PN_I8_DOT=avx512vnni and amx over the same inputs, the outputs
compared byte for byte: `pinfer logits --json --top 1000` after a
6,000-character prompt (1,820 to 1,939 tokens: fourteen or fifteen chunks
of 128 and a short last group), a 900-character one and a copy request of
96, and a greedy 48-token turn after the middle prompt and after the copy
request with prompt lookup on, on all six files: 30 of 30 the same on the
first c7i (the suites' binary), the second c7i and the c8i (the final
one), and the three sets of hashes are one.

**The clock.** `perf stat` cycles over task-clock around `tests/gemvbench`,
one thread, each dot twice:

| type, T, matrices | c7i (the third), avx512vnni | amx | c8i, avx512vnni | amx |
|---|---|---|---|---|
| q4_k, T 128, llama-3.2-3b (rowdiv 2) | 3.22-3.25 GHz, 109.5-109.6 GMAC/s | 2.50-2.51, 259.1-261.5 | 3.75-3.78, 131.4 | 2.95-2.96, 303.4-311.1 |
| q6_k, T 128, qwen3.5-0.8b | 3.24-3.25, 136.2-136.6 | 2.43-2.48, 182.5-189.4 | 3.69-3.74, 141.6-143.1 | 2.94, 244.1-244.3 |
| q6_k, T 2, qwen3.5-0.8b | 3.17, 10.92-10.96 | 2.38, 11.09-11.18 | 3.71-3.75, 12.35-12.50 | 3.37, 14.74 |
| q4_0, T 128, lfm2.5-1.2b | 3.19-3.22, 126.3-127.7 | 2.43, 248.1-250.2 | 3.74-3.77, 148.8-148.9 | 2.93, 303.9-309.3 |

**Windows.** EC2 c7i.xlarge (Xeon 8488C, two cores), Windows Server 2025
(10.0.26100), the branch's .exe files from llvm-mingw's clang 23.1.2, from
user data with nothing logged in: kcheck.exe picks amx (`this CPU runs
maddubs amx avx512vnni avxvnni`) and passes, 0 values differ; `pinfer
bench` with no PN_I8_DOT names amx; the byte check above on lfm2.5-1.2b,
qwen3.5-0.8b and llama-3.2-3b, 15 of 15 the same under both dots (the
logits' bytes are not Linux's, the C runtime's expf as before, and five of
the six greedy turns are Linux's to the byte); every run exited 0; and
prefill, two threads, three rounds, A B then B A, tok/s:

| file | PP | avx512vnni | amx | |
|---|---|---|---|---|
| lfm2.5-1.2b | 128 | 236.9-267.2 | 495.4-575.4 | +114.6% |
| lfm2.5-1.2b | 512 | 208.6-259.2 | 523.8-539.9 | +108.5% |
| llama-3.2-3b | 128 | 79.9-82.5 | 176.7-195.0 | +135.6% |
| llama-3.2-3b | 512 | 77.4-78.3 | 171.8-178.8 | +129.0% |
| qwen3.5-0.8b | 128 | 283.9-376.7 | 564.4-591.1 | +52.7% |
| qwen3.5-0.8b | 512 | 305.0-375.8 | 401.0-570.8 | +51.1% |

Another instance and another sitting from the Linux c7i's, so the two
compare in kind and not in number.

**Leads, not built.**

- *Chains for the columns there are.* Below sixteen columns the pipeline
  still runs sixteen chains a block, the rest padding. The probe above (the
  chains cut to four columns) ran q4_k and q6_k 11-15% faster at T 2 and 4,
  and q8_0 4%: what a group of four or eight columns could keep, for
  prompt lookup's verify chunks and a prompt's short last group. It wants
  a chain count fixed per copy of the pipeline (four, eight, sixteen), and
  q6_k, whose lead at two to four columns is the thinnest (1.14-1.30x on
  the c7i, 1.20-1.28x on the c8i, B2), would gain the most.
- *The transposes for the zmm panel.* At short prompts the zmm panel is
  mostly its unpack: q4_k at T 2 runs 5.65 GMAC/s on it, the tiles fed by
  the same pack_panel 5.0 and the tiles fed by amx_pack_q4k 22 (B2, B5).
  amx_pack_q40 and amx_pack_q4k write the zmm panel's B layout (pack_blk's
  slots are PN_AMX_B's) with nibbles at 0..15, which VPDPBUSD takes as
  they are, in AVX-512F alone (VPGATHERDD for the scales, the transposes);
  amx_pack_q6k less its -32 is pack_row_q6k's output. It is the q8_0
  entry's second lead for these types; Zen 4 and Zen 5 short prompts, and
  the avx512vnni path of every Intel part, are where to measure it.
- *Decode's loop order on Granite Rapids.* The q6_k decode loop in one
  order took 2.1x the dTLB misses of the same instructions in another and
  decoded 8-15% slower on the c8i, not on the c7i (B6); B6's AMX object now
  decodes those files 2-4% faster than the avx512vnni object does on the
  c8i. Which order is the fast one, and why, is open, and it decides the
  avx512vnni object's decode there too.

# 2026-10-27 — the conv's scalar tail as fmaf

Not a speed change. tests/kcheck.c's conv case now holds a split of the
channels, run at every position, to the whole run bit for bit (its first
form split them at the first position only, where the zero carry makes
every tap but the current one add an exact zero, and it could not fail;
backend/neon-dp/CLIMB.md, the same date). On the desktop (gcc 15, -mavx2
-mfma -mf16c, -ffp-contract=fast, LTO) it failed 8 values over the three
cases, each one or two ulps and none at a position before K - 1, the
first whose taps all read real history.

The tail past the last group of eight summed `y = w[K-1] * cur`, then
`y += w[r] * hist[r]`, and left the fusing to the compiler. In kcheck's
link of this file gcc fused `w[K-1] * cur` into the first add and rounded
`w[0] * hist[0]` alone; the group's `_mm256_fmadd_ps` rounds `w[K-1] *
cur` alone and fuses `w[0] * hist[0]`. In pinfer's link of the same source
gcc fused as the group does for K = 4, and for wider convolutions than
Qwen3.5's it summed some products as vectors, without fusing. So whether a channel's bits depended on
where a thread's share ended was decided by the link, not the source.

`fmaf(w[r], hist[r], y)` in the tail. kcheck: 0 failures. Qwen3.5-0.8B's
logits on the 1,226-byte paragraph, pinfer before and after:
9bc86e6d9193fde8 at -t 1, 2, 3, 5, 8, 16 and 32 in both. No bits move:
pinfer's link already fused as the group does at Qwen3.5's K = 4, and at
-t 1 its 6,144 channels leave no tail. Not timed: the tail is the channels
past a multiple of eight in a thread's piece, a few channels a piece.

## Ling 3.0's experts on Strix Halo — 2026-11-27

evo1: Ryzen AI Max+ 395 (Zen 5, 16 cores, full-width zmm), Ubuntu 24.04,
gcc 13.3, governor powersave / balance_performance (left as found). The
runtime picks avx512vnni. File: Ling-3.0-tiny q4_k (exp_gu q4_k 1024x1536
an expert, exp_down q6_k 1536x512), 128 experts top 8 plus a shared one, so
a 128-token prompt chunk gives each expert about eight columns.

**Hypothesis (P1).** At eight columns the panel is its pack, not its
arithmetic. One thread, pn_k_gemm_i8_panel over one expert (a bench of
pinfer-ling's bench/panelbench.c), us:

| | T=1 | T=4 | T=8 | T=128 |
|---|---|---|---|---|
| q4_k avx512vnni | 110.6 | 122.0 | 138.1 | 628.4 |
| q6_k avx512vnni | 56.1 | 60.7 | 70.9 | 395.3 |
| q4_k avxvnni | 90.3 | 114.9 | 150.6 | 1244.3 |
| q6_k avxvnni | 36.4 | 51.5 | 74.0 | 767.5 |

q4_k's arithmetic at T=128 is 4.9 us a column, so T=8 is ~39 us of it and
~100 us of pack. H8 measured the pack as "not where the time is" on dense
files at 64-128 columns; at eight it is three quarters of the matmul. This
is the lead "the transposes for the zmm panel" above.

**P1, the pack in registers — kept.** pack_panel_q4k and pack_panel_q6k
build the whole panel at once: a row's 32-byte nibble group (q4_k, both
sub-blocks of it) or one PN_Q6K_RUNS line (q6_k) is a ymm, eight rows of it
an 8x8 dword transpose (24 shuffles), sixteen rows two of them side by side
in zmm (VPERMT2Q for the cross-lane step, AVX-512F only: the object has no
BW, so the nibble shift is VPSRLD). The scales go the same way: q4_k's from
pn_q4k_scales (held to pn_q4k_scale_min by kcheck), q6_k's int8 widened,
each times d exactly as pack_row_* forms it, eight rows transposed into
[block][row]. Every byte and float lands where pack_row_* put it.

| | T=1 | T=4 | T=8 | T=128 |
|---|---|---|---|---|
| q4_k avx512vnni | 26.6 | 37.5 | 54.5 (-60%) | 552.5 (-12%) |
| q6_k avx512vnni | 26.3 | 32.9 | 43.5 (-39%) | 364.3 (-8%) |
| q4_k avxvnni | 36.6 | 59.2 | 94.5 (-37%) | 1153.2 (-7%) |
| q6_k avxvnni | 21.6 | 34.5 | 55.1 (-26%) | 685.3 (-11%) |

End to end, PP 512, seven alternating rounds, median (spread): 856.6
(848.7-859.2, a first round of 959.9) -> 895.7 tok/s (869.5-902.0) prefill,
+4.6%; decode 98.4 -> 98.5. Less than the kernel because at sixteen threads
an expert's matmul is ~3 us a thread and the pool rounds around it are
what is left (P2).

Bits: logits of a 556-token prompt and a short chat and a 48-token greedy
answer byte-identical to the build before, under PN_I8_DOT=maddubs, avxvnni
and avx512vnni; tests/kcheck 0 failures under all three.

**P2, a chunk's experts in waves — kept, for this backend.** With the pack
out of the way an expert's matmul at sixteen threads is ~3 us a thread,
and a chunk pays two of them per expert, 129 experts a layer, plus the
quantiser and the SwiGLU rounds around each. core/moe.c's wave path (two
pn_matmul_experts rounds over every expert whose gathered rows fit the
scratch, ~370 rows) was slower on the M4 Pro (neon-dp, eight threads, 670
-> 627 tok/s), so it is a backend's answer: pn_k_batch_experts, 1 here, 0
on neon and neon-dp. Seven alternating rounds, PP 512, median (spread),
prefill: P1 alone 895.7 (869.5-902.0) -> with P2 972.5 (951.7-991.3); the
wave's size made no difference (128 rows 969.8, 192 961.8, 256 970.4, the
full ~370 972.6, five rounds each). Against the tree before P1: 866.1
(855.1-899.8) -> 976.6 (968.7-982.8) tok/s, +12.8%; decode 98.0 -> 98.5.
Bits as P1, under all three dots.

**P3, KDA in column slices — kept.** kda.h's plain loop walked each
token's 64 KB head state twice; neon-dp's kda_slice (one pass a token,
the slice's rows in L1) at ymm, in kda.h's operations and order. Seven
alternating rounds, PP 512, prefill median (spread): 983.7 (954.1-985.6,
a first round of 1155.0) -> 1007.4 (995.2-1010.2) at four vectors a slice,
1003.1 (995.2-1009.8) at two; four kept. The recurrence was ~5% of the
prefill (stage timer: KDA heads 5.2%, conv + l2norm 2.8%). kcheck "kda
chunk" bit-identical to ref and to one token at a time; logits and greedy
answer byte-identical.

**P4, the panels' last two or three columns together — rejected.** As on
neon-dp (where a chunk's T%4 columns had run one at a time against a
reloaded panel block): PN_PANEL_BODY, PN_Q6_BODY, PN_PANEL_Z and PN_Q6_Z
took a three or a two before the one-column tail. Bit-exact (kcheck, all
three dots; logits and greedy answer). One thread, avx512vnni, us at T=2
/ 6: q4_k 34.5 -> 33.0 / 51.4 -> 50.0, q6_k 32.4 -> 29.4 / 42.8 -> 39.9; at
eight columns the pack, not the tail, was the cost here, and after P1 the
tail is a few percent of a short expert. End to end, nine alternating
rounds, PP 512, prefill median 1001.4 (991.1-1014.1) -> 999.0
(990.2-1007.9): inside the spread. Reverted.

## Ling 3.0's decode on the desktop — 2026-11-27

Board: the desktop 9950X (Zen 5, 16 cores, WSL2, gcc 15, avx2 object),
branch ling3. File: Ling-3.0-tiny q4_k-r (`--type q4_k --lmhead q6_k
--promote exp_down,v_b,w_down`, 5.13 GB). `pinfer bench --no-warm`, PP 512 /
TG 64, five runs. membw 61 GB/s.

Baseline: prefill 999.2 / 1013.4 / 1015.3 / 1016.7 / 1021.1 tok/s (median
1015.3), decode 66.8 / 68.9 / 68.9 / 69.0 / 71.0 (median 68.9). A token reads
774 MB (the 8 routed experts + the shared one per MoE layer, not bench's
"4996 MB", which counts all 129), so the decode ceiling is 79 tok/s and the
baseline is 87% of it.

Where a decode token goes, from a stage timer around ling3_layer_fwd (not
committed; two runs, 197 steps each): KDA 3.95-4.03 ms, MoE 5.93-6.05 ms, MLA
0.79-0.83 ms, norms and adds 0.29 ms, the rest (the q6_k head, 198 MB, and
sampling) about 3 ms. Against bandwidth alone: the MoE's 14.6 MB a layer
would take 0.24 ms and takes 0.26 (92%); a KDA layer's ~10.6 MB of
projections would take 0.17 ms and takes 0.22 (77%), the recurrence over a
1 MB fp32 state being the difference.

**D1 (hypothesis).** One token goes through kda_slice as a chunk does: the
state in 32-column slices that stay in L1 for both passes (a head's state is
64 KB, Zen 5's L1d 48 KB) and kv/out in registers, rather than kda.h's two
full passes with kv in memory. Same operations, same order per element, so
the same bits.

D1, measured: kcheck 0 failures (T=1 bit-identical to ref). Decode 70.1 /
70.5 / 70.6 / 71.1 / 71.1 (median 70.6) against 66.8-71.0 (68.9): inside the
spread. Prefill 1016.5-1057.3 (median 1025.1), also inside its spread. The
stage timer put KDA at 4.17 ms a token against 3.95-4.03 before, so the
recurrence was not where the KDA layer's time goes. **Rejected.**

Inside a KDA layer (the same timer, two runs): its input matmuls (qkv, f,
b, z) take 2.69-2.79 ms a token and its output matmul 0.55-0.58, both at
bandwidth for their 8.9 and 1.8 MB a layer. The small ops (conv, l2 norm,
recurrence, head norm, gate) take 0.78-0.81 ms a token, 43 us a layer. At
one token the norm (2,048 units), gate (2,320) and l2 norm (4,096) are under
PN_PAR_MIN and already run inline, so folding them into the recurrence's
head jobs (**D2**) would save no barrier; not built. The likelier cost is the
state: 1 MB of fp32 a layer, 18 MB over the 18 KDA layers, evicted from L3 by
the 774 MB of weights each token streams, so read and written back from DRAM
every token, 36 MB, about 0.6 ms at 61 GB/s. Counting it, the ceiling is
about 75 tok/s and decode is at 93% of it. Less state traffic would mean a
narrower state, which changes the arithmetic: a model decision, not this
file's.

**Waves on the 9950X.** pn_k_batch_experts' choice (1, waves) came from
Strix Halo. Here, two binaries alternated five rounds, PP 512: waves 1035.8 /
1018.0 / 1042.3 / 944.5 / 1037.6, one expert at a time 927.1 / 905.2 / 909.0
/ 749.1 / 901.5 (the fourth round dipped for both). Waves win every pair,
median 1035.8 against 905.2 (+14%). Kept as it is.
