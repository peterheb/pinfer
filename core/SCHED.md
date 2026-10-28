# The scheduler: a measurement log

How `core/pool.c` hands work to threads, and the numbers behind it. Append
to this file; do not rewrite old entries. Each section names the board, the
build and the model file it was measured on, because a finding is true of
those and may not survive a change to any of them.

Boards in this log:

- **armlet**: Snapdragon 7c, 2x Cortex-A76 + 6x Cortex-A55, Windows 11 arm64,
  backend/neon-dp cross-built with llvm-mingw clang (20260922). The target
  the work was started for.
- **macmini48gb**: Apple M4 Pro, 8 performance + 4 efficiency cores, macOS
  27.0.1, backend/neon-dp, Apple clang.
- **rockpi4b**: RK3399, 4x Cortex-A53 at 1.4 GHz + 2x Cortex-A72 at 1.8 GHz,
  Ubuntu 20.04 on a 4.4.154 vendor kernel (no `cpu_capacity`), gcc 9.4,
  backend/neon with `-mtune=native`.
- **spark-a80d**: NVIDIA DGX Spark GB10, 10x Cortex-X925 + 10x Cortex-A725,
  Linux 7.0 (`cpu_capacity` 1024 vs 718-731), gcc 13.3, `make BACKEND=neon-dp`.
- **syl-demo**: Pi 5, 4x A76, backend/neon-dp, gcc. The homogeneous board
  that must not regress.
- **the desktop**: Ryzen 9950X (16 cores, SMT) under WSL2, backend/avx2,
  gcc 15.2; and the same silicon running the win_x64 .exe through WSL interop.
- **N95** (4x Gracemont, Windows x64) and **LENNY** (Ryzen 8840HS, 8 cores,
  Windows x64): homogeneous, regression only.

All numbers are `pinfer bench` with `--no-warm`, 512-token prompt, 64 decode
tokens, tok/s, unless a row says otherwise. Base is main at 3517fc7.

## 2026-10-17: the problem, as measured

armlet, base, lfm2.5-230m, thread sweep (one run each):

| -t | readers | prefill | decode |
|---:|--------:|--------:|-------:|
| 1 | 1 | 190.7 | 58.4 |
| 2 | 2 | 326.7 | 69.6 |
| 3 | 1 | 227.1 | 55.1 |
| 4 | 2 | 264.2 | 61.1 |
| 5 | 2 | 204.9 | 49.8 |
| 6 | 3 | 275.4 | 32.4 |
| 7 | 3 | 255.4 | 32.4 |
| 8 (default) | 4 | 261-274 | 30.7-36.8 |

Two A76s alone decode 1.9x faster than all eight cores. The cliff at -t 6 is
the first A55 becoming a reader. `-t 8` with `PN_GEMV_THREADS=2` is 30.7, so
the reader count is not the lever by itself.

`tests/membw` on armlet (lfm2.5-230m, GB/s by thread count): 13.09, 12.75,
12.04, 12.68, 12.78, 11.61, 11.41, 11.12 for 1..8 threads. One A76 saturates
the DRAM; eight readers lose 15%.

`tests/poolbench` on armlet: a barrier is 0.4 us at 2 threads, 1.1 at 4, 3-3.5
at 8; `pn_parallel_for` over 16384 adds 1.55 / 5.0 / 5.0 us. Equal shares of
4M adds: 0.43 ms on an A76, 1.9 on an A55 (4.4x). Windows reports the A76s as
cpus 6-7 (`EfficiencyClass` 1), and with eight busy threads moves every one of
them across all eight cores every few milliseconds (a two-second spin on each
thread touched all eight cpus); with two busy threads it keeps them on 6 and 7.
So a per-thread weight measured once is stale by the next matmul there, and
the only candidate that holds without pinning is a dynamic one.

Mac, base, lfm2.5-230m: -t 12 (default) 2705 / 416; -t 8 6936 / 916; -t 4
3478 / 558. `membw` 84 GB/s at one thread, 143 at two, 245 at eight, 231 at
twelve. So the Pi 5's two-of-four reader rule leaves most of this machine's
bandwidth unread, and the four efficiency cores cost 2.2x on decode.

Rock Pi, base, lfm2.5-230m: A72 pair (`taskset -c 4-5 -t 2`) 79.0 / 22.5;
A53 quad (`taskset -c 0-3 -t 4`) 66.7 / 10.0; all six (default) 45.2 / 19.6.
qwen3.5-0.8b: 16.8 / 3.7, 14.3 / 2.0, 14.1 / 3.9. The sum of the halves
predicts about 146 / 32 and 31 / 5.7 if nothing were lost.

## Candidate 1: fixed-size claims (the existing mechanism)

armlet, lfm2.5-230m, -t 8, `PN_CLAIM_BYTES` (a temporary override of
`pn_k_claim_bytes`, one run each): 8 KB 53.0, 32 KB 44.2, 128 KB 48.4,
512 KB 37.8, against 36.8 with the static split and 69.6 at -t 2. Claims help
a lot and are not enough: 8 KB claims with 2 readers of 8 reached 59.6, and
-t 4 with the same two readers 62.7 against -t 2's 67. Something other than
the matmul's split costs the extra threads their keep.

## Candidate 1, generalised: dealing (kept)

Every parallel job's items are dealt from per-thread runs: a thread takes
half of what is left of its own run (never below a grain), then of the
others'. The pieces a run is cut into depend only on the cursor, not on who
takes them, so a result is one hash at every thread count; the grain is the
backend's panel height on a matmul (`pn_k_panel_rows`: 8 on avx2, 4 on neon
and neon-dp, 1 on ref) and 64 elements on an elementwise range
(`pn_parallel_ew`), because a vector kernel's scalar tail does not round like
its lanes. Cut on odd elements, a warm request's re-forwarded position
disagreed with the cold prefill in the last bit on every file
(tests/detcheck.py); on multiples of 64 it does not.

Hashes of `logits --dump` on the 9950X, smollm2-135m, one prompt: base at
-t 1 edffd0c1, base at -t 16 af74bcf2 (its runs started on 4-aligned rows,
avx2's panels are eight); dealt at -t 1 and at -t 16 both edffd0c1.

Pi 5, qwen3.5-0.8b (all q6_k, the file whose per-call activation pass made
32 KB claims cost 3.9% in backend/neon-dp/CLIMB.md), four alternating pairs,
base / dealt: decode 17.8 18.0 18.0 18.1 / 18.0 18.1 18.1 17.9; prefill
193.7 192.0 193.8 (first run cold 112.0) / 195.7 196.8 197.5 196.8. Level on
decode, +1.5% on prefill. tests/climb.sh medians of 3, base / dealt:
qwen3.5-0.8b 196.1 / 192.3 and 18.2 / 18.0; llama-3.2-1b 128.0 / 130.0 and
14.9 / 14.9; lfm2.5-1.2b 142.9 / 141.2 and 17.5 / 17.6.

9950X (WSL2, 16 threads), smollm2-135m: prefill 7335 -> 10074, decode 344.8
-> 340.1. The prefill gain is the static split's idle tail at sixteen threads
that backend/avx2/CLIMB.md's spin-budget climb had already noticed.

armlet, -t 8, dealt, halves: decode 47.9-55.5 (readers 4), prefill 325-394;
quarters (`PN_DEAL_FRAC=4`, temporary): 55.2-59.2. -t 2: 68-70.

Mac, dealt, lfm2.5-230m: -t 12 4800 / 570, -t 8 6830 / 870. qwen3.5-4b: -t 12
225 / 26.9, -t 8 261 / 38.3. Still 2.2x apart.

## Where the rest went: idle spinners on fast cores

Per-job wall time by function (`PN_POOL_STATS`, named with llvm-nm), armlet
bench lfm2.5-230m, dealt, unpinned, us a run:

| job | -t 2 | -t 8 |
|---|---:|---:|
| mm_worker, decode | 97-100 (decode-only run) | 148-151 (4 readers) |
| sk_worker (head sketch) | 1643-1685 | 1930-2068 (4 workers) |
| par_worker | 138 | 146-154 |
| attn_worker | 150 | 148-162 |

A job on four of eight workers runs on whichever cores those four were last
put, and the four it left out spin on theirs, the A76s included. Giving every
job every thread (`PN_GEMV_THREADS=8`) was the best unpinned -t 8: 61.7.
Pinning only the main thread to an A76 (`PN_PIN_MAIN=7`, temporary) changed
nothing: 50.7 / 52.2 pinned against 49-55. A shorter spin (0.05 and 0.2 ms
against 1) cost: 55-56 against 60.8, so the spinning A55s are not a power
problem and parking costs more than spinning.

Pinned worker k to the k-th fastest core (`PN_PIN_ORDER=7,6,0,1,2,3,4,5`,
temporary), quarters, three rounds, -t 8: readers 2 -> 53.0 51.0 50.8, 4 ->
57.7 55.7 55.1, 8 -> 62.6 61.9 62.1; prefill 305-316 (the box was warm; -t 2
read 65-68 in this state). A decode-only run (`pinfer MODEL Hi --raw -n 128
--temp 0`, 2-token prompt) tells a different story: -t 2 88.5, -t 8 pinned 2
readers 89.4, 8 readers 78.9, with mm_worker 97 us a call on both. The bench's
decode after a 512-token prompt on eight cores runs hot, and the bench's
attention runs over 512 positions on all eight threads; both separate it from
decode-only.

## Candidate 2 as a core order: calibrate and pin fastest first (kept)

At pool start every core is timed by the workers (eight FMA chains, least of
five, two passes walking the cores from both ends). Cores more than
PN_CAL_UNEQUAL slower than the fastest are slow; if both passes name the same
nonempty slow set, worker k is pinned to the k-th fastest core, else the
workers unpin and the board runs as before.

- The threshold: WSL2 on the 9950X named 4-5 of 16 equal cores 1.5-2x slower in
  one pass, a different set each run (Hyper-V borrows vCPUs), and the pins that
  followed cost smollm2-135m 5-10% of decode (298-325 against 340-355). Two
  passes agreeing was the fix; with it 1.5 and then 1.3 both left the 9950X
  unpinned on every run (its passes disagree or find nothing).
- 1.3 rather than 1.5 because the Spark's X925/A725 pair measures 1.39 on the
  loop (0.410 vs 0.570 ms), and its `cpu_capacity` says 1.40 too; at 1.5 the
  Spark stayed unpinned and decoded lfm2.5-230m at 312 on 20 threads against
  570 on 10.
- What the loop finds: armlet 0.667 vs 1.352 ms (2.0x; the real kernels are
  4.4x apart on adds), Rock Pi 1.74 vs 3.18 (1.8x), Spark 1.39x, 9950X 1.04x
  with noise to 1.3x in one pass, Mac: nothing to pin to, not measured.

armlet, calibrated and pinned (2 fast of 8), per-taker pieces 1/2 on the
A76s and 1/5 on the A55s, three rounds, -t 8: readers 2 -> 67.9 60.5 59.5,
4 (the default) -> 65.7 63.6 63.3, 8 -> 59.5 62.2 58.7; prefill 338-364;
-t 2 68.1 / 362.

## armlet, final tree, five files

Base and final exe, one run each in this order, prefill / decode; `-t 8` is
the default. The final exe calibrates (2 fast of 8, pinned, pieces 1/2 and
1/5) and probes the reader count on the first token (what it chose in
brackets). The box warms over the run; new -t 2 ran last on every file.

| file | base -t 8 | base -t 2 | new -t 8 | new -t 2 |
|---|---|---|---|---|
| lfm2.5-230m | 249.0 / 36.6 | 270.6 / 68.8 | 380.9 / 58.8 [8] | 265.2 / 68.3 |
| smollm2-135m | 261.2 / 37.0 | 287.8 / 68.5 | 401.3 / 56.9 [4] | 277.9 / 63.6 |
| qwen3.5-0.8b | 56.5 / 6.2 | 64.4 / 14.8 | 86.9 / 14.1 [8] | 63.2 / 14.4 |
| llama-3.2-1b | 44.3 / 6.5 | 35.9 / 10.5 | 65.3 / 11.7 [4] | 45.9 / 12.4 |
| qwen3.5-2b | 37.7 / 2.6 | 30.3 / 7.5 | 44.2 / 6.0 [8] | 21.3 / 6.3 |

Decode on the default is 1.6-2.3x the old default and 85-100% of -t 2 (the
2b excepted, 80%, with the box hot by then: its new -t 2 also read under
base -t 2). Prefill on the default is 1.2-1.5x -t 2's. The three rounds above
with four readers (63.3-65.7) suggest the probe's choice of eight on
lfm2.5-230m cost a few percent here; sixteen matmuls both ways is a thin
sample on a box whose two states differ by 10%.

## The piece fraction follows the measured speed

With one fraction for every worker set from the ratio (fifths on armlet), the
A76s stole an A55's tail in fifths too and a decode matmul took 148 us a call
against 97 on the A76s alone. So the fraction is the taker's: a worker on a
core r times slower takes 1/(2r) of what is left, 2 to 16.

Mac (no pinning, so one fraction for all; `PN_DEAL_FRAC`, temporary),
qwen3.5-4b, all threads reading, prefill / decode:

| frac | -t 9 | -t 12 | -t 8 |
|---:|---|---|---|
| 2 | 209.5 / 59.2 | 232.4 / 50.2 | 250.4 / 65.4 |
| 4 | 229.4 / 61.0 | 224.7 / 49.5 | 234.8 / 60.3 |
| 8 | 234.8 / 55.1 | 239.8 / 45.0 | 240.1 / 58.2 |
| 16 | 240.7 / 48.9 | 241.7 / 38.9 | 241.7 / 54.9 |

Sixteenths bring nine threads' prefill level with eight (one efficiency
core's first piece no longer paces) and cost eight threads' decode 16%: the
fraction has to follow the core, which without pinning it cannot on macOS.

## macOS: the performance cores

Interleaved rounds, qwen3.5-4b, all threads reading, decode / prefill:
-t 8 69.9 / 282, 62.7 / 238, 61.1 / 236; -t 9 59.4 / 210, 53.4 / 202, 53.6 /
204; -t 12 52.5 / 231, 45.1 / 220, 53.4 / 224. One efficiency-core worker
costs 12-15% of decode and 15-25% of prefill, and macOS offers no affinity
to keep it off or to give it its own fraction for long. `pn_os_cores` returns
`hw.perflevel0.physicalcpu` there (8). This is the one place a core class is
read from the OS, because the measured mechanism cannot be applied.

Mac, final tree, default (8 threads, 8 readers): lfm2.5-230m 6649 / 990,
qwen3.5-0.8b 1656 / 249, llama-3.2-1b 1058 / 232, qwen3.5-2b 719 / 120.5,
qwen3.5-4b 259 / 68.2. Base default (12 threads, 6 readers): 2705 / 416 on
lfm2.5-230m; dealt at -t 12: 225 / 26.9 on the 4b.

## The reader count, measured on the matmul (kept; a backend-policy finding)

neon-dp's two-of-n readers come from a Pi 5 whose one A76 streams 13.1 of
13.4 GB/s. On the Mac at -t 8: lfm2.5-230m 533 / 842 / 957 decode on 2 / 4 /
8 readers; qwen3.5-2b 61.6-66.7 on 4, 109.2-113.6 on 8; qwen3.5-4b 38.3 on 4,
69.9 on 8. A streaming probe (32 MB, 4 against 8 threads) read 183-249 against
203-268 GB/s over four runs and picked 8 on one file of three: the buffer
sat in the system cache, and the dot rate, not DRAM, is what runs out. So the
first sixteen decode matmuls of a process run twice, on the backend's count
and on the whole pool, the order alternating, and the pool is kept if 5%
faster. The rows are dealt, so both passes write the same bits; the bench's
`readers` line now prints after decode, when it is known.

Where it lands: Mac 8 of 8 on all five files above. Spark 10 of 20 (the
policy), -t 10: 10 of 10 kept 5 on lfm2.5-230m in one run (`membw` there:
36.9 GB/s at one thread, 60 at two, 88 at four, 100 at six, 104-106 from ten
up; the policy is right there). 9950X: policy is already the pool. Pi 5: 2
(the probe runs 2 against 4; 4 lost 8% in the backend's own measurement).

## Rejected: decode's small jobs on the fast workers only

`PN_DEC_FAST=1` (temporary): at T = 1 the attention and any `pn_parallel_for`
under 16 x PN_PAR_MIN ran on the fast workers. armlet, -t 8, three rounds
off / on: decode 59.5 65.2 59.3 / 60.2 63.1 64.7, prefill 390 362 362 / 371
346 349. Within the spread on decode and -4% on prefill (the work bound caught
prefill jobs too). Not kept.

## Spark (GB10), final tree

Default is 20 threads; the calibration pins 10 fast of 20, pieces 1/2 on the
X925s and 1/3 on the A725s. New default / new -t 10 / base default / base
-t 10, prefill / decode:

| file | new -t 20 | new -t 10 | base -t 20 | base -t 10 |
|---|---|---|---|---|
| lfm2.5-230m | 5470 / 554 | 6411 / 585 | 4046 / 442 | 4112 / 577 |
| qwen3.5-0.8b | 1608 / 117.9 | 1698 / 148.3 | 670 / 48.5 | 1612 / 133.1 |
| llama-3.2-1b | 1195 / 114.1 | 1192 / 122.0 | 609 / 97.2 | 1074 / 84.4 |
| qwen3.5-2b | 834 / 59.1 | 810 / 67.2 | 439 / 43.0 | 777 / 57.3 |

The first Spark run was taken while 45 GB of models were still rsyncing into
it and is not in this table. The A725s still cost 5-20% of decode at -t 20
against the X925s alone; the pool's 20-thread barrier is 2.05 us against the
9950X's 1.5.

## Rock Pi (RK3399), final tree

Calibration: cpus 0-3 3.18 ms, 4-5 1.74 (1.8x), pinned 2 fast of 6, pieces
1/2 and 1/4. Default -t 6, dealt but before the matmul probe (readers 6 of 6
from the streaming probe): lfm2.5-230m 129.8 / 24.3 against base 45.2 / 19.6
and the A72 pair's 79.0 / 22.5; qwen3.5-0.8b 27.2 / 6.0 against 14.1 / 3.9
and 16.8 / 3.7. `tests/poolbench 6`: barrier 2.76 us, equal shares 1.06 ms on
an A72 and 3.47 on an A53. The 4.4 kernel exposes `core_id` and
`physical_package_id` (0-3 / 0-1 on package 1), which is all the pinning
needs; nothing here looked like a kernel artefact, but the governor is
"interactive" and `-mtune=native` tuned for whichever core ran gcc, both
worth a re-measure on bookworm.

## The Windows SmolLM2 anomaly (fixed, in core)

9950X, smollm2-135m, 16 threads: the win_x64 .exe decoded at 136-141 against
312-345 native; prefill 8980-9400 against 9313-9970. Not the pool: poolbench
on the .exe is 1.7-2.7 us a barrier against 1.6 native. By job,
`attn_decode_worker` was 170 us a call on Windows against 18 native, the
matmuls equal (13.2 vs 13.9); at -t 2 and -t 4 the two binaries match
(277-287 vs 285), and a native clang build is as fast as gcc (17 us), so it is
Windows at sixteen threads. `pn_alloc` is calloc there, 16 bytes aligned
(core/os_win.c says why); the decode attention writes its output in
sixteen-float slices, one thread a slice, and from a 16-byte base every slice
shares a line with its neighbours' over all 512 positions. Aligning the
activation buffers and the score slabs to a line in pn_ctx_new: 365-370
tok/s, attn_decode_worker 13.6-14.1 us. (Aligning the scores alone changed
nothing: 138-141.)

## Regressions on the homogeneous boards, final tree

Single runs, base / new, prefill / decode. N95 (4 Gracemont, -t 4):
smollm2-135m 754 / 78.3 -> 728 / 91.7; qwen3.5-0.8b 138.7 / 25.6 -> 139.0 /
25.8; llama-3.2-1b 99.2 / 20.4 -> 100.0 / 20.6. LENNY (8840HS, -t 8):
smollm2-135m 3356 / 195.5 and 3557 / 191.3 -> 4590 / 253.7 and 4471 / 250.3;
qwen3.5-0.8b 1006 / 70.7 -> 1027 / 72.6; llama-3.2-1b 599 / 57.8 -> 723 / 62.6.
Pi 5 (climb.sh, medians of 3, base / final): qwen3.5-0.8b 196.1 / 18.2 ->
194.9 / 17.9; llama-3.2-1b 128.0 / 14.9 -> 129.0 / 14.9; lfm2.5-1.2b 142.9 /
17.5 -> 142.4 / 17.5. The 0.8b's decode sits at the edge of its spread
(18.1-18.3 before, 17.8-17.9 after) where the alternating A/B above read
level; the final tree also times sixteen matmuls twice in the first token.
9950X smollm2-135m: 7335 / 344.8 -> 9993 / 354.2.

## 2026-10-17, later: the user's hand on the pool

Two escape hatches for a board the calibration misjudges, neither a setting
a user should need:

- The process's cpu mask is respected. `pn_os_core_cpus` (and so
  `pn_os_cores`, which sizes the pool) counts only cores with a cpu the
  process may run on - `taskset` on Linux (sched_getaffinity), `start
  /affinity` on Windows (GetProcessAffinityMask); macOS has no mask. Timing
  and pinning stay inside it, and unpinning returns to it rather than to
  every cpu (sched_setaffinity to a cpu outside the mask fails with EINVAL
  and the worker stays where it was, so before this the timings and pins
  under taskset were wrong). 9950X under WSL2, `PN_POOL_STATS=1 taskset -c
  0-7 ./pinfer bench smollm2-135m.pnf`: before, 16 cores timed and 16
  threads started; after, cpus 0-7 are four cores' SMT pairs, so 4 cores
  timed and `-t 4`; `taskset -c 0,2,4,6,8,10,12,14` gives 8 cores timed, 8
  threads, each on its own core.
- `PN_POOL_PIN=0` treats the cores as equal and never pins; `PN_POOL_PIN=1`
  pins fastest first whatever the 1.3x threshold and the two-pass agreement
  say. Unset, the behaviour is unchanged.

The PN_POOL_STATS table names its jobs (matmul, one column; attention by
position; head sketch; ...) instead of printing function pointers, and the
cores line prints each pass's timings with that pass's slow count, so the
verdict can be read off the line (a 9950X line had read "7 slow, passes
disagree" over min-of-both timings none of which was 1.3x the fastest).

## 2026-10-18: a throttled homogeneous chip reads as unequal (evo1)

Ryzen AI Max+ 395 (Strix Halo, 16 Zen 5 cores, two CCXs of eight; Ubuntu,
amd-pstate EPP balance_performance), tree 2b3ea2a, avx2. The first run after
`make -j32` on a box that had just finished ten minutes of all-core
benchmarking read

    pool: 8 fast of 16, pinned fastest first, pieces 1/2..1/3

and the same file two minutes later, twice:

    pool: pass 1 cpu0 0.453 ... cpu7 0.453 cpu8 0.458 ... cpu15 0.458 ms; 0 slow
    pool: pass 2 ... 0 slow
    pool: passes agree
    pool: 16 fast of 16, not pinned, pieces 1/2..1/2

The cores are equal (0.447-0.481 ms across both passes, both runs, the two
CCXs 1% apart). What the first run timed was a chip whose clocks had been
pulled down unevenly by its power limit: right after the earlier bench
`/proc/cpuinfo` showed cores from 1.6 to 4.9 GHz, and one CCX stays throttled
for longer than the two passes take, so both passes agreed on it. The
two-pass rule catches a core another process borrows for a moment; it does
not catch a limit that holds for seconds. Cost of the false verdict: eight
"fast" workers pinned and eight taking thirds, and the dealing absorbs most
of that; not measured against the equal run here, since the box was no
longer in that state. Lead, not taken: re-rank from the per-thread job times
the pool already keeps, which is a running measurement and free, so a
verdict made on a hot chip is revised once the chip is not. Same box: prefill
fell 30-50% between a first and a second round of five files ten minutes
apart (llama-3.2-1b 1786 -> 885, qwen3.5-9b 193 -> 140 tok/s) while decode
held within 2%; EPP performance against balance_performance changed nothing
in either, and the CPU-side membw ceiling is ~120 GB/s of the 256 the part
is rated for (8 readers; the GPU has the rest).

## 2026-10-18: decode's two thread counts, chosen on the token

Base is main at 6348a13 (the reader probe: the first sixteen decode matmuls
run twice, on the backend's count and on the pool, the pool kept if 5%
faster). The gap it left, base default against the best `-t`, decode tok/s:
storage1 (i9-12900HK, 6 P + 8 E, Ubuntu, avx2, pool 14, calibration pins 6
fast of 14) smollm2-135m 182 against 220 on `-t 6`; Spark qwen3.5-0.8b 118
against 148 on `-t 10`; armlet lfm2.5-230m 55 against 68 on `-t 2`; the
9950X smollm2-135m 326 on sixteen against 339 under `taskset -c 0-7`. Why
the probe missed it: on avx2 the backend's count is the pool, so it had
nothing to compare; and it sized only the matmul readers, while decode's
attention, elementwise and head jobs ran on every worker regardless.

All A/B cells below are alternating runs of the two or three binaries on
the same box (`pinfer bench --no-warm`), five runs a cell unless noted,
medians with the range in brackets. "Base" is 6348a13 built on that box.

### Where a 14-thread pool loses to six (storage1, smollm2-135m)

Forced counts on the tree before any probe change, decode medians: `-t 6`
222.8; readers 6 and width 6 on fourteen threads (`PN_GEMV_THREADS=6
PN_DECODE_THREADS=6`) 199.4; readers 14, width 6: 197.9. Decode-only
(`PN_BENCH_PP=8 PN_BENCH_TG=128`): 224 against 253 on `-t 6`, 228 forced.
So neither count is what makes six threads faster: with both at six, the
eight E-core workers sit out every job and spin on the generation word, and
that costs the six P-cores 10%. Parked instead (pn_pool_set_active: a worker
in neither count sleeps on its own condvar until a job asks for it, which
pn_pool_run_named does by itself when one does), the same forced counts read
212-218. Per job at the default against `-t 6` (PN_POOL_STATS, us a run):
matmul 18.2 against 17.6, attention by position 23.2 against 20.1; the
parallel for/ew lines are prefill's (smollm2's 576-wide elementwise steps
are under PN_PAR_MIN at T = 1).

### The barrier counts only the job's workers

The generation word now carries the job's worker count in its low byte,
(count << 8) | nact, so a worker reads from one load whether it is in the
job, and one that is not never touches the done counter. tests/poolbench,
an empty job on all workers against one on two of them, us: 9950X (16) 2.1 /
0.67-0.90; storage1 (14) 2.2 / 0.85-0.89; Spark (20) 2.4 / 0.98; Pi 5 (4)
0.60 / 0.38. The count has to travel in the word: a worker the job leaves
out is not waited for, so the next job's fields can be in place by the time
it looks.

### Rejected: the matmul as the measurement (candidate a)

The readers probe over {backend, pool, fast}, each probe matmul run once per
candidate (16 matmuls, the order rotating). storage1 smollm2-135m, verdict
and the run's decode: readers 14 in 3 runs of 5 (195-200 tok/s), 6 in 2
(213-218); the sums disagreed with themselves (14: 0.90 ms against 6: 1.20
in one run, 1.92 against 1.16 in the next). armlet lfm2.5-230m: 4 readers
8.99 ms, 8: 18.66, 2: 9.22 -> 4, while over the run a 4-reader matmul took
189 us against 142 on 2 (forced, PN_POOL_STATS). Two things wrong with it: a
re-run of a small matrix is cache-resident (lfm2.5-230m's matrices are
under 1 MB, and more cores have more L2), so it measures the wrong memory;
and what a count costs is paid by the other jobs of the token, which a
matmul cannot see.

### Rejected: the width probed alone on its own jobs (candidate b, first form)

Four tokens each way, timing only the attention and pn_parallel_* jobs:
Spark qwen3.5-0.8b 20: 4.34 ms, 10: 1.94 -> 10, right; armlet lfm2.5-230m
8: 3.32 ms, 2: 3.53 -> 8 and then 8: 4.81, 2: 3.67 -> 2 in the next run,
while the whole tokens read 69.0 / 67.8 and 74.3 / 68.3 ms both times in
favour of 2. The job time misses what the width does to the rest of the
token (which cores spin); the token time does not.

### Rejected: the T = 1 matmuls that are not int8 on the whole pool

On the Spark, qwen3.5-0.8b has 72 such calls a token (`matmul, one column
nact 20` in the stats) and each woke the ten parked A725s, which then spun
to the end of the token: the int8 matmuls took 31.5 us a call on ten
readers of twenty against 25.6 on `-t 10`, every other job equal. One
column is a stream whatever its type, so every T = 1 matmul takes the
readers.

### Kept: one probe over pairs of (readers, width), timed on tokens

Every decode token runs under a pair: the backend's readers on the whole
pool (what the tree did before), the whole pool for both, or the fast cores
(pn_pool_fast) for both, without repeats; equal cores leave one or two
pairs. Rounds: each pair still in gets one token, forward then reversed, a
pair more than 1.25x behind the round's best is out; after four rounds or
with one left, least total wins, a tie within 5% going to the pair with
fewer busy workers, then to the earlier pair. Nothing runs twice, so the
first token costs nothing extra (it had sixteen re-run matmuls): Pi 5
qwen3.5-0.8b `PN_BENCH_TG=1`, five runs, base 17.3 -> new 17.9 tok/s; Spark
127.9 -> 135.7; storage1 smollm2-135m 173.8 -> 170.7 (ranges 177.3 /
177.6). Workers in neither count sleep through the token. The head's
sketch takes the readers (pn_k_sketch_threads(readers, busy); neon keeps its
A72 rule as readers + readers/2, A53 all): M4 Pro qwen3.5-0.8b sketch 368
us a call on eight against 711-724 on the backend's four; Rock Pi
lfm2.5-230m 5070 on six against 6313 on four.

The tie rule, from storage1 smollm2-135m: the probe reads 6/6 within 2% of
14/6 (18.0-18.1 against 18.4-18.7 ms over four tokens, three runs, the
six-pair form), and over sixty-four tokens 6/6 is 8% ahead (216-220 against
199-203). Fewer busy cores for the same time is clock the chip pays back
over longer than a probe token; a probe that alternates pairs every token
never sees it, so the rule leans its way.

The six-pair form (readers from {backend, pool, fast} x width from {pool,
fast}) was probed on storage1, the Spark, the Mac, armlet and the Rock Pi
and a mixed pair never won: storage1 14/6 18.5 against 6/6 18.1 ms; Spark
qwen3.5-0.8b 10/20 30.3, 20/10 29.4 against 10/10 27.0; Rock Pi
lfm2.5-230m 6/2 171 against 6/6 164, 2/6 236 against 2/2 239. On the Rock Pi
each losing pair cost a token at 1.3-1.7x (four of them: lfm2.5-230m 21.5
against base 23.1, qwen3.5-0.8b 4.4 against 5.3 over the 64-token bench),
so the list is the three pairs above.

Probe verdicts, PN_POOL_STATS, ms summed over the tokens each pair ran:

- storage1 smollm2-135m: 14/14 21.6, 6/6 18.6 -> 6/6 (five A/B runs: 6/6
  each time; qwen3.5-0.8b 6/6 in 4 of 5, llama-3.2-1b 14/14 in 3 of 5,
  qwen3.5-4b 14/14 in 3 of 5).
- Spark lfm2.5-230m: 10/20 7.7 (out after round 1), 20/20 4.7 (out), 10/10
  6.9 -> 10/10; qwen3.5-0.8b 10/20 29.2, 20/20 32.4, 10/10 27.1 -> 10/10.
  10/10 in every run of the four files.
- Mac lfm2.5-230m 4/8 4.7, 8/8 4.0 -> 8/8; qwen3.5-0.8b 4/8 6.7 (out after
  one round), 8/8 4.1 -> 8/8.
- Rock Pi lfm2.5-230m: 3/6 98 (out), 6/6 180, 2/2 193 -> 6/6; qwen3.5-0.8b
  3/6 233 (out), 6/6 161, 2/2 251 (out) -> 6/6 after one round.
- Pi 5: 2/4 against 4/4, 2/4 every run (the probe runs at 4/4 for up to four
  tokens, 8% slower each on the 0.8b).

### Final tree, by board

storage1 (i9-12900HK, 6 P + 8 E, avx2), prefill / decode:

| file | base | new default | new `-t 6` |
|---|---|---|---|
| smollm2-135m | 3183 / 177.5 [177-181] | 3290 / 217.1 [217-221] | 3571 / 221.1 [221-223] |
| qwen3.5-0.8b | 614 / 55.3 [55-58] | 615 / 57.3 [55-60] | 728 / 58.4 [58-62] |
| llama-3.2-1b | 479 / 48.6 [49-49] | 493 / 48.1 [48-49] | 457 / 45.0 [45-47] |
| qwen3.5-4b | 131 / 14.7 [15-15] | 133 / 14.3 [14.2-14.6] | 134 / 14.8 [14.8] |

The 4b's 14.3 is the probe's eight tokens (6/6 reads half the bandwidth of
a 3 GB file; two runs of five kept 6/6 at 14.2-14.3, the others 14/14 at
14.6).

Spark (GB10, 10 X925 + 10 A725, neon-dp):

| file | base | new default | new `-t 10` |
|---|---|---|---|
| lfm2.5-230m | 5697 / 454.1 [454-559] | 6135 / 581.5 [570-584] | 6427 / 581.2 [581-592] |
| qwen3.5-0.8b | 1634 / 130.2 [130-131] | 1570 / 145.0 [143-146] | 1744 / 146.4 [146-148] |
| llama-3.2-1b | 1169 / 113.3 [113-114] | 1185 / 122.0 [120-123] | 1157 / 122.2 [122-123] |
| qwen3.5-2b | 791 / 62.7 [63-66] | 827 / 66.7 [65-67] | 791 / 66.6 [67-67] |

Mac mini (M4 Pro, 8 P-cores, no pinning; three runs):

| file | base | new default |
|---|---|---|
| lfm2.5-230m | 6791 / 935.0 [935-954] | 6862 / 935.9 [934-936] |
| qwen3.5-0.8b | 1640 / 228.3 [228-251] | 1636 / 246.9 [247-247] |
| qwen3.5-2b | 643 / 108.5 [108-114] | 637 / 108.0 [108-111] |
| qwen3.5-4b | 233 / 59.6 [60-64] | 237 / 63.0 [63-63] |

An earlier build without the drop rule spent four tokens on 4/8 and read
230-238 on the 0.8b against the base's 245-249.

Pi 5 (4 A76, neon-dp; tests/climb.sh medians of 3, base from the sections
above): qwen3.5-0.8b 194.9 / 17.9 -> 195.9 / 17.8; llama-3.2-1b 129.0 /
14.9 -> 130.4 / 14.8; lfm2.5-1.2b 142.4 / 17.5 -> 143.0 / 17.5. Five
alternating pairs base / new on the same board: 17.9 / 17.9, 14.9 / 14.9,
17.5 / 17.7.

Rock Pi (RK3399, 2 A72 + 4 A53, neon, gcc 9; three runs): lfm2.5-230m 109 /
24.2 [24.2] -> 110 / 23.6 [23.6-23.8]; qwen3.5-0.8b 22.6 / 5.4 [5.4-5.5] -> 23.0 / 5.2 [5.2-5.3]. The
difference is the probe's tokens (two losing pairs at 1.3-1.6x in a
64-token bench).

armlet (Snapdragon 7c, 2 A76 + 6 A55, Windows arm64; the box ran its own
services at 99-100% load from the second file on and every configuration
halved, so one file stands): lfm2.5-230m, three rounds, base / new default
/ new `-t 2`: 39.5 / 63.0 / 62.0; 53.7 / 62.7 / 68.8; 50.6 / 57.0 / 66.2.
The new default picked 2/2 each time (base's run-to-run 39-54 is the box).
Forced on the earlier tree, one round each, lfm2.5-230m: readers 2 width 2
64.0, `-t 2` 61.6, readers 4 width 2 56.2, readers 2 width 8 55.5, readers 8
width 2 53.5; per matmul 142 us on two readers, 189 on four, 167 on eight.

9950X (16 equal cores, WSL2): equal cores leave one pair (16/16), so
nothing changes but the barrier; another job held the box at a load of
40-60 for the whole session and no decode number from it is worth writing
down.

### Rejected: half the pool on equal cores (candidate c)

Pi 5, forced `PN_GEMV_THREADS=2 PN_DECODE_THREADS=2` against the default
(2/4), three runs, decode medians: qwen3.5-0.8b 17.8 against 18.0;
llama-3.2-1b 14.9 against 14.8; lfm2.5-1.2b 17.5 against 17.5. Nothing to
win there, and a probe of it would cost every file up to four tokens.
The 9950X's 339 against 326 (4%) was not re-measured for the same reason;
a candidate for it would be the pool's half for both counts.

### Leads, not taken

- Prefill is slower on the whole pool than on the fast cores on both
  big.LITTLE boxes: storage1 smollm2-135m 3290 against 3571 tok/s on `-t 6`,
  qwen3.5-0.8b 615 against 728; Spark lfm2.5-230m 6135 against 6427,
  qwen3.5-0.8b 1570 against 1744. The same measurement would size a prefill
  width; not done here, where the question was decode.
- The probe's tokens are inside the 64 the bench times, so a bench pays for
  the losing pairs (2-3% on the Rock Pi and the 4b on storage1) that a
  longer answer does not.
- The calibration on armlet named 8 fast of 8 in one run of about ten
  (passes agreeing on nothing to pin), which leaves that run with one pair
  and the old numbers; the Rock Pi did the same once. A verdict revised
  from the per-thread job times the pool keeps (the evo1 lead above) would
  catch both.

### armlet, once the box was quiet (later the same day)

Three alternating rounds a file on the final tree (the three-pair probe),
base / new default / new `-t 2`, prefill / decode; the box's load was 2%
before and 7% after.

| file | base | new default | new `-t 2` |
|---|---|---|---|
| lfm2.5-230m | 387 / 63.3 [58.5-64.3] | 397 / 68.5 [68.1-69.5] (2/2 x3) | 293 / 70.0 [69.1-70.1] |
| smollm2-135m | 483 / 57.4 [57.0-62.9] | 481 / 68.1 [68.0-69.6] (2/2 x3) | 390 / 69.3 [68.9-70.3] |
| qwen3.5-0.8b | 101 / 14.2 [14.0-14.6] | 98.7 / 15.2 [15.2-17.5] (2/2 x3) | 68.6 / 15.1 [14.1-17.5] |
| llama-3.2-1b | 63.2 / 10.5 [10.4-11.7] | 55.6 / 10.9 [9.8-11.1] (2/2, 4/8, 8/8) | 27.1 / 10.2 [8.8-10.8] |
| qwen3.5-2b | 44.3 / 6.1 [6.0-6.2] | 29.4 / 5.7 [5.6-5.7] (8/8 x3) | 26.8 / 7.2 [6.0-7.2] |

The small files reach 98% of `-t 2` and keep the eight-thread prefill. The
2b is the one the probe gets wrong here: it picks 8/8 every run and decodes
at 5.7 against 7.2 on two threads. Its 512-token prefill is 17 s on eight
cores before the probe runs, and the box runs hot; `-t 2`'s prefill is 20 s
on two. Not separated here (the box was available for one quiet pass).

## 2026-10-19: the verdict, kept running

Base is main at 0aa6539. Its start-up timing (two passes of the FMA loop,
1.3x, the passes agreeing) is the verdict for the life of the process. How
often it was wrong, measured on the base before any change here:

- evo1 (Ryzen AI Max+ 395, 16 Zen 5, Ubuntu, amd-pstate EPP
  balance_performance, gcc 13.3, avx2), llama-3.2-1b, `bench` back to back
  for 25 minutes (Tctl 60-62 C, cores 1.3-5.1 GHz): "8 fast of 16" in 186
  of 280 runs (66%). The loop read CCX1 1.44x slow (0.458 against 0.319 ms)
  where the prompt's matmuls read it at 0.91-0.97 of CCX0. Decode 64
  tokens, 608.4 ms median under the false split against 599.0 in the runs
  that started equal (1.5%).
- the Rock Pi (RK3399, "interactive" governor), smollm2-135m, 30 s idle
  before each start: "6 fast of 6" in 1 of 20 (pass 2 had the A72s at 2.6 ms
  against 1.556 in pass 1). Back to back, 0 of 20.
- armlet (7c, Windows 11): 0 of 20 with 60 s idle before each start and 0
  of 10 from a fresh copy of the exe; earlier in the day 1 of 51 on a quiet
  box (the session's first start, after hours idle: the A76s read 1.24 and
  1.64 ms against 0.667) and 4 of 15 while the box ran its own services.
- storage1 (i9-12900HK, 6 P + 8 E): "14 fast of 14" in 1 start of 20.

A wrong "all equal" costs what the unpinned pool costs, the base with
`PN_POOL_PIN=0` against the base (tables below): armlet lfm2.5-230m decode
58.3 against 65.8 tok/s and qwen3.5-0.8b 13.3 against 17.3; storage1
smollm2-135m 187 against 220. On the Rock Pi it costs nothing measurable
(23.2-23.6 either way), Linux keeping the busy threads on the A72s itself.

### Kept: the prompt's matmuls rank the cores, and the verdict follows them

core/pool.c, "the running verdict". A prompt chunk's matmul (T >= 16,
pn_pool_run_measured) is the measurement: each worker counts the rows the
dealing gave it and its time, rows / ms against the job's rate weighted by
the known speeds is a reading of its core's speed, the first reading
replaces the loop's number and later ones move it with a time constant of
50 ms of measured work. Pinned, a worker's core is its pin; unpinned, it is
the core the OS reports before and after (pn_os_cpu_now, an SMT sibling
named as its core; sched_getcpu costs 134 ns on an A53 and 226 on an A72,
getcpu.c on the Rock Pi). A worker that moved is no reading, nor are two
workers that shared a core. A core turns slow at 1.3x, back within 1.15x,
and a new verdict is taken once the speeds have pointed to it in 64
measured jobs in a row spanning 200 ms. A new verdict re-pins, resets the
fast count and the slow cores' pieces, and bumps a counter that sends
decode's pair probe round again (core/forward.c, dec_begin).

Speeds the jobs read against the loop's, fastest core = 1 (PN_POOL_STATS):

| board | loop | prompt matmuls |
|---|---|---|
| armlet, A55 / A76 | 0.49 | 0.24-0.27 (lfm2.5-230m), 0.15-0.16 (qwen3.5-0.8b) |
| storage1, E / P | 0.60-0.75 | 0.26-0.29 (smollm2-135m, qwen3.5-0.8b) |
| Rock Pi, A53 / A72 | 0.49-0.69 | 0.41-0.45 pinned (smollm2-135m); 0.61-0.78 unpinned |
| evo1, CCX1 / CCX0, started split | 0.69 | 0.91-0.97 |
| 9950X under WSL2, other jobs at load 3-15 | 0.92-1.00 | 0.63-1.00, a different set each run |

The Rock Pi's unpinned readings sit near the line: on a 72 C board whose
A72s were throttling, lfm2.5-230m started "6 fast of 6" in 3 of 3 runs
(the loop's A53s at 2.26 ms against A72s throttled toward 1.8) and the jobs
read the A53s at 0.73-0.78, revising to "2 fast of 6" in two runs of three
and not in the third or in three forced equal starts. Decode was 23.2-23.5
in every one of those cells, pinned or not.

Pieces: a core the verdict calls slow takes 1/(2/speed) of what is left, as
before, from its job speed; a core it calls fast takes halves whatever its
running speed reads (the loop's 1.04 on a fast core had given it thirds
through the +0.999 rounding). On armlet the A55s' pieces went from 1/5
(loop) to 1/8-1/9 (lfm2.5-230m) and 1/14 (qwen3.5-0.8b).

`bench` runs decode's probe tokens untimed before its 64, at most 16 (and
again before the prose line if the pool revised in between), and prints how
many: they are a once-a-process cost the 64 had been paying (2.5-4% of the
Rock Pi's decode line, 2026-10-18 above).

Output: logits hashes identical to the base on the desktop (avx2) and the
Rock Pi (neon) across `-t` 1, 2, 3 and the default, with `PN_POOL_PIN=0/1`,
and with `PN_RANK_SHUFFLE=1`, a test-only env that sets a different verdict
after every measured job (hundreds of re-pins and re-piecings a run);
tests/detcheck.py now cycles plain / shuffle / `-t 2` / shuffle `-t 3`.
`PN_RANK_EQUAL_START=1` (test-only) starts from "every core equal", which
is the wrong start to correct on demand.

### Rejected: the jobs as the trigger, the loop as the judge

The first form timed the cores again (both passes) when the jobs had read a
different verdict for 50-100 ms of measured work, and took what the passes
agreed on, backing off twice as long each time they kept the old one: the
two passes being what had kept WSL2's borrowed vCPUs from becoming pins. On
evo1 it worked: in two soaks (161 and 108 runs a binary, alternating with
the base) every decode ran under "16 fast of 16", 592.5 and 593.5 ms
against the base's 607.1 and 606.8. On armlet with the box's services busy
it did not: four runs that started at "8 fast of 8" read the A76s far
ahead in every matmul, and the loop called the cores equal five times
running in each (at 111, 303, 639, 1419 and 6062 ms); those runs decoded
smollm2-135m at 22-111 ms a token, and the one that the loop at last let
pin ran at 15.1 ms from the next token on. The loop has no vector width to
lose, so a big core whose clock comes down under load looks like a little
one to it long before it does to a matmul.

### Rejected: the hold as time alone, then as measured time

With the hold at 200 ms of measured work and no count of jobs, the Rock Pi
on qwen3.5-0.8b (a 23 tok/s prompt, a measured job of about 18 ms) read
one A72 at 0.73 for eleven jobs, went to "1 fast of 6" at 38.8 s and back
to "2 fast of 6" 300 ms later. With 64 jobs and 200 ms of measured work,
storage1 never revised a forced equal start on smollm2-135m (0 of 4,
decode 188 against 224), the E-cores reading 0.27-0.29 throughout: its
512-token prompt is 65 ms of measured matmuls, and the bench's two prompts
130. The span is now wall time from the first job that pointed to the new
verdict, every measured job since having pointed to it too: 4 of 4
revised, at 69 ms measured, which is in the bench's second prompt, so its
timed decode still ran on the wrong start (180.7), where a chat's
second turn runs on the revised one. qwen3.5-0.8b revises inside the first prompt either way
(4 of 4, at 214 ms).

### Rejected: an SMT pair read as a slow core

Unpinned on a cool evo1 (Tctl 30 C, 60 s idle before each start), the
version without the shared-core rule revised "16 fast of 16" to "15" or
"14 fast of 16" in 3 starts of 6, one or two cores reading 0.60-0.66 for
64 jobs, and back to 16 within a second: the OS had put two workers on one
core's siblings. Decode did not move (511.1-512.6 ms against the base's
515.8-518.3), but pins on an SMT chip under a hypervisor cost 5-10%
(2026-10-17 above), so two workers on one core are no reading now.

### A/B

Alternating rounds, base / new / base unpinned (`PN_POOL_PIN=0`, what the
base runs after a wrong "all equal") / new from a wrong start
(`PN_RANK_EQUAL_START=1`), `bench --no-warm --draft 0`, prefill / decode
tok/s medians with the decode range in brackets.

armlet, three rounds, the box at 1-2% busy after; the new binary is the
final tree but for the shared-core rule and the hold's span (neither
reaches a board without SMT whose prompts are seconds long):

| file | base | new | base-unpinned | new-eqstart |
|---|---|---|---|---|
| lfm2.5-230m | 370 / 65.8 [65.3-68.7] | 367 / 66.2 [66.0-69.9] | 309 / 58.3 [47.7-59.4] | 353 / 66.0 [64.1-66.9] (revised 3 of 3) |
| qwen3.5-0.8b | 108 / 17.3 [14.9-17.6] | 107 / 16.1 [15.3-17.9] | 103 / 13.3 [13.3-13.3] | 112 / 17.1 [15.5-17.8] (revised 3 of 3) |

The final tree, three more rounds: lfm2.5-230m base 376 / 68.4, new 388 /
67.9, from a wrong start 371 / 67.6 (revised 3 of 3, at 319-362 ms);
smollm2-135m 419 / 67.7, 425 / 67.7, 414 / 67.3 (3 of 3, at 254-266 ms).

Rock Pi, three rounds, same binary as armlet's first table, load average
3.5-5 from the runs themselves, 71-73 C:

| file | base | new | base-unpinned | new-eqstart |
|---|---|---|---|---|
| smollm2-135m | 108 / 23.6 [23.0-23.8] | 109 / 23.9 [23.7-24.5] | 106 / 23.6 [22.8-24.3] | 107 / 23.7 [23.6-23.8] (revised 3 of 3) |
| lfm2.5-230m | 105 / 23.2 [22.7-23.4] | 107 / 23.4 [22.6-23.8] (revised 2 of 3) | 106 / 23.2 [23.1-23.5] | 106 / 23.5 [23.5-23.5] |

storage1, final tree, four rounds, `PN_BENCH_TG=32`, load average 1.4
before and 8.2 after (the runs):

| file | base | new | base-unpinned | new-eqstart |
|---|---|---|---|---|
| smollm2-135m | 3282 / 220.4 [216.5-222.2] | 3253 / 221.3 [218.5-227.9] | 3410 / 187.1 [180.4-195.6] | 3513 / 180.7 [175.2-196.8] (revised 4 of 4) |
| qwen3.5-0.8b | 615 / 56.3 [55.4-60.5] | 644 / 55.8 [54.4-61.2] | 649 / 54.4 [52.8-55.8] | 646 / 57.0 [55.3-58.1] (revised 4 of 4) |

evo1 cool (Tctl 30 C, 60 s idle before each run, load average 0.0),
llama-3.2-1b, six rounds, decode 64 tokens in ms: base 517.7 [515.8-518.3],
new without the shared-core rule 512.2 [511.1-512.6], every run of both
starting "16 fast of 16"; prefill 316-357 against 318-349 ms. The soak that
puts its CCX1 behind is in the next entry.

No regression where the cores are equal and the start is right (an
earlier version, whose difference from the final one a right start does
not reach): Pi 5 (syl-demo, governor performance, lightdm stopped), five
rounds, base / new prefill / decode: qwen3.5-0.8b 195.4 / 17.9 against
195.8 / 18.2; llama-3.2-1b 131.0 / 15.1 against 131.4 / 15.2; lfm2.5-1.2b
143.1 / 17.7 against 142.6 / 17.8, no revision in any run.

### evo1, the soak, final verdict code

The same 25 minutes of back-to-back `bench` (llama-3.2-1b, Tctl 60-63 C,
alternating with the base; the tree as committed but for the hold's span,
which a 300 ms prompt of 2-3 ms jobs does not reach), 218 runs a binary:
the base ran its timed decode under "8 fast of 16" in 152 (70%); the new
one started there in 139 and was back to "16 fast of 16" by the end of
the run in all 139, and one run left at "15 fast of 16". Decode 64 tokens:
base 607.2 ms [516.5-617.2], new 592.5 [589.3-597.0]; prefill 1271 against
1283 tok/s. The revision lands in the bench's second prompt (median 2.1 s
into the run, 718 ms of measured jobs), after the timed decode: what the
base lost under the split was the losing probe token inside its 64 (8/8 at
18.7 ms against 16/16 at 10.9), which the untimed probe removes. Cool, 60 s
idle before each start, five rounds: base 518.4 [515.5-519.4], new 514.7
[513.2-515.3], no revision in any run (with the shared-core rule; 3 of 6
without it, above).

## 2026-10-19: the prompt's width, raced

On storage1 (i9-12900HK, 6 P + 8 E, pool 14, pinned "6 fast of 14") the
P-cores alone prefill some files faster than all fourteen cores. Forced
(`PN_PROMPT_THREADS`, an env that names the width outright), five
alternating rounds, prefill / decode tok/s, load average 0.04 before:

| file | 14 | 6 |
|---|---|---|
| smollm2-135m | 3278 / 219.7 | 3722 / 223.1 |
| qwen3.5-0.8b | 644 / 54.5 | 746 / 57.3 |
| llama-3.2-1b | 504 / 46.3 | 462 / 49.0 |
| qwen3.5-4b | 144 / 14.8 | 135 / 14.8 |

So it is the file's as well as the chip's, and the width is raced on the
prompt's own chunks (core/forward.c, "the prompt's width"): where the pool
has fast and slow cores, four full chunks A B B A, pool against fast
cores, either out after two if 1.25x behind, the fast cores kept only if
5% ahead; the process's first full chunk is not a lap (smollm2-135m's ran
at 41-44 ms where the next ran at 35); again after a new verdict. `bench`
runs the race untimed before its prefill, on the same ids carried on (an
earlier form restarted the prompt when it ran out, which put a pool lap at
position 0 and picked the pool for smollm2-135m), and prints the width
and how many chunks it raced on.

The pick, every run: storage1 6 for smollm2-135m and qwen3.5-0.8b, 14 for
llama-3.2-1b and qwen3.5-4b (20 of 20 right); the Rock Pi 6 of 6 and
armlet 8 of 8 on every file; the Pi 5 and evo1 have one width and no
race. Laps on storage1: smollm2-135m pool 34.6 + 43.7 ms against fast 34.5
+ 38.0; llama-3.2-1b 243.9 + 297.4 against 288.7 + 310.3.

storage1, five rounds, base (0aa6539) / part one (196ea26) / the race /
fast cores forced, load average 0.7 before and 10 after (the runs):

| file | base | running verdict | race | 6 forced |
|---|---|---|---|---|
| smollm2-135m | 3285 / 216.7 | 3259 / 221.4 | 3480 / 224.5 | 3733 / 220.7 |
| qwen3.5-0.8b | 619 / 56.9 | 647 / 56.6 | 744 / 59.8 | 754 / 59.2 |
| llama-3.2-1b | 494 / 48.3 | 507 / 46.2 | 510 / 49.4 | 466 / 49.5 |
| qwen3.5-4b | 134 / 14.6 | 144 / 14.8 | 144 / 14.8 | 135 / 14.8 |

smollm2-135m's timed prefill after the race reads 3480 where forced it
reads 3733, on the same width: the forced run's prefill is the first work
of the process and the race's follows five chunks of it, and on a chip
that spends a power budget the P-cores come to the timed prompt hot. Not
separated; qwen3.5-0.8b (744 against 754) and llama-3.2-1b (510 against
507) show little of it.

Where the pool wins, the race costs one lap on the fast cores, once a
process: the Rock Pi smollm2-135m 791 ms against 455 on six (336 ms on a
3.7 s prompt), armlet qwen3.5-0.8b 1535 against 1105. Final tree against
the base, three rounds (armlet 1-4% busy after; Rock load 1.5-5.5),
prefill / decode: armlet lfm2.5-230m 376 / 68.3 against 409 / 68.4,
smollm2-135m 427 / 66.7 against 446 / 67.2, qwen3.5-0.8b 111 / 17.4
against 125 / 17.6 (the timed prefill follows the race's chunks there too,
on clocks already up); Rock smollm2-135m 128 / 25.2 against 131 / 25.5,
lfm2.5-230m 122 / 24.0 against 118 / 24.6. Pi 5 (syl-demo, performance,
lightdm stopped, 65 C after), five rounds: qwen3.5-0.8b 195 / 17.9 against
197 / 18.1, llama-3.2-1b 130 / 15.1 against 131 / 15.1.

What the race misses is the prompt past its laps. smollm2-135m on
storage1, chunk by chunk, fast against pool: 31.0 against 34.8 ms at
position 128, 34.5 against 37.9 at 256, 41.0 against 41.3 at 384, the
attention's growing share going better on fourteen; over a 2048-token
prompt the fast cores are 5% behind (934-936 against 890-899 ms) where the
race picks them. qwen3.5-0.8b, mostly linear attention, keeps its lead at
2048 (3247-3273 against 3631). Matmuls on the six and everything else on
the fourteen read 149-150 ms at 512 and 876-887 at 2048: between the two
at 512 and 1% ahead at 2048, not taken.

Output: logits hashes identical to the base (smollm2-135m, qwen3.5-0.8b,
lfm2.5-230m) on the desktop and on storage1, where the race runs, at
`PN_PROMPT_THREADS` 3, 5 and 7, pinned or not, and under PN_RANK_SHUFFLE.

## 2026-10-19: the bench's prefill, settled

The Core 3 304 (Windows 11, 1 P-core + 4 low-power E-cores, 12 GB
LPDDR5X, clang 23.1.2 avx2/avxvnni) times its cores at start 0.373-0.376
ms against 0.486, 1.30x, on PN_CAL_UNEQUAL itself, so the start verdict is
"5 fast of 5, not pinned" in some runs and "1 fast of 5, pinned" in others
(fed5fa1, wcl.ps1 -Pinfer, bench-db/results-DESKTOP-9BULFME-wcl-fed5fa1.txt).
The running verdict reads P 1.00 against E 0.47-0.55 and pins the P-core
first at 208-246 ms either way. `bench` prefill was bimodal on that start:
llama-3.2-1b 236-246 tok/s where it printed "raced on 0 untimed chunks",
341-349 where it printed "raced on 3"; gemma-4-e2b 118 against 169. On an
"all fast" start there is no race to run untimed (pn_prompt_probing is
false), the verdict changes inside the timed prefill, and the race it sets
off runs there, its lap on the one P-core 956-1051 ms against 351-391 on
five (PN_POOL_STATS).

`bench` now runs its untimed chunks until the race is decided and the
running verdict is settled (pn_pool_settled: PN_RANK_HOLD_JOBS measured jobs
read, none holding a new verdict), and starts the ids over when the verdict
changes in them, so that the race it sets off runs on the positions a right
start's would (on storage1 a verdict that changed five chunks in put the
race's laps at positions 640-1152, where the pool wins smollm2-135m's
chunks, and picked the pool). The line now says "settled on N untimed
chunks". The timed prefill starts from a reset context as before, so the
bits are the same.

The 304, five rounds of base (d91f432) / new, each plain and with
`PN_RANK_EQUAL_START=1`, llama-3.2-1b, `bench --no-warm --draft 0`,
PN_POOL_STATS=1, prefill tok/s with the start verdict:

| arm | prefill median [range] | starts "5 fast" |
|---|---|---|
| base plain | 340.8 [234.4-345.8] | 1 of 5 (the 234.4) |
| base, equal start | 231.7 [225.3-235.4] | 5 of 5 |
| new plain | 341.7 [340.1-345.0] | 1 of 5 (the 340.1) |
| new, equal start | 343.3 [339.8-345.2] | 5 of 5 |

Decode 44.7-45.3 tok/s in every arm. The new bench settles on 3 chunks
after a right start and 4 after a wrong one.

`-t 1` had pn_pool_fast() at 0 (pn_pool_start set no fast count where
calibrate does not run), so the prompt "raced" one worker against one on
five untimed chunks and decode probed a (0, 0) pair for 16 untimed tokens
(the 304, base); it is 1 now, and bench says 0 chunks and 1 token.

## 2026-10-19: a race the fast cores cannot win

On the 304 the race's lap on the P-core alone is a once-a-process cost a
real prompt pays too: 956-1051 ms against 351-391 on all five, so the race
is out after its second lap and keeps the pool, every run. By the running
verdict's own speeds the one P-core is 1.00 of a pool of 1.00 + 4 x
0.47-0.55. The fast workers' share of the pool's speed
(pn_pool_fast_share), printed with PN_POOL_STATS at the first lap, final
tree, `bench --no-warm --draft 0`, and what the race picked:

| board | files | fast share | race picks |
|---|---|---|---|
| 304 (1 P + 4 E) | llama-3.2-1b, smollm2-135m, qwen3.5-0.8b | 0.33-0.35 | the pool, every run |
| Rock Pi (2 A72 + 4 A53, 83-86 C) | smollm2-135m, lfm2.5-230m, qwen3.5-0.8b | 0.47-0.55 | the pool, every run |
| armlet (2 A76 + 6 A55) | lfm2.5-230m, smollm2-135m, qwen3.5-0.8b | 0.57-0.64 | the pool, every run |
| storage1 (6 P + 8 E) | smollm2-135m, qwen3.5-0.8b, llama-3.2-1b, qwen3.5-4b | 0.71-0.75 | the P-cores for qwen3.5-0.8b; the pool for the rest |

The fast cores can only win where the pool runs its chunk at less than
their share of what its cores add up to. Against that sum (fast lap / pool
lap x share) the pool ran at 0.89-0.97 on the 304, 0.72-1.00 on the Rock
Pi, 0.87-0.98 on armlet, and 0.79-0.81 on storage1 but for qwen3.5-0.8b's
0.68, which is the one the P-cores win. So the race is skipped where the
fast share is under 0.5 (PN_PW_SHARE, core/forward.c, checked when the
first lap would start, by the speeds the jobs have read by then): to win
there the pool would have to run at under half its sum, against a least of
0.68 read. The 304 sits well under the line and storage1 well over. The
Rock Pi sits on it, 0.47 in one run of seven, which kept the pool without
a race: what its race picks in every run. A line nearer storage1's 0.71
would also spare armlet and the Rock Pi their losing lap (fast lap less
pool lap: 180-500 ms on armlet, 330-1430 on the Rock Pi, once a process),
but it would sit 0.03-0.07 under the board where the race wins, so it is
not taken.

The 304, a real prompt (1077 tokens of this file through llama-3.2-1b,
`--file p1k.txt -n 1 --temp 0`, the `[prefill]` line), five rounds base
(d91f432) / new, plain and from a forced equal start, PN_POOL_STATS=1:

| arm | prefill ms, median [range] |
|---|---|
| base | 4356 [4333-4407] (raced, 5 of 5) |
| base, equal start | 4401 [4347-4411] (raced, 5 of 5) |
| new | 3793 [3765-3802] (no race) |
| new, equal start | 3787 [3767-3805] (no race) |

gemma-4-e2b, 1210 tokens, three rounds: base 9448 [9379-9568] and 9466
[9466-9491], new 8176 [8164-8355] and 8310 [8154-8402]. The first prompt
of a process is 0.57-0.61 s sooner on llama-3.2-1b (13%) and 1.2-1.3 s on
gemma-4-e2b. `bench` on the 304 with both changes: llama-3.2-1b prefill
336.5-345.5 plain and 319.5-345.8 from an equal start (three rounds;
settled on 2 chunks after a right start, 3 after a wrong one). Logits for
the 1077-token prompt identical, base and new, each plain and from an
equal start (MD5 of `pinfer logits --top 50`).

No change where the fast share is over the line, base / new, prefill /
decode tok/s medians. storage1, three rounds, `PN_BENCH_TG=32`, load 0.5
before and 6.2 after: smollm2-135m 3320 / 223.0 against 3296 / 224.8,
qwen3.5-0.8b 747 / 61.4 against 736 / 60.1, llama-3.2-1b 507 / 49.5
against 508 / 49.5. The race kept the pool for smollm2-135m in all six of
those runs, base and new, where at 196ea26 it had picked the P-cores in 20
of 20 (above): the base's own, not this change's, and not chased here.
armlet, three rounds: lfm2.5-230m 373 / 64.7 against 373 / 65.7,
qwen3.5-0.8b 92.1 / 15.3 against 90.5 / 15.3, smollm2-135m 440 / 66.9
against 437 / 67.1, every run racing and keeping the pool.

## 2026-10-20: the Core 3 304 on the 1.3 line

The 304 (Windows 11, 1 P-core + 4 low-power E-cores, Best performance
overlay on Balanced, main at 4fd3e1f, win_x64 clang 23.1.2, exe sha256
03bb5e10...). Every run below is `bench --no-warm --draft 0` with
PN_POOL_STATS=1 over ssh, taken 19:41-21:33 box time, after another
session's builds on the box had finished (a first set taken while they
ran, 18:30-19:33, is not used here but for the note at the end).

### How often the start lands on each side

The loop's timings take two values on this chip and no others: the E-cores
0.486 ms in every pass of every start, the P-core 0.373 or 0.376. So the
ratio is 1.303 or 1.293, and the 1.3 line falls between them:

| series | starts | "1 fast" at start | "5 fast" at start | ends "1 fast" |
|---|---|---|---|---|
| llama-3.2-1b back to back | 30 | 24 | 6 (4 of them the series' first) | 30 |
| smollm2-135m back to back | 10 | 8 | 2 | 10 |
| gemma-4-e2b back to back | 10 | 8 | 2 | 10 |
| llama-3.2-1b, 35 s idle before each | 12 | 0 | 12 | 12 |

After an idle spell the P-core reads 0.376 and the start calls the cores
equal every time; that is the start a user gets. The running verdict
revised every "5 fast" start to "1 fast of 5, pinned" at 248-353 ms (213-249
ms of measured jobs), and never revised a "1 fast" start; speeds at the end
cpu0 1.00, E-cores 0.44-0.50; the fast share 0.32-0.36, so no race. The
1/(2r) pieces come out at 1/5 (1/4 in a few runs).

What the wrong start costs: llama-3.2-1b prefill 325.0 tok/s [318.6-327.3]
after "5 fast" starts against 325.6 [308.6-329.6] after "1 fast" ones,
decode 40.1 against 40.6; after idle 324.0 [303.2-330.2] / 39.8; E2B 151.7
against 150.4. The bench's settling (2026-10-19 above) holds: no second
mode, where fed5fa1 read 236-246 against 341-349. A 1077-token prompt
(`--file p1k.txt -n 1`) after 35 s idle, six rounds, prefill ms: 3995
[3967-4023] on the base, every start "5 fast" and revised.

### Rejected: a loop that fills the FMA pipes

The loop's comment promised eight independent chains filling the FMA
pipes. clang 23 (the Windows exes) packs the eight lanes into one ymm
register, one dependent chain (eight vfmadd213ps on one register in the
unrolled body); gcc 15 keeps eight scalar chains. Either way the loop
times the clock: on the 304, 400000 dependent FMAs of 4 cycles read 4.29
GHz on the P-core and 3.3 on the E-cores, 1.30, where the matmuls read
2.2. (A 64-lane form without the volatile below had gcc interchange the
loops and run each lane's steps in turn, one scalar chain.)

Tried: 64 lanes, m read from a volatile once a step so gcc cannot turn the
loops round (eight ymm chains in both compilers, sixteen q registers on
aarch64 clang), 200000 steps. The 304: P 0.208-0.209 ms, E 0.318-0.319,
1.52x; alternating with the base, every start "1 fast", 15 of 15 back to
back (base 7 of 15) and 6 of 6 after 35 s idle (base 0 of 6); the four
E-cores alone (`start /affinity 1E`) "4 fast of 4" 5 of 5. The idle prompt
above: 3973 ms [3938-3989] against the base's 3995 [3967-4023], 0.5%, the
ranges overlapping. Logits identical. But under WSL2 on the 9950X (sixteen
equal cores) the wide loop read pairs of cores 1.8x slow (0.28-0.29 ms
against 0.161-0.165) in both passes: two vCPUs on one host core's pipes,
which the one-chain loop does not feel. Start verdicts, smollm2-135m,
alternating, 75 starts each: base "16 fast" in 73, pinned 14 of 16 in 2;
wide loop "16 fast" in 60, pinned 12 or 14 of 16 in 15. 22 ms of the
304's first prompt is not worth a fifth of the desktop's starts, so the
loop stays; its comment now says what it times.

### Kept: `-t 1` is timed and pinned too

`pn_pool_start` did not calibrate one worker, so `-t 1` ran wherever
Windows put it, and over ssh that was mostly an E-core. One worker has no
running verdict (no job reads two cores against each other), so it is
timed with the line the running verdict uses to call a core equal again,
1.15 (PN_CAL_ALONE): equal cores timed one after another by one worker
read 0.279 ms against at most 0.303 on the 9950X under WSL2, "not pinned"
in 20 of 20; the 304 reads 1.29-1.30, pinned to the P-core in 3 of 3 back
to back and 4 of 4 after 35 s idle. Cost: the cores timed one after
another, 2 x 5 loops each (about 22 ms on the 304, 45 on the 9950X).

Base / new, three rounds alternating, prefill / decode tok/s, median
[range]:

| file, `-t 1` | base | new | P-core alone (`start /affinity 1`) |
|---|---|---|---|
| llama-3.2-1b | 96.9 [96.8-98.7] / 12.1 | 122.8 [121.6-126.1] / 20.4 | 124.6 / 20.6 |
| gemma-4-e2b | 36.4 [36.2-36.6] / 5.9 | 60.9 [56.2-60.9] / 9.7 | 59.0 / 9.3 |

Default `-t` unchanged (llama-3.2-1b 334.7 / 42.5 against 335.2 / 41.4,
the same verdicts). Logits for the 1077-token prompt identical, base and
new, default and `-t 1`. `make check`: 0 failures.

### The thread count

Best of three [range], prefill / decode tok/s, rounds alternating `-t`;
the P-core alone, the four E-cores alone and all five by `start
/affinity`:

| `-t` | llama-3.2-1b | gemma-4-e2b | qwen3.5-9b |
|---|---|---|---|
| 1 (base, unpinned) | 96.7 / 12.2 | 36.1 / 5.8 | 8.9 / 1.9 |
| 2 | 188.9 [185.1-188.9] / 29.0 | 92.8 [87.4-92.8] / 12.8 | 26.6 / 4.6 |
| 3 | 225.7 [225.0-225.7] / 34.2 | 109.9 [109.5-109.9] / 15.9 | 34.9 / 5.6 |
| 4 | 311.3 [306.8-311.3] / 39.7 | 146.9 [139.8-146.9] / 17.0 | 43.1 / 6.4 |
| 5 | 330.6 [319.4-330.6] / 39.8 | 154.5 [152.7-154.5] / 18.1 | 49.0 / 6.7 |
| default (5) | 330.1 [316.6-330.1] / 39.8 | 155.6 [151.3-155.6] / 18.0 | 49.3 [48.9-49.3] / 6.7 |
| P alone | 124.6 / 20.6 | 59.0 / 9.3 | |
| 4 E alone | 248.8 / 35.1 | 117.9 / 15.2 | |

The default is the best count on every file for both. Prefill on all five
is 88% of P alone plus the four E alone (327 of 373, 156 of 177); decode is
the memory's (4 E alone already 35 of 40).

### While the box was loaded

Between 18:30 and 19:33 another session ran builds and a transcription
matrix on all five cores. The start split the same way, but in 3 of 12
starts after idle the jobs read the E-cores at 0.14-0.31, pieces went to
1/7-1/12 and prefill to 207-275 tok/s: the running verdict reading cores
another process held, as it should. Those runs are not in the tables.

## 2026-10-22: one late token does not decide decode's pair

The Core 3 304 shelf on 1984b5c (bench-db, 2026-10-21, 33 files x 3 runs)
has minicpm5-1b run 1 at readers 1/1 and 29.0 tok/s, against 58.9-63.2 in
the other runs and shelves, the first such pick in 207 shelf runs. The
304's list is two pairs, 5/5 and 1/1 (the P-core alone, about 2x slower on
every file). Three things let one token decide it:

1. a pair more than 1.25x behind the round's best was out after one token,
   and with two pairs that ended the probe at once;
2. the ranking summed token times, and whatever else the machine does only
   adds to a token, so one late token outweighs any number of clean ones;
3. the decision was never looked at again unless the pool's verdict moved,
   so in serve or chat a mis-pick lasted the process.

### Kept: the fastest token, two rounds before a drop, one recheck

- A pair is judged by its fastest probe token, not the sum; the tie rule
  (within 5%, toward fewer busy workers, then the earlier pair) is as it was.
- A pair is dropped only from round two, when its fastest token trails the
  fastest of any by 1.25x. Price: a pair that loses by a lot runs two tokens
  where it ran one. On the M4 Pro's 4/8 (1.65x) that is 0.65 of a token,
  1% of a 64-token answer; on the 304's 1/1 (about 2x) one token, 1.6%. Both
  are untimed in `pinfer bench`.
- The decided pair's tokens stay timed (one clock read each), in windows of
  four; a window's fastest token is its steady time. Where the pick keeps
  fewer readers than the backend's count and a window's steady time trails
  that pair's fastest probe token by 1.25x, the probe runs again, once a
  process. Bench runs the first window untimed when it is a check (only
  where the pick has fewer readers than the default), so its 64 tokens are
  on the settled pick; the untimed cap is 32 tokens (was 16).

The test: `PN_RANK_FAST_START=1 -t 2` has the 9950X's pool call one of two
equal cores fast and keep it, so the list is 2/2 and 1/1 (smollm2-135m, 1/1
1.3-1.45x slower per token). `PN_PROBE_DELAY=pair:ms[:first[:count]]` busy-
waits inside chosen tokens. tests/probecheck.py, in `make check-det`, three
runs a case:

| case | old tree | new tree |
|---|---|---|
| no injection | 2/2, 3 of 3 | 2/2, 3 of 3 |
| 50 ms in 2/2's first probe token | **1/1, 3 of 3** (2/2 53.8 ms out after one round; decode 208-210 tok/s against 277-280) | 2/2, 3 of 3 |
| 50 ms in 1/1's first probe token | 2/2 | 2/2 |
| 2/2's two probe tokens +50 ms, then 1/1's first four decided +100 ms | 1/1 | 2/2 after a second probe, 3 of 3 |

Inside `make check`, with the Python checks running niced beside it, the
machine adds late tokens of its own: 2/2 6.2 against 2.9 ms in one
uninjected run, which the old rule (one token, 1.25x against 1/1's 4.0)
would have dropped. In the first `make check` run one injected case
failed because 2/2's second token also ran late (53.5 and 6.3 against
1/1's 4.3 and 4.5): two late tokens out of two is what the two-round rule
does not promise to survive, so a failing run is run once more and fails
the check only if it fails again.

Logits and output: sha256 of a 48-token greedy answer (default, and
`PN_RANK_FAST_START=1 -t 2`) and of `logits --dump` on smollm2-135m,
lfm2.5-350m, granite-4.0-350m, qwen3.5-0.8b, llama-3.2-1b, gemma-4-e2b, and
of embed (qwen3-embedding-0.6b) and rerank (qwen3-reranker-0.6b): identical
before and after. qwen3.5-0.8b's answer is also identical through a second
probe halfway through the stream.

### Bench records what it decided

`pinfer bench` prints a `probe` line (every probe token per pair, rounds,
the pick's steady time, whether it probed again) and a `cores` line (the
start's verdict and the running one, revisions), and the `prompt` line
says whether the width race ran, was skipped on the fast cores' share, and
its laps. The JSON record (schema still 1, fields added) has `pool` (start
and current fast count and pins, ranking on, revisions, measured ms, every
core's speed and verdict), `prompt_width` (threads, none / skipped / raced,
share, laps, untimed chunks) and `decode_probe` (pairs with each token's
ms, best, out; rounds, pick, probes, rechecked, steady_ms, untimed tokens).

### The pool's alignment

Two edits here that touched no hot field (two ints in the pool struct; the
probe's statics in forward.c) each cost smollm2-135m's decode on the 9950X
2.3-3%, medians of 20 alternating runs: base 352.5 against 342.1, 364.0
against 355.6 (pool.c change alone). An A/A of the same binary under two
names: 359.5 against 364.2, 1.3%. The pool struct was 64-byte aligned only
by where the linker put it (0x115240 in base, 0x1182a0 after the edit), so
which fields shared a cache line moved with unrelated code. Now the struct
starts on a line and fills whole lines (`_Alignas(64)` on its first field).
Base against the new tree, 20 alternating runs, decode median [range]:
smollm2-135m 360.4 [337.8-372.3] against 356.7 [334.1-365.5], lfm2.5-350m
298.9 against 298.2, qwen3.5-0.8b 96.0 against 95.9; prefill level. Which
fields' sharing it was is not found (a lead: padding the hot ones apart on
purpose may be worth more than the layout base had by chance).

The desktop's own pick: one pair (16/16, avx2 reads on the pool and the 16
cores time equal), so nothing to race and nothing to check; llama-3.2-1b
started "14 fast of 16" in 1 of 5 runs on both trees and raced 16/16
against 14/14.

### The Core 3 304 shelf on this tree

1244eaa (x64 4a7f803f), bench.ps1 as shelf2.cmd ran it, Best performance,
idle.ps1 quiet before the start (dwm 0.6%, the rest under 0.4%), 07:18-08:01
box time: bench-db/core3-304-mini-pc-2026-10-22-1244eaa.jsonl, 33 files x 3.

- Readers 5/5 in all 96 decode runs (the 1984b5c shelf: 95 of 96). Every
  probe took 2 rounds, 4 untimed tokens; 1/1 out each time, its best token
  1.76-2.78x 5/5's; no second probe.
- Of the 192 probe tokens on 5/5, 11 ran more than 1.25x past their pair's
  best and 1 more than 2.5x (smollm2-135m, 29.9 against 5.8 ms, in round
  two): the old rule needed one past about 2.5x in round one, which none
  was here, against 1 in 207 runs before.
- The pool: 58 runs started "1 fast of 5, pinned", 41 started "5 fast" and
  were revised once to "1 fast, pinned"; all ended at 1 fast, pinned, E-core
  speeds 0.38-0.57. The prompt race was skipped on the share (0.30-0.38) in
  every decoder run.
- Decode best of three against the 1924939 shelf (2026-10-20 00:41):
  median 0.953 of it per file [0.915-0.999]; against 1984b5c (2026-10-21
  20:33) 1.035. The 9B files, read at the memory's speed: 7.5, 6.8, 7.2.

The gap to 1924939 is not a decision the records show: 1924939 and 1984b5c
recorded readers 5/5 on every run but one, the same thread count, chunk and
int8 dot, and this shelf shows the same decode pick, the same final core
verdict and no race on every run. The older shelves do not record the
pool's verdict, so a different pin there cannot be ruled out from their
records; but the membw-bound 9B files move as much as the small ones, and
the three shelves since 1924939 (4fd3e1f, 1984b5c, 1244eaa) read 0.94,
0.915 and 0.953 of it on decode
with the same decisions, which reads as the box (its memory clock or power
state across the day), not the engine.

## 2026-10-26: Windows packs an unpinned pool onto one cluster (Snapdragon X Elite)

Snappy: Snapdragon X Elite X1E78100, twelve Oryon cores in three clusters
of four (a 12 MB L2 each), 3.4 GHz, 31.6 GB, Windows 11 Home 26200.8117,
Balanced plan with the Best performance overlay, on AC. The arm64 exe is
neon-dp from llvm-mingw clang 23.1.2 (`-mcpu=cortex-a76`); base is the
signed kit exe of main 9e3c8bf (sha256 238bb756...). Every run here went
over ssh, as the kit's shelves do.

### The collapse, as the shelf found it

The 2026-10-25 default shelf (bench-db/snappy, 3 runs a file) decoded each
file from 2.0 GB up at 0.8-7.2 tok/s, median of three: llama-3.2-3b 2.2
(prose 1.4), qwen3.5-9b 1.0, gemma-4-e4b 0.8. The four between 1.5 and 2 GB
read 8.0 to 64.6, with single runs down to 1.8. On llama-3.2-3b the probe's
untimed tokens ran at about 23 ms each, then the timed decode at 460-730 ms
a token. Ruled out then: memory (working set resident, no page faults, 18
GB available), clocks (3417 MHz, 57-67 C), and the decode readers
(`PN_GEMV_THREADS=12`: 3.5 tok/s). Per-core counters showed all twelve
workers on cores 0-3 at 100% from about 2 s into decode, cores 5-7 and 9-11
parked, 4 and 8 idle. `PN_POOL_PIN=1` decoded llama-3.2-3b at 35.2 tok/s,
qwen3.5-9b at 16.5 and gemma-4-e4b at 22.4, one run each. The pool pins
only where its timing finds unequal cores, and Snappy's twelve time equal
("12 fast of 12").

Smaller files did not escape it; their bench ends first. In the same shelf
the prose line, which runs after the 64 timed tokens, collapsed on every
file of about 1 GB and up but one, medians of three: k2-type-0.9b decode
82.2 against prose 3.8, granite-4.0-1b 73.9 against 1.0, smollm2-1.7b 72.3
against 1.6, and lfm2.5-vl-1.6b, the one, 119.9 against 122.2. A
251-token greedy answer from lfm2.5-1.2b (0.73 GB) on the kit exe ran 150
to 180 tokens at 8-12 ms and the rest at about 300 ms: 7.7 and 12.5 tok/s
over the answer, two runs.

### What Windows says about the cores

Read with a read-only probe (GetLogicalProcessorInformationEx and
GetSystemCpuSetInformation): Windows calls cpus 0-3 EfficiencyClass 0 and
cpus 4-11 class 1, on a chip whose clusters are the same core. Idle, it
parks cpus 5-7 and 9-11, the set the collapse showed. The base plan's
CPMINCORES is 75% (class 0) and CPMINCORES1 0% (class 1), so every class-1
core may be parked. For comparison: armlet's A55s are class 0 and its A76s
class 1, the 304's P-core class 1 and its E-cores class 0, as their timings
say; the 9950X's sixteen are all class 0, none parked.

A thread's Quality of Service decides how Windows 11 treats those classes.
Microsoft's page on it ("Quality of Service", learn.microsoft.com) gives a
process its level from its window (in focus High, visible Medium, minimised
or occluded Low) and gives one with no window a level from heuristics;
Low and Utility schedule to efficient cores, and the scheduling policy for
long-running threads may be "efficient processors" outright. Over ssh
pinfer runs in session 0, with no window.

### The mechanisms, one generation each

llama-3.2-3b, `"Once upon a time, ..." --raw -n 160 --temp 0 --draft 0`,
`PN_POOL_STATS=1` with a per-window count of the workers that started jobs
on each core (pn_pool_where), runs back to back, on AC; ms a token for each
16-token window:

| arm | tok/s | windows, ms | where the workers ran |
|---|---:|---|---|
| unpinned (base) | 1.2 | 24.7, 461, 954, 1226, 802 ... 908 | all twelve cores in the first window, then twelve workers on each of cpus 0-3 and none elsewhere |
| EcoQoS (tagged) | 1.2 | 726, 768, 727 ... 801 | cpus 0-3 from the first window |
| an ideal processor per worker | 1.3 | 626, 892, 803 ... 721 | cpus 0-3 from the second window |
| one CPU set per worker (soft affinity) | 2.3 | 256, 69, 369 ... 597 | the four on cpus 0-3 stayed, the other eight moved among parked cpus 4-11 |
| hard pin (`PN_POOL_PIN=1`) | 19.1 | 25.1, 24.6, 24.5, 51, 41, 36, 30, 88, 131 | one a core; the parked flags stayed set on 5-7 and 9-11, and busy fell to 30-60% on every core late in the run |
| High QoS (tagged) | 30.6 | 30.0, 29.2 ... 25.2 | spread over all twelve, nothing parked while it ran |

EcoQoS reproduces the collapse from the first token, and High removes it:
the cause is the QoS Windows gave a windowless process, which confines its
threads to the four cores it calls efficient. A soft affinity (CPU sets)
and a preference (the ideal processor) are both overruled by it; a hard pin
is not, but its cores stay parked and the run slows as it goes.

### Kept: the pool asks for High QoS (Windows)

pn_os_user_initiated (core/os.h): on Windows, SetProcessInformation with
ProcessPowerThrottling, EXECUTION_SPEED in the control mask and off in the
state, which Microsoft's page names as the way a process tags itself High;
nothing elsewhere. pn_pool_start calls it before the workers start.

lfm2.5-1.2b's 251-token greedy answer, two runs each: 7.7 and 12.5 tok/s on
the kit exe, 65.1 and 80.3 tagged, no 16-token window of the tagged runs
slower than 23 ms a token.

Where the pool is pinned anyway the tag still moves the clocks. The Core 3
304 (Windows 11, x64, pool pinned "1 fast of 5" every run), five
alternating rounds, kit exe against the tagged build, `bench --no-warm
--draft 0`, prefill / decode / prose tok/s medians, decode range in
brackets:

| file | kit | tagged |
|---|---|---|
| smollm2-135m | 2294 / 176.9 [159.3-180.4] / 179.2 | 2285 / 178.5 [175.5-182.7] / 177.7 |
| qwen3.5-0.8b | 517 / 55.0 [53.6-55.6] / 56.5 | 512 / 55.0 [54.6-55.6] / 59.9 |
| llama-3.2-1b | 338 / 41.6 [41.4-41.9] / 45.8 | 333 / 44.5 [43.8-45.0] / 48.4 |
| gemma-4-e2b | 161 / 19.2 [19.2-19.3] / 20.4 | 163 / 20.3 [19.9-20.4] / 21.5 |

armlet (Snapdragon 7c, pinned "2 fast of 8"), three rounds of the kit exe,
the experiment build untagged and tagged: lfm2.5-230m decode 69.0, 69.5 and
69.5 tok/s, qwen3.5-0.8b 15.6, 17.5 and 17.6 (the kit's median holds a run
that started "8 fast" and probed); level.

### Not taken: a pin on top of the tag

With the tag, would Snappy's pool gain from a pin as well (`PN_POOL_PIN=1`
on the tagged build)? Everything here ran on a loaded box, 02:15-02:28:
Windows Update was installing at 02:05 (wuaucltcore at 85% of a core), at
02:22 Defender, ngen and XtaCache were the busiest processes beside pinfer,
and at 02:29 the box dropped off the network.

lfm2.5-1.2b's 251-token answer, two runs each, read 80.8 and 86.6 tok/s
pinned against 65.1 and 80.3. `bench --no-warm --draft 0`, four rounds
(three for lfm2.5-1.2b), decode tok/s median [range] and the prose line's
median:

| file | kit | tagged | tagged, pinned |
|---|---|---|---|
| smollm2-135m | 364.1 [146.7-408.1], 288.1 | 358.1 [335.6-388.1], 342.0 | 336.3 [318.7-363.4], 347.0 |
| lfm2.5-350m | 192.1 [58.4-320.2], 168.5 | 283.2 [187.5-332.2], 327.3 | 302.3 [116.7-309.7], 342.6 |
| qwen3.5-0.8b | 44.4 [4.2-101.2], 2.0 | 90.8 [49.0-117.0], 100.4 | 97.7 [6.1-107.5], 96.1 |
| llama-3.2-1b | 64.3 [2.4-97.2], 2.4 | 76.4 [55.7-102.4], 80.5 | 78.2 [7.7-91.0], 100.0 |
| lfm2.5-1.2b | 102.3 [6.0-107.1], 3.8 | 73.7 [38.5-114.2], 127.1 | 112.4 [44.4-118.9], 123.9 |

The first round was the most loaded. In it the tagged build read 49.0,
63.7 and 38.5 tok/s on qwen3.5-0.8b, llama-3.2-1b and lfm2.5-1.2b unpinned,
and 6.1, 7.7 and 44.4 pinned. A pinned worker that shares its core with a
busy process holds up every token; an unpinned one is moved off. The kit
read 2.0-3.8 on the prose line of the three files of 0.7 GB and up here:
the collapse reaches small files once a run outlasts its first seconds.

Not taken on these: two answers a side and rounds this loaded cannot show
a lead of that size, and under load the pinned arm is the one that falls
apart.

### The same on the next Windows build

Windows Update restarted Snappy at 02:32 into build 26200.9711. The
runner now waits, before every run, until the box is under 6% busy over 3
s (`Get-Counter`, the whole box). The generation above, back to back, the
experiment build untagged against the committed one (4d008ce):

| arm | tok/s | windows, ms | where the workers ran, last window |
|---|---:|---|---|
| untagged | 1.8 | 23.5, 21.3, 500, 725, 740 ... 729 | twelve on each of cpus 0-3, none elsewhere |
| tagged (4d008ce) | 42.4 | 20.1, 22.4, 20.4 ... 28.8 | eleven or twelve on each of the twelve |
| tagged (4d008ce) | 43.2 | 20.1, 20.5, 20.2 ... 21.6 | seven to twelve on each of the twelve |
| untagged | 2.5 | 21.8, 21.0, 20.4, 22.3, 608, 728 ... 730 | twelve on each of cpus 0-3, none elsewhere |

The new build changed nothing that matters here: the untagged pool keeps its
cores for one to four windows and then has four, and the tagged one keeps
twelve. The tagged rate is above the first table's 30.6. That table ran
on the earlier build while Windows Update was installing (wuaucltcore at
85% of a core at 02:05), so either difference may account for it.

### A pin on top of the tag, on a quiet box

The rounds behind "Not taken", again on the new build with the box quiet
before every run (under 6% for 3 s; it waited twice, at 6.7 and 7.2%). The
committed build (4d008ce) unpinned against `PN_POOL_PIN=1`, `bench --no-warm
--draft 0`, four rounds with each arm first in two, 03:54-04:04; tok/s
medians, decode range in brackets:

| file | prefill, unpinned / pinned | decode, unpinned | decode, pinned | prose, unpinned / pinned |
|---|---|---|---|---|
| qwen3.5-0.8b | 1359 / 1105 | 69.6 [29.3-94.7] | 106.0 [86.7-126.2] | 125.6 / 127.8 |
| llama-3.2-1b | 876 / 791 | 102.3 [74.2-109.2] | 104.3 [76.6-110.1] | 112.4 / 110.5 |
| lfm2.5-1.2b | 992 / 926 | 102.8 [85.2-124.8] | 125.5 [123.0-126.4] | 135.1 / 134.2 |
| llama-3.2-3b | 346 / 295 | 36.8 [32.9-38.6] | 40.1 [36.8-41.9] | 39.2 / 40.2 |
| gemma-4-e4b | 195 / 189 | 23.2 [22.2-25.7] | 23.8 [23.4-24.0] | 24.5 / 25.4 |
| qwen3.5-9b | 126 / 111 | 15.5 [15.1-16.9] | 17.2 [16.9-17.5] | 15.8 / 18.3 |

Both sides are real. Pinned, decode is steadier on the small files and
faster on the large: the 9B by 11%, the ranges meeting at 16.9, and its
prose line by 16%. The unpinned arm's slow decodes (29.3, 63.3 and 76.0 on
qwen3.5-0.8b) are its 64 timed tokens only, and the prose line after them
is level on every file under 2 GB. Pinned, prefill is slower on every file,
by 3% (gemma-4-e4b) to 19% (qwen3.5-0.8b), every pinned prefill of the 9B
below every unpinned one.

Priced as a turn of chat, a 512-token prompt and a 256-token answer at
these medians, the pin is ahead by 1-5% on the three files of 2 GB and up
with decode's rate (llama-3.2-3b 8.44 s against 8.12, qwen3.5-9b 20.6
against 19.5), and by -1% to +9% with the prose line's. Under load it is
the arm that falls apart (the loaded rounds above: 6.1 and 7.7 tok/s pinned where
unpinned read 49.0 and 63.7), and load is ordinary on a laptop: the box
that measured this runs a screensaver at 96% of a core once it is left alone
(04:12, the quiet check waited it out). Still not taken. A soft pin, an
ideal processor per worker on top of the tag, with and without two
one-core busy loops beside the run, was 16 runs of 54 into its plan when
the box dropped off the network at about 04:15; it is open.

### The switch

`PN_POOL_QOS=0` leaves the process at the level it was started with
(pn_pool_start), beside `PN_POOL_PIN=0/1`. Windows changed build under these
runs (26200.8117 to 26200.9711) and will again, and with the switch the
shipped exe can measure what the request is worth on the next one, without
a build of its own.

### What stopped the soft-pin plan at 04:13 (a correction)

The box did not drop off the network at about 04:15, as the section on a
quiet box says. Its System log has Kernel-Power 506, "The system is entering
Modern Standby", at 04:12:45, 26 s after the runner's quiet check saw the
OLED-care screensaver at 96% of a core. The runner's own files show the
runs going on inside standby, and slowly. Run 16 (qwen3.5-9b, a hard pin
beside two busy loops, below) ran from 04:13:05 to 04:36:32: 1407 s, about
70x the 19-20 s its unloaded arms took just before standby and 40x the
36 s of the unpinned arm beside the same loops. Being pinned and loaded as
well, it cannot say how much of that is standby's. The model load says it
more plainly, since it is one thread opening a cached file with ten cores
free of the loops. qwen3.5-9b was ready in 0.5 s in every run before
standby, the loaded one included, then in 32.0 s in run 16 and 192.3 s in
run 17. Run 17's last output is at 04:42:33. ssh answered only now and
then while they ran (banner timeouts, 04:18-04:41). It answered at once at
12:42, in standby since 12:06:13, with nothing of this work running. Snappy drops ping, so no ping never meant asleep. The earlier
outage was its update restart at 02:32 and standby until 03:40:07
(Kernel-Power 507, exiting).

The plan's first round, before standby (04:08-04:12), one run an arm,
`bench --no-warm --draft 0` on the experiment build tagged, prefill / decode
tok/s; "loaded" is two one-core busy loops (`powershell while ($true) {}`)
beside the run:

| file | unpinned | hard pin | ideal processor | unpinned, loaded | hard pin, loaded | ideal, loaded |
|---|---|---|---|---|---|---|
| qwen3.5-0.8b | 1649 / 125.8 | 1315 / 106.7 | 1318 / 126.8 | 876 / 67.9 | 662 / 59.4 | 935 / 66.2 |
| llama-3.2-3b | 366 / 40.6 | 315 / 37.9 | 255 / 33.3 | 211 / 27.9 | 197 / 36.1 | 154 / 26.8 |
| qwen3.5-9b | 123 / 15.6 | 110 / 17.5 | 111 / 16.1 | 82 / 6.4 | 2.2 / 0.2, in standby | - |

One round says this much and no more. The ideal processor costs prefill
as the hard pin does (qwen3.5-0.8b 1318 and 1315 against 1649). Two busy
loops cost every arm, the unpinned one too (qwen3.5-9b decode 6.4 against
15.6). And the loaded runs do not repeat the loaded rounds' picture of a
pin falling apart while the unpinned pool holds: on llama-3.2-3b the hard
pin read 36.1 against 27.9. The soft pin and the load question stay open,
for more rounds.

### The desktop session

`desktop-ab.ps1`, run by hand on Snappy's desktop at 14:30 in session 1,
under Windows Terminal. It runs the experiment build untagged and tagged
(`PN_WIN_QOS=high`) on llama-3.2-3b, `"Once upon a time, ..." --raw -n 320
--temp 0 --draft 0` with `PN_POOL_STATS=1`. Four runs went with the terminal
in front, then four with a browser in front of it. The foreground window,
logged once a second, was Windows Terminal in every second of the first
four and chrome in every second of the last four; the terminal was never
minimised. tok/s, two runs each:

| case | untagged | tagged |
|---|---|---|
| terminal in front | 42.8, 42.7 | 41.4, 32.9 |
| behind a browser | 18.2, 33.4 | 35.1, 31.4 |

In every run the workers started jobs on all twelve cores to the end, and
none went to cpus 0-3 alone. The collapse is a windowless process's: over
ssh, measured here, and so presumably a service's, which runs in session 0
too. The first untagged run behind the browser (18.2, windows of 34-117 ms)
came right after the switch to it and cannot be told from the browser's own
work; the second read with the tagged ones. The tagged run at 32.9 in front
had its first windows at 27-60 ms and then 22-23.

### The switch, measured

0d3cc4e's exe over ssh, the generation above, 14:35-14:37 with the user
signed in on the desktop. `PN_POOL_QOS=0` read 2.5 tok/s, with windows of
21.4, 23.6, 20.4 and 20.5 ms, then 645-731 ms, the last window's workers
"12 12 12 12 0 0 0 0 0 0 0 0" a core. Unset, it read 43.2 tok/s on all
twelve. The switch brings the collapse back, so the shipped exe can show
it on the next Windows build.

### The shelf on 0d3cc4e

Every file of 1.5 GB and up, 0d3cc4e's arm64 exe (sha256 9de94745...),
`bench --no-warm --draft 0`, three runs a file back to back, 14:37-14:53
over ssh. The runner (`shelf.ps1`) read each file once into the file cache
before its runs. Before each run it waited for a quiet box (under 6% for
3 s; four waits of 15 s, at 6.1-18.9%) and looked for Modern Standby
(Kernel-Power 506). It kept the box out of idle sleep with a request of its
own process, SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED),
which ends when the runner does; no setting was changed. No standby came.
The records are bench-db/snappy/snappy-x1e78100-2026-10-26-0d3cc4e.jsonl,
beside the 2026-10-25 default shelf they are set against: the kit exe of
9e3c8bf on build 26200.8117, warmed, untagged. tok/s medians of three,
before / after, and the range of the three decodes after:

| file | GB | prefill | decode | prose | decode range, after |
|---|---:|---|---|---|---|
| minicpm5-2b | 1.56 | 496 / 438 | 8.0 / 62.4 | 0.9 / 64.2 | 61.9-63.6 |
| lfm2.5-2.6b | 1.65 | 468 / 363 | 15.0 / 56.2 | 1.9 / 53.3 | 55.0-57.7 |
| qwen3.5-2b | 1.91 | 698 / 716 | 51.6 / 56.8 | 1.5 / 59.3 | 49.2-57.2 |
| north-micro-vision | 1.92 | 704 / 497 | 64.6 / 58.6 | 1.4 / 63.0 | 52.1-63.5 |
| smollm3-3b | 2.02 | 360 / 320 | 1.8 / 38.8 | 1.1 / 42.6 | 35.7-43.0 |
| llama-3.2-3b | 2.12 | 405 / 327 | 2.2 / 32.5 | 1.4 / 39.2 | 32.0-41.5 |
| lfm2.5-vl-3b | 2.22 | 434 / 390 | 7.2 / 52.3 | 1.9 / 53.8 | 46.9-54.1 |
| granite-4.2-3b | 2.36 | 313 / 266 | 1.0 / 36.4 | 1.0 / 38.7 | 33.2-39.6 |
| spark-x2.6-4b | 2.68 | 182 / 205 | 1.0 / 27.0 | 1.0 / 28.4 | 24.3-27.2 |
| spark-x2.5-4b | 2.68 | 93 / 214 | 1.0 / 29.1 | 1.0 / 30.1 | 28.1-33.2 |
| d1-3b-q6_k | 2.68 | 421 / 400 | 3.8 / 38.3 | 1.9 / 33.5 | 35.7-38.9 |
| qwen3.5-4b | 3.11 | 143 / 286 | 1.0 / 28.2 | 1.0 / 29.6 | 26.9-28.9 |
| k2-horizon-3.7b | 3.29 | 77 / 208 | 1.1 / 27.1 | 1.1 / 28.5 | 25.8-29.2 |
| d1-3b | 3.33 | 464 / 391 | 2.8 / 30.7 | 1.9 / 34.2 | 28.0-33.7 |
| gemma-4-e2b | 3.39 | 462 / 386 | 3.1 / 44.5 | 0.9 / 44.4 | 43.0-46.3 |
| gemma-4-e4b | 5.31 | 81 / 212 | 0.8 / 24.0 | 0.8 / 23.6 | 22.3-25.1 |
| nemotron-3.5-bolt-e4b | 5.59 | 83 / 221 | 0.8 / 22.0 | 0.8 / 21.8 | 21.6-23.1 |
| granite-4.2-8b | 5.64 | 25 / 104 | 0.9 / 15.5 | 0.9 / 15.9 | 15.2-16.0 |
| qwen3.5-9b-mimo26 | 5.75 | 30 / 122 | 1.0 / 15.7 | 1.0 / 15.8 | 14.5-16.8 |
| k2-horizon-7b | 5.84 | 28 / 119 | 1.0 / 16.1 | 1.1 / 17.2 | 15.7-17.4 |
| qwen3.5-9b | 6.25 | 29 / 128 | 1.0 / 16.4 | 1.0 / 17.6 | 15.7-16.8 |

Decode was 0.8-64.6 and is 15.5-62.4, the prose line 0.8-1.9 and 15.8-64.2.
One prose line of the 63 runs before escaped (nemotron-3.5-bolt-e4b's
second, 24.6). The two files whose decode median was ahead of the collapse
before read 51.6 then 56.8 (qwen3.5-2b) and 64.6 then 58.6
(north-micro-vision), inside the after runs' own spread.

Prefill rose on the ten files that read under 200 before, where the
collapse had reached it (25 to 182 before, 104 to 286 after; qwen3.5-9b 29
to 128). On ten of the other eleven it fell, by 5% (d1-3b-q6_k) to 29%
(north-micro-vision); qwen3.5-2b rose 2.5%. That is not the tag's.
llama-3.2-3b warmed, as the default shelf ran it, the same exe with and
without `PN_POOL_QOS=0`, a 45 s rest before every run, the arms in the
order A B B A A B (`PN_BENCH_TG=16`, so the untagged runs end sooner),
15:03-15:11, with the same checks and the same request to stay awake (no
run waited):

| arm | prefill | decode, 16 tokens | prose, 16 tokens |
|---|---|---|---|
| untagged | 184.2, 406.2, 394.8 | 1.4, 14.3, 5.5 | 1.4, 1.4, 1.4 |
| tagged | 409.4, 405.9, 405.7 | 44.4, 44.1, 35.8 | 46.2, 45.7, 47.2 |

The first untagged run collapsed inside its prefill. The other two read
with the tagged ones and with the default shelf's 373-409. The shelf's
lower prefill goes with running without a rest. Why was not measured, as
clocks and temperatures were not read. But each of the four shelf runs
that followed a 15 s quiet wait read the fastest prefill of its file
(minicpm5-2b 496 against 438 and 430, qwen3.5-2b 754, d1-3b-q6_k 419,
qwen3.5-4b 298). And north-micro-vision, three runs back to back after a
rest, `--no-warm` as the shelf ran it, read 709, 731 and 726. The shelf's
three, two minutes into other files, read 708, 479 and 497.

## 2026-10-26: the probe's check runs on its own

tests/probecheck.py moved out of `make check-det` into `make check-probe`,
which `make check` runs after both of its streams, with none of the check's
own jobs beside it. `make check FULL=1 -j8` on 9b9d807 had run it inside
the engine stream, whose checks the -j8 started all at once, beside the
niced stream and an Android emulator: a load of about 48 on the desktop's
32 cpus. Just after, alone, at a load of 6.5, `make check-det` ran it
again:

| case | in the stream (load 48) | alone (load 6.5) |
|---|---|---|
| no injection | 2/2, 3 of 3 | 2/2, 3 of 3 |
| 50 ms in 2/2's first probe token | 2/2, 1 of 3 at the first try; one more on the second; the third 1/1 twice | 2/2, 3 of 3 |
| 50 ms in 1/1's first probe token | 2/2, 3 of 3 | 2/2, 3 of 3 |
| 2/2 slow in the probe, 1/1 after it | 2/2, 1 of 3 at the first try; one more on the second; the other 1/1 twice | 2/2, 3 of 3 |

Without an injection 2/2's tokens read 4.6-7.3 ms in the stream and 2.9-3.5
alone, 1/1's 6.6-11.2 and 3.6-4.4: the 1.2-1.3x between the pairs, which
the cases rest on, was inside the stream's spread. The check's gate (every
uninjected run picks 2/2, or SKIP) passed in the stream all the same, so it
does not catch a load like this one.

## 2026-10-27: the High QoS tag on a second program, and a thread's own

pktito-windows' run, 2026-10-27. pktito is a speech-to-text program with
its own neon-dp engine (clang 23.1.4). It ran on Snappy (X Elite X1E78100,
Windows 11 Home 26200, on AC, Balanced with the Best performance overlay),
over ssh in session 0, each run after a quiet check (every other process
under 1.0 s of CPU per 3 s). "Busy" is the sum of the busy fractions of
cpus 0-3 (the four Windows calls EfficiencyClass 0) and of cpus 4-11, read
once a second.

pktito-cli 0.9.2 against 0.9.3, which makes the call pn_os_user_initiated
makes (SetProcessInformation, ProcessPowerThrottling, control mask 1, state
mask 0) for the length of a job. 12 threads. AliceBench chapter 1 (10:41 of
audio), five rounds alternating which build went first; then a 1:04:04 file
of six copies of it, two rounds:

| | 0.9.2 | 0.9.3 |
|---|---|---|
| 10:41, median of five | 9.36 s (9.30-12.14) | 5.07 s (5.04-5.24) |
| busy after the first 3 s, cpus 0-3 / 4-11 | 3.9-4.0 / 0.1 | 3.5-3.7 / 7.2-7.4 |
| 1:04:04, two runs | 72.48, 73.11 s | 38.38, 46.27 s |

0.9.2 packs onto cpus 0-3 as the pool did, after its first 3 s, or from the
start in its 12.14 s run; the tag spreads it over all twelve, 1.85x faster
on the chapter. The cause is the windowless process, not pinfer's pool.

Then a thread's own opt-out, with the process's left alone: libpktito's
`pktito-c bench` (best of five, a 10-minute WAV, default threads), three
rounds rotating the build order and a fourth that read each busy thread's
ThreadPowerThrottling state 5 s in. 98a54d1 sets nothing. c42738d calls
SetThreadInformation (ThreadPowerThrottling, control mask 1, state mask 0)
on every thread that works. 79af521 is c42738d with an encoder race that
picks 12 threads where the old rule picked 8.

| build | busy threads' state | busy, cpus 0-3 / 4-11 | best of five, four rounds |
|---|---|---|---|
| 98a54d1 | 8, system-managed | 3.9 / 0.1 | 9.01, 11.40, 11.36, 8.92 s |
| c42738d | 8, opted out | 2.0 / 5.8-5.9 | 5.79, 5.96, 6.24, 5.85 s |
| 79af521 | 12, opted out | 3.6 / 7.3-7.4 | 4.94, 4.44, 4.73, 4.69 s |

So each working thread's own call is enough. That is what a library can
do where it cannot set its host process's QoS; pinfer is a program and
keeps the process-wide call. Whether a single thread left system-managed
slows the rest was not isolated. The runs and the per-second samples are on
Snappy, in C:\pktito-test\ab-093\runs and C:\pktito-test\libpktito-qos\runs.

### The screen on, the same day

The runs above went with Snappy's screen off and the session locked.
pktito-windows ran them again with the session unlocked and the screen held
on by a process in it (ES_DISPLAY_REQUIRED alone, no pktito window open),
on AC with the battery at 98%, Best performance, over ssh in session 0, a
quiet check before each run, and Snappy still warm from the window test
below. Chapter 1, four rounds alternating which build went first:

| | 0.9.2 | 0.9.3 |
|---|---|---|
| 10:41, four runs | 9.40, 11.78, 10.81, 12.47 s (median 11.30) | 5.08, 5.57, 5.57, 6.84 s (median 5.57) |
| busy after the first 3 s, cpus 0-3 / 4-11 | 4.0 / 0.1-0.2 | 3.5-3.7 / 6.1-7.2 |

2.0x, against 1.85x with the screen off; both builds read slower than in
that set, which pktito-windows puts down to the heat. libpktito's pair, one
round on the 10-minute WAV, best of five: 98a54d1 8.992 s, packed (3.9 /
0.1), and c42738d 6.412 s, spread (2.0 / 5.8). So the screen's state is not
the cause: with it on, the windowless process packs as it did with it off.

The window test, run by hand on the desktop just before (both versions of
pktito's app, in focus and minimised, on AC, the screen on, 64 minutes of
audio a run): no run packed, and cpus 4-11 were busy in every one (3.3-6.1
cpus), 0.9.2 minimised with no opt-out among them. On AC, then, a minimised
window is not the packing case.

### On battery

Then unplugged, in Windows' default mode on battery (Balanced), the screen
on and the session unlocked. pktito's app was handed the same 1:04:04 a
run, in focus or minimised, two rounds:

| | 0.9.2 | 0.9.3 |
|---|---|---|
| minimised | 357.4, 400.2 s, packed (3.9 / 0.0-0.1) | 75.2, 75.1 s |
| in focus | 74.8, 85.9 s | 70.3, 69.5 s |

0.9.3 never packed. On battery a minimised window is the packing case too,
about five times slower than the same build in focus, and the process-wide
opt-out removes it there as it does over ssh. pktito-cli over ssh on
battery packed as it does on AC: 0.9.2 read 51.92 s on chapter 1 (9.36 s
on AC, the first set above), and 0.9.3 read 9.89 and 12.19 s (5.07 s on
AC), with cpus 8-11 at 0-1% in its runs, as if Windows had parked a whole
cluster on battery. That set is noisy: svchost and Defender were busy,
every quiet check failed, and it stopped after three runs.

So, as far as these runs go, Windows packs a process it judges to be in
the background onto the cpus it calls efficient (0-3 on Snappy). Over ssh
that is every run; with a window, it is a minimised one on battery. An
explicit opt-out of execution-speed throttling keeps it off, whether for
the process (pn_os_user_initiated, pktito 0.9.3) or on each working thread
(libpktito c42738d).
