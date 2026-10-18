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
