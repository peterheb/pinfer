---
name: kernel-hillclimb
description: Measure-edit-measure loop for one pinfer backend or arch file on a real board. Use when asked to speed up a backend (backend/neon-dp, backend/neon, ...), close a gap to the membw ceiling, or tune a kernel; never for readability edits.
---

# Kernel hill-climb

A backend is one file that is allowed to be dense, because everything else in
the tree is not. This skill is how that file gets faster without anyone
believing a change that was not measured.

## Setup (once per session)

1. Pick the board and the file: `HOST=<ssh host>`, `FILE=backend/<name>/kernels.c`
   (or one `arch/*.c`). Only that file changes during the climb.
2. Baseline, on the board:
   ```
   tests/climb.sh HOST MODEL.pnf      # make, kcheck, membw, bench x3 -> medians
   ```
   Record the ceiling (`membw` GB/s), the decode and prefill medians, and the
   file's read-bytes-per-token (`pinfer bench` prints it). Decode's ceiling is
   `bytes / membw`; write down how far off it is. If decode is already within
   2% of the ceiling, stop: the remaining time is F (attention, barriers,
   norms), and that is not in this file.
3. Open a log at `backend/<name>/CLIMB.md` (or append): board, kernel version,
   model file, baseline row.

## The loop

For each hypothesis, one at a time:

1. State it in one line in CLIMB.md before editing ("q4 decode: fold the min
   term into the accumulator vector instead of a scalar FMA per block").
2. Edit only `FILE`.
3. `tests/climb.sh HOST MODEL.pnf`. kcheck must pass; if it fails, the change
   is wrong, not slow: fix or revert before measuring anything.
4. Compare medians. Keep if decode improved by more than the run-to-run spread
   (climb.sh prints min/median/max; a change smaller than max-min is noise).
   Prefill regressions of more than 3% are a reason to reject a decode win
   unless the log says why it is worth it.
5. Write the row: hypothesis, decode, prefill, kept/reverted, one-line reason.
   Reverted rows stay in the log; they are the cheapest thing to hand the
   next person.

Rules of evidence:
- Three runs minimum, medians reported, spread shown.
- Any change that alters arithmetic (accumulation order, rounding, fusing a
  scale) needs a paired perplexity check: `pinfer ppl --dump-nll` before and
  after on the same text, `pinfer-tools nllcmp`, and |t| < 2 to claim "no
  quality change".
- No prefetch, unrolling, or alignment claims without the number; the A76
  prefetcher, for instance, measured 1-5% slower with PRFM at every distance.
- Read the existing comments in the file first: each kept trick has its
  measurement next to it, and the log of what was already tried and lost.

## Ending

Squash the kept edits into one commit whose message carries the before/after
table. Move the CLIMB.md summary rows into the backend file's header comment
if they explain a non-obvious line of code; leave the rest in CLIMB.md.
