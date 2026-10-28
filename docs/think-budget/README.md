# How long the medium reasoning budget is: the measurement

`gen.think.budget` is the number of reasoning tokens a request with
`reasoning_effort: "medium"` gets before the engine closes the block for the
model and lets it answer (low halves it, high doubles it; `core/serve.c`).
Until this measurement no file carried one and every model got 384. This
directory is how each file's number was chosen, 2026-10-19/20, on the 9950X
desktop with its RTX 5090.

## What a budget is, and so what was measured

The model is never told the budget and cannot aim at it. The engine lets it
reason as it would, and at token B feeds THINK_FORCE ("Considering the
limited time by the user, I have to give the solution based on the thinking
directly now."), the closing marker and whatever the template puts after it,
then samples the answer. So a run at budget B is the model's *unbounded*
trace truncated at B, plus that close, plus a fresh answer. That is what was
measured:

1. **A** — each question with thinking on and no budget short of a cap of
   8192 reasoning tokens (and 2048 more for the answer), at the file's own
   `gen.think.*` sampling, two seeds.
2. **B** — for every trace that reasoned at least B tokens, its first B
   reasoning tokens, the forced close exactly as `pn_gen_set_think` builds it
   (each piece tokenised on its own), and a new answer of up to 2048 tokens.
   A trace that closed before B *is* the run at B: same prefix, the budget
   never fires. The grid is 256, 384, 512, 768, 1024, 1536, 2048, 3072,
   4096, 6144 and the cap.
3. **C** — thinking off, at the file's plain `gen.*` sampling, where the
   template has a switch.

Accuracy at B is paired over questions (each question's mean over its seeds)
against the cap run: `d` is the difference in points, `t` its paired t.

Question sets (`getdata.py`): GSM8K test, MATH-500 and ARC-Challenge test,
each shuffled with seed 0 and the first 150 taken (100 for the two 9B files,
40 and 30 for Spark-X2.5 1.7B and 4B, which ran on the CPU). Prompts end
"Please reason step by step, and put your final answer within \boxed{}"
(ARC: "Answer with the letter of the correct option, and put the letter
within \boxed{}"); `tbcommon.grade` reads the last `\boxed{}`, with
math-verify for MATH and a fallback for an unboxed answer that applies to
every mode alike.

## The engine the runs used, and why it stands in for pinfer

Seventeen files at 1800 traces each, most of them several thousand tokens,
is weeks of CPU, so the runs went through vLLM 0.32 on the GPU in bf16, made
to sample the way pinfer does:

- the prompt is pinfer's own rendering (`pinfer --dump-prompt`, `info_all.py`),
  and the HF tokenizer gives pinfer's ids on every one (`tokcheck.py`: 10 of
  10 texts identical per file, the forced close included);
- `pnpen.py` replaces vLLM's penalties with `core/sampler.c`'s: presence over
  every generated id including the reasoning and the forced close (vLLM's own
  forgets a continuation's prefix), and the repetition ratio over the last
  256 ids once per occurrence, held off inside the block;
- MiniCPM5 and LFM2.5-2.6B ship from GGUFs, so their checkpoints are those
  GGUFs dequantised (`gguf2hf.py`): the weights the .pnf was built from;
- Spark-X2.5 has no vLLM path and ran through `pinfer serve` itself
  (`tb_cpu.py`, 3 servers x 4 threads), the continuation as raw
  `/v1/completions` text — exact there because its card asks for no penalty.

The check against the shipped files (`pinfer_check.py`, `compare.py`): 30 of
the same questions through `pinfer` on the CPU, unbounded, one seed.
Gemma 4 E2B q6_k: reasoning length ratio to the GPU run +0.01 in log (t 0.3),
accuracy -1.7 points (t -0.4). Qwen3.5-2B q6_k: +0.18 in log (t 1.7), the
quantised file reasoning somewhat longer, accuracy -8.3 points (t -1.5), so if
anything the shipped file wants *more* room than the curves below give it.

## Results

`tables.md` has every model at every cut point, pooled and per set, with `*`
on the cells whose paired `|t| >= 2` against the cap run; `picks.md` is the
table below; `runs-records.tar.xz` is every trace's record (lengths, which
cuts were taken, correctness of each), which `tb_analyze.py` reads.

What the old 384 cost against the trace left to run, pooled: 3.0 to 13.9
points on every file, `t` from -3.4 to -9.4. On Qwen3.5 it was worse than not
reasoning at all: a cut at 384 answers 8 to 9 points below thinking off on
the 2B, 4B and 9B, and stays below it until 3072, 2048 and 6144. A cut answer there
does not stop: the model carries on reasoning in the content, and on the 2B
35% of answers cut at 384 had not finished 2048 tokens later.

| model | think median / p90 | no-think | 384 | pick | at pick (vs unbounded, t) | unbounded | no answer at pick | mean reasoning at pick | Pi 5 s mean / ceiling | N95 s mean / ceiling |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5-0.8b | 8192 / 8192 | 43.9 | 36.6 | 4096 | 49.7 (-0.8, -0.7) | 50.4 | 50.7% | 3983 | 200 / 206 | 140 / 144 |
| qwen3.5-2b | 7835 / 8192 | 72.2 | 64.1 | 6144 | 76.6 (-1.3, -1.4) | 77.9 | 23.7% | 4811 | 553 / 706 | 388 / 495 |
| qwen3.5-4b | 2885 / 8192 | 90.4 | 81.6 | 6144 | 93.6 (+0.0, 0.0) | 93.6 | 4.1% | 3242 | 705 / 1336 | 484 / 917 |
| qwen3.5-9b | 2631 / 8192 | 94.2 | 86.2 | 6144 | 94.8 (-0.8, -1.9) | 95.7 | 3.0% | 3171 | 1220 / 2363 | 857 / 1661 |
| qwen3.5-9b-mimo26 | 179 / 2860 | 87.8 | 88.3 | 4096 | 92.3 (-0.5, -0.8) | 92.8 | 2.5% | 694 | 267 / 1575 | 188 / 1107 |
| gemma-4-e2b | 524 / 2193 | 87.6 | 86.7 | 3072 | 90.1 (-0.3, -1.3) | 90.4 | 1.4% | 855 | 119 / 427 | 88 / 317 |
| gemma-4-e4b | 474 / 1640 | 87.0 | 89.8 | 3072 | 92.2 (-0.6, -1.7) | 92.8 | 0.7% | 667 | 171 / 788 | 126 / 580 |
| granite-4.2-3b | 669 / 6214 | 80.9 | 81.7 | 6144 | 92.2 (-0.4, -1.4) | 92.7 | 0.3% | 1667 | 293 / 1078 | 214 / 788 |
| granite-4.2-8b | 1062 / 7464 | 86.6 | 84.6 | 6144 | 94.2 (-0.7, -1.7) | 94.9 | 0.8% | 2045 | 852 / 2560 | 620 / 1862 |
| smollm3-3b | 677 / 3844 | 68.0 | 83.2 | 4096 | 91.0 (-0.7, -1.9) | 91.7 | 0.1% | 1230 | 189 / 630 | 138 / 460 |
| lfm2.5-2.6b | 346 / 2486 | - | 55.4 | 2048 | 62.6 (-0.6, -1.2) | 63.1 | 8.3% | 643 | 77 / 247 | 59 / 188 |
| minicpm5-1b | 1694 / 8192 | 51.9 | 56.3 | 6144 | 67.6 (-0.4, -0.7) | 68.0 | 7.6% | 2606 | 106 / 249 | 83 / 195 |
| minicpm5-2b | 1080 / 6567 | 81.0 | 83.3 | 6144 | 92.2 (-0.4, -1.4) | 92.7 | 0.2% | 1923 | 205 / 654 | 153 / 488 |
| spark-x2.5-1.7b | 725 / 8192 | 71.7 | - | 4096 | 84.2 (-0.8, -0.4) | 85.0 | 9.2% | 1579 | 161 / 418 | 121 / 313 |
| spark-x2.5-4b | 454 / 8192 | 85.6 | - | 6144 | 90.0 (-3.3, -1.8) | 93.3 | 4.4% | 1683 | 358 / 1307 | 251 / 917 |
| k2-horizon-0.9b | 344 / 1382 | - | 66.1 | 4096 | 78.6 (-0.1, -0.6) | 78.7 | 0.0% | 603 | - | 22 / 151 |
| k2-horizon-3.7b | 116 / 1019 | - | 87.3 | 6144 | 93.3 (-0.4, -1.4) | 93.8 | 0.0% | 469 | 100 / 1307 | 73 / 960 |

Lengths are reasoning tokens, clamped at the 8192 cap; "no answer" is cut
answers still going after 2048 tokens. Seconds are the reasoning before the
first answer word at the README's decode rates (Pi 5: the two-stage head
column of the 4 GB and 8 GB tables; N95: `bench-db` 2026-10-17, prose),
short-context rates, so a long trace is slower still: the mean over the
questions, then the ceiling, B itself. K2-Horizon-0.9B has no Pi 5 row.
Spark-X2.5 ran on a coarser grid (512, 1024, 2048, 4096, then 6144 added by
`tb_cpu_add.py`).

**The pick** is the smallest B on the grid within one point of the cap run
and not distinguishable from it (`|t| < 2`), pooled over the three sets.
Two files never pass and get the top of the grid: Qwen3.5-2B, 1.3 points
short at 6144 (t -1.4), and Spark-X2.5-4B, 3.3 short (t -1.8, 90 questions),
both still gaining. The pooled pick
is set by MATH-500, where the long traces live; GSM8K and ARC alone plateau
by 256 to 1536 on most files (`tables.md`), and a budget only costs what the
trace actually uses, which is why the mean reasoning at the pick is a
fraction of the pick on every file but Qwen3.5.

**K2-Horizon** has a marker per effort, so its three levels were measured
separately on the 3.7B: the medium marker (`<ifm|think_fast>`, the row
above) plateaus at 6144, the low one (`<ifm|think_faster>`, median 29
reasoning tokens) at 6144 too but loses only 0.6 at 3072, the high one
(`<ifm|think>`) at 3072. Half and twice 6144 cover all three. These runs
also found that K2-Horizon closes a medium or low block with the plain
`</ifm|think>` 97% of the time (874 of 900), which pinfer did not watch for;
`fix_k2.py` re-split the first run on either marker, and `core/chat.c` now
accepts both.

**Low and high stay half and twice.** At half the pick every file keeps most
of what reasoning buys (Gemma 4 E2B -2.2 at 1536, Granite 4.2-3B -3.0 at
3072, SmolLM3 -3.1 at 2048) for half the ceiling; twice the pick is past
the 8192 cap the curves were measured to and only matters on the longest
traces. On Qwen3.5 4B and 9B, though, low (3072) is about what thinking off
gets (91.6 against 90.4, 93.5 against 94.2) for minutes of reasoning, so
there `reasoning_effort: "none"` is the cheaper way to the same answer.

**The engine's fallback** for a file that reasons and has no row is 6144.
Nine of the seventeen picks are 6144, and it is the one point on the grid
where no measured file is distinguishable from its cap run: the furthest is
Spark-X2.5-4B, 3.3 short at t -1.8, the median 0.4. At 4096 Spark-X2.5-4B is
5.6 short (t -2.3) and Qwen3.5-2B 3.4 (t -3.6).

## What this did not change, and the guard that came with it

A larger budget brings back what 384 was there to prevent if the request
cannot hold it: reasoning that fills max_tokens or the context and leaves
content empty. `core/serve.c` now holds a budget that came from
reasoning_effort to half of what is left for the reply (the context after
the prompt, or max_tokens where that is smaller), the rule JSON mode already
applied to any budget (`think_budget` in `core/generate.c`, unchanged: JSON
mode at max_tokens 128 still reasons 64 minus the close). On `serve`'s
default 4096-token context, high effort on a 6144 file reasons at most about
2000 tokens. A `think_budget` the client names is taken as asked.

## Reproducing

The scripts expect the layout they ran in (`~/pinfer-models/tmp/think-budget`,
checkpoints under `~/pinfer-models/dl`, a venv with vLLM, datasets and
math-verify; `tbcommon.py` names the paths). In order: `getdata.py`,
`info_all.py PINFER`, `tokcheck.py PINFER`, `queue.sh`/`queue2.sh` (GPU,
`tb_run.py`), `spark.sh` (CPU, `tb_cpu.py`), `regrade.py`, `fix_k2.py
k2-horizon-3.7b`, `all.sh`, `picks.py`. Nothing here is part of pinfer or
its build; vLLM is a research tool for this measurement, not a dependency.

## 2026-10-23: Nemotron 3.5 Bolt E4B

The same run as E4B's (`tb_run.py nemotron-3.5-bolt-e4b --n
gsm8k=150,math500=150,arc=150 --seeds 2 --cap 8192`, vLLM bf16 on the 5090),
on the prompts pinfer renders for the shipped file's `gemma4-bolt`
template: 900 traces, 2074 cuts, 533 s. Pooled against the cap run, d (t):

| model | think median / p90 | no-think | 1536 | 2048 | 3072 | 4096 | 6144 | unbounded |
|---|---|---|---|---|---|---|---|---|
| gemma-4-e4b (above) | 474 / 1640 | 87.0 | −1.4 (−2.6) | −1.2 (−2.4) | **−0.6 (−1.7)** | −0.8 (−2.3) | −0.2 (−1.0) | 92.8 |
| nemotron-3.5-bolt-e4b | 387 / 1562 | 88.4 | −1.2 (−2.5) | **−0.8 (−1.8)** | −0.8 (−2.3) | −0.4 (−2.0) | −0.1 (−1.0) | 92.2 |

The pick is 2048, the smallest point within a point of the cap run and at
`|t| < 2`. 3072 and 4096 just miss the `t` line, as E4B's 4096 did. Mean
reasoning at 2048 is 607 tokens. MATH-500 alone plateaus at 6144 (93.0
against 93.3), GSM8K at 384 and ARC at 256.

## 2026-10-28: LFM2.5-2.6B again, with the penalty as the engine counts it

The runs above were taken with `pnpen.py` as of `19299a6`, which counted
the repetition penalty the way `core/sampler.c` then did: once per
occurrence over the last 256 generated ids, held off while the block is
open. LFM2.5-2.6B is the only file here whose card asks for a repetition
penalty (1.1); every other file runs at 1.0, where no rule runs, so the
rule can have moved its row alone. Counted once per occurrence the penalty
compounds, and it left an answer unable to restate what its reasoning had
worked out (README, "The penalty counts an id once"). `abf776c` moved the
sampler to every distinct id of the context, the prompt and its template's
tokens among them, once each, as transformers and vLLM count it.
`pnpen.py` now counts it that way, still held while the block is open,
and this run was taken under that rule:

    tb_run.py lfm2.5-2.6b --n gsm8k=150,math500=150,arc=150 --seeds 2 --cap 8192 --mem 0.80 --tag=-ctx

vLLM 0.32 in bf16 on the 5090 at `--mem 0.80`, as on 2026-10-20, with the
same questions, seeds, cap and grid: 900 traces and 2181 cuts in 1728 s,
against 6922 s on 2026-10-20, when most of the time went on answers that
ran on to the 2048-token answer cap. The checkpoint is the GGUF dequantised
by `gguf2hf.py`, as before, with the official repository's `config.json`
beside it: transformers 5.19 writes the GGUF's own config without
`conv_dim` or `architectures`, and vLLM needs both. `tokcheck.py` against
the shipped file, which now carries `tok.ignore_merges`: 0 of 10 texts
differ. The records are `lfm2.5-2.6b-ctx.jsonl` in `runs-records.tar.xz`,
beside the 2026-10-20 run's `lfm2.5-2.6b.jsonl`, and
`tagged.py lfm2.5-2.6b -ctx` reads them the way `tb_analyze.py` and
`summary.py` read the others: into the table below and the rows `tables.md`
and `picks.md` have after the old ones, and against the CPU check below as
`compare.py` compares.

Accuracy at each cut; `*` where the paired `|t| >= 2` against the trace
run to 8192:

| set | reasoning median / p90 | 384 | 1024 | 2048 | 3072 | 4096 | 6144 | to 8192 |
|---|---|---|---|---|---|---|---|---|
| GSM8K | 287 / 1642 | 88.3 | 89.0 | 89.0 | 89.0 | 89.0 | 89.3 | 90.0 |
| MATH-500 | 595 / 7829 | 80.7* | 80.3* | 81.7* | 81.7* | 83.7* | 84.3* | 86.3 |
| ARC | 278 / 1087 | 89.0* | 91.3 | 92.0 | 92.0 | 92.3 | 92.7 | 93.0 |
| pooled | 334 / 2837 | 86.0* | 86.9* | 87.6* | 87.6* | 88.3* | 88.8* | 89.8 |
| pooled, 2026-10-20, once per occurrence | 346 / 2486 | 55.4* | 60.1* | 62.6 | 63.1 | 63.0 | 63.1 | 63.1 |

No point on the grid passes. Pooled, 6144 is 1.0 short of the trace run
to 8192 at `t` −2.7, 4096 1.4 (−2.7) and 2048 2.2 (−4.0), so the file
takes the top of the grid: 6144. MATH-500 is still gaining there (84.3
against 86.3, `t` −2.1). GSM8K and ARC are a point under their cap runs at
2048, closer above it, and not distinguishable from them from 2048 on.
Mean reasoning at 6144 is 965 tokens, 116 s on a Pi 5 at 8.3 tok/s and at
most 740 s, against 643 tokens, 77 s and at most 247 s at 2048 on
2026-10-20. At 6144, 1.3% of the runs are cut there and get no answer
inside the 2048 tokens an answer has; at 2048 on 2026-10-20 it was 8.3%.
The old count read 2048 because it held every answer down, the cap run's
at 63.1 as much as the cuts': with little to gain from more reasoning, a
cut cost little.

The counts, each run under the rule it was taken with (the files at 1.0
under either): ten of the seventeen picks in the table above are 6144, and
three files never pass and take the top of the grid, Qwen3.5-2B,
Spark-X2.5-4B and LFM2.5-2.6B. At 6144 one measured file is now
distinguishable from its cap run, LFM2.5-2.6B at `t` −2.7 and still
gaining; the others stand as the 2026-10-20 text gives them. The engine's
fallback stays 6144, the top of the grid: at 4096 LFM2.5-2.6B is 1.4 short
(`t` −2.7) as well.

The check that the shipped quant reasons and answers like the bf16 run, as
for Gemma 4 E2B and Qwen3.5-2B above
(`pinfer_check.py PINFER lfm2.5-2.6b 10 1 8192 1 8`): 30 of the same
questions, 10 a set, through `pinfer` itself with `abf776c`'s rule and the
shipped `q4_0` file on the 9950X, unbounded (cap 8192), one seed, 8
threads. Against the GPU run's two seeds on those questions the reasoning
length ratio is −0.08 in log (`t` −1.2) and accuracy +5.0 points (`t` 1.1):
29 of the 30 right, against 91.7%. Its records are
`pinfer-lfm2.5-2.6b.jsonl` in `runs-records.tar.xz`.
