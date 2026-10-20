#!/bin/sh
# every finished run through the analysis; tables to tables.md
cd /home/phebert/pinfer-models/tmp/think-budget
M="qwen3.5-0.8b qwen3.5-2b qwen3.5-4b qwen3.5-9b qwen3.5-9b-mimo26 gemma-4-e2b gemma-4-e4b granite-4.2-3b granite-4.2-8b smollm3-3b lfm2.5-2.6b minicpm5-1b minicpm5-2b spark-x2.5-1.7b spark-x2.5-4b k2-horizon-0.9b k2-horizon-3.7b k2-horizon-3.7b-low k2-horizon-3.7b-high"
have=""
for m in $M; do [ -f runs/$m.jsonl ] && have="$have $m"; done
scripts/vpy scripts/tb_analyze.py $have > /dev/null
{
for s in all gsm8k math500 arc; do scripts/vpy scripts/summary.py $s; echo; done
scripts/vpy scripts/at_budget.py 384 1024 2048 3072 4096 6144
} > tables.md
cat tables.md
