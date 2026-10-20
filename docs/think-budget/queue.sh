#!/bin/sh
# GPU runs, one model after another; a model already in runs/ is skipped
cd /home/phebert/pinfer-models/tmp/think-budget
N=${N:-gsm8k=150,math500=150,arc=150}
for m in "$@"; do
  if [ -f runs/$m.jsonl ]; then echo "$m: already done"; continue; fi
  echo "$m: start $(date +%H:%M)"
  timeout 21600 scripts/vpy scripts/tb_run.py $m --n $N --seeds 2 --cap 8192 > logs/$m.log 2>&1
  echo "$m: exit $? at $(date +%H:%M): $(grep -E '^done' logs/$m.log) $(grep -E '^[A-Za-z]*Error' logs/$m.log | tail -1)"
done
