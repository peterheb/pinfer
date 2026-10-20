#!/bin/sh
# the rest of the GPU runs, after granite-4.2-8b; the 9B files at 100 a set
cd /home/phebert/pinfer-models/tmp/think-budget
while [ ! -f runs/granite-4.2-8b.jsonl ]; do sleep 30; done
sleep 20
run() {  # name tag N extra...
  m=$1; tag=$2; n=$3; shift 3
  if [ -f runs/$m$tag.jsonl ]; then echo "$m$tag: already done"; return; fi
  echo "$m$tag: start $(date +%H:%M)"
  timeout 21600 scripts/vpy scripts/tb_run.py $m --n $n --seeds 2 --cap 8192 --tag=$tag "$@" > logs/$m$tag.log 2>&1
  echo "$m$tag: exit $? at $(date +%H:%M): $(grep -E '^done' logs/$m$tag.log) $(grep -E '^[A-Za-z]*Error' logs/$m$tag.log | tail -1)"
}
N100=gsm8k=100,math500=100,arc=100
N150=gsm8k=150,math500=150,arc=150
run qwen3.5-9b "" $N100
run qwen3.5-9b-mimo26 "" $N100
run minicpm5-1b "" $N150
run k2-horizon-0.9b "" $N150
run k2-horizon-3.7b -high $N150 --effort high
run k2-horizon-3.7b -low $N150 --effort low
run qwen3.5-0.8b "" $N150
