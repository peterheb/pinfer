#!/bin/sh
# Every model file through the two checks that notice a broken build:
#
#   tests/sweep.sh TEXT [MODELS_DIR]
#
# `smoke.py` says whether generation stops on its own; perplexity over TEXT says
# whether what it generates is language - a file decoding through the wrong
# matrix reads in the hundreds of thousands where a sound one reads 6 to 45 on
# a page of English, and stops just the same. The embedder and reranker have no
# turn to end and no next token to score, so they get their reference checks
# instead when their checkpoints are beside the others in HFDIR.
#
# `make check` covers CHECK_MODELS, which is a sample chosen for the templates
# and tokenizers it exercises; this is the whole shelf, and it is what would
# have caught the Qwen3.5-9B that shipped without its head on 2026-09-15.
set -u
text=$1; dir=${2:-models}; hf=${HFDIR:-$HOME/pinfer-models/dl}
py=${PYTHON:-python3}
printf "%-26s %9s  %-14s %s\n" model MB smoke perplexity
bad=0
for f in "$dir"/*.pnf; do
  id=$(basename "$f" .pnf); mb=$(stat -Lc%s "$f" | awk '{printf "%.1f", $1/1e6}')
  case $id in
    qwen3-embedding-*) [ -d "$hf/Qwen3-Embedding-0.6B" ] && printf "%-26s %9s  embedcheck: %s\n" "$id" "$mb" "$($py tests/embedcheck.py "$f" "$hf/Qwen3-Embedding-0.6B" 2>&1 | tail -1)"; continue;;
    qwen3-reranker-*)  [ -d "$hf/Qwen3-Reranker-0.6B" ] && printf "%-26s %9s  rerankcheck: %s\n" "$id" "$mb" "$($py tests/rerankcheck.py "$f" "$hf/Qwen3-Reranker-0.6B" 2>&1 | tail -1)"; continue;;
  esac
  s=$($py tests/smoke.py "$f" 2>&1 | tail -1 | cut -c1-14)
  p=$(./pinfer ppl "$f" "$text" 2>&1 | grep '^perplexity' | sed 's/.*: //')
  printf "%-26s %9s  %-14s %s\n" "$id" "$mb" "$s" "$p"
  case $s in PASS*) ;; *) bad=$((bad+1));; esac
  # a page of English past 100 is not a quantization cost, it is a broken file
  awk -v p="${p:-999999}" 'BEGIN{exit !(p+0 > 100)}' && { echo "   ^ perplexity $p: this file is broken"; bad=$((bad+1)); }
done
echo "sweep: $bad problem(s)"
[ "$bad" = 0 ]
