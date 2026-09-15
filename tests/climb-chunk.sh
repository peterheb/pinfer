#!/bin/sh
# tests/climb-chunk.sh HOST [REPS] [MODEL.pnf ...]
#
# The small-T half of the hill-climb: sync the tree to the board, build, run
# kcheck, then run tests/chunkbench on each model. What a chunk of T tokens at
# a decode position costs is what prompt-lookup decoding pays to verify T-1
# drafted tokens, so this is the number that says whether that is worth
# building. Defaults to the three models the small-T climb was run on.
#
# Same exclusion rule as climb.sh: a host-built test binary is the wrong
# architecture and rsync would make it look newer than its sources.
set -e
HOST=$1; shift || true
REPS=${1:-12}; [ $# -gt 0 ] && shift || true
[ -n "$HOST" ] || { echo "usage: tests/climb-chunk.sh HOST [REPS] [MODEL.pnf ...]"; exit 1; }
MODELS=${*:-"models/minicpm5-1b.pnf models/qwen3.5-0.8b.pnf models/lfm2.5-350m.pnf"}

rsync -a --delete --exclude '*.o' --exclude '*.d' --exclude pinfer --exclude models \
      --exclude tests/kcheck --exclude tests/membw --exclude tests/fp16check \
      --exclude tests/chunkbench \
      --exclude .git "$(dirname "$0")/../" "$HOST:pinfer/"
ssh "$HOST" "cd pinfer && make -s && make -s tests/kcheck tests/chunkbench && \
  echo \"governor \$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) \
throttled \$(vcgencmd get_throttled) load \$(cut -d' ' -f1-3 /proc/loadavg)\" && \
  ./tests/kcheck $(set -- $MODELS; echo $1) && \
  for m in $MODELS; do echo \"== \$m\"; ./tests/chunkbench \$m $REPS; done"
