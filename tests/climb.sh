#!/bin/sh
# tests/climb.sh HOST MODEL.pnf [N]
#
# The hill-climb measurement: sync the tree to the board, build, run kcheck,
# measure the memory ceiling, then bench N times (default 3) and print
# min/median/max of prefill and decode. Everything a kernel change has to
# show before it is kept.
set -e
HOST=$1; MODEL=$2; N=${3:-3}
[ -n "$HOST" ] && [ -n "$MODEL" ] || { echo "usage: tests/climb.sh HOST MODEL.pnf [N]"; exit 1; }

# The test binaries are excluded for the same reason ./pinfer is: a host-built
# one is the wrong architecture, and rsync would make it look newer than its
# sources so `make` would not replace it.
rsync -a --delete --exclude '*.o' --exclude '*.d' --exclude pinfer --exclude models \
      --exclude tests/kcheck --exclude tests/membw --exclude tests/fp16check --exclude tests/mathcheck \
      --exclude tests/chunkbench --exclude tests/streambw --exclude tests/attnbench \
      --exclude tests/gemvbench --exclude tests/rowbw --exclude tests/snapcheck \
      --exclude tests/jsoncheck --exclude tests/q4kbench --exclude tests/rowhole \
      --exclude .git "$(dirname "$0")/../" "$HOST:pinfer/"
ssh "$HOST" "cd pinfer && make -s && make -s tests/kcheck tests/membw && ./tests/kcheck $MODEL && \
  ./tests/membw $MODEL && \
  for i in \$(seq $N); do ./pinfer bench $MODEL --no-warm 2>/dev/null | grep -E '^(prefill|decode) +:'; done" \
| awk '
  /GB\/s/ { print; next }
  /prefill/ { pp[np++] = $NF == "tok/s" ? $(NF-1) : $NF; next }
  /^decode +:/ { tg[ng++] = $NF == "tok/s" ? $(NF-1) : $NF; next }
  { print }
  function stats(a, n, name,   i, j, t) {
      for (i = 0; i < n; i++) for (j = i + 1; j < n; j++) if (a[j] < a[i]) { t = a[i]; a[i] = a[j]; a[j] = t }
      printf "%-8s min %7.2f  median %7.2f  max %7.2f  tok/s  (n=%d)\n", name, a[0], a[int(n/2)], a[n-1], n
  }
  END { if (np) stats(pp, np, "prefill"); if (ng) stats(tg, ng, "decode") }'
