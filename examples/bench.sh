#!/bin/sh
# The board loop as a table: bench a list of models N times each and print
# medians in the README's column order.
#
#   examples/bench.sh [-n N] pi5 models/lfm2.5-350m.pnf models/minicpm5-1b.pnf
#   examples/bench.sh [-n N] --local models/smollm2-360m.pnf
#
# The model paths are paths on the board (models/ is not synced). --local runs
# the same thing here instead, which is how the parsing is tested without a
# board. N defaults to 3; take the median, never one run.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
N=3
if [ "$1" = "-n" ]; then N=$2; shift 2; fi
HOST=$1
[ -n "$HOST" ] && [ -n "$2" ] || { echo "usage: examples/bench.sh [-n N] HOST|--local model.pnf ..."; exit 1; }
shift

# One `make remote` syncs the tree and builds it on the board; the bench it
# runs on the way past is thrown away, the loop below is the measurement.
[ "$HOST" = "--local" ] || make -s -C "$ROOT" remote HOST="$HOST" MODEL="$1" >/dev/null

runs() {   # N bench runs of one model, wherever it lives
    if [ "$HOST" = "--local" ]; then
        i=1; while [ "$i" -le "$N" ]; do "$ROOT/pinfer" bench "$1" --no-warm 2>/dev/null; i=$((i+1)); done
    else
        ssh "$HOST" "cd pinfer && for i in \$(seq $N); do ./pinfer bench $1 --no-warm 2>/dev/null; done"
    fi
}

echo "| model | read/token | prefill | decode | lookup |"
echo "|---|---|---|---|---|"
for m in "$@"; do
    runs "$m" | awk -v name="$(basename "$m" .pnf)" '
      # every rate line is "... = <number> tok/s", so one pattern reads all three
      function rate(s) { match(s, /= *[0-9.]+/); return substr(s, RSTART + 1, RLENGTH - 1) + 0 }
      function med(a, n,   i, j, t) {
          for (i = 0; i < n; i++) for (j = i + 1; j < n; j++)
              if (a[j] < a[i]) { t = a[i]; a[i] = a[j]; a[j] = t }
          return n ? sprintf("%.1f tok/s", a[int(n / 2)]) : "-"
      }
      # "584.9 MB read per token", or "584.9 MB (+37.8 state) read per token"
      /^weights/ { bytes = $0; sub(/^weights *: */, "", bytes); sub(/ *read per token$/, "", bytes) }
      /^prefill/ { p[np++] = rate($0) }
      /^decode/  { d[nd++] = rate($0) }
      /^lookup/  { l[nl++] = rate($0) }
      END { printf "| %s | %s | %s | %s | %s |\n", name, bytes, med(p, np), med(d, nd), med(l, nl) }'
done
