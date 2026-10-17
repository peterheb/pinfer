#!/bin/sh
# Benchmark records for sharing: `pinfer bench --json` over a list of models,
# three runs each, run here on the board, written one JSON record per line
# to results-<host>.jsonl, the same records the Windows stick's bench.ps1
# writes.
#
#   examples/bench-record.sh                       every models/*.pnf
#   examples/bench-record.sh models/qwen3.5-0.8b.pnf ...
#   IMAGE=photo.jpg examples/bench-record.sh       also time a picture on
#                                                  the files that see
#
# A record is {"schema":1, "kind":"bench", "run":N, "machine":{...},
# "bench":{...}}, where "bench" is pinfer's own record, untouched. The
# machine is described by its parts (CPU, board, RAM, OS, governor, the
# Pi's throttle flags) and never by name: no host name, user or address goes
# into a record, so the file can be shared as it is. The host name only
# names the file, which stays on this machine.
#
# The first run of a model reads it from disk and the next two show the
# steady speed, so quote the best of the three, as everywhere else here.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PINFER=${PINFER:-$ROOT/pinfer}
OUT=${OUT:-results-$(hostname -s 2>/dev/null || hostname).jsonl}
[ -x "$PINFER" ] || { echo "no $PINFER: run make first, or set PINFER"; exit 1; }
[ $# -gt 0 ] || set -- "$ROOT"/models/*.pnf

# a JSON string: backslash and quote escaped, control characters dropped
js() { printf '"%s"' "$(printf '%s' "$1" | tr -d '\000-\037' | sed 's/\\/\\\\/g; s/"/\\"/g')"; }

first() { sed -n "s/^$2[[:space:]]*:[[:space:]]*//p" "$1" 2>/dev/null | head -n 1; }

if [ -r /proc/cpuinfo ]; then
    cpu=$(first /proc/cpuinfo 'model name')
    # Arm boards name the core in lscpu, not in /proc/cpuinfo
    [ -n "$cpu" ] || cpu=$(LC_ALL=C lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -n 1)
    board=$(tr -d '\000' < /proc/device-tree/model 2>/dev/null || true)
    ram=$(awk '/^MemTotal/ { printf "%.1f", $2 / 1048576 }' /proc/meminfo)
    os=$(. /etc/os-release 2>/dev/null && printf '%s' "$PRETTY_NAME")
    os="$os $(uname -r)"
    gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true)
else                                                  # macOS
    cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)
    board=$(sysctl -n hw.model 2>/dev/null || true)
    ram=$(sysctl -n hw.memsize 2>/dev/null | awk '{ printf "%.1f", $1 / 1073741824 }')
    os="macOS $(sw_vers -productVersion 2>/dev/null)"
    gov=
fi
threads=$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc)
exe=$( (sha256sum "$PINFER" 2>/dev/null || shasum -a 256 "$PINFER") | cut -d' ' -f1)

# the Pi's firmware flags: 0x0 is a run that never throttled or ran short
# of voltage; anything else says the numbers are not the board's own
throttled() { vcgencmd get_throttled 2>/dev/null | sed 's/^throttled=//' || true; }

machine() {
    printf '{"cpu":%s,"board":%s,"threads":%s,"ram_gb":%s,"os":%s,"arch":%s,' \
        "$(js "$cpu")" "$(js "$board")" "$threads" "${ram:-0}" "$(js "$os")" "$(js "$(uname -m)")"
    printf '"governor":%s,"throttled":%s,"exe_sha256":%s}' \
        "$(js "$gov")" "$(js "$(throttled)")" "$(js "$exe")"
}

: > "$OUT"
for m in "$@"; do
    for run in 1 2 3; do
        echo "$(basename "$m"), run $run of 3" >&2
        rec=$("$PINFER" bench "$m" ${IMAGE:+--image "$IMAGE"} --json 2>/dev/null) || {
            echo "  pinfer bench failed on $m" >&2; continue; }
        # a pinfer from before bench --json prints its lines here instead
        case $rec in "{"*) ;; *) echo "  $PINFER wrote no record: rebuild it" >&2; exit 1 ;; esac
        printf '{"schema":1,"kind":"bench","date":"%s","run":%d,"machine":%s,"bench":%s}\n' \
            "$(date +%Y-%m-%dT%H:%M:%S%z)" "$run" "$(machine)" "$rec" >> "$OUT"
    done
done
echo "wrote $OUT" >&2
