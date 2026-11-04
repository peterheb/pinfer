#!/bin/bash
# Uploads files to the bunny.net storage zone behind models.pinfer.dev, each
# under the first twelve hex digits of its SHA-256:
#
#     tools/models-upload.sh [--expect SUMS] STORAGE_HOST ZONE FILE...
#
# An address is then one file forever: a new build or a retag is a new
# address, nothing is overwritten, and the CDN can keep every file without a
# purge. models.json's build.url and license.texts are these addresses. The
# layout and the checks are pktito's (scripts/models-upload.sh, for
# models.pktito.net).
#
# STORAGE_HOST is the zone's own storage endpoint (ny.storage.bunnycdn.com for
# models-pinfer-dev: FTP & API Access in the dashboard; pktito found the plain
# storage.bunnycdn.com refusing a zone's password), or a whole base URL, as
# tests/uploadcheck.py gives it. The zone's password is read from
# BUNNY_STORAGE_KEY_FILE (by default ~/.config/pinfer/bunny-storage.key, mode
# 600) and handed to curl on its standard input, so it reaches no command line
# and nothing here prints it.
#
# bunny refuses an upload whose bytes do not hash to the Checksum sent with
# them, and the zone's listing is then read back for the file's size and
# SHA-256. A file the zone already holds that way is not sent again, so a run
# that stops part way through the 88 GB of models can simply be run again.
# --expect SUMS, the output of sha256sum, refuses before anything is sent a
# file whose hash is not the one SUMS lists for its name: a copy on a stick
# that is not the file the release describes.
set -euo pipefail
sums=
if [ "${1:-}" = --expect ]; then sums=$2; shift 2; fi
[ $# -ge 3 ] || { echo "usage: $0 [--expect SUMS] STORAGE_HOST ZONE FILE..." >&2; exit 2; }
host=$1 zone=$2
shift 2
case $host in *://*) base=$host ;; *) base=https://$host ;; esac
keyfile=${BUNNY_STORAGE_KEY_FILE:-$HOME/.config/pinfer/bunny-storage.key}
key=$(tr -d ' \r\n' < "$keyfile")
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -c1-64; }
auth() { printf 'header = "AccessKey: %s"\n' "$key"; }
# what the zone holds as FOLDER/NAME, "LENGTH SHA256", from the folder's
# listing: [{"ObjectName": ..., "Length": ..., "Checksum": ...}]; nothing
# for a folder that is not there, which bunny answers with a 404
holds() {
    auth | curl -sS -K - "$base/$zone/$1/" 2>/dev/null | python3 -c '
import json, sys
try:
    listed = json.load(sys.stdin)
except ValueError:
    listed = []
for o in listed if isinstance(listed, list) else []:
    if isinstance(o, dict) and o.get("ObjectName") == sys.argv[1]:
        print(o.get("Length"), (o.get("Checksum") or "").lower())
        break
' "$2" || true
}

hs=()
for f in "$@"; do
    h=$(sha "$f")
    if [ -n "$sums" ]; then
        name=$(basename "$f")
        want=$(awk -v n="$name" '{ p = $2; sub(/^.*\//, "", p) } p == n { print $1; exit }' "$sums")
        [ "$want" = "$h" ] || { echo "$f: SHA-256 $h, where $sums lists ${want:-nothing} for $name" >&2; exit 1; }
    fi
    hs+=("$h")
done
i=0
for f in "$@"; do
    h=${hs[$i]}; i=$((i + 1))
    name=$(basename "$f") dir=${h:0:12}
    size=$(wc -c < "$f" | tr -d ' ')
    if [ "$(holds "$dir" "$name")" = "$size $h" ]; then
        printf '%s/%s  %s bytes, already there\n' "$dir" "$name" "$size"
        continue
    fi
    case $name in *.txt|*.md) type="text/plain; charset=utf-8" ;; *) type=application/octet-stream ;; esac
    t0=$(date +%s)
    { auth; printf 'header = "Checksum: %s"\n' "$(tr a-f A-F <<< "$h")"; } |
        curl --fail-with-body -sS -K - -T "$f" -H "Content-Type: $type" "$base/$zone/$dir/$name" > /dev/null
    got=$(holds "$dir" "$name")
    [ "$got" = "$size $h" ] ||
        { echo "$name: the zone holds ${got:-nothing} in $dir/, not $size bytes with SHA-256 $h" >&2; exit 1; }
    s=$(( $(date +%s) - t0 )); [ "$s" -gt 0 ] || s=1
    printf '%s/%s  %s bytes, SHA-256 checked, %ss, %s MB/s\n' "$dir" "$name" "$size" "$s" "$(( size / 1000000 / s ))"
done
