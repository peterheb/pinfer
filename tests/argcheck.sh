#!/bin/sh
# Every number a flag takes is held to its range before a model is opened:
# each line below must stop pinfer with exit 1 and a line naming the flag,
# and the good values must get past the options to the model lookup.
# Usage: tests/argcheck.sh ./pinfer
P=${1:-./pinfer}
fail=0
cpus=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
bad() {   # flag-and-value..., the word the error must contain
    want=$1; shift
    out=$("$P" "$@" 2>&1); rc=$?
    case "$rc:$out" in
        1:*"$want"*) ;;
        *) echo "FAIL: pinfer $* -> exit $rc: $out"; fail=1 ;;
    esac
}
for t in 0 -1 8x "" $((cpus * 100)); do bad -t run -t "$t" hi; done
bad --threads run --threads 0 hi
bad -c run -c 0 hi
bad -n run -n -2 hi
bad --temp run --temp -0.5 hi
bad --temp run --temp nan hi
bad --temp run --temp inf hi
bad --top-p run --top-p 1.5 hi
bad --top-k run --top-k -1 hi
bad --min-p run --min-p 2 hi
bad --repeat run --repeat 0 hi
bad --repeat run --repeat -1 hi
bad --seed run --seed -1 hi
bad --seed run --seed 99999999999999999999999 hi
bad --draft run --draft 16 hi
bad --think-budget run --think-budget -5 hi
bad --image-tokens run --image-tokens -1 hi
bad --steer-scale run --steer-scale 1e999 hi
bad --dims embed --dims -3 hi
out=$(PN_THREADS=$((cpus * 100)) "$P" run hi 2>&1); rc=$?
case "$rc:$out" in 1:*PN_THREADS*) ;; *) echo "FAIL: PN_THREADS=$((cpus * 100)) -> exit $rc: $out"; fail=1 ;; esac
bad -p serve -p 70000
bad -p serve -p http
bad -t serve -t 0
bad "unknown option" serve --bogus
bad "needs a value" serve -c
# good values reach the model lookup (no model here, so that is where they stop)
for ok in "-t 1" "-t $cpus" "-c 512" "-n -1" "--temp 0" "--top-p 1" "--seed 18446744073709551615"; do
    out=$(cd /; "$P" run $ok hi 2>&1)
    case "$out" in *"$(echo $ok | cut -d' ' -f1)"*) echo "FAIL: pinfer run $ok -> $out"; fail=1 ;; esac
done
[ $fail = 0 ] && echo "argcheck: ok"
exit $fail
