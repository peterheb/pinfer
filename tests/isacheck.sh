#!/bin/sh
# tests/isacheck.sh BINARY [OBJDUMP]
#
# backend/avx2 runs VPDPBUSD only where CPUID says it may (kernels.c, "the
# int8 gemm, by CPU"), and that is only as safe as the binary is separated:
# every instruction a plain AVX2 CPU lacks has to sit in a function that
# nothing reaches except pn_avx2_gemm_i8_avxvnni and _avx512vnni, the two
# entries called only after the check. A compiler that folded a VNNI copy
# of a helper into the plain path (LTO's identical-code folding could) would
# build cleanly, pass kcheck on a VNNI machine, and stop with an illegal
# instruction on an AVX2 CPU without it. This reads the disassembly and says
# whether that happened.
#
# Unsafe: any EVEX instruction (first byte 0x62: AVX-512, which only the
# avx512vnni object may emit) and any VPDPBUSD or VPDPWSSD, in either
# encoding. Fails if a function with one is called or jumped to from a
# function without, or is called by nothing and is not one of the entries.
set -e
BIN=$1; OBJDUMP=${2:-objdump}
[ -n "$BIN" ] || { echo "usage: tests/isacheck.sh BINARY [OBJDUMP]"; exit 2; }
if ! command -v "$OBJDUMP" >/dev/null 2>&1; then
    echo "isacheck: no $OBJDUMP - skipped"; exit 0
fi
"$OBJDUMP" -d "$BIN" | awk '
  /^[0-9a-f]+ <.*>:$/ { fn = $0; sub(/^[0-9a-f]+ </, "", fn); sub(/>:$/, "", fn); next }
  /^ *[0-9a-f]+:/ {
      # "addr: bytes mnemonic operands", in the tabs and spaces GNU objdump
      # and llvm-objdump each lay out their own way; bytes alone are the
      # tail of a long instruction
      ins = $0; sub(/^ *[0-9a-f]+:[ \t]*/, "", ins)
      byte1 = substr(ins, 1, 2)
      while (match(ins, /^[0-9a-f][0-9a-f][ \t]/)) ins = substr(ins, 4)
      gsub(/\t/, " ", ins); sub(/^ +/, "", ins); sub(/^[{]vex[}] +/, "", ins)
      if (ins == "") next
      if ((byte1 == "62" && ins ~ /^v/) || ins ~ /^vpdp(busd|wssd)/) bad[fn] = 1
      if (ins ~ /^(call|jmp)/ && match(ins, /<[^>+]+>/)) {
          t = substr(ins, RSTART + 1, RLENGTH - 2)
          if (t != fn) edge[fn SUBSEP t] = 1
      }
  }
  END {
      n = 0; fail = 0
      for (e in edge) {
          split(e, p, SUBSEP)
          if (p[2] in bad) { called[p[2]] = 1; if (!(p[1] in bad)) {
              print "isacheck: FAIL " p[1] " (plain) reaches " p[2]; fail = 1 } }
      }
      for (f in bad) {
          n++
          if (!(f in called) && f !~ /^pn_avx2_gemm_i8_(avxvnni|avx512vnni)$/) {
              print "isacheck: FAIL " f " has VNNI or EVEX code and is no VNNI entry"; fail = 1 }
      }
      if (!fail) print "isacheck: ok, " n " functions with VNNI or EVEX code, all behind the two entries"
      exit fail
  }'
