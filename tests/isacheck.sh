#!/bin/sh
# tests/isacheck.sh BINARY [OBJDUMP]
#
# backend/avx2 runs VPDPBUSD and AMX's tiles only where CPUID says it may
# (kernels.c, "the int8 gemm, by CPU"), and that is only as safe as the
# binary is separated: every instruction a plain AVX2 CPU lacks has to sit in
# a function that nothing reaches except pn_avx2_gemm_i8_avxvnni,
# _avx512vnni and _amx, the entries called only after the check, and every
# tile instruction behind _amx alone, since a CPU with AVX-512 VNNI need not
# have AMX. A compiler that folded a VNNI copy of a helper into the plain
# path (LTO's identical-code folding could) would build cleanly, pass kcheck
# on a VNNI machine, and stop with an illegal instruction on an AVX2 CPU
# without it. This reads the disassembly and says whether that happened.
#
# Unsafe: any EVEX instruction (first byte 0x62: AVX-512, which only the
# avx512vnni and amx objects may emit), any VPDPBUSD or VPDPWSSD, in either
# encoding, and any AMX instruction (LDTILECFG, TILELOADD, TDPB*, ...; VEX
# encoded, so the first test does not see them). Fails if a function with
# one is called or jumped to from a function without, or is called by
# nothing and is not one of the entries; and the same again for AMX code
# alone, whose one entry is pn_avx2_gemm_i8_amx.
set -e
BIN=$1; OBJDUMP=${2:-objdump}
[ -n "$BIN" ] || { echo "usage: tests/isacheck.sh BINARY [OBJDUMP]"; exit 2; }
if ! command -v "$OBJDUMP" >/dev/null 2>&1; then
    echo "isacheck: no $OBJDUMP - skipped"; exit 0
fi
"$OBJDUMP" -d "$BIN" | awk '
  BEGIN {
      # gcc may split an entry, the early return kept and the body moved to
      # a local pn_avx2_gemm_i8_amx.part.0 (or .cold) that only the entry
      # calls: gcc 15 does, once the tiles are taken at the top of the
      # gemm. A piece of an entry is that entry here.
      piece = "([.](part|cold)([.][0-9]+)?)?$"
      entry = "^pn_avx2_gemm_i8_(avxvnni|avx512vnni|amx)" piece
      amx_entry = "pn_avx2_gemm_i8_amx"; amx_piece = "^" amx_entry piece
  }
  # A function is its address, and its name is for the messages: LTO can
  # leave two local functions of one name (each object'"'"'s copy of a static
  # helper, both called dot_q40_i8), only one of which holds VNNI code.
  function addr(h) { sub(/^0x/, "", h); sub(/^0+/, "", h); return h }
  /^[0-9a-f]+ <.*>:$/ {
      fn = addr($1); nm = $0; sub(/^[0-9a-f]+ </, "", nm); sub(/>:$/, "", nm)
      name[fn] = (fn in name) ? name[fn] "/" nm : nm
      # an entry counts as unsafe code by name, whatever it was compiled
      # into, so that a plain function calling one is caught as well
      if (nm ~ entry) { bad[fn] = 1; isentry[fn] = 1 }
      if (nm ~ amx_piece) { amx[fn] = 1; isamx[fn] = 1; seen_amx = 1 }
      next
  }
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
      if (ins ~ /^(ldtilecfg|sttilecfg|tileloadd|tilestored|tilezero|tilerelease|tdpb)/) {
          bad[fn] = 1; amx[fn] = 1; tiles++ }
      if (ins ~ /^(call|jmp)/ && match(ins, /[0-9a-fx]+ <[^>+]+>/)) {
          t = substr(ins, RSTART, RLENGTH); sub(/ .*/, "", t); t = addr(t)
          if (t != fn) edge[fn SUBSEP t] = 1
      }
  }
  END {
      n = 0; na = 0; fail = 0
      for (e in edge) {
          split(e, p, SUBSEP)
          if (p[2] in bad) { called[p[2]] = 1; if (!(p[1] in bad)) {
              print "isacheck: FAIL " name[p[1]] " at " p[1] " (plain) reaches " name[p[2]] " at " p[2]
              fail = 1 } }
          if ((p[2] in amx) && !(p[1] in amx)) {
              print "isacheck: FAIL " name[p[1]] " at " p[1] " (no AMX) reaches " name[p[2]] " at " p[2] \
                    ", which has tile code"; fail = 1 }
      }
      for (f in bad) {
          n++
          if (!(f in called) && !(f in isentry)) {
              print "isacheck: FAIL " name[f] " at " f " has VNNI, EVEX or AMX code and is no entry"; fail = 1 }
      }
      for (f in amx) {
          na++
          if (!(f in called) && !(f in isamx)) {
              print "isacheck: FAIL " name[f] " at " f " has AMX code and is not " amx_entry; fail = 1 }
      }
      # an objdump that cannot decode the tiles would see none and pass
      # them; the assembler that built them comes with one that can, so
      # this is a guard, not an expected case
      if (seen_amx && !tiles) {
          print "isacheck: FAIL " amx_entry " is here but no tile instruction was read: this objdump does not decode AMX"; fail = 1 }
      if (!fail) print "isacheck: ok, " n " functions with VNNI, EVEX or AMX code, all behind the entries; " \
                       na " with AMX, behind " (seen_amx ? amx_entry : "no AMX entry (none built)")
      exit fail
  }'
