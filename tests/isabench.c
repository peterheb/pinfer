/* What one A76 core can actually issue, per cycle, measured.
 *
 * The prefill panel's headroom was being argued from an assumed number: that
 * the Cortex-A76's two 128-bit ASIMD pipes both accept SDOT, so 13 vector ops
 * per 128 MACs bounds the panel at ~19.7 MAC/cycle. Nobody had checked. Some
 * ARM cores restrict the dot-product instructions to one pipe, which halves
 * that bound and changes the answer about whether the panel is finished.
 *
 * This asks the core directly. Each test is a loop of N *independent*
 * instructions - sixteen destination registers, so no chain is ever waiting on
 * its own latency - written in inline asm so that no compiler decides what to
 * emit. What comes out is sustained throughput: instructions per cycle, and
 * the reciprocal, cycles per instruction.
 *
 *     ./tests/isabench [reps] [Miters]
 *
 * The mixed tests are the point of the file. `sdot+add` issues eight SDOTs and
 * eight vector ADDs in one loop: if SDOT owns one pipe and ADD the other, the
 * sixteen retire in eight cycles and the ADDs are free. If they share, it
 * takes sixteen. Below them, `panel` is the prefill kernel's actual inner
 * block - eight weight loads, four columns of eight by-element SDOTs and their
 * float epilogue - so its MAC/cycle is the panel's instruction bound with the
 * pack, the memory system and the loop overhead all removed.
 *
 * Frequency is read from sysfs before and after and the run is rejected if it
 * moved. Pinned to one core; single-threaded on purpose, because the question
 * is what one core issues.
 */
#define _GNU_SOURCE
#if !defined(__aarch64__)
#error "tests/isabench is A76 inline asm: build it on the board"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <sched.h>

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double sys_mhz(void) {
    FILE *f = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "r");
    if (!f) return 0;
    long khz = 0; if (fscanf(f, "%ld", &khz) != 1) khz = 0;
    fclose(f);
    return (double)khz / 1000.0;
}

/* every vector register is fair game in every test */
#define VCLOB \
    "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13",\
    "v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25",  \
    "v26","v27","v28","v29","v30","v31"

/* sixteen independent destinations */
#define R16(s) s(16) s(17) s(18) s(19) s(20) s(21) s(22) s(23) \
               s(24) s(25) s(26) s(27) s(28) s(29) s(30) s(31)
/* eight, for the mixes */
#define R8A(s) s(16) s(17) s(18) s(19) s(20) s(21) s(22) s(23)
#define R8B(s) s(24) s(25) s(26) s(27) s(28) s(29) s(30) s(31)

/* body is emitted twice per iteration, so the loop's subs+b.ne is 2 integer
 * ops against 32 vector ones and cannot be what is being measured. */
#define BENCH(name, setup, body)                                              \
static double name(uint64_t iters, const void *p) {                           \
    double t0;                                                                \
    __asm__ __volatile__(                                                     \
        "movi v0.4s, #1\n movi v1.4s, #1\n movi v2.4s, #1\n"                   \
        "movi v3.4s, #1\n movi v4.4s, #1\n movi v5.4s, #1\n"                   \
        setup                                                                 \
        : : [p] "r"(p) : VCLOB, "memory");                                    \
    t0 = now_s();                                                             \
    __asm__ __volatile__(                                                     \
        "1:\n" body body                                                      \
        "subs %[n], %[n], #1\n"                                               \
        "b.ne 1b\n"                                                           \
        : [n] "+r"(iters) : [p] "r"(p) : VCLOB, "cc", "memory");              \
    return now_s() - t0;                                                      \
}

/* ---- single-instruction throughput -------------------------------------- */

#define I_SDOT_V(n)  "sdot v" #n ".4s, v0.16b, v1.16b\n"
#define I_SDOT_E(n)  "sdot v" #n ".4s, v0.16b, v1.4b[0]\n"
#define I_UDOT_V(n)  "udot v" #n ".4s, v0.16b, v1.16b\n"
#define I_MLA_V(n)   "mla  v" #n ".4s, v0.4s, v1.4s\n"
#define I_FMLA_V(n)  "fmla v" #n ".4s, v0.4s, v1.4s\n"
#define I_FMLA_E(n)  "fmla v" #n ".4s, v0.4s, v1.s[0]\n"
#define I_FMUL_E(n)  "fmul v" #n ".4s, v0.4s, v1.s[0]\n"
#define I_ADD_V(n)   "add  v" #n ".4s, v0.4s, v1.4s\n"
#define I_MOVI(n)    "movi v" #n ".4s, #0\n"
#define I_SCVTF(n)   "scvtf v" #n ".4s, v2.4s\n"
#define I_FCVTL(n)   "fcvtl v" #n ".4s, v2.4h\n"
#define I_FCVTN(n)   "fcvtn v" #n ".4h, v2.4s\n"
#define I_FDIV(n)    "fdiv v" #n ".4s, v0.4s, v1.4s\n"
#define I_FRECPE(n)  "frecpe v" #n ".4s, v1.4s\n"
#define I_TRN(n)     "trn1 v" #n ".4s, v0.4s, v1.4s\n"

BENCH(b_sdot_v, "", R16(I_SDOT_V))
BENCH(b_sdot_e, "", R16(I_SDOT_E))
BENCH(b_udot_v, "", R16(I_UDOT_V))
BENCH(b_mla_v,  "", R16(I_MLA_V))
BENCH(b_fmla_v, "", R16(I_FMLA_V))
BENCH(b_fmla_e, "", R16(I_FMLA_E))
BENCH(b_fmul_e, "", R16(I_FMUL_E))
BENCH(b_add_v,  "", R16(I_ADD_V))
BENCH(b_movi,   "", R16(I_MOVI))
BENCH(b_scvtf,  "", R16(I_SCVTF))
BENCH(b_fcvtl,  "", R16(I_FCVTL))
BENCH(b_fcvtn,  "fmov v2.4s, #1.0\n", R16(I_FCVTN))
BENCH(b_fdiv,   "fmov v0.4s, #2.0\n fmov v1.4s, #1.0\n", R16(I_FDIV))
BENCH(b_frecpe, "fmov v1.4s, #1.0\n", R16(I_FRECPE))
BENCH(b_trn,    "", R16(I_TRN))

/* loads, from 256 L1-resident bytes: four cache lines, sixteen offsets */
#define LDQ16 \
    "ldr q16, [%[p], #0]\n"   "ldr q17, [%[p], #16]\n"  \
    "ldr q18, [%[p], #32]\n"  "ldr q19, [%[p], #48]\n"  \
    "ldr q20, [%[p], #64]\n"  "ldr q21, [%[p], #80]\n"  \
    "ldr q22, [%[p], #96]\n"  "ldr q23, [%[p], #112]\n" \
    "ldr q24, [%[p], #128]\n" "ldr q25, [%[p], #144]\n" \
    "ldr q26, [%[p], #160]\n" "ldr q27, [%[p], #176]\n" \
    "ldr q28, [%[p], #192]\n" "ldr q29, [%[p], #208]\n" \
    "ldr q30, [%[p], #224]\n" "ldr q31, [%[p], #240]\n"
#define LDD16 \
    "ldr d16, [%[p], #0]\n"   "ldr d17, [%[p], #8]\n"   \
    "ldr d18, [%[p], #16]\n"  "ldr d19, [%[p], #24]\n"  \
    "ldr d20, [%[p], #32]\n"  "ldr d21, [%[p], #40]\n"  \
    "ldr d22, [%[p], #48]\n"  "ldr d23, [%[p], #56]\n"  \
    "ldr d24, [%[p], #64]\n"  "ldr d25, [%[p], #72]\n"  \
    "ldr d26, [%[p], #80]\n"  "ldr d27, [%[p], #88]\n"  \
    "ldr d28, [%[p], #96]\n"  "ldr d29, [%[p], #104]\n" \
    "ldr d30, [%[p], #112]\n" "ldr d31, [%[p], #120]\n"
#define LDS16 \
    "ldr s16, [%[p], #0]\n"   "ldr s17, [%[p], #4]\n"   \
    "ldr s18, [%[p], #8]\n"   "ldr s19, [%[p], #12]\n"  \
    "ldr s20, [%[p], #16]\n"  "ldr s21, [%[p], #20]\n"  \
    "ldr s22, [%[p], #24]\n"  "ldr s23, [%[p], #28]\n"  \
    "ldr s24, [%[p], #32]\n"  "ldr s25, [%[p], #36]\n"  \
    "ldr s26, [%[p], #40]\n"  "ldr s27, [%[p], #44]\n"  \
    "ldr s28, [%[p], #48]\n"  "ldr s29, [%[p], #52]\n"  \
    "ldr s30, [%[p], #56]\n"  "ldr s31, [%[p], #60]\n"
#define LDP8Q \
    "ldp q16, q17, [%[p], #0]\n"   "ldp q18, q19, [%[p], #32]\n"  \
    "ldp q20, q21, [%[p], #64]\n"  "ldp q22, q23, [%[p], #96]\n"  \
    "ldp q24, q25, [%[p], #128]\n" "ldp q26, q27, [%[p], #160]\n" \
    "ldp q28, q29, [%[p], #192]\n" "ldp q30, q31, [%[p], #224]\n"

BENCH(b_ldrq, "", LDQ16)
BENCH(b_ldrd, "", LDD16)
BENCH(b_ldrs, "", LDS16)
BENCH(b_ldpq, "", LDP8Q)

/* ---- latency: how many independent chains does SDOT need? --------------- */
/*
 * Sixteen SDOTs per body, spread over N accumulator registers, so each
 * register carries a dependent chain of 16/N. At N = 1 the loop measures
 * SDOT's latency; when the curve flattens, that is the number of independent
 * chains a kernel needs before throughput is the binding constraint. The
 * panel supplies one chain per column of its group.
 */
#define C1(s)  s(16) s(16) s(16) s(16) s(16) s(16) s(16) s(16) \
               s(16) s(16) s(16) s(16) s(16) s(16) s(16) s(16)
#define C2(s)  s(16) s(17) s(16) s(17) s(16) s(17) s(16) s(17) \
               s(16) s(17) s(16) s(17) s(16) s(17) s(16) s(17)
#define C3(s)  s(16) s(17) s(18) s(16) s(17) s(18) s(16) s(17) \
               s(18) s(16) s(17) s(18) s(16) s(17) s(18) s(16)
#define C4(s)  s(16) s(17) s(18) s(19) s(16) s(17) s(18) s(19) \
               s(16) s(17) s(18) s(19) s(16) s(17) s(18) s(19)
#define C5(s)  s(16) s(17) s(18) s(19) s(20) s(16) s(17) s(18) \
               s(19) s(20) s(16) s(17) s(18) s(19) s(20) s(16)
#define C6(s)  s(16) s(17) s(18) s(19) s(20) s(21) s(16) s(17) \
               s(18) s(19) s(20) s(21) s(16) s(17) s(18) s(19)
#define C8(s)  s(16) s(17) s(18) s(19) s(20) s(21) s(22) s(23) \
               s(16) s(17) s(18) s(19) s(20) s(21) s(22) s(23)

BENCH(b_sdot_c1, "", C1(I_SDOT_E))
BENCH(b_sdot_c2, "", C2(I_SDOT_E))
BENCH(b_sdot_c3, "", C3(I_SDOT_E))
BENCH(b_sdot_c4, "", C4(I_SDOT_E))
BENCH(b_sdot_c5, "", C5(I_SDOT_E))
BENCH(b_sdot_c6, "", C6(I_SDOT_E))
BENCH(b_sdot_c8, "", C8(I_SDOT_E))
BENCH(b_fmla_c1, "", C1(I_FMLA_V))
BENCH(b_fmla_c4, "", C4(I_FMLA_V))
BENCH(b_fmla_c8, "", C8(I_FMLA_V))

/* ---- do they share a pipe? ---------------------------------------------- */

#define M_SDOT_ADD  R8A(I_SDOT_V) R8B(I_ADD_V)
#define M_SDOT_FMLA R8A(I_SDOT_V) R8B(I_FMLA_V)
#define M_SDOT_MLA  R8A(I_SDOT_V) R8B(I_MLA_V)
#define M_SDOT_LDQ \
    R8A(I_SDOT_V) \
    "ldr q24, [%[p], #0]\n"   "ldr q25, [%[p], #16]\n"  \
    "ldr q26, [%[p], #32]\n"  "ldr q27, [%[p], #48]\n"  \
    "ldr q28, [%[p], #64]\n"  "ldr q29, [%[p], #80]\n"  \
    "ldr q30, [%[p], #96]\n"  "ldr q31, [%[p], #112]\n"
#define M_SDOTE_ADD R8A(I_SDOT_E) R8B(I_ADD_V)

#define M_SDOT_SCVTF R8A(I_SDOT_V) R8B(I_SCVTF)
#define M_SDOT_FCVTL R8A(I_SDOT_V) R8B(I_FCVTL)

BENCH(b_mix_sdot_scvtf, "", M_SDOT_SCVTF)
BENCH(b_mix_sdot_fcvtl, "", M_SDOT_FCVTL)
BENCH(b_mix_sdot_add,  "", M_SDOT_ADD)
BENCH(b_mix_sdot_fmla, "", M_SDOT_FMLA)
BENCH(b_mix_sdot_mla,  "", M_SDOT_MLA)
BENCH(b_mix_sdot_ldq,  "", M_SDOT_LDQ)
BENCH(b_mix_sdote_add, "", M_SDOTE_ADD)

/* ---- the panel's own block ---------------------------------------------- */
/*
 * PN_PANEL_LOADW + four PN_PANEL_COLs, instruction for instruction, over an
 * L1-resident 256-byte panel. 512 MACs per block: four rows, thirty-two k,
 * four columns. v8-v15 are the weights, v24/v25 the fp16 scale and min,
 * v16-v19 the four column accumulators.
 */
#define P_LOADW \
    "ldr q8,  [%[p], #0]\n"   "ldr q9,  [%[p], #16]\n" \
    "ldr q10, [%[p], #32]\n"  "ldr q11, [%[p], #48]\n" \
    "ldr q12, [%[p], #64]\n"  "ldr q13, [%[p], #80]\n" \
    "ldr q14, [%[p], #96]\n"  "ldr q15, [%[p], #112]\n" \
    "ldr d24, [%[p], #128]\n" "fcvtl v24.4s, v24.4h\n" \
    "ldr d25, [%[p], #136]\n" "fcvtl v25.4s, v25.4h\n"
#define P_SDOTS \
    "movi v2.4s, #0\n" \
    "sdot v2.4s, v8.16b,  v0.4b[0]\n" "sdot v2.4s, v9.16b,  v0.4b[1]\n" \
    "sdot v2.4s, v10.16b, v0.4b[2]\n" "sdot v2.4s, v11.16b, v0.4b[3]\n" \
    "sdot v2.4s, v12.16b, v1.4b[0]\n" "sdot v2.4s, v13.16b, v1.4b[1]\n" \
    "sdot v2.4s, v14.16b, v1.4b[2]\n" "sdot v2.4s, v15.16b, v1.4b[3]\n"
#define P_COL(acc) \
    "ldr q0, [%[p], #160]\n" "ldr q1, [%[p], #176]\n" \
    P_SDOTS \
    "ldr s3, [%[p], #144]\n" "fmul v3.4s, v24.4s, v3.s[0]\n" \
    "scvtf v2.4s, v2.4s\n" \
    "fmla v" #acc ".4s, v3.4s, v2.4s\n" \
    "ldr s4, [%[p], #148]\n" "fmla v" #acc ".4s, v25.4s, v4.s[0]\n"
/* q8_0: no per-block min, so no second FMA and no scalar load for it */
#define P_COL_Q8(acc) \
    "ldr q0, [%[p], #160]\n" "ldr q1, [%[p], #176]\n" \
    P_SDOTS \
    "ldr s3, [%[p], #144]\n" "fmul v3.4s, v24.4s, v3.s[0]\n" \
    "scvtf v2.4s, v2.4s\n" \
    "fmla v" #acc ".4s, v3.4s, v2.4s\n"
/* the SDOTs alone, with the whole epilogue and both activation loads gone */
#define P_COL_BARE(acc) P_SDOTS "add v" #acc ".4s, v" #acc ".4s, v2.4s\n"

/* the same block with the four-row scale and min already fp32 in the pack:
 * two 128-bit loads where there were two 64-bit loads and two FCVTLs */
#define P_LOADW32 \
    "ldr q8,  [%[p], #0]\n"   "ldr q9,  [%[p], #16]\n" \
    "ldr q10, [%[p], #32]\n"  "ldr q11, [%[p], #48]\n" \
    "ldr q12, [%[p], #64]\n"  "ldr q13, [%[p], #80]\n" \
    "ldr q14, [%[p], #96]\n"  "ldr q15, [%[p], #112]\n" \
    "ldr q24, [%[p], #128]\n" "ldr q25, [%[p], #144]\n"
/* and with SCVTF stood down, to price it: same stream, a MOV in its place */
#define P_COL_NOCVT(acc) \
    "ldr q0, [%[p], #160]\n" "ldr q1, [%[p], #176]\n" \
    P_SDOTS \
    "ldr s3, [%[p], #144]\n" "fmul v3.4s, v24.4s, v3.s[0]\n" \
    "mov v2.16b, v2.16b\n" \
    "fmla v" #acc ".4s, v3.4s, v2.4s\n" \
    "ldr s4, [%[p], #148]\n" "fmla v" #acc ".4s, v25.4s, v4.s[0]\n"

/*
 * The same 80 instructions, reordered: the four columns' SDOT chains round
 * robin, then the four float epilogues. That is what gcc 12.4 and 13.3 emit
 * for `panel_gemm` and gcc 14.2 does not - gcc 14 keeps the epilogue of each
 * column next to its own chain, which is the order `P_BLOCK` above already
 * had. Instruction for instruction identical to `P_BLOCK`: twelve panel
 * loads, eight activation loads, four MOVI seeds, thirty-two SDOTs and four
 * six-instruction epilogues. Only the order differs, so the difference the
 * two read is the order and nothing else.
 */
#define P_RR_ACT \
    "ldr q0, [%[p], #160]\n"  "ldr q1, [%[p], #176]\n" \
    "ldr q4, [%[p], #160]\n"  "ldr q5, [%[p], #176]\n" \
    "ldr q6, [%[p], #160]\n"  "ldr q7, [%[p], #176]\n" \
    "ldr q20, [%[p], #160]\n" "ldr q21, [%[p], #176]\n" \
    "movi v2.4s, #0\n"  "movi v3.4s, #0\n" \
    "movi v26.4s, #0\n" "movi v27.4s, #0\n"
#define P_RR_STEP(w, a0, a1, a2, a3, lane) \
    "sdot v2.4s,  v" #w ".16b, v" #a0 ".4b[" #lane "]\n" \
    "sdot v3.4s,  v" #w ".16b, v" #a1 ".4b[" #lane "]\n" \
    "sdot v26.4s, v" #w ".16b, v" #a2 ".4b[" #lane "]\n" \
    "sdot v27.4s, v" #w ".16b, v" #a3 ".4b[" #lane "]\n"
#define P_RR_SDOTS \
    P_RR_STEP(8,  0, 4, 6, 20, 0) P_RR_STEP(9,  0, 4, 6, 20, 1) \
    P_RR_STEP(10, 0, 4, 6, 20, 2) P_RR_STEP(11, 0, 4, 6, 20, 3) \
    P_RR_STEP(12, 1, 5, 7, 21, 0) P_RR_STEP(13, 1, 5, 7, 21, 1) \
    P_RR_STEP(14, 1, 5, 7, 21, 2) P_RR_STEP(15, 1, 5, 7, 21, 3)
#define P_RR_EPI(acc, sa) \
    "ldr s22, [%[p], #144]\n" "fmul v22.4s, v24.4s, v22.s[0]\n" \
    "scvtf v" #sa ".4s, v" #sa ".4s\n" \
    "fmla v" #acc ".4s, v22.4s, v" #sa ".4s\n" \
    "ldr s23, [%[p], #148]\n" "fmla v" #acc ".4s, v25.4s, v23.s[0]\n"
#define P_BLOCK_RR \
    P_LOADW P_RR_ACT P_RR_SDOTS \
    P_RR_EPI(16, 2) P_RR_EPI(17, 3) P_RR_EPI(18, 26) P_RR_EPI(19, 27)

/*
 * Load placement, which is the one variable `blk` and `rr` above do not
 * separate: `blk` issues its eight activation loads inside the SDOT stream,
 * two at the head of each column, and `rr` hoists all eight to the top. The
 * asm block in `panel_gemm` is the hoisted shape, because an `__asm__`
 * statement's inputs all have to be live when it starts; gcc 12's intrinsic
 * loop is the distributed one. So the pair above measured order *and*
 * placement together.
 *
 * These five separate them, and they fix a second thing while they are at it.
 * `blk` and `rr` read every column's activations from the SAME address, so
 * the load unit sees one cache line where the real panel walks four rows and
 * sees four. That is harmless for a question about issue order and is exactly
 * the wrong simplification for a question about loads, so the five below give
 * each column its own 32 bytes: 160, 192, 224, 256 in the 512-byte buffer,
 * three distinct lines. `rr4` is `rr` with nothing else changed and is the
 * control for that.
 *
 * All five are eighty instructions and the same multiset of them. Only where
 * the loads sit moves: `_alate` sinks the four second-half activation loads
 * into the first sixteen SDOTs, `_wlate` sinks the four second-half weight
 * loads, `_late` does both. Every load still precedes its first use.
 */
#define P4_W_LO \
    "ldr q8,  [%[p], #0]\n"   "ldr q9,  [%[p], #16]\n" \
    "ldr q10, [%[p], #32]\n"  "ldr q11, [%[p], #48]\n" \
    "ldr d24, [%[p], #128]\n" "fcvtl v24.4s, v24.4h\n" \
    "ldr d25, [%[p], #136]\n" "fcvtl v25.4s, v25.4h\n"
#define P4_W_HI \
    "ldr q12, [%[p], #64]\n"  "ldr q13, [%[p], #80]\n" \
    "ldr q14, [%[p], #96]\n"  "ldr q15, [%[p], #112]\n"
#define P4_ACT_A \
    "ldr q0,  [%[p], #160]\n" "ldr q4,  [%[p], #192]\n" \
    "ldr q6,  [%[p], #224]\n" "ldr q20, [%[p], #256]\n"
#define P4_ACT_B \
    "ldr q1,  [%[p], #176]\n" "ldr q5,  [%[p], #208]\n" \
    "ldr q7,  [%[p], #240]\n" "ldr q21, [%[p], #272]\n"
#define P4_SEED \
    "movi v2.4s, #0\n"  "movi v3.4s, #0\n" \
    "movi v26.4s, #0\n" "movi v27.4s, #0\n"
#define P4_B0 "ldr q1,  [%[p], #176]\n"
#define P4_B1 "ldr q5,  [%[p], #208]\n"
#define P4_B2 "ldr q7,  [%[p], #240]\n"
#define P4_B3 "ldr q21, [%[p], #272]\n"
#define P4_H0 "ldr q12, [%[p], #64]\n"
#define P4_H1 "ldr q13, [%[p], #80]\n"
#define P4_H2 "ldr q14, [%[p], #96]\n"
#define P4_H3 "ldr q15, [%[p], #112]\n"
/* the four steps that use the first-half activations, then the four that use
 * the second half; a load sunk after step n is live well before step 4 */
#define P4_LO(x0, x1, x2, x3) \
    P_RR_STEP(8,  0, 4, 6, 20, 0) x0 \
    P_RR_STEP(9,  0, 4, 6, 20, 1) x1 \
    P_RR_STEP(10, 0, 4, 6, 20, 2) x2 \
    P_RR_STEP(11, 0, 4, 6, 20, 3) x3
#define P4_HI \
    P_RR_STEP(12, 1, 5, 7, 21, 0) P_RR_STEP(13, 1, 5, 7, 21, 1) \
    P_RR_STEP(14, 1, 5, 7, 21, 2) P_RR_STEP(15, 1, 5, 7, 21, 3)
#define P4_EPI \
    P_RR_EPI(16, 2) P_RR_EPI(17, 3) P_RR_EPI(18, 26) P_RR_EPI(19, 27)

#define P_BLOCK_RR4 \
    P4_W_LO P4_W_HI P4_ACT_A P4_ACT_B P4_SEED P4_LO("","","","") P4_HI P4_EPI
#define P_BLOCK_RR4_ALATE \
    P4_W_LO P4_W_HI P4_ACT_A P4_SEED \
    P4_LO(P4_B0, P4_B1, P4_B2, P4_B3) P4_HI P4_EPI
#define P_BLOCK_RR4_WLATE \
    P4_W_LO P4_ACT_A P4_ACT_B P4_SEED \
    P4_LO(P4_H0, P4_H1, P4_H2, P4_H3) P4_HI P4_EPI
#define P_BLOCK_RR4_LATE \
    P4_W_LO P4_ACT_A P4_SEED \
    P4_LO(P4_B0 P4_H0, P4_B1 P4_H1, P4_B2 P4_H2, P4_B3 P4_H3) P4_HI P4_EPI

/* And the one the ladder above does not reach: *every* load spread through
 * the SDOT stream, which is what gcc 12 actually emits. `_alate` and `_wlate`
 * sink four loads each and leave nine or ten at the top; this sinks fourteen
 * of the eighteen and leaves two weights, the four first-half activations and
 * the seeds. Each load is issued one four-SDOT step before its first use, so
 * nothing waits on L1 latency. Still eighty instructions and still the same
 * multiset. */
#define P_BLOCK_RR4_SPREAD \
    "ldr q8,  [%[p], #0]\n"   "ldr q9,  [%[p], #16]\n" \
    P4_ACT_A P4_SEED \
    P_RR_STEP(8,  0, 4, 6, 20, 0) \
        "ldr q10, [%[p], #32]\n"  "ldr q1,  [%[p], #176]\n" \
    P_RR_STEP(9,  0, 4, 6, 20, 1) \
        "ldr q11, [%[p], #48]\n"  "ldr q5,  [%[p], #208]\n" \
    P_RR_STEP(10, 0, 4, 6, 20, 2) \
        "ldr q12, [%[p], #64]\n"  "ldr q7,  [%[p], #240]\n" \
    P_RR_STEP(11, 0, 4, 6, 20, 3) \
        "ldr q13, [%[p], #80]\n"  "ldr q21, [%[p], #272]\n" \
    P_RR_STEP(12, 1, 5, 7, 21, 0) \
        "ldr q14, [%[p], #96]\n"   "ldr d24, [%[p], #128]\n" \
        "fcvtl v24.4s, v24.4h\n" \
    P_RR_STEP(13, 1, 5, 7, 21, 1) \
        "ldr q15, [%[p], #112]\n"  "ldr d25, [%[p], #136]\n" \
        "fcvtl v25.4s, v25.4h\n" \
    P_RR_STEP(14, 1, 5, 7, 21, 2) \
    P_RR_STEP(15, 1, 5, 7, 21, 3) \
    P4_EPI

/* and column at a time over the same four addresses, so the order question
 * gets asked again on a panel that is not all one cache line */
#define P4_COL(acc, o0, o1) \
    "ldr q0, [%[p], #" #o0 "]\n" "ldr q1, [%[p], #" #o1 "]\n" \
    P_SDOTS \
    "ldr s3, [%[p], #144]\n" "fmul v3.4s, v24.4s, v3.s[0]\n" \
    "scvtf v2.4s, v2.4s\n" \
    "fmla v" #acc ".4s, v3.4s, v2.4s\n" \
    "ldr s4, [%[p], #148]\n" "fmla v" #acc ".4s, v25.4s, v4.s[0]\n"
#define P_BLOCK_BLK4 \
    P_LOADW P4_COL(16, 160, 176) P4_COL(17, 192, 208) \
            P4_COL(18, 224, 240) P4_COL(19, 256, 272)

#define P_BLOCK      P_LOADW P_COL(16)      P_COL(17)      P_COL(18)      P_COL(19)
#define P_BLOCK_Q8   P_LOADW P_COL_Q8(16)   P_COL_Q8(17)   P_COL_Q8(18)   P_COL_Q8(19)
#define P_BLOCK_BARE P_LOADW P_COL_BARE(16) P_COL_BARE(17) P_COL_BARE(18) P_COL_BARE(19)
/* what eight rows per panel would look like: the weight load is spent over
 * eight SDOT-pairs instead of four, and each column needs two accumulators */
#define P_COL8(a1, a2) \
    "ldr q0, [%[p], #160]\n" "ldr q1, [%[p], #176]\n" \
    P_SDOTS \
    "ldr s3, [%[p], #144]\n" "fmul v3.4s, v24.4s, v3.s[0]\n" \
    "scvtf v2.4s, v2.4s\n" \
    "fmla v" #a1 ".4s, v3.4s, v2.4s\n" \
    "ldr s4, [%[p], #148]\n" "fmla v" #a1 ".4s, v25.4s, v4.s[0]\n" \
    "movi v5.4s, #0\n" \
    "sdot v5.4s, v8.16b,  v0.4b[0]\n" "sdot v5.4s, v9.16b,  v0.4b[1]\n" \
    "sdot v5.4s, v10.16b, v0.4b[2]\n" "sdot v5.4s, v11.16b, v0.4b[3]\n" \
    "sdot v5.4s, v12.16b, v1.4b[0]\n" "sdot v5.4s, v13.16b, v1.4b[1]\n" \
    "sdot v5.4s, v14.16b, v1.4b[2]\n" "sdot v5.4s, v15.16b, v1.4b[3]\n" \
    "scvtf v5.4s, v5.4s\n" \
    "fmla v" #a2 ".4s, v3.4s, v5.4s\n" \
    "fmla v" #a2 ".4s, v25.4s, v4.s[0]\n"
#define P_BLOCK8 P_LOADW P_COL8(16,20) P_COL8(17,21) P_COL8(18,22) P_COL8(19,23)

#define P_BLOCK_F32S    P_LOADW32 P_COL(16)       P_COL(17)       P_COL(18)       P_COL(19)
#define P_BLOCK_F32S_Q8 P_LOADW32 P_COL_Q8(16)    P_COL_Q8(17)    P_COL_Q8(18)    P_COL_Q8(19)
#define P_BLOCK_NOCVT   P_LOADW32 P_COL_NOCVT(16) P_COL_NOCVT(17) P_COL_NOCVT(18) P_COL_NOCVT(19)

/* SCVTF replaced by the 1.5*2^23 bias trick: start the SDOT chain at
 * 0x4B400000 instead of zero, reinterpret (free), and one FSUB takes the bias
 * back off. v6 holds the constant, which is the same bit pattern read as int
 * and as float. Exact for |dot| < 2^22, which a 32-product block cannot
 * approach. */
#define P_COL_MAGIC(acc) \
    "ldr q0, [%[p], #160]\n" "ldr q1, [%[p], #176]\n" \
    "mov v2.16b, v6.16b\n" \
    "sdot v2.4s, v8.16b,  v0.4b[0]\n" "sdot v2.4s, v9.16b,  v0.4b[1]\n" \
    "sdot v2.4s, v10.16b, v0.4b[2]\n" "sdot v2.4s, v11.16b, v0.4b[3]\n" \
    "sdot v2.4s, v12.16b, v1.4b[0]\n" "sdot v2.4s, v13.16b, v1.4b[1]\n" \
    "sdot v2.4s, v14.16b, v1.4b[2]\n" "sdot v2.4s, v15.16b, v1.4b[3]\n" \
    "ldr s3, [%[p], #144]\n" "fmul v3.4s, v24.4s, v3.s[0]\n" \
    "fsub v2.4s, v2.4s, v6.4s\n" \
    "fmla v" #acc ".4s, v3.4s, v2.4s\n" \
    "ldr s4, [%[p], #148]\n" "fmla v" #acc ".4s, v25.4s, v4.s[0]\n"
#define P_COL_MAGIC_Q8(acc) \
    "ldr q0, [%[p], #160]\n" "ldr q1, [%[p], #176]\n" \
    "mov v2.16b, v6.16b\n" \
    "sdot v2.4s, v8.16b,  v0.4b[0]\n" "sdot v2.4s, v9.16b,  v0.4b[1]\n" \
    "sdot v2.4s, v10.16b, v0.4b[2]\n" "sdot v2.4s, v11.16b, v0.4b[3]\n" \
    "sdot v2.4s, v12.16b, v1.4b[0]\n" "sdot v2.4s, v13.16b, v1.4b[1]\n" \
    "sdot v2.4s, v14.16b, v1.4b[2]\n" "sdot v2.4s, v15.16b, v1.4b[3]\n" \
    "ldr s3, [%[p], #144]\n" "fmul v3.4s, v24.4s, v3.s[0]\n" \
    "fsub v2.4s, v2.4s, v6.4s\n" \
    "fmla v" #acc ".4s, v3.4s, v2.4s\n"

#define P_BLOCK_MAGIC      P_LOADW   P_COL_MAGIC(16) P_COL_MAGIC(17) P_COL_MAGIC(18) P_COL_MAGIC(19)
#define P_BLOCK_MAGIC_F32S P_LOADW32 P_COL_MAGIC(16) P_COL_MAGIC(17) P_COL_MAGIC(18) P_COL_MAGIC(19)
#define P_BLOCK_MAGIC_Q8   P_LOADW32 P_COL_MAGIC_Q8(16) P_COL_MAGIC_Q8(17) P_COL_MAGIC_Q8(18) P_COL_MAGIC_Q8(19)

/* activation scales transposed to [block][column], so one 128-bit load gives
 * the four columns of a group their d (and one more their sum) where there
 * were eight 32-bit loads */
#define P_COL_DI(acc, c) \
    "ldr q0, [%[p], #160]\n" "ldr q1, [%[p], #176]\n" \
    P_SDOTS \
    "fmul v3.4s, v24.4s, v26.s[" #c "]\n" \
    "scvtf v2.4s, v2.4s\n" \
    "fmla v" #acc ".4s, v3.4s, v2.4s\n" \
    "fmla v" #acc ".4s, v25.4s, v27.s[" #c "]\n"
#define P_BLOCK_DI P_LOADW32 \
    "ldr q26, [%[p], #192]\n" "ldr q27, [%[p], #208]\n" \
    P_COL_DI(16,0) P_COL_DI(17,1) P_COL_DI(18,2) P_COL_DI(19,3)
/* and with the one activation pair hoisted too: the four columns of a group
 * each load their own 32 bytes, which no layout can share - this prices what
 * those eight loads cost, it is not implementable */
#define P_COL_NOACT(acc, c) \
    P_SDOTS \
    "fmul v3.4s, v24.4s, v26.s[" #c "]\n" \
    "scvtf v2.4s, v2.4s\n" \
    "fmla v" #acc ".4s, v3.4s, v2.4s\n" \
    "fmla v" #acc ".4s, v25.4s, v27.s[" #c "]\n"
#define P_BLOCK_NOACT P_LOADW32 \
    "ldr q26, [%[p], #192]\n" "ldr q27, [%[p], #208]\n" \
    P_COL_NOACT(16,0) P_COL_NOACT(17,1) P_COL_NOACT(18,2) P_COL_NOACT(19,3)

/* what gcc actually emits for the fp32-scale loop: the eight weight loads
 * paired into four LDPs, and the SDOT seed a MOV from a hoisted zero register
 * rather than a fresh MOVI (which is a zero idiom and nearly free) */
#define P_LOADW32_LDP \
    "ldp q8,  q9,  [%[p], #0]\n"   "ldp q10, q11, [%[p], #32]\n" \
    "ldp q12, q13, [%[p], #64]\n"  "ldp q14, q15, [%[p], #96]\n" \
    "ldr q24, [%[p], #128]\n" "ldr q25, [%[p], #144]\n"
#define P_COL_MOV(acc) \
    "ldr q0, [%[p], #160]\n" "ldr q1, [%[p], #176]\n" \
    "mov v2.16b, v7.16b\n" \
    "sdot v2.4s, v8.16b,  v0.4b[0]\n" "sdot v2.4s, v9.16b,  v0.4b[1]\n" \
    "sdot v2.4s, v10.16b, v0.4b[2]\n" "sdot v2.4s, v11.16b, v0.4b[3]\n" \
    "sdot v2.4s, v12.16b, v1.4b[0]\n" "sdot v2.4s, v13.16b, v1.4b[1]\n" \
    "sdot v2.4s, v14.16b, v1.4b[2]\n" "sdot v2.4s, v15.16b, v1.4b[3]\n" \
    "ldr s3, [%[p], #144]\n" "fmul v3.4s, v24.4s, v3.s[0]\n" \
    "scvtf v2.4s, v2.4s\n" \
    "fmla v" #acc ".4s, v3.4s, v2.4s\n" \
    "ldr s4, [%[p], #148]\n" "fmla v" #acc ".4s, v25.4s, v4.s[0]\n"
#define P_BLOCK_MOV P_LOADW32     P_COL_MOV(16) P_COL_MOV(17) P_COL_MOV(18) P_COL_MOV(19)
#define P_BLOCK_LDP P_LOADW32_LDP P_COL(16)     P_COL(17)     P_COL(18)     P_COL(19)
#define P_BLOCK_GCC P_LOADW32_LDP P_COL_MOV(16) P_COL_MOV(17) P_COL_MOV(18) P_COL_MOV(19)

/* and the mix gcc emitted BEFORE the fp32-scale change: LDP-paired weights, a
 * MOV seed, and the two FCVTLs still in the block */
#define P_LOADW_LDP \
    "ldp q8,  q9,  [%[p], #0]\n"   "ldp q10, q11, [%[p], #32]\n" \
    "ldp q12, q13, [%[p], #64]\n"  "ldp q14, q15, [%[p], #96]\n" \
    "ldr d24, [%[p], #128]\n" "fcvtl v24.4s, v24.4h\n" \
    "ldr d25, [%[p], #136]\n" "fcvtl v25.4s, v25.4h\n"
#define P_BLOCK_GCC0 P_LOADW_LDP P_COL_MOV(16) P_COL_MOV(17) P_COL_MOV(18) P_COL_MOV(19)

/* ---- the same questions on the base the kernel actually has -------------- */
/*
 * Everything above named `blk`, `rr` or `4addr` is built on `P_LOADW`, whose
 * two `LDR d` + `FCVTL` pairs the pack stopped emitting when the fp32-scale
 * change landed. The shipped `PN_PANEL_LOADW` loads its scale and min as two
 * `LDR q` and converts nothing, so those rows price a block this tree has not
 * had for a day. These re-ask the order, load-placement and h3/h5 questions on
 * `P_LOADW32`, which is the block that is really in there, and on four column
 * addresses rather than one.
 */
#define P_RRS(s0, s1, s2, s3, w, a0, a1, a2, a3, lane) \
    "sdot v" #s0 ".4s, v" #w ".16b, v" #a0 ".4b[" #lane "]\n" \
    "sdot v" #s1 ".4s, v" #w ".16b, v" #a1 ".4b[" #lane "]\n" \
    "sdot v" #s2 ".4s, v" #w ".16b, v" #a2 ".4b[" #lane "]\n" \
    "sdot v" #s3 ".4s, v" #w ".16b, v" #a3 ".4b[" #lane "]\n"

/* what gcc emits: LDP-paired weights, a MOV seed, column at a time */
#define P4_COL_MOV(acc, o0, o1) \
    "ldr q0, [%[p], #" #o0 "]\n" "ldr q1, [%[p], #" #o1 "]\n" \
    "mov v2.16b, v7.16b\n" \
    "sdot v2.4s, v8.16b,  v0.4b[0]\n" "sdot v2.4s, v9.16b,  v0.4b[1]\n" \
    "sdot v2.4s, v10.16b, v0.4b[2]\n" "sdot v2.4s, v11.16b, v0.4b[3]\n" \
    "sdot v2.4s, v12.16b, v1.4b[0]\n" "sdot v2.4s, v13.16b, v1.4b[1]\n" \
    "sdot v2.4s, v14.16b, v1.4b[2]\n" "sdot v2.4s, v15.16b, v1.4b[3]\n" \
    "ldr s3, [%[p], #144]\n" "fmul v3.4s, v24.4s, v3.s[0]\n" \
    "scvtf v2.4s, v2.4s\n" \
    "fmla v" #acc ".4s, v3.4s, v2.4s\n" \
    "ldr s4, [%[p], #148]\n" "fmla v" #acc ".4s, v25.4s, v4.s[0]\n"
#define P_BLOCK_F_GCC4 P_LOADW32_LDP \
    P4_COL_MOV(16, 160, 176) P4_COL_MOV(17, 192, 208) \
    P4_COL_MOV(18, 224, 240) P4_COL_MOV(19, 256, 272)
/* h3's hand form: separate LDRs and a fresh MOVI, still column at a time */
#define P_BLOCK_F_BLK4 P_LOADW32 \
    P4_COL(16, 160, 176) P4_COL(17, 192, 208) \
    P4_COL(18, 224, 240) P4_COL(19, 256, 272)
/* what the shipped build really is: PN_PANEL_SDOT4 fixes the SDOT order and
 * the MOVI seeds, but the weight loads stay the compiler's and gcc 14 pairs
 * them into four LDPs. This is the block that is in `./pinfer` today. */
#define P_BLOCK_F_RR4_LDP P_LOADW32_LDP \
    P4_ACT_A P4_ACT_B P4_SEED \
    P4_LO("","","","") P4_HI P4_EPI
/* round robin, every load hoisted: what PN_PANEL_SDOT4 makes gcc emit */
#define P_BLOCK_F_RR4 P_LOADW32 \
    P4_ACT_A P4_ACT_B P4_SEED \
    P4_LO("","","","") P4_HI P4_EPI
/* round robin with the loads spread through the SDOTs, which is what gcc 12
 * emits from the intrinsics and what eight small asm statements ask for */
#define P_BLOCK_F_RR4S \
    "ldr q8,  [%[p], #0]\n"   "ldr q9,  [%[p], #16]\n" \
    P4_ACT_A P4_SEED \
    P_RR_STEP(8,  0, 4, 6, 20, 0) \
        "ldr q10, [%[p], #32]\n"  "ldr q1,  [%[p], #176]\n" \
    P_RR_STEP(9,  0, 4, 6, 20, 1) \
        "ldr q11, [%[p], #48]\n"  "ldr q5,  [%[p], #208]\n" \
    P_RR_STEP(10, 0, 4, 6, 20, 2) \
        "ldr q12, [%[p], #64]\n"  "ldr q7,  [%[p], #240]\n" \
    P_RR_STEP(11, 0, 4, 6, 20, 3) \
        "ldr q13, [%[p], #80]\n"  "ldr q21, [%[p], #272]\n" \
    P_RR_STEP(12, 1, 5, 7, 21, 0) \
        "ldr q14, [%[p], #96]\n"  "ldr q24, [%[p], #128]\n" \
    P_RR_STEP(13, 1, 5, 7, 21, 1) \
        "ldr q15, [%[p], #112]\n" "ldr q25, [%[p], #144]\n" \
    P_RR_STEP(14, 1, 5, 7, 21, 2) \
    P_RR_STEP(15, 1, 5, 7, 21, 3) \
    P4_EPI
/* and h5 composed with it: the activation scales transposed to
 * [block][column], so the epilogue's eight 32-bit loads become two 128-bit
 * ones and four by-element multiplies. Sums move to v28/v29 to leave v26/v27
 * for the transposed scales. */
#define P4_EPI_DI(acc, sa, c) \
    "fmul v22.4s, v24.4s, v26.s[" #c "]\n" \
    "scvtf v" #sa ".4s, v" #sa ".4s\n" \
    "fmla v" #acc ".4s, v22.4s, v" #sa ".4s\n" \
    "fmla v" #acc ".4s, v25.4s, v27.s[" #c "]\n"
#define P_BLOCK_F_RR4DI \
    "ldr q8,  [%[p], #0]\n"   "ldr q9,  [%[p], #16]\n" \
    P4_ACT_A \
    "movi v2.4s, #0\n"  "movi v3.4s, #0\n" \
    "movi v28.4s, #0\n" "movi v29.4s, #0\n" \
    P_RRS(2,3,28,29, 8,  0, 4, 6, 20, 0) \
        "ldr q10, [%[p], #32]\n"  "ldr q1,  [%[p], #176]\n" \
    P_RRS(2,3,28,29, 9,  0, 4, 6, 20, 1) \
        "ldr q11, [%[p], #48]\n"  "ldr q5,  [%[p], #208]\n" \
    P_RRS(2,3,28,29, 10, 0, 4, 6, 20, 2) \
        "ldr q12, [%[p], #64]\n"  "ldr q7,  [%[p], #240]\n" \
    P_RRS(2,3,28,29, 11, 0, 4, 6, 20, 3) \
        "ldr q13, [%[p], #80]\n"  "ldr q21, [%[p], #272]\n" \
    P_RRS(2,3,28,29, 12, 1, 5, 7, 21, 0) \
        "ldr q14, [%[p], #96]\n"  "ldr q24, [%[p], #128]\n" \
    P_RRS(2,3,28,29, 13, 1, 5, 7, 21, 1) \
        "ldr q15, [%[p], #112]\n" "ldr q25, [%[p], #144]\n" \
    P_RRS(2,3,28,29, 14, 1, 5, 7, 21, 2) \
        "ldr q26, [%[p], #288]\n" "ldr q27, [%[p], #304]\n" \
    P_RRS(2,3,28,29, 15, 1, 5, 7, 21, 3) \
    P4_EPI_DI(16, 2, 0) P4_EPI_DI(17, 3, 1) \
    P4_EPI_DI(18, 28, 2) P4_EPI_DI(19, 29, 3)

BENCH(b_panel_gcc0, "movi v7.4s, #0\n", P_BLOCK_GCC0)
BENCH(b_panel_mov, "movi v7.4s, #0\n", P_BLOCK_MOV)
BENCH(b_panel_ldp, "movi v7.4s, #0\n", P_BLOCK_LDP)
BENCH(b_panel_gcc, "movi v7.4s, #0\n", P_BLOCK_GCC)
BENCH(b_panel_di,    "", P_BLOCK_DI)
BENCH(b_panel_noact, "", P_BLOCK_NOACT)
BENCH(b_panel_magic,     "", P_BLOCK_MAGIC)
BENCH(b_panel_magic32,   "", P_BLOCK_MAGIC_F32S)
BENCH(b_panel_magic32q8, "", P_BLOCK_MAGIC_Q8)
BENCH(b_panel_f32s,    "", P_BLOCK_F32S)
BENCH(b_panel_f32s_q8, "", P_BLOCK_F32S_Q8)
BENCH(b_panel_nocvt,   "", P_BLOCK_NOCVT)
BENCH(b_panel,      "", P_BLOCK)
BENCH(b_panel_rr,   "", P_BLOCK_RR)
BENCH(b_panel_blk4,  "", P_BLOCK_BLK4)
BENCH(b_panel_rr4,   "", P_BLOCK_RR4)
BENCH(b_panel_rr4a,  "", P_BLOCK_RR4_ALATE)
BENCH(b_panel_rr4w,  "", P_BLOCK_RR4_WLATE)
BENCH(b_panel_rr4l,  "", P_BLOCK_RR4_LATE)
BENCH(b_panel_rr4s,  "", P_BLOCK_RR4_SPREAD)
BENCH(b_pf_gcc4,  "movi v7.4s, #0\n", P_BLOCK_F_GCC4)
BENCH(b_pf_blk4,  "", P_BLOCK_F_BLK4)
BENCH(b_pf_rr4,   "", P_BLOCK_F_RR4)
BENCH(b_pf_rr4p,  "", P_BLOCK_F_RR4_LDP)
BENCH(b_pf_rr4s,  "", P_BLOCK_F_RR4S)
BENCH(b_pf_rr4di, "", P_BLOCK_F_RR4DI)
BENCH(b_panel_q8,   "", P_BLOCK_Q8)
BENCH(b_panel_bare, "", P_BLOCK_BARE)
BENCH(b_panel8,     "", P_BLOCK8)

/* ------------------------------------------------------------------------- */

typedef struct {
    const char *name;
    double (*fn)(uint64_t, const void *);
    int ins;      /* instructions per loop iteration (body is emitted twice) */
    int macs;     /* MACs per loop iteration, 0 if not a MAC test */
} test;

static const test tests[] = {
    { "sdot  v.16b    ", b_sdot_v,  32, 32 * 16 },
    { "sdot  v.4b[i]  ", b_sdot_e,  32, 32 * 16 },
    { "udot  v.16b    ", b_udot_v,  32, 32 * 16 },
    { "mla   v.4s     ", b_mla_v,   32, 32 * 4  },
    { "fmla  v.4s     ", b_fmla_v,  32, 32 * 4  },
    { "fmla  v.s[i]   ", b_fmla_e,  32, 32 * 4  },
    { "fmul  v.s[i]   ", b_fmul_e,  32, 0 },
    { "add   v.4s     ", b_add_v,   32, 0 },
    { "movi  v.4s, #0 ", b_movi,    32, 0 },
    { "scvtf v.4s     ", b_scvtf,   32, 0 },
    { "fcvtl v.4s,.4h ", b_fcvtl,   32, 0 },
    { "fcvtn v.4h,.4s ", b_fcvtn,   32, 0 },
    { "fdiv  v.4s     ", b_fdiv,    32, 0 },
    { "frecpe v.4s    ", b_frecpe,  32, 0 },
    { "trn1  v.4s     ", b_trn,     32, 0 },
    { "ldr   q (128b) ", b_ldrq,    32, 0 },
    { "ldr   d (64b)  ", b_ldrd,    32, 0 },
    { "ldr   s (32b)  ", b_ldrs,    32, 0 },
    { "ldp   q,q      ", b_ldpq,    16, 0 },
    { "sdot 1 chain  ", b_sdot_c1, 32, 32 * 16 },
    { "sdot 2 chains ", b_sdot_c2, 32, 32 * 16 },
    { "sdot 3 chains ", b_sdot_c3, 32, 32 * 16 },
    { "sdot 4 chains ", b_sdot_c4, 32, 32 * 16 },
    { "sdot 5 chains ", b_sdot_c5, 32, 32 * 16 },
    { "sdot 6 chains ", b_sdot_c6, 32, 32 * 16 },
    { "sdot 8 chains ", b_sdot_c8, 32, 32 * 16 },
    { "fmla 1 chain  ", b_fmla_c1, 32, 0 },
    { "fmla 4 chains ", b_fmla_c4, 32, 0 },
    { "fmla 8 chains ", b_fmla_c8, 32, 0 },
    { "8 sdot + 8 scvtf",b_mix_sdot_scvtf,32, 0 },
    { "8 sdot + 8 fcvtl",b_mix_sdot_fcvtl,32, 0 },
    { "8 sdot + 8 add ", b_mix_sdot_add,  32, 0 },
    { "8 sdot + 8 fmla", b_mix_sdot_fmla, 32, 0 },
    { "8 sdot + 8 mla ", b_mix_sdot_mla,  32, 0 },
    { "8 sdot + 8 ldrq", b_mix_sdot_ldq,  32, 0 },
    { "8 sdot[i]+8 add", b_mix_sdote_add, 32, 0 },
    { "PANEL q4_1 blk ", b_panel,      160, 2 * 512 },
    { "PANEL q4_1 rr  ", b_panel_rr,   160, 2 * 512 },
    { "PANEL 4addr blk ", b_panel_blk4, 160, 2 * 512 },
    { "PANEL 4addr rr  ", b_panel_rr4,  160, 2 * 512 },
    { "PANEL 4a rr+actl", b_panel_rr4a, 160, 2 * 512 },
    { "PANEL 4a rr+wl  ", b_panel_rr4w, 160, 2 * 512 },
    { "PANEL 4a rr+both", b_panel_rr4l, 160, 2 * 512 },
    { "PANEL 4a rr+all ", b_panel_rr4s, 160, 2 * 512 },
    { "FP32 gcc  col   ", b_pf_gcc4,  148, 2 * 512 },
    { "FP32 h3   col   ", b_pf_blk4,  156, 2 * 512 },
    { "FP32 rr LDP wts ", b_pf_rr4p,  148, 2 * 512 },
    { "FP32 rr hoisted ", b_pf_rr4,   156, 2 * 512 },
    { "FP32 rr spread  ", b_pf_rr4s,  156, 2 * 512 },
    { "FP32 rr+h5 sprd ", b_pf_rr4di, 144, 2 * 512 },
    { "PANEL q8_0 blk ", b_panel_q8,   144, 2 * 512 },
    { "PANEL sdots only",b_panel_bare, 108, 2 * 512 },
    { "PANEL 8-row blk", b_panel8,     248, 2 * 1024 },
    { "PANEL fp32 scale",b_panel_f32s,    156, 2 * 512 },
    { "PANEL fp32 q8_0", b_panel_f32s_q8, 140, 2 * 512 },
    { "PANEL no scvtf",  b_panel_nocvt,   156, 2 * 512 },
    { "PANEL gcc, as was", b_panel_gcc0,     152, 2 * 512 },
    { "PANEL fp32, MOV  ", b_panel_mov,      156, 2 * 512 },
    { "PANEL fp32, LDP  ", b_panel_ldp,      148, 2 * 512 },
    { "PANEL fp32,LDP+MOV",b_panel_gcc,      148, 2 * 512 },
    { "PANEL fp32+scaleT",b_panel_di,        150, 2 * 512 },
    { "PANEL (no act ld)", b_panel_noact,     134, 2 * 512 },
    { "PANEL bias trick", b_panel_magic,     160, 2 * 512 },
    { "PANEL bias+fp32 ", b_panel_magic32,   156, 2 * 512 },
    { "PANEL bias+fp32 q8",b_panel_magic32q8,140, 2 * 512 },
};

int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 3;
    uint64_t iters = (argc > 2 ? (uint64_t)atoll(argv[2]) : 20) * 1000000ull;

    cpu_set_t set; CPU_ZERO(&set); CPU_SET(0, &set);
    if (sched_setaffinity(0, sizeof set, &set))
        fprintf(stderr, "isabench: could not pin to cpu0, numbers may drift\n");

    /* 512 bytes, aligned, and the panel test's activations live inside it */
    static _Alignas(64) int8_t buf[512];
    for (int i = 0; i < 512; i++) buf[i] = (int8_t)(i * 7 + 1);

    double mhz0 = sys_mhz();
    printf("isabench: cpu0, %.0f MHz, %llu iterations, %d reps\n",
           mhz0, (unsigned long long)iters, reps);
    printf("  %-16s %10s %8s %8s %8s\n",
           "instruction", "ns/iter", "cyc/ins", "ins/cyc", "MAC/cyc");

    int nt = (int)(sizeof tests / sizeof tests[0]);
    for (int i = 0; i < nt; i++) {
        double best = 1e30;
        for (int r = 0; r < reps; r++) {
            double s = tests[i].fn(iters, buf);
            if (s < best) best = s;
        }
        double cyc = best * mhz0 * 1e6 / (double)iters;   /* cycles per iteration */
        printf("  %-16s %10.3f %8.3f %8.3f", tests[i].name,
               best * 1e9 / (double)iters, cyc / tests[i].ins,
               tests[i].ins / cyc);
        if (tests[i].macs) printf(" %8.2f", tests[i].macs / cyc);
        printf("\n");
    }
    double mhz1 = sys_mhz();
    if (mhz1 != mhz0) {
        printf("  !! frequency moved %.0f -> %.0f MHz: void this run\n", mhz0, mhz1);
        return 2;
    }
    printf("  frequency %.0f MHz at both ends\n", mhz1);
    return 0;
}
