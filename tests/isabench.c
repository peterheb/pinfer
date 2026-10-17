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
#error "tests/isabench is aarch64 inline asm: build it on the board"
#endif

/* The dot-product sequences are ARMv8.2 and the assembler rejects them on an
 * ARMv8.0 target, which is every A53 and A72 board in the fleet. They are
 * guarded rather than dropped: on a Pi 5 the file still asks the A76 every
 * question it asked before, and on a Pi 3 it asks the ARMv8.0 questions
 * instead — what SMULL/SMLAL/SADALP issue at, whether 64-bit lanes pair,
 * which addressing mode the one AGU likes, and what the decode dots and the
 * prefill panel cost in that instruction set. */
#ifdef __ARM_FEATURE_DOTPROD
#define PN_DOT 1
#else
#define PN_DOT 0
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
    "v26","v27","v28","v29","v30","v31","x9","x10"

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
/* the exponential's two converts (backend/neon-dp pn_k_exp4), and the plain
 * add that rounding by 1.5 * 2^23 would put in their place */
#define I_FRINTN(n)  "frintn v" #n ".4s, v2.4s\n"
#define I_FCVTZS(n)  "fcvtzs v" #n ".4s, v2.4s\n"
#define I_FADD_V(n)  "fadd v" #n ".4s, v0.4s, v1.4s\n"

#if PN_DOT
BENCH(b_sdot_v, "", R16(I_SDOT_V))
BENCH(b_sdot_e, "", R16(I_SDOT_E))
BENCH(b_udot_v, "", R16(I_UDOT_V))
#endif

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
BENCH(b_frintn, "", R16(I_FRINTN))
BENCH(b_fcvtzs, "", R16(I_FCVTZS))
BENCH(b_fadd_v, "", R16(I_FADD_V))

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

#if PN_DOT
BENCH(b_sdot_c1, "", C1(I_SDOT_E))
BENCH(b_sdot_c2, "", C2(I_SDOT_E))
BENCH(b_sdot_c3, "", C3(I_SDOT_E))
BENCH(b_sdot_c4, "", C4(I_SDOT_E))
BENCH(b_sdot_c5, "", C5(I_SDOT_E))
BENCH(b_sdot_c6, "", C6(I_SDOT_E))
BENCH(b_sdot_c8, "", C8(I_SDOT_E))
#endif

BENCH(b_fmla_c1, "", C1(I_FMLA_V))
BENCH(b_fmla_c4, "", C4(I_FMLA_V))
BENCH(b_fmla_c8, "", C8(I_FMLA_V))

/* ---- do they share a pipe? ---------------------------------------------- */

#if PN_DOT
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
#endif


#define M_SDOT_SCVTF R8A(I_SDOT_V) R8B(I_SCVTF)
#define M_SDOT_FCVTL R8A(I_SDOT_V) R8B(I_FCVTL)

#if PN_DOT
BENCH(b_mix_sdot_scvtf, "", M_SDOT_SCVTF)
BENCH(b_mix_sdot_fcvtl, "", M_SDOT_FCVTL)
BENCH(b_mix_sdot_add,  "", M_SDOT_ADD)
BENCH(b_mix_sdot_fmla, "", M_SDOT_FMLA)
BENCH(b_mix_sdot_mla,  "", M_SDOT_MLA)
BENCH(b_mix_sdot_ldq,  "", M_SDOT_LDQ)
BENCH(b_mix_sdote_add, "", M_SDOTE_ADD)
#endif


#if PN_DOT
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
#endif


/* ---- ARMv8.0: the instruction set backend/neon actually has -------------- */
/*
 * Everything above is the A76's. These are the questions an ARMv8.0 core has
 * to answer, and they are different questions: there is no SDOT, so 32 int8
 * MACs cost six ops through int16 (or five when both operands' magnitudes let
 * four products share a lane), and on an in-order A53 a 128-bit vector op
 * takes both FP ports while a 64-bit one can pair with another. One AGU
 * allows one memory op a cycle and L1D hands over eight bytes of it, so `ldr
 * q` against `ldr d` prices the port and not the instruction.
 *
 * The blocks at the end are the kernels themselves, instruction for
 * instruction: the q8_0 and q4_0 decode groups and the prefill panel's inner
 * block, each in the order gcc emits from the intrinsics (every load hoisted
 * to the top of the block, two int16 temporaries reused down the chain) and
 * in a hand order (the four row groups' multiplies interleaved so the SADALP
 * drains have something to sit behind, the loads spread one per multiply,
 * post-increment addressing). Same multiset of instructions in each pair;
 * only the order and the addressing mode move.
 */
#define I_SMULL(n)   "smull  v" #n ".8h, v0.8b, v1.8b\n"
#define I_SMLAL(n)   "smlal  v" #n ".8h, v0.8b, v1.8b\n"
#define I_SMLAL2(n)  "smlal2 v" #n ".8h, v0.16b, v1.16b\n"
#define I_SADALP(n)  "sadalp v" #n ".4s, v2.8h\n"
#define I_ADDP(n)    "addp   v" #n ".4s, v0.4s, v1.4s\n"
#define I_ADDV_B(n)  "add    v" #n ".16b, v0.16b, v1.16b\n"
#define I_AND_V(n)   "and    v" #n ".16b, v0.16b, v1.16b\n"
#define I_USHR_V(n)  "ushr   v" #n ".16b, v0.16b, #4\n"
#define I_BSL_V(n)   "bsl    v" #n ".16b, v0.16b, v1.16b\n"
#define I_TBL_V(n)   "tbl    v" #n ".16b, {v0.16b}, v1.16b\n"
#define I_ZIP_V(n)   "zip1   v" #n ".16b, v0.16b, v1.16b\n"
#define I_UZP_V(n)   "uzp1   v" #n ".16b, v0.16b, v1.16b\n"
/* the same shapes on D registers: 64-bit ops are what can pair on this core */
#define I_ADD_D(n)   "add    v" #n ".8b, v0.8b, v1.8b\n"
#define I_MLA_D(n)   "mla    v" #n ".2s, v0.2s, v1.2s\n"
#define I_FMLA_D(n)  "fmla   v" #n ".2s, v0.2s, v1.2s\n"

BENCH(b_smull,  "", R16(I_SMULL))
BENCH(b_smlal2, "", R16(I_SMLAL2))
BENCH(b_sadalp, "", R16(I_SADALP))
BENCH(b_addp,   "", R16(I_ADDP))
BENCH(b_addb,   "", R16(I_ADDV_B))
BENCH(b_andv,   "", R16(I_AND_V))
BENCH(b_ushr,   "", R16(I_USHR_V))
BENCH(b_bsl,    "", R16(I_BSL_V))
BENCH(b_tbl,    "", R16(I_TBL_V))
BENCH(b_zip,    "", R16(I_ZIP_V))
BENCH(b_uzp,    "", R16(I_UZP_V))
BENCH(b_add_d,  "", R16(I_ADD_D))
BENCH(b_mla_d,  "", R16(I_MLA_D))
BENCH(b_fmla_d, "", R16(I_FMLA_D))

/* how many independent int16 accumulators the multiply chain needs */
BENCH(b_smlal_c1, "", C1(I_SMLAL))
BENCH(b_smlal_c2, "", C2(I_SMLAL))
BENCH(b_smlal_c4, "", C4(I_SMLAL))
BENCH(b_smlal_c8, "", C8(I_SMLAL))
BENCH(b_sadalp_c1, "", C1(I_SADALP))
BENCH(b_sadalp_c2, "", C2(I_SADALP))
BENCH(b_sadalp_c4, "", C4(I_SADALP))

/* does a vector op pair with a load, and does a 64-bit one pair with a
 * 64-bit load? The mixes are eight and eight, so a pair that dual-issues
 * finishes in eight cycles and one that does not in sixteen. */
#define A_LDQ8 \
    "ldr q24, [%[p], #0]\n"   "ldr q25, [%[p], #16]\n"  \
    "ldr q26, [%[p], #32]\n"  "ldr q27, [%[p], #48]\n"  \
    "ldr q28, [%[p], #64]\n"  "ldr q29, [%[p], #80]\n"  \
    "ldr q30, [%[p], #96]\n"  "ldr q31, [%[p], #112]\n"
#define A_LDD8 \
    "ldr d24, [%[p], #0]\n"   "ldr d25, [%[p], #8]\n"   \
    "ldr d26, [%[p], #16]\n"  "ldr d27, [%[p], #24]\n"  \
    "ldr d28, [%[p], #32]\n"  "ldr d29, [%[p], #40]\n"  \
    "ldr d30, [%[p], #48]\n"  "ldr d31, [%[p], #56]\n"
#define A_PRFM8 \
    "prfm pldl1keep, [%[p], #64]\n"  "prfm pldl1keep, [%[p], #128]\n" \
    "prfm pldl1keep, [%[p], #192]\n" "prfm pldl1keep, [%[p], #256]\n" \
    "prfm pldl1keep, [%[p], #320]\n" "prfm pldl1keep, [%[p], #384]\n" \
    "prfm pldl1keep, [%[p], #448]\n" "prfm pldl1keep, [%[p], #0]\n"
#define M_SMULL_LDQ R8A(I_SMULL) A_LDQ8
#define M_ADDB_LDQ  R8A(I_ADDV_B) A_LDQ8
#define M_ADDD_LDD  R8A(I_ADD_D) A_LDD8
#define M_ADDB_ADDB R8A(I_ADDV_B) R8B(I_ADDV_B)
#define M_ADDD_ADDD R8A(I_ADD_D) R8B(I_ADD_D)
#define M_ADDB_PRFM R8A(I_ADDV_B) A_PRFM8
BENCH(b_mix_smull_ldq, "", M_SMULL_LDQ)
BENCH(b_mix_addb_ldq,  "", M_ADDB_LDQ)
BENCH(b_mix_addd_ldd,  "", M_ADDD_LDD)
BENCH(b_mix_addb_addb, "", M_ADDB_ADDB)
BENCH(b_mix_addd_addd, "", M_ADDD_ADDD)
BENCH(b_mix_addb_prfm, "", M_ADDB_PRFM)

/* post-increment against a 12-bit immediate offset, same sixteen loads */
#define A_LDQ16_PI \
    "mov x9, %[p]\n" \
    "ldr q16, [x9], #16\n" "ldr q17, [x9], #16\n" \
    "ldr q18, [x9], #16\n" "ldr q19, [x9], #16\n" \
    "ldr q20, [x9], #16\n" "ldr q21, [x9], #16\n" \
    "ldr q22, [x9], #16\n" "ldr q23, [x9], #16\n" \
    "ldr q24, [x9], #16\n" "ldr q25, [x9], #16\n" \
    "ldr q26, [x9], #16\n" "ldr q27, [x9], #16\n" \
    "ldr q28, [x9], #16\n" "ldr q29, [x9], #16\n" \
    "ldr q30, [x9], #16\n" "ldr q31, [x9], #16\n"
#define A_LDD16_PI \
    "mov x9, %[p]\n" \
    "ldr d16, [x9], #8\n" "ldr d17, [x9], #8\n" \
    "ldr d18, [x9], #8\n" "ldr d19, [x9], #8\n" \
    "ldr d20, [x9], #8\n" "ldr d21, [x9], #8\n" \
    "ldr d22, [x9], #8\n" "ldr d23, [x9], #8\n" \
    "ldr d24, [x9], #8\n" "ldr d25, [x9], #8\n" \
    "ldr d26, [x9], #8\n" "ldr d27, [x9], #8\n" \
    "ldr d28, [x9], #8\n" "ldr d29, [x9], #8\n" \
    "ldr d30, [x9], #8\n" "ldr d31, [x9], #8\n"
BENCH(b_ldrq_pi, "", A_LDQ16_PI)
BENCH(b_ldrd_pi, "", A_LDD16_PI)

/* ---- the ARMv8.0 kernels, instruction for instruction ------------------- */

/* 32 int8 MACs is six ops here: two products per int16 lane is the limit
 * (128*127*2 = 32512), so the pair of drains is not optional. A nibble panel
 * gets five instead, because four products of a 0..15 nibble by a +-127
 * activation are 7620 and fit in one lane. The `S` forms below are what gcc
 * emits: it turns the zero-seeded first drain into SADDLP, which needs no
 * MOVI to seed and carries no dependency on one.
 */
#define A_FOLD4 \
    "addp v2.4s, v20.4s, v21.4s\n" \
    "addp v3.4s, v22.4s, v23.4s\n" \
    "addp v2.4s, v2.4s, v3.4s\n" \
    "scvtf v2.4s, v2.4s\n"

/* --- the prefill panel: PN_PANEL_LOADW + four PN_PANEL_COLs, in the shape
 * gcc 14.2 actually emits from the intrinsics: the eight weight loads paired
 * into four LDPs, the fp32 scale and min as two LDRs, and the zero-seeded
 * first accumulate folded into SADDLP so there is no MOVI to seed and no
 * dependency on it. v8..v15 the four rows' 32 weights, v6/v7 their scale and
 * min, v16..v19 the four columns' float accumulators, 512 MACs a block.
 *
 * `6op` is what the shipped kernel asks for at every type: two products per
 * int16 lane, so two drains. `5op` is the nibble form, valid for q4_0, q4_1
 * and q4_k because their panels hold 0..15 and four products fit in a lane.
 * `ilv` gives the four row groups a temporary each instead of reusing two,
 * which is the only thing about the order a hand scheduler would change. */
#define A_PLOADW \
    "ldp q8,  q9,  [%[p], #0]\n"   "ldp q10, q11, [%[p], #32]\n" \
    "ldp q12, q13, [%[p], #64]\n"  "ldp q14, q15, [%[p], #96]\n" \
    "ldr q6,  [%[p], #128]\n" "ldr q7,  [%[p], #144]\n"
#define A_M32S(acc, t0, t1, w0, w1, a0, a1) \
    "smull  v" #t0 ".8h, v" #w0 ".8b,  v" #a0 ".8b\n"  \
    "smlal2 v" #t0 ".8h, v" #w0 ".16b, v" #a0 ".16b\n" \
    "smull  v" #t1 ".8h, v" #w1 ".8b,  v" #a1 ".8b\n"  \
    "smlal2 v" #t1 ".8h, v" #w1 ".16b, v" #a1 ".16b\n" \
    "saddlp v" #acc ".4s, v" #t0 ".8h\n" \
    "sadalp v" #acc ".4s, v" #t1 ".8h\n"
#define A_M32S_MUL(t0, t1, w0, w1, a0, a1) \
    "smull  v" #t0 ".8h, v" #w0 ".8b,  v" #a0 ".8b\n"  \
    "smlal2 v" #t0 ".8h, v" #w0 ".16b, v" #a0 ".16b\n" \
    "smull  v" #t1 ".8h, v" #w1 ".8b,  v" #a1 ".8b\n"  \
    "smlal2 v" #t1 ".8h, v" #w1 ".16b, v" #a1 ".16b\n"
#define A_M32S_DRN(acc, t0, t1) \
    "saddlp v" #acc ".4s, v" #t0 ".8h\n" \
    "sadalp v" #acc ".4s, v" #t1 ".8h\n"
#define A_M32NS(acc, t0, w0, w1, a0, a1) \
    "smull  v" #t0 ".8h, v" #w0 ".8b,  v" #a0 ".8b\n"  \
    "smlal2 v" #t0 ".8h, v" #w0 ".16b, v" #a0 ".16b\n" \
    "smlal  v" #t0 ".8h, v" #w1 ".8b,  v" #a1 ".8b\n"  \
    "smlal2 v" #t0 ".8h, v" #w1 ".16b, v" #a1 ".16b\n" \
    "saddlp v" #acc ".4s, v" #t0 ".8h\n"
#define A_M32NS_MUL(t0, w0, w1, a0, a1) \
    "smull  v" #t0 ".8h, v" #w0 ".8b,  v" #a0 ".8b\n"  \
    "smlal2 v" #t0 ".8h, v" #w0 ".16b, v" #a0 ".16b\n" \
    "smlal  v" #t0 ".8h, v" #w1 ".8b,  v" #a1 ".8b\n"  \
    "smlal2 v" #t0 ".8h, v" #w1 ".16b, v" #a1 ".16b\n"
#define A_PEPI(acc) \
    A_FOLD4 \
    "ldr s4, [%[p], #288]\n" "fmul v5.4s, v6.4s, v4.s[0]\n" \
    "fmla v" #acc ".4s, v5.4s, v2.4s\n" \
    "ldr s4, [%[p], #292]\n" "fmla v" #acc ".4s, v7.4s, v4.s[0]\n"
#define A_PEPI_Q8(acc) \
    A_FOLD4 \
    "ldr s4, [%[p], #288]\n" "fmul v5.4s, v6.4s, v4.s[0]\n" \
    "fmla v" #acc ".4s, v5.4s, v2.4s\n"
#define A_PACT(o0, o1) \
    "ldr q0, [%[p], #" #o0 "]\n" "ldr q1, [%[p], #" #o1 "]\n"
#define A_PCOL6(acc, o0, o1) A_PACT(o0, o1) \
    A_M32S(20, 24, 25, 8,  9,  0, 1) A_M32S(21, 24, 25, 10, 11, 0, 1) \
    A_M32S(22, 24, 25, 12, 13, 0, 1) A_M32S(23, 24, 25, 14, 15, 0, 1) \
    A_PEPI(acc)
#define A_PCOL6Q8(acc, o0, o1) A_PACT(o0, o1) \
    A_M32S(20, 24, 25, 8,  9,  0, 1) A_M32S(21, 24, 25, 10, 11, 0, 1) \
    A_M32S(22, 24, 25, 12, 13, 0, 1) A_M32S(23, 24, 25, 14, 15, 0, 1) \
    A_PEPI_Q8(acc)
#define A_PCOL6I(acc, o0, o1) A_PACT(o0, o1) \
    A_M32S_MUL(24, 25, 8,  9,  0, 1) A_M32S_MUL(26, 27, 10, 11, 0, 1) \
    A_M32S_MUL(28, 29, 12, 13, 0, 1) A_M32S_MUL(30, 31, 14, 15, 0, 1) \
    A_M32S_DRN(20, 24, 25) A_M32S_DRN(21, 26, 27) \
    A_M32S_DRN(22, 28, 29) A_M32S_DRN(23, 30, 31) \
    A_PEPI(acc)
#define A_PCOL5(acc, o0, o1) A_PACT(o0, o1) \
    A_M32NS(20, 24, 8,  9,  0, 1) A_M32NS(21, 24, 10, 11, 0, 1) \
    A_M32NS(22, 24, 12, 13, 0, 1) A_M32NS(23, 24, 14, 15, 0, 1) \
    A_PEPI(acc)
#define A_PCOL5I(acc, o0, o1) A_PACT(o0, o1) \
    A_M32NS_MUL(24, 8,  9,  0, 1) A_M32NS_MUL(25, 10, 11, 0, 1) \
    A_M32NS_MUL(26, 12, 13, 0, 1) A_M32NS_MUL(27, 14, 15, 0, 1) \
    "saddlp v20.4s, v24.8h\n" "saddlp v21.4s, v25.8h\n" \
    "saddlp v22.4s, v26.8h\n" "saddlp v23.4s, v27.8h\n" \
    A_PEPI(acc)

#define A_PANEL6   A_PLOADW A_PCOL6(16,160,176)   A_PCOL6(17,192,208) \
                            A_PCOL6(18,224,240)   A_PCOL6(19,256,272)
#define A_PANEL6Q8 A_PLOADW A_PCOL6Q8(16,160,176) A_PCOL6Q8(17,192,208) \
                            A_PCOL6Q8(18,224,240) A_PCOL6Q8(19,256,272)
#define A_PANEL6I  A_PLOADW A_PCOL6I(16,160,176)  A_PCOL6I(17,192,208) \
                            A_PCOL6I(18,224,240)  A_PCOL6I(19,256,272)
#define A_PANEL5   A_PLOADW A_PCOL5(16,160,176)   A_PCOL5(17,192,208) \
                            A_PCOL5(18,224,240)   A_PCOL5(19,256,272)
#define A_PANEL5I  A_PLOADW A_PCOL5I(16,160,176)  A_PCOL5I(17,192,208) \
                            A_PCOL5I(18,224,240)  A_PCOL5I(19,256,272)
BENCH(b_a_panel6,   "", A_PANEL6)
BENCH(b_a_panel6q8, "", A_PANEL6Q8)
BENCH(b_a_panel6i,  "", A_PANEL6I)
BENCH(b_a_panel5,   "", A_PANEL5)
BENCH(b_a_panel5i,  "", A_PANEL5I)

/* --- the decode dots: one four-block group, 128 MACs, in the shape gcc emits
 * (LDP-paired loads all hoisted to the top, SADDLP for the zero-seeded drain,
 * the four blocks' multiplies round-robined - gcc already does that) and in a
 * hand shape (post-increment addressing off two walking pointers, the loads
 * for block b+1 issued inside block b's multiplies). Same instructions either
 * way but for the two pointer setups.
 * Weights at +0, activations at +128, the four fp16 weight scales at +288 and
 * the four activation scales and block sums at +304 and +320. */
#define A_DEPI_Q8 \
    "ldr d28, [%[p], #288]\n" "fcvtl v28.4s, v28.4h\n" \
    "ldr q29, [%[p], #304]\n" "fmul v29.4s, v28.4s, v29.4s\n" \
    "fmla v16.4s, v29.4s, v2.4s\n"
#define A_DEPI_Q40 \
    "ldr q29, [%[p], #304]\n" "fmul v2.4s, v29.4s, v2.4s\n" \
    "ldr q30, [%[p], #320]\n" "fmls v2.4s, v31.4s, v30.4s\n" \
    "ldr d28, [%[p], #288]\n" "fcvtl v28.4s, v28.4h\n" \
    "fmla v16.4s, v28.4s, v2.4s\n"
#define A_DW8 \
    "ldp q8,  q9,  [%[p], #0]\n"   "ldp q10, q11, [%[p], #32]\n" \
    "ldp q12, q13, [%[p], #64]\n"  "ldp q14, q15, [%[p], #96]\n"
#define A_DA8 \
    "ldp q0, q1, [%[p], #128]\n"   "ldp q2, q3, [%[p], #160]\n" \
    "ldp q4, q5, [%[p], #192]\n"   "ldp q6, q7, [%[p], #224]\n"
#define A_DOT_Q8 \
    A_DW8 A_DA8 \
    A_M32S(20, 24, 25, 8,  9,  0, 1) \
    A_M32S(21, 24, 25, 10, 11, 2, 3) \
    A_M32S(22, 24, 25, 12, 13, 4, 5) \
    A_M32S(23, 24, 25, 14, 15, 6, 7) \
    A_FOLD4 A_DEPI_Q8
#define A_DOT_Q8_PI \
    "mov x9, %[p]\n" "add x10, %[p], #128\n" \
    "ldp q8,  q9,  [x9], #32\n"  "ldp q0, q1, [x10], #32\n" \
    A_M32S_MUL(24, 25, 8, 9, 0, 1) \
    "ldp q10, q11, [x9], #32\n"  "ldp q2, q3, [x10], #32\n" \
    A_M32S_MUL(26, 27, 10, 11, 2, 3) \
    "ldp q12, q13, [x9], #32\n"  "ldp q4, q5, [x10], #32\n" \
    A_M32S_MUL(28, 29, 12, 13, 4, 5) \
    "ldp q14, q15, [x9], #32\n"  "ldp q6, q7, [x10], #32\n" \
    A_M32S_MUL(30, 31, 14, 15, 6, 7) \
    A_M32S_DRN(20, 24, 25) A_M32S_DRN(21, 26, 27) \
    A_M32S_DRN(22, 28, 29) A_M32S_DRN(23, 30, 31) \
    A_FOLD4 A_DEPI_Q8
/* q4_0: half the weight loads, an AND and a USHR a block, and the five-op
 * nibble MAC. v26 is the 0x0F mask, v31 the constant 8.0. */
#define A_DW4 \
    "ldp q8, q10, [%[p], #0]\n"   "ldp q12, q14, [%[p], #32]\n"
#define A_NIB(w, e, o) \
    "and  v" #e ".16b, v" #w ".16b, v26.16b\n" \
    "ushr v" #o ".16b, v" #w ".16b, #4\n"
#define A_DOT_Q40 \
    A_DW4 A_DA8 \
    A_NIB(8,  17, 18) A_M32NS(20, 24, 17, 18, 0, 1) \
    A_NIB(10, 17, 18) A_M32NS(21, 24, 17, 18, 2, 3) \
    A_NIB(12, 17, 18) A_M32NS(22, 24, 17, 18, 4, 5) \
    A_NIB(14, 17, 18) A_M32NS(23, 24, 17, 18, 6, 7) \
    A_FOLD4 A_DEPI_Q40
#define A_DOT_Q40_PI \
    "mov x9, %[p]\n" "add x10, %[p], #128\n" \
    "ldp q8, q10, [x9], #32\n"   "ldp q0, q1, [x10], #32\n" \
    A_NIB(8, 17, 18) A_M32NS_MUL(24, 17, 18, 0, 1) \
    "ldp q2, q3, [x10], #32\n" \
    A_NIB(10, 19, 27) A_M32NS_MUL(25, 19, 27, 2, 3) \
    "ldp q12, q14, [x9], #32\n"  "ldp q4, q5, [x10], #32\n" \
    A_NIB(12, 28, 29) A_M32NS_MUL(30, 28, 29, 4, 5) \
    "ldp q6, q7, [x10], #32\n" \
    A_NIB(14, 9, 11) A_M32NS_MUL(13, 9, 11, 6, 7) \
    "saddlp v20.4s, v24.8h\n" "saddlp v21.4s, v25.8h\n" \
    "saddlp v22.4s, v30.8h\n" "saddlp v23.4s, v13.8h\n" \
    A_FOLD4 A_DEPI_Q40
BENCH(b_a_dot_q8,     "", A_DOT_Q8)
BENCH(b_a_dot_q8_pi,  "", A_DOT_Q8_PI)
BENCH(b_a_dot_q40,    "movi v26.16b, #15\n fmov v31.4s, #8.0\n", A_DOT_Q40)
BENCH(b_a_dot_q40_pi, "movi v26.16b, #15\n fmov v31.4s, #8.0\n", A_DOT_Q40_PI)

/* q6_k, one 128-weight half: six packed loads, eight runs of sixteen each
 * with an accumulator of its own because the scale is per sixteen, and the
 * -32 carried either in the weights (a SUB a run) or on the activation side
 * (four int32 loads and four adds a super-block, so two of each over this
 * half). The unpack is the bit-select form: BIF writes into the shifted qh
 * register, which is dead after, so the 0x30 mask survives the loop.
 * v26 is 0x0F, v27 0x30, v30 the 32 bias, v31 the float accumulator. */
#define A_Q6_LOAD \
    "ldr q8,  [%[p], #0]\n"   "ldr q9,  [%[p], #16]\n" \
    "ldr q10, [%[p], #32]\n"  "ldr q11, [%[p], #48]\n" \
    "ldr q12, [%[p], #64]\n"  "ldr q13, [%[p], #80]\n"
#define A_Q6_ACT \
    "ldr q0, [%[p], #128]\n"  "ldr q1, [%[p], #144]\n"  \
    "ldr q2, [%[p], #160]\n"  "ldr q3, [%[p], #176]\n"  \
    "ldr q4, [%[p], #192]\n"  "ldr q5, [%[p], #208]\n"  \
    "ldr q6, [%[p], #224]\n"  "ldr q7, [%[p], #240]\n"
#define A_Q6_SEED \
    "movi v14.4s, #0\n" "movi v15.4s, #0\n" "movi v16.4s, #0\n" \
    "movi v17.4s, #0\n" "movi v18.4s, #0\n" "movi v19.4s, #0\n" \
    "movi v20.4s, #0\n" "movi v21.4s, #0\n"
/* one run: the shifted qh into v22, the nibble into v23, BIF, the bias, then
 * three ops of multiply-accumulate into this run's own int32 accumulator */
#define A_Q6_RUN(acc, t, sh, nib, a, SUB) \
    sh nib \
    "bif  v22.16b, v23.16b, v27.16b\n" \
    SUB \
    "smull  v" #t ".8h, v22.8b,  v" #a ".8b\n"  \
    "smlal2 v" #t ".8h, v22.16b, v" #a ".16b\n" \
    "sadalp v" #acc ".4s, v" #t ".8h\n"
#define A_Q6_SUB   "sub v22.16b, v22.16b, v30.16b\n"
#define A_Q6_NOSUB ""
#define A_Q6_BODY(SUB) \
    A_Q6_RUN(14, 24, "shl  v22.16b, v12.16b, #4\n", "and  v23.16b, v8.16b,  v26.16b\n", 0, SUB) \
    A_Q6_RUN(15, 25, "shl  v22.16b, v13.16b, #4\n", "and  v23.16b, v9.16b,  v26.16b\n", 1, SUB) \
    A_Q6_RUN(16, 24, "shl  v22.16b, v12.16b, #2\n", "and  v23.16b, v10.16b, v26.16b\n", 2, SUB) \
    A_Q6_RUN(17, 25, "shl  v22.16b, v13.16b, #2\n", "and  v23.16b, v11.16b, v26.16b\n", 3, SUB) \
    A_Q6_RUN(18, 24, "mov  v22.16b, v12.16b\n",     "ushr v23.16b, v8.16b,  #4\n",      4, SUB) \
    A_Q6_RUN(19, 25, "mov  v22.16b, v13.16b\n",     "ushr v23.16b, v9.16b,  #4\n",      5, SUB) \
    A_Q6_RUN(20, 24, "ushr v22.16b, v12.16b, #2\n", "ushr v23.16b, v10.16b, #4\n",      6, SUB) \
    A_Q6_RUN(21, 25, "ushr v22.16b, v13.16b, #2\n", "ushr v23.16b, v11.16b, #4\n",      7, SUB)
#define A_Q6_FOLD \
    "addp v2.4s, v14.4s, v15.4s\n" "addp v3.4s, v16.4s, v17.4s\n" \
    "addp v2.4s, v2.4s, v3.4s\n" \
    "addp v4.4s, v18.4s, v19.4s\n" "addp v5.4s, v20.4s, v21.4s\n" \
    "addp v4.4s, v4.4s, v5.4s\n"
#define A_Q6_SCALE \
    "scvtf v2.4s, v2.4s\n" "scvtf v4.4s, v4.4s\n" \
    "ldr q6, [%[p], #304]\n" "zip1 v7.4s, v6.4s, v6.4s\n" \
    "zip2 v6.4s, v6.4s, v6.4s\n" \
    "ldr q24, [%[p], #336]\n" "fmul v7.4s, v24.4s, v7.4s\n" \
    "ldr q25, [%[p], #352]\n" "fmul v6.4s, v25.4s, v6.4s\n" \
    "fmla v31.4s, v7.4s, v2.4s\n" "fmla v31.4s, v6.4s, v4.4s\n"
#define A_Q6_BIAS \
    "ldr q8, [%[p], #368]\n" "add v2.4s, v2.4s, v8.4s\n" \
    "ldr q9, [%[p], #384]\n" "add v4.4s, v4.4s, v9.4s\n"
#define A_Q6K \
    A_Q6_LOAD A_Q6_ACT A_Q6_SEED A_Q6_BODY(A_Q6_SUB) A_Q6_FOLD A_Q6_SCALE
#define A_Q6K_AB \
    A_Q6_LOAD A_Q6_ACT A_Q6_SEED A_Q6_BODY(A_Q6_NOSUB) A_Q6_FOLD A_Q6_BIAS A_Q6_SCALE
BENCH(b_a_q6k,    "movi v26.16b, #15\n movi v27.16b, #48\n movi v30.16b, #32\n", A_Q6K)
BENCH(b_a_q6k_ab, "movi v26.16b, #15\n movi v27.16b, #48\n movi v30.16b, #32\n", A_Q6K_AB)

/* ------------------------------------------------------------------------- */

typedef struct {
    const char *name;
    double (*fn)(uint64_t, const void *);
    int ins;      /* instructions per loop iteration (body is emitted twice) */
    int macs;     /* MACs per loop iteration, 0 if not a MAC test */
} test;

static const test tests[] = {
#if PN_DOT
    { "sdot  v.16b    ", b_sdot_v,  32, 32 * 16 },
    { "sdot  v.4b[i]  ", b_sdot_e,  32, 32 * 16 },
    { "udot  v.16b    ", b_udot_v,  32, 32 * 16 },
#endif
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
    { "frintn v.4s    ", b_frintn,  32, 0 },
    { "fcvtzs v.4s    ", b_fcvtzs,  32, 0 },
    { "fadd  v.4s     ", b_fadd_v,  32, 0 },
    { "ldr   q (128b) ", b_ldrq,    32, 0 },
    { "ldr   d (64b)  ", b_ldrd,    32, 0 },
    { "ldr   s (32b)  ", b_ldrs,    32, 0 },
    { "ldp   q,q      ", b_ldpq,    16, 0 },
#if PN_DOT
    { "sdot 1 chain  ", b_sdot_c1, 32, 32 * 16 },
    { "sdot 2 chains ", b_sdot_c2, 32, 32 * 16 },
    { "sdot 3 chains ", b_sdot_c3, 32, 32 * 16 },
    { "sdot 4 chains ", b_sdot_c4, 32, 32 * 16 },
    { "sdot 5 chains ", b_sdot_c5, 32, 32 * 16 },
    { "sdot 6 chains ", b_sdot_c6, 32, 32 * 16 },
    { "sdot 8 chains ", b_sdot_c8, 32, 32 * 16 },
#endif
    { "fmla 1 chain  ", b_fmla_c1, 32, 0 },
    { "fmla 4 chains ", b_fmla_c4, 32, 0 },
    { "fmla 8 chains ", b_fmla_c8, 32, 0 },
#if PN_DOT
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
#endif
#if !PN_DOT
    { "smull v.8h      ", b_smull,   32, 32 * 8 },
    { "smlal2 v.8h     ", b_smlal2,  32, 32 * 8 },
    { "sadalp v.4s,.8h ", b_sadalp,  32, 0 },
    { "addp  v.4s      ", b_addp,    32, 0 },
    { "add   v.16b     ", b_addb,    32, 0 },
    { "and   v.16b     ", b_andv,    32, 0 },
    { "ushr  v.16b, #4 ", b_ushr,    32, 0 },
    { "bsl   v.16b     ", b_bsl,     32, 0 },
    { "tbl   v.16b     ", b_tbl,     32, 0 },
    { "zip1  v.16b     ", b_zip,     32, 0 },
    { "uzp1  v.16b     ", b_uzp,     32, 0 },
    { "add   v.8b  (64)", b_add_d,   32, 0 },
    { "mla   v.2s  (64)", b_mla_d,   32, 0 },
    { "fmla  v.2s  (64)", b_fmla_d,  32, 0 },
    { "smlal 1 chain  ", b_smlal_c1,  32, 0 },
    { "smlal 2 chains ", b_smlal_c2,  32, 0 },
    { "smlal 4 chains ", b_smlal_c4,  32, 0 },
    { "smlal 8 chains ", b_smlal_c8,  32, 0 },
    { "sadalp 1 chain ", b_sadalp_c1, 32, 0 },
    { "sadalp 2 chains", b_sadalp_c2, 32, 0 },
    { "sadalp 4 chains", b_sadalp_c4, 32, 0 },
    { "8 smull+8 ldr q", b_mix_smull_ldq, 32, 0 },
    { "8 add.16b+8 ldq", b_mix_addb_ldq,  32, 0 },
    { "8 add.8b +8 ldd", b_mix_addd_ldd,  32, 0 },
    { "16 add.16b     ", b_mix_addb_addb, 32, 0 },
    { "16 add.8b  (64)", b_mix_addd_addd, 32, 0 },
    { "8 add.16b+8prfm", b_mix_addb_prfm, 32, 0 },
    { "ldr q post-inc ", b_ldrq_pi, 34, 0 },
    { "ldr d post-inc ", b_ldrd_pi, 34, 0 },
    { "A53 panel q4 6op", b_a_panel6,   150, 2 * 512 },
    { "A53 panel q4 5op", b_a_panel5,   134, 2 * 512 },
    { "A53 panel q4 6 i", b_a_panel6i,  150, 2 * 512 },
    { "A53 panel q4 5 i", b_a_panel5i,  134, 2 * 512 },
    { "A53 panel q8_0  ", b_a_panel6q8, 142, 2 * 512 },
    { "A53 dot q8_0   ", b_a_dot_q8,      41, 2 * 128 },
    { "A53 dot q8_0 pi", b_a_dot_q8_pi,   43, 2 * 128 },
    { "A53 dot q4_0   ", b_a_dot_q40,     42, 2 * 128 },
    { "A53 dot q4_0 pi", b_a_dot_q40_pi,  44, 2 * 128 },
    { "A53 q6_k half  ", b_a_q6k,         84, 2 * 128 },
    { "A53 q6_k bias-a", b_a_q6k_ab,      80, 2 * 128 },
#endif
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
