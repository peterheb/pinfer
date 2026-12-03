# pinfer
#
#   make                          ./pinfer for this machine (backend detected)
#   make BACKEND=ref              scalar C, any POSIX host
#   make BACKEND=neon-dp          ARMv8.2 NEON + SDOT + fp16: Pi 5, RK3588, Apple M
#   make BACKEND=neon             ARMv8.0 NEON: Pi 4, Pi 3, Pi Zero 2 W
#   make BACKEND=avx2             x86-64 AVX2 + FMA + F16C: desktops, WSL
#   make ARCH="llama lfm2"        only these architectures (default: all)
#   make win_x64 / win_arm64      build/win_*/pinfer.exe, cross-built with llvm-mingw
#   make sign                     both .exe files, signed by your own sign.bat (WSL)
#   make check                    the fast tier, before every commit
#   make check-full               all of it, before a release (see the tiers below)
#   make check-c / check-python   just the compiler half / just the model half
#   make check-inline             the inline budget is still on (see LTOFLAGS)
#   make check-snap               snapshot / restore over the model files
#   make check-json               JSON mode: the automaton, then real answers
#   make check-tools              tool calls: the template's replay, real calls
#   make check-serve              serve refuses audio and video parts, stops for a hangup
#   make check-det                the same request twice is the same bits, cold or warm
#   make check-probe              one slow token does not decide decode's pair
#   make check-args               every flag's number held to its range
#   make check-upload             tools/models-upload.sh against a stand-in zone
#   make check-win                the Windows .exe files built (run them: FULL=1)
#   make check-md-sanitize        the chat Markdown renderer under ASan/UBSan
#   make check-pnf-sanitize       the model-file validator under ASan/UBSan
#   make check-kquant             the CUDA K-quant encoder writes numpy's bytes
#   make check-mmbert-convert     mmBERT's f32 parity gate and its token heads, converted
#   make check-native             the rest, on the board
#   make remote HOST=pi           rsync + make + bench over ssh
#
# No dependencies beyond libc, libm and pthreads.

CC ?= gcc

# Where objects and binaries go: in the tree for a native build, under
# build/<target>/ for a cross build, so the two never share a .o.
B ?=

# The operating system is the compiler's target, not the build host's, so a
# Windows .exe can be built from Linux. core/os_posix.c or core/os_win.c.
TRIPLE := $(shell $(CC) -dumpmachine 2>/dev/null)
ifneq ($(findstring mingw,$(TRIPLE))$(findstring windows,$(TRIPLE)),)
  OS  := win
  EXE := .exe
else
  OS  := posix
  EXE :=
endif
.DEFAULT_GOAL := $(B)pinfer$(EXE)

ARCH ?= llama spark lfm2 qwen35 gemma4 cohere modernbert ling3

# Backend detection: aarch64 with the dot-product extension gets neon-dp,
# aarch64 without gets neon, x86-64 whose native target has AVX2 and FMA gets
# avx2, everything else gets ref. The question is asked of the compiler first,
# because what matters is what it will emit; but a compiler older than the
# core says nothing (gcc 13 on a DGX Spark: `cc1: error: unknown value
# 'cortex-x925' for '-mcpu'`, and plain `make` built backend/neon on a chip
# with SDOT), so when it says nothing Linux's /proc/cpuinfo `asimddp` flag
# answers instead. The neon-dp build itself does not need -mcpu=native: it
# asks for -mcpu=cortex-a76 or -march=armv8.2-a+dotprod below.
UNAME_M := $(shell uname -m)
ifeq ($(OS),win)
  # Cross-built, so nothing native to ask. Every Windows 11 arm64 machine has
  # SDOT and fp16 (Snapdragon 850 and later; the ARMv8.0 835 only ever ran
  # Windows 10), and every x86-64 worth running this on has AVX2: the
  # Celeron N95-N150 class does.
  ifneq ($(filter aarch64%,$(TRIPLE)),)
    BACKEND ?= neon-dp
  else
    BACKEND ?= avx2
  endif
else ifneq ($(filter aarch64 arm64,$(UNAME_M)),)
  DOTPROD := $(shell $(CC) -mcpu=native -dM -E - </dev/null 2>/dev/null | grep -c __ARM_FEATURE_DOTPROD)
  ifneq ($(DOTPROD),1)
    DOTPROD := $(shell grep -m1 -cw asimddp /proc/cpuinfo 2>/dev/null)
  endif
  ifeq ($(DOTPROD),1)
    BACKEND ?= neon-dp
  else ifeq ($(shell uname -s),Darwin)
    BACKEND ?= neon-dp
  else
    BACKEND ?= neon
  endif
else ifneq ($(filter x86_64 amd64,$(UNAME_M)),)
  AVX2 := $(shell $(CC) -march=native -dM -E - </dev/null 2>/dev/null \
                  | grep -cE '^#define (__AVX2__|__FMA__) ')
  ifeq ($(AVX2),2)
    BACKEND ?= avx2
  else
    BACKEND ?= ref
  endif
else
  BACKEND ?= ref
endif

# Per-backend code generation flags. -mcpu=cortex-a76 implies the right
# -march; fall back to the feature list if the compiler is too old to know
# the core by name.
ifeq ($(BACKEND),neon-dp)
  A76 := $(shell $(CC) -mcpu=cortex-a76 -E -x c /dev/null >/dev/null 2>&1 && echo 1)
  ifeq ($(A76),1)
    BFLAGS := -mcpu=cortex-a76
  else
    BFLAGS := -march=armv8.2-a+fp16+dotprod
  endif
  # A multiply-add fuses where the source writes one (vfmaq, fmaf) and
  # nowhere else. Left to the compiler, gcc 13 and 14, clang 18 and 23 and
  # Apple clang 21 fused different ones and wrote three sets of logits from
  # one tree. With the flag off they compute the same operations: the four
  # on Linux and Windows write one set at every thread count tried, and a
  # Mac differs only where its C library does. On a Pi 5 neither prefill,
  # decode nor nll moves (backend/neon-dp/CLIMB.md, 2026-10-27). The other
  # backends have not been measured under it.
  CONTRACT := off
else ifeq ($(BACKEND),neon)
  # -march=armv8-a is all these kernels need: the fp16 conversion intrinsics
  # are part of the base aarch64 ACLE, and there is nothing else to ask for.
  # Pin the ISA rather than use -mcpu, so that a `neon` build is the same
  # instructions everywhere, including on a Pi 5 borrowed to check ARMv8.0
  # code. Scheduling is a separate question, and the build happens on the
  # board: -mtune=native is worth 5% of prefill on a Pi 400 (51.2 -> 54.0
  # tok/s) and matches an explicit -mcpu=cortex-a72 without touching the ISA.
  MTUNE := $(shell $(CC) -march=armv8-a -mtune=native -E -x c /dev/null >/dev/null 2>&1 && echo 1)
  ifeq ($(MTUNE),1)
    BFLAGS := -march=armv8-a -mtune=native
  else
    BFLAGS := -march=armv8-a
  endif
  # An A53 (Pi 3, Zero 2 W) builds without the sliced prefill path, which
  # gains nothing there and costs its gcc 14 build 2% of prefill by being
  # present (backend/neon/kernels.c, PN_KSLICE). Asked of /proc/cpuinfo
  # because gcc 14 resolves -mtune=native to nothing on this core.
  ifeq ($(shell grep -m1 -c 'CPU part.*0xd03' /proc/cpuinfo 2>/dev/null),1)
    BFLAGS += -DPN_NO_KSLICE
  endif
else ifeq ($(BACKEND),avx2)
  # The ISA the file asks for and nothing else: AVX2 + FMA for the int8 dot
  # and the fp32 paths, F16C for the KV cache. Pinned rather than -march=native
  # so an `avx2` build is the same instructions on every x86-64 machine that
  # can run it; -mtune=native is scheduling only, and measured worth nothing
  # here (backend/avx2/CLIMB.md H7).
  BFLAGS := -mavx2 -mfma -mf16c
else
  BFLAGS :=
endif

# POSIX extras. glibc hides strdup, madvise and MADV_WILLNEED behind
# _DEFAULT_SOURCE; macOS hides its equivalents behind _DARWIN_C_SOURCE. A file
# that wants more than that says so itself, which is why this is not
# _GNU_SOURCE: defining it here as well would clash with the ones that do.
ifeq ($(OS),win)
  # Windows 10 for PrefetchVirtualMemory; mingw keeps localtime_r behind
  # _POSIX_C_SOURCE as glibc does.
  PLATFLAGS := -D_WIN32_WINNT=0x0A00 -D_POSIX_C_SOURCE=200809L
else ifeq ($(shell uname -s),Darwin)
  PLATFLAGS := -D_DARWIN_C_SOURCE
else
  PLATFLAGS := -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L
endif

OPT     ?= -O3

# Link-time optimization. The backend seam is a link-time one, and the core
# crosses it once per weight row, once per attention position and once per
# matmul; without LTO every one of those is an opaque call the compiler can
# neither inline nor specialize on a constant `G` or `type`. Worth 6% of
# prefill on a Pi 5 (126.0 -> 134.0 tok/s), and the logits do not move.
# LTO=0 turns it off, for a compiler that chokes on it.
LTO     ?= 1
ifeq ($(LTO),1)
  LTOFLAGS := $(shell $(CC) -flto=auto -E -x c /dev/null >/dev/null 2>&1 \
                      && echo -flto=auto || echo -flto)
  # And an inline budget to go with it. What this flag does is written down
  # here rather than guessed at, because it was guessed at twice and both
  # guesses were wrong. On gcc 12.4 and 14.2 `-finline-limit=3000` moves
  # exactly two parameters: max-inline-insns-auto 30 -> 1500, which is the
  # budget for inlining a function that is *not* declared `inline` - nearly
  # every helper in this tree - and max-inline-insns-single 200 -> 1500, which
  # changes nothing once the first is raised. On both compilers
  # `--param=max-inline-insns-auto=1500` alone builds a **byte-identical**
  # ./pinfer, so that one parameter is the whole of the flag.
  #
  # It is worth **+0.45% of score** on MiniCPM5-1B and +0.16% on Spark-X2.5-4B
  # on a Pi 5 - prefill +0.9% (t = -3.3 over 28 paired rounds in three
  # windows), decode not resolved from zero - not the 2.8% an earlier
  # section of backend/neon-dp/CLIMB.md recorded on a different board, a
  # different compiler and an older tree. c2 in that file blames the two
  # per-position attention kernels; that stopped being the reason when
  # attention was rewritten run-at-a-time, and those kernels are now inlined
  # at the default budget too. **`nm -S` cannot see this flag at all** and
  # neither can .text, which is not monotone in the budget. `make
  # check-inline` below is what sees it.
  LTOFLAGS += $(shell $(CC) -Werror -finline-limit=3000 -E -x c /dev/null \
                      >/dev/null 2>&1 && echo -finline-limit=3000 \
                   || { $(CC) -Werror --param=max-inline-insns-auto=1500 \
                        -E -x c /dev/null >/dev/null 2>&1 \
                        && echo --param=max-inline-insns-auto=1500 ; })
endif

# Every backend but neon-dp (above) leaves fusing a * b + c to the compiler.
CONTRACT ?= fast
CFLAGS  ?= $(OPT) $(LTOFLAGS) $(BFLAGS) -std=gnu11 -ffp-contract=$(CONTRACT) \
           -Wall -Wextra -Wno-unused-result
LDFLAGS ?= -lm -lpthread
ifeq ($(OS),win)
  # Static, so the .exe needs no winpthread DLL beside it: one file to copy.
  LDFLAGS += -lws2_32 -static
endif

ARCH_DEFS := $(foreach a,$(ARCH),-DPN_ARCH_$(shell echo $(a) | tr a-z A-Z))
INC := -Icore -Ibackend

CORE_SRC := $(filter-out core/os_%.c,$(wildcard core/*.c)) core/os_$(OS).c
# an arch may add files of its own beside it: arch/qwen35_vision.c. North's
# image tower is Qwen3.5's, so cohere takes that file too, once.
ARCH_SRC := $(foreach a,$(ARCH),arch/$(a).c $(wildcard arch/$(a)_*.c)) \
            $(if $(filter qwen35,$(ARCH)),,$(if $(filter cohere,$(ARCH)),arch/qwen35_vision.c))
BACK_SRC := $(wildcard backend/$(BACKEND)/*.c)
# udecode, the JPEG and PNG reader core/image.c calls (vendor/udecode)
VENDOR_SRC := vendor/udecode/udecode.c
SRC := $(CORE_SRC) $(ARCH_SRC) $(BACK_SRC) $(VENDOR_SRC)
OBJ := $(SRC:%.c=$(B)%.o)

# avx2's int8 gemm once more for each VPDPBUSD encoding the compiler can
# emit, beside the plain object BFLAGS builds, and once more for AMX's tiles
# on top of the EVEX one: backend/avx2/kernels.c picks one at run time from
# what the CPU says it has, so the one binary still runs on every AVX2
# machine. A compiler too old for a flag (gcc < 11 and clang < 12 for
# -mavxvnni, gcc < 11 for -mamx-int8) leaves that path out of the binary
# rather than failing.
ifeq ($(BACKEND),avx2)
  DOT_avxvnni    := -mavxvnni
  DOT_avx512vnni := -mavx512vnni -mavx512vl
  DOT_amx        := -mamx-tile -mamx-int8 -mavx512f -mavx512vnni -mavx512vl
  DOTS := $(foreach d,avxvnni avx512vnni amx,$(shell $(CC) -Werror $(DOT_$(d)) -E -x c \
            /dev/null >/dev/null 2>&1 && echo $(d)))
  DOT_OBJ := $(DOTS:%=$(B)backend/avx2/gemm_i8-%.o)
  OBJ += $(DOT_OBJ)
$(B)backend/avx2/kernels.o: DEFS += $(foreach d,$(DOTS),-DPN_DOT_$(shell echo $(d) | tr a-z A-Z))
$(DOT_OBJ): $(B)backend/avx2/gemm_i8-%.o: backend/avx2/gemm_i8.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DOT_$*) $(DEFS) $(INC) -MMD -MP -c $< -o $@
endif

# On Windows, a manifest that makes the process's code page UTF-8, so argv
# and file names arrive the way every other file in core/ expects them.
ifeq ($(OS),win)
  WINDRES ?= $(subst clang,windres,$(CC))
  OBJ += $(B)core/win.res.o
$(B)core/win.res.o: core/win.rc core/win.manifest
	@mkdir -p $(dir $@)
	cd core && $(WINDRES) win.rc -o $(abspath $@)
endif

$(B)pinfer$(EXE): $(OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

DEFS := $(PLATFLAGS) $(ARCH_DEFS) -DPN_BACKEND=\"$(BACKEND)\" \
        -DPN_BFLAGS='"$(BFLAGS)"'

$(B)%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -MMD -MP -c $< -o $@

# The image resize's weights are doubles that numpy has to reproduce bit for
# bit, and a fused multiply-add rounds once where numpy rounds twice
# (core/resize.c). Last on the line, so it wins over the build's -ffp-contract.
$(B)core/resize.o: CFLAGS += -ffp-contract=off

# d1-2B's readouts (core/decide_set.c) are Python's arithmetic, which rounds
# every product: a fused multiply-add would move by a bit the grid values and
# box edges an answer prints, and tests/decidecheck.c holds the 66 answers of
# tests/decide/readouts-d1-2b.jsonl to api.py's byte for byte (a read's found
# to 1e-12 of torch's log_softmax).
$(B)core/decide_set.o: CFLAGS += -ffp-contract=off

# udecode reads bytes a client sent, so its object is built hardened, as its
# upstream asks: stack canaries, stack-clash probes, glibc's checked memcpy
# and friends, and on aarch64 return-address signing and branch targets.
# Each flag is the compiler's to refuse: mingw's clang has no stack-clash
# probes (Windows' own __chkstk does that job) and only aarch64 has branch
# protection. Outside LTO, so that the flags its code is compiled with are
# the ones it runs with; nothing calls into it more than once a picture.
# The engine's own flags are untouched.
UDECODE_HARDEN := $(foreach f,-fstack-protector-strong -fstack-clash-protection \
                    -mbranch-protection=standard,$(shell $(CC) -Werror $(f) -c -x c \
                    /dev/null -o /dev/null >/dev/null 2>&1 && echo $(f)))
$(B)vendor/udecode/udecode.o: CFLAGS += -fno-lto $(UDECODE_HARDEN) \
                                        -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2
# Sides up to 65535, udecode's most (its 64-bit size checks hold to there),
# not its default 16384: a phone's scrolling screenshot runs 1170 x 20000 and
# more. What bounds memory and time is core/image.c's pixel and file caps,
# not the length of a side. core/image.c names the limit in its refusals.
UDECODE_DEFS := -DUDECODE_MAX_DIMENSION=65535u
$(B)vendor/udecode/udecode.o $(B)core/image.o: CFLAGS += $(UDECODE_DEFS)

# Windows from Linux or WSL with llvm-mingw (github.com/mstorsjo/llvm-mingw):
# one clang for both targets, GNU inline asm and all. WSL runs the result.
# The compilers are found on PATH, or in a release tarball unpacked under
# ~/opt; LLVM_MINGW names some other bin/.
LLVM_MINGW   ?= $(lastword $(wildcard $(HOME)/opt/llvm-mingw-*/bin))
WIN_X64_CC   ?= $(if $(LLVM_MINGW),$(LLVM_MINGW)/)x86_64-w64-mingw32-clang
WIN_ARM64_CC ?= $(if $(LLVM_MINGW),$(LLVM_MINGW)/)aarch64-w64-mingw32-clang
win_x64:
	$(MAKE) CC=$(WIN_X64_CC) B=build/win_x64/ build/win_x64/pinfer.exe
win_arm64:
	$(MAKE) CC=$(WIN_ARM64_CC) B=build/win_arm64/ build/win_arm64/pinfer.exe
# The compiler half and the model-file checks, as .exe files run through WSL's
# interop; the checks that drive a server from Python want a native ./pinfer
# and stay on the host. The tests build in parallel and run one at a time:
# .exe files reading models in parallel off WSL's file share have been told
# for a moment that one is not there.
# One model per path is enough to say the .exe runs it; the native checks
# already take every model through the same code.
WIN_MODELS := SNAP_MODELS=qwen3.5-0.8b.pnf JSON_MODELS="smollm2-360m.pnf qwen3.5-0.8b.pnf" \
              TOOL_MODELS=qwen3.5-0.8b.pnf
WIN_TESTS := $(addprefix build/win_x64/tests/,fp16check.exe mathcheck.exe kcheck.exe mdcheck.exe utf8check.exe otslcheck.exe ocrcheck.exe \
               samplecheck.exe snapcheck.exe headcheck.exe jsoncheck.exe toolcheck.exe decidecheck.exe)
win_x64_check:
	$(MAKE) CC=$(WIN_X64_CC) B=build/win_x64/ build/win_x64/pinfer.exe $(WIN_TESTS)
	$(MAKE) -j1 CC=$(WIN_X64_CC) B=build/win_x64/ $(WIN_MODELS) \
	        check-c check-snap check-head check-json check-toolcheck

# The Windows half of `check`, wherever it can run: skipped without llvm-mingw
# (a Pi, a Mac), and otherwise both .exe files built, so a Windows build that
# breaks fails `check`. With FULL=1 the x64 one also runs its checks where the
# host can start it, which is WSL.
check-win:
	@if ! command -v $(WIN_X64_CC) >/dev/null 2>&1; then \
	  echo "check-win: no llvm-mingw ($(WIN_X64_CC)) - skipping the Windows build"; exit 0; fi; \
	$(MAKE) win_arm64 >/dev/null; \
	if [ "$(FULL)" = 1 ] && ls /proc/sys/fs/binfmt_misc/WSLInterop* >/dev/null 2>&1; then $(MAKE) win_x64_check; \
	else $(MAKE) win_x64 >/dev/null && echo "check-win: built both .exe files$(if $(FULL),; this host cannot run one, (run them: make check-win FULL=1))"; fi
.PHONY: win_x64 win_arm64 win_x64_check check-win sign

# Both .exe files signed, for anything that leaves this machine. The identity
# is the signer's and not the tree's, so the signing is done by their own
# batch file, which takes one path: SIGN_BAT, %USERPROFILE%\sign.bat unless
# named, run through WSL's interop. cmd.exe starts from a Windows directory so
# it does not refuse a UNC working directory. signtool's log shows on failure.
SIGN_BAT ?= %USERPROFILE%\sign.bat
sign: win_x64 win_arm64
	@command -v cmd.exe >/dev/null || { echo "sign: needs WSL, to run $(SIGN_BAT)"; exit 1; }
	@for f in $(abspath build/win_x64/pinfer.exe build/win_arm64/pinfer.exe); do \
	  log=$$(cd /mnt/c && cmd.exe /c "$(SIGN_BAT) $$(wslpath -w $$f)" 2>&1) || \
	    { printf "%s\n" "$$log"; echo "sign: $$f was not signed"; exit 1; }; \
	  echo "sign: $$f"; done

# The web pages, the chat and the OCR workspace, embedded so `pinfer serve`
# answers GET / with one and a board needs nothing but the binary: each with
# common.css and common.js put in place of the lines that link them
# (examples/web/inline.awk), one file as served. A byte array from od, which
# every POSIX host has; xxd and C23's #embed are not something to count on.
WEB_SRC = $(addprefix examples/web/,chat.html ocr.html common.css common.js inline.awk)
core/webpage.h: $(WEB_SRC)
	( echo '/* generated from examples/web/ by the Makefile */'; \
	  for p in chat ocr; do \
	    echo "static const unsigned char pn_web_$$p[] = {"; \
	    awk -v dir=examples/web -f examples/web/inline.awk examples/web/$$p.html | \
	      od -An -v -tx1 | sed 's/ *\([0-9a-f][0-9a-f]\)/0x\1,/g'; \
	    echo '0 };'; \
	  done ) > $@
$(B)core/serve.o: core/webpage.h

# ---------------------------------------------------------------- tests ----

# kcheck exercises the backend and the ops above it, and reads a .pnf through
# its descriptors rather than through pn_model_load, so it links neither the
# tokenizer nor an architecture and can be run before either exists. Nor
# core/model.c: tests/kmodel.c stands in for the sizes core/head.c asks it for.
KCHECK_OBJ := $(addprefix $(B),core/util.o core/os_$(OS).o core/pool.o core/forward.o \
                core/head.o core/adapters.o tests/kmodel.o $(BACK_SRC:.c=.o)) $(DOT_OBJ)

$(B)tests/fp16check$(EXE): tests/fp16check.c core/pnf.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/fp16check.c -lm

# core/libm.h against the digests a Linux build computed: run wherever
# `check` runs, and in the .exe, it is what says every platform's bits agree.
$(B)tests/mathcheck$(EXE): tests/mathcheck.c core/libm.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/mathcheck.c $(LDFLAGS)

$(B)tests/pnfcheck$(EXE): tests/pnfcheck.c core/pnf.c core/pnf.h core/tokdata.h core/utf8.c core/utf8.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/pnfcheck.c core/pnf.c core/utf8.c

# tests/kref.o is backend/ref under other names, built with this backend's
# flags, so that kcheck can hold the int8 gemm to it bit for bit.
$(B)tests/kcheck$(EXE): tests/kcheck.c $(B)tests/kref.o $(KCHECK_OBJ)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/kcheck.c $(B)tests/kref.o $(KCHECK_OBJ) $(LDFLAGS)

# The chat's Markdown renderer on its own: no engine, no model.
$(B)tests/mdcheck$(EXE): tests/mdcheck.c core/mdterm.c core/mdterm.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC) -o $@ tests/mdcheck.c core/mdterm.c

# The UTF-8 pass every answer and every JSON string goes through, on its own,
# against Python's bytes.decode("utf-8", "replace").
$(B)tests/utf8check$(EXE): tests/utf8check.c core/utf8.c core/utf8.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC) -o $@ tests/utf8check.c core/utf8.c

# The OTSL table rewriter on its own, against otsl2html.py's answers on
# Xiaomi-OCR-0's tables (tests/otsl/cases.txt).
$(B)tests/otslcheck$(EXE): tests/otslcheck.c core/otsl.c core/otsl.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC) -o $@ tests/otslcheck.c core/otsl.c

# An OCR file's tasks on their own: the ocr.tasks parser against malformed,
# truncated and mutated lists and a newer pinfer's tasks, each slot filled as
# Xiaomi-OCR-0's demo fills it, each task's cap, the task a request to serve
# asks for, and which requests enlarge a small page, toward 2048 px by 4x at
# the most, with the grid that gives (core/resize.c, built as core/resize.o
# is, without fused multiply-adds). The engine calls are stubbed, so it links
# four files.
OCR_SRC := tests/ocrcheck.c core/ocr.c core/json.c core/chat_tools.c core/resize.c
$(B)tests/ocrcheck$(EXE): $(OCR_SRC) core/ocr.h core/json.h core/chat_tools.h core/pinfer.h core/vision.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -ffp-contract=off $(DEFS) $(INC) -o $@ $(OCR_SRC) -lm

# The sampler with no model: the repetition penalty on its own, then the
# distribution of every case in tests/sample/golden.txt against
# transformers' (tests/sampleref.py wrote it). The backend comes along for
# the softmax pn_sample calls.
$(B)tests/samplecheck$(EXE): tests/samplecheck.c $(B)core/sampler.o $(KCHECK_OBJ)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/samplecheck.c $(B)core/sampler.o $(KCHECK_OBJ) $(LDFLAGS)

# The same checks under strict C11 with ASan and UBSan: the renderer and the
# UTF-8 pass read untrusted model output into fixed buffers, which is where
# an off-by-one would live. Not in `check`, since not every board's gcc
# ships the runtimes.
check-md-sanitize:
	$(CC) -std=c11 -O1 -g -Wall -Wextra -Wpedantic -Werror \
	      -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
	      $(INC) -o tests/mdcheck-san tests/mdcheck.c core/mdterm.c
	./tests/mdcheck-san
	$(CC) -std=c11 -O1 -g -Wall -Wextra -Wpedantic -Werror \
	      -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
	      $(INC) -o tests/utf8check-san tests/utf8check.c core/utf8.c
	./tests/utf8check-san
	$(CC) -std=c11 -O1 -g -Wall -Wextra -Wpedantic -Werror \
	      -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
	      $(INC) -o tests/otslcheck-san tests/otslcheck.c core/otsl.c
	./tests/otslcheck-san
	$(CC) -std=c11 -O1 -g -Wall -Wextra -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L \
	      -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
	      $(INC) -o tests/ocrcheck-san $(OCR_SRC) -lm
	./tests/ocrcheck-san

$(B)tests/membw$(EXE): tests/membw.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/membw.c $(LDFLAGS)

# Two probes that read a real model file with no arithmetic: streambw sweeps
# the per-core run length, rowbw asks whether a q4_1 row's three interleaved
# streams cost anything against reading the same bytes front to back.
tests/streambw: tests/streambw.c
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/streambw.c $(LDFLAGS)

tests/rowbw: tests/rowbw.c
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/rowbw.c $(LDFLAGS)

# rowhole is rowbw with every quantity the hole could track on its own knob:
# the row stride, the three stream offsets, how many streams are in flight.
tests/rowhole: tests/rowhole.c tests/pmu.h
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/rowhole.c $(LDFLAGS)

tests/resident: tests/resident.c
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/resident.c $(LDFLAGS)

# gemvbench's call under the core's own event counters (perf_event_open):
# cache, TLB and bus refills per byte or per MAC. Linux only.
tests/pmu: tests/pmu.c tests/pmu.h $(KCHECK_OBJ)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/pmu.c $(KCHECK_OBJ) $(LDFLAGS)

# One decode step's matmuls and nothing else, over a real file.
tests/gemvbench: tests/gemvbench.c $(KCHECK_OBJ)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/gemvbench.c $(KCHECK_OBJ) $(LDFLAGS)

# One decode token's attention over a realistic cache, two paths alternating
# in one process: the instrument the attention kernels are climbed on.
tests/attnbench: tests/attnbench.c $(KCHECK_OBJ)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/attnbench.c $(KCHECK_OBJ) $(LDFLAGS)

# What one pool barrier costs on this board, at this thread count.
$(B)tests/poolbench$(EXE): tests/poolbench.c $(KCHECK_OBJ)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/poolbench.c $(KCHECK_OBJ) $(LDFLAGS)

# One image tower layer's attention (core/forward.c's encoder block) on random
# K and V: the instrument the encoder's attention kernels are climbed on, on
# any backend, Windows included.
$(B)tests/encattn$(EXE): tests/encattn.c $(KCHECK_OBJ)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/encattn.c $(KCHECK_OBJ) $(LDFLAGS)

# What a q4_k decode dot costs against q4_1, on synthesised blocks: no file
# format work needed to price the kernel.
tests/q4kbench: tests/q4kbench.c $(KCHECK_OBJ)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/q4kbench.c $(KCHECK_OBJ) $(LDFLAGS)

# What one core issues per cycle: SDOT, FMLA, the loads, and the panel's own
# inner block, all in inline asm so the compiler cannot change the question.
tests/isabench: tests/isabench.c
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/isabench.c $(LDFLAGS)

# snapcheck and chunkbench are the other kind of test: they want real models
# and the whole engine, everything but the command line's own main().
ENGINE_OBJ := $(filter-out $(B)core/cli.o,$(OBJ))

$(B)tests/snapcheck$(EXE): tests/snapcheck.c $(ENGINE_OBJ)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/snapcheck.c $(ENGINE_OBJ) $(LDFLAGS)

$(B)tests/headcheck$(EXE): tests/headcheck.c $(ENGINE_OBJ)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/headcheck.c $(ENGINE_OBJ) $(LDFLAGS)

# The verify-chunk bench: a whole forward of T tokens at a decode position.
tests/chunkbench: tests/chunkbench.c $(ENGINE_OBJ)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/chunkbench.c $(ENGINE_OBJ) $(LDFLAGS)

# The workload bench: tests/draftwork/*.txt through pn_gen, drafting on or off.
tests/draftbench: tests/draftbench.c $(ENGINE_OBJ)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/draftbench.c $(ENGINE_OBJ) $(LDFLAGS)

# One image through a file's vision tower: the grid, the time per stage, and
# every intermediate for tests/visionenc.py.
$(B)tests/visenc$(EXE): tests/visenc.c $(ENGINE_OBJ)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/visenc.c $(ENGINE_OBJ) $(LDFLAGS)

# One picture through the engine's reader and resize, for tests/imagecheck.py.
$(B)tests/imagecheck$(EXE): tests/imagecheck.c $(ENGINE_OBJ)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/imagecheck.c $(ENGINE_OBJ) $(LDFLAGS)

# core/decide.c and core/decide_set.c with no model: the request parser over
# malformed and mutated bodies under every recipe, the readouts and each
# reference's confidence on its own worked examples, recipe 3's calibration
# parser over malformed tables, every prompt in tests/decide/golden.jsonl
# (d1-3B's prompt.py), golden-k2type.jsonl (K2-Type's encode.py) and
# golden-d1-2b.jsonl (d1-2B's prompt.py) rebuilt byte for byte, and d1-2B's
# answers in readouts-d1-2b.jsonl (its api.py) the same, all written by
# tests/decideprompt.py. Stubs stand in for the tokenizer and the forward
# pass, so it links four files; contraction is off, as decide_set.o's is in
# the engine.
DECIDE_SRC := tests/decidecheck.c core/decide.c core/decide_set.c core/json.c core/chat_tools.c
DECIDE_GOLDEN := tests/decide/golden.jsonl tests/decide/golden-k2type.jsonl tests/decide/golden-d1-2b.jsonl \
                 tests/decide/readouts-d1-2b.jsonl
$(B)tests/decidecheck$(EXE): $(DECIDE_SRC) core/decide.h core/decide_int.h core/json.h core/chat_tools.h core/pinfer.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -ffp-contract=off -o $@ $(DECIDE_SRC) -lm

# The same under ASan and UBSan: the parser reads request bodies off the
# network, and the calibration a file carries. Not in `check`, for the
# reason check-md-sanitize is not.
check-decide-sanitize:
	$(CC) -std=c11 -O1 -g -Wall -Wextra -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L \
	      -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
	      -ffp-contract=off $(INC) -o tests/decidecheck-san $(DECIDE_SRC) -lm
	./tests/decidecheck-san $(DECIDE_GOLDEN)

$(B)tests/jsoncheck$(EXE): tests/jsoncheck.c $(ENGINE_OBJ)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/jsoncheck.c $(ENGINE_OBJ) $(LDFLAGS)

# Two tiers. `check` is the gate for every commit: the compiler half, one
# small model per family through each feature, each distinct tokenizer and
# template against its checkpoint, and the Windows build. `check-full` adds
# what costs minutes: every chat file generating to the end of a turn (two 9Bs
# and E4B among them), Gemma 4 E2B through snapshots, JSON and tools, both
# image paths against their references, and the .exe files run through WSL.
# Run it before a release, and once for a change to the converter, a chat
# template, vision or Windows code; CLAUDE.md says when.
FULL ?=
#
# After the compiler half, the checks go in two streams where the host has
# cpus the engine leaves idle - it runs a thread per core, so these are SMT
# siblings: the desktop's 16 cores are 32 cpus. The checks that drive the
# engine on every core take turns in one; the rest, mostly a Python process
# comparing tokenizers and templates on one core, go in the other, niced so
# that they fill the gaps rather than hold an engine worker up at a barrier.
# The second stream's output follows the first's. Elsewhere they run in
# turn. Every binary they share is built first, so the streams build nothing
# both want. On the desktop the two streams took `make check` from 248 to
# 171 s (2026-10-19, started at load 2.8); smoke in the niced stream instead
# made it 224 s, two engines at once costing more than the overlap gave.
# check-probe times tokens of a few milliseconds, so it runs after both
# streams, with nothing of the check's own beside it.
CHECK_ENGINE := check-snap check-head check-json check-tools check-det check-smoke check-kind check-decide $(if $(FULL),check-win)
CHECK_REST   := check-adapters check-python check-image check-ocr check-ocr-compare check-upload check-serve check-mmbert $(if $(FULL),,check-win)
CHECK_BINS   := pinfer $(addprefix $(B)tests/,snapcheck$(EXE) headcheck$(EXE) jsoncheck$(EXE) toolcheck$(EXE) imagecheck$(EXE))
SPARE_CPUS    = $(shell n=`getconf _NPROCESSORS_ONLN 2>/dev/null`; \
                  c=`cat /sys/devices/system/cpu/cpu*/topology/thread_siblings_list 2>/dev/null | sort -u | wc -l`; \
                  [ "$$c" -gt 0 ] 2>/dev/null && echo $$((n - c)) || echo 0)

check: check-version check-c check-args $(CHECK_BINS)
	@if [ "$(SPARE_CPUS)" -gt 0 ]; then \
	  log=`mktemp`; \
	  nice -n 10 $(MAKE) --no-print-directory $(CHECK_REST) > $$log 2>&1 & rest=$$!; \
	  $(MAKE) --no-print-directory $(CHECK_ENGINE); e=$$?; \
	  wait $$rest; r=$$?; \
	  echo "== and beside them: $(CHECK_REST)"; cat $$log; rm -f $$log; \
	else $(MAKE) --no-print-directory $(CHECK_ENGINE) $(CHECK_REST); e=$$?; r=0; fi; \
	$(MAKE) --no-print-directory check-probe; p=$$?; \
	[ $$e = 0 ] && [ $$r = 0 ] && [ $$p = 0 ]

check-full:
	$(MAKE) check FULL=1
	$(MAKE) check-vision check-vision-enc check-mmbert-convert

# The half that needs nothing but a compiler, and so runs anywhere: the fp16
# converter, every kernel against ref, the chat's Markdown renderer and the
# repetition penalty. None reads a model. On avx2, also that the binary keeps
# its VNNI code behind the CPUID check (tests/isacheck.sh), read with the
# toolchain's own objdump.
OBJDUMP ?= $(if $(filter win,$(OS)),$(subst clang,objdump,$(CC)),objdump)
ISA_BIN := $(if $(filter avx2,$(BACKEND)),$(B)pinfer$(EXE) $(B)tests/kcheck$(EXE))
check-c: check-inline $(B)tests/fp16check$(EXE) $(B)tests/mathcheck$(EXE) $(B)tests/pnfcheck$(EXE) $(B)tests/kcheck$(EXE) $(B)tests/mdcheck$(EXE) $(B)tests/utf8check$(EXE) $(B)tests/otslcheck$(EXE) $(B)tests/ocrcheck$(EXE) $(B)tests/samplecheck$(EXE) $(B)tests/decidecheck$(EXE) $(ISA_BIN)
	./$(B)tests/fp16check$(EXE)
	./$(B)tests/mathcheck$(EXE)
	./$(B)tests/pnfcheck$(EXE)
	./$(B)tests/kcheck$(EXE)
	./$(B)tests/mdcheck$(EXE)
	./$(B)tests/utf8check$(EXE)
	./$(B)tests/otslcheck$(EXE)
	./$(B)tests/ocrcheck$(EXE)
	./$(B)tests/samplecheck$(EXE) tests/sample/golden.txt
	./$(B)tests/decidecheck$(EXE) $(DECIDE_GOLDEN)
	@for b in $(ISA_BIN); do sh tests/isacheck.sh $$b $(OBJDUMP) || exit 1; done

# The parser over the same malformed corpus with bounds and undefined-
# behavior instrumentation.  Kept separate because small-board toolchains do
# not all ship the sanitizer runtimes.
check-pnf-sanitize:
	$(CC) -std=c11 -O1 -g -Wall -Wextra -Wpedantic -Werror \
	      -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
	      $(INC) -o tests/pnfcheck-san tests/pnfcheck.c core/pnf.c core/utf8.c
	ASAN_OPTIONS=detect_leaks=0 ./tests/pnfcheck-san

# Is the inline budget still on? The old check for this was
#
#     nm -S ./pinfer | grep pn_k_attn_scores    # absent = inlined = good
#
# and it stopped working: those kernels are inlined at the default budget too
# now, so a build passes that test and is still down. .text is no better - it
# is not monotone in the budget (355.5 KB at auto=30, 363.3 KB at 300, 356.7
# KB at 1500), so no size bound separates the two either.
#
# What can be checked is the parameter, because the parameter is the whole of
# what the flag does (see LTOFLAGS above). The realistic failure is silent:
# the probe up there rejects -finline-limit on some future compiler, LTOFLAGS
# quietly loses it, everything still builds, and the tree is slower with
# nothing to say so. A compiler that will not report its parameters at all
# says so and the check passes rather than blocking a port.
INLINE_AUTO_MIN ?= 1000

# The engine's number and the converter's are one release (docs/RELEASING.md).
check-version:
	@e=`sed -n 's/^#define PINFER_VERSION "\(.*\)"/\1/p' core/version.h`; \
	t=`sed -n 's/^__version__ = "\([^"]*\)".*/\1/p' tools/pinfer_tools/__init__.py`; \
	if [ -n "$$e" ] && [ "$$e" = "$$t" ]; then echo "check-version: $$e"; \
	else echo "check-version: engine '$$e', converter '$$t'"; exit 1; fi

check-inline:
	@if [ "$(LTO)" != "1" ]; then \
	  echo "check-inline: LTO=0, so the inline budget is off on purpose - skipped"; \
	  exit 0; fi; \
	v=`$(CC) $(CFLAGS) -Q --help=params 2>/dev/null \
	    | awk '/max-inline-insns-auto=/ { print $$2; exit }'`; \
	case "$$v" in \
	  ''|*[!0-9]*) \
	    echo "check-inline: $(CC) does not report --param values - skipped" ;; \
	  *) if [ "$$v" -lt $(INLINE_AUTO_MIN) ]; then \
	       echo "check-inline: FAIL - max-inline-insns-auto=$$v, want >= $(INLINE_AUTO_MIN)"; \
	       echo "  This build has lost its inline budget: CFLAGS no longer"; \
	       echo "  carries -finline-limit=3000 or an equivalent --param."; \
	       echo "  That is 0.2-0.5% of score on a Pi 5 and nothing else in"; \
	       echo "  the tree will tell you - see backend/neon-dp/CLIMB.md,"; \
	       echo "  'What -finline-limit=3000 actually is'."; \
	       exit 1; \
	     else echo "check-inline: max-inline-insns-auto=$$v ok"; fi ;; \
	esac

# The half that needs Python, model files and their checkpoints: the
# tokenizer and the chat templates, each against the checkpoint it came
# from. Both are skipped with a line saying why when any is missing, so a
# board with nothing but gcc still gets a clean `make check`.
PYTHON  ?= $(firstword $(wildcard $(HOME)/.venv-pinfer/bin/python) $(shell command -v python3))
MODELS  ?= models
# Checkpoint directories to look in. More than one because they did not all
# arrive together; a name is taken from the first that has it.
HFDIRS  ?= $(HOME)/pinfer-models/dl $(HOME)/pi5cpm5/dl

# <model file>:<checkpoint directory name>:<template-check flags>. A family
# that reasons is checked with thinking off and on, in one process
# (--think=both), because importing transformers is 2 s of each run.
CHECK_MODELS := \
  minicpm5-1b.pnf:MiniCPM5-1B:--think=both \
  spark-x2.5-1.7b.pnf:Spark-X2.5-1.7B:--think=both \
  spark-x2.6-4b.pnf:Spark-X2.6-4B:--think=both \
  smollm2-360m.pnf:SmolLM2-360M-Instruct: \
  lfm2.5-350m.pnf:LFM2.5-350M: \
  qwen3.5-0.8b.pnf:Qwen3.5-0.8B:--think=both \
  granite-4.0-1b.pnf:granite-4.0-1b: \
  granite-4.2-3b.pnf:granite-4.2-3b:--think=both \
  minicpm5-2b.pnf:MiniCPM5-2B:--think=both \
  lfm2.5-2.6b.pnf:LFM2.5-2.6B: \
  llama-3.2-1b.pnf:Llama-3.2-1B-Instruct: \
  smollm3-3b.pnf:SmolLM3-3B:--think=both \
  qwen3.5-9b.pnf:Qwen3.5-9B:--think=both \
  qwen3.5-9b-mimo26.pnf:MiMo-V2.6-Distill-Qwen-9B:--think=both \
  k2-horizon-0.9b.pnf:K2-Horizon-0.9B: \
  k2-horizon-7b.pnf:K2-Horizon-7B: \
  gemma-4-e2b.pnf:gemma-4-E2B-it:--think=both \
  nemotron-3.5-bolt-e4b.pnf:NVIDIA-Nemotron-3.5-Bolt-E4B-BF16:--think=both \
  north-micro-vision.pnf:North-Micro-Vision-Instruct: \
  lfm3-1.7b.pnf:LFM3-1.7B:--think=both \
  aion-1.0-instruct-2.3b.pnf:Aion-1.0-Instruct-2.3B: \
  ling-3.0-tiny.pnf:Ling-3.0-tiny:--think=both \
  lfm2.5-8b-a1b.pnf:LFM2.5-8B-A1B:

# Larger sizes whose checkpoints ship the same tokenizer.json and chat
# template as a smaller one above, byte for byte, so `check` learns nothing
# new from them; FULL=1 takes them too. Qwen3.5-9B's template is not the
# 0.8B's, and MiMo's tokenizer is not, so both stay above. LFM3-VL-2B's
# Jinja is LFM3-1.7B's byte for byte, image cases and all, and so is its
# tokenizer.json but for the two audio tokens the 1.7B's adds (<|audio|>
# and <|audio_out|>, 125031-2), so it is here.
CHECK_MODELS_SAME := \
  llama-3.2-3b.pnf:Llama-3.2-3B-Instruct: \
  gemma-4-e4b.pnf:gemma-4-E4B-it:--think=both \
  lfm3-vl-2b.pnf:LFM3-VL-2B:--think=both

# The files `check` takes through smoke, one per family and the smallest of
# each; every file in CHECK_MODELS still has its tokenizer and template held
# to its checkpoint. FULL=1 smokes all of them.
SMOKE_MODELS := minicpm5-1b.pnf spark-x2.5-1.7b.pnf smollm2-360m.pnf lfm2.5-350m.pnf \
  qwen3.5-0.8b.pnf granite-4.0-1b.pnf llama-3.2-1b.pnf k2-horizon-0.9b.pnf gemma-4-e2b.pnf \
  north-micro-vision.pnf lfm3-1.7b.pnf aion-1.0-instruct-2.3b.pnf

# Files with no chat turn to template or stop: the embedders and the
# reranker. Their tokenizers are still checked, because two of the flavors
# arrived with them (Qwen2/Qwen3 with Qwen3-Embedding, Gemma's SentencePiece
# BPE with EmbeddingGemma 2) and no chat file here carries either.
# <model file>:<checkpoint directory name>
MMBERT_MODEL := mmbert-small.pnf
TOK_MODELS := \
  qwen3-embedding-0.6b.pnf:Qwen3-Embedding-0.6B \
  embeddinggemma-2.pnf:embeddinggemma-2 \
  $(MMBERT_MODEL):mmBERT-small

check-python: pinfer
	@set -e; py="$(PYTHON)"; \
	if [ -z "$$py" ] || [ ! -x "$$py" ]; then \
	  echo "check: no python3 - skipping tokcheck and template-check"; exit 0; fi; \
	if ! "$$py" -c 'import tokenizers, transformers' >/dev/null 2>&1; then \
	  echo "check: $$py has no tokenizers/transformers - skipping the Python checks"; \
	  echo "       (try: make check-python PYTHON=/path/to/venv/bin/python)"; exit 0; fi; \
	echo "== ropecheck"; \
	"$$py" tests/ropecheck.py $(foreach d,$(HFDIRS),$(wildcard $(d)/*/)) || exit 1; \
	ran=0; \
	for c in $(CHECK_MODELS) $(if $(FULL),$(CHECK_MODELS_SAME)); do \
	  m="$(MODELS)/$${c%%:*}"; rest="$${c#*:}"; name="$${rest%%:*}"; flags="$${rest#*:}"; \
	  [ -f "$$m" ] || continue; \
	  hf=""; for d in $(HFDIRS); do [ -d "$$d/$$name" ] && hf="$$d/$$name" && break; done; \
	  if [ -z "$$hf" ]; then echo "check: no checkpoint named $$name - skipping $$m"; continue; fi; \
	  ran=1; \
	  echo "== tokcheck $$m"; \
	  "$$py" tests/tokcheck.py "$$m" "$$hf/tokenizer.json"; \
	  echo "== template-check $$m"; \
	  "$$py" tools/pinfer-tools template-check "$$m" "$$hf" $$flags; \
	done; \
	for c in $(TOK_MODELS); do \
	  m="$(MODELS)/$${c%%:*}"; name="$${c#*:}"; \
	  [ -f "$$m" ] || continue; \
	  hf=""; for d in $(HFDIRS); do [ -d "$$d/$$name" ] && hf="$$d/$$name" && break; done; \
	  if [ -z "$$hf" ]; then echo "check: no checkpoint named $$name - skipping $$m"; continue; fi; \
	  ran=1; \
	  echo "== tokcheck $$m"; \
	  "$$py" tests/tokcheck.py "$$m" "$$hf/tokenizer.json"; \
	done; \
	m="$(MODELS)/$(MMBERT_MODEL)"; hf="$(firstword $(foreach d,$(HFDIRS),$(wildcard $(d)/mmBERT-small)))"; \
	if [ -n "$(FULL)" ] && [ -f "$$m" ] && [ -n "$$hf" ]; then \
	  echo "== mmbertcheck agree $$m"; "$$py" tests/mmbertcheck.py agree "$$m" "$$hf" --floor 0.97; fi; \
	[ $$ran = 1 ] || echo "check: no model in $(MODELS) has a checkpoint to compare against - skipping"

# The stop tokens: a file per family asked questions with short answers
# through tests/smoke.py, which needs each answer to end, and to end soon.
# Standard library only, so it needs no checkpoint either. FULL=1 smokes
# every chat file above.
SMOKE_ALL := $(foreach c,$(CHECK_MODELS) $(CHECK_MODELS_SAME),$(firstword $(subst :, ,$(c))))

check-smoke: pinfer
	@set -e; ran=0; \
	if ! command -v python3 >/dev/null 2>&1; then echo "check-smoke: no python3 - skipping"; exit 0; fi; \
	for f in $(if $(FULL),$(SMOKE_ALL),$(SMOKE_MODELS)); do \
	  [ -f "$(MODELS)/$$f" ] || continue; ran=1; \
	  echo "== smoke $(MODELS)/$$f"; python3 tests/smoke.py "$(MODELS)/$$f"; \
	done; \
	[ $$ran = 1 ] || echo "check: no chat model in $(MODELS) - skipping check-smoke"

# An OCR file's own question for a page, its tasks and its tables' flag,
# rendered and not run (no image is read), for each OCR file that is in
# $(MODELS); one that is not is skipped. Xiaomi-OCR-0: a page alone gets
# image.prompt, from the command line and from a --messages turn of images
# alone (pn_chat_content, which serve's turns go through too); a page with
# text keeps its text; both name the document task on stderr, which a task
# named and two pictures do not; --task sends the card's prompt for a table,
# the schema for the fields given (or the bare prompt for none) and the
# question with its suffix, and refuses a task the file lacks (listing the
# ones it has), text for a task that takes none, a question left out and a
# task with no picture; and --tables takes html or otsl only. LightOnOCR-3:
# its Document task, a page alone, and a turn of a picture and an empty text
# (what the web page sends for that task) all send the picture with nothing
# after it, Layout sends "grounding", and Document refuses text. OvisOCR3: a
# page alone and its Document task send document_markdown, and Layout and
# Boxes only the card's two JSON prompts; each is checked at both ends, and
# byte for byte against the card's prompts/ where a checkpoint in HFDIRS has
# them. The rewrite itself is otslcheck's, and filling a slot ocrcheck's.
OCR_MODEL     := xiaomi-ocr-0.pnf
LIGHTON_MODEL := lightonocr-3-0.8b.pnf
OVIS_MODEL    := ovisocr3.pnf
check-ocr: pinfer
	@set -e; ran=0; \
	t() { ./pinfer "$$f" --image page.png --dump-prompt --task "$$@" 2>&1; }; \
	f="$(MODELS)/$(OCR_MODEL)"; \
	if [ -f "$$f" ]; then ran=1; \
	  ask="Extract all information from the main body of the document image"; \
	  t table | grep -q "<|vision_end|>Parse the table in the image into OTSL.<|im_end|>" || \
	    { echo "check-ocr: --task table does not send the card's table prompt"; exit 1; }; \
	  m=`mktemp`; t kie " date，total , date," | sed -n '/schema:$$/,/<|im_end|>/p' > $$m; \
	  printf 'Please output the key information in JSON format according to the following schema:\n{\n    "date": "",\n    "total": ""\n}<|im_end|>\n' | cmp -s - $$m || \
	    { rm -f $$m; echo "check-ocr: --task kie does not send json.dumps's schema"; exit 1; }; \
	  rm -f $$m; \
	  t kie | grep -q "<|vision_end|>Extract the key information from the document image as a JSON object." || \
	    { echo "check-ocr: --task kie with no fields does not send the bare prompt"; exit 1; }; \
	  t ask "What is the total?" | grep -q "^Answer the question using a single word or phrase.<|im_end|>" || \
	    { echo "check-ocr: --task ask does not send the question's suffix"; exit 1; }; \
	  for bad in "ask:the ask task needs a question" "table x:the table task takes no text" \
	             "nope:  kie        Key information"; do \
	    t $${bad%%:*} | grep -qF "$${bad#*:}" || { echo "check-ocr: --task $${bad%%:*} is not refused"; exit 1; }; \
	  done; \
	  ./pinfer "$$f" --task table --dump-prompt 2>&1 | grep -q "reads a picture" || \
	    { echo "check-ocr: --task with no picture is not refused"; exit 1; }; \
	  ./pinfer info "$$f" | grep -q "^  ask        Ask " || \
	    { echo "check-ocr: pinfer info does not list the tasks"; exit 1; }; \
	  ./pinfer "$$f" --image page.png --dump-prompt | grep -q "<|vision_end|>$$ask" || \
	    { echo "check-ocr: a page alone is not asked image.prompt"; exit 1; }; \
	  ! ./pinfer "$$f" --image page.png "Read it." --dump-prompt | grep -q "$$ask" || \
	    { echo "check-ocr: a page with text is asked image.prompt as well"; exit 1; }; \
	  said="pinfer info lists the file's tasks, and --task names one"; \
	  ./pinfer "$$f" --image page.png --dump-prompt 2>&1 >/dev/null | \
	    grep -qxF "pinfer: the document task; $$said" && \
	  ./pinfer "$$f" --image page.png "Read it." --dump-prompt 2>&1 >/dev/null | \
	    grep -qxF "pinfer: the document task, with your prompt in place of its own; $$said" || \
	    { echo "check-ocr: a page alone or with text does not name its task on stderr"; exit 1; }; \
	  ! { t document; ./pinfer "$$f" --image page.png --image page.png "Both." --dump-prompt 2>&1; } | \
	    grep -qF "$$said" || \
	    { echo "check-ocr: a task named, or two pictures, are said to be a task the engine picked"; exit 1; }; \
	  m=`mktemp`; printf '[{"role":"user","content":[{"type":"image_url","image_url":{"url":"page.png"}}]}]' > $$m; \
	  ./pinfer "$$f" --messages $$m --dump-prompt | grep -q "<|vision_end|>$$ask" || \
	    { rm -f $$m; echo "check-ocr: a turn of images alone is not asked image.prompt"; exit 1; }; \
	  rm -f $$m; \
	  ! ./pinfer "$$f" --tables csv --image page.png --dump-prompt >/dev/null 2>&1 || \
	    { echo "check-ocr: --tables csv was taken"; exit 1; }; \
	else echo "check-ocr: no $$f - skipping it"; fi; \
	f="$(MODELS)/$(LIGHTON_MODEL)"; \
	if [ -f "$$f" ]; then ran=1; \
	  t document | grep -q "<|vision_end|><|im_end|>" || \
	    { echo "check-ocr: LightOnOCR-3's --task document does not send the picture alone"; exit 1; }; \
	  t layout | grep -q "<|vision_end|>grounding<|im_end|>" || \
	    { echo "check-ocr: LightOnOCR-3's --task layout does not send grounding"; exit 1; }; \
	  t document "Read it." | grep -qF "the document task takes no text: it sends the picture alone" || \
	    { echo "check-ocr: LightOnOCR-3's --task document is not refused text"; exit 1; }; \
	  ./pinfer "$$f" --image page.png --dump-prompt </dev/null | grep -q "<|vision_end|><|im_end|>" || \
	    { echo "check-ocr: LightOnOCR-3's page alone is not sent alone"; exit 1; }; \
	  m=`mktemp`; printf '[{"role":"user","content":[{"type":"image_url","image_url":{"url":"page.png"}},{"type":"text","text":""}]}]' > $$m; \
	  ./pinfer "$$f" --messages $$m --dump-prompt | grep -q "<|vision_end|><|im_end|>" || \
	    { rm -f $$m; echo "check-ocr: LightOnOCR-3's picture and empty text is not the picture alone"; exit 1; }; \
	  rm -f $$m; \
	  ./pinfer info "$$f" | grep -q "^  layout     Layout           page -> blocks$$" || \
	    { echo "check-ocr: pinfer info does not list LightOnOCR-3's tasks"; exit 1; }; \
	else echo "check-ocr: no $$f - skipping it"; fi; \
	f="$(MODELS)/$(OVIS_MODEL)"; \
	if [ -f "$$f" ]; then ran=1; \
	  md='<|vision_end|>Extract all readable content from the image .* without translation or paraphrasing\.<|im_end|>$$'; \
	  t document | grep -q "$$md" || \
	    { echo "check-ocr: OvisOCR3's --task document does not send document_markdown"; exit 1; }; \
	  ./pinfer "$$f" --image page.png --dump-prompt | grep -q "$$md" || \
	    { echo "check-ocr: OvisOCR3's page alone is not asked image.prompt"; exit 1; }; \
	  t layout | grep -qxF '<|vision_start|><|image_pad|><|vision_end|>Analyze the document structure and extract text content. Return a single JSON array in natural reading order.' && \
	  t layout | grep -qxF '4. Output must be strictly valid JSON. Properly escape quotes and special characters inside content.<|im_end|>' || \
	    { echo "check-ocr: OvisOCR3's --task layout does not send document_structured"; exit 1; }; \
	  t boxes | grep -qxF '<|vision_start|><|image_pad|><|vision_end|>Analyze the document structure and return a single JSON array in natural reading order.' && \
	  t boxes | grep -q '"vision_footnote"]\.<|im_end|>$$' || \
	    { echo "check-ocr: OvisOCR3's --task boxes does not send document_layout"; exit 1; }; \
	  hf=""; for d in $(HFDIRS); do [ -d "$$d/OvisOCR3/prompts" ] && hf="$$d/OvisOCR3/prompts" && break; done; \
	  if [ -n "$$hf" ]; then m=`mktemp`; \
	    for p in document:document_markdown layout:document_structured boxes:document_layout; do \
	      { printf '<|vision_start|><|image_pad|><|vision_end|>'; cat "$$hf/$${p#*:}.txt"; printf '<|im_end|>\n'; } > $$m; \
	      ./pinfer "$$f" --image page.png --dump-prompt --task $${p%%:*} 2>/dev/null | \
	        sed -n '/<|vision_start|>/,$$p' | sed '/<|im_end|>/q' | cmp -s - $$m || \
	        { rm -f $$m; echo "check-ocr: OvisOCR3's --task $${p%%:*} does not send $$hf/$${p#*:}.txt"; exit 1; }; \
	    done; rm -f $$m; \
	  else echo "check-ocr: no OvisOCR3 checkpoint in $(HFDIRS) - its prompts checked at their ends only"; fi; \
	  ./pinfer info "$$f" | grep -q "^  boxes      Boxes only       page -> layout$$" || \
	    { echo "check-ocr: pinfer info does not list OvisOCR3's tasks"; exit 1; }; \
	else echo "check-ocr: no $$f - skipping it"; fi; \
	[ $$ran = 0 ] || echo "check-ocr: ok"

# What `pinfer-tools ocr-compare` measures, with no model
# (tests/ocrcomparecheck.py): the plain text it scores, made from real answers
# of each kind (LightOnOCR-3 transcribing and grounding, OvisOCR3 in Markdown
# and in JSON, once with two elements JSON turns away, Xiaomi-OCR-0 with its
# tables in HTML) against tests/ocrcompare's texts, one page in five forms
# coming out as one, CER on known pairs and two 10,000-character pages, one $
# before a 200,000-character line in under half a second, word F1, the
# page-paired t, a reference's headers, footers and page numbers marked as
# furniture (an answer with them and one without scoring alike), the
# OmniDocBench reference converter, PDFs and a draft reference through
# stand-ins for poppler and an endpoint (on 127.0.0.1), and the command end to
# end against a stand-in for pinfer, a rebuilt one reading every page again.
# numpy only; about 2 s.
check-ocr-compare:
	@if ! command -v python3 >/dev/null 2>&1; then echo "check-ocr-compare: no python3 - skipping"; exit 0; fi; \
	if ! python3 -c 'import numpy' >/dev/null 2>&1; then echo "check-ocr-compare: no numpy - skipping"; exit 0; fi; \
	python3 tests/ocrcomparecheck.py

# The files converted for something other than text, through tests/smoke.py,
# which for them checks the refusals instead of the stop: chat, one answer,
# run, and on the encoder ppl and logits each end in one line naming `embed`
# or `rerank` (or `decide`), that command still answers, and `pinfer serve`
# 400s both completions with the right endpoint's name. The decision model
# also answers /v1/systemone with a picture as an asset, from the prefix
# cache, and with TypeSafe's error codes. Standard library only, so it needs
# no checkpoint; about 2 s on the desktop, and 1.3 s more for d1-3B.
# tests/recipecheck.py then rewrites a copy of smollm2-135m's params into a
# bad decide.recipe, max_seq_len and tok.ignore_merges, and a sparse copy of
# k2-type-0.9b's into bad marks, head shapes and temperatures, and checks
# each is refused at load; with North-Micro-Vision here, a sparse copy of its
# file into bad DeepStack params, mrope sections, layer kinds and heads the
# same way, with LFM3-VL-2B, one of its file into a bad tower number,
# key/value heads, layer kinds, convolution, frames and merger, with Aion,
# one of its file into bad layer kinds, window, sliding theta and
# rope_scale_full_only, and a pre-tokenizer and template past the last, with
# LFM2.5-8B-A1B, a sparse copy of its file into bad expert counts, widths,
# dense layers and routings and missing expert tensors, and with
# d1-2B, one of its file into a bad set size, codes and picture cap and a
# calibration that is missing, truncated, NaN, 1e999, 65 knots long or out of
# order, and with Xiaomi-OCR-0, one of its file into malformed tasks, a task
# of the picture alone beside its image.prompt, and LightOnOCR-3's tasks,
# refused beside that image.prompt and taken without it, and into a newer
# pinfer's tasks, each left out and the rest taken.
KIND_MODELS := embeddinggemma-2.pnf qwen3-embedding-0.6b.pnf qwen3-reranker-0.6b.pnf d1-3b.pnf \
               k2-type-0.9b.pnf d1-2b.pnf
COHERE_MODEL := north-micro-vision.pnf
LFM3VL_MODEL := lfm3-vl-2b.pnf
AION_MODEL := aion-1.0-instruct-2.3b.pnf
LFM2MOE_MODEL := lfm2.5-8b-a1b.pnf

check-kind: pinfer
	@set -e; have=""; \
	for f in $(KIND_MODELS); do \
	  [ -f "$(MODELS)/$$f" ] && have="$$have $(MODELS)/$$f"; \
	done; \
	if [ -z "$$have" ]; then echo "check: no embedder, reranker or decision model in $(MODELS) - skipping check-kind"; exit 0; fi; \
	if ! command -v python3 >/dev/null 2>&1; then echo "check-kind: no python3 - skipping"; exit 0; fi; \
	for m in $$have; do echo "== smoke $$m"; python3 tests/smoke.py "$$m"; done; \
	if [ -f "$(MODELS)/smollm2-135m.pnf" ]; then python3 tests/recipecheck.py "$(MODELS)/smollm2-135m.pnf" \
	  $$([ -f "$(MODELS)/$(DECIDE2_MODEL)" ] && echo --marked "$(MODELS)/$(DECIDE2_MODEL)") \
	  $$([ -f "$(MODELS)/$(COHERE_MODEL)" ] && echo --cohere "$(MODELS)/$(COHERE_MODEL)") \
	  $$([ -f "$(MODELS)/$(LFM3VL_MODEL)" ] && echo --lfm3vl "$(MODELS)/$(LFM3VL_MODEL)") \
	  $$([ -f "$(MODELS)/$(AION_MODEL)" ] && echo --aion "$(MODELS)/$(AION_MODEL)") \
	  $$([ -f "$(MODELS)/$(LFM2MOE_MODEL)" ] && echo --lfm2moe "$(MODELS)/$(LFM2MOE_MODEL)") \
	  $$([ -f "$(MODELS)/$(DECIDE3_MODEL)" ] && echo --set "$(MODELS)/$(DECIDE3_MODEL)") \
	  $$([ -f "$(MODELS)/$(OCR_MODEL)" ] && echo --ocr "$(MODELS)/$(OCR_MODEL)") --pinfer ./pinfer; fi

# The decision model's prompts through the real tokenizer: every request in
# tests/decide/golden.jsonl through `pinfer decide --dump-prompt`, its text
# and its token ids against what Liquid's prompt.py fed the model. Standard
# library only; it reads the file's tokenizer and no weights. The golden file
# is regenerated, from a venv, with tests/decideprompt.py --golden. With
# FULL=1, also every answer against what Liquid's own system_one returned
# (tests/decidediff.py over tests/decide/system_one.jsonl): the same keys in
# the same order, the same picks and usage, floats within the q8_0 file's
# 0.1. 111 requests, 28 s on the desktop, which is why it waits for FULL.
# Recipe 2 the same way: tests/decide/golden-k2type.jsonl's 120 requests
# against K2-Type's encode.py, and with FULL=1 tests/decide/k2type_reference
# .jsonl's answers from its fp32 PyTorch path, within the q8_0 file's 0.1
# (scores as a fraction of their range; README, "K2-Type-0.9B"). 86 s on a
# busy desktop. Recipe 3 the same way again: tests/decide/golden-d1-2b.jsonl's
# 137 requests against d1-2B's prompt.py, their sets against its
# attention.py's pack_set and their reads' positions against its pointer.py,
# and with FULL=1 tests/decide/system_one-d1-2b.jsonl's 124 text requests
# (sets of up to 16, one of 20 questions in two, a choice of one and 30
# reads) against its fp32 system_one.
DECIDE_MODEL := d1-3b.pnf
DECIDE2_MODEL := k2-type-0.9b.pnf
DECIDE3_MODEL := d1-2b.pnf
check-decide: pinfer
	@if ! command -v python3 >/dev/null 2>&1; then echo "check-decide: no python3 - skipping"; exit 0; fi; \
	if [ ! -f "$(MODELS)/$(DECIDE_MODEL)" ]; then echo "check: no $(MODELS)/$(DECIDE_MODEL) - skipping its check-decide"; else \
	python3 tests/decideprompt.py --model "$(MODELS)/$(DECIDE_MODEL)" --pinfer ./pinfer && \
	if [ "$(FULL)" = 1 ]; then python3 tests/decidediff.py --model "$(MODELS)/$(DECIDE_MODEL)" --pinfer ./pinfer; fi; fi && \
	if [ ! -f "$(MODELS)/$(DECIDE2_MODEL)" ]; then echo "check: no $(MODELS)/$(DECIDE2_MODEL) - skipping its check-decide"; else \
	python3 tests/decideprompt.py --recipe 2 --model "$(MODELS)/$(DECIDE2_MODEL)" --pinfer ./pinfer && \
	if [ "$(FULL)" = 1 ]; then python3 tests/decidediff.py --model "$(MODELS)/$(DECIDE2_MODEL)" --pinfer ./pinfer \
	  --fixture tests/decide/k2type_reference.jsonl --marked; fi; fi && \
	if [ ! -f "$(MODELS)/$(DECIDE3_MODEL)" ]; then echo "check: no $(MODELS)/$(DECIDE3_MODEL) - skipping its check-decide"; else \
	python3 tests/decideprompt.py --recipe 3 --model "$(MODELS)/$(DECIDE3_MODEL)" --pinfer ./pinfer && \
	if [ "$(FULL)" = 1 ]; then python3 tests/decidediff.py --model "$(MODELS)/$(DECIDE3_MODEL)" --pinfer ./pinfer \
	  --fixture tests/decide/system_one-d1-2b.jsonl; fi; fi

# The picture reader (core/image.c, vendor/udecode) against Pillow, on the
# files tests/imagecheck.py makes: every kind of JPEG and PNG udecode reads,
# the eight EXIF orientations, alpha laid on white, the refusals, and each
# through the encoder's resize. With the Qwen3.5 checkpoint and transformers
# here, its processor's pixel_values as well. 3 s, or 15 with the processor
# on the desktop. IMAGE_PHOTOS=dir adds a directory of real JPEGs and PNGs.
IMAGE_HF := Qwen3.5-0.8B
IMAGE_PHOTOS ?=
check-image: $(B)tests/imagecheck$(EXE)
	@set -e; py="$(PYTHON)"; \
	if [ -z "$$py" ] || ! "$$py" -c 'import numpy, PIL' >/dev/null 2>&1; then \
	  echo "check-image: no python3 with numpy and Pillow - skipping"; exit 0; fi; \
	hf=""; for d in $(HFDIRS); do [ -d "$$d/$(IMAGE_HF)" ] && hf="$$d/$(IMAGE_HF)" && break; done; \
	if [ -n "$$hf" ] && ! "$$py" -c 'import torch, transformers' >/dev/null 2>&1; then hf=""; fi; \
	"$$py" tests/imagecheck.py ./$(B)tests/imagecheck$(EXE) $${hf:+--hf $$hf} \
	  $(foreach d,$(IMAGE_PHOTOS),--photos $(d))

# The image encoder against the numpy reference, stage by stage, on three
# images the check makes itself (tests/visionenc.py says which and why),
# and the reference against transformers when the checkpoint is here. A file
# with no vision tower is skipped with a line, which is every text-only file.
# <model file>:<checkpoint directory name>. The six in the list take 12.3
# minutes in check-full on the desktop (2026-10-28, the 9950X with nothing else
# running): Qwen3.5-0.8B 61 s, Gemma 4 E2B 243, LFM2.5-VL-450M 67,
# EmbeddingGemma 2 128, North-Micro-Vision 169 and LFM3-VL-2B 68; the 450M,
# EmbeddingGemma 2 and LFM3-VL-2B without their transformers halves, which
# transformers 5.17 there could not run. The 2B, 4B and 9B files pass it
# too, in 8.9, 11.4 and 13.6 minutes on the desktop under load with their
# checkpoints (2026-10-15), too long for every `make check`:
#   make check-vision-enc VISION_ENC_MODELS="qwen3.5-2b.pnf:Qwen3.5-2B \
#     qwen3.5-4b.pnf:Qwen3.5-4B qwen3.5-9b.pnf:Qwen3.5-9B"
VISION_ENC_MODELS := qwen3.5-0.8b.pnf:Qwen3.5-0.8B gemma-4-e2b.pnf:gemma-4-E2B-it lfm2.5-vl-450m.pnf:LFM2.5-VL-450M \
  embeddinggemma-2.pnf:embeddinggemma-2 north-micro-vision.pnf:North-Micro-Vision-Instruct \
  lfm3-vl-2b.pnf:LFM3-VL-2B

check-vision-enc: $(B)tests/visenc$(EXE)
	@set -e; py="$(PYTHON)"; ran=0; \
	if [ -z "$$py" ] || ! "$$py" -c 'import numpy' >/dev/null 2>&1; then \
	  echo "check-vision-enc: no python3 with numpy - skipping"; exit 0; fi; \
	for c in $(VISION_ENC_MODELS); do \
	  m="$(MODELS)/$${c%%:*}"; name="$${c#*:}"; \
	  [ -f "$$m" ] || continue; ran=1; \
	  hf=""; for d in $(HFDIRS); do [ -d "$$d/$$name" ] && hf="$$d/$$name" && break; done; \
	  if [ -n "$$hf" ] && ! "$$py" -c 'import torch, transformers' >/dev/null 2>&1; then hf=""; fi; \
	  "$$py" tests/visionenc.py "$$m" $$hf --visenc ./$(B)tests/visenc$(EXE); \
	done; \
	[ $$ran = 1 ] || echo "check: no vision model in $(MODELS) - skipping check-vision-enc"

# Snapshot / restore, on one model per architecture family, because the state
# a snapshot has to hold is exactly what differs between them. Skipped with a
# line when the files are not here: models/ is not in the repository.
# Gemma 4 E2B for the layers that read another layer's cache (geom.kv_from),
# with FULL=1: it is 7 of this check's 14 s on the desktop (2026-10-19).
# LFM3-1.7B for a sliding window's ring beside the conv state, 2.8 s.
SNAP_MODELS := lfm2.5-350m.pnf qwen3.5-0.8b.pnf spark-x2.5-1.7b.pnf lfm3-1.7b.pnf \
               $(if $(FULL),gemma-4-e2b.pnf)

check-snap: $(B)tests/snapcheck$(EXE)
	@set -e; ran=0; \
	for f in $(SNAP_MODELS); do \
	  [ -f "$(MODELS)/$$f" ] || continue; ran=1; \
	  ./$(B)tests/snapcheck$(EXE) "$(MODELS)/$$f"; \
	done; \
	[ $$ran = 1 ] || echo "check: no model in $(MODELS) to snapshot - skipping check-snap"

# The head's sketch, built where there is room for it and left out a byte
# short of that (core/head.c), with the same greedy tokens either way. One
# small file whose head has a sketch is enough: the rule is arithmetic on
# figures every file has.
HEAD_MODELS := lfm2.5-350m.pnf

check-head: $(B)tests/headcheck$(EXE)
	@set -e; ran=0; \
	for f in $(HEAD_MODELS); do \
	  [ -f "$(MODELS)/$$f" ] || continue; ran=1; \
	  ./$(B)tests/headcheck$(EXE) "$(MODELS)/$$f"; \
	done; \
	[ $$ran = 1 ] || echo "check: no model in $(MODELS) for the head - skipping check-head"

# JSON mode, on one model per architecture family again: the constraint is the
# same table everywhere, but what a model does under it is not. The unit half
# needs no model and always runs. Gemma 4 E2B because its reasoning markers
# are special tokens where Qwen3.5's are ordinary added ones, and the marker
# check has to hold for both kinds. With FULL=1, since it is 52 of this
# check's 91 s on the desktop.
JSON_MODELS := smollm2-360m.pnf qwen3.5-0.8b.pnf lfm2.5-350m.pnf $(if $(FULL),gemma-4-e2b.pnf)

check-json: $(B)tests/jsoncheck$(EXE)
	@set -e; have=""; \
	for f in $(JSON_MODELS); do \
	  [ -f "$(MODELS)/$$f" ] && have="$$have $(MODELS)/$$f"; \
	done; \
	./$(B)tests/jsoncheck$(EXE) $$have

# Tool calls, on one model per call format this build constrains: Qwen3.5's
# tagged parameters, Granite 4.0's Hermes JSON, LFM2.5's Python calls, Gemma
# 4's dialect, MiniCPM5's attributes and CDATA, Spark's token-tagged
# arguments, LFM3's tagged parameters spelled in added tokens, Aion's Hermes
# JSON between added tokens with no newline in or between the calls, Ling
# 3.0's arguments in Spark's tokens with newlines around them, LFM2.5's
# Python calls again behind a reasoning block the model opens itself
# (LFM2.5-8B-A1B) (docs/tool-calling.md), and Gemma 4's with FULL=1 (19 s of the C half on
# the desktop, where LFM3's is 11 s and Aion's 18 s). The unit half needs no
# model and always runs.
TOOL_MODELS := qwen3.5-0.8b.pnf granite-4.0-1b.pnf lfm2.5-350m.pnf $(if $(FULL),gemma-4-e2b.pnf) \
               minicpm5-1b.pnf spark-x2.5-1.7b.pnf lfm3-1.7b.pnf aion-1.0-instruct-2.3b.pnf \
               ling-3.0-tiny.pnf lfm2.5-8b-a1b.pnf

$(B)tests/toolcheck$(EXE): tests/toolcheck.c $(ENGINE_OBJ)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/toolcheck.c $(ENGINE_OBJ) $(LDFLAGS)

# Then the same models through `pinfer serve` (tests/toolserve.py, standard
# library only): streamed calls against non-streamed, "none", the prefix
# cache, and SmolLM2 for the 400 a family without tools gets.
check-toolcheck: $(B)tests/toolcheck$(EXE)
	@set -e; have=""; \
	for f in $(TOOL_MODELS); do \
	  [ -f "$(MODELS)/$$f" ] && have="$$have $(MODELS)/$$f"; \
	done; \
	./$(B)tests/toolcheck$(EXE) $$have

check-tools: check-toolcheck pinfer
	@set -e; have=""; \
	for f in $(TOOL_MODELS) smollm2-360m.pnf; do \
	  [ -f "$(MODELS)/$$f" ] && have="$$have $(MODELS)/$$f"; \
	done; \
	if command -v python3 >/dev/null 2>&1; then python3 tests/toolserve.py ./pinfer $$have; \
	else echo "check-tools: no python3 - skipping tests/toolserve.py"; fi

# What `pinfer serve` owes a request it cannot answer and one that leaves
# (tests/servecheck.py, standard library only): a content part that is not
# text or a picture (input_audio, video_url, file, a made-up type) is a 400
# that names it, from the server and from the CLI's --messages; a picture
# sent to a text-only file is the "takes text only" 400 at 1.5 MB as at a
# few bytes, with Expect: 100-continue too, where a long text is still the
# 413; and a client that hangs up on a non-streamed answer stops it (finish
# abort) where it used to run to its cap. SmolLM2-360M, the text-only file,
# gets every case; Gemma 4 E2B the content parts, refused on a file with a
# tower. About 8 s on the desktop. First tests/namecheck.py: the name every
# file in $(MODELS) serves as is clean (no "MiniCPM5 1B (Q4_K_M)", no
# "Checkpoint_0000249"), and convert's gguf_name gives the shelf's GGUF file
# names their repos' names.
SERVE_MODELS := smollm2-360m.pnf gemma-4-e2b.pnf
check-serve: pinfer
	@if ! command -v python3 >/dev/null 2>&1; then echo "check-serve: no python3 - skipping"; exit 0; fi; \
	python3 tests/namecheck.py $(MODELS) || exit 1; \
	if [ ! -f "$(MODELS)/smollm2-360m.pnf" ]; then echo "check-serve: no smollm2-360m.pnf in $(MODELS) - skipping"; exit 0; fi; \
	have=""; for f in $(SERVE_MODELS); do [ -f "$(MODELS)/$$f" ] && have="$$have $(MODELS)/$$f"; done; \
	python3 tests/servecheck.py ./pinfer $$have

# Determinism, on whatever backend this build has: the same prompt through
# `pinfer logits --dump` twenty times must hash the same, and requests asked
# cold, warm and around a neighbor through `pinfer serve` must give the same
# logprobs (tests/detcheck.py, standard library only). Both files failed it
# on the tree before prompts took the panel's order on every backend: SmolLM2
# 135M (q8_0) on avx2 and on neon-dp, Granite 4.0 350M (q6_k) on avx2.
# Qwen3.5-0.8B is there for its conv and its delta rule, whose channels and
# heads the threads split. With neon-dp's conv tail summing its taps in two
# roundings, its logits moved with the thread count on every arm64 compiler
# while kcheck passed (backend/neon-dp/CLIMB.md, 2026-10-27). The twenty
# logits runs take 20 s on the desktop and 48 s on a Pi 5, Qwen3.5's 8 and 29
# of them.
# Every one of them, and LFM2.5-350M for its conv carries, also takes the
# server's stem snapshot through new questions under one system turn and a
# conversation between them, against --no-cache (2.5 s for LFM2.5-350M and
# 6.1 s for Qwen3.5-0.8B on 4 of the desktop's cores).
DET_MODELS  := smollm2-135m.pnf granite-4.0-350m.pnf qwen3.5-0.8b.pnf
STEM_MODELS := lfm2.5-350m.pnf

check-det: pinfer
	@set -e; have=""; \
	for f in $(DET_MODELS); do \
	  [ -f "$(MODELS)/$$f" ] && have="$$have $(MODELS)/$$f"; \
	done; \
	if [ -z "$$have" ]; then echo "check: no model in $(MODELS) for check-det - skipping"; exit 0; fi; \
	have="$$have --stem"; \
	for f in $(STEM_MODELS); do \
	  [ -f "$(MODELS)/$$f" ] && have="$$have $(MODELS)/$$f"; \
	done; \
	if command -v python3 >/dev/null 2>&1; then python3 tests/detcheck.py ./pinfer $$have; \
	else echo "check-det: no python3 - skipping tests/detcheck.py"; fi

# Decode's probe on SmolLM2: one token held up 50 ms must not move its pick,
# and a pick whose tokens trail after it must be probed again
# (tests/probecheck.py, about 5 s). `check` runs it last and on its own. In
# the engine stream, which `make check FULL=1 -j8` ran all at once at a load
# of about 48 on the desktop's 32 cpus, 2/2's tokens read 4.6-7.3 ms where
# they read 2.9-3.5 alone, and 2 of its 12 runs failed twice; just after, on
# its own, all 12 passed (core/SCHED.md, 2026-10-26).
check-probe: pinfer
	@if [ ! -f "$(MODELS)/smollm2-135m.pnf" ]; then echo "check: no smollm2-135m.pnf in $(MODELS) for check-probe - skipping"; exit 0; fi; \
	if command -v python3 >/dev/null 2>&1; then python3 tests/probecheck.py ./pinfer $(MODELS)/smollm2-135m.pnf; \
	else echo "check-probe: no python3 - skipping tests/probecheck.py"; fi

# Image input, the text half: what transformers does with an image and a
# prompt (tests/visionref.py, which needs torch and writes VISION_DIR once)
# against pinfer on the vision tower's own rows for those pixels, read
# through PN_IMAGE_EMBEDS so no encoder is in the way. tests/visioncheck.py
# holds a float32 file to transformers' logits and greedy answer and a
# quantized one to its quantization's envelope; tests/snapcheck restores a
# snapshot from before one image and runs another; tests/visionserve.py drives
# `pinfer serve`: the prefix cache with two same-size pictures (keyed on
# tokens alone it answers the second from the first's cache), a follow-up
# that keeps the image, every 400 an image can get, VISION_TEXT_ONLY's
# included, and a request over the cap read as a 413 whether its client sends
# the body first or waits on 100-continue; then, on the real encoder, a JPEG with EXIF orientation and an
# alpha PNG held to the PPM of the pixels tests/imagecheck reads out of
# them, through `pinfer logits` and the server, the prefix cache kept
# across formats. Standard library only (Pillow writes the JPEG when it is
# there); about 90 s on the desktop. Skipped with a line when VISION_DIR is
# not here.
# Its two files are rebuilt from the checkpoint and the shelf when lost:
# qwen3.5-0.8b-f32.pnf is `pinfer-tools convert <Qwen3.5-0.8B> --type f32
# --vision-type f32` at revision 2fc0636 (3.4 GB), and qwen3.5-0.8b.pnf a hard
# link to models/' shipping file. Both were gone from 2026-11-18 to 12-03 and
# the tier skipped with one line in check-full's output.
VISION_DIR ?= $(HOME)/pinfer-models/tmp/vision/text
VISION_TEXT_ONLY := smollm2-135m.pnf

#
# The same for Gemma 4 E2B from GEMMA_VISION_DIR (its fixtures and an f32
# file, 19 GB, beside the shipped one), for North-Micro-Vision from
# NORTH_VISION_DIR (an f32 file, 9.9 GB; its dumps carry DeepStack's rows),
# and EmbeddingGemma 2's image embeddings against sentence-transformers'
# (tests/visionembed.py, from VISION_EMBED_DIR) on the shipped file. Each set
# is <dir>:<files>, an f32 file first, the one people run last.
GEMMA_VISION_DIR ?= $(HOME)/pinfer-models/tmp/gemma-vision/text-e2b
NORTH_VISION_DIR ?= $(HOME)/pinfer-models/tmp/north/text
VISION_EMBED_DIR ?= $(HOME)/pinfer-models/tmp/gemma-vision/emb-eg2
VISION_SETS := $(VISION_DIR):qwen3.5-0.8b-f32.pnf,qwen3.5-0.8b.pnf \
  $(GEMMA_VISION_DIR):gemma-4-e2b-f32.pnf,gemma-4-e2b.pnf \
  $(NORTH_VISION_DIR):north-micro-vision-f32.pnf,north-micro-vision.pnf

check-vision: pinfer $(B)tests/snapcheck$(EXE) $(B)tests/imagecheck$(EXE)
	@set -e; \
	if ! command -v python3 >/dev/null 2>&1; then echo "check-vision: no python3 - skipping"; exit 0; fi; \
	for s in $(VISION_SETS); do \
	  d="$${s%%:*}"; files=`echo "$${s#*:}" | tr , ' '`; \
	  if [ ! -f "$$d/cases.json" ]; then \
	    echo "check: no $$d/cases.json (tests/visionref.py writes it) - skipping it"; continue; fi; \
	  have=""; for f in $$files; do [ -f "$$d/$$f" ] && have="$$have $$d/$$f"; done; \
	  if [ -z "$$have" ]; then echo "check: no image-capable file in $$d - skipping it"; continue; fi; \
	  python3 tests/visioncheck.py ./pinfer "$$d" $$have; \
	  t=""; [ -f "$(MODELS)/$(VISION_TEXT_ONLY)" ] && t="$(MODELS)/$(VISION_TEXT_ONLY)"; \
	  last=`echo $$have | awk '{print $$NF}'`; \
	  ./$(B)tests/snapcheck$(EXE) "$$last"; \
	  python3 tests/visionserve.py ./pinfer "$$d" "$$last" $$t --imagecheck ./$(B)tests/imagecheck$(EXE); \
	done; \
	d="$(VISION_EMBED_DIR)"; m="$(MODELS)/embeddinggemma-2.pnf"; \
	if [ -f "$$d/embed.json" ] && [ -f "$$m" ]; then python3 tests/visionembed.py check ./pinfer "$$d" "$$m"; \
	else echo "check: no $$d/embed.json or $$m - skipping the image embeddings"; fi

# mmBERT (arch/modernbert.c), the encoder the token heads sit on: its
# tokenizer id for id against 1134 strings transformers tokenized
# (tests/mmberttok.py, one pinfer run), and its states at four of the eval
# kit's cases against transformers' own (tests/mmbertstates.py, floors from
# the file's paired measurement in README). Standard library only, a few
# seconds. The torch-side gates are check-mmbert-convert's.
check-mmbert: pinfer
	@m="$(MODELS)/$(MMBERT_MODEL)"; \
	if [ ! -f "$$m" ]; then echo "check: no $$m - skipping check-mmbert"; exit 0; fi; \
	if ! command -v python3 >/dev/null 2>&1; then echo "check-mmbert: no python3 - skipping"; exit 0; fi; \
	echo "== mmberttok $$m"; python3 tests/mmberttok.py "$$m" && \
	echo "== mmbertstates $$m"; python3 tests/mmbertstates.py "$$m"

# The converter's side of mmBERT, from the checkpoint: an f32 file with fp32
# K and V (--kv-f32, which only this reference build takes) through
# the eval kit's fp32 gate (tests/mmbertcheck.py parity, fp64 transformers),
# and two checkpoints of random token heads - transformers' own
# ModernBertForTokenClassification and the span + relation pair of
# docs/token-classification.md - converted and held to their torch modules
# (tests/mmbertheads.py), the pair's file then refused at load in each
# malformed way tests/recipecheck.py --encoder knows. Needs torch and
# transformers; writes about 1.3 GB
# to MMBERT_WORK and leaves it for the next run. About 3 minutes.
MMBERT_WORK ?= $(HOME)/pinfer-models/tmp/mmbert-check
check-mmbert-convert: pinfer
	@set -e; py="$(PYTHON)"; \
	hf="$(firstword $(foreach d,$(HFDIRS),$(wildcard $(d)/mmBERT-small)))"; \
	if [ -z "$$hf" ]; then echo "check: no mmBERT-small checkpoint in $(HFDIRS) - skipping"; exit 0; fi; \
	if ! "$$py" -c 'import torch, transformers' >/dev/null 2>&1; then \
	  echo "check-mmbert-convert: $$py has no torch/transformers - skipping"; exit 0; fi; \
	mkdir -p "$(MMBERT_WORK)"; f="$(MMBERT_WORK)/mmbert-small-f32.pnf"; \
	"$$py" tools/pinfer-tools convert "$$hf" "$$f" --type f32 --kv-f32 >/dev/null 2>&1; \
	echo "== mmbertcheck parity $$f"; "$$py" tests/mmbertcheck.py parity "$$f" "$$hf"; \
	echo "== mmbertheads"; "$$py" tests/mmbertheads.py "$$hf" "$(MMBERT_WORK)/heads"; \
	if [ -f "$(MODELS)/smollm2-135m.pnf" ]; then echo "== recipecheck --encoder"; \
	  python3 tests/recipecheck.py "$(MODELS)/smollm2-135m.pnf" \
	    --encoder "$(MMBERT_WORK)/heads/pair-f32.pnf" --pinfer ./pinfer; fi

# Every number a flag takes, held to its range before a model is opened:
# -t above the cpus this process may run on, a NaN temperature, a port past
# 65535 (tests/argcheck.sh). Needs no model; well under a second.
check-args: pinfer
	@sh tests/argcheck.sh ./pinfer

# tools/models-upload.sh against tests/uploadcheck.py's stand-in for bunny's
# storage API: each file at its content address, a second run sending
# nothing, --expect refusing a stale copy before anything is sent, and a
# listing with another size, a body changed on the way or a wrong password
# stopping the run. Needs python3 and curl, no model; about a second.
check-upload:
	@if ! command -v python3 >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then \
	  echo "check-upload: no python3 or curl - skipping"; exit 0; fi; \
	python3 tests/uploadcheck.py tools/models-upload.sh

# The adapters the examples ship, each loaded by the engine onto the base it
# names. A .pna records its base's payload digest and core/adapters.c refuses
# any other file, so re-converting or repacking a base silently strands every
# adapter built on it: both of these failed that way after the 2026-09-16/17
# re-quantizations and nothing said so until a README re-bench. One token
# each, well under a second; skipped per adapter when its base is not here.
# Then tests/adaptercheck.py: 32 malformed .pna and .pnv files, each refused
# with exit 1 and never a signal (core/adapters.c returns NULL to the server).
# <adapter>:<base model file>
SHIPPED_ADAPTERS := \
  examples/intent/intent-lfm2.5-350m.pna:lfm2.5-350m.pnf \
  examples/intent/intent-smollm2-360m.pna:smollm2-360m.pnf

check-adapters: pinfer
	@set -e; ran=0; \
	for c in $(SHIPPED_ADAPTERS); do \
	  a="$${c%%:*}"; m="$(MODELS)/$${c#*:}"; \
	  [ -f "$$m" ] || continue; ran=1; \
	  if err=`./pinfer run "$$m" --lora "$$a" --no-warm --no-stats -n 1 hi 2>&1 >/dev/null`; \
	  then echo "check-adapters: $$a loads on $$m"; \
	  else echo "$$err"; \
	       echo "check-adapters: FAIL - $$a does not load on $$m."; \
	       echo "  Re-export it against this base (examples/intent/README.md says how)."; \
	       exit 1; fi; \
	done; \
	[ $$ran = 1 ] || echo "check: no base model in $(MODELS) for a shipped adapter - skipping check-adapters"
	@if [ -f "$(MODELS)/smollm2-360m.pnf" ] && command -v python3 >/dev/null 2>&1; then \
	  python3 tests/adaptercheck.py ./pinfer "$(MODELS)/smollm2-360m.pnf" \
	    examples/intent/intent-smollm2-360m.pna; \
	else echo "check-adapters: no smollm2-360m.pnf or python3 - skipping tests/adaptercheck.py"; fi

# The whole shelf, not the sample: every models/*.pnf through smoke and a
# perplexity read. TEXT is any page of English; the README's own excerpt is
# what the quality tables use. Slow (a 9B reasons for minutes on the trick
# question), so it is not part of `check`.
sweep: pinfer
	@[ -n "$(TEXT)" ] || { echo "usage: make sweep TEXT=path/to/page.txt"; exit 2; }
	@PYTHON="$(PYTHON)" HFDIR="$(firstword $(HFDIRS))" tests/sweep.sh "$(TEXT)" "$(MODELS)"

# The CUDA K-quant encoder against the numpy one, byte for byte, on edge
# cases and a slice of Llama-3.2-1B when it is here. Not in `check`: it
# skips at once without torch, but a torch without CUDA costs ~3 s to find out.
check-kquant:
	@"$(PYTHON)" tests/kquantcheck.py $(firstword $(foreach d,$(HFDIRS),$(wildcard $(d)/Llama-3.2-1B-Instruct)))

check-native: check tests/membw
	@echo "run ./tests/membw <model.pnf> and ./pinfer bench <model.pnf> on the board"

# ----------------------------------------------------------------- misc ----

remote:
	@test -n "$(HOST)" || (echo "make remote HOST=<ssh host>"; exit 1)
	rsync -a --delete --exclude '*.o' --exclude '*.d' --exclude pinfer --exclude models \
	      --exclude .git --exclude tests/fp16check --exclude tests/mathcheck --exclude tests/kcheck --exclude tests/membw --exclude tests/snapcheck --exclude tests/resident ./ $(HOST):pinfer/
	ssh $(HOST) 'cd pinfer && make -s && ./pinfer bench $(MODEL)'

clean:
	rm -f core/*.o core/*.d arch/*.o arch/*.d backend/*/*.o backend/*/*.d core/webpage.h \
	      tests/kref.o tests/kref.d tests/kmodel.o tests/kmodel.d \
	      pinfer tests/fp16check tests/mathcheck tests/kcheck tests/membw tests/snapcheck tests/headcheck tests/chunkbench tests/draftbench \
	      tests/jsoncheck tests/toolcheck tests/streambw tests/attnbench tests/rowbw tests/gemvbench \
	      tests/isabench tests/resident tests/q4kbench tests/rowhole tests/pmu \
	      tests/mdcheck tests/mdcheck-san tests/otslcheck tests/otslcheck-san tests/ocrcheck tests/ocrcheck-san tests/visenc tests/decidecheck tests/decidecheck-san
	rm -rf build

-include $(wildcard $(B)core/*.d $(B)arch/*.d $(B)backend/*/*.d $(B)tests/kref.d $(B)tests/kmodel.d)
.PHONY: clean check check-full check-smoke check-args check-upload check-image check-vision check-vision-enc check-c check-md-sanitize check-decide check-decide-sanitize check-inline check-version check-snap check-head check-json check-toolcheck check-tools check-serve check-det check-probe check-adapters check-kquant check-python check-ocr-compare check-native remote
