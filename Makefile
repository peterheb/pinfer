# pinfer
#
#   make                          ./pinfer for this machine (backend detected)
#   make BACKEND=ref              scalar C, any POSIX host
#   make BACKEND=neon-dp          ARMv8.2 NEON + SDOT + fp16: Pi 5, RK3588, Apple M
#   make BACKEND=neon             ARMv8.0 NEON: Pi 4, Pi 3, Pi Zero 2 W
#   make ARCH="llama lfm2"        only these architectures (default: all)
#   make check                    host-side tests on the ref backend
#   make check-native             the rest, on the board
#   make remote HOST=pi           rsync + make + bench over ssh
#
# No dependencies beyond libc, libm and pthreads.

CC ?= gcc

ARCH ?= llama spark lfm2

# Backend detection: aarch64 with the dot-product extension gets neon-dp,
# aarch64 without gets neon, everything else gets ref.
UNAME_M := $(shell uname -m)
ifeq ($(filter aarch64 arm64,$(UNAME_M)),)
  BACKEND ?= ref
else
  DOTPROD := $(shell $(CC) -mcpu=native -dM -E - </dev/null 2>/dev/null | grep -c __ARM_FEATURE_DOTPROD)
  ifeq ($(DOTPROD),1)
    BACKEND ?= neon-dp
  else ifeq ($(shell uname -s),Darwin)
    BACKEND ?= neon-dp
  else
    BACKEND ?= neon
  endif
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
else ifeq ($(BACKEND),neon)
  BFLAGS := -march=armv8-a
else
  BFLAGS :=
endif

# POSIX extras. glibc hides strdup, madvise and MADV_WILLNEED behind
# _DEFAULT_SOURCE; macOS hides its equivalents behind _DARWIN_C_SOURCE. A file
# that wants more than that says so itself, which is why this is not
# _GNU_SOURCE: defining it here as well would clash with the ones that do.
ifeq ($(shell uname -s),Darwin)
  PLATFLAGS := -D_DARWIN_C_SOURCE
else
  PLATFLAGS := -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L
endif

OPT     ?= -O3
CFLAGS  ?= $(OPT) $(BFLAGS) -std=gnu11 -ffp-contract=fast -Wall -Wextra -Wno-unused-result
LDFLAGS ?= -lm -lpthread

ARCH_DEFS := $(foreach a,$(ARCH),-DPN_ARCH_$(shell echo $(a) | tr a-z A-Z))
INC := -Icore -Ibackend

CORE_SRC := $(wildcard core/*.c)
ARCH_SRC := $(foreach a,$(ARCH),arch/$(a).c)
BACK_SRC := $(wildcard backend/$(BACKEND)/*.c)
SRC := $(CORE_SRC) $(ARCH_SRC) $(BACK_SRC)
OBJ := $(SRC:.c=.o)

pinfer: $(OBJ)
	$(CC) -o $@ $^ $(LDFLAGS)

DEFS := $(PLATFLAGS) $(ARCH_DEFS) -DPN_BACKEND=\"$(BACKEND)\"

%.o: %.c
	$(CC) $(CFLAGS) $(DEFS) $(INC) -MMD -MP -c $< -o $@

# ---------------------------------------------------------------- tests ----

# kcheck exercises the backend and the ops above it, and reads a .pnf through
# its descriptors rather than through pn_model_load, so it links neither the
# tokenizer nor an architecture and can be run before either exists.
KCHECK_OBJ := core/util.o core/pool.o core/forward.o core/adapters.o $(BACK_SRC:.c=.o)

tests/fp16check: tests/fp16check.c core/pnf.h
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/fp16check.c -lm

tests/kcheck: tests/kcheck.c $(KCHECK_OBJ)
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/kcheck.c $(KCHECK_OBJ) $(LDFLAGS)

tests/membw: tests/membw.c
	$(CC) $(CFLAGS) $(DEFS) $(INC) -o $@ tests/membw.c $(LDFLAGS)

check: tests/fp16check tests/kcheck
	./tests/fp16check
	./tests/kcheck

check-native: check tests/membw
	@echo "run ./tests/membw <model.pnf> and ./pinfer bench <model.pnf> on the board"

# ----------------------------------------------------------------- misc ----

remote:
	@test -n "$(HOST)" || (echo "make remote HOST=<ssh host>"; exit 1)
	rsync -a --delete --exclude '*.o' --exclude '*.d' --exclude pinfer --exclude models ./ $(HOST):pinfer/
	ssh $(HOST) 'cd pinfer && make -s && ./pinfer bench $(MODEL)'

clean:
	rm -f core/*.o core/*.d arch/*.o arch/*.d backend/*/*.o backend/*/*.d \
	      pinfer tests/fp16check tests/kcheck tests/membw

-include $(wildcard core/*.d arch/*.d backend/*/*.d)
.PHONY: clean check check-native remote
