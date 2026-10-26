/* core/model.c's sizes, for the tests built on the engine's ops alone (the
 * Makefile's KCHECK_OBJ).
 *
 * As a context is made, core/head.c weighs the head's sketch against what
 * the file and the cache cost, and asks core/model.c for those. core/model.c
 * is the half of the engine that brings in the tokenizer and every
 * architecture, which kcheck is built to run without. kcheck makes no
 * context, so the references are dead there: GNU ld drops them with the rest
 * of the dead code under LTO, but lld, which links the Windows build,
 * resolves every reference first, and without these kcheck.exe does not link.
 * Called, any of them stops the test: one that makes a context needs the
 * real ones. */
#include "pinfer.h"

static void not_here(const char *what) {
    pn_die("%s: tests/kmodel.c stands in for core/model.c, which this test does not link", what);
}

int      pn_model_kind(const pn_model *m)                { (void)m; not_here(__func__); return 0; }
uint64_t pn_model_hot_bytes(const pn_model *m)           { (void)m; not_here(__func__); return 0; }
uint64_t pn_cache_bytes(const pn_model *m, uint32_t ctx) { (void)m; (void)ctx; not_here(__func__); return 0; }
size_t   pn_kv_bytes_per_token(const pn_model *m)        { (void)m; not_here(__func__); return 0; }
