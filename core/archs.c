/* Which architectures this binary knows.
 *
 * The table is built at compile time from the -DPN_ARCH_* flags the Makefile
 * derives from `make ARCH="..."`, so a build for one board carries exactly the
 * model families that board is going to run. There is no registration at
 * startup and no plugin loader: a missing arch is a link that never happened,
 * and the load error says which make flag brings it back.
 */
#include "pinfer.h"

#include <string.h>
#include <stdio.h>

#ifdef PN_ARCH_LLAMA
extern const pn_arch pn_arch_llama;
#endif
#ifdef PN_ARCH_SPARK
extern const pn_arch pn_arch_spark;
#endif
#ifdef PN_ARCH_LFM2
extern const pn_arch pn_arch_lfm2;
#endif
#ifdef PN_ARCH_QWEN35
extern const pn_arch pn_arch_qwen35;
#endif
#ifdef PN_ARCH_GEMMA4
extern const pn_arch pn_arch_gemma4;
#endif
#ifdef PN_ARCH_COHERE
extern const pn_arch pn_arch_cohere;
#endif
#ifdef PN_ARCH_MODERNBERT
extern const pn_arch pn_arch_modernbert;
#endif
#ifdef PN_ARCH_LING3
extern const pn_arch pn_arch_ling3;
#endif

static const pn_arch *const g_archs[] = {
#ifdef PN_ARCH_LLAMA
    &pn_arch_llama,
#endif
#ifdef PN_ARCH_SPARK
    &pn_arch_spark,
#endif
#ifdef PN_ARCH_LFM2
    &pn_arch_lfm2,
#endif
#ifdef PN_ARCH_QWEN35
    &pn_arch_qwen35,
#endif
#ifdef PN_ARCH_GEMMA4
    &pn_arch_gemma4,
#endif
#ifdef PN_ARCH_COHERE
    &pn_arch_cohere,
#endif
#ifdef PN_ARCH_MODERNBERT
    &pn_arch_modernbert,
#endif
#ifdef PN_ARCH_LING3
    &pn_arch_ling3,
#endif
    NULL
};

const pn_arch *pn_arch_lookup(const char *name) {
    for (int i = 0; g_archs[i]; i++)
        if (!strcmp(g_archs[i]->name, name)) return g_archs[i];
    return NULL;
}

const char *pn_arch_list(void) {
    static char buf[128];
    if (!buf[0]) {
        size_t n = 0;
        for (int i = 0; g_archs[i]; i++)
            n += (size_t)snprintf(buf + n, sizeof buf - n, "%s%s",
                                  n ? ", " : "", g_archs[i]->name);
        if (!n) snprintf(buf, sizeof buf, "none");
    }
    return buf;
}
