/* The core's own event counters, read around a piece of code.
 *
 * A board-only helper for tests/pmu.c and tests/rowhole.c: it opens up to
 * seven of the Arm PMU's events as one group on the calling thread with
 * perf_event_open(2), so the kernel schedules them together and one read
 * returns all of them for the same interval. Counting is user-space only
 * (exclude_kernel), which `kernel.perf_event_paranoid` = 2, the Raspberry Pi
 * OS default, allows without root.
 *
 * The event numbers are the architecture's. 0x01-0x3F are the common events
 * (Arm ARM, "PMU events and event numbers"); the ones each core implements
 * are the ones its PMCEID registers advertise, which Linux lists under
 * /sys/bus/event_source/devices/armv8_cortex_a7x/events. 0x40-0xA0 are Arm's
 * recommended numbers for IMPLEMENTATION DEFINED events, which the A72 and
 * A76 TRMs both adopt; Linux transcribes each core's list in
 * tools/perf/pmu-events/arch/arm64/arm/{cortex-a57-a72,cortex-a76}/ and the
 * numbers in tools/perf/pmu-events/arch/arm64/recommended.json. Neither
 * core documents an event for its hardware prefetcher, so prefetching shows
 * only indirectly: as refills a demand access did not cause (the L2 and
 * L3 counts outrunning L1D_CACHE_REFILL) or as demand refills it removed.
 *
 * The CPU cycle counter (0x11) has its own register on both cores, so a
 * group is 0x11 plus six more. Every other CPU (x86, the A53) gets the two
 * generic hardware events, which is enough for the tool to build and run.
 */
#ifndef PN_TESTS_PMU_H
#define PN_TESTS_PMU_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>

#define PMU_MAX 7

typedef struct { uint16_t ev; const char *name; } pmu_ev;

/* A set is a name and up to seven events, cycles first. */
typedef struct { const char *core, *set; pmu_ev e[PMU_MAX]; } pmu_set;

static const pmu_set pmu_sets[] = {
    /* Cortex-A72 (MIDR part 0xd08): 32 KB 2-way L1D, 32-entry L1 DTLB, the
     * cluster's shared L2 (1 MB 16-way on the Pi 4) and no L3, so an L2
     * refill is a DRAM read; its PMU has no stall events */
    { "a72", "mem", { {0x11, "cycles"}, {0x08, "inst"},
                      {0x40, "l1d_rd"}, {0x42, "l1d_refill_rd"},
                      {0x52, "l2d_refill_rd"}, {0x60, "bus_rd"},
                      {0x4C, "l1d_tlb_refill_rd"} } },
    { "a72", "wr",  { {0x11, "cycles"}, {0x43, "l1d_refill_wr"},
                      {0x46, "l1d_wb_victim"}, {0x50, "l2d_rd"},
                      {0x56, "l2d_wb_victim"}, {0x61, "bus_wr"},
                      {0x74, "ase_spec"} } },
    /* Cortex-A76 (MIDR part 0xd0b): L1D 64 KB 4-way, private L2 512 KB on the
     * Pi 5, the cluster's 2 MB L3 behind it; 0x2A counts reads the L3 did not
     * serve, i.e. DRAM on a single-cluster SoC */
    { "a76", "mem", { {0x11, "cycles"}, {0x08, "inst"},
                      {0x03, "l1d_refill"}, {0x17, "l2d_refill"},
                      {0x2A, "l3d_refill"}, {0x24, "stall_backend"},
                      {0x05, "l1d_tlb_refill"} } },
    { "a76", "more", { {0x11, "cycles"}, {0x04, "l1d"},
                       {0x16, "l2d"}, {0x2B, "l3d"},
                       {0x34, "dtlb_walk"}, {0x19, "bus"},
                       {0x23, "stall_frontend"} } },
    { "a76", "rd",  { {0x11, "cycles"}, {0x42, "l1d_refill_rd"},
                      {0x44, "l1d_refill_inner"}, {0x45, "l1d_refill_outer"},
                      {0x52, "l2d_refill_rd"}, {0x60, "bus_rd"},
                      {0x2D, "l2d_tlb_refill"} } },
};

/* "a72", "a76" or "gen", from MIDR_EL1's part number as Linux exports it */
static inline const char *pmu_core(void) {
    FILE *f = fopen("/sys/devices/system/cpu/cpu0/regs/identification/midr_el1", "r");
    unsigned long long midr = 0;
    if (f) { if (fscanf(f, "%llx", &midr) != 1) midr = 0; fclose(f); }
    unsigned part = (unsigned)(midr >> 4) & 0xfff;
    return part == 0xd08 ? "a72" : part == 0xd0b ? "a76" : "gen";
}

/* The set called `name` for this core; `name` may also be a list of raw
 * event numbers, "0x11,0x03,0x17". NULL when there is no such set. */
static inline int pmu_pick(const char *name, pmu_ev *out) {
    const char *core = pmu_core();
    if (!strcmp(core, "gen")) {
        out[0] = (pmu_ev){0xffff, "cycles"}; out[1] = (pmu_ev){0xfffe, "inst"};
        return 2;
    }
    if (name[0] == '0' && name[1] == 'x') {
        static char names[PMU_MAX][8];
        int n = 0;
        for (const char *p = name; *p && n < PMU_MAX; ) {
            char *e;
            unsigned long v = strtoul(p, &e, 16);
            if (e == p) break;
            snprintf(names[n], sizeof names[n], "r%lx", v);
            out[n] = (pmu_ev){(uint16_t)v, names[n]};
            n++;
            p = *e == ',' ? e + 1 : e;
        }
        return n;
    }
    for (size_t i = 0; i < sizeof pmu_sets / sizeof pmu_sets[0]; i++) {
        if (strcmp(pmu_sets[i].core, core) || strcmp(pmu_sets[i].set, name)) continue;
        int n = 0;
        while (n < PMU_MAX && pmu_sets[i].e[n].name) { out[n] = pmu_sets[i].e[n]; n++; }
        return n;
    }
    return 0;
}

typedef struct { int fd[PMU_MAX], n; } pmu_group;

/* Open the group on the calling thread (any CPU it runs on), disabled. */
static inline int pmu_open(pmu_group *g, const pmu_ev *ev, int n) {
    g->n = 0;
    for (int i = 0; i < n; i++) {
        struct perf_event_attr a;
        memset(&a, 0, sizeof a);
        a.size = sizeof a;
        if (ev[i].ev >= 0xfffe) {
            a.type = PERF_TYPE_HARDWARE;
            a.config = ev[i].ev == 0xffff ? PERF_COUNT_HW_CPU_CYCLES
                                          : PERF_COUNT_HW_INSTRUCTIONS;
        } else {
            a.type = PERF_TYPE_RAW;
            a.config = ev[i].ev;
        }
        a.disabled = i == 0;
        a.exclude_kernel = 1;
        a.exclude_hv = 1;
        a.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED
                      | PERF_FORMAT_TOTAL_TIME_RUNNING;
        int fd = (int)syscall(SYS_perf_event_open, &a, 0, -1,
                              i == 0 ? -1 : g->fd[0], 0);
        if (fd < 0) {
            perror("perf_event_open");
            fprintf(stderr, "event 0x%x (%s): check kernel.perf_event_paranoid <= 2\n",
                    ev[i].ev, ev[i].name);
            for (int j = 0; j < g->n; j++) close(g->fd[j]);
            g->n = 0;
            return -1;
        }
        g->fd[g->n++] = fd;
    }
    return 0;
}

static inline void pmu_start(pmu_group *g) {
    if (!g->n) return;
    ioctl(g->fd[0], PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
    ioctl(g->fd[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
}

/* Stop and add the counts into acc[]. Returns 0 if the group was never
 * scheduled for the whole interval (more events than counters, or another
 * user of the PMU), in which case nothing is added. */
static inline int pmu_stop(pmu_group *g, uint64_t *acc) {
    if (!g->n) return 1;
    ioctl(g->fd[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
    uint64_t buf[3 + PMU_MAX];
    if (read(g->fd[0], buf, sizeof buf) < (ssize_t)(3 * sizeof(uint64_t))) return 0;
    if (buf[0] != (uint64_t)g->n || buf[2] != buf[1]) return 0;
    for (int i = 0; i < g->n; i++) acc[i] += buf[3 + i];
    return 1;
}

static inline void pmu_close(pmu_group *g) {
    for (int i = 0; i < g->n; i++) close(g->fd[i]);
    g->n = 0;
}

#endif
