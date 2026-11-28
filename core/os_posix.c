/* core/os.h on Linux and macOS: mmap, sysconf, a termios-free terminal, and
 * BSD sockets. This is the file to read for what each call means; os_win.c
 * says the same things to Windows. */
#ifdef __linux__
#define _GNU_SOURCE          /* sched_setaffinity, CPU_SET */
#endif
#include "pinfer.h"
#include "os.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>
#include <signal.h>
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sched.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

/* 64-byte aligned because every scratch buffer is read by vector loads and a
 * misaligned first row costs one split access per pass over it; zeroed because
 * the attention accumulator and the conv carry are both read before they are
 * first written. */
void *pn_alloc(size_t n) {
    void *p = NULL;
    if (n > SIZE_MAX - 63) pn_die("allocation size overflow (%zu)", n);
    size_t aligned = (n + 63) & ~(size_t)63;
    if (posix_memalign(&p, 64, aligned ? aligned : 64)) pn_die("out of memory (%zu)", n);
    memset(p, 0, n);
    return p;
}

/* The kernel already hands out an anonymous page as zeros, on the first
 * touch, so a mapping is zeroed, aligned and lazy all at once; pn_alloc's
 * memset is what commits every page. A context's buffers come from here
 * because most of a KV cache is positions a run never reaches: SmolLM3-3B at
 * the default 8192 zeroed 576 MB of it in 0.27 s before the first token on
 * the desktop (avx2, the commit that added this). The mapping's length sits
 * in the cache line ahead of the buffer, for pn_free_lazy. */
void *pn_alloc_lazy(size_t n) {
    if (n > SIZE_MAX - 64) pn_die("allocation size overflow (%zu)", n);
    size_t len = n + 64;
    void *p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) pn_die("out of memory (%zu)", n);
    *(size_t *)p = len;
    return (char *)p + 64;
}

void pn_free_lazy(void *p) {
    if (!p) return;
    char *base = (char *)p - 64;
    munmap(base, *(size_t *)base);
}

double pn_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* ------------------------------------------------------------ mapping -- */

/* The descriptor can close as soon as the mapping exists: the mapping holds
 * the file by itself. */
void *pn_map_file(const char *path, size_t *size, const char **why) {
    static char msg[256];
    int fd = open(path, O_RDONLY);
    if (fd < 0) { *why = strerror(errno); return NULL; }
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size <= 0) { close(fd); *why = "empty file"; return NULL; }
    if ((uintmax_t)st.st_size > SIZE_MAX) { close(fd); *why = "file is too large to map"; return NULL; }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        snprintf(msg, sizeof msg, "mmap: %s", strerror(errno));
        *why = msg;
        return NULL;
    }
    *size = (size_t)st.st_size;
    return p;
}

void pn_unmap(void *p, size_t n) { munmap(p, n); }

void pn_map_willneed(void *p, size_t n) { madvise(p, n, MADV_WILLNEED); }

/* Without this the kernel reads ahead around every faulting row, filling the
 * page cache with rows no token asked for. */
void pn_map_random(void *p, size_t n) { madvise(p, n, MADV_RANDOM); }

size_t pn_page_size(void) { return (size_t)sysconf(_SC_PAGESIZE); }

/* ---------------------------------------------------------------- cpus -- */

/* Linux exposes the topology: a core is the cpus of one thread_siblings_list,
 * named by the first cpu in it, and it counts once, at the first of its cpus
 * the process may run on. A core_id does not name a core. Linux numbers a
 * device tree's cores from 0 within each cluster, all in package 0 when its
 * cpu-map has no socket node (drivers/base/arch_topology.c, parse_cluster),
 * so (package, core_id) pairs collide on a board of several clusters:
 * libpktito counted 4 of a Snapdragon X Elite's 12 cores that way under
 * Android's 6.12 kernel (its backend/neon-dp/CLIMB.md, 2026-10-25), and an
 * RK3588's clusters of 4, 2 and 2 would count 4. Elsewhere there is nothing
 * to pin to (macOS moves threads between its clusters as it likes and
 * offers no affinity), and pn_os_cores falls back to the online count, which
 * is right for every board without SMT. */
#ifdef __linux__
/* The cpus this process may run on, read once: what `taskset` gave it, which
 * is the user's hand on the pool. Cores outside it are not counted, timed or
 * pinned to, and unpinning returns to it rather than to every cpu. */
static const cpu_set_t *allowed(void) {
    static cpu_set_t set;
    static int have = 0;
    if (!have) {
        if (sched_getaffinity(0, sizeof set, &set) != 0)
            for (int c = 0; c < CPU_SETSIZE; c++) CPU_SET(c, &set);
        have = 1;
    }
    return &set;
}
#endif

#ifdef __linux__
static short g_core_first[4096];   /* cpu -> its core's first cpu + 1; 0 unknown */
#endif

int pn_os_core_cpus(int *cpus, int max) {
#ifdef __linux__
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    long seen[4096]; int first[4096], nseen = 0;
    const cpu_set_t *ok = allowed();
    for (long c = 0; c < n && c < 4096; c++) {
        char path[96];
        int head = -1;
        if (c < CPU_SETSIZE && !CPU_ISSET(c, ok)) continue;
        /* "0-1" or "0,16": the list's first number is its core's first cpu */
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%ld/topology/thread_siblings_list", c);
        FILE *f = fopen(path, "r");
        if (!f) return 0;
        if (fscanf(f, "%d", &head) != 1) { fclose(f); return 0; }
        fclose(f);
        long key = head;
        int dup = 0;
        for (int i = 0; i < nseen; i++) if (seen[i] == key) { dup = 1; g_core_first[c] = (short)(first[i] + 1); break; }
        if (dup) continue;
        if (nseen < max) cpus[nseen] = (int)c;
        g_core_first[c] = (short)(c + 1);
        first[nseen] = (int)c;
        seen[nseen++] = key;
    }
    return nseen;
#else
    (void)cpus; (void)max;
    return 0;
#endif
}

/* macOS: the performance cores. There is no affinity, so core/pool.c cannot
 * keep a worker off an efficiency core or give the one that lands there
 * smaller pieces for long, and a worker there slows every barrier: on an
 * M4 Pro (8 + 4), qwen3.5-4b decoded at 70 / 63 / 61 tok/s on eight threads
 * and 59 / 53 / 54 on nine, prefill 282 / 238 / 236 against 210 / 202 / 204,
 * three interleaved rounds; twelve threads 53 / 45 / 53 (core/SCHED.md).
 * Pieces cut to sixteenths brought nine threads' prefill level with eight
 * and cost eight threads' decode 16%, so this is not a dealing problem. */
int pn_os_cores(void) {
#if defined(__APPLE__)
    int p = 0;
    size_t len = sizeof p;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &p, &len, NULL, 0) == 0 && p > 0) return p;
#endif
    int cpus[4096];
    int n = pn_os_core_cpus(cpus, 4096);
    if (n > 0) return n;
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    return online < 1 ? 1 : (int)online;
}

/* SMT siblings and all: a thread per cpu is the most that can run at once.
 * On Linux what `taskset` allowed, the same set pn_os_core_cpus counts from. */
int pn_os_cpus(void) {
#ifdef __linux__
    int n = CPU_COUNT(allowed());
    if (n > 0) return n;
#endif
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    return online < 1 ? 1 : (int)online;
}

void pn_os_yield(void) { sched_yield(); }

/* Linux has no such level: a process started over ssh is scheduled as one
 * started in a terminal. macOS has QoS classes; none is asked for here, and
 * every Mac number in README was taken without one. */
void pn_os_user_initiated(void) {}

/* Rosetta answers sysctl.proc_translated with 1 in a translated process,
 * and the name is unknown everywhere else. Linux has no such question:
 * FEX, box64 and qemu-user each describe the CPU in their own way, so
 * nothing is said there. */
const char *pn_os_emulated_on(void) {
#if defined(__APPLE__) && defined(__x86_64__)
    int t = 0;
    size_t n = sizeof t;
    if (sysctlbyname("sysctl.proc_translated", &t, &n, NULL, 0) == 0 && t == 1) return "arm64";
#endif
    return NULL;
}

int pn_os_pin_self(int cpu) {
#ifdef __linux__
    cpu_set_t set;
    if (cpu >= 0) { CPU_ZERO(&set); CPU_SET(cpu, &set); }
    else set = *allowed();
    return sched_setaffinity(0, sizeof set, &set) == 0;
#else
    (void)cpu;
    return 0;
#endif
}

/* glibc reads it from the rseq area where the kernel keeps it (2.35 on),
 * or from the vDSO on x86; on an older arm64 libc it is a system call: on
 * the RK3399 (glibc 2.31, kernel 4.4) 134 ns on an A53 and 226 on an A72,
 * about what a clock read costs there, which is why the pool asks it only
 * around the jobs that take milliseconds. */
int pn_os_cpu_now(void) {
#ifdef __linux__
    int c = sched_getcpu();
    return c >= 0 && c < 4096 && g_core_first[c] ? g_core_first[c] - 1 : c;
#else
    return -1;
#endif
}

/* ---------------------------------------------------------------- memory -- */

/* Linux says it in /proc/meminfo. macOS counts pages: free ones, and the
 * inactive, speculative and purgeable ones it reclaims before it swaps,
 * which is the same idea as MemAvailable. */
size_t pn_os_mem_available(void) {
#if defined(__linux__)
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[128];
    unsigned long long kb = 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
    fclose(f);
    return (size_t)(kb * 1024);
#elif defined(__APPLE__)
    vm_statistics64_data_t vm;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &n) != KERN_SUCCESS)
        return 0;
    return ((size_t)vm.free_count + vm.inactive_count + vm.speculative_count
            + vm.purgeable_count) * (size_t)sysconf(_SC_PAGESIZE);
#else
    return 0;
#endif
}

/* ------------------------------------------------------------ terminal -- */

const char *pn_eof_key = "Ctrl-D";

void pn_console_init(void) {}   /* a POSIX terminal already speaks bytes */

int pn_is_tty(int fd) { return isatty(fd); }
int pn_term_ansi(int fd) { return isatty(fd); }   /* every terminal emulator here does */

int pn_term_cols(void) {
    if (!isatty(STDOUT_FILENO)) return 0;
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 20) return ws.ws_col;
    const char *c = getenv("COLUMNS");
    if (c) { int n = atoi(c); if (n > 20) return n; }
    return 80;
}

char *pn_read_line(char *buf, int size) { return fgets(buf, size, stdin); }

/* ------------------------------------------------------------- sockets -- */

int pn_sock_listen(const char *host, int port, int backlog, const char **why) {
    /* A client gone mid-answer is a failed write for the server to notice,
     * not a signal that ends the process. */
    signal(SIGPIPE, SIG_IGN);
    int fd = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    if (fd < 0) { *why = strerror(errno); return -1; }
    /* restart without waiting out TIME_WAIT */
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    sa.sin_addr.s_addr = inet_addr(host);
    if (bind(fd, (struct sockaddr *)&sa, sizeof sa) < 0 || listen(fd, backlog) < 0) {
        *why = strerror(errno);
        close(fd);
        return -1;
    }
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
    return fd;
}

int pn_sock_accept(int ls) {
    int fd = accept(ls, NULL, NULL), one = 1;
    if (fd < 0) return -1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
    return fd;
}

int pn_sock_send(int fd, const char *b, size_t n) {
    ssize_t k;
    while ((k = write(fd, b, n)) < 0 && errno == EINTR) {}
    return (int)k;
}

int pn_sock_recv(int fd, char *b, size_t n) {
    ssize_t k;
    while ((k = read(fd, b, n)) < 0 && errno == EINTR) {}
    return (int)k;
}

int pn_sock_would_block(void) { return errno == EAGAIN || errno == EWOULDBLOCK; }

void pn_sock_blocking(int fd, int send_timeout_s) {
    struct timeval tv = { send_timeout_s, 0 };
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) & ~O_NONBLOCK);
}

void pn_sock_close(int fd) { close(fd); }

void pn_sock_shut_wr(int fd) { shutdown(fd, SHUT_WR); }

int pn_sock_peer_gone(int fd) {
    struct pollfd pf = { fd, POLLIN, 0 };
    if (poll(&pf, 1, 0) <= 0) return 0;
    char c;
    ssize_t k;
    /* readable, so this returns at once even on a blocking socket */
    while ((k = recv(fd, &c, 1, MSG_PEEK)) < 0 && errno == EINTR) {}
    return k == 0 || (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK);
}

int pn_sock_wait(const int *fd, int *ready, int n, int ms) {
    struct pollfd pf[64];
    if (n > 64) n = 64;
    for (int i = 0; i < n; i++) { pf[i].fd = fd[i]; pf[i].events = POLLIN; pf[i].revents = 0; }
    int r = poll(pf, (nfds_t)n, ms);
    for (int i = 0; i < n; i++) ready[i] = r > 0 && pf[i].revents != 0;
    return r > 0 ? r : 0;
}
