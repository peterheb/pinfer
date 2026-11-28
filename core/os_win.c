/* core/os.h on Windows 10 and later, x64 and arm64. Each function does what
 * its twin in os_posix.c does; the comments here are only about where
 * Windows differs. */
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <io.h>
#include <fcntl.h>

#include "pinfer.h"
#include "os.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The C runtime has no aligned allocation that plain free() can release
 * (_aligned_malloc wants _aligned_free), and the tree frees and reallocs
 * these with the plain calls. So Windows gets the runtime's own 16 bytes:
 * no kernel reads these with an aligned load, and kcheck runs on the
 * Windows build to keep it that way. */
void *pn_alloc(size_t n) {
    void *p = calloc(1, n ? n : 1);
    if (!p) pn_die("out of memory (%zu)", n);
    return p;
}

/* VirtualAlloc's pages are zero on first touch and join the working set
 * only then, as an anonymous mmap's do. Committing charges the whole size
 * to the page file up front, which costs no RAM; and the base is on a 64 KB
 * boundary, so no length needs keeping. The runtime's calloc of a block this
 * large was lazy already - SmolLM3-3B's peak working set at -c 8192 was
 * 2043 MB with either, against the 2656 MB RSS of the Linux build's memset
 * on the same desktop - so what Windows gains here is the cache line. */
void *pn_alloc_lazy(size_t n) {
    void *p = VirtualAlloc(NULL, n ? n : 1, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) pn_die("out of memory (%zu)", n);
    return p;
}

void pn_free_lazy(void *p) {
    if (p) VirtualFree(p, 0, MEM_RELEASE);
}

double pn_time_ms(void) {
    static LARGE_INTEGER hz;
    LARGE_INTEGER t;
    if (!hz.QuadPart) QueryPerformanceFrequency(&hz);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e3 / (double)hz.QuadPart;
}

/* ------------------------------------------------------------ mapping -- */

/* A view keeps its file open by itself, so both handles close here. */
void *pn_map_file(const char *path, size_t *size, const char **why) {
    static char msg[64];
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    if (f == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) *why = "No such file or directory";
        else { snprintf(msg, sizeof msg, "cannot open (error %lu)", e); *why = msg; }
        return NULL;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz) || sz.QuadPart <= 0) {
        CloseHandle(f);
        *why = "empty file";
        return NULL;
    }
    if ((uint64_t)sz.QuadPart > SIZE_MAX) {
        CloseHandle(f);
        *why = "file is too large to map";
        return NULL;
    }
    HANDLE m = CreateFileMappingA(f, NULL, PAGE_READONLY, 0, 0, NULL);
    void *p = m ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : NULL;
    DWORD e = GetLastError();
    if (m) CloseHandle(m);
    CloseHandle(f);
    if (!p) { snprintf(msg, sizeof msg, "cannot map (error %lu)", e); *why = msg; return NULL; }
    *size = (size_t)sz.QuadPart;
    return p;
}

void pn_unmap(void *p, size_t n) { (void)n; UnmapViewOfFile(p); }

void pn_map_willneed(void *p, size_t n) {
    WIN32_MEMORY_RANGE_ENTRY r = { p, n };
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0);
}

/* Windows has no access-pattern hint for a mapped view: a fault reads its
 * own fixed cluster around the page. Nothing to say, so nothing is said. */
void pn_map_random(void *p, size_t n) { (void)p; (void)n; }

size_t pn_page_size(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize;
}

/* ---------------------------------------------------------------- cpus -- */

/* One RelationProcessorCore record per core; the lowest bit of its mask
 * that the process may run on (`start /affinity`, the user's hand on the
 * pool) is the core's cpu, and a core with none is not counted. Processor
 * group 0 only, which holds every machine this runs on (a group is up to 64
 * logical processors). */
static signed char g_core_first[64];   /* cpu -> its core's first cpu + 1; 0 unknown */

int pn_os_core_cpus(int *cpus, int max) {
    DWORD_PTR pmask = ~(DWORD_PTR)0, smask;
    GetProcessAffinityMask(GetCurrentProcess(), &pmask, &smask);
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    char *buf = len ? malloc(len) : NULL;
    int cores = 0;
    if (buf && GetLogicalProcessorInformationEx(RelationProcessorCore,
                   (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)buf, &len))
        for (DWORD at = 0; at < len;) {
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *p = (void *)(buf + at);
            KAFFINITY m = p->Processor.GroupMask[0].Mask & (KAFFINITY)pmask;
            at += p->Size;
            if (!m) continue;
            int cpu = 0;
            while (!(m & 1)) { m >>= 1; cpu++; }
            for (int k = cpu; m; m >>= 1, k++) if (m & 1) g_core_first[k] = (signed char)(cpu + 1);
            if (cores < max) cpus[cores] = cpu;
            cores++;
        }
    free(buf);
    return cores;
}

int pn_os_cores(void) {
    int cpus[256];
    int n = pn_os_core_cpus(cpus, 256);
    return n > 0 ? n : 1;
}

/* The logical processors in the process's affinity mask, group 0 as above. */
int pn_os_cpus(void) {
    DWORD_PTR pmask = 0, smask;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &pmask, &smask) || !pmask) return 1;
    int n = 0;
    for (; pmask; pmask &= pmask - 1) n++;
    return n;
}

/* sched_yield's twin: run another ready thread if there is one, else return. */
void pn_os_yield(void) { SwitchToThread(); }

/* Windows gives each thread a Quality of Service level, and by Microsoft's
 * account takes it from a window: a window in focus is High, one visible
 * behind it Medium, one minimized or covered Low, and a process with no
 * window at all (started over ssh, as a service or a scheduled task) gets
 * what its heuristics say.
 * Below High, Windows 11 may keep a thread to the cores it calls efficient.
 * A Snapdragon X Elite (X1E78100) is twelve equal Oryon cores in three
 * clusters of four, and Windows calls the first cluster efficient
 * (EfficiencyClass 0, the other eight 1). Started over ssh, the twelve
 * workers ran on all twelve cores for about 3 s and then on cpus 0-3 alone,
 * three to a core, the other two clusters parked: llama-3.2-3b generated 160
 * tokens at 1.2 tok/s, the 1.2 it reads from the first token when tagged
 * EcoQoS. A process tags itself High by turning off the power throttling of
 * its execution speed, which is all this does: 30.6 tok/s, the workers on
 * every core to the end. Nothing else asked of Windows held: one CPU set per
 * worker read 2.3 tok/s, an ideal processor each 1.3, and a hard pin 19.1
 * and falling, its cores still parked. On a Core 3 304, whose pool is pinned
 * anyway, High took llama-3.2-1b's decode from 41.6 to 44.5 tok/s and
 * gemma-4-e2b's from 19.2 to 20.3 (five rounds each); a Snapdragon 7c read
 * level (core/SCHED.md, 2026-10-26). Started from a terminal on the desktop,
 * in front or behind a browser, the untagged pool kept all twelve cores
 * (42.8 and 42.7 tok/s in front), so the tag is for a process with no
 * window: over ssh, as measured, and presumably as a service, which runs in
 * session 0 too. PN_POOL_QOS=0 leaves the process as it was started, so a
 * later Windows build can be measured without the tag. */
void pn_os_user_initiated(void) {
    PROCESS_POWER_THROTTLING_STATE s = { PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                                         PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0 };
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &s, sizeof s);
}

int pn_os_pin_self(int cpu) {
    DWORD_PTR mask = (DWORD_PTR)1 << cpu, pmask, smask;
    if (cpu < 0 && GetProcessAffinityMask(GetCurrentProcess(), &pmask, &smask)) mask = pmask;
    return SetThreadAffinityMask(GetCurrentThread(), mask) != 0;
}

/* Within group 0, which is the only group pn_os_core_cpus counts. */
int pn_os_cpu_now(void) {
    int c = (int)GetCurrentProcessorNumber();
    return c < 64 && g_core_first[c] ? g_core_first[c] - 1 : c;
}

/* ---------------------------------------------------------------- memory -- */

/* Available physical memory counts the standby list, Windows' page cache. */
size_t pn_os_mem_available(void) {
    MEMORYSTATUSEX ms = { .dwLength = sizeof ms };
    return GlobalMemoryStatusEx(&ms) ? (size_t)ms.ullAvailPhys : 0;
}

/* An x64 process on an arm64 CPU is not WOW64 by the old definition, so
 * IsWow64Process says no; IsWow64Process2 names the native machine either
 * way. It came with Windows 10 1709, and it is looked up rather than linked
 * so the .exe still starts on a Windows older than that. */
const char *pn_os_emulated_on(void) {
#if defined(__x86_64__)
    typedef BOOL (WINAPI *wow64_2)(HANDLE, USHORT *, USHORT *);
    wow64_2 f = (wow64_2)(void (*)(void))GetProcAddress(GetModuleHandleA("kernel32.dll"), "IsWow64Process2");
    USHORT proc, native;
    if (f && f(GetCurrentProcess(), &proc, &native) && native == IMAGE_FILE_MACHINE_ARM64) return "arm64";
#endif
    return NULL;
}

/* ------------------------------------------------------------ terminal -- */

const char *pn_eof_key = "Ctrl-Z";

/* Bytes out as the model wrote them: UTF-8 to the console, no \r added to a
 * pipe, and the color escapes the chat prompt uses switched on. argv and
 * file names arrive as UTF-8 because the manifest linked into the .exe
 * (core/win.manifest) asks for that code page. */
static int vt_ok[2];   /* escape processing took, on stdout and stderr */

void pn_console_init(void) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stderr), _O_BINARY);
    HANDLE h[2] = { GetStdHandle(STD_OUTPUT_HANDLE), GetStdHandle(STD_ERROR_HANDLE) };
    DWORD mode;
    for (int i = 0; i < 2; i++)
        if (GetConsoleMode(h[i], &mode))
            vt_ok[i] = SetConsoleMode(h[i], mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
}

/* A console, asked directly: the runtime's _isatty is also true of NUL and
 * of any other character device. fd 1 and 2 are all the engine asks about. */
static HANDLE std_handle(int fd) {
    return GetStdHandle(fd == 2 ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE);
}

int pn_is_tty(int fd) {
    DWORD mode;
    return (fd == 1 || fd == 2) && GetConsoleMode(std_handle(fd), &mode);
}

/* An old console that refused escape processing would print them as text,
 * so color there is off, as if NO_COLOR were set. */
int pn_term_ansi(int fd) { return pn_is_tty(fd) && vt_ok[fd - 1]; }

int pn_term_cols(void) {
    CONSOLE_SCREEN_BUFFER_INFO ci;
    if (!_isatty(_fileno(stdout))) return 0;
    if (!GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &ci)) return 0;
    int w = ci.srWindow.Right - ci.srWindow.Left + 1;
    return w > 20 ? w : 80;
}

/* A console hands a byte reader its own code page, and even with that set to
 * UTF-8 some hosts drop everything outside ASCII, so a console is read as
 * UTF-16 and converted. A pipe is bytes, as everywhere. */
char *pn_read_line(char *buf, int size) {
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    if (!GetConsoleMode(in, &mode)) return fgets(buf, size, stdin);
    int at = 0;
    wchar_t w[1024];
    DWORD n = 0, keep = 0;          /* a high surrogate held for the next read */
    while (at < size - 8) {
        if (!ReadConsoleW(in, w + keep, 1023 - keep, &n, NULL) || !n) break;
        n += keep;
        if (!at && w[0] == 0x1A) return NULL;          /* Ctrl-Z, Enter */
        keep = (w[n - 1] >= 0xD800 && w[n - 1] <= 0xDBFF);
        int k = WideCharToMultiByte(CP_UTF8, 0, w, (int)(n - keep), buf + at,
                                    size - 1 - at, NULL, NULL);
        if (k <= 0) break;
        at += k;
        if (keep) w[0] = w[n - 1];
        if (buf[at - 1] == '\n') break;
    }
    buf[at] = 0;
    return at ? buf : NULL;
}

/* ------------------------------------------------------------- sockets -- */

/* Winsock hands out SOCKETs, which are pointer-sized; the values fit in an
 * int in practice and INVALID_SOCKET becomes -1 on the way through. It has
 * its own error variable and no signals, so nothing here retries. */

static const char *wsa_error(void) {
    static char m[32];
    snprintf(m, sizeof m, "Winsock error %d", WSAGetLastError());
    return m;
}

int pn_sock_listen(const char *host, int port, int backlog, const char **why) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa)) { *why = "WSAStartup failed"; return -1; }
    SOCKET s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) { *why = wsa_error(); return -1; }
    /* TIME_WAIT does not block a restart here, and SO_REUSEADDR would let a
     * second server share the port silently: ask for it exclusively instead. */
    BOOL one = TRUE;
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&one, sizeof one);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET;
    sa.sin_port = htons((u_short)port);
    sa.sin_addr.s_addr = inet_addr(host);
    if (bind(s, (struct sockaddr *)&sa, sizeof sa) || listen(s, backlog)) {
        *why = wsa_error();
        closesocket(s);
        return -1;
    }
    u_long nb = 1;
    ioctlsocket(s, FIONBIO, &nb);
    return (int)s;
}

int pn_sock_accept(int ls) {
    SOCKET s = accept((SOCKET)ls, NULL, NULL);
    if (s == INVALID_SOCKET) return -1;
    BOOL one = TRUE;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
    u_long nb = 1;
    ioctlsocket(s, FIONBIO, &nb);
    return (int)s;
}

int pn_sock_send(int fd, const char *b, size_t n) {
    return send((SOCKET)fd, b, n > INT_MAX ? INT_MAX : (int)n, 0);
}

int pn_sock_recv(int fd, char *b, size_t n) {
    return recv((SOCKET)fd, b, n > INT_MAX ? INT_MAX : (int)n, 0);
}

int pn_sock_would_block(void) { return WSAGetLastError() == WSAEWOULDBLOCK; }

void pn_sock_blocking(int fd, int send_timeout_s) {
    DWORD ms = (DWORD)send_timeout_s * 1000;     /* a DWORD of ms, not a timeval */
    setsockopt((SOCKET)fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&ms, sizeof ms);
    u_long nb = 0;
    ioctlsocket((SOCKET)fd, FIONBIO, &nb);
}

void pn_sock_close(int fd) { closesocket((SOCKET)fd); }

void pn_sock_shut_wr(int fd) { shutdown((SOCKET)fd, SD_SEND); }

int pn_sock_peer_gone(int fd) {
    WSAPOLLFD pf = { (SOCKET)fd, POLLRDNORM, 0 };
    if (WSAPoll(&pf, 1, 0) <= 0) return 0;
    char c;
    int k = recv((SOCKET)fd, &c, 1, MSG_PEEK);   /* readable: returns at once */
    return k == 0 || (k == SOCKET_ERROR && WSAGetLastError() != WSAEWOULDBLOCK);
}

int pn_sock_wait(const int *fd, int *ready, int n, int ms) {
    WSAPOLLFD pf[64];
    if (n > 64) n = 64;
    for (int i = 0; i < n; i++) { pf[i].fd = (SOCKET)fd[i]; pf[i].events = POLLRDNORM; pf[i].revents = 0; }
    int r = WSAPoll(pf, (ULONG)n, ms);
    for (int i = 0; i < n; i++) ready[i] = r > 0 && pf[i].revents != 0;
    return r > 0 ? r : 0;
}
