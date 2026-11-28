/* What pinfer asks of the operating system, and nothing else.
 *
 * core/os_posix.c answers on Linux and macOS and core/os_win.c on Windows;
 * the Makefile links exactly one. Read os_posix.c to see what each call
 * means: os_win.c is the same thing said to a different kernel, and nothing
 * above this header can tell which one it got. pn_alloc and pn_time_ms live
 * there too, and are declared in pinfer.h with the other utilities. */
#ifndef PN_OS_H
#define PN_OS_H

#include <stddef.h>

/* A whole file mapped read-only, which is how every weight is reached: the
 * page cache is the only copy. NULL and a reason on failure, so the caller
 * decides whether that is fatal (a model) or not (an adapter). */
void *pn_map_file(const char *path, size_t *size, const char **why);
void  pn_unmap(void *p, size_t n);
void  pn_map_willneed(void *p, size_t n);   /* we will stream it: read ahead */
void  pn_map_random(void *p, size_t n);     /* read a row at a time: don't */
size_t pn_page_size(void);                  /* what a mapping hint rounds to */

int   pn_os_cores(void);        /* physical cores, not SMT siblings */
int   pn_os_cpus(void);         /* every cpu this process may run on: the most -t takes */
void  pn_os_yield(void);        /* give the core to another thread, briefly */
/* Say that this process's threads are work someone is waiting for, so that
 * the OS gives them the cores and clocks it gives a program in the
 * foreground. Windows decides that from a window, and a process with none
 * gets less: over ssh, as measured, and presumably as a service;
 * core/os_win.c says what that cost. Nothing to say elsewhere. */
void  pn_os_user_initiated(void);
/* One cpu number per physical core, the first of each core's SMT siblings,
 * into cpus[0..max); returns how many, or 0 where the OS cannot say or
 * cannot keep a thread on a cpu (macOS), so there is nothing to pin to. */
int   pn_os_core_cpus(int *cpus, int max);
/* Keep the calling thread on cpu `cpu`, or on any cpu again for -1. Returns
 * 0 where the OS offers no such thing. */
int   pn_os_pin_self(int cpu);
/* The core the calling thread is on at this moment, named as
 * pn_os_core_cpus names it (an SMT sibling reads as its core's first cpu),
 * or -1 where the OS will not say (macOS). Only a hint: the thread may be
 * elsewhere by the time the caller reads it, which is why core/pool.c asks
 * before and after. */
int   pn_os_cpu_now(void);
/* Bytes of RAM the system could hand out now without swapping, page cache
 * it would drop included (Linux's MemAvailable); 0 when it will not say. */
size_t pn_os_mem_available(void);
/* The name of the CPU's own architecture when this build runs on it under
 * emulation (Windows' Prism or macOS's Rosetta running the x64 build on an
 * arm64 CPU), so the user can be told a native build exists; NULL when the
 * build is native, or where the OS will not say. */
const char *pn_os_emulated_on(void);

/* The terminal. */
void  pn_console_init(void);    /* bytes in and out untranslated, UTF-8 */
int   pn_is_tty(int fd);        /* fd 1 or 2 is a terminal, not a pipe or file */
int   pn_term_ansi(int fd);     /* ... and one that draws ANSI color escapes */
int   pn_term_cols(void);       /* the width of a terminal on stdout, or 0 */
char *pn_read_line(char *buf, int size);   /* one line of stdin, or NULL at EOF */
extern const char *pn_eof_key;  /* the key that ends input here, "Ctrl-D" */

/* Sockets, as small ints on every system. */
int   pn_sock_listen(const char *host, int port, int backlog, const char **why);
int   pn_sock_accept(int ls);   /* non-blocking, no Nagle; -1 if none waits */
int   pn_sock_send(int fd, const char *b, size_t n);   /* -1: gone or timed out */
int   pn_sock_recv(int fd, char *b, size_t n);         /* -1: see would_block */
int   pn_sock_would_block(void);                       /* after a -1 */
void  pn_sock_blocking(int fd, int send_timeout_s);    /* for the answer */
void  pn_sock_close(int fd);
void  pn_sock_shut_wr(int fd);  /* no more to send: the peer reads an end */
/* The peer has closed its end or reset it: a zero-timeout poll and, when
 * that says readable, a one-byte peek that reads end of stream or an error.
 * Bytes still waiting (a pipelined request) are not a hangup. Nothing is
 * consumed. */
int   pn_sock_peer_gone(int fd);
/* Wait up to `ms` for any of `fd` to be readable; ready[i] says which. */
int   pn_sock_wait(const int *fd, int *ready, int n, int ms);

#endif
