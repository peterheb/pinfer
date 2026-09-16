/* How much of a file the page cache is actually holding, right now.
 *
 * `tests/membw` was doing duty as the residency check for the big models and
 * it is not one: three `cat` passes over a 2.4 GB file on a 4 GB board left
 * it **51% resident** while `membw` still read 13.75 / 13.29 GB/s, which is
 * this board's "resident" signature exactly. A batch taken there has a 24%
 * spread and looks like a kernel result.
 *
 * This asks the kernel instead. mmap + mincore touches nothing and warms
 * nothing, so it can be read before and after a run without changing it.
 *
 *     ./tests/resident <file> [file...]
 *
 * Under 99% before a window, keep reading the file (and see hazard 9: on a
 * 4 GB board the engine's own anonymous pages go to swap, which this does not
 * see - check `free` for that).
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: tests/resident <file> [file...]\n"); return 1; }
    int rc = 0;
    for (int i = 1; i < argc; i++) {
        int fd = open(argv[i], O_RDONLY);
        if (fd < 0) { perror(argv[i]); rc = 1; continue; }
        struct stat st;
        if (fstat(fd, &st) < 0 || st.st_size <= 0) { perror(argv[i]); close(fd); rc = 1; continue; }
        size_t len = (size_t)st.st_size, ps = (size_t)sysconf(_SC_PAGESIZE);
        size_t np = (len + ps - 1) / ps;
        void *m = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) { perror("mmap"); close(fd); rc = 1; continue; }
        unsigned char *v = malloc(np);
        size_t in = 0;
        if (v && mincore(m, len, v) == 0)
            for (size_t p = 0; p < np; p++) in += (size_t)(v[p] & 1);
        else { perror("mincore"); rc = 1; }
        printf("%-52s %8.1f MB  resident %8.1f MB  %6.2f%%\n",
               argv[i], (double)len / 1e6, (double)in * (double)ps / 1e6,
               100.0 * (double)in / (double)np);
        free(v); munmap(m, len); close(fd);
    }
    return rc;
}
