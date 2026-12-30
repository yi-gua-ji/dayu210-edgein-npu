#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdarg.h>
#include <fcntl.h>
#include <errno.h>
#include <string.h>
#include <sys/ioctl.h>

static int interesting(const char *p) {
    return p && (strstr(p, "dri") || strstr(p, "rknpu") || strstr(p, "sys/") ||
                 strstr(p, "proc/") || strstr(p, "dev/") || strstr(p, ".rknn"));
}
int open(const char *path, int flags, ...) {
    static int (*real)(const char *, int, ...) = NULL;
    if (!real) real = (typeof(real))dlsym(RTLD_NEXT, "open");
    mode_t mode = 0;
    if (flags & O_CREAT) { va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap); }
    int r = real(path, flags, mode); int e = errno;
    if (interesting(path)) fprintf(stderr, "[T] open %s -> %d errno=%d\n", path, r, e);
    return r;
}
int open64(const char *path, int flags, ...) {
    static int (*real)(const char *, int, ...) = NULL;
    if (!real) real = (typeof(real))dlsym(RTLD_NEXT, "open64");
    mode_t mode = 0;
    if (flags & O_CREAT) { va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap); }
    int r = real(path, flags, mode); int e = errno;
    if (interesting(path)) fprintf(stderr, "[T] open64 %s -> %d errno=%d\n", path, r, e);
    return r;
}
int openat(int dirfd, const char *path, int flags, ...) {
    static int (*real)(int, const char *, int, ...) = NULL;
    if (!real) real = (typeof(real))dlsym(RTLD_NEXT, "openat");
    mode_t mode = 0;
    if (flags & O_CREAT) { va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap); }
    int r = real(dirfd, path, flags, mode); int e = errno;
    if (interesting(path)) fprintf(stderr, "[T] openat %s -> %d errno=%d\n", path, r, e);
    return r;
}
int ioctl(int fd, unsigned long req, ...) {
    static int (*real)(int, unsigned long, ...) = NULL;
    if (!real) real = (typeof(real))dlsym(RTLD_NEXT, "ioctl");
    va_list ap; va_start(ap, req); void *arg = va_arg(ap, void *); va_end(ap);
    int r = real(fd, req, arg); int e = errno;
    fprintf(stderr, "[T] ioctl fd=%d req=0x%lx -> %d errno=%d\n", fd, req, r, e);
    return r;
}
