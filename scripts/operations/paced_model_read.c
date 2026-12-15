/* Linux direct-I/O pacing for explicitly selected model inodes.
 * Load only into the model worker. Metadata and lazy mmap faults remain
 * outside the cap. The intended llama.cpp direct loader handles short reads.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define MAX_TARGETS 256
static struct stat targets[MAX_TARGETS];
static size_t target_count;
static uint64_t rate, total, first, next_report;
static int selected;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static uint64_t now_ns(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (uint64_t)time.tv_sec * 1000000000 + time.tv_nsec;
}

static void reject_settings(void) {
    dprintf(2, "paced-read: invalid file or rate\n");
    _exit(78);
}

static void add_target(const char * path) {
    struct stat target;
    if (!path || !*path || stat(path, &target) || !S_ISREG(target.st_mode))
        reject_settings();
    for (size_t i = 0; i < target_count; ++i)
        if (target.st_dev == targets[i].st_dev && target.st_ino == targets[i].st_ino)
            return;
    if (target_count == MAX_TARGETS)
        reject_settings();
    targets[target_count++] = target;
}

__attribute__((constructor)) static void configure(void) {
    const char * path = getenv("MQ_PACED_READ_FILE");
    const char * list = getenv("MQ_PACED_READ_FILE_LIST");
    const char * limit = getenv("MQ_PACED_READ_MIB");
    if (!path && !list && !limit) return;
    char * end = NULL;
    unsigned long parsed = limit ? strtoul(limit, &end, 10) : 0;
    if ((path == NULL) == (list == NULL) || !limit || !end || *end || parsed < 1 || parsed > 512)
        reject_settings();
    if (path) {
        add_target(path);
    } else {
        FILE * input = fopen(list, "r");
        if (!input)
            reject_settings();
        char * line = NULL;
        size_t length = 0;
        ssize_t count;
        while ((count = getline(&line, &length, input)) >= 0) {
            if (strnlen(line, (size_t)count) != (size_t)count)
                reject_settings();
            if (count && line[count - 1] == '\n')
                line[count - 1] = '\0';
            add_target(line);
        }
        if (ferror(input) || !target_count)
            reject_settings();
        free(line);
        fclose(input);
    }
    rate = parsed * 1048576ULL;
    next_report = 512ULL * 1048576;
}

static int matches(int fd) {
    struct stat st;
    if (!rate || fstat(fd, &st))
        return 0;
    for (size_t i = 0; i < target_count; ++i)
        if (st.st_dev == targets[i].st_dev && st.st_ino == targets[i].st_ino)
            return 1;
    return 0;
}

ssize_t read(int fd, void * buffer, size_t count) {
    if (!matches(fd) || !count) return syscall(SYS_read, fd, buffer, count);
    const int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || !(flags & O_DIRECT)) {
        dprintf(2, "paced-read: unexpected non-direct model read\n");
        _exit(78);
    }
    if (count > 4ULL * 1048576) count = 4ULL * 1048576;
    pthread_mutex_lock(&lock);
    if (!selected) {
        __atomic_store_n(&selected, 1, __ATOMIC_RELAXED);
        first = now_ns();
        dprintf(2, "paced-read: verified O_DIRECT, cap=%llu bytes/s\n", (unsigned long long)rate);
    }
    uint64_t start = now_ns();
    ssize_t result = syscall(SYS_read, fd, buffer, count);
    int saved_errno = errno;
    if (result > 0) {
        uint64_t deadline = start + (uint64_t)result * 1000000000 / rate;
        struct timespec until = {deadline / 1000000000, deadline % 1000000000};
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &until, NULL) == EINTR) {}
        total += result;
        if (total >= next_report) {
            dprintf(2, "paced-read: bytes=%llu elapsed_s=%.3f cap_mib_s=%llu\n",
                    (unsigned long long)total, (now_ns() - first) / 1e9,
                    (unsigned long long)(rate / 1048576));
            next_report += 512ULL * 1048576;
        }
    }
    pthread_mutex_unlock(&lock);
    errno = saved_errno;
    return result;
}

size_t fread(void * buffer, size_t size, size_t count, FILE * stream) {
    if (__atomic_load_n(&selected, __ATOMIC_RELAXED) && matches(fileno(stream))) {
        dprintf(2, "paced-read: model loader fell back to buffered reads\n");
        _exit(78);
    }
    size_t (*real_fread)(void *, size_t, size_t, FILE *) = dlsym(RTLD_NEXT, "fread");
    if (!real_fread) _exit(78);
    return real_fread(buffer, size, count, stream);
}
