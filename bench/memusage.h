/*
 * Peak resident memory of a stretch of code, for --memory:
 * memusage_current() returns the memory in use now and restarts the peak,
 * memusage_peak() returns the highest use since then. Both are in bytes, and
 * -1 where the OS cannot restart the peak (only Linux and macOS can).
 */
#ifndef LZBENCH_MEMUSAGE_H
#define LZBENCH_MEMUSAGE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#include <libproc.h>
#include <mach-o/dyld.h>
#include <malloc/malloc.h>
#include <unistd.h>
// in libSystem, but not declared by the SDK headers
extern "C" int proc_reset_footprint_interval(pid_t pid);
#elif defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#endif

#if defined(__linux__)
static int64_t memusage_status(const char* key)
{
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[128];
    int64_t bytes = -1;
    while (fgets(line, sizeof(line), f))
        if (strncmp(line, key, strlen(key)) == 0) {
            bytes = strtoll(line + strlen(key), NULL, 10) * 1024;
            break;
        }
    fclose(f);
    return bytes;
}
#endif

// Call first in main(). macOS keeps large freed blocks for reuse, which would
// hide what a codec allocates; that is only turned off at startup, so restart.
static void memusage_setup(int argc, char** argv)
{
#if defined(__APPLE__)
    if (getenv("MallocLargeCache")) return;
    for (int i = 1; i < argc; i++)
        if (strcmp(argv[i], "--memory") == 0) {
            char path[4096];
            uint32_t size = sizeof(path);
            setenv("MallocLargeCache", "0", 1);
            if (_NSGetExecutablePath(path, &size) == 0) execv(path, argv);
            perror("--memory: cannot restart, the figures may be too low");
            return;
        }
#else
    (void)argc;
    (void)argv;
#endif
}

static int64_t memusage_current(void)
{
#if defined(__APPLE__)
    // give freed memory back first, or a codec reusing it would seem to need none
    malloc_zone_pressure_relief(NULL, 0);
    struct rusage_info_v4 info;
    if (proc_reset_footprint_interval(getpid()) != 0) return -1;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t*)&info) != 0) return -1;
    return info.ri_phys_footprint;
#elif defined(__linux__)
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
    int fd = open("/proc/self/clear_refs", O_WRONLY);
    if (fd < 0) return -1;
    bool reset = write(fd, "5", 1) == 1; // 5: set VmHWM to the current VmRSS
    close(fd);
    return reset ? memusage_status("VmRSS:") : -1;
#else
    return -1;
#endif
}

static int64_t memusage_peak(void)
{
#if defined(__APPLE__)
    struct rusage_info_v4 info;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t*)&info) != 0) return -1;
    return info.ri_interval_max_phys_footprint;
#elif defined(__linux__)
    return memusage_status("VmHWM:");
#else
    return -1;
#endif
}

#endif // LZBENCH_MEMUSAGE_H
