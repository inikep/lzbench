#ifndef PMX_H
#define PMX_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Upper bound for the default block size. Zero means overflow. */
size_t pmx_compress_bound(size_t size);

/* Non-overlapping buffers. Threads must be in [1, 256]. Returns bytes
   written or -1 on error, including insufficient capacity. Discard output
   on failure. Zero-length inputs and outputs may have null pointers. */
int64_t pmx_compress(const void *src, size_t size, void *dst, size_t capacity, unsigned threads);
int64_t pmx_decompress(const void *src, size_t size, void *dst, size_t capacity, unsigned threads);

#ifdef __cplusplus
}
#endif
#endif
