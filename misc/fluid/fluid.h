/* fluid.h -- lzbench-local header for the FluidCompressor codec (https://github.com/devkancheti4-design/fluidcompressor).
   Cold use: pass mem = NULL, ml = 0. Output buffer for compress: at least n + 32 bytes.
   Both functions return (size_t)-1 on error: out of memory, a corrupt or truncated stream, or n of 4 GB or more. */
#ifndef LZBENCH_FLUID_H
#define LZBENCH_FLUID_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
size_t fluid_compress(const uint8_t *mem, size_t ml, const uint8_t *in, size_t n, uint8_t *out);
size_t fluid_decompress(const uint8_t *mem, size_t ml, const uint8_t *in, size_t len, uint8_t *out, size_t cap);
#ifdef __cplusplus
}
#endif
#endif
