/* lzbench-local C interface to zmash, for raw DEFLATE data in memory */
#ifndef ZMASH_FFI_H
#define ZMASH_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Both return the size of the output, or 0 if anything fails: a level that
 * doesn't exist (they go from 0 to 10), too little room or memory, or bad data.
 * The buffers must not overlap. */
size_t zmash_ffi_compress(const uint8_t *in, size_t in_size, uint8_t *out, size_t out_size, int level);
size_t zmash_ffi_decompress(const uint8_t *in, size_t in_size, uint8_t *out, size_t out_size);

#ifdef __cplusplus
}
#endif

#endif /* ZMASH_FFI_H */
