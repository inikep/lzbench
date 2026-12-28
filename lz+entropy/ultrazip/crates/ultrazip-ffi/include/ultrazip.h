#ifndef ULTRAZIP_FFI_H
#define ULTRAZIP_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int64_t uz_turbo_compress(
    const uint8_t *inbuf,
    size_t insize,
    uint8_t *outbuf,
    size_t outsize,
    int32_t level,
    size_t seg_mb
);

int64_t uz_turbo_decompress(
    const uint8_t *inbuf,
    size_t insize,
    uint8_t *outbuf,
    size_t outsize,
    int32_t level,
    size_t seg_mb
);

#ifdef __cplusplus
}
#endif

#endif /* ULTRAZIP_FFI_H */
