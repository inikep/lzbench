/* SPDX-License-Identifier: MIT
 * C interface to krapfli, an ultra-high-effort Brotli encoder.
 *
 * All functions are thread-safe and keep no state between calls. On an error, *output_size is
 * unchanged.
 */
#ifndef KRAPFLI_H
#define KRAPFLI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KRAPFLI_OK 0
#define KRAPFLI_BAD_ARGUMENT 1
#define KRAPFLI_OUTPUT_TOO_SMALL 2
#define KRAPFLI_INVALID_STREAM 3
#define KRAPFLI_FAILED 4

/* An output size that krapfli_compress never exceeds, or 0 if it would overflow. */
size_t krapfli_compress_bound(size_t input_size);

/* Compress input to a standard Brotli (RFC 7932) stream.
 *
 * *output_size holds the size of the output buffer, and the size of the stream afterward.
 * effort:  1 to 1000; the command-line presets are 1, 5, 10, 100, and 1000
 * lgwin:   largest window size exponent, 10 to 24
 * threads: 1 to 256; the output does not depend on it
 */
int32_t krapfli_compress(const uint8_t *input, size_t input_size, uint8_t *output,
                         size_t *output_size, uint32_t effort, uint32_t lgwin, uint32_t threads);

/* Decompress a Brotli stream. *output_size works as in krapfli_compress. */
int32_t krapfli_decompress(const uint8_t *input, size_t input_size, uint8_t *output,
                           size_t *output_size);

#ifdef __cplusplus
}
#endif

#endif /* KRAPFLI_H */
