/* SPDX-License-Identifier: Apache-2.0 */
/* In-memory C interface of UltraZip Turbo, Balanced and High. See src/lib.rs. */
#ifndef UZ_LZBENCH_H
#define UZ_LZBENCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UzContext UzContext;

/* tier: 't' Turbo, 'b' Balanced, 'h' High. NULL when an option is out of range. */
UzContext *uz_context_new(uint8_t tier, int32_t level, size_t seg_mb, size_t mem_mb);
void uz_context_free(UzContext *context);

/* Both return the bytes written, or 0 on an error. One call at a time per context. */
int64_t uz_compress(UzContext *context, const uint8_t *input, size_t insize, uint8_t *output, size_t outsize);
int64_t uz_decompress(UzContext *context, const uint8_t *input, size_t insize, uint8_t *output, size_t outsize);

#ifdef __cplusplus
}
#endif

#endif /* UZ_LZBENCH_H */
