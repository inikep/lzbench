// SPDX-License-Identifier: BSD-3-Clause
/*
 * ZXC - High-performance lossless compression
 *
 * Copyright (c) Bertrand Lebonnois and contributors.
 */

/**
 * @file zxc_decompress.c
 * @brief Block-level decompression: SPL / PAK / RAW decoding with
 *        SIMD-accelerated bit-unpacking and overlapping copies.
 *
 * Like @ref zxc_compress.c, this file is compiled multiple times with
 * @c ZXC_FUNCTION_SUFFIX to produce per-ISA variants.
 */

#include "zxc_build.h"

// Function Multi-Versioning Support
// With ZXC_FUNCTION_SUFFIX defined (e.g. _avx2), rename the entry point AND the
// Huffman decoder this TU consumes. The defines precede zxc_internal.h so the
// header's prototypes get the suffix too, keeping callers and callees matched.
#ifdef ZXC_FUNCTION_SUFFIX
#define ZXC_CAT_IMPL(x, y) x##y
#define ZXC_CAT(x, y) ZXC_CAT_IMPL(x, y)
#define zxc_decompress_chunk_wrapper ZXC_CAT(zxc_decompress_chunk_wrapper, ZXC_FUNCTION_SUFFIX)
#define zxc_decompress_chunk_wrapper_dict \
    ZXC_CAT(zxc_decompress_chunk_wrapper_dict, ZXC_FUNCTION_SUFFIX)
#define zxc_decompress_chunk_wrapper_safe \
    ZXC_CAT(zxc_decompress_chunk_wrapper_safe, ZXC_FUNCTION_SUFFIX)
// ZXC_DISPATCH_ENTROPY: the un-suffixed entry points dispatch per CPU.
#ifndef ZXC_DISPATCH_ENTROPY
#define zxc_huf_decode_section ZXC_CAT(zxc_huf_decode_section, ZXC_FUNCTION_SUFFIX)
#define zxc_huf_decode_section_dict ZXC_CAT(zxc_huf_decode_section_dict, ZXC_FUNCTION_SUFFIX)
#endif
#endif

#include "../../include/zxc_error.h"
#include "zxc_internal.h"

// Never dispatched (universal builds).
#if defined(ZXC_VARIANT_PRIMARY) || !defined(ZXC_LZ_DECODER_DEFAULT)

#if defined(ZXC_USE_NEON64) || defined(ZXC_USE_NEON32) || defined(ZXC_USE_AVX2) || \
    defined(ZXC_USE_AVX512)
/**
 * @brief Periodic pattern masks, `mask[off][i] = i % off`, for off in [2, 31].
 *
 * Rows 0 and 1 stay zero and unused: offset 1 is a byte splat, not a pattern.
 */
static const ZXC_ALIGN(32) uint8_t zxc_overlap_masks32[32][32] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},  // off=0 (unused)
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},  // off=1 (RLE handled separately)
    {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},  // off=2
    {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0,
     1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1},  // off=3
    {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3,
     0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},  // off=4
    {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0,
     1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1},  // off=5
    {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3,
     4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1},  // off=6
    {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1,
     2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3},  // off=7
    {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
     0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7},  // off=8
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6,
     7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4},  // off=9
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5,
     6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1},  // off=10
    {0, 1, 2, 3, 4, 5,  6, 7, 8, 9, 10, 0, 1, 2, 3, 4,
     5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4,  5, 6, 7, 8, 9},  // off=11
    {0, 1, 2, 3, 4, 5, 6,  7,  8, 9, 10, 11, 0, 1, 2, 3,
     4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2,  3,  4, 5, 6, 7},  // off=12
    {0, 1, 2, 3, 4, 5, 6, 7,  8,  9,  10, 11, 12, 0, 1, 2,
     3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0,  1,  2,  3, 4, 5},  // off=13
    {0, 1, 2, 3, 4, 5, 6, 7, 8,  9,  10, 11, 12, 13, 0, 1,
     2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0,  1,  2, 3},  // off=14
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9,  10, 11, 12, 13, 14, 0,
     1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0,  1},  // off=15
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
     0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},  // off=16
    {0,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
     16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,  10, 11, 12, 13, 14},  // off=17
    {0,  1,  2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
     16, 17, 0, 1, 2, 3, 4, 5, 6, 7, 8,  9,  10, 11, 12, 13},  // off=18
    {0,  1,  2,  3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
     16, 17, 18, 0, 1, 2, 3, 4, 5, 6, 7,  8,  9,  10, 11, 12},  // off=19
    {0,  1,  2,  3,  4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 0, 1, 2, 3, 4, 5, 6,  7,  8,  9,  10, 11},  // off=20
    {0,  1,  2,  3,  4,  5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 0, 1, 2, 3, 4, 5,  6,  7,  8,  9,  10},  // off=21
    {0,  1,  2,  3,  4,  5,  6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4,  5,  6,  7,  8,  9},  // off=22
    {0,  1,  2,  3,  4,  5,  6,  7, 8, 9, 10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 0, 1, 2, 3,  4,  5,  6,  7,  8},  // off=23
    {0,  1,  2,  3,  4,  5,  6,  7,  8, 9, 10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 23, 0, 1, 2,  3,  4,  5,  6,  7},  // off=24
    {0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 23, 24, 0, 1,  2,  3,  4,  5,  6},  // off=25
    {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 0,  1,  2,  3,  4,  5},  // off=26
    {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 0,  1,  2,  3,  4},  // off=27
    {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 0,  1,  2,  3},  // off=28
    {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 0,  1,  2},  // off=29
    {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 0,  1},  // off=30
    {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 0}  // off=31
};
#endif

/**
 * @brief Store stride for the 32-byte pattern: `(32 / off) * off`.
 *
 * Past 16 no second period fits, so the stride is the offset itself and each
 * store's tail gets rewritten by the next one.
 */
static const uint8_t zxc_overlap_strides32[32] = {32, 32, 32, 30, 32, 30, 30, 28, 32, 27, 30,
                                                  22, 24, 26, 28, 30, 32, 17, 18, 19, 20, 21,
                                                  22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

/**
 * @brief Copies an @p ml-byte run of period @p off (2..31) with 32-byte stores.
 *
 * Builds the run's first 32 bytes in registers, then stores them
 * repeatedly. Nothing is re-shuffled: advancing by a multiple of @p off keeps
 * the pattern in phase.
 *
 * Replaced a 16-byte form that reloaded the source every iteration, which for
 * offsets of 17 and up straddled two of its own recent stores and stalled on
 * store forwarding - worth up to 7x on periodic data.
 *
 * Reading 32 source bytes touches destination bytes not written yet on the
 * smallest offsets. They are never selected (every mask index is `< off`) and
 * sit inside the @ref ZXC_PAD_SIZE headroom the caller owes.
 *
 * May overshoot up to 31 bytes past @p ml, like the 32-byte copy ladder.
 *
 * @param[out] dst Output cursor; the run source is `dst - off`.
 * @param[in]  off Back-reference distance, in [2, 31].
 * @param[in]  ml  Run length in bytes (>= 1).
 */
// codeql[cpp/unused-static-function] : False positive
static ZXC_ALWAYS_INLINE void zxc_decode_copy_overlap_run32(uint8_t* dst, const uint32_t off,
                                                            const uint64_t ml) {
    const size_t stride = zxc_overlap_strides32[off];
    size_t copied = 0;
    // MSan keeps the shadow of the bytes a shuffle loads but never selects.
    ZXC_MSAN_UNPOISON(dst, 32 - off);
#if defined(ZXC_USE_NEON64)
    uint8x16x2_t tbl;
    tbl.val[0] = vld1q_u8(dst - off);
    tbl.val[1] = vld1q_u8(dst - off + 16);
    const uint8x16_t pat_lo = vqtbl2q_u8(tbl, vld1q_u8(zxc_overlap_masks32[off]));
    const uint8x16_t pat_hi = vqtbl2q_u8(tbl, vld1q_u8(zxc_overlap_masks32[off] + 16));
    do {
        vst1q_u8(dst + copied, pat_lo);
        vst1q_u8(dst + copied + 16, pat_hi);
        copied += stride;
    } while (copied < ml);

#elif defined(ZXC_USE_NEON32)
    // VTBL reaches 8 bytes per lookup from a 4-register (32-byte) table, so the
    // pattern takes four lookups instead of NEON64's two.
    uint8x8x4_t tbl;
    tbl.val[0] = vld1_u8(dst - off);
    tbl.val[1] = vld1_u8(dst - off + 8);
    tbl.val[2] = vld1_u8(dst - off + 16);
    tbl.val[3] = vld1_u8(dst - off + 24);
    const uint8_t* const m = zxc_overlap_masks32[off];
    const uint8x8_t p0 = vtbl4_u8(tbl, vld1_u8(m));
    const uint8x8_t p1 = vtbl4_u8(tbl, vld1_u8(m + 8));
    const uint8x8_t p2 = vtbl4_u8(tbl, vld1_u8(m + 16));
    const uint8x8_t p3 = vtbl4_u8(tbl, vld1_u8(m + 24));
    do {
        vst1_u8(dst + copied, p0);
        vst1_u8(dst + copied + 8, p1);
        vst1_u8(dst + copied + 16, p2);
        vst1_u8(dst + copied + 24, p3);
        copied += stride;
    } while (copied < ml);

#elif defined(ZXC_USE_AVX512) && defined(__AVX512VBMI__) && defined(__AVX512VL__)
    // vpermb indexes all 32 bytes, so the table needs no emulation.
    const __m256i pat =
        _mm256_permutexvar_epi8(_mm256_load_si256((const __m256i*)zxc_overlap_masks32[off]),
                                _mm256_loadu_si256((const __m256i*)(dst - off)));
    do {
        _mm256_storeu_si256((__m256i*)(dst + copied), pat);
        copied += stride;
    } while (copied < ml);

#elif defined(ZXC_USE_AVX2) || defined(ZXC_USE_AVX512)
    // pshufb only reaches 16 bytes per lane, so the 32-byte table is emulated:
    // shuffle both halves, then pick per byte on bit 4 of the index.
    const __m128i t0 = _mm_loadu_si128((const __m128i*)(dst - off));
    const __m128i t1 = _mm_loadu_si128((const __m128i*)(dst - off + 16));
    const __m128i sixteen = _mm_set1_epi8(16);
    const __m128i m_lo = _mm_load_si128((const __m128i*)zxc_overlap_masks32[off]);
    const __m128i m_hi = _mm_load_si128((const __m128i*)(zxc_overlap_masks32[off] + 16));
    const __m128i pat_lo =
        _mm_blendv_epi8(_mm_shuffle_epi8(t0, m_lo),
                        _mm_shuffle_epi8(t1, _mm_sub_epi8(m_lo, sixteen)), _mm_slli_epi16(m_lo, 3));
    const __m128i pat_hi =
        _mm_blendv_epi8(_mm_shuffle_epi8(t0, m_hi),
                        _mm_shuffle_epi8(t1, _mm_sub_epi8(m_hi, sixteen)), _mm_slli_epi16(m_hi, 3));
    do {
        _mm_storeu_si128((__m128i*)(dst + copied), pat_lo);
        _mm_storeu_si128((__m128i*)(dst + copied + 16), pat_hi);
        copied += stride;
    } while (copied < ml);

#else
    // SSE2 (no PSHUFB) and non-SIMD tiers: build the 32-byte pattern with a
    // wrap counter (no per-byte modulo), then store it as two 16-byte halves.
    const uint8_t* src = dst - off;
    uint8_t pat[32];
    uint32_t k = 0;
    for (size_t i = 0; i < 32; i++) {
        pat[i] = src[k];
        if (++k == off) k = 0;
    }
    do {
        zxc_copy16(dst + copied, pat);
        zxc_copy16(dst + copied + 16, pat + 16);
        copied += stride;
    } while (copied < ml);
#endif
}

/**
 * @brief Overlap copy for a run of period @p off (2..31) bounded by @c ml <= 32.
 *
 * Bounded length buys two things over zxc_decode_copy_overlap_run32(): the
 * loop disappears, and the upper 16 bytes are skipped whenever @p ml allows -
 * which is most of the time, SPL matches averaging 7 to 11 bytes here.
 *
 * The lower half never needs the second source register: its mask indices are
 * `i % off` for `i < 16`, hence always below 16. Only the upper half can reach
 * past 15, and only when `off > 16`.
 *
 * Overshoots to 16 or 32 bytes, so the caller owes @ref ZXC_PAD_SIZE of
 * headroom. Reading 32 source bytes is safe because no mask index reaches
 * `dst` (all are `< off`).
 *
 * @param[out] dst Output cursor; the run source is `dst - off`.
 * @param[in]  off Back-reference distance, in [2, 31].
 * @param[in]  ml  Match length, `<= 32`.
 */
// codeql[cpp/unused-static-function] : False positive
static ZXC_ALWAYS_INLINE void zxc_decode_copy_overlap_short(uint8_t* dst, const uint32_t off,
                                                            const uint64_t ml) {
    ZXC_MSAN_UNPOISON(dst, ml > 16 ? 32 - off : (off < 16 ? 16 - off : 0));
#if defined(ZXC_USE_NEON64)
    const uint8x16_t s0 = vld1q_u8(dst - off);
    vst1q_u8(dst, vqtbl1q_u8(s0, vld1q_u8(zxc_overlap_masks32[off])));
    if (UNLIKELY(ml > 16)) {
        uint8x16x2_t tbl;
        tbl.val[0] = s0;
        tbl.val[1] = vld1q_u8(dst - off + 16);
        vst1q_u8(dst + 16, vqtbl2q_u8(tbl, vld1q_u8(zxc_overlap_masks32[off] + 16)));
    }

#elif defined(ZXC_USE_NEON32)
    uint8x8x2_t lo_tbl;
    lo_tbl.val[0] = vld1_u8(dst - off);
    lo_tbl.val[1] = vld1_u8(dst - off + 8);
    const uint8_t* const m = zxc_overlap_masks32[off];
    vst1_u8(dst, vtbl2_u8(lo_tbl, vld1_u8(m)));
    vst1_u8(dst + 8, vtbl2_u8(lo_tbl, vld1_u8(m + 8)));
    if (UNLIKELY(ml > 16)) {
        uint8x8x4_t tbl;
        tbl.val[0] = lo_tbl.val[0];
        tbl.val[1] = lo_tbl.val[1];
        tbl.val[2] = vld1_u8(dst - off + 16);
        tbl.val[3] = vld1_u8(dst - off + 24);
        vst1_u8(dst + 16, vtbl4_u8(tbl, vld1_u8(m + 16)));
        vst1_u8(dst + 24, vtbl4_u8(tbl, vld1_u8(m + 24)));
    }

#elif defined(ZXC_USE_AVX2) || defined(ZXC_USE_AVX512)
    // pshufb reaches 16 bytes, so only the upper half needs two tables: shuffle
    // both and pick per byte on bit 4 of the index.
    const __m128i t0 = _mm_loadu_si128((const __m128i*)(dst - off));
    _mm_storeu_si128(
        (__m128i*)dst,
        _mm_shuffle_epi8(t0, _mm_load_si128((const __m128i*)zxc_overlap_masks32[off])));
    if (UNLIKELY(ml > 16)) {
        const __m128i t1 = _mm_loadu_si128((const __m128i*)(dst - off + 16));
        const __m128i m_hi = _mm_load_si128((const __m128i*)(zxc_overlap_masks32[off] + 16));
        _mm_storeu_si128(
            (__m128i*)(dst + 16),
            _mm_blendv_epi8(_mm_shuffle_epi8(t0, m_hi),
                            _mm_shuffle_epi8(t1, _mm_sub_epi8(m_hi, _mm_set1_epi8(16))),
                            _mm_slli_epi16(m_hi, 3)));
    }

#else
    const uint8_t* src = dst - off;
    const size_t n = (ml > 16) ? 32 : 16;
    uint32_t k = 0;
    for (size_t i = 0; i < n; i++) {
        dst[i] = src[k];
        if (++k == off) k = 0;
    }
#endif
}

/**
 * @brief Fills an @p ml-byte single-byte run (LZ offset == 1) with wild stores.
 *
 * Splats @p byte into a vector register and emits 32-byte chunks, avoiding a
 * libc memset call on the typically short runs of the hot path. Like the other
 * run copiers it may **overshoot** up to 31 bytes past @p ml; the caller must
 * guarantee @ref ZXC_PAD_SIZE bytes of headroom. Falls back to
 * `ZXC_MEMSET` on non-SIMD builds.
 *
 * @param[out] dst  Output cursor.
 * @param[in]  byte Byte value to replicate.
 * @param[in]  ml   Run length in bytes (>= 1).
 */
// codeql[cpp/unused-static-function] : False positive, used in DECODE_MATCH_SAFE/FAST macros
static ZXC_ALWAYS_INLINE void zxc_decode_fill_run(uint8_t* dst, const uint8_t byte,
                                                  const uint64_t ml) {
#if defined(ZXC_USE_AVX2) || defined(ZXC_USE_AVX512)
    const __m256i v = _mm256_set1_epi8((char)byte);
    _mm256_storeu_si256((__m256i*)dst, v);
    if (UNLIKELY(ml > 32)) {
        uint8_t* p = dst;
        const uint8_t* const last = dst + ml - 32;
        do {
            p += 32;
            _mm256_storeu_si256((__m256i*)p, v);
        } while (p < last);
    }
#elif defined(ZXC_USE_SSE2)
    const __m128i v = _mm_set1_epi8((char)byte);
    _mm_storeu_si128((__m128i*)dst, v);
    _mm_storeu_si128((__m128i*)(dst + 16), v);
    if (UNLIKELY(ml > 32)) {
        uint8_t* p = dst;
        const uint8_t* const last = dst + ml - 32;
        do {
            p += 32;
            _mm_storeu_si128((__m128i*)p, v);
            _mm_storeu_si128((__m128i*)(p + 16), v);
        } while (p < last);
    }
#elif defined(ZXC_USE_NEON64) || defined(ZXC_USE_NEON32)
    const uint8x16_t v = vdupq_n_u8(byte);
    vst1q_u8(dst, v);
    vst1q_u8(dst + 16, v);
    if (UNLIKELY(ml > 32)) {
        uint8_t* p = dst;
        const uint8_t* const last = dst + ml - 32;
        do {
            p += 32;
            vst1q_u8(p, v);
            vst1q_u8(p + 16, v);
        } while (p < last);
    }
#else
    ZXC_MEMSET(dst, byte, ml);
#endif
}

// ==========================================================================
// Shared decode macros for the SPL and PAK decoders (fast + safe variants).
// Defined at file scope to avoid four identical copies inside each function.
// They reference the local names l_ptr, d_ptr, d_floor that every call site
// has in scope. #undef-ed at the end of the last consumer.
// ==========================================================================

/**
 * @brief Copies @p len bytes in 32-byte wild chunks (the @ref zxc_copy32 width).
 *
 * Writes at least one chunk and may overshoot @p len by up to 31 bytes, into
 * the caller's @ref ZXC_PAD_SIZE headroom. The tail loop is counted on purpose:
 * a pointer bound costs one more register in the inlined SPL 4x loop, which
 * clang pays by reloading `d_floor` from the stack on every sequence.
 *
 * @param[out] dst Output cursor.
 * @param[in]  src Source, disjoint from @p dst or at least 32 bytes behind it.
 * @param[in]  len Bytes to copy, >= 1.
 */
static ZXC_ALWAYS_INLINE void zxc_wild_copy32(uint8_t* dst, const uint8_t* src, const size_t len) {
    zxc_copy32(dst, src);
    if (UNLIKELY(len > 32)) {
        size_t rem = len - 32;
        dst += 32;
        src += 32;
        while (rem > 32) {
            zxc_copy32(dst, src);
            dst += 32;
            src += 32;
            rem -= 32;
        }
        zxc_copy32(dst, src);
    }
}

/**
 * @brief Copies @p ll literal bytes from @p src to @p dst using 32-byte wild copies.
 *
 * Writes in 32-byte chunks -- the width of @ref zxc_copy32 -- and may
 * **overshoot** by up to 31 bytes past @p ll; the caller must guarantee @p dst
 * has at least @ref ZXC_PAD_SIZE bytes of writable headroom (the unrolled loops
 * and the trailing-literal margins ensure this). Pointers are taken by value and
 * the caller advances its own cursors by @p ll, keeping them in registers on the
 * hot path.
 *
 * @param[out] dst Output cursor. Must not overlap @p src and must have
 *                 @ref ZXC_PAD_SIZE bytes of overshoot headroom.
 * @param[in]  src Literal-stream source. Must not overlap @p dst (RESTRICT).
 * @param[in]  ll  Number of literal bytes to copy.
 */
static ZXC_ALWAYS_INLINE void zxc_decode_copy_literals(uint8_t* RESTRICT dst,
                                                       const uint8_t* RESTRICT src,
                                                       const uint64_t ll) {
    zxc_wild_copy32(dst, src, ll);
}

/**
 * @brief Copies an @p ml-byte LZ match from @c d_ptr-off to @p d_ptr, handling overlap.
 *
 * The source @c d_ptr-off may overlap the destination (the LZ repeat case), so the
 * copy strategy is chosen by back-reference distance:
 *  - @p off >= 32   : 32-byte wild copies (no overlap within a chunk);
 *  - @p off == 1    : single-byte run via @ref zxc_decode_fill_run;
 *  - otherwise 2-31 : pattern-replicating overlap copy.
 *
 * The 32 and 16 below are the widths of @ref zxc_copy32 and @ref zxc_copy16 --
 * a copy may never be wider than the distance it reads back, or it would read
 * bytes it is still writing. They are not @ref ZXC_PAD_SIZE, which measures the
 * overshoot the caller leaves writable and merely happens to equal 32.
 *
 * Like @ref zxc_decode_copy_literals it may **overshoot** up to 31 bytes past
 * @p ml, so @p d_ptr must have @ref ZXC_PAD_SIZE bytes of headroom. @p d_ptr
 * is taken by value; the caller advances its cursor by @p ml.
 *
 * @param[in,out] d_ptr Output cursor; the match source is @c d_ptr-off. Must have
 *                      @ref ZXC_PAD_SIZE bytes of overshoot headroom.
 * @param[in]     off   Resolved (bias-removed) back-reference distance, @c >= 1.
 * @param[in]     ml    Match length in bytes (@c >= ZXC_LZ_MIN_MATCH_LEN).
 */
static ZXC_ALWAYS_INLINE void zxc_decode_copy_match(uint8_t* RESTRICT d_ptr, const uint32_t off,
                                                    const uint64_t ml) {
    const uint8_t* match_src = d_ptr - off;
    if (LIKELY(off >= 32)) {
        zxc_wild_copy32(d_ptr, match_src, ml);
    } else if (off == 1) {
        zxc_decode_fill_run(d_ptr, match_src[0], ml);
    } else {
        zxc_decode_copy_overlap_run32(d_ptr, off, ml);
    }
}

/**
 * @brief Match copy for a length that cannot exceed 32 bytes.
 *
 * @ref zxc_decode_copy_match without its length ladder, which a bounded @p ml
 * makes unreachable. Below 32 a full-width copy would read destination bytes
 * not written yet, hence the overlap form.
 *
 * The 32 is the width of @ref zxc_copy32, not @ref ZXC_PAD_SIZE - they only
 * happen to share a value.
 *
 * @param[in,out] d_ptr Output cursor; match source is @c d_ptr-off. Needs
 *                      @ref ZXC_PAD_SIZE bytes of overshoot headroom.
 * @param[in]     off   Resolved back-reference distance, @c >= 1.
 * @param[in]     ml    Match length, @c <= 32 (caller's obligation).
 */
static ZXC_ALWAYS_INLINE void zxc_decode_copy_match_short(uint8_t* RESTRICT d_ptr,
                                                          const uint32_t off, const uint64_t ml) {
    const uint8_t* match_src = d_ptr - off;
    if (LIKELY(off >= 32)) {
        zxc_copy32(d_ptr, match_src);
    } else if (off == 1) {
        zxc_decode_fill_run(d_ptr, match_src[0], ml);
    } else {
        zxc_decode_copy_overlap_short(d_ptr, off, ml);
    }
}

/**
 * @brief SPL match copy for the 1x loop: bounded form when the ml nibble did not
 *        saturate.
 *
 * The test is exact (the escape always yields more). The 1x loop needs it because
 * its rollback runs between the escape test and the copy; @ref DECODE_SPL_SEQ picks
 * the helper in each arm instead, since the offset check of its SAFE form stops
 * jump threading from folding this test. PAK uses @ref zxc_decode_copy_match
 * directly - its inline ml reaches 259.
 */
static ZXC_ALWAYS_INLINE void zxc_decode_copy_match_spl(uint8_t* RESTRICT d_ptr, const uint32_t off,
                                                        const uint64_t ml) {
    if (LIKELY(ml <= ZXC_SPL_MAX_INLINE_ML)) {
        zxc_decode_copy_match_short(d_ptr, off, ml);
    } else {
        zxc_decode_copy_match(d_ptr, off, ml);
    }
}

/**
 * @brief Exact-size match copy for the tail loops (no overshoot headroom).
 *
 * The tail/remaining-sequence loops validate against @c d_end exactly, so the
 * wild-copy ladder above (which overshoots up to @ref ZXC_PAD_SIZE) is off
 * limits there. For overlapping matches this expands the run by doubling:
 * every ZXC_MEMCPY source range ends at or before its destination start, and
 * nothing is written past @c d_ptr+ml. Since each copied prefix length is a
 * multiple of @p off, the result is byte-identical to the naive per-byte
 * copy, in O(log(ml/off)) calls instead of O(ml) iterations.
 *
 * @param[in,out] d_ptr     Output cursor (match source is @c d_ptr-off).
 * @param[in]     match_src Match source, equal to @c d_ptr-off.
 * @param[in]     off       Back-reference distance, @c >= 1.
 * @param[in]     ml        Match length in bytes.
 */
static ZXC_NOINLINE void zxc_decode_copy_match_exact(uint8_t* d_ptr, const uint8_t* match_src,
                                                     const size_t off, const size_t ml) {
    if (off >= ml) {
        ZXC_MEMCPY(d_ptr, match_src, ml);
    } else if (ml < 16) {
        for (size_t i = 0; i < ml; i++) d_ptr[i] = match_src[i];
    } else {
        size_t n = off;
        ZXC_MEMCPY(d_ptr, match_src, n);
        while (n <= ml - n) {
            ZXC_MEMCPY(d_ptr + n, d_ptr, n);
            n <<= 1;
        }
        ZXC_MEMCPY(d_ptr + n, d_ptr, ml - n);
    }
}

// Match emission only. The literal copy lives in the per-format sequence macros
// because the two formats want different strategies: SPL's inline ll is at most
// 14, so one zxc_copy16 covers it, while PAK's reaches 254 and needs the
// 32-byte ladder.

// SAFE version: rejects a match reaching below d_floor. COPY is the format's
// match-copy helper, so SPL can pass the length-bounded one.
#define DECODE_MATCH_SAFE(ml, off, COPY)                                              \
    do {                                                                              \
        if (UNLIKELY((size_t)(d_ptr - d_floor) < (off))) return ZXC_ERROR_BAD_OFFSET; \
        COPY(d_ptr, off, ml);                                                         \
        d_ptr += ml;                                                                  \
    } while (0)

// FAST version: no offset check. Only reached past d_bounds, where no encodable
// offset can reach below d_floor, so the check above would always pass.
#define DECODE_MATCH_FAST(ml, off, COPY) \
    do {                                 \
        COPY(d_ptr, off, ml);            \
        d_ptr += ml;                     \
    } while (0)

/**
 * @brief True when the SPL offset stream stores 1-byte offsets, 2-byte otherwise.
 *
 * The single definition of the offset width: the stream-size check, the
 * validation span and every read site expand from this, so a bound can never
 * drift from the width actually consumed. A macro rather than a local flag on
 * purpose -- holding one more value live across the decode costs more spills in
 * these register-starved loops than re-reading the header field.
 *
 * References the call site's `gh`, like the DECODE_* macros below.
 */
#define SPL_OFF8 (gh.enc_off == 1)

/**
 * @brief Decodes one SPL sequence of a 4x batch: extracts ll/ml, applies the
 *        varint extensions with their bounds checks, then emits via @p DECODE.
 *
 * Like `DECODE_MATCH_SAFE`, references the call site's local names (e_ptr,
 * e_end, l_ptr, l_end, d_ptr, d_end). @p RESERVE is the sum of the inline
 * (pre-varint) literal lengths of the batch's remaining sequences, so one
 * l_ptr bound covers the whole batch; @p N_REM counts the remaining
 * sequences, reserving their worst-case inline output in the d_ptr bound
 * (0 for the last sequence - the compiler folds the dead terms). @p ON_FAIL
 * is `goto rollback_*` in the state-saving safe variants and
 * `return ZXC_ERROR_OVERFLOW` otherwise.
 */
#define DECODE_SPL_SEQ(LL, ML, OFF, RESERVE, N_REM, DECODE, ON_FAIL)                            \
    do {                                                                                        \
        uint64_t ll = (LL);                                                                     \
        uint64_t ml = (ML);                                                                     \
        if (UNLIKELY(ll == ZXC_TOKEN_LL_MASK)) {                                                \
            ll += zxc_read_varint(&e_ptr, e_end);                                               \
            const uint64_t reserve = (RESERVE);                                                 \
            /* An extended ll eats the batch's destination budget, so reserve                   \
             * this sequence's match and the remaining ones too. ml is still                    \
             * the raw nibble here; an escaped one re-checks itself below. */                   \
            if (UNLIKELY((int64_t)(ll + reserve) > (int64_t)(l_end - l_ptr) ||                  \
                         ll + ml + ZXC_LZ_MIN_MATCH_LEN +                                       \
                                 (N_REM) * ZXC_SPL_MAX_INLINE_OUT_PER_SEQ + ZXC_PAD_SIZE >      \
                             (size_t)(d_end - d_ptr)))                                          \
                ON_FAIL;                                                                        \
            zxc_decode_copy_literals(d_ptr, l_ptr, ll);                                         \
        } else {                                                                                \
            /* ll <= 14 here, so one 16-byte store covers it. */                                \
            zxc_copy16(d_ptr, l_ptr);                                                           \
        }                                                                                       \
        l_ptr += ll;                                                                            \
        d_ptr += ll;                                                                            \
        if (UNLIKELY(ml == ZXC_TOKEN_ML_MASK)) {                                                \
            ml += zxc_read_varint(&e_ptr, e_end);                                               \
            /* d_ptr already carries the literals, hence no `ll +` term here. */                \
            if (UNLIKELY(ml + ZXC_LZ_MIN_MATCH_LEN + (N_REM) * ZXC_SPL_MAX_INLINE_OUT_PER_SEQ + \
                             ZXC_PAD_SIZE >                                                     \
                         (size_t)(d_end - d_ptr)))                                              \
                ON_FAIL;                                                                        \
            ml += ZXC_LZ_MIN_MATCH_LEN;                                                         \
            DECODE(ml, OFF, zxc_decode_copy_match);                                             \
        } else {                                                                                \
            /* Inline nibble: ml <= ZXC_SPL_MAX_INLINE_ML, so no length ladder. */              \
            ml += ZXC_LZ_MIN_MATCH_LEN;                                                         \
            DECODE(ml, OFF, zxc_decode_copy_match_short);                                       \
        }                                                                                       \
    } while (0)

/**
 * @brief One full SPL 4x batch: token word, four offsets (1- or 2-byte form),
 *        four @ref DECODE_SPL_SEQ emissions, sequence-count update.
 *
 * The offsets stay packed in one u64 of 16-bit lanes, 1-byte offsets spread
 * into it, and each sequence extracts its own: four decoded offsets held live
 * cost x86-64 spills.
 */
#define DECODE_SPL_BATCH_4X(DECODE, ON_FAIL)                                                       \
    do {                                                                                           \
        uint32_t tokens = zxc_le32(t_ptr);                                                         \
        t_ptr += sizeof(uint32_t);                                                                 \
        uint64_t offs;                                                                             \
        if (SPL_OFF8) {                                                                            \
            uint64_t x = zxc_le32(o_ptr);                                                          \
            o_ptr += sizeof(uint32_t);                                                             \
            x = (x | (x << 16)) & 0x0000FFFF0000FFFFULL;                                           \
            offs = (x | (x << 8)) & 0x00FF00FF00FF00FFULL;                                         \
        } else {                                                                                   \
            offs = zxc_le64(o_ptr);                                                                \
            o_ptr += sizeof(uint64_t);                                                             \
        }                                                                                          \
        DECODE_SPL_SEQ((tokens & 0x0F0) >> 4, (tokens & 0x00F),                                    \
                       ZXC_LZ_OFFSET_BIAS + (uint32_t)(offs & 0xFFFF),                             \
                       ((tokens >> 12) & 0xF) + ((tokens >> 20) & 0xF) + (tokens >> 28), 3U,       \
                       DECODE, ON_FAIL);                                                           \
        DECODE_SPL_SEQ((tokens & 0x0F000) >> 12, (tokens & 0x00F00) >> 8,                          \
                       ZXC_LZ_OFFSET_BIAS + (uint32_t)((offs >> 16) & 0xFFFF),                     \
                       ((tokens >> 20) & 0xF) + (tokens >> 28), 2U, DECODE, ON_FAIL);              \
        DECODE_SPL_SEQ((tokens & 0x0F00000) >> 20, (tokens & 0x00F0000) >> 16,                     \
                       ZXC_LZ_OFFSET_BIAS + (uint32_t)((offs >> 32) & 0xFFFF), (tokens >> 28), 1U, \
                       DECODE, ON_FAIL);                                                           \
        DECODE_SPL_SEQ((tokens >> 28), (tokens >> 24) & 0x0F,                                      \
                       ZXC_LZ_OFFSET_BIAS + (uint32_t)(offs >> 48), 0, 0U, DECODE, ON_FAIL);       \
        n_seq -= 4;                                                                                \
    } while (0)

/**
 * @brief PAK twin of @ref DECODE_SPL_SEQ, decoding one sequence word @p S
 *        (ll in the top byte, ml bits, 16-bit offset). References the call
 *        site's extras_ptr/extras_end instead of e_ptr/e_end.
 */
#define DECODE_PAK_SEQ(S, RESERVE, N_REM, DECODE, ON_FAIL)                                   \
    do {                                                                                     \
        uint64_t ll = (S) >> ZXC_SEQ_LL_SHIFT;                                               \
        const uint32_t mb = ((S) >> ZXC_SEQ_ML_SHIFT) & ZXC_SEQ_ML_MASK;                     \
        uint64_t ml = mb + ZXC_LZ_MIN_MATCH_LEN;                                             \
        if (UNLIKELY(ll == ZXC_SEQ_LL_MASK)) {                                               \
            ll += zxc_read_varint(&extras_ptr, extras_end);                                  \
            const uint64_t reserve = (RESERVE);                                              \
            /* Same reservation as the SPL twin; PAK's inline ml reaches 259. */             \
            if (UNLIKELY((int64_t)(ll + reserve) > (int64_t)(l_end - l_ptr) ||               \
                         ll + ml + (N_REM) * ZXC_PAK_MAX_INLINE_OUT_PER_SEQ + ZXC_PAD_SIZE > \
                             (size_t)(d_end - d_ptr)))                                       \
                ON_FAIL;                                                                     \
        }                                                                                    \
        if (UNLIKELY(mb == ZXC_SEQ_ML_MASK)) {                                               \
            ml += zxc_read_varint(&extras_ptr, extras_end);                                  \
            if (UNLIKELY(ll + ml + (N_REM) * ZXC_PAK_MAX_INLINE_OUT_PER_SEQ + ZXC_PAD_SIZE > \
                         (size_t)(d_end - d_ptr)))                                           \
                ON_FAIL;                                                                     \
        }                                                                                    \
        const uint32_t off = ((S) & ZXC_SEQ_OFF_MASK) + ZXC_LZ_OFFSET_BIAS;                  \
        /* PAK keeps the ladder: its inline ll reaches 254. */                               \
        zxc_decode_copy_literals(d_ptr, l_ptr, ll);                                          \
        l_ptr += ll;                                                                         \
        d_ptr += ll;                                                                         \
        DECODE(ml, off, zxc_decode_copy_match);                                              \
    } while (0)

/**
 * @brief One full PAK 4x batch. @p PREFETCH is the literal-stream prefetch
 *        statement of the post-threshold FAST loops ((void)0 elsewhere),
 *        placed exactly where the hand-unrolled bodies had it.
 */
#define DECODE_PAK_BATCH_4X(DECODE, ON_FAIL, PREFETCH)                                          \
    do {                                                                                        \
        uint32_t s1 = zxc_le32(seq_ptr);                                                        \
        uint32_t s2 = zxc_le32(seq_ptr + sizeof(uint32_t));                                     \
        uint32_t s3 = zxc_le32(seq_ptr + 2 * sizeof(uint32_t));                                 \
        uint32_t s4 = zxc_le32(seq_ptr + 3 * sizeof(uint32_t));                                 \
        seq_ptr += 4 * sizeof(uint32_t);                                                        \
        PREFETCH;                                                                               \
        DECODE_PAK_SEQ(                                                                         \
            s1, (s2 >> ZXC_SEQ_LL_SHIFT) + (s3 >> ZXC_SEQ_LL_SHIFT) + (s4 >> ZXC_SEQ_LL_SHIFT), \
            3U, DECODE, ON_FAIL);                                                               \
        DECODE_PAK_SEQ(s2, (s3 >> ZXC_SEQ_LL_SHIFT) + (s4 >> ZXC_SEQ_LL_SHIFT), 2U, DECODE,     \
                       ON_FAIL);                                                                \
        DECODE_PAK_SEQ(s3, (s4 >> ZXC_SEQ_LL_SHIFT), 1U, DECODE, ON_FAIL);                      \
        DECODE_PAK_SEQ(s4, 0, 0U, DECODE, ON_FAIL);                                             \
        n_seq -= 4;                                                                             \
    } while (0)

/**
 * @brief Ensures the entropy decode scratch (tok_buffer + pivco_scratch) is
 *        available before decoding an entropy section.
 *
 * Heap contexts defer this scratch to the first entropy section
 * (@ref zxc_cctx_alloc_entropy_scratch allocates it once); static workspaces
 * pre-carve it, making this a no-op. The const cast is sound: every context
 * lives in writable memory (heap allocation or caller workspace) - the
 * decode chain is const only because steady-state decoding never mutates
 * the context.
 *
 * @param[in] ctx  Decompression context (mutated on the first entropy block).
 * @return @ref ZXC_OK, or @ref ZXC_ERROR_MEMORY on allocation failure.
 */
static ZXC_NOINLINE ZXC_COLD int zxc_ensure_entropy_scratch(const zxc_cctx_t* RESTRICT ctx) {
    if (LIKELY(ctx->pivco_scratch)) return ZXC_OK;
    return zxc_cctx_alloc_entropy_scratch((zxc_cctx_t*)(uintptr_t)ctx);
}

static ZXC_NOINLINE ZXC_COLD int zxc_decode_lit_pivco(const zxc_cctx_t* RESTRICT ctx,
                                                      const uint8_t* RESTRICT payload,
                                                      const size_t psize,
                                                      const size_t required_size) {
    const int arc = zxc_ensure_entropy_scratch(ctx);
    if (UNLIKELY(arc != ZXC_OK)) return arc;
    if (UNLIKELY(ctx->lit_buffer_cap < required_size + ZXC_PAD_SIZE ||
                 ctx->pivco_scratch_cap < required_size + ZXC_PIVCO_SCRATCH_PAD))
        return ZXC_ERROR_DST_TOO_SMALL;
    return zxc_huf_decode_section(payload, psize, ctx->lit_buffer, required_size,
                                  ctx->pivco_scratch);
}

#ifdef ZXC_NO_DICT
// No dictionary support: error-returning stand-ins (corrupt input reaches them).
#define zxc_decode_lit_pivco_dict(ctx, payload, psize, required_size) ZXC_ERROR_DICT_REQUIRED
#define zxc_decode_block_spl_entropy_dict(ctx, src, src_size, dst, dst_capacity) \
    ZXC_ERROR_DICT_REQUIRED
#define zxc_decode_block_spl_dict(ctx, src, src_size, dst, dst_capacity) ZXC_ERROR_DICT_REQUIRED
#define zxc_decode_block_pak_dict(ctx, src, src_size, dst, dst_capacity) ZXC_ERROR_DICT_REQUIRED
#else
static ZXC_NOINLINE ZXC_COLD int zxc_decode_lit_pivco_dict(const zxc_cctx_t* RESTRICT ctx,
                                                           const uint8_t* RESTRICT payload,
                                                           const size_t psize,
                                                           const size_t required_size) {
    if (UNLIKELY(!ctx->dict_huf_tree_ok)) return ZXC_ERROR_DICT_REQUIRED;
    const int arc = zxc_ensure_entropy_scratch(ctx);
    if (UNLIKELY(arc != ZXC_OK)) return arc;
    if (UNLIKELY(ctx->lit_buffer_cap < required_size + ZXC_PAD_SIZE ||
                 ctx->pivco_scratch_cap < required_size + ZXC_PIVCO_SCRATCH_PAD))
        return ZXC_ERROR_DST_TOO_SMALL;
    return zxc_huf_decode_section_dict(payload, psize, ctx->lit_buffer, required_size,
                                       &ctx->dict_huf->tree, ctx->pivco_scratch);
}
#endif  // ZXC_NO_DICT

static ZXC_NOINLINE ZXC_COLD int zxc_decode_tok_pivco(const zxc_cctx_t* RESTRICT ctx,
                                                      const uint8_t* RESTRICT payload,
                                                      const size_t psize, const size_t n_tok) {
    // The core accepts n == 0 for literal sections only.
    if (UNLIKELY(n_tok == 0)) return ZXC_ERROR_CORRUPT_DATA;
    const int arc = zxc_ensure_entropy_scratch(ctx);
    if (UNLIKELY(arc != ZXC_OK)) return arc;
    if (UNLIKELY(n_tok + ZXC_PAD_SIZE > ctx->tok_buffer_cap ||
                 n_tok + ZXC_PIVCO_SCRATCH_PAD > ctx->pivco_scratch_cap))
        return ZXC_ERROR_DST_TOO_SMALL;
    return zxc_huf_decode_section(payload, psize, ctx->tok_buffer, n_tok, ctx->pivco_scratch);
}

static ZXC_NOINLINE int zxc_decode_block_spl_entropy(const zxc_cctx_t* RESTRICT ctx,
                                                     const uint8_t* RESTRICT src, size_t src_size,
                                                     uint8_t* RESTRICT dst, size_t dst_capacity);
#ifndef ZXC_NO_DICT
static ZXC_NOINLINE int zxc_decode_block_spl_entropy_dict(const zxc_cctx_t* RESTRICT ctx,
                                                          const uint8_t* RESTRICT src,
                                                          size_t src_size, uint8_t* RESTRICT dst,
                                                          size_t dst_capacity);
#endif  // ZXC_NO_DICT
static ZXC_NOINLINE int zxc_decode_block_spl_entropy_safe(const zxc_cctx_t* RESTRICT ctx,
                                                          const uint8_t* RESTRICT src,
                                                          size_t src_size, uint8_t* RESTRICT dst,
                                                          size_t dst_capacity);

/**
 * @brief First literal position a 4x batch may not start from, for RAW literals.
 *
 * They sit in the payload: a batch may overrun @p l_end into the next sections,
 * never past @p src_end. The caller rejects a final overrun.
 *
 * @param[in] l_ptr   Start of the literals.
 * @param[in] l_end   End of the literals.
 * @param[in] src_end End of the payload.
 * @param[in] take    Literal bytes a batch takes unchecked.
 * @return @p l_end + 1, less when the payload ends too soon; at least @p l_ptr.
 */
static ZXC_ALWAYS_INLINE const uint8_t* zxc_raw_lit_stop(const uint8_t* l_ptr, const uint8_t* l_end,
                                                         const uint8_t* src_end,
                                                         const size_t take) {
    const size_t reach = take + ZXC_PAD_SIZE;  // plus the wild copy
    if ((size_t)(src_end - l_ptr) < reach) return l_ptr;
    const uint8_t* const last = src_end - reach;
    return (last < l_end ? last : l_end) + 1;
}

/**
 * @brief Unified SPL (split streams) block decoder body, shared by the fast,
 *        safe, dictionary and entropy-token variants.
 *
 * Decodes a block in the internal SPL format. The decompressed size is not on
 * the wire: it falls out of walking the sequences. @p safe, @p has_dict and
 * @p tok_entropy must be compile-time constants (0 or 1): the 4x-unrolled
 * loops are duplicated inside @c if(safe)/else branches so each variant keeps
 * single-assignment @c const save pointers, and after constant propagation
 * only one branch survives per wrapper (codegen equivalent to a hand-written
 * pair).
 *
 * The @p tok_entropy dimension keeps the token pointer on a SINGLE provenance
 * per instantiation (in-place @c src tokens vs @c ctx->tok_buffer): the
 * tok_entropy=0 instantiations tail-call their entropy twin right after the
 * header parse when they meet enc_tok == 2.
 *
 * @param[in,out] ctx          Decompression context (dict buffer, scratch).
 * @param[in]     src          Compressed block payload.
 * @param[in]     src_size     Size of @p src in bytes.
 * @param[out]    dst          Destination buffer for decoded bytes.
 * @param[in]     dst_capacity Capacity of @p dst in bytes.
 * @param[in]     safe         Compile-time flag: 1 = strict bounds-checked loop.
 * @param[in]     has_dict     Compile-time flag: 1 = resolve matches against a dict prefix.
 * @param[in]     tok_entropy  Compile-time flag: 1 = tokens are a PivCo section
 *                             decoded into @c ctx->tok_buffer (level 7).
 * @return Bytes written to @p dst on success, or a negative @ref zxc_error_t.
 */
static ZXC_ALWAYS_INLINE int zxc_decode_block_spl_impl(const zxc_cctx_t* RESTRICT ctx,
                                                       const uint8_t* RESTRICT src,
                                                       const size_t src_size, uint8_t* RESTRICT dst,
                                                       const size_t dst_capacity, const int safe,
                                                       const int has_dict, const int tok_entropy) {
    zxc_gnr_header_t gh;

    // Constant 0 when !has_dict, so `d_floor` folds to `dst`.
    const size_t dict_size = has_dict ? ctx->dict_size : 0;
    uint32_t lit_comp;
    uint32_t tok_comp;

    const int hdr_sz = zxc_read_spl_header_and_desc(src, src_size, &gh, &lit_comp, &tok_comp);
    if (UNLIKELY(hdr_sz < 0)) return ZXC_ERROR_BAD_HEADER;

    // Only 0 and 1 are defined widths.
    if (UNLIKELY(gh.enc_off > 1)) return ZXC_ERROR_CORRUPT_DATA;

    // Entropy-coded tokens (level 7): tail-call the dedicated instantiation
    // before any section work - it restarts from the header, so only the parse
    // above is duplicated. Flags are constant per instantiation, so exactly one
    // call survives and t_ptr keeps a single provenance below.
    if (!tok_entropy && UNLIKELY(gh.enc_tok == ZXC_SECTION_ENCODING_HUFFMAN)) {
        if (safe) return zxc_decode_block_spl_entropy_safe(ctx, src, src_size, dst, dst_capacity);
        if (has_dict)
            return zxc_decode_block_spl_entropy_dict(ctx, src, src_size, dst, dst_capacity);
        return zxc_decode_block_spl_entropy(ctx, src, src_size, dst, dst_capacity);
    }

    const uint8_t* p_data = src + (size_t)hdr_sz;
    const uint8_t* p_curr = p_data;

    // --- Literal Stream Setup ---
    const uint8_t* l_ptr;
    const uint8_t* l_end;
    uint8_t* rle_buf = NULL;

    size_t lit_stream_size = lit_comp;
    // Decoded size of an encoded literal section (RAW ignores it).
    const size_t required_size = gh.n_literals;

    if (gh.enc_lit == ZXC_SECTION_ENCODING_HUFFMAN ||
        gh.enc_lit == ZXC_SECTION_ENCODING_HUFFMAN_DICT) {
        if (UNLIKELY(lit_stream_size > (size_t)(src + src_size - p_curr)))
            return ZXC_ERROR_CORRUPT_DATA;
        // Even with n_literals == 0: the table checks live there.
        if (UNLIKELY(required_size > dst_capacity || required_size > SIZE_MAX - ZXC_PAD_SIZE))
            return ZXC_ERROR_DST_TOO_SMALL;
        const int rc = (gh.enc_lit == ZXC_SECTION_ENCODING_HUFFMAN)
                           ? zxc_decode_lit_pivco(ctx, p_curr, lit_stream_size, required_size)
                           : zxc_decode_lit_pivco_dict(ctx, p_curr, lit_stream_size, required_size);
        if (UNLIKELY(rc != ZXC_OK)) return rc;
        l_ptr = ctx->lit_buffer;
        l_end = ctx->lit_buffer + required_size;
    } else if (gh.enc_lit == ZXC_SECTION_ENCODING_RLE) {
        if (required_size > 0) {
            if (UNLIKELY(required_size > dst_capacity || required_size > SIZE_MAX - ZXC_PAD_SIZE))
                return ZXC_ERROR_DST_TOO_SMALL;
            const size_t alloc_size = required_size + ZXC_PAD_SIZE;

            // lit_buffer is pre-allocated to chunk_size + ZXC_PAD_SIZE by
            // zxc_cctx_init (mode == 0).
            if (UNLIKELY(ctx->lit_buffer_cap < alloc_size)) return ZXC_ERROR_DST_TOO_SMALL;

            rle_buf = ctx->lit_buffer;
            if (UNLIKELY(!rle_buf || lit_stream_size > (size_t)(src + src_size - p_curr)))
                return ZXC_ERROR_CORRUPT_DATA;

            const uint8_t* r_ptr = p_curr;
            const uint8_t* r_end = r_ptr + lit_stream_size;
            uint8_t* w_ptr = rle_buf;
            const uint8_t* const w_end = rle_buf + required_size;

            while (r_ptr < r_end && w_ptr < w_end) {
                uint8_t token = *r_ptr++;
                if (LIKELY(!(token & ZXC_LIT_RLE_FLAG))) {
                    // Raw copy (most common path): 32-byte wild copies (zxc_copy32 width)
                    // token is 7-bit (0-127), so len is 1-128 bytes
                    const uint32_t len = (uint32_t)token + 1;
                    if (UNLIKELY(w_ptr + len > w_end || r_ptr + len > r_end))
                        return ZXC_ERROR_CORRUPT_DATA;

                    // Destination has ZXC_PAD_SIZE bytes of safe overrun space.
                    // Source may not - check before wild copy.
                    // Fast path: source holds a full zxc_copy32 read (most common)
                    if (LIKELY(r_ptr + 32 <= r_end)) {
                        // Single copy covers len <= 32 (most tokens)
                        zxc_copy32(w_ptr, r_ptr);

                        if (UNLIKELY(len > 32)) {
                            // Unroll: max len=128, so max 4 copies total. The last
                            // copy is placed to end exactly on len, overlapping the
                            // previous one - unconditional stores beat branches here.
                            if (len <= 64) {
                                zxc_copy32(w_ptr + len - 32, r_ptr + len - 32);
                            } else if (len <= 96) {
                                zxc_copy32(w_ptr + 32, r_ptr + 32);
                                zxc_copy32(w_ptr + len - 32, r_ptr + len - 32);
                            } else {
                                zxc_copy32(w_ptr + 32, r_ptr + 32);
                                zxc_copy32(w_ptr + 64, r_ptr + 64);
                                zxc_copy32(w_ptr + len - 32, r_ptr + len - 32);
                            }
                        }
                    } else {
                        // Near end of source: safe copy (rare cold path)
                        ZXC_MEMCPY(w_ptr, r_ptr, len);
                    }

                    w_ptr += len;
                    r_ptr += len;
                } else {
                    // RLE run: fill with single byte
                    const uint32_t len = (token & ZXC_LIT_LEN_MASK) + ZXC_LIT_RLE_RUN_MIN;
                    if (UNLIKELY(w_ptr + len > w_end || r_ptr >= r_end))
                        return ZXC_ERROR_CORRUPT_DATA;
                    ZXC_MEMSET(w_ptr, *r_ptr++, len);
                    w_ptr += len;
                }
            }
            if (UNLIKELY(w_ptr != w_end || r_ptr != r_end)) return ZXC_ERROR_CORRUPT_DATA;
            l_ptr = rle_buf;
            l_end = rle_buf + required_size;
        } else {
            if (UNLIKELY(lit_stream_size != 0)) return ZXC_ERROR_CORRUPT_DATA;
            l_ptr = p_curr;
            l_end = p_curr;
        }
    } else if (gh.enc_lit == ZXC_SECTION_ENCODING_RAW) {
        if (UNLIKELY(lit_stream_size > (size_t)(src + src_size - p_curr)))
            return ZXC_ERROR_CORRUPT_DATA;
        l_ptr = p_curr;
        l_end = p_curr + lit_stream_size;
    } else {
        return ZXC_ERROR_CORRUPT_DATA;
    }

    p_curr += lit_stream_size;

    // --- Stream Pointers & Validation ---
    // Only the literal and token sizes are on the wire; offsets follow from the
    // sequence count and width, and extras take the payload residue.
    const size_t sz_tokens = tok_comp;
    const uint64_t sz_offsets = SPL_OFF8 ? (uint64_t)gh.n_sequences : (uint64_t)gh.n_sequences * 2;

    const size_t payload_avail = (size_t)(src + src_size - p_data);
    const uint64_t consumed = (uint64_t)lit_stream_size + (uint64_t)sz_tokens + sz_offsets;
    if (UNLIKELY(consumed > (uint64_t)payload_avail)) return ZXC_ERROR_CORRUPT_DATA;
    const size_t sz_extras = payload_avail - (size_t)consumed; /* slack padding included */

    // RAW literals point into the caller's buffer and the wild copy overshoots,
    // so it needs ZXC_BLOCK_LIT_SLACK readable bytes behind it. v7 staged short
    // streams into a padded scratch here; v8 rejects instead. No underflow:
    // lit_stream_size <= consumed <= payload_avail.
    if (UNLIKELY(payload_avail - lit_stream_size < ZXC_BLOCK_LIT_SLACK))
        return ZXC_ERROR_CORRUPT_DATA;

    // Offsets/extras follow the on-disk token SECTION; sz_tokens is its size
    // (== n_sequences when RAW, the Huffman payload size when enc_tok set).
    const uint8_t* o_ptr = p_curr + sz_tokens;
    const uint8_t* e_ptr = o_ptr + (size_t)sz_offsets;
    const uint8_t* const e_end = e_ptr + sz_extras;

    const uint8_t* RESTRICT t_ptr;
    if (!tok_entropy) {
        // enc_tok == 2 was re-routed right after the header parse; any other
        // value would have mis-sized the section descriptors above.
        if (UNLIKELY(gh.enc_tok != 0)) return ZXC_ERROR_CORRUPT_DATA;
        t_ptr = p_curr;
    } else {
        if (UNLIKELY(gh.enc_tok != ZXC_SECTION_ENCODING_HUFFMAN)) return ZXC_ERROR_CORRUPT_DATA;
        const int rc = zxc_decode_tok_pivco(ctx, p_curr, sz_tokens, gh.n_sequences);
        if (UNLIKELY(rc != ZXC_OK)) return rc;
        t_ptr = ctx->tok_buffer;
    }

    uint8_t* d_ptr = dst;
    const uint8_t* const d_end = dst + dst_capacity;
    // Lowest address a match may reach: the dictionary prefix if any, else dst.
    const uint8_t* const d_floor = dst - dict_size;
    // 4x loop margin: four sequences without a varint, the wild-copy overshoot, 4 of safety.
    const size_t d_margin_4x = 4 * ZXC_SPL_MAX_INLINE_OUT_PER_SEQ + ZXC_PAD_SIZE + 4;
    const uint8_t* const d_end_safe = (dst_capacity > d_margin_4x) ? d_end - d_margin_4x : dst;

    // Literal bound of the 4x loops: without a varint a batch takes 4 * 14 = 56
    // bytes unchecked. RAW literals have the rest of the payload behind them, so
    // a batch may start anywhere up to l_end and is checked after the loops.
    const size_t spl_margin_4x = 4 * (ZXC_TOKEN_LL_MASK - 1);  // 56
    const uint8_t* const l_stop_4x =
        (gh.enc_lit == ZXC_SECTION_ENCODING_RAW)
            ? zxc_raw_lit_stop(l_ptr, l_end, src + src_size, spl_margin_4x)
            : ((size_t)(l_end - l_ptr) > spl_margin_4x ? l_end - spl_margin_4x : l_ptr);

    uint32_t n_seq = gh.n_sequences;

    // Offsets only need checking until the output is wider than the widest offset
    // the format can encode (256 for 1-byte offsets, 65536 for 2-byte); past that
    // none can reach below d_floor. A dictionary counts as already written, so a
    // large one puts d_bounds at dst and skips the SAFE loop.
    const size_t off_span = SPL_OFF8 ? (1U << 8) : (1U << 16);
    const size_t span = (dict_size >= off_span) ? 0 : off_span - dict_size;
    const uint8_t* const d_bounds = (span >= dst_capacity) ? d_end : dst + span;

    // --- SAFE Loop: offset validation until d_bounds (4x unroll) ---
    if (safe) {
        // SAFE variant: save per-batch state so overflow can rollback.
        while (n_seq >= 4 && d_ptr < d_end_safe && l_ptr < l_stop_4x && d_ptr < d_bounds) {
            const uint8_t* const t_save = t_ptr;
            const uint8_t* const o_save = o_ptr;
            const uint8_t* const e_save = e_ptr;
            uint8_t* const d_save = d_ptr;
            const uint8_t* const l_save = l_ptr;
            DECODE_SPL_BATCH_4X(DECODE_MATCH_SAFE, goto rollback_safe_4x);
            continue;

        rollback_safe_4x:
            t_ptr = t_save;
            o_ptr = o_save;
            e_ptr = e_save;
            d_ptr = d_save;
            l_ptr = l_save;
            break;
        }
    } else {
        while (n_seq >= 4 && d_ptr < d_end_safe && l_ptr < l_stop_4x && d_ptr < d_bounds) {
            DECODE_SPL_BATCH_4X(DECODE_MATCH_SAFE, return ZXC_ERROR_OVERFLOW);
        }
    }

    // --- FAST Loop: After threshold, no offset validation needed (4x unroll) ---
    if (safe) {
        while (n_seq >= 4 && d_ptr < d_end_safe && l_ptr < l_stop_4x) {
            const uint8_t* const t_save = t_ptr;
            const uint8_t* const o_save = o_ptr;
            const uint8_t* const e_save = e_ptr;
            uint8_t* const d_save = d_ptr;
            const uint8_t* const l_save = l_ptr;
            DECODE_SPL_BATCH_4X(DECODE_MATCH_FAST, goto rollback_fast_4x);
            continue;

        rollback_fast_4x:
            t_ptr = t_save;
            o_ptr = o_save;
            e_ptr = e_save;
            d_ptr = d_save;
            l_ptr = l_save;
            break;
        }
    } else {
        while (n_seq >= 4 && d_ptr < d_end_safe && l_ptr < l_stop_4x) {
            DECODE_SPL_BATCH_4X(DECODE_MATCH_FAST, return ZXC_ERROR_OVERFLOW);
        }
    }

    // Only corrupt input leaves l_ptr past l_end; the loops below rely on it.
    if (UNLIKELY(l_ptr > l_end)) return ZXC_ERROR_CORRUPT_DATA;

    // --- Remaining 1 sequence (Fast Path) ---
    while (n_seq > 0) {
        // Save pointers before reading (in case we need to fall back to Safe Path)
        const uint8_t* t_save = t_ptr;
        const uint8_t* o_save = o_ptr;
        const uint8_t* e_save = e_ptr;

        uint8_t token = *t_ptr++;
        uint64_t ll = token >> ZXC_TOKEN_LIT_BITS;
        uint64_t ml = token & ZXC_TOKEN_ML_MASK;
        uint32_t offset = ZXC_LZ_OFFSET_BIAS;
        if (SPL_OFF8) {
            offset += *o_ptr++;  // 1-byte offset (biased)
        } else {
            offset += zxc_le16(o_ptr);  // 2-byte offset (biased)
            o_ptr += sizeof(uint16_t);
        }

        if (UNLIKELY(ll == ZXC_TOKEN_LL_MASK)) ll += zxc_read_varint(&e_ptr, e_end);
        if (UNLIKELY(ml == ZXC_TOKEN_ML_MASK)) ml += zxc_read_varint(&e_ptr, e_end);
        ml += ZXC_LZ_MIN_MATCH_LEN;

        // Check bounds before wild copies - if too close to end, fall back to Safe Path
        if (UNLIKELY(ll + ml + ZXC_PAD_SIZE > (size_t)(d_end - d_ptr) ||
                     ll > (size_t)(l_end - l_ptr))) {
            t_ptr = t_save;
            o_ptr = o_save;
            e_ptr = e_save;
            break;
        }

        // Unlike the 4x batch the copy cannot sit in the varint branch's else -
        // the rollback above must run first - so re-test ll instead. Exact:
        // the escape leaves ll >= ZXC_TOKEN_LL_MASK.
        if (LIKELY(ll < ZXC_TOKEN_LL_MASK)) {
            zxc_copy16(d_ptr, l_ptr);
        } else {
            zxc_decode_copy_literals(d_ptr, l_ptr, ll);
        }
        l_ptr += ll;
        d_ptr += ll;

        if (UNLIKELY(d_ptr < d_bounds && (size_t)(d_ptr - d_floor) < offset))
            return ZXC_ERROR_BAD_OFFSET;

        // The check above guarantees ll + ml + ZXC_PAD_SIZE bytes of
        // headroom, so the wild-copy ladder (incl. overlap/fill runs) is safe.
        zxc_decode_copy_match_spl(d_ptr, offset, ml);
        d_ptr += ml;
        n_seq--;
    }

    // --- Safe Path for Remaining Sequences ---
    while (n_seq > 0) {
        uint8_t token = *t_ptr++;
        uint64_t ll = token >> ZXC_TOKEN_LIT_BITS;
        uint64_t ml = token & ZXC_TOKEN_ML_MASK;
        uint32_t offset = ZXC_LZ_OFFSET_BIAS;
        if (SPL_OFF8) {
            offset += *o_ptr++;  // 1-byte offset (biased)
        } else {
            offset += zxc_le16(o_ptr);  // 2-byte offset (biased)
            o_ptr += sizeof(uint16_t);
        }

        if (UNLIKELY(ll == ZXC_TOKEN_LL_MASK)) ll += zxc_read_varint(&e_ptr, e_end);
        if (UNLIKELY(ml == ZXC_TOKEN_ML_MASK)) ml += zxc_read_varint(&e_ptr, e_end);
        ml += ZXC_LZ_MIN_MATCH_LEN;

        if (UNLIKELY(ll + ml > (size_t)(d_end - d_ptr) || ll > (size_t)(l_end - l_ptr)))
            return ZXC_ERROR_OVERFLOW;
        ZXC_MEMCPY(d_ptr, l_ptr, ll);
        l_ptr += ll;
        d_ptr += ll;

        if (UNLIKELY((size_t)(d_ptr - d_floor) < offset)) return ZXC_ERROR_BAD_OFFSET;
        const uint8_t* match_src = d_ptr - offset;

        zxc_decode_copy_match_exact(d_ptr, match_src, offset, ml);
        d_ptr += ml;
        n_seq--;
    }

    // --- Trailing Literals ---
    // Copy remaining literals from source stream (literal exhaustion)
    if (UNLIKELY(d_ptr > d_end)) return ZXC_ERROR_OVERFLOW;

    const size_t remaining_literals = (size_t)(l_end - l_ptr);
    if (UNLIKELY(remaining_literals > (size_t)(d_end - d_ptr))) return ZXC_ERROR_OVERFLOW;
    ZXC_MEMCPY(d_ptr, l_ptr, remaining_literals);
    d_ptr += remaining_literals;

    return (int)(d_ptr - dst);
}

/**
 * @brief Unified PAK (packed sequences) block decoder body, shared by the fast, safe
 *        and dictionary variants.
 *
 * Decodes a block in the internal PAK format. The decompressed size is not on
 * the wire: it falls out of walking the sequences. @p safe and @p has_dict must be
 * compile-time constants (0 or 1): the 4x-unrolled loops are duplicated inside
 * @c if(safe)/else branches so each variant keeps single-assignment @c const
 * save pointers, and after constant propagation only one branch survives per
 * wrapper.
 *
 * @param[in,out] ctx          Decompression context (dict buffer, tables).
 * @param[in]     src          Compressed block payload.
 * @param[in]     src_size     Size of @p src in bytes.
 * @param[out]    dst          Destination buffer for decoded bytes.
 * @param[in]     dst_capacity Capacity of @p dst in bytes.
 * @param[in]     safe         Compile-time flag: 1 = strict bounds-checked loop.
 * @param[in]     has_dict     Compile-time flag: 1 = resolve matches against a dict prefix.
 * @return Bytes written to @p dst on success, or a negative @ref zxc_error_t.
 */
static ZXC_ALWAYS_INLINE int zxc_decode_block_pak_impl(const zxc_cctx_t* RESTRICT ctx,
                                                       const uint8_t* RESTRICT src,
                                                       const size_t src_size, uint8_t* RESTRICT dst,
                                                       const size_t dst_capacity, const int safe,
                                                       const int has_dict) {
    zxc_gnr_header_t gh;

    // 0 when !has_dict (safe path) -> folds `d_floor` to `dst`.
    const size_t dict_size = has_dict ? ctx->dict_size : 0;

    if (UNLIKELY(zxc_read_pak_header(src, src_size, &gh) != ZXC_OK)) return ZXC_ERROR_BAD_HEADER;
    if (UNLIKELY(gh.enc_lit != ZXC_SECTION_ENCODING_RAW || gh.enc_tok != 0))
        return ZXC_ERROR_CORRUPT_DATA;

    const uint8_t* const p_data = src + ZXC_PAK_HEADER_BINARY_SIZE;
    const uint8_t* p_curr = p_data;

    // --- Stream Pointers & Validation ---
    // PAK carries no section descriptors: literals are always RAW, the sequence
    // stream is four bytes per sequence, and extras run to the payload end.
    const size_t sz_lit = gh.n_literals;
    const uint64_t sz_seqs = (uint64_t)gh.n_sequences * sizeof(uint32_t);

    const size_t payload_avail = (size_t)(src + src_size - p_data);
    const uint64_t consumed = (uint64_t)sz_lit + sz_seqs;
    if (UNLIKELY(consumed > (uint64_t)payload_avail)) return ZXC_ERROR_CORRUPT_DATA;
    const size_t sz_exts = payload_avail - (size_t)consumed; /* slack padding included */

    // PAK literals are always RAW, so the slack is always load-bearing here.
    // No underflow: sz_lit <= consumed <= payload_avail.
    if (UNLIKELY(payload_avail - sz_lit < ZXC_BLOCK_LIT_SLACK)) return ZXC_ERROR_CORRUPT_DATA;

    const uint8_t* l_ptr = p_curr;
    const uint8_t* l_end = l_ptr + sz_lit;
    p_curr += sz_lit;

    const uint8_t* seq_ptr = p_curr;
    const uint8_t* extras_ptr = p_curr + (size_t)sz_seqs;
    const uint8_t* const extras_end = extras_ptr + sz_exts;

    uint8_t* d_ptr = dst;
    const uint8_t* const d_end = dst + dst_capacity;
    // Lowest address a match may reach: the dictionary prefix if any, else dst.
    const uint8_t* const d_floor = dst - dict_size;
    // 4x loop margin: four sequences of inline output (ll <= 254, ml <= 254 + 5,
    // longer ones escape and check themselves) plus the wild-copy overshoot:
    // 4 x 513 + 32 = 2084, all of ZXC_DECOMPRESS_TAIL_PAD.
    const uint8_t* const d_end_fast =
        (dst_capacity > ZXC_DECOMPRESS_TAIL_PAD) ? d_end - ZXC_DECOMPRESS_TAIL_PAD : dst;

    // Literal bound of the 4x loops: without a varint a batch takes 4 * 254 = 1016
    // bytes unchecked, see the SPL twin.
    const uint8_t* const l_stop_4x =
        zxc_raw_lit_stop(l_ptr, l_end, src + src_size, 4 * (ZXC_SEQ_LL_MASK - 1));

    uint32_t n_seq = gh.n_sequences;

    // Same handover as SPL, but the PAK offset is inline in the sequence word and
    // always 16 bits -- enc_off is not a width here, so the span is fixed.
    const size_t off_span = 1U << 16;
    const size_t span = (dict_size >= off_span) ? 0 : off_span - dict_size;
    const uint8_t* const d_bounds = (span >= dst_capacity) ? d_end : dst + span;

    // --- SAFE loop: validate offsets until d_bounds (4x unroll) ---
    if (safe) {
        // SAFE variant: save per-batch state so an OVERFLOW can rollback and
        // hand over to the 1x loop / Safe Path. Wild writes already committed
        // are deterministically overwritten when the 1x loop replays.
        while (n_seq >= 4 && d_ptr < d_end_fast && l_ptr < l_stop_4x && d_ptr < d_bounds) {
            const uint8_t* const t_save = seq_ptr;
            const uint8_t* const e_save = extras_ptr;
            uint8_t* const d_save = d_ptr;
            const uint8_t* const l_save = l_ptr;
            DECODE_PAK_BATCH_4X(DECODE_MATCH_SAFE, goto rollback_safe_4x, (void)0);
            continue;

        rollback_safe_4x:
            seq_ptr = t_save;
            extras_ptr = e_save;
            d_ptr = d_save;
            l_ptr = l_save;
            break;
        }
    } else {
        while (n_seq >= 4 && d_ptr < d_end_fast && l_ptr < l_stop_4x && d_ptr < d_bounds) {
            DECODE_PAK_BATCH_4X(DECODE_MATCH_SAFE, return ZXC_ERROR_OVERFLOW, (void)0);
        }
    }

    // --- FAST Loop: After threshold, check large margin to avoid individual bounds checks ---
    if (safe) {
        // A rollback above can stop short of d_bounds: offsets still need checking.
        if (d_ptr >= d_bounds) {
            while (n_seq >= 4 && d_ptr < d_end_fast && l_ptr < l_stop_4x) {
                const uint8_t* const t_save = seq_ptr;
                const uint8_t* const e_save = extras_ptr;
                uint8_t* const d_save = d_ptr;
                const uint8_t* const l_save = l_ptr;
                DECODE_PAK_BATCH_4X(DECODE_MATCH_FAST, goto rollback_fast_4x,
                                    ZXC_PREFETCH_READ(l_ptr + ZXC_CACHE_LINE_SIZE));
                continue;

            rollback_fast_4x:
                seq_ptr = t_save;
                extras_ptr = e_save;
                d_ptr = d_save;
                l_ptr = l_save;
                break;
            }
        }
    } else {
        while (n_seq >= 4 && d_ptr < d_end_fast && l_ptr < l_stop_4x) {
            DECODE_PAK_BATCH_4X(DECODE_MATCH_FAST, return ZXC_ERROR_OVERFLOW,
                                ZXC_PREFETCH_READ(l_ptr + ZXC_CACHE_LINE_SIZE));
        }
    }

    // Only corrupt input leaves l_ptr past l_end; the loops below rely on it.
    if (UNLIKELY(l_ptr > l_end)) return ZXC_ERROR_CORRUPT_DATA;

    // --- Remaining 1 sequence (Fast Path) ---
    while (n_seq > 0) {
        // Save state for fallback
        const uint8_t* seq_save = seq_ptr;
        const uint8_t* ext_save = extras_ptr;

        const uint32_t seq = zxc_le32(seq_ptr);
        seq_ptr += sizeof(uint32_t);

        uint64_t ll = seq >> ZXC_SEQ_LL_SHIFT;
        if (UNLIKELY(ll == ZXC_SEQ_LL_MASK)) ll += zxc_read_varint(&extras_ptr, extras_end);

        uint32_t m_bits = (seq >> ZXC_SEQ_ML_SHIFT) & ZXC_SEQ_ML_MASK;
        uint64_t ml = m_bits + ZXC_LZ_MIN_MATCH_LEN;
        if (UNLIKELY(m_bits == ZXC_SEQ_ML_MASK)) ml += zxc_read_varint(&extras_ptr, extras_end);

        // Too close to the end for wild copies: fall back to Safe Path. The
        // literal one reads on into ZXC_BLOCK_LIT_SLACK.
        if (UNLIKELY(ll + ml + ZXC_PAD_SIZE > (size_t)(d_end - d_ptr) ||
                     ll > (size_t)(l_end - l_ptr))) {
            seq_ptr = seq_save;
            extras_ptr = ext_save;
            break;
        }
        uint32_t offset = (seq & ZXC_SEQ_OFF_MASK) + ZXC_LZ_OFFSET_BIAS;

        zxc_decode_copy_literals(d_ptr, l_ptr, ll);
        l_ptr += ll;
        d_ptr += ll;

        if (UNLIKELY(d_ptr < d_bounds && (size_t)(d_ptr - d_floor) < offset))
            return ZXC_ERROR_BAD_OFFSET;

        // The check above guarantees ll + ml + ZXC_PAD_SIZE bytes of
        // headroom, so the wild-copy ladder (incl. overlap/fill runs) is safe.
        zxc_decode_copy_match(d_ptr, offset, ml);
        d_ptr += ml;
        n_seq--;
    }

    // --- Safe Path for Remaining Sequences ---
    while (n_seq > 0) {
        uint32_t seq = zxc_le32(seq_ptr);
        seq_ptr += sizeof(uint32_t);

        uint64_t ll = seq >> ZXC_SEQ_LL_SHIFT;
        if (UNLIKELY(ll == ZXC_SEQ_LL_MASK)) ll += zxc_read_varint(&extras_ptr, extras_end);

        uint32_t m_bits = (seq >> ZXC_SEQ_ML_SHIFT) & ZXC_SEQ_ML_MASK;
        uint64_t ml = m_bits + ZXC_LZ_MIN_MATCH_LEN;
        if (UNLIKELY(m_bits == ZXC_SEQ_ML_MASK)) ml += zxc_read_varint(&extras_ptr, extras_end);
        uint32_t offset = (seq & ZXC_SEQ_OFF_MASK) + ZXC_LZ_OFFSET_BIAS;

        if (UNLIKELY(ll + ml > (size_t)(d_end - d_ptr) || ll > (size_t)(l_end - l_ptr)))
            return ZXC_ERROR_OVERFLOW;
        ZXC_MEMCPY(d_ptr, l_ptr, ll);
        l_ptr += ll;
        d_ptr += ll;

        if (UNLIKELY((size_t)(d_ptr - d_floor) < offset)) return ZXC_ERROR_BAD_OFFSET;
        const uint8_t* match_src = d_ptr - offset;

        zxc_decode_copy_match_exact(d_ptr, match_src, offset, ml);
        d_ptr += ml;
        n_seq--;
    }

    // --- Trailing Literals ---
    // Copy remaining literals from source stream (literal exhaustion)
    if (UNLIKELY(d_ptr > d_end)) return ZXC_ERROR_OVERFLOW;

    const size_t remaining_literals = (size_t)(l_end - l_ptr);
    if (UNLIKELY(remaining_literals > (size_t)(d_end - d_ptr))) return ZXC_ERROR_OVERFLOW;
    ZXC_MEMCPY(d_ptr, l_ptr, remaining_literals);
    d_ptr += remaining_literals;

    return (int)(d_ptr - dst);
}

/**
 * Cold specializations for entropy-coded SPL tokens (level 7). Each wrapper fixes
 * tok_entropy=1 plus one (safe, has_dict) combo as compile-time constants, so the
 * inlined impl is fully specialized and the RAW-token fast path stays untouched.
 */
static ZXC_NOINLINE int zxc_decode_block_spl_entropy(const zxc_cctx_t* RESTRICT ctx,
                                                     const uint8_t* RESTRICT src,
                                                     const size_t src_size, uint8_t* RESTRICT dst,
                                                     const size_t dst_capacity) {
    return zxc_decode_block_spl_impl(ctx, src, src_size, dst, dst_capacity, 0, 0, 1);
}

#ifndef ZXC_NO_DICT
static ZXC_NOINLINE int zxc_decode_block_spl_entropy_dict(const zxc_cctx_t* RESTRICT ctx,
                                                          const uint8_t* RESTRICT src,
                                                          const size_t src_size,
                                                          uint8_t* RESTRICT dst,
                                                          const size_t dst_capacity) {
    return zxc_decode_block_spl_impl(ctx, src, src_size, dst, dst_capacity, 0, 1, 1);
}
#endif  // ZXC_NO_DICT

static ZXC_NOINLINE int zxc_decode_block_spl_entropy_safe(const zxc_cctx_t* RESTRICT ctx,
                                                          const uint8_t* RESTRICT src,
                                                          const size_t src_size,
                                                          uint8_t* RESTRICT dst,
                                                          const size_t dst_capacity) {
    return zxc_decode_block_spl_impl(ctx, src, src_size, dst, dst_capacity, 1, 0, 1);
}

/**
 * @brief Decode a no-dict SPL block (plain, inlinable path).
 *
 * Wrapper over @ref zxc_decode_block_spl_impl with @c safe=0, @c has_dict=0, so
 * the no-dict chunk wrapper inlines it exactly like the dict-free build.
 *
 * @param[in,out] ctx          Decompression context.
 * @param[in]     src          Compressed SPL block payload.
 * @param[in]     src_size     Size of @p src in bytes.
 * @param[out]    dst          Destination buffer.
 * @param[in]     dst_capacity Capacity of @p dst in bytes.
 * @return Bytes written on success, or a negative @ref zxc_error_t.
 */
static int zxc_decode_block_spl(const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                const size_t src_size, uint8_t* RESTRICT dst,
                                const size_t dst_capacity) {
    return zxc_decode_block_spl_impl(ctx, src, src_size, dst, dst_capacity, 0, 0, 0);
}

/**
 * @brief Decode a no-dict PAK block (plain, inlinable path).
 *
 * Wrapper over @ref zxc_decode_block_pak_impl with @c safe=0, @c has_dict=0.
 *
 * @param[in,out] ctx          Decompression context.
 * @param[in]     src          Compressed PAK block payload.
 * @param[in]     src_size     Size of @p src in bytes.
 * @param[out]    dst          Destination buffer.
 * @param[in]     dst_capacity Capacity of @p dst in bytes.
 * @return Bytes written on success, or a negative @ref zxc_error_t.
 */
static int zxc_decode_block_pak(const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                const size_t src_size, uint8_t* RESTRICT dst,
                                const size_t dst_capacity) {
    return zxc_decode_block_pak_impl(ctx, src, src_size, dst, dst_capacity, 0, 0);
}

#ifndef ZXC_NO_DICT
/**
 * @brief Decode a SPL block against a dictionary prefix (cold path).
 *
 * Wrapper over @ref zxc_decode_block_spl_impl with @c safe=0, @c has_dict=1.
 * NOINLINE: only reached on the cold dict path (@ref zxc_decompress_chunk_wrapper_dict),
 * so it never loads into I-cache on a no-dict stream.
 *
 * @param[in,out] ctx          Decompression context (dict prefix in its buffer).
 * @param[in]     src          Compressed SPL block payload.
 * @param[in]     src_size     Size of @p src in bytes.
 * @param[out]    dst          Destination buffer.
 * @param[in]     dst_capacity Capacity of @p dst in bytes.
 * @return Bytes written on success, or a negative @ref zxc_error_t.
 */
static ZXC_NOINLINE int zxc_decode_block_spl_dict(const zxc_cctx_t* RESTRICT ctx,
                                                  const uint8_t* RESTRICT src,
                                                  const size_t src_size, uint8_t* RESTRICT dst,
                                                  const size_t dst_capacity) {
    return zxc_decode_block_spl_impl(ctx, src, src_size, dst, dst_capacity, 0, 1, 0);
}
#endif  // ZXC_NO_DICT

#ifndef ZXC_NO_DICT
/**
 * @brief Decode a PAK block against a dictionary prefix (cold path).
 *
 * Wrapper over @ref zxc_decode_block_pak_impl with @c safe=0, @c has_dict=1
 * (NOINLINE; see @ref zxc_decode_block_spl_dict).
 *
 * @param[in,out] ctx          Decompression context (dict prefix in its buffer).
 * @param[in]     src          Compressed PAK block payload.
 * @param[in]     src_size     Size of @p src in bytes.
 * @param[out]    dst          Destination buffer.
 * @param[in]     dst_capacity Capacity of @p dst in bytes.
 * @return Bytes written on success, or a negative @ref zxc_error_t.
 */
static ZXC_NOINLINE int zxc_decode_block_pak_dict(const zxc_cctx_t* RESTRICT ctx,
                                                  const uint8_t* RESTRICT src,
                                                  const size_t src_size, uint8_t* RESTRICT dst,
                                                  const size_t dst_capacity) {
    return zxc_decode_block_pak_impl(ctx, src, src_size, dst, dst_capacity, 0, 1);
}
#endif  // ZXC_NO_DICT

/**
 * @brief Decode a SPL block with the strict-tail safe loop (no wild copies).
 *
 * Wrapper over @ref zxc_decode_block_spl_impl with @c safe=1, @c has_dict=0.
 * The safe path never carries a dict (block_safe routes dict inputs to the
 * bounce path), so @c has_dict=0 folds the dead dict handling.
 *
 * @param[in,out] ctx          Decompression context.
 * @param[in]     src          Compressed SPL block payload.
 * @param[in]     src_size     Size of @p src in bytes.
 * @param[out]    dst          Destination buffer (capacity == exact decoded size).
 * @param[in]     dst_capacity Capacity of @p dst in bytes.
 * @return Bytes written on success, or a negative @ref zxc_error_t.
 */
static ZXC_NOINLINE int zxc_decode_block_spl_safe(const zxc_cctx_t* RESTRICT ctx,
                                                  const uint8_t* RESTRICT src,
                                                  const size_t src_size, uint8_t* RESTRICT dst,
                                                  const size_t dst_capacity) {
    return zxc_decode_block_spl_impl(ctx, src, src_size, dst, dst_capacity, 1, 0, 0);
}

/**
 * @brief Decode a PAK block with the strict-tail safe loop (no wild copies).
 *
 * Wrapper over @ref zxc_decode_block_pak_impl with @c safe=1, @c has_dict=0
 * (the strict-tail safe path never carries a dict; see
 * @ref zxc_decode_block_spl_safe).
 *
 * @param[in,out] ctx          Decompression context.
 * @param[in]     src          Compressed PAK block payload.
 * @param[in]     src_size     Size of @p src in bytes.
 * @param[out]    dst          Destination buffer (capacity == exact decoded size).
 * @param[in]     dst_capacity Capacity of @p dst in bytes.
 * @return Bytes written on success, or a negative @ref zxc_error_t.
 */
static ZXC_NOINLINE int zxc_decode_block_pak_safe(const zxc_cctx_t* RESTRICT ctx,
                                                  const uint8_t* RESTRICT src,
                                                  const size_t src_size, uint8_t* RESTRICT dst,
                                                  const size_t dst_capacity) {
    return zxc_decode_block_pak_impl(ctx, src, src_size, dst, dst_capacity, 1, 0);
}

#undef DECODE_PAK_BATCH_4X
#undef DECODE_PAK_SEQ
#undef DECODE_SPL_BATCH_4X
#undef DECODE_SPL_SEQ
#undef DECODE_MATCH_FAST
#undef SPL_OFF8
#undef DECODE_MATCH_SAFE

/**
 * @brief Shared chunk-decode body: validates the header, decodes, then verifies the
 *        optional checksum.
 *
 * @p has_dict and @p safe are compile-time constants: the no-dict instantiation
 * folds the SPL/PAK selection to the plain (inlinable) decoders, so
 * @ref zxc_decompress_chunk_wrapper carries no dict code and matches the
 * dict-free build; the dict and safe instantiations call the NOINLINE @c _dict
 * / @c _safe decoders (the strict-tail safe path never carries a dict).
 *
 * @param[in,out] ctx       Decompression context.
 * @param[in]     src       Compressed block (header + payload + optional checksum).
 * @param[in]     src_sz    Size of @p src in bytes.
 * @param[out]    dst       Destination buffer for the decoded block.
 * @param[in]     dst_cap   Capacity of @p dst in bytes.
 * @param[in]     block_index Frame position of the block: the checksum seed.
 * @param[in]     has_dict  Compile-time flag: 1 = dictionary-aware decoders.
 * @param[in]     safe      Compile-time flag: 1 = strict-tail safe decoders.
 * @return Bytes written on success, or a negative @ref zxc_error_t.
 */
static ZXC_ALWAYS_INLINE int zxc_decompress_chunk_wrapper_body(
    const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src, const size_t src_sz,
    uint8_t* RESTRICT dst, const size_t dst_cap, const uint64_t block_index, const int has_dict,
    const int safe) {
    if (UNLIKELY(src_sz < ZXC_BLOCK_HEADER_SIZE)) return ZXC_ERROR_SRC_TOO_SMALL;
    if (UNLIKELY(!zxc_block_header_ok(src))) return ZXC_ERROR_BAD_HEADER;

    const uint8_t type = src[0];
    const uint32_t comp_sz = zxc_le32(src + 3);
    const int has_checksum = ctx->checksum_enabled;

    // A block never compresses past its own content size
    if (UNLIKELY((uint64_t)comp_sz > (uint64_t)ctx->chunk_size)) return ZXC_ERROR_BAD_BLOCK_SIZE;

    // Check bounds: Header + Body + Checksum(if any)
    const size_t expected_sz =
        (size_t)ZXC_BLOCK_HEADER_SIZE + comp_sz + (has_checksum ? ZXC_BLOCK_CHECKSUM_SIZE : 0);
    if (UNLIKELY(src_sz < expected_sz)) return ZXC_ERROR_SRC_TOO_SMALL;

    const uint8_t* data = src + ZXC_BLOCK_HEADER_SIZE;

    int decoded_sz = ZXC_ERROR_BAD_BLOCK_TYPE;

    switch (type) {
        case ZXC_BLOCK_SPL:
            decoded_sz = safe       ? zxc_decode_block_spl_safe(ctx, data, comp_sz, dst, dst_cap)
                         : has_dict ? zxc_decode_block_spl_dict(ctx, data, comp_sz, dst, dst_cap)
                                    : zxc_decode_block_spl(ctx, data, comp_sz, dst, dst_cap);
            break;
        case ZXC_BLOCK_PAK:
            decoded_sz = safe       ? zxc_decode_block_pak_safe(ctx, data, comp_sz, dst, dst_cap)
                         : has_dict ? zxc_decode_block_pak_dict(ctx, data, comp_sz, dst, dst_cap)
                                    : zxc_decode_block_pak(ctx, data, comp_sz, dst, dst_cap);
            break;
        case ZXC_BLOCK_RAW:
            // For RAW blocks, comp_sz == raw_sz (uncompressed data stored as-is)
            if (UNLIKELY(comp_sz > dst_cap)) return ZXC_ERROR_DST_TOO_SMALL;
            ZXC_MEMCPY(dst, data, comp_sz);
            decoded_sz = (int)comp_sz;
            break;
        case ZXC_BLOCK_EOF:
            // EOF should be handled by the dispatcher, not here
            return ZXC_ERROR_CORRUPT_DATA;
        default:
            return ZXC_ERROR_BAD_BLOCK_TYPE;
    }

    // dst_cap includes the wild-copy margin: bound the block itself
    if (UNLIKELY(decoded_sz > 0 && (size_t)decoded_sz > ctx->chunk_size))
        return ZXC_ERROR_BAD_BLOCK_SIZE;

    if (has_checksum && LIKELY(decoded_sz >= 0)) {
        const uint32_t stored = zxc_le32(data + comp_sz);
        if (UNLIKELY(stored !=
                     zxc_checksum(dst, (size_t)decoded_sz, block_index, ZXC_CHECKSUM_RAPIDHASH)))
            return ZXC_ERROR_BAD_CHECKSUM;
    }

    return decoded_sz;
}

/**
 * @brief Public no-dict chunk decoder (decompression hot path).
 *
 * Inlines the plain SPL/PAK decoders via @ref zxc_decompress_chunk_wrapper_body
 * with @c has_dict=0, so it carries no dict code and matches the dict-free build.
 */
// cppcheck-suppress unusedFunction
int zxc_decompress_chunk_wrapper(const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                 const size_t src_sz, uint8_t* RESTRICT dst, const size_t dst_cap,
                                 const uint64_t block_index) {
    return zxc_decompress_chunk_wrapper_body(ctx, src, src_sz, dst, dst_cap, block_index, 0, 0);
}

#ifndef ZXC_NO_DICT
/**
 * @brief Public dictionary chunk decoder.
 *
 * Routes through @ref zxc_decompress_chunk_wrapper_body with @c has_dict=1,
 * which calls the NOINLINE @c _dict decoders (slower: dict back-refs read the
 * prepended dictionary). Used only when @c ctx->dict_size != 0.
 *
 * @param[in,out] ctx     Decompression context (dict prefix in its buffer).
 * @param[in]     src     Compressed block bytes.
 * @param[in]     src_sz  Size of @p src in bytes.
 * @param[out]    dst     Destination buffer for the decoded block.
 * @param[in]     dst_cap Capacity of @p dst in bytes.
 * @param[in]     block_index Frame position of the block: the checksum seed.
 * @return Bytes written on success, or a negative @ref zxc_error_t.
 */
// cppcheck-suppress unusedFunction
int zxc_decompress_chunk_wrapper_dict(const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                      const size_t src_sz, uint8_t* RESTRICT dst,
                                      const size_t dst_cap, const uint64_t block_index) {
    return zxc_decompress_chunk_wrapper_body(ctx, src, src_sz, dst, dst_cap, block_index, 1, 0);
}
#endif  // ZXC_NO_DICT

/**
 * @brief Public strict-tail safe chunk decoder (dst_cap == exact decoded size).
 *
 * Routes through @ref zxc_decompress_chunk_wrapper_body with @c safe=1, which
 * calls the NOINLINE @c _safe decoders (no bounce buffer, no tail padding);
 * RAW blocks are copied directly. Dict inputs are not handled here (the
 * caller routes them to the bounce-capable path).
 *
 * @param[in,out] ctx     Decompression context.
 * @param[in]     src     Compressed block bytes.
 * @param[in]     src_sz  Size of @p src in bytes.
 * @param[out]    dst     Destination buffer (capacity == exact decoded size).
 * @param[in]     dst_cap Capacity of @p dst in bytes.
 * @param[in]     block_index Frame position of the block: the checksum seed.
 * @return Bytes written on success, or a negative @ref zxc_error_t.
 */
// cppcheck-suppress unusedFunction
int zxc_decompress_chunk_wrapper_safe(const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                      const size_t src_sz, uint8_t* RESTRICT dst,
                                      const size_t dst_cap, const uint64_t block_index) {
    return zxc_decompress_chunk_wrapper_body(ctx, src, src_sz, dst, dst_cap, block_index, 0, 1);
}

#endif  // ZXC_VARIANT_PRIMARY || !ZXC_LZ_DECODER_DEFAULT
