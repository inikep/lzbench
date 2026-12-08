/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * ZXC - High-performance lossless compression
 *
 * Copyright (c) Bertrand Lebonnois and contributors.
 */

/**
 * @file zxc_internal.h
 * @brief Internal definitions, constants, SIMD helpers, and utility functions.
 *
 * This header is **not** part of the public API.  It is shared across the
 * library's translation units and contains:
 * - Platform detection and SIMD intrinsic includes.
 * - Compiler-abstraction macros (LIKELY, PREFETCH, MEMCPY, ALIGN, ...).
 * - Endianness detection and byte-swap helpers.
 * - File-format constants (magic word, header sizes, block sizes, ...).
 * - Inline helpers for hashing, endian-safe loads/stores, bit manipulation,
 *   aligned allocation, and bitstream reading.
 * - Internal function prototypes for chunk-level compression/decompression.
 *
 * @warning Do not include this header from user code; use the public headers
 *          zxc_buffer.h or zxc_stream.h instead.
 */

#ifndef ZXC_INTERNAL_H
#define ZXC_INTERNAL_H

#if !defined(__cplusplus) && (!defined(__STDC_VERSION__) || __STDC_VERSION__ < 201112L)
#error "libzxc requires C11 or later (MSVC: /std:c11)"
#endif

#include "zxc_deps.h" /* libc deps: <assert.h>, <limits.h>, <stdint.h>, <stdlib.h>, <string.h>,
                        and the ZXC_MALLOC / ZXC_ALIGNED_MALLOC macros.
                        Vendor this file to retarget non-libc environments. */

#include "../../include/zxc_buffer.h"
#include "../../include/zxc_constants.h"
#include "../../include/zxc_error.h"
#include "../../include/zxc_seekable.h"
#include "rapidhash.h"
#include "zxc_build.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @defgroup internal Internal Helpers
 * @brief Platform abstractions, constants, and utility functions (private).
 * @{
 */

/**
 * @name Atomic Qualifier
 * @brief Provides a portable atomic / volatile qualifier.
 *
 * @c ZXC_ATOMIC expands to @c _Atomic, or to @c volatile where the compiler
 * leaves out the optional C11 atomics (@c __STDC_NO_ATOMICS__, as MSVC does).
 * @{
 */
#if !defined(__cplusplus) && !defined(__STDC_NO_ATOMICS__)
#include <stdatomic.h>
#define ZXC_ATOMIC _Atomic
#define ZXC_USE_C11_ATOMICS 1
#else
#define ZXC_ATOMIC volatile
#define ZXC_USE_C11_ATOMICS 0
#endif
/** @} */ /* end of Atomic Qualifier */

/**
 * @name SIMD Intrinsics & Compiler Macros
 * @brief Auto-detected SIMD feature macros for x86 (SSE/AVX) and ARM (NEON).
 *
 * Depending on the target architecture and compiler flags the following macros
 * may be defined:
 * - @c ZXC_USE_AVX512 - AVX-512F + AVX-512BW available.
 * - @c ZXC_USE_AVX2   - AVX2 available.
 * - @c ZXC_USE_SSE2   - SSE2 (x86-64 baseline) available.
 * - @c ZXC_USE_NEON64 - AArch64 NEON available.
 * - @c ZXC_USE_NEON32 - ARMv7 NEON available.
 *
 * Note: @c -mavx2 / @c -mavx512f imply @c __SSE2__, so @c ZXC_USE_SSE2 is
 * also defined in the AVX variants. The hand-written SIMD code paths therefore
 * order their preprocessor branches AVX512 -> AVX2 -> SSE2 so the widest
 * available path wins; the SSE2 branch is the active one in the @c _default
 * variant on x86-64 (no AVX2/AVX512 flags). SSE2 is the x86-64 baseline, so no
 * dedicated @c _sse2 variant exists: @c _default covers every 64-bit x86 CPU
 * (and i686 with @c -msse2). The handful of
 * operations that would otherwise require SSE4.1 (@c _mm_max_epu32,
 * @c _mm_blendv_epi8, @c _mm_packus_epi32) or SSSE3 (@c _mm_shuffle_epi8) are
 * emulated with pure SSE2 instruction sequences or fall back to scalar code.
 *
 * Define @c ZXC_DISABLE_SIMD to gate all hand-written SIMD paths (intrinsics,
 * inline assembly), as wasm, the kernel module and scalar fuzzers do.
 * Compiler auto-vectorisation is unaffected.
 * @{
 */
#ifndef ZXC_DISABLE_SIMD
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#if defined(__AVX512F__) && defined(__AVX512BW__)
#ifndef ZXC_USE_AVX512
#define ZXC_USE_AVX512
#endif
#endif
#if defined(__AVX2__)
#ifndef ZXC_USE_AVX2
#define ZXC_USE_AVX2
#endif
#endif
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#ifndef ZXC_USE_SSE2
#define ZXC_USE_SSE2
#endif
#endif
#elif (defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64) || \
       defined(ZXC_USE_NEON32) || defined(ZXC_USE_NEON64))
#include <arm_neon.h>
#if defined(__aarch64__) || defined(_M_ARM64)
#ifndef ZXC_USE_NEON64
#define ZXC_USE_NEON64
#endif
#else
#ifndef ZXC_USE_NEON32
#define ZXC_USE_NEON32
#endif
#endif
#endif
#endif    /* ZXC_DISABLE_SIMD */
/** @} */ /* end of SIMD Intrinsics */

/**
 * @name Compiler Abstractions
 * @brief Portable wrappers for branch hints, prefetch, memory ops, alignment,
 *        and forced inlining.
 * @{
 */

#if defined(__GNUC__) || defined(__clang__)
/** @def LIKELY
 * @brief Branch prediction hint: expression is likely true.
 * @param x Expression to evaluate.
 */
#define LIKELY(x) (__builtin_expect(!!(x), 1))

/** @def UNLIKELY
 * @brief Branch prediction hint: expression is unlikely to be true.
 * @param x Expression to evaluate.
 */
#define UNLIKELY(x) (__builtin_expect(!!(x), 0))

/** @def RESTRICT
 * @brief Pointer aliasing hint (maps to __restrict__).
 */
#define RESTRICT __restrict__

/** @def ZXC_PREFETCH_READ
 * @brief Prefetch data for reading.
 * @param ptr Pointer to data to prefetch.
 */
#define ZXC_PREFETCH_READ(ptr) __builtin_prefetch((const void*)(ptr), 0, 3)

/** @def ZXC_MEMCPY
 * @brief Optimized memory copy using compiler built-in.
 */
#define ZXC_MEMCPY(dst, src, n) __builtin_memcpy(dst, src, n)

/** @def ZXC_MEMSET
 * @brief Optimized memory set using compiler built-in.
 */
#define ZXC_MEMSET(dst, val, n) __builtin_memset(dst, val, n)

/** @def ZXC_ALIGN
 * @brief Specifies memory alignment for a variable or structure.
 * @param x Alignment boundary in bytes (must be a power of 2).
 */
#define ZXC_ALIGN(x) __attribute__((aligned(x)))

/** @def ZXC_ALWAYS_INLINE
 * @brief Forces a function to be inlined at all optimization levels.
 */
#define ZXC_ALWAYS_INLINE inline __attribute__((always_inline))

/** @def ZXC_NOINLINE
 * @brief Prevents a function from being inlined into its callers.
 */
#define ZXC_NOINLINE __attribute__((__noinline__))

/** @def ZXC_COLD
 * @brief Marks a function as rarely executed: optimized for size and placed
 *        in a cold text section, away from the hot paths' i-cache footprint.
 *        No MSVC equivalent -- expands to nothing there (noinline still keeps
 *        the body out of the caller).
 */
#define ZXC_COLD __attribute__((cold))

#elif defined(_MSC_VER)
#include <intrin.h>
#if defined(_M_IX86) || defined(_M_X64) || defined(_M_AMD64)
#include <xmmintrin.h>
#define ZXC_PREFETCH_READ(ptr) _mm_prefetch((const char*)(ptr), _MM_HINT_T0)
#else
#define ZXC_PREFETCH_READ(ptr) __prefetch((const void*)(ptr))
#endif
#define LIKELY(x) (x)
#define UNLIKELY(x) (x)
#define RESTRICT __restrict
#pragma intrinsic(memcpy, memset)
#define ZXC_MEMCPY(dst, src, n) memcpy(dst, src, n)
#define ZXC_MEMSET(dst, val, n) memset(dst, val, n)

/** @def ZXC_ALIGN
 * @brief Specifies memory alignment for a variable or structure (MSVC).
 * @param x Alignment boundary in bytes (must be a power of 2).
 */
#define ZXC_ALIGN(x) __declspec(align(x))

/** @def ZXC_ALWAYS_INLINE
 * @brief Forces a function to be inlined at all optimization levels (MSVC).
 */
#define ZXC_ALWAYS_INLINE __forceinline

/** @def ZXC_NOINLINE
 * @brief Prevents a function from being inlined into its callers (MSVC).
 */
#define ZXC_NOINLINE __declspec(noinline)
/** @copydoc ZXC_COLD */
#define ZXC_COLD
#pragma intrinsic(_BitScanReverse)
#else
#define LIKELY(x) (x)
#define UNLIKELY(x) (x)
#define RESTRICT
#define ZXC_PREFETCH_READ(ptr)
#define ZXC_MEMCPY(dst, src, n) memcpy(dst, src, n)
#define ZXC_MEMSET(dst, val, n) memset(dst, val, n)

/** @def ZXC_ALWAYS_INLINE
 * @brief Forces a function to be inlined (fallback for non-GCC/Clang/MSVC compilers).
 */
#define ZXC_ALWAYS_INLINE inline

/** @def ZXC_NOINLINE
 * @brief Prevents inlining (best-effort no-op fallback for unknown compilers).
 */
#define ZXC_NOINLINE
#define ZXC_COLD

/** @def ZXC_ALIGN
 * @brief Specifies memory alignment using C11 _Alignas.
 * @param x Alignment boundary in bytes (must be a power of 2).
 */
#define ZXC_ALIGN(x) _Alignas(x)
#endif

/** @def ZXC_MSAN_UNPOISON
 * @brief Marks @p n bytes at @p p initialised under MemorySanitizer; no-op elsewhere.
 */
#if defined(__has_feature)
#if __has_feature(memory_sanitizer)
#include <sanitizer/msan_interface.h>
#define ZXC_MSAN_UNPOISON(p, n) __msan_unpoison((p), (n))
#endif
#endif
#ifndef ZXC_MSAN_UNPOISON
#define ZXC_MSAN_UNPOISON(p, n) ((void)0)
#endif
/** @} */ /* end of Compiler Abstractions */

// Heap allocator and cache-line-aligned allocator macros are now defined
// in @c zxc_deps.h (included at the top of this header), so non-libc
// targets can override them by vendoring that single file.

/**
 * @name Endianness Detection
 * @brief Compile-time detection of host byte order.
 *
 * Defines exactly one of @c ZXC_LITTLE_ENDIAN or @c ZXC_BIG_ENDIAN.
 * @{
 */
#ifndef ZXC_LITTLE_ENDIAN
#if defined(_WIN32) || defined(__LITTLE_ENDIAN__) || \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define ZXC_LITTLE_ENDIAN
#elif defined(__BIG_ENDIAN__) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#define ZXC_BIG_ENDIAN
#else
#warning "Endianness not detected, defaulting to little-endian"
#define ZXC_LITTLE_ENDIAN
#endif
#endif
/** @} */ /* end of Endianness Detection */

/**
 * @name Byte-Swap Helpers
 * @brief 16/32/64-bit byte-swap macros (only defined under @c ZXC_BIG_ENDIAN).
 * @{
 */
#ifdef ZXC_BIG_ENDIAN
#if defined(__GNUC__) || defined(__clang__)
#define ZXC_BSWAP16(x) __builtin_bswap16(x)
#define ZXC_BSWAP32(x) __builtin_bswap32(x)
#define ZXC_BSWAP64(x) __builtin_bswap64(x)
#elif defined(_MSC_VER)
#define ZXC_BSWAP16(x) _byteswap_ushort(x)
#define ZXC_BSWAP32(x) _byteswap_ulong(x)
#define ZXC_BSWAP64(x) _byteswap_uint64(x)
#else
#define ZXC_BSWAP16(x) ((uint16_t)(((x) >> 8) | ((x) << 8)))
#define ZXC_BSWAP32(x) \
    ((uint32_t)(((x) >> 24) | (((x) >> 8) & 0xFF00) | (((x) << 8) & 0xFF0000) | ((x) << 24)))
#define ZXC_BSWAP64(x) \
    ((uint64_t)(((uint64_t)ZXC_BSWAP32((uint32_t)(x)) << 32) | ZXC_BSWAP32((uint32_t)((x) >> 32))))
#endif
#endif
/** @} */ /* end of Byte-Swap Helpers */

/**
 * @name File Format Constants
 * @brief Header fields, block sizes, and related constants. The magic words are
 *        public, in zxc_constants.h.
 * @{
 */

/** @brief Whether the first @p n bytes (up to 4) at @p p agree with the magic word, so
 *  a frame may start there: the check a reader makes as bytes arrive. */
static inline int zxc_magic_prefix_ok(const uint8_t* p, const size_t n) {
    static const uint8_t magic[4] = {(uint8_t)ZXC_MAGIC_WORD, (uint8_t)(ZXC_MAGIC_WORD >> 8),
                                     (uint8_t)(ZXC_MAGIC_WORD >> 16),
                                     (uint8_t)(ZXC_MAGIC_WORD >> 24)};
    for (size_t i = 0; i < n && i < sizeof(magic); i++)
        if (p[i] != magic[i]) return 0;
    return 1;
}
/** @brief Current on-disk file format version. A decoder for version N reads 9 to N
 *  (FORMAT.md Sec 10.3); others get ZXC_ERROR_BAD_VERSION. */
#define ZXC_FILE_FORMAT_VERSION 9

/** @brief Safety padding appended to buffers to tolerate overruns. */
#define ZXC_PAD_SIZE 32
/**
 * @brief Readable bytes a SPL/PAK payload guarantees after its literal section.
 *
 * A wire guarantee, not a buffer allowance - hence separate from
 * @ref ZXC_PAD_SIZE even though the values match. RAW literals point into the
 * caller's buffer and @ref zxc_decode_copy_literals overshoots by up to 31 B,
 * so it needs readable bytes behind it.
 *
 * The following sections usually supply them for free (tokens + offsets clear
 * 32 B from 16 sequences on); the encoder pads only the shortfall, inside the
 * extras section. Extras are read on demand, so an over-long end pointer is
 * harmless - no wire field, nothing to validate about the padding.
 */
#define ZXC_BLOCK_LIT_SLACK 32
/**
 * @brief Tail padding required on the decompression destination buffer.
 *
 * The decoder's fast path uses speculative wild-copy writes and gates
 * fast-loop entry on @c d_end - ZXC_DECOMPRESS_TAIL_PAD. Sizing
 * @c dst_capacity to @c uncompressed_size + ZXC_DECOMPRESS_TAIL_PAD
 * guarantees the fast path is reachable and that tail bounds checks
 * never spuriously reject the last literals of a valid block.
 *
 * Sized by the PAK 4x loop, whose entry check runs once per batch: four
 * sequences of inline (pre-varint) output, plus the wild-copy overshoot.
 * Memory safety rests on this bound (static_assert below); SPL needs less.
 *
 * @see zxc_decompress_block_bound()
 */
#define ZXC_DECOMPRESS_TAIL_PAD (4 * ZXC_PAK_MAX_INLINE_OUT_PER_SEQ + ZXC_PAD_SIZE) /* 2084 */
/**
 * @brief Output per multi-threaded decode job: smaller blocks travel several to
 *        a job, paying the thread handoff once. Used by the FILE* engine
 *        (regular files only) and the seekable range reader.
 */
#define ZXC_MT_BATCH_BYTES ((size_t)256 * 1024)
/** @brief Assumed CPU cache line size for alignment. */
#define ZXC_CACHE_LINE_SIZE 64
/** @brief Bitmask for cache-line alignment checks. */
#define ZXC_ALIGNMENT_MASK ((size_t)ZXC_CACHE_LINE_SIZE - 1)
/** @brief Round @p x up to the next cache-line boundary. */
#define ZXC_ALIGN_CL(x) (((x) + ZXC_ALIGNMENT_MASK) & ~(size_t)ZXC_ALIGNMENT_MASK)
static_assert((ZXC_CACHE_LINE_SIZE & ZXC_ALIGNMENT_MASK) == 0,
              "ZXC_CACHE_LINE_SIZE must be a power of two");

/**
 * @brief Number of @c uint64_t words needed to hold a bitmap of @p n_bits.
 *
 * Equivalent to @c ceil(n_bits / 64).
 */
#define ZXC_BITMAP_WORDS(n_bits) (((n_bits) + 63) / 64)

/** @brief Bit flag in the Flags byte indicating checksum presence (bit 7). */
#define ZXC_FILE_FLAG_HAS_CHECKSUM 0x80U
/** @brief Bit flag in the Flags byte indicating a dictionary is required (bit 6). */
#define ZXC_FILE_FLAG_HAS_DICTIONARY 0x40U
/** @brief Bit flag in the Flags byte: a SEK block sits between the EOF block and the footer
 *  (bit 5). */
#define ZXC_FILE_FLAG_HAS_SEEK_TABLE 0x20U
/** @brief Reserved bit in the Flags byte (bit 4), must be 0. */
#define ZXC_FILE_FLAG_RESERVED 0x10U
/** @brief Mask for the checksum algorithm id (bits 0-3). */
#define ZXC_FILE_CHECKSUM_ALGO_MASK 0x0FU
static_assert(((ZXC_FILE_FLAG_HAS_CHECKSUM | ZXC_FILE_FLAG_HAS_DICTIONARY |
                ZXC_FILE_FLAG_HAS_SEEK_TABLE | ZXC_FILE_FLAG_RESERVED) &
               ZXC_FILE_CHECKSUM_ALGO_MASK) == 0,
              "a file flag overlaps the checksum algorithm id");

/** @brief Current dictionary file format version. A 128-byte packed Huffman
 *         code-lengths table (shared literal table) always follows the
 *         dictionary content. Version 2 re-signs the header with the
 *         multiplicative hash of FORMAT.md section 7.1, so version 1 fails on
 *         the version byte instead of on an unmatchable checksum. */
#define ZXC_DICT_VERSION 2
/** @brief K-gram length scanned by the dictionary trainer. Aligned on the LZ
 *         minimum match length so trained patterns are matchable at encode time. */
#define ZXC_DICT_KGRAM_LEN ZXC_LZ_MIN_MATCH_LEN
/** @brief Longest trainer segment: one repetitive region cannot take the whole budget. */
#define ZXC_DICT_SEGMENT_MAX 4096
/** @brief Address bits for the dictionary trainer's k-gram frequency table. */
#define ZXC_DICT_HASH_BITS 16
/** @brief Maximum number of candidate segments the dictionary trainer keeps. */
#define ZXC_DICT_MAX_SEGMENTS (1U << 16)
/** @brief Target number of sampled k-gram positions for the trainer's frequency
 *  estimate. Bounds the count so 16-bit counters stay unsaturated on large
 *  corpora; the trainer strides the corpus to hit roughly this many positions. */
#define ZXC_DICT_SAMPLE_TARGET (1U << 19)
/** @brief Number of buckets in the dictionary trainer's frequency table. */
#define ZXC_DICT_HASH_SIZE (1U << ZXC_DICT_HASH_BITS)
/** @brief Training block size for the shared-table literal statistics. */
#define ZXC_DICT_HUF_TRAIN_BLOCK 4096U
/** @brief Cap on the corpus bytes compressed by the literal-table trainer: the
 *         histogram converges early, so past it slices are strided evenly instead. */
#define ZXC_DICT_HUF_SAMPLE_BUDGET (8U << 20)

/** @brief Block header size: Type(1)+Flags(1)+Reserved(1)+Checksum(1)+CompSize(4). */
#define ZXC_BLOCK_HEADER_SIZE 8
/** @brief Size of the per-block checksum field in bytes. */
#define ZXC_BLOCK_CHECKSUM_SIZE 4
/** @brief Binary size of a SPL block sub-header. */
#define ZXC_SPL_HEADER_BINARY_SIZE 12
/** @brief Binary size of a PAK block sub-header. */
#define ZXC_PAK_HEADER_BINARY_SIZE 12
/** @brief Widest SPL section descriptors: the literal and token section sizes. */
#define ZXC_SPL_DESC_MAX_SIZE (2 * sizeof(uint32_t))

/** @brief Worst-case format overhead inside a single block beyond the outer
 *  8-byte block header and the optional 4-byte checksum.
 *
 *  Sub-header (12 B) + widest SPL section descriptors (@ref ZXC_SPL_DESC_MAX_SIZE,
 *  8 B) + widest slack padding (@ref ZXC_BLOCK_LIT_SLACK) = 52 B, plus the
 *  customary 16 B of margin for future format evolution. Used by
 *  zxc_compress_block_bound() and zxc_compress_bound().
 */
#define ZXC_BLOCK_FORMAT_OVERHEAD 68
static_assert(ZXC_BLOCK_FORMAT_OVERHEAD >=
                  ZXC_SPL_HEADER_BINARY_SIZE + ZXC_SPL_DESC_MAX_SIZE + ZXC_BLOCK_LIT_SLACK,
              "ZXC_BLOCK_FORMAT_OVERHEAD must cover sub-header, descriptors and slack");

/** @brief Checksum algorithm id for RapidHash (default, sole implementation). */
#define ZXC_CHECKSUM_RAPIDHASH 0

/** @name Seekable Format Constants
 *  @brief Seek table block appended between EOF block and footer.
 *
 *  Optional: a @c ZXC_BLOCK_SEK block of groups, each a u64 anchor (its first
 *  block's offset) then one u32 on-disk size per block. Readers derive the block
 *  count from the footer and read groups on access; the header's size field
 *  holds the table size modulo 2^32.
 *  @{ */
/** @brief Blocks per group. A format constant: changing it is a version bump. */
#define ZXC_SEEK_GROUP 64U
/** @brief Group anchor: offset of its first block, u64. */
#define ZXC_SEEK_ANCHOR_SIZE 8U
/** @brief One block's on-disk size, u32. */
#define ZXC_SEEK_SIZE_ENTRY 4U
/** @brief Full group: anchor + ZXC_SEEK_GROUP sizes. */
#define ZXC_SEEK_GROUP_BYTES (ZXC_SEEK_ANCHOR_SIZE + ZXC_SEEK_GROUP * ZXC_SEEK_SIZE_ENTRY)

/** @brief Groups holding @p nblocks blocks; the last one may be partial. */
static ZXC_ALWAYS_INLINE uint64_t zxc_seek_group_count(const uint64_t nblocks) {
    return (nblocks + ZXC_SEEK_GROUP - 1) / ZXC_SEEK_GROUP;
}

/** @brief Blocks in group @p g of @p nblocks: ZXC_SEEK_GROUP, fewer for the last. */
static ZXC_ALWAYS_INLINE uint32_t zxc_seek_group_len(const uint64_t nblocks, const uint64_t g) {
    const uint64_t left = nblocks - g * ZXC_SEEK_GROUP;
    return left < ZXC_SEEK_GROUP ? (uint32_t)left : ZXC_SEEK_GROUP;
}

/** @brief Byte size of the groups for @p nblocks blocks, in 64 bits. */
static ZXC_ALWAYS_INLINE uint64_t zxc_seek_table_bytes(const uint64_t nblocks) {
    return zxc_seek_group_count(nblocks) * ZXC_SEEK_ANCHOR_SIZE + nblocks * ZXC_SEEK_SIZE_ENTRY;
}

/** @brief SEK header size field: @p table_bytes with its high half folded onto the low
 *  one. Exact below 4 GiB; above, all 64 bits count. */
static ZXC_ALWAYS_INLINE uint32_t zxc_seek_size_field(const uint64_t table_bytes) {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_ARM64) || defined(_M_ARM64EC))
    // MSVC 19.51 ARM64 /O2 sees the table size as 4U and compiles this fold into
    // `ror w, #30` on the low half of u, dropping the high word: tables of 4 GiB
    // and more get a wrong field. A volatile copy hides that shape. Once per table.
    const volatile uint64_t t = table_bytes;
    return (uint32_t)(t ^ (t >> 32));
#else
    return (uint32_t)(table_bytes ^ (table_bytes >> 32));
#endif
}

/** @} */ /* end of Seekable Format Constants */

/** @name SPL Token Constants
 *  @brief 4-bit literal length / 4-bit match length / 16-bit offset.
 *  @{ */
/** @brief Bits for Literal Length in a SPL token. */
#define ZXC_TOKEN_LIT_BITS 4
/** @brief Bits for Match Length in a SPL token. */
#define ZXC_TOKEN_ML_BITS 4
/** @brief Mask to extract Literal Length from a SPL token. */
#define ZXC_TOKEN_LL_MASK ((1U << ZXC_TOKEN_LIT_BITS) - 1)
/** @brief Mask to extract Match Length from a SPL token. */
#define ZXC_TOKEN_ML_MASK ((1U << ZXC_TOKEN_ML_BITS) - 1)
static_assert(ZXC_TOKEN_LIT_BITS == 4 && ZXC_TOKEN_ML_BITS == 4,
              "the SPL decoder reads its tokens as two nibbles");
/** @} */

/** @name PAK Sequence Constants
 *  @brief 8-bit literal length / 8-bit match length / 16-bit offset.
 *  @{ */
/** @brief Bits for Literal Length in a PAK sequence. */
#define ZXC_SEQ_LL_BITS 8
/** @brief Bits for Match Length in a PAK sequence. */
#define ZXC_SEQ_ML_BITS 8
/** @brief Bits for Offset in a PAK sequence. */
#define ZXC_SEQ_OFF_BITS 16
/** @brief Mask to extract Literal Length from a PAK sequence. */
#define ZXC_SEQ_LL_MASK ((1U << ZXC_SEQ_LL_BITS) - 1)
/** @brief Mask to extract Match Length from a PAK sequence. */
#define ZXC_SEQ_ML_MASK ((1U << ZXC_SEQ_ML_BITS) - 1)
/** @brief Mask to extract Offset from a PAK sequence. */
#define ZXC_SEQ_OFF_MASK ((1U << ZXC_SEQ_OFF_BITS) - 1)
/** @brief Shift of the Literal Length field: the top byte of the word. */
#define ZXC_SEQ_LL_SHIFT (ZXC_SEQ_ML_BITS + ZXC_SEQ_OFF_BITS)
/** @brief Shift of the Match Length field: just above the offset. */
#define ZXC_SEQ_ML_SHIFT ZXC_SEQ_OFF_BITS
static_assert(ZXC_SEQ_LL_BITS + ZXC_SEQ_ML_BITS + ZXC_SEQ_OFF_BITS == 32,
              "a PAK sequence is one 32-bit word");
/** @} */

/** @name Literal Stream Encoding
 *  @{ */
/** @brief Flag bit indicating an RLE run in the literal stream (0x80). */
#define ZXC_LIT_RLE_FLAG 0x80U
/** @brief Mask to extract the run/literal length (lower 7 bits). */
#define ZXC_LIT_LEN_MASK (ZXC_LIT_RLE_FLAG - 1)
/** @brief Longest literal run one token carries: a length field of 0 means 1 byte. */
#define ZXC_LIT_RUN_MAX (ZXC_LIT_LEN_MASK + 1U) /* 128 */
/** @brief Shortest run worth an RLE token: a length field of 0 means this many bytes. */
#define ZXC_LIT_RLE_RUN_MIN 4U
/** @brief Longest run one RLE token carries. */
#define ZXC_LIT_RLE_RUN_MAX (ZXC_LIT_LEN_MASK + ZXC_LIT_RLE_RUN_MIN) /* 131 */
/** @} */

/** @name LZ77 Constants
 *  @brief Hash table geometry, sliding window, and match parameters.
 *
 *  The hash table uses a split layout with 15-bit addressing (32 768 buckets):
 *  - `hash_table[]`: uint32_t, stores `(epoch << offset_bits) | position` (128 KB).
 *  - `hash_tags[]`:      uint8_t, stores an 8-bit tag for fast rejection (32 KB).
 *  Total: 160 KB.  The tag table fits in L1 cache, enabling a
 *  "filter-first" access pattern that avoids cold loads into hash_table
 *  on the ~60-75% of lookups where the tag mismatches.
 *  The 64 KB sliding window allows `chain_table` to use `uint16_t`.
 *  @{ */
/** @brief Address bits for the LZ77 hash table (2^15 = 32 768 buckets). */
#define ZXC_LZ_HASH_BITS 15
/** @brief Maximum number of entries in the hash table. */
#define ZXC_LZ_HASH_SIZE (1U << ZXC_LZ_HASH_BITS)
/** @brief Sliding window size (64 KB). */
#define ZXC_LZ_WINDOW_SIZE (1U << 16)
/** @brief Dual-hash parse (level 3): address bits of its 8-byte hash table, which
 *         borrows the memory of `chain_table`. */
#define ZXC_LZ_LONG_HASH_BITS 14
/** @brief Dual-hash parse: a match shorter than this is challenged at ip + 1. */
#define ZXC_LZ_DUAL_LAZY_LEN 16
/** @brief Dual-hash parse: a match shorter than this is challenged from its end. */
#define ZXC_LZ_DUAL_END_PROBE_LEN 64
/** @brief Dual-hash parse: see zxc_lz77_params_t::step_shift. */
#define ZXC_LZ_DUAL_STEP_SHIFT 4
/** @brief Dual-hash parse: zxc_lz77_params_t::split_max, above the chain's to keep
 *         its decode speed. */
#define ZXC_LZ_DUAL_SPLIT_MAX 40
/** @brief Row parse, levels 4 and 5: log2 of the slots of a row, and address bits
 *         of the rows for one slot per window position. `chain_table` holds the
 *         positions and `hash_table` the tags, slot 0 of a tag row being its head. */
#define ZXC_LZ_ROW_LOG_L4 3
#define ZXC_LZ_ROW_BITS_L4 13
#define ZXC_LZ_ROW_LOG_L5 5
#define ZXC_LZ_ROW_BITS_L5 11
/** @brief Row parse: a shorter block keeps the chain, short there and cheaper. */
#define ZXC_LZ_ROW_MIN_BLOCK (16U << 10)
/** @brief Mask for ring-buffer indexing into chain_table (power-of-two window). */
#define ZXC_LZ_WINDOW_MASK (ZXC_LZ_WINDOW_SIZE - 1U)
/** @brief Minimum match length for an LZ77 match. */
#define ZXC_LZ_MIN_MATCH_LEN 5
/** @brief Maximum legitimate value a varint can decode to.
 *
 * A varint value represents (ll - MASK) or (ml - MASK) and is therefore always
 * strictly less than ZXC_BLOCK_SIZE_MAX (enforced by the Block API entry
 * points). The cap is set to (ZXC_BLOCK_SIZE_MAX - 1), which fits cleanly in a
 * 3-byte varint (21 bits): the decoder rejects any 4- or 5-byte encoding, and
 * the encoder refuses to emit values above this bound. Together they bound the
 * varint surface to exactly the format-defined block size limit. */
#define ZXC_MAX_VARINT_VALUE ((uint32_t)(ZXC_BLOCK_SIZE_MAX - 1U))
/** @brief A truncated or out-of-spec varint: a length no output holds. */
#define ZXC_VARINT_INVALID (2U * ZXC_BLOCK_SIZE_MAX)
/** @name Varint reach: the first value each encoded length cannot hold (7, 14, 21 bits).
 *  @{ */
#define ZXC_VARINT_1B_LIMIT (1U << 7)
#define ZXC_VARINT_2B_LIMIT (1U << 14)
#define ZXC_VARINT_3B_LIMIT (1U << 21)
/** @} */
static_assert(ZXC_MAX_VARINT_VALUE < ZXC_VARINT_3B_LIMIT, "varint values must fit the 3-byte form");
static_assert(ZXC_BLOCK_SIZE_MIN <= ZXC_BLOCK_SIZE_DEFAULT &&
                  ZXC_BLOCK_SIZE_DEFAULT <= ZXC_BLOCK_SIZE_MAX &&
                  (ZXC_BLOCK_SIZE_DEFAULT & (ZXC_BLOCK_SIZE_DEFAULT - 1)) == 0,
              "ZXC_BLOCK_SIZE_DEFAULT must be a power of two within the block size range");
static_assert((ZXC_LZ_WINDOW_SIZE & ZXC_LZ_WINDOW_MASK) == 0,
              "ZXC_LZ_WINDOW_SIZE must be a power of two (ring mask)");
static_assert(ZXC_LZ_WINDOW_SIZE <= (1U << ZXC_SEQ_OFF_BITS),
              "chain_table holds window positions in 16 bits");
static_assert((sizeof(uint32_t) << ZXC_LZ_LONG_HASH_BITS) <= ZXC_LZ_WINDOW_SIZE * sizeof(uint16_t),
              "the long-hash table must fit in chain_table");
static_assert(ZXC_LZ_ROW_LOG_L4 == 3 && ZXC_LZ_ROW_LOG_L5 == 5,
              "zxc_row_matches() compares 8 or 32 tags");
static_assert((1U << (ZXC_LZ_ROW_LOG_L4 + ZXC_LZ_ROW_BITS_L4)) <= ZXC_LZ_WINDOW_SIZE &&
                  (1U << (ZXC_LZ_ROW_LOG_L5 + ZXC_LZ_ROW_BITS_L5)) <= ZXC_LZ_WINDOW_SIZE,
              "the rows must fit in chain_table");
static_assert(ZXC_LZ_WINDOW_SIZE <= ZXC_LZ_HASH_SIZE * sizeof(uint32_t),
              "the row tags must fit in hash_table");

/**
 * @brief Reads a Prefix Varint encoded integer.
 *
 * Unary prefix bits in the first byte give the total length, at most 3 bytes
 * since that covers every length the format admits:
 *
 * Format:
 * - 1 byte  (0xxxxxxx):  7-bit payload (val < 2^7  = 128)
 * - 2 bytes (10xxxxxx): 14-bit payload (val < 2^14 = 16384)
 * - 3 bytes (110xxxxx): 21-bit payload (val < 2^21 = 2097152)
 *
 * @param[in,out] ptr Pointer to a pointer to the current position in the stream.
 * @param[in] end Pointer to the end of the readable stream (for bounds checking).
 * @return The decoded 32-bit integer, or @ref ZXC_VARINT_INVALID if the encoding is
 *         truncated or out of spec.
 */
static ZXC_ALWAYS_INLINE uint32_t zxc_read_varint(const uint8_t** ptr, const uint8_t* end) {
    const uint8_t* p = *ptr;
    if (UNLIKELY(p >= end)) return ZXC_VARINT_INVALID;

    const uint32_t b0 = p[0];

    // 1 Byte: 0xxxxxxx (7 bits) -> val < 128 (2^7)
    if (LIKELY(b0 < 0x80)) {
        *ptr = p + 1;
        return b0;
    }

    // 2 Bytes: 10xxxxxx xxxxxxxx (14 bits) -> val < 16384 (2^14)
    if (LIKELY(b0 < 0xC0)) {
        if (UNLIKELY(p + 1 >= end)) {
            *ptr = end;
            return ZXC_VARINT_INVALID;
        }
        *ptr = p + 2;
        return (b0 & 0x3F) | ((uint32_t)p[1] << 6);
    }

    // 3 Bytes: 110xxxxx xxxxxxxx xxxxxxxx (21 bits) -> val < 2^21. The longest
    // a legitimate varint can be: values are (ll - MASK) or (ml - MASK), always
    // strictly below block_size_max = 2^21.
    if (LIKELY(b0 < 0xE0)) {
        if (UNLIKELY(p + 2 >= end)) {
            *ptr = end;
            return ZXC_VARINT_INVALID;
        }
        *ptr = p + 3;
        return (b0 & 0x1F) | ((uint32_t)p[1] << 5) | ((uint32_t)p[2] << 13);
    }

    // extra encoding: out-of-spec for the current format, reject.
    *ptr = end;
    return ZXC_VARINT_INVALID;
}

/** @brief Maximum decoded output of one sequence with inline ll/ml, used by the
 *         4x bounds checks to reserve the rest of a batch.
 *
 *         Keep it small - the loop margins scale with it. Widening it to 543
 *         once cost 2 percent of decode on silesia. */
#define ZXC_SPL_MAX_INLINE_OUT_PER_SEQ ((ZXC_TOKEN_LL_MASK - 1U) + ZXC_SPL_MAX_INLINE_ML) /* 33 */
/** @brief Longest match length code (length minus ZXC_LZ_MIN_MATCH_LEN) a SPL
 *         token carries inline; the code above it escapes to a varint. */
#define ZXC_SPL_INLINE_ML_CODE (ZXC_TOKEN_ML_MASK - 1U) /* 14 */
/** @brief Longest match a SPL sequence carries without a varint extension.
 *
 * Below @ref ZXC_PAD_SIZE, so the inline path needs no length ladder: one
 * 32-byte store covers it. The escape path always yields more, so comparing
 * against this recovers "was the ml nibble inline". */
#define ZXC_SPL_MAX_INLINE_ML (ZXC_SPL_INLINE_ML_CODE + ZXC_LZ_MIN_MATCH_LEN) /* 19 */
/** @name Per-block match splitting (zxc_spl_match_split_block)
 *
 *  Escaped matches go out as inline pieces at the same offset, so the decoder
 *  skips their ML escape: by default up to the level's split_max where the
 *  escape looks mispredicted (levels 3-5), and with favor_decode_speed also
 *  every escape up to ZXC_SPL_MATCH_SPLIT_MAX within a growth budget.
 *  @{ */
/** @brief Longest escape history a context keys on; small blocks shorten it
 *         (down to 2 bits) towards 16 samples per context. Sizes the histograms. */
#define ZXC_SPL_MATCH_SPLIT_CTX_BITS 8
/** @brief Mispredict rate, in percent of a block's escapes, from which the
 *         default policy splits the block. */
#define ZXC_SPL_MATCH_SPLIT_MIN_MISPREDICT_PCT 80
/** @brief zxc_spl_match_split_analyze's histograms by context, carved from the
 *         compression workspace: four rotating lanes of sequences, one of escapes. */
typedef uint32_t zxc_spl_match_split_hist_t[5][1U << ZXC_SPL_MATCH_SPLIT_CTX_BITS];
static_assert(ZXC_SPL_MATCH_SPLIT_CTX_BITS + 3 <= 32,
              "four contexts are read from one 32-bit word");
/** @brief Longest match favor_decode_speed splits, as a length code: 128 bytes.
 *
 * Knee on silesia (M3, 2026-10-17): 0.3 percent of the sequences stay
 * escaped; a higher cap only adds sequences, the escapes left being long and
 * predictable. */
#define ZXC_SPL_MATCH_SPLIT_MAX (128U - ZXC_LZ_MIN_MATCH_LEN) /* 123 */
static_assert(ZXC_SPL_MATCH_SPLIT_MAX < (1U << ZXC_SPL_MATCH_SPLIT_CTX_BITS),
              "the budget's histogram is one lane of zxc_spl_match_split_hist_t");
/** @brief Shortest offset favor_decode_speed splits at. Below it the decoder copies
 *         a match with one overlap run, but each piece with a dependent shuffle:
 *         splitting made decode slower (-12 to -14 percent on short periods). */
#define ZXC_SPL_MATCH_SPLIT_MIN_OFFSET ZXC_PAD_SIZE
/*
 * The budget is ZXC_C_FAVOR_DECODE_SPEED's value, 0 = off, else 1 to
 * ZXC_FAVOR_DECODE_SPEED_MAX (the setter bounds it): an unbounded split inflates
 * blocks that compress well (JSON records: +45 percent at 128 bytes), so each
 * block may grow by this share of its size before entropy coding.
 */
/** @} */
#define ZXC_PAK_MAX_INLINE_OUT_PER_SEQ \
    ((ZXC_SEQ_LL_MASK - 1U) + (ZXC_SEQ_ML_MASK - 1U) + ZXC_LZ_MIN_MATCH_LEN) /* 513 */
/** @brief Base bias added to encoded offsets (stored = actual - bias). */
#define ZXC_LZ_OFFSET_BIAS 1
/** @brief Maximum allowed offset distance. */
#define ZXC_LZ_MAX_DIST (ZXC_LZ_WINDOW_SIZE - 1)
static_assert(ZXC_SPL_MAX_INLINE_ML <= ZXC_PAD_SIZE, "an inline SPL match is one 32-byte store");
static_assert(ZXC_LZ_WINDOW_SIZE - ZXC_LZ_OFFSET_BIAS <= ZXC_SEQ_OFF_MASK,
              "a biased offset must fit the 16-bit wire field");
static_assert(ZXC_DECOMPRESS_TAIL_PAD == 2084,
              "ZXC_DECOMPRESS_TAIL_PAD feeds the public bounds: change it on purpose only");
static_assert(4 * ZXC_SPL_MAX_INLINE_OUT_PER_SEQ + ZXC_PAD_SIZE + 4 <= ZXC_DECOMPRESS_TAIL_PAD,
              "ZXC_DECOMPRESS_TAIL_PAD must also hold the SPL 4x loop margin");
static_assert(ZXC_VARINT_INVALID > ZXC_BLOCK_SIZE_MAX + ZXC_DECOMPRESS_TAIL_PAD,
              "an invalid varint must exceed every output capacity");
static_assert(ZXC_DICT_SIZE_MAX <= ZXC_LZ_MAX_DIST, "a dictionary must stay within offset reach");

/** @brief Match distance floor the encoder holds to at levels 1 to 5, sized to
 *         the decoder's widest match-copy arm so the overlap kernel stays off
 *         the decode path.
 *
 *  Applied per block, and only where @ref ZXC_LZ_MINDIST_MAX_SHORT_PCT clears
 *  it; levels 6 and 7 keep every distance. Encoder policy: no format bit moves,
 *  so any decoder of the same format version reads the result. 1 disables. */
#define ZXC_LZ_MINDIST 32

/** @brief Probe sampling: one position per KB, clamped.
 *
 *  Proportional on purpose: a fixed count costs the same on a 4 KB block as on
 *  a 512 KB one, which measured as a third of the compression time on small,
 *  highly compressible inputs. */
#define ZXC_LZ_MINDIST_PROBE_PER_KB 1024
#define ZXC_LZ_MINDIST_PROBE_MIN 16
#define ZXC_LZ_MINDIST_PROBE_MAX 64

/** @brief Short-distance hit rate, in percent, above which a block keeps its
 *         short match distances.
 *
 *  Measured: natural text 2-5 %, XML around 25 %, JSON 50-60 %, periodic data
 *  100 %. Decode gains follow the same order, so the cut sits just above text
 *  and below everything that measured neutral or worse. */
#define ZXC_LZ_MINDIST_MAX_SHORT_PCT 20
/** @brief Bytes at the block end where match search stops (left as literals).
 *  Equals the 8-byte word the finder reads at each probe, so @c ip+8<=iend. */
#define ZXC_LZ_SEARCH_MARGIN (sizeof(uint64_t))
/** @} */

/** @name Optimal Parser Tuning (level >= 6)
 *  @brief Static prices and complexity guards used by the level-6 optimal
 *         LZ77 parser DP.
 *  @{ */
/** @brief Static price (bits) of a match token before varint extras: 1 byte
 *         token + 2 byte offset. */
#define ZXC_OPT_MATCH_COST_BASE ((uint32_t)(3U * CHAR_BIT))
/** @brief Threshold above which `find_best_match` is skipped at intra-match
 *         positions, keeping the parser O(N) on highly repetitive data. */
#define ZXC_OPT_LONG_MATCH_SKIP ((size_t)256)
static_assert(ZXC_OPT_LONG_MATCH_SKIP <=
                  ZXC_LZ_MIN_MATCH_LEN + ZXC_TOKEN_ML_MASK + ZXC_VARINT_2B_LIMIT,
              "covered positions relax only the first two match cost classes");
/** @brief Minimum block size for the optimal parser's Huffman cost estimator.
 *         Below this, the histogram is too small for its code lengths to be
 *         reliable, so the estimator falls back to RAW cost (8 bits/byte). */
#define ZXC_OPT_LIT_EST_MIN 1024
/** @brief Long-chain keys: a match of at least that length is on its chain. */
#define ZXC_OPT_LONG1_LEN 8
#define ZXC_OPT_LONG2_LEN 32
#define ZXC_OPT_LONG_HASH_BITS 16
/** @brief 5-byte chain candidates before the 8-byte chain takes over. */
#define ZXC_OPT_SHORT_BUDGET 8
/** @brief Long-chain sizes for blocks of 2^ob bytes: heads of ob + 1 bits, one
 *         link per position. Positions stay below 2^ob, so links need no mask. */
#define ZXC_OPT_LONG_HEAD_BITS(ob) \
    ((ob) + 1 < ZXC_OPT_LONG_HASH_BITS ? (ob) + 1 : ZXC_OPT_LONG_HASH_BITS)
#define ZXC_OPT_LONG_HEAD_SIZE(ob) \
    ZXC_ALIGN_CL(((size_t)1 << ZXC_OPT_LONG_HEAD_BITS(ob)) * sizeof(uint32_t))
#define ZXC_OPT_LONG_CHAIN_SIZE(ob)                                                        \
    ZXC_ALIGN_CL((((size_t)1 << (ob)) < ZXC_LZ_WINDOW_SIZE ? (size_t)1 << (ob)             \
                                                           : (size_t)ZXC_LZ_WINDOW_SIZE) * \
                 sizeof(uint16_t))
#define ZXC_OPT_LONG_SIZE(ob) (2 * (ZXC_OPT_LONG_HEAD_SIZE(ob) + ZXC_OPT_LONG_CHAIN_SIZE(ob)))

/** @} */

/** @name Hash multipliers
 *  @brief Odd constants that mix bits in the LZ match hash, the header checksums
 *  (Sec 7.1) and the archive digest (Sec 7.3). The header-hash and digest values
 *  are fixed by the on-disk format; changing them is a version bump.
 *  @{ */
/** @brief Golden-ratio prime: header hashes, digest spread, long LZ hashes. */
#define ZXC_HASH_GOLDEN64 0x9E3779B97F4A7C15ULL
/** @brief Vigna's xorshift* multiplier: 5- and 32-byte LZ hashes, digest fold. */
#define ZXC_HASH_XORSHIFT64 0x2545F4914F6CDD1DULL
/** @brief Marsaglia 32-bit multiplier: the 4-byte LZ and dictionary hash. */
#define ZXC_HASH_MULT32 0x2D35182DU
/** @brief Second multiplier of the 16-byte header hash (@ref zxc_hash16). */
#define ZXC_HASH_MULT64 0xD2D84A61D2D84A61ULL
/** @} */

/** @name Huffman Codec Constants
 *  @brief Length-limited canonical Huffman codec for SPL literal sections
 *         (level >= 6) and level-7 token sections, in the PivCo layout.
 *
 *  On-disk section payload layout (FORMAT.md section 5.2.1):
 *  - @c ZXC_HUF_TABLE_SIZE bytes: @c ZXC_HUF_NUM_SYMBOLS code lengths
 *    packed two per byte (4 bits each). The same packed table is used as the
 *    per-block lengths header (enc_lit=2) and as the shared table carried by
 *    a .zxd dictionary (enc_lit=3, header omitted) -- hence the public
 *    constant.
 *  - Node runs: for every emitting node of the canonical code tree in BFS
 *    order, its branch bits (or packed D-bit residuals for flat subtree
 *    roots), LSB-first, each run padded to a byte boundary. All run sizes
 *    are derived (root count + popcounts), never stored.
 *  @{ */
/** @brief Maximum Huffman code length, in bits: the ceiling the decoder's
 *         on-wire validation accepts (and the level-7 encoder cap). Bounds
 *         the tree depth, hence the merge-level count and every stack array
 *         sized off the code length. The encoder caps codes per level via
 *         ::zxc_huf_enc_max_code_len. */
#define ZXC_HUF_MAX_CODE_LEN_ULTRA 11
/** @brief Encoder code-length cap for levels up to ::ZXC_LEVEL_DENSITY (below
 *         ::ZXC_LEVEL_ULTRA): shallow 8-bit trees decode fastest (fewer merge
 *         levels, denser flat subtrees) -- this cap is the de-facto speed
 *         governor of level 6. */
#define ZXC_HUF_MAX_CODE_LEN_DENSITY 8
/** @brief Alphabet size: one entry per possible byte value. */
#define ZXC_HUF_NUM_SYMBOLS 256
static_assert(ZXC_HUF_MAX_CODE_LEN_DENSITY <= ZXC_HUF_MAX_CODE_LEN_ULTRA,
              "the decoder accepts code lengths up to ZXC_HUF_MAX_CODE_LEN_ULTRA only");
static_assert(ZXC_HUF_MAX_CODE_LEN_ULTRA <= 0x0F && ZXC_HUF_TABLE_SIZE * 2 == ZXC_HUF_NUM_SYMBOLS,
              "code lengths are packed one nibble per symbol");

/** @brief Upper bound on PivCo tree nodes (full binary tree over the alphabet). */
#define ZXC_PIVCO_MAX_NODES (2 * ZXC_HUF_NUM_SYMBOLS - 1)
/** @brief Node-indexed array size: every node, plus a slot for the lone-symbol
 *  root's missing child. */
#define ZXC_PIVCO_NODE_SLOTS (ZXC_PIVCO_MAX_NODES + 1)
/** @brief Deepest flat subtree ::zxc_pivco_unpack_flat unpacks with a SIMD
 *         kernel (its D == 2..6 cases); deeper flat roots take the scalar
 *         bit-reader. A structural fact of that unpacker, not tunable. */
#define ZXC_PIVCO_UNPACK_FLAT_SIMD_MAX 6

/** @brief @c flat_d of a node inside a flat root: no run, no children. */
#define ZXC_PIVCO_COVERED 0xFFU

/**
 * @brief A PivCo code tree: its canonical shape, by depth.
 *
 * Canonical codes fix the tree from the leaf counts alone. Each depth holds
 * its leaves, then its internal nodes; the k-th internal node's children are
 * positions 2k and 2k+1 below. That is the wire order, so a node is a (depth,
 * position) pair, and the d-bit prefix p is node base[d] + p.
 *
 * Under a flat root the leaves sit in packed-code order, not symbol order:
 * they are the decoder's code -> symbol table, and each leaf's code ends with
 * its packed code.
 *
 * Depth arrays cover 0 to max_depth; node_base and leaf_base also mark where
 * the last depth ends. Node arrays cover every node and the slot.
 */
typedef struct {
    uint16_t node_base[ZXC_HUF_MAX_CODE_LEN_ULTRA + 2]; /**< First node index of each depth. */
    uint16_t leaf_base[ZXC_HUF_MAX_CODE_LEN_ULTRA + 2]; /**< First @c syms index of each depth. */
    int16_t base[ZXC_HUF_MAX_CODE_LEN_ULTRA + 1];       /**< Node index of the d-bit prefix 0. */
    int max_depth;
    uint8_t syms[ZXC_HUF_NUM_SYMBOLS];    /**< Leaf symbols, depth by depth. */
    uint8_t flat_d[ZXC_PIVCO_NODE_SLOTS]; /**< Flat-root depth, 0, or ::ZXC_PIVCO_COVERED. */
} zxc_pivco_tree_t;

/**
 * @brief Frame-constant dictionary Huffman state, prebuilt once at attach.
 *
 * The PivCo @c tree (decoder and estimator) and the @c codes / @c code_len
 * (encoder), reused by every dict block. Carved from the workspace only when
 * @c dict_size > 0. Built by @ref zxc_huf_dict_tree_build via
 * @c zxc_cctx_attach_dict_huf.
 */
typedef struct {
    zxc_pivco_tree_t tree;                 /**< PivCo tree from the shared literal table. */
    uint32_t codes[ZXC_HUF_NUM_SYMBOLS];   /**< Leaf codes as laid out in @c tree. */
    uint8_t code_len[ZXC_HUF_NUM_SYMBOLS]; /**< Unpacked code lengths. */
} zxc_dict_huf_state_t;
/** @brief RLE premium below ::ZXC_LEVEL_DENSITY: `256 >> shift` (6.25%). */
#define ZXC_RLE_MARGIN_SHIFT 4
/** @brief Huffman margin shift: source of the legacy below-ULTRA premium used
 *         by ::zxc_ss_prem_huf_q8 (the frozen ::ZXC_HUF_MIN_LITERALS floor was
 *         also historically derived from it). */
#define ZXC_HUF_MARGIN_SHIFT 5

/** @name Encoder-side joint flat/length nudge (PivCo decode-speed shaping)
 *
 *  Package-merge minimizes section bits alone, but the PivCo decoder's cost
 *  also depends on the SHAPE of the code-length histogram: the reconstruction
 *  pass loop runs `max_depth + 1` times, and every maximal complete subtree
 *  (all leaves exactly D levels below its root) collapses D merge levels into
 *  a single unpack. ::zxc_huf_nudge_code_lengths reshapes freshly built
 *  lengths toward power-of-two class counts and shallower caps, adopting a
 *  candidate only when its modeled decode win clears the guard below at a
 *  bounded ratio cost. Wire-compatible by construction: adjusted lengths stay
 *  canonical, Kraft-exact and within the level cap.
 *  Idea from pivco-huffman issue #20 (dougallj).
 *  @{ */
/** @brief Exchange rate (Q8 bits per modeled level-touch) in the candidate
 *         cost `J = 256*bits + lambda*touches`; 26 ~= 0.10 bit per touch. */
#define ZXC_HUF_NUDGE_LAMBDA_Q8 26
/** @brief Adoption guard, ratio side (permil): adopt only while
 *         `bits' * 1000 <= bits0 * ZXC_HUF_NUDGE_BITS_PERMIL` (<= +1.5%). */
#define ZXC_HUF_NUDGE_BITS_PERMIL 1015
/** @brief Adoption guard, speed side (Q8): adopt only while
 *         `touches' * 256 <= touches0 * ZXC_HUF_NUDGE_MERGE_Q8` (<= ~0.90x). */
#define ZXC_HUF_NUDGE_MERGE_Q8 230
/** @brief Extra level-touches charged per occurrence under a flat root deeper
 *         than ::ZXC_PIVCO_UNPACK_FLAT_SIMD_MAX (scalar bit-reader unpack path).
 *         24 keeps low-mass deep-flat tails adoptable while making
 *         all-the-mass deep flats impossible to justify. */
#define ZXC_HUF_NUDGE_DEEP_FLAT_PENALTY 24
/** @brief Fixed per-pass overhead (occurrence-equivalents) charged per merge
 *         level, modeling the pass-loop and node-dispatch cost so shallower
 *         trees also win on small sections. */
#define ZXC_HUF_NUDGE_LEVEL_COST 64
/** @} */

/** @name Space-speed section selection
 *
 *  Section encodings are selected at EVERY level by pricing each candidate
 *  with a Lagrangian cost `J = compressed_size + decode_tax` and taking the
 *  minimum (Kraken-style `J = R + lambda*D` with a linear per-byte
 *  decode-time model). The tax charges the DECODE time a candidate adds over
 *  the RAW copy path, expressed in bytes:
 *  `tax = (n_decoded_bytes * PREM) >> 8`. Only the premium is per-level:
 *
 *  - Below DENSITY, `PREM_HUF = 8` (3.125%, the historical `>> 5` margin)
 *    and `PREM_RLE = 16` (6.25%): RLE decodes slower than a copy on short
 *    repeated strings.
 *  - At DENSITY and above the physical premiums apply: `PREM_HUF = 4` (1.56%
 *    -- the entropy decoder costs ~0.5 ns/B over a raw copy, so ~1 byte of
 *    size buys ~30 ns of decode; validated on silesia: ~0.8 pt of ratio for
 *    ~3% decode vs the legacy margin) and `PREM_RLE = 1` (0.39%: RLE decodes
 *    at near copy speed, only a token tax to break ties toward RAW).
 *  @{ */
/** @brief Decode tax of a candidate: `n` decoded bytes at premium `prem` (Q8). */
#define ZXC_SS_TAX(n, prem_q8) (((size_t)(n) * (size_t)(prem_q8)) >> 8)
/**
 * @brief Per-level RLE-vs-RAW decode premium (Q8) for the space-speed selector.
 *
 * Feeds @ref ZXC_SS_TAX, which charges an RLE candidate `n * premium >> 8`
 * decode-tax bytes over the RAW copy path. Below @ref ZXC_LEVEL_DENSITY the
 * premium is `256 >> ZXC_RLE_MARGIN_SHIFT` (6.25%): RLE decodes slower
 * than RAW on short repeated strings. At @ref ZXC_LEVEL_DENSITY
 * and above the premium is 1 (0.39%), a tie-breaker toward RAW.
 *
 * @param[in] level Compression level.
 * @return Decode premium in Q8 (RLE decode-tax bytes per 256 decoded bytes).
 */
static inline int zxc_ss_prem_rle_q8(const int level) {
    return (level >= ZXC_LEVEL_DENSITY) ? 1 : (256 >> ZXC_RLE_MARGIN_SHIFT);
}
/**
 * @brief Per-level Huffman/PivCo-vs-RAW decode premium (Q8) for the space-speed
 *        selector.
 *
 * Feeds @ref ZXC_SS_TAX, which charges a Huffman literal (or token) candidate
 * `n * premium >> 8` decode-tax bytes over the RAW copy path, the level's
 * lambda folded with the entropy decoder's cost. Below @ref ZXC_LEVEL_DENSITY
 * the premium is `256 >> ZXC_HUF_MARGIN_SHIFT` (8 = 3.125%), matching the
 * historical Huffman margin against a RAW baseline. At @ref ZXC_LEVEL_DENSITY
 * and above the physical premium 4 (1.56%) applies, trading more decode time for
 * ratio (the entropy decoder costs ~0.5 ns/B over a raw copy; validated on
 * silesia).
 *
 * @param[in] level Compression level.
 * @return Decode premium in Q8 (Huffman decode-tax bytes per 256 decoded bytes).
 */
static inline int zxc_ss_prem_huf_q8(const int level) {
    return (level >= ZXC_LEVEL_DENSITY) ? 4 : (256 >> ZXC_HUF_MARGIN_SHIFT);
}
/** @} */
/** @brief Absolute floor (in literals) below which a Huffman candidate is
 *         never evaluated.
 *
 *         Frozen byte-stability threshold. The value was originally derived
 *         from v6 wire geometry (128-byte lengths table + 6-byte sub-stream
 *         sizes) under the pre-Lagrangian `huf_total < baseline * (M-1)/M`
 *         call-site rule; neither input exists in v7 (sub-stream sizes are
 *         derived, selection uses J = size + lambda * tax), but raising or
 *         lowering the floor changes which blocks pick Huffman and therefore
 *         the emitted archive bytes, so it stays frozen at the historical
 *         value rather than being re-derived. */
#define ZXC_HUF_MIN_LITERALS 139
/** @} */

/**
 * @brief Compression parameters of a @ref zxc_cctx, the private form of what
 *        zxc_cctx_set_param() / zxc_cctx_set_dict() / zxc_cctx_set_progress()
 *        configure. Zero means the default for level and block_size.
 */
typedef struct {
    int n_threads;
    int level;
    size_t block_size;
    int checksum_enabled;
    int seekable;
    int favor_decode_speed; /* growth budget in percent, 0 = off */
    int favor_encode_speed; /* 1 = on */
    const void* dict;
    size_t dict_size;
    const void* dict_huf;
    zxc_progress_callback_t progress_cb;
    void* user_data;
} zxc_cparams_t;

/** @brief Decompression parameters of a @ref zxc_dctx; see @ref zxc_cparams_t. */
typedef struct {
    int n_threads;
    int checksum_enabled;
    const void* dict;
    size_t dict_size;
    const void* dict_huf;
    zxc_progress_callback_t progress_cb;
    void* user_data;
} zxc_dparams_t;

/** @brief Dictionary length from a (possibly NULL) parameter struct.
 *
 *  Gated on @c dict itself: no dictionary pointer means no dictionary, whatever
 *  the sibling fields hold. Macros rather than functions because the compression
 *  and decompression option structs carry these fields without sharing a type. */
#define ZXC_OPTS_DICT_SIZE(o) (((o) && (o)->dict) ? (o)->dict_size : (size_t)0)
/** @brief Shared literal Huffman table, gated on @c dict the same way. */
#define ZXC_OPTS_DICT_HUF(o) \
    (((o) && (o)->dict && (o)->dict_size > 0) ? (const uint8_t*)(o)->dict_huf : NULL)
/** @brief Compression level, 0 meaning the default. */
#define ZXC_OPTS_LEVEL(o, dflt) (((o) && (o)->level != 0) ? (o)->level : (dflt))
/** @brief Block size, 0 meaning the default. */
#define ZXC_OPTS_BLOCK_SIZE(o, dflt) (((o) && (o)->block_size > 0) ? (o)->block_size : (dflt))

/** @brief Encoder Huffman code-length cap for a compression @p level: levels below
 *         ::ZXC_LEVEL_ULTRA use ::ZXC_HUF_MAX_CODE_LEN_DENSITY, ::ZXC_LEVEL_ULTRA uses
 *         the full ::ZXC_HUF_MAX_CODE_LEN_ULTRA ceiling (denser codes, slower decode).
 *         Applies to both literal and token Huffman; the decoder always supports the
 *         ceiling, so lower-level streams decode unchanged. */
static inline int zxc_huf_enc_max_code_len(const int level) {
    return (level >= ZXC_LEVEL_ULTRA) ? ZXC_HUF_MAX_CODE_LEN_ULTRA : ZXC_HUF_MAX_CODE_LEN_DENSITY;
}

/** @brief A live symbol and its weight, the package-merge sort key. */
typedef struct {
    uint32_t w;  /**< Frequency. */
    int16_t sym; /**< Byte value. */
} zxc_huf_pm_leaf_t;

/** @brief Per-level item bound: at most leaves + paired packages from the
 *         previous level. */
#define ZXC_HUF_PM_LEVEL_BOUND (2 * ZXC_HUF_NUM_SYMBOLS)

/** @brief Package-merge workspace: the leaf weights, two rolling levels of item
 *         weights, and what the trace-back reads. */
typedef struct {
    uint32_t w[3][ZXC_HUF_PM_LEVEL_BOUND];
    int count[ZXC_HUF_MAX_CODE_LEN_ULTRA]; /**< Items of each level. */
    /** Packages among the first i items of each level. */
    uint16_t packs[ZXC_HUF_MAX_CODE_LEN_ULTRA][ZXC_HUF_PM_LEVEL_BOUND];
} zxc_huf_pm_ws_t;

/** @brief Scratch size (bytes) for ::zxc_huf_build_code_lengths. */
#define ZXC_HUF_BUILD_SCRATCH_SIZE sizeof(zxc_huf_pm_ws_t)

/** @brief Slot-ledger DP bound, coarse symbols per plane axis; the nudge groups
 *         symbols to stay under it. */
#define ZXC_HUF_NUDGE_DP_M 64
/** @brief States of one DP level: symbols placed, by internal nodes open. */
#define ZXC_HUF_NUDGE_DP_PLANE ((ZXC_HUF_NUDGE_DP_M + 1) * (ZXC_HUF_NUDGE_DP_M / 2 + 1))

/** @brief Workspace of ::zxc_huf_nudge_code_lengths: tables and DP planes, once a
 *         10 KiB frame and a per-block allocation. */
typedef struct {
    zxc_huf_pm_ws_t pm;                        /**< Rebuilds at reduced caps. */
    uint64_t pf[ZXC_HUF_NUM_SYMBOLS + 1];      /**< Canonical-order prefix sums. */
    uint64_t pf_rank[ZXC_HUF_NUM_SYMBOLS + 1]; /**< Frequency-rank prefix sums. */
    uint64_t pfg[ZXC_HUF_NUDGE_DP_M + 1];      /**< Group-mass prefix sums. */
    uint64_t jcur[ZXC_HUF_NUDGE_DP_PLANE];     /**< DP plane. */
    uint64_t jnxt[ZXC_HUF_NUDGE_DP_PLANE];     /**< Next plane. */
    /** Per-level arrival choice, c <= ZXC_HUF_NUDGE_DP_M. */
    uint8_t arrive[ZXC_HUF_MAX_CODE_LEN_ULTRA * ZXC_HUF_NUDGE_DP_PLANE];
    /** Last dyadic block of a run, by half the open slots and the run length. */
    uint8_t last[ZXC_HUF_NUDGE_DP_M / 2 + 1][ZXC_HUF_NUDGE_DP_M + 1];
    zxc_huf_pm_leaf_t leaves[ZXC_HUF_NUM_SYMBOLS]; /**< Live symbols, sorted. */
    int16_t sym_order[ZXC_HUF_NUM_SYMBOLS];        /**< Symbols by descending frequency. */
    uint8_t cand[4][ZXC_HUF_NUM_SYMBOLS];          /**< Candidate code lengths. */
} zxc_huf_nudge_ws_t;

/** @brief Scratch size (bytes) for ::zxc_huf_nudge_code_lengths. */
#define ZXC_HUF_NUDGE_SCRATCH_SIZE sizeof(zxc_huf_nudge_ws_t)

/**
 * @brief The four DP partitions the optimal parser carves out of opt_scratch.
 *
 * One definition shared by compute_cctx_layout(), which reserves the region,
 * and zxc_lz77_optimal_parse_spl(), which carves it: the two cannot drift.
 */
static ZXC_ALWAYS_INLINE void zxc_opt_dp_sizes(const size_t chunk_size, size_t* RESTRICT sz_dp,
                                               size_t* RESTRICT sz_pl, size_t* RESTRICT sz_po,
                                               size_t* RESTRICT sz_bm) {
    *sz_dp = ZXC_ALIGN_CL((chunk_size + 1) * sizeof(uint32_t));
    *sz_pl = ZXC_ALIGN_CL((chunk_size + 1) * sizeof(uint16_t));
    *sz_po = ZXC_ALIGN_CL((chunk_size + 1) * sizeof(uint16_t));
    *sz_bm = ZXC_ALIGN_CL(ZXC_BITMAP_WORDS(chunk_size + 1) * sizeof(uint64_t));
}

/** @name Block Size Helpers
 *  @brief Runtime helpers for variable block sizes.
 *  @{ */

/**
 * @brief Integer log-base-2 for a 32-bit value.
 * @param v Must be a power of two (returns 0 for zero).
 * @return Floor of log2(v).
 */
static ZXC_ALWAYS_INLINE uint32_t zxc_log2_u32(const uint32_t v) {
#ifdef _MSC_VER
    unsigned long index;
    return (v == 0) ? 0 : (_BitScanReverse(&index, v) ? index : 0);
#else
    return (v == 0) ? 0 : (uint32_t)(31 - __builtin_clz(v));
#endif
}

/**
 * @brief Branchless bit_ceil: smallest power of two >= v, clamped to ZXC_BLOCK_SIZE_MIN.
 * @param[in] v Input size (must be > 0).
 * @return Smallest power of two >= @p v, clamped up to @ref ZXC_BLOCK_SIZE_MIN.
 */
static ZXC_ALWAYS_INLINE size_t zxc_block_size_ceil(const size_t v) {
    uint64_t x = (uint64_t)v - 1;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    x |= x >> 32;
    x++;
    const size_t bs = (size_t)x;
    return (bs < ZXC_BLOCK_SIZE_MIN) ? ZXC_BLOCK_SIZE_MIN : bs;
}

/**
 * @brief Validates a block size.
 * Must be a power of two in [ZXC_BLOCK_SIZE_MIN, ZXC_BLOCK_SIZE_MAX].
 * @param[in] bs Block size to validate.
 * @return 1 if valid, 0 otherwise.
 */
static ZXC_ALWAYS_INLINE int zxc_validate_block_size(const size_t bs) {
    return bs >= ZXC_BLOCK_SIZE_MIN && bs <= ZXC_BLOCK_SIZE_MAX && (bs & (bs - 1)) == 0;
}
/** @} */

/** @} */ /* end of File Format Constants */

/**
 * @struct zxc_lz77_params_t
 * @brief Search parameters for LZ77 compression levels.
 *
 * Each compression level maps to a specific set of parameters that control the
 * trade-off between compression speed and ratio.  Higher search depths and lazy
 * matching improve ratio at the expense of throughput; larger step values
 * accelerate literal scanning but may miss short matches.
 */
typedef struct {
    /** Maximum number of candidates explored in the hash chain per position.
     *  Higher values find better matches but increase CPU cost linearly. */
    int search_depth;

    /** "Good enough" match length: once a match reaches this threshold the
     *  chain walk stops immediately, avoiding wasted effort on an already
     *  excellent match. */
    int sufficient_len;

    /** Enable lazy matching.  When set, after finding a match at position
     *  @c ip the compressor probes @c ip+1 (and @c ip+2 for level >= 4) to
     *  see if a longer match exists.  If so, a literal is emitted and the
     *  better match is taken instead.  Improves ratio but costs extra work. */
    int use_lazy;

    /** Maximum number of candidates explored during lazy evaluation (same
     *  semantics as @ref search_depth but applied to the ip+1 / ip+2 probes).
     *  Only meaningful when @ref use_lazy is non-zero. */
    int lazy_attempts;

    /** Skip lazy evaluation when the current match length already reaches
     *  this threshold: a match this long is unlikely to be beaten at the
     *  next byte.  Set to 0 when @ref use_lazy is disabled. */
    int lazy_len_threshold;

    /** Base step size when advancing through unmatched literals.
     *  1 = test every byte (best ratio), 4 = skip aggressively (fastest). */
    uint32_t step_base;

    /** Acceleration factor for step size: @c step = step_base + (distance >> step_shift).
     *  A larger value keeps the step conservative (grows slowly with distance);
     *  a smaller value ramps up quickly, skipping more in long literal runs. */
    uint32_t step_shift;

    /** Shortest match distance the parser may emit; 1 = unconstrained. Skipped
     *  candidates do not end the chain walk, which continues to a legal one
     *  further back. See @ref ZXC_LZ_MINDIST. */
    uint32_t min_offset;

    /** Longest match re-emitted as inline pieces (zxc_spl_match_split_block), in the
     *  token's units (length - ZXC_LZ_MIN_MATCH_LEN); <= ZXC_SPL_INLINE_ML_CODE
     *  disables. SPL levels only. */
    uint8_t split_max;
} zxc_lz77_params_t;

/**
 * @brief Retrieves LZ77 compression parameters based on the specified compression level.
 *
 * This inline function returns the appropriate LZ77 parameters configuration
 * for the given compression level.
 *
 * @param[in] level Compression level; out-of-range values clamp to level 1.
 * @return The tuning tuple for that level.
 */
static ZXC_ALWAYS_INLINE zxc_lz77_params_t zxc_get_lz77_params(const int level) {
    // The distance floor stops at level 5: the slow levels keep every distance.
    // Default match splitting at levels 3-5 only: 1-2 are PAK; favor_decode_speed
    // also reaches 6-7.
    // Levels 3-5: for the blocks that keep the chain (see zxc_spl_parse); the
    // knobs of the other parses follow this function.
    // search_depth, sufficient_len, use_lazy, lazy_attempts, lazy_len_threshold, step_base,
    // step_shift, min_offset, split_max
    static const zxc_lz77_params_t table[7] = {
        {3, 16, 0, 0, 0, 4, 4, ZXC_LZ_MINDIST, 0},        // fallback
        {3, 16, 0, 0, 0, 4, 4, ZXC_LZ_MINDIST, 0},        // level 1
        {3, 18, 0, 0, 0, 3, 6, ZXC_LZ_MINDIST, 0},        // level 2
        {3, 16, 1, 4, 128, 1, 4, ZXC_LZ_MINDIST, 33},     // level 3
        {3, 18, 1, 4, 128, 1, 5, ZXC_LZ_MINDIST, 24},     // level 4
        {64, 256, 1, 16, 128, 1, 8, ZXC_LZ_MINDIST, 23},  // level 5
        {64, 256, 0, 0, 0, 1, 8, 1, 0}                    // level 6
    };
    return (level >= ZXC_LEVEL_ULTRA)
               ? (zxc_lz77_params_t){128, 256, 0, 0, 0, 1, 8, 1, 0}
               : table[level < ZXC_LEVEL_FASTEST ? ZXC_LEVEL_FASTEST : level];
}

/** @brief Shape of the row parse at one level: see zxc_lz77_row_parse_spl_impl(). */
typedef struct {
    uint8_t row_log;         /**< log2 of the slots of a row */
    uint8_t row_bits;        /**< address bits of the rows */
    uint8_t step_shift;      /**< see zxc_lz77_params_t::step_shift */
    uint8_t split_max;       /**< see zxc_lz77_params_t::split_max */
    uint8_t lazy_next_len;   /**< a match shorter than this is challenged at ip + 1; 0: none */
    uint8_t lazy_end_len;    /**< a match shorter than this is challenged from its end; 0: none */
    uint16_t sufficient_len; /**< see zxc_lz77_params_t::sufficient_len */
} zxc_row_params_t;

/** @brief Row parse at @p level, 4 or 5. Level 4 searches at more positions than
 *         its chain parse and challenges its shortest matches only: each one
 *         left in place is a sequence more to decode. With @p fast
 *         (ZXC_C_FAVOR_ENCODE_SPEED), level 4 drops that challenge and level 5
 *         takes the rows of level 4. */
static ZXC_ALWAYS_INLINE zxc_row_params_t zxc_get_row_params(const int level, const int fast) {
    if (level <= ZXC_LEVEL_BALANCED)
        return (zxc_row_params_t){.row_log = ZXC_LZ_ROW_LOG_L4,
                                  .row_bits = ZXC_LZ_ROW_BITS_L4,
                                  .step_shift = 6,
                                  .split_max = 28,
                                  .lazy_next_len = (uint8_t)(fast ? 0 : 7),
                                  .lazy_end_len = 0,
                                  .sufficient_len = 32};
    return (zxc_row_params_t){.row_log = (uint8_t)(fast ? ZXC_LZ_ROW_LOG_L4 : ZXC_LZ_ROW_LOG_L5),
                              .row_bits = (uint8_t)(fast ? ZXC_LZ_ROW_BITS_L4 : ZXC_LZ_ROW_BITS_L5),
                              .step_shift = 8,
                              .split_max = 23,
                              .lazy_next_len = 0,
                              .lazy_end_len = 128,
                              .sufficient_len = 256};
}

/**
 * @enum zxc_block_type_t
 * @brief Block types, i.e. which encoder produced a block's payload.
 *
 * - `ZXC_BLOCK_RAW` (0): stored as-is. Used when the data is incompressible or
 *   when compressing it would make the block bigger.
 * - `ZXC_BLOCK_SPL` (1): the general path, LZ77 plus bitpacked sequences,
 *   levels 3 and up. Carries 0, 4 or 8 bytes of section descriptors depending
 *   on which streams need an explicit compressed size.
 * - `ZXC_BLOCK_PAK` (2): the speed path, levels 1 and 2. Fixed 4-byte sequence
 *   records and always-RAW literals make every section size derivable from the
 *   header, so it carries no descriptor at all.
 * - `ZXC_BLOCK_SEK` (254): seek table, groups of 64 blocks (u64 anchor, u32
 *   sizes). Sits between the EOF block and the file footer.
 * - `ZXC_BLOCK_EOF` (255): end-of-file marker.
 */
typedef enum {
    ZXC_BLOCK_RAW = 0,
    ZXC_BLOCK_SPL = 1,
    ZXC_BLOCK_PAK = 2,
    ZXC_BLOCK_SEK = 254,
    ZXC_BLOCK_EOF = 255
} zxc_block_type_t;

/**
 * @enum zxc_section_encoding_t
 * @brief Specifies the encoding methods used for internal data sections.
 *
 * These modes determine how specific components (like literals, match lengths,
 * or offsets) are stored within a block.
 * - `ZXC_SECTION_ENCODING_RAW`: Data is stored uncompressed.
 * - `ZXC_SECTION_ENCODING_RLE`: Run-Length Encoding.
 * - `ZXC_SECTION_ENCODING_HUFFMAN`: canonical Huffman in the PivCo layout
 *   (level-ordered branch runs, max 11-bit codes -- FORMAT.md section 5.2.1).
 *   Valid for the literal stream (`enc_lit`, level >= 6) and the token
 *   stream (`enc_tok`, level 7) of SPL blocks.
 * - `ZXC_SECTION_ENCODING_HUFFMAN_DICT`: same payload as HUFFMAN but the
 *   128-byte code-lengths header is omitted: codes come from the shared
 *   table carried by the dictionary (.zxd). Only valid for `enc_lit` of SPL
 *   blocks in dictionary-compressed archives; requires the same dictionary
 *   (content + table, bound by dict_id) at decode time.
 */
typedef enum {
    ZXC_SECTION_ENCODING_RAW = 0,
    ZXC_SECTION_ENCODING_RLE = 1,
    ZXC_SECTION_ENCODING_HUFFMAN = 2,
    ZXC_SECTION_ENCODING_HUFFMAN_DICT = 3
} zxc_section_encoding_t;

/**
 * @struct zxc_gnr_header_t
 * @brief Header specific to General (LZ-based) compression blocks.
 *
 * This header follows the main block header when the block type is SPL/PAK. It
 * describes the layout of sequences and literals.
 *
 * @var zxc_gnr_header_t::n_sequences
 * The total count of LZ sequences in the block.
 * @var zxc_gnr_header_t::n_literals
 * The total count of literal bytes.
 * @var zxc_gnr_header_t::enc_lit
 * Encoding method used for the literal stream.
 * @var zxc_gnr_header_t::enc_tok
 * SPL only: encoding of the token section, whose bytes each pack a literal
 * length and a match length nibble. Only RAW and HUFFMAN (level 7) occur.
 * @var zxc_gnr_header_t::enc_mlen
 * Reserved, written 0 and ignored on decode. Match lengths have no stream of
 * their own: they share the token byte and spill into the extras.
 * @var zxc_gnr_header_t::enc_off
 * SPL only: width of the offset stream (1 = 1-byte, 0 = 2-byte). PAK has no
 * offset stream, so it writes 0 and ignores the field on decode.
 */
typedef struct {
    uint32_t n_sequences;  // Number of sequences
    uint32_t n_literals;   // Number of literals
    uint8_t enc_lit;       // Literal stream encoding
    uint8_t enc_tok;       // Token section encoding (SPL only)
    uint8_t enc_mlen;      // Reserved (see above)
    uint8_t enc_off;       // Offset stream width (SPL only; ignored on decode in PAK)
} zxc_gnr_header_t;

/**
 * ============================================================================
 * MEMORY & ENDIANNESS HELPERS
 * ============================================================================
 * Functions to handle unaligned memory access and Little Endian conversion.
 */

/**
 * @brief Reads a little-endian 16-bit value from a possibly unaligned address.
 *
 * The memcpy is what makes the unaligned read defined; compilers fold it into
 * a single load. Byte-swapped on big-endian hosts, so the wire stays LE.
 *
 * @param[in] p Address to read from.
 * @return The value, in host order.
 */
static ZXC_ALWAYS_INLINE uint16_t zxc_le16(const void* p) {
    uint16_t v;
    ZXC_MEMCPY(&v, p, sizeof(v));
#ifdef ZXC_BIG_ENDIAN
    return ZXC_BSWAP16(v);
#else
    return v;
#endif
}

/**
 * @brief Reads a little-endian 32-bit value from a possibly unaligned address.
 *
 * The memcpy is what makes the unaligned read defined; compilers fold it into
 * a single load. Byte-swapped on big-endian hosts, so the wire stays LE.
 *
 * @param[in] p Address to read from.
 * @return The value, in host order.
 */
static ZXC_ALWAYS_INLINE uint32_t zxc_le32(const void* p) {
    uint32_t v;
    ZXC_MEMCPY(&v, p, sizeof(v));
#ifdef ZXC_BIG_ENDIAN
    return ZXC_BSWAP32(v);
#else
    return v;
#endif
}

/**
 * @brief Reports whether a block leans on back-references shorter than
 *        @ref ZXC_LZ_MINDIST.
 *
 * Asks one question per sampled position: is there a 4-byte repeat inside the
 * distance the floor would forbid? Blocks that answer yes often -- periodic
 * runs, JSON keys, XML tags -- lose size and decode time under it.
 *
 * @param[in] blk  Block payload, past any dictionary prefix.
 * @param[in] size Payload size in bytes.
 * @return 1 when the block must keep its short distances, 0 when the floor is safe.
 */
static ZXC_ALWAYS_INLINE int zxc_block_is_short_dist_bound(const uint8_t* const blk,
                                                           const size_t size) {
    const size_t d_max = ZXC_LZ_MINDIST;
    // Too small to sample, and too small to gain: keep every distance.
    if (size < d_max + sizeof(uint32_t)) return 1;

    size_t want = size / ZXC_LZ_MINDIST_PROBE_PER_KB;
    if (want < ZXC_LZ_MINDIST_PROBE_MIN) want = ZXC_LZ_MINDIST_PROBE_MIN;
    if (want > ZXC_LZ_MINDIST_PROBE_MAX) want = ZXC_LZ_MINDIST_PROBE_MAX;
    size_t stride = size / want;
    if (stride < d_max) stride = d_max;

    const size_t planned = (size - sizeof(uint32_t) - d_max) / stride + 1;
    const size_t bar = (size_t)ZXC_LZ_MINDIST_MAX_SHORT_PCT * planned;

    size_t samples = 0;
    size_t hits = 0;
    for (size_t i = d_max; i + sizeof(uint32_t) <= size; i += stride) {
        const uint32_t cur = zxc_le32(blk + i);
        samples++;
        for (size_t d = 1; d < d_max; d++) {
            if (zxc_le32(blk + i - d) == cur) {
                hits++;
                break;
            }
        }
        if (hits * 100U > bar) return 1;                           // can only rise
        if ((hits + (planned - samples)) * 100U <= bar) return 0;  // out of reach
    }
    return hits * 100U > bar;
}

/**
 * @brief Reads a little-endian 64-bit value from a possibly unaligned address.
 *
 * The memcpy is what makes the unaligned read defined; compilers fold it into
 * a single load. Byte-swapped on big-endian hosts, so the wire stays LE.
 *
 * @param[in] p Address to read from.
 * @return The value, in host order.
 */
static ZXC_ALWAYS_INLINE uint64_t zxc_le64(const void* p) {
    uint64_t v;
    ZXC_MEMCPY(&v, p, sizeof(v));
#ifdef ZXC_BIG_ENDIAN
    return ZXC_BSWAP64(v);
#else
    return v;
#endif
}

/**
 * @brief Writes a 16-bit value little-endian to a possibly unaligned address.
 *
 * Mirror of zxc_le16(): the memcpy makes the unaligned store defined, and the
 * value is byte-swapped on big-endian hosts so the wire stays LE.
 *
 * @param[out] p Address to write to, at least 2 bytes.
 * @param[in]  v Value, in host order.
 */
static ZXC_ALWAYS_INLINE void zxc_store_le16(void* p, const uint16_t v) {
#ifdef ZXC_BIG_ENDIAN
    const uint16_t s = ZXC_BSWAP16(v);
    ZXC_MEMCPY(p, &s, sizeof(s));
#else
    ZXC_MEMCPY(p, &v, sizeof(v));
#endif
}

/**
 * @brief Writes a 32-bit value little-endian to a possibly unaligned address.
 *
 * Mirror of zxc_le32(); see zxc_store_le16() for the memcpy and endianness
 * rationale.
 *
 * @param[out] p Address to write to, at least 4 bytes.
 * @param[in]  v Value, in host order.
 */
static ZXC_ALWAYS_INLINE void zxc_store_le32(void* p, const uint32_t v) {
#ifdef ZXC_BIG_ENDIAN
    const uint32_t s = ZXC_BSWAP32(v);
    ZXC_MEMCPY(p, &s, sizeof(s));
#else
    ZXC_MEMCPY(p, &v, sizeof(v));
#endif
}

/**
 * @brief Writes a 64-bit value little-endian to a possibly unaligned address.
 *
 * Mirror of zxc_le64(); see zxc_store_le16() for the memcpy and endianness
 * rationale.
 *
 * @param[out] p Address to write to, at least 8 bytes.
 * @param[in]  v Value, in host order.
 */
static ZXC_ALWAYS_INLINE void zxc_store_le64(void* p, const uint64_t v) {
#ifdef ZXC_BIG_ENDIAN
    const uint64_t s = ZXC_BSWAP64(v);
    ZXC_MEMCPY(p, &s, sizeof(s));
#else
    ZXC_MEMCPY(p, &v, sizeof(v));
#endif
}

/**
 * @brief Computes the 1-byte checksum for block headers.
 *
 * Multiply, then fold from the top. Flipping bit @c i moves the product by exactly
 * `+/- (ZXC_HASH_GOLDEN64 << i)`, and no shift of that constant leaves 0x00 or 0xFF
 * in the top byte, so the carry cannot absorb it: every single-bit error is caught,
 * not merely likely to be. Folding from the top is required - a product's low bits
 * depend only on the input's low bits.
 *
 * @param[in] p The 8 header bytes to hash.
 * @return The checksum byte.
 */
static ZXC_ALWAYS_INLINE uint8_t zxc_hash8(const uint8_t* p) {
    const uint64_t h = (zxc_le64(p) ^ ZXC_HASH_GOLDEN64) * ZXC_HASH_GOLDEN64;

    return (uint8_t)(h >> 56);
}

/**
 * @brief Block header integrity (FORMAT.md Sec 4.1, 7.1): checksum byte matches,
 *        Block Flags and Reserved are 0.
 *
 * @param[in] p The 8 header bytes, checksum included.
 * @return 1 when the header is sound, 0 otherwise.
 */
static ZXC_ALWAYS_INLINE int zxc_block_header_ok(const uint8_t* p) {
    uint8_t temp[ZXC_BLOCK_HEADER_SIZE];
    ZXC_MEMCPY(temp, p, ZXC_BLOCK_HEADER_SIZE);
    temp[7] = 0;  // The checksum covers the header with its own byte zeroed
    return p[7] == zxc_hash8(temp) && (p[1] | p[2]) == 0;
}

/**
 * @brief Computes the 2-byte checksum for file and dictionary headers.
 *
 * Two multiplies in a chain: the first half is mixed, the second is added and
 * mixed again. Every bit flip shifts the result by a fixed amount, and the
 * constants are such that no 1- or 2-bit error leaves the top halfword
 * unchanged (proven by the test suite). Summing two products instead let one
 * bit per half cancel. Order matters: ZXC_HASH_MULT64 inside, ZXC_HASH_GOLDEN64
 * outside; swapped, 38 bit pairs can cancel.
 *
 * @param[in] p The 16 header bytes; bytes 14..15 must already be zero.
 * @return The checksum halfword.
 */
static ZXC_ALWAYS_INLINE uint16_t zxc_hash16(const uint8_t* p) {
    const uint64_t h1 = (zxc_le64(p) ^ ZXC_HASH_MULT64) * ZXC_HASH_MULT64;

    return (uint16_t)(((h1 + zxc_le64(p + 8) + ZXC_HASH_GOLDEN64) * ZXC_HASH_GOLDEN64) >> 48);
}

/**
 * @brief Writes the file header checksum (bytes 14-15) over the other 14 bytes.
 *
 * @param[in,out] h The 16-byte file header.
 */
static ZXC_ALWAYS_INLINE void zxc_file_header_sign(uint8_t* h) {
    zxc_store_le16(h + 14, 0);
    zxc_store_le16(h + 14, zxc_hash16(h));
}

/**
 * @brief Copies exactly 16 bytes as one vector move where the ISA has one.
 *
 * SSE2 on x86, NEON on ARM, memcpy elsewhere. Fixed width: the caller must
 * have 16 readable and 16 writable bytes.
 *
 * @param[out] dst Pointer to the destination memory block.
 * @param[in] src Pointer to the source memory block.
 */
static ZXC_ALWAYS_INLINE void zxc_copy16(void* dst, const void* src) {
#if defined(ZXC_USE_AVX2) || defined(ZXC_USE_AVX512) || defined(ZXC_USE_SSE2)
    // x86 SSE2/AVX2/AVX512: Single 128-bit unaligned load/store
    _mm_storeu_si128((__m128i*)dst, _mm_loadu_si128((const __m128i*)src));
#elif defined(ZXC_USE_NEON64) || defined(ZXC_USE_NEON32)
    vst1q_u8((uint8_t*)dst, vld1q_u8((const uint8_t*)src));
#else
    ZXC_MEMCPY(dst, src, 16);
#endif
}

/**
 * @brief Copies 32 bytes from source to destination using SIMD when available.
 *
 * Uses AVX2/AVX-512, two SSE2/NEON halves, two 16-byte halves on fast-misaligned
 * RISC-V without V, otherwise one 32-byte memcpy.
 *
 * @param[out] dst Pointer to the destination memory block.
 * @param[in] src Pointer to the source memory block.
 */
static ZXC_ALWAYS_INLINE void zxc_copy32(void* dst, const void* src) {
#if defined(ZXC_USE_AVX2) || defined(ZXC_USE_AVX512)
    // AVX2/AVX512: Single 256-bit (32 byte) unaligned load/store
    _mm256_storeu_si256((__m256i*)dst, _mm256_loadu_si256((const __m256i*)src));
#elif defined(ZXC_USE_SSE2)
    const __m128i a = _mm_loadu_si128((const __m128i*)src);
    const __m128i b = _mm_loadu_si128((const __m128i*)((const uint8_t*)src + 16));
    _mm_storeu_si128((__m128i*)dst, a);
    _mm_storeu_si128((__m128i*)((uint8_t*)dst + 16), b);
#elif defined(ZXC_USE_NEON64) || defined(ZXC_USE_NEON32)
    const uint8x16_t a = vld1q_u8((const uint8_t*)src);
    const uint8x16_t b = vld1q_u8((const uint8_t*)src + 16);
    vst1q_u8((uint8_t*)dst, a);
    vst1q_u8((uint8_t*)dst + 16, b);
#elif defined(__riscv_misaligned_fast) && !defined(__riscv_vector)
    uint8_t a[16], b[16];
    ZXC_MEMCPY(a, src, 16);
    ZXC_MEMCPY(b, (const uint8_t*)src + 16, 16);
    ZXC_MEMCPY(dst, a, 16);
    ZXC_MEMCPY((uint8_t*)dst + 16, b, 16);
#else
    ZXC_MEMCPY(dst, src, 32);
#endif
}

// Portable De Bruijn ctz for compilers without a bit-scan builtin; x must be
// non-zero. Always compiled so the unit tests can check every bit position:
// no CI compiler reaches the #else branches that use them.
static ZXC_ALWAYS_INLINE int zxc_ctz32_debruijn(const uint32_t x) {
    static const int DeBruijn32[32] = {0,  1,  28, 2,  29, 14, 24, 3,  30, 22, 20,
                                       15, 25, 17, 4,  8,  31, 27, 13, 23, 21, 19,
                                       16, 7,  26, 12, 18, 6,  11, 5,  10, 9};
    return DeBruijn32[((uint32_t)((x & (0U - x)) * 0x077CB531U)) >> 27];
}

static ZXC_ALWAYS_INLINE int zxc_ctz64_debruijn(const uint64_t x) {
    // Table and multiplier must come from the same sequence (0x03F79D71B4CB0A89).
    static const int Debruijn64[64] = {
        0,  1,  48, 2,  57, 49, 28, 3,  61, 58, 50, 42, 38, 29, 17, 4,  62, 55, 59, 36, 53, 51,
        43, 22, 45, 39, 33, 30, 24, 18, 12, 5,  63, 47, 56, 27, 60, 41, 37, 16, 54, 35, 52, 21,
        44, 32, 23, 11, 46, 26, 40, 15, 34, 20, 31, 10, 25, 14, 19, 9,  13, 8,  7,  6};
    return Debruijn64[((x & (0ULL - x)) * 0x03F79D71B4CB0A89ULL) >> 58];
}

/**
 * @brief Counts trailing zeros, returning 32 for a zero input.
 *
 * The zero case is the reason for the guard: both `__builtin_ctz` and
 * `_BitScanForward` leave the result undefined there.
 *
 * @param[in] x Value to scan.
 * @return Trailing zero count, in [0, 32].
 */
static ZXC_ALWAYS_INLINE int zxc_ctz32(const uint32_t x) {
    if (x == 0) return 32;
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(x);
#elif defined(_MSC_VER)
    unsigned long r;
    _BitScanForward(&r, x);
    return (int)r;
#else
    return zxc_ctz32_debruijn(x);
#endif
}

/**
 * @brief Counts trailing zeros, returning 64 for a zero input.
 *
 * The zero case is the reason for the guard: both `__builtin_ctzll` and
 * `_BitScanForward64` leave the result undefined there.
 *
 * @param[in] x Value to scan.
 * @return Trailing zero count, in [0, 64].
 */
static ZXC_ALWAYS_INLINE int zxc_ctz64(const uint64_t x) {
    if (x == 0) return 64;
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long r;
    _BitScanForward64(&r, x);
    return (int)r;
#elif defined(_MSC_VER)
    // Use two 32-bit scans to avoid fragile 64-bit De Bruijn multiplication.
    unsigned long r;
    const uint32_t lo = (uint32_t)x;
    if (_BitScanForward(&r, lo)) return (int)r;
    _BitScanForward(&r, (uint32_t)(x >> 32));
    return 32 + (int)r;
#else
    return zxc_ctz64_debruijn(x);
#endif
}

/** @brief @p x rotated right by @p r bits, @p r in [0, 32). */
static ZXC_ALWAYS_INLINE uint32_t zxc_rotr32(const uint32_t x, const uint32_t r) {
    return (x >> r) | (x << ((32 - r) & 31));
}

/** @brief @p x rotated right by @p r bits, @p r in [0, 64). */
static ZXC_ALWAYS_INLINE uint64_t zxc_rotr64(const uint64_t x, const uint32_t r) {
    return (x >> r) | (x << ((64 - r) & 63));
}

/** @brief Blocks in @p total_decomp bytes of @p block_size: the seek table's entry
 *  count, which the SEK header's field (table size modulo 2^32) cannot give. */
static ZXC_ALWAYS_INLINE uint64_t zxc_seek_block_count(const uint64_t total_decomp,
                                                       const size_t block_size) {
    // A shift, block_size being a header power of two: no 64-bit division on 32-bit
    // hosts. Not (total + bs - 1) >> s, which wraps near 2^64 on a forged footer.
    if (UNLIKELY(!block_size)) return 0;
    const int s = zxc_ctz32((uint32_t)block_size);
    return (total_decomp >> s) + ((total_decomp & (block_size - 1)) != 0);
}

// ============================================================================
// COMPRESSION CONTEXT & STRUCTS
// ============================================================================

// INTERNAL API
// ------------

/**
 * @brief Calculates a 32-bit hash for a given input buffer.
 *
 * Pass @p seed 0 for a standalone checksum. A non-zero @p seed derives one
 * checksum from another: the first 64-bit hash is folded to 32 bits, and that
 * fold is all the seed carries. So
 * `zxc_checksum(b, bn, zxc_checksum(a, an, 0, m), m)` is a two-stage value over
 * the pair (a, b), not the checksum of `a || b`; the two differ. Use it to bind
 * two buffers under one id, never to hash a split buffer incrementally.
 *
 * @param[in] input Pointer to the data buffer.
 * @param[in] len Length of the data in bytes.
 * @param[in] seed 0, a previous 32-bit checksum (zero-extended), or a block index.
 * @param[in] hash_method Checksum algorithm identifier (e.g., ZXC_CHECKSUM_RAPIDHASH).
 * @return The calculated 32-bit hash value.
 */
static ZXC_ALWAYS_INLINE uint32_t zxc_checksum(const void* RESTRICT input, const size_t len,
                                               const uint64_t seed, const uint8_t hash_method) {
    (void)hash_method; /* single algorithm for now; extend when adding more */
    const uint64_t hash = rapidhash_withSeed(input, len, seed);

    return (uint32_t)(hash ^ (hash >> (sizeof(uint32_t) * CHAR_BIT)));
}

/**
 * @brief Folds a data block's 32-bit checksum into the running archive digest.
 *
 * The digest, stored after the source size in the file footer when checksums are
 * on, is this fold over every block in stream order: an ordered 64-bit identity
 * of the archive that a reordered or altered block changes. Verified on a full
 * decode, never on a range read. Seed 0 for the first block.
 *
 * The checksum is spread across 64 bits, XORed into the accumulator, then
 * mum-folded (64x64 multiply, XOR of the two 128-bit halves). The result is a 64-bit digest that is
 * sensitive to the order and content of all blocks.
 */
static ZXC_ALWAYS_INLINE uint64_t zxc_digest_combine(const uint64_t acc,
                                                     const uint32_t block_checksum) {
    const uint64_t a = acc ^ ((uint64_t)block_checksum + 1U) * ZXC_HASH_GOLDEN64;
    const uint64_t b = ZXC_HASH_XORSHIFT64;
#if defined(__SIZEOF_INT128__)
    const __uint128_t r = (__uint128_t)a * b;
    return (uint64_t)r ^ (uint64_t)(r >> 64);
#else
    const uint64_t alo = (uint32_t)a, ahi = a >> 32, blo = (uint32_t)b, bhi = b >> 32;
    const uint64_t lolo = alo * blo, lohi = alo * bhi, hilo = ahi * blo, hihi = ahi * bhi;
    const uint64_t cross = (lolo >> 32) + (uint32_t)lohi + (uint32_t)hilo;
    const uint64_t hi = hihi + (lohi >> 32) + (hilo >> 32) + (cross >> 32);
    const uint64_t lo = (cross << 32) | (uint32_t)lolo;
    return lo ^ hi;
#endif
}

/**
 * @brief Writes a SPL sub-header followed by its section descriptors.
 *
 * They hold only the two sizes the header cannot imply, and are 0, 4 or 8 bytes
 * wide accordingly.
 *
 * @param[out] dst      Pointer to the destination buffer.
 * @param[in]  rem      The remaining space in the destination buffer.
 * @param[in]  gh       Pointer to the generic header structure to write.
 * @param[in]  lit_comp Compressed size of the literal section.
 * @param[in]  tok_comp Compressed size of the token section.
 * @return The number of bytes written, or a negative error code if the buffer
 *         is too small.
 */
int zxc_write_spl_header_and_desc(uint8_t* RESTRICT dst, const size_t rem,
                                  const zxc_gnr_header_t* RESTRICT gh, const uint32_t lit_comp,
                                  const uint32_t tok_comp);

/**
 * @brief Reads a SPL sub-header and its section descriptors from a source buffer.
 *
 * Sizes absent from the descriptors are reconstructed from the header, so both
 * outputs are always populated.
 *
 * @param[in]  src      Pointer to the source buffer.
 * @param[in]  len      The length of the source buffer available for reading.
 * @param[out] gh       Pointer to the generic header structure to populate.
 * @param[out] lit_comp Receives the literal section's compressed size.
 * @param[out] tok_comp Receives the token section's compressed size.
 * @return Bytes consumed (header + table), or a negative zxc_error_t code.
 */
int zxc_read_spl_header_and_desc(const uint8_t* RESTRICT src, const size_t len,
                                 zxc_gnr_header_t* RESTRICT gh, uint32_t* RESTRICT lit_comp,
                                 uint32_t* RESTRICT tok_comp);

/**
 * @brief Writes a PAK sub-header. PAK carries no section descriptors.
 *
 * @param[out] dst Pointer to the destination buffer.
 * @param[in]  rem Remaining size available in the destination buffer.
 * @param[in]  gh  Pointer to the GNR header structure containing header information.
 * @return The number of bytes written, or a negative error code on failure.
 */
int zxc_write_pak_header(uint8_t* RESTRICT dst, const size_t rem,
                         const zxc_gnr_header_t* RESTRICT gh);

/**
 * @brief Reads a PAK sub-header from a buffer.
 *
 * @param[in]  src Pointer to the source buffer containing the record data.
 * @param[in]  len Length of the source buffer in bytes.
 * @param[out] gh  Pointer to a zxc_gnr_header_t structure to store the parsed header.
 * @return ZXC_OK on success, or a negative zxc_error_t code on failure.
 */
int zxc_read_pak_header(const uint8_t* RESTRICT src, const size_t len,
                        zxc_gnr_header_t* RESTRICT gh);

// ============================================================================
// Huffman codec for the SPL literal stream (level >= 6).
//
// On-disk layout, decoder geometry and tunables: see
// @ref ZXC_HUF_MAX_CODE_LEN_ULTRA and the surrounding "Huffman Codec Constants"
// group above.
// ============================================================================

/**
 * @brief Build length-limited canonical Huffman code lengths from a frequency table.
 *
 * Uses the boundary package-merge algorithm capped at `ZXC_HUF_MAX_CODE_LEN_ULTRA`.
 * Symbols with `freq[i] == 0` get `code_len[i] == 0`; others receive a value
 * in `[1, ZXC_HUF_MAX_CODE_LEN_ULTRA]`.
 *
 * @param[in]  freq     Frequency table of length `ZXC_HUF_NUM_SYMBOLS`.
 * @param[out] code_len Output code-length array of length `ZXC_HUF_NUM_SYMBOLS`.
 * @param[in]  scratch  Optional caller-owned scratch buffer of at least
 *                      ::ZXC_HUF_BUILD_SCRATCH_SIZE bytes. If `NULL`, the
 *                      function allocates its own working memory and frees
 *                      it before returning.
 * @param[in]  max_code_len Code-length ceiling in `[1, ZXC_HUF_MAX_CODE_LEN_ULTRA]`;
 *                      package-merge is run for this many levels (see
 *                      ::zxc_huf_enc_max_code_len for the per-level value).
 * @return `ZXC_OK` on success, negative `zxc_error_t` code on failure.
 */
int zxc_huf_build_code_lengths(const uint32_t* RESTRICT freq, uint8_t* RESTRICT code_len,
                               void* RESTRICT scratch, int max_code_len);

/**
 * @brief Optionally reshape freshly built code lengths for faster PivCo decode.
 *
 * Explores a small set of Kraft-exact alternatives to @p code_len (a greedy
 * slot-ledger walk toward power-of-two class counts, package-merge rebuilds
 * at reduced depth caps, and the slot-ledger dynamic program at a coarse
 * granularity picked from the alphabet size) and prices each against the
 * modeled decode cost of zxc_pivco_decode_core. The cheapest candidate that
 * clears the adoption guard (<= +::ZXC_HUF_NUDGE_BITS_PERMIL ratio cost AND
 * <= ::ZXC_HUF_NUDGE_MERGE_Q8 modeled level-touches) replaces @p code_len;
 * otherwise the array is left byte-for-byte untouched, so a rejected nudge
 * emits an archive identical to the unadjusted encoder. Coarse-DP candidates
 * may pad the tree with zero-frequency "ghost" leaves on unused byte values;
 * the wire carries them as empty runs.
 *
 * Encoder policy only: any adopted output is canonical, Kraft-exact and capped
 * at @p max_code_len, so the wire format and every deployed decoder are
 * unaffected. Compiled once in the primary variant (ISA-independent decision
 * code), guaranteeing cross-ISA identical archives. Cost is a few hundred
 * microseconds per table at most (DP plane sizes are capped by the coarse
 * granularity), which the ULTRA-only and trainer call sites absorb.
 *
 * @param[in]     freq         Frequency table of length `ZXC_HUF_NUM_SYMBOLS`.
 * @param[in,out] code_len     Lengths from ::zxc_huf_build_code_lengths.
 * @param[in]     scratch      Optional, 8-byte aligned: the workspace, when
 *                             @p scratch_cap reaches ::ZXC_HUF_NUDGE_SCRATCH_SIZE
 *                             (else it is allocated for the call).
 * @param[in]     scratch_cap  Bytes at @p scratch.
 * @param[in]     max_code_len Cap the caller built with (level cap).
 * @return 1 if @p code_len was adjusted, 0 if kept.
 */
int zxc_huf_nudge_code_lengths(const uint32_t* RESTRICT freq, uint8_t* RESTRICT code_len,
                               void* RESTRICT scratch, size_t scratch_cap, int max_code_len);

/**
 * @brief Modeled (bits, level-touches) decode cost of one code-length vector.
 *
 * Introspection hook for the nudge's cost model (exact, canonical-order
 * frequency weighting); the unit tests cross-check it against the real
 * tree built by the decoder. @p code_len must be structurally valid.
 */
void zxc_huf_nudge_cost(const uint8_t* RESTRICT code_len, const uint32_t* RESTRICT freq,
                        uint64_t* RESTRICT bits, uint64_t* RESTRICT touches);

/**
 * @brief Pack per-symbol code lengths into the 128-byte (4-bit nibble) header.
 *
 * Nibble order follows the byte: `code_len[2*i]` low, `code_len[2*i + 1]` high.
 * Lengths above 15 are silently truncated, so the caller must have capped at
 * `ZXC_HUF_MAX_CODE_LEN_ULTRA` (<= 15) first.
 *
 * @param[in]  code_len Per-symbol lengths, `ZXC_HUF_NUM_SYMBOLS` entries.
 * @param[out] out      `ZXC_HUF_TABLE_SIZE` bytes of packed header.
 */
void zxc_huf_pack_lengths(const uint8_t* RESTRICT code_len, uint8_t* RESTRICT out);

/**
 * @brief Unpack and structurally validate a 128-byte packed lengths header.
 *
 * Inverts ::zxc_huf_pack_lengths and checks the two structural invariants: no
 * length above `ZXC_HUF_MAX_CODE_LEN_ULTRA`, and at least one symbol present.
 * Kraft consistency is not checked here; the tree build does that later.
 *
 * @param[in]  in       128-byte packed header.
 * @param[out] code_len Per-symbol lengths, `ZXC_HUF_NUM_SYMBOLS` entries.
 * @return `ZXC_OK`, or `ZXC_ERROR_CORRUPT_DATA` if a length is too large or the
 *         table is empty.
 */
int zxc_huf_unpack_lengths(const uint8_t* RESTRICT in, uint8_t* RESTRICT code_len);

// --------------------------------------------------------------------------
// PivCo-Huffman section codec (enc 2/3)
//
// Layout from PivCo-Huffman by Marcin Zukowski
// (https://github.com/MarcinZukowski/pivco-huffman); implemented
// independently here. See zxc_huffman.c for the codec.
//
// Same code bits as canonical Huffman, reordered by tree LEVEL: for each
// internal node in BFS order, its branch bits (one per symbol routed through
// it, LSB-first, byte-aligned). No size fields - the decoder derives every run
// length from the root count and popcounts. Decoding is bottom-up level merges,
// shuffle-parallel and gather-free.
// --------------------------------------------------------------------------

/** @brief Extra scratch slack required past `n` by the PivCo decoder. */
#define ZXC_PIVCO_SCRATCH_PAD 32

/** @brief Exact encoded size (bytes) of a PivCo section for this histogram and
 *  code lengths; includes the 128-byte lengths header when @p with_header. */
size_t zxc_huf_calc_size(const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                         int with_header);

/** @brief Encode a PivCo literal section (128-byte lengths header + payload). */
int zxc_huf_encode_section(const uint8_t* RESTRICT literals, size_t n_literals,
                           const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                           uint8_t* RESTRICT dst, size_t dst_cap);

/** @brief Unpack a dict table's packed lengths and prebuild its tree, codes and
 *  code lengths, once per frame. */
int zxc_huf_dict_tree_build(const uint8_t* RESTRICT packed_lengths, zxc_pivco_tree_t* RESTRICT tree,
                            uint32_t* RESTRICT codes, uint8_t* RESTRICT code_len);

/** @brief zxc_huf_calc_size for a dict section: prebuilt @p tree, no header. */
size_t zxc_huf_calc_size_dict(const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                              const zxc_pivco_tree_t* RESTRICT tree);

/** @brief Encode a PivCo section against a prebuilt dict tree/codes (no header). */
int zxc_huf_encode_section_dict(const uint8_t* RESTRICT literals, size_t n_literals,
                                const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                                const zxc_pivco_tree_t* RESTRICT tree,
                                const uint32_t* RESTRICT codes, uint8_t* RESTRICT dst,
                                size_t dst_cap);

/** @brief Decode a PivCo literal section into @p dst (exactly @p n bytes).
 *  @p dst needs ZXC_PAD_SIZE slack, @p scratch at least n + ZXC_PIVCO_SCRATCH_PAD. */
int zxc_huf_decode_section(const uint8_t* RESTRICT payload, size_t payload_size,
                           uint8_t* RESTRICT dst, size_t n, uint8_t* RESTRICT scratch);

/** @brief Decode a PivCo dict section against a prebuilt dict @p tree. */
int zxc_huf_decode_section_dict(const uint8_t* RESTRICT payload, size_t payload_size,
                                uint8_t* RESTRICT dst, size_t n,
                                const zxc_pivco_tree_t* RESTRICT tree, uint8_t* RESTRICT scratch);

// ---------------------------------------------------------------------------
// Compression / decompression context.
//
// The context owns the working buffers (hash table, sequence buffers, scratch)
// that encoder and decoder reuse across blocks. It stays private - the public
// APIs already wrap it opaquely - so the layout can evolve (cache-line
// placement, extra scratch arenas) without breaking the ABI.
// ---------------------------------------------------------------------------

/**
 * @brief What a parse leaves in `hash_table` and `chain_table`: the next block
 *        clears what it would misread, see zxc_lz_open_block().
 */
typedef enum {
    ZXC_LZ_TABLES_CHAIN = 0, /**< Epoch-marked heads and chain links; also the initial state. */
    ZXC_LZ_TABLES_DUAL,      /**< The same heads, and the long-hash table in `chain_table`. */
    ZXC_LZ_TABLES_ROW        /**< Tags over `hash_table`, row positions in `chain_table`. */
} zxc_lz_tables_t;

/**
 * @struct zxc_cctx_t
 * @brief Compression / decompression context.
 *
 * Holds the buffers reused across blocks to avoid repeated allocations.
 *
 * **Key fields:**
 * - @c hash_table: epoch-tagged positions (`ZXC_LZ_HASH_SIZE` * 4 bytes).
 * - @c hash_tags:  8-bit tags for fast match rejection
 *   (`ZXC_LZ_HASH_SIZE` * 1 byte).
 * - @c chain_table: collision chain storing the *previous* occurrence of a
 *   hash, forming a linked list per bucket and enabling history traversal.
 * - @c epoch: drives "lazy hash table invalidation". Instead of memset-ing
 *   the hash table for every block, we store `(epoch << offset_bits) | offset`; an
 *   entry whose stored epoch differs from `ctx->epoch` is treated as empty.
 * - @c lz_tables: the levels 3 to 5 keep other structures in the two tables on
 *   some blocks; it names what the last block left there.
 */
typedef struct {
    // Hot zone: random access / high frequency.
    // Kept at the start to ensure they reside in the first cache line (64 bytes).
    uint32_t* hash_table;      /**< Hash table for LZ77 match positions (epoch|pos). */
    uint8_t* hash_tags;        /**< Split tag table for fast match rejection (8-bit tags). */
    uint16_t* chain_table;     /**< Chain table for collision resolution. */
    void* memory_block;        /**< Single allocation block owner. */
    uint32_t epoch;            /**< Current epoch for lazy hash table invalidation. */
    zxc_lz_tables_t lz_tables; /**< What the last parse left in the two tables. */

    // Warm zone: sequential access per sequence.
    uint32_t* buf_sequences; /**< Buffer for sequence records (packed: LL(8)|ML(8)|Offset(16)). */
    uint8_t* buf_tokens;     /**< Buffer for token sequences. */
    uint16_t* buf_offsets;   /**< Buffer for offsets. */
    uint8_t* buf_extras;     /**< Buffer for extra lengths (vbytes for LL/ML). */
    uint8_t* buf_split;      /**< Match-splitting scratch, one byte per sequence. */
    zxc_spl_match_split_hist_t* buf_split_hist; /**< Match-splitting escape histograms. */
    uint8_t* literals;                          /**< Buffer for literal bytes. */

    // Cold zone: configuration / scratch / resizeable.
    uint8_t* lit_buffer;               /**< Scratch buffer for literals (RLE / Huffman). */
    size_t lit_buffer_cap;             /**< Current capacity of the scratch buffer. */
    uint8_t* work_buf;                 /**< Padded scratch buffer for buffer-API decompression. */
    size_t work_buf_cap;               /**< Capacity of the work buffer. */
    uint8_t* tok_buffer;               /**< Decode scratch for a Huffman-coded SPL token
                                            section (enc_tok == HUFFMAN); NULL on compress.
                                            Heap decode contexts defer it (with pivco_scratch)
                                            to the first entropy section, see entropy_block. */
    size_t tok_buffer_cap;             /**< Capacity of tok_buffer in bytes. */
    uint8_t* pivco_scratch;            /**< Level ping-pong scratch for PivCo decode. */
    size_t pivco_scratch_cap;          /**< Capacity of pivco_scratch in bytes. */
    void* entropy_block;               /**< Lazy allocation backing tok_buffer + pivco_scratch
                                            (heap decode contexts, first entropy block only).
                                            NULL on compress contexts and static workspaces.
                                            Freed by zxc_cctx_free. */
    uint8_t* opt_scratch;              /**< Optimal-parser DP scratch (level >= 6 only,
                                            lazy-allocated, packs dp/parent_len/parent_off/actions).
                                            Also the Huffman code-length builder's and
                                            nudge's scratch (::ZXC_HUF_NUDGE_SCRATCH_SIZE). */
    size_t opt_scratch_cap;            /**< Current capacity of opt_scratch in bytes. */
    uint8_t* opt_long;                 /**< Long-match chains, level >= 6 only. */
    uint32_t opt_long_epoch;           /**< opt_long epoch: per block, never restored. */
    uint32_t opt_long_bits;            /**< opt_long head bits: from the block size, not
                                            from a larger workspace kept for it. */
    int checksum_enabled;              /**< 1 if checksum calculation/verification is enabled. */
    int compression_level;             /**< Compression level. */
    uint8_t split_budget_pct;          /**< ZXC_C_FAVOR_DECODE_SPEED: growth budget in
                                            percent, 0 = off. */
    uint8_t encode_speed;              /**< ZXC_C_FAVOR_ENCODE_SPEED: 1 = on. */
    size_t dict_size;                  /**< Dictionary prefill size (0 = no dictionary). */
    uint8_t* dict_buffer;              /**< [dict | data] concat scratch carved from memory_block
                                            when dict_size > 0 (NULL otherwise). */
    size_t dict_buffer_cap;            /**< Capacity of dict_buffer in bytes (0 = none). */
    zxc_dict_huf_state_t* dict_huf;    /**< Tree-at-attach state (PivCo tree + codes + code
                                            lengths), carved from the workspace only when
                                            dict_size > 0 (NULL otherwise); built once by
                                            zxc_cctx_attach_dict_huf. Valid iff dict_huf_tree_ok. */
    uint64_t dict_buffer_gen;          /**< Identity of the dictionary at the start of
                                            dict_buffer (0 = unknown, reload). */
    struct zxc_dict_snap_s* dict_snap; /**< Seeded-table snapshot (compression with a
                                            dictionary), NULL if none. */
    uint32_t* lit_freq_acc;            /**< Trainer hook: when non-NULL, the SPL encoder
                                            accumulates post-LZ literal byte frequencies here
                                            (256 entries). NULL outside dictionary training. */

    // Block-size derived parameters (computed once at init).
    size_t chunk_size;    /**< Effective block size in bytes. */
    uint32_t offset_bits; /**< log2(chunk_size) - governs epoch_mark shift. */
    uint32_t offset_mask; /**< (1U << offset_bits) - 1 */
    uint32_t max_epoch;   /**< 1U << (32 - offset_bits) */
    int dict_huf_tree_ok; /**< 1 when *dict_huf is built and valid. */
} zxc_cctx_t;

/**
 * @brief Tables as seeded from a dictionary, restored instead of re-seeding
 *        (see zxc_lz_begin_block). One allocation: header, tables, chain, dict.
 */
typedef struct zxc_dict_snap_s {
    size_t capacity;      /**< Largest dictionary it holds. */
    size_t dict_size;     /**< Size of @c dict (0 = none). */
    size_t n;             /**< List mode: live slots after seeding. */
    uint64_t dict_gen;    /**< Identity of @c dict (0 = unknown, compare bytes). */
    uint64_t input_gen;   /**< Identity of the current input's dictionary (0 = unknown). */
    uint32_t offset_bits; /**< ctx->offset_bits the entries were encoded with. */
    uint32_t epoch;       /**< Copy mode: epoch the copied entries carry. */
    int use_hash5;        /**< Hash variant the entries were computed with. */
    int valid;            /**< 1 when @c tables and @c chain hold a snapshot. */
    int copy;             /**< 1: whole-table copy; 0: list of live slots. */
    uint16_t* chain;      /**< chain_table[0, stable) after seeding. */
    uint8_t* tables;      /**< Copy mode: hash_table then hash_tags. List mode: slots,
                               positions (16-bit each) then tags. */
    uint8_t* dict;        /**< Copy of the dictionary, to recognise it. */
    // Long chains of the optimal parser (levels 6-7), kept in opt_long between blocks.
    uint16_t* long_heads;   /**< Per chain, 2^long_cap_bits head positions; NULL below level 6. */
    uint16_t* long_chain;   /**< Per chain, links over [0, capacity). */
    uint32_t long_cap_bits; /**< log2 of the entries of one long_heads table. */
    uint32_t long_bits;     /**< Head bits the long chains were hashed with; 0 = none. */
    uint32_t long_epoch;    /**< opt_long_epoch while opt_long holds them alone; 0 = not. */
} zxc_dict_snap_t;

/** @brief Most live slots in list mode; more use copy mode. */
#define ZXC_DICT_SNAP_LIST_MAX (ZXC_LZ_HASH_SIZE / 8)

/** @brief Bytes of @c tables: the larger of the two modes. */
#define ZXC_DICT_SNAP_TABLES_SIZE (ZXC_LZ_HASH_SIZE * (sizeof(uint32_t) + sizeof(uint8_t)))

/** @brief Snapshot bytes zxc_cctx_init allocates for @p dict_size (0 = none). */
size_t zxc_dict_snap_size(size_t dict_size, size_t chunk_size, int level);

/**
 * @brief Initialises a ZXC compression / decompression context in place.
 *
 * Allocates the internal buffers (hash table, sequence buffers, scratch) sized
 * for @p chunk_size and the requested @p mode.
 *
 * @param[out] ctx               Context to initialise.
 * @param[in]  chunk_size        Block size driving buffer sizing.
 * @param[in]  mode              1 for compression, 0 for decompression.
 * @param[in]  level             Compression level (ignored when @p mode == 0).
 * @param[in]  checksum_enabled  Non-zero to enable checksum computation.
 * @param[in]  dict_size         Dictionary prefill size; when > 0 an extra
 *                               [dict | data] concat buffer is carved into the
 *                               workspace and @c ctx->dict_buffer is set; with
 *                               @p mode == 1, a snapshot is also allocated.
 *
 * @return @c ZXC_OK on success, or a negative @ref zxc_error_t code (notably
 *         @c ZXC_ERROR_MEMORY on allocation failure). @p ctx is cleared either
 *         way, so zxc_cctx_free() may follow a failure.
 */
int zxc_cctx_init(zxc_cctx_t* ctx, const size_t chunk_size, const int mode, const int level,
                  const int checksum_enabled, const size_t dict_size);

/**
 * @brief Attach the shared dictionary literal table to an initialised context.
 *
 * Validates the 128-byte packed code-lengths header and builds the PivCo tree
 * and codes once into the context, for every block to reuse. @p lengths need only be valid
 * during this call (everything is copied into the context workspace). A NULL
 * @p lengths is a no-op.
 *
 * @return @ref ZXC_OK on success, @ref ZXC_ERROR_CORRUPT_DATA if the lengths
 *         header is structurally invalid (bad nibble, Kraft inequality).
 */
int zxc_cctx_attach_dict_huf(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT lengths);

/**
 * @brief Returns the byte count that @ref zxc_cctx_init would allocate for
 *        the given parameters.
 *
 * Used by the static-cctx public API to size a caller-supplied workspace
 * before calling @ref zxc_cctx_init_in_workspace.
 *
 * @param[in] chunk_size  Block size in bytes (must satisfy
 *                        @ref zxc_validate_block_size).
 * @param[in] mode        1 = compression, 0 = decompression.
 * @param[in] level       Compression level (only consulted when @p mode == 1).
 * @param[in] dict_size   Dictionary prefill size; when > 0 the figure includes
 *                        the [dict | data] concat buffer.
 * @return Size in bytes, or 0 if the parameters are invalid.
 */
size_t zxc_cctx_compute_workspace_size(const size_t chunk_size, const int mode, const int level,
                                       const size_t dict_size);

/**
 * @brief Initialises a compression / decompression context inside a
 *        caller-supplied workspace.
 *
 * Identical to @ref zxc_cctx_init except that the persistent buffer is
 * carved out of @p workspace instead of being @c ZXC_ALIGNED_MALLOC'd
 * internally.  @p workspace must be cache-line aligned and at least as
 * large as @ref zxc_cctx_compute_workspace_size for the same parameters.
 *
 * The caller owns @p workspace and must keep it alive for the lifetime of
 * @p ctx.  @ref zxc_cctx_free becomes a no-op for contexts initialised
 * this way (the workspace is not freed by the library).
 *
 * @param[out] ctx               Context to initialise (zeroed on entry).
 * @param[in]  workspace         Caller-allocated, cache-line-aligned buffer.
 * @param[in]  workspace_size    Capacity of @p workspace in bytes.
 * @param[in]  chunk_size        Block size in bytes.
 * @param[in]  mode              1 = compression, 0 = decompression.
 * @param[in]  level             Compression level (ignored when @p mode == 0).
 * @param[in]  checksum_enabled  Non-zero to enable checksum computation.
 * @param[in]  dict_size         Dictionary prefill size; when > 0 the workspace
 *                               must include the [dict | data] concat buffer and
 *                               @c ctx->dict_buffer is set into it.
 * @param[in]  defer_entropy_scratch  Non-zero (heap decode contexts only) to
 *                               leave the tok/PivCo decode scratch out of the
 *                               partition; it is then lazily allocated by
 *                               @ref zxc_cctx_alloc_entropy_scratch on the
 *                               first entropy section. Static workspaces must
 *                               pass 0 (no-allocation contract).
 * @return @c ZXC_OK on success, @c ZXC_ERROR_DST_TOO_SMALL if the workspace
 *         is too small, or another negative @ref zxc_error_t.
 */
int zxc_cctx_init_in_workspace(zxc_cctx_t* RESTRICT ctx, void* RESTRICT workspace,
                               const size_t workspace_size, const size_t chunk_size, const int mode,
                               const int level, const int checksum_enabled, const size_t dict_size,
                               const int defer_entropy_scratch);

/**
 * @brief Lazily allocates the decode-side entropy scratch (tok_buffer +
 *        pivco_scratch) for a heap context initialised with deferral.
 *
 * No-op when the scratch is already present (static workspaces pre-carve it;
 * subsequent entropy blocks reuse the first allocation). The block is owned
 * by the context (@c entropy_block) and released by @ref zxc_cctx_free.
 *
 * @return @ref ZXC_OK, or @ref ZXC_ERROR_MEMORY on allocation failure.
 */
int zxc_cctx_alloc_entropy_scratch(zxc_cctx_t* ctx);

/**
 * @brief Releases the internal buffers owned by a context.
 *
 * Does NOT free @p ctx itself - the caller owns the struct storage. The
 * context may safely be re-initialised with zxc_cctx_init() afterwards.
 *
 * @param[in,out] ctx Context whose buffers should be released.
 */
void zxc_cctx_free(zxc_cctx_t* ctx);

/**
 * @brief Decompresses one chunk through the runtime ISA dispatch.
 *
 * Un-suffixed entry point: it loads the resolved variant pointer (`_default`,
 * `_avx2`, `_avx512`, ...), running the one-time CPU detection on the first
 * call, and routes to the dict variant when the context carries a dictionary.
 *
 * @param[in]  ctx         Context holding the decode state and dictionary, if any.
 * @param[in]  src         Compressed chunk.
 * @param[in]  src_sz      Size of @p src in bytes.
 * @param[out] dst         Destination buffer.
 * @param[in]  dst_cap     Capacity of @p dst.
 * @param[in]  block_index Frame position of the block: checksum seed, 0 for the block API.
 * @return Bytes decoded (> 0), or a negative @ref zxc_error_t.
 */
int zxc_decompress_chunk_wrapper(const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                 const size_t src_sz, uint8_t* RESTRICT dst, const size_t dst_cap,
                                 const uint64_t block_index);
int zxc_decompress_chunk_wrapper_dict(const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                      const size_t src_sz, uint8_t* RESTRICT dst,
                                      const size_t dst_cap, const uint64_t block_index);
/** @brief Exact-capacity variant for the safe block API; dispatch table only. */
int zxc_decompress_chunk_wrapper_safe(const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                      const size_t src_sz, uint8_t* RESTRICT dst,
                                      const size_t dst_cap, const uint64_t block_index);

/**
 * @brief Compresses one chunk through the runtime ISA dispatch.
 *
 * Counterpart of zxc_decompress_chunk_wrapper(): same lazily-resolved variant
 * pointer, same one-time CPU detection on the first call.
 *
 * @param[in,out] ctx         Compression context: configuration and working buffers.
 * @param[in]     src         Raw data to compress.
 * @param[in]     src_sz      Size of @p src in bytes.
 * @param[out]    dst         Destination buffer.
 * @param[in]     dst_cap     Capacity of @p dst.
 * @param[in]     block_index Frame position of the block: checksum seed, 0 for the block API.
 * @return Bytes written (> 0), or a negative @ref zxc_error_t.
 */
int zxc_compress_chunk_wrapper(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                               const size_t src_sz, uint8_t* RESTRICT dst, const size_t dst_cap,
                               const uint64_t block_index);

/**
 * @brief Fixed-output twin of zxc_compress_chunk_wrapper(): compresses as much
 *        of @p src as fits in @p dst_cap bytes into one block.
 *
 * @param[in,out] ctx         Compression context, carved for all of @p src.
 * @param[in]     src         Input, prefixed by the dictionary content when one is active.
 * @param[in]     src_sz      Size of @p src, that prefix included.
 * @param[out]    dst         Destination buffer.
 * @param[in]     dst_cap     Output size to fill, the checksum included when enabled.
 * @param[in]     block_index Checksum seed.
 * @param[out]    consumed    Input bytes the block holds, the prefix excluded.
 * @return Bytes written (> 0), or a negative @ref zxc_error_t.
 */
int zxc_compress_chunk_destsize(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                const size_t src_sz, uint8_t* RESTRICT dst, const size_t dst_cap,
                                const uint64_t block_index, size_t* RESTRICT consumed);

/** @brief @ref zxc_compress_block, its checksum seeded with @p block_index (public entry: 0). */
int64_t zxc_compress_block_at(zxc_cctx* cctx, const void* RESTRICT src, size_t src_size,
                              void* RESTRICT dst, size_t dst_capacity, const zxc_cparams_t* opts,
                              uint64_t block_index);

/** @brief Parameters a public context carries, for the FILE* and push paths. */
const zxc_cparams_t* zxc_cctx_params(const zxc_cctx* cctx);
const zxc_dparams_t* zxc_dctx_params(const zxc_dctx* dctx);

// ---------------------------------------------------------------------------
// Internal frame primitives.
//
// Read/write the ZXC file header, block header and footer. Kept internal:
// exposing them would freeze on-disk details (block_flags layout, footer
// composition) that stay free to evolve until the format is declared stable.
// ---------------------------------------------------------------------------

/**
 * @brief On-disk header structure for a ZXC block (8 bytes, little-endian).
 *
 * @c raw_size is not stored in the header; decoders derive it from Section
 * Descriptors within the compressed payload.
 */
typedef struct {
    uint8_t block_type;      /**< Block type (see @ref zxc_block_type_t). */
    uint8_t block_flags;     /**< Flags (e.g., checksum presence). */
    uint8_t reserved;        /**< Reserved for future protocol extensions. */
    uint8_t header_checksum; /**< Header integrity checksum (1 byte). */
    uint32_t comp_size;      /**< Compressed size excluding this header. */
} zxc_block_header_t;

/**
 * @brief Writes the standard ZXC file header into @p dst.
 *
 * Stores the magic word (little-endian) and the version number into the
 * provided buffer, after checking that it has sufficient capacity.
 *
 * @param[out] dst           Destination buffer.
 * @param[in]  dst_capacity  Total capacity of @p dst in bytes.
 * @param[in]  chunk_size    Block size to encode in the header.
 * @param[in]  has_checksum  Non-zero if the checksum bit must be set.
 * @param[in]  has_dict      Non-zero if the archive needs a dictionary.
 * @param[in]  dict_id       Dictionary ID, stored when @p has_dict.
 * @param[in]  has_seek      Non-zero if the archive will carry a SEK block.
 *
 * @return Number of bytes written (@c ZXC_FILE_HEADER_SIZE) on success,
 *         or @c ZXC_ERROR_DST_TOO_SMALL if @p dst_capacity is insufficient.
 */
int zxc_write_file_header(uint8_t* RESTRICT dst, const size_t dst_capacity, const size_t chunk_size,
                          const int has_checksum, const int has_dict, const uint32_t dict_id,
                          const int has_seek);

/**
 * @brief Validates and reads the ZXC file header from @p src.
 *
 * Checks that the source buffer is large enough to contain a ZXC file header
 * and that the magic word and version number match the expected format.
 *
 * @param[in]  src               Pointer to the source buffer.
 * @param[in]  src_size          Size of the source buffer in bytes.
 * @param[out] out_block_size    Optional pointer that receives the recommended
 *                               block size. May be @c NULL.
 * @param[out] out_has_checksum  Optional pointer that receives the checksum
 *                               flag. May be @c NULL.
 * @param[out] out_has_dict      Optional pointer that receives the dictionary
 *                               flag. May be @c NULL.
 * @param[out] out_dict_id       Optional pointer that receives the dictionary
 *                               ID, 0 when the flag is clear. May be @c NULL.
 * @param[out] out_has_seek      Optional pointer that receives the seek-table
 *                               flag. May be @c NULL.
 *
 * @return @c ZXC_OK on success, or a negative error code (e.g.
 *         @c ZXC_ERROR_SRC_TOO_SMALL, @c ZXC_ERROR_BAD_MAGIC,
 *         @c ZXC_ERROR_BAD_VERSION).
 */
int zxc_read_file_header(const uint8_t* RESTRICT src, const size_t src_size, size_t* out_block_size,
                         int* out_has_checksum, int* out_has_dict, uint32_t* out_dict_id,
                         int* out_has_seek);

/** @brief The verdict on @p n bytes too short for a frame: the header speaks first,
 *  then @ref ZXC_ERROR_SRC_TOO_SMALL. */
static inline int zxc_short_input_verdict(const uint8_t* p, const size_t n) {
    size_t chunk = 0;
    const int rc = zxc_read_file_header(p, n < ZXC_FILE_HEADER_SIZE ? n : ZXC_FILE_HEADER_SIZE,
                                        &chunk, NULL, NULL, NULL, NULL);
    return rc != ZXC_OK ? rc : ZXC_ERROR_SRC_TOO_SMALL;
}

// ---------------------------------------------------------------------------
// Container scan: frames back to back, measured without decoding (FORMAT.md,
// Sec 2.1).
// ---------------------------------------------------------------------------

/**
 * @struct zxc_scan_src_t
 * @brief Where a container scan reads from: memory, or a positioned callback
 *        (the FILE* size query). Offsets are relative to the container start.
 */
typedef struct zxc_scan_src_s {
    /** Reads @p len bytes at @p off; NULL reads from @c data. Returns
     *  @ref ZXC_OK or a negative @ref zxc_error_t. Bounds are checked first. */
    int (*read_at)(const struct zxc_scan_src_s* src, uint64_t off, void* dst, size_t len);
    const uint8_t* data; /**< Container bytes when @c read_at is NULL. */
    void* ctx;           /**< Opaque state for @c read_at. */
    uint64_t size;       /**< Container size in bytes. */
} zxc_scan_src_t;

/** @brief A scan source over @p size bytes of memory at @p data. */
static ZXC_ALWAYS_INLINE zxc_scan_src_t zxc_scan_src_mem(const uint8_t* data, const size_t size) {
    zxc_scan_src_t src = {NULL, data, NULL, (uint64_t)size};
    return src;
}

/** @brief What @ref zxc_scan_container learns about a container. */
typedef struct {
    uint64_t dsize;  /**< Sum of the stored decompressed sizes. */
    uint64_t frames; /**< ZXC frames. */
    int uses_dict;   /**< A frame bound to a dictionary. */
} zxc_container_info_t;

/**
 * @brief Tells whether a frame starts at @p pos.
 *
 * A wrong magic word is @ref ZXC_ERROR_BAD_MAGIC at offset 0, as for a single
 * frame, and @ref ZXC_ERROR_CORRUPT_DATA after one.
 *
 * @param[in] src  Container source.
 * @param[in] pos  Offset just past the previous frame, 0 for the first.
 * @return 1 on a frame, 0 at the end of the input, or a negative @ref zxc_error_t.
 */
int zxc_container_next(const zxc_scan_src_t* src, uint64_t pos);

/**
 * @brief Measures the frame ending at @p end without decoding: its footer's
 *        compressed size gives where it starts.
 *
 * @param[in]  src   Container source.
 * @param[in]  end   Offset just past the frame.
 * @param[out] start Offset of the frame's header.
 * @param[out] info  Its header and footer, checked like zxc_get_frame_info().
 * @param[out] footer_len Footer bytes, digest included; may be NULL.
 * @param[out] has_dict   The header's dictionary flag; may be NULL.
 * @return @ref ZXC_OK, or a negative @ref zxc_error_t.
 */
int zxc_scan_frame(const zxc_scan_src_t* src, uint64_t end, uint64_t* start, zxc_frame_info_t* info,
                   size_t* footer_len, int* has_dict);

/**
 * @brief The frame that must span all of @p src: zxc_get_frame_info() and its
 *        FILE* twin. The header speaks first, then @ref zxc_scan_frame; a frame
 *        starting past offset 0 is @ref ZXC_ERROR_CORRUPT_DATA.
 */
int zxc_scan_whole_frame(const zxc_scan_src_t* src, zxc_frame_info_t* info, size_t* footer_len);

/**
 * @brief Measures a whole container without decoding: frames from the last back
 *        to the first through @ref zxc_scan_frame.
 *
 * @param[in]  src       Container source.
 * @param[in]  req_chunk Block size every frame must declare, 0 for any.
 * @param[out] info      Totals over the container.
 * @return @ref ZXC_OK, or a negative @ref zxc_error_t; an empty container is
 *         @ref ZXC_ERROR_SRC_TOO_SMALL.
 */
int zxc_scan_container(const zxc_scan_src_t* src, size_t req_chunk, zxc_container_info_t* info);

/**
 * @brief Encodes a block header into @p dst.
 *
 * Serialises the contents of a @ref zxc_block_header_t structure into a byte
 * array in little-endian format, after checking that @p dst has sufficient
 * capacity.
 *
 * @param[out] dst           Destination buffer.
 * @param[in]  dst_capacity  Total capacity of @p dst in bytes.
 * @param[in]  bh            Source block header structure to serialise.
 *
 * @return Number of bytes written (@c ZXC_BLOCK_HEADER_SIZE) on success,
 *         or @c ZXC_ERROR_DST_TOO_SMALL if @p dst_capacity is insufficient.
 */
int zxc_write_block_header(uint8_t* RESTRICT dst, const size_t dst_capacity,
                           const zxc_block_header_t* bh);

/**
 * @brief Reads and parses a ZXC block header from @p src.
 *
 * Extracts the block type, flags, reserved fields, and compressed size from
 * the first @c ZXC_BLOCK_HEADER_SIZE bytes of @p src. Multi-byte fields are
 * decoded as little-endian.
 *
 * @param[in]  src       Source buffer holding the encoded block header.
 * @param[in]  src_size  Size of @p src in bytes.
 * @param[out] bh        Block header structure populated with the parsed data.
 *
 * @return @c ZXC_OK on success, @c ZXC_ERROR_SRC_TOO_SMALL if @p src is
 *         smaller than @c ZXC_BLOCK_HEADER_SIZE, or @c ZXC_ERROR_BAD_HEADER on a
 *         bad checksum or non-zero Block Flags / Reserved.
 */
int zxc_read_block_header(const uint8_t* RESTRICT src, const size_t src_size,
                          zxc_block_header_t* bh);

/**
 * @name File footer
 * @brief `[digest(8), with checksums] | original_size | compressed_size | L` (FORMAT.md Sec 8).
 *
 * Sizes on the fewest little-endian bytes (1 to 8); L = (nd - 1) | (nf - 1) << 4
 * gives their lengths, so the footer parses back from the end without the
 * header. A sequential reader computes the one valid footer and compares.
 * @{
 */

/** @brief Fewest little-endian bytes, 1 to 8, that hold @p v. */
static ZXC_ALWAYS_INLINE size_t zxc_uint_bytes(const uint64_t v) {
    size_t n = 1;
    while (n < sizeof(uint64_t) && (v >> (8 * n)) != 0) n++;
    return n;
}

/** @brief Where a frame's footer lies, from what precedes it. */
typedef struct {
    size_t skip;              /**< Digest bytes ahead of the sizes, 0 or 8. */
    size_t nd;                /**< Bytes of original_size. */
    size_t nf;                /**< Bytes of compressed_size. */
    size_t len;               /**< Footer bytes, digest included. */
    uint64_t compressed_size; /**< The frame's bytes, footer included. */
} zxc_footer_layout_t;

/**
 * @brief The footer of a frame whose first @p prefix bytes precede it.
 *
 * compressed_size counts its own bytes: nf is the fewest that hold the total, a
 * unique choice both ends derive.
 */
static ZXC_ALWAYS_INLINE zxc_footer_layout_t zxc_footer_layout(const uint64_t prefix,
                                                               const uint64_t src_size,
                                                               const int checksum_enabled) {
    zxc_footer_layout_t l;
    l.skip = checksum_enabled ? (size_t)ZXC_FILE_DIGEST_SIZE : 0U;
    l.nd = zxc_uint_bytes(src_size);
    const uint64_t base = prefix + l.skip + l.nd + 1;
    l.nf = 1;
    while (zxc_uint_bytes(base + l.nf) > l.nf) l.nf++;
    l.compressed_size = base + l.nf;
    l.len = l.skip + l.nd + l.nf + 1;
    return l;
}

/**
 * @brief Writes the footer of a frame whose first @p prefix bytes precede it.
 *
 * @return Bytes written (@ref ZXC_FILE_FOOTER_MIN_SIZE to
 *         @ref ZXC_FILE_FOOTER_MAX_SIZE, plus the digest when
 *         @p checksum_enabled), or @c ZXC_ERROR_DST_TOO_SMALL.
 */
int zxc_write_file_footer(uint8_t* RESTRICT dst, const size_t dst_capacity, const uint64_t prefix,
                          const uint64_t src_size, const uint64_t digest,
                          const int checksum_enabled);

/**
 * @brief Checks the footer a sequential reader reaches against @p l, the one
 *        the frame implies, on the @p avail bytes it has.
 *
 * Compares only the bytes present: a mismatch is corruption, a matching but
 * short prefix a truncation.
 *
 * @param[in]  footer   The footer bytes read so far.
 * @param[in]  avail    How many there are.
 * @param[in]  l        The layout the frame implies.
 * @param[in]  src_size The decompressed size the footer must store.
 * @param[out] digest   The stored digest, 0 without checksums; may be NULL.
 * @return @ref ZXC_OK, @ref ZXC_ERROR_CORRUPT_DATA or @ref ZXC_ERROR_SRC_TOO_SMALL.
 */
int zxc_check_file_footer(const uint8_t* footer, size_t avail, const zxc_footer_layout_t* l,
                          uint64_t src_size, uint64_t* digest);

/**
 * @brief Parses the sizes back from the end of a frame.
 *
 * @param[in]  end             One past the frame's last byte.
 * @param[in]  avail           Bytes readable before @p end.
 * @param[out] src_size        Stored original size.
 * @param[out] compressed_size Stored compressed size of the frame.
 * @param[out] sizes_len       Bytes of the two sizes and L; the digest, when
 *                             the header announces one, precedes them.
 * @return @ref ZXC_OK, @ref ZXC_ERROR_SRC_TOO_SMALL, or
 *         @ref ZXC_ERROR_CORRUPT_DATA for a malformed lengths byte or a
 *         non-minimal length.
 */
int zxc_parse_file_footer(const uint8_t* end, size_t avail, uint64_t* src_size,
                          uint64_t* compressed_size, size_t* sizes_len);

/** @brief Most bytes a footer spans: the digest and the two longest sizes. */
#define ZXC_FOOTER_MAX_SIZE_WITH_DIGEST (ZXC_FILE_DIGEST_SIZE + ZXC_FILE_FOOTER_MAX_SIZE)

/** @brief Smallest frame: header, the EOF block and the shortest footer. */
#define ZXC_FRAME_MIN_SIZE (ZXC_FILE_HEADER_SIZE + ZXC_BLOCK_HEADER_SIZE + ZXC_FILE_FOOTER_MIN_SIZE)

/** @brief Bytes zxc_read_frame_info() takes from the end of @p total bytes (at
 *  least @ref ZXC_FRAME_MIN_SIZE): all of them past the header and EOF block, up
 *  to @ref ZXC_FOOTER_MAX_SIZE_WITH_DIGEST. */
static inline size_t zxc_frame_tail_len(const uint64_t total) {
    const uint64_t body = total - (ZXC_FILE_HEADER_SIZE + ZXC_BLOCK_HEADER_SIZE);
    return body < ZXC_FOOTER_MAX_SIZE_WITH_DIGEST ? (size_t)body : ZXC_FOOTER_MAX_SIZE_WITH_DIGEST;
}

/**
 * @brief Validates a frame from its header and the end of its bytes: the one
 *        check behind zxc_get_frame_info(), its FILE* twin and the size queries.
 *
 * @param[in]  header     The first @ref ZXC_FILE_HEADER_SIZE bytes.
 * @param[in]  tail       The last @p tail_len bytes of the input.
 * @param[in]  tail_len   @ref zxc_frame_tail_len of @p total.
 * @param[in]  total      Bytes of the whole input.
 * @param[out] info       Filled on success.
 * @param[out] footer_len Footer bytes, digest included; may be NULL.
 * @param[out] has_dict   The header's dictionary flag; may be NULL.
 * @return @ref ZXC_OK, or a negative @ref zxc_error_t.
 */
int zxc_read_frame_info(const uint8_t* header, const uint8_t* tail, size_t tail_len, uint64_t total,
                        zxc_frame_info_t* info, size_t* footer_len, int* has_dict);

/** @brief Copies the fields of @p got that fit the caller's @p info_size bytes. */
static ZXC_ALWAYS_INLINE void zxc_frame_info_copy(zxc_frame_info_t* info, const size_t info_size,
                                                  const zxc_frame_info_t* got) {
    ZXC_MEMCPY(info, got, info_size < sizeof(*got) ? info_size : sizeof(*got));
}
/** @} */

/**
 * @brief Whether a footer's decompressed size is reachable for this archive.
 *
 * The footer is untrusted and its size becomes the caller's allocation, so it is
 * capped by what the archive could physically hold: every block costs at least
 * @ref ZXC_BLOCK_HEADER_SIZE compressed bytes and decodes to at most one block
 * size. The cap also keeps @ref zxc_inplace_margin's block count from
 * overflowing. Every reader that sizes anything from the footer goes through it.
 *
 * @param[in] dsize      Decompressed size read from the footer.
 * @param[in] chunk_size Block size from the file header; never 0 after a
 *                       @ref ZXC_OK from @ref zxc_read_file_header.
 * @param[in] comp_size  Size of the whole archive in bytes.
 * @return 1 when @p dsize is reachable, 0 for a forged footer.
 */
static ZXC_ALWAYS_INLINE int zxc_footer_dsize_plausible(const uint64_t dsize,
                                                        const size_t chunk_size,
                                                        const uint64_t comp_size) {
    return zxc_seek_block_count(dsize, chunk_size) <= comp_size / ZXC_BLOCK_HEADER_SIZE;
}

/**
 * @brief Writes a seek table's block header for @p num_blocks entries.
 *
 * Shared by the writers and by the readers, which compare against it.
 *
 * @param[out] dst          Destination, at least @ref ZXC_BLOCK_HEADER_SIZE bytes.
 * @param[in]  dst_capacity Size of @p dst.
 * @param[in]  num_blocks   Blocks the table indexes.
 * @return @ref ZXC_BLOCK_HEADER_SIZE, or a negative @ref zxc_error_t.
 */
int zxc_seek_table_header(uint8_t* dst, size_t dst_capacity, uint64_t num_blocks);

/**
 * @brief Checks an EOF block header against its one valid form: type 255, every
 *        other field zero, and its header checksum.
 *
 * @param[in] hdr The 8 header bytes, already read as an EOF block.
 * @return @ref ZXC_OK or @ref ZXC_ERROR_BAD_HEADER.
 */
int zxc_check_eof_header(const uint8_t* hdr);

/**
 * @brief Checks the SEK block header the file header announced, on the @p avail
 *        bytes present.
 *
 * A frame admits one header, the one zxc_seek_table_header() writes (reserved
 * bytes zero), compared like the footer. A short footer never matches its start,
 * so a flag set without a table reads as corrupt, not truncated.
 *
 * @param[in]  hdr        Bytes after the EOF block.
 * @param[in]  avail      How many of them are present.
 * @param[in]  total_out  Bytes the frame decoded to.
 * @param[in]  block_size Block size from the file header.
 * @param[out] sek_bytes  Table length in 64 bits (the field only holds its fold);
 *                        may be NULL.
 * @return @ref ZXC_OK, @ref ZXC_ERROR_CORRUPT_DATA or @ref ZXC_ERROR_SRC_TOO_SMALL.
 */
int zxc_check_seek_header(const uint8_t* hdr, size_t avail, uint64_t total_out, size_t block_size,
                          uint64_t* sek_bytes);

// ---------------------------------------------------------------------------
// Seekable cross-TU hooks (defined in zxc_seekable.c, consumed by the
// FILE*-flavored open helper in zxc_driver.c).
// -------------------------------------------------------------------------

/**
 * @brief Hands ownership of a heap-allocated reader context to a seekable
 *        handle.  The context will be released via @c ZXC_FREE when
 *        @ref zxc_seekable_free is called on @p s.
 *
 * Safe to call exactly once per handle.  Intended for thin wrappers that
 * build a @ref zxc_reader_t over their own allocated state
 * (@ref zxc_seekable_open_file) and need that state to outlive the call
 * site.
 *
 * @param[in,out] s    Seekable handle returned by @ref zxc_seekable_open_reader.
 * @param[in]     ctx  Pointer previously returned by @c ZXC_MALLOC / @c ZXC_CALLOC.
 */
void zxc_seekable_attach_owned_ctx(zxc_seekable* s, void* ctx);

/**
 * @brief Writes one group (@p *anchor, then @p cnt sizes) into @p dst, which holds
 *        ZXC_SEEK_GROUP_BYTES, and advances @p *anchor past its blocks.
 * @return Bytes written.
 */
size_t zxc_seek_write_group(uint8_t* RESTRICT dst, uint64_t* RESTRICT anchor,
                            const uint32_t* RESTRICT sizes, uint32_t cnt);

/** @} */ /* end of internal */

#ifdef __cplusplus
}
#endif

#endif  // ZXC_INTERNAL_H