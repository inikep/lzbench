// SPDX-License-Identifier: BSD-3-Clause
/*
 * ZXC - High-performance lossless compression
 *
 * Copyright (c) Bertrand Lebonnois and contributors.
 */

/**
 * @file zxc_dispatch.c
 * @brief Runtime CPU feature detection and SIMD dispatch layer.
 *
 * Detects AVX2/AVX512 (x86-64) and NEON (32-bit ARM) at runtime and routes
 * compress/decompress calls to the best available implementation via
 * lazy-initialised function pointers. SSE2 on x86-64 and NEON on AArch64 are
 * baseline ISA guarantees, so the _default variant already covers those tiers.
 * Also contains the public one-shot buffer API (@ref zxc_compress,
 * @ref zxc_decompress, @ref zxc_get_decompressed_size).
 */

#include "../../include/zxc_dict.h"
#include "../../include/zxc_error.h"
#include "zxc_internal.h"

// Roles bound to _default (ZXC_ONLY_DEFAULT and the rest): see zxc_build.h.

#if defined(_MSC_VER)
#include <intrin.h>
#if defined(_M_X64)
#include <immintrin.h>  // _xgetbv (x86-specific header; x64 AVX state check)
#endif
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER) && !defined(ZXC_ONLY_DEFAULT)
#include <cpuid.h>  // __cpuid_count: CPUID probes in zxc_detect_cpu_features
#endif

#if defined(__linux__) && (defined(__arm__) || defined(_M_ARM)) && !defined(ZXC_ONLY_DEFAULT)
#include <sys/auxv.h>
// musl does not ship <asm/hwcap.h>; HWCAP_NEON is stable arm32 UAPI. Nested:
// naming __has_include in a single #if is a syntax error where it is missing.
#ifdef __has_include
#if __has_include(<asm/hwcap.h>)
#include <asm/hwcap.h>
#endif
#endif
#ifndef HWCAP_NEON
#define HWCAP_NEON (1 << 12)
#endif
#endif

// ============================================================================
// PROTOTYPES FOR MULTI-VERSIONED VARIANTS
// ============================================================================
// These are compiled in separate translation units with different flags.

// Decompression Prototypes
int zxc_decompress_chunk_wrapper_default(const zxc_cctx_t* RESTRICT ctx,
                                         const uint8_t* RESTRICT src, const size_t src_sz,
                                         uint8_t* RESTRICT dst, const size_t dst_cap,
                                         const uint64_t block_index);
int zxc_decompress_chunk_wrapper_dict_default(const zxc_cctx_t* RESTRICT ctx,
                                              const uint8_t* RESTRICT src, const size_t src_sz,
                                              uint8_t* RESTRICT dst, const size_t dst_cap,
                                              const uint64_t block_index);
int zxc_decompress_chunk_wrapper_safe_default(const zxc_cctx_t* RESTRICT ctx,
                                              const uint8_t* RESTRICT src, const size_t src_sz,
                                              uint8_t* RESTRICT dst, const size_t dst_cap,
                                              const uint64_t block_index);

#ifndef ZXC_ONLY_DEFAULT
#if defined(__x86_64__) || defined(_M_X64)
int zxc_decompress_chunk_wrapper_avx2(const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                      const size_t src_sz, uint8_t* RESTRICT dst,
                                      const size_t dst_cap, const uint64_t block_index);
int zxc_decompress_chunk_wrapper_dict_avx2(const zxc_cctx_t* RESTRICT ctx,
                                           const uint8_t* RESTRICT src, const size_t src_sz,
                                           uint8_t* RESTRICT dst, const size_t dst_cap,
                                           const uint64_t block_index);
int zxc_decompress_chunk_wrapper_avx512(const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                        const size_t src_sz, uint8_t* RESTRICT dst,
                                        const size_t dst_cap, const uint64_t block_index);
int zxc_decompress_chunk_wrapper_dict_avx512(const zxc_cctx_t* RESTRICT ctx,
                                             const uint8_t* RESTRICT src, const size_t src_sz,
                                             uint8_t* RESTRICT dst, const size_t dst_cap,
                                             const uint64_t block_index);
int zxc_decompress_chunk_wrapper_safe_avx2(const zxc_cctx_t* RESTRICT ctx,
                                           const uint8_t* RESTRICT src, const size_t src_sz,
                                           uint8_t* RESTRICT dst, const size_t dst_cap,
                                           const uint64_t block_index);
int zxc_decompress_chunk_wrapper_safe_avx512(const zxc_cctx_t* RESTRICT ctx,
                                             const uint8_t* RESTRICT src, const size_t src_sz,
                                             uint8_t* RESTRICT dst, const size_t dst_cap,
                                             const uint64_t block_index);
#elif defined(__arm__) || defined(_M_ARM)
int zxc_decompress_chunk_wrapper_neon32(const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                        const size_t src_sz, uint8_t* RESTRICT dst,
                                        const size_t dst_cap, const uint64_t block_index);
int zxc_decompress_chunk_wrapper_dict_neon32(const zxc_cctx_t* RESTRICT ctx,
                                             const uint8_t* RESTRICT src, const size_t src_sz,
                                             uint8_t* RESTRICT dst, const size_t dst_cap,
                                             const uint64_t block_index);
int zxc_decompress_chunk_wrapper_safe_neon32(const zxc_cctx_t* RESTRICT ctx,
                                             const uint8_t* RESTRICT src, const size_t src_sz,
                                             uint8_t* RESTRICT dst, const size_t dst_cap,
                                             const uint64_t block_index);
#endif
#endif

// Compression Prototypes
int zxc_compress_chunk_wrapper_default(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                       const size_t src_sz, uint8_t* RESTRICT dst,
                                       const size_t dst_cap, const uint64_t block_index);
int zxc_compress_chunk_destsize_default(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                        const size_t src_sz, uint8_t* RESTRICT dst,
                                        const size_t dst_cap, const uint64_t block_index,
                                        size_t* RESTRICT consumed);

// Huffman prototypes (variant TUs of zxc_huffman.c). Compressor and decompressor
// variants bind to the matching suffixed symbol at compile time, so the hot path
// pays no dispatch; the wrappers below expose un-suffixed names to callers.
int zxc_huf_build_code_lengths_default(const uint32_t* RESTRICT freq, uint8_t* RESTRICT code_len,
                                       void* RESTRICT scratch, int max_code_len);
size_t zxc_huf_calc_size_default(const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                                 int with_header);
int zxc_huf_encode_section_default(const uint8_t* RESTRICT literals, size_t n_literals,
                                   const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                                   uint8_t* RESTRICT dst, size_t dst_cap);
int zxc_huf_decode_section_default(const uint8_t* RESTRICT payload, size_t payload_size,
                                   uint8_t* RESTRICT dst, size_t n, uint8_t* RESTRICT scratch);
int zxc_huf_encode_section_dict_default(const uint8_t* RESTRICT literals, size_t n_literals,
                                        const uint32_t* RESTRICT freq,
                                        const uint8_t* RESTRICT code_len,
                                        const zxc_pivco_tree_t* RESTRICT tree,
                                        const uint32_t* RESTRICT codes, uint8_t* RESTRICT dst,
                                        size_t dst_cap);
int zxc_huf_decode_section_dict_default(const uint8_t* RESTRICT payload, size_t payload_size,
                                        uint8_t* RESTRICT dst, size_t n,
                                        const zxc_pivco_tree_t* RESTRICT tree,
                                        uint8_t* RESTRICT scratch);
size_t zxc_huf_calc_size_dict_default(const uint32_t* RESTRICT freq,
                                      const uint8_t* RESTRICT code_len,
                                      const zxc_pivco_tree_t* RESTRICT tree);
void zxc_huf_pack_lengths_default(const uint8_t* RESTRICT code_len, uint8_t* RESTRICT out);
int zxc_huf_unpack_lengths_default(const uint8_t* RESTRICT in, uint8_t* RESTRICT code_len);

#if defined(__x86_64__) || defined(_M_X64)
int zxc_compress_chunk_wrapper_avx2(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                    const size_t src_sz, uint8_t* RESTRICT dst,
                                    const size_t dst_cap, const uint64_t block_index);
int zxc_compress_chunk_wrapper_avx512(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                      const size_t src_sz, uint8_t* RESTRICT dst,
                                      const size_t dst_cap, const uint64_t block_index);
int zxc_compress_chunk_destsize_avx2(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                     const size_t src_sz, uint8_t* RESTRICT dst,
                                     const size_t dst_cap, const uint64_t block_index,
                                     size_t* RESTRICT consumed);
int zxc_compress_chunk_destsize_avx512(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                       const size_t src_sz, uint8_t* RESTRICT dst,
                                       const size_t dst_cap, const uint64_t block_index,
                                       size_t* RESTRICT consumed);
#elif defined(__arm__) || defined(_M_ARM)
int zxc_compress_chunk_wrapper_neon32(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                      const size_t src_sz, uint8_t* RESTRICT dst,
                                      const size_t dst_cap, const uint64_t block_index);
int zxc_compress_chunk_destsize_neon32(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                       const size_t src_sz, uint8_t* RESTRICT dst,
                                       const size_t dst_cap, const uint64_t block_index,
                                       size_t* RESTRICT consumed);
#endif

#ifdef ZXC_DISPATCH_ENTROPY
// Entropy section decoders of the SIMD variants.
#define ZXC_HUF_DECODE_PROTOTYPES(sfx)                                                           \
    int zxc_huf_decode_section##sfx(const uint8_t* RESTRICT payload, size_t payload_size,        \
                                    uint8_t* RESTRICT dst, size_t n, uint8_t* RESTRICT scratch); \
    int zxc_huf_decode_section_dict##sfx(                                                        \
        const uint8_t* RESTRICT payload, size_t payload_size, uint8_t* RESTRICT dst, size_t n,   \
        const zxc_pivco_tree_t* RESTRICT tree, uint8_t* RESTRICT scratch)
#if defined(__x86_64__) || defined(_M_X64)
ZXC_HUF_DECODE_PROTOTYPES(_avx2);
ZXC_HUF_DECODE_PROTOTYPES(_avx512);
#elif defined(__arm__) || defined(_M_ARM)
ZXC_HUF_DECODE_PROTOTYPES(_neon32);
#endif
#undef ZXC_HUF_DECODE_PROTOTYPES
#endif

// ============================================================================
// CPU DETECTION LOGIC
// ============================================================================

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(ZXC_ONLY_DEFAULT)

/** @brief Reads CPUID leaf @p leaf, subleaf @p sub into @p regs (EAX,EBX,ECX,EDX). */
static inline void zxc_cpuid(const uint32_t leaf, const uint32_t sub, uint32_t regs[4]) {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, (int)leaf, (int)sub);
    regs[0] = (uint32_t)r[0];
    regs[1] = (uint32_t)r[1];
    regs[2] = (uint32_t)r[2];
    regs[3] = (uint32_t)r[3];
#else
    __cpuid_count(leaf, sub, regs[0], regs[1], regs[2], regs[3]);
#endif
}

/** @brief Reads XCR0 (@c XGETBV with ECX=0). Callers must check OSXSAVE first. */
static inline uint64_t zxc_xgetbv0(void) {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    // Raw encoding: the xgetbv intrinsic needs -mxsave, which the baseline
    // translation unit is not compiled with.
    uint32_t lo, hi;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((uint64_t)hi << 32) | lo;
#endif
}
#endif /* x86-64 && !ZXC_ONLY_DEFAULT */

/** @brief Function pointer type for the chunk decompressor. */
typedef int (*zxc_decompress_func_t)(const zxc_cctx_t* RESTRICT, const uint8_t* RESTRICT,
                                     const size_t, uint8_t* RESTRICT, const size_t, const uint64_t);
/** @brief Function pointer type for the chunk compressor. */
typedef int (*zxc_compress_func_t)(zxc_cctx_t* RESTRICT, const uint8_t* RESTRICT, const size_t,
                                   uint8_t* RESTRICT, const size_t, const uint64_t);
#ifdef ZXC_DISPATCH_ENTROPY
/** @brief Function pointer type for the entropy section decoder. */
typedef int (*zxc_huf_decode_func_t)(const uint8_t* RESTRICT, size_t, uint8_t* RESTRICT, size_t,
                                     uint8_t* RESTRICT);
#ifndef ZXC_NO_DICT
/** @brief Function pointer type for the shared-table entropy section decoder. */
typedef int (*zxc_huf_decode_dict_func_t)(const uint8_t* RESTRICT, size_t, uint8_t* RESTRICT,
                                          size_t, const zxc_pivco_tree_t* RESTRICT,
                                          uint8_t* RESTRICT);
#endif
#endif

#ifndef ZXC_ONLY_DEFAULT

/**
 * @enum zxc_cpu_feature_t
 * @brief Detected CPU SIMD capability level.
 */
typedef enum {
    ZXC_CPU_GENERIC = 0, /**< @brief Scalar-only fallback.   */
    ZXC_CPU_AVX2 = 1,    /**< @brief x86-64 AVX2 available.  */
    ZXC_CPU_AVX512 = 2,  /**< @brief x86-64 AVX-512F+BW available. */
    ZXC_CPU_NEON = 3,    /**< @brief 32-bit ARM NEON available. */
    ZXC_CPU_SSE2 = 4     /**< @brief x86 SSE2 available (no AVX2); x86-64 baseline,
                          *          served by _default (no dedicated variant). */
} zxc_cpu_feature_t;

/**
 * @brief Probes the running CPU for SIMD support.
 *
 * Uses CPUID on x86-64 (MSVC and GCC/Clang paths) and `getauxval` on
 * 32-bit ARM Linux.
 *
 * @return The highest @ref zxc_cpu_feature_t level supported.
 */
// LCOV_EXCL_START
static zxc_cpu_feature_t zxc_detect_cpu_features(void) {
    zxc_cpu_feature_t features = ZXC_CPU_GENERIC;

#if defined(__x86_64__) || defined(_M_X64)
    // AVX2/AVX512 need OS-enabled YMM/ZMM state: gate on OSXSAVE + XGETBV/XCR0,
    // not CPUID alone (else a VEX/EVEX op faults #UD when the OS hasn't enabled it).
    uint32_t regs[4];
    int sse2 = 0;
    int avx2 = 0;
    int avx512 = 0;
    int bmi_lzcnt = 0;

    zxc_cpuid(0, 0, regs);
    const uint32_t max_leaf = regs[0];

    zxc_cpuid(1, 0, regs);
    if (regs[3] & (1U << 26)) sse2 = 1;             // CPUID.1:EDX[26]
    if ((regs[2] & (1U << 27)) && max_leaf >= 7) {  // OSXSAVE, and leaf 7 is real
        const uint64_t xcr0 = zxc_xgetbv0();
        if ((xcr0 & 0x6) == 0x6) {  // SSE+YMM enabled
            zxc_cpuid(7, 0, regs);
            const int bmi1 = (regs[1] >> 3) & 1;  // CPUID.7.0:EBX[3]
            const int bmi2 = (regs[1] >> 8) & 1;  // CPUID.7.0:EBX[8]
            if (regs[1] & (1U << 5)) avx2 = 1;
            // AVX512 also needs XCR0[5..7] (opmask/ZMM)
            if ((regs[1] & (1U << 16)) && (regs[1] & (1U << 30)) && (regs[1] & (1U << 31)) &&
                (regs[2] & (1U << 1)) && (regs[2] & (1U << 6)) && (xcr0 & 0xE0) == 0xE0)
                avx512 = 1; /* AVX512 tier = F+BW+VL+VBMI+VBMI2, as the variant is built */
            // The AVX2/AVX512 variants are compiled with BMI1/BMI2/LZCNT enabled,
            // so both gates must prove those bits too. LZCNT (ABM) lives in
            // CPUID.80000001H:ECX[5]; that leaf is architectural on x86-64.
            zxc_cpuid(0x80000001U, 0, regs);
            bmi_lzcnt = bmi1 && bmi2 && ((regs[2] >> 5) & 1);
        }
    }

    if (avx512 && bmi_lzcnt) {
        features = ZXC_CPU_AVX512;
    } else if (avx2 && bmi_lzcnt) {
        features = ZXC_CPU_AVX2;
    } else if (sse2) {
        features = ZXC_CPU_SSE2;
    }

#elif defined(__arm__) || defined(_M_ARM)
    // ARM32 Runtime detection for Linux
#if defined(__linux__)
    const unsigned long hwcaps = getauxval(AT_HWCAP);
    if (hwcaps & HWCAP_NEON) {
        features = ZXC_CPU_NEON;
    }
#else
// Fallback for non-Linux: rely on compiler flags.
// If compiled with -mfpu=neon, we assume target supports it.
// Otherwise, safe default is GENERIC.
#if defined(__ARM_NEON)
    features = ZXC_CPU_NEON;
#endif
#endif
#endif

    return features;
}
// LCOV_EXCL_STOP

#endif  // ZXC_ONLY_DEFAULT

// ============================================================================
// DISPATCHERS
// ============================================================================
// One constant variant set per ISA, one published pointer to the selected one;
// ZXC_ONLY_DEFAULT binds _default at compile time.

/**
 * @struct zxc_variant_set_t
 * @brief The entry points of one ISA tier; adding a tier is one line here.
 *
 * A role bound to `_default` holds that symbol in every set.
 *
 * The `_safe` decoder is kept out on purpose: a table entry is a reference the
 * linker cannot prove dead, so every static link would carry its decoders.
 */
typedef struct {
    zxc_decompress_func_t decompress;
#ifndef ZXC_NO_DICT
    zxc_decompress_func_t decompress_dict;
#endif
    zxc_compress_func_t compress;
#ifdef ZXC_DISPATCH_ENTROPY
    zxc_huf_decode_func_t huf_decode;
#ifndef ZXC_NO_DICT
    zxc_huf_decode_dict_func_t huf_decode_dict;
#endif
#endif
} zxc_variant_set_t;

#define ZXC_GLUE_IMPL(a, b) a##b
#define ZXC_GLUE(a, b) ZXC_GLUE_IMPL(a, b)

/** @brief Suffix of a role in the set of tier @p sfx. */
#ifdef ZXC_LZ_DECODER_DEFAULT
#define ZXC_DEC_SFX(sfx) _default
#else
#define ZXC_DEC_SFX(sfx) sfx
#endif
#ifdef ZXC_ENCODER_DEFAULT
#define ZXC_ENC_SFX(sfx) _default
#else
#define ZXC_ENC_SFX(sfx) sfx
#endif

#ifndef ZXC_NO_DICT
#define ZXC_VARIANT_DICT(sfx) \
    .decompress_dict = ZXC_GLUE(zxc_decompress_chunk_wrapper_dict, ZXC_DEC_SFX(sfx)),
#else
#define ZXC_VARIANT_DICT(sfx)
#endif

#if defined(ZXC_DISPATCH_ENTROPY) && !defined(ZXC_NO_DICT)
#define ZXC_VARIANT_HUF(sfx) \
    .huf_decode = zxc_huf_decode_section##sfx, .huf_decode_dict = zxc_huf_decode_section_dict##sfx,
#elif defined(ZXC_DISPATCH_ENTROPY)
#define ZXC_VARIANT_HUF(sfx) .huf_decode = zxc_huf_decode_section##sfx,
#else
#define ZXC_VARIANT_HUF(sfx)
#endif

/** @brief Defines the constant variant set of tier @p sfx. */
#define ZXC_VARIANT_SET(sfx)                                                    \
    static const zxc_variant_set_t zxc_variants##sfx = {                        \
        .decompress = ZXC_GLUE(zxc_decompress_chunk_wrapper, ZXC_DEC_SFX(sfx)), \
        .compress = ZXC_GLUE(zxc_compress_chunk_wrapper, ZXC_ENC_SFX(sfx)),     \
        ZXC_VARIANT_DICT(sfx) ZXC_VARIANT_HUF(sfx)}

ZXC_VARIANT_SET(_default);
#ifndef ZXC_ONLY_DEFAULT
#if defined(__x86_64__) || defined(_M_X64)
ZXC_VARIANT_SET(_avx2);
#ifndef ZXC_NO_AVX512
ZXC_VARIANT_SET(_avx512);
#endif
#elif defined(__arm__) || defined(_M_ARM)
ZXC_VARIANT_SET(_neon32);
#endif
#endif
#undef ZXC_VARIANT_SET
#undef ZXC_VARIANT_HUF
#undef ZXC_VARIANT_DICT
#undef ZXC_ENC_SFX
#undef ZXC_DEC_SFX

#ifdef ZXC_ONLY_DEFAULT
/** @brief The variant set in use: `_default`, bound at compile time. */
static ZXC_ALWAYS_INLINE const zxc_variant_set_t* zxc_variants(void) {
    return &zxc_variants_default;
}
#else
/**
 * @brief Detects the CPU tier and returns the matching variant set.
 *
 * Falls back to the `_default` (baseline) set when no ISA extension applies.
 */
// LCOV_EXCL_START
static const zxc_variant_set_t* zxc_select_variants(void) {
    const zxc_cpu_feature_t cpu = zxc_detect_cpu_features();
#if defined(__x86_64__) || defined(_M_X64)
#ifdef ZXC_NO_AVX512
    if (cpu == ZXC_CPU_AVX512 || cpu == ZXC_CPU_AVX2) return &zxc_variants_avx2;
#else
    if (cpu == ZXC_CPU_AVX512) return &zxc_variants_avx512;
    if (cpu == ZXC_CPU_AVX2) return &zxc_variants_avx2;
#endif
#elif defined(__arm__) || defined(_M_ARM)
    // 32-bit ARM: the only arch with a real runtime NEON probe (getauxval).
    // cppcheck-suppress knownConditionTrueFalse
    if (cpu == ZXC_CPU_NEON) return &zxc_variants_neon32;
#endif
    return &zxc_variants_default;
}
// LCOV_EXCL_STOP

/** @brief The selection, NULL until the first call. */
static const zxc_variant_set_t* ZXC_ATOMIC zxc_variants_ptr = NULL;

/** @brief First call: selects and publishes. Cold and out of line, so the
 *         dispatchers inline only the load and the branch. */
// LCOV_EXCL_START
static ZXC_COLD ZXC_NOINLINE const zxc_variant_set_t* zxc_variants_resolve(void) {
    const zxc_variant_set_t* v = zxc_select_variants();
#if ZXC_USE_C11_ATOMICS
    atomic_store_explicit(&zxc_variants_ptr, v, memory_order_release);
#else
    zxc_variants_ptr = v;
#endif
    return v;
}
// LCOV_EXCL_STOP

/** @brief The variant set in use, selected on the first call. */
static ZXC_ALWAYS_INLINE const zxc_variant_set_t* zxc_variants(void) {
#if ZXC_USE_C11_ATOMICS
    const zxc_variant_set_t* v = atomic_load_explicit(&zxc_variants_ptr, memory_order_acquire);
#else
    const zxc_variant_set_t* v = zxc_variants_ptr;
#endif
    if (UNLIKELY(!v)) v = zxc_variants_resolve();
    return v;
}
#endif  // ZXC_ONLY_DEFAULT

#ifdef ZXC_LZ_DECODER_DEFAULT
/** @brief The `_safe` decoder in use: `_default`, bound at compile time. */
static ZXC_ALWAYS_INLINE zxc_decompress_func_t zxc_decompress_safe_variant(void) {
    return zxc_decompress_chunk_wrapper_safe_default;
}
#else
/** @brief The `_safe` decoder in use, NULL until the first call. */
static ZXC_ATOMIC zxc_decompress_func_t zxc_decompress_safe_ptr = (zxc_decompress_func_t)0;

/** @brief First call: the `_safe` decoder of the selected set, published. */
// LCOV_EXCL_START
static ZXC_COLD ZXC_NOINLINE zxc_decompress_func_t zxc_decompress_safe_resolve(void) {
    const zxc_variant_set_t* v = zxc_variants();
    zxc_decompress_func_t f = zxc_decompress_chunk_wrapper_safe_default;
#if defined(__x86_64__) || defined(_M_X64)
#ifndef ZXC_NO_AVX512
    if (v == &zxc_variants_avx512) f = zxc_decompress_chunk_wrapper_safe_avx512;
#endif
    if (v == &zxc_variants_avx2) f = zxc_decompress_chunk_wrapper_safe_avx2;
#elif defined(__arm__) || defined(_M_ARM)
    if (v == &zxc_variants_neon32) f = zxc_decompress_chunk_wrapper_safe_neon32;
#endif
#if ZXC_USE_C11_ATOMICS
    atomic_store_explicit(&zxc_decompress_safe_ptr, f, memory_order_release);
#else
    zxc_decompress_safe_ptr = f;
#endif
    return f;
}
// LCOV_EXCL_STOP

/** @brief The `_safe` decoder in use, selected on the first call. */
static ZXC_ALWAYS_INLINE zxc_decompress_func_t zxc_decompress_safe_variant(void) {
#if ZXC_USE_C11_ATOMICS
    zxc_decompress_func_t f = atomic_load_explicit(&zxc_decompress_safe_ptr, memory_order_acquire);
#else
    zxc_decompress_func_t f = zxc_decompress_safe_ptr;
#endif
    if (UNLIKELY(!f)) f = zxc_decompress_safe_resolve();
    return f;
}
#endif  // ZXC_LZ_DECODER_DEFAULT

/** @brief Public decompression dispatcher. */
int zxc_decompress_chunk_wrapper(const zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                 const size_t src_sz, uint8_t* RESTRICT dst, const size_t dst_cap,
                                 const uint64_t block_index) {
    // dict_size is constant for a stream; this per-block branch (outside the decode
    // loop) routes to the dict variant only when a dictionary is active, so the
    // no-dict path runs the dict-free chunk wrapper (identical codegen to main).
    const zxc_variant_set_t* v = zxc_variants();
#ifdef ZXC_NO_DICT
    // dict_size is always 0.
    return v->decompress(ctx, src, src_sz, dst, dst_cap, block_index);
#else
    return (ctx->dict_size ? v->decompress_dict : v->decompress)(ctx, src, src_sz, dst, dst_cap,
                                                                 block_index);
#endif
}

/**
 * @brief Internal safe-decompression dispatcher (strict dst_capacity == uncompressed_size).
 *
 * @param[in]  ctx      Decompression context.
 * @param[in]  src      Compressed input chunk.
 * @param[in]  src_sz   Size of @p src in bytes.
 * @param[out] dst      Destination buffer (exactly the decoded size).
 * @param[in]  dst_cap  Capacity of @p dst.
 * @param[in]  block_index Frame position of the block: the checksum seed.
 * @return Bytes written on success, or a negative @ref zxc_error_t.
 */
static int zxc_decompress_chunk_wrapper_safe_public(const zxc_cctx_t* RESTRICT ctx,
                                                    const uint8_t* RESTRICT src,
                                                    const size_t src_sz, uint8_t* RESTRICT dst,
                                                    const size_t dst_cap,
                                                    const uint64_t block_index) {
    return zxc_decompress_safe_variant()(ctx, src, src_sz, dst, dst_cap, block_index);
}

/** @brief Public compression dispatcher. */
int zxc_compress_chunk_wrapper(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                               const size_t src_sz, uint8_t* RESTRICT dst, const size_t dst_cap,
                               const uint64_t block_index) {
    return zxc_variants()->compress(ctx, src, src_sz, dst, dst_cap, block_index);
}

/**
 * @brief Fixed-output compression dispatcher. Kept out of zxc_variant_set_t, like
 *        the `_safe` decoder, so that only zxc_compress_block_destsize() links it.
 */
int zxc_compress_chunk_destsize(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                const size_t src_sz, uint8_t* RESTRICT dst, const size_t dst_cap,
                                const uint64_t block_index, size_t* RESTRICT consumed) {
#if !defined(ZXC_ONLY_DEFAULT) && !defined(ZXC_ENCODER_DEFAULT)
    const zxc_variant_set_t* const v = zxc_variants();
#if defined(__x86_64__) || defined(_M_X64)
#ifndef ZXC_NO_AVX512
    if (v == &zxc_variants_avx512)
        return zxc_compress_chunk_destsize_avx512(ctx, src, src_sz, dst, dst_cap, block_index,
                                                  consumed);
#endif
    if (v == &zxc_variants_avx2)
        return zxc_compress_chunk_destsize_avx2(ctx, src, src_sz, dst, dst_cap, block_index,
                                                consumed);
#elif defined(__arm__) || defined(_M_ARM)
    if (v == &zxc_variants_neon32)
        return zxc_compress_chunk_destsize_neon32(ctx, src, src_sz, dst, dst_cap, block_index,
                                                  consumed);
#else
    (void)v;
#endif
#endif
    return zxc_compress_chunk_destsize_default(ctx, src, src_sz, dst, dst_cap, block_index,
                                               consumed);
}

// ============================================================================
// HUFFMAN TRAMPOLINES
// ============================================================================
// The Huffman codec is built per-variant (default / avx2 / avx512, plus neon32
// on 32-bit ARM)
// alongside zxc_compress.c and zxc_decompress.c, so the LZ77 stages and the
// Huffman stage in a given variant share the same ISA flags (e.g. -mbmi2 on
// the AVX2/AVX512 variants). The compress/decompress variant TUs resolve
// their Huffman calls to the matching suffixed symbol at compile time, so
// the production hot path has zero dispatch overhead.
//
// These thin wrappers exist only for tests and external callers that link
// against the un-suffixed names. They forward to the default (scalar) variant.
// With ZXC_DISPATCH_ENTROPY, the two section decoders dispatch per CPU instead.
/**
 * @brief Build length-limited per-symbol Huffman code lengths from frequencies.
 *
 * Un-suffixed entry forwarding to `zxc_huf_build_code_lengths_default`; full
 * contract in @c zxc_internal.h.
 */
int zxc_huf_build_code_lengths(const uint32_t* RESTRICT freq, uint8_t* RESTRICT code_len,
                               void* RESTRICT scratch, const int max_code_len) {
    return zxc_huf_build_code_lengths_default(freq, code_len, scratch, max_code_len);
}

/** @brief Un-suffixed forwarders for the PivCo section codec (tests, tools). */
size_t zxc_huf_calc_size(const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                         const int with_header) {
    return zxc_huf_calc_size_default(freq, code_len, with_header);
}

int zxc_huf_encode_section(const uint8_t* RESTRICT literals, const size_t n_literals,
                           const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                           uint8_t* RESTRICT dst, const size_t dst_cap) {
    return zxc_huf_encode_section_default(literals, n_literals, freq, code_len, dst, dst_cap);
}

int zxc_huf_decode_section(const uint8_t* RESTRICT payload, const size_t payload_size,
                           uint8_t* RESTRICT dst, const size_t n, uint8_t* RESTRICT scratch) {
#ifdef ZXC_DISPATCH_ENTROPY
    return zxc_variants()->huf_decode(payload, payload_size, dst, n, scratch);
#else
    return zxc_huf_decode_section_default(payload, payload_size, dst, n, scratch);
#endif
}

int zxc_huf_encode_section_dict(const uint8_t* RESTRICT literals, const size_t n_literals,
                                const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                                const zxc_pivco_tree_t* RESTRICT tree,
                                const uint32_t* RESTRICT codes, uint8_t* RESTRICT dst,
                                const size_t dst_cap) {
    return zxc_huf_encode_section_dict_default(literals, n_literals, freq, code_len, tree, codes,
                                               dst, dst_cap);
}

int zxc_huf_decode_section_dict(const uint8_t* RESTRICT payload, const size_t payload_size,
                                uint8_t* RESTRICT dst, const size_t n,
                                const zxc_pivco_tree_t* RESTRICT tree, uint8_t* RESTRICT scratch) {
#if defined(ZXC_DISPATCH_ENTROPY) && !defined(ZXC_NO_DICT)
    return zxc_variants()->huf_decode_dict(payload, payload_size, dst, n, tree, scratch);
#else
    return zxc_huf_decode_section_dict_default(payload, payload_size, dst, n, tree, scratch);
#endif
}

size_t zxc_huf_calc_size_dict(const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                              const zxc_pivco_tree_t* RESTRICT tree) {
    return zxc_huf_calc_size_dict_default(freq, code_len, tree);
}

/**
 * @brief Pack per-symbol code lengths into the 128-byte nibble header.
 *
 * Un-suffixed entry forwarding to `zxc_huf_pack_lengths_default`; full
 * contract in @c zxc_internal.h.
 */
void zxc_huf_pack_lengths(const uint8_t* RESTRICT code_len, uint8_t* RESTRICT out) {
    zxc_huf_pack_lengths_default(code_len, out);
}

/**
 * @brief Unpack and validate a 128-byte packed lengths header.
 *
 * Un-suffixed entry forwarding to `zxc_huf_unpack_lengths_default`; full
 * contract in @c zxc_internal.h.
 */
int zxc_huf_unpack_lengths(const uint8_t* RESTRICT in, uint8_t* RESTRICT code_len) {
    return zxc_huf_unpack_lengths_default(in, code_len);
}

// ============================================================================
// PUBLIC UTILITY API
// ============================================================================
// These wrapper functions provide a simplified interface by managing context
// allocation and looping over blocks. They call the dispatched wrappers above.

/**
 * @brief Writes the whole archive an empty source produces: file header, EOF
 *        block, the empty seek table when @p seekable, then the footer.
 *
 * Both entry points return through here: same options, same empty archive, by
 * construction. Neither carves a workspace: there is no block to encode.
 *
 * @return Bytes written, or a negative @ref zxc_error_t.
 */
static int64_t zxc_write_empty_frame(uint8_t* RESTRICT dst, const size_t dst_capacity,
                                     const size_t block_size, const int checksum_enabled,
                                     const int has_dict, const uint32_t did, const int seekable) {
    const int h = zxc_write_file_header(dst, dst_capacity, block_size, checksum_enabled, has_dict,
                                        did, seekable);
    if (UNLIKELY(h < 0)) return h;
    size_t off = (size_t)h;

    const zxc_block_header_t eof = {
        .block_type = ZXC_BLOCK_EOF, .block_flags = 0, .reserved = 0, .comp_size = 0};
    const int e = zxc_write_block_header(dst + off, dst_capacity - off, &eof);
    if (UNLIKELY(e < 0)) return e;
    off += (size_t)e;

    // The flag promised a table: an empty one, a bare SEK header.
    if (seekable) {
        const int t = zxc_seek_table_header(dst + off, dst_capacity - off, 0);
        if (UNLIKELY(t < 0)) return t;
        off += (size_t)t;
    }

    const int f = zxc_write_file_footer(dst + off, dst_capacity - off, off, 0, 0, checksum_enabled);
    if (UNLIKELY(f < 0)) return f;
    return (int64_t)(off + (size_t)f);
}

/**
 * @brief Writes the seek table of the @p num_blocks blocks in
 *        [@p blocks, @p blocks_end), sizes read back from their headers.
 *
 * Rereading spares the context API a per-call allocation. The walk must land
 * exactly on the EOF block, or @c dst changed under us.
 *
 * @return Bytes written, or a negative @ref zxc_error_t.
 */
static int64_t zxc_write_seek_table_from_blocks(uint8_t* RESTRICT dst, const size_t dst_capacity,
                                                const uint8_t* RESTRICT blocks,
                                                const uint8_t* const blocks_end,
                                                const uint64_t num_blocks,
                                                const int checksum_enabled) {
    const size_t total = zxc_seek_table_size(num_blocks);
    if (UNLIKELY(total == 0)) return ZXC_ERROR_OVERFLOW;  // LCOV_EXCL_LINE
    if (UNLIKELY(dst_capacity < total)) return ZXC_ERROR_DST_TOO_SMALL;

    const int h = zxc_seek_table_header(dst, dst_capacity, num_blocks);
    if (UNLIKELY(h < 0)) return h;  // LCOV_EXCL_LINE
    uint8_t* p = dst + h;

    const size_t trailer = ZXC_BLOCK_HEADER_SIZE + (checksum_enabled ? ZXC_BLOCK_CHECKSUM_SIZE : 0);
    uint64_t anchor = ZXC_FILE_HEADER_SIZE;
    for (uint64_t i = 0; i < num_blocks; i++) {
        if (i % ZXC_SEEK_GROUP == 0) {
            zxc_store_le64(p, anchor);
            p += ZXC_SEEK_ANCHOR_SIZE;
        }
        const size_t left = (size_t)(blocks_end - blocks);
        if (UNLIKELY(left < ZXC_BLOCK_HEADER_SIZE))
            return ZXC_ERROR_CORRUPT_DATA;                           // LCOV_EXCL_LINE
        const size_t size = (size_t)zxc_le32(blocks + 3) + trailer;  // comp_size at offset 3
        if (UNLIKELY(size > left)) return ZXC_ERROR_CORRUPT_DATA;    // LCOV_EXCL_LINE
        zxc_store_le32(p, (uint32_t)size);
        p += ZXC_SEEK_SIZE_ENTRY;
        anchor += size;
        blocks += size;
    }
    if (UNLIKELY(blocks != blocks_end)) return ZXC_ERROR_CORRUPT_DATA;  // LCOV_EXCL_LINE
    return (int64_t)(p - dst);
}

// One-shot decode for zxc_decompress and the no-destination probe.
static int64_t zxc_decompress_oneshot(const uint8_t* src, size_t src_size, uint8_t* dst,
                                      size_t dst_capacity, const zxc_dparams_t* opts);

// The frame walk behind every buffer decode, in place when @p inplace is set.
static int64_t zxc_dctx_decode_frame(zxc_dctx* dctx, const uint8_t* src, size_t src_size,
                                     uint8_t* dst, size_t dst_capacity, const zxc_dparams_t* opts,
                                     int inplace, size_t* frame_end);

// The container walk: frames back to back.
static int64_t zxc_dctx_decode_container(zxc_dctx* dctx, const uint8_t* src, size_t src_size,
                                         uint8_t* dst, size_t dst_capacity,
                                         const zxc_dparams_t* opts);

/**
 * @brief Validates a frame without decoding it: the check of
 *        zxc_read_frame_info() on a whole buffer, header first.
 *
 * The footer's compressed size must be the whole input: one frame, starting at
 * offset 0. Each caller adds its own policy on the result.
 *
 * @param[in]  src        The frame.
 * @param[in]  src_size   Its size.
 * @param[out] info       Filled on success.
 * @param[out] footer_len Footer bytes, digest included; may be NULL.
 */
static int zxc_buffer_frame_info(const uint8_t* src, const size_t src_size, zxc_frame_info_t* info,
                                 size_t* footer_len) {
    if (UNLIKELY(!src)) return ZXC_ERROR_NULL_INPUT;
    const zxc_scan_src_t scan = zxc_scan_src_mem(src, src_size);
    return zxc_scan_whole_frame(&scan, info, footer_len);
}

/**
 * @brief Answers a decode request that carries no destination.
 *
 * Walks the surviving frame for real on a stand-in buffer, so the verdict is
 * the one a caller with a destination would have got, by construction rather
 * than by keeping a second copy of the checks in step. The walk runs on
 * @p walk_ctx, or on a context that lives for the call when it is NULL: a
 * footer storing 0 does not rule out a data block, which carves a workspace.
 */
static int64_t zxc_probe_without_dst(zxc_dctx* walk_ctx, const uint8_t* RESTRICT src,
                                     const size_t src_size, const zxc_dparams_t* opts,
                                     const zxc_container_info_t* scanned) {
    // Only an empty archive succeeds without a buffer. @p scanned: the caller's walk, if any.
    zxc_container_info_t info;
    if (!scanned) {
        const zxc_scan_src_t scan = zxc_scan_src_mem(src, src_size);
        const int rc = zxc_scan_container(&scan, 0, &info);
        if (UNLIKELY(rc != ZXC_OK)) return rc;
        scanned = &info;
    }
    if (UNLIKELY(scanned->dsize != 0)) return ZXC_ERROR_DST_TOO_SMALL;
    uint8_t probe_dst[1];
    if (walk_ctx) return zxc_dctx_decode_container(walk_ctx, src, src_size, probe_dst, 0, opts);
    return zxc_decompress_oneshot(src, src_size, probe_dst, 0, opts);
}

/**
 * @brief Bytes an in-place decode needs on top of the decompressed size.
 *
 * The walk never writes into unread input; the margin keeps a full block of room
 * for an archive its header and footer describe, so every block takes the fast
 * path. Flush-right placement puts block 0 at `capacity - comp_size`, so the read
 * cursor before block k sits at `capacity - sum_{j>=k} (c_j + H) - trailing`, and
 * `sum_{j<k} o_j + chunk_size + PAD <= R_k` requires
 *
 *     capacity >= max_k [ sum_{j<k} o_j + chunk_size + sum_{j>=k} (c_j + H) ] + PAD + trailing
 *
 * Incompressible input (all RAW, `c_j = o_j = chunk_size`) maximises the
 * bracket at `dsize + chunk_size + nblocks * H`: the margin carries the whole
 * accumulated per-block overhead, not just one block's.
 *
 * `trailing` is everything written after the last data block: EOF header, the
 * seek table when HAS_SEEK_TABLE announces one, and the footer. Like has_cs, the
 * flag is taken on trust here and checked by the walk: a tail it does not announce
 * is trailing bytes the bound did not count, as inserted padding is, and fails the
 * tail check. Leaving out an announced table used to push the bound *below*
 * comp_size for a seekable archive of incompressible data in small blocks.
 *
 * @param[in] dsize      Decompressed size, in bytes.
 * @param[in] chunk_size Block size from the file header (0 = no blocks).
 * @param[in] has_cs     Non-zero if blocks carry checksums.
 * @param[in] has_seek   Non-zero if the header announces a seek table.
 * @param[in] footer_len The archive's footer bytes, digest included.
 * @return Bytes to reserve beyond @p dsize.
 */
static uint64_t zxc_inplace_margin(const uint64_t dsize, const size_t chunk_size, const int has_cs,
                                   const int has_seek, const size_t footer_len) {
    const uint64_t nblocks = zxc_seek_block_count(dsize, chunk_size);
    const uint64_t per_block =
        (uint64_t)ZXC_BLOCK_HEADER_SIZE + (has_cs ? (uint64_t)ZXC_BLOCK_CHECKSUM_SIZE : 0);
    const uint64_t seek_table =
        has_seek ? (uint64_t)ZXC_BLOCK_HEADER_SIZE + zxc_seek_table_bytes(nblocks) : 0;
    const uint64_t trailing = (uint64_t)ZXC_BLOCK_HEADER_SIZE +  // EOF block header
                              seek_table + (uint64_t)footer_len;
    return (uint64_t)chunk_size + nblocks * per_block + trailing +
           (uint64_t)ZXC_DECOMPRESS_TAIL_PAD;
}

/**
 * @brief Shared archive probe for the in-place entry points: validates the
 *        magic + file header, then reads the footer's decompressed size and
 *        derives the in-place margin.
 *
 * Keeping this parse in one place guarantees @ref zxc_decompress_inplace_bound
 * and @ref zxc_decompress_inplace always agree on what a buffer of at least
 * the bound must satisfy.
 *
 * The envelope is untrusted, so it goes through zxc_buffer_frame_info() like
 * @ref zxc_get_decompressed_size does; only the error mapping differs.
 *
 * @param[in]  comp      Compressed archive; only the header and footer are read.
 * @param[in]  comp_size Size of the archive in bytes. The caller guarantees it
 *                       covers at least the file header and footer.
 * @param[out] dsize     Decompressed size read from the footer.
 * @param[out] margin    In-place margin for @p dsize, from @ref zxc_inplace_margin.
 * @param[out] floor     Minimum @c off: what has to separate the flush-right
 *                       archive from the head of the buffer.
 * @return ZXC_OK, or a negative @ref zxc_error_t on an invalid archive.
 */
static int zxc_inplace_probe(const uint8_t* comp, const size_t comp_size, uint64_t* dsize,
                             uint64_t* margin, uint64_t* floor) {
    zxc_frame_info_t info;
    size_t footer_len = 0;

    // Own mapping: only a wrong magic word and a forged footer keep their code,
    // everything else reads as a bad header.
    const int rc = zxc_buffer_frame_info(comp, comp_size, &info, &footer_len);
    if (UNLIKELY(rc != ZXC_OK))
        return (rc == ZXC_ERROR_BAD_MAGIC || rc == ZXC_ERROR_CORRUPT_DATA) ? rc
                                                                           : ZXC_ERROR_BAD_HEADER;

    *dsize = info.decompressed_size;
    *margin = zxc_inplace_margin(info.decompressed_size, info.block_size, info.has_checksum,
                                 info.has_seek_table, footer_len);
    *floor = (uint64_t)info.block_size + (uint64_t)ZXC_DECOMPRESS_TAIL_PAD;
    return ZXC_OK;
}

/**
 * @brief Minimum single-buffer size for a safe in-place decode of @p src.
 *
 * Reads the archive header (block size) and footer (decompressed size) without
 * decoding, and returns `decompressed_size + zxc_inplace_margin(...)` (one
 * block + accumulated per-block overhead + footer + wild-copy tail). A buffer
 * of at least this size lets @ref zxc_decompress_inplace decode with the
 * compressed data placed flush-right, the write cursor never overtaking the
 * read cursor.
 *
 * Because src_size is attacker-controlled, inserted padding bytes can slide decoding dangerously
 * close to the output boundary. The src_size + floor term keeps block 0 clear; the walk checks
 * every later block. For authentic archives, this adjustment grows the bound by at most 16 bytes
 * and guarantees it never shrinks.
 */
// cppcheck-suppress unusedFunction
size_t zxc_decompress_inplace_bound(const void* src, const size_t src_size) {
    if (UNLIKELY(!src || src_size < ZXC_FRAME_MIN_SIZE)) return 0;
    uint64_t dsize = 0;
    uint64_t margin = 0;
    uint64_t floor = 0;
    if (UNLIKELY(zxc_inplace_probe((const uint8_t*)src, src_size, &dsize, &margin, &floor) !=
                 ZXC_OK))
        return 0;
    if (UNLIKELY(margin > (uint64_t)SIZE_MAX || dsize > (uint64_t)SIZE_MAX - margin)) return 0;
    const uint64_t by_payload = dsize + margin;

    if (UNLIKELY(floor > (uint64_t)SIZE_MAX - (uint64_t)src_size)) return 0;
    const uint64_t by_placement = (uint64_t)src_size + floor;

    return (size_t)(by_payload > by_placement ? by_payload : by_placement);
}

/**
 * @brief Argument and buffer checks shared by the in-place entry points.
 *
 * Runs before any allocation, so both entry points refuse the same calls with
 * the same codes. On success @p comp is the start of the flush-right archive.
 *
 * @param[in]  buffer          Caller buffer holding the flush-right archive.
 * @param[in]  buffer_capacity Total size of @p buffer.
 * @param[in]  comp_size       Size of the archive.
 * @param[out] comp            Start of the archive inside @p buffer.
 * @return ZXC_OK, or a negative @ref zxc_error_t.
 */
static int zxc_inplace_prepare(const void* buffer, const size_t buffer_capacity,
                               const size_t comp_size, const uint8_t** comp) {
    if (UNLIKELY(!buffer || comp_size < ZXC_FRAME_MIN_SIZE || comp_size > buffer_capacity))
        return ZXC_ERROR_NULL_INPUT;
    const uint8_t* const c = (const uint8_t*)buffer + (buffer_capacity - comp_size);
    uint64_t dsize = 0;
    uint64_t margin = 0;
    uint64_t floor = 0;
    const int rc = zxc_inplace_probe(c, comp_size, &dsize, &margin, &floor);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    if (UNLIKELY(dsize > (uint64_t)buffer_capacity || (uint64_t)buffer_capacity - dsize < margin))
        return ZXC_ERROR_DST_TOO_SMALL;
    /* The check above sizes the buffer against the payload, this one against the
     * archive where it lies: block 0 starts a full block clear. */
    if (UNLIKELY((uint64_t)(buffer_capacity - comp_size) < floor)) return ZXC_ERROR_DST_TOO_SMALL;
    *comp = c;
    return ZXC_OK;
}

/**
 * @brief Reads the decompressed size from a ZXC-compressed buffer.
 *
 * Sums the footers through @ref zxc_scan_container(), which checks each frame:
 * a container that does not hold up returns 0.
 */
uint64_t zxc_get_decompressed_size(const void* src, const size_t src_size) {
    if (UNLIKELY(!src)) return 0;
    const zxc_scan_src_t scan = zxc_scan_src_mem((const uint8_t*)src, src_size);
    zxc_container_info_t info;
    if (UNLIKELY(zxc_scan_container(&scan, 0, &info) != ZXC_OK)) return 0;
    return info.dsize;
}

/**
 * @brief Reads the dictionary id from a compressed archive's file header.
 *
 * Public API; see @c zxc_buffer.h. Validates the magic, then returns the
 * header's @c dict_id field when the dictionary flag is set. Does not decompress.
 */
// cppcheck-suppress unusedFunction
uint32_t zxc_get_dict_id(const void* src, const size_t src_size) {
    if (UNLIKELY(!src || src_size < ZXC_FILE_HEADER_SIZE)) return 0;

    const uint8_t* const p = (const uint8_t*)src;
    if (UNLIKELY(zxc_le32(p) != ZXC_MAGIC_WORD)) return 0;

    return (p[6] & ZXC_FILE_FLAG_HAS_DICTIONARY) ? zxc_le32(p + 7) : 0;
}

/**
 * @brief Tells whether an archive requires a dictionary, from its header.
 *
 * Public API; see @c zxc_buffer.h.
 */
// cppcheck-suppress unusedFunction
int zxc_requires_dict(const void* src, const size_t src_size) {
    if (UNLIKELY(!src)) return ZXC_ERROR_NULL_INPUT;
    size_t chunk = 0;  // asked for so the block size code is checked too
    int has_dict = 0;
    const int rc =
        zxc_read_file_header((const uint8_t*)src, src_size, &chunk, NULL, &has_dict, NULL, NULL);
    return rc != ZXC_OK ? rc : has_dict;
}

/**
 * @brief Reads a frame's header and footer, without decoding.
 *
 * Public API; see @c zxc_buffer.h.
 */
// cppcheck-suppress unusedFunction
int zxc_get_frame_info(const void* src, const size_t src_size, zxc_frame_info_t* info,
                       const size_t info_size) {
    if (UNLIKELY(!info)) return ZXC_ERROR_NULL_INPUT;
    zxc_frame_info_t got;
    const int rc = zxc_buffer_frame_info((const uint8_t*)src, src_size, &got, NULL);
    if (rc == ZXC_OK) zxc_frame_info_copy(info, info_size, &got);
    return rc;
}

/**
 * @brief Reads the frame that ends @p src, without decoding.
 *
 * Public API; see @c zxc_buffer.h.
 */
// cppcheck-suppress unusedFunction
int zxc_get_last_frame_info(const void* src, const size_t src_size, zxc_frame_info_t* info,
                            const size_t info_size) {
    if (UNLIKELY(!src || !info)) return ZXC_ERROR_NULL_INPUT;
    const zxc_scan_src_t scan = zxc_scan_src_mem((const uint8_t*)src, src_size);
    zxc_frame_info_t got;
    uint64_t start = 0;
    const int rc = zxc_scan_frame(&scan, src_size, &start, &got, NULL, NULL);
    if (rc == ZXC_OK) zxc_frame_info_copy(info, info_size, &got);
    return rc;
}

// ============================================================================
// REUSABLE CONTEXT API (Opaque)
// ============================================================================
//
// Provides heap-allocated, opaque contexts that integrators can reuse across
// multiple compress / decompress calls, eliminating per-call malloc/free
// overhead.

// --- Compression ---------------------------------------------------------

/** @brief Compression options with every default applied. */
typedef struct {
    int level;
    int checksum;
    int seekable;
    uint8_t split_budget_pct; /* ZXC_C_FAVOR_DECODE_SPEED, 0 = off */
    uint8_t encode_speed;     /* ZXC_C_FAVOR_ENCODE_SPEED, 1 = on */
    size_t block_size;
} zxc_cctx_opts_t;

/**
 * @brief Opaque reusable compression context (public handle @ref zxc_cctx).
 *
 * Wraps one internal @ref zxc_cctx_t plus the parameters in force and the
 * bookkeeping needed to reuse buffers across calls and re-init only when the
 * block size changes.
 */
/** @brief A context's own copy of the dictionary attached to it. */
typedef struct {
    uint8_t* data; /* heap copy; NULL when none is attached */
    size_t size;
    uint8_t huf[ZXC_HUF_TABLE_SIZE]; /* copy of the shared table, when has_huf */
    int has_huf;
    uint64_t gen; /* bumped on every change, never reused; 0 = never set */
} zxc_dict_copy_t;

/**
 * @brief Replaces the copy with @p dict; a NULL or empty @p dict detaches.
 *
 * The previous copy survives a refused call, so the parameter keeps its value.
 */
static int zxc_dict_copy_set(zxc_dict_copy_t* c, const void* dict, const size_t dict_size,
                             const void* dict_huf) {
    uint8_t* copy = NULL;
    if (dict && dict_size > 0) {
        if (UNLIKELY(dict_size > ZXC_DICT_SIZE_MAX)) return ZXC_ERROR_DICT_TOO_LARGE;
        copy = (uint8_t*)ZXC_MALLOC(dict_size);
        if (UNLIKELY(!copy)) return ZXC_ERROR_MEMORY;  // LCOV_EXCL_LINE
        ZXC_MEMCPY(copy, dict, dict_size);
        if (dict_huf) ZXC_MEMCPY(c->huf, dict_huf, ZXC_HUF_TABLE_SIZE);
    }
    ZXC_FREE(c->data);
    c->data = copy;
    c->size = copy ? dict_size : 0;
    c->has_huf = copy && dict_huf;
    c->gen++;
    return ZXC_OK;
}

/**
 * @brief Generation of @p dict when it is @p c's copy, else 0 (unknown).
 *
 * The bytes behind a given generation never change, so a buffer tagged with it
 * still holds them.
 */
static uint64_t zxc_dict_copy_gen(const zxc_dict_copy_t* c, const void* dict,
                                  const size_t dict_size) {
    return (dict && dict == c->data && dict_size == c->size) ? c->gen : 0;
}

/**
 * @brief Places @p dict at the start of @c ctx->dict_buffer, unless @p gen
 *        says it is already there. Neither encoding nor decoding writes the prefix.
 */
static void zxc_dict_buffer_load(zxc_cctx_t* RESTRICT ctx, const void* RESTRICT dict,
                                 const size_t dict_size, const uint64_t gen) {
    if (gen != 0 && ctx->dict_buffer_gen == gen) return;
    ZXC_MEMCPY(ctx->dict_buffer, dict, dict_size);
    ctx->dict_buffer_gen = gen;
}

struct zxc_cctx_s {
    zxc_cctx_t inner;                      /* existing internal context */
    int initialized;                       /* 1 if inner has live allocations */
    int owns_workspace;                    /* 0 = library-allocated (free in zxc_free_cctx),
                                              1 = caller-supplied static workspace (no-op free,
                                              block_size pinned at init) */
    size_t last_block_size;                /* block size used for last init */
    zxc_cparams_t params;                  /* in force; see zxc_cctx_set_param() */
    zxc_dict_copy_t dict_copy;             /* what params.dict / dict_huf point into */
    int init_level;                        /* level a static workspace was carved for */
    int huf_cached;                        /* inner carries the table below */
    uint8_t huf_cache[ZXC_HUF_TABLE_SIZE]; /* last table attached */
};

/**
 * @brief Attaches the shared literal table to @p inner; NULL detaches.
 *
 * The tree is rebuilt only when the 128 bytes differ from @p cache, as a build
 * costs about as much as decoding a small block. Clear @p cached whenever
 * @p inner is re-initialised: the attached state dies with it.
 */
static int zxc_ctx_sync_dict_huf(zxc_cctx_t* RESTRICT inner, uint8_t* RESTRICT cache,
                                 int* RESTRICT cached, const uint8_t* RESTRICT dict_huf) {
    if (dict_huf) {
        if (!*cached || memcmp(cache, dict_huf, ZXC_HUF_TABLE_SIZE) != 0) {
            *cached = 0; /* a failed attach leaves inner without a tree */
            if (UNLIKELY(zxc_cctx_attach_dict_huf(inner, dict_huf) != ZXC_OK))
                return ZXC_ERROR_CORRUPT_DATA;
            ZXC_MEMCPY(cache, dict_huf, ZXC_HUF_TABLE_SIZE);
            *cached = 1;
        }
    } else if (*cached) {
        (void)zxc_cctx_attach_dict_huf(inner, NULL);
        *cached = 0;
    }
    return ZXC_OK;
}

/** @brief Per-call options of a context; its level and block size are always
 *         resolved and in range (setters, defaults, static init). */
static zxc_cctx_opts_t zxc_cparams_resolve(const zxc_cparams_t* p) {
    return (zxc_cctx_opts_t){.level = p->level,
                             .checksum = p->checksum_enabled,
                             .seekable = p->seekable,
                             .split_budget_pct = (uint8_t)p->favor_decode_speed,
                             .encode_speed = (uint8_t)p->favor_encode_speed,
                             .block_size = p->block_size};
}

/** @brief The parameters every public context starts from. */
static zxc_cparams_t zxc_cparams_defaults(void) {
    return (zxc_cparams_t){.level = ZXC_LEVEL_DEFAULT, .block_size = ZXC_BLOCK_SIZE_DEFAULT};
}

zxc_cctx* zxc_create_cctx(void) {
    zxc_cctx* const cctx = (zxc_cctx*)ZXC_CALLOC(1, sizeof(zxc_cctx));
    if (UNLIKELY(!cctx)) return NULL;  // LCOV_EXCL_LINE
    cctx->params = zxc_cparams_defaults();
    cctx->init_level = ZXC_LEVEL_DEFAULT;
    return cctx;
}

const zxc_cparams_t* zxc_cctx_params(const zxc_cctx* cctx) { return &cctx->params; }

int zxc_cparam_bounds(const zxc_cparam_t param, int64_t* min, int64_t* max) {
    int64_t lo, hi;
    switch (param) {
        case ZXC_C_LEVEL:
            lo = ZXC_LEVEL_FASTEST;
            hi = ZXC_LEVEL_ULTRA;
            break;
        case ZXC_C_BLOCK_SIZE:
            lo = ZXC_BLOCK_SIZE_MIN;
            hi = ZXC_BLOCK_SIZE_MAX;
            break;
        case ZXC_C_THREADS:
            lo = 0;
            hi = ZXC_MAX_THREADS;
            break;
        case ZXC_C_CHECKSUM:
        case ZXC_C_SEEKABLE:
        case ZXC_C_FAVOR_ENCODE_SPEED:
            lo = 0;
            hi = 1;
            break;
        case ZXC_C_FAVOR_DECODE_SPEED:
            lo = 1;
            hi = ZXC_FAVOR_DECODE_SPEED_MAX;
            break;
        default:
            return ZXC_ERROR_BAD_PARAM;
    }
    if (min) *min = lo;
    if (max) *max = hi;
    return ZXC_OK;
}

/**
 * @brief Sets one compression parameter.
 *
 * Public API; see @c zxc_buffer.h. Zero restores the default; any other value
 * must sit within zxc_cparam_bounds(). A static context refuses what its
 * workspace cannot hold, so the error comes here, not on the next call.
 */
int zxc_cctx_set_param(zxc_cctx* cctx, const zxc_cparam_t param, const int64_t value) {
    if (UNLIKELY(!cctx)) return ZXC_ERROR_NULL_INPUT;
    int64_t lo, hi;
    const int rc = zxc_cparam_bounds(param, &lo, &hi);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    if (UNLIKELY(value != 0 && (value < lo || value > hi))) {
        if (param == ZXC_C_LEVEL) return ZXC_ERROR_BAD_LEVEL;
        return param == ZXC_C_BLOCK_SIZE ? ZXC_ERROR_BAD_BLOCK_SIZE : ZXC_ERROR_BAD_PARAM;
    }

    zxc_cparams_t* const p = &cctx->params;
    switch (param) {
        case ZXC_C_LEVEL: {
            // 0 restores the default: on a static workspace, the pinned level.
            const int level = value != 0             ? (int)value
                              : cctx->owns_workspace ? cctx->init_level
                                                     : ZXC_LEVEL_DEFAULT;
            // A static workspace carved below the optimal-parser tier cannot grow into it.
            if (UNLIKELY(cctx->owns_workspace && level >= ZXC_LEVEL_DENSITY &&
                         !cctx->inner.opt_scratch))
                return ZXC_ERROR_BAD_LEVEL;
            p->level = level;
            break;
        }
        case ZXC_C_BLOCK_SIZE: {
            const size_t block_size = value != 0             ? (size_t)value
                                      : cctx->owns_workspace ? cctx->last_block_size
                                                             : ZXC_BLOCK_SIZE_DEFAULT;
            if (UNLIKELY(!zxc_validate_block_size(block_size))) return ZXC_ERROR_BAD_BLOCK_SIZE;
            if (UNLIKELY(cctx->owns_workspace && block_size != cctx->last_block_size))
                return ZXC_ERROR_BAD_BLOCK_SIZE;
            p->block_size = block_size;
            break;
        }
        case ZXC_C_THREADS:
            p->n_threads = (int)value;
            break;
        case ZXC_C_CHECKSUM:
            p->checksum_enabled = (int)value;
            break;
        case ZXC_C_SEEKABLE:
            p->seekable = (int)value;
            break;
        // The two policies pull apart: one may be set only while the other is off.
        case ZXC_C_FAVOR_DECODE_SPEED:
            if (UNLIKELY(value != 0 && p->favor_encode_speed != 0)) return ZXC_ERROR_BAD_PARAM;
            p->favor_decode_speed = (int)value;
            break;
        case ZXC_C_FAVOR_ENCODE_SPEED:
            if (UNLIKELY(value != 0 && p->favor_decode_speed != 0)) return ZXC_ERROR_BAD_PARAM;
            p->favor_encode_speed = (int)value;
            break;
        default:
            return ZXC_ERROR_BAD_PARAM;  // LCOV_EXCL_LINE: bounds already refused it
    }
    return ZXC_OK;
}

int zxc_cctx_get_param(const zxc_cctx* cctx, const zxc_cparam_t param, int64_t* value) {
    if (UNLIKELY(!cctx || !value)) return ZXC_ERROR_NULL_INPUT;
    const zxc_cparams_t* const p = &cctx->params;
    switch (param) {
        case ZXC_C_LEVEL:
            *value = p->level;
            break;
        case ZXC_C_BLOCK_SIZE:
            *value = (int64_t)p->block_size;
            break;
        case ZXC_C_THREADS:
            *value = p->n_threads;
            break;
        case ZXC_C_CHECKSUM:
            *value = p->checksum_enabled;
            break;
        case ZXC_C_SEEKABLE:
            *value = p->seekable;
            break;
        case ZXC_C_FAVOR_DECODE_SPEED:
            *value = p->favor_decode_speed;
            break;
        case ZXC_C_FAVOR_ENCODE_SPEED:
            *value = p->favor_encode_speed;
            break;
        default:
            return ZXC_ERROR_BAD_PARAM;
    }
    return ZXC_OK;
}

int zxc_cctx_set_dict(zxc_cctx* cctx, const void* dict, const size_t dict_size,
                      const void* dict_huf) {
    if (UNLIKELY(!cctx)) return ZXC_ERROR_NULL_INPUT;
#ifdef ZXC_NO_DICT
    // No dictionary support: clearing is a no-op.
    if (UNLIKELY(dict && dict_size > 0)) return ZXC_ERROR_DICT_UNSUPPORTED;
#endif
    // No room for the dictionary prefix in a workspace carved without it.
    if (UNLIKELY(cctx->owns_workspace && dict && dict_size > 0)) return ZXC_ERROR_DICT_UNSUPPORTED;
    const int rc = zxc_dict_copy_set(&cctx->dict_copy, dict, dict_size, dict_huf);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    cctx->params.dict = cctx->dict_copy.data;
    cctx->params.dict_size = cctx->dict_copy.size;
    cctx->params.dict_huf = cctx->dict_copy.has_huf ? cctx->dict_copy.huf : NULL;
    return ZXC_OK;
}

int zxc_cctx_set_progress(zxc_cctx* cctx, const zxc_progress_callback_t cb, void* user_data) {
    if (UNLIKELY(!cctx)) return ZXC_ERROR_NULL_INPUT;
    cctx->params.progress_cb = cb;
    cctx->params.user_data = cb ? user_data : NULL;
    return ZXC_OK;
}

int zxc_cctx_reset(zxc_cctx* cctx) {
    if (UNLIKELY(!cctx)) return ZXC_ERROR_NULL_INPUT;
    (void)zxc_dict_copy_set(&cctx->dict_copy, NULL, 0, NULL);
    cctx->params = zxc_cparams_defaults();
    // A static workspace keeps what it was carved for.
    if (cctx->owns_workspace) {
        cctx->params.level = cctx->init_level;
        cctx->params.block_size = cctx->last_block_size;
    }
    return ZXC_OK;
}

/**
 * @brief Releases a reusable compression context.
 *
 * Public API; see @c zxc_buffer.h. Frees the inner buffers and the handle.
 * NULL-safe. For a static (caller-workspace) context this is a no-op, since the
 * caller owns the workspace.
 */
void zxc_free_cctx(zxc_cctx* cctx) {
    if (UNLIKELY(!cctx)) return;
    // Static cctx: handle + inner buffers live inside the caller's workspace,
    // which we do not own. Free is a no-op; the caller owns the workspace.
    if (cctx->owns_workspace) return;
    if (cctx->initialized) zxc_cctx_free(&cctx->inner);
    ZXC_FREE(cctx->dict_copy.data);
    ZXC_FREE(cctx);
}

/**
 * @brief Readies @p cctx for [dict | block] inputs of @p eff_chunk bytes, then
 *        sets the call's parameters and shared literal table.
 *
 * Re-carves when the chunk differs from the carved one (@p exact, frames) or
 * outgrows it (blocks: a larger workspace encodes the same), a level raise
 * needs the optimal-parser scratch, or a dictionary meets a context carved
 * without its prefix.
 *
 * @return ZXC_OK, or a negative @ref zxc_error_t.
 */
static int zxc_cctx_fit(zxc_cctx* cctx, const size_t eff_chunk, const int exact,
                        const zxc_cctx_opts_t* o, const size_t dict_size, const uint8_t* dict_huf) {
    const size_t carved = cctx->last_block_size;
    if (UNLIKELY(!cctx->initialized || (exact ? carved != eff_chunk : carved < eff_chunk) ||
                 (o->level >= ZXC_LEVEL_DENSITY && !cctx->inner.opt_scratch) ||
                 (dict_size > 0 && !cctx->inner.dict_buffer))) {
        if (cctx->initialized) {
            zxc_cctx_free(&cctx->inner);
            cctx->initialized = 0;
        }
        // LCOV_EXCL_START
        if (UNLIKELY(zxc_cctx_init(&cctx->inner, eff_chunk, 1, o->level, o->checksum, dict_size) !=
                     ZXC_OK))
            return ZXC_ERROR_MEMORY;
        // LCOV_EXCL_STOP
        cctx->last_block_size = eff_chunk;
        cctx->initialized = 1;
        cctx->huf_cached = 0;
    }
    zxc_cctx_t* const ctx = &cctx->inner;
    ctx->compression_level = o->level;
    ctx->checksum_enabled = o->checksum;
    // A workspace kept for a larger chunk hashes as a fresh one carved for this.
    ctx->opt_long_bits = ZXC_OPT_LONG_HEAD_BITS(zxc_log2_u32((uint32_t)eff_chunk));
    ctx->split_budget_pct = o->split_budget_pct;
    ctx->encode_speed = o->encode_speed;
    ctx->dict_size = dict_size;
    if (UNLIKELY(zxc_ctx_sync_dict_huf(ctx, cctx->huf_cache, &cctx->huf_cached, dict_huf) !=
                 ZXC_OK))
        return ZXC_ERROR_CORRUPT_DATA;
    return ZXC_OK;
}

/**
 * @brief Frame compression with resolved options @p o; @p opts supplies the
 *        dictionary only.
 *
 * Same frame walk and dictionary binding as zxc_compress(), empty source
 * included; buffers re-carved only when [dict | block] or the parser tier
 * changes, shared table rebuilt only when it changes.
 */
static int64_t zxc_compress_cctx_resolved(zxc_cctx* cctx, const void* RESTRICT src,
                                          const size_t src_size, void* RESTRICT dst,
                                          const size_t dst_capacity, const zxc_cctx_opts_t o,
                                          const zxc_cparams_t* opts) {
    // The dictionary is the context's parameter; its bytes stay caller-owned.
    const uint8_t* dict = opts ? (const uint8_t*)opts->dict : NULL;
    const size_t dict_size = ZXC_OPTS_DICT_SIZE(opts);
    const uint8_t* dict_huf = ZXC_OPTS_DICT_HUF(opts);

    // The encoder sees [dict | block], so the carved chunk covers both.
    const size_t eff_chunk =
        dict_size > 0 ? zxc_block_size_ceil(dict_size + o.block_size) : o.block_size;
    const int has_dict = dict && dict_size > 0;
    const uint32_t did = has_dict ? zxc_dict_compute_id(dict, dict_size, dict_huf) : 0;

    // Empty source: same writer as the one-shot, workspace left alone.
    if (UNLIKELY(src_size == 0))
        return zxc_write_empty_frame((uint8_t*)dst, dst_capacity, o.block_size, o.checksum,
                                     has_dict, did, o.seekable);

    const int frc = zxc_cctx_fit(cctx, eff_chunk, 1, &o, dict_size, dict_huf);
    if (UNLIKELY(frc != ZXC_OK)) return frc;
    zxc_cctx_t* const ctx = &cctx->inner;

    // [dict | block] input for the encoder, NULL without a dictionary.
    uint8_t* const dict_input = dict_size > 0 ? ctx->dict_buffer : NULL;
    const uint64_t dict_gen = zxc_dict_copy_gen(&cctx->dict_copy, dict, dict_size);
    if (ctx->dict_snap) ctx->dict_snap->input_gen = dict_gen;
    if (dict_input) zxc_dict_buffer_load(ctx, dict, dict_size, dict_gen);

    uint8_t* op = (uint8_t*)dst;
    const uint8_t* const op_start = op;
    const uint8_t* const op_end = op + dst_capacity;
    const uint8_t* const ip = (const uint8_t*)src;

    const int h_val = zxc_write_file_header(op, (size_t)(op_end - op), o.block_size, o.checksum,
                                            has_dict, did, o.seekable);
    if (UNLIKELY(h_val < 0)) return h_val;  // LCOV_EXCL_LINE
    op += h_val;

    uint64_t digest = 0;
    size_t pos = 0;
    uint64_t bi = 0;
    for (; pos < src_size; bi++) {
        const size_t chunk_len = (src_size - pos > o.block_size) ? o.block_size : (src_size - pos);
        const size_t rem_cap = (size_t)(op_end - op);

        int res;
        if (dict_input) {
            ZXC_MEMCPY(dict_input + dict_size, ip + pos, chunk_len);
            res =
                zxc_compress_chunk_wrapper(ctx, dict_input, dict_size + chunk_len, op, rem_cap, bi);
        } else {
            res = zxc_compress_chunk_wrapper(ctx, ip + pos, chunk_len, op, rem_cap, bi);
        }
        if (UNLIKELY(res < 0)) return res;

        if (o.checksum && LIKELY(res >= ZXC_BLOCK_CHECKSUM_SIZE))
            digest = zxc_digest_combine(digest, zxc_le32(op + res - ZXC_BLOCK_CHECKSUM_SIZE));

        op += res;
        pos += chunk_len;
    }
    // EOF block
    uint8_t* const eof_at = op;
    const size_t rem_cap = (size_t)(op_end - op);
    const zxc_block_header_t eof_bh = {
        .block_type = ZXC_BLOCK_EOF, .block_flags = 0, .reserved = 0, .comp_size = 0};
    const int eof_val = zxc_write_block_header(op, rem_cap, &eof_bh);
    if (UNLIKELY(eof_val < 0)) return eof_val;  // LCOV_EXCL_LINE
    op += eof_val;

    // Seek table between the EOF block and the footer.
    if (o.seekable) {
        const int64_t st_val = zxc_write_seek_table_from_blocks(
            op, (size_t)(op_end - op), op_start + h_val, eof_at, bi, o.checksum);
        if (UNLIKELY(st_val < 0)) return st_val;
        op += st_val;
    }

    const int footer_val = zxc_write_file_footer(
        op, (size_t)(op_end - op), (uint64_t)(op - op_start), src_size, digest, o.checksum);
    if (UNLIKELY(footer_val < 0)) return footer_val;
    op += footer_val;

    return (int64_t)(op - op_start);
}

/**
 * @brief Compresses data using a reusable context.
 *
 * Public API; full contract in @c zxc_buffer.h. Resolves the context's
 * parameters and runs the frame walk.
 */
int64_t zxc_compress_cctx(zxc_cctx* cctx, const void* RESTRICT src, const size_t src_size,
                          void* RESTRICT dst, const size_t dst_capacity) {
    if (UNLIKELY(!cctx || !dst || dst_capacity == 0 || (src_size > 0 && !src)))
        return ZXC_ERROR_NULL_INPUT;

    const zxc_cctx_opts_t o = zxc_cparams_resolve(&cctx->params);
    return zxc_compress_cctx_resolved(cctx, src, src_size, dst, dst_capacity, o, &cctx->params);
}

// --- Decompression -------------------------------------------------------

/**
 * @brief Opaque reusable decompression context (public handle @ref zxc_dctx).
 *
 * Reuses the internal @ref zxc_cctx_t type for decode, tracking the last block
 * and dict sizes so the inner buffers are re-carved only when they change.
 */
struct zxc_dctx_s {
    zxc_cctx_t inner;          /* reuses the same internal context type */
    size_t last_block_size;    /* block size from last header parse */
    size_t last_dict_size;     /* dict_size the inner buffer was carved for (drives re-init) */
    int initialized;           /* 1 if inner has live allocations */
    int owns_workspace;        /* 0 = library-allocated (free in zxc_free_dctx),
                                  1 = caller-supplied static workspace (no-op free,
                                  block_size pinned at init) */
    int huf_cached;            /* inner carries the table below */
    zxc_dparams_t params;      /* in force; see zxc_dctx_set_param() */
    zxc_dict_copy_t dict_copy; /* what params.dict / dict_huf point into */
    uint8_t huf_cache[ZXC_HUF_TABLE_SIZE]; /* last table attached */
};

zxc_dctx* zxc_create_dctx(void) {
    zxc_dctx* const dctx = (zxc_dctx*)ZXC_CALLOC(1, sizeof(zxc_dctx));
    return dctx;
}

const zxc_dparams_t* zxc_dctx_params(const zxc_dctx* dctx) { return &dctx->params; }

int zxc_dparam_bounds(const zxc_dparam_t param, int64_t* min, int64_t* max) {
    int64_t lo, hi;
    switch (param) {
        case ZXC_D_THREADS:
            lo = 0;
            hi = ZXC_MAX_THREADS;
            break;
        case ZXC_D_CHECKSUM:
            lo = 0;
            hi = 1;
            break;
        default:
            return ZXC_ERROR_BAD_PARAM;
    }
    if (min) *min = lo;
    if (max) *max = hi;
    return ZXC_OK;
}

int zxc_dctx_set_param(zxc_dctx* dctx, const zxc_dparam_t param, const int64_t value) {
    if (UNLIKELY(!dctx)) return ZXC_ERROR_NULL_INPUT;
    int64_t lo, hi;
    const int rc = zxc_dparam_bounds(param, &lo, &hi);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    if (UNLIKELY(value != 0 && (value < lo || value > hi))) return ZXC_ERROR_BAD_PARAM;
    switch (param) {
        case ZXC_D_THREADS:
            dctx->params.n_threads = (int)value;
            break;
        case ZXC_D_CHECKSUM:
            dctx->params.checksum_enabled = (int)value;
            break;
        default:
            return ZXC_ERROR_BAD_PARAM;  // LCOV_EXCL_LINE: bounds already refused it
    }
    return ZXC_OK;
}

int zxc_dctx_get_param(const zxc_dctx* dctx, const zxc_dparam_t param, int64_t* value) {
    if (UNLIKELY(!dctx || !value)) return ZXC_ERROR_NULL_INPUT;
    switch (param) {
        case ZXC_D_THREADS:
            *value = dctx->params.n_threads;
            break;
        case ZXC_D_CHECKSUM:
            *value = dctx->params.checksum_enabled;
            break;
        default:
            return ZXC_ERROR_BAD_PARAM;
    }
    return ZXC_OK;
}

int zxc_dctx_set_dict(zxc_dctx* dctx, const void* dict, const size_t dict_size,
                      const void* dict_huf) {
    if (UNLIKELY(!dctx)) return ZXC_ERROR_NULL_INPUT;
#ifdef ZXC_NO_DICT
    // No dictionary support: clearing is a no-op.
    if (UNLIKELY(dict && dict_size > 0)) return ZXC_ERROR_DICT_UNSUPPORTED;
#endif
    if (UNLIKELY(dctx->owns_workspace && dict && dict_size > 0)) return ZXC_ERROR_DICT_UNSUPPORTED;
    const int rc = zxc_dict_copy_set(&dctx->dict_copy, dict, dict_size, dict_huf);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    dctx->params.dict = dctx->dict_copy.data;
    dctx->params.dict_size = dctx->dict_copy.size;
    dctx->params.dict_huf = dctx->dict_copy.has_huf ? dctx->dict_copy.huf : NULL;
    return ZXC_OK;
}

int zxc_dctx_set_progress(zxc_dctx* dctx, const zxc_progress_callback_t cb, void* user_data) {
    if (UNLIKELY(!dctx)) return ZXC_ERROR_NULL_INPUT;
    dctx->params.progress_cb = cb;
    dctx->params.user_data = cb ? user_data : NULL;
    return ZXC_OK;
}

int zxc_dctx_reset(zxc_dctx* dctx) {
    if (UNLIKELY(!dctx)) return ZXC_ERROR_NULL_INPUT;
    (void)zxc_dict_copy_set(&dctx->dict_copy, NULL, 0, NULL);
    ZXC_MEMSET(&dctx->params, 0, sizeof(dctx->params));
    return ZXC_OK;
}

/**
 * @brief Releases a reusable decompression context.
 *
 * Public API; see @c zxc_buffer.h. Frees the inner buffers and the handle.
 * NULL-safe; a no-op for a static (caller-workspace) context.
 */
void zxc_free_dctx(zxc_dctx* dctx) {
    if (UNLIKELY(!dctx)) return;
    // Static dctx: handle + inner buffers live inside the caller's workspace,
    // which we do not own. Free is a no-op; the caller owns the workspace.
    if (dctx->owns_workspace) return;
    if (dctx->initialized) zxc_cctx_free(&dctx->inner);
    ZXC_FREE(dctx->dict_copy.data);
    ZXC_FREE(dctx);
}

/**
 * @brief Answers a no-destination decode on a reusable context.
 *
 * This context's own rules come first: one that could never decode the archive
 * has to say why, not "give me a buffer". The answer then comes from the shared
 * probe, which walks a private workspace, so a read-only query leaves the
 * buffers this context has carved untouched. A static context walks its own
 * workspace instead: it must not allocate, and its pinned block size, checked
 * here, keeps the walk from re-carving.
 */
static int64_t zxc_dctx_probe(zxc_dctx* dctx, const uint8_t* RESTRICT src, const size_t src_size,
                              const zxc_dparams_t* opts) {
    const size_t dict_size = ZXC_OPTS_DICT_SIZE(opts);
    const zxc_scan_src_t scan = zxc_scan_src_mem(src, src_size);
    zxc_container_info_t info;
    const int rc =
        zxc_scan_container(&scan, dctx->owns_workspace ? dctx->last_block_size : 0, &info);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    if (UNLIKELY(dctx->owns_workspace && (info.uses_dict || dict_size != 0)))
        return ZXC_ERROR_DICT_UNSUPPORTED;
    return zxc_probe_without_dst(dctx->owns_workspace ? dctx : NULL, src, src_size, opts, &info);
}

/**
 * @brief Decompresses a framed archive into @p dst, reusing @p dctx.
 *
 * Public API; full contract in @c zxc_buffer.h. Same frame walk and dictionary
 * binding as zxc_decompress(); the inner buffers are re-carved only when the
 * block or dictionary size outgrows them, the shared table only when it changes.
 */
int64_t zxc_decompress_dctx(zxc_dctx* dctx, const void* RESTRICT src, const size_t src_size,
                            void* RESTRICT dst, const size_t dst_capacity) {
    const zxc_dparams_t* const opts = dctx ? &dctx->params : NULL;
    if (UNLIKELY(!dctx || !src || (!dst && dst_capacity != 0))) return ZXC_ERROR_NULL_INPUT;
    if (UNLIKELY(src_size < ZXC_FRAME_MIN_SIZE))
        return zxc_short_input_verdict((const uint8_t*)src, src_size);
    if (UNLIKELY(!dst || dst_capacity == 0)) return zxc_dctx_probe(dctx, src, src_size, opts);
    return zxc_dctx_decode_container(dctx, (const uint8_t*)src, src_size, (uint8_t*)dst,
                                     dst_capacity, opts);
}

/**
 * @brief Decompresses in place inside one caller buffer, reusing @p dctx.
 *
 * Public API; full contract in @c zxc_buffer.h. The archive sits flush-right, at
 * `buffer + buffer_capacity - comp_size`, and decodes left-to-right into
 * `buffer[0..]`. Dictionary archives decode through the context's own bounce
 * buffer, which does not alias @p buffer.
 */
int64_t zxc_decompress_inplace_dctx(zxc_dctx* dctx, void* buffer, const size_t buffer_capacity,
                                    const size_t comp_size) {
    const zxc_dparams_t* const opts = dctx ? &dctx->params : NULL;
    if (UNLIKELY(!dctx)) return ZXC_ERROR_NULL_INPUT;
    const uint8_t* comp = NULL;
    const int rc = zxc_inplace_prepare(buffer, buffer_capacity, comp_size, &comp);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    return zxc_dctx_decode_frame(dctx, comp, comp_size, (uint8_t*)buffer, buffer_capacity, opts, 1,
                                 NULL);
}

/**
 * @brief Readies @p dctx for a frame or a block: re-carves the inner buffers
 *        when the block or dictionary size outgrows them, then sets the
 *        geometry, the checksum flag and the shared literal table.
 *
 * @return ZXC_OK, or a negative @ref zxc_error_t.
 */
static int zxc_dctx_carve(zxc_dctx* dctx, const size_t chunk_size, const size_t dict_size,
                          const int checksum, const uint8_t* dict_huf) {
    // Grow only: calls alternating sizes would otherwise re-carve at every one.
    if (UNLIKELY(!dctx->initialized || dctx->last_block_size < chunk_size ||
                 dctx->last_dict_size < dict_size)) {
        size_t carve_chunk = chunk_size;
        size_t carve_dict = dict_size;
        if (dctx->initialized) {
            if (carve_chunk < dctx->last_block_size) carve_chunk = dctx->last_block_size;
            if (carve_dict < dctx->last_dict_size) carve_dict = dctx->last_dict_size;
            zxc_cctx_free(&dctx->inner);
            dctx->initialized = 0;
        }
        // LCOV_EXCL_START
        if (UNLIKELY(zxc_cctx_init(&dctx->inner, carve_chunk, 0, 0, checksum, carve_dict) !=
                     ZXC_OK))
            return ZXC_ERROR_MEMORY;
        // LCOV_EXCL_STOP
        dctx->last_block_size = carve_chunk;
        dctx->last_dict_size = carve_dict;
        dctx->initialized = 1;
        dctx->huf_cached = 0;
    }
    // The decoder bounds blocks by these, not by the buffers.
    dctx->inner.chunk_size = chunk_size;
    dctx->inner.dict_size = dict_size;
    dctx->inner.checksum_enabled = checksum;
    if (UNLIKELY(zxc_ctx_sync_dict_huf(&dctx->inner, dctx->huf_cache, &dctx->huf_cached,
                                       dict_huf) != ZXC_OK))
        return ZXC_ERROR_CORRUPT_DATA;
    return ZXC_OK;
}

/**
 * @brief The frame walk behind every buffer decode: zxc_decompress(), its
 *        no-destination probe, zxc_decompress_dctx() and both in-place entry
 *        points.
 *
 * No RESTRICT between @p src and @p dst: in place (@p inplace set) they overlap,
 * and a block's room ends at the unread input, which keeps the per-block
 * RESTRICT valid. Arguments are already checked by the callers.
 */
static int64_t zxc_dctx_decode_frame(zxc_dctx* dctx, const uint8_t* src, const size_t src_size,
                                     uint8_t* dst, const size_t dst_capacity,
                                     const zxc_dparams_t* opts, const int inplace,
                                     size_t* frame_end) {
    const int checksum_enabled = opts ? opts->checksum_enabled : 0;
    const uint8_t* dict = opts ? (const uint8_t*)opts->dict : NULL;
    size_t dict_size = ZXC_OPTS_DICT_SIZE(opts);
    const uint8_t* dict_huf = ZXC_OPTS_DICT_HUF(opts);

    const uint8_t* ip = (const uint8_t*)src;
    const uint8_t* const ip_end = ip + src_size;
    uint8_t* op = (uint8_t*)dst;
    const uint8_t* const op_start = op;
    const uint8_t* const op_end = op + dst_capacity;
    size_t runtime_chunk_size = 0;
    int file_has_checksums = 0;
    int file_has_seek = 0;
    int header_has_dict = 0;
    uint32_t header_dict_id = 0;

    const int hrc = zxc_read_file_header(ip, src_size, &runtime_chunk_size, &file_has_checksums,
                                         &header_has_dict, &header_dict_id, &file_has_seek);
    if (UNLIKELY(hrc != ZXC_OK)) return hrc;

    // Static dctx: block_size is locked at workspace init; reject any
    // archive whose declared block_size would require a re-partition.
    if (UNLIKELY(dctx->owns_workspace && runtime_chunk_size != dctx->last_block_size))
        return ZXC_ERROR_BAD_BLOCK_SIZE;
    // Static dctx: no room for a dictionary prefix.
    if (UNLIKELY(dctx->owns_workspace && (header_has_dict || dict_size != 0)))
        return ZXC_ERROR_DICT_UNSUPPORTED;

    // Dictionary binding: same contract as zxc_decompress().
    if (header_has_dict) {
#ifdef ZXC_NO_DICT
        return ZXC_ERROR_DICT_UNSUPPORTED;
#endif
        if (UNLIKELY(!dict || dict_size == 0)) return ZXC_ERROR_DICT_REQUIRED;
        if (UNLIKELY(zxc_dict_compute_id(dict, dict_size, dict_huf) != header_dict_id))
            return ZXC_ERROR_DICT_MISMATCH;
    } else {
        // A frame without the flag decodes as if no dictionary were attached: no
        // back-reference into the prefix, no shared literal table.
        dict = NULL;
        dict_size = 0;
        dict_huf = NULL;
    }

    ip += ZXC_FILE_HEADER_SIZE;

    // The carve below sizes work_buf to at least this.
    const size_t work_sz = runtime_chunk_size + ZXC_DECOMPRESS_TAIL_PAD;
    zxc_cctx_t* const ctx = &dctx->inner;

    // Carved on the first block that needs it: an archive storing nothing, and a
    // no-destination probe of one, never allocate.
    int ctx_ready = 0;
    // [dict | decode + PAD] scratch, NULL without a dictionary.
    uint8_t* dict_dec = NULL;

    uint64_t block_index = 0;
    uint64_t digest = 0;
    for (;;) {
        // Only the EOF block may end the walk.
        if (UNLIKELY(ip >= ip_end)) return ZXC_ERROR_CORRUPT_DATA;
        const size_t rem_src = (size_t)(ip_end - ip);
        zxc_block_header_t bh;
        if (UNLIKELY(zxc_read_block_header(ip, rem_src, &bh) != ZXC_OK))
            return ZXC_ERROR_BAD_HEADER;

        if (UNLIKELY(bh.block_type == ZXC_BLOCK_EOF)) {
            if (UNLIKELY(zxc_check_eof_header(ip) != ZXC_OK)) return ZXC_ERROR_BAD_HEADER;

            // After the EOF block: the SEK block when announced, then the footer
            // the frame implies. Another frame may follow it.
            const uint64_t total_out = (uint64_t)(op - op_start);
            size_t pos = (size_t)(ip - src) + ZXC_BLOCK_HEADER_SIZE;
            if (file_has_seek) {
                uint64_t sek_bytes = 0;
                const int src_rc = zxc_check_seek_header(src + pos, src_size - pos, total_out,
                                                         runtime_chunk_size, &sek_bytes);
                if (UNLIKELY(src_rc != ZXC_OK)) return src_rc;
                pos += ZXC_BLOCK_HEADER_SIZE;
                if (UNLIKELY(sek_bytes > (uint64_t)(src_size - pos)))
                    return ZXC_ERROR_SRC_TOO_SMALL;
                pos += (size_t)sek_bytes;
            }
            const zxc_footer_layout_t fl = zxc_footer_layout(pos, total_out, file_has_checksums);
            uint64_t stored_digest = 0;
            const int frc =
                zxc_check_file_footer(src + pos, src_size - pos, &fl, total_out, &stored_digest);
            if (UNLIKELY(frc != ZXC_OK)) return frc;
            if (checksum_enabled && file_has_checksums && UNLIKELY(stored_digest != digest))
                return ZXC_ERROR_BAD_CHECKSUM;
            pos += fl.len;
            // In place, the archive is one frame flush against the buffer's end.
            if (frame_end)
                *frame_end = pos;
            else if (UNLIKELY(pos != src_size))
                return ZXC_ERROR_CORRUPT_DATA;
            break;  // EOF reached, stop decoding
        }

        // The decoder only requires the payload, the step also covers the
        // checksum.
        const size_t advance = ZXC_BLOCK_HEADER_SIZE + bh.comp_size +
                               (file_has_checksums ? ZXC_BLOCK_CHECKSUM_SIZE : 0);
        if (UNLIKELY(advance > rem_src)) return ZXC_ERROR_SRC_TOO_SMALL;

        if (UNLIKELY(!ctx_ready)) {
            const int crc = zxc_dctx_carve(dctx, runtime_chunk_size, dict_size,
                                           file_has_checksums && checksum_enabled, dict_huf);
            if (UNLIKELY(crc != ZXC_OK)) return crc;
            // dict_buffer may be left from an earlier frame's dictionary.
            dict_dec = dict_size ? ctx->dict_buffer : NULL;
            if (dict_dec)
                zxc_dict_buffer_load(ctx, dict, dict_size,
                                     zxc_dict_copy_gen(&dctx->dict_copy, dict, dict_size));
            ctx_ready = 1;
        }

        // The block's room: the rest of dst, in place cut at the unread input. The
        // fast decoder needs a whole block plus its margin there; short of that, the
        // strict decoder writes straight to dst, which spares the copy.
        const size_t rem_cap = (size_t)(op_end - op);
        size_t room = rem_cap;
        if (inplace) {
            const size_t ahead = ip > op ? (size_t)(ip - op) : 0;
            if (ahead < room) room = ahead;
        }
        int res;
        const uint8_t* bounce = NULL;
        if (dict_dec) {
            // Decode behind the prefix so back-references into it resolve.
            res = zxc_decompress_chunk_wrapper(ctx, ip, rem_src, dict_dec + dict_size, work_sz,
                                               block_index);
            bounce = dict_dec + dict_size;
        } else if (LIKELY(room >= work_sz)) {
            res = zxc_decompress_chunk_wrapper(ctx, ip, rem_src, op, work_sz, block_index);
        } else {
            res = ZXC_ERROR_OVERFLOW;
            if (!inplace && room)
                res = zxc_decompress_chunk_wrapper_safe_public(ctx, ip, rem_src, op, room,
                                                               block_index);
            // Any failure is settled aside: it keeps the bounce path's verdict, and
            // this is the path that tells a short dst from a corrupt block.
            if (UNLIKELY(res < 0)) {
                res = zxc_decompress_chunk_wrapper(ctx, ip, rem_src, ctx->work_buf, work_sz,
                                                   block_index);
                bounce = ctx->work_buf;
            }
        }
        if (bounce && LIKELY(res > 0)) {
            // A no-destination probe lands here too. In place, output past the
            // room means padding or forged sizes.
            if (UNLIKELY((size_t)res > room))
                return (size_t)res > rem_cap ? ZXC_ERROR_DST_TOO_SMALL : ZXC_ERROR_CORRUPT_DATA;
            ZXC_MEMCPY(op, bounce, (size_t)res);
        }
        if (UNLIKELY(res < 0)) return res;

        if (checksum_enabled && file_has_checksums)
            digest =
                zxc_digest_combine(digest, zxc_le32(ip + ZXC_BLOCK_HEADER_SIZE + bh.comp_size));

        ip += advance;
        op += res;
        block_index++;
    }

    return (int64_t)(op - op_start);
}

/** @brief The container walk behind zxc_decompress() and zxc_decompress_dctx(). */
static int64_t zxc_dctx_decode_container(zxc_dctx* dctx, const uint8_t* src, const size_t src_size,
                                         uint8_t* dst, const size_t dst_capacity,
                                         const zxc_dparams_t* opts) {
    const zxc_scan_src_t scan = zxc_scan_src_mem(src, src_size);
    uint64_t at = 0;
    size_t out = 0;
    int rc;
    while ((rc = zxc_container_next(&scan, at)) == 1) {
        size_t frame_size = 0;
        const int64_t res = zxc_dctx_decode_frame(dctx, src + at, src_size - (size_t)at, dst + out,
                                                  dst_capacity - out, opts, 0, &frame_size);
        if (UNLIKELY(res < 0)) return res;
        out += (size_t)res;
        at += frame_size;
    }
    if (UNLIKELY(rc < 0)) return rc;
    if (UNLIKELY(at == 0)) return ZXC_ERROR_SRC_TOO_SMALL;
    return (int64_t)out;
}

// One-shot decode: the same walk, on a context that lives for the call.
static int64_t zxc_decompress_oneshot(const uint8_t* src, const size_t src_size, uint8_t* dst,
                                      const size_t dst_capacity, const zxc_dparams_t* opts) {
    zxc_dctx dctx;
    ZXC_MEMSET(&dctx, 0, sizeof(dctx));
    const int64_t res = zxc_dctx_decode_container(&dctx, src, src_size, dst, dst_capacity, opts);
    if (dctx.initialized) zxc_cctx_free(&dctx.inner);
    return res;
}

// =========================================================================
// Block-Level API (no file framing)
// =========================================================================

/**
 * @brief Readies @p cctx to encode one block of @p src_size bytes under the
 *        resolved options @p o; @p opts supplies the dictionary only.
 *
 * Inner buffers are re-initialised when the effective block size grows or a
 * level raise needs the opt_scratch region; a static context, which cannot
 * grow, refuses a source above its pinned block. With a dictionary in @p opts,
 * [dict | block] is assembled in the cctx-owned bounce buffer.
 *
 * @param[in,out] cctx     The context to ready.
 * @param[in]     src      The block.
 * @param[in]     src_size Its size.
 * @param[in]     o        Resolved options: level, block size, speed modes.
 * @param[in]     opts     Parameters holding the dictionary, or NULL for none.
 * @param[out]    chunk    What to encode: @p src, or the [dict | block] buffer.
 * @param[out]    chunk_sz Its size, the dictionary prefix included.
 * @return ZXC_OK, or a negative @ref zxc_error_t.
 */
static int zxc_cctx_prepare_block(zxc_cctx* cctx, const void* RESTRICT src, const size_t src_size,
                                  const zxc_cctx_opts_t o, const zxc_cparams_t* opts,
                                  const uint8_t** chunk, size_t* chunk_sz) {
    // When a dictionary is active, offset_bits must accommodate dict + block.
    const uint8_t* b_dict = opts ? (const uint8_t*)opts->dict : NULL;
    const size_t b_dict_size = ZXC_OPTS_DICT_SIZE(opts);
    const size_t effective_block_size =
        b_dict_size > 0 ? zxc_block_size_ceil(b_dict_size + o.block_size) : o.block_size;

    // Static cctx: the setters already refuse a dictionary, another block size
    // and a level raise, but a source larger than the pinned block would still
    // force a re-carve the workspace cannot hold.
    if (UNLIKELY(cctx->owns_workspace && effective_block_size != cctx->last_block_size))
        return ZXC_ERROR_BAD_BLOCK_SIZE;

    const int frc =
        zxc_cctx_fit(cctx, effective_block_size, 0, &o, b_dict_size, ZXC_OPTS_DICT_HUF(opts));
    if (UNLIKELY(frc != ZXC_OK)) return frc;  // LCOV_EXCL_LINE

    if (b_dict && b_dict_size > 0) {
        // [dict | block] assembled in the cctx-owned dict_buffer
        uint8_t* const combined = cctx->inner.dict_buffer;
        const uint64_t dict_gen = zxc_dict_copy_gen(&cctx->dict_copy, b_dict, b_dict_size);
        if (cctx->inner.dict_snap) cctx->inner.dict_snap->input_gen = dict_gen;
        zxc_dict_buffer_load(&cctx->inner, b_dict, b_dict_size, dict_gen);
        ZXC_MEMCPY(combined + b_dict_size, src, src_size);
        *chunk = combined;
    } else {
        *chunk = (const uint8_t*)src;
    }
    *chunk_sz = b_dict_size + src_size;
    return ZXC_OK;
}

/**
 * @brief Compresses a single block (no file framing), reusing @p cctx.
 *
 * Public API; full contract in @c zxc_buffer.h. @p src_size must not exceed
 * @c ZXC_BLOCK_SIZE_MAX (use the frame or streaming APIs for larger inputs).
 * Resolves the parameters (the context's, unless @p opts overrides them, as
 * the push stream does), grows block_size to hold the source and encodes.
 */
int64_t zxc_compress_block(zxc_cctx* cctx, const void* RESTRICT src, const size_t src_size,
                           void* RESTRICT dst, const size_t dst_capacity) {
    return zxc_compress_block_at(cctx, src, src_size, dst, dst_capacity, NULL, 0);
}

int64_t zxc_compress_block_at(zxc_cctx* cctx, const void* RESTRICT src, const size_t src_size,
                              void* RESTRICT dst, const size_t dst_capacity,
                              const zxc_cparams_t* opts, const uint64_t block_index) {
    if (UNLIKELY(!cctx || !src || !dst || src_size == 0 || dst_capacity == 0))
        return ZXC_ERROR_NULL_INPUT;
    if (UNLIKELY(src_size > ZXC_BLOCK_SIZE_MAX)) return ZXC_ERROR_BAD_BLOCK_SIZE;

    const zxc_cparams_t* const cp = opts ? opts : &cctx->params;
    zxc_cctx_opts_t carve = zxc_cparams_resolve(cp);
    // Carve for the source if block_size is smaller; remember block_size as asked.
    const size_t min_bs = zxc_block_size_ceil(src_size);
    if (carve.block_size < min_bs) carve.block_size = min_bs;

    const uint8_t* chunk;
    size_t chunk_sz;
    const int rc = zxc_cctx_prepare_block(cctx, src, src_size, carve, cp, &chunk, &chunk_sz);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    const int res = zxc_compress_chunk_wrapper(&cctx->inner, chunk, chunk_sz, (uint8_t*)dst,
                                               dst_capacity, block_index);
    if (UNLIKELY(res < 0)) return res;
    return (int64_t)res;
}

/** @brief First input window, in output sizes (levels 3-7). */
#define ZXC_DESTSIZE_FIRST_WINDOW 3
/** @brief First input window, in output sizes (levels 1-2). */
#define ZXC_DESTSIZE_FIRST_WINDOW_FAST 2
/** @brief Most a window grows per step: one window's ratio may not hold past it. */
#define ZXC_DESTSIZE_MAX_GROWTH 8
/** @brief Level-6 window, in percent of what a level-5 pass holds (tuned on silesia). */
#define ZXC_DESTSIZE_DENSITY_PCT 145
/** @brief Level-7 window, in percent of what a level-5 pass holds. */
#define ZXC_DESTSIZE_ULTRA_PCT 165

/** @brief One fixed-output pass over the first @p win bytes of @p src. */
static int64_t zxc_destsize_window(zxc_cctx* cctx, const void* RESTRICT src, const size_t win,
                                   void* RESTRICT dst, const size_t dst_capacity,
                                   const zxc_cctx_opts_t o, size_t* RESTRICT consumed) {
    zxc_cctx_opts_t carve = o;
    const size_t min_bs = zxc_block_size_ceil(win);
    if (carve.block_size < min_bs) carve.block_size = min_bs;
    const uint8_t* chunk;
    size_t chunk_sz;
    const int rc = zxc_cctx_prepare_block(cctx, src, win, carve, &cctx->params, &chunk, &chunk_sz);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    const int res = zxc_compress_chunk_destsize(&cctx->inner, chunk, chunk_sz, (uint8_t*)dst,
                                                dst_capacity, 0, consumed);
    if (UNLIKELY(res < 0)) return res;
    return (int64_t)res;
}

/** @brief The window after @p win: @p want, capped by the growth limit and @p avail. */
static size_t zxc_destsize_next(const size_t win, uint64_t want, const size_t avail) {
    const uint64_t most = (uint64_t)win * ZXC_DESTSIZE_MAX_GROWTH;
    if (want > most) want = most;
    return (want < avail) ? (size_t)want : avail;
}

/**
 * @brief Compresses as much of @p src as fits in @p dst_capacity bytes into a
 *        single block.
 *
 * Public API; full contract in @c zxc_buffer.h. The window sizes depend on
 * the arguments only, never on earlier calls, so the output is reproducible.
 */
int64_t zxc_compress_block_destsize(zxc_cctx* cctx, const void* RESTRICT src,
                                    size_t* RESTRICT src_size, void* RESTRICT dst,
                                    const size_t dst_capacity) {
    if (UNLIKELY(!cctx || !src || !src_size || *src_size == 0 || !dst || dst_capacity == 0))
        return ZXC_ERROR_NULL_INPUT;
    size_t avail = (*src_size < ZXC_BLOCK_SIZE_MAX) ? *src_size : ZXC_BLOCK_SIZE_MAX;
    // A static context holds no dictionary and no block above its pinned one.
    if (cctx->owns_workspace && avail > cctx->last_block_size) avail = cctx->last_block_size;

    const zxc_cctx_opts_t o = zxc_cparams_resolve(&cctx->params);
    const size_t first =
        (o.level <= 2) ? ZXC_DESTSIZE_FIRST_WINDOW_FAST : ZXC_DESTSIZE_FIRST_WINDOW;
    size_t win = avail;
    if (dst_capacity < avail / first) win = dst_capacity * first;

    size_t fit_all = 0;  // longest window held whole so far
    size_t consumed = 0;
    int64_t res;
    // Levels 6-7 price literals over the whole window, so a window far past the
    // cut degrades it: a cheap level-5 pass estimates where the cut falls.
    if (o.level >= ZXC_LEVEL_DENSITY && win < avail) {
        zxc_cctx_opts_t po = o;
        po.level = ZXC_LEVEL_COMPACT;
        res = zxc_destsize_window(cctx, src, win, dst, dst_capacity, po, &consumed);
        if (UNLIKELY(res <= 0)) return res;
        size_t est = consumed;
        if (consumed == win) est = (size_t)ZXC_DIV_U64((uint64_t)win * dst_capacity, res);
        const uint32_t pct =
            o.level >= ZXC_LEVEL_ULTRA ? ZXC_DESTSIZE_ULTRA_PCT : ZXC_DESTSIZE_DENSITY_PCT;
        win = zxc_destsize_next(win, ZXC_DIV_U64((uint64_t)est * pct, 100), avail);
    }
    for (;;) {
        res = zxc_destsize_window(cctx, src, win, dst, dst_capacity, o, &consumed);
        if (UNLIKELY(res <= 0)) return res;
        if (consumed < win || win == avail) break;
        // All of it fitted: grow. Here dst_capacity < avail <= 2 MiB.
        fit_all = win;
        const size_t need = (size_t)ZXC_DIV_U64((uint64_t)win * dst_capacity, res);
        const size_t grow = need + need / 4;
        win = zxc_destsize_next(win, grow > win * 2 ? grow : win * 2, avail);
    }
    if (consumed < fit_all) {
        // A larger window can parse into a shorter cut: keep the smaller one.
        // LCOV_EXCL_START
        res = zxc_destsize_window(cctx, src, fit_all, dst, dst_capacity, o, &consumed);
        if (UNLIKELY(res <= 0)) return res;
        // LCOV_EXCL_STOP
    }
    *src_size = consumed;
    return res;
}

/**
 * @brief Block decode through work_buf, for a @p dst too tight for the
 *        speculative writes, then copied out. @p carved bounds the decoded size
 *        on a static context; 0 leaves it unbounded.
 */
static int64_t zxc_decode_bounce(zxc_cctx_t* RESTRICT ctx, const uint8_t* RESTRICT src,
                                 const size_t src_size, uint8_t* RESTRICT dst,
                                 const size_t dst_capacity, const size_t carved) {
    // Block API only: frameless blocks carry index 0. The block's margin, not
    // the buffer's: a context kept for larger blocks would decode further.
    const int res = zxc_decompress_chunk_wrapper(ctx, src, src_size, ctx->work_buf,
                                                 ctx->chunk_size + ZXC_DECOMPRESS_TAIL_PAD, 0);
    if (UNLIKELY(res < 0)) return res;
    if (UNLIKELY(carved != 0 && (size_t)res > carved)) return ZXC_ERROR_BAD_BLOCK_SIZE;
    if (UNLIKELY((size_t)res > dst_capacity)) return ZXC_ERROR_DST_TOO_SMALL;
    ZXC_MEMCPY(dst, ctx->work_buf, (size_t)res);
    return res;
}

/**
 * @brief Block decode on a static dctx: the carved block is the effective capacity.
 *
 * Fast decoder: carved block plus wild-copy margin; strict: at most that. A
 * larger block still within the margin is @ref ZXC_ERROR_BAD_BLOCK_SIZE, beyond
 * it the decoder's own too-small-destination code, never reinterpreted.
 */
static int64_t zxc_static_decompress_block(zxc_dctx* RESTRICT dctx, const uint8_t* RESTRICT src,
                                           const size_t src_size, uint8_t* RESTRICT dst,
                                           const size_t dst_capacity, const int checksum_enabled,
                                           const int strict) {
    const size_t carved = dctx->last_block_size;
    const size_t work_sz = carved + ZXC_DECOMPRESS_TAIL_PAD;
    zxc_cctx_t* const ctx = &dctx->inner;
    ctx->checksum_enabled = checksum_enabled;
    ctx->dict_size = 0;
    int res;
    if (strict) {
        const size_t cap = dst_capacity < work_sz ? dst_capacity : work_sz;
        res = zxc_decompress_chunk_wrapper_safe_public(ctx, src, src_size, dst, cap, 0);
    } else if (dst_capacity >= work_sz) {
        res = zxc_decompress_chunk_wrapper(ctx, src, src_size, dst, work_sz, 0);
    } else {
        // Bounce through work_buf when dst cannot absorb wild copies.
        return zxc_decode_bounce(ctx, src, src_size, dst, dst_capacity, carved);
    }
    if (UNLIKELY(res > 0 && (size_t)res > carved)) return ZXC_ERROR_BAD_BLOCK_SIZE;
    return res;
}

/**
 * @brief Decompresses a single block (no file framing), reusing @p dctx.
 *
 * Public API; full contract in @c zxc_buffer.h. Decodes one format-conformant
 * block; the decoded payload cannot exceed @c ZXC_BLOCK_SIZE_MAX, so
 * @p dst_capacity is bounded by @c ZXC_BLOCK_SIZE_MAX + @c ZXC_DECOMPRESS_TAIL_PAD.
 * With a dictionary in @p opts the decode runs through the [dict | decode]
 * bounce buffer; otherwise it goes straight into @p dst, and is redone through
 * @c work_buf if a tight tail aborted it, leaving @p dst partly written.
 */
int64_t zxc_decompress_block(zxc_dctx* dctx, const void* RESTRICT src, const size_t src_size,
                             void* RESTRICT dst, const size_t dst_capacity) {
    const zxc_dparams_t* const opts = dctx ? &dctx->params : NULL;
    if (UNLIKELY(!dctx || !src || !dst || src_size < ZXC_BLOCK_HEADER_SIZE || dst_capacity == 0))
        return ZXC_ERROR_NULL_INPUT;

    // One format-conformant block, so the payload cannot exceed
    // ZXC_BLOCK_SIZE_MAX; dst_capacity is bounded to that plus the tail-pad the
    // wild copies need. Larger outputs belong to the frame or streaming APIs.
    if (UNLIKELY(dst_capacity > ZXC_BLOCK_SIZE_MAX + ZXC_DECOMPRESS_TAIL_PAD))
        return ZXC_ERROR_BAD_BLOCK_SIZE;

    const int checksum_enabled = opts ? opts->checksum_enabled : 0;

    const uint8_t* dict = opts ? (const uint8_t*)opts->dict : NULL;
    const size_t dict_size = ZXC_OPTS_DICT_SIZE(opts);
    if (UNLIKELY(dctx->owns_workspace))
        return zxc_static_decompress_block(dctx, (const uint8_t*)src, src_size, (uint8_t*)dst,
                                           dst_capacity, checksum_enabled, 0);

    // Carved for the block dst can hold. The tail pad must not round the carve
    // up to 4 MiB: its buffers would then outgrow ZXC_VARINT_INVALID.
    const size_t block_size =
        zxc_block_size_ceil(dst_capacity < ZXC_BLOCK_SIZE_MAX ? dst_capacity : ZXC_BLOCK_SIZE_MAX);
    const int rc =
        zxc_dctx_carve(dctx, block_size, dict_size, checksum_enabled, ZXC_OPTS_DICT_HUF(opts));
    if (UNLIKELY(rc != ZXC_OK)) return rc;  // LCOV_EXCL_LINE
    zxc_cctx_t* const ctx = &dctx->inner;

    // The [dict | decode] buffer carries block_size + ZXC_DECOMPRESS_TAIL_PAD.
    const size_t work_sz = block_size + ZXC_DECOMPRESS_TAIL_PAD;

    int res;
    if (dict && dict_size > 0) {
        // [dict | decode] assembled in the cctx-owned dict_buffer
        uint8_t* const dec_buf = ctx->dict_buffer;
        zxc_dict_buffer_load(ctx, dict, dict_size,
                             zxc_dict_copy_gen(&dctx->dict_copy, dict, dict_size));
        res = zxc_decompress_chunk_wrapper(ctx, (const uint8_t*)src, src_size, dec_buf + dict_size,
                                           work_sz, 0);
        if (LIKELY(res > 0)) {
            if (UNLIKELY((size_t)res > dst_capacity)) return ZXC_ERROR_DST_TOO_SMALL;
            ZXC_MEMCPY(dst, dec_buf + dict_size, (size_t)res);
        }
    } else {
        res = zxc_decompress_chunk_wrapper(ctx, (const uint8_t*)src, src_size, (uint8_t*)dst,
                                           dst_capacity, 0);
        // A tight tail aborts a block that fits: work_buf has the margin.
        // Corrupt blocks report OVERFLOW too, and pay the second decode.
        if (UNLIKELY(res == ZXC_ERROR_OVERFLOW))
            return zxc_decode_bounce(ctx, (const uint8_t*)src, src_size, (uint8_t*)dst,
                                     dst_capacity, 0);
    }
    if (UNLIKELY(res < 0)) return res;
    return (int64_t)res;
}

/**
 * @brief Safe-variant block decompressor: accepts dst_capacity == uncompressed_size.
 *
 * Static dctx: shared static path. Heap dctx: dict inputs and RAW route to
 * @ref zxc_decompress_block, plain SPL/PAK use the strict decoder (no bounce
 * buffer, no +ZXC_DECOMPRESS_TAIL_PAD).
 *
 * Public API; full contract in @c zxc_buffer.h.
 */
int64_t zxc_decompress_block_safe(zxc_dctx* dctx, const void* RESTRICT src, const size_t src_size,
                                  void* RESTRICT dst, const size_t dst_capacity) {
    const zxc_dparams_t* const opts = dctx ? &dctx->params : NULL;
    if (UNLIKELY(!dctx || !src || !dst || src_size < ZXC_BLOCK_HEADER_SIZE || dst_capacity == 0))
        return ZXC_ERROR_NULL_INPUT;

    // Strict-tail variant: dst_capacity matches the exact uncompressed size
    if (UNLIKELY(dst_capacity > ZXC_BLOCK_SIZE_MAX)) return ZXC_ERROR_BAD_BLOCK_SIZE;
    if (UNLIKELY(dctx->owns_workspace))
        return zxc_static_decompress_block(dctx, (const uint8_t*)src, src_size, (uint8_t*)dst,
                                           dst_capacity, opts ? opts->checksum_enabled : 0, 1);

    // A dict needs the [dict|payload] bounce; route to the bounce-capable path.
    if (opts && opts->dict && opts->dict_size > 0) {
        return zxc_decompress_block(dctx, src, src_size, dst, dst_capacity);
    }

    const uint8_t type = ((const uint8_t*)src)[0];
    // RAW never wild-writes past dst_capacity: route to the existing fast API.
    if (type == ZXC_BLOCK_RAW) {
        return zxc_decompress_block(dctx, src, src_size, dst, dst_capacity);
    }

    // SPL/PAK: use the strict-tail decoder (no bounce buffer required).
    const int checksum_enabled = opts ? opts->checksum_enabled : 0;
    const int rc =
        zxc_dctx_carve(dctx, zxc_block_size_ceil(dst_capacity), 0, checksum_enabled, NULL);
    if (UNLIKELY(rc != ZXC_OK)) return rc;  // LCOV_EXCL_LINE

    const int res = zxc_decompress_chunk_wrapper_safe_public(
        &dctx->inner, (const uint8_t*)src, src_size, (uint8_t*)dst, dst_capacity, 0);
    if (UNLIKELY(res < 0)) return res;
    return (int64_t)res;
}

// ============================================================================
// STATIC CONTEXT API (caller-allocated workspace)
// ============================================================================
// Places the public handle struct at the start of the workspace, then carves
// the persistent buffer (via zxc_cctx_init_in_workspace) in the remaining
// cache-line-aligned tail.  The caller owns the whole workspace; free
// functions become no-ops via the owns_workspace flag.

// Size occupied by the opaque handle at the start of the workspace, rounded
// up to a cache-line boundary so the persistent buffer (which expects 64 B
// alignment for the hot zones) starts aligned.
#define ZXC_STATIC_CCTX_HDR_SIZE ZXC_ALIGN_CL(sizeof(struct zxc_cctx_s))
#define ZXC_STATIC_DCTX_HDR_SIZE ZXC_ALIGN_CL(sizeof(struct zxc_dctx_s))

/**
 * @brief Workspace size needed for a static compression context.
 *
 * Public API; see @c zxc_buffer.h. Sum of the cache-line-aligned handle header
 * and the persistent buffer that @ref zxc_init_static_cctx carves for the given
 * @p block_size / @p level. Performs no allocation.
 */
size_t zxc_static_cctx_workspace_size(const size_t block_size, const int level) {
    if (UNLIKELY(!zxc_validate_block_size(block_size))) return 0;
    if (UNLIKELY(level < ZXC_LEVEL_FASTEST || level > ZXC_LEVEL_ULTRA)) return 0;
    const size_t inner_sz = zxc_cctx_compute_workspace_size(block_size, 1, level, 0);
    if (UNLIKELY(inner_sz == 0)) return 0;
    return ZXC_STATIC_CCTX_HDR_SIZE + inner_sz;
}

zxc_cctx* zxc_init_static_cctx(void* RESTRICT workspace, const size_t workspace_size,
                               const size_t block_size, const int level) {
    if (UNLIKELY(!workspace)) return NULL;
    if (UNLIKELY(level < ZXC_LEVEL_FASTEST || level > ZXC_LEVEL_ULTRA)) return NULL;
    if (UNLIKELY(!zxc_validate_block_size(block_size))) return NULL;

    const size_t inner_sz = zxc_cctx_compute_workspace_size(block_size, 1, level, 0);
    if (UNLIKELY(inner_sz == 0)) return NULL;
    if (UNLIKELY(workspace_size < ZXC_STATIC_CCTX_HDR_SIZE + inner_sz)) return NULL;

    zxc_cctx* const cctx = (zxc_cctx*)workspace;
    ZXC_MEMSET(cctx, 0, sizeof(*cctx));

    uint8_t* const inner_ws = (uint8_t*)workspace + ZXC_STATIC_CCTX_HDR_SIZE;
    if (UNLIKELY(zxc_cctx_init_in_workspace(&cctx->inner, inner_ws, inner_sz, block_size, 1, level,
                                            0, 0, 0) != ZXC_OK))
        return NULL;

    cctx->owns_workspace = 1;
    cctx->initialized = 1;
    cctx->last_block_size = block_size;
    cctx->init_level = level;
    cctx->params = zxc_cparams_defaults();
    cctx->params.level = level;
    cctx->params.block_size = block_size;
    return cctx;
}

/**
 * @brief Workspace size needed for a static decompression context.
 *
 * Public API; see @c zxc_buffer.h. Sum of the cache-line-aligned handle header
 * and the persistent buffer that @ref zxc_init_static_dctx carves for the given
 * @p block_size. Performs no allocation.
 */
size_t zxc_static_dctx_workspace_size(const size_t block_size) {
    if (UNLIKELY(!zxc_validate_block_size(block_size))) return 0;
    const size_t inner_sz = zxc_cctx_compute_workspace_size(block_size, 0, 0, 0);
    if (UNLIKELY(inner_sz == 0)) return 0;
    return ZXC_STATIC_DCTX_HDR_SIZE + inner_sz;
}

zxc_dctx* zxc_init_static_dctx(void* RESTRICT workspace, const size_t workspace_size,
                               const size_t block_size) {
    if (UNLIKELY(!workspace)) return NULL;
    if (UNLIKELY(!zxc_validate_block_size(block_size))) return NULL;

    const size_t inner_sz = zxc_cctx_compute_workspace_size(block_size, 0, 0, 0);
    if (UNLIKELY(inner_sz == 0)) return NULL;
    if (UNLIKELY(workspace_size < ZXC_STATIC_DCTX_HDR_SIZE + inner_sz)) return NULL;

    zxc_dctx* const dctx = (zxc_dctx*)workspace;
    ZXC_MEMSET(dctx, 0, sizeof(*dctx));

    uint8_t* const inner_ws = (uint8_t*)workspace + ZXC_STATIC_DCTX_HDR_SIZE;
    // mode == 0 init: checksum_enabled is updated per-call from the file
    // header flags, so it does not need to be locked at workspace init.
    if (UNLIKELY(zxc_cctx_init_in_workspace(&dctx->inner, inner_ws, inner_sz, block_size, 0, 0, 0,
                                            0, 0) != ZXC_OK))
        return NULL;

    dctx->owns_workspace = 1;
    dctx->initialized = 1;
    dctx->last_block_size = block_size;
    return dctx;
}

// --- One-shot public forms ------------------------------------------------

/**
 * @brief Compresses at @p level with every other parameter at its default.
 *
 * Public API; full contract in @c zxc_buffer.h. The frame walk of
 * zxc_compress_cctx() on a context that lives for the call: 0 selects
 * @ref ZXC_LEVEL_DEFAULT, any other level outside 1..7 is refused as the
 * setter would refuse it.
 */
int64_t zxc_compress(const void* RESTRICT src, const size_t src_size, void* RESTRICT dst,
                     const size_t dst_capacity, const int level) {
    if (UNLIKELY(!dst || dst_capacity == 0 || (src_size > 0 && !src))) return ZXC_ERROR_NULL_INPUT;
    if (UNLIKELY(level != 0 && (level < ZXC_LEVEL_FASTEST || level > ZXC_LEVEL_ULTRA)))
        return ZXC_ERROR_BAD_LEVEL;
    zxc_cctx cctx;
    ZXC_MEMSET(&cctx, 0, sizeof(cctx));
    cctx.params = zxc_cparams_defaults();
    if (level != 0) cctx.params.level = level;
    const int64_t res = zxc_compress_cctx_resolved(&cctx, src, src_size, dst, dst_capacity,
                                                   zxc_cparams_resolve(&cctx.params), &cctx.params);
    if (cctx.initialized) zxc_cctx_free(&cctx.inner);
    return res;
}

/**
 * @brief Decompresses with no checksum verification and no dictionary.
 *
 * Public API; full contract in @c zxc_buffer.h. The checks of
 * zxc_decompress_dctx() with no parameters, then the same container walk on a
 * context that lives for the call.
 */
int64_t zxc_decompress(const void* RESTRICT src, const size_t src_size, void* RESTRICT dst,
                       const size_t dst_capacity) {
    if (UNLIKELY(!src || (!dst && dst_capacity != 0))) return ZXC_ERROR_NULL_INPUT;
    if (UNLIKELY(src_size < ZXC_FRAME_MIN_SIZE))
        return zxc_short_input_verdict((const uint8_t*)src, src_size);
    if (UNLIKELY(!dst || dst_capacity == 0))
        return zxc_probe_without_dst(NULL, (const uint8_t*)src, src_size, NULL, NULL);
    return zxc_decompress_oneshot((const uint8_t*)src, src_size, (uint8_t*)dst, dst_capacity, NULL);
}

/**
 * @brief In-place decode with no checksum verification and no dictionary.
 *
 * Public API; full contract in @c zxc_buffer.h. The walk of
 * zxc_decompress_inplace_dctx() with no parameters, on a context that lives
 * for the call once the buffer checks have passed.
 */
int64_t zxc_decompress_inplace(void* buffer, const size_t buffer_capacity, const size_t comp_size) {
    const uint8_t* comp = NULL;
    const int rc = zxc_inplace_prepare(buffer, buffer_capacity, comp_size, &comp);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    zxc_dctx dctx;
    ZXC_MEMSET(&dctx, 0, sizeof(dctx));
    const int64_t res = zxc_dctx_decode_frame(&dctx, comp, comp_size, (uint8_t*)buffer,
                                              buffer_capacity, NULL, 1, NULL);
    if (dctx.initialized) zxc_cctx_free(&dctx.inner);
    return res;
}
