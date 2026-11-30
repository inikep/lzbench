// misa77 - A codec optimized for decompression throughput
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Shreyas Ghildiyal <nonadhocproblems@gmail.com>

#pragma once

// AVX2 helper policy (256-bit).
//
// CONTRACT: the intrinsics below are AVX2, so this header MUST only be included
// from a TU compiled with -mavx2.

#include "decompressor_zoo/entropy_safe_kernels/kernel.h"
#include "decompressor_zoo/heavy_safe_kernels/kernel.h"
#include "decompressor_zoo/light_safe_kernels/kernel.h"

#include <cstdint>
#include <immintrin.h>

namespace misa77
{
    class lib_avx2
    {
    public:
        // Copies `src[0, vector_width)` to `src[dis, dis + vector_width)`.
        // It's guaranteed that `dis >= vector_width`, so there's no aliasing.
        [[gnu::always_inline]]
        static inline void cyccpy(uint8_t* src, uint64_t dis)
        {
            __m256i reg = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(src + dis), reg);
        }

        // Copies `src[0, vector_width)` to `src[dis, dis + vector_width)`.
        // We can have `dis = 0` here!!!
        // We need this because `dis = 0` is sometimes convenient but the memcpy in the portable
        // policy becomes UB
        [[gnu::always_inline]]
        static inline void safe_cyccpy(uint8_t* src, uint64_t dis)
        {
            return cyccpy(src, dis);
        }

        // Copies `src[0, vector_width)` to `dst[0, vector_width)`.
        // It's guaranteed that the two ranges don't alias.
        [[gnu::always_inline]]
        static inline void copy32(uint8_t* __restrict dst, const uint8_t* __restrict src)
        {
            __m256i reg = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), reg);
        }

        using vec = __m256i;

        // Return internal representation of `src[0, vector_width)`.
        [[gnu::always_inline]]
        static inline vec loadvec(const uint8_t* src)
        {
            return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        }

        // First differing byte index (0-indexed) between `reg1` and `reg2`.
        // If there's no such index, return `vector_width`.
        [[gnu::always_inline]]
        static inline uint64_t lcp(const vec& reg1, const vec& reg2)
        {
            const __m256i eq = _mm256_cmpeq_epi8(reg1, reg2);
            const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(eq));
            const uint32_t diff = ~mask;

// __builtin_ctz(0) is UB, but tzcnt is defined for 0 and conveniently returns 32
#if defined(__BMI__)
            return static_cast<uint64_t>(_tzcnt_u32(diff));
#else
            return diff ? static_cast<uint64_t>(__builtin_ctz(diff)) : 32;
#endif
        }

        // `row` = 32 bytes, with 8 u32 lanes
        // Returns a mask with bit `j` set iff `((j'th lane) >> shift) == v`.
        [[gnu::always_inline]]
        static inline uint32_t eqmask8(const uint32_t* row, uint32_t v, uint32_t shift)
        {
            const __m256i slots = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
            const __m256i shifted = _mm256_srl_epi32(slots, _mm_cvtsi32_si128(int(shift)));
            const __m256i eq = _mm256_cmpeq_epi32(shifted, _mm256_set1_epi32(int(v)));
            // one bit per u32 lane
            return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(eq)));
        }

        // `row` = 32 bytes, with 8 u32 lanes
        // Does `row[1..7] = row[0..6]`, `row[0] = v`.
        [[gnu::always_inline]]
        static inline void rowpush8(uint32_t* row, uint32_t v)
        {
            // byte shifts don't cross the 128-bit halves in AVX2, so we do the two halves by hand
            __m128i* const r = reinterpret_cast<__m128i*>(row);
            const __m128i lo = _mm_loadu_si128(r), hi = _mm_loadu_si128(r + 1);

            // hi = [lo[3], hi[0], hi[1], hi[2]]
            _mm_storeu_si128(r + 1, _mm_or_si128(_mm_slli_si128(hi, 4), _mm_srli_si128(lo, 12)));

            // lo = [v, lo[0], lo[1], lo[2]]
            _mm_storeu_si128(r, _mm_or_si128(_mm_slli_si128(lo, 4), _mm_cvtsi32_si128(int(v))));
        }

        // `a`, `b` = 32 bytes each, with 8 u32 lanes. `a[j] + add` and `b[j]` must be below 2^31.
        // Returns a mask with bit `j` set iff `a[j] + add < b[j]`.
        [[gnu::always_inline]]
        static inline uint32_t addltmask8(const uint32_t* a, uint32_t add, const uint32_t* b)
        {
            const __m256i sum =
                _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)), _mm256_set1_epi32(int(add)));
            const __m256i lt = _mm256_cmpgt_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)), sum);
            // one bit per u32 lane
            return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(lt)));
        }

        // `a`, `b` = 32 bytes each, with 8 u32 lanes
        // Returns a mask with bit `j` set iff `a[j] < b[j]`.
        // CONDITION: every lane is below 2^31.
        [[gnu::always_inline]]
        static inline uint32_t ltmask8(const uint32_t* a, const uint32_t* b)
        {
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
            const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
            // this compare is signed, hence the condition
            const __m256i lt = _mm256_cmpgt_epi32(y, x);
            // one bit per u32 lane
            return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(lt)));
        }

        // `dst`, `src` = 32 bytes each, with 8 u32 lanes
        // Does `dst[j] = src[j]` for every `j` that has bit `j` of `mask` set.
        [[gnu::always_inline]]
        static inline void blend8(uint32_t* dst, const uint32_t* src, uint32_t mask)
        {
            // lane `j` is all ones iff bit `j` of `mask` is set
            const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            const __m256i sel = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(int(mask)), bit), bit);

            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst));
            const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_blendv_epi8(d, s, sel));
        }

        // `row` = 32 bytes, with 8 u32 lanes
        // Returns a mask with bit `j` set iff `((v - row[j]) & keep) == 0`.
        // Only used in light_loose_cimpl as of 0.9.0.
        [[gnu::always_inline]]
        static inline uint32_t submask8(const uint32_t* row, uint32_t v, uint32_t keep)
        {
            const __m256i slots = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
            const __m256i diff = _mm256_sub_epi32(_mm256_set1_epi32(int(v)), slots);
            const __m256i eq =
                _mm256_cmpeq_epi32(_mm256_and_si256(diff, _mm256_set1_epi32(int(keep))), _mm256_setzero_si256());
            // one bit per u32 lane
            return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(eq)));
        }

        // AVX2 kernels for light and heavy
#if defined(MISA77_ASM_KERNELS)
        static constexpr bool has_light_kernel = true;
        static constexpr bool has_heavy_kernel = true;

        static uint8_t*
        light_kernel(const uint8_t* src, uint8_t* dst, const uint8_t* literals, uint8_t* out_limit) noexcept
        {
            return misa77_light_safe_kernel_avx2(src, dst, literals, out_limit);
        }

        static uint64_t heavy_kernel(heavy::kernel_io* io) noexcept
        {
            return misa77_heavy_safe_kernel_avx2(io);
        }
#else
        static constexpr bool has_light_kernel = false;
        static constexpr bool has_heavy_kernel = false;
#endif

        // AVX2 kernels for the entropy format
#if defined(MISA77_ASM_KERNELS)
        static constexpr bool has_entropy_kernel = true;
        static constexpr bool has_entropy_merge_kernel = true;

        static uint64_t entropy_kernel(entropy::kernel_io* io, uint64_t variant) noexcept
        {
            return misa77_entropy_safe_kernel_avx2(io, variant);
        }

        static void entropy_huffman_kernel(huffman_decoder::kernel_io* io) noexcept
        {
            misa77_entropy_huffman_kernel_avx2(io);
        }

        static void entropy_delta_kernel(uint8_t* b, uint8_t* e, uint64_t stride) noexcept
        {
            misa77_entropy_delta_kernel_avx2(b, e, stride);
        }

        static int64_t entropy_merge_kernel(entropy::merge_io* io) noexcept
        {
            return misa77_entropy_merge_kernel_avx2(io);
        }
#else
        static constexpr bool has_entropy_kernel = false;
        static constexpr bool has_entropy_merge_kernel = false;
#endif
    };
} // namespace misa77
