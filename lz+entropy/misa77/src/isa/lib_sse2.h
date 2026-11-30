// misa77 - A codec optimized for decompression throughput
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Shreyas Ghildiyal <nonadhocproblems@gmail.com>

#pragma once

// SSE2 (2x128-bit) helper policy.
//
// CONTRACT: SSE2 is guaranteed by the x86-64 ISA, so this header only requires
// the including TU to be a genuine x86-64 baseline build (-march=x86-64).

#include "decompressor_zoo/entropy_safe_kernels/kernel.h"
#include "decompressor_zoo/heavy_safe_kernels/kernel.h"
#include "decompressor_zoo/light_safe_kernels/kernel.h"
#include "format.h" // vector_width

#include <cstdint>
#include <immintrin.h>

namespace misa77
{
    class lib_sse2
    {
    public:
        // Copies `src[0, vector_width)` to `src[dis, dis + vector_width)`.
        // It's guaranteed that `dis >= vector_width`, so there's no aliasing.
        [[gnu::always_inline]]
        static inline void cyccpy(uint8_t* src, uint64_t dis)
        {
            __m128i reg1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
            __m128i reg2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + vector_width / 2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(src + dis), reg1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(src + dis + vector_width / 2), reg2);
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
            __m128i reg1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
            __m128i reg2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + vector_width / 2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), reg1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + vector_width / 2), reg2);
        }

        struct vec
        {
            __m128i lo, hi;
        };

        // Return internal representation of `src[0, vector_width)`.
        [[gnu::always_inline]]
        static inline vec loadvec(const uint8_t* src)
        {
            return vec{_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)),
                       _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + vector_width / 2))};
        }

        // First differing byte index (0-indexed) between `reg1` and `reg2`.
        // If there's no such index, return `vector_width`.
        [[gnu::always_inline]]
        static inline uint64_t lcp(const vec& reg1, const vec& reg2)
        {
            const __m128i eq0 = _mm_cmpeq_epi8(reg1.lo, reg2.lo);
            const __m128i eq1 = _mm_cmpeq_epi8(reg1.hi, reg2.hi);
            const uint32_t mask0 = static_cast<uint32_t>(_mm_movemask_epi8(eq0));
            const uint32_t mask1 = static_cast<uint32_t>(_mm_movemask_epi8(eq1));
            const uint32_t diff = ~(mask0 | (mask1 << 16));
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
            const __m128i* const r = reinterpret_cast<const __m128i*>(row);
            const __m128i cnt = _mm_cvtsi32_si128(int(shift)), want = _mm_set1_epi32(int(v));
            const __m128i eq0 = _mm_cmpeq_epi32(_mm_srl_epi32(_mm_loadu_si128(r), cnt), want);
            const __m128i eq1 = _mm_cmpeq_epi32(_mm_srl_epi32(_mm_loadu_si128(r + 1), cnt), want);
            // one bit per u32 lane
            const uint32_t mask0 = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(eq0)));
            const uint32_t mask1 = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(eq1)));
            return mask0 | (mask1 << 4);
        }

        // `row` = 32 bytes, with 8 u32 lanes
        // Does `row[1..7] = row[0..6]`, `row[0] = v`.
        [[gnu::always_inline]]
        static inline void rowpush8(uint32_t* row, uint32_t v)
        {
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
            const __m128i* const pa = reinterpret_cast<const __m128i*>(a);
            const __m128i* const pb = reinterpret_cast<const __m128i*>(b);
            const __m128i bias = _mm_set1_epi32(int(add));
            const __m128i lt0 = _mm_cmpgt_epi32(_mm_loadu_si128(pb), _mm_add_epi32(_mm_loadu_si128(pa), bias));
            const __m128i lt1 = _mm_cmpgt_epi32(_mm_loadu_si128(pb + 1), _mm_add_epi32(_mm_loadu_si128(pa + 1), bias));
            // one bit per u32 lane
            const uint32_t mask0 = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(lt0)));
            const uint32_t mask1 = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(lt1)));
            return mask0 | (mask1 << 4);
        }

        // `a`, `b` = 32 bytes each, with 8 u32 lanes
        // Returns a mask with bit `j` set iff `a[j] < b[j]`.
        // CONDITION: every lane is below 2^31.
        [[gnu::always_inline]]
        static inline uint32_t ltmask8(const uint32_t* a, const uint32_t* b)
        {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 4));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 4));
            // these compares are signed, hence the condition
            const __m128i lt0 = _mm_cmplt_epi32(a0, b0), lt1 = _mm_cmplt_epi32(a1, b1);
            // one bit per u32 lane
            const uint32_t mask0 = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(lt0)));
            const uint32_t mask1 = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(lt1)));
            return mask0 | (mask1 << 4);
        }

        // `dst`, `src` = 32 bytes each, with 8 u32 lanes
        // Does `dst[j] = src[j]` for every `j` that has bit `j` of `mask` set.
        [[gnu::always_inline]]
        static inline void blend8(uint32_t* dst, const uint32_t* src, uint32_t mask)
        {
            const __m128i m = _mm_set1_epi32(int(mask));
            const __m128i bit[2] = {_mm_setr_epi32(1, 2, 4, 8), _mm_setr_epi32(16, 32, 64, 128)};
            for (uint32_t half = 0; half < 2; ++half)
            {
                // lane `j` is all ones iff its bit of `mask` is set
                const __m128i sel = _mm_cmpeq_epi32(_mm_and_si128(m, bit[half]), bit[half]);

                __m128i* const p = reinterpret_cast<__m128i*>(dst + 4 * half);
                const __m128i d = _mm_loadu_si128(p);
                const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 4 * half));
                _mm_storeu_si128(p, _mm_or_si128(_mm_and_si128(sel, s), _mm_andnot_si128(sel, d)));
            }
        }

        // `row` = 32 bytes, with 8 u32 lanes
        // Returns a mask with bit `j` set iff `((v - row[j]) & keep) == 0`.
        // Only used in light_loose_cimpl as of 0.9.0.
        [[gnu::always_inline]]
        static inline uint32_t submask8(const uint32_t* row, uint32_t v, uint32_t keep)
        {
            const __m128i vv = _mm_set1_epi32(int(v)), kk = _mm_set1_epi32(int(keep)), zero = _mm_setzero_si128();
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row));
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 4));
            const __m128i elo = _mm_cmpeq_epi32(_mm_and_si128(_mm_sub_epi32(vv, lo), kk), zero);
            const __m128i ehi = _mm_cmpeq_epi32(_mm_and_si128(_mm_sub_epi32(vv, hi), kk), zero);
            // one bit per u32 lane
            return static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(elo))) |
                   (static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(ehi))) << 4);
        }

        // SSE2 kernels for light and heavy
#if defined(MISA77_ASM_KERNELS)
        static constexpr bool has_light_kernel = true;
        static constexpr bool has_heavy_kernel = true;

        static uint8_t*
        light_kernel(const uint8_t* src, uint8_t* dst, const uint8_t* literals, uint8_t* out_limit) noexcept
        {
            return misa77_light_safe_kernel_sse2(src, dst, literals, out_limit);
        }

        static uint64_t heavy_kernel(heavy::kernel_io* io) noexcept
        {
            return misa77_heavy_safe_kernel_sse2(io);
        }
#else
        static constexpr bool has_light_kernel = false;
        static constexpr bool has_heavy_kernel = false;
#endif

        // SSE2 kernels for the entropy format
#if defined(MISA77_ASM_KERNELS)
        static constexpr bool has_entropy_kernel = true;
        static constexpr bool has_entropy_merge_kernel = true;

        static uint64_t entropy_kernel(entropy::kernel_io* io, uint64_t variant) noexcept
        {
            return misa77_entropy_safe_kernel_sse2(io, variant);
        }

        static void entropy_huffman_kernel(huffman_decoder::kernel_io* io) noexcept
        {
            misa77_entropy_huffman_kernel_sse2(io);
        }

        static void entropy_delta_kernel(uint8_t* b, uint8_t* e, uint64_t stride) noexcept
        {
            misa77_entropy_delta_kernel_sse2(b, e, stride);
        }

        static int64_t entropy_merge_kernel(entropy::merge_io* io) noexcept
        {
            return misa77_entropy_merge_kernel_sse2(io);
        }
#else
        static constexpr bool has_entropy_kernel = false;
        static constexpr bool has_entropy_merge_kernel = false;
#endif
    };
} // namespace misa77
