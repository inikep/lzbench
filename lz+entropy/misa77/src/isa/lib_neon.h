// misa77 - A codec optimized for decompression throughput
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Shreyas Ghildiyal <nonadhocproblems@gmail.com>

#pragma once

// ARM helper policy.
//
// CONTRACT: NEON (AdvSIMD) is guaranteed by the AArch64 ISA, so this header only
// requires the including TU to be an AArch64 baseline build (-march=armv8-a).

#include "decompressor_zoo/entropy_safe_kernels/kernel.h"
#include "decompressor_zoo/heavy_safe_kernels/kernel.h"
#include "decompressor_zoo/light_safe_kernels/kernel.h"
#include "format.h" // vector_width

#include <arm_neon.h>
#include <cstdint>

namespace misa77
{
    class lib_neon
    {
    public:
        // Copies `src[0, vector_width)` to `src[dis, dis + vector_width)`.
        // It's guaranteed that `dis >= vector_width`, so there's no aliasing.
        [[gnu::always_inline]]
        static inline void cyccpy(uint8_t* src, uint64_t dis)
        {
            uint8x16_t reg1 = vld1q_u8(src);
            uint8x16_t reg2 = vld1q_u8(src + vector_width / 2);
            vst1q_u8(src + dis, reg1);
            vst1q_u8(src + dis + vector_width / 2, reg2);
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
            uint8x16_t reg1 = vld1q_u8(src);
            uint8x16_t reg2 = vld1q_u8(src + vector_width / 2);
            vst1q_u8(dst, reg1);
            vst1q_u8(dst + vector_width / 2, reg2);
        }

        struct vec
        {
            uint8x16_t lo, hi;
        };

        // Return internal representation of `src[0, vector_width)`.
        [[gnu::always_inline]]
        static inline vec loadvec(const uint8_t* src)
        {
            return vec{vld1q_u8(src), vld1q_u8(src + vector_width / 2)};
        }

        // First differing byte index (0-indexed) between `reg1` and `reg2`.
        // If there's no such index, return `vector_width`.
        [[gnu::always_inline]]
        static inline uint64_t lcp(const vec& reg1, const vec& reg2)
        {
            // thanks to danlark1 on HN: https://news.ycombinator.com/item?id=48925428
            const uint8x16_t eq0 = vceqq_u8(reg1.lo, reg2.lo);
            const uint8x16_t eq1 = vceqq_u8(reg1.hi, reg2.hi);
            const uint64_t mask0 = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq0), 4)), 0);
            const uint64_t mask1 = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq1), 4)), 0);
            // __builtin_ctzll(0) is UB, so the all-equal halves must be tested explicitly
            const uint64_t diff0 = ~mask0;
            if (diff0)
                return static_cast<uint64_t>(__builtin_ctzll(diff0)) >> 2;
            const uint64_t diff1 = ~mask1;
            if (diff1)
                return (vector_width / 2) + (static_cast<uint64_t>(__builtin_ctzll(diff1)) >> 2);
            return vector_width;
        }

        // `row` = 32 bytes, with 8 u32 lanes
        // Returns a mask with bit `j` set iff `((j'th lane) >> shift) == v`.
        [[gnu::always_inline]]
        static inline uint32_t eqmask8(const uint32_t* row, uint32_t v, uint32_t shift)
        {
            // a left shift by a negative count is a right shift
            const int32x4_t cnt = vdupq_n_s32(-int32_t(shift));
            const uint32x4_t want = vdupq_n_u32(v);
            const uint32x4_t eq0 = vceqq_u32(vshlq_u32(vld1q_u32(row), cnt), want);
            const uint32x4_t eq1 = vceqq_u32(vshlq_u32(vld1q_u32(row + 4), cnt), want);

            // NEON has no movemask, so we keep bit `j` in lane `j` and add the lanes up
            static const uint32_t bit[8] = {1, 2, 4, 8, 16, 32, 64, 128};
            const uint32x4_t hit0 = vandq_u32(eq0, vld1q_u32(bit));
            const uint32x4_t hit1 = vandq_u32(eq1, vld1q_u32(bit + 4));
            return vaddvq_u32(vorrq_u32(hit0, hit1));
        }

        // `row` = 32 bytes, with 8 u32 lanes
        // Does `row[1..7] = row[0..6]`, `row[0] = v`.
        [[gnu::always_inline]]
        static inline void rowpush8(uint32_t* row, uint32_t v)
        {
            const uint32x4_t lo = vld1q_u32(row), hi = vld1q_u32(row + 4);

            // hi = [lo[3], hi[0], hi[1], hi[2]]
            vst1q_u32(row + 4, vextq_u32(lo, hi, 3));

            // lo = [v, lo[0], lo[1], lo[2]]
            vst1q_u32(row, vextq_u32(vdupq_n_u32(v), lo, 3));
        }

        // `a`, `b` = 32 bytes each, with 8 u32 lanes. `a[j] + add` and `b[j]` must be below 2^31.
        // Returns a mask with bit `j` set iff `a[j] + add < b[j]`.
        [[gnu::always_inline]]
        static inline uint32_t addltmask8(const uint32_t* a, uint32_t add, const uint32_t* b)
        {
            const uint32x4_t bias = vdupq_n_u32(add);
            const uint32x4_t lt0 = vcltq_u32(vaddq_u32(vld1q_u32(a), bias), vld1q_u32(b));
            const uint32x4_t lt1 = vcltq_u32(vaddq_u32(vld1q_u32(a + 4), bias), vld1q_u32(b + 4));

            // NEON has no movemask, so we keep bit `j` in lane `j` and add the lanes up
            static const uint32_t bit[8] = {1, 2, 4, 8, 16, 32, 64, 128};
            const uint32x4_t hit0 = vandq_u32(lt0, vld1q_u32(bit));
            const uint32x4_t hit1 = vandq_u32(lt1, vld1q_u32(bit + 4));
            return vaddvq_u32(vorrq_u32(hit0, hit1));
        }

        // `a`, `b` = 32 bytes each, with 8 u32 lanes
        // Returns a mask with bit `j` set iff `a[j] < b[j]`.
        // CONDITION: every lane is below 2^31.
        [[gnu::always_inline]]
        static inline uint32_t ltmask8(const uint32_t* a, const uint32_t* b)
        {
            const uint32x4_t lt0 = vcltq_u32(vld1q_u32(a), vld1q_u32(b));
            const uint32x4_t lt1 = vcltq_u32(vld1q_u32(a + 4), vld1q_u32(b + 4));

            // NEON has no movemask, so we keep bit `j` in lane `j` and add the lanes up
            static const uint32_t bit[8] = {1, 2, 4, 8, 16, 32, 64, 128};
            const uint32x4_t hit0 = vandq_u32(lt0, vld1q_u32(bit));
            const uint32x4_t hit1 = vandq_u32(lt1, vld1q_u32(bit + 4));
            return vaddvq_u32(vorrq_u32(hit0, hit1));
        }

        // `dst`, `src` = 32 bytes each, with 8 u32 lanes
        // Does `dst[j] = src[j]` for every `j` that has bit `j` of `mask` set.
        [[gnu::always_inline]]
        static inline void blend8(uint32_t* dst, const uint32_t* src, uint32_t mask)
        {
            static const uint32_t bit[8] = {1, 2, 4, 8, 16, 32, 64, 128};
            const uint32x4_t m = vdupq_n_u32(mask);
            for (uint32_t half = 0; half < 2; ++half)
            {
                // lane `j` is all ones iff its bit of `mask` is set
                const uint32x4_t sel = vtstq_u32(m, vld1q_u32(bit + 4 * half));

                uint32_t* const p = dst + 4 * half;
                vst1q_u32(p, vbslq_u32(sel, vld1q_u32(src + 4 * half), vld1q_u32(p)));
            }
        }

        // `row` = 32 bytes, with 8 u32 lanes
        // Returns a mask with bit `j` set iff `((v - row[j]) & keep) == 0`.
        // Only used in light_loose_cimpl as of 0.9.0.
        [[gnu::always_inline]]
        static inline uint32_t submask8(const uint32_t* row, uint32_t v, uint32_t keep)
        {
            const uint32x4_t vv = vdupq_n_u32(v), kk = vdupq_n_u32(keep);
            // vtst sets a lane iff (a & b) != 0
            const uint32x4_t ne0 = vtstq_u32(vsubq_u32(vv, vld1q_u32(row)), kk);
            const uint32x4_t ne1 = vtstq_u32(vsubq_u32(vv, vld1q_u32(row + 4)), kk);

            static const uint32_t bit[8] = {1, 2, 4, 8, 16, 32, 64, 128};
            const uint32x4_t hit0 = vbicq_u32(vld1q_u32(bit), ne0);
            const uint32x4_t hit1 = vbicq_u32(vld1q_u32(bit + 4), ne1);
            return vaddvq_u32(vorrq_u32(hit0, hit1));
        }

        // NEON kernels for light and heavy
#if defined(MISA77_ASM_KERNELS)
        static constexpr bool has_light_kernel = true;
        static constexpr bool has_heavy_kernel = true;

        static uint8_t*
        light_kernel(const uint8_t* src, uint8_t* dst, const uint8_t* literals, uint8_t* out_limit) noexcept
        {
            return misa77_light_safe_kernel_neon(src, dst, literals, out_limit);
        }

        static uint64_t heavy_kernel(heavy::kernel_io* io) noexcept
        {
            return misa77_heavy_safe_kernel_neon(io);
        }
#else
        static constexpr bool has_light_kernel = false;
        static constexpr bool has_heavy_kernel = false;
#endif

        // NEON kernels for the entropy format
#if defined(MISA77_ASM_KERNELS)
        static constexpr bool has_entropy_kernel = true;
        static constexpr bool has_entropy_merge_kernel = true;

        static uint64_t entropy_kernel(entropy::kernel_io* io, uint64_t variant) noexcept
        {
            return misa77_entropy_safe_kernel_neon(io, variant);
        }

        static void entropy_huffman_kernel(huffman_decoder::kernel_io* io) noexcept
        {
            misa77_entropy_huffman_kernel_neon(io);
        }

        static void entropy_delta_kernel(uint8_t* b, uint8_t* e, uint64_t stride) noexcept
        {
            misa77_entropy_delta_kernel_neon(b, e, stride);
        }

        static int64_t entropy_merge_kernel(entropy::merge_io* io) noexcept
        {
            return misa77_entropy_merge_kernel_neon(io);
        }
#else
        static constexpr bool has_entropy_kernel = false;
        static constexpr bool has_entropy_merge_kernel = false;
#endif
    };
} // namespace misa77
