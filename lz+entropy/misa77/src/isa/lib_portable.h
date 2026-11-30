// misa77 - A codec optimized for decompression throughput
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Shreyas Ghildiyal <nonadhocproblems@gmail.com>

#pragma once

// Portable helper policy.
//
// CONTRACT: no ISA requirement, safe to include from any TU.

#include "format.h" // vector_width
#include "util.h"   // loadu8

#include <array>
#include <cstdint>
#include <cstring>

namespace misa77
{
    // The compiler should auto-vectorize the `memcpy` calls in here w.r.t. the target architecture,
    // whenever possible.
    class lib_portable
    {
    public:
        // Copies `src[0, vector_width)` to `src[dis, dis + vector_width)`
        // It's guaranteed that `dis >= vector_width`, so there's no aliasing.
        [[gnu::always_inline]]
        static inline void cyccpy(uint8_t* src, uint64_t dis)
        {
            memcpy(src + dis, src, vector_width);
        }

        // Copies `src[0, vector_width)` to `dst[0, vector_width)`.
        // It's guaranteed that the two ranges don't alias.
        [[gnu::always_inline]]
        static inline void copy32(uint8_t* __restrict dst, const uint8_t* __restrict src)
        {
            memcpy(dst, src, vector_width);
        }

        // Any internal representation of 32 bytes of contiguous data is fine.
        using vec = std::array<uint8_t, vector_width>;

        // Copies `src[0, vector_width)` to `src[dis, dis + vector_width)`.
        // We can have `dis = 0` here!!!
        // We need this because `dis = 0` is sometimes convenient but the memcpy in the portable
        // policy becomes UB
        [[gnu::always_inline]]
        static inline void safe_cyccpy(uint8_t* src, uint64_t dis)
        {
            // please vectorise this compiler san uwu
            vec tmp;
            memcpy(tmp.data(), src, vector_width);
            memcpy(src + dis, tmp.data(), vector_width);
        }

        // Return internal representation of `src[0, vector_width)`.
        [[gnu::always_inline]]
        static inline vec loadvec(const uint8_t* src)
        {
            vec ret;
            std::memcpy(ret.data(), src, vector_width);
            return ret;
        }

        // First differing byte index (0-indexed) between `reg1` and `reg2`.
        // If there's no such index, return `vector_width`.
        // Little-endian assumed:
        // ctz of the XOR points at the lowest differing bit, hence the lowest byte.
        [[gnu::always_inline]]
        static inline uint64_t lcp(const vec& reg1, const vec& reg2)
        {
            for (uint64_t off = 0; off < vector_width; off += 8)
            {
                const uint64_t x = loadu8(reg1.data() + off) ^ loadu8(reg2.data() + off);
                if (x)
                    return off + (static_cast<uint64_t>(__builtin_ctzll(x)) >> 3);
            }
            return vector_width;
        }

        // `row` = 32 bytes, with 8 u32 lanes
        // Returns a mask with bit `j` set iff `((j'th lane) >> shift) == v`.
        [[gnu::always_inline]]
        static inline uint32_t eqmask8(const uint32_t* row, uint32_t v, uint32_t shift)
        {
            uint32_t mask = 0;
            for (uint32_t j = 0; j < 8; ++j)
                mask |= uint32_t((row[j] >> shift) == v) << j;
            return mask;
        }

        // `row` = 32 bytes, with 8 u32 lanes
        // Does `row[1..7] = row[0..6]`, `row[0] = v`.
        [[gnu::always_inline]]
        static inline void rowpush8(uint32_t* row, uint32_t v)
        {
            memmove(row + 1, row, 7 * sizeof(uint32_t));
            row[0] = v;
        }

        // `a`, `b` = 32 bytes each, with 8 u32 lanes. `a[j] + add` and `b[j]` must be below 2^31.
        // Returns a mask with bit `j` set iff `a[j] + add < b[j]`.
        [[gnu::always_inline]]
        static inline uint32_t addltmask8(const uint32_t* a, uint32_t add, const uint32_t* b)
        {
            uint32_t mask = 0;
            for (uint32_t j = 0; j < 8; ++j)
                mask |= uint32_t(a[j] + add < b[j]) << j;
            return mask;
        }

        // `a`, `b` = 32 bytes each, with 8 u32 lanes
        // Returns a mask with bit `j` set iff `a[j] < b[j]`.
        // CONDITION: every lane is below 2^31.
        [[gnu::always_inline]]
        static inline uint32_t ltmask8(const uint32_t* a, const uint32_t* b)
        {
            uint32_t mask = 0;
            for (uint32_t j = 0; j < 8; ++j)
                mask |= uint32_t(a[j] < b[j]) << j;
            return mask;
        }

        // `dst`, `src` = 32 bytes each, with 8 u32 lanes
        // Does `dst[j] = src[j]` for every `j` that has bit `j` of `mask` set.
        [[gnu::always_inline]]
        static inline void blend8(uint32_t* dst, const uint32_t* src, uint32_t mask)
        {
            for (uint32_t j = 0; j < 8; ++j)
            {
                // all ones iff bit `j` of `mask` is set
                const uint32_t sel = 0 - ((mask >> j) & 1);
                dst[j] = (src[j] & sel) | (dst[j] & ~sel);
            }
        }

        // `row` = 32 bytes, with 8 u32 lanes
        // Returns a mask with bit `j` set iff `((v - row[j]) & keep) == 0`.
        // Only used in light_loose_cimpl as of 0.9.0.
        [[gnu::always_inline]]
        static inline uint32_t submask8(const uint32_t* row, uint32_t v, uint32_t keep)
        {
            uint32_t mask = 0;
            for (uint32_t j = 0; j < 8; ++j)
                mask |= uint32_t(((v - row[j]) & keep) == 0) << j;
            return mask;
        }

        // no portable kernels duh
        static constexpr bool has_light_kernel = false;
        static constexpr bool has_heavy_kernel = false;
        static constexpr bool has_entropy_kernel = false;
        static constexpr bool has_entropy_merge_kernel = false;
    };
} // namespace misa77
