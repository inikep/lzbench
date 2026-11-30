// misa77 - A codec optimized for decompression throughput
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Shreyas Ghildiyal <nonadhocproblems@gmail.com>

#pragma once

#include "format.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

// Hash tables of the fast and mid entropy encoders.

namespace misa77
{
    namespace hash_tables
    {
        // A tagged hash value is `[index: bits][tag: low 8 bits]`.
        // A slot is `[tag: (low 8 bits of hash)][low 24 bits of position]`.

        // position bits
        inline constexpr uint32_t pmask = 0xFFFFFF;

        // the slot for position `pos` with tagged hash `hash`
        [[gnu::always_inline]] inline uint32_t slot(uint32_t hash, uint64_t pos)
        {
            return hash << 24 | (uint32_t(pos) & pmask);
        }

        // Hash functions.
        // For all 4, `w` = 8 bytes loaded at the position, `bits` = log2 of the table's
        // number of rows.

        // Hash of the low 3 bytes of `w`. Not tagged, so directly returns the index.
        [[gnu::always_inline]] inline uint32_t hash3(uint64_t w, uint32_t bits)
        {
            return ((uint32_t(w) & 0xFFFFFFu) * 0x9E3779B1u) >> (32 - bits);
        }

        // Hash of the low 4 bytes of `w`. Returns [index: bits bits][tag: 8 bits].
        [[gnu::always_inline]] inline uint32_t hash4(uint64_t w, uint32_t bits)
        {
            return (uint32_t(w) * 0x9E3779B1u) >> (24 - bits);
        }

        // Hash of all 8 bytes of `w`. Returns [index: bits bits][tag: 8 bits].
        [[gnu::always_inline]] inline uint32_t hash8(uint64_t w, uint32_t bits)
        {
            return uint32_t((w * 0x9E3779B97F4A7C15ull) >> (56 - bits));
        }

        // Hash of `w` and the 8 bytes after it (`w2`). Returns [index: bits bits][tag: 8 bits].
        [[gnu::always_inline]] inline uint32_t hash16(uint64_t w, uint64_t w2, uint32_t bits)
        {
            const uint64_t h = w * 0x9E3779B97F4A7C15ull;
            return uint32_t((((h ^ (h >> 29)) + w2) * 0xC2B2AE3D27D4EB4Full) >> (56 - bits));
        }

        // Inserts slot `v` into a row of `W` slots (newest first).
        // We move all the old slots up by one, and the oldest one falls out.
        template <uint32_t W> [[gnu::always_inline]] inline void push(uint32_t* row, uint32_t v)
        {
            memmove(row + 1, row, 4 * (W - 1));
            row[0] = v;
        }

        // A zeroed array of `T`, starting on a cache line boundary (this is important! we have some tables with T = uint32_t and a performance assumption that "rows" don't span cache lines!).
        // An empty slot is "tag 0, position 0" (if invalid, it'll just fail our match checks).
        template <class T> struct table
        {
            std::vector<T> mem;

            // `t` points at the first cache-line-aligned element of `mem`
            T* t = nullptr;

            // `cnt` zeroed elements
            void init(uint64_t cnt)
            {
                // one cache line of slack to align into
                mem.assign(cnt + 64 / sizeof(T), 0);
                t = mem.data();
                while (reinterpret_cast<uintptr_t>(t) & 63)
                    ++t;
            }
        };

        // Inputs larger than this get max-size tables.
        inline constexpr uint64_t max_threshold = uint64_t(1) << 19;

        // no table gets fewer rows than 2^min_table_bits
        inline constexpr uint32_t min_table_bits = 6;

        // Returns `r`, indicating that an input of `n` bytes gets a table of size `2^r`
        // This exists because of compression on small inputs (for instance, 64 KiB blocks), where zeroing out big tables would dominate total compression time.
        inline uint32_t table_bits(uint32_t max_bits, uint64_t n)
        {
            uint32_t halvings = 0;
            while (halvings < max_bits and (n << halvings) <= max_threshold)
                ++halvings;

            const uint32_t floor_bits = std::min(max_bits, min_table_bits);
            return max_bits > halvings + floor_bits ? max_bits - halvings : floor_bits;
        }

        // Match lengths. These go through the vector compare of `isa_lib`.

        // Common prefix length of `a` and `b`, at most `max`.
        // Never reads `a[max]` or `b[max]` or beyond.
        template <class isa_lib>
        [[gnu::always_inline]] inline uint32_t lcp(const uint8_t* a, const uint8_t* b, uint32_t max)
        {
            constexpr uint32_t width = uint32_t(vector_width);
            uint32_t i = 0;
            while (i + width <= max)
            {
                const uint32_t l = uint32_t(isa_lib::lcp(isa_lib::loadvec(a + i), isa_lib::loadvec(b + i)));
                i += l;
                if (l < width)
                    return i;
            }
            while (i < max and a[i] == b[i])
                ++i;
            return i;
        }

        // Length of the match between `at` and `cand`, at most `max_len`.
        // `head` = the first `vector_width` bytes at `at`, already loaded.
        // CONDITION: `vector_width` bytes must be readable at both, whatever `max_len` is.
        template <class isa_lib>
        [[gnu::always_inline]] inline uint32_t
        mlen(const uint8_t* at, const uint8_t* cand, const typename isa_lib::vec& head, uint32_t max_len)
        {
            constexpr uint32_t width = uint32_t(vector_width);
            uint32_t len = uint32_t(isa_lib::lcp(head, isa_lib::loadvec(cand)));
            if (len == width and max_len > width) [[unlikely]]
                len += lcp<isa_lib>(at + width, cand + width, max_len - width);
            return std::min(len, max_len);
        }
    } // namespace hash_tables
} // namespace misa77
