// misa77 - A codec optimized for decompression throughput
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Shreyas Ghildiyal <nonadhocproblems@gmail.com>

#pragma once

#include "format.h"
#include "util.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

// Encoder side of the entropy format's Huffman payload:
// [table][`payload_split` bit strings][u16 size of each but the last]

namespace misa77
{
    namespace huffman_encoder
    {
        using namespace entropy;
        using namespace entropy::huffman;

        inline constexpr uint32_t symbol_cnt = 256;
        // sparse table: [mode][presence bitmap][one nibble per present symbol]
        inline constexpr uint64_t bitmap_bytes = symbol_cnt / 8;
        // flat table: [mode][one nibble per symbol]
        inline constexpr uint64_t flat_table_size = 1 + symbol_cnt / 2;
        inline constexpr uint64_t size_fields = (payload_split - 1) * split_size_bytes;

        // `write_streams` stores 8 bytes at a time, so it may write this far past a bit string's end
        inline constexpr uint64_t write_slack = 8;

        // Largest payload for `n` symbols (+ `write_slack`): what the destination of `encode` needs
        constexpr uint64_t bound(uint64_t n)
        {
            return flat_table_size + size_fields + (n * max_code_len + 7) / 8 + payload_split + write_slack;
        }

        // Optimal code lengths limited to `max_code_len` (package-merge).
        // Absent symbols have `len[a] = 0`, and if there's only one symbol, it gets length 1.
        // Returns the total number of code bits.
        inline uint64_t code_lengths(const uint32_t* cnt, uint8_t* len)
        {
            // present symbols as `cnt << 8 | symbol`, sorted (so by count, then symbol)
            uint64_t key[symbol_cnt];
            uint32_t m = 0;
            for (uint32_t a = 0; a < symbol_cnt; ++a)
            {
                len[a] = 0;
                if (cnt[a])
                    key[m++] = uint64_t(cnt[a]) << 8 | a;
            }
            if (m == 0)
                return 0;
            if (m == 1)
            {
                len[key[0] & 255] = 1;
                return key[0] >> 8;
            }
            std::sort(key, key + m);

            // leaf weights, with a sentinel
            uint64_t leaf_w[symbol_cnt + 1];
            for (uint32_t i = 0; i < m; ++i)
                leaf_w[i] = key[i] >> 8;
            leaf_w[m] = ~uint64_t(0);

            // Each level's list = the leaves merged with the packages (pairs) of the previous
            // level's list, by weight (a leaf first on ties).
            // We only keep the list's weights, and `leaves[l][k]` = leaves among level l's first k items.
            constexpr uint32_t max_items = 2 * symbol_cnt + 2;
            uint64_t w_a[max_items], w_b[max_items];
            uint16_t leaves[max_code_len][max_items];
            uint64_t *prev = w_a, *cur = w_b;
            uint32_t prev_cnt = 0;
            for (uint32_t l = 0; l < max_code_len; ++l)
            {
                const uint32_t pkg_cnt = prev_cnt / 2, total = m + pkg_cnt;
                uint32_t i = 0, j = 0;
                leaves[l][0] = 0;
                for (uint32_t k = 0; k < total; ++k)
                {
                    const uint64_t pkg_w = j < pkg_cnt ? prev[2 * j] + prev[2 * j + 1] : ~uint64_t(0);
                    const bool leaf = j >= pkg_cnt or (i < m and leaf_w[i] <= pkg_w);
                    cur[k] = leaf ? leaf_w[i] : pkg_w;
                    i += leaf, j += not leaf;
                    leaves[l][k + 1] = uint16_t(i);
                }
                std::swap(prev, cur);
                prev_cnt = total;
            }

            // The last level uses its first 2m - 2 items. A level that uses its first k items, a of
            // them leaves, adds 1 to the length of the a lightest symbols, and uses the first
            // 2 (k - a) items one level down.
            // `add[i]` - `add[i - 1]` = change in length between sorted symbols i - 1 and i
            uint16_t add[symbol_cnt + 1] = {};
            uint32_t k = 2 * m - 2;
            for (uint32_t l = max_code_len; l-- > 0 and k;)
            {
                const uint32_t a = leaves[l][k];
                add[0]++, add[a]--;
                k = 2 * (k - a);
            }

            uint64_t bits = 0;
            uint32_t cur_len = 0;
            for (uint32_t i = 0; i < m; ++i)
            {
                cur_len = (cur_len + add[i]) & 0xFFFF;
                len[key[i] & 255] = uint8_t(cur_len);
                bits += (key[i] >> 8) * cur_len;
            }
            return bits;
        }

        // Canonical code in (length, symbol) order, stored bit-reversed (decoders read LSB first)
        inline void codewords(const uint8_t* len, uint16_t* code)
        {
            uint32_t c = 0;
            for (uint32_t l = 1; l <= max_code_len; ++l)
            {
                for (uint32_t s = 0; s < symbol_cnt; ++s)
                    if (len[s] == l)
                    {
                        uint32_t r = 0;
                        for (uint32_t b = 0; b < l; ++b)
                            r |= ((c >> b) & 1) << (l - 1 - b);
                        code[s] = uint16_t(r);
                        ++c;
                    }
                c <<= 1;
            }
        }

        // Size of the table for code lengths `len`: the sparse form if it is smaller, else the flat one
        inline uint64_t table_size(const uint8_t* len)
        {
            uint32_t present = 0;
            for (uint32_t a = 0; a < symbol_cnt; ++a)
                present += len[a] != 0;
            return std::min(1 + bitmap_bytes + (present + 1) / 2, flat_table_size);
        }

        // Returns its size
        inline uint64_t write_table(uint8_t* dst, const uint8_t* len)
        {
            const uint64_t size = table_size(len);
            if (size < flat_table_size)
            {
                dst[0] = table_sparse;
                memset(dst + 1, 0, size - 1);
                uint32_t j = 0;
                for (uint32_t a = 0; a < symbol_cnt; ++a)
                    if (len[a])
                    {
                        dst[1 + (a >> 3)] |= uint8_t(1u << (a & 7));
                        dst[1 + bitmap_bytes + (j >> 1)] |= uint8_t(len[a] << (4 * (j & 1)));
                        ++j;
                    }
                return size;
            }
            dst[0] = table_flat;
            memset(dst + 1, 0, flat_table_size - 1);
            for (uint32_t a = 0; a < symbol_cnt; ++a)
                dst[1 + (a >> 1)] |= uint8_t(len[a] << (4 * (a & 1)));
            return flat_table_size;
        }

        // Symbols are coded back to front.
        // Decode index j is `s[n - 1 - j]`, in bit string `j % payload_split`.
        // `dst` needs `write_slack` bytes past what is written.
        // Returns bytes written.
        inline uint64_t write_streams(uint8_t* dst, const uint8_t* s, uint64_t n, const uint8_t* len)
        {
            uint16_t code[symbol_cnt] = {};
            codewords(len, code);
            uint8_t* out = dst;
            uint64_t sz[payload_split];
            for (uint32_t k = 0; k < payload_split; ++k)
            {
                const uint8_t* const start = out;
                uint64_t acc = 0;
                uint32_t nb = 0;
                for (uint64_t j = k; j < n; j += payload_split)
                {
                    const uint8_t a = s[n - 1 - j];
                    acc |= uint64_t(code[a]) << nb;
                    nb += len[a];

                    // store everything, keep the whole bytes
                    storeu8(out, acc);
                    out += nb >> 3;
                    acc >>= nb & 56;
                    nb &= 7;
                }
                if (nb)
                    *out++ = uint8_t(acc);
                sz[k] = uint64_t(out - start);
            }
            for (uint32_t k = 0; k + 1 < payload_split; ++k)
                for (uint32_t b = 0; b < split_size_bytes; ++b)
                    *out++ = uint8_t(sz[k] >> (8 * b));
            return uint64_t(out - dst);
        }

        // Exact size of what `write_table` + `write_streams` write for `s[0, n)` under `len`.
        inline uint64_t coded_size(const uint8_t* s, uint64_t n, const uint8_t* len)
        {
            // bits of each bit string
            uint64_t bits[payload_split] = {};
            for (uint64_t j = 0; j < n; ++j)
                bits[j % payload_split] += len[s[n - 1 - j]];

            uint64_t size = table_size(len) + size_fields;
            for (uint32_t k = 0; k < payload_split; ++k)
                size += (bits[k] + 7) / 8;
            return size;
        }

        // `dst` needs `bound(n)` bytes. Returns bytes written.
        inline uint64_t encode(uint8_t* dst, const uint8_t* s, uint64_t n)
        {
            uint32_t cnt[symbol_cnt] = {};
            for (uint64_t i = 0; i < n; ++i)
                cnt[s[i]]++;
            uint8_t len[symbol_cnt];
            code_lengths(cnt, len);
            const uint64_t tb = write_table(dst, len);
            return tb + write_streams(dst + tb, s, n, len);
        }
    } // namespace huffman_encoder
} // namespace misa77
