// misa77 - A codec optimized for decompression throughput
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Shreyas Ghildiyal <nonadhocproblems@gmail.com>

#pragma once

#include "format.h"
#include "misa77/misa77.h"
#include "util.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace misa77
{
    namespace light_swift_detail
    {
        using namespace light;

        constexpr uint32_t hash_top = 16;
        constexpr uint32_t hash_siz = 1 << hash_top;
        constexpr uint32_t hash_mul = 2654435761;

        // Hash 4 bytes to an integer in `[0, 1 << hash_top)` (for the fallback table).
        [[gnu::always_inline]]
        inline uint32_t hash4(const uint32_t val)
        {
            return (val * hash_mul) >> (32 - hash_top);
        }

        constexpr uint64_t hash6_mul = 0x9E3779B185EBCA87; // 2^64 / phi

        // Hash the low 6 bytes of an 8-byte load (for the primary table)
        [[gnu::always_inline]]
        inline uint32_t hash6(const uint64_t val)
        {
            constexpr uint64_t mask = (uint64_t(1) << 48) - 1;
            return uint32_t(((val & mask) * hash6_mul) >> (64 - hash_top));
        }

        // Assuming that rem contains top 3 bits of the token, emits bytes specifying `n`.
        [[gnu::always_inline]]
        inline void emit_length_extras(uint8_t* dst, uint64_t& dlpos, uint64_t n, uint8_t rem)
        {
            if (rem != uint8_t(7)) [[likely]]
                return;

            // Write this unconditionally first, if it's wrong we'll just overwrite
            dst[dlpos] = static_cast<uint8_t>(n);

            constexpr uint64_t ext_full = 255;
            if (n >= ext_full) [[unlikely]]
            {
                while (n >= ext_full) [[unlikely]]
                    dst[dlpos] = ext_full, ++dlpos, n -= ext_full;
                dst[dlpos] = static_cast<uint8_t>(n);
            }

            ++dlpos;
        }

        // A match must save enough bytes to pay for its token
        constexpr uint64_t accept_len = 7;
        static_assert(accept_len >= min_match_len);

        // We ideally want to keep literal length `<= fire_at`
        constexpr uint64_t fire_at = 6;

        // When you've gone `p` hashtab searches without a match, advance the pointer by `p >>
        // skip_shift`
        constexpr uint64_t skip_shift = 6;

        // Regime counter: an adaptive value in `[0, regime_cap]`
        // Runs with literal length in `[7, 32]` have a vote of `+2`, others `-1`
        inline constexpr int64_t regime_cap = 64;
        inline constexpr int64_t regime_threshold = 32;

    } // namespace light_swift_detail

    // Returns number of bytes written to `dst`, and 0 on failure.
    // `isa_lib` is ISA-dependent.
    template <class isa_lib>
    uint64_t
    light_swift_cimpl(const uint8_t* __restrict src, uint64_t src_size, uint8_t* __restrict dst, uint64_t dst_cap)
    {
        using namespace light;
        using namespace light_swift_detail;

        static_assert(max_match_len >= 32);

        if (compressed_size_bound(src_size) > dst_cap)
            return 0;

        // Left pointer in the destination buffer (metadata and control bytes)
        uint64_t dlpos = 0;

        // Right pointer in the destination buffer (literal bytes)
        // We've written to `[drpos, dst_cap)` at any given point of time
        uint64_t drpos = dst_cap;

        storeu8(dst, src_size);
        dlpos += 8;

        // Small source
        if (src_size <= small_lim)
        {
            if (src_size != 0)
                memcpy(dst + dlpos, src, src_size);
            dlpos += src_size;
            return dlpos;
        }

        uint64_t literal_suffix_pos = dlpos;
        dlpos += 8;

        // Ensure that the last `literal_suffix` bytes will be literals
        uint64_t match_end_limit = (src_size < literal_suffix ? 0 : src_size - literal_suffix);

        // Beginning of the pending literal window
        uint64_t lit = 0;

        // `[lit, pos]` corresponds to the new range from the src buffer we're going to be
        // turning into a lit + match pair
        uint64_t pos = 0;

        // `[0, hpos)` represents the range we've written into the hashtables
        uint64_t hpos = 0;

        uint64_t miss_run = 0;

        // Two single-slot tables. `hashtab6` is for match quality, `hashtab4` exists to
        // prevent too long literal lengths.
        std::vector<uint16_t> hashtab6(hash_siz);
        std::vector<uint16_t> hashtab4(hash_siz);

        // Last remembered match
        uint64_t cand_pos = 0, cand_len = 0, cand_lst = 0;

        // Adaptive variable that reflects values of lit_len we've been getting for recent sequences
        int64_t regime = 0;

        // Distance of the last match if it had the full length, else 0
        uint64_t rep_dis = 0;

        while (pos + max_match_len <= match_end_limit)
        {
            // Reduce branch misses, `batch = 8` performs well empirically
            constexpr uint64_t batch = 8;
            while (pos >= hpos + hashtab_lag + batch) [[unlikely]]
            {
#pragma GCC unroll batch
                for (uint64_t i = 0; i < batch; i++)
                {
                    hashtab6[hash6(loadu8(src + hpos + i))] = uint16_t(hpos + i);

                    // The fallback table only needs recency, so half density suffices
                    if ((hpos + i) % 2 == 0)
                        hashtab4[hash4(loadu4(src + hpos + i))] = uint16_t(hpos + i);
                }
                hpos += batch;
            }

            uint64_t lst = 0;
            uint64_t match_len = 0;

            if (pos > hashtab_lag) [[likely]]
            {
                // After a match of the full length, the next one often continues at the same distance.
                bool rep_hit = false;
                if (rep_dis != 0)
                {
                    typename isa_lib::vec reg = isa_lib::loadvec(src + pos);
                    typename isa_lib::vec ireg = isa_lib::loadvec(src + pos - rep_dis);
                    if (isa_lib::lcp(reg, ireg) == max_match_len)
                        lst = pos - rep_dis, match_len = max_match_len, rep_hit = true;
                }

                if (not rep_hit)
                {
                    // A cheap filter here is that `lcp >= min_match_len` iff the first 4 bytes agree
                    const uint32_t val4 = loadu4(src + pos);
                    uint16_t d = uint16_t(pos - hashtab6[hash6(loadu8(src + pos))] - hashtab_lag - 1);

                    // Guaranteed to lie within `[pos - 2^16 - hashtab_lag, pos - hashtab_lag)`
                    uint64_t ilst = (pos - max_match_len - 1 - d);
                    bool hit = (loadu4(src + ilst) == val4);

                    // Only look at the fallback table when the remembered-candidate slot is empty
                    if (!hit and cand_len == 0)
                    {
                        uint16_t d4 = uint16_t(pos - hashtab4[hash4(val4)] - hashtab_lag - 1);
                        ilst = (pos - max_match_len - 1 - d4);
                        hit = (loadu4(src + ilst) == val4);
                    }

                    if (hit)
                    {
                        typename isa_lib::vec reg = isa_lib::loadvec(src + pos);
                        typename isa_lib::vec ireg = isa_lib::loadvec(src + ilst);
                        lst = ilst;
                        match_len = isa_lib::lcp(reg, ireg);
                    }
                }
            }

            // We've inserted stuff into the hashtables assuming this value of `pos`, so we cannot
            // probe them for any starting position behind this one going forward. This is
            // important as `pos` is regressed ahead.
            uint64_t pos_safe_bound = pos;

            bool accept = (match_len >= accept_len);

            uint64_t pend = pos - lit;
            bool fire = (regime >= regime_threshold ? pend >= fire_at : pend == fire_at);

            // We don't have an ideal match
            if (!accept)
            {
                if (fire)
                {
                    // Prefer the one ending later between this position and the last remembered one
                    if (cand_len != 0 and (match_len < min_match_len or cand_pos + cand_len >= pos + match_len))
                    {
                        pos = cand_pos;
                        lst = cand_lst;
                        match_len = cand_len;
                    }

                    // Note that if `accept` becomes false here, pos isn't pushed back by the above
                    // branch
                    accept = (match_len >= min_match_len);
                }
                else if (match_len >= min_match_len and (cand_len == 0 or pos + match_len >= cand_pos + cand_len))
                {
                    // This position becomes the new candidate
                    cand_pos = pos;
                    cand_len = match_len;
                    cand_lst = lst;
                }
            }

            if (accept)
            {
                // Extend the match backwards (note that `dis` in `(hashtab_lag, 2^16 +
                // hashtab_lag]` holds).
                // Extending `pos` backwards here is safe because we're not looking into the
                // hashtables.
                while (pos > lit and lst > 0 and match_len < max_match_len and src[pos - 1] == src[lst - 1])
                {
                    --pos;
                    --lst;
                    ++match_len;
                }

                uint64_t norm_match_len = match_len - min_match_len + 1;

                // `src[lit, pos)` are the literals
                uint64_t lit_len = pos - lit;

                // regime vote
                regime += (7 <= lit_len and lit_len <= 32 ? 2 : -1);
                regime = std::clamp<int64_t>(regime, 0, regime_cap);

                // Token Byte
                uint8_t lrem = std::min(uint64_t(7), lit_len);
                dst[dlpos] = static_cast<uint8_t>((lrem << 5) | (norm_match_len));
                lit_len -= lrem;
                ++dlpos;

                // 2 Distance bytes
                uint64_t dis = pos - lst;
                uint16_t dbytes = dis - hashtab_lag - 1;
                storeu2(dst + dlpos, dbytes);
                dlpos += 2;

                // Extra literal length bytes
                emit_length_extras(dst, dlpos, lit_len, lrem);

                // Literal bytes
                if (lit < pos)
                {
                    uint64_t lit_cnt = pos - lit;
                    drpos -= lit_cnt;

                    // Fixed 16-byte copy ending at the old drpos.
                    // The fire rule keeps runs short so the branch is predictable.
                    if (lit_cnt <= 16) [[likely]]
                        memcpy(dst + drpos + lit_cnt - 16, src + lit + lit_cnt - 16, 16);
                    else
                        memcpy(dst + drpos, src + lit, lit_cnt);
                }

                rep_dis = (match_len == max_match_len ? dis : 0);
                pos += match_len;
                lit = pos;
                pos = std::max(pos, pos_safe_bound);
                cand_len = 0;
                miss_run = 0;
            }
            else
            {
                pos += 1 + (miss_run >> skip_shift);
                ++miss_run;
            }
        }

        // Close the gap between the two streams by moving the literal stream to the left
        if (drpos < dst_cap)
        {
            memmove(dst + dlpos, dst + drpos, dst_cap - drpos);
            dlpos += dst_cap - drpos;
        }

        // Just deal with the last few literals (guaranteed to be `>= literal_suffix >=
        // vector_width` bytes)
        uint64_t literal_suffix_cnt = src_size - lit;
        storeu8(dst + literal_suffix_pos, literal_suffix_cnt);
        memcpy(dst + dlpos, src + lit, literal_suffix_cnt);
        dlpos += literal_suffix_cnt;

        return dlpos;
    }

} // namespace misa77
