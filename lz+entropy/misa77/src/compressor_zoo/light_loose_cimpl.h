// misa77 - A codec optimized for decompression throughput
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Shreyas Ghildiyal <nonadhocproblems@gmail.com>

#pragma once

#include "format.h"
#include "misa77/misa77.h"
#include "util.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

namespace misa77
{
    namespace light_loose_detail
    {
        using namespace light;

        // The hashtable has `1 << row_bits` rows of `row_wid` slots each.
        // `row_bits` is `max_row_bits` (1 MiB in total) unless the input is small.
        constexpr uint32_t max_row_bits = 14;
        constexpr uint32_t min_row_bits = 6;

        // Small inputs get the smallest table with this many slots per input byte.
        // Clearing the table would dominate the call for small inputs otherwise.
        constexpr uint64_t small_scale = 4;

        constexpr uint32_t row_wid = 16;

        // Each row is a ring buffer of slots, with all positions in the row having the same hash for their first 4 bytes.
        // A slot takes the following form:
        //   bits 12..31 = position mod 2^20
        //   bits 8..11  = tag4, a hash of the first 4 bytes (bits that the row index does not use)
        //   bits 4..7   = tag5, a hash of the first 5 bytes
        //   bits 0..3   = tag7, a hash of the first 7 bytes
        // The tags let us avoid loading positions that *definitely* have LCP < corresponding number of bytes in the unequal hash.
        struct alignas(64) row
        {
            uint32_t slot[row_wid];
        };
        static_assert(sizeof(row) == 64);

        constexpr uint32_t pos_shift = 12;

        // `(key - slot) & keep4 == 0` iff the slot lies in the window and tag4 == the key's.
        // The top 4 bits of the difference are clear iff the positions differ by less than 2^16.
        constexpr uint32_t keep4 = 0xF0000F00;
        // Same, for tag4 and tag5
        constexpr uint32_t keep5 = 0xF0000FF0;
        // Same, for all three tags
        constexpr uint32_t keep7 = 0xF0000FFF;

        struct key
        {
            // Row index
            uint32_t bucket;
            // tag4 << 8 | tag5 << 4 | tag7
            uint32_t tags;
        };

        // Computes the row index and the tags for the 7 lower bytes of `v`, with one multiply.
        [[gnu::always_inline]]
        inline key make_key(const uint64_t v, const uint32_t row_bits)
        {
            constexpr uint64_t hash_mul = 0x9E3779B19E3779B1;

            const uint64_t p = v * hash_mul;

            // DEPEND ONLY ON THE FIRST 4 BYTES:
            // bucket = bits[32 - row_bits, 32) of hash
            // tag4 = bits[28 - row_bits, 32 - row_bits)

            // DEPENDS ON THE FIRST 5 BYTES:
            // tag5 = bits[36, 40)

            // DEPENDS ON THE FIRST 7 BYTES:
            // tag7 = bits[52, 56)

            const uint32_t lo = uint32_t(p);
            const uint32_t tag4 = (lo >> (28 - row_bits)) & 0xF;
            const uint32_t tag5 = uint32_t(p >> 36) & 0xF;
            const uint32_t tag7 = uint32_t(p >> 52) & 0xF;
            return {lo >> (32 - row_bits), tag4 << 8 | tag5 << 4 | tag7};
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

        // Preferable lowerbound for match length (derived from the YOLO vector for now)
        constexpr uint64_t accept_len = 7;
        static_assert(accept_len >= min_match_len);

        // We ideally want to keep literal length `<= fire_at`
        constexpr uint64_t fire_at = 6;

        // When you've gone `p` hashtab searches without a match, advance the pointer by `p >>
        // skip_shift`
        constexpr uint64_t skip_shift = 6;

        // When no slot can reach `accept_len`, we compare at most this many of the weaker ones.
        constexpr uint32_t weak_tries = 2;

        // After a match of the full length, we try the same distance again before probing the hashtable.
        // Only for distances from `rep_min_dis`. A chain of full-length copies at a shorter distance
        // makes the decoder read what it has just written, which decodes a lot slower.
        constexpr uint64_t rep_min_dis = 128;

        // Regime counter: an adaptive value in `[0, regime_cap]`
        // Runs with literal length in `[7, 32]` have a vote of `+2`, others `-1`
        inline constexpr int64_t regime_cap = 64;
        inline constexpr int64_t regime_threshold = 32;

    } // namespace light_loose_detail

    // Returns number of bytes written to `dst`, and 0 on failure.
    // `isa_lib` is ISA-dependent.
    template <class isa_lib>
    uint64_t
    light_loose_cimpl(const uint8_t* __restrict src, uint64_t src_size, uint8_t* __restrict dst, uint64_t dst_cap)
    {
        using namespace light;
        using namespace light_loose_detail;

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

        // `[0, hpos)` represents the range we've written into the hashtable
        uint64_t hpos = 0;

        uint64_t miss_run = 0;

        uint32_t row_bits = min_row_bits;
        while (row_bits < max_row_bits and (uint64_t(row_wid) << row_bits) < small_scale * src_size)
            ++row_bits;

        std::vector<row> hashtab(uint64_t(1) << row_bits);

        // Next slot to overwrite in each row
        std::vector<uint8_t> hashtab_idx(uint64_t(1) << row_bits);

        // Last remembered match
        uint64_t cand_pos = 0, cand_len = 0, cand_lst = 0;

        // Adaptive variable that reflects values of lit_len we've been getting for recent sequences
        int64_t regime = 0;

        // Distance of the last match if it had the full length and was at least `rep_min_dis` away, else 0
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
                    const key k = make_key(loadu8(src + hpos + i), row_bits);
                    const uint32_t slot = hashtab_idx[k.bucket];

                    // The shift drops the high bits of the position
                    hashtab[k.bucket].slot[slot] = uint32_t(hpos + i) << pos_shift | k.tags;

                    // Just cycle the pointer in the ring buffer
                    hashtab_idx[k.bucket] = uint8_t((slot + 1) % row_wid);
                }
                hpos += batch;
            }

            uint64_t lst = 0;
            uint64_t match_len = 0;

            if (pos > hashtab_lag) [[likely]]
            {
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
                    const key k = make_key(loadu8(src + pos), row_bits);
                    const uint32_t* slots = hashtab[k.bucket].slot;

                    // A slot at distance `hashtab_lag + 1 + d` holds the position `pos - hashtab_lag - 1 - d`
                    const uint32_t base = uint32_t(pos - hashtab_lag - 1) << pos_shift;

                    // Returns a mask of the slots of the row that pass the test described at `keep4`.
                    // The tags below the ones we test are set to all ones in `key`, so that they never borrow.
                    auto test = [&](const uint32_t key, const uint32_t keep) -> uint32_t
                    { return isa_lib::submask8(slots, key, keep) | isa_lib::submask8(slots + 8, key, keep) << 8; };

                    // Compares the slots in `mask` one by one and keeps the longest match.
                    // Stops after `tries` slots, or when the match reaches `stop`.
                    typename isa_lib::vec reg;
                    auto compare = [&](uint32_t mask, uint32_t tries, const uint64_t stop)
                    {
                        while (mask != 0 and tries != 0 and match_len < stop)
                        {
                            const uint32_t slot = uint32_t(std::countr_zero(mask));
                            mask &= mask - 1;
                            --tries;

                            uint16_t d = uint16_t(pos - hashtab_lag - 1 - (slots[slot] >> pos_shift));

                            // Guaranteed to lie within `[pos - 2^16 - hashtab_lag, pos - hashtab_lag)`
                            uint64_t ilst = (pos - max_match_len - 1 - d);
                            typename isa_lib::vec ireg = isa_lib::loadvec(src + ilst);
                            uint32_t imatch_len = isa_lib::lcp(reg, ireg);
                            lst = (imatch_len > match_len ? ilst : lst);
                            match_len = (imatch_len > match_len ? imatch_len : match_len);
                        }
                    };

                    const uint32_t mask4 = test(base | k.tags | 0xFF, keep4);

                    // If `mask4` is empty, no slot in the window can match `min_match_len` bytes
                    if (mask4 != 0)
                    {
                        reg = isa_lib::loadvec(src + pos);

                        // Every slot that can reach `accept_len` is in `mask7`, so we compare them all
                        const uint32_t mask7 = test(base | k.tags, keep7);
                        compare(mask7, row_wid, max_match_len);

                        // Now the match can only become the remembered candidate or get fired.
                        // A short one will do, so we only compare a few of the slots with the best tags.
                        if (match_len < accept_len)
                        {
                            const uint32_t mask5 = test(base | k.tags | 0xF, keep5) & ~mask7;
                            if (mask5 != 0)
                                compare(mask5, weak_tries, accept_len - 1);
                            else
                                compare(mask4 & ~mask7, weak_tries, min_match_len);
                        }
                    }
                }
            }

            // We've inserted stuff into the hashtable assuming this value of `pos`, so we cannot
            // probe the hashtable for any starting position behind this one going forward. This is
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
                // hashtable.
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

                rep_dis = (match_len == max_match_len and dis >= rep_min_dis ? dis : 0);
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
