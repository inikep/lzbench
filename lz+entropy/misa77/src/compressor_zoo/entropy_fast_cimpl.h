// misa77 - A codec optimized for decompression throughput
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Shreyas Ghildiyal <nonadhocproblems@gmail.com>

#pragma once

#include "entropy/block_coder.h"
#include "entropy/hash_tables.h"
#include "format.h"
#include "util.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

// Fast-encode level for the entropy format.
// This level:
// - has no DELTA
// - uses 3 hash-tables for match-finding
// - uses a greedy-ish parse with lookahead and back-extension

namespace misa77
{
    namespace entropy_fast_detail
    {
        using namespace block_coder;
        using namespace hash_tables;

        // Encoding helper that remembers stuff across blocks.
        template <class isa_lib> struct encoder
        {
            using vec = typename isa_lib::vec;

            // helper to produce streams given LZ instructions
            block_coder::coder coder;

            // the input
            const uint8_t* s;

            // log2 of each table's rows for a large input (smaller inputs get smaller tables)
            static constexpr uint32_t h3_max_bits = 14; // 32 KiB (stays in L1)
            static constexpr uint32_t h4_max_bits = 20; // 4 MiB
            static constexpr uint32_t h8_max_bits = 19; // 16 MiB with rows of `row8`

            // each table has 2^bits rows
            uint32_t h3_bits, h4_bits, h8_bits;

            // 3-byte hash table
            // hash of 3 bytes = [index : h3_bits]
            // we store h3_tab[index] = [low 16 bits of position]
            table<uint16_t> h3_tab;

            // 4-byte hash table
            // hash of 4 bytes = [index: h4_bits][tag: 8 bits]
            // we store h4_tab[index] = [tag][low 24 bits of position]
            table<uint32_t> h4_tab;

            // slots per row of the h8 table
            static constexpr uint32_t row8 = 8;

            // 8-byte hash table
            // hash of 8 bytes = [index: h8_bits][tag: 8 bits]
            // we store h8_tab[index] = a row with row8 slots of [tag][low 24 bits of position]
            table<uint32_t> h8_tab;

            // `pf_at` runs this many positions ahead of the insert
            static constexpr uint32_t pf_dist = 64;
            // its 8-byte load stays inside the input
            static_assert(pf_dist + 8 <= suffix_size + min_dis);

            // first position not seen by `insert_upto` / `pf_at`
            uint64_t next_ins = 0, next_pf = 0;

            // size of the following ring buffer
            static constexpr uint32_t hq_n = 256;
            static_assert(hq_n > pf_dist and (hq_n & (hq_n - 1)) == 0);

            // ring-buffer containing `hash8 << 32 | hash4` of the positions `pf_at` has seen and `insert_upto` hasn't
            uint64_t hq[hq_n];

            // a later position must gain this much more to displace the match in hand
            static constexpr int64_t look_bias = 2 * int64_t(price_table::unit);

            // start of the current block
            uint64_t cur_bs = 0;

            // prefix sums of the block's literal prices (assuming plain literals, and not SUB)
            std::vector<uint32_t> lit_pre;

            // if SUB literals, prices depend on the repeat distance, so prefix sums are made on
            // demand for `[sub_base, sub_end)` under `sub_rep_dis`
            uint32_t sub_rep_dis = 0;
            uint64_t sub_base = 0, sub_end = 0;
            std::vector<uint32_t> sub_lit_pre;

            // `n` = input size, `cap` = size of the largest block
            encoder(const uint8_t* src, uint64_t n, uint32_t cap) : coder(cap), s(src)
            {
                // small inputs get smaller tables
                h3_bits = table_bits(h3_max_bits, n);
                h4_bits = table_bits(h4_max_bits, n);
                h8_bits = table_bits(h8_max_bits, n);
                h3_tab.init(uint64_t(1) << h3_bits);
                h4_tab.init(uint64_t(1) << h4_bits);
                h8_tab.init(uint64_t(row8) << h8_bits);

                lit_pre.resize(cap + 1), sub_lit_pre.resize(cap + 128);

                // `insert_upto` expects the prefetch to be `pf_dist` ahead
                for (; next_pf < pf_dist; ++next_pf)
                    pf_at(next_pf);
            }

            // Prepares position y for eventual insertion into the tables.
            // We compute h4 and h8 table hashes, store them in a ring-buffer, and prefetch their rows from their respective tables.
            [[gnu::always_inline]] void pf_at(uint64_t y)
            {
                const uint64_t w = loadu8(s + y);
                const uint32_t h4 = hash4(w, h4_bits), h8 = hash8(w, h8_bits);
                hq[y % hq_n] = uint64_t(h8) << 32 | h4;
                __builtin_prefetch(h4_tab.t + (h4 >> 8));
                __builtin_prefetch(h8_tab.t + uint64_t(h8 >> 8) * row8);
            }

            // Inserts every position that isn't in the tables yet (`[next_ins, p - min_dis]`).
            [[gnu::always_inline]] void insert_upto(uint64_t p)
            {
                if (next_ins + min_dis > p)
                    return;

                // insert `[next_ins, end)`
                // the 8-byte loads here and in `pf_at` stay inside the input because of the suffix
                const uint64_t end = p - min_dis + 1;
                for (uint64_t q = next_ins; q < end; ++q)
                {
                    // keep the prefetch `pf_dist` positions ahead of the insert
                    if (next_pf <= q + pf_dist)
                        pf_at(next_pf), ++next_pf;

                    // h3 table (low 16 bits of the position, no tag)
                    h3_tab.t[hash3(loadu4(s + q), h3_bits)] = uint16_t(q);

                    // the hashes `pf_at` saved for `q`
                    const uint64_t h = hq[q % hq_n];
                    const uint32_t h4 = uint32_t(h), h8 = uint32_t(h >> 32);

                    // h4 table
                    h4_tab.t[h4 >> 8] = slot(h4, q);

                    // h8 table
                    isa_lib::rowpush8(h8_tab.t + uint64_t(h8 >> 8) * row8, slot(h8, q));
                }
                next_ins = end;
            }

            // a match the parse may take at some position
            struct cand
            {
                uint32_t len = 0, dis = 0, kind = tk_lit;

                // a proxy for (space savings + decode time savings), higher is better
                int64_t gain = INT64_MIN;
            };

            // A crude estimate for the price of coding `[p, p + len)` as literals, given the current repeat distance.
            // We derive this by scaling up the price of (at most) the first 64 bytes starting at p.
            [[gnu::always_inline]] int64_t litsum(uint64_t p, uint32_t len, uint32_t rep_dis)
            {
                const price_table& prices = coder.prices;

                // We scale up these many bytes starting at p
                const uint32_t sum_len = std::min(len, 64u);
                int64_t sum;

                // the last block didn't use sub, we assume that this one doesn't either
                if (not prices.sub)
                {
                    // just plain literals, `block` made these prefix sums for us
                    sum = int64_t(lit_pre[p + sum_len - cur_bs]) - int64_t(lit_pre[p - cur_bs]);
                }
                // SUB literals: a byte is coded as its difference with the byte `rep_dis` back,
                // so its price depends on `rep_dis`.
                // `sub_lit_pre[i]` = price of `[sub_base, sub_base + i)` under `sub_rep_dis`, filled up
                // to `sub_end`.
                else
                {
                    // are the saved totals still usable?
                    if (rep_dis != sub_rep_dis)
                        sub_rep_dis = rep_dis, sub_base = p, sub_end = p, sub_lit_pre[0] = 0;

                    // extend the sums to `p + sum_len`
                    if (p + sum_len > sub_end)
                    {
                        uint32_t acc = sub_lit_pre[sub_end - sub_base];
                        for (uint64_t x = sub_end; x < p + sum_len; ++x)
                        {
                            acc += prices.lit[uint8_t(s[x] - s[x - rep_dis])];
                            sub_lit_pre[x - sub_base + 1] = acc;
                        }
                        sub_end = p + sum_len;
                    }
                    sum = int64_t(sub_lit_pre[p + sum_len - sub_base]) - int64_t(sub_lit_pre[p - sub_base]);
                }

                return len > sum_len ? sum * int64_t(len) / int64_t(sum_len) : sum;
            }

            // Considers the match (`kind`, `len`, `dis`) at `p`, which would come after `run` pending literals, and does `best = opt(best, this cand)`.
            [[gnu::always_inline]] void
            consider(cand& best, uint64_t p, uint32_t kind, uint32_t len, uint32_t dis, uint32_t run, uint32_t rep_dis)
            {
                const price_table& prices = coder.prices;

                // the price for a command for `run` literals + a match of `len`
                // if no such command, we skip
                const uint32_t match_price = prices.token_price(kind, len, run);
                if (match_price >= price_table::cost_inf)
                    return;

                // new distance, so price offset bytes too
                const int64_t off_price = kind == tk_rep ? 0 : int64_t(prices.offset_price(kind, dis));

                // if we choose to not take a match here, then the next match will have `len + run` literals
                // RETURN
                const int64_t gain = litsum(p, len, rep_dis) + int64_t(prices.run_extra_price(run + len)) -
                                     int64_t(match_price) - off_price;

                // ties go to the longer match
                if (gain > 0 and (gain > best.gain or (gain == best.gain and len > best.len)))
                    best = {len, dis, kind, gain};
            }

            // Finds the best match starting at `p`, given `run` pending literals behind it.
            // May return `tk_lit` if it's just better to have no match, and only literals.
            // CONDITION: Calls to `best_at` must have non-decreasing `p`!!!!
            cand best_at(uint64_t p, uint64_t be, uint32_t rep_dis, uint32_t run)
            {
                cand best;

                // a match can't cross the block's end
                const uint32_t max_len = uint32_t(be - p);

                // insert every position that can be a match source for `p` into the tables
                insert_upto(p);

                // The first `vector_width` bytes at `p`. Load once and use for comparisons.
                // safe to load because of suffix
                const uint8_t* const at = s + p;
                const vec head = isa_lib::loadvec(at);

                // (1) Just use the repeat distance
                const uint32_t rep_mlen = mlen<isa_lib>(at, at - rep_dis, head, max_len);
                if (rep_mlen >= 1)
                    consider(best, p, tk_rep, rep_mlen, rep_dis, run, rep_dis);

                // a new distance needs a match of at least this length
                if (max_len < min_new_tok_match_len)
                    return best;

                // 8 bytes at p, and hash of 4 and 8-byte prefix
                const uint64_t w = loadu8(at);
                const uint32_t h4 = hash4(w, h4_bits), h8 = hash8(w, h8_bits);

                // A distance `d` is legal iff `min_dis <= d <= min(window, p)`.
                // We test this as `d - min_d <= max_off`, because a `d` below `min_d` will wrap around to a huge value.
                const uint32_t min_d = uint32_t(min_dis);
                const uint32_t max_off = uint32_t(std::min<uint64_t>(enc_window, p)) - min_d;

                // (2) Use the h3 table. Indexed on the 3-byte hash, holds the low 16 bits of a position.
                const uint32_t near_dis = (uint32_t(p) - h3_tab.t[hash3(w, h3_bits)]) & 0xFFFF;
                // For short matches, we tolerate at most one offset byte!
                constexpr uint32_t near_max = (1 << 8);
                if (near_dis - min_d < near_max and near_dis != rep_dis)
                {
                    const uint32_t len = mlen<isa_lib>(at, at - near_dis, head, max_len);
                    if (len >= min_new_tok_match_len)
                        consider(best, p, kind_of(near_dis), len, near_dis, run, rep_dis);
                }

                // (3) Use the h4 table.
                // Indexed on the upper <= 20 bits of the 4-byte hash (depending on input size).
                // We have table[index] = [tag = low 8 bits of 4 byte hash][low 24 bits of position].
                const uint32_t slot4 = h4_tab.t[h4 >> 8];
                const uint32_t dis4 = (uint32_t(p) - slot4) & pmask;
                if ((slot4 >> 24) == (h4 & 255) and dis4 - min_d <= max_off and dis4 != rep_dis)
                {
                    const uint32_t len = mlen<isa_lib>(at, at - dis4, head, max_len);
                    if (len >= min_len(dis4))
                        consider(best, p, kind_of(dis4), len, dis4, run, rep_dis);
                }

                // (4) Use the h8 table.
                // Indexed on the upper <= 19 bits of the 8-byte hash (depending on input size).
                // We have table[index] = 8 candidates with [tag = low 8 bits of 8 byte hash][low 24 bits of position].
                const uint32_t* const row = h8_tab.t + uint64_t(h8 >> 8) * row8;

                // We find the longest possible match len in this row
                uint32_t row_mlen = 0, row_dis = 0;

                // bit i set if the i-th slot in the row matches our tag
                // we only look at slots corresponding to set bits to avoid wasting time on bad memory accesses
                uint32_t hits = isa_lib::eqmask8(row, h8 & 255, 24);
                while (hits)
                {
                    const uint32_t dis = (uint32_t(p) - row[__builtin_ctz(hits)]) & pmask;
                    if (dis - min_d <= max_off and dis != rep_dis)
                    {
                        const uint32_t len = mlen<isa_lib>(at, at - dis, head, max_len);
                        if (len >= min_len(dis) and len > row_mlen)
                            row_mlen = len, row_dis = dis;
                    }
                    hits &= (hits - 1);
                }
                if (row_mlen)
                    consider(best, p, kind_of(row_dis), row_mlen, row_dis, run, rep_dis);

                return best;
            }

            // Parses block `[bs, be)`, and finds an efficient sequence of LZ instructions (lit, match, dis or repdis) that cover this block entirely (these aren't actual codebook commands just yet, we convert to those later).
            // Note that we DO NOT update anything in the block coder except its stored list of tokens.
            void parse(uint64_t bs, uint64_t be)
            {
                std::vector<token>& tokens = coder.tokens;
                tokens.clear();

                // Don't update the coder's rep_dis here!!!
                uint32_t rep_dis = coder.rep_dis;
                uint64_t anchor = bs, p = bs;

                // one token at a time
                while (p < be)
                {
                    // best candidate instruction starting at p
                    cand cur = best_at(p, be, rep_dis, uint32_t(p - anchor));

                    // No match found, only lits. anchor stays here as this byte hasn't been handled yet.
                    if (cur.kind == tk_lit)
                    {
                        ++p;
                        continue;
                    }

                    // keep looking one position ahead while you keep gaining
                    uint64_t q = p;
                    while (q + 1 < be)
                    {
                        const cand c = best_at(q + 1, be, rep_dis, uint32_t(q + 1 - anchor));
                        // no match or not enough gain
                        if (c.kind == tk_lit or c.gain <= cur.gain + look_bias)
                            break;
                        cur = c, ++q;
                    }

                    // the chosen match may start earlier, inside the pending literals, so back extend while:
                    // - you don't go into already handled bytes
                    // - the match's source doesn't go before the start of the input
                    // - match continues
                    // note that the distance to the match remains the same as both pointers move
                    while (q > anchor and q > cur.dis and s[q - 1] == s[q - 1 - cur.dis])
                        --q, ++cur.len;

                    // new lz instruction!
                    tokens.push_back({uint32_t(q - anchor), cur.len, cur.dis, uint8_t(cur.kind)});
                    if (cur.kind != tk_rep)
                        rep_dis = cur.dis;

                    p = q + cur.len;
                    anchor = p;
                }
                tokens.push_back({uint32_t(be - anchor), 0, 0, uint8_t(tk_lit)});
            }

            // Encodes block `[bs, be)` at `[out, x)`, and returns `x`
            uint8_t* block(uint64_t bs, uint64_t be, uint8_t* out)
            {
                // Costs for symbols in literals, matches etc.
                // For the first block, we just use a prior
                // For others, we use the previous block's costs as a (hopefully good due to locality) proxy
                if (not coder.have_prices)
                    coder.prior_prices();
                else
                    coder.prices_from(*coder.prev);

                cur_bs = bs;

                // Reset sub_rep_dis as invalid in litsum now
                sub_rep_dis = 0;

                // If the last block was not coded sub, we assume this one wouldn't be either, and compute a prefix sum over literal prices
                if (not coder.prices.sub)
                {
                    uint32_t acc = 0;
                    lit_pre[0] = 0;
                    for (uint64_t x = bs; x < be; ++x)
                        acc += coder.prices.lit[s[x]], lit_pre[x - bs + 1] = acc;
                }

                parse(bs, be);

                return coder.finish(s + bs, uint32_t(be - bs), out);
            }
        };
    } // namespace entropy_fast_detail

    // Returns number of bytes written to `dst`, and 0 on failure.
    // `isa_lib` is ISA-dependent.
    template <class isa_lib>
    uint64_t
    entropy_fast_cimpl(const uint8_t* __restrict src, uint64_t src_size, uint8_t* __restrict dst, uint64_t dst_cap)
    {
        using namespace entropy;
        using namespace entropy_fast_detail;

        if (compressed_size_bound(src_size) > dst_cap)
            return 0;

        // 8 byte header
        storeu8(dst, src_size | (uint64_t(flags) << flags_shift));

        if (src_size <= small_lim)
        {
            if (src_size != 0)
                memcpy(dst + header_size, src, src_size);
            return header_size + src_size;
        }

        const uint64_t body_end = src_size - suffix_size;

        const auto enc = std::make_unique<encoder<isa_lib>>(
            src, src_size, uint32_t(std::min<uint64_t>(block_size, body_end - prefix_size)));

        // compress blocks in order
        uint8_t* out = dst + header_size;
        for (uint64_t bs = prefix_size; bs < body_end;)
        {
            const uint64_t be = std::min((bs / block_size + 1) * block_size, body_end);
            out = enc->block(bs, be, out);
            bs = be;
        }

        // handle tail
        memcpy(out, src, prefix_size);
        out += prefix_size;
        memcpy(out, src + src_size - suffix_size, suffix_size);
        out += suffix_size;
        return uint64_t(out - dst);
    }
} // namespace misa77
