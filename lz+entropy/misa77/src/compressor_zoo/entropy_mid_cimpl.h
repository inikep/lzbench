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

// Mid-encode level for the entropy format.

namespace misa77
{
    namespace entropy_mid_detail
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
            static constexpr uint32_t h3_max_bits = 16;  // 256 KiB
            static constexpr uint32_t h4_max_bits = 20;  // 4 MiB
            static constexpr uint32_t h8_max_bits = 20;  // 16 MiB with rows of `row8`
            static constexpr uint32_t h16_max_bits = 20; // 8 MiB with rows of `row16`

            // each table has 2^bits rows
            uint32_t h3_bits, h4_bits, h8_bits, h16_bits;

            // 3-byte hash table
            // hash of 3 bytes = [index: h3_bits]
            // we store h3_tab[index] = [position]
            table<uint32_t> h3_tab;

            // 4-byte hash table
            // hash of 4 bytes = [index: h4_bits][tag: 8 bits]
            // we store h4_tab[index] = [tag][low 24 bits of position]
            table<uint32_t> h4_tab;

            // slots per row of the h8 table
            static constexpr uint32_t row8 = 4;

            // 8-byte hash table
            // hash of 8 bytes = [index: h8_bits][tag: 8 bits]
            // we store h8_tab[index] = a row with row8 slots of [tag][low 24 bits of position]
            table<uint32_t> h8_tab;

            // slots per row of the h16 table
            static constexpr uint32_t row16 = 2;

            // 16-byte hash table
            // hash of 16 bytes = [index: h16_bits][tag: 8 bits]
            // we store h16_tab[index] = a row with row16 slots of [tag][low 24 bits of position]
            table<uint32_t> h16_tab;

            // a position gives one candidate per slot
            static constexpr uint32_t slot_cnt = 1 + 1 + row8 + row16;

            // `pf_at` runs this many positions ahead of the insert
            static constexpr uint32_t pf_dist = 96;

            // `pf_at` reads 16 bytes, which fit inside the input only at positions below this
            uint64_t pf_end;

            // first position not seen by `insert_upto`
            uint64_t next_ins = 0;

            // `n` = input size, `cap` = size of the largest block
            encoder(const uint8_t* src, uint64_t n, uint32_t cap) : coder(cap), s(src), pf_end(n - 15)
            {
                // small inputs get smaller tables
                h3_bits = table_bits(h3_max_bits, n);
                h4_bits = table_bits(h4_max_bits, n);
                h8_bits = table_bits(h8_max_bits, n);
                h16_bits = table_bits(h16_max_bits, n);
                h3_tab.init(uint64_t(1) << h3_bits);
                h4_tab.init(uint64_t(1) << h4_bits);
                h8_tab.init(uint64_t(row8) << h8_bits);
                h16_tab.init(uint64_t(row16) << h16_bits);

                // A position has at most one candidate per slot, and one for the match in force.
                // `table_pass` writes one more before it knows if it keeps it.
                cands.resize((slot_cnt + 1) * uint64_t(cap) + 1);
                cand_at.resize(cap + 1);
                back_len.resize(cap), back_dis.resize(cap);

                // Each of the six arrays starts at a different offset within a page (see `dp_mem`).
                const uint64_t each = uint64_t(cap) + 1 + dp_slack;
                dp_mem.resize(6 * (each + dp_stagger));
                for (uint32_t a = 0; a < 2; ++a)
                {
                    key[a] = dp_mem.data() + (3 * a + 0) * (each + dp_stagger);
                    rep[a] = dp_mem.data() + (3 * a + 1) * (each + dp_stagger);
                    step[a] = dp_mem.data() + (3 * a + 2) * (each + dp_stagger);
                }

                // `insert_upto` expects the prefetch to be `pf_dist` ahead
                for (uint64_t y = 0; y < pf_dist and y < pf_end; ++y)
                    pf_at(y);
            }

            // Prefetches the rows that position y will be inserted into.
            [[gnu::always_inline]] void pf_at(uint64_t y) const
            {
                const uint64_t w = loadu8(s + y), w2 = loadu8(s + y + 8);
                __builtin_prefetch(h3_tab.t + hash3(w, h3_bits));
                __builtin_prefetch(h4_tab.t + (hash4(w, h4_bits) >> 8));
                __builtin_prefetch(h8_tab.t + uint64_t(hash8(w, h8_bits) >> 8) * row8);
                __builtin_prefetch(h16_tab.t + uint64_t(hash16(w, w2, h16_bits) >> 8) * row16);
            }

            // Inserts every position that isn't in the tables yet (`[next_ins, p - min_dis]`).
            [[gnu::always_inline]] void insert_upto(uint64_t p)
            {
                if (next_ins + min_dis > p)
                    return;

                // insert `[next_ins, end)`
                // the 16 bytes read at `q` stay inside the input because of the suffix
                const uint64_t end = p - min_dis + 1;
                for (uint64_t q = next_ins; q < end; ++q)
                {
                    // keep the prefetch `pf_dist` positions ahead of the insert
                    if (q + pf_dist < pf_end) [[likely]]
                        pf_at(q + pf_dist);

                    const uint64_t w = loadu8(s + q), w2 = loadu8(s + q + 8);
                    const uint32_t h4 = hash4(w, h4_bits), h8 = hash8(w, h8_bits);
                    const uint32_t h16 = hash16(w, w2, h16_bits);

                    // h3 table (whole position, no tag)
                    h3_tab.t[hash3(w, h3_bits)] = uint32_t(q);

                    // h4 table
                    h4_tab.t[h4 >> 8] = slot(h4, q);

                    // h8 table
                    push<row8>(h8_tab.t + uint64_t(h8 >> 8) * row8, slot(h8, q));

                    // h16 table
                    push<row16>(h16_tab.t + uint64_t(h16 >> 8) * row16, slot(h16, q));
                }
                next_ins = end;
            }

            // Length of the match at `p` with distance `dis`, at most `max_len`.
            // Returns 0 if the slot is bad (`ok` is false or `dis` is not usable), or if the match
            // is shorter than `floor_len`.
            // `head` = the first `vector_width` bytes at `p`, already loaded.
            [[gnu::always_inline]] uint32_t
            slot_len(uint64_t p, uint32_t dis, bool ok, const vec& head, uint32_t max_len, uint32_t floor_len) const
            {
                // the source must be inside the window, and inside the input
                ok &= (dis - min_dis <= enc_window - min_dis) & (dis <= p);

                // We don't branch on `ok`, because a tag check is close to a coin flip.
                // A bad slot is compared against `p` itself with a maximum of 0.
                // That compare is wasted, but it only reads bytes that are already in cache.
                const uint8_t* const at = s + p;
                const uint8_t* const cand = ok ? at - dis : at;
                const uint32_t len = mlen<isa_lib>(at, cand, head, ok ? max_len : 0);

                return len >= floor_len ? len : 0;
            }

            // Finds the match that each slot offers at `p`, at most `max_len` long.
            // Slot order is h3, h4, the `row8` slots of h8, the `row16` slots of h16.
            // `len[i]` = 0 if slot `i` offers nothing. `dis[i]` is set either way.
            // Must be called for non-decreasing `p`, as we update the hash-tables from it!!!
            void query(uint64_t p, uint32_t max_len, uint32_t* len, uint32_t* dis)
            {
                insert_upto(p);

                // the 16 bytes read here stay inside the input because of the suffix
                const uint64_t w = loadu8(s + p), w2 = loadu8(s + p + 8);
                const vec head = isa_lib::loadvec(s + p);

                // h3 slot (whole position, no tag)
                {
                    const uint32_t d = uint32_t(p) - h3_tab.t[hash3(w, h3_bits)];
                    const uint32_t l = slot_len(p, d, true, head, max_len, 3);

                    // a far distance needs more than 3 bytes
                    len[0] = (l == 3 and min_len(d) > 3) ? 0 : l, dis[0] = d;
                }

                // slot `i` holds `v`, found under the tagged hash `h`
                auto tagged = [&](uint32_t i, uint32_t v, uint32_t h)
                {
                    const uint32_t d = (uint32_t(p) - v) & pmask;
                    len[i] = slot_len(p, d, (v >> 24) == (h & 255), head, max_len, 4), dis[i] = d;
                };

                const uint32_t h4 = hash4(w, h4_bits), h8 = hash8(w, h8_bits);
                const uint32_t h16 = hash16(w, w2, h16_bits);

                tagged(1, h4_tab.t[h4 >> 8], h4);
                for (uint32_t x = 0; x < row8; ++x)
                    tagged(2 + x, h8_tab.t[uint64_t(h8 >> 8) * row8 + x], h8);
                for (uint32_t x = 0; x < row16; ++x)
                    tagged(2 + row8 + x, h16_tab.t[uint64_t(h16 >> 8) * row16 + x], h16);
            }

            // A match that the parse may take at some position (found by `table_pass`).
            struct cand
            {
                // [first_len: 8 bits][dis: 24 bits]
                // The parse tries every length in `[first_len, len]`.
                // If first_len is `whole_only`, it tries `len` and nothing shorter.
                uint32_t first_dis;
                uint32_t len;
            };

            // The parse tries every length of a candidate only up to this length.
            // Beyond it, it tries the candidate's whole length.
            static constexpr uint32_t all_lens = 32;
            static constexpr uint32_t whole_only = all_lens + 1;
            static_assert(enc_window < (uint32_t(1) << 24));

            // The candidates of block position `i` are `cands[cand_at[i], cand_at[i + 1])`.
            std::vector<cand> cands;
            std::vector<uint32_t> cand_at;

            // A match this long becomes the "match in force".
            // Positions inside the match in force are not queried, except for the first
            // `skip_head` after its start and the last `skip_tail`.
            static constexpr uint32_t skip_min_len = 8, skip_head = 2, skip_tail = 1;
            static_assert(skip_tail <= skip_min_len);

            // a candidate is extended backwards by at most this many bytes
            static constexpr uint32_t back_max = 8;
            // we find the extension with one 8-byte load
            static_assert(back_max <= 8);

            // One more candidate for block position `i`, with length `back_len[i]` (0 if there
            // is none) and distance `back_dis[i]`.
            // It's the longest one that reaches `i` when a candidate of a later position is
            // extended backwards.
            std::vector<uint32_t> back_len, back_dis;

            // a match this long is "very long", and the parse takes it without looking further
            static constexpr uint32_t nice_len = 256;

            // block positions that have a very long candidate, in order, with UINT32_MAX after
            // the last
            std::vector<uint32_t> nice_at;

            // Finds the candidates of every position of block `[bs, be)`, for the parse to price.
            // Fills `cands`, `cand_at`, `back_len`, `back_dis` and `nice_at`.
            void table_pass(uint64_t bs, uint64_t be)
            {
                const uint32_t block_len = uint32_t(be - bs);
                cand* const out = cands.data();
                uint32_t cnt = 0;
                nice_at.clear();

                // the match "in force" (a long match) starts at `force_pos`
                // the motivation is that for [some long string S]....[some long string S], we don't want to repeatedly do hashtab lookups + lcp for match-finding with every suffix of the later S
                uint32_t force_pos = 0, force_len = 0, force_dis = 0;
                // positions in `[skip_lo, skip_hi)` are not queried
                uint32_t skip_lo = 0, skip_hi = 0;

                uint32_t len[slot_cnt], dis[slot_cnt];
                for (uint32_t i = 0; i < block_len; ++i)
                {
                    const uint64_t p = bs + i;
                    cand_at[i] = cnt;
                    back_len[i] = 0;

                    // Whenever we add a candidate, we write it first and then keep it only if
                    // it's good. This saves a branch.

                    // A skipped position gets what is left of the match in force.
                    if (i >= skip_lo and i < skip_hi)
                    {
                        const uint32_t rest = force_len - (i - force_pos);
                        out[cnt] = {force_dis | whole_only << 24, rest};
                        cnt += rest >= min_len(force_dis);
                        continue;
                    }

                    query(p, uint32_t(be - p), len, dis);

                    // the longest match here (the nearest one on ties)
                    uint32_t best_len = 0, best_dis = 0;
                    // does some slot have the distance of the match in force?
                    bool has_force_dis = false;

                    const uint8_t* const at = s + p;
                    for (uint32_t j = 0; j < slot_cnt; ++j)
                    {
                        const uint32_t l = len[j], d = dis[j], first_len = min_len(d);
                        const bool ok = l >= first_len;
                        out[cnt] = {d | first_len << 24, l};
                        cnt += ok;

                        const bool better = l > best_len or (l == best_len and d < best_dis);
                        best_dis = better ? d : best_dis, best_len = better ? l : best_len;
                        has_force_dis |= l != 0 and d == force_dis;

                        // Back extension.
                        // If the bytes before `p` and before its source are equal too, then the
                        // positions before `p` have a longer match at this distance.
                        uint32_t back = 0;
                        if (ok and p >= uint64_t(d) + 8)
                        {
                            // the bytes right before `p` are the high bytes of this load
                            const uint64_t x = loadu8(at - 8) ^ loadu8(at - 8 - d);
                            back = x ? uint32_t(__builtin_clzll(x)) >> 3 : 8;
                            // we don't extend past the start of the block
                            back = std::min({back, i, back_max});
                        }
                        for (uint32_t k = 1; k <= back; ++k)
                            if (back_len[i - k] < l + k)
                                back_len[i - k] = l + k, back_dis[i - k] = d;
                    }

                    // A queried position inside the match in force also gets what is left of it,
                    // unless a slot found that distance already.
                    if (i > force_pos and i < force_pos + force_len)
                    {
                        const uint32_t rest = force_len - (i - force_pos);
                        out[cnt] = {force_dis | whole_only << 24, rest};
                        cnt += rest >= min_len(force_dis) and not has_force_dis;
                    }

                    // A long match that ends later than the match in force replaces it.
                    if (best_len >= skip_min_len and i + best_len > force_pos + force_len)
                    {
                        force_pos = i, force_len = best_len, force_dis = best_dis;
                        skip_lo = i + 1 + skip_head;
                        skip_hi = i + best_len - skip_tail;
                    }

                    if (best_len >= nice_len) [[unlikely]]
                        nice_at.push_back(i);
                }
                cand_at[block_len] = cnt;
                nice_at.push_back(UINT32_MAX);
            }

            // The parse is a shortest path DP over the positions of a block.
            //
            // An arrival is one way of reaching a block position. It has
            // - a key, which is the price of everything coded before the position
            // - the repeat distance at that point
            // - the last step taken
            //
            // Every position keeps two arrivals.
            // Arrival 0 is the cheapest one.
            // Arrival 1 is the cheapest one with a repeat distance different from arrival 0's.
            // We keep arrival 1 because a costlier arrival can still win later, if a match at its
            // repeat distance follows.
            //
            // `key[a][q]`, `rep[a][q]` and `step[a][q]` describe arrival `a` at block position `q`.
            uint32_t* key[2];
            uint32_t* rep[2];
            uint32_t* step[2];

            // the key of an arrival that doesn't exist
            static constexpr uint32_t unreached = 0x3FFFFFFF;

            // A step is [kind: 8 bits][from: 1 bit][len: 23 bits].
            // - kind is the token kind of a match, or `tk_lit` for one literal
            // - from says which arrival of the position before the step it continues
            // - len is the match length. For a literal, it's the length of the literal run so far.
            static constexpr uint32_t step_kind_shift = 24, step_from_shift = 23;
            static constexpr uint32_t step_len_mask = (uint32_t(1) << step_from_shift) - 1;
            static_assert(block_size <= step_len_mask);

            // number of lengths that `relax` handles at once
            static constexpr uint32_t lanes = 8;

            // The parse reads and writes up to this many entries past the end of the block.
            static constexpr uint32_t dp_slack = 48;
            static_assert(all_lens + lanes <= dp_slack);

            // The six arrays live in this one allocation.
            // The parse touches all six at the same index. We start each one `dp_stagger`
            // entries further into a page than the one before, so that these accesses don't
            // share their low 12 address bits.
            static constexpr uint32_t dp_stagger = 168;
            std::vector<uint32_t> dp_mem;

            // Offers a new arrival to block position `q`.
            [[gnu::always_inline]] void arrive(uint32_t q, uint32_t new_key, uint32_t new_rep, uint32_t new_step)
            {
                const uint32_t key0 = key[0][q], rep0 = rep[0][q], step0 = step[0][q];
                if (new_key < key0)
                {
                    // the old arrival 0 becomes arrival 1, unless it has the new repeat distance
                    if (rep0 != new_rep)
                        key[1][q] = key0, rep[1][q] = rep0, step[1][q] = step0;
                    key[0][q] = new_key, rep[0][q] = new_rep, step[0][q] = new_step;
                }
                else if (new_rep != rep0 and new_key < key[1][q])
                    key[1][q] = new_key, rep[1][q] = new_rep, step[1][q] = new_step;
            }

            // Does `arrive` for every length in `[first_len, last_len]` of one match at block
            // position `i`. The arrival for length `len`
            // - has key `base + price_row[len]`
            // - has repeat distance `dis`
            // - has step `step_base | len`
            //
            // If `with_second` is false, only arrival 0 is updated. A beaten arrival 0 is dropped
            // and not moved to arrival 1, and a match that loses to arrival 0 is not tried as
            // arrival 1. This is faster and loses a little ratio.
            //
            // CONDITION: `last_len <= all_lens`, and `price_row` has `all_lens + lanes` entries.
            // CONDITION: every key and every `base + price_row[len]` is below 2^31.
            template <bool with_second>
            [[gnu::always_inline]] void relax(uint32_t i,
                                              uint32_t base,
                                              const uint32_t* price_row,
                                              uint32_t dis,
                                              uint32_t step_base,
                                              uint32_t first_len,
                                              uint32_t last_len)
            {
                uint32_t new_key[lanes], new_rep[lanes], new_step[lanes];
                for (uint32_t j = 0; j < lanes; ++j)
                    new_rep[j] = dis;

                // We do `lanes` lengths at a time.
                // Lane `j` is length `len + j`, which arrives at `q + j`.
                for (uint32_t len = first_len; len <= last_len; len += lanes)
                {
                    const uint32_t q = i + len;
                    for (uint32_t j = 0; j < lanes; ++j)
                        new_key[j] = base + price_row[len + j], new_step[j] = step_base | (len + j);

                    // lanes of the lengths that are <= last_len
                    const uint32_t all = (uint32_t(1) << lanes) - 1;
                    const uint32_t valid = last_len - len >= lanes - 1 ? all : (2u << (last_len - len)) - 1;

                    // lanes that beat arrival 0
                    const uint32_t wins = isa_lib::ltmask8(new_key, key[0] + q) & valid;

                    if constexpr (with_second)
                    {
                        // lanes where arrival 0 has another repeat distance
                        const uint32_t other = ~isa_lib::eqmask8(rep[0] + q, dis, 0);

                        // the beaten arrival 0 becomes arrival 1
                        const uint32_t down = wins & other;
                        isa_lib::blend8(key[1] + q, key[0] + q, down);
                        isa_lib::blend8(rep[1] + q, rep[0] + q, down);
                        isa_lib::blend8(step[1] + q, step[0] + q, down);

                        // a match that lost to arrival 0 may still beat arrival 1
                        const uint32_t second = ~wins & valid & other & isa_lib::ltmask8(new_key, key[1] + q);
                        isa_lib::blend8(key[1] + q, new_key, second);
                        isa_lib::blend8(rep[1] + q, new_rep, second);
                        isa_lib::blend8(step[1] + q, new_step, second);
                    }

                    isa_lib::blend8(key[0] + q, new_key, wins);
                    isa_lib::blend8(rep[0] + q, new_rep, wins);
                    isa_lib::blend8(step[0] + q, new_step, wins);
                }
            }

            // `len_price[c][run][len]` = `coder.prices.carry_price[c][len][run]`.
            // `relax` reads the prices of consecutive lengths, so we keep them next to each other.
            // `no_price` stands for "there is no way". It can't beat any key, not even `unreached`.
            static constexpr uint32_t no_price = unreached + 1;
            static_assert(all_lens + lanes <= len_tab + 1);
            uint32_t len_price[2][run_tab + 1][all_lens + lanes];

            // The parse stops looking at positions that a match this long covers.
            // Such a match is taken whole. This keeps very repetitive data fast.
            //
            // Tries that at block position `i`, for arrival 0 only.
            // `cost` = the arrival's key without the charge for its literal run of `run`.
            // `rep_len` = length of the match at the arrival's repeat distance `rep_dis`.
            // Returns the block position where the parse resumes, or 0 if nothing was taken.
            uint32_t long_match(uint32_t i, uint32_t cost, uint32_t run, uint32_t rep_dis, uint32_t rep_len)
            {
                const price_table& prices = coder.prices;

                // longest candidate
                uint32_t len = 0, dis = 0;
                for (uint32_t c = cand_at[i]; c < cand_at[i + 1]; ++c)
                    if (cands[c].len > len)
                        len = cands[c].len, dis = cands[c].first_dis & 0xFFFFFF;
                if (back_len[i] > len)
                    len = back_len[i], dis = back_dis[i];

                if (std::max(len, rep_len) < nice_len)
                    return 0;

                uint32_t resume = std::max(len, rep_len);
                if (rep_len >= nice_len)
                {
                    const uint32_t price = prices.token_price(tk_rep, rep_len, run);
                    if (price < price_table::cost_inf)
                        arrive(i + rep_len, cost + price, rep_dis, uint32_t(tk_rep) << step_kind_shift | rep_len);
                    resume = std::min(resume, rep_len);
                }
                if (len >= nice_len and dis != rep_dis)
                {
                    const uint32_t kind = kind_of(dis);
                    const uint32_t price = prices.token_price(kind, len, run);
                    if (price < price_table::cost_inf)
                        arrive(
                            i + len, cost + price + prices.offset_price(kind, dis), dis, kind << step_kind_shift | len);
                    resume = std::min(resume, len);
                }
                return i + resume;
            }

            // Finds the cheapest way to code block `[bs, be)` under `coder.prices`, from the
            // candidates of `table_pass`. Fills `key`, `rep` and `step` for `backward`.
            //
            // The key of an arrival that ends in a literal run also holds `run_extra` of that run.
            // The real price of a run is only known when a match ends it, as one command codes
            // both. `run_extra` stands in until then, so that arrivals compare fairly.
            void forward(uint64_t bs, uint64_t be)
            {
                const price_table& prices = coder.prices;
                const uint32_t block_len = uint32_t(be - bs);

                for (uint32_t c = 0; c < 2; ++c)
                    for (uint32_t run = 0; run <= run_tab; ++run)
                        for (uint32_t len = 0; len < all_lens + lanes; ++len)
                        {
                            const uint32_t price = prices.carry_price[c][len][run];
                            len_price[c][run][len] = price >= price_table::cost_inf ? no_price : price;
                        }

                // A run longer than `run_tab` starts with literal-only commands of `max_lit`.
                const uint32_t whole_cmd_price = prices.cmd[cmd_of.lit[max_lit]];

                std::fill_n(key[0], block_len + dp_slack, unreached);
                std::fill_n(key[1], block_len + dp_slack, unreached);
                key[0][0] = 0, rep[0][0] = coder.rep_dis, step[0][0] = uint32_t(tk_lit) << step_kind_shift;

                const uint32_t* nice = nice_at.data();
                uint32_t skip_until = 0;

                for (uint32_t i = 0; i < block_len; ++i)
                {
                    while (*nice < i)
                        ++nice;
                    if (key[0][i] == unreached or i < skip_until)
                        continue;

                    const uint8_t* const at = s + bs + i;
                    const uint32_t max_len = block_len - i;
                    const vec head = isa_lib::loadvec(at);

                    // the literal step of each arrival, offered after the matches
                    struct
                    {
                        uint32_t key, rep, step;
                    } lits[2];
                    uint32_t lit_cnt = 0;

                    for (uint32_t a = 0; a < 2; ++a)
                    {
                        if (key[a][i] == unreached)
                            break;
                        const uint32_t rep_dis = rep[a][i], last = step[a][i];
                        const uint32_t from = a << step_from_shift;

                        // the literal run that this arrival ends in
                        const uint32_t run = (last >> step_kind_shift) == tk_lit ? (last & step_len_mask) : 0;

                        // `len_price` knows runs up to `run_tab`.
                        // For a longer one, we set `whole_cmds` literal-only commands aside.
                        uint32_t run_rest = run, whole_cmds = 0;
                        if (run > run_tab) [[unlikely]]
                        {
                            whole_cmds = (run - (max_lit + 1)) / uint32_t(max_lit);
                            run_rest = run - uint32_t(max_lit) * whole_cmds;
                        }

                        // `cost` = the key without `run_extra` of the run
                        // `base + len_price[c][run_rest][len]` = `cost + token_price(kind, len, run)`
                        const uint32_t whole_price = whole_cmds * whole_cmd_price;
                        const uint32_t cost = key[a][i] - (prices.run_extra[run_rest] + whole_price);
                        const uint32_t base = cost + whole_price;

                        const uint32_t rep_len = mlen<isa_lib>(at, at - rep_dis, head, max_len);

                        if (a == 0 and (rep_len >= nice_len or *nice == i)) [[unlikely]]
                        {
                            const uint32_t resume = long_match(i, cost, run, rep_dis, rep_len);
                            if (resume)
                            {
                                skip_until = resume;
                                break;
                            }
                        }

                        // one more literal
                        {
                            const uint8_t x = prices.sub ? uint8_t(at[0] - at[-int64_t(rep_dis)]) : at[0];
                            lits[lit_cnt++] = {cost + prices.lit[x] + prices.run_extra_price(run + 1),
                                               rep_dis,
                                               uint32_t(tk_lit) << step_kind_shift | from | (run + 1)};
                        }

                        // The repeat match.
                        // Arrival 0 tries every length up to `all_lens`. Arrival 1 tries the longest of them.
                        const uint32_t rep_step = uint32_t(tk_rep) << step_kind_shift | from;
                        if (rep_len and a == 1)
                        {
                            const uint32_t len = std::min(rep_len, all_lens);
                            const uint32_t price = len_price[0][run_rest][len];
                            if (price < no_price)
                                arrive(i + len, base + price, rep_dis, rep_step | len);
                        }
                        else if (rep_len)
                            relax<true>(
                                i, base, len_price[0][run_rest], rep_dis, rep_step, 1, std::min(rep_len, all_lens));
                        if (rep_len > all_lens) [[unlikely]]
                        {
                            const uint32_t price = prices.token_price(tk_rep, rep_len, run);
                            if (price < price_table::cost_inf)
                                arrive(i + rep_len, cost + price, rep_dis, rep_step | rep_len);
                        }

                        // Arrival 1 doesn't try the candidates.
                        // It costs more than arrival 0 and would end with the same repeat distance.
                        if (a == 1)
                            break;

                        // tries lengths `[first_len, min(len, all_lens)]` of a match at `dis`, and `len` if it's longer
                        auto try_match = [&](uint32_t dis, uint32_t first_len, uint32_t len)
                                             __attribute__((always_inline))
                        {
                            // the repeat distance is done above
                            if (dis == rep_dis)
                                return;
                            const uint32_t kind = kind_of(dis);
                            const uint32_t off_price = prices.offset_price(kind, dis);
                            relax<false>(i,
                                         base + off_price,
                                         len_price[1][run_rest],
                                         dis,
                                         kind << step_kind_shift,
                                         first_len,
                                         std::min(len, all_lens));
                            if (len > all_lens) [[unlikely]]
                            {
                                const uint32_t price = prices.token_price(kind, len, run);
                                if (price < price_table::cost_inf)
                                    arrive(i + len, cost + price + off_price, dis, kind << step_kind_shift | len);
                            }
                        };
                        for (uint32_t c = cand_at[i]; c < cand_at[i + 1]; ++c)
                        {
                            const uint32_t first_len = cands[c].first_dis >> 24, len = cands[c].len;
                            try_match(cands[c].first_dis & 0xFFFFFF,
                                      first_len == whole_only ? std::min(len, whole_only) : first_len,
                                      len);
                        }
                        if (back_len[i])
                            try_match(back_dis[i], min_len(back_dis[i]), std::min(back_len[i], max_len));
                    }

                    // Literals go last. A repeat match of length 1 also lands on `i + 1`, and
                    // `relax<false>` would drop a literal that it beats. This way, a literal that
                    // loses to arrival 0 can still become arrival 1.
                    for (uint32_t x = 0; x < lit_cnt; ++x)
                        arrive(i + 1, lits[x].key, lits[x].rep, lits[x].step);
                }
            }

            // Walks the steps back from the end of the block, and fills `coder.tokens` with the
            // parse that the DP chose.
            void backward(uint32_t block_len)
            {
                std::vector<token>& tokens = coder.tokens;
                tokens.clear();

                // literals after the last match
                uint32_t trail = 0;
                bool seen_match = false;

                // we are at arrival `a` of position `i`
                uint32_t i = block_len, a = 0;
                while (i > 0)
                {
                    const uint32_t st = step[a][i], dis = rep[a][i];
                    const uint32_t kind = st >> step_kind_shift;
                    a = (st >> step_from_shift) & 1;

                    if (kind == tk_lit)
                    {
                        // a literal belongs to the match after it, which we have seen already
                        if (seen_match)
                            tokens.back().lits++;
                        else
                            ++trail;
                        i -= 1;
                    }
                    else
                    {
                        // after a match, the repeat distance is that match's distance
                        const uint32_t len = st & step_len_mask;
                        tokens.push_back({0, len, dis, uint8_t(kind)});
                        seen_match = true;
                        i -= len;
                    }
                }

                std::reverse(tokens.begin(), tokens.end());
                tokens.push_back({trail, 0, 0, uint8_t(tk_lit)});
            }

            // Encodes block `[bs, be)` at `[out, x)`, and returns `x`
            uint8_t* block(uint64_t bs, uint64_t be, uint8_t* out)
            {
                const uint32_t block_len = uint32_t(be - bs);
                table_pass(bs, be);

                if (not coder.have_prices)
                {
                    // The first block has no previous block to take prices from.
                    // We parse it under the prior, and take the prices from what that parse gives.
                    coder.prior_prices();
                    forward(bs, be);
                    backward(block_len);

                    // `emit` moves the repeat distance to the block's end, which we don't want yet
                    uint32_t end_rep_dis = coder.rep_dis;
                    coder.emit(s + bs, end_rep_dis);
                    coder.analyse();
                    coder.prices_from(*coder.cur);
                }
                else
                    coder.prices_from(*coder.prev);

                forward(bs, be);
                backward(block_len);
                return coder.finish(s + bs, block_len, out);
            }
        };
    } // namespace entropy_mid_detail

    // Returns number of bytes written to `dst`, and 0 on failure.
    // `isa_lib` is ISA-dependent.
    template <class isa_lib>
    uint64_t
    entropy_mid_cimpl(const uint8_t* __restrict src, uint64_t src_size, uint8_t* __restrict dst, uint64_t dst_cap)
    {
        using namespace entropy;
        using namespace entropy_mid_detail;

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
