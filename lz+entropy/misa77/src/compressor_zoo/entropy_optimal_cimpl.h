// misa77 - A codec optimized for decompression throughput
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Shreyas Ghildiyal <nonadhocproblems@gmail.com>

#pragma once

#include "codebook.h"
#include "entropy/huffman_encoder.h"
#include "format.h"
#include "util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

// The slowest and strongest encoder of the entropy format.
// For each block:
// - A binary tree match finder lists the matches of every position.
// - A stride proposer picks a DELTA stride for the cells that seem to want one.
// - A first parse keeps one path per position. Its prices come from the previous block's streams.
// - A second parse keeps three paths per position. Its prices come from the first parse's streams.
// - If any cell got a stride, the first parse is done on the block in both forms (plain and DELTA),
//   and the form that gives the smaller block goes on to the second parse.
//
// ISA dependence is limited to two vector ops in the parse (`eqmask8`, `addltmask8`).

namespace misa77
{
    namespace entropy_optimal_detail
    {
        using namespace entropy;

        struct match
        {
            uint32_t len, dis;
        };

        // Common prefix length of `a` and `b`, at most `max`.
        // Never reads `a[max]` or `b[max]` or beyond.
        inline uint32_t lcp(const uint8_t* a, const uint8_t* b, uint32_t max)
        {
            uint32_t i = 0;
            while (i + 8 <= max)
            {
                const uint64_t diff = loadu8(a + i) ^ loadu8(b + i);
                if (diff)
                    return i + (uint32_t(__builtin_ctzll(diff)) >> 3);
                i += 8;
            }
            while (i < max and a[i] == b[i])
                ++i;
            return i;
        }

        // The matches of every position of a block.
        // Those of the block's `i`'th position are `all[first[i], first[i + 1])`.
        // Their lengths increase strictly.
        struct match_lists
        {
            std::vector<uint32_t> first;
            std::vector<match> all;

            void clear()
            {
                first.clear(), all.clear();
            }
        };

        // Binary tree match finder.
        //
        // Positions that share a 4-byte hash form one binary tree. It is ordered by the text at
        // each position, and a newer position is always above an older one. To insert a position we
        // descend from the root, and every node on the way is a match candidate. The node is then
        // hung below the new position, on the side it sorts on. So one descent both finds the
        // matches of a position and inserts it.
        //
        // A descent is a chain of cache misses. To hide them, up to `max_live` positions descend
        // at once, and each step prefetches what its next step reads. Two positions of the same
        // tree never descend together (the later one waits), so the result is the same as
        // descending one position at a time.
        //
        // Matches of 2 and 3 bytes come from two direct tables instead.
        struct tree_finder
        {
            static constexpr uint32_t nil = 0xFFFFFFFF;

            // A node is compared with the position up to this length.
            // Only the longest match of a position is extended past it.
            static constexpr uint32_t cmp_max = 128;

            // most nodes one descent visits
            static constexpr uint32_t depth = 32;

            // The table of tree roots has `2^hash_bits` entries. That is at least twice the text's
            // length, within these limits.
            static constexpr uint32_t min_hash_bits = 14, max_hash_bits = 20;

            static constexpr uint32_t hash_mul = 0x9E3779B1;

            // A node closer than `min_dis` cannot be used as a match.
            // Nodes that match as well as it does may sit in its subtree on the far side, which the
            // descent never enters. We look at up to this many of them.
            static constexpr uint32_t side_walk = 8;

            // most descents in flight
            static constexpr uint32_t max_live = 8;

            // Matches are handed out in position order.
            // `ring` = most positions between the oldest one not
            // handed out and the newest one started.
            static constexpr uint32_t ring = 64;

            // The roots (and 3-byte heads) of the position this far ahead are prefetched.
            static constexpr uint32_t prefetch_ahead = 12;

            // The encoder only uses distances up to this.
            // The format allows `max_dis`. This window plus the positions in flight fills a tree
            // array of 2^23 nodes exactly.
            static constexpr uint32_t window = (uint32_t(1) << 23) - 2 - ring;
            static_assert(window <= max_dis);

            // Most matches one position can have (their lengths increase strictly,
            // from 2 to `cmp_max`).
            static constexpr uint32_t max_matches = cmp_max;

            // `replaced[p % replaced_ring]` = the node that position `p`
            // took the place of (`nil` if none).
            // A position takes a node's place when the two are equal over the whole compare range.
            // That node leaves the tree. When the position is closer than `min_dis` to a later one,
            // this is the only way back to a node that is far enough.
            // The ring must cover the positions in flight and `min_dis` more.
            static constexpr uint32_t replaced_ring = 256;
            static_assert(replaced_ring >= ring + min_dis);
            uint32_t replaced[replaced_ring];

            // the text, and its length
            const uint8_t* s = nullptr;
            uint32_t n = 0;

            // largest distance for this text (`window`, or `n` if that is smaller)
            uint32_t max_dis_here = 0;

            // `root[h]` = newest position with 4-byte hash `h`
            std::vector<uint32_t> root;
            uint32_t hash_bits = 0;

            // `child[2 * x]` = the node below `x` that sorts before it,
            // `child[2 * x + 1]` = after it.
            // When the text is longer than the window, positions wrap around (`x & wrap_mask`).
            std::vector<uint32_t> child;
            bool wrap = false;
            uint32_t wrap_mask = 0;

            // `head2[v]` = newest position (at least `min_dis` back) whose 2 bytes are `v`.
            // `head3[h]` = the same for a hash of 3 bytes.
            // `head2_next`, `head3_next` = the first position not in them yet.
            static constexpr uint32_t head3_bits = 18;
            std::vector<uint32_t> head2, head3;
            uint32_t head2_next = 0, head3_next = 0;

            // the first position that has not been inserted in a tree
            uint32_t next_insert = 0;

            // A match longer than `cmp_max` also covers the positions after it,
            // one byte shorter each time.
            // `carried_len` = length of that match at the last position handed out (0 if none), and
            // `carried_dis` = its distance.
            uint32_t carried_len = 0, carried_dis = 0;

            // One position on its way down a tree.
            struct descent
            {
                // the position
                uint32_t pos;

                // the node to look at next
                uint32_t node;

                // nodes it may still visit
                uint32_t steps_left;

                // number of matches found, and the length of the longest
                uint32_t match_cnt, best;

                // length up to which nodes are compared (`cmp_max`, less at the end of the text)
                uint32_t lim;

                // whether matches are wanted (if not, the position is only inserted)
                uint32_t report;

                // `len[0]` = common prefix with the last node that sorted after the position,
                // `len[1]` = with the last one that sorted before it.
                uint32_t len[2];

                // `hang[0]` = where the next node that sorts after the position goes,
                // `hang[1]` = before.
                uint32_t* hang[2];

                // where its matches go
                match* out;
            };
            descent live[max_live];

            // `live_hash[w]` = the tree that `live[w]` is in, `nil` when `live[w]` is free
            uint32_t live_hash[max_live];

            // Matches of the positions that are not handed out yet.
            // Position `p` has `found[p % ring]`, and its matches start at
            // `found_matches[(p % ring) * max_matches]`.
            struct result
            {
                uint32_t match_cnt;
                bool done;
            };
            result found[ring];
            std::vector<match> found_matches;

            [[gnu::always_inline]] uint32_t slot_of(uint32_t p) const
            {
                return wrap ? (p & wrap_mask) : p;
            }

            [[gnu::always_inline]] uint32_t hash4(uint32_t p) const
            {
                return (loadu4(s + p) * hash_mul) >> (32 - hash_bits);
            }

            // hash of the low 3 bytes of `v`
            [[gnu::always_inline]] static uint32_t hash3(uint32_t v)
            {
                return ((v & 0xFFFFFF) * hash_mul) >> (32 - head3_bits);
            }

            // `text[0, size)` is what the finder will see.
            void init(const uint8_t* text, uint32_t size)
            {
                s = text, n = size;
                max_dis_here = std::min(window, size);

                uint32_t lg = 0;
                while ((uint64_t(1) << lg) < size)
                    ++lg;
                hash_bits = std::clamp(lg + 1, min_hash_bits, max_hash_bits);
                root.assign(uint64_t(1) << hash_bits, nil);
                head2.assign(uint64_t(1) << 16, nil);
                head3.assign(uint64_t(1) << head3_bits, nil);

                // every position gets its own node if the whole text fits in the window
                wrap = max_dis_here + 1 < n;
                if (wrap)
                {
                    uint32_t nodes = 1;
                    while (nodes < max_dis_here + 2 + ring)
                        nodes <<= 1;
                    wrap_mask = nodes - 1;
                    child.resize(uint64_t(nodes) * 2);
                }
                else
                    child.resize(uint64_t(n) * 2 + 2);

                next_insert = 0, head2_next = 0, head3_next = 0;
                carried_len = 0;
                found_matches.resize(uint64_t(ring) * max_matches);
                for (uint32_t& h : live_hash)
                    h = nil;
            }

            // Prefetches what the step at `node` will read.
            // `len` = number of bytes the step skips before it compares.
            [[gnu::always_inline]] void prefetch_step(uint32_t node, uint32_t len) const
            {
                // No branch on the end of the tree. A `nil` node prefetches the start of the text.
                const uint32_t keep = 0u - uint32_t(node != nil);
                __builtin_prefetch(&child[uint64_t(slot_of(node & keep)) * 2]);
                __builtin_prefetch(s + ((node + len) & keep));
            }

            // Starts the descent of position `p`, whose tree is `h`.
            // Looks up its 2-byte and 3-byte matches if `report`.
            // Returns true if there is nothing to descend (too few bytes left for a hash).
            [[gnu::always_inline]] bool start(descent& d, uint32_t p, uint32_t h, bool report)
            {
                match* const out = &found_matches[uint64_t(p % ring) * max_matches];
                d.pos = p, d.report = report, d.match_cnt = 0, d.best = 2, d.out = out;
                replaced[p % replaced_ring] = nil;
                if (n - p < 4)
                    return true;

                const uint32_t lim = std::min(cmp_max, n - p);
                d.lim = lim;
                if (report)
                {
                    // The two head tables are only read here, so they are filled lazily.
                    for (; head2_next + min_dis <= p; ++head2_next)
                        head2[loadu2(s + head2_next)] = head2_next;
                    const uint32_t c2 = head2[loadu2(s + p)];
                    if (c2 != nil and p - c2 <= max_dis_here)
                    {
                        const uint32_t len = lcp(s + p, s + c2, lim);
                        out[d.match_cnt++] = {len, p - c2};
                        d.best = std::max(d.best, len);
                    }

                    for (; head3_next + min_dis <= p; ++head3_next)
                        head3[hash3(loadu4(s + head3_next))] = head3_next;
                    const uint32_t c3 = head3[hash3(loadu4(s + p))];
                    if (c3 != nil and p - c3 <= max_dis_here)
                    {
                        const uint32_t len = lcp(s + p, s + c3, lim);
                        if (len > d.best)
                            out[d.match_cnt++] = {len, p - c3}, d.best = len;
                    }
                }

                d.node = root[h];
                root[h] = p;
                d.hang[0] = &child[uint64_t(slot_of(p)) * 2 + 1];
                d.hang[1] = &child[uint64_t(slot_of(p)) * 2];
                d.len[0] = d.len[1] = 0;
                d.steps_left = depth;
                prefetch_step(d.node, 0);
                return false;
            }

            // Common prefix length of positions `p` and `node`, at most `lim`.
            // The first `known` bytes are known to be equal.
            [[gnu::always_inline]] uint32_t compare(uint32_t p, uint32_t node, uint32_t known, uint32_t lim) const
            {
                // most compares end in the first 8 bytes
                if (known + 8 <= lim)
                {
                    const uint64_t diff = loadu8(s + node + known) ^ loadu8(s + p + known);
                    if (diff)
                        return known + (uint32_t(__builtin_ctzll(diff)) >> 3);
                    return known + 8 + lcp(s + node + known + 8, s + p + known + 8, lim - known - 8);
                }
                return known + lcp(s + node + known, s + p + known, lim - known);
            }

            // `node` matches the position for `len` bytes, which is longer than its best so far.
            // `pair` = the node's two children. The first `known` bytes of everything below `node`
            // are known to match.
            [[gnu::always_inline]] void
            add_match(descent& d, uint32_t node, const uint32_t* pair, uint32_t len, uint32_t known)
            {
                const uint32_t p = d.pos, lim = d.lim;
                if (p - node >= min_dis)
                {
                    d.out[d.match_cnt++] = {len, p - node}, d.best = len;
                    return;
                }
                if (len == lim)
                    return;

                // Too close. We walk the far subtree along the edge
                // that is nearest to `node` in order.
                const bool before = s[node + len] < s[p + len];
                uint32_t y = pair[before ? 0 : 1];
                for (uint32_t steps = side_walk; y != nil and p - y <= max_dis_here and steps; --steps)
                {
                    const uint32_t l = known + lcp(s + y + known, s + p + known, lim - known);
                    if (l > d.best and p - y >= min_dis and l <= len)
                        d.out[d.match_cnt++] = {l, p - y}, d.best = l;
                    y = child[uint64_t(slot_of(y)) * 2 + (before ? 1 : 0)];
                }
            }

            // `node` equals the position over the whole compare range,
            // so the position takes its place.
            // `hang0`, `hang1` = the descent's `hang`.
            [[gnu::always_inline]] void
            replace(descent& d, uint32_t node, const uint32_t* pair, uint32_t* hang0, uint32_t* hang1)
            {
                const uint32_t p = d.pos, lim = d.lim;
                *hang1 = pair[0];
                *hang0 = pair[1];
                replaced[p % replaced_ring] = node;

                // If `node` is too close to be a match, an older equal one may be far enough.
                if (d.report and p - node < min_dis and lim > d.best)
                {
                    uint32_t older = node;
                    while (older != nil and p - older < min_dis)
                        older = replaced[older % replaced_ring];
                    if (older != nil and p - older <= max_dis_here)
                        d.out[d.match_cnt++] = {lim, p - older}, d.best = lim;
                }
            }

            // Visits one node. Returns true if the descent is over.
            // There is no branch on the side taken. With other descents in flight, the next node's
            // load can wait for the compare.
            [[gnu::always_inline]] bool step(descent& d)
            {
                const uint32_t p = d.pos, node = d.node, lim = d.lim;
                if (node == nil or p - node > max_dis_here or d.steps_left-- == 0)
                {
                    *d.hang[0] = *d.hang[1] = nil;
                    return true;
                }

                uint32_t* const pair = &child[uint64_t(slot_of(node)) * 2];
                const uint32_t known = std::min(d.len[0], d.len[1]);
                const uint32_t len = compare(p, node, known, lim);
                if (d.report and len > d.best)
                    add_match(d, node, pair, len, known);
                if (len == lim)
                {
                    replace(d, node, pair, d.hang[0], d.hang[1]);
                    return true;
                }

                // The node is hung on the side it sorts on, and we
                // go on below it on the other side.
                const uint32_t before = s[node + len] < s[p + len];
                *d.hang[before] = node;
                d.hang[before] = pair + before;
                d.len[before] = len;
                d.node = pair[before];
                prefetch_step(d.node, std::min(d.len[0], d.len[1]));
                return false;
            }

            // Runs a descent to its end.
            // Used when it is the only one in flight. Here we branch on the side taken, so that the
            // next node's load does not wait for the compare.
            [[gnu::always_inline]] void run_alone(descent& d)
            {
                const uint32_t p = d.pos, lim = d.lim;
                uint32_t node = d.node, len0 = d.len[0], len1 = d.len[1], steps_left = d.steps_left;
                uint32_t *hang0 = d.hang[0], *hang1 = d.hang[1];
                while (true)
                {
                    if (node == nil or p - node > max_dis_here or steps_left-- == 0)
                    {
                        *hang0 = *hang1 = nil;
                        return;
                    }

                    uint32_t* const pair = &child[uint64_t(slot_of(node)) * 2];
                    const uint32_t known = std::min(len0, len1);
                    const uint32_t len = compare(p, node, known, lim);
                    if (d.report and len > d.best)
                        add_match(d, node, pair, len, known);
                    if (len == lim)
                    {
                        replace(d, node, pair, hang0, hang1);
                        return;
                    }

                    if (s[node + len] < s[p + len])
                    {
                        *hang1 = node;
                        hang1 = pair + 1;
                        node = *hang1;
                        len1 = len;
                    }
                    else
                    {
                        *hang0 = node;
                        hang0 = pair;
                        node = *hang0;
                        len0 = len;
                    }
                }
            }

            // Fills `out` with the matches of `[bs, be)`.
            // Positions before `bs` that are not in the trees yet are inserted on the way.
            void find_block(uint32_t bs, uint32_t be, match_lists& out)
            {
                out.clear();
                out.first.reserve(be - bs + 1);

                // `started` = the first position whose descent has not started
                // `handed` = the first position whose matches are not in `out`
                uint32_t started = std::min(next_insert, bs), handed = started, live_cnt = 0;
                next_insert = be;

                // Positions up to `covered` get their only match from the carried one, so they are
                // only inserted.
                uint32_t covered = carried_len > cmp_max ? bs + (carried_len - cmp_max) - 1 : 0;

                while (handed < be)
                {
                    // Start descents in position order. One whose tree is in use waits.
                    while (live_cnt < max_live and started < be and started - handed < ring)
                    {
                        const uint32_t p = started;

                        // a value no tree has
                        uint32_t h = nil - 1;
                        if (n - p >= 4)
                        {
                            h = hash4(p);
                            bool in_use = false;
                            for (uint32_t w = 0; w < max_live; ++w)
                                in_use |= live_hash[w] == h;
                            if (in_use)
                                break;

                            if (p + prefetch_ahead + 4 <= n)
                            {
                                __builtin_prefetch(&root[hash4(p + prefetch_ahead)]);
                                __builtin_prefetch(&head3[hash3(loadu4(s + p + prefetch_ahead))]);
                            }
                        }

                        ++started;
                        result& r = found[p % ring];
                        r.done = false;
                        if (start(live[live_cnt], p, h, p >= bs and p > covered))
                            r.match_cnt = 0, r.done = true;
                        else
                            live_hash[live_cnt++] = h;
                    }

                    // A lone descent (its tree is contended, or the ring is full) runs to its end.
                    if (live_cnt == 1)
                    {
                        descent& d = live[0];
                        run_alone(d);
                        result& r = found[d.pos % ring];
                        r.match_cnt = d.match_cnt, r.done = true;
                        live_cnt = 0, live_hash[0] = nil;
                    }

                    // Step every descent in turn, until one ends.
                    // Only then can a new one start or matches be handed out.
                    for (bool ended = live_cnt == 0; not ended;)
                        for (uint32_t w = 0; w < live_cnt;)
                        {
                            descent& d = live[w];
                            if (not step(d))
                            {
                                ++w;
                                continue;
                            }
                            result& r = found[d.pos % ring];
                            r.match_cnt = d.match_cnt, r.done = true;
                            ended = true;

                            // the last live descent moves into the free place
                            --live_cnt;
                            live[w] = live[live_cnt];
                            live_hash[w] = live_hash[live_cnt], live_hash[live_cnt] = nil;
                        }

                    // hand out, in position order
                    for (; handed < started and found[handed % ring].done; ++handed)
                    {
                        const uint32_t p = handed;
                        if (p < bs)
                            continue;
                        out.first.push_back(uint32_t(out.all.size()));

                        if (carried_len > cmp_max)
                        {
                            --carried_len;
                            out.all.push_back({carried_len, carried_dis});
                            continue;
                        }
                        carried_len = 0;

                        const uint32_t cnt = found[p % ring].match_cnt;
                        if (cnt == 0)
                            continue;

                        // the longest match stopped at the compare limit, so it may go on
                        match* const m = &found_matches[uint64_t(p % ring) * max_matches];
                        match& longest = m[cnt - 1];
                        const uint32_t lim = std::min(cmp_max, n - p);
                        if (longest.len == lim)
                            longest.len += lcp(s + p + lim, s + p + lim - longest.dis, n - p - lim);

                        if (longest.len > cmp_max)
                        {
                            carried_len = longest.len, carried_dis = longest.dis;
                            covered = p + (carried_len - cmp_max);
                        }
                        out.all.insert(out.all.end(), m, m + cnt);
                    }
                }
                out.first.push_back(uint32_t(out.all.size()));
            }
        };

        // The kind that a token's distance has
        enum token_kind : uint32_t
        {
            tk_rep, // repeat distance (not stored)
            tk_mo1, // new distance, 1 offset byte
            tk_mo2, // new distance, 2 offset bytes
            tk_mo3, // new distance, 3 offset bytes
            tk_cnt,
        };
        // a token with no match
        inline constexpr uint32_t tk_lit = 255;

        // Commands that every split is built from.
        // `lit[j]` = the literal-only command for `j` literals (`j` in 1..max_lit)
        // `match[j]` = the match-only command for a match of `j` (`j` in 1..max_match_len)
        // `shortest_new` = whether there is an N command with no literals and the shortest match
        struct cmd_lookup
        {
            uint8_t lit[max_lit + 1] = {};
            uint8_t match[max_match_len + 1] = {};
            uint32_t found = 0;
            bool shortest_new = false;

            constexpr cmd_lookup()
            {
                for (uint32_t c = 0; c < codebook_size; ++c)
                {
                    const entry& e = codebook[c];
                    if (e.k == entropy::kind::N)
                        shortest_new |= e.lit == 0 and e.len == min_new_tok_match_len;
                    else if (e.len == 0)
                        lit[e.lit] = uint8_t(c), ++found;
                    else if (e.lit == 0)
                        match[e.len] = uint8_t(c), ++found;
                }
            }
        };
        inline constexpr cmd_lookup cmd_of{};
        // the codebook has every one of them (it has no duplicate entries)
        static_assert(cmd_of.found == max_lit + max_match_len);
        // So every token can be written: any literal run, then any match of 1 or more at the repeat
        // distance, or of `min_new_tok_match_len` or more at a new one.
        static_assert(cmd_of.shortest_new);

        // the class (0 = R, 1 = N) of a token kind
        constexpr uint32_t class_of(uint32_t kind)
        {
            return kind != tk_rep;
        }

        // the token kind of a new distance `dis` (1, 2 or 3 offset bytes)
        [[gnu::always_inline]] constexpr uint32_t kind_of(uint32_t dis)
        {
            return tk_mo1 + (dis > 255 + uint32_t(min_dis)) + (dis > 65535 + uint32_t(min_dis));
        }

        // The encoder only takes a new distance `dis` for a match of at least this length.
        // A distance with 3 offset bytes needs one more byte than the format asks for.
        [[gnu::always_inline]] constexpr uint32_t min_len(uint32_t dis)
        {
            return uint32_t(min_new_tok_match_len) + (dis > 65535 + uint32_t(min_dis));
        }

        // An LZ instruction. `lits` literals, then a match of `len` at distance `dist`.
        // The block's last token has `kind == tk_lit` and no match.
        struct token
        {
            uint32_t lits, len, dist;
            uint8_t kind;
        };

        // the split tables cover literal runs up to `run_tab` and match lengths up to `len_tab`
        inline constexpr uint32_t run_tab = 30, len_tab = 128;
        static_assert(run_tab >= 2 * max_lit and len_tab >= 2 * max_match_len);

        // modelled (ratio + decode) cost for LZ instructions, fitted to actual codebook commands
        struct price_table
        {
            // A price is `bits * unit` + a charge for modelled decode time.
            static constexpr uint32_t unit = 64;

            // a new distance beyond this is charged for a likely cache miss
            static constexpr uint32_t far_dis = uint32_t(1) << 18;

            // price of each command
            uint32_t cmd[codebook_size];

            // price of each literal byte (of each SUB literal byte if `sub`)
            uint32_t lit[256];
            bool sub = false;

            // price of each offset byte, by number of offset bytes and position (low byte first)
            uint32_t o1[256], o2[2][256], o3[3][256];

            // price of each value of the two offset-size flags
            // (f1: 0 = one offset byte, 1 = more; f2: 0 = two offset bytes, 1 = three)
            uint32_t f1[2], f2[2];

            // decode time charges (`merge` for any new distance, `far` for one beyond `far_dis`)
            uint32_t merge = 0, far = 0;

            // A token (`run` literals, then a match of `len`) is written as
            // [literal-only commands][one carrying command][match-only commands].
            // The literal-only commands take some prefix of the literals.
            // The carrying command takes the rest of the literals and some prefix of the match.
            // The match-only commands take the rest of the match.
            // The tables below hold the cheapest way to do each part, under `cmd`.

            // `lit_price[r]` = price of the cheapest literal-only commands that cover `r` literals.
            // `lit_first[r]` = the number of literals the first of them takes.
            uint32_t lit_price[run_tab + 1];
            uint8_t lit_first[run_tab + 1];

            // `match_price[m]` = price of the cheapest match-only
            // commands that cover `m` match bytes.
            // `match_first[m]` = the number of match bytes the first of them takes.
            uint32_t match_price[len_tab + 1];
            uint8_t match_first[len_tab + 1];

            // "no such split"
            static constexpr uint32_t no_split = 0x3FFFFFFF;

            // `carry_price[c][run][len]` = cheapest commands for a match of `len` of class `c`
            // after `run` literals (all three parts). It is `no_split` only for a match that is
            // shorter than its class allows.
            // `carry_cmd[c][run][len]` = the carrying command of that split (the lower command byte
            // on ties).
            // The parse reads 8 lengths of one run at a time, which is why `len` is the last index.
            uint32_t carry_price[2][run_tab + 1][len_tab + 1];
            uint8_t carry_cmd[2][run_tab + 1][len_tab + 1];

            // `token_cnt[kind][len]` = number of tokens of that kind and match length in the
            // streams the prices were made from (lengths above `len_tab` are counted at `len_tab`)
            uint32_t token_cnt[tk_cnt][len_tab + 1];

            // `run_extra[r]` = how much more the commands of a match cost when `r` literals precede
            // it than when none do, averaged over those tokens (weighted by `token_cnt`).
            uint32_t run_extra[run_tab + 1];

            // Fills the split tables from `cmd`.
            void build_splits()
            {
                // lit_price[r] = min over j of lit_price[r - j] + price(literal-only command of j)
                lit_price[0] = 0, lit_first[0] = 0;
                for (uint32_t r = 1; r <= run_tab; ++r)
                {
                    lit_price[r] = no_split;
                    for (uint32_t j = 1; j <= std::min(r, uint32_t(max_lit)); ++j)
                    {
                        const uint32_t price = lit_price[r - j] + cmd[cmd_of.lit[j]];
                        if (price < lit_price[r])
                            lit_price[r] = price, lit_first[r] = uint8_t(j);
                    }
                }

                // match_price[m] = min over j of match_price[m - j]
                // + price(match-only command of j)
                match_price[0] = 0, match_first[0] = 0;
                for (uint32_t m = 1; m <= len_tab; ++m)
                {
                    match_price[m] = no_split;
                    for (uint32_t j = 1; j <= std::min(m, uint32_t(max_match_len)); ++j)
                    {
                        const uint32_t price = match_price[m - j] + cmd[cmd_of.match[j]];
                        if (price < match_price[m])
                            match_price[m] = price, match_first[m] = uint8_t(j);
                    }
                }

                for (uint32_t cls = 0; cls < 2; ++cls)
                {
                    // `tail_price[a][len]` = cheapest (carrying command with `a` literals) +
                    // (match-only commands up to `len`). `tail_cmd[a][len]` = that carrying command
                    // (the lower command byte on ties, as `c` ascends).
                    uint32_t tail_price[max_lit + 1][len_tab + 1];
                    uint8_t tail_cmd[max_lit + 1][len_tab + 1];
                    for (auto& row : tail_price)
                        for (uint32_t& x : row)
                            x = no_split;

                    for (uint32_t c = 0; c < codebook_size; ++c)
                    {
                        const entry& e = codebook[c];
                        if (uint32_t(e.k) != cls or e.len == 0)
                            continue;
                        for (uint32_t len = e.len; len <= len_tab; ++len)
                        {
                            const uint32_t price = cmd[c] + match_price[len - e.len];
                            if (price < tail_price[e.lit][len])
                                tail_price[e.lit][len] = price, tail_cmd[e.lit][len] = uint8_t(c);
                        }
                    }

                    // carry_price[run][len] = min over `a` (literals the carrying command takes) of
                    // tail_price[a][len] + lit_price[run - a]
                    for (uint32_t run = 0; run <= run_tab; ++run)
                        for (uint32_t len = 0; len <= len_tab; ++len)
                        {
                            uint32_t best = no_split, best_cmd = 0;
                            for (uint32_t a = 0; a <= std::min(run, uint32_t(max_lit)); ++a)
                            {
                                if (tail_price[a][len] == no_split)
                                    continue;
                                const uint32_t price = tail_price[a][len] + lit_price[run - a];
                                // ties go to the lower command byte
                                const uint32_t c = tail_cmd[a][len];
                                if (price < best or (price == best and c < best_cmd))
                                    best = price, best_cmd = c;
                            }
                            carry_price[cls][run][len] = best;
                            carry_cmd[cls][run][len] = uint8_t(best_cmd);
                        }
                }
            }

            // Fills `run_extra` from the split tables and `token_cnt`.
            void build_run_extra()
            {
                // only tokens that can be written are counted
                uint64_t total = 0;
                for (uint32_t kind = 0; kind < tk_cnt; ++kind)
                    for (uint32_t len = 1; len <= len_tab; ++len)
                        if (carry_price[class_of(kind)][0][len] != no_split)
                            total += token_cnt[kind][len];

                for (uint32_t r = 0; r <= run_tab; ++r)
                {
                    int64_t extra = 0;
                    for (uint32_t kind = 0; kind < tk_cnt; ++kind)
                        for (uint32_t len = 1; len <= len_tab; ++len)
                        {
                            const auto& price = carry_price[class_of(kind)];
                            if (price[0][len] != no_split)
                                extra +=
                                    int64_t(token_cnt[kind][len]) * (int64_t(price[r][len]) - int64_t(price[0][len]));
                        }
                    run_extra[r] = total and extra > 0 ? uint32_t(uint64_t(extra) / total) : 0;
                }
            }

            // Price of the literal-only commands for `r` literals.
            uint32_t lit_cmds_price(uint32_t r) const
            {
                if (r <= run_tab)
                    return lit_price[r];

                // `q` max-literal commands bring us inside the table
                const uint32_t q = (r - (max_lit + 1)) / max_lit;
                return lit_price[r - max_lit * q] + q * cmd[cmd_of.lit[max_lit]];
            }

            // Price of the match-only commands for `m` match bytes.
            uint32_t match_cmds_price(uint32_t m) const
            {
                if (m <= len_tab)
                    return match_price[m];

                // `q` max-length commands bring us inside the table
                const uint32_t q = (m - (len_tab - max_match_len) - 1) / max_match_len;
                return match_price[m - max_match_len * q] + q * cmd[cmd_of.match[max_match_len]];
            }

            // Price of the commands for `run` literals, then a match of `len` of kind `kind`.
            // The offset is not included (see `offset_price`), nor are the literal bytes.
            // CONDITION: `len >= 1` for `tk_rep`, `len >= min_new_tok_match_len` for the others.
            [[gnu::always_inline]] uint32_t token_price(uint32_t kind, uint32_t len, uint32_t run) const
            {
                const uint32_t cls = class_of(kind);
                if (len <= len_tab and run <= run_tab)
                    return carry_price[cls][run][len];

                // The carrying command of the clipped token, then more literal-only commands before
                // it and more match-only commands after it.
                const uint32_t len_t = std::min(len, len_tab), run_t = std::min(run, run_tab);
                const uint32_t c = carry_cmd[cls][run_t][len_t];
                return cmd[c] + lit_cmds_price(run - codebook[c].lit) + match_cmds_price(len - codebook[c].len);
            }

            // `run_extra[r]`, for any `r`.
            uint32_t run_extra_price(uint32_t r) const
            {
                if (r <= run_tab)
                    return run_extra[r];

                // `q` max-literal commands bring us inside the table
                const uint32_t q = (r - (max_lit + 1)) / max_lit;
                return run_extra[r - max_lit * q] + q * cmd[cmd_of.lit[max_lit]];
            }

            // Price of a new distance `dis` of kind `kind` (not `tk_rep`).
            // Takes into account its offset bytes and flags, and the decode time charges.
            [[gnu::always_inline]] uint32_t offset_price(uint32_t kind, uint32_t dis) const
            {
                const uint32_t off = dis - uint32_t(min_dis);
                const uint32_t time = merge + (dis > far_dis ? far : 0);
                if (kind == tk_mo1)
                    return o1[off] + f1[0] + time;
                if (kind == tk_mo2)
                    return o2[0][off & 255] + o2[1][off >> 8] + f1[1] + f2[0] + time;
                return o3[0][off & 255] + o3[1][(off >> 8) & 255] + o3[2][off >> 16] + f1[1] + f2[1] + time;
            }
        };

        // A byte stream with a fixed capacity.
        struct byte_stream
        {
            std::vector<uint8_t> v;

            // number of bytes written
            uint32_t n = 0;

            [[gnu::always_inline]] void put(uint8_t x)
            {
                v[n++] = x;
            }
        };

        // A stream's histogram and Huffman code, and how the stream is written in a block.
        struct stream_code
        {
            // number of times each byte occurs
            uint32_t hist[256];

            // code length of each byte (0 if it doesn't occur)
            uint8_t len[256];

            // whether the stream is Huffman coded in the block (else it is written raw)
            bool huffman;

            // number of bytes the stream takes in the block
            uint32_t size;

            // `size` + its decode time charge, in bytes (`size` if raw)
            double cost;
        };

        // The streams that get a `stream_code`.
        // Just like `format.h`'s `stream`, but with the literals in both forms.
        enum code_id : uint32_t
        {
            c_cmd,
            c_lit,     // plain literals
            c_lit_sub, // SUB literals
            c_o1,
            c_o2l,
            c_o2h,
            c_o3l,
            c_o3m,
            c_o3h,
            c_f1,
            c_f2,
            c_cnt,
        };

        // The streams of one block (in their "LZ form", before they are possibly Huffman coded).
        struct streams
        {
            // one byte per command
            byte_stream cmd;

            // literal bytes
            // `lit[0]` plain, `lit[1]` SUB (both are always filled, `analyse` picks one)
            byte_stream lit[2];

            // offset bytes, by number of offset bytes (low byte first)
            byte_stream o1, o2[2], o3[3];

            // offset-size flags, one byte per flag here
            // f1: one per new distance, 0 = one offset byte, 1 = more
            // f2: one per distance with more, 0 = two offset bytes, 1 = three
            byte_stream f1, f2;

            // `f1` and `f2` with 8 flags packed in each byte (first flag in the low bit).
            // These are the flag streams that a block holds. `analyse` makes them.
            byte_stream f1_bits, f2_bits;

            // `token_cnt[kind][len]` = number of tokens of that kind and match length
            // (lengths above `len_tab` are counted at `len_tab`)
            uint32_t token_cnt[tk_cnt][len_tab + 1];

            // `analyse` fills these.
            stream_code code[c_cnt];

            // whether the block is written with SUB literals (`analyse` decides)
            bool sub;

            // `cap` = number of bytes in the largest block
            void init(uint32_t cap)
            {
                // a command covers at least one byte, and a new
                // distance at least `min_new_tok_match_len`
                const uint32_t dis_cap = cap / uint32_t(min_new_tok_match_len);
                for (byte_stream* b : {&cmd, &lit[0], &lit[1]})
                    b->v.resize(cap);
                for (byte_stream* b : {&o1, &o2[0], &o2[1], &o3[0], &o3[1], &o3[2], &f1, &f2})
                    b->v.resize(dis_cap);
                f1_bits.v.resize(dis_cap / 8 + 1), f2_bits.v.resize(dis_cap / 8 + 1);
                clear();
            }

            void clear()
            {
                for (byte_stream* b : {&cmd, &lit[0], &lit[1], &o1, &o2[0], &o2[1], &o3[0], &o3[1], &o3[2], &f1, &f2})
                    b->n = 0;
                f1_bits.n = f2_bits.n = 0;
                memset(token_cnt, 0, sizeof token_cnt);
            }

            // the stream that `code[id]` describes
            const byte_stream& coded_stream(uint32_t id) const
            {
                const byte_stream* const s[c_cnt] = {
                    &cmd, &lit[0], &lit[1], &o1, &o2[0], &o2[1], &o3[0], &o3[1], &o3[2], &f1_bits, &f2_bits};
                return *s[id];
            }
        };

        // `hist[a]` = number of times byte `a` occurs in `v[0, n)`
        inline void histogram(const uint8_t* v, uint32_t n, uint32_t* hist)
        {
            // four tables, so that a run of equal bytes does not wait on one counter
            uint32_t t[4][256] = {};
            uint32_t i = 0;
            for (; i + 4 <= n; i += 4)
                t[0][v[i]]++, t[1][v[i + 1]]++, t[2][v[i + 2]]++, t[3][v[i + 3]]++;
            for (; i < n; ++i)
                t[0][v[i]]++;
            for (uint32_t a = 0; a < 256; ++a)
                hist[a] = t[0][a] + t[1][a] + t[2][a] + t[3][a];
        }

        // Packs `flags` (one byte per flag) into `out`, 8 flags to a byte,
        // first flag in the low bit.
        inline void pack_flags(const byte_stream& flags, byte_stream& out)
        {
            out.n = (flags.n + 7) / 8;
            memset(out.v.data(), 0, out.n);
            for (uint32_t i = 0; i < flags.n; ++i)
                out.v[i >> 3] |= uint8_t(flags.v[i] << (i & 7));
        }

        // Proposes a DELTA stride for each cell of a block.
        //
        // A cell is tried plain and under each stride. A try is a cheap greedy parse of the cell,
        // priced in modelled bits (`estimate`). The block's earlier cells, in the form already
        // picked for them, are the parse's history.
        struct stride_proposer
        {
            static constexpr uint32_t nil = 0xFFFFFFFF;

            // the strides that are tried
            static constexpr uint32_t strides[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
            static constexpr uint32_t stride_cnt = sizeof(strides) / sizeof(strides[0]);
            static_assert(strides[stride_cnt - 1] <= max_stride);

            // A stride is taken only if its estimate is this fraction below the plain cell's.
            static constexpr double gain = 0.15;

            // most chain entries looked at per chain and position
            static constexpr uint32_t depth = 8;

            // modelled bits of a command, and of a new distance `d` on top of `log2(d)`
            static constexpr double cmd_bits = 6.0, dis_bits = 1.5;

            // modelled bits per literal are never below this
            static constexpr double min_lit_bits = 0.5;

            static constexpr uint32_t hash_mul = 2654435761;
            static constexpr uint32_t decided_bits = 16, tried_bits = 15;

            // The block. `text[0, p0)` = the decided cells, then the cell that is being tried.
            std::vector<uint8_t> text;

            // Hash chains over the decided cells.
            // `head[h]` = last position with 4-byte hash `h`, `prev[p]` = the one before `p`.
            std::vector<uint32_t> head, prev;

            // Hash chains over the cell that is being tried.
            // A head is `try_id << 32 | position`, and it only counts if its `try_id` is the
            // current try's. This saves clearing the table for every try.
            std::vector<uint64_t> try_head;
            std::vector<uint32_t> try_prev;
            uint64_t try_id = 0;

            // `log2_of[d]` = log2(d)
            std::vector<double> log2_of;

            // `count_bits[x]` = x * log2(x / count_bits_len).
            // Built for the cell length, as almost every histogram here is over one whole cell.
            std::vector<double> count_bits;
            uint32_t count_bits_len = 0;

            // the estimate's repeat distance after the decided cells
            uint32_t rep_dis = 0;

            // `cap` = number of bytes in the largest block
            void init(uint32_t cap)
            {
                text.resize(uint64_t(cap) + 8);
                head.resize(uint64_t(1) << decided_bits), prev.resize(cap);
                try_head.assign(uint64_t(1) << tried_bits, 0), try_prev.resize(cell_size);
                log2_of.resize(uint64_t(cap) + 1);
                for (uint32_t d = 1; d <= cap; ++d)
                    log2_of[d] = std::log2(double(d));
            }

            static uint32_t hash4(uint32_t v, uint32_t bits)
            {
                return (v * hash_mul) >> (32 - bits);
            }

            // order-0 entropy, in bits, of the `n` bytes that `hist` counts
            double entropy_bits(const uint32_t* hist, uint32_t n) const
            {
                if (n == 0)
                    return 0;
                double bits = 0;
                if (n == count_bits_len)
                {
                    for (uint32_t a = 0; a < 256; ++a)
                        if (hist[a])
                            bits -= count_bits[hist[a]];
                    return bits;
                }
                for (uint32_t a = 0; a < 256; ++a)
                    if (hist[a])
                        bits -= double(hist[a]) * std::log2(double(hist[a]) / double(n));
                return bits;
            }

            // Modelled bits of `text[p0, p1)`, with `text[0, p0)` as history.
            // Gives up once the bits reach `bound`, and then returns a value `>= bound`.
            // `end_rep` is set to the repeat distance after the cell, unless it gave up.
            double estimate(uint32_t p0, uint32_t p1, double bound, uint32_t& end_rep)
            {
                ++try_id;
                const uint8_t* const t = text.data();

                // a literal is priced at the order-0 entropy of the cell
                uint32_t cell_hist[256];
                histogram(t + p0, p1 - p0, cell_hist);
                const double lit_bits = std::max(min_lit_bits, entropy_bits(cell_hist, p1 - p0) / double(p1 - p0));

                // adds position `p` to the tried cell's chains
                auto insert = [&](uint32_t p)
                {
                    if (p + 4 > p1)
                        return;
                    const uint32_t h = hash4(loadu4(t + p), tried_bits);
                    try_prev[p - p0] = try_head[h] >> 32 == try_id ? uint32_t(try_head[h]) : nil;
                    try_head[h] = try_id << 32 | p;
                };

                // the literals are counted plain and SUB, and priced at the end as the cheaper form
                uint32_t lit_hist[256] = {}, sub_hist[256] = {};
                uint32_t lit_cnt = 0;

                double bits = 0;
                uint32_t rep = rep_dis, run = 0;
                for (uint32_t p = p0; p < p1;)
                {
                    // the match that saves the most bits (`gain`), if any saves some
                    uint32_t best_len = 0, best_dis = 0;
                    double best_gain = 0;
                    bool found = false, is_new = false;

                    if (rep <= p)
                    {
                        const uint32_t len = lcp(t + p, t + p - rep, p1 - p);
                        const double g = len * lit_bits - cmd_bits;
                        if (len and g > best_gain)
                            best_gain = g, best_len = len, found = true;
                    }

                    // a new distance `d` to candidate `q`
                    auto try_new = [&](uint32_t q, uint32_t v)
                    {
                        const uint32_t d = p - q;
                        if (d < min_dis or loadu4(t + q) != v)
                            return;
                        const uint32_t len = lcp(t + p, t + q, p1 - p);
                        const double g = len * lit_bits - cmd_bits - dis_bits - log2_of[d];
                        if (len >= min_new_tok_match_len and g > best_gain)
                            best_gain = g, best_len = len, best_dis = d, found = true, is_new = true;
                    };
                    if (p + 4 <= p1)
                    {
                        const uint32_t v = loadu4(t + p);
                        const uint64_t th = try_head[hash4(v, tried_bits)];
                        uint32_t steps = depth;
                        for (uint32_t q = th >> 32 == try_id ? uint32_t(th) : nil; q != nil and steps;
                             q = try_prev[q - p0], --steps)
                            try_new(q, v);
                        steps = depth;
                        for (uint32_t q = head[hash4(v, decided_bits)]; q != nil and steps; q = prev[q], --steps)
                            try_new(q, v);
                    }

                    if (not found)
                    {
                        ++lit_hist[t[p]];
                        ++sub_hist[uint8_t(t[p] - (rep <= p ? t[p - rep] : 0))];
                        ++lit_cnt, ++run;
                        insert(p);
                        ++p;
                        continue;
                    }

                    // the command, and one more per `max_lit` literals before it
                    bits += cmd_bits + (run > max_lit ? double((run - 1) / max_lit) * cmd_bits : 0);
                    if (bits >= bound)
                        return bits;
                    run = 0;
                    if (is_new)
                        bits += dis_bits + log2_of[best_dis], rep = best_dis;
                    for (uint32_t k = 0; k < best_len; ++k)
                        insert(p + k);
                    p += best_len;
                }
                if (run)
                    bits += cmd_bits * double((run + max_lit - 1) / max_lit);

                end_rep = rep;
                return bits + std::min(entropy_bits(lit_hist, lit_cnt), entropy_bits(sub_hist, lit_cnt));
            }

            // Sets `out[c]` to the stride picked for the `c`'th cell of block `src[bs, be)`,
            // 0 for none.
            // `bs` and `be` are positions in the input, which is
            // where the cells' borders come from.
            // Returns whether any cell got a stride.
            bool propose(const uint8_t* src, uint32_t bs, uint32_t be, std::vector<uint8_t>& out)
            {
                constexpr uint32_t cell = uint32_t(cell_size);
                const uint32_t first_cell = bs / cell, last_cell = (be - 1) / cell;
                out.assign(last_cell - first_cell + 1, 0);
                std::fill(head.begin(), head.end(), nil);
                rep_dis = uint32_t(min_dis);

                bool any = false;
                for (uint32_t c = first_cell; c <= last_cell; ++c)
                {
                    // the cell is `text[p0, p1)`
                    const uint32_t p0 = std::max(c * cell, bs) - bs, p1 = std::min((c + 1) * cell, be) - bs;
                    const uint32_t len = p1 - p0;
                    if (count_bits_len != len)
                    {
                        count_bits_len = len;
                        count_bits.resize(uint64_t(len) + 1);
                        count_bits[0] = 0;
                        for (uint32_t x = 1; x <= len; ++x)
                            count_bits[x] = double(x) * std::log2(double(x) / double(len));
                    }

                    // puts the cell in `text` under `stride` (0 = plain)
                    auto fill = [&](uint32_t stride)
                    {
                        const uint8_t* const from = src + bs;
                        for (uint32_t i = p0; i < p1; ++i)
                            text[i] = stride ? uint8_t(from[i] - from[int64_t(i) - stride]) : from[i];
                    };

                    // order-0 entropy of the cell as it is in `text`, in bits per byte
                    auto entropy = [&]
                    {
                        uint32_t hist[256];
                        histogram(text.data() + p0, len, hist);
                        return entropy_bits(hist, len) / double(len);
                    };

                    // Only the strides whose order-0 entropy is not
                    // above the plain cell's get an estimate.
                    fill(0);
                    const double plain_entropy = entropy();
                    uint32_t worth[stride_cnt], worth_cnt = 0;
                    for (uint32_t stride : strides)
                    {
                        fill(stride);
                        if (entropy() <= plain_entropy)
                            worth[worth_cnt++] = stride;
                    }

                    uint32_t best_stride = 0, best_rep = rep_dis;
                    if (worth_cnt)
                    {
                        fill(0);
                        uint32_t end_rep = 0;
                        const double plain_bits = estimate(p0, p1, 1e300, end_rep);
                        best_rep = end_rep;

                        // a stride has to beat `best_bits`
                        double best_bits = plain_bits * (1 - gain);
                        for (uint32_t k = 0; k < worth_cnt; ++k)
                        {
                            fill(worth[k]);
                            const double bits = estimate(p0, p1, best_bits, end_rep);
                            if (bits < best_bits)
                                best_bits = bits, best_stride = worth[k], best_rep = end_rep;
                        }
                    }

                    // the cell joins the history in the form picked
                    fill(best_stride);
                    for (uint32_t p = p0; p + 4 <= p1; ++p)
                    {
                        const uint32_t h = hash4(loadu4(text.data() + p), decided_bits);
                        prev[p] = head[h];
                        head[h] = p;
                    }
                    rep_dis = best_rep;
                    out[c - first_cell] = uint8_t(best_stride);
                    any |= best_stride != 0;
                }
                return any;
            }
        };

        template <class isa_lib> struct encoder
        {
            // Decode time is charged at `lambda` bytes per 1000 modelled cycles.
            static constexpr uint32_t lambda = 48;

            // modelled cycles to Huffman decode a stream: per byte, and once for its table
            static constexpr double cyc_huf = 1.15, huf_setup = 1800;

            // modelled cycles for other things
            // `cyc_cmd` is for one command.
            // `cyc_first` is extra, and only charged for the first block's guess.
            // `cyc_merge` is for a new distance.
            // `cyc_far` is for a distance beyond `far_dis`.
            static constexpr double cyc_cmd = 8.0, cyc_first = 1.3, cyc_merge = 0.5, cyc_far = 12.0;

            // bits for a byte that a stream didn't have
            static constexpr double unseen_bits = 12.0;

            // A coded block must save at least this fraction of its bytes,
            // else the block is stored.
            static constexpr double store_gain = 0.05;

            // A match this long is taken outright. The parse resumes at its end.
            static constexpr uint32_t nice_len = 256;

            // The parse tries every length of a match up to this,
            // and beyond it only the whole match.
            static constexpr uint32_t all_lens = 32;

            // The match finder's positions are 32-bit to save memory,
            // so a long input is done in spans.
            // A span is `span_size` bytes of blocks. Its finder starts `span_history` bytes before
            // them, and those bytes only fill its window.
            static constexpr uint64_t span_size = uint64_t(1) << 31;
            static constexpr uint64_t span_history = uint64_t(1) << 23;
            static_assert(span_size % block_size == 0 and span_history % block_size == 0);
            static_assert(span_history >= tree_finder::window);
            static_assert(span_history + span_size + block_size <= UINT32_MAX);

            // number of bytes in the largest block
            const uint32_t cap;

            // prices for the parse that runs next
            price_table prices;

            // The LZ instructions of the block. `parse` fills this.
            std::vector<token> tokens;

            // A block is tried in up to two forms. Form 0 is the plain block, form 1 is the block
            // with its proposed DELTA cells transformed.
            //
            // `kept[f]` = streams of the last block that was written in form `f`
            // `first_parse[f]` = streams of the current block's first parse in form `f`
            // `spare` = streams that nothing refers to
            // These are swapped by pointer.
            streams stream_store[5];
            streams* kept[2] = {&stream_store[0], &stream_store[1]};
            streams* first_parse[2] = {&stream_store[2], &stream_store[3]};
            streams* spare = &stream_store[4];

            // whether a block has been written at all, and whether one has been written in form 1
            bool have_kept = false, have_kept_delta = false, have_kept_plain = false;

            // the repeat distance at the current block's start
            uint32_t rep_dis = uint32_t(initial_dis);

            // finder over the plain input, and the plain matches of the current block
            tree_finder plain_finder;
            match_lists plain_matches;

            stride_proposer proposer;

            // The current block in DELTA form.
            // `strides[c]` = stride of the block's `c`'th cell, 0 if the cell is plain.
            std::vector<uint8_t> strides;

            // `next_delta[c]` = first position at or after the `c`'th cell's start that is in a
            // cell with a stride (the block's end if there is none). One extra entry for the
            // block's end.
            std::vector<uint32_t> next_delta;

            // The bytes the DELTA form's parse reads: the window before the block (plain), the
            // block in DELTA form, and a little after it.
            // `delta_text[0]` is input position `delta_text_begin`.
            std::vector<uint8_t> delta_text;
            uint32_t delta_text_begin = 0;

            // The DELTA form's own finder only sees the block and a few bytes around it.
            // `local_text` = `local_history` plain bytes, the block in DELTA form, and up to
            // `local_lookahead` plain bytes.
            static constexpr uint32_t local_history = 32, local_lookahead = 1024;
            std::vector<uint8_t> local_text;
            tree_finder local_finder;
            match_lists local_matches;

            // matches of the DELTA form
            match_lists delta_matches;

            explicit encoder(uint32_t block_cap) : cap(block_cap)
            {
                for (streams& st : stream_store)
                    st.init(cap);
                tokens.reserve(cap / 2 + 16);
                proposer.init(cap);

                lane_size = cap + 1 + lane_pad;
                lanes.resize(uint64_t(4 * max_arrivals) * lane_size);
                for (uint32_t j = 0; j < max_arrivals; ++j)
                {
                    key[j] = lanes.data() + uint64_t(j) * lane_size;
                    rep[j] = lanes.data() + uint64_t(max_arrivals + j) * lane_size;
                    cost[j] = lanes.data() + uint64_t(2 * max_arrivals + j) * lane_size;
                    link[j] = lanes.data() + uint64_t(3 * max_arrivals + j) * lane_size;
                }
            }

            // the price of `cycles` modelled decode cycles
            static uint32_t time_price(double cycles)
            {
                return uint32_t(cycles * (double(lambda) * 8.0 / 1000.0 * price_table::unit) + 0.5);
            }

            // Prices for the first block. There is nothing to learn from yet,
            // so this is a fixed guess.
            // It is built once per process.
            static const price_table& first_prices()
            {
                static const price_table table = []
                {
                    price_table pt;

                    // A command costs more bits the more literals and match bytes it has.
                    for (uint32_t c = 0; c < codebook_size; ++c)
                    {
                        const entry& e = codebook[c];
                        const double bits = (e.k == entropy::kind::R ? 3.5 : 4.5) +
                                            (e.lit ? 1.5 + 1.2 * std::log2(double(e.lit)) : 0.3) +
                                            (e.len ? 0.8 + 1.3 * std::log2(double(e.len)) : 0.0);
                        pt.cmd[c] =
                            uint32_t(std::min(bits, 13.0) * price_table::unit) + time_price(cyc_cmd + cyc_first);
                    }

                    // every other byte costs 8 bits, and a flag costs 1 bit
                    for (uint32_t a = 0; a < 256; ++a)
                    {
                        pt.lit[a] = 8 * price_table::unit;
                        pt.o1[a] = pt.o2[0][a] = pt.o2[1][a] = 8 * price_table::unit;
                        pt.o3[0][a] = pt.o3[1][a] = pt.o3[2][a] = 8 * price_table::unit;
                    }
                    pt.f1[0] = pt.f1[1] = pt.f2[0] = pt.f2[1] = price_table::unit;
                    pt.sub = false;
                    pt.merge = time_price(cyc_merge), pt.far = time_price(cyc_far);

                    // we pretend there was one token of each kind for lengths 3 to 12
                    for (uint32_t kind = 0; kind < tk_cnt; ++kind)
                        for (uint32_t len = 0; len <= len_tab; ++len)
                            pt.token_cnt[kind][len] = len >= 3 and len <= 12;

                    pt.build_splits();
                    pt.build_run_extra();
                    return pt;
                }();
                return table;
            }

            // Sets `out[a]` to the price of byte `a` in a stream like the one `c` describes.
            static void byte_prices(const stream_code& c, uint32_t* out)
            {
                for (uint32_t a = 0; a < 256; ++a)
                {
                    // a raw stream costs 8 bits per byte
                    if (not c.huffman)
                        out[a] = 8 * price_table::unit;
                    else
                        out[a] = uint32_t((c.len[a] ? double(c.len[a]) : unseen_bits) * price_table::unit) +
                                 time_price(cyc_huf);
                }
            }

            // Sets `out[0]` and `out[1]` to the price of one flag.
            // `c` describes the packed flag stream, and `flag_cnt` is the number of flags it held.
            static void flag_prices(const stream_code& c, uint32_t flag_cnt, uint32_t* out)
            {
                // a raw flag stream costs 1 bit per flag
                double bits = 1.0;
                if (c.huffman and flag_cnt)
                    bits = std::min(1.0, 8.0 * double(c.size) / double(flag_cnt));
                out[0] = out[1] = uint32_t(bits * price_table::unit);
            }

            // Sets `prices` from the analysed streams `p`.
            // `same_block` = whether `p` is a parse of the block that the prices are for (else it
            // is an earlier block).
            void prices_from(const streams& p, bool same_block)
            {
                // Commands. A command that `p` used costs its code length.
                // An unused command of an earlier block is guessed from how common its class,
                // literal count and match length were. In a parse of this same block, the command
                // was on offer and lost, so it stays expensive.
                const stream_code& cc = p.code[c_cmd];
                double class_cnt[2] = {}, lit_cnt[2][256] = {}, len_cnt[2][256] = {}, total = 0;
                for (uint32_t c = 0; c < codebook_size; ++c)
                {
                    const entry& e = codebook[c];
                    const uint32_t cls = uint32_t(e.k);
                    class_cnt[cls] += cc.hist[c], lit_cnt[cls][e.lit] += cc.hist[c];
                    len_cnt[cls][e.len] += cc.hist[c], total += cc.hist[c];
                }
                for (uint32_t c = 0; c < codebook_size; ++c)
                {
                    double bits = double(cc.len[c]);
                    if (not cc.len[c])
                    {
                        const entry& e = codebook[c];
                        const uint32_t cls = uint32_t(e.k);
                        bits = unseen_bits;
                        if (not same_block)
                            bits = std::clamp(std::log2((total + 1) / (class_cnt[cls] + 0.5)) +
                                                  std::log2((class_cnt[cls] + 1) / (lit_cnt[cls][e.lit] + 0.5)) +
                                                  std::log2((class_cnt[cls] + 1) / (len_cnt[cls][e.len] + 0.5)) + 1,
                                              2.0,
                                              unseen_bits);
                    }
                    prices.cmd[c] = uint32_t(bits * price_table::unit) + time_price(cyc_cmd + cyc_huf);
                }

                // Literals. We assume the next parse leads to the same plain or SUB choice.
                prices.sub = p.sub;
                byte_prices(p.code[p.sub ? c_lit_sub : c_lit], prices.lit);

                // offset bytes
                byte_prices(p.code[c_o1], prices.o1);
                byte_prices(p.code[c_o2l], prices.o2[0]), byte_prices(p.code[c_o2h], prices.o2[1]);
                byte_prices(p.code[c_o3l], prices.o3[0]), byte_prices(p.code[c_o3m], prices.o3[1]);
                byte_prices(p.code[c_o3h], prices.o3[2]);

                // flags
                flag_prices(p.code[c_f1], p.f1.n, prices.f1);
                flag_prices(p.code[c_f2], p.f2.n, prices.f2);

                memcpy(prices.token_cnt, p.token_cnt, sizeof prices.token_cnt);
                prices.build_splits();
                prices.build_run_extra();
            }

            // The parse.
            //
            // An arrival at a position is a way to code the block up to that position. Each
            // position keeps up to `K` arrivals, and no two of them leave the same repeat distance
            // behind. The parse walks the block once. At each position it extends the arrivals
            // there by a literal and by matches, which makes arrivals further on.
            //
            // An arrival has four fields, and each field of each of the `K` has its own array (a
            // lane), indexed by position:
            //   key   what arrivals at one position are ranked by (lower is better)
            //   rep   the repeat distance it leaves behind, 0 if the lane is empty here
            //   cost  price of everything before the position, except for the commands of the
            //         literal run it ends in (their price depends on what follows the run)
            //   link  where it came from (see `make_link`)
            // `key` is `cost`, plus `run_extra` of the literal run it ends in.
            static constexpr uint32_t max_arrivals = 3;
            static constexpr uint32_t empty_key = 0x7FFFFFFF;

            // the vector ops read 8 entries of a lane, starting as far as the block's end
            static constexpr uint32_t lane_pad = 8;

            std::vector<uint32_t> lanes;
            uint32_t lane_size = 0;
            uint32_t *key[max_arrivals], *rep[max_arrivals], *cost[max_arrivals], *link[max_arrivals];

            // A link says what the arrival's last step was.
            // `kind` = the token kind of the match it ended with, or `link_lit` for a literal.
            // `len` = that match's length, or the length of the literal run so far.
            // `from` = which arrival (0..K-1) of the position before the step it extends.
            static constexpr uint32_t link_lit = 7;
            static constexpr uint32_t make_link(uint32_t len, uint32_t kind, uint32_t from)
            {
                return len | kind << 24 | from << 28;
            }
            static constexpr uint32_t link_len(uint32_t l)
            {
                return l & 0xFFFFFF;
            }
            static constexpr uint32_t link_kind(uint32_t l)
            {
                return l >> 24 & 15;
            }
            static constexpr uint32_t link_from(uint32_t l)
            {
                return l >> 28;
            }
            static_assert(block_size <= 0xFFFFFF and tk_cnt <= link_lit);

            // the length of the literal run that an arrival with link `l` ends in
            static constexpr uint32_t run_of(uint32_t l)
            {
                return link_kind(l) == link_lit ? link_len(l) : 0;
            }

            // An arrival offered at position `q` competes with one arrival there, its rival.
            // The rival is the arrival with the same repeat distance (`new_rep`). If there is none,
            // it is the worst one (an empty lane counts as worst).
            // Returns the rival's lane.
            template <uint32_t K> [[gnu::always_inline]] uint32_t rival(uint32_t q, uint32_t new_rep) const
            {
                // on equal keys the first lane counts as worst
                uint32_t j = 0;
                for (uint32_t k = 1; k < K; ++k)
                    j = key[k][q] > key[j][q] ? k : j;
                for (uint32_t k = K; k-- > 0;)
                    j = rep[k][q] == new_rep ? k : j;
                return j;
            }

            // Offers an arrival at position `q`. It takes its rival's place if its key is lower.
            template <uint32_t K>
            [[gnu::always_inline]] void
            offer(uint32_t q, uint32_t new_key, uint32_t new_cost, uint32_t new_rep, uint32_t new_link)
            {
                const uint32_t j = rival<K>(q, new_rep);

                // no branch, because whether it wins is hard to predict
                const bool win = new_key < key[j][q];
                key[j][q] = win ? new_key : key[j][q];
                rep[j][q] = win ? new_rep : rep[j][q];
                cost[j][q] = win ? new_cost : cost[j][q];
                link[j][q] = win ? new_link : link[j][q];
            }

            // `hash_tables.h` has the same function. The parse compares at repeat distances, where
            // long matches are common, so it wants the vector compare and not `lcp`.
            // Common prefix length of `a` and `b`, at most `max`.
            // Never reads `a[max]` or `b[max]` or beyond.
            [[gnu::always_inline]] static uint32_t lcp_wide(const uint8_t* a, const uint8_t* b, uint32_t max)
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

            // Offers the arrivals that a match makes.
            // The match is at position `i` of the block, has distance `dis` of kind `kind`, and may
            // be used at any length in `[lo, hi]`. It extends arrival `from` of position `i`, which
            // has cost `from_cost` and ends in `run` literals.
            // `dis_price` = price of the distance (0 for the repeat distance).
            template <uint32_t K>
            [[gnu::always_inline]] void relax(uint32_t i,
                                              uint32_t from,
                                              uint32_t from_cost,
                                              uint32_t run,
                                              uint32_t kind,
                                              uint32_t dis,
                                              uint32_t lo,
                                              uint32_t hi,
                                              uint32_t dis_price)
            {
                if (lo > hi)
                    return;
                const uint32_t base = from_cost + dis_price;
                const uint32_t tag = make_link(0, kind, from);

                // every length up to `all_lens`
                const uint32_t each_end = std::min(hi, all_lens);
                if (run <= run_tab)
                {
                    // 8 lengths at a time. We first find the lengths at which the arrival beats its
                    // rival (the test of `offer`), and then write those.
                    const uint32_t* const price = prices.carry_price[class_of(kind)][run];
                    for (uint32_t len = lo; len <= each_end; len += 8)
                    {
                        const uint32_t q = i + len;
                        uint32_t has_rep = 0, beats_rep = 0, beats_any = 0;
                        for (uint32_t k = 0; k < K; ++k)
                        {
                            const uint32_t lower = isa_lib::addltmask8(price + len, base, key[k] + q);
                            const uint32_t same = isa_lib::eqmask8(rep[k] + q, dis, 0);
                            has_rep |= same, beats_rep |= same & lower, beats_any |= lower;
                        }
                        uint32_t win = beats_rep | (beats_any & ~has_rep);

                        // drop the lengths past `each_end`
                        if (each_end - len < 7)
                            win &= (uint32_t(2) << (each_end - len)) - 1;

                        for (; win; win &= win - 1)
                        {
                            const uint32_t l = len + uint32_t(__builtin_ctz(win));
                            const uint32_t j = rival<K>(i + l, dis);
                            key[j][i + l] = cost[j][i + l] = base + price[l];
                            rep[j][i + l] = dis, link[j][i + l] = l | tag;
                        }
                    }
                }
                else
                    for (uint32_t len = lo; len <= each_end; ++len)
                    {
                        const uint32_t c = base + prices.token_price(kind, len, run);
                        offer<K>(i + len, c, c, dis, len | tag);
                    }

                // the whole match
                if (hi > all_lens)
                {
                    const uint32_t c = base + prices.token_price(kind, hi, run);
                    offer<K>(i + hi, c, c, dis, hi | tag);
                }
            }

            // Fills `tokens` with the cheapest way found to code the block `v[0, len)`
            // under `prices`.
            // `K` = number of arrivals kept per position.
            // `matches` = the block's matches. `start_rep` = the repeat distance at its start.
            template <uint32_t K>
            void parse(const uint8_t* v, uint32_t len, const match_lists& matches, uint32_t start_rep)
            {
                for (uint32_t j = 0; j < K; ++j)
                {
                    std::fill(key[j], key[j] + len + 1 + lane_pad, empty_key);
                    std::fill(rep[j], rep[j] + len + 1 + lane_pad, 0u);
                }
                key[0][0] = 0, cost[0][0] = 0, rep[0][0] = start_rep, link[0][0] = make_link(0, link_lit, 0);

                // positions before this are inside a match that was taken outright
                uint32_t skip_until = 0;

                for (uint32_t i = 0; i < len; ++i)
                {
                    if (i < skip_until)
                        continue;
                    const uint8_t* const at = v + i;
                    const uint32_t max_len = len - i;
                    const match* const m_begin = matches.all.data() + matches.first[i];
                    const match* const m_end = matches.all.data() + matches.first[i + 1];

                    // The arrivals here. There is at least one, as a literal step leads to every
                    // position that is not inside a match taken outright. Lanes fill in order, so
                    // the used ones come first.
                    // `rep_len[j]` = match length at arrival j's repeat distance.
                    // `best` = the arrival with the lowest key (the first of them on ties).
                    uint32_t a_rep[K], a_cost[K], a_run[K], rep_len[K];
                    for (uint32_t j = 0; j < K; ++j)
                        a_rep[j] = rep[j][i], a_cost[j] = cost[j][i], a_run[j] = run_of(link[j][i]);
                    uint32_t cnt = 1, best = 0;
                    while (cnt < K and a_rep[cnt] != 0)
                        ++cnt;
                    uint32_t longest = m_end > m_begin ? std::min(m_end[-1].len, max_len) : 0;
                    for (uint32_t j = 0; j < cnt; ++j)
                    {
                        if (key[j][i] < key[best][i])
                            best = j;
                        rep_len[j] = lcp_wide(at, at - a_rep[j], max_len);
                        longest = std::max(longest, rep_len[j]);
                    }

                    if (longest >= nice_len)
                    {
                        // Take the long matches outright: one per repeat distance, and the longest
                        // new distance. The parse resumes where the shortest of them ends.
                        uint32_t shortest = longest;
                        for (uint32_t j = 0; j < cnt; ++j)
                            if (rep_len[j] >= nice_len)
                            {
                                relax<K>(i, j, a_cost[j], a_run[j], tk_rep, a_rep[j], rep_len[j], rep_len[j], 0);
                                shortest = std::min(shortest, rep_len[j]);
                            }
                        if (m_end > m_begin)
                        {
                            const uint32_t l = std::min(m_end[-1].len, max_len), dis = m_end[-1].dis;
                            if (l >= nice_len and dis != a_rep[best])
                            {
                                const uint32_t kind = kind_of(dis);
                                relax<K>(i,
                                         best,
                                         a_cost[best],
                                         a_run[best],
                                         kind,
                                         dis,
                                         l,
                                         l,
                                         prices.offset_price(kind, dis));
                                shortest = std::min(shortest, l);
                            }
                        }
                        skip_until = i + shortest;
                        continue;
                    }

                    // a literal, from every arrival
                    for (uint32_t j = 0; j < cnt; ++j)
                    {
                        const uint8_t byte = prices.sub ? uint8_t(at[0] - at[-int64_t(a_rep[j])]) : at[0];
                        const uint32_t c = a_cost[j] + prices.lit[byte];
                        const uint32_t run = a_run[j] + 1;
                        offer<K>(i + 1, c + prices.run_extra_price(run), c, a_rep[j], make_link(run, link_lit, j));
                    }

                    // a match at the repeat distance, from every arrival
                    for (uint32_t j = 0; j < cnt; ++j)
                        relax<K>(i, j, a_cost[j], a_run[j], tk_rep, a_rep[j], 1, rep_len[j], 0);

                    // New distances, from the best arrival only.
                    // A match is tried at the lengths that no closer match reaches.
                    uint32_t reached = 0;
                    for (const match* m = m_begin; m < m_end; ++m)
                    {
                        const uint32_t l = std::min(m->len, max_len), dis = m->dis;
                        if (l <= reached)
                            continue;
                        const uint32_t lo = std::max(reached + 1, min_len(dis));
                        reached = l;
                        if (dis == a_rep[best])
                            continue;
                        const uint32_t kind = kind_of(dis);
                        relax<K>(i, best, a_cost[best], a_run[best], kind, dis, lo, l, prices.offset_price(kind, dis));
                    }
                }

                // the cheapest arrival at the block's end, now that its
                // last literals' commands are known
                uint32_t j = 0, end_cost = UINT32_MAX;
                for (uint32_t k = 0; k < K and rep[k][len] != 0; ++k)
                {
                    const uint32_t c = cost[k][len] + prices.lit_cmds_price(run_of(link[k][len]));
                    if (c < end_cost)
                        end_cost = c, j = k;
                }

                // Walk the links back from it. This makes the tokens last to first.
                tokens.clear();
                tokens.push_back({0, 0, 0, uint8_t(tk_lit)});
                for (uint32_t i = len; i > 0;)
                {
                    const uint32_t l = link[j][i];
                    if (link_kind(l) == link_lit)
                    {
                        // literals belong to the token whose match follows them
                        ++tokens.back().lits;
                        i -= 1;
                    }
                    else
                    {
                        tokens.push_back({0, link_len(l), rep[j][i], uint8_t(link_kind(l))});
                        i -= link_len(l);
                    }
                    j = link_from(l);
                }
                std::reverse(tokens.begin(), tokens.end());
            }

            // Turns `tokens` into streams (`st`) by fitting them to
            // codebook commands under `prices`.
            // `v` = the block's first byte.
            // `start_rep` = the repeat distance at the block's start.
            // Returns the repeat distance at its end.
            uint32_t emit(const uint8_t* v, uint32_t start_rep, streams& st) const
            {
                st.clear();
                uint32_t rep_now = start_rep;

                // appends the cheapest literal-only commands that cover `run` literals
                auto put_lit_cmds = [&](uint32_t run)
                {
                    // max-literal commands until we're inside the table
                    for (; run > run_tab; run -= max_lit)
                        st.cmd.put(cmd_of.lit[max_lit]);

                    for (uint32_t j; run; run -= j)
                        j = prices.lit_first[run], st.cmd.put(cmd_of.lit[j]);
                };

                // appends the cheapest match-only commands that cover `rest` match bytes
                auto put_match_cmds = [&](uint32_t rest)
                {
                    // max-length commands until we're inside the table
                    for (; rest > len_tab; rest -= max_match_len)
                        st.cmd.put(cmd_of.match[max_match_len]);

                    for (uint32_t j; rest; rest -= j)
                        j = prices.match_first[rest], st.cmd.put(cmd_of.match[j]);
                };

                for (const token& t : tokens)
                {
                    // the token's literals, in both forms
                    for (const uint8_t* const e = v + t.lits; v < e; ++v)
                    {
                        st.lit[0].put(v[0]);
                        st.lit[1].put(uint8_t(v[0] - v[-int64_t(rep_now)]));
                    }

                    // the block's last token (literals only)
                    if (t.len == 0)
                    {
                        put_lit_cmds(t.lits);
                        break;
                    }

                    // [literal-only commands][carrying command][match-only commands]
                    const uint32_t len_t = std::min(t.len, len_tab), run_t = std::min(t.lits, run_tab);
                    const uint32_t c = prices.carry_cmd[class_of(t.kind)][run_t][len_t];
                    put_lit_cmds(t.lits - codebook[c].lit);
                    st.cmd.put(uint8_t(c));

                    // a new distance has offset bytes and flags
                    const uint32_t off = t.dist - uint32_t(min_dis);
                    if (t.kind == tk_mo1)
                        st.o1.put(uint8_t(off)), st.f1.put(0);
                    else if (t.kind == tk_mo2)
                    {
                        st.o2[0].put(uint8_t(off)), st.o2[1].put(uint8_t(off >> 8));
                        st.f1.put(1), st.f2.put(0);
                    }
                    else if (t.kind == tk_mo3)
                    {
                        st.o3[0].put(uint8_t(off)), st.o3[1].put(uint8_t(off >> 8));
                        st.o3[2].put(uint8_t(off >> 16));
                        st.f1.put(1), st.f2.put(1);
                    }

                    put_match_cmds(t.len - codebook[c].len);

                    rep_now = t.dist;
                    st.token_cnt[t.kind][len_t]++;
                    v += t.len;
                }
                return rep_now;
            }

            // Fills the histogram and Huffman code of each stream of `st`, and decides how a block
            // made of them is written (raw or Huffman for each stream, plain or SUB literals).
            static void analyse(streams& st)
            {
                pack_flags(st.f1, st.f1_bits);
                pack_flags(st.f2, st.f2_bits);

                for (uint32_t id = 0; id < c_cnt; ++id)
                {
                    const byte_stream& b = st.coded_stream(id);
                    stream_code& c = st.code[id];
                    histogram(b.v.data(), b.n, c.hist);
                    huffman_encoder::code_lengths(c.hist, c.len);

                    // Huffman if it is cheaper in bytes + decode time
                    c.huffman = false, c.size = b.n, c.cost = double(b.n);
                    const uint64_t coded = huffman_encoder::coded_size(b.v.data(), b.n, c.len);
                    const double coded_cost =
                        double(coded) + double(lambda) * (cyc_huf * double(b.n) + huf_setup) / 1000.0;
                    if (coded_cost < c.cost)
                        c.huffman = true, c.size = uint32_t(coded), c.cost = coded_cost;
                }

                st.sub = st.code[c_lit_sub].cost < st.code[c_lit].cost;
            }

            // The `code_id` of the format's stream `s` in a block made of `st`.
            static uint32_t code_id_of(const streams& st, uint32_t s)
            {
                constexpr uint32_t id[stream_cnt] = {c_cmd, c_lit, c_o1, c_o2l, c_o2h, c_o3l, c_o3m, c_o3h, c_f1, c_f2};
                return s == s_lit and st.sub ? uint32_t(c_lit_sub) : id[s];
            }

            // Number of bytes of the block that `write_block` makes of the analysed streams `st`.
            // `stride_cnt` = number of stride bytes it has (0 if it is not a DELTA block).
            static uint32_t block_bytes(const streams& st, uint32_t stride_cnt)
            {
                uint32_t size = uint32_t(block_header_size) + stride_cnt;
                for (uint32_t s = 0; s < stream_cnt; ++s)
                {
                    const stream_code& c = st.code[code_id_of(st, s)];
                    size += c.size + (c.huffman ? uint32_t(coded_size_bytes) : 0);
                }
                return size;
            }

            // Writes the block of the analysed streams `st` at `out`. Returns its end.
            // `block_strides` = one stride per cell for a DELTA block, empty otherwise.
            // `out` needs `huffman_encoder::write_slack` bytes past the block.
            static uint8_t* write_block(const streams& st, const std::vector<uint8_t>& block_strides, uint8_t* out)
            {
                auto put = [&](uint64_t v, uint64_t bytes)
                {
                    for (uint64_t b = 0; b < bytes; ++b)
                        *out++ = uint8_t(v >> (8 * b));
                };

                // bit s of `coded` = stream s is Huffman coded
                uint32_t coded = 0;
                for (uint32_t s = 0; s < stream_cnt; ++s)
                    coded |= uint32_t(st.code[code_id_of(st, s)].huffman) << s;

                // [mode][cmd_cnt][lit_cnt][o1_cnt][o2_cnt][o3_cnt][coded][strides]
                // [size per coded stream]
                put((st.sub ? mode_sub : mode_vanilla) | (block_strides.empty() ? mode_vanilla : mode_delta), 1);
                put(st.cmd.n, cnt_bytes), put(st.lit[0].n, cnt_bytes);
                put(st.o1.n, cnt_bytes), put(st.o2[0].n, cnt_bytes), put(st.o3[0].n, cnt_bytes);
                put(coded, 2);
                for (uint8_t stride : block_strides)
                    put(stride, 1);
                for (uint32_t s = 0; s < stream_cnt; ++s)
                    if (const stream_code& c = st.code[code_id_of(st, s)]; c.huffman)
                        put(c.size, coded_size_bytes);

                // [streams]
                for (uint32_t s = 0; s < stream_cnt; ++s)
                {
                    const byte_stream& b = st.coded_stream(code_id_of(st, s));
                    const stream_code& c = st.code[code_id_of(st, s)];
                    if (c.huffman)
                    {
                        out += huffman_encoder::write_table(out, c.len);
                        out += huffman_encoder::write_streams(out, b.v.data(), b.n, c.len);
                    }
                    else
                    {
                        memcpy(out, b.v.data(), b.n);
                        out += b.n;
                    }
                }
                return out;
            }

            // First position at or after `x` that is in a cell with a
            // stride (`be` if there is none).
            // Positions before the block `[bs, be)` are plain.
            uint32_t next_delta_pos(uint32_t x, uint32_t bs, uint32_t be) const
            {
                x = std::max(x, bs);
                if (x >= be)
                    return be;
                const uint32_t c = x / uint32_t(cell_size) - bs / uint32_t(cell_size);
                return strides[c] ? x : next_delta[c + 1];
            }

            // Builds the DELTA form of block `[bs, be)` of `src[0, n)` from `strides`: its bytes
            // (`delta_text`) and its matches (`delta_matches`).
            //
            // The matches come from two places. The local finder gives the ones inside the block,
            // where the bytes are not the input's. The plain matches still hold where both their
            // source and their target are plain bytes, so they are cut down to that.
            void build_delta_form(const uint8_t* src, uint32_t n, uint32_t bs, uint32_t be)
            {
                constexpr uint32_t cell = uint32_t(cell_size);
                const uint32_t first_cell = bs / cell, cell_cnt = uint32_t(strides.size());

                // the start of cell `c` inside the block
                auto cell_begin = [&](uint32_t c) { return std::max((first_cell + c) * cell, bs); };

                next_delta.assign(cell_cnt + 1, be);
                for (uint32_t c = cell_cnt; c-- > 0;)
                    next_delta[c] = strides[c] ? cell_begin(c) : next_delta[c + 1];

                // local text
                const uint32_t local_begin = bs >= local_history ? bs - local_history : 0;
                const uint32_t local_end = std::min(n, be + local_lookahead);
                local_text.resize(local_end - local_begin);
                memcpy(local_text.data(), src + local_begin, local_end - local_begin);
                for (uint32_t c = 0; c < cell_cnt; ++c)
                    if (const uint32_t stride = strides[c])
                        for (uint32_t i = cell_begin(c), e = std::min((first_cell + c + 1) * cell, be); i < e; ++i)
                            local_text[i - local_begin] = uint8_t(src[i] - src[i - stride]);

                // The parse reads back as far as the window, and matches at the block's end are
                // compared a little past it.
                constexpr uint32_t slack = 64;
                delta_text_begin = bs > tree_finder::window + slack ? bs - tree_finder::window - slack : 0;
                const uint32_t text_end = std::min(n, be + slack);
                delta_text.resize(text_end - delta_text_begin);
                memcpy(delta_text.data(), src + delta_text_begin, bs - delta_text_begin);
                memcpy(delta_text.data() + (bs - delta_text_begin), local_text.data() + (bs - local_begin), be - bs);
                memcpy(delta_text.data() + (be - delta_text_begin), src + be, text_end - be);

                local_finder.init(local_text.data(), local_end - local_begin);
                local_finder.find_block(bs - local_begin, be - local_begin, local_matches);

                // The first block's local text starts at the input's start, so its local matches
                // are all there is.
                const bool use_plain = local_begin > 0;

                delta_matches.clear();
                delta_matches.first.reserve(be - bs + 1);
                match from_local[tree_finder::max_matches], from_plain[tree_finder::max_matches];
                for (uint32_t i = 0; i < be - bs; ++i)
                {
                    delta_matches.first.push_back(uint32_t(delta_matches.all.size()));
                    const uint32_t p = bs + i;

                    uint32_t local_cnt = 0;
                    for (uint32_t k = local_matches.first[i]; k < local_matches.first[i + 1]; ++k)
                    {
                        const match m = local_matches.all[k];
                        const uint32_t q = p - m.dis;

                        // Only the first block starts inside a cell. If that cell has a stride,
                        // matches from the bytes of it that are before the block are left out.
                        if (q < bs and q >= first_cell * cell and strides[0])
                            continue;
                        from_local[local_cnt++] = m;
                    }

                    uint32_t plain_cnt = 0;
                    if (use_plain)
                    {
                        // plain bytes at the target, and at the source
                        const uint32_t target_len = next_delta_pos(p, bs, be) - p;
                        if (target_len >= min_new_tok_match_len)
                            for (uint32_t k = plain_matches.first[i]; k < plain_matches.first[i + 1]; ++k)
                            {
                                const match m = plain_matches.all[k];
                                const uint32_t q = p - m.dis;
                                const uint32_t len = std::min({m.len, target_len, next_delta_pos(q, bs, be) - q});
                                if (len >= min_new_tok_match_len)
                                    from_plain[plain_cnt++] = {len, m.dis};
                            }
                    }

                    // merge the two by distance, and keep a match only if
                    // it is longer than every closer one
                    uint32_t a = 0, b = 0, longest = 0;
                    while (a < local_cnt or b < plain_cnt)
                    {
                        const bool take_local =
                            b >= plain_cnt or (a < local_cnt and from_local[a].dis <= from_plain[b].dis);
                        const match m = take_local ? from_local[a++] : from_plain[b++];
                        if (m.len > longest)
                            delta_matches.all.push_back(m), longest = m.len;
                    }
                }
                delta_matches.first.push_back(uint32_t(delta_matches.all.size()));
            }

            // Codes block `[bs, be)` of `src[0, n)` at `out`. Returns the coded block's end.
            // Writes at most `be - bs + 1` bytes, and may touch
            // `huffman_encoder::write_slack` more.
            // `plain_finder` must have been given every earlier block of `src`.
            uint8_t* block(const uint8_t* src, uint32_t n, uint32_t bs, uint32_t be, uint8_t* out)
            {
                const uint32_t len = be - bs;
                const bool delta_proposed = proposer.propose(src, bs, be, strides);
                plain_finder.find_block(bs, be, plain_matches);
                if (delta_proposed)
                    build_delta_form(src, n, bs, be);
                const uint32_t form_cnt = delta_proposed ? 2 : 1;

                // the block's first byte and its matches, per form
                const uint8_t* const text[2] = {src + bs,
                                                delta_proposed ? delta_text.data() + (bs - delta_text_begin) : nullptr};
                const match_lists* const matches[2] = {&plain_matches, &delta_matches};

                // one parse with one arrival, whose analysed streams go to `st`
                auto parse_once = [&](uint32_t f, streams& st)
                {
                    parse<1>(text[f], len, *matches[f], rep_dis);
                    emit(text[f], rep_dis, st);
                    analyse(st);
                };

                // First parse of each form.
                // Its prices come from the last block that was written in that form. The DELTA form
                // uses the last plain block if there is none. If there is still no such block, a
                // parse under the fixed guess stands in for it.
                for (uint32_t f = 0; f < form_cnt; ++f)
                {
                    const streams* learn_from = kept[f == 1 and have_kept_delta];
                    if (f == 0 ? not have_kept_plain : not have_kept)
                    {
                        prices = first_prices();
                        parse_once(f, *spare);
                        learn_from = spare;
                    }
                    prices_from(*learn_from, false);
                    parse_once(f, *first_parse[f]);
                }

                // The second parse of form `f`, whose analysed streams go to `spare`.
                // Returns the repeat distance at the block's end.
                auto second_parse = [&](uint32_t f)
                {
                    prices_from(*first_parse[f], true);
                    parse<max_arrivals>(text[f], len, *matches[f], rep_dis);
                    const uint32_t end_rep = emit(text[f], rep_dis, *spare);
                    analyse(*spare);
                    return end_rep;
                };

                // The form whose first parse gives the smaller block goes on. Plain on ties.
                const uint32_t stride_cnt = uint32_t(strides.size());
                uint32_t form = 0;
                if (form_cnt == 2 and block_bytes(*first_parse[1], stride_cnt) < block_bytes(*first_parse[0], 0))
                    form = 1;
                const uint32_t end_rep = second_parse(form);

                // later blocks' prices are made from these streams
                // (even if the block ends up stored)
                std::swap(spare, kept[form]);
                have_kept_delta |= form == 1;
                have_kept_plain |= form == 0;
                have_kept = true;
                if (form == 0)
                    strides.clear();
                const streams& st = *kept[form];
                const uint32_t size = block_bytes(st, uint32_t(strides.size()));

                // If coding the block doesn't save enough, we store it raw,
                // to at least decode fast.
                // Stored block: [mode_stored][raw bytes]. It leaves the repeat distance as it was.
                if (size >= len + 1 or double(len) + 1 - double(size) < store_gain * double(len))
                {
                    *out++ = mode_stored;
                    memcpy(out, src + bs, len);
                    return out + len;
                }

                rep_dis = end_rep;
                return write_block(st, strides, out);
            }

            // Codes the blocks of `src[0, n)` at `out`. Returns their end.
            // CONDITION: `n > small_lim`
            uint8_t* encode(const uint8_t* src, uint64_t n, uint8_t* out)
            {
                const uint64_t body_end = n - suffix_size;
                for (uint64_t at = prefix_size; at < body_end;)
                {
                    // This span's blocks are `[at, span_end)`,
                    // and its finder's text starts at `base`.
                    const uint64_t span_end = std::min((at / span_size + 1) * span_size, body_end);
                    const uint64_t base = at >= span_history ? at - span_history : 0;
                    const uint8_t* const s = src + base;

                    // the finder compares past the span's last block, up to one block more
                    const uint32_t text_len = uint32_t(std::min(n, span_end + block_size) - base);
                    plain_finder.init(s, text_len);

                    const uint32_t end = uint32_t(span_end - base);
                    for (uint32_t bs = uint32_t(at - base); bs < end;)
                    {
                        const uint32_t be = std::min((bs / uint32_t(block_size) + 1) * uint32_t(block_size), end);
                        out = block(s, text_len, bs, be, out);
                        bs = be;
                    }
                    at = span_end;
                }
                return out;
            }
        };
    } // namespace entropy_optimal_detail

    // Returns number of bytes written to `dst`, and 0 on failure.
    // `isa_lib` is ISA-dependent.
    template <class isa_lib>
    uint64_t
    entropy_optimal_cimpl(const uint8_t* __restrict src, uint64_t src_size, uint8_t* __restrict dst, uint64_t dst_cap)
    {
        using namespace entropy;
        using namespace entropy_optimal_detail;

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

        // state is sized to the largest block, which is smaller than `block_size` for a small input
        const uint64_t body = src_size - suffix_size - prefix_size;
        const auto enc = std::make_unique<encoder<isa_lib>>(uint32_t(std::min<uint64_t>(block_size, body)));
        uint8_t* out = enc->encode(src, src_size, dst + header_size);

        // the raw prefix and suffix
        memcpy(out, src, prefix_size);
        out += prefix_size;
        memcpy(out, src + src_size - suffix_size, suffix_size);
        out += suffix_size;
        return uint64_t(out - dst);
    }
} // namespace misa77
