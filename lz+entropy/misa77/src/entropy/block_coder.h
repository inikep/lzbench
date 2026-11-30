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
#include <vector>

// Block coding helper for non-DELTA compression that persists across blocks.
//
// Crude LZ-instruction-sequence-finding work (including match-finding) is done by clients.
// This helper, given these crude LZ instructions for a block:
// - Turns LZ instructions into codebook commands, modelling ratio and decode cost by using information from the decisions it made for the previous block
// - Produces the LZ-coded streams from the chosen sequence of commands
// - Chooses whether or not to use SUB
// - Chooses whether or not to huffman code each stream, and does so
// - Merges the final coded streams to the final compressed form, and writes to the destination buffer
//
// Additionally, it also gives clients access to modelled (ratio + decode) costs of literals, tokens, and offsets, which they use for their crude LZ parse
//
// Both the fast and mid entropy coders use this.
// No ISA dependence.

namespace misa77
{
    namespace block_coder
    {
        using namespace entropy;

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
        struct cmd_lookup
        {
            uint8_t lit[max_lit + 1] = {};
            uint8_t match[max_match_len + 1] = {};
            uint32_t found = 0;

            constexpr cmd_lookup()
            {
                for (uint32_t c = 0; c < codebook_size; ++c)
                {
                    const entry& e = codebook[c];
                    if (e.k != entropy::kind::R)
                        continue;
                    if (e.len == 0)
                        lit[e.lit] = uint8_t(c), ++found;
                    else if (e.lit == 0)
                        match[e.len] = uint8_t(c), ++found;
                }
            }
        };
        inline constexpr cmd_lookup cmd_of{};
        // the codebook has every one of them (it has no duplicate entries)
        static_assert(cmd_of.found == max_lit + max_match_len);

        // the class (0 = R, 1 = N) of a token kind
        constexpr uint32_t class_of(uint32_t kind)
        {
            return kind != tk_rep;
        }

        // The encoders only use distances up to this.
        inline constexpr uint32_t enc_window = (uint32_t(1) << 23) - 2;
        static_assert(enc_window <= max_dis);

        // the token kind of a new distance `dis` (1, 2 or 3 offset bytes)
        [[gnu::always_inline]] constexpr uint32_t kind_of(uint32_t dis)
        {
            return tk_mo1 + (dis > 255 + uint32_t(min_dis)) + (dis > 65535 + uint32_t(min_dis));
        }

        // The encoders only take a new distance `dis` for a match of at least this length.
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
            // "no such split"
            static constexpr uint32_t cost_inf = 0x3FFFFFFF;

            // A price is `bits * unit` + a charge for modelled decode time.
            static constexpr uint32_t unit = 64;

            // a new distance beyond this is charged for a likely cache miss
            static constexpr uint32_t far_dis = uint32_t(1) << 18;

            // price of each command, holds a proxy for (ratio cost + decode time cost), lower is better
            // proxy = `bits * unit` + a charge for modelled decode time
            uint32_t cmd[codebook_size];

            // price of each literal byte (of each SUB literal byte if `sub`)
            uint32_t lit[256];
            bool sub = false;

            // price of each offset byte, by number of offset bytes and position (low byte first)
            uint32_t o1[256], o2[2][256], o3[3][256];

            // price of each value of the two offset-size flags
            // (f1: 0 = one offset byte, 1 = more; f2: 0 = two offset bytes, 1 = three)
            uint32_t f1[2], f2[2];

            // some decode time charges (`merge` for any new distance, `far` for one beyond `far_dis`)
            uint32_t merge = 0, far = 0;

            // A token (`run` literals, then a match of `len`) is written as: [literal-only commands] [one carrying command] [match-only commands]
            // The literal-only commands handle some prefix of the literals.
            // The carrying command then handles the remaining suffix of the literals and some prefix of the match.
            // The match-only commands handle the remaining suffix of matches.
            // Note that match-only commands are R commands with no literals.

            // The tables below hold the cheapest way to do each part, under `cmd`.

            // Note that run_tab and len_tab below are a bit small for... reasons.

            // `lit_price[r]` = price of the cheapest sequence of literal-only commands that covers `r` literals.
            // `lit_first[r]` = the number of literals the first command of that sequence takes.
            uint32_t lit_price[run_tab + 1];
            uint8_t lit_first[run_tab + 1];

            // `match_price[m]` = price of the cheapest sequence of match-only commands that covers `m` match bytes.
            // `match_first[m]` = the number of match bytes the first command of that sequence takes.
            uint32_t match_price[len_tab + 1];
            uint8_t match_first[len_tab + 1];

            // `carry_price[c][len][run]` = cheapest commands for a match of `len` of class `c`
            // after `run` literals (all three parts), `cost_inf` if there is no way.
            // `carry_cmd[c][len][run]` = the carrying command of that split (tie break with lower command byte).
            // for stuff that's not present, carry_price = cost_inf and carry_cmd is 0
            uint32_t carry_price[2][len_tab + 1][run_tab + 1];
            uint8_t carry_cmd[2][len_tab + 1][run_tab + 1];

            // `token_cnt[kind][len]` = number of tokens of that kind and match length in the previous block
            // (lengths above `len_tab` are counted at `len_tab`)
            uint32_t token_cnt[tk_cnt][len_tab + 1];

            // `run_extra[r]` = how much more the commands of a match cost when `r` literals precede it
            // than when none do, averaged over the previous block's tokens (weighted by `token_cnt`).
            uint32_t run_extra[run_tab + 1];

            // Fills the split tables from `cmd`.
            void build_splits()
            {
                // lit_price[r] = min over j of lit_price[r - j] + price(literal-only command of j)
                lit_price[0] = 0, lit_first[0] = 0;
                for (uint32_t r = 1; r <= run_tab; ++r)
                {
                    lit_price[r] = cost_inf;
                    for (uint32_t j = 1; j <= std::min(r, uint32_t(max_lit)); ++j)
                    {
                        const uint32_t price = lit_price[r - j] + cmd[cmd_of.lit[j]];
                        if (price < lit_price[r])
                            lit_price[r] = price, lit_first[r] = uint8_t(j);
                    }
                }

                // match_price[m] = min over j of match_price[m - j] + price(match-only command of j)
                match_price[0] = 0, match_first[0] = 0;
                for (uint32_t m = 1; m <= len_tab; ++m)
                {
                    match_price[m] = cost_inf;
                    for (uint32_t j = 1; j <= std::min(m, uint32_t(max_match_len)); ++j)
                    {
                        const uint32_t price = match_price[m - j] + cmd[cmd_of.match[j]];
                        if (price < match_price[m])
                            match_price[m] = price, match_first[m] = uint8_t(j);
                    }
                }

                for (uint32_t cls = 0; cls < 2; ++cls)
                {
                    // `carry_tail_price[a][len]` = cheapest (carrying command with `a` literals) +
                    // (match-only commands up to `len`). `carry_tail_cmd[a][len]` = argcheapest
                    // (the lower command byte on ties, as `c` ascends).
                    uint32_t carry_tail_price[max_lit + 1][len_tab + 1];
                    uint8_t carry_tail_cmd[max_lit + 1][len_tab + 1];
                    for (auto& row : carry_tail_price)
                        for (auto& x : row)
                            x = cost_inf;

                    for (uint32_t c = 0; c < codebook_size; ++c)
                    {
                        const entry& e = codebook[c];
                        if (uint32_t(e.k) != cls or e.len == 0)
                            continue;
                        for (uint32_t len = e.len; len <= len_tab; ++len)
                        {
                            const uint32_t price = cmd[c] + match_price[len - e.len];
                            if (price < carry_tail_price[e.lit][len])
                                carry_tail_price[e.lit][len] = price, carry_tail_cmd[e.lit][len] = uint8_t(c);
                        }
                    }

                    // carry_price[len][run] = min over `a` (literals the carrying command takes)
                    // of carry_tail_price[a][len] + lit_price[run - a]
                    for (uint32_t len = 0; len <= len_tab; ++len)
                        for (uint32_t run = 0; run <= run_tab; ++run)
                        {
                            uint32_t best = cost_inf, best_cmd = 0;
                            for (uint32_t a = 0; len and a <= std::min(run, uint32_t(max_lit)); ++a)
                            {
                                if (carry_tail_price[a][len] >= cost_inf)
                                    continue;
                                const uint32_t price = carry_tail_price[a][len] + lit_price[run - a];
                                // ties go to the lower command byte
                                const uint32_t c = carry_tail_cmd[a][len];
                                if (price < best or (price == best and c < best_cmd))
                                    best = price, best_cmd = c;
                            }
                            carry_price[cls][len][run] = best;
                            carry_cmd[cls][len][run] = uint8_t(best_cmd);
                        }
                }
            }

            // Fills `run_extra` from the split tables and `token_cnt`.
            void build_run_extra()
            {
                // only tokens that can be written with no literals before them are counted
                uint64_t total = 0;
                for (uint32_t kind = 0; kind < tk_cnt; ++kind)
                    for (uint32_t len = 1; len <= len_tab; ++len)
                        if (carry_price[class_of(kind)][len][0] < cost_inf)
                            total += token_cnt[kind][len];

                for (uint32_t r = 0; r <= run_tab; ++r)
                {
                    int64_t extra = 0;
                    for (uint32_t kind = 0; kind < tk_cnt; ++kind)
                        for (uint32_t len = 1; len <= len_tab; ++len)
                        {
                            const uint32_t* const price = carry_price[class_of(kind)][len];
                            if (price[0] < cost_inf)
                                extra += int64_t(token_cnt[kind][len]) * (int64_t(price[r]) - int64_t(price[0]));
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

            // Price of the commands for an LZ instruction with `run` literals, then a match of `len` of kind `kind`.
            // `cost_inf` if there is no way to write it.
            // The offset is not included (see `offset_price`), nor are the literal bytes.
            [[gnu::always_inline]] uint32_t token_price(uint32_t kind, uint32_t len, uint32_t run) const
            {
                const uint32_t cls = class_of(kind);
                if (len <= len_tab and run <= run_tab)
                    return carry_price[cls][len][run];

                // might need to clip off some prefix and suffix using lit-only and mat-only stuff
                const uint32_t len_t = std::min(len, len_tab), run_t = std::min(run, run_tab);
                if (carry_price[cls][len_t][run_t] >= cost_inf)
                    return cost_inf;
                const uint32_t c = carry_cmd[cls][len_t][run_t];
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

        // A stream's histogram and Huffman code.
        // Made when the block is written, then read for the next block's prices.
        struct stream_code
        {
            // number of times each byte occurs
            uint32_t hist[256];

            // code length of each byte (0 if it doesn't occur)
            uint8_t len[256];

            // size of the coded stream in bits
            uint64_t bits;

            // number of bytes in the stream
            uint32_t n;

            // whether the stream is Huffman coded in the block (else it is written raw)
            bool huffman;

            // number of bytes the stream takes in the block (`n` if raw)
            uint32_t size;

            // `size` + its decode time charge, in bytes (`n` if raw)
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

        // The streams of one block (in their "LZ form", before they are possibly huffman coded).
        struct streams
        {
            // one byte per command
            byte_stream cmd;

            // literal bytes
            // `lit[0]` plain, `lit[1]` SUB (both are always filled, the block writer picks one)
            byte_stream lit[2];

            // offset bytes, by number of offset bytes (low byte first)
            byte_stream o1, o2[2], o3[3];

            // offset-size flags, one byte per flag here (we pack to bits when we finally write)
            // f1: one per new distance, 0 = one offset byte, 1 = more
            // f2: one per distance with more, 0 = two offset bytes, 1 = three
            byte_stream f1, f2;

            // `f1` and `f2` with 8 flags packed in each byte (first flag in the low bit)
            // These are the flag streams that actually get written to the block.
            // `analyse` makes these.
            byte_stream f1_bits, f2_bits;

            // `token_cnt[kind][len]` = number of tokens of that kind and match length
            // (lengths above `len_tab` are counted at `len_tab`)
            uint32_t token_cnt[tk_cnt][len_tab + 1];

            stream_code code[c_cnt];

            // whether the block is written with SUB literals
            // `analyse` decides this.
            bool sub;

            // `cap` = number of bytes in the largest block
            void init(uint32_t cap)
            {
                for (byte_stream* b : {&cmd, &lit[0], &lit[1], &o1, &o2[0], &o2[1], &o3[0], &o3[1], &o3[2], &f1, &f2})
                    b->v.resize(cap + 64);
                f1_bits.v.resize(cap / 8 + 64), f2_bits.v.resize(cap / 8 + 64);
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

        // `hist[a]` = freq of byte `a` in `v[0, n)`
        inline void histogram(const uint8_t* v, uint32_t n, uint32_t* hist)
        {
            // unrolled accumulation to avoid dependency chains (we can have runs of equal bytes)
            uint32_t t[4][256] = {};
            uint32_t i = 0;
            for (; i + 4 <= n; i += 4)
                t[0][v[i]]++, t[1][v[i + 1]]++, t[2][v[i + 2]]++, t[3][v[i + 3]]++;
            for (; i < n; ++i)
                t[0][v[i]]++;
            for (uint32_t a = 0; a < 256; ++a)
                hist[a] = t[0][a] + t[1][a] + t[2][a] + t[3][a];
        }

        // Packs `flags` (one byte per flag) into `out`, 8 flags to a byte, first flag in the low bit.
        inline void pack_flags(const byte_stream& flags, byte_stream& out)
        {
            out.n = (flags.n + 7) / 8;
            memset(out.v.data(), 0, out.n);
            for (uint32_t i = 0; i < flags.n; ++i)
                out.v[i >> 3] |= uint8_t(flags.v[i] << (i & 7));
        }

        struct coder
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

            // bits for a byte that the previous block's stream didn't have
            static constexpr double unseen_bits = 12.0;

            // A coded block must save at least this fraction of its bytes, else the block is stored.
            static constexpr double store_gain = 0.05;

            // prices for the block that is being parsed
            price_table prices;

            // False until a block has gone through `finish`.
            // After that, `*prev` holds the previous block's streams.
            bool have_prices = false;

            // The LZ instructions of the current block. The parser fills this.
            std::vector<token> tokens;

            // `*cur` is for the block that is being coded, `*prev` is the previous block's
            streams stream_a, stream_b;
            streams* cur = &stream_a;
            streams* prev = &stream_b;

            // the coded block before we know if it is worth keeping
            std::vector<uint8_t> wbuf;

            // the repeat distance at the current block's start
            uint32_t rep_dis = uint32_t(initial_dis);

            // `cap` = number of bytes in the largest block
            explicit coder(uint32_t cap)
            {
                stream_a.init(cap), stream_b.init(cap);
                tokens.reserve(cap + 16);
                wbuf.reserve(cap + 1024);
            }

            // the price of `cycles` modelled decode cycles
            static uint32_t time_price(double cycles)
            {
                return uint32_t(cycles * (double(lambda) * 8.0 / 1000.0 * price_table::unit) + 0.5);
            }

            // Prices for the first block. There is nothing to learn from yet, so this is a fixed guess.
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

                    // we pretend the previous block had one token of each kind for lengths 3 to 12
                    for (uint32_t kind = 0; kind < tk_cnt; ++kind)
                        for (uint32_t len = 0; len <= len_tab; ++len)
                            pt.token_cnt[kind][len] = len >= 3 and len <= 12;

                    pt.build_splits();
                    pt.build_run_extra();
                    return pt;
                }();
                return table;
            }

            // Sets `prices` for the first block.
            void prior_prices()
            {
                prices = first_prices();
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

            // Sets `prices` from the streams of the previous block (`p`).
            void prices_from(const streams& p)
            {
                // Commands.
                // A command that the previous block used costs its code length.
                // An unused command is guessed from how common its class, literal count and match length were.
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
                        bits = std::clamp(std::log2((total + 1) / (class_cnt[cls] + 0.5)) +
                                              std::log2((class_cnt[cls] + 1) / (lit_cnt[cls][e.lit] + 0.5)) +
                                              std::log2((class_cnt[cls] + 1) / (len_cnt[cls][e.len] + 0.5)) + 1,
                                          2.0,
                                          unseen_bits);
                    }
                    prices.cmd[c] = uint32_t(bits * price_table::unit) + time_price(cyc_cmd + cyc_huf);
                }

                // Literals. We assume this block makes the same plain or SUB choice.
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

            // Turns `tokens` into LZ-coded byte-streams (in `*cur`) by matching to codebook commands.
            // `v` = the block's first byte.
            // `rep_dis` = the repeat distance at the block's start. When we return, it holds the final repeat distance after processing all the emitted commands.
            void emit(const uint8_t* v, uint32_t& rep_dis)
            {
                streams& st = *cur;
                st.clear();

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
                    // the token's literals, in both forms, plain and SUB (the block writer picks one later):
                    for (const uint8_t* const e = v + t.lits; v < e; ++v)
                    {
                        st.lit[0].put(v[0]);
                        st.lit[1].put(uint8_t(v[0] - v[-int64_t(rep_dis)]));
                    }

                    // the block's last token (literals only)
                    if (t.len == 0)
                    {
                        put_lit_cmds(t.lits);
                        break;
                    }

                    // Okay, now we fit the token's actions to codebook commands
                    // We want [literal-only commands][carrying command][match-only commands]
                    const uint32_t len_t = std::min(t.len, len_tab), run_t = std::min(t.lits, run_tab);
                    const uint32_t c = prices.carry_cmd[class_of(t.kind)][len_t][run_t];
                    put_lit_cmds(t.lits - codebook[c].lit);
                    st.cmd.put(uint8_t(c));

                    // consider the contribution of the distance (in case of a new distance, its offset bytes, flags, etc)
                    const uint32_t dis = t.dist, off = dis - uint32_t(min_dis);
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

                    if (t.kind != tk_rep)
                        rep_dis = dis;

                    // for the next block's prices
                    st.token_cnt[t.kind][len_t]++;

                    v += t.len;
                }
            }

            // Fills the histogram and Huffman code of each stream (`cur->code`), and decides how the block
            // is written (raw or Huffman for each stream, plain or SUB literals).
            void analyse()
            {
                streams& st = *cur;
                pack_flags(st.f1, st.f1_bits);
                pack_flags(st.f2, st.f2_bits);

                for (uint32_t id = 0; id < c_cnt; ++id)
                {
                    const byte_stream& b = st.coded_stream(id);
                    stream_code& c = st.code[id];
                    histogram(b.v.data(), b.n, c.hist);
                    c.bits = huffman_encoder::code_lengths(c.hist, c.len);
                    c.n = b.n;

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

            // Writes the analysed block (`*cur`) to `dst`.
            void write_block(std::vector<uint8_t>& dst)
            {
                const streams& st = *cur;

                // the format's streams, in order
                const uint32_t id[stream_cnt] = {
                    c_cmd, st.sub ? c_lit_sub : c_lit, c_o1, c_o2l, c_o2h, c_o3l, c_o3m, c_o3h, c_f1, c_f2};

                // bit s of `coded` = stream s is Huffman coded
                uint64_t size = block_header_size;
                uint32_t coded = 0;
                for (uint32_t s = 0; s < stream_cnt; ++s)
                {
                    const stream_code& c = st.code[id[s]];
                    size += c.size;
                    if (c.huffman)
                        size += coded_size_bytes, coded |= uint32_t(1) << s;
                }

                dst.resize(size + huffman_encoder::write_slack);
                uint8_t* out = dst.data();
                auto put = [&](uint64_t v, uint64_t bytes)
                {
                    for (uint64_t b = 0; b < bytes; ++b)
                        *out++ = uint8_t(v >> (8 * b));
                };

                // [mode][cmd_cnt][lit_cnt][o1_cnt][o2_cnt][o3_cnt][coded][size per coded stream]
                put(st.sub ? mode_sub : mode_vanilla, 1);
                put(st.cmd.n, cnt_bytes), put(st.lit[0].n, cnt_bytes);
                put(st.o1.n, cnt_bytes), put(st.o2[0].n, cnt_bytes), put(st.o3[0].n, cnt_bytes);
                put(coded, 2);
                for (uint32_t s = 0; s < stream_cnt; ++s)
                    if (st.code[id[s]].huffman)
                        put(st.code[id[s]].size, coded_size_bytes);

                // [streams]
                for (uint32_t s = 0; s < stream_cnt; ++s)
                {
                    const byte_stream& b = st.coded_stream(id[s]);
                    const stream_code& c = st.code[id[s]];
                    if (c.huffman)
                    {
                        out += huffman_encoder::write_table(out, c.len);
                        out += huffman_encoder::write_streams(out, b.v.data(), b.n, c.len);
                    }
                    else
                        memcpy(out, b.v.data(), b.n), out += b.n;
                }

                dst.resize(size);
            }

            // Codes the block `v[0, len)` using LZ instructions from `tokens` into `out`.
            // Returns the coded block's end (in the destination array).
            // Writes at most `len + 1` bytes.
            uint8_t* finish(const uint8_t* v, uint32_t len, uint8_t* out)
            {
                // Turn LZ instructions into the LZ-coded streams.
                // `end_rep_dis` = the repeat distance after processing all these tokens.
                uint32_t end_rep_dis = rep_dis;
                emit(v, end_rep_dis);

                // Compute statistics on this block
                analyse();

                // Turn the LZ-coded streams into a final (possibly partially huffman) coded candidate in `wbuf`
                wbuf.clear();
                write_block(wbuf);

                // this block's streams are what the next block's prices are made from (even if the block ends up stored)
                std::swap(cur, prev);
                have_prices = true;

                // If encoding the block doesn't save enough space, we just store it raw to at least be able to decode fast.
                // Stored block: [mode_stored][raw bytes].
                if (wbuf.size() >= uint64_t(len) + 1 or
                    double(len) + 1 - double(wbuf.size()) < store_gain * double(len))
                {
                    // note that `rep_dis` remains unchanged here, we're not using any commands!!!
                    *out++ = mode_stored;
                    memcpy(out, v, len);
                    return out + len;
                }

                memcpy(out, wbuf.data(), wbuf.size());
                rep_dis = end_rep_dis;
                return out + wbuf.size();
            }
        };
    } // namespace block_coder
} // namespace misa77
