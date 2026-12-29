// ax_fast_enc.h - encoder of the FAST profile (ACEPX2 header version 3; format and decoder in ax_fast.h,
// specification in docs/FORMAT_FAST.md). Written from the format, not from any other codec's code (#F1, 25-27.10.2026;
// prior art recorded in research/fastblk/PRIOR_ART_axf_vs_misa77.md). One independent block = one token array, one
// extension stream, one literal run; no entropy stage. The level sets the minimum match length and the parse:
//
//   level  min_match  parse                         (silesia, ace-core, research/fastblk/d1-lzbench-2026-10-26.md)
//     1       16      sparse probe (HW-ENC2)         61.2 %, the fastest decode; ~480 MB/s on one core (ace-core)
//     2       12      greedy + lazy                   54.1 %
//     3        8      greedy + lazy                   45.0 %
//     4        5      greedy + lazy                   40.7 %
//     5       16      optimal parse, depth 512        55.4 %  (encoder ~25x slower than 1-4)
//     6       12      optimal parse                   48.9 %
//     7        8      optimal parse                   41.8 %
//     8        5      optimal parse                   39.2 %
//     9        5      optimal + distance tiers        42.5 %  (FASTP4, 2.8.x: enc_p4 below; matches <= 32 B, decoder A)
//    10       16      PARSE-1 optimal, lambda 14      57.7 %  (enc_parse1 below; level 1's format and decoder, fewer tokens)
//   (fast level 10 is the library's public level 10, ax_fast_glue.h; a level-3 counterpart was measured and not taken, 11.12)
//
// Level 1 uses enc_sparse (below): probes every 3 bytes, table positions every 2nd (coprime strides), backward extension;
// results/hwenc2-2026-10-28-8201fb2.log: silesia 61.21 % at 482 MB/s against the greedy + lazy parse's 61.35 % at 25.8 MB/s,
// decode 11138 against 11011 MB/s. Levels 2-4 keep the greedy + lazy parse.
// A larger minimum match means fewer tokens per MiB and a faster decode at a lower ratio. The optimal parse prices a
// parse as literal bytes + 4 bytes per token + LAMBDA per token (the decode cost of a token in bytes) and so trades
// size for fewer tokens; it is a different point on the same axis, not a better encoder of the same stream.
#pragma once
#include "ax_fast.h"
#if defined(AX_BWT)
#include "libsais.h"   // FASTOPT: suffix array for enc_parse1 (level 10)
#include <memory>
#endif
#include <cstdint>
#include <cstring>
#include <vector>
#include <atomic>
#include <algorithm>

namespace axf {

enum : uint32_t { LL_EXT = 63, ML_EXT = 63, D_MAX = (1u << 20) - 1, WIN = AXF_BLOCK_MAX };
static const double LAMBDA = 2.0;        // optimal parse: decode cost of a token, in bytes
static const int    DEPTH_GREEDY = 64, DEPTH_OPT = 512;

struct Params { uint32_t mm = 0; int depth = 0; bool lazy = false, optimal = false, p4 = false, p1 = false; double lambda = 0; uint32_t split = 0; };
// fast-profile level 1..11 -> parameters; 0 = unknown level. Level 9 (FASTP4) = the level-8 parse re-solved by enc_p4.
// Level 10 (PARSE-1, TRINITY 11.12.2026): enc_parse1 with level 1's minimum match, lambda 14 and split as chosen on DEV-2 before
// silesia (xqbpb parse1/CHOICE_L1.md). The same parse at level 3's minimum match was not taken (word of Yakiv 11.12: lambda 3
// decoded slower than level 3; lambda 5 was chosen on silesia and on DEV-2 + HOLD-2 wrote more than level 3).
static inline bool level_params(int level, Params& p) {
    static const uint32_t MM[10] = {16, 12, 8, 5, 16, 12, 8, 5, 5, 16};
    if (level < 1 || level > 10) return false;
#if !defined(AX_BWT)
    if (level == 10) return false;   // level 10 finds its matches with libsais: a build without it refuses the level (as level 22), never a
                                     // different encoder - the archive bytes of a level are the same in every build (word of Yakiv 12.12)
#endif
    // 9 keeps optimal = true: enc_p4 runs opt_parse at its depth (512); 5..8 only would drop 9 to depth 64 (G1(c) caught it, 11.12)
    p.mm = MM[level - 1]; p.optimal = level >= 5 && level <= 9; p.lazy = true; p.p4 = level == 9; p.p1 = level == 10;
    p.depth = (p.optimal || p.p1) ? DEPTH_OPT : DEPTH_GREEDY;
    p.lambda = level == 10 ? 14.0 : LAMBDA; p.split = level == 10 ? 2 * AXF_COPY : 0;
    return true;
}
// bytes a block of n input bytes can take in the worst case. Every token carries a match of at least mm >= 4 bytes, so
// 4 T <= M (the matched bytes); the extensions are at most L/255 + L/63 (literal runs of 63 or more) + M/255 + M/65
// (escaped matches of 65 or more); with L + M = n the block is below 76 + 1.02 n. n/32 covers it for every mm.
static inline size_t enc_bound(size_t n, uint32_t mm) {
    (void)mm;
    return AXF_BHDR + AXF_PAD + n + n / 32 + 16;
}

struct P4Choices { uint32_t d[3]; uint8_t l[3]; };            // enc_p4: the best match per distance tier at one position
struct P4Score { int32_t cost, work, end; };
struct P4Move { int32_t previous, start, distance; };
struct Enc { std::vector<uint32_t> head, chain; std::vector<uint32_t> bl, bd; std::vector<double> price; std::vector<uint32_t> from, mlen, mdist;
             std::vector<uint32_t> stab, stok; std::vector<uint8_t> slit, sext; std::vector<uint8_t> out;
             std::vector<uint32_t> ms, ml, md;                                      // the optimal parse, last match first
             std::vector<P4Choices> pch; std::vector<int32_t> phead, plink; std::vector<P4Score> pcost; std::vector<P4Move> ptrace; };

// little-endian on every host (axf_le32/64 in ax_fast.h): the hash keys, the 8-byte XOR compares (ctz counts matching
// bytes from the lower address, clz from the higher one) and every written field give the same archive bytes on
// big-endian hosts as on little-endian ones (2.6.1, lzbench #357)
static inline uint32_t rd32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return axf_le32(v); }
static inline uint64_t rd64(const uint8_t* p) { uint64_t v; memcpy(&v, p, 8); return axf_le64(v); }
static inline void wr32(uint8_t* p, uint32_t v) { v = axf_le32(v); memcpy(p, &v, 4); }
static inline void wr64(uint8_t* p, uint64_t v) { v = axf_le64(v); memcpy(p, &v, 8); }
// k tokens as little-endian u32 (one memcpy on little-endian hosts)
static inline void wrtok(uint8_t* p, const uint32_t* t, size_t k) {
#ifdef AXF_BIG_ENDIAN
    for (size_t i = 0; i < k; i++) wr32(p + 4 * i, t[i]);
#else
    if (k) memcpy(p, t, 4 * k);
#endif
}
static inline void cpyn(uint8_t* d, const void* s, size_t k) { if (k) memcpy(d, s, k); }
static inline uint32_t ctz64(uint64_t x) {
#if defined(__GNUC__)
    return (uint32_t)__builtin_ctzll(x);
#else
    uint32_t n = 0; while (!(x & 1)) { x >>= 1; n++; } return n;
#endif
}
static inline uint32_t clz64(uint64_t x) {
#if defined(__GNUC__)
    return (uint32_t)__builtin_clzll(x);
#else
    uint32_t n = 0; while (!(x >> 63)) { x <<= 1; n++; } return n;
#endif
}
// length of the match between in+a and in+b, at least 4 (the hash matched), at most lim
static inline uint32_t match_len(const uint8_t* in, uint32_t a, uint32_t b, uint32_t lim) {
    uint32_t l = 4;
    while (l + 8 <= lim) { const uint64_t x = rd64(in + a + l) ^ rd64(in + b + l); if (x) { l += ctz64(x) >> 3; break; } l += 8; }
    return l > lim ? lim : l;
}

struct Out {
    std::vector<uint32_t> tok; std::vector<uint8_t> ext, lit;
    void leb(uint32_t r) { while (r >= 255) { ext.push_back(255); r -= 255; } ext.push_back((uint8_t)r); }
    // one token: ll literals then a match of ml bytes at distance d (>= AXF_MIN_DIST); matches above AXF_COPY use the escape
    void put(uint32_t ll, uint32_t ml, uint32_t d, uint32_t mm) {
        uint32_t llf = ll; if (ll >= LL_EXT) { llf = LL_EXT; leb(ll - LL_EXT); }
        uint32_t mlf; if (ml <= AXF_COPY) mlf = ml - mm; else { mlf = ML_EXT; leb(ml - AXF_COPY - 1); }
        tok.push_back(llf | mlf << 6 | (d - AXF_MIN_DIST) << 12);
    }
    size_t write(uint8_t* out, uint32_t tail) const {
        uint8_t* p = out; wr32(p, (uint32_t)tok.size()); wr32(p + 4, (uint32_t)ext.size()); wr32(p + 8, tail); p += AXF_BHDR;
        wrtok(p, tok.data(), tok.size()); p += tok.size() * 4; cpyn(p, ext.data(), ext.size()); p += ext.size();
        cpyn(p, lit.data(), lit.size()); p += lit.size();
        memset(p, 0, AXF_PAD); p += AXF_PAD;
        return (size_t)(p - out);
    }
};

// greedy / lazy parse: hash head + chain, the longest match among `depth` candidates, a longer match one byte later wins
static size_t enc_greedy(const uint8_t* in, uint32_t n, uint8_t* out, const Params& P, Enc& e, Out& o) {
    const uint32_t HB = 15, HN = 1u << HB, mm = P.mm; e.head.assign(HN, 0xffffffffu); e.chain.assign(n + 1, 0xffffffffu);
    auto H = [&](uint32_t p) { return (rd32(in + p) * 0x9E3779B1u) >> (32 - HB); };
    auto longest = [&](uint32_t pos, uint32_t& bd) {
        uint32_t cand = e.head[H(pos)], best = 0; int dep = P.depth; const uint32_t lim = n - pos - 8;
        while (cand != 0xffffffffu && dep-- > 0) {
            const uint32_t d = pos - cand;
            if (d > D_MAX + AXF_MIN_DIST || d > WIN) break;
            if (d >= AXF_MIN_DIST && rd32(in + cand) == rd32(in + pos)) {
                const uint32_t l = match_len(in, pos, cand, lim);
                if (l > best) { best = l; bd = d; if (l >= 512) break; }
            }
            cand = e.chain[cand];
        }
        return best;
    };
    uint32_t pos = 0, anchor = 0;
    // GEMFIX-1 C1: the lazy probe's result at pos + 1 is the next step's search when inserting pos cannot reach it - pos enters
    // only the chain of H(pos), so a different H(pos + 1) walks the same candidates (the same bytes); an equal hash searches again
    uint32_t carry = 0, carry_d = 0; bool have = false;
    while (pos + 12 < n) {
        const uint32_t h = H(pos); uint32_t bd = 0, best;
        if (have) { best = carry; bd = carry_d; have = false; } else best = longest(pos, bd);
        if (best >= mm && P.lazy && pos + 13 < n) {
            uint32_t b2d = 0; const uint32_t b2 = longest(pos + 1, b2d);
            if (b2 > best + 1) {
                e.chain[pos] = e.head[h]; e.head[h] = pos;
                if (H(pos + 1) != h) { carry = b2; carry_d = b2d; have = true; }
                pos++; continue;
            }
        }
        if (best >= mm) {
            o.lit.insert(o.lit.end(), in + anchor, in + pos);
            // a match longer than AXF_COPY is one escaped token (the decoder copies it in 64-byte steps)
            o.put(pos - anchor, best, bd, mm);
            for (uint32_t p = pos; p < pos + best && p + 12 < n; p++) { const uint32_t hh = H(p); e.chain[p] = e.head[hh]; e.head[hh] = p; }
            pos += best; anchor = pos;
        } else { e.chain[pos] = e.head[h]; e.head[h] = pos; pos += 1 + ((pos - anchor) >> 6); }   // skip faster in incompressible runs
    }
    o.lit.insert(o.lit.end(), in + anchor, in + n);
    return o.write(out, n - anchor);
}


// sparse parse (level 1, min match 16; HW-ENC2, research in research/fastblk/enc2.cpp): an 8-byte hash key, one slot per
// hash. Positions == 0 mod SB enter the table, probes land every SA bytes (SA, SB coprime), so a match spanning enough probes
// is found at some probe; it is then extended backward to its true start. A candidate closer than AXF_MIN_DIST is lifted to
// the first legal multiple of its distance (same bytes on a run of that period) and verified. Matches of 8..15 bytes at the
// probe that reach the minimum after the backward extension are taken. A match of 65..128 bytes goes out as tokens of at
// most 64 bytes (same distance), which the decoder runs on its branch-free path. Inside a match every 8th table position
// and the one 2 bytes before its end are inserted. Misses step SA + (bytes since the last match >> 8). Output in place: tokens,
// extensions and literals into per-worker arrays (literals by 32-byte copies while 32 bytes of input remain).
static size_t enc_sparse(const uint8_t* in, uint32_t n, uint8_t* out, const Params& P, Enc& e) {
    enum : uint32_t { HB = 17, SA = 3, SB = 2, INS = 8, SKIP = 8, SPLIT = 128 };   // SPLIT: DEC2/DEC4, results/zen5-2026-10-28.log
    const uint32_t mm = P.mm;
    e.stab.assign((1u << HB) + 1, 0u);   // + 1: a slot that takes the inserts with nowhere to go
    if (e.stok.size() < n / 8 + 16) e.stok.resize(n / 8 + 16);
    if (e.slit.size() < (size_t)n + 64) e.slit.resize((size_t)n + 64); if (e.sext.size() < n / 16 + 64) e.sext.resize(n / 16 + 64);
    uint32_t* T = e.stab.data(); uint32_t* TK = e.stok.data(); uint8_t* E = e.sext.data(); uint8_t* L = e.slit.data();
    uint32_t nt = 0, ne = 0; size_t nl = 0;
    auto H = [](const uint8_t* p) { return (uint32_t)((rd64(p) * 0x9E3779B185EBCA87ull) >> (64 - HB)); };
    auto leb = [&](uint32_t r) { while (r >= 255) { E[ne++] = 255; r -= 255; } E[ne++] = (uint8_t)r; };
    uint32_t pos = 0, anchor = 0, ip = 0;
    if (n >= 80) {
        const uint32_t last = n - 16;
        while (pos < last) {
            {   // table positions behind the probe: 0, 1 or 2 per step of SA = 3, written without a branch (a position at or
                // past the probe goes to the spare slot DUMMY); a longer gap (skip in a literal run) takes the loop
                const uint32_t a = ip, b = ip + SB, DUMMY = 1u << HB;
                T[a < pos ? H(in + a) : DUMMY] = a; T[b < pos ? H(in + b) : DUMMY] = b;
                ip += a < pos ? (b < pos ? 2 * SB : SB) : 0;
                for (; ip < pos; ip += SB) T[H(in + ip)] = ip;
            }
            // every slot holds a position (0 until written): no empty test, the key compare decides
            uint32_t c = T[H(in + pos)];
            uint32_t len = 0, d = 0;
            {
                const uint64_t k = rd64(in + pos);
                if (((rd64(in + c) ^ k) | ((rd64(in + c + 8) ^ rd64(in + pos + 8)) & 0xffffull)) == 0 && c < pos) {
                    d = pos - c;
                    if (d < AXF_MIN_DIST) { d *= (AXF_MIN_DIST + d - 1) / d; if (d <= pos && rd64(in + pos - d) == k) c = pos - d; else d = 0; }
                    if (d) {
                        const uint32_t lim = n - pos; uint32_t l = 8;
                        for (;;) { if (l + 8 > lim) { while (l < lim && in[c + l] == in[pos + l]) l++; break; }
                                   const uint64_t x = rd64(in + c + l) ^ rd64(in + pos + l); if (x) { l += ctz64(x) >> 3; break; } l += 8; }
                        len = l;
                    }
                }
            }
            if (!len) { pos += SA + ((pos - anchor) >> SKIP); continue; }
            const uint32_t probe = pos;
            {   // backward extension inside [anchor, pos), 8 bytes per step
                uint32_t room = pos - anchor; if (room > pos - d) room = pos - d;
                while (room >= 8) { const uint64_t x = rd64(in + pos - 8) ^ rd64(in + pos - 8 - d);
                    if (x) { const uint32_t k = clz64(x) >> 3; pos -= k; len += k; room = 0; break; } pos -= 8; len += 8; room -= 8; }
                if (room && pos >= d + 8) {   // the last < 8 bytes in one compare, clamped to the room
                    const uint64_t x = rd64(in + pos - 8) ^ rd64(in + pos - 8 - d); uint32_t k = x ? clz64(x) >> 3 : 8; if (k > room) k = room;
                    pos -= k; len += k;
                } else while (room && in[pos - 1] == in[pos - 1 - d]) { pos--; len++; room--; }
            }
            if (len < mm) { pos = probe + SA + ((probe - anchor) >> SKIP); continue; }
            const uint32_t ll = pos - anchor;
            if (pos + 32 <= n) { for (uint32_t i = 0; i < ll; i += 32) memcpy(L + nl + i, in + anchor + i, 32); } else cpyn(L + nl, in + anchor, ll);
            nl += ll;
            uint32_t llf = ll; if (ll >= LL_EXT) { llf = LL_EXT; leb(ll - LL_EXT); }
            {   // a match up to SPLIT bytes goes out as pieces of <= AXF_COPY (each >= mm, same distance, no literals): the decoder
                // runs them on its branch-free path instead of the escape; longer matches keep one escaped token
                uint32_t rest = len, first = 1;
                if (rest > AXF_COPY && rest <= SPLIT)
                    while (rest > AXF_COPY) { const uint32_t piece = rest - AXF_COPY < mm ? rest - mm : AXF_COPY;
                        TK[nt++] = (first ? llf : 0u) | (piece - mm) << 6 | (d - AXF_MIN_DIST) << 12; first = 0; rest -= piece; }
                uint32_t mlf; if (rest <= AXF_COPY) mlf = rest - mm; else { mlf = ML_EXT; leb(rest - AXF_COPY - 1); }
                TK[nt++] = (first ? llf : 0u) | mlf << 6 | (d - AXF_MIN_DIST) << 12;
            }
            const uint32_t end = pos + len;
            if (ip < end) { for (; ip + 8 < end && ip < last; ip += SB * INS) T[H(in + ip)] = ip; ip = end + ((SB - end % SB) % SB); }
            if (end - 2 < last) T[H(in + end - 2)] = end - 2;
            pos = end; anchor = end;
        }
    }
    cpyn(L + nl, in + anchor, n - anchor); nl += n - anchor;
    uint8_t* p = out; wr32(p, nt); wr32(p + 4, ne); wr32(p + 8, n - anchor); p += AXF_BHDR;
    wrtok(p, TK, nt); p += (size_t)nt * 4; cpyn(p, E, ne); p += ne; cpyn(p, L, nl); p += nl;
    memset(p, 0, AXF_PAD); p += AXF_PAD;
    return (size_t)(p - out);
}

// optimal parse: the longest match at every position (depth DEPTH_OPT), then a forward DP over the block; the matches go
// to e.ms / e.ml / e.md (start, length, distance), last match first
static void opt_parse(const uint8_t* in, uint32_t n, const Params& P, Enc& e) {
    const uint32_t HB = 16, HN = 1u << HB, mm = P.mm; e.head.assign(HN, 0xffffffffu); e.chain.assign(n + 1, 0xffffffffu);
    auto H = [&](uint32_t p) { return (rd32(in + p) * 0x9E3779B1u) >> (32 - HB); };
    e.bl.assign(n + 1, 0); e.bd.assign(n + 1, 0);
    const uint32_t lastp = n > 12 ? n - 12 : 0, LONG = 4096, NICE = 256;   // NICE: a match this long ends the chain walk
    for (uint32_t pos = 0; pos < lastp; pos++) {
        const uint32_t h = H(pos); uint32_t cand = e.head[h], best = 0, bdist = 0; int dep = P.depth; const uint32_t lim = n - pos - 8;
        while (cand != 0xffffffffu && dep-- > 0) {
            const uint32_t d = pos - cand; if (d > D_MAX + AXF_MIN_DIST || d > WIN) break;
            if (d >= AXF_MIN_DIST && rd32(in + cand) == rd32(in + pos)) {
                const uint32_t l = match_len(in, pos, cand, lim);
                if (l > best) { best = l; bdist = d; if (l >= NICE) break; }   // long enough: stop the walk (short periods made every candidate run to LONG)
            }
            cand = e.chain[cand];
        }
        e.chain[pos] = e.head[h]; e.head[h] = pos;
        if (best >= mm) { e.bl[pos] = best; e.bd[pos] = bdist; }
        if (best >= LONG) {   // a long run: the positions inside it match the same source with the remaining length (no search, linear time)
            const uint32_t skip = best - LONG;
            for (uint32_t k = 1; k <= skip && pos + k < lastp; k++) { e.bl[pos + k] = best - k; e.bd[pos + k] = bdist; }
            pos += skip;
        }
    }
    const double TOKB = 4.0;
    e.price.assign(n + 1, 1e300); e.from.assign(n + 1, 0); e.mlen.assign(n + 1, 0); e.mdist.assign(n + 1, 0);
    e.price[0] = 0;
    for (uint32_t i = 0; i < n; i++) {
        const double pi = e.price[i];
        if (pi + 1.0 < e.price[i + 1]) { e.price[i + 1] = pi + 1.0; e.from[i + 1] = i; e.mlen[i + 1] = 0; }
        const uint32_t L = e.bl[i]; if (!L) continue;
        const double c = pi + TOKB + LAMBDA;
        const uint32_t top = L < AXF_COPY ? L : AXF_COPY;
        for (uint32_t l = mm; l <= top; l++) { const uint32_t j = i + l; if (c < e.price[j]) { e.price[j] = c; e.from[j] = i; e.mlen[j] = l; e.mdist[j] = e.bd[i]; } }
        if (L > AXF_COPY) { const uint32_t j = i + L; if (c < e.price[j]) { e.price[j] = c; e.from[j] = i; e.mlen[j] = L; e.mdist[j] = e.bd[i]; } }
    }
    std::vector<uint32_t>& ms = e.ms; std::vector<uint32_t>& ml = e.ml; std::vector<uint32_t>& md = e.md;
    ms.clear(); ml.clear(); md.clear();
    for (uint32_t j = n; j > 0; ) { const uint32_t i = e.from[j]; if (e.mlen[j]) { ms.push_back(i); ml.push_back(e.mlen[j]); md.push_back(e.mdist[j]); } j = i; }
}
static size_t enc_optimal(const uint8_t* in, uint32_t n, uint8_t* out, const Params& P, Enc& e, Out& o) {
    const uint32_t mm = P.mm;
    opt_parse(in, n, P, e);
    const std::vector<uint32_t>& ms = e.ms; const std::vector<uint32_t>& ml = e.ml; const std::vector<uint32_t>& md = e.md;
    o.tok.reserve(ms.size());
    uint32_t anchor = 0;
    for (size_t k = ms.size(); k-- > 0; ) {
        const uint32_t st = ms[k], l = ml[k], d = md[k];
        o.lit.insert(o.lit.end(), in + anchor, in + st);
        o.put(st - anchor, l, d, mm); anchor = st + l;
    }
    o.lit.insert(o.lit.end(), in + anchor, in + n);
    return o.write(out, n - anchor);
}

// ---- level 9 (FASTP4, 2.8.x): the level-8 parse, re-solved with distance tiers ---------------------------------------
// Port of the HW prototype (hw-apex-bench codex/fast2-step10 a55c472, fast2-step5 reparse.py --cap-only, step6 optimal.cpp,
// step9 reparse_source.py, step10 distance_source.py + distance_choices.h; HW-FAST2-11: silesia 42.474 %, D at par with
// misa77 3). Same format and decoder as levels 1-8 (min match 5); only the parse differs:
//  1. the level-8 optimal parse (opt_parse); every match is cut into pieces of at most 32 bytes (a rest below 5 bytes takes
//     5 - rest bytes from the last full piece), so each position inside a piece offers (piece end - position, distance);
//  2. every position p >= 64 also probes a hash chain (19-bit hash of 5 bytes, 8 candidates, sources at least 64 back,
//     matches at most 32 bytes) and keeps the longest match of each distance tier: <= 32 KiB, <= 256 KiB, farther;
//  3. a forward DP prices a parse as 4 x stored bytes + W x branch units + PEN x tier per match (W = 4, PEN = 4): one unit
//     per token, one more for a literal run of 17..32 bytes, two for 33..62, three for >= 63 (an extension). Ties: fewer
//     units, then the later end. The parse is written as v3 tokens (matches <= 32 bytes: never an escaped length).
enum : int { P4_MM = 5, P4_MAX = 32, P4_SCALE = 4, P4_W = 4, P4_PEN = 4, P4_INF = 1 << 29, P4_PERIOD = 255, P4_HB = 19, P4_PROBES = 8 };
static inline int p4_tier(uint32_t d) { return (d > (32u << 10)) + (d > (256u << 10)); }
static inline void p4_add(P4Choices& c, uint32_t len, uint32_t d) {
    if (len < (uint32_t)P4_MM) return;
    const int t = p4_tier(d);
    if (len > c.l[t] || (len == c.l[t] && d < c.d[t])) { c.l[t] = (uint8_t)len; c.d[t] = d; }
}
static inline bool p4_better(const P4Score& a, const P4Score& b) {
    if (a.cost != b.cost) return a.cost < b.cost;
    if (a.work != b.work) return a.work < b.work;
    return a.end > b.end;
}
static inline P4Score p4_best(const P4Score& a, const P4Score& b) { return p4_better(a, b) ? a : b; }
static inline P4Score p4_shift(const P4Score& s, int cost, int work = 0) { return s.end < 0 ? s : P4Score{s.cost + cost, s.work + work, s.end}; }
static const P4Score P4_NONE = {P4_INF, P4_INF, -1};
// monotone window of the best start for a literal run in a length range (at most 31 live entries; ring of 64)
struct P4Window {
    P4Score q[64]; unsigned h = 0, t = 0;
    void extend(const P4Score& s, int first) {
        if (s.end >= 0) { while (t != h && p4_better(s, q[(t - 1) & 63])) t--; q[t++ & 63] = s; }
        while (t != h && q[h & 63].end < first) h++;
    }
    P4Score minimum() const { return t == h ? P4_NONE : q[h & 63]; }
};
// literal runs of >= 63 bytes: the best start per (end mod 255), a segment tree over the 255 remainders
struct P4Rem {
    P4Score tree[512];
    P4Rem() { for (auto& x : tree) x = P4_NONE; }
    void add(const P4Score& s) {
        if (s.end < 0) return;
        int node = 256 + s.end % P4_PERIOD;
        if (!p4_better(s, tree[node])) return;
        tree[node] = s;
        while ((node /= 2) > 0) tree[node] = p4_best(tree[2 * node], tree[2 * node + 1]);
    }
    P4Score minimum(int first, int stop) const {
        P4Score s = P4_NONE;
        for (first += 256, stop += 256; first < stop; first /= 2, stop /= 2) {
            if (first % 2) s = p4_best(s, tree[first++]);
            if (stop % 2) s = p4_best(s, tree[--stop]);
        }
        return s;
    }
};
static size_t enc_p4(const uint8_t* in, uint32_t n32, uint8_t* out, const Params& P, Enc& e) {
    const int n = (int)n32;
    opt_parse(in, n32, P, e);
    // 1. the capped stock matches
    P4Choices zero; memset(&zero, 0, sizeof zero);
    e.pch.assign((size_t)n + 1, zero); P4Choices* C = e.pch.data();
    {   for (size_t k = e.ms.size(); k-- > 0; ) {
            const int st = (int)e.ms[k], len = (int)e.ml[k]; const uint32_t d = e.md[k];
            int q = st;
            const int full = len > P4_MAX ? len / P4_MAX : 0, rest = len > P4_MAX ? len % P4_MAX : len;
            auto piece = [&](int c) { for (int j = 0; j + P4_MM <= c; j++) p4_add(C[q + j], (uint32_t)(c - j), d); q += c; };
            if (len <= P4_MAX) piece(len);
            else if (rest > 0 && rest < P4_MM) { for (int f = 0; f < full - 1; f++) piece(P4_MAX); piece(P4_MAX - (P4_MM - rest)); piece(P4_MM); }
            else { for (int f = 0; f < full; f++) piece(P4_MAX); if (rest) piece(rest); }
        }
    }
    // 2. hash-chain probes, sources inserted 64 bytes behind the probe
    e.phead.assign((size_t)1 << P4_HB, -1); e.plink.assign((size_t)n + 1, -1);
    int32_t* head = e.phead.data(); int32_t* link = e.plink.data();
    auto hash = [&](int p) { const uint64_t key = (uint64_t)rd32(in + p) | ((uint64_t)in[p + 4] << 32);
                             return (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> (64 - P4_HB)); };
    for (int p = 64; p + P4_MM <= n; ++p) {
        P4Choices& c = C[p];
        const uint32_t ins = hash(p - 64); link[p - 64] = head[ins]; head[ins] = p - 64;
        const int lim = std::min<int>(P4_MAX, n - p);
        for (int q = head[hash(p)], probes = 0; q >= 0 && probes < P4_PROBES; q = link[q], ++probes) {
            const uint32_t d = (uint32_t)(p - q);
            // the chain runs in ascending distance: once the nearest tier holds a match of the limit, the rest are dominated
            if (c.l[0] == (uint32_t)lim && c.d[0] <= d) break;
            int l = 0;
            for (; l + 8 <= lim; l += 8) { const uint64_t x = rd64(in + p + l) ^ rd64(in + q + l); if (x) { l += (int)(ctz64(x) >> 3); goto done; } }
            while (l < lim && in[p + l] == in[q + l]) ++l;
        done:
            p4_add(c, (uint32_t)l, d);
        }
    }
    // 3. the DP
    e.pcost.assign((size_t)n + 1, P4_NONE); e.ptrace.assign((size_t)n + 1, P4Move{0, 0, 0});
    P4Score* cost = e.pcost.data(); P4Move* trace = e.ptrace.data();
    cost[0] = P4Score{0, 0, 0};
    P4Window shortw, mediumw, widew; P4Rem longr; P4Score total = P4_NONE;
    for (int p = 0; p <= n; ++p) {
        total = p4_best(total, p4_shift(cost[p], P4_SCALE * (n - p)));
        shortw.extend(p4_shift(cost[p], -P4_SCALE * p), p - 16);
        if (p >= 17) { const int end = p - 17; mediumw.extend(p4_shift(cost[end], -P4_SCALE * end), p - 32); }
        if (p >= 33) { const int end = p - 33; widew.extend(p4_shift(cost[end], -P4_SCALE * end), p - 62); }
        if (p >= 63) { const int end = p - 63; longr.add(p4_shift(cost[end], -P4_SCALE * (end + end / P4_PERIOD))); }
        if (p == n) continue;
        const P4Choices& c = C[p];
        if (c.l[0] < P4_MM && c.l[1] < P4_MM && c.l[2] < P4_MM) continue;
        P4Score from = p4_best(shortw.minimum(), p4_shift(mediumw.minimum(), P4_W, 1));
        from = p4_best(from, p4_shift(widew.minimum(), 2 * P4_W, 2));
        if (p >= 63) {   // literal extension bytes = 1 + floor((p - previous - 63) / 255)
            const int split = (p - 63) % P4_PERIOD + 1;
            const P4Score lr = p4_best(longr.minimum(0, split), p4_shift(longr.minimum(split, P4_PERIOD), -P4_SCALE));
            from = p4_best(from, p4_shift(lr, P4_SCALE * (1 + (p - 63) / P4_PERIOD) + 3 * P4_W, 3));
        }
        if (from.end < 0) continue;   // cannot happen: the start of the block is always reachable
        const P4Score tok = p4_shift(from, P4_SCALE * (p + 4) + P4_W, 1);
        int covered = P4_MM - 1;
        for (int t = 0; t < 3; ++t) {
            const int len = c.l[t];
            for (int l = covered + 1; l <= len; ++l) {
                const int end = p + l; const P4Score cand{tok.cost + P4_PEN * t, tok.work, end};
                if (!p4_better(cand, cost[end])) continue;
                cost[end] = cand; trace[end] = P4Move{from.end, p, (int32_t)c.d[t]};
            }
            covered = std::max(covered, len);
        }
    }
    // 4. the block: walk back from the best end, then write the tokens in order
    std::vector<uint32_t>& stk = e.ms; stk.clear();
    for (int end = total.end; end > 0; end = trace[end].previous) stk.push_back((uint32_t)end);
    Out o; o.tok.reserve(stk.size()); o.lit.reserve(n32);
    for (size_t k = stk.size(); k-- > 0; ) {
        const P4Move& m = trace[stk[k]];
        o.lit.insert(o.lit.end(), in + m.previous, in + m.start);
        o.put((uint32_t)(m.start - m.previous), stk[k] - (uint32_t)m.start, (uint32_t)m.distance, P4_MM);
    }
    const int last = total.end < 0 ? 0 : total.end;
    o.lit.insert(o.lit.end(), in + last, in + n);
    return o.write(out, (uint32_t)(n - last));
}

// PARSE-1 (fast levels 10, 11; TRINITY-PARSE-1, xqbpb parse1/axfopt.cpp 8de7711 - the same owner; written here for this
// header, same bytes): opt_parse's match finder with the match length read to its last byte, then a forward DP whose price
// is the block's real size plus lambda per token - a literal costs 1 byte and 1 more where its run reaches 63 + 255 k (the
// run's extension), a token 4 bytes + lambda, an escaped match its extension bytes. Matches of AXF_COPY+1 .. P.split bytes
// are written as two tokens of <= AXF_COPY (same distance, the second without literals), as level 1's encoder writes them, so
// the decoder keeps its branch-free path; they are priced as two tokens. Every token still carries >= mm bytes.
#if defined(AX_BWT)   // level 10 (enc_parse1) needs libsais: without AX_BWT it is refused in level_params, never encoded another way
static inline uint32_t match_len_full(const uint8_t* in, uint32_t a, uint32_t b, uint32_t lim) {
    uint32_t l = 4;
    while (l + 8 <= lim) { const uint64_t x = rd64(in + a + l) ^ rd64(in + b + l); if (x) return l + (ctz64(x) >> 3); l += 8; }
    while (l < lim && in[a + l] == in[b + l]) l++;
    return l > lim ? lim : l;
}
static size_t enc_parse1(const uint8_t* in, uint32_t n, uint8_t* out, const Params& P, Enc& e) {
    const uint32_t mm = P.mm, COPY = AXF_COPY, SPLIT = P.split; const double lambda = P.lambda;
    e.bl.assign(n + 1, 0); e.bd.assign(n + 1, 0);
    const uint32_t lastp = n > 12 ? n - 12 : 0, LONG = 4096;
    // FASTOPT (TRINITY-FASTOPT-1 / DENSEL-2, 12.12.2026): the longest earlier match of every position from a suffix array of the block
    // (libsais, already linked for level 22) - the nearest earlier neighbours in suffix order on both sides (PSV / NSV), measured to
    // the last byte; a distance below AXF_MIN_DIST is lifted to its first multiple >= AXF_MIN_DIST (a run of that period). Replaces the
    // hash chain of depth 512 (98.6 % of the time): same DP, same format; archives differ (the exact longest match), mostly smaller.
    if (lastp) {
        std::vector<int32_t> sa(n), stk; stk.reserve(1024);
        std::unique_ptr<int32_t[]> c1(new int32_t[n]), c2(new int32_t[n]);   // every entry written below (no fill pass)
        // libsais fails only when it cannot allocate: that is an error of the call (ACEAPEX_ERR_MEMORY through the pool's bad_alloc
        // path), never an all-literal block - the archive bytes must not depend on memory (word of Yakiv 12.12)
        if (libsais(in, sa.data(), (int32_t)n, 0, nullptr) != 0) throw std::bad_alloc();
        // TRINITY-WASTE-1: PSV and NSV in one pass - an entry is popped by the first later one with a smaller position (its NSV), the
        // one left below it is its PSV; entries never popped have no NSV. Same c1 / c2 as the former two passes (sa is a permutation)
        for (uint32_t k = 0; k < n; k++) { while (!stk.empty() && sa[stk.back()] > sa[k]) { c2[sa[stk.back()]] = sa[k]; stk.pop_back(); }
            c1[sa[k]] = stk.empty() ? -1 : sa[stk.back()]; stk.push_back((int32_t)k); }
        for (const int32_t k : stk) c2[sa[k]] = -1;
        auto meas = [&](uint32_t pos, int32_t c, uint32_t& best, uint32_t& bdist) {
            if (c < 0) return; uint32_t d = pos - (uint32_t)c; if (d < AXF_MIN_DIST) { d *= (AXF_MIN_DIST + d - 1) / d; if (d > pos) return; }
            if (d > D_MAX + AXF_MIN_DIST) return; const uint32_t src = pos - d; if (rd32(in + src) != rd32(in + pos)) return;
            const uint32_t l = match_len_full(in, pos, src, n - pos - 8); if (l > best || (l == best && d < bdist)) { best = l; bdist = d; } };
        for (uint32_t pos = 0; pos < lastp; pos++) {
            uint32_t best = 0, bdist = 0; meas(pos, c1[pos], best, bdist); meas(pos, c2[pos], best, bdist);
            if (best >= mm) { e.bl[pos] = best; e.bd[pos] = bdist; }
            if (best >= LONG) { const uint32_t skip = best - LONG; for (uint32_t k = 1; k <= skip && pos + k < lastp; k++) { e.bl[pos + k] = best - k; e.bd[pos + k] = bdist; } pos += skip; }
        }
    }
    std::vector<double>& pr = e.price; std::vector<uint32_t>& from = e.from; std::vector<uint32_t>& ml = e.mlen; std::vector<uint32_t>& md = e.mdist;
    std::vector<uint32_t>& run = e.stab;   // literal-run length ending at each position (0 after a match)
    pr.assign(n + 1, 1e300); from.assign(n + 1, 0); ml.assign(n + 1, 0); md.assign(n + 1, 0); run.assign(n + 1, 0); pr[0] = 0;
    for (uint32_t i = 0; i < n; i++) {
        const double pi = pr[i]; if (pi >= 1e299) continue;
        { const uint32_t r = run[i] + 1; const double c = pi + 1.0 + ((r >= LL_EXT && (r - LL_EXT) % 255 == 0) ? 1.0 : 0.0);
          if (c < pr[i + 1]) { pr[i + 1] = c; from[i + 1] = i; ml[i + 1] = 0; run[i + 1] = r; } }
        const uint32_t L = e.bl[i]; if (!L) continue;
        const double c = pi + 4.0 + lambda;
        const uint32_t top = L < COPY ? L : COPY;
        for (uint32_t l = mm; l <= top; l++) { const uint32_t j = i + l; if (c < pr[j]) { pr[j] = c; from[j] = i; ml[j] = l; md[j] = e.bd[i]; run[j] = 0; } }
        if (L > COPY && L <= SPLIT) { const double cs = c + 4.0 + lambda;
            for (uint32_t l = COPY + 1; l <= L; l++) { const uint32_t j = i + l; if (cs < pr[j]) { pr[j] = cs; from[j] = i; ml[j] = l; md[j] = e.bd[i]; run[j] = 0; } } }
        if (L > COPY && L > SPLIT) { const uint32_t j = i + L; const double ce = c + (double)((L - COPY - 1) / 255 + 1);
            if (ce < pr[j]) { pr[j] = ce; from[j] = i; ml[j] = L; md[j] = e.bd[i]; run[j] = 0; } }
    }
    std::vector<uint32_t>& ms = e.ms; std::vector<uint32_t>& mls = e.ml; std::vector<uint32_t>& mds = e.md;
    ms.clear(); mls.clear(); mds.clear();
    for (uint32_t j = n; j > 0; ) { const uint32_t i = from[j]; if (ml[j]) { ms.push_back(i); mls.push_back(ml[j]); mds.push_back(md[j]); } j = i; }
    Out o; o.lit.reserve(n); o.tok.reserve(ms.size() + 1); uint32_t anchor = 0;
    for (size_t k = ms.size(); k-- > 0; ) {
        const uint32_t st = ms[k], l = mls[k], d = mds[k];
        o.lit.insert(o.lit.end(), in + anchor, in + st);
        if (l > COPY && l <= SPLIT) { const uint32_t piece = l - COPY < mm ? l - mm : COPY;
            o.put(st - anchor, piece, d, mm); o.put(0, l - piece, d, mm); }
        else o.put(st - anchor, l, d, mm);
        anchor = st + l;
    }
    o.lit.insert(o.lit.end(), in + anchor, in + n);
    return o.write(out, n - anchor);
}

#endif // AX_BWT (enc_parse1)

// one block -> out (at least enc_bound(n, P.mm) bytes); returns the block's size, pad included
static size_t enc_block(const uint8_t* in, uint32_t n, uint8_t* out, const Params& P, Enc& e) {
#if defined(AX_BWT)
    if (P.p1) return enc_parse1(in, n, out, P, e);
#endif
    if (P.p4) return enc_p4(in, n, out, P, e);
    if (!P.optimal && P.mm == 16) return enc_sparse(in, n, out, P, e);
    Out o; o.lit.reserve(n); o.tok.reserve(n / 8 + 1);
    return P.optimal ? enc_optimal(in, n, out, P, e, o) : enc_greedy(in, n, out, P, e, o);
}

// ---- whole archive --------------------------------------------------------------------------------------------
// Blocks are encoded independently on a pool; the archive is header + table + blocks. The block size is the profile's
// 1 MiB (the distance field covers it); smaller inputs get one block.
struct Job { const uint8_t* src; size_t n; uint32_t bs, nb; Params P; std::vector<std::vector<uint8_t>>* blocks; std::atomic<uint32_t> next; std::atomic<int> err; };
static void* enc_worker(void* arg) {
    Job* j = (Job*)arg; Enc e;
    for (;;) {
        const uint32_t b = j->next.fetch_add(1); if (b >= j->nb) break;
        const size_t off = (size_t)b * j->bs; const uint32_t k = (uint32_t)std::min<size_t>(j->bs, j->n - off);
        // encode into the worker's scratch (allocated once, never zeroed), keep only the block's bytes
        const size_t cap = enc_bound(k, j->P.mm); if (e.out.size() < cap) e.out.resize(cap);
        const size_t c = enc_block(j->src + off, k, e.out.data(), j->P, e);
        (*j->blocks)[b].assign(e.out.data(), e.out.data() + c);
    }
    return nullptr;
}
// header + table in front of `blocks`; total size
static inline size_t archive_size(const std::vector<std::vector<uint8_t>>& blocks) {
    size_t t = 68 + 8 * (blocks.size() + 1); for (const auto& b : blocks) t += b.size(); return t;
}
static inline void write_header(uint8_t* p, uint64_t orig, uint32_t bs, uint32_t nb, uint64_t xxh, uint32_t mm, uint64_t payload) {
    memset(p, 0, 68); memcpy(p, "ACEPX2\0\0", 8);
    wr32(p + 8, AXF_VERSION); wr64(p + 12, orig); wr32(p + 20, bs); wr32(p + 24, nb); wr64(p + 28, xxh);
    wr32(p + 36, AXF_PROFILE_FAST); wr32(p + 40, mm); wr64(p + 44, payload);
}
// table + blocks after the header: p points at byte 68 of the archive
static inline void write_body(uint8_t* p, const std::vector<std::vector<uint8_t>>& blocks) {
    uint64_t o = 0;
    for (size_t b = 0; b <= blocks.size(); b++) { wr64(p + 8 * b, o); if (b < blocks.size()) o += blocks[b].size(); }
    p += 8 * (blocks.size() + 1);
    for (const auto& b : blocks) { memcpy(p, b.data(), b.size()); p += b.size(); }
}
} // namespace axf
