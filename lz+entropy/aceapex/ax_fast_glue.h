// ax_fast_glue.h - the FAST profile (ACEPX2 header version 3) inside the C++ library and CLI: level mapping, the
// block pool for encode and decode, whole-archive and block-range decodes. Included by aceapex_main.cpp once the
// thread helpers (ax_run_pool, ax_decode_budget) exist. Format: ax_fast.h; encoder: ax_fast_enc.h.
#pragma once
#include "ax_fast.h"
#include "ax_fast_enc.h"
#include "ax_fast_wide.h"   // ax_fast_dec_block: decoder A (AVX2, min match 5) or axf_dec_block

// Internal level numbers 11..19 select the fast profile at its levels 1..9 (public 1..9, aceapex.h); 0 = not the fast profile.
// PARSE-1 (word of Yakiv 11.12): public level 10 (internal 20) = fast 10, PARSE-1 with level 1's minimum match. Public 20 stays
// unlisted (falls back to the default profile, as 15-19 and 24 and above).
static const int AX_P1_L1_INTERNAL = 20;
static inline int ax_fast_level(int level) {   // internal (2.7.x) numbers; 19 = fast 9 (public level 9, 2.8.x)
    if (level == AX_P1_L1_INTERNAL) return 10;
    return level >= 11 && level <= 19 ? level - 10 : 0; }

// src -> blocks (header + table are written by the caller from the vector). false: bad level.
static bool ax_fast_encode(const uint8_t* src, size_t n, int flevel, int threads,
                           std::vector<std::vector<uint8_t>>& blocks, axf::Params& P, uint32_t& bs) {
    if (!axf::level_params(flevel, P)) return false;
    bs = AXF_BLOCK_MAX;
    // tuning builds (the CLI, the repository's tools): ACEAPEX_BS sets the fast profile's block size too, 4096..2^20 bytes,
    // for matched-granularity comparisons (hw-apex-bench at g = 16 KiB); the library inside lzbench ignores it (ax_env.h)
    { const char* e = ax_getenv("ACEAPEX_BS"); if (e) { const unsigned long v = strtoul(e, 0, 10); if (v >= 4096 && v <= AXF_BLOCK_MAX) bs = (uint32_t)v; } }
    const uint32_t nb = (uint32_t)((n + bs - 1) / bs);
    blocks.assign(nb, std::vector<uint8_t>());
    axf::Job j; j.src = src; j.n = n; j.bs = bs; j.nb = nb; j.P = P; j.blocks = &blocks; j.next = 0; j.err = 0;
    const int T = std::max(1, std::min<int>(threads > 0 ? threads : 8, (int)nb));
    ax_run_pool(T, axf::enc_worker, &j);
    return true;
}
// whole archive -> dst (header + table + blocks), returns the archive size or ACEAPEX_ERR_BUFFER (-1) when cap is short
static int64_t ax_fast_assemble(const std::vector<std::vector<uint8_t>>& blocks, const axf::Params& P, uint32_t bs,
                                const uint8_t* src, size_t n, uint8_t* dst, size_t cap) {
    const size_t total = axf::archive_size(blocks);
    if (total > cap) return -1;
    const uint64_t hv = OUR_CHECKSUM(src, n);
    axf::write_header(dst, n, bs, (uint32_t)blocks.size(), hv, P.mm, total - 68 - 8 * (blocks.size() + 1));
    axf::write_body(dst + 68, blocks);
    return (int64_t)total;
}
// one thread (lzbench, TurboBench, a caller's own pool): blocks are encoded straight into dst after the header and the
// table - no per-block vectors, no assembly copy. Same bytes as ax_fast_encode + ax_fast_assemble. Returns the archive size,
// -1 (ACEAPEX_ERR_BUFFER) when cap is short, -2 for a bad level.
static int64_t ax_fast_compress_1t(const uint8_t* src, size_t n, int flevel, uint8_t* dst, size_t cap) {
    axf::Params P; if (!axf::level_params(flevel, P)) return -2;
    uint32_t bs = AXF_BLOCK_MAX;
    { const char* e = ax_getenv("ACEAPEX_BS"); if (e) { const unsigned long v = strtoul(e, 0, 10); if (v >= 4096 && v <= AXF_BLOCK_MAX) bs = (uint32_t)v; } }
    const uint64_t nb64 = ((uint64_t)n + bs - 1) / bs; if (nb64 > 0xffffffffu) return -2;
    const uint32_t nb = (uint32_t)nb64; const size_t head = 68 + 8 * ((size_t)nb + 1);
    if (cap < head) return -1;
    axf::Enc e; uint64_t off = 0; uint8_t* p = dst + head;
    for (uint32_t b = 0; b < nb; b++) {
        axf::wr64(dst + 68 + 8 * (size_t)b, off);
        const size_t o = (size_t)b * bs; const uint32_t k = (uint32_t)std::min<size_t>(bs, n - o);
        const size_t room = cap - head - (size_t)off, need = axf::enc_bound(k, P.mm); size_t c;
        if (room >= need) c = axf::enc_block(src + o, k, p, P, e);
        else { if (e.out.size() < need) e.out.resize(need); c = axf::enc_block(src + o, k, e.out.data(), P, e); if (c > room) return -1; memcpy(p, e.out.data(), c); }
        p += c; off += c;
    }
    axf::wr64(dst + 68 + 8 * (size_t)nb, off);
    axf::write_header(dst, n, bs, nb, OUR_CHECKSUM(src, n), P.mm, off);
    return (int64_t)(head + off);
}
// worst case for aceapex_compress_bound: header + table + every block at its bound (axf::enc_bound)
static inline size_t ax_fast_bound(size_t n) {
    const size_t nb = (n + AXF_BLOCK_MAX - 1) / AXF_BLOCK_MAX;
    return 68 + 8 * (nb + 1) + nb * axf::enc_bound(AXF_BLOCK_MAX, AXF_MM_MIN) + 64;
}

// ---- decode -------------------------------------------------------------------------------------------------
// gbase: when set, the compressed bytes of the blocks are at gbase + (boff[b] - gz0) (a streamed group), not at a.data
struct AxFastDec { axf_arc_t a; uint8_t* dst; uint32_t b0, b1; const uint8_t* gbase; uint64_t gz0; std::atomic<uint32_t> next; std::atomic<int> err; };
static void* ax_fast_dec_worker(void* arg) {
    AxFastDec* j = (AxFastDec*)arg;
    for (;;) {
        const uint32_t b = j->next.fetch_add(1); if (b >= j->b1 || j->err.load()) break;
        uint8_t* d = j->dst + (size_t)(b - j->b0) * j->a.bs;
        if (j->gbase) { const uint64_t o = axf_boff(&j->a, b) - j->gz0, e = axf_boff(&j->a, b + 1) - j->gz0;
            if (!ax_fast_dec_block(j->gbase + o, (size_t)(e - o), d, axf_block_len(&j->a, b), j->a.mm)) j->err = 1; }
        else if (!ax_fast_dec_block_of(&j->a, b, d)) j->err = 1;
    }
    return nullptr;
}
// blocks [b0, b1) of an opened archive into dst (contiguous, block b at (b - b0) * bs), on `threads` threads
static bool ax_fast_decode_blocks(const axf_arc_t& a, uint32_t b0, uint32_t b1, uint8_t* dst, int threads,
                                  const uint8_t* gbase = nullptr, uint64_t gz0 = 0) {
    AxFastDec j; j.a = a; j.dst = dst; j.b0 = b0; j.b1 = b1; j.gbase = gbase; j.gz0 = gz0; j.next = b0; j.err = 0;
    const int T = std::max(1, std::min<int>(threads, (int)(b1 - b0)));
    ax_run_pool(T, ax_fast_dec_worker, &j);
    return j.err.load() == 0;
}
// the whole archive: returns orig_size, ACEAPEX_ERR_DATA (-2) for a bad archive, ACEAPEX_ERR_BUFFER (-1) when dst is short
static int64_t ax_fast_decompress(const uint8_t* src, size_t ssz, uint8_t* dst, size_t cap, int threads) {
    axf_arc_t a; if (axf_open(src, ssz, &a) != 0) return -2;
    if (a.orig > cap) return -1;
    const int T = ax_decode_budget(threads, a.orig);
    return ax_fast_decode_blocks(a, 0, a.nb, dst, T) ? (int64_t)a.orig : -2;
}
// bytes [off, off + len) of the original: the covering blocks into a scratch buffer, the slice copied out
static int64_t ax_fast_region(const axf_arc_t& a, uint8_t* dst, size_t cap, uint64_t off, uint64_t len, int threads) {
    if (len == 0) return 0;
    if (off > a.orig || len > a.orig - off) return -2;
    if (len > cap) return -1;
    const uint32_t b0 = (uint32_t)(off / a.bs), b1 = (uint32_t)((off + len - 1) / a.bs) + 1;
    const size_t span = (size_t)(b1 - b0) * a.bs;
    uint8_t* tmp = (uint8_t*)malloc(span); if (!tmp) return -3;
    const bool ok = ax_fast_decode_blocks(a, b0, b1, tmp, threads);
    if (ok) memcpy(dst, tmp + (off - (uint64_t)b0 * a.bs), (size_t)len);
    free(tmp);
    return ok ? (int64_t)len : -2;
}

// ---- batch of ranges: sorted by offset, split among threads; each thread decodes a block once for its consecutive users
struct AxFastRg { const axf_arc_t* a; aceapex_range_t* rg; const size_t* order; size_t n; int T; std::atomic<int> next; std::atomic<size_t> okn; };   // size_t, not int64_t: no 64-bit atomics on 32-bit ARMv5 (lzbench #355, armel link failed)
static void* ax_fast_rg_worker(void* arg) {
    AxFastRg* j = (AxFastRg*)arg; const axf_arc_t& a = *j->a;
    std::vector<uint8_t> blk((size_t)a.bs); int64_t okn = 0;
    for (;;) {
        const int t = j->next.fetch_add(1); if (t >= j->T) break;
        const size_t lo = j->n * (size_t)t / (size_t)j->T, hi = j->n * (size_t)(t + 1) / (size_t)j->T; uint64_t cur = ~0ull;
        for (size_t oi = lo; oi < hi; oi++) {
            aceapex_range_t* r = &j->rg[j->order[oi]];
            if (r->length == 0) { r->written = 0; okn++; continue; }
            if (!r->dst || r->offset > a.orig || r->length > a.orig - r->offset) { r->written = -2; continue; }
            uint64_t pos = r->offset; const uint64_t end = r->offset + r->length; uint8_t* out = (uint8_t*)r->dst; int64_t st = 0;
            while (pos < end) {
                const uint64_t b = pos / a.bs;
                if (b != cur) { cur = ~0ull; if (!ax_fast_dec_block_of(&a, (uint32_t)b, blk.data())) { st = -2; break; } cur = b; }
                const uint64_t bst = b * a.bs; uint64_t take = bst + a.bs - pos; if (take > end - pos) take = end - pos;
                memcpy(out, blk.data() + (pos - bst), (size_t)take); out += take; pos += take;
            }
            r->written = st ? st : (int64_t)r->length; if (!st) okn++;
        }
    }
    j->okn.fetch_add((size_t)okn);
    return nullptr;
}
static int64_t ax_fast_ranges(const uint8_t* p, size_t ssz, aceapex_range_t* rg, size_t count, int threads) {
    axf_arc_t a; if (axf_open(p, ssz, &a) != 0) return -2;
    std::vector<size_t> order(count); for (size_t i = 0; i < count; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return rg[x].offset < rg[y].offset; });
    AxFastRg j; j.a = &a; j.rg = rg; j.order = order.data(); j.n = count;
    const int T0 = ax_decode_budget(threads, a.orig);
    j.T = std::max(1, std::min<int>(T0, (int)std::min<size_t>(count, (size_t)a.nb))); j.next = 0; j.okn = 0;
    ax_run_pool(j.T, ax_fast_rg_worker, &j);
    return j.okn.load();
}

// ---- streaming decode: header + table through rd, then groups of T blocks: read, decode on the pool, write in order.
// Memory O(T x (block + its compressed bytes)); ACEAPEX_STREAM_VERIFY hashes the handed-out bytes. h68: the 68 header
// bytes as read. The header is validated before the block table is allocated, the archive size is 64-bit on every
// build, and a failed allocation returns ACEAPEX_ERR_MEMORY instead of leaving through the C API (2.6.1, lzbench #357).
static int64_t ax_fast_stream(aceapex_read_fn rd, void* rctx, aceapex_write_fn wr, void* wctx, int threads, unsigned flags, const uint8_t* h68) try {
    axf_arc_t a; if (axf_open_header(h68, &a) != 0) return -2;
    if (a.payload > ((uint64_t)1 << 62)) return -2;
    const uint64_t need = 68 + 8ull * ((uint64_t)a.nb + 1);
    if (need > (uint64_t)SIZE_MAX) return -3;
    // buffers grow with the bytes that arrive (16 MiB steps): a corrupt header or table cannot make the reader allocate
    // and zero-fill memory the archive does not have (api_fuzz 13.11: a table claiming 2^59 B, a header 2^32 - 1 blocks)
    auto rdv = [&](std::vector<uint8_t>& v, uint64_t at, uint64_t n) -> bool {
        for (uint64_t o = 0; o < n; ) { const uint64_t k = std::min<uint64_t>(n - o, (uint64_t)1 << 24);
            if (v.size() < o + k) v.resize((size_t)(o + k));
            const int64_t r = rd(rctx, at + o, v.data() + o, (size_t)k); if (r <= 0 || (uint64_t)r > k) return false; o += (uint64_t)r; }
        return true; };
    std::vector<uint8_t> hd; if (!rdv(hd, 0, need)) return -2;
    if (axf_open64(hd.data(), need + a.payload, &a) != 0) return -2;   // header + table; the payload is not touched
    // T at most the number of blocks and the buffer at most the original (2.6.4; until 2.6.3 threads = 1024 on a one-block
    // archive zero-filled 1024 blocks before reading a byte of data)
    const int T = (int)std::min<uint64_t>((uint64_t)std::max(1, ax_decode_budget(threads, a.orig)), a.nb ? a.nb : 1);
    std::vector<uint8_t> zb, ob((size_t)std::min<uint64_t>((uint64_t)T * a.bs, a.orig)); int64_t rc = 0;
    XXH3_state_t* xs = nullptr; if (flags & ACEAPEX_STREAM_VERIFY) { xs = XXH3_createState(); if (!xs) return -3; XXH3_64bits_reset(xs); }
    try {
        for (uint32_t b0 = 0; b0 < a.nb && rc == 0; ) {
            const uint32_t b1 = std::min<uint32_t>(a.nb, b0 + (uint32_t)T);
            const uint64_t z0 = axf_boff(&a, b0), z1 = axf_boff(&a, b1);
            if (!rdv(zb, need + z0, z1 - z0)) { rc = -2; break; }
            if (!ax_fast_decode_blocks(a, b0, b1, ob.data(), T, zb.data(), z0)) { rc = -2; break; }   // block b at zb + (boff[b] - z0)
            const size_t n = (size_t)(std::min<uint64_t>((uint64_t)b1 * a.bs, a.orig) - (uint64_t)b0 * a.bs);
            if (xs) ax_xxh3_update(xs, ob.data(), n);
            if (wr(wctx, ob.data(), n) != 0) { rc = -1; break; }
            b0 = b1;
        }
    } catch (const std::bad_alloc&) { rc = -3; }
    if (xs) { const uint64_t h = XXH3_64bits_digest(xs); XXH3_freeState(xs); if (rc == 0 && h != axf_rd64(h68 + 28)) rc = -2; }
    return rc ? rc : (int64_t)a.orig;
} catch (const std::bad_alloc&) { return -3; }
