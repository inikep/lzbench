// ax_dense.h - the DENSE profile: ACEPX2 header version 9, profile 6, library level 27 (docs/FORMAT_DENSE.md; ACEAPEX-DENSEL-LEVEL-1, from the
// draft TRINITY-DENSEL-EMBED-1, PR #100). Container as the BWT profile's (src/ax_bwt.h): 68-byte header with its own CRC32C, a block table
// of num_blocks + 1 offsets with a CRC32C, blocks that are stored (kind 0, CRC32C) or a DENSE-L frame behind its XXH3-64 digest (kind 1).
// One frame per block of up to 16 MiB, every block independent. Every decode checks the digest of every block it decodes - whole, region,
// ranges and stream alike: a damaged archive is refused, no reader gets changed bytes with a success code. The codec needs libsais, so it
// is compiled only with AX_BWT (the project's Makefile, CMake, packages, TurboBench); a library built without it refuses level 27 and
// version 9 with ACEAPEX_ERR_DATA. Every check of the header, the table and a frame's sizes comes before the allocation or write it guards.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <new>
#include <memory>
#include <vector>
#ifdef AX_BWT
#include "dense/dense_codec.h"
#include "dense/dense_enc.h"
#endif

static inline bool ax_dense_level(int level) { return level == 27; }   // the public level and the internal one (ax_level_internal keeps numbers above 20)

namespace axd {
constexpr uint32_t VERSION = 9, PROFILE = 6, BS_MAX = 1u << 24, BS_DEFAULT = 1u << 24;
// FORMAT_DENSE 3: the largest buffer set one block decoder may hold besides its output (the E-block streams; the reference encoder needs
// up to ~2.6 MiB). A reader built with -DACEAPEX_DENSE_MEM_LIMIT=<bytes> takes another.
#ifndef ACEAPEX_DENSE_MEM_LIMIT
#define ACEAPEX_DENSE_MEM_LIMIT (16ull << 20)
#endif
inline uint32_t rd32(const uint8_t* p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
inline uint64_t rd64(const uint8_t* p) { return (uint64_t)rd32(p) | (uint64_t)rd32(p + 4) << 32; }
inline void wr32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); }
inline void wr64(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i)); }
inline bool is_v9(const uint8_t* p, size_t n) { return p && n >= 12 && !memcmp(p, "ACEPX2\0\0", 8) && rd32(p + 8) == VERSION; }
inline uint64_t mem_limit() { return (uint64_t)ACEAPEX_DENSE_MEM_LIMIT; }

struct Arc { uint64_t orig = 0, payload = 0, xxh = 0; uint32_t bs = 0, nb = 0, mem_kib = 0; const uint8_t* tab = nullptr; const uint8_t* pay = nullptr; };

// the 68 header bytes: 0 valid, -2 refused (ACEAPEX_ERR_DATA)
inline int open_header(const uint8_t* h, Arc& a) {
#ifndef AX_BWT
    (void)h; (void)a; return -2;            // this library has no DENSE codec (it needs libsais)
#else
    if (!is_v9(h, 68) || !axb::little_endian_host()) return -2;
    uint8_t z[68]; memcpy(z, h, 68); memset(z + 48, 0, 4);
#ifndef AX_DENSE_HDR_NO_CHECK   // negative control of scripts/dense_test.sh only
    if (axb::crc32c(z, 68) != rd32(h + 48)) return -2;
#endif
    a.orig = rd64(h + 12); a.bs = rd32(h + 20); a.nb = rd32(h + 24); a.xxh = rd64(h + 28);
    if (a.orig == 0 || a.bs == 0 || a.bs > BS_MAX) return -2;
    if ((a.orig + a.bs - 1) / a.bs != a.nb) return -2;
    if (rd32(h + 36) != PROFILE) return -2;
    a.mem_kib = rd32(h + 40);
#ifndef AX_DENSE_HDR_NO_CHECK
    if (a.mem_kib == 0 || (uint64_t)a.mem_kib * 1024 > mem_limit()) return -2;   // over the per-thread limit, before any buffer
#endif
    a.payload = rd64(h + 52); if (rd64(h + 60) != 0) return -2;
    if (a.payload < a.nb || a.payload > ((uint64_t)1 << 62)) return -2;
    return 0;
#endif
}
inline uint64_t boff(const Arc& a, uint32_t b) { return rd64(a.tab + 8 * (size_t)b); }
inline size_t blen(const Arc& a, uint32_t b) { const uint64_t o = (uint64_t)b * a.bs; return (size_t)std::min<uint64_t>(a.bs, a.orig - o); }
// the table at a.tab (num_blocks + 1 offsets): CRC, start, end, strictly increasing
inline int check_table(const Arc& a, uint32_t table_crc) {
#ifndef AX_DENSE_HDR_NO_CHECK
    if (axb::crc32c(a.tab, 8 * ((size_t)a.nb + 1)) != table_crc) return -2;
#else
    (void)table_crc;
#endif
    if (boff(a, 0) != 0 || boff(a, a.nb) != a.payload) return -2;
    for (uint32_t b = 0; b < a.nb; b++) if (boff(a, b + 1) <= boff(a, b)) return -2;
    return 0;
}
// a whole archive of exactly n bytes at p
inline int open(const uint8_t* p, size_t n, Arc& a) {
    if (!p || n < 68 || open_header(p, a) != 0) return -2;
    const uint64_t head = 68 + 8 * ((uint64_t)a.nb + 1);
    if (head > n || a.payload != (uint64_t)n - head) return -2;        // FORMAT_DENSE 1: the archive is exactly head + payload
    a.tab = p + 68; a.pay = p + head;
    return check_table(a, rd32(p + 44));
}
static uint64_t ax_dense_xxh(const void* p, size_t n) { return ax_xxh3_64(p, n); }
// one block -> exactly blen(a, b) bytes at dst. 0 ok, -2 refused, -3 allocation failed
inline int dec_block(const Arc& a, uint32_t b, const uint8_t* blk, size_t len, uint8_t* dst, std::vector<uint8_t>* work = nullptr) {
#ifndef AX_BWT
    (void)a; (void)b; (void)blk; (void)len; (void)dst; (void)work; return -2;
#else
    const size_t n = blen(a, b);
    if (len < 1) return -2;
    if (blk[0] == 0) {                                                  // stored: CRC32C, then exactly n original bytes
        if (len != 5 + n || axb::crc32c(blk + 5, n) != rd32(blk + 1)) return -2;
        memcpy(dst, blk + 5, n); return 0;
    }
    if (blk[0] != 1) return -2;                                         // FORMAT_DENSE 2: kinds 0 and 1 only
    if (len < 9) return -2;
    uint64_t dig = 0; const int r = axdl::decode_frame(blk + 9, len - 9, dst, n, (uint64_t)a.mem_kib * 1024, work, ax_dense_xxh, &dig);   // every E block's buffers checked against mem_kib
#ifndef AX_DENSE_HDR_NO_CHECK
    if (r == 0 && dig != rd64(blk + 1)) return -2;                      // FORMAT_DENSE 2.1
#endif
    return r;
#endif
}
// one block of n >= 1 bytes -> blk (kind byte included): the frame, or the stored block when that is not larger. need: decoder scratch.
// 0 ok, -2 failed, -3 allocation failed
#ifdef AX_BWT
typedef axde::Work EncWork;
#else
struct EncWork {};
#endif
inline int enc_block(const uint8_t* src, size_t n, std::vector<uint8_t>& blk, uint64_t& need, EncWork& w) {
#ifndef AX_BWT
    (void)src; (void)n; (void)blk; (void)need; (void)w; return -2;
#else
    try {
        std::vector<uint8_t> fr; uint64_t nd = 0, dig = 0;
        if (!axde::encode_frame(src, (uint32_t)n, fr, nd, dig, w, ax_dense_xxh)) return -2;   // libsais failed: an error of the call
        blk.clear();
        if (9 + fr.size() < 5 + n) { blk.reserve(9 + fr.size()); blk.resize(9); blk[0] = 1; wr64(blk.data() + 1, dig); blk.insert(blk.end(), fr.begin(), fr.end()); need = nd; }
        else { blk.resize(5 + n); blk[0] = 0; wr32(blk.data() + 1, axb::crc32c(src, n)); memcpy(blk.data() + 5, src, n); need = 0; }
        return 0;
    } catch (const std::bad_alloc&) { return -3; } catch (...) { return -2; }
#endif
}
}   // namespace axd

// ---- encode -------------------------------------------------------------------------------------------------
struct AxDenseEnc { const uint8_t* src; size_t n; uint32_t bs, nb; std::vector<std::vector<uint8_t>>* blocks; std::vector<uint64_t>* need; std::atomic<uint32_t> next; std::atomic<int> err; };
static void* ax_dense_enc_worker(void* arg) {
    AxDenseEnc* j = (AxDenseEnc*)arg; std::unique_ptr<axd::EncWork> w(new (std::nothrow) axd::EncWork); if (!w) { int z = 0; j->err.compare_exchange_strong(z, -3); return nullptr; }
    for (;;) {
        const uint32_t b = j->next.fetch_add(1); if (b >= j->nb || j->err.load()) break;
        const size_t o = (size_t)b * j->bs, k = std::min<size_t>(j->bs, j->n - o);
        const int r = axd::enc_block(j->src + o, k, (*j->blocks)[b], (*j->need)[b], *w);
        if (r) { int z = 0; j->err.compare_exchange_strong(z, r); break; }
    }
    return nullptr;
}
// the stored block bounds every block: 5 + n; blocks counted at 4 KiB, the smallest ACEAPEX_BS of tuning builds
static inline size_t ax_dense_bound(size_t n) { const size_t nb = (n + 4095) / 4096; return 68 + 8 * (nb + 1) + n + 5 * nb + 64; }
// src (n >= 1) -> archive at dst: its size, -1 (dst too small), -2, -3
static int64_t ax_dense_compress(const uint8_t* src, size_t n, uint8_t* dst, size_t cap, int threads) {
#ifndef AX_BWT
    (void)src; (void)n; (void)dst; (void)cap; (void)threads; return -2;
#else
    if (!axb::little_endian_host()) return -2;
    uint32_t bs = axd::BS_DEFAULT;
    { const char* e = ax_getenv("ACEAPEX_BS"); if (e) { const unsigned long v = strtoul(e, 0, 10); if (v >= 4096 && v <= axd::BS_MAX) bs = (uint32_t)v; } }   // tuning builds
    const uint64_t nb64 = ((uint64_t)n + bs - 1) / bs; if (nb64 == 0 || nb64 > 0xffffffffu) return -2;
    const uint32_t nb = (uint32_t)nb64;
    std::vector<std::vector<uint8_t>> blocks(nb); std::vector<uint64_t> need(nb, 0);
    AxDenseEnc j; j.src = src; j.n = n; j.bs = bs; j.nb = nb; j.blocks = &blocks; j.need = &need; j.next = 0; j.err = 0;
    ax_run_pool(std::max(1, std::min<int>(threads > 0 ? threads : 8, (int)nb)), ax_dense_enc_worker, &j);
    if (j.err.load()) return j.err.load();
    uint64_t payload = 0, nmax = 0;
    for (uint32_t b = 0; b < nb; b++) { payload += blocks[b].size(); nmax = std::max(nmax, need[b]); }
    const uint64_t head = 68 + 8 * ((uint64_t)nb + 1), total = head + payload;
    if (total > cap) return -1;
    const uint64_t mem_kib = std::max<uint64_t>(1, (nmax + 1023) / 1024);
    if (mem_kib * 1024 > axd::mem_limit()) return -2;
    uint8_t* h = dst; memset(h, 0, 68); memcpy(h, "ACEPX2\0\0", 8);
    axd::wr32(h + 8, axd::VERSION); axd::wr64(h + 12, n); axd::wr32(h + 20, bs); axd::wr32(h + 24, nb); axd::wr64(h + 28, OUR_CHECKSUM(src, n));
    axd::wr32(h + 36, axd::PROFILE); axd::wr32(h + 40, (uint32_t)mem_kib); axd::wr64(h + 52, payload);
    uint64_t off = 0; uint8_t* p = dst + head;
    for (uint32_t b = 0; b < nb; b++) { axd::wr64(dst + 68 + 8 * (size_t)b, off); memcpy(p + off, blocks[b].data(), blocks[b].size()); off += blocks[b].size(); }
    axd::wr64(dst + 68 + 8 * (size_t)nb, off);
    axd::wr32(h + 44, axb::crc32c(dst + 68, 8 * ((size_t)nb + 1)));
    axd::wr32(h + 48, axb::crc32c(h, 68));                                // computed with bytes 48..51 still zero
    return (int64_t)total;
#endif
}

// ---- decode -------------------------------------------------------------------------------------------------
struct AxDenseDec { const axd::Arc* a; uint8_t* dst; uint32_t b0, b1; const uint8_t* gbase; uint64_t gz0; std::atomic<uint32_t> next; std::atomic<int> err; };
static void* ax_dense_dec_worker(void* arg) {
    AxDenseDec* j = (AxDenseDec*)arg; const axd::Arc& a = *j->a;
    std::vector<uint8_t> work;   // the E-block buffers, reused over this thread's blocks
    for (;;) {
        const uint32_t b = j->next.fetch_add(1); if (b >= j->b1 || j->err.load()) break;
        const uint64_t o = axd::boff(a, b), e = axd::boff(a, b + 1);
        const uint8_t* blk = j->gbase ? j->gbase + (o - j->gz0) : a.pay + o;
        const int r = axd::dec_block(a, b, blk, (size_t)(e - o), j->dst + (size_t)(b - j->b0) * a.bs, &work);
        if (r) { int z = 0; j->err.compare_exchange_strong(z, r); }
    }
    return nullptr;
}
static int ax_dense_decode_blocks(const axd::Arc& a, uint32_t b0, uint32_t b1, uint8_t* dst, int threads, const uint8_t* gbase = nullptr, uint64_t gz0 = 0) {
    AxDenseDec j; j.a = &a; j.dst = dst; j.b0 = b0; j.b1 = b1; j.gbase = gbase; j.gz0 = gz0; j.next = b0; j.err = 0;
    ax_run_pool(std::max(1, std::min<int>(threads, (int)(b1 - b0))), ax_dense_dec_worker, &j);
    return j.err.load();
}
static int64_t ax_dense_decompress(const uint8_t* src, size_t ssz, uint8_t* dst, size_t cap, int threads) {
    axd::Arc a; if (axd::open(src, ssz, a) != 0) return -2;
    if (a.orig > cap) return -1;
    const int r = ax_dense_decode_blocks(a, 0, a.nb, dst, ax_decode_budget(threads, a.orig));
    return r ? r : (int64_t)a.orig;
}
static int64_t ax_dense_region(const uint8_t* src, size_t ssz, uint8_t* dst, size_t cap, uint64_t off, uint64_t len) try {
    axd::Arc a; if (axd::open(src, ssz, a) != 0) return -2;
    if (len == 0) return 0;
    if (off > a.orig || len > a.orig - off) return -2;
    if (len > cap) return -1;
    const uint32_t b0 = (uint32_t)(off / a.bs), b1 = (uint32_t)((off + len - 1) / a.bs) + 1;
    std::vector<uint8_t> tmp((size_t)(std::min<uint64_t>((uint64_t)b1 * a.bs, a.orig) - (uint64_t)b0 * a.bs));
    const int r = ax_dense_decode_blocks(a, b0, b1, tmp.data(), 1);
    if (r) return r;
    memcpy(dst, tmp.data() + (off - (uint64_t)b0 * a.bs), (size_t)len);
    return (int64_t)len;
} catch (const std::bad_alloc&) { return -3; }
static int64_t ax_dense_ranges(const uint8_t* p, size_t ssz, aceapex_range_t* rg, size_t count) try {
    axd::Arc a; if (axd::open(p, ssz, a) != 0) return -2;
    std::vector<size_t> order(count); for (size_t i = 0; i < count; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return rg[x].offset < rg[y].offset; });
    std::vector<uint8_t> blk((size_t)std::min<uint64_t>(a.bs, a.orig)); uint64_t cur = ~0ull; int64_t okn = 0;
    for (size_t oi = 0; oi < count; oi++) {
        aceapex_range_t* r = &rg[order[oi]];
        if (r->length == 0) { r->written = 0; okn++; continue; }
        if (!r->dst || r->offset > a.orig || r->length > a.orig - r->offset) { r->written = -2; continue; }
        uint64_t pos = r->offset; const uint64_t end = r->offset + r->length; uint8_t* out = (uint8_t*)r->dst; int64_t st = 0;
        while (pos < end) {
            const uint64_t b = pos / a.bs;
            if (b != cur) { cur = ~0ull; const int e = ax_dense_decode_blocks(a, (uint32_t)b, (uint32_t)b + 1, blk.data(), 1); if (e) { st = e; break; } cur = b; }
            const uint64_t bst = b * a.bs; uint64_t take = bst + a.bs - pos; if (take > end - pos) take = end - pos;
            memcpy(out, blk.data() + (pos - bst), (size_t)take); out += take; pos += take;
        }
        r->written = st ? st : (int64_t)r->length; if (!st) okn++;
    }
    return okn;
} catch (const std::bad_alloc&) { return -3; }
// streaming: header + table through rd, then groups of T blocks (the archive's total size is not known here)
static int64_t ax_dense_stream(aceapex_read_fn rd, void* rctx, aceapex_write_fn wr, void* wctx, int threads, unsigned flags, const uint8_t* h68) try {
    axd::Arc a; if (axd::open_header(h68, a) != 0) return -2;
    const uint64_t head = 68 + 8 * ((uint64_t)a.nb + 1);
    if (head > (uint64_t)SIZE_MAX) return -3;
    auto rdv = [&](std::vector<uint8_t>& v, uint64_t at, uint64_t n) -> bool {
        for (uint64_t o = 0; o < n; ) { const uint64_t k = std::min<uint64_t>(n - o, (uint64_t)1 << 24);
            if (v.size() < o + k) v.resize((size_t)(o + k));
            const int64_t r = rd(rctx, at + o, v.data() + o, (size_t)k); if (r <= 0 || (uint64_t)r > k) return false; o += (uint64_t)r; }
        return true; };
    std::vector<uint8_t> hd; if (!rdv(hd, 0, head)) return -2;
    a.tab = hd.data() + 68;
    if (axd::check_table(a, axd::rd32(h68 + 44)) != 0) return -2;
    const int T = (int)std::min<uint64_t>((uint64_t)std::max(1, ax_decode_budget(threads, a.orig)), a.nb);
    std::vector<uint8_t> zb, ob((size_t)std::min<uint64_t>((uint64_t)T * a.bs, a.orig)); int64_t rc = 0;
    XXH3_state_t* xs = nullptr; if (flags & ACEAPEX_STREAM_VERIFY) { xs = XXH3_createState(); if (!xs) return -3; XXH3_64bits_reset(xs); }
    try {
        for (uint32_t b0 = 0; b0 < a.nb && rc == 0; ) {
            const uint32_t b1 = std::min<uint32_t>(a.nb, b0 + (uint32_t)T);
            const uint64_t z0 = axd::boff(a, b0), z1 = axd::boff(a, b1);
            if (!rdv(zb, head + z0, z1 - z0)) { rc = -2; break; }
            const int e = ax_dense_decode_blocks(a, b0, b1, ob.data(), T, zb.data(), z0); if (e) { rc = e; break; }
            const size_t n = (size_t)(std::min<uint64_t>((uint64_t)b1 * a.bs, a.orig) - (uint64_t)b0 * a.bs);
            if (xs) XXH3_64bits_update(xs, ob.data(), n);
            if (wr(wctx, ob.data(), n) != 0) { rc = -1; break; }
            b0 = b1;
        }
    } catch (const std::bad_alloc&) { rc = -3; }
    if (xs) { const uint64_t h = XXH3_64bits_digest(xs); XXH3_freeState(xs); if (rc == 0 && h != a.xxh) rc = -2; }
    return rc ? rc : (int64_t)a.orig;
} catch (const std::bad_alloc&) { return -3; }
