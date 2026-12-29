// ax_fastq.h - the FASTQ record-block profile: ACEPX2 header version 6, profile 4 (FQPROF-1, planned 2.11,
// docs/FORMAT_FASTQ.md). Blocks of about 32 KiB made of whole records: type 0 = five zstd frames (names, sequences, plus
// lines, qualities, LEB128 lengths), type 1 = one zstd frame of the raw bytes (what does not parse as FASTQ). Every frame
// is written with its content checksum (FORMAT_ACEPX2 5). Clean implementation; prior art TRINITY-RA-FASTQ-1 (prototype
// xqbpb rafastq1 5901b6b). Every check of the header, the table and a block comes before the allocation it guards;
// no exception leaves this file (std::bad_alloc -> -3, anything else -> -2). Return codes: size >= 0, -1 buffer, -2 data,
// -3 memory.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

namespace axq {
constexpr uint32_t VERSION = 6, PROFILE = 4, BS_DEFAULT = 32768, BS_MIN = 4096, BS_MAX = 1u << 24, MAXB_LIMIT = 1u << 26;
constexpr int LEVEL = 12;
using axb::rd32; using axb::rd64; using axb::wr32; using axb::wr64; using axb::crc32c;
inline bool is_v6(const uint8_t* p, size_t n) { return p && n >= 12 && !memcmp(p, "ACEPX2\0\0", 8) && rd32(p + 8) == VERSION; }

struct Arc { uint64_t orig = 0, payload = 0, xxh = 0; uint32_t bs = 0, nb = 0, maxb = 0; const uint8_t* tab = nullptr; const uint8_t* pay = nullptr;
             std::vector<uint64_t> R, P; };   // prefix sums: raw start and payload start of every block (nb + 1 entries)

// the 68 header bytes: 0 valid, -2 refused
inline int open_header(const uint8_t* h, Arc& a) {
    if (!is_v6(h, 68) || !axb::little_endian_host()) return -2;
    uint8_t z[68]; memcpy(z, h, 68); memset(z + 48, 0, 4);
#ifndef AX_FASTQ_HDR_NO_CHECK   // negative control of head_fastq_reject only
    if (crc32c(z, 68) != rd32(h + 48)) return -2;
#endif
    a.orig = rd64(h + 12); a.bs = rd32(h + 20); a.nb = rd32(h + 24); a.xxh = rd64(h + 28); a.maxb = rd32(h + 40); a.payload = rd64(h + 52);
    if (a.orig == 0 || a.bs < BS_MIN || a.bs > BS_MAX || a.nb == 0 || rd32(h + 36) != PROFILE) return -2;
    if (a.maxb == 0 || a.maxb > MAXB_LIMIT || rd64(h + 60) != 0) return -2;
    if ((uint64_t)a.nb > a.orig || a.payload < a.nb || a.payload > ((uint64_t)1 << 62)) return -2;
    return 0;
}
// the table at a.tab: CRC, every size in range, the sums equal to orig and payload (each term checked: no wrap)
inline int check_table(Arc& a, uint32_t table_crc) {
#ifndef AX_FASTQ_HDR_NO_CHECK
    if (crc32c(a.tab, 8 * (size_t)a.nb) != table_crc) return -2;
#else
    (void)table_crc;
#endif
    a.R.assign((size_t)a.nb + 1, 0); a.P.assign((size_t)a.nb + 1, 0);
    for (uint32_t b = 0; b < a.nb; b++) {
        const uint32_t rs = rd32(a.tab + 8 * (size_t)b), ss = rd32(a.tab + 8 * (size_t)b + 4);
        if (rs == 0 || rs > a.maxb || ss == 0) return -2;
        if (rs > a.orig - a.R[b] || ss > a.payload - a.P[b]) return -2;
        a.R[b + 1] = a.R[b] + rs; a.P[b + 1] = a.P[b] + ss;
    }
    return a.R[a.nb] == a.orig && a.P[a.nb] == a.payload ? 0 : -2;
}
inline int open(const uint8_t* p, size_t n, Arc& a) {
    if (!p || n < 68 || open_header(p, a) != 0) return -2;
    const uint64_t head = 68 + 8 * (uint64_t)a.nb;
    if (head > n || a.payload != (uint64_t)n - head) return -2;           // the archive is exactly header + table + payload
    a.tab = p + 68; a.pay = p + head;
    return check_table(a, rd32(p + 44));
}
inline uint32_t raw_size(const Arc& a, uint32_t b) { return (uint32_t)(a.R[b + 1] - a.R[b]); }
// the block holding original byte `off` (off < orig): binary search on R
inline uint32_t block_of(const Arc& a, uint64_t off) { return (uint32_t)(std::upper_bound(a.R.begin(), a.R.end(), off) - a.R.begin() - 1); }

// one zstd frame of exactly `want` bytes at dst (the frame alone fills its z bytes, its declared size is `want`)
inline int unframe(ZSTD_DCtx* dc, const uint8_t* f, size_t z, uint8_t* dst, size_t want) {
    if (!ax_zframes_ok(f, z) || ZSTD_findFrameCompressedSize(f, z) != z) return -2;
    const unsigned long long cs = ZSTD_getFrameContentSize(f, z);
    if (cs == ZSTD_CONTENTSIZE_UNKNOWN || cs == ZSTD_CONTENTSIZE_ERROR || cs != (unsigned long long)want) return -2;
    const size_t r = ZSTD_decompressDCtx(dc, dst, want, f, z);
    if (ZSTD_isError(r)) return ZSTD_getErrorCode(r) == ZSTD_error_memory_allocation ? -3 : -2;
    return r == want ? 0 : -2;
}
// the decoded size a frame declares (0 for z = 0; ~0 when not a single frame with a size)
inline uint64_t frame_size(const uint8_t* f, size_t z) {
    if (z == 0) return 0;
    if (!ax_zframes_ok(f, z) || ZSTD_findFrameCompressedSize(f, z) != z) return ~0ull;
    const unsigned long long cs = ZSTD_getFrameContentSize(f, z);
    return cs == ZSTD_CONTENTSIZE_UNKNOWN || cs == ZSTD_CONTENTSIZE_ERROR ? ~0ull : (uint64_t)cs;
}
struct DecScratch { std::vector<uint8_t> s[5]; ZSTD_DCtx* dc = nullptr; ~DecScratch() { if (dc) ZSTD_freeDCtx(dc); } };
// one block -> exactly rs bytes at dst. 0 ok, -2 refused, -3 allocation failed
inline int dec_block(const uint8_t* blk, size_t len, uint32_t rs, uint8_t* dst, DecScratch& sc) {
    if (len < 1) return -2;
    if (!sc.dc) { sc.dc = ZSTD_createDCtx(); if (!sc.dc) return -3; }
    if (blk[0] == 1) return unframe(sc.dc, blk + 1, len - 1, dst, rs);
    if (blk[0] != 0 || len < 25) return -2;
    const uint32_t nrec = rd32(blk + 1); uint32_t z[5]; uint64_t sum = 25;
    for (int k = 0; k < 5; k++) { z[k] = rd32(blk + 5 + 4 * k); sum += z[k]; }
    if (nrec == 0 || nrec > rs / 6 || sum != len) return -2;
    // bounds of the decoded streams (FORMAT_FASTQ 3), checked before any buffer
    const uint64_t bound[5] = {rs, rs, rs, rs, 4ull * nrec};
    const uint8_t* f = blk + 25; uint64_t dsz[5];
    for (int k = 0; k < 5; k++) { dsz[k] = frame_size(f, z[k]); if (dsz[k] > bound[k]) return -2; f += z[k]; }
    if (dsz[1] != dsz[3]) return -2;                                   // sequences and qualities: the same total length
    f = blk + 25;
    for (int k = 0; k < 5; k++) {
        if (sc.s[k].size() < dsz[k] + 1) sc.s[k].resize((size_t)dsz[k] + 1);
        if (z[k]) { const int r = unframe(sc.dc, f, z[k], sc.s[k].data(), (size_t)dsz[k]); if (r) return r; }
        f += z[k]; }
    const uint8_t *nm = sc.s[0].data(), *sq = sc.s[1].data(), *pl = sc.s[2].data(), *ql = sc.s[3].data(), *ln = sc.s[4].data();
    const uint8_t *nme = nm + dsz[0], *ple = pl + dsz[2], *lne = ln + dsz[4];
    uint64_t sqo = 0; uint8_t* o = dst; uint8_t* const oe = dst + rs;
    for (uint32_t r = 0; r < nrec; r++) {
        uint32_t L = 0; int sh = 0;                                     // LEB128, at most 4 bytes, < 2^26
        for (;;) { if (ln >= lne || sh > 21) return -2; const uint8_t c = *ln++; L |= (uint32_t)(c & 0x7f) << sh; if (!(c & 0x80)) break; sh += 7; }
        if (L >= (1u << 26) || L > dsz[1] - sqo) return -2;
        const uint8_t* ne = (const uint8_t*)memchr(nm, '\n', (size_t)(nme - nm)); if (!ne) return -2;
        const uint8_t* pe = (const uint8_t*)memchr(pl, '\n', (size_t)(ple - pl)); if (!pe) return -2;
        const size_t a1 = (size_t)(ne - nm), a3 = (size_t)(pe - pl);
        const uint64_t need = 1 + a1 + 1 + (uint64_t)L + 1 + 1 + a3 + 1 + (uint64_t)L + 1;
        if (need > (uint64_t)(oe - o)) return -2;
        *o++ = '@'; memcpy(o, nm, a1); o += a1; *o++ = '\n'; memcpy(o, sq + sqo, L); o += L; *o++ = '\n';
        *o++ = '+'; memcpy(o, pl, a3); o += a3; *o++ = '\n'; memcpy(o, ql + sqo, L); o += L; *o++ = '\n';
        nm = ne + 1; pl = pe + 1; sqo += L;
    }
    if (ln != lne || nm != nme || pl != ple || sqo != dsz[1] || o != oe) return -2;   // every stream used up, the block exactly rs
    return 0;
}

// ---- encode ----
// one record at src[pos, n): its end (one past the quality line's LF) or 0 when it does not parse (FORMAT_FASTQ 2.3)
inline size_t record_end(const uint8_t* s, size_t pos, size_t n) {
    if (pos >= n || s[pos] != '@') return 0;
    const uint8_t* e1 = (const uint8_t*)memchr(s + pos, '\n', n - pos); if (!e1) return 0;
    const size_t q2 = (size_t)(e1 - s) + 1; if (q2 >= n) return 0;
    const uint8_t* e2 = (const uint8_t*)memchr(s + q2, '\n', n - q2); if (!e2) return 0;
    const size_t L = (size_t)(e2 - s) - q2, q3 = (size_t)(e2 - s) + 1;
    if (q3 >= n || s[q3] != '+') return 0;
    const uint8_t* e3 = (const uint8_t*)memchr(s + q3, '\n', n - q3); if (!e3) return 0;
    const size_t q4 = (size_t)(e3 - s) + 1;
    if (L > n - q4 || q4 + L >= n || s[q4 + L] != '\n') return 0;      // |qual| = |seq|, then LF
    if (memchr(s + q4, '\n', L)) return 0;
    const size_t end = q4 + L + 1;
    return end - pos >= (size_t)MAXB_LIMIT ? 0 : end;
}
struct Blk { size_t off, len; uint32_t nrec; bool rec; };
// the blocks of the input: records while they parse, then raw blocks of bs (any input round-trips)
inline void plan_blocks(const uint8_t* s, size_t n, uint32_t bs, std::vector<Blk>& out) {
    size_t pos = 0; Blk cur{0, 0, 0, true};
    while (pos < n) {
        const size_t e = record_end(s, pos, n);
        if (!e || (cur.len && cur.len + (e - pos) > (size_t)MAXB_LIMIT)) {
            if (!e) break;
            out.push_back(cur); cur = Blk{pos, 0, 0, true}; continue; }
        if (!cur.len) cur.off = pos;
        cur.len += e - pos; cur.nrec++; pos = e;
        if (cur.len >= bs) { out.push_back(cur); cur = Blk{pos, 0, 0, true}; }
    }
    if (cur.len) out.push_back(cur);
    for (; pos < n; pos += std::min<size_t>(bs, n - pos)) out.push_back(Blk{pos, std::min<size_t>(bs, n - pos), 0, false});
}
struct EncScratch { std::vector<uint8_t> s[5], f; ZSTD_CCtx* cc = nullptr; ~EncScratch() { if (cc) ZSTD_freeCCtx(cc); } };
// zstd level 12 with the content checksum into out (appended); its size or ~0 on an error
inline size_t frame_into(EncScratch& sc, const uint8_t* p, size_t n, std::vector<uint8_t>& out) {
    if (!sc.cc) { sc.cc = ZSTD_createCCtx(); if (!sc.cc) return ~(size_t)0;
        ZSTD_CCtx_setParameter(sc.cc, ZSTD_c_compressionLevel, LEVEL);
#ifndef AX_FASTQ_NO_CHECKSUM   /* negative control of head_fastq_reject only: frames without their content checksum */
        ZSTD_CCtx_setParameter(sc.cc, ZSTD_c_checksumFlag, 1);
#endif
    }
    const size_t at = out.size(); out.resize(at + ZSTD_compressBound(n));
    const size_t r = ZSTD_compress2(sc.cc, out.data() + at, ZSTD_compressBound(n), p, n);
    if (ZSTD_isError(r)) { out.resize(at); return ~(size_t)0; }
    out.resize(at + r); return r;
}
// one block -> blk (type byte included). 0 ok, -2, -3
inline int enc_block(const uint8_t* s, const Blk& B, std::vector<uint8_t>& blk, EncScratch& sc) {
    blk.clear();
    auto raw = [&]() -> int { blk.push_back(1); return frame_into(sc, s + B.off, B.len, blk) == ~(size_t)0 ? -2 : 0; };
    if (!B.rec) return raw();
    for (auto& v : sc.s) v.clear();
    size_t pos = B.off; const size_t end = B.off + B.len;
    for (uint32_t r = 0; r < B.nrec; r++) {
        const uint8_t* e1 = (const uint8_t*)memchr(s + pos, '\n', end - pos); const size_t q2 = (size_t)(e1 - s) + 1;
        const uint8_t* e2 = (const uint8_t*)memchr(s + q2, '\n', end - q2); const size_t L = (size_t)(e2 - s) - q2, q3 = q2 + L + 1;
        const uint8_t* e3 = (const uint8_t*)memchr(s + q3, '\n', end - q3); const size_t q4 = (size_t)(e3 - s) + 1;
        sc.s[0].insert(sc.s[0].end(), s + pos + 1, e1 + 1);           // name LF
        sc.s[1].insert(sc.s[1].end(), s + q2, s + q2 + L);
        sc.s[2].insert(sc.s[2].end(), s + q3 + 1, e3 + 1);            // plus LF
        sc.s[3].insert(sc.s[3].end(), s + q4, s + q4 + L);
        for (uint32_t v = (uint32_t)L; ; ) { const uint8_t c = v & 0x7f; v >>= 7; sc.s[4].push_back(v ? (uint8_t)(c | 0x80) : c); if (!v) break; }
        pos = q4 + L + 1;
    }
    blk.resize(25); blk[0] = 0; wr32(blk.data() + 1, B.nrec);
    for (int k = 0; k < 5; k++) {
        size_t z = 0;
        if (!sc.s[k].empty()) { z = frame_into(sc, sc.s[k].data(), sc.s[k].size(), blk); if (z == ~(size_t)0) return -2; }
        wr32(blk.data() + 5 + 4 * k, (uint32_t)z); }
    // never larger than the raw block: the bound of aceapex_compress_bound holds (FORMAT_FASTQ 2.3)
    if (blk.size() > 1 + ZSTD_compressBound(B.len)) return raw();
    return 0;
}
}   // namespace axq

// ---- whole archive ----
struct AxFqEnc { const uint8_t* src; const std::vector<axq::Blk>* plan; std::vector<std::vector<uint8_t>>* out; std::atomic<uint32_t> next; std::atomic<int> err; };
static void* ax_fastq_enc_worker(void* arg) {
    AxFqEnc* j = (AxFqEnc*)arg; axq::EncScratch sc;
    try {
        for (;;) { const uint32_t b = j->next.fetch_add(1); if (b >= j->plan->size() || j->err.load()) break;
            const int r = axq::enc_block(j->src, (*j->plan)[b], (*j->out)[b], sc); if (r) { int z = 0; j->err.compare_exchange_strong(z, r); break; } }
    } catch (const std::bad_alloc&) { int z = 0; j->err.compare_exchange_strong(z, -3); } catch (...) { int z = 0; j->err.compare_exchange_strong(z, -2); }
    return nullptr;
}
// src (n >= 1) -> archive at dst: its size, -1 (dst too small), -2, -3. aceapex_compress_bound(n) is enough (FORMAT_FASTQ 2.3)
static int64_t ax_fastq_compress(const uint8_t* src, size_t n, uint8_t* dst, size_t cap, int threads) try {
    if (!axb::little_endian_host() || n == 0) return -2;
    uint32_t bs = axq::BS_DEFAULT;
    { const char* e = ax_getenv("ACEAPEX_BS"); if (e) { const unsigned long v = strtoul(e, 0, 10); if (v >= axq::BS_MIN && v <= axq::BS_MAX) bs = (uint32_t)v; } }   // tuning builds
    std::vector<axq::Blk> plan; axq::plan_blocks(src, n, bs, plan);
    if (plan.empty() || plan.size() > 0xffffffffu) return -2;
    const uint32_t nb = (uint32_t)plan.size();
    std::vector<std::vector<uint8_t>> out(nb);
    AxFqEnc j; j.src = src; j.plan = &plan; j.out = &out; j.next = 0; j.err = 0;
    ax_run_pool(std::max(1, std::min<int>(threads > 0 ? threads : 8, (int)nb)), ax_fastq_enc_worker, &j);
    if (j.err.load()) return j.err.load();
    uint64_t payload = 0; uint32_t maxb = 0;
    for (uint32_t b = 0; b < nb; b++) { payload += out[b].size(); maxb = std::max<uint32_t>(maxb, (uint32_t)plan[b].len); }
    const uint64_t head = 68 + 8 * (uint64_t)nb, total = head + payload;
    if (total > cap) return -1;
    uint8_t* h = dst; memset(h, 0, 68); memcpy(h, "ACEPX2\0\0", 8);
    axq::wr32(h + 8, axq::VERSION); axq::wr64(h + 12, n); axq::wr32(h + 20, bs); axq::wr32(h + 24, nb); axq::wr64(h + 28, OUR_CHECKSUM(src, n));
    axq::wr32(h + 36, axq::PROFILE); axq::wr32(h + 40, maxb); axq::wr64(h + 52, payload);
    uint8_t* p = dst + head;
    for (uint32_t b = 0; b < nb; b++) { axq::wr32(dst + 68 + 8 * (size_t)b, (uint32_t)plan[b].len); axq::wr32(dst + 68 + 8 * (size_t)b + 4, (uint32_t)out[b].size());
        memcpy(p, out[b].data(), out[b].size()); p += out[b].size(); }
    axq::wr32(h + 44, axq::crc32c(dst + 68, 8 * (size_t)nb));
    axq::wr32(h + 48, axq::crc32c(h, 68));                                // computed with bytes 48..51 still zero
    return (int64_t)total;
} catch (const std::bad_alloc&) { return -3; } catch (...) { return -2; }

struct AxFqDec { const axq::Arc* a; uint8_t* dst; uint64_t dst0; uint32_t b0, b1; const uint8_t* gbase; uint64_t gz0; std::atomic<uint32_t> next; std::atomic<int> err; };
static void* ax_fastq_dec_worker(void* arg) {
    AxFqDec* j = (AxFqDec*)arg; const axq::Arc& a = *j->a; axq::DecScratch sc;
    try {
        for (;;) { const uint32_t b = j->next.fetch_add(1); if (b >= j->b1 || j->err.load()) break;
            const uint8_t* blk = j->gbase ? j->gbase + (a.P[b] - j->gz0) : a.pay + a.P[b];
            const int r = axq::dec_block(blk, (size_t)(a.P[b + 1] - a.P[b]), axq::raw_size(a, b), j->dst + (a.R[b] - j->dst0), sc);
            if (r) { int z = 0; j->err.compare_exchange_strong(z, r); } }
    } catch (const std::bad_alloc&) { int z = 0; j->err.compare_exchange_strong(z, -3); } catch (...) { int z = 0; j->err.compare_exchange_strong(z, -2); }
    return nullptr;
}
static int ax_fastq_decode_blocks(const axq::Arc& a, uint32_t b0, uint32_t b1, uint8_t* dst, int threads, const uint8_t* gbase = nullptr, uint64_t gz0 = 0) {
    AxFqDec j; j.a = &a; j.dst = dst; j.dst0 = a.R[b0]; j.b0 = b0; j.b1 = b1; j.gbase = gbase; j.gz0 = gz0; j.next = b0; j.err = 0;
    ax_run_pool(std::max(1, std::min<int>(threads, (int)(b1 - b0))), ax_fastq_dec_worker, &j);
    return j.err.load();
}
static int64_t ax_fastq_decompress(const uint8_t* src, size_t ssz, uint8_t* dst, size_t cap, int threads) try {
    axq::Arc a; if (axq::open(src, ssz, a) != 0) return -2;
    if (a.orig > cap) return -1;
    const int r = ax_fastq_decode_blocks(a, 0, a.nb, dst, ax_decode_budget(threads, a.orig));
    return r ? r : (int64_t)a.orig;
} catch (const std::bad_alloc&) { return -3; }
static int64_t ax_fastq_region(const uint8_t* src, size_t ssz, uint8_t* dst, size_t cap, uint64_t off, uint64_t len) try {
    axq::Arc a; if (axq::open(src, ssz, a) != 0) return -2;
    if (len == 0) return 0;
    if (off > a.orig || len > a.orig - off) return -2;
    if (len > cap) return -1;
    const uint32_t b0 = axq::block_of(a, off), b1 = axq::block_of(a, off + len - 1) + 1;
    std::vector<uint8_t> tmp((size_t)(a.R[b1] - a.R[b0]));
    const int r = ax_fastq_decode_blocks(a, b0, b1, tmp.data(), 1);
    if (r) return r;
    memcpy(dst, tmp.data() + (off - a.R[b0]), (size_t)len);
    return (int64_t)len;
} catch (const std::bad_alloc&) { return -3; }
static int64_t ax_fastq_ranges(const uint8_t* p, size_t ssz, aceapex_range_t* rg, size_t count) try {
    axq::Arc a; if (axq::open(p, ssz, a) != 0) return -2;
    std::vector<size_t> order(count); for (size_t i = 0; i < count; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return rg[x].offset < rg[y].offset; });
    std::vector<uint8_t> blk(a.maxb); uint32_t cur = ~0u; int64_t okn = 0;
    for (size_t oi = 0; oi < count; oi++) {
        aceapex_range_t* r = &rg[order[oi]];
        if (r->length == 0) { r->written = 0; okn++; continue; }
        if (!r->dst || r->offset > a.orig || r->length > a.orig - r->offset) { r->written = -2; continue; }
        uint64_t pos = r->offset; const uint64_t end = r->offset + r->length; uint8_t* out = (uint8_t*)r->dst; int64_t st = 0;
        while (pos < end) {
            const uint32_t b = axq::block_of(a, pos);
            if (b != cur) { cur = ~0u; const int e = ax_fastq_decode_blocks(a, b, b + 1, blk.data(), 1); if (e) { st = e; break; } cur = b; }
            uint64_t take = a.R[b + 1] - pos; if (take > end - pos) take = end - pos;
            memcpy(out, blk.data() + (pos - a.R[b]), (size_t)take); out += take; pos += take;
        }
        r->written = st ? st : (int64_t)r->length; if (!st) okn++;
    }
    return okn;
} catch (const std::bad_alloc&) { return -3; }
// streaming: header + table through rd, then groups of T blocks
static int64_t ax_fastq_stream(aceapex_read_fn rd, void* rctx, aceapex_write_fn wr, void* wctx, int threads, unsigned flags, const uint8_t* h68) try {
    axq::Arc a; if (axq::open_header(h68, a) != 0) return -2;
    const uint64_t head = 68 + 8 * (uint64_t)a.nb;
    auto rdv = [&](std::vector<uint8_t>& v, uint64_t at, uint64_t n) -> bool {
        for (uint64_t o = 0; o < n; ) { const uint64_t k = std::min<uint64_t>(n - o, (uint64_t)1 << 24);
            if (v.size() < o + k) v.resize((size_t)(o + k));
            const int64_t r = rd(rctx, at + o, v.data() + o, (size_t)k); if (r <= 0 || (uint64_t)r > k) return false; o += (uint64_t)r; }
        return true; };
    std::vector<uint8_t> hd; if (!rdv(hd, 0, head)) return -2;
    a.tab = hd.data() + 68;
    if (axq::check_table(a, axq::rd32(h68 + 44)) != 0) return -2;
    const int T = std::max(1, ax_decode_budget(threads, a.orig)); const uint32_t G = (uint32_t)std::min<uint64_t>(a.nb, (uint64_t)T * 16);
    std::vector<uint8_t> zb, ob; int64_t rc = 0;
    XXH3_state_t* xs = nullptr; if (flags & ACEAPEX_STREAM_VERIFY) { xs = XXH3_createState(); if (!xs) return -3; XXH3_64bits_reset(xs); }
    try {
        for (uint32_t b0 = 0; b0 < a.nb && rc == 0; ) {
            const uint32_t b1 = std::min<uint32_t>(a.nb, b0 + G);
            if (!rdv(zb, head + a.P[b0], a.P[b1] - a.P[b0])) { rc = -2; break; }
            ob.resize((size_t)(a.R[b1] - a.R[b0]));
            const int e = ax_fastq_decode_blocks(a, b0, b1, ob.data(), T, zb.data(), a.P[b0]); if (e) { rc = e; break; }
            if (xs) ax_xxh3_update(xs, ob.data(), ob.size());
            if (wr(wctx, ob.data(), ob.size()) != 0) { rc = -1; break; }
            b0 = b1;
        }
    } catch (const std::bad_alloc&) { rc = -3; }
    if (xs) { const uint64_t h = XXH3_64bits_digest(xs); XXH3_freeState(xs); if (rc == 0 && h != a.xxh) rc = -2; }
    return rc ? rc : (int64_t)a.orig;
} catch (const std::bad_alloc&) { return -3; }
