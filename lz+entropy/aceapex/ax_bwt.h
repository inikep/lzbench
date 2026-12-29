// ax_bwt.h - the BWT profile: ACEPX2 header version 5, profile 3, library level 22 (2.8.0, BWT-1, docs/FORMAT_BWT.md); header
// version 7 (BWT-TAR-1, FORMAT_BWT 6): the same blocks cut along the records of a tar archive - variable block lengths up to
// 64 MiB in a second table, its own per-thread memory limit and a total one that bounds the decoding threads.
// Container as the CM profile's (src/ax_cm.h): 68-byte header with its own CRC32C, a block table of num_blocks + 1 offsets with
// a CRC32C, blocks that are stored (kind 0) or a C2BWT001 frame of H2.32 (kind 1, src/bwt). The block codec is compiled only
// with AX_BWT: separate units in the project's Makefile, CMake and package, or compiled into aceapex_api.cpp's own unit when that
// file is built alone (TurboBench; src/ax_bwt_cfg.h, AX_BWT_EMBED). A library without it (AX_NO_BWT, a 32-bit target, the files
// absent as in lzbench) refuses level 22 and version 5 with ACEAPEX_ERR_DATA.
// Every check of the header, the table and a frame's buffers comes before the allocation it guards; no exception of the block
// codec leaves this file (std::bad_alloc -> -3, anything else -> -2).
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <vector>
#ifdef AX_BWT
#include "bwt/archive_h23.hpp"   // the codec: src/bwt/*.cpp and third_party/libsais/src/libsais.c, separate units (the Makefile's BWT_OBJS)
#include "ax_cld2.h"             // block method 2 of version 7 (CLD2, FORMAT_BWT 6.5): DENSE-L's parse with predicted literals
#endif

static inline bool ax_bwt_level(int level) { return level == 22; }   // internal and public number (>= 21 is not swapped)

namespace axb {
constexpr uint32_t VERSION = 5, PROFILE = 3, BS_MAX = 1u << 23, BS_DEFAULT = 1u << 23;
// version 7 (BWT-TAR-1): blocks of 1 .. BS7_MAX bytes; the encoder cuts only at the end of a tar record (header + data + padding)
// and closes a block once it holds TAR_MIN bytes or before a record of TAR_MIN bytes or more (such a record gets its own block)
constexpr uint32_t VERSION7 = 7, BS7_MAX = 1u << 26, TAR_MIN = 1u << 23;
// FORMAT_BWT 3: the largest buffer set one block decoder may hold, per thread (the CM profile's limit; the worst block of
// 8 MiB a release encoder writes needs about 75 MiB). A reader built with -DACEAPEX_BWT_MEM_LIMIT=<bytes> takes another.
#ifndef ACEAPEX_BWT_MEM_LIMIT
#define ACEAPEX_BWT_MEM_LIMIT (80ull << 20)
#endif
inline uint32_t rd32(const uint8_t* p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
inline uint64_t rd64(const uint8_t* p) { return (uint64_t)rd32(p) | (uint64_t)rd32(p + 4) << 32; }
inline void wr32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); }
inline void wr64(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i)); }
// CRC-32C (Castagnoli 0x1EDC6F41, reflected 0x82F63B78; "123456789" -> 0xE3069283), one byte at a time
inline uint32_t crc32c(const uint8_t* p, size_t n, uint32_t crc = 0) {
    static const std::array<uint32_t, 256> T = [] { std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u))); t[i] = c; }
        return t; }();
    crc = ~crc; while (n--) crc = (crc >> 8) ^ T[(crc ^ *p++) & 255u]; return ~crc;
}
inline bool little_endian_host() { const uint16_t v = 1; uint8_t b; memcpy(&b, &v, 1); return b == 1; }
inline bool is_v5(const uint8_t* p, size_t n) { return p && n >= 12 && !memcmp(p, "ACEPX2\0\0", 8) && rd32(p + 8) == VERSION; }
inline bool is_v7(const uint8_t* p, size_t n) { return p && n >= 12 && !memcmp(p, "ACEPX2\0\0", 8) && rd32(p + 8) == VERSION7; }
inline bool is_bwt(const uint8_t* p, size_t n) { return is_v5(p, n) || is_v7(p, n); }
inline uint64_t mem_limit() { return (uint64_t)ACEAPEX_BWT_MEM_LIMIT; }
// FORMAT_BWT 6.3: version 7's limits - per decoding thread (a block of 64 MiB needs up to about 10 x 64 MiB) and in all: the threads
// that decode at once are at most ACEAPEX_BWT7_TOTAL_MEM / (mem_kib KiB), at least 1. Readers built with other values take those.
#ifndef ACEAPEX_BWT7_MEM_LIMIT
#define ACEAPEX_BWT7_MEM_LIMIT (640ull << 20)
#endif
#ifndef ACEAPEX_BWT7_TOTAL_MEM
#define ACEAPEX_BWT7_TOTAL_MEM (2048ull << 20)
#endif
inline uint64_t mem_limit7() { return (uint64_t)ACEAPEX_BWT7_MEM_LIMIT; }
inline uint64_t limit_probe() { return (uint64_t)ACEAPEX_BWT7_MEM_LIMIT; }

// bs: version 5 the block size, version 7 the largest block's size; stab (version 7): num_blocks + 1 original offsets
struct Arc { uint64_t orig = 0, payload = 0, xxh = 0; uint32_t ver = 0, bs = 0, nb = 0, mem_kib = 0; const uint8_t* tab = nullptr; const uint8_t* stab = nullptr; const uint8_t* pay = nullptr; };
inline uint64_t head_size(uint32_t ver, uint32_t nb) { return 68 + (ver == VERSION7 ? 16 : 8) * ((uint64_t)nb + 1); }

// the 68 header bytes: 0 valid, -2 refused (ACEAPEX_ERR_DATA)
inline int open_header(const uint8_t* h, Arc& a) {
#ifndef AX_BWT
    (void)h; (void)a; return -2;            // this library has no BWT codec
#else
    if (!is_bwt(h, 68) || !little_endian_host()) return -2;
    uint8_t z[68]; memcpy(z, h, 68); memset(z + 48, 0, 4);
#ifndef AX_BWT_HDR_NO_CHECK   // negative control of verify/repro/bwt only
    if (crc32c(z, 68) != rd32(h + 48)) return -2;
#endif
    a.ver = rd32(h + 8); a.orig = rd64(h + 12); a.bs = rd32(h + 20); a.nb = rd32(h + 24); a.xxh = rd64(h + 28);
    if (a.ver == VERSION) {
        if (a.orig == 0 || a.bs == 0 || a.bs > BS_MAX) return -2;
        if ((a.orig + a.bs - 1) / a.bs != a.nb) return -2;
    } else {                                                            // version 7: nb blocks of 1 .. bs bytes cover orig exactly
        if (a.orig == 0 || a.bs == 0 || a.bs > BS7_MAX || a.nb == 0 || a.nb > a.orig || (uint64_t)a.nb * a.bs < a.orig) return -2;
    }
    if (rd32(h + 36) != PROFILE) return -2;
    a.mem_kib = rd32(h + 40);
#ifndef AX_BWT_HDR_NO_CHECK
    if ((uint64_t)a.mem_kib * 1024 > (a.ver == VERSION ? mem_limit() : mem_limit7())) return -2;   // over the per-thread limit, before any buffer
#endif
    a.payload = rd64(h + 52); if (rd64(h + 60) != 0) return -2;
    if (a.payload < a.nb || a.payload > ((uint64_t)1 << 62)) return -2;
    return 0;
#endif
}
inline uint64_t boff(const Arc& a, uint32_t b) { return rd64(a.tab + 8 * (size_t)b); }
// where block b starts in the original, and its decoded size
inline uint64_t sorig(const Arc& a, uint32_t b) { return a.ver == VERSION7 ? rd64(a.stab + 8 * (size_t)b) : std::min<uint64_t>((uint64_t)b * a.bs, a.orig); }
inline size_t blen(const Arc& a, uint32_t b) { return (size_t)(sorig(a, b + 1) - sorig(a, b)); }
// the block that holds original byte pos (pos < orig)
inline uint32_t block_at(const Arc& a, uint64_t pos) {
    if (a.ver != VERSION7) return (uint32_t)(pos / a.bs);
    uint32_t lo = 0, hi = a.nb - 1; while (lo < hi) { const uint32_t m = lo + (hi - lo + 1) / 2; if (sorig(a, m) <= pos) lo = m; else hi = m - 1; }
    return lo;
}
// the table at a.tab (num_blocks + 1 offsets): CRC, start, end, strictly increasing
// version 7: the original table at a.stab too, under the same CRC: offs'[0] = 0, strictly increasing, offs'[nb] = orig, each block
// at most bs and the largest exactly bs (FORMAT_BWT 6.1)
inline int check_table(const Arc& a, uint32_t table_crc) {
#ifndef AX_BWT_HDR_NO_CHECK
    if (crc32c(a.tab, (size_t)(head_size(a.ver, a.nb) - 68)) != table_crc) return -2;
#else
    (void)table_crc;
#endif
    if (boff(a, 0) != 0 || boff(a, a.nb) != a.payload) return -2;
    for (uint32_t b = 0; b < a.nb; b++) if (boff(a, b + 1) <= boff(a, b)) return -2;
    if (a.ver == VERSION7) {
        if (sorig(a, 0) != 0 || sorig(a, a.nb) != a.orig) return -2;
        uint64_t mx = 0;
        for (uint32_t b = 0; b < a.nb; b++) { const uint64_t s0 = sorig(a, b), s1 = sorig(a, b + 1); if (s1 <= s0 || s1 - s0 > a.bs) return -2; mx = std::max(mx, s1 - s0); }
        if (mx != a.bs) return -2;
    }
    return 0;
}
// a whole archive of exactly n bytes at p
inline int open(const uint8_t* p, size_t n, Arc& a) {
    if (!p || n < 68 || open_header(p, a) != 0) return -2;
    const uint64_t head = head_size(a.ver, a.nb);
    if (head > n || a.payload != (uint64_t)n - head) return -2;        // FORMAT_BWT 1 / 6.1: the archive is exactly head + payload
    a.tab = p + 68; a.stab = a.ver == VERSION7 ? p + 68 + 8 * ((size_t)a.nb + 1) : nullptr; a.pay = p + head;
    return check_table(a, rd32(p + 44));
}
// a failure message of the block codec -> -3 (an allocation: std::bad_alloc caught inside the codec, libsais status -2) or -2
inline int codec_err(const std::string& e) {
    return e.find("allocation failed") != std::string::npos || e.find("bad_alloc") != std::string::npos || (e.size() >= 10 && e.compare(e.size() - 10, 10, "failed: -2") == 0) ? -3 : -2; }
// FORMAT_BWT 3: the buffers a C2BWT001 frame's decode takes, from its own fields (0 if the frame header is too short)
inline uint64_t frame_need(const uint8_t* f, size_t len) {
    if (len < 64 || memcmp(f, "C2BWT001", 8)) return 0;
    const uint64_t orig_n = rd32(f + 8), trans_n = rd32(f + 12), entropy_n = rd32(f + 20), filter = rd32(f + 32);
    return 5 * (trans_n + 1) + 2 * entropy_n + (filter ? 2 : 1) * orig_n + ((uint64_t)1 << 20);
}
// one block -> exactly blen(a, b) bytes at dst. 0 ok, -2 refused, -3 allocation failed
inline int dec_block(const Arc& a, uint32_t b, const uint8_t* blk, size_t len, uint8_t* dst) {
#ifndef AX_BWT
    (void)a; (void)b; (void)blk; (void)len; (void)dst; return -2;
#else
    const size_t n = blen(a, b);
    if (len < 1) return -2;
    if (blk[0] == 0) {                                                  // stored: CRC32C, then exactly n original bytes
        if (len != 5 + n || crc32c(blk + 5, n) != rd32(blk + 1)) return -2;
        memcpy(dst, blk + 5, n); return 0;
    }
    if (blk[0] == 2 && a.ver == VERSION7) {                             // FORMAT_BWT 6.5: method 2, CLD2 (version 7 only)
        const uint64_t nd = axcl::need(n);
#ifndef AX_BWT_HDR_NO_CHECK
        if (nd > (uint64_t)a.mem_kib * 1024) return -2;                  // before the record's buffers
#endif
        try { return axcl::decode(blk + 1, len - 1, dst, n); } catch (const std::bad_alloc&) { return -3; } catch (...) { return -2; }
    }
    if (blk[0] != 1) return -2;                                         // FORMAT_BWT 2: kinds 0 and 1; 6.1: in version 7 kind 2 (above) and
                                                                        // 3..255 reserved for further block methods - refused
    const uint8_t* f = blk + 1; const size_t flen = len - 1;
    const uint64_t need = frame_need(f, flen); if (need == 0) return -2;
#ifndef AX_BWT_HDR_NO_CHECK
    if (need > (uint64_t)a.mem_kib * 1024) return -2;                    // before the frame's buffers
#endif
    if (rd32(f + 8) != n) return -2;
    try {
        const crown2h23::Bytes frame(f, f + flen); crown2h23::Bytes out; std::string err;
        if (!crown2h23::decode(frame, (uint32_t)n, out, err)) return codec_err(err);
        if (out.size() != n) return -2;
        memcpy(dst, out.data(), n); return 0;
    } catch (const std::bad_alloc&) { return -3; } catch (...) { return -2; }
#endif
}
// one block of n >= 1 bytes -> blk (kind byte included): the smaller complete frame of V3 and QFCdf (ties V3) over H2.32's three
// filters, a frame whose need is above the limit left out, and the stored block when it is smaller. need = its decode buffers.
// 0 ok, -2 failed, -3 allocation failed
// FORMAT_BWT 6.5, the encoder's choice of method 2 (version 7 only; not a reader rule): CLD2 replaces the block's record when
// 100 x (1 + its record) <= 101 x the record of method 0 / 1 (HW-CROWN-LAB-1's local rule). A block above PROBE_MIN is first probed:
// three slices of PROBE_SLICE bytes (start, middle, end) are coded both ways and CLD2 is coded in full only when its sample is at most
// PROBE_PCT % of the BWT sample (110: chosen on the DEV-2 and HOLD-2 tars, where the samples of the blocks CLD2 wins are <= 87 %) - this keeps the coding speed of level 22 where CLD2 loses anyway. Tuning builds: ACEAPEX_BWT7_CLD =
// off (never), force (always, when CLD2 codes), noprobe (no probe).
constexpr uint64_t PROBE_MIN = 2u << 20, PROBE_SLICE = 512u << 10, PROBE_PCT = 110;   // 110: DEV-2 + HOLD-2 tars - the winners' samples <= 87 %
inline int enc_block(const uint8_t* src, size_t n, std::vector<uint8_t>& blk, uint64_t& need, uint64_t limit = mem_limit(), bool cld = false);
inline bool cld_wins(const uint8_t* src, size_t n, size_t bwt_rec, std::vector<uint8_t>& rec, bool force) {
#ifdef AX_BWT
    const char* m = ax_getenv("ACEAPEX_BWT7_CLD");
    if (m && !strcmp(m, "off")) return false;
    if (!(m && !strcmp(m, "noprobe")) && !force && n > PROBE_MIN) {
        std::vector<uint8_t> smp; smp.reserve(3 * PROBE_SLICE);
        for (int k = 0; k < 3; k++) { const size_t o = k == 0 ? 0 : k == 1 ? (n - PROBE_SLICE) / 2 : n - PROBE_SLICE; smp.insert(smp.end(), src + o, src + o + PROBE_SLICE); }
        std::vector<uint8_t> sb, sc; uint64_t sn = 0;
        if (enc_block(smp.data(), smp.size(), sb, sn, limit_probe(), false) != 0 || !axcl::encode(smp.data(), smp.size(), sc)) return false;
        if (100 * (1 + sc.size()) > PROBE_PCT * sb.size()) return false;
    }
    if (!axcl::encode(src, n, rec)) return false;
    return force || 100 * (1 + rec.size()) <= 101 * bwt_rec;
#else
    (void)src; (void)n; (void)bwt_rec; (void)rec; (void)force; return false;
#endif
}
inline int enc_block(const uint8_t* src, size_t n, std::vector<uint8_t>& blk, uint64_t& need, uint64_t limit, bool cld) {
#ifndef AX_BWT
    (void)src; (void)n; (void)blk; (void)need; (void)limit; (void)cld; return -2;
#else
    try {
        const crown2h23::Bytes in(src, src + n); crown2h23::Bytes best; uint64_t best_need = 0; std::string err;
        // TRINITY-BWTENC-1: one preprocess + one BWT per filter for both coders (encode_pair); selection unchanged
        // version 5: V3 and QFCdf (the release pair). Version 7 (BWT-TAR-1 step 4, FORMAT_BWT 6.6): also QF, QF4, QF6 (frame entropy ids
        // 1..3, read by every BWT reader) - taken only when the smallest of them is at least ALT_PERMYRIAD / 100 % smaller than the pair's
        // best frame, since they decode about 2x slower than QFCdf on x86 (about the same on ARM). Tuning builds: ACEAPEX_BWT7_ALT=off.
        constexpr uint64_t ALT_PERMYRIAD = 125;
        const crown2h23::Entropy ents[5] = {crown2h23::Entropy::V3, crown2h23::Entropy::QFCdf, crown2h23::Entropy::QF, crown2h23::Entropy::QF4, crown2h23::Entropy::QF6};
        const char* am = ax_getenv("ACEAPEX_BWT7_ALT"); const int ne = cld && !(am && !strcmp(am, "off")) ? 5 : 2;
        crown2h23::Bytes frs[5]; crown2h23::ArchiveChoice chs[5];
        if (!crown2h23::encode_pair(in, ents, ne, frs, chs, err)) return codec_err(err);
        crown2h23::Bytes alt; uint64_t alt_need = 0;
        for (int e = 2; e < ne; e++) { const uint64_t nd = frame_need(frs[e].data(), frs[e].size()); if (nd == 0 || nd > limit) continue; if (alt.empty() || frs[e].size() < alt.size()) { alt.swap(frs[e]); alt_need = nd; } }
        for (int e = 0; e < 2; e++) {
            crown2h23::Bytes& fr = frs[e];
            // a failed encode is an error of the call, never a skipped candidate: the archive bytes must not depend on memory
            const uint64_t nd = frame_need(fr.data(), fr.size());
            if (nd == 0 || nd > limit) continue;
            if (best.empty() || fr.size() < best.size()) { best.swap(fr); best_need = nd; }
        }
        if (!alt.empty() && (best.empty() || 10000 * (best.size() - std::min(best.size(), alt.size())) >= ALT_PERMYRIAD * best.size())) { best.swap(alt); best_need = alt_need; }
        blk.clear();
        if (!best.empty() && 1 + best.size() < 5 + n) { blk.reserve(1 + best.size()); blk.push_back(1); blk.insert(blk.end(), best.begin(), best.end()); need = best_need; }
        else { blk.resize(5 + n); blk[0] = 0; wr32(blk.data() + 1, crc32c(src, n)); memcpy(blk.data() + 5, src, n); need = 0; }
        if (cld) {   // version 7: method 2 when it wins (FORMAT_BWT 6.5)
            const char* m = ax_getenv("ACEAPEX_BWT7_CLD"); std::vector<uint8_t> rec;
            if (axcl::need(n) <= limit && cld_wins(src, n, blk.size(), rec, m && !strcmp(m, "force"))) { blk.clear(); blk.reserve(1 + rec.size()); blk.push_back(2); blk.insert(blk.end(), rec.begin(), rec.end()); need = axcl::need(n); }
        }
        return 0;
    } catch (const std::bad_alloc&) { return -3; } catch (...) { return -2; }
#endif
}
// BWT-TAR-1: the blocks of a tar (FORMAT_BWT 6.2). A record is a 512-byte header whose checksum (bytes 148..155, octal) is the sum of
// its bytes with that field read as spaces and whose size (bytes 124..135, octal) is valid, then the data padded to 512 bytes. Cuts
// fall only at record ends: before a record of TAR_MIN bytes or more when the block holds something, and after a record once the block
// holds TAR_MIN bytes; a stretch above BS7_MAX is cut in pieces of BS7_MAX. The records left after the last cut form one more block;
// what follows the last record (the end blocks, anything else) joins the last block when it is shorter than TAR_MIN and fits, else it
// is cut the same way. starts: block starts + n; an empty result = not a tar (its first 512 bytes are not a record).
inline bool tar_record(const uint8_t* h, uint64_t& size) {
    unsigned sum = 0; for (int i = 0; i < 512; i++) sum += (i >= 148 && i < 156) ? 32u : h[i];
    uint64_t ck = 0; int k = 148, dg = 0; while (k < 156 && h[k] == ' ') k++;
    for (; k < 156 && h[k] >= '0' && h[k] <= '7'; k++, dg++) ck = ck * 8 + (uint64_t)(h[k] - '0');
    if (!dg || ck != sum) return false;
    size = 0; k = 124; dg = 0; while (k < 136 && h[k] == ' ') k++;
    for (; k < 136 && h[k] >= '0' && h[k] <= '7'; k++, dg++) size = size * 8 + (uint64_t)(h[k] - '0');
    return dg > 0;
}
inline std::vector<uint64_t> tar_blocks(const uint8_t* p, uint64_t n) {
    std::vector<uint64_t> st; uint64_t o = 0, start = 0, sz = 0;
    auto cut = [&](uint64_t end) { while (end - start > BS7_MAX) { st.push_back(start); start += BS7_MAX; } if (end > start) { st.push_back(start); start = end; } };
    while (n - o >= 512 && tar_record(p + o, sz)) {
        if (sz > n) break;
        const uint64_t span = 512 + (sz + 511) / 512 * 512; if (span > n - o) break;
        if (span >= TAR_MIN && o > start) cut(o);
        o += span; if (o - start >= TAR_MIN) cut(o);
    }
    if (o == 0) return st;
    if (o > start) cut(o);
    if (n > start) { if (!st.empty() && n - start < TAR_MIN && n - st.back() <= BS7_MAX) start = n; else cut(n); }
    st.push_back(n); return st;
}
}   // namespace axb

// ---- encode -------------------------------------------------------------------------------------------------
struct AxBwtEnc { const uint8_t* src; size_t n; uint32_t bs, nb; const std::vector<uint64_t>* starts; uint64_t limit; std::vector<std::vector<uint8_t>>* blocks; std::vector<uint64_t>* need; std::atomic<uint32_t> next; std::atomic<int> err; };
static void* ax_bwt_enc_worker(void* arg) {
    AxBwtEnc* j = (AxBwtEnc*)arg;
    for (;;) {
        const uint32_t b = j->next.fetch_add(1); if (b >= j->nb || j->err.load()) break;
        const size_t o = j->starts ? (size_t)(*j->starts)[b] : (size_t)b * j->bs, k = j->starts ? (size_t)((*j->starts)[b + 1] - (*j->starts)[b]) : std::min<size_t>(j->bs, j->n - o);
        const int r = axb::enc_block(j->src + o, k, (*j->blocks)[b], (*j->need)[b], j->limit, j->starts != nullptr);
        if (r) { int z = 0; j->err.compare_exchange_strong(z, r); break; }
    }
    return nullptr;
}
// the stored block bounds every block: 5 + n; blocks counted at 4 KiB, the smallest ACEAPEX_BS of tuning builds. Version 7: every
// block but the last two holds at least one 512-byte record, so at most n / 512 + 2 blocks, each with two table entries
static inline size_t ax_bwt_bound(size_t n) { const size_t nb = (n + 4095) / 4096, n7 = n / 512 + 2; return std::max(68 + 8 * (nb + 1) + n + 5 * nb + 64, 68 + 16 * (n7 + 1) + n + 5 * n7 + 64); }
// src (n >= 1) -> archive at dst: its size, -1 (dst too small), -2, -3
static int64_t ax_bwt_compress(const uint8_t* src, size_t n, uint8_t* dst, size_t cap, int threads) {
#ifndef AX_BWT
    (void)src; (void)n; (void)dst; (void)cap; (void)threads; return -2;
#else
    if (!axb::little_endian_host()) return -2;
    uint32_t bs = axb::BS_DEFAULT; bool tuned = false;
    { const char* e = ax_getenv("ACEAPEX_BS"); if (e) { const unsigned long v = strtoul(e, 0, 10); if (v >= 4096 && v <= axb::BS_MAX) { bs = (uint32_t)v; tuned = true; } } }   // tuning builds
    // BWT-TAR-1: a tar whose record cuts give another layout than blocks of bs is written as version 7; anything else as version 5
    std::vector<uint64_t> starts; bool v7 = false;
    if (!tuned) { starts = axb::tar_blocks(src, n);
        for (size_t b = 0; b + 1 < starts.size() && !v7; b++) v7 = starts[b] != (uint64_t)b * bs || starts[b + 1] - starts[b] != std::min<uint64_t>(bs, n - starts[b]);
        if (!starts.empty() && starts.size() - 1 != ((uint64_t)n + bs - 1) / bs) v7 = true; }
    const uint64_t nb64 = v7 ? starts.size() - 1 : ((uint64_t)n + bs - 1) / bs; if (nb64 == 0 || nb64 > 0xffffffffu) return -2;
    const uint32_t nb = (uint32_t)nb64;
    if (v7) { uint64_t mx = 0; for (uint32_t b = 0; b < nb; b++) mx = std::max<uint64_t>(mx, starts[b + 1] - starts[b]); bs = (uint32_t)mx; }
    const uint64_t limit = v7 ? axb::mem_limit7() : axb::mem_limit();
    std::vector<std::vector<uint8_t>> blocks(nb); std::vector<uint64_t> need(nb, 0);
    AxBwtEnc j; j.src = src; j.n = n; j.bs = bs; j.nb = nb; j.starts = v7 ? &starts : nullptr; j.limit = limit; j.blocks = &blocks; j.need = &need; j.next = 0; j.err = 0;
    ax_run_pool(std::max(1, std::min<int>(threads > 0 ? threads : 8, (int)nb)), ax_bwt_enc_worker, &j);
    if (j.err.load()) return j.err.load();
    uint64_t payload = 0, nmax = 0;
    for (uint32_t b = 0; b < nb; b++) { payload += blocks[b].size(); nmax = std::max(nmax, need[b]); }
    const uint64_t head = axb::head_size(v7 ? axb::VERSION7 : axb::VERSION, nb), total = head + payload;
    if (total > cap) return -1;
    const uint64_t mem_kib = std::max<uint64_t>(1, (nmax + 1023) / 1024);
    if (mem_kib * 1024 > limit) return -2;
    uint8_t* h = dst; memset(h, 0, 68); memcpy(h, "ACEPX2\0\0", 8);
    axb::wr32(h + 8, v7 ? axb::VERSION7 : axb::VERSION); axb::wr64(h + 12, n); axb::wr32(h + 20, bs); axb::wr32(h + 24, nb); axb::wr64(h + 28, OUR_CHECKSUM(src, n));
    axb::wr32(h + 36, axb::PROFILE); axb::wr32(h + 40, (uint32_t)mem_kib); axb::wr64(h + 52, payload);
    uint64_t off = 0; uint8_t* p = dst + head;
    for (uint32_t b = 0; b < nb; b++) { axb::wr64(dst + 68 + 8 * (size_t)b, off); memcpy(p + off, blocks[b].data(), blocks[b].size()); off += blocks[b].size(); }
    axb::wr64(dst + 68 + 8 * (size_t)nb, off);
    if (v7) for (uint32_t b = 0; b <= nb; b++) axb::wr64(dst + 68 + 8 * ((size_t)nb + 1) + 8 * (size_t)b, starts[b]);
    axb::wr32(h + 44, axb::crc32c(dst + 68, (size_t)(head - 68)));
    axb::wr32(h + 48, axb::crc32c(h, 68));                                // computed with bytes 48..51 still zero
    return (int64_t)total;
#endif
}

// ---- decode -------------------------------------------------------------------------------------------------
struct AxBwtDec { const axb::Arc* a; uint8_t* dst; uint32_t b0, b1; const uint8_t* gbase; uint64_t gz0; std::atomic<uint32_t> next; std::atomic<int> err; };
static void* ax_bwt_dec_worker(void* arg) {
    AxBwtDec* j = (AxBwtDec*)arg; const axb::Arc& a = *j->a;
    for (;;) {
        const uint32_t b = j->next.fetch_add(1); if (b >= j->b1 || j->err.load()) break;
        const uint64_t o = axb::boff(a, b), e = axb::boff(a, b + 1);
        const uint8_t* blk = j->gbase ? j->gbase + (o - j->gz0) : a.pay + o;
        const int r = axb::dec_block(a, b, blk, (size_t)(e - o), j->dst + (size_t)(axb::sorig(a, b) - axb::sorig(a, j->b0)));
        if (r) { int z = 0; j->err.compare_exchange_strong(z, r); }
    }
    return nullptr;
}
static int ax_bwt_decode_blocks(const axb::Arc& a, uint32_t b0, uint32_t b1, uint8_t* dst, int threads, const uint8_t* gbase = nullptr, uint64_t gz0 = 0) {
    AxBwtDec j; j.a = &a; j.dst = dst; j.b0 = b0; j.b1 = b1; j.gbase = gbase; j.gz0 = gz0; j.next = b0; j.err = 0;
    if (a.ver == axb::VERSION7) threads = (int)std::max<uint64_t>(1, std::min<uint64_t>((uint64_t)std::max(1, threads), (uint64_t)ACEAPEX_BWT7_TOTAL_MEM / std::max<uint64_t>(1, (uint64_t)a.mem_kib * 1024)));   // FORMAT_BWT 6.3
    ax_run_pool(std::max(1, std::min<int>(threads, (int)(b1 - b0))), ax_bwt_dec_worker, &j);
    return j.err.load();
}
static int64_t ax_bwt_decompress(const uint8_t* src, size_t ssz, uint8_t* dst, size_t cap, int threads) {
    axb::Arc a; if (axb::open(src, ssz, a) != 0) return -2;
    if (a.orig > cap) return -1;
    const int r = ax_bwt_decode_blocks(a, 0, a.nb, dst, ax_decode_budget(threads, a.orig));
    if (r) return r;
    return OUR_CHECKSUM(dst, (size_t)a.orig) == a.xxh ? (int64_t)a.orig : -2;   // the blocks' CRC32C do not bind their order
}
static int64_t ax_bwt_region(const uint8_t* src, size_t ssz, uint8_t* dst, size_t cap, uint64_t off, uint64_t len) try {
    axb::Arc a; if (axb::open(src, ssz, a) != 0) return -2;
    if (len == 0) return 0;
    if (off > a.orig || len > a.orig - off) return -2;
    if (len > cap) return -1;
    const uint32_t b0 = axb::block_at(a, off), b1 = axb::block_at(a, off + len - 1) + 1;
    std::vector<uint8_t> tmp((size_t)(axb::sorig(a, b1) - axb::sorig(a, b0)));
    const int r = ax_bwt_decode_blocks(a, b0, b1, tmp.data(), 1);
    if (r) return r;
    memcpy(dst, tmp.data() + (off - axb::sorig(a, b0)), (size_t)len);
    return (int64_t)len;
} catch (const std::bad_alloc&) { return -3; }
static int64_t ax_bwt_ranges(const uint8_t* p, size_t ssz, aceapex_range_t* rg, size_t count) try {
    axb::Arc a; if (axb::open(p, ssz, a) != 0) return -2;
    std::vector<size_t> order(count); for (size_t i = 0; i < count; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return rg[x].offset < rg[y].offset; });
    std::vector<uint8_t> blk((size_t)std::min<uint64_t>(a.bs, a.orig)); uint64_t cur = ~0ull; int64_t okn = 0;
    for (size_t oi = 0; oi < count; oi++) {
        aceapex_range_t* r = &rg[order[oi]];
        if (r->length == 0) { r->written = 0; okn++; continue; }
        if (!r->dst || r->offset > a.orig || r->length > a.orig - r->offset) { r->written = -2; continue; }
        uint64_t pos = r->offset; const uint64_t end = r->offset + r->length; uint8_t* out = (uint8_t*)r->dst; int64_t st = 0;
        while (pos < end) {
            const uint64_t b = axb::block_at(a, pos);
            if (b != cur) { cur = ~0ull; const int e = ax_bwt_decode_blocks(a, (uint32_t)b, (uint32_t)b + 1, blk.data(), 1); if (e) { st = e; break; } cur = b; }
            const uint64_t bst = axb::sorig(a, (uint32_t)b); uint64_t take = axb::sorig(a, (uint32_t)b + 1) - pos; if (take > end - pos) take = end - pos;
            memcpy(out, blk.data() + (pos - bst), (size_t)take); out += take; pos += take;
        }
        r->written = st ? st : (int64_t)r->length; if (!st) okn++;
    }
    return okn;
} catch (const std::bad_alloc&) { return -3; }
// streaming: header + table through rd, then groups of T blocks (the archive's total size is not known here)
static int64_t ax_bwt_stream(aceapex_read_fn rd, void* rctx, aceapex_write_fn wr, void* wctx, int threads, unsigned flags, const uint8_t* h68) try {
    axb::Arc a; if (axb::open_header(h68, a) != 0) return -2;
    const uint64_t head = axb::head_size(a.ver, a.nb);
    if (head > (uint64_t)SIZE_MAX) return -3;
    auto rdv = [&](std::vector<uint8_t>& v, uint64_t at, uint64_t n) -> bool {
        for (uint64_t o = 0; o < n; ) { const uint64_t k = std::min<uint64_t>(n - o, (uint64_t)1 << 24);
            if (v.size() < o + k) v.resize((size_t)(o + k));
            const int64_t r = rd(rctx, at + o, v.data() + o, (size_t)k); if (r <= 0 || (uint64_t)r > k) return false; o += (uint64_t)r; }
        return true; };
    std::vector<uint8_t> hd; if (!rdv(hd, 0, head)) return -2;
    a.tab = hd.data() + 68; a.stab = a.ver == axb::VERSION7 ? hd.data() + 68 + 8 * ((size_t)a.nb + 1) : nullptr;
    if (axb::check_table(a, axb::rd32(h68 + 44)) != 0) return -2;
    int T = (int)std::min<uint64_t>((uint64_t)std::max(1, ax_decode_budget(threads, a.orig)), a.nb);
    if (a.ver == axb::VERSION7) T = (int)std::max<uint64_t>(1, std::min<uint64_t>((uint64_t)T, (uint64_t)ACEAPEX_BWT7_TOTAL_MEM / std::max<uint64_t>(1, (uint64_t)a.mem_kib * 1024)));   // FORMAT_BWT 6.3
    std::vector<uint8_t> zb, ob((size_t)std::min<uint64_t>((uint64_t)T * a.bs, a.orig)); int64_t rc = 0;
    XXH3_state_t* xs = nullptr; if (flags & ACEAPEX_STREAM_VERIFY) { xs = XXH3_createState(); if (!xs) return -3; XXH3_64bits_reset(xs); }
    try {
        for (uint32_t b0 = 0; b0 < a.nb && rc == 0; ) {
            const uint32_t b1 = std::min<uint32_t>(a.nb, b0 + (uint32_t)T);
            const uint64_t z0 = axb::boff(a, b0), z1 = axb::boff(a, b1);
            if (!rdv(zb, head + z0, z1 - z0)) { rc = -2; break; }
            const int e = ax_bwt_decode_blocks(a, b0, b1, ob.data(), T, zb.data(), z0); if (e) { rc = e; break; }
            const size_t n = (size_t)(axb::sorig(a, b1) - axb::sorig(a, b0));
            if (xs) ax_xxh3_update(xs, ob.data(), n);
            if (wr(wctx, ob.data(), n) != 0) { rc = -1; break; }
            b0 = b1;
        }
    } catch (const std::bad_alloc&) { rc = -3; }
    if (xs) { const uint64_t h = XXH3_64bits_digest(xs); XXH3_freeState(xs); if (rc == 0 && h != a.xxh) rc = -2; }
    return rc ? rc : (int64_t)a.orig;
} catch (const std::bad_alloc&) { return -3; }
