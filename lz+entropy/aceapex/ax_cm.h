// ax_cm.h - the CM profile (ACEPX2 header version 4, docs/CM-1.md) inside the C++ library and CLI: the container, the memory
// checks made before anything is allocated, the block pool for encode and decode, whole-archive, region, ranges and stream
// decodes. Everything that depends on the model snapshot is behind the contract of src/ax_cm_model.h (docs/CM-1.md 2a);
// this file names no model internals. Included by aceapex_main.cpp after ax_fast_glue.h (ax_run_pool, ax_decode_budget).
#pragma once
#include "ax_cm_model.h"
#include "ax_cm_model_v2.h"   // model 2 = xqbpb core0 rev 53 (2.8.0)
#include "ax_cm_model_v3.h"   // model 3 = xqbpb core0 rev 66 (2.9.0)
#include "ax_cm_model_v4.h"   // model 4 = xqbpb c7 + LS=1 (2.9.0, level 23)

// Library levels of the CM profile (aceapex.h): 21 = the default CM model (2.9.0: model 3), 23 = model 4 (c7 + LS=1, 2.9.0).
static inline bool ax_cm_level(int level) { return level == 21 || level == 23; }

namespace axc {
constexpr uint32_t VERSION = 4, PROFILE = 2, BS_MAX = 1u << 23, BS_DEFAULT = 1u << 23;

// ---- the models this library reads (docs/CM-1.md 2, FORMAT_CM 5): every model it ever shipped, found by the header's
// model_version. A reader refuses an unknown version before allocating anything; the encoder writes one declared version.
// A new model N is a file src/ax_cm_model_vN.h with its own namespaces (axcm_snap_vN, axcm_vN) and the same contract
// (docs/CM-1.md 2a), plus one line in this table - added only when its gates pass. Model 1 is src/ax_cm_model.h.
struct Model {
    uint8_t version, hb; uint64_t model_bytes; const char* snapshot;
    size_t (*m_bound)(size_t n);
    int (*decode)(const uint8_t* blk, size_t len, uint8_t* dst, size_t n, size_t budget);
    size_t (*encode)(const uint8_t* src, size_t n, std::vector<uint8_t>& blk, size_t& need);
};
static const Model kModels[] = {
    { 1, (uint8_t)axcm::AXCM_HB, axcm::AXCM_MODEL_BYTES, axcm::AXCM_SNAPSHOT, axcm::axcm_m_bound, axcm::axcm_decode_block, axcm::axcm_encode_block },
    { 2, (uint8_t)axcm_v2::AXCM_HB, axcm_v2::AXCM_MODEL_BYTES, axcm_v2::AXCM_SNAPSHOT, axcm_v2::axcm_m_bound, axcm_v2::axcm_decode_block, axcm_v2::axcm_encode_block },   // 2.8.0: xqbpb core0 rev 53
    { 3, (uint8_t)axcm_v3::AXCM_HB, axcm_v3::AXCM_MODEL_BYTES, axcm_v3::AXCM_SNAPSHOT, axcm_v3::axcm_m_bound, axcm_v3::axcm_decode_block, axcm_v3::axcm_encode_block },   // 2.9.0: xqbpb core0 rev 66
    { 4, (uint8_t)axcm_v4::AXCM_HB, axcm_v4::AXCM_MODEL_BYTES, axcm_v4::AXCM_SNAPSHOT, axcm_v4::axcm_m_bound, axcm_v4::axcm_decode_block, axcm_v4::axcm_encode_block },   // 2.9.0: xqbpb c7 + LS=1 (level 23)
#ifdef AX_CM_TEST_MODEL2
    AX_CM_TEST_MODEL2,   // test only (verify/repro/cm/model_slot_test.cpp): a stand-in model (version 3) that proves the dispatch
#endif
};
constexpr uint8_t WRITE_VERSION = 3;   // the model the encoder writes (2.9.0: model 3; models 1 and 2 stay readable)
inline const Model* model_of(unsigned v) { for (const Model& m : kModels) if (m.version == v) return &m; return nullptr; }
inline const Model* write_model() { return model_of(WRITE_VERSION); }
constexpr uint8_t L23_VERSION = 4;   // level 23 writes model 4 (2.9.0)
inline const Model* write_model_for(int level) { return model_of(level == 23 ? L23_VERSION : WRITE_VERSION); }
constexpr uint8_t MODEL_VERSION = WRITE_VERSION;   // (name kept for the tests of 2.7.0)
// per decoding thread: model + block buffers as the header declares them (docs/CM-1.md 3). By measurement (G4, 01.12,
// yasha-context ACEAPEX/cm1/PEAK.log, 13 pieces of 4-8 MiB): declared at most 58.93 MiB (real peak at most 44.74 MiB);
// + 25 % = 73.7 MiB, raised to 80 MiB so that every archive the model-v1 encoder can write at 8 MiB blocks fits (its worst
// case: ModelX + stage 2 with m and the case-coded text at their bounds = 77.5 MiB). An API parameter:
// -DACEAPEX_CM_MEM_LIMIT=<bytes>.
#ifndef ACEAPEX_CM_MEM_LIMIT
#define ACEAPEX_CM_MEM_LIMIT (176ull << 20)   // 2.9.0 (word of Yakiv 10.12): model 3 = 150.4 MiB + block buffers (G1 47 pieces: at most 17.45 MiB) -> 176 MiB per thread; models 1, 2, 4 fit in 80
#endif
inline uint32_t model_kib(const Model* md = write_model()) { return (uint32_t)((md->model_bytes + 1023) / 1024); }
// F_max(block_size): F with every stage on and m at the model's bound (docs/CM-1.md 3), in bytes
inline uint64_t fmax_bytes(uint64_t bs, const Model* md = write_model()) { const uint64_t m = md->m_bound((size_t)bs); return 2 * m + 8 + 3 * bs + bs / 16 + (md->version >= 3 ? bs : 0); }   // model 3: + the grouped bytes of rev 59
inline uint32_t rd32(const uint8_t* p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
inline uint64_t rd64(const uint8_t* p) { return (uint64_t)rd32(p) | (uint64_t)rd32(p + 4) << 32; }
inline void wr32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); }
inline void wr64(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i)); }

struct Arc { uint64_t orig = 0, payload = 0, xxh = 0; uint32_t bs = 0, nb = 0, model_kib = 0, block_kib = 0; const uint8_t* tab = nullptr; const uint8_t* pay = nullptr; const Model* md = nullptr; };

inline bool is_v4(const uint8_t* p, size_t n) { return p && n >= 12 && !memcmp(p, "ACEPX2\0\0", 8) && rd32(p + 8) == VERSION; }

// the 68 header bytes: every field, and the memory the archive will ask for, before the table or a model is allocated.
// 0 = valid, -2 = refused (ACEAPEX_ERR_DATA)
inline int open_header(const uint8_t* h, Arc& a) {
    if (!is_v4(h, 68)) return -2;
    a.orig = rd64(h + 12); a.bs = rd32(h + 20); a.nb = rd32(h + 24); a.xxh = rd64(h + 28);
    if (a.orig == 0 || a.bs == 0 || a.bs > BS_MAX) return -2;
    const uint64_t nb = (a.orig + a.bs - 1) / a.bs; if (nb != a.nb) return -2;
    if (rd32(h + 36) != PROFILE) return -2;
    a.model_kib = rd32(h + 40); a.block_kib = rd32(h + 44);
    a.md = model_of(h[48]); if (!a.md) return -2;                                 // a model this library does not have
    if (h[49] != a.md->hb || h[50] || h[51]) return -2;
    a.payload = rd64(h + 52); if (rd64(h + 60) != 0) return -2;
#ifndef AX_CM_HDR_NO_CHECK   // negative control of verify/repro/cm (head_cm_reject, head_cm_memlimit) only
    if (a.model_kib != model_kib(a.md)) return -2;                               // a constant of the model version
    if (a.block_kib == 0 || (uint64_t)a.block_kib * 1024 > fmax_bytes(a.bs, a.md) + 1023) return -2;
    if (((uint64_t)a.model_kib + a.block_kib) * 1024 > (uint64_t)ACEAPEX_CM_MEM_LIMIT) return -2;   // over the per-thread limit
#endif
    if (a.payload < a.nb || a.payload > ((uint64_t)1 << 62)) return -2;          // every block has >= 1 byte
    return 0;
}
inline uint64_t boff(const Arc& a, uint32_t b) { return rd64(a.tab + 8 * (size_t)b); }
inline size_t blen(const Arc& a, uint32_t b) { const uint64_t o = (uint64_t)b * a.bs; return (size_t)std::min<uint64_t>(a.bs, a.orig - o); }
// header + table inside n bytes at p (the payload follows the table); the table is checked whole
inline int open(const uint8_t* p, size_t n, Arc& a) {
    if (!p || n < 68 || open_header(p, a) != 0) return -2;
    const uint64_t head = 68 + 8 * ((uint64_t)a.nb + 1);
    if (head > n || a.payload > (uint64_t)n - head) return -2;
    a.tab = p + 68; a.pay = p + head;
    if (boff(a, 0) != 0 || boff(a, a.nb) != a.payload) return -2;
    for (uint32_t b = 0; b < a.nb; b++) if (boff(a, b + 1) <= boff(a, b)) return -2;   // strictly increasing: no empty block
    return 0;
}
// one block's compressed bytes -> exactly blen(a, b) bytes at dst: the buffers it asks for are checked against the header
// before the model is allocated. 0 ok, -2 refused, -3 allocation failed
inline int dec_block(const Arc& a, uint32_t b, const uint8_t* blk, size_t len, uint8_t* dst) {
    const size_t n = blen(a, b);
#ifndef AX_CM_HDR_NO_CHECK
    const size_t budget = (size_t)a.block_kib * 1024;   // the block buffers the header announced (stage 1 checked first)
#else
    const size_t budget = SIZE_MAX / 4;
#endif
    return a.md->decode(blk, len, dst, n, budget);
}
inline size_t enc_bound(size_t n) { return 5 + n + n / 4 + 64; }   // the plain candidate's buffer (rev 26: m + m/4 + 64); the encoder keeps the smallest
}   // namespace axc

// ---- encode -------------------------------------------------------------------------------------------------
struct AxCmEnc { const uint8_t* src; size_t n; uint32_t bs, nb; std::vector<std::vector<uint8_t>>* blocks; std::vector<size_t>* fneed; std::atomic<uint32_t> next; std::atomic<int> err; const axc::Model* md; };
static void* ax_cm_enc_worker(void* arg) {
    AxCmEnc* j = (AxCmEnc*)arg;
    for (;;) {
        const uint32_t b = j->next.fetch_add(1); if (b >= j->nb || j->err.load()) break;
        const size_t o = (size_t)b * j->bs, k = std::min<size_t>(j->bs, j->n - o);
        try {
            std::vector<uint8_t>& blk = (*j->blocks)[b];
            size_t need = 0; if (!j->md->encode(j->src + o, k, blk, need)) { j->err = -2; break; }
            (*j->fneed)[b] = need;
        } catch (const std::bad_alloc&) { j->err = -3; break; }
    }
    return nullptr;
}
static inline size_t ax_cm_bound(size_t n) {
    const size_t nb = (n + axc::BS_DEFAULT - 1) / axc::BS_DEFAULT;
    return 68 + 8 * (nb + 1) + n + n / 4 + nb * (5 + 64) + 64;
}
// src (n >= 1) -> archive at dst: returns its size, ACEAPEX_ERR_BUFFER (-1), ACEAPEX_ERR_DATA (-2), ACEAPEX_ERR_MEMORY (-3)
static int64_t ax_cm_compress(const uint8_t* src, size_t n, uint8_t* dst, size_t cap, int threads, int level = 21) {
    const axc::Model* md = axc::write_model_for(level);
    uint32_t bs = axc::BS_DEFAULT;
    // tuning builds (the CLI, the repository's tools): ACEAPEX_BS sets the block size, 4096..8 MiB; lzbench ignores it (ax_env.h)
    { const char* e = ax_getenv("ACEAPEX_BS"); if (e) { const unsigned long v = strtoul(e, 0, 10); if (v >= 4096 && v <= axc::BS_MAX) bs = (uint32_t)v; } }
    const uint64_t nb64 = ((uint64_t)n + bs - 1) / bs; if (nb64 == 0 || nb64 > 0xffffffffu) return -2;
    const uint32_t nb = (uint32_t)nb64;
    std::vector<std::vector<uint8_t>> blocks(nb); std::vector<size_t> fneed(nb, 0);
    AxCmEnc j; j.src = src; j.n = n; j.bs = bs; j.nb = nb; j.blocks = &blocks; j.fneed = &fneed; j.next = 0; j.err = 0; j.md = md;
    const int T = std::max(1, std::min<int>(threads > 0 ? threads : 8, (int)nb));
    ax_run_pool(T, ax_cm_enc_worker, &j);
    if (j.err.load()) return j.err.load();
    uint64_t payload = 0; size_t fmax = 0;
    for (uint32_t b = 0; b < nb; b++) { payload += blocks[b].size(); fmax = std::max(fmax, fneed[b]); }
    const uint64_t head = 68 + 8 * ((uint64_t)nb + 1), total = head + payload;
    if (total > cap) return -1;
    const uint64_t block_kib = (fmax + 1023) / 1024;
    if (block_kib > 0xffffffffu || ((uint64_t)axc::model_kib(md) + block_kib) * 1024 > (uint64_t)ACEAPEX_CM_MEM_LIMIT) return -2;   // a reader could not take it
    uint8_t* h = dst; memset(h, 0, 68); memcpy(h, "ACEPX2\0\0", 8);
    axc::wr32(h + 8, axc::VERSION); axc::wr64(h + 12, n); axc::wr32(h + 20, bs); axc::wr32(h + 24, nb); axc::wr64(h + 28, OUR_CHECKSUM(src, n));
    axc::wr32(h + 36, axc::PROFILE); axc::wr32(h + 40, axc::model_kib(md)); axc::wr32(h + 44, (uint32_t)block_kib);
    h[48] = md->version; h[49] = md->hb; axc::wr64(h + 52, payload);
    uint64_t off = 0; uint8_t* p = dst + head;
    for (uint32_t b = 0; b < nb; b++) { axc::wr64(dst + 68 + 8 * (size_t)b, off); memcpy(p + off, blocks[b].data(), blocks[b].size()); off += blocks[b].size(); }
    axc::wr64(dst + 68 + 8 * (size_t)nb, off);
    return (int64_t)total;
}

// ---- decode -------------------------------------------------------------------------------------------------
// gbase: the compressed bytes of the blocks are at gbase + (boff[b] - gz0) (a streamed group), else at a.pay + boff[b]
struct AxCmDec { const axc::Arc* a; uint8_t* dst; uint32_t b0, b1; const uint8_t* gbase; uint64_t gz0; std::atomic<uint32_t> next; std::atomic<int> err; };
static void* ax_cm_dec_worker(void* arg) {
    AxCmDec* j = (AxCmDec*)arg; const axc::Arc& a = *j->a;
    for (;;) {
        const uint32_t b = j->next.fetch_add(1); if (b >= j->b1 || j->err.load()) break;
        const uint64_t o = axc::boff(a, b), e = axc::boff(a, b + 1);
        const uint8_t* blk = j->gbase ? j->gbase + (o - j->gz0) : a.pay + o;
        const int r = axc::dec_block(a, b, blk, (size_t)(e - o), j->dst + (size_t)(b - j->b0) * a.bs);
        if (r) { int z = 0; j->err.compare_exchange_strong(z, r); }
    }
    return nullptr;
}
static int ax_cm_decode_blocks(const axc::Arc& a, uint32_t b0, uint32_t b1, uint8_t* dst, int threads, const uint8_t* gbase = nullptr, uint64_t gz0 = 0) {
    AxCmDec j; j.a = &a; j.dst = dst; j.b0 = b0; j.b1 = b1; j.gbase = gbase; j.gz0 = gz0; j.next = b0; j.err = 0;
    const int T = std::max(1, std::min<int>(threads, (int)(b1 - b0)));
    ax_run_pool(T, ax_cm_dec_worker, &j);
    return j.err.load();
}
static int64_t ax_cm_decompress(const uint8_t* src, size_t ssz, uint8_t* dst, size_t cap, int threads) {
    axc::Arc a; if (axc::open(src, ssz, a) != 0) return -2;
    if (a.orig > cap) return -1;
    const int r = ax_cm_decode_blocks(a, 0, a.nb, dst, ax_decode_budget(threads, a.orig));
    return r ? r : (int64_t)a.orig;
}
static int64_t ax_cm_region(const uint8_t* src, size_t ssz, uint8_t* dst, size_t cap, uint64_t off, uint64_t len) {
    axc::Arc a; if (axc::open(src, ssz, a) != 0) return -2;
    if (len == 0) return 0;
    if (off > a.orig || len > a.orig - off) return -2;
    if (len > cap) return -1;
    const uint32_t b0 = (uint32_t)(off / a.bs), b1 = (uint32_t)((off + len - 1) / a.bs) + 1;
    std::vector<uint8_t> tmp((size_t)(std::min<uint64_t>((uint64_t)b1 * a.bs, a.orig) - (uint64_t)b0 * a.bs));
    const int r = ax_cm_decode_blocks(a, b0, b1, tmp.data(), 1);
    if (r) return r;
    memcpy(dst, tmp.data() + (off - (uint64_t)b0 * a.bs), (size_t)len);
    return (int64_t)len;
}
// ranges: in offset order on one thread, each block decoded once for its consecutive users
static int64_t ax_cm_ranges(const uint8_t* p, size_t ssz, aceapex_range_t* rg, size_t count) {
    axc::Arc a; if (axc::open(p, ssz, a) != 0) return -2;
    std::vector<size_t> order(count); for (size_t i = 0; i < count; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return rg[x].offset < rg[y].offset; });
    std::vector<uint8_t> blk((size_t)a.bs); uint64_t cur = ~0ull; int64_t okn = 0;
    for (size_t oi = 0; oi < count; oi++) {
        aceapex_range_t* r = &rg[order[oi]];
        if (r->length == 0) { r->written = 0; okn++; continue; }
        if (!r->dst || r->offset > a.orig || r->length > a.orig - r->offset) { r->written = -2; continue; }
        uint64_t pos = r->offset; const uint64_t end = r->offset + r->length; uint8_t* out = (uint8_t*)r->dst; int64_t st = 0;
        while (pos < end) {
            const uint64_t b = pos / a.bs;
            if (b != cur) { cur = ~0ull; const int e = ax_cm_decode_blocks(a, (uint32_t)b, (uint32_t)b + 1, blk.data(), 1); if (e) { st = e; break; } cur = b; }
            const uint64_t bst = b * a.bs; uint64_t take = bst + a.bs - pos; if (take > end - pos) take = end - pos;
            memcpy(out, blk.data() + (pos - bst), (size_t)take); out += take; pos += take;
        }
        r->written = st ? st : (int64_t)r->length; if (!st) okn++;
    }
    return okn;
}
// streaming: header + table through rd (buffers grow with the bytes that arrive), then groups of T blocks
static int64_t ax_cm_stream(aceapex_read_fn rd, void* rctx, aceapex_write_fn wr, void* wctx, int threads, unsigned flags, const uint8_t* h68) try {
    axc::Arc a; if (axc::open_header(h68, a) != 0) return -2;
    const uint64_t head = 68 + 8 * ((uint64_t)a.nb + 1);
    if (head > (uint64_t)SIZE_MAX) return -3;
    auto rdv = [&](std::vector<uint8_t>& v, uint64_t at, uint64_t n) -> bool {
        for (uint64_t o = 0; o < n; ) { const uint64_t k = std::min<uint64_t>(n - o, (uint64_t)1 << 24);
            if (v.size() < o + k) v.resize((size_t)(o + k));
            const int64_t r = rd(rctx, at + o, v.data() + o, (size_t)k); if (r <= 0 || (uint64_t)r > k) return false; o += (uint64_t)r; }
        return true; };
    std::vector<uint8_t> hd; if (!rdv(hd, 0, head)) return -2;
    a.tab = hd.data() + 68;
    if (axc::boff(a, 0) != 0 || axc::boff(a, a.nb) != a.payload) return -2;
    for (uint32_t b = 0; b < a.nb; b++) if (axc::boff(a, b + 1) <= axc::boff(a, b)) return -2;
    const int T = (int)std::min<uint64_t>((uint64_t)std::max(1, ax_decode_budget(threads, a.orig)), a.nb);
    std::vector<uint8_t> zb, ob((size_t)std::min<uint64_t>((uint64_t)T * a.bs, a.orig)); int64_t rc = 0;
    XXH3_state_t* xs = nullptr; if (flags & ACEAPEX_STREAM_VERIFY) { xs = XXH3_createState(); if (!xs) return -3; XXH3_64bits_reset(xs); }
    try {
        for (uint32_t b0 = 0; b0 < a.nb && rc == 0; ) {
            const uint32_t b1 = std::min<uint32_t>(a.nb, b0 + (uint32_t)T);
            const uint64_t z0 = axc::boff(a, b0), z1 = axc::boff(a, b1);
            if (!rdv(zb, head + z0, z1 - z0)) { rc = -2; break; }
            const int e = ax_cm_decode_blocks(a, b0, b1, ob.data(), T, zb.data(), z0); if (e) { rc = e; break; }
            const size_t n = (size_t)(std::min<uint64_t>((uint64_t)b1 * a.bs, a.orig) - (uint64_t)b0 * a.bs);
            if (xs) ax_xxh3_update(xs, ob.data(), n);
            if (wr(wctx, ob.data(), n) != 0) { rc = -1; break; }
            b0 = b1;
        }
    } catch (const std::bad_alloc&) { rc = -3; }
    if (xs) { const uint64_t h = XXH3_64bits_digest(xs); XXH3_freeState(xs); if (rc == 0 && h != a.xxh) rc = -2; }
    return rc ? rc : (int64_t)a.orig;
} catch (const std::bad_alloc&) { return -3; }
