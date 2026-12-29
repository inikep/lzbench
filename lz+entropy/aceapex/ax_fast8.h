// ax_fast8.h - ACEPX2 header version 8 (docs/FORMAT_FAST.md 7; FASTP7-EMBED-1) inside the C++ library and CLI: the encoder of
// level 26 (level 9's parse recoded into absolute-source commands: merge, drop policy, the cap), the block pool for decode with
// the block digests, whole-archive / region / ranges / stream reads. The block decoder and the archive reader are C99, in
// ax_fast.h (axf8_*). Included by aceapex_main.cpp after ax_fast_glue.h.
// Origin: HW's research prototype "fast 9 with the cap" (HW-MISA-WIN-1, formats P7 / AGROUP02); the command layout, the
// extensions and the fallback differ from the prototype as FORMAT_FAST 7 states.
#pragma once
#include <array>

static const int AX_FAST8_LEVEL = 26;   // the public level (and the internal one: ax_level_internal keeps numbers above 20)

namespace axf8 {
static const uint32_t TH = 128;         // a merged run of matches is kept as one match from this length
static const uint32_t ESC = 0x80000000u;
struct M { uint32_t off, src, m; };
struct Scratch { std::vector<M> v; std::vector<uint8_t> ctl, ext; };

static inline void put_cmd(std::vector<uint8_t>& c, uint32_t x) { const size_t i = c.size(); c.resize(i + 4); axf::wr32(c.data() + i, x); }
static inline void ext255(std::vector<uint8_t>& e, uint32_t v) { while (v >= 255) { e.push_back(255); v -= 255; } e.push_back((uint8_t)v); }   // version 3's code
static inline void varint(std::vector<uint8_t>& e, uint32_t v) { while (v >= 128) { e.push_back((uint8_t)((v & 127) | 128)); v >>= 7; } e.push_back((uint8_t)v); }
// one command (FORMAT_FAST 7.3): ll literals, then m bytes from block offset src. A long literal run with a match above 32 bytes
// is two commands.
static void emit(Scratch& s, uint32_t l, uint32_t m, uint32_t src) {
    if (l <= 31 && m <= 32) { put_cmd(s.ctl, l | (m - 1) << 5 | src << 10); return; }
    if (l <= 31) {
        if (m <= 63) put_cmd(s.ctl, ESC | src << 11 | (m - 33) << 6 | l);
        else { put_cmd(s.ctl, ESC | src << 11 | 31u << 6 | l); varint(s.ext, m - 64); }
        return; }
    const uint32_t m1 = m < 32 ? m : 32;
    put_cmd(s.ctl, ESC | src << 11 | (m1 - 1) << 6 | (l < 63 ? l : 63u)); if (l >= 63) ext255(s.ext, l - 63);
    if (m > 32) emit(s, 0, m - 32, src + 32);
}
// One block: its version-3 encoding z (as stored by axf::enc_block at min match mm; our own bytes, trusted) and its n original
// bytes b -> the version-8 commands and extensions for drop policy p (0..4) in s. Returns the stored size of the block
// (header, commands, extensions, literals, pad); *lits = literal bytes, tail included. out != nullptr: the block is appended.
static size_t recode(const uint8_t* z, const uint8_t* b, uint32_t n, uint32_t mm, int p, Scratch& s, std::vector<uint8_t>* out) {
    const uint32_t nt = axf_rd32(z), nx = axf_rd32(z + 4);
    const uint8_t *c = z + AXF_BHDR, *x = c + 4ull * nt, *xe = x + nx;
    s.v.clear(); uint32_t o = 0;
    for (uint32_t j = 0; j < nt; j++, c += 4) {
        const uint32_t t = axf_rd32(c), dist = (t >> 12) + AXF_MIN_DIST; uint32_t l = t & 63u, mc = (t >> 6) & 63u, m; int bad = 0;
        if (l == 63u) l += axf_ext(&x, xe, &bad);
        m = mc == 63u ? AXF_COPY + 1 + axf_ext(&x, xe, &bad) : mc + mm;
        o += l;
        while (m > 32 && m < TH) { s.v.push_back({o, o - dist, 32}); o += 32; m -= 32; }
        s.v.push_back({o, o - dist, m}); o += m;
    }
    s.ctl.clear(); s.ext.clear(); o = 0;
    const size_t base = out ? out->size() : 0; size_t lits = 0;
    std::vector<uint8_t> lit_local; std::vector<uint8_t>* L = out ? &lit_local : nullptr;
    for (size_t j = 0; j < s.v.size(); j++) {
        const uint32_t q = s.v[j].off, src = s.v[j].src, dist = q - src; uint32_t m = s.v[j].m;
        if (m == 32) {                                              // merge: the run continues the same source
            size_t r = j + 1; uint32_t stop = q + m;
            while (r < s.v.size() && s.v[r].off == stop && (s.v[r].off - s.v[r].src == dist || !memcmp(b + stop - dist, b + stop, s.v[r].m))) { stop += s.v[r].m; r++; }
            if (stop - q >= TH) { m = stop - q; j = r - 1; }
        }
        if (p && dist > 32768 && m <= (p == 4 ? 7u + (dist > 131072) + (dist > 262144) : 4u + (uint32_t)p + (dist > 262144)) && q - o + m < 32) continue;   // dropped: literals
        emit(s, q - o, m, src); lits += q - o; if (L) L->insert(L->end(), b + o, b + q); o = q + m;
    }
    const uint32_t tail = n - o; lits += tail;
    const size_t size = AXF_BHDR + s.ctl.size() + s.ext.size() + lits + AXF_PAD;
    if (out) {
        out->resize(base + size); uint8_t* w = out->data() + base;
        axf::wr32(w, (uint32_t)(s.ctl.size() / 4)); axf::wr32(w + 4, (uint32_t)s.ext.size()); axf::wr32(w + 8, tail); w += AXF_BHDR;
        if (!s.ctl.empty()) memcpy(w, s.ctl.data(), s.ctl.size());   // a block without commands: no memcpy from a null pointer (fast8_fuzz, UBSan)
        w += s.ctl.size(); if (!s.ext.empty()) memcpy(w, s.ext.data(), s.ext.size()); w += s.ext.size();
        if (!lit_local.empty()) memcpy(w, lit_local.data(), lit_local.size()); w += lit_local.size(); if (tail) memcpy(w, b + o, tail); w += tail;
        memset(w, 0, AXF_PAD);
    }
    return size;
}

struct Job { const uint8_t* src; size_t n; uint32_t bs, nb, mm; const std::vector<std::vector<uint8_t>>* v3; std::vector<std::vector<uint8_t>>* out;
             std::vector<std::array<uint32_t, 5>>* sizes; std::vector<uint64_t>* sums; int p; std::atomic<uint32_t> next; };
static void* size_worker(void* arg) {       // the stored size of every block under each policy
    Job* j = (Job*)arg; Scratch s;
    for (;;) { const uint32_t b = j->next.fetch_add(1); if (b >= j->nb) break;
        const size_t off = (size_t)b * j->bs; const uint32_t k = (uint32_t)std::min<size_t>(j->bs, j->n - off);
        for (int p = 0; p < 5; p++) (*j->sizes)[b][(size_t)p] = (uint32_t)recode((*j->v3)[b].data(), j->src + off, k, j->mm, p, s, nullptr); }
    return nullptr; }
static void* emit_worker(void* arg) {       // the blocks under the chosen policy, and their digests
    Job* j = (Job*)arg; Scratch s;
    for (;;) { const uint32_t b = j->next.fetch_add(1); if (b >= j->nb) break;
        const size_t off = (size_t)b * j->bs; const uint32_t k = (uint32_t)std::min<size_t>(j->bs, j->n - off);
        (*j->out)[b].clear(); recode((*j->v3)[b].data(), j->src + off, k, j->mm, j->p, s, &(*j->out)[b]);
        (*j->sums)[b] = ax_xxh3_64(j->src + off, k); }
    return nullptr; }
static inline size_t head_size(size_t nb) { return 68 + 8 * (nb + 1) + 8 * nb; }
} // namespace axf8

// worst case for aceapex_compress_bound: the version-3 bound (the cap keeps the blocks at or below their level-9 size) + the digests
static inline size_t ax_fast8_bound(size_t n) { return ax_fast_bound(n) + 8 * ((n + AXF_BLOCK_MAX - 1) / AXF_BLOCK_MAX); }

// src -> a version-8 archive at dst. Returns its size, -1 (dst short), -2 (bad call). *policy: the drop policy taken.
// The policy is chosen once per archive from sums over all blocks (FORMAT_FAST 7.5), so the bytes do not depend on `threads`.
static int64_t ax_fast8_compress(const uint8_t* src, size_t n, int threads, uint8_t* dst, size_t cap, int* policy = nullptr) {
    std::vector<std::vector<uint8_t>> v3, out; axf::Params P; uint32_t bs = 0;
    if (!ax_fast_encode(src, n, 9, threads, v3, P, bs)) return -2;                 // level 9's parse, block by block (version-3 bytes)
    const uint32_t nb = (uint32_t)v3.size(); const int T = std::max(1, std::min<int>(threads > 0 ? threads : 8, (int)nb));
    std::vector<std::array<uint32_t, 5>> sizes(nb); std::vector<uint64_t> sums(nb); out.assign(nb, std::vector<uint8_t>());
    axf8::Job j; j.src = src; j.n = n; j.bs = bs; j.nb = nb; j.mm = P.mm; j.v3 = &v3; j.out = &out; j.sizes = &sizes; j.sums = &sums; j.p = 0; j.next = 0;
    ax_run_pool(T, axf8::size_worker, &j);
    uint64_t s9 = 0, tot[5] = {0, 0, 0, 0, 0};
    for (uint32_t b = 0; b < nb; b++) { s9 += v3[b].size(); for (int p = 0; p < 5; p++) tot[p] += sizes[b][(size_t)p]; }
    int p = 0; for (int k = 4; k >= 1; k--) if (tot[k] <= s9) { p = k; break; }   // the first of 4, 3, 2, 1 inside the cap, else 0 (never above it)
    if (policy) *policy = p;
    j.p = p; j.next = 0; ax_run_pool(T, axf8::emit_worker, &j);
    const size_t head = axf8::head_size(nb); uint64_t payload = 0; for (const auto& b : out) payload += b.size();
    if (head + payload > cap) return -1;
    memset(dst, 0, 68); memcpy(dst, "ACEPX2\0\0", 8);
    axf::wr32(dst + 8, AXF8_VERSION); axf::wr64(dst + 12, (uint64_t)n); axf::wr32(dst + 20, bs); axf::wr32(dst + 24, nb); axf::wr64(dst + 28, OUR_CHECKSUM(src, n));
    axf::wr32(dst + 36, AXF8_PROFILE); axf::wr32(dst + 40, AXF8_MIN_DIST); axf::wr64(dst + 44, payload);
    uint8_t* t = dst + 68; uint64_t o = 0;
    for (uint32_t b = 0; b <= nb; b++) { axf::wr64(t + 8 * (size_t)b, o); if (b < nb) o += out[b].size(); }
    t += 8 * ((size_t)nb + 1); for (uint32_t b = 0; b < nb; b++) axf::wr64(t + 8 * (size_t)b, sums[b]);
    t += 8 * (size_t)nb; for (const auto& b : out) { memcpy(t, b.data(), b.size()); t += b.size(); }
    return (int64_t)(head + payload);
}

// ---- decode -------------------------------------------------------------------------------------------------
// verify: the XXH3-64 of every decoded block against bsum (FORMAT_FAST 7.4). gbase / gz0: a streamed group, as ax_fast_decode_blocks.
// AX_FAST8_NO_SUM: negative control of head_fast8_reject only - the digests are not compared.
struct AxFast8Dec { axf8_arc_t a; uint8_t* dst; uint32_t b0, b1; const uint8_t* gbase; uint64_t gz0; bool verify; std::atomic<uint32_t> next; std::atomic<int> err; };
static void* ax_fast8_dec_worker(void* arg) {
    AxFast8Dec* j = (AxFast8Dec*)arg;
    for (;;) {
        const uint32_t b = j->next.fetch_add(1); if (b >= j->b1 || j->err.load()) break;
        uint8_t* d = j->dst + (size_t)(b - j->b0) * j->a.bs; const uint32_t len = axf8_block_len(&j->a, b);
        const uint64_t o = axf8_boff(&j->a, b), e = axf8_boff(&j->a, b + 1);
        const uint8_t* z = j->gbase ? j->gbase + (o - j->gz0) : j->a.data + o;
        if (!axf8_dec_block(z, (size_t)(e - o), d, len)) { j->err = 1; break; }
#ifndef AX_FAST8_NO_SUM
        if (j->verify && ax_xxh3_64(d, len) != axf8_bsum(&j->a, b)) { j->err = 1; break; }
#endif
    }
    return nullptr;
}
static bool ax_fast8_decode_blocks(const axf8_arc_t& a, uint32_t b0, uint32_t b1, uint8_t* dst, int threads, bool verify,
                                   const uint8_t* gbase = nullptr, uint64_t gz0 = 0) {
    AxFast8Dec j; j.a = a; j.dst = dst; j.b0 = b0; j.b1 = b1; j.gbase = gbase; j.gz0 = gz0; j.verify = verify; j.next = b0; j.err = 0;
    const int T = std::max(1, std::min<int>(threads, (int)(b1 - b0)));
    ax_run_pool(T, ax_fast8_dec_worker, &j);
    return j.err.load() == 0;
}
// the whole archive: orig_size, -2 (bad archive or, with verify, a block digest that differs), -1 (dst short)
static int64_t ax_fast8_decompress(const uint8_t* src, size_t ssz, uint8_t* dst, size_t cap, int threads, bool verify) {
    axf8_arc_t a; if (axf8_open(src, ssz, &a) != 0) return -2;
    if (a.orig > cap) return -1;
    return ax_fast8_decode_blocks(a, 0, a.nb, dst, ax_decode_budget(threads, a.orig), verify) ? (int64_t)a.orig : -2;
}
// bytes [off, off + len): the covering blocks, each checked against its digest, into a scratch buffer; the slice copied out
static int64_t ax_fast8_region(const uint8_t* src, size_t ssz, uint8_t* dst, size_t cap, uint64_t off, uint64_t len) {
    axf8_arc_t a; if (axf8_open(src, ssz, &a) != 0) return -2;
    if (len == 0) return 0;
    if (off > a.orig || len > a.orig - off) return -2;
    if (len > cap) return -1;
    const uint32_t b0 = (uint32_t)(off / a.bs), b1 = (uint32_t)((off + len - 1) / a.bs) + 1;
    uint8_t* tmp = (uint8_t*)malloc((size_t)(b1 - b0) * a.bs); if (!tmp) return -3;
    const bool ok = ax_fast8_decode_blocks(a, b0, b1, tmp, 1, true);
    if (ok) memcpy(dst, tmp + (off - (uint64_t)b0 * a.bs), (size_t)len);
    free(tmp);
    return ok ? (int64_t)len : -2;
}
// a batch of ranges (as ax_fast_ranges): each thread decodes and checks a block once for its consecutive users
struct AxFast8Rg { const axf8_arc_t* a; aceapex_range_t* rg; const size_t* order; size_t n; int T; std::atomic<int> next; std::atomic<size_t> okn; };
static void* ax_fast8_rg_worker(void* arg) {
    AxFast8Rg* j = (AxFast8Rg*)arg; const axf8_arc_t& a = *j->a;
    std::vector<uint8_t> blk((size_t)a.bs); size_t okn = 0;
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
                if (b != cur) { cur = ~0ull; const uint32_t len = axf8_block_len(&a, (uint32_t)b);
                    if (!axf8_dec_block_of(&a, (uint32_t)b, blk.data()) || ax_xxh3_64(blk.data(), len) != axf8_bsum(&a, (uint32_t)b)) { st = -2; break; }
                    cur = b; }
                const uint64_t bst = b * a.bs; uint64_t take = bst + a.bs - pos; if (take > end - pos) take = end - pos;
                memcpy(out, blk.data() + (pos - bst), (size_t)take); out += take; pos += take;
            }
            r->written = st ? st : (int64_t)r->length; if (!st) okn++;
        }
    }
    j->okn.fetch_add(okn);
    return nullptr;
}
static int64_t ax_fast8_ranges(const uint8_t* p, size_t ssz, aceapex_range_t* rg, size_t count, int threads) {
    axf8_arc_t a; if (axf8_open(p, ssz, &a) != 0) return -2;
    std::vector<size_t> order(count); for (size_t i = 0; i < count; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return rg[x].offset < rg[y].offset; });
    AxFast8Rg j; j.a = &a; j.rg = rg; j.order = order.data(); j.n = count;
    const int T0 = ax_decode_budget(threads, a.orig);
    j.T = std::max(1, std::min<int>(T0, (int)std::min<size_t>(count, (size_t)a.nb))); j.next = 0; j.okn = 0;
    ax_run_pool(j.T, ax_fast8_rg_worker, &j);
    return (int64_t)j.okn.load();
}
// streaming decode (as ax_fast_stream): header + both tables through rd, then groups of T blocks. ACEAPEX_STREAM_VERIFY checks
// the digest of every block before its bytes are handed out.
static int64_t ax_fast8_stream(aceapex_read_fn rd, void* rctx, aceapex_write_fn wr, void* wctx, int threads, unsigned flags, const uint8_t* h68) try {
    axf8_arc_t a; if (axf8_open_header(h68, &a) != 0) return -2;
    if (a.payload > ((uint64_t)1 << 62)) return -2;
    const uint64_t need = 68 + 8ull * ((uint64_t)a.nb + 1) + 8ull * a.nb;
    if (need > (uint64_t)SIZE_MAX) return -3;
    auto rdv = [&](std::vector<uint8_t>& v, uint64_t at, uint64_t n) -> bool {   // grows with the bytes that arrive (16 MiB steps)
        for (uint64_t o = 0; o < n; ) { const uint64_t k = std::min<uint64_t>(n - o, (uint64_t)1 << 24);
            if (v.size() < o + k) v.resize((size_t)(o + k));
            const int64_t r = rd(rctx, at + o, v.data() + o, (size_t)k); if (r <= 0 || (uint64_t)r > k) return false; o += (uint64_t)r; }
        return true; };
    std::vector<uint8_t> hd; if (!rdv(hd, 0, need)) return -2;
    if (axf8_open64(hd.data(), need + a.payload, &a) != 0) return -2;            // header + tables; the payload is not touched
    const int T = (int)std::min<uint64_t>((uint64_t)std::max(1, ax_decode_budget(threads, a.orig)), a.nb ? a.nb : 1);
    std::vector<uint8_t> zb, ob((size_t)std::min<uint64_t>((uint64_t)T * a.bs, a.orig)); int64_t rc = 0;
    for (uint32_t b0 = 0; b0 < a.nb && rc == 0; ) {
        const uint32_t b1 = std::min<uint32_t>(a.nb, b0 + (uint32_t)T);
        const uint64_t z0 = axf8_boff(&a, b0), z1 = axf8_boff(&a, b1);
        if (!rdv(zb, need + z0, z1 - z0)) { rc = -2; break; }
        if (!ax_fast8_decode_blocks(a, b0, b1, ob.data(), T, (flags & ACEAPEX_STREAM_VERIFY) != 0, zb.data(), z0)) { rc = -2; break; }
        const size_t n = (size_t)(std::min<uint64_t>((uint64_t)b1 * a.bs, a.orig) - (uint64_t)b0 * a.bs);
        if (wr(wctx, ob.data(), n) != 0) { rc = -1; break; }
        b0 = b1;
    }
    return rc ? rc : (int64_t)a.orig;
} catch (const std::bad_alloc&) { return -3; }
