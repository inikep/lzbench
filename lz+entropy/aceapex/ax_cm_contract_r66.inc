// ax_cm_contract_r66.inc - the contract section (docs/CM-1.md 2a) of the CM models whose snapshot is xqbpb core0 rev 66 or a
// build of the same source with other compile-time switches (model 3 = rev 66; model 4 = c7 + LS=1). Included by
// src/ax_cm_model_v3.h and src/ax_cm_model_v4.h right after their snapshot, with:
//   AXCM_SNAPSHOT_NS      the snapshot's namespace          AXCM_CONTRACT_NS   this section's namespace
//   AXCM_CONTRACT_SNAPSHOT  the snapshot's name (string)     AXCM_CONTRACT_HEAP the measured heap of new ModelX, bytes
// The archive format, the encoder's candidates and the decoder's bounds are the same for every such model; only the model
// (its tables and inputs, set by the snapshot's own switches) differs.
// ---- contract section (docs/CM-1.md 2a) for model v3 = xqbpb core0 rev 66 (tag model-v3-r66) -----------------------------
// Written in ACEAPEX from rev 66's encode_one / decode_one / main (the c and d paths) on memory buffers, as model 2's section:
// the coded bytes are rev 66's (axcm_encode_block writes the archive rev 66 writes, its 8-byte n included; axcm_decode_block
// reads it), and a second layer of bounds over rev 66's own decoder checks: every read against the block, every write
// against n, m against axcm_m_bound(n), the record regions, the W1 weights and the ELF-grouping spans against the bytes left,
// header words against 32 bytes, varints against the block end, unknown bits of n and of the length word refused, and every
// inverse transform (dictionary with the escape byte, escape dictionary, case, indentation, closing tags, re-wrap - the same
// functions as rev 53, re-written in model 2's section with an output limit - and rev 59's ELF section grouping) bounded.
// No test switch (EVF_*) and no trace is read here (the snapshot's Model destructor still reads EVF_HPSTAT: diagnostics only).
// Model flags: rev 66 passes slot 7 (rev 51), the ELF class context (rev 58), the shape (G1) and skip (G3) contexts to the
// Model constructor through the mutable globals g_s7, g_ec, g_sh, g_sk, and sets them around its encoder trials. This section
// never writes them (blocks code on several threads): a Model is constructed with all four 0 and then gets its flags and
// set_bases(), which is what the constructor does with the globals set (set_bases reads only the model's own state).
// Block of model 3 (FORMAT_CM 4, model_version 3) = rev 66's archive of the block, byte for byte:
//   u64 n (bits 0..33 = the block's length n; bit 60 ELF class context, 61 shape, 62 skip; every other bit 0) |
//   mode byte (rev 53's bits) | with the dictionary or CRLF bits: the length word (as model 2) | record regions | W1 table | coded
//   bytes;  or, ELF section grouping (rev 59): u64 n (no flag bit) | 0x26 | varint S | S x (varint gap, varint len, class 0..4) |
//   varint bl | a non-grouped block of model 3 of the grouped bytes (bl bytes, its own u64 n = n).
namespace AXCM_CONTRACT_NS {
using namespace AXCM_SNAPSHOT_NS;

constexpr const char* AXCM_SNAPSHOT = AXCM_CONTRACT_SNAPSHOT;
// model state of one block decoder: heap of new ModelX (mallinfo2, g++ 11.4 -O2, ace-core; the large tables 2 MiB-aligned), per model
// The header's model_mem_kib is a constant of the model version, the same on every host: the heap plus sizeof(ModelX) on
// x86-64 (5 696 B for models 3 and 4). sizeof(ModelX) is smaller with 32-bit pointers (armv7: 5 488 B), which with sizeof here
// moved model 3's KiB by one and made armv7 write and refuse other header bytes (CI arm, 11.12). A host whose ModelX were
// larger would hold more than the header declares: refused at compile time.
constexpr size_t AXCM_MODELX_BYTES_X64 = 5696;
static_assert(sizeof(ModelX) <= AXCM_MODELX_BYTES_X64, "ModelX larger than on x86-64: model_mem_kib would understate the model");
constexpr size_t AXCM_MODEL_BYTES = (size_t)(AXCM_CONTRACT_HEAP) + AXCM_MODELX_BYTES_X64;
constexpr unsigned AXCM_HB = HB;

struct Flags { bool s7 = false, sh = false, sk = false, ec = false; };
// Owner of a Model or a ModelX (Model has no virtual destructor: a ModelX is deleted as a ModelX), flags as above
struct MPtr { Model* p = nullptr; bool x = false;
    MPtr(bool ex, Flags f) : p(ex ? static_cast<Model*>(new ModelX()) : new Model()), x(ex) {
        if (f.s7 || f.sh || f.sk || f.ec) { p->s7 = (U8)f.s7; p->sh = (U8)f.sh; p->sk = (U8)f.sk; p->ec_on = (U8)f.ec; p->set_bases(); } }
    ~MPtr() { reset(); }
    void reset() { if (x) delete static_cast<ModelX*>(p); else delete p; p = nullptr; }
    Model* get() const { return p; } Model* operator->() const { return p; } Model& operator*() const { return *p; }
    MPtr(const MPtr&) = delete; MPtr& operator=(const MPtr&) = delete; };
enum : unsigned { M_W1 = 1, M_E8 = 2, M_DICT = 4, M_ESC = 8, M_X86 = 16, M_SQL = 32, M_CASE = 64, M_CRLF = 128, M_GROUP = 0x26 };

inline void axcm_init() { static const bool once = (init_tables(), true); (void)once; }

// m for an n-byte block: rev 66's decoder bound (2 n + 2^20)
inline size_t axcm_m_bound(size_t n) { return 2 * n + ((size_t)1 << 20); }

inline bool mode_ok(unsigned md) { const bool recd = (md & M_X86) && (md & M_SQL);
    return !((md & M_SQL) && !recd && (md & 0x5E)) && !((md & M_CASE) && !(md & M_DICT)); }

inline bool varint(const uint8_t*& p, const uint8_t* end, size_t& v) {
    v = 0; for (int s = 0; s < 35; s += 7) { if (p >= end) return false; const uint8_t b = *p++; v |= (size_t)(b & 127) << s;
        if (!(b & 128)) return v <= 0xFFFFFFFFu; }
    return false;
}

inline bool read_words(const U8*& p, const U8* end, size_t k, bool fc, std::vector<std::string>& v) {
    std::string pv;
    for (size_t i = 0; i < k; ++i) { size_t pre = 0; if (fc) { if (p >= end) return false; pre = *p++; if (pre > pv.size()) pre = pv.size(); }
        const U8* s = p; while (p < end && *p != '\n') ++p; if (p >= end) return false;
        if (pre + (size_t)(p - s) > 32) return false;
        std::string w = pv.substr(0, pre) + std::string((const char*)s, p - s); v.push_back(w); pv.swap(w); ++p; }
    return true;
}
// rev 53 dict_decode (rev 48: L2 = 0 -> escape byte E, then L2; E + byte = that byte) with bounds (output <= lim)
inline bool dict_decode_b(const std::vector<U8>& in, std::vector<U8>& out, size_t lim) {
    if (in.size() < 33) return false;
    std::vector<U8> U; for (int c = 0; c < 256; ++c) if (in[c >> 3] >> (c & 7) & 1) U.push_back((U8)c);
    int L2 = in[32]; const U8* p = in.data() + 33; const U8* end = in.data() + in.size(); int E = -1;
    if (L2 == 0) { if (in.size() < 35) return false; E = in[33]; L2 = in[34]; p += 2; if (in[E >> 3] >> (E & 7) & 1) return false; }
    if (L2 < 1 || (size_t)L2 > U.size()) return false;
    const size_t n1 = U.size() - L2, n2 = (size_t)L2 * 256;
    size_t k1v, k2; if (!varint(p, end, k1v) || !varint(p, end, k2)) return false;
    const bool fc = HFC && (k1v & 1); const size_t k1 = HFC ? k1v >> 1 : k1v; if (k1 > n1 || k2 > n2) return false;
    std::vector<std::string> w1, w2; if (!read_words(p, end, k1, fc, w1) || !read_words(p, end, k2, fc, w2)) return false;
    int idx[256]; for (int c = 0; c < 256; ++c) idx[c] = -1; for (size_t k = 0; k < U.size(); ++k) idx[U[k]] = (int)k;
    out.clear(); out.reserve(std::min(lim, (size_t)32 * in.size()));
    while (p < end) {
        const U8 c = *p++;
        if ((int)c == E) { if (p >= end || out.size() >= lim) return false; out.push_back(*p++); continue; }
        const int k = idx[c];
        if (k < 0) { if (out.size() >= lim) return false; out.push_back(c); continue; }
        const std::string* w;
        if ((size_t)k < n1) { if ((size_t)k >= w1.size()) return false; w = &w1[k]; }
        else { if (p >= end) return false; const size_t j = (size_t)(k - n1) * 256 + *p++; if (j >= w2.size()) return false; w = &w2[j]; }
        if (w->size() > lim - out.size()) return false;
        out.insert(out.end(), w->begin(), w->end());
    }
    return true;
}
// rev 53 esc_decode (= rev 31.1) with bounds
inline bool esc_decode_b(const std::vector<U8>& in, std::vector<U8>& out, size_t lim) {
    if (in.size() < 3) return false;
    const int sch = in[0], e = in[1]; const U8* p = in.data() + 2; const U8* end = in.data() + in.size();
    if (sch < 1 || sch > 3) return false;
    size_t k; if (!varint(p, end, k) || k > 65280) return false;
    std::vector<std::string> w; if (!read_words(p, end, k, false, w)) return false;
    out.clear(); out.reserve(std::min(lim, (size_t)32 * in.size()));
    while (p < end) {
        const U8 c = *p++; if (c != e) { if (out.size() >= lim) return false; out.push_back(c); continue; }
        if (p >= end) return false; const U8 b = *p++;
        if (b == 255) { if (out.size() >= lim) return false; out.push_back((U8)e); continue; }
        size_t j;
        if (sch == 1) j = b;
        else if (sch == 2) { if (p >= end) return false; j = (size_t)b * 256 + *p++; }
        else if (b < 224) j = b; else { if (p >= end) return false; j = 224 + (size_t)(b - 224) * 256 + *p++; }
        if (j >= w.size() || w[j].size() > lim - out.size()) return false;
        out.insert(out.end(), w[j].begin(), w[j].end());
    }
    return true;
}
// rev 53 cap_decode (= rev 31.1, with rev 27's escape form "E E 0") with bounds
inline bool cap_decode_b(const std::vector<U8>& in, std::vector<U8>& out, size_t lim) {
    if (in.empty()) return false; const size_t n = in.size(); out.clear(); out.reserve(std::min(n, lim));
    if (n >= 3 && in[1] == in[0] && in[2] == 0) {
        const U8 E = in[0];
        for (size_t i = 3; i < n;) {
            if (out.size() >= lim) return false;
            if (in[i] != E) { out.push_back(in[i++]); continue; }
            if (i + 1 >= n) return false; const U8 k = in[i + 1]; i += 2;
            if (k == 0) { out.push_back(E); continue; }
            if (i >= n || !is_letter(in[i])) return false;
            if (k == 1) out.push_back((U8)(in[i++] & 0xDF));
            else if (k == 2) { while (i < n && is_letter(in[i])) { if (out.size() >= lim) return false; out.push_back((U8)(in[i++] & 0xDF)); } }
            else return false;
        }
        return true;
    }
    const U8 M = in[0];
    for (size_t i = 1; i < n;) {
        if (out.size() >= lim) return false;
        if (in[i] != M) { out.push_back(in[i++]); continue; }
        if (i + 1 < n && in[i + 1] == M) { i += 2; if (i >= n || !is_letter(in[i])) return false;
            while (i < n && is_letter(in[i])) { if (out.size() >= lim) return false; out.push_back((U8)(in[i++] & 0xDF)); } }
        else { ++i; if (i >= n || !is_letter(in[i])) return false; out.push_back((U8)(in[i++] & 0xDF)); }
    }
    return true;
}
// rev 53 ind_decode with bounds
inline bool ind_decode_b(const std::vector<U8>& in, std::vector<U8>& out, size_t lim) {
    if (in.size() < 5) return false; const U8 S = in[0], U = in[1], D = in[2], E = in[3]; const size_t u = in[4];
    if (u < 1 || u > 16 || S == U || S == D || S == E || U == D || U == E || D == E) return false;
    out.clear(); out.reserve(std::min(lim, in.size() + in.size() / 8)); size_t prev = 0; bool bol = true; const size_t n = in.size();
    for (size_t i = 5; i < n;) {
        if (bol) { bol = false; size_t k = 0;
            if (in[i] == S || in[i] == U || in[i] == D) { if (in[i] == D && prev < u) return false; k = in[i] == S ? prev : in[i] == U ? prev + u : prev - u;
                if (k == 0 || k > 4096 || k > lim - out.size()) return false; out.insert(out.end(), k, (U8)' '); ++i; }
            else while (i < n && in[i] == ' ') { if (out.size() >= lim) return false; out.push_back(' '); ++k; ++i; }
            const bool blank = k == 0 && (i >= n || in[i] == '\n'); if (!blank) prev = k; continue; }
        U8 c = in[i++]; if (c == E) { if (i >= n) return false; c = in[i++]; if (c != S && c != U && c != D && c != E) return false;
            if (out.size() >= lim) return false; out.push_back(c); continue; }
        if (c == S || c == U || c == D) return false; if (out.size() >= lim) return false; out.push_back(c); if (c == '\n') bol = true; }
    return true;
}
// rev 53 xcl_decode with bounds
inline bool xcl_decode_b(const std::vector<U8>& in, std::vector<U8>& out, size_t lim) {
    if (in.empty()) return false; const U8 C = in[0]; out.clear(); out.reserve(std::min(lim, in.size() + in.size() / 4)); XTag t;
    for (size_t i = 1; i < in.size(); ++i) {
        if (in[i] == C) { if (t.st.empty()) return false; const std::string s = "</" + t.st.back() + ">"; if (s.size() > lim - out.size()) return false;
            for (char ch : s) { out.push_back((U8)ch); t.feed((U8)ch); } }
        else { if (out.size() >= lim) return false; out.push_back(in[i]); t.feed(in[i]); } }
    return true;
}
// rev 53 wrap_decode with bounds (never longer than its input)
inline bool wrap_decode_b(const std::vector<U8>& in, std::vector<U8>& out, int W, int X, size_t lim) {
    out.clear(); out.reserve(std::min(lim, in.size())); size_t col = 0; const size_t n = in.size();
    for (size_t i = 0; i < n; ++i) { const U8 c = in[i]; if (out.size() >= lim) return false;
        if ((int)c == X) { if (i + 1 >= n || in[i + 1] != ' ') return false; out.push_back(' '); col += 1; ++i; }
        else if (c == ' ') { if (col + 1 + wr_len(in.data(), i + 1, n, X) > (size_t)W) { out.push_back('\n'); col = 0; } else { out.push_back(' '); col += 1; } }
        else if (c == '\n') { out.push_back('\n'); col = 0; }
        else { out.push_back(c); col += (c & 0xC0) != 0x80; } }
    return true;
}
inline void release(std::vector<U8>& v) { std::vector<U8>().swap(v); }

// the header of a non-grouped block: u64 n with its flags, mode, length word, regions
struct BlkHdr { unsigned mode = 0; size_t m = 0; size_t hdr = 0; Flags f; bool wrd = false, xcd = false, icd = false; int wW = 0, wX = 0;
                std::vector<ModelX::Reg> regs; };
inline uint64_t rd64le(const uint8_t* p) { uint64_t w = 0; for (int i = 0; i < 8; ++i) w |= (uint64_t)p[i] << (8 * i); return w; }
inline bool parse_hdr(const uint8_t* blk, size_t len, size_t n, BlkHdr& h) {
    if (len < 9) return false;
    const uint64_t nf = rd64le(blk);
    h = BlkHdr();
    h.f.ec = EC && (nf >> 60 & 1); h.f.sh = SH && (nf >> 61 & 1); h.f.sk = SK && (nf >> 62 & 1);
    if ((nf & ~((7ull << 60))) != (uint64_t)n) return false;                // second layer: n is the block's length, bits 34..59 and 63 are 0
    h.mode = blk[8]; if (h.mode == M_GROUP || !mode_ok(h.mode)) return false;
    h.m = n; h.hdr = 9;
    const bool dict = h.mode & M_DICT;
    if (h.mode & (M_DICT | M_CRLF)) { if (len < 17) return false;
        const uint64_t w = rd64le(blk + 9); h.hdr = 17;
        if (w >> 60 & 1) { if (!dict) return false; h.xcd = true; }
        if (w >> 59 & 1) { if (!dict) return false; h.icd = true; }
        if (w >> 62 & 1) { if (!dict) return false; h.wrd = true; h.f.s7 = RC && (w >> 61 & 1); h.wW = (int)(w >> 48 & 0xFF); h.wX = (int)(w >> 40 & 0xFF);
            if (w >> 56 & 0x07) return false; }                             // second layer: bits 56..58 are never written
        else if ((w >> 40 & 0x7FFFF) || (w >> 61 & 1)) return false;       // W, X (40..55), 56..58 and slot 7 (61) only with the re-wrap
        if (w >> 63) return false;
        h.m = (size_t)(w & (((uint64_t)1 << 40) - 1)); }
    if (h.m > axcm_m_bound(n)) return false;
    if (!(h.mode & (M_DICT | M_CRLF)) && h.m != n) return false;
    if ((h.mode & M_CRLF) && !dict && h.m > n) return false;
    const bool recd = (h.mode & M_X86) && (h.mode & M_SQL), xc = h.mode & M_X86, qcd = (h.mode & M_SQL) && !recd;
    if (REC && xc && !qcd) {
        const uint8_t* q = blk + h.hdr; const uint8_t* qe = blk + len; size_t k;
        if (!varint(q, qe, k) || k > h.m / 4096 + 1) return false;
        uint64_t last = 0; h.regs.reserve(k);
        for (size_t i = 0; i < k; ++i) { size_t d, l, st; if (!varint(q, qe, d) || !varint(q, qe, l) || !varint(q, qe, st)) return false;
            if (st == 0 || st > 64 || l == 0 || last + d + l > h.m) return false;
            h.regs.push_back({(U32)(last + d), (U32)l, (U32)st}); last += d + l; }
        h.hdr = (size_t)(q - blk);
    }
    return true;
}
// stage 1 of a non-grouped block (as model 2): the model's history (m + 8), its output m unless it writes the block itself,
// the regions; stage 2 (the model freed): the largest (input + output) of the inverse-transform chain
inline size_t stage1_of(const BlkHdr& h) {
    const bool direct = !(h.mode & (M_DICT | M_CRLF));
    return (h.m + 8) + (direct ? 0 : h.m) + 2 * h.regs.size() * sizeof(ModelX::Reg);
}
// the grouping header (rev 59): spans in order, inside n; the inner block at *inner (bl bytes)
struct GrpHdr { std::vector<GSpan> sp; const uint8_t* inner = nullptr; size_t bl = 0; };
inline bool parse_grp(const uint8_t* blk, size_t len, size_t n, GrpHdr& g) {
    if (len < 9 || rd64le(blk) != (uint64_t)n || blk[8] != M_GROUP || !SG) return false;   // the grouped block carries no flag bit
    const U8* q = blk + 9; const U8* qe = blk + len; size_t S = 0;
    if (!get_varint_b(q, qe, S) || S == 0 || S > n / 16 + 16) return false;
    if (S > (size_t)(qe - q) / 3) return false;                                // second layer: >= 3 bytes per span before allocating
    g.sp.resize(S); size_t p = 0;
    for (size_t i = 0; i < S; ++i) { size_t gap = 0, l = 0;
        if (!get_varint_b(q, qe, gap) || !get_varint_b(q, qe, l) || q >= qe || l == 0 || gap > n || l > n || p + gap + l > n) return false;
        const U8 c = *q++; if (c > 4) return false; g.sp[i] = {p + gap, l, c}; p += gap + l; }
    size_t bl = 0; if (!get_varint_b(q, qe, bl) || bl != (size_t)(qe - q)) return false;
    if (bl >= 9 && q[8] == M_GROUP) return false;                               // one level only
    g.inner = q; g.bl = bl; return true;
}
// rev 59's gs_ungroup with the output written into dst (exactly n bytes): spans checked again against the grouped bytes
inline bool ungroup_b(const uint8_t* g, size_t n, const std::vector<GSpan>& sp, uint8_t* dst) {
    size_t cs[6] = {0, 0, 0, 0, 0, 0}; for (const GSpan& x : sp) { if (x.len > n) return false; cs[x.cls + 1] += x.len; }
    for (int c = 1; c < 6; ++c) { cs[c] += cs[c - 1]; } if (cs[5] > n) return false;
    size_t cur[5]; for (int c = 0; c < 5; ++c) cur[c] = cs[c];
    size_t rest = cs[5], p = 0, o = 0;
    for (const GSpan& x : sp) {
        if (x.off < p || x.off - p > n - rest) return false;
        const size_t gap = x.off - p; memcpy(dst + o, g + rest, gap); o += gap; rest += gap;
        memcpy(dst + o, g + cur[x.cls], x.len); o += x.len; cur[x.cls] += x.len; p = x.off + x.len; }
    if (o + (n - rest) != n) return false;
    memcpy(dst + o, g + rest, n - rest); return true;
}

// decode a non-grouped block of n bytes into dst within budget bytes: 0, -2 malformed / over the budget, -3 allocation failed
inline int dec_plain(const uint8_t* blk, size_t len, uint8_t* dst, size_t n, size_t budget) {
    BlkHdr h; if (!parse_hdr(blk, len, n, h)) return -2;
    if (stage1_of(h) > budget) return -2;
    const unsigned md = h.mode; const int w1 = md & M_W1, filt = md >> 1 & 1, dict = md >> 2 & 1, escd = md >> 3 & 1, xc = md >> 4 & 1;
    const int crlfd = md >> 7 & 1, recd = xc && (md >> 5 & 1), capd = md >> 6 & 1, qcd = (md >> 5 & 1) && !recd; const int nw = NW + (xc | qcd);
    const U8* q = blk + h.hdr; const U8* end = blk + len; const size_t m = h.m;
    MPtr mm((xc | qcd) != 0, h.f); Coder cd; mm->init_len((long long)m);
    if (qcd) static_cast<ModelX*>(mm.get())->wk = 1;
    if (recd) static_cast<ModelX*>(mm.get())->wk = 3;
    if (xc && !qcd) static_cast<ModelX*>(mm.get())->regs = h.regs;
    if (w1) {
        if ((size_t)(end - q) < (size_t)(NROWS / 8)) return -2;
        const U8* hm = q; q += NROWS / 8; size_t used = 0;
        for (int r = 0; r < NROWS; ++r) used += hm[r >> 3] >> (r & 7) & 1;
        if ((size_t)(end - q) / 2 / (size_t)nw < used) return -2;
        for (int r = 0; r < NROWS; ++r) if (hm[r >> 3] >> (r & 7) & 1)
            for (int i = 0; i < nw; ++i, q += 2) mm->w[(size_t)r * NIN + i] = (int)(int16_t)(q[0] | q[1] << 8) * 16;
    }
    cd.ip = q; cd.iend = end;
    for (int i = 0; i < 4; ++i) cd.x = (cd.x << 8) | (U32)(cd.ip < cd.iend ? *cd.ip++ : 0xff);
    const bool direct = !dict && !crlfd;
    std::vector<U8> o; U8* op = dst; if (!direct) { o.resize(m); op = o.data(); }
    const long long mm_n = (long long)m;
    if (xc | qcd) { ModelX& mx = *static_cast<ModelX*>(mm.get());
        if (w1) code_bytes_x86<true, false, false>(mx, cd, nullptr, op, mm_n, nullptr); else code_bytes_x86<true, true, false>(mx, cd, nullptr, op, mm_n, nullptr); }
    else { if (w1) code_bytes<true, false, false>(*mm, cd, nullptr, op, mm_n, nullptr); else code_bytes<true, true, false>(*mm, cd, nullptr, op, mm_n, nullptr); }
    mm.reset();
    if (filt) { if (RIP) rip_filter(op, m, false); e8e9(op, m, false); }
    if (direct) return 0;
    auto lim_of = [&](size_t in) { return in > budget ? (size_t)0 : std::min(budget - in, axcm_m_bound(n)); };
    if (dict) {
        std::vector<U8> r; if (!(escd ? esc_decode_b(o, r, lim_of(o.size())) : dict_decode_b(o, r, lim_of(o.size())))) return -2;
        o.swap(r); release(r);
        if (capd) { std::vector<U8> r2; if (!cap_decode_b(o, r2, lim_of(o.size()))) return -2; o.swap(r2); release(r2); }
    }
    if (h.icd) { std::vector<U8> r; if (!ind_decode_b(o, r, lim_of(o.size()))) return -2; o.swap(r); release(r); }
    if (h.xcd) { std::vector<U8> r; if (!xcl_decode_b(o, r, lim_of(o.size()))) return -2; o.swap(r); release(r); }
    if (h.wrd) { std::vector<U8> r; if (!wrap_decode_b(o, r, h.wW, h.wX, lim_of(o.size()))) return -2; o.swap(r); release(r); }
    if (crlfd) {
        size_t lf = 0; for (U8 c : o) lf += c == '\n';
        if (o.size() > n || lf != n - o.size()) return -2;
        size_t k = 0; for (U8 c : o) { if (c == '\n') dst[k++] = '\r'; dst[k++] = c; }
        return 0;
    }
    if (o.size() != n) return -2;
    memcpy(dst, o.data(), n); return 0;
}
// decode one block to exactly n bytes into dst, the block buffers within budget bytes: 0 on success; -2 malformed or over
// the budget; -3 allocation failed. A grouped block holds the grouped bytes (n) while its inner block decodes into them.
inline int axcm_decode_block(const uint8_t* blk, size_t len, uint8_t* dst, size_t n, size_t budget) {
    axcm_init();
    try {
        if (len >= 9 && blk[8] == M_GROUP) {
            GrpHdr g; if (!parse_grp(blk, len, n, g)) return -2;
            if (n > budget) return -2;
            std::vector<U8> gb(n); const int r = dec_plain(g.inner, g.bl, gb.data(), n, budget - n); if (r) return r;
            return ungroup_b(gb.data(), n, g.sp, dst) ? 0 : -2;
        }
        return dec_plain(blk, len, dst, n, budget);
    } catch (const std::bad_alloc&) { return -3; }
}

// the decoder's buffers of a non-grouped block (stage 1 and stage 2 above), exact: the chain's sizes rebuilt from the flags
inline size_t need_plain(const std::vector<U8>& in, const std::vector<U8>& wrin, size_t mu, bool dictb, bool crlf, bool wf, bool xf, bool inf,
                         bool cased, size_t nregs) {
    const bool direct = !dictb && !crlf;
    const size_t st1 = (mu + 8) + (direct ? 0 : mu) + 2 * nregs * sizeof(ModelX::Reg);
    size_t st2 = 0;
    if (dictb) {
        std::vector<U8> b1 = wf ? wrin : in, b2, b3;            // the encoder's chain: in -> re-wrap -> closing tags -> indentation -> case -> dictionary
        if (xf) xcl_encode(b1, b2); else b2 = b1;
        if (inf) ind_encode(b2, b3); else b3 = b2;
        size_t din = b3.size();
        if (cased) { std::vector<U8> b4; if (!cap_encode(b3, b4)) return SIZE_MAX; din = b4.size(); }
        st2 = std::max(st2, mu + din);                                  // dictionary: m -> din
        if (cased) st2 = std::max(st2, din + b3.size());                // case: din -> b3
        if (inf) st2 = std::max(st2, b3.size() + b2.size());            // indentation: b3 -> b2
        if (xf) st2 = std::max(st2, b2.size() + b1.size());             // closing tags: b2 -> b1
        if (wf) st2 = std::max(st2, b1.size() + in.size());             // re-wrap: b1 -> in
    }
    return std::max(st1, st2);
}

// rev 66's encode_one (every candidate, the smallest kept, no test switch, flags passed to the models instead of the globals):
// the archive of in (its u64 n included) into outb; need = the block buffers its decode takes. false = no candidate.
// std::bad_alloc goes to the caller (ACEAPEX_ERR_MEMORY)
// NEXT-2 (xqbpb next2), model 4 (level 23) only - the only model that defines LS: record regions with any stride 2..64 - per 4 KiB
// window as find_regions, and whole-block strides (A4's rule); the decoder reads any stride 1..64 (2.9.0 included)
#ifdef LS
constexpr bool NX2 = true;
#else
constexpr bool NX2 = false;
#endif
#if defined(LS) && defined(DROP)
constexpr bool IN6 = !((LS & 1) && ((DROP) >> 6 & 1));   // GEMFIX-1: the slot-6 context is live (model 4: input 6 removed)
#else
constexpr bool IN6 = true;
#endif
inline void eq_strides(const U8* d, size_t a, size_t b, U32* eq) { for (U32 s = 2; s <= 64; ++s) { U32 e = 0; for (size_t i = a < s ? s : a; i < b; ++i) e += d[i] == d[i - s]; eq[s] = e; } }
inline U32 pick_stride(const U32* eq, U32 skip) {   // the best stride 2..64; a divisor within 5 % of it is preferred (the shorter period)
    U32 b = 0; for (U32 s = 2; s <= 64; ++s) if (s != skip && (b == 0 || eq[s] > eq[b])) b = s;
    if (!b) return 0; for (U32 d = 2; d < b; ++d) if (d != skip && b % d == 0 && (unsigned long long)eq[d] * 100 >= (unsigned long long)eq[b] * 95) return d;
    return b; }
inline void find_regions2(const std::vector<U8>& d, std::vector<ModelX::Reg>& out) {   // find_regions' rule over strides 2..64
    out.clear(); const size_t W = 4096, n = d.size(); U32 eq[65];
    for (size_t w0 = W; w0 + W <= n; w0 += W) { eq_strides(d.data(), w0, w0 + W, eq); const U32 b = pick_stride(eq, 0);
        if (!b || eq[b] * 100 < 30 * W) continue;
        U32 oth = 0; for (U32 k = 2; k <= 64; ++k) if (k != b && b % k != 0 && k % b != 0 && eq[k] > oth) oth = eq[k];
        if (eq[b] < oth || (eq[b] - oth) * 100 < 8 * W) continue;
        if (!out.empty() && out.back().st == b && out.back().s + out.back().l == w0) out.back().l += (U32)W; else out.push_back({(U32)w0, (U32)W, b}); } }
inline size_t regs_bytes(const std::vector<ModelX::Reg>& r) { std::vector<U8> o; if (!r.empty()) put_regions(o, r); return o.size(); }
inline bool enc_one(std::vector<U8> in, std::vector<U8>& outb, size_t& need, bool a4 = true, bool* a4_taken = nullptr) {   // a4: the A4 trial allowed; *a4_taken: A4 chosen
    const long long n = (long long)in.size();
    bool crlf = false;
    if (CRLF && pure_crlf(in)) { std::vector<U8> s2; s2.reserve(in.size()); for (U8 c : in) if (c != '\r') s2.push_back(c); in.swap(s2); crlf = true; }
    auto adaptive = [&](const std::vector<U8>& src, std::vector<long long>& acc, int xc, const std::vector<ModelX::Reg>* rg, Flags f) {   // xc: 0 none, 1 x86, 2 SQLite, 3 record
        const long long m = (long long)src.size();
        for (int pass = 0; ; ++pass) {   // rev 31.1: second pass only if the first buffer overflowed
            const size_t cap = pass == 0 ? (size_t)m + (size_t)m / 4 + 64 : (size_t)m * 12 + 64;
            std::vector<U8> o(cap); Coder c0; c0.op = o.data(); c0.oend = o.data() + cap - 8;
            if (xc) { MPtr m0(true, f); ModelX& mx = *static_cast<ModelX*>(m0.get()); mx.wk = xc == 2 ? 1 : xc == 3 ? 3 : 0; if (rg) mx.regs = *rg; mx.init_len(m);
                      acc.assign((size_t)NROWS * 11, 0); code_bytes_x86<false, true, true>(mx, c0, src.data(), nullptr, m, acc.data()); }
            else { MPtr m0(false, f); m0->init_len(m); acc.assign((size_t)NROWS * 10, 0); code_bytes<false, true, true>(*m0, c0, src.data(), nullptr, m, acc.data()); }
            if (c0.ovf && pass == 0) continue;
            *c0.op++ = (U8)(c0.x1 >> 24); *c0.op++ = 255; *c0.op++ = 255; *c0.op++ = 255; o.resize((size_t)(c0.op - o.data())); return o; } };
    const size_t NOB = (size_t)-1;   // rev 65: a trial gives only its coded size; it stops and returns NOB once its size can only be >= L
    // A4-COST-1: every trial leaves its output size after each 1 MiB in t_curve; a trial given cmp_curve stops after 2 MiB when its output
    // is above 0.990 x the compared curve's, or after 1 MiB above 0.995 x (the A4 trial against the current choice; xqbpb a4cost1: every A4
    // trial that won was <= 0.9904 after 1 MiB and <= 0.9871 after 2 MiB); the limits cmp_t1 / cmp_t2 in 1 / 10000, 0 = no check there
    std::vector<size_t> t_curve; const std::vector<size_t>* cmp_curve = nullptr; unsigned cmp_t1 = 9950, cmp_t2 = 9900;
    auto trial = [&](const std::vector<U8>& src, int xc, const std::vector<ModelX::Reg>* rg, size_t L, Flags f) -> size_t {
        const long long m = (long long)src.size(); const long long CHK = 1LL << 20;
        for (int pass = 0; ; ++pass) {
            const size_t cap = pass == 0 ? (size_t)m + (size_t)m / 4 + 64 : (size_t)m * 12 + 64;
            std::vector<U8> o(cap); Coder c0; c0.op = o.data(); c0.oend = o.data() + cap - 8; bool stop = false; t_curve.clear();
            { MPtr m0(xc != 0, f); if (xc) { ModelX* mx = static_cast<ModelX*>(m0.get()); mx->wk = xc == 2 ? 1 : xc == 3 ? 3 : 0; if (rg) mx->regs = *rg; } m0->init_len(m);
              for (long long k = 0; k < m && !stop; k += CHK) { const long long nk = std::min<long long>(CHK, m - k);
                  if (xc) code_bytes_x86<false, true, false>(*static_cast<ModelX*>(m0.get()), c0, src.data() + k, nullptr, nk, nullptr); else code_bytes<false, true, false>(*m0, c0, src.data() + k, nullptr, nk, nullptr);
                  const size_t osz = (size_t)(c0.op - o.data()); t_curve.push_back(osz);
                  if (cmp_curve && cmp_curve->size() > 2 && ((t_curve.size() == 1 && cmp_t1 && osz * 10000 > (*cmp_curve)[0] * cmp_t1) || (t_curve.size() == 2 && cmp_t2 && osz * 10000 > (*cmp_curve)[1] * cmp_t2))) stop = true;
                  if (L != NOB && osz + 4 >= L) stop = true; } }   // the output only grows; 4 = the final flush
            if (stop) return NOB;
            if (c0.ovf && pass == 0) continue;
            return (size_t)(c0.op - o.data()) + 4; } };
    int wW = 0, wX = -1; long long wgain = 0; std::vector<U8> wrin; const bool wok = WRP && wrap_choose(in, wW, wX, &wgain); if (wok) wrap_encode(in, wrin, wW, wX);
    bool wflag[5] = {false, false, false, false, false}, xflag[5] = {false, false, false, false, false}, iflag[5] = {false, false, false, false, false};
    std::vector<size_t> best_curve;   // the curve of the current choice's trial
    std::vector<U8> best_src, best_o; std::vector<long long> best_acc; size_t best_osz = 0; int best_t = -1; size_t sz[5] = {0, 0, 0, 0, 0}; int esc_kind = 0, best_esc = 0; bool e8_changed = false;
    bool txt = true; if (B3) { size_t k = 0; for (U8 c : in) k += (c >= 32 && c < 127) || c == 9 || c == 10 || c == 13; txt = k * 4 >= in.size() * 3; }   // rev 66 (B3)
    const Flags f0;
    std::vector<size_t> gcurve;   // the curve of the grid's current best
    auto grid = [&](const std::vector<U8>& base, size_t& bsz, std::vector<U8>& bsrc, int& bkf, bool* flag, bool first) {   // the dictionary grid (GDV: l2div 4)
        for (int kf : {0, 32, 96}) { if (!DRF && kf) break; for (int dv : {8, 4, 2}) { if (GDV && dv != 4) continue; std::vector<U8> s2; if (!dict_encode(base, s2, dv, kf)) continue;
            const size_t z = trial(s2, 0, nullptr, (first && bsrc.empty()) ? NOB : bsz, f0);
            if (first ? (bsrc.empty() || z < bsz) : z < bsz) { bsz = z; bsrc.swap(s2); bkf = kf; if (flag) *flag = true; gcurve = t_curve; } } } };
    for (int t = 0; t < (CASEX ? 5 : 4); ++t) {
        if ((t == 2 || t == 4) && B3 && !txt) continue;                                          // rev 66 (B3)
        if (t == 2 && FAM1 && CASEX) { std::vector<U8> cc; if (cap_encode(in, cc)) continue; }   // rev 65 (B2)
        std::vector<U8> src; size_t knownz = NOB, escz = NOB; std::vector<size_t> kcurve, ecurve;   // the curves of knownz / escz
        if (t == 0) src = in;
        else if (t == 1 || t == 3) { src = in; e8e9(src.data(), src.size(), true); if (RIP) rip_filter(src.data(), src.size(), true); if (t == 1) e8_changed = src != in; else if (!e8_changed) continue; }
        else if (t == 2 || t == 4) { bool ok = false, use_esc = false; esc_kind = 0; std::vector<U8> cin; if (t == 4 && !cap_encode(in, cin)) continue; const std::vector<U8>& din = t == 4 ? cin : in;
            if (DL2 && DX_HYB) {
                size_t bsz = 0; std::vector<U8> bsrc; int bkf = 0;
                grid(din, bsz, bsrc, bkf, nullptr, true);
                if (DRF && !bsrc.empty() && bkf > 0) { std::vector<U8> s3; if (esc_encode(din, s3) && (escz = trial(s3, 0, nullptr, bsz, f0)) < bsz) { bsrc.clear(); use_esc = true; ecurve = t_curve; } }   // rev 48
                if (WRP && wok && !bsrc.empty()) { std::vector<U8> cw; const std::vector<U8>* dw = &wrin; if (t == 4) dw = cap_encode(wrin, cw) ? &cw : nullptr;
                    if (dw) grid(*dw, bsz, bsrc, bkf, &wflag[t], false); }                               // rev 49
                if (XCL && !bsrc.empty()) { std::vector<U8> xin; const size_t nm = xcl_encode(wflag[t] ? wrin : in, xin);
                    if (nm >= 100) { std::vector<U8> cx; const std::vector<U8>* dx = &xin; if (t == 4) dx = cap_encode(xin, cx) ? &cx : nullptr; if (dx) grid(*dx, bsz, bsrc, bkf, &xflag[t], false); } }   // rev 52
                if (IND && !bsrc.empty()) { std::vector<U8> b1; if (xflag[t]) xcl_encode(wflag[t] ? wrin : in, b1); else b1 = wflag[t] ? wrin : in;
                    std::vector<U8> iin; const size_t nc = ind_encode(b1, iin);
                    if (nc >= 1000) { std::vector<U8> ci; const std::vector<U8>* di = &iin; if (t == 4) di = cap_encode(iin, ci) ? &ci : nullptr; if (di) grid(*di, bsz, bsrc, bkf, &iflag[t], false); } }   // rev 53
                if (!bsrc.empty()) { src.swap(bsrc); ok = true; knownz = bsz; kcurve = gcurve; }
            }
            if (ok) ; else if (DX_HYB && !use_esc && dict_encode(din, src)) ok = true; else if (esc_encode(din, src)) { ok = true; esc_kind = 1; if (use_esc) { knownz = escz; kcurve = ecurve; } } else if (!DX_HYB && DX_SCHEME == 0 && dict_encode(din, src)) ok = true;
            if (!ok) continue; }
        const size_t hdr = 9 + (t == 2 || t == 4 ? 8 : 0); size_t L = NOB;   // rev 65 (S3)
        if (best_t >= 0 && !(t == 1 && e8_changed)) L = sz[best_t] > hdr ? sz[best_t] - hdr : 0;
        if (t == 3 && sz[1] > 0) { const size_t l3 = sz[1] * 99 / 100 + 1; L = std::min(L, l3 > hdr ? l3 - hdr : 0); }
        const size_t z = knownz != NOB ? knownz : trial(src, t == 3, nullptr, L, f0); if (z == NOB) { sz[t] = 0; continue; } sz[t] = z + hdr;
        std::vector<size_t> zc = knownz == NOB ? t_curve : kcurve;   // its curve
        if (t == 3 && !(sz[1] > 0 && sz[3] * 100 <= sz[1] * 99)) continue;
        if (best_t < 0 || sz[t] < sz[best_t]) { best_t = t; best_src.swap(src); best_osz = z; best_esc = (t == 2 || t == 4) ? esc_kind : 0; best_curve.swap(zc); }
    }
    if (best_t < 0) return false;
    bool qc = false;   // rev 18: SQLite context, kept only if >= 1 % smaller
    { const size_t lq = sz[best_t] * 99 / 100 + 1; const size_t z = trial(in, 2, nullptr, lq > 9 ? lq - 9 : 0, f0); const size_t szq = z == NOB ? 0 : z + 9;
      if (z != NOB && szq * 100 <= sz[best_t] * 99) { qc = true; best_t = 0; best_esc = 0; best_src = in; best_osz = z; } }
    std::vector<ModelX::Reg> regs; bool rc = false;   // rev 28: record regions
    std::vector<ModelX::Reg> regs0; bool rc0 = false, a4won = false, a4sure = false; size_t osz0 = best_osz;   // the choice before A4
    if (REC && !qc) {
        find_regions(best_src, regs);
        if (!regs.empty()) {
            const size_t hr = 9 + (best_t == 2 || best_t == 4 || crlf ? 8 : 0); const size_t lr = best_t == 3 ? sz[best_t] : sz[best_t] * 99 / 100 + 1;
            const size_t z = trial(best_src, best_t == 3 ? 1 : 3, &regs, lr > hr ? lr - hr : 0, f0); const size_t szr = z == NOB ? 0 : z + hr;
            const bool keep = z != NOB && (best_t == 3 ? szr < sz[best_t] : szr * 100 <= sz[best_t] * 99);
            if (keep) { best_osz = z; rc = best_t != 3; best_curve = t_curve; } else regs.clear();
        }
        const size_t hr2 = 9 + (best_t == 2 || best_t == 4 || crlf ? 8 : 0);
        auto same = [](const std::vector<ModelX::Reg>& x, const std::vector<ModelX::Reg>& y) { return x.size() == y.size() &&
            std::equal(x.begin(), x.end(), y.begin(), [](const ModelX::Reg& p, const ModelX::Reg& q) { return p.s == q.s && p.l == q.l && p.st == q.st; }); };
        auto try_regs = [&](const std::vector<ModelX::Reg>& R) -> bool {   // NEXT-2: kept if smaller, region lists included; >= 1 % to switch modes
            if (R.empty() || same(R, regs)) return false; const bool sw = regs.empty() && best_t != 3;
            const size_t cur = (regs.empty() ? sz[best_t] : best_osz + hr2) + regs_bytes(regs), lim0 = sw ? cur * 99 / 100 + 1 : cur;
            const size_t lim = lim0 > regs_bytes(R) ? lim0 - regs_bytes(R) : 0;
            const size_t z = trial(best_src, best_t == 3 ? 1 : 3, &R, lim > hr2 ? lim - hr2 : 0, f0);
            if (z != NOB && z + hr2 < lim) { regs = R; best_osz = z; rc = best_t != 3; best_curve = t_curve; return true; }
            return false; };
        if (NX2 && best_src.size() >= 8192) { std::vector<ModelX::Reg> r2; find_regions2(best_src, r2); try_regs(r2); }   // NEXT-2 (model 4): strides 2..64
        regs0 = regs; rc0 = rc; osz0 = best_osz;
        if (a4 && best_src.size() >= 4096) {   // A4 (xqbpb CMSIL-2): one stride-4 record region over the whole block (32-bit words, e.g. Alpha code)
            // against the regions above / none - an encoder trial only (the decoder reads any stride 1..64); kept if smaller than the current
            // choice (switching a block into record mode needs >= 1 %, as above)
            const std::vector<ModelX::Reg> r4{{0u, (U32)best_src.size(), 4u}};
            const size_t hr = 9 + (best_t == 2 || best_t == 4 || crlf ? 8 : 0); const bool sw = regs.empty() && best_t != 3;
            const size_t cur = regs.empty() ? sz[best_t] : best_osz + hr, lim = sw ? cur * 99 / 100 + 1 : cur;
            cmp_curve = best_curve.empty() ? nullptr : &best_curve;
            const size_t z = trial(best_src, best_t == 3 ? 1 : 3, &r4, lim > hr ? lim - hr : 0, f0); cmp_curve = nullptr;
            if (z != NOB && z + hr < lim) { regs = r4; best_osz = z; rc = best_t != 3; a4won = true; best_curve = t_curve;
                a4sure = (lim - z - hr) * 1000 > lim * 14; }   // A4-COST-1: won by > 1.4 % - the finish without A4 never won there (xqbpb a4cost1)
        }
        if (NX2 && a4 && best_src.size() >= 8192) {   // NEXT-2 (model 4): the two best whole-block strides besides 4; a win is checked by both finishes
            U32 eq[65]; eq_strides(best_src.data(), 0, best_src.size(), eq); const U32 s1 = pick_stride(eq, 4); eq[s1] = 0; const U32 s2 = pick_stride(eq, 4);
            // L23-COST-1: a stride trial stops after 1 MiB above 0.9975 x the current choice's curve (xqbpb l23cost1: every one that won <= 0.9935)
            for (U32 s : {s1, s2}) { cmp_curve = best_curve.empty() ? nullptr : &best_curve; cmp_t1 = 9975; cmp_t2 = 0;
                const bool w = s && try_regs({{0u, (U32)best_src.size(), s}}); cmp_curve = nullptr; cmp_t1 = 9950; cmp_t2 = 9900;
                if (w) { a4won = true; a4sure = false; } }
        }
    }
    // the rest of the block for one choice of regions (A4-COST-1: run once, or twice when the A4 trial won - the second time with the
    // choice before A4, the work before A4 not repeated; the smaller block is kept, a tie keeps the one without A4 - b1d1084's bytes)
    auto finish = [&](const std::vector<ModelX::Reg>& regs, const bool rc, size_t best_osz, std::vector<U8>& outb, size_t& need) -> bool {
        const bool dictb = best_t == 2 || best_t == 4;
        const int xcm = best_t == 3 ? 1 : qc ? 2 : rc ? 3 : 0; const std::vector<ModelX::Reg>* rgp = (best_t == 3 || rc) ? &regs : nullptr;
        Flags fl;
        // GEMFIX-1: s7 and sk only replace the slot-6 context, inside LT(6) - a model without input 6 (model 4) gives the same bytes, the trial is skipped
        if (RC && IN6 && dictb && wflag[best_t] && !qc && !rc) { Flags f = fl; f.s7 = true; const size_t z = trial(best_src, 0, nullptr, best_osz, f);   // rev 51
            if (z != NOB && z < best_osz) { fl.s7 = true; best_osz = z; } }
        if (SH && (NX2 || ((best_t == 0 || dictb) && !qc && !rc))) { Flags f = fl; f.sh = true; const size_t z = trial(best_src, xcm, rgp, best_osz, f);   // G1 (rev 61); NEXT-2: model 4 every block
            if (z != NOB && z < best_osz) { fl.sh = true; best_osz = z; } }
        { static const U8 elfm[4] = {0x7F, 'E', 'L', 'F'}; const bool elf = std::search(best_src.begin(), best_src.end(), elfm, elfm + 4) != best_src.end();
          if (SK && IN6 && (best_t == 1 || best_t == 3 || elf)) { Flags f = fl; f.sk = true; const size_t z = trial(best_src, xcm, rgp, best_osz, f);   // G3 (rev 61); L23-COST-1: never won on every block (xqbpb l23cost1)
              if (z != NOB && z < best_osz) { fl.sk = true; best_osz = z; } }
          if (EC && elf) { Flags f = fl; f.ec = true; const size_t z = trial(best_src, xcm, rgp, best_osz, f);   // rev 58; L23-COST-1: never won on every block (xqbpb l23cost1)
              if (z != NOB && z < best_osz) { fl.ec = true; best_osz = z; } } }
        std::vector<U8> best_o; std::vector<long long> best_acc;
        best_o = adaptive(best_src, best_acc, xcm, rgp, fl);   // rev 65 (S2): the one pass with statistics of the chosen configuration
        if (best_o.size() != best_osz) return false;
        std::vector<U8> rgh; if (REC && (best_t == 3 || rc)) put_regions(rgh, regs);
        const long long m = (long long)best_src.size(); const bool xc = best_t == 3 || qc || rc; const int nw = NW + (xc ? 1 : 0);
        std::vector<U8> o1;
        {
            MPtr mm(xc, fl); Coder cd; mm->init_len(m); const int as = xc ? 11 : 10;
            if (qc) static_cast<ModelX*>(mm.get())->wk = 1; if (rc) static_cast<ModelX*>(mm.get())->wk = 3; if (xc && !qc) static_cast<ModelX*>(mm.get())->regs = regs;
            o1.assign(NROWS / 8, 0);
            for (int r = 0; r < NROWS; ++r) {
                const long long* a = &best_acc[(size_t)r * as]; if (a[as - 1] == 0) continue;
                o1[r >> 3] |= (U8)(1 << (r & 7));
                for (int i = 0; i < nw; ++i) {
                    const long long u = a[as - 1]; long long mean = a[i] >= 0 ? (a[i] + u / 2) / u : -((-a[i] + u / 2) / u);
                    long long qv = mean >= 0 ? (mean + 8) / 16 : -((-mean + 8) / 16); qv = qv > 32767 ? 32767 : qv < -32768 ? -32768 : qv;
                    const int16_t qs = (int16_t)qv; o1.push_back((U8)(qs & 0xff)); o1.push_back((U8)((qs >> 8) & 0xff));
                    mm->w[(size_t)r * NIN + i] = (int)qs * 16;
                }
            }
            const size_t hsz = o1.size(); o1.resize(hsz + (size_t)m + (size_t)m / 4 + 64); cd.op = o1.data() + hsz; cd.oend = o1.data() + o1.size() - 8;
            if (xc) code_bytes_x86<false, false, false>(*static_cast<ModelX*>(mm.get()), cd, best_src.data(), nullptr, m, nullptr); else code_bytes<false, false, false>(*mm, cd, best_src.data(), nullptr, m, nullptr);
            *cd.op++ = (U8)(cd.x1 >> 24); *cd.op++ = 255; *cd.op++ = 255; *cd.op++ = 255; o1.resize((size_t)(cd.op - o1.data()));
            if (cd.ovf) o1.clear();   // rev 31.1: an overflowing W1 pass is not chosen
        }
        const int mode = !o1.empty() && o1.size() < best_o.size() ? 1 : 0;
        const std::vector<U8>& o = mode ? o1 : best_o;
        const U8 mb = (U8)(mode | (best_t == 1 || best_t == 3) << 1 | (int)dictb << 2 | best_esc << 3 | (int)(best_t == 3 || rc) << 4 | (int)(qc || rc) << 5 | (int)(best_t == 4) << 6 | (int)crlf << 7);
        const bool wf = dictb && wflag[best_t], xf = dictb && xflag[best_t], inf = dictb && iflag[best_t];
        const unsigned long long nf = (unsigned long long)n | (fl.ec ? 1ULL << 60 : 0ULL) | (fl.sh ? 1ULL << 61 : 0ULL) | (fl.sk ? 1ULL << 62 : 0ULL);
        const unsigned long long mw = (unsigned long long)m | (wf ? (1ULL << 62) | (unsigned long long)wW << 48 | (unsigned long long)(unsigned)wX << 40 | (fl.s7 ? 1ULL << 61 : 0ULL) : 0ULL)
                                      | (xf ? 1ULL << 60 : 0ULL) | (inf ? 1ULL << 59 : 0ULL);
        outb.clear(); for (int i = 0; i < 8; ++i) outb.push_back((U8)(nf >> (8 * i)));
        outb.push_back(mb);
        if (dictb || crlf) { if ((unsigned long long)m >= (1ULL << 40)) return false; for (int i = 0; i < 8; ++i) outb.push_back((U8)(mw >> (8 * i))); }
        outb.insert(outb.end(), rgh.begin(), rgh.end());
        outb.insert(outb.end(), o.begin(), o.end());
        need = need_plain(in, wrin, (size_t)m, dictb, crlf, wf, xf, inf, best_t == 4, regs.size());
        return need != SIZE_MAX;
    };
    if (!a4won) return finish(regs, rc, best_osz, outb, need);
    if (a4_taken) *a4_taken = true;
    if (a4sure) return finish(regs, rc, best_osz, outb, need);
    if (!finish(regs, rc, best_osz, outb, need)) return false;
    std::vector<U8> b2; size_t need2 = 0;
    if (finish(regs0, rc0, osz0, b2, need2) && b2.size() <= outb.size()) { outb.swap(b2); need = need2; }
    return true;
}

// encode n >= 1 bytes into blk: rev 66's c path - the block, then (rev 59) the ELF section grouping when the block holds >= 64
// classified sections, kept if smaller. need = the block buffers its decode takes. Returns the block size, 0 = failed;
// std::bad_alloc goes to the caller (ACEAPEX_ERR_MEMORY)
// A4 kept only where the final block is smaller: a block whose A4 trial won is encoded again without A4 and the smaller result is kept
// (a tie keeps the bytes without A4) - the later choices of the block (slot 7, shape, skip, ELF, the two final passes) can undo its gain
inline bool enc_best(const std::vector<U8>& in, std::vector<U8>& outb, size_t& need) { return enc_one(in, outb, need); }   // A4-COST-1: both finishes inside
inline size_t axcm_encode_block(const uint8_t* src, size_t n, std::vector<uint8_t>& blk, size_t& need) {
    axcm_init();
    std::vector<U8> in(src, src + n);
    if (!enc_best(in, blk, need)) return 0;
    if (SG) { const std::vector<GSpan> sp = gs_find(in);
        if (sp.size() >= 64) { std::vector<U8> g, b; gs_group(in, sp, g); size_t need_g = 0;
            if (enc_best(g, b, need_g)) { std::vector<U8> c; const unsigned long long nn = (unsigned long long)n; for (int i = 0; i < 8; ++i) c.push_back((U8)(nn >> (8 * i)));
                c.push_back(M_GROUP); put_varint(c, sp.size());
                size_t p = 0; for (const GSpan& x : sp) { put_varint(c, x.off - p); put_varint(c, x.len); c.push_back(x.cls); p = x.off + x.len; }
                put_varint(c, b.size()); c.insert(c.end(), b.begin(), b.end());
                if (c.size() < blk.size()) { blk.swap(c); need = n + need_g; } } } }
    return blk.size();
}
}   // namespace AXCM_CONTRACT_NS
