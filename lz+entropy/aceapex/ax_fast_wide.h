// ax_fast_wide.h - decoder A of the FAST profile (FASTP4, 2.8.x): the same format (header version 3, docs/FORMAT_FAST.md)
// and the same contract as axf_dec_block in ax_fast.h (src exactly ssz bytes, dst exactly n bytes; any input decodes to n
// bytes or returns 0, never reads outside [src, src + ssz) nor writes outside [dst, dst + n)), with wider fast paths for
// min match 5 on x86-64 CPUs with AVX2. Groups of 4 tokens run without a per-token bound check; a token that does not fit
// the group's path takes the exact path. Two paths, picked per block:
//   A (ll <= 16, ml <= 32): one 16-byte literal copy and one 32-byte match copy per token - the HW prototype (hw-apex-bench
//     codex/fast2-step9 wide_copy.cpp; HW-FAST2-11: level 9 at par with misa77 3 in D);
//   W (ll <= 32, ml <= 64): a second 16-byte literal copy and a second 32-byte match copy when needed.
// A block whose first 256 tokens hold no match above 32 bytes (every level-9 block) takes A, any other W: on silesia
// (ace-core, one thread, against axf_dec_block) A alone gave level 9 +5.9 %, level 8 -4.7 %, level 4 +1.9 %, W alone +3.0 /
// +3.2 / +5.3 % (yasha-context ACEAPEX/fastp4/). Both give the same bytes; the choice only sets the speed.
// C++ library only: ax_fast.h (one generated copy in src/, c/, python/csrc/, FREEZE-2) is not changed; the C99 and Python
// readers decode the same archives with it. Elsewhere (no AVX2, not x86-64, not GCC/Clang, MSVC, min match other than 5)
// ax_fast_dec_block is axf_dec_block.
#pragma once
#include "ax_fast.h"
#include "ax_env.h"
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(AXF_NO_WIDE)
#define AXF_WIDE 1
#include <immintrin.h>
namespace axw {
enum : unsigned { MM = 5, GROUP = 4, SAMPLE = 256 };

// explicit 16- and 32-byte moves: GCC 11 with -march=native on Zen splits a 32-byte memcpy into two 16-byte moves
__attribute__((target("avx2"), always_inline)) static inline void cp16(uint8_t* d, const uint8_t* s) {
    _mm_storeu_si128((__m128i*)d, _mm_loadu_si128((const __m128i*)s)); }
__attribute__((target("avx2"), always_inline)) static inline void cp32(uint8_t* d, const uint8_t* s) {
    _mm256_storeu_si256((__m256i*)d, _mm256_loadu_si256((const __m256i*)s)); }

struct Blk { const uint8_t* ctl; const uint8_t* ext; const uint8_t* eend; const uint8_t* lit; const uint8_t* lend;
             uint8_t* out; uint8_t* beg; uint8_t* end; };

// one token on a group path (literals <= LW, match <= MW bytes): false (nothing consumed, nothing written) when it does not fit.
// Writes from out: LW bytes of literals at most, then MW bytes from out + ll; reads LW literal bytes from lit.
template<unsigned LW, unsigned MW>
__attribute__((target("avx2"), always_inline)) static inline bool direct(Blk& b) {
    static_assert(AXF_MIN_DIST >= 32 && MW <= AXF_MIN_DIST, "a 32-byte match copy must not overlap its source");
    const uint32_t t = axf_rd32(b.ctl);
    const unsigned ll = t & 63u, ml = ((t >> 6) & 63u) + MM, dist = (t >> 12) + AXF_MIN_DIST;
    if (AXF_UNLIKELY(ll > LW || ml > MW || (size_t)(b.out - b.beg) + ll < dist)) return false;
    cp16(b.out, b.lit); if (LW > 16 && AXF_UNLIKELY(ll > 16)) cp16(b.out + 16, b.lit + 16);
    b.out += ll; b.lit += ll;
    cp32(b.out, b.out - dist); if (MW > 32 && AXF_UNLIKELY(ml > 32)) cp32(b.out + 32, b.out + 32 - dist);
    b.out += ml;
    b.ctl += 4;
    return true;
}
// one token on the exact path (the bounds of every copy checked)
__attribute__((target("avx2"), always_inline)) static inline bool checked(Blk& b) {   // inlined into each path: Blk stays in registers
    const uint32_t t = axf_rd32(b.ctl); b.ctl += 4;
    unsigned ll = t & 63u; const unsigned mc = (t >> 6) & 63u, dist = (t >> 12) + AXF_MIN_DIST;
    int bad = 0;
    if (ll == 63u) ll += axf_ext(&b.ext, b.eend, &bad);
    if (bad || (size_t)(b.lend - b.lit) < ll || (size_t)(b.end - b.out) < ll) return false;
    if ((size_t)(b.end - b.out) >= (size_t)ll + 32) axf_cpw(b.out, b.lit, ll); else memcpy(b.out, b.lit, ll);
    b.out += ll; b.lit += ll;
    if ((size_t)(b.out - b.beg) < dist) return false;
    const unsigned ml = mc == 63u ? AXF_COPY + 1 + axf_ext(&b.ext, b.eend, &bad) : mc + MM;
    if (bad || (size_t)(b.end - b.out) < ml) return false;
    if ((size_t)(b.end - b.out) >= (size_t)ml + 32) axf_cpw(b.out, b.out - dist, ml);
    else for (unsigned c = 0; c < ml; ) { const unsigned s = ml - c < dist ? ml - c : dist; memcpy(b.out + c, b.out + c - dist, s); c += s; }
    b.out += ml;
    return true;
}
// One block, min match 5, group path <LW, MW>. Returns n, or 0 for a malformed block.
template<unsigned LW, unsigned MW>
__attribute__((target("avx2"))) static uint32_t dec_wide(const uint8_t* src, size_t ssz, uint8_t* dst, uint32_t n) {
    enum : unsigned { ADVANCE = GROUP * (LW + MW), LREAD = GROUP * LW };
    if (ssz < AXF_BHDR + AXF_PAD) return 0;
    const uint32_t ntok = axf_rd32(src), next = axf_rd32(src + 4), tail = axf_rd32(src + 8);
    if ((uint64_t)AXF_BHDR + 4ull * ntok + next + AXF_PAD > ssz) return 0;
    const uint8_t* const ctl = src + AXF_BHDR; const uint8_t* const ext = ctl + 4ull * ntok; const uint8_t* const lit = ext + next;
    Blk b{ctl, ext, lit, lit, src + ssz - AXF_PAD, dst, dst, dst + n};
    while (b.ctl < ext) {
        // A token writes at most LW + MW bytes from out and advances out by at most that; it reads LW literal bytes from lit
        // and advances lit by at most LW. g groups with g x ADVANCE <= room and g x LREAD <= literals left + pad keep every
        // store inside dst and every load inside the block, pad included. Literals consumed past lend are caught after the run.
        const size_t room = (size_t)(b.end - b.out);
        size_t g = (size_t)(ext - b.ctl) / (4 * GROUP);
        const size_t gr = room / ADVANCE, gl = ((size_t)(b.lend - b.lit) + AXF_PAD) / LREAD;
        if (gr < g) g = gr;
        if (gl < g) g = gl;
        const uint8_t* const stop = b.ctl + 4 * GROUP * g;
        while (b.ctl < stop) if (!(direct<LW, MW>(b) && direct<LW, MW>(b) && direct<LW, MW>(b) && direct<LW, MW>(b))) break;
        if (AXF_UNLIKELY(b.lit > b.lend)) return 0;
        if (b.ctl < ext && !checked(b)) return 0;
    }
    if (b.ext != b.eend || tail != (size_t)(b.lend - b.lit) || tail != (size_t)(b.end - b.out)) return 0;
    memcpy(b.out, b.lit, tail);
    return n;
}
// 1 when one of the first SAMPLE tokens (those inside ssz) has a match above 32 bytes (mc >= 28, the escape included)
static inline int long_matches(const uint8_t* src, size_t ssz) {
    if (ssz < AXF_BHDR) return 0;
    uint64_t k = axf_rd32(src); if (k > SAMPLE) k = SAMPLE; if (k > (ssz - AXF_BHDR) / 4) k = (ssz - AXF_BHDR) / 4;
    for (uint64_t i = 0; i < k; i++) if (((axf_rd32(src + AXF_BHDR + 4 * i) >> 6) & 63u) >= 32u - MM + 1) return 1;
    return 0;
}
static inline uint32_t dec_block(const uint8_t* src, size_t ssz, uint8_t* dst, uint32_t n) {
    return long_matches(src, ssz) ? dec_wide<32, 64>(src, ssz, dst, n) : dec_wide<16, 32>(src, ssz, dst, n);
}
// 1 = decoder A for min match 5. CPU check once; tuning builds (the CLI) take ACEAPEX_FAST_DEC=scalar to force axf_dec_block
// (the scalar = AVX2 output check of the judge); the library inside lzbench / TurboBench ignores the environment (ax_env.h).
static inline int use() {
    static const int u = [] { const char* e = ax_getenv("ACEAPEX_FAST_DEC"); if (e && !strcmp(e, "scalar")) return 0;
                              return __builtin_cpu_supports("avx2") ? 1 : 0; }();
    return u;
}
} // namespace axw
#endif

static inline uint32_t ax_fast_dec_block(const uint8_t* src, size_t ssz, uint8_t* dst, uint32_t n, uint32_t mm) {
#ifdef AXF_WIDE
    if (mm == axw::MM && axw::use()) return axw::dec_block(src, ssz, dst, n);
#endif
    return axf_dec_block(src, ssz, dst, n, mm);
}
static inline uint32_t ax_fast_dec_block_of(const axf_arc_t* a, uint32_t b, uint8_t* dst) {
    const uint64_t o = axf_boff(a, b), e = axf_boff(a, b + 1);
    return ax_fast_dec_block(a->data + o, (size_t)(e - o), dst, axf_block_len(a, b), a->mm);
}
