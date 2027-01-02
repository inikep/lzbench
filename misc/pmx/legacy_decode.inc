// Decode-only support for PMX1 methods 1 through 4. Included by pmx.cpp.
static inline int64_t ashr(int64_t v, int s) { return v >= 0 ? (v >> s) : ~((~v) >> s); }
static inline u32 mixh(u32 h) {
  h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16; return h;
}
static const int SQ[33] = {
  1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047,
  2549, 2994, 3348, 3607, 3785, 3901, 3975, 4024, 4050, 4068, 4079, 4085,
  4089, 4092, 4093, 4094};
static inline int squash(int d) {
  if (d < -2047) d = -2047;
  if (d > 2047) d = 2047;
  int s = d + 2048, i = s >> 7, w = s & 127;
  return (SQ[i] * (128 - w) + SQ[i + 1] * w + 64) >> 7;
}
static inline int clamp12(int p) { return p < 4 ? 4 : (p > 4092 ? 4092 : p); }
static inline void prefetch_t1(const void *p) {
#if defined(__x86_64__) || defined(__i386__)
  _mm_prefetch((const char *)p, _MM_HINT_T1);
#else
  (void)p;
#endif
}
static inline void prefetch_t0(const void *p) {
#if defined(__x86_64__) || defined(__i386__)
  _mm_prefetch((const char *)p, _MM_HINT_T0);
#else
  (void)p;
#endif
}
static inline void word_step(u32 &wp, u32 &wc, u32 &wl, u8 byte) {
  bool isw = (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') ||
             (byte >= '0' && byte <= '9') || byte >= 128;
  if (isw) {
    u32 lc = (byte >= 'A' && byte <= 'Z') ? (u32)byte + 32 : (u32)byte;
    wc = (wc ^ (lc + 1u)) * 0x9E3779B1u;
    if (wl < 255) ++wl;
  } else if (wl > 0) {
    wp = wc; wc = 0; wl = 0;
  }
}

static const int INC = 1, LIMIT = 32768;
struct RCDec {
  const u8 *p, *end; u32 range = 0xffffffffu, code = 0; bool err = false;
  RCDec(const u8 *b, size_t n) : p(b), end(b + n) {}
  u8 get() { if (p < end) return *p++; err = true; return 0; }
  void init() { for (int i = 0; i < 5; i++) code = (code << 8) | get(); }
  bool target(u32 tot, u32 &t) {
    if (err || tot == 0) { err = true; return false; }
    range /= tot;
    if (range == 0) { err = true; return false; }
    t = code / range;
    if (t >= tot) { err = true; return false; }
    return true;
  }
  bool update(u32 cum, u32 freq, u32 tot) {
    if (err || freq == 0 || cum + freq > tot) { err = true; return false; }
    code -= (u32)((u64)cum * range);
    range *= freq;
    while (range < (1u << 24)) { code = (code << 8) | get(); range <<= 8; }
    return !err;
  }
};
struct Order1Model {
  u16 freq[256][256]; u16 tree[256][257]; u32 total[256]; int prev = 0;
  Order1Model() {
    for (int c = 0; c < 256; c++) {
      for (int s = 0; s < 256; s++) freq[c][s] = 1;
      rebuild(c);
    }
  }
  void rebuild(int c) {
    memset(tree[c], 0, sizeof(tree[c])); total[c] = 0;
    for (int s = 0; s < 256; s++) {
      total[c] += freq[c][s];
      u32 i = (u32)s + 1; tree[c][i] += freq[c][s];
      u32 j = i + (i & (~i + 1));
      if (j <= 256) tree[c][j] += tree[c][i];
    }
  }
  void rescale(int c) {
    for (int s = 0; s < 256; s++) {
      u16 nf = (u16)((freq[c][s] + 1) >> 1);
      freq[c][s] = nf ? nf : 1;
    }
    rebuild(c);
  }
  void bump(int c, int s) {
    freq[c][s] = (u16)(freq[c][s] + INC); total[c] += INC;
    for (u32 i = (u32)s + 1; i <= 256; i += i & (~i + 1)) tree[c][i] += INC;
    if (total[c] >= (u32)LIMIT) rescale(c);
  }
  int dec(RCDec &rc) {
    int c = prev; u32 t;
    if (!rc.target(total[c], t)) return -1;
    int idx = 0; u32 sum = 0;
    for (int step = 256; step; step >>= 1) {
      int nx = idx + step;
      if (nx <= 256 && sum + tree[c][nx] <= t) { idx = nx; sum += tree[c][nx]; }
    }
    if (idx >= 256) { rc.err = true; return -1; }
    u32 f = freq[c][idx];
    if (!f || sum + f > total[c]) { rc.err = true; return -1; }
    if (!rc.update(sum, f, total[c])) return -1;
    bump(c, idx); prev = idx; return idx;
  }
};
static bool pred_decode(const Bytes &in, size_t raw_len, Bytes &t) {
  if (in.size() < 5) return false;
  RCDec rc(in.data(), in.size()); rc.init();
  if (rc.err) return false;
  Order1Model model;
  t.assign(raw_len, 0);
  for (size_t i = 0; i < raw_len; i++) {
    int s = model.dec(rc);
    if (s < 0) return false;
    t[i] = (u8)s;
  }
  return !rc.err && rc.p == rc.end;
}

// ---------------- MIX: online integer logistic context mixer ----------------
// Exact SIMD kernels are compiled with target attributes and selected by
// runtime CPU dispatch in portable builds; matching -march flags let the
// compiler inline the same kernels directly.
#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__) || defined(__clang__)
#define PMX_X86_TARGETS 1
#else
#define PMX_X86_TARGETS 0
#endif
#else
#define PMX_X86_TARGETS 0
#endif
#if PMX_X86_TARGETS && defined(__AVX512F__) && defined(__AVX512BW__) && \
    defined(__AVX512VBMI__) && defined(__AVX2__)
#define PMX_MIX_ISA_BUILT 2
#elif PMX_X86_TARGETS && defined(__AVX2__)
#define PMX_MIX_ISA_BUILT 1
#else
#define PMX_MIX_ISA_BUILT 0
#endif
#if PMX_X86_TARGETS
#define PMX_TARGET_AVX2 __attribute__((target("avx2")))
#define PMX_TARGET_AVX512 \
  __attribute__((target("avx512f,avx512bw,avx512vbmi,avx2")))
#else
#define PMX_TARGET_AVX2
#define PMX_TARGET_AVX512
#endif

static inline int32_t ashr32(int32_t v, int s) {
  return v >= 0 ? (v >> s) : ~((~v) >> s);
}
struct ArithDec {
  u32 lo = 0, hi = 0xffffffffu, x = 0;
  const u8 *p; size_t n, i = 0; bool err = false;
  ArithDec(const u8 *d, size_t len) : p(d), n(len) {
    for (int k = 0; k < 4; k++) x = (x << 8) | get();
  }
  u32 get() { if (i < n) return p[i++]; err = true; return 0; }
  bool getbit(int pr, int &bit) {
    if (err) return false;
    u32 mid = lo + (u32)(((u64)(hi - lo) * (u32)pr) >> 12);
    bit = (x <= mid);
    u32 m = (u32)(-(int)bit);
    lo = (lo & m) | ((mid + 1) & ~m);
    hi = (hi & ~m) | (mid & m);
    while (((lo ^ hi) & 0xff000000u) == 0) {
      lo <<= 8; hi = (hi << 8) | 255u; x = (x << 8) | get();
      if (err) return false;
    }
    return true;
  }
};
static const int NH = 9;                 // hashed contexts: orders 2,3,4,6,8,12,word,period,sparse
static const int NM = 2 + NH + 1;        // 2 direct + hashed + match
static const int F = NM, WN = 16;        // 13 live weights, row padded to 16 (64 bytes)

static const u16 *mix_sq_table() {
  struct Table { u16 v[4096]; };
  static const Table t = [] {
    Table x{};
    for (int z = -2047; z <= 2047; z++) x.v[z + 2047] = (u16)squash(z);
    return x;
  }();
  return t.v;
}

static int detect_mix_isa() {
#if PMX_X86_TARGETS && PMX_MIX_ISA_BUILT == 0
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
      __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx2"))
    return 2;
  if (__builtin_cpu_supports("avx2")) return 1;
#endif
  return PMX_MIX_ISA_BUILT;
}
static const int g_mix_isa = detect_mix_isa();

// ---- exact per-ISA MIX kernels (scalar / AVX2 / AVX-512) ----
static inline u16 upd_state_scalar(u16 e, int bit, const int *inv) {
  int p = e >> 4, n = e & 15, target = bit ? 4095 : 0;
  int64_t d = ashr((int64_t)(target - p) * inv[n], 16);
  p = clamp12(p + (int)d);
  if (n < 15) ++n;
  return (u16)((p << 4) | n);
}
struct MixOpsScalar {
  static inline int64_t dot(const int32_t *__restrict w,
                            const int32_t *__restrict x) {
    int64_t sum = 0;
    for (int i = 0; i <= F; i++) sum += (int64_t)w[i] * x[i];
    return sum;
  }
  static inline void update_w(int32_t *__restrict w,
                              const int32_t *__restrict x,
                              int err, int wshift) {
    const int32_t lim = 1 << 24;
    for (int i = 0; i <= F; i++) {
      int32_t nv = w[i] + ashr32(x[i] * err, wshift);
      if (nv > lim) nv = lim;
      if (nv < -lim) nv = -lim;
      w[i] = nv;
    }
  }
  static inline void hash16(u32 *__restrict h) {
    for (int i = 0; i < 9; i++) h[i] = mixh(h[i]);
  }
  static inline void update_entries(u16 *e16, const int *inv, int matchActive,
                                    int bit, int matchBit) {
    for (int i = 0; i < 11; i++) e16[i] = upd_state_scalar(e16[i], bit, inv);
    if (matchActive) e16[11] = upd_state_scalar(e16[11], bit == matchBit, inv);
  }
  static inline int best_lag(const int32_t *pscore) {
    int j = 0;
    for (int i = 1; i <= 60; i++) if (pscore[i] > pscore[j]) j = i;
    return j + 4;
  }
  static inline void update_pscore(const u8 *data, size_t pos, u8 byte,
                                   int32_t *pscore) {
    if (pos >= 64) {
      const u8 *bp = data + pos;
      for (int p = 4; p <= 64; p++) {
        int32_t &sc = pscore[p - 4];
        sc += (bp[-p] == byte ? 256 : 0) - ((sc + 63) >> 6);
      }
    } else {
      for (int p = 4; p <= 64; p++) {
        bool eq = pos >= (size_t)p && data[pos - p] == byte;
        int32_t &sc = pscore[p - 4];
        sc += (eq ? 256 : 0) - ((sc + 63) >> 6);
      }
    }
  }
};

#if PMX_X86_TARGETS
struct MixOpsAvx2 : MixOpsScalar {
  PMX_TARGET_AVX2
  static inline int64_t dot(const int32_t *__restrict w,
                            const int32_t *__restrict x) {
    __m256i acc = _mm256_setzero_si256();
    for (int o = 0; o < 16; o += 8) {
      __m256i wv = _mm256_load_si256((const __m256i *)(w + o));
      __m256i xv = _mm256_load_si256((const __m256i *)(x + o));
      acc = _mm256_add_epi64(acc, _mm256_mul_epi32(wv, xv));
      acc = _mm256_add_epi64(acc, _mm256_mul_epi32(_mm256_srli_epi64(wv, 32),
                                                   _mm256_srli_epi64(xv, 32)));
    }
    __m128i s = _mm_add_epi64(_mm256_castsi256_si128(acc),
                              _mm256_extracti128_si256(acc, 1));
    return (int64_t)_mm_cvtsi128_si64(s) + (int64_t)_mm_extract_epi64(s, 1);
  }
  PMX_TARGET_AVX2
  static inline void update_w(int32_t *__restrict w,
                              const int32_t *__restrict x,
                              int err, int wshift) {
    const __m256i lo = _mm256_set1_epi32(-(1 << 24));
    const __m256i hi = _mm256_set1_epi32(1 << 24);
    const __m256i ev = _mm256_set1_epi32(err);
    const __m256i sh = _mm256_set1_epi32(wshift);
    for (int o = 0; o < 16; o += 8) {
      __m256i wv = _mm256_load_si256((const __m256i *)(w + o));
      __m256i xv = _mm256_load_si256((const __m256i *)(x + o));
      __m256i p = _mm256_mullo_epi32(xv, ev);
      __m256i nv = _mm256_add_epi32(wv, _mm256_srav_epi32(p, sh));
      nv = _mm256_max_epi32(nv, lo);
      nv = _mm256_min_epi32(nv, hi);
      _mm256_store_si256((__m256i *)(w + o), nv);
    }
  }
  PMX_TARGET_AVX2
  static inline void hash16(u32 *__restrict h) {
    __m256i v = _mm256_load_si256((const __m256i *)h);
    v = _mm256_xor_si256(v, _mm256_srli_epi32(v, 16));
    v = _mm256_mullo_epi32(v, _mm256_set1_epi32(0x7feb352d));
    v = _mm256_xor_si256(v, _mm256_srli_epi32(v, 15));
    v = _mm256_mullo_epi32(v, _mm256_set1_epi32(0x846ca68b));
    v = _mm256_xor_si256(v, _mm256_srli_epi32(v, 16));
    _mm256_store_si256((__m256i *)h, v);
    h[8] = mixh(h[8]);
  }
  PMX_TARGET_AVX2
  static inline int best_lag(const int32_t *pscore) {
    __m256i mx = _mm256_load_si256((const __m256i *)pscore);
    for (int o = 8; o < 64; o += 8)
      mx = _mm256_max_epi32(mx, _mm256_load_si256((const __m256i *)(pscore + o)));
    __m128i mm = _mm_max_epi32(_mm256_castsi256_si128(mx),
                               _mm256_extracti128_si256(mx, 1));
    mm = _mm_max_epi32(mm, _mm_shuffle_epi32(mm, _MM_SHUFFLE(1, 0, 3, 2)));
    mm = _mm_max_epi32(mm, _mm_shuffle_epi32(mm, _MM_SHUFFLE(2, 3, 0, 1)));
    __m256i bm = _mm256_set1_epi32(_mm_cvtsi128_si32(mm));
    for (int g = 0; g < 8; g++) {
      __m256i v = _mm256_load_si256((const __m256i *)(pscore + 8 * g));
      int m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, bm)));
      if (g == 7) m &= 0x1F;
      if (m) return 4 + 8 * g + __builtin_ctz((unsigned)m);
    }
    return 64;
  }
  PMX_TARGET_AVX2
  static inline void update_pscore(const u8 *data, size_t pos, u8 byte,
                                   int32_t *pscore) {
    if (pos < 67) { MixOpsScalar::update_pscore(data, pos, byte, pscore); return; }
    const __m256i k256 = _mm256_set1_epi32(256);
    const __m256i k63 = _mm256_set1_epi32(63);
    const __m256i lastmask = _mm256_setr_epi32(-1, -1, -1, -1, -1, 0, 0, 0);
    for (int g = 0; g < 8; g++) {
      u64 w;
      memcpy(&w, data + pos - 11 - 8 * g, 8);
      w = __builtin_bswap64(w);
      __m256i iv = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)w));
      __m256i cmp = _mm256_cmpeq_epi32(iv, _mm256_set1_epi32(byte));
      if (g == 7) cmp = _mm256_and_si256(cmp, lastmask);
      __m256i eqv = _mm256_and_si256(cmp, k256);
      __m256i v = _mm256_load_si256((const __m256i *)(pscore + 8 * g));
      __m256i decay = _mm256_srli_epi32(_mm256_add_epi32(v, k63), 6);
      v = _mm256_add_epi32(_mm256_sub_epi32(v, decay), eqv);
      _mm256_store_si256((__m256i *)(pscore + 8 * g), v);
    }
  }
};
struct MixOpsAvx512 : MixOpsScalar {
  PMX_TARGET_AVX512
  static inline int64_t dot(const int32_t *__restrict w,
                            const int32_t *__restrict x) {
    __m512i wv = _mm512_load_si512((const void *)w);
    __m512i xv = _mm512_load_si512((const void *)x);
    __m512i ev = _mm512_mul_epi32(wv, xv);
    __m512i ov = _mm512_mul_epi32(_mm512_srli_epi64(wv, 32),
                                  _mm512_srli_epi64(xv, 32));
    return _mm512_reduce_add_epi64(_mm512_add_epi64(ev, ov));
  }
  PMX_TARGET_AVX512
  static inline void update_w(int32_t *__restrict w,
                              const int32_t *__restrict x,
                              int err, int wshift) {
    __m512i wv = _mm512_load_si512((const void *)w);
    __m512i xv = _mm512_load_si512((const void *)x);
    __m512i p = _mm512_mullo_epi32(xv, _mm512_set1_epi32(err));
    __m512i nv = _mm512_add_epi32(wv, _mm512_srav_epi32(p, _mm512_set1_epi32(wshift)));
    nv = _mm512_max_epi32(nv, _mm512_set1_epi32(-(1 << 24)));
    nv = _mm512_min_epi32(nv, _mm512_set1_epi32(1 << 24));
    _mm512_store_si512((void *)w, nv);
  }
  PMX_TARGET_AVX512
  static inline void hash16(u32 *__restrict h) {
    __m512i v = _mm512_load_si512((const void *)h);
    v = _mm512_xor_si512(v, _mm512_srli_epi32(v, 16));
    v = _mm512_mullo_epi32(v, _mm512_set1_epi32(0x7feb352d));
    v = _mm512_xor_si512(v, _mm512_srli_epi32(v, 15));
    v = _mm512_mullo_epi32(v, _mm512_set1_epi32(0x846ca68b));
    v = _mm512_xor_si512(v, _mm512_srli_epi32(v, 16));
    _mm512_store_si512((void *)h, v);
  }
  PMX_TARGET_AVX512
  static inline void update_entries(u16 *e16, const int *inv, int matchActive,
                                    int bit, int matchBit) {
    __m512i e = _mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i *)e16));
    __m512i p = _mm512_srli_epi32(e, 4);
    __m512i n = _mm512_and_si512(e, _mm512_set1_epi32(15));
    __m512i invv = _mm512_permutexvar_epi32(n, _mm512_load_si512((const void *)inv));
    __m512i tgt = _mm512_set1_epi32(bit ? 4095 : 0);
    if (matchActive)
      tgt = _mm512_mask_set1_epi32(tgt, 1u << 11, (bit == matchBit) ? 4095 : 0);
    __m512i d = _mm512_srai_epi32(_mm512_mullo_epi32(_mm512_sub_epi32(tgt, p), invv), 16);
    __m512i np = _mm512_max_epi32(_mm512_set1_epi32(4),
                 _mm512_min_epi32(_mm512_set1_epi32(4092), _mm512_add_epi32(p, d)));
    __m512i nn = _mm512_min_epi32(_mm512_add_epi32(n, _mm512_set1_epi32(1)),
                                  _mm512_set1_epi32(15));
    __m512i ne = _mm512_or_si512(_mm512_slli_epi32(np, 4), nn);
    _mm256_store_si256((__m256i *)e16, _mm512_cvtepi32_epi16(ne));
  }
  PMX_TARGET_AVX512
  static inline int best_lag(const int32_t *pscore) {
    __m512i v0 = _mm512_load_si512((const void *)(pscore + 0));
    __m512i v1 = _mm512_load_si512((const void *)(pscore + 16));
    __m512i v2 = _mm512_load_si512((const void *)(pscore + 32));
    __m512i v3 = _mm512_load_si512((const void *)(pscore + 48));
    __m512i mx = _mm512_max_epi32(_mm512_max_epi32(v0, v1),
                                  _mm512_max_epi32(v2, v3));
    int M = _mm512_reduce_max_epi32(mx);
    __m512i bm = _mm512_set1_epi32(M);
    __mmask16 k = _mm512_cmpeq_epi32_mask(v0, bm);
    if (k) return 4 + __builtin_ctz((unsigned)k);
    k = _mm512_cmpeq_epi32_mask(v1, bm);
    if (k) return 4 + 16 + __builtin_ctz((unsigned)k);
    k = _mm512_cmpeq_epi32_mask(v2, bm);
    if (k) return 4 + 32 + __builtin_ctz((unsigned)k);
    k = (__mmask16)(_mm512_cmpeq_epi32_mask(v3, bm) & 0x1FFF);
    return 4 + 48 + __builtin_ctz((unsigned)k);
  }
  PMX_TARGET_AVX512
  static inline void update_pscore(const u8 *data, size_t pos, u8 byte,
                                   int32_t *pscore) {
    if (pos < 67) { MixOpsScalar::update_pscore(data, pos, byte, pscore); return; }
    static const u8 rev_idx[64] __attribute__((aligned(64))) = {
      63,62,61,60,59,58,57,56,55,54,53,52,51,50,49,48,
      47,46,45,44,43,42,41,40,39,38,37,36,35,34,33,32,
      31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,16,
      15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0};
    __m512i raw = _mm512_loadu_si512((const void *)(data + pos - 67));
    __m512i rev = _mm512_permutexvar_epi8(_mm512_load_si512((const void *)rev_idx), raw);
    u64 eq = (u64)_mm512_cmpeq_epi8_mask(rev, _mm512_set1_epi8((char)byte));
    eq &= (1ull << 61) - 1;
    for (int g = 0; g < 4; g++) {
      __m512i v = _mm512_load_si512((const void *)(pscore + 16 * g));
      __mmask16 km = (__mmask16)((eq >> (16 * g)) & 0xFFFFu);
      __m512i eqv = _mm512_maskz_set1_epi32(km, 256);
      __m512i decay = _mm512_srli_epi32(
          _mm512_add_epi32(v, _mm512_set1_epi32(63)), 6);
      v = _mm512_add_epi32(_mm512_sub_epi32(v, decay), eqv);
      _mm512_store_si512((void *)(pscore + 16 * g), v);
    }
  }
};
#endif

// ---- huge-page-backed tables (2 MiB aligned, MADV_COLLAPSE) ----
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
struct HugeBuf {
  void *raw = nullptr; size_t rawlen = 0; void *p = nullptr; size_t bytes = 0;
  void alloc(size_t nbytes) {
#ifdef __linux__
    size_t nb = nbytes;
    bool huge = nb >= (2u << 20);
    if (huge) nb = (nb + (2u << 20) - 1) & ~(size_t)((2u << 20) - 1);
    size_t total = nb + (huge ? (2u << 20) : 0);
    void *m = mmap(nullptr, total, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m != MAP_FAILED) {
      raw = m; rawlen = total;
      uintptr_t a = (uintptr_t)m;
      if (huge) {
        a = (a + ((1u << 21) - 1)) & ~(uintptr_t)((1u << 21) - 1);
#ifdef MADV_HUGEPAGE
        (void)madvise((void *)a, nb, MADV_HUGEPAGE);
#endif
      }
      p = (void *)a; bytes = nb;
      return;
    }
#endif
    size_t ab = (nbytes + 63) & ~(size_t)63;
    p = aligned_alloc(64, ab ? ab : 64);
    if (!p) throw std::bad_alloc();
    bytes = ab;
  }
  void collapse() {
#ifdef __linux__
    if (raw && bytes >= (2u << 20)) (void)madvise(p, bytes, MADV_COLLAPSE);
#endif
  }
  ~HugeBuf() {
#ifdef __linux__
    if (raw) { munmap(raw, rawlen); return; }
#endif
    free(p);
  }
  HugeBuf() = default;
  HugeBuf(const HugeBuf &) = delete;
  HugeBuf &operator=(const HugeBuf &) = delete;
};

static const int SSE_CONTEXTS = 65536;
static const int MATCH_MIN_BITS = 11;
static u64 mix_workspace(int bits) {
  u64 ht = (u64)NH * ((u64)1 << bits) * 2;
  int mb = bits - 3; if (mb < MATCH_MIN_BITS) mb = MATCH_MIN_BITS; if (mb > 20) mb = 20;
  u64 mtab = ((u64)1 << mb) * 4;
  u64 other = 512 + 131072 + 4325376 + 128 + (u64)1024 * WN * 4 + 8192 + 64 + 256;
  return ht + mtab + other;
}
template <class Ops>
struct MixModelT {
  Bytes &buf;
  int bits; u32 mask, match_mask;
  int wshift;
  AlignedVec<u16> t0, t1, mt;
  AlignedVec<int32_t> w;
  HugeBuf hth, mtabh, apmh;
  u16 *ht = nullptr; u32 *mtab = nullptr; u16 *apm = nullptr;
  u16 *hp[NH] = {};
  const u16 *sq = nullptr;
  int16_t st[4096];
  alignas(64) int inv[16];
  alignas(64) u16 upd_e[16];
  int c0 = 1, bitpos = 0, b1 = 0, mctx = 0, sseCtx = 0, pm = 2048, sseA = 0, sseWt = 0;
  size_t buf_pos = 0;
  alignas(64) u32 base[16] = {0};
  u32 hi[NH] = {0};
  u32 wordCur = 0, wordPrev = 0, wordLen = 0;
  alignas(64) int32_t pscore[64] = {0};  // score for lag p at index p-4 (p=4..64)
  u32 matchPtr = 0, matchLen = 0;
  int matchByte = 0, matchBit = 0, matchBucket = 0;
  bool matchOk = false, matchActive = false, bases_ready = false;
  alignas(64) int32_t x[16];
  MixModelT(Bytes &b, int bits_, int wshift_) : buf(b), bits(bits_), wshift(wshift_) {
    sq = mix_sq_table();
    mask = (1u << bits) - 1;
    int mb = bits - 3; if (mb < MATCH_MIN_BITS) mb = MATCH_MIN_BITS;
    if (mb > 20) mb = 20;
    match_mask = (1u << mb) - 1;
    t0.assign(256, 0x8000);
    t1.assign(65536, 0x8000);
    mt.assign(64, (u16)(3072 << 4));
    w.assign(1024 * WN, 0);
    size_t ht_n = (size_t)NH << bits;
    hth.alloc(ht_n * sizeof(u16));
    ht = (u16 *)hth.p;
    fill(ht, ht + ht_n, (u16)0x8000);
    hth.collapse();
    for (int i = 0; i < NH; i++) hp[i] = ht + ((size_t)i << bits);
    size_t mtab_n = (size_t)1 << mb;
    mtabh.alloc(mtab_n * sizeof(u32));
    mtab = (u32 *)mtabh.p;
    fill(mtab, mtab + mtab_n, (u32)0);
    mtabh.collapse();
    size_t apm_n = (size_t)SSE_CONTEXTS * 33;
    apmh.alloc(apm_n * sizeof(u16));
    apm = (u16 *)apmh.p;
    x[12] = 256; x[13] = x[14] = x[15] = 0;
    int last = 0;
    for (int z = -2047; z <= 2047; z++) {
      int p = sq[z + 2047];
      while (last <= p && last < 4096) st[last++] = (int16_t)z;
    }
    while (last < 4096) st[last++] = 2047;
    for (int n = 0; n < 16; n++) inv[n] = 65536 / (n < 8 ? n + 2 : 11);
    for (int n = 12; n < 16; n++) upd_e[n] = 0x8000;
    for (int c = 0; c < 1024; c++)
      for (int i = 0; i < F; i++) w[c * WN + i] = 65536 / F;
    for (int c = 0; c < SSE_CONTEXTS; c++)
      for (int j = 0; j <= 32; j++)
        apm[(size_t)c * 33 + j] = (u16)clamp12(squash((j - 16) * 128));
    apmh.collapse();
  }
  __attribute__((always_inline)) inline u32 lag_byte(size_t lag) const {
    return buf_pos >= lag ? (u32)buf[buf_pos - lag] : (u32)(0x100 + lag);
  }
  __attribute__((always_inline)) inline void begin_byte_head() {
    c0 = 1; bitpos = 0;
    matchOk = (matchLen > 0 && matchPtr < buf_pos);
    matchByte = matchOk ? buf[matchPtr] : 0;
  }
  __attribute__((always_inline)) inline void prefetch_ctx_b(const u32 *bs, u32 c0v, u32 b1v) {
    u32 cx = c0v * 0x9E3779B1u;
    for (int i = 0; i < NH; i++) {
      size_t idx = (bs[i] ^ cx) & mask;
      prefetch_t1(&hp[i][idx]);
    }
    size_t sc = (size_t)(c0v | (b1v << 8)) * 33;
    prefetch_t0(&apm[sc]);
    prefetch_t0(&apm[sc + 32]);
  }
  __attribute__((always_inline)) inline void prefetch_ctx(u32 c0v, u32 b1v) {
    prefetch_ctx_b(base, c0v, b1v);
  }
  __attribute__((always_inline)) inline void compute_bases() {
    if (buf_pos >= 192) {
      const u8 *p = buf.data() + buf_pos;
      u32 r = 0;
      r = r * 0x9E3779B1u + (u32)p[-1] + 1u;
      r = r * 0x9E3779B1u + (u32)p[-2] + 1u; base[0] = r ^ 0x22220000u;
      r = r * 0x9E3779B1u + (u32)p[-3] + 1u; base[1] = r ^ 0x33330000u;
      r = r * 0x9E3779B1u + (u32)p[-4] + 1u; base[2] = r ^ 0x44440000u;
      r = r * 0x9E3779B1u + (u32)p[-5] + 1u;
      r = r * 0x9E3779B1u + (u32)p[-6] + 1u; base[3] = r ^ 0x66660000u;
      r = r * 0x9E3779B1u + (u32)p[-7] + 1u;
      r = r * 0x9E3779B1u + (u32)p[-8] + 1u; base[7] = r ^ 0x88880000u;
      r = r * 0x9E3779B1u + (u32)p[-9] + 1u;
      r = r * 0x9E3779B1u + (u32)p[-10] + 1u;
      r = r * 0x9E3779B1u + (u32)p[-11] + 1u;
      r = r * 0x9E3779B1u + (u32)p[-12] + 1u; base[8] = r ^ 0xcccc0000u;
      base[4] = wordPrev * 0xC2B2AE35u ^ (wordCur << 11 | wordCur >> 21) ^
                (wordLen * 0x27D4EB2Fu + 0x165667B1u);
      int bp = Ops::best_lag(pscore);
      u32 sh = (u32)bp * 0x9E3779B1u ^ ((u32)p[-bp] + 1u);
      sh = (sh ^ ((u32)p[-2 * bp] + 1u)) * 0x85EBCA6Bu;
      sh = (sh ^ ((u32)p[-3 * bp] + 1u)) * 0xC2B2AE35u;
      base[5] = sh;
      u32 fh = (u32)p[-4] + 1u;
      fh = (fh ^ ((u32)p[-8] + 1u)) * 0x85EBCA6Bu;
      fh = (fh ^ ((u32)p[-20] + 1u)) * 0xC2B2AE35u;
      base[6] = fh;
      Ops::hash16(base);
      return;
    }
    u32 raw = 0;
    for (int k = 1; k <= 12; k++) {
      u32 v = buf_pos >= (size_t)k ? (u32)buf[buf_pos - k] + 1u
                                   : (u32)(0x100 + k);
      raw = raw * 0x9E3779B1u + v;
      if (k == 2) base[0] = raw ^ 0x22220000u;
      if (k == 3) base[1] = raw ^ 0x33330000u;
      if (k == 4) base[2] = raw ^ 0x44440000u;
      if (k == 6) base[3] = raw ^ 0x66660000u;
      if (k == 8) base[7] = raw ^ 0x88880000u;
      if (k == 12) base[8] = raw ^ 0xcccc0000u;
    }
    base[4] = wordPrev * 0xC2B2AE35u ^ (wordCur << 11 | wordCur >> 21) ^
              (wordLen * 0x27D4EB2Fu + 0x165667B1u);
    int bp = Ops::best_lag(pscore);
    u32 sh = (u32)bp * 0x9E3779B1u ^ (lag_byte((size_t)bp) + 1u);
    sh = (sh ^ (lag_byte((size_t)2 * bp) + 1u)) * 0x85EBCA6Bu;
    sh = (sh ^ (lag_byte((size_t)3 * bp) + 1u)) * 0xC2B2AE35u;
    base[5] = sh;
    u32 fh = lag_byte(4) + 1u;
    fh = (fh ^ (lag_byte(8) + 1u)) * 0x85EBCA6Bu;
    fh = (fh ^ (lag_byte(20) + 1u)) * 0xC2B2AE35u;
    base[6] = fh;
    Ops::hash16(base);
  }
  __attribute__((always_inline)) void begin_byte() {
    begin_byte_head();
    if (!bases_ready) {
      compute_bases();
      prefetch_ctx(1, (u32)b1);
    }
    bases_ready = false;
  }
  __attribute__((always_inline)) inline int best_lag() const { return Ops::best_lag(pscore); }
  __attribute__((always_inline)) inline void update_pscore(size_t pos, u8 byte) {
    Ops::update_pscore(buf.data(), pos, byte, pscore);
  }
  __attribute__((always_inline)) int predict() {
    upd_e[0] = t0[c0]; x[0] = st[upd_e[0] >> 4];
    upd_e[1] = t1[(b1 << 8) | c0]; x[1] = st[upd_e[1] >> 4];
    u32 cx = (u32)c0 * 0x9E3779B1u;
    for (int i = 0; i < NH; i++) {
      hi[i] = (base[i] ^ cx) & mask;
      u16 ev = hp[i][hi[i]];
      upd_e[2 + i] = ev;
      x[2 + i] = st[ev >> 4];
    }
    matchActive = matchOk && matchLen > 0;
    if (matchActive) {
      matchBit = (matchByte >> (7 - bitpos)) & 1;
      matchBucket = (int)(matchLen < 63 ? matchLen : 63);
      upd_e[2 + NH] = mt[matchBucket];
      int pc = upd_e[2 + NH] >> 4;
      x[2 + NH] = st[matchBit ? pc : 4096 - pc];
    } else {
      upd_e[2 + NH] = 0x8000;
      x[2 + NH] = 0;
    }
    mctx = ((bitpos << 6) | (b1 >> 2)) | (matchActive ? 512 : 0);
    int32_t *ww = &w[(size_t)mctx * WN];
    int64_t sum = Ops::dot(ww, x);
    int z = (int)std::clamp<int64_t>(ashr(sum, 16), -2047, 2047);
    pm = sq[z + 2047];
    int s = z + 2048;
    sseA = s >> 7; sseWt = s & 127;
    sseCtx = c0 | (b1 << 8);
    const u16 *aa = &apm[(size_t)sseCtx * 33 + sseA];
    int pa = (aa[0] * (128 - sseWt) + aa[1] * sseWt + 64) >> 7;
    return pa;
  }
  __attribute__((always_inline)) void update(int bit) {
    if (bitpos == 7 && buf_pos >= 3) {
      u32 fb = (u32)(((c0 << 1) | bit) & 255);
      u32 key = fb | ((u32)buf[buf_pos - 1] << 8) |
                ((u32)buf[buf_pos - 2] << 16) | ((u32)buf[buf_pos - 3] << 24);
      prefetch_t0(&mtab[mixh(key) & match_mask]);
    }
    Ops::update_entries(upd_e, inv, matchActive, bit, matchBit);
    t0[c0] = upd_e[0]; t1[(b1 << 8) | c0] = upd_e[1];
    for (int i = 0; i < NH; i++) hp[i][hi[i]] = upd_e[2 + i];
    if (matchActive) {
      mt[matchBucket] = upd_e[2 + NH];
      if (bit != matchBit) matchOk = false;
    }
    int err = (bit << 12) - pm;
    int32_t *ww = &w[(size_t)mctx * WN];
    Ops::update_w(ww, x, err, wshift);
    u16 *aa = &apm[(size_t)sseCtx * 33 + sseA];
    int target = bit ? 4095 : 0;
    int a0 = clamp12(aa[0] + (int)ashr((int64_t)(target - aa[0]), 6));
    int a1 = clamp12(aa[1] + (int)ashr((int64_t)(target - aa[1]), 6));
    aa[0] = (u16)a0; aa[1] = (u16)a1;
    c0 = (c0 << 1) | bit; ++bitpos;
  }
  __attribute__((always_inline)) void end_byte(u8 byte, bool do_pscore = true, bool prepare_next = false) {
    size_t next = buf_pos + 1;
    if (matchLen > 0) {
      if (matchPtr < buf_pos && buf[matchPtr] == byte) {
        ++matchPtr; if (matchLen < 63) ++matchLen;
      } else { matchLen = 0; matchPtr = 0; }
    }
    word_step(wordPrev, wordCur, wordLen, byte);
    if (do_pscore) update_pscore(buf_pos, byte);
    b1 = byte; buf_pos = next; c0 = 1; bitpos = 0;
    if (prepare_next && next < buf.size()) {
      compute_bases();
      bases_ready = true;
      prefetch_ctx(1, (u32)b1);
    }
    if (next >= 4) {
      u32 key = (u32)buf[next - 1] | ((u32)buf[next - 2] << 8) |
                ((u32)buf[next - 3] << 16) | ((u32)buf[next - 4] << 24);
      u32 h = mixh(key) & match_mask;
      u32 cand = mtab[h];
      mtab[h] = (u32)next;
      if (matchLen == 0 && cand >= 4 && cand < next &&
          memcmp(&buf[cand - 4], &buf[next - 4], 4) == 0) {
        matchPtr = cand; matchLen = 4;
      }
    }
  }
};
template <class Ops>
static inline __attribute__((always_inline)) bool mix_decode_impl(
    const Bytes &in, size_t raw_len, int bits, int wshift, Bytes &t) {
  if (in.size() < 4) return false;
  ArithDec ad(in.data(), in.size());
  if (ad.err) return false;
  t.assign(raw_len, 0);
  MixModelT<Ops> m(t, bits, wshift);
  for (size_t pos = 0; pos < raw_len; pos++) {
    m.begin_byte();
    for (int k = 0; k < 8; k++) {
      if (k < 7) {
        m.prefetch_ctx((u32)(m.c0 << 1), (u32)m.b1);
        m.prefetch_ctx((u32)((m.c0 << 1) | 1), (u32)m.b1);
      }
      int p = m.predict(), bit;
      if (!ad.getbit(p, bit)) return false;
      m.update(bit);
    }
    u8 byte = (u8)(m.c0 & 255);
    t[pos] = byte;
    m.end_byte(byte, true, true);
  }
  return !ad.err && ad.i == ad.n;
}
#if PMX_X86_TARGETS && PMX_MIX_ISA_BUILT == 0
PMX_TARGET_AVX512
static bool mix_decode_avx512(const Bytes &in, size_t raw_len, int bits,
                              int wshift, Bytes &t) {
  return mix_decode_impl<MixOpsAvx512>(in, raw_len, bits, wshift, t);
}
PMX_TARGET_AVX2
static bool mix_decode_avx2(const Bytes &in, size_t raw_len, int bits,
                            int wshift, Bytes &t) {
  return mix_decode_impl<MixOpsAvx2>(in, raw_len, bits, wshift, t);
}
#endif
static bool mix_decode(const Bytes &in, size_t raw_len, int bits, int wshift,
                       Bytes &t) {
#if PMX_MIX_ISA_BUILT == 2
  return mix_decode_impl<MixOpsAvx512>(in, raw_len, bits, wshift, t);
#elif PMX_MIX_ISA_BUILT == 1
  return mix_decode_impl<MixOpsAvx2>(in, raw_len, bits, wshift, t);
#else
#if PMX_X86_TARGETS
  if (g_mix_isa == 2) return mix_decode_avx512(in, raw_len, bits, wshift, t);
  if (g_mix_isa == 1) return mix_decode_avx2(in, raw_len, bits, wshift, t);
#endif
  return mix_decode_impl<MixOpsScalar>(in, raw_len, bits, wshift, t);
#endif
}

// ---------------- NIBBLE: nibble-tree match-enhanced context mixer ----------------
// Generalized fast mixer from s2-hybrid (method 3 in the PMX1 container).
// Operates on the transformed frame bytes exactly like MIX/PRED; model state is
// fresh per frame and independent across frames. Three fixed profiles:
//   0 TEXT   : o2,o3,o4,o6,word,sparse,o8,o12; matches o6+o12; PMX-like update
//   1 STRUCT : o2,o3,o4,o6,word,period,sparse; matches o4+o6; PMX-like update
//   2 FIXED  : same contexts/matches as STRUCT with fixed-shift 1/16 update
// Profile id is stored in the frame header's param byte (0..2); no extra
// header bytes are needed. Arithmetic is exact integer and byte-identical
// across scalar/AVX2/AVX-512 kernels.
static const int NIBBLE_TBITS = 19;

struct MConfig {
  u32 mask = 479;
  int tbits = 19;
  int nmatch = 2;
  int order[2] = {6, 12};
  int mbits[2] = {19, 19};
  int upmode = 2;
  int sse_blend = 2;
};
static MConfig profile_cfg(int pid) {
  MConfig c;
  if (pid == 0) {  // TEXT: o2,o3,o4,o6,word,sparse,o8,o12; match o6+o12
    c.mask = 479; c.tbits = NIBBLE_TBITS; c.nmatch = 2;
    c.order[0] = 6; c.order[1] = 12; c.mbits[0] = 19; c.mbits[1] = 19;
    c.upmode = 2; c.sse_blend = 2;
  } else if (pid == 1) {  // STRUCT: o2,o3,o4,o6,word,period,sparse; match o4+o6
    c.mask = 127; c.tbits = NIBBLE_TBITS; c.nmatch = 2;
    c.order[0] = 4; c.order[1] = 6; c.mbits[0] = 19; c.mbits[1] = 19;
    c.upmode = 2; c.sse_blend = 2;
  } else {  // FIXED: structured high-entropy data (sao); fixed shift update
    c.mask = 127; c.tbits = NIBBLE_TBITS; c.nmatch = 2;
    c.order[0] = 4; c.order[1] = 6; c.mbits[0] = 19; c.mbits[1] = 19;
    c.upmode = 1; c.sse_blend = 2;
  }
  return c;
}

struct NibbleUpdateTables {
  u16 v[3][131072];
  NibbleUpdateTables() {
    for (int mode = 0; mode < 3; mode++) {
      for (int e = 0; e < 65536; e++) {
        if (mode == 1) {  // fixed shift 1/16 on 16-bit probability
          int p0 = e + (int)ashr((int64_t)(0 - e), 4);
          int p1 = e + (int)ashr((int64_t)(65535 - e), 4);
          v[mode][e] = (u16)p0;
          v[mode][65536 + e] = (u16)p1;
          continue;
        }
        int p = e >> 4, n = e & 15;
        int invn;
        if (mode == 0) invn = 65536 / (n < 15 ? n + 2 : 18);
        else invn = 65536 / (n < 8 ? n + 2 : 11);  // PMX-like schedule
        int n2 = n < 15 ? n + 1 : 15;
        int p0 = clamp12(p + (int)ashr((int64_t)(0 - p) * invn, 16));
        int p1 = clamp12(p + (int)ashr((int64_t)(4095 - p) * invn, 16));
        v[mode][e] = (u16)((p0 << 4) | n2);
        v[mode][65536 + e] = (u16)((p1 << 4) | n2);
      }
    }
  }
};

struct alignas(32) NEntry { u16 s[16]; };

typedef int (*Dot16Fn)(const int *x, const int *w);
typedef void (*Upd16Fn)(int *w, const int *x, int err);
static int dot16_scalar(const int *x, const int *w) {
  int s = 0;
  for (int i = 0; i < 16; i++) s += x[i] * w[i];
  return s;
}
static void upd16_scalar(int *w, const int *x, int err) {
  for (int i = 0; i < 16; i++) {
    int nv = w[i] + ((x[i] * err) >> 12);
    if (nv > 65536) nv = 65536;
    if (nv < -65536) nv = -65536;
    w[i] = nv;
  }
}
#if PMX_X86_TARGETS
PMX_TARGET_AVX2
static int dot16_avx2(const int *x, const int *w) {
  __m256i xv0 = _mm256_loadu_si256((const __m256i *)x);
  __m256i wv0 = _mm256_loadu_si256((const __m256i *)w);
  __m256i p0 = _mm256_mullo_epi32(xv0, wv0);
  __m256i xv1 = _mm256_loadu_si256((const __m256i *)(x + 8));
  __m256i wv1 = _mm256_loadu_si256((const __m256i *)(w + 8));
  __m256i p1 = _mm256_mullo_epi32(xv1, wv1);
  __m256i p = _mm256_add_epi32(p0, p1);
  __m128i lo = _mm256_castsi256_si128(p);
  __m128i hi = _mm256_extracti128_si256(p, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}
PMX_TARGET_AVX2
static void upd16_avx2(int *w, const int *x, int err) {
  __m256i ev = _mm256_set1_epi32(err);
  const __m256i vmax = _mm256_set1_epi32(65536);
  const __m256i vmin = _mm256_set1_epi32(-65536);
  __m256i xv0 = _mm256_loadu_si256((const __m256i *)x);
  __m256i wv0 = _mm256_loadu_si256((const __m256i *)w);
  wv0 = _mm256_add_epi32(wv0, _mm256_srai_epi32(_mm256_mullo_epi32(xv0, ev), 12));
  wv0 = _mm256_min_epi32(_mm256_max_epi32(wv0, vmin), vmax);
  _mm256_storeu_si256((__m256i *)w, wv0);
  __m256i xv1 = _mm256_loadu_si256((const __m256i *)(x + 8));
  __m256i wv1 = _mm256_loadu_si256((const __m256i *)(w + 8));
  wv1 = _mm256_add_epi32(wv1, _mm256_srai_epi32(_mm256_mullo_epi32(xv1, ev), 12));
  wv1 = _mm256_min_epi32(_mm256_max_epi32(wv1, vmin), vmax);
  _mm256_storeu_si256((__m256i *)(w + 8), wv1);
}
PMX_TARGET_AVX512
static int dot16_avx512(const int *x, const int *w) {
  __m512i xv = _mm512_loadu_si512((const void *)x);
  __m512i wv = _mm512_loadu_si512((const void *)w);
  __m512i p = _mm512_mullo_epi32(xv, wv);
  alignas(64) int tmp[16];
  _mm512_store_si512((void *)tmp, p);
  int s = 0;
  for (int i = 0; i < 16; i++) s += tmp[i];
  return s;
}
PMX_TARGET_AVX512
static void upd16_avx512(int *w, const int *x, int err) {
  __m512i ev = _mm512_set1_epi32(err);
  const __m512i vmax = _mm512_set1_epi32(65536);
  const __m512i vmin = _mm512_set1_epi32(-65536);
  __m512i xv = _mm512_loadu_si512((const void *)x);
  __m512i wv = _mm512_loadu_si512((const void *)w);
  wv = _mm512_add_epi32(wv, _mm512_srai_epi32(_mm512_mullo_epi32(xv, ev), 12));
  wv = _mm512_min_epi32(_mm512_max_epi32(wv, vmin), vmax);
  _mm512_storeu_si512((void *)w, wv);
}
#endif

// A frame visits exactly two tree rows per byte per hashed context.
// For short frames, map the original logical indices to dense slots on
// first use. Both phases share the map, preserving every hash collision.
static constexpr size_t COMPACT_LIMIT = 32u << 10;
static size_t nibble_rows(size_t entries, int contexts, size_t len) {
  return len <= COMPACT_LIMIT ? 2 * len * contexts : entries;
}

struct NibbleMix {
  static constexpr int D = 2, MAXC = 9, MAXM = 2, WN = 16;
  Bytes &buf;
  MConfig cfg;
  int cids[MAXC], NC = 0;
  u32 cmask[MAXC]; size_t coff[MAXC];
  int NFEAT = 0;
  size_t total_entry = 0;
  vector<u16> t0hi, t0lo, t1hi, t1lo;
  HugeBuf htbuf;
  NEntry *ht = nullptr;
  vector<u32> slots;  // one-based, zero denotes an untouched row
  u32 used = 0;

  inline u16 *row(size_t index) {
    if (slots.empty()) return ht[index].s;
    u32 &slot = slots[index];
    if (!slot) slot = ++used;
    return ht[slot - 1].s;
  }
  u32 match_mask[MAXM] = {0, 0};
  HugeBuf mtabbuf[MAXM];
  u32 *mtab[MAXM] = {nullptr, nullptr};
  vector<u16> mt[MAXM];
  HugeBuf apmbuf;
  u16 *apm = nullptr;
  vector<int32_t> w;
  int16_t st[4096];
  const u16 *gupd;
  Dot16Fn dot_fn;
  Upd16Fn upd_fn;
  int c0 = 1, bitpos = 0, b1 = 0, mctx = 0, pm = 2048;
  size_t buf_pos = 0;
  u32 base[9] = {0};
  u32 wordCur = 0, wordPrev = 0, wordLen = 0;
  int periodBest = 4;
  u32 matchPtr[MAXM] = {0, 0}, matchLen[MAXM] = {0, 0};
  int matchByte[MAXM] = {0, 0}, matchBit[MAXM] = {0, 0}, matchBucket[MAXM] = {0, 0};
  bool matchOk[MAXM] = {false, false}, matchActive[MAXM] = {false, false};
  u16 *rows[16] = {nullptr};
  u16 sv[16];
  const u16 *sq = mix_sq_table();
  int x[16] = {};
  int node = 1;
  u32 nextbase[9] = {0};
  bool haveNext = false;
  int maxk = 0;
  int sseCtx = 0, sseIdx = 0, sseWt = 0;

  NibbleMix(Bytes &b, const MConfig &c, size_t len) : buf(b), cfg(c) {
    for (int i = 0; i < 9; i++) if (cfg.mask & (1u << i)) cids[NC++] = i;
    NFEAT = D + NC + cfg.nmatch;
    x[NFEAT] = 256;
    for (int j = 0; j < NC; j++) {
      int bits = cfg.tbits;
      if (bits < 12) bits = 12;
      if (bits > 22) bits = 22;
      cmask[j] = (1u << bits) - 1;
      coff[j] = total_entry;
      total_entry += (size_t)1 << bits;
    }
    for (int j = 0; j < cfg.nmatch; j++) {
      int mb = cfg.mbits[j];
      if (mb < MATCH_MIN_BITS) mb = MATCH_MIN_BITS;
      if (mb > 22) mb = 22;
      match_mask[j] = (1u << mb) - 1;
      size_t sz = ((size_t)1 << mb) * sizeof(u32);
      mtabbuf[j].alloc(sz);
      mtab[j] = (u32 *)mtabbuf[j].p;
      memset(mtab[j], 0, sz);
      mt[j].assign(64, (u16)(3072 << 4));
    }
    t0hi.assign(16, 0x8000);
    t0lo.assign(16 * 16, 0x8000);
    t1hi.assign(256 * 16, 0x8000);
    t1lo.assign(4096 * 16, 0x8000);
    if (len <= COMPACT_LIMIT) slots.resize(total_entry);
    size_t htbytes = nibble_rows(total_entry, NC, len) * sizeof(NEntry);
    htbuf.alloc(htbytes);
    ht = (NEntry *)htbuf.p;
    for (size_t i = 0; i < htbytes / sizeof(NEntry); i++)
      fill_n(ht[i].s, 16, u16(0x8000));
    w.assign((size_t)1024 * WN, 0);
    for (int cc = 0; cc < 1024; cc++)
      for (int i = 0; i < NFEAT; i++) w[(size_t)cc * WN + i] = 65536 / NFEAT;
    int last = 0;
    for (int z = -2047; z <= 2047; z++) {
      int p = squash(z);
      while (last <= p && last < 4096) st[last++] = (int16_t)z;
    }
    while (last < 4096) st[last++] = 2047;
    int um = cfg.upmode; if (um < 0 || um > 2) um = 2;
    static const NibbleUpdateTables updates;
    gupd = updates.v[um];
    apmbuf.alloc((size_t)16384 * 33 * sizeof(u16));
    apm = (u16 *)apmbuf.p;
    for (int cc = 0; cc < 16384; cc++)
      for (int j = 0; j <= 32; j++)
        apm[(size_t)cc * 33 + j] = (u16)clamp12(squash((j - 16) * 128));
    maxk = 0;
    if (cfg.mask & 1) maxk = max(maxk, 2);
    if (cfg.mask & 2) maxk = max(maxk, 3);
    if (cfg.mask & 4) maxk = max(maxk, 4);
    if (cfg.mask & 8) maxk = max(maxk, 6);
    if (cfg.mask & 128) maxk = max(maxk, 8);
    if (cfg.mask & 256) maxk = max(maxk, 12);
    for (int j = 0; j < cfg.nmatch; j++) maxk = max(maxk, cfg.order[j]);
    dot_fn = dot16_scalar; upd_fn = upd16_scalar;
#if PMX_X86_TARGETS
    if (g_mix_isa >= 1) { dot_fn = dot16_avx2; upd_fn = upd16_avx2; }
    if (g_mix_isa >= 2) { dot_fn = dot16_avx512; upd_fn = upd16_avx512; }
#endif
  }
  inline u32 lag_at(size_t pos, size_t lag) const {
    return pos >= lag ? (u32)buf[pos - lag] : (u32)(0x100 + lag);
  }
  inline void update_period(size_t pos) {
    if (pos >= 512 && (pos & 1023) == 0) {
      int best = 4, bestsc = -1;
      size_t stt = pos - 256;
      for (int lag = 4; lag <= 64; lag++) {
        int sc = 0;
        for (size_t i = stt; i < pos; i++) if (buf[i] == buf[i - lag]) sc++;
        if (sc > bestsc) { bestsc = sc; best = lag; }
      }
      periodBest = best;
    }
  }
  inline void calc_base(size_t pos, u32 *out, u32 *mh) const {
    u32 raw = 0;
    u32 rawk[17];
    for (int k = 1; k <= maxk; k++) {
      u32 v = pos >= (size_t)k ? (u32)buf[pos - k] + 1u : (u32)(0x100 + k);
      raw = raw * 0x9E3779B1u + v;
      rawk[k] = raw;
      if (k == 2 && (cfg.mask & 1)) out[0] = mixh(raw ^ 0x22220000u);
      if (k == 3 && (cfg.mask & 2)) out[1] = mixh(raw ^ 0x33330000u);
      if (k == 4 && (cfg.mask & 4)) out[2] = mixh(raw ^ 0x44440000u);
      if (k == 6 && (cfg.mask & 8)) out[3] = mixh(raw ^ 0x66660000u);
      if (k == 8 && (cfg.mask & 128)) out[7] = mixh(raw ^ 0x88880000u);
      if (k == 12 && (cfg.mask & 256)) out[8] = mixh(raw ^ 0xcccc0000u);
    }
    if (cfg.mask & 16) {
      u32 wh = wordPrev * 0xC2B2AE35u ^ (wordCur << 11 | wordCur >> 21) ^
               (wordLen * 0x27D4EB2Fu + 0x165667B1u);
      out[4] = mixh(wh);
    }
    if (cfg.mask & 32) {
      int bp = periodBest;
      u32 sh = (u32)bp * 0x9E3779B1u ^ (lag_at(pos, (size_t)bp) + 1u);
      sh = (sh ^ (lag_at(pos, (size_t)2 * bp) + 1u)) * 0x85EBCA6Bu;
      sh = (sh ^ (lag_at(pos, (size_t)3 * bp) + 1u)) * 0xC2B2AE35u;
      out[5] = mixh(sh);
    }
    if (cfg.mask & 64) {
      u32 fh = lag_at(pos, 4) + 1u;
      fh = (fh ^ (lag_at(pos, 8) + 1u)) * 0x85EBCA6Bu;
      fh = (fh ^ (lag_at(pos, 20) + 1u)) * 0xC2B2AE35u;
      out[6] = mixh(fh);
    }
    if (mh) {
      for (int j = 0; j < cfg.nmatch; j++) {
        int o = cfg.order[j];
        u32 r = (o <= 16) ? rawk[o] : raw;
        mh[j] = mixh(r ^ (0x9E3779B9u * (u32)(o + 1)));
      }
    }
  }
  void begin_byte() {
    c0 = 1; bitpos = 0;
    for (int j = 0; j < cfg.nmatch; j++) {
      matchOk[j] = (matchLen[j] > 0 && matchPtr[j] < buf_pos);
      matchByte[j] = matchOk[j] ? buf[matchPtr[j]] : 0;
    }
    if (haveNext) {
      for (int i = 0; i < 9; i++) base[i] = nextbase[i];
      haveNext = false;
    } else {
      if (cfg.mask & 32) update_period(buf_pos);
      calc_base(buf_pos, base, nullptr);
    }
  }
  inline void setup_nibble(int phase, int hi) {
    node = 1;
    if (phase == 0) {
      rows[0] = t0hi.data(); rows[1] = t1hi.data() + (size_t)b1 * 16;
      for (int j = 0; j < NC; j++) {
        u32 idx = base[cids[j]] & cmask[j];
        rows[D + j] = row(coff[j] + idx);
      }
    } else {
      rows[0] = t0lo.data() + (size_t)hi * 16;
      rows[1] = t1lo.data() + ((size_t)b1 * 16 + hi) * 16;
      u32 hc = (u32)hi * 0x9E3779B1u + 0x7f4a7c15u;
      for (int j = 0; j < NC; j++) {
        u32 idx = (base[cids[j]] ^ hc) & cmask[j];
        rows[D + j] = row(coff[j] + idx);
      }
    }
  }
  int predict() {
    for (int i = 0; i < D + NC; i++) sv[i] = rows[i][node];
    for (int i = 0; i < D + NC; i++) x[i] = st[sv[i] >> 4];
    int any = 0;
    for (int j = 0; j < cfg.nmatch; j++) {
      matchActive[j] = (matchLen[j] > 0) && matchOk[j];
      if (matchActive[j]) {
        matchBit[j] = (matchByte[j] >> (7 - bitpos)) & 1;
        matchBucket[j] = (int)(matchLen[j] < 63 ? matchLen[j] : 63);
        int pc = mt[j][matchBucket[j]] >> 4;
        x[D + NC + j] = st[clamp12(matchBit[j] ? pc : 4096 - pc)];
        any = 1;
      } else {
        x[D + NC + j] = 0;
      }
    }
    mctx = ((bitpos << 6) | (b1 >> 2)) | (any ? 512 : 0);
    int32_t *ww = &w[(size_t)mctx * WN];
    int sum = dot_fn(x, ww);
    int z = sum >> 16;
    if (z < -2047) z = -2047;
    if (z > 2047) z = 2047;
    pm = sq[z + 2047];
    int s = z + 2048;
    sseIdx = s >> 7; sseWt = s & 127;
    sseCtx = c0 | ((b1 & 63) << 8);
    const u16 *aa = &apm[(size_t)sseCtx * 33 + sseIdx];
    int pa = (aa[0] * (128 - sseWt) + aa[1] * sseWt + 64) >> 7;
    int pf;
    if (cfg.sse_blend == 1) pf = (3 * pa + pm) >> 2;
    else if (cfg.sse_blend == 2) pf = (pa + pm) >> 1;
    else pf = pa;
    return clamp12(pf);
  }
  void update(int bit) {
    for (int i = 0; i < D + NC; i++)
      rows[i][node] = gupd[((uint32_t)bit << 16) | sv[i]];
    for (int j = 0; j < cfg.nmatch; j++) {
      if (matchActive[j]) {
        u16 &m = mt[j][matchBucket[j]];
        m = gupd[((uint32_t)(bit == matchBit[j] ? 1 : 0) << 16) | m];
        if (bit != matchBit[j]) matchOk[j] = false;
      }
    }
    int err = (bit << 12) - pm;
    int32_t *ww = &w[(size_t)mctx * WN];
    upd_fn(ww, x, err);
    u16 *aa = &apm[(size_t)sseCtx * 33 + sseIdx];
    int target = bit ? 4095 : 0;
    aa[0] = (u16)clamp12(aa[0] + (int)ashr((int64_t)(target - aa[0]), 6));
    aa[1] = (u16)clamp12(aa[1] + (int)ashr((int64_t)(target - aa[1]), 6));
    node = (node << 1) | bit;
    c0 = (c0 << 1) | bit; ++bitpos;
  }
  void end_byte(u8 byte) {
    size_t next = buf_pos + 1;
    for (int j = 0; j < cfg.nmatch; j++) {
      if (matchLen[j] > 0) {
        if (matchPtr[j] < buf_pos && buf[matchPtr[j]] == byte) {
          ++matchPtr[j]; if (matchLen[j] < 63) ++matchLen[j];
        } else { matchLen[j] = 0; matchPtr[j] = 0; }
      }
    }
    if (cfg.mask & 16) {
      bool isw = (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') ||
                 (byte >= '0' && byte <= '9') || byte >= 128;
      if (isw) {
        u32 lc = (byte >= 'A' && byte <= 'Z') ? (u32)byte + 32 : (u32)byte;
        wordCur = (wordCur ^ (lc + 1u)) * 0x9E3779B1u;
        if (wordLen < 255) ++wordLen;
      } else if (wordLen > 0) {
        wordPrev = wordCur; wordCur = 0; wordLen = 0;
      }
    }
    if (cfg.mask & 32) update_period(next);
    u32 nextmh[MAXM] = {0, 0};
    calc_base(next, nextbase, nextmh);
    haveNext = true;
    for (int j = 0; j < NC; j++) {
      u32 idx = nextbase[cids[j]] & cmask[j];
      size_t index = coff[j] + idx;
      if (slots.empty()) __builtin_prefetch(ht + index, 0, 3);
      else __builtin_prefetch(slots.data() + index, 0, 3);
    }
    for (int j = 0; j < cfg.nmatch; j++) {
      int o = cfg.order[j];
      if (next >= (size_t)o) {
        u32 h = nextmh[j] & match_mask[j];
        u32 cand = mtab[j][h];
        mtab[j][h] = (u32)next;
        if (matchLen[j] == 0 && cand >= (u32)o && cand < (u32)next &&
            memcmp(&buf[cand - o], &buf[next - o], o) == 0) {
          matchPtr[j] = cand; matchLen[j] = o;
        }
      }
    }
    b1 = byte; buf_pos = next; c0 = 1; bitpos = 0;
  }
};

struct NibbleRCDec {
  u32 range = 0xffffffffu, code = 0;
  const u8 *p = nullptr; size_t n = 0, i = 0;
  bool err = false;
  inline u8 get() {
    if (i < n) return p[i++];
    err = true;
    return 0;
  }
  void init(const u8 *d, size_t len) {
    p = d; n = len;
    for (int k = 0; k < 5; k++) code = (code << 8) | get();
  }
  inline int getbit(int pr) {
    u32 bound = (range >> 12) * (u32)pr;
    int bit;
    if (code < bound) { bit = 1; range = bound; }
    else { bit = 0; code -= bound; range -= bound; }
    while (range < (1u << 24)) { range <<= 8; code = (code << 8) | get(); }
    return bit;
  }
};

static bool nm_decode(const Bytes &in, size_t raw_len, const MConfig &cfg,
                      Bytes &t) {
  if (in.size() < 5) return false;
  NibbleRCDec ad; ad.init(in.data(), in.size());
  if (ad.err) return false;
  t.assign(raw_len, 0);
  NibbleMix m(t, cfg, raw_len);
  for (size_t pos = 0; pos < raw_len; pos++) {
    m.begin_byte();
    int byte = 0;
    for (int ph = 0; ph < 2; ph++) {
      int hi = byte >> 4;
      m.setup_nibble(ph, hi);
      int val = 0;
      for (int k = 0; k < 4; k++) {
        int p = m.predict();
        int bit = ad.getbit(p);
        m.update(bit);
        val = (val << 1) | bit;
      }
      if (ph == 0) byte = val << 4; else byte |= val;
    }
    if (ad.err) return false;
    t[pos] = (u8)byte;
    m.end_byte((u8)byte);
  }
  return !ad.err && ad.i == ad.n;
}

static u64 nibble_workspace(int profile, size_t len) {
  MConfig c = profile_cfg(profile);
  int nc = 0;
  for (int i = 0; i < 9; i++) if (c.mask & (1u << i)) nc++;
  size_t entries = (size_t)nc << c.tbits;
  u64 model = nibble_rows(entries, nc, len) * sizeof(NEntry);
  if (len <= COMPACT_LIMIT) model += entries * sizeof(u32);
  for (int j = 0; j < c.nmatch; j++) {
    int mb = c.mbits[j];
    if (mb < MATCH_MIN_BITS) mb = MATCH_MIN_BITS;
    if (mb > 22) mb = 22;
    model += ((u64)1 << mb) * sizeof(u32) + 64ull * sizeof(u16);
  }
  model += 16384ull * 33 * sizeof(u16);      // SSE/APM
  model += 1024ull * 16 * sizeof(int32_t);   // mixer weights
  model += 16ull * 2 + 256ull * 2 + 4096ull * 2 + 65536ull * 2;  // direct trees
  model += 4096ull * 2 + 2048ull;            // stretch table + object fields
  model += 65536ull;                         // vector/allocator overhead
  return model;
}

// Legacy method 4 (decode only): byte-aligned LZ packets. Tag bits: distance width minus one,
// literal count (3), match length minus four (3). Saturated counts carry
// extensions. Tags 192..254 index a per-frame table of (tag, high byte)
// pairs. Token 255 copies the remaining literals. Distances are stored
// minus one, high byte first, then extensions and the little-endian tail.
namespace packet {
constexpr size_t WINDOW = 1u << 20;
static bool decode(const Bytes &in, size_t n, Bytes &out) {
  if (in.size() < 2) return false;
  const u8 *p = in.data(), *end = p + in.size();
  unsigned count = *p++;
  if (count > 63 || size_t(end - p) < 2 * count) return false;
  u16 table[256] = {};
  for (unsigned i = 0; i < count; ++i) {
    if (p[0] >= 192) return false;
    table[192 + i] = get16le(p);
    p += 2;
  }
  out.assign(n, 0);
  u8 *dst = out.data();
  size_t pos = 0;
  auto more = [&](size_t &v) {
    unsigned x;
    do {
      if (p == end) return false;
      x = *p++; v += x;
      if (v > n) return false;
    } while (x == 255);
    return true;
  };
  while (p < end) {
    unsigned token = *p++;
    if (token == 255) {
      if (pos == n || size_t(end - p) != n - pos) return false;
      memcpy(dst + pos, p, n - pos);
      return true;
    }
    if (token >= 192 + count) return false;
    unsigned entry = token >= 192 ? table[token] : token;
    unsigned tag = entry & 255, w = tag >> 6;
    if (token < 192 && p == end) return false;
    u32 high = token >= 192 ? entry >> 8 : *p++;
    size_t ll = (tag >> 3) & 7, ml = 4 + (tag & 7);
    if (ll == 7 && !more(ll)) return false;
    if (ll > n - pos) return false;
    if (ml == 11 && !more(ml)) return false;
    if (ml > n - pos - ll || size_t(end - p) < w + ll) return false;
    u32 low = size_t(end - p) >= 2 ? get16le(p) : (w ? *p : 0);
    size_t d = 1 + (high << (8 * w)) + (low & ((1u << (8 * w)) - 1));
    p += w;
    if (d > pos + ll || d >= WINDOW || (w && !high)) return false;
    // Short copies can write ahead inside the output buffer. The next
    // packet overwrites any excess and may only reference the decoded prefix.
    if (ll <= 8 && size_t(end - p) >= 8 && n - pos >= 8) memcpy(dst + pos, p, 8);
    else memcpy(dst + pos, p, ll);
    p += ll; pos += ll;
    if (ml <= 16 && d >= 16 && n - pos >= 16) memcpy(dst + pos, dst + pos - d, 16);
    else if (d >= ml) memcpy(dst + pos, dst + pos - d, ml);
    else if (d == 1) memset(dst + pos, dst[pos - 1], ml);
    else for (size_t k = 0; k < ml; ++k) dst[pos + k] = dst[pos + k - d];
    pos += ml;
  }
  return pos == n;
}
} // namespace packet

// ---------------- LZ runs (method 5) ----------------
// A prefix table fuses both run lengths and the distance exponent. The low
// bits of the distance rank follow. Literals travel separately, stored or in
// four prefix-coded lanes.
namespace joint {
constexpr unsigned B = 12, SIZE = 1 << B, LOG = 20, SYMBOLS = LOG * 64;
constexpr size_t HEADER = 16 + SYMBOLS / 2, SCRATCH = 256 << 10;
// Grouped literals need only a byte and a code length. The byte determines
// the next context, so all 32 lookup tables together occupy 256 KiB.
struct Literal { u8 sym, len; };
struct Entry { u16 sym; u8 len, extra; };

// Older archives of short text frames use four character classes instead.
struct TextContexts {
  u8 id[256] = {};
  constexpr TextContexts() {
    for (int i = '0'; i <= '9'; ++i) id[i] = 1;
    for (int i = 'a'; i <= 'z'; ++i) id[i] = 2;
    for (int i = 'A'; i <= 'Z'; ++i) id[i] = 3;
  }
};
constexpr TextContexts text_contexts;
static unsigned group(u8 x) { return x >> 3; }

template<class T = Entry>
static bool table(const u8 *lens, unsigned n, T *entries) {
  // Assign each length its canonical interval, then emit in symbol
  // order. This avoids scanning the whole alphabet for every length.
  unsigned count[B + 1] = {}, next[B + 1], start = 0;
  for (unsigned i = 0; i < n; ++i) ++count[lens[i]];
  for (unsigned len = 1; len <= B; ++len) {
    next[len] = start >> (B - len);
    start += count[len] << (B - len);
  }
  if (start > SIZE) return false;
  for (unsigned i = 0; i < n; ++i) {
    unsigned len = lens[i];
    if (!len) continue;
    unsigned rev = next[len]++;
    rev = ((rev & 0x5555) << 1) | ((rev >> 1) & 0x5555);
    rev = ((rev & 0x3333) << 2) | ((rev >> 2) & 0x3333);
    rev = ((rev & 0x0f0f) << 4) | ((rev >> 4) & 0x0f0f);
    rev = (((rev & 255) << 8) | (rev >> 8)) >> (16 - len);
    unsigned extra = (i >> 6) % LOG;
    for (unsigned j = rev; j < SIZE; j += 1u << len) {
      if constexpr (std::is_same_v<T, Literal>) {
        entries[j] = {(u8)i, (u8)len};
      } else {
        // Advance the command reader by both the prefix and distance bits.
        entries[j] = {(u16)i, u8(len + extra), (u8)extra};
      }
    }
  }
  return start != 0;
}
template<class T>
static bool unpack(const u8 *p, unsigned n, T *entries) {
  u8 lens[2 * SYMBOLS];
  for (unsigned i = 0; i < n; ++i) {
    lens[i] = (p[i / 2] >> (4 * (i & 1))) & 15;
    if (lens[i] > B) return false;
  }
  return table(lens, n, entries);
}
// The payload ends with eight checked zero bytes for bounded lookahead.
struct Reader {
  const u8 *p, *end;
  unsigned shift = 0;
  u64 peek() const { return get64le(p) >> shift; }
  bool drop(unsigned n) {
    unsigned used = shift + n;
    if (u64(end - p) * 8 < used) return false;
    p += used / 8;
    shift = used & 7;
    return true;
  }
  // A gamma-coded quotient, with the low bits kept verbatim.
  bool extra(size_t &len, size_t cap, unsigned low) {
    u64 v = peek();
    if (!(v >> low)) return false;
    unsigned k = __builtin_ctzll(v >> low);
    if (k > 26 - low || !drop(2 * k + low + 1)) return false;
    unsigned mask = (1u << k) - 1;
    size_t q = mask + ((v >> (k + low + 1)) & mask);
    len += (q << low) + (v & ((1u << low) - 1));
    return len <= cap;
  }
  bool done() const {
    return shift ? end - p == 1 && (*p >> shift) == 0 : p == end;
  }
};
// Each contiguous quarter starts with a fresh context. Four independent
// cursors let the decoder overlap lookups despite the byte dependencies.
constexpr unsigned GROUPS = 32;
template<bool compact = false>
static bool read_groups(const u8 *p, const u8 *end, vector<u8> &lit, size_t n) {
  constexpr unsigned groups = compact ? 4 : GROUPS;
  if (!n || size_t(end - p) < (groups * 128 + 16)) return false;
  vector<Literal> tables(groups * SIZE);
  for (unsigned c = 0; c < groups; ++c, p += 128) {
    Literal *row = tables.data() + c * SIZE;
    if (!unpack(p, 256, row)) return false;
  }
  const u8 *sizes = p;
  p += 16;
  Reader stream[4];
  size_t offset[4];
  unsigned c[4] = {};
  for (unsigned lane = 0; lane < 4; ++lane) {
    size_t bytes = get32le(sizes + 4 * lane);
    if (bytes > size_t(end - p)) return false;
    stream[lane] = {p, p + bytes};
    p += bytes;
    offset[lane] = lane * n / 4;
  }
  if (p != end) return false;
  lit.resize(n);
  size_t j = 0;
  for (; j + 4 <= n / 4; j += 4) {
    u64 bits[4];
    unsigned used[4] = {};
    for (int k = 0; k < 4; ++k) bits[k] = stream[k].peek();
    for (int t = 0; t < 4; ++t) {
      for (int k = 0; k < 4; ++k) {
        Literal e = tables[c[k] * SIZE + (bits[k] & (SIZE - 1))];
        if (!e.len) return false;
        lit[offset[k] + j + t] = (u8)e.sym;
        c[k] = compact ? text_contexts.id[e.sym] : group(e.sym);
        bits[k] >>= e.len;
        used[k] += e.len;
      }
    }
    for (int k = 0; k < 4; ++k) if (!stream[k].drop(used[k])) return false;
  }
  for (unsigned k = 0; k < 4; ++k) {
    Reader &r = stream[k];
    for (size_t i = offset[k] + j; i < (k + 1) * n / 4; ++i) {
      Literal e = tables[c[k] * SIZE + (r.peek() & (SIZE - 1))];
      if (!e.len || !r.drop(e.len)) return false;
      lit[i] = (u8)e.sym;
      c[k] = compact ? text_contexts.id[e.sym] : group(e.sym);
    }
    if (!r.done()) return false;
  }
  return true;
}

static inline size_t unrank(unsigned rank, size_t last) {
  return rank == 1 ? (last ? last : 1) : rank - (rank <= last);
}
// Match length bases 4, 5, 6, 8, 12, 20, 36, 68. The final slot
// escapes to the normal gamma extension for any remaining length.
constexpr u8 match_width[] = {0, 0, 1, 2, 3, 4, 5, 0};
constexpr unsigned BUCKET_FLAG = 8;
template<bool current = false, bool spaced = false>
static bool decode(const Bytes &in, size_t n, Bytes &out) {
  const u8 *p = in.data();
  if (in.size() < HEADER + 8 || get64le(p + in.size() - 8)) return false;
  size_t runs = get32le(p), literals = get32le(p + 4), mid = get32le(p + 8);
  unsigned mode = get32le(p + 12), stride = 0;
  bool bucket = current && !spaced && (mode & BUCKET_FLAG);
  if (bucket) mode -= BUCKET_FLAG;
  constexpr unsigned alphabet = spaced ? 2 * SYMBOLS : SYMBOLS;
  constexpr unsigned header = 16 + alphabet / 2;
  if (spaced) {
    stride = mode >> 8;
    if (stride < 4 || stride > 256) return false;
    mode &= 255;
    if (mode == 2) return false;
  }
  constexpr unsigned low = current ? 2 : 0;
  if (!runs || runs > n / 4 || literals > n - 4 * runs || mid < header ||
      mid > in.size() - 8 || mode > (current ? (spaced ? 3u : 4u) : 2u)) return false;
  const u8 *end = p + in.size() - 8, *lit = p + mid;
  Reader cmd{p + header, lit};
  vector<u8> buffer;
  if (current && !spaced && mode == 4) {
    if (!read_groups<true>(lit, end, buffer, literals)) return false;
    lit = buffer.data();
  } else if (current && mode == 3) {
    if (!read_groups(lit, end, buffer, literals)) return false;
    lit = buffer.data();
  } else if (mode) {
    Literal entries[SIZE] = {};
    if (end - lit < 144 || !literals || !unpack(lit, 256, entries)) return false;
    const u8 *sizes = lit + 128;
    lit += 144;
    Reader streams[4];
    for (int lane = 0; lane < 4; ++lane) {
      size_t bytes = get32le(sizes + 4 * lane);
      if (bytes > size_t(end - lit)) return false;
      streams[lane] = {lit, lit + bytes};
      lit += bytes;
    }
    if (lit != end) return false;
    buffer.resize(literals);
    size_t j = 0;
    // Four symbols per lane fit in one lookahead (4 * 12 + 7 bits).
    for (; j + 16 <= literals; j += 16) {
      u64 bits[4];
      unsigned used[4] = {};
      for (int k = 0; k < 4; ++k) bits[k] = streams[k].peek();
      for (int t = 0; t < 4; ++t) {
        for (int k = 0; k < 4; ++k) {
          Literal e = entries[bits[k] & (SIZE - 1)];
          if (!e.len) return false;
          buffer[j + t * 4 + k] = (u8)e.sym;
          bits[k] >>= e.len;
          used[k] += e.len;
        }
      }
      for (int k = 0; k < 4; ++k) if (!streams[k].drop(used[k])) return false;
    }
    for (; j < literals; ++j) {
      Reader &r = streams[j & 3];
      Literal e = entries[r.peek() & (SIZE - 1)];
      if (!e.len || !r.drop(e.len)) return false;
      buffer[j] = (u8)e.sym;
    }
    for (auto &r : streams) if (!r.done()) return false;
    lit = buffer.data();
  } else if (size_t(end - lit) != literals) return false;
  Entry entries[SIZE] = {};
  if (!unpack(p + 16, alphabet, entries)) return false;
  // Cache the full bit count, base length, literal code and residual width.
  if (bucket) for (auto &e : entries) {
    unsigned code = e.sym & 7;
    unsigned width = match_width[code];
    unsigned base = 4 + ((1u << code) >> 1);
    e.len += width;
    e.sym = (base << 8) | (e.sym & 56) | width;
  }
  out.resize(n);
  u8 *s = out.data();
  size_t pos = 0, last = 0;
  // Wide copies stay within both buffers and only expose the exact prefix.
  auto copy_lit = [&](size_t len) {
    if (mode == 2 && last) {
      for (size_t i = 0; i < len; ++i) s[pos + i] = u8(lit[i] + s[pos + i - last]);
    } else if (len <= 8 && literals >= 8 && n - pos >= 8) memcpy(s + pos, lit, 8);
    else if (len) memcpy(s + pos, lit, len);
    pos += len; lit += len; literals -= len;
  };
  auto expand = [&](auto use_buckets) {
    constexpr bool bucket = decltype(use_buckets)::value;
    u64 next = cmd.peek();
    for (size_t i = 0; i < runs; ++i) {
      u64 v = next;
      Entry e = entries[v & (SIZE - 1)];
      unsigned used = e.len;
      if (!e.len) return false;
      unsigned prefix = e.len - e.extra - (bucket ? (e.sym & 7) : 0);
      size_t d = (1u << e.extra) | ((v >> prefix) & ((1u << e.extra) - 1));
      if (spaced) {
        d = e.sym >= SYMBOLS ? d * stride : d == 1 ? last : d - (d <= stride);
        if (!d || d >= (1u << LOG)) return false;
      } else d = unrank(d, last);
      size_t ll = (e.sym >> 3) & 7, ml = 4 + (e.sym & 7);
      if (current && !spaced && bucket) {
        unsigned width = e.sym & 7;
        ml = (e.sym >> 8) + ((v >> (used - width)) & ((1u << width) - 1));
      }
      if (!cmd.drop(used)) return false;
      if (ll == 7 && !cmd.extra(ll, n, low)) return false;
      if (ml == (bucket ? 68u : 11u) && !cmd.extra(ml, n, low)) return false;
      if (ll > literals || ll + ml > n - pos || d > pos + ll) return false;
      // Start the next command load before the output stores. The eight
      // padding bytes make this safe even on the last run.
      next = cmd.peek();
      copy_lit(ll);
      if (bucket && ((ml <= 32) & (d >= 16) & (n - pos >= 32))) {
        memcpy(s + pos, s + pos - d, 16);
        memcpy(s + pos + 16, s + pos + 16 - d, 16);
      } else if (!bucket && ml <= 16 && d >= 16 && n - pos >= 16)
        memcpy(s + pos, s + pos - d, 16);
      else if (d >= ml) memcpy(s + pos, s + pos - d, ml);
      else if (d == 1) memset(s + pos, s[pos - 1], ml);
      else for (size_t j = 0; j < ml; ++j) s[pos + j] = s[pos + j - d];
      pos += ml; last = d;
    }
    return true;
  };
  if (!(current && !spaced && bucket ? expand(std::true_type{}) : expand(std::false_type{})))
    return false;
  if (n - pos != literals || !cmd.done()) return false;
  copy_lit(literals);
  return true;
}
} // namespace joint
