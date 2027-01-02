// PMX uses stored (0), matching (13), word (14) and mixed (15) frames.
// Methods 1 through 5 are decode-only. Methods 6 through 12 are retired.
// Container (all integers little-endian):
//   header  : "PMX1" | u32 block_bytes (the most a frame may hold) | u32 flags (0)
//   frames  : u32 raw_len | u32 packed_len | u8 method | u8 param | u8 xform
//             | u8 reserved (0) | u32 aux0 | u32 aux1 | u32 aux2
//             | u32 raw_crc32c | u32 packed_crc32c | u32 header_crc32c
//             | payload[packed_len]
//   end     : 36 zero bytes | u64 raw_size | u64 block_count | u32 raw_crc32c
// An archive of a single frame has a short form:
//   "PMXs" | u8 method | u8 xform | u32 raw_crc32c | raw_len, seven bits a byte
//   | payload up to the end of the file
#include "pmx.h"
#include <algorithm>
#include <type_traits>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <optional>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include <vector>
using namespace std;
using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;

// Large blocks of memory start at a huge page and ask for more, which saves
// thousands of page faults.
static void *allocate(size_t bytes) {
  constexpr size_t huge = 2u << 20;
  const size_t align = bytes < huge / 4 ? 64 : huge;
  void *p = nullptr;
  if (bytes > ~size_t(0) - huge) throw std::bad_alloc();
  if (align == huge) bytes = (bytes + huge - 1) & ~(huge - 1);
  if (posix_memalign(&p, align, bytes)) throw std::bad_alloc();
#if defined(MADV_HUGEPAGE)
  if (align == huge) (void)madvise(p, bytes, MADV_HUGEPAGE);
#endif
  return p;
}
// A vector of bytes that does not clear what it is about to overwrite.
template <class T> struct RawAllocator {
  using value_type = T;
  RawAllocator() = default;
  template <class U> RawAllocator(const RawAllocator<U> &) {}
  T *allocate(size_t n) { return (T *)::allocate(n * sizeof(T)); }
  void deallocate(T *p, size_t) { free(p); }
  template <class U> void construct(U *) {}
  template <class U, class V> void construct(U *p, V &&v) { *p = v; }
  template <class U> bool operator==(const RawAllocator<U> &) const { return true; }
  template <class U> bool operator!=(const RawAllocator<U> &) const { return false; }
};
using Bytes = vector<u8, RawAllocator<u8>>;

// Aligned, optionally hugepage-backed allocator for the hot model tables.
template <class T, size_t ALIGN = 64>
struct AlignedAlloc {
  using value_type = T;
  template <class U> struct rebind { using other = AlignedAlloc<U, ALIGN>; };
  AlignedAlloc() = default;
  template <class U> AlignedAlloc(const AlignedAlloc<U, ALIGN> &) noexcept {}
  T *allocate(size_t n) {
    void *p = nullptr;
    size_t bytes = n * sizeof(T);
    if (posix_memalign(&p, ALIGN < sizeof(void *) ? sizeof(void *) : ALIGN,
                       bytes ? bytes : ALIGN) != 0)
      throw std::bad_alloc();
#if defined(MADV_HUGEPAGE)
    if (ALIGN >= (2u << 20)) (void)madvise(p, bytes, MADV_HUGEPAGE);
#endif
    return (T *)p;
  }
  void deallocate(T *p, size_t) noexcept { free(p); }
  template <class U> bool operator==(const AlignedAlloc<U, ALIGN> &) const noexcept { return true; }
  template <class U> bool operator!=(const AlignedAlloc<U, ALIGN> &) const noexcept { return false; }
};
template <class T> using AlignedVec = vector<T, AlignedAlloc<T, 64>>;

static const u32 MIN_BLOCK = 4096, MAX_BLOCK = 1u << 26;
static const u64 DEFAULT_MEMORY = 1ull << 30;
static const int MAX_DIM = 1000000;

static thread_local string g_err;
static bool fail(const string &msg) { g_err = msg; return false; }

// ---------------- little-endian helpers, CRC-32C ----------------
static inline u16 get16le(const u8 *p) { return (u16)(p[0] | ((u16)p[1] << 8)); }
static inline void put16le(u8 *p, u16 x) { p[0] = (u8)x; p[1] = (u8)(x >> 8); }
static inline u32 get32le(const u8 *p) {
  return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}
static inline void put32le(u8 *p, u32 x) {
  p[0] = (u8)x; p[1] = (u8)(x >> 8); p[2] = (u8)(x >> 16); p[3] = (u8)(x >> 24);
}
static inline void put64le(u8 *p, u64 x) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  memcpy(p, &x, 8);
#else
  for (int i = 0; i < 8; i++) p[i] = (u8)(x >> (8 * i));
#endif
}
static inline u64 get64le(const u8 *p) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  u64 x;
  memcpy(&x, p, 8);
  return x;
#else
  u64 x = 0; for (int i = 0; i < 8; i++) x |= (u64)p[i] << (8 * i); return x;
#endif
}
static u32 crc_table[256];
static void crc_init() {
  for (u32 i = 0; i < 256; i++) {
    u32 c = i;
    for (int k = 0; k < 8; k++) c = (c & 1) ? 0x82F63B78u ^ (c >> 1) : c >> 1;
    crc_table[i] = c;
  }
}
static u32 append_crc(u32 state, u32 frame_crc, u32 bytes);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// What moves a sum past 'bytes' more bytes: a power of x, with bits reversed like
// all polynomials here. The product of it and the sum still gets 33 more by the
// multiplication and the reduction.
static constexpr u64 crc_shift(unsigned bytes) {
  u32 c = 1u << 31;
  for (unsigned n = 8 * bytes - 33; n--;) c = c & 1 ? 0x82F63B78u ^ (c >> 1) : c >> 1;
  return c;
}
__attribute__((target("sse4.2,pclmul")))
static u32 crc_hw(u32 c, const u8 *p, size_t n) {
  // Three independent CRC chains hide instruction latency. The latter
  // two start at zero so each contributes only its own bytes to the sum.
  struct Span { size_t bytes; u64 once, twice; };
  static constexpr Span spans[] = {{8192, crc_shift(8192), crc_shift(16384)}, {1024, crc_shift(1024), crc_shift(2048)}, {128, crc_shift(128), crc_shift(256)}};
  for (const Span &span : spans) for (; n >= 3 * span.bytes; p += 3 * span.bytes, n -= 3 * span.bytes) {
    u64 a = c, b = 0, d = 0;
    for (const u8 *q = p, *end = p + span.bytes; q < end; q += 8) {
      a = _mm_crc32_u64(a, get64le(q));
      b = _mm_crc32_u64(b, get64le(q + span.bytes));
      d = _mm_crc32_u64(d, get64le(q + 2 * span.bytes));
    }
    const __m128i x = _mm_clmulepi64_si128(_mm_cvtsi64_si128(a), _mm_cvtsi64_si128(span.twice), 0);
    const __m128i y = _mm_clmulepi64_si128(_mm_cvtsi64_si128(b), _mm_cvtsi64_si128(span.once), 0);
    c = u32(_mm_crc32_u64(0, _mm_cvtsi128_si64(_mm_xor_si128(x, y))) ^ d);
  }
  while (n >= 8) {
    u64 v;
    memcpy(&v, p, 8);
    c = (u32)_mm_crc32_u64(c, v);
    p += 8; n -= 8;
  }
  while (n--) c = _mm_crc32_u8(c, *p++);
  return c;
}
#endif
static inline u32 crc_update(u32 c, const u8 *p, size_t n) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (__builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("pclmul")) return crc_hw(c, p, n);
#endif
  for (size_t i = 0; i < n; i++) c = crc_table[(c ^ p[i]) & 255] ^ (c >> 8);
  return c;
}
static u32 crc32c(const u8 *p, size_t n) { return crc_update(0xffffffffu, p, n) ^ 0xffffffffu; }

// Combine the verified frame CRCs without rereading the frame data.
// Each matrix advances a CRC by a power-of-two number of zero bytes.
static u32 append_crc(u32 state, u32 frame_crc, u32 bytes) {
  if (!state) return frame_crc;
  struct Shifts {
    u32 powers[32][32];
    static u32 apply(const u32 *mat, u32 x) {
      u32 y = 0;
      while (x) {
        y ^= mat[__builtin_ctz(x)];
        x &= x - 1;
      }
      return y;
    }
    Shifts() {
      for (int i = 0; i < 32; ++i) {
        u32 x = 1u << i;
        powers[0][i] = crc_table[x & 255] ^ (x >> 8);
      }
      for (int p = 1; p < 32; ++p)
        for (int i = 0; i < 32; ++i)
          powers[p][i] = apply(powers[p - 1], powers[p - 1][i]);
    }
  };
  static const Shifts shifts;
  while (bytes) {
    state = Shifts::apply(shifts.powers[__builtin_ctz(bytes)], state);
    bytes &= bytes - 1;
  }
  return state ^ frame_crc;
}

static inline u8 zz8(u8 d) { return (u8)((u8)(d << 1) ^ (u8)(0 - (d >> 7))); }
static inline u8 unzz8(u8 z) { return (u8)((z >> 1) ^ (u8)(0 - (z & 1))); }
static inline u16 zz16(u16 d) { return (u16)((u16)(d << 1) ^ (u16)(0 - (d >> 15))); }
static inline u16 unzz16(u16 z) { return (u16)((z >> 1) ^ (u16)(0 - (z & 1))); }
static inline int med_val(int L, int U, int UL) {
  int mn = L < U ? L : U, mx = L < U ? U : L;
  // Clamping the diagonal preserves both boundary predictions.
  return L + U - min(mx, max(mn, UL));
}
// ---------------- reversible transforms ----------------
struct XForm { u8 id = 0; u32 a0 = 0, a1 = 0, a2 = 0; };

static inline u16 med16_pred(const u8 *a, u32 off, u32 W, u32 H, size_t q) {
  u64 qq = H ? (u64)q % ((u64)W * H) : (u64)q;
  u32 row = (u32)(qq / W), col = (u32)(qq % W);
  const u8 *p = a + (size_t)off + 2 * q;
  if (!row && !col) return 0;
  if (!row) return get16le(p - 2);
  if (!col) return get16le(p - 2 * (size_t)W);
  int L = get16le(p - 2), U = get16le(p - 2 * (size_t)W),
      UL = get16le(p - 2 * (size_t)W - 2);
  if (UL >= max(L, U)) return (u16)min(L, U);
  if (UL <= min(L, U)) return (u16)max(L, U);
  return (u16)(L + U - UL);
}
static inline u16 get_word(const u8 *a, size_t p, bool le) {
  return le ? (u16)(a[p] | ((u16)a[p + 1] << 8)) : (u16)(((u16)a[p] << 8) | a[p + 1]);
}
static inline void put_word(u8 *a, size_t p, u16 w, bool le) {
  if (le) { a[p] = (u8)w; a[p + 1] = (u8)(w >> 8); }
  else { a[p] = (u8)(w >> 8); a[p + 1] = (u8)w; }
}
// Machine code names its targets relative to the instruction, so one target
// looks different at every use. Rewriting the low 24 bits to offsets from the
// frame start makes the uses alike. The top byte must be 00 or FF and is kept.
// Each candidate is skipped whole, rewritten or not, so the inverse visits
// exactly the same positions.
static void bcj_x86(u8 *b, size_t n, bool encode, bool rex) {
  auto rewrite = [&](size_t at) {  // of a 32-bit displacement that ends the instruction
    u32 v = get32le(b + at), top = v >> 24, next = at + 4;
    if (top == 0 || top == 0xFF) put32le(b + at, ((encode ? v + next : v - next) & 0xFFFFFF) | top << 24);
    return next;
  };
  for (size_t i = 0; i + 4 < n;) {
#if defined(__SSE2__)
    if (i + 18 <= n) {
      auto load = [&](size_t at) { return _mm_loadu_si128((const __m128i *)(b + at)); };
      auto is = [](__m128i x, int mask, int value) { return _mm_cmpeq_epi8(_mm_and_si128(x, _mm_set1_epi8(char(mask))), _mm_set1_epi8(char(value))); };
      const __m128i x = load(i);
      __m128i hit = is(x, 0xFE, 0xE8);
      if (rex) {
        const __m128i wide = _mm_and_si128(is(x, 0xFB, 0x48), is(load(i + 2), 0xC7, 0x05));
        hit = _mm_or_si128(hit, _mm_andnot_si128(is(load(i + 1), 0xFE, 0xE8), wide));
      }
      const unsigned found = _mm_movemask_epi8(hit);
      if (!found) { i += 16; continue; }
      i += __builtin_ctz(found);
      if (i + 4 >= n) break;
    }
#endif
    if ((b[i] & 0xFE) == 0xE8) i = rewrite(i + 1);  // call or jump
    // Any 64-bit instruction whose operand lies at an offset from the next one.
    // Before a call opcode, the byte tested last could itself be rewritten.
    else if (rex && i + 7 <= n && (b[i] & 0xFB) == 0x48 && (b[i + 1] & 0xFE) != 0xE8 && (b[i + 2] & 0xC7) == 0x05)
      i = rewrite(i + 3);
    else ++i;
  }
}
static void bcj_arm64(u8 *b, size_t n, bool encode) {
  for (size_t i = 0; i + 4 <= n; i += 4) {
    const u32 v = get32le(b + i);
    if (v >> 26 == 0x25) {  // branch with link, in words
      const u32 at = i >> 2;
      put32le(b + i, (v & 0xFC000000) | ((encode ? v + at : v - at) & 0x3FFFFFF));
    } else if ((v & 0x9F000000) == 0x90000000) {  // address of a page
      const u32 at = i >> 12, page = (v >> 29 & 3) | (v >> 3 & 0x1FFFFC);
      const u32 to = (encode ? page + at : page - at) & 0x1FFFFF;
      put32le(b + i, (v & 0x9F00001F) | (to & 3) << 29 | (to >> 2) << 5);
    }
  }
}
#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && __GNUC__ >= 12 && !defined(__clang__) && \
    !defined(__AVX2__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#define PMX_CLONES __attribute__((target_clones("arch=x86-64-v3", "default")))
#else
#define PMX_CLONES
#endif
// Images of 16-bit samples: each is predicted from the ones to the left, above and
// both, and what is left goes to two planes, high bytes first. The offset of the
// first sample is a2, a0 and a1 tell the width and the height, which may be zero.
struct Rows16 {
  size_t start, samples, width, height;
  Rows16(size_t n, const XForm &xf) : start(min<size_t>(n, xf.a2)), samples((n - start) / 2), width(xf.a0), height(xf.a1) {
    // A column of samples is the same as a row.
    if (width == 1) { width = height ? height : max<size_t>(1, samples); height = 1; }
  }
  // Calls f with every row: where it is, its size, and whether there is one above.
  // Before that, g may take many whole rows that are not the first.
  template<class F, class G> void each(F f, G g) const {
    size_t row = 0;
    for (size_t at = 0; at < samples;) {
      size_t some = 0;
      if (row) {
        some = (samples - at) / width;
        if (height) some = min(some, height - row);
        some = g(at, some);
      }
      if (!some) { f(at, min(width, samples - at), row != 0); some = 1; }
      at += some * width;
      row += some;
      if (row == height) row = 0;
    }
  }
};
PMX_CLONES static void split_samples(const u8 *s, size_t n, const XForm &xf, u8 *out) {
  const Rows16 rows(n, xf);
  memcpy(out, s, rows.start);
  if ((n - rows.start) & 1) out[n - 1] = s[n - 1];
  const u8 *const p = s + rows.start;
  u8 *const high = out + rows.start, *const low = high + rows.samples;
  rows.each([&](size_t at, size_t size, bool above) __attribute__((always_inline)) {
    auto put = [&](size_t i, u16 predicted) __attribute__((always_inline)) {
      const u16 z = zz16(u16(get16le(p + 2 * i) - predicted));
      high[i] = z >> 8;
      low[i] = u8(z);
    };
    const size_t up = 2 * rows.width;
    put(at, above ? get16le(p + 2 * at - up) : 0);
    if (!above) for (size_t i = at + 1; i < at + size; ++i) put(i, get16le(p + 2 * i - 2));
    else for (size_t i = at + 1; i < at + size; ++i) {
      const u8 *const x = p + 2 * i;
      const u16 a = get16le(x - 2), b = get16le(x - up), c = get16le(x - up - 2), least = min(a, b), most = max(a, b);
      put(i, u16(a + b - min(most, max(least, c))));
    }
  }, [](size_t, size_t) { return size_t(0); });
}
#if defined(__SSE2__)
static inline void transpose(__m128i *x) {
  __m128i y[8];
  for (unsigned round = 0; round < 3; ++round) {
    for (unsigned i = 0; i < 4; ++i) { y[2 * i] = _mm_unpacklo_epi16(x[i], x[i + 4]); y[2 * i + 1] = _mm_unpackhi_epi16(x[i], x[i + 4]); }
    copy(y, y + 8, x);
  }
}
// Eight rows at a time, each one sample behind the row above it. Then the samples
// above are those that the row above had last, and the ones above to the left are
// those that were above before. Samples are kept less 32768, so that they compare
// as signed numbers. Left of a row all is zero, which makes its first sample follow
// the one above. Returns how many rows it did.
PMX_CLONES static size_t join_bands(const u8 *high, const u8 *low, size_t width, size_t rows, u8 *out) {
  constexpr size_t BAND = 8, MARGIN = 16;
  if (rows < BAND) return 0;
  const size_t stride = width + 2 * MARGIN;
  vector<u16> buffer((BAND + 1) * stride);
  u16 *const row = buffer.data() + MARGIN;  // the last of the band above, then the band
  for (size_t i = 0; i < width; ++i) row[i] = get16le(out + 2 * i - 2 * width) ^ 0x8000;
  size_t done = 0;
  for (; done + BAND <= rows; done += BAND, high += BAND * width, low += BAND * width, out += 2 * BAND * width) {
    for (size_t k = 0; k < BAND; ++k) {
      u16 *const to = row + (k + 1) * stride;
      memset(to - MARGIN, 0, MARGIN * sizeof(u16));
      for (size_t i = 0; i < width; ++i) to[i] = unzz16(u16(high[k * width + i] << 8 | low[k * width + i]));
    }
    __m128i now = _mm_setzero_si128(), above = now;
    for (size_t from = 0; from < width + BAND - 1; from += 8) {
      __m128i x[BAND];
      auto at = [&](size_t k) { return (__m128i *)(row + (k + 1) * stride + from - k); };
      for (size_t k = 0; k < BAND; ++k) x[k] = _mm_loadu_si128(at(k));
      transpose(x);
      for (size_t k = 0; k < 8; ++k) {
        const __m128i corner = above;
        above = _mm_insert_epi16(_mm_slli_si128(now, 2), row[from + k], 0);
        const __m128i least = _mm_min_epi16(now, above), most = _mm_max_epi16(now, above);
        now = _mm_sub_epi16(_mm_add_epi16(_mm_add_epi16(now, above), x[k]), _mm_min_epi16(most, _mm_max_epi16(least, corner)));
        x[k] = now;
      }
      transpose(x);
      for (size_t k = 0; k < BAND; ++k) _mm_storeu_si128(at(k), x[k]);
    }
    for (size_t k = 0; k < BAND; ++k)
      for (size_t i = 0; i < width; ++i) put16le(out + 2 * (k * width + i), row[(k + 1) * stride + i] ^ 0x8000);
    memcpy(row, row + BAND * stride, width * sizeof(u16));
  }
  return done;
}
#else
static size_t join_bands(const u8 *, const u8 *, size_t, size_t, u8 *) { return 0; }
#endif
// The sample above, kept between the one to the left and where that would be if it
// changed as the row above does, is the same prediction. Only this much has to wait
// for the sample to the left.
PMX_CLONES static void join_samples(const u8 *s, size_t n, const XForm &xf, u8 *out) {
  const Rows16 rows(n, xf);
  memcpy(out, s, rows.start);
  if ((n - rows.start) & 1) out[n - 1] = s[n - 1];
  const u8 *const high = s + rows.start, *const low = high + rows.samples;
  u8 *const p = out + rows.start;
  rows.each([&](size_t at, size_t size, bool above) __attribute__((always_inline)) {
    constexpr size_t PART = 512;
    const size_t up = 2 * rows.width;
    int left = 0;
    for (size_t from = at, end = at + size; from < end; from += PART) {
      const size_t some = min(PART, end - from);
      u16 rest[PART];
      for (size_t i = 0; i < some; ++i) rest[i] = unzz16(u16(high[from + i] << 8 | low[from + i]));
      u8 *const q = p + 2 * from;
      if (!above) {
        for (size_t i = 0; i < some; ++i) { left = u16(left + rest[i]); put16le(q + 2 * i, left); }
        continue;
      }
      int fall[PART], rise[PART];
      size_t i = 0;
      if (from == at) { left = u16(get16le(q - up) + rest[0]); put16le(q, left); i = 1; }
      for (size_t k = i; k < some; ++k) {
        const int change = get16le(q + 2 * k - up) - get16le(q + 2 * k - up - 2);
        fall[k] = min(change, 0);
        rise[k] = max(change, 0);
      }
      for (; i < some; ++i) {
        left = u16(min(max(int(get16le(q + 2 * i - up)), left + fall[i]), left + rise[i]) + rest[i]);
        put16le(q + 2 * i, left);
      }
    }
  }, [&](size_t at, size_t count) { return join_bands(high + at, low + at, rows.width, count, p + 2 * at); });
}
// Addresses change in place.
static bool of_addresses(const XForm &xf) { return xf.id == 11 || xf.id == 13 || xf.id == 14; }
static void move_addresses(Bytes &a, const XForm &xf, bool encode) {
  if (xf.id != 14) bcj_x86(a.data(), a.size(), encode, xf.id == 13);
  else bcj_arm64(a.data(), a.size(), encode);
}
static void transform_forward(const Bytes &a, Bytes &t, const XForm &xf) {
  size_t n = a.size();
  t.resize(n);
  switch (xf.id) {
    case 12: {
      size_t p = 0;
      for (size_t c = 0; c < xf.a0; ++c)
        for (size_t j = c; j < n; j += xf.a0) t[p++] = a[j];
      break;
    }
    case 1: case 2: case 3: case 4: case 5: case 6: {
      static const size_t ST[6] = {1, 2, 4, 8, 16, 256};
      size_t s = ST[xf.id - 1];
      for (size_t i = 0; i < n; i++) {
        u8 prev = i >= s ? a[i - s] : 0;
        t[i] = zz8((u8)(a[i] - prev));
      }
      break;
    }
    case 7: case 8: {
      bool le = xf.id == 7;
      size_t m = n / 2;
      u16 prev = 0;
      for (size_t k = 0; k < m; k++) {
        u16 w = get_word(a.data(), 2 * k, le);
        u16 z = zz16((u16)(w - prev));
        t[k] = (u8)(z >> 8); t[m + k] = (u8)z; prev = w;
      }
      if (n & 1) t[n - 1] = a[n - 1];
      break;
    }
    case 10: split_samples(a.data(), n, xf, t.data()); break;
    default: break;
  }
}
// May use up t.
static void transform_inverse(Bytes &t, Bytes &a, const XForm &xf) {
  size_t n = t.size();
  a.assign(n, 0);
  switch (xf.id) {
    case 0: a = t; break;
    case 12: {
      size_t p = 0;
      for (size_t c = 0; c < xf.a0; ++c)
        for (size_t j = c; j < n; j += xf.a0) a[j] = t[p++];
      break;
    }
    case 1: case 2: case 3: case 4: case 5: case 6: {
      static const size_t ST[6] = {1, 2, 4, 8, 16, 256};
      size_t s = ST[xf.id - 1];
      for (size_t i = 0; i < n; i++) {
        u8 prev = i >= s ? a[i - s] : 0;
        a[i] = (u8)(prev + unzz8(t[i]));
      }
      break;
    }
    case 7: case 8: {
      bool le = xf.id == 7;
      size_t m = n / 2;
      u16 prev = 0;
      for (size_t k = 0; k < m; k++) {
        u16 z = (u16)(((u16)t[k] << 8) | t[m + k]);
        u16 w = (u16)(prev + unzz16(z));
        put_word(a.data(), 2 * k, w, le); prev = w;
      }
      if (n & 1) a[n - 1] = t[n - 1];
      break;
    }
    case 9: {
      size_t off = xf.a2;
      if (off > n) off = n;
      for (size_t i = 0; i < off; i++) a[i] = t[i];
      size_t M = n - off;
      u32 W = xf.a0;
      u64 period = xf.a1 ? (u64)W * xf.a1 : 0;
      bool wrap = period && period < (u64)M;
      u64 qq = 0;
      u32 row = 0, col = 0;
      for (size_t q = 0; q < M; q++) {
        size_t i = off + q;
        int pr;
        if (!row && !col) pr = 0;
        else if (!row) pr = a[i - 1];
        else if (!col) pr = a[i - W];
        else pr = med_val(a[i - 1], a[i - W], a[i - W - 1]);
        a[i] = (u8)(pr + unzz8(t[i]));
        if (wrap && ++qq == period) { qq = 0; row = col = 0; continue; }
        if (++col == W) { col = 0; ++row; }
      }
      break;
    }
    case 10: join_samples(t.data(), n, xf, a.data()); break;
    default: a = t; break;
  }
}
static bool valid_xform(const XForm &xf, size_t len) {
  if (xf.id == 0 || (xf.id >= 1 && xf.id <= 6) || xf.id == 11 || xf.id == 13 || xf.id == 14)
    return xf.a0 == 0 && xf.a1 == 0 && xf.a2 == 0;
  if (xf.id == 7 || xf.id == 8)
    return xf.a0 == 0 && xf.a1 == 0 && xf.a2 == 0 && (len & 1) == 0;
  if (xf.id == 12)
    return xf.a0 >= 3 && xf.a0 <= 64 && xf.a1 == 0 && xf.a2 == 0;
  if (xf.id == 15)  // the size of the text as UTF-8, and whether high bytes come first
    return xf.a0 >= 1 && xf.a0 <= len / 2 * 3 && xf.a1 <= 1 && xf.a2 == 0 && (len & 1) == 0;
  if (xf.id == 9 || xf.id == 10)
    return xf.a0 >= 1 && xf.a0 <= MAX_DIM && xf.a1 <= MAX_DIM && xf.a2 <= len;
  return false;
}

// ---------------- deterministic transform selection ----------------
// Fixed-point log2 (Q16) from the top 16 bits of x, no floating point/libm.
static constexpr u16 LOG2_FRAC[256] = {
  0, 369, 736, 1102, 1466, 1829, 2190, 2551, 2909, 3267, 3623, 3978, 4331, 4683, 5034, 5384,
  5732, 6079, 6425, 6769, 7112, 7454, 7795, 8134, 8473, 8810, 9146, 9480, 9814, 10146, 10477, 10807,
  11136, 11464, 11791, 12116, 12440, 12764, 13086, 13407, 13727, 14046, 14363, 14680, 14996, 15310, 15624, 15937,
  16248, 16559, 16868, 17177, 17484, 17791, 18096, 18401, 18704, 19007, 19308, 19609, 19909, 20207, 20505, 20802,
  21098, 21393, 21687, 21980, 22272, 22564, 22854, 23144, 23433, 23720, 24007, 24293, 24579, 24863, 25146, 25429,
  25711, 25992, 26272, 26551, 26830, 27108, 27384, 27660, 27936, 28210, 28484, 28757, 29029, 29300, 29571, 29840,
  30109, 30378, 30645, 30912, 31178, 31443, 31707, 31971, 32234, 32496, 32758, 33019, 33279, 33538, 33797, 34055,
  34312, 34569, 34825, 35080, 35334, 35588, 35841, 36094, 36346, 36597, 36847, 37097, 37346, 37595, 37842, 38090,
  38336, 38582, 38827, 39072, 39316, 39559, 39802, 40044, 40286, 40527, 40767, 41006, 41246, 41484, 41722, 41959,
  42196, 42432, 42667, 42902, 43137, 43370, 43603, 43836, 44068, 44300, 44530, 44761, 44990, 45220, 45448, 45676,
  45904, 46131, 46357, 46583, 46809, 47034, 47258, 47482, 47705, 47928, 48150, 48372, 48593, 48813, 49034, 49253,
  49472, 49691, 49909, 50127, 50344, 50560, 50776, 50992, 51207, 51422, 51636, 51850, 52063, 52276, 52488, 52700,
  52911, 53122, 53332, 53542, 53751, 53960, 54169, 54377, 54584, 54791, 54998, 55204, 55410, 55615, 55820, 56025,
  56229, 56432, 56635, 56838, 57040, 57242, 57443, 57644, 57845, 58045, 58245, 58444, 58643, 58841, 59039, 59237,
  59434, 59631, 59827, 60023, 60219, 60414, 60609, 60803, 60997, 61190, 61384, 61576, 61769, 61961, 62152, 62343,
  62534, 62725, 62915, 63104, 63294, 63483, 63671, 63859, 64047, 64234, 64421, 64608, 64794, 64980, 65166, 65351};
static constexpr u64 log2_fp(u64 x) {
  if (!x) return 0;
  int e = 63 - __builtin_clzll(x);
  u64 y = e >= 15 ? (x >> (e - 15)) : (x << (15 - e));
  u32 idx = (u32)((y - 32768) >> 7);
  if (idx > 255) idx = 255;
  return (u64)e * 65536 + LOG2_FRAC[idx];
}
// Small numbers times their logarithms.
struct SmallCosts {
  static constexpr u32 COUNT = 1024;
  u32 of[COUNT] = {};
  constexpr SmallCosts() { for (u32 x = 1; x < COUNT; ++x) of[x] = u32(x * log2_fp(x)); }
};
static constexpr SmallCosts small_costs;
static u64 cost_bits(const u32 *h, int n, int bins) {
  if (n <= 0) return 0;
  u64 c = (u64)n * log2_fp((u64)n);
  for (int i = 0; i < bins; i++)
    c -= h[i] < SmallCosts::COUNT ? small_costs.of[h[i]] : h[i] * log2_fp(h[i]);
  return c;  // total bits in Q16
}
static void make_samples(size_t M, int count, u64 seed, vector<size_t> &out) {
  if (M == 0) { out.clear(); return; }
  if ((size_t)count >= M) {
    out.resize(M);
    for (size_t i = 0; i < M; i++) out[i] = i;
    return;
  }
  out.resize((size_t)count);
  u64 s = seed;
  for (int i = 0; i < count; i++) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    u64 base = (u64)i * M / (u64)count;
    u64 span = M / (u64)count;
    size_t p = (size_t)(base + (u64)(s % (span ? span : 1)));
    if (p >= M) p = M - 1;
    out[i] = p;
  }
}
static u64 med_score(const u8 *raw, u32 width, const vector<size_t> &pos) {
  int n = (int)pos.size();
  if (!n) return ~0ull;
  u32 hi[256] = {0}, lo[256] = {0};
  for (size_t q : pos) {
    u16 w = get16le(raw + 2 * q);
    u16 z = zz16((u16)(w - med16_pred(raw, 0, width, 0, q)));
    hi[z >> 8]++; lo[z & 255]++;
  }
  u64 bits = cost_bits(hi, n, 256) + cost_bits(lo, n, 256);
  return (bits << 16) / (u64)(2 * n);
}

#include "legacy_decode.inc"

namespace pmx {
constexpr u32 DEFAULT_BLOCK = 8u << 20;
// Uninitialized scratch storage that is kept between frames.
template<class T>
struct Buffer {
  T *p = nullptr;
  size_t bytes = 0;
  Buffer() = default;
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() { free(p); }
  T *reserve(size_t n) {
    const size_t need = n * sizeof(T);
    if (need <= bytes) return p;
    free(p);
    p = nullptr;
    bytes = 0;
    p = (T *)allocate(need);
    bytes = need;
    return p;
  }
};
// Screen interleaved numeric data with short samples spread across the frame.
static XForm filter(const Bytes &raw) {
  if (raw.size() < 16384) return {};
  constexpr size_t S = 4096;
  u32 plain[256] = {}, high[256] = {}, low[256] = {};
  int x86 = 0, arm64 = 0;
  for (size_t chunk = 0; chunk < 32; ++chunk) {
    size_t start = ((raw.size() - 256) * chunk / 32 + 16) & ~size_t(3);
    // Count calls of near targets. Unlinked code calls offset zero everywhere
    // and is best left alone, so those count against.
    for (size_t j = start; j < start + 128; ++j)
      if ((raw[j] & 0xfe) == 0xe8 && (raw[j + 4] == 0 || raw[j + 4] == 255)) x86 += get32le(&raw[j + 1]) ? 1 : -1;
    for (size_t j = start; j < start + 128; j += 4) {
      const u32 v = get32le(&raw[j]), top = v >> 22;
      if (top == 0x250 || top == 0x25f) arm64 += v << 6 ? 1 : -1;
    }
    for (size_t j = start; j < start + 128; j += 2) {
      ++plain[raw[j]]; ++plain[raw[j + 1]];
      const u16 z = zz16(u16(get16le(&raw[j]) - get16le(&raw[j - 2])));
      ++high[z >> 8]; ++low[z & 255];
    }
  }
  // Neither count passes a few by chance.
  if (max(x86, arm64) >= 10) return XForm{u8(x86 >= arm64 ? 13 : 14), 0, 0, 0};
  // Images of 16-bit samples are predicted from the pixels around.
  if ((raw.size() & 1) || cost_bits(high, S / 2, 256) + cost_bits(low, S / 2, 256) >= cost_bits(plain, S, 256) * 93 / 100) return {};
  vector<size_t> pos;
  make_samples(raw.size() / 2, S / 2, 0xd1b54a32d192ed03ull, pos);
  // Width one predicts from the preceding word. Compare all widths
  // on the same positions so a row pattern cannot bias the sample.
  u64 score = med_score(raw.data(), 1, pos) * 97 / 100;
  u32 width = 0;
  for (u32 w = 64; w <= 4096; w *= 2) {
    u64 sc = med_score(raw.data(), w, pos);
    if (sc < score) { score = sc; width = w; }
  }
  return width ? XForm{10, width, 0, 0} : XForm{};
}
} // namespace pmx

// Let the loader pick the hot loops built for the machine's bit instructions.
#include "words.inc"
#include "utf16.inc"
#include "regions.inc"
#include "common.inc"
#include "runs.inc"

// Methods in use for new frames. Those from 6 to 12 belong to development builds.
enum : u8 { RUNS = 13, WORDS = 14, MIXED = 15 };
constexpr unsigned HALVINGS = 5;  // of the size of a mixed frame's parts
struct FrameHead {
  u32 raw_len = 0, packed_len = 0;
  u8 method = 0, param = 0, xform = 0;
  XForm xf;
  u32 crc = 0, packed_crc = 0;
};
static const size_t HEADER_SIZE = 12, FRAME_HEADER_SIZE = 36, FOOTER_SIZE = 20, SHORT_SIZE = 16;

static void write_frame_header(u8 *b, const FrameHead &f) {
  put32le(b, f.raw_len); put32le(b + 4, f.packed_len);
  b[8] = f.method; b[9] = f.param; b[10] = f.xform; b[11] = 0;
  put32le(b + 12, f.xf.a0); put32le(b + 16, f.xf.a1); put32le(b + 20, f.xf.a2);
  put32le(b + 24, f.crc); put32le(b + 28, f.packed_crc);
  put32le(b + 32, crc32c(b, 32));
}
static bool parse_frame_header(const u8 *b, u32 block_bytes, FrameHead &f) {
  if (crc32c(b, 32) != get32le(b + 32)) return fail("frame header CRC mismatch");
  f.raw_len = get32le(b); f.packed_len = get32le(b + 4);
  f.method = b[8]; f.param = b[9]; f.xform = b[10];
  f.xf = XForm{f.xform, get32le(b + 12), get32le(b + 16), get32le(b + 20)};
  f.crc = get32le(b + 24); f.packed_crc = get32le(b + 28);
  if (f.method >= 6 && f.method <= 12) return fail("made by an earlier development build, which only that build can unpack");
  if (b[11] != 0) return fail("invalid frame reserved byte");
  if (f.raw_len < 1 || f.raw_len > block_bytes) return fail("invalid frame raw length");
  if (f.xform == 15 && f.method != WORDS && f.method != RUNS) return fail("invalid text transform");
  if (f.xform >= 12 && f.xform != 15 && f.method != RUNS && !(f.xform == 12 && f.method == 5)) return fail("invalid record transform");
  if (f.method != MIXED && !valid_xform(f.xf, f.raw_len)) return fail("invalid frame transform");
  if (f.method == 0) {
    if (f.param != 0 || f.xform != 0 || f.packed_len != f.raw_len)
      return fail("invalid STORE frame");
  } else if (f.method == 5) {
    if (f.param > 2 || (f.xform > 8 && !(f.param && f.xform >= 10 && f.xform <= 12)) ||
        f.packed_len < joint::HEADER + (f.param == 2 ? joint::SYMBOLS / 2 : 0) || f.packed_len >= f.raw_len)
      return fail("invalid PMX frame");
  } else if (f.method == WORDS) {
    if (f.param || (f.xform && f.xform != 15) || f.packed_len >= f.raw_len) return fail("invalid word frame");
  } else if (f.method == MIXED) {
    if (f.param || f.xform > HALVINGS || f.xf.a0 || f.xf.a1 || f.xf.a2 || f.packed_len >= f.raw_len) return fail("invalid mixed frame");
  } else if (f.method == RUNS) {
    if (f.param || f.packed_len < runs::FIELDS * 2 + 1 || f.packed_len >= f.raw_len) return fail("invalid run frame");
  } else if (f.method == 4) {
    if (f.param || f.xform || f.packed_len < 2 || f.packed_len >= f.raw_len)
      return fail("invalid LZ frame");
  } else if (f.method == 1) {
    if (f.param != 0 || f.packed_len < 5 || f.packed_len >= f.raw_len)
      return fail("invalid PRED frame");
  } else if (f.method == 2) {
    if ((f.param >> 6) != 0 || (f.param & 15) > 9 || f.packed_len < 4 ||
        f.packed_len >= f.raw_len)
      return fail("invalid MIX frame");
  } else if (f.method == 3) {
    if (f.param > 2 || f.packed_len < 5 || f.packed_len >= f.raw_len)
      return fail("invalid NIBBLE frame");
  } else {
    return fail("unknown frame method");
  }
  return true;
}
static u64 frame_need(u8 method, u32 raw_len, u32 packed_len, u8 xform, u8 param) {
  if (method == 0) return raw_len;
  if (method == 5) {
    u64 tables = param ? joint::GROUPS * joint::SIZE * sizeof(joint::Literal) : 0;
    return 2ull * raw_len + packed_len + joint::SCRATCH + tables;
  }
  if (method == WORDS) {
    const u64 text = xform ? raw_len / 2 * 3ull : raw_len;
    return (xform ? raw_len : 0) + text + packed_len + words::decode_workspace(text);
  }
  // Either part may be nearly all of it.
  if (method == MIXED)
    return 2 * ((u64)raw_len + packed_len) + max(raw_len + runs::decode_workspace(raw_len), words::decode_workspace(raw_len));
  if (method == RUNS) {
    const u64 most = xform == 15 ? raw_len / 2 * 3ull : raw_len;
    return (xform ? raw_len : 0) + most + packed_len + runs::decode_workspace(most);
  }
  if (method == 4) return (u64)raw_len + packed_len;
  u64 model = method == 1 ? (1ull << 20)
                          : method == 2 ? mix_workspace(14 + (param & 15))
                                        : nibble_workspace(param, raw_len);
  u64 buffers = (u64)packed_len + raw_len + (xform ? (u64)raw_len : 0);
  return model + buffers;
}

// ---------------- checked file/stream I/O, atomic output ----------------
static bool read_exact(FILE *f, u8 *dst, size_t n) {
  size_t got = 0;
  while (got < n) {
    size_t r = fread(dst + got, 1, n - got, f);
    got += r;
    if (r == 0) {
      if (ferror(f)) return fail("input read error");
      return fail("unexpected end of input");
    }
  }
  return true;
}
static bool read_block(FILE *f, Bytes &v, size_t cap, bool &eof) {
  if (v.empty()) {
    // Use regular-file size only as an allocation hint. Reading one
    // extra byte lets fread detect EOF without growing a short block.
    struct stat st;
    size_t initial = 256 << 10;
    int fd = fileno(f);
    if (fd >= 0 && fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0)
      initial = min<u64>(cap, u64(st.st_size) + 1);
    v.resize(min(cap, initial));
  }
  size_t got = 0;
  eof = false;
  while (got < cap) {
    if (got == v.size()) {
      // Reserve once, but only clear as much storage as the next read needs.
      v.reserve(cap);
      v.resize(min(cap, got * 4));
    }
    size_t r = fread(v.data() + got, 1, v.size() - got, f);
    got += r;
    if (r == 0) {
      if (ferror(f)) return fail("input read error");
      eof = true;
      break;
    }
  }
  if (got == 0) v.clear(); else v.resize(got);
  return true;
}
struct Input {
  FILE *f = nullptr; bool is_stdin = false; string path;
  const u8 *data = nullptr;
  size_t left = 0;

  bool exact(u8 *dst, size_t n) {
    if (f) return read_exact(f, dst, n);
    if (n > left) return fail("unexpected end of input");
    if (n) { memcpy(dst, data, n); data += n; left -= n; }
    return true;
  }
  bool block(Bytes &v, size_t cap, bool &eof) {
    if (f) return read_block(f, v, cap, eof);
    const size_t n = min(left, cap);
    v.resize(n);
    if (!exact(v.data(), n)) return false;
    eof = left == 0;
    return true;
  }
  bool open(const string &p) {
    path = p;
    if (p == "-") { f = stdin; is_stdin = true; }
    else { f = fopen(p.c_str(), "rb"); if (!f) return fail("cannot open input: " + p); }
    return true;
  }
  void close() { if (f && !is_stdin) fclose(f); f = nullptr; }
};
struct Output {
  FILE *f = nullptr; bool is_stdout = false; string dest, temp;
  u8 *data = nullptr; size_t capacity = 0;
  u64 bytes = 0; bool active = false;
  bool open(const string &path, bool force) {
    if (path == "-") {
      f = stdout; is_stdout = true; active = true;
      setvbuf(stdout, nullptr, _IOFBF, 1 << 20);
      return true;
    }
    dest = path;
    struct stat st;
    bool exists = false; mode_t mode = 0;
    if (stat(path.c_str(), &st) == 0) {
      exists = true;
      (void)exists;
      if (S_ISDIR(st.st_mode)) return fail("output path is a directory");
      if (!force) return fail("output exists (use -f to overwrite)");
      if (S_ISREG(st.st_mode)) mode = st.st_mode & 07777;
    } else if (errno != ENOENT) {
      return fail("cannot stat output path");
    }
    if (!mode) {
      mode_t um = umask(0); umask(um);
      mode = (mode_t)(0666 & ~um);
    }
    temp = dest + ".tmp.XXXXXX";
    vector<char> tmpl(temp.begin(), temp.end()); tmpl.push_back('\0');
    int fd = mkstemp(tmpl.data());
    if (fd < 0) return fail("cannot create temporary output");
    temp.assign(tmpl.data());
    if (fchmod(fd, mode) != 0) {
      ::close(fd); ::unlink(temp.c_str()); return fail("cannot set output permissions");
    }
    f = fdopen(fd, "wb");
    if (!f) { ::close(fd); ::unlink(temp.c_str()); return fail("cannot open temporary output"); }
    setvbuf(f, nullptr, _IOFBF, 1 << 20);
    active = true; (void)exists;
    return true;
  }
  bool write(const void *p, size_t n) {
    if (n == 0) return true;
    if (!f) {
      if (n > capacity - bytes) return fail("output buffer too small");
      memcpy(data + bytes, p, n);
    } else if (fwrite(p, 1, n, f) != n) return fail("output write error");
    bytes += n;
    return true;
  }
  bool commit() {
    if (!active) return fail("output not open");
    if (is_stdout) {
      if (fflush(f) != 0 || ferror(f)) { active = false; return fail("output write error"); }
      active = false;
      return true;
    }
    bool ok = fflush(f) == 0 && !ferror(f);
    if (ok && fsync(fileno(f)) != 0) ok = false;
    if (fclose(f) != 0) ok = false;
    f = nullptr;
    if (!ok) { ::unlink(temp.c_str()); active = false; return fail("output write error"); }
    if (rename(temp.c_str(), dest.c_str()) != 0) {
      ::unlink(temp.c_str()); active = false; return fail("cannot replace output file");
    }
    active = false;
    return true;
  }
  void abort() {
    if (!active) return;
    if (!is_stdout) {
      if (f) fclose(f);
      ::unlink(temp.c_str());
    } else if (f) {
      fflush(f);
    }
    f = nullptr; active = false;
  }
};

// ---------------- frame encode/decode ----------------
enum { JOB_FREE = 0, JOB_QUEUED = 1, JOB_RUNNING = 2, JOB_DONE = 3 };
struct Job {
  pmx::Buffer<u8> scratch;
  optional<words::DecodeWorkspace> word_decoder;
  words::Workspace word_workspace;
  optional<runs::Workspace> run_workspace;
  Bytes filtered, spare, mixed;  // encoder buffers kept between frames
  int state = JOB_FREE;
  bool ok = false;
  string err;
  FrameHead f;
  u8 hdr[FRAME_HEADER_SIZE] = {0};
  Bytes block, archive;  // encode input and finished frames
  vector<FrameHead> frames;
  Bytes raw;     // frame to encode / decode output
  Bytes packed;  // encode output payload / decode input payload
  // Regular files are read and written by the workers. No file is -1.
  int file = -1;
  u64 file_at = 0;
  size_t file_bytes = 0;
  u64 needs[3] = {};  // what the decoders may have kept: old methods, runs, words
  void release() {
    word_decoder.reset();
    run_workspace.reset();
    for (Bytes *b : {&filtered, &spare, &mixed, &block, &archive, &raw, &packed}) Bytes().swap(*b);
    for (u64 &k : needs) k = 0;
  }
};
static bool read_at(int file, u8 *p, size_t n, u64 at) {
  for (ssize_t got; n; p += got, n -= got, at += got) {
    got = pread(file, p, n, (off_t)at);
    if (got < 0 && errno == EINTR) got = 0;
    else if (got <= 0) return false;
  }
  return true;
}
static bool write_at(int file, const u8 *p, size_t n, u64 at) {
  for (ssize_t put; n; p += put, n -= put, at += put) {
    put = pwrite(file, p, n, (off_t)at);
    if (put < 0 && errno == EINTR) put = 0;
    else if (put <= 0) return false;
  }
  return true;
}

// All of an image mostly suits the same filter, and samples of it that are really
// coded tell which one. Returns whether there is any.
static bool suit_image(Job &job, const Bytes &data, regions::Image image, vector<u8> &filters) {
  constexpr size_t SAMPLES = 4;
  const size_t n = data.size(), some = min(regions::UNIT, max<size_t>(n / (8 * SAMPLES), min<size_t>(16 << 10, n / SAMPLES))) & ~size_t(4095), regions = regions::units(n);
  const auto code = [](unsigned width, unsigned kind) { return u8(width | kind << regions::WIDTH_BITS); };
  const int mixed = -1;
  int best = mixed;
  size_t least = ~size_t(0);
  Bytes sample(SAMPLES * some), coded;
  for (const int kind : {mixed, 0, int(code(image.pixel, 1)), int(code(1, 0)), int(code(1, image.pixel == 3 ? 1 : image.pixel == 4 ? 2 : 3))}) {
    if (kind > 0 && !regions::Filter(kind).valid()) continue;
    for (size_t k = 0; k < SAMPLES; ++k) {
      const size_t r = regions * (2 * k + 1) / (2 * SAMPLES), at = min(r * regions::UNIT, n - some);
      regions::split_part(data, at, some, kind == mixed ? filters[r] : kind, image.row, sample.data() + k * some);
    }
    if (!runs::encode(sample, {}, coded, *job.run_workspace, job.scratch, runs::Care::QUICK)) continue;
    // The filters that suit each region alone are the first, and must clearly lose.
    const size_t bits = coded.size() * (kind == mixed ? 94 : 100);
    if (bits < least) { least = bits; best = kind; }
  }
  if (best != mixed) fill(filters.begin(), filters.begin() + regions, u8(best));
  return any_of(filters.begin(), filters.begin() + regions, [](u8 f) { return f != 0; });
}

// Where one filter suits most regions, it may suit the others as well, whatever
// the quick estimate said. Parts of these are really coded both ways to find out.
static void suit_others(Job &job, const Bytes &data, vector<u8> &filters) {
  constexpr size_t SAMPLES = 4;
  const size_t n = data.size(), regions = regions::units(n);
  size_t uses[256] = {};
  for (size_t r = 0; r < regions; ++r) ++uses[filters[r]];
  const u8 usual = max_element(uses, uses + 256) - uses;
  if (!usual || uses[usual] * 2 < regions || uses[usual] == regions) return;
  vector<size_t> others;
  for (size_t r = 0; r < regions; ++r) if (filters[r] != usual && n - r * regions::UNIT >= regions::UNIT) others.push_back(r);
  if (others.empty()) return;
  const size_t count = min(others.size(), SAMPLES), some = regions::UNIT / 2;
  Bytes sample(count * some), coded;
  size_t sizes[2];
  for (const bool same : {false, true}) {
    for (size_t k = 0; k < count; ++k) {
      const size_t r = others[others.size() * k / count];
      regions::split_part(data, r * regions::UNIT + some / 2, some, same ? usual : filters[r], get16le(filters.data() + regions), sample.data() + k * some);
    }
    sizes[same] = runs::encode(sample, {}, coded, *job.run_workspace, job.scratch, runs::Care::QUICK) ? coded.size() : sample.size();
  }
  if (sizes[true] < sizes[false]) fill(filters.begin(), filters.begin() + regions, usual);
}

// Words shrink prose much more than matches do, but decode half as fast, so they
// have to save a good part. What they save in the middle of a text tells well
// enough what they save in all of it. If they do, codes the text in job.packed.
static bool encode_words(Job &job, const Bytes &text) {
  constexpr size_t SAMPLE = 1 << 18, PERCENT = 8;
  if (text.size() < words::SHORT) return false;
  const size_t size = min(text.size(), SAMPLE), at = (text.size() - size) / 2;
  const Bytes sample(text.begin() + at, text.begin() + at + size);
  return words::encode(sample, job.packed, job.word_workspace, job.scratch) &&
         runs::encode(sample, {}, job.spare, *job.run_workspace, job.scratch, size < runs::BRISK ? runs::Care::BRISK : runs::Care::USUAL) &&
         job.packed.size() * 100 < job.spare.size() * (100 - PERCENT) &&
         (size == text.size() || words::encode(text, job.packed, job.word_workspace, job.scratch));
}

// Encodes one frame. Changes the input.
static void encode_job(Job &job) {
  Bytes &raw = job.raw;
  FrameHead f;
  f.raw_len = (u32)raw.size();
  f.crc = crc32c(raw.data(), raw.size());
  Bytes &payload = job.packed;
  if (!job.run_workspace) job.run_workspace.emplace();
  const words::Look look = words::look(raw.data(), raw.size());
  // Bytes that are neither ASCII nor UTF-8 but go in rows are the pixels of an image.
  const bool text = look.text(16) && !(look.doubtful() && regions::likely_image(raw.data(), raw.size()).row);
  // No filter helps plain text or noise. Numbers and encoded data may gain from one.
  const bool prose = text && !look.numeric() && !look.doubtful(), plain = prose || runs::noise(raw.data(), raw.size());
  const auto encode = [&](const Bytes &data, const vector<u8> &filters, Bytes &out) {
    const bool brisk = prose && data.size() < runs::BRISK;
    return runs::encode(data, filters, out, *job.run_workspace, job.scratch, brisk ? runs::Care::BRISK : runs::Care::USUAL);
  };
  bool big = false;
  if (text && utf16::likely(raw.data(), raw.size(), big)) {
    utf16::encode(raw.data(), raw.size(), big, job.filtered);
    const bool worded = encode_words(job, job.filtered);
    if ((worded || encode(job.filtered, {}, payload)) && payload.size() < raw.size()) {
      f.method = worded ? WORDS : RUNS;
      f.xf = XForm{f.xform = 15, u32(job.filtered.size()), big, 0};
    }
  }
  if (!f.method && text && encode_words(job, raw)) f.method = WORDS;
  if (!f.method) {
    XForm xf = plain ? XForm{} : pmx::filter(raw);
    // Filters work in place if nothing is to be tried without them.
    const bool brief = raw.size() < words::SHORT, whole = xf.id && !of_addresses(xf);
    Bytes &data = brief || whole ? job.filtered : raw;
    if (whole) transform_forward(raw, data, xf);
    if (xf.id == 10 && !regions::better(data, raw)) xf = {};
    if (of_addresses(xf)) {
      if (brief) data = raw;
      move_addresses(data, xf, true);
    }
    vector<u8> filters;
    const Bytes &source = xf.id ? data : raw;
    regions::Image image = {};
    bool filtered = !plain && xf.id != 10 && regions::choose(source, filters, image, !brief || look.doubtful() || !look.text(16));
    if (image.row) filtered = suit_image(job, source, image, filters);
    else if (filtered) suit_others(job, source, filters);
    if (filtered) {
      regions::refine(source, filters, image.row);
      regions::split_all(source, filters.data(), data);
    }
    else filters.clear();
    if (encode(xf.id || !filters.empty() ? data : raw, filters, payload)) {
      f.method = RUNS; f.xform = xf.id; f.xf = xf;
    } else {
      if (&data == &raw && !filters.empty()) regions::join_all(raw, filters.data());
      if (&data == &raw && xf.id) move_addresses(raw, xf, false);
      payload = raw;
    }
    // Samples may mislead, such as those of text with a steady rhythm, and a brief
    // frame is soon coded again.
    if (!filters.empty() && f.method == RUNS && !xf.id && brief &&
        encode(raw, {}, job.spare) && job.spare.size() < payload.size()) payload.swap(job.spare);
  }
  f.packed_len = (u32)payload.size();
  f.packed_crc = f.method ? crc32c(payload.data(), payload.size()) : f.crc;  // the same if stored
  write_frame_header(job.hdr, f);
  job.f = f;
}

// A mixed frame holds a frame of the block's text and one of everything else,
// each as if it were a file, so that every codec sees all the repeats that it is
// good at. The bits after the two frames tell which parts of the block are text.
constexpr size_t MAX_PART = 1 << 16;
static size_t parts(size_t n, size_t part) { return (n + part - 1) / part; }
static bool is_text(const u8 *map, size_t part) { return map[part / 8] >> part % 8 & 1; }

static void encode_block(Job &job) {
  Bytes &block = job.block;
  const size_t n = block.size();
  // Smaller blocks have smaller parts.
  unsigned halvings = 0;
  while (halvings < HALVINGS && n < 64 * (MAX_PART >> halvings)) ++halvings;
  const size_t part = MAX_PART >> halvings;
  job.archive.clear();
  job.frames.clear();
  auto append = [&] {
    job.archive.insert(job.archive.end(), job.hdr, job.hdr + FRAME_HEADER_SIZE);
    job.archive.insert(job.archive.end(), job.packed.begin(), job.packed.end());
  };
  vector<u8> map((parts(n, part) + 7) / 8);
  size_t text = 0, turns = 0;  // from text to something else or back
  // Tables of numbers between text pass for either kind, and stay with most of
  // the others. Packed data has as few control bytes as some of them, but no zeros.
  enum : u8 { DATA, TABLE, TEXT };
  vector<u8> kinds(parts(n, part));
  size_t count[3] = {};
  for (size_t p = 0; p < kinds.size(); ++p) {
    const words::Look look = words::look(block.data() + p * part, min(part, n - p * part));
    kinds[p] = look.text(24) ? TEXT : look.text(5) && look.zero * 8 >= look.total ? TABLE : look.text(16) ? TEXT : DATA;
    ++count[kinds[p]];
  }
  bool before = false;
  for (size_t p = 0; p < kinds.size(); ++p) {
    const bool is = kinds[p] == TEXT || (kinds[p] == TABLE && count[TEXT] > count[DATA]);
    turns += p && is != before;
    before = is;
    if (!is) continue;
    map[p / 8] |= 1 << p % 8;
    text += min(part, n - p * part);
  }
  // Little text is better off with the matches of the data around it, and so are
  // small pieces of text, as in the pages of a database.
  if (text >= n / 5 && n - text >= 3 * part && turns * 6 <= kinds.size()) {
    FrameHead f;
    f.method = MIXED; f.raw_len = (u32)n; f.xform = halvings;
    job.archive.resize(FRAME_HEADER_SIZE);
    for (const bool kind : {true, false}) {
      job.raw.clear();
      for (size_t at = 0; at < n; at += part)
        if (is_text(map.data(), at / part) == kind) job.raw.insert(job.raw.end(), block.begin() + at, block.begin() + min(n, at + part));
      encode_job(job);
      append();
    }
    job.archive.insert(job.archive.end(), map.begin(), map.end());
    const size_t packed = job.archive.size() - FRAME_HEADER_SIZE;
    if (packed < n) {
      f.packed_len = (u32)packed;
      f.crc = crc32c(block.data(), n);
      f.packed_crc = crc32c(job.archive.data() + FRAME_HEADER_SIZE, packed);
      write_frame_header(job.archive.data(), f);
      job.frames.push_back(f);
      return;
    }
    job.archive.clear();
  }
  // Most blocks are one frame, which needs no copy.
  job.raw.swap(block);
  encode_job(job);
  job.raw.swap(block);
  job.frames.push_back(job.f);
  append();
}

static bool decode_mixed(Job &job, string &err);
static bool decode_job(Job &job, string &err) {
  FrameHead &f = job.f;
  Bytes decoded;
  if (crc32c(job.packed.data(), job.packed.size()) != f.packed_crc) {
    err = "block payload CRC mismatch"; return false;
  }
  if (f.method == MIXED) return decode_mixed(job, err);
  if (f.method == 0) {
    decoded.swap(job.packed);
  } else {
    decoded.swap(job.raw);  // reuse its memory
    if (f.method == WORDS && !job.word_decoder) job.word_decoder.emplace();
    if (f.method == RUNS && !job.run_workspace) job.run_workspace.emplace();
    if (f.method == 1) {
      if (!pred_decode(job.packed, f.raw_len, decoded)) {
        err = "corrupt PRED stream"; return false;
      }
    } else if (f.method == 2) {
      int bits = 14 + (f.param & 15), R = (f.param >> 4) & 3;
      if (!mix_decode(job.packed, f.raw_len, bits, 13 - R, decoded)) {
        err = "corrupt MIX stream"; return false;
      }
    } else if (f.method == 4) {
      if (!packet::decode(job.packed, f.raw_len, decoded)) {
        err = "corrupt LZ stream"; return false;
      }
    } else if (f.method == 5) {
      bool ok;
      if (f.param == 2) ok = joint::decode<true, true>(job.packed, f.raw_len, decoded);
      else if (f.param == 1) ok = joint::decode<true>(job.packed, f.raw_len, decoded);
      else ok = joint::decode(job.packed, f.raw_len, decoded);
      if (!ok) {
        err = "corrupt PMX stream"; return false;
      }
    } else if (f.method == RUNS) {
      if (!runs::decode(job.packed, f.xform == 15 ? f.xf.a0 : f.raw_len, decoded, *job.run_workspace)) {
        err = "corrupt run stream"; return false;
      }
    } else if (f.method == WORDS) {
      if (!words::decode(job.packed, f.xform ? f.xf.a0 : f.raw_len, decoded, *job.word_decoder)) {
        err = "corrupt word stream"; return false;
      }
    } else {  // method 3 NIBBLE
      MConfig cfg = profile_cfg(f.param);
      if (!nm_decode(job.packed, f.raw_len, cfg, decoded)) {
        err = "corrupt NIBBLE stream"; return false;
      }
    }
    if (f.xform == 15) {
      if (!utf16::decode(decoded, f.xf.a1, f.raw_len, job.filtered)) { err = "corrupt text"; return false; }
      decoded.swap(job.filtered);
    } else if (of_addresses(f.xf)) {
      move_addresses(decoded, f.xf, false);
    } else if (f.xform != 0) {
      transform_inverse(decoded, job.filtered, f.xf);
      decoded.swap(job.filtered);
    }
  }
  if ((f.method ? crc32c(decoded.data(), decoded.size()) : f.packed_crc) != f.crc) {
    err = "block CRC mismatch"; return false;
  }
  job.raw.swap(decoded);
  return true;
}

static bool decode_mixed(Job &job, string &err) {
  const FrameHead f = job.f;
  const size_t n = f.raw_len, part = MAX_PART >> f.xform, map_bytes = (parts(n, part) + 7) / 8;
  Bytes packed, out;
  packed.swap(job.packed);
  out.swap(job.mixed);
  out.resize(n);
  err = "corrupt mixed frame";
  if (packed.size() < map_bytes) return false;
  const size_t end = packed.size() - map_bytes;
  const u8 *map = packed.data() + end;
  size_t at = 0;
  for (const bool kind : {true, false}) {
    size_t length = 0;
    for (size_t p = 0; p < n; p += part) if (is_text(map, p / part) == kind) length += min(part, n - p);
    if (end - at < FRAME_HEADER_SIZE || !length || !parse_frame_header(packed.data() + at, (u32)length, job.f)) return false;
    at += FRAME_HEADER_SIZE;
    if (job.f.raw_len != length || job.f.packed_len > end - at ||
        (job.f.method != 0 && job.f.method != RUNS && job.f.method != WORDS)) return false;
    job.packed.assign(packed.begin() + at, packed.begin() + at + job.f.packed_len);
    at += job.f.packed_len;
    if (!decode_job(job, err)) return false;
    const u8 *from = job.raw.data();
    for (size_t p = 0; p < n; p += part) {
      if (is_text(map, p / part) != kind) continue;
      memcpy(out.data() + p, from, min(part, n - p));
      from += min(part, n - p);
    }
  }
  job.f = f;
  if (at != end) return false;
  if (crc32c(out.data(), n) != f.crc) { err = "block CRC mismatch"; return false; }
  err.clear();
  job.mixed.swap(job.raw);
  job.raw.swap(out);
  return true;
}

struct Pool;
static void pool_stop(Pool &);

struct Pool {
  enum Mode { MODE_ENC = 1, MODE_DEC = 2 };
  const int nthreads;
  const Mode mode;
  vector<Job> *const slots;
  int idle = 0;
  pthread_mutex_t mu;
  pthread_cond_t cv_work, cv_done;
  vector<int> ready;
  bool stop = false;
  vector<pthread_t> tids;
  Pool(int nthreads, Mode mode, vector<Job> &slots) : nthreads(nthreads), mode(mode), slots(&slots) {
    // Do not allocate while holding the pool mutex.
    ready.reserve(nthreads);
    tids.reserve(nthreads);
    pthread_mutex_init(&mu, nullptr);
    pthread_cond_init(&cv_work, nullptr);
    pthread_cond_init(&cv_done, nullptr);
  }
  ~Pool() {
    pool_stop(*this);
    pthread_mutex_destroy(&mu);
    pthread_cond_destroy(&cv_work);
    pthread_cond_destroy(&cv_done);
  }
};

static void *worker_main(void *arg) {
  Pool *p = (Pool *)arg;
  for (;;) {
    pthread_mutex_lock(&p->mu);
    ++p->idle;
    while (p->ready.empty() && !p->stop)
      pthread_cond_wait(&p->cv_work, &p->mu);
    --p->idle;
    if (p->ready.empty()) {  // stop set and no queued work
      pthread_mutex_unlock(&p->mu);
      return nullptr;
    }
    int idx = p->ready.front();
    p->ready.erase(p->ready.begin());
    Job &job = (*p->slots)[idx];
    job.state = JOB_RUNNING;
    pthread_mutex_unlock(&p->mu);
    bool ok = false;
    string err;
    try {
      if (p->mode == Pool::MODE_ENC) {
        if (job.file >= 0) {
          job.block.resize(job.file_bytes);
          if (!read_at(job.file, job.block.data(), job.file_bytes, job.file_at)) err = "input read error";
        }
        ok = err.empty();
        if (ok) encode_block(job);
      } else {
        ok = decode_job(job, err);
        if (ok && job.file >= 0 && !write_at(job.file, job.raw.data(), job.raw.size(), job.file_at)) {
          ok = false; err = "output write error";
        }
      }
    } catch (const std::bad_alloc &) {
      ok = false; err = "out of memory";
    } catch (const std::length_error &) {
      ok = false; err = "allocation limit exceeded";
    } catch (const std::exception &e) {
      ok = false; err = e.what();
    } catch (...) {
      ok = false; err = "worker failure";
    }
    pthread_mutex_lock(&p->mu);
    job.ok = ok;
    job.err = err;
    job.state = JOB_DONE;
    pthread_cond_broadcast(&p->cv_done);
    pthread_mutex_unlock(&p->mu);
  }
}

static void pool_stop(Pool &p) {
  if (p.tids.empty()) return;
  pthread_mutex_lock(&p.mu);
  p.stop = true;
  p.ready.clear();
  pthread_cond_broadcast(&p.cv_work);
  pthread_mutex_unlock(&p.mu);
  for (pthread_t t : p.tids) pthread_join(t, nullptr);
  p.tids.clear();
}
// Starts another thread only when all others are busy, so that short inputs do
// not pay for threads they cannot use.
static bool pool_submit(Pool &p, int idx) {
  pthread_mutex_lock(&p.mu);
  (*p.slots)[idx].state = JOB_QUEUED;
  p.ready.push_back(idx);
  if ((size_t)p.idle < p.ready.size() && p.tids.size() < (size_t)p.nthreads) {
    pthread_t t;
    if (pthread_create(&t, nullptr, worker_main, &p) == 0) p.tids.push_back(t);
  }
  const bool ok = !p.tids.empty();
  pthread_cond_signal(&p.cv_work);
  pthread_mutex_unlock(&p.mu);
  return ok || fail("cannot create worker thread");
}
static void pool_wait_done(Pool &p, int idx) {
  pthread_mutex_lock(&p.mu);
  while ((*p.slots)[idx].state != JOB_DONE)
    pthread_cond_wait(&p.cv_done, &p.mu);
  pthread_mutex_unlock(&p.mu);
}

// A block, one frame of it, its transformed form and the packed one, then what
// the two codecs need. UTF-16 text may grow by half when it becomes UTF-8.
static u64 encode_need(u64 block_bytes) {
  const u64 text = block_bytes / 2 * 3;
  return 3 * block_bytes + text + max(words::scratch_bytes(text), runs::scratch_bytes(text)) +
         words::encode_workspace(text) + runs::encode_workspace;
}
// The short form of an archive that holds one frame without anything unusual.
// Returns false, having written nothing, if this one does.
static bool write_short(const FrameHead &f, const Bytes &frame, Output &out) {
  if (f.param || f.xf.a0 || f.xf.a1 || f.xf.a2) return false;
  u8 b[SHORT_SIZE] = {'P', 'M', 'X', 's', f.method, f.xform};
  put32le(b + 6, f.crc);
  size_t n = 10;
  for (u32 v = f.raw_len; (b[n++] = (v & 127) | (v > 127) << 7) > 127;) v >>= 7;
  return out.write(b, n) && out.write(frame.data() + FRAME_HEADER_SIZE, f.packed_len);
}
static bool read_short(Input &in, Output *out, u64 memory, bool verbose) {
  u8 b[6], digit;
  if (!in.exact(b, sizeof(b))) return false;
  FrameHead f;
  f.method = b[0]; f.xform = f.xf.id = b[1]; f.crc = get32le(b + 2);
  for (unsigned k = 0; ; k += 7) {
    if (k > 28 || !in.exact(&digit, 1) || (k == 28 && digit > 15)) return fail("invalid frame raw length");
    f.raw_len |= u32(digit & 127) << k;
    if (digit < 128) break;
  }
  if (f.raw_len > MAX_BLOCK) return fail("invalid frame raw length");
  if (memory < frame_need(f.method, f.raw_len, f.raw_len, f.xform, 0)) return fail("memory budget exceeded for frame");
  Job job;
  bool eof = false;
  if (!in.block(job.packed, f.raw_len + 1, eof)) return false;
  f.packed_len = u32(job.packed.size());
  f.packed_crc = crc32c(job.packed.data(), job.packed.size());
  // The usual form of the header gets the usual checks.
  u8 head[FRAME_HEADER_SIZE];
  write_frame_header(head, f);
  string err;
  if (!parse_frame_header(head, MAX_BLOCK, job.f)) return false;
  if (!decode_job(job, err)) return fail(err);
  if (out && !out->write(job.raw.data(), job.raw.size())) return false;
  if (verbose) fprintf(stderr, "pmx: decoded 1 frames, %u bytes\n", f.raw_len);
  return true;
}
static bool compress_stream(Input &in, Output &out, u32 block_bytes,
                            u64 memory, int threads, bool verbose) {
  const u64 need = encode_need(block_bytes);
  if (need > memory) return fail("memory budget too small for PMX");
  u8 hdr[HEADER_SIZE];
  memcpy(hdr, "PMX1", 4); put32le(hdr + 4, block_bytes); put32le(hdr + 8, 0);
  u64 raw_total = 0, frames = 0;
  u32 global_crc = 0;
  bool eof = false;
  int W = threads;
  vector<Job> slots((size_t)W);
  Pool pool(threads, Pool::MODE_ENC, slots);
  u64 next_seq = 0, consume_seq = 0;
  bool failed = false, short_form = false;
  string failmsg;
  // The workers read the blocks of a regular file themselves.
  struct stat st;
  const bool direct = !in.is_stdin && fstat(fileno(in.f), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
  u64 read = 0;
  while (true) {
    while (!eof && next_seq - consume_seq < (u64)W) {
      int idx = (int)(next_seq % (u64)W);
      Job &job = slots[(size_t)idx];
      job.err.clear();
      job.ok = false;
      bool block_eof = false;
      if (direct) {
        job.file = fileno(in.f);
        job.file_at = read;
        job.file_bytes = min<u64>(block_bytes, u64(st.st_size) - read);
        read += job.file_bytes;
        block_eof = read == u64(st.st_size);
      } else if (!in.block(job.block, block_bytes, block_eof)) {
        failed = true; failmsg = g_err; break;
      } else if (job.block.empty()) { eof = true; break; }
      if (in.f && !direct && !block_eof) {
        // The last block may end where the input does.
        const int next = getc(in.f);
        if (next == EOF) block_eof = true;
        else ungetc(next, in.f);
      }
      if (!pool_submit(pool, idx)) { failed = true; failmsg = g_err; break; }
      next_seq++;
      if (block_eof) { eof = true; break; }
    }
    if (failed) break;
    if (consume_seq < next_seq) {
      int idx = (int)(consume_seq % (u64)W);
      pool_wait_done(pool, idx);
      Job &job = slots[(size_t)idx];
      if (!job.ok) {
        failed = true; failmsg = job.err.empty() ? "encode failed" : job.err; break;
      }
      const bool only = eof && next_seq == 1 && job.frames.size() == 1 && write_short(job.frames[0], job.archive, out);
      if (!only && ((!consume_seq && !out.write(hdr, sizeof(hdr))) || !out.write(job.archive.data(), job.archive.size()))) {
        failed = true; failmsg = g_err; break;
      }
      for (const FrameHead &f : job.frames) {
        if (raw_total > ~0ull - f.raw_len) {
          failed = true; failmsg = "raw size overflow"; break;
        }
        raw_total += f.raw_len;
        global_crc = append_crc(global_crc, f.crc, f.raw_len);
        frames++;
        if (verbose)
          fprintf(stderr, "pmx: frame %llu raw=%u packed=%u method=%u xform=%u\n",
                  (unsigned long long)frames, f.raw_len, f.packed_len, f.method, f.xform);
      }
      short_form = only;
      if (failed) break;
      consume_seq++;
    } else {
      break;
    }
  }
  pool_stop(pool);
  if (failed) return fail(failmsg);
  if (!short_form) {
    if (!frames && !out.write(hdr, sizeof(hdr))) return false;
    u8 zero[FRAME_HEADER_SIZE] = {0};
    if (!out.write(zero, sizeof(zero))) return false;
    u8 footer[FOOTER_SIZE];
    put64le(footer, raw_total); put64le(footer + 8, frames);
    put32le(footer + 16, global_crc);
    if (!out.write(footer, sizeof(footer))) return false;
  }
  if (verbose)
    fprintf(stderr, "pmx: encoded %llu frames, %llu bytes\n",
            (unsigned long long)frames, (unsigned long long)raw_total);
  return true;
}

static bool decompress_stream(Input &in, Output *out, bool emit, u64 memory,
                              int threads, bool verbose) {
  u8 hdr[HEADER_SIZE];
  if (!in.exact(hdr, 4)) return false;
  if (!memcmp(hdr, "PMXs", 4)) return read_short(in, emit ? out : nullptr, memory, verbose);
  if (!in.exact(hdr + 4, sizeof(hdr) - 4)) return false;
  if (memcmp(hdr, "PMX1", 4) != 0) return fail("bad magic (expected PMX1)");
  u32 block_bytes = get32le(hdr + 4), flags = get32le(hdr + 8);
  if (flags != 0) return fail("unsupported flags");
  if (block_bytes < MIN_BLOCK || block_bytes > MAX_BLOCK ||
      (block_bytes & (block_bytes - 1)) != 0)
    return fail("invalid block size");
  u64 raw_total = 0, frames = 0;
  u32 global_crc = 0;
  int W = threads;
  vector<Job> slots((size_t)W);
  Pool pool(threads, Pool::MODE_DEC, slots);
  // The workers write to a regular file themselves, each at its place.
  const bool direct = emit && out && !out->is_stdout;
  u64 placed = 0;
  u64 next_seq = 0, consume_seq = 0;
  bool failed = false, saw_terminator = false;
  string failmsg;
  while (true) {
    while (!saw_terminator && next_seq - consume_seq < (u64)W) {
      u8 fb[FRAME_HEADER_SIZE];
      if (!in.exact(fb, sizeof(fb))) {
        failed = true; failmsg = g_err; break;
      }
      bool all_zero = true;
      for (size_t i = 0; i < sizeof(fb); i++) if (fb[i]) { all_zero = false; break; }
      if (all_zero) { saw_terminator = true; break; }
      FrameHead f;
      if (!parse_frame_header(fb, block_bytes, f)) {
        failed = true; failmsg = g_err; break;
      }
      u64 need = frame_need(f.method, f.raw_len, f.packed_len, f.xform, f.param);
      if (memory < need) {
        char buf[160];
        snprintf(buf, sizeof(buf), "memory budget exceeded for frame (need %llu bytes)",
                 (unsigned long long)need);
        failed = true; failmsg = buf; break;
      }
      int idx = (int)(next_seq % (u64)W);
      Job &job = slots[(size_t)idx];
      job.f = f;
      job.err.clear();
      job.ok = false;
      // Buffers stay for the next frame as long as the budget holds all that any
      // frame so far has needed.
      const unsigned kind = f.method == RUNS ? 1 : f.method == WORDS ? 2 : 0;
      u64 kept = 0;
      job.needs[kind] = max(job.needs[kind], need);
      for (u64 k : job.needs) kept += k;
      if (!kind || kept > memory) {
        job.release();
        job.needs[kind] = need;
      }
      job.packed.resize(f.packed_len);
      if (!in.exact(job.packed.data(), f.packed_len)) {
        failed = true; failmsg = g_err; break;
      }
      if (direct) { job.file = fileno(out->f); job.file_at = placed; }
      placed += f.raw_len;
      if (!pool_submit(pool, idx)) { failed = true; failmsg = g_err; break; }
      next_seq++;
    }
    if (failed) break;
    if (consume_seq < next_seq) {
      int idx = (int)(consume_seq % (u64)W);
      pool_wait_done(pool, idx);
      Job &job = slots[(size_t)idx];
      if (!job.ok) {
        failed = true; failmsg = job.err.empty() ? "decode failed" : job.err; break;
      }
      FrameHead &f = job.f;
      const Bytes &decoded = job.raw;
      if (decoded.size() != f.raw_len) {
        failed = true; failmsg = "block CRC mismatch"; break;
      }
      if (raw_total > ~0ull - decoded.size()) {
        failed = true; failmsg = "raw size overflow"; break;
      }
      raw_total += decoded.size();
      if (frames == ~0ull) { failed = true; failmsg = "frame count overflow"; break; }
      frames++;
      global_crc = append_crc(global_crc, f.crc, f.raw_len);
      if (direct) out->bytes += decoded.size();
      else if (emit && out) {
        if (!out->write(decoded.data(), decoded.size())) {
          failed = true; failmsg = g_err; break;
        }
      }
      consume_seq++;
    } else {
      break;
    }
  }
  pool_stop(pool);
  if (failed) return fail(failmsg);
  if (!saw_terminator) return fail("unexpected end of input");
  u8 footer[FOOTER_SIZE];
  if (!in.exact(footer, sizeof(footer))) return false;
  u64 footer_raw = get64le(footer), footer_frames = get64le(footer + 8);
  u32 footer_crc = get32le(footer + 16);
  if (footer_raw != raw_total) return fail("raw size mismatch");
  if (footer_frames != frames) return fail("frame count mismatch");
  if (footer_crc != global_crc) return fail("archive CRC mismatch");
  if (!in.f) return !in.left || fail("trailing bytes after archive");
  u8 extra;
  size_t r = fread(&extra, 1, 1, in.f);
  if (r == 1) return fail("trailing bytes after archive");
  if (ferror(in.f)) return fail("input read error");
  if (verbose)
    fprintf(stderr, "pmx: decoded %llu frames, %llu bytes\n",
            (unsigned long long)frames, (unsigned long long)raw_total);
  return true;
}

size_t pmx_compress_bound(size_t size) {
  const size_t blocks = size / pmx::DEFAULT_BLOCK + (size % pmx::DEFAULT_BLOCK != 0);
  const size_t overhead = HEADER_SIZE + FOOTER_SIZE + (blocks + 1) * FRAME_HEADER_SIZE;
  return size > SIZE_MAX - overhead ? 0 : size + overhead;
}

static int64_t run_buffer(bool encode, const void *src, size_t size,
                          void *dst, size_t capacity, unsigned threads) {
  if ((!src && size) || (!dst && capacity) || !threads || threads > 256) return -1;
  try {
    static const bool initialized = (crc_init(), true);
    (void)initialized;
    Input in;
    in.is_stdin = true;
    in.data = static_cast<const u8 *>(src);
    in.left = size;
    Output out;
    out.is_stdout = true;
    out.data = static_cast<u8 *>(dst);
    out.capacity = capacity;
    bool ok = encode
        ? compress_stream(in, out, pmx::DEFAULT_BLOCK, DEFAULT_MEMORY, threads, false)
        : decompress_stream(in, &out, true, DEFAULT_MEMORY, threads, false);
    return ok && out.bytes <= INT64_MAX ? static_cast<int64_t>(out.bytes) : -1;
  } catch (...) {
    return -1;
  }
}

int64_t pmx_compress(const void *src, size_t size, void *dst, size_t capacity, unsigned threads) {
  return run_buffer(true, src, size, dst, capacity, threads);
}

int64_t pmx_decompress(const void *src, size_t size, void *dst, size_t capacity, unsigned threads) {
  return run_buffer(false, src, size, dst, capacity, threads);
}

#ifndef PMX_NO_MAIN
// ---------------- CLI ----------------
static bool parse_size(const string &s, u64 &value) {
  if (s.empty()) return false;
  size_t i = 0;
  u64 v = 0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
    if (v > (~0ull - 9) / 10) return false;
    v = v * 10 + (u64)(s[i] - '0'); i++;
  }
  if (i == 0) return false;
  u64 mul = 1;
  if (i < s.size()) {
    char c = s[i++];
    if (c == 'k' || c == 'K') mul = 1ull << 10;
    else if (c == 'm' || c == 'M') mul = 1ull << 20;
    else if (c == 'g' || c == 'G') mul = 1ull << 30;
    else return false;
  }
  if (i != s.size() || v > (~0ull) / mul) return false;
  value = v * mul;
  return true;
}
// One thread for each core we may use, but no more than a quarter of the memory
// allows. A second thread on the same core only fights for its cache.
static int default_threads(u64 need) {
  long cores = sysconf(_SC_NPROCESSORS_ONLN);
#if defined(__linux__)
  cpu_set_t allowed;
  if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) cores = CPU_COUNT(&allowed);
  if (FILE *f = fopen("/sys/devices/system/cpu/smt/active", "r")) {
    if (fgetc(f) == '1') cores = (cores + 1) / 2;
    fclose(f);
  }
#endif
  const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
  if (pages > 0 && page > 0) cores = min<long>(cores, u64(pages) * page / 4 / need);
  return max(1l, min(cores, 256l));
}
static void usage(FILE *f) {
  fprintf(f,
    "usage: pmx c [options] IN OUT   compress\n"
    "       pmx d [options] IN OUT   decompress\n"
    "       pmx t [options] IN       test archive (decode and verify)\n"
    "IN/OUT may be '-' for stdin/stdout.\n"
    "Options:\n"
    "  --block SIZE             block size, power of two 4K..64M (default 8M)\n"
    "  --memory SIZE            per-worker workspace budget (binary K/M/G suffix; default 1G)\n"
    "  -t, --threads N          worker threads (1..256; default: one per core\n"
    "                           as far as memory allows)\n"
    "  -f                       overwrite existing output file\n"
    "  -v                       verbose frame diagnostics on stderr\n"
    "  -h, --help               show this help\n");
}
int main(int argc, char **argv) {
  crc_init();
  if (argc < 2) { usage(stderr); return 2; }
  string mode_str = argv[1];
  if (mode_str == "-h" || mode_str == "--help") { usage(stdout); return 0; }
  if (mode_str != "c" && mode_str != "d" && mode_str != "t") {
    fprintf(stderr, "pmx: unknown mode '%s'\n", mode_str.c_str()); usage(stderr); return 2;
  }
  char mode = mode_str[0];
  vector<string> pos;
  bool force = false, verbose = false, end_opts = false;
  u64 block_bytes = pmx::DEFAULT_BLOCK, memory = DEFAULT_MEMORY;
  int threads = 0;
  bool saw_block = false;
  for (int i = 2; i < argc; i++) {
    string a = argv[i];
    if (!end_opts && a == "--") { end_opts = true; continue; }
    if (!end_opts && a.size() > 1 && a[0] == '-') {
      if (a == "-f") force = true;
      else if (a == "-v") verbose = true;
      else if (a == "-h" || a == "--help") { usage(stdout); return 0; }
      else if (a == "-t" || a.rfind("--block", 0) == 0 ||
               a.rfind("--memory", 0) == 0 || a.rfind("--threads", 0) == 0) {
        string opt = a, val;
        size_t eq = a.find('=');
        if (eq != string::npos) { opt = a.substr(0, eq); val = a.substr(eq + 1); }
        else {
          if (i + 1 >= argc) { fprintf(stderr, "pmx: missing value for %s\n", opt.c_str()); return 2; }
          val = argv[++i];
        }
        if (opt == "--block") {
          if (!parse_size(val, block_bytes)) {
            fprintf(stderr, "pmx: invalid block size '%s'\n", val.c_str()); return 2;
          }
          saw_block = true;
        } else if (opt == "--memory") {
          if (!parse_size(val, memory) || memory == 0) {
            fprintf(stderr, "pmx: invalid memory budget '%s'\n", val.c_str()); return 2;
          }
        } else if (opt == "-t" || opt == "--threads") {
          if (val.empty() || val[0] < '0' || val[0] > '9') {
            fprintf(stderr, "pmx: invalid thread count '%s'\n", val.c_str()); return 2;
          }
          errno = 0;
          char *end = nullptr;
          unsigned long v = strtoul(val.c_str(), &end, 10);
          if (errno != 0 || !end || *end != '\0' || v < 1 || v > 256) {
            fprintf(stderr, "pmx: invalid thread count '%s'\n", val.c_str()); return 2;
          }
          threads = (int)v;
        } else {
          fprintf(stderr, "pmx: unknown option '%s'\n", a.c_str()); return 2;
        }
      } else {
        fprintf(stderr, "pmx: unknown option '%s'\n", a.c_str()); return 2;
      }
    } else {
      pos.push_back(a);
    }
  }
  if (mode == 'c') {
    if (saw_block && (block_bytes < MIN_BLOCK || block_bytes > MAX_BLOCK ||
                      (block_bytes & (block_bytes - 1)) != 0)) {
      fprintf(stderr, "pmx: block size must be a power of two in 4K..64M\n"); return 2;
    }
  } else {
    if (saw_block) {
      fprintf(stderr, "pmx: --block is only valid for compression\n"); return 2;
    }
  }
  if (!threads) threads = default_threads(encode_need(block_bytes));
  size_t need_pos = mode == 't' ? 1 : 2;
  if (pos.size() != need_pos) { usage(stderr); return 2; }
  if (need_pos == 2 && pos[0] == pos[1] && pos[0] != "-") {
    fprintf(stderr, "pmx: input and output paths must differ\n"); return 2;
  }
  try {
    Input in;
    if (!in.open(pos[0])) { fprintf(stderr, "pmx: %s\n", g_err.c_str()); return 1; }
    if (mode == 'c') {
      Output out;
      if (!out.open(pos[1], force)) {
        in.close(); fprintf(stderr, "pmx: %s\n", g_err.c_str()); return 1;
      }
      if (!compress_stream(in, out, (u32)block_bytes, memory, threads, verbose)) {
        out.abort(); in.close();
        fprintf(stderr, "pmx: %s\n", g_err.c_str()); return 1;
      }
      if (!out.commit()) {
        in.close(); fprintf(stderr, "pmx: %s\n", g_err.c_str()); return 1;
      }
      if (verbose) fprintf(stderr, "pmx: wrote %llu bytes\n", (unsigned long long)out.bytes);
      in.close();
      return 0;
    } else if (mode == 'd') {
      Output out;
      if (!out.open(pos[1], force)) {
        in.close(); fprintf(stderr, "pmx: %s\n", g_err.c_str()); return 1;
      }
      if (!decompress_stream(in, &out, true, memory, threads, verbose)) {
        out.abort(); in.close();
        fprintf(stderr, "pmx: %s\n", g_err.c_str()); return 1;
      }
      if (!out.commit()) {
        in.close(); fprintf(stderr, "pmx: %s\n", g_err.c_str()); return 1;
      }
      in.close();
      return 0;
    } else {
      if (!decompress_stream(in, nullptr, false, memory, threads, verbose)) {
        in.close(); fprintf(stderr, "pmx: %s\n", g_err.c_str()); return 1;
      }
      in.close();
      return 0;
    }
  } catch (const std::bad_alloc &) {
    fprintf(stderr, "pmx: out of memory\n"); return 1;
  } catch (const std::length_error &) {
    fprintf(stderr, "pmx: allocation limit exceeded\n"); return 1;
  }
}

#endif
