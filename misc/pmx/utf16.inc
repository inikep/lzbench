// Text in UTF-16 travels as UTF-8, which is what the word codec knows. Halves of
// pairs that stand alone are coded like other characters, so that any data of
// even size can make the trip.
namespace utf16 {
static inline u32 unit(const u8 *p, bool big) { return big ? p[0] << 8 | p[1] : p[1] << 8 | p[0]; }
// Whether nearly all 16-bit units in a few places are characters of some living
// script, with some ASCII between them.
static bool likely(const u8 *s, size_t n, bool &big) {
  constexpr size_t windows = 32, width = 128;
  if (n % 2 || n < 2 * windows * width) return false;
  // Plain text has no zeros, and little else has one in every few units.
  unsigned ascii[2] = {}, others[2] = {};
  for (size_t w = 0; w < windows; ++w) {
    const u8 *p = s + ((n - width) * w / (windows - 1) & ~size_t(1));
    for (size_t i = 0; i < width; i += 2) for (unsigned b = 0; b < 2; ++b) {
      const u32 c = unit(p + i, b);
      const bool plain = (c >= 32 && c < 127) || c == '\n' || c == '\r' || c == '\t';
      ascii[b] += plain;
      others[b] += !plain && !(c >= 0xa0 && c < 0x2070) && !(c >= 0x3000 && c < 0xe000) && c < 0xf900;
    }
  }
  big = ascii[1] > ascii[0];
  constexpr unsigned units = windows * width / 2;
  return ascii[big] >= units / 64 && others[big] <= units / 64;
}
static void encode(const u8 *s, size_t n, bool big, Bytes &out) {
  out.resize(n / 2 * 3 + 16);
  u8 *q = out.data();
  size_t i = 0;
  while (i < n) {
#if defined(__SSE2__)
    // Eight ASCII characters at a time.
    const __m128i high = _mm_set1_epi16(big ? (short)0x80ff : (short)0xff80);
    while (i + 16 <= n) {
      const __m128i x = _mm_loadu_si128((const __m128i *)(s + i));
      if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(x, high), _mm_setzero_si128())) != 0xffff) break;
      _mm_storel_epi64((__m128i *)q, _mm_packus_epi16(big ? _mm_srli_epi16(x, 8) : x, _mm_setzero_si128()));
      q += 8;
      i += 16;
    }
    if (i >= n) break;
#endif
    u32 c = unit(s + i, big);
    i += 2;
    if (c < 0x80) { *q++ = c; continue; }
    if (c < 0x800) { *q++ = 0xc0 | c >> 6; *q++ = 0x80 | (c & 63); continue; }
    if (c >> 10 == 0x36 && i < n) {
      const u32 d = unit(s + i, big);
      if (d >> 10 == 0x37) {
        i += 2;
        c = 0x10000 + ((c & 1023) << 10 | (d & 1023));
        *q++ = 0xf0 | c >> 18; *q++ = 0x80 | (c >> 12 & 63); *q++ = 0x80 | (c >> 6 & 63); *q++ = 0x80 | (c & 63);
        continue;
      }
    }
    *q++ = 0xe0 | c >> 12; *q++ = 0x80 | (c >> 6 & 63); *q++ = 0x80 | (c & 63);
  }
  out.resize(q - out.data());
}
// Fails unless the text makes exactly n bytes.
static bool decode(const Bytes &in, bool big, size_t n, Bytes &out) {
  out.resize(n);
  const u8 *p = in.data(), *const end = p + in.size();
  u8 *q = out.data(), *const stop = q + n;
  auto put = [&](u32 c) { q[big] = c; q[!big] = c >> 8; q += 2; };
  while (p < end) {
#if defined(__SSE2__)
    while (end - p >= 16 && stop - q >= 32) {
      const __m128i x = _mm_loadu_si128((const __m128i *)p), zero = _mm_setzero_si128();
      if (_mm_movemask_epi8(x)) break;
      _mm_storeu_si128((__m128i *)q, big ? _mm_unpacklo_epi8(zero, x) : _mm_unpacklo_epi8(x, zero));
      _mm_storeu_si128((__m128i *)(q + 16), big ? _mm_unpackhi_epi8(zero, x) : _mm_unpackhi_epi8(x, zero));
      p += 16;
      q += 32;
    }
    if (p == end) break;
#endif
    const u32 c = *p;
    const unsigned size = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
    if (size_t(end - p) < size || stop - q < (size == 4 ? 4 : 2)) return false;
    if (size == 1) put(c);
    else if (size == 2) put((c & 31) << 6 | (p[1] & 63));
    else if (size == 3) put((c & 15) << 12 | (p[1] & 63) << 6 | (p[2] & 63));
    else {
      const u32 v = ((c & 7) << 18 | (p[1] & 63) << 12 | (p[2] & 63) << 6 | (p[3] & 63)) - 0x10000;
      put(0xd800 | (v >> 10 & 1023));
      put(0xdc00 | (v & 1023));
    }
    p += size;
  }
  return q == stop;
}
} // namespace utf16
