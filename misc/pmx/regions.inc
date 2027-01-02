// Filters for regions of binary data.
//
// Programs and archives hold tables amid other data: relocations, symbols,
// addresses, samples. The bytes of such records match badly one after another,
// but well when all first bytes come first, then all second bytes and so on,
// often after subtracting the record before. Each region of a frame has its own
// filter. A sample of the region shows at what distance bytes tend to repeat, and
// a rough model of the match codec then tells which filter pays, if any.
namespace regions {
constexpr size_t REGION = 1 << 14, LEAST = 1 << 13;
// Filters are first chosen for several regions at a time.
constexpr size_t UNIT = 4 * REGION;
constexpr unsigned MAX_WIDTH = 32, WIDTH_BITS = 6;
// Records of some bytes, from which the one before is subtracted as numbers of
// one, two or four bytes, or not at all. Zeros come before the first. A width of
// zero leaves all as it is. With 32 added to the width, the same is done to the
// differences again: samples of smooth curves mostly go on the way they went.
//
// A width of one means an image instead, whose bytes follow those of the row above:
// either only these are subtracted, or a prediction from those above, to the left
// and both, a pixel of one, three or four bytes away. The frame tells how long its
// rows are.
struct Filter {
  static constexpr u8 TWICE = MAX_WIDTH;
  unsigned width, number;
  bool twice;
  explicit Filter(u8 code) : width(code & ((1u << WIDTH_BITS) - 1)), number((1u << (code >> WIDTH_BITS)) / 2), twice(width > MAX_WIDTH) {
    if (twice) width -= TWICE;
  }
  bool rows() const { return width == 1 && !twice; }
  unsigned pixel() const { return number == 1 ? 3 : number == 2 ? 4 : number == 4; }  // zero for the row above alone
  bool valid() const { return !width ? !number : rows() || (width > 1 && (!twice || number) && width <= MAX_WIDTH && (!number || width % number == 0)); }
};
constexpr size_t MIN_ROW = 64, MAX_ROW = 1 << 14, REACH = MAX_ROW + 4;  // bytes before a region that it depends on
static inline size_t count(size_t n) { return (n + REGION - 1) / REGION; }
static inline size_t units(size_t n) { return (n + UNIT - 1) / UNIT; }

template<unsigned number> static inline u32 load(const u8 *p) {
  return number == 4 ? get32le(p) : number == 2 ? p[0] | p[1] << 8 : p[0];
}
// Small differences of either sign become small numbers, so that their high bytes
// are all zero.
template<unsigned number> static inline u32 fold(u32 x) {
  return number == 4 ? x << 1 ^ (0 - (x >> 31)) : number == 2 ? u16(x << 1 ^ (0 - (x >> 15 & 1))) : x;
}
template<unsigned number> static inline u32 unfold(u32 x) { return number > 1 ? x >> 1 ^ (0 - (x & 1)) : x; }
// Splits whole records into columns. The bytes that remain stay as they are.
template<unsigned number, bool twice = false> static inline __attribute__((always_inline)) void split(const u8 *s, size_t n, unsigned width, u8 *out) {
  const size_t rows = n / width;
  for (size_t r = 0; r < rows; ++r) {
    const u8 *p = s + r * width;
    if (number) for (unsigned c = 0; c < width; c += number) {
      const u32 last = r ? load<number>(p + c - width) : 0, before = twice && r > 1 ? load<number>(p + c - 2 * width) : 0;
      const u32 now = fold<number>(load<number>(p + c) - last - (twice ? last - before : 0));
      for (unsigned k = 0; k < number; ++k) out[(c + k) * rows + r] = now >> 8 * k;
    } else for (unsigned c = 0; c < width; ++c) out[c * rows + r] = p[c];
  }
  memcpy(out + rows * width, s + rows * width, n - rows * width);
}
static inline __attribute__((always_inline)) void split(const u8 *s, size_t n, Filter f, u8 *out) {
  if (f.twice) return f.number == 1 ? split<1, true>(s, n, f.width, out) : f.number == 2 ? split<2, true>(s, n, f.width, out) : split<4, true>(s, n, f.width, out);
  switch (f.number) {
    case 0: return split<0>(s, n, f.width, out);
    case 1: return split<1>(s, n, f.width, out);
    case 2: return split<2>(s, n, f.width, out);
    default: return split<4>(s, n, f.width, out);
  }
}
#if defined(__SSE2__)
template<unsigned number> static inline __m128i add(__m128i a, __m128i b) {
  return number == 4 ? _mm_add_epi32(a, b) : number == 2 ? _mm_add_epi16(a, b) : _mm_add_epi8(a, b);
}
template<unsigned number> static inline __m128i unfold(__m128i x) {
  const __m128i one = number == 4 ? _mm_set1_epi32(1) : _mm_set1_epi16(1), sign = _mm_and_si128(x, one);
  if (number == 4) return _mm_xor_si128(_mm_srli_epi32(x, 1), _mm_sub_epi32(_mm_setzero_si128(), sign));
  if (number == 2) return _mm_xor_si128(_mm_srli_epi16(x, 1), _mm_sub_epi16(_mm_setzero_si128(), sign));
  return x;
}
// Adds up 'step' neighbouring bytes at a time. The sum so far fills 'sum'.
template<unsigned number, unsigned step> static inline __m128i total(__m128i x, __m128i &sum) {
  if (step == 2) x = add<number>(x, _mm_slli_si128(x, 2));
  x = add<number>(x, _mm_slli_si128(x, 4));
  x = add<number>(add<number>(x, _mm_slli_si128(x, 8)), sum);
  sum = _mm_shuffle_epi32(step == 2 ? _mm_shufflehi_epi16(x, 0xff) : x, 0xff);
  return x;
}
// Undoes the differences, or those of the differences.
template<unsigned number, bool twice, unsigned step> static inline __m128i restore(__m128i x, __m128i *sum) {
  if (!number) return x;
  x = total<number, step>(unfold<number>(x), sum[0]);
  return twice ? total<number, step>(x, sum[1]) : x;
}
// Joins sixteen rows at a time, four columns at a time or both of two. Returns
// the number of rows done.
template<unsigned number, bool twice> static size_t join_blocks(const u8 *s, size_t rows, unsigned width, u8 *out) {
  const size_t whole = rows & ~size_t(15);
  auto load = [](const u8 *p) { return _mm_loadu_si128((const __m128i *)p); };
  if (width == 2) {
    __m128i sum[2] = {_mm_setzero_si128(), _mm_setzero_si128()};
    for (size_t r = 0; r < whole; r += 16) {
      const __m128i a = load(s + r), b = load(s + rows + r);
      _mm_storeu_si128((__m128i *)(out + 2 * r), restore<number, twice, 2>(_mm_unpacklo_epi8(a, b), sum));
      _mm_storeu_si128((__m128i *)(out + 2 * r + 16), restore<number, twice, 2>(_mm_unpackhi_epi8(a, b), sum));
    }
    return whole;
  }
  if (width % 4) return 0;
  for (unsigned c = 0; c < width; c += 4) {
    const u8 *p = s + c * rows;
    u8 *q = out + c;
    __m128i sum[2] = {_mm_setzero_si128(), _mm_setzero_si128()};
    for (size_t r = 0; r < whole; r += 16) {
      const __m128i a = load(p + r), b = load(p + rows + r), d = load(p + 2 * rows + r), e = load(p + 3 * rows + r);
      const __m128i ab[2] = {_mm_unpacklo_epi8(a, b), _mm_unpackhi_epi8(a, b)}, de[2] = {_mm_unpacklo_epi8(d, e), _mm_unpackhi_epi8(d, e)};
      for (unsigned k = 0; k < 4; ++k, q += 4 * width) {
        const __m128i x = restore<number, twice, 4>(k & 1 ? _mm_unpackhi_epi16(ab[k / 2], de[k / 2]) : _mm_unpacklo_epi16(ab[k / 2], de[k / 2]), sum);
        if (width == 4) { _mm_storeu_si128((__m128i *)q, x); continue; }
        const u64 low = _mm_cvtsi128_si64(x), high = _mm_cvtsi128_si64(_mm_unpackhi_epi64(x, x));
        put32le(q, u32(low)); put32le(q + width, low >> 32);
        put32le(q + 2 * width, u32(high)); put32le(q + 3 * width, high >> 32);
      }
    }
  }
  return whole;
}
#endif
template<unsigned number, bool twice = false> static void join(const u8 *s, size_t n, unsigned width, u8 *out) {
  const size_t rows = n / width;
  size_t done = 0;
#if defined(__SSE2__)
  done = join_blocks<number, twice>(s, rows, width, out);
#endif
  for (size_t r = done; r < rows; ++r) {
    u8 *p = out + r * width;
    if (number) for (unsigned c = 0; c < width; c += number) {
      u32 now = 0;
      for (unsigned k = 0; k < number; ++k) now |= u32(s[(c + k) * rows + r]) << 8 * k;
      const u32 last = r ? load<number>(p + c - width) : 0, before = twice && r > 1 ? load<number>(p + c - 2 * width) : 0;
      now = unfold<number>(now) + last + (twice ? last - before : 0);
      for (unsigned k = 0; k < number; ++k) p[c + k] = now >> 8 * k;
    } else for (unsigned c = 0; c < width; ++c) p[c] = s[c * rows + r];
  }
  memcpy(out + rows * width, s + rows * width, n - rows * width);
}
static void join(const u8 *s, size_t n, Filter f, u8 *out) {
  if (f.twice) return f.number == 1 ? join<1, true>(s, n, f.width, out) : f.number == 2 ? join<2, true>(s, n, f.width, out) : join<4, true>(s, n, f.width, out);
  switch (f.number) {
    case 0: return join<0>(s, n, f.width, out);
    case 1: return join<1>(s, n, f.width, out);
    case 2: return join<2>(s, n, f.width, out);
    default: return join<4>(s, n, f.width, out);
  }
}

// Roughly how many bits the match codec needs.
static u32 estimate(const u8 *s, size_t n) {
  u16 last[4096] = {};
  u32 literal[256] = {}, literals = 0, bits = 0;
  size_t i = 1, offset = 1;
  auto keep = [&] { ++literal[s[i++]]; ++literals; };
  while (i + 8 < n) {
    const u32 x = get32le(s + i);
    u16 &slot = last[x * 2654435761u >> 20];
    size_t from = slot;
    slot = i;
    const bool repeat = get32le(s + i - offset) == x;
    if (repeat) from = i - offset;
    else if (!from || get32le(s + from) != x) { keep(); continue; }
    offset = i - from;
    size_t len = 4;
    while (i + len < n && s[from + len] == s[i + len]) ++len;
    bits += repeat ? 10 : 12 + words::log2_floor(offset);
    i += len;
  }
  while (i < n) keep();
  return bits + (cost_bits(literal, literals, 256) >> 16);
}
// What the bytes around one let expect.
static inline u8 predict(u8 left, u8 above, u8 corner) { return left + above - min(max(left, above), max(min(left, above), corner)); }
// Filters a part of an image. The row before it must be there, except for the bytes
// to skip, which have none.
template<unsigned pixel> static inline __attribute__((always_inline)) void split_rows(const u8 *s, size_t n, size_t skip, size_t row, u8 *out) {
  const u8 *const above = s - row;
  for (size_t i = skip; i < n; ++i) out[i] = pixel ? zz8(s[i] - predict(s[i - pixel], above[i], above[i - pixel])) : s[i] - above[i];
}
static inline __attribute__((always_inline)) void split_rows(const u8 *s, size_t n, size_t skip, size_t row, unsigned pixel, u8 *out) {
  skip = min(skip, n);
  memcpy(out, s, skip);
  pixel == 0 ? split_rows<0>(s, n, skip, row, out) : pixel == 3 ? split_rows<3>(s, n, skip, row, out)
  : pixel == 4 ? split_rows<4>(s, n, skip, row, out) : split_rows<1>(s, n, skip, row, out);
}
template<unsigned pixel> static inline __attribute__((always_inline)) void join_rows(const u8 *s, size_t n, size_t skip, size_t row, u8 *out) {
  size_t i = skip;
  const u8 *const above = out - row;
#if defined(__SSE2__)
  if (!pixel) for (; i + 16 <= n; i += 16)
    _mm_storeu_si128((__m128i *)(out + i), _mm_add_epi8(_mm_loadu_si128((const __m128i *)(s + i)), _mm_loadu_si128((const __m128i *)(above + i))));
  // A pixel at a time, whose bytes do not depend on each other.
  else if (i + 8 <= n) {
    const __m128i zero = _mm_setzero_si128(), one = _mm_set1_epi8(1);
    auto load = [&](const u8 *p) __attribute__((always_inline)) { return _mm_cvtsi32_si128(get32le(p)); };
    __m128i left = load(out + i - pixel), corner = load(above + i - pixel);
    for (; i + 8 <= n; i += pixel) {
      const __m128i up = load(above + i), z = load(s + i);
      const __m128i rest = _mm_xor_si128(_mm_and_si128(_mm_srli_epi16(z, 1), _mm_set1_epi8(127)), _mm_sub_epi8(zero, _mm_and_si128(z, one)));
      const __m128i middle = _mm_min_epu8(_mm_max_epu8(left, up), _mm_max_epu8(_mm_min_epu8(left, up), corner));
      left = _mm_add_epi8(_mm_sub_epi8(_mm_add_epi8(up, rest), middle), left);
      put32le(out + i, _mm_cvtsi128_si32(left));
      corner = up;
    }
  }
#endif
  for (; i < n; ++i) out[i] = pixel ? u8(unzz8(s[i]) + predict(out[i - pixel], above[i], above[i - pixel])) : u8(s[i] + above[i]);
}
static inline __attribute__((always_inline)) void join_rows(const u8 *s, size_t n, size_t skip, size_t row, unsigned pixel, u8 *out) {
  skip = min(skip, n);
  memcpy(out, s, skip);
  pixel == 0 ? join_rows<0>(s, n, skip, row, out) : pixel == 3 ? join_rows<3>(s, n, skip, row, out)
  : pixel == 4 ? join_rows<4>(s, n, skip, row, out) : join_rows<1>(s, n, skip, row, out);
}
// The length of rows that are most like those above, or zero if none is, and the
// size of a pixel.
struct Image { size_t row; unsigned pixel; };
PMX_CLONES static Image likely_image(const u8 *s, size_t n) {
  constexpr size_t SAMPLES = 32, FIRST = 4, SIZE = 16;
  if (n < 1 << 14) return {};
  const size_t reach = min(MAX_ROW, n / 8), lags = (reach - MIN_ROW) & ~size_t(3);
  vector<u32> differ(lags);
  u32 near[5] = {};
  size_t row = 0;
  // Whether one length stands out. In most data that is no image some length seems to
  // after a few samples, but less and less so after more of them.
  auto found = [&](unsigned halves) __attribute__((always_inline)) {
    u32 least = ~0u;
    u64 sum = 0;
    for (const u32 d : differ) { least = min(least, d); sum += d; }
    row = find(differ.begin(), differ.end(), least) - differ.begin() + MIN_ROW;
    return u64(least) * halves * lags < 4 * sum;
  };
  for (size_t k = 0; k < SAMPLES; ++k) {
    if ((k == FIRST && !found(6)) || (k == 2 * FIRST && !found(7)) || (k == 4 * FIRST && !found(8))) return {};
    // These are spread over the data, and so are the first of them.
    const u8 *const p = s + reach + (n - reach - SIZE) * (k % FIRST * (SAMPLES / FIRST) + k / FIRST) / SAMPLES;
    for (const unsigned pixel : {1, 3, 4}) for (size_t j = 0; j < SIZE; ++j) near[pixel] += abs(p[j] - p[int(j) - int(pixel)]);
#if defined(__SSE2__)
    auto load = [](const u8 *q) __attribute__((always_inline)) { return _mm_loadu_si128((const __m128i *)q); };
    const __m128i a = load(p);
    for (size_t i = 0; i < lags; i += 4) {
      const u8 *const q = p - MIN_ROW - i;
      auto both = [&](unsigned j) __attribute__((always_inline)) {
        const __m128i x = _mm_sad_epu8(a, load(q - j)), y = _mm_sad_epu8(a, load(q - j - 1));
        return _mm_add_epi32(_mm_unpacklo_epi64(x, y), _mm_unpackhi_epi64(x, y));
      };
      const __m128i sums = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(both(0)), _mm_castsi128_ps(both(2)), 0x88));
      _mm_storeu_si128((__m128i *)&differ[i], _mm_add_epi32(sums, _mm_loadu_si128((const __m128i *)&differ[i])));
    }
#else
    for (size_t i = 0; i < lags; ++i) for (size_t j = 0; j < SIZE; ++j) differ[i] += abs(p[j] - p[int(j) - int(MIN_ROW + i)]);
#endif
  }
  if (!found(10)) return {};
  const u32 least = differ[row - MIN_ROW];
  // Several rows together are as good as one.
  for (size_t k = 8; k > 1; --k) if (row % k == 0 && row / k >= MIN_ROW && differ[row / k - MIN_ROW] * 4ull <= least * 5ull) { row /= k; break; }
  return {row, near[3] < near[1] && near[3] <= near[4] ? 3u : near[4] < near[1] ? 4u : 1u};
}
// The most promising widths of records, or zero: one for records with bytes that
// stay the same, and one for numbers that change little.
struct Widths { unsigned same, close, other; };
static Widths likely_widths(const u8 *s, size_t n) {
  constexpr unsigned LAGS = MAX_WIDTH, SPAN = 512, WINDOWS = 4, FAR = 301;
  u32 equal[LAGS] = {}, apart[LAGS] = {}, far = 0, sorted[LAGS];
  for (unsigned w = 0; w < WINDOWS; ++w) {
    const u8 *p = s + n * (2 * w + 1) / (2 * WINDOWS);
    // Count bytes that recur at each distance, unless they belong to a run,
    // which says nothing about distances.
#if defined(__SSE2__)
    auto at = [&](unsigned k) { return _mm_loadu_si128((const __m128i *)(p + k)); };
    auto total = [](__m128i x) { return u32(_mm_cvtsi128_si32(x) + _mm_extract_epi16(x, 4)); };
    for (unsigned lag = 1; lag <= LAGS; ++lag) {
      __m128i sum = _mm_setzero_si128(), differ = sum;
      for (unsigned k = 0; k < SPAN; k += 16) {
        const __m128i x = at(k), y = at(k + lag);
        sum = _mm_sub_epi8(sum, _mm_andnot_si128(_mm_cmpeq_epi8(x, at(k + 1)), _mm_cmpeq_epi8(x, y)));
        differ = _mm_add_epi32(differ, _mm_sad_epu8(x, y));
      }
      equal[lag - 1] += total(_mm_sad_epu8(sum, _mm_setzero_si128()));
      apart[lag - 1] += _mm_cvtsi128_si32(differ) + _mm_cvtsi128_si32(_mm_srli_si128(differ, 8));
    }
#else
    for (unsigned lag = 1; lag <= LAGS; ++lag) for (unsigned k = 0; k < SPAN; ++k) {
      equal[lag - 1] += p[k] == p[k + lag] && p[k] != p[k + 1];
      apart[lag - 1] += abs(p[k] - p[k + lag]);
    }
#endif
    for (unsigned k = 0; k < SPAN; ++k) far += abs(p[k] - p[k + FAR]);
  }
  copy(equal, equal + LAGS, sorted);
  nth_element(sorted, sorted + LAGS / 4, sorted + LAGS);
  const u32 most = *max_element(equal + 1, equal + LAGS), least = *min_element(apart + 1, apart + LAGS);
  // Multiples of the width do about as well.
  unsigned same = 0, close = 0, other = 0;
  if (most * 5 > (sorted[LAGS / 4] + 8) * 12) for (same = 2; equal[same - 1] * 10 < most * 9;) ++same;
  // Sound differs more from one sample to the next, but it does so steadily: no
  // distance in between is as good.
  const u32 most_apart = max(far, *max_element(apart, apart + LAGS));
  if (least * 10 < most_apart * 7) {
    for (close = 2; apart[close - 1] * 100 > least * 110;) ++close;
    if (least * 10 >= most_apart * 5) {
      u32 between = ~0u;
      for (unsigned lag = 1; lag <= min(2 * close, LAGS); ++lag) if (lag % close) between = min(between, apart[lag - 1]);
      if (between * 100 < least * 125) close = 0;
    }
  }
  // In grey images all colours are close, so a pixel's width is hard to tell.
  if (close == 2 && apart[2] * 2 < least * 3) other = 3;
  return {same, close == same ? 0 : close, other};
}
// How many bits a few parts of a region need with a filter.
static u32 cost(const u8 *s, size_t n, u8 code, size_t window, initializer_list<unsigned> eighths, size_t row = 0) {
  const Filter f(code);
  u8 t[1 << 14];
  u32 bits = 0;
  for (unsigned e : eighths) {
    const u8 *p = s + ((n - window) * e / 8 & ~size_t(3));
    if (code) { f.rows() ? split_rows(p, window, 0, row, f.pixel(), t) : split(p, window, f, t); p = t; }
    bits += estimate(p, window);
  }
  return bits;
}
// Whether another form of the data, as long, takes clearly fewer bits. Statistics
// of bytes alone would miss that the plain form repeats itself.
static bool better(const Bytes &other, const Bytes &plain) {
  constexpr size_t WINDOW = 1 << 14;
  const initializer_list<unsigned> all = {0, 1, 2, 3, 4, 5, 6, 7};
  const size_t n = plain.size();
  return n < WINDOW || cost(other.data(), n, 0, WINDOW, all) * 10ull < cost(plain.data(), n, 0, WINDOW, all) * 9ull;
}
// What seems the best filter of a region, and the bits it needs next to none.
struct Choice { u8 code; u32 bits, plain; };
constexpr size_t SHORT = 1 << 10, LONG = 1 << 14;  // sizes of samples
// How much of a region comes before the first of its samples.
static size_t lead(size_t n) { return n < SHORT ? 0 : min((n - SHORT) / 8, (n - min(n, LONG)) / 2) & ~size_t(3); }
// Rows of zero bytes mean that this is no part of an image.
PMX_CLONES static Choice choose(const u8 *s, size_t n, Choice before, size_t row) {
  if (n < LEAST) return {};
  const Widths widths = likely_widths(s, n);
  if (!(widths.same | widths.close | row)) return {};
  constexpr size_t WINDOW = SHORT;
  u32 plain = cost(s, n, 0, WINDOW, {1, 5}), least = plain;
  u8 code = 0;
  auto attempt = [&](u8 other, unsigned handicap) {
    if (!Filter(other).valid()) return;
    // Regions that are filtered alike share their statistics.
    const unsigned percent = other == before.code ? 95 : handicap;
    const u32 bits = u64(cost(s, n, other, WINDOW, {1, 5}, row)) * percent / 100;
    if (bits < least) { least = bits; code = other; }
  };
  for (const unsigned width : {widths.same, widths.close, widths.other}) if (width)
    for (unsigned k = 0; k < 4; ++k) attempt(width | k << WIDTH_BITS, 100);
  if (row) for (unsigned k = 0; k < 4; ++k) attempt(1 | k << WIDTH_BITS, 106);
  // Short samples often make this one look a little better than it is.
  if (const Filter f(code); f.number > 1 && f.width < MAX_WIDTH && least * 10 < plain * 9) attempt(code + Filter::TWICE, 110);
  if (!code) return {};
  // Look at more of it. Short samples do not show repeats from farther away, so
  // confirm the result on a long one.
  plain += cost(s, n, 0, WINDOW, {3, 7});
  least += cost(s, n, code, WINDOW, {3, 7}, row);
  if (u64(least) * 100 >= u64(plain) * 97) return {};
  // What was found out about the region before holds here too if the short samples
  // say much the same.
  if (code == before.code && before.plain) {
    const int64_t now = u64(least) * 100 / plain, then = u64(before.bits) * 100 / before.plain;
    if ((now < 90) == (then < 94)) return {code, u32(u64(plain) * then / 100), plain};
  }
  const size_t window = min(n, LONG);
  // All samples count by the length they stand for, as no single one is typical.
  const u32 each = window / (8 * WINDOW);
  return {code, cost(s, n, code, window, {4}, row) + least * each, cost(s, n, 0, window, {4}) + plain * each};
}
// The lowest bits of 64 bytes.
static inline u64 bits_of(const u8 *p) {
  u64 bits = 0;
#if defined(__SSE2__)
  for (unsigned k = 0; k < 64; k += 16) bits |= u64(_mm_movemask_epi8(_mm_slli_epi16(_mm_loadu_si128((const __m128i *)(p + k)), 7))) << k;
#else
  for (unsigned k = 0; k < 8; ++k) bits |= (get64le(p + 8 * k) & 0x0101010101010101ull) * 0x0102040810204080ull >> 56 << 8 * k;
#endif
  return bits;
}
// A filter hides repeats of data elsewhere in the block that is not filtered alike,
// and samples of a region say nothing about those. So go by anchors: places picked
// by the bytes there, one in about 256, which are thus the same ones in every copy
// of the same data. Returns for each filtered region which share of its anchors,
// in 1/256, starts a string that is also found elsewhere.
PMX_CLONES static void find_repeats(const Bytes &in, const vector<u8> &chosen, vector<u16> &share) {
  constexpr unsigned BITS = 15, OWN_BITS = 10, PART = 64;
  const u8 *s = in.data();
  const size_t n = in.size();
  vector<u32> table(1u << BITS);
  const size_t regions = units(n);
  vector<u32> total(regions), found(regions);
  for (const bool filtered : {false, true}) for (size_t r = 0; r < regions; ++r) if ((chosen[r] != 0) == filtered) {
    u32 mine[1 << OWN_BITS] = {};
    for (size_t i = r * UNIT, end = min(i + UNIT, n - min<size_t>(n, PART + 24)); i < end; i += PART) {
      u8 picked[PART];
      for (unsigned k = 0; k < PART; ++k) picked[k] = u8((s[i + k] ^ s[i + k + 3]) + s[i + k + 7]) == 0x5b;
      for (u64 some = bits_of(picked); some; some &= some - 1) {
        const size_t at = i + __builtin_ctzll(some);
        const u64 h = (get64le(s + at) ^ get64le(s + at + 8) * 0xd6e8feb86659fd93ull) * 0x9e3779b97f4a7c15ull;
        u32 &slot = table[h >> (64 - BITS)];
        const u32 tag = u32(h >> 8) | 1;
        if (!filtered) { slot = tag; continue; }
        // What the region itself has more than once cost little in the samples too.
        u32 &own = mine[h >> (64 - OWN_BITS)];
        if (own == tag) continue;
        own = tag;
        ++total[r];
        found[r] += slot == tag;
      }
    }
  }
  share.assign(regions, 0);
  for (size_t r = 0; r < regions; ++r) if (total[r] >= 16) share[r] = found[r] * 256 / total[r];
}
// Chooses the filter of each unit, and looks whether all is a picture if it may be
// one. True if there are any filters. The size of a row in two bytes comes after them.
static bool choose(const Bytes &in, vector<u8> &chosen, Image &image, bool picture) {
  vector<Choice> found(units(in.size()));
  // A small gain is believed only where many regions agree on it.
  u64 bits[256] = {}, plain[256] = {};
  unsigned times[256] = {};
  if (picture) image = likely_image(in.data(), in.size());
  const size_t row = image.row;
  for (size_t r = 0; r < found.size(); ++r) {
    const Choice c = found[r] = choose(in.data() + r * UNIT, min(UNIT, in.size() - r * UNIT), r ? found[r - 1] : Choice{}, r || row + 4 <= lead(min(UNIT, in.size())) ? row : 0);
    bits[c.code] += c.bits;
    plain[c.code] += c.plain;
    ++times[c.code];
  }
  chosen.assign(found.size(), 0);
  bool any = false;
  for (size_t r = 0; r < found.size(); ++r) {
    const Choice c = found[r];
    const bool agreed = times[c.code] >= 8 && bits[c.code] * 100 < plain[c.code] * 97;
    if (c.code && c.bits * 100ull < c.plain * u64(agreed ? 100 : 94)) chosen[r] = c.code;
    any |= chosen[r] != 0;
  }
  chosen.push_back(u8(row));
  chosen.push_back(row >> 8);
  if (!any) return false;
  vector<u16> share;
  find_repeats(in, chosen, share);
  any = false;
  for (size_t r = 0; r < found.size(); ++r) {
    if (share[r] >= 128 && found[r].bits * 256ull > found[r].plain * u64(256 - share[r] + share[r] / 3)) chosen[r] = 0;
    any |= chosen[r] != 0;
  }
  return any;
}
// Goes from units to regions. Some regions of a unit, such as the strings after a
// table, may be better off without its filter.
static void refine(const Bytes &in, vector<u8> &chosen, bool picture) {
  const size_t n = in.size();
  vector<u8> fine(count(n) + 2);
  for (size_t r = 0; r < count(n); ++r) {
    const size_t size = min(REGION, n - r * REGION);
    const u8 *const s = in.data() + r * REGION, code = chosen[r * REGION / UNIT];
    const bool better = !code || picture || size < LEAST || cost(s, size, code, SHORT / 2, {1, 3, 5, 7}) * 100ull < (cost(s, size, 0, SHORT / 2, {1, 3, 5, 7}) + 400) * 105ull;
    fine[r] = better ? code : 0;
  }
  copy(chosen.end() - 2, chosen.end(), fine.end() - 2);
  chosen.swap(fine);
}
static inline size_t row_of(const u8 *chosen, size_t n) { return get16le(chosen + count(n)); }
// Filters a part of a region.
PMX_CLONES static void split_part(const Bytes &data, size_t at, size_t n, u8 code, size_t row, u8 *out) {
  const Filter f(code);
  const u8 *const s = data.data() + at;
  if (!code) memcpy(out, s, n);
  else f.rows() ? split_rows(s, n, at ? 0 : row + 4, row, f.pixel(), out) : split(s, n, f, out);
}
// How many regions from r on are filtered as one: those of its unit that are alike.
static inline size_t alike(const u8 *chosen, size_t r, size_t regions) {
  size_t to = r + 1;
  while (to < regions && to % (UNIT / REGION) && chosen[to] == chosen[r]) ++to;
  return to - r;
}
// The result may replace the data.
PMX_CLONES static void split_all(const Bytes &data, const u8 *chosen, Bytes &to) {
  vector<u8> whole(REACH + UNIT);
  const size_t size = data.size(), row = row_of(chosen, size);
  to.resize(size);
  // From the last on, as images depend on what was before.
  for (size_t end = count(size), r; end; end = r) {
    for (r = (end - 1) / (UNIT / REGION) * (UNIT / REGION); r + alike(chosen, r, end) < end;) r += alike(chosen, r, end);
    const size_t at = r * REGION, n = min(end * REGION, size) - at, before = min(at, REACH);
    const u8 *from = data.data() + at;
    u8 *const p = to.data() + at;
    const Filter f(chosen[r]);
    if (!chosen[r]) { if (from != p) memcpy(p, from, n); continue; }
    if (from == p) {
      memcpy(whole.data() + REACH - before, from - before, before + n);
      from = whole.data() + REACH;
    }
    f.rows() ? split_rows(from, n, at ? 0 : row + 4, row, f.pixel(), p) : split(from, n, f, p);
  }
}
PMX_CLONES static void join_all(Bytes &data, const u8 *chosen) {
  u8 whole[UNIT];
  const size_t size = data.size(), row = row_of(chosen, size), regions = count(size);
  for (size_t r = 0, to; r < regions; r = to) {
    to = r + alike(chosen, r, regions);
    if (!chosen[r]) continue;
    const size_t at = r * REGION, n = min(to * REGION, size) - at;
    u8 *const p = data.data() + at;
    const Filter f(chosen[r]);
    memcpy(whole, p, n);
    f.rows() ? join_rows(whole, n, at ? 0 : row + 4, row, f.pixel(), p) : join(whole, n, f, p);
  }
}
// Whether these are filters that a frame of this size can have.
static bool valid(const u8 *chosen, size_t n) {
  const size_t row = row_of(chosen, n);
  for (size_t r = 0; r < count(n); ++r) {
    const Filter f(chosen[r]);
    if (!f.valid() || (f.rows() && (row < MIN_ROW || row > MAX_ROW))) return false;
  }
  return true;
}
} // namespace regions
