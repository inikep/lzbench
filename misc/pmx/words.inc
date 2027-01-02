// Word codec for text-like frames (method WORDS).
//
// The frame is cut into words: runs of letters, digits or other bytes, where a
// single space joins the word after it. Every word is looked up in an exact
// frame-local dictionary and coded by its rank, so a common word costs its
// entropy instead of a match distance. One symbol stream holds
//   copy   from one of three predicted places, so no distance is stored
//   new    first use of the next unseen word of a type
//   word   a very common one, or a group of words and the rank within it
// and each symbol is prefix-coded in the context of the symbol before it. New
// words are spelled once, separately, in the context of the last two characters.
//
// The encoder learns the groups from the company that words keep: words that
// come before and after the same common words share a group, so the symbol before
// tells much about the group of the next word. The contexts are learned alike.
// Both only decide what a symbol means, so the decoder gets them for free.
namespace words {
using pmx::Buffer;
constexpr size_t HEAD = 8, TAIL = 24, FIELDS = 3, MIN_FRAME = 1024;
// How many bits a code takes at most. Many symbols are worth the best codes, but
// fewer would not make up for tables that are larger to send and to fill.
constexpr unsigned BITS = 11, NARROW = 10, WIDE_FROM = 1 << 17;
static inline unsigned code_bits(size_t count) { return count < WIDE_FROM ? NARROW : BITS; }
constexpr unsigned LETTERS = 8;  // of a word, about
constexpr unsigned MAX_WORD = 15;
constexpr unsigned MAX_INDEX_BITS = 20, MAX_WORDS = 3u << (MAX_INDEX_BITS - 2);

// Word types: lower case, capitalized and digit runs, each without or with a
// leading space, then everything else. A phrase is two words in one.
constexpr unsigned TYPES = 8, OTHER = 6, PHRASE = 7;
constexpr unsigned MATCH_SLOTS = 24;
// A copy repeats the last distance, or comes from where the last word was used
// before, or from where the last eight bytes were seen before.
constexpr unsigned SOURCES = 3, NEW = SOURCES * MATCH_SLOTS;
// Rare words tend to come back soon. Those among the last 127 rare words can be
// told by how far back that was, as a power of two and extra bits.
constexpr unsigned AGES = 7, AGAIN = NEW + TYPES;
// Copies that are common for their source and length have a symbol of their own.
constexpr unsigned USUAL = AGAIN + AGES, USUALS = 64, USUAL_GAIN = 512;
// The most common words have a symbol of their own. Others belong to a learned
// group or, if they are rare, to that of their type. Within a group, a symbol
// stands for 4, 8, 16... words.
constexpr unsigned COMMON = 256, GROUPS = 32, ALL_GROUPS = 1 + GROUPS + TYPES;
// Low rank bits that may follow a symbol.
constexpr unsigned MAX_EXTRA = 17, PATIENCE = 28;  // where a word's record holds that
constexpr unsigned SYMBOLS = 1024, SYMBOL_BITS = 10, SYMBOL = SYMBOLS - 1;
constexpr unsigned MIN_MATCH = 8, LENGTH_BITS = 12, MAX_MATCH = (1 << LENGTH_BITS) - 1;
// The lanes of the event stream take turns after so many events, which lets the
// decoder handle a round of them at a time, all within the cache.
constexpr unsigned EVENT_LANES = 4;

constexpr size_t TURN = 2048, ROUND = EVENT_LANES * TURN;
constexpr unsigned ROUNDS_BITS = 26 - __builtin_ctzll(ROUND);  // for the rounds of a frame of 64 MiB at most
// Contexts of events: one for each of the most common symbols, then shared ones.
constexpr unsigned CONTEXTS = 48, SHARED_BITS = 5, MAX_OWN = CONTEXTS - (1u << SHARED_BITS);
constexpr unsigned LEARN = 6;  // least use class of a word in a learned group
constexpr unsigned USE_CLASSES = 48;

constexpr u64 K1 = 0x9E3779B97F4A7C15ull, K2 = 0xC2B2AE3D27D4EB4Full;
static inline unsigned log2_floor(u32 x) { return 31 - __builtin_clz(x); }
// Keeps the compiler from turning a mask back into a branch.
static inline __attribute__((always_inline)) u32 opaque(u32 mask) {
  asm("" : "+r"(mask));
  return mask;
}

// ---------------- word boundaries ----------------
// 0 other, 1 letter or non-ASCII, 2 digit.
static inline unsigned byte_class(u8 c) {
  if (c >= 128 || u8((c | 32) - 'a') < 26) return 1;
  return u8(c - '0') < 10 ? 2 : 0;
}
struct Classes { u64 letter, digit, space, lead; };
static inline Classes classify(const u8 *p) {
  Classes c{};
#if defined(__SSE2__)
  const __m128i bias = _mm_set1_epi8(-128);
  auto below = [&](__m128i x, int n) {  // unsigned x < n
    return _mm_cmplt_epi8(_mm_xor_si128(x, bias), _mm_set1_epi8((char)(n - 128)));
  };
  for (int k = 0; k < 4; ++k) {
    __m128i x = _mm_loadu_si128((const __m128i *)(p + 16 * k));
    __m128i alpha = below(_mm_sub_epi8(_mm_or_si128(x, _mm_set1_epi8(32)), _mm_set1_epi8('a')), 26);
    __m128i digit = below(_mm_sub_epi8(x, _mm_set1_epi8('0')), 10);
    __m128i lead = below(_mm_sub_epi8(x, _mm_set1_epi8((char)0xe0)), 32);
    c.letter |= u64(u32(_mm_movemask_epi8(_mm_or_si128(alpha, x)))) << (16 * k);
    c.digit |= u64(u32(_mm_movemask_epi8(digit))) << (16 * k);
    c.space |= u64(u32(_mm_movemask_epi8(_mm_cmpeq_epi8(x, _mm_set1_epi8(' '))))) << (16 * k);
    c.lead |= u64(u32(_mm_movemask_epi8(lead))) << (16 * k);
  }
#else
  for (int i = 0; i < 64; ++i) {
    unsigned k = byte_class(p[i]);
    c.letter |= u64(k == 1) << i;
    c.digit |= u64(k == 2) << i;
    c.space |= u64(p[i] == ' ') << i;
    c.lead |= u64(p[i] >= 0xe0) << i;
  }
#endif
  return c;
}
// Set a bit wherever a word starts. A lead byte of a three- or four-byte UTF-8
// character always does, since scripts such as Chinese have no spaces.
static void find_boundaries(const u8 *s, size_t n, u64 *starts) {
  size_t blocks = n / 64;
  u64 last_letter = 0, last_digit = 0, joined = 0;
  Classes c = classify(s);
  for (size_t i = 0; i < blocks; ++i) {
    Classes next = i + 1 < blocks ? classify(s + 64 * i + 64) : Classes{};
    u64 joins = c.space & (((c.letter | c.digit) >> 1) | ((next.letter | next.digit) << 63));
    u64 change = (c.letter ^ (c.letter << 1 | last_letter)) | (c.digit ^ (c.digit << 1 | last_digit));
    put64le((u8 *)(starts + i), ((change | c.lead) & ~(joins << 1 | joined)) | joins);
    last_letter = c.letter >> 63;
    last_digit = c.digit >> 63;
    joined = joins >> 63;
    c = next;
  }
  starts[blocks] = starts[blocks + 1] = ~0ull;
}

// ---------------- dictionary entries ----------------
// Up to 15 bytes, zero padded, with the length in the last byte.
struct Word {
  u64 a, b;
  unsigned size() const { return b >> 56; }
  bool spaced() const { return u8(a) == ' ' && size() > 1 && byte_class(u8(a >> 8)); }
};
static inline unsigned word_type(const Word &w) {
  bool sp = w.spaced();
  u8 c = sp ? w.a >> 8 : w.a;
  unsigned k = byte_class(c);
  return k ? (k == 2 ? 4 : u8(c - 'A') < 26 ? 2 : 0) + sp : OTHER;
}
// What followed this word last time, and where.
struct Seen { u32 next[2], at; };
struct Slot { Word word; Seen seen; u32 uses; };
static_assert(sizeof(Slot) == 32, "a slot is half a cache line");

constexpr unsigned RECENT_BITS = 14;
// The table of recent places is kept after this many events only where it is used
// by more than one event in RECENT_WORTH, as keeping it costs the decoder time.
constexpr size_t RECENT_TRIAL = 1 << 15, RECENT_WORTH = 128;
static inline u32 recent(const u8 *p) { return (get64le(p - 8) * K1) >> (64 - RECENT_BITS); }

// ---------------- symbols ----------------
// Records pack the low bits and the symbol.
constexpr u32 READY = 1u << 31;
static inline u32 match_record(unsigned source, size_t len) {
  u32 v = len - MIN_MATCH + 1;
  unsigned m = log2_floor(v), slot = m ? 2 * m - 1 + ((v >> (m - 1)) & 1) : 0;
  u32 extra = m ? v & ((1u << (m - 1)) - 1) : 0;
  return extra << SYMBOL_BITS | (source * MATCH_SLOTS + slot);
}

// The byte that ends the spelling of a word, which cannot occur inside a word of
// this type.
static inline u8 end_mark(unsigned type) { return type == OTHER ? 'a' : type == PHRASE ? 1 : ' '; }
constexpr size_t LETTERS_PER_GROUP = 1024;

// ---------------- prefix codes ----------------
struct Code { u16 bits; u8 len, all; };   // all = code plus extra bits
struct Entry { u16 sym; u8 len, all; };
// An entry of a table for bytes.
struct Letter {
  u16 v;
  Letter() = default;
  Letter(u16 sym, u8 len, u8) : v(sym << 8 | len) {}
  unsigned symbol() const { return v >> 8; }
  unsigned length() const { return u8(v); }
};

// Sort by count: buckets of an eighth of an octave, then insertion within them.
static void sort_counts(u64 *a, unsigned n) {
  auto bucket = [](u64 x) {
    u32 c = x >> 16;
    unsigned k = log2_floor(c);
    return k < 3 ? c : 8 * k - 16 + ((c >> (k - 3)) & 7);
  };
  u16 at[256] = {};
  u64 b[1536];
  for (unsigned i = 0; i < n; ++i) ++at[bucket(a[i]) + 1];
  for (unsigned i = 1; i < 256; ++i) at[i] += at[i - 1];
  for (unsigned i = 0; i < n; ++i) b[at[bucket(a[i])]++] = a[i];
  for (unsigned i = 0; i < n; ++i) {
    u64 x = b[i];
    unsigned j = i;
    for (; j && a[j - 1] > x; --j) a[j] = a[j - 1];
    a[j] = x;
  }
}
// Huffman code lengths of at most B bits.
template<unsigned B = BITS>
static void huffman(const u32 *count, unsigned n, u8 *len) {
  u64 order[1536 + 1];
  unsigned m = 0;
  memset(len, 0, n);
  // Which symbols occur is hard to foresee.
  auto add = [&](unsigned i) { order[m] = u64(count[i]) << 16 | i; m += count[i] != 0; };
  unsigned from = 0;
  for (; from + 8 <= n; from += 8) {
    u32 any = 0;
    for (unsigned k = 0; k < 8; ++k) any |= count[from + k];
    if (any) for (unsigned k = 0; k < 8; ++k) add(from + k);
  }
  for (; from < n; ++from) add(from);
  if (!m) return;
  if (m == 1) { len[order[0] & 0xffff] = 1; return; }
  sort_counts(order, m);
  // Merge the two lightest nodes each time, from the sorted leaves and from the
  // queue of inner nodes. Only inner nodes need a parent; leaves are counted.
  u32 w[1536 + 1], inner[1536];
  u16 parent[1536];
  u8 leaves[1536];
  for (unsigned i = 0; i < m; ++i) { w[i] = order[i] >> 16; inner[i] = ~0u; }
  w[m] = ~0u;
  for (unsigned next = 0, leaf = 0, root = 0; next + 1 < m; ++next) {
    u32 sum = 0, from_leaves = 0;
    for (int pick = 0; pick < 2; ++pick) {
      const u32 a = inner[root], b = w[leaf], use = a < b;
      sum += use ? a : b;
      parent[root] = next;
      root += use;
      leaf += !use;
      from_leaves += !use;
    }
    inner[next] = sum;
    leaves[next] = from_leaves;
  }
  // Depths from the root down give lengths from the most common symbol down.
  u16 *depth = parent;
  unsigned left = m;
  for (unsigned next = m - 1; next-- > 0;) {
    const unsigned d = next + 2 == m ? 1 : depth[parent[next]] + 1;
    depth[next] = d;
    for (unsigned k = leaves[next]; k > 0; --k) w[--left] = d;
  }
  // Clamp, lengthen the rarest codes until they fit, then use up any slack.
  constexpr u32 full = 1u << B;
  u32 kraft = 0;
  for (unsigned i = 0; i < m; ++i) { w[i] = min(w[i], B); kraft += full >> w[i]; }
  for (unsigned i = 0; kraft > full;) {
    while (w[i] >= B) ++i;
    kraft -= full >> ++w[i];
  }
  for (unsigned i = m; i-- > 0;)
    while (w[i] > 1 && kraft + (full >> w[i]) <= full) kraft += full >> w[i]--;
  for (unsigned i = 0; i < m; ++i) len[order[i] & 0xffff] = w[i];
}
// Canonical codes, bit-reversed for a little-endian reader.
// Whether any of eight lengths from the i-th of n on is not zero.
static inline bool any_of(const u8 *len, unsigned i, unsigned n) {
  if (__builtin_expect(i + 8 <= n, 1)) return get64le(len + i);
  for (; i < n; ++i) if (len[i]) return true;
  return false;
}
template<unsigned B = BITS>
static bool canonical(const u8 *len, unsigned n, const u8 *extra, Code *code) {
  // Most symbols have no code, and those come in groups.
  unsigned count[B + 1] = {}, next[B + 1] = {}, c = 0;
  for (unsigned i = 0; i < n; i += 8) if (any_of(len, i, n))
    for (unsigned k = i; k < min(i + 8, n); ++k) ++count[len[k]];
  count[0] = 0;
  for (unsigned l = 1; l <= B; ++l) next[l] = c = (c + count[l - 1]) << 1;
  if (next[B] + count[B] > 1u << B) return false;
  memset(code, 0, n * sizeof(Code));
  for (unsigned i = 0; i < n; ++i) {
    if (i % 8 == 0 && !any_of(len, i, n)) { i += 7; continue; }
    unsigned l = len[i], r = next[l]++;
    r = (r & 0x5555) << 1 | (r >> 1 & 0x5555);
    r = (r & 0x3333) << 2 | (r >> 2 & 0x3333);
    r = (r & 0x0f0f) << 4 | (r >> 4 & 0x0f0f);
    r = (r & 0x00ff) << 8 | r >> 8;
    if (l) code[i] = {u16(r >> (16 - l)), u8(l), u8(l + (extra ? extra[i] : 0))};
  }
  return true;
}
template<unsigned B = BITS, class T>
static bool lookup(const u8 *len, unsigned n, const u8 *extra, T *table) {
  // Sort symbols by length. Most have no code, and those come in groups.
  u16 count[B + 1] = {}, at[B + 2], used_symbols[1536], order[1536];
  unsigned coded = 0;
  for (unsigned i = 0; i < n; i += 8) if (any_of(len, i, n))
    for (unsigned k = i; k < min(i + 8, n); ++k) { used_symbols[coded] = k; coded += len[k] != 0; }
  for (unsigned i = 0; i < coded; ++i) ++count[len[used_symbols[i]]];
  at[1] = 0;
  unsigned used = 0;
  for (unsigned l = 1; l <= B; ++l) { at[l + 1] = at[l] + count[l]; used += count[l] << (B - l); }
  if (used > 1u << B) return false;
  for (unsigned i = 0; i < coded; ++i) order[at[len[used_symbols[i]]]++] = used_symbols[i];
  // Codes count up from the top bit, which is the lowest one of the index. Fill
  // the table for the shortest codes and double it whenever they get longer.
  unsigned l = 1, size = 2, code = 0;
  table[0] = table[1] = T{0, 0, 0};
  for (unsigned i = 0; i < coded; ++i) {
    const unsigned sym = order[i];
    for (; l < len[sym]; ++l, size *= 2) memcpy(table + size, table, size * sizeof(T));
    table[code] = T{u16(sym), u8(l), u8(l + (extra ? extra[sym] : 0))};
    const unsigned zeros = ~code & (size - 1);
    if (!zeros) break;  // the table is full
    const unsigned bit = 1u << log2_floor(zeros);
    code = (code & (bit - 1)) | bit;
  }
  for (; l < B; ++l, size *= 2) memcpy(table + size, table, size * sizeof(T));
  return true;
}

struct Writer {
  u8 *p, *limit;
  u64 bits = 0;
  unsigned used = 0;
  bool put(u64 v, unsigned n) {  // n <= 56
    if (limit - p < 16) return false;
    bits |= v << used;
    used += n;
    put64le(p, bits);
    p += used >> 3;
    bits >>= used & ~7u;
    used &= 7;
    return true;
  }
  u8 *finish() { return p + (used != 0); }
};
struct Reader {  // eight readable bytes must follow end
  const u8 *p, *end;
  unsigned shift = 0;
  u64 peek() const { return get64le(p) >> shift; }
  bool drop(unsigned n) {
    unsigned k = shift + n;
    if (u64(end - p) * 8 < k) return false;
    p += k / 8;
    shift = k & 7;
    return true;
  }
  bool get(unsigned n, u32 &v) { v = peek() & ((1ull << n) - 1); return drop(n); }
  bool symbol(const Letter *table, unsigned &sym) {
    const Letter e = table[peek() & ((1u << BITS) - 1)];
    sym = e.symbol();
    return e.length() && drop(e.length());
  }
  // Reads n symbols, five with every load. emit(k, symbol) takes them.
  template<class F>
  inline __attribute__((always_inline)) bool symbols(const Letter *table, size_t n, F emit) {
    size_t k = 0;
    while (n - k >= 5) {
      u64 v = peek();
      unsigned bits = 0, valid = 1;
#pragma GCC unroll 5
      for (size_t stop = k + 5; k < stop; ++k) {
        const Letter e = table[v & ((1u << BITS) - 1)];
        v >>= e.length();
        bits += e.length();
        valid &= e.length() != 0;
        emit(k, e.symbol());
      }
      if (!valid || !drop(bits)) return false;
    }
    for (unsigned sym; k < n; ++k) {
      if (!symbol(table, sym)) return false;
      emit(k, sym);
    }
    return true;
  }
  bool done() const { return shift ? end - p == 1 && !(*p >> shift) : p == end; }
};

// One of several streams that are read side by side: where it is and where it
// ends, in bits from a common start. That is one register per stream, and
// reading is safe from any position up to the end.
struct Cursor {
  size_t bit, end;
  bool done(const u8 *base) const { return bit <= end && end - bit < 8 && !(base[bit >> 3] >> (bit & 7) && end != bit); }
};
static inline u64 peek(const u8 *base, size_t bit) { return get64le(base + (bit >> 3)) >> (bit & 7); }
// Decodes 'rounds' times five letters, which is what one load holds, of all
// lanes in turn. find(lane, before, bits) finds the letter that the lowest bits tell.
// N lanes, a multiple of four. The state of four lanes fits in registers, and the
// processor looks far enough ahead to work on the next four meanwhile.
template<unsigned N, class F>
static inline __attribute__((always_inline)) bool read_fives(const u8 *base, Cursor *in, size_t rounds, u8 **out,
                                                             u8 *last, F find) {
  const size_t letters = 5 * rounds;
  for (size_t i = 0; i < letters; i += 5) {
#pragma GCC unroll 2
    for (unsigned four = 0; four < N; four += 4) {
      Cursor *const c = in + four;
      u64 v[4];
      unsigned a[4];
      u8 *to[4];
      size_t left = 0;
#pragma GCC unroll 4
      for (unsigned k = 0; k < 4; ++k) {
        left |= c[k].end - c[k].bit;
        // A mark in the top bit slides down as bits are taken.
        v[k] = peek(base, min(c[k].bit, c[k].end)) | 1ull << 63;
        a[k] = last[four + k];
        to[k] = out[four + k] + i;
      }
      if (left >> 63) return false;
#pragma GCC unroll 5
      for (size_t t = 0; t < 5; ++t) {
#pragma GCC unroll 4
        for (unsigned k = 0; k < 4; ++k) {
          const unsigned e = find(four + k, a[k], v[k]).v;
          v[k] >>= e & 63;
          to[k][t] = a[k] = e >> 8;
        }
      }
#pragma GCC unroll 4
      for (unsigned k = 0; k < 4; ++k) { c[k].bit += __builtin_clzll(v[k]); last[four + k] = a[k]; }
    }
  }
  for (unsigned k = 0; k < N; ++k) out[k] += letters;
  return true;
}
// Frames shorter than SHORT are brief: they have two-byte fields and range coded
// tables, and leave the zeros after the last stream to the decoder.
constexpr size_t SHORT = 1 << 16, ZEROS = 8;
struct Format {
  bool brief;
  explicit Format(size_t n) : brief(n < SHORT) {}
  size_t width() const { return brief ? 2 : 4; }
  void put(u8 *p, unsigned i, u32 v) const {
    p += i * width();
    for (size_t k = 0; k < width(); ++k) p[k] = v >> 8 * k;
  }
  u32 get(const u8 *p, unsigned i) const {
    p += i * width();
    return brief ? p[0] | p[1] << 8 : get32le(p);
  }
  // Streams that lie side by side come after the sizes of all but the last,
  // which reaches up to 'end'.
  size_t sizes(unsigned lanes) const { return (lanes - 1) * width(); }
  bool open(const u8 *sizes, const u8 *base, const u8 *end, unsigned lanes, Cursor *cursor) const {
    if (base > end) return false;
    const size_t all = end - base;
    size_t at = 0;
    for (unsigned k = 0; k < lanes; ++k) {
      const size_t bytes = k + 1 < lanes ? get(sizes, k) : all - at;
      if (bytes > all - at) return false;
      cursor[k] = {at * 8, (at + bytes) * 8};
      at += bytes;
    }
    return true;
  }
  // Ends a frame at p, and undoes that.
  bool finish(Bytes &out, u8 *p, const u8 *limit) const {
    if (size_t(limit - p) < ZEROS) return false;
    memset(p, 0, ZEROS);
    out.resize(p - out.data() + (brief ? 0 : ZEROS));
    return true;
  }
  bool restore(Bytes &in) const {
    if (brief) in.insert(in.end(), ZEROS, 0);
    return in.size() >= ZEROS && !get64le(in.data() + in.size() - ZEROS);
  }
};

// Code lengths are themselves prefix-coded, with three kinds of zero runs.
constexpr unsigned run_bits[3] = {2, 4, 10}, run_base[3] = {3, 7, 23};
template<unsigned B = BITS>
static bool write_lengths(Writer &w, const vector<u8> &len) {
  constexpr unsigned RUN = B + 1, LENGTH_SYMBOLS = RUN + 3;
  vector<u16> out;
  for (size_t i = 0; i < len.size();) {
    if (len[i]) { out.push_back(len[i++]); continue; }
    size_t run = 1;
    while (i + run < len.size() && !len[i + run]) ++run;
    i += run;
    while (run) {
      if (run < run_base[0]) { out.push_back(0); --run; continue; }
      int k = run < run_base[1] ? 0 : run < run_base[2] ? 1 : 2;
      size_t part = min<size_t>(run, run_base[k] + (1u << run_bits[k]) - 1);
      out.push_back((RUN + k) | (part - run_base[k]) << 5);
      run -= part;
    }
  }
  u32 count[LENGTH_SYMBOLS] = {};
  for (u16 x : out) ++count[x & 31];
  u8 l[LENGTH_SYMBOLS];
  Code code[LENGTH_SYMBOLS];
  huffman(count, LENGTH_SYMBOLS, l);
  canonical(l, LENGTH_SYMBOLS, nullptr, code);
  for (u8 x : l) if (!w.put(x, 4)) return false;
  for (u16 x : out) {
    unsigned s = x & 31;
    if (!w.put(code[s].bits | u32(x >> 5) << code[s].len, code[s].len + (s < RUN ? 0 : run_bits[s - RUN])))
      return false;
  }
  return true;
}
template<unsigned B = BITS>
static bool read_lengths(Reader &r, vector<u8> &len) {  // len starts out zero
  constexpr unsigned RUN = B + 1, LENGTH_SYMBOLS = RUN + 3;
  u8 l[LENGTH_SYMBOLS];
  for (u8 &x : l) { u32 v; if (!r.get(4, v) || v > BITS) return false; x = v; }
  Letter table[1 << BITS];
  if (!lookup(l, LENGTH_SYMBOLS, nullptr, table)) return false;
  for (size_t i = 0; i < len.size();) {
    unsigned s;
    if (!r.symbol(table, s)) return false;
    if (s < RUN) { len[i++] = s; continue; }
    u32 run;
    if (!r.get(run_bits[s - RUN], run)) return false;
    run += run_base[s - RUN];
    if (run > len.size() - i) return false;
    i += run;
  }
  return true;
}

// Brief frames cannot afford that. They send code lengths as choices whose chances
// follow what was seen before: between two, or between sixteen at once.
constexpr unsigned CHANCE_BITS = 15, WHOLE = 1 << CHANCE_BITS;
struct Chance {
  static constexpr unsigned STEADY = 30;
  u16 one = 0;  // in 1/65536; zero if it has yet to be set
  u8 seen = 0;
  void set(int p) { one = p; seen = 0; }
  void update(bool bit) {
    static constexpr struct Rates {
      u16 of[STEADY + 1] = {};
      constexpr Rates() { for (unsigned i = 0; i <= STEADY; ++i) of[i] = (2 << 16) / (2 * i + 3); }
    } rate;
    seen += seen < STEADY;
    one = max(256, min(65280, one + (((bit ? 65535 : 0) - one) * rate.of[seen] >> 16)));
  }
};
struct alignas(16) Chances {
  static constexpr unsigned KINDS = 16, LEAST = 16, FIRST = 6, STEADY = 40;
  // Where the share of each begins. Moving all of them by the same part of the way
  // towards where they would be if the last choice were certain keeps them in order,
  // and no share gets below the least one.
  u16 from[KINDS];
  u16 seen;
  constexpr Chances() : from(), seen(FIRST) {}
  constexpr void set(const u32 (&weight)[KINDS]) {
    u64 total = 0, sum = 0;
    for (u32 w : weight) total += w;
    for (unsigned i = 0; i < KINDS; ++i) { from[i] = i * LEAST + sum * (WHOLE - KINDS * LEAST) / total; sum += weight[i]; }
  }
  unsigned end(unsigned k) const { return k + 1 < KINDS ? from[k + 1] : WHOLE; }
  unsigned find(unsigned at) const {
#if defined(__SSE2__)
    const __m128i x = _mm_set1_epi16(at);
    const __m128i a = _mm_cmpgt_epi16(_mm_load_si128((const __m128i *)from), x), b = _mm_cmpgt_epi16(_mm_load_si128((const __m128i *)from + 1), x);
    return __builtin_ctz(_mm_movemask_epi8(_mm_packs_epi16(a, b)) | 1u << KINDS) - 1;
#else
    unsigned k = 0;
    while (k + 1 < KINDS && from[k + 1] <= at) ++k;
    return k;
#endif
  }
  void update(unsigned k);
};
struct Steps {
  alignas(16) int16_t goal[Chances::KINDS][Chances::KINDS] = {};
  int16_t rate[Chances::STEADY + 1] = {};
  constexpr Steps() {
    constexpr int KINDS = Chances::KINDS, LEAST = Chances::LEAST;
    for (int k = 0; k < KINDS; ++k) for (int i = 0; i < KINDS; ++i) goal[k][i] = i * LEAST + (i > k ? WHOLE - KINDS * LEAST : 0);
    for (int i = Chances::FIRST; i <= int(Chances::STEADY); ++i) rate[i] = (2 << 16) / (2 * i + 3);
  }
};
static constexpr Steps steps;
inline void Chances::update(unsigned k) {
  const int16_t rate = steps.rate[seen];
  seen += seen < STEADY;
#if defined(__SSE2__)
  for (unsigned i = 0; i < 2; ++i) {
    __m128i *const p = (__m128i *)from + i, x = _mm_load_si128(p);
    _mm_store_si128(p, _mm_add_epi16(x, _mm_mulhi_epi16(_mm_sub_epi16(_mm_load_si128((const __m128i *)steps.goal[k] + i), x), _mm_set1_epi16(rate))));
  }
#else
  for (unsigned i = 0; i < KINDS; ++i) from[i] += (steps.goal[k][i] - from[i]) * rate >> 16;
#endif
}
// Asymmetric numeral systems go backwards, so the writer first collects the choices.
// Both keep their state in 32 bits and move 16 at a time.
struct ChoiceWriter {
  static constexpr bool READS = false;
  unique_ptr<u32[]> taken;  // where the share begins, and its size
  size_t count = 0;
  explicit ChoiceWriter(size_t most) : taken(new u32[most]) {}
  void take(unsigned from, unsigned end) { taken[count++] = from | (end - from) << 16; }
  bool bit(Chance &c, bool b) {
    const unsigned one = c.one >> 1;
    b ? take(0, one) : take(one, WHOLE);
    c.update(b);
    return b;
  }
  unsigned pick(Chances &c, unsigned k) {
    take(c.from[k], c.end(k));
    c.update(k);
    return k;
  }
  // Returns the end, or nothing if there is no room.
  u8 *finish(u8 *p, const u8 *limit) {
    vector<u16> moved;
    u32 state = 1u << 16;
    for (size_t i = count; i--;) {
      const u32 from = taken[i] & 0xffff, share = taken[i] >> 16;
      if (state >> (32 - CHANCE_BITS) >= share) { moved.push_back(state); state >>= 16; }
      state = (state / share << CHANCE_BITS) + state % share + from;
    }
    if (size_t(limit - p) < 4 + 2 * moved.size()) return nullptr;
    put32le(p, state);
    p += 4;
    for (size_t i = moved.size(); i--; p += 2) put16le(p, moved[i]);
    return p;
  }
};
// May look at, but not depend on, four bytes from the end on.
struct ChoiceReader {
  static constexpr bool READS = true;
  const u8 *p, *end;
  u32 state;
  ChoiceReader(const u8 *p, const u8 *end) : p(p + 4), end(end), state(get32le(min(p, end))) {}
  void leave(unsigned from, unsigned share) {
    state = share * (state >> CHANCE_BITS) + state % WHOLE - from;
    const u32 more = state << 16 | get16le(min(p, end));
    const bool low = state < 1u << 16;
    state = low ? more : state;
    p += 2 * low;
  }
  bool bit(Chance &c, bool) {
    const unsigned one = c.one >> 1;
    const bool b = state % WHOLE < one;
    b ? leave(0, one) : leave(one, WHOLE - one);
    c.update(b);
    return b;
  }
  unsigned pick(Chances &c, unsigned) {
    const unsigned k = c.find(state % WHOLE), from = c.from[k];
    leave(from, c.end(k) - from);
    c.update(k);
    return k;
  }
  // Returns the end, or nothing if the choices cannot have been written.
  const u8 *finish() const { return state == 1u << 16 && p <= end ? p : nullptr; }
};
// What to expect at first. Of four symbols those are used that have used ones
// around them. Lengths are like the usual one, more so the more of them are known.
struct Expected {
  static constexpr unsigned CROWDS = 13, KNOWN = 4, USUAL = 4;
  Chances used[CROWDS], length[USUAL * KNOWN];
  constexpr Expected() : used(), length() {
    for (unsigned c = 0; c < CROWDS; ++c) {
      u32 weight[16] = {};
      const u64 one = 23 + 20 * c;
      for (unsigned k = 0; k < 16; ++k) {
        u64 w = 1;
        for (unsigned i = 0; i < 4; ++i) w *= k >> i & 1 ? one : 288 - one;
        weight[k] = w >> 8;
      }
      used[c].set(weight);
    }
    for (unsigned c = 0; c < USUAL * KNOWN; ++c) {
      u32 weight[16] = {};
      for (unsigned k = 0; k < 16; ++k) {
        weight[k] = 1 << 20;
        for (unsigned i = k < 7 ? 7 - k : k - 7; i--;) weight[k] = weight[k] * (115 + 15 * (c % KNOWN)) >> 8;
      }
      length[c].set(weight);
    }
  }
};
static constexpr Expected expected;
// Codes, or decodes in place, which contexts have a table of their own and the
// lengths of every table. Symbols that follow each other mostly have similar
// chances. So have bytes 32 apart, which are the two cases of a letter, and
// commands 8 or 64 apart, which differ in one part only.
template<unsigned B, class Coder>
static bool code_lengths(Coder &coder, vector<u8> &own, vector<u8> &len, unsigned symbols) {
  Chance table, group[16];
  Expected chances = expected;
  table.set(1 << 13);
  for (unsigned i = 0; i < 16; ++i) group[i].set(10000 + 13000 * __builtin_popcount(i));
  unsigned tables = 1;
  for (u8 &x : own) tables += x = coder.bit(table, x);
  len.resize(tables * symbols);
  const bool bytes = symbols == 256;
  constexpr unsigned BACK = 128;
  // The lengths of this table after zeros, and those of the one before.
  const unsigned width = (symbols + 7) & ~7u;
  vector<u8> padded(BACK + width), before(width);
  // How many are used of every four, in the same way.
  vector<u8> crowds((BACK + width) / 4), crowds_before(width / 4);
  for (unsigned t = 0; t < tables; ++t) {
    u8 *const row = len.data() + t * symbols, *const x = padded.data() + BACK;
    u8 *const crowd = crowds.data() + BACK / 4;
    if (t) {
      memcpy(before.data(), x, width);
      memcpy(crowds_before.data(), crowd, width / 4);
      memset(x, 0, width);
      memset(crowd, 0, width / 4);
    }
    if (Coder::READS) memset(row, 0, symbols);
    int left = 1 << B, last = 8;
    for (unsigned g = 0; g < symbols && left; g += 8) {
      // Most symbols are not used, and those come in groups.
      const u8 *const z = crowd + g / 4, *const above = t ? &crowds_before[g / 4] : z - (bytes ? 4 : 32);
      auto any = [](const u8 *p) { return (p[0] | p[1]) != 0; };
      const unsigned near = 2 * any(z - 2) + 4 * any(z - (bytes ? 8 : 16)) + any(z - (bytes ? 4 : 32)) + 8 * (t && any(above));
      if (!coder.bit(group[near], !Coder::READS && any_of(row, g, symbols))) continue;
      for (unsigned half = 0; half < 2 && left; ++half) {
        const unsigned i = g + 4 * half;
        const u8 *const q = z + half;
        const unsigned around = (1 + (t != 0)) * above[half] + (bytes ? 2 * q[-1] + q[-2] + q[-8] : 2 * q[-2] + q[-1] + (2 - (t != 0)) * q[-16]);
        unsigned used = 0;
        if (!Coder::READS) for (unsigned k = 0; k < 4 && i + k < symbols; ++k) used |= !!row[i + k] << k;
        used = coder.pick(chances.used[around / 2], used);
        crowd[i / 4] = (used & 5) + (used >> 1 & 5);
        crowd[i / 4] = (crowd[i / 4] & 3) + (crowd[i / 4] >> 2);
        for (; used; used &= used - 1) {
          const unsigned at = i + __builtin_ctz(used);
          if (at >= symbols) return false;
          const u8 *const y = x + at;
          const int a = y[-1], b = y[bytes ? -2 : -8], c = t ? before[at] : y[bytes ? -32 : -64], d = y[bytes ? -3 : -2], e = y[bytes ? -4 : -16],
                    f = y[bytes ? -16 : -128];
          const int weight = 2 * (!!a + !!b + !!c) + !!d + !!e + !!f + 1;
          const int usual = (2 * (a + b + c) + d + e + f + last + weight / 2) / weight;
          const unsigned known = weight > 7 ? 0 : weight > 4 ? 1 : weight > 1 ? 2 : 3, context = known + 4 * (usual < 5 ? 0 : usual < 7 ? 1 : usual < 9 ? 2 : 3);
          const int l = (coder.pick(chances.length[context], (row[at] - usual + 7) & 15) + usual - 7) & 15;
          if (l < 1 || l > int(B)) return false;
          left -= 1 << (B - l);
          if (left < 0) return false;
          row[at] = x[at] = last = l;
        }
      }
    }
  }
  return true;
}
// One code per context. Rare contexts share the first table, which keeps the
// description small on short frames. count and codes have 'stride' entries per
// context.
template<unsigned B = BITS>
PMX_CLONES static bool write_tables(Writer &w, const u32 *count, unsigned contexts, unsigned symbols, unsigned stride,
                                    unsigned min_count, const u8 *extra, Code *codes, bool brief) {
  vector<u8> table(contexts), used(contexts);
  vector<u32> shared(symbols);
  unsigned tables = 1;
  for (unsigned c = 0; c < contexts; ++c) {
    const u32 *row = count + c * stride;
    u64 total = 0;
    for (unsigned i = 0; i < symbols; ++i) total += row[i];
    used[c] = total != 0;
    if (total >= min_count && tables < 256) table[c] = tables++;
    else if (total) for (unsigned i = 0; i < symbols; ++i) shared[i] += row[i];
    if (!brief && !w.put(table[c] != 0, 1)) return false;
  }
  vector<u8> len(tables * symbols);
  vector<Code> shared_code(symbols);
  auto build = [&](const u32 *row, u8 *l, Code *code) {
    huffman<B>(row, symbols, l);
    return canonical<B>(l, symbols, extra, code);
  };
  if (!build(shared.data(), len.data(), shared_code.data())) return false;
  for (unsigned c = 0; c < contexts; ++c) {
    Code *code = codes + c * stride;
    if (table[c]) {
      if (!build(count + c * stride, len.data() + table[c] * symbols, code)) return false;
    } else if (used[c]) copy(shared_code.begin(), shared_code.end(), code);
  }
  if (!brief) return write_lengths<B>(w, len);
  for (u8 &x : table) x = x != 0;
  // One for each context, each group of eight, each half of it and each symbol.
  ChoiceWriter coder(contexts + tables * (symbols + 3 * ((symbols + 7) / 8)));
  if (!code_lengths<B>(coder, table, len, symbols)) return false;
  u8 *const end = coder.finish(w.finish(), w.limit);
  w = {end, w.limit};
  return end;
}
template<unsigned B = BITS, class T>
static bool read_tables(Reader &r, unsigned contexts, unsigned symbols, const u8 *extra,
                        u8 *table, vector<T> &entries, bool brief) {
  unsigned tables = 1;
  vector<u8> len;
  if (brief) {
    vector<u8> own(contexts);
    ChoiceReader coder(r.p + (r.shift != 0), r.end);
    if (!code_lengths<B>(coder, own, len, symbols) || !coder.finish()) return false;
    r = {coder.finish(), r.end};
    for (unsigned c = 0; c < contexts; ++c) table[c] = own[c] ? tables++ : 0;
  } else {
    for (unsigned c = 0; c < contexts; ++c) {
      u32 own;
      if (!r.get(1, own)) return false;
      table[c] = own ? tables++ : 0;
    }
    len.resize(tables * symbols);
    if (!read_lengths<B>(r, len)) return false;
  }
  if (entries.size() < size_t(tables) << B) entries.resize(size_t(tables) << B);
  for (unsigned t = 0; t < tables; ++t)
    if (!lookup<B>(&len[t * symbols], symbols, extra, &entries[size_t(t) << B])) return false;
  return true;
}
// The same for codes of either width.
static bool write_tables(unsigned bits, Writer &w, const u32 *count, unsigned contexts, unsigned symbols, unsigned stride,
                         unsigned min_count, const u8 *extra, Code *codes, bool brief) {
  return bits == NARROW ? write_tables<NARROW>(w, count, contexts, symbols, stride, min_count, extra, codes, brief)
                        : write_tables<BITS>(w, count, contexts, symbols, stride, min_count, extra, codes, brief);
}
template<class T>
static bool read_tables(unsigned bits, Reader &r, unsigned contexts, unsigned symbols, const u8 *extra,
                        u8 *table, vector<T> &entries, bool brief) {
  return bits == NARROW ? read_tables<NARROW>(r, contexts, symbols, extra, table, entries, brief)
                        : read_tables<BITS>(r, contexts, symbols, extra, table, entries, brief);
}
struct Masks {
  u64 a[MAX_WORD + 1], b[MAX_WORD + 1];
  Masks() {
    for (unsigned i = 0; i <= MAX_WORD; ++i) {
      a[i] = i >= 8 ? ~0ull : (1ull << 8 * i) - 1;
      b[i] = i <= 8 ? 0 : (1ull << 8 * (i - 8)) - 1;
    }
  }
  Word cut(const u8 *p, unsigned len) const { return {get64le(p) & a[len], (get64le(p + 8) & b[len]) | u64(len) << 56}; }
};
static const Masks masks;
static inline u64 hash(const Word &w) { return (w.a ^ w.b * K2) * K1; }
// Whether the mark that ends a phrase occurs in the word.
static inline bool has_mark(const Word &w) {
  auto zero = [](u64 x) { return (x - 0x0101010101010101ull) & ~x & 0x8080808080808080ull; };
  return zero(w.a ^ 0x0101010101010101ull) | zero((w.b | 255ull << 56) ^ 0x0101010101010101ull);
}
// Finds pairs of words that are common enough to be words themselves, from the
// pairs in some parts of the text. The table holds the hashes of these pairs.
constexpr unsigned PHRASE_BITS = 13;
constexpr size_t PHRASE_SAMPLES = 64, LEAST_MIN = 4, LEAST_USES = 600;
// A phrase must follow its first word this often: one time in so many.
constexpr u32 LEAST_SHARE = 3;
static inline u32 phrase_tag(u64 h) { return u32(h >> 13) | 1; }
// Bit 'hash' of leads[] tells whether a word may be the first of a phrase.
static inline unsigned lead(u64 h) { return h >> (64 - PHRASE_BITS); }
static void find_phrases(const u8 *s, size_t n, const u8 *starts, u32 *phrases, u64 *leads) {
  memset(leads, 0, sizeof(u64) << (PHRASE_BITS - 6));
  constexpr size_t WINDOW = 4096;
  struct Cell { u32 tag, count, single; };
  memset(phrases, 0, sizeof(u32) << PHRASE_BITS);
  if (n < 65536) return;
  const size_t windows = min<size_t>(PHRASE_SAMPLES, n / WINDOW / 8);
  // There is a word in about six bytes.
  const unsigned count_bits = max(PHRASE_BITS, log2_floor(u32(windows * WINDOW / 8)));
  vector<Cell> cells(1u << count_bits);
  vector<u32> singles(1u << count_bits);
  for (size_t w = 0; w < windows; ++w) {
    size_t i = (n - WINDOW - 64) / windows * w, end = i + WINDOW;
    const u64 any = (get64le(starts + i / 8) >> (i % 8)) & ~1ull;
    if (!any) continue;
    i += __builtin_ctzll(any);
    while (i < end) {
      const u64 ahead = (get64le(starts + i / 8) >> (i % 8)) & ~1ull;
      const unsigned len = __builtin_ctzll(ahead | 1u << MAX_WORD);
      const u64 rest = ahead >> len & ~1ull;
      const unsigned both = len + __builtin_ctzll(rest | 1u << MAX_WORD);
      ++singles[hash(masks.cut(s + i, len)) >> (64 - count_bits)];
      if (both <= MAX_WORD && !has_mark(masks.cut(s + i, both))) {
        const u64 h = hash(masks.cut(s + i, both));
        Cell &c = cells[h >> (64 - count_bits)];
        const u32 tag = phrase_tag(h);
        // A pair takes a cell from another by outliving it.
        if (c.tag == tag) ++c.count;
        else if (c.count) --c.count;
        else c = {tag, 1, u32(hash(masks.cut(s + i, len)) >> (64 - count_bits))};
      }
      i += len;
    }
  }
  const u32 least = max<size_t>(LEAST_MIN, LEAST_USES * windows * WINDOW / n);
  for (size_t k = 0; k < cells.size(); ++k) {
    const Cell &c = cells[k];
    if (c.count < least || c.count * LEAST_SHARE < singles[c.single]) continue;
    phrases[k >> (count_bits - PHRASE_BITS)] = c.tag;
    const unsigned first = c.single >> (count_bits - PHRASE_BITS);
    leads[first / 64] |= 1ull << first % 64;
  }
}

// ---------------- parsing ----------------
// Rows of counts to be grouped, without the zeros.
struct Rows {
  struct Cell { u16 symbol, count, share; };  // of all in the row, in 1/65536
  struct Row { u32 end, total; };
  Buffer<Cell> cells;
  vector<Row> rows;
  void start(size_t most) { cells.reserve(most); rows.clear(); }
  size_t size() const { return rows.empty() ? 0 : rows.back().end; }
  void add(const u32 *count, unsigned symbols, u32 total) {
    const unsigned shift = total >> 15 ? log2_floor(total) - 14 : 0;
    const u32 scale = 0xffff0000u / total;
    Cell *to = cells.p + size();
    // Most counts are zero, and which ones is hard to foresee, so gather 64 bits
    // that tell before going through those that are not.
    for (unsigned from = 0; from < symbols; from += 64) {
      const unsigned size = min(symbols - from, 64u);
      u64 bits = 0;
#if defined(__SSE2__)
      if (size == 64) for (unsigned k = 0; k < 64; k += 16) {
        const auto zero = [&](unsigned i) __attribute__((always_inline)) { return _mm_cmpeq_epi32(_mm_loadu_si128((const __m128i *)(count + from + k + i)), _mm_setzero_si128()); };
        bits |= u64(0xffff & ~_mm_movemask_epi8(_mm_packs_epi16(_mm_packs_epi32(zero(0), zero(4)), _mm_packs_epi32(zero(8), zero(12))))) << k;
      } else
#endif
      for (unsigned i = 0; i < size; ++i) bits |= u64(count[from + i] != 0) << i;
      for (; bits; bits &= bits - 1) {
        const unsigned i = from + __builtin_ctzll(bits);
        *to++ = {u16(i), u16(count[i] >> shift), u16(count[i] * scale >> 16)};
      }
    }
    rows.push_back({u32(to - cells.p), total});
  }
};
struct Workspace {
  Buffer<u64> starts;
  Buffer<u32> index;
  Buffer<Slot> slots;
  Buffer<u32> recent;
  Buffer<u8> spelled;
  Buffer<u32> counts, pairs;
  Buffer<u16> company;
  Buffer<u32> phrases, copies;
  Rows rows;
  u64 leads[1 << (PHRASE_BITS - 6)];
  Buffer<Code> event_codes, dictionary_codes;
  size_t events = 0, copied = 0;  // of the last text, and how many of its bytes
};
constexpr u32 FIRST = 1u << 30, PAIRED = 1u << 29, TAG = 0xfffu << 20;
struct Parse { size_t events = 0, words = 0, stop = 0, recalls = 0; };  // the last up to the last copy from a recent place
static inline size_t match_length(const u8 *a, const u8 *b, size_t len, size_t limit) {
  while (len < limit) {
    u64 d = get64le(a + len) ^ get64le(b + len);
    if (d) return min(limit, len + __builtin_ctzll(d) / 8);
    len += 8;
  }
  return limit;
}
// Events are word numbers in order of appearance, or finished match records.
// Returns no events when there are too many words or they rarely repeat.
PMX_CLONES static Parse parse(const u8 *s, size_t n, Workspace &work, unsigned index_bits, unsigned max_bits, u32 *events) {
  const u8 *starts = (const u8 *)work.starts.p;
  u32 *index = work.index.p, *e = events, *last = events + n / 4 * 3;
  Slot *slots = work.slots.p;
  Seen nowhere{{0, 0}, 0}, *context = &nowhere;
  u32 *recents = work.recent.p;
  const u32 *phrases = work.phrases.p;
  const u64 *const leads = work.leads;
  u32 *copies = work.copies.p;
  u32 capacity = 3u << (index_bits - 2), wrap = (1u << index_bits) - 1;
  size_t i = HEAD, offset = HEAD, end = n - TAIL;
  u32 words = 0, agains = 0;
  size_t recalls = 0;
  bool recall = true;
  struct { size_t at = 0; Word word{}; u64 h = 0; unsigned len = 0; } upcoming;
  while (i < end) {
    if (e == last) return {};
    if (e - events == RECENT_TRIAL) recall = agains * RECENT_WORTH > RECENT_TRIAL;
    u64 x = get64le(s + i);
    Seen seen = *context;
    u32 &last_recent = recents[recent(s + i)];
    // The top bits hold a tag of what follows, so that a wrong candidate rarely
    // costs a look at distant data.
    const u32 mark = u32(x * K2 >> 58) << 26;
    const size_t other = last_recent & ((1u << 26) - 1);
    const bool similar = recall && !((last_recent ^ mark) >> 26) && other;
    // Some of the places are enough, and leave more of the older ones.
    if (recall && (e - events) % 4 == 1) last_recent = i | mark;
    const bool repeat = get64le(s + i - offset) == x, expected = seen.next[0] == u32(x);
    const bool again = similar && get64le(s + other) == x;
    *context = {{u32(x), u32(x >> 32)}, u32(i)};
    if (__builtin_expect(repeat | expected | again, 0)) {
      const bool usual = expected && seen.next[1] == u32(x >> 32) && seen.at;
      if (repeat | usual | again) {
        const size_t limit = min<size_t>(end - i, MAX_MATCH);
        unsigned source = repeat ? 0 : usual ? 1 : 2;
        size_t from = repeat ? i - offset : usual ? seen.at : other;
        size_t len = match_length(s + from, s + i, MIN_MATCH, limit);
        if (source == 1 && again && other != from) {
          // The second source costs a little more, as it is chosen less often.
          const size_t longer = match_length(s + other, s + i, MIN_MATCH, limit);
          if (longer > len + 4) { source = 2; from = other; len = longer; }
        }
        if (len >= MIN_MATCH) {
          // Prefer to stop at the last word start, so no fragment follows.
          size_t to = i + len;
          if (to >= 64) {
            u64 before = get64le(starts + to / 8 - 7) << (7 - to % 8);
            unsigned excess = before ? __builtin_clzll(before) : 64;
            if (len >= excess + MIN_MATCH) len -= excess;
          }
          const u32 copy = source << LENGTH_BITS | len;
          ++copies[copy];
          agains += source == 2;
          recalls = source == 2 ? e - events + 1 : recalls;
          *e++ = READY | copy;
          offset = i - from;
          i += len;
          context = &nowhere;
          continue;
        }
      }
    }
    u64 ahead = (get64le(starts + i / 8) >> (i % 8)) & ~1ull;
    if (__builtin_expect(upcoming.at != i, 0)) {
      upcoming.len = __builtin_ctzll(ahead | 1u << MAX_WORD);
      upcoming.word = masks.cut(s + i, upcoming.len);
      upcoming.h = hash(upcoming.word);
    }
    unsigned len = upcoming.len;
    Word word = upcoming.word;
    u64 h = upcoming.h;
    u32 paired = 0;
    if (__builtin_expect(leads[lead(h) / 64] >> lead(h) % 64 & 1, 0)) {
      const unsigned both = len + __builtin_ctzll((ahead >> len & ~1ull) | 1u << MAX_WORD);
      const Word phrase = masks.cut(s + i, min(both, MAX_WORD));
      const u64 g = hash(phrase);
      if (both <= MAX_WORD && phrases[g >> (64 - PHRASE_BITS)] == phrase_tag(g)) { word = phrase; h = g; len = both; paired = PAIRED; }
    }
    // Look for the next word now, so that its memory is on the way while this one
    // is dealt with.
    if (i + len < end) {
      upcoming.at = i + len;
      upcoming.len = __builtin_ctzll((ahead >> len & ~1ull) | 1u << MAX_WORD);
      upcoming.word = masks.cut(s + i + len, upcoming.len);
      upcoming.h = hash(upcoming.word);
      __builtin_prefetch(slots + (index[upcoming.h >> (64 - index_bits)] & ~TAG));
    }
    u32 tag = u32(h) & TAG;
    Slot *slot;
    for (size_t k = h >> (64 - index_bits);; k = (k + 1) & wrap) {
      u32 t = index[k];
      slot = slots + (t & ~TAG);
      if (t && !((t ^ tag) & TAG)) {
        if (__builtin_expect(!((slot->word.a ^ word.a) | (slot->word.b ^ word.b)), 1)) break;
      } else if (!t) {
        // Data without repeating words, such as base64 or DNA, is not worth finishing.
        if (words % 4096 == 4095 && size_t(e - events) < size_t(words) * 2) return {};
        index[k] = ++words | tag;
        slot = slots + words;
        *slot = {word, {{0, 0}, 0}, FIRST | paired};
        if (__builtin_expect(words + 1 == capacity, 0)) {
          // Double the index and enter all words again.
          if (index_bits == max_bits) return {};
          ++index_bits;
          capacity *= 2;
          wrap = 2 * wrap + 1;
          memset(index, 0, sizeof(u32) << index_bits);
          for (u32 w = 1; w <= words; ++w) {
            const u64 g = hash(slots[w].word);
            size_t to = g >> (64 - index_bits);
            while (index[to]) to = (to + 1) & wrap;
            index[to] = w | (u32(g) & TAG);
          }
        }
        break;
      }
    }
    *e++ = u32(slot - slots) | (slot->uses & FIRST);
    slot->uses = (slot->uses & ~FIRST) + 1;
    context = &slot->seen;
    i += len;
  }
  return {size_t(e - events), words + 1u, i, recalls};
}


// ---------------- groups of words ----------------
// Where the words of each group start in the dictionary, and the symbols.
struct Layout {
  u32 at[ALL_GROUPS + 1][USE_CLASSES], start[ALL_GROUPS + 2];
  unsigned first[ALL_GROUPS + 1], symbols, direct;
  // Marks the words that get a symbol of their own: those of the highest use
  // classes, as long as there are symbols left.
  static void mark_common(const u8 *use, size_t words, u8 *group) {
    u32 total[USE_CLASSES] = {}, left = COMMON;
    for (size_t j = 0; j < words; ++j) ++total[use[j]];
    unsigned q = USE_CLASSES - 1;
    for (; q && total[q] <= left; --q) left -= total[q];
    for (size_t j = 0; j < words; ++j) {
      const bool same = use[j] == q && q && left;
      left -= same;
      group[j] = !(use[j] > q || same);
    }
  }
  // Within a group, words are ranked by use class. Words used once come last.
  bool build(const u8 *use, const u8 *group, size_t words, size_t usuals) {
    memset(at, 0, sizeof(at));
    for (size_t j = 0; j < words; ++j) ++at[group[j]][use[j]];
    u32 next = 0;
    symbols = direct = USUAL + usuals;
    for (unsigned g = 0; g <= ALL_GROUPS; ++g) {
      start[g] = next;
      for (unsigned q = USE_CLASSES; q-- > 0;) { const u32 c = at[g][q]; at[g][q] = next; next += c; }
      const u32 size = next - start[g];
      first[g] = symbols;
      if (g && g < ALL_GROUPS && size > (8u << (MAX_EXTRA - 2)) - 4) return false;
      if (g < ALL_GROUPS) symbols += g ? size ? log2_floor((size - 1) / 4 + 1) + 1 : 0 : size;
    }
    start[ALL_GROUPS + 1] = next;
    return symbols <= SYMBOLS;
  }
  u32 record(unsigned g, u32 position) const {
    const u32 rank = position - start[g];
    if (!g) return direct + rank;
    const unsigned b = log2_floor(rank / 4 + 1);
    return (rank - ((4u << b) - 4)) << SYMBOL_BITS | (first[g] + b);
  }
};
// Base-two logarithm in units of 1/256, in integers so that all machines agree.
static inline int fixed_log(u64 x) {
  const unsigned k = 63 - __builtin_clzll(x);
  const u32 f = (k > 16 ? x >> (k - 16) : x << (16 - k)) & 0xffff;
  // log2(1 + f) is close to f + 0.344 f (1 - f).
  return int(k << 8) + int((f + (u64(f) * (65536 - f) >> 16) * 22545 / 65536) >> 8);
}
// The same for many small numbers at once: a conversion to a float finds the
// highest bit, and is exact or rounded the same way everywhere.
static inline __attribute__((always_inline)) int light_log(u32 x) {
  const float real = float(int(x));
  u32 bits;
  memcpy(&bits, &real, sizeof bits);
  const u32 f = bits >> 7 & 0xffff;
  return (int(bits >> 23) - 127) * 256 + int((f + (f * (65536 - f) >> 16) * 22545 / 65536) >> 8);
}
constexpr unsigned NEAR = 32;  // kinds of neighbours
// Sorts words into groups by their neighbours. Each row of 'company' counts the
// kinds of events before and after a word. A round of k-means under the
// multinomial model gives each row to the group that codes it in the fewest bits.
PMX_CLONES static void learn_groups(const u16 *company, size_t rows, u8 *group) {
  constexpr unsigned WIDTH = 2 * NEAR;
  const unsigned ROUNDS = rows < 2048 ? 2 : 5;
  constexpr size_t TEACHERS = 1024;
  u64 all[WIDTH] = {}, total = 0;
  const size_t teachers = min(rows, TEACHERS);
  for (size_t k = 0; k < teachers; ++k) for (unsigned i = 0; i < WIDTH; ++i) all[i] += company[k * WIDTH + i];
  for (u64 x : all) total += x;
  for (unsigned round = 0; round <= ROUNDS; ++round) {
    // The most common words start the groups.
    u32 sum[GROUPS][WIDTH] = {};
    const size_t known = round ? teachers : min<size_t>(rows, GROUPS);
    for (size_t k = 0; k < known; ++k) {
      const u16 *row = company + k * WIDTH;
      u32 *to = sum[round ? group[k] : k];
      for (unsigned i = 0; i < WIDTH; ++i) to[i] += row[i];
    }
    int16_t cost[GROUPS][WIDTH];
    u32 prior[WIDTH];
    for (unsigned i = 0; i < WIDTH; ++i) prior[i] = (all[i] << 11) / (total + 1) + 1;
    for (unsigned g = 0; g < GROUPS; ++g) {
      u64 t = 8;
      for (u32 x : sum[g]) t += x;
      const int whole = fixed_log(t << 8);
      for (unsigned i = 0; i < WIDTH; ++i) cost[g][i] = whole - light_log((sum[g][i] << 8) + prior[i]);
    }
    for (size_t k = 0, end = round < ROUNDS ? teachers : rows; k < end; ++k) {
      const int16_t *row = (const int16_t *)(company + k * WIDTH);
      u32 best = ~0u;
      for (unsigned g = 0; g < GROUPS; ++g) {
        u32 bits = 0;
        for (unsigned i = 0; i < WIDTH; ++i) bits += u32(int(row[i]) * int(cost[g][i]));
        if (bits < best) { best = bits; group[k] = g; }
      }
    }
  }
}
// Chooses the context that each symbol selects for the next one. Common symbols
// have their own, others share. kind[] is 0 for symbols that do not occur, 1 for
// an own context, 2 for a shared one, which 'share' tells.
// Groups rows of counts so that the rows of a group can share a code: k-means
// under the cost in bits. Rows come largest first, and the largest start the
// groups. The small ones have no say in what a group is.
template<unsigned WIDTH> struct Grouping {
  vector<u16> cost;  // in 1/4096 bit
  vector<u8> group;
  // The mean cost of the cells of a row in every group.
  inline __attribute__((always_inline)) void price(const Rows::Cell *c, const Rows::Cell *end, u16 *mean) const {
    alignas(64) u16 sum[WIDTH] = {};
    const u16 *costs = cost.data();
    for (; c < end; ++c) {
      const u16 *row = costs + c->symbol * WIDTH, share = c->share;
      // Hides the row from a compiler that would rather unroll the other loop.
      asm volatile("" : "+r"(row));
      for (unsigned g = 0; g < WIDTH; ++g) sum[g] += u16(unsigned(row[g]) * share >> 16);
    }
    memcpy(mean, sum, sizeof sum);
  }
  inline __attribute__((always_inline)) void learn(const Rows &r, unsigned symbols, unsigned groups, unsigned rounds, u32 least) {
    vector<u32> sum(symbols * WIDTH);
    vector<u64> all(symbols);
    u64 rest = 0;
    for (size_t c = 0; c < r.size(); ++c) { all[r.cells.p[c].symbol] += r.cells.p[c].count; rest += r.cells.p[c].count; }
    cost.resize(symbols * WIDTH);
    group.assign(r.rows.size(), 0);
    size_t teachers = min<size_t>(groups, r.rows.size());
    while (teachers < r.rows.size() && r.rows[teachers].total >= least) ++teachers;
    for (unsigned round = 0; round < rounds; ++round) {
      fill(sum.begin(), sum.end(), 0);
      u64 whole[WIDTH] = {};
      const size_t known = round ? teachers : min<size_t>(groups, r.rows.size());
      for (size_t k = 0, c = 0; k < known; ++k)
        for (const unsigned g = round ? group[k] : k; c < r.rows[k].end; ++c) {
          sum[r.cells.p[c].symbol * WIDTH + g] += r.cells.p[c].count;
          whole[g] += r.cells.p[c].count;
        }
      int base[WIDTH];
      for (unsigned g = 0; g < WIDTH; ++g) base[g] = g < groups ? fixed_log((whole[g] + 16) << 8) : 1 << 20;
      const u16 *absent = nullptr;
      for (unsigned j = 0; j < symbols; ++j) {
        // Symbols that do not occur all cost the same, and there are many.
        if (!all[j] && absent) { memcpy(&cost[j * WIDTH], absent, WIDTH * sizeof(u16)); continue; }
        if (!all[j]) absent = &cost[j * WIDTH];
        const u32 prior = (all[j] << 12) / (rest + 1) + 1, *row = &sum[j * WIDTH];
        u16 *to = &cost[j * WIDTH];
        for (unsigned g = 0; g < WIDTH; ++g)
          to[g] = min(max(base[g] - light_log((row[g] << 8) + prior), 0), 4095) << 4;
      }
      const size_t pupils = round + 1 < rounds ? teachers : r.rows.size();
      for (size_t k = 0, c = 0; k < pupils; c = r.rows[k++].end) {
        u16 mean[WIDTH];
        price(&r.cells.p[c], &r.cells.p[0] + r.rows[k].end, mean);
        // The first of the least, found without a branch. Groups that are not in use
        // cost the most.
        u32 least_mean = ~0u;
        for (unsigned g = 0; g < WIDTH; ++g) least_mean = min(least_mean, u32(mean[g]) << 8 | g);
        group[k] = u8(least_mean);
      }
    }
  }
};
// ---------------- contexts of bytes ----------------
// The context of a byte is the byte before. Contexts share a table if much the
// same bytes follow them.
constexpr unsigned MAX_GROUPS = 64, ROUNDS = 2, TEACH = 128, PAIRS = 256 * 256;
struct Model {
  unsigned groups = 1;
  u8 group[256] = {};
};
// Learns the groups from the counts of all pairs of bytes, and counts what follows
// each group. The groups get 'size' of the n bytes or more on average. Only the
// contexts that 'seen' has are looked at.
PMX_CLONES static void learn(const u32 *pairs, const bool *seen, size_t n, size_t size, u32 *count, Model &model, Rows &rows) {
  model.groups = max<size_t>(1, min<size_t>(MAX_GROUPS, n / size));
  memset(count, 0, model.groups * 256 * sizeof(u32));
  vector<pair<u32, u32>> order;
  for (unsigned c = 0; c < 256; ++c) if (seen[c]) {
    const u32 *row = pairs + c * 256;
    u32 total = 0;
    for (unsigned i = 0; i < 256; ++i) total += row[i];
    if (total) order.push_back({total, c});
  }
  if (model.groups > 1) {
    // The most frequent come first.
    sort(order.begin(), order.end(), greater<pair<u32, u32>>());
    rows.start(min(n, order.size() * 256));
    for (auto [total, c] : order) rows.add(pairs + c * 256, 256, total);
    auto finish = [&](auto learned) __attribute__((always_inline)) {
      learned.learn(rows, 256, model.groups, ROUNDS, TEACH);
      for (size_t k = 0; k < order.size(); ++k) model.group[order[k].second] = learned.group[k];
    };
    if (model.groups <= 32) finish(Grouping<32>());
    else finish(Grouping<MAX_GROUPS>());
  }
  for (auto [total, c] : order) {
    const u32 *row = pairs + c * 256;
    u32 *to = count + model.group[c] * 256;
    for (unsigned i = 0; i < 256; ++i) to[i] += row[i];
  }
}
static unsigned group_bits(unsigned groups) { return groups > 1 ? 1 + log2_floor(groups - 1) : 0; }
static bool write_model(Writer &w, const Model &m) {
  bool ok = w.put(m.groups, 8);
  if (m.groups > 1) for (u8 g : m.group) ok = ok && w.put(g, group_bits(m.groups));
  return ok;
}
static bool read_model(Reader &r, Model &m) {
  if (!r.get(8, m.groups) || !m.groups || m.groups > MAX_GROUPS) return false;
  if (m.groups > 1) for (u8 &g : m.group) {
    u32 v;
    if (!r.get(group_bits(m.groups), v) || v >= m.groups) return false;
    g = v;
  }
  return true;
}

PMX_CLONES static unsigned learn_contexts(const u32 *pairs, unsigned symbols, unsigned stride, u8 *kind, u8 *share, Rows &rows) {
  u64 order[SYMBOLS], total[SYMBOLS], rest = 0;
  unsigned m = 0, own = 0;
  for (unsigned i = 0; i < symbols; ++i) {
    u64 t = 0;
    const u32 *row = pairs + size_t(i) * stride;
    u32 sum = 0;  // at most as many as there are events
    for (unsigned j = 0; j < symbols; ++j) sum += row[j];
    t = sum;
    total[i] = t;
    kind[i] = share[i] = 0;
    if (t) order[m++] = t << 10 | i;
  }
  sort(order, order + m, greater<u64>());
  while (own < m && own < MAX_OWN && order[own] >> 10 >= 2000) kind[order[own++] & SYMBOL] = 1;
  for (unsigned k = own; k < m; ++k) { kind[order[k] & SYMBOL] = 2; rest += order[k] >> 10; }
  const unsigned bits = min(SHARED_BITS, log2_floor(u32(rest / 2048 + 1))), shared = 1u << bits;
  if (!bits) return 0;
  size_t most = 0;
  for (unsigned k = own; k < m; ++k) most += min<u64>(order[k] >> 10, symbols);
  rows.start(most);
  for (unsigned k = own; k < m; ++k) rows.add(pairs + (order[k] & SYMBOL) * stride, symbols, total[order[k] & SYMBOL]);
  // Narrower ones are no faster.
  Grouping<1u << SHARED_BITS> learned;
  learned.learn(rows, symbols, shared, 3, 0);
  for (unsigned k = own; k < m; ++k) share[order[k] & SYMBOL] = learned.group[k - own];
  return bits;
}
// Numbers the contexts. Returns how many there are.
static unsigned number_contexts(const u8 *kind, const u8 *share, unsigned symbols, unsigned bits, u8 *context) {
  unsigned own = 0;
  for (unsigned i = 0; i < symbols; ++i) context[i] = kind[i] == 1 ? own++ & 255 : 0;
  if (own > MAX_OWN) return 0;
  for (unsigned i = 0; i < symbols; ++i) if (kind[i] != 1) context[i] = own + (kind[i] ? share[i] : 0);
  return own + (1u << bits);
}

// ---------------- frame encoder ----------------
// Short streams are not worth the sizes of several lanes.
// Each letter waits for the one before, so that takes many lanes to fill the time.
constexpr unsigned MAX_LANES = 8;
static inline unsigned lanes_for(size_t letters) { return letters < 1024 ? 1 : letters < 16384 ? 4 : MAX_LANES; }
// Events, then what each word is coded as.
static u64 scratch_bytes(u64 n) { return n / 4 * 3 * sizeof(u32) + min<u64>(n, MAX_WORDS + 1) * sizeof(u32); }
// Apart from zeros, text has almost no control bytes besides white space.
struct Look {
  unsigned control = 0, zero = 0, total = 0, follow = 0, expect = 0, digits = 0;
  // High bytes that are not UTF-8 may be text of an older kind, or pixels.
  bool doubtful() const { return max(follow, expect) - min(follow, expect) > total / 16; }
  // Few numbers come up again, so as words they are poor.
  bool numeric() const { return digits > total / 5; }
  bool text(unsigned share) const { return control * share <= total - zero; }
};
PMX_CLONES static Look look(const u8 *s, size_t n) {
  constexpr size_t windows = 32, width = 128;
  Look found;
  auto scan = [&](const u8 *p, size_t len) {
    found.total += len;
    // Counts of a few bytes at a time fit in bytes, as compilers like it.
    for (size_t part; len; p += part, len -= part) {
      part = min<size_t>(len, 64);
      u8 control = 0, zero = 0, follow = 0, expect = 0, digits = 0;
      for (size_t i = 0; i < part; ++i) {
        const u8 c = p[i];
        control += u8(u8(c - 1) < 31) & u8(c != '\n') & u8(c != '\r') & u8(c != '\t');
        control += c == 127;
        zero += !c;
        digits += u8(c - '0') < 10;
        follow += u8(c & 0xc0) == 0x80;
        expect += u8(c >= 0xc0) + u8(c >= 0xe0) + u8(c >= 0xf0);
      }
      found.control += control; found.zero += zero;
      found.follow += follow; found.expect += expect; found.digits += digits;
    }
  };
  if (n <= windows * width) scan(s, n);
  else for (size_t w = 0; w < windows; ++w) scan(s + (n - width) * w / (windows - 1), width);
  return found;
}
// Two classes per octave of the number of repeats.
static inline unsigned use_class(u32 repeats) {
  if (repeats < 2) return repeats;
  unsigned m = log2_floor(repeats);
  return 2 * m + ((repeats >> (m - 1)) & 1);
}
PMX_CLONES static bool encode(const Bytes &in, Bytes &out, Workspace &work, Buffer<u8> &scratch) {
  const u8 *s = in.data();
  size_t n = in.size();
  const Format format(n);
  if (n < MIN_FRAME) return false;
  find_boundaries(s, n, work.starts.reserve(n / 64 + 2));
  u32 *events = (u32 *)scratch.reserve(scratch_bytes(n));
  unsigned size_bits = 32 - __builtin_clz(unsigned(n - 1));
  // Start with a small index, which stays in the cache, and let it grow.
  const unsigned max_bits = min(MAX_INDEX_BITS, max(size_bits, 12u)), index_bits = min(17u, size_bits - (size_bits > 14) - (size_bits > 18));
  memset(work.index.reserve(1u << max_bits), 0, sizeof(u32) << index_bits);
  memset(work.recent.reserve(1u << RECENT_BITS), 0, sizeof(u32) << RECENT_BITS);
  work.slots.reserve(3u << (max_bits - 2));
  find_phrases(s, n, (const u8 *)work.starts.p, work.phrases.reserve(1u << PHRASE_BITS), work.leads);
  u32 *copies = work.copies.reserve(SOURCES << LENGTH_BITS);
  memset(copies, 0, sizeof(u32) * (SOURCES << LENGTH_BITS));
  const Parse parsed = parse(s, n, work, index_bits, max_bits, events);
  if (!parsed.events) return false;
  const size_t words = parsed.words, count = parsed.events;
  Slot *slots = work.slots.p;

  // Group words by type, spell them, and rank them by use within the type.
  vector<u8> type(words + 1), use(words), group(words);
  vector<u32> by_type(words);
  u32 *records = events + n / 4 * 3;
  u32 first[TYPES + 1] = {};
  for (size_t i = 1; i < words; ++i) {
    type[i] = slots[i].uses & PAIRED ? PHRASE : word_type(slots[i].word);
    slots[i].uses &= ~PAIRED;
    ++first[type[i] + 1];
  }
  for (unsigned t = 0; t < TYPES; ++t) {
    if (first[t + 1] >= 1u << 17) return false;
    first[t + 1] += first[t];
  }
  {
    u32 at[TYPES];
    memcpy(at, first, sizeof(at));
    for (size_t i = 1; i < words; ++i) by_type[at[type[i]]++] = i;
  }
  const size_t most = words * (MAX_WORD + 1) + 16;
  u8 *spelled = work.spelled.reserve(3 * most + 1), *sp = spelled;
  u16 *cells = (u16 *)(spelled + (most + 1) / 2 * 2);
  size_t spelled_end[TYPES + 1] = {};
  u32 use_count[TYPES * USE_CLASSES] = {};
  for (unsigned t = 0; t < TYPES; ++t) {
    u32 *uses = use_count + t * USE_CLASSES;
    bool spaced = t < OTHER && (t & 1);
    for (u32 j = first[t]; j < first[t + 1]; ++j) {
      const Slot &slot = slots[by_type[j]];
      ++uses[use[j] = use_class(slot.uses - 1)];
      u64 a = slot.word.a, b = slot.word.b;
      if (spaced) { a = a >> 8 | b << 56; b >>= 8; }
      put64le(sp, a); put64le(sp + 8, b);
      if (t == PHRASE && has_mark(slot.word)) return false;
      const unsigned size = slot.word.size() - spaced;
      sp[size] = end_mark(t);
      // The context of a letter is the one before. The first sees the type instead.
      u16 *cell = cells + (sp - spelled);
#if defined(__SSE2__)
      const __m128i now = _mm_loadu_si128((const __m128i *)sp), before = _mm_or_si128(_mm_slli_si128(now, 1), _mm_cvtsi32_si128(t));
      _mm_storeu_si128((__m128i *)cell, _mm_unpacklo_epi8(now, before));
      _mm_storeu_si128((__m128i *)(cell + 8), _mm_unpackhi_epi8(now, before));
#else
      for (unsigned i = 0; i <= size; ++i) cell[i] = (i ? sp[i - 1] : t) << 8 | sp[i];
#endif
      sp += size + 1;
    }
    spelled_end[t + 1] = sp - spelled;
  }
  const size_t known = first[TYPES];
  Layout::mark_common(use.data(), known, group.data());

  // Count which events come before and after each word that is to be grouped.
  // The most common words are kinds of their own.
  vector<u32> learned;
  {
    u32 from[USE_CLASSES + 1] = {}, common[COMMON];
    unsigned m = 0;
    for (size_t j = 0; j < known; ++j) {
      if (!group[j]) common[m++] = by_type[j];
      else if (use[j] >= LEARN) ++from[USE_CLASSES - 1 - use[j] + 1];
    }
    for (unsigned q = 0; q < USE_CLASSES; ++q) from[q + 1] += from[q];
    learned.resize(from[USE_CLASSES]);
    constexpr unsigned NEW_KIND = SOURCES, TYPE_KIND = NEW_KIND + 3, TOP = NEAR - TYPE_KIND - TYPES;
    u32 *info = records;  // row and kind of each word
    for (size_t i = 1; i < words; ++i) info[i] = TYPE_KIND + type[i];
    const unsigned top = min(m, TOP);
    partial_sort(common, common + top, common + m, [&](u32 a, u32 b) { return slots[a].uses != slots[b].uses ? slots[a].uses > slots[b].uses : a < b; });
    for (unsigned k = 0; k < top; ++k) info[common[k]] = TYPE_KIND + TYPES + k;
    for (size_t j = 0; j < known; ++j) if (group[j] && use[j] >= LEARN) {
      const u32 row = from[USE_CLASSES - 1 - use[j]]++;
      learned[row] = j;
      info[by_type[j]] |= (row + 1) << 8;
    }
    if (learned.size()) {
      constexpr size_t WIDTH = 2 * NEAR, PART = 256;
      u16 *company = work.company.reserve((learned.size() + 1) * WIDTH);
      memset(company, 0, (learned.size() + 1) * WIDTH * sizeof(u16));
      u32 kinds[TYPES];
      for (unsigned t = 0; t < TYPES; ++t) kinds[t] = NEW_KIND + (t >> 1 == 2 ? 1 : t == OTHER ? 2 : 0);
      // What comes next is hard to foresee, so look up all it may be.
      auto look = [&](u32 e) __attribute__((always_inline)) -> u32 {
        const u32 copy = opaque(0 - (e >> 31)), fresh = opaque(0 - (e >> 30 & 1)), word = e & (FIRST - 1) & ~copy;
        const u32 known = (info[word] & ~fresh) | (kinds[type[word]] & fresh);
        return (known & ~copy) | ((e >> LENGTH_BITS & 3) & copy);
      };
      // Parts of a long stream tell enough.
      const size_t step = PART * max<size_t>(1, min<size_t>(count >> 16, 2) + (count >> 20));
      for (size_t from = 0; from + 2 < count; from += step) {
        u32 before = look(events[from]), now = look(events[from + 1]);
        for (size_t j = from + 2, end = min(count, from + PART); j < end; ++j) {
          const u32 after = look(events[j]);
          u16 *row = company + (now >> 8) * WIDTH;
          ++row[before & 255];
          ++row[NEAR + (after & 255)];
          before = now;
          now = after;
        }
      }
      vector<u8> found(learned.size());
      learn_groups(company + WIDTH, learned.size(), found.data());
      for (size_t k = 0; k < learned.size(); ++k) group[learned[k]] = 1 + found[k];
    }
    for (unsigned t = 0; t < TYPES; ++t)
      for (u32 j = first[t]; j < first[t + 1]; ++j)
        if (group[j] && use[j] < LEARN) group[j] = use[j] ? 1 + GROUPS + t : ALL_GROUPS;
  }
  u8 extra_bits[SYMBOLS] = {};
  for (unsigned i = 0; i < NEW; ++i) extra_bits[i] = i % MATCH_SLOTS < 3 ? 0 : (i % MATCH_SLOTS + 1) / 2 - 1;
  // From here on copies[] holds the records of copies.
  vector<u32> usual;
  {
    u32 total[NEW] = {};
    vector<u64> found;
    for (u32 c = 0; c < SOURCES << LENGTH_BITS; ++c) if (copies[c])
      total[match_record(c >> LENGTH_BITS, c & MAX_MATCH) & SYMBOL] += copies[c];
    for (u32 c = 0; c < SOURCES << LENGTH_BITS; ++c) if (copies[c]) {
      const u32 record = match_record(c >> LENGTH_BITS, c & MAX_MATCH), symbol = record & SYMBOL;
      // The bits that the frame saves if this length is told apart from its like.
      const int less = fixed_log(u64(copies[c]) << 8) + int(extra_bits[symbol] << 8) - fixed_log(u64(total[symbol]) << 8);
      const u64 gain = less > 0 ? u64(less) * copies[c] >> 8 : 0;
      if (gain >= USUAL_GAIN) found.push_back(gain << 20 | c);
      copies[c] = record;
    }
    sort(found.begin(), found.end(), greater<u64>());
    if (found.size() > USUALS) found.resize(USUALS);
    for (u64 f : found) {
      const u32 c = f & ((1u << 20) - 1);
      copies[c] = USUAL + usual.size();
      usual.push_back(c);
    }
  }
  Layout layout;
  if (!layout.build(use.data(), group.data(), known, usual.size())) return false;
  for (unsigned k = 0; k < AGES; ++k) extra_bits[AGAIN + k] = k;
  for (unsigned g = 1; g < ALL_GROUPS; ++g) for (unsigned i = layout.first[g]; i < layout.first[g + 1]; ++i) extra_bits[i] = i - layout.first[g] + 2;
  // What stands for each word, and when it was last among the rare ones: at
  // first, too long ago.
  struct Spot { u32 record, last; };
  vector<Spot> spots(words);
  for (size_t j = 0; j < known; ++j) {
    const u32 position = layout.at[group[j]][use[j]]++;
    if (group[j] == ALL_GROUPS) continue;
    const u32 record = layout.record(group[j], position);
    // A look back must not cost much more than the word itself.
    const u32 patience = group[j] ? min(extra_bits[record & SYMBOL] + 2u, AGES) : 0;
    spots[by_type[j]] = {record | patience << PATIENCE, 0};
  }

  // Turn events into symbols and count pairs. Each turn restarts the context so
  // that the decoder can overlap the lanes.
  const unsigned symbols = layout.symbols, event_lanes = count < 4096 ? 1 : EVENT_LANES;
  const size_t turn = event_lanes == 1 ? count : TURN;
  // An odd number of cache lines per row spreads the rows over the cache.
  const unsigned stride = (symbols + 15) / 16 * 16 | 16;
  u32 *pairs = work.pairs.reserve((symbols + 1) * stride);
  memset(pairs, 0, (symbols + 1) * stride * sizeof(u32));
  u32 now = 1u << AGES, next = 1;  // words are numbered as they come up
  for (size_t from = 0; from < count; from += turn) {
    u32 *row = pairs + symbols * stride;
    for (size_t j = from, to = min(count, from + turn); j < to; ++j) {
      const u32 e = events[j];
      u32 r;
      if (__builtin_expect(!(e & READY), 1)) {
        // Which words are rare or recent is hard to foresee, so do without branches.
        const u32 word = e & (FIRST - 1);
        Spot &spot = spots[word];
        const u32 ago = now - spot.last, k = log2_floor(ago | 1), patience = spot.record >> PATIENCE;
        const u32 again = opaque(0 - u32(ago - 1 < (1u << patience) - 1));
        r = spot.record & ((1u << PATIENCE) - 1);
        r = (r & ~again) | (((ago ^ 1u << k) << SYMBOL_BITS | (AGAIN + k)) & again);
        const u32 fresh = opaque(0 - (e >> 30));
        r = (r & ~fresh) | ((NEW + type[next]) & fresh);
        next += e >> 30;
        spot.last = now;
        now += patience != 0;
      } else r = copies[e & ~READY];
      ++row[r & SYMBOL];
      row = pairs + (r & SYMBOL) * stride;
      events[j] = r;
    }
  }
  u8 kind[SYMBOLS], share[SYMBOLS], context[SYMBOLS];
  const unsigned shared_bits = learn_contexts(pairs, symbols, stride, kind, share, work.rows);
  const unsigned contexts = number_contexts(kind, share, symbols, shared_bits, context);

  out.resize(n);
  u8 *base = out.data(), *limit = base + n - 8;
  const size_t header = FIELDS * format.width(), tail = n - parsed.stop;
  memcpy(base + header, s, HEAD);
  memcpy(base + header + HEAD, s + parsed.stop, tail);
  Writer w{base + header + HEAD + tail, limit};
  // Dictionary: how often each word repeats, its group if learned, its characters.
  constexpr size_t event_cells = CONTEXTS * (SYMBOLS + 16);
  u32 *counts = work.counts.reserve(max<size_t>(event_cells, PAIRS + MAX_GROUPS * 256));
  Code *small = work.dictionary_codes.reserve(MAX_GROUPS * 256);
  for (unsigned t = 0; t < TYPES; ++t) if (!w.put(first[t + 1] - first[t], 17)) return false;
  if (!write_tables(w, use_count, TYPES, USE_CLASSES, USE_CLASSES, 64, nullptr, small, format.brief)) return false;
  for (unsigned t = 0; t < TYPES; ++t)
    for (u32 j = first[t]; j < first[t + 1]; ++j) {
      const Code c = small[t * USE_CLASSES + use[j]];
      if (!w.put(c.bits, c.len)) return false;
    }
  {
    u32 count[TYPES * GROUPS] = {};
    auto labels = [&](auto emit) {
      for (unsigned t = 0; t < TYPES; ++t) for (u32 j = first[t]; j < first[t + 1]; ++j)
        if (group[j] && use[j] >= LEARN) emit(t * GROUPS + group[j] - 1);
    };
    labels([&](unsigned c) { ++count[c]; });
    if (!write_tables(w, count, TYPES, GROUPS, GROUPS, 64, nullptr, small, format.brief)) return false;
    bool ok = true;
    labels([&](unsigned c) { ok = ok && w.put(small[c].bits, small[c].len); });
    if (!ok) return false;
  }
  if (!w.put(usual.size(), 7)) return false;
  for (u32 c : usual) if (!w.put(c, LENGTH_BITS + 2)) return false;
  // Codes of events: the context after each symbol, then a table per context.
  if (!w.put(shared_bits, 3) || !write_lengths(w, vector<u8>(kind, kind + symbols))) return false;
  for (unsigned i = 0; i < symbols; ++i) if (kind[i] == 2 && !w.put(share[i], shared_bits)) return false;
  memset(counts, 0, contexts * stride * sizeof(u32));
  for (unsigned i = 0; i <= symbols; ++i) if (i == symbols || kind[i]) {
    u32 *to = counts + size_t(i == symbols ? 0 : context[i]) * stride;
    const u32 *row = pairs + size_t(i) * stride;
    for (unsigned j = 0; j < symbols; ++j) to[j] += row[j];
  }
  // Copies from recent places need a table that takes time to keep up. Tell for how
  // many rounds.
  if (!w.put((parsed.recalls + ROUND - 1) / ROUND, ROUNDS_BITS)) return false;
  Code *codes = work.event_codes.reserve(event_cells);
  if (!write_tables(code_bits(count), w, counts, contexts, symbols, stride, 200, extra_bits, codes, format.brief)) return false;
  const size_t letters = spelled_end[TYPES];
  const unsigned letter_lanes = lanes_for(letters);
  // Each lane starts as if a word had just ended.
  for (unsigned lane = 1, t = 0; lane < letter_lanes; ++lane) {
    const size_t from = letters * lane / letter_lanes;
    while (spelled_end[t + 1] <= from) ++t;
    cells[from] = t << 8 | spelled[from];
  }
  Model model;
  u32 *const grouped = counts + PAIRS;
  memset(counts, 0, PAIRS * sizeof(u32));
  for (size_t i = 0; i < letters; ++i) ++counts[cells[i]];
  bool seen[256];
  memset(seen, true, sizeof seen);
  learn(counts, seen, letters, LETTERS_PER_GROUP, grouped, model, work.rows);
  if (!write_model(w, model) || !write_tables(code_bits(known * LETTERS), w, grouped, model.groups, 256, 256, 200, nullptr, small, format.brief)) return false;
  for (unsigned t = 0; t < TYPES; ++t) {
    const u32 v = spelled_end[t + 1] - spelled_end[t] + 1, k = log2_floor(v);
    if (!w.put(k | u64(v ^ 1u << k) << 5, 5 + k)) return false;
  }
  u8 *sizes = w.finish(), *q = sizes + format.sizes(letter_lanes);
  if (limit - q < 16) return false;
  for (unsigned lane = 0; lane < letter_lanes; ++lane) {
    Writer x{q, limit};
    u64 bits = 0;
    unsigned used = 0;
    bool ok = true;
    for (size_t i = letters * lane / letter_lanes, to = letters * (lane + 1) / letter_lanes; i < to; ++i) {
      const Code c = small[model.group[cells[i] >> 8] << 8 | (cells[i] & 255)];
      bits |= u64(c.bits) << used;
      used += c.len;
      if (used > 56 - BITS) { ok &= x.put(bits, used); bits = used = 0; }
    }
    if (!ok || !x.put(bits, used)) return false;
    if (lane + 1 < letter_lanes) format.put(sizes, lane, x.finish() - q);
    q = x.finish();
  }

  u8 *p = q;
  format.put(base, 0, count); format.put(base, 1, tail); format.put(base, 2, p - base);
  u8 *event_sizes = p;
  if (limit - p < 128) return false;
  p += format.sizes(event_lanes);
  for (unsigned lane = 0; lane < event_lanes; ++lane) {
    Writer x{p, limit};
    const Code *row = codes;
    auto next = [&](u32 e) __attribute__((always_inline)) {
      const Code c = row[e & SYMBOL];
      row = codes + context[e & SYMBOL] * stride;
      return c;
    };
    for (size_t from = lane * turn; from < count; from += event_lanes * turn) {
      size_t j = from, end = min(count, from + turn);
      row = codes;
      for (; j + 2 <= end; j += 2) {
        const u32 e = events[j], f = events[j + 1];
        const Code c = next(e), d = next(f);
        const u64 low = c.bits | u64(e >> SYMBOL_BITS) << c.len, high = d.bits | u64(f >> SYMBOL_BITS) << d.len;
        if (!x.put(low | high << c.all, c.all + d.all)) return false;
      }
      if (j < end) {
        const Code c = next(events[j]);
        if (!x.put(c.bits | u64(events[j] >> SYMBOL_BITS) << c.len, c.all)) return false;
      }
    }
    if (lane + 1 < event_lanes) format.put(event_sizes, lane, x.finish() - p);
    p = x.finish();
  }
  return format.finish(out, p, limit);
}

// ---------------- frame decoder ----------------
// Two bytes per entry keep the tables of many contexts in the cache. The length
// sits in the low six bits, which are all that a shift instruction looks at.
static_assert(SYMBOLS <= 1024, "a symbol takes ten bits");
struct Event {
  u16 v;
  Event() = default;
  Event(u16 sym, u8 len, u8) : v(sym << 6 | len) {}
};
// Kept between frames.
struct DecodeWorkspace {
  vector<Event> entries;
  vector<Letter> small;
  vector<Word> dictionary;
  vector<u32> position, seen, recent;
  vector<u8> use, group;
  Buffer<u32> events, found;
  Buffer<u8> letters;
};
// Events in the decoder: a dictionary position, how many rare words ago a word
// was used, a new word of some type, or a copy, its source and length.
constexpr unsigned SOURCE = 28;
constexpr u32 COPY = 1u << 31, FRESH = 1u << 30, RECENT = 1u << 29, RARE_WORD = 1u << 28;
// The meaning of a symbol: the first event it stands for, the number of extra
// bits to add, and where the table for the next symbol starts.
// Copies from less than sixteen bytes back. There must be room for sixteen more.
static inline void repeat(u8 *d, size_t offset, size_t len) {
  constexpr size_t STEP = 16;
  // After a few periods of it, whole steps can be copied.
  const size_t far = (STEP + offset - 1) / offset * offset, first = min(len, far);
  for (size_t i = 0; i < first; ++i) d[i] = d[i - offset];
  for (size_t i = first; i < len; i += STEP) memcpy(d + i, d + i - far, STEP);
}
static inline u64 pack_meaning(u32 event, unsigned extra, size_t table) {
  return u64(table) << 40 | u64(extra) << 32 | event;
}
struct EventLane { Cursor in; size_t at, end, row; };
// Where the text ends so far, the last copy distance, and where to note what
// comes next.
struct Text {
  size_t end, offset;
  u32 *trail, nowhere;
  u32 rare[256], count;  // the latest rare words, and how many there were
};
// Turns a round of events into bytes. New words must have been filled in, and all
// words must be known. seen[] tells where the text after each word's last use is.
// A function of its own, like the one below, so that the loop's state fits in
// registers.
static inline __attribute__((always_inline)) bool write_words(u8 *s, size_t n, Text &text, u32 *events, size_t count, const Word *known, u32 *seen, u32 *recents) {
  const size_t stop = n - TAIL;
  size_t i = text.end, offset = text.offset, entered = 1;
  u32 *trail = text.trail, *const rare = text.rare, now = text.count;
  // Every event starts at least TAIL bytes before the end, which leaves room
  // for whole-word stores.
  for (u32 *event = events, *const last = events + count; event < last; ++event) {
    if (__builtin_expect(i >= stop, 0)) return false;
    u32 e = *event;
    if (recents) *event = i;
    if (__builtin_expect(!(e & COPY), 1)) {
      // The count of rare words must not wait for the one that is looked up.
      const u32 again = rare[u8(now - e)], slot = u8(now);
      now += e / RARE_WORD & 1;
      if (__builtin_expect_with_probability(e & RECENT, RECENT, 0.5)) e = again;
      e &= RARE_WORD - 1;
      rare[slot] = e;
      *trail = i;
      trail = seen + e;
      const u64 b = known[e].b;
      put64le(s + i, known[e].a);
      put64le(s + i + 8, b);
      i += b >> 56;
      continue;
    }
    const unsigned source = e >> SOURCE & 3;
    const size_t len = e & ((1u << SOURCE) - 1);
    offset = source ? i - *trail : offset;
    *trail = i;
    if (source > 1) {
      if (!recents) return false;
      // Bring the table of recent places up to date only now. Reading back
      // bytes right after they were written would stall every event.
      for (const size_t j = event - events; entered < j; entered += 4) recents[recent(s + events[entered])] = events[entered];
      offset = i - recents[recent(s + i)];
    }
    if (len > stop - i || offset > i) return false;
    u8 *d = s + i;
    if (__builtin_expect(offset >= 16 && n - i >= 32, 1)) {
      // Most copies end within the first two steps.
      memcpy(d, d - offset, 16);
      memcpy(d + 16, d + 16 - offset, 16);
      for (size_t k = 32; k < len; k += 16) memcpy(d + k, d + k - offset, 16);
    } else if (offset < 16 && len + 16 <= n - i) repeat(d, offset, len);
    else for (size_t k = 0; k < len; ++k) d[k] = d[k - offset];
    i += len;
    trail = &text.nowhere;
  }
  if (recents) for (; entered < count; entered += 4) recents[recent(s + events[entered])] = events[entered];
  text.end = i;
  text.offset = offset;
  text.trail = trail;
  text.count = now;
  return true;
}

PMX_CLONES static bool write_plainly(u8 *s, size_t n, Text &text, u32 *events, size_t count, const Word *known, u32 *seen) {
  return write_words(s, n, text, events, count, known, seen, nullptr);
}
PMX_CLONES static bool write_recalling(u8 *s, size_t n, Text &text, u32 *events, size_t count, const Word *known, u32 *seen, u32 *recents) {
  return recents && write_words(s, n, text, events, count, known, seen, recents);
}

// Decodes events of some lanes, 'some' at a time, until one of them ends. Damaged
// data gives wrong events, but only of the kinds above. A mark in the top bit
// slides down with every shift, so counting the zeros above it once per load
// tells how many bits the events took.
template <unsigned N, unsigned some>
static inline __attribute__((always_inline)) void read_events(EventLane *lane, const u8 *base, const Event *codes,
                                                              const u64 *meaning, u32 *events, unsigned bits) {
  const size_t index = (1u << bits) - 1;
  constexpr unsigned most = some * (BITS + MAX_EXTRA);
  static_assert(most <= 56, "one load must hold these events");
  size_t bit[N], row[N];
  u32 *const first = events + lane[0].at;
  const size_t from = lane[0].at, apart = N > 1 ? lane[1].at - from : 0;
  for (unsigned i = 0; i < N; ++i) { bit[i] = lane[i].in.bit; row[i] = lane[i].row; }
  size_t j = 0;
  for (;;) {
    // Any event that starts before the end is safe to read.
    size_t stop = ~size_t(0);
    for (unsigned i = 0; i < N; ++i)
      stop = min(stop, min((lane[i].end - lane[i].at - j) / some, bit[i] > lane[i].in.end ? 0 : (lane[i].in.end - bit[i]) / most + 1));
    if (!stop) break;
    for (stop = j + stop * some; j < stop; j += some) {
#pragma GCC unroll 8
      for (unsigned i = 0; i < N; ++i) {
        u64 v = peek(base, bit[i]) | 1ull << 63;
        size_t r = row[i];
#pragma GCC unroll 2
        for (unsigned k = 0; k < some; ++k) {
          const u64 code = codes[r | (v & index)].v, m = meaning[code >> 6], extra = m >> 32;
          v >>= code & 63;
          first[i * apart + j + k] = u32(m) + (u32(v) & ((1u << (extra & 31)) - 1));
          v >>= extra & 63;
          r = m >> 40;
        }
        row[i] = r;
        bit[i] += __builtin_clzll(v);
      }
    }
  }
  for (unsigned i = 0; i < N; ++i) { lane[i].at += j; lane[i].in.bit = bit[i]; lane[i].row = row[i]; }
}
PMX_CLONES static void read_round(EventLane *lane, const u8 *base, const Event *codes, const u64 *meaning, u32 *events, unsigned bits) {
  read_events<EVENT_LANES, 2>(lane, base, codes, meaning, events, bits);
}
// Which bits of a number below 16 are set.
struct Places {
  u32 of[16][4] = {};
  u8 count[16] = {};
  constexpr Places() { for (unsigned v = 0; v < 16; ++v) for (unsigned i = 0; i < 4; ++i) if (v >> i & 1) of[v][count[v]++] = i; }
};
constexpr Places places;
// Lists the events that stand for new words. Fails if others are not known words.
static bool find_new(u32 *events, size_t count, u32 words, u32 *found, size_t &news) {
  size_t m = 0;
#if defined(__SSE2__)
  for (; count % 16; ++count) events[count] = COPY;
  const __m128i last = _mm_set1_epi32(int(words - 1)), fresh = _mm_set1_epi32(int(FRESH - 1)), index = _mm_set1_epi32(int(RARE_WORD - 1));
  __m128i wrong = _mm_setzero_si128();
  for (size_t j = 0; j < count; j += 16) {
    __m128i is_new[4];
    for (unsigned k = 0; k < 4; ++k) {
      // Copies are negative numbers.
      const __m128i e = _mm_loadu_si128((const __m128i *)(events + j + 4 * k));
      is_new[k] = _mm_cmpgt_epi32(e, fresh);
      const __m128i fine = _mm_or_si128(is_new[k], _mm_srai_epi32(_mm_or_si128(e, _mm_slli_epi32(e, 2)), 31));
      wrong = _mm_or_si128(wrong, _mm_andnot_si128(fine, _mm_cmpgt_epi32(_mm_and_si128(e, index), last)));
    }
    // How many there are is hard to foresee, so always store four places.
    for (unsigned k = 0; k < 4; ++k) {
      const unsigned mask = _mm_movemask_ps(_mm_castsi128_ps(is_new[k]));
      _mm_storeu_si128((__m128i *)(found + m), _mm_add_epi32(_mm_loadu_si128((const __m128i *)places.of[mask]), _mm_set1_epi32(int(j + 4 * k))));
      m += places.count[mask];
    }
  }
  news = m;
  return !_mm_movemask_epi8(wrong);
#else
  bool wrong = false;
  for (size_t j = 0; j < count; ++j) {
    const u32 e = events[j];
    found[m] = j;
    m += e >> 30 == 1;
    wrong |= e < RECENT && e % RARE_WORD >= words;
  }
  news = m;
  return !wrong;
#endif
}
// Decodes the spelling of all words. Each lane covers a part of every type's
// text and starts, like each type, as if a word had just ended.
PMX_CLONES static bool read_letters(const u8 *sizes, const u8 *stop, const size_t *type_end, const Model &model, const u8 *table, const Letter *entries, unsigned width, Format format, u8 *out) {
  // Where a letter's table is, by the letter before or, after an end mark, by the
  // type.
  struct Map { u32 table[256]; };
  vector<Map> maps(TYPES);
  for (unsigned t = 0; t < TYPES; ++t) if (type_end[t + 1] > type_end[t]) {
    for (unsigned c = 0; c < 256; ++c) maps[t].table[c] = u32(table[model.group[c]]) << width;
    maps[t].table[end_mark(t)] = u32(table[model.group[t]]) << width;
  }
  const size_t letters = type_end[TYPES];
  const unsigned lanes = lanes_for(letters);
  Cursor in[MAX_LANES];
  const u8 *base = sizes + format.sizes(lanes);
  if (!format.open(sizes, base, stop, lanes, in)) return false;
  struct Lane { size_t at, end, stop; const Map *map; unsigned type; u8 last; } lane[MAX_LANES] = {};
  for (unsigned k = 0; k < lanes; ++k) {
    const size_t at = letters * k / lanes;
    lane[k] = {at, letters * (k + 1) / lanes, at, maps.data(), 0, 0};
  }
  auto some = [&](unsigned k, size_t letters) __attribute__((always_inline)) {
    Lane &l = lane[k];
    size_t bit = in[k].bit;
    if (bit > in[k].end) return false;
    const Map &map = *l.map;
    u64 v = peek(base, bit);
    u8 *to = out + l.at;
    unsigned last = l.last;
#pragma GCC unroll 5
    for (size_t t = 0; t < letters; ++t) {
      const unsigned e = entries[map.table[last] | (v & ((1u << width) - 1))].v;
      v >>= e & 63;
      bit += u8(e);
      to[t] = last = e >> 8;
    }
    in[k].bit = bit;
    l.at += letters;
    l.last = last;
    return true;
  };
  for (;;) {
    // One load holds five letters. Run until some lane gets to another type.
    size_t rounds = letters, active = 0;
    for (unsigned k = 0; k < lanes; ++k) {
      Lane &l = lane[k];
      if (l.at == l.end) continue;
      ++active;
      if (l.at == l.stop) {
        while (type_end[l.type + 1] <= l.at) ++l.type;
        l.stop = min(l.end, type_end[l.type + 1]);
        l.map = &maps[l.type];
        l.last = end_mark(l.type);
      }
      rounds = min(rounds, (l.stop - l.at) / 5);
    }
    if (!active) break;
    if (lanes > 1 && active == lanes && rounds) {
      u8 *to[MAX_LANES], last[MAX_LANES];
      const Map *map[MAX_LANES];
      for (unsigned k = 0; k < lanes; ++k) { to[k] = out + lane[k].at; last[k] = lane[k].last; map[k] = lane[k].map; }
      auto table_of = [&](unsigned k, unsigned a) __attribute__((always_inline)) { return entries + map[k]->table[a]; };
      const auto find = [&](unsigned k, unsigned before, u64 bits) __attribute__((always_inline)) { return table_of(k, before)[bits & ((1u << width) - 1)]; };
      if (!(lanes == 4 ? read_fives<4>(base, in, rounds, to, last, find) : read_fives<8>(base, in, rounds, to, last, find))) return false;
      for (unsigned k = 0; k < lanes; ++k) { lane[k].at = to[k] - out; lane[k].last = last[k]; }
    } else for (unsigned k = 0; k < lanes; ++k) {
      const size_t left = lane[k].stop - lane[k].at;
      if (left && (left < 5 || active < lanes || lanes == 1) && !some(k, min<size_t>(left, 5))) return false;
    }
  }
  for (unsigned k = 0; k < lanes; ++k) if (!in[k].done(base)) return false;
  return true;
}
PMX_CLONES static bool decode(Bytes &in, size_t n, Bytes &out, DecodeWorkspace &work) {
  const Format format(n);
  const size_t header = FIELDS * format.width();
  if (n < MIN_FRAME || !format.restore(in) || in.size() < header + HEAD + ZEROS) return false;
  const u8 *base = in.data(), *end = base + in.size() - ZEROS;
  const size_t count = format.get(base, 0), tail = format.get(base, 1), lanes_at = format.get(base, 2);
  const unsigned width = code_bits(count);
  if (!count || count > n / 4 * 3 || tail > TAIL || lanes_at < header + HEAD + tail ||
      lanes_at > size_t(end - base)) return false;
  Reader r{base + header + HEAD + tail, base + lanes_at};

  u8 table[CONTEXTS], char_table[MAX_GROUPS], use_table[TYPES];
  vector<Event> &entries = work.entries;
  vector<Letter> &small = work.small;
  u32 first[TYPES + 1] = {};
  for (unsigned t = 0; t < TYPES; ++t) {
    u32 v;
    if (!r.get(17, v)) return false;
    first[t + 1] = first[t] + v;
  }
  const size_t words = first[TYPES];
  if (words > count || words > MAX_WORDS) return false;
  if (!read_tables(r, TYPES, USE_CLASSES, nullptr, use_table, small, format.brief)) return false;
  vector<u8> &use = work.use, &group = work.group;
  use.resize(words);
  group.resize(words);
  for (unsigned t = 0; t < TYPES; ++t) {
    u8 *to = use.data() + first[t];
    if (!r.symbols(&small[size_t(use_table[t]) << BITS], first[t + 1] - first[t], [&](size_t k, unsigned q) { to[k] = q; })) return false;
  }
  Layout::mark_common(use.data(), words, group.data());
  if (!read_tables(r, TYPES, GROUPS, nullptr, use_table, small, format.brief)) return false;
  vector<u32> &position = work.position;
  position.resize(words + 1);
  for (unsigned t = 0; t < TYPES; ++t) {
    // Which words have a group of their own is hard to foresee.
    u32 *learned = position.data();
    size_t m = 0;
    for (u32 j = first[t]; j < first[t + 1]; ++j) {
      learned[m] = j;
      m += group[j] && use[j] >= LEARN;
      group[j] = !group[j] ? 0 : use[j] ? 1 + GROUPS + t : ALL_GROUPS;
    }
    if (!r.symbols(&small[size_t(use_table[t]) << BITS], m, [&](size_t k, unsigned g) { group[learned[k]] = 1 + g; })) return false;
  }
  u32 recalls, usual[USUALS] = {}, usuals;
  if (!r.get(7, usuals) || usuals > USUALS) return false;
  for (unsigned k = 0; k < usuals; ++k)
    if (!r.get(LENGTH_BITS + 2, usual[k]) || usual[k] >= SOURCES << LENGTH_BITS || (usual[k] & MAX_MATCH) < MIN_MATCH) return false;
  Layout layout;
  if (!layout.build(use.data(), group.data(), words, usuals)) return false;
  const unsigned symbols = layout.symbols;
  u8 context[SYMBOLS];
  {
    u32 bits;
    u8 share[SYMBOLS] = {};
    vector<u8> kind(symbols);
    if (!r.get(3, bits) || bits > SHARED_BITS || !read_lengths(r, kind)) return false;
    for (unsigned i = 0; i < symbols; ++i) if (kind[i] > 1) {
      u32 v;
      if (kind[i] > 2 || !r.get(bits, v)) return false;
      share[i] = v;
    }
    const unsigned contexts = number_contexts(kind.data(), share, symbols, bits, context);
    if (!contexts || !r.get(ROUNDS_BITS, recalls) || !read_tables(width, r, contexts, symbols, nullptr, table, entries, format.brief)) return false;
  }
  const unsigned spelling = code_bits(size_t(words) * LETTERS);
  // Words are stored by rank so that common ones share cache lines. position[]
  // finds the word of each first use.
  Model model;
  if (!read_model(r, model) || !read_tables(spelling, r, model.groups, 256, nullptr, char_table, small, format.brief)) return false;
  vector<Word> &dictionary = work.dictionary;
  dictionary.resize(words);
  size_t spelled_end[TYPES + 1] = {};
  for (unsigned t = 0; t < TYPES; ++t) {
    u32 k, low;
    if (!r.get(5, k) || k > 24 || !r.get(k, low)) return false;
    spelled_end[t + 1] = spelled_end[t] + (1u << k | low) - 1;
  }
  const size_t letters = spelled_end[TYPES];
  if (letters > words * (MAX_WORD + 1) || base + lanes_at < r.p) return false;
  u8 *spelled = work.letters.reserve(letters + 16);
  if (!read_letters(r.p + (r.shift != 0), base + lanes_at, spelled_end, model, char_table, small.data(), spelling, format, spelled)) return false;
  memset(spelled + letters, 0, 16);
  for (unsigned t = 0; t < TYPES; ++t) {
    const unsigned spaced = t < OTHER && (t & 1);
    const u64 stop = end_mark(t) * 0x0101010101010101ull;
    const u8 *q = spelled + spelled_end[t];
    for (u32 j = first[t]; j < first[t + 1]; ++j) {
      // Find the end mark, which lies within sixteen bytes.
      u64 a = get64le(q), b = get64le(q + 8);
      auto mark = [&](u64 x) { x ^= stop; return (x - 0x0101010101010101ull) & ~x & 0x8080808080808080ull; };
      const u64 x = mark(a), y = mark(b);
      if (!(x | y)) return false;
      const unsigned size = x ? __builtin_ctzll(x) / 8 : 8 + __builtin_ctzll(y) / 8, len = size + spaced;
      if (!size || len > MAX_WORD) return false;
      q += size + 1;
      if (q > spelled + spelled_end[t + 1]) return false;
      if (size < 8) { a &= (1ull << 8 * size) - 1; b = 0; }
      else b &= (1ull << 8 * (size - 8)) - 1;
      if (spaced) { b = b << 8 | a >> 56; a = a << 8 | ' '; }
      const u32 at = layout.at[group[j]][use[j]]++;
      position[j] = at | (group[j] && group[j] < ALL_GROUPS ? RARE_WORD : 0);
      dictionary[at] = {a, b | u64(len) << 56};
    }
    if (q != spelled + spelled_end[t + 1]) return false;
  }

  u64 meaning[SYMBOLS] = {};
  size_t starts[SYMBOLS];
  for (unsigned i = 0; i < symbols; ++i) starts[i] = size_t(table[context[i]]) << width;
  for (unsigned i = 0; i < layout.direct; ++i) {
    const unsigned slot = i % MATCH_SLOTS, m = (slot + 1) / 2;
    if (i >= USUAL) meaning[i] = pack_meaning(COPY | (usual[i - USUAL] >> LENGTH_BITS) << SOURCE | (usual[i - USUAL] & MAX_MATCH), 0, starts[i]);
    else if (i >= AGAIN) meaning[i] = pack_meaning(RECENT | RARE_WORD | 1u << (i - AGAIN), i - AGAIN, starts[i]);
    else if (i >= NEW) meaning[i] = pack_meaning(FRESH | (i - NEW), 0, starts[i]);
    else meaning[i] = pack_meaning(COPY | (i / MATCH_SLOTS) << SOURCE | ((m ? (2 + ((slot + 1) & 1)) << (m - 1) : 1) - 1 + MIN_MATCH),
                                   m > 1 ? m - 1 : 0, starts[i]);
  }
  for (unsigned g = 0; g < ALL_GROUPS; ++g)
    for (unsigned i = layout.first[g], b = 0; i < layout.first[g + 1]; ++i, ++b)
      meaning[i] = pack_meaning((layout.start[g] + (g ? (4u << b) - 4 : b)) | (g ? RARE_WORD : 0), g ? b + 2 : 0, starts[i]);
  // Independent cursors turn symbols into dictionary positions.
  const unsigned lanes = count < 4096 ? 1 : EVENT_LANES;
  const u8 *sizes = base + lanes_at, *streams = sizes + format.sizes(lanes);
  Cursor cursor[EVENT_LANES];
  EventLane lane[EVENT_LANES];
  if (!format.open(sizes, streams, end, lanes, cursor)) return false;
  u32 *events = work.events.reserve(ROUND + 16), *found = work.found.reserve(ROUND + 16), fresh[TYPES];
  memcpy(fresh, first, sizeof(fresh));
  work.seen.assign(words, 0);
  work.recent.assign(1u << RECENT_BITS, 0);
  out.resize(n);
  u8 *s = out.data();
  memcpy(s, base + header, HEAD);
  Text text{HEAD, HEAD, &text.nowhere, 0, {}, 0};
  for (size_t from = 0; from < count; from += ROUND) {
    const size_t some = min(count - from, ROUND);
    for (unsigned k = 0; k < lanes; ++k)
      lane[k] = {cursor[k], min(k * TURN, some), lanes == 1 ? some : min((k + 1) * TURN, some), size_t(table[0]) << width};
    if (some == ROUND) read_round(lane, streams, entries.data(), meaning, events, width);
    for (unsigned k = 0; k < lanes; ++k) {
      read_events<1, 1>(lane + k, streams, entries.data(), meaning, events, width);
      if (lane[k].at < lane[k].end) return false;
      cursor[k] = lane[k].in;
    }
    // Fill in new words ahead of time. Where they are is hard to predict, so a
    // branch for them in the main loop would cost more than this whole pass.
    size_t news = 0;
    if (!find_new(events, some, words, found, news)) return false;
    for (size_t k = 0; k < news; ++k) {
      u32 &e = events[found[k]];
      const unsigned t = e & (FRESH - 1);
      if (fresh[t] == first[t + 1]) return false;
      e = position[fresh[t]++];
    }
    u32 *const seen = work.seen.data();
    if (!(from / ROUND < recalls ? write_recalling(s, n, text, events, some, dictionary.data(), seen, work.recent.data())
                                 : write_plainly(s, n, text, events, some, dictionary.data(), seen))) return false;
  }
  for (unsigned k = 0; k < lanes; ++k) if (!cursor[k].done(streams)) return false;
  const size_t i = text.end;
  if (n - i != tail) return false;
  memcpy(s + i, base + header + HEAD, tail);
  return true;
}

// Peak bytes beyond the input, the output and the scratch buffer.
static u64 encode_workspace(u64 n) {
  u64 words = min<u64>(n, MAX_WORDS), index = min<u64>(2 * n, 1u << MAX_INDEX_BITS);
  return n / 8 + n / 4 + 4 * index + words * (sizeof(Slot) + 4 * (MAX_WORD + 1) + 7 + 2 * sizeof(u32)) + min<u64>(n / 36, MAX_WORDS) * 4 * NEAR + (12u << 20);
}
// Peak bytes beyond the input and output buffers.
static u64 decode_workspace(u64 n) {
  return min<u64>(n, MAX_WORDS) * (sizeof(Word) + MAX_WORD + 1 + 10) + (4u << 20);
}
} // namespace words
