// Match codec for binary frames (method RUNS).
//
// Each run copies some literals and then a match. One joint symbol holds the
// magnitude of the distance and both short lengths, in the context of whether
// the previous match repeated its distance. Matches must be cheaper than coding
// their bytes as literals would be, judging by the frame's own byte entropy.
//
// All literals are one stream, coded in the context of the byte before in
// it. Where a run ends that is not the byte before in the frame, but it says about
// as much, and as nothing depends on decoded
// matches, four lanes of the stream can be decoded at once.
namespace runs {
using pmx::Buffer;
using words::BITS; using words::Code; using words::Entry; using words::Letter; using words::Reader; using words::Writer;
using words::log2_floor; using words::fixed_log; using words::Model; using words::Format; using words::ZEROS;
constexpr size_t FIELDS = 3, MIN_FRAME = 256;
// All tables fit in a second-level cache.
constexpr unsigned WINDOW_BITS = 22, LONG_BITS = 17, SHORT_BITS = 14;
constexpr u32 WINDOW = 1u << WINDOW_BITS;
constexpr unsigned SYMBOLS = 64 * (WINDOW_BITS + 1), LANES = 4, CELLS = 1 << 16;
// With this many runs, commands get longer codes and more lanes, and both
// commands and first literals get more contexts.
constexpr unsigned MIN_FINE = 8192, FINE_BITS = 12, FINE = 2, FILTERED = 4, COMMON = 8;
// From this many on, there is more than one lane.
constexpr unsigned MIN_SEVERAL = 512;
static_assert(MIN_SEVERAL <= MIN_FINE, "fine commands come in several lanes");
constexpr unsigned GROUP_SIZE = 4096;  // least literals per table on average

// A match at position at. Literals reach back to the end of the previous one,
// and distance 0 repeats the previous distance.
struct Run { u32 at, length, distance, symbol; };
struct Workspace {
  Buffer<u32> table, counts;
  vector<Letter> small;
  vector<Entry> entries;
  Buffer<u8> layout;
  Buffer<Code> codes;
  words::Rows rows;
};
// Eight classes of lengths, by the number of low bits sent. The last class
// escapes to an explicit bit count.
struct Classes {
  u8 of[64] = {}, bits[8] = {};
  u32 base[8] = {}, escape = 0;
  constexpr Classes(u32 from, const u8 (&widths)[7]) {
    for (unsigned c = 0; c < 7; ++c) {
      base[c] = from;
      bits[c] = widths[c];
      for (u32 k = 0; k < 1u << widths[c]; ++k) of[from++] = c;
    }
    base[7] = escape = from;
    while (from < 64) of[from++] = 7;
  }
  unsigned operator()(u32 v) const { return of[min(v, 63u)]; }
};
constexpr Classes literal_classes(0, {0, 0, 0, 0, 1, 2, 5}), match_classes(4, {0, 0, 0, 1, 2, 3, 5});
static_assert(literal_classes.escape < 64 && match_classes.escape < 64, "classes must fit the table");
// Raw bits after each symbol: lengths, then the distance below its top bit.
struct ExtraBits {
  u8 of[SYMBOLS];
  ExtraBits() {
    for (unsigned i = 0; i < SYMBOLS; ++i)
      of[i] = literal_classes.bits[i >> 3 & 7] + match_classes.bits[i & 7] + (i >= 128 ? (i >> 6) - 1 : 0);
  }
};
static const ExtraBits extra_bits;
// The context of a command: the previous match repeated its distance and, if
// fine, its length class.
struct Context {
  unsigned shift, mask;
  explicit Context(bool fine) : shift(fine ? 3 : 0), mask(fine ? 7 : 0) {}
  unsigned count() const { return 2u << shift; }
  unsigned operator()(bool repeat, unsigned match_class) const { return repeat << shift | (match_class & mask); }
};
// Short frames mostly do without codes of their own. These are made from how often
// each distance, number of literals and length occurs, as if they were independent,
// which came from thousands of small files of all kinds. There is one for commands
// after each kind of match.
struct Common {
  u8 len[2 * SYMBOLS];
  Common() {
    static constexpr u16 distance[2][WINDOW_BITS + 1] = {{59, 17, 4, 14, 45, 80, 129, 141, 135, 126, 100, 72, 44, 23, 10, 1, 1, 1, 1, 1, 1, 1, 1},
                                                         {460, 15, 15, 15, 30, 50, 86, 75, 62, 65, 49, 36, 23, 11, 7, 1, 1, 1, 1, 1, 1, 1, 1}};
    static constexpr u16 literal[2][8] = {{357, 143, 93, 62, 95, 104, 127, 20}, {153, 392, 129, 53, 86, 86, 72, 29}};
    static constexpr u16 match[2][8] = {{233, 140, 100, 139, 160, 123, 88, 16}, {196, 104, 98, 138, 172, 162, 107, 23}};
    for (unsigned c = 0; c < 2; ++c) {
      u32 count[SYMBOLS];
      for (unsigned i = 0; i < SYMBOLS; ++i) count[i] = distance[c][i >> 6] * literal[c][i >> 3 & 7] * match[c][i & 7];
      words::huffman<BITS>(count, SYMBOLS, len + c * SYMBOLS);
    }
  }
  // Whether these are hardly worse for a frame than its own are likely to be, which
  // take some five bits for each symbol, and time to read.
  // Goes by the commands, as most symbols do not occur.
  bool suit(const u32 *count, const Run *runs, size_t n) const {
    u64 bits = 0, own = 0, total[2] = {}, used = 0;
    u32 shares = 0;
    for (const Run *r = runs; r < runs + n; ++r) {
      const u32 times = count[r->symbol];
      bits += len[r->symbol];
      ++total[r->symbol >= SYMBOLS];
      own -= log2_fp(times);
      // Each symbol in use counts as one in all.
      shares += (1u << 16) / times;
    }
    used = (shares + (1u << 15)) >> 16;
    for (u64 t : total) own += t * log2_fp(t);
    return bits * 100 <= ((own >> 16) + 5 * used) * 112;
  }
};
static const Common &common() {
  static const Common made;
  return made;
}
static const Code *common_codes() {
  static const auto made = [] {
    vector<Code> codes(2 * SYMBOLS);
    for (unsigned c = 0; c < 2; ++c) words::canonical<BITS>(common().len + c * SYMBOLS, SYMBOLS, extra_bits.of, &codes[c * SYMBOLS]);
    return codes;
  }();
  return made.data();
}
static const Entry *common_entries() {
  static const auto made = [] {
    vector<Entry> entries(2 << BITS);
    for (unsigned c = 0; c < 2; ++c) words::lookup<BITS>(common().len + c * SYMBOLS, SYMBOLS, extra_bits.of, &entries[c << BITS]);
    return entries;
  }();
  return made.data();
}
static inline u32 magnitude(u32 distance) { return distance ? 1 + log2_floor(distance) : 0; }
// Samples of noise have about 7.955 bits by this, as they are not long.
constexpr size_t BRISK = 1 << 18;
constexpr double NOISE = 7.94;
// Byte entropy of a sample, in bits.
static double sampled_entropy(const u8 *s, size_t n, size_t width = 64) {
  constexpr size_t windows = 64;
  u32 h[256] = {};
  if (n <= windows * width) for (size_t i = 0; i < n; ++i) ++h[s[i]];
  else for (size_t w = 0; w < windows; ++w)
    for (size_t i = 0, at = (n - width) * w / (windows - 1); i < width; ++i) ++h[s[at + i]];
  size_t total = min(n, windows * width);
  return double(cost_bits(h, total, 256)) / (65536.0 * total);
}
// Whether there is next to nothing to gain from codes for bytes. What a brief look
// leaves open gets a longer one, where n bytes of noise have about 8 - 184 / n bits.
static bool noise(const u8 *s, size_t n) {
  const double brief = sampled_entropy(s, n);
  if (brief > NOISE || brief < NOISE - 0.07 || n <= 1 << 13) return brief > NOISE;
  return sampled_entropy(s, n, 1024) > 8 - 0.04 - 184.0 / min<size_t>(n, 1 << 16);
}
// Every run takes at least four bytes that need no cell.
static u64 scratch_bytes(u64 n) { return n / 4 * sizeof(Run) + n + 256; }

// ---------------- parser ----------------
// Greedy search with a table of eight-byte strings and one of shorter strings.
struct Parse { size_t runs, literals; };
PMX_CLONES static Parse parse(const u8 *s, size_t n, Run *runs, Workspace &work) {
  const unsigned bits = 32 - __builtin_clz(unsigned(n - 1));
  const unsigned long_bits = min(bits, LONG_BITS), short_bits = min(bits, SHORT_BITS);
  u32 *longs = work.table.reserve((1u << long_bits) + (1u << short_bits)), *shorts = longs + (1u << long_bits);
  memset(longs, 0, sizeof(u32) * ((1u << long_bits) + (1u << short_bits)));
  // A match at a distance of k bits costs about k + 8 bits. least[k] is the
  // shortest one worth taking. The less a byte holds, the longer the short
  // strings must be to be worth finding.
  const double literal = max(sampled_entropy(s, n), 0.1);
  const unsigned width = min(8.0, max(5.0, ceil(20 / literal))), drop = 64 - 8 * width;
  u8 least[WINDOW_BITS];
  for (unsigned k = 0; k < WINDOW_BITS; ++k) least[k] = min(255.0, max(4.0, ceil((k + 8) / literal)));
  const int price = int(16 * literal);
  constexpr u64 K = 0x9e3779b97f4a7c15ull;
  auto long_slot = [=](u64 x) -> u32 & { return longs[x * K >> (64 - long_bits)]; };
  auto short_slot = [=](u64 x) -> u32 & { return shorts[(x << drop) * K >> (64 - short_bits)]; };
  auto near = [](size_t i, size_t j) { return i - j - 1 < WINDOW - 1; };
  auto match = [&](size_t j, size_t i) {  // four bytes are known to match
    size_t len = 4;
    while (i + len + 8 <= n) {
      u64 diff = get64le(s + j + len) ^ get64le(s + i + len);
      if (diff) return len + __builtin_ctzll(diff) / 8;
      len += 8;
    }
    while (i + len < n && s[j + len] == s[i + len]) ++len;
    return len;
  };
  size_t anchor = 0, previous = 0, rejected = 0, literals = 0;
  Run *end = runs;
  for (size_t i = 1; i + 12 < n;) {
    u64 x = get64le(s + i);
    u32 &ls = long_slot(x), &ss = short_slot(x);
    size_t j = ls, k = ss, at = i, len, d;
    ls = ss = i;
    // Look for the previous distance one byte ahead or, right after a match, two
    // bytes ahead, as in tables whose rows differ in a short field.
    const u64 differ = x ^ get64le(s + i - previous);
    const bool one = !u32(differ >> 8), two = i == anchor && !(differ >> 16);
    const bool repeat = previous && (one | two);
    if (repeat) {
      at = i + 2 - one;
      d = previous;
      len = match(at - d, at);
    } else {
      if (get64le(s + j) != x || !near(i, j)) {
        if (get32le(s + k) != u32(x) || !near(i, k)) {
          i += 1 + min<size_t>((i - anchor) >> 6, 31);
          continue;
        }
        // Before taking a short match, look for a long one a byte later.
        u64 y = get64le(s + i + 1);
        u32 &next = long_slot(y);
        j = next;
        next = i + 1;
        if (get64le(s + j) == y && near(i + 1, j)) at = i + 1;
        else j = k;
      }
      d = at - j;
      len = match(j, at);
      const size_t mismatch = at + len;
      while (at > anchor && at > d && s[at - 1] == s[at - 1 - d]) { --at; ++len; }
      // After a short one, a match that starts a little later may be worth more.
      if (const size_t q = i + 2; len < 16) {
        const u64 y = get64le(s + q);
        u32 &slot = long_slot(y);
        const size_t c = slot;
        slot = q;
        if (const size_t e = q - c; get64le(s + c) == y && e != d && near(q, c)) {
          size_t to = q, size = match(c, q);
          while (to > anchor && to > e && s[to - 1] == s[to - 1 - e]) { --to; ++size; }
          if (int(size - len) * price > 16 * (int(log2_floor(e)) - int(log2_floor(d))) + int(max(to, at) - at) * price) { at = to; len = size; d = e; }
        }
      }
      if (len < least[log2_floor(d)]) {
        // A better match must cross the mismatch. Resume at the first string
        // that does, since matches also extend backwards.
        // Data full of matches not worth taking is searched less and less.
        size_t step = 1 + min<size_t>((i - anchor) >> 6, 31) + min<size_t>(++rejected >> 1, 31);
        i = max(i + step, mismatch - min<size_t>(mismatch, 7));
        continue;
      }
    }
    *end++ = {u32(at), u32(len), d == previous ? 0 : u32(d), 0};
    previous = d;
    literals += at - anchor;
    size_t stop = at + len;
    if (!repeat && stop + 12 < n) {
      for (size_t q : {at + 2, stop - 2}) {
        u64 y = get64le(s + q);
        long_slot(y) = short_slot(y) = q;
      }
      short_slot(get64le(s + stop - 1)) = stop - 1;
      for (size_t q = at + 1; q + 2 < stop; q += 4) long_slot(get64le(s + q)) = q;
    }
    i = anchor = stop;
    rejected = 0;
  }
  return {size_t(end - runs), literals + n - anchor};
}

// Finds the parse that costs least by a simple estimate, one segment at a time.
// Going back from the end, the best way to go on from every place is known, and
// with it the distance of its next match, which is cheap to repeat. Hardly ever
// does a longer match lead to a place from where the end costs more, so only the
// whole of a match is of interest. Position holds any place in the frame.
template<class Position>
PMX_CLONES static Parse parse_carefully(const u8 *s, size_t n, Run *runs, size_t known, Workspace &work) {
  // Costs are in 1/16 bit.
  constexpr size_t LONG = 6, MANY = 9, SEGMENT = 1 << 18, GIANT = 256, EDGE = 48;
  const unsigned bits = 32 - __builtin_clz(unsigned(n - 1));
  const unsigned long_bits = sizeof(Position) == 2 ? 13 : min(bits - 2, 16u), short_bits = sizeof(Position) == 2 ? 13 : min(bits - 3, 14u);
  struct Step { u32 cost; Position length, distance; };  // no length: a literal, and the distance of the next match
  struct Found { Position last, longer; };               // the last places with the same four and eight bytes
  const size_t segment = min(n, SEGMENT), slots = (size_t(1) << long_bits) + (size_t(1) << short_bits);
  u32 *space = work.table.reserve((segment + 1) * sizeof(Step) / 4 + (segment + 1) * sizeof(Found) / 4 + slots * sizeof(Position) / 4 + 1);
  Step *steps = (Step *)space;
  Found *founds = (Found *)(steps + segment + 1);
  Position *shorts = (Position *)(founds + segment + 1), *longs = shorts + (size_t(1) << short_bits);
  memset(shorts, 0, slots * sizeof(Position));
  // The matches of the earlier parse are worth trying, too.
  const vector<Run> earlier(runs, runs + known);
  // What is left as literals by an earlier parse, if there is one, tells better
  // than all bytes do what a literal costs.
  u32 left[256] = {};
  // And how often its matches had each magnitude of distance and class of length
  // tells what a match costs.
  u32 used[WINDOW_BITS + 1][8] = {};
  for (size_t k = 0, at = 0; k < known; ++k) {
    for (; at < runs[k].at; ++at) ++left[s[at]];
    at += runs[k].length;
    ++used[magnitude(runs[k].distance)][match_classes(runs[k].length)];
  }
  // Eight bytes can be read at any place before this.
  const size_t stop = n - 8;
  Run *end = runs;
  size_t anchor = 0, previous = 0, literals = 0;
  size_t beyond = 0;  // the earlier matches that begin in this segment
  vector<u32> whole(known);
  for (size_t k = 0, d = 0; k < known; ++k) whole[k] = d = earlier[k].distance ? earlier[k].distance : d;
  for (size_t from = 0; from < n; from += segment) {
    const size_t to = min(n, from + segment), last = max(from, min(to, stop));
    u32 count[256] = {}, literal[256];
    for (size_t i = from; i < to; i += 8) ++count[s[i]];  // a sample
    u64 sum = 0;
    for (unsigned c = 0; c < 256; ++c) sum += count[c] += 8 * left[c];  // which outweighs the rest
    const int all = fixed_log(sum);
    for (unsigned c = 0; c < 256; ++c) literal[c] = count[c] ? max(16, min(144, (all - fixed_log(count[c])) * 15 / 256)) : 144;
    u32 price[WINDOW_BITS + 1][8], matches = 0;
    for (auto &row : used) for (u32 c : row) matches += c;
    const int of_all = fixed_log(16 * matches + 16 * 256);
    for (unsigned k = 0; k <= WINDOW_BITS; ++k) for (unsigned c = 0; c < 8; ++c) {
      const unsigned usual = k ? 2 : 4;  // in 1/256 of the matches
      price[k][c] = 32 + 16 * (match_classes.bits[c] + (k ? k - 1 : 0)) + max(0, of_all - fixed_log(16 * used[k][c] + usual * 256 / 16)) / 16;
    }
    // Deep inside a giant match, such as one of zeros, nothing is better than going
    // on with it, and that costs the same from everywhere.
    const auto inside = [&](size_t k) __attribute__((always_inline)) {
      const size_t at = max<size_t>(earlier[k].at, from), stop = min<size_t>(earlier[k].at + earlier[k].length, last);
      return stop < at + GIANT ? pair<size_t, size_t>(n, n) : pair<size_t, size_t>(at + EDGE, stop - EDGE);
    };
    size_t first = beyond ? beyond - 1 : 0;  // the one before may go on in this segment
    while (beyond < known && earlier[beyond].at < to) ++beyond;
    Found *const found = founds - from;
    pair<size_t, size_t> skip = {n, n};
    const auto look = [&] { for (skip = {n, n}; first < beyond && skip.first == n; ++first) skip = inside(first); };
    look();
    for (size_t i = from; i < last; ++i) {
      if (__builtin_expect(i == skip.first, 0)) { i = skip.second; look(); }
      const u64 x = get64le(s + i);
      Position &a = shorts[u32(x) * 2654435761u >> (32 - short_bits)], &b = longs[x * 0x9e3779b97f4a7c15ull >> (64 - long_bits)];
      found[i] = {a, b};
      a = b = i;
    }
    Step *const best = steps - from;
    best[to] = {0, 0, 0};
    for (size_t i = to; i > last; --i) best[i - 1] = {best[i].cost + literal[s[i - 1]], 0, 0};
    // A match costs as much as its class of lengths, from any place up to where it
    // ends: the one found last, and the one that the earlier parse took.
    struct Match { size_t end, distance; u32 after; const u32 *price; };
    const auto ending = [&](size_t at, size_t d) __attribute__((always_inline)) {
      return Match{at, d, best[at].cost, price[best[at].distance == d ? 0 : magnitude(d)]};
    };
    Match match = {}, other = {};
    size_t begin = to;  // the first place from which the match holds
    // How far back the strings that end before these places are the same.
    const auto back = [&](size_t i, size_t d) __attribute__((always_inline)) {
      const size_t least = max(from, d);
      while (i >= least + 8) {
        const u64 differ = get64le(s + i - 8) ^ get64le(s + i - 8 - d);
        if (differ) return i - __builtin_clzll(differ) / 8;
        i -= 8;
      }
      while (i > least && s[i - 1] == s[i - 1 - d]) --i;
      return i;
    };
    // The other one is of use between these places.
    size_t other_from = to, other_to = 0, e = beyond;
    const auto enter = [&](size_t i) __attribute__((always_inline)) {
      if (!e) { other_from = other_to = 0; return; }
      const Run &r = earlier[e - 1];
      const size_t stop = min<size_t>(r.at + r.length, to);
      if (i >= stop) { other_from = stop; other_to = 0; return; }  // between two of them
      other = ending(stop, whole[--e]);
      other_from = r.at;
      other_to = stop < 4 ? 0 : stop - 3;
      skip = inside(e);
    };
    u32 cost = best[last].cost, next = best[last].distance;
    skip = {n, n};
    for (size_t i = last; i-- > from;) {
      u32 length = 0;
      cost += literal[s[i]];
      const auto take = [&](const Match &m) __attribute__((always_inline)) {
        const u32 len = m.end - i, all = m.after + m.price[match_classes(len)];
        const bool better = all < cost;
        cost = better ? all : cost;
        length = better ? len : length;
        next = better ? m.distance : next;
      };
      // Goes on to the earlier match before, which ends at this place or further on.
      if (i < other_from) enter(i);
      if (__builtin_expect(i + 1 == skip.second, 0)) {
        const u32 all = other.after + other.price[match_classes(other.end - i)];
        for (; i >= skip.first; --i) best[i] = {all, Position(other.end - i), Position(other.distance)};
        cost = all;
        next = other.distance;
        begin = to;
        ++i;
        continue;
      }
      if (i < other_to) take(other);
      size_t longest = 0;
      if (i >= begin) {
        take(match);
        longest = match.end - i;
      } else begin = to;
      if (longest < LONG) {
        const u32 x = get32le(s + i);
        longest = max<size_t>(longest, 3);
        auto attempt = [&](size_t j) __attribute__((always_inline)) {
          if (i + longest >= to) return;
          // Whether there is a longer match is hard to foresee, so ask only once.
          if (((get32le(s + j) ^ x) | (get32le(s + j + longest - 3) ^ get32le(s + i + longest - 3)) | u32(j == i)) != 0 || i - j >= WINDOW) return;
          size_t len = 4;
          for (;; len += 8) {
            if (i + len > last) { while (i + len < to && s[j + len] == s[i + len]) ++len; break; }
            const u64 differ = get64le(s + j + len) ^ get64le(s + i + len);
            if (differ) { len += __builtin_ctzll(differ) / 8; break; }
          }
          len = min(len, to - i);
          if (len <= longest) return;
          longest = len;
          match = ending(i + len, i - j);
          begin = 0;  // not known yet
          take(match);
        };
        attempt(found[i].longer);
        attempt(found[i].last);
        if (!begin) begin = back(i, match.distance);
      }
      best[i] = {cost, Position(length), Position(next)};
      if (longest < LONG) continue;
      // Inside of a match there is nothing to look for.
      const bool both = i <= other_to;
      size_t until = max({begin, other_from, both ? 0 : other_to});
      if (skip.second <= i) until = max(until, skip.second);
      // From where on a match up to this end is in the same class as from i.
      const auto least_of_class = [](size_t end, size_t i) __attribute__((always_inline)) {
        const unsigned c = match_classes(end - i);
        return c == 7 ? 0 : end + 1 - min<size_t>(end + 1, match_classes.base[c + 1]);
      };
      const auto inner = [&, m = match, o = other, until, at = i](bool both) __attribute__((always_inline)) {
        u32 least = cost, d = next;
        size_t i = at;
        const size_t near = both ? min(m.end, o.end) : m.end, same = near - min<size_t>(near, MANY);
        while (i > until) {
          --i;
          u32 all = m.after + m.price[match_classes(m.end - i)], length = m.end - i, distance = m.distance;
          if (both) {
            const u32 other = o.after + o.price[match_classes(o.end - i)];
            length = other <= all ? o.end - i : length;
            distance = other <= all ? o.distance : distance;
            all = min(all, other);
          }
          least += literal[s[i]];
          length = all < least ? length : 0;
          d = all < least ? distance : d;
          least = min(all, least);
          best[i] = {least, Position(length), Position(d)};
          // All lengths of a class cost the same, so once the match is taken it goes on.
          if (i > same || !length) continue;
          size_t stop = max(until, least_of_class(m.end, i));
          if (both) stop = max(stop, least_of_class(o.end, i));
          for (; i > stop; best[i] = {least, Position(length), Position(d)}) --i, ++length;
        }
        cost = least;
        next = d;
        return i;
      };
      i = both ? inner(true) : inner(false);
    }
    for (size_t i = from; i < to;) {
      const Step &step = best[i];
      if (!step.length) { ++i; continue; }
      *end++ = {u32(i), step.length, step.distance == previous ? 0u : step.distance, 0};
      ++used[magnitude(end[-1].distance)][match_classes(step.length)];
      previous = step.distance;
      literals += i - anchor;
      i = anchor = i + step.length;
    }
  }
  return {size_t(end - runs), literals + n - anchor};
}

// A parse for frames up to BRISK. Knows most earlier places, and puts a match off by a
// byte or two if that saves bits by a simple estimate. Enters every other place of
// a match, and moves on faster the longer it finds none.
template <class Slot> PMX_CLONES static Parse parse_lazily(const u8 *s, size_t n, Run *runs, Workspace &work) {
  constexpr unsigned HASH = sizeof(Slot) == 2 ? 13 : 16;
  constexpr int LITERAL = 6, FRESH = 7, REPEAT = 4, LOOKAHEAD = 2;
  Slot *longs = (Slot *)work.table.reserve((2 * sizeof(Slot) << HASH) / sizeof(*work.table.reserve(1))), *shorts = longs + (1u << HASH);
  memset(longs, 0, 2 * sizeof(Slot) << HASH);
  const size_t stop = n - 8;
  Run *end = runs;
  size_t anchor = 0, previous = 0, literals = 0, entered = 0;
  struct Found { size_t at, length, distance; int gain; };
  auto match = [&](size_t j, size_t i) __attribute__((always_inline)) {
    size_t len = 4;
    for (;; len += 8) {
      if (i + len > stop) { while (i + len < n && s[j + len] == s[i + len]) ++len; return len; }
      const u64 differ = get64le(s + j + len) ^ get64le(s + i + len);
      if (differ) return len + __builtin_ctzll(differ) / 8;
    }
  };
  auto find = [&](size_t i) __attribute__((always_inline)) -> Found {
    for (; entered < i; entered += 2) {
      const u64 y = get64le(s + entered);
      shorts[u32(y) * 2654435761u >> (32 - HASH)] = longs[y * 0x9e3779b97f4a7c15ull >> (64 - HASH)] = entered;
    }
    const u64 x = get64le(s + i);
    Slot &a = shorts[u32(x) * 2654435761u >> (32 - HASH)], &b = longs[x * 0x9e3779b97f4a7c15ull >> (64 - HASH)];
    const size_t j = a, k = b;
    a = b = i;
    entered = i + 1;
    Found best{i, 0, 0, 0};
    if (previous - 1 < i && get32le(s + i - previous) == u32(x)) {
      const size_t len = match(i - previous, i);
      best = {i, len, previous, int(len) * LITERAL - REPEAT};
    }
    if (get64le(s + k) == x && k < i) {
      const size_t len = match(k, i);
      const int gain = int(len) * LITERAL - FRESH - int(log2_floor(i - k));
      if (gain > best.gain) best = {i, len, i - k, gain};
    }
    if (j != k && get32le(s + j) == u32(x) && j < i) {
      const size_t len = match(j, i);
      const int gain = int(len) * LITERAL - FRESH - int(log2_floor(i - j));
      if (gain > best.gain) best = {i, len, i - j, gain};
    }
    return best;
  };
  for (size_t i = 1; i < stop;) {
    Found best = find(i);
    if (best.gain <= 0) { i += 1 + ((i - anchor) >> 6); continue; }
    for (size_t at = i + 1; at < stop && at <= best.at + LOOKAHEAD && best.length < 32; ++at) {
      const Found next = find(at);
      if (next.gain > best.gain + int(at - best.at) * 2) best = next;
    }
    size_t at = best.at, len = best.length;
    const size_t d = best.distance;
    while (at > anchor && at > d && s[at - 1] == s[at - 1 - d]) { --at; ++len; }
    *end++ = {u32(at), u32(len), d == previous ? 0 : u32(d), 0};
    previous = d;
    literals += at - anchor;
    i = anchor = at + len;
  }
  return {size_t(end - runs), literals + n - anchor};
}

// How literals come: as they are, coded, some parts like this and others like that,
// or coded with a set of usual codes, which are the same in all frames. Those after
// USUAL stand for the other sets.
enum : u8 { PLAIN, CODED, PARTS, USUAL };
constexpr size_t PART = 1 << 14, MIN_PARTS = 4;
// Without tables to read, even few bytes gain from lanes.
static inline unsigned usual_lanes(size_t n) { return n < 640 ? 1 : max(4u, words::lanes_for(n)); }
struct UsualBytes {
  // Most codes are short, and a table for those stays in the nearest cache. Longer
  // ones have no length there.
  static constexpr unsigned SHORT = 8;
  struct Tables { Letter brief[common::GROUPS << SHORT], entries[common::GROUPS << common::BITS]; };
  u8 group[256], len[common::GROUPS * 256];
  static void expand(const char *s, u8 *to) {
    for (; *s; ++s) {
      if (*s >= 'A' && *s <= 'Z') to = fill_n(to, *s - 'A' + 1, to[-1]);
      else *to++ = *s <= '9' ? *s - '0' : *s - 'a' + 10;
    }
  }
  explicit UsualBytes(unsigned set) {
    expand(common::groups[set], group);
    for (unsigned g = 0; g < common::GROUPS; ++g) expand(common::lengths[set][g], len + g * 256);
  }
};
// One side needs only the codes and the other only the tables. Both are made when
// first needed.
static const UsualBytes &usual_bytes(unsigned set) {
  static_assert(common::SETS == 2);
  static const UsualBytes made[] = {UsualBytes(0), UsualBytes(1)};
  return made[set];
}
static const Code *usual_codes(unsigned set) {
  static const auto made = [] {
    vector<Code> codes(common::SETS * common::GROUPS * 256);
    for (unsigned g = 0; g < common::SETS * common::GROUPS; ++g) {
      words::canonical<common::BITS>(usual_bytes(g / common::GROUPS).len + g % common::GROUPS * 256, 256, nullptr, &codes[g * 256]);
    }
    return codes;
  }();
  return &made[set * common::GROUPS * 256];
}
static const UsualBytes::Tables &usual_tables(unsigned set) {
  constexpr unsigned SHORT = UsualBytes::SHORT;
  const auto make = [](unsigned set) {
    vector<UsualBytes::Tables> tables(1);
    for (unsigned g = 0; g < common::GROUPS; ++g) {
      Letter *const all = tables[0].entries + (g << common::BITS);
      words::lookup<common::BITS>(usual_bytes(set).len + g * 256, 256, nullptr, all);
      for (unsigned i = 0; i < 1u << SHORT; ++i) tables[0].brief[(g << SHORT) + i] = all[i].length() <= SHORT ? all[i] : Letter(0, 0, 0);
    }
    return tables;
  };
  if (set) { static const auto second = make(1); return second[0]; }
  static const auto first = make(0);
  return first[0];
}
// Which set of usual codes suits best, as the kind of literals, if it is hardly worse
// than a single table, given how often each byte occurs and what that takes: some
// five bits for each of them. Else CODED.
static u8 usual_kind(const u8 *s, size_t n, const u32 *count) {
  const unsigned lanes = usual_lanes(n);
  const UsualBytes &first = usual_bytes(0), &second = usual_bytes(1);
  u64 cost[common::SETS] = {}, used = 0;
  for (unsigned lane = 0; lane < lanes; ++lane) {
    unsigned before = 0;
    for (size_t i = n * lane / lanes, end = n * (lane + 1) / lanes; i < end; before = s[i++]) {
      cost[0] += first.len[first.group[before] * 256 + s[i]];
      cost[1] += second.len[second.group[before] * 256 + s[i]];
    }
  }
  const unsigned set = cost[1] < cost[0];
  for (unsigned i = 0; i < 256; ++i) used += count[i] != 0;
  // Many bytes take less time with a single table, once that has been read.
  return cost[set] * 100 <= ((cost_bits(count, n, 256) >> 16) + 5 * used) * (n < 2048 ? 104 : 94) ? u8(USUAL + set) : u8(CODED);
}
static inline size_t parts(size_t n) { return (n + PART - 1) / PART; }
static inline bool marked(const u8 *marks, size_t k) { return marks[k / 8] >> k % 8 & 1; }
// The groups of contexts, tables, lane sizes, then the lanes. Falls back to plain
// bytes. A lane starts as if after a zero.
PMX_CLONES static bool write_coded(u8 *&p, u8 *limit, const u8 *s, size_t n, Format format, Workspace &work) {
  if (!n) return true;
  constexpr unsigned min_count = 2048;
  unsigned lanes = words::lanes_for(n);
  u32 *pairs = work.counts.reserve(words::PAIRS + words::MAX_GROUPS * 256), *count = pairs + words::PAIRS;
  Model model;
  u8 kind = CODED;
  if (n < 2 * GROUP_SIZE) {
    // All contexts share a table.
    memset(count, 0, 256 * sizeof(u32));
    for (size_t i = 0; i < n; ++i) ++count[s[i]];
    kind = usual_kind(s, n, count);
    if (kind != CODED) lanes = usual_lanes(n);
  } else {
    // Clears only the rows in use, as there may be few literals.
    bool seen[256] = {true};
    for (size_t i = 0; i < n; ++i) seen[s[i]] = true;
    for (unsigned c = 0; c < 256; ++c) if (seen[c]) memset(pairs + c * 256, 0, 256 * sizeof(u32));
    for (unsigned lane = 0; lane < lanes; ++lane) {
      unsigned before = 0;
      for (size_t i = n * lane / lanes, end = n * (lane + 1) / lanes; i < end; ++i) {
        ++pairs[before << 8 | s[i]];
        before = s[i];
      }
    }
    words::learn(pairs, seen, n, GROUP_SIZE, count, model, work.rows);
  }
  Code *codes = work.codes.reserve(words::MAX_GROUPS * 256);
  u8 *begin = p;
  if (limit - p < 32) return false;
  Writer w{p + 1, limit};
  const bool usual = kind != CODED;
  bool ok = usual || (words::write_model(w, model) && words::write_tables(words::code_bits(n), w, count, model.groups, 256, 256, min_count, nullptr, codes, format.brief));
  u8 *sizes = w.finish();
  ok = ok && limit - sizes > 32;
  p = sizes + format.sizes(lanes);
  const Code *of[256];
  for (unsigned c = 0; c < 256; ++c) of[c] = usual ? usual_codes(kind - USUAL) + usual_bytes(kind - USUAL).group[c] * 256 : codes + model.group[c] * 256;
  for (unsigned lane = 0; ok && lane < lanes; ++lane) {
    Writer x{p, limit};
    size_t i = n * lane / lanes, end = n * (lane + 1) / lanes;
    unsigned before = 0;
    for (; ok && i + 4 <= end; i += 4) {
      const Code a = of[before][s[i]], b = of[s[i]][s[i + 1]], c = of[s[i + 1]][s[i + 2]], d = of[s[i + 2]][s[i + 3]];
      before = s[i + 3];
      const unsigned half = a.len + b.len;
      ok = x.put(a.bits | u32(b.bits) << a.len | u64(c.bits | u32(d.bits) << c.len) << half, half + c.len + d.len);
    }
    for (; ok && i < end; before = s[i++]) ok = x.put(of[before][s[i]].bits, of[before][s[i]].len);
    if (lane < lanes - 1) format.put(sizes, lane, x.finish() - p);
    p = x.finish();
  }
  // Plain bytes are so much faster to read that a little gain is not worth it.
  *begin = ok && size_t(p - begin) < n - n / 64;
  if (*begin) {
    *begin = kind;
    return true;
  }
  p = begin + 1;
  if (size_t(limit - p) < n) return false;
  memcpy(p, s, n);
  p += n;
  return true;
}

// Parts that are noise, such as packed data, stay as they are: a part is fast to copy,
// and says nothing about the others. Marks for them and the noise come first. Moves
// the rest together.
static bool write_literals(u8 *&p, u8 *limit, u8 *s, size_t n, Format format, Workspace &work) {
  const size_t count = parts(n);
  if (count < MIN_PARTS) return write_coded(p, limit, s, n, format, work);
  vector<u8> marks((count + 7) / 8);
  size_t noise = 0;
  for (size_t k = 0; k < count; ++k) {
    const size_t size = min(PART, n - k * PART);
    if (sampled_entropy(s + k * PART, size) <= NOISE) continue;
    marks[k / 8] |= 1 << k % 8;
    noise += size;
  }
  if (!noise || noise == n) return write_coded(p, limit, s, n, format, work);
  if (size_t(limit - p) < 1 + marks.size() + noise) return false;
  *p++ = PARTS;
  p = copy(marks.begin(), marks.end(), p);
  u8 *rest = s;
  for (size_t k = 0; k < count; ++k) {
    const size_t size = min(PART, n - k * PART);
    if (marked(marks.data(), k)) { memcpy(p, s + k * PART, size); p += size; }
    else { memmove(rest, s + k * PART, size); rest += size; }
  }
  return write_coded(p, limit, s, n - noise, format, work);
}

// Samples that are coded only to compare them get a quick parse, and text up to
// BRISK that has no other codec a better one.
enum class Care { QUICK, USUAL, BRISK };
// filters has the filter of each region that has already been applied, or is empty.
PMX_CLONES static bool encode(const Bytes &in, const vector<u8> &filters, Bytes &out, Workspace &work, Buffer<u8> &scratch, Care care = Care::USUAL) {
  const size_t n = in.size();
  const u8 *s = in.data();
  if (n < MIN_FRAME) return false;
  u32 *count = work.counts.reserve(CELLS);
  Run *runs = (Run *)scratch.reserve(scratch_bytes(n));
  // Worth the care are brief frames that become small, or an eighth, as it takes next
  // to no time, and longer ones that shrink more than ten times, or four if brisk, which took
  // little time so far and gain the most.
  Parse parsed;
  const bool brief = Format(n).brief && care != Care::QUICK, brisk = care == Care::BRISK;
  // Noise can only repeat itself as a whole, which any search finds.
  const bool noisy = noise(s, n);
  parsed = brief && !noisy ? parse_lazily<u16>(s, n, runs, work) : parse(s, n, runs, work);
  const u64 bits = parsed.runs * 18 + parsed.literals * 6;
  const bool worthy = brief ? bits * bits < n * 22000 || bits < n : bits * (brisk ? 4 : 10) < n * 8;
  if (care != Care::QUICK && worthy) parsed = brief ? parse_carefully<u16>(s, n, runs, parsed.runs, work) : parse_carefully<u32>(s, n, runs, parsed.runs, work);
  else if (brisk && !brief && !noisy) parsed = parse_lazily<u32>(s, n, runs, work);
  const auto [run_count, literal_count] = parsed;
  // Store noise without looking further.
  if (literal_count > n - n / 64 && noisy) return false;
  const bool fine = run_count >= MIN_FINE;
  // The literals follow the runs.
  u8 *const bytes = (u8 *)(runs + run_count), *to = bytes;
  auto keep = [&](size_t at, size_t stop) __attribute__((always_inline)) {
    // Runs are short, so copy one block without asking how long this one is.
    if (__builtin_expect(at + 16 <= n, 1)) memcpy(to, s + at, 16);
    if (__builtin_expect(stop - at > 16 || at + 16 > n, 0)) memcpy(to, s + at, stop - at);
    to += stop - at;
  };
  const Context next(fine);
  const unsigned lanes = run_count < MIN_SEVERAL ? 1 : LANES;
  memset(count, 0, next.count() * SYMBOLS * sizeof(u32));
  size_t anchor = 0;
  unsigned context = 0;
  bool repeat = false;
  unsigned lane = 1;
  size_t restart = run_count / lanes;
  for (Run *r = runs, *end = runs + run_count; r < end; ++r) {
    // Each lane starts without a context.
    if (r == runs + restart) { context = 0; restart = run_count * ++lane / lanes; }
    const u32 ll = r->at - anchor;
    keep(anchor, r->at);
    anchor = r->at + r->length;
    const unsigned match_class = match_classes(r->length);
    r->symbol = context * SYMBOLS + (magnitude(r->distance) << 6 | literal_classes(ll) << 3 | match_class);
    repeat = !r->distance;
    context = next(repeat, match_class);
    ++count[r->symbol];
  }
  keep(anchor, n);
  out.resize(n);
  u8 *base = out.data(), *limit = base + n - 8;
  const Format format(n);
  const size_t header = FIELDS * format.width() + 1;
  if (size_t(limit - base) < header + format.sizes(LANES) + filters.size() + 8) return false;
  if (!filters.empty()) memcpy(base + header, filters.data(), filters.size());
  u8 *const sizes = base + header + filters.size();
  Writer w{sizes + format.sizes(lanes), limit};
  const bool usual = format.brief && !fine && common().suit(count, runs, run_count);
  const Code *codes = usual ? common_codes() : work.codes.reserve(CELLS);
  if (!usual && !(fine ? words::write_tables<FINE_BITS>(w, count, next.count(), SYMBOLS, SYMBOLS, 4096, extra_bits.of, work.codes.reserve(CELLS), format.brief)
             : words::write_tables(w, count, next.count(), SYMBOLS, SYMBOLS, 1024, extra_bits.of, work.codes.reserve(CELLS), format.brief))) return false;
  anchor = 0;
  u8 *p = nullptr;
  for (lane = 0; lane < lanes; ++lane) {
    if (lanes > 1) w = {p = w.finish(), limit};
    for (const Run *r = runs + run_count * lane / lanes, *end = runs + run_count * (lane + 1) / lanes; r < end; ++r) {
      const u32 ll = r->at - anchor;
      anchor = r->at + r->length;
      // The low bits of both lengths and the distance follow the code.
      const Code c = codes[r->symbol];
      const unsigned a = r->symbol >> 3 & 7, b = r->symbol & 7;
      const unsigned x = literal_classes.bits[a], y = match_classes.bits[b];
      const u64 distance = r->distance & ~(1u << log2_floor(r->distance | 1));
      const u64 low = (ll - literal_classes.base[a]) & ((1u << x) - 1), high = (r->length - match_classes.base[b]) & ((1u << y) - 1);
      if (!w.put(c.bits | (low | high << x | distance << (x + y)) << c.len, c.all)) return false;
      if (__builtin_expect((a == 7) | (b == 7), 0)) {
        auto escape = [&](u32 v) { const unsigned k = log2_floor(v); return w.put(k | u64(v ^ 1u << k) << 5, 5 + k); };
        if (a == 7 && !escape(ll - literal_classes.escape + 1)) return false;
        if (b == 7 && !escape(r->length - match_classes.escape + 1)) return false;
      }
    }
    if (lane < lanes - 1) format.put(sizes, lane, w.finish() - p);
  }
  p = w.finish();
  format.put(base, 0, run_count); format.put(base, 1, literal_count); format.put(base, 2, p - base);
  base[header - 1] = (fine ? FINE : 0) | (filters.empty() ? 0 : FILTERED) | (usual ? COMMON : 0);
  if (!write_literals(p, limit, bytes, literal_count, format, work)) return false;
  return format.finish(out, p, limit);
}

// ---------------- decoder ----------------
// Reads the sizes of the lanes and then n bytes from them.
template<class F>
static inline __attribute__((always_inline)) bool read_lanes(Reader r, const u8 *end, size_t n, unsigned lanes, Format format, u8 *out, F find) {
  const u8 *sizes = r.p + (r.shift != 0), *p = sizes + format.sizes(lanes);
  words::Cursor in[words::MAX_LANES];
  if (!format.open(sizes, p, end, lanes, in)) return false;
  u8 *to[words::MAX_LANES], last[words::MAX_LANES] = {};
  for (unsigned k = 0; k < lanes; ++k) to[k] = out + n * k / lanes;
  if (lanes > 1 && !(lanes == 4 ? words::read_fives<4>(p, in, n / 20, to, last, find) : words::read_fives<8>(p, in, n / 40, to, last, find))) return false;
  for (unsigned k = 0; k < lanes; ++k) {
    for (u8 *stop = out + n * (k + 1) / lanes; to[k] < stop; ++to[k]) {
      if (in[k].bit > in[k].end) return false;
      const unsigned e = find(k, last[k], words::peek(p, in[k].bit)).v;
      in[k].bit += u8(e);
      *to[k] = last[k] = e >> 8;
    }
    if (!in[k].done(p)) return false;
  }
  return true;
}
PMX_CLONES static bool read_coded(const u8 *p, const u8 *end, size_t n, Format format, u8 *out, Workspace &work) {
  if (!n) return p == end;
  if (p == end) return false;
  const u8 kind = *p++;
  if (kind == PARTS || kind >= USUAL + common::SETS) return false;
  if (kind == PLAIN) {
    if (size_t(end - p) != n) return false;
    memcpy(out, p, n);
    return true;
  }
  Reader r{p, end};
  Model model;
  u8 table[256];
  vector<Letter> &entries = work.small;
  const unsigned width = words::code_bits(n);
  if (kind == CODED && (!words::read_model(r, model) || !words::read_tables(width, r, model.groups, 256, nullptr, table, entries, format.brief))) return false;
  if (kind >= USUAL) {
    const u8 *const groups = usual_bytes(kind - USUAL).group;
    const UsualBytes::Tables &usual = usual_tables(kind - USUAL);
    return read_lanes(r, end, n, usual_lanes(n), format, out, [&](unsigned, unsigned before, u64 bits) __attribute__((always_inline)) {
      const size_t group = groups[before];
      const Letter e = usual.brief[group << UsualBytes::SHORT | (bits & ((1u << UsualBytes::SHORT) - 1))];
      return __builtin_expect(e.v & 255, 1) ? e : usual.entries[group << common::BITS | (bits & ((1u << common::BITS) - 1))];
    });
  }
  const Letter *of[256];
  for (unsigned c = 0; c < 256; ++c) of[c] = entries.data() + (size_t(table[model.group[c]]) << width);
  return read_lanes(r, end, n, words::lanes_for(n), format, out, [&](unsigned, unsigned before, u64 bits) __attribute__((always_inline)) { return of[before][bits & ((1u << width) - 1)]; });
}
static bool read_literals(const u8 *p, const u8 *end, size_t n, Format format, u8 *out, Workspace &work) {
  const size_t count = parts(n), size = (count + 7) / 8;
  if (count < MIN_PARTS || p == end || *p != PARTS) return read_coded(p, end, n, format, out, work);
  if (size_t(end - ++p) < size) return false;
  const u8 *const marks = p;
  size_t noise = 0;
  for (size_t k = 0; k < count; ++k) if (marked(marks, k)) noise += min(PART, n - k * PART);
  if (size_t(end - (p += size)) < noise) return false;
  // The coded ones go last, and then move to where they belong, from the first on.
  const u8 *plain = p, *coded = out + noise;
  if (!read_coded(p + noise, end, n - noise, format, out + noise, work)) return false;
  for (size_t k = 0; k < count; ++k) {
    const size_t some = min(PART, n - k * PART);
    const u8 *&from = marked(marks, k) ? plain : coded;
    memmove(out + k * PART, from, some);
    from += some;
  }
  return true;
}
// Commands are read in two steps. The first finds where each one is, which has to
// go from one to the next, and keeps its extra bits and what its symbol means. The
// second takes these apart, many at once.
struct Command { u32 bits, meaning; };
// What a length is above the least one of the last class. Few commands have these.
struct Escape { u32 run, literals, length; };
// From the lowest bit: how many bits the number of literals, the length and the
// distance take, whether there is a distance, and the least values of the first two.
// The highest of 64 bits tells of an escape.
static u64 pack_meaning(unsigned symbol) {
  const unsigned a = symbol >> 3 & 7, b = symbol & 7, top = symbol >> 6;
  return literal_classes.bits[a] | match_classes.bits[b] << 3 | (top ? top - 1 : 0) << 6 | (top != 0) << 11 |
         literal_classes.base[a] << 12 | match_classes.base[b] << 18 | u64(a == 7 || b == 7) << 63;
}
struct Meanings {
  u64 of[SYMBOLS];
  Meanings() { for (unsigned i = 0; i < SYMBOLS; ++i) of[i] = pack_meaning(i); }
};
static const Meanings meanings;
struct Block {
  static constexpr size_t SIZE = 512;
  u32 literals[SIZE], length[SIZE], distance[SIZE];  // distance zero repeats the one before
  // Returns the sums of literals and lengths.
  inline __attribute__((always_inline)) pair<u32, u32> unpack(const Command *commands, size_t count) {
    u32 kept = 0, copied = 0;
    for (size_t k = 0; k < count; ++k) {
      u32 v = commands[k].bits;
      const u32 m = commands[k].meaning, x = m & 7, y = m >> 3 & 7, z = m >> 6 & 31;
      kept += literals[k] = (m >> 12 & 63) + (v & ((1u << x) - 1));
      v >>= x;
      copied += length[k] = (m >> 18) + (v & ((1u << y) - 1));
      v >>= y;
      distance[k] = (m >> 11 & 1) << z | (v & ((1u << z) - 1));
    }
    return {kept, copied};
  }
};
// The literals may be read sixteen bytes past their end. The escapes end with one
// for a run that does not exist.
PMX_CLONES static bool write_runs(u8 *s, size_t n, const Command *commands, size_t count, const Escape *escape, const u8 *literal, size_t literals) {
  size_t distance = 0, at = 0;
  u64 kept = 0, copied = 0;
  // Most runs are short. Away from the end those take the same few copies
  // whatever their lengths are, since guessing the lengths costs more.
  constexpr size_t SHORT = 16, ROOM = 4 * SHORT;
  Block block;
  for (size_t from = 0; from < count; from += Block::SIZE) {
    const size_t some = min(count - from, Block::SIZE);
    const auto [k0, c0] = block.unpack(commands + from, some);
    kept += k0;
    copied += c0;
    for (; escape->run < from + some; ++escape) {
      block.literals[escape->run - from] += escape->literals;
      block.length[escape->run - from] += escape->length;
      kept += escape->literals;
      copied += escape->length;
    }
    // From here on, neither literals nor space can run out.
    if (kept > literals || kept + copied > n) return false;
    size_t k = 0;
    for (; k < some; ++k) {
      const size_t ll = block.literals[k], len = block.length[k];
      if (n - at < ll + len + ROOM) break;
      u8 *d = s + at;
      memcpy(d, literal, SHORT);
      if (__builtin_expect(ll > SHORT, 0)) memcpy(d + SHORT, literal + SHORT, ll - SHORT);
      literal += ll;
      d += ll;
      at += ll;
      distance = block.distance[k] ? block.distance[k] : distance;
      if (__builtin_expect(distance - 1 >= at, 0)) return false;
      if (__builtin_expect(distance >= SHORT, 1)) {
        memcpy(d, d - distance, SHORT);
        memcpy(d + SHORT, d + SHORT - distance, SHORT);
        for (size_t i = 2 * SHORT; __builtin_expect(i < len, 0); i += SHORT) memcpy(d + i, d + i - distance, SHORT);
      } else words::repeat(d, distance, len);
      at += len;
    }
    for (; k < some; ++k) {
      const size_t ll = block.literals[k], len = block.length[k];
      memcpy(s + at, literal, ll);
      literal += ll;
      at += ll;
      if (block.distance[k]) distance = block.distance[k];
      if (!distance || distance > at) return false;
      u8 *d = s + at;
      if (distance >= 16 && n - at >= len + 16) for (size_t i = 0; i < len; i += 16) memcpy(d + i, d + i - distance, 16);
      else for (size_t i = 0; i < len; ++i) d[i] = d[i - distance];
      at += len;
    }
  }
  if (literals + copied != n) return false;
  memcpy(s + at, literal, n - at);
  return true;
}
// Finds the commands of N lanes. Above what a symbol means is where the next table
// starts, and in the top bit whether a length escapes.
template<unsigned B, unsigned N>
static inline __attribute__((always_inline)) bool read_commands(const u8 *base, words::Cursor *in, const Entry *codes, const u64 *meaning,
                                                                size_t start, Command *commands, size_t count, vector<Escape> &escapes) {
  size_t row[N], at[N], stop[N];
  Command *to[N];
  vector<Escape> own[N];
  for (unsigned i = 0; i < N; ++i) { row[i] = start; at[i] = in[i].bit; stop[i] = in[i].end; to[i] = commands + count * i / N; }
  auto take = [&](unsigned i, Command *command) __attribute__((always_inline)) {
    size_t bit = at[i];
    if (__builtin_expect(bit > stop[i], 0)) return false;
    const u64 v = words::peek(base, bit);
    const Entry e = codes[row[i] | (v & ((1u << B) - 1))];
    const u64 m = meaning[e.sym];
    bit += e.all;
    *command = {u32(v >> e.len), u32(m)};
    row[i] = m >> 32 & 0x7fffffff;
    if (__builtin_expect(m >> 63, 0)) {
      auto escape = [&](u32 &value) {
        if (bit > stop[i]) return false;
        const u64 w = words::peek(base, bit);
        const unsigned bits = w & 31;
        if (bits > 26) return false;
        value = (1u << bits | (u32(w >> 5) & ((1u << bits) - 1))) - 1;
        bit += 5 + bits;
        return true;
      };
      Escape extra{u32(command - commands), 0, 0};
      if ((e.sym >> 3 & 7) == 7 && !escape(extra.literals)) return false;
      if ((e.sym & 7) == 7 && !escape(extra.length)) return false;
      own[i].push_back(extra);
    }
    at[i] = bit;
    return true;
  };
  for (size_t j = 0; j < count / N; ++j) {
#pragma GCC unroll 4
    for (unsigned i = 0; i < N; ++i) if (!take(i, to[i] + j)) return false;
  }
  for (unsigned i = 0; i < N; ++i) {
    for (Command *c = to[i] + count / N, *last = commands + count * (i + 1) / N; c < last; ++c) if (!take(i, c)) return false;
    in[i].bit = at[i];
    if (!in[i].done(base)) return false;
    escapes.insert(escapes.end(), own[i].begin(), own[i].end());
  }
  escapes.push_back({~0u, 0, 0});
  return true;
}
PMX_CLONES static bool decode(Bytes &in, size_t n, Bytes &out, Workspace &work) {
  const Format format(n);
  const size_t header = FIELDS * format.width() + 1;
  if (n < MIN_FRAME || !format.restore(in) || in.size() < header + ZEROS) return false;
  const u8 *base = in.data(), *end = base + in.size() - ZEROS;
  const size_t count = format.get(base, 0), literals = format.get(base, 1), literals_at = format.get(base, 2);
  const u8 flags = base[header - 1];
  const bool fine = flags & FINE, usual = flags & COMMON, several = count >= MIN_SEVERAL;
  if (fine && (!several || usual)) return false;
  const size_t filters = flags & FILTERED ? regions::count(n) + 2 : 0, tables_at = header + filters + (several ? format.sizes(LANES) : 0);
  if (count > n / 4 || literals > n - 4 * count || literals_at < tables_at || literals_at > size_t(end - base) || (flags & ~(FINE | FILTERED | COMMON))) return false;
  if (filters && !regions::valid(base + header, n)) return false;
  Reader r{base + tables_at, base + literals_at};
  const Context next(fine);
  const unsigned bits = fine ? FINE_BITS : BITS;
  u8 table[16] = {0, 1};  // there may be one more table than contexts
  vector<Entry> &entries = work.entries;
  if (!usual && !(fine ? words::read_tables<FINE_BITS>(r, next.count(), SYMBOLS, extra_bits.of, table, entries, format.brief)
             : words::read_tables(r, next.count(), SYMBOLS, extra_bits.of, table, entries, format.brief))) return false;
  constexpr size_t PAD = 16;
  Command *commands = (Command *)work.layout.reserve(count * sizeof(Command) + literals + PAD);
  u8 *const literal = (u8 *)(commands + count);
  vector<Escape> escapes;
  // With the table of the command that follows.
  u64 meaning[SYMBOLS], then[2][8];
  for (unsigned b = 0; b < 8; ++b) for (const bool repeat : {false, true}) then[repeat][b] = u64(table[next(repeat, b)]) << (32 + bits);
  for (unsigned i = 0; i < SYMBOLS; i += 8) for (unsigned b = 0; b < 8; ++b) meaning[i + b] = meanings.of[i + b] | then[i < 64][b];
  words::Cursor cursor[LANES];
  const u8 *streams = r.p + (several && r.shift);
  // A single stream follows the tables without padding.
  if (!several) cursor[0] = {r.shift, size_t(r.end - streams) * 8};
  else if (!format.open(base + header + filters, streams, r.end, LANES, cursor)) return false;
  const size_t row = size_t(table[0]) << bits;
  const Entry *const codes = usual ? common_entries() : entries.data();
  if (!(fine ? read_commands<FINE_BITS, LANES>(streams, cursor, codes, meaning, row, commands, count, escapes)
      : several ? read_commands<BITS, LANES>(streams, cursor, codes, meaning, row, commands, count, escapes)
             : read_commands<BITS, 1>(streams, cursor, codes, meaning, row, commands, count, escapes))) return false;
  if (!read_literals(base + literals_at, end, literals, format, literal, work)) return false;
  out.resize(n);
  if (!write_runs(out.data(), n, commands, count, escapes.data(), literal, literals)) return false;
  if (filters) regions::join_all(out, base + header);
  return true;
}
// Peak bytes beyond the input, the output and the scratch buffer.
constexpr u64 encode_workspace = 12u << 20;
static u64 decode_workspace(u64 n) { return n * 3 + (4u << 20); }
} // namespace runs
