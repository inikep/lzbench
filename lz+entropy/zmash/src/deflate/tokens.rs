//! The literals and matches of a block as a list of tokens, which gets counted and then written.
//!
//! A token is a literal, a match, or half of a long match. Bits 16 to 26 are the number of an entry in the table of
//! codewords (see [`table`](super::table)), so that one lookup is enough for most matches. The 16 bits below are the
//! extra bits of an offset, as many as it has, followed by zeros.
//!
//! The list has parts, which begin with 3 words: how many tokens follow, and which literals come after them, that are read
//! right from the input: their position, whose bits from 32 to 47 are above the number of tokens, and how many there are. That is
//! for long runs only, because each new part costs a few mispredicted branches. The literals of a part, as well as the tokens in
//! front of them, are whole groups of what gets counted and written at once.
use super::block::Matches;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use super::simd::spread_avx2;
use super::simd::{AT_ONCE, VECTORS, spread};
use super::tables::*;
use crate::common::*;

/// The number of an entry is above these bits.
pub(crate) const ENTRY: u32 = 16;
/// The size of the table, which is a power of two that is large enough
pub(crate) const ENTRIES: usize = 2048;
/// The first entries are those of all symbols: literals, the end of the block, lengths, and offsets in their columns.
pub(crate) const LENGTHS: usize = EOB + 1;
pub(crate) const OFFSETS: usize = NUM_LITLEN;
/// Matches of 3 to 34 bytes: a row for each length, with the columns of the offsets
pub(crate) const MATCHES: usize = SYMBOLS;
pub(crate) const ROWS: usize = 32;

/// The longest codeword that a literal or a length gets. The output isn't any larger than with 15 bits, which DEFLATE allows.
pub(crate) const LITLEN_LIMIT: u32 = 14;
/// Literals in a group. With this limit, it always fits in one word.
pub(crate) const GROUP: usize = 4;
/// Tokens in a group, which hardly ever have more bits than fit in one word
pub(crate) const TRIPLE: usize = 3;
const LONG_RUN: usize = 64;
/// What has to be added to the bits of a match: the first row is for matches of 3 bytes, and the exponent and the first bit of 1
/// are 254.
const FIRST: u32 = (MATCHES as u32 - 3 * COLUMNS as u32).wrapping_sub(254) << ENTRY;
/// The words in front of the tokens of a part
pub(crate) const HEAD: usize = 3;
/// The most words that a match and the literals after it need: two pairs, the literals, and the head of a new part
const MOST_WORDS: usize = 4 + HEAD + LONG_RUN;
/// The most words for the literals before some matches, a batch of them, and what follows it, in a piece of so many bytes. A
/// long match has more than two pairs, but all others are for 258 bytes, so they are less than two words for each 256.
pub(crate) const fn most_words(bytes: usize) -> usize {
    (BATCH + 2) * MOST_WORDS + bytes / 128
}

/// The tokens in a list end before this.
pub(crate) const CAPACITY: usize = 1 << 16;
zeroable! {
    /// The tokens of some pieces. The words are in little-endian order, because some of them are read across their borders.
    #[repr(C)]
    pub(crate) struct List<L: ?Sized = [[u8; 4]]> {
        /// This is only for [`Maker::fill`]. Behind the words, it would have a page of its own.
        batch: Batch,
        pub(crate) words: L,
    }
}
/// The part of the list where the tokens of a batch go, up to 16 words at once. It has room for all matches and the literals between
/// them, except for long ones.
type View = [[u8; 4]; BATCH * LONG_RUN + AT_ONCE];
/// How long the list has to be at least for so many bytes. No token has less than one byte, and only the ends of parts have more
/// words.
pub(crate) const fn list_len(bytes: usize) -> usize {
    let most = bytes + 128;
    (if most < CAPACITY { most } else { CAPACITY }) + size_of::<View>() / 4
}

/// Matches are looked at in batches of this size.
pub(super) const BATCH: usize = 64;
/// This and the number of literals after it are the same for a match that is too long for a row of the table.
const LONG: u32 = 1 << 31;

/// What the next step needs to know about a batch of matches: for each one, the number of literals before the next match, plus
/// [`LONG`] if it is too long, and behind all of these the token that it has if it isn't.
type Batch = [[u8; 4]; 2 * BATCH];

/// The next matches, up to 64. If there are fewer, then anything can follow.
struct Next<'a> {
    start: &'a [u32; BATCH + 1],
    end: &'a [u32; BATCH + 1],
    offset: &'a [u32; BATCH + 1],
    /// The number of the last one, and how many literals follow it
    last: usize,
    literals: usize,
    /// From where in the input all positions are counted
    base: usize,
}

/// The compiler makes vectors out of `N` steps.
#[inline(always)]
fn prepare<const N: usize>(batch: &mut Batch, next: &Next) {
    let after = next.start[1..].as_chunks::<N>().0;
    let [start, end, offset] = [next.start, next.end, next.offset].map(|list| list.as_chunks::<N>().0);
    let (literals, tokens) = batch.split_at_mut(BATCH);
    let (literals, tokens) = (literals.as_chunks_mut::<N>().0, tokens.as_chunks_mut::<N>().0);
    for i in 0..=next.last % BATCH / N {
        no_unrolling();
        let (start, after, end, offset) = (&start[i], &after[i], &end[i], &offset[i]);
        let (tokens, literals) = (&mut tokens[i], &mut literals[i]);
        for i in 0..N {
            tokens[i] = token(start[i], end[i], offset[i]).to_le_bytes();
            let long = (end[i].wrapping_sub(start[i]) as i32 >= (MIN_MATCH + ROWS) as i32) as u32;
            literals[i] = (after[i].wrapping_sub(end[i]) | long << 31).to_le_bytes();
        }
    }
}

/// The token for a match, if it isn't too long
#[inline(always)]
fn token(start: u32, end: u32, offset: u32) -> u32 {
    // A float has the offset's symbol in its exponent and the highest bit below it, and then the extra bits.
    (end.wrapping_sub(start) << 21).wrapping_add(float(offset.wrapping_sub(1)) >> 6).wrapping_add(FIRST)
}

/// The bits of `x` as a float, or those of 1 and 1.5 instead of 0 and 1
#[inline(always)]
fn float(x: u32) -> u32 {
    if VECTORS {
        let x = x as i32 as f32;
        return x.max(0.5 * x + 1.0).to_bits();
    }
    let zeros = x.leading_zeros();
    if x < 2 { (254 + x) << 22 } else { ((158 - zeros) << 23) + (x << zeros << 1 >> 9) }
}

/// The tokens in each part of a list, behind the words of its head, and the literals after them.
#[inline(always)]
pub(crate) fn parts<'a>(words: &'a [[u8; 4]], input: &'a [u8]) -> impl Iterator<Item = (&'a [[u8; 4]], &'a [u8])> {
    let mut rest = words;
    core::iter::from_fn(move || {
        let [count, start, literals]: [_; HEAD] = rest.first_chunk()?.map(u32::from_le_bytes);
        let tokens;
        (tokens, rest) = rest.split_at_checked(HEAD + count as usize % CAPACITY)?;
        let start = (start as u64 | (count as u64) >> 16 << 32) as usize;
        Some((tokens, input.get(start..start.wrapping_add(literals as usize))?))
    })
}

/// Goes through a piece of the input and makes its tokens.
#[repr(C)] // What comes first needs less code.
pub(crate) struct Maker<'a> {
    /// How far the tokens go, and where the piece ends
    pub(crate) at: usize,
    end: usize,
    /// The next match to look at
    next: usize,
    pub(crate) matches: &'a Matches,
    /// What is behind the piece doesn't matter, but if there is something, the literals behind the last matches can be read faster.
    input: &'a [u8],
}

impl<'a> Maker<'a> {
    pub(crate) fn new(input: &'a [u8], [at, end]: [usize; 2], matches: &'a Matches) -> Maker<'a> {
        Maker { input, end, at, matches, next: 1 }
    }

    /// Whether there is nothing left to make tokens of
    pub(crate) fn is_done(&self) -> bool {
        self.at == self.end
    }

    /// Where the next match starts, or the end if there is none
    #[inline(never)]
    fn next_match(&self) -> usize {
        if self.next <= self.matches.count
            && let Some(start) = self.matches.lists.get(self.next)
        {
            self.matches.base + *start as usize
        } else {
            self.end
        }
    }

    /// Makes tokens until all are done or the list is full. They begin at the word `start` of the list, behind which there has
    /// to be some room. Returns where they end, and how many of the literals in the list's parts aren't tokens.
    /// [`is_done`](Self::is_done) tells whether that was all.
    #[inline(never)]
    pub(crate) fn fill(&mut self, list: &mut List, start: usize) -> (usize, usize) {
        let List { batch, words: list } = list;
        let mut words = Words { list, input: self.input, at: start + HEAD, part: start, direct: 0 };
        words.literals(self.at, self.next_match() - self.at);
        let m = self.matches;
        let room = most_words(self.end - self.at);
        while self.next <= m.count && words.at + room <= CAPACITY + MOST_WORDS {
            let part = |list: usize| batch_of(m, list, self.next);
            let (start, end, offset) = (part(0), part(1), part(2));
            let last = (m.count - self.next).min(BATCH - 1);
            self.next += last + 1;
            let literals = self.next_match() - (m.base + end[last] as usize);
            next_matches(&mut words, batch, &Next { start, end, offset, last, literals, base: m.base });
            debug_assert!(words.at + MOST_WORDS <= CAPACITY);
        }
        words.close(0, 0);
        self.at = self.next_match();
        (words.part, words.direct)
    }
}

/// The list while it gets filled
struct Words<'a> {
    list: &'a mut [[u8; 4]],
    input: &'a [u8],
    /// Where the next word goes
    at: usize,
    /// Where the current part starts
    part: usize,
    /// How many of the literals in the parts aren't tokens
    direct: usize,
}

impl Words<'_> {
    /// What the next words overwrite. In small functions like this one, `chunk_mut` would take 14 bytes more on x86-64: the compiler makes a
    /// number out of its two checks, and then looks at that.
    #[inline(always)]
    fn next<const N: usize>(&mut self) -> &mut [[u8; 4]; N] {
        there(part_mut(self.list, self.at..).first_chunk_mut())
    }
    #[inline(never)]
    fn view(&mut self) -> &mut View {
        self.next()
    }

    /// The tokens for any number of literals
    #[inline(never)]
    fn literals(&mut self, mut from: usize, mut count: usize) {
        if count >= LONG_RUN {
            // The first ones fill up the last group of tokens. What is left behind the groups of literals belongs to the next part.
            let fill = 2 * (self.at - self.part - HEAD) % TRIPLE;
            let direct = (count - fill) / (GROUP * TRIPLE) * (GROUP * TRIPLE);
            self.few_literals(from, fill);
            self.close(from + fill, direct);
            (from, count) = (from + fill + direct, count - fill - direct);
        }
        self.few_literals(from, count);
    }
    #[inline(never)]
    fn few_literals(&mut self, from: usize, count: usize) {
        let (to, from) = (part_mut(self.list, self.at..), part(part(self.input, from..), ..count));
        for (to, &byte) in to.iter_mut().zip(from) {
            no_unrolling();
            *to = ((byte as u32) << ENTRY).to_le_bytes();
        }
        self.at += count;
    }

    /// Ends the part, and starts the next one.
    #[inline(never)]
    fn close(&mut self, from: usize, literals: usize) {
        let high = (from as u64 >> 32 << 16) as usize;
        let head = [self.at - self.part - HEAD | high, from, literals].map(|n| (n as u32).to_le_bytes());
        *there(part_mut(self.list, self.part..).first_chunk_mut()) = head;
        (self.part, self.direct) = (self.at, self.direct + literals);
        self.at += HEAD;
    }

    /// Puts the tokens of a match with more than 34 bytes into the list, two for up to 258 bytes, instead of the last one that is there.
    // 64-bit ARM has enough registers for it within its caller, where it takes fewer bytes.
    #[cfg_attr(not(target_arch = "aarch64"), inline(never))]
    fn long_match(&mut self, mut left: u32) {
        self.at -= 1;
        // A row has as many entries as there are columns.
        let token = u32::from_le_bytes(self.view()[0]);
        let offset = token % ((COLUMNS as u32) << ENTRY) | (OFFSETS as u32) << ENTRY;
        while left != 0 {
            // What is left then has at least 3 bytes again.
            let all = left as usize;
            let len = if all > MAX_MATCH { MAX_MATCH.min(all - MIN_MATCH) } else { all };
            left -= len as u32;
            // As in `length_slot`, where length 258 counts as 259. Its extra bits are too high for the token.
            let x = (len - MIN_MATCH) as u32 + (len == MAX_MATCH) as u32;
            let extra = (x | 4).ilog2() - 2;
            let slot = 4 * extra + (x >> extra);
            let length = (LENGTHS as u32 + slot) << ENTRY | x << (ENTRY - extra) & 0xffff;
            self.view()[..2].copy_from_slice(&[length, offset].map(u32::to_le_bytes));
            self.at += 2;
        }
    }
}

/// The next matches in one of the three lists
// 64-bit ARM has enough registers for it within its caller, where it takes fewer bytes.
#[cfg_attr(not(target_arch = "aarch64"), inline(never))]
fn batch_of(matches: &Matches, list: usize, from: usize) -> &[u32; BATCH + 1] {
    let lists = &matches.lists;
    // This fails if there is no room behind the matches.
    there(part(lists, list * (lists.len() / 3) + from..).first_chunk())
}

/// Makes the tokens of the next matches and of the literals after each of them.
#[inline(always)]
fn next_matches(words: &mut Words, batch: &mut Batch, next: &Next) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(cpu) = crate::cpu::Avx2::of(crate::cpu::Features::so_far()) {
        return next_avx2(cpu, words, batch, next);
    }
    next_plain(words, batch, next)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
simd_fn! { Avx2 = "avx2,bmi1,bmi2,lzcnt,popcnt";
fn next_avx2(words: &mut Words, batch: &mut Batch, next: &Next) {
    next_in::<8>(words, batch, next, |bytes, to| spread_avx2(bytes, to))
}}
#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
#[inline(never)]
fn next_plain(words: &mut Words, batch: &mut Batch, next: &Next) {
    next_in::<4>(words, batch, next, spread)
}
/// The same tokens. On x86-64, only old CPUs need this, so it's short.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(never)]
fn next_plain(words: &mut Words, _: &mut Batch, next: &Next) {
    let (last, input) = (next.last % BATCH, words.input);
    for i in 0..=last {
        no_unrolling();
        let (start, end) = (next.start[i], next.end[i]);
        let literals = if i == last { next.literals } else { next.start[i + 1].wrapping_sub(end) as usize };
        let (len, from) = (end.wrapping_sub(start), next.base + end as usize);
        // Nearly always, the token and up to 16 literals behind it are all there is.
        let [match_, to @ ..]: &mut [_; 1 + AT_ONCE] = words.next();
        *match_ = token(start, end, next.offset[i]).to_le_bytes();
        if let Some(bytes) = input.get(from..).and_then(|rest| rest.first_chunk())
            && likely(literals <= AT_ONCE && len < (MIN_MATCH + ROWS) as u32)
        {
            spread(bytes, to);
            words.at += 1 + literals;
            continue;
        }
        words.at += 1;
        if len >= (MIN_MATCH + ROWS) as u32 {
            words.long_match(len);
        }
        words.literals(from, literals);
    }
}

/// `spread` makes tokens of some literals.
#[inline(always)]
fn next_in<const N: usize>(
    words: &mut Words,
    batch: &mut Batch,
    next: &Next,
    spread: impl Fn(&[u8; AT_ONCE], &mut [[u8; 4]; AT_ONCE]),
) {
    prepare::<N>(batch, next);
    // There may be no match after the last one, so both the number of its literals and whether it is too long still have to be
    // found out.
    let last = next.last % BATCH;
    let len = next.end[last].wrapping_sub(next.start[last]);
    let literals = next.literals as u32 | if len < (MIN_MATCH + ROWS) as u32 { 0 } else { LONG };
    batch[last] = literals.to_le_bytes();
    let input = words.input.get(next.base..).unwrap_or_default();
    // `here` is how far the tokens go in the part of the list that is in view.
    let (mut to, mut here) = (words.view(), 0usize);
    'matches: for i in 0..=last {
        no_unrolling();
        let (mut count, mut p) = (u32::from_le_bytes(batch[i]) as usize, next.end[i] as usize);
        to[here % (BATCH * LONG_RUN)] = batch[BATCH + i];
        here += 1;
        // Up to 16 literals get copied without a look at their number, because CPUs often guess it wrong. The next match overwrites
        // those that are too many.
        while let Some(bytes) = input.get(p..p + AT_ONCE) {
            no_unrolling();
            let to = to[here % (BATCH * LONG_RUN)..].first_chunk_mut().unwrap();
            spread(bytes.first_chunk().unwrap(), to);
            if likely(count <= AT_ONCE) {
                here += count;
                continue 'matches;
            }
            if count >= LONG_RUN {
                break;
            }
            (here, p, count) = (here + AT_ONCE, p + AT_ONCE, count - AT_ONCE);
        }
        // The others can have any number of tokens, so the view moves on behind them.
        words.at += here;
        if count >= LONG as usize {
            words.long_match(p as u32 - next.start[i]);
            count -= LONG as usize;
        }
        words.literals(next.base + p, count);
        (to, here) = (words.view(), 0);
    }
    words.at += here;
}

/// The number of a token's entry
#[inline(always)]
pub(crate) fn index(token: &[u8; 4]) -> usize {
    u16::from_le_bytes(*token.last_chunk().unwrap()) as usize % ENTRIES
}
