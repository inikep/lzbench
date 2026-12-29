//! The middle levels: one candidate for each position, and the cheapest path through them.
//!
//! The input goes through the stages below in chunks. Each stage does the same few steps for all positions of a chunk, so
//! that there are hardly any branches that the CPU can't predict, and most of it is SIMD.
//!
//! 1. [`find`]: hash tables remember where the same 3 bytes were last, the same 5, and so on. Each position keeps the longest
//!    of its matches, of which only the first 8 bytes are known, and the 8 bytes in front of it.
//! 2. [`long`]: the matches of neighboring positions are often parts of one long match. Its ends get compared byte by byte.
//! 3. [`price`]: what each literal and each offset costs is known from what came before.
//! 4. [`path`] goes backward through many segments of the chunk side by side, and finds the cheapest way from each position
//!    to the end of its segment. A match that also fits the bytes in front of it is handed on to them, which is why one
//!    candidate for each position is enough. Then it follows the cheapest way and lists its matches.
//!
//! All of this needs AVX2, NEON, or WebAssembly with SIMD. Everything else uses `middle_plain`.
// Without SIMD, that is all there is.
#![cfg_attr(
    not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code, unreachable_code, unused_imports, unused_mut, unused_variables)
)]
#[macro_use]
mod simd;
mod find;
mod long;
mod passes;
mod path;
mod price;
mod rows;
#[cfg(test)]
mod tests;
mod ways;

use super::NoSpace;
use super::block::{BLOCK_MAX, Lengths, Matches, Segment, Stream};
use super::repeats::Repeats;
use super::tables::*;
use crate::common::*;
use find::Found;
use long::Longs;
pub(crate) use passes::{LARGE, Passes, compress as passes};
use path::Path;
use price::Prices;
pub(crate) use simd::Cpu;

/// Paths are computed for so many segments at the same time, independently of each other.
const LANES: usize = 32;
/// So many bytes are in a segment.
const ROWS: usize = 256;
const CHUNK: usize = LANES * ROWS;
/// The encoder gets the matches of so many bytes at a time. Then there are new prices.
const PART: usize = 2 * CHUNK;
/// If the last match goes on for so many bytes, they aren't searched.
const REPEAT: usize = 1024;
/// The input is copied to a window that starts again after this many bytes, so that a position fits in 16 bits.
const WINDOW: usize = 1 << 16;
/// So many of the bytes that follow a chunk are in the window, too: enough to compare the longest match.
const AHEAD: usize = MAX_MATCH + 14;
/// Room for the matches of a part. No place below it needs a check.
const LIST: usize = 8 << 10;
const _: () = assert!((PART + MAX_MATCH) / MIN_MATCH + 2 + Matches::SLACK <= LIST);

/// The shortest match of 5 bytes and more that isn't tried with every length, but only as long as it can be
const LONG: usize = 16;

/// Behind the window's end, there is room for the rest of the last segment, and for the piece that begins there.
type Window = [u8; find::FRONT + WINDOW + ROWS + 2 * find::PIECE + 32];
/// Something about the same position in each segment
type Row = [u8; LANES];

/// The look-ups for every position. Each one finds the last position with so many equal bytes, which are 3 to 7 or
/// [`LONG_STRING`](find::LONG_STRING). Behind the last look-up are zeros.
type Rounds = [u8; 4];

/// If a literal and a byte together cost so many 16ths of a bit or less on average, that's cheap. In some texts, a literal costs as much as
/// in tables of numbers, but there are few of them, because matches take most of the bytes.
const CHEAP: u32 = 162;
/// So much comes on top if every other symbol is a match of 3 bytes, which only happens in tables of numbers. It also does where literals
/// have been expensive, because each change of the look-ups costs matches: their tables have to be filled again.
const MORE: u32 = 30;

/// How much work goes into the search: the look-ups where literals are expensive, those where they are cheap, and those where they
/// are cheap in data that isn't known yet. The tables stay the same. In texts, literals are cheap, and short matches are rarely
/// worth it, so look-ups are for longer strings there.
///
/// Behind them is how many entries the table of each look-up has, as a power of 2. With fewer than 65,536, most save little time and miss
/// many matches. But look-ups for 3 bytes in data that isn't known yet are only there for some 16 KB, and the fourth one is for longer
/// matches, of which the others find most, too.
pub(crate) type Effort = [Rounds; 4];

/// Level 4 and those after it. Each one makes the output smaller, and takes longer. With level 5, only texts get a second look-up,
/// because it does more for most of them than for programs. Level 8 has one more short string for programs, and a long one for texts.
pub(crate) static LEVELS: [Effort; 5] = [
    [[3, 0, 0, 0], [5, 0, 0, 0], [5, 3, 0, 0], [16, 13, 0, 0]],
    [[3, 0, 0, 0], [4, 6, 0, 0], [4, 6, 3, 0], [16, 16, 13, 0]],
    [[3, 5, 0, 0], [4, 6, 0, 0], [4, 6, 3, 0], [16, 16, 13, 0]],
    [[3, 5, 7, 0], [3, 5, 7, 0], [3, 5, 7, 0], [16, 16, 16, 0]],
    [[3, 4, 5, 7], TEXT, TEXT, [16, 16, 16, 15]],
];
const TEXT: Rounds = [3, 5, 7, find::LONG_STRING];

zeroable! {
    #[repr(C)]
    pub(crate) struct Middle {
        /// The offset of the last match if that went as far as it could, or 0
        goes_on: usize,
        /// The chunk that the rest is about
        chunk: Chunk,
        prices: Prices,
        path: Path,
        /// What there is to know about the match at each position of the chunk: see [`PRICE`](price::PRICE)
        matches: find::List<u8>,
        longs: Longs,
        lists: Lists,
        found: Found,
    }
}

/// The matches of a part of the input
type Lists = Matches<[u32; 3 * LIST]>;

impl Lists {
    /// The offset of the last match if it ends here, or 0
    fn offset_at(&mut self, end: usize) -> usize {
        let last = self.count % LIST;
        let [_, ends, offsets] = self.parts::<LIST>();
        if last > 0 && ends[last] as usize == end { offsets[last] as usize } else { 0 }
    }

    /// The last match, which ends at `start`, goes on to `end`. If it was in another part, this makes a new one.
    fn go_on(&mut self, start: usize, end: usize, offset: usize) {
        let last = self.count.max(1) % LIST;
        let new = self.count == 0;
        self.count = last;
        let [starts, ends, offsets] = self.parts::<LIST>();
        if new {
            (starts[1], offsets[1]) = (start as u32, offset as u32);
        }
        ends[last] = end as u32;
    }

    /// The last matches may go on behind the end of the input, or even begin there.
    #[inline(always)]
    fn cut(&mut self, end: u32) {
        let mut i = self.count % LIST;
        let [starts, ends, _] = self.parts::<LIST>();
        while i > 0 {
            no_unrolling();
            ends[i] = ends[i].min(end);
            if starts[i] + MIN_MATCH as u32 <= ends[i] {
                break;
            }
            i -= 1;
        }
        self.count = i;
    }
}

zeroable! {
    /// A chunk of the input
    #[derive(Clone, Copy)]
    struct Chunk {
        /// Where it is in the input
        from: usize,
        /// Where it is in the stream. A chunk never goes on behind the window's end.
        position: usize,
        size: usize,
    }
}

impl Chunk {
    /// The next one if so many bytes are left, which is at least one
    fn new(from: usize, position: usize, left: usize) -> Chunk {
        Chunk { from, position, size: left.min(CHUNK).min(WINDOW - position % WINDOW) }
    }

    /// Where the last segment ends that is used
    #[inline(always)]
    fn end(&self) -> usize {
        self.size.next_multiple_of(ROWS)
    }
}

/// Every `step`th number from 0 on that is less than `end`. (`step_by` would first divide, to find out how many there are.)
#[inline(always)]
fn every(step: usize, end: usize) -> impl Iterator<Item = usize> {
    let mut next = 0;
    core::iter::from_fn(move || {
        let at = next;
        next += step;
        (at < end).then_some(at)
    })
}

/// How many registers a row takes if each has so many `lanes`. A short chunk has all of its segments in the first one.
#[inline(always)]
fn parts(size: usize, lanes: usize) -> usize {
    if lanes == LANES || size <= lanes * ROWS { 1 } else { LANES / lanes }
}

impl Middle {
    /// The finder for long matches gets the memory of the tables. The two take turns, and this one fills them whenever it begins.
    pub(crate) fn repeats(&mut self) -> &mut Repeats {
        crate::mem::seen_as(&mut self.found.tables)
    }

    #[inline(never)]
    pub(crate) fn compress(&mut self, cpu: Cpu, effort: &Effort, stream: &mut Stream) -> Result<(), NoSpace> {
        let Segment { input, mut from, closed, known, .. } = stream.segment;
        if from == 0 {
            self.found.start(&effort[3], if closed { input.len() } else { usize::MAX });
            stream.forget();
            // Tables of numbers have cheap literals like texts, but many matches of 3 bytes, and only look-ups can tell. So where the
            // data begins or changes, these are for both kinds, unless it begins with bytes from 9 to 127 like a text: there, they
            // would take up to 30% longer. Behind a dictionary, short matches are worth it in short texts, too.
            let first = u64::from_ne_bytes(*input.first_chunk().unwrap_or(&[0; 8]));
            let number = (first | first.wrapping_sub(0x0909_0909_0909_0909)) & 0x8080_8080_8080_8080 != 0;
            self.prices.effort = 1;
            self.prices.update(stream, number | known);
            self.goes_on = 0;
        }
        if known {
            self.goes_on = 0;
        }
        (stream.learns, stream.price) = (true, 500); // The time for a block matters less here.
        self.lists.count = 0;
        // There's nothing in front of the first bytes of a stream to compare. So they aren't part of any chunk.
        let mut next = from.max(find::FRONT).min(input.len());
        // How far the matches go, which can be behind the last chunk's end. What is known needs none. Positions in front of
        // `useful` don't have to get into the tables.
        let (mut at, mut useful) = (if known { input.len() } else { next }, 0);
        loop {
            let same = self.repeated(&input[..input.len().min(from + BLOCK_MAX - CHUNK)], at);
            if same > 0 {
                self.lists.go_on(at - from, at + same - from, self.goes_on);
                at += same;
                // Whatever comes later finds its matches in the last one of the repeated parts.
                useful = at - self.goes_on;
            }
            if next < input.len() {
                let rounds = &effort[(self.prices.effort as usize).min(2)];
                let left = input.len() - next;
                self.chunk = Chunk::new(next, stream.segment.base + next, left);
                self.found.chunk(cpu, rounds, input, &self.chunk, useful);
                next += self.chunk.size;
                if at < next {
                    prof!(ends, long::find(cpu, self, left));
                    prof!(price, price::price(cpu, self));
                    prof!(path, path::find(cpu, self));
                    at = prof!(walk, path::walk(cpu, self, at, from, input.len()));
                    self.goes_on = self.lists.offset_at(input.len().min(next + MAX_MATCH) - from);
                }
            }
            let done = next == input.len();
            if done && !known || next + CHUNK > from + PART && at < input.len() {
                self.lists.base = from;
                prof!(encode, stream.add(&self.lists, at))?;
                prof!(prices, self.prices.update(stream, stream.changed));
                (from, self.lists.count) = (at, 0);
            }
            if done || stream.long {
                return Ok(());
            }
        }
    }

    /// For how many bytes the last match goes on from `at` to the end of this input, or 0 if they aren't worth it to leave out
    /// the search
    fn repeated(&self, input: &[u8], at: usize) -> usize {
        if self.goes_on == 0 || self.goes_on > at || at > input.len() {
            return 0;
        }
        let same = super::batches::equal(input, input.len(), at, self.goes_on);
        if same < REPEAT { 0 } else { same }
    }
}
