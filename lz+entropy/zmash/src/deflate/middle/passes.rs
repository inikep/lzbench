//! The level above these: the nearest match of each length up to 16 and a longer one for each position, and the cheapest way through
//! all of them, in two passes
//!
//! 1. [`rows`] finds the matches of a region.
//! 2. [`ways`] finds the cheapest way through each group of 4096 positions. The first pass goes backward through the groups, and only
//!    through a part of each, to see which symbols come. The last pass goes forward. Its prices come from the symbols of the groups around,
//!    above all of the next few, and it knows what it costs to go on behind each group.
//! 3. The last pass gives its matches to the stream, which makes blocks of them.
use super::rows::{FRONT, LONGEST, REGION, Rows};
use super::simd::*;
use super::ways::{self, BEHIND, GROUP, LITERAL, PLACES};
use super::*;
use crate::cpu::hidden;
use crate::deflate::batches::equal;
use crate::deflate::tables::length_slot;
use crate::deflate::tokens::{LENGTHS, OFFSETS};
use crate::mem::Heap;
#[cfg(test)]
use crate::mem::{Junk, spoil};
use core::mem::offset_of;

/// How often it looks for the cheapest way
const PASSES: usize = 2;
const GROUPS: usize = REGION / GROUP;
/// With so many bytes, a stream gets large tables.
pub(crate) const LARGE: usize = 1 << 14;
/// Messages with fewer bytes than this get the prices of the static codes, because nearly all of them become blocks with these.
const SHORT: usize = 128;
/// What each symbol adds to its count. With each group, a count gets smaller by an eighth, so it needs some bits for fractions.
const ONE: u32 = 256;
type Counts = [u32; 512];
/// A group has at most a third as many matches.
const LIST: usize = GROUP / 2;
const _: () = assert!(LIST > GROUP / MIN_MATCH + 1 + Matches::SLACK);

zeroable! {
    /// The first numbers are what all others need, and each list begins where a page of memory does: the shortest code has these places.
    #[repr(C)]
    pub(crate) struct Passes {
        /// How often each symbol came in the groups that the pass has been through, times [`ONE`] or more, and less with each group. There
        /// are more numbers than symbols.
        counts: Counts,
        /// The price of each symbol with its extra bits, and behind them those of all lengths - 3
        pub(super) prices: [u8; 2016],
        /// So many passes are left.
        passes: usize,
        /// The number of the first position in [`Rows::bytes`], which are [`FRONT`] more than those of the region. It may go around.
        first: u32,
        /// The smallest tables have 64 * 2^bits sets.
        bits: u32,
        /// The matches of a group
        matches: Matches<[u32; 3 * LIST]>,
        /// How many bytes the step from each position of a group has, or 1 for a literal
        pub(super) steps: [u16; GROUP],
        /// What it costs from there on up to the end of the region, with a [`LITERAL`]
        pub(super) costs: [u16; PLACES],
        pub(super) rows: Rows,
        /// The counts of the first pass for each group and those behind it
        behind: [Counts; GROUPS],
    }
}

// On the heap, a structure of this size begins where a page of memory does. So in 64-bit programs, these lists do that, too.
const _: () =
    assert!(size_of::<usize>() < 8 || offset_of!(Passes, steps) % 4096 == 0 && offset_of!(Passes, rows) % 4096 == 0);

simd! {
    pub(crate) fn compress(cpu, work: &mut Passes, stream: &mut Stream) -> Result<(), NoSpace> {
        let Segment { input, mut from, closed, known, .. } = stream.segment;
        // The finder for long matches never takes over: it would give text back, and the next region would begin there.
        (stream.price, stream.least) = (300, u32::MAX);
        if from == 0 {
            work.guess(input);
            work.first = WINDOW_SIZE as u32 + 1;
            // Smaller tables save more time and memory than what they miss is worth. With 64 KB, it's half of all sets. A stream begins with
            // the ones for 4 KB, until there is so much that all of it gets into larger ones.
            let len = if closed {
                input.len()
            } else if known || input.len() >= LARGE {
                1 << 17
            } else {
                4096
            };
            work.bits = ((len - (len >> 16)) as u32 | 512).ilog2().min(16) - 9;
        }
        loop {
            let size = prof!(search, work.rows.find(&mut work.first, work.bits, cpu, input, from, known));
            if !known {
                work.matches.base = from;
                // What isn't known yet costs as much as the end, which is nothing. So the first pass lets matches go on there.
                for costs in work.costs.as_chunks_mut::<16>().0.iter_mut().take(size / 16 + 1) {
                    no_unrolling();
                    *costs = [LITERAL; 16];
                }
                work.costs[size + 1..][..BEHIND].fill(ways::FAR);
                work.passes = PASSES;
                while work.passes > 0 {
                    let mut i = 0;
                    let mut at = 0;
                    // An empty segment also needs a block.
                    loop {
                        // Otherwise, the compiler would write all this once for each pass.
                        let last = hidden(work.passes) == 1;
                        let group = (if last { i } else { size.saturating_sub(1) / GROUP - i }) % GROUPS;
                        let start = group * GROUP;
                        // The first pass is only there for the prices, so a part of each group is enough: an eighth of it if the input has
                        // more than 64 KB, a quarter above 32 KB, and otherwise half. In the two smaller ones, each symbol counts twice.
                        let less = if last { 0 } else { work.bits.max(5) - 4 };
                        let end = size.min(start + (GROUP >> less));
                        let behind = &mut work.behind[group];
                        let counts = if last {
                            for (behind, counts) in behind.as_chunks_mut::<8>().0.iter_mut().zip(work.counts.as_chunks::<8>().0) {
                                no_unrolling();
                                behind.iter_mut().zip(counts).for_each(|(behind, count)| *behind += count);
                            }
                            behind
                        } else {

                            &work.counts
                        };
                        let table = (end < SHORT).then_some(&stream.constants.table);
                        prof!(price, ways::set(&mut work.prices, counts, table));
                        prof!(find, ways::find(cpu.into(), work, start, end));
                        at = prof!(walk, work.walk(input, at.max(start), end, ONE << (less / 2)));
                        i += 1;
                        if last {
                            prof!(join, stream.add(&work.matches, from + at))?;
                        } else {
                            work.behind[group] = work.counts;
                            at = if group == 0 { size } else { 0 };
                        }
                        if at >= size {
                            break;
                        }
                    }
                    work.passes -= 1;
                }
            }
            work.rows.go_on(size);
            from += size;
            if from >= input.len() {
                return Ok(());
            }
        }
    }
}

impl Passes {
    pub(crate) fn new() -> Option<Heap<Passes>> {
        Heap::new()
    }

    /// Puts junk into all that an earlier stream may have changed.
    #[cfg(test)]
    pub(crate) fn spoil(&mut self, junk: &mut Junk) {
        spoil(self, junk);
        self.rows.after_junk();
    }

    /// Guesses how often each symbol comes: of the literals, mostly those that are among the first bytes. If all of them cost the same,
    /// noise with few symbols would become matches, and its literals would look expensive from then on.
    #[inline(always)]
    fn guess(&mut self, input: &[u8]) {
        let (literals, others) = self.counts.split_at_mut(256);
        for (literal, other) in literals.iter_mut().zip(others) {
            no_unrolling();
            (*literal, *other) = (1, 40);
        }
        for &byte in input.iter().take(1024) {
            no_unrolling();
            literals[byte as usize] = ONE;
        }
    }

    /// Goes on along the way from a position until it comes to the end of a group or behind it. Counts the symbols of that group, each
    /// as `one`, and lists its matches. Returns where that is.
    #[inline(always)]
    fn walk(&mut self, input: &[u8], mut at: usize, to: usize, one: u32) -> usize {
        let Passes { rows, steps, counts, matches, .. } = self;
        for count in counts.iter_mut() {
            no_unrolling();
            *count -= *count >> 3;
        }
        matches.count = 0;
        while at < to {
            no_unrolling();
            let (here, place) = (matches.base + at, at % REGION);
            let (mut symbol, mut len) = (rows.bytes[FRONT + place] as usize, steps[at % GROUP] as usize);
            if len > 1 {
                // All longer ones have the same row.
                let row = (len - 1).min(LONGEST);
                let by = rows.near[row][WINDOW_SIZE + place] as usize + 1;
                let offset = rows.symbols_at(place)[row.wrapping_sub(2) % 16];
                // Now and then, two strings have the same hash value, or one has that of an empty entry. One that is too far away never
                // comes here, because of its price, but this doesn't have to rely on that.
                if by <= here && by <= WINDOW_SIZE && equal(input, here + len, here, by) == len {
                    symbol = LENGTHS + length_slot(len.wrapping_sub(MIN_MATCH)).0;
                    counts[(OFFSETS + offset as usize) % 512] += one;
                    matches.count += 1;
                    let i = matches.count % LIST;
                    let [starts, ends, offsets] = matches.parts::<LIST>();
                    (starts[i], ends[i], offsets[i]) = (at as u32, (at + len) as u32, by as u32);
                } else {
                    len = 1;
                }
            }
            counts[symbol % 512] += one;
            // Whatever the steps say, this ends.
            at += len.max(1);
        }
        at
    }
}
