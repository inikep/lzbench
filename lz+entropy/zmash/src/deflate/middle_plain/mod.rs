//! The middle levels for CPUs that have no SIMD instructions, or for which there is no version of its own
//!
//! This finds the cheapest way to write the data with the matches that it knows, like [`middle`](super::middle), but with
//! ordinary instructions, and with hardly any branches that depend on the data: nobody can predict where matches are, and a
//! branch that goes the wrong way costs as much as several positions. The input goes through these loops, in parts of 2 KB that
//! end earlier if there's a long match:
//!
//! 1. [`look_up`](Work::look_up) asks a hash table where the bytes at each position were last, compares 8 of them, and writes
//!    down what the match costs. Some platforms have more of these [`TABLES`], and take the longest match of all.
//! 2. [`find`](Work::find) goes backward, and finds the cheapest way from each position to the end. It begins with a literal,
//!    or with the position's own match, or with the same one without its last byte, or with the last match of those behind it, if
//!    that fits the byte here, too. So matches get longer at their start, which is why one candidate for each position is enough.
//! 3. [`walk`] follows the cheapest way, and lists its matches.
/// What a way is. CPUs whose registers have 64 bits can have all about one in a single number.
#[cfg_attr(all(any(target_pointer_width = "64", target_family = "wasm"), not(zmash_narrow)), path = "wide.rs")]
#[cfg_attr(not(all(any(target_pointer_width = "64", target_family = "wasm"), not(zmash_narrow))), path = "narrow.rs")]
mod ways;

use super::NoSpace;
use super::batches::{self, Batch, Found, MATCHES, ROOM, Space, Window, equal};
use super::block::{Stream, by_chance};
use super::fast_plain::{Match, better, cut};
use super::tables::*;
use crate::common::*;
#[cfg(test)]
use crate::mem::{Junk, spoil};
use core::hint::select_unpredictable as pick;
use core::mem::replace;
use core::num::NonZero;
use ways::{BIT, FRONT, LITERAL, Price, Way, price};

/// Places in a window have 16 bits.
const PLACES: usize = 1 << 16;
const BATCH: usize = 1 << 14;
/// A part has so many positions at most. So it never costs more than 16 bits can hold.
const LIST: usize = 1 << 11;
/// A match with so many bytes is taken, whatever it costs, and a part ends in front of it.
const ENOUGH: usize = 64;
/// A table has so many entries, as a power of 2.
const BITS: u32 = 15;
/// How many tables there are at level 8. Levels 6 and 7 use two of them at most, and the lower ones only one. Each is for another
/// number of bytes, so it finds other matches. On x86-64, only old CPUs need this finder, so it has to be small there.
const TABLES: usize = if cfg!(target_arch = "x86_64") { 1 } else { 3 };
/// Look-ups are for 5 bytes instead of 3 where a literal costs so many 16ths of a bit or less on average.
const CHEAP: u32 = 104;

zeroable! {
    pub(crate) struct MiddlePlain {
        work: Work,
        part: Part,
        space: Space,
    }
}

/// More bits than anything can cost that is possible
const NEVER: u32 = 0xffff;
/// What the end of a part costs. A long match that starts there can go on in front of it, and if the next length is cheaper, then this
/// takes something off.
const START: u32 = 64;

zeroable! {
    /// What goes through the loops at once
    #[repr(C)] // What comes first needs less code.
    struct Part {
        /// The place of the first position in the window
        from: usize,
        to: usize,
        /// Where the long match ends that starts there, if there is one
        end: usize,
        offset: usize,
        /// The best way from each position to the end, and behind that [`START`] with the rest of the long match. At first, it's
        /// what the match costs that was found there, without what comes behind it.
        ways: [Way; LIST + 256],
    }
}

zeroable! {
    #[repr(C)]
    struct Work {
        /// The ways that are only a literal, or a match of each length from the place 0, without the price of the offset. This starts
        /// with the length -1, and lengths that no match has cost [`NEVER`].
        literal: [Price; 256],
        length: [Price; 258],
        /// What the look-ups in each table are for, see [`hash`]
        factors: [u64; TABLES],
        /// How many of the tables are in use, if there is more than one
        tables: usize,
        /// What offsets cost, for each 16 of them. They are negative numbers with 16 bits, so only the second half is in use.
        offset: [u8; 1 << 12],
        /// Where the same bytes were last, for each hash value: positions in the stream, modulo 64 KB
        table: [[u16; 1 << BITS]; TABLES],
    }
}

#[cfg(test)]
impl MiddlePlain {
    /// Puts junk into all that an earlier stream may have changed.
    pub(crate) fn spoil(&mut self, junk: &mut Junk) {
        let MiddlePlain { work, part, space } = self;
        spoil(work, junk);
        spoil(part, junk);
        space.spoil(junk);
    }
}

impl MiddlePlain {
    #[inline(never)]
    pub(crate) fn compress(&mut self, level: u32, stream: &mut Stream) -> Result<(), NoSpace> {
        let MiddlePlain { work, part, space } = self;
        if stream.segment.from == 0 {
            if TABLES > 1 {
                work.tables = level as usize / 2 - 1;
            }
            work.table[..work.tables.clamp(1, TABLES)].as_flattened_mut().fill(0);
            (work.factors, space.found.lists[0]) = (*[0, MOST, MORE].first_chunk().unwrap(), 0);
            stream.forget();
        }
        // What is known already says little about what comes next. The time for a block matters less here.
        (stream.learns, stream.price) = (!stream.segment.known, 500);
        batches::compress(0, stream, space, &mut |b, found, stream| {
            // The first ones are smaller, because what the encoder has learned from them changes a lot.
            let (mut at, seen) = (b.from, b.base + b.from);
            let end = b.limit.min(at + seen.clamp(BATCH / 4, BATCH));
            // In texts, short matches are rarely worth it, and hide longer ones. Tables of numbers may have literals that are as
            // cheap, but many short matches with few different offsets. These have to be found once, or nobody would know. So where
            // the data begins or changes, the look-ups are for all matches.
            let sure = stream.has_learned() & !stream.changed;
            let factor = if sure & (work.set(stream) ^ by_chance(3)) { MORE } else { FEW };
            at = at.saturating_sub(replace(&mut found.lists[0], 0) as usize);
            if replace(&mut work.factors[0], factor) != factor {
                // The table has to know by the new hashes what matches can refer to, and nothing that is farther away: how much of
                // that the window has isn't always the same.
                at = b.from.saturating_sub(WINDOW_SIZE);
            }
            let mut start = if stream.segment.known { end } else { b.from };
            loop {
                // This only gets into the table: what the decoder has already, and what is inside of a long match. A match can go on
                // behind the end of the input. If that got into the table, the next segment would find itself there.
                for at in at..start.min(b.limit) {
                    no_unrolling();
                    for t in 0..work.tables.clamp(1, TABLES) {
                        work.table[t][hash(text(b.window, at), 0, work.factors[t])] = (b.base + at) as u16;
                    }
                }
                if start >= end {
                    break;
                }
                work.look_up(b, start, end, part);
                work.find(b.window, part);
                start = walk(part, found, start);
                at = part.to;
            }
            // Matches can go on behind the end of the input, where there are zeros.
            cut(found, b.limit as u32);
            start.min(b.limit)
        })
    }
}

impl Work {
    /// Uses the prices of the latest symbols from now on. Returns whether the look-ups for more bytes are better with them.
    fn set(&mut self, stream: &mut Stream) -> bool {
        let (lens, _, literal) = stream.lengths();
        // Symbols that weren't used get typical prices. If they were expensive, they would never be used again.
        let bits = |len: u8, typical| if len == 0 { typical } else { len as u32 };
        let lengths: &[u8; 32] = lens.litlen.last_chunk().unwrap();
        for i in 0..256 {
            no_unrolling();
            self.literal[i] = bits(lens.litlen[i], 7) as Price * BIT | LITERAL;
            let (slot, extra) = length_slot(i.max(3) - 3);
            // No byte at all is worse than one or two, because more of them in front can make a match of those.
            let bits = match i {
                0 => 2 * NEVER,
                1 | 2 => NEVER,
                _ => bits(lengths[(1 + slot) % 32], 7) + extra,
            };
            self.length[i + 1] = price(bits, i).wrapping_sub(FRONT);
        }
        // If there is no match, then there also is none without its last byte. Behind 255 bytes, the lengths start again from 0, but
        // the way still costs too much when it comes to those that a match can have.
        (self.length[0], self.length[257]) = (self.length[1], price(4 * NEVER, 256));
        for symbol in 6..30 {
            no_unrolling();
            // Each one goes on until the next one starts.
            let start = ((2 + symbol % 2) << offset_extra(symbol)) / 16;
            self.offset[..(1 << 12) - start].fill((bits(lens.offset[symbol], 5) + offset_extra(symbol)) as u8);
        }
        literal <= CHEAP
    }

    /// Lists a match for each position of a part, which goes from `from` to `end` at most, and puts all of them into the table. If a
    /// match has [`ENOUGH`] bytes, then the part ends in front of it.
    #[inline(always)]
    fn look_up(&mut self, b: &Batch, from: usize, end: usize, part: &mut Part) {
        let count = LIST.min(end - from);
        debug_assert!(from + count <= b.limit);
        (part.from, part.to, part.end) = (from, from + count, from + count);
        let text = text(b.window, from);
        // The offset of the last match with more than 8 bytes, and where it ends
        let mut same = [0; 2];
        for i in 0..count {
            no_unrolling();
            let position = (b.base + from + i) as u16;
            // Whether what was there is too old doesn't matter: it leads to some text in front of the position, and what is there
            // decides whether it's a match.
            let mut one = |t: usize| -> Match {
                let entry = &mut self.table[t][hash(text, i, self.factors[t])];
                let back = replace(entry, position).wrapping_sub(position) as usize | 0x8000;
                (load64(text, i) ^ load64(b.window, (from + i + back) % PLACES), back)
            };
            let first = one(0);
            let (differs, back) = (1..self.tables.clamp(1, TABLES)).fold(first, |best, t| better(best, one(t)));
            let place = (from + i + back) % PLACES;
            let len = match NonZero::new(differs) {
                Some(differs) => differs.trailing_zeros() as usize / 8,
                None => {
                    let (at, offset) = (from + i, PLACES - back);
                    debug_assert!(offset <= at); // All that the table has came after the start of the window.
                    if same[0] != offset || at >= same[1] {
                        same = [offset, at + equal(b.window, b.limit, at, offset)];
                    }
                    if same[1] - at >= ENOUGH {
                        (part.to, part.end, part.offset) = (at, same[1], offset);
                        break;
                    }
                    // Then a long match behind the part has at least 3 bytes that aren't in this one.
                    (same[1] - at).min(ENOUGH - 2)
                }
            };
            let offset = self.offset[(back >> 4) % (1 << 12)] as Price * BIT;
            part.ways[i] = ways::new(self.length[1 + len % 256] + offset, place, back);
        }
    }
}

/// What the bytes at a position are multiplied with for a hash. The ones that don't count are too high for the result.
const FEW: u64 = 0x9e37_79b9_7f4a_7c15 << 40;
const MORE: u64 = 0x9e37_79b9_7f4a_7c15 << 24;
const MOST: u64 = 0x9e37_79b9_7f4a_7c15 << 8;

/// The hash of the bytes at a place
#[inline(always)]
fn hash(text: &[u8; LIST + 8], i: usize, factor: u64) -> usize {
    (load64(text, i).wrapping_mul(factor) >> (64 - BITS)) as usize
}

/// The bytes from a place on that a part can have, and some more
#[inline(always)]
fn text(window: &Window, from: usize) -> &[u8; LIST + 8] {
    window[from.min(size_of::<Window>() - LIST - 8)..].first_chunk().unwrap()
}

/// Goes through a part from its end.
struct Lane {
    /// The best way from the last position. If that begins with a match, then this only has the cost.
    next: Way,
    /// The best way from there that begins with a match
    last: Way,
}

impl Part {
    /// Prepares what is behind the end.
    #[inline(always)]
    fn lane(&mut self) -> Lane {
        let next = ways::new(START as Price * BIT, 0, 0);
        let (mut way, mut less, mut last) = (next, 0, ways::NONE);
        if self.end > self.to {
            // The long match can go on in front of its place, too, for nothing.
            let first = price(START, ENOUGH).wrapping_sub(FRONT);
            last = ways::new(first, self.to.wrapping_sub(self.offset), PLACES - self.offset);
            (way, less) = (last, price(0, ENOUGH - 1).wrapping_sub(price(0, ENOUGH)).wrapping_add(FRONT));
        }
        // Other matches can end behind its first bytes. There, its rest is the only way.
        for to in &mut self.ways[(self.to - self.from).min(LIST)..][..256] {
            no_unrolling();
            *to = way;
            way = ways::add(way, less);
        }
        Lane { next, last }
    }
}

/// Lists the matches on the cheapest way from `at` on, with the long one. Returns where the last one ends, or the part.
#[inline(never)]
fn walk(part: &Part, found: &mut Found, mut at: usize) -> usize {
    let mut n = found.count;
    let [starts, ends, offsets] = found.parts::<ROOM>();
    let way = |at: usize| *crate::common::part(&part.ways, (at - part.from) % (2 * LIST));
    let long = part.end > part.to;
    let to = part.to + if long { ENOUGH } else { 0 };
    while at < to {
        at += ways::literals(way(at));
        let (len, offset) = ways::read(way(at), at);
        let end = at + len;
        let next = (n + 1) % MATCHES;
        // Places in front of the start of the stream look like those at the end of the window.
        let start = at.max(offset);
        (starts[next], ends[next], offsets[next]) = (start as u32, end as u32, offset as u32);
        n += (end >= start + MIN_MATCH) as usize;
        at = end;
    }
    if long {
        // The last match only has the first bytes of the long one.
        at = part.end;
        ends[n % MATCHES] = at as u32;
    }
    found.count = n;
    at
}
