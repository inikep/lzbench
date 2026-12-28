//! The fast levels for CPUs that have no SIMD instructions, or for which there is no version of its own
//!
//! They take the first match that they find, and go on behind it. Two positions are looked up at once, and the longer match of both
//! counts, so that there is only one branch that the CPU can guess wrong: whether there is a match. It gets as long as it can be in
//! both directions. The levels after the first one also have a table for 6 bytes, which finds longer matches. Where the tables know
//! nothing, the offset of the last match gets a chance.
//!
//! The tables have positions in the stream, modulo 64 KB. If one is too old, then it leads to some other place that isn't too far
//! away. The bytes there decide whether it's a match.
use super::NoSpace;
use super::batches::{self, Batch, Found, MATCHES, ROOM, Space, equal};
use super::block::Stream;
use crate::common::*;
use core::hint::{black_box, select_unpredictable as pick};
use core::mem::replace;

#[cfg(test)]
mod tests;

zeroable! {
    /// Memory for the match finder
    pub(crate) struct FastPlain {
        tables: [Table; 2],
        space: Space,
    }
}

/// Where some bytes were last, for each hash
type Table = [u16; 1 << HASH_BITS];
const HASH_BITS: u32 = 14;
/// Places in a window have 16 bits.
const PLACES: usize = 1 << 16;
/// About so many bytes are done at once.
const BATCH: usize = 16 << 10;

/// The first table is for 4 bytes, and the second one for 6. A hash is the highest bits of the bytes times one of these.
const FACTORS: [u64; 2] = [0x7f4a_7c15 << 32, 0xb979_7f4a_7c15 << 16];

/// Drops what the last matches have behind the position `end` of the batch.
#[inline(never)]
pub(super) fn cut(found: &mut Found, end: u32) {
    // What stands in front of the first one ends at 0.
    let mut count = found.count % MATCHES;
    let [starts, ends, _] = found.parts::<ROOM>();
    while ends[count % MATCHES] > end {
        if starts[count % MATCHES] + MIN_MATCH as u32 <= end {
            ends[count % MATCHES] = end;
        } else {
            count -= 1;
        }
    }
    found.count = count;
}

impl FastPlain {
    /// Compresses the segment with one table or with both.
    #[inline(never)]
    pub(crate) fn compress(&mut self, fastest: bool, stream: &mut Stream) -> Result<(), NoSpace> {
        let FastPlain { tables, space } = self;
        if stream.segment.from == 0 {
            tables[..2 - fastest as usize].as_flattened_mut().fill(0);
        }
        // Data without any matches takes longer and longer steps, but a dictionary doesn't: what isn't in the tables can't help.
        let shift = if stream.segment.known { 31 } else { 7 };
        batches::compress(0, stream, space, &mut move |b, found, _| {
            // Nothing behind the limit may get into the tables: other bytes come there, and then a place would lead to itself, or to one
            // in front of the stream.
            let (text, to) = (b.window, (b.limit - 1).min(b.from + BATCH));
            // Where the next look-ups are, and where the last match ended
            let (mut p, mut last) = (b.from, b.from);
            let mut again = PLACES - found.parts::<ROOM>()[2][0] as usize;
            // As constants, these would take 10 bytes in each place that needs one.
            let factors = black_box(FACTORS);
            while p < to {
                no_unrolling();
                // The best of one place, which gets into the tables, too
                let mut one = |at| {
                    let found = look_up(&mut tables[0], factors[0], b, at);
                    if fastest { found } else { better(found, look_up(&mut tables[1], factors[1], b, at)) }
                };
                let (first, second) = (one(p), one(p + 1));
                let (mut differs, mut back) = better(first, second);
                let mut start = p + (differs != first.0) as usize;
                if (differs as u32 != 0) | (start + back < PLACES) {
                    // The tables have few of the positions inside of a long match. But it often goes on behind a few other bytes, for
                    // example in a page that is nearly the same as one before.
                    (start, back) = (p + 1, again);
                    differs = load64(text, start % PLACES) ^ load64(text, (start + back) % PLACES);
                    // The bytes in front of it have to be in the window, too, see below.
                    if (differs as u32 != 0) | (start + back < PLACES + 8) {
                        p += 2 + (p - last >> shift);
                        continue;
                    }
                }
                let offset = PLACES - back;
                let mut end = start + (differs.trailing_zeros() / 8) as usize;
                if differs == 0 {
                    end += equal(text, b.limit, end, offset);
                }
                // There can be more in front of it, but not in front of the stream. An empty entry leads to the place 0, and all others
                // at least to [`batches::FRONT`], so there are 8 bytes in front of it, or none that could count.
                debug_assert!(start == offset || start - offset >= 8);
                let before = start.wrapping_sub(8);
                let (now, old) = (load64(text, before % PLACES), load64(text, before.wrapping_sub(offset) % PLACES));
                start -= ((now ^ old).leading_zeros() as usize / 8).min(start - last).min(start - offset);
                found.count += 1;
                let i = found.count % MATCHES;
                let [starts, ends, offsets] = found.parts::<ROOM>();
                (starts[i], ends[i], offsets[i]) = (start as u32, end as u32, offset as u32);
                (last, again) = (end, back);
                if end <= b.limit {
                    // Three other positions of the match get into the tables, too.
                    for at in [p + 2, p + 3, end - 1] {
                        no_unrolling();
                        one(at);
                    }
                }
                p = end;
            }
            // Matches can go on behind the end of the input, where there are zeros.
            cut(found, b.limit as u32);
            p.min(b.limit)
        })
    }
}

/// A match: which bits of the next 8 bytes differ, and minus its offset, with 16 bits
pub(super) type Match = (u64, usize);

/// Looks up a place in a table, and puts it there.
#[inline(always)]
fn look_up(table: &mut Table, factor: u64, b: &Batch, at: usize) -> Match {
    debug_assert!(at < b.limit);
    let bytes = load64(b.window, at % PLACES);
    let entry = &mut table[(bytes.wrapping_mul(factor) >> (64 - HASH_BITS)) as usize];
    let position = (b.base + at) as u16;
    let back = (replace(entry, position).wrapping_sub(position) | 0x8000) as usize;
    (load64(b.window, (at + back) % PLACES) ^ bytes, back)
}

/// The one of two matches that is longer, or else the first one
#[inline(always)]
pub(super) fn better(a: Match, b: Match) -> Match {
    let same = |x: u64| x ^ x.wrapping_sub(1); // all bits up to the first that differs
    let better = same(b.0) > same(a.0);
    (pick(better, b.0, a.0), pick(better, b.1, a.1))
}
