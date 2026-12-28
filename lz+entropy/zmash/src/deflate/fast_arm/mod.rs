//! The match finder of the fast levels on ARM. It is made for CPUs that can do 8 to 10 things per cycle, but lose 15 to 20
//! cycles whenever they guess a branch wrong. So hardly any branch depends on the data, apart from the ends of loops:
//! instead, each pass does the same to all places of the input, many of them at once. WebAssembly with SIMD has it, too.
//!
//! The input is cut into batches of 16 KB, and there are five passes over each of them:
//!
//! 1. [`find`](neon::find): the last position with the same 4 bytes, from a hash table, for one of each 1, 2 or 3
//!    positions. Most hits in a row belong to the same match, so only those with a new offset go into a list.
//! 2. [`compare`](neon::compare): where the match around each hit starts and ends, as far as 32 bytes show that.
//! 3. [`choose`](neon::choose): which ones are worth it, from the first hit to the last one. This is a dynamic program that only
//!    remembers a few ways, for 32 parts of the list at once. Where there are only a few different bytes, literals have short
//!    codes, so matches have to be longer there.
//! 4. [`trace`](neon::trace): the best way, from its end to its start.
//! 5. [`collect`](neon::collect): the matches on that way, and where the longer ones really end.
use super::NoSpace;
use super::batches::{self, Batch, Found, POSITION_BITS, ROOM, ROUND, Space, Table, Window};
use super::block::Stream;
use crate::common::*;
use crate::cpu::Neon;

mod neon;
#[cfg(test)]
mod plain;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "wasm32")]
mod wasm;

/// The first pass looks at 8 slots of 1, 2 or 3 positions at once, so this is a multiple of 48.
const BATCH: usize = (1 << 14) / 48 * 48;
/// It goes less than 24 bytes beyond the end of the input.
const _: () = assert!(24 <= ROUND);
/// The place of a hit is the first one of its slot. The bytes that get compared begin so many before it, and there are 32 of
/// them. The 16th one is in the match wherever in the slot the 4 bytes are that were looked up. The first one only makes this
/// simpler: it doesn't count.
const BACK: usize = 12;

/// The table has 2 to the power of so many entries. Above their positions are some more bits of the hash.
const HASH_BITS: u32 = 14;
/// Multiplier for the hash of 4 bytes
const FACTOR: u32 = 0x9e37_79b1;

/// The list gets cut into so many parts of the same size.
const LANES: usize = 32;
/// Each part has so many hits, or a multiple of that.
const ROWS: usize = 8;
/// There are never more hits in a batch.
const HITS: usize = 1 << 14;
const _: () = assert!((BATCH + 8).next_multiple_of(ROWS * LANES) <= HITS);
/// Room for so many hits, and for those that fill the lanes
type List<T> = [T; HITS + ROWS * LANES];

/// Each part of the first pass is so many rounds behind the one before. So what one of them stores is in the cache when the next one
/// loads it: no CPU has to put it together from several stores that aren't done yet.
const DELAY: usize = 4;
/// What there is in the slots of rounds that don't exist, and the entry of the table that they empty
const NONE: u32 = 0x8080_8080;
#[cfg(test)]
const SPARE: usize = (NONE >> (32 - HASH_BITS)) as usize;
/// 8 slots on their way through that pass
#[derive(Clone, Copy)]
struct Slots {
    /// The upper halves of their hashes
    hash: [u64; 2],
    /// Their new entries in the table, and those that were there before
    new: [[u32; 4]; 2],
    old: [[u32; 4]; 2],
}

/// The hits of a batch. All places in here are less by [`BACK`] than those in the window.
struct Hits {
    /// The first place of the hit's slot
    here: List<u16>,
    /// The same, less by the offset
    there: List<u16>,
    /// What the second pass finds out, in two bytes, where the bytes that got compared have the numbers from 0 to 31:
    ///
    /// - how many bytes in front of number 16 are in the match, up to 15, plus 16 times the distance from the hit before, in
    ///   slots, or [`FAR`] if that is more
    /// - the last one in the match, times 8, plus how much less than [`Batch::cost`] it costs because it is near
    ///
    /// So the second byte is what the match is worth, in eighths of a literal, if nothing else covers any of the bytes.
    reach: List<[u8; 2]>,
}
/// This stands for all distances from so many slots on.
const FAR: usize = 15;
/// How much less than [`Batch::cost`] a match costs for each leading zero in the upper byte of its offset, in sixteenths. What is less
/// than one of the units of the cost gets lost.
const CHEAPER: u8 = 13;

/// What the third pass finds out. The first row is for the first hit of each lane, and so on.
struct Rows {
    /// Until then, that's where the pass puts the two bytes of each hit.
    both: [Row; HITS / LANES + ROWS],
    /// The result of the fourth pass: a bit for each hit of 8 rows
    taken: [[u8; LANES]; HITS / LANES / 8],
}

/// For each lane, all ones if the match is worth it, and the way before it: 0 for the best one until then, -1 for the second, -2
/// for the third
type Row = [[u8; LANES]; 2];

/// The hits of a batch that were chosen, and more about them
struct Chosen {
    here: [u16; CHOSEN],
    there: [u16; CHOSEN],
    reach: [[u8; 2]; CHOSEN],
    /// The last place in the match, as in the window
    end: [u16; CHOSEN],
    /// The numbers of those that go on behind the bytes that were compared
    long: [u16; CHOSEN],
}
/// Each one has at least 3 bytes that those before it in its lane don't have. In tables of numbers, it can also be 2, but not twice in a
/// row. So this is more than enough.
const CHOSEN: usize = (1 << 13) + 8;
const _: () = assert!((BATCH + LANES * 32) * 2 / 5 + LANES + 16 < CHOSEN);

zeroable! { @check Slots { hash: [u64; 2], new: [[u32; 4]; 2], old: [[u32; 4]; 2] } }
zeroable! { @check Hits { here: List<u16>, there: List<u16>, reach: List<[u8; 2]> } }
zeroable! { @check Rows { both: [Row; HITS / LANES + ROWS], taken: [[u8; LANES]; HITS / LANES / 8] } }
zeroable! { @check Chosen { here: [u16; CHOSEN], there: [u16; CHOSEN], reach: [[u8; 2]; CHOSEN], end: [u16; CHOSEN], long: [u16; CHOSEN] } }
zeroable! {
    /// What the passes work with, apart from the table
    #[repr(C)]
    struct Work {
        /// The last one is for rounds that don't exist.
        slots: [Slots; 2 * DELAY + 1],
        rows: Rows,
        hits: Hits,
        chosen: Chosen,
    }
}
zeroable! {
    // The compiler chooses the order, with `used` at the end. Right behind `table`, it would move the others by 8 bytes, and levels 1 to 3
    // would take up to 3% longer on Apple's CPUs.
    pub(crate) struct FastArm {
        table: Table,
        /// Where in the table the last segment has ended, see [`batches::shift`]
        used: u64,
        work: Work,
        space: Space,
    }
}

impl FastArm {
    /// Looks up one of `step` positions: 1, 2 or 3.
    #[inline(never)]
    pub(crate) fn compress(&mut self, step: usize, stream: &mut Stream) -> Result<(), NoSpace> {
        let known = stream.segment.known;
        let FastArm { table, used, work, space } = self;
        let shift = batches::shift(table, used, &stream.segment);
        batches::compress(step, stream, space, &mut |b, found, _| {
            let to = b.limit.min(b.from + BATCH);
            let step = b.step as usize;
            let count = prof!(find, find(step, b, shift.wrapping_add(b.base as u32), to, table, work));
            count!(rounds, (to - b.from).div_ceil(8 * step));
            count!(hits, count);
            if count != 0 && !known {
                prof!(compare, compare(b, count, &mut work.hits));
                let n = fill(count, &mut work.hits);
                count!(segments, n);
                prof!(choose, choose(b, n, work));
                prof!(trace, trace(n, work));
                prof!(collect, collect(b, to, n, count, work, found));
            }
            to
        })
    }
}

#[inline(always)]
fn find(step: usize, b: &Batch, base: u32, to: usize, table: &mut Table, work: &mut Work) -> usize {
    neon::find(Neon::get(), step, b, base, to, table, work)
}
#[inline(never)]
fn compare(b: &Batch, count: usize, hits: &mut Hits) {
    neon::compare(Neon::get(), b, count, hits)
}
#[inline(never)]
fn choose(b: &Batch, n: usize, work: &mut Work) {
    neon::choose(Neon::get(), b, &work.hits, n, &mut work.rows)
}
#[inline(never)]
fn trace(n: usize, work: &mut Work) {
    neon::trace(Neon::get(), n, &mut work.rows)
}
#[inline(never)]
fn collect(b: &Batch, to: usize, n: usize, count: usize, work: &mut Work, found: &mut Found) {
    neon::collect(Neon::get(), b, to, n, count, work, found)
}

/// Fills the lanes with hits that are never worth it. Returns how many each lane has.
fn fill(count: usize, hits: &mut Hits) -> usize {
    set_bytes(&mut hits.reach.as_flattened_mut()[2 * (count % HITS)..][..2 * ROWS * LANES], 0);
    count.div_ceil(ROWS * LANES) * ROWS
}
