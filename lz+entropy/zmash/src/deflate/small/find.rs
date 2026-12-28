//! Finds the matches of a small input, and chooses among them.
//!
//! It goes through the text in chunks, and through each chunk in stages. Each stage is a loop of its own, without branches
//! that depend on the data, because in small inputs those are hardly ever predicted:
//!
//! 1. `hash` hashes the 3 bytes at each position.
//! 2. `lookup` asks the hash table at each position, and stores the position there.
//! 3. `hits` checks which answers have the right 3 bytes. A match makes a row of hits at the same distance.
//! 4. `last_hits` lists where these rows end, and `measure` compares the bytes on both sides, which gives whole matches.
//! 5. `choose` finds the cheapest way through the chunk, from its last match to its first.
//! 6. `walk` goes along that way, and makes the list of its matches.
use super::super::block::{Matches, Segment};
use super::super::lanes::*;
use super::super::tokens::{List, list_len};
use crate::common::*;
use crate::cpu::hidden;
#[cfg(test)]
use crate::mem::{Junk, spoil};
use core::hint::select_unpredictable as pick;

/// The largest input, and the most new bytes in a segment of a stream that have to be compressed
pub(in crate::deflate) const MOST: usize = 4096;
/// The most new bytes that only have to get known. This is also how much of a stream the finder knows at least.
pub(in crate::deflate) const LIMIT: usize = 16384;
/// So much of the text stays if there is no room for more bytes behind it.
const KEEP: usize = LIMIT - BEFORE;
/// Room for a match that ends at each position of a chunk, and one for the end of the way
const LIST: usize = 2048;
const CHUNK: usize = LIST - 64;
/// How many bytes behind a hit a match can have at most, or a few more. Otherwise, some texts would take very long.
const FURTHER: usize = 1024;
const HASH_BITS: u32 = 12;
/// Room around the text, so that loads don't have to look out for its ends
const BEFORE: usize = 8;
const BEHIND: usize = 4096;
const TEXT: usize = 2 * LIMIT;
type Text = [u8; TEXT + BEHIND];

zeroable! {
    /// With the numbers in front, compilers need fewer bytes to get at them.
    #[repr(C)]
    pub(crate) struct Finder {
        /// The length of `text`
        len: usize,
        /// Where the text begins in the table. Everything before it doesn't count any more, so it needn't be cleared.
        base: usize,
        /// How many literals and matches the new bytes are with those of the `way`
        pub(in crate::deflate) tokens: usize,
        /// The matches of the chunk in the order of their last hits: start, end, distance, and the number of the one that the way goes
        /// on with
        matches: [[u16; 4]; LIST],
        /// The matches of the way through the whole text, for the block encoder: start, end and distance
        way: Matches<[u32; 3 * WAY]>,
        /// For each hash value the last key that had it, which is hash value << 16 | position since the table was cleared
        table: [u32; 1 << HASH_BITS],
        /// The hash values of even and of odd positions
        hashes: [[u16; LIST / 2]; 2],
        /// How far back the last key with the same hash value was, or some number above all distances if there is none.
        /// Each entry has two little-endian numbers, for two positions.
        back: [[u8; 8]; LIST / 2],
        /// The distances of hits, and 0 for everything else
        hits: [u16; 2 * LIST],
        /// The input, or the last part of a stream
        text: Text,
        /// Where rows of hits end
        last: [u16; 2 * LIST],
        /// For the tokens of a segment
        list: List<[[u8; 4]; list_len(MOST)]>,
    }
}
/// More than there can be, with the room that [`Matches`] need
const WAY: usize = 1703;
const _: () = assert!(WAY > MOST.div_ceil(3) + 2 * Matches::SLACK);
/// With 64 bits, the arrays behind them are at multiples of 4096. 64-bit ARM takes one instruction for such an address, and two for most
/// others. Those that a loop needs at the same time are apart in a cache with 2 ways of 16 KB.
const _: () = assert!(size_of::<usize>() == 4 || core::mem::offset_of!(Finder, table).is_multiple_of(4096));

/// For each mask of 4 bits, the numbers of those that are set, in 16 bits each, and on top how many there are
const SET: [u64; 16] = {
    let (mut set, mut i) = ([0; 16], 0);
    while i < 4 * 16 {
        let (mask, bit) = (i % 16, i as u64 / 16);
        if mask >> bit & 1 != 0 {
            let count = set[mask] >> 61;
            set[mask] += (bit << (16 * count)) + (1 << 61);
        }
        i += 1;
    }
    set
};

/// The way through a chunk ends here, instead of with the number of a match.
const END: usize = LIST - 1;

#[cfg(test)]
impl Finder {
    /// Puts junk into all that an earlier stream may have changed. The table has keys of any texts before.
    pub(in crate::deflate) fn spoil(&mut self, junk: &mut Junk) {
        spoil(self, junk);
        self.len %= TEXT - BEFORE;
        self.base %= 0xffff - self.len;
        for (slot, key) in self.table.iter_mut().enumerate() {
            // There can also be something at the position behind the end.
            let position = *key % (self.base + self.len + 1) as u32;
            let hash = slot as u32 * 16 + (*key >> 28);
            *key = if position == 0 { 0 } else { hash << 16 | position };
        }
    }
}

impl Finder {
    /// The matches of the last segment, and room for its tokens
    #[inline(always)]
    pub(in crate::deflate) fn matches(&mut self) -> (&Matches, &mut List) {
        (&self.way, &mut self.list)
    }

    /// Finds the matches of a segment with at most [`MOST`] new bytes, and a way through them. What was in front of it in the
    /// stream has to have gone through the same finder before, or the last [`LIMIT`] bytes of that. If the new bytes are `known`,
    /// they only have to get into the table, and there can be [`LIMIT`] of them.
    // 64-bit ARM has enough registers for it within its caller, where it takes fewer bytes.
    #[cfg_attr(not(target_arch = "aarch64"), inline(never))]
    pub(in crate::deflate) fn find(&mut self, segment: &Segment) {
        let (new, whole) = (segment.input.get(segment.from..).unwrap_or_default(), segment.from == 0);
        let mut from = if whole { 0 } else { self.len };
        // With exactly as many, the end would be marked at the start: the places are numbers below TEXT.
        if from + new.len() >= TEXT - BEFORE {
            from = KEEP;
            self.text.copy_within((self.len - from) % TEXT.., 0);
        }
        self.base += self.len - from + whole as usize; // There can also be something at the position behind the end.
        self.len = from + new.len();
        if let Some(to) = self.text[(BEFORE + from) % TEXT..].get_mut(..new.len()) {
            to.copy_from_slice(new);
        }
        // What gets compared beyond the ends of the text should differ soon. Zeros often wouldn't.
        *self.text.first_chunk_mut().unwrap() = [0x7f; 8];
        *self.text[(BEFORE + self.len) % TEXT..].first_chunk_mut().unwrap() = [0x7f; 8];
        if self.base + self.len >= 0xffff {
            // Entries that are 0 have to look like those from before the text.
            let less = self.base as u32 - 1;
            for key in &mut self.table {
                no_unrolling();
                *key = pick(*key & 0xffff > less, key.wrapping_sub(less), 0);
            }
            self.base = 1;
        }
        (self.way.base, self.way.count, self.tokens) = (segment.from - from, 0, new.len());
        // The hash values of the last two positions before weren't complete.
        let (mut at, mut next) = (from, from.saturating_sub(2));
        while next < self.len {
            let size = CHUNK.min(self.len - next);
            self.look_up(next, size);
            // If the compiler knew that this is always the same, it would write the loop twice.
            if !hidden(segment.known) {
                let count = self.measure(from, size, next);
                at = self.choose(count, at);
            }
            next += size;
        }
    }

    // The next three do all the work. If they were part of the loop above, compilers would load the vectors that never change for
    // all of them, and again after each call.

    /// Fills `hits` for a chunk, and puts it into the table.
    #[inline(never)]
    fn look_up(&mut self, from: usize, size: usize) {
        prof!(hash, self.hash(from, size));
        prof!(lookup, self.lookup(from, size));
        prof!(hits, self.hits(from, size));
    }

    /// Hashes the 3 bytes at each position.
    #[inline(always)]
    fn hash(&mut self, from: usize, size: usize) {
        let [even, odd] = &mut self.hashes;
        let hashes = even.as_chunks_mut::<LANES>().0.iter_mut().zip(odd.as_chunks_mut::<LANES>().0);
        for (row, (even, odd)) in hashes.enumerate().take(size.div_ceil(2 * LANES)) {
            no_unrolling();
            let text: &[u8; 2 * LANES + 3] =
                self.text[(BEFORE + from + 2 * LANES * row) % TEXT..].first_chunk().unwrap();
            let pairs = |at: usize| Lanes(each(|l| load16(text, at + 2 * l) as i16));
            let hash = |a: Lanes, b: Lanes| {
                let b = b.and(Lanes::all(0xff));
                a.times(Lanes::all(0x9e37_u16 as i16)).add(b.times(Lanes::all(0x79b1))).row()
            };
            *even = hash(pairs(0), pairs(2));
            *odd = hash(pairs(1), pairs(3));
        }
    }

    #[inline(always)]
    fn lookup(&mut self, from: usize, size: usize) {
        let (table, mut at) = (&mut self.table, (self.base + from) as u32);
        let hashes = self.hashes[0].iter().zip(&self.hashes[1]);
        // From the shift, compilers see that this isn't more than half of a chunk.
        for ((&even, &odd), back) in hashes.zip(&mut self.back).take((size + 1) >> 1) {
            no_unrolling();
            let mut look = |hash: u16, at: u32| {
                let key = (hash as u32) << 16 | at;
                let last = core::mem::replace(&mut table[(hash >> (16 - HASH_BITS)) as usize], key);
                key.wrapping_sub(last) as u64
            };
            // In one number, because most CPUs can't write several ones at a time.
            *back = (look(even, at) | look(odd, at + 1) << 32).to_le_bytes();
            at += 2;
        }
    }

    #[inline(always)]
    fn hits(&mut self, from: usize, size: usize) {
        let mut at = Lanes([0, 1, 2, 3, 4, 5, 6, 7]).add(Lanes::all(from as i16));
        let back = self.back.as_flattened().as_chunks::<4>().0.as_chunks::<LANES>().0;
        let hits = self.hits.as_chunks_mut::<LANES>().0;
        for row in 0..size.div_ceil(LANES) {
            no_unrolling();
            // Distances have 15 bits, everything else becomes too large or negative.
            let back = each(|l| i32::from_le_bytes(back[row][l]).clamp(i16::MIN as i32, i16::MAX as i32) as i16);
            let back = Lanes(back);
            hits[row] = back.above(at).pick(Lanes::all(0), back.max(Lanes::all(0))).row();
            at = at.add(Lanes::all(LANES as i16));
        }
        self.hits[size % LIST..][..32].fill(0);
    }

    /// Fills `last`, and returns how many there are. Hits at the same distance and at most 3 bytes apart belong together, because
    /// their 3 bytes leave no gap.
    #[inline(always)]
    fn last_hits(&mut self, size: usize) -> usize {
        let Finder { hits, last, .. } = self;
        // Those that begin 1 to 3 bytes behind the others. If the compiler knew how far that is, it would load them all together, and
        // take the vectors apart.
        let one = hidden(1) % 4;
        let (mut count, mut at) = (0, 0);
        for row in 0..size.div_ceil(16) {
            no_unrolling();
            let hits: &[u16; 32] = hits[16 * row..].first_chunk().unwrap();
            let from = |by: usize| -> &[u16; 16] { hits[by..].first_chunk().unwrap() };
            let (h, a, b, c) = (from(0), from(one), from(2 * one), from(3 * one));
            let bit = |i: usize| (((h[i] != 0) & (h[i] != a[i]) & (h[i] != b[i]) & (h[i] != c[i])) as u16) << i;
            let four = |i: usize| bit(i) | bit(i + 1) | bit(i + 2) | bit(i + 3);
            // Compilers know that x86 has an instruction for this, as long as it is one number.
            // The bit behind it ends the loop.
            let mut mask = hidden((four(0) | four(4) | four(8) | four(12)) as usize) | 1 << 16;
            while mask != 1 {
                let set = SET[mask % 16];
                let places = set + at;
                *last[count % LIST..].first_chunk_mut().unwrap() = [0, 16, 32, 48].map(|by| (places >> by) as u16);
                count += (set >> 61) as usize;
                at += 0x0004_0004_0004_0004;
                mask >>= 4;
            }
        }
        count
    }

    /// Fills `matches` with those around the last hits of the rows, and returns how many there are.
    ///
    /// This compares all bytes, also those of the hit. So whatever the hash table says, a match is always a real one. Only what is
    /// behind `from` counts.
    #[inline(never)]
    fn measure(&mut self, from: usize, size: usize, chunk: usize) -> usize {
        let count = prof!(last, self.last_hits(size));
        prof!(measure, {
            // The distance of the last long match, where it starts, and where it ends
            let mut long = (0, 0, 0);
            for ([to_start, to_end, to_offset, _], &hit) in self.matches[..count % LIST].iter_mut().zip(&self.last) {
                let hit = hit as usize % LIST;
                let offset = self.hits[hit];
                let here = chunk + hit;
                // The 8 bytes on both sides of a position
                let around = |at: usize| -> &[[u8; 8]; 2] {
                    self.text[at.wrapping_add(BEFORE - 8) % TEXT..].as_chunks().0.first_chunk().unwrap()
                };
                let (now, old) = (around(here), around(here.wrapping_sub(offset as usize)));
                let differs = |i: usize| u64::from_le_bytes(now[i]) ^ u64::from_le_bytes(old[i]);
                let (before, after) = (differs(0), differs(1));
                let (before, after) = if unlikely((before == 0) | (after == 0)) {
                    // In a text that repeats itself, it is often the same match as before.
                    if offset != long.0 || here >= long.2 {
                        let (before, after) = long_match(&self.text, here, offset as usize);
                        long = (offset, here.wrapping_sub(before), here + after);
                    }
                    (here.wrapping_sub(long.1), long.2 - here)
                } else {
                    (before.leading_zeros() as usize / 8, after.trailing_zeros() as usize / 8)
                };
                // There is nothing in front of the text or behind it, and nothing to do in front of `from`. In another order,
                // compilers would make branches of this.
                let start = (here as isize - before as isize).max((offset as usize).max(from) as isize);
                let end = (here + after).min(self.len);
                (*to_start, *to_end, *to_offset) = (start as u16, end as u16, offset);
            }
        });
        count
    }

    /// Finds the way through the first `count` matches that saves the most bits, and goes along it, `at` being the end of the last
    /// chunk's way. Returns the new end.
    ///
    /// This is as if each literal took 8 bits, and each match about what static codes need: 12 bits and the extra ones of the
    /// offset. Those of the length hardly matter.
    ///
    /// The way from each match on is the best one of three: that from the next match on, and the two that were the best before that one.
    /// If a way begins before the match ends, then its first match gets shorter, and that many literals are lost.
    // 64-bit ARM has enough registers for it within its caller, where it takes fewer bytes.
    #[cfg_attr(not(target_arch = "aarch64"), inline(never))]
    fn choose(&mut self, count: usize, mut at: usize) -> usize {
        // For each of them: how many bits it saves compared to literals alone, and the same plus what those cost up to its start. Both
        // are multiples of LIST, plus the number of its first match. At first, that's nothing, wherever a match ends.
        const ONE: i32 = LIST as i32;
        let (mut new, mut new_sum) = (END as i32, i32::MAX);
        let (mut a, mut a_sum, mut b, mut b_sum) = (new, new_sum, new, new_sum);
        prof!(choose, {
            for (number, [start, end, offset, next]) in self.matches[..count % LIST].iter_mut().enumerate().rev() {
                let number = number as u16; // With 64 bits, x86 needs a long constant to count.
                let (begin, finish) = (8 * ONE * *start as i32, 8 * ONE * *end as i32);
                let cost = ONE * (11 + ((*offset as u32).wrapping_sub(1) | 2).ilog2() as i32);
                let gain = |saved: i32, sum: i32| saved.min(sum - finish);
                // Each step has to wait for the last one, so what depends on that comes last.
                let best = gain(a, a_sum).max(gain(b, b_sum)).max(gain(new, new_sum));
                *next = best as u16; // Its lowest bits are the number.
                // The number doesn't matter. With it, this would be a maximum, and compilers would make a branch of that, which
                // nobody can predict.
                let better = new > a | (ONE - 1);
                (b, b_sum) = (pick(better, a, b), pick(better, a_sum, b_sum));
                (a, a_sum) = (pick(better, new, a), pick(better, new_sum, a_sum));
                new_sum = (best & -ONE) + (finish - cost + number as i32);
                new = new_sum - begin;
            }
        });
        prof!(walk, {
            let (mut number, mut found, mut tokens) = (new.max(a) as usize % LIST, self.way.count, self.tokens);
            let mut lists = self.way.parts::<WAY>();
            while number != END {
                let [start, end, offset, next] = self.matches[number];
                let (start, end) = ((start as usize).max(at), end as usize);
                let real = end >= start + MIN_MATCH;
                // Matches that have become too short only get overwritten.
                for (list, value) in lists.iter_mut().zip([start, end, offset as usize]) {
                    if let Some(to) = list.get_mut(found + 1) {
                        *to = value as u32;
                    }
                }
                found += real as usize;
                tokens -= pick(real, end.wrapping_sub(start + 1), 0);
                at = pick(real, end, at);
                number = next as usize % LIST;
            }
            (self.way.count, self.tokens) = (found, tokens);
        });
        at
    }
}

/// 8 bytes of the text from a position on, or those in front of it with the position minus 8. What is outside of the text doesn't
/// matter.
#[inline(always)]
fn load(text: &Text, at: usize) -> u64 {
    load64(text, at.wrapping_add(BEFORE) % TEXT)
}

/// How many bytes are the same as `offset` earlier in the text, in front of a position and from there on, or more if the text
/// ends before that
#[inline(always)]
fn long_match(text: &Text, at: usize, offset: usize) -> (usize, usize) {
    // Longer matches often have several rows of hits, because some of their bytes also stand at a nearer place. So the last hit
    // can be far from the end.
    (same(text, at.wrapping_sub(8), offset, LIST, -8), same(text, at, offset, FURTHER, 8))
}

/// How many bytes from a position on are the same as `offset` earlier. It takes 8 at a time, in steps of 8, or of -8 to go back.
/// After `most` it stops, or a little later.
#[inline(never)]
fn same(text: &Text, mut at: usize, offset: usize, most: usize, step: isize) -> usize {
    let (mut n, back) = (0, (step >> 8) as i64 as u64);
    loop {
        no_unrolling();
        let differs = load(text, at) ^ load(text, at.wrapping_sub(offset));
        // The bytes in the order in which they come
        let differs = differs ^ (differs ^ differs.swap_bytes()) & back;
        n += differs.trailing_zeros() as usize / 8;
        at = at.wrapping_add_signed(step);
        if differs != 0 || n >= most {
            return n;
        }
    }
}
