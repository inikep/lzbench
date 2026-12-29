//! Candidates for matches: where the same bytes were last, and how many of them are the same
use super::simd::*;
use super::*;
use crate::cpu::hidden;

/// Each hash value can be an index.
const ENTRIES: usize = 1 << 16;
/// The look-ups are done for so many positions at a time.
pub(super) const PIECE: usize = 1024;
/// So many bytes in front of a position get compared, too, and as many from the position on.
pub(super) const FRONT: usize = 8;

/// What a table begins with: a position that is too far away for those in front of it, and one like all others later on
const NOTHING: u16 = 0x0808;

/// One entry for each position of a chunk, and room behind them
pub(super) type List<T> = [T; CHUNK + 64];
/// Numbers of 16 bits for the positions of a piece, four in each of these, the first one in the lowest bits
pub(super) type Fours = [u64; PIECE / 4];
/// The bytes of a piece, and those behind it. Few of these get used, but their number is a power of 2 without the last ones.
pub(super) type Bytes = [u8; 2 * PIECE + 32];

zeroable! {
    /// The input, and what is known about each position of a chunk. Registers that begin at a multiple of their size in one of the lists
    /// are never spread over two lines of the cache.
    #[repr(C, align(64))]
    pub(super) struct Found {
        /// Where the same bytes were last
        last: Fours,
        /// Which of the bytes there are the same, from [`FRONT`] bytes in front of the position on
        equal: Fours,
        /// The hash values for even and for odd positions, two bytes each, and those of long strings
        hash: [[Bytes; 2]; 2],
        /// How many of its bytes are the same, up to 8
        pub(super) len: List<u8>,
        /// Which bytes in front of the position are the same, too: the highest bit is for the nearest one. If there is no match,
        /// it's 0.
        pub(super) front: List<u8>,
        /// The offset of the longest match of each position - 1. Behind a whole chunk, there always is a 0.
        pub(super) offset: List<u16>,
        /// The bytes of the window begin at [`FRONT`]. In front of them are its last ones once more, and behind them its
        /// first ones.
        pub(super) window: Window,
        /// Where in the window the same bytes were last, for each hash value. Each round has its own table.
        pub(super) tables: Tables,
        /// So many entries of each table are enough for this stream, as a power of 2, or 0 for a round that there never is.
        bits: Rounds,
    }
}

zeroable! {
    #[repr(C, align(8))]
    #[derive(Clone, Copy)]
    pub(super) struct Tables {
        all: [[u16; ENTRIES]; 4],
    }
}
plain_struct! { Tables { all: [[u16; ENTRIES]; 4] } }

impl Found {
    /// Before the first chunk of a stream with so many bytes. The tables have 2 to the power of `bits` entries, or fewer for a short one.
    pub(super) fn start(&mut self, bits: &Rounds, len: usize) {
        // The compiler doesn't have to know that there are only four.
        for number in 0..hidden(4) {
            no_unrolling();
            let bits = bits[number % 4].min(len.max(128).ilog2() as u8 + 1);
            self.bits[number % 4] = bits;
            if bits > 0 {
                self.tables.all[number % 4][..(1 << bits).min(ENTRIES)].fill(NOTHING);
            }
        }
    }

    /// Finds candidates for the next chunk of the input. If it's all in front of `useful`, it only gets into the window.
    #[inline(never)]
    pub(super) fn chunk(&mut self, cpu: Cpu, rounds: &Rounds, input: &[u8], chunk: &Chunk, useful: usize) {
        let from = chunk.from;
        // The bytes in front of it are read, too, and those behind it.
        let first = chunk.position % WINDOW;
        let bytes = crate::common::part(input, from - FRONT..input.len().min(from + chunk.size + AHEAD));
        // Behind the end of the input are only zeros for the rest of the chunk.
        let end = first + bytes.len();
        set_bytes(crate::common::part_mut(&mut self.window, end..end + ROWS + 64), 0);
        crate::common::part_mut(&mut self.window, first..end).copy_from_slice(bytes);
        // Bytes can be read across the window's end, wherever they begin.
        if first < AHEAD {
            self.window.copy_within(FRONT..FRONT + AHEAD, FRONT + WINDOW);
        }
        if first + CHUNK + AHEAD > WINDOW {
            self.window.copy_within(WINDOW..WINDOW + FRONT + AHEAD, 0);
        }
        if from + chunk.size <= useful {
            return;
        }
        // The last position gets compared with the one behind it, so that one belongs to them, too.
        let size = (chunk.end() + 1).min(CHUNK);
        for to in every(PIECE, size) {
            let (at, count) = (first + to, (size - to).min(PIECE));
            for (number, &used) in rounds.iter().enumerate() {
                no_unrolling();
                if used == 0 {
                    break;
                }
                let long = used == LONG_STRING;
                prof!(hash, hashes(cpu, self, at, count, used, self.bits[number]));
                prof!(look_up, look_up(cpu, self, number, long, at, count));
                prof!(offsets, matches(cpu, self, number > 0, long, at, to, count));
            }
        }
    }

    /// Whether these bytes of the chunk at this position really are the same as those in front of them
    pub(super) fn is_match(&self, position: usize, start: usize, end: usize, offset: u16) -> bool {
        let byte = |i: usize| self.window[FRONT + if i < WINDOW + AHEAD { i } else { i - WINDOW }];
        let offset = offset as usize + 1;
        offset <= position + start
            && offset <= WINDOW_SIZE
            && (start..end).all(|i| {
                let at = position % WINDOW + i;
                byte(at) == byte(if at >= offset { at - offset } else { at + WINDOW - offset })
            })
    }
}

/// This many bytes stand for a round with about 18 of them, right after one with 6 or 7. The candidates of short strings are near, but
/// often there's a longer match farther away, above all in records with the same few names and numbers.
pub(super) const LONG_STRING: u8 = 18;
/// Its hash values come from those of positions that are twice as many bytes from each other.
const STEP: usize = 3;

simd! {
    /// Where in a table the 3 to 7 bytes at each position belong: the highest bits of a sum of products. If there are 7, one of
    /// them doesn't count. For long strings, the same comes out of three hash values that the last round had.
    fn hashes(cpu, found: &mut Found, first: usize, count: usize, used: u8, bits: u8) {
        let Found { window, hash: [short, long], .. } = found;
        let [a, b, c] = [0x7a35, 0xb2ad, if used > 4 { 0x91e7 } else { 0 }].map(|x| cpu.all_16(x));
        let is_long = used == LONG_STRING;
        let (second, third) = if is_long { (2 * STEP, 4 * STEP) } else { (used as usize / 4 + 1, (used as usize).wrapping_sub(2) % 8) };
        for i in 0..hidden(2) {
            let odd = i % 2;
            let bytes = window[FRONT + first % WINDOW + odd..].first_chunk().unwrap();
            let (from, to): (&Bytes, _) = if is_long { (&short[odd], &mut long[odd]) } else { (bytes, &mut short[odd]) };
            // Long strings need a few more.
            for at in every(S::N, count + 4 * STEP) {
                // Every two bytes are a number already, for every other position.
                let word = |n: usize| cpu.load_bytes(from, at + n);
                let sum = cpu.add_16(cpu.times_16(word(0), a), cpu.times_16(word(second), b));
                let sum = cpu.add_16(sum, cpu.times_16(word(third), c));
                cpu.store_bytes(to, at, cpu.shifted_16(sum, 16 - bits as u32));
            }
        }
    }
}

/// The 8 bytes in front of a position and those from it on, up to M in all. M may be up to [`AHEAD`].
#[inline(always)]
pub(super) fn bytes_at<const M: usize>(window: &Window, at: u16) -> &[u8; M] {
    window[at as usize..].first_chunk().unwrap()
}

/// The same for a position of a piece, which begins with these bytes
#[inline(always)]
fn own_bytes(bytes: &[u8; PIECE + 16], at: usize) -> &[u8; 16] {
    bytes[at % PIECE..].first_chunk().unwrap()
}

/// Four numbers in one, the first one in the lowest bits
#[inline(always)]
fn four([a, b, c, d]: [u16; 4]) -> u64 {
    (a as u32 | (b as u32) << 16) as u64 | ((c as u32 | (d as u32) << 16) as u64) << 32
}

simd! {
    /// Finds where in the window each hash value was last, and compares the bytes. The table remembers the last position.
    fn look_up(cpu, found: &mut Found, number: usize, long: bool, first: usize, count: usize) {
        let Found { window, tables, hash, last, equal, .. } = found;
        let (window, bytes) = (&*window, window[first % WINDOW..].first_chunk().unwrap());
        let hash = &hash[long as usize];
        let table: &mut [u16; ENTRIES] = tables.all[number % 4].first_chunk_mut().unwrap();
        for i in 0..count.div_ceil(4).min(PIECE / 4) {
            let at = (first + 4 * i) as u16;
            macro_rules! take {
                ($n:literal) => {{
                    let hash = u16::from_le_bytes(*hash[$n % 2][4 * i + $n / 2 * 2..].first_chunk().unwrap());
                    core::mem::replace(&mut table[hash as usize], at.wrapping_add($n))
                }};
            }
            let places = [take!(0), take!(1), take!(2), take!(3)];
            last[i] = four(places);
            let own = [0, 1, 2, 3].map(|n| own_bytes(bytes, 4 * i + n));
            equal[i] = cpu.same(own, places.map(|at| bytes_at(window, at)));
        }
    }
}

simd! {
    /// Takes the candidate that a round has found for each position of a piece. If others are `known`, it has to be longer, but
    /// if nobody has seen where they end, that of a `long` string is the better one.
    fn matches(cpu, found: &mut Found, known: bool, long: bool, first: usize, to: usize, count: usize) {
        let Found { last, equal, offset: offsets, len: lens, front: fronts, .. } = found;
        // The positions - 1 make offsets - 1.
        let mut at = cpu.add_16(cpu.all_16((first as u16).wrapping_sub(1)), cpu.numbers());
        let (half, two, long) = (cpu.all_16(S::N as u16 / 2), cpu.all(MIN_MATCH as u8 - 1), cpu.all(long as u8));
        for i in every(S::N, count) {
            let (position, equal) = (cpu.fours(last, i), cpu.fours(equal, i));
            let mut offset = position;
            for x in &mut offset {
                *x = cpu.sub_16(at, *x);
                at = cpu.add_16(at, half);
            }
            // Nothing is the same if it is too far away.
            let equal = [cpu.if_small_16(equal[0], offset[0]), cpu.if_small_16(equal[1], offset[1])];
            let ([front, bytes], to) = (cpu.packed(equal), to + i);
            let len = cpu.low_ones(bytes);
            let (mut best, mut most, mut in_front) = (offset, len, cpu.and(front, cpu.above(len, two)));
            if known {
                let (old, old_len) = (cpu.load_16(offsets, to), cpu.in_order(cpu.load(lens, to)));
                let take = cpu.above(len, cpu.minus(old_len, long));
                let both = cpu.twice(take);
                best = [cpu.choose(both[0], offset[0], old[0]), cpu.choose(both[1], offset[1], old[1])];
                most = cpu.max(len, old_len);
                in_front = cpu.choose(take, in_front, cpu.in_order(cpu.load(fronts, to)));
            }
            cpu.store_16(offsets, to, best);
            cpu.store(lens, to, cpu.in_order(most));
            cpu.store(fronts, to, cpu.in_order(in_front));
        }
    }
}
