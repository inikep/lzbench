//! Reads which symbols of a block have codes of how many bits.
use super::input::{peek, position};
use super::tables::{Constants, LONG, UNKNOWN, extra, fill, uses};
use crate::common::*;
use crate::cpu::hidden;

/// The table for the code length code, indexed by the next 7 bits. In an entry, bits 0–5 are the bits that it uses, including the
/// extra ones, bits 9–12 those of the code, bits 16–19 a code length, bit 20 whether it is the previous one instead, and the others
/// from 24 on how many symbols have it, minus one, and without the extra bits.
pub(super) type PreTable = [u32; 1 << MAX_PRE_CODELEN];
/// Its symbols 16 to 18 get the numbers of others that no block can have.
pub(super) const REPEATS: [usize; 3] = [286, 287, OFFSETS + 30];
/// The offset symbols are numbered from here on, behind those of the litlen code.
pub(super) const OFFSETS: usize = NUM_LITLEN;

/// Where the symbols with codes of n bits start. In a valid block, both of its codes have at most 2^n of them, and up to 7 more
/// are written behind the last one. Those of an invalid one can end up in the next lists, but not behind the last one.
static START: [u16; 17] = {
    let mut start = [0; 17];
    let mut n = 0;
    while n < 16 {
        let most = if n == 0 { 1 << 15 } else { 1 << n };
        let (litlen, offset) = (if most < 286 { most } else { 286 }, if most < 30 { most } else { 30 });
        start[n + 1] = start[n] + litlen + offset + 8;
        n += 1;
    }
    start
};
type Lists = [u16; START[16] as usize];
/// So many symbols of a run are written at once. Only those that have no codes, which nobody looks at, have longer ones than 6.
const FEW: usize = if PLAIN_32 { 6 } else { 8 };
fn starts() -> &'static [u16; 16] {
    START.first_chunk().unwrap()
}

zeroable! {
    /// The two codes of a block. The symbols are sorted by the length of their codes while the header is read, because
    /// the tables are built in that order.
    #[repr(C, align(64))]
    pub(super) struct Codes {
        /// The bits of the code for the end of the block, modulo 16
        pub(super) end_bits: u32,
        /// The number of index bits of the `litlen` in `Small`, or 0 if the last block has the table of `Large` instead
        pub(super) bits: u32,
        /// The tables are those for short static blocks: several literals with 8 bits can be decoded at once.
        pub(super) is_static: bool,
        /// There is a `Large`, and decoding in several places at once may work.
        pub(super) lanes_fit: bool,
        /// Where the three parts start, and where the last one ends, twice
        places: [[u16; 16]; 5],
        /// From `START[n]` on, those with n bits: literals, other litlen symbols, offset symbols
        lists: Lists,
        pub(super) constants: Constants,
    }
}

/// The symbols of one code by the number of its bits
#[derive(Clone, Copy)]
pub(super) struct Code<'a> {
    pub(super) codes: &'a Codes,
    /// Where the literals start, where they end and the others start, and where those end. Offsets count as literals.
    places: &'a [[u16; 16]; 3],
}

impl<'a> Code<'a> {
    /// Those with n bits
    #[inline(always)]
    pub(super) fn of_length(&self, n: usize) -> &'a [u16] {
        let (from, to) = (self.places[0][n & 15] as usize, self.places[2][n & 15] as usize);
        debug_assert!(from <= to && to <= self.codes.lists.len());
        self.codes.lists.get(from..to).unwrap_or_default()
    }
    #[inline(always)]
    pub(super) fn count(&self, n: usize) -> u32 {
        (self.places[2][n] - self.places[0][n]) as u32
    }
    #[inline(always)]
    pub(super) fn num_literals(&self, n: usize) -> u32 {
        (self.places[1][n] - self.places[0][n]) as u32
    }
    /// Codes of up to n bits, as 16-bit numbers, are below this.
    #[inline(never)]
    fn end(&self, n: usize) -> u32 {
        let counts = self.places[0].iter().zip(&self.places[2]).map(|(&start, &end)| (end - start) as u32);
        counts.take(hidden(n) + 1).skip(1).fold(0, |sum, count| sum * 2 + count) << (16 - n)
    }
    /// The entry of the code that starts at the lowest bit of `b`, whatever its length is, and its extra bits. `e` is what a table says,
    /// which can be [`LONG`]. If the code is invalid, this is [`UNKNOWN`], with the bits of the longest codes.
    #[inline(never)]
    pub(super) fn find(&self, e: u32, b: u64) -> (u32, u32) {
        let e = if e & LONG == 0 { e } else { self.search(b) };
        (e, extra(b, e))
    }
    #[inline(always)]
    fn search(&self, b: u64) -> u32 {
        let mut v = 0; // the bits so far - the first code of that length
        for n in 1..=MAX_CODELEN {
            no_unrolling();
            v = v * 2 + (b >> (n - 1) & 1) as usize;
            let count = self.count(n) as usize;
            if v < count {
                let symbol = self.codes.lists.get(self.places[0][n] as usize + v).copied().unwrap_or_default();
                return self.codes.constants.entry(symbol) + uses(n as u32);
            }
            v -= count;
        }
        UNKNOWN + uses(MAX_CODELEN as u32)
    }
    /// Like in zlib, a code is allowed to be incomplete if it has no symbol, or one of one bit.
    fn is_valid(&self) -> bool {
        let end = self.end(MAX_CODELEN);
        end == 1 << 16 || end == (self.count(1) & 1) << 15
    }
}

impl Codes {
    pub(super) fn litlen(&self) -> Code<'_> {
        Code { codes: self, places: self.places.first_chunk().unwrap() }
    }
    pub(super) fn offset(&self) -> Code<'_> {
        Code { codes: self, places: self.places.last_chunk().unwrap() }
    }

    /// Sets the codes of static blocks. `pre` is space for a table.
    pub(super) fn set_static(&mut self, pre: &mut PreTable) {
        // What the header of another block with these codes would be, and some zeros to read. It is invalid there, because two offset
        // codes are missing.
        static HEADER: [u8; 40] = *b"\xbf\x5b\0\x6c\x03\x36\xdb\xb6\x6d\xdb\xb6\x6d\xdb\xb6\xcd\xdb\xb6\x6d\xdb\xb6\x6d\xdb\xa8\x6d\x4e\x88\x6d\x13\0\0\0\0\0\0\0\0\0\0\0\0";
        self.read(pre, &HEADER, &mut 0, NUM_LITLEN);
        // The last two symbols with 8 bits don't exist. This one has no meaning.
        let end = self.places[2][8] as usize;
        part_mut(&mut self.lists, end - 2..end).fill(OFFSETS as u16 + 31);
        self.end_bits = 16 + 14; // It is always 7, which says nothing. This stands for a long block, and is unlike all others.
    }

    #[cfg(test)]
    /// Sets the number of bits of each symbol. The offset symbols come after `num_litlen` others.
    pub(super) fn set(&mut self, num_litlen: usize, num_symbols: usize, bits: impl Fn(usize) -> usize) {
        self.constants.make();
        self.places = [*starts(); 5];
        self.end_bits = bits(EOB) as u32;
        for sym in 0..num_symbols {
            let n = bits(sym);
            let at = self.places[4][n];
            self.lists[at as usize] = if sym < num_litlen { sym } else { sym - num_litlen + OFFSETS } as u16;
            for places in &mut self.places[1 + (sym >= EOB) as usize + (sym >= num_litlen) as usize..] {
                places[n] = at + 1;
            }
        }
    }

    /// Reads the header from bit `*pos` of `data` on. If the result is false, it is invalid, and `*pos` is behind the bits
    /// that show it. There have to be 287 + 8 readable bytes, or enough zeros behind the end of the input for
    /// `*pos` to end up behind it. `pre` is space for a table. The litlen code may have up to `most` symbols.
    #[inline(never)]
    pub(super) fn read(&mut self, pre: &mut PreTable, data: &[u8], pos: &mut u64, most: usize) -> bool {
        // By symbol of the code length code: 3 * its place in the header, and from bit 6 on its number
        const PLACES: [u16; NUM_PRECODE] = {
            let mut places = [9, 51, 45, 39, 33, 27, 21, 15, 12, 18, 24, 30, 36, 42, 48, 54, 0, 3, 6];
            let mut sym = 0;
            while sym < NUM_PRECODE {
                places[sym] |= (if sym < 16 { sym } else { REPEATS[sym - 16] } as u16) << 6;
                sym += 1;
            }
            places
        };
        self.constants.make();
        let b = peek(data, *pos);
        let (litlen, offset, num_pre) =
            (257 + (b & 31) as usize, 1 + (b >> 5 & 31) as usize, 4 + (b >> 10 & 15) as usize);
        *pos += 14;
        if litlen > most || offset > 30 {
            return false;
        }
        let b = peek(data, *pos) & ((1 << (3 * num_pre)) - 1); // up to 57 bits
        *pos += 3 * num_pre as u64;
        (self.places[0], self.places[2]) = (*starts(), *starts());
        for &x in &PLACES {
            no_unrolling();
            let end = &mut self.places[2][(b >> (x & 63)) as usize & 7];
            *part_mut(&mut self.lists, *end as usize) = x >> 6;
            *end += 1;
        }
        let code = self.litlen(); // It has the place of this one for now.
        if code.end(MAX_PRE_CODELEN) != 1 << 16 {
            return false;
        }
        fill(pre, code);

        let (mut b, mut left, mut next) = (peek(data, *pos), 56 - (*pos & 7) as u32, (*pos >> 3) as usize + 7);
        // On 32-bit CPUs without SIMD, each symbol is read from its place instead: so many bits behind the first byte.
        let (rest, mut place) = (data.get((*pos >> 3) as usize..).unwrap_or_default(), (*pos & 7) as usize);
        // There is no previous length yet. If the first symbols have it anyway, these are at least 3 codes of one bit, which nothing can
        // make valid any more.
        let (mut sym, mut len, mut end) = (0, 1, *starts());
        // The symbols from `sym` on, two at a time there
        let two = if PLAIN_32 { hidden(0x2_0002u32) } else { 0 };
        let next_few = |sym: usize| -> [u16; FEW] {
            if !PLAIN_32 {
                return core::array::from_fn(|i| (sym + i) as u16);
            }
            let first = sym as u32 * 0x1_0001 + 0x1_0000;
            let pairs = [first, first + two, first + two + two];
            core::array::from_fn(|i| (pairs[i / 2 % 3] >> (i % 2 * 16)) as u16)
        };
        // The literals end with the run that has symbol 256 in it.
        let (mut stop, mut part) = (EOB + 1, 0);
        'symbols: loop {
            if PLAIN_32 {
                let Some(bytes) = rest.get(place >> 3..(place >> 3) + 4) else { break };
                b = (load32(bytes, 0) >> (place & 7)) as u64;
            } else {
                let Some(more) = data.get(next..).and_then(|d| d.first_chunk()) else { break };
                b |= u64::from_le_bytes(*more) << (left & 63);
                next += (63 - (left & 63) as usize) >> 3;
                left |= 56;
            }
            for _ in 0..if PLAIN_32 { 1 } else { 4 } {
                // at most 14 bits each
                let e = pre[b as usize & 127];
                len = if e >> 20 & 1 == 0 { e >> 16 } else { len };
                let run = 1 + (e >> 24) as usize + extra(b, e) as usize;
                b >>= e & 63;
                left = left.wrapping_sub(e); // Only the lowest 6 bits count.
                place += (e & 31) as usize;
                let n = (len & 15) as usize;
                let at = end[n] as usize;
                end[n] = (at + run) as u16;
                *chunk_mut(&mut self.lists, at) = next_few(sym);
                sym += run;
                while unlikely(sym >= stop) {
                    // The run can go on in the next part.
                    let at = end[n] - (sym - stop) as u16;
                    part = part % 4 + 1;
                    self.places[part] = end;
                    self.places[part][n] = at;
                    if part == 1 {
                        // Symbol 256 is the last one of this part.
                        self.places[part][n] -= 1;
                        self.end_bits = n as u32;
                        stop = litlen;
                    }
                    if part == 4 {
                        break 'symbols;
                    }
                    if part == 2 {
                        *chunk_mut(&mut self.lists, at as usize) = next_few(hidden(OFFSETS));
                        sym += OFFSETS - litlen;
                        stop = OFFSETS + offset;
                    }
                }
            }
        }
        *pos = if PLAIN_32 { (*pos & !7) + place as u64 } else { position(next, left) };
        self.end_bits != 0 && sym == OFFSETS + offset && self.litlen().is_valid() && self.offset().is_valid()
    }
}
