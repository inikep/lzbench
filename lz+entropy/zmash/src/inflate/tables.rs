//! The decoding tables of a block, and how to build them from its codes.
//!
//! # `litlen`
//!
//! It is indexed by the next bits of the input. One entry holds up to two symbols: one or two literals, a length, or a
//! literal and a length.
//!
//! | Bits  | Contents |
//! |-------|----------|
//! | 0–5   | the input bits that it uses, including the extra bits of a length. The offset code or the next entry starts there |
//! | 6–7   | the number of literals, or 3 = [`SPECIAL`] |
//! | 8     | [`NO_OFFSET`]: there is no length, so no offset code follows |
//! | 9–12  | the same as bits 0–5, or fewer: then the bits from there on, up to the number in bits 0–5, are added to the length. In the table for the lanes, 0 makes a lane stay where it is: at the end of the block, and with `LONG` |
//! | 13    | [`LONG`]: the index doesn't tell enough |
//! | 14    | [`OPEN`]: with `LONG`, but bits 9–12 aren't 0. So a lane can go on, but the record has to be completed later |
//! | 15    | [`LITERALS`]: there is nothing else |
//! | 16–23 | the first literal |
//! | 24–31 | the second literal, or the length |
//!
//! `SPECIAL` entries are:
//! - with `NO_OFFSET`: the end of the block, or with `LONG` as well, a code that is longer than the index or invalid
//!   ([`UNKNOWN`]).
//! - without it: a length, with the length - 3 in bits 24–31. With `LONG`, some of its extra bits weren't in the index.
//!   Then bits 19–21 say how many were, bits 16–18 how many are missing (the higher ones, right behind the index), and bits
//!   24–31 are the length - 3 without those.
//!
//! There are two ways to build the table:
//! - for the lanes, and for large inputs in general: [`LITLEN_BITS`] index bits. A length's extra bits are part of the
//!   index, and bits 0–5 and 9–12 are the same. Only lengths over [`SHORT_MATCH`] are `SPECIAL`, so the number of bytes is
//!   always bits 6–7 plus bits 24–31, if there is an offset.
//! - otherwise, there are only entries with one symbol, extra bits are never part of the index, there is no `LONG` except in
//!   `UNKNOWN`, and there are no more index bits than the longest code has, but at least 5. [`EXTRA_IN_LOOP`] says which lengths
//!   are `SPECIAL`.
//!
//! # `step_bits`
//!
//! The input bits that a litlen entry and the offset after it use together (see `step_bits.rs`)
//!
//! # Offsets
//!
//! These are indexed by the next [`OFFSET_BITS`] bits of the input:
//! - `offset`, for the loop that decodes one position at a time. Bits 0–5: bits used by the code and its extra bits, 9–12:
//!   bits used by the code, 16–31: what to add to the extra bits. [`LONG`] for long and invalid codes, and in the loop for 32-bit CPUs, for
//!   what uses more than [`OFFSET_MAX`] bits.
//! - `offset_x`, for the replay: see [`offset_x`]. [`OFFSET_LONG`] for long and invalid codes. The second one of each two is for
//!   entries with `NO_OFFSET`. If the next code is a literal that fits in these bits, a step takes it, too (see
//!   [`MORE_LITERALS`]): then bit 24 is set, bits 16–23 are the literal, and the bits used are those of its code. Otherwise,
//!   these are 0. Taken as an offset, both are harmless: from [`DUMMY_OFFSET`] to twice as much.
use super::header::{Code, Codes, OFFSETS, REPEATS};
use super::narrow::OFFSET_MAX;
use super::step_bits::{Columns, StepBits, literal_column, offset_column};
use crate::common::*;
use crate::mem::{Constant, Once};
use core::hint::select_unpredictable;

/// 32-bit CPUs without SIMD mostly have small caches, too, and each bit makes the table twice as large.
pub(super) const LITLEN_BITS: usize = if PLAIN_32 { 11 } else { 12 };
pub(super) const OFFSET_BITS: usize = 8;
pub(super) const SPECIAL: u32 = 3 << 6;
pub(super) const NO_OFFSET: u32 = 1 << 8;
pub(super) const LONG: u32 = 1 << 13;
pub(super) const OPEN: u32 = 1 << 14;
pub(super) const LITERALS: u32 = 1 << 15;
pub(super) const UNKNOWN: u32 = SPECIAL | NO_OFFSET | LONG;
pub(super) const END_OF_BLOCK: u32 = SPECIAL | NO_OFFSET;
/// Whether a step without an offset takes another literal, if there is one with a short code
pub(super) const MORE_LITERALS: bool = true;
/// `step_bits` has rows for lengths with up to so many missing extra bits.
const MISSING_MAX: u32 = 3;
/// The part of an entry that is the row of `step_bits`
pub(super) const ROW: u32 = 0x1f00;
pub(super) const SHORT_MATCH: usize = 30;
/// Where an entry without an offset copies from
pub(super) const DUMMY_OFFSET: usize = 1024;
/// In `offset_x`: the code is too long, or invalid.
pub(super) const OFFSET_LONG: u32 = 0x20;
/// Whether the records of the lanes have an `x` (see `replay/mod.rs`). Only the loop for x86-64 is faster without.
pub(super) const HAS_X: bool = !cfg!(all(target_arch = "x86_64", target_feature = "sse2"));
/// The size of the tables that the replay needs without `x`
const REPLAY_CODES: usize = if HAS_X { 0 } else { 1 << OFFSET_BITS };
/// The most bits that a step can use: a length and its extra bits, an offset and its extra bits
#[allow(dead_code)]
pub(super) const STEP_BITS_MAX: u32 = 15 + 5 + 15 + 13;

/// The entry's fields for the number of bits
pub(super) const fn uses(bits: u32) -> u32 {
    bits | bits << 9
}
/// The extra bits of an entry: those of `b` from the number in bits 9–12 up to the one in bits 0–5
#[inline(always)]
pub(super) fn extra(b: u64, e: u32) -> u32 {
    if NARROW { extra_narrow(b as u32, e) } else { ((b & ((1 << (e & 63)) - 1)) >> (e >> 9 & 15)) as u32 }
}
/// The same for registers with 32 bits. No code uses more of them, together with its extra bits. `LONG` doesn't matter, because entries
/// with it have none, and x86 needs no instruction for a number below 32.
#[inline(always)]
pub(super) fn extra_narrow(b: u32, e: u32) -> u32 {
    (b & !(!0 << (e & 31))) >> (e >> 9 & 31)
}

/// Makes the entry of a length `SPECIAL`.
const LESS: u32 = SPECIAL.wrapping_sub((MIN_MATCH as u32) << 24);
/// The entry of a literal, without its value and what [`uses`] adds
const LITERAL: u32 = 1 << 6 | LITERALS | NO_OFFSET;
zeroable! {
    /// What never changes. It takes less room as code that makes it.
    pub(super) struct Constants {
        /// The entries of all symbols that aren't literals, in the order of their numbers, without what [`uses`] adds, but with the
        /// number of extra bits: the end of the block, lengths, offsets (at [`OFFSETS`]), and between them [`REPEATS`]
        others: [u32; 64],
        /// All bytes with their bits in reverse order
        reversed: [u8; REVERSED],
        /// How bytes repeat (see [`Rows`])
        pub(super) rows: Rows,
    }
}
/// This is empty where the CPU has an instruction for it.
const REVERSED: usize = 256 * !cfg!(target_arch = "aarch64") as usize;
/// Row n: where to take bytes from so that the first n of 16 repeat. Only the copies with SIMD instructions need this.
pub(super) type Rows = [[u8; 16];
    17 * cfg!(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
    )) as usize];
impl Constants {
    pub(super) fn make(&mut self) {
        if self.others[0] == 0 {
            self.first();
        }
    }
    #[cold]
    #[inline(never)]
    fn first(&mut self) {
        for (i, to) in self.rows.as_flattened_mut().iter_mut().enumerate().skip(16) {
            no_unrolling();
            *to = (i as u32 % 16 % (i as u32 / 16)) as u8;
        }
        for i in 0..self.reversed.len() / 8 {
            no_unrolling();
            // Of eight in a row, the lowest three bits become the highest ones.
            let same = (self.reversed[i] >> 3) as u64 * 0x0101_0101_0101_0101;
            put(&mut self.reversed, 8 * i, (0xe060_a020_c040_8000 | same).to_le_bytes());
        }
        let (mut length, mut offset) = ((MIN_MATCH as u32) << 24, 1 << 16);
        for i in 0..30 {
            no_unrolling();
            // Every fourth length has one more extra bit, and every second offset.
            let extra = [i as u32 / 4, i as u32 / 2].map(|n| n.saturating_sub(1));
            self.others[1 + i] = length | extra[0];
            self.others[OFFSETS - EOB + i] = offset | extra[1];
            length = length.wrapping_add(1 << 24 << extra[0]);
            offset += 1 << 16 << extra[1];
            if i == if EXTRA_IN_LOOP { 14 } else { 7 } {
                length = length.wrapping_add(LESS);
            }
        }
        // What doesn't follow that rule
        self.others[0] = SPECIAL | NO_OFFSET;
        self.others[285 - EOB] = SPECIAL | 255 << 24;
        self.others[REPEATS[0] - EOB] = 2 << 24 | 16 << 16 | 2;
        self.others[REPEATS[1] - EOB] = 2 << 24 | 3;
        self.others[REPEATS[2] - EOB] = 10 << 24 | 7;
        // Of the symbols that don't exist, only static blocks have codes: some of 8 bits. An error counts as if it had the most bits.
        self.others[63] = UNKNOWN + uses(MAX_CODELEN as u32 - 8);
    }
    #[inline(always)]
    fn other(&self, symbol: u16) -> u32 {
        self.others[symbol as usize % 64]
    }
    /// The entry of any symbol, without what [`uses`] adds
    #[inline(always)]
    pub(super) fn entry(&self, symbol: u16) -> u32 {
        // Literals come first among the codes of one length, and the CPU couldn't guess where they end.
        select_unpredictable(symbol < EOB as u16, LITERAL | (symbol as u32) << 16, self.other(symbol))
    }
    /// The lowest 8 bits of v in reverse order
    #[inline(always)]
    fn reverse8(&self, v: usize) -> usize {
        if REVERSED == 0 { (v as u8).reverse_bits() as usize } else { self.reversed[v % REVERSED] as usize }
    }
}

/// How SIMD code gets an offset from an input in which it ends after `total` bits, and before that has `extra` bits: with
/// 32-bit shifts, `(input << (32 - total)) >> (32 - extra) + base`. Bits 0–7 and 8–15 are what the CPU's shift instructions
/// need for that, and 16–31 the base. With [`HAS_X`], bits 0–7 are the total itself, because the lanes use them, too.
pub(super) const fn offset_x(base: u32, total: u32, extra: u32) -> u32 {
    if HAS_X {
        // NEON shifts to the right by negative numbers.
        total | (extra + 224) << 8 | base << 16
    } else {
        (32 - total) | (32 - extra) << 8 | base << 16
    }
}

zeroable! {
    /// What is needed for any block
    #[repr(C, align(64))]
    pub(crate) struct Small {
        pub(super) codes: Codes,
        pub(super) offset: [u32; 1 << OFFSET_BITS],
        pub(super) litlen: [u32; 1 << SMALL_BITS],
    }
}
/// The tables of static blocks. The whole program shares them, so that a decompressor that is only used for a few bytes costs next to
/// nothing.
pub(super) static STATIC: Once<Small> = Once::new();
impl Constant for Small {
    fn make(&mut self) {
        self.set_static();
        self.build(None);
        self.codes.is_static = true;
    }
}
zeroable! {
    /// What else there is for large blocks, to make them faster
    #[repr(C, align(64))]
    pub(crate) struct Large {
        pub(super) litlen: [u32; 1 << LITLEN_BITS],
        pub(super) step_bits: StepBits,
        /// Only for records without `x`: the one for matches in the lower half, and the other one in the upper half
        pub(super) offset_x: [u64; REPLAY_CODES],
        scratch: Scratch,
        /// Bits per symbol * 1024 that a compressor expected when it made the code: every code of n bits is right for a symbol
        /// that comes up once in 2^n. (Up to `build_for_lanes`, these are 64 times as many, without the bits of the offsets.)
        pub(super) symbol_bits: u32,
        /// How many of 2^16 symbols it expected to be matches of up to 16 bytes, of up to 32, and of more
        pub(super) matches: [u32; 3],
        /// The bits of the shortest litlen code
        shortest: usize,
        /// Everything that the lanes need is there.
        pub(super) is_ready: bool,
    }
}
/// All tables of a large block
pub(super) struct Tables<'a> {
    pub(super) small: &'a Small,
    pub(super) more: &'a mut Large,
}
impl core::ops::Deref for Tables<'_> {
    type Target = Large;
    #[inline(always)]
    fn deref(&self) -> &Large {
        self.more
    }
}
zeroable! {
    /// Space for [`build_pairs`](Large::build_pairs)
    #[repr(C, align(64))]
    pub(super) struct Scratch {
        /// What can come second in an entry: all literals, and all lengths up to [`SHORT_MATCH`]. These are where its own
        /// entry is, in bits 16–23 which literal it is, and what it adds to the entry of a literal in front of it.
        places: [u32; 512],
        adds: [u32; 512],
        /// Where those that use n bits start in both. Literals come first.
        starts: [u32; 16],
        /// The codes of all length symbols, and their entries
        lengths: [[u32; 2]; 32],
    }
}

/// The tables for decoding one position at a time
#[derive(Clone, Copy)]
pub(super) struct View<'a> {
    /// The number of its entries is a power of two.
    pub(super) litlen: &'a [u32],
    pub(super) small: &'a Small,
}

/// The number of bits of an entry's code, or with extra bits in the index, together with those
#[inline(always)]
fn code_bits(e: u32) -> usize {
    (e >> 9 & 15) as usize
}

/// Fills a table that is indexed by the next bits of the input. Its size is a power of two, from 32 on. What has no code gets
/// [`UNKNOWN`].
///
/// The table doubles with every index bit, which doesn't change the entries so far. Then the symbols whose codes have
/// exactly this many bits are added.
#[inline(never)]
pub(super) fn fill(table: &mut [u32], code: Code) {
    let c = &code.codes.constants;
    *table.first_chunk_mut().unwrap() = [UNKNOWN; 16];
    let mut v = 0; // the next code, as the highest of 16 bits
    for n in 1..=table.len().trailing_zeros() as usize {
        double(table, 1 << (n - 1));
        for &symbol in code.of_length(n) {
            *part_mut(table, c.reverse8(v) << 8 | c.reverse8(v >> 8)) = c.entry(symbol) + uses(n as u32);
            v += 1 << (16 - n);
        }
    }
}

/// Makes a table twice as large: for one more bit in the index, which doesn't change the entries so far.
#[inline(never)]
fn double(table: &mut [u32], size: usize) {
    if size < 16 {
        // What is copied too much gets overwritten later.
        let low: [u32; 16] = *table.first_chunk().unwrap();
        *table[size..].first_chunk_mut().unwrap() = low;
    } else if PLAIN_32 {
        // Without SIMD, a copy of 64 bytes would be a call.
        if let Some((low, high)) = table.split_at_mut_checked(size)
            && let Some(high) = high.get_mut(..size)
        {
            high.copy_from_slice(low);
        }
    } else if let Some((low, high)) = table.split_at_mut_checked(size) {
        for (h, l) in high.as_chunks_mut::<16>().0.iter_mut().zip(low.as_chunks::<16>().0) {
            *h = *l;
        }
    }
}

/// What the symbol at some place of the input is
pub(super) struct Symbol {
    /// Its litlen entry. A literal is in bits 16–23.
    pub(super) entry: u32,
    /// 0 if this is no match
    pub(super) len: u32,
    /// 0 in a match if its code is invalid
    pub(super) offset: u32,
    /// The bits that it uses, with those of the offset
    pub(super) bits: u32,
}

impl View<'_> {
    /// The symbol that starts at the lowest bit of `b`, which needs [`STEP_BITS_MAX`] bits. Its code can be of any length.
    pub(super) fn symbol(&self, b: u64) -> Symbol {
        let Small { offset, codes, .. } = self.small;
        // An entry can have two symbols. Only literals without another one and what is special have an odd number here, except for a
        // literal and a match.
        let e = match self.litlen.get(b as usize & self.litlen.len().wrapping_sub(1)) {
            Some(&e) if !matches!(e >> 6 & 7, 1 | 6) => e,
            _ => LONG,
        };
        let (e, more) = codes.litlen().find(e, b);
        // If it stays that way, an invalid code has a length, but no offset.
        let mut s = Symbol { entry: e, len: e & LONG, offset: 0, bits: e & 63 };
        if e & NO_OFFSET == 0 {
            s.len = (e >> 24) + (e >> 6 & 3) + more;
            let b = b >> s.bits;
            let (o, more) = codes.offset().find(offset[b as u8 as usize], b);
            s.offset = (o >> 16) + more;
            s.bits += o & 63;
        }
        s
    }
}

/// What the entry for some place of the input stands for, together with the offset behind it: up to two literals, up to one and a match,
/// or if there is neither, the end of the block
#[cfg(test)]
pub(super) struct Step {
    /// The literals are in bits 16–31.
    pub(super) entry: u32,
    pub(super) num_literals: usize,
    /// The same as in a [`Symbol`]
    pub(super) len: usize,
    pub(super) offset: usize,
    pub(super) bits: u32,
}
#[cfg(test)]
impl From<Symbol> for Step {
    fn from(s: Symbol) -> Step {
        let Symbol { entry, len, offset, bits } = s;
        Step { entry, num_literals: (entry >> 6 & 3 == 1) as usize, len: len as usize, offset: offset as usize, bits }
    }
}
#[cfg(test)]
impl View<'_> {
    pub(super) fn step(&self, b: u64) -> Step {
        let Small { offset, codes, .. } = self.small;
        let (e, more) = codes.litlen().find(self.litlen[b as usize & (self.litlen.len() - 1)], b);
        let special = e & SPECIAL == SPECIAL;
        let num_literals = if special { 0 } else { (e >> 6 & 3) as usize };
        let mut s = Step { entry: e, num_literals, len: (e & LONG) as usize, offset: 0, bits: e & 63 };
        if e & NO_OFFSET == 0 {
            s.len = (e >> 24) as usize + if special { MIN_MATCH } else { 0 } + more as usize;
            let b = b >> s.bits;
            let (o, more) = codes.offset().find(offset[b as u8 as usize], b);
            s.offset = ((o >> 16) + more) as usize;
            s.bits += o & 63;
        }
        s
    }
}

/// Neoverse CPUs are better than others at one symbol after the other, above all at literals.
pub(super) const ARM_SERVER: bool = cfg!(all(target_arch = "aarch64", not(target_vendor = "apple")));
/// Whether the loop for one symbol after the other adds the extra bits of lengths up to [`SHORT_MATCH`] itself. If it doesn't, all lengths
/// with extra bits that aren't in the index are `SPECIAL`: less instructions for the others, but more wrong branches.
pub(super) const EXTRA_IN_LOOP: bool = !ARM_SERVER && !cfg!(target_family = "wasm");
/// The most index bits for smaller ones
pub(super) const SMALL_BITS: usize = 11;

/// Lanes don't pay off if 19 of 20 symbols are literals with codes of less than so many bits: on x86-64, two of them fit in an entry.
/// (On Neoverse N2, they make any block with less than 5% of matches up to a third slower.)
const SHORT: usize = if ARM_SERVER {
    MAX_CODELEN + 1
} else if cfg!(target_arch = "x86_64") {
    LITLEN_BITS / 2 + 1
} else {
    1
};

/// How many bits the shortest and the longest litlen code have, how many a compressor expected to use for all literals among 2^16
/// symbols, and whether lanes may pay off
fn shape(code: Code) -> (usize, usize, u32, bool) {
    let (mut shortest, mut longest, mut bits, mut short, mut is_mixed) = (0, 0, 0, 0, true);
    for n in 1..=MAX_CODELEN {
        no_unrolling();
        if code.count(n) != 0 {
            longest = n;
        }
        if longest == 0 {
            shortest = n;
        }
        let share = code.num_literals(n) << (16 - n);
        bits += share * n as u32;
        if n < SHORT {
            short += share;
        }
        // If 39 of 40 symbols are literals with codes of the same length, the lanes don't meet.
        is_mixed &= share < (1 << 16) / 40 * 39;
    }
    (shortest + 1, longest, bits, is_mixed && short <= (1 << 16) / 20 * 19)
}

impl Small {
    /// Sets the codes of static blocks.
    #[inline(never)]
    pub(super) fn set_static(&mut self) {
        self.codes.set_static(self.litlen.first_chunk_mut().unwrap());
    }

    /// Builds the tables from the codes. For the lanes, that still leaves [`build_for_lanes`].
    pub(super) fn build(&mut self, large: Option<&mut Large>) {
        let Small { litlen, offset, codes, .. } = self;
        fill(offset, codes.offset());
        let (shortest, longest, symbol_bits, mut lanes_fit) = shape(codes.litlen());
        let mut bits = 0;
        if let Some(more) = large {
            (more.is_ready, more.shortest, more.symbol_bits) = (false, shortest, symbol_bits);
            more.build_pairs(codes.litlen());
            // If a length and an offset have codes of one bit, most tokens are probably the same.
            lanes_fit = lanes_fit && !(codes.litlen().count(1) != 0 && codes.offset().count(1) != 0);
        } else {
            (bits, lanes_fit) = (longest.clamp(5, SMALL_BITS), false);
            fill(&mut litlen[..1 << bits], codes.litlen());
        }
        if NARROW && OFFSET_MAX < OFFSET_BITS as u32 + 13 && bits == 0 {
            for e in offset {
                no_unrolling();
                if *e & 63 > OFFSET_MAX {
                    *e = UNKNOWN;
                }
            }
        }
        (codes.bits, codes.lanes_fit, codes.is_static) = (bits as u32, lanes_fit, false);
    }

    /// Whether there could be better ones for a large block
    pub(super) fn are_small(&self) -> bool {
        self.codes.bits != 0
    }

    /// The tables that have been built last, with the same `large` as then
    pub(super) fn view<'a>(&'a self, large: Option<&'a Large>) -> View<'a> {
        let litlen = match large {
            Some(more) if !self.are_small() => &more.litlen[..],
            _ => &self.litlen[..1 << (self.codes.bits as usize).min(SMALL_BITS)],
        };
        View { litlen, small: self }
    }
}

impl Tables<'_> {
    /// See [`View::symbol`].
    pub(super) fn symbol(&self, b: u64) -> Symbol {
        self.small.view(Some(self.more)).symbol(b)
    }
}

impl Large {
    /// Builds the litlen table for the lanes, with two symbols per entry where they fit, and with the extra bits of the
    /// lengths in the index.
    ///
    /// The table doubles with every index bit. Then the entries that need exactly this many bits are added, each of them
    /// once: single symbols, and all pairs of a literal and an entry that has been added before.
    #[cfg_attr(not(target_arch = "aarch64"), inline(never))]
    fn build_pairs(&mut self, code: Code) {
        const MASK: usize = (1 << LITLEN_BITS) - 1;
        let Large { litlen: table, symbol_bits, matches, scratch: Scratch { places, adds, starts, lengths }, .. } =
            self;
        let c = &code.codes.constants;
        let mut num = 0;
        // Which of `lengths` use n bits with their extra bits. 12 stands for more, too.
        let mut lengths_with = [0u32; 16];
        let mut num_lengths = 0;
        let mut v = 0; // the next code, as the highest of 16 bits
        *table.first_chunk_mut().unwrap() = [UNKNOWN; 16];
        *matches = [0; 3];

        for bits in 1..=LITLEN_BITS {
            double(table, 1 << (bits - 1));
            starts[bits] = num as u32;
            for &symbol in code.of_length(bits) {
                let at = c.reverse8(v) << 8 | c.reverse8(v >> 8);
                v += 1 << (16 - bits);
                if symbol < EOB as u16 {
                    let literal = symbol as u32;
                    table[at & MASK] = (LITERAL | literal << 16) + uses(bits as u32);
                    places[num & 511] = at as u32 | literal << 16;
                    adds[num & 511] = (1 << 6) + uses(bits as u32) + (literal << 24);
                    num += 1;
                    continue;
                }
                let e = c.other(symbol) + uses(bits as u32);
                if e & NO_OFFSET != 0 {
                    table[at & MASK] = e & !(15 << 9); // the end of the block
                    continue;
                }
                lengths[num_lengths & 31] = [at as u32, e];
                let share = 1 << 16 >> bits;
                matches[(((e >> 24) + (e >> 6 & 3) - 1) / 16).min(2) as usize] += share;
                *symbol_bits += share * (e & 63);
                lengths_with[(e as usize & 63).min(LITLEN_BITS)] |= 1 << num_lengths;
                num_lengths += 1;
            }
            // The lengths, with all values of the extra bits
            let mut some = lengths_with[bits];
            while some != 0 {
                let [mut at, e] = lengths[some.trailing_zeros() as usize & 31];
                some &= some - 1;
                let step = 1 << code_bits(e);
                let missing = (e & 63) - bits as u32;
                let len = (e >> 24) + (e >> 6 & 3);
                let is_short = missing == 0 && len <= SHORT_MATCH as u32;
                let more = if missing == 0 {
                    uses(bits as u32)
                } else {
                    let used = OPEN | bits as u32 | (bits as u32 + missing) << 9;
                    let known = (bits - code_bits(e)) as u32;
                    LONG | missing << 16 | known << 19 | if missing <= MISSING_MAX { used } else { 0 }
                };
                let mut e = (len << 24 | more).wrapping_add(if is_short { 0 } else { LESS });
                while at >> bits == 0 {
                    table[at as usize & MASK] = e;
                    places[num & 511] = at;
                    adds[num & 511] = e.wrapping_sub(LITERALS | NO_OFFSET);
                    num += is_short as usize; // The next one overwrites the others.
                    at += step;
                    e = e.wrapping_add(1 << 24);
                }
            }
            starts[bits + 1] = num as u32;

            for n in 1..bits {
                let start = starts[n] as usize;
                let firsts = places.get(start..start + code.num_literals(n) as usize).unwrap_or_default();
                for second in starts[bits - n]..starts[bits - n + 1] {
                    let at = places[second as usize & 511] << n;
                    let add = adds[second as usize & 511].wrapping_add(LITERAL + uses(n as u32));
                    for &first in firsts {
                        table[(at | first) as usize & MASK] = (first & 0xff_0000).wrapping_add(add);
                    }
                }
            }
        }
    }
}

/// Space for tables that are only needed for a moment
struct Moment {
    literals: [u32; 1 << OFFSET_BITS],
    /// What the next 8 bits stand for where the offset's code would be: first for steps with an offset, and then for those that
    /// take another literal there
    columns: [Columns; 2],
}

/// Fills `columns` and `offset_x`. The offsets' own table is `offset`.
/// Returns the sum of the bits that these use.
fn set_columns(
    moment: &mut Moment,
    offset: &[u32; 1 << OFFSET_BITS],
    codes: &Codes,
    xs: &mut [u64; REPLAY_CODES],
) -> u32 {
    let mut sum = 0;
    let Moment { literals, columns: [first, second] } = moment;
    fill(literals, codes.litlen());
    for (i, (e, l)) in offset.iter().zip(literals).enumerate() {
        let (total, code, is_long) = (e & 63, e >> 9 & 15, e & LONG != 0);
        sum += total;
        let x = offset_x(e >> 16, total, total - code);
        first[i] = if is_long { 0 } else { offset_column(x, total, code) };
        let (text, n) = if MORE_LITERALS && *l >> 6 & 3 == 1 { (1 << 8 | *l >> 16, *l & 63) } else { (0, 0) };
        let y = offset_x(DUMMY_OFFSET as u32 | text, n, 0);
        second[i] = literal_column(y, n);
        if let Some(both) = xs.get_mut(i) {
            *both = if is_long { OFFSET_LONG } else { x } as u64 | (y as u64) << 32;
        }
    }
    sum
}

lanes_fn! {
    /// Builds what only the lanes and the replay of their records need, and finds out what they can expect. This comes after
    /// [`build`](Small::build), with the same codes.
    pub(super) fn build_for_lanes(t: &mut Tables) {
        let Tables { small: Small { offset, codes, .. }, more } = t;
        let mut moment = Moment { literals: [0; 1 << OFFSET_BITS], columns: [[0; 1 << OFFSET_BITS]; 2] };
        let bits = set_columns(&mut moment, offset, codes, &mut more.offset_x);
        more.symbol_bits = (more.symbol_bits + (bits * more.matches.iter().sum::<u32>() >> 8)) >> 6;
        more.step_bits.build(&mut moment.columns, more.shortest);
        more.is_ready = true;
    }
}

#[cfg(test)]
mod tests {
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    use super::super::lanes_plain::Loop;
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    use super::super::lanes_x86::Loop;
    use super::*;
    use crate::mem::zeroed;
    use alloc::boxed::Box;
    use alloc::vec::Vec;

    // The tables of RFC 1951
    const LENGTH_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227,
        258,
    ];
    const LENGTH_EXTRA: [u8; 29] =
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    const OFFSET_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097,
        6145, 8193, 12289, 16385, 24577,
    ];
    const OFFSET_EXTRA: [u8; 30] =
        [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

    struct Random(u64);
    impl Random {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
            let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xBF58476D1CE4E5B9);
            let z = (z ^ z >> 27).wrapping_mul(0x94D049BB133111EB);
            z ^ z >> 31
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() >> 32) as usize % n
        }
        /// A complete code for `used` random symbols: how many bits each of them has
        fn code(&mut self, symbols: usize, used: usize, longest: usize) -> Vec<usize> {
            let mut leaves = [0].to_vec();
            let near_end = self.below(3);
            while leaves.len() < used {
                // The later in the list, the longer: splitting only those makes long codes.
                let from = if near_end == 0 { leaves.len().saturating_sub(4) } else { 0 };
                let i = from + self.below(leaves.len() - from);
                if leaves[i] < longest {
                    leaves[i] += 1;
                    leaves.push(leaves[i]);
                } else if near_end == 0 {
                    leaves.sort_by(|a, b| b.cmp(a));
                }
            }
            leaves.resize(symbols, 0);
            for i in 1..symbols {
                leaves.swap(i, self.below(i + 1));
            }
            leaves
        }
    }

    /// The symbols by the number of their bits
    fn sorted(lengths: &[usize]) -> [Vec<usize>; 16] {
        core::array::from_fn(|n| (0..lengths.len()).filter(|&sym| lengths[sym] == n).collect())
    }
    /// The symbol whose code starts at the lowest bit of b, and the code's length, found bit by bit
    fn symbol(code: &[Vec<usize>; 16], b: u64) -> Option<(usize, u32)> {
        let mut v = 0; // the bits so far - the first code of that length
        for (n, symbols) in code.iter().enumerate().skip(1) {
            v = v * 2 + (b >> (n - 1) & 1) as usize;
            if let Some(&sym) = symbols.get(v) {
                return Some((sym, n as u32));
            }
            v -= symbols.len();
        }
        None
    }

    fn check(view: View, litlen: &[Vec<usize>; 16], offset: &[Vec<usize>; 16], b: u64) {
        check_step(view.step(b), litlen, offset, b);
        let one = Step::from(view.symbol(b));
        assert!(one.num_literals == 0 || one.len == 0);
        check_step(one, litlen, offset, b);
    }
    fn check_step(x: Step, litlen: &[Vec<usize>; 16], offset: &[Vec<usize>; 16], b: u64) {
        if x.len != 0 && x.offset == 0 && x.num_literals == 0 && symbol(litlen, b).is_none_or(|x| x.0 > 285) {
            return assert_eq!(x.bits, 15);
        }
        let mut bits = 0;
        for &literal in &(x.entry >> 16).to_le_bytes()[..x.num_literals] {
            let (sym, n) = symbol(litlen, b >> bits).unwrap();
            assert_eq!(sym, literal as usize);
            bits += n;
        }
        if x.len != 0 {
            let (sym, n) = symbol(litlen, b >> bits).unwrap();
            let extra = LENGTH_EXTRA[sym - 257] as u32;
            let len = LENGTH_BASE[sym - 257] + (b >> (bits + n) & ((1 << extra) - 1)) as usize;
            bits += n + extra;
            let (sym, n) = symbol(offset, b >> bits).unwrap_or((30, 15));
            if sym >= 30 {
                return assert_eq!((x.len, x.offset, x.bits - bits), (len, 0, 15));
            }
            let extra = OFFSET_EXTRA[sym] as u32;
            let offset = OFFSET_BASE[sym] + (b >> (bits + n) & ((1 << extra) - 1)) as usize;
            assert_eq!((x.len, x.offset, x.bits), (len, offset, bits + n + extra));
        } else if bits == 0 {
            assert_eq!(symbol(litlen, b), Some((EOB, x.bits)));
        } else {
            assert_eq!(x.bits, bits);
        }
    }

    #[test]
    fn tables_agree_with_codes() {
        let mut r = Random(1);
        let mut small: Box<Small> = zeroed().unwrap();
        let mut large: Box<Large> = zeroed().unwrap();
        // Miri is about a thousand times slower.
        let (rounds, step) = if cfg!(miri) { (6, 101) } else { (150, 1) };
        for round in 0..rounds {
            let (used, longest) = (2 + r.below([4, 40, 285][round % 3]), 9 + r.below(7));
            let mut litlen = r.code(286, used, longest);
            let used = 2 + r.below(29);
            let mut offset = r.code(30, used, 15);
            match r.below(20) {
                0 => offset.fill(0),
                1 => {
                    offset.fill(0);
                    offset[r.below(30)] = 1;
                }
                2 => {
                    litlen.fill(0);
                    litlen[EOB] = 1;
                }
                _ => {}
            }
            small.codes.set(286, 316, |sym| if sym < 286 { litlen[sym] } else { offset[sym - 286] });
            let (litlen, offset) = (sorted(&litlen), sorted(&offset));
            for is_large in [false, true] {
                small.build(is_large.then_some(&mut large));
                if is_large && let Some(cpu) = Loop::cpu() {
                    build_for_lanes(cpu, &mut Tables { small: &small, more: &mut large });
                }
                let t = small.view(is_large.then_some(&large));
                for low in (0..1 << 13).step_by(step) {
                    check(t, &litlen, &offset, r.next() << 13 | low);
                }
            }
        }
        let litlen: Vec<usize> = (0..288)
            .map(|i| match i {
                144..256 => 9,
                256..280 => 7,
                _ => 8,
            })
            .collect();
        let (litlen, offset) = (sorted(&litlen), sorted(&[5; 32]));
        let t = STATIC.for_ever();
        for low in (0..1 << 14).step_by(step) {
            check(t.view(None), &litlen, &offset, r.next() << 14 | low);
        }
        // Long blocks have tables like the others.
        small.set_static();
        for is_large in [false, true] {
            small.build(is_large.then_some(&mut large));
            let t = small.view(is_large.then_some(&large));
            for low in (0..1 << 13).step_by(step) {
                check(t, &litlen, &offset, r.next() << 13 | low);
            }
        }
    }
}
