//! The table with the codewords of all tokens
//!
//! An entry has a codeword at the top, with the first bit to send at the bottom of it, and its number of bits in the
//! lowest 6 bits. Extra bits belong to the codeword. Those of an offset are zeros and get filled in by the token.
use super::codes::Code;
use super::simd::VECTORS;
use super::tables::*;
use super::tokens::*;
use crate::common::no_unrolling;
use crate::cpu::hidden;
use crate::mem::{Constant, Once};

pub(crate) type Table = [u64; ENTRIES];
/// The entries of a length with each offset symbol
type Row = [u64; COLUMNS];

/// The numbers from 0 on with their lowest bit at the top
pub(crate) type Reversed = [u64; 256 + 8];

zeroable! {
    /// What never changes, and takes more room in the library than what makes it
    pub(crate) struct Constants {
        /// The table of the static codes
        pub(crate) table: Table,
        pub(crate) reversed: Reversed,
        /// For each set of 8 bits: the numbers of those that are set, times 2 and times 2 plus 1, and how many there are. With these,
        /// the fast match finders move the entries of a list with 16 bits each to where they belong.
        pub(crate) orders: [[u8; 16]; 256],
        pub(crate) ones: [u8; 256],
        code: Code,
    }
}
pub(crate) static CONSTANTS: Once<Constants> = Once::new();

impl Constant for Constants {
    fn make(&mut self) {
        let Constants { table, reversed, orders, ones, code } = self;
        if VECTORS {
            for (set, (order, ones)) in orders.iter_mut().zip(ones).enumerate() {
                for i in 0..8 {
                    no_unrolling();
                    order.as_chunks_mut().0[*ones as usize % 8] = [2 * i, 2 * i + 1];
                    *ones += (set >> i) as u8 & 1;
                }
            }
        }
        for i in 0..reversed.len() {
            no_unrolling();
            reversed[i] = reversed[i / 2] >> 1 | (i as u64) << 63;
        }
        code.set(0, &[[144, 8], [256, 9], [280, 7], [288, 8]]);
        write_entries(table, reversed, code, LENGTHS + 8);
        code.set(OFFSETS as u32, &[[SYMBOLS as u32, 5]]);
        write_entries(table, reversed, code, OFFSETS + 4);
        fill_rows(SYMBOLS, !0, table);
    }
}

/// Writes the entries of all symbols of a code to the table, with room for their extra bits. From `extra` on, some have them.
/// Returns the symbol after the last one.
#[inline(never)]
pub(crate) fn write_entries(table: &mut Table, reversed: &Reversed, code: &Code, extra: usize) -> usize {
    // How many codewords of each length there are, and then the next one of each length, as they are consecutive numbers
    let (mut codes, mut start) = ([0; 16], code.first);
    for &[end, len] in code.parts() {
        no_unrolling();
        codes[len as usize % 16] += end - start;
        start = end;
    }
    let mut next = 0;
    for i in 1..hidden(16) {
        next = (next + core::mem::replace(&mut codes[i % 16], next)) << 1;
    }
    start = code.first;
    for &[end, len] in code.parts() {
        let next = &mut codes[len as usize % 16];
        let mut code = *next;
        *next += end - start;
        // Unused symbols can get anything.
        let mut at = if len == 0 { end } else { start };
        loop {
            // 8 at a time, because the compiler makes vectors of that. What is behind the last one gets written later, or isn't used.
            // All of them have the same highest bits, up to the next multiple of 256.
            let low = code as usize % 256;
            let more = reversed[(code >> 8) as usize % 256] >> 8 | len as u64;
            let from: &[u64; 8] = reversed[low..].first_chunk().unwrap();
            let to: &mut [u64; 8] = table[at as usize % ROOM..].first_chunk_mut().unwrap();
            *to = core::array::from_fn(|i| from[i] | more);
            let done = (256 - low as u32).min(8);
            (at, code) = (at + done, code + done);
            if at >= end {
                break;
            }
        }
        start = end;
    }
    for (i, &extra) in (extra..start as usize).zip(EXTRA.get(extra - LENGTHS..).unwrap_or_default()) {
        no_unrolling();
        let entry = &mut table[i % ROOM];
        *entry = *entry >> (extra & 63) & !63 | entry.wrapping_add(extra as u64) & 63;
    }
    start as usize
}
/// More than there are symbols, and a power of two, so that indices can't be too large
const ROOM: usize = 512;

/// Fills in the entries for a block's symbols.
pub(crate) fn fill(table: &mut Table, reversed: &Reversed, codes: &[Code; 2], rows: u32) {
    write_entries(table, reversed, &codes[0], LENGTHS + 8);
    let end = write_entries(table, reversed, &codes[1], OFFSETS + 4);
    fill_rows(end, rows, table);
}

/// Fills in the entries for matches. They take the longest, so only the lengths that occur get theirs.
#[inline(never)]
fn fill_rows(end: usize, mut rows: u32, table: &mut Table) {
    let (symbols, matches) = table.split_at_mut(MATCHES);
    // Small inputs only need the first 24, which stand for all offsets up to 4 KB.
    let offsets = &symbols[OFFSETS..][..if end <= OFFSETS + 24 { 24 } else { COLUMNS }];
    while rows != 0 {
        no_unrolling();
        let len = rows.trailing_zeros() as usize;
        rows &= rows - 1;
        let slot = LENGTH_SLOT[len] as usize;
        let extra = EXTRA[slot] as u32;
        // The first length of each symbol, minus 3, ends in zeros.
        let length = symbols[LENGTHS + slot] | (len as u64 & ((1 << extra) - 1)).rotate_right(extra);
        let row = &mut matches.as_chunks_mut().0[len];
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if let Some(cpu) = crate::cpu::Avx2::of(crate::cpu::Features::so_far()) {
            row_avx2(cpu, row, length, offsets);
            continue;
        }
        // Without AVX2, x86 CPUs only have shifts by the same number of bits for all lanes. They are rare.
        row_in::<{ if cfg!(target_arch = "x86_64") { 1 } else { 4 } }>(row, length, offsets);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
simd_fn! { Avx2 = "avx2,bmi1,bmi2,lzcnt,popcnt";
fn row_avx2(row: &mut Row, length: u64, offsets: &[u64]) { row_in::<4>(row, length, offsets) }}

/// Joins the entry of a length with those of all offsets. If no match has some of them, it doesn't matter what they get. The compiler
/// makes vectors out of `N` steps.
#[inline(always)]
fn row_in<const N: usize>(row: &mut Row, length: u64, offsets: &[u64]) {
    for (row, offsets) in row.as_chunks_mut::<N>().0.iter_mut().zip(offsets.as_chunks::<N>().0) {
        no_unrolling();
        for i in 0..N {
            // The length comes first, so it gets moved down by the bits of the offset.
            let entry = ((length & !63) >> (offsets[i] & 63)).wrapping_add(offsets[i]);
            row[i] = entry.wrapping_add(length & 63);
        }
    }
}
