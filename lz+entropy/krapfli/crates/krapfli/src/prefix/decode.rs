// SPDX-License-Identifier: MIT
//! Table-driven decoding of canonical prefix codes.
//!
//! Codes of up to [`ROOT_BITS`] bits are decoded with one table lookup;
//! longer codes fall back to a canonical bit-by-bit walk (as in zlib's `puff`).

use crate::bit_reader::BitReader;
use crate::error::{Budget, Error};
use crate::ir::PrefixCode;
use crate::prefix::{MAX_CODE_LEN, canonical_codes};

/// Number of bits resolved by the root lookup table.
pub(crate) const ROOT_BITS: u8 = 8;
const ROOT_SIZE: usize = 1 << ROOT_BITS;

/// One root table entry: symbol and code length (0 = longer than [`ROOT_BITS`]).
#[derive(Debug, Clone, Copy, Default)]
struct Entry {
    symbol: u16,
    len: u8,
}

/// A decoder for one prefix code.
#[derive(Debug, Clone)]
pub(crate) struct Decoder {
    single: Option<u16>,
    root: Vec<Entry>,
    count: [u16; 16],
    sorted: Vec<u16>,
}

impl Decoder {
    /// Builds a decoder; `code` must be complete (validated by the reader).
    pub(crate) fn new(code: &PrefixCode, budget: &mut Budget) -> Result<Self, Error> {
        let lengths = match code {
            PrefixCode::Single(s) => {
                return Ok(Self {
                    single: Some(*s),
                    root: Vec::new(),
                    count: [0; 16],
                    sorted: Vec::new(),
                });
            }
            PrefixCode::Lengths(l) => l,
        };
        let mut count = [0u16; 16];
        for &len in lengths {
            let slot = count.get_mut(usize::from(len)).ok_or(Error::HuffmanSpace)?;
            *slot = slot.saturating_add(1);
        }
        count[0] = 0;
        let sorted = sort_by_length(lengths, &count, budget)?;
        let root = build_root(lengths, budget)?;
        Ok(Self {
            single: None,
            root,
            count,
            sorted,
        })
    }

    /// Decodes one symbol.
    pub(crate) fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, Error> {
        if let Some(s) = self.single {
            return Ok(s);
        }
        let (bits, available) = reader.peek(u32::from(MAX_CODE_LEN));
        let index = usize::try_from(bits).unwrap_or(0) % ROOT_SIZE;
        let entry = self.root.get(index).copied().unwrap_or_default();
        if entry.len != 0 {
            reader.consume(u32::from(entry.len))?;
            return Ok(entry.symbol);
        }
        let (symbol, len) = self.decode_slow(bits).ok_or(Error::HuffmanSpace)?;
        if u32::from(len) > available {
            return Err(Error::Truncated);
        }
        reader.consume(u32::from(len))?;
        Ok(symbol)
    }

    /// Canonical decoding, one bit at a time, from up to 15 peeked bits.
    fn decode_slow(&self, bits: u32) -> Option<(u16, u8)> {
        let mut code: u32 = 0;
        let mut first: u32 = 0;
        let mut index: u32 = 0;
        for len in 1..=MAX_CODE_LEN {
            code |= bits.wrapping_shr(u32::from(len.saturating_sub(1))) & 1;
            let count = u32::from(*self.count.get(usize::from(len))?);
            if code < first.saturating_add(count) {
                let at = index.checked_add(code.checked_sub(first)?)?;
                let symbol = *self.sorted.get(usize::try_from(at).ok()?)?;
                return Some((symbol, len));
            }
            index = index.saturating_add(count);
            first = first.saturating_add(count).wrapping_shl(1);
            code = code.wrapping_shl(1);
        }
        None
    }
}

/// Lists symbols ordered by (code length, symbol), skipping unused ones.
fn sort_by_length(
    lengths: &[u8],
    count: &[u16; 16],
    budget: &mut Budget,
) -> Result<Vec<u16>, Error> {
    let mut offset = [0usize; 16];
    let mut total = 0usize;
    for (slot, &c) in offset.iter_mut().zip(count.iter()) {
        *slot = total;
        total = total.saturating_add(usize::from(c));
    }
    let mut sorted = budget.filled(total, 0u16)?;
    for (sym, &len) in lengths.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let at = offset
            .get_mut(usize::from(len))
            .ok_or(Error::HuffmanSpace)?;
        *sorted.get_mut(*at).ok_or(Error::HuffmanSpace)? =
            u16::try_from(sym).map_err(|_| Error::Overflow)?;
        *at = at.saturating_add(1);
    }
    Ok(sorted)
}

/// Fills the root table with every code of at most [`ROOT_BITS`] bits.
fn build_root(lengths: &[u8], budget: &mut Budget) -> Result<Vec<Entry>, Error> {
    let mut root = budget.filled(ROOT_SIZE, Entry::default())?;
    let codes = canonical_codes(lengths);
    for (sym, (&len, &code)) in lengths.iter().zip(codes.iter()).enumerate() {
        if len == 0 || len > ROOT_BITS {
            continue;
        }
        let symbol = u16::try_from(sym).map_err(|_| Error::Overflow)?;
        let step = 1usize << len;
        let mut at = usize::from(code);
        while let Some(slot) = root.get_mut(at) {
            *slot = Entry { symbol, len };
            at = at.saturating_add(step);
        }
    }
    Ok(root)
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;
    use crate::bit_writer::{BitSink, BitWriter};

    fn round_trip(lengths: &[u8], symbols: &[usize]) {
        let codes = canonical_codes(lengths);
        let mut w = BitWriter::new();
        for &s in symbols {
            w.put(u32::from(lengths[s]), u64::from(codes[s]));
        }
        let bytes = w.finish();
        let mut budget = Budget::new(usize::MAX);
        let d = Decoder::new(&PrefixCode::Lengths(lengths.to_vec()), &mut budget).unwrap();
        let mut r = BitReader::new(&bytes);
        for &s in symbols {
            assert_eq!(usize::from(d.decode(&mut r).unwrap()), s);
        }
    }

    #[test]
    fn short_codes() {
        round_trip(&[3, 3, 3, 3, 3, 2, 4, 4], &[0, 5, 7, 6, 1, 2, 3, 4, 5, 5]);
        round_trip(&[1, 1], &[1, 0, 1, 1]);
    }

    #[test]
    fn long_codes() {
        // Lengths 1, 2, ..., 14, 15, 15: a maximally skewed complete code.
        let mut lengths: Vec<u8> = (1..=15).collect();
        lengths.push(15);
        let symbols: Vec<usize> = (0..16).rev().chain(0..16).collect();
        round_trip(&lengths, &symbols);
    }

    #[test]
    fn single_and_truncation() {
        let mut budget = Budget::new(usize::MAX);
        let d = Decoder::new(&PrefixCode::Single(7), &mut budget).unwrap();
        let mut r = BitReader::new(&[]);
        assert_eq!(d.decode(&mut r).unwrap(), 7);
        let mut lengths: Vec<u8> = (1..=15).collect();
        lengths.push(15);
        let d = Decoder::new(&PrefixCode::Lengths(lengths), &mut budget).unwrap();
        // Eight one-bits: a prefix of the long codes, but the input ends.
        let data = [0xFF];
        let mut r = BitReader::new(&data);
        assert_eq!(d.decode(&mut r), Err(Error::Truncated));
        let d2 = Decoder::new(&PrefixCode::Lengths(vec![1, 1]), &mut budget).unwrap();
        let mut empty = BitReader::new(&[]);
        assert_eq!(d2.decode(&mut empty), Err(Error::Truncated));
        let bad = Decoder::new(&PrefixCode::Lengths(vec![16, 1]), &mut budget);
        assert!(bad.is_err());
        // An incomplete code cannot resolve every bit pattern.
        let inc = Decoder::new(&PrefixCode::Lengths(vec![9, 9]), &mut budget).unwrap();
        let mut r = BitReader::new(&[0xFF, 0xFF]);
        assert_eq!(inc.decode(&mut r), Err(Error::HuffmanSpace));
        let mut tiny = Budget::new(10);
        assert!(Decoder::new(&PrefixCode::Lengths(vec![1, 1]), &mut tiny).is_err());
    }

    #[test]
    fn root_table_is_built_and_charged() {
        let mut budget = Budget::new(usize::MAX);
        let before = budget.used();
        let d = Decoder::new(&PrefixCode::Lengths(vec![1, 1]), &mut budget).unwrap();
        assert!(budget.used() - before >= ROOT_SIZE * std::mem::size_of::<Entry>());
        assert_eq!(d.root.len(), ROOT_SIZE);
        // Code 0 is symbol 0 and code 1 is symbol 1, one bit each, replicated through the table.
        for (i, e) in d.root.iter().enumerate() {
            assert_eq!((e.len, usize::from(e.symbol)), (1, i & 1), "slot {i}");
        }
    }

    #[test]
    fn root_table_covers_exactly_root_bits() {
        // One code of every length 1..=9 plus a second of length 9: complete and maximally skewed.
        let mut lengths: Vec<u8> = (1..=9).collect();
        lengths.push(9);
        let mut budget = Budget::new(usize::MAX);
        let d = Decoder::new(&PrefixCode::Lengths(lengths), &mut budget).unwrap();
        let by_len = |len: u8| d.root.iter().filter(|e| e.len == len).count();
        // A code of length L fills 2^(8-L) slots; the ROOT_BITS-long code owns one slot.
        assert_eq!(by_len(8), 1);
        assert_eq!(by_len(1), 128);
        // The two 9-bit codes share the one remaining slot and stay on the slow path.
        assert_eq!(by_len(0), 1);
        assert_eq!(by_len(9), 0);
    }
}
