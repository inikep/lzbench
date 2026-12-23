// SPDX-License-Identifier: MIT
//! Least-significant-bit-first bit reader over a byte slice (RFC 7932 section 2).

use crate::error::Error;
use krapfli_verified::bits;

/// Returns a mask with the low `n` bits set (`n` may be 0..=64).
#[must_use]
pub(crate) fn low_mask(n: u32) -> u64 {
    if n >= 64 {
        u64::MAX
    } else {
        1u64.wrapping_shl(n).wrapping_sub(1)
    }
}

/// Reads bits from a byte slice, least significant bit first.
///
/// Invariant: `nbits <= 64` and the low `nbits` bits of `acc` are the next
/// unread bits; bits above `nbits` in `acc` are zero.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    next_byte: usize,
    acc: u64,
    nbits: u32,
}

impl<'a> BitReader<'a> {
    /// Creates a reader positioned at the first bit of `data`.
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            next_byte: 0,
            acc: 0,
            nbits: 0,
        }
    }

    /// Loads whole bytes into the accumulator while room remains.
    ///
    /// This is the same step as `krapfli_verified::bits::refill_byte`, but it
    /// does not call it: that function re-checks the precondition
    /// `acc < 2^nbits` for every byte, and on the decode path the check cost
    /// about 12% of decode speed (measured December 12, 2026; see
    /// `docs/development/VERIFICATION.md` section 13).
    fn refill(&mut self) {
        while self.nbits <= 56 {
            let Some(&byte) = self.data.get(self.next_byte) else {
                return;
            };
            self.acc |= u64::from(byte).wrapping_shl(self.nbits);
            self.nbits = self.nbits.saturating_add(8);
            self.next_byte = self.next_byte.saturating_add(1);
        }
    }

    /// Returns up to 32 upcoming bits without consuming them, together with
    /// the number of those bits that actually exist (the rest read as zero).
    #[must_use]
    pub fn peek(&mut self, n: u32) -> (u32, u32) {
        let n = n.min(32);
        if self.nbits < n {
            self.refill();
        }
        let value = bits::peek_bits(self.acc, n);
        (u32::try_from(value).unwrap_or(0), self.nbits.min(n))
    }

    /// Consumes `n <= 32` bits that a previous [`peek`](Self::peek) reported available.
    ///
    /// # Errors
    /// [`Error::Truncated`] if fewer than `n` bits remain.
    pub fn consume(&mut self, n: u32) -> Result<(), Error> {
        if self.nbits < n {
            self.refill();
        }
        // Fails exactly when `n > 32` or `n > nbits` (`nbits <= 64` always holds).
        let (ok, acc, nbits) = bits::consume_bits(self.acc, self.nbits, n);
        if !ok {
            return Err(Error::Truncated);
        }
        self.acc = acc;
        self.nbits = nbits;
        Ok(())
    }

    /// Reads `n <= 32` bits as an unsigned integer.
    ///
    /// # Errors
    /// [`Error::Truncated`] if fewer than `n` bits remain.
    pub fn read(&mut self, n: u32) -> Result<u32, Error> {
        let (value, available) = self.peek(n);
        if available < n || n > 32 {
            return Err(Error::Truncated);
        }
        self.consume(n)?;
        Ok(value)
    }

    /// Reads a single bit as a boolean.
    ///
    /// # Errors
    /// [`Error::Truncated`] at end of input.
    pub fn read_bit(&mut self) -> Result<bool, Error> {
        Ok(self.read(1)? == 1)
    }

    /// Skips to the next byte boundary and reports whether the skipped bits were all zero.
    ///
    /// # Errors
    /// Never fails in practice; the signature leaves room for truncation checks.
    pub fn align_to_byte(&mut self) -> Result<bool, Error> {
        let pad = self.nbits % 8;
        let value = self.read(pad)?;
        Ok(value == 0)
    }

    /// Total number of bits consumed so far.
    #[must_use]
    pub fn bit_position(&self) -> u64 {
        let loaded = u64::try_from(self.next_byte)
            .unwrap_or(u64::MAX)
            .saturating_mul(8);
        loaded.saturating_sub(u64::from(self.nbits))
    }

    /// Byte offset of the next unread byte; only meaningful when byte aligned.
    fn aligned_byte_offset(&self) -> usize {
        let buffered = usize::try_from(self.nbits / 8).unwrap_or(usize::MAX);
        self.next_byte.saturating_sub(buffered)
    }

    /// Takes `len` raw bytes; the reader must be at a byte boundary.
    ///
    /// # Errors
    /// [`Error::Truncated`] if fewer than `len` bytes remain, or
    /// [`Error::InvalidIr`] if the reader is not byte aligned.
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], Error> {
        if !self.nbits.is_multiple_of(8) {
            return Err(Error::InvalidIr("unaligned byte read"));
        }
        let start = self.aligned_byte_offset();
        let end = start.checked_add(len).ok_or(Error::Truncated)?;
        let bytes = self.data.get(start..end).ok_or(Error::Truncated)?;
        self.next_byte = end;
        self.acc = 0;
        self.nbits = 0;
        Ok(bytes)
    }

    /// True when every input bit has been consumed.
    #[must_use]
    pub fn is_at_end(&self) -> bool {
        self.nbits == 0 && self.next_byte >= self.data.len()
    }

    /// Number of whole bytes not yet consumed (rounding partial bytes down).
    #[must_use]
    pub fn remaining_bytes(&self) -> usize {
        let buffered = usize::try_from(self.nbits / 8).unwrap_or(0);
        self.data
            .len()
            .saturating_sub(self.next_byte)
            .saturating_add(buffered)
    }
}

#[cfg(test)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;

    #[test]
    fn reads_lsb_first() {
        let data = [0b1010_1100u8, 0xFF, 0x01];
        let mut r = BitReader::new(&data);
        assert_eq!(r.read(2).unwrap(), 0b00);
        assert_eq!(r.read(3).unwrap(), 0b011);
        assert_eq!(r.read(3).unwrap(), 0b101);
        assert_eq!(r.bit_position(), 8);
        assert_eq!(r.read(9).unwrap(), 0x1FF);
        assert_eq!(r.read(7).unwrap(), 0);
        assert!(r.is_at_end());
        assert_eq!(r.read(1), Err(Error::Truncated));
        assert_eq!(r.read(0).unwrap(), 0);
    }

    #[test]
    fn peek_reports_available() {
        let data = [0xABu8];
        let mut r = BitReader::new(&data);
        assert_eq!(r.peek(12), (0xAB, 8));
        assert_eq!(r.consume(9), Err(Error::Truncated));
        assert!(r.consume(4).is_ok());
        assert_eq!(r.peek(8), (0xA, 4));
        assert_eq!(r.consume(33), Err(Error::Truncated));
    }

    #[test]
    fn alignment_and_bytes() {
        let data = [0b0000_0001u8, 7, 8, 9];
        let mut r = BitReader::new(&data);
        assert!(r.read_bit().unwrap());
        assert!(r.align_to_byte().unwrap());
        assert_eq!(r.remaining_bytes(), 3);
        assert_eq!(r.read_bytes(2).unwrap(), &[7, 8]);
        assert_eq!(r.read_bytes(2), Err(Error::Truncated));
        assert_eq!(r.read(8).unwrap(), 9);
        let data2 = [0b0000_0110u8];
        let mut r2 = BitReader::new(&data2);
        assert!(!r2.read_bit().unwrap());
        assert!(!r2.align_to_byte().unwrap());
        let mut r3 = BitReader::new(&data2);
        r3.read(1).unwrap();
        assert!(r3.read_bytes(0).is_err());
        assert_eq!(
            r3.read_bytes(usize::MAX),
            Err(Error::InvalidIr("unaligned byte read"))
        );
    }

    #[test]
    fn reads_32_bits() {
        let data = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut r = BitReader::new(&data);
        r.read(4).unwrap();
        assert_eq!(r.read(32).unwrap(), 0x5040_3020);
    }

    /// A reader over `data` with exactly `remaining` unread bits left.
    fn reader_with_remaining(data: &[u8], remaining: u64) -> BitReader<'_> {
        let mut r = BitReader::new(data);
        let total = data.len() as u64 * 8;
        for _ in 0..total - remaining {
            r.read(1).unwrap();
        }
        r
    }

    const WIDTHS: [u32; 9] = [1, 2, 3, 7, 8, 9, 16, 31, 32];

    fn boundary_data() -> Vec<u8> {
        (0..12u8)
            .map(|i| i.wrapping_mul(37).wrapping_add(0x5B))
            .collect()
    }

    #[test]
    fn peek_at_end_boundary() {
        let data = boundary_data();
        for w in WIDTHS {
            let n = u64::from(w);
            let (_, avail) = reader_with_remaining(&data, n).peek(w);
            assert_eq!(avail, w, "exactly at, width {w}");
            let (_, avail) = reader_with_remaining(&data, n - 1).peek(w);
            assert_eq!(avail, w - 1, "one before, width {w}");
            let (_, avail) = reader_with_remaining(&data, n + 1).peek(w);
            assert_eq!(avail, w, "one past, width {w}");
        }
    }

    #[test]
    fn consume_at_end_boundary() {
        let data = boundary_data();
        for w in WIDTHS {
            let n = u64::from(w);
            let mut r = reader_with_remaining(&data, n);
            assert_eq!(r.consume(w), Ok(()), "exactly at, width {w}");
            assert!(r.is_at_end());
            let mut r = reader_with_remaining(&data, n - 1);
            assert_eq!(r.consume(w), Err(Error::Truncated), "one before, width {w}");
            let mut r = reader_with_remaining(&data, n + 1);
            assert_eq!(r.consume(w), Ok(()), "one past, width {w}");
            assert_eq!(r.bit_position(), data.len() as u64 * 8 - 1);
        }
    }

    #[test]
    fn read_at_end_boundary() {
        let data = boundary_data();
        let last = u32::from(*data.last().unwrap());
        for w in WIDTHS {
            let n = u64::from(w);
            let mut r = reader_with_remaining(&data, n);
            let got = r.read(w).unwrap();
            assert!(r.is_at_end());
            if w <= 8 {
                assert_eq!(got, last >> (8 - w), "exactly at, width {w}");
            }
            let mut r = reader_with_remaining(&data, n - 1);
            assert_eq!(r.read(w), Err(Error::Truncated), "one before, width {w}");
            let mut r = reader_with_remaining(&data, n + 1);
            r.read(w).unwrap();
            assert_eq!(r.read(1).map(|_| ()), Ok(()), "one past, width {w}");
            assert!(r.is_at_end());
        }
    }

    #[test]
    fn consume_refills_without_peek() {
        let data = boundary_data();
        let mut r = BitReader::new(&data);
        // Three 32-bit consumes cross the 64-bit buffer, so the third must refill itself.
        for _ in 0..3 {
            assert_eq!(r.consume(32), Ok(()));
        }
        assert_eq!(r.bit_position(), 96);
        assert!(r.is_at_end());
        assert_eq!(r.consume(1), Err(Error::Truncated));
        let mut r = BitReader::new(&data);
        assert_eq!(r.consume(5), Ok(()));
        assert_eq!(
            r.read(8).unwrap(),
            (u32::from(data[0]) >> 5) | ((u32::from(data[1]) & 0x1F) << 3)
        );
    }

    #[test]
    fn peek_values_near_end() {
        let data = [0xFFu8, 0x0F];
        let mut r = reader_with_remaining(&data, 12);
        assert_eq!(r.peek(12), (0x0FF, 12));
        assert_eq!(r.peek(13), (0x0FF, 12));
        assert_eq!(r.read(12).unwrap(), 0x0FF);
        assert_eq!(r.peek(1), (0, 0));
        assert_eq!(r.read(33), Err(Error::Truncated));
    }

    #[test]
    fn mask() {
        assert_eq!(low_mask(0), 0);
        assert_eq!(low_mask(3), 7);
        assert_eq!(low_mask(64), u64::MAX);
        assert_eq!(low_mask(65), u64::MAX);
    }
}
