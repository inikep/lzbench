// SPDX-License-Identifier: MIT
//! Least-significant-bit-first bit output, plus a bit counter with the same interface.
//!
//! The serializer writes through the [`BitSink`] trait, so the exact same code
//! path either produces bytes ([`BitWriter`]) or counts bits per category
//! ([`BitCounter`]). This makes cost estimates exact by construction.

use crate::bit_reader::low_mask;
use krapfli_verified::bits;

/// What part of a meta-block a group of bits belongs to (for cost breakdowns).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Category {
    /// Stream and meta-block headers, block type counts, distance parameters,
    /// context modes, tree counts, and the first block counts.
    Header,
    /// Prefix code definitions.
    PrefixCodes,
    /// Context map encodings.
    ContextMaps,
    /// Block switch commands inside the data.
    BlockSwitches,
    /// Literal symbols.
    Literals,
    /// Insert-and-copy command symbols.
    Commands,
    /// Insert and copy length extra bits.
    CommandExtra,
    /// Distance symbols.
    Distances,
    /// Distance extra bits.
    DistanceExtra,
}

impl Category {
    /// Number of categories.
    pub const COUNT: usize = 9;

    /// Dense index of the category.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Header => 0,
            Self::PrefixCodes => 1,
            Self::ContextMaps => 2,
            Self::BlockSwitches => 3,
            Self::Literals => 4,
            Self::Commands => 5,
            Self::CommandExtra => 6,
            Self::Distances => 7,
            Self::DistanceExtra => 8,
        }
    }
}

/// A destination for bits.
pub trait BitSink {
    /// Appends the low `nbits` (at most 56) bits of `value`, least significant first.
    fn put(&mut self, nbits: u32, value: u64);
    /// Total bits written so far.
    fn bit_len(&self) -> u64;
    /// Sets the category that subsequent bits are attributed to.
    fn set_category(&mut self, category: Category);
    /// Appends raw bytes; the sink must be byte aligned.
    fn put_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.put(8, u64::from(b));
        }
    }
    /// Writes zero bits up to the next byte boundary.
    fn pad_to_byte(&mut self) {
        let rem = self.bit_len() % 8;
        if rem != 0 {
            let pad = u32::try_from(8u64.saturating_sub(rem)).unwrap_or(0);
            self.put(pad, 0);
        }
    }
}

/// Writes bits into a growing byte vector.
///
/// Invariant: `nbits < 8` between calls; pending bits live in `acc`.
#[derive(Debug, Clone, Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    /// Creates an empty writer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Finishes the stream, padding the final partial byte with zeros.
    #[must_use]
    pub fn finish(mut self) -> Vec<u8> {
        self.pad_to_byte();
        self.bytes
    }
}

impl BitSink for BitWriter {
    fn put(&mut self, nbits: u32, value: u64) {
        let n = nbits.min(bits::MAX_WRITE_BITS);
        // `write_bits` rejects only a broken precondition: `nbits < 8` and
        // `acc < 2^nbits` are this type's invariant and the value is masked
        // to `n <= 56` bits, so `ok` is always true.
        let (ok, out, n_out, acc, n_acc) =
            bits::write_bits(self.acc, self.nbits, n, value & low_mask(n));
        if !ok {
            return;
        }
        let done = usize::try_from(n_out).unwrap_or(0);
        if let Some(completed) = out.to_le_bytes().get(..done) {
            self.bytes.extend_from_slice(completed);
        }
        self.acc = acc;
        self.nbits = n_acc;
    }

    fn bit_len(&self) -> u64 {
        let whole = u64::try_from(self.bytes.len()).unwrap_or(u64::MAX);
        whole
            .saturating_mul(8)
            .saturating_add(u64::from(self.nbits))
    }

    fn set_category(&mut self, _category: Category) {}

    fn put_bytes(&mut self, bytes: &[u8]) {
        if self.nbits == 0 {
            self.bytes.extend_from_slice(bytes);
        } else {
            for &b in bytes {
                self.put(8, u64::from(b));
            }
        }
    }
}

/// Counts bits per [`Category`] without storing them.
#[derive(Debug, Clone)]
pub struct BitCounter {
    counts: [u64; Category::COUNT],
    current: Category,
    total: u64,
}

impl BitCounter {
    /// Creates a counter starting at bit offset `start` (affects padding only).
    #[must_use]
    pub const fn new(start: u64) -> Self {
        Self {
            counts: [0; Category::COUNT],
            current: Category::Header,
            total: start,
        }
    }

    /// Bits attributed to `category`.
    #[must_use]
    pub fn count(&self, category: Category) -> u64 {
        self.counts.get(category.index()).copied().unwrap_or(0)
    }
}

impl BitSink for BitCounter {
    fn put(&mut self, nbits: u32, _value: u64) {
        let n = u64::from(nbits.min(56));
        if let Some(c) = self.counts.get_mut(self.current.index()) {
            *c = c.saturating_add(n);
        }
        self.total = self.total.saturating_add(n);
    }

    fn bit_len(&self) -> u64 {
        self.total
    }

    fn set_category(&mut self, category: Category) {
        self.current = category;
    }

    fn put_bytes(&mut self, bytes: &[u8]) {
        let n = u64::try_from(bytes.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(8);
        if let Some(c) = self.counts.get_mut(self.current.index()) {
            *c = c.saturating_add(n);
        }
        self.total = self.total.saturating_add(n);
    }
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
    use crate::bit_reader::BitReader;

    #[test]
    fn writer_round_trips_with_reader() {
        let mut w = BitWriter::new();
        w.put(3, 0b101);
        w.put(13, 0x1ABC);
        w.put(1, 1);
        w.put(24, 0xFF_FFFF);
        w.put(0, 0);
        w.pad_to_byte();
        w.put_bytes(&[9, 8]);
        w.put(4, 3);
        w.put_bytes(&[0xAB]);
        assert_eq!(w.bit_len(), 76);
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read(3).unwrap(), 0b101);
        assert_eq!(r.read(13).unwrap(), 0x1ABC);
        assert_eq!(r.read(1).unwrap(), 1);
        assert_eq!(r.read(24).unwrap(), 0xFF_FFFF);
        assert!(r.align_to_byte().unwrap());
        assert_eq!(r.read_bytes(2).unwrap(), &[9, 8]);
        assert_eq!(r.read(4).unwrap(), 3);
        assert_eq!(r.read(8).unwrap(), 0xAB);
    }

    #[test]
    fn value_is_masked() {
        let mut w = BitWriter::new();
        w.put(2, 0xFF);
        w.put(6, 0);
        assert_eq!(w.finish(), vec![3]);
    }

    #[test]
    fn counter_tracks_categories() {
        let mut c = BitCounter::new(3);
        c.put(5, 0);
        c.set_category(Category::Literals);
        c.put(7, 0);
        c.put_bytes(&[1, 2]);
        assert_eq!(c.count(Category::Header), 5);
        assert_eq!(c.count(Category::Literals), 23);
        assert_eq!(c.bit_len(), 31);
        c.pad_to_byte();
        assert_eq!(c.bit_len(), 32);
        let cats = [
            Category::Header,
            Category::PrefixCodes,
            Category::ContextMaps,
            Category::BlockSwitches,
            Category::Literals,
            Category::Commands,
            Category::CommandExtra,
            Category::Distances,
            Category::DistanceExtra,
        ];
        for (i, cat) in cats.iter().enumerate() {
            assert_eq!(cat.index(), i);
        }
        let mut w = BitWriter::new();
        w.set_category(Category::Literals);
        w.put_bytes(&[5]);
        assert_eq!(w.finish(), vec![5]);
    }

    /// A sink that relies on the trait's default `put_bytes` and `pad_to_byte`.
    #[derive(Default)]
    struct DefaultSink {
        puts: Vec<(u32, u64)>,
        bits: u64,
    }

    impl BitSink for DefaultSink {
        fn put(&mut self, nbits: u32, value: u64) {
            self.puts.push((nbits, value));
            self.bits += u64::from(nbits);
        }
        fn bit_len(&self) -> u64 {
            self.bits
        }
        fn set_category(&mut self, _category: Category) {}
    }

    #[test]
    fn default_put_bytes_puts_each_byte() {
        let mut s = DefaultSink::default();
        s.set_category(Category::Literals);
        s.put_bytes(&[0x12, 0xFE, 0x00]);
        assert_eq!(s.puts, vec![(8, 0x12), (8, 0xFE), (8, 0x00)]);
        assert_eq!(s.bit_len(), 24);
        s.put_bytes(&[]);
        assert_eq!(s.puts.len(), 3);
        s.put(3, 1);
        s.pad_to_byte();
        assert_eq!(s.puts.last(), Some(&(5, 0)));
        assert_eq!(s.bit_len(), 32);
        s.pad_to_byte();
        assert_eq!(s.puts.len(), 5);
    }

    #[test]
    fn writer_put_bytes_unaligned_and_empty() {
        let mut w = BitWriter::new();
        w.put(4, 0xA);
        w.put_bytes(&[0x12, 0x34]);
        w.put_bytes(&[]);
        assert_eq!(w.bit_len(), 20);
        assert_eq!(w.finish(), vec![0x2A, 0x41, 0x03]);
        let mut c = BitCounter::new(0);
        c.put_bytes(&[]);
        assert_eq!(c.bit_len(), 0);
        assert_eq!(c.count(Category::Header), 0);
    }
}
