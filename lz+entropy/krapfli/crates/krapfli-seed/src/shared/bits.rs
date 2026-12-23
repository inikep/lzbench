// SPDX-License-Identifier: MIT
//! Least-significant-bit-first bit writer used by the fast encoders.
//!
//! The layout matches `BrotliWriteBits` in `c/enc/write_bits.h` of the pinned
//! reference: bits are written into increasing byte addresses and, within a
//! byte, from the least significant bit upwards. Every write also clears the
//! bits above the new position in the byte it lands in, so the writer never
//! needs a separate "prepare storage" step after the first byte.

/// Bytes a write touches, and therefore the headroom the buffer must keep.
pub(crate) const WRITE_SLACK: usize = 8;

/// Statically selected initialized storage for a bit writer.
///
/// Slice storage has a fixed bound (mbrotli also wrote into vectors).
pub(crate) trait ByteBuffer {
    fn bytes(&self) -> &[u8];
    fn window(&mut self, range: ::core::ops::Range<usize>) -> Option<&mut [u8]>;

    #[inline]
    fn copy_bytes(&mut self, start: usize, data: &[u8]) -> bool {
        let Some(window) = self.window(start..start.saturating_add(data.len())) else {
            return false;
        };
        crate::checked::copy(window, data);
        true
    }
}

impl ByteBuffer for [u8] {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self
    }

    #[inline]
    fn window(&mut self, range: ::core::ops::Range<usize>) -> Option<&mut [u8]> {
        self.get_mut(range)
    }
}

/// Cursor into a caller-owned byte buffer that appends individual bits.
pub(crate) struct BitWriter<'a, B: ByteBuffer + ?Sized = [u8]> {
    storage: &'a mut B,
    position: usize,
    overflowed: bool,
}

impl<'a> BitWriter<'a> {
    /// Creates a writer that resumes at bit `position` of `storage`.
    ///
    /// The caller owns the invariant that `storage[position >> 3]` already
    /// holds the partially filled byte, exactly as the reference encoder seeds
    /// the first two bytes with the stream header.
    pub(crate) const fn new(storage: &'a mut [u8], position: usize) -> Self {
        Self {
            storage,
            position,
            overflowed: false,
        }
    }
}

impl<B: ByteBuffer + ?Sized> BitWriter<'_, B> {
    /// Returns the current bit position.
    pub(crate) const fn position(&self) -> usize {
        self.position
    }

    /// Returns `true` when a write was refused because the buffer was full.
    ///
    /// A writer that has overflowed keeps its position advancing so callers can
    /// still finish their control flow, but the produced bytes are meaningless
    /// and the encoder turns this into an error.
    pub(crate) const fn overflowed(&self) -> bool {
        self.overflowed
    }

    /// Returns the byte at `index`, or zero when it lies past the buffer.
    pub(crate) fn byte(&self, index: usize) -> u8 {
        match self.storage.bytes().get(index) {
            Some(&byte) => byte,
            None => 0,
        }
    }

    /// Overwrites the byte at `index`, ignoring an index past the buffer.
    ///
    /// The encoder uses this to restore the partial byte it carried into a
    /// meta-block after deciding to store that meta-block uncompressed.
    pub(crate) fn set_byte(&mut self, index: usize, value: u8) {
        let Some(end) = index.checked_add(1) else {
            self.overflowed = true;
            return;
        };
        match self
            .storage
            .window(index..end)
            .and_then(|bytes| bytes.first_mut())
        {
            Some(byte) => *byte = value,
            None => self.overflowed = true,
        }
    }

    /// Appends the `n_bits` low bits of `bits`; `n_bits` is at most 56 and
    /// `bits` has no bits above them.
    ///
    /// Like the reference writer this materialises a whole machine word, which
    /// clears the seven bytes that follow the new position. Callers therefore
    /// have to provide [`WRITE_SLACK`] bytes of headroom past the largest
    /// position they will reach.
    ///
    /// # Panics
    ///
    /// Never panics; a write past the end of the buffer sets the overflow flag
    /// instead.
    #[inline]
    pub(crate) fn write(&mut self, n_bits: u32, bits: u64) {
        let start = self.position >> 3;
        let window = self
            .storage
            .window(start..start.saturating_add(WRITE_SLACK))
            .and_then(<[u8]>::first_chunk_mut::<WRITE_SLACK>);
        let Some(window) = window else {
            self.overflowed = true;
            self.position = self
                .position
                .saturating_add(crate::cast::u32_to_usize(n_bits));
            return;
        };
        let value = u64::from(window[0]) | (bits << (self.position & 7));
        *window = value.to_le_bytes();
        self.position = self
            .position
            .saturating_add(crate::cast::u32_to_usize(n_bits));
    }

    /// Drops everything written after bit `position` and resumes there.
    pub(crate) fn rewind(&mut self, position: usize) {
        // `1 << (position & 7)` is at least 1, so this never wraps.
        let mask = (1u16 << (position & 7)).wrapping_sub(1);
        if let Some(byte) = self
            .storage
            .window((position >> 3)..(position >> 3).saturating_add(1))
            .and_then(|bytes| bytes.first_mut())
        {
            // `mask` is below 128, so its low byte is all of it.
            let [low, _] = mask.to_le_bytes();
            *byte &= low;
        } else {
            self.overflowed = true;
        }
        self.position = position;
    }

    /// Advances to the next byte boundary, leaving the skipped bits zero.
    pub(crate) const fn align(&mut self) {
        self.position = self.position.saturating_add(7) & !7;
    }

    /// Advances to the next byte boundary and clears the byte landed on.
    ///
    /// Mirrors `JumpToByteBoundary`: the caller reads that byte back as the
    /// partial byte carried into the next meta-block, so in a reused buffer it
    /// has to be cleared rather than left holding an older stream's bits.
    pub(crate) fn jump_to_byte_boundary(&mut self) {
        self.align();
        self.prepare_storage();
    }

    /// Clears the byte at the current, byte-aligned position.
    ///
    /// Mirrors `BrotliWriteBitsPrepareStorage`.
    pub(crate) fn prepare_storage(&mut self) {
        match self
            .storage
            .window((self.position >> 3)..(self.position >> 3).saturating_add(1))
            .and_then(|bytes| bytes.first_mut())
        {
            Some(byte) => *byte = 0,
            None => self.overflowed = true,
        }
    }

    /// Copies `data` verbatim at the current, byte-aligned position.
    pub(crate) fn write_bytes(&mut self, data: &[u8]) {
        let start = self.position >> 3;
        if !self.storage.copy_bytes(start, data) {
            self.overflowed = true;
            self.position = self.position.saturating_add(data.len() << 3);
            return;
        }
        self.position = self.position.saturating_add(data.len() << 3);
        match self
            .storage
            .window((self.position >> 3)..(self.position >> 3).saturating_add(1))
            .and_then(|bytes| bytes.first_mut())
        {
            Some(byte) => *byte = 0,
            None => self.overflowed = true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copied_bytes_that_do_not_fit_still_advance_the_position() {
        let mut storage = vec![0u8; 4];
        let mut writer = BitWriter::new(&mut storage, 0);
        writer.write_bytes(b"too long to fit");
        assert!(writer.overflowed());
        assert_eq!(writer.position(), 15 * 8);
    }

    #[test]
    fn copied_bytes_advance_the_position_by_eight_bits_each() {
        let mut storage = vec![0xAAu8; 16];
        let mut writer = BitWriter::new(&mut storage, 0);
        writer.write_bytes(b"abc");
        assert_eq!(writer.position(), 24);
        writer.write(8, u64::from(b'd'));
        assert_eq!(writer.position(), 32);
        assert!(!writer.overflowed());
        assert_eq!(&storage[..4], b"abcd");
    }

    /// Largest number of bits a single [`BitWriter::write`] call accepts.
    const MAX_BITS_PER_WRITE: u32 = 56;

    #[test]
    fn the_widest_write_fits_at_every_bit_offset() {
        let value = (1u64 << MAX_BITS_PER_WRITE) - 1;
        for offset in 0..8u32 {
            let mut fields = vec![(offset, 0)];
            fields.push((MAX_BITS_PER_WRITE, value));
            let (storage, position) = writer_output(&fields);
            assert_eq!(
                position,
                usize::try_from(offset + MAX_BITS_PER_WRITE).unwrap()
            );
            let written = u64::from_le_bytes(storage[..8].try_into().unwrap());
            assert_eq!(written, value << offset);
        }
    }

    fn writer_output(bits: &[(u32, u64)]) -> (Vec<u8>, usize) {
        let mut storage = vec![0u8; 64];
        let mut writer = BitWriter::new(&mut storage, 0);
        for &(n, value) in bits {
            writer.write(n, value);
        }
        let position = writer.position();
        assert!(!writer.overflowed());
        (storage, position)
    }

    #[test]
    fn writes_bits_least_significant_first() {
        let (storage, position) = writer_output(&[(1, 1), (2, 2), (5, 0b10101)]);
        assert_eq!(position, 8);
        assert_eq!(storage[0], 0b1010_1101);
    }

    #[test]
    fn writes_across_a_byte_boundary() {
        let (storage, position) = writer_output(&[(4, 0xF), (8, 0xA5)]);
        assert_eq!(position, 12);
        assert_eq!(storage[0], 0x5F);
        assert_eq!(storage[1], 0x0A);
    }

    #[test]
    fn writes_the_widest_supported_field() {
        let value = (1u64 << 56) - 1;
        let (storage, position) = writer_output(&[(3, 5), (56, value)]);
        assert_eq!(position, 59);
        assert_eq!(storage[0], 0b1111_1101);
        assert_eq!(&storage[1..7], &[0xFF; 6]);
        assert_eq!(storage[7], 0b0000_0111);
    }

    #[test]
    fn zero_width_writes_leave_the_stream_untouched() {
        let (storage, position) = writer_output(&[(3, 5), (0, 0), (3, 5)]);
        assert_eq!(position, 6);
        assert_eq!(storage[0], 0b0010_1101);
    }

    #[test]
    fn clears_the_bytes_that_follow_the_write() {
        let mut storage = vec![0xFFu8; 16];
        storage[0] = 0;
        let mut writer = BitWriter::new(&mut storage, 0);
        writer.write(4, 0);
        assert_eq!(&storage[..8], &[0u8; 8]);
        assert_eq!(&storage[8..], &[0xFFu8; 8]);
    }

    #[test]
    fn rewind_discards_bits_written_after_the_mark() {
        let mut storage = vec![0u8; 16];
        let mut writer = BitWriter::new(&mut storage, 0);
        writer.write(5, 0b10101);
        let mark = writer.position();
        writer.write(20, 0xF_FFFF);
        writer.rewind(mark);
        assert_eq!(writer.position(), 5);
        assert_eq!(storage[0], 0b0001_0101);
    }

    #[test]
    fn align_moves_to_the_next_byte_boundary() {
        let mut storage = vec![0u8; 8];
        let mut writer = BitWriter::new(&mut storage, 0);
        writer.write(3, 0b111);
        writer.align();
        assert_eq!(writer.position(), 8);
        writer.align();
        assert_eq!(writer.position(), 8);
    }

    #[test]
    fn jumping_to_a_byte_boundary_clears_the_byte_landed_on() {
        let mut storage = vec![0xFFu8; 16];
        storage[0] = 0;
        let mut writer = BitWriter::new(&mut storage, 0);
        writer.write(3, 0b101);
        writer.jump_to_byte_boundary();
        assert_eq!(writer.position(), 8);
        assert_eq!(storage[0], 0b101);
        assert_eq!(storage[1], 0);
    }

    #[test]
    fn preparing_storage_clears_only_the_current_byte() {
        let mut storage = vec![0xFFu8; 4];
        let mut writer = BitWriter::new(&mut storage, 16);
        writer.prepare_storage();
        assert_eq!(storage, vec![0xFF, 0xFF, 0x00, 0xFF]);
    }

    #[test]
    fn preparing_storage_past_the_buffer_reports_an_overflow() {
        let mut storage = vec![0u8; 1];
        let mut writer = BitWriter::new(&mut storage, 64);
        writer.prepare_storage();
        assert!(writer.overflowed());
    }

    #[test]
    fn write_bytes_copies_verbatim_and_clears_the_next_byte() {
        let mut storage = vec![0xFFu8; 16];
        storage[0] = 0;
        let mut writer = BitWriter::new(&mut storage, 0);
        writer.write(8, 0x41);
        writer.write_bytes(&[1, 2, 3]);
        let position = writer.position();
        assert_eq!(&storage[..5], &[0x41, 1, 2, 3, 0]);
        assert_eq!(position, 32);
    }

    #[test]
    fn reports_overflow_instead_of_panicking() {
        let mut storage = vec![0u8; WRITE_SLACK + 1];
        let mut writer = BitWriter::new(&mut storage, 0);
        writer.write(8, 0xFF);
        assert!(!writer.overflowed());
        writer.write(8, 0xFF);
        assert!(!writer.overflowed());
        writer.write(8, 0xFF);
        assert!(writer.overflowed());
    }

    #[test]
    fn set_byte_overwrites_and_reports_an_out_of_range_index() {
        let mut storage = vec![0u8; 2];
        let mut writer = BitWriter::new(&mut storage, 0);
        writer.set_byte(1, 0xAB);
        assert!(!writer.overflowed());
        writer.set_byte(9, 0xCD);
        assert!(writer.overflowed());
        assert_eq!(storage[1], 0xAB);
    }

    #[test]
    fn byte_reads_past_the_buffer_as_zero() {
        let mut storage = vec![7u8; 1];
        let writer = BitWriter::new(&mut storage, 0);
        assert_eq!(writer.byte(0), 7);
        assert_eq!(writer.byte(9), 0);
    }
}
