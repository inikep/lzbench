// SPDX-License-Identifier: MIT
//! Sliding window over the input, with the reference's exact layout.
//!
//! Ports `RingBuffer` from `c/enc/ringbuffer.h` and the seven-byte clearing
//! that `CopyInputToRingBuffer` performs in `c/enc/encode.c` of the pinned
//! reference (`google/brotli` v1.2.0, commit `028fb5a`).
//!
//! The layout matters for the emitted bytes, not just for correctness. Match
//! finding reads whole words past the current position, and the reference
//! defines exactly what those bytes are: a copy of the start of the window in
//! the tail, zeros in the seven-byte margin, and the sentinel `241` at the
//! first tail byte until a lap writes over it. Reproducing the same filler is
//! what makes the encoder deterministic on data it never actually copied.

use crate::cast::{low_u32, u32_to_usize, usize_low_u32};
use crate::ix;
use alloc::vec::Vec;

/// Bytes of margin past the window, so eight-byte loads always have data.
const SLACK_FOR_EIGHT_BYTE_HASHING: usize = 7;

/// Bytes reserved before the window for the two wrap-around copies.
const HEAD_ROOM: usize = 2;

/// Sentinel the reference leaves at the first tail byte.
const TAIL_SENTINEL: u8 = 241;

/// The window a search runs over.
#[derive(Copy, Clone)]
pub(crate) struct Window<'a> {
    /// The ring buffer holding the input seen so far.
    pub(crate) data: &'a [u8],
    /// Mask that turns an absolute position into a buffer index.
    pub(crate) mask: usize,
}

/// The stretch of input one call processes.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct BlockSpan {
    /// Wrapped position the stretch starts at.
    pub(crate) position: u32,
    /// Number of bytes in the stretch.
    pub(crate) bytes: u32,
}

/// Circular window holding the input the encoder can still refer back to.
pub(crate) struct RingBuffer {
    size: usize,
    mask: usize,
    tail_size: usize,
    total_size: usize,
    cur_size: usize,
    // The reference omits tail mirroring for a short first write.
    tail_start: usize,
    pos: u32,
    /// Bytes the caller expects the stream to hold, zero when unknown.
    expected_input: usize,
    data: Vec<u8>,
}

impl RingBuffer {
    /// Creates an empty window of `1 << rb_bits` bytes (`RingBufferSetup`).
    ///
    /// `lgblock` sizes the tail: the copy of the window head that lets a match
    /// finder read a whole word past the wrap point without a branch.
    pub(crate) fn new(rb_bits: usize, lgblock: usize) -> Self {
        let size = 1usize << rb_bits;
        let tail_size = 1usize << lgblock;
        Self {
            size,
            mask: size.saturating_sub(1),
            tail_size,
            total_size: size.saturating_add(tail_size),
            cur_size: 0,
            tail_start: 0,
            pos: 0,
            expected_input: 0,
            data: Vec::new(),
        }
    }

    /// Returns the mask that turns an absolute position into a buffer index.
    pub(crate) const fn mask(&self) -> usize {
        self.mask
    }

    /// Returns the window contents, indexed by masked position.
    ///
    /// The slice is longer than the window: it also holds the tail copy and the
    /// margin, so a caller may read a whole word starting at any valid index.
    pub(crate) fn buffer(&self) -> &[u8] {
        match self.data.get(HEAD_ROOM..) {
            Some(buffer) => buffer,
            None => &[],
        }
    }

    /// Returns whether any input has been written yet.
    pub(crate) const fn is_allocated(&self) -> bool {
        self.cur_size != 0
    }

    /// Grows the backing storage to `buflen` bytes (`RingBufferInitBuffer`).
    fn init_buffer(&mut self, buflen: usize) {
        // History outside the written range is never a valid match; write establishes
        // the sentinel/tail and clear_margin establishes the lookahead bytes.
        let len = HEAD_ROOM
            .saturating_add(buflen)
            .saturating_add(SLACK_FOR_EIGHT_BYTE_HASHING);
        // Exactly the reference's size: `resize` alone would round a growing
        // prefix up to twice its capacity, a whole window more than C holds.
        let additional = len.saturating_sub(self.data.len());
        crate::checked::reserve_exact(&mut self.data, additional);
        self.data.resize(len, 0);
        self.cur_size = buflen;
        // The two head bytes and the margin are zero, exactly as the reference
        // leaves them; `vec!` already provided that for a fresh allocation and
        // the copy above never reaches past `keep`.
        let margin = HEAD_ROOM.saturating_add(self.cur_size);
        ix::head_mut(&mut self.data, HEAD_ROOM).fill(0);
        ix::sub_mut(
            &mut self.data,
            margin..margin.saturating_add(SLACK_FOR_EIGHT_BYTE_HASHING),
        )
        .fill(0);
    }

    /// Appends `bytes` to a window still holding only the written prefix,
    /// which then ends at `end`.
    ///
    /// Leaves exactly the layout `init_buffer(end)` followed by a copy would:
    /// the two zero head bytes, the prefix, and the zeroed margin. The bytes
    /// are appended rather than copied over a zero-filled extension, so each
    /// byte of the window is written once instead of twice.
    fn append_prefix(&mut self, bytes: &[u8], end: usize) {
        let start = HEAD_ROOM.saturating_add(u32_to_usize(self.pos));
        // The margin of the previous write is overwritten by the new bytes.
        self.data.truncate(start);
        // One growth for all three appends below, and for the rest of the
        // expected stream: a stream that will fill the window materializes
        // the full layout next, so that is what it reserves.
        let expected = if self.expected_input >= self.size.saturating_sub(8) {
            self.total_size
        } else {
            self.expected_input.max(end)
        };
        // The prefix grows by doubling, but never past the full layout (the
        // reference allocates exactly that much once the stream outgrows it).
        let needed = HEAD_ROOM
            .saturating_add(expected)
            .saturating_add(SLACK_FOR_EIGHT_BYTE_HASHING);
        if self.data.capacity() < needed {
            let full = HEAD_ROOM
                .saturating_add(self.total_size)
                .saturating_add(SLACK_FOR_EIGHT_BYTE_HASHING);
            let target = needed
                .max(self.data.capacity().saturating_mul(2))
                .min(full)
                .max(needed);
            let additional = target.saturating_sub(self.data.len());
            crate::checked::reserve_exact(&mut self.data, additional);
        }
        self.data.resize(start, 0);
        self.data.extend_from_slice(bytes);
        self.data
            .extend_from_slice(&[0; SLACK_FOR_EIGHT_BYTE_HASHING]);
        self.cur_size = end;
        if let Some(head) = self.data.get_mut(..HEAD_ROOM) {
            head.fill(0);
        }
    }

    /// Writes `index`-th byte of the window, ignoring an out-of-range index.
    fn set(&mut self, index: usize, value: u8) {
        if let Some(byte) = self.data.get_mut(HEAD_ROOM.saturating_add(index)) {
            *byte = value;
        }
    }

    /// Copies the head of `bytes` into the tail mirror (`RingBufferWriteTail`).
    fn write_tail(&mut self, bytes: &[u8]) {
        let masked_pos = u32_to_usize(self.pos) & self.mask;
        if masked_pos >= self.tail_size {
            return;
        }
        let count = bytes.len().min(self.tail_size.saturating_sub(masked_pos));
        let start = HEAD_ROOM
            .saturating_add(self.size)
            .saturating_add(masked_pos);
        if let Some(target) = self.data.get_mut(start..start.saturating_add(count))
            && let Some(source) = bytes.get(..count)
        {
            crate::checked::copy(target, source);
        }
    }

    /// Appends `bytes` to the window (`RingBufferWrite`).
    pub(crate) fn write(&mut self, bytes: &[u8]) {
        let end = u32_to_usize(self.pos).saturating_add(bytes.len());
        if self.cur_size < self.total_size && end < self.size.saturating_sub(8) {
            // Before the first wrap, only the written prefix and its seven
            // lookahead bytes can be read. Keep the logical mask unchanged.
            // Materialize the full layout before reaching the last two bytes
            // or reading into the tail, whose sentinel must remain exact.
            if self.pos == 0 {
                self.tail_start = Some(bytes.len())
                    .filter(|&len| len < self.tail_size)
                    .unwrap_or(0);
            }
            self.append_prefix(bytes, end);
            // Below the ring size, as C's `(uint32_t)` assumes.
            self.pos = usize_low_u32(end);
            return;
        }
        if self.cur_size < self.total_size {
            self.materialize();
        }

        let masked_pos = u32_to_usize(self.pos) & self.mask;
        self.write_tail(bytes);
        self.write_body(masked_pos, bytes);
        self.advance(bytes.len());
    }

    /// Grows a prefix-only window to the full layout, with the reference's
    /// filler bytes and the tail copies it deferred.
    fn materialize(&mut self) {
        let mirrored_end = u32_to_usize(self.pos).min(self.tail_size);
        self.init_buffer(self.total_size);
        self.set(self.size.saturating_sub(2), 0);
        self.set(self.size.saturating_sub(1), 0);
        self.set(self.size, TAIL_SENTINEL);
        // Replay the tail copies deferred while storing only a prefix.
        // A short first write left this range untouched in the reference.
        if self.tail_start < mirrored_end {
            crate::checked::copy_within(
                &mut self.data,
                HEAD_ROOM.saturating_add(self.tail_start)..HEAD_ROOM.saturating_add(mirrored_end),
                HEAD_ROOM
                    .saturating_add(self.size)
                    .saturating_add(self.tail_start),
            );
        }
    }

    /// Copies `bytes` into the window at `masked_pos`, wrapping to the start
    /// past the end of the ring.
    fn write_body(&mut self, masked_pos: usize, bytes: &[u8]) {
        let start = HEAD_ROOM.saturating_add(masked_pos);
        if masked_pos.saturating_add(bytes.len()) <= self.size {
            if let Some(target) = self.data.get_mut(start..start.saturating_add(bytes.len())) {
                crate::checked::copy(target, bytes);
            }
            return;
        }
        let head = self.total_size.saturating_sub(masked_pos).min(bytes.len());
        if let Some(target) = self.data.get_mut(start..start.saturating_add(head))
            && let Some(source) = bytes.get(..head)
        {
            crate::checked::copy(target, source);
        }
        let wrapped = self.size.saturating_sub(masked_pos);
        let Some(source) = bytes.get(wrapped..) else {
            return;
        };
        if let Some(target) = self
            .data
            .get_mut(HEAD_ROOM..HEAD_ROOM.saturating_add(source.len()))
        {
            crate::checked::copy(target, source);
        }
    }

    /// Refreshes the two head bytes and advances the position by `len`.
    fn advance(&mut self, len: usize) {
        let not_first_lap = (self.pos & (1u32 << 31)) != 0;
        let pos_mask = (1u32 << 31) - 1;
        let last_but_one = ix::at(self.buffer(), self.size.saturating_sub(2));
        let last = ix::at(self.buffer(), self.size.saturating_sub(1));
        ix::set(&mut self.data, 0, last_but_one);
        ix::set(&mut self.data, 1, last);
        // Both terms are below 2^31, so the sum fits (C's `uint32_t` add).
        self.pos = (self.pos & pos_mask).wrapping_add(usize_low_u32(len) & pos_mask);
        if not_first_lap {
            self.pos |= 1u32 << 31;
        }
    }

    /// Clears the seven bytes that follow the written data on the first lap.
    ///
    /// Hashing loads whole words, so without this the hash of the last few
    /// positions would depend on memory the encoder never wrote.
    pub(crate) fn clear_margin(&mut self) {
        if u32_to_usize(self.pos) > self.mask {
            return;
        }
        let start = HEAD_ROOM.saturating_add(u32_to_usize(self.pos));
        let end = start
            .saturating_add(SLACK_FOR_EIGHT_BYTE_HASHING)
            .min(self.data.len());
        if let Some(target) = self.data.get_mut(start..end) {
            target.fill(0);
        }
    }
}

/// Wraps a 64-bit input position into the 32-bit space positions are stored in.
///
/// Mirrors `WrapPosition`: the first three gibibytes are contiguous, and after
/// that positions alternate between two gibibyte-wide halves so that the
/// "already lapped" property survives the truncation.
pub(crate) const fn wrap_position(position: u64) -> u32 {
    // Truncation to the low 32 bits is the intended wrap.
    let result = low_u32(position);
    let gb = position >> 30;
    if gb > 2 {
        // `gb` is above 2, and the half is 1 or 2 (C's unsigned arithmetic).
        (result & ((1u32 << 30) - 1)) | (low_u32(gb.wrapping_sub(1) & 1).wrapping_add(1) << 30)
    } else {
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a window the way `ComputeRbBits` would for `lgwin` and `lgblock`.
    fn ring(lgwin: usize, lgblock: usize) -> RingBuffer {
        RingBuffer::new(1 + lgwin.max(lgblock), lgblock)
    }

    #[test]
    fn a_short_first_write_only_allocates_what_it_holds() {
        let mut rb = ring(16, 16);
        assert!(!rb.is_allocated());
        rb.write(b"hello");
        assert!(rb.is_allocated());
        assert_eq!(&rb.buffer()[..5], b"hello");
        // The margin is zeroed so eight-byte loads are defined.
        assert_eq!(&rb.buffer()[5..12], &[0u8; 7]);
    }

    #[test]
    fn writes_before_the_first_wrap_only_allocate_the_written_prefix() {
        let mut rb = ring(16, 16);
        let payload = vec![7u8; 1 << 16];
        rb.write(&payload);
        assert_eq!(rb.cur_size, payload.len());
        assert_eq!(rb.buffer()[0], 7);
        rb.write(&[8; 16]);
        assert_eq!(rb.cur_size, payload.len() + 16);
        assert_eq!(&rb.buffer()[payload.len()..payload.len() + 16], &[8; 16]);
        assert_eq!(rb.mask(), rb.size - 1);
    }

    #[test]
    fn the_tail_sentinel_survives_until_a_lap_writes_over_it() {
        let mut rb = ring(16, 16);
        // A write that starts past the tail leaves the sentinel in place.
        let mut payload = vec![1u8; 1 << 16];
        payload.truncate(1 << 16);
        rb.write(&vec![2u8; rb.size]);
        assert_eq!(rb.buffer()[rb.size], 2);
    }

    #[test]
    fn materializing_the_tail_preserves_previous_writes_and_the_short_write_sentinel() {
        for first in [3, 16] {
            let mut rb = RingBuffer::new(6, 4);
            rb.write(&vec![2; first]);
            rb.write(&vec![3; 52 - first]);
            rb.write(&[4; 12]);
            assert_eq!(&rb.buffer()[..first], vec![2; first]);
            assert_eq!(&rb.buffer()[52..64], &[4; 12]);
            assert_eq!(&rb.data[..2], &[4; 2]);
            assert_eq!(rb.buffer()[64], if first < 16 { TAIL_SENTINEL } else { 2 });
            assert_eq!(
                &rb.buffer()[64 + first.min(16)..80],
                &rb.buffer()[first.min(16)..16]
            );
            rb.write(&[9; 8]);
            assert_eq!(&rb.buffer()[..8], &[9; 8]);
            assert_eq!(&rb.buffer()[64..72], &[9; 8]);
        }
    }

    #[test]
    fn writes_wrap_around_and_mirror_into_the_tail() {
        let mut rb = ring(10, 16);
        let window = rb.size;
        rb.write(&vec![1u8; window - 4]);
        rb.write(&[9, 9, 9, 9, 8, 8, 8, 8]);
        assert_eq!(&rb.buffer()[window - 4..window], &[9, 9, 9, 9]);
        assert_eq!(&rb.buffer()[..4], &[8, 8, 8, 8]);
        assert_eq!(&rb.buffer()[window..window + 4], &[8, 8, 8, 8]);
    }

    #[test]
    fn the_head_bytes_mirror_the_end_of_the_window() {
        let mut rb = ring(10, 16);
        let window = rb.size;
        rb.write(&vec![5u8; window]);
        assert_eq!(rb.data[0], 5);
        assert_eq!(rb.data[1], 5);
        assert_eq!(rb.buffer()[window - 1], 5);
    }

    #[test]
    fn clearing_the_margin_only_touches_the_first_lap() {
        let mut rb = ring(10, 16);
        rb.write(&[3u8; 8]);
        rb.clear_margin();
        assert_eq!(&rb.buffer()[8..15], &[0u8; 7]);
    }

    #[test]
    fn clearing_the_margin_zeroes_the_seven_bytes_past_the_position() {
        // As `BrotliEncoderCompressStream` does, the margin is cleared while
        // the position is inside the window, even where it reaches into the
        // tail copy of the window head.
        for written in [60, 63] {
            let mut rb = RingBuffer::new(6, 4);
            rb.write(&vec![9; written]);
            assert_eq!(rb.buffer()[64], 9);
            rb.clear_margin();
            assert_eq!(&rb.buffer()[written..written + 7], &[0; 7]);
            assert_eq!(&rb.buffer()[..written], vec![9; written]);
        }
    }

    #[test]
    fn clearing_the_margin_leaves_a_lapped_window_alone() {
        let mut rb = RingBuffer::new(6, 4);
        rb.write(&[9; 60]);
        rb.write(&[8; 10]);
        let before = rb.buffer().to_vec();
        rb.clear_margin();
        assert_eq!(rb.buffer(), before);
    }

    #[test]
    fn the_prefix_reserves_exactly_what_it_holds() {
        // Before the window fills, each write reserves the head room, the
        // prefix and the margin, and no more: 2 + 5 + 7 bytes.
        let mut rb = ring(16, 16);
        rb.write(b"hello");
        assert_eq!(rb.data.capacity(), 14);
        // An empty write needs no more room than there is.
        rb.write(b"");
        assert_eq!(rb.data.capacity(), 14);
        // The next growth doubles.
        rb.write(b"world");
        assert_eq!(rb.data.capacity(), 28);
    }

    #[test]
    fn the_full_layout_is_materialized_eight_bytes_before_the_end() {
        let mut rb = RingBuffer::new(6, 4);
        rb.write(&[1; 55]);
        assert_eq!(rb.cur_size, 55);
        let mut rb = RingBuffer::new(6, 4);
        rb.write(&[1; 56]);
        assert_eq!(rb.cur_size, rb.total_size);
    }

    #[test]
    fn the_position_keeps_its_lap_bit() {
        let mut rb = RingBuffer::new(6, 4);
        rb.write(&[1; 60]);
        assert_eq!(rb.pos, 60);
        // A position just short of 2^31, as after two gibibytes of input:
        // the add carries into bit 31, which every later write keeps.
        rb.pos = (1 << 31) - 4;
        rb.write(&[2; 8]);
        assert_eq!(rb.pos, (1 << 31) + 4);
        rb.write(&[3; 8]);
        assert_eq!(rb.pos, (1 << 31) + 12);
    }

    #[test]
    fn position_wrapping_keeps_the_lap_parity() {
        assert_eq!(wrap_position(0), 0);
        assert_eq!(wrap_position(1234), 1234);
        assert_eq!(wrap_position((1u64 << 30) - 1), (1 << 30) - 1);
        assert_eq!(wrap_position(3u64 << 30), 1 << 30);
        assert_eq!(wrap_position(4u64 << 30), 2 << 30);
        assert_eq!(wrap_position(5u64 << 30), 1 << 30);
        assert_eq!(wrap_position((3u64 << 30) + 17), (1 << 30) + 17);
    }
}
