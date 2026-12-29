//! The compressed data as a stream of bits
use super::DecompressError::{self, Truncated};

/// So many bytes can be read behind the end of an input. Whoever stops at the last of them has gone past the end.
pub(super) const PAD: usize = 32;
/// Copies all of `bytes` to `buffer`, from byte `at` on, and puts [`PAD`] zeros behind them. Returns everything up to there, or `None` if
/// there isn't enough room. (What a loop makes of bytes behind the end can get into the caller's buffer, so they must not be what is left
/// of another stream.)
#[inline(always)]
pub(super) fn padded<'a>(buffer: &'a mut [u8], at: usize, bytes: &[u8]) -> Option<&'a [u8]> {
    let end = at + bytes.len();
    let all = buffer.get_mut(..end + PAD)?;
    all.get_mut(at..end)?.copy_from_slice(bytes);
    *all.last_chunk_mut()? = [0; PAD];
    Some(all)
}

/// All of the compressed data, or a piece of it. Nobody goes past its end: whatever isn't there as a whole has to wait for the next one.
pub(super) struct Input<'a> {
    pub(super) data: &'a [u8],
    /// The next bit of `data`
    pub(super) pos: u64,
    /// The number of bits. Behind them, `data` has [`PAD`] more bytes: the next ones, or zeros if these aren't there yet.
    pub(super) end: u64,
    /// Nobody knows how much comes behind this piece.
    pub(super) more: bool,
    /// As long as everything is in the first so many bytes of `data`, nobody has to ask for the end. If nothing comes behind it, this can be
    /// all of them (see [`ASKS`]).
    pub(super) near: usize,
    /// A place in the output and in `data` to go back to from there: the last one where somebody has asked
    pub(super) before: (usize, u64),
}
/// `next` is the byte of the input behind those that are in a buffer, of which `left` bits are left.
#[inline(always)]
pub(super) fn position(next: usize, left: u32) -> u64 {
    8 * next as u64 - (left & 63) as u64
}

/// Whether the loop always asks for the end when it comes near it. Elsewhere, it goes past the end of an input that nothing comes behind.
/// Only invalid streams have to start again then, and take longer.
///
/// 64-bit ARM has enough registers to ask without a call, which takes less time than what else has to be done for the other way.
pub(super) const ASKS: bool = cfg!(target_arch = "aarch64") && !crate::common::NARROW;

impl<'a> Input<'a> {
    /// It starts at bit `pos`. The last [`PAD`] bytes don't belong to it.
    pub(super) fn new(data: &'a [u8], pos: u64, more: bool) -> Input<'a> {
        let len = data.len() - PAD;
        // The loops load 8 bytes at a time, and then only use bits from 7 of them.
        Input { data, pos, end: 8 * len as u64, more, near: (len + 1).max(8), before: (0, 0) }
    }

    /// The 8 bytes at `next`, if they aren't all in front of the end, for a loop that has decoded up to `at` in the output. It goes on
    /// with what is behind the end until it is past it. Then it has to go back to `before`.
    #[cfg_attr(target_arch = "aarch64", inline(always))]
    #[cfg_attr(not(target_arch = "aarch64"), cold, inline(never))]
    pub(super) fn load_behind(&mut self, at: usize, next: usize, left: u32) -> Option<u64> {
        let pos = position(next, left);
        if pos > self.end {
            return None;
        }
        self.before = (at, pos);
        load(self.data, next)
    }

    /// The whole bytes from the next bit on
    #[inline(never)]
    pub(super) fn bytes(&self) -> &'a [u8] {
        self.data.get(self.pos.div_ceil(8) as usize..(self.end >> 3) as usize).unwrap_or_default()
    }

    /// Takes the next one to four of them, as the lowest bytes of a number.
    #[inline(never)]
    pub(super) fn take(&mut self, bytes: u32) -> Result<u32, DecompressError> {
        let start = self.pos;
        self.pos = start.next_multiple_of(8);
        let all = self.peek() as u32;
        let end = self.pos + 8 * bytes as u64;
        let is_there = end <= self.end;
        self.pos = if is_there { end } else { start };
        if is_there { Ok(all & !0 >> (32 - 8 * bytes)) } else { Err(Truncated) }
    }

    /// The next 57 bits or more
    #[inline(always)]
    pub(super) fn peek(&self) -> u64 {
        peek(self.data, self.pos)
    }
}

#[inline(always)]
fn load(data: &[u8], next: usize) -> Option<u64> {
    data.get(next..)?.first_chunk().map(|bytes| u64::from_le_bytes(*bytes))
}

/// The 57 bits or more of `data` from bit `pos` on
#[inline(never)]
pub(super) fn peek(data: &[u8], pos: u64) -> u64 {
    load(data, (pos >> 3) as usize).unwrap_or_default() >> (pos & 7)
}
