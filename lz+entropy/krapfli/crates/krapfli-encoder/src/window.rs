// SPDX-License-Identifier: MIT
//! The window size header of a Brotli stream: reading it, rewriting it, and
//! comparing streams that differ only in it.
//!
//! The reference encoder at quality 11 makes the same choices for two window
//! sizes that both cover the input as long as it emits a single meta-block
//! (see [`crate::seeds`]), so a seed for a larger window can be derived from
//! the stock seed by rewriting the first bits, without running the encoder
//! again.

use krapfli::Limits;
use krapfli::ir::MetaBlock;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Input block size of the reference encoder at quality 11 for windows of
/// 18 bits and more (smaller windows take the whole input as one block).
const INPUT_BLOCK: usize = 1 << 18;

/// A window size header: its value and length in bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    /// Window size exponent, 10 to 24.
    pub lgwin: u8,
    /// Bits the header takes: 1, 4, or 7.
    pub bits: u32,
    /// The header bits, first bit lowest.
    value: u8,
}

impl Header {
    /// The header for `lgwin` (RFC 7932 section 9.1), or `None` outside 10..=24.
    #[must_use]
    pub fn for_lgwin(lgwin: u8) -> Option<Self> {
        let (value, bits) = match lgwin {
            16 => (0, 1),
            17 => (1, 7),
            18..=24 => ((lgwin.checked_sub(17)? << 1) | 1, 4),
            10..=15 => ((lgwin.checked_sub(8)? << 4) | 1, 7),
            _ => return None,
        };
        Some(Self { lgwin, bits, value })
    }

    /// The header at the start of `stream`, or `None` if it is empty or
    /// declares a large window.
    #[must_use]
    pub fn read(stream: &[u8]) -> Option<Self> {
        let first = *stream.first()?;
        let lgwin = if first & 1 == 0 {
            16
        } else if (first >> 1) & 7 != 0 {
            17u8.checked_add((first >> 1) & 7)?
        } else {
            match (first >> 4) & 7 {
                0 => 17,
                1 => return None,
                m => 8u8.checked_add(m)?,
            }
        };
        Self::for_lgwin(lgwin)
    }
}

/// Appends bits to a byte vector, first bit lowest.
struct BitWriter {
    out: Vec<u8>,
    acc: u32,
    used: u32,
}

impl BitWriter {
    fn put(&mut self, value: u8, bits: u32) {
        let mask = 1u32
            .checked_shl(bits)
            .map_or(u32::MAX, |m| m.wrapping_sub(1));
        self.acc |= (u32::from(value) & mask)
            .checked_shl(self.used)
            .unwrap_or(0);
        self.used = self.used.saturating_add(bits);
        while self.used >= 8 {
            self.out.push(self.acc.to_le_bytes()[0]);
            self.acc >>= 8;
            self.used = self.used.saturating_sub(8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.used > 0 {
            self.out.push(self.acc.to_le_bytes()[0]);
        }
        self.out
    }
}

/// The bits of `stream` after its header, packed from bit 0, with `prefix`
/// written first. The trailing padding of `stream` is kept, so the result
/// may end in one more zero byte than a minimal stream needs.
fn shifted(stream: &[u8], prefix: Option<Header>) -> Option<Vec<u8>> {
    let header = Header::read(stream)?;
    let mut writer = BitWriter {
        out: Vec::new(),
        acc: 0,
        used: 0,
    };
    writer
        .out
        .try_reserve_exact(stream.len().checked_add(1)?)
        .ok()?;
    if let Some(p) = prefix {
        writer.put(p.value, p.bits);
    }
    let (first, rest) = stream.split_first()?;
    writer.put(first >> header.bits, 8u32.saturating_sub(header.bits));
    for &byte in rest {
        writer.put(byte, 8);
    }
    Some(writer.finish())
}

/// `stream` with its window header replaced by the one for `lgwin`. The
/// result keeps every bit after the header, so when the header gets shorter
/// or longer the last byte may be padding only: the caller tries the stream
/// without it (see [`trim_candidates`]).
#[must_use]
pub fn with_window(stream: &[u8], lgwin: u8) -> Option<Vec<u8>> {
    shifted(stream, Some(Header::for_lgwin(lgwin)?))
}

/// The forms a rewritten stream can take: without its last byte when that
/// byte is zero (the shorter is the exact stream when it decodes), then as is.
#[must_use]
pub fn trim_candidates(stream: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    if let Some((0, head)) = stream.split_last()
        && !head.is_empty()
    {
        out.push(head);
    }
    out.push(stream);
    out
}

/// The stream the reference encoder produces with window `lgwin` (covering
/// the input), derived from `stock`, its stream for the stock window (see
/// [`crate::seeds`]): `None` unless `stock` decodes to `data` under `limits`
/// and holds at most one meta-block, `lgwin` covers `data`, and the rewritten
/// stream decodes to `data`. An uncompressed meta-block is byte aligned, so
/// a stream with one is only rewritten to a header of the same length. The
/// test `derived_windows_match_the_encoder` checks the result against the
/// encoder (on every dev corpus file up to 4 MiB as well, with
/// `KRAPFLI_DERIVE_FILES`).
#[must_use]
pub fn derive(stock: &[u8], lgwin: u8, data: &[u8], limits: &Limits) -> Option<Vec<u8>> {
    let window = 1usize.checked_shl(u32::from(lgwin))?.saturating_sub(16);
    let (stream, out) = krapfli::parse_with_output(stock, limits).ok()?;
    let aligned = stream
        .meta_blocks
        .iter()
        .any(|b| matches!(b, MetaBlock::Uncompressed(_)));
    let same_length = Header::read(stock)?.bits == Header::for_lgwin(lgwin)?.bits;
    // An input that ends exactly on an input block boundary may get its
    // only meta-block flushed before the end at the smaller window (with
    // an empty last meta-block after it), which the meta-block count does
    // not show.
    let on_boundary = data.len() >= INPUT_BLOCK && data.len().is_multiple_of(INPUT_BLOCK);
    if out != data
        || data.len() > window
        || stream.meta_blocks.len() > 1
        || (aligned && !same_length)
        || on_boundary
    {
        return None;
    }
    let rewritten = with_window(stock, lgwin)?;
    trim_candidates(&rewritten)
        .into_iter()
        .find(|c| krapfli::decode(c, limits).is_ok_and(|o| o == data))
        .map(<[u8]>::to_vec)
}

/// A key equal for two valid streams exactly when they differ at most in the
/// window header: the bits after the header with trailing zero bytes
/// removed. (A valid stream ends where its decoder stops, so two valid
/// streams whose bits agree up to trailing zeros are the same stream.)
#[must_use]
pub fn body(stream: &[u8]) -> Option<Vec<u8>> {
    let mut out = shifted(stream, None)?;
    while out.last() == Some(&0) {
        out.pop();
    }
    Some(out)
}

/// A hash of [`body`].
#[must_use]
pub fn body_hash(body: &[u8]) -> u64 {
    let mut hasher = DefaultHasher::new();
    body.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_round_trip_for_every_window() {
        for lgwin in 10..=24u8 {
            let h = Header::for_lgwin(lgwin).unwrap();
            let byte = [h.value, 0xff];
            assert_eq!(Header::read(&byte), Some(h), "lgwin {lgwin}");
        }
        assert_eq!(Header::for_lgwin(9), None);
        assert_eq!(Header::for_lgwin(25), None);
        // 0x11 starts the large-window header.
        assert_eq!(Header::read(&[0x11, 0]), None);
        assert_eq!(Header::read(&[]), None);
        assert_eq!(Header::read(&[0]).map(|h| (h.lgwin, h.bits)), Some((16, 1)));
    }

    #[test]
    fn rewriting_keeps_the_body() {
        let stream = [0b1011_0101u8, 0xa5, 0x3c, 0x01];
        let header = Header::read(&stream).unwrap();
        assert_eq!((header.lgwin, header.bits), (19, 4));
        for lgwin in [10u8, 16, 17, 22, 24] {
            let rewritten = with_window(&stream, lgwin).unwrap();
            assert_eq!(Header::read(&rewritten).unwrap().lgwin, lgwin);
            assert_eq!(body(&rewritten), body(&stream), "lgwin {lgwin}");
            let back = with_window(&rewritten, 19).unwrap();
            assert!(
                trim_candidates(&back).contains(&&stream[..]),
                "lgwin {lgwin}"
            );
        }
        assert_ne!(body(&stream), body(&[0b1011_0101u8, 0xa5, 0x3c, 0x02]));
        assert_eq!(body_hash(&[1, 2]), body_hash(&[1, 2]));
    }

    #[test]
    fn trimming_offers_the_shorter_stream_first() {
        assert_eq!(trim_candidates(&[5, 0]), [&[5u8][..], &[5, 0][..]]);
        assert_eq!(trim_candidates(&[5, 1]), [&[5u8, 1][..]]);
        assert_eq!(trim_candidates(&[0]), [&[0u8][..]]);
    }
}
