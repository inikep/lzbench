// SPDX-License-Identifier: MIT
//! The RFC 7932 static dictionary (Appendix A).
//!
//! `data/dictionary.bin` is `c/common/dictionary.bin` from Google Brotli
//! v1.2.1 (MIT license), byte for byte.

/// Raw dictionary bytes (122,784 bytes).
pub static DICTIONARY: &[u8; 122_784] = include_bytes!("../data/dictionary.bin");

/// Shortest dictionary word length.
pub const MIN_WORD_LEN: u32 = 4;
/// Longest dictionary word length.
pub const MAX_WORD_LEN: u32 = 24;

/// `NDBITS`: log2 of the number of words of each length 0..=24.
pub const SIZE_BITS_BY_LENGTH: [u32; 25] = [
    0, 0, 0, 0, 10, 10, 11, 11, 10, 10, 10, 10, 10, 9, 9, 8, 7, 7, 8, 7, 7, 6, 6, 5, 5,
];

/// Byte offset of the first word of each length 0..=24 (`DOFFSET`).
pub const OFFSETS_BY_LENGTH: [u32; 25] = [
    0, 0, 0, 0, 0, 4096, 9216, 21504, 35840, 44032, 53248, 63488, 74752, 87040, 93696, 100_864,
    104_704, 106_752, 108_928, 113_536, 115_968, 118_528, 119_872, 121_280, 122_016,
];

/// Number of bits selecting a word of length `len`, or `None` if no words have that length.
#[must_use]
pub fn size_bits(len: u32) -> Option<u32> {
    if !(MIN_WORD_LEN..=MAX_WORD_LEN).contains(&len) {
        return None;
    }
    let idx = usize::try_from(len).ok()?;
    SIZE_BITS_BY_LENGTH.get(idx).copied()
}

/// The dictionary word of length `len` with index `index`.
#[must_use]
pub fn word(len: u32, index: u32) -> Option<&'static [u8]> {
    let bits = size_bits(len)?;
    if index >= 1u32.checked_shl(bits)? {
        return None;
    }
    let base = OFFSETS_BY_LENGTH.get(usize::try_from(len).ok()?).copied()?;
    let start = base.checked_add(index.checked_mul(len)?)?;
    let start = usize::try_from(start).ok()?;
    let end = start.checked_add(usize::try_from(len).ok()?)?;
    DICTIONARY.get(start..end)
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
    fn offsets_cover_dictionary() {
        for len in 4..24 {
            let next = OFFSETS_BY_LENGTH[len] + (len as u32) * (1 << SIZE_BITS_BY_LENGTH[len]);
            assert_eq!(OFFSETS_BY_LENGTH[len + 1], next);
        }
        let last = OFFSETS_BY_LENGTH[24] + 24 * (1 << SIZE_BITS_BY_LENGTH[24]);
        assert_eq!(last as usize, DICTIONARY.len());
        assert_eq!(OFFSETS_BY_LENGTH[4], 0);
        assert_eq!(OFFSETS_BY_LENGTH[5], 4096);
    }

    #[test]
    fn words() {
        assert_eq!(word(4, 0), Some(&b"time"[..]));
        assert!(word(4, 1023).is_some());
        assert_eq!(word(4, 1024), None);
        assert_eq!(word(3, 0), None);
        assert_eq!(word(25, 0), None);
        assert_eq!(word(24, 31).map(<[u8]>::len), Some(24));
        assert_eq!(size_bits(24), Some(5));
    }
}
