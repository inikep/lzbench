// SPDX-License-Identifier: MIT
//! Length codes, command symbols, and small helpers shared by the parser.

use krapfli::dictionary;
use krapfli::distance::DistanceCache;
use krapfli::tables::{COPY_LENGTH, CommandCode, INSERT_LENGTH, join_command};
use krapfli::transform::{self, Transformed};

/// Number of insert (and copy) length codes.
pub(super) const NUM_LEN_CODES: usize = 24;

/// `floor(log2(v))`, 0 for 0.
const fn log2_floor(v: u32) -> u32 {
    match v.checked_ilog2() {
        Some(b) => b,
        None => 0,
    }
}

/// Code of a value in a group of codes that use `b` extra bits two at a time:
/// `2 * (b - 1) + ((v >> (b - 1)) & 1) + first` with `b = floor(log2(v))`
/// (the closed form of the RFC 7932 tables, as in the reference encoder).
fn paired_code(v: u32, first: u32) -> usize {
    let nbits = log2_floor(v).saturating_sub(1);
    let code = (nbits << 1)
        .saturating_add(v.checked_shr(nbits).unwrap_or(0))
        .saturating_add(first);
    usize::try_from(code).unwrap_or(usize::MAX)
}

/// Insert length code of `len` (equal to the range of [`INSERT_LENGTH`]
/// containing it; the last code for larger values).
pub(super) fn insert_code(len: u32) -> usize {
    match len {
        0..6 => usize::try_from(len).unwrap_or(0),
        6..130 => paired_code(len.saturating_sub(2), 2),
        130..2114 => {
            usize::try_from(log2_floor(len.saturating_sub(66)).saturating_add(10)).unwrap_or(0)
        }
        2114..6210 => 21,
        6210..22594 => 22,
        _ => 23,
    }
}

/// Copy length code of `len` (`len >= 2`; equal to the range of
/// [`COPY_LENGTH`] containing it, the last code for larger values).
pub(super) fn copy_code(len: u32) -> usize {
    match len {
        0..10 => usize::try_from(len.saturating_sub(2)).unwrap_or(0),
        10..134 => paired_code(len.saturating_sub(6), 4),
        134..2118 => {
            usize::try_from(log2_floor(len.saturating_sub(70)).saturating_add(12)).unwrap_or(0)
        }
        _ => 23,
    }
}

/// Number of extra bits of insert code `code`.
pub(super) fn insert_extra(code: usize) -> u32 {
    INSERT_LENGTH.get(code).map_or(0, |r| r.extra_bits)
}

/// Number of extra bits of copy code `code`.
pub(super) fn copy_extra(code: usize) -> u32 {
    COPY_LENGTH.get(code).map_or(0, |r| r.extra_bits)
}

/// Command symbol for an insert code, copy code, and distance flag.
pub(super) fn command_symbol(ins: usize, copy: usize, implicit: bool) -> Option<usize> {
    let code = CommandCode {
        insert_code: u32::try_from(ins).ok()?,
        copy_code: u32::try_from(copy).ok()?,
        implicit_distance: implicit,
    };
    join_command(code).and_then(|s| usize::try_from(s).ok())
}

/// Distance context (0..=3) of a copy length.
pub(super) fn distance_context(copy_len: u32) -> usize {
    krapfli::tables::distance_context(copy_len)
}

/// Resolves a short distance code against a cache.
pub(super) fn resolve(cache: [u32; 4], code: u8) -> Option<u32> {
    DistanceCache(cache).resolve(code)
}

/// The cache after a command with distance `distance` that pushes.
pub(super) fn pushed(cache: [u32; 4], distance: u32) -> [u32; 4] {
    let [a, b, c, _] = cache;
    [distance, a, b, c]
}

/// A small deterministic hash of a distance cache.
pub(super) fn cache_hash(cache: [u32; 4]) -> u32 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in cache {
        h ^= u64::from(v);
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= h >> 29;
    }
    let folded = (h >> 32) ^ (h & 0xFFFF_FFFF);
    u32::try_from(folded & 0xFFFF_FFFF).unwrap_or(0)
}

/// Splits a dictionary word offset into (word index, transform id) for a word length.
fn split_offset(word_len: u32, offset: u32) -> Option<(u32, u32)> {
    let bits = dictionary::size_bits(word_len)?;
    let mask = 1u32.checked_shl(bits)?.checked_sub(1)?;
    Some((offset & mask, offset.checked_shr(bits)?))
}

/// The bytes produced by a static dictionary reference, if it is valid.
pub(super) fn dictionary_bytes(word_len: u32, offset: u32) -> Option<Transformed> {
    let (index, id) = split_offset(word_len, offset)?;
    if id >= transform::NUM_TRANSFORMS {
        return None;
    }
    let word = dictionary::word(word_len, index)?;
    transform::apply(word, id)
}

/// True when the dictionary reference `dm` produces exactly `data[abs..abs + dm.len]`.
pub(crate) fn reproduces(data: &[u8], abs: usize, dm: &super::DictMatch) -> bool {
    let Some(word) = dictionary_bytes(dm.copy_len, dm.word_offset) else {
        return false;
    };
    let end = abs.saturating_add(usize::try_from(dm.len).unwrap_or(usize::MAX));
    word.bytes().len() == usize::try_from(dm.len).unwrap_or(0)
        && data.get(abs..end) == Some(word.bytes())
}

/// Number of bytes produced by a static dictionary reference, if it is valid.
pub(super) fn dictionary_len(word_len: u32, offset: u32) -> Option<usize> {
    let (index, id) = split_offset(word_len, offset)?;
    dictionary::word(word_len, index)?;
    transform::transformed_len(usize::try_from(word_len).ok()?, id)
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn codes_match_tables() {
        for len in 0..30_000u32 {
            let ins = insert_code(len);
            assert!(INSERT_LENGTH[ins].contains(len), "{len}");
        }
        for len in 2..30_000u32 {
            let c = copy_code(len);
            assert!(COPY_LENGTH[c].contains(len), "{len}");
        }
        assert_eq!(copy_code(1 << 24), 23);
        assert_eq!(insert_code(1 << 24), 23);
        assert_eq!(command_symbol(0, 0, true), Some(0));
        assert_eq!(command_symbol(8, 0, true), None);
    }

    #[test]
    fn dictionary_helpers() {
        assert_eq!(dictionary_bytes(4, 0).unwrap().bytes(), b"time");
        assert_eq!(dictionary_len(4, 1024), Some(5));
        assert!(dictionary_bytes(4, 121 << 10).is_none());
        assert!(dictionary_len(3, 0).is_none());
        assert_ne!(cache_hash([1, 2, 3, 4]), cache_hash([2, 1, 3, 4]));
        assert_eq!(pushed([1, 2, 3, 4], 9), [9, 1, 2, 3]);
        assert_eq!(resolve([4, 11, 15, 16], 4), Some(3));
    }

    #[test]
    fn distance_contexts_by_copy_length() {
        assert_eq!(distance_context(2), 0);
        assert_eq!(distance_context(3), 1);
        assert_eq!(distance_context(4), 2);
        assert_eq!(distance_context(5), 3);
        assert_eq!(distance_context(300), 3);
    }

    /// The hash tells apart the labels of distinct distance caches at a
    /// position (equal hashes share a slot), so it shapes the parse: pinned.
    #[test]
    fn cache_hash_values() {
        assert_eq!(cache_hash([0, 0, 0, 0]), 0x6892_f07c);
        assert_eq!(cache_hash([4, 11, 15, 16]), 0x46a9_201c);
        assert_eq!(cache_hash([1, 2, 3, 4]), 0x02ec_9701);
        assert_eq!(
            cache_hash([0xffff_ffff, 0x8000_0000, 7, 0x1234_5678]),
            0x50ae_ab98
        );
    }
}
