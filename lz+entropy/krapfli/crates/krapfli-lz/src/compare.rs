// SPDX-License-Identifier: MIT
//! Byte-string comparison primitives.
//!
//! Every function here is total: it never panics and never reads outside `data`.
//! When a caller violates a stated precondition, the result is still a value that
//! was actually verified against the bytes (or a documented neutral value), so a
//! violated precondition can make a result smaller but never makes it a lie.

/// Reads 8 bytes at `off` as a little-endian `u64`.
///
/// Returns `None` when fewer than 8 bytes remain at `off`.
fn word_at(data: &[u8], off: usize) -> Option<u64> {
    data.get(off..)?
        .first_chunk::<8>()
        .map(|chunk| u64::from_le_bytes(*chunk))
}

/// Index of the lowest differing byte in a nonzero XOR of two little-endian words.
///
/// Invariant: for `diff != 0` the result is in `0..8`. Returns `None` for `diff == 0`.
fn first_diff_byte(diff: u64) -> Option<usize> {
    if diff == 0 {
        return None;
    }
    let byte = u8::try_from(diff.trailing_zeros() / 8).ok()?;
    Some(usize::from(byte))
}

/// Length of the common prefix of `data[a..]` and `data[b..]`, never exceeding `cap`.
///
/// The first `start` bytes are assumed equal and are not re-checked (the caller
/// proves them equal, for example from a lower bound computed earlier).
///
/// Preconditions (caller's obligations): `data[a..a + start] == data[b..b + start]`,
/// `a + cap <= data.len()` and `b + cap <= data.len()`.
///
/// Postcondition: returns `r` with `min(start, cap) <= r <= cap`, and every byte at
/// offsets `min(start, cap)..r` was compared and found equal. If `r < cap` and the
/// preconditions hold, `data[a + r] != data[b + r]`. Overlap (`a < b < a + cap`) is
/// allowed and gives LZ77 copy semantics.
pub(crate) fn common_prefix_from(
    data: &[u8],
    a: usize,
    b: usize,
    start: usize,
    cap: usize,
) -> usize {
    let mut len = start.min(cap);
    while cap.saturating_sub(len) >= 8 {
        let (Some(word_a), Some(word_b)) = (
            word_at(data, a.saturating_add(len)),
            word_at(data, b.saturating_add(len)),
        ) else {
            break;
        };
        match first_diff_byte(word_a ^ word_b) {
            Some(skip) => return len.saturating_add(skip),
            None => len = len.saturating_add(8),
        }
    }
    while len < cap {
        let byte_a = data.get(a.saturating_add(len));
        let byte_b = data.get(b.saturating_add(len));
        match (byte_a, byte_b) {
            (Some(u), Some(v)) if u == v => len = len.saturating_add(1),
            _ => break,
        }
    }
    len
}

/// Length of the longest match at `pos` with backward distance `dist`, capped at
/// `max_len` and at the end of `data`.
///
/// Returns the largest `len <= min(max_len, data.len() - pos)` such that
/// `data[pos..pos + len] == data[pos - dist..pos - dist + len]` (overlap allowed,
/// which is exactly LZ77 copy semantics). Returns 0 when `dist == 0`,
/// `dist > pos`, or `pos >= data.len()`. Never panics.
///
/// Compares 8 bytes at a time. Intended for distance-cache candidates in the parser.
#[must_use]
pub fn longest_match_at_distance(data: &[u8], pos: usize, dist: usize, max_len: usize) -> usize {
    if dist == 0 {
        return 0;
    }
    let Some(src) = pos.checked_sub(dist) else {
        return 0;
    };
    let Some(avail) = data.len().checked_sub(pos) else {
        return 0;
    };
    common_prefix_from(data, src, pos, 0, max_len.min(avail))
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::excessive_nesting)]
mod tests {
    use super::*;

    fn naive(data: &[u8], pos: usize, dist: usize, max_len: usize) -> usize {
        if dist == 0 || dist > pos || pos >= data.len() {
            return 0;
        }
        let mut l = 0;
        while l < max_len && pos + l < data.len() && data[pos + l] == data[pos - dist + l] {
            l += 1;
        }
        l
    }

    #[test]
    fn matches_naive_on_small_cases() {
        let data: Vec<u8> = (0..300u32)
            .map(|i| u8::try_from((i * 7 % 5) % 3).unwrap())
            .collect();
        for pos in 0..data.len() + 2 {
            for dist in 0..pos + 2 {
                for &max_len in &[0, 1, 2, 7, 8, 9, 17, 1000] {
                    assert_eq!(
                        longest_match_at_distance(&data, pos, dist, max_len),
                        naive(&data, pos, dist, max_len),
                        "pos {pos} dist {dist} max {max_len}"
                    );
                }
            }
        }
    }

    #[test]
    fn overlap_and_end_of_data() {
        let data = [5u8; 100];
        assert_eq!(longest_match_at_distance(&data, 1, 1, usize::MAX), 99);
        assert_eq!(longest_match_at_distance(&data, 99, 3, usize::MAX), 1);
        assert_eq!(longest_match_at_distance(&data, 100, 3, usize::MAX), 0);
        assert_eq!(longest_match_at_distance(&data, 50, 51, usize::MAX), 0);
    }

    #[test]
    fn start_is_trusted_and_clamped() {
        let data = b"abcdXbcdY";
        assert_eq!(common_prefix_from(data, 0, 4, 0, 4), 0);
        assert_eq!(common_prefix_from(data, 0, 4, 1, 4), 4);
        assert_eq!(common_prefix_from(data, 0, 4, 9, 3), 3);
        assert_eq!(first_diff_byte(0), None);
        assert_eq!(first_diff_byte(1 << 63), Some(7));
    }

    #[test]
    fn word_reads_are_little_endian_and_bounded() {
        let data = [1u8, 2, 3, 4, 5, 6, 7, 8, 9];
        assert_eq!(word_at(&data, 0), Some(0x0807_0605_0403_0201));
        assert_eq!(word_at(&data, 1), Some(0x0908_0706_0504_0302));
        assert_eq!(word_at(&data, 2), None);
        assert_eq!(word_at(&data, 9), None);
        assert_eq!(word_at(&data, usize::MAX), None);
        assert_eq!(first_diff_byte(0x100), Some(1));
        assert_eq!(first_diff_byte(0x0100_0000_0000_0000), Some(7));
        assert_eq!(first_diff_byte(0xFF), Some(0));
    }
}
