// SPDX-License-Identifier: MIT
//! Kraft sums of prefix code lengths (RFC 7932 section 3.2).
//!
//! A Brotli prefix code assigns each symbol a code length of 0 (unused) or
//! 1 to 15 bits. The lengths describe a complete prefix code exactly when the
//! Kraft sum `sum(2^-len)` over the used symbols is 1. Scaled by `2^15` this
//! is an integer: [`kraft_sum`] returns `sum(2^(15 - len))`, and a complete
//! code has sum [`KRAFT_ONE`].

/// Largest Brotli code length.
pub const MAX_CODE_LENGTH: u8 = 15;

/// Largest Brotli alphabet (the insert-and-copy command alphabet).
pub const MAX_ALPHABET_SIZE: usize = 704;

/// Kraft sum of a complete prefix code, scaled by `2^15`.
pub const KRAFT_ONE: u32 = 1 << 15;

/// Error value of [`kraft_sum`]: a length exceeds 15 or the slice is longer
/// than [`MAX_ALPHABET_SIZE`]. No valid sum reaches it (the largest is
/// `704 * 2^14`).
pub const KRAFT_INVALID: u32 = u32::MAX;

/// Kraft sum of `lengths`, scaled by `2^15`: the sum of `2^(15 - len)` over
/// the non-zero lengths.
///
/// Returns [`KRAFT_INVALID`] if any length exceeds 15 or if there are more
/// than [`MAX_ALPHABET_SIZE`] lengths. Never panics and never overflows:
/// each term is at most `2^14`, so the running sum stays below `704 * 2^14`.
#[must_use]
pub fn kraft_sum(lengths: &[u8]) -> u32 {
    if lengths.len() > MAX_ALPHABET_SIZE {
        return KRAFT_INVALID;
    }
    let mut sum: u32 = 0;
    let mut i: usize = 0;
    while i < lengths.len() {
        let len = lengths[i];
        if len > MAX_CODE_LENGTH {
            return KRAFT_INVALID;
        }
        if len != 0 {
            sum += 1 << (MAX_CODE_LENGTH - len);
        }
        i += 1;
    }
    sum
}

/// The validity predicate used when parsing an untrusted complex prefix code:
/// `lengths` has exactly `alphabet_size` entries (at most
/// [`MAX_ALPHABET_SIZE`]), every length is at most 15, at least two lengths
/// are non-zero, and the Kraft sum is exactly [`KRAFT_ONE`].
///
/// This matches `krapfli::prefix::is_valid_code` for `PrefixCode::Lengths`.
#[must_use]
pub fn is_complete_code(lengths: &[u8], alphabet_size: usize) -> bool {
    if lengths.len() != alphabet_size || alphabet_size > MAX_ALPHABET_SIZE {
        return false;
    }
    let mut used: usize = 0;
    let mut i: usize = 0;
    while i < lengths.len() {
        if lengths[i] != 0 {
            used += 1;
        }
        i += 1;
    }
    used >= 2 && kraft_sum(lengths) == KRAFT_ONE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_examples() {
        assert_eq!(kraft_sum(&[]), 0);
        assert_eq!(kraft_sum(&[1, 1]), KRAFT_ONE);
        assert_eq!(kraft_sum(&[1, 2, 3, 3]), KRAFT_ONE);
        assert_eq!(kraft_sum(&[0, 15]), 1);
        assert_eq!(kraft_sum(&[16]), KRAFT_INVALID);
        assert_eq!(kraft_sum(&[1, 255]), KRAFT_INVALID);
        assert!(is_complete_code(&[1, 2, 2, 0], 4));
        assert!(!is_complete_code(&[1, 2, 2], 4));
        assert!(!is_complete_code(&[1, 0], 2));
        assert!(!is_complete_code(&[0, 0], 2));
    }

    #[test]
    fn length_limit() {
        let ones = [1u8; MAX_ALPHABET_SIZE + 1];
        assert_eq!(kraft_sum(&ones[..MAX_ALPHABET_SIZE]), 704 * (1 << 14));
        assert_eq!(kraft_sum(&ones), KRAFT_INVALID);
        assert!(!is_complete_code(&ones, MAX_ALPHABET_SIZE + 1));
    }
}
