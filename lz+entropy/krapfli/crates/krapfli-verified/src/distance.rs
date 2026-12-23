// SPDX-License-Identifier: MIT
//! The distance cache and the 16 short distance codes (RFC 7932 section 4).
//!
//! The cache holds the last four distances, index 0 being the most recent.
//! Distance codes 0 to 15 refer to it:
//!
//! | code | distance |
//! | :--- | :--- |
//! | 0, 1, 2, 3 | last, second-to-last, third-to-last, fourth-to-last |
//! | 4 to 9 | last distance -1, +1, -2, +2, -3, +3 |
//! | 10 to 15 | second-to-last distance -1, +1, -2, +2, -3, +3 |
//!
//! A resolved distance that is not positive makes the stream invalid.

/// Initial cache contents at the start of a stream: `[4, 11, 15, 16]`.
pub const INITIAL_CACHE: [u32; 4] = [4, 11, 15, 16];

/// Number of short distance codes.
pub const NUM_SHORT_CODES: u32 = 16;

/// Resolves short distance code `code` against `cache`.
///
/// Returns the distance as an `i64`. A result of zero or less is an error:
/// either `code > 15` (the result is `0`) or the RFC formula produced a
/// non-positive distance (the stream is invalid). The `i64` result cannot
/// overflow because cache entries are `u32` and the offsets are at most 3.
///
/// The cache is destructured (constant indexes only) and each code has its
/// own arm, which mirrors the RFC table and keeps the MIR free of dynamic
/// indexing for Anneal.
#[must_use]
pub fn resolve_short_code(cache: [u32; 4], code: u32) -> i64 {
    let [last, second, third, fourth] = cache;
    let last = last as i64;
    let second = second as i64;
    match code {
        0 => last,
        1 => second,
        2 => third as i64,
        3 => fourth as i64,
        4 => last - 1,
        5 => last + 1,
        6 => last - 2,
        7 => last + 2,
        8 => last - 3,
        9 => last + 3,
        10 => second - 1,
        11 => second + 1,
        12 => second - 2,
        13 => second + 2,
        14 => second - 3,
        15 => second + 3,
        _ => 0,
    }
}

/// The cache after a command with distance code `code` that used `distance`.
///
/// Per RFC 7932 section 4, the distance is pushed to the front (dropping the
/// oldest entry) unless the distance code is 0 (the last distance was reused)
/// or the distance refers to the static dictionary.
#[must_use]
pub fn update_cache(
    cache: [u32; 4],
    code: u32,
    distance: u32,
    is_dictionary_ref: bool,
) -> [u32; 4] {
    if code == 0 || is_dictionary_ref {
        return cache;
    }
    let [first, second, third, _] = cache;
    [distance, first, second, third]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_cache_codes() {
        let expect = [4, 11, 15, 16, 3, 5, 2, 6, 1, 7, 10, 12, 9, 13, 8, 14];
        let mut code = 0u32;
        while code < 16 {
            assert_eq!(
                resolve_short_code(INITIAL_CACHE, code),
                expect[code as usize]
            );
            code += 1;
        }
        assert_eq!(resolve_short_code(INITIAL_CACHE, 16), 0);
        assert_eq!(resolve_short_code(INITIAL_CACHE, u32::MAX), 0);
    }

    #[test]
    fn extremes() {
        let c = [0, u32::MAX, 1, 2];
        assert_eq!(resolve_short_code(c, 0), 0);
        assert_eq!(resolve_short_code(c, 4), -1);
        assert_eq!(resolve_short_code(c, 9), 3);
        assert_eq!(resolve_short_code(c, 15), i64::from(u32::MAX) + 3);
        assert_eq!(update_cache(c, 0, 9, false), c);
        assert_eq!(update_cache(c, 5, 9, true), c);
        assert_eq!(update_cache(c, 5, 9, false), [9, 0, u32::MAX, 1]);
    }
}
