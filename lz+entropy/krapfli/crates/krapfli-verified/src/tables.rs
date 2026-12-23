// SPDX-License-Identifier: MIT
//! Insert-length, copy-length, and block-count code tables (RFC 7932
//! sections 5 and 6).
//!
//! Each table splits a value range into consecutive code ranges
//! `base[code] .. base[code] + 2^extra_bits[code]`. Encoding a value gives
//! `(code, extra_bits, extra)` with `value = base[code] + extra` and
//! `extra < 2^extra_bits`; decoding inverts it.

/// Error code returned by the `*_encode` functions for out-of-range values.
pub const CODE_INVALID: u32 = u32::MAX;
/// Error value returned by the `*_decode` functions for invalid input.
pub const VALUE_INVALID: u32 = u32::MAX;

/// Number of insert length codes and of copy length codes.
pub const NUM_LENGTH_CODES: usize = 24;
/// Number of block count codes.
pub const NUM_BLOCK_COUNT_CODES: usize = 26;

#[rustfmt::skip]
/// Insert length code bases.
pub const INSERT_BASE: [u32; 24] = [
    0, 1, 2, 3, 4, 5, 6, 8, 10, 14, 18, 26, 34, 50, 66, 98,
    130, 194, 322, 578, 1090, 2114, 6210, 22594,
];
#[rustfmt::skip]
/// Insert length code extra bits.
pub const INSERT_EXTRA: [u32; 24] = [
    0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5,
    6, 7, 8, 9, 10, 12, 14, 24,
];
/// Largest insert length a code can express: `22594 + 2^24 - 1`.
pub const INSERT_MAX: u32 = 22594 + (1 << 24) - 1;

#[rustfmt::skip]
/// Copy length code bases.
pub const COPY_BASE: [u32; 24] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 18, 22, 30, 38, 54,
    70, 102, 134, 198, 326, 582, 1094, 2118,
];
#[rustfmt::skip]
/// Copy length code extra bits.
pub const COPY_EXTRA: [u32; 24] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4,
    5, 5, 6, 7, 8, 9, 10, 24,
];
/// Largest copy length a code can express: `2118 + 2^24 - 1`.
pub const COPY_MAX: u32 = 2118 + (1 << 24) - 1;

#[rustfmt::skip]
/// Block count code bases.
pub const BLOCK_BASE: [u32; 26] = [
    1, 5, 9, 13, 17, 25, 33, 41, 49, 65, 81, 97, 113, 145, 177, 209,
    241, 305, 369, 497, 753, 1265, 2289, 4337, 8433, 16625,
];
#[rustfmt::skip]
/// Block count code extra bits.
pub const BLOCK_EXTRA: [u32; 26] = [
    2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5,
    6, 6, 7, 8, 9, 10, 11, 12, 13, 24,
];
/// Largest block count a code can express: `16625 + 2^24 - 1`.
pub const BLOCK_MAX: u32 = 16625 + (1 << 24) - 1;

/// Encodes an insert length as `(code, extra_bits, extra)`.
///
/// Returns `(CODE_INVALID, 0, 0)` if `value > INSERT_MAX`.
#[must_use]
pub fn insert_length_encode(value: u32) -> (u32, u32, u32) {
    if value > INSERT_MAX {
        return (CODE_INVALID, 0, 0);
    }
    let mut code: usize = NUM_LENGTH_CODES - 1;
    while code > 0 && INSERT_BASE[code] > value {
        code -= 1;
    }
    (code as u32, INSERT_EXTRA[code], value - INSERT_BASE[code])
}

/// Decodes an insert length code and its extra bits value.
///
/// Returns [`VALUE_INVALID`] if `code > 23` or `extra >= 2^extra_bits`.
#[must_use]
pub fn insert_length_decode(code: u32, extra: u32) -> u32 {
    if code >= NUM_LENGTH_CODES as u32 {
        return VALUE_INVALID;
    }
    let c = code as usize;
    if extra >> INSERT_EXTRA[c] != 0 {
        return VALUE_INVALID;
    }
    INSERT_BASE[c] + extra
}

/// Encodes a copy length as `(code, extra_bits, extra)`.
///
/// Returns `(CODE_INVALID, 0, 0)` if `value < 2` or `value > COPY_MAX`.
#[must_use]
pub fn copy_length_encode(value: u32) -> (u32, u32, u32) {
    if value < COPY_BASE[0] || value > COPY_MAX {
        return (CODE_INVALID, 0, 0);
    }
    let mut code: usize = NUM_LENGTH_CODES - 1;
    while code > 0 && COPY_BASE[code] > value {
        code -= 1;
    }
    (code as u32, COPY_EXTRA[code], value - COPY_BASE[code])
}

/// Decodes a copy length code and its extra bits value.
///
/// Returns [`VALUE_INVALID`] if `code > 23` or `extra >= 2^extra_bits`.
#[must_use]
pub fn copy_length_decode(code: u32, extra: u32) -> u32 {
    if code >= NUM_LENGTH_CODES as u32 {
        return VALUE_INVALID;
    }
    let c = code as usize;
    if extra >> COPY_EXTRA[c] != 0 {
        return VALUE_INVALID;
    }
    COPY_BASE[c] + extra
}

/// Encodes a block count as `(code, extra_bits, extra)`.
///
/// Returns `(CODE_INVALID, 0, 0)` if `value < 1` or `value > BLOCK_MAX`.
#[must_use]
pub fn block_count_encode(value: u32) -> (u32, u32, u32) {
    if value < BLOCK_BASE[0] || value > BLOCK_MAX {
        return (CODE_INVALID, 0, 0);
    }
    let mut code: usize = NUM_BLOCK_COUNT_CODES - 1;
    while code > 0 && BLOCK_BASE[code] > value {
        code -= 1;
    }
    (code as u32, BLOCK_EXTRA[code], value - BLOCK_BASE[code])
}

/// Decodes a block count code and its extra bits value.
///
/// Returns [`VALUE_INVALID`] if `code > 25` or `extra >= 2^extra_bits`.
#[must_use]
pub fn block_count_decode(code: u32, extra: u32) -> u32 {
    if code >= NUM_BLOCK_COUNT_CODES as u32 {
        return VALUE_INVALID;
    }
    let c = code as usize;
    if extra >> BLOCK_EXTRA[c] != 0 {
        return VALUE_INVALID;
    }
    BLOCK_BASE[c] + extra
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edges() {
        assert_eq!(insert_length_encode(0), (0, 0, 0));
        assert_eq!(insert_length_encode(7), (6, 1, 1));
        assert_eq!(insert_length_encode(INSERT_MAX), (23, 24, (1 << 24) - 1));
        assert_eq!(insert_length_encode(INSERT_MAX + 1), (CODE_INVALID, 0, 0));
        assert_eq!(copy_length_encode(1), (CODE_INVALID, 0, 0));
        assert_eq!(copy_length_encode(2), (0, 0, 0));
        assert_eq!(block_count_encode(0), (CODE_INVALID, 0, 0));
        assert_eq!(block_count_encode(16624), (24, 13, 8191));
        assert_eq!(insert_length_decode(6, 2), VALUE_INVALID);
        assert_eq!(insert_length_decode(24, 0), VALUE_INVALID);
        assert_eq!(copy_length_decode(23, (1 << 24) - 1), COPY_MAX);
        assert_eq!(block_count_decode(25, 1 << 24), VALUE_INVALID);
    }
}
