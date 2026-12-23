// SPDX-License-Identifier: MIT
//! Prefix (canonical Huffman) codes: validation, decoding, construction, and encoding.

pub(crate) mod build;
pub(crate) mod cl_code;
pub(crate) mod decode;
mod memo;
pub(crate) mod optimize;
pub(crate) mod read;
pub(crate) mod rle;
pub(crate) mod smooth;
pub(crate) mod work;
pub(crate) mod write;

pub use build::optimal_code;
pub use optimize::search_code;
pub use smooth::smooth_for_rle;
pub use write::{PrefixCodeEncoding, choose_encoding, choose_encoding_with, encoded_code_cost};

/// How hard the serializer searches for cheap prefix codes and code headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CodeEffort {
    /// Optimal length-limited codes (plus an RLE-smoothed variant) with
    /// greedy run-length encodings of the code lengths. This is the fast
    /// path the optimizers use in their inner loops.
    #[default]
    Fast,
    /// As `Fast`, but code lengths, context maps, and their code length codes
    /// are encoded exactly: optimal repeat-code parses iterated with an exact
    /// code length code, and context map zero runs chosen by cost.
    Exact,
    /// As `Exact`, plus a search over code lengths that minimizes data bits
    /// plus header bits, and over tree numbering and block type symbols.
    Search,
}

use crate::ir::PrefixCode;

/// Largest code length of a symbol code.
pub const MAX_CODE_LEN: u8 = 15;
/// Largest code length of the code length code.
pub const MAX_CODE_LENGTH_CODE_LEN: u8 = 5;

/// Sum of `2^(15 - len)` over non-zero lengths (Kraft sum scaled by `2^15`),
/// or `None` if a length exceeds 15.
#[must_use]
pub fn kraft_sum(lengths: &[u8]) -> Option<u64> {
    let mut sum = 0u64;
    for &len in lengths {
        if len > MAX_CODE_LEN {
            return None;
        }
        if len != 0 {
            sum = sum.saturating_add(1u64 << (15u8.saturating_sub(len)));
        }
    }
    Some(sum)
}

/// True when `code` is a valid prefix code over an alphabet of `alphabet_size` symbols.
///
/// Code lengths are checked by [`krapfli_verified::kraft::is_complete_code`]
/// (Lean model proof), which also rejects alphabets larger than 704 symbols,
/// the largest Brotli alphabet.
#[must_use]
pub fn is_valid_code(code: &PrefixCode, alphabet_size: usize) -> bool {
    match code {
        PrefixCode::Single(s) => usize::from(*s) < alphabet_size,
        PrefixCode::Lengths(l) => krapfli_verified::kraft::is_complete_code(l, alphabet_size),
    }
}

/// Bits used to code `symbol`, or `None` if the code cannot represent it.
#[must_use]
pub fn symbol_cost(code: &PrefixCode, symbol: usize) -> Option<u8> {
    match code {
        PrefixCode::Single(s) => (usize::from(*s) == symbol).then_some(0),
        PrefixCode::Lengths(l) => l.get(symbol).copied().filter(|&x| x != 0),
    }
}

/// Reverses the low `len` bits of `code`.
#[must_use]
pub fn reverse_bits(code: u16, len: u8) -> u16 {
    if len == 0 || len > 16 {
        return 0;
    }
    code.reverse_bits()
        .wrapping_shr(u32::from(16u8.saturating_sub(len)))
}

/// Canonical codewords for `lengths`, bit-reversed for LSB-first output.
///
/// Lengths must be at most 15 and satisfy the Kraft inequality.
#[must_use]
pub fn canonical_codes(lengths: &[u8]) -> Vec<u16> {
    let mut count = [0u16; 16];
    for &len in lengths {
        if let Some(c) = count.get_mut(usize::from(len)) {
            *c = c.saturating_add(1);
        }
    }
    count[0] = 0;
    let mut next = [0u16; 16];
    let mut code = 0u16;
    for bits in 1..16usize {
        let prev = count.get(bits.saturating_sub(1)).copied().unwrap_or(0);
        code = code.wrapping_add(prev).wrapping_shl(1);
        if let Some(n) = next.get_mut(bits) {
            *n = code;
        }
    }
    lengths
        .iter()
        .map(|&len| {
            if len == 0 {
                return 0;
            }
            let Some(slot) = next.get_mut(usize::from(len)) else {
                return 0;
            };
            let c = *slot;
            *slot = slot.wrapping_add(1);
            reverse_bits(c, len)
        })
        .collect()
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;

    #[test]
    fn kraft_and_validity() {
        assert_eq!(kraft_sum(&[1, 1]), Some(1 << 15));
        assert_eq!(kraft_sum(&[16]), None);
        assert!(is_valid_code(&PrefixCode::Lengths(vec![1, 2, 2, 0]), 4));
        assert!(!is_valid_code(&PrefixCode::Lengths(vec![1, 2, 2]), 4));
        assert!(!is_valid_code(&PrefixCode::Lengths(vec![1, 2, 0, 0]), 4));
        assert!(!is_valid_code(&PrefixCode::Lengths(vec![0, 0, 0, 0]), 4));
        assert!(is_valid_code(&PrefixCode::Single(3), 4));
        assert!(!is_valid_code(&PrefixCode::Single(4), 4));
    }

    #[test]
    fn costs() {
        let c = PrefixCode::Lengths(vec![1, 0, 1]);
        assert_eq!(symbol_cost(&c, 0), Some(1));
        assert_eq!(symbol_cost(&c, 1), None);
        assert_eq!(symbol_cost(&c, 9), None);
        assert_eq!(symbol_cost(&PrefixCode::Single(2), 2), Some(0));
        assert_eq!(symbol_cost(&PrefixCode::Single(2), 1), None);
    }

    #[test]
    fn canonical_rfc_example() {
        // RFC 7932 section 3.2: lengths (3,3,3,3,3,2,4,4) -> 010,011,100,101,110,00,1110,1111.
        let codes = canonical_codes(&[3, 3, 3, 3, 3, 2, 4, 4]);
        let expect = [0b010, 0b011, 0b100, 0b101, 0b110, 0b00, 0b1110, 0b1111];
        let lens = [3, 3, 3, 3, 3, 2, 4, 4];
        for i in 0..8 {
            assert_eq!(codes[i], reverse_bits(expect[i], lens[i]));
        }
        assert_eq!(reverse_bits(0b1, 0), 0);
        assert_eq!(reverse_bits(0b1, 17), 0);
        assert_eq!(reverse_bits(0b1, 16), 0x8000);
        assert_eq!(reverse_bits(0xABCD, 16), 0xB3D5);
        assert_eq!(reverse_bits(0b001, 3), 0b100);
        assert_eq!(canonical_codes(&[0, 16]), vec![0, 0]);
    }
}
