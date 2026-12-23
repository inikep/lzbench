// SPDX-License-Identifier: MIT
//! Fixed format tables from RFC 7932 sections 3.5, 5, 6, and 9.2.

/// A prefix code range: values `base..base + 2^extra_bits`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodeRange {
    /// Smallest value of the range.
    pub base: u32,
    /// Number of extra bits that select a value inside the range.
    pub extra_bits: u32,
}

impl CodeRange {
    /// Largest value in the range.
    #[must_use]
    pub const fn max(self) -> u32 {
        // extra_bits <= 24 and base < 2^15 for every table entry.
        self.base
            .saturating_add(1u32.wrapping_shl(self.extra_bits))
            .saturating_sub(1)
    }

    /// True when `value` lies inside the range.
    #[must_use]
    pub const fn contains(self, value: u32) -> bool {
        value >= self.base && value <= self.max()
    }
}

const fn r(base: u32, extra_bits: u32) -> CodeRange {
    CodeRange { base, extra_bits }
}

#[rustfmt::skip]
/// Insert length codes 0..=23 (RFC 7932 section 5).
pub const INSERT_LENGTH: [CodeRange; 24] = [
    r(0, 0), r(1, 0), r(2, 0), r(3, 0), r(4, 0), r(5, 0), r(6, 1), r(8, 1),
    r(10, 2), r(14, 2), r(18, 3), r(26, 3), r(34, 4), r(50, 4), r(66, 5), r(98, 5),
    r(130, 6), r(194, 7), r(322, 8), r(578, 9), r(1090, 10), r(2114, 12), r(6210, 14),
    r(22594, 24),
];

#[rustfmt::skip]
/// Copy length codes 0..=23 (RFC 7932 section 5).
pub const COPY_LENGTH: [CodeRange; 24] = [
    r(2, 0), r(3, 0), r(4, 0), r(5, 0), r(6, 0), r(7, 0), r(8, 0), r(9, 0),
    r(10, 1), r(12, 1), r(14, 2), r(18, 2), r(22, 3), r(30, 3), r(38, 4), r(54, 4),
    r(70, 5), r(102, 5), r(134, 6), r(198, 7), r(326, 8), r(582, 9), r(1094, 10),
    r(2118, 24),
];

#[rustfmt::skip]
/// Block count codes 0..=25 (RFC 7932 section 6).
pub const BLOCK_LENGTH: [CodeRange; 26] = [
    r(1, 2), r(5, 2), r(9, 2), r(13, 2), r(17, 3), r(25, 3), r(33, 3), r(41, 3),
    r(49, 4), r(65, 4), r(81, 4), r(97, 4), r(113, 5), r(145, 5), r(177, 5), r(209, 5),
    r(241, 6), r(305, 6), r(369, 7), r(497, 8), r(753, 9), r(1265, 10), r(2289, 11),
    r(4337, 12), r(8433, 13), r(16625, 24),
];

/// Number of insert-and-copy command symbols.
pub const NUM_COMMAND_SYMBOLS: usize = 704;
/// Number of literal symbols.
pub const NUM_LITERAL_SYMBOLS: usize = 256;
/// Number of block count symbols.
pub const NUM_BLOCK_LENGTH_SYMBOLS: usize = 26;
/// Number of code length code symbols.
pub const NUM_CODE_LENGTH_SYMBOLS: usize = 18;
/// Largest meta-block length.
pub const MAX_META_BLOCK_LEN: u32 = 1 << 24;

/// Order in which code length code lengths are stored (RFC 7932 section 3.5).
pub const CODE_LENGTH_ORDER: [usize; NUM_CODE_LENGTH_SYMBOLS] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Finds the code whose range contains `value` in a table of ranges.
#[must_use]
pub fn find_code(table: &[CodeRange], value: u32) -> Option<usize> {
    table.iter().position(|c| c.contains(value))
}

#[rustfmt::skip]
/// Cell layout of the command alphabet: (insert code base, copy code base).
/// Cells 0 and 1 use the implicit last distance.
const COMMAND_CELLS: [(u32, u32); 11] = [
    (0, 0), (0, 8), (0, 0), (0, 8), (8, 0), (8, 8), (0, 16), (16, 0), (8, 16), (16, 8), (16, 16),
];

/// A decoded insert-and-copy command symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandCode {
    /// Insert length code 0..=23.
    pub insert_code: u32,
    /// Copy length code 0..=23.
    pub copy_code: u32,
    /// True when the distance is implicitly the last distance (symbol < 128).
    pub implicit_distance: bool,
}

/// Splits a command symbol into its insert code, copy code, and distance flag.
#[must_use]
pub fn split_command(symbol: u32) -> Option<CommandCode> {
    let cell = usize::try_from(symbol / 64).ok()?;
    let &(ins_base, copy_base) = COMMAND_CELLS.get(cell)?;
    let within = symbol % 64;
    Some(CommandCode {
        insert_code: ins_base.saturating_add(within / 8),
        copy_code: copy_base.saturating_add(within % 8),
        implicit_distance: cell < 2,
    })
}

/// Builds the command symbol for an insert code, copy code, and distance flag.
///
/// Returns `None` if the combination does not exist (implicit distance needs
/// insert code < 8 and copy code < 16).
#[must_use]
pub fn join_command(code: CommandCode) -> Option<u32> {
    if code.insert_code >= 24 || code.copy_code >= 24 {
        return None;
    }
    let ins_hi = code.insert_code / 8;
    let copy_hi = code.copy_code / 8;
    let cell: u32 = if code.implicit_distance {
        if ins_hi != 0 || copy_hi > 1 {
            return None;
        }
        copy_hi
    } else {
        match (ins_hi, copy_hi) {
            (0, 0) => 2,
            (0, 1) => 3,
            (1, 0) => 4,
            (1, 1) => 5,
            (0, _) => 6,
            (_, 0) => 7,
            (1, _) => 8,
            (_, 1) => 9,
            _ => 10,
        }
    };
    Some(
        cell.saturating_mul(64)
            .saturating_add((code.insert_code % 8).saturating_mul(8))
            .saturating_add(code.copy_code % 8),
    )
}

/// Distance context (0..=3) for a copy length (RFC 7932 section 7.2).
#[must_use]
pub const fn distance_context(copy_len: u32) -> usize {
    match copy_len {
        0..=2 => 0,
        3 => 1,
        4 => 2,
        _ => 3,
    }
}

/// Bit width of symbols in a simple prefix code for an alphabet of `size` symbols.
#[must_use]
pub const fn alphabet_bits(size: u32) -> u32 {
    let max = size.saturating_sub(1);
    u32::BITS.saturating_sub(max.leading_zeros())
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
    fn ranges_are_contiguous() {
        for table in [&INSERT_LENGTH[..], &COPY_LENGTH[..], &BLOCK_LENGTH[..]] {
            for pair in table.windows(2) {
                assert_eq!(pair[0].max() + 1, pair[1].base);
            }
        }
        assert_eq!(INSERT_LENGTH[23].max(), 22594 + (1 << 24) - 1);
        assert_eq!(BLOCK_LENGTH[25].max(), 16625 + (1 << 24) - 1);
        assert_eq!(find_code(&COPY_LENGTH, 2), Some(0));
        assert_eq!(find_code(&COPY_LENGTH, 1), None);
        assert_eq!(find_code(&BLOCK_LENGTH, 16624), Some(24));
        assert!(!COPY_LENGTH[0].contains(3));
    }

    #[test]
    fn command_symbols_round_trip() {
        for sym in 0..704u32 {
            let code = split_command(sym).unwrap();
            assert_eq!(join_command(code), Some(sym), "symbol {sym}");
            assert_eq!(code.implicit_distance, sym < 128);
        }
        assert_eq!(split_command(704), None);
        let bad = CommandCode {
            insert_code: 8,
            copy_code: 0,
            implicit_distance: true,
        };
        assert_eq!(join_command(bad), None);
        let bad2 = CommandCode {
            insert_code: 0,
            copy_code: 16,
            implicit_distance: true,
        };
        assert_eq!(join_command(bad2), None);
        let bad3 = CommandCode {
            insert_code: 24,
            copy_code: 0,
            implicit_distance: false,
        };
        assert_eq!(join_command(bad3), None);
    }

    #[test]
    fn rfc_examples() {
        // Symbol 130 = insert code 0, copy code 2 (cell 2), explicit distance.
        let c = split_command(130).unwrap();
        assert_eq!(
            (c.insert_code, c.copy_code, c.implicit_distance),
            (0, 2, false)
        );
        // Symbol 703 is the last cell with insert 23 and copy 23.
        let c = split_command(703).unwrap();
        assert_eq!((c.insert_code, c.copy_code), (23, 23));
    }

    #[test]
    fn contexts_and_bits() {
        assert_eq!(distance_context(2), 0);
        assert_eq!(distance_context(3), 1);
        assert_eq!(distance_context(4), 2);
        assert_eq!(distance_context(5), 3);
        assert_eq!(distance_context(1000), 3);
        assert_eq!(alphabet_bits(256), 8);
        assert_eq!(alphabet_bits(704), 10);
        assert_eq!(alphabet_bits(26), 5);
        assert_eq!(alphabet_bits(4), 2);
        assert_eq!(alphabet_bits(2), 1);
        assert_eq!(alphabet_bits(64), 6);
        assert_eq!(alphabet_bits(1), 0);
    }
}
