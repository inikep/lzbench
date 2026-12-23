// SPDX-License-Identifier: MIT
//! Literal context modes and context id computation (RFC 7932 section 7.1).
//!
//! The context id is computed by `krapfli_verified::context`. The lookup
//! tables below are ported from `c/common/context.c` of Google Brotli (MIT
//! license; see `THIRD_PARTY_NOTICES.md`) and are compiled only for tests,
//! as an independent oracle for the verified tables.

/// Literal context mode of a literal block type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContextMode {
    /// Low six bits of the last byte.
    Lsb6,
    /// High six bits of the last byte.
    Msb6,
    /// UTF-8 aware classification of the last two bytes.
    Utf8,
    /// Signed-integer classification of the last two bytes.
    Signed,
}

impl ContextMode {
    /// Decodes the two-bit stream value.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 3 {
            0 => Self::Lsb6,
            1 => Self::Msb6,
            2 => Self::Utf8,
            _ => Self::Signed,
        }
    }

    /// The two-bit stream value.
    #[must_use]
    pub const fn to_bits(self) -> u32 {
        match self {
            Self::Lsb6 => 0,
            Self::Msb6 => 1,
            Self::Utf8 => 2,
            Self::Signed => 3,
        }
    }
}

/// Context id (0..=63) of a literal given the previous two output bytes.
///
/// Computed by [`krapfli_verified::context::literal_context_id`] (Lean model
/// proof, see `docs/development/VERIFICATION.md`).
#[must_use]
pub fn literal_context(mode: ContextMode, p1: u8, p2: u8) -> u8 {
    krapfli_verified::context::literal_context_id(mode.to_bits(), p1, p2)
}

#[rustfmt::skip]
/// UTF8 context contribution of the last byte (p1).
#[cfg(test)]
const UTF8_LAST: [u8; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 0, 0, 4, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    8, 12, 16, 12, 12, 20, 12, 16, 24, 28, 12, 12, 32, 12, 36, 12,
    44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 32, 32, 24, 40, 28, 12,
    12, 48, 52, 52, 52, 48, 52, 52, 52, 48, 52, 52, 52, 52, 52, 48,
    52, 52, 52, 52, 52, 48, 52, 52, 52, 52, 52, 24, 12, 28, 12, 12,
    12, 56, 60, 60, 60, 56, 60, 60, 60, 56, 60, 60, 60, 60, 60, 56,
    60, 60, 60, 60, 60, 56, 60, 60, 60, 60, 60, 24, 12, 28, 12, 0,
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
    2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
    2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
    2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
];

#[rustfmt::skip]
/// UTF8 context contribution of the second-to-last byte (p2).
#[cfg(test)]
const UTF8_SECOND_LAST: [u8; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1,
    1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
];

#[rustfmt::skip]
/// Signed context class of a byte (0..=7).
#[cfg(test)]
const SIGNED_SECOND_LAST: [u8; 256] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7,
];

#[cfg(test)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;

    #[test]
    fn modes_round_trip() {
        for bits in 0..4 {
            assert_eq!(ContextMode::from_bits(bits).to_bits(), bits);
        }
    }

    #[test]
    fn rfc_context_values() {
        assert_eq!(literal_context(ContextMode::Lsb6, 0xFF, 0), 63);
        assert_eq!(literal_context(ContextMode::Msb6, 0xFF, 0), 63);
        assert_eq!(literal_context(ContextMode::Utf8, 0, 0), 0);
        assert_eq!(
            literal_context(ContextMode::Utf8, 0xC0, 0xC0),
            UTF8_LAST[0xC0] | UTF8_SECOND_LAST[0xC0]
        );
        assert_eq!(literal_context(ContextMode::Signed, 0, 0), 0);
        assert_eq!(literal_context(ContextMode::Signed, 0xFF, 0xFF), 63);
        let modes = [
            ContextMode::Lsb6,
            ContextMode::Msb6,
            ContextMode::Utf8,
            ContextMode::Signed,
        ];
        for (p1, p2) in (0..=255u8).flat_map(|a| (0..=255u8).map(move |b| (a, b))) {
            assert!(modes.iter().all(|&m| literal_context(m, p1, p2) < 64));
        }
    }

    /// The implementation used before the verified function, over the
    /// tables ported from Google Brotli.
    fn reference_context(mode: ContextMode, p1: u8, p2: u8) -> u8 {
        let (p1, p2) = (usize::from(p1), usize::from(p2));
        match mode {
            ContextMode::Lsb6 => (p1 & 0x3F) as u8,
            ContextMode::Msb6 => (p1 >> 2) as u8,
            ContextMode::Utf8 => UTF8_LAST[p1] | UTF8_SECOND_LAST[p2],
            ContextMode::Signed => (SIGNED_SECOND_LAST[p1] << 3) | SIGNED_SECOND_LAST[p2],
        }
    }

    #[test]
    fn verified_matches_ported_tables_exhaustively() {
        for i in 0..4 * 256 * 256u32 {
            let mode = ContextMode::from_bits(i >> 16);
            let (p1, p2) = ((i >> 8) as u8, i as u8);
            assert_eq!(
                literal_context(mode, p1, p2),
                reference_context(mode, p1, p2)
            );
        }
    }

    #[test]
    fn utf8_overlapping_bits_are_ored() {
        // RFC 7932 section 7.1: Lut0[p1] | Lut1[p2]. Lut0[0x81] = 1 and Lut1['b'] = 3 share bit 0.
        assert_eq!(literal_context(ContextMode::Utf8, 0x81, b'b'), 3);
        // Lut0[0xC0] = 2 and Lut1[0xC0] = 2 share bit 1.
        assert_eq!(literal_context(ContextMode::Utf8, 0xC0, 0xC0), 2);
        // Lut0[0xC1] = 3 and Lut1[0xE0] = 2 share bit 1.
        assert_eq!(literal_context(ContextMode::Utf8, 0xC1, 0xE0), 3);
        // Lut0['a'] = 56 and Lut1['b'] = 3 do not overlap.
        assert_eq!(literal_context(ContextMode::Utf8, b'a', b'b'), 59);
        // Lut0['!'] = 12 and Lut1['!'] = 1.
        assert_eq!(literal_context(ContextMode::Utf8, b'!', b'!'), 13);
    }

    #[test]
    fn signed_and_simple_modes_hand_values() {
        // Lut2[0] = 0, Lut2[1] = 1, Lut2[16] = 2, Lut2[64] = 3, Lut2[128] = 4, Lut2[192] = 5.
        assert_eq!(literal_context(ContextMode::Signed, 1, 0), 8);
        assert_eq!(literal_context(ContextMode::Signed, 0, 1), 1);
        assert_eq!(literal_context(ContextMode::Signed, 16, 64), (2 << 3) | 3);
        assert_eq!(literal_context(ContextMode::Signed, 128, 192), (4 << 3) | 5);
        assert_eq!(literal_context(ContextMode::Signed, 255, 0), 56);
        assert_eq!(literal_context(ContextMode::Signed, 0, 255), 7);
        assert_eq!(
            literal_context(ContextMode::Lsb6, 0b1100_0101, 0xFF),
            0b00_0101
        );
        assert_eq!(
            literal_context(ContextMode::Msb6, 0b1100_0101, 0xFF),
            0b11_0001
        );
    }
}
