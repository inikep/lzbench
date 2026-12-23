// SPDX-License-Identifier: MIT
//! Audited numeric conversions for the adopted encoder.
//!
//! The crate relaxes `clippy::as_conversions` and the `cast_*` lints because
//! the C reference relies on implicit conversions. The whole crate calls
//! these helpers instead, so each conversion kind has exactly one `as`, with
//! its reason next to it. Every helper returns the same value the bare `as`
//! would, so the output stays byte-identical to the C encoder.

// The crate allows these lints; this module re-enables them so that each
// `#[expect]` below is checked.
#![warn(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss
)]

// The encoder supports 32-bit and 64-bit targets only. Both bounds are what
// make `u32 -> usize` and `usize -> u64` lossless.
const _: () = assert!(usize::BITS >= 32 && usize::BITS <= 64);

/// Widens a `u32` to `usize`; lossless because `usize` has at least 32 bits.
#[inline]
pub(crate) const fn u32_to_usize(value: u32) -> usize {
    #[expect(
        clippy::as_conversions,
        reason = "usize has at least 32 bits (asserted above), so this widens"
    )]
    let wide = value as usize;
    wide
}

/// Widens a `usize` to `u64`; lossless because `usize` has at most 64 bits.
#[inline]
pub(crate) const fn usize_to_u64(value: usize) -> u64 {
    #[expect(
        clippy::as_conversions,
        reason = "usize has at most 64 bits (asserted above), so this widens"
    )]
    let wide = value as u64;
    wide
}

/// Defines a `const` widening conversion. `From` would do, but it is not
/// callable in `const fn`, where most of the adopted code lives.
macro_rules! widen {
    ($(#[$doc:meta])* $name:ident: $from:ty => $to:ty) => {
        $(#[$doc])*
        #[inline(always)]
        pub(crate) const fn $name(value: $from) -> $to {
            #[allow(
                clippy::as_conversions,
                reason = "a lossless widening; clippy skips macro bodies, so expect would be unfulfilled"
            )]
            let wide = value as $to;
            wide
        }
    };
}

widen!(
    /// Widens a `u8` to `u32`.
    u8_to_u32: u8 => u32
);
widen!(
    /// Widens a `u8` to `usize`.
    u8_to_usize: u8 => usize
);
widen!(
    /// Widens a `u16` to `u32`.
    u16_to_u32: u16 => u32
);
widen!(
    /// Widens a `u16` to `usize`.
    u16_to_usize: u16 => usize
);
widen!(
    /// Widens a `u32` to `u64`.
    u32_to_u64: u32 => u64
);
widen!(
    /// Sign-extends an `i8` to `i32`.
    i8_to_i32: i8 => i32
);

/// The low 8 bits of `value`; truncation is the intended semantics.
#[inline]
pub(crate) const fn low_u8(value: usize) -> u8 {
    let [low, ..] = usize_to_u64(value & 0xFF).to_le_bytes();
    low
}

/// The low 16 bits of `value`; truncation is the intended semantics, or the
/// caller knows the value fits.
#[inline]
pub(crate) const fn low_u16(value: u64) -> u16 {
    #[expect(
        clippy::as_conversions,
        reason = "the mask keeps only the 16 bits that fit, so nothing is lost"
    )]
    let low = (value & 0xFFFF) as u16;
    low
}

/// The low 32 bits of `value`; truncation is the intended semantics, or the
/// caller knows the value fits.
#[inline]
pub(crate) const fn low_u32(value: u64) -> u32 {
    #[expect(
        clippy::as_conversions,
        reason = "the mask keeps only the 32 bits that fit, so nothing is lost"
    )]
    let low = (value & 0xFFFF_FFFF) as u32;
    low
}

/// The low 16 bits of a `usize`, as [`low_u16`].
#[inline]
pub(crate) const fn usize_low_u16(value: usize) -> u16 {
    low_u16(usize_to_u64(value))
}

/// The low 32 bits of a `usize`, as [`low_u32`].
#[inline]
pub(crate) const fn usize_low_u32(value: usize) -> u32 {
    low_u32(usize_to_u64(value))
}

/// The low `usize::BITS` bits of a `u64`. Lossless on 64-bit targets; on
/// 32-bit targets it truncates, which callers rely on only where they mask
/// the result to a ring-buffer index anyway.
#[inline]
pub(crate) const fn u64_low_usize(value: u64) -> usize {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "truncation to the pointer width is the intended semantics"
    )]
    let low = value as usize;
    low
}

/// Converts an `i32` to `usize` exactly as `as` (and C) do: sign-extended,
/// so a negative value wraps modulo `2^usize::BITS`. Callers either pass a
/// non-negative index or rely on that wrapping for ring arithmetic.
#[inline]
pub(crate) const fn i32_to_usize(value: i32) -> usize {
    #[expect(
        clippy::as_conversions,
        clippy::cast_sign_loss,
        reason = "sign extension and wrapping are the intended semantics, as in C"
    )]
    let index = value as usize;
    index
}

/// The bits of an `i32` as a `u32` (C's `(uint32_t)` of a signed value).
#[inline]
pub(crate) const fn i32_bits_u32(value: i32) -> u32 {
    u32::from_le_bytes(value.to_le_bytes())
}

/// The low 16 bits of a `usize`, reinterpreted as `i16` (C's `(int16_t)`).
#[inline]
pub(crate) const fn usize_low_i16(value: usize) -> i16 {
    i16::from_le_bytes(usize_low_u16(value).to_le_bytes())
}

/// The low 16 bits of a `u32`, as [`low_u16`].
#[inline]
pub(crate) const fn u32_low_u16(value: u32) -> u16 {
    low_u16(u32_to_u64(value))
}

/// Converts a `usize` to `f64` with round-to-nearest, exactly as `as` does;
/// values above 2^53 may round, which matches the C encoder's `(double)`.
#[inline]
pub(crate) const fn usize_to_f64(value: usize) -> f64 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "same rounding as C's (double) conversion, which the output must match"
    )]
    let float = value as f64;
    float
}

/// Converts an `f64` to `u8` with the saturating semantics of `as`: NaN
/// becomes 0, values are truncated toward zero and clamped to `0..=255`.
#[inline]
pub(crate) const fn f64_to_u8_saturating(value: f64) -> u8 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the saturating float-to-int conversion is the intended semantics"
    )]
    let byte = value as u8;
    byte
}

/// The low 32 bits of a `usize`, reinterpreted as `i32` (C's `(int32_t)`).
#[inline]
pub(crate) const fn usize_low_i32(value: usize) -> i32 {
    u32_bits_i32(usize_low_u32(value))
}

/// The bits of a `u32` as an `i32` (C's `(int32_t)` of an unsigned value).
#[inline]
pub(crate) const fn u32_bits_i32(value: u32) -> i32 {
    i32::from_le_bytes(value.to_le_bytes())
}

/// Converts a `u32` to `f32` with round-to-nearest, exactly as `as` does,
/// which matches the C encoder's `(float)`.
#[inline]
pub(crate) const fn u32_to_f32(value: u32) -> f32 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "same rounding as C's (float) conversion, which the output must match"
    )]
    let float = value as f32;
    float
}

/// Converts an `f64` to `f32` with round-to-nearest, exactly as `as` does,
/// which matches the C encoder's `(float)`.
#[inline]
pub(crate) const fn f64_to_f32(value: f64) -> f32 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "same rounding as C's (float) conversion, which the output must match"
    )]
    let float = value as f32;
    float
}

/// Converts an `f64` to `usize` with the saturating semantics of `as`: NaN
/// becomes 0 and values are truncated toward zero. The encoder only converts
/// finite, non-negative values that fit, where this equals C's `(size_t)`.
#[inline]
pub(crate) const fn f64_to_usize(value: f64) -> usize {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "saturating truncation toward zero; inputs are finite, non-negative and in range"
    )]
    let index = value as usize;
    index
}

/// Converts an `f64` to `u64` with the saturating semantics of `as`: NaN
/// becomes 0 and infinity `u64::MAX`, which one caller relies on for its
/// infinite sentinel.
#[inline]
pub(crate) const fn f64_to_u64(value: f64) -> u64 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "saturating truncation toward zero, which the caller relies on"
    )]
    let wide = value as u64;
    wide
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_match_as() {
        assert_eq!(u32_to_usize(u32::MAX), 0xFFFF_FFFF);
        assert_eq!(usize_to_u64(usize::MAX), u64::MAX >> (64 - usize::BITS));
        assert_eq!(low_u8(0x1234), 0x34);
        assert_eq!(low_u16(0x1_2345), 0x2345);
        assert_eq!(low_u32(0x1_2345_6789), 0x2345_6789);
        assert_eq!(usize_low_u16(70_000), 0x1170);
        assert_eq!(usize_low_u32(0x1234), 0x1234);
        assert_eq!(usize_to_f64(3), 3.0);
    }
}
