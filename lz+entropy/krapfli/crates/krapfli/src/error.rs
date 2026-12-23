// SPDX-License-Identifier: MIT
//! Typed errors, resource limits, and memory accounting.
//!
//! Every fallible operation in the crate returns [`Error`]. Allocations whose
//! size derives from untrusted input go through an internal budget, which enforces
//! [`Limits::max_memory_bytes`] and uses fallible allocation.

use core::fmt;

/// All errors produced by krapfli's bitstream code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The input ended before the stream was complete.
    Truncated,
    /// Bytes follow the end of the last meta-block.
    TrailingData,
    /// The window size field is invalid (including the large-window escape).
    InvalidWindowBits,
    /// A reserved bit was set.
    ReservedBit,
    /// A meta-block length uses more nibbles than needed.
    ExuberantNibble,
    /// A metadata length uses more bytes than needed.
    ExuberantMetaNibble,
    /// Padding bits before a byte boundary were not zero.
    InvalidPadding,
    /// A simple prefix code used an out-of-range or duplicate symbol.
    InvalidSimpleCode,
    /// The code length code lengths do not form a complete code.
    CodeLengthSpace,
    /// The symbol code lengths do not form a complete prefix code.
    HuffmanSpace,
    /// A code length repeat ran past the end of the alphabet.
    RepeatOverflow,
    /// A context map run ran past the end of the map.
    ContextMapRepeat,
    /// Literals or copies exceed the meta-block length.
    BlockLength,
    /// A block switch was requested with only one block type.
    BlockSwitch,
    /// A distance is invalid (non-positive or too large).
    InvalidDistance,
    /// A static dictionary reference has an invalid length.
    InvalidDictionaryReference,
    /// A static dictionary reference uses an invalid transform.
    InvalidTransform,
    /// The output would exceed [`Limits::max_output_bytes`].
    OutputLimit,
    /// Memory use would exceed [`Limits::max_memory_bytes`], or allocation failed.
    MemoryLimit,
    /// An arithmetic result does not fit its type.
    Overflow,
    /// The intermediate representation violates an invariant; the message names it.
    InvalidIr(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Truncated => "truncated stream",
            Self::TrailingData => "trailing data after end of stream",
            Self::InvalidWindowBits => "invalid window bits",
            Self::ReservedBit => "reserved bit set",
            Self::ExuberantNibble => "non-minimal meta-block length",
            Self::ExuberantMetaNibble => "non-minimal metadata length",
            Self::InvalidPadding => "non-zero padding bits",
            Self::InvalidSimpleCode => "invalid simple prefix code",
            Self::CodeLengthSpace => "incomplete code length code",
            Self::HuffmanSpace => "incomplete prefix code",
            Self::RepeatOverflow => "code length repeat overflows alphabet",
            Self::ContextMapRepeat => "context map run overflows map",
            Self::BlockLength => "meta-block length exceeded",
            Self::BlockSwitch => "block switch with a single block type",
            Self::InvalidDistance => "invalid distance",
            Self::InvalidDictionaryReference => "invalid dictionary reference",
            Self::InvalidTransform => "invalid dictionary transform",
            Self::OutputLimit => "output size limit exceeded",
            Self::MemoryLimit => "memory limit exceeded",
            Self::Overflow => "arithmetic overflow",
            Self::InvalidIr(what) => return write!(f, "invalid IR: {what}"),
        };
        f.write_str(text)
    }
}

impl std::error::Error for Error {}

/// Resource limits for decoding and interpretation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Maximum number of decompressed bytes.
    pub max_output_bytes: usize,
    /// Maximum number of bytes allocated for data derived from the input.
    pub max_memory_bytes: usize,
}

impl Limits {
    /// Default output limit: 1 GiB.
    pub const DEFAULT_MAX_OUTPUT: usize = 1 << 30;
    /// Default memory limit: 4 GiB (the whole address space on 32-bit targets,
    /// where `1 << 32` does not fit in `usize`).
    pub const DEFAULT_MAX_MEMORY: usize = match 1usize.checked_shl(32) {
        Some(v) => v,
        None => usize::MAX,
    };

    /// Limits that only stop at the address space; for trusted input.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_output_bytes: usize::MAX,
            max_memory_bytes: usize::MAX,
        }
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_output_bytes: Self::DEFAULT_MAX_OUTPUT,
            max_memory_bytes: Self::DEFAULT_MAX_MEMORY,
        }
    }
}

/// Tracks memory charged against [`Limits::max_memory_bytes`].
///
/// Charges are cumulative and never released; this over-approximates real
/// use, which keeps the bound sound.
#[derive(Debug, Clone)]
pub(crate) struct Budget {
    used: usize,
    max: usize,
}

impl Budget {
    /// Creates a budget with the given maximum.
    pub(crate) const fn new(max: usize) -> Self {
        Self { used: 0, max }
    }

    /// Charges `bytes`; fails if the total would exceed the maximum.
    pub(crate) fn charge(&mut self, bytes: usize) -> Result<(), Error> {
        let total = self.used.checked_add(bytes).ok_or(Error::MemoryLimit)?;
        if total > self.max {
            return Err(Error::MemoryLimit);
        }
        self.used = total;
        Ok(())
    }

    /// Bytes charged so far.
    pub(crate) const fn used(&self) -> usize {
        self.used
    }

    /// Returns `bytes` of earlier charges whose allocations have been freed.
    pub(crate) const fn release(&mut self, bytes: usize) {
        self.used = self.used.saturating_sub(bytes);
    }

    /// Ensures `v` can hold `additional` more items, charging any growth.
    pub(crate) fn reserve<T>(&mut self, v: &mut Vec<T>, additional: usize) -> Result<(), Error> {
        let needed = v.len().checked_add(additional).ok_or(Error::MemoryLimit)?;
        if needed <= v.capacity() {
            return Ok(());
        }
        let target = needed.max(v.capacity().saturating_mul(2)).max(16);
        let grow = target.saturating_sub(v.capacity());
        self.charge(grow.saturating_mul(core::mem::size_of::<T>()))?;
        v.try_reserve_exact(target.saturating_sub(v.len()))
            .map_err(|_| Error::MemoryLimit)
    }

    /// Pushes `item`, growing the vector through the budget.
    pub(crate) fn push<T>(&mut self, v: &mut Vec<T>, item: T) -> Result<(), Error> {
        self.reserve(v, 1)?;
        v.push(item);
        Ok(())
    }

    /// Allocates a vector of `len` copies of `value`.
    pub(crate) fn filled<T: Clone>(&mut self, len: usize, value: T) -> Result<Vec<T>, Error> {
        let mut v = Vec::new();
        self.reserve(&mut v, len)?;
        v.resize(len, value);
        Ok(v)
    }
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
    fn budget_enforces_limit() {
        let mut b = Budget::new(100);
        assert!(b.charge(60).is_ok());
        assert_eq!(b.charge(41), Err(Error::MemoryLimit));
        assert!(b.charge(40).is_ok());
        assert_eq!(b.charge(usize::MAX), Err(Error::MemoryLimit));
    }

    #[test]
    fn budget_push_and_filled() {
        let mut b = Budget::new(64);
        let mut v: Vec<u8> = Vec::new();
        for i in 0..32u8 {
            b.push(&mut v, i).unwrap();
        }
        assert_eq!(v.len(), 32);
        assert!(b.filled(1000, 0u8).is_err());
        let mut big = Budget::new(usize::MAX);
        assert_eq!(big.filled(5, 7u16).unwrap(), vec![7; 5]);
        let mut v2: Vec<u64> = Vec::new();
        assert_eq!(big.reserve(&mut v2, usize::MAX), Err(Error::MemoryLimit));
    }

    #[test]
    fn display_and_defaults() {
        assert_eq!(Error::Truncated.to_string(), "truncated stream");
        assert_eq!(Error::InvalidIr("x").to_string(), "invalid IR: x");
        let all = [
            Error::TrailingData,
            Error::InvalidWindowBits,
            Error::ReservedBit,
            Error::ExuberantNibble,
            Error::ExuberantMetaNibble,
            Error::InvalidPadding,
            Error::InvalidSimpleCode,
            Error::CodeLengthSpace,
            Error::HuffmanSpace,
            Error::RepeatOverflow,
            Error::ContextMapRepeat,
            Error::BlockLength,
            Error::BlockSwitch,
            Error::InvalidDistance,
            Error::InvalidDictionaryReference,
            Error::InvalidTransform,
            Error::OutputLimit,
            Error::MemoryLimit,
            Error::Overflow,
        ];
        for e in all {
            assert_ne!(e.to_string(), "");
        }
        assert_eq!(
            Limits::default().max_output_bytes,
            Limits::DEFAULT_MAX_OUTPUT
        );
        assert_eq!(Limits::unlimited().max_memory_bytes, usize::MAX);
    }
}
