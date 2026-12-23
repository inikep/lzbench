// SPDX-License-Identifier: MIT
//! Error type.

use core::fmt;

/// Errors reported by the match finder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A [`Config`](crate::Config) field is out of range. The payload names the rule.
    InvalidConfig(&'static str),
    /// The input is too large to index (positions must fit in a `u32` below `u32::MAX`).
    InputTooLarge,
    /// A fallible allocation (`try_reserve`) failed.
    AllocationFailed,
    /// The caller asked for a position at or past the end of the input, or a range
    /// that does not lie inside the input.
    OutOfRange,
    /// An internal invariant did not hold. This indicates a bug in this crate; it is
    /// reported instead of panicking.
    InvariantViolated,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(rule) => write!(f, "invalid match finder config: {rule}"),
            Self::InputTooLarge => f.write_str("input too large for the match finder"),
            Self::AllocationFailed => f.write_str("match finder allocation failed"),
            Self::OutOfRange => f.write_str("position or range outside the input"),
            Self::InvariantViolated => f.write_str("match finder internal invariant violated"),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::Error;

    #[test]
    fn display_is_nonempty() {
        let all = [
            Error::InvalidConfig("x"),
            Error::InputTooLarge,
            Error::AllocationFailed,
            Error::OutOfRange,
            Error::InvariantViolated,
        ];
        for e in all {
            assert_ne!(e.to_string(), "");
        }
    }
}
