// SPDX-License-Identifier: MIT
//! The encoder parameters and errors the `core` tree is written against.
//!
//! These are the shapes the ported encoders take, kept exactly as the port
//! produced them: a flat per-call `CompressParams`, a closed `QualityLevel`,
//! and one error enum covering every low-level failure. They are private.
//!
//! The public API in [`super::config`] and [`super::error`] is a different
//! shape (validated once, split by domain, and free of per-call values) and
//! converts into these on the way down. Keeping the two apart is what lets the
//! public surface be redesigned without touching a byte of the encoders, and
//! therefore without moving the bitstream.

use super::config::BlockBits;

/// Every knob the encoder exposes, resolved per compression call.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct CompressParams {
    pub(crate) quality: QualityLevel,
    pub(crate) lgwin: WindowBits,
    pub(crate) lgblock: Option<BlockBits>,
    pub(crate) mode: CompressMode,
    pub(crate) size_hint: Option<usize>,
    pub(crate) distance_codes: DistanceCodes,
    pub(crate) literal_context_modeling: bool,
}

impl CompressParams {
    /// Returns the configured quality level.
    pub(crate) const fn quality(&self) -> QualityLevel {
        self.quality
    }

    /// Returns the configured input block size, if one was requested.
    pub(crate) const fn lgblock(&self) -> Option<BlockBits> {
        self.lgblock
    }

    /// Returns the configured mode.
    pub(crate) const fn mode(&self) -> CompressMode {
        self.mode
    }

    /// Returns the configured distance code layout.
    pub(crate) const fn distance_codes(&self) -> DistanceCodes {
        self.distance_codes
    }

    /// Returns whether literal context modelling is enabled.
    pub(crate) const fn literal_context_modeling(&self) -> bool {
        self.literal_context_modeling
    }
}

/// The kind of data a stream carries.
///
/// The encoder uses this as a hint only: every mode produces a valid stream
/// that any decoder reads back identically.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) enum CompressMode {
    /// No assumption about the data.
    #[default]
    Generic,
    /// UTF-8 text.
    Text,
    /// Font data, in the WOFF 2.0 sense.
    Font,
}

/// Layout of the distance alphabet: postfix bits and direct distance codes.
///
/// The two numbers are not independent. RFC 7932 allows at most three postfix
/// bits and one hundred and twenty direct codes, and the number of direct codes
/// has to be a multiple of `1 << postfix_bits` whose quotient still fits in four
/// bits. Every way of building a `DistanceCodes` enforces all three rules, so a
/// value of this type always describes an alphabet the format can express.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct DistanceCodes {
    postfix_bits: u32,
    direct_codes: u32,
}

impl DistanceCodes {
    /// The alphabet with neither postfix bits nor direct distance codes.
    pub(crate) const DEFAULT: Self = Self {
        postfix_bits: 0,
        direct_codes: 0,
    };

    /// Returns the number of postfix bits.
    pub(crate) const fn postfix_bits(self) -> u32 {
        self.postfix_bits
    }

    /// Returns the number of direct distance codes.
    pub(crate) const fn direct_codes(self) -> u32 {
        self.direct_codes
    }

    /// Builds a pair without re-validating it.
    ///
    /// The public `DistanceParams` validated the pair when it was built, and
    /// the encoders' own sanitiser re-checks anything it did not, so this is
    /// the lowering step rather than a way in.
    pub(crate) const fn from_raw(postfix_bits: u32, direct_codes: u32) -> Self {
        Self {
            postfix_bits,
            direct_codes,
        }
    }
}

/// Base-2 logarithm of the Brotli sliding window size.
///
/// [`WindowBits::standard`] is the only way to build a value, and it checks
/// the `10..=24` range the RFC 7932 header expresses, so a `WindowBits` always
/// describes a window that header can declare. (mbrotli also carries the
/// RFC 9841 Large Window form, which krapfli never uses and this crate
/// dropped.)
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct WindowBits(u8);

impl WindowBits {
    /// Window size used when no other is requested: 2^22 bytes.
    pub(crate) const DEFAULT: Self = Self(22);

    /// Smallest base-2 logarithm the RFC 7932 header allows.
    const MIN_BITS: u8 = 10;

    /// Largest base-2 logarithm the RFC 7932 header allows.
    const MAX_STANDARD_BITS: u8 = 24;

    /// Creates an ordinary RFC 7932 window from its base-2 logarithm.
    ///
    /// # Errors
    ///
    /// Returns [`ParseWindowBitsError::LowerBound`] below ten and
    /// [`ParseWindowBitsError::UpperBound`] above twenty-four.
    pub(crate) const fn standard(bits: u8) -> Result<Self, WindowOutOfRange> {
        if bits < Self::MIN_BITS || bits > Self::MAX_STANDARD_BITS {
            return Err(WindowOutOfRange);
        }
        Ok(Self(bits))
    }

    /// Returns the base-2 logarithm of the window size.
    pub(crate) const fn bits(self) -> u8 {
        self.0
    }
}

/// Error returned when a window size falls outside the range its header allows.
///
/// The public [`ConfigError`](crate::ConfigError) names which header refused it
/// and what was asked for; down here the only thing anyone does with this is
/// stop, so it carries nothing.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct WindowOutOfRange;

/// Compression quality: how much work the encoder spends per byte.
///
/// The variants are ordered the way the format numbers them, so they compare
/// and sort by effort.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) enum QualityLevel {
    /// One pass over each fragment with static entropy codes: fastest, largest.
    Q0,
    /// Two passes over each fragment, with entropy codes built per block.
    Q1,
    /// Two passes over each fragment with static entropy codes.
    Q2,
    /// Greedy matching with one prefix code for the whole stream.
    Q3,
    /// Adds block splitting, histogram optimisation and distance parameters.
    Q4,
    /// Adds a delayed search and literal context modelling.
    Q5,
    /// Deepens the search to sixty-four bucket candidates.
    Q6,
    /// Deepens the search again and adds the three-context literal model.
    Q7,
    /// Deeper still, with more cached distances checked per position.
    Q8,
    /// The deepest greedy search: 256 bucket candidates, 16 cached distances.
    Q9,
    /// Zopfli search over every match the binary tree finds, with real context
    /// maps built by histogram clustering.
    Q10,
    /// The same search run harder, re-priced from the commands its first pass
    /// produced: slowest, smallest.
    Q11,
}

impl From<QualityLevel> for usize {
    /// Returns the numeric quality understood by the Brotli format.
    fn from(value: QualityLevel) -> Self {
        match value {
            QualityLevel::Q0 => 0,
            QualityLevel::Q1 => 1,
            QualityLevel::Q2 => 2,
            QualityLevel::Q3 => 3,
            QualityLevel::Q4 => 4,
            QualityLevel::Q5 => 5,
            QualityLevel::Q6 => 6,
            QualityLevel::Q7 => 7,
            QualityLevel::Q8 => 8,
            QualityLevel::Q9 => 9,
            QualityLevel::Q10 => 10,
            QualityLevel::Q11 => 11,
        }
    }
}

/// Error returned by the compression entry points.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub(crate) enum BrotliCompressError {
    /// The requested quality has no implementation yet.
    UnsupportedQuality,
    /// The caller-provided output buffer cannot hold the stream.
    OutputTooSmall,
    /// The internal scratch buffer proved too small; this indicates a bug.
    BufferOverflow,
}

/// Result alias used throughout the compressor API.
pub(crate) type BrotliResult<T> = Result<T, BrotliCompressError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_standard_window_is_ten_to_twenty_four_bits() {
        for bits in [0u8, 9, 25, 30] {
            assert_eq!(WindowBits::standard(bits), Err(WindowOutOfRange));
        }
        for bits in [10u8, 24] {
            assert_eq!(WindowBits::standard(bits).map(WindowBits::bits), Ok(bits));
        }
    }
}
