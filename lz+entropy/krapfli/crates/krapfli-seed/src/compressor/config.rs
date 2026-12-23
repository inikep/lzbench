// SPDX-License-Identifier: MIT
//! Validated encoder configuration.
//!
//! [`EncoderConfig`] is everything about a stream that does not change from one
//! call to the next: how hard to search, how wide the window is, which header
//! it carries, how literals are modelled. It holds no input length, no stream
//! offset, no dictionary, no buffer and no workspace, because those belong to the
//! operation, not to the encoder.
//!
//! Each value in it is a type that cannot hold a number the format could not
//! express: [`Quality`] is `0..=11`, [`BlockBits`] is `16..=24`, and a
//! [`Window`] is built by naming the header it carries. Combinations that are
//! individually legal but jointly meaningless are rejected by
//! [`Compressor::new`](crate::Compressor::new), which is the one place that
//! sees the whole configuration at once.

use super::internal::WindowBits;
use super::internal::{CompressMode, DistanceCodes, QualityLevel};
pub(crate) use crate::{ConfigError, Window, WindowEncoding};

/// Compression quality: how much work the encoder spends per byte.
///
/// The Brotli format defines twelve, `0` through `11`. Zero is one pass with
/// static entropy codes; eleven runs a Zopfli dynamic program over every match
/// a binary tree can find. The type is ordered by effort, so two qualities
/// compare the way their numbers do.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) struct Quality(u8);

impl Quality {
    /// The same search run harder and re-priced: slowest, smallest.
    pub(crate) const Q11: Self = Self(11);

    /// The highest quality the format defines.
    pub(crate) const MAX: Self = Self::Q11;

    /// Returns the numeric quality the Brotli format uses.
    #[must_use]
    pub(crate) const fn get(self) -> u8 {
        self.0
    }

    /// Returns the quality as the closed enum the encoders are written against.
    pub(crate) const fn level(self) -> QualityLevel {
        match self.0 {
            0 => QualityLevel::Q0,
            1 => QualityLevel::Q1,
            2 => QualityLevel::Q2,
            3 => QualityLevel::Q3,
            4 => QualityLevel::Q4,
            5 => QualityLevel::Q5,
            6 => QualityLevel::Q6,
            7 => QualityLevel::Q7,
            8 => QualityLevel::Q8,
            9 => QualityLevel::Q9,
            10 => QualityLevel::Q10,
            // Unreachable: no `Quality` outside `0..=11` can be constructed.
            _ => QualityLevel::Q11,
        }
    }
}

impl TryFrom<u8> for Quality {
    type Error = ConfigError;

    /// Creates a quality from its numeric value.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Quality`] above eleven.
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        if value > Self::MAX.0 {
            return Err(ConfigError::Quality { requested: value });
        }
        Ok(Self(value))
    }
}

impl From<Quality> for u8 {
    /// Returns the numeric quality the Brotli format uses.
    fn from(value: Quality) -> Self {
        value.0
    }
}

/// How the encoder cuts its input into meta-blocks.
///
/// This is a work-partitioning choice, not a window choice: the two are
/// independent.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) enum BlockSize {
    /// Let the encoder choose, as the reference does for the quality.
    #[default]
    Auto,
    /// Ask for an explicit block size.
    ///
    /// Qualities below four ignore this and always work in blocks of `1 << 14`
    /// bytes, exactly as the reference does.
    Bits(BlockBits),
}

/// Base-2 logarithm of the encoder's input block size.
///
/// The Brotli encoder restricts an explicitly requested block size to the
/// inclusive range `16..=24`; every way of building a `BlockBits` enforces that
/// range.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) struct BlockBits(pub(crate) usize);

impl BlockBits {
    /// Smallest block size the encoder accepts: 2^16 bytes.
    pub(crate) const MIN: Self = Self(16);

    /// Largest block size the encoder accepts: 2^24 bytes.
    pub(crate) const MAX: Self = Self(24);
}

impl TryFrom<u8> for BlockBits {
    type Error = ConfigError;

    /// Creates a block size from its base-2 logarithm.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::BlockBits`] outside `16..=24`.
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        if usize::from(value) < Self::MIN.0 || usize::from(value) > Self::MAX.0 {
            return Err(ConfigError::BlockBits { requested: value });
        }
        Ok(Self(usize::from(value)))
    }
}

impl From<BlockBits> for usize {
    /// Returns the base-2 logarithm of the block size.
    fn from(value: BlockBits) -> Self {
        value.0
    }
}

/// The kind of data a stream carries.
///
/// A hint only: every mode produces a valid stream that any decoder reads back
/// identically.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) enum CompressionMode {
    /// No assumption about the data.
    #[default]
    Generic,
    /// UTF-8 text.
    Text,
    /// Font data, in the WOFF 2.0 sense.
    Font,
}

impl CompressionMode {
    /// Returns the mode in the form the encoders are written against.
    pub(crate) const fn resolve(self) -> CompressMode {
        match self {
            Self::Generic => CompressMode::Generic,
            Self::Text => CompressMode::Text,
            Self::Font => CompressMode::Font,
        }
    }
}

/// Layout of the distance alphabet.
///
/// `Auto` resolves exactly as the reference does for the chosen quality, mode
/// and window, which for font mode means one postfix bit and twelve direct
/// codes, and otherwise none of either. An explicit layout is validated when it
/// is built, so a value of this type always describes an alphabet RFC 7932 can
/// express.
///
/// Qualities below four always use the default layout, whatever is asked for,
/// because the reference does.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) enum DistanceParams {
    /// Let the encoder choose, as the reference does.
    #[default]
    Auto,
    /// Ask for an explicit postfix-bit and direct-code pair.
    Explicit {
        /// Number of postfix bits, at most three.
        postfix_bits: u8,
        /// Number of direct distance codes, at most one hundred and twenty.
        direct_codes: u16,
    },
}

impl DistanceParams {
    /// Largest number of postfix bits RFC 7932 allows.
    pub(crate) const MAX_POSTFIX_BITS: u8 = 3;

    /// Largest number of direct distance codes RFC 7932 allows.
    pub(crate) const MAX_DIRECT_CODES: u16 = 120;

    /// Creates a validated explicit distance layout.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::DistancePostfixBits`] above three postfix bits,
    /// [`ConfigError::DirectDistanceCodes`] above one hundred and twenty direct
    /// codes, and [`ConfigError::MisalignedDistanceCodes`] when the direct
    /// codes are not a whole number of `1 << postfix_bits` groups that the
    /// header's four-bit field can hold.
    pub(crate) const fn explicit(postfix_bits: u8, direct_codes: u16) -> Result<Self, ConfigError> {
        if postfix_bits > Self::MAX_POSTFIX_BITS {
            return Err(ConfigError::DistancePostfixBits {
                requested: postfix_bits,
            });
        }
        if direct_codes > Self::MAX_DIRECT_CODES {
            return Err(ConfigError::DirectDistanceCodes {
                requested: direct_codes,
            });
        }
        let groups = (direct_codes >> postfix_bits) & 0x0F;
        if (groups << postfix_bits) != direct_codes {
            return Err(ConfigError::MisalignedDistanceCodes {
                postfix_bits,
                direct_codes,
            });
        }
        Ok(Self::Explicit {
            postfix_bits,
            direct_codes,
        })
    }

    /// Returns the layout in the form the encoders are written against.
    pub(crate) const fn resolve(self) -> DistanceCodes {
        match self {
            Self::Auto => DistanceCodes::DEFAULT,
            Self::Explicit {
                postfix_bits,
                direct_codes,
            } => DistanceCodes::from_raw(
                crate::cast::u8_to_u32(postfix_bits),
                crate::cast::u16_to_u32(direct_codes),
            ),
        }
    }
}

/// Whether literals are modelled by their preceding bytes.
///
/// Only quality five and above model literal contexts at all; below that the
/// setting has nothing to apply to and is ignored, exactly as in the reference.
///
/// `Auto` follows the reference, which models contexts wherever the quality
/// allows it.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) enum LiteralContextMode {
    /// Follow the reference encoder for the chosen quality.
    #[default]
    Auto,
    /// Never model literal contexts, trading ratio for decoding speed.
    Disabled,
}

impl LiteralContextMode {
    /// Returns whether the encoders should model literal contexts.
    pub(crate) const fn resolve(self) -> bool {
        match self {
            Self::Auto => true,
            Self::Disabled => false,
        }
    }
}

/// Everything about a stream that does not change between operations.
///
/// A `Compressor` is built from one of these and keeps it; the values that
/// belong to a single operation (how many bytes are coming, where the stream
/// starts, which dictionary is attached, where the output goes) are passed to
/// the operation instead.
///
/// The default mirrors the reference encoder's: quality 11, an ordinary 22-bit
/// window, automatic block size, generic mode, automatic distance parameters
/// and automatic literal context modelling. Quality 11 is the densest and by
/// far the slowest; for online compression [`Quality::Q5`] is the usual choice.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct EncoderConfig {
    quality: Quality,
    window: Window,
    block_size: BlockSize,
    mode: CompressionMode,
    distance: DistanceParams,
    literal_context: LiteralContextMode,
}

impl Default for EncoderConfig {
    /// Returns [`EncoderConfig::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl EncoderConfig {
    /// Returns the default configuration in a `const` context.
    ///
    /// Equal to [`EncoderConfig::default`]: quality 11, an ordinary 22-bit
    /// window, automatic block size, generic mode, automatic distance
    /// parameters and automatic literal context modelling.
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            quality: Quality::Q11,
            window: Window::DEFAULT,
            block_size: BlockSize::Auto,
            mode: CompressionMode::Generic,
            distance: DistanceParams::Auto,
            literal_context: LiteralContextMode::Auto,
        }
    }

    /// Sets the compression quality.
    #[must_use]
    pub(crate) const fn with_quality(mut self, quality: Quality) -> Self {
        self.quality = quality;
        self
    }

    /// Returns the configured quality.
    #[must_use]
    pub(crate) const fn quality(&self) -> Quality {
        self.quality
    }

    /// Sets the sliding window and the header that declares it.
    #[must_use]
    pub(crate) const fn with_window(mut self, window: Window) -> Self {
        self.window = window;
        self
    }

    /// Sets how the encoder cuts its input into meta-blocks.
    #[must_use]
    pub(crate) const fn with_block_size(mut self, block_size: BlockSize) -> Self {
        self.block_size = block_size;
        self
    }

    /// Sets the kind of data being compressed.
    #[must_use]
    pub(crate) const fn with_mode(mut self, mode: CompressionMode) -> Self {
        self.mode = mode;
        self
    }

    /// Sets the distance alphabet layout.
    #[must_use]
    pub(crate) const fn with_distance(mut self, distance: DistanceParams) -> Self {
        self.distance = distance;
        self
    }

    /// Sets whether literals are modelled by their preceding bytes.
    #[must_use]
    pub(crate) const fn with_literal_context(
        mut self,
        literal_context: LiteralContextMode,
    ) -> Self {
        self.literal_context = literal_context;
        self
    }

    /// Lowers the configuration into the shape the encoders take.
    ///
    /// `size_hint` is the operation's total-input knowledge, which is not part
    /// of the configuration: qualities four and five choose their match finder
    /// from it, so it arrives per stream rather than per encoder.
    pub(crate) const fn lower(&self, size_hint: Option<usize>) -> super::internal::CompressParams {
        super::internal::CompressParams {
            quality: self.quality.level(),
            lgwin: self.window.resolve(),
            lgblock: match self.block_size {
                BlockSize::Auto => None,
                BlockSize::Bits(bits) => Some(bits),
            },
            mode: self.mode.resolve(),
            size_hint,
            distance_codes: self.distance.resolve(),
            literal_context_modeling: self.literal_context.resolve(),
        }
    }
}

/// Error returned when a compressed-size bound does not fit in a `usize`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct SizeOverflow;

impl Window {
    /// Returns the window in the form the encoders are written against.
    pub(crate) const fn resolve(self) -> WindowBits {
        // Both constructors have already checked the range their header
        // allows, so neither arm can fail; the fallback keeps this a
        // `const fn` without an unreachable panic.
        let outcome = match self.encoding() {
            WindowEncoding::Standard => WindowBits::standard(self.bits()),
        };
        match outcome {
            Ok(bits) => bits,
            Err(_) => WindowBits::DEFAULT,
        }
    }
}

impl core::fmt::Display for SizeOverflow {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("the compressed-size bound overflows the address space")
    }
}

impl core::error::Error for SizeOverflow {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_size_outside_sixteen_to_twenty_four_is_refused() {
        for value in [0u8, 15, 25, 255] {
            assert_eq!(
                BlockBits::try_from(value),
                Err(ConfigError::BlockBits { requested: value })
            );
        }
        for value in [16u8, 24] {
            assert!(BlockBits::try_from(value).is_ok());
        }
    }

    #[test]
    fn a_size_overflow_explains_itself() {
        assert_eq!(
            alloc::string::ToString::to_string(&SizeOverflow),
            "the compressed-size bound overflows the address space"
        );
    }

    #[test]
    fn every_quality_the_format_defines_round_trips() {
        for value in 0u8..=11 {
            let quality = Quality::try_from(value).expect("a legal quality");
            assert_eq!(quality.get(), value);
            assert_eq!(u8::from(quality), value);
            assert_eq!(usize::from(quality.level()), usize::from(value));
        }
        for value in [12u8, 13, 255] {
            assert_eq!(
                Quality::try_from(value),
                Err(ConfigError::Quality { requested: value })
            );
        }
    }

    #[test]
    fn an_explicit_distance_layout_is_validated_when_it_is_built() {
        for postfix in 0u8..=3 {
            for groups in 0u16..16 {
                let direct = groups << postfix;
                if direct > DistanceParams::MAX_DIRECT_CODES {
                    continue;
                }
                assert_eq!(
                    DistanceParams::explicit(postfix, direct),
                    Ok(DistanceParams::Explicit {
                        postfix_bits: postfix,
                        direct_codes: direct,
                    })
                );
            }
        }
        assert_eq!(
            DistanceParams::explicit(4, 0),
            Err(ConfigError::DistancePostfixBits { requested: 4 })
        );
        assert_eq!(
            DistanceParams::explicit(0, 121),
            Err(ConfigError::DirectDistanceCodes { requested: 121 })
        );
        assert_eq!(
            DistanceParams::explicit(2, 6),
            Err(ConfigError::MisalignedDistanceCodes {
                postfix_bits: 2,
                direct_codes: 6,
            })
        );
        // Sixteen groups is one too many for the four-bit field.
        assert_eq!(
            DistanceParams::explicit(0, 16),
            Err(ConfigError::MisalignedDistanceCodes {
                postfix_bits: 0,
                direct_codes: 16,
            })
        );
        assert_eq!(DistanceParams::default(), DistanceParams::Auto);
    }

    #[test]
    fn the_literal_context_policy_resolves_the_way_the_reference_does() {
        assert!(LiteralContextMode::Auto.resolve());
        assert!(!LiteralContextMode::Disabled.resolve());
        assert_eq!(LiteralContextMode::default(), LiteralContextMode::Auto);
    }

    #[test]
    fn every_mode_lowers_to_its_own_encoder_mode() {
        assert_eq!(CompressionMode::Generic.resolve(), CompressMode::Generic);
        assert_eq!(CompressionMode::Text.resolve(), CompressMode::Text);
        assert_eq!(CompressionMode::Font.resolve(), CompressMode::Font);
        assert_eq!(CompressionMode::default(), CompressionMode::Generic);
    }

    #[test]
    fn the_const_constructor_equals_the_default() {
        const CONFIG: EncoderConfig = EncoderConfig::new();
        assert_eq!(CONFIG, EncoderConfig::default());
    }
}
