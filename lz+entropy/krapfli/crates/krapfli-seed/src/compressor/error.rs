// SPDX-License-Identifier: MIT
//! What can go wrong while a stream is being encoded.
//!
//! Configuration mistakes are reported by
//! [`ConfigError`](super::ConfigError) when the compressor is built, and
//! dictionary mistakes by
//! [`DictionaryError`](super::dictionary::DictionaryError) when the dictionary
//! is built. What is left (the failures that need an operation in flight to
//! happen at all) is [`EncodeError`].

use super::config::{Quality, SizeOverflow};
use super::internal::BrotliCompressError;

/// Error returned by an encoding operation.
///
/// Every variant describes something about the *operation*: the destination was
/// too small, the dictionary cannot be used at this quality, an allocation was
/// refused. A configuration that could never work is rejected earlier, by
/// [`Compressor::new`](crate::Compressor::new), and never reaches here.
#[derive(Debug)]
#[non_exhaustive]
pub(crate) enum EncodeError {
    /// The caller's destination cannot hold the whole stream.
    ///
    /// Size one with [`Compressor::max_compressed_size`] to make this
    /// impossible.
    ///
    /// [`Compressor::max_compressed_size`]: crate::Compressor::max_compressed_size
    OutputTooSmall {
        /// How many bytes the caller offered.
        provided: usize,
    },
    /// An allocation the operation needed was refused.
    AllocationFailed {
        /// How many bytes were asked for.
        requested: usize,
    },
    /// The compressed-size bound does not fit in a `usize`.
    Bound(SizeOverflow),
    /// This quality cannot compress against an attached dictionary.
    ///
    /// The reference compiles its compound-dictionary search only for the match
    /// finders qualities five and above select, and silently ignores the
    /// dictionary elsewhere. This crate refuses instead: a stream compressed
    /// without the dictionary it was given decodes perfectly well, so the
    /// mistake would stay invisible until a decoder that does attach it
    /// produced the wrong bytes.
    DictionaryUnsupportedForQuality {
        /// The quality that was asked for.
        quality: Quality,
    },
    /// A non-zero stream offset was asked for on an unsupported path.
    ///
    /// Continuations require `experimental` and quality two or above.
    UnsupportedStreamOffset {
        /// The offset that was asked for.
        offset: u64,
    },
    /// A session was abandoned without being dropped, and its state is unknown.
    ///
    /// `::core::mem::forget` can skip a session's destructor, which is the one way
    /// a compressor can be left holding state no operation has cleaned up.
    /// Rather than trusting it, the compressor refuses until
    /// [`Compressor::recover`](crate::Compressor::recover) has put it back into
    /// a known state.
    AbandonedSession,
    /// An operation was asked for that the session's state does not allow.
    InvalidState {
        /// What was attempted.
        attempted: &'static str,
    },
    /// An invariant inside the encoder was violated.
    ///
    /// No valid caller input can cause this; it is a defect in this crate.
    InternalInvariant {
        /// What the encoder reported.
        detail: &'static str,
    },
}

impl EncodeError {
    /// Lifts a low-level encoder error into the public one.
    ///
    /// `provided` is the size of the destination the operation was given, which
    /// only the caller of the operation knows; the encoders report a short
    /// buffer without it.
    pub(crate) fn from_core(error: BrotliCompressError, provided: usize) -> Self {
        match error {
            BrotliCompressError::OutputTooSmall => Self::OutputTooSmall { provided },
            // A dictionary at a quality that cannot read one is refused before
            // the encoder is asked, and every quality this crate accepts has
            // an encoder, so this cannot be reached from a validated
            // configuration.
            BrotliCompressError::UnsupportedQuality => Self::InternalInvariant {
                detail: "a validated configuration reached an encoder that refused it",
            },
            BrotliCompressError::BufferOverflow => Self::InternalInvariant {
                detail: "the encoder's scratch buffer was too small",
            },
        }
    }
}

impl core::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::OutputTooSmall { provided } => write!(
                f,
                "a destination of {provided} bytes cannot hold the compressed stream"
            ),
            Self::AllocationFailed { requested } => {
                write!(f, "an allocation of {requested} bytes failed")
            }
            Self::Bound(inner) => core::fmt::Display::fmt(inner, f),
            Self::DictionaryUnsupportedForQuality { quality } => write!(
                f,
                "quality {} cannot compress against a prepared dictionary",
                quality.get()
            ),
            Self::UnsupportedStreamOffset { offset } => write!(
                f,
                "stream offset {offset} requires experimental continuation support at quality 2 or above"
            ),
            Self::AbandonedSession => f.write_str(
                "a previous session was abandoned; call Compressor::recover before encoding again",
            ),
            Self::InvalidState { attempted } => {
                write!(f, "the session cannot {attempted} in its current state")
            }
            Self::InternalInvariant { detail } => {
                write!(f, "an internal encoder invariant was violated: {detail}")
            }
        }
    }
}

impl core::error::Error for EncodeError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Bound(inner) => core::error::Error::source(inner),
            _ => None,
        }
    }
}

impl From<SizeOverflow> for EncodeError {
    fn from(inner: SizeOverflow) -> Self {
        Self::Bound(inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::core::error::Error as _;
    use alloc::string::ToString;

    #[test]
    fn a_short_destination_reports_what_it_was_given() {
        let error = EncodeError::from_core(BrotliCompressError::OutputTooSmall, 7);
        assert!(matches!(error, EncodeError::OutputTooSmall { provided: 7 }));
        assert!(error.to_string().contains('7'));
    }

    #[test]
    fn unreachable_low_level_failures_become_internal_invariants() {
        for error in [
            BrotliCompressError::BufferOverflow,
            BrotliCompressError::UnsupportedQuality,
        ] {
            assert!(matches!(
                EncodeError::from_core(error, 0),
                EncodeError::InternalInvariant { .. }
            ));
        }
    }

    #[test]
    fn a_bound_overflow_travels_as_its_own_error() {
        let error = EncodeError::from(SizeOverflow);
        assert!(matches!(error, EncodeError::Bound(SizeOverflow)));
        assert_eq!(error.to_string(), SizeOverflow.to_string());
        assert!(error.source().is_none());
    }
}
