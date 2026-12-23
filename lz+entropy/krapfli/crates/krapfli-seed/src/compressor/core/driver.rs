// SPDX-License-Identifier: MIT
//! Quality routing and the one-shot compression entry points.
//!
//! Uses the shared streaming scheduler and the pinned reference encoder kernels
//! (`google/brotli` v1.2.0, commit `028fb5a`).
//!
//! Three encoder families live below this module: the fast one for qualities
//! zero and one, the greedy one for qualities two to nine, and the
//! high-quality one for qualities ten and eleven. Empty one-shot inputs emit the
//! same header and terminal bits without allocating an unused encoder. Other
//! streams follow the incremental scheduler; no path rewrites the encoding.

use alloc::boxed::Box;

use crate::backend::Backend;

use super::hq::encoder::HqEncoder;
use super::rfc9841::context::SharedContextInner;
use crate::compressor::{BrotliCompressError, BrotliResult, CompressParams, QualityLevel};

/// The encoder a quality routes to.
pub(crate) enum Encoder<const INDEPENDENT: bool = false> {
    /// Qualities 10 and 11: Zopfli references and high-quality meta-blocks.
    Hq(Box<HqEncoder<INDEPENDENT>>),
}

impl<const INDEPENDENT: bool> Encoder<INDEPENDENT> {
    /// Creates the encoder `params` asks for.
    ///
    /// `size_hint` is the total input size when it is known; qualities four
    /// and above choose a different match finder above one mebibyte.
    ///
    /// # Errors
    ///
    /// Returns [`BrotliCompressError::UnsupportedQuality`] for a quality no
    /// encoder implements yet.
    pub(crate) fn new(
        backend: Backend,
        params: &CompressParams,
        size_hint: usize,
    ) -> BrotliResult<Self> {
        // krapfli-seed keeps only the quality 10 and 11 encoder; the hint is
        // read only by the lower qualities this crate dropped.
        let _ = size_hint;
        if !matches!(params.quality(), QualityLevel::Q10 | QualityLevel::Q11) {
            return Err(BrotliCompressError::UnsupportedQuality);
        }
        Ok(Self::Hq(Box::new(HqEncoder::new(backend, params)?)))
    }

    /// Returns the largest input one [`Encoder::encode_block`] call accepts.
    pub(crate) const fn block_size_limit(&self) -> usize {
        match self {
            Self::Hq(encoder) => encoder.block_size_limit(),
        }
    }

    /// Compresses one block, consulting `attached` for matches.
    ///
    /// `None` is exactly [`Encoder::encode_block`]. A non-empty context only
    /// reaches an encoder that can consult one, which
    /// [`check_shared_context`] has already established.
    ///
    /// # Errors
    ///
    /// Propagates [`BrotliCompressError::BufferOverflow`] from the encoders.
    pub(crate) fn encode_block_with(
        &mut self,
        input: &[u8],
        is_last: bool,
        attached: Option<&SharedContextInner>,
    ) -> BrotliResult<&[u8]> {
        match self {
            Self::Hq(encoder) => encoder.encode_block_with(input, is_last, attached),
        }
    }
}

/// A retained encoder, reused when the next call resolves to the same shape.
///
/// This backs the public `Compressor`. It holds one encoder and
/// the backend it was built for; a call whose parameters resolve to that
/// same shape resets it instead of building a new one, and a call that does
/// not replaces it.
#[derive(Default)]
pub(crate) struct EncoderCache {
    /// The retained encoder, absent until the first call fills it.
    encoder: Option<Encoder>,
}

impl EncoderCache {
    /// Builds the encoder for `params` and retains it for the session.
    ///
    /// # Errors
    ///
    /// Propagates whatever [`Encoder::new`] reports when a new encoder has to
    /// be built.
    pub(crate) fn acquire(
        &mut self,
        backend: Backend,
        params: &CompressParams,
        size_hint: usize,
    ) -> BrotliResult<&mut Encoder> {
        // krapfli-seed starts one stream per compressor, so there is never
        // a retained encoder to reuse.
        Ok(self
            .encoder
            .insert(Encoder::new(backend, params, size_hint)?))
    }

    /// Returns the retained encoder, if a call has already built one.
    pub(crate) const fn encoder(&mut self) -> Option<&mut Encoder> {
        self.encoder.as_mut()
    }

    /// Drops the retained encoder, so a failed call cannot leak state.
    ///
    /// An encoder is reset on the way in rather than on the way out, so a
    /// mid-stream error would otherwise leave a half-written stream behind for
    /// the next call to reset. Resetting is cheap; forgetting is cheaper and
    /// removes the question.
    pub(crate) fn invalidate(&mut self) {
        self.encoder = None;
    }
}

/// Returns whether `quality` has a match finder that consults a prefix.
///
/// The reference compiles its compound-dictionary search only for the match
/// finders qualities five and above select (`H5`, `H6`, `H40`, `H41`, `H42`,
/// `H55`, `H65` and the binary tree), so a lower quality has nowhere to put a
/// prefix match. Where the reference then silently ignores the dictionary,
/// this crate refuses: a stream compressed without the dictionary it was given
/// decodes perfectly well, so the mistake would stay invisible until a decoder
/// that does attach it produced the wrong bytes.
pub(crate) const fn quality_reads_a_prefix(quality: QualityLevel) -> bool {
    matches!(
        quality,
        QualityLevel::Q5
            | QualityLevel::Q6
            | QualityLevel::Q7
            | QualityLevel::Q8
            | QualityLevel::Q9
            | QualityLevel::Q10
            | QualityLevel::Q11
    )
}

#[cfg(test)]
mod tests {}
