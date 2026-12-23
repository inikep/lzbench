// SPDX-License-Identifier: MIT
//! The incremental encoder: one stream, driven a chunk at a time.
//!
//! [`EncoderSession`] is the low-level state machine every streaming path in
//! this crate is built on. `EncoderReader` and
//! `EncoderWriter` are adapters over it, and they
//! add buffering and `std::io` conventions rather than a second encoder.
//!
//! A session borrows its compressor exclusively for as long as it lives, and
//! borrows at most one dictionary immutably. It never keeps the caller's input
//! or output slices: everything it needs between calls lives in the
//! compressor's own retained buffers.
//!
//! # Byte identity across API shapes
//!
//! A zero-offset session with [`InputSize::Exact`] and no explicit flush produces
//! exactly the same bytes as [`Compressor::compress`](super::Compressor::compress),
//! including empty and incompressible inputs. Vector, slice, reader and writer
//! destinations do not select a different encoding. Short slices return an error
//! rather than a smaller alternative stream.
//!
//! Declared input size, dictionary and flush boundaries are stream settings:
//! changing them can change output. C's native one-shot empty-input and whole-stream
//! uncompressed rewrites are deliberately not used, since an incremental stream
//! cannot rewind output already delivered to its caller.
//!
//! One-shot and incremental encoding share a private block scheduler. Sessions
//! stage undecided input tails so caller chunk boundaries do not affect output.
//! Native C quality-zero/one streaming emits fragments at PROCESS boundaries,
//! so arbitrary C chunk schedules are not a byte-identity oracle for those
//! qualities.

use super::dictionary::PreparedDictionary;
use super::encoder::Compressor;
use super::error::EncodeError;

/// How much input a stream will carry, when that is known in advance.
///
/// Qualities four to nine choose their match finder, and five to nine their
/// literal context modelling, from how much input is expected, so the size
/// changes the bytes the encoder emits. [`InputSize::Exact`] is what makes a
/// streamed stream match the same bytes compressed in one shot.
///
/// With [`InputSize::Unknown`] the session infers the size the way the
/// reference's streaming entry point does: when it first has to encode
/// (a block fills, or a flush or finish is requested), it takes the bytes it
/// has gathered plus that call's input, capped at a gibibyte. A body handed
/// over in one call is therefore treated as if its length had been declared.
///
/// `Exact(0)` declares a stream that is known to be empty, which is a different
/// statement from `Unknown` even though the reference resolves the same match
/// finder for both.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) enum InputSize {
    /// How much input is coming is not known.
    #[default]
    Unknown,
    /// The stream will carry exactly this many bytes.
    Exact(u64),
}

impl InputSize {
    /// Returns the size hint a stream starts with.
    ///
    /// An unknown size starts at zero, as the reference's
    /// `BROTLI_PARAM_SIZE_HINT` does, until the session infers it before it
    /// first encodes.
    pub(crate) const fn hint(self) -> usize {
        match self {
            Self::Unknown => 0,
            // A hint wider than the address space cannot select a different
            // match finder than the widest one that fits, so saturating here
            // changes no decision.
            Self::Exact(size) if size > crate::cast::usize_to_u64(usize::MAX) => usize::MAX,
            // The guard above leaves only sizes that fit `usize`.
            Self::Exact(size) => crate::cast::u64_low_usize(size),
        }
    }
}

impl From<u64> for InputSize {
    /// Declares an exactly known input size.
    fn from(value: u64) -> Self {
        Self::Exact(value)
    }
}

/// What a single stream knows about itself.
///
/// Everything here belongs to one stream rather than to the encoder: how much
/// input is coming, and where the stream sits logically. The encoder's own
/// settings are in [`EncoderConfig`](super::EncoderConfig).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct StreamConfig {
    /// How much input the stream will carry.
    input_size: InputSize,
    /// Where the stream begins, logically.
    stream_offset: u64,
}

impl StreamConfig {
    /// Returns how much input the stream will carry.
    #[must_use]
    pub(crate) const fn input_size(&self) -> InputSize {
        self.input_size
    }

    /// Returns where the stream begins, logically.
    #[must_use]
    pub(crate) const fn stream_offset(&self) -> u64 {
        self.stream_offset
    }
}

/// What a call to [`EncoderSession::process`] should do with the stream.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) enum Operation {
    /// Take input and emit whatever completes; keep gathering otherwise.
    #[default]
    Process,
    /// Emit everything left and terminate the stream.
    Finish,
}

/// What a session needs next.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) enum EncoderStatus {
    /// More source bytes are needed before anything else can happen.
    NeedsInput,
    /// Encoded bytes are waiting; call again with room to put them.
    NeedsOutput,
    /// The stream is complete and the final bytes have been delivered.
    Finished,
}

/// What one [`EncoderSession::process`] call did.
///
/// `consumed` and `produced` are exact: the session never takes a byte it did
/// not stage, and never claims a byte it did not write.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Progress {
    /// How many bytes were taken from the caller's input.
    pub(crate) consumed: usize,
    /// How many bytes were written into the caller's output.
    pub(crate) produced: usize,
    /// What the session needs next.
    pub(crate) status: EncoderStatus,
}

/// One incremental Brotli stream.
///
/// Created by [`Compressor::start`](super::Compressor::start) or
/// [`Compressor::start_with_dictionary`](super::Compressor::start_with_dictionary),
/// and driven by [`EncoderSession::process`] until it reports
/// [`EncoderStatus::Finished`].
///
/// Dropping a session before it finishes abandons the stream: the bytes emitted
/// so far are not a complete Brotli stream and no decoder will accept them. The
/// compressor is left ready for the next stream either way.
pub(crate) struct EncoderSession<'c, 'd> {
    core: super::core::session::SessionCore<'c, 'd>,
}

impl<'c, 'd> EncoderSession<'c, 'd> {
    /// Starts a stream on `compressor`.
    ///
    /// The caller has already validated the stream configuration and acquired
    /// the encoder, which is what fixes `limit`.
    pub(crate) fn new(
        compressor: &'c mut Compressor,
        dictionary: Option<&'d PreparedDictionary>,
        limit: usize,
    ) -> Self {
        Self {
            core: super::core::session::SessionCore::new(compressor, dictionary, limit),
        }
    }

    /// Moves the stream forward by one step.
    ///
    /// Takes what it can from `input`, writes what it can into `output`, and
    /// reports exactly how much of each it moved along with what it needs next.
    /// Both slices may be empty, and either may be a single byte; the session
    /// never spins on a call that made no progress, it reports why instead.
    ///
    /// A call returns [`EncoderStatus::NeedsOutput`] while encoded bytes are
    /// still waiting, [`EncoderStatus::NeedsInput`] when the operation it was
    /// given has done all it can, and [`EncoderStatus::Finished`] once a
    /// [`Operation::Finish`] has been completed and delivered. After that it is
    /// idempotent: further calls consume nothing, produce nothing and report
    /// `Finished`.
    ///
    /// The operation may change between calls. A `Finish` that returns
    /// `NeedsOutput` must be repeated (with the same operation) until it
    /// reports `Finished`; the final meta-block is encoded once however many
    /// calls it takes to deliver.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError::InvalidState`] when the stream has already failed,
    /// and propagates whatever the encoder reports. A failed session encodes
    /// nothing further.
    pub(crate) fn process(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        operation: Operation,
    ) -> Result<Progress, EncodeError> {
        self.core.process(input, output, operation)
    }

    /// The input one block holds (C's input block size).
    pub(crate) const fn block_limit(&self) -> usize {
        self.core.block_limit()
    }

    /// Sets whether a Process call that fills a block at the end of its input
    /// encodes it at once (krapfli-seed; see `crate::api::compress`).
    pub(crate) const fn set_eager(&mut self, eager: bool) {
        self.core.set_eager(eager);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_size_starts_from_a_zero_hint_the_way_the_reference_does() {
        assert_eq!(InputSize::Unknown.hint(), 0);
        assert_eq!(InputSize::Exact(0).hint(), 0);
        assert_eq!(InputSize::Exact(4096).hint(), 4096);
        assert_eq!(InputSize::Exact(u64::MAX).hint(), usize::MAX);
        assert_eq!(InputSize::default(), InputSize::Unknown);
        assert_eq!(InputSize::from(7u64), InputSize::Exact(7));
    }

    #[test]
    fn the_operation_and_status_values_are_distinct() {
        assert_eq!(Operation::default(), Operation::Process);
        assert_ne!(Operation::Process, Operation::Finish);
        assert_ne!(EncoderStatus::NeedsInput, EncoderStatus::NeedsOutput);
        assert_ne!(EncoderStatus::NeedsOutput, EncoderStatus::Finished);
    }

    #[test]
    fn a_stream_that_does_not_start_at_zero_is_refused() {
        let stream = StreamConfig {
            stream_offset: 5,
            ..StreamConfig::default()
        };
        assert_eq!(stream.stream_offset(), 5);
        let mut compressor =
            crate::compressor::Compressor::new(crate::compressor::EncoderConfig::default());
        assert!(matches!(
            compressor.begin(None, stream),
            Err(crate::compressor::error::EncodeError::UnsupportedStreamOffset { offset: 5 })
        ));
        assert!(compressor.begin(None, StreamConfig::default()).is_ok());
    }
}
