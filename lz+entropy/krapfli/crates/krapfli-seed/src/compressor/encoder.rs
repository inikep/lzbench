// SPDX-License-Identifier: MIT
//! The stateful, reusable encoder.

use alloc::vec::Vec;

use super::config::EncoderConfig;
use super::core::driver::{EncoderCache, quality_reads_a_prefix};
use super::dictionary::PreparedDictionary;
use super::error::EncodeError;
use super::session::{EncoderSession, StreamConfig};

/// A reusable Brotli encoder.
///
/// A compressor owns its configuration, the instruction set it resolved once at
/// construction, and every buffer the encoders need. All of that is reused:
/// a call at a given shape allocates nothing an earlier one did not already
/// pay for, except that a match finder may take its full table on the
/// second stream once the compressor has shown it is reused.
///
/// Every encoding method takes `&mut self`, because every one of them advances
/// state the compressor owns. That is deliberate: one compressor belongs to one
/// worker, and the borrow checker is what says so. For parallel compression,
/// build one compressor per worker, because a lock around a single one would serialise
/// the compression itself, not merely the access. An immutable
/// [`PreparedDictionary`] can be shared by all of them.
///
/// There is no lock, no atomic and no interior mutability inside a compressor.
///
/// # Examples
///
/// Repeated compression into a reused destination, which is the shape the whole
/// type is built around:
pub(crate) struct Compressor {
    /// The host-validated backend, resolved once.
    backend: super::Backend,
    /// The validated configuration every operation runs under.
    config: EncoderConfig,
    /// The retained encoder.
    pub(crate) workspace: EncoderCache,
    /// Input accepted by a session but not yet handed to the encoder.
    pub(crate) staging: Vec<u8>,
    /// Initialized output backing storage retained across stream deliveries.
    pub(crate) pending: Vec<u8>,
    /// End of completed encoded bytes; storage beyond this offset is not output.
    pub(crate) pending_end: usize,
    /// How much of [`Compressor::pending`] has already been delivered.
    pub(crate) served: usize,
    /// Whether a session is, or was left, in flight.
    pub(crate) active: bool,
}

impl Compressor {
    /// Creates a compressor for `config`.
    ///
    /// Resolves the instruction set once and creates an empty workspace.
    /// Nothing large is allocated: the match finder and the window are built
    /// when the first operation shows how much input there is.
    pub(crate) fn new(config: EncoderConfig) -> Self {
        Self {
            backend: super::Backend,
            config,
            workspace: EncoderCache::default(),
            staging: Vec::new(),
            pending: Vec::new(),
            pending_end: 0,
            served: 0,
            active: false,
        }
    }

    /// Starts an incremental stream.
    ///
    /// The session borrows the compressor for as long as it lives. See
    /// [`EncoderSession`] for how the two differ from the one-shot entry
    /// points.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError::UnsupportedStreamOffset`] for a non-zero stream
    /// offset, [`EncodeError::AbandonedSession`] when a previous session was
    /// leaked rather than dropped, and propagates encoder construction
    /// failures.
    pub(crate) fn start(
        &mut self,
        stream: StreamConfig,
    ) -> Result<EncoderSession<'_, 'static>, EncodeError> {
        let limit = self.begin(None, stream)?;
        Ok(EncoderSession::new(self, None, limit))
    }

    /// Prepares the compressor for a new session and returns its block size.
    pub(crate) fn begin(
        &mut self,
        dictionary: Option<&PreparedDictionary>,
        stream: StreamConfig,
    ) -> Result<usize, EncodeError> {
        self.ensure_available()?;
        // mbrotli accepts a stream offset only with its `experimental`
        // feature, which krapfli-seed dropped.
        if stream.stream_offset() != 0 {
            return Err(EncodeError::UnsupportedStreamOffset {
                offset: stream.stream_offset(),
            });
        }
        if dictionary.is_some() {
            self.check_dictionary()?;
        }

        let params = self.config.lower(Some(stream.input_size().hint()));
        let limit = match self.workspace.acquire(self.backend, &params, 0) {
            Ok(encoder) => encoder.block_size_limit(),
            Err(error) => {
                self.workspace.invalidate();
                return Err(EncodeError::from_core(error, 0));
            }
        };

        self.staging.clear();
        self.pending_end = 0;
        self.served = 0;
        if self.staging.capacity() < limit {
            self.staging
                .try_reserve(limit)
                .ok()
                .ok_or(EncodeError::AllocationFailed { requested: limit })?;
        }
        self.active = true;
        Ok(limit)
    }

    /// Refuses to start anything while an abandoned session is unaccounted for.
    const fn ensure_available(&self) -> Result<(), EncodeError> {
        if self.active {
            return Err(EncodeError::AbandonedSession);
        }
        Ok(())
    }

    /// Refuses a dictionary at a quality whose match finder cannot read one.
    const fn check_dictionary(&self) -> Result<(), EncodeError> {
        if quality_reads_a_prefix(self.config.quality().level()) {
            return Ok(());
        }
        Err(EncodeError::DictionaryUnsupportedForQuality {
            quality: self.config.quality(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compressor::config::Quality;

    fn compressor(quality: Quality) -> Compressor {
        Compressor::new(EncoderConfig::default().with_quality(quality))
    }

    #[test]
    fn an_unreleased_session_blocks_the_next_one() {
        let mut encoder = compressor(Quality::try_from(11).expect("legal"));
        // What a session leaked without its drop running leaves behind.
        encoder.active = true;
        assert!(matches!(
            encoder.start(crate::compressor::StreamConfig::default()),
            Err(EncodeError::AbandonedSession)
        ));
    }

    #[test]
    fn starting_reserves_a_whole_input_block_of_staging() {
        let mut encoder = compressor(Quality::try_from(11).expect("legal"));
        let limit = encoder
            .begin(None, crate::compressor::StreamConfig::default())
            .expect("a fresh compressor starts");
        assert!(limit > 0);
        assert!(encoder.staging.capacity() >= limit);
    }

    #[test]
    fn a_dictionary_is_refused_below_the_quality_that_can_read_one() {
        for quality in 0u8..=11 {
            let encoder = compressor(Quality::try_from(quality).expect("legal"));
            let outcome = encoder.check_dictionary();
            if quality >= 5 {
                assert!(outcome.is_ok(), "q{quality} refused a dictionary");
            } else {
                assert!(
                    matches!(
                        outcome,
                        Err(EncodeError::DictionaryUnsupportedForQuality { .. })
                    ),
                    "q{quality} accepted a dictionary"
                );
            }
        }
    }

    #[test]
    fn a_session_dropped_before_it_finishes_releases_its_encoder() {
        let mut encoder = compressor(Quality::try_from(11).expect("legal"));
        let session = encoder
            .start(crate::compressor::StreamConfig::default())
            .expect("a fresh compressor starts");
        drop(session);
        assert!(encoder.workspace.encoder().is_none());
        assert!(!encoder.active);
    }
}
