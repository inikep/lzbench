// SPDX-License-Identifier: MIT
//! Shared block scheduling for one-shot and incremental compression.

use alloc::vec::Vec;

use super::driver::Encoder;
use super::rfc9841::context::SharedContextInner;
use crate::compressor::session::{EncoderStatus, Operation, Progress};
use crate::compressor::{BrotliCompressError, BrotliResult};
use crate::ix;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum Phase {
    Open,
    Finished,
    Failed,
}

/// State without allocation ownership; buffers belong to the compressor.
#[derive(Debug)]
pub(super) struct StreamState {
    pub(super) phase: Phase,
    limit: usize,
    /// krapfli-seed: encode a block that a Process call fills at the end of
    /// its input (see [`StreamState::process`]).
    pub(super) eager: bool,
}

/// The caller's destination (mbrotli also wrote into vectors and
/// uninitialized memory; krapfli-seed only into slices).
pub(super) enum Destination<'a> {
    Slice(&'a mut [u8]),
}

/// Output cursor for one call, with no ownership of the caller's bytes.
pub(super) struct Output<'a> {
    destination: Destination<'a>,
    produced: usize,
}

impl<'a> Output<'a> {
    pub(super) const fn new(destination: Destination<'a>) -> Self {
        Self {
            destination,
            produced: 0,
        }
    }

    /// Copies only what fits.
    pub(super) fn append(&mut self, bytes: &[u8]) -> usize {
        let count = match &mut self.destination {
            Destination::Slice(output) => {
                let room = ix::tail_mut(output, self.produced);
                let count = bytes.len().min(room.len());
                // Copies the common prefix, which is `count` bytes.
                crate::checked::copy(room, bytes);
                count
            }
        };
        self.produced = self.produced.saturating_add(count);
        count
    }
}

/// Borrowed retained storage; one-shot calls leave both vectors unallocated.
pub(super) struct Buffers<'a> {
    pub(super) staging: &'a mut Vec<u8>,
    pub(super) pending: &'a mut Vec<u8>,
    /// Completed prefix: `served <= pending_end <= pending.len()`.
    pub(super) pending_end: &'a mut usize,
    pub(super) served: &'a mut usize,
    /// A session keeps overflow for the next call; a one-shot slice reports it.
    pub(super) allow_pending: bool,
}

impl Buffers<'_> {
    fn drain(&mut self, output: &mut Output<'_>) -> bool {
        let ready = ix::sub(self.pending, *self.served..*self.pending_end);
        *self.served = self.served.saturating_add(output.append(ready));
        if *self.served < *self.pending_end {
            return false;
        }
        *self.pending_end = 0;
        *self.served = 0;
        true
    }
}

/// Encodes and delivers a block without borrowing staging mutably at the same time.
struct Delivery<'a, 'o> {
    output: &'a mut Output<'o>,
    pending: &'a mut Vec<u8>,
    pending_end: &'a mut usize,
    served: &'a mut usize,
    allow_pending: bool,
}

impl Delivery<'_, '_> {
    fn encode(
        &mut self,
        encoder: &mut Encoder,
        attached: Option<&SharedContextInner>,
        input: &[u8],
        operation: Operation,
    ) -> BrotliResult<()> {
        let bytes = encoder.encode_block_with(input, operation == Operation::Finish, attached)?;
        let direct = self.output.append(bytes);
        if direct < bytes.len() {
            if !self.allow_pending {
                return Err(BrotliCompressError::OutputTooSmall);
            }
            let suffix = ix::tail(bytes, direct);
            let initialized = self.pending.len().min(suffix.len());
            let (reused, appended) = suffix
                .split_at_checked(initialized)
                .unwrap_or((suffix, &[]));
            crate::checked::copy(ix::head_mut(self.pending, initialized), reused);
            self.pending.extend_from_slice(appended);
            *self.pending_end = suffix.len();
            *self.served = 0;
        }
        Ok(())
    }
}

impl StreamState {
    pub(super) const fn new(limit: usize) -> Self {
        Self {
            phase: Phase::Open,
            limit,
            eager: false,
        }
    }

    /// Returns the input one block holds: the most a stream gathers before
    /// it has to encode, which is when C's `UpdateSizeHint` runs.
    pub(super) const fn block_limit(&self) -> usize {
        self.limit
    }

    /// Drains output first, then borrows complete blocks or stages an undecided tail.
    /// A full final block is held on Process until a following byte or Finish is known,
    /// unless `eager` is set.
    ///
    /// krapfli-seed change: with `eager`, a Process call that fills a block
    /// at the end of its input encodes it at once, as not last. C's
    /// `BrotliEncoderCompressStream` does that unless output from an earlier
    /// block of the same call is still waiting; `crate::api::compress`
    /// decides which case applies and sets `eager` to match.
    pub(super) fn process(
        &mut self,
        coder: Coder<'_>,
        mut buffers: Buffers<'_>,
        call: Call<'_>,
        mut output: Output<'_>,
    ) -> BrotliResult<Progress> {
        let Coder { encoder, attached } = coder;
        let Call { input, operation } = call;
        let mut consumed = 0usize;
        let status = loop {
            if !buffers.drain(&mut output) {
                break EncoderStatus::NeedsOutput;
            }
            if self.phase == Phase::Finished {
                break EncoderStatus::Finished;
            }
            let rest = ix::tail(input, consumed);
            let limit = self.block_limit();
            let take = limit.saturating_sub(buffers.staging.len()).min(rest.len());
            let chunk = ix::head(rest, take);
            let at_end = take == rest.len();
            let fills_block = buffers.staging.len().saturating_add(take) == limit;
            if at_end && operation == Operation::Process && !(self.eager && fills_block) {
                buffers.staging.extend_from_slice(chunk);
                consumed = consumed.saturating_add(take);
                self.note_staged(take);
                break EncoderStatus::NeedsInput;
            }
            let block_operation = if at_end {
                operation
            } else {
                Operation::Process
            };
            let block = if buffers.staging.is_empty() {
                // The whole input is borrowed on one-shot calls. Streaming also
                // borrows complete blocks rather than copying them through staging.
                chunk
            } else {
                buffers.staging.extend_from_slice(chunk);
                buffers.staging.as_slice()
            };
            let outcome = Delivery {
                output: &mut output,
                pending: buffers.pending,
                pending_end: buffers.pending_end,
                served: buffers.served,
                allow_pending: buffers.allow_pending,
            }
            .encode(encoder, attached, block, block_operation);
            if let Err(error) = outcome {
                self.phase = Phase::Failed;
                return Err(error);
            }
            consumed = consumed.saturating_add(take);
            buffers.staging.clear();
            self.phase = if block_operation == Operation::Finish {
                Phase::Finished
            } else {
                Phase::Open
            };
        };
        Ok(Progress {
            consumed,
            produced: output.produced,
            status,
        })
    }

    /// Reopens the stream after `take` bytes were staged, if any were.
    #[inline]
    const fn note_staged(&mut self, take: usize) {
        if take != 0 {
            self.phase = Phase::Open;
        }
    }
}

/// The encoder a call runs and the shared dictionary attached to it.
pub(super) struct Coder<'a> {
    pub(super) encoder: &'a mut Encoder,
    pub(super) attached: Option<&'a SharedContextInner>,
}

/// The input of one call and what the call asks for.
#[derive(Clone, Copy)]
pub(super) struct Call<'a> {
    pub(super) input: &'a [u8],
    pub(super) operation: Operation,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_output_is_delivered_once_and_empty_destinations_preserve_it() {
        let mut staging = Vec::new();
        let mut pending = b"0123456789stale padding".to_vec();
        let initialized_len = pending.len();
        let mut pending_end = 10;
        let mut served = 0;
        let mut buffers = Buffers {
            staging: &mut staging,
            pending: &mut pending,
            pending_end: &mut pending_end,
            served: &mut served,
            allow_pending: true,
        };
        assert!(!buffers.drain(&mut Output::new(Destination::Slice(&mut []))));
        assert_eq!(*buffers.served, 0);
        for (expected, drained) in [(b"0123".as_slice(), false), (b"4567", false), (b"89", true)] {
            let mut bytes = [0; 4];
            let mut output = Output::new(Destination::Slice(&mut bytes));
            assert_eq!(buffers.drain(&mut output), drained);
            assert_eq!(output.produced, expected.len());
            assert_eq!(&bytes[..expected.len()], expected);
        }
        assert_eq!(buffers.pending.len(), initialized_len);
        assert_eq!(*buffers.pending_end, 0);
        assert_eq!(*buffers.served, 0);
        assert!(buffers.drain(&mut Output::new(Destination::Slice(&mut []))));
    }
}
