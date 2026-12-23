// SPDX-License-Identifier: MIT
//! The streaming quality 10 and 11 encoder.
//!
//! Ports the quality-ten and quality-eleven arms of `EncodeData` and
//! `WriteMetaBlockInternal` from `c/enc/encode.c` of the pinned reference
//! (`google/brotli` v1.2.0, commit `028fb5a`).
//!
//! A retained kernel selected by `core::dispatch` hands a SIMD token to the
//! match search, and everything below it is monomorphised on that token. Which
//! quality runs, how deep it searches, how many times the splitter refines:
//! all of it was resolved before the encoder was built, so nothing about the
//! machine can reach a decision that shows up in the output.

mod compressibility;
#[cfg(test)]
mod tests;

use alloc::vec::Vec;

use crate::backend::Backend;

use self::compressibility::should_compress;
use super::h10::BinaryTreeMatcher;
use super::literal_cost::RingSpan;
use super::metablock::{MetaBlockBuilder, MetaBlockInput};
use super::params::{HqParams, HqQuality};
use super::zopfli::{
    ZopfliBlock, ZopfliOutput, ZopfliState, ZopfliWorkspace, create_hq_zopfli_backward_references,
    create_zopfli_backward_references,
};
use crate::cast::{low_u32, u32_to_usize, u64_low_usize, usize_low_u32, usize_to_u64};
use crate::compressor::core::rfc9841::context::SharedContextInner;
use crate::compressor::{BrotliCompressError, BrotliResult, CompressParams};
use crate::shared::bits::BitWriter;
use crate::shared::bitstream::{
    LiteralSource, MetaBlockToStore, MetaBlockWriter, store_uncompressed_meta_block,
};
use crate::shared::command::{Command, CommandExtension, extend_last_command};
use crate::shared::constants::{OUTPUT_RESERVE_CONST, OUTPUT_SLACK};
use crate::shared::distance::DistanceParams;
use crate::shared::format::ContextMode;
use crate::shared::metablock::{MetaBlockSplit, optimize_histograms};
use crate::shared::ringbuffer::{BlockSpan, RingBuffer, Window, wrap_position};

/// Streaming encoder for qualities ten and eleven.
///
/// `INDEPENDENT` selects the fragment-only kernels of an independent worker,
/// whose fragments must decode without the ones before them.
pub(crate) struct HqEncoder<const INDEPENDENT: bool = false> {
    /// The host-validated backend every block is dispatched to.
    backend: Backend,
    params: HqParams,
    ringbuffer: RingBuffer,
    matcher: BinaryTreeMatcher,
    is_prepared: bool,
    input_pos: u64,
    last_processed_pos: u64,
    last_flush_pos: u64,
    commands: Vec<Command>,
    references: ZopfliState,
    workspace: ZopfliWorkspace,
    builder: MetaBlockBuilder,
    metablock: MetaBlockSplit,
    saved_dist_cache: [i32; 4],
    prev_byte: u8,
    prev_byte2: u8,
    last_bytes: u16,
    last_bytes_bits: u32,
    is_last_block_emitted: bool,
    finished: bool,
    storage: Vec<u8>,
    writer: MetaBlockWriter,
    output_len: usize,
}

impl<const INDEPENDENT: bool> HqEncoder<INDEPENDENT> {
    /// Creates an encoder for `params`.
    ///
    /// Unlike the lower qualities, no size hint is taken: both qualities use
    /// the same matcher whatever the input size.
    ///
    /// # Errors
    ///
    /// Returns [`BrotliCompressError::UnsupportedQuality`] when the quality is
    /// outside the range this encoder implements.
    pub(crate) fn new(backend: Backend, params: &CompressParams) -> BrotliResult<Self> {
        let resolved = HqParams::new(params)?;
        let (last_bytes, last_bytes_bits) = resolved.window.header();
        let references = ZopfliState::default();
        Ok(Self {
            backend,
            params: resolved,
            ringbuffer: RingBuffer::new(resolved.rb_bits(), resolved.lgblock),
            matcher: BinaryTreeMatcher::new(resolved.lgwin),
            is_prepared: false,
            input_pos: 0,
            last_processed_pos: 0,
            last_flush_pos: 0,
            commands: Vec::new(),
            workspace: ZopfliWorkspace::new(u32_to_usize(resolved.dist.alphabet_size_limit)),
            builder: MetaBlockBuilder::default(),
            metablock: MetaBlockSplit::default(),
            saved_dist_cache: references.dist_cache,
            references,
            prev_byte: 0,
            prev_byte2: 0,
            last_bytes,
            last_bytes_bits,
            is_last_block_emitted: false,
            finished: false,
            storage: Vec::new(),
            writer: MetaBlockWriter::default(),
            output_len: 0,
        })
    }

    /// Returns the largest input this encoder accepts in one call.
    pub(crate) const fn block_size_limit(&self) -> usize {
        self.params.input_block_size()
    }

    /// Compresses one input block, consulting `attached` for matches.
    ///
    /// The attached context is passed per call rather than held, because it is
    /// the caller's and is only borrowed for the length of one compression.
    /// `None` is exactly [`HqEncoder::encode_block`].
    ///
    /// # Errors
    ///
    /// Returns [`BrotliCompressError::BufferOverflow`] when the scratch buffer
    /// proved too small, which would indicate a bug in the size bound.
    ///
    /// The caller never passes more than [`HqEncoder::block_size_limit`]
    /// bytes, and never calls again once the last block was encoded.
    pub(crate) fn encode_block_with(
        &mut self,
        input: &[u8],
        is_last: bool,
        attached: Option<&SharedContextInner>,
    ) -> BrotliResult<&[u8]> {
        self.copy_input_to_ring_buffer(input);
        self.encode_data(is_last, attached)?;
        match self.storage.get(..self.output_len) {
            Some(output) => Ok(output),
            None => Err(BrotliCompressError::BufferOverflow),
        }
    }

    /// Appends `input` to the window (`CopyInputToRingBuffer`).
    fn copy_input_to_ring_buffer(&mut self, input: &[u8]) {
        if input.is_empty() {
            return;
        }
        self.ringbuffer.write(input);
        self.input_pos = self.input_pos.saturating_add(usize_to_u64(input.len()));
        self.ringbuffer.clear_margin();
    }

    /// Marks the input as processed, reporting whether positions wrapped.
    fn update_last_processed_pos(&mut self) -> bool {
        let wrapped_last = wrap_position(self.last_processed_pos);
        let wrapped_input = wrap_position(self.input_pos);
        self.last_processed_pos = self.input_pos;
        wrapped_input < wrapped_last
    }

    /// Makes sure the scratch buffer can hold a meta-block of `size` bytes.
    fn reserve_storage(&mut self, size: usize) -> BrotliResult<()> {
        let Some(reserve) = size
            .checked_mul(2)
            .and_then(|doubled| doubled.checked_add(OUTPUT_RESERVE_CONST))
            .and_then(|reserve| reserve.checked_add(OUTPUT_SLACK))
        else {
            return Err(BrotliCompressError::BufferOverflow);
        };
        if self.storage.len() < reserve {
            // A fresh buffer, as `GetBrotliStorage` allocates: growing in place
            // would copy (and so keep resident) the whole previous buffer, and
            // the writer only reads bytes it wrote. Output still waiting in the
            // buffer is carried over; the rest is freed first.
            self.storage.truncate(self.output_len);
            self.storage.shrink_to_fit();
            let mut fresh = crate::checked::filled(0u8, reserve);
            if let Some(target) = fresh.get_mut(..self.storage.len()) {
                crate::checked::copy(target, &self.storage);
            }
            self.storage = fresh;
        }
        Ok(())
    }

    /// Seeds the scratch buffer with the bits carried from the last meta-block.
    fn seed_storage_with_the_partial_byte(&mut self) {
        if let Some(head) = self.storage.first_chunk_mut::<2>() {
            *head = self.last_bytes.to_le_bytes();
        }
    }

    /// Emits the two bits that close a stream that never had any input.
    fn emit_empty_stream(&mut self) -> BrotliResult<()> {
        self.reserve_storage(0)?;
        self.last_bytes |= 3u16 << self.last_bytes_bits;
        self.last_bytes_bits = self.last_bytes_bits.saturating_add(2);
        self.seed_storage_with_the_partial_byte();
        self.output_len = u32_to_usize(self.last_bytes_bits.saturating_add(7) >> 3);
        self.finished = true;
        Ok(())
    }

    /// Runs the Zopfli search over the unprocessed input.
    ///
    /// The retained backend is dispatched once here. As in the greedy scan, an
    /// attached prefix is a type-level choice: without one, every `gap`
    /// offset and prefix probe folds away.
    fn create_references(&mut self, span: BlockSpan, attached: Option<&SharedContextInner>) {
        let Self {
            backend,
            params,
            ringbuffer,
            matcher,
            workspace,
            references,
            commands,
            ..
        } = self;
        let block = ZopfliBlock {
            span: RingSpan {
                data: ringbuffer.buffer(),
                pos: u32_to_usize(span.position),
                mask: ringbuffer.mask(),
                len: u32_to_usize(span.bytes),
            },
            params,
            attached,
        };
        let out = ZopfliOutput {
            state: references,
            commands,
        };
        macro_rules! search {
            ($search:ident, $simd:ident, $prefix:literal) => {
                $search::<_, $prefix, INDEPENDENT>($simd, block, matcher, workspace, out)
            };
        }
        // krapfli-seed attaches no dictionary (`SharedContextInner` has no
        // values, so `attached` is always `None`): only the prefix-free
        // kernels are instantiated.
        crate::simd::dispatch!(backend, simd => match params.quality {
            HqQuality::Q10 => {
                search!(create_zopfli_backward_references, simd, false);
            }
            HqQuality::Q11 => {
                search!(create_hq_zopfli_backward_references, simd, false);
            }
        });
    }

    /// Processes the accumulated input, emitting a meta-block if one is due.
    ///
    /// Mirrors `EncodeData` for qualities ten and eleven.
    fn encode_data(
        &mut self,
        is_last: bool,
        attached: Option<&SharedContextInner>,
    ) -> BrotliResult<()> {
        self.output_len = 0;
        let delta = self.input_pos.saturating_sub(self.last_processed_pos);
        let mut span = BlockSpan {
            position: wrap_position(self.last_processed_pos),
            bytes: low_u32(delta),
        };

        if delta == 0
            && let Some(done) = self.finish_without_input(is_last)
        {
            return done;
        }
        if self.is_last_block_emitted {
            return Err(BrotliCompressError::BufferOverflow);
        }
        if is_last {
            self.is_last_block_emitted = true;
        }

        self.reserve_commands(u32_to_usize(span.bytes));
        self.prepare_matcher(
            u32_to_usize(span.position),
            u32_to_usize(span.bytes),
            is_last,
        );

        // The context mode is chosen over the whole pending meta-block, not
        // just this input block, and before any command is created.
        let context_mode = HqParams::choose_context_mode(
            self.ringbuffer.buffer(),
            u32_to_usize(wrap_position(self.last_flush_pos)),
            self.ringbuffer.mask(),
            u64_low_usize(self.input_pos.saturating_sub(self.last_flush_pos)),
        );

        self.extend_last_command(&mut span);
        self.create_references(span, attached);

        if !is_last && self.next_block_fits() {
            // Merge with the next input block instead.
            if self.update_last_processed_pos() {
                self.is_prepared = false;
            }
            return Ok(());
        }

        if self.references.last_insert_len > 0 {
            self.commands
                .push(Command::insert_only(self.references.last_insert_len));
            self.references.num_literals = self
                .references
                .num_literals
                .saturating_add(self.references.last_insert_len);
            self.references.last_insert_len = 0;
        }

        if !is_last && self.input_pos == self.last_flush_pos {
            return Ok(());
        }

        let metablock_size = u64_low_usize(self.input_pos.saturating_sub(self.last_flush_pos));
        self.reserve_storage(metablock_size)?;
        self.seed_storage_with_the_partial_byte();

        let position = self.write_meta_block(metablock_size, is_last, context_mode)?;
        self.finish_meta_block(position, is_last);
        Ok(())
    }

    /// Handles a call that brought no new input. Returns the result to give
    /// back when there is nothing to encode, or `None` when the pending input
    /// still has to be flushed as the last block.
    fn finish_without_input(&mut self, is_last: bool) -> Option<BrotliResult<()>> {
        if !self.ringbuffer.is_allocated() {
            if is_last {
                return Some(self.emit_empty_stream());
            }
            return Some(Ok(()));
        }
        if !is_last {
            return Some(Ok(()));
        }
        None
    }

    /// Makes room for the commands `bytes` more input can create.
    fn reserve_commands(&mut self, bytes: usize) {
        // Theoretical maximum of one command per two bytes, plus room to merge
        // the next block in without reallocating.
        let needed = self
            .commands
            .len()
            .saturating_add(bytes / 2)
            .saturating_add(1);
        if self.commands.capacity() < needed {
            // Exactly the reference's size: `reserve` would double instead.
            let additional = needed
                .saturating_add(bytes / 4)
                .saturating_add(16)
                .saturating_sub(self.commands.len());
            crate::checked::reserve_exact(&mut self.commands, additional);
        }
    }

    /// Grows the last command when its copy ran off the end of the previous
    /// block and continues into this one; that is cheaper than starting a new
    /// command.
    fn extend_last_command(&mut self, span: &mut BlockSpan) {
        if self.references.last_insert_len != 0 {
            return;
        }
        let Self {
            backend,
            params,
            ringbuffer,
            references,
            commands,
            last_processed_pos,
            ..
        } = self;
        let Some(command) = commands.last_mut() else {
            return;
        };
        let extension = CommandExtension {
            command,
            lgwin: params.lgwin,
            dist: &params.dist,
            last_distance: references.dist_cache[0],
            window: Window {
                data: ringbuffer.buffer(),
                mask: ringbuffer.mask(),
            },
            last_processed_pos: *last_processed_pos,
            span,
        };
        crate::simd::dispatch!(backend, simd => extend_last_command(simd, extension));
    }

    /// Whether the meta-block can wait for the next input block: it would
    /// still fit, and neither its literals nor its commands are at their cap.
    fn next_block_fits(&self) -> bool {
        let max_length = self.params.max_metablock_size();
        let max_literals = max_length / 8;
        let max_commands = max_length / 8;
        let processed_bytes = u64_low_usize(self.input_pos.saturating_sub(self.last_flush_pos));
        processed_bytes.saturating_add(self.params.input_block_size()) <= max_length
            && self.references.num_literals < max_literals
            && self.commands.len() < max_commands
    }

    /// Records a written meta-block ending at bit `position`: carries its
    /// partial last byte over and remembers the bytes before the next one.
    fn finish_meta_block(&mut self, position: usize, is_last: bool) {
        let complete = position >> 3;
        self.last_bytes = u16::from(self.storage.get(complete).copied().unwrap_or(0));
        self.last_bytes_bits = usize_low_u32(position & 7);
        self.last_flush_pos = self.input_pos;
        if self.update_last_processed_pos() {
            self.is_prepared = false;
        }
        let mask = self.ringbuffer.mask();
        let flushed = low_u32(self.last_flush_pos);
        let byte_before = |back: u32| {
            let position = u32_to_usize(flushed.wrapping_sub(back)) & mask;
            self.ringbuffer.buffer().get(position).copied().unwrap_or(0)
        };
        if self.last_flush_pos > 0 {
            self.prev_byte = byte_before(1);
        }
        if self.last_flush_pos > 1 {
            self.prev_byte2 = byte_before(2);
        }
        self.commands.clear();
        self.references.num_literals = 0;
        self.saved_dist_cache = self.references.dist_cache;
        self.output_len = complete;
        self.finished = is_last;
    }

    /// Sets the matcher up and hands it the block boundary positions.
    ///
    /// Mirrors `HasherSetup` and `InitOrStitchToPreviousBlock`: a stream whose
    /// first block is also its last is one-shot, and its forest is sized to
    /// the input rather than the window.
    fn prepare_matcher(&mut self, position: usize, input_size: usize, is_last: bool) {
        let Self {
            backend,
            ringbuffer,
            matcher,
            is_prepared,
            ..
        } = self;
        let data = ringbuffer.buffer();
        let mask = ringbuffer.mask();
        if !*is_prepared {
            matcher.prepare(position == 0 && is_last, input_size);
            *is_prepared = true;
        }
        crate::simd::dispatch!(backend, simd => {
            matcher.stitch_to_previous_block(simd, input_size, position, Window { data, mask });
        });
    }

    /// Writes one meta-block, returning the bit position after it.
    ///
    /// Mirrors `WriteMetaBlockInternal` for the high-quality builder.
    fn write_meta_block(
        &mut self,
        bytes: usize,
        is_last: bool,
        context_mode: ContextMode,
    ) -> BrotliResult<usize> {
        if bytes == 0 {
            let mut w = BitWriter::new(&mut self.storage, u32_to_usize(self.last_bytes_bits));
            // Write the ISLAST and ISEMPTY bits and stop.
            w.write(2, 3);
            w.align();
            return writer_position(&w);
        }

        let window = Window {
            data: self.ringbuffer.buffer(),
            mask: self.ringbuffer.mask(),
        };
        if !should_compress(
            window,
            self.last_flush_pos,
            bytes,
            self.references.num_literals,
            self.commands.len(),
        ) {
            self.references.dist_cache = self.saved_dist_cache;
            let wrapped_last_flush_pos = u32_to_usize(wrap_position(self.last_flush_pos));
            let mut w = BitWriter::new(&mut self.storage, u32_to_usize(self.last_bytes_bits));
            store_uncompressed_meta_block(is_last, window, wrapped_last_flush_pos, bytes, &mut w);
            return writer_position(&w);
        }

        self.write_compressed_meta_block(bytes, is_last, context_mode)
    }

    /// Builds and writes one compressed meta-block, falling back to storing
    /// the bytes as they are when compressing made them bigger. Returns the
    /// bit position after it.
    fn write_compressed_meta_block(
        &mut self,
        bytes: usize,
        is_last: bool,
        context_mode: ContextMode,
    ) -> BrotliResult<usize> {
        let wrapped_last_flush_pos = u32_to_usize(wrap_position(self.last_flush_pos));
        let Self {
            params,
            ringbuffer,
            commands,
            references,
            builder,
            saved_dist_cache,
            prev_byte,
            prev_byte2,
            last_bytes_bits,
            storage,
            writer,
            ..
        } = self;
        let data = ringbuffer.buffer();
        let mask = ringbuffer.mask();

        let mut w = BitWriter::new(storage, u32_to_usize(*last_bytes_bits));
        let saved_last_bytes = u16::from(w.byte(1)) << 8 | u16::from(w.byte(0));
        let saved_last_bytes_bits = u32_to_usize(*last_bytes_bits);

        // The builder re-tunes the distance alphabet for this block and
        // rewrites the commands' prefixes to match, so the writer has to be
        // handed the alphabet it settled on rather than the encoder's.
        let mut block_dist: DistanceParams = params.dist;
        let mb = &mut self.metablock;
        mb.clear();
        builder.build(
            &MetaBlockInput {
                backend: self.backend,
                params,
                data,
                pos: wrapped_last_flush_pos,
                mask,
                prev_byte: *prev_byte,
                prev_byte2: *prev_byte2,
                context_mode,
            },
            commands,
            &mut block_dist,
            mb,
        );
        optimize_histograms(u32_to_usize(block_dist.alphabet_size_limit), mb);
        let block = MetaBlockToStore {
            source: LiteralSource {
                input: data,
                mask,
                pos: wrapped_last_flush_pos,
                prev_byte: *prev_byte,
                prev_byte2: *prev_byte2,
                context_mode,
            },
            length: bytes,
            is_last,
            dist: &block_dist,
            commands,
            mb,
        };
        writer.store_meta_block(block, &mut w);

        if bytes.saturating_add(4) < (w.position() >> 3) {
            // Compressing made it bigger; store the bytes as they are.
            references.dist_cache = *saved_dist_cache;
            w.rewind(saved_last_bytes_bits);
            w.set_byte(0, saved_last_bytes.to_le_bytes()[0]);
            w.set_byte(1, saved_last_bytes.to_le_bytes()[1]);
            let window = Window { data, mask };
            store_uncompressed_meta_block(is_last, window, wrapped_last_flush_pos, bytes, &mut w);
        }
        writer_position(&w)
    }
}

/// Returns where `w` stopped, or an error when it ran out of room.
fn writer_position(w: &BitWriter<'_>) -> BrotliResult<usize> {
    let position = w.position();
    if w.overflowed() {
        return Err(BrotliCompressError::BufferOverflow);
    }
    Ok(position)
}
