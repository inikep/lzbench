// SPDX-License-Identifier: MIT
//! The symbol streams of a compressed meta-block (`BlockEncoder` in
//! `c/enc/block_encoder_inc.h` of the pinned reference).

use alloc::vec::Vec;

use super::super::bits::BitWriter;
use super::super::block_split::BlockSplit;
use super::super::command::Command;
use super::super::constants::{NUM_COMMAND_SYMBOLS, NUM_LITERAL_SYMBOLS};
use super::super::format::ContextMode;
use super::super::huffman::{Alphabet, CodeTables, HuffmanNode, build_and_store_huffman_tree};
use super::super::metablock::MetaBlockSplit;
use super::context_map::ContextMap;
use super::{BlockSplitCode, build_and_store_block_split_code};
use crate::cast::u32_to_usize;
use crate::ix;

/// Writes the symbols of one stream, switching prefix codes at block borders.
///
/// Mirrors `BlockEncoder`.
pub(super) struct BlockEncoder<'a> {
    histogram_length: usize,
    block_types: &'a [u8],
    block_lengths: &'a [u32],
    split_code: BlockSplitCode,
    block_ix: usize,
    block_len: usize,
    entropy_ix: usize,
    depths: &'a mut Vec<u8>,
    bits: &'a mut Vec<u16>,
}

impl<'a> BlockEncoder<'a> {
    /// Creates an encoder for the stream `split` describes.
    pub(super) fn new(
        histogram_length: usize,
        split: &'a BlockSplit,
        depths: &'a mut Vec<u8>,
        bits: &'a mut Vec<u16>,
    ) -> Self {
        Self {
            histogram_length,
            block_types: &split.types,
            block_lengths: &split.lengths,
            split_code: BlockSplitCode::new(),
            block_ix: 0,
            block_len: if split.num_blocks == 0 {
                0
            } else {
                u32_to_usize(ix::at(&split.lengths, 0))
            },
            entropy_ix: 0,
            depths,
            bits,
        }
    }

    /// Builds and writes the code that describes this stream's block switches.
    pub(super) fn build_and_store_block_switch_codes(
        &mut self,
        split: &BlockSplit,
        tree: &mut Vec<HuffmanNode>,
        w: &mut BitWriter<'_>,
    ) {
        build_and_store_block_split_code(split, tree, &mut self.split_code, w);
    }

    /// Builds and writes one prefix code per histogram.
    ///
    /// Mirrors `BuildAndStoreEntropyCodes`.
    pub(super) fn build_and_store_entropy_codes<const N: usize>(
        &mut self,
        histograms: &[super::super::histogram::Histogram<N>],
        alphabet_size: usize,
        tree: &mut Vec<HuffmanNode>,
        w: &mut BitWriter<'_>,
    ) {
        let table_size = histograms.len().saturating_mul(self.histogram_length);
        self.depths.clear();
        self.depths.resize(table_size, 0);
        self.bits.clear();
        self.bits.resize(table_size, 0);
        for (index, histogram) in histograms.iter().enumerate() {
            let offset = index.saturating_mul(self.histogram_length);
            build_and_store_huffman_tree(
                &histogram.data,
                Alphabet {
                    histogram_length: self.histogram_length,
                    alphabet_size,
                },
                tree,
                CodeTables {
                    depth: ix::tail_mut(self.depths, offset),
                    bits: ix::tail_mut(self.bits, offset),
                },
                w,
            );
        }
    }

    /// Opens the next block when the current one has run out.
    pub(super) fn advance_block<F: FnOnce(u8) -> usize>(
        &mut self,
        entropy_ix: F,
        w: &mut BitWriter<'_>,
    ) {
        if self.block_len != 0 {
            return;
        }
        self.block_ix = self.block_ix.saturating_add(1);
        let block_len = ix::at(self.block_lengths, self.block_ix);
        let block_type = ix::at(self.block_types, self.block_ix);
        self.block_len = u32_to_usize(block_len);
        self.entropy_ix = entropy_ix(block_type);
        self.split_code
            .store_block_switch(block_len, block_type, false, w);
    }

    /// Writes one symbol with the current block's code (`StoreSymbol`).
    pub(super) fn store_symbol(&mut self, symbol: usize, w: &mut BitWriter<'_>) {
        let histogram_length = self.histogram_length;
        self.advance_block(
            |block_type| usize::from(block_type).saturating_mul(histogram_length),
            w,
        );
        self.block_len = self.block_len.saturating_sub(1);
        self.write_code(self.entropy_ix.saturating_add(symbol), w);
    }

    /// Writes the code word at `slot` of the code tables.
    #[inline]
    pub(super) fn write_code(&self, slot: usize, w: &mut BitWriter<'_>) {
        w.write(
            u32::from(ix::at(self.depths, slot)),
            u64::from(ix::at(self.bits, slot)),
        );
    }

    /// Writes one symbol in `context` (`StoreSymbolWithContext`).
    pub(super) fn store_symbol_with_context(
        &mut self,
        symbol: usize,
        context: usize,
        context_map: ContextMap<'_>,
        w: &mut BitWriter<'_>,
    ) {
        self.advance_block(|block_type| usize::from(block_type) << context_map.bits, w);
        self.block_len = self.block_len.saturating_sub(1);
        let histo_ix = u32_to_usize(ix::at(
            context_map.map,
            self.entropy_ix.saturating_add(context),
        ));
        let slot = histo_ix
            .saturating_mul(self.histogram_length)
            .saturating_add(symbol);
        self.write_code(slot, w);
    }
}

/// The three symbol streams of a meta-block.
pub(super) struct SymbolEncoders<'a> {
    pub(super) literal: BlockEncoder<'a>,
    pub(super) command: BlockEncoder<'a>,
    pub(super) distance: BlockEncoder<'a>,
}

/// The input the literals come from, with the position of the next one and
/// the two bytes before it.
pub(crate) struct LiteralSource<'a> {
    pub(crate) input: &'a [u8],
    pub(crate) mask: usize,
    pub(crate) pos: usize,
    pub(crate) prev_byte: u8,
    pub(crate) prev_byte2: u8,
    pub(crate) context_mode: ContextMode,
}

impl LiteralSource<'_> {
    /// The byte at `pos`, which then advances past it.
    #[inline]
    pub(super) fn next(&mut self) -> u8 {
        let literal = ix::at(self.input, self.pos & self.mask);
        self.pos = self.pos.saturating_add(1);
        literal
    }
}

impl SymbolEncoders<'_> {
    /// Builds and writes the prefix codes of all three streams.
    pub(super) fn build_and_store_entropy_codes(
        &mut self,
        mb: &MetaBlockSplit,
        num_distance_symbols: usize,
        tree: &mut Vec<HuffmanNode>,
        w: &mut BitWriter<'_>,
    ) {
        self.literal.build_and_store_entropy_codes(
            &mb.literal_histograms,
            NUM_LITERAL_SYMBOLS,
            tree,
            w,
        );
        self.command.build_and_store_entropy_codes(
            &mb.command_histograms,
            NUM_COMMAND_SYMBOLS,
            tree,
            w,
        );
        self.distance.build_and_store_entropy_codes(
            &mb.distance_histograms,
            num_distance_symbols,
            tree,
            w,
        );
    }

    /// Writes one command with its literals and distance; `maps` are the
    /// literal and distance context maps.
    #[inline]
    pub(super) fn store_command(
        &mut self,
        command: &Command,
        maps: (ContextMap<'_>, ContextMap<'_>),
        source: &mut LiteralSource<'_>,
        w: &mut BitWriter<'_>,
    ) {
        let (literal_map, distance_map) = maps;
        self.command
            .store_symbol(usize::from(command.cmd_prefix), w);
        let (nbits, bits) = command.extra_bits();
        w.write(nbits, bits);
        self.store_literals(command.insert_len, literal_map, source, w);
        source.pos = source.pos.saturating_add(u32_to_usize(command.copy_len()));
        if command.copy_len() == 0 {
            return;
        }
        // C's `size_t` arithmetic: the masked result is a ring position.
        source.prev_byte2 = ix::at(source.input, source.pos.wrapping_sub(2) & source.mask);
        source.prev_byte = ix::at(source.input, source.pos.wrapping_sub(1) & source.mask);
        if command.cmd_prefix < 128 {
            return;
        }
        let dist_code = usize::from(command.distance_code());
        if distance_map.map.is_empty() {
            self.distance.store_symbol(dist_code, w);
        } else {
            self.distance.store_symbol_with_context(
                dist_code,
                command.distance_context(),
                distance_map,
                w,
            );
        }
        w.write(command.distance_extra_bits(), u64::from(command.dist_extra));
    }

    /// Writes `count` literals from `source`.
    #[inline]
    pub(super) fn store_literals(
        &mut self,
        count: u32,
        literal_map: ContextMap<'_>,
        source: &mut LiteralSource<'_>,
        w: &mut BitWriter<'_>,
    ) {
        if literal_map.map.is_empty() {
            for _ in 0..count {
                let literal = source.next();
                self.literal.store_symbol(usize::from(literal), w);
            }
            return;
        }
        for _ in 0..count {
            let context = source
                .context_mode
                .context(source.prev_byte, source.prev_byte2);
            let literal = source.next();
            self.literal
                .store_symbol_with_context(usize::from(literal), context, literal_map, w);
            source.prev_byte2 = source.prev_byte;
            source.prev_byte = literal;
        }
    }
}
