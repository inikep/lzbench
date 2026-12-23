// SPDX-License-Identifier: MIT
//! Writing a meta-block into the bit stream.
//!
//! Ports `c/enc/brotli_bit_stream.c` and `c/enc/block_encoder_inc.h` of the
//! pinned reference (`google/brotli` v1.2.0, commit `028fb5a`): the compressed
//! meta-block header, the block-switch codes, the context maps, the prefix
//! codes and the symbols themselves.
//!
//! Everything here is bit layout defined by RFC 7932, plus the reference's
//! choices where the format leaves room: which prefix code form is used for a
//! small alphabet, how the context map is run-length coded, and how block
//! switches are encoded.

use alloc::vec::Vec;

use super::bits::{BitWriter, ByteBuffer};
use super::block_split::{BlockSplit, MAX_NUMBER_OF_BLOCK_TYPES};
use super::command::Command;
use super::constants::{NUM_COMMAND_SYMBOLS, NUM_LITERAL_SYMBOLS};
use super::distance::DistanceParams;
use super::fast_log::log2_floor_non_zero;
use super::format::{NUM_BLOCK_LEN_SYMBOLS, PREFIX_CODE_RANGES};
use super::huffman::{Alphabet, CodeTables, HuffmanNode, build_and_store_huffman_tree};
use super::metablock::{DISTANCE_CONTEXT_BITS, LITERAL_CONTEXT_BITS, MetaBlockSplit};
use super::ringbuffer::Window;
use crate::cast::{u32_to_usize, usize_to_u64};
use crate::ix;

mod block_encoder;
mod context_map;

pub(crate) use block_encoder::LiteralSource;
use block_encoder::{BlockEncoder, SymbolEncoders};
use context_map::{ContextMap, ContextMapArena};

/// Symbols a context map may use (`BROTLI_MAX_CONTEXT_MAP_SYMBOLS`).
const MAX_CONTEXT_MAP_SYMBOLS: usize = MAX_NUMBER_OF_BLOCK_TYPES + 16;

/// Block-type symbols a meta-block may use (`BROTLI_MAX_BLOCK_TYPE_SYMBOLS`).
const MAX_BLOCK_TYPE_SYMBOLS: usize = MAX_NUMBER_OF_BLOCK_TYPES + 2;

/// Bits a run-length symbol occupies in the packed context map.
const CONTEXT_MAP_SYMBOL_BITS: u32 = 9;

/// Returns the prefix code of a block length (`BlockLengthPrefixCode`).
fn block_length_prefix_code(len: u32) -> usize {
    let start: usize = if len >= 177 {
        if len >= 753 { 20 } else { 14 }
    } else if len >= 41 {
        7
    } else {
        0
    };
    // Steps past every following range that still starts at or below `len`.
    let later = ix::sub(
        &PREFIX_CODE_RANGES,
        start.saturating_add(1)..NUM_BLOCK_LEN_SYMBOLS,
    );
    start.saturating_add(
        later
            .iter()
            .take_while(|&&(offset, _)| len >= offset)
            .count(),
    )
}

/// Splits a block length into its prefix code and extra bits.
fn block_length_code(len: u32) -> (usize, u32, u32) {
    let code = block_length_prefix_code(len);
    let (offset, nbits) = ix::at(&PREFIX_CODE_RANGES, code);
    (code, nbits, len.saturating_sub(offset))
}

/// Writes a number between zero and 255 (`StoreVarLenUint8`).
fn store_var_len_uint8(n: usize, w: &mut BitWriter<'_>) {
    if n == 0 {
        w.write(1, 0);
        return;
    }
    let nbits = log2_floor_non_zero(n);
    w.write(1, 1);
    w.write(3, u64::from(nbits));
    w.write(nbits, usize_to_u64(n.saturating_sub(1usize << nbits)));
}

/// Splits a meta-block length into its nibble count and value (`BrotliEncodeMlen`).
fn encode_mlen(length: usize) -> (u64, u32, u64) {
    let lg = if length == 1 {
        1
    } else {
        log2_floor_non_zero(length.saturating_sub(1)).saturating_add(1)
    };
    let mnibbles = (if lg < 16 { 16 } else { lg.saturating_add(3) }) / 4;
    (
        u64::from(mnibbles.saturating_sub(4)),
        mnibbles.saturating_mul(4),
        usize_to_u64(length.saturating_sub(1)),
    )
}

/// Writes the header of a compressed meta-block.
///
/// Mirrors `StoreCompressedMetaBlockHeader`.
pub(crate) fn store_compressed_meta_block_header(
    is_final_block: bool,
    length: usize,
    w: &mut BitWriter<'_>,
) {
    w.write(1, u64::from(is_final_block));
    if is_final_block {
        w.write(1, 0);
    }
    let (nibblesbits, nlenbits, lenbits) = encode_mlen(length);
    w.write(2, nibblesbits);
    w.write(nlenbits, lenbits);
    if !is_final_block {
        w.write(1, 0);
    }
}

/// Writes the header of an uncompressed meta-block.
///
/// Mirrors `BrotliStoreUncompressedMetaBlockHeader`. An uncompressed
/// meta-block can never be the last one, so the caller appends an empty final
/// block after it.
fn store_uncompressed_meta_block_header<B: ByteBuffer + ?Sized>(
    length: usize,
    w: &mut BitWriter<'_, B>,
) {
    w.write(1, 0);
    let (nibblesbits, nlenbits, lenbits) = encode_mlen(length);
    w.write(2, nibblesbits);
    w.write(nlenbits, lenbits);
    w.write(1, 1);
}

/// Tracks the two most recent block types, to code the next one relatively.
///
/// Mirrors `BlockTypeCodeCalculator`.
#[derive(Copy, Clone, Debug)]
struct BlockTypeCodeCalculator {
    last_type: usize,
    second_last_type: usize,
}

impl BlockTypeCodeCalculator {
    /// Returns a calculator in the state the format assumes at a block start.
    const fn new() -> Self {
        Self {
            last_type: 1,
            second_last_type: 0,
        }
    }

    /// Returns the code for switching to `block_type`.
    fn next(&mut self, block_type: u8) -> usize {
        let block_type = usize::from(block_type);
        let type_code = if block_type == self.last_type.saturating_add(1) {
            1
        } else if block_type == self.second_last_type {
            0
        } else {
            block_type.saturating_add(2)
        };
        self.second_last_type = self.last_type;
        self.last_type = block_type;
        type_code
    }
}

/// Prefix codes for block types and block lengths (`BlockSplitCode`).
struct BlockSplitCode {
    calculator: BlockTypeCodeCalculator,
    type_depths: [u8; MAX_BLOCK_TYPE_SYMBOLS],
    type_bits: [u16; MAX_BLOCK_TYPE_SYMBOLS],
    length_depths: [u8; NUM_BLOCK_LEN_SYMBOLS],
    length_bits: [u16; NUM_BLOCK_LEN_SYMBOLS],
}

impl BlockSplitCode {
    /// Returns an unpopulated code.
    fn new() -> Self {
        Self {
            calculator: BlockTypeCodeCalculator::new(),
            type_depths: [0; MAX_BLOCK_TYPE_SYMBOLS],
            type_bits: [0; MAX_BLOCK_TYPE_SYMBOLS],
            length_depths: [0; NUM_BLOCK_LEN_SYMBOLS],
            length_bits: [0; NUM_BLOCK_LEN_SYMBOLS],
        }
    }

    /// Writes one block switch (`StoreBlockSwitch`).
    fn store_block_switch(
        &mut self,
        block_len: u32,
        block_type: u8,
        is_first_block: bool,
        w: &mut BitWriter<'_>,
    ) {
        let typecode = self.calculator.next(block_type);
        if !is_first_block {
            w.write(
                u32::from(ix::at(&self.type_depths, typecode)),
                u64::from(ix::at(&self.type_bits, typecode)),
            );
        }
        let (lencode, nextra, extra) = block_length_code(block_len);
        w.write(
            u32::from(ix::at(&self.length_depths, lencode)),
            u64::from(ix::at(&self.length_bits, lencode)),
        );
        w.write(nextra, u64::from(extra));
    }
}

/// Builds and writes the block-type and block-length codes of a split.
///
/// Mirrors `BuildAndStoreBlockSplitCode`.
fn build_and_store_block_split_code(
    split: &BlockSplit,
    tree: &mut Vec<HuffmanNode>,
    code: &mut BlockSplitCode,
    w: &mut BitWriter<'_>,
) {
    let num_types = split.num_types;
    let mut type_histo = [0u32; MAX_BLOCK_TYPE_SYMBOLS];
    let mut length_histo = [0u32; NUM_BLOCK_LEN_SYMBOLS];
    let mut calculator = BlockTypeCodeCalculator::new();
    let types = ix::head(&split.types, split.num_blocks);
    let lengths = ix::head(&split.lengths, split.num_blocks);
    for (index, (&block_type, &length)) in types.iter().zip(lengths).enumerate() {
        let type_code = calculator.next(block_type);
        if index != 0 {
            increment(&mut type_histo, type_code);
        }
        increment(&mut length_histo, block_length_prefix_code(length));
    }
    store_var_len_uint8(num_types.saturating_sub(1), w);
    if num_types > 1 {
        build_and_store_huffman_tree(
            &type_histo,
            Alphabet {
                histogram_length: num_types.saturating_add(2),
                alphabet_size: num_types.saturating_add(2),
            },
            tree,
            CodeTables {
                depth: &mut code.type_depths,
                bits: &mut code.type_bits,
            },
            w,
        );
        build_and_store_huffman_tree(
            &length_histo,
            Alphabet {
                histogram_length: NUM_BLOCK_LEN_SYMBOLS,
                alphabet_size: NUM_BLOCK_LEN_SYMBOLS,
            },
            tree,
            CodeTables {
                depth: &mut code.length_depths,
                bits: &mut code.length_bits,
            },
            w,
        );
        code.store_block_switch(ix::at(&split.lengths, 0), ix::at(&split.types, 0), true, w);
    }
}

/// Adds one to `histogram[index]`, ignoring an index past the end.
#[inline]
fn increment(histogram: &mut [u32], index: usize) {
    if let Some(count) = histogram.get_mut(index) {
        *count = count.saturating_add(1);
    }
}

/// One meta-block for [`MetaBlockWriter::store_meta_block`] to write.
pub(crate) struct MetaBlockToStore<'a> {
    /// The block's bytes, from its first position, and its two prior bytes.
    pub(crate) source: LiteralSource<'a>,
    /// Number of bytes in the block.
    pub(crate) length: usize,
    pub(crate) is_last: bool,
    /// The distance alphabet the commands were coded with.
    pub(crate) dist: &'a DistanceParams,
    pub(crate) commands: &'a [Command],
    pub(crate) mb: &'a MetaBlockSplit,
}

/// Scratch state the meta-block writer reuses between blocks.
/// Default construction defers allocation until a code needs its buffers.
#[derive(Default)]
pub(crate) struct MetaBlockWriter {
    tree: Vec<HuffmanNode>,
    arena: Option<ContextMapArena>,
    literal_depth: Vec<u8>,
    literal_bits: Vec<u16>,
    command_depth: Vec<u8>,
    command_bits: Vec<u16>,
    distance_depth: Vec<u8>,
    distance_bits: Vec<u16>,
}

impl MetaBlockWriter {
    /// Writes a meta-block with block splitting and context modelling.
    ///
    /// Mirrors `BrotliStoreMetaBlock`.
    pub(crate) fn store_meta_block(&mut self, block: MetaBlockToStore<'_>, w: &mut BitWriter<'_>) {
        let MetaBlockToStore {
            mut source,
            length,
            is_last,
            dist,
            commands,
            mb,
        } = block;
        let num_distance_symbols = u32_to_usize(dist.alphabet_size_max);
        let num_effective_distance_symbols = u32_to_usize(dist.alphabet_size_limit);

        store_compressed_meta_block_header(is_last, length, w);

        let Self {
            tree,
            arena,
            literal_depth,
            literal_bits,
            command_depth,
            command_bits,
            distance_depth,
            distance_bits,
        } = self;
        let mut encoders = SymbolEncoders {
            literal: BlockEncoder::new(
                NUM_LITERAL_SYMBOLS,
                &mb.literal_split,
                literal_depth,
                literal_bits,
            ),
            command: BlockEncoder::new(
                NUM_COMMAND_SYMBOLS,
                &mb.command_split,
                command_depth,
                command_bits,
            ),
            distance: BlockEncoder::new(
                num_effective_distance_symbols,
                &mb.distance_split,
                distance_depth,
                distance_bits,
            ),
        };

        encoders
            .literal
            .build_and_store_block_switch_codes(&mb.literal_split, tree, w);
        encoders
            .command
            .build_and_store_block_switch_codes(&mb.command_split, tree, w);
        encoders
            .distance
            .build_and_store_block_switch_codes(&mb.distance_split, tree, w);

        w.write(2, u64::from(dist.postfix_bits));
        w.write(4, u64::from(dist.num_direct >> dist.postfix_bits));
        for _ in 0..mb.literal_split.num_types {
            w.write(2, source.context_mode.code());
        }

        let arena = arena.get_or_insert_with(ContextMapArena::new);
        let literal_map = ContextMap {
            map: &mb.literal_context_map,
            bits: LITERAL_CONTEXT_BITS,
        };
        let distance_map = ContextMap {
            map: &mb.distance_context_map,
            bits: DISTANCE_CONTEXT_BITS,
        };
        arena.store(literal_map, mb.literal_histograms.len(), tree, w);
        arena.store(distance_map, mb.distance_histograms.len(), tree, w);

        encoders.build_and_store_entropy_codes(mb, num_distance_symbols, tree, w);

        for command in commands {
            encoders.store_command(command, (literal_map, distance_map), &mut source, w);
        }
        if is_last {
            w.jump_to_byte_boundary();
        }
    }
}

/// Writes the input verbatim as an uncompressed meta-block.
///
/// Mirrors `BrotliStoreUncompressedMetaBlock`. An uncompressed meta-block is
/// never final, so a final empty one is appended when the stream ends here.
/// The `len` bytes from `position` are copied out of `window`.
pub(crate) fn store_uncompressed_meta_block<B: ByteBuffer + ?Sized>(
    is_final_block: bool,
    window: Window<'_>,
    position: usize,
    len: usize,
    w: &mut BitWriter<'_, B>,
) {
    let Window { data: input, mask } = window;
    let mut masked_pos = position & mask;
    let mut len = len;
    store_uncompressed_meta_block_header(len, w);
    w.jump_to_byte_boundary();

    // `mask + 1` is the window size; a mask of every bit set means the caller
    // is handing over a flat buffer that cannot wrap.
    if let Some(window_size) = mask.checked_add(1)
        && masked_pos.saturating_add(len) > window_size
    {
        let head = window_size.saturating_sub(masked_pos);
        if let Some(slice) = input.get(masked_pos..masked_pos.saturating_add(head)) {
            w.write_bytes(slice);
        }
        len = len.saturating_sub(head);
        masked_pos = 0;
    }
    if let Some(slice) = input.get(masked_pos..masked_pos.saturating_add(len)) {
        w.write_bytes(slice);
    }
    w.prepare_storage();

    if is_final_block {
        w.write(1, 1);
        w.write(1, 1);
        w.jump_to_byte_boundary();
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests;
