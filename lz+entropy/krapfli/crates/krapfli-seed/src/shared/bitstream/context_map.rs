// SPDX-License-Identifier: MIT
//! Context maps: the move-to-front transform, run-length coding of zeros,
//! and the trivial map (`EncodeContextMap` and `StoreTrivialContextMap` in
//! `c/enc/brotli_bit_stream.c` of the pinned reference).

use alloc::vec::Vec;

use super::super::bits::BitWriter;
use super::super::fast_log::log2_floor_non_zero;
use super::super::huffman::{Alphabet, CodeTables, HuffmanNode, build_and_store_huffman_tree};
use super::{CONTEXT_MAP_SYMBOL_BITS, MAX_CONTEXT_MAP_SYMBOLS, increment, store_var_len_uint8};
use crate::cast::{low_u8, u32_to_usize, usize_low_u32, usize_to_u64};
use crate::ix;

/// Returns the index of `value` in `v`, or its length when absent.
pub(super) fn index_of(v: &[u8], value: u8) -> usize {
    v.iter()
        .position(|&entry| entry == value)
        .unwrap_or(v.len())
}

/// Moves `v[index]` to the front, shifting everything before it up.
pub(super) fn move_to_front(v: &mut [u8], index: usize) {
    if let Some(prefix) = v.get_mut(..=index) {
        #[allow(
            clippy::disallowed_methods,
            reason = "the prefix holds `index + 1` elements, so a rotation by one cannot panic"
        )]
        prefix.rotate_right(1);
    }
}

/// Recodes a context map so that recently used indices become small.
///
/// Mirrors `MoveToFrontTransform`.
pub(super) fn move_to_front_transform(input: &[u32], output: &mut Vec<u32>) {
    output.clear();
    if input.is_empty() {
        return;
    }
    let max_value = input.iter().copied().max().unwrap_or(0);
    // Indices below 256 and context-map values below 256 fit a byte; the
    // MTF position is below 256 too, so it fits u32.
    let mut values = core::array::from_fn::<_, 256, _>(low_u8);
    let mtf = ix::head_mut(&mut values, u32_to_usize(max_value).saturating_add(1));
    for &value in input {
        let index = index_of(mtf, low_u8(u32_to_usize(value)));
        output.push(usize_low_u32(index));
        move_to_front(mtf, index);
    }
}

/// Replaces runs of zeros with run-length prefix codes.
///
/// Mirrors `RunLengthCodeZeros`. The low nine bits of an output word are the
/// symbol and the rest are its extra bits. Returns the number of symbols
/// produced and the run-length prefix actually used.
pub(super) fn run_length_code_zeros(v: &mut Vec<u32>, max_run_length_prefix: u32) -> (usize, u32) {
    let in_size = v.len();
    let max_reps = longest_zero_run(v);
    let max_prefix = if max_reps > 0 {
        log2_floor_non_zero(u32_to_usize(max_reps))
    } else {
        0
    };
    let max_prefix = max_prefix.min(max_run_length_prefix);

    // Compacts in place: `out_size` never passes `index`.
    let mut out_size = 0usize;
    let mut index = 0usize;
    while index < in_size {
        let value = ix::at(v, index);
        if value != 0 {
            ix::set(v, out_size, value.saturating_add(max_prefix));
            index = index.saturating_add(1);
            out_size = out_size.saturating_add(1);
            continue;
        }
        let run = ix::tail(v, index)
            .iter()
            .take_while(|&&entry| entry == 0)
            .count();
        index = index.saturating_add(run);
        // A run is no longer than the context map, which has far fewer than
        // 2^32 entries.
        out_size = store_zero_run(v, out_size, usize_low_u32(run), max_prefix);
    }
    v.truncate(out_size);
    (out_size, max_prefix)
}

/// The length of the longest run of zeros in `v`.
pub(super) fn longest_zero_run(v: &[u32]) -> u32 {
    let mut longest = 0u32;
    let mut reps = 0u32;
    for &value in v {
        if value == 0 {
            reps = reps.saturating_add(1);
            longest = longest.max(reps);
        } else {
            reps = 0;
        }
    }
    longest
}

/// Writes the run-length symbols for `reps` zeros at `v[out_size..]`;
/// returns the new output length.
pub(super) fn store_zero_run(
    v: &mut [u32],
    mut out_size: usize,
    mut reps: u32,
    max_prefix: u32,
) -> usize {
    // `max_prefix` is at most 6, so these shifts and codes stay far below
    // 2^32, and a prefix symbol is below 2^CONTEXT_MAP_SYMBOL_BITS.
    let longest = (2u32 << max_prefix).saturating_sub(1);
    while reps != 0 {
        if reps < (2u32 << max_prefix) {
            let run_length_prefix = log2_floor_non_zero(u32_to_usize(reps));
            let extra_bits = reps.saturating_sub(1u32 << run_length_prefix);
            let symbol = run_length_prefix.saturating_add(extra_bits << CONTEXT_MAP_SYMBOL_BITS);
            ix::set(v, out_size, symbol);
            return out_size.saturating_add(1);
        }
        let extra_bits = (1u32 << max_prefix).saturating_sub(1);
        ix::set(
            v,
            out_size,
            max_prefix.saturating_add(extra_bits << CONTEXT_MAP_SYMBOL_BITS),
        );
        reps = reps.saturating_sub(longest);
        out_size = out_size.saturating_add(1);
    }
    out_size
}

/// Scratch buffers the context map encoder reuses.
pub(super) struct ContextMapArena {
    histogram: [u32; MAX_CONTEXT_MAP_SYMBOLS],
    depths: [u8; MAX_CONTEXT_MAP_SYMBOLS],
    bits: [u16; MAX_CONTEXT_MAP_SYMBOLS],
    rle_symbols: Vec<u32>,
}

impl ContextMapArena {
    /// Returns empty scratch space.
    pub(super) fn new() -> Self {
        Self {
            histogram: [0; MAX_CONTEXT_MAP_SYMBOLS],
            depths: [0; MAX_CONTEXT_MAP_SYMBOLS],
            bits: [0; MAX_CONTEXT_MAP_SYMBOLS],
            rle_symbols: Vec::new(),
        }
    }
}

/// A context map and the number of context bits per block type.
#[derive(Copy, Clone)]
pub(super) struct ContextMap<'a> {
    pub(super) map: &'a [u32],
    pub(super) bits: usize,
}

impl ContextMapArena {
    /// Writes `context` for `num_clusters` histograms: the trivial map when
    /// it is empty, else the run-length coded one.
    pub(super) fn store(
        &mut self,
        context: ContextMap<'_>,
        num_clusters: usize,
        tree: &mut Vec<HuffmanNode>,
        w: &mut BitWriter<'_>,
    ) {
        if context.map.is_empty() {
            store_trivial_context_map(self, num_clusters, context.bits, tree, w);
        } else {
            encode_context_map(self, context.map, num_clusters, tree, w);
        }
    }
}

/// Writes a context map (`EncodeContextMap`).
pub(super) fn encode_context_map(
    arena: &mut ContextMapArena,
    context_map: &[u32],
    num_clusters: usize,
    tree: &mut Vec<HuffmanNode>,
    w: &mut BitWriter<'_>,
) {
    store_var_len_uint8(num_clusters.saturating_sub(1), w);
    if num_clusters == 1 {
        return;
    }

    move_to_front_transform(context_map, &mut arena.rle_symbols);
    let (num_rle_symbols, max_run_length_prefix) = run_length_code_zeros(&mut arena.rle_symbols, 6);
    arena.histogram.fill(0);
    let symbol_mask = (1u32 << CONTEXT_MAP_SYMBOL_BITS) - 1;
    for &symbol in &arena.rle_symbols {
        increment(&mut arena.histogram, u32_to_usize(symbol & symbol_mask));
    }

    let use_rle = max_run_length_prefix > 0;
    w.write(1, u64::from(use_rle));
    if use_rle {
        w.write(4, u64::from(max_run_length_prefix.saturating_sub(1)));
    }
    let alphabet = num_clusters.saturating_add(u32_to_usize(max_run_length_prefix));
    build_and_store_huffman_tree(
        &arena.histogram,
        Alphabet {
            histogram_length: alphabet,
            alphabet_size: alphabet,
        },
        tree,
        CodeTables {
            depth: &mut arena.depths,
            bits: &mut arena.bits,
        },
        w,
    );
    for &rle_symbol in arena.rle_symbols.iter().take(num_rle_symbols) {
        let symbol = rle_symbol & symbol_mask;
        let extra = rle_symbol >> CONTEXT_MAP_SYMBOL_BITS;
        w.write(
            u32::from(ix::at(&arena.depths, u32_to_usize(symbol))),
            u64::from(ix::at(&arena.bits, u32_to_usize(symbol))),
        );
        if symbol > 0 && symbol <= max_run_length_prefix {
            w.write(symbol, u64::from(extra));
        }
    }
    // Inverse move-to-front is always used.
    w.write(1, 1);
}

/// Writes the context map that gives every block type its own histogram.
///
/// Mirrors `StoreTrivialContextMap`.
pub(super) fn store_trivial_context_map(
    arena: &mut ContextMapArena,
    num_types: usize,
    context_bits: usize,
    tree: &mut Vec<HuffmanNode>,
    w: &mut BitWriter<'_>,
) {
    store_var_len_uint8(num_types.saturating_sub(1), w);
    if num_types <= 1 {
        return;
    }
    let repeat_code = context_bits.saturating_sub(1);
    // `repeat_code` is a bit count below 64, and `1 << repeat_code` is at
    // least 1.
    let repeat_bits = (1usize << repeat_code).wrapping_sub(1);
    let alphabet_size = num_types.saturating_add(repeat_code);
    ix::head_mut(&mut arena.histogram, alphabet_size).fill(0);
    w.write(1, 1);
    w.write(4, usize_to_u64(repeat_code.saturating_sub(1)));
    // At most 256 block types.
    ix::set(&mut arena.histogram, repeat_code, usize_low_u32(num_types));
    arena.histogram[0] = 1;
    // `num_types > 1`, so `context_bits < alphabet_size`.
    ix::sub_mut(&mut arena.histogram, context_bits..alphabet_size).fill(1);
    build_and_store_huffman_tree(
        &arena.histogram,
        Alphabet {
            histogram_length: alphabet_size,
            alphabet_size,
        },
        tree,
        CodeTables {
            depth: &mut arena.depths,
            bits: &mut arena.bits,
        },
        w,
    );
    for index in 0..num_types {
        let code = if index == 0 {
            0
        } else {
            index.saturating_add(context_bits).saturating_sub(1)
        };
        w.write(
            u32::from(ix::at(&arena.depths, code)),
            u64::from(ix::at(&arena.bits, code)),
        );
        w.write(
            u32::from(ix::at(&arena.depths, repeat_code)),
            u64::from(ix::at(&arena.bits, repeat_code)),
        );
        w.write(usize_low_u32(repeat_code), usize_to_u64(repeat_bits));
    }
    w.write(1, 1);
}
