// SPDX-License-Identifier: MIT
//! Prefix-code construction and serialisation for the fast encoders.
//!
//! Ported from `c/enc/entropy_encode.c` and `c/enc/brotli_bit_stream.c` of the
//! pinned reference (`google/brotli` v1.2.0, commit `028fb5a`, MIT licence).
//! Tie-breaking, sort order and the RLE representation of code lengths are all
//! observable in the bitstream, so this module reproduces them exactly.

use alloc::vec::Vec;

use super::tables::{REVERSE_LUT, SHELL_GAPS};
use crate::cast::{i32_to_usize, u32_to_usize, usize_low_i16, usize_low_u16};
use crate::ix;

/// Number of nodes a Huffman build over `n` symbols needs.
pub(crate) const fn tree_capacity(symbols: usize) -> usize {
    symbols.saturating_mul(2).saturating_add(1)
}

/// Returns node scratch for a build over `leaves` used symbols.
///
/// The pool only ever grows: a build over more leaves than any earlier one
/// extends it, and everything else reuses what is there. Nothing is cleared,
/// because every build writes each node it reads. Sizing by the used symbols
/// rather than the alphabet keeps a cold encoder from zeroing the full
/// command-alphabet pool for a block that uses a few dozen symbols.
fn nodes_for(tree: &mut Vec<HuffmanNode>, leaves: usize) -> &mut [HuffmanNode] {
    let needed = tree_capacity(leaves);
    if tree.len() < needed {
        tree.resize(needed, HuffmanNode::default());
    }
    tree
}

/// One node of an in-construction Huffman tree.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct HuffmanNode {
    total_count: u32,
    index_left: i16,
    index_right_or_value: i16,
}

impl HuffmanNode {
    /// Node used to terminate the leaf and parent runs during merging.
    const SENTINEL: Self = Self {
        total_count: u32::MAX,
        index_left: -1,
        index_right_or_value: -1,
    };

    /// Creates a leaf holding `count` occurrences of symbol `value`.
    const fn leaf(count: u32, value: i16) -> Self {
        Self {
            total_count: count,
            index_left: -1,
            index_right_or_value: value,
        }
    }
}

impl Default for HuffmanNode {
    fn default() -> Self {
        Self::SENTINEL
    }
}

/// Assigns bit depths by walking the finished tree from node `root`.
///
/// Returns `false` when some symbol would need more than `max_depth` bits, in
/// which case the caller raises the fake minimum count and rebuilds.
fn set_depth(root: usize, pool: &[HuffmanNode], depth: &mut [u8], max_depth: i32) -> bool {
    let mut stack = [-1i32; 16];
    let mut level = 0i32;
    let mut p = root;
    loop {
        let node = ix::at(pool, p);
        if node.index_left >= 0 {
            level = level.saturating_add(1);
            if level > max_depth {
                return false;
            }
            if let Some(slot) = stack.get_mut(i32_to_usize(level)) {
                *slot = i32::from(node.index_right_or_value);
            }
            p = i32_to_usize(i32::from(node.index_left));
            continue;
        }
        if let Some(slot) = depth.get_mut(i32_to_usize(i32::from(node.index_right_or_value))) {
            // `level` is between 0 and `max_depth`, at most 15; keep its low byte.
            let [low, ..] = level.to_le_bytes();
            *slot = low;
        }
        // An entry past the stack counts as empty, so the walk always ends.
        while level >= 0
            && stack
                .get(i32_to_usize(level))
                .is_none_or(|&entry| entry == -1)
        {
            level = level.saturating_sub(1);
        }
        let Some(slot) = stack.get_mut(i32_to_usize(level)).filter(|_| level >= 0) else {
            return true;
        };
        p = i32_to_usize(*slot);
        *slot = -1;
    }
}

/// Orders the leaves least popular first.
///
/// With `TIE_BY_VALUE` the reference breaks ties by descending symbol index;
/// the fast literal builder compares counts only.
#[inline]
fn precedes<const TIE_BY_VALUE: bool>(v0: HuffmanNode, v1: HuffmanNode) -> bool {
    if TIE_BY_VALUE && v0.total_count == v1.total_count {
        return v0.index_right_or_value > v1.index_right_or_value;
    }
    v0.total_count < v1.total_count
}

/// Leaf counts below this are sorted by insertion rather than shell sort.
const INSERTION_SORT_LIMIT: usize = 13;

/// Input-size optimised shell sort (`SortHuffmanTreeItems`).
fn sort_items<const TIE_BY_VALUE: bool>(items: &mut [HuffmanNode], n: usize) {
    let items = ix::head_mut(items, n);
    if n < INSERTION_SORT_LIMIT {
        for i in 1..items.len() {
            insert_with_gap::<TIE_BY_VALUE>(items, i, 1);
        }
        return;
    }
    let first_gap = if n < 57 { 2 } else { 0 };
    for &gap in ix::tail(&SHELL_GAPS, first_gap) {
        for i in gap..items.len() {
            insert_with_gap::<TIE_BY_VALUE>(items, i, gap);
        }
    }
}

/// Moves `items[i]` back in steps of `gap` past every entry it precedes.
#[inline]
fn insert_with_gap<const TIE_BY_VALUE: bool>(items: &mut [HuffmanNode], i: usize, gap: usize) {
    let tmp = ix::at(items, i);
    let mut j = i;
    while let Some(back) = j.checked_sub(gap) {
        let entry = ix::at(items, back);
        if !precedes::<TIE_BY_VALUE>(tmp, entry) {
            break;
        }
        ix::set(items, j, entry);
        j = back;
    }
    ix::set(items, j, tmp);
}

/// Counts below this have a bucket of their own in `sort_leaves`.
///
/// 64 rather than 128 cut 0.4% more instructions from 1 KiB inputs at
/// quality 5 and 0.2% fewer from 128 KiB of `mapsdatazrh`.
const EXACT_COUNT_BUCKETS: usize = 64;

/// Buckets `sort_leaves` uses: the exact ones, then one per power of two up
/// to `u32::MAX`.
const COUNT_BUCKETS: usize =
    EXACT_COUNT_BUCKETS + 32 - u32_to_usize(EXACT_COUNT_BUCKETS.trailing_zeros());

/// Returns the bucket of a leaf with `count` occurrences.
const fn count_bucket(count: u32) -> usize {
    if u32_to_usize(count) < EXACT_COUNT_BUCKETS {
        u32_to_usize(count)
    } else {
        let log2 = match count.checked_ilog2() {
            Some(log2) => log2,
            None => 0,
        };
        EXACT_COUNT_BUCKETS.saturating_add(u32_to_usize(
            log2.saturating_sub(EXACT_COUNT_BUCKETS.trailing_zeros()),
        ))
    }
}

/// Writes a leaf for each used symbol of `data[..length]`, with counts raised
/// to `count_limit`, to the start of `tree`, least popular first, and returns
/// the nodes and the number of leaves.
///
/// The order is the one the reference's `SortHuffmanTreeItems` gives leaves
/// listed by descending symbol, and it is total: by count, then by
/// descending symbol. So a bucket sort reaches it as well. Leaves are
/// counted per bucket, each bucket's start found from the counts, and the
/// leaves placed by descending symbol, which orders a bucket holding one
/// count. Only the power-of-two buckets are sorted afterwards. One array
/// serves as start and cursor: once the leaves are placed, a bucket ends where
/// the next one starts. Too few leaves to fill the buckets' cost are sorted
/// by insertion, as the reference does.
fn sort_leaves<'a>(
    data: &[u32],
    length: usize,
    count_limit: u32,
    tree: &'a mut Vec<HuffmanNode>,
) -> (&'a mut [HuffmanNode], usize) {
    let data = ix::head(data, length);
    let mut rank = [0u16; COUNT_BUCKETS];
    super::scan::for_each_nonzero_u32(data, |_, count| {
        if let Some(size) = rank.get_mut(count_bucket(count.max(count_limit))) {
            *size = size.saturating_add(1);
        }
    });
    let n = rank
        .iter()
        .map(|&size| usize::from(size))
        .fold(0, usize::saturating_add);
    let tree = nodes_for(tree, n);

    if n < INSERTION_SORT_LIMIT {
        let mut k = 0usize;
        super::scan::for_each_nonzero_u32_rev(data, |i, count| {
            ix::set(
                tree,
                k,
                HuffmanNode::leaf(count.max(count_limit), usize_low_i16(i)),
            );
            k = k.saturating_add(1);
        });
        sort_items::<true>(tree, n);
        return (tree, n);
    }

    // At most 704 leaves, so the starts fit u16.
    let mut start = 0u16;
    for r in &mut rank {
        let size = *r;
        *r = start;
        start = start.saturating_add(size);
    }
    super::scan::for_each_nonzero_u32_rev(data, |i, count| {
        let count = count.max(count_limit);
        if let Some(slot) = rank.get_mut(count_bucket(count)) {
            ix::set(
                tree,
                usize::from(*slot),
                HuffmanNode::leaf(count, usize_low_i16(i)),
            );
            *slot = slot.saturating_add(1);
        }
    });
    // Each bucket ends where the next one starts.
    let bounds = rank.iter().zip(rank.iter().skip(1));
    for (&start, &end) in bounds.skip(EXACT_COUNT_BUCKETS - 1) {
        let (start, end) = (usize::from(start), usize::from(end));
        if end.saturating_sub(start) > 1 {
            sort_items::<true>(ix::sub_mut(tree, start..end), end.saturating_sub(start));
        }
    }
    (tree, n)
}

/// Merges the sorted leaves in `tree[..n]` into a complete Huffman tree.
///
/// Returns the index of the root node.
fn merge_nodes(tree: &mut [HuffmanNode], n: usize) -> usize {
    ix::set(tree, n, HuffmanNode::SENTINEL);
    ix::set(tree, n.saturating_add(1), HuffmanNode::SENTINEL);

    let mut i = 0usize;
    let mut j = n.saturating_add(1);
    for k in (1..n).rev() {
        let (left, left_count) = take_lighter(tree, &mut i, &mut j);
        let (right, right_count) = take_lighter(tree, &mut i, &mut j);
        let parent = n.saturating_mul(2).saturating_sub(k);
        ix::set(
            tree,
            parent,
            HuffmanNode {
                // Wrapping matches the reference, which relies on unsigned
                // wraparound for histograms that saturate a 32-bit counter.
                total_count: left_count.wrapping_add(right_count),
                // Node indices stay below 2 * 704 + 1, so they fit i16.
                index_left: usize_low_i16(left),
                index_right_or_value: usize_low_i16(right),
            },
        );
        ix::set(tree, parent.saturating_add(1), HuffmanNode::SENTINEL);
    }
    n.saturating_mul(2).saturating_sub(1)
}

/// Takes the lighter of the next leaf `tree[*i]` and the next parent
/// `tree[*j]`, preferring the leaf on a tie, and advances past it; returns
/// its index and count.
#[inline]
fn take_lighter(tree: &[HuffmanNode], i: &mut usize, j: &mut usize) -> (usize, u32) {
    let leaf_count = ix::at(tree, *i).total_count;
    let parent_count = ix::at(tree, *j).total_count;
    if leaf_count <= parent_count {
        let index = *i;
        *i = index.saturating_add(1);
        (index, leaf_count)
    } else {
        let index = *j;
        *j = index.saturating_add(1);
        (index, parent_count)
    }
}

/// Builds a depth-limited Huffman code over `data[..length]`.
///
/// `tree` is node scratch that grows to fit the used symbols; `depth` must
/// hold at least `length` entries.
pub(crate) fn create_huffman_tree(
    data: &[u32],
    length: usize,
    tree_limit: i32,
    tree: &mut Vec<HuffmanNode>,
    depth: &mut [u8],
) {
    let mut count_limit: u32 = 1;
    loop {
        let (nodes, n) = sort_leaves(data, length, count_limit, tree);
        if n == 1 {
            let value = nodes.first().map_or(-1, |node| node.index_right_or_value);
            ix::set(depth, i32_to_usize(i32::from(value)), 1);
            return;
        }

        let root = merge_nodes(nodes, n);
        if set_depth(root, nodes, depth, tree_limit) {
            return;
        }
        count_limit = count_limit.wrapping_mul(2);
    }
}

/// Reverses the low `num_bits` bits of `bits`.
fn reverse_bits(num_bits: usize, bits: u16) -> u16 {
    let mut bits = bits;
    let mut retval = usize::from(ix::at(&REVERSE_LUT, usize::from(bits & 0x0F)));
    let mut i = 4;
    while i < num_bits {
        retval <<= 4;
        bits >>= 4;
        retval |= usize::from(ix::at(&REVERSE_LUT, usize::from(bits & 0x0F)));
        i = i.saturating_add(4);
    }
    // At most 16 reversed bits remain after the shift, as in C's `uint16_t`.
    usize_low_u16(retval >> (num_bits.wrapping_neg() & 0x03))
}

/// Code lengths are below this.
const MAX_HUFFMAN_BITS: usize = 16;

/// Turns canonical bit depths into the bit patterns Brotli expects.
pub(crate) fn convert_bit_depths_to_symbols(depth: &[u8], len: usize, bits: &mut [u16]) {
    let depth = ix::head(depth, len);
    let mut bl_count = [0u16; MAX_HUFFMAN_BITS];
    let mut next_code = [0u16; MAX_HUFFMAN_BITS];
    let mut nonzero = [0u16; 704];
    let mut n = 0usize;
    super::scan::for_each_nonzero_u8(depth, |i, d| {
        if let Some(count) = bl_count.get_mut(usize::from(d) & 15) {
            *count = count.wrapping_add(1);
        }
        if let Some(slot) = nonzero.get_mut(n) {
            // Symbol indices are below 704.
            *slot = usize_low_u16(i);
        }
        n = n.saturating_add(1);
    });
    bl_count[0] = 0;
    let mut code = 0u16;
    for (next, &count) in next_code.iter_mut().skip(1).zip(&bl_count) {
        // C's `uint16_t` arithmetic.
        code = code.wrapping_add(count) << 1;
        *next = code;
    }
    if n <= nonzero.len() {
        for &i in ix::head(&nonzero, n) {
            let i = usize::from(i);
            assign_code(bits, &mut next_code, i, usize::from(ix::at(depth, i)) & 15);
        }
        return;
    }
    for (i, &d) in depth.iter().enumerate() {
        if d != 0 {
            assign_code(bits, &mut next_code, i, usize::from(d));
        }
    }
}

/// Gives symbol `i` of depth `d` the next code of that depth.
#[inline]
fn assign_code(bits: &mut [u16], next_code: &mut [u16; MAX_HUFFMAN_BITS], i: usize, d: usize) {
    ix::set(bits, i, reverse_bits(d, ix::at(next_code, d)));
    if let Some(next) = next_code.get_mut(d) {
        *next = next.wrapping_add(1);
    }
}

mod store;
pub(crate) use store::{Alphabet, CodeTables, build_and_store_huffman_tree};

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests;
