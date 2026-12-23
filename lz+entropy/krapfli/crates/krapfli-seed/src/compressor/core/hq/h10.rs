// SPDX-License-Identifier: MIT
//! The binary-tree match finder qualities ten and eleven search with.
//!
//! Ports `hash_to_binary_tree_inc.h` (H10) and the `BackwardMatch`
//! representation of `c/enc/hash.h` from the pinned reference
//! (`google/brotli` v1.2.0, commit `028fb5a`).
//!
//! Every hash bucket holds a binary tree of the sequences whose first four
//! bytes share a hash. The tree is ordered lexicographically by the bytes at
//! each position and is a max-heap by position, so one traversal both collects
//! every match worth considering, in increasing length order, and re-roots the
//! tree at the current position. That ordering is what the dynamic program
//! above relies on: it walks the matches expecting each to be longer than the
//! last.

use alloc::vec::Vec;
use core::mem;
use core::ops::Range;

use crate::simd::Simd;

use crate::cast::{u32_to_usize, usize_low_u32};
use crate::ix::at;
use crate::shared::constants::{HASH_MUL32, WINDOW_GAP};
use crate::shared::dictionary::MAX_STATIC_DICTIONARY_MATCH_LEN;
use crate::shared::dictionary::all_matches::{self, INVALID_MATCH};
use crate::shared::match_len::find_match_length;
use crate::shared::ringbuffer::Window;

/// Base-2 logarithm of the number of hash buckets (`BUCKET_BITS`).
const BUCKET_BITS: u32 = 17;

/// Number of hash buckets.
const BUCKET_SIZE: usize = 1 << BUCKET_BITS;

/// How many bytes two sequences are compared over (`MAX_TREE_COMP_LENGTH`).
pub(crate) const MAX_TREE_COMP_LENGTH: usize = 128;

/// How deep one traversal descends (`MAX_TREE_SEARCH_DEPTH`).
const MAX_TREE_SEARCH_DEPTH: usize = 64;

/// Bytes a candidate needs available to be hashed (`HashTypeLength`).
pub(crate) const HASH_TYPE_LENGTH: usize = 4;

/// Bytes a store needs available (`StoreLookahead`).
pub(crate) const STORE_LOOKAHEAD: usize = MAX_TREE_COMP_LENGTH;

/// Most matches one `FindAllMatches` call can return (`MAX_NUM_MATCHES_H10`).
///
/// Sixty-four from the short backward scan plus one per level of the tree. The
/// reference sizes a fixed buffer with it; the match arena here grows instead,
/// so it bounds only what one position can contribute.
const MAX_NUM_MATCHES: usize = 64 + MAX_TREE_SEARCH_DEPTH;

/// The reference's own figure, which the bound above has to reproduce.
const _: () = assert!(MAX_NUM_MATCHES == 128);

/// Positions the range store keeps densely before it starts striding.
const DENSE_TAIL: usize = 63;

/// Positions a range has to span before the sparse stride kicks in.
const SPARSE_THRESHOLD: usize = 512;

/// Stride the range store uses over the sparse prefix.
const SPARSE_STRIDE: usize = 8;

/// One candidate copy the dynamic program may take (`BackwardMatch`).
///
/// The length and the length *code* differ only for a static-dictionary match,
/// where the decoder reconstructs a transformed word longer or shorter than the
/// bytes actually matched. Packing them together keeps the match arena at eight
/// bytes an entry, which matters: quality eleven holds one per position of the
/// whole block.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct BackwardMatch {
    /// Backward distance of the copy.
    pub(crate) distance: u32,
    /// Length in the high twenty-seven bits, length code in the low five.
    length_and_code: u32,
}

impl BackwardMatch {
    /// Creates an ordinary backward reference (`InitBackwardMatch`).
    #[inline]
    pub(crate) const fn new(distance: usize, length: usize) -> Self {
        Self {
            distance: usize_low_u32(distance),
            length_and_code: usize_low_u32(length) << 5,
        }
    }

    /// Creates a static-dictionary reference (`InitDictionaryBackwardMatch`).
    ///
    /// A `length_code` equal to `length` is stored as zero, which is how the
    /// reference distinguishes "no separate code" from code zero: a length
    /// code of zero cannot occur, since the shortest dictionary word is four
    /// bytes.
    #[inline]
    pub(crate) const fn dictionary(distance: usize, length: usize, length_code: usize) -> Self {
        let code = if length == length_code {
            0
        } else {
            length_code
        };
        Self {
            distance: usize_low_u32(distance),
            length_and_code: (usize_low_u32(length) << 5) | usize_low_u32(code),
        }
    }

    /// Returns how many bytes this match copies (`BackwardMatchLength`).
    #[inline]
    pub(crate) const fn length(self) -> usize {
        u32_to_usize(self.length_and_code >> 5)
    }

    /// Returns the length the decoder reconstructs (`BackwardMatchLengthCode`).
    #[inline]
    pub(crate) const fn length_code(self) -> usize {
        let code = self.length_and_code & 31;
        if code != 0 {
            u32_to_usize(code)
        } else {
            self.length()
        }
    }
}

mod scan;

use self::scan::scan_recent_positions;

/// One position's search: where it is and how far a match may reach.
#[derive(Copy, Clone, Debug)]
pub(crate) struct MatchQuery<'a> {
    /// The ring buffer.
    pub(crate) data: &'a [u8],
    /// Mask that turns a position into an index of `data`.
    pub(crate) ring_buffer_mask: usize,
    /// The position matches are sought for, before masking.
    pub(crate) cur_ix: usize,
    /// The longest match worth recording.
    pub(crate) max_length: usize,
    /// The farthest a window match may reach back.
    pub(crate) max_backward: usize,
}

/// The bounds [`BinaryTreeMatcher::find_all_matches`] needs beyond the query.
#[derive(Copy, Clone, Debug)]
pub(crate) struct FindLimits {
    /// The distance just before the first static-dictionary word.
    pub(crate) dictionary_distance: usize,
    /// The largest distance the stream can code.
    pub(crate) max_distance: usize,
    /// How many recent positions are scanned before the tree is consulted.
    pub(crate) short_scan: usize,
}

/// Binary-tree match finder (`HashToBinaryTree`, H10).
pub(crate) struct BinaryTreeMatcher {
    window_mask: usize,
    invalid_pos: u32,
    buckets: Vec<u32>,
    /// Two child links per window position: `2 * pos` left, `2 * pos + 1` right.
    ///
    /// Sized by [`BinaryTreeMatcher::prepare`]: a one-shot stream only ever
    /// stores positions below its length, so it needs no more nodes than
    /// that, and a window-sized forest for a sixteen-byte input would cost
    /// more to zero than the input costs to encode. The links of positions a
    /// stream never stored are never followed, so a forest kept from an
    /// earlier stream needs no clearing.
    forest: Vec<u32>,
}

impl BinaryTreeMatcher {
    /// Creates a matcher over a window of `1 << lgwin` bytes.
    ///
    /// The forest is allocated on the first [`BinaryTreeMatcher::prepare`],
    /// once the shape of the stream is known.
    pub(crate) fn new(lgwin: usize) -> Self {
        let window_mask = (1usize << lgwin).saturating_sub(1);
        Self {
            window_mask,
            invalid_pos: (0u32).wrapping_sub(usize_low_u32(window_mask)),
            buckets: Vec::new(),
            forest: Vec::new(),
        }
    }

    /// Returns the bucket of the four bytes at `offset` (`HashBytes`).
    #[inline]
    fn hash(data: &[u8], offset: usize) -> usize {
        let word = match data.get(offset..).and_then(<[u8]>::first_chunk::<4>) {
            Some(chunk) => u32::from_le_bytes(*chunk),
            None => 0,
        };
        u32_to_usize(word.wrapping_mul(HASH_MUL32) >> (32 - BUCKET_BITS))
    }

    /// Empties every tree and makes sure the forest can hold the stream
    /// (`Prepare` plus the sizing `HashMemAllocInBytes` does).
    ///
    /// `one_shot` is the reference's `position == 0 && is_last`: the whole
    /// stream is the `input_size` bytes of this block, so only that many
    /// positions are ever stored. Any other stream may store every window
    /// position. The forest only grows, so a reused matcher keeps the largest
    /// forest it has needed.
    pub(crate) fn prepare(&mut self, one_shot: bool, input_size: usize) {
        // The first preparation writes the buckets once, as the reference's
        // uninitialised allocation plus fill does, rather than zeroing them
        // first.
        if self.buckets.is_empty() {
            self.buckets.resize(BUCKET_SIZE, self.invalid_pos);
        } else {
            self.buckets.fill(self.invalid_pos);
        }
        let window = self.window_mask.saturating_add(1);
        let num_nodes = if one_shot {
            input_size.min(window)
        } else {
            window
        };
        let needed = num_nodes.saturating_mul(2);
        if self.forest.len() < needed {
            // Take the forest from the allocator's zeroing path instead of
            // writing it. A stream that is not one final block reserves a
            // window of nodes whatever its length is (eight gibibytes at a
            // thirty-bit window) and reads almost none of them; the reference
            // allocates the same reservation without touching its pages, so
            // filling them here would cost what the reference never pays. The
            // old forest is released first, so the peak holds one of the two.
            // Its contents are already unreachable: every bucket has just been
            // reset to `invalid_pos`, and a node no chain reaches is never
            // read.
            drop(mem::take(&mut self.forest));
            self.forest = crate::checked::filled(0u32, needed);
        }
    }

    /// Returns the forest index of the left child of `pos`.
    #[inline]
    const fn left(&self, pos: usize) -> usize {
        // The window mask is below 2^30, so doubling cannot overflow.
        (pos & self.window_mask) << 1
    }

    /// Returns the forest index of the right child of `pos`.
    #[inline]
    const fn right(&self, pos: usize) -> usize {
        // The left index is even, so this is `left + 1`.
        self.left(pos) | 1
    }

    /// Reads a forest link, treating an out-of-range index as empty.
    #[inline]
    fn link(&self, index: usize) -> u32 {
        self.forest.get(index).copied().unwrap_or(self.invalid_pos)
    }

    /// Writes a forest link, ignoring an out-of-range index.
    #[inline]
    fn set_link(&mut self, index: usize, value: u32) {
        if let Some(slot) = self.forest.get_mut(index) {
            *slot = value;
        }
    }

    /// Writes a forest link when the tree is being re-rooted.
    #[inline]
    fn set_link_if(&mut self, should_reroot_tree: bool, index: usize, value: u32) {
        if should_reroot_tree {
            self.set_link(index, value);
        }
    }

    /// Ends a traversal that ran out of candidates: both open subtrees of the
    /// new root are empty.
    #[inline]
    fn close_subtrees(&mut self, should_reroot_tree: bool, node_left: usize, node_right: usize) {
        let invalid = self.invalid_pos;
        self.set_link_if(should_reroot_tree, node_left, invalid);
        self.set_link_if(should_reroot_tree, node_right, invalid);
    }

    /// Ends a traversal at a candidate the tree cannot tell apart from the
    /// current position: its children become the new root's.
    #[inline]
    fn adopt_children(&mut self, should_reroot_tree: bool, prev_ix: usize, nodes: [usize; 2]) {
        if should_reroot_tree {
            let left = self.link(self.left(prev_ix));
            let right = self.link(self.right(prev_ix));
            let [node_left, node_right] = nodes;
            self.set_link(node_left, left);
            self.set_link(node_right, right);
        }
    }

    /// Walks the tree at `cur_ix`, collecting matches and re-rooting it.
    ///
    /// Mirrors `StoreAndFindMatches`. `matches` is appended to only when
    /// `collect` is set; a plain store passes `false` and keeps the traversal
    /// purely for its side effect on the tree.
    ///
    /// The tree is only re-rooted when a full [`MAX_TREE_COMP_LENGTH`] bytes of
    /// lookahead are available, because the final sort order of a shorter
    /// sequence is not yet known.
    ///
    /// Must be called with strictly increasing `cur_ix`.
    #[expect(
        clippy::inline_always,
        reason = "measured at quality 11: plain #[inline] here costs more instructions \
                  (+1.4% on text, +1.6% on random data)"
    )]
    #[inline(always)]
    fn store_and_find_matches<S: Simd>(
        &mut self,
        simd: S,
        query: MatchQuery<'_>,
        best_len: &mut usize,
        mut matches: Option<&mut Vec<BackwardMatch>>,
    ) {
        let MatchQuery {
            data,
            ring_buffer_mask,
            cur_ix,
            max_length,
            max_backward,
        } = query;
        let cur_ix_masked = cur_ix & ring_buffer_mask;
        let max_comp_len = max_length.min(MAX_TREE_COMP_LENGTH);
        let should_reroot_tree = max_length >= MAX_TREE_COMP_LENGTH;
        let key = Self::hash(data, cur_ix_masked);

        let mut prev_ix = u32_to_usize(self.buckets.get(key).copied().unwrap_or(self.invalid_pos));
        // The rightmost node of the new root's left subtree, and the leftmost
        // node of its right subtree, both updated as the traversal descends.
        let mut node_left = self.left(cur_ix);
        let mut node_right = self.right(cur_ix);
        let mut best_len_left = 0usize;
        let mut best_len_right = 0usize;

        if should_reroot_tree && let Some(slot) = self.buckets.get_mut(key) {
            *slot = usize_low_u32(cur_ix);
        }

        let mut depth_remaining = MAX_TREE_SEARCH_DEPTH;
        loop {
            let backward = cur_ix.wrapping_sub(prev_ix);
            let prev_ix_masked = prev_ix & ring_buffer_mask;
            if backward == 0 || backward > max_backward || depth_remaining == 0 {
                self.close_subtrees(should_reroot_tree, node_left, node_right);
                return;
            }

            // Both subtrees already agree with the current position over
            // `cur_len` bytes, so the comparison resumes from there.
            let cur_len = best_len_left.min(best_len_right);
            // `cur_len` is below `max_comp_len`, so below `max_length`.
            let len = cur_len.saturating_add(find_match_length(
                simd,
                data,
                prev_ix_masked.saturating_add(cur_len),
                cur_ix_masked.saturating_add(cur_len),
                max_length.saturating_sub(cur_len),
            ));
            if let Some(matches) = matches.as_deref_mut()
                && len > *best_len
            {
                *best_len = len;
                matches.push(BackwardMatch::new(backward, len));
            }
            if len >= max_comp_len {
                // The two sequences agree as far as the tree can tell them
                // apart, so the old node's children become the new root's.
                self.adopt_children(should_reroot_tree, prev_ix, [node_left, node_right]);
                return;
            }

            let cur_byte = at(data, cur_ix_masked.saturating_add(len));
            let prev_byte = at(data, prev_ix_masked.saturating_add(len));
            if cur_byte > prev_byte {
                // The candidate sorts before the current position, so it and
                // its left subtree belong to the new root's left subtree.
                best_len_left = len;
                self.set_link_if(should_reroot_tree, node_left, usize_low_u32(prev_ix));
                node_left = self.right(prev_ix);
                prev_ix = u32_to_usize(self.link(node_left));
            } else {
                best_len_right = len;
                self.set_link_if(should_reroot_tree, node_right, usize_low_u32(prev_ix));
                node_right = self.left(prev_ix);
                prev_ix = u32_to_usize(self.link(node_right));
            }
            depth_remaining = depth_remaining.saturating_sub(1);
        }
    }

    /// Collects every match at `cur_ix` worth considering (`FindAllMatches`).
    ///
    /// Matches are appended to `matches` with strictly increasing length; the
    /// static-dictionary matches come last, again in increasing length order.
    ///
    /// `short_scan` is sixteen at quality ten and sixty-four at quality eleven:
    /// how many recent positions are examined directly before the tree is
    /// consulted at all.
    pub(crate) fn find_all_matches<S: Simd>(
        &mut self,
        simd: S,
        query: MatchQuery<'_>,
        limits: FindLimits,
        matches: &mut Vec<BackwardMatch>,
    ) -> usize {
        let MatchQuery {
            data,
            ring_buffer_mask,
            cur_ix,
            max_length,
            ..
        } = query;
        let FindLimits {
            dictionary_distance,
            max_distance,
            short_scan,
        } = limits;
        let start = matches.len();
        let cur_ix_masked = cur_ix & ring_buffer_mask;

        // A short backward scan first: nearby two-byte repeats are cheap to
        // find and the tree, which only indexes four-byte prefixes, misses
        // them entirely.
        let mut best_len = scan_recent_positions(simd, query, short_scan, matches);

        if best_len < max_length {
            self.store_and_find_matches(simd, query, &mut best_len, Some(matches));
        }

        // Static-dictionary words, which sit past every real distance.
        if dictionary_distance > max_distance {
            return matches.len().saturating_sub(start);
        }
        let min_len = best_len.saturating_add(1).max(4);
        let mut found = [INVALID_MATCH; MAX_STATIC_DICTIONARY_MATCH_LEN + 1];
        if !all_matches::find_all(
            simd,
            data.get(cur_ix_masked..).unwrap_or_default(),
            min_len,
            max_length,
            &mut found,
        ) {
            return matches.len().saturating_sub(start);
        }
        let max_len = max_length.min(MAX_STATIC_DICTIONARY_MATCH_LEN);
        for length in min_len..=max_len {
            let Some(&packed) = found.get(length) else {
                continue;
            };
            if packed >= INVALID_MATCH {
                continue;
            }
            let distance = dictionary_distance
                .saturating_add(u32_to_usize(packed >> 5))
                .saturating_add(1);
            if distance <= max_distance {
                matches.push(BackwardMatch::dictionary(
                    distance,
                    length,
                    u32_to_usize(packed & 31),
                ));
            }
        }
        matches.len().saturating_sub(start)
    }

    /// Re-roots the tree at `ix` without collecting matches (`Store`).
    ///
    /// Requires `ix + MAX_TREE_COMP_LENGTH` bytes of the current block to be
    /// available, which the callers guarantee through their store bounds.
    pub(crate) fn store<S: Simd>(&mut self, simd: S, data: &[u8], mask: usize, ix: usize) {
        let max_backward = self
            .window_mask
            .saturating_sub(WINDOW_GAP)
            .saturating_add(1);
        let mut best_len = 0usize;
        let query = MatchQuery {
            data,
            ring_buffer_mask: mask,
            cur_ix: ix,
            max_length: MAX_TREE_COMP_LENGTH,
            max_backward,
        };
        self.store_and_find_matches(simd, query, &mut best_len, None);
    }

    /// Stores every position of `range`, sparsely at first (`StoreRange`).
    ///
    /// The reference keeps the most recent sixty-three positions dense and
    /// strides by eight over a long prefix: the older positions of a copy that
    /// has already been chosen are worth far less than the ones a following
    /// match might start at.
    pub(crate) fn store_range<S: Simd>(
        &mut self,
        simd: S,
        data: &[u8],
        mask: usize,
        range: Range<usize>,
    ) {
        let Range { start, end } = range;
        let mut dense_from = start;
        if start.saturating_add(DENSE_TAIL) <= end {
            dense_from = end.saturating_sub(DENSE_TAIL);
        }
        if start.saturating_add(SPARSE_THRESHOLD) <= dense_from {
            let mut sparse = start;
            while sparse < dense_from {
                self.store(simd, data, mask, sparse);
                sparse = sparse.saturating_add(SPARSE_STRIDE);
            }
        }
        for ix in dense_from..end {
            self.store(simd, data, mask, ix);
        }
    }

    /// Stores the positions that span the previous block boundary.
    ///
    /// Mirrors `StitchToPreviousBlock`: their trees need bytes from both
    /// blocks, so they could not be built when the previous block was
    /// processed. The backward limit shrinks with the distance back to each
    /// position, so the traversal never reads window bytes the next block has
    /// already overwritten.
    pub(crate) fn stitch_to_previous_block<S: Simd>(
        &mut self,
        simd: S,
        num_bytes: usize,
        position: usize,
        window: Window<'_>,
    ) {
        let Window { data, mask } = window;
        if num_bytes < HASH_TYPE_LENGTH - 1 || position < MAX_TREE_COMP_LENGTH {
            return;
        }
        let start = position
            .saturating_sub(MAX_TREE_COMP_LENGTH)
            .saturating_add(1);
        let end = position.min(start.saturating_add(num_bytes));
        for ix in start..end {
            let behind = position.saturating_sub(ix);
            let max_backward = self
                .window_mask
                .saturating_sub((WINDOW_GAP - 1).max(behind));
            let mut best_len = 0usize;
            let query = MatchQuery {
                data,
                ring_buffer_mask: mask,
                cur_ix: ix,
                max_length: MAX_TREE_COMP_LENGTH,
                max_backward,
            };
            self.store_and_find_matches(simd, query, &mut best_len, None);
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests;
