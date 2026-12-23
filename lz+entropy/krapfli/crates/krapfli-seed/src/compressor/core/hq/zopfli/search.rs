// SPDX-License-Identifier: MIT
//! The tree search over a block's positions.

use alloc::vec::Vec;

use crate::simd::Simd;

use super::ZopfliWorkspace;
use crate::cast::usize_low_u32;
use crate::compressor::core::hq::h10::{
    BackwardMatch, BinaryTreeMatcher, FindLimits, HASH_TYPE_LENGTH, MatchQuery, STORE_LOOKAHEAD,
};
use crate::compressor::core::rfc9841::context::SharedContextInner;
use crate::ix::set;
/// The first position past the block's last store (`store_end`): a store
/// needs [`STORE_LOOKAHEAD`] bytes of the block after it.
pub(super) fn store_end(position: usize, num_bytes: usize) -> usize {
    match num_bytes.checked_sub(STORE_LOOKAHEAD) {
        Some(rest) => position.saturating_add(rest).saturating_add(1),
        None => position,
    }
}

/// What the tree search at each position of a block needs.
pub(super) struct MatchSearch<'a> {
    pub(super) ringbuffer: &'a [u8],
    pub(super) ringbuffer_mask: usize,
    pub(super) position: usize,
    pub(super) num_bytes: usize,
    pub(super) max_backward_limit: usize,
    pub(super) gap: usize,
    /// The largest distance the stream's distance parameters can code.
    pub(super) max_distance: usize,
    pub(super) short_scan: usize,
    pub(super) attached: Option<&'a SharedContextInner>,
}

impl MatchSearch<'_> {
    /// Appends the matches at block offset `i` to `out` (the search half of
    /// the reference's per-position loop).
    #[inline]
    pub(super) fn find<S: Simd, const INDEPENDENT: bool>(
        &self,
        simd: S,
        matcher: &mut BinaryTreeMatcher,
        i: usize,
        out: &mut Vec<BackwardMatch>,
    ) {
        let pos = self.position.saturating_add(i);
        let max_distance = pos.min(self.max_backward_limit);
        let dictionary_start = pos.min(self.max_backward_limit);
        let dictionary_distance = if INDEPENDENT {
            usize::MAX
        } else {
            dictionary_start.saturating_add(self.gap)
        };
        let query = MatchQuery {
            data: self.ringbuffer,
            ring_buffer_mask: self.ringbuffer_mask,
            cur_ix: pos,
            max_length: self.num_bytes.saturating_sub(i),
            max_backward: max_distance,
        };
        let limits = FindLimits {
            dictionary_distance,
            max_distance: self.max_distance,
            short_scan: self.short_scan,
        };
        matcher.find_all_matches(simd, query, limits, out);
        if let Some(context) = self.attached {
            match *context {}
        }
    }

    /// Stores the positions after the one at block offset `i` that a copy of
    /// `len` bytes covers, so later positions still see them.
    #[inline]
    pub(super) fn store_covered<S: Simd>(
        &self,
        simd: S,
        matcher: &mut BinaryTreeMatcher,
        i: usize,
        len: usize,
    ) {
        let pos = self.position.saturating_add(i);
        let end = pos
            .saturating_add(len)
            .min(store_end(self.position, self.num_bytes));
        matcher.store_range(
            simd,
            self.ringbuffer,
            self.ringbuffer_mask,
            pos.saturating_add(1)..end,
        );
    }
}

/// Finds every position's matches up front, for quality eleven.
///
/// A copy longer than the cap settles the positions it covers, so only it is
/// kept and those positions record no matches, which is what makes the arena
/// affordable.
pub(super) fn collect_all_matches<S: Simd, const INDEPENDENT: bool>(
    simd: S,
    search: &MatchSearch<'_>,
    max_zopfli_len: usize,
    matcher: &mut BinaryTreeMatcher,
    workspace: &mut ZopfliWorkspace,
) {
    let num_bytes = search.num_bytes;
    let ZopfliWorkspace {
        arena, num_matches, ..
    } = workspace;
    arena.clear();
    // The reference starts its arena at four matches per byte and grows from
    // there; reserving the same up front keeps the peak comparable rather than
    // leaving it to `Vec`'s doubling from empty.
    crate::checked::reserve(arena, num_bytes.saturating_mul(4));
    // Filled in position order below, so it is never zeroed first.
    num_matches.clear();
    crate::checked::reserve(num_matches, num_bytes);

    let mut i = 0usize;
    while i.saturating_add(HASH_TYPE_LENGTH - 1) < num_bytes {
        let cur_match_pos = arena.len();
        search.find::<S, INDEPENDENT>(simd, matcher, i, arena);
        let found = arena.len().saturating_sub(cur_match_pos);
        num_matches.push(usize_low_u32(found));

        if found > 0
            && let Some(&longest) = arena.last()
            && longest.length() > max_zopfli_len
        {
            let match_len = longest.length();
            let skip = match_len.saturating_sub(1);
            arena.truncate(cur_match_pos);
            arena.push(longest);
            set(num_matches, i, 1);
            search.store_covered(simd, matcher, i, match_len);
            let stop = i.saturating_add(1).saturating_add(skip).min(num_bytes);
            num_matches.resize(stop, 0);
            i = i.saturating_add(skip);
        }
        i = i.saturating_add(1);
    }
    // The last positions are too short to hash and have no matches.
    num_matches.resize(num_bytes, 0);
}

#[cfg(test)]
mod tests;
