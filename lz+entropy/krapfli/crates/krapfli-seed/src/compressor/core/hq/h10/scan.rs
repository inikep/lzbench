// SPDX-License-Identifier: MIT
//! The short backward scan that opens `FindAllMatches`.

use alloc::vec::Vec;

use crate::simd::{Simd, u8x32};

use super::{BackwardMatch, MatchQuery};
use crate::cast::{low_u32, u32_to_usize};
use crate::shared::match_len::find_match_length;

/// Candidate positions the short scan filters per vector compare.
pub(super) const SHORT_SCAN_LANES: usize = 32;

/// Index of the top lane of a short-scan block.
pub(super) const LAST_LANE: usize = SHORT_SCAN_LANES - 1;

/// Records a match of `len` bytes at `distance` if it beats `best_len`.
#[inline]
pub(super) fn keep_if_longer(
    best_len: &mut usize,
    matches: &mut Vec<BackwardMatch>,
    distance: usize,
    len: usize,
) {
    if len > *best_len {
        *best_len = len;
        matches.push(BackwardMatch::new(distance, len));
    }
}

/// Examines the positions just before `cur_ix`, nearest first, recording every
/// two-byte agreement that extends further than the last (the opening loop of
/// `FindAllMatches`). Returns the longest length found, or one.
///
/// A candidate whose first two bytes disagree with the current position cannot
/// match at all, so while the candidates lie contiguously in the ring their
/// leading bytes are compared thirty-two at a time and only the lanes that
/// agree are measured. The agreeing lanes are still visited nearest first, and
/// the walk still stops at the first match of three bytes or more, so exactly
/// the matches of the reference's byte-by-byte walk are recorded in its order.
/// Candidates the vector loop cannot reach (a window that wraps around the
/// ring, or one within two bytes of the buffer's end) take that walk instead.
#[inline]
pub(super) fn scan_recent_positions<S: Simd>(
    simd: S,
    query: MatchQuery<'_>,
    short_scan: usize,
    matches: &mut Vec<BackwardMatch>,
) -> usize {
    let MatchQuery {
        data,
        ring_buffer_mask,
        cur_ix,
        max_length,
        max_backward,
    } = query;
    let cur_ix_masked = cur_ix & ring_buffer_mask;
    let mut best_len = 1usize;
    // The distances the reference's `for (i = cur_ix - 1; i > stop; --i)`
    // visits before its backward limit stops it. At position zero `i` wraps,
    // and the limit of zero ends the walk before anything is read; here that
    // is simply an empty span.
    let span = short_scan
        .saturating_sub(1)
        .min(cur_ix.saturating_sub(1))
        .min(max_backward);
    let mut backward = 1usize;

    if let (Some(&first), Some(&second)) = (
        data.get(cur_ix_masked),
        data.get(cur_ix_masked.saturating_add(1)),
    ) {
        let first = u8x32::splat(simd, first);
        let second = u8x32::splat(simd, second);
        while backward <= span && best_len <= 2 {
            // Lane `l` of the block holds the candidate at distance
            // `backward + 31 - l`, so the nearest candidate sits in the top
            // lane. A block that would start before the buffer (the window
            // has wrapped, or the position is too close to its start) is
            // left to the byte-by-byte walk below.
            let Some(base) = cur_ix_masked.checked_sub(backward.saturating_add(LAST_LANE)) else {
                break;
            };
            let (Some(head), Some(next)) = (
                data.get(base..)
                    .and_then(<[u8]>::first_chunk::<SHORT_SCAN_LANES>),
                data.get(base.saturating_add(1)..)
                    .and_then(<[u8]>::first_chunk::<SHORT_SCAN_LANES>),
            ) else {
                break;
            };
            let agree = u8x32::load_array_ref(simd, head).simd_eq(first)
                & u8x32::load_array_ref(simd, next).simd_eq(second);
            let mut lanes = low_u32(agree.to_bitmask());
            // Distances past the span occupy the low lanes; drop them.
            let remaining = span.saturating_sub(backward).saturating_add(1);
            if remaining < SHORT_SCAN_LANES {
                lanes &= u32::MAX << SHORT_SCAN_LANES.saturating_sub(remaining);
            }
            while lanes != 0 && best_len <= 2 {
                // `lanes` is not zero, so its top set bit is at most `LAST_LANE`.
                let lane = LAST_LANE.saturating_sub(u32_to_usize(lanes.leading_zeros()));
                lanes &= !(1u32 << lane);
                let distance = backward.saturating_add(LAST_LANE.saturating_sub(lane));
                let candidate = base.saturating_add(lane);
                let len = find_match_length(simd, data, candidate, cur_ix_masked, max_length);
                keep_if_longer(&mut best_len, matches, distance, len);
            }
            backward = backward.saturating_add(SHORT_SCAN_LANES);
        }
    }

    // Whatever the vector loop could not cover, exactly as the reference
    // walks it: two bytes compared, then measured only when they agree.
    while backward <= span && best_len <= 2 {
        let prev_ix = cur_ix.wrapping_sub(backward) & ring_buffer_mask;
        if data.get(cur_ix_masked) == data.get(prev_ix)
            && data.get(cur_ix_masked.saturating_add(1)) == data.get(prev_ix.saturating_add(1))
        {
            let len = find_match_length(simd, data, prev_ix, cur_ix_masked, max_length);
            keep_if_longer(&mut best_len, matches, backward, len);
        }
        backward = backward.saturating_add(1);
    }
    best_len
}
