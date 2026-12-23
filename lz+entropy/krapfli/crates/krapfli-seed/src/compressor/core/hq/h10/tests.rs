// SPDX-License-Identifier: MIT
//! Unit tests for the parent module.

use super::*;

impl BinaryTreeMatcher {
    /// [`BinaryTreeMatcher::find_all_matches`] with its fields spelled out,
    /// as the fixtures below were written.
    #[allow(
        clippy::too_many_arguments,
        reason = "test shim over the grouped arguments"
    )]
    fn find_all_matches_flat<S: Simd>(
        &mut self,
        simd: S,
        data: &[u8],
        ring_buffer_mask: usize,
        cur_ix: usize,
        max_length: usize,
        max_backward: usize,
        dictionary_distance: usize,
        max_distance: usize,
        short_scan: usize,
        matches: &mut Vec<BackwardMatch>,
    ) -> usize {
        let query = MatchQuery {
            data,
            ring_buffer_mask,
            cur_ix,
            max_length,
            max_backward,
        };
        let limits = FindLimits {
            dictionary_distance,
            max_distance,
            short_scan,
        };
        self.find_all_matches(simd, query, limits, matches)
    }
}
use crate::simd::{Scalar as Level, dispatch};

/// Drives the matcher over `0..end` the way the encoder does.
///
/// Every position is queried, which also stores it, so afterwards the tree
/// holds the whole prefix. Returns the matches found at `end`.
fn walk(data: &[u8], end: usize, short_scan: usize) -> Vec<BackwardMatch> {
    walk_with(crate::simd::Scalar, data, end, short_scan)
}

/// As [`walk`], on a chosen SIMD backend.
fn walk_with(level: Level, data: &[u8], end: usize, short_scan: usize) -> Vec<BackwardMatch> {
    let mut matcher = BinaryTreeMatcher::new(22);
    matcher.prepare(false, 0);
    let mut out = Vec::new();
    for position in 0..=end {
        out.clear();
        // A dictionary distance past every representable one keeps the
        // static dictionary out of these fixtures.
        dispatch!(level, simd => matcher.find_all_matches_flat(
            simd,
            data,
            usize::MAX,
            position,
            data.len() - position,
            position,
            usize::MAX >> 1,
            0,
            short_scan,
            &mut out,
        ));
    }
    out
}

/// Returns the length of the match at `distance` from `cur_ix`.
fn true_length(data: &[u8], cur_ix: usize, distance: usize) -> usize {
    let prev = cur_ix - distance;
    data[cur_ix..]
        .iter()
        .zip(&data[prev..])
        .take_while(|(a, b)| a == b)
        .count()
}

/// Returns the longest match at `cur_ix` the tree is obliged to find.
///
/// Only source positions the range store would have kept are considered: a
/// position is stored when it was reached with a full comparison length of
/// lookahead, so the last stretch of the block is deliberately excluded.
fn brute_force_longest(data: &[u8], cur_ix: usize, stored_end: usize) -> usize {
    let mut best = 0usize;
    for prev in 0..cur_ix.min(stored_end) {
        let length = true_length(data, cur_ix, cur_ix - prev);
        best = best.max(length);
    }
    best
}

/// Returns how many earlier positions share `cur_ix`'s four-byte prefix.
///
/// The tree only descends [`MAX_TREE_SEARCH_DEPTH`] levels, so a bucket
/// deeper than that may legitimately hide the longest match.
fn prefix_occurrences(data: &[u8], cur_ix: usize, stored_end: usize) -> usize {
    let Some(prefix) = data.get(cur_ix..cur_ix + 4) else {
        return usize::MAX;
    };
    (0..cur_ix.min(stored_end))
        .filter(|&prev| data.get(prev..prev + 4) == Some(prefix))
        .count()
}

/// Checks the invariants `FindAllMatches` promises its caller.
fn assert_well_formed(data: &[u8], cur_ix: usize, matches: &[BackwardMatch]) {
    for (index, m) in matches.iter().enumerate() {
        let distance = m.distance as usize;
        assert!(distance >= 1, "match {index} has distance zero");
        assert!(
            distance <= cur_ix,
            "match {index} reaches back past the start of the input"
        );
        assert!(
            true_length(data, cur_ix, distance) >= m.length(),
            "match {index} claims {} bytes it does not have",
            m.length()
        );
    }
    for pair in matches.windows(2) {
        assert!(
            pair[1].length() > pair[0].length(),
            "lengths were not strictly increasing: {matches:?}"
        );
    }
}

/// A payload whose second half repeats its first.
fn repeated() -> Vec<u8> {
    let body: Vec<u8> = (0..300u32).map(|i| (i * 7 % 251) as u8 + 1).collect();
    let mut data = body.clone();
    data.extend_from_slice(&body);
    data.extend_from_slice(&[0u8; 256]);
    data
}

#[test]
fn a_match_packs_its_length_and_distance() {
    let plain = BackwardMatch::new(1234, 56);
    assert_eq!(plain.distance, 1234);
    assert_eq!(plain.length(), 56);
    // No separate code means the code is the length.
    assert_eq!(plain.length_code(), 56);
}

#[test]
fn a_dictionary_match_keeps_a_separate_length_code() {
    let transformed = BackwardMatch::dictionary(9000, 12, 15);
    assert_eq!(transformed.length(), 12);
    assert_eq!(transformed.length_code(), 15);

    // An untransformed word stores no code and reports the length.
    let plain = BackwardMatch::dictionary(9000, 12, 12);
    assert_eq!(plain.length(), 12);
    assert_eq!(plain.length_code(), 12);
}

#[test]
#[cfg_attr(
    all(miri, target_arch = "aarch64"),
    ignore = "Miri has no shim for the Neon intrinsics this reaches; see CONTRIBUTING.md"
)]
fn an_empty_tree_finds_only_what_the_short_scan_sees() {
    // With nothing stored, the tree contributes nothing; anything found is
    // the short backward scan's doing, and it never looks past its window.
    let data = repeated();
    let mut matcher = BinaryTreeMatcher::new(22);
    matcher.prepare(false, 0);
    let mut out = Vec::new();
    let level = crate::simd::Scalar;
    dispatch!(level, simd => matcher.find_all_matches_flat(
        simd, &data, usize::MAX, 300, data.len() - 300, 300,
        usize::MAX >> 1, 0, 64, &mut out,
    ));
    assert!(
        out.iter().all(|m| (m.distance as usize) <= 64),
        "the tree returned a match it never stored: {out:?}"
    );
}

#[test]
#[cfg_attr(
    all(miri, target_arch = "aarch64"),
    ignore = "Miri has no shim for the Neon intrinsics this reaches; see CONTRIBUTING.md"
)]
fn a_repeat_is_found_at_its_full_length() {
    let data = repeated();
    let found = walk(&data, 300, 64);
    assert_well_formed(&data, 300, &found);
    let best = found.last().expect("the repeat was missed");
    assert_eq!((best.distance, best.length()), (300, 300));
}

#[test]
#[cfg_attr(
    miri,
    ignore = "the brute-force oracle is quadratic and too slow for Miri; the vector short scan has its own differential test"
)]
fn the_longest_match_agrees_with_brute_force() {
    // Over a corpus of overlapping repeats the tree has to find, at every
    // position, exactly the longest match a full scan would, wherever the
    // reference's own bounds do not excuse it: the search depth, the
    // comparison length it sorts by, and the tail it never stores.
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let payload = 4000usize;
    let mut data: Vec<u8> = Vec::new();
    while data.len() < payload {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        // An eight-symbol alphabet: four-byte matches are common, but
        // buckets stay shallow enough that the depth bound rarely bites.
        data.push(b'a' + ((rng >> 24) % 8) as u8);
    }
    data.extend_from_slice(&[0u8; 256]);
    let stored_end = payload - MAX_TREE_COMP_LENGTH;

    let mut matcher = BinaryTreeMatcher::new(22);
    matcher.prepare(false, 0);
    let mut out = Vec::new();
    let level = crate::simd::Scalar;
    let mut checked = 0usize;
    for position in 0..payload {
        out.clear();
        dispatch!(level, simd => matcher.find_all_matches_flat(
            simd, &data, usize::MAX, position, payload - position, position,
            usize::MAX >> 1, 0, 64, &mut out,
        ));
        assert_well_formed(&data, position, &out);

        let expected =
            brute_force_longest(&data[..payload], position, stored_end).min(payload - position);
        if !(4..=MAX_TREE_COMP_LENGTH).contains(&expected)
            || prefix_occurrences(&data, position, stored_end) > MAX_TREE_SEARCH_DEPTH
        {
            continue;
        }
        // At least as long as brute force, and (by `assert_well_formed`
        // above) genuinely present. The two together are the guarantee:
        // the tree cannot pass by under-reporting, and it cannot pass by
        // claiming a match it does not have. It may legitimately report
        // *more*, because the short backward scan also reaches positions
        // the range store never kept.
        let found = out.last().copied().map_or(0, BackwardMatch::length);
        assert!(
            found >= expected,
            "position {position}: found {found}, brute force {expected}"
        );
        checked += 1;
    }
    assert!(checked > 500, "only {checked} positions were checked");
}

#[test]
fn the_short_scan_finds_a_two_byte_repeat_the_tree_cannot() {
    // The tree indexes four-byte prefixes; a two-byte repeat is only
    // reachable through the short backward scan. Note the scan stops
    // *above* its lower bound, so the oldest position in range is never
    // examined, hence the leading filler byte.
    let mut data = b"Xabcdab".to_vec();
    data.extend_from_slice(&[0u8; 256]);
    let mut matcher = BinaryTreeMatcher::new(22);
    matcher.prepare(false, 0);
    let mut out = Vec::new();
    let level = crate::simd::Scalar;
    dispatch!(level, simd => matcher.find_all_matches_flat(
        simd, &data, usize::MAX, 5, data.len() - 5, 5,
        usize::MAX >> 1, 0, 64, &mut out,
    ));
    assert_eq!(out.len(), 1, "{out:?}");
    assert_eq!((out[0].distance, out[0].length()), (4, 2));
}

#[test]
fn the_short_scan_length_bounds_how_far_back_it_looks() {
    // A two-byte repeat thirty positions back is inside quality eleven's
    // sixty-four-position scan and outside quality ten's sixteen.
    // A filler byte first: the scan stops above its lower bound, so the
    // oldest position in range is never examined.
    let mut data = b"Xab".to_vec();
    data.extend_from_slice(&[b'z'; 27]);
    data.extend_from_slice(b"ab");
    data.extend_from_slice(&[0u8; 256]);
    let cur = 30usize;

    for (scan, expected) in [(16usize, 0usize), (64, 1)] {
        let mut matcher = BinaryTreeMatcher::new(22);
        matcher.prepare(false, 0);
        let mut out = Vec::new();
        let level = crate::simd::Scalar;
        dispatch!(level, simd => matcher.find_all_matches_flat(
            simd, &data, usize::MAX, cur, data.len() - cur, cur,
            usize::MAX >> 1, 0, scan, &mut out,
        ));
        assert_eq!(out.len(), expected, "scan {scan} found {out:?}");
    }
}

#[test]
fn a_range_store_keeps_the_last_positions_dense() {
    // `StoreRange` stores only the final sixty-three positions of a range
    // shorter than the sparse threshold; the rest are skipped outright.
    let body: Vec<u8> = (0..400u32).map(|i| (i * 31 % 251) as u8 + 1).collect();
    let mut data = body.clone();
    data.extend_from_slice(&body);
    data.extend_from_slice(&[0u8; 256]);

    let mut matcher = BinaryTreeMatcher::new(22);
    matcher.prepare(false, 0);
    let level = crate::simd::Scalar;
    dispatch!(level, simd => matcher.store_range(simd, &data, usize::MAX, 0..400));

    // A position inside the dense tail is stored: querying its repeat
    // finds it at the right distance.
    let inside = 400 - 10;
    let mut out = Vec::new();
    dispatch!(level, simd => matcher.find_all_matches_flat(
        simd, &data, usize::MAX, 400 + inside, data.len() - 400 - inside,
        400 + inside, usize::MAX >> 1, 0, 0, &mut out,
    ));
    assert!(
        out.iter().any(|m| m.distance == 400),
        "the dense tail was not stored: {out:?}"
    );

    // A position before the tail was skipped, so its repeat is invisible.
    let skipped = 10usize;
    let mut out = Vec::new();
    dispatch!(level, simd => matcher.find_all_matches_flat(
        simd, &data, usize::MAX, 400 + skipped, data.len() - 400 - skipped,
        400 + skipped, usize::MAX >> 1, 0, 0, &mut out,
    ));
    for found in &out {
        assert_ne!(
            found.distance, 400,
            "a skipped position was stored anyway: {out:?}"
        );
    }
}

#[test]
fn a_long_range_store_strides_over_its_prefix() {
    // Past the sparse threshold the prefix is stored every eighth
    // position, so a repeat of a stored one is found and its neighbour is
    // not.
    let body: Vec<u8> = (0..2000u32).map(|i| (i * 17 % 251) as u8 + 1).collect();
    let mut data = body.clone();
    data.extend_from_slice(&body);
    data.extend_from_slice(&[0u8; 256]);

    let mut matcher = BinaryTreeMatcher::new(22);
    matcher.prepare(false, 0);
    let level = crate::simd::Scalar;
    dispatch!(level, simd => matcher.store_range(simd, &data, usize::MAX, 0..2000));

    for (offset, stored) in [(800usize, true), (801, false)] {
        let mut out = Vec::new();
        dispatch!(level, simd => matcher.find_all_matches_flat(
            simd, &data, usize::MAX, 2000 + offset, data.len() - 2000 - offset,
            2000 + offset, usize::MAX >> 1, 0, 0, &mut out,
        ));
        assert_eq!(
            out.iter().any(|m| m.distance == 2000),
            stored,
            "offset {offset} was {}stored",
            if stored { "not " } else { "" }
        );
    }
}

#[test]
#[cfg_attr(
    all(miri, target_arch = "aarch64"),
    ignore = "Miri has no shim for the Neon intrinsics this reaches; see CONTRIBUTING.md"
)]
fn every_backend_finds_the_same_matches() {
    let data = repeated();
    let mut results = Vec::new();
    for level in crate::backend::Backend::levels() {
        results.push(walk_with(level, &data, 300, 64));
    }
    assert!(results.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
fn stitching_stores_the_positions_before_the_boundary() {
    let data = repeated();
    let level = crate::simd::Scalar;

    // Nothing happens before the tree has a full comparison length of
    // history behind it.
    let mut early = BinaryTreeMatcher::new(22);
    early.prepare(false, 0);
    dispatch!(level, simd => early.stitch_to_previous_block(
        simd, 64, MAX_TREE_COMP_LENGTH - 1, Window { data: &data, mask: usize::MAX }));
    let mut out = Vec::new();
    dispatch!(level, simd => early.find_all_matches_flat(
        simd, &data, usize::MAX, 300, data.len() - 300, 300,
        usize::MAX >> 1, 0, 0, &mut out,
    ));
    assert!(out.is_empty(), "stitching ran too early: {out:?}");

    // With the boundary far enough in, the last comparison length of
    // positions is stored and their repeats become findable.
    let mut late = BinaryTreeMatcher::new(22);
    late.prepare(false, 0);
    dispatch!(level, simd => late.stitch_to_previous_block(
        simd, 300, 300, Window { data: &data, mask: usize::MAX }));
    let mut out = Vec::new();
    // Position 250 is inside the stitched range, so its repeat at 550 is
    // reachable at distance 300.
    dispatch!(level, simd => late.find_all_matches_flat(
        simd, &data, usize::MAX, 550, data.len() - 550, 550,
        usize::MAX >> 1, 0, 0, &mut out,
    ));
    assert!(
        out.iter().any(|m| m.distance == 300),
        "stitching stored nothing: {out:?}"
    );
}

#[test]
#[cfg_attr(
    miri,
    ignore = "walks a degenerate tree at every position, which is too slow for Miri"
)]
fn the_tree_search_depth_is_bounded() {
    // Every position hashes to one bucket, so the tree degenerates into a
    // chain; the traversal must still stop after its fixed depth.
    let mut data = vec![b'q'; 4096];
    data.extend_from_slice(&[0u8; 256]);
    let found = walk(&data, 2048, 64);
    assert!(
        found.len() <= MAX_NUM_MATCHES,
        "collected {} matches",
        found.len()
    );
}

impl BinaryTreeMatcher {
    /// How many links the forest holds: two for every position it can store.
    pub(crate) fn node_slots(&self) -> usize {
        self.forest.len()
    }
}

/// Bytes with no repeats to speak of.
fn noise(len: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    core::iter::repeat_with(|| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state.to_le_bytes()[3]
    })
    .take(len)
    .collect()
}

/// Returns whether stitching a block of `num_bytes` at `position` stored
/// anything.
fn stitch_stores(position: usize, num_bytes: usize) -> bool {
    let data = noise(1024);
    let mut matcher = BinaryTreeMatcher::new(10);
    matcher.prepare(false, 0);
    let window = Window {
        data: &data,
        mask: 1023,
    };
    dispatch!(crate::simd::Scalar, simd => matcher.stitch_to_previous_block(
        simd, num_bytes, position, window));
    matcher
        .buckets
        .iter()
        .any(|&pos| pos != matcher.invalid_pos)
}

#[test]
fn stitching_needs_three_new_bytes_and_a_comparison_length_of_history() {
    // `StitchToPreviousBlock`: three bytes complete the hashes of the last
    // positions of the previous block.
    assert!(stitch_stores(300, HASH_TYPE_LENGTH - 1));
    assert!(!stitch_stores(300, HASH_TYPE_LENGTH - 2));
    assert!(stitch_stores(MAX_TREE_COMP_LENGTH, 64));
    assert!(!stitch_stores(MAX_TREE_COMP_LENGTH - 1, 64));
}

#[test]
fn stitching_keeps_a_window_gap_short_of_the_oldest_distance() {
    // Ten bits of window: positions closer than the gap to the boundary reach
    // back `window_mask - (WINDOW_GAP - 1)` and no farther.
    let farthest = 1023 - (WINDOW_GAP - 1);
    let (boundary, ix) = (2000, 1990);
    for (distance, reached) in [(farthest, true), (farthest + 1, false)] {
        let previous = ix - distance;
        let mut data = noise(4096);
        data.copy_within(previous..previous + 8, ix);
        let mut matcher = BinaryTreeMatcher::new(10);
        matcher.prepare(false, 0);
        dispatch!(crate::simd::Scalar, simd => {
            matcher.store(simd, &data, 4095, previous);
            matcher.stitch_to_previous_block(
                simd, MAX_TREE_COMP_LENGTH, boundary, Window { data: &data, mask: 4095 });
        });
        let children = [
            matcher.link(matcher.left(ix)),
            matcher.link(matcher.right(ix)),
        ];
        assert_eq!(
            children.contains(&u32::try_from(previous).unwrap()),
            reached,
            "distance {distance}: {children:?}"
        );
    }
}

#[test]
fn a_position_the_short_scan_settles_is_not_stored() {
    // A period of seven repeats for longer than the caller asks, so the scan
    // already finds a copy of `max_length` and the tree is left alone.
    let data: Vec<u8> = b"abcdefg".iter().copied().cycle().take(512).collect();
    let mut matcher = BinaryTreeMatcher::new(22);
    matcher.prepare(false, 0);
    let mut out = Vec::new();
    dispatch!(crate::simd::Scalar, simd => matcher.find_all_matches_flat(
        simd, &data, usize::MAX, 70, MAX_TREE_COMP_LENGTH, 70,
        usize::MAX >> 1, 0, 64, &mut out,
    ));
    assert_eq!(
        out.last().map(|m| m.length()),
        Some(MAX_TREE_COMP_LENGTH),
        "{out:?}"
    );
    assert!(
        matcher
            .buckets
            .iter()
            .all(|&pos| pos == matcher.invalid_pos)
    );
}
