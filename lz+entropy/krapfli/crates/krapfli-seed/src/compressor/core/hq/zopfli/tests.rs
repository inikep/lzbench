// SPDX-License-Identifier: MIT
//! Unit tests for how far a long copy lets the dynamic program stride.

use super::*;
use crate::compressor::Quality;
use crate::compressor::config::EncoderConfig;
use crate::simd::Scalar;

fn params(quality: u8) -> HqParams {
    let config = EncoderConfig::default().with_quality(Quality::try_from(quality).unwrap());
    HqParams::new(&config.lower(None)).unwrap()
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

#[test]
fn covered_positions_reach_the_last_that_can_be_hashed() {
    let data = noise(64);
    let params = params(11);
    let ctx = UpdateContext {
        num_bytes: 20,
        block_start: 0,
        ringbuffer: &data,
        ringbuffer_mask: 63,
        params: &params,
        max_backward_limit: params.max_backward_limit(),
        starting_dist_cache: &[4, 11, 15, 16],
        gap: 0,
    };
    let model = ZopfliCostModel::new(64);
    let mut queue = StartPosQueue::default();
    let mut nodes = vec![ZopfliNode::default(); 21];
    let mut dp = DpState {
        model: &model,
        queue: &mut queue,
        nodes: &mut nodes,
    };
    let mut covered = Vec::new();
    let reached = evaluate_covered(&ctx, &mut dp, 0, 100, |i| covered.push(i));
    // Position sixteen has exactly the four bytes a hash needs.
    assert_eq!(covered, (1..=20 - HASH_TYPE_LENGTH).collect::<Vec<_>>());
    assert_eq!(reached, 20 - HASH_TYPE_LENGTH + 1);
}

/// Runs one quality-eleven pass over a block of noise holding the given
/// matches, each as `(position, distance, length)` in position order, and
/// returns whether the dynamic program reached each of `ends`.
fn iterate(num_bytes: usize, matches: &[(usize, usize, usize)], ends: &[usize]) -> Vec<bool> {
    let block_start = 100;
    let data = noise(1 << 15);
    let mask = data.len() - 1;
    let params = params(11);
    let alphabet = u32_to_usize(params.dist.alphabet_size_limit);
    let mut model = ZopfliCostModel::new(alphabet);
    model.reserve(num_bytes, alphabet);
    model.set_from_literal_costs(block_start, &data, mask, num_bytes);
    let mut num_matches = vec![0u32; num_bytes];
    let mut arena = Vec::new();
    for &(position, distance, length) in matches {
        num_matches[position] += 1;
        arena.push(BackwardMatch::new(distance, length));
    }
    let mut queue = StartPosQueue::default();
    let mut nodes = vec![ZopfliNode::default(); num_bytes + 1];
    zopfli_iterate::<_, false, false>(
        Scalar,
        num_bytes,
        block_start,
        &data,
        mask,
        &params,
        0,
        &[4, 11, 15, 16],
        &model,
        &num_matches,
        &arena,
        &mut queue,
        &mut nodes,
    );
    ends.iter()
        .map(|&end| nodes[end].copy_length() > 1)
        .collect()
}

#[test]
fn a_copy_of_the_quick_step_length_is_strided_over() {
    // Two matches, so only the returned copy length decides the stride.
    let long = LONG_COPY_QUICK_STEP;
    let matches = [(0, 1, 2), (0, 50, long), (1000, 7, 18_000)];
    let reached = iterate(20_000, &matches, &[long, 19_000]);
    // The match at position 1000 lies under the long copy and is not priced.
    assert_eq!(reached, [true, false]);
    // One byte shorter and every position is still expanded.
    let matches = [(0, 1, 2), (0, 50, long - 1), (1000, 7, 18_000)];
    let reached = iterate(20_000, &matches, &[long - 1, 19_000]);
    assert_eq!(reached, [true, true]);
}

#[test]
fn a_lone_match_is_strided_over_only_past_the_longest_priced_length() {
    let cap = params(11).max_zopfli_len();
    let reached = iterate(1000, &[(0, 50, cap), (10, 7, 800)], &[cap, 810]);
    assert_eq!(reached, [true, true]);
    let reached = iterate(1000, &[(0, 50, cap + 1), (10, 7, 800)], &[cap + 1, 810]);
    assert_eq!(reached, [true, false]);
}

#[test]
fn quality_ten_strides_over_a_cached_copy_of_the_quick_step_length() {
    // The block repeats, for exactly the quick step, bytes too far back to be
    // in the tree, so only the distance cache finds that copy.
    let long = LONG_COPY_QUICK_STEP;
    let (period, position, num_bytes) = (20_000, 30_000, 20_000);
    let mut data = noise(1 << 16);
    for i in position..position + long {
        data[i] = data[i - period];
    }
    data[position + long] = !data[position + long - period];
    // Only an earlier position, stored beforehand, continues past the end of
    // that copy: a 128-byte match from inside it.
    let (covered, earlier) = (long - 84, 100);
    data.copy_within(position + covered..position + covered + 128, earlier);

    let params = params(10);
    let mut matcher = BinaryTreeMatcher::new(params.lgwin);
    matcher.prepare(false, 0);
    let mask = data.len() - 1;
    crate::simd::dispatch!(crate::simd::Scalar, simd =>
        matcher.store(simd, &data, mask, earlier));
    let mut workspace = ZopfliWorkspace::new(u32_to_usize(params.dist.alphabet_size_limit));
    workspace.prepare(num_bytes, u32_to_usize(params.dist.alphabet_size_limit));
    let block = ZopfliBlock {
        span: RingSpan {
            data: &data,
            pos: position,
            mask,
            len: num_bytes,
        },
        params: &params,
        attached: None,
    };
    zopfli_compute_shortest_path::<_, false, false>(
        Scalar,
        block,
        &[20_000, 11, 15, 16],
        &mut matcher,
        &mut workspace,
    );
    assert_eq!(u32_to_usize(workspace.nodes[long].copy_length()), long);
    // The covered position is never searched, so nothing reaches past it.
    assert_eq!(workspace.nodes[covered + 128].copy_length(), 1);
}
