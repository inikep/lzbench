// SPDX-License-Identifier: MIT
//! Unit tests for pricing the commands at one position.

use alloc::vec::Vec;

use super::super::probe::{MEMO_HITS, ProbeMemo};
use super::*;
use crate::compressor::Quality;
use crate::compressor::config::EncoderConfig;
use crate::compressor::core::hq::nodes::{PosData, StartPosQueue};
use crate::compressor::core::hq::params::HqParams;
use crate::simd::Scalar;

/// Bytes in the block, and the position priced.
const BLOCK: usize = 64;
const POS: usize = 8;
/// A distance cache whose first entry is the data's period.
const CACHE: [i32; 4] = [4, 11, 15, 16];

/// A ring holding a four-byte period, and a cost model for its first block.
struct Fixture {
    data: Vec<u8>,
    model: ZopfliCostModel,
    params: HqParams,
}

fn fixture(quality: u8) -> Fixture {
    let config = EncoderConfig::default().with_quality(Quality::try_from(quality).unwrap());
    let params = HqParams::new(&config.lower(None)).unwrap();
    let data: Vec<u8> = b"abcd".iter().copied().cycle().take(1024).collect();
    let alphabet = u32_to_usize(params.dist.alphabet_size_limit);
    let mut model = ZopfliCostModel::new(alphabet);
    model.reserve(BLOCK, alphabet);
    model.set_from_literal_costs(0, &data, 1023, BLOCK);
    Fixture {
        data,
        model,
        params,
    }
}

fn blank_nodes() -> Vec<ZopfliNode> {
    let mut nodes = vec![ZopfliNode::default(); BLOCK + 1];
    nodes[0].length = 0;
    nodes[0].set_cost(0.0);
    nodes
}

/// Prices position [`POS`] with one queued start at position zero and no tree
/// matches, returning the longest copy and the queue with its memo.
fn price<const ENABLE_PREFIX: bool, const INDEPENDENT: bool, const MEMO: bool>(
    fixture: &Fixture,
    nodes: &mut [ZopfliNode],
) -> (usize, StartPosQueue) {
    let ctx = UpdateContext {
        num_bytes: BLOCK,
        block_start: 0,
        ringbuffer: &fixture.data,
        ringbuffer_mask: 1023,
        params: &fixture.params,
        max_backward_limit: fixture.params.max_backward_limit(),
        starting_dist_cache: &CACHE,
        gap: 0,
    };
    let mut queue = StartPosQueue::default();
    queue.push(PosData {
        pos: 0,
        distance_cache: CACHE,
        cost: 0.0,
        costdiff: 0.0,
    });
    let longest = update_nodes::<_, ENABLE_PREFIX, INDEPENDENT, MEMO>(
        Scalar,
        &ctx,
        POS,
        &[],
        &mut DpState {
            model: &fixture.model,
            queue: &mut queue,
            nodes,
        },
    );
    (longest, queue)
}

#[test]
fn a_cached_distance_is_priced_with_or_without_an_attached_prefix() {
    let fixture = fixture(11);
    // Distance four repeats the data to the end of the block.
    let (longest, _) = price::<false, false, false>(&fixture, &mut blank_nodes());
    assert_eq!(longest, BLOCK - POS);
    let (longest, _) = price::<true, false, false>(&fixture, &mut blank_nodes());
    assert_eq!(longest, BLOCK - POS);
}

#[test]
fn only_a_memoized_search_with_several_starts_records_its_probes() {
    let (q10, q11) = (fixture(10), fixture(11));
    let recorded = |queue: StartPosQueue| queue.memo.caches[0] == CACHE;
    let (_, queue) = price::<false, false, true>(&q11, &mut blank_nodes());
    assert!(recorded(queue));
    // Quality ten expands one start, so there is nothing to replay.
    let (_, queue) = price::<false, false, true>(&q10, &mut blank_nodes());
    assert!(!recorded(queue));
    let (_, queue) = price::<false, false, false>(&q11, &mut blank_nodes());
    assert!(!recorded(queue));
    // An independent fragment probes no distance cache.
    let (_, queue) = price::<false, true, true>(&q11, &mut blank_nodes());
    assert!(!recorded(queue));
}

#[test]
fn copies_that_cannot_improve_a_node_are_not_searched_for() {
    let fixture = fixture(11);
    // The least a command from position zero to here can cost: the cheapest
    // command symbol after the literals.
    let literals = fixture.model.literal_costs(0, POS);
    let command = fixture.model.min_cost_cmd();
    let floor = command + literals;
    // Copies of two to five bytes reach nodes already just under that.
    let mut nodes = blank_nodes();
    for node in &mut nodes[POS + 2..POS + 6] {
        node.set_cost(floor - command.min(literals) / 2.0);
    }
    let (_, queue) = price::<false, false, true>(&fixture, &mut nodes);
    // So the first hit only has to beat five bytes.
    let (code, best_len, len) = queue.memo.hits[0];
    assert_eq!((code, best_len, len), (0, 5, 56));
}

#[test]
fn a_copy_no_longer_than_the_best_is_not_returned() {
    let fixture = fixture(11);
    let mut search = CacheSearch {
        site: ProbeSite {
            window: &fixture.data,
            cur_ix: POS,
            mask: 1023,
            max_distance: POS,
        },
        window: &fixture.data,
        ringbuffer: &fixture.data,
        mask: 1023,
        cur_ix: POS,
        cur_ix_masked: POS,
        max_distance: POS,
        max_len: 5,
        min_len: 2,
    };
    let best = (4, fixture.data[POS + 4]);
    assert_eq!(
        search.first_longer(Scalar, 1, &CACHE, best),
        Some((0, 4, 5))
    );
    // With only four bytes left, a four-byte copy improves nothing.
    search.max_len = 4;
    assert_eq!(search.first_longer(Scalar, 1, &CACHE, best), None);
}

#[test]
fn a_repeated_distance_cache_is_replayed() {
    let fixture = fixture(11);
    let mut nodes = blank_nodes();
    let mut pricing = Pricing {
        model: &fixture.model,
        nodes: &mut nodes,
        scratch: [INFINITY; 32],
        pos: POS,
        start: 0,
        inscode: 0,
        base_cost: 0.0,
        result: 0,
    };
    pricing.begin(0, 0.0);
    let mut memo = ProbeMemo::default();
    assert!(!pricing.replay(&mut memo, 0, &CACHE));
    memo.record(0, 0, 1, 7);
    assert!(pricing.replay(&mut memo, 1, &CACHE));
    // The recorded hit is priced again: a copy of up to seven bytes.
    assert_eq!(pricing.result, 7);
    assert!(!pricing.replay(&mut memo, 2, &[9, 11, 15, 16]));
}

#[test]
fn the_memo_holds_every_short_code_of_every_start() {
    let mut memo = ProbeMemo::default();
    for slot in 0..8 {
        memo.ends[slot] = u8::try_from(memo.start_of(slot)).unwrap();
        for code in 0..16 {
            memo.record(slot, code, slot, slot + 1);
        }
    }
    assert_eq!(MEMO_HITS, 128);
    assert_eq!(memo.ends[7], 128);
    assert_eq!(memo.hits.get(127), Some(&(15, 7, 8)));
}
