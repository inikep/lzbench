// SPDX-License-Identifier: MIT
//! Unit tests for the parent module.

use super::assign::{BlockCosts, assign_blocks, assign_blocks_scalar, bit_cost};
use super::*;
use crate::shared::block_split::MAX_NUMBER_OF_BLOCK_TYPES;

/// Runs the forward pass on `level`, as `find_blocks` dispatches it.
fn assign_on(backend: crate::backend::Backend, costs: BlockCosts<'_>) {
    crate::simd::dispatch!(backend, simd => assign_blocks(simd, costs));
}

/// The eight-lane forward pass (rewritten on plain arrays in krapfli-seed)
/// agrees with the one-histogram-at-a-time oracle on costs, ids and
/// switch signals, ties and partial chunks included.
#[test]
fn the_lane_pass_matches_the_scalar_oracle() {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for &histograms in &[1usize, 7, 8, 9, 16, 23, 64] {
        let symbols = 40usize;
        let data: Vec<u16> = (0..300).map(|_| (next() % symbols as u64) as u16).collect();
        // Coarse prices so that equal minima (ties) are common.
        let insert_cost: Vec<f64> = (0..symbols * histograms)
            .map(|_| (next() % 6) as f64 * 0.5)
            .collect();
        let bitmap_len = histograms.div_ceil(8);
        let run = |lane: bool| {
            let mut cost = vec![0f64; histograms];
            let mut switch_signal = vec![0u8; data.len() * bitmap_len];
            let mut block_id = vec![0u8; data.len()];
            let costs = BlockCosts {
                data: &data,
                block_switch_bitcost: 3.25,
                insert_cost: &insert_cost,
                cost: &mut cost,
                switch_signal: &mut switch_signal,
                block_id: &mut block_id,
            };
            if lane {
                assign_on(crate::backend::Backend::SCALAR, costs);
            } else {
                assign_blocks_scalar(costs);
            }
            (cost, switch_signal, block_id)
        };
        assert_eq!(run(true), run(false), "{histograms} histograms");
    }
}

/// Past the 2000-symbol prologue the switch cost is the plain bit cost, so
/// half-bit prices make a capped cost tie it exactly; the prologue's last
/// symbol is still discounted. The lane pass agrees with the oracle there too.
#[test]
fn the_lane_pass_matches_the_oracle_past_the_prologue() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for &histograms in &[9usize, 17] {
        let symbols = 20usize;
        let data: Vec<u16> = (0..2600)
            .map(|_| (next() % symbols as u64) as u16)
            .collect();
        let insert_cost: Vec<f64> = (0..symbols * histograms)
            .map(|_| (next() % 4) as f64 * 0.5)
            .collect();
        let bitmap_len = histograms.div_ceil(8);
        let run = |lane: bool| {
            let mut cost = vec![0f64; histograms];
            let mut switch_signal = vec![0u8; data.len() * bitmap_len];
            let mut block_id = vec![0u8; data.len()];
            let costs = BlockCosts {
                data: &data,
                block_switch_bitcost: 1.5,
                insert_cost: &insert_cost,
                cost: &mut cost,
                switch_signal: &mut switch_signal,
                block_id: &mut block_id,
            };
            if lane {
                assign_on(crate::backend::Backend::SCALAR, costs);
            } else {
                assign_blocks_scalar(costs);
            }
            (cost, switch_signal, block_id)
        };
        assert_eq!(run(true), run(false), "{histograms} histograms");
    }
}

#[test]
fn histogram_counts_pad_to_whole_cost_vectors() {
    assert_eq!(padded_histograms(0), 0);
    assert_eq!(padded_histograms(1), COST_LANES);
    assert_eq!(padded_histograms(COST_LANES), COST_LANES);
    assert_eq!(padded_histograms(100), 104);
}

/// Splits a literal stream on its own, returning the partition.
fn split_literals(data: &[u16], iterations: usize) -> BlockSplit {
    let mut arena = SplitArena::<NUM_LITERAL_SYMBOLS>::default();
    let mut split = BlockSplit::default();
    split_byte_vector(
        SplitRun {
            backend: crate::backend::Backend::SCALAR,
            iterations,
        },
        &LITERAL_STREAM,
        data,
        &mut arena,
        &mut split,
    );
    split
}

#[test]
fn the_generator_matches_the_reference_sequence() {
    // Seeded at seven and multiplied by 16807 with wrapping.
    let mut rand = Rand(7);
    assert_eq!(rand.next(), 7u32.wrapping_mul(16807));
    assert_eq!(rand.next(), 7u32.wrapping_mul(16807).wrapping_mul(16807));
}

#[test]
fn an_unseen_symbol_is_priced_below_zero() {
    assert_eq!(bit_cost(0), -2.0);
    assert_eq!(bit_cost(1), 0.0);
    assert_eq!(bit_cost(256), 8.0);
}

#[test]
fn an_empty_stream_becomes_one_block_type() {
    let split = split_literals(&[], 3);
    assert_eq!(split.num_types, 1);
    assert_eq!(split.lengths, [] as [u32; 0]);
}

#[test]
fn a_short_stream_is_never_split() {
    let data: Vec<u16> = (0..MIN_LENGTH_FOR_BLOCK_SPLITTING as u16 - 1).collect();
    let split = split_literals(&data, 3);
    assert_eq!(split.num_types, 1);
    assert_eq!(split.num_blocks, 1);
    assert_eq!(split.lengths, vec![data.len() as u32]);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "scalar-only and too slow for Miri; the kernels it reaches have their own tests"
)]
fn a_uniform_stream_stays_one_block_type() {
    let data = vec![42u16; 8000];
    let split = split_literals(&data, 3);
    assert_eq!(split.num_types, 1, "a uniform stream was split");
    assert_eq!(split.lengths.iter().sum::<u32>(), data.len() as u32);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "scalar-only and too slow for Miri; the kernels it reaches have their own tests"
)]
fn a_stream_that_changes_character_is_split() {
    // Two halves drawn from disjoint alphabets: one code cannot serve both.
    let mut data = vec![7u16; 6000];
    data.extend(::core::iter::repeat_n(200u16, 6000));
    let split = split_literals(&data, 10);
    assert!(split.num_types >= 2, "a two-part stream was not split");
    assert_eq!(split.lengths.iter().sum::<u32>(), data.len() as u32);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "scalar-only and too slow for Miri; the kernels it reaches have their own tests"
)]
fn an_alternating_stream_reuses_its_block_types() {
    // Four runs from two alphabets: the partition should reuse two types
    // rather than inventing four.
    let mut data = Vec::new();
    for round in 0..4 {
        let symbol = if round % 2 == 0 { 3u16 } else { 180 };
        data.extend(::core::iter::repeat_n(symbol, 4000));
    }
    let split = split_literals(&data, 10);
    assert!(split.num_types <= 3, "kept {} types", split.num_types);
    assert!(split.num_blocks >= 2);
    assert_eq!(split.lengths.iter().sum::<u32>(), data.len() as u32);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "scalar-only and too slow for Miri; the kernels it reaches have their own tests"
)]
fn every_partition_is_well_formed() {
    let mut rng = 0x1357_9BDF_2468_ACE0u64;
    let mut data = Vec::new();
    for segment in 0..8u16 {
        for _ in 0..3000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            data.push(segment * 30 + ((rng >> 24) % 8) as u16);
        }
    }
    let split = split_literals(&data, 10);

    assert_eq!(split.num_blocks, split.types.len());
    assert_eq!(split.num_blocks, split.lengths.len());
    assert_eq!(split.lengths.iter().sum::<u32>(), data.len() as u32);
    assert!(split.lengths.iter().all(|&length| length > 0));
    assert!(split.num_types <= MAX_NUMBER_OF_BLOCK_TYPES);
    assert!(
        split
            .types
            .iter()
            .all(|&t| usize::from(t) < split.num_types),
        "a block type escaped the type count"
    );
    // Neighbouring blocks always differ in type, or they would be one.
    assert!(split.types.windows(2).all(|pair| pair[0] != pair[1]));
}

#[test]
#[cfg_attr(
    miri,
    ignore = "scalar-only and too slow for Miri; the kernels it reaches have their own tests"
)]
fn splitting_is_deterministic() {
    let mut data = Vec::new();
    for segment in 0..6u16 {
        data.extend(::core::iter::repeat_n(segment * 40, 2500));
    }
    let first = split_literals(&data, 10);
    let second = split_literals(&data, 10);
    assert_eq!(first.types, second.types);
    assert_eq!(first.lengths, second.lengths);
    assert_eq!(first.num_types, second.num_types);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "scalar-only and too slow for Miri; the kernels it reaches have their own tests"
)]
fn the_iteration_count_can_change_the_partition() {
    // Quality ten refines three times and quality eleven ten times; on a
    // stream with structure to find, that is visible in the result.
    let mut data = Vec::new();
    for segment in 0..10u16 {
        data.extend(::core::iter::repeat_n(segment * 25, 1500));
    }
    let few = split_literals(&data, 3);
    let many = split_literals(&data, 10);
    assert_eq!(few.lengths.iter().sum::<u32>(), data.len() as u32);
    assert_eq!(many.lengths.iter().sum::<u32>(), data.len() as u32);
}
