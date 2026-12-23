// SPDX-License-Identifier: MIT
//! Unit tests for the parent module.

use super::*;
use alloc::vec;
use alloc::vec::Vec;

#[test]
fn a_histogram_counts_and_clears() {
    let mut histogram = HistogramLiteral::default();
    assert_eq!(histogram.total_count, 0);
    histogram.add(7);
    histogram.add(7);
    histogram.add(9);
    assert_eq!(histogram.data[7], 2);
    assert_eq!(histogram.data[9], 1);
    assert_eq!(histogram.total_count, 3);
    histogram.clear();
    assert_eq!(histogram.total_count, 0);
    assert!(histogram.data.iter().all(|&count| count == 0));
}

#[test]
fn histograms_add_elementwise() {
    let mut left = HistogramCommand::default();
    let mut right = HistogramCommand::default();
    left.add(1);
    right.add(1);
    right.add(700);
    left.add_histogram(&right);
    assert_eq!(left.data[1], 2);
    assert_eq!(left.data[700], 1);
    assert_eq!(left.total_count, 3);
}

#[test]
fn a_set_sum_matches_cloning_then_adding() {
    let mut left = HistogramCommand::default();
    let mut right = HistogramCommand::default();
    left.add(1);
    left.add(3);
    left.bit_cost = 12.5;
    right.add(1);
    right.add(700);
    right.bit_cost = 3.0;
    let mut expected = left.clone();
    expected.add_histogram(&right);

    let mut sum = HistogramCommand::default();
    sum.add(5);
    sum.set_sum(&left, &right);
    assert_eq!(sum.data, expected.data);
    assert_eq!(sum.total_count, 4);
    assert_eq!(sum.bit_cost.to_bits(), expected.bit_cost.to_bits());
}

#[test]
fn a_symbol_outside_the_alphabet_is_ignored() {
    let mut histogram = HistogramLiteral::default();
    histogram.add(256);
    assert_eq!(histogram.total_count, 0);
}

#[test]
fn entropy_of_a_uniform_histogram_is_its_log() {
    let population = [4u32; 16];
    // Sixty-four symbols over sixteen equally likely values: four bits
    // each.
    assert!((bits_entropy(&population) - 256.0).abs() < 1e-9);
}

#[test]
fn entropy_never_falls_below_one_bit_per_symbol() {
    let population = [100u32, 0, 0, 0];
    assert_eq!(bits_entropy(&population), 100.0);
    assert_eq!(bits_entropy(&[0u32; 8]), 0.0);
}

#[test]
fn entropy_handles_odd_and_even_lengths() {
    let odd = [1u32, 1, 1];
    let even = [1u32, 1, 1, 0];
    assert_eq!(bits_entropy(&odd), bits_entropy(&even));
}

#[test]
fn rle_optimisation_leaves_small_histograms_alone() {
    let mut counts = [0u32; 256];
    for (index, count) in counts.iter_mut().enumerate().take(10) {
        *count = index as u32 + 1;
    }
    let original = counts;
    let mut scratch = [0u8; 256];
    optimize_huffman_counts_for_rle(256, &mut counts, &mut scratch);
    assert_eq!(counts, original);
}

#[test]
fn rle_optimisation_collapses_a_long_flat_run() {
    let mut counts = [0u32; 256];
    for (index, count) in counts.iter_mut().enumerate() {
        *count = 100 + (index as u32 % 3);
    }
    let mut scratch = [0u8; 256];
    optimize_huffman_counts_for_rle(256, &mut counts, &mut scratch);
    // The neighbouring counts are close enough to be merged onto one
    // value, which is what makes the code lengths run-length codable.
    let distinct: std::collections::BTreeSet<u32> = counts.iter().copied().collect();
    assert!(distinct.len() < 3, "counts were left as {distinct:?}");
    assert!(counts.iter().all(|&count| count > 0));
}

#[test]
fn rle_optimisation_fills_single_zero_gaps() {
    // Two isolated zeros between small counts: cheaper to spend a bit on
    // them than to break the run of equal code lengths.
    let mut counts = [1u32; 40];
    counts[5] = 0;
    counts[15] = 0;
    let mut scratch = [0u8; 40];
    optimize_huffman_counts_for_rle(40, &mut counts, &mut scratch);
    assert!(counts.iter().all(|&count| count > 0));
}

#[test]
fn rle_optimisation_returns_early_for_a_sparse_histogram() {
    // Sixteen to twenty-seven used symbols: enough to look at, not enough
    // to be worth reshaping.
    let mut counts = [0u32; 256];
    for (index, count) in counts.iter_mut().enumerate().take(20) {
        *count = 10 * (index as u32 + 1);
    }
    let original = counts;
    let mut scratch = [0u8; 256];
    optimize_huffman_counts_for_rle(256, &mut counts, &mut scratch);
    assert_eq!(counts, original);
}

#[test]
fn rle_optimisation_preserves_a_long_zero_run() {
    // A zero run of five or more already codes well, so it is marked and
    // left alone rather than being merged into its neighbours.
    let mut counts = [0u32; 256];
    for count in counts.iter_mut().take(30) {
        *count = 100;
    }
    for count in counts.iter_mut().take(70).skip(40) {
        *count = 100;
    }
    let mut scratch = [0u8; 256];
    optimize_huffman_counts_for_rle(256, &mut counts, &mut scratch);
    assert!(
        counts[30..40].iter().all(|&count| count == 0),
        "the zero run was filled in: {:?}",
        &counts[25..45]
    );
}

#[test]
fn rle_optimisation_keeps_an_all_zero_histogram_empty() {
    let mut counts = [0u32; 256];
    let mut scratch = [0u8; 256];
    optimize_huffman_counts_for_rle(256, &mut counts, &mut scratch);
    assert!(counts.iter().all(|&count| count == 0));
}

/// `BrotliOptimizeHuffmanCountsForRle` transcribed index by index, the
/// oracle for the sliced implementation.
fn reference_optimize(length: usize, counts: &mut [u32], good_for_rle: &mut [u8]) {
    let nonzero_count = counts[..length].iter().filter(|&&count| count != 0).count();
    if nonzero_count < 16 {
        return;
    }
    let mut length = length;
    while length != 0 && counts[length - 1] == 0 {
        length -= 1;
    }
    if length == 0 {
        return;
    }
    let nonzeros = counts[..length].iter().filter(|&&count| count != 0).count();
    let smallest_nonzero = counts[..length]
        .iter()
        .filter(|&&count| count != 0)
        .fold(1u32 << 30, |smallest, &count| smallest.min(count));
    if nonzeros < 5 {
        return;
    }
    if smallest_nonzero < 4 && length - nonzeros < 6 {
        for i in 1..length - 1 {
            if counts[i - 1] != 0 && counts[i] == 0 && counts[i + 1] != 0 {
                counts[i] = 1;
            }
        }
    }
    if nonzeros < 28 {
        return;
    }
    for flag in &mut good_for_rle[..length] {
        *flag = 0;
    }
    let mut symbol = counts[0];
    let mut step = 0usize;
    for i in 0..=length {
        if i == length || counts[i] != symbol {
            if (symbol == 0 && step >= 5) || (symbol != 0 && step >= 7) {
                for k in 0..step {
                    good_for_rle[i - k - 1] = 1;
                }
            }
            step = 1;
            if i != length {
                symbol = counts[i];
            }
        } else {
            step += 1;
        }
    }
    let mut stride = 0usize;
    let mut limit = 256 * (counts[0] as usize + counts[1] as usize + counts[2] as usize) / 3 + 420;
    let mut sum = 0usize;
    for i in 0..=length {
        let count_i = if i < length { counts[i] as usize } else { 0 };
        if i == length
            || good_for_rle[i] != 0
            || (i != 0 && good_for_rle[i - 1] != 0)
            || (256 * count_i)
                .wrapping_sub(limit)
                .wrapping_add(STREAK_LIMIT)
                >= 2 * STREAK_LIMIT
        {
            if stride >= 4 || (stride >= 3 && sum == 0) {
                let mut count = ((sum + stride / 2) / stride).max(1);
                if sum == 0 {
                    count = 0;
                }
                for k in 0..stride {
                    counts[i - k - 1] = count as u32;
                }
            }
            stride = 0;
            sum = 0;
            limit = if i + 2 < length {
                256 * (counts[i] as usize + counts[i + 1] as usize + counts[i + 2] as usize) / 3
                    + 420
            } else if i < length {
                256 * counts[i] as usize
            } else {
                0
            };
        }
        stride += 1;
        if i != length {
            sum += count_i;
            if stride >= 4 {
                limit = (256 * sum + stride / 2) / stride;
            }
            if stride == 4 {
                limit += 120;
            }
        }
    }
}

#[test]
fn rle_optimization_matches_the_reference_on_random_histograms() {
    // Histograms built from runs of zeros, repeats, small and large counts
    // reach every branch: trailing-zero trimming, isolated-zero filling,
    // marked runs, and strides collapsed to zero, one and an average.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move |bound: u32| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % u64::from(bound)) as u32
    };
    for case in 0..4000 {
        let length = [64usize, 256, 704, 26, 40][case % 5];
        let mut counts = Vec::with_capacity(length + 8);
        while counts.len() < length + 8 {
            let run = 1 + next(12) as usize;
            let value = match next(6) {
                0 | 1 => 0,
                2 => 1 + next(3),
                3 => 50 + next(8),
                4 => next(2000),
                _ => next(70_000),
            };
            for _ in 0..run {
                counts.push(if next(5) == 0 { value + next(3) } else { value });
            }
        }
        counts.truncate(length + 8);
        let mut expected = counts.clone();
        let mut scratch = vec![0xAAu8; length + 8];
        let mut expected_scratch = scratch.clone();
        reference_optimize(length, &mut expected, &mut expected_scratch);
        optimize_huffman_counts_for_rle(length, &mut counts, &mut scratch);
        assert_eq!(counts, expected, "case {case}, length {length}");
    }
}

#[test]
fn an_isolated_zero_stays_when_every_count_is_at_least_four() {
    // Sixteen to 27 non-zero counts: only the isolated-zero filling runs,
    // and only when the smallest count is below four.
    for smallest in [3u32, 4] {
        let mut counts = vec![9u32; 20];
        counts[3] = smallest;
        counts[10] = 0;
        let mut expected = counts.clone();
        let mut scratch = vec![0u8; 20];
        let mut expected_scratch = scratch.clone();
        reference_optimize(20, &mut expected, &mut expected_scratch);
        optimize_huffman_counts_for_rle(20, &mut counts, &mut scratch);
        assert_eq!(counts, expected, "smallest {smallest}");
        assert_eq!(counts[10], u32::from(smallest < 4));
    }
}

#[test]
fn rle_optimization_matches_the_reference_on_nearly_flat_histograms() {
    // Counts in a narrow band keep the stride limit near its threshold, so
    // the rounding of the running mean decides where strides end.
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move |bound: u32| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % u64::from(bound)) as u32
    };
    for case in 0..4000 {
        let length = [32usize, 48, 64][case % 3];
        let base = [1u32, 2, 5, 20, 100][case % 5];
        let spread = 1 + next(base.max(2));
        let mut counts: Vec<u32> = (0..length)
            .map(|_| match next(10) {
                0 => 0,
                _ => base + next(spread),
            })
            .collect();
        let mut expected = counts.clone();
        let mut scratch = vec![0u8; length];
        let mut expected_scratch = scratch.clone();
        reference_optimize(length, &mut expected, &mut expected_scratch);
        optimize_huffman_counts_for_rle(length, &mut counts, &mut scratch);
        assert_eq!(counts, expected, "case {case}");
    }
}
