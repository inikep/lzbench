// SPDX-License-Identifier: MIT
//! Estimating what a histogram would cost to store as a prefix code.
//!
//! Ports `BrotliPopulationCost` from `c/enc/bit_cost_inc.h` of the pinned
//! reference (`google/brotli` v1.2.0, commit `028fb5a`).
//!
//! The high-quality block splitter and the histogram clusterer decide every
//! merge on this number, so it is not an estimate in the usual sense: it is
//! part of the format contract. The rounding, the accumulation order and the
//! four hand-written small-alphabet cases all show up in the emitted bytes.

use super::constants::{CODE_LENGTH_CODES, REPEAT_ZERO_CODE_LENGTH};
use super::fast_log::fast_log2;
use super::histogram::{Histogram, bits_entropy};
use crate::cast::{f64_to_u8_saturating, u32_to_usize, usize_low_u32, usize_to_f64};
use crate::ix;

/// Cost of a histogram with a single used symbol (`kOneSymbolHistogramCost`).
const ONE_SYMBOL_HISTOGRAM_COST: f64 = 12.0;

/// Cost of a histogram with two used symbols (`kTwoSymbolHistogramCost`).
const TWO_SYMBOL_HISTOGRAM_COST: f64 = 20.0;

/// Cost of a histogram with three used symbols (`kThreeSymbolHistogramCost`).
const THREE_SYMBOL_HISTOGRAM_COST: f64 = 28.0;

/// Cost of a histogram with four used symbols (`kFourSymbolHistogramCost`).
const FOUR_SYMBOL_HISTOGRAM_COST: f64 = 37.0;

/// Symbols per block [`first_used_symbols`] tests for any use at once.
const USED_SCAN_BLOCK: usize = 16;

/// Returns the first five used symbols of `data` and how many were found.
///
/// Five is one more than any closed form of [`population_cost`] needs:
/// finding a fifth is what rules them all out. The histograms clustering
/// prices are often sparse, so whole blocks of unused symbols are skipped
/// with one combined test each instead of a branch per symbol.
#[inline]
fn first_used_symbols(data: &[u32]) -> ([usize; 5], usize) {
    let mut used = [0usize; 5];
    let mut count = 0usize;
    let mut record = |symbol: usize| {
        if let Some(slot) = used.get_mut(count) {
            *slot = symbol;
        }
        count = count.saturating_add(1);
        count > 4
    };
    let (blocks, rest) = data.as_chunks::<USED_SCAN_BLOCK>();
    for (block_index, block) in blocks.iter().enumerate() {
        if block.iter().fold(0, |any, &value| any | value) == 0 {
            continue;
        }
        let base = block_index.saturating_mul(USED_SCAN_BLOCK);
        for (offset, &value) in block.iter().enumerate() {
            if value > 0 && record(base.saturating_add(offset)) {
                return (used, count);
            }
        }
    }
    let base = blocks.len().saturating_mul(USED_SCAN_BLOCK);
    for (offset, &value) in rest.iter().enumerate() {
        if value > 0 && record(base.saturating_add(offset)) {
            break;
        }
    }
    (used, count)
}

/// Prices a histogram with three used symbols: `2 * total - largest`.
#[inline]
fn three_symbol_cost(data: &[u32], used: [usize; 5]) -> f64 {
    let [a, b, c, ..] = used.map(|symbol| ix::at(data, symbol));
    let sum = a.saturating_add(b).saturating_add(c);
    let largest = a.max(b).max(c);
    THREE_SYMBOL_HISTOGRAM_COST + f64::from(sum.saturating_mul(2).saturating_sub(largest))
}

/// Prices a histogram with four used symbols: three times the two smallest
/// counts plus twice the two largest, less the larger of the two-smallest sum
/// and the largest count.
#[inline]
fn four_symbol_cost(data: &[u32], used: [usize; 5]) -> f64 {
    let [a, b, c, d, _] = used.map(|symbol| ix::at(data, symbol));
    let mut counts = [a, b, c, d];
    // The reference sorts descending with a selection sort; four elements
    // make the order fully determined either way.
    counts.sort_unstable();
    counts.reverse();
    let [first, second, third, fourth] = counts;
    let tail = third.saturating_add(fourth);
    let largest = tail.max(first);
    FOUR_SYMBOL_HISTOGRAM_COST
        + f64::from(
            tail.saturating_mul(3)
                .saturating_add(first.saturating_add(second).saturating_mul(2))
                .saturating_sub(largest),
        )
}

/// Returns the estimated bits needed to store `histogram` and its symbols.
///
/// `data_size` is how much of the alphabet may actually occur, which for
/// distances is narrower than the histogram itself.
///
/// Mirrors `BrotliPopulationCost`. Histograms with at most four used symbols
/// are priced by closed form, because the reference stores them with a simple
/// prefix code whose cost it knows exactly; anything larger is priced as the
/// entropy of the symbols plus the entropy of the code-length code that would
/// describe the tree.
pub(crate) fn population_cost<const N: usize>(histogram: &Histogram<N>, data_size: usize) -> f64 {
    let data = match histogram.data.get(..data_size) {
        Some(data) => data,
        None => &histogram.data,
    };
    if histogram.total_count == 0 {
        return ONE_SYMBOL_HISTOGRAM_COST;
    }

    let (used, count) = first_used_symbols(data);

    match count {
        1 => ONE_SYMBOL_HISTOGRAM_COST,
        2 => TWO_SYMBOL_HISTOGRAM_COST + usize_to_f64(histogram.total_count),
        3 => three_symbol_cost(data, used),
        4 => four_symbol_cost(data, used),
        _ => tree_cost(data, histogram.total_count),
    }
}

/// Prices `data` as the entropy of its symbols plus the entropy of the
/// code-length code that would describe its tree.
#[inline]
fn tree_cost(data: &[u32], total_count: usize) -> f64 {
    // Compute the entropy of the histogram, and at the same time build a
    // simplified histogram of the code-length codes: the zero repeat code 17 is
    // used, the non-zero repeat code 16 is not.
    let mut max_depth = 1usize;
    let mut depth_histo = [0u32; CODE_LENGTH_CODES];
    let log2total = fast_log2(total_count);
    let mut bits = 0f64;
    let mut rest = data;
    while let Some((&first, after)) = rest.split_first() {
        let value = u32_to_usize(first);
        if value > 0 {
            // `-log2(P(symbol))`, which the reference rounds to the nearest
            // integer to approximate the depth the tree would give it.
            let log2p = log2total - fast_log2(value);
            // `log2p` lies in `0..=64`, so narrowing through a byte loses
            // nothing and skips the range guards a `usize` cast carries.
            let depth = usize::from(f64_to_u8_saturating(log2p + 0.5).min(15));
            bits += usize_to_f64(value) * log2p;
            if depth > max_depth {
                max_depth = depth;
            }
            if let Some(slot) = depth_histo.get_mut(depth) {
                *slot = slot.saturating_add(1);
            }
            rest = after;
            continue;
        }
        // Price the run of zeros as the 0 and 17 code-length codes that
        // would describe it.
        let run = after
            .iter()
            .position(|&count| count != 0)
            .unwrap_or(after.len());
        let Some(next) = after.get(run..).filter(|next| !next.is_empty()) else {
            // A trailing zero run is implicit, so it costs nothing.
            break;
        };
        rest = next;
        let reps = usize_low_u32(run.saturating_add(1));
        if reps < 3 {
            depth_histo[0] = depth_histo[0].saturating_add(reps);
            continue;
        }
        let mut reps = reps.saturating_sub(2);
        while reps > 0 {
            depth_histo[REPEAT_ZERO_CODE_LENGTH] =
                depth_histo[REPEAT_ZERO_CODE_LENGTH].saturating_add(1);
            // The three extra bits the 17 code carries.
            bits += 3.0;
            reps >>= 3;
        }
    }
    // The estimated cost of storing the code-length code histogram, then its
    // own entropy.
    bits += usize_to_f64(max_depth.saturating_mul(2).saturating_add(18));
    bits += bits_entropy(&depth_histo);
    bits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::constants::NUM_LITERAL_SYMBOLS;
    use crate::shared::histogram::HistogramLiteral;

    /// Builds a literal histogram from `(symbol, count)` pairs.
    fn histogram(entries: &[(usize, u32)]) -> HistogramLiteral {
        let mut histogram = HistogramLiteral::default();
        for &(symbol, count) in entries {
            for _ in 0..count {
                histogram.add(symbol);
            }
        }
        histogram
    }

    #[test]
    fn an_empty_histogram_costs_one_symbol() {
        let empty = HistogramLiteral::default();
        assert_eq!(
            population_cost(&empty, NUM_LITERAL_SYMBOLS),
            ONE_SYMBOL_HISTOGRAM_COST
        );
    }

    #[test]
    fn the_small_alphabet_cases_use_their_closed_forms() {
        assert_eq!(
            population_cost(&histogram(&[(7, 40)]), NUM_LITERAL_SYMBOLS),
            ONE_SYMBOL_HISTOGRAM_COST
        );
        assert_eq!(
            population_cost(&histogram(&[(7, 40), (9, 10)]), NUM_LITERAL_SYMBOLS),
            TWO_SYMBOL_HISTOGRAM_COST + 50.0
        );
        // Three symbols: 2 * total - max.
        assert_eq!(
            population_cost(&histogram(&[(1, 5), (2, 7), (3, 9)]), NUM_LITERAL_SYMBOLS),
            THREE_SYMBOL_HISTOGRAM_COST + (2.0 * 21.0 - 9.0)
        );
        // Four symbols: 3 * (two smallest) + 2 * (two largest) - max of the
        // two-smallest sum and the largest.
        let cost = population_cost(
            &histogram(&[(1, 1), (2, 2), (3, 3), (4, 10)]),
            NUM_LITERAL_SYMBOLS,
        );
        assert_eq!(cost, FOUR_SYMBOL_HISTOGRAM_COST + (9.0 + 26.0 - 10.0));
    }

    #[test]
    fn a_five_symbol_histogram_leaves_the_closed_forms() {
        let five = histogram(&[(1, 4), (2, 4), (3, 4), (4, 4), (5, 4)]);
        let cost = population_cost(&five, NUM_LITERAL_SYMBOLS);
        assert!(cost > FOUR_SYMBOL_HISTOGRAM_COST);
        // Twenty symbols over five equiprobable values is 20 * log2(5) bits of
        // payload, plus the tree description.
        assert!(cost > 20.0 * 5f64.log2());
    }

    #[test]
    fn a_flat_histogram_costs_about_its_entropy() {
        let mut flat = HistogramLiteral::default();
        for symbol in 0..256 {
            for _ in 0..16 {
                flat.add(symbol);
            }
        }
        let cost = population_cost(&flat, NUM_LITERAL_SYMBOLS);
        // 4096 symbols at eight bits each is the payload; everything above it
        // is the estimated cost of describing a tree whose two hundred and
        // fifty-six depths are all identical.
        let overhead = cost - 8.0 * 4096.0;
        assert!(overhead > 0.0, "overhead was {overhead}");
        assert!(overhead < 0.02 * cost, "overhead was {overhead}");
    }

    #[test]
    fn a_narrower_alphabet_ignores_the_symbols_beyond_it() {
        // Counts past `data_size` are invisible, which is what lets the
        // distance histograms be priced over the alphabet actually in use.
        let mut histogram = HistogramLiteral::default();
        for symbol in [1usize, 2, 3, 4, 5] {
            histogram.add(symbol);
        }
        let wide = population_cost(&histogram, NUM_LITERAL_SYMBOLS);
        let narrow = population_cost(&histogram, 3);
        assert!(narrow < wide);
        // Only symbols one and two remain, so the two-symbol form applies,
        // over the *whole* count, which the reference does not narrow.
        assert_eq!(narrow, TWO_SYMBOL_HISTOGRAM_COST + 5.0);
    }

    #[test]
    fn used_symbols_match_a_symbol_by_symbol_scan() {
        // Lengths around the block width exercise both the skipped blocks and
        // the unblocked tail; positions straddle block boundaries.
        let lengths: &[usize] = if cfg!(miri) {
            &[0, 15, 17, 40]
        } else {
            &[0, 1, 15, 16, 17, 31, 32, 33, 256, 544, 704]
        };
        for &length in lengths {
            for seed in 0..64usize {
                let mut data = vec![0u32; length];
                let used = seed % 7;
                for k in 0..used {
                    if length > 0 {
                        data[(seed * 37 + k * 13 + k * k * 5) % length] = (k + 1) as u32;
                    }
                }
                let mut expected = [0usize; 5];
                let mut count = 0usize;
                for (symbol, &value) in data.iter().enumerate() {
                    if value > 0 {
                        if count < 5 {
                            expected[count] = symbol;
                        }
                        count += 1;
                        if count > 4 {
                            break;
                        }
                    }
                }
                assert_eq!(
                    first_used_symbols(&data),
                    (expected, count),
                    "length {length}, seed {seed}"
                );
            }
        }
    }

    #[test]
    fn a_trailing_zero_run_is_free() {
        // Two histograms with the same used symbols but different alphabet
        // tails cost the same, because the reference stops pricing zeros once
        // nothing follows them.
        let entries = [(0usize, 3u32), (1, 5), (2, 7), (3, 9), (4, 11)];
        let short = population_cost(&histogram(&entries), 5);
        let long = population_cost(&histogram(&entries), NUM_LITERAL_SYMBOLS);
        assert_eq!(short, long);
    }
}
