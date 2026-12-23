// SPDX-License-Identifier: MIT
//! Symbol histograms and the entropy estimates the splitters decide on.
//!
//! Ports `c/enc/histogram.h`, `BrotliBitsEntropy` from `c/enc/bit_cost.c` and
//! `BrotliOptimizeHuffmanCountsForRle` from `c/enc/entropy_encode.c` of the
//! pinned reference (`google/brotli` v1.2.0, commit `028fb5a`).
//!
//! The estimates are floating point in the reference, and the block splitter
//! compares them directly, so the arithmetic has to stay bit-for-bit the same:
//! the same `FastLog2` table, the same accumulation order, the same "at least
//! one bit per symbol" floor.

use super::constants::{NUM_COMMAND_SYMBOLS, NUM_LITERAL_SYMBOLS};
use super::distance::NUM_HISTOGRAM_DISTANCE_SYMBOLS;
use super::fast_log::fast_log2;
use crate::cast::{u32_to_usize, usize_low_u32, usize_to_f64};
use crate::ix;

/// Occurrence counts over an alphabet of `N` symbols.
#[derive(Clone, Debug)]
pub(crate) struct Histogram<const N: usize> {
    /// Count per symbol.
    pub(crate) data: [u32; N],
    /// Sum of [`Histogram::data`].
    pub(crate) total_count: usize,
    /// What storing this histogram was last estimated to cost, in bits.
    ///
    /// Only the high-quality clusterer maintains this; every other caller
    /// leaves it at infinity. It lives here rather than beside the clusterer
    /// because the reference caches it on the histogram, and a merge that
    /// reused a stale value would pick a different cluster.
    pub(crate) bit_cost: f64,
}

impl<const N: usize> Histogram<N> {
    /// Forgets every symbol counted so far (`HistogramClear`).
    pub(crate) fn clear(&mut self) {
        self.data.fill(0);
        self.total_count = 0;
        self.bit_cost = f64::INFINITY;
    }

    /// Counts one occurrence of `symbol` (`HistogramAdd`).
    #[inline]
    pub(crate) fn add(&mut self, symbol: usize) {
        if let Some(count) = self.data.get_mut(symbol) {
            *count = count.saturating_add(1);
            self.total_count = self.total_count.saturating_add(1);
        }
    }

    /// Adds every count of `other` (`HistogramAddHistogram`).
    ///
    /// The cached bit cost is deliberately left alone: the reference recomputes
    /// it at the point of use rather than after every merge.
    pub(crate) fn add_histogram(&mut self, other: &Self) {
        self.total_count = self.total_count.saturating_add(other.total_count);
        for (mine, &theirs) in self.data.iter_mut().zip(other.data.iter()) {
            *mine = mine.saturating_add(theirs);
        }
    }

    /// Overwrites this histogram with the sum of `left` and `right`.
    ///
    /// The same counts, total and cached bit cost as cloning `left` and then
    /// [`Histogram::add_histogram`]-ing `right`, in one pass instead of two.
    pub(crate) fn set_sum(&mut self, left: &Self, right: &Self) {
        for ((mine, &left), &right) in self.data.iter_mut().zip(&left.data).zip(&right.data) {
            *mine = left.saturating_add(right);
        }
        self.total_count = left.total_count.saturating_add(right.total_count);
        self.bit_cost = left.bit_cost;
    }

    /// Counts every symbol of `values` (`HistogramAddVector`).
    pub(crate) fn add_vector<T: Copy + Into<usize>>(&mut self, values: &[T]) {
        self.total_count = self.total_count.saturating_add(values.len());
        for &value in values {
            if let Some(count) = self.data.get_mut(value.into()) {
                *count = count.saturating_add(1);
            }
        }
    }
}

impl<const N: usize> Default for Histogram<N> {
    /// Returns an empty histogram.
    fn default() -> Self {
        Self {
            data: [0u32; N],
            total_count: 0,
            bit_cost: f64::INFINITY,
        }
    }
}

/// Histogram over the literal alphabet.
pub(crate) type HistogramLiteral = Histogram<NUM_LITERAL_SYMBOLS>;

/// Histogram over the insert-and-copy command alphabet.
pub(crate) type HistogramCommand = Histogram<NUM_COMMAND_SYMBOLS>;

/// Histogram over the distance alphabet.
pub(crate) type HistogramDistance = Histogram<NUM_HISTOGRAM_DISTANCE_SYMBOLS>;

/// Returns the Shannon entropy of `population`, floored at one bit per symbol.
///
/// Mirrors `BrotliBitsEntropy`, including its two-at-a-time accumulation: the
/// order the terms are summed in changes the last bits of the result, and the
/// block splitter compares those results against thresholds.
pub(crate) fn bits_entropy(population: &[u32]) -> f64 {
    bits_entropy_of(population.iter().map(|&count| u32_to_usize(count)))
}

/// The shared accumulation of [`bits_entropy`] over `counts`.
///
/// The reference unrolls its loop by two, jumping into the middle for an odd
/// length; the subtractions still happen one count after another in order,
/// so a plain loop over the same counts produces the same double.
#[inline]
fn bits_entropy_of(counts: impl Iterator<Item = usize>) -> f64 {
    let mut sum = 0usize;
    let mut retval = 0f64;
    for count in counts {
        sum = sum.saturating_add(count);
        retval -= usize_to_f64(count) * fast_log2(count);
    }
    if sum != 0 {
        retval += usize_to_f64(sum) * fast_log2(sum);
    }
    if retval < usize_to_f64(sum) {
        // A prefix code cannot spend less than one bit on a symbol.
        retval = usize_to_f64(sum);
    }
    retval
}

/// Number of equal counts a run needs before it is worth a run-length code.
const STREAK_LIMIT: usize = 1240;

/// Rounds counts so the prefix code they produce is friendlier to run-length
/// coding.
///
/// Mirrors `BrotliOptimizeHuffmanCountsForRle`. It rewrites the histogram in
/// place: neighbouring counts that would produce nearly the same code length
/// are collapsed onto one value, which makes the code-length sequence
/// compressible even though it costs a fraction of a bit per symbol.
///
/// `good_for_rle` is scratch space of at least `length` bytes.
pub(crate) fn optimize_huffman_counts_for_rle(
    length: usize,
    counts: &mut [u32],
    good_for_rle: &mut [u8],
) {
    let mut nonzero_count = 0usize;
    let mut last = 0usize;
    let mut smallest = 1u32 << 30;
    let length = length.min(counts.len());
    super::scan::for_each_nonzero_u32(ix::head(counts, length), |i, count| {
        nonzero_count = nonzero_count.saturating_add(1);
        last = i;
        smallest = smallest.min(count);
    });
    if nonzero_count < 16 {
        return;
    }
    // Cut to the trimmed length once: every index below is then bounded by
    // the slice, and the run fills are single range writes.
    let counts = ix::head_mut(counts, last.saturating_add(1));

    if smallest < 4 && counts.len().saturating_sub(nonzero_count) < 6 {
        fill_isolated_zeros(counts);
    }
    if nonzero_count < 28 {
        return;
    }

    // Mark the runs that already code well, so they are not broken up.
    let good_for_rle = ix::head_mut(good_for_rle, counts.len());
    mark_good_runs(counts, good_for_rle);
    collapse_runs(counts, good_for_rle);
}

/// Turns every zero between two non-zero counts into a one.
#[inline]
fn fill_isolated_zeros(counts: &mut [u32]) {
    let inner_end = counts.len().saturating_sub(1);
    let mut previous_nonzero = counts.first().is_some_and(|&count| count != 0);
    for i in 1..inner_end {
        let next_nonzero = ix::at(counts, i.saturating_add(1)) != 0;
        let Some(slot) = counts.get_mut(i) else {
            break;
        };
        if previous_nonzero && *slot == 0 && next_nonzero {
            *slot = 1;
        }
        previous_nonzero = *slot != 0;
    }
}

/// Sets `good_for_rle` to one over every run of `counts` that already codes
/// well as a run-length code, and to zero elsewhere.
#[inline]
fn mark_good_runs(counts: &[u32], good_for_rle: &mut [u8]) {
    good_for_rle.fill(0);
    let mut i = 0usize;
    while let Some(&symbol) = counts.get(i) {
        let end = super::scan::run_end_u32(counts, i).max(i.saturating_add(1));
        let step = end.saturating_sub(i);
        if (symbol == 0 && step >= 5) || (symbol != 0 && step >= 7) {
            ix::sub_mut(good_for_rle, i..end).fill(1);
        }
        i = end;
    }
}

/// The 24.8 fixed-point limit a new stride starting at `i` is compared to.
#[inline]
fn stride_start_limit(counts: &[u32], i: usize) -> usize {
    let scaled = |offset: usize| u32_to_usize(ix::at(counts, i.saturating_add(offset)));
    if i.saturating_add(2) < counts.len() {
        (scaled(0)
            .saturating_add(scaled(1))
            .saturating_add(scaled(2))
            .saturating_mul(256)
            / 3)
        .saturating_add(420)
    } else if i < counts.len() {
        scaled(0).saturating_mul(256)
    } else {
        0
    }
}

/// Whether position `i` ends the stride being collapsed.
#[inline]
fn ends_stride(good_for_rle: &[u8], length: usize, i: usize, count_i: usize, limit: usize) -> bool {
    i == length
        || ix::at(good_for_rle, i) != 0
        || i
            .checked_sub(1)
            .is_some_and(|previous| ix::at(good_for_rle, previous) != 0)
        // The reference computes this in modular `size_t` arithmetic.
        || count_i
            .wrapping_mul(256)
            .wrapping_sub(limit)
            .wrapping_add(STREAK_LIMIT)
            >= 2 * STREAK_LIMIT
}

/// Overwrites a stride whose counts add up to `sum` with their rounded mean.
#[inline]
fn fill_stride(stride: &mut [u32], sum: usize) {
    // A run of zeros must not be promoted to ones; any other run keeps at
    // least a count of one.
    let count = if sum == 0 {
        0
    } else {
        sum.saturating_add(stride.len() / 2)
            .checked_div(stride.len())
            .unwrap_or(0)
            .max(1)
    };
    // The rounded mean of u32 counts, so it fits u32.
    stride.fill(usize_low_u32(count));
}

/// Replaces each stride of nearly equal counts that is not already a good run
/// with its rounded mean. The arithmetic is 24.8 fixed point.
#[inline]
fn collapse_runs(counts: &mut [u32], good_for_rle: &[u8]) {
    let length = counts.len();
    let mut stride = 0usize;
    let mut limit = stride_start_limit(counts, 0);
    let mut sum = 0usize;
    for i in 0..=length {
        let count_i = u32_to_usize(ix::at(counts, i));
        if ends_stride(good_for_rle, length, i, count_i, limit) {
            if stride >= 4 || (stride >= 3 && sum == 0) {
                fill_stride(ix::sub_mut(counts, i.saturating_sub(stride)..i), sum);
            }
            stride = 0;
            sum = 0;
            limit = stride_start_limit(counts, i);
        }
        stride = stride.saturating_add(1);
        if i != length {
            sum = sum.saturating_add(count_i);
            if stride >= 4 {
                limit = sum
                    .saturating_mul(256)
                    .saturating_add(stride / 2)
                    .checked_div(stride)
                    .unwrap_or(0);
            }
            if stride == 4 {
                limit = limit.saturating_add(120);
            }
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests;
