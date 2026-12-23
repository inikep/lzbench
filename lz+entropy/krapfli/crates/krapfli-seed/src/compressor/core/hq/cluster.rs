// SPDX-License-Identifier: MIT
//! Merging histograms that are similar enough to share a prefix code.
//!
//! Ports `c/enc/cluster.c` and `c/enc/cluster_inc.h` from the pinned reference
//! (`google/brotli` v1.2.0, commit `028fb5a`).
//!
//! A meta-block may gather hundreds of histograms (one per block type and
//! context), but the format allows at most two hundred and fifty-six, and each
//! one costs a whole prefix code to store. Clustering repeatedly merges the
//! pair whose combination saves the most bits, until no merge pays.
//!
//! The candidate pairs are kept in a bounded array with the best one first,
//! which the reference calls a heap and treats as one only at that first
//! position. Reproducing that (including which pair is displaced when the
//! array is full) is what keeps the merge order, and therefore the context
//! map, identical.

use alloc::vec::Vec;

use crate::cast::{u32_to_usize, usize_low_u32, usize_to_f64};
use crate::ix;
use crate::shared::bit_cost::population_cost;
use crate::shared::fast_log::fast_log2;
use crate::shared::histogram::Histogram;

/// A candidate merge and what it would cost (`HistogramPair`).
///
/// Laid out in declaration order, as the reference's struct is: the merge
/// loop's queue compaction copies whole pairs, and with the two indices
/// first and the costs eight-byte aligned behind them it ran 3% faster than
/// with the compiler's field order.
#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
pub(crate) struct HistogramPair {
    /// Lower index of the pair.
    idx1: u32,
    /// Higher index of the pair.
    idx2: u32,
    /// Cost of storing the two histograms combined.
    cost_combo: f64,
    /// Change in total cost from merging: negative means the merge pays.
    cost_diff: f64,
}

/// Returns whether `left` is the worse candidate of the two.
///
/// Mirrors `HistogramPairIsLess`: a larger cost difference is worse, and ties
/// are broken on the span between the indices, which keeps the order total.
#[inline]
fn pair_is_less(left: &HistogramPair, right: &HistogramPair) -> bool {
    #[expect(
        clippy::float_cmp,
        reason = "HistogramPairIsLess compares the costs exactly; ties fall through to the span"
    )]
    if left.cost_diff != right.cost_diff {
        return left.cost_diff > right.cost_diff;
    }
    // A pair's lower index comes first, so neither span saturates.
    left.idx2.saturating_sub(left.idx1) > right.idx2.saturating_sub(right.idx1)
}

/// Returns how much the context map shrinks when two clusters merge.
///
/// Mirrors `ClusterCostDiff`: the entropy of the cluster-size distribution
/// before the merge, minus after.
fn cluster_cost_diff(size_a: usize, size_b: usize) -> f64 {
    let size_c = size_a.saturating_add(size_b);
    usize_to_f64(size_a) * fast_log2(size_a) + usize_to_f64(size_b) * fast_log2(size_b)
        - usize_to_f64(size_c) * fast_log2(size_c)
}

/// Scratch storage the clusterer reuses across meta-blocks.
pub(crate) struct ClusterArena<const N: usize> {
    pairs: Vec<HistogramPair>,
    cluster_size: Vec<u32>,
    clusters: Vec<u32>,
    new_index: Vec<u32>,
    tmp: Histogram<N>,
    reindexed: Vec<Histogram<N>>,
}

impl<const N: usize> ClusterArena<N> {}

impl<const N: usize> Default for ClusterArena<N> {
    /// Returns empty scratch storage.
    fn default() -> Self {
        Self {
            pairs: Vec::new(),
            cluster_size: Vec::new(),
            clusters: Vec::new(),
            new_index: Vec::new(),
            tmp: Histogram::default(),
            reindexed: Vec::new(),
        }
    }
}

/// The histograms being merged and the queue of candidate merges between
/// them: everything `BrotliHistogramCombine` hands to
/// `BrotliCompareAndPushToQueue`.
pub(crate) struct PairQueue<'a, const N: usize> {
    /// The histograms, indexed by cluster.
    pub(crate) out: &'a mut [Histogram<N>],
    /// Scratch histogram for pricing a merge.
    pub(crate) tmp: &'a mut Histogram<N>,
    /// How many input histograms each cluster holds.
    pub(crate) cluster_size: &'a mut [u32],
    /// The candidate merges, best first.
    pub(crate) pairs: &'a mut Vec<HistogramPair>,
    /// Alphabet size the histograms are priced over.
    pub(crate) data_size: usize,
    /// Most candidate merges kept besides the best.
    pub(crate) max_num_pairs: usize,
}

impl<const N: usize> PairQueue<'_, N> {
    /// Considers merging `idx1` with `idx2`, queueing it if it looks
    /// worthwhile.
    ///
    /// Mirrors `BrotliCompareAndPushToQueue`. The combined cost is only
    /// computed when it could beat what is already queued, which is what keeps
    /// the quadratic first pass affordable.
    #[inline]
    fn compare_and_push(&mut self, idx1: u32, idx2: u32) {
        if idx1 == idx2 {
            return;
        }
        let (idx1, idx2) = if idx2 < idx1 {
            (idx2, idx1)
        } else {
            (idx1, idx2)
        };
        let (Some(first), Some(second)) = (
            self.out.get(u32_to_usize(idx1)),
            self.out.get(u32_to_usize(idx2)),
        ) else {
            return;
        };

        let mut p = HistogramPair {
            idx1,
            idx2,
            cost_combo: 0.0,
            cost_diff: 0.0,
        };
        p.cost_diff = 0.5
            * cluster_cost_diff(
                u32_to_usize(ix::at(self.cluster_size, u32_to_usize(idx1))),
                u32_to_usize(ix::at(self.cluster_size, u32_to_usize(idx2))),
            );
        p.cost_diff -= first.bit_cost;
        p.cost_diff -= second.bit_cost;

        let is_good_pair = if first.total_count == 0 {
            p.cost_combo = second.bit_cost;
            true
        } else if second.total_count == 0 {
            p.cost_combo = first.bit_cost;
            true
        } else {
            let threshold = match self.pairs.first() {
                None => 1e99,
                Some(front) => front.cost_diff.max(0.0),
            };
            self.tmp.set_sum(first, second);
            let cost_combo = population_cost(self.tmp, self.data_size);
            if cost_combo < threshold - p.cost_diff {
                p.cost_combo = cost_combo;
                true
            } else {
                false
            }
        };

        if !is_good_pair {
            return;
        }
        p.cost_diff += p.cost_combo;
        self.push(p);
    }

    /// Queues `p`, in front if it beats the best queued pair.
    #[inline]
    fn push(&mut self, p: HistogramPair) {
        let room = self.pairs.len() < self.max_num_pairs;
        match self.pairs.first_mut() {
            Some(front) if pair_is_less(front, &p) => {
                // The new pair is the best so far; the old best keeps its
                // place in the array if there is room.
                let old_front = core::mem::replace(front, p);
                if room {
                    self.pairs.push(old_front);
                }
            }
            _ => {
                if room {
                    self.pairs.push(p);
                }
            }
        }
    }

    /// Merges the cluster `best.idx2` into `best.idx1`.
    #[inline]
    fn merge(&mut self, best: &HistogramPair) {
        let survivor = u32_to_usize(best.idx1);
        let absorbed = u32_to_usize(best.idx2);
        // Pairs are ordered, so the absorbed histogram lies past the survivor.
        if let Some((survivors, [absorbed, ..])) = self.out.split_at_mut_checked(absorbed)
            && let Some(survivor) = survivors.get_mut(survivor)
        {
            survivor.add_histogram(absorbed);
        }
        if let Some(survivor) = self.out.get_mut(survivor) {
            survivor.bit_cost = best.cost_combo;
        }
        let absorbed_size = ix::at(self.cluster_size, absorbed);
        if let Some(size) = self.cluster_size.get_mut(survivor) {
            *size = size.saturating_add(absorbed_size);
        }
    }

    /// Drops every queued pair that touches `idx1` or `idx2`, keeping the
    /// best of what remains in front.
    #[inline]
    fn drop_pairs_touching(&mut self, idx1: u32, idx2: u32) {
        let pairs = &mut *self.pairs;
        let mut copy_to_idx = 0usize;
        for index in 0..pairs.len() {
            let p = ix::at(pairs, index);
            if p.idx1 == idx1 || p.idx2 == idx1 || p.idx1 == idx2 || p.idx2 == idx2 {
                continue;
            }
            let front = ix::at(pairs, 0);
            if pair_is_less(&front, &p) {
                ix::set(pairs, 0, p);
                ix::set(pairs, copy_to_idx, front);
            } else {
                ix::set(pairs, copy_to_idx, p);
            }
            copy_to_idx = copy_to_idx.saturating_add(1);
        }
        pairs.truncate(copy_to_idx);
    }
}

/// The cluster counts one [`combine_batch`] works within.
#[derive(Clone, Copy)]
pub(crate) struct CombineCounts {
    /// Clusters listed at the front of `clusters` when merging starts.
    pub(crate) num_clusters: usize,
    /// Entries of `symbols` that map an input to its cluster.
    pub(crate) symbols_size: usize,
    /// Merging stops once no more than this many clusters remain.
    pub(crate) max_clusters: usize,
}

/// Merges clusters until no merge pays or `max_clusters` remain.
///
/// Mirrors `BrotliHistogramCombine`. `symbols` maps every input histogram to
/// the cluster it belongs to and is rewritten as clusters merge; `clusters`
/// lists the surviving cluster indices. Returns how many clusters are left.
///
/// The block splitter clusters its blocks itself rather than through
/// [`cluster_histograms`], because it works from block lengths rather than a
/// prepared array, so this merge step is shared with it.
pub(crate) fn combine_batch<const N: usize>(
    queue: &mut PairQueue<'_, N>,
    symbols: &mut [u32],
    clusters: &mut [u32],
    counts: CombineCounts,
) -> usize {
    let mut num_clusters = counts.num_clusters;
    let mut cost_diff_threshold = 0.0f64;
    let mut min_cluster_size = 1usize;
    queue.pairs.clear();

    let listed = ix::head(clusters, num_clusters);
    for (idx1, &first) in listed.iter().enumerate() {
        for &second in ix::tail(listed, idx1.saturating_add(1)) {
            queue.compare_and_push(first, second);
        }
    }

    while num_clusters > min_cluster_size {
        let Some(&best) = queue.pairs.first() else {
            // Nothing left that pays: raise the bar so the loop ends.
            cost_diff_threshold = 1e99;
            min_cluster_size = counts.max_clusters;
            continue;
        };
        if best.cost_diff >= cost_diff_threshold {
            cost_diff_threshold = 1e99;
            min_cluster_size = counts.max_clusters;
            continue;
        }

        queue.merge(&best);
        for symbol in symbols.iter_mut().take(counts.symbols_size) {
            if *symbol == best.idx2 {
                *symbol = best.idx1;
            }
        }
        if let Some(at) = ix::head(clusters, num_clusters)
            .iter()
            .position(|&cluster| cluster == best.idx2)
        {
            crate::checked::copy_within(clusters, at.saturating_add(1)..num_clusters, at);
        }
        num_clusters = num_clusters.saturating_sub(1);

        queue.drop_pairs_touching(best.idx1, best.idx2);
        for &cluster in ix::head(clusters, num_clusters) {
            queue.compare_and_push(best.idx1, cluster);
        }
    }
    num_clusters
}

/// Returns what moving `histogram` into `candidate` would cost.
///
/// Mirrors `BrotliHistogramBitCostDistance`. The block splitter assigns its
/// blocks with it directly.
pub(crate) fn move_cost<const N: usize>(
    histogram: &Histogram<N>,
    candidate: &Histogram<N>,
    tmp: &mut Histogram<N>,
    data_size: usize,
) -> f64 {
    if histogram.total_count == 0 {
        return 0.0;
    }
    tmp.set_sum(histogram, candidate);
    population_cost(tmp, data_size) - candidate.bit_cost
}

/// Scratch for pricing a move, and the alphabet size it is priced over.
pub(crate) struct Pricer<'a, const N: usize> {
    /// Scratch histogram for the combined counts.
    pub(crate) tmp: &'a mut Histogram<N>,
    /// Alphabet size the histograms are priced over.
    pub(crate) data_size: usize,
}

/// Returns the cheapest of `clusters` to move `histogram` into, starting from
/// `best_out` and keeping the earlier choice on ties.
///
/// This is the inner loop of `BrotliHistogramRemap`, which the block splitter
/// also runs to assign its blocks.
#[inline]
pub(crate) fn cheapest_cluster<const N: usize>(
    histogram: &Histogram<N>,
    clusters: &[u32],
    mut best_out: u32,
    out: &[Histogram<N>],
    pricer: &mut Pricer<'_, N>,
) -> u32 {
    let mut best_bits = match out.get(u32_to_usize(best_out)) {
        Some(candidate) => move_cost(histogram, candidate, pricer.tmp, pricer.data_size),
        None => f64::INFINITY,
    };
    for &cluster in clusters {
        let Some(candidate) = out.get(u32_to_usize(cluster)) else {
            continue;
        };
        let bits = move_cost(histogram, candidate, pricer.tmp, pricer.data_size);
        if bits < best_bits {
            best_bits = bits;
            best_out = cluster;
        }
    }
    best_out
}

/// Assigns every input histogram to its cheapest cluster.
///
/// Mirrors `BrotliHistogramRemap`, including its preference for the cluster the
/// previous histogram chose when two are equally good, which is what makes the
/// resulting context map compress.
fn histogram_remap<const N: usize>(
    input: &[Histogram<N>],
    clusters: &[u32],
    out: &mut [Histogram<N>],
    pricer: &mut Pricer<'_, N>,
    symbols: &mut [u32],
) {
    let mut previous = symbols.first().copied().unwrap_or(0);
    for (histogram, slot) in input.iter().zip(symbols.iter_mut()) {
        previous = cheapest_cluster(histogram, clusters, previous, out, pricer);
        *slot = previous;
    }

    for &cluster in clusters {
        if let Some(histogram) = out.get_mut(u32_to_usize(cluster)) {
            histogram.clear();
        }
    }
    for (source, &symbol) in input.iter().zip(&*symbols) {
        if let Some(histogram) = out.get_mut(u32_to_usize(symbol)) {
            histogram.add_histogram(source);
        }
    }
}

/// Renumbers the surviving histograms into a dense range.
///
/// Mirrors `BrotliHistogramReindex`: after remapping, `symbols` points at
/// scattered indices; this compacts them so the first use of each comes in
/// increasing order, which is what the context-map encoder expects. Returns how
/// many distinct histograms remain.
fn histogram_reindex<const N: usize>(
    out: &mut [Histogram<N>],
    symbols: &mut [u32],
    length: usize,
    new_index: &mut Vec<u32>,
    reindexed: &mut Vec<Histogram<N>>,
) -> usize {
    new_index.clear();
    new_index.resize(length, u32::MAX);
    let mut next_index = 0u32;
    for &symbol in symbols.iter().take(length) {
        if let Some(slot) = new_index.get_mut(u32_to_usize(symbol))
            && *slot == u32::MAX
        {
            *slot = next_index;
            next_index = next_index.saturating_add(1);
        }
    }

    // Indices were assigned in first-appearance order, so the histograms are
    // appended in index order.
    reindexed.clear();
    crate::checked::reserve(reindexed, u32_to_usize(next_index));
    for slot in symbols.iter_mut().take(length) {
        let symbol = u32_to_usize(*slot);
        let index = ix::at(new_index, symbol);
        if u32_to_usize(index) == reindexed.len()
            && let Some(histogram) = out.get(symbol)
        {
            reindexed.push(histogram.clone());
        }
        *slot = index;
    }
    crate::checked::clone_into(out, reindexed);
    reindexed.len()
}

/// Histograms clustered in one batch of the first pass (`max_input_histograms`).
const MAX_INPUT_HISTOGRAMS: usize = 64;

/// What [`cluster_histograms`] prices over and how far it may reduce.
#[derive(Clone, Copy)]
pub(crate) struct ClusterLimits {
    /// Alphabet size the histograms are priced over.
    pub(crate) data_size: usize,
    /// Most histograms the result may keep.
    pub(crate) max_histograms: usize,
}

/// Clusters the `in_size` histograms in batches of sixty-four, leaving the
/// survivors of every batch listed at the front of `arena.clusters`. Returns
/// how many survived in all.
fn cluster_first_pass<const N: usize>(
    in_size: usize,
    limits: ClusterLimits,
    arena: &mut ClusterArena<N>,
    out: &mut [Histogram<N>],
    symbols: &mut [u32],
) -> usize {
    let mut num_clusters = 0usize;
    let mut index = 0usize;
    while index < in_size {
        let num_to_combine = in_size.saturating_sub(index).min(MAX_INPUT_HISTOGRAMS);
        let batch = ix::sub_mut(
            &mut arena.clusters,
            num_clusters..num_clusters.saturating_add(num_to_combine),
        );
        for (slot, id) in batch.iter_mut().zip(usize_low_u32(index)..) {
            *slot = id;
        }
        let num_new_clusters = combine_batch(
            &mut PairQueue {
                out,
                tmp: &mut arena.tmp,
                cluster_size: &mut arena.cluster_size,
                pairs: &mut arena.pairs,
                data_size: limits.data_size,
                max_num_pairs: MAX_INPUT_HISTOGRAMS * MAX_INPUT_HISTOGRAMS / 2,
            },
            ix::tail_mut(symbols, index),
            ix::tail_mut(&mut arena.clusters, num_clusters),
            CombineCounts {
                num_clusters: num_to_combine,
                symbols_size: num_to_combine,
                max_clusters: limits.max_histograms,
            },
        );
        num_clusters = num_clusters.saturating_add(num_new_clusters);
        index = index.saturating_add(MAX_INPUT_HISTOGRAMS);
    }
    num_clusters
}

/// Clusters `input` into at most `limits.max_histograms` histograms.
///
/// Mirrors `BrotliClusterHistograms`. Returns the number of histograms written
/// to `out`; `symbols` is filled with the histogram each input maps to.
///
/// The first pass clusters in batches of sixty-four, which bounds the quadratic
/// pair search; the second lets everything that survived compete.
pub(crate) fn cluster_histograms<const N: usize>(
    input: &[Histogram<N>],
    limits: ClusterLimits,
    arena: &mut ClusterArena<N>,
    out: &mut Vec<Histogram<N>>,
    symbols: &mut Vec<u32>,
) -> usize {
    let ClusterLimits {
        data_size,
        max_histograms,
    } = limits;
    let in_size = input.len();
    arena.cluster_size.clear();
    arena.cluster_size.resize(in_size, 1);
    arena.clusters.clear();
    arena.clusters.resize(in_size, 0);

    out.clear();
    crate::checked::reserve(out, in_size);
    symbols.clear();
    symbols.extend(0..usize_low_u32(in_size));
    out.extend(input.iter().map(|histogram| {
        let mut copy = histogram.clone();
        copy.bit_cost = population_cost(histogram, data_size);
        copy
    }));

    let mut num_clusters = cluster_first_pass(in_size, limits, arena, out, symbols);

    // The second pass caps the number of pairs it will keep: past that it
    // only tracks the single best.
    let max_num_pairs = num_clusters
        .saturating_mul(64)
        .min((num_clusters / 2).saturating_mul(num_clusters));
    num_clusters = combine_batch(
        &mut PairQueue {
            out,
            tmp: &mut arena.tmp,
            cluster_size: &mut arena.cluster_size,
            pairs: &mut arena.pairs,
            data_size,
            max_num_pairs,
        },
        symbols,
        &mut arena.clusters,
        CombineCounts {
            num_clusters,
            symbols_size: in_size,
            max_clusters: max_histograms,
        },
    );

    histogram_remap(
        input,
        ix::head(&arena.clusters, num_clusters),
        out,
        &mut Pricer {
            tmp: &mut arena.tmp,
            data_size,
        },
        symbols,
    );
    let final_size = histogram_reindex(
        out,
        symbols,
        in_size,
        &mut arena.new_index,
        &mut arena.reindexed,
    );
    out.truncate(final_size);
    final_size
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests;
