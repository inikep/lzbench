// SPDX-License-Identifier: MIT
//! Clustering a stream's blocks down to the block types the format allows.
//!
//! Ports `ClusterBlocks` from `c/enc/block_splitter_inc.h` of the pinned
//! reference (`google/brotli` v1.2.0, commit `028fb5a`).

use crate::ix;
use crate::shared::bit_cost::population_cost;
use crate::shared::block_split::{BlockSplit, MAX_NUMBER_OF_BLOCK_TYPES};
use crate::shared::histogram::Histogram;

use super::super::cluster::{CombineCounts, PairQueue, Pricer, cheapest_cluster, combine_batch};
use super::{CLUSTERS_PER_BATCH, HISTOGRAMS_PER_BATCH, SplitArena};
use crate::cast::{u32_to_usize, usize_low_u32};

/// Clusters the blocks down to at most 256 types and writes the split.
///
/// Mirrors `ClusterBlocks`. Blocks are pre-clustered in batches of sixty-four,
/// then everything that survived competes; finally every block is assigned the
/// cheapest surviving histogram, preferring the one its predecessor chose.
/// The block of each symbol is read from `arena.block_ids`.
pub(super) fn cluster_blocks<const N: usize>(
    data: &[u16],
    num_blocks: usize,
    alphabet_size: usize,
    arena: &mut SplitArena<N>,
    split: &mut BlockSplit,
) {
    prepare(data.len(), num_blocks, arena);
    let num_clusters = cluster_batches(data, num_blocks, alphabet_size, arena);

    // Everything that survived the batches now competes.
    let max_num_pairs = num_clusters
        .saturating_mul(64)
        .min((num_clusters / 2).saturating_mul(num_clusters));
    arena.clusters.clear();
    arena.clusters.extend(0..usize_low_u32(num_clusters));
    let num_final_clusters = combine_batch(
        &mut PairQueue {
            out: &mut arena.all_histograms,
            tmp: &mut arena.tmp,
            cluster_size: &mut arena.cluster_size,
            pairs: &mut arena.pairs,
            data_size: alphabet_size,
            max_num_pairs,
        },
        &mut arena.histogram_symbols,
        &mut arena.clusters,
        CombineCounts {
            num_clusters,
            symbols_size: num_blocks,
            max_clusters: MAX_NUMBER_OF_BLOCK_TYPES,
        },
    );

    assign_final_histograms(data, num_clusters, num_final_clusters, alphabet_size, arena);
    write_split(arena, split);
}

/// Sizes the scratch for `num_blocks` blocks and turns the run of block ids
/// into a list of block lengths.
fn prepare<const N: usize>(length: usize, num_blocks: usize, arena: &mut SplitArena<N>) {
    arena.histogram_symbols.clear();
    arena.histogram_symbols.resize(num_blocks, 0);
    // Every block length is written from the runs of ids below.
    arena.block_lengths.resize(num_blocks, 0);
    arena.sizes.fill(0);
    arena.new_clusters.fill(0);
    arena.symbols.fill(0);
    arena.remap.fill(0);
    arena.all_histograms.clear();
    arena.cluster_size.clear();
    // Every batch slot in use is cleared before it is filled, so a kept slot
    // needs no reset here: only growth creates histograms.
    arena
        .batch
        .resize(num_blocks.min(HISTOGRAMS_PER_BATCH), Histogram::default());

    let runs = ix::head(&arena.block_ids, length).chunk_by(|left, right| left == right);
    for (block_length, run) in arena.block_lengths.iter_mut().zip(runs) {
        *block_length = usize_low_u32(run.len());
    }

    let expected_num_clusters = CLUSTERS_PER_BATCH
        .saturating_mul(crate::checked::div_ceil(num_blocks, HISTOGRAMS_PER_BATCH));
    crate::checked::reserve(&mut arena.all_histograms, expected_num_clusters);
    crate::checked::reserve(&mut arena.cluster_size, expected_num_clusters);
}

/// Fills the batch with the histograms of the `count` blocks from `first`
/// on, whose symbols start at `pos`. Returns where the next block starts.
fn fill_batch<const N: usize>(
    data: &[u16],
    mut pos: usize,
    blocks: core::ops::Range<usize>,
    alphabet_size: usize,
    arena: &mut SplitArena<N>,
) -> usize {
    let slots = ix::sub(&arena.block_lengths, blocks)
        .iter()
        .zip(arena.batch.iter_mut())
        .zip(arena.new_clusters.iter_mut())
        .zip(arena.symbols.iter_mut().zip(arena.sizes.iter_mut()));
    for (j, (((&block_length, histogram), new_cluster), (symbol, size))) in slots.enumerate() {
        let block_length = u32_to_usize(block_length);
        let end = pos.saturating_add(block_length);
        histogram.clear();
        histogram.add_vector(ix::sub(data, pos..end));
        pos = end;
        histogram.bit_cost = population_cost(histogram, alphabet_size);
        *new_cluster = usize_low_u32(j);
        *symbol = usize_low_u32(j);
        *size = 1;
    }
    pos
}

/// Pre-clusters the blocks in batches of sixty-four, collecting every batch's
/// survivors in `arena.all_histograms`. Returns how many survived in all.
fn cluster_batches<const N: usize>(
    data: &[u16],
    num_blocks: usize,
    alphabet_size: usize,
    arena: &mut SplitArena<N>,
) -> usize {
    let mut num_clusters = 0usize;
    let mut pos = 0usize;
    let mut index = 0usize;
    while index < num_blocks {
        let num_to_combine = num_blocks.saturating_sub(index).min(HISTOGRAMS_PER_BATCH);
        let blocks = index..index.saturating_add(num_to_combine);
        pos = fill_batch(data, pos, blocks.clone(), alphabet_size, arena);
        let num_new_clusters = combine_batch(
            &mut PairQueue {
                out: &mut arena.batch,
                tmp: &mut arena.tmp,
                cluster_size: &mut arena.sizes,
                pairs: &mut arena.pairs,
                data_size: alphabet_size,
                max_num_pairs: HISTOGRAMS_PER_BATCH * HISTOGRAMS_PER_BATCH / 2,
            },
            &mut arena.symbols,
            &mut arena.new_clusters,
            CombineCounts {
                num_clusters: num_to_combine,
                symbols_size: num_to_combine,
                max_clusters: HISTOGRAMS_PER_BATCH,
            },
        );
        let survivors = ix::head(&arena.new_clusters, num_new_clusters);
        for (j, &cluster) in survivors.iter().enumerate() {
            let cluster = u32_to_usize(cluster);
            let Some(histogram) = arena.batch.get(cluster) else {
                continue;
            };
            arena.all_histograms.push(histogram.clone());
            arena.cluster_size.push(ix::at(&arena.sizes, cluster));
            ix::set(&mut arena.remap, cluster, usize_low_u32(j));
        }
        let symbols = ix::head(&arena.symbols, num_to_combine);
        for (slot, &symbol) in ix::sub_mut(&mut arena.histogram_symbols, blocks)
            .iter_mut()
            .zip(symbols)
        {
            let remapped = u32_to_usize(ix::at(&arena.remap, u32_to_usize(symbol)));
            *slot = usize_low_u32(num_clusters.saturating_add(remapped));
        }
        num_clusters = num_clusters.saturating_add(num_new_clusters);
        index = index.saturating_add(HISTOGRAMS_PER_BATCH);
    }
    num_clusters
}

/// Assigns each block the cheapest of the final histograms, and numbers the
/// histograms in order of first use.
fn assign_final_histograms<const N: usize>(
    data: &[u16],
    num_clusters: usize,
    num_final_clusters: usize,
    alphabet_size: usize,
    arena: &mut SplitArena<N>,
) {
    let SplitArena {
        block_lengths,
        assign,
        histogram_symbols,
        all_histograms,
        tmp,
        clusters,
        new_index,
        ..
    } = arena;
    new_index.clear();
    new_index.resize(num_clusters, u32::MAX);
    let final_clusters = ix::head(clusters, num_final_clusters);
    let mut pricer = Pricer {
        tmp,
        data_size: alphabet_size,
    };
    let mut pos = 0usize;
    let mut next_index = 0u32;
    // Among equally good histograms the reference prefers the one the
    // previous block used, which makes the block-type stream cheap.
    let mut previous = histogram_symbols.first().copied().unwrap_or(0);
    for (&block_length, slot) in block_lengths.iter().zip(histogram_symbols.iter_mut()) {
        let end = pos.saturating_add(u32_to_usize(block_length));
        assign.clear();
        assign.add_vector(ix::sub(data, pos..end));
        pos = end;
        previous = cheapest_cluster(
            assign,
            final_clusters,
            previous,
            all_histograms,
            &mut pricer,
        );
        *slot = previous;
        if let Some(index) = new_index.get_mut(u32_to_usize(previous))
            && *index == u32::MAX
        {
            *index = next_index;
            next_index = next_index.saturating_add(1);
        }
    }
}

/// Writes the partition out, merging neighbours that ended up sharing a type.
fn write_split<const N: usize>(arena: &SplitArena<N>, split: &mut BlockSplit) {
    split.types.clear();
    split.lengths.clear();
    let mut cur_length = 0u32;
    let mut max_type = 0u8;
    let symbols = &arena.histogram_symbols;
    for (index, (&symbol, &block_length)) in symbols.iter().zip(&arena.block_lengths).enumerate() {
        cur_length = cur_length.saturating_add(block_length);
        if symbols.get(index.saturating_add(1)) == Some(&symbol) {
            continue;
        }
        let id = ix::at(&arena.new_index, u32_to_usize(symbol)).to_le_bytes()[0];
        split.types.push(id);
        split.lengths.push(cur_length);
        max_type = max_type.max(id);
        cur_length = 0;
    }
    split.num_blocks = split.types.len();
    split.num_types = usize::from(max_type).saturating_add(1);
}
