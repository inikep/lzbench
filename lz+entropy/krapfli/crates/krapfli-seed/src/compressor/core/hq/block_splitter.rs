// SPDX-License-Identifier: MIT
//! Partitioning a meta-block's symbol streams, the high-quality way.
//!
//! Ports `c/enc/block_splitter.c` and `c/enc/block_splitter_inc.h` from the
//! pinned reference (`google/brotli` v1.2.0, commit `028fb5a`).
//!
//! The greedy splitter decides each boundary as it passes it. This one sees the
//! whole stream: it seeds a handful of entropy codes from random samples,
//! refines them, then solves for the cheapest assignment of codes to symbols by
//! dynamic programming, repeats that a few times, and finally clusters the
//! resulting blocks down to the number of block types the format allows.
//!
//! The sampling is pseudo-random, seeded at seven with the reference's
//! multiplier, and the sequence is part of the output: change it and a
//! different partition falls out.

mod assign;
mod clustering;

use alloc::vec::Vec;

use self::assign::{build_block_histograms, find_blocks, remap_block_ids};
use self::clustering::cluster_blocks;
use super::cluster::HistogramPair;
use super::metablock::MetaBlockInput;
use crate::cast::{u32_to_usize, usize_low_u32};
use crate::ix;
use crate::shared::block_split::BlockSplit;
use crate::shared::command::Command;
use crate::shared::constants::{NUM_COMMAND_SYMBOLS, NUM_LITERAL_SYMBOLS};
use crate::shared::distance::NUM_HISTOGRAM_DISTANCE_SYMBOLS;
use crate::shared::histogram::Histogram;
use crate::shared::metablock::MetaBlockSplit;

/// Most histograms the literal stream is seeded with (`kMaxLiteralHistograms`).
const MAX_LITERAL_HISTOGRAMS: usize = 100;

/// Most histograms the command and distance streams are seeded with
/// (`kMaxCommandHistograms`).
const MAX_COMMAND_HISTOGRAMS: usize = 50;

/// What switching literal block type is priced at (`kLiteralBlockSwitchCost`).
const LITERAL_BLOCK_SWITCH_COST: f64 = 28.1;

/// What switching command block type is priced at.
const COMMAND_BLOCK_SWITCH_COST: f64 = 13.5;

/// What switching distance block type is priced at.
const DISTANCE_BLOCK_SWITCH_COST: f64 = 14.6;

/// Symbols each literal sample covers (`kLiteralStrideLength`).
const LITERAL_STRIDE_LENGTH: usize = 70;

/// Symbols each command sample covers.
const COMMAND_STRIDE_LENGTH: usize = 40;

/// Symbols each distance sample covers.
const DISTANCE_STRIDE_LENGTH: usize = 40;

/// Literals one seeded histogram is expected to cover.
const SYMBOLS_PER_LITERAL_HISTOGRAM: usize = 544;

/// Commands one seeded histogram is expected to cover.
const SYMBOLS_PER_COMMAND_HISTOGRAM: usize = 530;

/// Distances one seeded histogram is expected to cover.
const SYMBOLS_PER_DISTANCE_HISTOGRAM: usize = 544;

/// Shortest stream that is worth splitting at all.
const MIN_LENGTH_FOR_BLOCK_SPLITTING: usize = 128;

/// Refinement passes per unit of stream length (`kIterMulForRefining`).
const ITER_MUL_FOR_REFINING: usize = 2;

/// Refinement passes every stream gets regardless (`kMinItersForRefining`).
const MIN_ITERS_FOR_REFINING: usize = 100;

/// Blocks clustered together in one batch (`HISTOGRAMS_PER_BATCH`).
const HISTOGRAMS_PER_BATCH: usize = 64;

/// Clusters one batch is expected to yield (`CLUSTERS_PER_BATCH`).
const CLUSTERS_PER_BATCH: usize = 16;

/// Bytes of the stream over which switching is discounted.
const PROLOGUE_LENGTH: usize = 2000;

/// How much the switch discount grows over the prologue.
///
/// krapfli-seed fix: C computes `0.77 + 0.07 * (double)byte_ix / 2000`,
/// that is `(0.07 * byte_ix) / 2000`. mbrotli multiplied by a precomputed
/// `0.07 / 2000`, which rounds differently and changed literal block splits
/// on some inputs at quality 11.
const PROLOGUE_GROWTH: f64 = 0.07;

/// Base of the switch discount at the very first byte.
const PROLOGUE_BASE: f64 = 0.77;

/// The id lane of a vector minimum no histogram has claimed yet.
///
/// Larger than every real id, and it converts to `u64::MAX`, the id the
/// vector scan reports when no histogram undercut the `1e99` start.
const NO_HISTOGRAM: f64 = f64::INFINITY;

/// Histogram costs the forward pass (`assign::assign_blocks`) updates per vector.
const COST_LANES: usize = 8;

/// Rounds a histogram count up to whole cost vectors.
///
/// [`find_blocks`] lays its cost rows out at this width, so the vector kernel
/// never falls back to its scalar tail.
const fn padded_histograms(num_histograms: usize) -> usize {
    num_histograms.next_multiple_of(COST_LANES)
}

/// The reference's pseudo-random generator (`MyRand`).
///
/// Seeded at seven, where its period is `1 << 29`; the sequence decides which
/// stretches of the stream seed the entropy codes, so it is part of the output.
struct Rand(u32);

impl Rand {
    /// Returns the next value, advancing the state.
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(16807);
        self.0
    }
}

/// Scratch storage the splitter reuses across meta-blocks and streams.
pub(crate) struct SplitArena<const N: usize> {
    histograms: Vec<Histogram<N>>,
    tmp: Histogram<N>,
    insert_cost: Vec<f64>,
    cost: Vec<f64>,
    switch_signal: Vec<u8>,
    block_ids: Vec<u8>,
    new_id: Vec<u16>,
    histogram_symbols: Vec<u32>,
    block_lengths: Vec<u32>,
    sizes: [u32; HISTOGRAMS_PER_BATCH],
    new_clusters: [u32; HISTOGRAMS_PER_BATCH],
    symbols: [u32; HISTOGRAMS_PER_BATCH],
    remap: [u32; HISTOGRAMS_PER_BATCH],
    all_histograms: Vec<Histogram<N>>,
    cluster_size: Vec<u32>,
    batch: Vec<Histogram<N>>,
    pairs: Vec<HistogramPair>,
    clusters: Vec<u32>,
    new_index: Vec<u32>,
    assign: Histogram<N>,
}

impl<const N: usize> SplitArena<N> {}

impl<const N: usize> Default for SplitArena<N> {
    /// Returns empty scratch storage.
    fn default() -> Self {
        Self {
            histograms: Vec::new(),
            tmp: Histogram::default(),
            insert_cost: Vec::new(),
            cost: Vec::new(),
            switch_signal: Vec::new(),
            block_ids: Vec::new(),
            new_id: Vec::new(),
            histogram_symbols: Vec::new(),
            block_lengths: Vec::new(),
            sizes: [0; HISTOGRAMS_PER_BATCH],
            new_clusters: [0; HISTOGRAMS_PER_BATCH],
            symbols: [0; HISTOGRAMS_PER_BATCH],
            remap: [0; HISTOGRAMS_PER_BATCH],
            all_histograms: Vec::new(),
            cluster_size: Vec::new(),
            batch: Vec::new(),
            pairs: Vec::new(),
            clusters: Vec::new(),
            new_index: Vec::new(),
            assign: Histogram::default(),
        }
    }
}

/// Seeds `num_histograms` entropy codes from evenly spread samples.
///
/// Mirrors `InitialEntropyCodes`: one sample per histogram, at a position
/// jittered within its share of the stream.
fn initial_entropy_codes<const N: usize>(
    data: &[u16],
    stride: usize,
    num_histograms: usize,
    histograms: &mut [Histogram<N>],
) {
    let length = data.len();
    let mut seed = Rand(7);
    let block_length = length.checked_div(num_histograms).unwrap_or(0);
    histograms
        .iter_mut()
        .take(num_histograms)
        .for_each(Histogram::clear);
    for (index, histogram) in histograms.iter_mut().enumerate().take(num_histograms) {
        let mut pos = length
            .saturating_mul(index)
            .checked_div(num_histograms)
            .unwrap_or(0);
        if index != 0 && block_length != 0 {
            let jitter = u32_to_usize(seed.next())
                .checked_rem(block_length)
                .unwrap_or(0);
            pos = pos.saturating_add(jitter);
        }
        if pos.saturating_add(stride) >= length {
            pos = length.saturating_sub(stride.saturating_add(1));
        }
        let end = pos.saturating_add(stride).min(length);
        histogram.add_vector(ix::sub(data, pos..end));
    }
}

/// Folds more random samples into the seeded codes (`RefineEntropyCodes`).
fn refine_entropy_codes<const N: usize>(
    data: &[u16],
    stride: usize,
    num_histograms: usize,
    histograms: &mut [Histogram<N>],
    tmp: &mut Histogram<N>,
) {
    let length = data.len();
    let iters = ITER_MUL_FOR_REFINING
        .saturating_mul(length)
        .checked_div(stride)
        .unwrap_or(0)
        .saturating_add(MIN_ITERS_FOR_REFINING);
    let iters = crate::checked::div_ceil(iters, num_histograms).saturating_mul(num_histograms);
    let mut seed = Rand(7);
    for iter in 0..iters {
        tmp.clear();
        // One random sample per iteration (`RandomSample`).
        let mut pos = 0usize;
        let sample = if stride >= length {
            length
        } else {
            pos = u32_to_usize(seed.next())
                .checked_rem(length.saturating_sub(stride).saturating_add(1))
                .unwrap_or(0);
            stride
        };
        tmp.add_vector(ix::sub(data, pos..pos.saturating_add(sample)));
        if let Some(histogram) = iter
            .checked_rem(num_histograms)
            .and_then(|index| histograms.get_mut(index))
        {
            histogram.add_histogram(tmp);
        }
    }
}

/// How one symbol stream is split: its alphabet, how densely it is sampled
/// and what switching block type costs in it.
#[derive(Clone, Copy)]
pub(super) struct StreamParams {
    /// Symbols the stream's alphabet has.
    pub(super) alphabet_size: usize,
    /// Symbols one seeded histogram is expected to cover.
    pub(super) symbols_per_histogram: usize,
    /// Most histograms the stream is seeded with.
    pub(super) max_histograms: usize,
    /// Symbols each sample covers.
    pub(super) sampling_stride_length: usize,
    /// What switching block type is priced at.
    pub(super) block_switch_cost: f64,
}

/// How the literal stream is split.
const LITERAL_STREAM: StreamParams = StreamParams {
    alphabet_size: NUM_LITERAL_SYMBOLS,
    symbols_per_histogram: SYMBOLS_PER_LITERAL_HISTOGRAM,
    max_histograms: MAX_LITERAL_HISTOGRAMS,
    sampling_stride_length: LITERAL_STRIDE_LENGTH,
    block_switch_cost: LITERAL_BLOCK_SWITCH_COST,
};

/// How the command stream is split.
const COMMAND_STREAM: StreamParams = StreamParams {
    alphabet_size: NUM_COMMAND_SYMBOLS,
    symbols_per_histogram: SYMBOLS_PER_COMMAND_HISTOGRAM,
    max_histograms: MAX_COMMAND_HISTOGRAMS,
    sampling_stride_length: COMMAND_STRIDE_LENGTH,
    block_switch_cost: COMMAND_BLOCK_SWITCH_COST,
};

/// How the distance stream is split.
const DISTANCE_STREAM: StreamParams = StreamParams {
    alphabet_size: NUM_HISTOGRAM_DISTANCE_SYMBOLS,
    symbols_per_histogram: SYMBOLS_PER_DISTANCE_HISTOGRAM,
    max_histograms: MAX_COMMAND_HISTOGRAMS,
    sampling_stride_length: DISTANCE_STRIDE_LENGTH,
    block_switch_cost: DISTANCE_BLOCK_SWITCH_COST,
};

/// What every stream of one meta-block is split with.
#[derive(Clone, Copy)]
struct SplitRun {
    /// The SIMD backend the forward pass runs on.
    backend: crate::backend::Backend,
    /// How many times the codes are refined.
    iterations: usize,
}

/// Splits one symbol stream (`SplitByteVector`).
fn split_byte_vector<const N: usize>(
    run: SplitRun,
    stream: &StreamParams,
    data: &[u16],
    arena: &mut SplitArena<N>,
    split: &mut BlockSplit,
) {
    let length = data.len();
    // One histogram per share of symbols, capped: the cap leaves room for the
    // context-aware clustering that follows, which this pass cannot see.
    let mut num_histograms = length
        .checked_div(stream.symbols_per_histogram)
        .unwrap_or(0)
        .saturating_add(1)
        .min(stream.max_histograms);

    if length == 0 {
        split.num_types = 1;
        return;
    }
    if length < MIN_LENGTH_FOR_BLOCK_SPLITTING {
        split.num_types = 1;
        split.types.push(0);
        split.lengths.push(usize_low_u32(length));
        split.num_blocks = split.types.len();
        return;
    }

    arena.histograms.resize(
        arena.histograms.len().max(num_histograms),
        Histogram::default(),
    );
    initial_entropy_codes(
        data,
        stream.sampling_stride_length,
        num_histograms,
        &mut arena.histograms,
    );
    refine_entropy_codes(
        data,
        stream.sampling_stride_length,
        num_histograms,
        &mut arena.histograms,
        &mut arena.tmp,
    );

    // `find_blocks` writes every id, cost, insertion cost and switch bit it
    // reads, and `remap_block_ids` every new id, so a buffer kept from an
    // earlier block needs sizing, not clearing.
    let bitmaplen = crate::checked::div_ceil(num_histograms, 8);
    arena.block_ids.resize(length, 0);
    arena.insert_cost.resize(
        stream
            .alphabet_size
            .saturating_mul(padded_histograms(num_histograms)),
        0.0,
    );
    arena.cost.resize(padded_histograms(num_histograms), 0.0);
    arena
        .switch_signal
        .resize(length.saturating_mul(bitmaplen), 0);
    arena.new_id.resize(num_histograms, 0);

    let mut num_blocks = 0usize;
    for _ in 0..run.iterations {
        num_blocks = find_blocks(run.backend, data, stream, num_histograms, arena);
        num_histograms = remap_block_ids(&mut arena.block_ids, &mut arena.new_id, num_histograms);
        build_block_histograms(
            data,
            &arena.block_ids,
            num_histograms,
            &mut arena.histograms,
        );
    }

    cluster_blocks(data, num_blocks, stream.alphabet_size, arena, split);
}

/// Everything the three splitters share, allocated once per stream.
#[derive(Default)]
pub(crate) struct BlockSplitter {
    literals: Vec<u16>,
    commands: Vec<u16>,
    distances: Vec<u16>,
    literal_arena: SplitArena<NUM_LITERAL_SYMBOLS>,
    command_arena: SplitArena<NUM_COMMAND_SYMBOLS>,
    distance_arena: SplitArena<NUM_HISTOGRAM_DISTANCE_SYMBOLS>,
}

impl BlockSplitter {
    /// Splits all three symbol streams of a meta-block (`BrotliSplitBlock`)
    /// into `mb`'s three partitions.
    pub(crate) fn split(
        &mut self,
        input: &MetaBlockInput<'_>,
        commands: &[Command],
        mb: &mut MetaBlockSplit,
    ) {
        let run = SplitRun {
            backend: input.backend,
            iterations: input.params.split_iterations(),
        };

        // Literals, gathered into one contiguous run.
        self.literals.clear();
        let mask = input.mask;
        let mut from_pos = input.pos & mask;
        for command in commands {
            let insert_len = u32_to_usize(command.insert_len);
            self.literals.extend(
                (from_pos..from_pos.saturating_add(insert_len))
                    .map(|offset| u16::from(ix::at(input.data, offset & mask))),
            );
            // Ring positions are modular, as in the reference.
            from_pos = from_pos
                .wrapping_add(insert_len)
                .wrapping_add(u32_to_usize(command.copy_len()))
                & mask;
        }
        split_byte_vector(
            run,
            &LITERAL_STREAM,
            &self.literals,
            &mut self.literal_arena,
            &mut mb.literal_split,
        );
        // Freed as `SplitByteVector` frees its scratch, so that the peak stays
        // the reference's: the literal arena alone holds a bit set per literal.
        self.literals = Vec::new();
        self.literal_arena = SplitArena::default();

        // Command prefix codes.
        self.commands.clear();
        self.commands
            .extend(commands.iter().map(|command| command.cmd_prefix));
        split_byte_vector(
            run,
            &COMMAND_STREAM,
            &self.commands,
            &mut self.command_arena,
            &mut mb.command_split,
        );
        self.commands = Vec::new();
        self.command_arena = SplitArena::default();

        // Distance prefix codes, from the commands that carry one.
        self.distances.clear();
        self.distances.extend(
            commands
                .iter()
                .filter(|command| command.has_distance())
                .map(Command::distance_code),
        );
        split_byte_vector(
            run,
            &DISTANCE_STREAM,
            &self.distances,
            &mut self.distance_arena,
            &mut mb.distance_split,
        );
        self.distances = Vec::new();
        self.distance_arena = SplitArena::default();
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests;
