// SPDX-License-Identifier: MIT
//! Assigning each symbol of a stream the entropy code that codes it best.
//!
//! Ports `FindBlocks`, `RemapBlockIds` and `BuildBlockHistograms` from
//! `c/enc/block_splitter_inc.h` of the pinned reference (`google/brotli`
//! v1.2.0, commit `028fb5a`).

use crate::ix;
use crate::shared::fast_log::fast_log2;
use crate::shared::histogram::Histogram;
use crate::simd::Simd;

use super::{
    MAX_LITERAL_HISTOGRAMS, NO_HISTOGRAM, PROLOGUE_BASE, PROLOGUE_GROWTH, PROLOGUE_LENGTH,
    SplitArena, StreamParams, padded_histograms,
};
use crate::cast::{f64_to_u64, u32_to_usize, usize_to_f64, usize_to_u64};

/// Returns the bit cost of a symbol seen `count` times (`BitCost`).
///
/// An unseen symbol is priced below zero, which makes an entropy code that
/// never used it look better than one that did.
pub(super) fn bit_cost(count: u32) -> f64 {
    if count == 0 {
        -2.0
    } else {
        fast_log2(u32_to_usize(count))
    }
}

/// Borrowed rows for the block-assignment forward pass. Costs are finite,
/// histogram ids fit in a byte, and every symbol addresses a complete row.
pub(crate) struct BlockCosts<'a> {
    pub(crate) data: &'a [u16],
    pub(crate) block_switch_bitcost: f64,
    pub(crate) insert_cost: &'a [f64],
    pub(crate) cost: &'a mut [f64],
    pub(crate) switch_signal: &'a mut [u8],
    pub(crate) block_id: &'a mut [u8],
}

/// Scalar oracle, retaining the reference's operation and tie order.
#[cfg(test)]
pub(super) fn assign_blocks_scalar(input: BlockCosts<'_>) {
    let BlockCosts {
        data,
        block_switch_bitcost,
        insert_cost,
        cost,
        switch_signal,
        block_id,
    } = input;
    let num_histograms = cost.len();
    let bitmap_len = crate::checked::div_ceil(num_histograms, 8);
    for (byte_ix, &symbol) in data.iter().enumerate() {
        let ix = byte_ix * bitmap_len;
        let symbol = usize::from(symbol);
        let insert_cost_ix = symbol * num_histograms;
        let mut min_cost = 1e99f64;
        let mut block_switch_cost = block_switch_bitcost;

        let row = &insert_cost[insert_cost_ix..][..num_histograms];
        for (k, (slot, &price)) in cost.iter_mut().zip(row).enumerate() {
            *slot += price;
            if *slot < min_cost {
                min_cost = *slot;
                block_id[byte_ix] = k as u8;
            }
        }
        // Switching is cheaper near the start, which lets the partition adapt
        // quickly before the statistics settle.
        if byte_ix < PROLOGUE_LENGTH {
            block_switch_cost *= PROLOGUE_BASE
                + PROLOGUE_GROWTH * usize_to_f64(byte_ix) / usize_to_f64(PROLOGUE_LENGTH);
        }
        for (k, slot) in cost.iter_mut().enumerate() {
            *slot -= min_cost;
            if *slot >= block_switch_cost {
                *slot = block_switch_cost;
                switch_signal[ix + (k >> 3)] |= 1u8 << (k & 7);
            }
        }
    }
}

/// The running per-lane minima of one symbol's eight-lane cost scan.
struct LaneMinima {
    /// Smallest updated cost each lane has seen.
    minima: [f64; 8],
    /// Id of the histogram that set each lane's minimum.
    ids: [f64; 8],
    /// Id of the histogram each lane looks at next.
    chunk_ids: [f64; 8],
}

impl LaneMinima {
    /// Starts a scan: no lane has a minimum yet.
    #[inline]
    fn new() -> Self {
        Self {
            minima: [1e99f64; 8],
            // Histogram ids are below 256, so f64 lanes hold them exactly.
            ids: [NO_HISTOGRAM; 8],
            chunk_ids: [0., 1., 2., 3., 4., 5., 6., 7.],
        }
    }

    /// Adds `prices` to the eight costs in `values`, keeping each lane's
    /// first strict minimum.
    #[inline]
    fn add(&mut self, values: &mut [f64; 8], prices: &[f64; 8]) {
        let lanes = values
            .iter_mut()
            .zip(prices)
            .zip(self.minima.iter_mut().zip(&mut self.ids))
            .zip(&mut self.chunk_ids);
        for (((value, &price), (minimum, id)), chunk_id) in lanes {
            let updated = *value + price;
            *value = updated;
            if updated < *minimum {
                *minimum = updated;
                *id = *chunk_id;
            }
            *chunk_id += 8.0;
        }
    }

    /// Returns the smallest minimum and the smallest id that reached it.
    ///
    /// Each lane kept its first strict minimum; across lanes the smallest id
    /// among the equal minima wins, as in the scalar scan. Costs are never
    /// NaN, so both minima are exact.
    #[inline]
    fn best(&self) -> (f64, u64) {
        let min_cost = self.minima.iter().copied().fold(f64::INFINITY, f64::min);
        #[expect(
            clippy::float_cmp,
            reason = "picks the lanes that hold exactly the minimum, which reproduces the \
                      scalar scan's first-minimum tie rule"
        )]
        let best_id = self
            .minima
            .iter()
            .zip(&self.ids)
            .map(|(&m, &id)| if m == min_cost { id } else { NO_HISTOGRAM })
            .fold(f64::INFINITY, f64::min);
        (min_cost, f64_to_u64(best_id))
    }
}

/// Subtracts `min_cost` from eight costs, capping each at `switch_cost`, and
/// returns a bit per lane that reached the cap.
#[inline]
fn cap_lanes(values: &mut [f64; 8], min_cost: f64, switch_cost: f64) -> u8 {
    let mut switches = 0u8;
    let mut bit = 1u8;
    for value in values.iter_mut() {
        let delta = *value - min_cost;
        let switch = delta >= switch_cost;
        *value = if switch { switch_cost } else { delta };
        if switch {
            switches |= bit;
        }
        bit <<= 1;
    }
    switches
}

/// Adds the scalar tail of a price row, updating the running minimum.
/// `first_id` is the histogram id of the tail's first cost.
#[inline]
fn add_tail(cost: &mut [f64], prices: &[f64], first_id: usize, best: &mut (f64, u64)) {
    for (k, (slot, &price)) in cost.iter_mut().zip(prices).enumerate() {
        *slot += price;
        if *slot < best.0 {
            best.0 = *slot;
            best.1 = usize_to_u64(first_id.saturating_add(k));
        }
    }
}

/// Caps the scalar tail of the costs, setting switch bits from `first_id` on.
#[inline]
fn cap_tail(cost: &mut [f64], first_id: usize, min_cost: f64, switch_cost: f64, signal: &mut [u8]) {
    for (k, slot) in cost.iter_mut().enumerate() {
        *slot -= min_cost;
        if *slot < switch_cost {
            continue;
        }
        *slot = switch_cost;
        let id = first_id.saturating_add(k);
        if let Some(byte) = signal.get_mut(id >> 3) {
            *byte |= 1 << (id & 7);
        }
    }
}

/// Assigns histogram ids with the already-selected encoder token. Each lane
/// retains f64 addition/subtraction order; equal minima choose the first id.
pub(crate) fn assign_blocks<S: Simd>(simd: S, input: BlockCosts<'_>) {
    let _ = simd;
    let BlockCosts {
        data,
        block_switch_bitcost,
        insert_cost,
        cost,
        switch_signal,
        block_id,
    } = input;
    let num_histograms = cost.len();
    let bitmap_len = crate::checked::div_ceil(num_histograms, 8);
    // Rounded down to whole vectors of eight.
    let vector_end = num_histograms & !7;
    let Some((cost_vectors, cost_tail)) = cost.split_at_mut_checked(vector_end) else {
        return;
    };
    let cost_vectors = cost_vectors.as_chunks_mut::<8>().0;
    let rows = data
        .iter()
        .zip(block_id.iter_mut())
        .zip(crate::checked::chunks_exact_mut(switch_signal, bitmap_len));
    for (byte_ix, ((&symbol, id_slot), signal)) in rows.enumerate() {
        let row_start = usize::from(symbol).saturating_mul(num_histograms);
        let row = ix::sub(
            insert_cost,
            row_start..row_start.saturating_add(num_histograms),
        );
        let (row_vectors, row_tail) = row.split_at_checked(vector_end).unwrap_or_default();
        let mut lanes = LaneMinima::new();
        for (values, prices) in cost_vectors.iter_mut().zip(row_vectors.as_chunks::<8>().0) {
            lanes.add(values, prices);
        }
        let mut best = lanes.best();
        add_tail(cost_tail, row_tail, vector_end, &mut best);
        let (min_cost, best_id) = best;
        *id_slot = best_id.to_le_bytes()[0];
        let mut switch_cost = block_switch_bitcost;
        if byte_ix < PROLOGUE_LENGTH {
            switch_cost *= PROLOGUE_BASE
                + PROLOGUE_GROWTH * usize_to_f64(byte_ix) / usize_to_f64(PROLOGUE_LENGTH);
        }
        for (values, signal) in cost_vectors.iter_mut().zip(signal.iter_mut()) {
            *signal |= cap_lanes(values, min_cost, switch_cost);
        }
        cap_tail(cost_tail, vector_end, min_cost, switch_cost, signal);
    }
}

/// Fills `insert_cost` with the cost of each symbol under each code:
/// `log2(total) - log2(count)`, with an unseen symbol priced two bits above
/// the total. Rows are `lanes` wide; the padding past the histograms is zero.
fn fill_insert_costs<const N: usize>(
    histograms: &[Histogram<N>],
    alphabet_size: usize,
    lanes: usize,
    insert_cost: &mut [f64],
) {
    let num_histograms = histograms.len();
    let mut totals = [0f64; MAX_LITERAL_HISTOGRAMS];
    for (total, histogram) in totals.iter_mut().zip(histograms) {
        *total = fast_log2(histogram.total_count);
    }
    let insert_cost = ix::head_mut(insert_cost, alphabet_size.saturating_mul(lanes));
    for (symbol, row) in crate::checked::chunks_exact_mut(insert_cost, lanes).enumerate() {
        let Some((row, padding)) = row.split_at_mut_checked(num_histograms) else {
            continue;
        };
        for ((slot, &total), histogram) in row.iter_mut().zip(&totals).zip(histograms) {
            *slot = total - bit_cost(ix::at(&histogram.data, symbol));
        }
        padding.fill(0.0);
    }
}

/// Walks `block_id` back to front, switching codes only where the forward
/// pass marked it in `switch_signal`. Returns the number of blocks.
fn trace_back(block_id: &mut [u8], switch_signal: &[u8], bitmap_len: usize) -> usize {
    let mut num_blocks = 1usize;
    let Some((&mut last, earlier)) = block_id.split_last_mut() else {
        return num_blocks;
    };
    let mut cur_id = last;
    let signals = ix::head(switch_signal, earlier.len().saturating_mul(bitmap_len));
    let rows = crate::checked::chunks(signals, bitmap_len);
    for (id, row) in earlier.iter_mut().rev().zip(rows.rev()) {
        let mask = 1u8 << (cur_id & 7);
        if ix::at(row, usize::from(cur_id >> 3)) & mask != 0 && cur_id != *id {
            cur_id = *id;
            num_blocks = num_blocks.saturating_add(1);
        }
        *id = cur_id;
    }
    num_blocks
}

/// Assigns each symbol the entropy code that codes it most cheaply.
///
/// Mirrors `FindBlocks`. The forward pass keeps, for every code, how much
/// dearer arriving here with that code is than with the best one, capped at the
/// switch cost; reaching the cap marks a position where the trace-back must
/// switch. Reads the first `num_histograms` of `arena.histograms` and writes
/// `arena.block_ids`. Returns the number of blocks.
pub(super) fn find_blocks<const N: usize>(
    backend: crate::backend::Backend,
    data: &[u16],
    stream: &StreamParams,
    num_histograms: usize,
    arena: &mut SplitArena<N>,
) -> usize {
    let length = data.len();
    let bitmap_len = crate::checked::div_ceil(num_histograms, 8);

    if num_histograms <= 1 {
        ix::head_mut(&mut arena.block_ids, length).fill(0);
        return 1;
    }

    // Rows are padded to whole vectors so the kernel runs no scalar tail. A
    // padding lane costs NaN: it never undercuts the minimum and never
    // reaches the switch cost, so it changes no id and sets no switch bit.
    let lanes = padded_histograms(num_histograms);
    fill_insert_costs(
        ix::head(&arena.histograms, num_histograms),
        stream.alphabet_size,
        lanes,
        &mut arena.insert_cost,
    );

    let cost = ix::head_mut(&mut arena.cost, lanes);
    ix::head_mut(cost, num_histograms).fill(0.0);
    ix::tail_mut(cost, num_histograms).fill(f64::NAN);
    ix::head_mut(&mut arena.switch_signal, length.saturating_mul(bitmap_len)).fill(0);
    let costs = BlockCosts {
        data,
        block_switch_bitcost: stream.block_switch_cost,
        insert_cost: &arena.insert_cost,
        cost,
        switch_signal: &mut arena.switch_signal,
        block_id: &mut arena.block_ids,
    };
    crate::simd::dispatch!(backend, simd => assign_blocks(simd, costs));

    trace_back(
        ix::head_mut(&mut arena.block_ids, length),
        &arena.switch_signal,
        bitmap_len,
    )
}

/// Renumbers block ids into a dense range (`RemapBlockIds`).
///
/// Returns how many distinct ids remain.
pub(super) fn remap_block_ids(
    block_ids: &mut [u8],
    new_id: &mut [u16],
    num_histograms: usize,
) -> usize {
    const INVALID_ID: u16 = 256;
    ix::head_mut(new_id, num_histograms).fill(INVALID_ID);
    let mut next_id = 0u16;
    for &id in block_ids.iter() {
        if let Some(slot) = new_id.get_mut(usize::from(id))
            && *slot == INVALID_ID
        {
            *slot = next_id;
            next_id = next_id.saturating_add(1);
        }
    }
    for id in block_ids.iter_mut() {
        *id = ix::at(new_id, usize::from(*id)).to_le_bytes()[0];
    }
    usize::from(next_id)
}

/// Rebuilds the entropy codes from the assignment just made.
pub(super) fn build_block_histograms<const N: usize>(
    data: &[u16],
    block_ids: &[u8],
    num_histograms: usize,
    histograms: &mut [Histogram<N>],
) {
    histograms
        .iter_mut()
        .take(num_histograms)
        .for_each(Histogram::clear);
    for (&symbol, &id) in data.iter().zip(block_ids) {
        if let Some(histogram) = histograms.get_mut(usize::from(id)) {
            histogram.add(usize::from(symbol));
        }
    }
}
