// SPDX-License-Identifier: MIT
//! What the dynamic program believes each command would cost.
//!
//! Ports `ZopfliCostModel` and its two initialisers from
//! `c/enc/backward_references_hq.c` of the pinned reference (`google/brotli`
//! v1.2.0, commit `028fb5a`).
//!
//! Everything here is `f32`, in the reference's operation order, because the
//! dynamic program compares these numbers with a strict `<` and a difference in
//! the last bit changes which command it picks. Two details carry that weight
//! and are easy to lose in translation:
//!
//! * `FastLog2` returns a `double` in the reference and is narrowed to `f32`
//!   at each use, so the intermediate is computed at full width and rounded
//!   once.
//! * The cumulative literal costs are built with an explicit carry, which
//!   recovers the precision a running `f32` sum would throw away. The carry is
//!   not an optimisation: remove it and the prices drift, and with them the
//!   chosen commands.

use alloc::boxed::Box;
use alloc::vec::Vec;

use super::literal_cost::{LiteralCostArena, RingSpan, bump, estimate_bit_costs_for_literals};
use super::nodes::INFINITY;
use crate::cast::{f64_to_f32, u32_to_usize, usize_low_u16};
use crate::ix::{at, head, head_mut, sub_mut, tail, tail_mut};
use crate::shared::command::{Command, combine_length_codes, insert_length_code};
use crate::shared::constants::{NUM_COMMAND_SYMBOLS, NUM_LITERAL_SYMBOLS};
use crate::shared::distance::NUM_HISTOGRAM_DISTANCE_SYMBOLS;
use crate::shared::fast_log::fast_log2;
use crate::shared::fixed::fixed_table;

/// Prior the literal-cost model uses for command symbols: `log2(11 + symbol)`.
const COMMAND_PRIOR_OFFSET: usize = 11;

/// Prior the literal-cost model uses for distance symbols: `log2(20 + symbol)`.
const DISTANCE_PRIOR_OFFSET: usize = 20;

/// Short blocks cannot amortize preparing every reachable command-price row.
const COMMAND_PRICE_CACHE_MIN_BYTES: usize = 128;

/// Turns a histogram into per-symbol costs (`SetCost`).
///
/// A symbol that never occurred is priced as if it had, at the cost of two
/// extra bits; for a non-literal histogram the missing symbols are also counted
/// into the total first, which makes an unused symbol dearer the more of them
/// there are.
fn set_cost(histogram: &[u32], literal_histogram: bool, cost: &mut [f32]) {
    let sum = histogram
        .iter()
        .map(|&count| u32_to_usize(count))
        .fold(0usize, usize::saturating_add);
    let log2sum = f64_to_f32(fast_log2(sum));

    let mut missing_symbol_sum = sum;
    if !literal_histogram {
        missing_symbol_sum = missing_symbol_sum
            .saturating_add(histogram.iter().filter(|&&count| count == 0).count());
    }
    let missing_symbol_cost = f64_to_f32(fast_log2(missing_symbol_sum)) + 2.0;

    for (slot, &count) in cost.iter_mut().zip(histogram) {
        if count == 0 {
            *slot = missing_symbol_cost;
            continue;
        }
        // Shannon bits for this symbol, floored at one: no prefix code can
        // spend less.
        let bits = log2sum - f64_to_f32(fast_log2(u32_to_usize(count)));
        *slot = if bits < 1.0 { 1.0 } else { bits };
    }
}

/// The prices the dynamic program decides on (`ZopfliCostModel`).
pub(crate) struct ZopfliCostModel {
    /// Command-symbol prices, followed by two 32-slot copy-code rows per
    /// reachable insert code. A symbol-only length selects stack scratch.
    cost_cmd: Vec<f32>,
    cost_dist: Vec<f32>,
    /// Cumulative literal cost: `literal_costs[to] - literal_costs[from]` is
    /// what coding `from..to` as literals would cost.
    literal_costs: Vec<f32>,
    min_cost_cmd: f32,
    distance_histogram_size: usize,
    histogram_literal: Box<[u32; NUM_LITERAL_SYMBOLS]>,
    histogram_cmd: Box<[u32; NUM_COMMAND_SYMBOLS]>,
    histogram_dist: Box<[u32; NUM_HISTOGRAM_DISTANCE_SYMBOLS]>,
    cost_literal: Box<[f32; NUM_LITERAL_SYMBOLS]>,
    literal_arena: LiteralCostArena,
}

impl ZopfliCostModel {
    /// Allocates a model for `alphabet_size` distance symbols.
    ///
    /// The per-byte literal costs are sized by [`ZopfliCostModel::reserve`]
    /// for each block, as the reference sizes its model per block: a stream
    /// far shorter than the largest possible meta-block would otherwise pay
    /// to zero a whole block's worth of prices it never reads.
    pub(crate) fn new(alphabet_size: usize) -> Self {
        Self {
            cost_cmd: crate::checked::filled(0f32, NUM_COMMAND_SYMBOLS),
            cost_dist: crate::checked::filled(0f32, alphabet_size.max(1)),
            literal_costs: Vec::new(),
            min_cost_cmd: 0.0,
            distance_histogram_size: alphabet_size,
            histogram_literal: fixed_table(0),
            histogram_cmd: fixed_table(0),
            histogram_dist: fixed_table(0),
            cost_literal: fixed_table(0.0),
            literal_arena: LiteralCostArena::default(),
        }
    }

    /// Makes sure the model can price a block of `num_bytes` bytes.
    ///
    /// Growth is the only allocation the model ever does after construction,
    /// and it happens outside the dynamic program.
    pub(crate) fn reserve(&mut self, num_bytes: usize, alphabet_size: usize) {
        let needed = num_bytes.saturating_add(2);
        if self.literal_costs.len() < needed {
            self.literal_costs.resize(needed, 0.0);
        }
        if self.cost_dist.len() < alphabet_size {
            self.cost_dist.resize(alphabet_size, 0.0);
        }
        self.distance_histogram_size = alphabet_size;
    }

    /// Prices a block from the literal-cost estimator alone.
    ///
    /// Mirrors `ZopfliCostModelSetFromLiteralCosts`, the model the first (and,
    /// for quality ten, only) pass uses. Commands and distances get flat
    /// logarithmic priors, because nothing is yet known about them.
    pub(crate) fn set_from_literal_costs(
        &mut self,
        position: usize,
        ringbuffer: &[u8],
        mask: usize,
        num_bytes: usize,
    ) {
        let span = RingSpan {
            data: ringbuffer,
            pos: position,
            mask,
            len: num_bytes,
        };
        estimate_bit_costs_for_literals(
            span,
            &mut self.literal_arena,
            tail_mut(&mut self.literal_costs, 1),
        );
        accumulate_literal_costs(&mut self.literal_costs, num_bytes);

        for (symbol, slot) in self
            .cost_cmd
            .iter_mut()
            .take(NUM_COMMAND_SYMBOLS)
            .enumerate()
        {
            *slot = f64_to_f32(fast_log2(COMMAND_PRIOR_OFFSET.saturating_add(symbol)));
        }
        for (symbol, slot) in self
            .cost_dist
            .iter_mut()
            .take(self.distance_histogram_size)
            .enumerate()
        {
            *slot = f64_to_f32(fast_log2(DISTANCE_PRIOR_OFFSET.saturating_add(symbol)));
        }
        self.min_cost_cmd = f64_to_f32(fast_log2(COMMAND_PRIOR_OFFSET));
        self.prepare_command_costs(num_bytes);
    }

    /// Prices a block from the commands a previous pass produced.
    ///
    /// Mirrors `ZopfliCostModelSetFromCommands`, which quality eleven uses for
    /// its second pass: now that a plausible command sequence exists, its own
    /// symbol frequencies are a far better price list than the priors. `span`
    /// is the block, starting at its first byte.
    pub(crate) fn set_from_commands(
        &mut self,
        span: RingSpan<'_>,
        commands: &[Command],
        last_insert_len: usize,
    ) {
        let RingSpan {
            data: ringbuffer,
            pos: position,
            mask,
            len: num_bytes,
        } = span;
        self.count_commands(
            ringbuffer,
            mask,
            commands,
            position.saturating_sub(last_insert_len),
        );

        set_cost(&*self.histogram_literal, true, &mut *self.cost_literal);
        set_cost(
            &*self.histogram_cmd,
            false,
            head_mut(&mut self.cost_cmd, NUM_COMMAND_SYMBOLS),
        );
        set_cost(
            head(&*self.histogram_dist, self.distance_histogram_size),
            false,
            head_mut(&mut self.cost_dist, self.distance_histogram_size),
        );

        self.min_cost_cmd = head(&self.cost_cmd, NUM_COMMAND_SYMBOLS)
            .iter()
            .copied()
            .fold(INFINITY, f32::min);
        self.prepare_command_costs(num_bytes);

        // Spread the per-symbol literal costs over the block, then accumulate.
        let slots = sub_mut(&mut self.literal_costs, 1..num_bytes.saturating_add(1));
        for (index, slot) in (position..).zip(slots) {
            let literal = at(ringbuffer, index & mask);
            *slot = at(&*self.cost_literal, usize::from(literal));
        }
        accumulate_literal_costs(&mut self.literal_costs, num_bytes);
    }

    /// Counts the symbols of `commands`, whose literals start at `pos`.
    fn count_commands(&mut self, ringbuffer: &[u8], mask: usize, commands: &[Command], pos: usize) {
        self.histogram_literal.fill(0);
        self.histogram_cmd.fill(0);
        self.histogram_dist.fill(0);

        let mut pos = pos;
        for command in commands {
            let inslength = u32_to_usize(command.insert_len);
            let copylength = u32_to_usize(command.copy_len());
            let distcode = usize::from(command.distance_code());
            let cmdcode = usize::from(command.cmd_prefix);

            bump(&mut *self.histogram_cmd, cmdcode);
            if cmdcode >= 128 {
                bump(&mut *self.histogram_dist, distcode);
            }
            for offset in pos..pos.saturating_add(inslength) {
                let literal = at(ringbuffer, offset & mask);
                bump(&mut *self.histogram_literal, usize::from(literal));
            }
            pos = pos.saturating_add(inslength).saturating_add(copylength);
        }
    }

    /// Rearranges exact command prices once per model rebuild.
    fn prepare_command_costs(&mut self, num_bytes: usize) {
        // Queued starts and positions both belong to this block, so their
        // insert length cannot exceed its byte count. Copy codes still cover
        // the whole alphabet, including transformed dictionary words.
        if num_bytes < COMMAND_PRICE_CACHE_MIN_BYTES {
            // Retain capacity across streams, but mark the rows unavailable.
            // A cold short block never grows its symbol-price allocation.
            self.cost_cmd.truncate(NUM_COMMAND_SYMBOLS);
            return;
        }
        let insert_codes = usize::from(insert_length_code(num_bytes)).saturating_add(1);
        let required = NUM_COMMAND_SYMBOLS.saturating_add(insert_codes.saturating_mul(64));
        if self.cost_cmd.len() < required {
            self.cost_cmd.resize(required, INFINITY);
        }
        let Some((symbols, rows)) = self.cost_cmd.split_at_mut_checked(NUM_COMMAND_SYMBOLS) else {
            return;
        };
        let symbols = &*symbols;
        let rows = rows.as_chunks_mut::<64>().0.iter_mut().take(insert_codes);
        for (insert, row) in rows.enumerate() {
            let halves = row.as_chunks_mut::<32>().0;
            for (use_last, half) in [false, true].into_iter().zip(halves) {
                fill_command_row(symbols, insert, use_last, half);
            }
        }
    }

    /// Prices copy-length codes for a fixed insert code and distance policy.
    ///
    /// Short blocks fill caller-owned scratch only after a useful match is
    /// found. Larger blocks borrow the retained rows. Callers use copy codes
    /// below 24 and insert codes reachable within the current block.
    #[inline]
    pub(crate) fn command_costs<'a>(
        &'a self,
        insert: u16,
        use_last: bool,
        scratch: &'a mut [f32; 32],
    ) -> &'a [f32; 32] {
        if self.cost_cmd.len() != NUM_COMMAND_SYMBOLS
            && let Some(row) = tail(&self.cost_cmd, NUM_COMMAND_SYMBOLS)
                .as_chunks::<64>()
                .0
                .get(usize::from(insert) & 31)
            && let Some(half) = row.as_chunks::<32>().0.get(usize::from(use_last))
        {
            return half;
        }
        for (copy, slot) in scratch.iter_mut().take(24).enumerate() {
            *slot = self.command_cost(combine_length_codes(insert, usize_low_u16(copy), use_last));
        }
        scratch
    }

    /// Returns what coding command symbol `cmdcode` would cost.
    #[inline]
    pub(crate) fn command_cost(&self, cmdcode: u16) -> f32 {
        symbol_cost(&self.cost_cmd, cmdcode)
    }

    /// Returns what coding distance symbol `distcode` would cost.
    #[inline]
    pub(crate) fn distance_cost(&self, distcode: usize) -> f32 {
        self.cost_dist.get(distcode).copied().unwrap_or(INFINITY)
    }

    /// Returns what coding `from..to` as literals would cost.
    #[inline]
    pub(crate) fn literal_costs(&self, from: usize, to: usize) -> f32 {
        let at = |index: usize| self.literal_costs.get(index).copied().unwrap_or(0.0);
        at(to) - at(from)
    }

    /// Returns the cheapest command symbol in the model.
    #[inline]
    pub(crate) const fn min_cost_cmd(&self) -> f32 {
        self.min_cost_cmd
    }
}

/// Turns per-byte literal costs into a cumulative sum, with carry.
///
/// `costs[1..=num_bytes]` holds one cost per byte on entry and the running
/// total on exit, with `costs[0]` zero. The carry keeps the part of each
/// addend that the running total was too large to represent, and feeds it back
/// in; without it the sum drifts low over a long block and the dynamic program
/// starts preferring literals it should not.
fn accumulate_literal_costs(costs: &mut [f32], num_bytes: usize) {
    let mut literal_carry = 0f32;
    let mut total = 0f32;
    let Some((first, rest)) = costs.split_first_mut() else {
        return;
    };
    *first = 0.0;
    for slot in head_mut(rest, num_bytes) {
        literal_carry += *slot;
        let next = total + literal_carry;
        literal_carry -= next - total;
        *slot = next;
        total = next;
    }
}

/// Returns the price of command symbol `cmdcode` from the symbol prices at
/// the start of `cost_cmd`.
#[inline]
fn symbol_cost(cost_cmd: &[f32], cmdcode: u16) -> f32 {
    head(cost_cmd, NUM_COMMAND_SYMBOLS)
        .get(usize::from(cmdcode))
        .copied()
        .unwrap_or(INFINITY)
}

/// Fills one 32-slot row of copy-code prices for insert code `insert`.
///
/// `insert` is below 25 and copy codes below 24, so the narrowing is exact.
fn fill_command_row(symbols: &[f32], insert: usize, use_last: bool, row: &mut [f32; 32]) {
    for (copy, slot) in row.iter_mut().take(24).enumerate() {
        let code = combine_length_codes(usize_low_u16(insert), usize_low_u16(copy), use_last);
        *slot = symbol_cost(symbols, code);
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests;
