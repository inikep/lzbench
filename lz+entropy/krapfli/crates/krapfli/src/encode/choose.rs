// SPDX-License-Identifier: MIT
//! Choosing the plan the serializer writes for a compressed meta-block.
//!
//! The plan of [`CodeEffort::Fast`] is always computed first and kept unless
//! a higher effort finds a cheaper one, so a higher effort never writes more
//! bits. The header-aware code search of [`CodeEffort::Search`] is bounded
//! by a work budget (see [`work_budget`]) that depends only on the
//! meta-block and the options, so [`crate::meta_block_cost`] and the
//! serializer choose the same plan, and the output does not depend on timing.

use crate::bit_writer::{BitCounter, BitSink};
use crate::encode::SerializeOptions;
use crate::encode::plan::{Kept, Plan, Planner};
use crate::encode::symbols::TypeOrder;
use crate::error::Error;
use crate::prefix::CodeEffort;
use crate::prefix::work::Work;

/// Search work units per bit of the meta-block as planned with
/// [`CodeEffort::Fast`]. A work unit is roughly 10 ns of search.
pub(crate) const WORK_PER_BIT: u64 = 50;
/// Further work units per prefix code of that plan, since the search works
/// per code and its gain is mostly in code definitions.
pub(crate) const WORK_PER_CODE: u64 = 40_000;
/// The per-code units are capped at this many units per bit, so that a
/// meta-block never gets more than `WORK_PER_BIT + WORK_CODE_CAP_PER_BIT`
/// units per bit.
pub(crate) const WORK_CODE_CAP_PER_BIT: u64 = 900;
/// The per-code units of one meta-block are also capped at this many units,
/// so that many codes over few bits (as in adversarial input) cost little.
pub(crate) const WORK_CODE_CAP: u64 = 400_000;

/// Inputs up to this many bytes get [`SMALL_INPUT_WORK_FACTOR`] times the
/// work budget. Their prefix code definitions are a large share of the
/// output (about 9% of the bits below 16 KB, against under 2% on large
/// files), and the search on their few small codes is cheap. Measured on
/// 100 web files under 16 KB at effort 1: a factor of 4 already reaches
/// the result of an unbounded search (0.19% fewer bytes) for 18% more CPU.
/// The test is on the meta-block's data, which the serializer and the
/// optimizers pass as the whole input.
pub(crate) const SMALL_INPUT: usize = 16 << 10;
/// See [`SMALL_INPUT`].
pub(crate) const SMALL_INPUT_WORK_FACTOR: u64 = 8;

/// The work budget of a meta-block whose default plan takes `bits` bits and
/// has `codes` prefix codes (literal, command and distance trees):
/// `WORK_PER_BIT * bits + min(WORK_PER_CODE * codes,
/// WORK_CODE_CAP_PER_BIT * bits, WORK_CODE_CAP)`. On the evaluation streams
/// this keeps about 96% of the saving of the unbounded search.
pub(crate) fn work_budget(bits: u64, codes: u64) -> u64 {
    let per_code = codes
        .saturating_mul(WORK_PER_CODE)
        .min(bits.saturating_mul(WORK_CODE_CAP_PER_BIT))
        .min(WORK_CODE_CAP);
    bits.saturating_mul(WORK_PER_BIT).saturating_add(per_code)
}

/// The number of prefix codes of the literal, command and distance trees.
fn tree_codes(plan: &Plan) -> u64 {
    let n = plan
        .literal
        .len()
        .saturating_add(plan.command.len())
        .saturating_add(plan.distance.len());
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// A plan with its exact cost.
type Costed = (Plan, BitCounter);

impl Planner<'_> {
    /// The plan the serializer uses, with its exact cost by category.
    pub(crate) fn choose(&mut self, opts: SerializeOptions) -> Result<Costed, Error> {
        let fast = SerializeOptions {
            code_effort: CodeEffort::Fast,
            ..opts
        };
        let default = self.with_options(fast)?;
        let cost = self.cost(&default)?;
        if opts.code_effort == CodeEffort::Fast {
            return Ok((default, cost));
        }
        self.work = Work::new(self.scaled(work_budget(cost.bit_len(), tree_codes(&default))));
        let mut best = (default, cost);
        let effort = opts.code_effort;
        let mb = self.mb;
        if opts.keep_codes
            && let Some(codes) = &mb.codes
            && let Some(plan) = self.kept(Kept::Ir(codes), effort)?
        {
            self.keep_cheaper(&mut best, plan)?;
        }
        if effort == CodeEffort::Search {
            // Refine the symbol choices cheaply, then search codes once for them.
            let exact = SerializeOptions {
                code_effort: CodeEffort::Exact,
                ..opts
            };
            let choices = self.best_choices(exact)?;
            let searched = self.rebuilt(&choices, effort)?;
            self.keep_cheaper(&mut best, searched)?;
            self.keep_cheaper(&mut best, choices)?;
        } else {
            let start = self.built(effort, TypeOrder::Next)?;
            let plan = self.refined(start, opts)?;
            self.keep_cheaper(&mut best, plan)?;
        }
        Ok(best)
    }

    /// `budget` times [`SMALL_INPUT_WORK_FACTOR`] for an input of at most
    /// [`SMALL_INPUT`] bytes.
    fn scaled(&self, budget: u64) -> u64 {
        if self.env.data.len() <= SMALL_INPUT {
            budget.saturating_mul(SMALL_INPUT_WORK_FACTOR)
        } else {
            budget
        }
    }

    /// Replaces `best` with `plan` if `plan` takes fewer bits.
    fn keep_cheaper(&self, best: &mut Costed, plan: Plan) -> Result<(), Error> {
        let cost = self.cost(&plan)?;
        if cost.bit_len() < best.1.bit_len() {
            *best = (plan, cost);
        }
        Ok(())
    }

    /// The cheapest refined plan over the initial block type symbol preferences.
    fn best_choices(&mut self, opts: SerializeOptions) -> Result<Plan, Error> {
        let start = self.built(opts.code_effort, TypeOrder::Next)?;
        let mut best = self.refined(start, opts)?;
        let switched = [
            &self.mb.literal_split,
            &self.mb.command_split,
            &self.mb.distance_split,
        ]
        .iter()
        .any(|s| s.num_types >= 2);
        if !switched {
            return Ok(best);
        }
        let mut best_bits = self.bits(&best)?;
        for order in [TypeOrder::Previous, TypeOrder::Explicit] {
            let start = self.built(opts.code_effort, order)?;
            let plan = self.refined(start, opts)?;
            let bits = self.bits(&plan)?;
            if bits < best_bits {
                best = plan;
                best_bits = bits;
            }
        }
        Ok(best)
    }

    /// The plan of the fast path: kept codes if usable, else built and refined.
    fn with_options(&mut self, opts: SerializeOptions) -> Result<Plan, Error> {
        let mb = self.mb;
        if opts.keep_codes
            && let Some(codes) = &mb.codes
            && let Some(plan) = self.kept(Kept::Ir(codes), opts.code_effort)?
        {
            return Ok(plan);
        }
        let start = self.built(opts.code_effort, TypeOrder::Next)?;
        self.refined(start, opts)
    }

    /// Re-plans free symbol choices with the codes of `start` and rebuilds the
    /// codes, for up to `opts.refine_rounds` rounds while the size shrinks.
    /// `start` must be built at `opts.code_effort`.
    fn refined(&mut self, start: Plan, opts: SerializeOptions) -> Result<Plan, Error> {
        let effort = opts.code_effort;
        let mut best_bits = self.bits(&start)?;
        let mut best = start;
        for _ in 0..opts.refine_rounds {
            let Some(again) = self.kept(Kept::Plan(&best), effort)? else {
                break;
            };
            let rebuilt = self.rebuilt(&again, effort)?;
            let bits = self.bits(&rebuilt)?;
            if bits >= best_bits {
                break;
            }
            best = rebuilt;
            best_bits = bits;
        }
        Ok(best)
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests {
    use super::*;
    use crate::encode::code_table::CodeTable;
    use crate::ir::PrefixCode;

    #[test]
    fn tree_codes_counts_every_tree() {
        let table = || CodeTable::new(PrefixCode::Single(0), 256);
        let plan = Plan {
            switches: [None, None, None],
            literal: vec![table(), table()],
            command: vec![table()],
            distance: vec![table(), table(), table()],
            literal_map: None,
            distance_map: None,
            final_symbol: 0,
        };
        assert_eq!(tree_codes(&plan), 6);
    }
}
