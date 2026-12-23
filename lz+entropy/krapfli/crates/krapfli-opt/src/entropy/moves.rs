// SPDX-License-Identifier: MIT
//! Local search over unit-to-tree assignments: a unit moves to another tree
//! when the estimated total cost of the two trees (entropy plus definition)
//! falls. Unlike Lloyd reassignment this sees header costs and the effect
//! of removing the unit from its own tree.

use super::cluster::{Units, compact, fill_empty, tree_hists};
use super::cost::header_estimate_iter;
use super::kernel::{Sparse, Tables, xlog};
use crate::checked;
use crate::types::Error;
use krapfli::tables::alphabet_bits;

/// Running statistics of one tree.
struct Tree {
    hist: Vec<u32>,
    total: u64,
    /// Sum of `h * log2(h)`.
    slog: f64,
    header: f64,
    /// Number of used symbols.
    used: usize,
    cost: f64,
}

/// Estimated definition bits per used symbol of a large tree.
const SYMBOL_HEADER_BITS: f64 = 5.0;

fn cost_of(total: u64, slog: f64, header: f64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    header + (xlog(total) - slog).max(0.0) * 1.003
}

impl Tree {
    fn new(hist: Vec<u32>) -> Self {
        let total = checked::sum_u64_saturating(hist.iter().map(|&c| u64::from(c)));
        let slog = checked::sum_f64(hist.iter().map(|&c| xlog(u64::from(c))));
        let header = header_estimate_iter(hist.iter().copied(), hist.len());
        let used = hist.iter().filter(|&&c| c != 0).count();
        Self {
            cost: cost_of(total, slog, header),
            hist,
            total,
            slog,
            header,
            used,
        }
    }

    /// Cost of this tree with the sparse row (`syms`, `counts`) added
    /// (`add`) or removed.
    fn cost_with(&self, syms: &[u32], counts: &[u32], add: bool) -> f64 {
        let tables = Tables::get();
        let mut slog = self.slog;
        let mut moved = 0u64;
        let mut appeared = 0i32;
        let mut vanished = 0i32;
        for (&s, &c) in syms.iter().zip(counts) {
            let h = usize::try_from(s)
                .ok()
                .and_then(|s| self.hist.get(s))
                .copied()
                .map_or(0, u64::from);
            let c = u64::from(c);
            let new = if add {
                h.saturating_add(c)
            } else {
                h.saturating_sub(c)
            };
            appeared = appeared.saturating_add(i32::from(h == 0 && new != 0));
            vanished = vanished.saturating_add(i32::from(h != 0 && new == 0));
            slog += tables.xlog(new) - tables.xlog(h);
            moved = moved.saturating_add(c);
        }
        let total = if add {
            self.total.saturating_add(moved)
        } else {
            self.total.saturating_sub(moved)
        };
        if appeared == 0 && vanished == 0 {
            return cost_of(total, slog, self.header);
        }
        let used = i32::try_from(self.used).unwrap_or(i32::MAX);
        let used_after = used.saturating_add(appeared).saturating_sub(vanished);
        let header = if used_after <= 4 {
            let width = f64::from(alphabet_bits(u32::try_from(self.hist.len()).unwrap_or(0)));
            4.0 + f64::from(used_after.max(1)) * width + if used_after == 4 { 1.0 } else { 0.0 }
        } else if used <= 4 {
            16.0 + f64::from(used_after) * SYMBOL_HEADER_BITS
        } else {
            // Each coded symbol costs about its length code plus a share of a zero run.
            self.header + f64::from(appeared.saturating_sub(vanished)) * SYMBOL_HEADER_BITS
        };
        cost_of(total, slog, header)
    }

    fn apply(&mut self, row: &[u32], add: bool) {
        for (h, &c) in self.hist.iter_mut().zip(row) {
            *h = if add {
                h.saturating_add(c)
            } else {
                h.saturating_sub(c)
            };
        }
        *self = Self::new(core::mem::take(&mut self.hist));
    }
}

/// Moves units between trees while the estimated cost falls (at most
/// `passes` passes over all units). Returns the tree count after compaction.
///
/// A unit whose last evaluation moved nothing is re-evaluated only against
/// the trees changed since then (unless its own tree changed): the others
/// give the same costs as before, none of which was low enough to move.
pub(super) fn local_search(
    units: &Units,
    assign: &mut [u8],
    passes: usize,
) -> Result<usize, Error> {
    let trees = compact(assign);
    let mut search = Search {
        state: tree_hists(units, assign, trees)?
            .into_iter()
            .map(Tree::new)
            .collect(),
        changed_at: checked::filled(trees, 0)?,
        clock: 0,
    };
    let sparse = Sparse::of(&units.counts, units.alphabet);
    // Clock time of the last evaluation of every unit that moved nothing.
    let mut seen: Vec<Option<u64>> = checked::filled(assign.len(), None)?;
    for _ in 0..passes {
        let mut moved = false;
        for ((u, slot), last) in assign.iter_mut().enumerate().zip(&mut seen) {
            let (syms, counts) = sparse.row(u);
            let row = Row {
                dense: units.row(u),
                syms,
                counts,
            };
            if search.try_move(&row, slot, *last) {
                moved = true;
                *last = None;
            } else {
                *last = Some(search.clock);
            }
        }
        if !moved {
            break;
        }
    }
    fill_empty(units, assign);
    Ok(compact(assign))
}

/// One unit's counts, dense and sparse.
struct Row<'a> {
    dense: &'a [u32],
    syms: &'a [u32],
    counts: &'a [u32],
}

/// Trees under local search, with the clock time of their last change.
struct Search {
    state: Vec<Tree>,
    changed_at: Vec<u64>,
    clock: u64,
}

impl Search {
    fn changed_since(&self, t: usize, since: Option<u64>) -> bool {
        since.is_none_or(|s| self.changed_at.get(t).is_none_or(|&c| c > s))
    }

    /// Moves a unit (currently in tree `slot`) to the tree that lowers the
    /// cost most, if any. `since` is the time of its last evaluation that
    /// moved nothing.
    fn try_move(&mut self, row: &Row<'_>, slot: &mut u8, since: Option<u64>) -> bool {
        if row.syms.is_empty() {
            return false;
        }
        let from = usize::from(*slot);
        let Some(own) = self.state.get(from) else {
            return false;
        };
        let since = if self.changed_since(from, since) {
            None
        } else {
            since
        };
        let removal = own.cost_with(row.syms, row.counts, false) - own.cost;
        let mut best = (from, -1e-6);
        for (t, tree) in self.state.iter().enumerate() {
            if t == from || tree.total == 0 || !self.changed_since(t, since) {
                continue;
            }
            let d = removal + tree.cost_with(row.syms, row.counts, true) - tree.cost;
            if d < best.1 {
                best = (t, d);
            }
        }
        if best.0 == from {
            return false;
        }
        self.clock = self.clock.saturating_add(1);
        for (t, add) in [(from, false), (best.0, true)] {
            if let Some(tree) = self.state.get_mut(t) {
                tree.apply(row.dense, add);
            }
            if let Some(c) = self.changed_at.get_mut(t) {
                *c = self.clock;
            }
        }
        *slot = u8::try_from(best.0).unwrap_or(*slot);
        true
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
mod tests {
    use super::*;

    #[test]
    fn moves_to_matching_tree() {
        let u = Units {
            counts: vec![50, 1, 0, 0, 0, 0, 40, 30, 45, 2, 0, 0],
            alphabet: 4,
        };
        // Unit 2 resembles unit 0 but starts with unit 1.
        let mut assign = vec![0, 1, 1];
        local_search(&u, &mut assign, 5).unwrap();
        assert_eq!(assign[0], assign[2]);
    }

    #[test]
    fn cost_scales_the_entropy_and_adds_the_header() {
        assert_eq!(cost_of(0, 0.0, 9.0), 0.0);
        // 8 * log2(8) = 24 bits of entropy, scaled by 1.003.
        assert!((cost_of(8, 0.0, 2.0) - (2.0 + 24.0 * 1.003)).abs() < 1e-9);
        assert!((cost_of(8, 8.0, 0.5) - (0.5 + 16.0 * 1.003)).abs() < 1e-9);
    }

    #[test]
    fn small_trees_reprice_their_header_by_symbol_count() {
        let width = f64::from(alphabet_bits(8));
        let tree = Tree::new(vec![10, 0, 0, 0, 0, 0, 0, 0]);
        // A new symbol: 2 used symbols, no extra bit.
        let two = tree.cost_with(&[3], &[5], true);
        let slog = xlog(10) + xlog(5);
        assert!((two - cost_of(15, slog, 4.0 + 2.0 * width)).abs() < 1e-9);
        // The fourth used symbol costs one more bit.
        let tree = Tree::new(vec![10, 4, 2, 0, 0, 0, 0, 0]);
        let four = tree.cost_with(&[3], &[5], true);
        let slog = xlog(10) + xlog(4) + xlog(2) + xlog(5);
        assert!((four - cost_of(21, slog, 4.0 + 4.0 * width + 1.0)).abs() < 1e-9);
        // Removing a symbol of three leaves two.
        let used_three = Tree::new(vec![10, 4, 2, 0, 0, 0, 0, 0]);
        let fewer = used_three.cost_with(&[2], &[2], false);
        let slog = xlog(10) + xlog(4);
        assert!((fewer - cost_of(14, slog, 4.0 + 2.0 * width)).abs() < 1e-9);
    }

    #[test]
    fn a_tie_between_target_trees_goes_to_the_first() {
        // Unit 0 leaves the tree of unit 3 for one of two equal trees.
        let u = Units {
            counts: vec![
                0, 0, 3, 0, 0, //
                1000, 10, 5, 0, 0, //
                1000, 10, 5, 0, 0, //
                0, 0, 0, 500, 500,
            ],
            alphabet: 5,
        };
        let mut assign = vec![0, 1, 2, 0];
        local_search(&u, &mut assign, 1).unwrap();
        assert_eq!(assign, vec![0, 1, 1, 2]);
    }

    #[test]
    fn a_unit_stays_when_moving_it_gains_nothing() {
        // Tree 0 holds the unit twice, tree 1 once: moving one copy only
        // exchanges the two trees' counts.
        let unit = [7u32, 3, 1, 0];
        let mut search = Search {
            state: vec![
                Tree::new(unit.iter().map(|c| c * 2).collect()),
                Tree::new(unit.to_vec()),
            ],
            changed_at: vec![0, 0],
            clock: 0,
        };
        let row = Row {
            dense: &unit,
            syms: &[0, 1, 2],
            counts: &[7, 3, 1],
        };
        let mut slot = 0;
        assert!(!search.try_move(&row, &mut slot, None));
        assert_eq!((slot, search.clock), (0, 0));
    }
}
