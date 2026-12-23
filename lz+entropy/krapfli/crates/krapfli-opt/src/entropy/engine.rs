// SPDX-License-Identifier: MIT
//! The generic optimizer of one symbol category: a stream of symbols with
//! per-symbol contexts, a block split, and a map from (block type, context)
//! to prefix code trees.
//!
//! Literals use 64 contexts that depend on each block type's context mode,
//! distances 4 fixed contexts, and commands a single context with one tree
//! per block type (no map). The optimizer alternates re-clustering of the
//! map, re-splitting by dynamic programming with the current trees, and
//! (for literals) context mode choice, and keeps the best layout under a
//! near-exact cost.

use super::cluster::{self, MergeRule, Units};
use super::cost::{bit_table, context_map_bits, f64_of, switch_bits, tree_exact};
use super::memo::{LayoutMemo, ReclusterKey};
use super::plan::{Pass, Passes};
use super::split::{renumber, runs, viterbi};
use super::streams::FREE;
use crate::checked;
use crate::types::Error;

/// Contexts of the symbols of a category.
#[derive(Debug, Clone, Copy)]
pub(super) enum Ctx<'a> {
    /// One context, one tree per block type, no context map.
    None,
    /// Four contexts given per symbol (distances).
    Fixed(&'a [u8]),
    /// 64 contexts per symbol under each of the four context modes (literals).
    Modes(&'a [Vec<u8>; 4]),
}

/// A symbol category.
#[derive(Debug, Clone, Copy)]
pub(super) struct Source<'a> {
    /// Symbols ([`FREE`] costs nothing).
    pub(super) symbols: &'a [u16],
    /// Symbol contexts.
    pub(super) ctx: Ctx<'a>,
    /// Alphabet size.
    pub(super) alphabet: usize,
    /// Memo of re-clustering results for this source, if any.
    pub(super) memo: Option<&'a LayoutMemo>,
}

impl Source<'_> {
    /// Contexts per block type.
    pub(super) fn contexts(&self) -> usize {
        match self.ctx {
            Ctx::None => 1,
            Ctx::Fixed(_) => 4,
            Ctx::Modes(_) => 64,
        }
    }

    fn has_map(&self) -> bool {
        !matches!(self.ctx, Ctx::None)
    }

    /// Context of symbol `i` in a block type with context mode index `mode`.
    pub(super) fn ctx_at(&self, i: usize, mode: u8) -> usize {
        let v = match self.ctx {
            Ctx::None => return 0,
            Ctx::Fixed(v) => v,
            Ctx::Modes(m) => m.get(usize::from(mode)).map_or(&[][..], Vec::as_slice),
        };
        usize::from(v.get(i).copied().unwrap_or(0))
    }
}

/// A block split plus context modes and context map of one category.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct Layout {
    /// Block type of every symbol (first-occurrence numbering).
    pub(super) types: Vec<u8>,
    /// Number of block types.
    pub(super) num_types: usize,
    /// Context mode index of every block type (literals only, else zeros).
    pub(super) modes: Vec<u8>,
    /// Tree of every (block type, context) unit; identity for commands.
    pub(super) map: Vec<u8>,
}

/// Work parameters of [`optimize`].
#[derive(Debug, Clone, Copy)]
pub(super) struct Config {
    /// Rounds of mode choice, re-clustering, and re-splitting.
    pub(super) rounds: usize,
    /// Lloyd passes per re-clustering.
    pub(super) refine_iters: usize,
    /// Local search passes per re-clustering.
    pub(super) move_passes: usize,
    /// Switch cost of the re-splitting dynamic program, in bits.
    pub(super) switch: f64,
    /// Merge trees scoring with the context map cost.
    pub(super) map_aware: bool,
    /// Enabled sub-passes ([`Pass::Modes`] applies to literals only).
    pub(super) passes: Passes,
    /// Batch size of from-scratch clustering.
    pub(super) batch: usize,
    /// Cluster count below which from-scratch clustering merges globally.
    pub(super) global: usize,
}

/// Number of trees of a map.
pub(super) fn tree_count(map: &[u8]) -> usize {
    map.iter()
        .copied()
        .max()
        .map_or(1, |m| usize::from(m).saturating_add(1))
}

/// Unit histograms (one per block type and context).
pub(super) fn unit_hists(src: &Source<'_>, layout: &Layout) -> Result<Units, Error> {
    let c = src.contexts();
    let n = layout
        .num_types
        .saturating_mul(c)
        .saturating_mul(src.alphabet);
    let mut counts: Vec<u32> = Vec::new();
    counts
        .try_reserve_exact(n)
        .map_err(|_| Error::AllocationFailed)?;
    counts.resize(n, 0);
    for (i, (&sym, &t)) in src.symbols.iter().zip(&layout.types).enumerate() {
        if sym == FREE {
            continue;
        }
        let mode = layout.modes.get(usize::from(t)).copied().unwrap_or(0);
        let unit = usize::from(t)
            .saturating_mul(c)
            .saturating_add(src.ctx_at(i, mode));
        let at = unit
            .saturating_mul(src.alphabet)
            .saturating_add(usize::from(sym));
        if let Some(x) = counts.get_mut(at) {
            *x = x.saturating_add(1);
        }
    }
    Ok(Units {
        counts,
        alphabet: src.alphabet,
    })
}

/// Near-exact bits of a layout: trees, context map, block switches, modes.
pub(super) fn evaluate(src: &Source<'_>, layout: &Layout) -> Result<f64, Error> {
    let units = unit_hists(src, layout)?;
    let trees = tree_count(&layout.map);
    let mut bits = 0u64;
    for h in cluster::tree_hists(&units, &layout.map, trees)? {
        if h.iter().any(|&x| x != 0) {
            bits = bits.saturating_add(tree_exact(&h)?);
        }
    }
    if src.has_map() {
        bits = bits.saturating_add(context_map_bits(&layout.map, trees)?);
    }
    bits = bits.saturating_add(switch_bits(&runs(&layout.types), layout.num_types)?);
    if matches!(src.ctx, Ctx::Modes(_)) {
        let n = u64::try_from(layout.num_types).unwrap_or(256);
        bits = bits.saturating_add(n.saturating_mul(2));
    }
    Ok(f64_of(bits))
}

/// Re-clusters the context map (or merges command block types).
pub(super) fn recluster(
    src: &Source<'_>,
    layout: &mut Layout,
    cfg: &Config,
    scratch: bool,
) -> Result<(), Error> {
    let Some(memo) = src.memo else {
        return recluster_uncached(src, layout, cfg, scratch);
    };
    let key = ReclusterKey {
        layout: layout.clone(),
        scratch,
        params: [
            cfg.refine_iters,
            cfg.move_passes,
            usize::from(cfg.map_aware),
            cfg.batch,
            cfg.global,
        ],
    };
    let out = memo.recluster(key, || {
        let mut l = layout.clone();
        recluster_uncached(src, &mut l, cfg, scratch)?;
        Ok(l)
    })?;
    *layout = out;
    Ok(())
}

/// [`recluster`] without the memo.
fn recluster_uncached(
    src: &Source<'_>,
    layout: &mut Layout,
    cfg: &Config,
    scratch: bool,
) -> Result<(), Error> {
    let units = unit_hists(src, layout)?;
    let rule = MergeRule {
        max_clusters: 256,
        map_aware: cfg.map_aware,
    };
    let mut assign = if scratch {
        cluster::from_scratch(&units, cfg.batch, cfg.global, rule)?
    } else {
        layout.map.clone()
    };
    cluster::refine(&units, &mut assign, cfg.refine_iters)?;
    super::moves::local_search(&units, &mut assign, cfg.move_passes)?;
    cluster::merge_trees(&units, &mut assign, rule)?;
    cluster::refine(&units, &mut assign, cfg.refine_iters)?;
    super::moves::local_search(&units, &mut assign, cfg.move_passes)?;
    if src.has_map() {
        layout.map = assign;
        return Ok(());
    }
    // Commands: block types that share a tree become one block type.
    for t in &mut layout.types {
        *t = assign.get(usize::from(*t)).copied().unwrap_or(0);
    }
    let trees = tree_count(&assign);
    layout.num_types = trees;
    layout.map = (0..trees)
        .map(|t| u8::try_from(t).unwrap_or(u8::MAX))
        .collect();
    layout.modes = checked::filled(trees, 0)?;
    normalize(layout)?;
    Ok(())
}

/// Renumbers block types in first-occurrence order, dropping unused types
/// and reordering map rows and modes accordingly; renumbers trees too.
pub(super) fn normalize(layout: &mut Layout) -> Result<(), Error> {
    let c = layout
        .map
        .len()
        .checked_div(layout.num_types.max(1))
        .unwrap_or(1)
        .max(1);
    let (n, perm) = renumber(&mut layout.types);
    let mut map = checked::filled(n.saturating_mul(c), 0u8)?;
    let mut modes = checked::filled(n, 0u8)?;
    for (old, new) in perm.iter().enumerate() {
        let Some(new) = new.map(usize::from) else {
            continue;
        };
        let src = layout
            .map
            .get(old.saturating_mul(c)..old.saturating_add(1).saturating_mul(c));
        let dst = map.get_mut(new.saturating_mul(c)..new.saturating_add(1).saturating_mul(c));
        if let (Some(s), Some(d)) = (src, dst) {
            checked::copy_exact(d, s);
        }
        if let (Some(m), Some(d)) = (layout.modes.get(old), modes.get_mut(new)) {
            *d = *m;
        }
    }
    layout.num_types = n;
    layout.modes = modes;
    layout.map = map;
    cluster::compact(&mut layout.map);
    Ok(())
}

/// Per-tree `-log2 p` tables, flattened.
pub(super) fn tables(units: &Units, map: &[u8]) -> Result<Vec<f64>, Error> {
    let trees = tree_count(map);
    let a = units.alphabet.max(1);
    let mut out = checked::filled(trees.saturating_mul(a), 0.0f64)?;
    for (h, o) in cluster::tree_hists(units, map, trees)?
        .iter()
        .zip(checked::chunks_exact_mut(&mut out, a))
    {
        bit_table(h, o);
    }
    Ok(out)
}

/// Re-splits blocks with the current trees and a switch cost of `switch` bits.
/// Returns whether the split changed.
pub(super) fn resplit(src: &Source<'_>, layout: &mut Layout, switch: f64) -> Result<bool, Error> {
    let units = unit_hists(src, layout)?;
    let table = tables(&units, &layout.map)?;
    let rows = super::rows::Rows::new(src, &table, layout)?;
    let fill = |i: usize, row: &mut [f64]| rows.fill(i, row);
    let Some(types) = viterbi(src.symbols.len(), layout.num_types, switch, fill)? else {
        return Ok(false);
    };
    if types == layout.types {
        return Ok(false);
    }
    layout.types = types;
    normalize(layout)?;
    Ok(true)
}

/// The state of [`optimize`] between steps: the working layout and the best
/// layout seen so far.
#[derive(Debug, Clone)]
pub(super) struct State {
    layout: Layout,
    best: Layout,
    best_cost: f64,
    /// Best cost at the start of the current round.
    before: f64,
    /// Whether round 0 has started.
    started: bool,
}

impl State {
    /// Mode choice and re-clustering of round `round` (independent of the
    /// switch cost).
    fn front(&mut self, src: &Source<'_>, cfg: &Config, round: usize) -> Result<(), Error> {
        self.before = self.best_cost;
        let changed = cfg.passes.has(Pass::Modes) && super::modes::choose(src, &mut self.layout)?;
        if cfg.passes.has(Pass::Scratch) && (round == 0 || changed) {
            let mut fresh = self.layout.clone();
            recluster(src, &mut fresh, cfg, true)?;
            consider(src, &fresh, &mut self.best, &mut self.best_cost)?;
        }
        recluster(src, &mut self.layout, cfg, false)?;
        let cost = consider(src, &self.layout, &mut self.best, &mut self.best_cost)?;
        if self.best_cost < cost {
            self.layout.clone_from(&self.best);
        }
        Ok(())
    }

    /// Re-splitting of the current round; returns whether to go on.
    fn back(&mut self, src: &Source<'_>, cfg: &Config) -> Result<bool, Error> {
        if cfg.passes.has(Pass::Resplit) && resplit(src, &mut self.layout, cfg.switch)? {
            recluster(src, &mut self.layout, cfg, false)?;
            consider(src, &self.layout, &mut self.best, &mut self.best_cost)?;
        }
        if self.best_cost >= self.before - 0.5 {
            return Ok(false);
        }
        self.layout.clone_from(&self.best);
        Ok(true)
    }
}

/// Whether [`start`] gives the same state under `a` and `b` (they differ at
/// most in the switch cost).
pub(super) fn same_start(a: &Config, b: &Config) -> bool {
    a.rounds == b.rounds
        && a.refine_iters == b.refine_iters
        && a.move_passes == b.move_passes
        && a.map_aware == b.map_aware
        && a.passes == b.passes
        && a.batch == b.batch
        && a.global == b.global
}

/// The first, switch-independent part of [`optimize`].
///
/// # Errors
/// As [`optimize`].
pub(super) fn start(src: &Source<'_>, layout: &Layout, cfg: &Config) -> Result<State, Error> {
    let best_cost = evaluate(src, layout)?;
    let mut state = State {
        layout: layout.clone(),
        best: layout.clone(),
        best_cost,
        before: best_cost,
        started: cfg.rounds > 0,
    };
    if state.started {
        state.front(src, cfg, 0)?;
    }
    Ok(state)
}

/// The rest of [`optimize`] from `state`; returns the best layout and its cost.
///
/// # Errors
/// As [`optimize`].
pub(super) fn finish(
    src: &Source<'_>,
    mut state: State,
    cfg: &Config,
) -> Result<(Layout, f64), Error> {
    if state.started && state.back(src, cfg)? {
        for round in 1..cfg.rounds {
            state.front(src, cfg, round)?;
            if !state.back(src, cfg)? {
                break;
            }
        }
    }
    Ok((state.best, state.best_cost))
}

/// Optimizes `layout` in place; returns its near-exact cost.
///
/// # Errors
/// [`Error::AllocationFailed`] or [`Error::Core`] from the cost models.
pub(super) fn optimize(src: &Source<'_>, layout: &mut Layout, cfg: &Config) -> Result<f64, Error> {
    let state = start(src, layout, cfg)?;
    let (best, cost) = finish(src, state, cfg)?;
    *layout = best;
    Ok(cost)
}

/// Keeps `layout` as the best if it is cheaper; returns its cost.
fn consider(
    src: &Source<'_>,
    layout: &Layout,
    best: &mut Layout,
    best_cost: &mut f64,
) -> Result<f64, Error> {
    let c = evaluate(src, layout)?;
    if c < *best_cost {
        *best_cost = c;
        best.clone_from(layout);
    }
    Ok(c)
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
#[allow(clippy::arithmetic_side_effects)]
mod tests {
    use super::*;

    #[test]
    fn normalize_reorders_rows() {
        let mut l = Layout {
            types: vec![2, 2, 0, 0],
            num_types: 3,
            modes: vec![1, 0, 3],
            map: vec![5, 5, 9, 9, 7, 7, 4, 4, 1, 1, 2, 2],
        };
        normalize(&mut l).unwrap();
        assert_eq!(l.types, vec![0, 0, 1, 1]);
        assert_eq!(l.num_types, 2);
        assert_eq!(l.modes, vec![3, 1]);
        // Rows of old types 2 and 0, trees renumbered by first occurrence.
        assert_eq!(l.map, vec![0, 0, 1, 1, 2, 2, 3, 3]);
    }

    #[test]
    fn commands_merge_types() {
        let symbols: Vec<u16> = (0..200).map(|i| if i % 2 == 0 { 3 } else { 9 }).collect();
        let src = Source {
            symbols: &symbols,
            ctx: Ctx::None,
            alphabet: 704,
            memo: None,
        };
        // Two block types with identical statistics: one type is cheaper.
        let mut l = Layout {
            types: (0..200).map(|i| u8::from(i >= 100)).collect(),
            num_types: 2,
            modes: vec![0, 0],
            map: vec![0, 1],
        };
        let cfg = Config {
            rounds: 3,
            refine_iters: 4,
            move_passes: 2,
            switch: 14.0,
            map_aware: true,
            passes: Passes::all(),
            batch: 64,
            global: 512,
        };
        let before = evaluate(&src, &l).unwrap();
        let after = optimize(&src, &mut l, &cfg).unwrap();
        assert!(after < before);
        assert_eq!(l.num_types, 1);
        assert_eq!(l.map, vec![0]);
    }

    #[test]
    fn zero_rounds_keep_the_layout() {
        let symbols: Vec<u16> = (0..200).map(|i| if i % 2 == 0 { 3 } else { 9 }).collect();
        let src = Source {
            symbols: &symbols,
            ctx: Ctx::None,
            alphabet: 704,
            memo: None,
        };
        let start_layout = Layout {
            types: (0..200).map(|i| u8::from(i >= 100)).collect(),
            num_types: 2,
            modes: vec![0, 0],
            map: vec![0, 1],
        };
        let cfg = Config {
            rounds: 0,
            refine_iters: 4,
            move_passes: 2,
            switch: 14.0,
            map_aware: true,
            passes: Passes::all(),
            batch: 64,
            global: 512,
        };
        let before = evaluate(&src, &start_layout).unwrap();
        let mut l = start_layout.clone();
        assert_eq!(optimize(&src, &mut l, &cfg).unwrap(), before);
        assert_eq!(l, start_layout);
    }

    #[test]
    fn same_start_ignores_only_the_switch_cost() {
        let a = Config {
            rounds: 3,
            refine_iters: 4,
            move_passes: 2,
            switch: 14.0,
            map_aware: true,
            passes: Passes::all(),
            batch: 64,
            global: 512,
        };
        assert!(same_start(&a, &a));
        assert!(same_start(&a, &Config { switch: 3.0, ..a }));
        let differ = [
            Config { rounds: 2, ..a },
            Config {
                refine_iters: 5,
                ..a
            },
            Config {
                move_passes: 1,
                ..a
            },
            Config {
                map_aware: false,
                ..a
            },
            Config {
                passes: Passes::none(),
                ..a
            },
            Config { batch: 32, ..a },
            Config { global: 256, ..a },
        ];
        for b in &differ {
            assert!(!same_start(&a, b), "{b:?}");
        }
    }

    #[test]
    fn a_round_without_a_gain_ends_the_rounds() {
        let symbols: Vec<u16> = (0..64).map(|i| i % 3).collect();
        let src = Source {
            symbols: &symbols,
            ctx: Ctx::None,
            alphabet: 704,
            memo: None,
        };
        let layout = Layout {
            types: vec![0; 64],
            num_types: 1,
            modes: vec![0],
            map: vec![0],
        };
        let cfg = Config {
            rounds: 3,
            refine_iters: 0,
            move_passes: 0,
            switch: 14.0,
            map_aware: false,
            passes: Passes::none(),
            batch: 64,
            global: 64,
        };
        let back = |best_cost, before| {
            let mut state = State {
                layout: layout.clone(),
                best: layout.clone(),
                best_cost,
                before,
                started: true,
            };
            state.back(&src, &cfg).unwrap()
        };
        // Another round needs a gain of more than half a bit.
        assert!(!back(1000.0, 1000.0));
        assert!(!back(999.5, 1000.0));
        assert!(back(999.0, 1000.0));
    }
}
