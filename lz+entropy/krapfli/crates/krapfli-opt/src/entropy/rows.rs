// SPDX-License-Identifier: MIT
//! Per-symbol cost rows of the re-splitting dynamic program.
//!
//! The per-tree `-log2 p` tables are transposed once (one small row of tree
//! costs per symbol) and so is the context map (one row of trees per
//! context), so the row of block-type costs of a symbol is a short gather
//! from cache-resident data. The values are the same table entries a
//! direct lookup would read.

use super::engine::{Layout, Source};
use super::streams::FREE;
use crate::checked;
use crate::types::Error;

/// Block-type cost rows of the symbols of a source.
pub(super) struct Rows<'s> {
    src: &'s Source<'s>,
    /// `by_sym[sym * trees + tree]`: cost of `sym` under `tree`.
    by_sym: Vec<f64>,
    trees: usize,
    /// `by_ctx[ctx * types + t]`: tree of block type `t` in context `ctx`.
    by_ctx: Vec<u8>,
    types: usize,
    /// Context mode of every block type.
    modes: Vec<u8>,
    /// The context mode of every block type, if they are all equal.
    uniform: Option<u8>,
}

impl<'s> Rows<'s> {
    /// Rows for the block types of `layout` under the per-tree tables `table`
    /// (`table[tree * alphabet + sym]`).
    pub(super) fn new(src: &'s Source<'s>, table: &[f64], layout: &Layout) -> Result<Self, Error> {
        let types = layout.num_types.max(1);
        let c = src.contexts();
        let a = src.alphabet.max(1);
        let trees = table.len().checked_div(a).unwrap_or(0).max(1);
        let mut by_sym = checked::filled(a.saturating_mul(trees), 0.0f64)?;
        for (tree, tab) in checked::chunks_exact(table, a).enumerate() {
            let column = checked::step_by(by_sym.iter_mut().skip(tree), trees);
            for (x, &v) in column.zip(tab) {
                *x = v;
            }
        }
        // Units beyond the map use tree 0, like a direct lookup would.
        let mut by_ctx = checked::filled(c.saturating_mul(types), 0u8)?;
        for (unit, &tree) in layout.map.iter().enumerate() {
            let (t, ctx) = (
                unit.checked_div(c).unwrap_or(0),
                unit.checked_rem(c).unwrap_or(0),
            );
            if let Some(x) = by_ctx.get_mut(ctx.saturating_mul(types).saturating_add(t)) {
                *x = tree;
            }
        }
        let modes: Vec<u8> = (0..types)
            .map(|t| layout.modes.get(t).copied().unwrap_or(0))
            .collect();
        let uniform = match modes.split_first() {
            Some((&m, rest)) if rest.iter().all(|&x| x == m) => Some(m),
            _ => None,
        };
        Ok(Self {
            src,
            by_sym,
            trees,
            by_ctx,
            types,
            modes,
            uniform,
        })
    }

    /// Writes the cost of symbol `i` under every block type into `row`.
    pub(super) fn fill(&self, i: usize, row: &mut [f64]) {
        let sym = self.src.symbols.get(i).copied().unwrap_or(FREE);
        if sym == FREE {
            row.fill(0.0);
            return;
        }
        let start = usize::from(sym).saturating_mul(self.trees);
        let costs = self
            .by_sym
            .get(start..start.saturating_add(self.trees))
            .unwrap_or(&[]);
        let cost = |tree: u8| costs.get(usize::from(tree)).copied().unwrap_or(0.0);
        let trees_of = |ctx: usize| {
            let start = ctx.saturating_mul(self.types);
            self.by_ctx
                .get(start..start.saturating_add(self.types))
                .unwrap_or(&[])
        };
        if let Some(mode) = self.uniform {
            let trees = trees_of(self.src.ctx_at(i, mode));
            for (r, &tree) in row.iter_mut().zip(trees) {
                *r = cost(tree);
            }
            return;
        }
        let by_mode: [&[u8]; 4] =
            core::array::from_fn(|m| trees_of(self.src.ctx_at(i, u8::try_from(m).unwrap_or(0))));
        for (t, (r, &mode)) in row.iter_mut().zip(&self.modes).enumerate() {
            let trees = by_mode
                .get(usize::from(mode))
                .copied()
                .unwrap_or_else(|| trees_of(self.src.ctx_at(i, mode)));
            *r = cost(trees.get(t).copied().unwrap_or(0));
        }
    }
}
