// SPDX-License-Identifier: MIT
//! Conversion between IR fields and [`Layout`]s, and generation of
//! candidate layouts for one category.

use super::engine::{self, Config, Ctx, Layout, Source};
use super::plan::{Pass, Plan, Rng};
use super::split::from_split;
use super::streams::{MODES, Streams, mode_index};
use crate::checked;
use crate::types::Error;
use krapfli::ir::{BlockSplit, CompressedMetaBlock};

/// The three categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    /// Literals.
    Literal,
    /// Insert-and-copy commands.
    Command,
    /// Explicitly coded distances.
    Distance,
}

impl Kind {
    /// Default switch cost in bits (the reference encoder's constants).
    fn default_switch(self) -> f64 {
        match self {
            Self::Literal => 28.1,
            Self::Command => 13.5,
            Self::Distance => 14.6,
        }
    }
}

/// The source of a category; `dist_symbols` are the distance symbols under
/// the meta-block's distance parameters.
pub(super) fn source<'a>(
    kind: Kind,
    streams: &'a Streams,
    dist_symbols: &'a [u16],
    dist_alphabet: usize,
) -> Source<'a> {
    match kind {
        Kind::Literal => Source {
            symbols: &streams.literals,
            ctx: Ctx::Modes(&streams.literal_ctx),
            alphabet: 256,
            memo: None,
        },
        Kind::Command => Source {
            symbols: &streams.commands,
            ctx: Ctx::None,
            alphabet: 704,
            memo: None,
        },
        Kind::Distance => Source {
            symbols: dist_symbols,
            ctx: Ctx::Fixed(&streams.distance_ctx),
            alphabet: dist_alphabet,
            memo: None,
        },
    }
}

/// The current layout of category `kind` in `mb`.
pub(super) fn layout_of(kind: Kind, mb: &CompressedMetaBlock, n: usize) -> Result<Layout, Error> {
    let (split, map, modes): (&BlockSplit, Vec<u8>, Vec<u8>) = match kind {
        Kind::Literal => (
            &mb.literal_split,
            mb.literal_context_map.clone(),
            mb.context_modes.iter().map(|&m| index_u8(m)).collect(),
        ),
        Kind::Command => (
            &mb.command_split,
            (0..mb.command_split.num_types)
                .map(|t| u8::try_from(t).unwrap_or(u8::MAX))
                .collect(),
            Vec::new(),
        ),
        Kind::Distance => (
            &mb.distance_split,
            mb.distance_context_map.clone(),
            Vec::new(),
        ),
    };
    let num_types = usize::from(split.num_types.max(1));
    let mut layout = Layout {
        types: from_split(split, n),
        num_types,
        modes: if modes.is_empty() {
            checked::filled(num_types, 0)?
        } else {
            modes
        },
        map,
    };
    engine::normalize(&mut layout)?;
    Ok(layout)
}

fn index_u8(m: krapfli::ir::ContextMode) -> u8 {
    u8::try_from(mode_index(m)).unwrap_or(0)
}

/// Writes `layout` into `mb` as category `kind`.
pub(super) fn apply(kind: Kind, mb: &mut CompressedMetaBlock, layout: &Layout) {
    let split = if layout.types.is_empty() {
        let mut s = BlockSplit::single(0);
        s.num_types = u16::try_from(layout.num_types.max(1)).unwrap_or(1);
        s
    } else {
        super::split::to_split(&layout.types, layout.num_types)
    };
    match kind {
        Kind::Literal => {
            mb.literal_split = split;
            mb.context_modes = layout
                .modes
                .iter()
                .map(|&m| MODES.get(usize::from(m)).copied().unwrap_or(MODES[0]))
                .collect();
            mb.literal_context_map.clone_from(&layout.map);
        }
        Kind::Command => mb.command_split = split,
        Kind::Distance => {
            mb.distance_split = split;
            mb.distance_context_map.clone_from(&layout.map);
        }
    }
    mb.codes = None;
}

/// Average exact switch cost of the current split, or the default.
pub(super) fn base_switch(kind: Kind, layout: &Layout) -> f64 {
    let runs = super::split::runs(&layout.types);
    if runs.len() < 4 {
        return kind.default_switch();
    }
    let bits = super::cost::switch_bits(&runs, layout.num_types).map_or(0.0, super::cost::f64_of);
    let per = bits / super::cost::f64_of_usize(runs.len().saturating_sub(1).max(1));
    per.clamp(6.0, 64.0)
}

/// Engine configuration of category `kind` under `plan`.
pub(super) fn config(kind: Kind, plan: &Plan, switch: f64) -> Config {
    Config {
        rounds: plan.rounds,
        refine_iters: plan.refine_iters,
        move_passes: plan.move_passes,
        switch,
        map_aware: plan.map_aware,
        passes: if kind == Kind::Literal {
            plan.passes
        } else {
            plan.passes.without(Pass::Modes)
        },
        batch: 64,
        global: plan.global,
    }
}

/// Parameters of a fresh split.
#[derive(Debug, Clone, Copy)]
pub(super) struct Seed {
    /// Number of initial block types.
    pub(super) types: usize,
    /// Switch cost of the order-0 refinement.
    pub(super) switch: f64,
    /// Order-0 Lloyd iterations.
    pub(super) lloyd: usize,
}

/// A fresh split into at most `k` types: evenly spaced (or randomly
/// placed) seeds refined by order-0 Lloyd iterations, then given one tree
/// per block type and the incoming context mode.
pub(super) fn fresh_layout(
    src: &Source<'_>,
    incoming: &Layout,
    seed: &Seed,
    rng: Option<&mut Rng>,
) -> Result<Layout, Error> {
    let n = src.symbols.len();
    let k = seed.types.clamp(1, 256).min(n.max(1));
    let (switch, lloyd) = (seed.switch, seed.lloyd);
    let order0 = Source {
        symbols: src.symbols,
        ctx: Ctx::None,
        alphabet: src.alphabet,
        memo: None,
    };
    let mut layout = Layout {
        types: seed_types(n, k, rng),
        num_types: k,
        modes: checked::filled(k, 0)?,
        map: (0..k).map(|t| u8::try_from(t).unwrap_or(u8::MAX)).collect(),
    };
    engine::normalize(&mut layout)?;
    for _ in 0..lloyd {
        if !engine::resplit(&order0, &mut layout, switch)? {
            break;
        }
    }
    let c = src.contexts();
    let mode = incoming.modes.first().copied().unwrap_or(0);
    let t = layout.num_types;
    layout.modes = checked::filled(t, mode)?;
    layout.map = (0..t.saturating_mul(c))
        .map(|u| u8::try_from(u.checked_div(c).unwrap_or(0)).unwrap_or(u8::MAX))
        .collect();
    Ok(layout)
}

/// Initial per-symbol types: `k` equal segments, or with random boundaries.
fn seed_types(n: usize, k: usize, rng: Option<&mut Rng>) -> Vec<u8> {
    let mut bounds: Vec<usize> = (1..k)
        .map(|j| j.saturating_mul(n).checked_div(k).unwrap_or(n))
        .collect();
    if let Some(rng) = rng {
        for b in &mut bounds {
            *b = rng.below(n.max(1));
        }
        bounds.sort_unstable();
    }
    let mut out = checked::with_capacity(n);
    let mut t = 0u8;
    let mut next = bounds.iter().peekable();
    for i in 0..n {
        while next.peek().is_some_and(|&&b| b <= i) {
            next.next();
            t = t.saturating_add(1);
        }
        out.push(t);
    }
    out
}

/// Optimizes `start` under `cfg` and returns it with its near-exact cost.
pub(super) fn run(src: &Source<'_>, start: &Layout, cfg: &Config) -> Result<(Layout, f64), Error> {
    let mut layout = start.clone();
    let cost = engine::optimize(src, &mut layout, cfg)?;
    Ok((layout, cost))
}

/// The incoming split with block types merged into at most `k` groups by
/// greedy clustering of their order-0 histograms. Each group keeps the
/// context mode and map row of its first member.
pub(super) fn coarse_layout(
    src: &Source<'_>,
    incoming: &Layout,
    k: usize,
) -> Result<Layout, Error> {
    let t = incoming.num_types;
    let mut hists = checked::filled(t.max(1), checked::filled(src.alphabet, 0u32)?)?;
    for (&sym, &ty) in src.symbols.iter().zip(&incoming.types) {
        let slot = hists
            .get_mut(usize::from(ty))
            .and_then(|h| h.get_mut(usize::from(sym)));
        if let Some(x) = slot {
            *x = x.saturating_add(1);
        }
    }
    let rule = super::cluster::MergeRule {
        max_clusters: k.max(1),
        map_aware: false,
    };
    let labels = super::cluster::merge_greedy(hists, rule, |_| Ok(0.0))?;
    let mut out = incoming.clone();
    for ty in &mut out.types {
        let l = labels.get(usize::from(*ty)).copied().unwrap_or(0);
        *ty = u8::try_from(l).unwrap_or(u8::MAX);
    }
    let groups = labels
        .iter()
        .copied()
        .max()
        .map_or(1, |m| m.saturating_add(1));
    let c = src.contexts();
    let mut map = checked::filled(groups.saturating_mul(c), 0u8)?;
    let mut modes = checked::filled(groups, 0u8)?;
    for (old, &g) in labels.iter().enumerate().rev() {
        let row = incoming
            .map
            .get(old.saturating_mul(c)..old.saturating_add(1).saturating_mul(c));
        let dst = map.get_mut(g.saturating_mul(c)..g.saturating_add(1).saturating_mul(c));
        if let (Some(r), Some(d)) = (row, dst) {
            checked::copy_exact(d, r);
        }
        if let (Some(m), Some(d)) = (incoming.modes.get(old), modes.get_mut(g)) {
            *d = *m;
        }
    }
    out.num_types = groups;
    out.map = map;
    out.modes = modes;
    engine::normalize(&mut out)?;
    Ok(out)
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!`"
)]
mod tests {
    use super::*;

    fn layout(types: Vec<u8>) -> Layout {
        Layout {
            types,
            num_types: 2,
            modes: vec![0, 0],
            map: vec![0, 1],
        }
    }

    #[test]
    fn four_runs_are_enough_to_measure_the_switch_cost() {
        let three = layout(vec![0, 0, 1, 1, 0, 0]);
        assert_eq!(
            base_switch(Kind::Literal, &three),
            Kind::Literal.default_switch()
        );
        let four = layout(vec![0, 0, 1, 1, 0, 0, 1, 1]);
        let measured = base_switch(Kind::Literal, &four);
        assert!(measured.is_finite());
        assert!(
            (measured - Kind::Literal.default_switch()).abs() > 0.5,
            "{measured}"
        );
    }
}
