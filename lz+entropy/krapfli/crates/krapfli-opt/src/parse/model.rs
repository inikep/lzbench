// SPDX-License-Identifier: MIT
//! The position-based cost model: bit costs of every symbol under the
//! statistics of an existing meta-block, with the block types and literal
//! contexts in effect at each output position.

use super::codes::{NUM_LEN_CODES, command_symbol, copy_extra, insert_extra};
use super::layout::Layout;
use crate::checked;
use crate::types::Error;
use krapfli::context::literal_context;
use krapfli::ir::{CompressedMetaBlock, ContextMode, DistanceParams, PrefixCode};
use krapfli::prefix::optimal_code;
use krapfli::{Histograms, MetaBlockEnv};

/// How symbol costs are derived from symbol counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CostMode {
    /// `log2(total / count)`.
    Shannon,
    /// `log2(total / count)`, at least one bit for symbols of trees with two or
    /// more used symbols.
    ShannonFloor,
    /// The code lengths of an optimal length-limited prefix code.
    CodeLengths,
}

/// Command table size: 24 insert codes times 24 copy codes.
const CELLS: usize = NUM_LEN_CODES * NUM_LEN_CODES;

/// Bit costs of every decision of the parser.
pub(super) struct CostModel {
    lit: Vec<Vec<f64>>,
    context_modes: Vec<ContextMode>,
    lit_map: Vec<u8>,
    cmd_explicit: Vec<Vec<f64>>,
    cmd_implicit: Vec<Vec<f64>>,
    final_cost: Vec<Vec<f64>>,
    dist: Vec<Vec<f64>>,
    dist_map: Vec<u8>,
    params: DistanceParams,
}

fn log2_u32(v: u32) -> f64 {
    f64::from(v).log2()
}

/// Per-symbol costs of one histogram.
fn symbol_costs(hist: &[u32], mode: CostMode, missing_penalty: f64) -> Result<Vec<f64>, Error> {
    let total = hist.iter().fold(0u32, |a, &c| a.saturating_add(c));
    let alphabet = u32::try_from(hist.len()).unwrap_or(u32::MAX).max(1);
    if total == 0 {
        return checked::filled(hist.len(), log2_u32(alphabet));
    }
    let used = hist.iter().filter(|&&c| c != 0).count();
    let missing = log2_u32(total.saturating_add(1)) + missing_penalty;
    let lengths = match mode {
        CostMode::CodeLengths => match optimal_code(hist, 15) {
            Some(PrefixCode::Lengths(l)) => Some(l),
            _ => None,
        },
        _ => None,
    };
    let lt = log2_u32(total);
    Ok(hist
        .iter()
        .enumerate()
        .map(|(sym, &c)| {
            if c == 0 {
                return missing;
            }
            if let Some(l) = lengths.as_ref().and_then(|l| l.get(sym)) {
                return f64::from(*l);
            }
            let bits = lt - log2_u32(c);
            if mode == CostMode::ShannonFloor && used > 1 {
                bits.max(1.0)
            } else {
                bits
            }
        })
        .collect())
}

/// Symbol cost of a command cell, if the cell exists.
fn cell_symbol_cost(costs: &[f64], ins: usize, cc: usize, implicit: bool) -> f64 {
    command_symbol(ins, cc, implicit)
        .and_then(|sym| costs.get(sym).copied())
        .unwrap_or(f64::INFINITY)
}

/// Command costs (symbol plus extra bits) of one command tree.
fn command_tables(costs: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut explicit = checked::with_capacity(CELLS);
    let mut implicit = checked::with_capacity(CELLS);
    let mut final_cost = checked::with_capacity(NUM_LEN_CODES);
    for ins in 0..NUM_LEN_CODES {
        let ins_bits = f64::from(insert_extra(ins));
        let mut fin = f64::INFINITY;
        for cc in 0..NUM_LEN_CODES {
            let extra = ins_bits + f64::from(copy_extra(cc));
            let e = cell_symbol_cost(costs, ins, cc, false);
            let i = cell_symbol_cost(costs, ins, cc, true);
            explicit.push(e + extra);
            implicit.push(i + extra);
            if copy_extra(cc) == 0 {
                fin = fin.min(e.min(i) + ins_bits);
            }
        }
        final_cost.push(fin);
    }
    (explicit, implicit, final_cost)
}

/// Options of the cost model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ModelOptions {
    pub(super) mode: CostMode,
    pub(super) missing_penalty: f64,
    /// Seed and relative size of a deterministic perturbation of every
    /// symbol cost (see [`super::ParseConfig::perturb`]).
    pub(super) perturb: Option<(u64, f64)>,
}

/// `SplitMix64`: the next state and output.
fn splitmix(state: u64) -> (u64, u64) {
    let s = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (s, z ^ (z >> 31))
}

/// Multiplies every finite cost by a factor in `[1 - scale, 1 + scale]`
/// drawn from a `SplitMix64` stream, in table order.
fn perturb_costs(tables: &mut [Vec<f64>], state: &mut u64, scale: f64) {
    for cost in tables.iter_mut().flatten() {
        let (next, out) = splitmix(*state);
        *state = next;
        let unit = f64::from(u32::try_from(out >> 40).unwrap_or(0)) / f64::from(1u32 << 24);
        if cost.is_finite() {
            *cost *= 1.0 + scale * (2.0 * unit - 1.0);
        }
    }
}

impl CostModel {
    /// Builds the model from the statistics of `mb`.
    pub(super) fn build(
        mb: &CompressedMetaBlock,
        env: &MetaBlockEnv<'_>,
        opts: ModelOptions,
    ) -> Result<Self, Error> {
        let h = Histograms::collect(mb, env)?;
        let pen = opts.missing_penalty;
        let lit: Vec<Vec<f64>> = h
            .literal
            .iter()
            .map(|t| symbol_costs(t, opts.mode, pen))
            .collect::<Result<_, Error>>()?;
        let mut cmd_explicit = Vec::new();
        let mut cmd_implicit = Vec::new();
        let mut final_cost = Vec::new();
        for t in &h.command {
            let (e, i, f) = command_tables(&symbol_costs(t, opts.mode, pen)?);
            cmd_explicit.push(e);
            cmd_implicit.push(i);
            final_cost.push(f);
        }
        let dist = h
            .distance
            .iter()
            .map(|t| symbol_costs(t, opts.mode, pen))
            .collect::<Result<_, Error>>()?;
        let mut lit = lit;
        let mut dist: Vec<Vec<f64>> = dist;
        if let Some((seed, scale)) = opts.perturb {
            let mut state = seed;
            perturb_costs(&mut lit, &mut state, scale);
            perturb_costs(&mut cmd_explicit, &mut state, scale);
            perturb_costs(&mut cmd_implicit, &mut state, scale);
            perturb_costs(&mut dist, &mut state, scale);
        }
        Ok(Self {
            lit,
            context_modes: mb.context_modes.clone(),
            lit_map: mb.literal_context_map.clone(),
            cmd_explicit,
            cmd_implicit,
            final_cost,
            dist,
            dist_map: mb.distance_context_map.clone(),
            params: mb.distance_params,
        })
    }

    /// Cost of the literal at relative position `p` when literal block type
    /// `t` is in effect there.
    fn literal_at(&self, env: &MetaBlockEnv<'_>, t: u8, p: usize) -> f64 {
        let abs = env.start.saturating_add(p);
        let byte = |back: usize| {
            abs.checked_sub(back)
                .and_then(|i| env.data.get(i))
                .copied()
                .unwrap_or(0)
        };
        let mode = self.context_modes.get(usize::from(t)).copied();
        let ctx = mode.map_or(0, |m| literal_context(m, byte(1), byte(2)));
        let at = usize::from(t)
            .saturating_mul(64)
            .saturating_add(usize::from(ctx));
        let tree = usize::from(self.lit_map.get(at).copied().unwrap_or(0));
        let value = usize::from(env.data.get(abs).copied().unwrap_or(0));
        self.lit
            .get(tree)
            .and_then(|c| c.get(value))
            .copied()
            .unwrap_or(8.0)
    }

    /// Command symbol plus insert and copy extra bits.
    pub(super) fn command(&self, cmd_type: u8, ins: usize, cc: usize, implicit: bool) -> f64 {
        let tables = if implicit {
            &self.cmd_implicit
        } else {
            &self.cmd_explicit
        };
        let cell = ins.saturating_mul(NUM_LEN_CODES).saturating_add(cc);
        tables
            .get(usize::from(cmd_type))
            .and_then(|t| t.get(cell))
            .copied()
            .unwrap_or(f64::INFINITY)
    }

    /// The command costs ([`Self::command`]) of insert code `ins` for every
    /// copy code, without and with the implicit distance flag (empty slices
    /// for an unknown block type).
    pub(super) fn command_rows(&self, cmd_type: u8, ins: usize) -> (&[f64], &[f64]) {
        let lo = ins.saturating_mul(NUM_LEN_CODES);
        let range = lo..lo.saturating_add(NUM_LEN_CODES);
        let t = usize::from(cmd_type);
        let explicit = self.cmd_explicit.get(t).and_then(|r| r.get(range.clone()));
        let implicit = self.cmd_implicit.get(t).and_then(|r| r.get(range));
        (explicit.unwrap_or(&[]), implicit.unwrap_or(&[]))
    }

    /// Cost of a final insert-only command with insert code `ins`.
    pub(super) fn final_command(&self, cmd_type: u8, ins: usize) -> f64 {
        self.final_cost
            .get(usize::from(cmd_type))
            .and_then(|t| t.get(ins))
            .copied()
            .unwrap_or(f64::INFINITY)
    }

    /// Distance tree for a distance block type and distance context.
    pub(super) fn dist_tree(&self, dist_type: u8, ctx: usize) -> usize {
        let at = usize::from(dist_type).saturating_mul(4).saturating_add(ctx);
        usize::from(self.dist_map.get(at).copied().unwrap_or(0))
    }

    /// Cost of distance symbol `sym` in tree `tree`.
    pub(super) fn dist_symbol(&self, tree: usize, sym: usize) -> f64 {
        self.dist
            .get(tree)
            .and_then(|t| t.get(sym))
            .copied()
            .unwrap_or(f64::INFINITY)
    }

    /// Cost (symbol plus extra bits) of an explicitly coded distance.
    pub(super) fn explicit_distance(&self, tree: usize, distance: u32) -> f64 {
        let Some((sym, nbits, _)) = self.params.encode(distance) else {
            return f64::INFINITY;
        };
        let Ok(sym) = usize::try_from(sym) else {
            return f64::INFINITY;
        };
        self.dist_symbol(tree, sym) + f64::from(nbits)
    }

    /// [`Self::explicit_distance`] in each of `trees`, encoding the distance once.
    pub(super) fn explicit_distances(&self, trees: [usize; 4], distance: u32) -> [f64; 4] {
        let Some((sym, nbits, _)) = self.params.encode(distance) else {
            return [f64::INFINITY; 4];
        };
        let Ok(sym) = usize::try_from(sym) else {
            return [f64::INFINITY; 4];
        };
        trees.map(|tree| self.dist_symbol(tree, sym) + f64::from(nbits))
    }
}

/// Prefix sums of the literal cost from an anchor position over a range of
/// relative positions.
///
/// The sums are accumulated from the anchor (`root`) but only stored for the
/// positions `lo..=hi`, so memory is bounded by the range even when the
/// anchor lies far behind it (a parse segment whose root did not move). The
/// stored values are bit for bit those of sums stored from the anchor on.
pub(super) struct LiteralPrefix {
    root: usize,
    lo: usize,
    sums: Vec<f64>,
}

/// Where [`LiteralPrefix::anchored`] stores and starts its sums.
#[derive(Debug, Clone, Copy)]
pub(super) struct PrefixSpan {
    /// The anchor: `literals(root, p)` is the sum from here.
    pub(super) root: usize,
    /// First stored position (`root <= lo`).
    pub(super) lo: usize,
    /// Last stored position (`hi <= lay.n`).
    pub(super) hi: usize,
    /// The literal cost from `root` to `lo`, as an earlier prefix with the
    /// same anchor accumulated it (0 when `root == lo`).
    pub(super) base: f64,
}

impl LiteralPrefix {
    /// The sums over positions `lo..hi` of the meta-block (`hi <= lay.n`).
    pub(super) fn new(
        model: &CostModel,
        lay: &Layout,
        env: &MetaBlockEnv<'_>,
        (lo, hi): (usize, usize),
    ) -> Result<Self, Error> {
        let span = PrefixSpan {
            root: lo,
            lo,
            hi,
            base: 0.0,
        };
        Self::anchored(model, lay, env, span)
    }

    /// The sums of `span`: from `span.root`, stored over `span.lo..=span.hi`.
    pub(super) fn anchored(
        model: &CostModel,
        lay: &Layout,
        env: &MetaBlockEnv<'_>,
        span: PrefixSpan,
    ) -> Result<Self, Error> {
        if span.root > span.lo {
            return Err(Error::InvariantViolated("literal anchor"));
        }
        let types = lay
            .lit_type
            .get(span.lo..span.hi)
            .ok_or(Error::InvariantViolated("literal range"))?;
        let mut sums = Vec::new();
        sums.try_reserve_exact(types.len().saturating_add(1))
            .map_err(|_| Error::AllocationFailed)?;
        let mut acc = if span.root == span.lo { 0.0 } else { span.base };
        sums.push(acc);
        for (p, &t) in (span.lo..).zip(types) {
            acc += model.literal_at(env, t, p);
            sums.push(acc);
        }
        Ok(Self {
            root: span.root,
            lo: span.lo,
            sums,
        })
    }

    /// The accumulated sum at `p`: from the anchor, or stored.
    fn at(&self, p: usize) -> Option<f64> {
        if p == self.root {
            return Some(0.0);
        }
        p.checked_sub(self.lo)
            .and_then(|k| self.sums.get(k))
            .copied()
    }

    /// Cost of the literals at relative positions `from..to`; `from` and `to`
    /// are the anchor or inside the stored range (infinite otherwise).
    pub(super) fn literals(&self, from: usize, to: usize) -> f64 {
        let a = self.at(from).unwrap_or(f64::INFINITY);
        let b = self.at(to).unwrap_or(f64::INFINITY);
        if a.is_finite() { b - a } else { f64::INFINITY }
    }
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
