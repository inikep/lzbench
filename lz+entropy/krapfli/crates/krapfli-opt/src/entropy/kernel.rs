// SPDX-License-Identifier: MIT
//! Fast kernels of the cost estimates: table-driven `n log2 n` and zero-run
//! costs, and the tree estimate of a (sum of) histograms visiting only used
//! symbols through occupancy bit masks.
//!
//! Every function returns exactly (bit for bit) what the plain formulas of
//! [`super::cost`] return: the tables hold values computed by the same
//! expressions, and sums run over the used symbols in the same order (unused
//! symbols add `+0.0`, which changes nothing).

use super::cost::{f64_of, f64_of_usize, zero_run_bits};
use crate::checked;
use crate::types::Error;
use krapfli::tables::alphabet_bits;
use std::sync::OnceLock;

/// Size of the `n * log2(n)` lookup table.
const XLOG_TABLE: usize = 1 << 16;

/// Size of the zero-run cost table (larger than every alphabet).
const RUN_TABLE: usize = 1 << 11;

fn xlog_table() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..XLOG_TABLE)
            .map(|n| {
                let f = f64_of_usize(n);
                if n == 0 { 0.0 } else { f * f.log2() }
            })
            .collect()
    })
}

fn run_table() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| (0..RUN_TABLE).map(zero_run_bits).collect())
}

fn log2_table() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| (0..XLOG_TABLE).map(|n| f64_of_usize(n).log2()).collect())
}

/// `log2(x)` (as `f64_of(x).log2()`).
pub(super) fn log2(x: u64) -> f64 {
    if let Some(&v) = usize::try_from(x).ok().and_then(|i| log2_table().get(i)) {
        return v;
    }
    f64_of(x).log2()
}

/// `x * log2(x)` (0 for 0).
pub(super) fn xlog(x: u64) -> f64 {
    xlog_in(xlog_table(), x)
}

/// [`xlog`] with its table already fetched.
#[inline]
fn xlog_in(table: &[f64], x: u64) -> f64 {
    if let Some(&v) = usize::try_from(x).ok().and_then(|i| table.get(i)) {
        return v;
    }
    let f = f64_of(x);
    f * f.log2()
}

/// The lookup tables of [`xlog`] and the zero-run costs, fetched once for a
/// loop: each fetch is an atomic load that the compiler cannot hoist.
#[derive(Clone, Copy)]
pub(super) struct Tables {
    xlog: &'static [f64],
    runs: &'static [f64],
}

impl Tables {
    pub(super) fn get() -> Self {
        Self {
            xlog: xlog_table(),
            runs: run_table(),
        }
    }

    /// [`xlog`].
    #[inline]
    pub(super) fn xlog(self, x: u64) -> f64 {
        xlog_in(self.xlog, x)
    }

    /// Estimated bits of a zero run of `run` code lengths (as [`zero_run_bits`]).
    #[inline]
    fn zero_run(self, run: usize) -> f64 {
        self.runs
            .get(run)
            .copied()
            .unwrap_or_else(|| zero_run_bits(run))
    }
}

/// `x * log2(x)` of a count (0 for 0).
pub(super) fn xlog32(x: u32) -> f64 {
    xlog(u64::from(x))
}

/// Sparse rows: the used symbols and counts of each row of a dense matrix.
#[derive(Debug, Clone, Default)]
pub(super) struct Sparse {
    syms: Vec<u32>,
    counts: Vec<u32>,
    /// Row `r` is `starts[r]..starts[r + 1]`.
    starts: Vec<usize>,
}

impl Sparse {
    /// The sparse form of `rows` rows of `width` counts in `dense`.
    pub(super) fn of(dense: &[u32], width: usize) -> Self {
        let mut out = Self {
            starts: Vec::from([0]),
            ..Self::default()
        };
        for row in checked::chunks_exact(dense, width.max(1)) {
            let used = row.iter().enumerate().filter(|&(_, &c)| c != 0);
            for (s, &c) in used {
                out.syms.push(u32::try_from(s).unwrap_or(u32::MAX));
                out.counts.push(c);
            }
            out.starts.push(out.syms.len());
        }
        out
    }

    /// Symbols and counts of row `r`.
    pub(super) fn row(&self, r: usize) -> (&[u32], &[u32]) {
        let (a, b) = (
            self.starts.get(r).copied().unwrap_or(0),
            self.starts.get(r.saturating_add(1)).copied().unwrap_or(0),
        );
        (
            self.syms.get(a..b).unwrap_or(&[]),
            self.counts.get(a..b).unwrap_or(&[]),
        )
    }
}

/// `sum(count * table[sym])` over a sparse row, in order, or `None` as soon
/// as a partial sum reaches `limit`. The terms must not be negative, so the
/// partial sums never decrease and an abandoned sum would reach `limit` too.
pub(super) fn dot_below(syms: &[u32], counts: &[u32], table: &[f64], limit: f64) -> Option<f64> {
    let mut sum = 0.0f64;
    let pairs = checked::chunks(syms, 8).zip(checked::chunks(counts, 8));
    for (s8, c8) in pairs {
        for (&s, &c) in s8.iter().zip(c8) {
            let v = usize::try_from(s)
                .ok()
                .and_then(|s| table.get(s))
                .copied()
                .unwrap_or(0.0);
            sum += f64::from(c) * v;
        }
        if sum >= limit {
            return None;
        }
    }
    Some(sum)
}

/// True when [`dot_below`] keeps a sum: it never reached `limit`.
fn below(sum: f64, limit: f64) -> bool {
    !matches!(
        sum.partial_cmp(&limit),
        Some(core::cmp::Ordering::Greater | core::cmp::Ordering::Equal)
    )
}

/// [`dot_below`] of `N` tables at once: the sums are independent, so their
/// additions overlap. Each result is what [`dot_below`] returns for that
/// table. The terms are not negative, so a sum that reached `limit` at some
/// chunk end ends at or above it, and checking the final sum is the same as
/// checking every chunk end; the loop ends early once every sum reached it.
fn dot_n_below<const N: usize>(
    syms: &[u32],
    counts: &[u32],
    tables: [&[f64]; N],
    limit: f64,
) -> [Option<f64>; N] {
    let mut acc = [0.0f64; N];
    let pairs = checked::chunks(syms, 8).zip(checked::chunks(counts, 8));
    for (s8, c8) in pairs {
        for (&s, &c) in s8.iter().zip(c8) {
            let s = usize::try_from(s).ok();
            let c = f64::from(c);
            for (sum, table) in acc.iter_mut().zip(&tables) {
                *sum += c * s.and_then(|s| table.get(s)).copied().unwrap_or(0.0);
            }
        }
        if acc.iter().all(|&x| !below(x, limit)) {
            return [None; N];
        }
    }
    acc.map(|x| below(x, limit).then_some(x))
}

/// Candidates [`best_below`] evaluates together.
const LANES: usize = 4;

/// The cheapest candidate (tree and cost table) for a sparse row: exactly
/// the result of
///
/// ```text
/// for (t, table) in candidates {
///     if let Some(c) = dot_below(syms, counts, table, best.1 - margin) {
///         best = (t, c);
///     }
/// }
/// ```
///
/// for table entries that are finite and not negative and `margin >= 0`,
/// but evaluating [`LANES`] candidates at a time with [`dot_n_below`] (a
/// later candidate's limit can only be lower once the earlier ones are known).
pub(super) fn best_below<'t>(
    syms: &[u32],
    counts: &[u32],
    mut candidates: impl Iterator<Item = (usize, &'t [f64])>,
    mut best: (usize, f64),
    margin: f64,
) -> (usize, f64) {
    loop {
        let group: [Option<(usize, &[f64])>; LANES] = core::array::from_fn(|_| candidates.next());
        if !group.iter().all(Option::is_some) {
            // Fewer than LANES left: one at a time.
            return group.into_iter().flatten().fold(best, |best, (t, table)| {
                dot_below(syms, counts, table, best.1 - margin).map_or(best, |c| (t, c))
            });
        }
        let tables = group.map(|g| g.map_or(&[][..], |(_, t)| t));
        let found = dot_n_below(syms, counts, tables, best.1 - margin);
        for (t, c) in group
            .into_iter()
            .zip(found)
            .filter_map(|(g, c)| g.map(|(t, _)| (t, c)))
        {
            if let Some(c) = c.filter(|&c| below(c, best.1 - margin)) {
                best = (t, c);
            }
        }
    }
}

/// Occupancy mask of `hist`: bit `s` is set when `hist[s] != 0`.
pub(super) fn mask_of(hist: &[u32]) -> Result<Vec<u64>, Error> {
    let mut out = checked::filled(checked::div_ceil(hist.len(), 64), 0u64)?;
    for (w, chunk) in out.iter_mut().zip(checked::chunks(hist, 64)) {
        for (bit, &c) in chunk.iter().enumerate() {
            if c != 0 {
                *w |= 1u64.wrapping_shl(u32::try_from(bit).unwrap_or(0));
            }
        }
    }
    Ok(out)
}

/// `dst |= src`, word by word.
pub(super) fn or_into(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d |= s;
    }
}

/// Running sums of a tree estimate.
struct Acc {
    tables: Tables,
    used: usize,
    total: u64,
    slog: f64,
    header: f64,
    next: usize,
}

impl Acc {
    fn new() -> Self {
        Self {
            tables: Tables::get(),
            used: 0,
            total: 0,
            slog: 0.0,
            header: 16.0,
            next: 0,
        }
    }

    fn push(&mut self, s: usize, c: u32) {
        if c == 0 {
            return;
        }
        self.used = self.used.saturating_add(1);
        self.total = self.total.saturating_add(u64::from(c));
        self.slog += self.tables.xlog(u64::from(c));
        self.header += self.tables.zero_run(s.saturating_sub(self.next)) + 3.0;
        self.next = s.saturating_add(1);
    }

    /// The estimate for an alphabet of `len` symbols (as
    /// [`super::cost::tree_estimate`]).
    fn finish(&self, len: usize) -> f64 {
        if self.used == 0 {
            return 0.0;
        }
        let data = (self.tables.xlog(self.total) - self.slog).max(0.0);
        let header = if self.used <= 4 {
            let width = f64::from(alphabet_bits(u32::try_from(len).unwrap_or(u32::MAX)));
            4.0 + f64_of_usize(self.used.max(1)) * width + if self.used == 4 { 1.0 } else { 0.0 }
        } else {
            self.header
        };
        header + data * 1.003
    }
}

/// Visits the set bits of `mask` in increasing order.
fn for_each_bit(mask: &[u64], mut f: impl FnMut(usize)) {
    for (w, &word) in mask.iter().enumerate() {
        let mut m = word;
        let base = w.saturating_mul(64);
        while m != 0 {
            let bit = usize::try_from(m.trailing_zeros()).unwrap_or(0);
            m &= m.wrapping_sub(1);
            f(base.saturating_add(bit));
        }
    }
}

/// [`super::cost::tree_estimate`] of `hist` whose occupancy mask is `mask`.
pub(super) fn estimate(hist: &[u32], mask: &[u64]) -> f64 {
    let mut acc = Acc::new();
    for_each_bit(mask, |s| acc.push(s, hist.get(s).copied().unwrap_or(0)));
    acc.finish(hist.len())
}

/// [`super::cost::tree_estimate`] of `a + b` (equal lengths) with occupancy
/// masks `ma` and `mb`.
pub(super) fn estimate_sum(left: &[u32], right: &[u32], lmask: &[u64], rmask: &[u64]) -> f64 {
    let mut acc = Acc::new();
    for (w, (&lw, &rw)) in lmask.iter().zip(rmask).enumerate() {
        let mut bits = lw | rw;
        let base = w.saturating_mul(64);
        while bits != 0 {
            let bit = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
            bits &= bits.wrapping_sub(1);
            let sym = base.saturating_add(bit);
            let count = left
                .get(sym)
                .copied()
                .unwrap_or(0)
                .saturating_add(right.get(sym).copied().unwrap_or(0));
            acc.push(sym, count);
        }
    }
    acc.finish(left.len())
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
#[allow(
    clippy::float_cmp,
    clippy::indexing_slicing,
    clippy::excessive_nesting,
    clippy::arithmetic_side_effects
)]
mod tests {
    use super::*;
    use crate::entropy::cost::tree_estimate;

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        u32::try_from(seed.wrapping_shr(33)).unwrap_or(0)
    }

    #[test]
    fn best_below_matches_sequential_search() {
        let mut seed = 7u64;
        for round in 0..300 {
            let alphabet = 1 + usize::try_from(lcg(&mut seed) % 40).unwrap();
            let trees = usize::try_from(lcg(&mut seed) % 11).unwrap();
            let table: Vec<f64> = (0..alphabet * trees)
                .map(|_| f64::from(lcg(&mut seed) % 1000) / 37.0)
                .collect();
            let used = usize::try_from(lcg(&mut seed) % 30).unwrap();
            let width = u32::try_from(alphabet).unwrap();
            let syms: Vec<u32> = (0..used).map(|_| lcg(&mut seed) % width).collect();
            let counts: Vec<u32> = (0..used).map(|_| lcg(&mut seed) % 50).collect();
            let skip = usize::try_from(lcg(&mut seed) % 12).unwrap();
            for (start, margin) in [(f64::INFINITY, 0.0), (40.0, 1e-9), (5.0, 0.5)] {
                let candidates = || {
                    checked::chunks_exact(&table, alphabet)
                        .enumerate()
                        .filter(move |&(t, _)| t != skip)
                };
                let mut want = (99, start);
                for (t, tab) in candidates() {
                    if let Some(c) = dot_below(&syms, &counts, tab, want.1 - margin) {
                        want = (t, c);
                    }
                }
                let got = best_below(&syms, &counts, candidates(), (99, start), margin);
                assert_eq!(got.0, want.0, "round {round}");
                assert_eq!(got.1.to_bits(), want.1.to_bits(), "round {round}");
            }
        }
    }

    #[test]
    fn matches_plain_estimate() {
        let mut seed = 7u64;
        for len in [4usize, 26, 64, 256, 704, 1000] {
            for density in [1u32, 3, 10, 50, 100] {
                let mut gen_hist = || -> Vec<u32> {
                    (0..len)
                        .map(|_| {
                            if lcg(&mut seed) % 100 < density {
                                lcg(&mut seed) % 5000
                            } else {
                                0
                            }
                        })
                        .collect()
                };
                let a = gen_hist();
                let b = gen_hist();
                let (ma, mb) = (mask_of(&a).unwrap(), mask_of(&b).unwrap());
                assert_eq!(estimate(&a, &ma), tree_estimate(&a));
                let sum: Vec<u32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
                assert_eq!(estimate_sum(&a, &b, &ma, &mb), tree_estimate(&sum));
            }
        }
        assert_eq!(xlog(100_000), 100_000.0 * 100_000f64.log2());
        let mut visited = Vec::new();
        for_each_bit(&[0b101, 1], |s| visited.push(s));
        assert_eq!(visited, vec![0, 2, 64]);
    }

    #[test]
    fn zero_run_matches_the_formula_inside_and_beyond_the_table() {
        for run in [
            0,
            1,
            2,
            3,
            10,
            11,
            138,
            139,
            RUN_TABLE - 1,
            RUN_TABLE,
            RUN_TABLE + 1,
            5000,
        ] {
            assert_eq!(Tables::get().zero_run(run), zero_run_bits(run), "run {run}");
        }
    }

    #[test]
    fn logs_match_the_float_functions_inside_and_beyond_the_tables() {
        for x in [0u32, 1, 2, 3, 4, 1000, 65_535, 65_536, u32::MAX] {
            let f = f64::from(x);
            let want = f.log2();
            assert_eq!(log2(u64::from(x)).to_bits(), want.to_bits(), "{x}");
            let xlog_want = if x == 0 { 0.0 } else { f * want };
            assert_eq!(xlog32(x).to_bits(), xlog_want.to_bits(), "{x}");
        }
    }

    #[test]
    fn best_below_needs_a_margin_of_gain() {
        // One symbol with count 1: each candidate costs its table entry.
        let costs = [9.8, 9.4, 9.2, 8.8, 8.5];
        let tables: Vec<[f64; 1]> = costs.iter().map(|&c| [c]).collect();
        let candidates = || tables.iter().map(|t| &t[..]).enumerate();
        let run = |n: usize, best: (usize, f64), margin: f64| {
            best_below(&[0], &[1], candidates().take(n), best, margin)
        };
        // A group of four, then one more: each must beat the best so far by
        // more than the margin (9.8 does not beat 10 by 0.5, 9.2 and 8.5 do
        // not beat 9.4 and 8.8 by 0.5).
        assert_eq!(run(5, (99, 10.0), 0.5), (3, 8.8));
        // One at a time (fewer than four candidates).
        assert_eq!(run(3, (99, 10.0), 0.5), (1, 9.4));
        // A margin above 1.
        assert_eq!(run(5, (99, 11.0), 1.5), (1, 9.4));
        assert_eq!(run(2, (99, 11.0), 1.5), (1, 9.4));
    }
}
